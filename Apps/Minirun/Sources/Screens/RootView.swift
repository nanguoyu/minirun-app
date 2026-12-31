import MinirunKit
import SwiftUI

#if os(macOS)
    import AppKit
#elseif os(iOS)
    import UIKit
#endif

/// The app's structure, and the only platform fork at the top of it.
///
/// One place, the chats, in the system's containers: a stack on iPhone (a
/// split view at regular width), a split view on iPad, one window with a
/// sidebar on the Mac. Settings, with Models in it, sits at the foot of the
/// chat list on all three (`SettingsFooter`, a capsule on the iPhone's own
/// list, `SettingsCapsule`) and opens as a sheet on iPhone
/// and iPad and in the whole window on the Mac. Instruments and
/// Chat Settings belong to the open chat: a trailing inspector where there is
/// room, sheets where there is not.
struct RootView: View {
    @Environment(AppModel.self) private var model
    #if os(iOS)
        @Environment(\.scenePhase) private var scenePhase
    #endif

    @ViewBuilder
    var body: some View {
        Group {
            if let refusal = model.launchRefusal {
                LaunchRefusalView(refusal: refusal)
            } else {
                #if os(macOS)
                    MacRootView()
                #else
                    if UIDevice.current.userInterfaceIdiom == .pad {
                        IPadRootView()
                    } else {
                        // The strip sits above the stack, not over it, so
                        // the bars below it lay out under it.
                        VStack(spacing: 0) {
                            if let notice = model.visualReviewNotice {
                                SampleDataStrip(text: notice)
                            }
                            PhoneRootView()
                        }
                    }
                #endif
            }
        }
        .modifier(NavigationRestoration())
        #if os(iOS)
            .onChange(of: scenePhase, initial: true) { _, phase in
                model.transitionScene(to: phase.appSceneState)
            }
            .onReceive(
                NotificationCenter.default.publisher(
                    for: UIApplication.didBecomeActiveNotification)
            ) { _ in
                model.refreshDevelopmentSettings()
            }
            #if DEBUG
                .background(ReviewLandscapeWindowProbe(enabled: shouldForceReviewLandscape))
            #endif
        #else
            // On the Mac Settings takes the window (`MacRootView`). About is
            // the standard About panel there, so a route to it opens that.
            .onChange(of: model.isSettingsPresented, initial: true) { _, requested in
                guard requested, model.settingsSection == .about else { return }
                model.closeSettings()
                AboutPanel.show()
            }
            .onReceive(
                NotificationCenter.default.publisher(
                    for: NSApplication.didBecomeActiveNotification)
            ) { _ in
                model.refreshDevelopmentSettings()
            }
        #endif
    }

    #if os(iOS) && DEBUG
        private var shouldForceReviewLandscape: Bool {
            model.visualReviewNotice != nil
                && MinirunLaunchArguments.value(
                    for: "-MinirunReviewOrientation", in: ProcessInfo.processInfo.arguments
                )?.lowercased() == "landscape"
        }
    #endif
}

// MARK: - State restoration

/// Restores the place in front and the open chat once per scene, then mirrors
/// every change back into the scene's storage. On the Mac it also keeps the
/// inspector's state. Review launches neither restore nor record anything.
private struct NavigationRestoration: ViewModifier {
    @Environment(AppModel.self) private var model
    @SceneStorage("minirun.navigation.place") private var mirroredPlace = ""
    @SceneStorage("minirun.navigation.conversation") private var mirroredConversation = ""
    #if os(macOS)
        @SceneStorage("minirun.navigation.inspector") private var mirroredInspector = ""
    #endif

    func body(content: Content) -> some View {
        content
            .onAppear {
                guard model.persistsDefaults, model.launchRefusal == nil else { return }
                restoreOrInitialize()
            }
            .onChange(of: model.sceneNavigationMirror) { _, _ in
                if model.persistsDefaults { mirror() }
            }
            #if os(macOS)
                .onChange(of: model.conversationPanel) { _, _ in
                    if model.persistsDefaults { mirror() }
                }
            #endif
    }

    private func restoreOrInitialize() {
        guard
            let stored = AppModel.SceneNavigationMirror(
                storedPlace: mirroredPlace, storedConversation: mirroredConversation)
        else {
            mirror()
            return
        }
        model.restoreNavigation(from: stored)
        #if os(macOS)
            model.conversationPanel = AppModel.ConversationPanel(rawValue: mirroredInspector)
        #endif
        // A stale chat id is repaired to the Chats list by AppModel; record
        // that repaired state.
        mirror()
    }

    private func mirror() {
        let state = model.sceneNavigationMirror
        mirroredPlace = state.place.rawValue
        mirroredConversation = state.conversationID?.uuidString ?? ""
        #if os(macOS)
            mirroredInspector = model.conversationPanel?.rawValue ?? ""
        #endif
    }
}

// MARK: - Shared pieces

#if os(iOS)
    private extension ScenePhase {
        var appSceneState: AppSceneState {
            switch self {
            case .active: .active
            case .inactive: .inactive
            case .background: .background
            @unknown default: .inactive
            }
        }
    }
#endif

/// A modal that can route into a chat gets out of the way when it does.
///
/// A model page shown inside a sheet can start a chat, which opens behind the
/// sheet. A chat is a place the whole app goes, so a modal standing over it
/// dismisses itself.
struct DismissesWhenAChatOpens: ViewModifier {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss

    func body(content: Content) -> some View {
        content.onChange(of: model.destination) { _, destination in
            if case .conversation = destination { dismiss() }
        }
    }
}

extension View {
    func mrDismissesWhenAChatOpens() -> some View {
        modifier(DismissesWhenAChatOpens())
    }
}

/// Settings at the foot of a sidebar, the same on the iPad, the Mac and an
/// iPhone wide enough for a split view: one full-width row, a gear and the
/// word, under a hairline, as the 0.7 Mac sidebar had it. The list scrolls
/// under it and its last row stops above it; the bar adds no fill of its own,
/// so it takes the sidebar's surface, and keeps clear of the home indicator.
/// The Mac's Settings sidebar has the same row for Chats. The iPhone's own
/// list has the capsule instead (`SettingsCapsule`).
struct SettingsFooter: ViewModifier {
    var title: LocalizedStringKey = "Settings"
    var systemImage = "gearshape"
    var identifier = "settings-button"
    let action: () -> Void
    /// Set while the list's search field is open: the row steps aside so it
    /// does not ride up on the keyboard. Kept in the bar, empty, so the list
    /// under it is not rebuilt and the field keeps the keyboard.
    @State private var isSearching = false

    func body(content: Content) -> some View {
        content.safeAreaBar(edge: .bottom, spacing: 0) {
            if !isSearching { row }
        }
        #if os(iOS)
            .onPreferenceChange(TopBarSearchOpenKey.self) { isSearching = $0 }
        #endif
    }

    private var row: some View {
        VStack(spacing: 0) {
            Divider()
            Button(action: action) {
                HStack(spacing: MRSpace.s3) {
                    Image(systemName: systemImage)
                        .foregroundStyle(.secondary)
                    Text(title)
                    Spacer(minLength: 0)
                }
                .font(.body)
                .padding(.horizontal, SettingsFooterLayout.horizontalPadding)
                .frame(minHeight: SettingsFooterLayout.rowHeight)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier(identifier)
        }
        #if os(macOS) && DEBUG
            .background(MacWindowLayoutProbe(id: identifier))
        #endif
    }
}

#if os(iOS)
    /// Settings on the iPhone's own Chats list (owner, 2026-12-09): a glass
    /// capsule at the lower leading corner, the gear and the word, in the
    /// material of the top bar's buttons. No row, no hairline and no band:
    /// the chats pass under the glass, and the last one stops above it, as
    /// the bar adds its height to the list's inset. It grows with the text
    /// size and never shrinks below a 44-point target.
    struct SettingsCapsule: ViewModifier {
        let action: () -> Void
        /// Set while the list's search field is open, and while a keyboard is
        /// up (Rename's field): the capsule steps aside so it does not ride
        /// up on the keyboard. Kept in the bar, empty, so the list under it
        /// is not rebuilt and the field keeps the keyboard.
        @State private var isSearching = false
        @State private var isKeyboardUp = false
        /// The list card's inset from the screen's edge: the system's
        /// margin, 16 points on an iPhone and 20 on the widest.
        @State private var cardInset: CGFloat = MRSpace.s4

        func body(content: Content) -> some View {
            content
                // A reader of no size: nothing is drawn behind the list.
                .overlay(alignment: .topLeading) {
                    SystemLayoutMargin(leading: $cardInset)
                        .frame(width: 0, height: 0)
                        .allowsHitTesting(false)
                        .accessibilityHidden(true)
                }
                // The edge effect would lay a band across the foot.
                .scrollEdgeEffectHidden(true, for: .bottom)
                .safeAreaBar(edge: .bottom, alignment: .leading, spacing: 0) {
                    if !isSearching, !isKeyboardUp { capsule }
                }
                .onPreferenceChange(TopBarSearchOpenKey.self) { isSearching = $0 }
                .onReceive(
                    NotificationCenter.default.publisher(
                        for: UIResponder.keyboardWillShowNotification)
                ) { _ in isKeyboardUp = true }
                .onReceive(
                    NotificationCenter.default.publisher(
                        for: UIResponder.keyboardWillHideNotification)
                ) { _ in isKeyboardUp = false }
        }

        private var capsule: some View {
            Button(action: action) {
                Label("Settings", systemImage: "gearshape")
                    .labelStyle(.titleAndIcon)
                    .font(.body)
                    .fixedSize()
                    .padding(.horizontal, MRSpace.s4)
                    .frame(minHeight: 44)
                    .contentShape(Capsule())
            }
            .buttonStyle(.plain)
            .glassEffect(.regular.interactive(), in: .capsule)
            .accessibilityIdentifier("settings-button")
            // The card's inset is the system's margin, wider on a wider
            // phone, so it is asked for and not written down.
            .padding(.leading, cardInset + SettingsCapsuleLayout.rowTextInset)
            .padding(.bottom, SettingsCapsuleLayout.foot)
        }
    }

    /// Where the capsule sits in the list's lower leading corner (owner,
    /// 2026-12-09, "呼吸距离太短"): its leading edge on the chats' titles,
    /// the list card's inset and a row's text inset in from the screen's
    /// edge, and as far above the foot's safe area as the chat's composer
    /// sits, so the two screens' floating controls stand at one height. At
    /// the card's own inset, on the safe area, it sat on the card's edge,
    /// close to the screen's.
    /// Reads the system's minimum layout margin at the leading edge, the
    /// inset an inset-grouped list gives its card.
    private struct SystemLayoutMargin: UIViewControllerRepresentable {
        @Binding var leading: CGFloat

        func makeUIViewController(context: Context) -> Reader {
            let reader = Reader()
            reader.report = { value in
                if abs(leading - value) > 0.5 { leading = value }
            }
            return reader
        }

        func updateUIViewController(_ reader: Reader, context: Context) {}

        final class Reader: UIViewController {
            var report: ((CGFloat) -> Void)?

            override func viewDidLayoutSubviews() {
                super.viewDidLayoutSubviews()
                let margin = systemMinimumLayoutMargins.leading
                guard margin > 0 else { return }
                DispatchQueue.main.async { [report] in report?(margin) }
            }

            override func viewDidLoad() {
                super.viewDidLoad()
                view.isUserInteractionEnabled = false
                view.isAccessibilityElement = false
            }
        }
    }

    enum SettingsCapsuleLayout {
        /// A row's text inset inside the card. The card's own inset from
        /// the screen's edge is the scene's margin, 16 points on an iPhone
        /// and 20 on the widest.
        static let rowTextInset: CGFloat = MRSpace.s4
        static let foot: CGFloat = MRLayout.floatingFoot
    }
#endif

/// The footer row's measure: a list row's on each platform.
enum SettingsFooterLayout {
    #if os(macOS)
        static let horizontalPadding: CGFloat = MRSpace.s4
        static let rowHeight: CGFloat = 36
    #else
        static let horizontalPadding: CGFloat = MRSpace.s5
        static let rowHeight: CGFloat = 52
    #endif
}

extension View {
    /// Settings at the foot of a sidebar.
    func mrSettingsFooter(_ action: @escaping () -> Void) -> some View {
        modifier(SettingsFooter(action: action))
    }

    #if os(iOS)
        /// Settings at the lower leading corner of the iPhone's Chats list.
        func mrSettingsCapsule(_ action: @escaping () -> Void) -> some View {
            modifier(SettingsCapsule(action: action))
        }
    #endif
}

/// The screen of a review launch that was asked for wrongly. It offers no way
/// into the product, because reaching it means nothing was opened.
private struct LaunchRefusalView: View {
    let refusal: AppModel.LaunchRefusal

    var body: some View {
        ContentUnavailableView {
            Label(refusal.title, systemImage: "exclamationmark.circle")
        } description: {
            Text(refusal.message)
        }
        .accessibilityIdentifier("launch-refusal")
    }
}

/// Chats in the sidebar's groups: Today, Yesterday, Previous 7 Days, then one
/// group per month, newest first.
struct ConversationDateGroup: Identifiable, Equatable {
    let title: String
    let conversationIDs: [UUID]

    var id: String { title }

    static func groups(
        _ conversations: [Conversation], now: Date = Date(), calendar: Calendar = .current
    ) -> [ConversationDateGroup] {
        let today = calendar.startOfDay(for: now)
        let yesterday = calendar.date(byAdding: .day, value: -1, to: today) ?? today
        let weekAgo = calendar.date(byAdding: .day, value: -7, to: today) ?? today
        let currentYear = calendar.component(.year, from: now)
        var groups: [ConversationDateGroup] = []
        for conversation in conversations.sorted(by: { $0.updatedAt > $1.updatedAt }) {
            let date = conversation.updatedAt
            let title: String
            if date >= today {
                title = "Today"
            } else if date >= yesterday {
                title = "Yesterday"
            } else if date >= weekAgo {
                title = "Previous 7 Days"
            } else if calendar.component(.year, from: date) == currentYear {
                title = date.formatted(.dateTime.month(.wide))
            } else {
                title = date.formatted(.dateTime.month(.wide).year())
            }
            if let last = groups.last, last.title == title {
                groups[groups.count - 1] = ConversationDateGroup(
                    title: title, conversationIDs: last.conversationIDs + [conversation.id])
            } else {
                groups.append(ConversationDateGroup(title: title, conversationIDs: [conversation.id]))
            }
        }
        return groups
    }
}

/// The question a delete asks, in one place for the Mac's sidebar.
enum ConversationDeletionWording {
    static func title(_ request: ConversationDeletionRequest) -> String {
        "Delete \u{201c}\(request.title)\u{201d}?"
    }

    static func message(_ request: ConversationDeletionRequest) -> String {
        request.stopsActiveResponse
            ? "This can't be undone. This also stops the reply."
            : "This can't be undone."
    }

    static let confirm = "Delete Chat"
}

// MARK: - macOS

#if os(macOS)
    /// The window's geometry, declared once. Opening the inspector divides
    /// the window; it never changes the outer frame.
    enum ConversationWorkspaceLayout {
        static let defaultWindowWidth: CGFloat = 1_120
        static let defaultWindowHeight: CGFloat = 720
        static let minimumWindowWidth: CGFloat = 960
        static let minimumWindowHeight: CGFloat = 560
        static let sidebarMinimumWidth: CGFloat = 200
        static let sidebarWidth: CGFloat = 240
        static let sidebarMaximumWidth: CGFloat = 360
        static let minimumConversationWidth: CGFloat = 380
        static let inspectorMinimumWidth: CGFloat = MRLayout.inspectorWidth.lowerBound
        static let inspectorIdealWidth: CGFloat = 360
        static let inspectorMaximumWidth: CGFloat = MRLayout.inspectorWidth.upperBound
        /// The inspector's bar in its title bar: the inspector's narrowest
        /// width less the title bar's margins.
        static let inspectorPanelBarWidth: CGFloat = inspectorMinimumWidth - 2 * MRSpace.s4
    }

    /// Reports the workspace minimum size during SwiftUI's zero-size minimum
    /// probe (used by `.windowResizability(.contentMinSize)`), while filling
    /// any concrete finite window frame, including narrow or short Window
    /// Tiling frames below the nominal minimum, so the root never centers an
    /// oversized child that clips off all four window edges.
    struct MacWindowMinimumSizeLayout: Layout {
        let minWidth: CGFloat
        let minHeight: CGFloat

        func sizeThatFits(
            proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
        ) -> CGSize {
            guard let child = subviews.first else {
                return CGSize(width: minWidth, height: minHeight)
            }
            let childSize = child.sizeThatFits(proposal)
            let width: CGFloat
            if let proposedWidth = proposal.width, proposedWidth > 0, proposedWidth.isFinite {
                width = proposedWidth
            } else if let proposedWidth = proposal.width, !proposedWidth.isFinite {
                width = childSize.width
            } else {
                width = max(childSize.width, minWidth)
            }
            let height: CGFloat
            if let proposedHeight = proposal.height, proposedHeight > 0, proposedHeight.isFinite {
                height = proposedHeight
            } else if let proposedHeight = proposal.height, !proposedHeight.isFinite {
                height = childSize.height
            } else {
                height = max(childSize.height, minHeight)
            }
            return CGSize(width: width, height: height)
        }

        func placeSubviews(
            in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
        ) {
            subviews.first?.place(
                at: bounds.origin,
                anchor: .topLeading,
                proposal: ProposedViewSize(width: bounds.width, height: bounds.height))
        }
    }

    /// Caps reported minimum and ideal width during AppKit
    /// `NSSplitViewController` `fittingSize` probes to `minimumWidth` while
    /// remaining completely transparent at every real finite column width. On
    /// macOS 26's Liquid Glass split view, `NSHostingView<ColumnView>` adds
    /// both sidebar and inspector safe-area insets to its child's minimum
    /// width, so even ~150 pt of child minimum width (e.g. a blocking notice or
    /// composer padding) inflates `S1` to `208 + 360 + 154 = 722 pt` and pushes
    /// `S0` (`722 + 360 = 1,082 pt`) past the 960 pt minimum window width when
    /// `.inspector` opens.
    struct MacFlexibleColumnWidthLayout: Layout {
        var minimumWidth: CGFloat = 0

        func sizeThatFits(
            proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
        ) -> CGSize {
            guard let child = subviews.first else { return .zero }
            let childSize = child.sizeThatFits(proposal)
            if let proposedWidth = proposal.width, proposedWidth > 1, proposedWidth.isFinite {
                return childSize
            }
            return CGSize(width: min(childSize.width, minimumWidth), height: childSize.height)
        }

        func placeSubviews(
            in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
        ) {
            subviews.first?.place(
                at: bounds.origin,
                anchor: .topLeading,
                proposal: ProposedViewSize(width: bounds.width, height: bounds.height))
        }
    }

    extension View {
        func macMainWindowFrame() -> some View {
            MacWindowMinimumSizeLayout(
                minWidth: ConversationWorkspaceLayout.minimumWindowWidth,
                minHeight: ConversationWorkspaceLayout.minimumWindowHeight
            ) {
                self
            }
        }
    }

    /// macOS 26's `NSSplitViewController` can expand the hosted split view's
    /// frame wider than `window.contentView.bounds` when `.inspector` opens at
    /// the minimum window width (960 pt), pushing the inspector past the
    /// window's trailing edge. Keep the split view and its visible panes
    /// clamped inside `window.contentView.bounds` asynchronously and with a
    /// strict per-state cap so AppKit never re-enters a constraint loop.
    struct MacSplitViewBoundsGuard: NSViewRepresentable {
        let isInspectorPresented: Bool

        final class GuardView: NSView {
            private struct ClampState: Equatable {
                let isInspectorPresented: Bool
                let width: Int
                let height: Int
            }

            var isInspectorPresented = false
            private weak var observedContentView: NSView?
            private weak var observedSplitView: NSSplitView?
            private var pendingWorkItem: DispatchWorkItem?
            private var pendingFollowUpWorkItem: DispatchWorkItem?
            private var lastState: ClampState?
            private var clampsInState = 0
            private var isClamping = false
            private static let maxClampsPerState = 2

            deinit {
                pendingWorkItem?.cancel()
                pendingFollowUpWorkItem?.cancel()
                NotificationCenter.default.removeObserver(self)
            }

            override func hitTest(_ point: NSPoint) -> NSView? { nil }
            override func isAccessibilityElement() -> Bool { false }

            override func viewDidMoveToWindow() {
                super.viewDidMoveToWindow()
                rebindObservers()
                scheduleClamp(includeFollowUp: true)
            }

            func scheduleClamp(includeFollowUp: Bool) {
                pendingWorkItem?.cancel()
                let work = DispatchWorkItem { [weak self] in
                    self?.performScheduledClamp()
                }
                pendingWorkItem = work
                DispatchQueue.main.async(execute: work)

                if includeFollowUp {
                    pendingFollowUpWorkItem?.cancel()
                    let followUp = DispatchWorkItem { [weak self] in
                        self?.performScheduledClamp()
                    }
                    pendingFollowUpWorkItem = followUp
                    DispatchQueue.main.asyncAfter(
                        deadline: .now() + .milliseconds(80), execute: followUp)
                }
            }

            private func performScheduledClamp() {
                rebindObservers()
                clampIfNeeded()
            }

            private func rebindObservers() {
                guard let contentView = window?.contentView else { return }
                let splitView = MacSplitViewBoundsGuard.findSplitView(in: contentView)

                guard
                    observedContentView !== contentView
                        || observedSplitView !== splitView
                else { return }

                NotificationCenter.default.removeObserver(self)
                observedContentView = contentView
                observedSplitView = splitView

                contentView.postsFrameChangedNotifications = true
                NotificationCenter.default.addObserver(
                    self, selector: #selector(handleGeometryChange),
                    name: NSView.frameDidChangeNotification, object: contentView)
                if let splitView {
                    splitView.postsFrameChangedNotifications = true
                    NotificationCenter.default.addObserver(
                        self, selector: #selector(handleGeometryChange),
                        name: NSView.frameDidChangeNotification, object: splitView)
                }
            }

            @objc private func handleGeometryChange(_ notification: Notification) {
                guard !isClamping else { return }
                scheduleClamp(includeFollowUp: false)
            }

            private func clampIfNeeded() {
                guard !isClamping, let contentView = window?.contentView else { return }
                let bounds = contentView.bounds
                guard bounds.width > 1, bounds.height > 1 else { return }

                let state = ClampState(
                    isInspectorPresented: isInspectorPresented,
                    width: Int(bounds.width.rounded()),
                    height: Int(bounds.height.rounded()))
                if state != lastState {
                    lastState = state
                    clampsInState = 0
                }
                guard clampsInState < Self.maxClampsPerState else { return }

                isClamping = true
                defer { isClamping = false }
                if MacSplitViewBoundsGuard.clampSplitViewIfOverflowing(
                    in: contentView, isInspectorPresented: isInspectorPresented)
                {
                    clampsInState += 1
                }
            }
        }

        func makeNSView(context: Context) -> GuardView {
            let view = GuardView(frame: .zero)
            view.isInspectorPresented = isInspectorPresented
            return view
        }

        func updateNSView(_ nsView: GuardView, context: Context) {
            let changed = nsView.isInspectorPresented != isInspectorPresented
            nsView.isInspectorPresented = isInspectorPresented
            if changed {
                nsView.scheduleClamp(includeFollowUp: true)
            }
        }

        @MainActor
        @discardableResult
        static func clampSplitViewIfOverflowing(
            in contentView: NSView, isInspectorPresented: Bool
        ) -> Bool {
            let splitViews = findAllSplitViews(in: contentView)
            guard let outerSplitView = splitViews.first,
                let rootSubview = directChild(of: contentView, containing: outerSplitView)
            else { return false }

            let contentBounds = contentView.bounds
            guard contentBounds.width > 1, contentBounds.height > 1 else { return false }

            let sidebarMin = ConversationWorkspaceLayout.sidebarMinimumWidth
            let inspectorMin = ConversationWorkspaceLayout.inspectorMinimumWidth
            let detailMin = min(
                ConversationWorkspaceLayout.minimumConversationWidth,
                max(160, contentBounds.width - sidebarMin - inspectorMin))

            let outerVisiblePanes = outerSplitView.arrangedSubviews.filter { !$0.isHidden }
            let rootOverflows =
                rootSubview.frame.minX < contentBounds.minX - 0.5
                || rootSubview.frame.maxX > contentBounds.maxX + 0.5
                || rootSubview.frame.width > contentBounds.width + 0.5
            let anySplitOverflows = splitViews.contains {
                $0.convert($0.bounds, to: contentView).maxX > contentBounds.maxX + 0.5
                    || $0.frame.width > contentBounds.width + 0.5
            }
            let trailingPaneOverflows: Bool
            if isInspectorPresented, outerVisiblePanes.count >= 2,
                let trailingPane = outerVisiblePanes.last
            {
                let trailingMaxX = maxTrailingX(in: trailingPane, relativeTo: contentView)
                trailingPaneOverflows =
                    trailingMaxX > contentBounds.maxX + 0.5
                    || trailingPane.frame.width < inspectorMin - 0.5
            } else {
                trailingPaneOverflows = false
            }

            guard rootOverflows || anySplitOverflows || trailingPaneOverflows else { return false }

            // Ensure detail / content split items can compress to the workspace's
            // declared minimum widths across both nested (outer 2-pane inspector +
            // inner 2-pane sidebar/detail) and flat 3-pane split views.
            let maxOuterContentMin = max(
                sidebarMin + detailMin,
                contentBounds.width - inspectorMin - outerSplitView.dividerThickness)
            for splitView in splitViews {
                guard let controller = splitView.delegate as? NSSplitViewController else { continue }
                if controller.splitViewItems.count >= 3 {
                    let detailItem = controller.splitViewItems[1]
                    if detailItem.minimumThickness == NSSplitViewItem.unspecifiedDimension
                        || detailItem.minimumThickness > detailMin
                    {
                        detailItem.minimumThickness = detailMin
                    }
                } else if splitView === outerSplitView, controller.splitViewItems.count == 2 {
                    let contentItem = controller.splitViewItems[0]
                    if contentItem.minimumThickness != NSSplitViewItem.unspecifiedDimension,
                        contentItem.minimumThickness > maxOuterContentMin
                    {
                        contentItem.minimumThickness = maxOuterContentMin
                    }
                } else if splitView !== outerSplitView, controller.splitViewItems.count == 2 {
                    let sidebarItem = controller.splitViewItems[0]
                    if sidebarItem.minimumThickness != NSSplitViewItem.unspecifiedDimension,
                        sidebarItem.minimumThickness > sidebarMin
                    {
                        sidebarItem.minimumThickness = sidebarMin
                    }
                    let detailItem = controller.splitViewItems[1]
                    if detailItem.minimumThickness != NSSplitViewItem.unspecifiedDimension,
                        detailItem.minimumThickness > detailMin
                    {
                        detailItem.minimumThickness = detailMin
                    }
                }
            }

            // Clamp every overflowing split view and its ancestor wrappers up to contentView.
            for splitView in splitViews {
                var ancestorChain: [NSView] = []
                var cursor: NSView? = splitView
                while let view = cursor, view !== contentView {
                    ancestorChain.append(view)
                    cursor = view.superview
                }
                for view in ancestorChain.reversed() {
                    guard let superview = view.superview else { continue }
                    let targetBounds = superview === contentView ? contentBounds : superview.bounds
                    if view.frame.minX < targetBounds.minX - 0.5
                        || view.frame.maxX > targetBounds.maxX + 0.5
                        || view.frame.width > targetBounds.width + 0.5
                    {
                        view.frame = NSRect(
                            x: targetBounds.minX,
                            y: targetBounds.minY,
                            width: targetBounds.width,
                            height: targetBounds.height)
                    }
                }
                splitView.adjustSubviews()
            }

            let updatedVisiblePanes = outerSplitView.arrangedSubviews.filter { !$0.isHidden }
            if isInspectorPresented, updatedVisiblePanes.count == 2 {
                let totalWidth = outerSplitView.bounds.width
                let dividerThickness = outerSplitView.dividerThickness
                let maxInspector = max(
                    inspectorMin, totalWidth - dividerThickness - sidebarMin - detailMin)
                let inspectorPane = updatedVisiblePanes[1]
                let childWidth = maxSubviewWidth(in: inspectorPane)
                let preferredInspector = max(inspectorPane.frame.width, childWidth)
                let targetInspector = min(
                    max(
                        preferredInspector > 1
                            ? preferredInspector : ConversationWorkspaceLayout.inspectorIdealWidth,
                        inspectorMin),
                    min(ConversationWorkspaceLayout.inspectorIdealWidth, maxInspector))
                let dividerX = max(0, totalWidth - targetInspector - dividerThickness)

                let stillOverflows =
                    maxTrailingX(in: inspectorPane, relativeTo: contentView)
                    > contentBounds.maxX + 0.5
                    || inspectorPane.frame.width < inspectorMin - 0.5
                if stillOverflows {
                    if let innerSplit = splitViews.dropFirst().first,
                        innerSplit.arrangedSubviews.filter({ !$0.isHidden }).count >= 2
                    {
                        innerSplit.setPosition(sidebarMin, ofDividerAt: 0)
                    }
                    outerSplitView.setPosition(dividerX, ofDividerAt: 0)
                    if maxTrailingX(in: inspectorPane, relativeTo: contentView)
                        > contentBounds.maxX + 0.5
                        || inspectorPane.frame.width < inspectorMin - 0.5
                    {
                        let minDividerX = max(0, totalWidth - inspectorMin - dividerThickness)
                        if minDividerX > dividerX + 0.5 {
                            outerSplitView.setPosition(minDividerX, ofDividerAt: 0)
                        }
                    }
                }
            } else if isInspectorPresented, updatedVisiblePanes.count >= 3 {
                let totalWidth = outerSplitView.bounds.width
                let dividerThickness = outerSplitView.dividerThickness
                let available = max(0, totalWidth - dividerThickness * 2)
                let maxInspector = max(inspectorMin, available - sidebarMin - detailMin)
                let targetInspector = min(
                    ConversationWorkspaceLayout.inspectorIdealWidth, maxInspector)
                let maxSidebar = max(sidebarMin, available - detailMin - targetInspector)
                let targetSidebar = min(ConversationWorkspaceLayout.sidebarWidth, maxSidebar)
                let trailingDividerX = totalWidth - targetInspector - dividerThickness

                let stillOverflows =
                    updatedVisiblePanes.last.map {
                        maxTrailingX(in: $0, relativeTo: contentView) > contentBounds.maxX + 0.5
                            || $0.frame.width < inspectorMin - 0.5
                    } ?? false
                if stillOverflows {
                    outerSplitView.setPosition(targetSidebar, ofDividerAt: 0)
                    outerSplitView.setPosition(trailingDividerX, ofDividerAt: 1)
                }
            }
            return true
        }

        @MainActor
        private static func maxTrailingX(in view: NSView, relativeTo coordinateView: NSView) -> CGFloat {
            var best = view.convert(view.bounds, to: coordinateView).maxX
            for child in view.subviews where !child.isHidden && child.bounds.width > 0 {
                best = max(best, maxTrailingX(in: child, relativeTo: coordinateView))
            }
            return best
        }

        @MainActor
        private static func maxSubviewWidth(in view: NSView) -> CGFloat {
            var best = view.bounds.width
            for child in view.subviews where !child.isHidden {
                best = max(best, child.bounds.width)
            }
            return best
        }

        @MainActor
        private static func findSplitView(in view: NSView) -> NSSplitView? {
            findAllSplitViews(in: view).first
        }

        @MainActor
        private static func findAllSplitViews(in view: NSView) -> [NSSplitView] {
            var found: [NSSplitView] = []
            if let split = view as? NSSplitView { found.append(split) }
            for child in view.subviews {
                found.append(contentsOf: findAllSplitViews(in: child))
            }
            return found
        }

        @MainActor
        private static func directChild(of parent: NSView, containing descendant: NSView) -> NSView?
        {
            var current: NSView? = descendant
            while let view = current {
                if view.superview === parent { return view }
                current = view.superview
            }
            return nil
        }
    }

    /// Sidebar, detail and inspector, in one window. Settings takes the whole
    /// window: its sections replace the chats in the sidebar, and Chats in
    /// the sidebar's toolbar comes back.
    struct MacRootView: View {
        @Environment(AppModel.self) private var model

        var body: some View {
            if model.isSettingsPresented {
                MacSettingsView()
            } else {
                chats
            }
        }

        /// The inspector sits on the split view, not on its detail, so it
        /// runs the window's full height with a title bar of its own (owner,
        /// 2026-12-11).
        private var chats: some View {
            NavigationSplitView {
                MacSidebar()
                    .navigationSplitViewColumnWidth(
                        min: ConversationWorkspaceLayout.sidebarMinimumWidth,
                        ideal: ConversationWorkspaceLayout.sidebarWidth,
                        max: ConversationWorkspaceLayout.sidebarMaximumWidth)
            } detail: {
                detail
            }
            .inspector(isPresented: inspectorPresented) {
                Group {
                    // Built only while shown: its toolbar items would
                    // otherwise join the window's with it closed.
                    if model.conversationPanel != nil, let id = openConversationID {
                        MacConversationInspector(conversationID: id)
                            .id(id)
                    }
                }
                .inspectorColumnWidth(
                    min: ConversationWorkspaceLayout.inspectorMinimumWidth,
                    ideal: ConversationWorkspaceLayout.inspectorIdealWidth,
                    max: ConversationWorkspaceLayout.inspectorMaximumWidth)
            }
            .background(alignment: .topLeading) {
                MacSplitViewBoundsGuard(isInspectorPresented: inspectorPresented.wrappedValue)
                    .frame(width: 0, height: 0)
            }
        }

        private var openConversationID: UUID? {
            guard case .conversation(let id) = model.destination, model.conversation(id) != nil
            else { return nil }
            return id
        }

        private var inspectorPresented: Binding<Bool> {
            Binding(
                get: { model.conversationPanel != nil && openConversationID != nil },
                set: { if !$0 { model.conversationPanel = nil } })
        }

        @ViewBuilder private var detail: some View {
            if case .conversation(let id) = model.destination, model.conversation(id) != nil {
                MacChatDetail(conversationID: id)
                    .id(id)
            } else {
                MacChatHome()
            }
        }
    }

    /// The chats grouped by date, with Settings at the foot. New Chat sits in
    /// the sidebar's toolbar beside the system sidebar button.
    private struct MacSidebar: View {
        @Environment(AppModel.self) private var model
        @State private var renamingID: UUID?
        @State private var renameText = ""
        @State private var pendingDeletion: ConversationDeletionRequest?
        @FocusState private var renameFieldFocused: Bool

        var body: some View {
            List(selection: selection) {
                ForEach(ConversationDateGroup.groups(model.conversations)) { group in
                    Section(group.title) {
                        ForEach(group.conversationIDs, id: \.self) { id in
                            if let conversation = model.conversation(id) {
                                row(conversation)
                                    .tag(id)
                            }
                        }
                    }
                }
            }
            .listStyle(.sidebar)
            .mrSettingsFooter { model.openSettings() }
            .animation(MRMotion.layout, value: model.conversations.map(\.id))
            .onDeleteCommand {
                if case .conversation(let id) = model.destination,
                    let conversation = model.conversation(id)
                {
                    requestDeletion(conversation)
                }
            }
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    MacNewChatButton()
                }
            }
            .confirmationDialog(
                pendingDeletion.map(ConversationDeletionWording.title) ?? "",
                isPresented: deletionConfirmationPresented,
                titleVisibility: .visible
            ) {
                if let request = pendingDeletion {
                    Button(ConversationDeletionWording.confirm, role: .destructive) {
                        pendingDeletion = nil
                        model.delete(request.id)
                    }
                }
                Button("Cancel", role: .cancel) { pendingDeletion = nil }
            } message: {
                if let request = pendingDeletion {
                    Text(ConversationDeletionWording.message(request))
                }
            }
        }

        @ViewBuilder private func row(_ conversation: Conversation) -> some View {
            if renamingID == conversation.id {
                TextField("Title", text: $renameText)
                    .textFieldStyle(.plain)
                    .focused($renameFieldFocused)
                    .onSubmit { commitRename(conversation.id) }
                    .onExitCommand { renamingID = nil }
                    .onChange(of: renameFieldFocused) { _, focused in
                        if !focused, renamingID == conversation.id { commitRename(conversation.id) }
                    }
                    .onAppear { renameFieldFocused = true }
            } else {
                ConversationRow(
                    conversation: conversation,
                    modelName: modelName(conversation),
                    isRunning: model.isRunning(conversation.id),
                    followsSelection: true)
                    .accessibilityIdentifier("conversation-row")
                    .contextMenu {
                        Button("Rename\u{2026}") { beginRename(conversation) }
                        Button("Delete\u{2026}", role: .destructive) {
                            requestDeletion(conversation)
                        }
                    }
            }
        }

        private var selection: Binding<UUID?> {
            Binding(
                get: {
                    if case .conversation(let id) = model.destination { return id }
                    return nil
                },
                set: { id in
                    if let id { model.openConversation(id) }
                })
        }

        private var deletionConfirmationPresented: Binding<Bool> {
            Binding(
                get: { pendingDeletion != nil },
                set: { if !$0 { pendingDeletion = nil } })
        }

        private func beginRename(_ conversation: Conversation) {
            renameText = conversation.title
            renamingID = conversation.id
        }

        private func commitRename(_ id: UUID) {
            let title = renameText.trimmingCharacters(in: .whitespacesAndNewlines)
            renamingID = nil
            guard !title.isEmpty, title != model.conversation(id)?.title else { return }
            model.rename(id, to: title)
        }

        private func requestDeletion(_ conversation: Conversation) {
            pendingDeletion = ConversationDeletionRequest(
                conversation, isRunning: model.isRunning(conversation.id))
        }

        private func modelName(_ conversation: Conversation) -> String {
            model.displayName(of: conversation.settings.model)
        }
    }

    /// New Chat: a button, and a button with a menu of the ready models when
    /// there are several.
    private struct MacNewChatButton: View {
        @Environment(AppModel.self) private var model

        var body: some View {
            let ready = model.readyModelChoices
            if ready.count > 1 {
                Menu {
                    ForEach(ready) { choice in
                        if let id = choice.modelID {
                            Button {
                                _ = model.newConversation(modelID: id)
                            } label: {
                                ModelPickerMenuItemLabel(
                                    baseName: choice.baseName,
                                    precisionTag: choice.precisionTag)
                            }
                        }
                    }
                } label: {
                    Label("New Chat", systemImage: "square.and.pencil")
                } primaryAction: {
                    _ = model.newConversation()
                }
                .help("New Chat")
                .disabled(!model.canCreateConversation)
                .accessibilityIdentifier("new-chat")
            } else {
                Button {
                    _ = model.newConversation()
                } label: {
                    Label("New Chat", systemImage: "square.and.pencil")
                }
                .help("New Chat")
                .disabled(!model.canCreateConversation)
                .accessibilityIdentifier("new-chat")
            }
        }
    }

    /// The open chat: its title and model in the window's title, Instruments
    /// and the inspector toggle trailing. The inspector is the split view's
    /// (`MacRootView`).
    private struct MacChatDetail: View {
        let conversationID: UUID
        @Environment(AppModel.self) private var model

        var body: some View {
            ConversationView(conversationID: conversationID)
                .navigationTitle(title)
                .navigationSubtitle(subtitle)
                .toolbarTitleMenu {
                    Button {
                        model.conversationPanel = .chatSettings
                    } label: {
                        Label(
                            AppModel.ConversationPanel.chatSettings.rawValue,
                            systemImage: AppModel.ConversationPanel.chatSettings.systemImage)
                    }
                }
                .toolbar {
                    ToolbarItemGroup(placement: .primaryAction) {
                        Button {
                            model.instrumentsReplyID = nil
                            model.conversationPanel =
                                model.conversationPanel == .instruments ? nil : .instruments
                        } label: {
                            // A label, so the toolbar's item has its name
                            // (the overflow menu and Customize Toolbar show
                            // it); its icon is the symbol that breathes.
                            Label {
                                Text(AppModel.ConversationPanel.instruments.rawValue)
                            } icon: {
                                MRInstrumentsSymbol(
                                    isWriting: model.runningConversationID == conversationID)
                            }
                        }
                        .help(AppModel.ConversationPanel.instruments.rawValue)
                        .accessibilityLabel(AppModel.ConversationPanel.instruments.rawValue)
                        .accessibilityIdentifier("toolbar-instruments")

                        Button {
                            model.conversationPanel =
                                model.conversationPanel == nil ? .chatSettings : nil
                        } label: {
                            Label(
                                ConversationPanelToggleStyle.title(
                                    isShown: model.conversationPanel != nil),
                                systemImage: ConversationPanelToggleStyle.symbolName)
                        }
                        .help(
                            ConversationPanelToggleStyle.title(
                                isShown: model.conversationPanel != nil))
                        .accessibilityIdentifier("toolbar-inspector")
                    }
                }
        }

        private var conversation: Conversation? { model.conversation(conversationID) }

        private var title: String { conversation?.title ?? Conversation.untitled }

        /// The chat's model, or the sample-data label on a review build.
        private var subtitle: String {
            if let notice = model.visualReviewNotice { return notice }
            guard let conversation else { return "" }
            return model.displayName(of: conversation.settings.model)
        }
    }

    /// Instruments and Chat Settings, one at a time, chosen in the
    /// inspector's own title bar (owner, 2026-12-11): Share and the
    /// segments are its toolbar, and the panel under them shows the
    /// inspector's surface, so the column is one surface top to bottom.
    struct MacConversationInspector: View {
        let conversationID: UUID
        @Environment(AppModel.self) private var model

        /// The toolbar item of Share and the segments.
        static let barItemID = "inspector-panel-bar"

        var body: some View {
            VStack(spacing: 0) {
                switch model.conversationPanel ?? .chatSettings {
                case .chatSettings:
                    ConversationSettingsView(conversationID: conversationID)
                case .instruments:
                    InstrumentPanelView(snapshot: model.runSnapshot(for: conversationID))
                }
            }
            .frame(maxHeight: .infinity, alignment: .top)
            .scrollContentBackground(.hidden)
            #if DEBUG
                .background(ConversationInspectorGeometryProbe())
                .background(MacWindowLayoutProbe(id: "inspector-content"))
            #endif
            .toolbar {
                // Share and the segments as the title bar's own controls,
                // each on its glass, not one capsule.
                ToolbarItem(id: Self.barItemID, placement: .automatic) {
                    ConversationPanelBar(conversationID: conversationID)
                        .frame(width: ConversationWorkspaceLayout.inspectorPanelBarWidth)
                        #if DEBUG
                            .background(MacWindowLayoutProbe(id: "inspector-panel-bar"))
                        #endif
                }
                .sharedBackgroundVisibility(.hidden)
            }
        }
    }

    #if DEBUG
        /// Hosted layout tests observe the inspector SwiftUI places in its
        /// column. This seam has no storage and is compiled out of Release.
        @MainActor
        enum ConversationInspectorLayoutObservation {
            static var onLayout: ((CGSize) -> Void)?
        }

        private struct ConversationInspectorGeometryProbe: View {
            var body: some View {
                GeometryReader { geometry in
                    Color.clear
                        .onAppear { report(geometry.size) }
                        .onChange(of: geometry.size) { _, size in report(size) }
                }
                .accessibilityHidden(true)
            }

            private func report(_ size: CGSize) {
                ConversationInspectorLayoutObservation.onLayout?(size)
            }
        }

        /// Lightweight AppKit marker view used by hosted layout tests to read
        /// exact window-coordinate frames across resize transitions. Compiled
        /// out of Release.
        struct MacWindowLayoutProbe: NSViewRepresentable {
            let id: String

            final class ProbeView: NSView {
                var probeID = ""

                override func hitTest(_ point: NSPoint) -> NSView? { nil }
                override func isAccessibilityElement() -> Bool { false }
            }

            func makeNSView(context: Context) -> ProbeView {
                let view = ProbeView()
                view.probeID = id
                return view
            }

            func updateNSView(_ view: ProbeView, context: Context) {
                view.probeID = id
            }
        }
    #endif

    /// The detail when no chat is open: one title, at most one line, one
    /// button.
    private struct MacChatHome: View {
        @Environment(AppModel.self) private var model

        var body: some View {
            content
                .navigationTitle("Chats")
                .navigationSubtitle(model.visualReviewNotice ?? "")
                .accessibilityIdentifier("chats-home")
        }

        @ViewBuilder private var content: some View {
            switch model.chatReadiness {
            case .ready(let id):
                ContentUnavailableView {
                    VStack(spacing: MRSpace.s3) {
                        mark(id)
                        Text("Chat with \(name(id))")
                    }
                } actions: {
                    Button("New Chat") { _ = model.newConversation(modelID: id) }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.large)
                }

            case .loadingCatalog:
                ProgressView()
                    .controlSize(.large)
                    .accessibilityLabel("Loading models")

            case .catalogUnavailable:
                ContentUnavailableView {
                    Label("Can't load models", systemImage: "wifi.exclamationmark")
                } description: {
                    Text("Check your connection.")
                } actions: {
                    Button("Try Again") { Task { await model.refreshPublishedModels() } }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.large)
                }

            case .scanningStorage:
                VStack(spacing: MRSpace.s3) {
                    ProgressView().controlSize(.large)
                    Text("Looking for models\u{2026}").mrTextStyle(.secondary)
                }
                .accessibilityElement(children: .combine)

            case .needsVerification(let id):
                ContentUnavailableView {
                    VStack(spacing: MRSpace.s3) {
                        mark(id)
                        Text("\(name(id)) needs a file check")
                    }
                } actions: {
                    Button("Check Files") { checkFiles(id) }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.large)
                        .disabled(model.installed.preferredArtifact(for: id) == nil)
                }

            case .needsStorage, .needsModel:
                ContentUnavailableView {
                    Label("Download a model to start.", systemImage: "square.stack.3d.up")
                } actions: {
                    Button("Browse Models") { model.openSettings(.models) }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.large)
                }
            }
        }

        private func mark(_ id: ModelID) -> some View {
            ModelPublisherMark(
                identity: .resolve(
                    modelID: id, displayName: name(id),
                    repositoryID: model.entry(id)?.descriptor.source.repo?.repoID),
                fallbackSystemName: "square.stack.3d.up",
                fallbackColor: .secondary,
                size: MRLayout.newChatMarkSize)
        }

        private func checkFiles(_ id: ModelID) {
            guard let artifact = model.installed.preferredArtifact(for: id) else { return }
            Task { await model.installed.verify(artifact, .full) }
        }

        private func name(_ id: ModelID) -> String {
            model.displayName(of: id)
        }
    }

    /// Settings in the window: its sections in the sidebar, the selected one
    /// beside them, following `AppModel.settingsSection` so that a route
    /// naming Models opens on Models. Chats, at the
    /// sidebar's foot, goes back, as does Escape.
    struct MacSettingsView: View {
        @Environment(AppModel.self) private var model

        var body: some View {
            NavigationSplitView {
                List(selection: selection) {
                    ForEach(SettingsSections.shown) { section in
                        Label(section.rawValue, systemImage: section.systemImage)
                            .tag(section)
                            .accessibilityIdentifier("settings-section-\(section.rawValue)")
                    }
                }
                .listStyle(.sidebar)
                .navigationSplitViewColumnWidth(
                    min: ConversationWorkspaceLayout.sidebarMinimumWidth,
                    ideal: ConversationWorkspaceLayout.sidebarWidth,
                    max: ConversationWorkspaceLayout.sidebarMaximumWidth)
                // Where Settings was in the chats' sidebar, the way back.
                .modifier(
                    SettingsFooter(
                        title: "Chats", systemImage: "chevron.backward",
                        identifier: "settings-done"
                    ) { model.closeSettings() })
                .background {
                    Button("") { model.closeSettings() }
                        .keyboardShortcut(.cancelAction)
                        .hidden()
                }
            } detail: {
                NavigationStack {
                    SettingsSectionView(section: shown)
                }
                .id(shown)
                .navigationSubtitle(model.visualReviewNotice ?? "")
            }
        }

        private var shown: AppModel.SettingsSection {
            SettingsSections.shown.contains(model.settingsSection) ? model.settingsSection : .general
        }

        private var selection: Binding<AppModel.SettingsSection?> {
            Binding(
                get: { shown },
                set: { if let section = $0 { model.settingsSection = section } })
        }
    }

    /// Acknowledgements, from the Help menu.
    struct AcknowledgementsWindow: View {
        var body: some View {
            NavigationStack {
                AcknowledgementsView()
            }
            .frame(minWidth: 420, idealWidth: 480, minHeight: 320, idealHeight: 420)
        }
    }
#endif

// MARK: - iOS

#if os(iOS)
    /// The review build's one line under the status bar.
    private struct SampleDataStrip: View {
        let text: String

        var body: some View {
            Text(text)
                .font(.footnote)
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .frame(maxWidth: .infinity, minHeight: 22)
                .background(
                    Color(uiColor: .secondarySystemFill).ignoresSafeArea(edges: .top))
                .accessibilityIdentifier("visual-review-preview-banner")
        }
    }

    /// The Chats list as the root, a stack, or a split view on an iPhone
    /// wide enough for one. There is no tab bar: Settings sits at the list's
    /// foot and opens as a sheet over it.
    struct PhoneRootView: View {
        @Environment(AppModel.self) private var model
        @Environment(\.horizontalSizeClass) private var horizontalSizeClass

        var body: some View {
            Group {
                if horizontalSizeClass == .regular {
                    RegularChatsRoot()
                } else {
                    CompactChatsRoot()
                }
            }
            .sheet(isPresented: settingsPresented) {
                SettingsSheet()
            }
        }

        private var settingsPresented: Binding<Bool> {
            Binding(
                get: { model.isSettingsPresented },
                set: { if !$0 { model.closeSettings() } })
        }
    }

    /// The iPad: one split view. The sidebar is the chat list, New Chat and
    /// the sidebar button in its top row and Settings at its foot; the detail
    /// is the open chat. Settings opens as a page-sized sheet with its own
    /// stack, so Models and a model's page have room, and closing it leaves a
    /// download running.
    ///
    /// Where the window has room for both (`ChatListPlacement`), the list is
    /// a column beside the chat and stays as the sidebar button left it.
    /// Where it has not, the list slides in over the chat, pushing the chat
    /// aside, and goes when a chat is chosen or started. Either way a swipe
    /// that starts anywhere on the chat brings the list in and takes it away,
    /// following the finger.
    ///
    /// At compact width (Slide Over, a narrow Split View) the split collapses
    /// to one column: the list, and the chat pushed over it, with Back.
    struct IPadRootView: View {
        @Environment(AppModel.self) private var model
        @Environment(\.horizontalSizeClass) private var horizontalSizeClass
        @Environment(\.accessibilityReduceMotion) private var reduceMotion
        /// The whole window's width, measured outside the split so opening the
        /// inspector or moving the list cannot move the decisions it feeds.
        @State private var windowWidth: CGFloat = 0
        @State private var compactColumn: NavigationSplitViewColumn = .sidebar
        /// What the sidebar button or a swipe last did where the list sits
        /// beside the chat.
        @State private var listShownBesideChat = true
        /// The same, kept with the scene across launches. A review launch
        /// neither restores nor records it.
        @SceneStorage("ipad-chat-list-beside-chat") private var storedListShownBesideChat = true
        /// Whether the list is in where it slides over the chat.
        @State private var listShownOverChat = false
        /// The split's own column. Hidden only while the list is away and
        /// still, so VoiceOver and the keyboard never reach a list off screen.
        @State private var columnVisibility: NavigationSplitViewVisibility = .all
        /// The list's position, 0 away and 1 in, while a finger or an
        /// animation moves it; nil when it rests.
        @State private var slideProgress: CGFloat?
        @State private var dragStart: CGFloat = 0
        /// Counts the moves, so a move that ends late cannot undo a newer one.
        @State private var moveGeneration = 0
        @State private var listWidth = IPadWorkspaceLayout.sidebarIdealWidth

        var body: some View {
            Color.clear
                .ignoresSafeArea()
                .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width in
                    windowWidth = width
                }
                .overlay(alignment: .leading) { split }
                .environment(\.conversationPanelPresentation, panelPresentation)
                .task(id: model.conversationNavigationActivationID) {
                    // The detail reads the destination directly, but the pending
                    // route must still be acknowledged: a scene that changes width
                    // class would otherwise carry an unacknowledged intent into
                    // the collapsed column and ignore the next Back.
                    await Task.yield()
                    model.activatePendingConversationNavigation()
                }
                .onChange(of: model.destination) { _, _ in showDetailWhenCollapsed() }
                // A chat the person chose or started, the open one included;
                // not the chat that takes a deleted one's place, which keeps
                // the list where the person is deleting.
                .onChange(of: model.chatBroughtToFrontID) { _, _ in
                    listAfterChoosingChat()
                }
                .focusedSceneValue(
                    \.chatListToggle,
                    slides
                        ? ChatListToggle(isShown: listShown) { moveList(shown: !listShown) }
                        : nil)
                .onChange(of: horizontalSizeClass, initial: true) { _, _ in
                    showDetailWhenCollapsed()
                    restList()
                }
                .onAppear {
                    guard model.persistsDefaults else { return }
                    listShownBesideChat = storedListShownBesideChat
                    restList()
                }
                .onChange(of: listShownBesideChat) { _, shown in
                    if model.persistsDefaults { storedListShownBesideChat = shown }
                }
                .onChange(of: placement) { _, _ in restList() }
                // The window is measured after the first layout: until then
                // nothing slides, and the list's place is decided once it is.
                .onChange(of: slides) { _, _ in restList() }
                .onChange(of: listCoversChat) { _, covers in
                    // The keyboard belongs to the chat under the list.
                    if covers { endEditing() }
                }
                .onChange(of: compactColumn) { _, column in
                    // Back in the collapsed column closes the chat it showed.
                    guard horizontalSizeClass == .compact, column == .sidebar else { return }
                    model.setConversationNavigationPath([])
                }
                .sheet(isPresented: settingsPresented) {
                    SettingsSheet()
                        .presentationSizing(.page)
                }
        }

        private var split: some View {
            let slide = ChatListSlide(
                windowWidth: windowWidth, listWidth: listWidth, placement: slidePlacement,
                progress: progress)
            let moving = slides && (slideProgress != nil || listCoversChat)
            return NavigationSplitView(
                columnVisibility: columnVisibilityBinding, preferredCompactColumn: $compactColumn
            ) {
                sidebar
            } detail: {
                detail
                    .toolbar {
                        if slides, !listShown {
                            ToolbarItem(placement: .topBarLeading) {
                                SidebarToggleButton(isShown: false) { moveList(shown: true) }
                            }
                        }
                    }
                    .overlay { scrim }
                    .accessibilityHidden(listCoversChat)
                    .gesture(
                        ChatListSwipeGesture(
                            isEnabled: slides, isListShown: listShown,
                            began: dragBegan, changed: dragChanged, ended: dragEnded,
                            cancelled: dragCancelled))
            }
            .navigationSplitViewStyle(.balanced)
            .frame(width: moving ? slide.splitWidth : nil)
            .offset(x: moving ? slide.offset : 0)
        }

        private var sidebar: some View {
            ConversationListView(
                openSettings: model.openSettings, isSidebar: true,
                hideSidebar: slides && listShown ? { moveList(shown: false) } : nil
            )
                .navigationBarTitleDisplayMode(.inline)
                .mrSettingsFooter { model.openSettingsRoot() }
                .toolbar(removing: .sidebarToggle)
                .navigationSplitViewColumnWidth(
                    min: IPadWorkspaceLayout.sidebarMinimumWidth,
                    ideal: IPadWorkspaceLayout.sidebarIdealWidth,
                    max: IPadWorkspaceLayout.sidebarMaximumWidth)
                .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width in
                    if width > 0, slideProgress == nil { listWidth = width }
                }
                .accessibilityAction(.escape) {
                    if listCoversChat { moveList(shown: false) }
                }
        }

        // MARK: The list's movement

        /// Over the chat, the chat darkens under the list and a tap on it
        /// takes the list away.
        @ViewBuilder private var scrim: some View {
            if slides, slidePlacement == .overChat, progress > 0 {
                Color.black.opacity(0.18 * progress)
                    .ignoresSafeArea()
                    .contentShape(Rectangle())
                    .onTapGesture { moveList(shown: false) }
                    .accessibilityHidden(true)
            }
        }

        /// The list moves only in a regular-width window that has been
        /// measured; the collapsed column has the system's Back instead.
        private var slides: Bool { horizontalSizeClass == .regular && windowWidth > 0 }

        private var placement: ChatListPlacement {
            ChatListPlacement.resolve(
                windowWidth: windowWidth,
                inspectorWidth: hasDetail && inspectorPresented.wrappedValue
                    ? IPadWorkspaceLayout.inspectorIdealWidth : 0)
        }

        /// How the list moves: over an open chat where there is no room for
        /// both, so the chat keeps its width; beside the empty detail always,
        /// so its New Chat stays whole on the screen.
        private var slidePlacement: ChatListPlacement { hasDetail ? placement : .besideChat }

        /// The list lies over the chat and the chat waits under it.
        private var listCoversChat: Bool {
            slides && slidePlacement == .overChat && listShown
        }

        private var listShown: Bool {
            placement == .besideChat ? listShownBesideChat : listShownOverChat
        }

        private var progress: CGFloat { slideProgress ?? (listShown ? 1 : 0) }

        private var moveAnimation: Animation? { reduceMotion ? nil : MRMotion.layout }

        /// The split shows its column as it sets up, whatever it was told.
        /// The reader cannot reach the split's own toggle (the App draws the
        /// button and owns the shortcut), so a change from the split is put
        /// back to what the list says.
        private var columnVisibilityBinding: Binding<NavigationSplitViewVisibility> {
            Binding(
                get: { columnVisibility },
                set: { visibility in
                    columnVisibility = visibility
                    guard slides else { return }
                    Task { @MainActor in
                        withTransaction(Transaction(animation: nil)) {
                            columnVisibility = restingVisibility
                        }
                    }
                })
        }

        private var restingVisibility: NavigationSplitViewVisibility {
            !slides || listShown || slideProgress != nil ? .all : .detailOnly
        }

        private func listAfterChoosingChat() {
            guard slides, hasDetail,
                !placement.listShownAfterChoosingChat(wasShown: listShown)
            else { return }
            moveList(shown: false)
        }

        /// Puts the list where it belongs after the window's width or class
        /// changed: without room it is in only while no chat is open.
        private func restList() {
            moveGeneration += 1
            slideProgress = nil
            if slides, placement == .overChat { listShownOverChat = !hasDetail }
            columnVisibility = restingVisibility
        }

        private func endEditing() {
            UIApplication.shared.sendAction(
                #selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
        }

        private func setListShown(_ shown: Bool) {
            if placement == .besideChat {
                listShownBesideChat = shown
            } else {
                listShownOverChat = shown
            }
        }

        /// The sidebar button, the shortcut, a choice of chat and the scrim.
        private func moveList(shown: Bool) {
            guard slides, shown != listShown || slideProgress != nil else { return }
            guard moveAnimation != nil else { return settle(shown: shown) }
            // Lay the list out just past the edge first, then slide it.
            withTransaction(Transaction(animation: nil)) {
                columnVisibility = .all
                if slideProgress == nil { slideProgress = listShown ? 1 : 0 }
            }
            let generation = moveGeneration
            Task { @MainActor in
                await Task.yield()
                guard generation == moveGeneration else { return }
                settle(shown: shown)
            }
        }

        /// Ends a move at `shown`, animated unless Reduce Motion is on, then
        /// lets the split rest with the column hidden if the list went away.
        private func settle(shown: Bool) {
            setListShown(shown)
            moveGeneration += 1
            let generation = moveGeneration
            let rest = {
                guard generation == moveGeneration else { return }
                withTransaction(Transaction(animation: nil)) {
                    slideProgress = nil
                    columnVisibility = shown ? .all : .detailOnly
                }
            }
            guard let animation = moveAnimation, slideProgress != nil else { return rest() }
            withAnimation(animation) {
                slideProgress = shown ? 1 : 0
            } completion: {
                rest()
            }
        }

        private func dragBegan() {
            moveGeneration += 1
            dragStart = progress
            withTransaction(Transaction(animation: nil)) {
                columnVisibility = .all
                slideProgress = dragStart
            }
        }

        private func dragChanged(_ translation: CGFloat) {
            withTransaction(Transaction(animation: nil)) {
                slideProgress = ChatListSlide.progress(
                    from: dragStart, translation: translation, listWidth: listWidth)
            }
        }

        private func dragEnded(_ translation: CGFloat, _ velocity: CGFloat) {
            let reached = ChatListSlide.progress(
                from: dragStart, translation: translation, listWidth: listWidth)
            settle(shown: ChatListSlide.settlesShown(progress: reached, velocity: velocity))
        }

        private func dragCancelled() {
            settle(shown: dragStart >= 0.5)
        }

        // MARK: Detail

        @ViewBuilder private var detail: some View {
            if case .conversation(let id) = model.destination, model.conversation(id) != nil {
                // The inspector belongs to this column and to no other
                // container: attached inside the phone's pushed page it
                // hosted its content there while closed (see
                // `ConversationView`). The band goes on the chat itself,
                // inside the inspector: outside it, its inset never reached
                // the transcript, and the first message lay under the band.
                ConversationView(conversationID: id)
                    .modifier(ReviewBand())
                    .inspector(isPresented: inspectorPresented) {
                        IPadConversationInspector(conversationID: id)
                    }
            } else {
                IOSChatHome()
                    .modifier(ReviewBand())
            }
        }

        private var hasDetail: Bool {
            if case .conversation(let id) = model.destination {
                return model.conversation(id) != nil
            }
            return false
        }

        private func showDetailWhenCollapsed() {
            compactColumn = hasDetail ? .detail : .sidebar
        }

        private var panelPresentation: ConversationPanelPresentation {
            ConversationPanelPresentation.resolve(
                horizontalSizeClass: horizontalSizeClass, windowWidth: windowWidth)
        }

        /// Shown only when this window has room for it. Narrowing the window
        /// hides the column without forgetting which segment it was on, so
        /// widening it again brings the same one back.
        private var inspectorPresented: Binding<Bool> {
            Binding(
                get: { panelPresentation == .sideBySide && model.conversationPanel != nil },
                set: { presented in
                    if !presented, panelPresentation == .sideBySide {
                        model.conversationPanel = nil
                    }
                })
        }

        private var settingsPresented: Binding<Bool> {
            Binding(
                get: { model.isSettingsPresented },
                set: { if !$0 { model.closeSettings() } })
        }
    }

    /// The review build's "Sample Data" on the iPad: a line at the top of the
    /// content column, over the column's own surface, so the sidebar runs to
    /// the window's top edge and the band adds no colour of its own.
    private struct ReviewBand: ViewModifier {
        @Environment(AppModel.self) private var model

        func body(content: Content) -> some View {
            content
                // The soft edge, as under the bar alone: under a bar and this
                // band the hard edge drew a hairline across the column.
                .scrollEdgeEffectStyle(.soft, for: .top)
                .safeAreaBar(edge: .top, spacing: 0) {
                    if let notice {
                        Text(notice)
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .frame(maxWidth: .infinity, minHeight: 22)
                            .accessibilityIdentifier("visual-review-preview-banner")
                    }
                }
        }

        private var notice: String? {
            #if DEBUG
                if model.reviewHidesBand { return nil }
            #endif
            return model.visualReviewNotice
        }
    }

    /// The compact stack binds directly to AppModel, so a notice, a
    /// running-reply shortcut and a restored destination drive the same path
    /// as taps.
    private struct CompactChatsRoot: View {
        @Environment(AppModel.self) private var model

        var body: some View {
            NavigationStack(path: path) {
                ConversationListView(openSettings: model.openSettings)
                    .mrSettingsCapsule {
                        model.openSettingsRoot()
                    }
                    .navigationDestination(for: UUID.self) { id in
                        ConversationView(conversationID: id)
                    }
            }
            .task(id: model.conversationNavigationActivationID) {
                // Let this lazily created stack finish its empty
                // initialization write, then acknowledge the route the App
                // asked for. Without it a New Chat on a model page created
                // the chat and left the screen where it was.
                await Task.yield()
                model.activatePendingConversationNavigation()
            }
        }

        private var path: Binding<[UUID]> {
            Binding(
                get: {
                    if case .conversation(let id) = model.destination { return [id] }
                    return []
                },
                set: model.setConversationNavigationPath)
        }
    }

    /// The Chats list at regular width on an iPhone: the list as the
    /// sidebar, the chat as the detail, and from 1,000 points of width a
    /// trailing inspector.
    private struct RegularChatsRoot: View {
        @Environment(AppModel.self) private var model
        @Environment(\.horizontalSizeClass) private var horizontalSizeClass
        /// The whole window's width, measured outside the split so opening the
        /// inspector or hiding the sidebar cannot move the decision it feeds.
        @State private var windowWidth: CGFloat = 0

        var body: some View {
            NavigationSplitView {
                ConversationListView(openSettings: model.openSettings, isSidebar: true)
                    .navigationBarTitleDisplayMode(.inline)
                    .mrSettingsFooter { model.openSettingsRoot() }
                    .navigationSplitViewColumnWidth(
                        min: IPadWorkspaceLayout.sidebarMinimumWidth,
                        ideal: IPadWorkspaceLayout.sidebarIdealWidth,
                        max: IPadWorkspaceLayout.sidebarMaximumWidth)
            } detail: {
                if case .conversation(let id) = model.destination,
                    model.conversation(id) != nil
                {
                    // The inspector belongs to this column and to no other
                    // container: attached inside the phone's pushed page it
                    // hosted its content there while closed (see
                    // `ConversationView`).
                    ConversationView(conversationID: id)
                        .inspector(isPresented: inspectorPresented) {
                            IPadConversationInspector(conversationID: id)
                        }
                } else {
                    IOSChatHome()
                }
            }
            .environment(\.conversationPanelPresentation, panelPresentation)
            .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width in
                windowWidth = width
            }
            .task(id: model.conversationNavigationActivationID) {
                // The split reads the destination directly, but the pending
                // route must still be acknowledged here: a scene that changes
                // width class would otherwise carry an unacknowledged intent
                // into the compact stack and ignore the next Back.
                await Task.yield()
                model.activatePendingConversationNavigation()
            }
        }

        private var panelPresentation: ConversationPanelPresentation {
            ConversationPanelPresentation.resolve(
                horizontalSizeClass: horizontalSizeClass, windowWidth: windowWidth)
        }

        /// Shown only when this window has room for it. Narrowing the window
        /// hides the column without forgetting which segment it was on, so
        /// widening it again brings the same one back.
        private var inspectorPresented: Binding<Bool> {
            Binding(
                get: { panelPresentation == .sideBySide && model.conversationPanel != nil },
                set: { presented in
                    if !presented, panelPresentation == .sideBySide {
                        model.conversationPanel = nil
                    }
                })
        }
    }

    /// Settings as a sheet: its pages in a grouped list, each pushed.
    private struct SettingsSheet: View {
        @Environment(AppModel.self) private var model

        var body: some View {
            NavigationStack(path: path) {
                SettingsContent()
                    .navigationBarTitleDisplayMode(.inline)
                    .toolbar {
                        ToolbarItem(placement: .confirmationAction) {
                            Button("Done") { model.closeSettings() }
                                .accessibilityIdentifier("settings-done")
                        }
                    }
                .navigationDestination(for: AppModel.SettingsSection.self) { section in
                    SettingsSectionView(section: section)
                }
            }
            .task(id: model.settingsNavigationActivationID) {
                // Let the new stack finish its initialization write before
                // acknowledging a direct route to one page.
                await Task.yield()
                model.activatePendingSettingsNavigation()
            }
        }

        private var path: Binding<[AppModel.SettingsSection]> {
            Binding(
                get: { model.settingsNavigationPath },
                set: model.setSettingsNavigationPath)
        }
    }

    /// The regular-width Chats detail when no chat is open: the same empty
    /// state the iPhone's Chats list draws.
    private struct IOSChatHome: View {
        @Environment(AppModel.self) private var model

        var body: some View {
            ChatsEmptyState(openSettings: model.openSettings)
        }
    }

    #if DEBUG
        /// Headless Simulator runs (`simctl`) cannot send menu-bar rotation
        /// events without GUI assistive permissions. In Debug review launches
        /// only, `-MinirunReviewOrientation landscape` rotates and resizes the
        /// host window to the screen's landscape dimensions so
        /// `NavigationSplitView`, `onGeometryChange` and `.inspector` lay out
        /// at full landscape width.
        private struct ReviewLandscapeWindowProbe: UIViewRepresentable {
            let enabled: Bool

            final class ProbeView: UIView {
                var enabled = false
                private var isApplying = false

                override func didMoveToWindow() {
                    super.didMoveToWindow()
                    applyIfNeeded()
                }

                override func layoutSubviews() {
                    super.layoutSubviews()
                    applyIfNeeded()
                }

                func applyIfNeeded() {
                    guard enabled, !isApplying, let window else { return }
                    let screenBounds = window.windowScene?.screen.bounds ?? window.bounds
                    guard screenBounds.height > screenBounds.width else { return }
                    let targetBounds = CGRect(
                        x: 0, y: 0, width: screenBounds.height, height: screenBounds.width)
                    let targetCenter = CGPoint(
                        x: screenBounds.width / 2, y: screenBounds.height / 2)
                    let targetTransform = CGAffineTransform(rotationAngle: .pi / 2)
                    if window.bounds != targetBounds || window.center != targetCenter
                        || window.transform != targetTransform
                    {
                        isApplying = true
                        window.transform = targetTransform
                        window.bounds = targetBounds
                        window.center = targetCenter
                        window.setNeedsLayout()
                        window.layoutIfNeeded()
                        isApplying = false
                    }
                }
            }

            func makeUIView(context: Context) -> ProbeView {
                let view = ProbeView()
                view.isUserInteractionEnabled = false
                view.backgroundColor = .clear
                view.enabled = enabled
                return view
            }

            func updateUIView(_ view: ProbeView, context: Context) {
                view.enabled = enabled
                DispatchQueue.main.async { view.applyIfNeeded() }
            }
        }
    #endif
#endif

// MARK: - Menus and shortcuts

/// The Mac's window scenes.
enum MinirunWindowID {
    static let main = "main"
    static let acknowledgements = "acknowledgements"
}

/// The menu commands, on the Mac and on an iPad with a keyboard. Every
/// toolbar item is also a command here.
struct MinirunCommands: Commands {
    let model: AppModel
    #if os(macOS)
        let updater: SoftwareUpdater
        @Environment(\.openWindow) private var openWindow
    #endif

    var body: some Commands {
        #if os(macOS)
            CommandGroup(replacing: .appInfo) {
                Button("About Minirun") { AboutPanel.show() }
            }
            CommandGroup(after: .help) {
                Button(AboutPresentation.acknowledgementsTitle) {
                    openWindow(id: MinirunWindowID.acknowledgements)
                }
            }
            // Directly under About Minirun, where every Mac app outside the
            // App Store puts it.
            CommandGroup(after: .appInfo) {
                Button(SoftwareUpdatePresentation.menuItemTitle) {
                    updater.checkForUpdates()
                }
                .disabled(!updater.canCheckForUpdates)
            }
        #else
            CommandGroup(replacing: .appSettings) {
                Button("Settings\u{2026}") { model.openSettingsRoot() }
                    .keyboardShortcut(",", modifiers: .command)
            }
        #endif
        #if os(macOS)
            CommandGroup(replacing: .appSettings) {
                Button("Settings\u{2026}") { model.openSettings() }
                    .keyboardShortcut(",", modifiers: .command)
            }
        #endif
        CommandGroup(replacing: .newItem) {
            Button("New Chat") { _ = model.newConversation() }
                .keyboardShortcut("n", modifiers: .command)
                .disabled(!model.canCreateConversation)
        }
        #if os(macOS)
            SidebarCommands()
        #endif
        CommandGroup(before: .toolbar) {
            #if os(iOS)
                ChatListSidebarCommand()
            #endif
            Button("Models") { model.openSettings(.models) }
                .keyboardShortcut("2", modifiers: .command)
            Button("Refresh Model List") {
                model.installed.refresh()
                Task { await model.refreshPublishedModels() }
            }
            .keyboardShortcut("r", modifiers: .command)
            Divider()
            Button(ConversationPanelToggleStyle.title(isShown: model.conversationPanel != nil)) {
                model.conversationPanel = model.conversationPanel == nil ? .chatSettings : nil
            }
            .keyboardShortcut("i", modifiers: [.option, .command])
            .disabled(!hasOpenChat)
            Button(AppModel.ConversationPanel.instruments.rawValue) {
                model.instrumentsReplyID = nil
                model.conversationPanel = .instruments
            }
            .keyboardShortcut("i", modifiers: [.option, .shift, .command])
            .disabled(!hasOpenChat)
            Button(AppModel.ConversationPanel.chatSettings.rawValue) {
                model.conversationPanel = .chatSettings
            }
            .disabled(!hasOpenChat)
            Divider()
        }
        CommandMenu("Chat") {
            Button("Stop Reply") { model.stopTurn() }
                .keyboardShortcut(".", modifiers: .command)
                .disabled(!model.run.isRunning || model.run.isStopping)
            Button("Regenerate Reply") {
                if case .conversation(let id) = model.destination {
                    model.regenerateLastTurn(in: id)
                }
            }
            .keyboardShortcut("r", modifiers: [.shift, .command])
            .disabled(model.run.isRunning || !hasOpenChat)
            thinkingMenu
        }
    }

    /// The open chat's thinking levels, the menu bar's way to the composer's
    /// control: the same levels, the current one checked, unavailable while
    /// a reply is written. Absent for a model that does not think.
    @ViewBuilder private var thinkingMenu: some View {
        if case .conversation(let id) = model.destination,
            let conversation = model.conversation(id),
            let current = model.thinkingLevel(in: conversation)
        {
            Divider()
            Picker(
                "Thinking",
                selection: Binding(
                    get: { current },
                    set: { model.setThinkingLevel($0, in: id) })
            ) {
                ForEach(model.thinkingLevels(for: conversation.settings.model)) { level in
                    Text(level.title).tag(level)
                }
            }
            .disabled(model.isRunning(id))
        }
    }

    /// A chat is open and in front.
    private var hasOpenChat: Bool {
        guard case .conversation = model.destination else { return false }
        return true
    }
}

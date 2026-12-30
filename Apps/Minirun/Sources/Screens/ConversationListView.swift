import MinirunKit
import SwiftUI

/// One chat, as a row: its title, then what answers it and when it last
/// moved. While a reply is being written the time gives way to "Writing…"
/// and a small ring shows the reply's progress.
struct ConversationRow: View {
    let conversation: Conversation
    let modelName: String
    var isRunning = false
    /// True in a sidebar that marks the open chat. The row's text uses the
    /// hierarchical label styles, which follow the selection either way.
    var followsSelection = false
    /// The pass in flight, for the ring while a reply is written.
    var progress: ComposerProgress?
    var now = Date()

    var body: some View {
        HStack(spacing: MRSpace.s3) {
            VStack(alignment: .leading, spacing: MRSpace.s0) {
                Text(ConversationTitle.display(conversation))
                    .font(MRTextStyle.headline.font)
                    .foregroundStyle(.primary)
                    .lineLimit(1)
                Text(subtitle)
                    .font(MRTextStyle.secondary.font)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            if isRunning {
                MRReplyRing(stage: progress?.stage ?? .reading(0), diameter: 18, lineWidth: 2)
                .tint(Color.accentColor)
                .accessibilityHidden(true)
                .transition(.opacity)
            }
        }
        .padding(.vertical, MRSpace.s0)
        .contentShape(Rectangle())
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(ConversationTitle.display(conversation))
        .accessibilityValue(
            isRunning
                ? "\(modelName), writing a reply"
                : "\(modelName), \(ChatRowTime.text(conversation.updatedAt, now: now))")
    }

    private var subtitle: String {
        isRunning
            ? "\(modelName), Writing\u{2026}"
            : "\(modelName), \(ChatRowTime.text(conversation.updatedAt, now: now))"
    }
}

/// When a chat last moved, as a list says it: the time today, "Yesterday",
/// the weekday within the week, then the date.
enum ChatRowTime {
    static func text(
        _ date: Date, now: Date = Date(), calendar: Calendar = .autoupdatingCurrent,
        locale: Locale = .autoupdatingCurrent
    ) -> String {
        var calendar = calendar
        calendar.locale = locale
        func formatted(_ template: String) -> String {
            let formatter = DateFormatter()
            formatter.locale = locale
            formatter.calendar = calendar
            formatter.timeZone = calendar.timeZone
            formatter.setLocalizedDateFormatFromTemplate(template)
            return formatter.string(from: date)
        }
        let days =
            calendar.dateComponents(
                [.day], from: calendar.startOfDay(for: date), to: calendar.startOfDay(for: now)
            ).day ?? 0
        switch days {
        case ...0:
            let formatter = DateFormatter()
            formatter.locale = locale
            formatter.calendar = calendar
            formatter.timeZone = calendar.timeZone
            formatter.dateStyle = .none
            formatter.timeStyle = .short
            return formatter.string(from: date)
        case 1:
            let formatter = DateFormatter()
            formatter.locale = locale
            formatter.calendar = calendar
            formatter.timeZone = calendar.timeZone
            formatter.dateStyle = .medium
            formatter.timeStyle = .none
            formatter.doesRelativeDateFormatting = true
            // The formatter says "Yesterday" against the clock, not against
            // `now`, so it is handed the clock's own yesterday: the word in
            // the person's language, for the day `now` calls yesterday.
            let yesterday = calendar.date(byAdding: .day, value: -1, to: Date()) ?? date
            return formatter.string(from: yesterday)
        case 2...6:
            return formatted("EEEE")
        default:
            if calendar.component(.year, from: date) == calendar.component(.year, from: now) {
                return formatted("dMMM")
            }
            return formatted("dMMMy")
        }
    }
}

/// Rename, as a small sheet with one field. The phone and the iPad rename in
/// a system alert instead (`ConversationListView`).
struct RenameConversationSheet: View {
    let conversationID: UUID
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @State private var title = ""

    var body: some View {
        NavigationStack {
            Form {
                TextField("Title", text: $title)
                    .accessibilityLabel("Title")
            }
            .formStyle(.grouped)
            .navigationTitle("Rename Chat")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Rename") {
                        model.rename(conversationID, to: title)
                        dismiss()
                    }
                    .disabled(title.trimmingCharacters(in: .whitespaces).isEmpty)
                }
            }
        }
        #if os(macOS)
            .frame(minWidth: 360, minHeight: 160)
        #else
            .presentationDetents([.medium])
            .presentationDragIndicator(.visible)
        #endif
        .onAppear {
            title = model.conversation(conversationID).map(ConversationTitle.display) ?? ""
        }
    }
}

/// What deleting a chat asks. The title and whether a reply is running are
/// taken when the person asks, so the question stays true while the list
/// moves behind it.
struct ConversationDeletionRequest: Identifiable, Equatable {
    let id: UUID
    let title: String
    let stopsActiveResponse: Bool

    init(_ conversation: Conversation, isRunning: Bool) {
        id = conversation.id
        title = ConversationTitle.display(conversation)
        stopsActiveResponse = isRunning
    }

    /// Delete “Why is the sky blue?”?
    var dialogTitle: String { "Delete \u{201C}\(title)\u{201D}?" }

    var message: String {
        stopsActiveResponse
            ? "This can't be undone. This also stops the reply."
            : "This can't be undone."
    }

    static let actionTitle = "Delete Chat"
}

enum EmptyChatsAction: Equatable, Sendable {
    case newChat
    case retryCatalog
    case models
    case checkFiles(ModelID)
}

struct EmptyChatsButton: Equatable, Sendable {
    let title: String
    let action: EmptyChatsAction
}

/// The empty Chats screen for each state of readiness: one title, at most
/// one line under it, one button. Derived from the same readiness that gates
/// creating a chat, so the button never offers what would be refused.
struct EmptyChatsPresentation: Equatable, Sendable {
    enum Figure: Equatable, Sendable {
        /// The model's mark, 56 points.
        case mark(ModelID)
        /// A progress indicator, while something is being found or loaded.
        case progress
        case none
    }

    let figure: Figure
    let title: String?
    let detail: String?
    let primary: EmptyChatsButton?

    var showsProgress: Bool { figure == .progress }

    init(readiness: ChatReadiness, modelName: (ModelID) -> String) {
        switch readiness {
        case .ready(let model):
            figure = .mark(model)
            title = "Chat with \(modelName(model))"
            detail = nil
            primary = EmptyChatsButton(title: "New Chat", action: .newChat)

        case .loadingCatalog:
            figure = .progress
            title = nil
            detail = nil
            primary = nil

        case .catalogUnavailable:
            figure = .none
            title = "Can't load models"
            detail = "Check your connection."
            primary = EmptyChatsButton(title: "Try Again", action: .retryCatalog)

        case .needsStorage, .needsModel:
            figure = .none
            title = "Download a model to start."
            detail = nil
            primary = EmptyChatsButton(title: "Browse Models", action: .models)

        case .scanningStorage:
            figure = .progress
            title = nil
            detail = "Looking for models\u{2026}"
            primary = nil

        case .needsVerification(let model):
            figure = .mark(model)
            title = "\(modelName(model)) needs a file check."
            detail = nil
            primary = EmptyChatsButton(title: "Check Files", action: .checkFiles(model))
        }
    }
}

#if os(iOS)
    /// The Chats list: the iPhone's root, and the iPad's sidebar.
    struct ConversationListView: View {
        let openSettings: (AppModel.SettingsSection) -> Void
        /// True in the iPad's sidebar. The rows are then a sidebar list
        /// grouped by date that marks the open chat, and the empty state is
        /// left to the detail column beside it.
        var isSidebar = false
        /// The iPad's Hide Sidebar, after New Chat in the top row, while the
        /// list is in.
        var hideSidebar: (() -> Void)? = nil
        @Environment(AppModel.self) private var model
        @Environment(\.accessibilityReduceMotion) private var reduceMotion
        @State private var query = ""
        @State private var isSearchOpen = false
        @State private var renaming: UUID?
        @State private var renameDraft = ""
        @State private var pendingDeletion: ConversationDeletionRequest?

        var body: some View {
            Group {
                if model.conversations.isEmpty {
                    if !isSidebar {
                        ChatsEmptyState(openSettings: openSettings)
                            .transition(.opacity)
                    } else {
                        Text("No Chats")
                            .mrTextStyle(.secondary)
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                            .transition(.opacity)
                    }
                } else if isSidebar {
                    sidebarList
                } else {
                    conversationList
                }
            }
            .animation(
                MRMotion.animation(.layout, reduceMotion: reduceMotion),
                value: model.conversations.isEmpty)
            .navigationTitle("Chats")
            .toolbar {
                if !isSearchOpen {
                    if !isSidebar, !model.conversations.isEmpty {
                        ToolbarItem(placement: .topBarTrailing) {
                            TopBarSearchButton(isOpen: $isSearchOpen, identifier: "chats-search")
                        }
                    }
                    ToolbarItem(placement: .topBarTrailing) { newChatButton }
                    if let hideSidebar {
                        ToolbarItem(placement: .topBarTrailing) {
                            SidebarToggleButton(isShown: true, action: hideSidebar)
                        }
                    }
                }
            }
            .alert("Rename Chat", isPresented: renamePresented) {
                TextField("Title", text: $renameDraft)
                Button("Cancel", role: .cancel) { renaming = nil }
                Button("Rename") {
                    if let id = renaming { model.rename(id, to: renameDraft) }
                    renaming = nil
                }
                .disabled(renameDraft.trimmingCharacters(in: .whitespaces).isEmpty)
            }
            .alert(
                pendingDeletion?.dialogTitle ?? "",
                isPresented: deletionPresented,
                presenting: pendingDeletion
            ) { request in
                Button(ConversationDeletionRequest.actionTitle, role: .destructive) {
                    pendingDeletion = nil
                    model.delete(request.id)
                }
                Button("Cancel", role: .cancel) { pendingDeletion = nil }
            } message: { request in
                Text(request.message)
            }
        }

        // MARK: Lists

        private var conversationList: some View {
            ScrollViewReader { proxy in
                conversationRows
                    .onChange(of: isSearchOpen) { _, open in
                        // The bar's height changes as the field takes its
                        // place; without this the first row sat under it.
                        guard open, let first = filtered.first?.id else { return }
                        Task {
                            try? await Task.sleep(for: .milliseconds(50))
                            proxy.scrollTo(first, anchor: .top)
                        }
                    }
            }
        }

        private var conversationRows: some View {
            List {
                ForEach(filtered) { conversation in
                    Button {
                        model.openConversation(conversation.id)
                    } label: {
                        ConversationRow(
                            conversation: conversation,
                            modelName: modelName(conversation),
                            isRunning: model.isRunning(conversation.id),
                            progress: progress(conversation))
                    }
                    .tint(.primary)
                    .accessibilityIdentifier("conversation-row")
                    .modifier(rowActions(conversation))
                }
            }
            .listStyle(.insetGrouped)
            .overlay { searchEmptyState }
            .modifier(TopBarSearch(text: $query, isOpen: $isSearchOpen))
            .animation(MRMotion.animation(.layout, reduceMotion: reduceMotion), value: rowIDs)
        }

        /// The iPad's sidebar: chats under Today, Yesterday, Previous 7 Days,
        /// then by month. A row selects its chat and the list marks it.
        private var sidebarList: some View {
            let chats = filtered
            let byID = Dictionary(chats.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
            return List(selection: sidebarSelection) {
                ForEach(ConversationDateGroup.groups(chats)) { group in
                    Section {
                        ForEach(group.conversationIDs.compactMap { byID[$0] }) { conversation in
                            // The system's selection: a grey platter under
                            // primary text, as in the Mac sidebar.
                            row(conversation, followsSelection: true)
                                .tag(conversation.id)
                                .accessibilityIdentifier("conversation-row")
                                .modifier(rowActions(conversation))
                        }
                    } header: {
                        Text(group.title).textCase(nil)
                    }
                }
            }
            .listStyle(.sidebar)
            .overlay { searchEmptyState }
            .searchable(text: $query)
            .animation(MRMotion.animation(.layout, reduceMotion: reduceMotion), value: rowIDs)
        }

        private func row(_ conversation: Conversation, followsSelection: Bool = false)
            -> some View
        {
            ConversationRow(
                conversation: conversation,
                modelName: modelName(conversation),
                isRunning: model.isRunning(conversation.id),
                followsSelection: followsSelection,
                progress: progress(conversation))
        }

        /// The ring's progress, for the chat whose reply is being written.
        private func progress(_ conversation: Conversation) -> ComposerProgress? {
            guard model.isRunning(conversation.id) else { return nil }
            return ComposerProgress(snapshot: model.runSnapshot(for: conversation.id))
        }

        @ViewBuilder private var searchEmptyState: some View {
            if filtered.isEmpty, !searchText.isEmpty {
                ContentUnavailableView.search(text: searchText)
            }
        }

        private var searchText: String { query }

        private var filtered: [Conversation] {
            let needle = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !needle.isEmpty else { return model.conversations }
            return model.conversations.filter { conversation in
                ConversationTitle.display(conversation).localizedStandardContains(needle)
                    || conversation.messages.contains { $0.text.localizedStandardContains(needle) }
            }
        }

        private var rowIDs: [UUID] { filtered.map(\.id) }

        private var sidebarSelection: Binding<UUID?> {
            Binding(
                get: {
                    if case .conversation(let id) = model.destination { return id }
                    return nil
                },
                set: { id in
                    if let id { model.openConversation(id) }
                })
        }

        // MARK: New Chat

        /// The screen's primary action. With several models ready, a long
        /// press lists them.
        @ViewBuilder private var newChatButton: some View {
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
                    _ = model.newReadyConversation()
                }
                .accessibilityIdentifier("chats-new-chat")
            } else {
                Button {
                    _ = model.newReadyConversation()
                } label: {
                    Label("New Chat", systemImage: "square.and.pencil")
                }
                .disabled(!model.canCreateReadyConversation)
                .accessibilityIdentifier("chats-new-chat")
            }
        }

        // MARK: Rename and delete

        private func rowActions(_ conversation: Conversation) -> ConversationRowActions {
            ConversationRowActions(
                rename: {
                    renameDraft = ConversationTitle.display(conversation)
                    renaming = conversation.id
                },
                delete: {
                    pendingDeletion = ConversationDeletionRequest(
                        conversation, isRunning: model.isRunning(conversation.id))
                })
        }

        private var renamePresented: Binding<Bool> {
            Binding(
                get: { renaming != nil },
                set: { if !$0 { renaming = nil } })
        }

        private var deletionPresented: Binding<Bool> {
            Binding(
                get: { pendingDeletion != nil },
                set: { if !$0 { pendingDeletion = nil } })
        }

        private func modelName(_ conversation: Conversation) -> String {
            model.displayName(of: conversation.settings.model)
        }
    }

    /// Rename and delete on a chat's row, by swipe and by context menu.
    private struct ConversationRowActions: ViewModifier {
        let rename: () -> Void
        let delete: () -> Void

        func body(content: Content) -> some View {
            content
                .swipeActions(edge: .trailing) {
                    Button("Delete", systemImage: "trash", role: .destructive, action: delete)
                        .tint(MRColor.failure)
                    Button("Rename", systemImage: "pencil", action: rename)
                        .tint(.gray)
                }
                .contextMenu {
                    Button("Rename\u{2026}", systemImage: "pencil", action: rename)
                    Button("Delete\u{2026}", systemImage: "trash", role: .destructive, action: delete)
                }
        }
    }

    /// Search on an iPhone list (owner, 2026-12-09): a magnifier in the top
    /// bar, beside the screen's other buttons, and no field until it is
    /// tapped. Then the bar gives way to the field, full width with Cancel
    /// beside it and the keyboard up; Cancel clears the query and gives the
    /// bar back.
    ///
    /// Not `.searchable`: on an iPhone the system puts that field at the foot
    /// of the screen in every placement, above the keyboard once it is up.
    struct TopBarSearch: ViewModifier {
        @Binding var text: String
        @Binding var isOpen: Bool
        var prompt: LocalizedStringKey = "Search"
        @FocusState private var isFocused: Bool

        func body(content: Content) -> some View {
            content
                .toolbar(isOpen ? .hidden : .automatic, for: .navigationBar)
                .safeAreaBar(edge: .top, spacing: 0) {
                    if isOpen {
                        HStack(spacing: MRSpace.s3) {
                            field
                            Button("Cancel", action: close)
                                .accessibilityIdentifier("search-cancel")
                        }
                        .padding(.horizontal, MRSpace.s4)
                        .padding(.vertical, MRSpace.s2)
                    }
                }
                .preference(key: TopBarSearchOpenKey.self, value: isOpen)
        }

        private var field: some View {
            HStack(spacing: MRSpace.s2) {
                Image(systemName: "magnifyingglass")
                    .foregroundStyle(.secondary)
                    .accessibilityHidden(true)
                TextField(prompt, text: $text)
                    .focused($isFocused)
                    .submitLabel(.search)
                    .autocorrectionDisabled()
                    .textInputAutocapitalization(.never)
                    .accessibilityIdentifier("search-field")
                    .task {
                        // Asked once the field is on screen; asked as it
                        // appears, the keyboard does not come up.
                        try? await Task.sleep(for: .milliseconds(150))
                        isFocused = true
                    }
                if !text.isEmpty {
                    Button {
                        text = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(.tertiary)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Clear")
                }
            }
            .padding(.horizontal, MRSpace.s3)
            .frame(maxWidth: .infinity, minHeight: 36)
            .background(Capsule().fill(Color(uiColor: .tertiarySystemFill)))
        }

        private func close() {
            text = ""
            isFocused = false
            isOpen = false
        }
    }

    /// True while a `TopBarSearch` below has its field open, so the Chats
    /// list's Settings can step aside for the keyboard.
    struct TopBarSearchOpenKey: PreferenceKey {
        static let defaultValue = false
        static func reduce(value: inout Bool, nextValue: () -> Bool) {
            value = value || nextValue()
        }
    }

    /// The magnifier that opens a `TopBarSearch` field.
    struct TopBarSearchButton: View {
        @Binding var isOpen: Bool
        let identifier: String

        var body: some View {
            Button {
                isOpen = true
            } label: {
                Label("Search", systemImage: "magnifyingglass")
            }
            .accessibilityIdentifier(identifier)
        }
    }

    /// The empty Chats screen, in one place and one wording: the iPhone's
    /// list and the iPad's detail column both draw it.
    struct ChatsEmptyState: View {
        let openSettings: (AppModel.SettingsSection) -> Void
        @Environment(AppModel.self) private var model

        var body: some View {
            let presentation = EmptyChatsPresentation(
                readiness: model.chatReadiness,
                modelName: { id in model.displayName(of: id) })
            ContentUnavailableView {
                VStack(spacing: MRSpace.s3) {
                    figure(presentation.figure)
                    if let title = checkTitle(presentation) ?? presentation.title {
                        Text(title)
                            .mrTextStyle(.title)
                            .multilineTextAlignment(.center)
                            .padding(.bottom, presentation.detail == nil ? MRSpace.s3 : 0)
                    }
                }
            } description: {
                if let progress = checkProgress(presentation) {
                    MRLinearProgress("Checking Files", fraction: progress)
                        .frame(maxWidth: 240)
                } else if let detail = presentation.detail {
                    Text(detail)
                }
            } actions: {
                if let primary = presentation.primary, checkProgress(presentation) == nil {
                    Button(primary.title) { perform(primary.action) }
                        .buttonStyle(.glassProminent)
                        .controlSize(.large)
                }
            }
            .accessibilityIdentifier("chats-empty-state")
        }

        @ViewBuilder private func figure(_ figure: EmptyChatsPresentation.Figure) -> some View {
            switch figure {
            case .mark(let id):
                ModelPublisherMark(
                    identity: .resolve(
                        modelID: id,
                        displayName: model.entry(id)?.descriptor.displayName ?? id.rawValue,
                        repositoryID: model.entry(id)?.descriptor.source.repo?.repoID),
                    fallbackSystemName: "cpu", fallbackColor: .secondary,
                    size: MRLayout.newChatMarkSize)
            case .progress:
                ProgressView()
                    .controlSize(.large)
            case .none:
                EmptyView()
            }
        }

        /// The model's file check, while it runs from here.
        private func checkProgress(_ presentation: EmptyChatsPresentation) -> Double? {
            guard case .checkFiles(let id) = presentation.primary?.action,
                let artifact = model.installed.preferredArtifact(for: id),
                model.installed.verificationInFlight == artifact.rootPath
            else { return nil }
            return model.installed.verificationProgress?.fraction ?? 0
        }

        private func checkTitle(_ presentation: EmptyChatsPresentation) -> String? {
            checkProgress(presentation) == nil ? nil : "Checking files\u{2026}"
        }

        private func perform(_ action: EmptyChatsAction) {
            switch action {
            case .newChat:
                _ = model.newReadyConversation()
            case .retryCatalog:
                Task { await model.refreshPublishedModels() }
            case .models:
                openSettings(.models)
            case .checkFiles(let id):
                guard let artifact = model.installed.preferredArtifact(for: id) else {
                    openSettings(.models)
                    return
                }
                Task { await model.installed.verify(artifact, .full) }
            }
        }
    }
#endif

/// `UUID` as a sheet item, so `sheet(item:)` can carry which chat is being
/// renamed without a second piece of state to keep in step.
extension UUID: @retroactive Identifiable {
    public var id: UUID { self }
}

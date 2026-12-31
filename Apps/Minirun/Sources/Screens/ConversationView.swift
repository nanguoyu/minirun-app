import MinirunKit
import SwiftUI

#if canImport(UIKit)
    import UIKit
#endif

/// A chat: the transcript, and the composer floating over it on glass.
///
/// The transcript carries words only. Speed and memory appear in one place
/// outside Instruments, the status line inside the composer's surface
/// (`ChatStatusLine`). A reply that needs the person says so in one notice
/// under it; something that blocks sending says so in one notice above the
/// composer.
struct ConversationView: View {
    let conversationID: UUID

    @Environment(AppModel.self) private var model
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var showingInstrumentsSheet = false
    @State private var showingSettingsSheet = false
    #if os(iOS)
        @State private var settingsSheetDetent: PresentationDetent = .large
        /// `.sideBySide` only inside a regular-width iPad window wide enough
        /// for the inspector; the phone always gets `.sheets`.
        @Environment(\.conversationPanelPresentation) private var panelPresentation
        /// The composer's top edge in global coordinates, where the page
        /// under it begins.
        @State private var composerTop: CGFloat?
    #endif
    @State private var pendingFileCheck: DiscoveredArtifact?
    /// The chat's model, while its page is open over a new chat whose model
    /// is still downloading.
    @State private var downloadPageModel: ModelID?
    @State private var scrollPosition = ScrollPosition()
    @State private var followsLatest = true
    @State private var userIsScrolling = false
    @State private var layerIsStalled = false
    /// The replies whose thinking row the reader opened, by message id.
    @State private var openThinkingRows: Set<UUID> = []
    /// This chat, while Instruments has been on screen at some moment of the
    /// reply it writes (`InstrumentsAutoOpen.Context.wasShownDuringReply`).
    /// Keyed by the chat because a window may show another chat in this view.
    @State private var replyWithInstrumentsShown: UUID?
    @FocusState private var composerFocused: Bool

    private var conversation: Conversation? { model.conversation(conversationID) }
    private var snapshot: RunSnapshot { model.runSnapshot(for: conversationID) }
    private var isRunning: Bool { model.isRunning(conversationID) }
    private var isStopping: Bool { model.isStopping(conversationID) }

    var body: some View {
        observedContent
            .onChange(of: isRunning) { wasRunning, running in
                guard wasRunning, !running else { return }
                announceFinishedReply()
            }
            .task(id: StallClock(isRunning: isRunning, snapshot: snapshot)) {
                layerIsStalled = false
                guard isRunning else { return }
                try? await Task.sleep(for: .seconds(MRMotion.stallThreshold))
                if !Task.isCancelled { layerIsStalled = true }
            }
            .sheet(isPresented: $showingInstrumentsSheet) { instrumentsSheet }
            .sheet(isPresented: $showingSettingsSheet) { settingsSheet }
            #if DEBUG
                .task { await runReviewAutomation() }
            #endif
            .sheet(
                isPresented: Binding(
                    get: { downloadPageModel != nil },
                    set: { if !$0 { downloadPageModel = nil } })
            ) {
                if let id = downloadPageModel { downloadPage(id) }
            }
            .alert(
                fileCheckTitle,
                isPresented: fileCheckPresented,
                presenting: pendingFileCheck
            ) { artifact in
                Button("Check Files") {
                    pendingFileCheck = nil
                    Task { await model.installed.verify(artifact, .full) }
                }
                Button("Cancel", role: .cancel) { pendingFileCheck = nil }
            } message: { artifact in
                Text("This reads \(MRFormat.size(artifact.expectedBytes ?? artifact.bytesOnDisk)).")
            }
    }

    private var observedContent: some View {
        content
            .background(MRColor.background)
            .navigationTitle(displayTitle)
            #if os(iOS)
                // The subtitle is drawn by the title button (`titleButton`).
                .navigationBarTitleDisplayMode(.inline)
                .toolbar { toolbar }
            #else
                .navigationSubtitle(subtitle)
            #endif
            // Instruments by itself (`InstrumentsAutoOpen`): what this chat
            // sees when its reply starts and when it ends.
            .onChange(of: isRunning) { _, running in
                if running, InstrumentsAutoOpen.opens(at: .replyStarted, in: autoOpenContext) {
                    showInstrumentsByItself()
                }
            }
            // Every reply starts unmarked, so a mark left by an earlier reply,
            // or by a reply that started while another chat was on screen,
            // never answers for this one.
            .onChange(of: model.runningConversationID) { _, running in
                guard let running else { return }
                replyWithInstrumentsShown =
                    running == conversationID && instrumentsOnScreen ? conversationID : nil
            }
            .onChange(of: instrumentsOnScreen) { _, shown in
                if shown, model.runningConversationID == conversationID {
                    replyWithInstrumentsShown = conversationID
                }
            }
            .onChange(of: model.endedReply) { _, ended in
                guard let ended, ended.conversationID == conversationID,
                    InstrumentsAutoOpen.opens(at: .replyEnded(ended.ending), in: autoOpenContext)
                else { return }
                showInstrumentsByItself()
            }
            #if os(iOS)
                // A keyboard command names a panel. Where there is no
                // inspector to show it in, the same command opens the sheet.
                .onChange(of: model.conversationPanel) { _, panel in
                    guard !isSideBySide, let panel else { return }
                    model.conversationPanel = nil
                    switch panel {
                    case .chatSettings: showChatSettings()
                    case .instruments: openInstruments()
                    }
                }
                // A sheet takes the keyboard with it, and closing the sheet
                // does not bring it back: the field has focus again only when
                // the person taps it.
                .onChange(of: showingInstrumentsSheet || showingSettingsSheet) { _, presented in
                    if presented { composerFocused = false }
                }
                .onChange(of: composerFocused) { _, focused in
                    if focused, showingInstrumentsSheet || showingSettingsSheet {
                        composerFocused = false
                    }
                }
                // A sheet opened in portrait moves into the inspector once the
                // window has room for it.
                .onChange(of: panelPresentation) { _, presentation in
                    guard presentation == .sideBySide else { return }
                    if showingInstrumentsSheet {
                        showingInstrumentsSheet = false
                        model.conversationPanel = .instruments
                    } else if showingSettingsSheet {
                        showingSettingsSheet = false
                        model.conversationPanel = .chatSettings
                    }
                }
                .sensoryFeedback(trigger: isRunning) { wasRunning, running in
                    wasRunning && !running && snapshot.state == .finished
                        ? .impact(weight: .light) : nil
                }
            #endif
    }

    #if DEBUG
        private func runReviewAutomation() async {
            // `-MinirunReviewChatSettings YES` opens Chat Settings for
            // review, as the chat's title does.
            guard !UserDefaults.standard.bool(forKey: "MinirunReviewChatSettings") else {
                try? await Task.sleep(for: .seconds(1))
                showChatSettings()
                return
            }
            // `-MinirunReviewInstruments YES` opens Instruments for
            // review, as the bar's button does; with
            // `-MinirunReviewInstrumentsReply <n>` on the chat's
            // n-th reply, as that reply's own button does.
            guard UserDefaults.standard.bool(forKey: "MinirunReviewInstruments") else { return }
            try? await Task.sleep(for: .seconds(1))
            let n = UserDefaults.standard.integer(forKey: "MinirunReviewInstrumentsReply")
            let replies: [Message] =
                conversation?.messages.filter { $0.role == .assistant } ?? []
            if n > 0, n <= replies.count {
                model.showReplyInInstruments(replies[n - 1].id)
            } else {
                openInstruments()
            }
        }
    #endif

    // MARK: Content

    @ViewBuilder private var content: some View {
        if let conversation {
            chat(conversation)
        } else {
            ContentUnavailableView {
                Text("This chat is no longer available.")
            }
        }
    }

    private func chat(_ conversation: Conversation) -> some View {
        let body = Group {
            if showsDownloadWait(conversation) {
                downloadWait(conversation)
            } else if showsIntroduction(conversation) {
                introduction(conversation)
            } else {
                transcript(conversation)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        #if os(macOS)
            return MacFlexibleColumnWidthLayout(minimumWidth: 24) {
                body
            }
            .safeAreaBar(edge: .bottom) {
                MacFlexibleColumnWidthLayout(minimumWidth: 0) {
                    composerArea(conversation)
                }
            }
            // Keyed by the chat, so a sidebar that swaps the chat in place counts
            // as opening it; after one turn of the run loop, so the field is in
            // its window when it is asked to take focus.
            .task(id: conversationID) {
                await Task.yield()
                focusComposerOnOpen(conversation)
            }
        #else
            return body
                .overlay { composerFloor }
                .safeAreaBar(edge: .bottom) { composerArea(conversation) }
                // Keyed by the chat, so a sidebar that swaps the chat in place counts
                // as opening it; after one turn of the run loop, so the field is in
                // its window when it is asked to take focus.
                .task(id: conversationID) {
                    await Task.yield()
                    focusComposerOnOpen(conversation)
                }
        #endif
    }

    private func showsIntroduction(_ conversation: Conversation) -> Bool {
        conversation.messages.isEmpty && !isRunning
    }

    /// A new chat whose model is still downloading: there is nothing to say
    /// to it yet, so the chat says when there will be, and opens the download.
    private func showsDownloadWait(_ conversation: Conversation) -> Bool {
        showsIntroduction(conversation)
            && !model.modelAvailability(for: conversation.settings.model).isAvailable
            && model.downloadPhase(of: conversation.settings.model) != nil
    }

    private func downloadWait(_ conversation: Conversation) -> some View {
        ContentUnavailableView {
            VStack(spacing: MRSpace.s3) {
                ModelPublisherMark(
                    identity: .resolve(
                        modelID: conversation.settings.model, displayName: modelName,
                        repositoryID: entry?.descriptor.source.repo?.repoID),
                    fallbackSystemName: "cpu", fallbackColor: .secondary,
                    size: MRLayout.newChatMarkSize)
                Text(modelName)
                    .multilineTextAlignment(.center)
            }
        } description: {
            Text(ChatDownloadWait.sentence(model: modelName))
        } actions: {
            MRActionButton(ChatDownloadWait.action) {
                downloadPageModel = conversation.settings.model
            }
            .accessibilityIdentifier("chat-download-wait-open")
        }
        // Its own element, so the identifier names the group and the button
        // keeps its own.
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("chat-download-wait")
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .transition(.opacity)
    }

    /// The model's page over the chat, with Done.
    private func downloadPage(_ id: ModelID) -> some View {
        NavigationStack {
            ModelDetailView(modelID: id)
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) {
                        Button("Done") { downloadPageModel = nil }
                    }
                }
        }
        #if os(macOS)
            .frame(minWidth: 480, minHeight: 560)
        #endif
    }

    /// A new chat says what will answer before anything is typed: the
    /// model's mark, its name and the memory it has, centred over the
    /// composer. Where that is taller than the room left (the largest text
    /// sizes, the keyboard up) it scrolls instead of shortening its words.
    private func introduction(_ conversation: Conversation) -> some View {
        ViewThatFits(in: .vertical) {
            introductionHeader(conversation)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            ScrollView {
                introductionHeader(conversation)
            }
            #if os(iOS)
                .scrollDismissesKeyboard(.interactively)
            #endif
        }
        .transition(.opacity)
    }

    private func introductionHeader(_ conversation: Conversation) -> some View {
        Button {
            showChatSettings()
        } label: {
            MRIdentityHeader(
                modelName,
                subtitle: "\(MRFormat.size(conversation.settings.memoryBudgetBytes)) of memory",
                markSize: MRLayout.newChatMarkSize
            ) {
                ModelPublisherMark(
                    identity: .resolve(
                        modelID: conversation.settings.model, displayName: modelName,
                        repositoryID: entry?.descriptor.source.repo?.repoID),
                    fallbackSystemName: "cpu", fallbackColor: .secondary,
                    size: MRLayout.newChatMarkSize)
            }
            .padding(MRSpace.s5)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(modelName)
        .accessibilityValue(
            "\(MRFormat.spokenSize(conversation.settings.memoryBudgetBytes)) of memory")
        .accessibilityIdentifier("chat-introduction")
    }

    // MARK: Transcript

    private func transcript(_ conversation: Conversation) -> some View {
        let latestReplyID = conversation.messages.last(where: { $0.role != .user })?.id
        return ScrollView {
            LazyVStack(alignment: .leading, spacing: 0) {
                ForEach(conversation.messages) { message in
                    let isLatest = message.id == latestReplyID && !isRunning
                        && conversation.messages.last?.id == message.id
                    MessageBlock(
                        message: message,
                        modelName: modelName,
                        thinkingMarkers: model.thinkingMarkers(
                            for: message.telemetry?.model ?? conversation.settings.model),
                        thinkingOpen: thinkingOpen(message.id),
                        isLatestReply: isLatest,
                        notice: ConversationNotices.reply(
                            message, modelName: modelName, device: ChatDevice.name,
                            isLatest: isLatest),
                        noticeActionEnabled: { action in
                            noticeActionEnabled(action, at: .reply, conversation)
                        },
                        onNoticeAction: { perform($0, at: .reply, in: conversation) },
                        // A failed reply's notice carries the fix; Regenerate
                        // beside it would be a second button for one thing.
                        onRegenerate: isLatest && message.namedError == nil
                            && model.canStartTurn(in: conversationID)
                            ? { model.regenerateLastTurn(in: conversationID) } : nil,
                        onShowInInstruments: MessageBlock.offersInstruments(message)
                            ? { model.showReplyInInstruments(message.id) } : nil)
                        .padding(.top, message.id == conversation.messages.first?.id ? 0 : MRSpace.turnGap)
                        .transition(
                            message.role == .user
                                ? MRMotion.messageTransition(reduceMotion: reduceMotion)
                                : .identity)
                        .id(message.id)
                }
                if showsPendingReply(conversation) {
                    pendingReply(conversation)
                        .padding(.top, conversation.messages.isEmpty ? 0 : MRSpace.turnGap)
                        .transition(.identity)
                        .id(Self.pendingID)
                }
            }
            .padding(.horizontal, transcriptMargin)
            .padding(.top, MRSpace.s4)
            .padding(.bottom, MRSpace.s5)
            .frame(maxWidth: MRLayout.chatColumnMaxWidth + 2 * transcriptMargin)
            .frame(maxWidth: .infinity)
            .animation(
                MRMotion.animation(.layout, reduceMotion: reduceMotion),
                value: conversation.messages.count)
        }
        .scrollPosition($scrollPosition)
        .defaultScrollAnchor(.bottom, for: .initialOffset)
        // A row the reader opened while the reply was written stays open
        // once the reply is kept; a new reply's row starts closed.
        .onChange(of: conversation.messages.last?.id) { _, kept in
            if let kept, openThinkingRows.remove(Self.pendingThinkingKey) != nil {
                openThinkingRows.insert(kept)
            }
        }
        .onChange(of: isRunning) { _, running in
            if running { openThinkingRows.remove(Self.pendingThinkingKey) }
        }
        #if os(iOS)
            .scrollDismissesKeyboard(.interactively)
            .scrollEdgeEffectStyle(.soft, for: .top)
        #endif
        .onScrollPhaseChange { _, phase in
            userIsScrolling = phase == .tracking || phase == .interacting || phase == .decelerating
        }
        .onScrollGeometryChange(for: TranscriptMetrics.self) { geometry in
            TranscriptMetrics(
                isAtBottom: geometry.visibleRect.maxY >= geometry.contentSize.height - 32,
                contentHeight: geometry.contentSize.height,
                bottomInset: geometry.contentInsets.bottom,
                containerHeight: geometry.containerSize.height)
        } action: { old, new in
            if new.isAtBottom {
                followsLatest = true
            } else if userIsScrolling {
                followsLatest = false
            }
            // The composer's height reaches the scroll view after the first
            // layout of a pushed chat, and the keyboard and the bars change
            // it later: a transcript that follows the latest text stays at
            // its end, above the composer, through each of them.
            let moved = new.contentHeight != old.contentHeight
                || new.bottomInset != old.bottomInset
                || new.containerHeight != old.containerHeight
            if moved, followsLatest, !userIsScrolling {
                scrollPosition.scrollTo(edge: .bottom)
            }
        }
    }

    private static let pendingID = "pending-reply"

    /// `-MinirunReviewThinkingRowOpen YES` draws every thinking row open,
    /// for review.
    private static var reviewOpensThinkingRows: Bool {
        #if DEBUG
            UserDefaults.standard.bool(forKey: "MinirunReviewThinkingRowOpen")
        #else
            false
        #endif
    }

    /// The thinking row of the reply being written, until it is kept.
    private static let pendingThinkingKey = UUID()

    /// Whether the reader opened the thinking row of the reply `id`. Rows
    /// open only when the reader opens them.
    private func thinkingOpen(_ id: UUID) -> Binding<Bool> {
        Binding(
            get: { Self.reviewOpensThinkingRows || openThinkingRows.contains(id) },
            set: { open in
                if open { openThinkingRows.insert(id) } else { openThinkingRows.remove(id) }
            })
    }

    private var transcriptMargin: CGFloat {
        #if os(iOS)
            MRSpace.screenMargin
        #else
            MRSpace.s5
        #endif
    }

    private func showsPendingReply(_ conversation: Conversation) -> Bool {
        isRunning
            || conversation.awaitsAnswer
                && (!PendingTurnView.visibleText(snapshot).isEmpty || liveNotice(conversation) != nil)
    }

    /// The reply being written, and under it the one notice the run raised
    /// before the reply was kept: the device getting hot, or why it ended.
    private func pendingReply(_ conversation: Conversation) -> some View {
        VStack(alignment: .leading, spacing: MRSpace.withinTurn) {
            PendingTurnView(
                snapshot: snapshot, isRunning: isRunning, modelName: modelName,
                thinkingMarkers: model.thinkingMarkers(for: conversation.settings.model),
                thinks: model.thinkingLevel(in: conversation)?.thinks == true,
                thinkingOpen: thinkingOpen(Self.pendingThinkingKey))
            if let notice = liveNotice(conversation) {
                noticeView(notice, at: .reply, in: conversation)
                    .mrNoticeTransition()
            }
        }
        .animation(
            MRMotion.animation(.layout, reduceMotion: reduceMotion),
            value: liveNotice(conversation))
    }

    private func liveNotice(_ conversation: Conversation) -> UserNotice? {
        if isRunning { return snapshot.runningNotice(device: ChatDevice.name) }
        guard conversation.awaitsAnswer else { return nil }
        if case .refused(let error) = snapshot.state {
            return error.notice(modelName: modelName, device: ChatDevice.name)
                .with(details: error.description)
        }
        return snapshot.fault?.notice(modelName: modelName, device: ChatDevice.name)
    }

    private func noticeView(
        _ notice: UserNotice, at place: ChatNoticePlace, in conversation: Conversation
    ) -> some View {
        MRNotice(
            notice,
            isActionEnabled: notice.action.map {
                noticeActionEnabled($0, at: place, conversation)
            } ?? true
        ) { perform($0, at: place, in: conversation) }
    }

    // MARK: Composer

    /// The composer's thinking control, for a chat whose model's runtime
    /// declares levels.
    private func composerThinking(_ conversation: Conversation) -> ComposerThinking? {
        guard let current = model.thinkingLevel(in: conversation) else { return nil }
        let id = conversation.id
        return ComposerThinking(
            levels: model.thinkingLevels(for: conversation.settings.model),
            current: current,
            isEnabled: !isRunning,
            choose: { model.setThinkingLevel($0, in: id) })
    }

    private func composerArea(_ conversation: Conversation) -> some View {
        @Bindable var model = model
        let plan = model.budgetPlan(for: conversation)
        // The download's empty state says why the chat waits; a notice above
        // the composer would say it twice.
        let notice =
            showsDownloadWait(conversation) ? nil : blockingNotice(conversation, plan: plan)
        return GlassEffectContainer(spacing: MRSpace.s3) {
            VStack(spacing: MRSpace.s2) {
                if !followsLatest, !showsIntroduction(conversation) {
                    latestButton
                        .transition(.opacity)
                }
                if let notice {
                    noticeView(notice, at: .composer, in: conversation)
                        .padding(.horizontal, MRSpace.s2)
                        .mrNoticeTransition()
                        #if os(macOS) && DEBUG
                            .background(MacWindowLayoutProbe(id: "composer-blocking-notice"))
                        #endif
                }
                ConversationComposerBar(
                    text: Binding(
                        get: { model.drafts[conversationID] ?? "" },
                        set: { model.setDraft($0, in: conversationID) }),
                    isRunning: isRunning,
                    isStopping: isStopping,
                    canSend: canSend(conversation),
                    progress: ringProgress,
                    isStalled: layerIsStalled,
                    status: statusLine(conversation, plan: plan),
                    focus: $composerFocused,
                    thinking: composerThinking(conversation),
                    onSend: { send(conversation) },
                    onStop: { model.stopTurn() },
                    onOpenChatSettings: { showChatSettings() },
                    onOpenInstruments: { openInstruments() })
                    #if os(macOS) && DEBUG
                        .background(MacWindowLayoutProbe(id: "composer-bar"))
                    #endif
                    #if os(iOS)
                        .onGeometryChange(for: CGFloat.self) { $0.frame(in: .global).minY } action: {
                            composerTop = $0
                        }
                    #endif
            }
            .animation(MRMotion.animation(.layout, reduceMotion: reduceMotion), value: notice)
            .animation(MRMotion.animation(.quick, reduceMotion: reduceMotion), value: followsLatest)
        }
        .padding(.horizontal, composerMargin)
        .padding(.bottom, MRLayout.floatingFoot)
        .frame(maxWidth: MRLayout.chatColumnMaxWidth + 2 * composerMargin)
        .frame(maxWidth: .infinity)
    }

    #if os(iOS)
        /// The page under the composer, from its top to the screen's edge:
        /// the transcript scrolls away behind it, and nothing of it shows
        /// between the composer and the edge. It lies over the transcript
        /// and under the composer's bar, across the whole screen, because
        /// the bar's own frame ends where the home indicator's strip begins
        /// and nothing inside it can reach past that.
        private var composerFloor: some View {
            GeometryReader { proxy in
                let start = (composerTop ?? .infinity) - proxy.frame(in: .global).minY
                MRColor.background
                    .frame(height: max(0, proxy.size.height - start))
                    .frame(maxHeight: .infinity, alignment: .bottom)
            }
            .ignoresSafeArea()
            .allowsHitTesting(false)
            .accessibilityHidden(true)
        }
    #endif

    private var composerMargin: CGFloat {
        #if os(iOS)
            MRSpace.s3
        #else
            MRSpace.s5
        #endif
    }

    /// Back to the newest text, once the person has scrolled away from it.
    private var latestButton: some View {
        Button {
            followsLatest = true
            withAnimation(MRMotion.animation(.layout, reduceMotion: reduceMotion)) {
                scrollPosition.scrollTo(edge: .bottom)
            }
        } label: {
            Label("Latest", systemImage: "arrow.down")
                .labelStyle(.iconOnly)
                .fontWeight(.semibold)
        }
        .buttonStyle(.glass)
        .buttonBorderShape(.circle)
        .controlSize(.large)
        .accessibilityIdentifier("chat-latest")
    }

    private func blockingNotice(_ conversation: Conversation, plan: BudgetPlan? = nil) -> UserNotice? {
        let resolvedPlan = plan ?? model.budgetPlan(for: conversation)
        return ConversationNotices.blocking(
            ConversationNotices.BlockingInput(
                awaitingCatalog: model.isAwaitingCatalogEntry(for: conversation.settings.model),
                availability: model.modelAvailability(for: conversation.settings.model),
                modelName: modelName,
                driveName: unavailableDriveName(for: conversation.settings.model),
                busy: model.runBusyNotice(for: conversationID),
                budgetRefusal: resolvedPlan?.refusal,
                readAheadRefusal: resolvedPlan?.readAheadRefusal,
                preparation: model.runPreparationNotice(for: conversationID),
                writeError: model.conversationWriteError,
                storageError: model.conversationStorageError,
                device: ChatDevice.name))
    }

    /// The drive a model lives on, while that drive is away.
    private func unavailableDriveName(for id: ModelID) -> String? {
        model.installed.report.locations
            .first { location in
                !location.isMounted && location.artifacts.contains { $0.model == id }
            }?
            .displayName
    }

    private func canSend(_ conversation: Conversation) -> Bool {
        guard
            !(model.drafts[conversationID] ?? "").trimmingCharacters(
                in: .whitespacesAndNewlines
            ).isEmpty
        else { return false }
        return model.canStartTurn(in: conversationID) && model.canRun(conversation)
    }

    private func send(_ conversation: Conversation) {
        guard canSend(conversation) else { return }
        followsLatest = true
        model.send(model.drafts[conversationID] ?? "", in: conversationID)
        #if os(iOS)
            // The reply is what the person waits for next; the keyboard
            // goes, and stays gone until the field is tapped again.
            composerFocused = false
        #endif
    }

    /// The field takes focus when a chat opens with nothing in it yet, so a
    /// new chat is ready for typing. Never at any other moment: not when a
    /// reply finishes, not when a sheet closes.
    private func focusComposerOnOpen(_ conversation: Conversation) {
        #if os(macOS)
            let isMac = true
        #else
            let isMac = false
        #endif
        if ComposerFocusOnOpen.focuses(
            isMac: isMac,
            isEmpty: conversation.messages.isEmpty,
            isRunning: isRunning,
            isBlocked: blockingNotice(conversation) != nil,
            isSheetOpen: showingInstrumentsSheet || showingSettingsSheet)
        {
            composerFocused = true
        }
    }

    // MARK: Status line and Stop ring

    private var ringProgress: ComposerProgress {
        ComposerProgress(snapshot: snapshot)
    }

    private func statusLine(_ conversation: Conversation, plan: BudgetPlan? = nil) -> ChatStatusLine {
        let limit = conversation.settings.memoryBudgetBytes
        let live: ChatStatusLine.Live? =
            isRunning
            ? ChatStatusLine.Live(snapshot: snapshot, limitBytes: limit) : nil
        let lastReply = conversation.messages.last { $0.role != .user }
        let resolvedPlan = plan ?? model.budgetPlan(for: conversation)
        return ChatStatusLine.resolve(
            modelName: modelName,
            limitBytes: limit,
            live: live,
            lastReply: lastReply?.telemetry,
            contextFraction: ChatStatusLine.contextFraction(
                promptTokens: model.preparedPromptTokenCount(for: conversationID),
                generatedTokens: isRunning
                    ? snapshot.tokensCompleted
                    : (conversation.messages.last.map { $0.role != .user } == true
                        ? conversation.messages.last?.tokenIDs.count ?? 0 : 0),
                ceiling: resolvedPlan?.conversationTokenCeiling))
    }

    // MARK: Actions

    private func noticeActionEnabled(
        _ action: UserNotice.Action, at place: ChatNoticePlace, _ conversation: Conversation
    ) -> Bool {
        switch (action, place) {
        case (.tryAgain, .reply): return model.canStartTurn(in: conversationID)
        case (.tryAgain, .composer):
            return model.conversationWriteError != nil || canSend(conversation)
        case (.stop, _):
            #if os(macOS)
                return Self.stopNoticeActionEnabled(
                    isRunning: isRunning,
                    isStopping: isStopping,
                    isLocalAPIServerGenerating: model.isLocalAPIServerGenerating)
            #else
                return Self.stopNoticeActionEnabled(
                    isRunning: isRunning, isStopping: isStopping)
            #endif
        default: return true
        }
    }

    static func stopNoticeActionEnabled(
        isRunning: Bool, isStopping: Bool, isLocalAPIServerGenerating: Bool = false
    ) -> Bool {
        (isRunning && !isStopping) || isLocalAPIServerGenerating
    }

    private func perform(
        _ action: UserNotice.Action, at place: ChatNoticePlace, in conversation: Conversation
    ) {
        switch action {
        case .tryAgain:
            if place == .reply {
                model.regenerateLastTurn(in: conversationID)
            } else if model.runPreparationNotice(for: conversationID) != nil {
                send(conversation)
            } else {
                model.update(conversationID) { _ in }
            }
        case .checkFiles:
            beginFileCheck(for: conversation.settings.model)
        case .openModel, .openModels, .downloadAgain, .updateDownload:
            model.openSettings(.models)
        case .chatSettings:
            showChatSettings()
        case .showInInstruments:
            openInstruments()
        case .stop:
            model.stopTurn()
        case .newChat:
            _ = model.newConversation(modelID: conversation.settings.model)
        case .useMemory(let bytes):
            model.setBudget(bytes, in: conversationID)
        case .useAutomaticReadAhead:
            model.update(conversationID) { $0.settings.deterministicReadAheadLayers = nil }
        case .show:
            model.openRunningConversation()
        case .resume, .chooseFolder, .addFolder:
            break
        }
    }

    /// Checking every file reads the whole model, so it is asked first. With
    /// no copy on a connected drive, Models is the next place to look.
    private func beginFileCheck(for id: ModelID) {
        guard let artifact = model.installed.preferredArtifact(for: id) else {
            model.openSettings(.models)
            return
        }
        pendingFileCheck = artifact
    }

    private var fileCheckTitle: String { "Check \(modelName)'s files?" }

    private var fileCheckPresented: Binding<Bool> {
        Binding(
            get: { pendingFileCheck != nil },
            set: { if !$0 { pendingFileCheck = nil } })
    }

    private func showChatSettings() {
        #if os(macOS)
            model.conversationPanel = .chatSettings
        #else
            composerFocused = false
            if isSideBySide {
                model.conversationPanel = .chatSettings
            } else {
                settingsSheetDetent = .large
                showingSettingsSheet = true
            }
        #endif
    }

    private func openInstruments() {
        #if os(macOS)
            model.conversationPanel = .instruments
        #else
            composerFocused = false
            if isSideBySide {
                model.conversationPanel = .instruments
            } else {
                showingInstrumentsSheet = true
            }
        #endif
    }

    // MARK: Instruments by itself

    /// Instruments with no tap, on the reply being written or the one that
    /// just ended. Beside the chat it leaves the keyboard where it is.
    private func showInstrumentsByItself() {
        model.instrumentsReplyID = nil
        #if os(macOS)
            model.conversationPanel = .instruments
        #else
            if isSideBySide {
                model.conversationPanel = .instruments
            } else {
                showingInstrumentsSheet = true
            }
        #endif
    }

    /// Whether Instruments is on screen for this chat.
    private var instrumentsOnScreen: Bool {
        #if os(macOS)
            model.conversationPanel == .instruments
        #else
            showingInstrumentsSheet || (isSideBySide && model.conversationPanel == .instruments)
        #endif
    }

    /// What `InstrumentsAutoOpen` needs to know of this chat now.
    private var autoOpenContext: InstrumentsAutoOpen.Context {
        #if os(macOS)
            let presentation = InstrumentsAutoOpen.Presentation.beside
            let isBusy = false
        #else
            let presentation: InstrumentsAutoOpen.Presentation = isSideBySide ? .beside : .sheet
            let isBusy =
                composerFocused || showingSettingsSheet || downloadPageModel != nil
                || pendingFileCheck != nil || model.isSettingsPresented
        #endif
        return InstrumentsAutoOpen.Context(
            isOn: model.showsInstrumentsAfterReply,
            presentation: presentation,
            wasShownDuringReply: replyWithInstrumentsShown == conversationID,
            isBusy: isBusy)
    }

    /// VoiceOver hears a finished reply once, whole, the way Messages reads
    /// a message that arrives. The words were not announced as they came.
    private func announceFinishedReply() {
        guard snapshot.state == .finished, let conversation else { return }
        // The answer, not the reasoning before it.
        let parts = ReplyParts(
            PendingTurnView.writtenText(snapshot),
            markers: model.thinkingMarkers(for: conversation.settings.model),
            thought: model.thinkingLevel(in: conversation)?.thinks == true)
        let text = ReplyText.shown(parts.answer)
        let spoken = text.isEmpty
            ? (parts.endedBeforeAnswer ? ThinkingRowText.endedBeforeAnswer : "")
            : MRAnswerMarkdown.spokenText(text)
        guard !spoken.isEmpty else { return }
        var announcement = AttributedString(spoken)
        announcement.accessibilitySpeechAnnouncementPriority = .low
        AccessibilityNotification.Announcement(announcement).post()
    }

    // MARK: Bar

    private var entry: CatalogEntry? {
        conversation.flatMap { model.entry($0.settings.model) }
    }

    private var modelName: String {
        guard let conversation else { return "" }
        return model.displayName(of: conversation.settings.model)
    }

    private var displayTitle: String {
        conversation.map(ConversationTitle.display) ?? ConversationTitle.newChat
    }

    /// "Qwen4 35B-A3B, 3.48 GB": what answers, and with how much memory.
    private var subtitle: String {
        guard let conversation else { return "" }
        return "\(modelName), \(MRFormat.size(conversation.settings.memoryBudgetBytes))"
    }

    #if os(iOS)
        private var isSideBySide: Bool { panelPresentation == .sideBySide }
    #endif

    #if os(iOS)
        /// The bar's title and buttons. On the Mac the window's chat detail
        /// (`MacChatDetail`) owns Instruments and the inspector toggle;
        /// adding them here as well put each in the window's toolbar twice.
        @ToolbarContentBuilder private var toolbar: some ToolbarContent {
            if conversation != nil {
                ToolbarItem(placement: .principal) { titleButton }
                    .sharedBackgroundVisibility(.hidden)
                ToolbarItemGroup(placement: .primaryAction) {
                    instrumentsButton
                    if isSideBySide { inspectorToggle }
                }
            }
        }

        /// The chat's name over its model and memory. A tap opens Chat Settings.
        private var titleButton: some View {
            Button {
                showChatSettings()
            } label: {
                VStack(spacing: 1) {
                    Text(displayTitle)
                        .font(.headline)
                        .foregroundStyle(.primary)
                    Text(subtitle)
                        .font(.caption)
                        .foregroundStyle(Color(uiColor: .secondaryLabel))
                        .monospacedDigit()
                }
                .lineLimit(1)
                .truncationMode(.middle)
            }
            .buttonStyle(.plain)
            .accessibilityLabel(displayTitle)
            .accessibilityValue(subtitle)
            .accessibilityIdentifier("chat-title")
        }

        private var instrumentsButton: some View {
            Button {
                model.instrumentsReplyID = nil
                openInstruments()
            } label: {
                // The symbol itself, not a `Label`: the bar draws a label's
                // icon as a template, which dropped its colour and glow.
                MRInstrumentsSymbol(isWriting: model.runningConversationID == conversationID)
            }
            .help("Instruments")
            .accessibilityLabel("Instruments")
            .accessibilityIdentifier("chat-instruments")
        }

        private var inspectorToggle: some View {
            let isShown = model.conversationPanel != nil
            return Button {
                model.conversationPanel = isShown ? nil : .chatSettings
            } label: {
                Label(isShown ? "Hide Inspector" : "Show Inspector", systemImage: "sidebar.trailing")
            }
            .help(isShown ? "Hide Inspector" : "Show Inspector")
            .accessibilityIdentifier("chat-inspector-toggle")
        }
    #endif

    // MARK: Sheets

    private var settingsSheet: some View {
        NavigationStack {
            ConversationSettingsView(conversationID: conversationID)
                #if os(iOS)
                    // The sheet names itself. The same view fills the
                    // inspector, where the chat's own title stays.
                    .navigationTitle("Chat Settings")
                    .navigationBarTitleDisplayMode(.inline)
                #endif
                .toolbar {
                    ToolbarItem(placement: .confirmationAction) {
                        Button("Done") { showingSettingsSheet = false }
                            .accessibilityIdentifier("chat-settings-done")
                    }
                }
        }
        #if os(macOS)
            .frame(minWidth: 460, minHeight: 620)
        #else
            // The dial is the point of this sheet, so it opens at full
            // height; the medium detent pulls it out of the way.
            .presentationDetents([.medium, .large], selection: $settingsSheetDetent)
            .presentationDragIndicator(.visible)
        #endif
    }

    private var instrumentsSheet: some View {
        NavigationStack {
            InstrumentPanelView(snapshot: snapshot)
            .navigationTitle("Instruments")
            #if os(iOS)
                .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                #if os(iOS)
                    // Share leads the bar, a button of its own that keeps
                    // its place and shape while a reply is written; Stop
                    // comes after it, apart.
                    ToolbarItem(placement: .topBarLeading) {
                        InstrumentShareBarButton(conversationID: conversationID)
                    }
                    if isRunning {
                        ToolbarSpacer(.fixed, placement: .topBarLeading)
                        ToolbarItem(placement: .topBarLeading) {
                            Button("Stop", role: .destructive) { model.stopTurn() }
                                .disabled(isStopping)
                                .accessibilityLabel(isStopping ? "Stopping" : "Stop")
                                .accessibilityIdentifier("instruments-stop")
                        }
                    }
                #endif
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { showingInstrumentsSheet = false }
                        .accessibilityIdentifier("instruments-done")
                }
            }
        }
        #if os(macOS)
            .frame(minWidth: 420, minHeight: 620)
        #else
            // At the medium detent the chat behind stays live: the reply
            // keeps streaming above the sheet and can be scrolled.
            .presentationDetents([.medium, .large])
            .presentationBackgroundInteraction(.enabled(upThrough: .medium))
            .presentationDragIndicator(.visible)
            .modifier(InstrumentsSheetGround())
        #endif
    }
}

#if os(iOS)
    /// On an iPad the Instruments sheet is solid. At the medium detent its
    /// glass showed the edge between the sidebar and the chat through it, as
    /// a line down the middle of the panel.
    private struct InstrumentsSheetGround: ViewModifier {
        func body(content: Content) -> some View {
            if UIDevice.current.userInterfaceIdiom == .pad {
                content.presentationBackground(Color(uiColor: .systemGroupedBackground))
            } else {
                content
            }
        }
    }
#endif

/// What the transcript's scroll position says, compared between samples.
private struct TranscriptMetrics: Equatable {
    var isAtBottom: Bool
    var contentHeight: CGFloat
    var bottomInset: CGFloat
    var containerHeight: CGFloat
}

/// Restarts the stall clock at each layer boundary, and stops it at rest.
private struct StallClock: Equatable {
    var isRunning: Bool
    /// Where the run is, to the layer: the token, the prompt's pass or
    /// replayed id, and the layers done in the pass in flight.
    var tokens: Int
    var pass: Int
    var replay: Int
    var layers: Int

    init(isRunning: Bool, snapshot: RunSnapshot) {
        self.isRunning = isRunning
        tokens = snapshot.tokens.count
        pass = snapshot.phase?.promptPass?.pass ?? 0
        replay = snapshot.phase?.replay?.token ?? 0
        layers = snapshot.passLayerProgress?.completed ?? 0
    }
}

// MARK: - Titles and device

/// The name a chat goes by on screen. A chat with no title of its own yet is
/// "New Chat".
enum ConversationTitle {
    static let newChat = "New Chat"

    static func display(_ conversation: Conversation) -> String {
        let title = conversation.title.trimmingCharacters(in: .whitespacesAndNewlines)
        if title.isEmpty || title.caseInsensitiveCompare(Conversation.untitled) == .orderedSame {
            return newChat
        }
        return title
    }
}

/// What this device is called in a sentence: "This iPhone is hot".
enum ChatDevice {
    @MainActor static var name: String {
        #if os(macOS)
            return "Mac"
        #else
            return UIDevice.current.userInterfaceIdiom == .pad ? "iPad" : "iPhone"
        #endif
    }
}

// MARK: - The status line

/// The one line under the composer field: the model's name, then the reply's
/// rate, the memory in use against the chat's limit, and how much of the
/// longest chat that limit holds is used.
///
/// While a reply runs the figures are live; before its first token the
/// rate's place says what is happening ("Reading 2 of 5"). At rest they are
/// the last reply's, so the line does not jump when a reply ends, and a new
/// chat shows the limit alone. The values are the run's own measurements, the
/// ones Instruments shows.
struct ChatStatusLine: Equatable, Sendable {
    let modelName: String
    /// "1.8 tok/s", "12 s/token", or the phase before the first token.
    let rate: String?
    let spokenRate: String?
    /// "2.7 of 3.5 GB", or the limit alone ("3.5 GB").
    let memory: String
    let spokenMemory: String
    /// "12% context".
    let context: String?
    let spokenContext: String?
    /// From 90 percent the context figure takes the warning colour.
    let contextIsHigh: Bool

    /// The figures in words, for the line's one accessibility element.
    var spokenFigures: String {
        [spokenRate, spokenMemory, spokenContext].compactMap { $0 }.joined(separator: ", ")
    }

    /// What a running reply contributes.
    struct Live: Equatable, Sendable {
        enum Phase: Equatable, Sendable {
            case preparing
            case reading(part: Int, of: Int)
            case restoring
            case writing
        }

        var phase: Phase
        /// Measured, once a token has been written.
        var tokensPerSecond: Double?
        /// The memory in use, on the basis the limit is held to.
        var usedBytes: UInt64?
        /// The limit the run was started with.
        var limitBytes: UInt64

        init(phase: Phase, tokensPerSecond: Double?, usedBytes: UInt64?, limitBytes: UInt64) {
            self.phase = phase
            self.tokensPerSecond = tokensPerSecond
            self.usedBytes = usedBytes
            self.limitBytes = limitBytes
        }

        init(snapshot: RunSnapshot, limitBytes: UInt64) {
            let hasText = snapshot.tokensCompleted > 0
            let phase: Phase
            if hasText {
                phase = .writing
            } else if snapshot.replayProgress != nil {
                phase = .restoring
            } else if snapshot.generationStage == .prefill || snapshot.phase?.name == "prefill" {
                let pass = snapshot.phase?.promptPass
                phase = .reading(part: min(pass?.pass ?? 1, pass?.of ?? 1), of: pass?.of ?? 1)
            } else {
                phase = .preparing
            }
            self.init(
                phase: phase,
                tokensPerSecond: hasText ? snapshot.tokensPerSecond : nil,
                usedBytes: snapshot.telemetry?.budgetedFootprintBytes,
                limitBytes: snapshot.telemetry?.declaredBudgetBytes ?? limitBytes)
        }
    }

    /// The line for a chat.
    ///
    /// - Parameters:
    ///   - limitBytes: the chat's memory as it stands.
    ///   - live: the reply being written, if one is.
    ///   - lastReply: the latest reply's record, at rest.
    ///   - contextFraction: the share of the longest chat the limit holds
    ///     that this chat uses, when the model reports that length.
    static func resolve(
        modelName: String, limitBytes: UInt64, live: Live?, lastReply: MessageTelemetry?,
        contextFraction: Double?
    ) -> ChatStatusLine {
        var rate: String?
        var spokenRate: String?
        var memory = MRFormat.statusSize(limitBytes)
        var spokenMemory = spokenStatusSize(limitBytes)

        if let live {
            switch live.phase {
            case .writing:
                rate = MRFormat.statusRate(live.tokensPerSecond) ?? "Writing"
                spokenRate = MRFormat.spokenStatusRate(live.tokensPerSecond) ?? "Writing"
            case .reading(let part, let total):
                rate = total > 1 ? "Reading \(part) of \(total)" : "Reading"
                spokenRate = total > 1 ? "Reading, part \(part) of \(total)" : "Reading"
            case .restoring:
                rate = "Restoring"
                spokenRate = "Restoring"
            case .preparing:
                rate = "Preparing"
                spokenRate = "Preparing"
            }
            // Under a tenth of a gigabyte the figure would read "0.0 of": the
            // run has not measured anything worth stating yet.
            if let used = live.usedBytes, used >= 50_000_000 {
                memory = MRFormat.statusMemory(used: used, of: live.limitBytes)
                spokenMemory = MRFormat.spokenStatusMemory(used: used, of: live.limitBytes)
            } else {
                memory = MRFormat.statusSize(live.limitBytes)
                spokenMemory = spokenStatusSize(live.limitBytes)
            }
        } else if let lastReply {
            rate = MRFormat.statusRate(lastReply.tokensPerSecond)
            spokenRate = MRFormat.spokenStatusRate(lastReply.tokensPerSecond)
            // The reply's peak against the limit it ran with. Once the chat's
            // memory has changed, that pair describes another setting, and
            // the line states the new limit alone.
            if lastReply.declaredBudgetBytes == limitBytes {
                memory = MRFormat.statusMemory(used: lastReply.peakFootprintBytes, of: limitBytes)
                spokenMemory = MRFormat.spokenStatusMemory(
                    used: lastReply.peakFootprintBytes, of: limitBytes)
            }
        }

        var context: String?
        var spokenContext: String?
        var contextIsHigh = false
        // Below one percent the figure would read "0% context", which says
        // nothing; it appears from 1%.
        if let fraction = contextFraction, fraction.isFinite, fraction >= 0.005,
            live != nil || lastReply != nil
        {
            context = MRFormat.statusContext(fraction)
            spokenContext = MRFormat.spokenStatusContext(fraction)
            contextIsHigh = fraction >= 0.9
        }

        return ChatStatusLine(
            modelName: modelName, rate: rate, spokenRate: spokenRate, memory: memory,
            spokenMemory: spokenMemory, context: context, spokenContext: spokenContext,
            contextIsHigh: contextIsHigh)
    }

    /// The conversation so far, in tokens, against the longest chat the limit
    /// holds: the last prompt the model read plus what it has written since.
    /// Nil until both are known.
    static func contextFraction(promptTokens: Int?, generatedTokens: Int, ceiling: Int?) -> Double? {
        guard let promptTokens, let ceiling, ceiling > 0 else { return nil }
        return Double(promptTokens + max(0, generatedTokens)) / Double(ceiling)
    }

    private static func spokenStatusSize(_ bytes: UInt64) -> String {
        MRFormat.statusSize(bytes).replacingOccurrences(of: " GB", with: " gigabytes")
    }
}

/// The status line, drawn. Footnote, secondary, tabular digits, one line.
///
/// When the figures do not all fit, the name gives way first by truncating at
/// its end, down to a few characters; then context leaves. Rate and memory
/// are never dropped or truncated: when they do not fit beside the name (the
/// accessibility text sizes on an iPhone), the name takes the first row and
/// the figures, context included, follow under it, each figure that does not
/// fit moving whole to the next row. Values change at most twice a second
/// and without animation.
struct ChatStatusLineView: View {
    let line: ChatStatusLine
    var onOpenChatSettings: () -> Void = {}
    var onOpenInstruments: () -> Void = {}

    @ScaledMetric(relativeTo: .footnote) private var nameMinimum: CGFloat = 56
    @State private var shown: ChatStatusLine?
    @State private var shownAt = Date.distantPast
    @State private var pendingUpdate: Task<Void, Never>?

    /// The fastest the figures change.
    static let updateInterval: TimeInterval = 0.5

    var body: some View {
        let line = shown ?? self.line
        // The first whose name at its shortest and figures fit on one line;
        // the stacked form takes any width.
        ViewThatFits(in: .horizontal) {
            oneLine(line, includesContext: true)
            oneLine(line, includesContext: false)
            stacked(line)
        }
        .buttonStyle(.plain)
        .font(MRTextStyle.footnote.font.monospacedDigit())
        .foregroundStyle(Self.textColor)
        .transaction { $0.animation = nil }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(line.modelName)
        .accessibilityValue(line.spokenFigures)
        .accessibilityAddTraits(.isButton)
        .accessibilityAction { onOpenInstruments() }
        .accessibilityAction(named: "Instruments") { onOpenInstruments() }
        .accessibilityAction(named: "Chat Settings") { onOpenChatSettings() }
        .accessibilityIdentifier("chat-status-line")
        .onAppear {
            shown = self.line
            shownAt = Date()
        }
        .onChange(of: self.line) { _, new in schedule(new) }
        .onDisappear { pendingUpdate?.cancel() }
    }

    /// The secondary label colour itself. The hierarchical `.secondary`
    /// style turns vibrant on the composer's glass and took on the dark
    /// page's black, which left the line at less than half its contrast.
    static var textColor: Color {
        #if os(iOS)
            Color(uiColor: .secondaryLabel)
        #else
            Color(nsColor: .secondaryLabelColor)
        #endif
    }

    /// Tall enough to tap, without taking that height from the composer.
    private static var rowHeight: CGFloat {
        #if os(iOS)
            24
        #else
            18
        #endif
    }

    /// The name on the left and the figures on the right. Its ideal width
    /// is the name at its shortest and the figures whole, so the line takes
    /// this form whenever that much fits.
    private func oneLine(_ line: ChatStatusLine, includesContext: Bool) -> some View {
        HStack(spacing: MRSpace.s3) {
            nameButton(line)
                .frame(minWidth: nameMinimum, idealWidth: nameMinimum, maxWidth: .infinity, alignment: .leading)
            figuresButton {
                HStack(spacing: MRSpace.s3) { figures(line, includesContext: includesContext) }
                    .lineLimit(1)
                    .fixedSize()
            }
            .layoutPriority(1)
        }
    }

    /// The name on its own row, the figures under it, wrapping between
    /// figures and never inside one.
    private func stacked(_ line: ChatStatusLine) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            nameButton(line)
            figuresButton {
                FlowRow(spacing: MRSpace.s3, lineSpacing: 0) { figures(line, includesContext: true) }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func nameButton(_ line: ChatStatusLine) -> some View {
        Button(action: onOpenChatSettings) {
            Text(line.modelName)
                .foregroundStyle(Self.textColor)
                .lineLimit(1)
                .truncationMode(.tail)
                .frame(minWidth: nameMinimum, alignment: .leading)
                .frame(minHeight: Self.rowHeight)
                .contentShape(Rectangle())
        }
        .accessibilityLabel("Chat Settings")
        .accessibilityIdentifier("status-line-model")
    }

    private func figuresButton(@ViewBuilder _ content: () -> some View) -> some View {
        Button(action: onOpenInstruments) {
            content()
                .frame(minHeight: Self.rowHeight)
                .contentShape(Rectangle())
        }
        .accessibilityLabel("Instruments")
        .accessibilityIdentifier("status-line-figures")
    }

    @ViewBuilder
    private func figures(_ line: ChatStatusLine, includesContext: Bool) -> some View {
        if let rate = line.rate { Text(rate).foregroundStyle(Self.textColor) }
        Text(line.memory).foregroundStyle(Self.textColor)
        if includesContext, let context = line.context {
            Text(context)
                .foregroundStyle(
                    line.contextIsHigh
                        ? AnyShapeStyle(MRColor.attention) : AnyShapeStyle(Self.textColor))
        }
    }

    private func schedule(_ new: ChatStatusLine) {
        pendingUpdate?.cancel()
        let wait = Self.updateInterval - Date().timeIntervalSince(shownAt)
        guard wait > 0 else {
            shown = new
            shownAt = Date()
            return
        }
        pendingUpdate = Task { @MainActor in
            try? await Task.sleep(for: .seconds(wait))
            guard !Task.isCancelled else { return }
            shown = new
            shownAt = Date()
        }
    }
}

// MARK: - The composer

/// What the ring around Stop shows of the reply in flight: while the prompt
/// is read, the share read over all its passes; once tokens are written,
/// only that they are. Nothing in it changes from token to token, so the
/// ring's motion cannot follow the rate (`ReplyRingMotion`).
struct ComposerProgress: Equatable, Sendable {
    var stage: ReplyRingStage = .reading(0)

    init(stage: ReplyRingStage = .reading(0)) {
        self.stage = stage
    }

    init(snapshot: RunSnapshot) {
        if !snapshot.tokens.isEmpty || snapshot.generationStage == .decode {
            stage = .writing
        } else {
            stage = .reading(Self.readShare(snapshot))
        }
    }

    /// The prompt's passes done and the layers of the one in flight: a
    /// message read in several passes fills the ring once, as a chat
    /// restored one id a pass does. The ring keeps the highest share shown.
    static func readShare(_ snapshot: RunSnapshot) -> Double {
        var layers = 0.0
        if let progress = snapshot.passLayerProgress, progress.total > 0 {
            layers = Double(progress.completed) / Double(progress.total)
        }
        let share: Double
        if let pass = snapshot.phase?.promptPass, pass.of > 1 {
            share = (Double(min(max(pass.pass, 1), pass.of) - 1) + layers) / Double(pass.of)
        } else if let replay = snapshot.phase?.replay, replay.of > 0 {
            share = (Double(min(max(replay.token, 1), replay.of) - 1) + layers) / Double(replay.of)
        } else {
            share = layers
        }
        return share.isFinite ? min(max(share, 0), 1) : 0
    }
}

/// The message field, Send (Stop while a reply is written) and the status
/// line, on one surface of Liquid Glass floating over the transcript.
///
/// Send is a 32-point tinted circle at the field's trailing edge, growing
/// with the text (`ComposerControlSize`). While a reply is written the same
/// control is Stop, a stop square inside a ring
/// that fills as the prompt is read and then turns at one pace
/// (`MRReplyRing`); after Stop it is a spinner until the reply has ended.
/// On the Mac, Return sends and Shift-Return starts a new line.
struct ConversationComposerBar: View {
    @Binding var text: String
    let isRunning: Bool
    let isStopping: Bool
    let canSend: Bool
    var progress = ComposerProgress()
    var isStalled = false
    var status: ChatStatusLine?
    var focus: FocusState<Bool>.Binding?
    /// The chat's thinking level, when its model thinks; nil leaves no
    /// control and no space for one.
    var thinking: ComposerThinking?
    let onSend: () -> Void
    let onStop: () -> Void
    var onOpenChatSettings: () -> Void = {}
    var onOpenInstruments: () -> Void = {}

    #if os(macOS)
        @State private var selection: TextSelection?
    #endif

    /// The surface's corner: half the field row, so a one-line composer
    /// reads as a capsule and the Send circle sits concentric in its corner.
    static let cornerRadius: CGFloat = 22
    /// Between the Send circle and the surface's edge.
    static let controlInset: CGFloat = cornerRadius - MRLayout.sendButtonSize / 2

    var body: some View {
        VStack(alignment: .leading, spacing: MRSpace.s1) {
            HStack(alignment: .bottom, spacing: MRSpace.s2) {
                if let thinking {
                    ComposerThinkingControl(thinking: thinking)
                }
                messageField
                    .padding(.vertical, 5)
                    .frame(minHeight: MRLayout.sendButtonSize)
                ComposerSendStopButton(
                    isRunning: isRunning, isStopping: isStopping, canSend: canSend,
                    progress: progress, isStalled: isStalled,
                    onSend: onSend, onStop: onStop)
            }
            .padding(.trailing, Self.controlInset)
            // The thinking control sits in its corner as Send sits in the
            // other, on the last line's row with it.
            .padding(.leading, thinking != nil ? Self.controlInset - MRSpace.s4 : 0)
            if let status {
                ChatStatusLineView(
                    line: status, onOpenChatSettings: onOpenChatSettings,
                    onOpenInstruments: onOpenInstruments)
                    .padding(.trailing, MRSpace.s4)
            }
        }
        .padding(.leading, MRSpace.s4)
        .padding(.top, Self.controlInset)
        .padding(.bottom, status == nil ? Self.controlInset : MRSpace.s1)
        .modifier(ComposerSurface(cornerRadius: Self.cornerRadius))
    }

    /// The composer's surface. On iOS the one custom glass surface, a
    /// capsule while it holds one line, tinted with the page raised one
    /// level, so a transcript scrolled under it stays a soft blur behind the
    /// field and the status line instead of text that competes with them,
    /// and on the black dark page it reads as a surface, as the top bar's
    /// glass buttons do. The Mac's glass turns any tint into a grey pill on
    /// the white page and a near-black one on the dark page, and changes
    /// again with the window's key state, so the Mac draws what the iPad
    /// shows: the page's colour, with a rim and a soft shadow.
    private struct ComposerSurface: ViewModifier {
        let cornerRadius: CGFloat

        func body(content: Content) -> some View {
            let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
            #if os(macOS)
                content
                    .background(MRColor.background, in: shape)
                    .overlay(shape.strokeBorder(Color(nsColor: .separatorColor), lineWidth: 1))
                    .shadow(color: .black.opacity(0.08), radius: 8, y: 2)
            #else
                content.glassEffect(
                    .regular.tint(ConversationComposerBar.backing).interactive(), in: shape)
            #endif
        }
    }

    #if os(iOS)
        /// The tint under the composer's glass: the page's colour at the
        /// elevated level, the system's colour for a surface above the page.
        /// In light it is the page's white; in dark it is the grey of a
        /// raised surface, where the page's own black left the composer with
        /// no edge. Dark glass lifts what is behind it more than light glass
        /// does, so the dark tint is denser: at the light value, text
        /// scrolled under the field could still be read.
        static var backing: Color {
            Color(
                uiColor: UIColor { traits in
                    let raised = traits.modifyingTraits { $0.userInterfaceLevel = .elevated }
                    return UIColor.systemBackground.resolvedColor(with: raised)
                        .withAlphaComponent(
                            traits.userInterfaceStyle == .dark ? backingDark : backingLight)
                })
        }

        private static let backingLight: CGFloat = 0.78
        private static let backingDark: CGFloat = 0.92
    #endif

    @ViewBuilder private var messageField: some View {
        let field = baseField
            .textFieldStyle(.plain)
            .font(MRTextStyle.body.font)
            .lineLimit(1...6)
            .accessibilityLabel("Message")
            .accessibilityIdentifier("composer-field")
            #if os(macOS)
                .onKeyPress(.return, phases: .down) { press in
                    if press.modifiers.contains(.shift) || press.modifiers.contains(.option) {
                        insertNewline()
                        return .handled
                    }
                    if canSend { onSend() }
                    return .handled
                }
            #endif
        if let focus {
            field.focused(focus)
        } else {
            field
        }
    }

    private var baseField: TextField<Text> {
        #if os(macOS)
            TextField("Message", text: $text, selection: $selection, axis: .vertical)
        #else
            TextField("Message", text: $text, prompt: Self.prompt, axis: .vertical)
        #endif
    }

    #if os(iOS)
        /// "Message" in the secondary label colour, as the system's search
        /// field draws its own: the placeholder colour, a third of the
        /// label's, could hardly be read on the dark composer.
        private static var prompt: Text {
            Text("Message").foregroundStyle(Color(uiColor: .secondaryLabel))
        }
    #endif

    #if os(macOS)
        /// Shift-Return: a line break where the insertion point is.
        private func insertNewline() {
            guard case .selection(let range) = selection?.indices,
                range.lowerBound >= text.startIndex, range.upperBound <= text.endIndex
            else {
                text.append("\n")
                return
            }
            let offset = text.distance(from: text.startIndex, to: range.lowerBound)
            text.replaceSubrange(range, with: "\n")
            let caret = text.index(text.startIndex, offsetBy: offset + 1)
            selection = TextSelection(insertionPoint: caret)
        }
    #endif
}

/// A chat's thinking level, as the composer shows and changes it.
struct ComposerThinking {
    let levels: [ThinkingLevel]
    let current: ThinkingLevel
    /// False while a reply is written: the level of a reply is fixed when it
    /// is sent.
    let isEnabled: Bool
    let choose: (ThinkingLevel) -> Void
}

/// The composer's thinking control: a lightbulb that reads the level at a
/// glance and opens the level's panel (``ThinkingLevelPanel``), anchored to
/// it, a popover on every device. Off is the bare symbol in the secondary
/// colour; a thinking level is the filled symbol and the level's name in the
/// accent colour.
struct ComposerThinkingControl: View {
    let thinking: ComposerThinking
    @State private var isOpen = false
    private var size = ComposerControlSize()
    @Environment(\.dynamicTypeSize) private var typeSize

    init(thinking: ComposerThinking) {
        self.thinking = thinking
    }

    var body: some View {
        Button {
            isOpen = true
        } label: {
            label
        }
        .buttonStyle(.plain)
        #if os(iOS)
            .hoverEffect(.highlight)
        #endif
        .fixedSize()
        .disabled(!thinking.isEnabled)
        .opacity(thinking.isEnabled ? 1 : 0.45)
        .help("Thinking")
        .accessibilityLabel("Thinking")
        .accessibilityValue(thinking.current.title)
        .accessibilityIdentifier("composer-thinking")
        .popover(isPresented: $isOpen, arrowEdge: Self.arrowEdge) {
            ThinkingLevelPanel(thinking: thinking)
                .presentationCompactAdaptation(.popover)
        }
        // A reply that starts closes the panel: its level is fixed.
        .onChange(of: thinking.isEnabled) { _, enabled in
            if !enabled { isOpen = false }
        }
        #if DEBUG
            .task {
                // `-MinirunReviewThinkingOpen YES` opens the panel for review,
                // once the window is in front (a Mac popover closes with an
                // inactive App).
                guard UserDefaults.standard.bool(forKey: "MinirunReviewThinkingOpen") else { return }
                #if os(macOS)
                    NSApp.activate()
                #endif
                try? await Task.sleep(for: .seconds(1))
                isOpen = true
            }
        #endif
    }

    /// The panel opens above the control: the edge means the popover's side
    /// on the Mac and the arrow's side on iOS.
    #if os(macOS)
        private static let arrowEdge: Edge = .top
    #else
        private static let arrowEdge: Edge = .bottom
    #endif

    private var thinks: Bool { thinking.current.thinks }

    /// The level's name beside the bulb, except at the accessibility text
    /// sizes, where the bulb stands alone (filled and tinted when it thinks)
    /// so the control stays inside the composer; the name is still its
    /// accessibility value.
    private var showsName: Bool { thinks && !typeSize.isAccessibilitySize }

    #if os(iOS)
        private static let restColor = Color(uiColor: .secondaryLabel)
    #else
        private static let restColor = Color(nsColor: .secondaryLabelColor)
    #endif

    private var label: some View {
        HStack(spacing: MRSpace.s1) {
            Image(systemName: thinks ? "lightbulb.max.fill" : "lightbulb")
                .font(.system(size: size.glyph(15), weight: .semibold))
            if showsName {
                Text(thinking.current.title)
                    .font(MRTextStyle.footnote.font.weight(.semibold))
                    .lineLimit(1)
            }
        }
        .foregroundStyle(thinks ? AnyShapeStyle(.tint) : AnyShapeStyle(Self.restColor))
        .padding(.horizontal, showsName ? MRSpace.s3 : 0)
        .frame(minWidth: size.diameter, minHeight: size.diameter)
        .background {
            if thinks { Capsule().fill(.tint.opacity(0.14)) }
        }
        .contentShape(Capsule())
        #if os(iOS)
            // At least the 44-point target, without the row growing past
            // the control (as Send does).
            .frame(minWidth: MRLayout.minimumTouchTarget, minHeight: MRLayout.minimumTouchTarget)
            .contentShape(Rectangle())
            .padding(.vertical, min(0, size.diameter - MRLayout.minimumTouchTarget) / 2)
        #endif
    }
}

/// The size of the composer's round controls, Send (Stop) and the thinking
/// control: 32 points at the default text size and below, then as tall as
/// one line of the field as the text grows, at most 56, so the field's row
/// stays one line high. Their glyphs scale with them.
struct ComposerControlSize: DynamicProperty {
    /// One line of the field: 22 points of body text at the default size,
    /// inside the field's 5 points above and below.
    @ScaledMetric(relativeTo: .body) private var fieldLine: CGFloat = 22

    var diameter: CGFloat {
        min(max(MRLayout.sendButtonSize, fieldLine + 10), MRLayout.sendButtonMaxSize)
    }

    /// A glyph drawn `points` tall in the 32-point control, at this size.
    func glyph(_ points: CGFloat) -> CGFloat {
        points * diameter / MRLayout.sendButtonSize
    }
}

/// Send, which becomes Stop while a reply is written.
struct ComposerSendStopButton: View {
    let isRunning: Bool
    let isStopping: Bool
    let canSend: Bool
    var progress = ComposerProgress()
    var isStalled = false
    let onSend: () -> Void
    let onStop: () -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    private var controlSize = ComposerControlSize()

    init(
        isRunning: Bool,
        isStopping: Bool,
        canSend: Bool,
        progress: ComposerProgress = ComposerProgress(),
        isStalled: Bool = false,
        onSend: @escaping () -> Void,
        onStop: @escaping () -> Void
    ) {
        self.isRunning = isRunning
        self.isStopping = isStopping
        self.canSend = canSend
        self.progress = progress
        self.isStalled = isStalled
        self.onSend = onSend
        self.onStop = onStop
    }

    private var size: CGFloat { controlSize.diameter }
    /// The touch target: the circle, and never less than 44 points.
    private var target: CGFloat { max(size, MRLayout.minimumTouchTarget) }

    var body: some View {
        Button {
            if isRunning { onStop() } else { onSend() }
        } label: {
            ZStack {
                Circle()
                    .fill(canSend ? AnyShapeStyle(.tint) : AnyShapeStyle(Color.gray.opacity(0.4)))
                    .opacity(isRunning ? 0 : 1)
                if isRunning {
                    MRReplyRing(
                        stage: isStopping ? .stopping : progress.stage, isStalled: isStalled,
                        diameter: size, lineWidth: 2.5)
                        .transition(.opacity)
                }
                if !isStopping {
                    Image(systemName: isRunning ? "stop.fill" : "arrow.up")
                        .font(.system(size: controlSize.glyph(isRunning ? 11 : 15), weight: .bold))
                        .foregroundStyle(isRunning ? AnyShapeStyle(.tint) : AnyShapeStyle(.white))
                        .contentTransition(MRMotion.symbolTransition(reduceMotion: reduceMotion))
                }
            }
            .frame(width: size, height: size)
            #if os(iOS)
                .frame(width: target, height: target)
            #endif
            .contentShape(Circle())
        }
        .buttonStyle(.plain)
        #if os(iOS)
            // At least the 44-point target, without the layout growing past
            // the circle.
            .padding((size - target) / 2)
            .hoverEffect(.highlight)
        #endif
        .disabled(isRunning ? isStopping : !canSend)
        .animation(MRMotion.animation(.quick, reduceMotion: reduceMotion), value: isRunning)
        .animation(MRMotion.animation(.quick, reduceMotion: reduceMotion), value: isStopping)
        .keyboardShortcut(isRunning ? KeyEquivalent(".") : .return, modifiers: .command)
        .help(isRunning ? "Stop" : "Send")
        .accessibilityLabel(isRunning ? (isStopping ? "Stopping" : "Stop") : "Send")
        .accessibilityIdentifier(isRunning ? "composer-stop" : "composer-send")
    }
}

/// Whether the composer takes focus as a chat opens. The Mac always gives it
/// focus. Elsewhere only a new chat that can take a message does, so the
/// keyboard never covers a chat that has a notice to read first.
enum ComposerFocusOnOpen {
    static func focuses(
        isMac: Bool, isEmpty: Bool, isRunning: Bool, isBlocked: Bool, isSheetOpen: Bool
    ) -> Bool {
        if isSheetOpen { return false }
        if isMac { return true }
        return isEmpty && !isRunning && !isBlocked
    }
}

// MARK: - Notices

/// Which notice of the chat a person acted on, for actions whose meaning
/// depends on where the notice stands: Try Again under a reply writes it
/// again; above the composer it sends the message again, or saves again.
enum ChatNoticePlace: Equatable, Sendable {
    case reply
    case composer
}

/// The words of a new chat whose model is still downloading.
enum ChatDownloadWait {
    static let action = "Show Download"

    static func sentence(model: String) -> String {
        "You can chat with \(model) when its download finishes."
    }
}

/// The notices of the chat, from the model layer's own (`UserNotice`), one at
/// a time and the most blocking first.
enum ConversationNotices {

    /// The state that can stop a message from being sent.
    struct BlockingInput: Equatable {
        var awaitingCatalog = false
        var availability: ModelRunAvailability = .available
        var modelName: String
        var driveName: String?
        var busy: UserNotice?
        var budgetRefusal: BudgetRefusal?
        var readAheadRefusal: ReadAheadRefusal?
        var preparation: UserNotice?
        var writeError: String?
        var storageError: String?
        var device: String = "iPhone"
    }

    /// The one notice above the composer, or nil when nothing blocks.
    static func blocking(_ input: BlockingInput) -> UserNotice? {
        if input.awaitingCatalog { return .loadingModels }
        if let notice = input.availability.notice(model: input.modelName, drive: input.driveName) {
            return notice
        }
        if let refusal = input.budgetRefusal { return refusal.chatNotice(device: input.device) }
        if let refusal = input.readAheadRefusal { return refusal.notice }
        if let busy = input.busy { return busy }
        if let preparation = input.preparation { return preparation }
        if let error = input.writeError { return .chatCouldNotBeSaved(details: error) }
        if let error = input.storageError { return .chatsCannotBeSaved(details: error) }
        return nil
    }

    /// The notice under a kept reply. Try Again writes the latest reply
    /// again, so an older reply's notice has no button for it.
    static func reply(_ message: Message, modelName: String, device: String, isLatest: Bool)
        -> UserNotice?
    {
        guard let notice = message.notice(modelName: modelName, device: device) else { return nil }
        return isLatest ? notice : withoutRetry(notice)
    }

    private static func withoutRetry(_ notice: UserNotice) -> UserNotice {
        guard notice.action == .tryAgain else { return notice }
        var copy = notice
        copy.action = nil
        return copy
    }
}

// MARK: - One message

/// One message of the transcript. The person's own is a bubble on the
/// trailing side, drawn exactly as typed. A reply is body text across the
/// column, drawn as Markdown, with its notice under it and, on the latest
/// reply, Copy and Regenerate.
struct MessageBlock: View {
    let message: Message
    let modelName: String
    /// The markers the reply's runtime declares around its reasoning.
    var thinkingMarkers: ThinkingMarkers?
    /// Whether the reader opened the reply's thinking row.
    var thinkingOpen: Binding<Bool> = .constant(false)
    var isLatestReply = false
    var notice: UserNotice?
    var noticeActionEnabled: (UserNotice.Action) -> Bool = { _ in true }
    var onNoticeAction: (UserNotice.Action) -> Void = { _ in }
    var onRegenerate: (() -> Void)?
    var onShowInInstruments: (() -> Void)?

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    #if os(macOS)
        @State private var isHovered = false
    #endif

    private var isUser: Bool { message.role == .user }

    /// A reply with saved figures has a button that opens Instruments on it.
    static func offersInstruments(_ message: Message) -> Bool {
        InstrumentReply.hasFigures(message)
    }

    /// The reply as drawn: its reasoning apart from its answer.
    private var parts: ReplyParts {
        ReplyParts(message.text, markers: thinkingMarkers, thought: message.thought)
    }

    /// What Copy takes of `message`: its answer, without its reasoning.
    static func copiedText(_ message: Message, markers: ThinkingMarkers?) -> String {
        ReplyParts(message.text, markers: markers, thought: message.thought).answer
    }

    /// What VoiceOver reads of `message`'s text: its answer.
    static func spokenText(_ message: Message, markers: ThinkingMarkers?) -> String {
        MRAnswerMarkdown.spokenText(copiedText(message, markers: markers))
    }

    var body: some View {
        if isUser {
            userBubble
        } else {
            reply
        }
    }

    // MARK: The person's message

    private var userBubble: some View {
        BubbleRowLayout(fraction: MRLayout.bubbleMaxWidthFraction) {
            Text(message.text)
                .mrTextStyle(.body)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(
                    MRColor.bubble,
                    in: RoundedRectangle(cornerRadius: MRRadius.bubble, style: .continuous))
                .contextMenu {
                    Button("Copy", systemImage: "doc.on.doc") { MRPasteboard.copy(message.text) }
                }
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel("You")
        .accessibilityValue(message.text)
    }

    // MARK: A reply

    private var reply: some View {
        let parts = parts
        return VStack(alignment: .leading, spacing: MRSpace.withinTurn) {
            if let reasoning = parts.reasoning {
                // A notice under the reply already says why it ended.
                ThinkingRow(
                    reasoning: reasoning,
                    endedBeforeAnswer: parts.endedBeforeAnswer && notice == nil,
                    isOpen: thinkingOpen)
            }
            VStack(alignment: .leading, spacing: MRSpace.withinTurn) {
                if !parts.answer.isEmpty {
                    ReplyText(source: ReplyText.shown(parts.answer))
                        .textSelection(.enabled)
                }
                if let notice {
                    MRNotice(
                        notice, isActionEnabled: notice.action.map(noticeActionEnabled) ?? true,
                        perform: onNoticeAction)
                }
            }
            .contentShape(Rectangle())
            .contextMenu { replyMenu }
            .accessibilityElement(children: .combine)
            .accessibilityLabel(modelName)
            .accessibilityValue(spokenReply)
            .accessibilityActions { replyMenu }

            if showsActions {
                actions
                    .transition(.opacity)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .animation(MRMotion.animation(.quick, reduceMotion: reduceMotion), value: showsActions)
        #if os(macOS)
            .onHover { isHovered = $0 }
        #endif
    }

    private var showsActions: Bool {
        guard !message.text.isEmpty else { return false }
        #if os(macOS)
            return isLatestReply || isHovered
        #else
            return isLatestReply || onShowInInstruments != nil
        #endif
    }

    private var actions: some View {
        HStack(spacing: MRSpace.s1) {
            if !parts.answer.isEmpty {
                MRSymbolButton("Copy", systemImage: "doc.on.doc") { copyReply() }
            }
            if let onShowInInstruments {
                MRSymbolButton("Show in Instruments", systemImage: "gauge.with.needle", action: onShowInInstruments)
                    .accessibilityIdentifier("message-show-in-instruments")
            }
            if let onRegenerate {
                MRSymbolButton("Regenerate", systemImage: "arrow.clockwise", action: onRegenerate)
            }
        }
        #if os(iOS)
            // The symbols line up with the text; their targets reach past it.
            .padding(.leading, -(MRLayout.minimumTouchTarget - 20) / 2)
            .padding(.vertical, -MRSpace.s2)
        #endif
    }

    @ViewBuilder private var replyMenu: some View {
        if !parts.answer.isEmpty {
            Button("Copy", systemImage: "doc.on.doc") { copyReply() }
        }
        if let onRegenerate {
            Button("Regenerate", systemImage: "arrow.clockwise", action: onRegenerate)
        }
        if let onShowInInstruments {
            Button("Show in Instruments", systemImage: "gauge.with.needle", action: onShowInInstruments)
        }
        if let details = message.namedError {
            Button("Copy Details", systemImage: "doc.on.clipboard") { MRPasteboard.copy(details) }
        }
    }

    /// Copy takes the answer; the reasoning is copied from its own row.
    private func copyReply() {
        MRPasteboard.copy(Self.copiedText(message, markers: thinkingMarkers))
    }

    /// What the reply shows, not what it was written in: VoiceOver says
    /// "Vienna", not "asterisk asterisk Vienna".
    private var spokenReply: String {
        var value = Self.spokenText(message, markers: thinkingMarkers)
        if let notice {
            value += value.isEmpty ? notice.text : ". \(notice.text)"
        }
        return value
    }
}

/// A bubble at most `fraction` of the column wide, on the trailing side.
private struct BubbleRowLayout: Layout {
    var fraction: CGFloat

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        guard let bubble = subviews.first else { return .zero }
        let available = proposal.width ?? .infinity
        let size = bubble.sizeThatFits(ProposedViewSize(width: available * fraction, height: nil))
        return CGSize(width: proposal.width ?? size.width, height: size.height)
    }

    func placeSubviews(
        in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
    ) {
        guard let bubble = subviews.first else { return }
        let size = bubble.sizeThatFits(ProposedViewSize(width: bounds.width * fraction, height: nil))
        bubble.place(
            at: CGPoint(x: bounds.maxX, y: bounds.minY), anchor: .topTrailing,
            proposal: ProposedViewSize(width: size.width, height: size.height))
    }
}

// MARK: - Reply text

/// The part of a streaming reply that arrived last, which fades in.
private struct FreshChunk: TextAttribute {}

/// Draws the newest chunk of a reply at `opacity`, and everything before it
/// as it is. Earlier text never moves or fades.
private struct FreshChunkRenderer: TextRenderer {
    var opacity: Double

    var animatableData: Double {
        get { opacity }
        set { opacity = newValue }
    }

    func draw(layout: Text.Layout, in context: inout GraphicsContext) {
        for line in layout {
            for run in line {
                if run[FreshChunk.self] != nil {
                    var faded = context
                    faded.opacity = opacity
                    faded.draw(run)
                } else {
                    context.draw(run)
                }
            }
        }
    }
}

/// Where the newest chunk starts: a block of the reply, and a character
/// offset into that block's text as it is drawn.
struct ReplyFreshRange: Equatable, Sendable {
    let block: Int
    let offset: Int

    /// The range `new` added to `old`, when `new` only appends to it. Only
    /// the last block fades; a chunk that rewrote earlier text (a closing
    /// `**` that turns a word bold) fades nothing.
    static func between(_ old: String, _ new: String) -> ReplyFreshRange? {
        guard new.utf8.count > old.utf8.count,
            MRAnswerMarkdown.hasRawUTF8Prefix(new, prefix: old)
        else { return nil }
        var document = MRAnswerMarkdown.StreamingDocument(source: old)
        let result = document.update(to: new)
        guard let block = result.freshBlock, let offset = result.freshOffset else { return nil }
        return ReplyFreshRange(block: block, offset: offset)
    }

    static func drawn(_ block: MRAnswerMarkdown.Block) -> String {
        MRAnswerMarkdown.RenderedBlock(block: block).drawn
    }
}

/// Deterministic table layout for GFM Markdown tables.
///
/// Measures every cell at its natural single-line width, caps each column at
/// `maxCellWidth`, then measures every cell at its column's final width so
/// row heights and total table height are exact in every SwiftUI layout pass
/// and never shrink columns or overflow following blocks.
struct ReplyTableLayout: Layout {
    let columnCount: Int
    let bodyRowCount: Int
    let alignments: [MRAnswerMarkdown.TableAlignment]
    let maxCellWidth: CGFloat
    let minColumnWidth: CGFloat
    let headerDividerHeight: CGFloat
    let rowDividerHeight: CGFloat

    struct Cache {
        var metrics: Metrics?
    }

    struct Metrics {
        let subviewCount: Int
        let columnWidths: [CGFloat]
        let rowHeights: [CGFloat]
        let totalWidth: CGFloat
        let totalHeight: CGFloat
    }

    func makeCache(subviews: Subviews) -> Cache {
        Cache(metrics: nil)
    }

    func updateCache(_ cache: inout Cache, subviews: Subviews) {
        cache.metrics = nil
    }

    func sizeThatFits(
        proposal: ProposedViewSize, subviews: Subviews, cache: inout Cache
    ) -> CGSize {
        let metrics = measure(subviews: subviews)
        cache.metrics = metrics
        return CGSize(width: metrics.totalWidth, height: metrics.totalHeight)
    }

    func placeSubviews(
        in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout Cache
    ) {
        guard columnCount > 0 else { return }
        let metrics: Metrics
        if let cached = cache.metrics, cached.subviewCount == subviews.count {
            metrics = cached
        } else {
            metrics = measure(subviews: subviews)
            cache.metrics = metrics
        }

        let bodyRows = max(0, bodyRowCount)
        let totalRows = 1 + bodyRows
        let dividerWidth = max(metrics.totalWidth, bounds.width)

        var colOrigins = [CGFloat](repeating: 0, count: columnCount)
        var x: CGFloat = 0
        for col in 0..<columnCount {
            colOrigins[col] = x
            x += metrics.columnWidths[col]
        }

        var y = bounds.minY
        for row in 0..<totalRows {
            if row > 0 {
                let dividerIndex = Self.dividerSubviewIndex(
                    bodyRow: row - 1, columnCount: columnCount)
                let dividerHeight = row == 1 ? headerDividerHeight : rowDividerHeight
                if dividerIndex < subviews.count {
                    subviews[dividerIndex].place(
                        at: CGPoint(x: bounds.minX, y: y),
                        anchor: .topLeading,
                        proposal: ProposedViewSize(width: dividerWidth, height: dividerHeight))
                }
                y += dividerHeight
            }

            let rowHeight = metrics.rowHeights[row]
            for col in 0..<columnCount {
                let subviewIndex = Self.cellSubviewIndex(
                    row: row, column: col, columnCount: columnCount)
                guard subviewIndex < subviews.count else { continue }
                let colWidth = metrics.columnWidths[col]
                let alignment = col < alignments.count ? alignments[col] : .leading
                let (anchorX, anchor): (CGFloat, UnitPoint) =
                    switch alignment {
                    case .leading:
                        (bounds.minX + colOrigins[col], .topLeading)
                    case .center:
                        (bounds.minX + colOrigins[col] + colWidth / 2, .top)
                    case .trailing:
                        (bounds.minX + colOrigins[col] + colWidth, .topTrailing)
                    }
                subviews[subviewIndex].place(
                    at: CGPoint(x: anchorX, y: y),
                    anchor: anchor,
                    proposal: ProposedViewSize(width: colWidth, height: nil))
            }
            y += rowHeight
        }
    }

    private func measure(subviews: Subviews) -> Metrics {
        guard columnCount > 0 else {
            return Metrics(
                subviewCount: subviews.count,
                columnWidths: [],
                rowHeights: [],
                totalWidth: 0,
                totalHeight: 0)
        }

        let bodyRows = max(0, bodyRowCount)
        let totalRows = 1 + bodyRows
        let effectiveMaxCellWidth = max(minColumnWidth, ceil(maxCellWidth))
        var columnWidths = [CGFloat](repeating: minColumnWidth, count: columnCount)

        // Pass 1: Natural single-line width per column, capped at maxCellWidth.
        for row in 0..<totalRows {
            for col in 0..<columnCount {
                let index = Self.cellSubviewIndex(
                    row: row, column: col, columnCount: columnCount)
                guard index < subviews.count else { continue }
                let natural = subviews[index].sizeThatFits(.unspecified)
                let naturalWidth = natural.width.isFinite ? natural.width : effectiveMaxCellWidth
                let capped = min(ceil(naturalWidth), effectiveMaxCellWidth)
                if capped > columnWidths[col] {
                    columnWidths[col] = capped
                }
            }
        }

        // Pass 2: Exact row heights measured at each column's final width.
        var rowHeights = [CGFloat](repeating: 0, count: totalRows)
        for row in 0..<totalRows {
            var maxHeight: CGFloat = 0
            for col in 0..<columnCount {
                let index = Self.cellSubviewIndex(
                    row: row, column: col, columnCount: columnCount)
                guard index < subviews.count else { continue }
                let fitted = subviews[index].sizeThatFits(
                    ProposedViewSize(width: columnWidths[col], height: nil))
                let height = fitted.height.isFinite ? ceil(fitted.height) : 0
                if height > maxHeight {
                    maxHeight = height
                }
            }
            rowHeights[row] = maxHeight
        }

        let dividersHeight: CGFloat =
            bodyRows > 0
            ? headerDividerHeight + CGFloat(bodyRows - 1) * rowDividerHeight
            : 0
        let totalWidth = columnWidths.reduce(0, +)
        let totalHeight = rowHeights.reduce(0, +) + dividersHeight

        return Metrics(
            subviewCount: subviews.count,
            columnWidths: columnWidths,
            rowHeights: rowHeights,
            totalWidth: totalWidth,
            totalHeight: totalHeight)
    }

    private static func dividerSubviewIndex(bodyRow: Int, columnCount: Int) -> Int {
        columnCount + bodyRow * (columnCount + 1)
    }

    private static func cellSubviewIndex(row: Int, column: Int, columnCount: Int) -> Int {
        if row == 0 {
            return column
        }
        return columnCount + (row - 1) * (columnCount + 1) + 1 + column
    }
}

/// Native SwiftUI GFM table view. Renders pre-styled `RenderedTable` cells with
/// deterministic `ReplyTableLayout` column widths, column alignments, tabular
/// digits, hairline dividers, and horizontal scrolling when wider than the chat column.
struct ReplyTableView: View {
    let table: MRAnswerMarkdown.RenderedTable
    let freshOffset: Int?

    @ScaledMetric(relativeTo: .body) private var scaledColumnCap: CGFloat = 240

    private static let emptyCell = MRAnswerMarkdown.RenderedCell(raw: "")

    private var maxColumnWidth: CGFloat {
        #if os(iOS)
            return min(max(180, scaledColumnCap * 0.85), 320)
        #else
            return min(max(200, scaledColumnCap), 360)
        #endif
    }

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: MRRadius.tile, style: .continuous)
        ViewThatFits(in: .horizontal) {
            tableContent
                .background(MRColor.bubble, in: shape)
                .clipShape(shape)
            ScrollView(.horizontal, showsIndicators: false) {
                tableContent
            }
            .fixedSize(horizontal: false, vertical: true)
            .background(MRColor.bubble, in: shape)
            .clipShape(shape)
        }
        .fixedSize(horizontal: false, vertical: true)
    }

    private var tableContent: some View {
        let columnCount = table.headers.count
        let offsets = freshOffset != nil ? Self.cellStartOffsets(for: table) : nil
        let horizontalPadding = MRSpace.s3
        let colIndices = Array(0..<columnCount)
        let rowIndices = Array(0..<table.rows.count)
        return ReplyTableLayout(
            columnCount: columnCount,
            bodyRowCount: table.rows.count,
            alignments: table.alignments,
            maxCellWidth: maxColumnWidth + 2 * horizontalPadding,
            minColumnWidth: 2 * horizontalPadding,
            headerDividerHeight: 1,
            rowDividerHeight: 0.5
        ) {
            ForEach(colIndices, id: \.self) { colIndex in
                let alignment = columnAlignment(at: colIndex)
                cellView(
                    table.headers[colIndex],
                    alignment: alignment,
                    startOffset: Self.offset(in: offsets?.headers, at: colIndex),
                    isHeader: true)
            }
            ForEach(rowIndices, id: \.self) { rowIndex in
                if rowIndex == 0 {
                    headerDivider
                } else {
                    rowDivider
                }
                let row = table.rows[rowIndex]
                let rowOffsets = offsets.flatMap {
                    rowIndex < $0.rows.count ? $0.rows[rowIndex] : nil
                }
                ForEach(colIndices, id: \.self) { colIndex in
                    let alignment = columnAlignment(at: colIndex)
                    let cell = colIndex < row.count ? row[colIndex] : Self.emptyCell
                    cellView(
                        cell,
                        alignment: alignment,
                        startOffset: Self.offset(in: rowOffsets, at: colIndex),
                        isHeader: false)
                }
            }
        }
        .font(MRTextStyle.secondary.font.monospacedDigit())
        .foregroundStyle(.primary)
        .lineSpacing(3)
    }

    private func cellView(
        _ cell: MRAnswerMarkdown.RenderedCell,
        alignment: MRAnswerMarkdown.TableAlignment,
        startOffset: Int?,
        isHeader: Bool
    ) -> some View {
        cellText(cell, startOffset: startOffset)
            .fontWeight(isHeader ? .semibold : .regular)
            .multilineTextAlignment(Self.textAlignment(alignment))
            .fixedSize(horizontal: false, vertical: true)
            .padding(.horizontal, MRSpace.s3)
            .padding(.vertical, isHeader ? MRSpace.s2 + 2 : MRSpace.s2)
    }

    private var headerDivider: some View {
        Rectangle()
            .fill(MRColor.separator.opacity(0.75))
            .frame(height: 1)
            .accessibilityHidden(true)
    }

    private var rowDivider: some View {
        Rectangle()
            .fill(MRColor.separator.opacity(0.4))
            .frame(height: 0.5)
            .accessibilityHidden(true)
    }

    private func columnAlignment(at index: Int) -> MRAnswerMarkdown.TableAlignment {
        index < table.alignments.count ? table.alignments[index] : .leading
    }

    private static func offset(in offsets: [Int?]?, at index: Int) -> Int? {
        guard let offsets, index < offsets.count else { return nil }
        return offsets[index]
    }

    private func cellText(_ cell: MRAnswerMarkdown.RenderedCell, startOffset: Int?) -> Text {
        guard let freshOffset, let startOffset, !cell.drawn.isEmpty else {
            return Text(cell.styled)
        }
        let count = cell.drawn.count
        if freshOffset >= startOffset + count {
            return Text(cell.styled)
        }
        if freshOffset <= startOffset {
            return Text(cell.styled).customAttribute(FreshChunk())
        }
        return ReplyBlockView.split(cell.styled, at: freshOffset - startOffset)
    }

    private static func textAlignment(_ alignment: MRAnswerMarkdown.TableAlignment) -> TextAlignment {
        switch alignment {
        case .leading: return .leading
        case .center: return .center
        case .trailing: return .trailing
        }
    }

    private struct TableOffsets {
        let headers: [Int?]
        let rows: [[Int?]]
    }

    /// Computes exact starting character offsets in `RenderedBlock.drawn` for every
    /// non-empty cell so streaming `FreshChunk` fades only newly appended text.
    private static func cellStartOffsets(for table: MRAnswerMarkdown.RenderedTable) -> TableOffsets {
        var cursor = 0
        func rowOffsets(_ cells: [MRAnswerMarkdown.RenderedCell]) -> [Int?] {
            var lastNonEmpty = cells.count - 1
            while lastNonEmpty >= 0 && cells[lastNonEmpty].drawn.isEmpty {
                lastNonEmpty -= 1
            }
            var starts = [Int?](repeating: nil, count: cells.count)
            guard lastNonEmpty >= 0 else { return starts }
            for index in 0...lastNonEmpty {
                starts[index] = cursor
                cursor += cells[index].drawn.count
                if index < lastNonEmpty {
                    cursor += 1  // "\t"
                }
            }
            return starts
        }

        let headerStarts = rowOffsets(table.headers)
        var rowStarts: [[Int?]] = []
        rowStarts.reserveCapacity(table.rows.count)
        for row in table.rows {
            cursor += 1  // "\n"
            rowStarts.append(rowOffsets(row))
        }
        return TableOffsets(headers: headerStarts, rows: rowStarts)
    }
}

/// Renders one pre-styled Markdown block. Equatable so settled blocks above
/// the active tail skip body re-evaluation when later chunks arrive.
private struct ReplyBlockView: View, Equatable {
    let rendered: MRAnswerMarkdown.RenderedBlock
    let freshOffset: Int?

    var body: some View {
        switch rendered.block.kind {
        case .paragraph:
            inlineView
        case .heading(let level):
            headingView(level: level)
        case .bullet:
            marker("\u{2022}")
        case .ordered(let number):
            marker("\(number).")
        case .task(let checked):
            taskView(checked: checked)
        case .quote(let depth):
            quoteView(depth: depth)
        case .thematicBreak:
            Rectangle()
                .fill(MRColor.separator)
                .frame(height: 1)
                .padding(.vertical, MRSpace.s1)
                .accessibilityHidden(true)
        case .table:
            if let table = rendered.table {
                ReplyTableView(table: table, freshOffset: freshOffset)
            }
        case .code(let language):
            codeView(language: language)
        }
    }

    @ViewBuilder
    private func headingView(level: Int) -> some View {
        switch level {
        case 1:
            inlineView
                .font(MRTextStyle.title.font)
        case 2:
            inlineView
                .font(.title3.weight(.semibold))
        case 3:
            inlineView
                .font(MRTextStyle.headline.font)
        case 4:
            inlineView
                .font(MRTextStyle.body.font.weight(.semibold))
        default:
            inlineView
                .font(MRTextStyle.secondary.font.weight(.semibold))
                .foregroundStyle(.secondary)
        }
    }

    private func taskView(checked: Bool) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: MRSpace.s2) {
            Image(systemName: checked ? "checkmark.square.fill" : "square")
                .font(MRTextStyle.secondary.font)
                .foregroundStyle(checked ? AnyShapeStyle(.primary) : AnyShapeStyle(.secondary))
                .accessibilityHidden(true)
            inlineView
        }
        .padding(.leading, CGFloat(rendered.block.indent) * MRSpace.s4)
    }

    private func quoteView(depth: Int) -> some View {
        let barCount = max(1, depth)
        let barInset = MRSpace.s3 + CGFloat(barCount - 1) * MRSpace.s2
        return inlineView
            .foregroundStyle(.secondary)
            .padding(.leading, barInset)
            .overlay(alignment: .leading) {
                HStack(spacing: MRSpace.s1 + 1) {
                    ForEach(0..<barCount, id: \.self) { _ in
                        Capsule()
                            .fill(.quaternary)
                            .frame(width: 3)
                    }
                }
            }
    }

    private func codeView(language: String?) -> some View {
        VStack(alignment: .leading, spacing: MRSpace.s1) {
            if let language {
                Text(language)
                    .mrTextStyle(.footnote)
            }
            ScrollView(.horizontal, showsIndicators: false) {
                Self.split(rendered.styled, at: freshOffset)
                    .font(MRTextStyle.monospacedFootnote.font)
                    .lineSpacing(2)
                    .fixedSize(horizontal: true, vertical: true)
            }
        }
        .padding(MRSpace.s3)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            MRColor.bubble,
            in: RoundedRectangle(cornerRadius: MRRadius.tile, style: .continuous))
    }

    private var inlineView: some View {
        Self.split(rendered.styled, at: freshOffset)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func marker(_ symbol: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: MRSpace.s2) {
            Text(symbol)
                .foregroundStyle(.secondary)
                .monospacedDigit()
            inlineView
        }
        .padding(.leading, CGFloat(rendered.block.indent) * MRSpace.s4)
    }

    /// The text, with the characters from `offset` on marked as the fresh chunk.
    static func split(_ attributed: AttributedString, at offset: Int?) -> Text {
        guard let offset, offset < attributed.characters.count else {
            return Text(attributed)
        }
        let index = attributed.index(attributed.startIndex, offsetByCharacters: max(0, offset))
        let old = Text(AttributedString(attributed[..<index]))
        let new = Text(AttributedString(attributed[index...])).customAttribute(FreshChunk())
        return Text("\(old)\(new)")
    }
}

/// A reply, drawn as the Markdown it is written in, in the chat's type: body
/// text with 6 points of extra line spacing, code in monospace.
struct ReplyText: View {
    let source: String
    var fresh: ReplyFreshRange?

    var body: some View {
        let blocks = MRAnswerMarkdown.blocks(in: source).map(MRAnswerMarkdown.RenderedBlock.init(block:))
        VStack(alignment: .leading, spacing: MRSpace.s3) {
            ForEach(Array(blocks.enumerated()), id: \.offset) { index, block in
                ReplyBlockView(
                    rendered: block,
                    freshOffset: fresh?.block == index ? fresh?.offset : nil
                )
                .equatable()
            }
        }
        .font(MRTextStyle.body.font)
        .foregroundStyle(.primary)
        .lineSpacing(6)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    /// A reply as it is drawn: without the whitespace a model often writes
    /// before its first word.
    static func shown(_ text: String) -> String {
        guard let first = text.first, first.isWhitespace || first.isNewline else { return text }
        return String(text.drop { $0.isWhitespace || $0.isNewline })
    }

    /// Inline Markdown in the reply's own type: inline code in monospace on a
    /// quiet fill, at the size of the text around it.
    static func styled(_ text: String) -> AttributedString {
        MRAnswerMarkdown.inline(
            text,
            codeFont: MRTextStyle.monospacedBody.font,
            codeBackground: MRColor.bubble)
    }
}

/// A reply as it is written. Each new chunk fades in over 0.18 s; text
/// already on screen stays still. No caret. Under Reduce Motion the words
/// simply appear.
///
/// Settled blocks above the active tail are parsed and styled once and rendered
/// outside the keyframe animator, so `FreshChunkRenderer` only draws the single
/// active tail block.
struct StreamingText: View {
    let text: String
    var isStreaming = true
    var accessibilityName: String? = nil

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var document = MRAnswerMarkdown.StreamingDocument()
    @State private var hasMounted = false
    @State private var fresh: ReplyFreshRange?
    @State private var chunk = 0

    var body: some View {
        let activeDocument = hasMounted ? document : MRAnswerMarkdown.StreamingDocument(source: text)
        let activeFresh = isStreaming && !reduceMotion ? fresh : nil
        let settledCount = activeDocument.settledPrefixCount
        let lastIndex = activeDocument.blockCount - 1
        let content = VStack(alignment: .leading, spacing: MRSpace.s3) {
            if settledCount > 0 {
                ForEach(0..<settledCount, id: \.self) { index in
                    ReplyBlockView(rendered: activeDocument.block(at: index), freshOffset: nil)
                        .equatable()
                }
            }
            if lastIndex >= 0 {
                let tailBlock = activeDocument.block(at: lastIndex)
                if isStreaming {
                    let tailFreshOffset = activeFresh?.block == lastIndex ? activeFresh?.offset : nil
                    ReplyBlockView(rendered: tailBlock, freshOffset: tailFreshOffset)
                        .equatable()
                        .keyframeAnimator(initialValue: 1.0, trigger: chunk) { content, opacity in
                            content.textRenderer(FreshChunkRenderer(opacity: opacity))
                        } keyframes: { _ in
                            KeyframeTrack {
                                MoveKeyframe(0.0)
                                LinearKeyframe(1.0, duration: MRMotion.chunkFadeDuration)
                            }
                        }
                } else {
                    ReplyBlockView(rendered: tailBlock, freshOffset: nil)
                        .equatable()
                }
            }
        }
        .font(MRTextStyle.body.font)
        .foregroundStyle(.primary)
        .lineSpacing(6)
        .frame(maxWidth: .infinity, alignment: .leading)
        .onChange(of: text, initial: true) { _, new in
            if !hasMounted {
                _ = document.update(to: new)
                hasMounted = true
                fresh = nil
                return
            }
            let update = document.update(to: new)
            guard update.changed else { return }
            if let block = update.freshBlock, let offset = update.freshOffset {
                fresh = ReplyFreshRange(block: block, offset: offset)
            } else {
                fresh = nil
            }
            chunk &+= 1
        }

        if let accessibilityName {
            content
                .accessibilityElement(children: .combine)
                .accessibilityLabel(isStreaming ? "\(accessibilityName), writing" : accessibilityName)
                .accessibilityValue(activeDocument.spokenText)
        } else {
            content
        }
    }
}

/// Equatable answer body isolated from `RunSnapshot` so layer phase and telemetry
/// updates that do not change the streamed answer skip Markdown and accessibility work.
private struct PendingAnswerBody: View, Equatable {
    let text: String
    let word: String?
    let isRunning: Bool
    let name: String
    let isReplaying: Bool

    var body: some View {
        Group {
            if !text.isEmpty {
                StreamingText(text: text, isStreaming: isRunning, accessibilityName: name)
            } else if let word {
                ShimmerWord(word)
                    .accessibilityIdentifier(
                        isReplaying ? "conversation.replay" : "conversation.reading")
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .accessibilityElement(children: .combine)
                    .accessibilityLabel(name)
                    .accessibilityValue(word)
            } else {
                Color.clear
                    .frame(height: 0)
                    .accessibilityElement(children: .combine)
                    .accessibilityLabel(name)
                    .accessibilityValue("")
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// The reply being written right now. Before the first token its place shows
/// one word, "Reading" (or "Restoring this chat", "Preparing"), with a slow
/// shimmer; then the text streams in. A reply that thinks shows its
/// reasoning in a closed thinking row that says "Thinking" until the answer
/// starts. Nothing else: no counts, no ids.
struct PendingTurnView: View {
    let snapshot: RunSnapshot
    let isRunning: Bool
    var modelName = ""
    /// The markers the runtime declares around a reply's reasoning.
    var thinkingMarkers: ThinkingMarkers?
    /// Whether this reply is written at a level that thinks.
    var thinks = false
    /// Whether the reader opened the thinking row.
    var thinkingOpen: Binding<Bool> = .constant(false)

    /// The words written so far. A token with no text adds nothing.
    static func visibleText(_ snapshot: RunSnapshot) -> String {
        ReplyText.shown(writtenText(snapshot))
    }

    /// Everything the model has written, as it wrote it.
    static func writtenText(_ snapshot: RunSnapshot) -> String {
        snapshot.generatedText ?? snapshot.tokens.compactMap(\.text).joined()
    }

    /// The one word before the first token.
    static func workingWord(_ snapshot: RunSnapshot) -> String? {
        guard snapshot.state.isRunning else { return nil }
        if snapshot.replayProgress != nil { return "Restoring this chat" }
        if snapshot.generationStage == .prefill || snapshot.phase?.name == "prefill" {
            return "Reading"
        }
        if snapshot.generationStage == .decode { return nil }
        return "Preparing"
    }

    var body: some View {
        let written = Self.writtenText(snapshot)
        let parts = ReplyParts(written, markers: thinkingMarkers, thought: thinks)
        let text = ReplyText.shown(parts.answer)
        let word = written.isEmpty && isRunning ? Self.workingWord(snapshot) : nil
        let name = modelName.isEmpty ? "Reply" : modelName
        VStack(alignment: .leading, spacing: MRSpace.withinTurn) {
            if let reasoning = parts.reasoning {
                ThinkingRow(
                    reasoning: reasoning, isThinking: isRunning && !parts.reasoningClosed,
                    endedBeforeAnswer: !isRunning && parts.endedBeforeAnswer,
                    isOpen: thinkingOpen)
            }
            PendingAnswerBody(
                text: text,
                word: word,
                isRunning: isRunning,
                name: name,
                isReplaying: snapshot.replayProgress != nil
            )
            .equatable()
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// A word in secondary type with a slow shimmer across its glyphs, one pass
/// every 1.6 s, for as long as it is on screen. Still under Reduce Motion.
struct ShimmerWord: View {
    let word: String
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var phase: CGFloat = 0

    init(_ word: String) {
        self.word = word
    }

    var body: some View {
        Text(word)
            .mrTextStyle(.secondary)
            .overlay {
                if !reduceMotion {
                    GeometryReader { geometry in
                        let width = geometry.size.width
                        Text(word)
                            .font(MRTextStyle.secondary.font)
                            .foregroundStyle(.primary)
                            .mask {
                                LinearGradient(
                                    colors: [.clear, .black, .clear],
                                    startPoint: .leading, endPoint: .trailing
                                )
                                .frame(width: width * 0.6)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .offset(x: (phase * 1.6 - 0.6) * width)
                            }
                    }
                    .accessibilityHidden(true)
                }
            }
            .onAppear {
                guard !reduceMotion else { return }
                withAnimation(
                    .linear(duration: MRMotion.shimmerPeriod).repeatForever(autoreverses: false)
                ) {
                    phase = 1
                }
            }
    }
}

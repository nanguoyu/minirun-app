import MinirunKit
import SwiftUI

enum InstrumentPanelPresentation: Equatable {
    case idle
    case preparing
    case measurements
    /// Accepted, and ended before the engine reported a figure: stopped or
    /// failed before its first sample.
    case withoutFigures
    case unavailable

    init(snapshot: RunSnapshot) {
        if snapshot.state == .idle {
            self = .idle
        } else if snapshot.acceptance != nil {
            self = snapshot.state.isRunning || Self.hasFigures(snapshot) ? .measurements : .withoutFigures
        } else if snapshot.state.isRunning {
            self = .preparing
        } else {
            self = .unavailable
        }
    }

    /// Whether a reply's snapshot holds a figure: a sample of its gauges,
    /// a pass split for Time, or a window for Disk.
    static func hasFigures(_ snapshot: RunSnapshot) -> Bool {
        snapshot.telemetry != nil || !snapshot.phaseSummaries.isEmpty || !snapshot.flow.isEmpty
    }
}

/// The one reply the panel shows: the one being written or just finished,
/// from the live snapshot, or an earlier one from its saved record.
struct InstrumentReply: Equatable, Identifiable {
    enum Source: Equatable {
        case live
        case saved(Message)
    }

    let id: String
    /// One-based, among the chat's replies.
    let number: Int
    let date: Date?
    let source: Source
    /// False for a reply that kept no figures: one restored from an earlier
    /// build, or one that ended before its first sample. The panel shows it
    /// as such (`InstrumentPanelView.Content.withoutFigures`).
    var hasFigures = true

    var title: String { "Reply \(number)" }

    /// Whether a saved reply kept its figures. The transcript's Instruments
    /// button and the panel read the same answer.
    static func hasFigures(_ message: Message) -> Bool {
        message.role == .assistant && message.telemetry != nil
    }

    /// What the panel shows. A reply chosen from its own Instruments button
    /// in the transcript, while it is in the chat and has its figures; the
    /// live reply otherwise, which once it ends is the chat's last reply;
    /// with no live reply (after a relaunch), the last saved one. A last
    /// reply without figures stays the one shown, with `hasFigures` false.
    ///
    /// One reply, never a list: a chat of hundreds of replies costs the
    /// panel one lookup.
    static func shown(chosen: UUID?, snapshot: RunSnapshot, saved: [Message]) -> InstrumentReply? {
        let live = InstrumentPanelPresentation(snapshot: snapshot) != .idle
        let lastReply = saved.last(where: { $0.role == .assistant })
        if let chosen, let index = saved.firstIndex(where: { $0.id == chosen }),
            hasFigures(saved[index])
        {
            let message = saved[index]
            let number = saved[...index].filter { $0.role == .assistant }.count
            // The live reply that just ended is the chat's last one, with
            // more figures than its saved record keeps.
            if live, !snapshot.state.isRunning, message.id == lastReply?.id {
                return InstrumentReply(
                    id: "live", number: number, date: message.createdAt, source: .live)
            }
            return InstrumentReply(
                id: message.id.uuidString, number: number, date: message.createdAt,
                source: .saved(message))
        }
        let count = saved.filter { $0.role == .assistant }.count
        if live {
            if snapshot.state.isRunning {
                return InstrumentReply(
                    id: "live", number: count + 1, date: snapshot.startedAt, source: .live)
            }
            return InstrumentReply(
                id: "live", number: max(1, count), date: lastReply?.createdAt ?? snapshot.startedAt,
                source: .live,
                hasFigures: InstrumentPanelPresentation(snapshot: snapshot) != .withoutFigures)
        }
        guard let lastReply else { return nil }
        return InstrumentReply(
            id: lastReply.id.uuidString, number: count, date: lastReply.createdAt,
            source: .saved(lastReply), hasFigures: hasFigures(lastReply))
    }
}

/// Instruments: one reply's figures, live while it is written and as its
/// record after. It renders an immutable `RunSnapshot` (or a saved reply)
/// and reaches into nothing that runs.
///
/// One system list on one surface. The summary comes first and keeps one
/// height in every state; sections under it have sentence-case headers;
/// values use tabular digits; colour marks a series. Values swap at their
/// sample tick, charts extend by one sample, and nothing else moves.
struct InstrumentPanelView: View {
    let snapshot: RunSnapshot
    /// The chat's messages. Nil reads them from the open chat.
    var messages: [Message]? = nil
    /// The earlier reply to show, chosen from its button in the transcript.
    /// Nil reads the choice from the app; `.some(nil)` is the live reply.
    var chosenReply: UUID?? = nil
    /// Past replies of this chat's model, for All Runs. Nil reads them from
    /// the app.
    var allRuns: [RunRecord]? = nil
    /// The chat's memory plan, for Memory plan. Nil reads it from the open
    /// chat.
    var memoryPlan: BudgetPlan? = nil

    @Environment(AppModel.self) private var appModel: AppModel?
    @State private var showingAllRuns = false

    var body: some View {
        List {
            content
        }
        #if os(macOS)
            .listStyle(.inset)
        #else
            .listStyle(.insetGrouped)
            .listSectionSpacing(.compact)
            .environment(\.defaultMinListRowHeight, 0)
            // The summary starts under the title bar, not a header's height
            // below it.
            .contentMargins(.top, MRSpace.s2, for: .scrollContent)
        #endif
        .sheet(isPresented: $showingAllRuns) {
            AllRunsView(records: runs)
        }
        .accessibilityIdentifier("instruments")
    }

    // MARK: Sources

    private var savedMessages: [Message] {
        messages ?? appModel?.selectedConversation?.messages ?? []
    }

    private var runs: [RunRecord] {
        if let allRuns { return allRuns }
        guard let appModel, let conversation = appModel.selectedConversation else { return [] }
        return appModel.history(for: conversation.settings.model)
    }

    /// The plan the live reply was accepted with: the chat's plan, while its
    /// limit and model are the reply's.
    private var acceptedPlan: BudgetPlan? {
        let plan =
            memoryPlan
            ?? appModel.flatMap { model in
                model.selectedConversation.flatMap { model.budgetPlan(for: $0) }
            }
        return Self.plan(plan, describes: snapshot)
    }

    /// Whether a plan is the one a reply ran with.
    static func plan(_ plan: BudgetPlan?, describes snapshot: RunSnapshot) -> BudgetPlan? {
        guard let plan, let acceptance = snapshot.acceptance,
            plan.model == acceptance.model, plan.budgetBytes == acceptance.declaredBudgetBytes,
            !MemoryPlanText.parts(plan).isEmpty
        else { return nil }
        return plan
    }

    /// The reply on screen.
    var shownReply: InstrumentReply? {
        let chosen = chosenReply ?? appModel?.instrumentsReplyID
        return InstrumentReply.shown(chosen: chosen, snapshot: snapshot, saved: savedMessages)
    }

    // MARK: Run record

    /// Share Run Record is live for a finished reply whose record is on disk;
    /// while a reply is written its record is still being written.
    static func offersRunRecord(_ snapshot: RunSnapshot, _ record: RunRecordFile?) -> Bool {
        record != nil && !snapshot.state.isRunning
    }

    /// The run record Share offers for the reply on screen: the live reply's
    /// once it has ended, an earlier reply's while its file is still on the
    /// device.
    static func recordToShare(
        for reply: InstrumentReply?, snapshot: RunSnapshot, liveRecord: RunRecordFile?,
        savedRecord: (Message) -> RunRecordFile?
    ) -> RunRecordFile? {
        switch reply?.source {
        case .live:
            return offersRunRecord(snapshot, liveRecord) ? liveRecord : nil
        case .saved(let message):
            return savedRecord(message)
        case nil:
            return nil
        }
    }

    /// "Share Run Record…", and "Share Run Record with Token IDs…" when the
    /// Development switch put the ids in the record: the button's help.
    static func shareTitle(_ record: RunRecordFile) -> String {
        record.containsTokenIDs ? "Share Run Record with Token IDs…" : "Share Run Record…"
    }

    /// What Share in the panel's bar does for the reply on screen
    /// (`InstrumentShareBarButton`, which the panel's presenter puts in its
    /// bar).
    static func share(
        for reply: InstrumentReply?, snapshot: RunSnapshot, liveRecord: RunRecordFile?,
        savedRecord: (Message) -> RunRecordFile?
    ) -> InstrumentShare {
        guard let reply else { return .noReply }
        if case .live = reply.source, snapshot.state.isRunning { return .writing }
        if let record = recordToShare(
            for: reply, snapshot: snapshot, liveRecord: liveRecord, savedRecord: savedRecord)
        {
            return .record(record)
        }
        return .notOnDevice
    }

    // MARK: Content

    /// What the panel draws for the reply on screen.
    enum Content: Equatable {
        case noReply
        /// A reply that kept no figures: the gauge symbol and "No Figures",
        /// in place of the summary and every section.
        case withoutFigures
        case saved(Message)
        case live(InstrumentPanelPresentation)
    }

    static func content(for reply: InstrumentReply?, snapshot: RunSnapshot) -> Content {
        guard let reply else { return .noReply }
        if !reply.hasFigures { return .withoutFigures }
        switch reply.source {
        case .saved(let message): return .saved(message)
        case .live: return .live(InstrumentPanelPresentation(snapshot: snapshot))
        }
    }

    @ViewBuilder private var content: some View {
        let reply = shownReply
        let footer = RecordFooter(
            showsAllRuns: !runs.isEmpty, onAllRuns: { showingAllRuns = true })
        switch Self.content(for: reply, snapshot: snapshot) {
        case .saved(let message):
            // An earlier reply says which it is; the chat's last one needs no
            // name.
            let replies = savedMessages.lazy.filter { $0.role == .assistant }.count
            SavedReplySections(
                message: message, title: (reply?.number ?? replies) < replies ? reply?.title : nil,
                footer: footer)
        case .live(let presentation):
            liveContent(presentation, footer: footer)
        case .withoutFigures:
            Self.withoutFigures
        case .noReply:
            Self.noReplies
        }
    }

    private static var noReplies: some View {
        Section {
            ContentUnavailableView(
                "No Replies Yet", systemImage: "gauge.with.needle",
                description: Text("Send a message to see it here."))
                .listRowBackground(Color.clear)
        }
    }

    /// A reply with no figures: the state alone, with no stage, bar,
    /// gauges or sentence (section 8).
    private static var withoutFigures: some View {
        Section {
            ContentUnavailableView("No Figures", systemImage: "gauge.with.needle")
                .listRowBackground(Color.clear)
                .accessibilityIdentifier("instruments-no-figures")
        }
    }

    @ViewBuilder private func liveContent(
        _ presentation: InstrumentPanelPresentation, footer: RecordFooter
    ) -> some View {
        switch presentation {
        case .idle:
            Self.noReplies
        case .unavailable:
            Section {
                ContentUnavailableView(
                    "This reply didn't start", systemImage: "exclamationmark.circle")
                    .listRowBackground(Color.clear)
            }
        case .preparing:
            Section {
                InstrumentSummary(snapshot: snapshot)
            }
        case .withoutFigures:
            Self.withoutFigures
        case .measurements:
            LiveSections(snapshot: snapshot, plan: acceptedPlan, footer: footer)
        }
    }

    // MARK: Which sections show

    /// Time shows once a pass has been split.
    static func showsTime(_ snapshot: RunSnapshot) -> Bool {
        !snapshot.phaseBars.isEmpty
    }

    /// Disk shows once a window, a wait or a read-ahead measurement exists,
    /// or while a reply whose engine reports its reads is written.
    static func showsDisk(_ snapshot: RunSnapshot) -> Bool {
        !snapshot.flow.isEmpty || !DiskRows.rows(stalls: snapshot.stalls, readAhead: snapshot.readAhead).isEmpty
            || (snapshot.state.isRunning && snapshot.telemetry?.reportsByteAccounting != false)
    }
}

// MARK: - Share Run Record

/// What Share Run Record does for the reply Instruments shows.
enum InstrumentShare: Equatable {
    /// The reply's record is on the device: Share opens the share sheet.
    case record(RunRecordFile)
    /// The reply is being written, and its record with it.
    case writing
    /// The reply's record is no longer on the device (the recorder keeps the
    /// latest `RunTraceRecorder.Retention.keep`), or it never had one.
    case notOnDevice
    /// The chat has no reply yet.
    case noReply

    var record: RunRecordFile? {
        if case .record(let record) = self { return record }
        return nil
    }

    /// The button's name: "Share Run Record", "…with Token IDs" when the
    /// Development switch put the ids in the record.
    var title: String {
        record?.containsTokenIDs == true ? "Share Run Record with Token IDs" : "Share Run Record"
    }

    /// Why the button is dimmed, for VoiceOver. Nothing on the screen says
    /// it.
    var dimmedHint: String? {
        switch self {
        case .record: nil
        case .writing: "Available when the reply is finished."
        case .notOnDevice: "This reply's run record is no longer on this device."
        case .noReply: "Available after the first reply."
        }
    }
}

/// Share Run Record in Instruments' bar: the system's share symbol, at the
/// bar's leading side. Live for a reply whose record is on the device;
/// dimmed, in the same place, while the reply is written or once its record
/// is gone, so the bar keeps its shape.
struct InstrumentShareButton: View {
    let share: InstrumentShare

    var body: some View {
        Group {
            if let record = share.record {
                ShareLink(item: record.url) { label }
                    .accessibilityLabel(share.title)
                    .help(InstrumentPanelView.shareTitle(record))
            } else {
                Button {} label: { label }
                    .accessibilityLabel(share.title)
                    .disabled(true)
                    .accessibilityHint(share.dimmedHint ?? "")
            }
        }
        .accessibilityIdentifier("instruments.share-run-record")
    }

    private var label: some View {
        Label(share.title, systemImage: "square.and.arrow.up")
            .labelStyle(.iconOnly)
            #if os(iOS)
                .frame(
                    minWidth: MRLayout.minimumTouchTarget,
                    minHeight: MRLayout.minimumTouchTarget)
                .contentShape(Rectangle())
            #endif
    }
}

/// Share for the reply Instruments shows in one chat, read from the app:
/// the reply being written or the last one, or the earlier reply opened
/// from its own button.
struct InstrumentShareBarButton: View {
    let conversationID: UUID

    @Environment(AppModel.self) private var model

    var body: some View {
        let snapshot = model.runSnapshot(for: conversationID)
        let reply = InstrumentReply.shown(
            chosen: model.instrumentsReplyID, snapshot: snapshot,
            saved: model.conversation(conversationID)?.messages ?? [])
        InstrumentShareButton(
            share: InstrumentPanelView.share(
                for: reply, snapshot: snapshot,
                liveRecord: model.latestRunRecord(for: conversationID),
                savedRecord: { model.runRecord(forReply: $0.id, in: conversationID) }))
    }
}

// MARK: - The live reply

/// Every section of a reply that the engine accepted, in reading order.
private struct LiveSections: View {
    let snapshot: RunSnapshot
    let plan: BudgetPlan?
    let footer: RecordFooter

    private var memory: InstrumentMemory? {
        snapshot.telemetry.map {
            InstrumentMemory(telemetry: $0, latchedBreach: snapshot.budgetBreached)
        }
    }

    /// The byte-accounting state, or nil for an engine that does not count
    /// its reads.
    private var accounting: MetricEvidenceStatus? {
        guard snapshot.telemetry?.reportsByteAccounting != false else {
            if case .failed = snapshot.accountingStatus { return snapshot.accountingStatus }
            return nil
        }
        return snapshot.accountingStatus
    }

    var body: some View {
        Section {
            InstrumentSummary(snapshot: snapshot)
        }
        notices
        if InstrumentPanelView.showsTime(snapshot) {
            InstrumentSection("Time") {
                ForEach(snapshot.phaseBars, id: \.passKind) { bar in
                    PhaseSplitBar(summary: bar)
                }
            }
        }
        if InstrumentPanelView.showsDisk(snapshot) {
            InstrumentSection("Disk") {
                DiskChart(samples: snapshot.flow)
                    .padding(.vertical, MRSpace.s1)
                ForEach(DiskRows.rows(stalls: snapshot.stalls, readAhead: snapshot.readAhead)) { row in
                    InstrumentValueRow(row.label, value: row.value, spokenValue: row.spokenValue)
                        .instrumentValueRow()
                }
            }
        }
        if let cache = snapshot.cache, ExpertCacheFigures.shows(cache) {
            InstrumentSection("Expert cache") {
                InstrumentFigures(figures: ExpertCacheFigures.figures(cache))
                    .padding(.vertical, MRSpace.s1)
            }
        }
        let history = TemperatureHistory.lines(snapshot.thermalTrail)
        if !history.isEmpty {
            InstrumentSection("Temperature history") {
                ForEach(history, id: \.self) { line in
                    Text(line).monospacedDigit()
                        .instrumentValueRow()
                }
            }
        }
        let record = snapshot.reproducibility
        if record != nil || accounting != nil || footer.shows {
            InstrumentSection("Record") {
                if let record {
                    InstrumentValueRow("Sampler", value: record.samplingMode.capitalizedFirst)
                        .instrumentValueRow()
                    InstrumentValueRow("Last token", value: String(record.tokenID))
                        .instrumentValueRow()
                    if let gap = record.top1Top2Gap, gap.isFinite {
                        InstrumentValueRow("Top-1 margin", value: String(format: "%.4f", gap))
                            .instrumentValueRow()
                    }
                }
                footer.digest(record?.logitsDigest)
                if let accounting {
                    ByteAccountingRow(status: accounting)
                        .instrumentValueRow()
                }
                footer.allRuns
            }
        }
        if let plan {
            InstrumentSection(MemoryPlanText.title) {
                MemoryPlanView(plan: plan)
                    .padding(.vertical, MRSpace.s1)
                if let memory { MemoryDetailRows(memory: memory) }
            }
        } else if let memory, !memory.details.isEmpty {
            InstrumentSection("Memory") {
                MemoryDetailRows(memory: memory)
            }
        }
    }

    /// A mismatch and an overshoot are states of the reply, shown under the
    /// summary, before every section.
    @ViewBuilder private var notices: some View {
        let mismatch: MetricEvidenceStatus? = {
            if case .failed = snapshot.accountingStatus { return snapshot.accountingStatus }
            return nil
        }()
        let over = memory?.overText
        if mismatch != nil || over != nil {
            Section {
                if let over {
                    MRNotice(over, kind: .failure)
                        .accessibilityIdentifier("instruments-over-limit")
                }
                if let mismatch {
                    ByteAccountingRow(status: mismatch)
                        .accessibilityIdentifier("instruments-mismatch")
                }
            }
        }
    }
}

/// Memory figures the summary does not show: the peak while a reply is
/// written, what the app held before it, and a large compressed share.
private struct MemoryDetailRows: View {
    let memory: InstrumentMemory

    var body: some View {
        ForEach(memory.details) { row in
            InstrumentValueRow(
                row.label, value: row.value, spokenValue: row.spokenValue, isFailure: row.isFailure)
                .instrumentValueRow()
        }
    }
}

/// The end of the Record section: the digest with Copy beside it, and All
/// Runs. Share is the panel's, in its bar (`InstrumentShareButton`).
struct RecordFooter {
    let showsAllRuns: Bool
    let onAllRuns: () -> Void

    /// Whether the section has something of this footer's to show.
    var shows: Bool { showsAllRuns }

    @ViewBuilder func digest(_ digest: String?) -> some View {
        if let digest {
            DigestRow(digest: digest)
                .instrumentValueRow()
        }
    }

    @ViewBuilder var allRuns: some View {
        if showsAllRuns {
            Button(action: onAllRuns) {
                HStack {
                    Text("All Runs")
                        .foregroundStyle(.primary)
                    Spacer(minLength: MRSpace.s2)
                    Image(systemName: "chevron.forward")
                        .font(MRTextStyle.footnote.font.weight(.semibold))
                        .foregroundStyle(.tertiary)
                        .accessibilityHidden(true)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .instrumentValueRow()
            .accessibilityIdentifier("instruments-all-runs")
        }
    }
}

// MARK: - A saved reply

/// An earlier reply, from what its message kept: its stage, speed, memory,
/// where its time went and its digest.
private struct SavedReplySections: View {
    let message: Message
    let title: String?
    let footer: RecordFooter

    var body: some View {
        Section {
            InstrumentSummary(message: message)
        } header: {
            if let title {
                Text("\(title), \(MRFormat.relativeDate(message.createdAt))")
                    .font(MRTextStyle.footnote.font)
                    .foregroundStyle(.secondary)
                    .textCase(nil)
                    .accessibilityIdentifier("instruments-reply-title")
            }
        }
        if let telemetry = message.telemetry {
            let memory = InstrumentMemory(message: telemetry)
            if let over = memory.overText {
                Section { MRNotice(over, kind: .failure) }
            }
            let bars = [telemetry.prefillPhase, telemetry.decodePhaseAggregate].compactMap { $0 }
            if !bars.isEmpty {
                InstrumentSection("Time") {
                    ForEach(bars, id: \.passKind) { PhaseSplitBar(summary: $0) }
                }
            }
        }
        if message.telemetry?.logitsDigest != nil || footer.shows {
            InstrumentSection("Record") {
                footer.digest(message.telemetry?.logitsDigest)
                footer.allRuns
            }
        }
    }
}

// MARK: - All Runs

/// Past replies of this model: date, memory, speed, peak, temperature and
/// digest. A sortable table where there is room, a list on iPhone.
struct AllRunsView: View {
    let records: [RunRecord]

    @Environment(\.dismiss) private var dismiss
    #if os(iOS)
        @Environment(\.horizontalSizeClass) private var sizeClass
    #endif
    @State private var order = [KeyPathComparator(\RunRecord.at, order: .reverse)]

    var body: some View {
        NavigationStack {
            Group {
                #if os(iOS)
                    if sizeClass == .compact { list } else { table }
                #else
                    table
                #endif
            }
            .navigationTitle("All Runs")
            #if os(iOS)
                .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
        #if os(macOS)
            .frame(minWidth: 640, minHeight: 360)
        #endif
    }

    private var sorted: [RunRecord] { records.sorted(using: order) }

    private var table: some View {
        Table(sorted, sortOrder: $order) {
            TableColumn("Date", value: \.at) { Text(MRFormat.relativeDate($0.at)) }
            TableColumn("Memory", value: \.declaredBudgetBytes) {
                Text(MRFormat.size($0.declaredBudgetBytes)).monospacedDigit()
            }
            TableColumn("Speed", value: \.sortableRate) {
                Text(Self.speed($0)).monospacedDigit()
            }
            TableColumn("Peak", value: \.peakFootprintBytes) {
                Text(MRFormat.size($0.peakFootprintBytes)).monospacedDigit()
                    .foregroundStyle($0.budgetRespected ? AnyShapeStyle(.primary) : AnyShapeStyle(MRColor.failure))
            }
            TableColumn("Temperature", value: \.thermalState.rawValue) { Text(InstrumentWords.temperature($0.thermalState) ?? "") }
            TableColumn("Digest", value: \.logitsDigest) {
                Text(MRFormat.shortDigest($0.logitsDigest))
                    .font(MRTextStyle.monospacedFootnote.font)
            }
        }
    }

    #if os(iOS)
        private var list: some View {
            List(sorted) { record in
                VStack(alignment: .leading, spacing: MRSpace.s1) {
                    HStack(alignment: .firstTextBaseline) {
                        Text(MRFormat.relativeDate(record.at))
                        Spacer()
                        Text(Self.speed(record)).monospacedDigit().foregroundStyle(.secondary)
                    }
                    HStack(alignment: .firstTextBaseline) {
                        Text("Peak \(MRFormat.size(record.peakFootprintBytes)) of \(MRFormat.size(record.declaredBudgetBytes))")
                            .monospacedDigit()
                            .foregroundStyle(
                                record.budgetRespected ? AnyShapeStyle(.secondary) : AnyShapeStyle(MRColor.failure))
                        Spacer()
                        Text(MRFormat.shortDigest(record.logitsDigest))
                            .font(MRTextStyle.monospacedFootnote.font)
                            .foregroundStyle(.secondary)
                    }
                    .font(MRTextStyle.secondary.font)
                }
                .accessibilityElement(children: .combine)
            }
        }
    #endif

    /// The rate in the status line's own form: "1.8 tok/s", "12 s/token".
    static func speed(_ record: RunRecord) -> String {
        MRFormat.statusRate(record.tokensPerSecond) ?? ""
    }
}

// MARK: - Helpers

/// A section of the panel: a sentence-case header in headline type.
struct InstrumentSection<Content: View>: View {
    let title: String
    @ViewBuilder var content: Content

    init(_ title: String, @ViewBuilder content: () -> Content) {
        self.title = title
        self.content = content()
    }

    var body: some View {
        Section {
            content
        } header: {
            Text(title)
                .font(MRTextStyle.headline.font)
                .foregroundStyle(.primary)
                .textCase(nil)
                .accessibilityAddTraits(.isHeader)
        }
    }
}

extension View {
    /// A row of one label and one value, as tight as Time's legend rows.
    @ViewBuilder
    func instrumentValueRow() -> some View {
        #if os(iOS)
            self.listRowInsets(.vertical, MRSpace.s2)
        #else
            self
        #endif
    }
}

extension String {
    /// "Greedy" for "greedy".
    fileprivate var capitalizedFirst: String {
        prefix(1).uppercased() + dropFirst()
    }
}

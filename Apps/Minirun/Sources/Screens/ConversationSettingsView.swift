import MinirunKit
import MinirunRunners
import ModelAdapters
import SwiftUI

/// Chat Settings: the model, the memory, the reply length and, where the
/// model supports them, Draft ahead and KV cache of one chat.
///
/// A system form. Changes apply as they are made; there is no primary
/// action. While a reply is written every control is disabled and the form
/// has one footer. The view sets no title of its own: the iPhone sheet names
/// it, and in the inspector column a title would rename the chat beside it.
struct ConversationSettingsView: View {
    let conversationID: UUID

    @Environment(AppModel.self) private var model

    private var conversation: Conversation? { model.conversation(conversationID) }
    private var isRunning: Bool { model.isRunning(conversationID) }

    var body: some View {
        if let conversation {
            form(conversation)
        } else {
            ContentUnavailableView(
                ChatSettingsText.noChatSelected,
                systemImage: "bubble.left.and.bubble.right")
        }
    }

    private func form(_ conversation: Conversation) -> some View {
        let capabilities = model.capabilities(for: conversation.settings.model)
        let plan = model.budgetPlan(for: conversation)
        let advanced = ChatSettingsAdvanced(
            readAhead: plan?.strategy == .residency,
            expertReadAhead: capabilities?.supportedKnobs.contains("expertReadAhead") == true,
            expertCacheSize: capabilities?.supportedKnobs.contains("expertPoolSlots") == true)
        return Form {
            Section {
                modelRow(conversation)
            }

            if let plan, let entry = model.entry(conversation.settings.model) {
                Section {
                    MemoryDialView(
                        plan: plan, entry: entry, role: .conversation, readOnly: isRunning
                    ) { bytes in
                        guard !isRunning else { return }
                        model.setBudget(bytes, in: conversationID)
                    }
                }
            }

            Section {
                reply(conversation)
            } footer: {
                if isRunning && !advanced.isPresent {
                    Text(MemoryDialText.availableWhenReplyFinishes)
                }
            }

            if advanced.isPresent {
                Section {
                    if let notice = plan?.readAheadRefusal?.notice {
                        MRNotice(
                            notice.text,
                            action: notice.action.map { action in
                                .init(action.title) {
                                    model.update(conversationID) {
                                        $0.settings.deterministicReadAheadLayers = nil
                                    }
                                }
                            },
                            details: notice.details)
                    }
                    DisclosureGroup(ChatSettingsText.advanced) {
                        advancedRows(conversation, advanced)
                    }
                } footer: {
                    if isRunning { Text(MemoryDialText.availableWhenReplyFinishes) }
                }
            }
        }
        .mrGroupedForm()
        .disabled(isRunning)
        .mrAnimation(.layout, value: isRunning)
    }

    // MARK: Model

    private func modelRow(_ conversation: Conversation) -> some View {
        let current = conversation.settings.model
        let row = ChatSettingsModelRow(model, current: current)
        return LabeledContent(ChatSettingsText.model) {
            Menu {
                Picker(
                    ChatSettingsText.model,
                    selection: Binding(
                        get: { current },
                        set: { model.selectModel($0, in: conversationID) })
                ) {
                    ForEach(row.choices) { choice in
                        if let id = choice.modelID {
                            Button {
                            } label: {
                                ModelPickerMenuItemLabel(
                                    baseName: choice.baseName, precisionTag: choice.precisionTag)
                            }
                            .tag(id)
                        }
                    }
                }
                .pickerStyle(.inline)
                .labelsHidden()
                if !row.unavailable.isEmpty {
                    Section {
                        ForEach(row.unavailable, id: \.id) { item in
                            Button {
                            } label: {
                                Text(item.name)
                                if let reason = item.reason {
                                    Text(reason)
                                }
                            }
                            .disabled(true)
                        }
                    }
                }
            } label: {
                ChatSettingsMenuLabel(title: row.title)
            }
            .disabled(!row.opens)
            .accessibilityLabel(ChatSettingsText.model)
            .accessibilityValue(row.title)
            .accessibilityIdentifier("chat-settings-model")
        }
    }

    // MARK: Reply

    @ViewBuilder private func reply(_ conversation: Conversation) -> some View {
        let ceiling = model.responseTokenCeiling(for: conversation)
        ReplyLengthControl(
            value: Binding(
                get: { conversation.settings.maximumNewTokens },
                set: { newValue in
                    model.update(conversationID) { $0.settings.maximumNewTokens = newValue }
                }),
            ceiling: ceiling,
            isDisabled: isRunning || ceiling <= 1)
        // Thinking is chosen in the composer, not here: one place.
        if model.capabilities(for: conversation.settings.model)?.hasDraftHead == true {
            Toggle(
                ChatSettingsText.draftAhead,
                isOn: Binding(
                    get: { model.draftsAhead(in: conversation) },
                    set: { model.setDraftsAhead($0, in: conversationID) }))
            .accessibilityIdentifier("chat-settings-draft-ahead")
        }
        if model.capabilities(for: conversation.settings.model)?.supportsKVQuantization == true {
            kvCacheRow(conversation)
        }
    }

    private func kvCacheRow(_ conversation: Conversation) -> some View {
        let current = model.kvQuantMode(in: conversation)
        let label = KVCacheOptions.label(current)
        return LabeledContent(ChatSettingsText.kvCache) {
            Menu {
                Picker(
                    ChatSettingsText.kvCache,
                    selection: Binding(
                        get: { current },
                        set: { model.setKVQuantMode($0, in: conversationID) })
                ) {
                    ForEach(KVCacheOptions.options) { option in
                        Text(option.title).tag(option.mode)
                    }
                }
                .pickerStyle(.inline)
                .labelsHidden()
            } label: {
                ChatSettingsMenuLabel(title: label)
            }
            .accessibilityLabel(ChatSettingsText.kvCache)
            .accessibilityValue(label)
            .accessibilityIdentifier("chat-settings-kv-cache")
        }
        .disabled(isRunning)
    }

    // MARK: Advanced

    @ViewBuilder private func advancedRows(
        _ conversation: Conversation, _ advanced: ChatSettingsAdvanced
    ) -> some View {
        if advanced.readAhead {
            MemoryReadAheadRow(
                depth: Binding(
                    get: { conversation.settings.deterministicReadAheadLayers },
                    set: { newValue in
                        model.update(conversationID) {
                            $0.settings.deterministicReadAheadLayers = newValue
                        }
                    }))
        }
        if advanced.expertReadAhead {
            AutomaticStepper(
                title: ChatSettingsText.expertReadAhead, range: 0...4,
                value: Binding(
                    get: { conversation.settings.expertReadAhead },
                    set: { newValue in
                        model.update(conversationID) { $0.settings.expertReadAhead = newValue }
                    }))
        }
        if advanced.expertCacheSize {
            AutomaticStepper(
                title: ChatSettingsText.expertCacheSize, range: 1...64,
                value: Binding(
                    get: { conversation.settings.expertPoolSlots },
                    set: { newValue in
                        model.update(conversationID) { $0.settings.expertPoolSlots = newValue }
                    }))
        }
    }
}

/// Which Advanced rows a chat's model has.
struct ChatSettingsAdvanced: Equatable {
    var readAhead: Bool
    var expertReadAhead: Bool
    var expertCacheSize: Bool

    var isPresent: Bool { readAhead || expertReadAhead || expertCacheSize }
}

/// The words of Chat Settings.
enum ChatSettingsText {
    static let title = "Chat Settings"
    static let noChatSelected = "No Chat Selected"
    static let model = "Model"
    static let noModels = "No Models"
    static let loading = "Loading…"
    static let chooseModel = "Choose a Model"
    static let replyLength = "Reply length"
    static let draftAhead = "Draft ahead"
    static let kvCache = "KV cache"
    static let custom = "Custom"
    static let customMenuItem = "Custom…"
    static let advanced = "Advanced"
    static let expertReadAhead = "Expert read ahead"
    static let expertCacheSize = "Expert cache size"

    /// Why a model cannot be chosen, as the subtitle of its menu item, in
    /// the model layer's words.
    static func reason(_ availability: ModelRunAvailability) -> String? {
        availability.isAvailable ? nil : availability.productReason
    }
}

/// The Model row of Chat Settings: its value, the models it offers, the
/// models it lists disabled with their reason, and whether it opens.
struct ChatSettingsModelRow: Equatable {
    struct Unavailable: Equatable {
        let id: ModelID
        let name: String
        let reason: String?
    }

    let choices: [ModelPickerChoice]
    let title: String
    let unavailable: [Unavailable]
    let opens: Bool

    @MainActor
    init(_ model: AppModel, current: ModelID) {
        choices = model.modelPickerChoices(current: current)
        let available = Set(choices.compactMap(\.modelID))
        // A model whose entry is still awaited is loading, not yet a model
        // this version cannot use; the chat's own model is listed as such
        // before its entry arrives.
        var unavailable = model.entries
            .filter { !available.contains($0.id) }
            .sorted { ModelDescriptor.areInCatalogOrder($0.descriptor, $1.descriptor) }
            .map { entry in
                let presented = model.presentedDescriptor(for: entry.id) ?? entry.descriptor
                return Unavailable(
                    id: entry.id, name: presented.compactName,
                    reason: model.isAwaitingCatalogEntry(for: entry.id)
                        ? ChatSettingsText.loading
                        : ChatSettingsText.reason(model.modelAvailability(for: entry.id)))
            }
        let awaitsCurrent = model.isAwaitingCatalogEntry(for: current)
        if awaitsCurrent, !available.contains(current),
            !unavailable.contains(where: { $0.id == current })
        {
            unavailable.insert(
                Unavailable(
                    id: current, name: model.displayName(of: current),
                    reason: ChatSettingsText.loading),
                at: 0)
        }
        self.unavailable = unavailable
        if let selected = choices.first(where: { $0.modelID == current }) {
            title = selected.displayName
        } else if awaitsCurrent {
            title = ChatSettingsText.loading
        } else {
            title = choices.isEmpty ? ChatSettingsText.noModels : ChatSettingsText.chooseModel
        }
        opens = !choices.isEmpty
    }
}

/// A menu's current value with the system's up and down chevron, as a
/// pop-up button reads in a form.
struct ChatSettingsMenuLabel: View {
    let title: String

    var body: some View {
        HStack(spacing: MRSpace.s1) {
            Text(title)
                .lineLimit(1)
                .truncationMode(.middle)
            #if os(iOS)
                Image(systemName: "chevron.up.chevron.down")
                    .imageScale(.small)
                    .accessibilityHidden(true)
            #endif
        }
    }
}

/// Two-line item label inside open model menus and pickers: clean base name
/// on the first line and uniform precision tag on the subtitle line.
struct ModelPickerMenuItemLabel: View {
    let baseName: String
    let precisionTag: String?

    var body: some View {
        Text(baseName)
        if let precisionTag {
            Text(precisionTag)
        }
    }
}

/// The choices of the KV cache precision menu for models that support runtime
/// KV cache quantization.
enum KVCacheOptions {
    struct Option: Equatable, Identifiable {
        let title: String
        let mode: Qwen4KVQuantMode

        var id: Qwen4KVQuantMode { mode }
    }

    static let options: [Option] = [
        Option(title: "Full", mode: .bf16),
        Option(title: "8-bit", mode: .q8),
        Option(title: "4-bit", mode: .q4),
    ]

    static func label(_ mode: Qwen4KVQuantMode) -> String {
        switch mode {
        case .bf16: return "Full"
        case .q8: return "8-bit"
        case .q4: return "4-bit"
        }
    }
}

// MARK: - Reply length

/// The choices of the Reply length menu.
enum ReplyLengthOptions {
    struct Option: Equatable, Identifiable {
        let title: String
        let tokens: Int

        var id: Int { tokens }
    }

    static let short = 512
    static let medium = 2_048
    static let long = 8_192

    /// Short, Medium and Long where the ceiling holds them, then Maximum,
    /// which is the ceiling. A `current` value that is none of them (a
    /// model's own default, or a custom entry) is listed where it falls, so
    /// the menu marks what the chat uses.
    static func options(ceiling: Int, current: Int? = nil) -> [Option] {
        let ceiling = max(1, ceiling)
        var options = [("Short", short), ("Medium", medium), ("Long", long)]
            .filter { $0.1 < ceiling }
            .map { Option(title: "\($0.0) (\(MRFormat.grouped($0.1)))", tokens: $0.1) }
        options.append(Option(title: "Maximum (\(MRFormat.grouped(ceiling)))", tokens: ceiling))
        if let current, (1..<ceiling).contains(current),
            !options.contains(where: { $0.tokens == current })
        {
            options.append(Option(title: MRFormat.tokens(current), tokens: current))
            options.sort { $0.tokens < $1.tokens }
        }
        return options
    }

    /// What the row shows: "Maximum" for the ceiling, else the value in
    /// tokens.
    static func label(_ value: Int, ceiling: Int) -> String {
        value == max(1, ceiling) ? "Maximum" : MRFormat.tokens(value)
    }

    /// The value a custom entry sets, or nil when it is out of range, in
    /// which case the previous value stays.
    static func custom(_ text: String, ceiling: Int) -> Int? {
        let digits = text.filter(\.isNumber)
        guard !digits.isEmpty, digits.count == text.trimmingCharacters(in: .whitespaces).count,
            let value = Int(digits), (1...max(1, ceiling)).contains(value)
        else { return nil }
        return value
    }

    /// "Enter 1 to 12,584.", under a custom entry that is out of range.
    static func rangeHint(ceiling: Int) -> String {
        "Enter 1 to \(MRFormat.grouped(ceiling))."
    }
}

/// Reply length: a menu of lengths and Custom…, which opens a number field.
/// The row shows the value in tokens.
struct ReplyLengthControl: View {
    @Binding var value: Int
    let ceiling: Int
    var isDisabled = false

    @State private var isEditingCustom = false
    @State private var customText = ""
    @State private var customIsInvalid = false
    @FocusState private var customFocused: Bool

    var body: some View {
        LabeledContent(ChatSettingsText.replyLength) {
            Menu {
                Picker(ChatSettingsText.replyLength, selection: $value) {
                    ForEach(ReplyLengthOptions.options(ceiling: ceiling, current: value)) { option in
                        Text(option.title).tag(option.tokens)
                    }
                }
                .pickerStyle(.inline)
                .labelsHidden()
                Button(ChatSettingsText.customMenuItem) {
                    customText = String(value)
                    customIsInvalid = false
                    isEditingCustom = true
                    customFocused = true
                }
            } label: {
                ChatSettingsMenuLabel(title: ReplyLengthOptions.label(value, ceiling: ceiling))
            }
            .accessibilityLabel(ChatSettingsText.replyLength)
            .accessibilityValue(ReplyLengthOptions.label(value, ceiling: ceiling))
            .accessibilityIdentifier("chat-settings-reply-length")
        }
        .disabled(isDisabled)

        if isEditingCustom {
            LabeledContent(ChatSettingsText.custom) {
                TextField(ChatSettingsText.custom, text: $customText)
                    .multilineTextAlignment(.trailing)
                    .monospacedDigit()
                    .focused($customFocused)
                    .submitLabel(.done)
                    .onSubmit(commit)
                    #if os(iOS)
                        .keyboardType(.numberPad)
                        .toolbar {
                            ToolbarItemGroup(placement: .keyboard) {
                                Spacer()
                                Button("Done", action: commit)
                            }
                        }
                    #endif
                    .accessibilityLabel(ChatSettingsText.replyLength)
                    .accessibilityIdentifier("chat-settings-reply-length-custom")
            }
            .onChange(of: customFocused) { _, focused in
                if !focused { commit() }
            }
            .mrNoticeTransition()
            if customIsInvalid {
                MRNotice(ReplyLengthOptions.rangeHint(ceiling: ceiling))
                    .mrNoticeTransition()
            }
        }
    }

    private func commit() {
        guard isEditingCustom else { return }
        guard let typed = ReplyLengthOptions.custom(customText, ceiling: ceiling) else {
            withAnimation(MRMotion.layout) { customIsInvalid = true }
            return
        }
        value = typed
        customFocused = false
        withAnimation(MRMotion.layout) {
            customIsInvalid = false
            isEditingCustom = false
        }
    }
}

// MARK: - Automatic or a number

/// A setting that is Automatic or a number: a stepper whose step below the
/// range's start is Automatic.
struct AutomaticStepper: View {
    let title: String
    let range: ClosedRange<Int>
    @Binding var value: Int?

    private var automatic: Int { range.lowerBound - 1 }
    private var shown: String { value.map(String.init) ?? MemoryDialText.automatic }

    var body: some View {
        Stepper(
            value: Binding(
                get: { value ?? automatic },
                set: { value = $0 == automatic ? nil : $0 }),
            in: automatic...range.upperBound
        ) {
            LabeledContent(title) {
                Text(shown).monospacedDigit()
            }
        }
        .accessibilityLabel(title)
        .accessibilityValue(shown)
    }
}

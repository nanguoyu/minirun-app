import MinirunKit
import SwiftUI

#if os(macOS)
    import AppKit
#endif

// Settings: General, Storage, Models, About and Development.
//
// Each section is one view that works in any container: pushed in the
// iPhone and iPad sheet's navigation stack, or beside Settings' sidebar in
// the Mac window. A section sets its navigation title and draws a grouped
// `Form` (Models, its list); it never asks which container holds it.
// `SettingsContent` is the sheet's list of pages, and `SettingsSectionView`
// is one section by name.

/// The sections Settings shows, in order. Development is last on every
/// platform. The Mac shows About as the standard About panel, so its
/// Settings has no About page.
enum SettingsSections {
    static var shown: [AppModel.SettingsSection] {
        #if os(macOS)
            [.general, .storage, .models, .development]
        #else
            [.general, .storage, .models, .about, .development]
        #endif
    }
}

#if os(iOS)
    /// The list of Settings' pages, each pushing its page. Put it in a
    /// `NavigationStack` inside the sheet; the sheet adds Done. The Mac's
    /// Settings is `MacSettingsView`, which takes the window.
    struct SettingsContent: View {
        var body: some View {
            List {
                ForEach(SettingsSections.shown) { section in
                    NavigationLink {
                        SettingsSectionView(section: section)
                    } label: {
                        Label(section.rawValue, systemImage: section.systemImage)
                    }
                    .accessibilityIdentifier("settings-section-\(section.rawValue)")
                }
            }
            .mrGroupedForm()
            .navigationTitle("Settings")
        }
    }
#endif

enum SettingsLayout {
    /// A Settings page's reading width on the Mac. System Settings' own
    /// detail column is about this wide.
    static let macPaneWidth: CGFloat = 560
}

/// One section of Settings, by name.
///
/// In the iPhone and iPad sheet a page's title is inline, as the list of
/// pages' is, and the page says so itself. Left `.automatic` it takes the
/// mode of the item under it. A route that opens the sheet on a page
/// (`openSettings`) lays the page out while the list under it, not yet
/// drawn, is still `.automatic`: the iPad then drew a large title over the
/// page's first header and kept it.
struct SettingsSectionView: View {
    let section: AppModel.SettingsSection

    var body: some View {
        page
            #if os(iOS)
                .navigationBarTitleDisplayMode(.inline)
            #endif
    }

    @ViewBuilder private var page: some View {
        switch section {
        case .general: GeneralSettingsView()
        case .storage: StorageSettingsView()
        case .about: AboutView()
        case .models: ModelCatalogView()
        case .development: DevelopmentSettingsView()
        }
    }
}

// MARK: - General

/// What new chats start with, updates on the Mac, and the two download
/// options of Advanced.
struct GeneralSettingsView: View {
    @Environment(AppModel.self) private var model
    #if os(macOS)
        // Optional: previews and the hosted test bundle draw this page
        // without an updater, and the Updates group is then absent.
        @Environment(SoftwareUpdater.self) private var updater: SoftwareUpdater?
    #endif

    var body: some View {
        Form {
            MRSection(GeneralSettingsCopy.newChats) {
                defaultModelRow
                Toggle(GeneralSettingsCopy.showInstruments, isOn: showsInstruments)
            }

            #if os(macOS)
                LocalServerSettingsSection()
                if let updater, updater.state == .running {
                    updates(updater)
                }
                MRSection {
                    LabeledContent(GeneralSettingsCopy.chatsFolder) {
                        Button(GeneralSettingsCopy.showInFinder) {
                            NSWorkspace.shared.selectFile(
                                nil,
                                inFileViewerRootedAtPath: model.conversationStore.directory.path)
                        }
                    }
                }
            #endif

            MRSection {
                NavigationLink(GeneralSettingsCopy.advanced) {
                    DownloadOptionsSettingsView()
                }
            }
        }
        .mrGroupedForm()
        .navigationTitle(AppModel.SettingsSection.general.rawValue)
    }

    // MARK: New chats

    /// The model New Chat starts with: the stated default, or a ready one
    /// when that default is not on this device (`AppModel.newChatModel`).
    private var newChatModel: ModelID? { model.newChatModel }

    /// A menu of the models that can chat on this device. With none, the row
    /// says None and offers nothing.
    @ViewBuilder private var defaultModelRow: some View {
        let choices = model.modelPickerChoices(current: model.defaults.model)
            .filter(\.isSelectable)
        if choices.isEmpty {
            LabeledContent(GeneralSettingsCopy.defaultModel, value: GeneralSettingsCopy.none)
        } else {
            let selectedTitle =
                choices.first(where: { $0.modelID == newChatModel })?.displayName
                ?? GeneralSettingsCopy.none
            LabeledContent(GeneralSettingsCopy.defaultModel) {
                Menu {
                    Picker(GeneralSettingsCopy.defaultModel, selection: defaultModel(choices)) {
                        if !choices.contains(where: { $0.modelID == newChatModel }) {
                            Text(GeneralSettingsCopy.none).tag(ModelID?.none)
                        }
                        ForEach(choices) { choice in
                            Button {
                            } label: {
                                ModelPickerMenuItemLabel(
                                    baseName: choice.baseName, precisionTag: choice.precisionTag)
                            }
                            .tag(choice.modelID)
                        }
                    }
                    .pickerStyle(.inline)
                    .labelsHidden()
                } label: {
                    ChatSettingsMenuLabel(title: selectedTitle)
                }
                .accessibilityLabel(GeneralSettingsCopy.defaultModel)
                .accessibilityValue(selectedTitle)
            }
        }
    }

    private func defaultModel(_ choices: [ModelPickerChoice]) -> Binding<ModelID?> {
        Binding(
            get: {
                choices.contains { $0.modelID == newChatModel } ? newChatModel : nil
            },
            set: { id in
                guard let id, model.modelAvailability(for: id).isAvailable else { return }
                model.setDefaultModel(id)
            })
    }

    /// The person decides whether Instruments opens when a reply has
    /// finished or was stopped. On by default on every device (owner,
    /// 2026-12-10).
    private var showsInstruments: Binding<Bool> {
        Binding(
            get: { model.defaults.telemetryDensity == .cockpit },
            set: { model.defaults.telemetryDensity = $0 ? .cockpit : .strip })
    }

    // MARK: Updates

    #if os(macOS)
        /// Only in a build that can update itself. A build without a signing
        /// key, and a review build, have no Updates group.
        private func updates(_ updater: SoftwareUpdater) -> some View {
            MRSection(GeneralSettingsCopy.updates) {
                Toggle(
                    GeneralSettingsCopy.checkAutomatically,
                    isOn: Binding(
                        get: { updater.automaticallyChecksForUpdates },
                        set: { updater.setAutomaticallyChecksForUpdates($0) }))
                HStack {
                    if let checked = updater.lastUpdateCheckDate {
                        Text(SoftwareUpdatePresentation.lastCheck(checked))
                            .foregroundStyle(.secondary)
                    }
                    Spacer(minLength: MRSpace.labelToControl)
                    Button(GeneralSettingsCopy.checkNow) { updater.checkForUpdates() }
                        .disabled(!updater.canCheckForUpdates)
                }
            }
        }
    #endif
}

/// The words of General.
enum GeneralSettingsCopy {
    static let newChats = "New chats"
    static let defaultModel = "Default model"
    static let none = "None"
    static let showInstruments = TelemetryDensity.toggleTitle
    static let updates = SoftwareUpdatePresentation.panelTitle
    static let checkAutomatically = SoftwareUpdatePresentation.automaticTitle
    static let checkNow = SoftwareUpdatePresentation.checkNowTitle
    static let chatsFolder = "Chats folder"
    static let showInFinder = "Show in Finder"
    static let advanced = "Advanced"
    static let filesAtOnce = "Files at once"
    static let checkEachFile = "Check each file as it arrives"
}

#if os(macOS)
    /// Local OpenAI-compatible HTTP server controls in Settings -> General.
    private struct LocalServerSettingsSection: View {
        @Environment(AppModel.self) private var model
        @State private var portText = ""
        @State private var accessKeyText = ""
        @State private var optionsExpanded = false
        @FocusState private var portFocused: Bool
        @FocusState private var accessKeyFocused: Bool

        private var server: LocalAPIServerController { model.localAPIServer }

        var body: some View {
            MRSection(LocalServerCopy.sectionTitle) {
                Toggle(LocalServerCopy.runToggle, isOn: enabledBinding)
                    .accessibilityIdentifier("local-server-toggle")

                LabeledContent(LocalServerCopy.status) {
                    statusLabel
                        .accessibilityIdentifier("local-server-status")
                }

                LabeledContent(LocalServerCopy.port) {
                    TextField(LocalServerCopy.port, text: $portText)
                        .labelsHidden()
                        .textFieldStyle(.roundedBorder)
                        .multilineTextAlignment(.trailing)
                        .monospacedDigit()
                        .frame(width: 76)
                        .focused($portFocused)
                        .onSubmit { commitPort() }
                        .accessibilityIdentifier("local-server-port")
                }

                LabeledContent(LocalServerCopy.address) {
                    HStack(spacing: MRSpace.s2) {
                        Text(server.endpointAddress)
                            .foregroundStyle(.secondary)
                            .monospacedDigit()
                            .textSelection(.enabled)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .accessibilityIdentifier("local-server-address")
                        Button(LocalServerCopy.copy) {
                            copyToPasteboard(server.endpointAddress)
                        }
                        .accessibilityIdentifier("local-server-copy-address")
                    }
                }

                DisclosureGroup(LocalServerCopy.serverOptions, isExpanded: $optionsExpanded) {
                    Toggle(LocalServerCopy.allowLocalNetwork, isOn: allowLocalNetworkBinding)
                        .accessibilityIdentifier("local-server-allow-lan")

                    Toggle(LocalServerCopy.requireAccessKey, isOn: requireAccessKeyBinding)
                        .accessibilityIdentifier("local-server-require-key")

                    if server.requireAccessKey {
                        LabeledContent(LocalServerCopy.accessKey) {
                            HStack(spacing: MRSpace.s2) {
                                SecureField(LocalServerCopy.accessKey, text: $accessKeyText)
                                    .labelsHidden()
                                    .textFieldStyle(.roundedBorder)
                                    .frame(maxWidth: 160)
                                    .focused($accessKeyFocused)
                                    .onSubmit { commitAccessKey() }
                                    .accessibilityIdentifier("local-server-access-key")
                                Button(LocalServerCopy.generate) {
                                    server.regenerateAccessKey()
                                }
                                .accessibilityIdentifier("local-server-generate-key")
                                Button(LocalServerCopy.copy) {
                                    commitAccessKey()
                                    copyToPasteboard(server.accessKey)
                                }
                                .disabled(
                                    accessKeyText.trimmingCharacters(in: .whitespacesAndNewlines)
                                        .isEmpty && server.accessKey.isEmpty)
                                .accessibilityIdentifier("local-server-copy-key")
                            }
                        }
                    }
                }
                .accessibilityIdentifier("local-server-options")
            }
            .onAppear {
                portText = String(server.port)
                accessKeyText = server.accessKey
            }
            .onChange(of: server.port) { _, updated in
                let formatted = String(updated)
                if portText != formatted {
                    portText = formatted
                }
            }
            .onChange(of: server.accessKey) { _, updated in
                if accessKeyText != updated {
                    accessKeyText = updated
                }
            }
            .onChange(of: portFocused) { _, focused in
                if !focused { commitPort() }
            }
            .onChange(of: accessKeyFocused) { _, focused in
                if !focused { commitAccessKey() }
            }
        }

        @ViewBuilder private var statusLabel: some View {
            switch server.state {
            case .running:
                Label(LocalServerCopy.running, systemImage: "checkmark.circle.fill")
                    .foregroundStyle(.green)
            case .starting:
                Text(LocalServerCopy.starting)
                    .foregroundStyle(.secondary)
            case .stopped:
                Text(LocalServerCopy.stopped)
                    .foregroundStyle(.secondary)
            case .portInUse:
                Label(LocalServerCopy.portInUse, systemImage: "exclamationmark.circle.fill")
                    .foregroundStyle(.red)
            case .unavailable(let diagnostic):
                Label(LocalServerCopy.unavailable, systemImage: "exclamationmark.circle.fill")
                    .foregroundStyle(.red)
                    .contextMenu {
                        Button(LocalServerCopy.copyDetails) {
                            copyToPasteboard(diagnostic)
                        }
                    }
            }
        }

        private var enabledBinding: Binding<Bool> {
            Binding(
                get: { server.isEnabled },
                set: { server.setEnabled($0) })
        }

        private var allowLocalNetworkBinding: Binding<Bool> {
            Binding(
                get: { server.allowLocalNetwork },
                set: { server.setAllowLocalNetwork($0) })
        }

        private var requireAccessKeyBinding: Binding<Bool> {
            Binding(
                get: { server.requireAccessKey },
                set: { server.setRequireAccessKey($0) })
        }

        private func commitAccessKey() {
            let trimmed = accessKeyText.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed != server.accessKey {
                server.setAccessKey(trimmed)
            }
            accessKeyText = server.accessKey
        }

        private func commitPort() {
            let trimmed = portText.trimmingCharacters(in: .whitespacesAndNewlines)
            if let value = Int(trimmed), LocalAPIServerDefaults.userPortRange.contains(value) {
                server.setPort(UInt16(value))
                portText = String(value)
            } else {
                portText = String(server.port)
            }
        }

        private func copyToPasteboard(_ text: String) {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(text, forType: .string)
        }
    }
#endif

// MARK: - General, Advanced (decision D6)

/// The two download options that left the Download sheet: how many files
/// download at once, and whether each file is checked as soon as it arrives.
/// Chunk size keeps its fixed default.
struct DownloadOptionsSettingsView: View {
    @Environment(AppModel.self) private var model
    @State private var options = DownloadOptions()

    var body: some View {
        Form {
            MRSection {
                LabeledContent(GeneralSettingsCopy.filesAtOnce) {
                    HStack(spacing: MRSpace.lineGap) {
                        Text("\(options.maximumConcurrentFiles)")
                            .monospacedDigit()
                            .accessibilityHidden(true)
                        Stepper(
                            GeneralSettingsCopy.filesAtOnce,
                            value: $options.maximumConcurrentFiles,
                            in: DownloadOptions.concurrentFileRange
                        )
                        .labelsHidden()
                        .accessibilityValue("\(options.maximumConcurrentFiles)")
                    }
                }
                Toggle(GeneralSettingsCopy.checkEachFile, isOn: $options.verifyAfterEachFile)
            }
        }
        .mrGroupedForm()
        .navigationTitle(GeneralSettingsCopy.advanced)
        .onAppear { options = DownloadOptionDefaults.options(in: .standard) }
        .onChange(of: options) { _, new in
            // A review build keeps the change on screen and saves nothing.
            guard model.persistsDefaults else { return }
            DownloadOptionDefaults.store(new, in: .standard)
        }
    }
}

/// Where General, Advanced keeps its two download options, and the options a
/// new download starts from. The Download sheet reads `options(in:)`.
enum DownloadOptionDefaults {
    static let filesAtOnceKey = "minirun.download.filesAtOnce"
    static let checkEachFileKey = "minirun.download.checkEachFileAsItArrives"

    /// `DownloadOptions()` with the two stored values applied. A stored value
    /// outside the allowed range is ignored.
    static func options(in defaults: UserDefaults) -> DownloadOptions {
        var options = DownloadOptions()
        if let files = defaults.object(forKey: filesAtOnceKey) as? Int,
            DownloadOptions.concurrentFileRange.contains(files)
        {
            options.maximumConcurrentFiles = files
        }
        if let check = defaults.object(forKey: checkEachFileKey) as? Bool {
            options.verifyAfterEachFile = check
        }
        return options
    }

    static func store(_ options: DownloadOptions, in defaults: UserDefaults) {
        defaults.set(options.maximumConcurrentFiles, forKey: filesAtOnceKey)
        defaults.set(options.verifyAfterEachFile, forKey: checkEachFileKey)
    }
}

// MARK: - Development

/// The development switches (``DevelopmentSwitches``), each a label, one short
/// line and a switch, read again when the next reply starts.
struct DevelopmentSettingsView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        Form {
            MRSection {
                ForEach(DevelopmentSwitches.all) { item in
                    Toggle(isOn: binding(item)) {
                        Text(item.title)
                        Text(item.caption)
                    }
                    .accessibilityIdentifier(Self.identifier(item))
                }
                #if os(macOS)
                    // Qwen4's held width, on the Mac's page only.
                    Picker(selection: Self.heldWidthBinding(model)) {
                        ForEach(DevelopmentHeldWidth.tags, id: \.self) { tag in
                            Text(DevelopmentHeldWidth.label(tag)).tag(tag)
                        }
                    } label: {
                        Text(DevelopmentHeldWidth.title)
                        Text(DevelopmentHeldWidth.caption)
                    }
                    .pickerStyle(.menu)
                    .accessibilityIdentifier(DevelopmentHeldWidth.identifier)
                #endif
            }
        }
        .mrGroupedForm()
        .navigationTitle(AppModel.SettingsSection.development.rawValue)
    }

    private func binding(_ item: DevelopmentSwitch) -> Binding<Bool> {
        Binding(
            get: { model.isDevelopmentSwitchOn(item) },
            set: { model.setDevelopmentSwitch(item, isOn: $0) })
    }

    /// The switch's accessibility identifier: `development.` and its key's
    /// last component (`development.holdQwen4Experts`).
    static func identifier(_ item: DevelopmentSwitch) -> String {
        "development." + (item.id.split(separator: ".").last.map(String.init) ?? item.id)
    }

    #if os(macOS)
        /// The held width's picker: `0` is the rule's width.
        static func heldWidthBinding(_ model: AppModel) -> Binding<Int> {
            Binding(
                get: { model.qwen4HeldExpertsByHand ?? 0 },
                set: { model.setQwen4HeldExpertsByHand($0 > 0 ? $0 : nil) })
        }
    #endif
}

// MARK: - Memory for new chats

/// The memory dial for new chats of one model, as a page. The model page
/// opens it (Details, Memory for new chats).
struct DefaultBudgetPage: View {
    let plan: BudgetPlan
    let entry: CatalogEntry

    @Environment(AppModel.self) private var model

    var body: some View {
        ScrollView {
            MemoryDialView(
                plan: plan,
                entry: entry,
                role: .defaultForNewChats,
                // Asked of the plan and not of the model id: a bounded streaming
                // run has no read ahead to set.
                readAheadDepth: plan.strategy != .residency
                    ? nil
                    : Binding(
                        get: { model.defaults.deterministicReadAheadLayers },
                        set: { model.defaults.deterministicReadAheadLayers = $0 }),
                onChange: { model.setDefaultBudget($0, for: entry.id) }
            )
            .padding(MRSpace.screenMargin)
            .frame(maxWidth: MRLayout.chatColumnMaxWidth, alignment: .leading)
        }
        .frame(maxWidth: .infinity)
        .navigationTitle("Memory for New Chats")
    }
}

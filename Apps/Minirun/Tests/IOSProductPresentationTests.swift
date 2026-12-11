import Foundation
import MinirunKit
import MinirunRunners
import SwiftUI
import XCTest

#if canImport(UIKit)
    import UIKit
#endif

@testable import MinirunApp

/// Static product-presentation contracts for code that cannot be exercised by
/// the macOS-hosted app test target. These assertions keep compact iOS layout
/// decisions visible when the Xcode project is regenerated from project.yml.
final class IOSProductPresentationTests: XCTestCase {
    func testDestinationUsesACompactSheetAndDoesNotOfferIgnoredPolicies() throws {
        let source = try screen("DestinationPicker.swift")

        XCTAssertTrue(source.contains("#else\n            .frame(width: 480)"))
        XCTAssertTrue(source.contains(".presentationSizing(.form)"))
        XCTAssertFalse(source.contains("PreconditionCard("))
        XCTAssertFalse(source.contains("powerAcknowledged"))
        XCTAssertFalse(source.contains("allow metered networks"))
        XCTAssertFalse(source.contains("require external power"))
        XCTAssertFalse(source.contains("ASM2464"))
        // Decision D6: no transfer options and no powered-hub note on the sheet.
        XCTAssertFalse(source.contains("Some external drives may need their own power"))
        XCTAssertFalse(source.contains("Advanced transfer options"))
        XCTAssertFalse(source.contains("Nothing downloads until"))
    }

    /// Models is one system list with a search field, pull to refresh and a
    /// More menu; there is no separate sheet to open and close.
    func testModelsUsesNativeSearchRefreshAndAMoreMenu() throws {
        let source = try screen("ModelCatalogView.swift")

        XCTAssertTrue(source.contains(".searchable(text: $query, prompt: \"Search\")"))
        // On the iPhone, a magnifier in the top bar opens the field (owner,
        // 2026-12-09); Chats does the same.
        XCTAssertTrue(source.contains("TopBarSearch(text: $query, isOpen: $isSearchOpen)"))
        XCTAssertTrue(source.contains("TopBarSearchButton(isOpen: $isSearchOpen, identifier: \"models-search\")"))
        let chats = try screen("ConversationListView.swift")
        XCTAssertTrue(chats.contains(".modifier(TopBarSearch(text: $query, isOpen: $isSearchOpen))"))
        XCTAssertTrue(chats.contains(".safeAreaBar(edge: .top, spacing: 0)"))
        XCTAssertTrue(chats.contains(".toolbar(isOpen ? .hidden : .automatic, for: .navigationBar)"))
        XCTAssertEqual(
            chats.components(separatedBy: ".searchable(text: $query)").count - 1, 1,
            "only the iPad's sidebar keeps the system's field")
        XCTAssertTrue(source.contains(".refreshable"))
        XCTAssertTrue(source.contains("ToolbarItem(placement: .primaryAction)"))
        XCTAssertTrue(source.contains("Label(\"More\", systemImage: \"ellipsis\")"))
        XCTAssertFalse(source.contains(".sheet("))
        XCTAssertFalse(source.contains("ToolbarItem(placement: .cancellationAction)"))
    }

    /// A phone does not get a desktop table.
    ///
    /// Run receipts still fork on the platform: a six-column table is a
    /// desktop object. The file list no longer does — one `MRListRow` asks the
    /// container how wide it is and stacks below 460 points, which is the same
    /// answer on a phone and on a Mac window dragged narrow, and is the
    /// arrangement `#if os(iOS)` could never produce.
    func testModelAndDownloadEvidenceStayCompactOnIOS() throws {
        let modelDetail = try screen("ModelDetailView.swift")
        let files = try screen("DownloadDetailView.swift")

        // Recent runs left the model page for Instruments.
        XCTAssertFalse(modelDetail.contains("compactHistoryCard"))
        XCTAssertFalse(modelDetail.contains("desktopHistoryTable"))
        // Show Files is one system list with a search field on every platform.
        XCTAssertTrue(files.contains("List {"))
        XCTAssertTrue(files.contains(".searchable(text: $query"))
        XCTAssertFalse(files.contains("#if os(macOS)\n        private func"))
        XCTAssertFalse(files.contains("mrCard("))
    }

    /// Removing a folder asks once, in a system dialog whose button repeats
    /// the verb, and says what happens to the files.
    func testRemovingAFolderAsksOnceAndSaysTheFilesStay() throws {
        let source = try screen("StorageSettingsView.swift")

        XCTAssertEqual(StorageCopy.removeTitle("K3NVME"), "Remove K3NVME?")
        XCTAssertEqual(StorageCopy.remove, "Remove")
        XCTAssertEqual(
            StorageCopy.removeMessage,
            "Minirun stops using this folder. Its files stay where they are.")
        XCTAssertTrue(source.contains(".confirmationDialog("))
        XCTAssertTrue(source.contains("pendingRemoval"))
        XCTAssertTrue(source.contains(".swipeActions("))
        XCTAssertTrue(source.contains(".contextMenu {"))
    }

    /// The app follows the system appearance: General has no Theme setting
    /// (decision D7), and the version comes from the build settings.
    func testAppearanceAndVersionFollowThePlatformAndBuildSettings() throws {
        let settings = try screen("SettingsView.swift")
        let iosPlist = try projectFile("Info-iOS.plist")
        let macOSPlist = try projectFile("Info-macOS.plist")
        let project = try projectFile("project.yml")

        XCTAssertFalse(settings.contains("Theme"))
        XCTAssertFalse(settings.contains("AppAppearance"))
        for plist in [iosPlist, macOSPlist] {
            XCTAssertTrue(plist.contains("$(MARKETING_VERSION)"))
            XCTAssertTrue(plist.contains("$(CURRENT_PROJECT_VERSION)"))
        }
        // The numbers themselves move every release; the shape does not: a
        // marketing version like 0.2 or 0.7.1 and a ten-digit YYYYMMDDNN
        // build, stamped identically on both platform targets.
        let marketing = try XCTUnwrap(
            project.firstMatch(of: #"MARKETING_VERSION: "(\d+\.\d+(?:\.\d+)?)""#))
        let build = try XCTUnwrap(
            project.firstMatch(of: #"CURRENT_PROJECT_VERSION: "(\d{10})""#))
        XCTAssertEqual(
            project.components(separatedBy: "MARKETING_VERSION: \"\(marketing)\"").count, 3)
        XCTAssertEqual(
            project.components(separatedBy: "CURRENT_PROJECT_VERSION: \"\(build)\"").count, 3)
        XCTAssertFalse(project.contains("CURRENT_PROJECT_VERSION: \"1\""))
    }

    func testEmptyChatsUsesOneClearPrimaryActionForEachReadinessState() {
        let name: (ModelID) -> String = { _ in "Kimi K3" }

        let storage = EmptyChatsPresentation(readiness: .needsStorage, modelName: name)
        XCTAssertEqual(storage.title, "Download a model to start.")
        XCTAssertNil(storage.detail)
        XCTAssertEqual(storage.primary, EmptyChatsButton(title: "Browse Models", action: .models))

        let none = EmptyChatsPresentation(readiness: .needsModel, modelName: name)
        XCTAssertEqual(none, storage, "no model on this device is one state, whatever the folders")

        let verification = EmptyChatsPresentation(
            readiness: .needsVerification(model: .kimiK3), modelName: name)
        XCTAssertEqual(verification.title, "Kimi K3 needs a file check.")
        XCTAssertEqual(verification.figure, .mark(.kimiK3))
        XCTAssertEqual(verification.primary?.action, .checkFiles(.kimiK3))
        XCTAssertFalse(verification.showsProgress)

        let ready = EmptyChatsPresentation(readiness: .ready(model: .kimiK3), modelName: name)
        XCTAssertEqual(ready.title, "Chat with Kimi K3")
        XCTAssertEqual(ready.figure, .mark(.kimiK3))
        XCTAssertNil(ready.detail)
        XCTAssertEqual(ready.primary, EmptyChatsButton(title: "New Chat", action: .newChat))

        let loading = EmptyChatsPresentation(readiness: .loadingCatalog, modelName: name)
        XCTAssertTrue(loading.showsProgress)
        XCTAssertNil(loading.title, "loading is a progress indicator and no text")
        XCTAssertNil(loading.detail)
        XCTAssertNil(loading.primary)

        let offline = EmptyChatsPresentation(readiness: .catalogUnavailable, modelName: name)
        XCTAssertEqual(offline.title, "Can't load models")
        XCTAssertEqual(offline.detail, "Check your connection.")
        XCTAssertEqual(offline.primary, EmptyChatsButton(title: "Try Again", action: .retryCatalog))

        let scanning = EmptyChatsPresentation(readiness: .scanningStorage, modelName: name)
        XCTAssertTrue(scanning.showsProgress)
        XCTAssertEqual(scanning.detail, "Looking for models\u{2026}")
        XCTAssertNil(scanning.primary)
    }

    /// About: icon, name, version, three links and Acknowledgements, as a
    /// system form. The links are system `Link`s, which carry the link trait.
    /// The Lobe Icons attribution is a licence requirement and stays, on the
    /// Acknowledgements page.
    func testAboutShowsVersionLinksAndAcknowledgements() throws {
        let source = try screen("AboutView.swift")

        XCTAssertEqual(AboutPresentation.title, "About")
        XCTAssertEqual(AboutPresentation.websiteTitle, "Website")
        XCTAssertEqual(AboutPresentation.privacyTitle, "Privacy Policy")
        XCTAssertEqual(AboutPresentation.termsTitle, "Terms of Service")
        XCTAssertEqual(AboutPresentation.acknowledgementsTitle, "Acknowledgements")
        XCTAssertEqual(AboutPresentation.version(short: "0.7.1", build: "2026120603"),
            "Version 0.7.1 (2026120603)")
        XCTAssertTrue(source.contains("Link(destination: url)"))
        XCTAssertTrue(source.contains("NavigationLink(AboutPresentation.acknowledgementsTitle)"))
        for removed in [
            "Conversations stay in Minirun", "Run large models on this device",
            "Opens in your browser", "This build",
        ] {
            XCTAssertFalse(source.contains(removed), removed)
        }
        XCTAssertTrue(AboutPresentation.iconsNotice.contains("Lobe Icons"))
        XCTAssertTrue(AboutPresentation.iconsNotice.contains("MIT"))
        XCTAssertTrue(AboutPresentation.iconsNotice.contains("trademarks of their owners"))
        XCTAssertEqual(AboutPresentation.iconsSourceURL.host, "github.com")
    }

    /// ADR 0011 admits two output tokens on iPhone. On the Mac the runner's
    /// stated ceiling is the model's own position limit and the ceiling a
    /// chat meets is what its budget holds. The review fixture used to compile
    /// in `64`, so a phone build advertised a ceiling the product policy
    /// refuses; the fixture has to report the platform's.
    func testResponseCeilingComesFromTheRunnerCapabilityAndFollowsThePlatformTier() throws {
        let entry = try XCTUnwrap(
            CatalogFixtures.productPreview.first { $0.id == .kimiK3 })
        let runner = MockDecodeRunner(entry: entry)

        XCTAssertEqual(
            runner.capabilities.maximumNewTokens,
            K3ProductMemoryBudget.currentPolicy.maximumNewTokens)
        XCTAssertEqual(
            runner.capabilities.minimumBudgetBytes,
            K3ProductMemoryBudget.minimumBudgetBytes)

        // The model's position limit on every device: the reply is what the
        // budget holds. The iOS terms follow a process limit, not the OS.
        XCTAssertEqual(runner.capabilities.maximumNewTokens, 1_048_576)
        if StatedDeviceCeiling.runningProcessLimitBytes != nil {
            XCTAssertTrue(K3ProductMemoryBudget.currentPolicy.isExperimental)
            XCTAssertEqual(runner.capabilities.defaultNewTokens, 2)
        } else {
            XCTAssertEqual(runner.capabilities.defaultNewTokens, 64)
            XCTAssertFalse(K3ProductMemoryBudget.currentPolicy.isExperimental)
        }

        // The screen reads the ceiling from the model rather than restating a
        // number: the budget's ceiling, bounded by the capability above.
        let source = try screen("ConversationSettingsView.swift")
        XCTAssertTrue(source.contains("model.responseTokenCeiling(for: conversation)"))
        XCTAssertTrue(source.contains("\"Enter 1 to \\(MRFormat.grouped(ceiling)).\""))
        // No tier sentence under it: the range shows only on a wrong entry.
        XCTAssertFalse(source.contains("output tokens\""))
        XCTAssertFalse(source.contains("experimentalTierNote"))
        let page = try screen("ModelDetailView.swift")
        XCTAssertFalse(page.contains("Bounded experimental tier"))
    }

    #if os(iOS)
        /// The composer's two states are one slot, and on iPhone that slot is a
        /// compact circular control rather than a labelled desktop button. This
        /// renders all three states offscreen so a visual review has something
        /// to look at without driving a live conversation, and it fails if a
        /// state stops drawing or the send and stop states become identical.
        @MainActor
        func testPhoneComposerRendersItsSendStopAndStoppingStates() throws {
            let directory = URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("minirun-composer-states", isDirectory: true)
            try? FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)

            var images: [String: UIImage] = [:]
            for state in ComposerRenderState.allCases {
                let renderer = ImageRenderer(
                    content: state.view.frame(width: 390).background(MRColor.background))
                renderer.scale = 3
                let image = try XCTUnwrap(renderer.uiImage, state.rawValue)
                images[state.rawValue] = image
                if let data = image.pngData() {
                    try? data.write(
                        to: directory.appendingPathComponent("\(state.rawValue).png"))
                }
            }

            XCTAssertEqual(images.count, ComposerRenderState.allCases.count)
            // The field row and the status line, on one surface.
            for (name, image) in images {
                XCTAssertGreaterThanOrEqual(image.size.height, 44, name)
                XCTAssertLessThanOrEqual(image.size.height, 110, name)
            }
            XCTAssertNotEqual(
                images["send-enabled"]?.pngData(),
                images["stop-running"]?.pngData(),
                "the running state must not draw the same control as the idle one")
        }

        private enum ComposerRenderState: String, CaseIterable {
            static func status(live: ChatStatusLine.Live?) -> ChatStatusLine {
                ChatStatusLine.resolve(
                    modelName: "Qwen4 35B-A3B", limitBytes: 3_500_000_000, live: live,
                    lastReply: nil, contextFraction: live == nil ? nil : 0.12)
            }

            case sendDisabled = "send-disabled"
            case sendEnabled = "send-enabled"
            case stopRunning = "stop-running"
            case stopStopping = "stop-stopping"

            @MainActor @ViewBuilder var view: some View {
                switch self {
                case .sendDisabled:
                    ConversationComposerBar(
                        text: .constant(""), isRunning: false, isStopping: false,
                        canSend: false, status: Self.status(live: nil), onSend: {}, onStop: {})
                case .sendEnabled:
                    ConversationComposerBar(
                        text: .constant("Where is the capital of China?"),
                        isRunning: false, isStopping: false,
                        canSend: true, status: Self.status(live: nil), onSend: {}, onStop: {})
                case .stopRunning:
                    ConversationComposerBar(
                        text: .constant(""), isRunning: true, isStopping: false,
                        canSend: false, progress: ComposerProgress(stage: .reading(0.4)),
                        status: Self.status(
                            live: .init(
                                phase: .writing, tokensPerSecond: 1.8,
                                usedBytes: 2_700_000_000, limitBytes: 3_500_000_000)),
                        onSend: {}, onStop: {})
                case .stopStopping:
                    ConversationComposerBar(
                        text: .constant(""), isRunning: true, isStopping: true,
                        canSend: false, status: Self.status(live: nil), onSend: {}, onStop: {})
                }
            }
        }
    #endif

    /// One navigation-bar rule, checked across every screen at once.
    ///
    /// iOS 26 sizes each bar item's glass capsule from the item's content, so a
    /// product page control inside one — its filled shape, its border, its
    /// 44-point minimum — measures a second control inside the system's and
    /// pushes the capsule past the bar's trailing inset. Storage's Rescan was
    /// half off the right edge of an iPhone 16 Pro because of it. The rule and
    /// its reasoning live on `MRControlPlacement`; this test is what keeps the
    /// next screen from re-deciding it.
    func testNavigationBarItemsCarryNoProductControlShape() throws {
        let forbidden = [
            ".mrOutlineAction()", ".mrFilledAction()", "frame(minWidth:", "frame(width:",
            "minHeight: 44", "minimumIOSTouchTarget",
        ]
        var inspected = 0
        for (name, source) in try screenSources() {
            for block in Self.blocks(after: ".toolbar {", in: source) {
                // An item that hides the bar's shared glass has no system
                // capsule to measure against, so it owns its own width: the
                // Mac inspector's Share and segments, laid out across the
                // inspector's title bar.
                if block.contains(".sharedBackgroundVisibility(.hidden)") { continue }
                inspected += 1
                for token in forbidden {
                    XCTAssertFalse(
                        block.contains(token),
                        "\(name): a navigation-bar item must not bring \(token) — the bar "
                            + "owns the capsule, the padding and the target. See "
                            + "MRControlPlacement.")
                }
            }
        }
        XCTAssertGreaterThan(inspected, 4, "the scan must actually find the toolbars")

        // The chat's bar items are reached through properties, so the block
        // scan cannot see them. They are the second instance of the same rule.
        let conversation = try screen("ConversationView.swift")
        for property in [
            "private var titleButton: some View {", "private var instrumentsButton: some View {",
            "private var inspectorToggle: some View {",
        ] {
            let item = try XCTUnwrap(Self.blocks(after: property, in: conversation).first, property)
            XCTAssertFalse(
                item.contains(".frame("),
                "\(property) is a bar item: the capsule is its target, not a hand-set frame")
        }

    }

    /// The Chats stack acknowledges a programmatic route the same way the
    /// Settings stack already did.
    func testChatsStackAcknowledgesAProgrammaticRoute() throws {
        let source = try screen("RootView.swift")
        XCTAssertTrue(source.contains("model.conversationNavigationActivationID"))
        XCTAssertTrue(source.contains("model.activatePendingConversationNavigation()"))
        XCTAssertEqual(
            source.components(separatedBy: "activatePendingConversationNavigation()").count - 1,
            3,
            "the compact stack, the iPhone's regular-width split and the iPad's root acknowledge the route")
    }

    /// A wide Chats window has one empty state: the detail column's. The
    /// sidebar beside it says only that there are no chats, and both columns'
    /// empty states are one view with one wording.
    func testAWideChatsWindowHasOneEmptyState() throws {
        let root = try screen("RootView.swift")
        let list = try screen("ConversationListView.swift")
        XCTAssertTrue(
            root.contains("ConversationListView(openSettings: model.openSettings, isSidebar: true)"))
        XCTAssertTrue(list.contains("if !isSidebar {"))
        XCTAssertTrue(list.contains("ChatsEmptyState(openSettings: openSettings)"))
        let home = try XCTUnwrap(
            Self.blocks(after: "private struct IOSChatHome: View {", in: root).first)
        XCTAssertTrue(home.contains("ChatsEmptyState(openSettings: model.openSettings)"))
        XCTAssertFalse(home.contains("ContentUnavailableView"), "one empty state, not a second wording")
        XCTAssertTrue(list.contains("struct ChatsEmptyState: View"))
    }

    /// No tab bar: the iPhone's root is the Chats list, Settings is pinned at
    /// its foot and opens as a sheet, and Models is a page of Settings. No
    /// custom fill behind the bars.
    func testTheShellIsTheChatsListWithSettingsAtItsFoot() throws {
        let root = try screen("RootView.swift")
        let phone = try XCTUnwrap(
            Self.blocks(after: "struct PhoneRootView: View {", in: root).first)
        XCTAssertFalse(phone.contains("TabView"), "the iPhone's root has a TabView")
        XCTAssertFalse(phone.contains("Tab("), "the iPhone's root has tabs")
        XCTAssertTrue(phone.contains(".sheet(isPresented: settingsPresented)"))
        XCTAssertFalse(root.contains("CompactModelsRoot"), "Models is a tab's root")
        XCTAssertFalse(root.contains("RegularModelsRoot"), "Models is a tab's root")
        for name in ["CompactChatsRoot", "RegularChatsRoot"] {
            let block = try XCTUnwrap(
                Self.blocks(after: "private struct \(name): View {", in: root).first, name)
            XCTAssertTrue(block.contains("model.openSettingsRoot()"), name)
        }
        // On the phone's own list (owner, 2026-12-09) Settings is a glass
        // capsule at the lower leading corner, the material of the top bar's
        // buttons: no row, no hairline, no fill painted behind it. The list
        // scrolls under it. The phone's split view keeps the sidebar's row.
        let compact = try XCTUnwrap(
            Self.blocks(after: "private struct CompactChatsRoot: View {", in: root).first)
        XCTAssertTrue(compact.contains(".mrSettingsCapsule {"), "the iPhone's list has no capsule")
        XCTAssertFalse(compact.contains(".mrSettingsFooter"), "the iPhone's list has the row")
        XCTAssertFalse(compact.contains("Color(uiColor:"), "a fill behind the capsule")
        let regular = try XCTUnwrap(
            Self.blocks(after: "private struct RegularChatsRoot: View {", in: root).first)
        XCTAssertTrue(regular.contains(".mrSettingsFooter {"), "the phone's sidebar has no row")
        for surface in [".mrTabSurface()", ".mrWorkspaceSurface()", ".mrSidebarSurface()", "MRColor."] {
            XCTAssertFalse(root.contains(surface), "the shell paints \(surface)")
        }
        let capsule = try XCTUnwrap(
            Self.blocks(after: "struct SettingsCapsule: ViewModifier {", in: root).first)
        XCTAssertTrue(capsule.contains(".safeAreaBar(edge: .bottom, alignment: .leading"))
        XCTAssertTrue(capsule.contains(".glassEffect(.regular.interactive(), in: .capsule)"))
        XCTAssertTrue(capsule.contains("Label(\"Settings\", systemImage: \"gearshape\")"))
        XCTAssertTrue(capsule.contains("\"settings-button\""))
        XCTAssertTrue(capsule.contains("minHeight: 44"), "the capsule is not a 44-point target")
        XCTAssertTrue(capsule.contains(".scrollEdgeEffectHidden(true, for: .bottom)"), "a band")
        XCTAssertTrue(capsule.contains("TopBarSearchOpenKey"), "the capsule stays up for the search")
        XCTAssertTrue(
            capsule.contains("keyboardWillShowNotification"), "the capsule rides up on a keyboard")
        XCTAssertFalse(capsule.contains("Divider()"), "a hairline over the capsule")
        XCTAssertFalse(capsule.contains(".background"), "a band behind the capsule")
        // The sidebars' Settings: one full-width row under a hairline, not a
        // floating control.
        let footer = try XCTUnwrap(
            Self.blocks(after: "struct SettingsFooter: ViewModifier {", in: root).first)
        XCTAssertTrue(footer.contains(".safeAreaBar(edge: .bottom"))
        XCTAssertTrue(footer.contains("var title: LocalizedStringKey = \"Settings\""))
        XCTAssertTrue(footer.contains("var systemImage = \"gearshape\""))
        XCTAssertTrue(footer.contains("\"settings-button\""))
        XCTAssertTrue(footer.contains("Divider()"))
        XCTAssertTrue(footer.contains(".buttonStyle(.plain)"))
        XCTAssertFalse(footer.contains(".glass"), "the sidebar's row is a floating glass button")
        XCTAssertTrue(SettingsSections.shown.contains(.models), "Settings has no Models page")

        let list = try screen("ConversationListView.swift")
        let sidebar = try XCTUnwrap(
            Self.blocks(after: "private var sidebarList: some View {", in: list).first)
        XCTAssertTrue(sidebar.contains("List(selection: sidebarSelection)"))
        XCTAssertTrue(sidebar.contains(".listStyle(.sidebar)"))
        // The system's selection, a grey platter under primary text, as on
        // the Mac: no hand-built row background and no accent fill.
        XCTAssertFalse(sidebar.contains(".listRowBackground("))
        XCTAssertFalse(sidebar.contains("mrSidebarRowBackground"))
        XCTAssertFalse(sidebar.contains("accentFill"))
        XCTAssertTrue(sidebar.contains("followsSelection: true"))

        for name in ["RegularChatsRoot", "IPadRootView"] {
            let chats = try XCTUnwrap(
                Self.blocks(after: "struct \(name): View {", in: root).first, name)
            XCTAssertTrue(chats.contains(".inspector(isPresented: inspectorPresented)"), name)
        }
    }

    /// The iPad's root is one split view with no tab bar: the sidebar is the
    /// chat list with Settings at its foot, with no Chats and Models switch,
    /// and Settings is a page-sized sheet.
    func testTheIPadRootIsOneSplitViewWithNoTabView() throws {
        let root = try screen("RootView.swift")
        let pad = try XCTUnwrap(
            Self.blocks(after: "struct IPadRootView: View {", in: root).first,
            "no iPad root")
        XCTAssertTrue(pad.contains("NavigationSplitView("))
        XCTAssertFalse(pad.contains("TabView"), "the iPad's root has a TabView")
        XCTAssertFalse(pad.contains("Tab("), "the iPad's root has tabs")
        XCTAssertFalse(pad.contains("Picker("), "the sidebar has a switch")
        XCTAssertFalse(pad.contains("ModelCatalogView("), "Models is in the sidebar")
        XCTAssertFalse(root.contains("SidebarPlaceSwitch"))
        XCTAssertTrue(pad.contains(".mrSettingsFooter { model.openSettingsRoot() }"))
        XCTAssertTrue(pad.contains(".sheet(isPresented: settingsPresented)"))
        XCTAssertTrue(pad.contains(".presentationSizing(.page)"))
        let body = try XCTUnwrap(Self.blocks(after: "struct RootView: View {", in: root).first)
        XCTAssertTrue(body.contains("userInterfaceIdiom == .pad"))
        XCTAssertTrue(body.contains("IPadRootView()"))
        XCTAssertTrue(body.contains("PhoneRootView()"))
    }

    /// Every `Sources/Screens` file, by name.
    private func screenSources() throws -> [(String, String)] {
        let directory = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Screens", isDirectory: true)
        let names = try FileManager.default
            .contentsOfDirectory(atPath: directory.path)
            .filter { $0.hasSuffix(".swift") }
            .sorted()
        return try names.map { ($0, try screen($0)) }
    }

    /// Every brace-balanced block introduced by `marker`.
    private static func blocks(after marker: String, in source: String) -> [String] {
        var blocks: [String] = []
        var search = source.startIndex..<source.endIndex
        while let found = source.range(of: marker, range: search) {
            var depth = 1
            var index = found.upperBound
            while index < source.endIndex, depth > 0 {
                if source[index] == "{" { depth += 1 }
                if source[index] == "}" { depth -= 1 }
                index = source.index(after: index)
            }
            blocks.append(String(source[found.upperBound..<index]))
            search = index..<source.endIndex
        }
        return blocks
    }

    private func screen(_ name: String) throws -> String {
        try projectFile("Sources/Screens/\(name)")
    }

    private func projectFile(_ relativePath: String) throws -> String {
        let projectRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        return try String(
            contentsOf: projectRoot.appendingPathComponent(relativePath),
            encoding: .utf8)
    }
}

extension String {
    /// The first capture group of `pattern`, or nil.
    fileprivate func firstMatch(of pattern: String) -> String? {
        guard let regex = try? NSRegularExpression(pattern: pattern),
            let match = regex.firstMatch(
                in: self, range: NSRange(startIndex..., in: self)),
            let range = Range(match.range(at: 1), in: self)
        else { return nil }
        return String(self[range])
    }
}

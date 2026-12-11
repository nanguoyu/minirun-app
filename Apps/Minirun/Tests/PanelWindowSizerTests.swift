#if os(macOS)
    import AppKit
    import SwiftUI
    import XCTest

    @testable import MinirunApp

    /// The inspector belongs to the current window. Showing it divides the
    /// workspace; it never grows or shrinks the outer frame.
    @MainActor
    final class ConversationInspectorLayoutTests: XCTestCase {

        func testHostedUnitTestsNeverLaunchTheLiveProductModel() {
            XCTAssertTrue(
                MinirunProcessContext.isUnitTestHost(
                    environment: [
                        "XCTestConfigurationFilePath": "/tmp/tests.xctestconfiguration"
                    ]))
            XCTAssertTrue(
                MinirunProcessContext.isUnitTestHost(
                    environment: ["XCTestBundlePath": "/tmp/MinirunTests.xctest"]))
            XCTAssertFalse(MinirunProcessContext.isUnitTestHost(environment: [:]))
        }

        func testWorkspaceStartsAtAPracticalSizeWithInspectorClosed() {
            let model = AppModel.preview()

            XCTAssertNil(model.conversationPanel)
            XCTAssertEqual(ConversationWorkspaceLayout.defaultWindowWidth, 1_120)
            XCTAssertEqual(ConversationWorkspaceLayout.defaultWindowHeight, 720)
            XCTAssertEqual(ConversationWorkspaceLayout.minimumWindowWidth, 960)
            XCTAssertGreaterThan(
                ConversationWorkspaceLayout.defaultWindowWidth,
                ConversationWorkspaceLayout.minimumWindowWidth)
            XCTAssertGreaterThan(
                ConversationWorkspaceLayout.defaultWindowHeight,
                ConversationWorkspaceLayout.minimumWindowHeight)
        }

        func testInspectorIsThreeHundredTwentyToFiveHundredTwentyPointsWide() {
            XCTAssertEqual(ConversationWorkspaceLayout.inspectorMinimumWidth, 320)
            XCTAssertEqual(ConversationWorkspaceLayout.inspectorMaximumWidth, 520)
            XCTAssertLessThan(
                ConversationWorkspaceLayout.inspectorMinimumWidth,
                ConversationWorkspaceLayout.inspectorIdealWidth)
            XCTAssertLessThan(
                ConversationWorkspaceLayout.inspectorIdealWidth,
                ConversationWorkspaceLayout.inspectorMaximumWidth)
            XCTAssertGreaterThanOrEqual(
                ConversationWorkspaceLayout.minimumWindowWidth
                    - ConversationWorkspaceLayout.sidebarMinimumWidth
                    - ConversationWorkspaceLayout.inspectorMinimumWidth,
                ConversationWorkspaceLayout.minimumConversationWidth,
                "the narrowest window still holds sidebar, chat and inspector")
        }

        func testInspectorToggleIsTheSystemsInspectorControl() {
            XCTAssertEqual(ConversationPanelToggleStyle.symbolName, "sidebar.trailing")
            XCTAssertNotNil(
                NSImage(
                    systemSymbolName: ConversationPanelToggleStyle.symbolName,
                    accessibilityDescription: nil))
            XCTAssertEqual(ConversationPanelToggleStyle.title(isShown: false), "Show Inspector")
            XCTAssertEqual(ConversationPanelToggleStyle.title(isShown: true), "Hide Inspector")
            XCTAssertEqual(
                AppModel.ConversationPanel.allCases.map(\.rawValue),
                ["Instruments", "Chat Settings"])
        }

        #if DEBUG
            func testVisualReviewLaunchPolicyIsAbsentValidOrFailClosed() {
                XCTAssertEqual(
                    MinirunInitialModel.resolve(arguments: ["Minirun"]), .live)
                XCTAssertEqual(
                    MinirunInitialModel.resolve(
                        arguments: ["Minirun", "-MinirunReviewPreview", "yes"]),
                    .launchRefused)
                XCTAssertEqual(
                    MinirunInitialModel.resolve(
                        arguments: ["Minirun", "-MinirunReviewPreview", "YES"]),
                    .visualReviewPreview)
                XCTAssertEqual(
                    MinirunInitialModel.resolve(
                        arguments: ["Minirun", "-MinirunReviewPreview"]),
                    .launchRefused)
                XCTAssertEqual(
                    MinirunInitialModel.resolve(
                        arguments: ["Minirun", "-MinirunReviewPreviewTypo", "YES"]),
                    .launchRefused)
                XCTAssertEqual(
                    MinirunInitialModel.resolve(
                        arguments: [
                            "Minirun", "-MinirunReviewPreview", "YES",
                            "-MinirunReviewPreview", "YES",
                        ]),
                    .launchRefused)
            }

            func testReleasePolicyRefusesEvenAnExactlySpelledReviewRequest() {
                XCTAssertEqual(
                    MinirunInitialModel.resolve(
                        arguments: ["Minirun", "-MinirunReviewPreview", "YES"],
                        visualReviewAvailable: false),
                    .launchRefused)
            }

            func testVisualReviewModelIsRunnableEphemeralAndPanelAddressable() throws {
                let suiteName = "minirun.review-tests.\(UUID().uuidString)"
                let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
                defer { defaults.removePersistentDomain(forName: suiteName) }
                defaults.set(Data([1, 2, 3]), forKey: "minirun.newChatDefaults")
                defaults.set(Data([4, 5, 6]), forKey: "minirun.kit.location.saved")
                let before = defaults.persistentDomain(forName: suiteName) as NSDictionary?
                let arguments = [
                    "Minirun",
                    "-MinirunReviewPreview", "YES",
                    "-MinirunPanel", "Instruments",
                    // This is deliberately ignored in visual-review mode. A
                    // layout fixture cannot mint a real storage grant.
                    "-MinirunAddLocation", "/Volumes/SHOULD-NOT-BE-REGISTERED",
                ]
                let model = MinirunInitialModel.resolve(arguments: arguments)
                    .makeModel(arguments: arguments, userDefaults: defaults)

                XCTAssertFalse(model.conversationStore.isPersistent)
                XCTAssertFalse(model.persistsDefaults)
                XCTAssertNil(model.launchRefusal)
                XCTAssertEqual(model.visualReviewNotice, "Sample Data")
                XCTAssertEqual(model.conversationPanel, .instruments)
                XCTAssertEqual(model.modelAvailability(for: .kimiK3), .available)
                XCTAssertNotNil(model.selectedConversation)
                XCTAssertTrue(model.installed.locationKeys.isEmpty)
                XCTAssertTrue(model.history.isEmpty)
                XCTAssertEqual(
                    defaults.persistentDomain(forName: suiteName) as NSDictionary?, before)
            }

            func testInvalidReviewRequestDoesNotOpenOrMutateProductState() throws {
                let suiteName = "minirun.refusal-tests.\(UUID().uuidString)"
                let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
                defer { defaults.removePersistentDomain(forName: suiteName) }
                defaults.set(Data([1, 2, 3]), forKey: "minirun.newChatDefaults")
                defaults.set(["artifact-location.saved"], forKey: "minirun.kit.ledger.__keys")
                defaults.set(Data([4, 5, 6]), forKey: "minirun.kit.location.saved")
                let before = defaults.persistentDomain(forName: suiteName) as NSDictionary?
                let arguments = ["Minirun", "-MinirunReviewPreview", "yes"]
                let launch = MinirunInitialModel.resolve(arguments: arguments)
                let model = launch.makeModel(arguments: arguments, userDefaults: defaults)

                XCTAssertEqual(launch, .launchRefused)
                XCTAssertNotNil(model.launchRefusal)
                XCTAssertFalse(model.persistsDefaults)
                XCTAssertFalse(model.conversationStore.isPersistent)
                XCTAssertFalse(
                    FileManager.default.fileExists(atPath: model.conversationStore.directory.path))
                XCTAssertTrue(model.conversations.isEmpty)
                XCTAssertTrue(model.installed.locationKeys.isEmpty)
                XCTAssertEqual(
                    defaults.persistentDomain(forName: suiteName) as NSDictionary?, before)
            }
        #endif

        func testLegacyWindowRestorationMigratesOnceThenPreservesManualFrames() throws {
            let suiteName = "minirun.window-tests.\(UUID().uuidString)"
            let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
            defer { defaults.removePersistentDomain(forName: suiteName) }
            let oldFrame =
                "NSWindow Frame SwiftUI.ModifiedContent<MinirunApp.RootView>-1-AppWindow-1"
            let oldSplit =
                "NSSplitView Subview Frames SwiftUI.ModifiedContent<MinirunApp.RootView>"
                + "-1-AppWindow-1, SidebarNavigationSplitView"
            let unrelated = "NSWindow Frame NSNavPanelAutosaveName"
            defaults.set("0 179 1920 721", forKey: oldFrame)
            defaults.set(["260", "1659"], forKey: oldSplit)
            defaults.set("880 747 800 448", forKey: unrelated)
            defaults.set(true, forKey: "minirun.window.panelAttached")
            defaults.set(1_200, forKey: "minirun.window.widthWithoutPanel")

            let first = MinirunWindowRestorationMigration.applyIfNeeded(
                for: .live, defaults: defaults)
            guard case .migrated(let removed) = first else {
                return XCTFail("expected a first-run restoration migration")
            }
            XCTAssertTrue(removed.contains(oldFrame))
            XCTAssertTrue(removed.contains(oldSplit))
            XCTAssertNil(defaults.object(forKey: oldFrame))
            XCTAssertNil(defaults.object(forKey: oldSplit))
            XCTAssertNil(defaults.object(forKey: "minirun.window.panelAttached"))
            XCTAssertNil(defaults.object(forKey: "minirun.window.widthWithoutPanel"))
            XCTAssertEqual(defaults.string(forKey: unrelated), "880 747 800 448")

            // AppKit writes the operator's next manual resize under the same
            // scene key. The version marker makes every later launch preserve it.
            defaults.set("180 180 1180 740", forKey: oldFrame)
            XCTAssertEqual(
                MinirunWindowRestorationMigration.applyIfNeeded(
                    for: .live, defaults: defaults),
                .alreadyCurrent)
            XCTAssertEqual(defaults.string(forKey: oldFrame), "180 180 1180 740")
        }

        func testReviewAndRefusalLaunchesCannotRunTheWindowDefaultsMigration() throws {
            let suiteName = "minirun.window-review-tests.\(UUID().uuidString)"
            let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
            defer { defaults.removePersistentDomain(forName: suiteName) }
            let oldFrame =
                "NSWindow Frame SwiftUI.ModifiedContent<MinirunApp.RootView>-1-AppWindow-1"
            defaults.set("0 179 1920 721", forKey: oldFrame)
            let before = defaults.persistentDomain(forName: suiteName) as NSDictionary?

            XCTAssertEqual(
                MinirunWindowRestorationMigration.applyIfNeeded(
                    for: .launchRefused, defaults: defaults),
                .notPermitted)
            #if DEBUG
                XCTAssertEqual(
                    MinirunWindowRestorationMigration.applyIfNeeded(
                        for: .visualReviewPreview, defaults: defaults),
                    .notPermitted)
            #endif
            XCTAssertEqual(
                defaults.persistentDomain(forName: suiteName) as NSDictionary?, before)
        }

        func testNinetyThreeLayerLadderFitsTheMinimumInspectorContentWidth() {
            let contentWidth = ConversationWorkspaceLayout.inspectorMinimumWidth
                - MRSpace.s4 * 2
            let metrics = LayerLadderGeometry.metrics(
                availableWidth: contentWidth, cellCount: 93)

            XCTAssertGreaterThan(metrics.cellWidth, 0)
            XCTAssertLessThanOrEqual(
                metrics.occupiedWidth(cellCount: 93), contentWidth + 0.001)
            XCTAssertLessThan(
                metrics.occupiedWidth(cellCount: 93),
                93 * 3 + 92,
                "the minimum-width inspector must not inherit the old fixed 371 pt ladder")
        }

        func testOpeningAndSwitchingInspectorPreservesOuterWindowFrame() async {
            let model = AppModel.preview()
            var inspectorSizes: [CGSize] = []
            ConversationInspectorLayoutObservation.onLayout = { inspectorSizes.append($0) }
            defer { ConversationInspectorLayoutObservation.onLayout = nil }
            let window = NSWindow(
                contentRect: NSRect(
                    x: 180, y: 180,
                    width: ConversationWorkspaceLayout.minimumWindowWidth,
                    height: ConversationWorkspaceLayout.defaultWindowHeight),
                styleMask: [.titled, .resizable], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.contentViewController = NSHostingController(
                rootView: RootView()
                    .environment(model)
                    .frame(
                        minWidth: ConversationWorkspaceLayout.minimumWindowWidth,
                        minHeight: ConversationWorkspaceLayout.minimumWindowHeight))
            // Reproduce the WindowGroup's concrete size and minimum rather
            // than measuring the hosting view's intrinsic placeholder.
            window.setContentSize(
                NSSize(
                    width: ConversationWorkspaceLayout.minimumWindowWidth,
                    height: ConversationWorkspaceLayout.defaultWindowHeight))
            window.orderFront(nil)
            await settleLayout(in: window)
            let original = window.frame
            XCTAssertTrue(window.isVisible)

            model.conversationPanel = .chatSettings
            await settleLayout(in: window)
            XCTAssertEqual(window.frame, original)
            XCTAssertTrue(
                inspectorSizes.contains {
                    $0.width >= ConversationWorkspaceLayout.inspectorMinimumWidth - 2
                        && $0.width <= ConversationWorkspaceLayout.inspectorMaximumWidth + 2
                },
                "a real inspector pane should be visible inside the minimum-width window")

            model.conversationPanel = .instruments
            await settleLayout(in: window)
            XCTAssertEqual(window.frame, original)

            model.conversationPanel = nil
            await settleLayout(in: window)
            XCTAssertEqual(window.frame, original)

            window.orderOut(nil)
        }

        #if DEBUG
            /// An open chat's window toolbar holds Instruments and the
            /// inspector toggle once each, with the inspector closed and open;
            /// the inspector's segments are in the window once while it is
            /// open, in its own title bar, and not at all while it is closed.
            func testAnOpenChatsToolbarHoldsEachItemOnce() async throws {
                for panel in ["none", "Chat Settings", "Instruments"] {
                    let model = AppModel.visualReviewPreview(
                        arguments: ["-MinirunReviewPreview", "YES", "-MinirunPanel", panel])
                    let controller = NSHostingController(rootView: RootView().environment(model))
                    controller.sceneBridgingOptions = .all
                    let window = NSWindow(
                        contentRect: NSRect(
                            x: 160, y: 160,
                            width: ConversationWorkspaceLayout.defaultWindowWidth,
                            height: ConversationWorkspaceLayout.defaultWindowHeight),
                        styleMask: [.titled, .closable, .resizable, .fullSizeContentView],
                        backing: .buffered, defer: false)
                    window.isReleasedWhenClosed = false
                    window.contentViewController = controller
                    window.orderFront(nil)
                    defer { window.orderOut(nil) }
                    var labels: [String] = []
                    for attempt in 0..<40 {
                        try await Task.sleep(for: .milliseconds(100))
                        window.contentView?.layoutSubtreeIfNeeded()
                        labels = (window.toolbar?.items ?? []).map(\.label)
                        if attempt >= 8, labels.contains("Instruments") { break }
                    }
                    XCTAssertEqual(
                        labels.filter { $0 == "Instruments" }.count, 1, "\(panel): \(labels)")
                    XCTAssertEqual(
                        labels.filter { $0.hasSuffix("Inspector") }.count, 1,
                        "\(panel): \(labels)")
                    let identifiers = (window.toolbar?.items ?? []).map(\.itemIdentifier.rawValue)
                    XCTAssertEqual(
                        identifiers.filter {
                            $0.contains(MacConversationInspector.barItemID)
                        }.count,
                        panel == "none" ? 0 : 1, "\(panel): \(identifiers)")
                }
            }
        #endif

        #if DEBUG
            /// The window as a person sees it, sidebar, toolbar and inspector,
            /// in both appearances, for review. The images are attachments
            /// named `mac-window-*`.
            func testWindowCapturesForReview() async throws {
                let review = ["Minirun", "-MinirunReviewPreview", "YES"]
                let wide = ConversationWorkspaceLayout.defaultWindowWidth
                let narrow = ConversationWorkspaceLayout.minimumWindowWidth
                let cases: [(String, [String], CGFloat)] = [
                    ("chat-instruments", ["-MinirunPanel", "Instruments"], wide),
                    ("chat-settings", ["-MinirunPanel", "Chat Settings"], wide),
                    ("chat", ["-MinirunPanel", "none"], wide),
                    ("chat-instruments-narrow", ["-MinirunPanel", "Instruments"], narrow),
                    ("chat-settings-narrow", ["-MinirunPanel", "Chat Settings"], narrow),
                    ("home", ["-MinirunReviewModel", "deepseek-v41-flash"], wide),
                    // No chat to inspect: no inspector, whatever the panel.
                    (
                        "home-instruments",
                        ["-MinirunReviewModel", "deepseek-v41-flash", "-MinirunPanel", "Instruments"],
                        wide
                    ),
                ]
                for look in ["light", "dark"] {
                    for (name, arguments, width) in cases {
                        let model = AppModel.visualReviewPreview(arguments: review + arguments)
                        let png = try await capture(
                            RootView().environment(model), look: look,
                            size: NSSize(
                                width: width,
                                height: ConversationWorkspaceLayout.defaultWindowHeight),
                            name: name, sidebarRowsAtLeast: name.hasPrefix("home") ? 0 : 2)
                        attach(png, named: "mac-window-\(name)-\(look)")
                        // The chats, and nothing else; a launch with no chats
                        // lists none.
                        XCTAssertGreaterThanOrEqual(
                            sidebarRows, name.hasPrefix("home") ? 0 : 2,
                            "the sidebar lists the chats (\(name))")
                    }
                    // Settings takes the window, its pages in the sidebar.
                    let model = AppModel.visualReviewPreview(arguments: review)
                    for section in SettingsSections.shown {
                        model.openSettings(section)
                        sidebarRows = 0
                        let png = try await capture(
                            RootView().environment(model), look: look,
                            size: NSSize(
                                width: ConversationWorkspaceLayout.defaultWindowWidth,
                                height: ConversationWorkspaceLayout.defaultWindowHeight),
                            name: "settings-\(section.rawValue.lowercased())",
                            sidebarRowsAtLeast: SettingsSections.shown.count)
                        attach(png, named: "mac-settings-\(section.rawValue.lowercased())-\(look)")
                        XCTAssertEqual(
                            sidebarRows, SettingsSections.shown.count,
                            "Settings' sidebar lists its pages (\(section.rawValue))")
                    }
                }
            }

            private func capture(
                _ view: some View, look: String, size: NSSize, name: String = "settings",
                sidebarRowsAtLeast: Int = 0
            ) async throws -> Data {
                let controller = NSHostingController(rootView: view)
                controller.sceneBridgingOptions = .all
                let window = NSWindow(
                    contentRect: NSRect(origin: NSPoint(x: 120, y: 120), size: size),
                    styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                    backing: .buffered, defer: false)
                window.isReleasedWhenClosed = false
                window.appearance = NSAppearance(named: look == "dark" ? .darkAqua : .aqua)
                // The content has its size before it meets the window, as
                // the App's window has its default size from the start.
                // Handed over unsized, the controller's empty view shrinks
                // the window to one point. A window grown from there with a
                // chat whose inspector is closed makes AppKit assert,
                // "Cannot unregister separator item", when the split view
                // leaves it, for Settings or as the window is freed. The
                // App's window never passes through that size.
                controller.view.frame = NSRect(origin: .zero, size: size)
                window.contentViewController = controller
                window.orderFront(nil)
                defer { window.orderOut(nil) }
                // At least 1.4 s, longer while the sidebar is still filling
                // on a loaded machine.
                for attempt in 0..<50 {
                    try await Task.sleep(for: .milliseconds(120))
                    window.contentView?.layoutSubtreeIfNeeded()
                    let rows = window.contentView.flatMap(Self.outlineView(in:))?.numberOfRows ?? 0
                    if attempt >= 11, rows >= sidebarRowsAtLeast { break }
                }
                let frame = try XCTUnwrap(window.contentView?.superview)
                if let sidebar = Self.outlineView(in: frame) {
                    // The sidebar's glass is composited by the window server,
                    // which caching does not draw; its rows are drawn alone.
                    sidebarRows = sidebar.numberOfRows
                    attach(try Self.png(of: sidebar), named: "mac-sidebar-\(name)-\(look)")
                }
                return try Self.png(of: frame)
            }

            private var sidebarRows = 0

            private static func png(of view: NSView) throws -> Data {
                let rep = try XCTUnwrap(view.bitmapImageRepForCachingDisplay(in: view.bounds))
                view.cacheDisplay(in: view.bounds, to: rep)
                return try XCTUnwrap(rep.representation(using: .png, properties: [:]))
            }

            /// The sidebar's list: the leftmost table in the window. The
            /// inspector holds lists of its own.
            private static func outlineView(in view: NSView) -> NSTableView? {
                tables(in: view).min {
                    $0.convert($0.bounds, to: nil).minX < $1.convert($1.bounds, to: nil).minX
                }
            }

            private static func tables(in view: NSView) -> [NSTableView] {
                ((view as? NSTableView).map { [$0] } ?? [])
                    + view.subviews.flatMap(tables(in:))
            }

            private func attach(_ png: Data, named name: String) {
                let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
                attachment.name = "\(name).png"
                attachment.lifetime = .keepAlways
                add(attachment)
            }
        #endif

        private func settleLayout(in window: NSWindow) async {
            for _ in 0..<6 { await Task.yield() }
            window.contentView?.layoutSubtreeIfNeeded()
        }

    }
#endif

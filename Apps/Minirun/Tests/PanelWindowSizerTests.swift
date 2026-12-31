#if os(macOS)
    import AppKit
    import MinirunKit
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

        #if DEBUG
            /// Reproduces the macOS window resize clipping and overlap defect
            /// across default, minimum, and narrow/short (tiled) window sizes
            /// with a blocking notice above the composer, transcript messages,
            /// and inspector toggles.
            func testMainWindowResizeKeepsSidebarFooterComposerAndInspectorInBounds() async throws {
                let model = AppModel.visualReviewPreview(
                    arguments: ["Minirun", "-MinirunReviewPreview", "YES", "-MinirunPanel", "none"])
                if case .conversation(let id) = model.destination {
                    model.update(id) {
                        $0.settings.model = .qwen4_35BA3B
                        $0.messages = [
                            Message(role: .user, text: "what is the capital of austria"),
                            Message(
                                role: .assistant,
                                text:
                                    "The capital of Austria is **Vienna** (Wien in German). It is also the country's largest city and a major cultural, political, and economic center of Europe."
                            ),
                        ]
                    }
                }

                let initialSize = NSSize(
                    width: ConversationWorkspaceLayout.defaultWindowWidth,
                    height: ConversationWorkspaceLayout.defaultWindowHeight)
                let root = RootView()
                    .environment(model)
                    .macMainWindowFrame()
                let controller = NSHostingController(rootView: root)
                controller.sceneBridgingOptions = .all
                let window = NSWindow(
                    contentRect: NSRect(origin: NSPoint(x: 120, y: 120), size: initialSize),
                    styleMask: [
                        .titled, .closable, .miniaturizable, .resizable, .fullSizeContentView,
                    ],
                    backing: .buffered, defer: false)
                window.isReleasedWhenClosed = false
                controller.view.frame = NSRect(origin: .zero, size: initialSize)
                window.contentViewController = controller
                window.orderFront(nil)
                defer { window.orderOut(nil) }

                func settleAndCheck(
                    _ label: String,
                    expectInspector: Bool = false,
                    expectNotice: Bool = true
                ) async throws {
                    for _ in 0..<10 {
                        try await Task.sleep(for: .milliseconds(60))
                        window.contentView?.layoutSubtreeIfNeeded()
                    }
                    let contentBounds = try XCTUnwrap(window.contentView?.bounds)
                    let layoutRect = window.contentLayoutRect
                    let probes = Self.probeFrames(in: window)

                    // Root split view host must never overflow the window frame.
                    for subview in window.contentView?.subviews ?? [] {
                        XCTAssertGreaterThanOrEqual(
                            subview.frame.minY, contentBounds.minY - 1,
                            "[\(label)] root subview overflows bottom: \(subview.frame) vs \(contentBounds)")
                        XCTAssertLessThanOrEqual(
                            subview.frame.maxY, contentBounds.maxY + 1,
                            "[\(label)] root subview overflows top: \(subview.frame) vs \(contentBounds)")
                        XCTAssertGreaterThanOrEqual(
                            subview.frame.minX, contentBounds.minX - 1,
                            "[\(label)] root subview overflows left: \(subview.frame) vs \(contentBounds)")
                        XCTAssertLessThanOrEqual(
                            subview.frame.maxX, contentBounds.maxX + 1,
                            "[\(label)] root subview overflows right: \(subview.frame) vs \(contentBounds) | \(Self.splitDiagnostics(in: window))")
                    }

                    // Sidebar first row must sit below the titlebar/traffic-light safe area.
                    let firstRow = try XCTUnwrap(
                        Self.firstSidebarRowFrame(in: window),
                        "[\(label)] sidebar first row missing")
                    XCTAssertLessThanOrEqual(
                        firstRow.maxY, layoutRect.maxY + 2,
                        "[\(label)] first sidebar row overlaps titlebar/traffic lights: \(firstRow) vs \(layoutRect)")

                    // Settings footer must stay completely inside the window.
                    let settingsFooter = try XCTUnwrap(
                        probes["settings-button"], "[\(label)] settings-button probe missing")
                    XCTAssertGreaterThanOrEqual(
                        settingsFooter.minY, layoutRect.minY - 1,
                        "[\(label)] SettingsFooter clipped below bottom edge: \(settingsFooter) vs \(layoutRect)")
                    XCTAssertLessThanOrEqual(
                        settingsFooter.maxY, layoutRect.maxY + 1,
                        "[\(label)] SettingsFooter overlaps titlebar: \(settingsFooter) vs \(layoutRect)")

                    if expectNotice {
                        // Blocking notice above composer must stay completely inside the window.
                        let notice = try XCTUnwrap(
                            probes["composer-blocking-notice"],
                            "[\(label)] composer-blocking-notice probe missing")
                        XCTAssertGreaterThanOrEqual(
                            notice.minY, layoutRect.minY - 1,
                            "[\(label)] blocking notice clipped below bottom edge: \(notice) vs \(layoutRect)")
                        XCTAssertLessThanOrEqual(
                            notice.maxY, layoutRect.maxY + 1,
                            "[\(label)] blocking notice overlaps titlebar: \(notice) vs \(layoutRect)")
                    }

                    // Composer bar must stay completely inside the window.
                    let composer = try XCTUnwrap(
                        probes["composer-bar"], "[\(label)] composer-bar probe missing")
                    XCTAssertGreaterThanOrEqual(
                        composer.minY, layoutRect.minY - 1,
                        "[\(label)] composerArea clipped below bottom edge: \(composer) vs \(layoutRect)")
                    XCTAssertLessThanOrEqual(
                        composer.maxY, layoutRect.maxY + 1,
                        "[\(label)] composerArea overlaps titlebar: \(composer) vs \(layoutRect)")
                    XCTAssertGreaterThanOrEqual(
                        composer.minX, layoutRect.minX - 1,
                        "[\(label)] composerArea clipped off leading edge: \(composer) vs \(layoutRect)")
                    XCTAssertLessThanOrEqual(
                        composer.maxX, layoutRect.maxX + 1,
                        "[\(label)] composerArea clipped off trailing edge: \(composer) vs \(layoutRect)")

                    if expectInspector {
                        let splits = Self.splitDiagnostics(in: window)
                        let inspector = try XCTUnwrap(
                            probes["inspector-content"],
                            "[\(label)] inspector-content probe missing | \(splits)")
                        if let contentView = window.contentView {
                            func findSplits(_ view: NSView) -> [NSSplitView] {
                                ((view as? NSSplitView).map { [$0] } ?? [])
                                    + view.subviews.flatMap(findSplits)
                            }
                            if let innerDetail = findSplits(contentView).dropFirst().first?.arrangedSubviews.last {
                                XCTAssertLessThanOrEqual(
                                    innerDetail.fittingSize.width, 596,
                                    "[\(label)] detail column fittingSize.width inflated above sidebar+inspector safe-area insets: \(innerDetail.fittingSize) | \(splits)")
                            }
                        }
                        XCTAssertGreaterThanOrEqual(
                            inspector.minY, layoutRect.minY - 1,
                            "[\(label)] inspector clipped below bottom: \(inspector) vs \(layoutRect)")
                        XCTAssertLessThanOrEqual(
                            inspector.maxX, contentBounds.maxX + 1,
                            "[\(label)] inspector clipped off trailing edge: \(inspector) vs \(contentBounds) | \(Self.splitDiagnostics(in: window))")
                        if let panelBar = probes["inspector-panel-bar"] {
                            XCTAssertGreaterThanOrEqual(
                                panelBar.minX, contentBounds.minX - 1,
                                "[\(label)] inspector toolbar clipped left: \(panelBar) vs \(contentBounds)")
                            XCTAssertLessThanOrEqual(
                                panelBar.maxX, contentBounds.maxX + 1,
                                "[\(label)] inspector toolbar clipped right: \(panelBar) vs \(contentBounds)")
                            XCTAssertLessThanOrEqual(
                                panelBar.maxY, contentBounds.maxY + 1,
                                "[\(label)] inspector toolbar clipped top: \(panelBar) vs \(contentBounds)")
                        }
                    }
                }

                // 1. Default window size (1120 x 720) and enforced minimum size
                try await settleAndCheck("default-1120x720")
                XCTAssertEqual(
                    window.contentMinSize.width, ConversationWorkspaceLayout.minimumWindowWidth,
                    accuracy: 1)
                XCTAssertGreaterThanOrEqual(
                    window.contentMinSize.height, ConversationWorkspaceLayout.minimumWindowHeight)

                // 2. Minimum window size (960 x 612 = 560 content + 52 toolbar)
                let minHeightWithToolbar = ConversationWorkspaceLayout.minimumWindowHeight + 52
                window.setContentSize(
                    NSSize(
                        width: ConversationWorkspaceLayout.minimumWindowWidth,
                        height: minHeightWithToolbar))
                try await settleAndCheck("minimum-960x612")
                let frameAtMin = window.frame

                // 3. Inspector open at minimum size (Chat Settings, then Instruments, then closed)
                model.conversationPanel = .chatSettings
                try await settleAndCheck("minimum-inspector-chatSettings", expectInspector: true)
                XCTAssertEqual(window.frame, frameAtMin)
                model.conversationPanel = .instruments
                try await settleAndCheck("minimum-inspector-instruments", expectInspector: true)
                XCTAssertEqual(window.frame, frameAtMin)
                model.conversationPanel = nil
                try await settleAndCheck("minimum-inspector-closed")
                XCTAssertEqual(window.frame, frameAtMin)

                // 4. Narrow/short Window Tiling size below nominal minimum (720 x 440)
                controller.sizingOptions = []
                window.minSize = NSSize(width: 400, height: 300)
                window.contentMinSize = NSSize(width: 400, height: 300)
                window.setContentSize(NSSize(width: 720, height: 440))
                try await settleAndCheck("tiled-720x440")

                // 4b. Short height below nominal minimum (960 x 440) with inspector open
                window.setContentSize(NSSize(width: ConversationWorkspaceLayout.minimumWindowWidth, height: 440))
                model.conversationPanel = .chatSettings
                try await settleAndCheck("short-960x440-inspector-chatSettings", expectInspector: true)
                model.conversationPanel = .instruments
                try await settleAndCheck("short-960x440-inspector-instruments", expectInspector: true)
                model.conversationPanel = nil
                window.setContentSize(NSSize(width: 720, height: 440))
                try await settleAndCheck("tiled-720x440-inspector-closed")

                // 5. Settings screens at narrow/short size (720 x 440)
                for section in SettingsSections.shown {
                    model.openSettings(section)
                    for _ in 0..<8 {
                        try await Task.sleep(for: .milliseconds(60))
                        window.contentView?.layoutSubtreeIfNeeded()
                    }
                    let bounds = try XCTUnwrap(window.contentView?.bounds)
                    let layoutRect = window.contentLayoutRect
                    for subview in window.contentView?.subviews ?? [] {
                        XCTAssertGreaterThanOrEqual(
                            subview.frame.minY, bounds.minY - 1,
                            "[settings-\(section.rawValue)] overflows bottom: \(subview.frame)")
                        XCTAssertLessThanOrEqual(
                            subview.frame.maxY, bounds.maxY + 1,
                            "[settings-\(section.rawValue)] overflows top: \(subview.frame)")
                    }
                    let probes = Self.probeFrames(in: window)
                    let backFooter = try XCTUnwrap(
                        probes["settings-done"],
                        "[settings-\(section.rawValue)] Chats footer missing")
                    XCTAssertGreaterThanOrEqual(
                        backFooter.minY, layoutRect.minY - 1,
                        "[settings-\(section.rawValue)] Chats footer clipped: \(backFooter) vs \(layoutRect)")
                }
                model.closeSettings()
                try await settleAndCheck("after-closing-settings-720x440")
            }

            func testMainWindowResizeWithMemoryRefusalNoticeStaysInBounds() async throws {
                let model = AppModel.visualReviewPreview(
                    arguments: ["Minirun", "-MinirunReviewPreview", "YES", "-MinirunPanel", "none"])
                if case .conversation(let id) = model.destination {
                    model.update(id) { $0.settings.memoryBudgetBytes = 100_000_000 }
                }
                let size = NSSize(
                    width: ConversationWorkspaceLayout.minimumWindowWidth,
                    height: ConversationWorkspaceLayout.minimumWindowHeight + 52)
                let controller = NSHostingController(
                    rootView: RootView().environment(model).macMainWindowFrame())
                controller.sceneBridgingOptions = .all
                let window = NSWindow(
                    contentRect: NSRect(origin: NSPoint(x: 120, y: 120), size: size),
                    styleMask: [
                        .titled, .closable, .miniaturizable, .resizable, .fullSizeContentView,
                    ],
                    backing: .buffered, defer: false)
                window.isReleasedWhenClosed = false
                controller.view.frame = NSRect(origin: .zero, size: size)
                window.contentViewController = controller
                window.orderFront(nil)
                defer { window.orderOut(nil) }

                for _ in 0..<10 {
                    try await Task.sleep(for: .milliseconds(60))
                    window.contentView?.layoutSubtreeIfNeeded()
                }
                let bounds = try XCTUnwrap(window.contentView?.bounds)
                let layoutRect = window.contentLayoutRect
                for subview in window.contentView?.subviews ?? [] {
                    XCTAssertGreaterThanOrEqual(subview.frame.minY, bounds.minY - 1)
                    XCTAssertLessThanOrEqual(subview.frame.maxY, bounds.maxY + 1)
                }
                let probes = Self.probeFrames(in: window)
                let notice = try XCTUnwrap(probes["composer-blocking-notice"])
                let composer = try XCTUnwrap(probes["composer-bar"])
                let settings = try XCTUnwrap(probes["settings-button"])
                XCTAssertGreaterThanOrEqual(notice.minY, layoutRect.minY - 1)
                XCTAssertGreaterThanOrEqual(composer.minY, layoutRect.minY - 1)
                XCTAssertGreaterThanOrEqual(settings.minY, layoutRect.minY - 1)
                let firstRow = try XCTUnwrap(Self.firstSidebarRowFrame(in: window))
                XCTAssertLessThanOrEqual(firstRow.maxY, layoutRect.maxY + 2)
            }

            func testMacWindowMinimumSizeLayoutNeverOverflowsSmallerProposals() {
                let root = MacWindowMinimumSizeLayout(minWidth: 960, minHeight: 560) {
                    Color.clear
                }
                let hosting = NSHostingView(rootView: root)
                // Zero-size probe reports workspace minimum.
                XCTAssertEqual(hosting.fittingSize, NSSize(width: 960, height: 560))

                // Smaller concrete frame (Window Tiling) fills without clipping.
                hosting.frame = NSRect(x: 0, y: 0, width: 720, height: 440)
                hosting.layoutSubtreeIfNeeded()
                XCTAssertEqual(hosting.bounds.size, NSSize(width: 720, height: 440))
            }

            func testMacFlexibleColumnWidthLayoutReportsZeroMinimumAndPreservesFiniteWidths() {
                let layout = MacFlexibleColumnWidthLayout {
                    MRNotice(
                        "Qwen4 35B-A3B (oQ4e-mtp) isn't on this device.",
                        action: .init("Open Models") {})
                }
                let hosting = NSHostingView(rootView: layout)
                XCTAssertEqual(hosting.fittingSize.width, 0, accuracy: 0.5)
                XCTAssertLessThan(hosting.fittingSize.height, 44)

                hosting.frame = NSRect(x: 0, y: 0, width: 420, height: 60)
                hosting.layoutSubtreeIfNeeded()
                XCTAssertEqual(hosting.bounds.size, NSSize(width: 420, height: 60))
            }

            func testMacSplitViewBoundsGuardClampsOverflowingSplitViewIntoContentBounds() {
                let container = NSView(frame: NSRect(x: 0, y: 0, width: 960, height: 612))
                let splitController = NSSplitViewController()
                let sidebarVC = NSViewController()
                sidebarVC.view = NSView(frame: NSRect(x: 0, y: 0, width: 240, height: 612))
                let detailVC = NSViewController()
                detailVC.view = NSView(frame: NSRect(x: 0, y: 0, width: 522, height: 612))
                let inspectorVC = NSViewController()
                inspectorVC.view = NSView(frame: NSRect(x: 0, y: 0, width: 360, height: 612))

                let sidebarItem = NSSplitViewItem(sidebarWithViewController: sidebarVC)
                sidebarItem.minimumThickness = ConversationWorkspaceLayout.sidebarMinimumWidth
                let detailItem = NSSplitViewItem(viewController: detailVC)
                detailItem.minimumThickness = 522
                let inspectorItem = NSSplitViewItem(inspectorWithViewController: inspectorVC)
                inspectorItem.minimumThickness = ConversationWorkspaceLayout.inspectorMinimumWidth
                inspectorItem.maximumThickness = ConversationWorkspaceLayout.inspectorMaximumWidth

                splitController.addSplitViewItem(sidebarItem)
                splitController.addSplitViewItem(detailItem)
                splitController.addSplitViewItem(inspectorItem)

                let splitView = splitController.splitView
                splitView.frame = NSRect(x: 0, y: 0, width: 1122, height: 612)
                container.addSubview(splitView)
                splitView.layoutSubtreeIfNeeded()

                XCTAssertTrue(
                    MacSplitViewBoundsGuard.clampSplitViewIfOverflowing(
                        in: container, isInspectorPresented: true))
                XCTAssertLessThanOrEqual(splitView.frame.maxX, container.bounds.maxX + 1)
                XCTAssertLessThanOrEqual(
                    detailItem.minimumThickness,
                    ConversationWorkspaceLayout.minimumConversationWidth)
                if let trailing = splitView.arrangedSubviews.last {
                    let trailingInContainer = trailing.convert(trailing.bounds, to: container)
                    XCTAssertLessThanOrEqual(
                        trailingInContainer.maxX, container.bounds.maxX + 1)
                }

                // Already-fitting split view is a no-op.
                XCTAssertFalse(
                    MacSplitViewBoundsGuard.clampSplitViewIfOverflowing(
                        in: container, isInspectorPresented: true))

                // Nested outer 2-pane (.inspector) + inner 2-pane (NavigationSplitView),
                // matching macOS 26/27 AppKit view hierarchy when the inspector overflows to x=762..1122.
                let nestedContainer = NSView(frame: NSRect(x: 0, y: 0, width: 960, height: 612))
                let outerController = NSSplitViewController()
                let innerController = NSSplitViewController()

                let innerSidebarVC = NSViewController()
                innerSidebarVC.view = NSView(frame: NSRect(x: 0, y: 0, width: 240, height: 612))
                let innerDetailVC = NSViewController()
                innerDetailVC.view = NSView(frame: NSRect(x: 0, y: 0, width: 522, height: 612))
                let innerSidebarItem = NSSplitViewItem(sidebarWithViewController: innerSidebarVC)
                innerSidebarItem.minimumThickness = ConversationWorkspaceLayout.sidebarMinimumWidth
                let innerDetailItem = NSSplitViewItem(viewController: innerDetailVC)
                innerDetailItem.minimumThickness = 522
                innerController.addSplitViewItem(innerSidebarItem)
                innerController.addSplitViewItem(innerDetailItem)

                let outerInspectorVC = NSViewController()
                outerInspectorVC.view = NSView(frame: NSRect(x: 0, y: 0, width: 360, height: 612))
                let outerContentItem = NSSplitViewItem(viewController: innerController)
                let outerInspectorItem = NSSplitViewItem(inspectorWithViewController: outerInspectorVC)
                outerInspectorItem.minimumThickness = ConversationWorkspaceLayout.inspectorMinimumWidth
                outerInspectorItem.maximumThickness = ConversationWorkspaceLayout.inspectorMaximumWidth
                outerController.addSplitViewItem(outerContentItem)
                outerController.addSplitViewItem(outerInspectorItem)

                let outerView = outerController.view
                _ = innerController.view
                let outerSplit = outerController.splitView
                outerView.frame = NSRect(x: 0, y: 0, width: 1122, height: 612)
                outerSplit.frame = NSRect(x: 0, y: 0, width: 1122, height: 612)
                innerController.splitView.frame = NSRect(x: 0, y: 0, width: 762, height: 612)
                nestedContainer.addSubview(outerView)
                outerView.layoutSubtreeIfNeeded()

                XCTAssertTrue(
                    MacSplitViewBoundsGuard.clampSplitViewIfOverflowing(
                        in: nestedContainer, isInspectorPresented: true))
                XCTAssertLessThanOrEqual(outerSplit.frame.maxX, nestedContainer.bounds.maxX + 1)
                XCTAssertLessThanOrEqual(
                    innerDetailItem.minimumThickness,
                    ConversationWorkspaceLayout.minimumConversationWidth)
                if let trailing = outerSplit.arrangedSubviews.last {
                    let trailingInContainer = trailing.convert(trailing.bounds, to: nestedContainer)
                    XCTAssertLessThanOrEqual(
                        trailingInContainer.maxX, nestedContainer.bounds.maxX + 1)
                }
                XCTAssertFalse(
                    MacSplitViewBoundsGuard.clampSplitViewIfOverflowing(
                        in: nestedContainer, isInspectorPresented: true))

                // Simulate macOS 26 state where outerSplit is already 960 pt wide,
                // the inspector wrapper sits at (762, 0, 198, 612) (maxX == 960),
                // and its 360 pt child view overflows to 1122 pt.
                let glassChild = NSView(frame: NSRect(x: 0, y: 0, width: 360, height: 560))
                if let trailing = outerSplit.arrangedSubviews.last {
                    trailing.addSubview(glassChild)
                    outerSplit.setPosition(762, ofDividerAt: 0)
                    if trailing.frame.width >= ConversationWorkspaceLayout.inspectorMinimumWidth {
                        trailing.frame = NSRect(x: 762, y: 0, width: 198, height: 612)
                    }
                    XCTAssertGreaterThan(
                        glassChild.convert(glassChild.bounds, to: nestedContainer).maxX, 961)
                    XCTAssertTrue(
                        MacSplitViewBoundsGuard.clampSplitViewIfOverflowing(
                            in: nestedContainer, isInspectorPresented: true))
                    XCTAssertLessThanOrEqual(
                        glassChild.convert(glassChild.bounds, to: nestedContainer).maxX,
                        nestedContainer.bounds.maxX + 1)
                    XCTAssertGreaterThanOrEqual(
                        trailing.frame.width, ConversationWorkspaceLayout.inspectorMinimumWidth - 1)
                }
            }

            private static func splitDiagnostics(in window: NSWindow) -> String {
                guard let contentView = window.contentView else { return "no-contentView" }
                func findSplits(_ view: NSView) -> [NSSplitView] {
                    ((view as? NSSplitView).map { [$0] } ?? [])
                        + view.subviews.flatMap(findSplits)
                }
                let splits = findSplits(contentView)
                return splits.enumerated().map { idx, split in
                    let panes = split.arrangedSubviews.map { pane in
                        "\(type(of: pane))(f=\(pane.frame),h=\(pane.isHidden),wmin=\(pane.fittingSize.width))"
                    }.joined(separator: ",")
                    let items: String
                    if let controller = split.delegate as? NSSplitViewController {
                        items = controller.splitViewItems.map { item in
                            "min=\(item.minimumThickness)/max=\(item.maximumThickness)/hold=\(item.holdingPriority.rawValue)/col=\(item.isCollapsed)"
                        }.joined(separator: ";")
                    } else {
                        items = "no-vc"
                    }
                    return "S\(idx)[f=\(split.frame) items=(\(items)) panes=(\(panes))]"
                }.joined(separator: " ")
            }

            func testBlockingNoticeMinimumSizeProbeDoesNotExplodeVertically() {
                let notice = MRNotice(
                    "Qwen4 35B-A3B (oQ4e-mtp) isn't on this device.",
                    action: .init("Open Models") {})
                let hosting = NSHostingView(rootView: notice)
                let minSize = hosting.fittingSize
                XCTAssertLessThan(
                    minSize.height, 44,
                    "zero-width minimum-size probe must stay bounded to a single line, got \(minSize)")
            }

            private static func probeFrames(in window: NSWindow) -> [String: NSRect] {
                var result: [String: NSRect] = [:]
                guard let root = window.contentView?.superview ?? window.contentView else {
                    return result
                }
                func walk(_ view: NSView) {
                    if let probe = view as? MacWindowLayoutProbe.ProbeView {
                        result[probe.probeID] = probe.convert(probe.bounds, to: nil)
                    }
                    for subview in view.subviews { walk(subview) }
                }
                walk(root)
                return result
            }

            private static func firstSidebarRowFrame(in window: NSWindow) -> NSRect? {
                guard let root = window.contentView?.superview ?? window.contentView,
                    let table = Self.outlineView(in: root),
                    table.numberOfRows > 0
                else { return nil }
                // Row 0 is the first section header or chat row; check the
                // topmost visible row's frame in window coordinates.
                let rect = table.rect(ofRow: 0)
                return table.convert(rect, to: nil)
            }
        #endif

    }
#endif

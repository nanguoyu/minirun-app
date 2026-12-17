#if os(macOS)
    import MinirunRunners
    import ModelAdapters
    import SwiftUI
    import XCTest

    @testable import MinirunApp

    /// Reply length is drawn, not merely computed.
    ///
    /// Since the reply ceiling follows the chat's memory it reaches the
    /// model's position limit, seven digits. This draws Chat Settings' Reply
    /// length row offscreen at three ceilings (64 tokens, K3's 8 GB minimum
    /// and the position limit), holding its maximum, at the inspector's
    /// narrowest width, in both appearances, and checks the menu's choices.
    /// The PNGs are attached as `response-limit-<ceiling>-<light|dark>`.
    @MainActor
    final class ResponseLimitRenderTests: XCTestCase {

        /// The inspector at its narrowest.
        private let panelWidth = ConversationWorkspaceLayout.inspectorMinimumWidth

        /// Drawn through an `NSHostingView` in an offscreen window rather than
        /// `ImageRenderer`, which draws AppKit menus as placeholders.
        private func render(ceiling: Int, scheme: ColorScheme) throws -> NSImage {
            let content = Form {
                Section { ReplyLengthControl(value: .constant(ceiling), ceiling: ceiling) }
            }
            .mrGroupedForm()
            .frame(width: panelWidth, height: 90)
            .environment(\.colorScheme, scheme)
            let host = NSHostingView(rootView: content)
            let appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)
            host.appearance = appearance
            let size = NSSize(width: panelWidth, height: 90)
            host.frame = NSRect(origin: .zero, size: size)
            let window = NSWindow(
                contentRect: host.frame, styleMask: [.borderless], backing: .buffered,
                defer: false)
            window.appearance = appearance
            window.contentView = host
            host.layoutSubtreeIfNeeded()
            host.display()
            RunLoop.main.run(until: Date().addingTimeInterval(0.2))

            let rep = try XCTUnwrap(
                NSBitmapImageRep(
                    bitmapDataPlanes: nil, pixelsWide: Int(size.width * 2),
                    pixelsHigh: Int(size.height * 2), bitsPerSample: 8, samplesPerPixel: 4,
                    hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                    bytesPerRow: 0, bitsPerPixel: 0))
            rep.size = size
            host.cacheDisplay(in: host.bounds, to: rep)
            window.contentView = nil
            let image = NSImage(size: size)
            image.addRepresentation(rep)
            return image
        }

        private func attach(_ image: NSImage, named name: String) throws {
            let tiff = try XCTUnwrap(image.tiffRepresentation)
            let png = try XCTUnwrap(
                NSBitmapImageRep(data: tiff)?.representation(using: .png, properties: [:]))
            let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
            attachment.name = "\(name).png"
            attachment.lifetime = .keepAlways
            add(attachment)
        }

        func testTheResponseLimitDrawsAtEveryCeiling() throws {
            let expected: [Int: [String]] = [
                64: ["Maximum (64)"],
                12_584: ["Short (512)", "Medium (2,048)", "Long (8,192)", "Maximum (12,584)"],
                1_048_576: [
                    "Short (512)", "Medium (2,048)", "Long (8,192)", "Maximum (1,048,576)",
                ],
            ]
            for ceiling in [64, 12_584, 1_048_576] {
                XCTAssertEqual(
                    ReplyLengthOptions.options(ceiling: ceiling).map(\.title), expected[ceiling])
                XCTAssertEqual(
                    ReplyLengthOptions.rangeHint(ceiling: ceiling),
                    "Enter 1 to \(MRFormat.grouped(ceiling)).")
                for scheme in [ColorScheme.light, .dark] {
                    let image = try render(ceiling: ceiling, scheme: scheme)
                    XCTAssertEqual(image.size.width, panelWidth, accuracy: 0.5)
                    XCTAssertGreaterThan(image.size.height, 40)
                    try attach(
                        image,
                        named: "response-limit-\(ceiling)-\(scheme == .light ? "light" : "dark")")
                }
            }
        }

        /// DeepSeek V4.1's ceilings come out through the same control: the
        /// reply each platform's floor holds after a one-id prompt, from the
        /// published configuration and the plan the run admits against
        /// (3,699 at the Mac's 3.41 GB, up from 1,110; 4,756 at the iPhone's
        /// 1.9 GB, up from 1,598), and the checkpoint's whole context from
        /// about 5.0 GB. Attached as
        /// `response-limit-v41-<ceiling>-<light|dark>`.
        func testTheV41ResponseLimitDrawsAtItsFloorsAndItsTop() throws {
            let directory = URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent()
                .appendingPathComponent("../../../Tests/Fixtures/deepseek-v41")
                .standardizedFileURL
            let config = try DeepSeekV41Config(
                inferenceJSON: try Data(
                    contentsOf: directory.appendingPathComponent("inference-config.json")),
                huggingFaceJSON: try Data(
                    contentsOf: directory.appendingPathComponent("config.json")))
            func ceiling(_ policy: DeepSeekV41ProductMemoryBudget.Policy, _ budget: UInt64) throws
                -> Int
            {
                try DeepSeekV41DecodeRunner.replyCeiling(
                    scale: .product, declaredBudgetBytes: budget, config: config,
                    promptTokenCount: 1, expertPoolBytes: 20 * 6_266_880,
                    expertTileStrideBytes: 6_266_880,
                    retainedHostBytes: DeepSeekV41MemoryDialInputs.publishedRetainedHostBytes(
                        policy: policy),
                    policy: policy)
            }
            let mac = DeepSeekV41ProductMemoryBudget.macOSProductPolicy
            let phone = DeepSeekV41ProductMemoryBudget.iOSProductPolicy
            let cases: [(Int, String)] = [
                (try ceiling(mac, mac.minimumBudgetBytes), "Maximum (3,699)"),
                (try ceiling(phone, phone.minimumBudgetBytes), "Maximum (4,756)"),
                (try ceiling(mac, 34_400_000_000), "Maximum (1,048,576)"),
            ]
            for (value, text) in cases {
                XCTAssertEqual(ReplyLengthOptions.options(ceiling: value).last?.title, text)
                for scheme in [ColorScheme.light, .dark] {
                    let image = try render(ceiling: value, scheme: scheme)
                    XCTAssertEqual(image.size.width, panelWidth, accuracy: 0.5)
                    try attach(
                        image,
                        named: "response-limit-v41-\(value)-\(scheme == .light ? "light" : "dark")")
                }
            }
        }

        /// K3 on iOS since the two-token tier went: the 8 GB iPhone's ceiling
        /// still holds two tokens, the iPad mini's 11.60 GB holds 77,688.
        /// Attached as
        /// `response-limit-k3-ios-<ceiling>-<light|dark>`.
        func testK3ResponseLimitOnIOSDevicesDraws() throws {
            for (value, text) in [(2, "Maximum (2)"), (77_688, "Maximum (77,688)")] {
                XCTAssertEqual(ReplyLengthOptions.options(ceiling: value).last?.title, text)
                for scheme in [ColorScheme.light, .dark] {
                    let image = try render(ceiling: value, scheme: scheme)
                    XCTAssertEqual(image.size.width, panelWidth, accuracy: 0.5)
                    try attach(
                        image,
                        named: "response-limit-k3-ios-\(value)-\(scheme == .light ? "light" : "dark")")
                }
            }
        }

        /// A custom entry outside 1 to the ceiling keeps the previous value.
        func testACustomLengthOutsideTheRangeKeepsThePreviousValue() {
            XCTAssertEqual(ReplyLengthOptions.custom("1", ceiling: 64), 1)
            XCTAssertEqual(ReplyLengthOptions.custom("64", ceiling: 64), 64)
            XCTAssertNil(ReplyLengthOptions.custom("65", ceiling: 64))
            XCTAssertNil(ReplyLengthOptions.custom("", ceiling: 64))
            XCTAssertNil(ReplyLengthOptions.custom("-3", ceiling: 64))
        }
    }
#endif

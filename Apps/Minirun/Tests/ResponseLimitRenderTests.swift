#if os(macOS)
    import MinirunRunners
    import ModelAdapters
    import SwiftUI
    import XCTest

    @testable import MinirunApp

    /// The response limit is drawn, not merely computed.
    ///
    /// Since the reply ceiling follows the chat's budget it reaches the model's
    /// position limit, seven digits. This draws the head of Chat settings'
    /// Generation card offscreen at three ceilings (the 64-token default, K3's
    /// 8 GB floor and the position limit), with the field holding its maximum,
    /// at the settings panel's narrowest width, in both appearances. The PNGs
    /// are attached as `response-limit-<ceiling>-<light|dark>` for a reviewer.
    @MainActor
    final class ResponseLimitRenderTests: XCTestCase {

        /// The panel at its narrowest, less the settings view's own padding on
        /// both sides, is the Generation card's width.
        private let panelWidth = ConversationWorkspaceLayout.inspectorMinimumWidth

        /// Drawn through an `NSHostingView` in an offscreen window rather than
        /// `ImageRenderer`: the response limit is an AppKit text field, which
        /// `ImageRenderer` draws as a placeholder, and the value in it is the
        /// thing under review.
        private func render(ceiling: Int, scheme: ColorScheme) throws -> NSImage {
            let content = ResponseLimitControl(value: .constant(ceiling), ceiling: ceiling)
                .padding(MRSpace.s3)
                .frame(maxWidth: .infinity, alignment: .leading)
                .mrCard()
                .padding(MRSpace.s3)
                .frame(width: panelWidth)
                .background(MRColor.abyss)
                .environment(\.colorScheme, scheme)
            let host = NSHostingView(rootView: content)
            let appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)
            host.appearance = appearance
            let size = host.fittingSize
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
            let expected: [Int: String] = [
                64: "1 to 64 tokens",
                12_584: "1 to 12,584 tokens",
                1_048_576: "1 to 1,048,576 tokens",
            ]
            for ceiling in [64, 12_584, 1_048_576] {
                let control = ResponseLimitControl(value: .constant(ceiling), ceiling: ceiling)
                XCTAssertEqual(control.rangeText, expected[ceiling])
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
        /// (1,110 at the Mac's 3.41 GB, 1,598 at the iPhone's 1.9 GB), and the
        /// checkpoint's whole context from about 8.4 GB. Attached as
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
                (try ceiling(mac, mac.minimumBudgetBytes), "1 to 1,110 tokens"),
                (try ceiling(phone, phone.minimumBudgetBytes), "1 to 1,598 tokens"),
                (try ceiling(mac, 34_400_000_000), "1 to 1,048,576 tokens"),
            ]
            for (value, text) in cases {
                let control = ResponseLimitControl(value: .constant(value), ceiling: value)
                XCTAssertEqual(control.rangeText, text)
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
        /// still holds two tokens, the iPad mini's 11.60 GB holds 77,688. The
        /// field has no tier sentence under it any more. Attached as
        /// `response-limit-k3-ios-<ceiling>-<light|dark>`.
        func testK3ResponseLimitOnIOSDevicesDraws() throws {
            for (value, text) in [(2, "1 to 2 tokens"), (77_688, "1 to 77,688 tokens")] {
                let control = ResponseLimitControl(value: .constant(value), ceiling: value)
                XCTAssertEqual(control.rangeText, text)
                for scheme in [ColorScheme.light, .dark] {
                    let image = try render(ceiling: value, scheme: scheme)
                    XCTAssertEqual(image.size.width, panelWidth, accuracy: 0.5)
                    try attach(
                        image,
                        named: "response-limit-k3-ios-\(value)-\(scheme == .light ? "light" : "dark")")
                }
            }
        }

        /// The field is as wide as its widest value, so seven digits are never
        /// clipped; a short range keeps the 72 pt it always had.
        func testTheFieldFitsTheWidestValueOfItsRange() {
            XCTAssertEqual(IntegerField.fittingWidth(for: 1...64), 72)
            let seven = IntegerField.fittingWidth(for: 1...1_048_576)
            XCTAssertGreaterThanOrEqual(seven, 7 * IntegerField.digitAdvance + 2 * MRSpace.s2)
            XCTAssertGreaterThanOrEqual(seven, IntegerField.fittingWidth(for: 1...12_584))
            // The field and the row's label still fit the narrowest panel.
            XCTAssertLessThan(seven, panelWidth / 2)
        }
    }
#endif

import SwiftUI
import XCTest

@testable import MinirunApp

#if canImport(AppKit)
    import AppKit
#endif
#if canImport(UIKit)
    import UIKit
#endif

/// Draws `ComponentGallery`, every token and component of the interface, in
/// both appearances at the metrics of the platform the suite runs on: an
/// iPhone's 402 points in the iOS suite, a 600-point Mac column in the macOS
/// suite. Attached as `components-{iphone|mac}-{light|dark}.png` and written
/// to `minirun-components` in the temporary directory.
@MainActor
final class ComponentGalleryRenderTests: XCTestCase {

    private static var outputDirectory: URL {
        URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-components", isDirectory: true)
    }

    private func keep(_ png: Data, named name: String) throws {
        let directory = Self.outputDirectory
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("\(name).png")
        try png.write(to: url)
        print("[components] wrote \(url.path)")
        let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
        attachment.name = "\(name).png"
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    #if os(iOS)
        /// One window of the whole page is taller than the 8,192 pixels a
        /// snapshot can hold at 3x, so the page is drawn in two parts and the
        /// parts are joined into one image.
        func testTheGalleryDrawsAtIPhoneMetricsInBothAppearances() async throws {
            let scene = try XCTUnwrap(
                UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }.first)
            for style in [UIUserInterfaceStyle.light, .dark] {
                var parts: [UIImage] = []
                for part in [ComponentGallery.Part.first, .second] {
                    parts.append(try await render(part, style: style, scene: scene))
                }
                let width = parts[0].size.width
                let height = parts.map(\.size.height).reduce(0, +)
                XCTAssertGreaterThan(height, 1500)
                let format = UIGraphicsImageRendererFormat()
                format.scale = parts[0].scale
                let joined = UIGraphicsImageRenderer(
                    size: CGSize(width: width, height: height), format: format
                ).image { _ in
                    var y: CGFloat = 0
                    for image in parts {
                        image.draw(at: CGPoint(x: 0, y: y))
                        y += image.size.height
                    }
                }
                try keep(
                    try XCTUnwrap(joined.pngData()),
                    named: "components-iphone-\(style == .dark ? "dark" : "light")")
            }
        }

        private func render(
            _ part: ComponentGallery.Part, style: UIUserInterfaceStyle, scene: UIWindowScene
        ) async throws -> UIImage {
            let window = UIWindow(windowScene: scene)
            window.frame = CGRect(x: 0, y: 0, width: 402, height: 874)
            window.overrideUserInterfaceStyle = style
            let host = UIHostingController(rootView: ComponentGallery(part: part))
            window.rootViewController = host
            window.makeKeyAndVisible()
            try await Task.sleep(for: .milliseconds(600))

            // Grow the window to the whole part, so one image holds it.
            let scroll = try XCTUnwrap(
                Self.firstScrollView(in: host.view), "the gallery has no scroll view")
            for _ in 0..<3 {
                let height =
                    scroll.contentSize.height + scroll.adjustedContentInset.top
                    + scroll.adjustedContentInset.bottom
                window.frame.size.height = min(2_700, max(874, ceil(height)))
                window.layoutIfNeeded()
                try await Task.sleep(for: .milliseconds(400))
            }
            scroll.setContentOffset(
                CGPoint(x: 0, y: -scroll.adjustedContentInset.top), animated: false)
            try await Task.sleep(for: .milliseconds(300))

            let image = UIGraphicsImageRenderer(bounds: window.bounds).image { _ in
                window.drawHierarchy(in: window.bounds, afterScreenUpdates: true)
            }
            window.isHidden = true
            window.rootViewController = nil
            return image
        }

        private static func firstScrollView(in view: UIView) -> UIScrollView? {
            if let scroll = view as? UIScrollView { return scroll }
            for subview in view.subviews {
                if let found = firstScrollView(in: subview) { return found }
            }
            return nil
        }
    #endif

    #if os(macOS)
        func testTheGalleryDrawsAtMacMetricsInBothAppearances() throws {
            for scheme in [ColorScheme.light, .dark] {
                let appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)
                let host = NSHostingView(rootView: ComponentGallery())
                host.appearance = appearance
                host.frame = NSRect(x: 0, y: 0, width: 600, height: 900)
                let window = NSWindow(
                    contentRect: host.frame, styleMask: [.borderless], backing: .buffered,
                    defer: false)
                window.appearance = appearance
                window.contentView = host
                host.layoutSubtreeIfNeeded()
                RunLoop.main.run(until: Date().addingTimeInterval(0.5))

                // Grow the window to the whole form, so one image holds it.
                let scroll = try XCTUnwrap(
                    Self.firstScrollView(in: host), "the gallery has no scroll view")
                for _ in 0..<3 {
                    let content = scroll.documentView?.frame.height ?? 900
                    let height = max(900, ceil(content + scroll.contentInsets.top))
                    window.setContentSize(NSSize(width: 600, height: height))
                    host.frame = NSRect(x: 0, y: 0, width: 600, height: height)
                    host.layoutSubtreeIfNeeded()
                    RunLoop.main.run(until: Date().addingTimeInterval(0.4))
                }
                host.display()
                XCTAssertGreaterThan(host.bounds.height, 1200)

                let size = host.bounds.size
                let rep = try XCTUnwrap(
                    NSBitmapImageRep(
                        bitmapDataPlanes: nil, pixelsWide: Int(size.width * 2),
                        pixelsHigh: Int(size.height * 2), bitsPerSample: 8, samplesPerPixel: 4,
                        hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                        bytesPerRow: 0, bitsPerPixel: 0))
                rep.size = size
                host.cacheDisplay(in: host.bounds, to: rep)
                window.contentView = nil
                let png = try XCTUnwrap(rep.representation(using: .png, properties: [:]))
                try keep(png, named: "components-mac-\(scheme == .dark ? "dark" : "light")")
            }
        }

        private static func firstScrollView(in view: NSView) -> NSScrollView? {
            if let scroll = view as? NSScrollView { return scroll }
            for subview in view.subviews {
                if let found = firstScrollView(in: subview) { return found }
            }
            return nil
        }
    #endif
}

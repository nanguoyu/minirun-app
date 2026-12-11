import SwiftUI
import XCTest

@testable import MinirunApp

#if os(iOS)
    /// The thinking control and its panel at the accessibility text sizes,
    /// measured as the phone lays them out (text styles scale on iOS only).
    @MainActor
    final class ThinkingLargeTypeTests: XCTestCase {

        /// When "Thinking" and the level do not fit one line, the level goes
        /// under the word: the panel grows by the level's own line, not only
        /// by the word's larger size.
        func testThePanelPutsTheLevelUnderTheWordWhenTheyDoNotFitOneLine() {
            let panel = ThinkingLevelPanel(thinking: Self.thinking("xhigh"))
            let grown = height(of: panel, at: .accessibility5) - height(of: panel, at: .large)
            let wordGrowth =
                height(of: Text("Thinking").mrTextStyle(.headline), at: .accessibility5)
                - height(of: Text("Thinking").mrTextStyle(.headline), at: .large)
            let levelLine = height(of: Text("Extra High").mrTextStyle(.body), at: .accessibility5)
            XCTAssertGreaterThanOrEqual(
                grown, wordGrowth + levelLine * 0.9,
                "at the largest size the level shares the word's line")
            // At the default size the two share one line.
            let oneLine = height(of: Text("Thinking").mrTextStyle(.headline), at: .large)
            XCTAssertLessThan(
                height(of: panel, at: .large),
                oneLine * 2 + MRLayout.minimumTouchTarget + 3 * MRSpace.s3,
                "at the default size the level is not on the word's line")
        }

        /// At the accessibility sizes the composer's control is the bulb
        /// alone, narrower than the level's name would be; at the default
        /// size it carries the name.
        func testTheComposerControlIsTheBulbAloneAtAccessibilitySizes() {
            let control = ComposerThinkingControl(thinking: Self.thinking("xhigh"))
            let name = Text("Extra High").font(MRTextStyle.footnote.font.weight(.semibold))
            XCTAssertLessThan(
                width(of: control, at: .accessibility5), width(of: name, at: .accessibility5),
                "the level's name is in the control at the largest size")
            XCTAssertGreaterThan(
                width(of: control, at: .large),
                width(of: name, at: .large) + MRSpace.s3,
                "the level's name is missing at the default size")
        }

        // MARK: Helpers

        private static func thinking(_ raw: String) -> ComposerThinking {
            let levels = ThinkingLevel.levels(["off", "low", "high", "xhigh"])
            return ComposerThinking(
                levels: levels, current: levels.first { $0.rawValue == raw }!,
                isEnabled: true, choose: { _ in })
        }

        private func size<V: View>(of view: V, at type: DynamicTypeSize) -> CGSize {
            let host = UIHostingController(rootView: view.environment(\.dynamicTypeSize, type))
            return host.sizeThatFits(
                in: CGSize(width: CGFloat.greatestFiniteMagnitude, height: .greatestFiniteMagnitude))
        }

        private func height<V: View>(of view: V, at type: DynamicTypeSize) -> CGFloat {
            size(of: view, at: type).height
        }

        private func width<V: View>(of view: V, at type: DynamicTypeSize) -> CGFloat {
            size(of: view, at: type).width
        }
    }
#endif

import SwiftUI
import XCTest

@testable import MinirunApp

#if canImport(AppKit)
    import AppKit
#endif
#if canImport(UIKit)
    import UIKit
#endif

/// The formats, type roles and motion tokens of section 2 of the interface
/// brief (`docs/design/ui-audit-2026-12.md`).
final class DesignFoundationTests: XCTestCase {

    // MARK: Sizes

    func testSizesHaveThreeSignificantDigits() {
        XCTAssertEqual(MRFormat.size(517_000_000_000), "517 GB")
        XCTAssertEqual(MRFormat.size(3_410_000_000), "3.41 GB")
        XCTAssertEqual(MRFormat.size(47_600_000_000), "47.6 GB")
        XCTAssertEqual(MRFormat.size(34_400_000_000), "34.4 GB")
        XCTAssertEqual(MRFormat.size(566_000_000), "566 MB")
        XCTAssertEqual(MRFormat.size(1_560_000_000_000), "1.56 TB")
        XCTAssertEqual(MRFormat.size(999_600_000_000), "1.00 TB")
        XCTAssertEqual(MRFormat.size(99_970_000_000), "100 GB")
    }

    /// A transfer's running figure: two decimals in the size's own unit, so
    /// it moves in steps of 10 MB past a gigabyte (owner, 2026-12-11). At
    /// three significant digits an 18.6 GB update stepped by 100 MB.
    func testARunningFigureHasTwoDecimalsInItsUnit() {
        XCTAssertEqual(MRFormat.size(12_434_000_000, precision: 2), "12.43 GB")
        XCTAssertEqual(MRFormat.size(12_444_999_999, precision: 2), "12.44 GB")
        XCTAssertEqual(MRFormat.size(264_000_000_000, precision: 2), "264.00 GB")
        XCTAssertEqual(MRFormat.size(566_000_000, precision: 2), "566.00 MB")
        XCTAssertEqual(MRFormat.size(999_996_000_000, precision: 2), "1.00 TB")
        XCTAssertEqual(MRFormat.size(0, precision: 2), "None")
        XCTAssertEqual(MRFormat.size(999_999, precision: 2), "Less than 1 MB")
        XCTAssertEqual(MRFormat.spokenSize(12_434_000_000, precision: 2), "12.43 gigabytes")
        // Ten megabytes apart is a new figure, also above 10 GB.
        XCTAssertNotEqual(
            MRFormat.size(10_430_000_000, precision: 2), MRFormat.size(10_440_000_000, precision: 2))
    }

    func testNoSizeReadsZeroMegabytes() {
        XCTAssertEqual(MRFormat.size(0), "None")
        XCTAssertEqual(MRFormat.size(999_999), "Less than 1 MB")
        XCTAssertFalse(MRFormat.size(1).contains("0 MB"))
    }

    func testSizesAreSpokenInWords() {
        XCTAssertEqual(MRFormat.spokenSize(47_600_000_000), "47.6 gigabytes")
        XCTAssertEqual(MRFormat.spokenSize(566_000_000), "566 megabytes")
        XCTAssertEqual(MRFormat.spokenSize(1_560_000_000_000), "1.56 terabytes")
        XCTAssertEqual(MRFormat.perToken(566_000_000), "566 MB per token")
    }

    func testRatesHaveThreeSignificantDigits() {
        XCTAssertEqual(MRFormat.bytesPerSecond(1.04e9), "1.04 GB/s")
        XCTAssertEqual(MRFormat.bytesPerSecond(35e6), "35.0 MB/s")
        XCTAssertNil(MRFormat.bytesPerSecond(0))
        XCTAssertNil(MRFormat.bytesPerSecond(nil))
    }

    // MARK: Speed

    func testSpeedIsTokensPerSecondOrTimePerToken() {
        XCTAssertEqual(MRFormat.speed(1.7), "1.7 tokens/s")
        XCTAssertEqual(MRFormat.speed(0.4), "0.4 tokens/s")
        XCTAssertEqual(MRFormat.speed(1.0 / 178), "2:58 per token")
        XCTAssertNil(MRFormat.speed(0))
        XCTAssertNil(MRFormat.speed(nil))
        XCTAssertNil(MRFormat.speed(.infinity))
        XCTAssertEqual(MRFormat.spokenSpeed(1.7), "1.7 tokens per second")
        XCTAssertEqual(MRFormat.spokenSpeed(1.0 / 178), "2 minutes 58 seconds per token")
        XCTAssertEqual(MRFormat.spokenSpeed(1.0 / 120), "2 minutes per token")
        XCTAssertEqual(MRFormat.tokens(8_572), "8,572 tokens")
        XCTAssertEqual(MRFormat.tokens(1), "1 token")
    }

    // MARK: The status line

    func testTheStatusLineUsesItsShortForms() {
        XCTAssertEqual(MRFormat.statusRate(1.8), "1.8 tok/s")
        XCTAssertEqual(MRFormat.statusRate(1.0 / 12), "12 s/token")
        XCTAssertNil(MRFormat.statusRate(0))
        XCTAssertEqual(MRFormat.spokenStatusRate(1.0 / 12), "12 seconds per token")
        XCTAssertEqual(
            MRFormat.statusMemory(used: 2_700_000_000, of: 3_480_000_000), "2.7 of 3.5 GB")
        XCTAssertEqual(
            MRFormat.spokenStatusMemory(used: 2_700_000_000, of: 3_480_000_000),
            "2.7 of 3.5 gigabytes")
        XCTAssertEqual(MRFormat.statusSize(3_480_000_000), "3.5 GB")
        XCTAssertEqual(MRFormat.statusSize(128_000_000_000), "128 GB")
        XCTAssertEqual(MRFormat.statusContext(0.12), "12% context")
        XCTAssertEqual(MRFormat.spokenStatusContext(0.12), "12 percent of context used")
    }

    // MARK: Durations

    func testDurationsAreRoundedAndSpoken() {
        XCTAssertEqual(MRFormat.timeLeft(3.7 * 3600), "About 4 hours left")
        XCTAssertEqual(MRFormat.timeLeft(12 * 60), "About 12 minutes left")
        XCTAssertEqual(MRFormat.timeLeft(30), "Less than a minute left")
        XCTAssertEqual(MRFormat.about(3 * 86_400), "About 3 days")
        XCTAssertEqual(MRFormat.durationWords(14), "14 seconds")
        XCTAssertEqual(MRFormat.durationWords(1), "1 second")
        XCTAssertEqual(MRFormat.durationWords(59.6), "1 minute")
        XCTAssertEqual(MRFormat.durationWords(0.3), "Less than a second")
        XCTAssertEqual(MRFormat.durationWords(90 * 60), "2 hours")
    }

    // MARK: Dates

    private var utc: Calendar {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(identifier: "UTC")!
        return calendar
    }

    private func date(_ year: Int, _ month: Int, _ day: Int, _ hour: Int, _ minute: Int) -> Date
    {
        utc.date(
            from: DateComponents(year: year, month: month, day: day, hour: hour, minute: minute))!
    }

    func testDatesAreRelativeAndNeverISO() {
        let locale = Locale(identifier: "en_GB")
        let now = date(2026, 12, 7, 20, 0)
        func relative(_ value: Date) -> String {
            MRFormat.relativeDate(value, now: now, calendar: utc, locale: locale)
        }
        XCTAssertEqual(relative(date(2026, 12, 7, 17, 46)), "Today, 17:46")
        XCTAssertEqual(relative(date(2026, 12, 6, 9, 5)), "Yesterday, 09:05")
        XCTAssertEqual(relative(date(2026, 12, 3, 8, 0)), "Thursday, 08:00")
        XCTAssertEqual(relative(date(2026, 3, 14, 8, 0)), "14 Mar, 08:00")
        XCTAssertEqual(relative(date(2025, 12, 3, 8, 0)), "3 Dec 2025")
        XCTAssertFalse(relative(date(2025, 12, 3, 8, 0)).contains("2025-12"))
    }

    // MARK: Type

    /// Each role resolves to the size section 2.4 of the brief states, at the
    /// default text size.
    func testTypeRolesResolveToTheBriefsSizes() {
        #if os(macOS)
            let styles: [MRTextStyle: NSFont.TextStyle] = [
                .title: .title2, .headline: .headline, .body: .body, .secondary: .callout,
                .footnote: .subheadline,
            ]
            for (role, style) in styles {
                XCTAssertEqual(
                    NSFont.preferredFont(forTextStyle: style).pointSize, role.defaultPointSize,
                    "\(role)")
            }
            XCTAssertEqual(MRTextStyle.display.defaultPointSize, 28)
            XCTAssertEqual(MRTextStyle.gauge.defaultPointSize, 15)
        #else
            let traits = UITraitCollection(preferredContentSizeCategory: .large)
            let styles: [MRTextStyle: UIFont.TextStyle] = [
                .display: .largeTitle, .title: .title2, .headline: .headline, .body: .body,
                .secondary: .subheadline, .footnote: .footnote, .gauge: .headline,
            ]
            for (role, style) in styles {
                XCTAssertEqual(
                    UIFont.preferredFont(forTextStyle: style, compatibleWith: traits).pointSize,
                    role.defaultPointSize, "\(role)")
            }
        #endif
        XCTAssertEqual(
            MRTextStyle.allCases.filter(\.usesSecondaryLabel), [.secondary, .footnote])
    }

    // MARK: Motion

    func testMotionTokensFadeOrStopUnderReduceMotion() {
        for token in MRMotion.Token.allCases {
            let reduced = MRMotion.animation(token, reduceMotion: true)
            XCTAssertTrue(reduced == nil || reduced == MRMotion.fade, "\(token)")
            XCTAssertNotNil(MRMotion.animation(token, reduceMotion: false), "\(token)")
        }
        XCTAssertEqual(MRMotion.animation(.quick, reduceMotion: false), MRMotion.quick)
        XCTAssertEqual(MRMotion.animation(.layout, reduceMotion: false), MRMotion.layout)
        XCTAssertEqual(MRMotion.animation(.dialTrack, reduceMotion: false), MRMotion.dialTrack)
        XCTAssertEqual(MRMotion.animation(.dialSettle, reduceMotion: false), MRMotion.dialSettle)
    }

    func testMotionValuesAreTheBriefs() {
        XCTAssertEqual(MRMotion.chunkFadeDuration, 0.18)
        XCTAssertEqual(MRMotion.shimmerPeriod, 1.6)
        XCTAssertEqual(MRMotion.stallThreshold, 2)
        XCTAssertEqual(MRMotion.breathPeriod, 1.2)
        XCTAssertEqual(MRMotion.breathOpacity, 0.6...1)
        XCTAssertEqual(MRMotion.orbitPeriod, 2)
        XCTAssertEqual(MRMotion.orbitGlide, 0.4)
        XCTAssertEqual(MRMotion.noticeRise, 8)
        XCTAssertEqual(MRMotion.dialRubberBand, 12)
        XCTAssertEqual(MRMotion.progressCap, 1)
    }

    // MARK: Layout

    func testLayoutValuesAreTheBriefs() {
        XCTAssertEqual(MRRadius.bubble, 20)
        XCTAssertEqual(MRRadius.tile, 16)
        XCTAssertEqual(MRLayout.chatColumnMaxWidth, 720)
        XCTAssertEqual(MRLayout.minimumTouchTarget, 44)
        XCTAssertEqual(MRSpace.screenMargin, 20)
        XCTAssertEqual(MRSpace.groupGap, 24)
        XCTAssertEqual(MRSpace.labelToControl, 12)
        XCTAssertEqual(MRSpace.lineGap, 8)
    }

    // MARK: Components

    func testStatusWordsCarryASymbolWheneverTheyCarryAColour() {
        for state in MRStatusWord.State.allCases {
            XCTAssertEqual(state.color == nil, state.systemImage == nil, "\(state)")
        }
        for kind in MRNotice.Kind.allCases {
            XCTAssertEqual(kind.color == nil, kind.systemImage == nil, "\(kind)")
        }
    }

    func testNoticeTapMenuForDetailsMatchesPlatformAndDetailsPresence() {
        let withDetails = MRNotice("Couldn't remove this model.", kind: .failure, details: "errno 1")
        let withActionAndDetails = MRNotice(
            "The file check couldn't finish. Try again.", kind: .failure,
            action: .init("Check Files") {}, details: "digest mismatch")
        let withoutDetails = MRNotice("Stopped", kind: .plain)

        #if os(iOS)
            XCTAssertTrue(withDetails.presentsTapMenuForDetails)
            XCTAssertTrue(withActionAndDetails.presentsTapMenuForDetails)
            XCTAssertFalse(withoutDetails.presentsTapMenuForDetails)
        #else
            XCTAssertFalse(withDetails.presentsTapMenuForDetails)
            XCTAssertFalse(withActionAndDetails.presentsTapMenuForDetails)
            XCTAssertFalse(withoutDetails.presentsTapMenuForDetails)
        #endif
    }

    @MainActor
    func testStackedNoticeRowWrapsLongActionWithinConstrainedWidth() {
        let constrainedWidth: CGFloat = 280
        let axActionFont = Font.system(size: 40, weight: .semibold)
        let axMessageFont = Font.system(size: 28)

        let singleLineAction = Button(action: {}) {
            Text("Show in Instruments")
                .font(axActionFont)
                .multilineTextAlignment(.leading)
                .frame(minHeight: MRLayout.minimumTouchTarget)
                .contentShape(Rectangle())
        }
        .buttonStyle(.borderless)

        let naturalActionSize = Self.measuredSize(
            of: singleLineAction, in: CGSize(width: 2_000, height: 2_000))
        XCTAssertGreaterThan(
            naturalActionSize.width, constrainedWidth,
            "Test fixture must exceed the constrained width on a single line")

        for forceStacked in [true, false] {
            var placedActionFrame: CGRect = .zero
            let row = MRNoticeRowLayout(forceStacked: forceStacked) {
                Text("This model ran out of memory before finishing.")
                    .font(axMessageFont)
                    .multilineTextAlignment(.leading)
                Button(action: {}) {
                    Text("Show in Instruments")
                        .font(axActionFont)
                        .multilineTextAlignment(.leading)
                        .frame(minHeight: MRLayout.minimumTouchTarget)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.borderless)
                .onGeometryChange(for: CGRect.self) { proxy in
                    proxy.frame(in: .named("notice-row"))
                } action: { frame in
                    placedActionFrame = frame
                }
            }
            .coordinateSpace(name: "notice-row")

            let fitted = Self.measuredSize(
                of: row, in: CGSize(width: constrainedWidth, height: 2_000))
            XCTAssertLessThanOrEqual(
                fitted.width, constrainedWidth + 1,
                "Stacked MRNoticeRowLayout (forceStacked=\(forceStacked)) overflowed \(constrainedWidth) pt: got \(fitted.width) pt")

            let singleLineMessage = Self.measuredSize(
                of: Text("This model ran out of memory before finishing.")
                    .font(axMessageFont)
                    .multilineTextAlignment(.leading),
                in: CGSize(width: constrainedWidth, height: 2_000))
            let unwrappedStackedHeight =
                singleLineMessage.height + MRSpace.s1 + naturalActionSize.height
            XCTAssertGreaterThan(
                fitted.height, unwrappedStackedHeight + 10,
                "Stacked MRNoticeRowLayout (forceStacked=\(forceStacked)) did not wrap action vertically: fitted \(fitted.height) pt vs unwrapped \(unwrappedStackedHeight) pt")

            Self.layoutHosted(row, width: constrainedWidth, height: fitted.height)
            XCTAssertGreaterThan(
                placedActionFrame.width, 0,
                "Expected placed action frame for forceStacked=\(forceStacked)")
            XCTAssertLessThanOrEqual(
                placedActionFrame.maxX, constrainedWidth + 1,
                "Placed action overflowed container width for forceStacked=\(forceStacked): maxX=\(placedActionFrame.maxX)")
            XCTAssertGreaterThan(
                placedActionFrame.height, naturalActionSize.height + 10,
                "Placed action did not wrap vertically for forceStacked=\(forceStacked): height=\(placedActionFrame.height)")
        }

        #if os(iOS)
            let notice = MRNotice(
                "This model ran out of memory before finishing.",
                kind: .failure,
                action: .init("Show in Instruments") {}
            )
            .environment(\.dynamicTypeSize, .accessibility5)
            let noticeSize = Self.measuredSize(
                of: notice, in: CGSize(width: constrainedWidth, height: 2_000))
            XCTAssertLessThanOrEqual(
                noticeSize.width, constrainedWidth + 1,
                "AX5 MRNotice overflowed \(constrainedWidth) pt on iOS: got \(noticeSize.width) pt")
        #endif
    }

    @MainActor
    private static func measuredSize<V: View>(of view: V, in size: CGSize) -> CGSize {
        #if os(macOS)
            let controller = NSHostingController(rootView: view)
            return controller.sizeThatFits(in: size)
        #else
            let controller = UIHostingController(rootView: view)
            return controller.sizeThatFits(in: size)
        #endif
    }

    @MainActor
    private static func layoutHosted<V: View>(_ view: V, width: CGFloat, height: CGFloat) {
        #if os(macOS)
            let hosting = NSHostingView(rootView: view)
            hosting.frame = NSRect(x: 0, y: 0, width: width, height: height)
            let window = NSWindow(
                contentRect: NSRect(x: 0, y: 0, width: width, height: height),
                styleMask: [.titled],
                backing: .buffered,
                defer: false)
            window.contentView = hosting
            window.layoutIfNeeded()
            hosting.layoutSubtreeIfNeeded()
            RunLoop.current.run(until: Date().addingTimeInterval(0.05))
            window.orderOut(nil)
        #else
            let controller = UIHostingController(rootView: view)
            let container = UIViewController()
            container.addChild(controller)
            controller.view.frame = CGRect(x: 0, y: 0, width: width, height: height)
            container.view.addSubview(controller.view)
            controller.didMove(toParent: container)

            let window: UIWindow
            if let scene = UIApplication.shared.connectedScenes.first as? UIWindowScene {
                window = UIWindow(windowScene: scene)
            } else {
                window = UIWindow(frame: CGRect(x: 0, y: 0, width: width, height: height))
            }
            window.rootViewController = container
            window.isHidden = false
            window.layoutIfNeeded()
            controller.view.setNeedsLayout()
            controller.view.layoutIfNeeded()
            RunLoop.current.run(until: Date().addingTimeInterval(0.05))
            window.isHidden = true
            window.rootViewController = nil
        #endif
    }
}

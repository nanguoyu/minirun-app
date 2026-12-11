import SwiftUI

#if canImport(AppKit)
    import AppKit
#endif
#if canImport(UIKit)
    import UIKit
#endif

// The design tokens of the interface, from section 2 of
// `docs/design/ui-audit-2026-12.md`. Where the brief gives a value it is used
// as written. Everything else comes from the system: text styles, label
// colours, backgrounds, fills and materials, so that Dynamic Type, both
// appearances, Increase Contrast and Reduce Transparency work without code
// here.

// MARK: - Type

/// The type roles of the interface. SF Pro everywhere, system text styles so
/// that Dynamic Type works on iPhone and iPad.
///
/// | Role | iPhone and iPad | Mac | Use |
/// | --- | --- | --- | --- |
/// | `display` | 34 pt semibold, tabular digits | 28 pt semibold | One figure per screen: the dial value, download progress |
/// | `title` | 22 pt semibold | 17 pt semibold | Model name on its page, empty-state titles |
/// | `headline` | 17 pt semibold | 13 pt semibold | Row titles, section headers in Instruments |
/// | `body` | 17 pt | 13 pt | Chat text, row labels, values |
/// | `secondary` | 15 pt, secondary label | 12 pt | Row subtitles, statuses |
/// | `footnote` | 13 pt, secondary label | 11 pt | Section footers, timestamps |
/// | `gauge` | 17 pt semibold, tabular digits | 15 pt semibold | Instruments summary |
///
/// Navigation titles are the system's large and inline titles and need no
/// role. At most three levels of emphasis per screen: one title or figure,
/// body, secondary.
///
/// Monospace is allowed in four places only: code blocks and inline code in a
/// reply, a file path in Instruments and in a download's file list, a hash
/// where one is shown, and the text behind Copy Details. The two `monospaced`
/// roles exist for those places and no other. Numbers that update live use SF
/// Pro with `monospacedDigit()`, which `display` and `gauge` already carry.
///
/// No capitals, no letter spacing, and no italic as a signal.
public enum MRTextStyle: CaseIterable, Sendable {
    case display
    case title
    case headline
    case body
    case secondary
    case footnote
    case gauge
    /// Code in a reply. One of the four places monospace is allowed.
    case monospacedBody
    /// A path or hash in Instruments or a file list. One of the four places
    /// monospace is allowed.
    case monospacedFootnote

    public var font: Font {
        #if os(macOS)
            switch self {
            case .display: return .system(size: 28, weight: .semibold).monospacedDigit()
            case .title: return .title2.weight(.semibold)
            case .headline: return .headline.weight(.semibold)
            case .body: return .body
            case .secondary: return .callout
            case .footnote: return .subheadline
            case .gauge: return .system(size: 15, weight: .semibold).monospacedDigit()
            // copy-scan: allow monospace (paths, codes and Copy Details text, DESIGN.md section 3)
            case .monospacedBody: return .body.monospaced()
            // copy-scan: allow monospace (paths, codes and Copy Details text, DESIGN.md section 3)
            case .monospacedFootnote: return .subheadline.monospaced()
            }
        #else
            switch self {
            case .display: return .largeTitle.weight(.semibold).monospacedDigit()
            case .title: return .title2.weight(.semibold)
            case .headline: return .headline
            case .body: return .body
            case .secondary: return .subheadline
            case .footnote: return .footnote
            case .gauge: return .headline.monospacedDigit()
            // copy-scan: allow monospace (paths, codes and Copy Details text, DESIGN.md section 3)
            case .monospacedBody: return .body.monospaced()
            // copy-scan: allow monospace (paths, codes and Copy Details text, DESIGN.md section 3)
            case .monospacedFootnote: return .footnote.monospaced()
            }
        #endif
    }

    /// The point size the role resolves to at the default text size, as the
    /// brief's table states it. Tests read this; views use `font`.
    public var defaultPointSize: CGFloat {
        #if os(macOS)
            switch self {
            case .display: return 28
            case .title: return 17
            case .headline, .body, .monospacedBody: return 13
            case .secondary: return 12
            case .footnote, .monospacedFootnote: return 11
            case .gauge: return 15
            }
        #else
            switch self {
            case .display: return 34
            case .title: return 22
            case .headline, .body, .monospacedBody, .gauge: return 17
            case .secondary: return 15
            case .footnote, .monospacedFootnote: return 13
            }
        #endif
    }

    /// Whether the role is drawn in the secondary label colour.
    public var usesSecondaryLabel: Bool {
        switch self {
        case .secondary, .footnote: return true
        default: return false
        }
    }
}

extension View {
    /// Sets the role's font, and for `secondary` and `footnote` the secondary
    /// label colour. Primary roles inherit the label colour, so a caller can
    /// colour a figure red with `.foregroundStyle(.red)` after this modifier.
    /// To colour a secondary role, use `.font(MRTextStyle.secondary.font)`
    /// with the colour instead.
    @ViewBuilder
    public func mrTextStyle(_ style: MRTextStyle) -> some View {
        if style.usesSecondaryLabel {
            self.font(style.font).foregroundStyle(.secondary)
        } else {
            self.font(style.font)
        }
    }
}

// MARK: - Spacing and layout

/// The 4-point grid. The numbered steps are the scale; the named values are
/// the distances section 2.5 of the brief assigns.
public enum MRSpace {
    public static let s0: CGFloat = 2
    public static let s1: CGFloat = 4
    public static let s2: CGFloat = 8
    public static let s3: CGFloat = 12
    public static let s4: CGFloat = 16
    public static let s5: CGFloat = 24
    public static let s6: CGFloat = 32
    public static let s7: CGFloat = 48

    /// Screen margin on iPhone.
    public static let screenMargin: CGFloat = 20
    /// Inset inside grouped rows. System lists apply it themselves.
    public static let rowInset: CGFloat = 16
    /// Between groups.
    public static let groupGap: CGFloat = 24
    /// Between a label and its control.
    public static let labelToControl: CGFloat = 12
    /// Between lines of one block.
    public static let lineGap: CGFloat = 8
    /// Between two turns of a chat.
    public static let turnGap: CGFloat = 20
    /// Inside one turn.
    public static let withinTurn: CGFloat = 8
}

/// Widths, heights and sizes from sections 2.5, 3 and 4 of the brief.
public enum MRLayout {
    /// The chat column on Mac and iPad. Full width less margins on iPhone.
    public static let chatColumnMaxWidth: CGFloat = 720
    /// The model page's content column on the Mac.
    public static let pageMaxWidth: CGFloat = 640
    /// The Mac inspector.
    public static let inspectorWidth: ClosedRange<CGFloat> = 320...520
    /// The smallest hit target on touch.
    public static let minimumTouchTarget: CGFloat = 44
    /// Row height in Mac lists.
    public static let macRowHeight: CGFloat = 28
    /// Control height on the Mac.
    public static let macControlHeight: CGFloat = 22
    /// A user message bubble is at most this share of the column.
    public static let bubbleMaxWidthFraction: CGFloat = 0.8
    /// The model's mark on its page.
    public static let pageMarkSize: CGFloat = 64
    /// The model's mark on a new chat.
    public static let newChatMarkSize: CGFloat = 56
    /// The Send and Stop control at the default text size.
    public static let sendButtonSize: CGFloat = 32
    /// The most it grows with the text (`ComposerControlSize`).
    public static let sendButtonMaxSize: CGFloat = 56
    /// How far a control floating at the foot of a screen sits above the
    /// bottom safe area: the chat's composer, the iPhone's Settings capsule.
    public static let floatingFoot: CGFloat = MRSpace.s2
    /// The dial's track height.
    public static var dialTrackHeight: CGFloat {
        #if os(macOS)
            return 28
        #else
            return 36
        #endif
    }
    /// The dial's thumb at rest and while held.
    public static let dialThumbSize: CGFloat = 32
    public static let dialThumbHeldSize: CGFloat = 36
}

/// Corner radii. System lists and sheets use the system radius; these are for
/// custom shapes, always with continuous corners. No 6 pt or 8 pt rectangles.
public enum MRRadius {
    /// A user message bubble.
    public static let bubble: CGFloat = 20
    /// A tile, and the publisher mark's squircle.
    public static let tile: CGFloat = 16
    public static let pill: CGFloat = 999
}

// MARK: - Colour

/// Colours of the interface, all from the system.
///
/// Text uses the hierarchical label styles directly: `.primary`,
/// `.secondary`, `.tertiary`. They are vibrant on materials and follow both
/// appearances and Increase Contrast. Never a custom grey.
///
/// The one accent is the app's `AccentColor` asset (#2F5BD7 light, #6D8FF0
/// dark, and #1E46C0 and #8FA9F5 under Increase Contrast), reached as
/// `Color.accentColor` or through `.tint`. It marks the
/// primary action, the selection, the dial fill and links. Nothing else is
/// tinted. On the Mac the person's own accent setting takes precedence, as it
/// does for every app. Where the accent is a fill under white text on iPhone
/// and iPad, it is `accentFill`, the same blue a shade deeper in dark.
///
/// State colours are the system's and appear on a symbol or a short word,
/// never as a filled banner or a coloured border.
public enum MRColor {

    // MARK: Backgrounds

    /// Chat and pages.
    public static var background: Color {
        #if os(macOS)
            Color(nsColor: .textBackgroundColor)
        #else
            Color(uiColor: .systemBackground)
        #endif
    }

    /// Forms.
    public static var groupedBackground: Color {
        #if os(macOS)
            Color(nsColor: .windowBackgroundColor)
        #else
            Color(uiColor: .systemGroupedBackground)
        #endif
    }

    /// A tile on a list or window surface. A fill on the Mac, so the tile
    /// reads on the inspector and on a window alike.
    public static var tile: Color {
        #if os(macOS)
            Color(nsColor: .quaternarySystemFill)
        #else
            Color(uiColor: .secondarySystemGroupedBackground)
        #endif
    }

    /// A user message bubble.
    public static var bubble: Color {
        #if os(macOS)
            Color(nsColor: .secondarySystemFill)
        #else
            Color(uiColor: .secondarySystemFill)
        #endif
    }

    /// The empty part of a track: the dial, a progress ring.
    public static var track: Color {
        #if os(macOS)
            Color(nsColor: .tertiarySystemFill)
        #else
            Color(uiColor: .tertiarySystemFill)
        #endif
    }

    /// The outline a custom track gains under Increase Contrast.
    public static var separator: Color {
        #if os(macOS)
            Color(nsColor: .separatorColor)
        #else
            Color(uiColor: .separator)
        #endif
    }

    /// The accent as a fill under white text, on iPhone and iPad: a page's
    /// primary button. In dark the accent is
    /// light enough for text on black, and white on it is 3.1:1; this shade
    /// keeps white at 5.3:1. In light it is the accent.
    public static let accentFill = dyn(0x3A63DB, 0x2F5BD7)

    // MARK: State

    /// A finished check mark.
    public static let success = Color.green
    /// Needs the person.
    public static let attention = Color.orange
    /// Destructive, failed.
    public static let failure = Color.red

    // MARK: Instruments series
    //
    // Four system colours, each with one meaning, used only in Instruments.

    public static let seriesLayers = Color.blue
    public static let seriesExperts = Color.green
    public static let seriesWaitingOnDisk = Color.orange
    public static let seriesGPU = Color.purple

    // MARK: The Instruments button while a reply is written

    /// The hues the bar's Instruments button moves through while a reply is
    /// written (owner, 2026-12-10: "彩色呼吸"), in order around its gradient:
    /// the accent's blue, violet, pink, teal. Each is at least 4.5 to 1 on
    /// the page in its appearance (light on white 5.8, 5.9, 5.1, 5.5; dark on
    /// black 6.8, 7.7, 8.5, 10.4). Nothing else uses them.
    public static let instrumentsBreath: [Color] = [
        dyn(0x6D8FF0, 0x2F5BD7),
        dyn(0xA98BF5, 0x7A3FD9),
        dyn(0xF07FBF, 0xC2367F),
        dyn(0x4FC6D3, 0x0E7482),
    ]
}

// MARK: - Materials

extension View {
    /// The composer's glass: a capsule of Liquid Glass that reacts to touch.
    /// Wrap it and the Send button in one `GlassEffectContainer`.
    ///
    /// Liquid Glass belongs to the navigation and control layer only: tab bar,
    /// toolbars, sidebar, sheet bars, the composer, the scroll-to-latest
    /// button and the dial thumb while it is held. The system components bring
    /// it themselves; this is the one custom glass element. Never glass on
    /// message bubbles, tiles, the dial track, rows or notices. The system
    /// replaces the glass with an opaque fill under Reduce Transparency.
    public func mrComposerGlass() -> some View {
        glassEffect(.regular.interactive(), in: .capsule)
    }
}

// MARK: - Motion

/// Motion tokens from section 2.9 of the brief.
///
/// Motion has three jobs: show that a slow reply is alive, make the dial feel
/// physical, and keep people oriented when the layout changes.
///
/// | Token | Value | Use |
/// | --- | --- | --- |
/// | `quick` | `.snappy(duration: 0.2)` | Control state: Send to Stop, selection, toggles of visibility |
/// | `layout` | `.smooth(duration: 0.35)` | Rows inserted or removed, disclosure, a notice appearing |
/// | `dialTrack` | `.interactiveSpring(response: 0.15, dampingFraction: 0.86)` | Fill following the finger |
/// | `dialSettle` | `.spring(response: 0.45, dampingFraction: 0.82)` | Jump to a preset, release after rubber band |
/// | `progress(sampleInterval:)` | `.linear`, the sample interval capped at 1 s | Progress bars and rings |
///
/// Under Reduce Motion, `animation(_:reduceMotion:)` gives `fade` for `quick`
/// and `layout`, and nil for the rest, so a dial jumps and a bar steps.
///
/// What must never animate:
///
/// - A measured number never counts up through values that were not
///   measured. A digit roll between two real samples is allowed outside
///   Instruments; inside Instruments values swap.
/// - Text already on screen never fades, slides or re-types.
/// - Nothing loops forever except the working indicators while a reply is
///   being written (the Reading shimmer, the ring around Stop and its breath,
///   and the Instruments button's hues and glow). No idle
///   animation, no shimmer on finished content.
/// - An error never shakes, pulses or flashes.
/// - No animation delays input. Every transition can be interrupted by the
///   next tap.
/// - Indeterminate spinners are a last resort. If progress is known, show it.
///
/// One breath on a stalled ring and one bounce on a finished download are the
/// only exceptions, and both are feedback.
public enum MRMotion {
    /// Control state: Send to Stop, selection, toggles of visibility.
    public static let quick: Animation = .snappy(duration: 0.2)
    /// Rows inserted or removed, disclosure, a notice appearing.
    public static let layout: Animation = .smooth(duration: 0.35)
    /// The dial's fill following the finger.
    public static let dialTrack: Animation = .interactiveSpring(
        response: 0.15, dampingFraction: 0.86)
    /// The dial jumping to a preset, or returning after the rubber band.
    public static let dialSettle: Animation = .spring(response: 0.45, dampingFraction: 0.82)
    /// The cross-fade that replaces `quick` and `layout` under Reduce Motion.
    public static let fade: Animation = .easeInOut(duration: 0.2)

    /// Progress bars and rings: linear over the interval between two samples,
    /// at most one second.
    public static func progress(sampleInterval: TimeInterval) -> Animation {
        let interval = sampleInterval.isFinite ? sampleInterval : progressCap
        return .linear(duration: min(max(interval, 0), progressCap))
    }

    /// The longest a progress animation runs.
    public static let progressCap: TimeInterval = 1

    // MARK: Values from the transition table

    /// Each new chunk of a streaming reply fades in over this.
    public static let chunkFadeDuration: TimeInterval = 0.18
    /// One pass of the Reading shimmer across the glyphs.
    public static let shimmerPeriod: TimeInterval = 1.6
    /// A layer that takes longer than this makes the ring's leading end
    /// breathe.
    public static let stallThreshold: TimeInterval = 2
    /// One breath of a stalled ring, from `breathOpacity` low to high.
    public static let breathPeriod: TimeInterval = 1.2
    public static let breathOpacity: ClosedRange<Double> = 0.6...1
    /// One turn of the ring around Stop while a reply is written, whatever
    /// the reply's pace.
    public static let orbitPeriod: TimeInterval = 2
    /// The ring comes to rest over this when a layer stalls, and picks up
    /// over this when it ends.
    public static let orbitGlide: TimeInterval = 0.4
    /// One turn of `MRColor.instrumentsBreath` around the Instruments button
    /// while a reply is written: two breaths, so the whole loop repeats.
    public static let instrumentsHuePeriod: TimeInterval = 4.8
    /// One breath of the Instruments button, its symbol and its glow
    /// together, from their low ends to their high ends and back.
    public static let instrumentsBreathPeriod: TimeInterval = 2.4
    /// The symbol's size through a breath, against its own.
    public static let instrumentsBreathScale: ClosedRange<Double> = 1...1.12
    /// The glow's opacity through a breath.
    public static let instrumentsBreathGlow: ClosedRange<Double> = 0.15...0.7
    /// The glow's size through a breath, against its circle.
    public static let instrumentsBreathGlowScale: ClosedRange<Double> = 0.75...1.2
    /// The longest between two frames of the breath: the symbol's edge moves
    /// with its size, so 60 frames a second keep it from stepping.
    public static let instrumentsBreathFrameInterval: TimeInterval = 1.0 / 60
    /// A notice rises this far as it fades in.
    public static let noticeRise: CGFloat = 8
    /// The dial's thumb travels at most this far past Minimum before it
    /// returns.
    public static let dialRubberBand: CGFloat = 12

    // MARK: Resolution

    public enum Token: CaseIterable, Sendable {
        case quick, layout, dialTrack, dialSettle, progress
    }

    /// The token's animation, with Reduce Motion applied: `fade` for `quick`
    /// and `layout`, nil for the others.
    public static func animation(
        _ token: Token, reduceMotion: Bool, sampleInterval: TimeInterval = progressCap
    ) -> Animation? {
        switch (token, reduceMotion) {
        case (.quick, false): return quick
        case (.layout, false): return layout
        case (.dialTrack, false): return dialTrack
        case (.dialSettle, false): return dialSettle
        case (.progress, false): return progress(sampleInterval: sampleInterval)
        case (.quick, true), (.layout, true): return fade
        case (.dialTrack, true), (.dialSettle, true), (.progress, true): return nil
        }
    }

    /// A message bubble entering from the composer edge. Opacity only under
    /// Reduce Motion.
    public static func messageTransition(reduceMotion: Bool) -> AnyTransition {
        reduceMotion ? .opacity : .move(edge: .bottom).combined(with: .opacity)
    }

    /// A notice or error appearing: fade and an 8 pt rise. Fade only under
    /// Reduce Motion.
    public static func noticeTransition(reduceMotion: Bool) -> AnyTransition {
        reduceMotion ? .opacity : .offset(y: noticeRise).combined(with: .opacity)
    }

    /// One symbol becoming another (Send to Stop). A cross-fade under Reduce
    /// Motion.
    public static func symbolTransition(reduceMotion: Bool) -> ContentTransition {
        reduceMotion ? .opacity : .symbolEffect(.replace)
    }

    /// A figure changing between two real samples. Outside Instruments it
    /// rolls; inside Instruments, and under Reduce Motion, it swaps.
    public static func figureTransition(value: Double, rolls: Bool, reduceMotion: Bool)
        -> ContentTransition
    {
        rolls && !reduceMotion ? .numericText(value: value) : .identity
    }
}

extension View {
    /// Animates changes of `value` with a motion token, with Reduce Motion
    /// applied.
    public func mrAnimation<V: Equatable>(
        _ token: MRMotion.Token, value: V, sampleInterval: TimeInterval = MRMotion.progressCap
    ) -> some View {
        modifier(MRMotionModifier(token: token, value: value, sampleInterval: sampleInterval))
    }

    /// The notice transition, with Reduce Motion applied. Put it on the view
    /// that is inserted.
    public func mrNoticeTransition() -> some View {
        modifier(MRNoticeTransitionModifier())
    }
}

private struct MRMotionModifier<V: Equatable>: ViewModifier {
    let token: MRMotion.Token
    let value: V
    let sampleInterval: TimeInterval
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func body(content: Content) -> some View {
        content.animation(
            MRMotion.animation(token, reduceMotion: reduceMotion, sampleInterval: sampleInterval),
            value: value)
    }
}

private struct MRNoticeTransitionModifier: ViewModifier {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func body(content: Content) -> some View {
        content.transition(MRMotion.noticeTransition(reduceMotion: reduceMotion))
    }
}

// MARK: - Colour construction

/// A colour that resolves differently in light and dark.
private func dyn(_ dark: UInt32, _ light: UInt32) -> Color {
    #if canImport(AppKit)
        return Color(
            nsColor: NSColor(name: nil) { appearance in
                let isDark =
                    appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
                    || appearance.bestMatch(from: [
                        .accessibilityHighContrastAqua, .accessibilityHighContrastDarkAqua,
                    ]) == .accessibilityHighContrastDarkAqua
                return NSColor(rgb: isDark ? dark : light)
            })
    #elseif canImport(UIKit)
        return Color(
            uiColor: UIColor { traits in
                UIColor(rgb: traits.userInterfaceStyle == .dark ? dark : light)
            })
    #else
        return Color(rgb: dark)
    #endif
}

#if canImport(AppKit)
    extension NSColor {
        fileprivate convenience init(rgb: UInt32) {
            self.init(
                srgbRed: Double((rgb >> 16) & 0xFF) / 255,
                green: Double((rgb >> 8) & 0xFF) / 255,
                blue: Double(rgb & 0xFF) / 255,
                alpha: 1)
        }
    }
#endif

#if canImport(UIKit)
    extension UIColor {
        fileprivate convenience init(rgb: UInt32) {
            self.init(
                red: Double((rgb >> 16) & 0xFF) / 255,
                green: Double((rgb >> 8) & 0xFF) / 255,
                blue: Double(rgb & 0xFF) / 255,
                alpha: 1)
        }
    }
#endif

extension Color {
    fileprivate init(rgb: UInt32) {
        self.init(
            .sRGB,
            red: Double((rgb >> 16) & 0xFF) / 255,
            green: Double((rgb >> 8) & 0xFF) / 255,
            blue: Double(rgb & 0xFF) / 255,
            opacity: 1)
    }
}

import Charts
import SwiftUI

#if canImport(AppKit)
    import AppKit
#endif
#if canImport(UIKit)
    import UIKit
#endif

// MARK: - Layout

/// A row that wraps instead of cramming: a child that does not fit moves to
/// the next line at its natural size, and one wider than a whole line is
/// given the line's width. The component gallery's swatches and the chat's
/// status line at the largest text sizes use it.
struct FlowRow: Layout {
    var spacing: CGFloat = MRSpace.s2
    var lineSpacing: CGFloat = MRSpace.s2

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let width = proposal.width ?? .infinity
        let rows = arrange(subviews, in: width)
        let height = rows.reduce(0) { $0 + $1.height } + lineSpacing * CGFloat(max(0, rows.count - 1))
        let widest = rows.map(\.width).max() ?? 0
        return CGSize(width: min(width, max(widest, 0)), height: height)
    }

    func placeSubviews(
        in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
    ) {
        var y = bounds.minY
        for row in arrange(subviews, in: bounds.width) {
            var x = bounds.minX
            for index in row.indices {
                let size = Self.size(of: subviews[index], in: bounds.width)
                subviews[index].place(
                    at: CGPoint(x: x, y: y + (row.height - size.height) / 2),
                    proposal: ProposedViewSize(size))
                x += size.width + spacing
            }
            y += row.height + lineSpacing
        }
    }

    private struct Row {
        var indices: [Int] = []
        var width: CGFloat = 0
        var height: CGFloat = 0
    }

    private func arrange(_ subviews: Subviews, in width: CGFloat) -> [Row] {
        var rows: [Row] = []
        var row = Row()
        for index in subviews.indices {
            let size = Self.size(of: subviews[index], in: width)
            let next = row.indices.isEmpty ? size.width : row.width + spacing + size.width
            if !row.indices.isEmpty && next > width {
                rows.append(row)
                row = Row()
                row.indices = [index]
                row.width = size.width
                row.height = size.height
            } else {
                row.indices.append(index)
                row.width = next
                row.height = max(row.height, size.height)
            }
        }
        if !row.indices.isEmpty { rows.append(row) }
        return rows
    }

    /// A child's natural size, or, when that is wider than a line, its size
    /// at the line's width.
    private static func size(of subview: LayoutSubview, in width: CGFloat) -> CGSize {
        let natural = subview.sizeThatFits(.unspecified)
        guard natural.width > width, width.isFinite else { return natural }
        return subview.sizeThatFits(ProposedViewSize(width: width, height: nil))
    }
}

// MARK: - Answer text

/// The small, deliberate subset of Markdown a model answer is allowed to use,
/// split into blocks a `Text` can actually draw.
///
/// ## Why a splitter at all
///
/// `AttributedString(markdown:)` will happily parse a whole document, but
/// `Text` draws no block structure from it: a bulleted list arrives as one
/// paragraph with the bullets gone. So the block level is parsed here — fenced
/// code, list items, headings, quotes — and only the inline level is handed to
/// Foundation.
///
/// ## Why it is safe on a half-arrived answer
///
/// The transcript re-renders on every token, so this runs against every prefix
/// of the final text. Two rules keep that from flickering:
///
/// - An unmatched inline delimiter stays literal. Foundation already does
///   this — `**Vien` parses to `**Vien` — so the asterisks are visible until
///   their closer arrives and the span then turns bold once. Nothing throws,
///   and a parse that fails anyway falls back to the raw text rather than to
///   an empty bubble.
/// - An unterminated fence is a code block **being written**, not a stray
///   fence line. Treating it as open means the closing fence changes nothing
///   on screen when it lands; treating it as text would redraw the block.
enum MRAnswerMarkdown {

    struct Block: Equatable {
        enum Kind: Equatable {
            case paragraph
            case heading(level: Int)
            case bullet
            case ordered(number: Int)
            case quote
            case code(language: String?)
        }

        var kind: Kind
        var text: String
        /// Nesting depth for list items, two source spaces to a level, capped
        /// so a deep paste cannot indent an answer off the bubble.
        var indent: Int = 0
    }

    static func blocks(in source: String) -> [Block] {
        var blocks: [Block] = []
        var paragraph: [String] = []
        var code: [String]?
        var codeLanguage: String?

        func flushParagraph() {
            guard !paragraph.isEmpty else { return }
            blocks.append(Block(kind: .paragraph, text: paragraph.joined(separator: "\n")))
            paragraph = []
        }

        for line in source.components(separatedBy: "\n") {
            let trimmed = line.trimmingCharacters(in: .whitespaces)

            if code != nil {
                if trimmed.hasPrefix("```") {
                    blocks.append(
                        Block(
                            kind: .code(language: codeLanguage),
                            text: code?.joined(separator: "\n") ?? ""))
                    code = nil
                    codeLanguage = nil
                } else {
                    code?.append(line)
                }
                continue
            }

            if trimmed.hasPrefix("```") {
                flushParagraph()
                let language = trimmed.dropFirst(3).trimmingCharacters(in: .whitespaces)
                codeLanguage = language.isEmpty ? nil : language
                code = []
                continue
            }

            if trimmed.isEmpty {
                flushParagraph()
                continue
            }

            if let item = listItem(line) {
                flushParagraph()
                blocks.append(item)
                continue
            }

            if let heading = heading(trimmed) {
                flushParagraph()
                blocks.append(heading)
                continue
            }

            if trimmed == ">" || trimmed.hasPrefix("> ") {
                flushParagraph()
                blocks.append(
                    Block(
                        kind: .quote,
                        text: String(trimmed.dropFirst()).trimmingCharacters(in: .whitespaces)))
                continue
            }

            paragraph.append(line)
        }

        // The fence that has not closed yet belongs to the block it opened.
        if let code {
            blocks.append(
                Block(kind: .code(language: codeLanguage), text: code.joined(separator: "\n")))
        }
        flushParagraph()
        return blocks
    }

    /// Inline Markdown only, with the whitespace kept: a single newline inside
    /// a paragraph is a line break in an answer, not the joinable soft break
    /// that document Markdown makes of it.
    static func inline(_ source: String) -> AttributedString {
        let options = AttributedString.MarkdownParsingOptions(
            allowsExtendedAttributes: true,
            interpretedSyntax: .inlineOnlyPreservingWhitespace,
            failurePolicy: .returnPartiallyParsedIfPossible)
        guard var attributed = try? AttributedString(markdown: source, options: options) else {
            return AttributedString(source)
        }

        // Nothing in an answer navigates. Foundation turns `[text](url)` into a
        // link attribute and `Text` draws that tappable, which would let a
        // generated string open a browser from inside a transcript, and would
        // also hide the destination behind whatever the model chose to call it.
        // So the link goes and the destination is printed instead: the reader
        // sees where it points and decides for themselves. Rewritten back to
        // front, because replacing a run's characters moves every index after
        // it.
        let links = attributed.runs
            .compactMap { run -> (Range<AttributedString.Index>, URL)? in
                run.link.map { (run.range, $0) }
            }
            .reversed()
        for (range, url) in links {
            let shown = String(attributed[range].characters)
            var replacement = AttributedString(
                shown.contains(url.absoluteString) ? shown : "\(shown) (\(url.absoluteString))")
            replacement.inlinePresentationIntent = attributed[range].inlinePresentationIntent
            attributed.replaceSubrange(range, with: replacement)
        }

        // `Text` resolves bold and italic from the intent on its own. Inline
        // code needs a font, and a font set on a run has to stay relative to
        // the body style or it stops answering Dynamic Type. The ranges are
        // collected before anything is written, and the writes set attributes
        // only, so no index moves under the loop. The scope is named because
        // this file also imports AppKit and UIKit, which both spell `font`.
        let codeRanges = attributed.runs
            .filter { $0.inlinePresentationIntent?.contains(.code) == true }
            .map(\.range)
        for range in codeRanges {
            // copy-scan: allow monospace (code in a reply, DESIGN.md section 3)
            attributed[range].swiftUI.font = Font.system(.subheadline, design: .monospaced)
            attributed[range].swiftUI.backgroundColor = MRColor.track
        }
        return attributed
    }

    /// The answer as the bubble shows it, for the accessibility value. The
    /// markers a sighted reader sees — the bullet, the number — are spoken too;
    /// the delimiters that became bold or code are not, because they are not on
    /// screen either.
    static func spokenText(_ source: String) -> String {
        blocks(in: source)
            .map { block in
                let text = String(inline(block.text).characters)
                switch block.kind {
                case .bullet: return "• \(text)"
                case .ordered(let number): return "\(number). \(text)"
                case .code(let language):
                    return language.map { "\($0) code: \(block.text)" } ?? "code: \(block.text)"
                case .paragraph, .heading, .quote: return text
                }
            }
            .joined(separator: "\n")
    }

    private static func heading(_ trimmed: String) -> Block? {
        let hashes = trimmed.prefix { $0 == "#" }
        guard !hashes.isEmpty, hashes.count <= 6 else { return nil }
        let rest = trimmed.dropFirst(hashes.count)
        guard rest.first == " " else { return nil }
        return Block(
            kind: .heading(level: hashes.count),
            text: String(rest).trimmingCharacters(in: .whitespaces))
    }

    private static func listItem(_ line: String) -> Block? {
        let leading = line.prefix { $0 == " " || $0 == "\t" }
        let indent = min(3, leading.count / 2)
        let rest = line.dropFirst(leading.count)
        guard let first = rest.first else { return nil }

        if first == "-" || first == "*" || first == "+" {
            let after = rest.dropFirst()
            guard after.first == " " else { return nil }
            return Block(
                kind: .bullet,
                text: String(after).trimmingCharacters(in: .whitespaces), indent: indent)
        }

        let digits = rest.prefix { $0.isNumber }
        guard !digits.isEmpty, digits.count <= 3, let number = Int(digits) else { return nil }
        var after = rest.dropFirst(digits.count)
        guard let punctuation = after.first, punctuation == "." || punctuation == ")" else {
            return nil
        }
        after = after.dropFirst()
        guard after.first == " " else { return nil }
        return Block(
            kind: .ordered(number: number),
            text: String(after).trimmingCharacters(in: .whitespaces), indent: indent)
    }
}

// =============================================================================
// MARK: - The interface vocabulary
// =============================================================================
//
// The components of section 2 of `docs/design/ui-audit-2026-12.md`. Each one
// is a thin layer over a system control or a system style; where the platform
// draws something itself (a list row, a button, a section header, a toggle),
// these hand the work to it. `ComponentGallery` shows every one of them.

// MARK: Pasteboard

/// Puts text on the general pasteboard. Copy Details goes through here.
enum MRPasteboard {
    static func copy(_ text: String) {
        #if os(macOS)
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(text, forType: .string)
        #else
            UIPasteboard.general.string = text
        #endif
    }
}

// MARK: Status word

/// A state said as one short word: "Ready", "Downloading", "Paused",
/// "Checking files", "Not connected".
///
/// The word is secondary text. A state that needs a colour shows it on a
/// symbol in front of the word, never on a box or a banner, so the state also
/// reads without colour.
///
/// State symbols are filled circles drawn monochrome: in hierarchical
/// rendering the circle fades to a tint and the mark inside loses contrast at
/// secondary size.
struct MRStatusWord: View {
    enum State: Equatable, Sendable, CaseIterable {
        /// Most states: no symbol, no colour.
        case neutral
        /// Finished: a green check mark.
        case success
        /// Needs the person: an orange exclamation mark.
        case attention
        /// Failed: a red cross.
        case failure

        var systemImage: String? {
            switch self {
            case .neutral: return nil
            case .success: return "checkmark.circle.fill"
            case .attention: return "exclamationmark.circle.fill"
            case .failure: return "xmark.circle.fill"
            }
        }

        var color: Color? {
            switch self {
            case .neutral: return nil
            case .success: return MRColor.success
            case .attention: return MRColor.attention
            case .failure: return MRColor.failure
            }
        }
    }

    let word: String
    var state: State = .neutral

    init(_ word: String, state: State = .neutral) {
        self.word = word
        self.state = state
    }

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: MRSpace.s1) {
            if let systemImage = state.systemImage, let color = state.color {
                Image(systemName: systemImage)
                    .symbolRenderingMode(.monochrome)
                    .foregroundStyle(color)
                    .accessibilityHidden(true)
            }
            Text(word)
                .foregroundStyle(.secondary)
        }
        .font(MRTextStyle.secondary.font)
        .accessibilityElement(children: .combine)
    }
}

// MARK: Notice

/// A notice: one line of secondary text with a leading symbol and at most one
/// button, placed where the problem is. Above the composer when it blocks
/// sending, under a reply when it concerns that reply. One at a time, the
/// most blocking first.
///
/// No coloured bar and no box. The raw detail (an error's description, a
/// path, byte counts) never appears in the text; it is behind Copy Details in
/// the context menu and in a VoiceOver action. The text says what happened
/// and what to do, in at most two short sentences.
///
/// Insert it with `.mrNoticeTransition()` inside `MRMotion.layout`: a fade
/// and an 8 pt rise, a fade under Reduce Motion. It never shakes or pulses.
struct MRNotice: View {
    enum Kind: Equatable, Sendable, CaseIterable {
        /// Needs the person: `exclamationmark.circle.fill` in orange.
        case attention
        /// Failed: `exclamationmark.circle.fill` in red.
        case failure
        /// A plain secondary footnote with no symbol, such as "Stopped".
        case plain

        var systemImage: String? {
            switch self {
            case .attention, .failure: return "exclamationmark.circle.fill"
            case .plain: return nil
            }
        }

        var color: Color? {
            switch self {
            case .attention: return MRColor.attention
            case .failure: return MRColor.failure
            case .plain: return nil
            }
        }
    }

    struct Action {
        let title: String
        var isEnabled = true
        let perform: () -> Void

        init(_ title: String, isEnabled: Bool = true, perform: @escaping () -> Void) {
            self.title = title
            self.isEnabled = isEnabled
            self.perform = perform
        }
    }

    let text: String
    var kind: Kind = .attention
    var action: Action?
    /// The text behind Copy Details. Nil hides the item.
    var details: String?

    @Environment(\.dynamicTypeSize) private var typeSize

    init(_ text: String, kind: Kind = .attention, action: Action? = nil, details: String? = nil) {
        self.text = text
        self.kind = kind
        self.action = action
        self.details = details
    }

    var body: some View {
        let layout =
            typeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: MRSpace.s1))
            : AnyLayout(HStackLayout(alignment: .center, spacing: MRSpace.s3))
        layout {
            message
            if !typeSize.isAccessibilitySize { Spacer(minLength: 0) }
            if let action {
                button(action)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .contentShape(Rectangle())
        .contextMenu {
            if let details {
                Button("Copy Details", systemImage: "doc.on.doc") {
                    MRPasteboard.copy(details)
                }
            }
        }
    }

    private var message: some View {
        HStack(alignment: .firstTextBaseline, spacing: MRSpace.s2) {
            if let systemImage = kind.systemImage, let color = kind.color {
                Image(systemName: systemImage)
                    .symbolRenderingMode(.monochrome)
                    .foregroundStyle(color)
                    .accessibilityHidden(true)
            }
            Text(text)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .font(kind == .plain ? MRTextStyle.footnote.font : MRTextStyle.secondary.font)
        .accessibilityElement(children: .combine)
        .accessibilityActions {
            if let details {
                Button("Copy Details") { MRPasteboard.copy(details) }
            }
        }
    }

    @ViewBuilder
    private func button(_ action: Action) -> some View {
        #if os(macOS)
            Button(action.title, action: action.perform)
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(!action.isEnabled)
        #else
            Button(action: action.perform) {
                Text(action.title)
                    .font(MRTextStyle.secondary.font.weight(.semibold))
                    .frame(minHeight: MRLayout.minimumTouchTarget)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.borderless)
            .disabled(!action.isEnabled)
            .hoverEffect(.highlight)
        #endif
    }
}

// MARK: Buttons

/// Where an action button sits, which decides its system style.
enum MRButtonPlacement: Sendable {
    /// In a form: `.borderedProminent` and `.bordered`.
    case form
    /// In a toolbar or floating over content: `.glassProminent` and `.glass`.
    case overContent
}

/// The weight of an action button. One primary action per screen.
enum MRButtonProminence: Sendable {
    case primary
    case secondary
}

/// An action button drawn by the system.
///
/// One primary action per screen. On iPhone and iPad a page's primary action
/// is large and as wide as the column; on the Mac it keeps its natural width.
/// Destructive actions are not buttons on a screen: they live in menus and
/// swipe actions and confirm with a system dialog whose button repeats the
/// verb ("Delete Chat"). Secondary actions live in a More menu (`ellipsis`).
struct MRActionButton: View {
    let title: String
    var systemImage: String?
    var prominence: MRButtonProminence = .primary
    var placement: MRButtonPlacement = .form
    let action: () -> Void

    @Environment(\.isEnabled) private var isEnabled

    init(
        _ title: String, systemImage: String? = nil, prominence: MRButtonProminence = .primary,
        placement: MRButtonPlacement = .form, action: @escaping () -> Void
    ) {
        self.title = title
        self.systemImage = systemImage
        self.prominence = prominence
        self.placement = placement
        self.action = action
    }

    var body: some View {
        styled(
            Button(action: action) {
                label
                    #if os(iOS)
                        .frame(maxWidth: .infinity)
                    #endif
            }
            .accessibilityLabel(title)
        )
        #if os(iOS)
            .controlSize(.large)
        #endif
    }

    @ViewBuilder private var label: some View {
        if let systemImage {
            Label(title, systemImage: systemImage)
        } else {
            Text(title)
        }
    }

    @ViewBuilder
    private func styled<B: View>(_ button: B) -> some View {
        switch (prominence, placement) {
        case (.primary, .form):
            // White on the accent fill, whatever foreground the button sits
            // in: a section header's would otherwise reach the label.
            #if os(iOS)
                button.buttonStyle(.borderedProminent).tint(MRColor.accentFill)
                    .foregroundStyle(isEnabled ? AnyShapeStyle(Color.white) : AnyShapeStyle(.tertiary))
            #else
                button.buttonStyle(.borderedProminent)
            #endif
        case (.secondary, .form):
            // An enabled secondary button names its action in the accent. In
            // the label's own colour it read the same as a disabled button.
            #if os(iOS)
                button.buttonStyle(.bordered)
                    .foregroundStyle(isEnabled ? AnyShapeStyle(Color.accentColor) : AnyShapeStyle(.tertiary))
            #else
                button.buttonStyle(.bordered)
            #endif
        case (.primary, .overContent): button.buttonStyle(.glassProminent)
        case (.secondary, .overContent): button.buttonStyle(.glass)
        }
    }
}

/// A small borderless symbol button, such as Copy and Regenerate under a
/// reply. The title is its VoiceOver label and its Mac tooltip. On touch the
/// hit target is 44 points whatever the symbol's size.
struct MRSymbolButton: View {
    let title: String
    let systemImage: String
    let action: () -> Void

    init(_ title: String, systemImage: String, action: @escaping () -> Void) {
        self.title = title
        self.systemImage = systemImage
        self.action = action
    }

    var body: some View {
        Button(action: action) {
            Label(title, systemImage: systemImage)
                .labelStyle(.iconOnly)
                .symbolRenderingMode(.hierarchical)
                #if os(iOS)
                    .frame(
                        minWidth: MRLayout.minimumTouchTarget,
                        minHeight: MRLayout.minimumTouchTarget)
                    .contentShape(Rectangle())
                #endif
        }
        .buttonStyle(.borderless)
        .foregroundStyle(.secondary)
        .help(title)
        #if os(iOS)
            .hoverEffect(.highlight)
        #endif
    }
}

// MARK: Rows and sections

/// A section of a system `List` or `Form` whose header is sentence case.
///
/// iOS draws grouped headers in capitals unless told otherwise; this turns
/// that off. `prominent` gives the headline-sized header Instruments uses.
/// A footer is rare: a row label never needs a paragraph under it.
struct MRSection<Content: View, Footer: View>: View {
    let title: String?
    var prominent = false
    @ViewBuilder var content: Content
    @ViewBuilder var footer: Footer

    var body: some View {
        Section {
            content
        } header: {
            if let title {
                Text(title).textCase(nil)
            }
        } footer: {
            footer
        }
        .headerProminence(prominent ? .increased : .standard)
    }
}

extension MRSection where Footer == EmptyView {
    init(_ title: String? = nil, prominent: Bool = false, @ViewBuilder content: () -> Content) {
        self.title = title
        self.prominent = prominent
        self.content = content()
        self.footer = EmptyView()
    }
}

extension MRSection where Footer == Text {
    init(
        _ title: String? = nil, footer: String, prominent: Bool = false,
        @ViewBuilder content: () -> Content
    ) {
        self.title = title
        self.prominent = prominent
        self.content = content()
        self.footer = Text(footer)
    }
}

extension View {
    /// The grouped form of the platform: inset grouped on iPhone and iPad,
    /// grouped on the Mac. On the system grouped background.
    @ViewBuilder
    func mrGroupedForm() -> some View {
        #if os(macOS)
            self.formStyle(.grouped)
        #else
            self.listStyle(.insetGrouped)
        #endif
    }
}

/// One fact per row: a label on the leading edge and its value on the
/// trailing edge, as a system `LabeledContent`. Wrap it in a
/// `NavigationLink` and the system adds the chevron.
///
/// The value takes tabular digits so a changing number does not shift. At
/// accessibility text sizes the value moves under the label rather than
/// being truncated.
struct MRValueRow: View {
    let label: String
    let value: String
    /// What VoiceOver says for the value, when the visible value abbreviates
    /// ("47.6 gigabytes" for "47.6 GB").
    var spokenValue: String?

    @Environment(\.dynamicTypeSize) private var typeSize

    init(_ label: String, value: String, spokenValue: String? = nil) {
        self.label = label
        self.value = value
        self.spokenValue = spokenValue
    }

    var body: some View {
        Group {
            if typeSize.isAccessibilitySize {
                VStack(alignment: .leading, spacing: MRSpace.s1) {
                    Text(label)
                    Text(value)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityElement(children: .combine)
            } else {
                LabeledContent(label) {
                    Text(value).monospacedDigit()
                }
            }
        }
        .modifier(MRSpokenValue(value: spokenValue))
    }
}

private struct MRSpokenValue: ViewModifier {
    let value: String?

    func body(content: Content) -> some View {
        if let value {
            content.accessibilityValue(value)
        } else {
            content
        }
    }
}

// MARK: Progress

/// A determinate ring, the App Store's download control and, while the
/// prompt is read, the chat's Stop button (`MRReplyRing`): a track, an accent
/// arc from the top, and a symbol in the middle.
///
/// - The arc advances with `MRMotion.progress` at each sample. Under Reduce
///   Motion it steps.
/// - `isStalled` (one layer has taken longer than `MRMotion.stallThreshold`)
///   makes the arc's leading end breathe between 60 and 100 percent opacity
///   every 1.2 s. Not under Reduce Motion.
/// - A nil `fraction` is the system spinner, the last resort.
///
/// The ring sets its spoken value in percent. The control that holds it sets
/// the label ("Stop", "Download").
struct MRProgressRing<Center: View>: View {
    var fraction: Double?
    var isStalled = false
    var sampleInterval: TimeInterval = MRMotion.progressCap
    var diameter: CGFloat = MRLayout.sendButtonSize
    var lineWidth: CGFloat = 3
    @ViewBuilder var center: Center

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorSchemeContrast) private var contrast

    init(
        fraction: Double?, isStalled: Bool = false,
        sampleInterval: TimeInterval = MRMotion.progressCap,
        diameter: CGFloat = MRLayout.sendButtonSize, lineWidth: CGFloat = 3,
        @ViewBuilder center: () -> Center
    ) {
        self.fraction = fraction
        self.isStalled = isStalled
        self.sampleInterval = sampleInterval
        self.diameter = diameter
        self.lineWidth = lineWidth
        self.center = center()
    }

    /// The part of the arc that breathes when a layer stalls.
    private static var leadingEnd: Double { 0.06 }

    var body: some View {
        ZStack {
            if let fraction {
                Circle()
                    .stroke(trackStyle, lineWidth: lineWidth)
                arc(clamped(fraction))
            } else {
                ProgressView()
                    .progressViewStyle(.circular)
                    .controlSize(.small)
            }
            center
        }
        .frame(width: diameter, height: diameter)
        .accessibilityValue(spokenValue)
    }

    private var trackStyle: AnyShapeStyle {
        contrast == .increased ? AnyShapeStyle(.tertiary) : AnyShapeStyle(MRColor.track)
    }

    private var spokenValue: String {
        guard let fraction else { return "In progress" }
        return "\(Int((clamped(fraction) * 100).rounded())) percent"
    }

    private func clamped(_ value: Double) -> Double {
        value.isFinite ? min(max(value, 0), 1) : 0
    }

    @ViewBuilder
    private func arc(_ value: Double) -> some View {
        let breathes = isStalled && !reduceMotion && value > 0
        let solidEnd = breathes ? max(0, value - Self.leadingEnd) : value
        ZStack {
            segment(from: 0, to: solidEnd)
            if breathes {
                PhaseAnimator([MRMotion.breathOpacity.upperBound, MRMotion.breathOpacity.lowerBound])
                { opacity in
                    segment(from: solidEnd, to: value).opacity(opacity)
                } animation: { _ in
                    .easeInOut(duration: MRMotion.breathPeriod / 2)
                }
            }
        }
        .mrAnimation(.progress, value: value, sampleInterval: sampleInterval)
    }

    private func segment(from start: Double, to end: Double) -> some View {
        Circle()
            .trim(from: start, to: end)
            .stroke(.tint, style: StrokeStyle(lineWidth: lineWidth, lineCap: .round))
            .rotationEffect(.degrees(-90))
    }
}

extension MRProgressRing where Center == EmptyView {
    init(
        fraction: Double?, isStalled: Bool = false,
        sampleInterval: TimeInterval = MRMotion.progressCap,
        diameter: CGFloat = MRLayout.sendButtonSize, lineWidth: CGFloat = 3
    ) {
        self.init(
            fraction: fraction, isStalled: isStalled,
            sampleInterval: sampleInterval, diameter: diameter, lineWidth: lineWidth
        ) { EmptyView() }
    }
}

// MARK: The reply's ring

/// What the ring around Stop says about the reply in flight.
enum ReplyRingStage: Equatable, Sendable {
    /// The prompt is read in: the share read so far, over all its passes.
    case reading(Double)
    /// Tokens are written. There is no share to show, so the ring turns.
    case writing
    /// Stop was pressed and the engine is reaching its safe point.
    case stopping
}

/// How the ring around Stop moves, as a function of the time alone (owner,
/// 2026-12-09: "优雅的，和输出速度无关"). The ring holds one and feeds it the
/// stage and the stall flag as they change; it never sees a token.
///
/// - Reading: the share read, never less than the highest shown.
/// - Writing: an arc that turns once every `MRMotion.orbitPeriod`, at 2
///   tokens a second as at 8. A stalled layer brings it to rest over
///   `MRMotion.orbitGlide`, and it breathes there; when the layer ends it
///   picks up again from where it rests, over the same glide.
struct ReplyRingMotion: Equatable, Sendable {
    /// The share of the prompt the ring shows.
    private(set) var readShare: Double = 0
    /// The orbit, from the moment writing starts.
    private(set) var orbit: Orbit?

    struct Orbit: Equatable, Sendable {
        /// The turns made by `anchor`, and what the orbit does after it.
        private(set) var anchor: Date
        private(set) var turnsAtAnchor: Double = 0
        private(set) var isMoving: Bool
        /// Whether the motion after `anchor` starts or ends with a glide.
        private(set) var glides = false

        init(start: Date, isMoving: Bool) {
            anchor = start
            self.isMoving = isMoving
        }

        /// Whole and partial turns made by `date`.
        func turns(at date: Date) -> Double {
            let glide = MRMotion.orbitGlide
            let t = max(0, date.timeIntervalSince(anchor))
            let distance: Double
            switch (isMoving, glides) {
            case (true, false):
                distance = t
            case (true, true):
                // From rest to full pace, evenly, over the glide.
                distance = t < glide ? t * t / (2 * glide) : glide / 2 + (t - glide)
            case (false, _):
                // From full pace to rest, evenly, over the glide.
                distance = t < glide ? t - t * t / (2 * glide) : glide / 2
            }
            return turnsAtAnchor + distance / MRMotion.orbitPeriod
        }

        mutating func setMoving(_ moving: Bool, at date: Date) {
            guard moving != isMoving else { return }
            turnsAtAnchor = turns(at: date)
            anchor = date
            isMoving = moving
            glides = true
        }
    }

    mutating func update(_ stage: ReplyRingStage, isStalled: Bool, at date: Date) {
        switch stage {
        case .reading(let share):
            // A reply after one that wrote starts the ring again.
            if orbit != nil {
                orbit = nil
                readShare = 0
            }
            if share.isFinite { readShare = max(readShare, min(max(share, 0), 1)) }
        case .writing:
            if orbit == nil {
                readShare = 1
                orbit = Orbit(start: date, isMoving: !isStalled)
            } else {
                orbit?.setMoving(!isStalled, at: date)
            }
        case .stopping:
            break
        }
    }

    /// The orbit's turns at `date`; nil before writing starts.
    func turns(at date: Date) -> Double? { orbit?.turns(at: date) }
}

/// The ring around Stop while a reply is in flight, and on a chat's row while
/// it writes. Reading fills a determinate ring as the prompt is read; writing
/// is an arc with a fading tail that turns at one calm pace
/// (`ReplyRingMotion`); Stopping is the system spinner. Under Reduce Motion
/// writing is a still, whole ring, dimmed while a layer stalls.
struct MRReplyRing: View {
    let stage: ReplyRingStage
    var isStalled = false
    var diameter: CGFloat = MRLayout.sendButtonSize
    var lineWidth: CGFloat = 2.5

    @State private var motion = ReplyRingMotion()
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorSchemeContrast) private var contrast

    /// The orbit's arc, as a share of the circle.
    static let arcLength = 0.3

    init(
        stage: ReplyRingStage, isStalled: Bool = false,
        diameter: CGFloat = MRLayout.sendButtonSize, lineWidth: CGFloat = 2.5
    ) {
        self.stage = stage
        self.isStalled = isStalled
        self.diameter = diameter
        self.lineWidth = lineWidth
        // The first frame already shows the stage it is given.
        var motion = ReplyRingMotion()
        motion.update(stage, isStalled: isStalled, at: Date())
        _motion = State(initialValue: motion)
    }

    var body: some View {
        ZStack {
            switch stage {
            case .reading:
                MRProgressRing(
                    fraction: motion.readShare, isStalled: isStalled, diameter: diameter,
                    lineWidth: lineWidth
                )
                .transition(.opacity)
            case .writing:
                orbit.transition(.opacity)
            case .stopping:
                ProgressView()
                    .progressViewStyle(.circular)
                    .controlSize(.small)
                    .transition(.opacity)
            }
        }
        .frame(width: diameter, height: diameter)
        .animation(MRMotion.animation(.quick, reduceMotion: reduceMotion), value: kind)
        .onChange(of: stage) { _, new in motion.update(new, isStalled: isStalled, at: Date()) }
        .onChange(of: isStalled) { _, stalled in
            motion.update(stage, isStalled: stalled, at: Date())
        }
        .accessibilityValue(spokenValue)
    }

    /// Which of the three the ring is: a change of kind cross-fades, a new
    /// share does not.
    private var kind: Int {
        switch stage {
        case .reading: 0
        case .writing: 1
        case .stopping: 2
        }
    }

    private var spokenValue: String {
        switch stage {
        case .reading: "\(Int((motion.readShare * 100).rounded())) percent"
        case .writing: "Writing"
        case .stopping: "In progress"
        }
    }

    private var trackStyle: AnyShapeStyle {
        contrast == .increased ? AnyShapeStyle(.tertiary) : AnyShapeStyle(MRColor.track)
    }

    @ViewBuilder private var orbit: some View {
        if reduceMotion {
            Circle()
                .stroke(.tint, lineWidth: lineWidth)
                .opacity(isStalled ? MRMotion.breathOpacity.lowerBound : 1)
        } else if isStalled {
            PhaseAnimator([MRMotion.breathOpacity.upperBound, MRMotion.breathOpacity.lowerBound]) {
                opacity in
                turning(arcOpacity: opacity)
            } animation: { _ in
                .easeInOut(duration: MRMotion.breathPeriod / 2)
            }
        } else {
            turning(arcOpacity: 1)
        }
    }

    /// The track, and the arc at the angle the motion gives for each frame.
    /// The angle comes from the clock, not from an animation, so nothing
    /// else in the composer is carried along by it.
    private func turning(arcOpacity: Double) -> some View {
        TimelineView(.animation(minimumInterval: 1.0 / 60)) { context in
            let turns = motion.turns(at: context.date) ?? 0
            ZStack {
                Circle().stroke(trackStyle, lineWidth: lineWidth)
                arc
                    .opacity(arcOpacity)
                    .rotationEffect(.degrees(turns * 360 - 90))
            }
        }
    }

    /// The arc from its tail to its head, the tail fading out; solid under
    /// Increase Contrast.
    private var arc: some View {
        Circle()
            .trim(from: 0, to: Self.arcLength)
            .stroke(.tint, style: StrokeStyle(lineWidth: lineWidth, lineCap: .round))
            .mask {
                // Wider than the circle by the stroke: a mask of the
                // circle's own square cuts the stroke's outer half flat
                // where the circle touches it, a quarter turn from the
                // tail and so just behind the head.
                Group {
                    if contrast == .increased {
                        Rectangle()
                    } else {
                        AngularGradient(
                            stops: [
                                .init(color: .clear, location: 0),
                                .init(color: .black, location: Self.arcLength),
                                .init(color: .black, location: Self.arcLength + 0.06),
                                .init(color: .clear, location: 0.94),
                            ], center: .center)
                    }
                }
                .padding(-lineWidth)
            }
    }
}

// MARK: The Instruments button

/// How the bar's Instruments button moves while a reply is written (owner,
/// 2026-12-10, and his choice of 2026-12-11): the symbol and a glow of the
/// hues behind it breathe together, and the hues turn. A function of the
/// time alone, as the ring around Stop is (`ReplyRingMotion`): it never sees
/// a token.
enum InstrumentsButtonMotion {
    enum Mode: Equatable, Sendable {
        /// The plain symbol: no reply is written.
        case still
        /// Breathing and turning, with the clock.
        case breathing
        /// Coloured and not moving, under Reduce Motion.
        case held
    }

    static func mode(isWriting: Bool, reduceMotion: Bool) -> Mode {
        guard isWriting else { return .still }
        return reduceMotion ? .held : .breathing
    }

    /// One frame: how far the hues have turned (0 up to 1), the glow's
    /// opacity and size, and the symbol's size.
    struct Frame: Equatable, Sendable {
        var turn: Double
        var glow: Double
        /// The glow against its own diameter (`MRInstrumentsSymbol.glowDiameter`).
        var glowScale: Double
        /// The symbol against its own size.
        var glyphScale: Double
    }

    /// The frame `elapsed` seconds after the reply started. A breath starts
    /// at its low end, so the button comes in softly: the symbol at its own
    /// size, the glow faint and small.
    static func frame(at elapsed: TimeInterval) -> Frame {
        let t = max(0, elapsed)
        let phase = (t / MRMotion.instrumentsBreathPeriod).truncatingRemainder(dividingBy: 1)
        let turn = (t / MRMotion.instrumentsHuePeriod).truncatingRemainder(dividingBy: 1)
        return frame(turn: turn, lift: (1 - cos(2 * .pi * phase)) / 2)
    }

    /// Under Reduce Motion: the hues where they start, the glow halfway,
    /// the symbol at its own size.
    static let heldFrame = Frame(
        turn: 0, glow: blend(MRMotion.instrumentsBreathGlow, 0.5),
        glowScale: blend(MRMotion.instrumentsBreathGlowScale, 0.5), glyphScale: 1)

    /// The frame `lift` of the way through a breath (0 low, 1 full).
    private static func frame(turn: Double, lift: Double) -> Frame {
        Frame(
            turn: turn,
            glow: blend(MRMotion.instrumentsBreathGlow, lift),
            glowScale: blend(MRMotion.instrumentsBreathGlowScale, lift),
            glyphScale: blend(MRMotion.instrumentsBreathScale, lift))
    }

    private static func blend(_ range: ClosedRange<Double>, _ amount: Double) -> Double {
        range.lowerBound + (range.upperBound - range.lowerBound) * amount
    }
}

/// The symbol of the bar's Instruments button (`gauge.with.needle`). While a
/// reply is written it takes the hues of `MRColor.instrumentsBreath` and
/// breathes with a glow of them behind it.
///
/// `isWriting` is the one input that changes, once when a reply starts and
/// once when it ends. The frames come from a clock inside this view, and
/// they move it by scale and opacity alone, which take no room: the bar
/// around it and the transcript are not laid out or redrawn with them.
struct MRInstrumentsSymbol: View {
    let isWriting: Bool

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorSchemeContrast) private var contrast
    /// When the breath began: the reply's start, or this view's first frame.
    @State private var start = Date()

    /// The glow's circle, before its blur and its breath.
    static let glowDiameter: CGFloat = 24
    static let glowBlur: CGFloat = 6

    var body: some View {
        Group {
            switch InstrumentsButtonMotion.mode(isWriting: isWriting, reduceMotion: reduceMotion) {
            case .still:
                symbol
            case .held:
                coloured(InstrumentsButtonMotion.heldFrame)
            case .breathing:
                TimelineView(
                    .animation(minimumInterval: MRMotion.instrumentsBreathFrameInterval)
                ) { context in
                    coloured(
                        InstrumentsButtonMotion.frame(
                            at: context.date.timeIntervalSince(start)))
                }
            }
        }
        .onChange(of: isWriting) { _, writing in
            if writing { start = Date() }
        }
    }

    private var symbol: some View {
        Image(systemName: "gauge.with.needle")
    }

    /// The hues as a gradient around the centre, turned by `turn`.
    private func hues(_ turn: Double) -> AngularGradient {
        let colours = MRColor.instrumentsBreath
        return AngularGradient(
            colors: colours + colours.prefix(1), center: .center,
            angle: .degrees(turn * 360))
    }

    /// Under Increase Contrast the symbol keeps the label colour, and the
    /// glow alone carries the hues.
    private func coloured(_ frame: InstrumentsButtonMotion.Frame) -> some View {
        symbol
            .foregroundStyle(
                contrast == .increased ? AnyShapeStyle(.primary) : AnyShapeStyle(hues(frame.turn)))
            .scaleEffect(frame.glyphScale)
            .background {
                Circle()
                    .fill(hues(frame.turn))
                    .frame(width: Self.glowDiameter, height: Self.glowDiameter)
                    .scaleEffect(frame.glowScale)
                    .blur(radius: Self.glowBlur)
                    .opacity(frame.glow)
                    .allowsHitTesting(false)
                    .accessibilityHidden(true)
            }
    }
}

/// A determinate bar: the system linear progress view in the accent,
/// advancing with `MRMotion.progress` at each sample and stepping under
/// Reduce Motion. The system speaks its value in percent.
struct MRLinearProgress: View {
    let fraction: Double
    var sampleInterval: TimeInterval = MRMotion.progressCap
    /// What VoiceOver calls the bar ("Download").
    var label: String

    init(_ label: String, fraction: Double, sampleInterval: TimeInterval = MRMotion.progressCap) {
        self.label = label
        self.fraction = fraction
        self.sampleInterval = sampleInterval
    }

    var body: some View {
        ProgressView(value: fraction.isFinite ? min(max(fraction, 0), 1) : 0)
            .progressViewStyle(.linear)
            .mrAnimation(.progress, value: fraction, sampleInterval: sampleInterval)
            .accessibilityLabel(label)
    }
}

// MARK: Figures

/// The one large figure a screen may have: the dial's value, a download's
/// progress. Display type with tabular digits, and an optional secondary
/// detail beside it ("of 517 GB").
///
/// Between two real samples the figure rolls (`numericText`); inside
/// Instruments (`rolls: false`) and under Reduce Motion it swaps. It is one
/// VoiceOver element whose value is the figure in words.
struct MRDisplayFigure: View {
    /// What VoiceOver calls the figure ("Memory", "Downloaded").
    let label: String
    let value: String
    /// The number behind `value`, which drives the roll.
    var numericValue: Double
    var detail: String?
    var rolls = true
    /// Draws the figure in red, for a value out of range. The text that goes
    /// with it says why.
    var isOutOfRange = false
    /// The value in words for VoiceOver, when `value` abbreviates.
    var spokenValue: String?

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.dynamicTypeSize) private var typeSize

    init(
        label: String, value: String, numericValue: Double, detail: String? = nil,
        rolls: Bool = true, isOutOfRange: Bool = false, spokenValue: String? = nil
    ) {
        self.label = label
        self.value = value
        self.numericValue = numericValue
        self.detail = detail
        self.rolls = rolls
        self.isOutOfRange = isOutOfRange
        self.spokenValue = spokenValue
    }

    var body: some View {
        let layout =
            typeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: MRSpace.s0))
            : AnyLayout(HStackLayout(alignment: .firstTextBaseline, spacing: MRSpace.s2))
        layout {
            Text(value)
                .mrTextStyle(.display)
                .foregroundStyle(isOutOfRange ? AnyShapeStyle(MRColor.failure) : AnyShapeStyle(.primary))
                .lineLimit(1)
                .minimumScaleFactor(0.5)
                .contentTransition(
                    MRMotion.figureTransition(
                        value: numericValue, rolls: rolls, reduceMotion: reduceMotion))
                .animation(rolls ? MRMotion.animation(.quick, reduceMotion: reduceMotion) : nil, value: numericValue)
            if let detail {
                Text(detail)
                    .font(MRTextStyle.body.font.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .minimumScaleFactor(0.5)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(label)
        .accessibilityValue(spokenValue ?? [value, detail].compactMap { $0 }.joined(separator: " "))
    }
}

// MARK: Gauges

/// A trace without axes for an Instruments gauge, drawn with Swift Charts. It extends
/// by one sample at a time with `MRMotion.progress`.
struct MRSparkline: View {
    let samples: [Double]
    var color: Color = MRColor.seriesLayers

    var body: some View {
        Chart(Array(samples.enumerated()), id: \.offset) { item in
            LineMark(x: .value("Sample", item.offset), y: .value("Value", item.element))
                .interpolationMethod(.monotone)
                .lineStyle(StrokeStyle(lineWidth: 1.5, lineCap: .round, lineJoin: .round))
                .foregroundStyle(color)
        }
        .chartXAxis(.hidden)
        .chartYAxis(.hidden)
        .chartLegend(.hidden)
        .chartYScale(domain: .automatic(includesZero: true))
        .mrAnimation(.progress, value: samples.count)
        .accessibilityHidden(true)
    }
}


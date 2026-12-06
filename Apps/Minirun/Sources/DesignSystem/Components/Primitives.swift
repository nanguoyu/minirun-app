import SwiftUI

#if canImport(AppKit)
    import AppKit
#endif
#if canImport(UIKit)
    import UIKit
#endif

// MARK: - Hatching

/// 45° hatching, used for exactly two things: unrequested memory to the right
/// of the dial's thumb, and the refusal zone to its left.
///
/// Under Increase Contrast it stops being a pattern and becomes a flat wash, so
/// the boundary between "asked for" and "not asked for" survives a display that
/// eats thin lines.
struct Hatch: View {
    var color: Color
    var spacing: CGFloat = 5
    var lineWidth: CGFloat = 1.5

    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        GeometryReader { geometry in
            if contrast == .increased {
                color.opacity(0.30)
            } else {
                Path { path in
                    let width = geometry.size.width
                    let height = geometry.size.height
                    var x = -height
                    while x < width {
                        path.move(to: CGPoint(x: x, y: height))
                        path.addLine(to: CGPoint(x: x + height, y: 0))
                        x += spacing
                    }
                }
                .stroke(color.opacity(0.55), lineWidth: lineWidth)
            }
        }
        .clipped()
        .allowsHitTesting(false)
    }
}

// MARK: - Numbers with provenance

/// A quantity, rendered in the type that says whether it has been checked.
///
/// This is invariant 3 of the product made into a view: mono means the number
/// came from files, italic means it came from metadata and nobody has looked at
/// the bytes yet. No screen may print a size without going through here.
struct ValueText: View {
    enum Provenance {
        /// Checked against files. Mono, tabular.
        case measured
        /// From an index or a manifest. Italic, never mono.
        case declared
        /// A projection. Mono size, secondary colour, `≈` prefix.
        case projected
    }

    let text: String
    var provenance: Provenance = .measured
    var font: Font?
    var color: Color?

    var body: some View {
        Group {
            switch provenance {
            case .measured:
                Text(text)
                    .font(font ?? MRType.metric)
                    .foregroundStyle(color ?? MRColor.primary)
            case .declared:
                Text(text)
                    .font(font ?? MRType.declared)
                    .foregroundStyle(color ?? MRColor.secondary)
            case .projected:
                Text("≈ \(text)")
                    .font(font ?? MRType.metric)
                    .foregroundStyle(color ?? MRColor.secondary)
            }
        }
        .accessibilityLabel(accessibilityText)
    }

    private var accessibilityText: String {
        switch provenance {
        case .measured: return text
        case .declared: return "\(text), declared, not yet checked against files"
        case .projected: return "approximately \(text), a projection"
        }
    }
}

// MARK: - Readouts

/// A big number with a label, a unit and a note about where it came from.
struct MetricReadout: View {
    let label: String
    let value: String
    var unit: String?
    var provenance: String?
    var valueColor: Color = MRColor.primary
    var spokenValue: String?

    var body: some View {
        VStack(alignment: .leading, spacing: MRSpace.s1) {
            Text(label).mrLabel()
            HStack(alignment: .firstTextBaseline, spacing: MRSpace.s2) {
                Text(value)
                    .font(MRType.readout)
                    .foregroundStyle(valueColor)
                    // One line, always. In the iPad's inspector column
                    // `0:23 / token` broke after the slash and read as two
                    // readouts; where a pair does not fit side by side its
                    // container stacks it (`InstrumentPanelView.rateAndBytes`).
                    .lineLimit(1)
                    // Telemetry numerals never animate their value: an animated
                    // number misrepresents when it was measured.
                    .animation(nil, value: value)
                if let unit {
                    Text(unit)
                        .font(MRType.caption)
                        .foregroundStyle(MRColor.tertiary)
                }
            }
            if let provenance {
                Text(provenance)
                    .font(MRType.micro)
                    .foregroundStyle(MRColor.tertiary)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(label)
        .accessibilityValue(spokenValue ?? "\(value) \(unit ?? "")")
    }
}

/// One line of a detail table: name on the left, value on the right.
struct MetricRow: View {
    let label: String
    let value: String
    var provenance: ValueText.Provenance = .measured
    var valueColor: Color?
    var detail: String?

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: MRSpace.s3) {
            // A label wraps rather than truncating: at the inspector's narrow width
            // this row was rendering "increased memory li…" beside "1.56 T…",
            // which is two facts turned into two ellipses. A value that does
            // not fit loses its middle instead, so its ends — the magnitude and
            // the unit, or the volume and the leaf directory — survive.
            //
            // `lineLimit` and never `fixedSize`. A `Text` free to grow
            // vertically inside an `HStack` reports its height at the narrowest
            // width the row could ever offer — one word per line — and that
            // number becomes the minimum height of the column, of the split
            // view and of the window. The window cannot honour it, SwiftUI
            // centres the oversized content, and every column loses its top and
            // bottom. That is the bug that once hid the entire sidebar, and
            // this row reintroduced it for one build.
            Text(label)
                .font(MRType.caption)
                .foregroundStyle(MRColor.secondary)
                .lineLimit(2)
            Spacer(minLength: MRSpace.s2)
            VStack(alignment: .trailing, spacing: 1) {
                ValueText(text: value, provenance: provenance, color: valueColor)
                    .lineLimit(1)
                    .truncationMode(.middle)
                if let detail {
                    Text(detail)
                        .font(MRType.micro)
                        .foregroundStyle(MRColor.tertiary)
                        .multilineTextAlignment(.trailing)
                        .lineLimit(2)
                }
            }
        }
        .accessibilityElement(children: .combine)
    }
}

// MARK: - Numeric entry

/// A whole number, typed.
///
/// Digits only while typing, and the value is committed clamped into `range`
/// when the field loses focus or Return is pressed — a half-typed "1" on the
/// way to "16" must not become the stated value, and an out-of-range entry must
/// not become one either. Focusing the field selects what is in it, so typing
/// replaces the number instead of appending to it.
///
/// The clamp here is a text-entry rule, not the product's budget rule: this is
/// a control whose own range is a runner capability, so a number outside it was
/// never expressible rather than refused after the fact.
struct IntegerField: View {
    @Binding var value: Int
    let range: ClosedRange<Int>
    var accessibilityLabel: String
    /// Nil sizes the field to hold the range's widest value whole.
    var width: CGFloat? = nil

    @State private var text: String
    @FocusState private var focused: Bool

    /// The text starts as the value, so the first frame already shows it.
    init(
        value: Binding<Int>, range: ClosedRange<Int>, accessibilityLabel: String,
        width: CGFloat? = nil
    ) {
        _value = value
        self.range = range
        self.accessibilityLabel = accessibilityLabel
        self.width = width
        _text = State(initialValue: String(value.wrappedValue))
    }

    var body: some View {
        TextField("", text: $text)
            .textFieldStyle(.plain)
            .font(MRType.metric)
            .multilineTextAlignment(.trailing)
            .padding(.horizontal, MRSpace.s2)
            .padding(.vertical, MRSpace.s1)
            .frame(width: width ?? Self.fittingWidth(for: range))
            .frame(minHeight: MRAccessibility.interactiveDimension(24, onIOS: isIOS))
            .mrCard(MRColor.raised, radius: MRRadius.control)
            .focused($focused)
            #if os(iOS)
                .keyboardType(.numberPad)
            #endif
            .onSubmit { commit() }
            .onAppear { text = String(value) }
            .onChange(of: value) { _, newValue in
                if !focused { text = String(newValue) }
            }
            .onChange(of: text) { _, newText in
                let digits = newText.filter(\.isNumber)
                if digits != newText { text = digits }
            }
            .onChange(of: focused) { _, isFocused in
                if isFocused {
                    selectAll()
                } else {
                    commit()
                }
            }
            .accessibilityLabel(accessibilityLabel)
            .accessibilityValue("\(value)")
    }

    private var isIOS: Bool {
        #if os(iOS)
            return true
        #else
            return false
        #endif
    }

    /// The narrowest field that shows every value of `range` whole: one
    /// monospaced digit advance per digit of its widest value, the horizontal
    /// padding, and a cursor's width; never narrower than the 72 pt the
    /// short ranges have always had.
    static func fittingWidth(for range: ClosedRange<Int>) -> CGFloat {
        let digits = max(
            String(range.upperBound).count, String(range.lowerBound).count)
        let content = CGFloat(digits) * digitAdvance + 2 * MRSpace.s2 + 4
        return max(72, content.rounded(.up))
    }

    /// The advance of one digit in ``MRType/metric`` at the current text size.
    static var digitAdvance: CGFloat {
        #if os(macOS)
            let size = NSFont.preferredFont(forTextStyle: .subheadline).pointSize
            let font = NSFont.monospacedSystemFont(ofSize: size, weight: .regular)
            return ("0" as NSString).size(withAttributes: [.font: font]).width
        #else
            let size = UIFont.preferredFont(forTextStyle: .subheadline).pointSize
            let font = UIFont.monospacedSystemFont(ofSize: size, weight: .regular)
            return ("0" as NSString).size(withAttributes: [.font: font]).width
        #endif
    }

    /// An empty or unparsable field restores the last committed value rather
    /// than inventing a zero.
    static func committed(_ text: String, in range: ClosedRange<Int>, current: Int) -> Int {
        guard let typed = Int(text) else { return current }
        return min(range.upperBound, max(range.lowerBound, typed))
    }

    private func commit() {
        let committed = Self.committed(text, in: range, current: value)
        value = committed
        text = String(committed)
    }

    private func selectAll() {
        #if os(macOS)
            DispatchQueue.main.async {
                NSApp?.sendAction(#selector(NSText.selectAll(_:)), to: nil, from: nil)
            }
        #elseif canImport(UIKit)
            DispatchQueue.main.async {
                UIApplication.shared.sendAction(
                    #selector(UIResponder.selectAll(_:)), to: nil, from: nil, for: nil)
            }
        #endif
    }
}

// MARK: - Chips

struct StatusChip: View {
    enum Tone: Equatable { case neutral, ok, caution, refuse, verify

        var color: Color {
            switch self {
            case .neutral: return MRColor.tertiary
            case .ok: return MRColor.ok
            case .caution: return MRColor.caution
            case .refuse: return MRColor.refuse
            case .verify: return MRColor.verify
            }
        }
    }

    let text: String
    var tone: Tone = .neutral
    var systemImage: String?

    var body: some View {
        HStack(spacing: MRSpace.s1) {
            if let systemImage {
                Image(systemName: systemImage).imageScale(.small)
            }
            // A chip is one line. `Byte counts balanced` wrapped inside its
            // capsule at the iPad inspector's width.
            Text(text)
                .font(MRType.micro)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
        }
        .padding(.horizontal, MRSpace.s2)
        .padding(.vertical, MRSpace.s1)
        .foregroundStyle(tone.color)
        .background(
            Capsule().fill(tone.color.opacity(0.12))
        )
        .overlay(Capsule().strokeBorder(tone.color.opacity(0.35), lineWidth: 1))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(text)
    }
}

/// Product-wide accessibility semantics that can be checked without rendering
/// a platform view hierarchy.
enum MRAccessibility {
    /// Apple's minimum comfortable touch target. Visual glyphs stay compact;
    /// only the invisible interactive frame grows on iOS.
    static let minimumIOSTouchTarget: CGFloat = 44

    static func interactiveDimension(_ proposed: CGFloat, onIOS: Bool) -> CGFloat {
        onIOS ? max(minimumIOSTouchTarget, proposed) : proposed
    }

    static func helpLabel(subject: String) -> String {
        let subject = subject.trimmingCharacters(in: .whitespacesAndNewlines)
        return subject.isEmpty ? "More information" : "About \(subject)"
    }

    /// Legacy call sites still receive a contextual label instead of the old
    /// indistinguishable “more about this”. New call sites should name their
    /// short subject explicitly.
    static func inferredHelpLabel(from explanation: String) -> String {
        let trimmed = explanation.trimmingCharacters(in: .whitespacesAndNewlines)
        let clause = String(trimmed.prefix { !".?!".contains($0) })
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return clause.isEmpty ? "More information" : "More information: \(clause)"
    }
}

extension View {
    /// Preserve compact Mac controls while making the same control comfortably
    /// tappable on iPhone and iPad.
    @ViewBuilder
    func mrMinimumTouchTarget() -> some View {
        #if os(iOS)
            self
                .frame(
                    minWidth: MRAccessibility.minimumIOSTouchTarget,
                    minHeight: MRAccessibility.minimumIOSTouchTarget)
                .contentShape(Rectangle())
        #else
            self
        #endif
    }
}

/// The product's accounting claim, as an 8 pt dot.
///
/// Missing evidence is neutral, never green. Green means the identities the
/// accepted run was required to report are present and balanced; red names the
/// failed identity.
struct BalanceDot: View {
    let status: MetricEvidenceStatus

    init(status: MetricEvidenceStatus) {
        self.status = status
    }

    /// Other product surfaces already have a genuine boolean result. Keep
    /// their call sites concise without treating an absent instrument sample
    /// as `true`.
    init(balanced: Bool, failingIdentity: String? = nil) {
        status = balanced
            ? .valid
            : .failed(failingIdentity ?? "An accounting identity does not hold.")
    }

    var body: some View {
        Circle()
            .fill(color)
            .frame(width: 8, height: 8)
            .help(helpText)
            .accessibilityLabel("byte accounting")
            .accessibilityValue(accessibilityValue)
    }

    private var color: Color {
        MetricEvidencePresentation.tone(for: status).color
    }

    private var helpText: String {
        switch status {
        case .notReported: return "Byte counts pending — they settle at a pass boundary."
        case .valid: return "The reported byte counts balance."
        case .failed(let identity): return identity
        }
    }

    private var accessibilityValue: String {
        MetricEvidencePresentation.accessibilityValue(for: status)
    }
}

/// One mapping from evidence to product language and tone. Missing evidence is
/// neutral by construction; only `.valid` can produce the green success tone.
enum MetricEvidencePresentation {
    static func tone(for status: MetricEvidenceStatus) -> StatusChip.Tone {
        switch status {
        case .notReported: return .neutral
        case .valid: return .ok
        case .failed: return .refuse
        }
    }

    static func accessibilityValue(for status: MetricEvidenceStatus) -> String {
        switch status {
        case .notReported: return "not reported"
        case .valid: return "balanced"
        case .failed(let identity): return "not balanced: \(identity)"
        }
    }
}

/// The same tri-state accounting result as `BalanceDot`, but with enough text
/// to be understood without hover. The full instrument panel uses this form;
/// the dot remains available only for genuinely space-constrained surfaces.
struct AccountingStatusChip: View {
    let status: MetricEvidenceStatus

    var body: some View {
        StatusChip(text: title, tone: tone, systemImage: systemImage)
            .help(detail)
            .accessibilityValue(MetricEvidencePresentation.accessibilityValue(for: status))
            .accessibilityHint(detail)
    }

    /// `Accounting waiting` was the ledger talking to itself: it named an
    /// internal bookkeeping state rather than the thing on screen. What is
    /// waiting is the byte counts, and they are waiting because they settle at
    /// a pass boundary — which is what the ⓘ beside this chip now says in full.
    var title: String {
        switch status {
        case .notReported: return "Byte counts pending"
        case .valid: return "Byte counts balanced"
        case .failed: return "Byte counts mismatch"
        }
    }

    private var tone: StatusChip.Tone {
        MetricEvidencePresentation.tone(for: status)
    }

    private var systemImage: String {
        switch status {
        case .notReported: return "clock"
        case .valid: return "checkmark.circle.fill"
        case .failed: return "exclamationmark.triangle.fill"
        }
    }

    private var detail: String {
        switch status {
        case .notReported:
            return "Byte counts settle at a pass boundary. This run has not completed one yet."
        case .valid:
            return "Every byte reported by this run is counted exactly once."
        case .failed(let identity):
            return "The reported byte counts do not add up: \(identity)"
        }
    }
}

// MARK: - Digests

/// Mono, truncating in the middle, copyable. Reproducibility is a first-class
/// user-visible output here, not a debug affordance.
struct DigestLabel: View {
    let digest: String
    var label: String?
    var showsCopyButton = true

    @State private var copied = false

    var body: some View {
        HStack(spacing: MRSpace.s2) {
            if let label {
                Text(label).mrLabel()
            }
            Text(MRFormat.shortDigest(digest))
                .font(MRType.micro)
                .foregroundStyle(MRColor.secondary)
                .textSelection(.enabled)
                .lineLimit(1)
                .truncationMode(.middle)
            if showsCopyButton {
                Button {
                    copy(digest)
                } label: {
                    Image(systemName: copied ? "checkmark" : "doc.on.doc")
                        .imageScale(.small)
                }
                .buttonStyle(.plain)
                .mrMinimumTouchTarget()
                .foregroundStyle(MRColor.tertiary)
                .help("Copy the full digest")
                .accessibilityLabel("Copy the full digest")
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(label ?? "digest")
        .accessibilityValue(spelled(digest))
    }

    private func copy(_ text: String) {
        #if canImport(AppKit)
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(text, forType: .string)
        #elseif canImport(UIKit)
            UIPasteboard.general.string = text
        #endif
        copied = true
        Task {
            try? await Task.sleep(for: .seconds(2))
            copied = false
        }
    }

    /// VoiceOver reads a 64-character hex string as a word salad; the first
    /// eight characters, spelled, are what a person actually compares.
    private func spelled(_ hex: String) -> String {
        "starts \(hex.prefix(8).map(String.init).joined(separator: " ")), "
            + "\(hex.count) hexadecimal characters"
    }
}

// MARK: - Layout

/// A row of chips that wraps instead of cramming.
///
/// `HStack` has exactly two answers when its children do not fit: squeeze them
/// until the words hyphenate mid-syllable, or clip. Both shipped in this app —
/// "WORK-ING" in the dial's legend was the visible one. A wrapping layout has a
/// third answer, which is the correct one: put the chip that does not fit on the
/// next line at its natural size.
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
                let size = subviews[index].sizeThatFits(.unspecified)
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
            let size = subviews[index].sizeThatFits(.unspecified)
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
}

/// Figures that belong to one reading, each its own element.
///
/// A row of three numbers used to be one string glued with middle dots, which
/// left the reader to work out where one figure ended and the next began, and
/// broke a figure in half when the column was narrow. Each figure is now its
/// own text at its natural width, separated by space, and the one that does not
/// fit moves to the next line whole. Font and colour come from the caller.
struct FigureRow: View {
    let figures: [String]
    var spacing: CGFloat = MRSpace.s4

    var body: some View {
        FlowRow(spacing: spacing, lineSpacing: MRSpace.s0) {
            ForEach(Array(figures.enumerated()), id: \.offset) { _, figure in
                Text(figure).lineLimit(1)
            }
        }
    }
}

// MARK: - Explanations that do not shout

/// An ⓘ that holds a paragraph.
///
/// This product has a lot to explain and every sentence of it used to be
/// printed on the screen, which turned the settings panel into a manual nobody
/// read. The rule now: a section gets at most one short caption, and everything
/// else that is worth saying goes behind one of these. The text is still there,
/// still verbatim, still one tap away — it is simply not in the way.
struct HelpTip: View {
    let text: String
    let accessibilityLabel: String
    @State private var showing = false

    init(_ text: String, accessibilityLabel: String? = nil) {
        self.text = text
        self.accessibilityLabel = accessibilityLabel
            ?? MRAccessibility.inferredHelpLabel(from: text)
    }

    var body: some View {
        Button {
            showing.toggle()
        } label: {
            Image(systemName: "info.circle")
                .imageScale(.small)
                .foregroundStyle(MRColor.tertiary)
        }
        .buttonStyle(.plain)
        .mrMinimumTouchTarget()
        .help(text)
        .accessibilityLabel(accessibilityLabel)
        .accessibilityHint(text)
        .popover(isPresented: $showing, arrowEdge: .bottom) {
            Text(text)
                .font(MRType.caption)
                .foregroundStyle(MRColor.primary)
                .fixedSize(horizontal: false, vertical: true)
                .padding(MRSpace.s4)
                .frame(width: 300)
        }
    }
}

// MARK: - Section furniture

struct SectionHeader: View {
    let title: String
    var trailing: String?

    var body: some View {
        HStack(alignment: .firstTextBaseline) {
            Text(title).mrLabel(MRColor.secondary)
            Spacer()
            if let trailing {
                Text(trailing)
                    .font(MRType.micro)
                    .foregroundStyle(MRColor.tertiary)
            }
        }
        .accessibilityAddTraits(.isHeader)
    }
}

/// A card that carries a whole instrument or a whole message. One surface
/// treatment in this product: a fill and a hairline.
struct Panel<Content: View>: View {
    var title: String?
    var trailing: AnyView?
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: MRSpace.s3) {
            if title != nil || trailing != nil {
                HStack(alignment: .firstTextBaseline) {
                    if let title {
                        Text(title)
                            .mrLabel(MRColor.secondary)
                            .accessibilityAddTraits(.isHeader)
                    }
                    Spacer()
                    if let trailing { trailing }
                }
            }
            content
        }
        .padding(MRSpace.s4)
        .frame(maxWidth: .infinity, alignment: .leading)
        .mrCard()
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
            attributed[range].swiftUI.font = Font.system(.subheadline, design: .monospaced)
            attributed[range].swiftUI.backgroundColor = MRColor.hairline.opacity(0.55)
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

/// A model answer, drawn as the Markdown it is written in.
///
/// The bubble used to print the source: `The capital of Austria is **Vienna**`
/// reached the reader with its asterisks on. Only assistant turns come through
/// here — a person's own message is shown exactly as they typed it, because
/// their asterisks are theirs.
struct AnswerText: View {
    let source: String
    /// Drawn immediately after the last block, so a streaming caret sits where
    /// the next character will land rather than at the end of the first line.
    var caret: Text?

    var body: some View {
        let blocks = MRAnswerMarkdown.blocks(in: source)
        VStack(alignment: .leading, spacing: MRSpace.s2) {
            ForEach(Array(blocks.enumerated()), id: \.offset) { index, block in
                view(for: block, isLast: index == blocks.count - 1)
            }
            // A caret with nothing in front of it still has to be visible, or
            // the first moments of a turn look like a turn that never started.
            if blocks.isEmpty, let caret {
                caret.font(MRType.body)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder private func view(for block: MRAnswerMarkdown.Block, isLast: Bool) -> some View {
        let trailing = isLast ? caret : nil
        switch block.kind {
        case .paragraph:
            inlineText(block.text, trailing: trailing)
        case .heading:
            inlineText(block.text, trailing: trailing)
                .font(MRType.headline)
        case .bullet:
            marker("•", block: block, trailing: trailing)
        case .ordered(let number):
            marker("\(number).", block: block, trailing: trailing)
        case .quote:
            inlineText(block.text, trailing: trailing)
                .foregroundStyle(MRColor.secondary)
                .padding(.leading, MRSpace.s3)
                .overlay(alignment: .leading) {
                    Rectangle().fill(MRColor.hairline).frame(width: 2)
                }
        case .code(let language):
            VStack(alignment: .leading, spacing: MRSpace.s1) {
                if let language {
                    Text(language).mrLabel()
                }
                (Text(block.text) + (trailing ?? Text(verbatim: "")))
                    .font(MRType.path)
                    .foregroundStyle(MRColor.primary)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(MRSpace.s3)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                MRColor.hairline.opacity(0.45),
                in: RoundedRectangle(cornerRadius: MRRadius.control, style: .continuous))
        }
    }

    private func inlineText(_ text: String, trailing: Text?) -> some View {
        (Text(MRAnswerMarkdown.inline(text)) + (trailing ?? Text(verbatim: "")))
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func marker(
        _ symbol: String, block: MRAnswerMarkdown.Block, trailing: Text?
    ) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: MRSpace.s2) {
            Text(symbol)
                .foregroundStyle(MRColor.secondary)
                .monospacedDigit()
            inlineText(block.text, trailing: trailing)
        }
        .padding(.leading, CGFloat(block.indent) * MRSpace.s4)
    }
}

/// A switch drawn the same on both platforms: the App's accent track when on,
/// the empty-track colour when off, so the two states read apart in either
/// appearance and in any window state.
struct MRSwitchToggleStyle: ToggleStyle {
    /// What a screen reader calls the switch.
    let name: String
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        Button {
            configuration.isOn.toggle()
        } label: {
            HStack(spacing: MRSpace.s2) {
                configuration.label
                Spacer(minLength: MRSpace.s2)
                Capsule()
                    .fill(configuration.isOn ? MRColor.accent : MRColor.hairline)
                    .frame(width: 40, height: 24)
                    .overlay(alignment: configuration.isOn ? .trailing : .leading) {
                        Circle()
                            .fill(Color.white)
                            .shadow(color: .black.opacity(0.18), radius: 1, y: 1)
                            .padding(2)
                    }
                    .animation(.easeOut(duration: 0.15), value: configuration.isOn)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .opacity(isEnabled ? 1 : 0.5)
        .accessibilityLabel(name)
        .accessibilityValue(configuration.isOn ? "on" : "off")
        .accessibilityAddTraits(.isToggle)
    }
}

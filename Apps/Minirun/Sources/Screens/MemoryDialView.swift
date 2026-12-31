import MinirunKit
import SwiftUI

#if os(iOS)
    import UIKit
    import UIKit.UIGestureRecognizerSubclass
#endif

// The memory dial: one decision, how much memory this chat may use. More
// memory keeps more of the model loaded, so less is read from disk for every
// token. Section 4.1 of `docs/design/ui-audit-2026-12.md` and section 7 of
// `Apps/Minirun/DESIGN.md` are its specification.
//
// The dial draws `BudgetPlan` and its presets as the engine computes them. It
// changes how they look and read, never what they are.

// MARK: - Words

/// Every word the dial shows or speaks.
enum MemoryDialText {
    static let title = "Memory"
    static let keptInMemory = "Kept in memory"
    static let readFromDisk = "Read from disk"
    static let longestChat = "Longest chat"
    static let readAhead = "Read ahead"
    static let automatic = "Automatic"
    static let off = "Off"
    static let nothing = "Nothing"
    static let availableWhenReplyFinishes = "Available when the reply finishes."

    static func presetTitle(_ preset: BudgetPlan.Preset) -> String { preset.rawValue }

    /// "of 5.80 GB", beside the figure.
    static func of(_ available: UInt64) -> String { "of \(MRFormat.size(available))" }

    /// "Use 3.41 GB", the one button of an out-of-range notice.
    static func use(_ bytes: UInt64) -> String { UserNotice.Action.useMemory(bytes).title }

    /// "iPhone", "iPad" or "Mac", for "This iPhone has 5.80 GB available."
    @MainActor static var deviceName: String { MinirunDeviceClass.current.displayName }

    // MARK: Outcomes

    /// What a plan keeps in memory: "Nothing", "12 of 40 layers", "All 40
    /// layers", "All 40 layers and 30 percent of experts", in the plan's own
    /// words. Nil when the plan is not one the engine would run, or the
    /// model reports no layers.
    static func keptInMemory(_ plan: BudgetPlan) -> String? {
        guard plan.isRunnable, plan.profile.layerCount > 0 else { return nil }
        return plan.residentUnitsLabel
    }

    /// "566 MB per token", or "Nothing" when every weight is kept. Nil when
    /// the plan does not report what it reads.
    static func readFromDisk(_ plan: BudgetPlan) -> String? {
        guard plan.isRunnable else { return nil }
        let reports =
            plan.qwen4Plan != nil || plan.pinPlan != nil
            || (plan.strategy == .boundedLayerStreaming && plan.profile.deepSeekLadder != nil)
        guard reports else { return nil }
        let bytes = plan.bytesReadPerToken
        return bytes == 0 ? nothing : MRFormat.perToken(bytes)
    }

    /// "8,572 tokens", for a model that reports the longest chat a value
    /// holds.
    static func longestChat(_ plan: BudgetPlan) -> String? {
        guard plan.isRunnable, let tokens = plan.conversationTokenCeiling else { return nil }
        return MRFormat.tokens(tokens)
    }

    /// The outcome rows, in order, each present only when the model reports
    /// it.
    static func outcomes(_ plan: BudgetPlan) -> [MemoryDialOutcome] {
        var rows: [MemoryDialOutcome] = []
        if let kept = keptInMemory(plan) {
            rows.append(MemoryDialOutcome(label: keptInMemory, value: kept))
        }
        if let read = readFromDisk(plan) {
            rows.append(
                MemoryDialOutcome(
                    label: readFromDisk, value: read,
                    spokenValue: read == nothing
                        ? nil
                        : "\(MRFormat.spokenSize(plan.bytesReadPerToken)) per token"))
        }
        if let longest = longestChat(plan) {
            rows.append(MemoryDialOutcome(label: longestChat, value: longest))
        }
        return rows
    }

    /// The dial's spoken value: "3.48 gigabytes, All 40 layers".
    static func spokenValue(_ plan: BudgetPlan) -> String {
        let size = MRFormat.spokenSize(plan.budgetBytes)
        guard let kept = keptInMemory(plan) else { return size }
        return "\(size), \(kept)"
    }
}

/// One outcome row: what the chosen value buys.
struct MemoryDialOutcome: Equatable, Identifiable {
    let label: String
    let value: String
    var spokenValue: String?

    var id: String { label }
}

// MARK: - Geometry

/// Where values sit on the track, and where a finger's position lands.
///
/// The track runs from zero to what the device offers, so the part below the
/// model's minimum is drawn: it is always needed and is not the person's
/// choice. The thumb travels from the minimum to the top. Its centre stays
/// `endInset` from either end, so the thumb never leaves the capsule.
struct MemoryDialScale: Equatable {
    /// The value moves in steps of this many bytes.
    static let step: UInt64 = 10_000_000
    /// A position this close to a preset lands on the preset.
    static let magnetRadius: CGFloat = 6

    enum Stop: Equatable { case minimum, maximum }

    /// Where a position lands.
    struct Landing: Equatable {
        var bytes: UInt64
        /// How far the thumb is drawn past the minimum, at most 12 points,
        /// negative because it is to the left.
        var rubberBand: CGFloat = 0
        var stop: Stop?
        /// The preset the value landed on, if any.
        var preset: UInt64?
    }

    /// The slider's left stop for `plan`: never below the reachable `Minimum`
    /// preset so the thumb cannot travel to the left of the `Minimum` tick.
    static func minimumStop(for plan: BudgetPlan) -> UInt64 {
        let refusal = plan.profile.refusalThresholdBytes
        let floorPreset = plan.budget(for: .floor)
        return floorPreset <= plan.deviceCeilingBytes ? max(refusal, floorPreset) : refusal
    }

    let minimum: UInt64
    let maximum: UInt64
    let width: CGFloat
    let endInset: CGFloat

    var usableWidth: CGFloat { max(1, width - 2 * endInset) }

    func position(of bytes: UInt64) -> CGFloat {
        guard maximum > 0 else { return endInset }
        let fraction = min(1, Double(bytes) / Double(maximum))
        return endInset + CGFloat(fraction) * usableWidth
    }

    func bytes(at position: CGFloat) -> Double {
        Double((position - endInset) / usableWidth) * Double(maximum)
    }

    /// The value at `position`: stepped, drawn to a preset within 6 points,
    /// held between the minimum and the top, and past the minimum the thumb
    /// stretches by a rubber band.
    func landing(at position: CGFloat, presets: [UInt64]) -> Landing {
        let low = self.position(of: minimum)
        if position <= low {
            return Landing(
                bytes: minimum, rubberBand: -Self.rubberBand(low - position), stop: .minimum,
                preset: presets.contains(minimum) ? minimum : nil)
        }
        let high = self.position(of: maximum)
        if position >= high {
            return Landing(
                bytes: maximum, stop: .maximum, preset: presets.contains(maximum) ? maximum : nil)
        }
        let reachable = presets.filter { $0 >= minimum && $0 <= maximum }
        if let nearest = reachable.min(by: {
            abs(self.position(of: $0) - position) < abs(self.position(of: $1) - position)
        }), abs(self.position(of: nearest) - position) <= Self.magnetRadius {
            return Landing(
                bytes: nearest,
                stop: nearest == minimum ? .minimum : (nearest == maximum ? .maximum : nil),
                preset: nearest)
        }
        let raw = max(0, bytes(at: position))
        let stepped = UInt64((raw / Double(Self.step)).rounded()) * Self.step
        return Landing(bytes: min(maximum, max(minimum, stepped)))
    }

    /// The thumb's stretch past the minimum for a finger `overshoot` points
    /// beyond it: it starts at half the finger's travel and never passes
    /// 12 points.
    static func rubberBand(_ overshoot: CGFloat) -> CGFloat {
        guard overshoot > 0 else { return 0 }
        let limit = MRMotion.dialRubberBand
        return limit * (1 - 1 / (overshoot * 0.55 / limit + 1))
    }
}

/// The rule that keeps a scroll a scroll: a touch on the track becomes a drag
/// only when its first 10 points of movement are more horizontal than
/// vertical. Otherwise the scroll view keeps it, and the value is untouched.
enum DialDragGate {
    static let decisionDistance: CGFloat = 10

    enum Decision: Equatable { case undecided, horizontal, vertical }

    static func decide(_ translation: CGSize) -> Decision {
        let distance = (translation.width * translation.width
            + translation.height * translation.height).squareRoot()
        guard distance >= decisionDistance else { return .undecided }
        return abs(translation.width) > abs(translation.height) ? .horizontal : .vertical
    }
}

/// One touch on the track, from touch-down to the gate's decision. The
/// gesture recognizer runs on it, so the rule is tested without a screen.
struct DialTouchTracker: Equatable {
    enum Phase: Equatable { case possible, dragging, failed }

    let start: CGPoint
    private(set) var phase: Phase = .possible

    init(start: CGPoint) { self.start = start }

    @discardableResult
    mutating func move(to point: CGPoint) -> Phase {
        guard phase == .possible else { return phase }
        switch DialDragGate.decide(CGSize(width: point.x - start.x, height: point.y - start.y)) {
        case .undecided: break
        case .horizontal: phase = .dragging
        case .vertical: phase = .failed
        }
        return phase
    }
}

// MARK: - Steps

/// The steps the keyboard and VoiceOver move by: each value where what is
/// kept in memory changes, so one press is one more layer (or the head, or a
/// share of experts) kept.
///
/// Found by bisection over the plan itself: what a plan keeps grows with its
/// value, so the first value that keeps more is a boundary the engine draws,
/// not one this view invents.
struct MemoryDialSteps {
    let plan: BudgetPlan
    let minimum: UInt64
    let maximum: UInt64

    /// Steps land on whole megabytes.
    static let resolution: UInt64 = 1_000_000
    /// Option with an arrow, and the step where nothing is reported.
    static let coarseStep: UInt64 = 100_000_000

    private struct Key: Equatable {
        let kept: String?
        let head: Bool
    }

    private func key(_ bytes: UInt64) -> Key? {
        let candidate = plan.with(budgetBytes: bytes)
        guard candidate.isRunnable else { return nil }
        return Key(kept: MemoryDialText.keptInMemory(candidate), head: candidate.pinsOutputHead)
    }

    private func clamped(_ bytes: UInt64) -> UInt64 { min(maximum, max(minimum, bytes)) }

    private func roundedUp(_ bytes: UInt64) -> UInt64 {
        let unit = Self.resolution
        let (quotient, remainder) = bytes.quotientAndRemainder(dividingBy: unit)
        return min(maximum, remainder == 0 ? bytes : (quotient + 1) * unit)
    }

    /// The next value that keeps more, or the top.
    func next(after value: UInt64) -> UInt64 {
        let value = clamped(value)
        guard value < maximum else { return maximum }
        guard let current = key(value) else {
            return clamped(value &+ Self.coarseStep)
        }
        if key(maximum) == current { return maximum }
        var low = value
        var high = maximum
        while high - low > 1 {
            let middle = low + (high - low) / 2
            if key(middle) == current { low = middle } else { high = middle }
        }
        return roundedUp(high)
    }

    /// The start of this value's step, or of the step below when the value
    /// is already at its start.
    func previous(before value: UInt64) -> UInt64 {
        let value = clamped(value)
        guard value > minimum else { return minimum }
        guard let current = key(value) else {
            return clamped(value > Self.coarseStep ? value - Self.coarseStep : 0)
        }
        let below = value - min(value - minimum, Self.resolution)
        let target = key(below)
        let upper = target == current ? value : below
        if key(minimum) == target { return minimum }
        var low = minimum
        var high = upper
        while high - low > 1 {
            let middle = low + (high - low) / 2
            if key(middle) == target { high = middle } else { low = middle }
        }
        // The boundary is exact; rounded up to a whole megabyte it stays in
        // the step, which a value at a step's start then leaves going down.
        let start = min(upper, roundedUp(high))
        return start < value ? start : max(minimum, value - min(value - minimum, Self.resolution))
    }

    /// The nearest preset strictly above or below `value`.
    static func preset(
        from value: UInt64, upward: Bool, presets: [UInt64]
    ) -> UInt64? {
        upward ? presets.filter { $0 > value }.min() : presets.filter { $0 < value }.max()
    }
}

// MARK: - The control

/// The memory dial, with its outcome rows.
///
/// Put it in a `Form` section: the control is one row and each outcome is a
/// row after it. In a stack it lays the same views out one under another.
/// The same view serves a chat's memory and the default for new chats; the
/// screen it is on says which value it edits.
struct MemoryDialView: View {

    /// Kept so the callers of the previous dial compile. Both presentations
    /// draw the same control now.
    enum Presentation: Equatable {
        case compact
        case detailed
    }

    /// Whose value the dial edits. The title is "Memory" in both places.
    enum Role {
        case conversation
        case defaultForNewChats

        var title: String { MemoryDialText.title }
    }

    let plan: BudgetPlan
    let entry: CatalogEntry
    var role: Role
    var presentation: Presentation
    /// While a reply is written: half opacity, not interactive.
    var readOnly: Bool
    /// Shows a Read ahead row under the outcomes. Nil where read ahead is
    /// set elsewhere, as in Chat Settings' Advanced.
    var readAheadDepth: Binding<Int?>?
    let onChange: (UInt64) -> Void
    /// Draws the thumb held at this value, for the render tests.
    var heldValue: UInt64?

    init(
        plan: BudgetPlan, entry: CatalogEntry, role: Role = .conversation,
        presentation: Presentation = .detailed, readOnly: Bool = false,
        readAheadDepth: Binding<Int?>? = nil, heldValue: UInt64? = nil,
        onChange: @escaping (UInt64) -> Void
    ) {
        self.plan = plan
        self.entry = entry
        self.role = role
        self.presentation = presentation
        self.readOnly = readOnly
        self.readAheadDepth = readAheadDepth
        self.heldValue = heldValue
        self.onChange = onChange
    }

    @State private var drag: MemoryDialDrag?

    /// What the dial shows now: the value under the finger while it is held.
    private var livePlan: BudgetPlan {
        if let bytes = drag?.landing.bytes ?? heldValue, bytes != plan.budgetBytes {
            return plan.with(budgetBytes: bytes)
        }
        return plan
    }

    var body: some View {
        if plan.deviceCannotHostModel {
            MemoryNotice(plan: plan, placement: .dial)
                .accessibilityIdentifier("memory-dial-cannot-run")
        } else {
            let live = livePlan
            MemoryDialControl(
                plan: plan, live: live, isEnabled: !readOnly,
                isHeld: drag != nil || heldValue != nil, drag: $drag, onChange: onChange)
            .opacity(readOnly ? 0.5 : 1)
            ForEach(MemoryDialText.outcomes(live)) { outcome in
                MRValueRow(outcome.label, value: outcome.value, spokenValue: outcome.spokenValue)
                    .contentTransition(.numericText())
                    .opacity(readOnly ? 0.5 : 1)
            }
            if let readAheadDepth {
                MemoryReadAheadRow(depth: readAheadDepth, refusal: plan.readAheadRefusal)
                    .disabled(readOnly)
            }
        }
    }
}

/// A drag in progress.
private struct MemoryDialDrag: Equatable {
    /// The finger's distance from the thumb's centre when it took hold, so
    /// the thumb stays under the finger instead of jumping.
    var grabOffset: CGFloat
    var landing: MemoryDialScale.Landing
}

/// A preset as the dial draws it.
private struct MemoryDialPreset: Identifiable {
    let preset: BudgetPlan.Preset
    let bytes: UInt64
    let isReachable: Bool

    var id: BudgetPlan.Preset { preset }
}

/// The figure, the track, the presets and the notice: one form row.
private struct MemoryDialControl: View {
    let plan: BudgetPlan
    let live: BudgetPlan
    let isEnabled: Bool
    let isHeld: Bool
    @Binding var drag: MemoryDialDrag?
    let onChange: (UInt64) -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorSchemeContrast) private var contrast
    @Environment(\.dynamicTypeSize) private var typeSize
    @FocusState private var isFocused: Bool

    /// Haptic triggers.
    @State private var stopHits = 0
    @State private var presetLandings = 0
    private var minimum: UInt64 { MemoryDialScale.minimumStop(for: plan) }
    private var maximum: UInt64 { plan.deviceCeilingBytes }
    private var trackHeight: CGFloat { MRLayout.dialTrackHeight }
    private var thumbSize: CGFloat {
        isHeld ? MRLayout.dialThumbHeldSize : MRLayout.dialThumbSize
    }
    private var endInset: CGFloat { max(trackHeight, MRLayout.dialThumbHeldSize) / 2 }
    private var interactionHeight: CGFloat {
        #if os(iOS)
            max(MRLayout.minimumTouchTarget, MRLayout.dialThumbHeldSize) + MRSpace.s2
        #else
            MRLayout.dialThumbHeldSize
        #endif
    }

    /// The value shown, clamped to the track: a saved value out of range
    /// puts the thumb at the stop it is beyond.
    private var shownBytes: UInt64 { live.budgetBytes }
    private var isOutOfRange: Bool { plan.refusal != nil }

    /// Presets in order, with the value each one stands for and whether the
    /// device can reach it.
    private var presets: [MemoryDialPreset] {
        BudgetPlan.Preset.allCases.map { preset in
            MemoryDialPreset(
                preset: preset, bytes: plan.budget(for: preset),
                isReachable: plan.presetDeficit(preset) == nil)
        }
    }

    private var reachablePresetBytes: [UInt64] {
        presets.filter(\.isReachable).map(\.bytes)
    }

    private func motion(_ token: MRMotion.Token) -> Animation? {
        MRMotion.animation(token, reduceMotion: reduceMotion)
    }

    /// Between the track and the presets. On touch the presets' 44-point
    /// targets already hold them apart.
    private var presetGap: CGFloat {
        #if os(iOS)
            0
        #else
            MRSpace.s3
        #endif
    }

    var body: some View {
        VStack(alignment: .leading, spacing: presetGap) {
            VStack(alignment: .leading, spacing: MRSpace.s2) {
                Text(MemoryDialText.title)
                    .mrTextStyle(.body)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: MRSpace.s3) {
                    MRDisplayFigure(
                        label: MemoryDialText.title, value: MRFormat.size(shownBytes),
                        numericValue: Double(shownBytes) / 1e9,
                        detail: MemoryDialText.of(maximum), isOutOfRange: isOutOfRange)
                    track
                }
                .accessibilityElement(children: .ignore)
                .accessibilityLabel(MemoryDialText.title)
                .accessibilityValue(MemoryDialText.spokenValue(live))
                .accessibilityAdjustableAction { direction in
                    switch direction {
                    case .increment: step(upward: true)
                    case .decrement: step(upward: false)
                    @unknown default: break
                    }
                }
                .accessibilityIdentifier("memory-dial")
                #if os(macOS)
                    .focusable(isEnabled)
                #else
                    // Focus from the keyboard only: a tap on the track moves
                    // the thumb and does not draw a focus ring.
                    .focusable(isEnabled, interactions: .activate)
                #endif
                .focused($isFocused)
                .focusEffectDisabled()
                .onKeyPress(
                    keys: [.leftArrow, .rightArrow, .home, .end], phases: [.down, .repeat]
                ) { press in
                    handle(press)
                }
            }
            presetRow
            if let notice = notice {
                notice
                    .mrNoticeTransition()
            }
        }
        .padding(.vertical, MRSpace.s1)
        .allowsHitTesting(isEnabled)
        .animation(motion(.layout), value: plan.refusal)
        .sensoryFeedback(.impact(weight: .medium), trigger: stopHits)
        .sensoryFeedback(.impact(weight: .light), trigger: presetLandings)
        .sensoryFeedback(trigger: MemoryDialText.keptInMemory(live)) { _, _ in
            drag != nil ? .selection : nil
        }
    }

    // MARK: Track

    private var track: some View {
        GeometryReader { geometry in
            let scale = MemoryDialScale(
                minimum: minimum, maximum: maximum, width: geometry.size.width,
                endInset: endInset)
            let rubber = drag?.landing.rubberBand ?? 0
            let thumbX = scale.position(of: min(maximum, max(minimum, shownBytes))) + rubber
            let minimumX = scale.position(of: minimum)
            let fillEnd = max(trackHeight, thumbX + trackHeight / 2)
            let middle = geometry.size.height / 2

            ZStack(alignment: .topLeading) {
                Capsule()
                    .fill(MRColor.track)
                    .overlay {
                        if contrast == .increased {
                            Capsule().strokeBorder(MRColor.separator, lineWidth: 1)
                        }
                    }
                    .overlay {
                        if isFocused {
                            Capsule()
                                .strokeBorder(Color.accentColor.opacity(0.6), lineWidth: 3)
                                .padding(-4)
                        }
                    }
                    .frame(height: trackHeight)
                    .offset(y: middle - trackHeight / 2)

                fill(width: fillEnd, minimumX: minimumX)
                    .offset(y: middle - trackHeight / 2)
                    .transaction { transaction in
                        if drag != nil { transaction.animation = motion(.dialTrack) }
                    }

                ForEach(presets.filter(\.isReachable)) { item in
                    let x = scale.position(of: item.bytes)
                    Capsule()
                        .fill(tickStyle(onFill: x < fillEnd - trackHeight / 2))
                        .frame(width: 2, height: trackHeight * 0.4)
                        .position(x: x, y: middle)
                }

                thumb
                    .position(x: thumbX, y: middle)
                    .transaction { transaction in
                        if drag != nil { transaction.animation = nil }
                    }
            }
            .frame(width: geometry.size.width, height: geometry.size.height)
            .contentShape(Rectangle())
            .modifier(
                TrackGestures(
                    isEnabled: isEnabled,
                    began: { start, location in begin(start: start, at: location, on: scale) },
                    changed: { location in move(to: location, on: scale) },
                    ended: { finish() },
                    tapped: { location in tap(at: location, on: scale) }))
            .animation(motion(.layout), value: maximum)
        }
        .frame(height: interactionHeight)
    }

    private func fill(width: CGFloat, minimumX: CGFloat) -> some View {
        let dim = contrast == .increased ? 0.55 : 0.35
        return ZStack(alignment: .leading) {
            Capsule()
                .fill(Color.accentColor.opacity(dim))
            Capsule()
                .fill(Color.accentColor)
                .mask(alignment: .leading) {
                    // Where the fill's rounded end sits at the minimum, so
                    // at the minimum nothing of the full accent shows.
                    HStack(spacing: 0) {
                        Color.clear.frame(width: max(0, minimumX + trackHeight / 2))
                        Color.black
                    }
                }
        }
        .frame(width: width, height: trackHeight)
    }

    private func tickStyle(onFill: Bool) -> AnyShapeStyle {
        if onFill {
            return AnyShapeStyle(Color.white.opacity(contrast == .increased ? 0.9 : 0.6))
        }
        return contrast == .increased ? AnyShapeStyle(.secondary) : AnyShapeStyle(.tertiary)
    }

    @ViewBuilder private var thumb: some View {
        if isHeld {
            Circle()
                .fill(Color.white.opacity(0.08))
                .frame(width: thumbSize, height: thumbSize)
                .glassEffect(.regular.interactive(), in: .circle)
                .shadow(color: .black.opacity(0.18), radius: 6, y: 3)
                .allowsHitTesting(false)
        } else {
            Circle()
                .fill(Color.white)
                .frame(width: thumbSize, height: thumbSize)
                .shadow(color: .black.opacity(0.12), radius: 0.5, y: 0.5)
                .shadow(color: .black.opacity(0.14), radius: 6, y: 3)
                .overlay {
                    if contrast == .increased {
                        Circle().strokeBorder(MRColor.separator, lineWidth: 1)
                    }
                }
                .allowsHitTesting(false)
        }
    }

    // MARK: Presets

    private var presetRow: some View {
        let layout =
            typeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: 0))
            : AnyLayout(HStackLayout(spacing: 0))
        return layout {
            ForEach(Array(presets.enumerated()), id: \.element.id) { index, item in
                presetButton(item.preset, bytes: item.bytes, isReachable: item.isReachable)
                    .frame(
                        maxWidth: typeSize.isAccessibilitySize ? nil : .infinity,
                        alignment: typeSize.isAccessibilitySize
                            ? .leading
                            : (index == 0 ? .leading : (index == 2 ? .trailing : .center)))
            }
        }
    }

    private func presetButton(_ preset: BudgetPlan.Preset, bytes: UInt64, isReachable: Bool)
        -> some View
    {
        let isSelected = !isOutOfRange && shownBytes == bytes
        return Button {
            select(bytes)
        } label: {
            Text(MemoryDialText.presetTitle(preset))
                .font(
                    MRTextStyle.secondary.font.weight(isSelected ? .semibold : .regular))
                // Label colours, not hierarchical styles: inside a button on
                // iOS those resolve against the tint.
                .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)
                #if os(iOS)
                    // A label colour is not dimmed by the disabled state on
                    // iOS, so an unreachable preset is dimmed here.
                    .opacity(isReachable ? 1 : 0.45)
                #endif
                .lineLimit(1)
                #if os(iOS)
                    .frame(minHeight: MRLayout.minimumTouchTarget)
                    .padding(.horizontal, MRSpace.s1)
                #endif
                .contentShape(Rectangle())
        }
        // The Mac's borderless style dims its label a second time; plain
        // keeps the secondary colour readable there.
        #if os(macOS)
            .buttonStyle(.plain)
        #else
            .buttonStyle(.borderless)
        #endif
        .disabled(!isReachable || !isEnabled)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
        .accessibilityIdentifier("budget-preset")
        #if os(iOS)
            .hoverEffect(.highlight)
        #endif
    }

    // MARK: Notice

    private var notice: MemoryNotice? {
        guard plan.refusal != nil else { return nil }
        return MemoryNotice(plan: plan, placement: .dial) { bytes in
            withAnimation(motion(.dialSettle)) { onChange(bytes) }
        }
    }

    // MARK: Changes

    private func select(_ bytes: UInt64) {
        presetLandings += 1
        withAnimation(motion(.dialSettle)) { onChange(bytes) }
    }

    private func tap(at location: CGPoint, on scale: MemoryDialScale) {
        var landing = scale.landing(at: location.x, presets: reachablePresetBytes)
        landing.rubberBand = 0
        if landing.stop != nil { stopHits += 1 } else if landing.preset != nil { presetLandings += 1 }
        withAnimation(motion(.dialSettle)) { onChange(landing.bytes) }
    }

    private func begin(start: CGPoint, at location: CGPoint, on scale: MemoryDialScale) {
        let thumbX = scale.position(of: min(maximum, max(minimum, plan.budgetBytes)))
        let onThumb = abs(start.x - thumbX) <= MRLayout.dialThumbHeldSize / 2 + MRSpace.s1
        let grab = onThumb ? start.x - thumbX : 0
        let landing = scale.landing(at: location.x - grab, presets: reachablePresetBytes)
        drag = MemoryDialDrag(grabOffset: grab, landing: landing)
        feedback(from: nil, to: landing)
    }

    private func move(to location: CGPoint, on scale: MemoryDialScale) {
        guard let current = drag else { return }
        let landing = scale.landing(
            at: location.x - current.grabOffset, presets: reachablePresetBytes)
        drag?.landing = landing
        feedback(from: current.landing, to: landing)
    }

    private func finish() {
        guard let landing = drag?.landing else { return }
        withAnimation(motion(.dialSettle)) {
            drag = nil
            if landing.bytes != plan.budgetBytes { onChange(landing.bytes) }
        }
    }

    private func feedback(
        from previous: MemoryDialScale.Landing?, to landing: MemoryDialScale.Landing
    ) {
        if let stop = landing.stop, stop != previous?.stop {
            stopHits += 1
        } else if let preset = landing.preset, preset != previous?.preset, landing.stop == nil {
            presetLandings += 1
        }
    }

    // MARK: Keyboard and VoiceOver

    private var steps: MemoryDialSteps {
        MemoryDialSteps(plan: plan, minimum: minimum, maximum: maximum)
    }

    private func step(upward: Bool) {
        guard isEnabled else { return }
        let target =
            upward
            ? steps.next(after: plan.budgetBytes) : steps.previous(before: plan.budgetBytes)
        commit(target)
    }

    private func handle(_ press: KeyPress) -> KeyPress.Result {
        guard isEnabled else { return .ignored }
        let value = min(maximum, max(minimum, plan.budgetBytes))
        let target: UInt64
        switch press.key {
        case .home:
            target = minimum
        case .end:
            target = maximum
        case .leftArrow, .rightArrow:
            let upward = press.key == .rightArrow
            if press.modifiers.contains(.command) {
                target =
                    MemoryDialSteps.preset(
                        from: value, upward: upward, presets: reachablePresetBytes)
                    ?? (upward ? maximum : minimum)
            } else if press.modifiers.contains(.option) {
                let coarse = MemoryDialSteps.coarseStep
                target =
                    upward
                    ? min(maximum, value &+ coarse)
                    : max(minimum, value > coarse ? value - coarse : 0)
            } else {
                target = upward ? steps.next(after: value) : steps.previous(before: value)
            }
        default:
            return .ignored
        }
        commit(target)
        return .handled
    }

    private func commit(_ target: UInt64) {
        guard target != plan.budgetBytes else {
            if target == minimum || target == maximum { stopHits += 1 }
            return
        }
        if target == minimum || target == maximum {
            stopHits += 1
        } else if reachablePresetBytes.contains(target) {
            presetLandings += 1
        }
        withAnimation(motion(.dialSettle)) { onChange(target) }
    }
}

// MARK: - Gestures

/// The track's gestures. On iPhone and iPad a recognizer that becomes a drag
/// only when the first 10 points are more horizontal than vertical, and a
/// tap. On the Mac, where a scroll is never a drag, the system drag.
private struct TrackGestures: ViewModifier {
    let isEnabled: Bool
    let began: (CGPoint, CGPoint) -> Void
    let changed: (CGPoint) -> Void
    let ended: () -> Void
    let tapped: (CGPoint) -> Void

    #if os(macOS)
        @State private var isDragging = false
    #endif

    func body(content: Content) -> some View {
        #if os(iOS)
            content
                .gesture(
                    DialPanGesture(began: began, changed: changed, ended: ended))
                .onTapGesture(coordinateSpace: .local) { location in
                    if isEnabled { tapped(location) }
                }
        #else
            content
                .gesture(
                    DragGesture(minimumDistance: 0, coordinateSpace: .local)
                        .onChanged { value in
                            guard isEnabled else { return }
                            if !isDragging {
                                let distance = hypot(
                                    value.translation.width, value.translation.height)
                                // A click that has not moved yet may still be a tap.
                                guard distance >= 2 else { return }
                                isDragging = true
                                began(value.startLocation, value.location)
                            } else {
                                changed(value.location)
                            }
                        }
                        .onEnded { value in
                            guard isEnabled else { return }
                            if isDragging {
                                ended()
                            } else {
                                tapped(value.location)
                            }
                            isDragging = false
                        })
        #endif
    }
}

#if os(iOS)
    /// A pan that decides by the drag gate and waits for nothing: a scroll
    /// view's pan waits for it to decide, so a vertical swipe that starts on
    /// the track scrolls and a horizontal one moves the thumb.
    final class DialPanRecognizer: UIGestureRecognizer {
        private(set) var tracker: DialTouchTracker?
        /// The finger's movement since touch-down, in the view's points.
        private(set) var translation: CGSize = .zero

        override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent) {
            super.touchesBegan(touches, with: event)
            // A second finger is not a drag of the thumb.
            guard tracker == nil, touches.count == 1, let touch = touches.first, let view else {
                if state == .possible { state = .failed }
                return
            }
            tracker = DialTouchTracker(start: touch.location(in: view))
        }

        override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent) {
            super.touchesMoved(touches, with: event)
            guard var tracker, let touch = touches.first, let view else { return }
            let point = touch.location(in: view)
            translation = CGSize(
                width: point.x - tracker.start.x, height: point.y - tracker.start.y)
            switch state {
            case .possible:
                switch tracker.move(to: point) {
                case .possible: break
                case .dragging: state = .began
                case .failed: state = .failed
                }
                self.tracker = tracker
            case .began, .changed:
                state = .changed
            default:
                break
            }
        }

        override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent) {
            super.touchesEnded(touches, with: event)
            state = (state == .began || state == .changed) ? .ended : .failed
        }

        override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent) {
            super.touchesCancelled(touches, with: event)
            state = (state == .began || state == .changed) ? .cancelled : .failed
        }

        override func reset() {
            super.reset()
            tracker = nil
            translation = .zero
        }

        /// Every other pan, a scroll view's and a sheet's among them, waits
        /// until this one has decided.
        override func shouldBeRequiredToFail(by other: UIGestureRecognizer) -> Bool {
            other is UIPanGestureRecognizer
        }
    }

    private struct DialPanGesture: UIGestureRecognizerRepresentable {
        let began: (CGPoint, CGPoint) -> Void
        let changed: (CGPoint) -> Void
        let ended: () -> Void

        func makeUIGestureRecognizer(context: Context) -> DialPanRecognizer {
            DialPanRecognizer()
        }

        func handleUIGestureRecognizerAction(
            _ recognizer: DialPanRecognizer, context: Context
        ) {
            let location = context.converter.localLocation
            switch recognizer.state {
            case .began:
                let start = CGPoint(
                    x: location.x - recognizer.translation.width,
                    y: location.y - recognizer.translation.height)
                began(start, location)
            case .changed:
                changed(location)
            case .ended, .cancelled:
                ended()
            default:
                break
            }
        }
    }
#endif

// MARK: - Read ahead

/// Read ahead, Automatic or Off, for a model that reads its next layer while
/// the current one is computed.
struct MemoryReadAheadRow: View {
    @Binding var depth: Int?
    var refusal: ReadAheadRefusal?

    private enum Mode: Hashable { case automatic, off }

    var body: some View {
        Picker(
            MemoryDialText.readAhead,
            selection: Binding<Mode?>(
                get: {
                    switch ReadAheadSetting(depth) {
                    case .auto, .explicit(1): return .automatic
                    case .off: return .off
                    case .explicit: return nil
                    }
                },
                set: { mode in
                    switch mode {
                    case .automatic, nil: depth = nil
                    case .off: depth = 0
                    }
                })
        ) {
            Text(MemoryDialText.automatic).tag(Mode?.some(.automatic))
            Text(MemoryDialText.off).tag(Mode?.some(.off))
        }
        .pickerStyle(.menu)
        if let notice = refusal?.notice {
            MRNotice(
                notice.text,
                action: notice.action.map { .init($0.title) { depth = nil } },
                details: notice.details)
                .mrNoticeTransition()
        }
    }
}

import SwiftUI

/// The panel the composer's thinking control opens: the word "Thinking", the
/// level's name, and a stepped slider over the model's levels, Off at the
/// leading end. The slider is the memory dial's kind (track, accent fill to
/// the thumb, marks at the stops, a thumb that turns to glass while held), so
/// the App has one kind of slider.
struct ThinkingLevelPanel: View {
    let thinking: ComposerThinking

    var body: some View {
        VStack(alignment: .leading, spacing: MRSpace.s2) {
            // One line while the word and the level fit it; otherwise the
            // level goes under the word, and either wraps rather than
            // truncate.
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .firstTextBaseline, spacing: MRSpace.s3) {
                    title.fixedSize()
                    Spacer(minLength: 0)
                    level.fixedSize()
                }
                VStack(alignment: .leading, spacing: MRSpace.s1) {
                    title.fixedSize(horizontal: false, vertical: true)
                    level.fixedSize(horizontal: false, vertical: true)
                }
            }
            .accessibilityHidden(true)
            ThinkingLevelSlider(thinking: thinking)
        }
        .padding(.horizontal, MRSpace.s4)
        .padding(.vertical, MRSpace.s3)
        .frame(width: Self.width)
    }

    private var title: some View {
        Text("Thinking")
            .mrTextStyle(.headline)
    }

    private var level: some View {
        Text(thinking.current.title)
            .mrTextStyle(.body)
            .foregroundStyle(
                thinking.current.thinks ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
    }

    /// Narrower than the iPhone's composer, wide enough for four stops a
    /// thumb's width apart.
    static var width: CGFloat {
        #if os(macOS)
            260
        #else
            300
        #endif
    }
}

/// One adjustable element over the levels: a drag moves the thumb from stop
/// to stop with a selection tick, a tap sets the stop nearest it, VoiceOver
/// increments and decrements, and on the Mac the arrow keys step.
struct ThinkingLevelSlider: View {
    let thinking: ComposerThinking

    @Environment(\.colorSchemeContrast) private var contrast
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// Held while a finger or the pointer is on the track. The review
    /// fixture can draw it held (`-MinirunReviewThinkingHeld YES`).
    @State private var isHeld = Self.drawsHeld
    @FocusState private var isFocused: Bool

    private static var drawsHeld: Bool {
        #if DEBUG
            UserDefaults.standard.bool(forKey: "MinirunReviewThinkingHeld")
        #else
            false
        #endif
    }

    private var levels: [ThinkingLevel] { thinking.levels }
    private var index: Int { levels.firstIndex(of: thinking.current) ?? 0 }
    private var trackHeight: CGFloat { MRLayout.dialTrackHeight }
    private var thumbSize: CGFloat { isHeld ? MRLayout.dialThumbHeldSize : MRLayout.dialThumbSize }
    private var endInset: CGFloat { max(trackHeight, MRLayout.dialThumbHeldSize) / 2 }
    private var interactionHeight: CGFloat {
        #if os(iOS)
            max(MRLayout.minimumTouchTarget, MRLayout.dialThumbHeldSize) + MRSpace.s2
        #else
            MRLayout.dialThumbHeldSize
        #endif
    }

    var body: some View {
        GeometryReader { geometry in
            let width = geometry.size.width
            let middle = geometry.size.height / 2
            let thumbX = position(of: index, width: width)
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
                    .frame(width: width, height: trackHeight)
                    .offset(y: middle - trackHeight / 2)
                // The fill runs from Off to the thumb, so at Off there is none.
                Capsule()
                    .fill(Color.accentColor)
                    .frame(width: max(trackHeight, thumbX + trackHeight / 2), height: trackHeight)
                    .offset(y: middle - trackHeight / 2)
                    .opacity(index == 0 ? 0 : 1)
                ForEach(levels.indices, id: \.self) { stop in
                    let x = position(of: stop, width: width)
                    Capsule()
                        .fill(tickStyle(onFill: stop < index))
                        .frame(width: 2, height: trackHeight * 0.4)
                        .position(x: x, y: middle)
                        .opacity(stop == index ? 0 : 1)
                }
                thumb
                    .position(x: thumbX, y: middle)
            }
            .frame(width: width, height: geometry.size.height)
            .animation(MRMotion.animation(.quick, reduceMotion: reduceMotion), value: index)
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        isHeld = true
                        choose(nearest(to: value.location.x, width: width))
                    }
                    .onEnded { value in
                        choose(nearest(to: value.location.x, width: width))
                        isHeld = Self.drawsHeld
                    })
        }
        .frame(height: interactionHeight)
        .sensoryFeedback(.selection, trigger: index)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Thinking")
        .accessibilityValue(thinking.current.title)
        .accessibilityAdjustableAction { direction in
            switch direction {
            case .increment: choose(index + 1)
            case .decrement: choose(index - 1)
            @unknown default: break
            }
        }
        .accessibilityIdentifier("thinking-slider")
        .focusable(thinking.isEnabled)
        .focused($isFocused)
        .focusEffectDisabled()
        .onKeyPress(keys: [.leftArrow, .rightArrow, .home, .end], phases: [.down, .repeat]) {
            press in
            switch press.key {
            case .leftArrow: choose(index - 1)
            case .rightArrow: choose(index + 1)
            case .home: choose(0)
            default: choose(levels.count - 1)
            }
            return .handled
        }
        .defaultFocus($isFocused, true)
        .allowsHitTesting(thinking.isEnabled)
    }

    /// The centre of stop `stop`: the first `endInset` from the leading end,
    /// the last as far from the trailing one, the rest evenly between.
    private func position(of stop: Int, width: CGFloat) -> CGFloat {
        guard levels.count > 1 else { return endInset }
        return endInset + (width - 2 * endInset) * CGFloat(stop) / CGFloat(levels.count - 1)
    }

    private func nearest(to x: CGFloat, width: CGFloat) -> Int {
        guard levels.count > 1 else { return 0 }
        let fraction = (x - endInset) / max(1, width - 2 * endInset)
        return Int((fraction * CGFloat(levels.count - 1)).rounded())
    }

    private func choose(_ stop: Int) {
        let stop = min(levels.count - 1, max(0, stop))
        guard thinking.isEnabled, stop != index else { return }
        thinking.choose(levels[stop])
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
}

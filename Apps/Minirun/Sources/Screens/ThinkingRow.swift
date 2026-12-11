import SwiftUI

/// A reply's reasoning, in one row above its answer. Closed, it is one line:
/// "Thinking" with a shimmer while the model still thinks, "Reasoning" once
/// it has answered, and a chevron. Open, the reasoning follows in secondary
/// text beside a quiet rule. It opens only when the reader opens it, and
/// stays as the reader left it when the answer starts. A reply that ended
/// before an answer says so under the row.
struct ThinkingRow: View {
    let reasoning: String
    /// The model is still writing its reasoning.
    var isThinking = false
    /// The reply ended before an answer: the reply length was reached, or it
    /// was stopped, inside the reasoning or right after it.
    var endedBeforeAnswer = false
    @Binding var isOpen: Bool

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        VStack(alignment: .leading, spacing: MRSpace.s2) {
            toggle
            if isOpen, !reasoning.isEmpty {
                Text(reasoning)
                    .mrTextStyle(.body)
                    .foregroundStyle(.secondary)
                    .lineSpacing(4)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.leading, MRSpace.s3)
                    .overlay(alignment: .leading) {
                        Capsule().fill(.quaternary).frame(width: 2)
                    }
                    .contextMenu { copyButton }
                    .accessibilityIdentifier("thinking-text")
                    // The answer starts a paragraph of its own.
                    .padding(.bottom, MRSpace.s2)
                    .transition(.opacity)
            }
            if endedBeforeAnswer {
                Text(ThinkingRowText.endedBeforeAnswer)
                    .mrTextStyle(.footnote)
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("thinking-ended")
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .animation(MRMotion.animation(.quick, reduceMotion: reduceMotion), value: isOpen)
    }

    private var toggle: some View {
        Button {
            isOpen.toggle()
        } label: {
            HStack(spacing: MRSpace.s1) {
                if isThinking {
                    ShimmerWord(ThinkingRowText.thinking)
                } else {
                    Text(ThinkingRowText.reasoning)
                        .mrTextStyle(.secondary)
                }
                Image(systemName: "chevron.right")
                    .font(MRTextStyle.footnote.font.weight(.semibold))
                    .foregroundStyle(.tertiary)
                    .rotationEffect(.degrees(isOpen ? 90 : 0))
            }
            .frame(minHeight: Self.rowHeight)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        #if os(iOS)
            // A 44-point target whose text lines up with the answer's.
            .padding(.vertical, -(Self.rowHeight - 28) / 2)
        #endif
        .contextMenu { copyButton }
        .accessibilityLabel(isThinking ? ThinkingRowText.thinking : ThinkingRowText.reasoning)
        .accessibilityValue(isOpen ? ThinkingRowText.open : ThinkingRowText.closed)
        .accessibilityHint(isOpen ? ThinkingRowText.closeHint : ThinkingRowText.openHint)
        .accessibilityIdentifier("thinking-row")
    }

    private var copyButton: some View {
        Button(ThinkingRowText.copy, systemImage: "doc.on.doc") { MRPasteboard.copy(reasoning) }
    }

    private static var rowHeight: CGFloat {
        #if os(iOS)
            MRLayout.minimumTouchTarget
        #else
            28
        #endif
    }
}

/// The thinking row's words.
enum ThinkingRowText {
    static let thinking = "Thinking"
    static let reasoning = "Reasoning"
    static let endedBeforeAnswer = "The reply ended before an answer."
    static let copy = "Copy Reasoning"
    static let open = "Expanded"
    static let closed = "Collapsed"
    static let openHint = "Shows the reasoning."
    static let closeHint = "Hides the reasoning."
}

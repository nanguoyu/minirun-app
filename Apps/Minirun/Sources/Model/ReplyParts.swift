import Foundation
import MinirunKit

/// A reply as the transcript draws it: the reasoning, when the model wrote
/// some apart, and the answer. The stored text stays as the model wrote it
/// (the next turn's prompt renders the reasoning where the template puts it);
/// only the drawing splits it, at the markers the model's runtime declares.
struct ReplyParts: Equatable, Sendable {
    /// The reasoning, without its markers. Nil when the reply has none.
    let reasoning: String?
    /// The answer, without any marker. Empty while the model still thinks,
    /// or when the reply ended inside its reasoning.
    let answer: String
    /// Whether the reasoning was closed, so the answer has begun.
    let reasoningClosed: Bool

    /// `text` split at `markers`. `thought` says whether the reply was written
    /// at a level that thinks: without a closing marker, such a reply is all
    /// reasoning (still thinking, or ended before an answer). A reply stored
    /// before replies recorded it (`thought` nil) is split only where it
    /// closed its reasoning.
    init(_ text: String, markers: ThinkingMarkers?, thought: Bool?) {
        guard let markers else {
            self.init(reasoning: nil, answer: text, reasoningClosed: false)
            return
        }
        if let close = text.range(of: markers.close) {
            let reasoning = Self.trimmed(Self.removing(markers, from: String(text[..<close.lowerBound])))
            let answer = Self.removing(markers, from: String(text[close.upperBound...]))
            self.init(
                reasoning: reasoning, answer: Self.leadingTrimmed(answer), reasoningClosed: true)
        } else if thought == true {
            self.init(
                reasoning: Self.trimmed(Self.removing(markers, from: text)), answer: "",
                reasoningClosed: false)
        } else {
            self.init(
                reasoning: nil, answer: Self.removing(markers, from: text), reasoningClosed: false)
        }
    }

    /// An empty reasoning is none: before the first word, or a model that
    /// closed its reasoning at once, there is nothing to open.
    init(reasoning: String?, answer: String, reasoningClosed: Bool) {
        self.reasoning = reasoning?.isEmpty == true ? nil : reasoning
        self.answer = answer
        self.reasoningClosed = reasoningClosed
    }

    /// Whether the transcript draws a thinking row for this reply.
    var hasReasoning: Bool { reasoning != nil }

    /// A finished reply with reasoning and no answer: the reply length was
    /// reached, or it was stopped, inside its reasoning or right after it.
    var endedBeforeAnswer: Bool {
        hasReasoning && answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private static func removing(_ markers: ThinkingMarkers, from text: String) -> String {
        var result = text
        if result.contains(markers.open) {
            result = result.replacingOccurrences(of: markers.open, with: "")
        }
        if result.contains(markers.close) {
            result = result.replacingOccurrences(of: markers.close, with: "")
        }
        return result
    }

    private static func trimmed(_ text: String) -> String {
        guard let first = text.first, let last = text.last,
            first.isWhitespace || first.isNewline || last.isWhitespace || last.isNewline
        else { return text }
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func leadingTrimmed(_ text: String) -> String {
        guard let first = text.first, first.isWhitespace || first.isNewline else { return text }
        return String(text.drop { $0.isWhitespace || $0.isNewline })
    }
}

extension AppModel {
    /// The markers the runtime of `model` declares around a reply's
    /// reasoning; nil when it writes none.
    func thinkingMarkers(for model: ModelID) -> ThinkingMarkers? {
        capabilities(for: model)?.thinkingMarkers
    }
}

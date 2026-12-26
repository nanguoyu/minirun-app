import Foundation

/// Output segment emitted by ``ThinkingStreamSplitter``.
public struct ThinkingSegment: Sendable, Equatable {
    public enum Channel: Sendable, Equatable {
        case reasoning
        case content
    }

    public let channel: Channel
    public let text: String

    public init(_ channel: Channel, _ text: String) {
        self.channel = channel
        self.text = text
    }
}

/// Incremental `<think>` / `</think>` splitter that never leaks partial tags across
/// arbitrary chunk boundaries (including 1-byte/1-character splits).
///
/// When `startsInsideThinking` is `true` (e.g. Qwen4 when `reasoningEffort != .off`,
/// where the generation prompt already ended with `<think>`), incoming text routes
/// to `.reasoning` until `</think>` is matched, then switches to `.content`.
public struct ThinkingStreamSplitter: Sendable {
    private static let openTag = "<think>"
    private static let closeTag = "</think>"

    private var insideThinking: Bool
    private var buffer: String = ""

    public init(startsInsideThinking: Bool = false) {
        self.insideThinking = startsInsideThinking
    }

    /// Feed an incremental text chunk and return all safe, complete segments.
    public mutating func push(_ chunk: String) -> [ThinkingSegment] {
        guard !chunk.isEmpty else { return [] }
        buffer.append(chunk)
        var emitted: [ThinkingSegment] = []

        while !buffer.isEmpty {
            let targetTag = insideThinking ? Self.closeTag : Self.openTag
            if let range = buffer.range(of: targetTag, options: .literal) {
                let prefix = String(buffer[..<range.lowerBound])
                if !prefix.isEmpty {
                    appendSegment(
                        insideThinking ? .reasoning : .content, text: prefix, to: &emitted)
                }
                buffer.removeSubrange(buffer.startIndex..<range.upperBound)
                insideThinking.toggle()
                continue
            }

            // Hold back only the longest suffix of `buffer` that is a proper prefix of `targetTag`.
            let holdBytes = Self.longestMatchingPrefixLength(of: targetTag, atEndOf: buffer)
            let emitUTF8Count = buffer.utf8.count - holdBytes
            if emitUTF8Count > 0 {
                let cutIndex = buffer.utf8.index(buffer.startIndex, offsetBy: emitUTF8Count)
                let prefix = String(buffer[..<cutIndex])
                if !prefix.isEmpty {
                    appendSegment(
                        insideThinking ? .reasoning : .content, text: prefix, to: &emitted)
                }
                buffer.removeSubrange(buffer.startIndex..<cutIndex)
            }
            break
        }

        return emitted
    }

    /// Flush any buffered tail at end of stream.
    public mutating func finish() -> [ThinkingSegment] {
        guard !buffer.isEmpty else { return [] }
        let tail = buffer
        buffer.removeAll(keepingCapacity: false)
        return [ThinkingSegment(insideThinking ? .reasoning : .content, tail)]
    }

    private func appendSegment(
        _ channel: ThinkingSegment.Channel, text: String, to output: inout [ThinkingSegment]
    ) {
        if let last = output.last, last.channel == channel {
            output[output.count - 1] = ThinkingSegment(channel, last.text + text)
        } else {
            output.append(ThinkingSegment(channel, text))
        }
    }

    /// Length in UTF-8 bytes of the longest non-empty proper prefix of `tag`
    /// that matches a suffix of `text`. `tag` is pure ASCII (`<think>` / `</think>`),
    /// so any suffix match starts on a valid UTF-8 scalar boundary.
    private static func longestMatchingPrefixLength(of tag: String, atEndOf text: String) -> Int {
        let tagBytes = Array(tag.utf8)
        let textBytes = Array(text.utf8)
        let maxLen = min(tagBytes.count - 1, textBytes.count)
        guard maxLen > 0 else { return 0 }
        for length in stride(from: maxLen, through: 1, by: -1) {
            let start = textBytes.count - length
            var matched = true
            for offset in 0..<length {
                if textBytes[start + offset] != tagBytes[offset] {
                    matched = false
                    break
                }
            }
            if matched { return length }
        }
        return 0
    }
}

/// Rolling lookback stop-sequence filter.
///
/// Holds at most `maxStopUTF8Bytes - 1` trailing bytes (backed up to a valid UTF-8
/// scalar boundary) so no prefix of any stop sequence leaks before matching.
public struct StopSequenceFilter: Sendable {
    public struct Output: Sendable, Equatable {
        public let emitted: String
        public let matchedStop: Bool

        public init(emitted: String, matchedStop: Bool) {
            self.emitted = emitted
            self.matchedStop = matchedStop
        }
    }

    public let stopSequences: [String]
    public private(set) var didMatchStop: Bool = false
    private let maxLookbackBytes: Int
    private var buffer: String = ""

    public init(stopSequences: [String]) {
        let cleaned = stopSequences.filter { !$0.isEmpty }
        self.stopSequences = cleaned
        let maxBytes = cleaned.map { $0.utf8.count }.max() ?? 0
        self.maxLookbackBytes = max(0, maxBytes - 1)
    }

    /// Push a newly decoded chunk. Once a stop sequence matches, subsequent pushes emit nothing.
    public mutating func push(_ chunk: String) -> Output {
        if didMatchStop {
            return Output(emitted: "", matchedStop: true)
        }
        guard !stopSequences.isEmpty else {
            return Output(emitted: chunk, matchedStop: false)
        }
        guard !chunk.isEmpty else {
            return Output(emitted: "", matchedStop: false)
        }

        buffer.append(chunk)

        // Find the earliest match across all stop sequences using exact byte/scalar comparison
        // (`.literal`) so `"\n"` matches consistently inside `"\r\n"` across arbitrary chunk splits.
        var earliestMatch: String.Index?
        for stop in stopSequences {
            if let range = buffer.range(of: stop, options: .literal) {
                if let current = earliestMatch {
                    if range.lowerBound < current {
                        earliestMatch = range.lowerBound
                    }
                } else {
                    earliestMatch = range.lowerBound
                }
            }
        }

        if let matchStart = earliestMatch {
            let safePrefix = String(buffer[..<matchStart])
            buffer.removeAll(keepingCapacity: false)
            didMatchStop = true
            return Output(emitted: safePrefix, matchedStop: true)
        }

        // Emit everything before the trailing `maxLookbackBytes` window,
        // backing up to a valid Unicode scalar boundary so UTF-8 is never split.
        let totalUTF8 = buffer.utf8.count
        guard totalUTF8 > maxLookbackBytes else {
            return Output(emitted: "", matchedStop: false)
        }
        let targetUTF8Offset = totalUTF8 - maxLookbackBytes
        let rawIndex = buffer.utf8.index(buffer.startIndex, offsetBy: targetUTF8Offset)
        let scalarIndex = rawIndex.samePosition(in: buffer.unicodeScalars)
            ?? Self.previousScalarBoundary(in: buffer, before: rawIndex)
        guard scalarIndex > buffer.startIndex else {
            return Output(emitted: "", matchedStop: false)
        }
        let emitted = String(buffer[..<scalarIndex])
        buffer.removeSubrange(buffer.startIndex..<scalarIndex)
        return Output(emitted: emitted, matchedStop: false)
    }

    /// Flush any remaining buffered text at normal end of stream (no-op if stop already matched).
    public mutating func finish() -> String {
        guard !didMatchStop, !buffer.isEmpty else {
            buffer.removeAll(keepingCapacity: false)
            return ""
        }
        let remaining = buffer
        buffer.removeAll(keepingCapacity: false)
        return remaining
    }

    private static func previousScalarBoundary(in text: String, before index: String.Index)
        -> String.Index
    {
        var cursor = index
        while cursor > text.startIndex {
            cursor = text.utf8.index(before: cursor)
            if cursor.samePosition(in: text.unicodeScalars) != nil {
                return cursor
            }
        }
        return text.startIndex
    }
}

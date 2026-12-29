import Foundation

/// Incremental output event produced by ``ToolCallStreamParser``.
public enum ToolCallStreamEvent: Sendable, Equatable {
    /// Ordinary assistant content outside any tool call.
    case content(String)
    /// Start of a new tool call (first SSE delta: `id`, `type: "function"`, `name`, `arguments: ""`).
    case toolCallStart(index: Int, id: String, name: String)
    /// Incremental JSON arguments fragment for tool call `index`.
    case toolCallArgumentsDelta(index: Int, arguments: String)
}

/// Incremental streaming parser for Qwen4 XML (`<tool_call><function=...><parameter=...>`),
/// JSON-in-`<tool_call>`, and DeepSeek V4.1 DSML (`<｜DSML｜ calls>` / `<｜DSML｜function_calls>`).
///
/// Designed to run strictly on the `.content` channel AFTER ``ThinkingStreamSplitter`` so markup
/// inside `<think>...</think>` is never parsed as tool calls. Handles arbitrary 1-byte / 1-char
/// chunk splits without leaking partial tags into content, and streams JSON string argument
/// values incrementally as tokens arrive.
public struct ToolCallStreamParser: Sendable {
    private static let dsmlMarker = "\u{FF5C}DSML\u{FF5C}"
    private static let dsmlOpenPrefix = "<\(dsmlMarker)"
    private static let dsmlClosePrefix = "</\(dsmlMarker)"
    private static let qwenOpenTag = "<tool_call>"
    private static let qwenCloseTag = "</tool_call>"
    private static let qwenFuncPrefix = "<function="
    private static let qwenFuncCloseTag = "</function>"
    private static let qwenParamPrefix = "<parameter="
    private static let qwenParamCloseTag = "</parameter>"

    private static let dsmlBlockOpenTags: [String] = [
        "<\(dsmlMarker) calls>",
        "<\(dsmlMarker)function_calls>",
        "<\(dsmlMarker)calls>",
        "<\(dsmlMarker) function_calls>",
    ]

    private enum ParameterKind: Sendable {
        case string
        case nullableString
        case json
        case auto
    }

    private enum State: Sendable {
        case text
        /// Inside `<tool_call>`, waiting for whitespace + either `{` (JSON) or `<function=` (XML) or `</tool_call>`.
        case qwenCallDispatch(rawPrefix: String, emittedInBlock: Bool)
        /// Inside `<tool_call>{...}</tool_call>` buffering JSON body.
        case qwenJSON(rawPrefix: String)
        /// Inside `<function=...>`, reading function name up to `>`.
        case qwenXMLFunctionName(rawPrefix: String)
        /// Inside `<function=name>...</function>`, waiting for `<parameter=...>`, `</function>`, or `</tool_call>`.
        case qwenXMLInFunction(name: String, callIndex: Int, paramCount: Int)
        /// Reading parameter name after `<parameter=` up to `>`.
        case qwenXMLParamName(functionName: String, callIndex: Int, paramCount: Int)
        /// Streaming a known-string parameter value in Qwen4 XML up to `</parameter>`.
        case qwenXMLParamString(
            functionName: String, callIndex: Int, paramCount: Int, pendingLeadingNewline: Bool)
        /// Buffering a non-string / auto-typed parameter value in Qwen4 XML up to `</parameter>`.
        case qwenXMLParamBuffered(
            functionName: String, callIndex: Int, paramCount: Int, paramName: String,
            kind: ParameterKind, valueBuffer: String)
        /// Inside `<｜DSML｜ calls>` / `<｜DSML｜function_calls>`, waiting for invoke or close calls.
        case dsmlInCalls
        /// Inside `<｜DSML｜ invoke ...>`, waiting for parameter or close invoke.
        case dsmlInInvoke(name: String, callIndex: Int, paramCount: Int)
        /// Streaming a `string="true"` DSML parameter value up to `</｜DSML｜ parameter>`.
        case dsmlParamString(functionName: String, callIndex: Int, paramCount: Int)
        /// Buffering a `string="false"` or untyped DSML parameter value up to `</｜DSML｜ parameter>`.
        case dsmlParamBuffered(
            functionName: String, callIndex: Int, paramCount: Int, paramName: String,
            kind: ParameterKind, valueBuffer: String)
    }

    public let format: OpenAIToolCallFormat
    private let parameterTypes: [String: [String: ParameterKind]]
    private let idGenerator: @Sendable () -> String

    private var state: State = .text
    private var buffer: String = ""
    private var nextCallIndex: Int = 0
    private var emittedAnyContent: Bool = false
    private var emittedAnyToolCall: Bool = false
    private var afterToolCall: Bool = false
    private var pendingWhitespace: String = ""

    public init(
        format: OpenAIToolCallFormat = .auto,
        tools: [OpenAIToolDefinition] = [],
        idGenerator: @escaping @Sendable () -> String = ToolCallStreamParser.defaultIDGenerator
    ) {
        self.format = format
        self.parameterTypes = Self.extractParameterTypes(from: tools)
        self.idGenerator = idGenerator
    }

    public static func defaultIDGenerator() -> String {
        let hex = UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        return "call_\(hex.prefix(24))"
    }

    /// True once at least one tool call has been emitted.
    public var hasEmittedToolCalls: Bool {
        emittedAnyToolCall
    }

    /// Feed an incremental chunk of assistant content text and return parsed events.
    public mutating func push(_ chunk: String) -> [ToolCallStreamEvent] {
        guard !chunk.isEmpty else { return [] }
        if format == .none {
            emittedAnyContent = true
            return [.content(chunk)]
        }
        buffer.append(chunk)
        var events: [ToolCallStreamEvent] = []
        drain(into: &events)
        return events
    }

    /// Flush all buffered state at end of stream.
    public mutating func finish() -> [ToolCallStreamEvent] {
        guard format != .none else { return [] }
        var events: [ToolCallStreamEvent] = []
        drain(into: &events)

        switch state {
        case .text:
            let tail = buffer
            buffer.removeAll(keepingCapacity: false)
            if !tail.isEmpty {
                emitText(tail, into: &events)
            }
            if !pendingWhitespace.isEmpty {
                if !emittedAnyToolCall {
                    appendContent(pendingWhitespace, to: &events)
                }
                pendingWhitespace.removeAll(keepingCapacity: false)
            }

        case .qwenCallDispatch(let rawPrefix, let emittedInBlock):
            let remaining = buffer
            buffer.removeAll(keepingCapacity: false)
            if !emittedInBlock {
                let raw = rawPrefix + remaining
                if !raw.isEmpty {
                    flushPendingWhitespace(into: &events)
                    appendContent(raw, to: &events)
                }
            } else {
                pendingWhitespace.removeAll(keepingCapacity: false)
            }

        case .qwenJSON(let rawPrefix):
            let body = buffer
            buffer.removeAll(keepingCapacity: false)
            if !tryEmitQwenJSON(body, into: &events) {
                flushPendingWhitespace(into: &events)
                appendContent(rawPrefix + body, to: &events)
            }

        case .qwenXMLFunctionName(let rawPrefix):
            let remaining = buffer
            buffer.removeAll(keepingCapacity: false)
            flushPendingWhitespace(into: &events)
            appendContent(rawPrefix + remaining, to: &events)

        case .qwenXMLInFunction(_, let callIndex, let paramCount):
            buffer.removeAll(keepingCapacity: false)
            closeFunctionObject(callIndex: callIndex, paramCount: paramCount, into: &events)

        case .qwenXMLParamName(_, let callIndex, let paramCount):
            buffer.removeAll(keepingCapacity: false)
            closeFunctionObject(callIndex: callIndex, paramCount: paramCount, into: &events)

        case .qwenXMLParamString(_, let callIndex, let paramCount, let pendingLeadingNewline):
            var tail = buffer
            buffer.removeAll(keepingCapacity: false)
            if pendingLeadingNewline {
                tail = Self.stripOneLeadingNewline(tail)
            }
            tail = Self.stripOneTrailingNewline(tail)
            if !tail.isEmpty {
                emitArgDelta(
                    index: callIndex,
                    arguments: OpenAIJSONValue.escapeJSONStringContent(tail),
                    into: &events)
            }
            emitArgDelta(index: callIndex, arguments: "\"}", into: &events)
            _ = paramCount

        case .qwenXMLParamBuffered(
            _, let callIndex, let paramCount, let paramName, let kind, var valueBuffer):
            valueBuffer.append(buffer)
            buffer.removeAll(keepingCapacity: false)
            let stripped = Self.stripTemplateNewlines(valueBuffer)
            let jsonValue = Self.formatBufferedValue(stripped, kind: kind)
            let prefix = paramCount == 0 ? "{" : ","
            let fragment =
                prefix + OpenAIJSONValue.jsonStringLiteral(paramName) + ":" + jsonValue + "}"
            emitArgDelta(index: callIndex, arguments: fragment, into: &events)

        case .dsmlInCalls:
            buffer.removeAll(keepingCapacity: false)
            pendingWhitespace.removeAll(keepingCapacity: false)

        case .dsmlInInvoke(_, let callIndex, let paramCount):
            buffer.removeAll(keepingCapacity: false)
            closeFunctionObject(callIndex: callIndex, paramCount: paramCount, into: &events)

        case .dsmlParamString(_, let callIndex, _):
            let tail = buffer
            buffer.removeAll(keepingCapacity: false)
            if !tail.isEmpty {
                emitArgDelta(
                    index: callIndex,
                    arguments: OpenAIJSONValue.escapeJSONStringContent(tail),
                    into: &events)
            }
            emitArgDelta(index: callIndex, arguments: "\"}", into: &events)

        case .dsmlParamBuffered(
            _, let callIndex, let paramCount, let paramName, let kind, var valueBuffer):
            valueBuffer.append(buffer)
            buffer.removeAll(keepingCapacity: false)
            let jsonValue = Self.formatBufferedValue(valueBuffer, kind: kind)
            let prefix = paramCount == 0 ? "{" : ","
            let fragment =
                prefix + OpenAIJSONValue.jsonStringLiteral(paramName) + ":" + jsonValue + "}"
            emitArgDelta(index: callIndex, arguments: fragment, into: &events)
        }

        state = .text
        return events
    }

    // MARK: - State Machine Loop

    private mutating func drain(into events: inout [ToolCallStreamEvent]) {
        while true {
            switch state {
            case .text:
                if !stepText(into: &events) { return }

            case .qwenCallDispatch(let rawPrefix, let emittedInBlock):
                if !stepQwenCallDispatch(
                    rawPrefix: rawPrefix, emittedInBlock: emittedInBlock, into: &events)
                {
                    return
                }

            case .qwenJSON(let rawPrefix):
                if !stepQwenJSON(rawPrefix: rawPrefix, into: &events) { return }

            case .qwenXMLFunctionName(let rawPrefix):
                if !stepQwenXMLFunctionName(rawPrefix: rawPrefix, into: &events) { return }

            case .qwenXMLInFunction(let name, let callIndex, let paramCount):
                if !stepQwenXMLInFunction(
                    functionName: name, callIndex: callIndex, paramCount: paramCount, into: &events)
                {
                    return
                }

            case .qwenXMLParamName(let functionName, let callIndex, let paramCount):
                if !stepQwenXMLParamName(
                    functionName: functionName, callIndex: callIndex, paramCount: paramCount,
                    into: &events)
                {
                    return
                }

            case .qwenXMLParamString(
                let functionName, let callIndex, let paramCount, let pendingLeadingNewline):
                if !stepQwenXMLParamString(
                    functionName: functionName, callIndex: callIndex, paramCount: paramCount,
                    pendingLeadingNewline: pendingLeadingNewline, into: &events)
                {
                    return
                }

            case .qwenXMLParamBuffered(
                let functionName, let callIndex, let paramCount, let paramName, let kind,
                let valueBuffer):
                if !stepQwenXMLParamBuffered(
                    functionName: functionName, callIndex: callIndex, paramCount: paramCount,
                    paramName: paramName, kind: kind, valueBuffer: valueBuffer, into: &events)
                {
                    return
                }

            case .dsmlInCalls:
                if !stepDSMLInCalls(into: &events) { return }

            case .dsmlInInvoke(let name, let callIndex, let paramCount):
                if !stepDSMLInInvoke(
                    functionName: name, callIndex: callIndex, paramCount: paramCount, into: &events)
                {
                    return
                }

            case .dsmlParamString(let functionName, let callIndex, let paramCount):
                if !stepDSMLParamString(
                    functionName: functionName, callIndex: callIndex, paramCount: paramCount,
                    into: &events)
                {
                    return
                }

            case .dsmlParamBuffered(
                let functionName, let callIndex, let paramCount, let paramName, let kind,
                let valueBuffer):
                if !stepDSMLParamBuffered(
                    functionName: functionName, callIndex: callIndex, paramCount: paramCount,
                    paramName: paramName, kind: kind, valueBuffer: valueBuffer, into: &events)
                {
                    return
                }
            }
        }
    }

    // MARK: - .text

    private var activeOpenTriggers: [String] {
        switch format {
        case .qwenXML:
            return [Self.qwenOpenTag]
        case .deepSeekDSML:
            return Self.dsmlBlockOpenTags
        case .auto:
            return [Self.qwenOpenTag] + Self.dsmlBlockOpenTags
        case .none:
            return []
        }
    }

    private mutating func stepText(into events: inout [ToolCallStreamEvent]) -> Bool {
        guard !buffer.isEmpty else { return false }
        let triggers = activeOpenTriggers

        var bestMatch: (range: Range<String.Index>, tag: String)?
        for tag in triggers {
            if let range = buffer.range(of: tag, options: .literal) {
                if let current = bestMatch {
                    if range.lowerBound < current.range.lowerBound {
                        bestMatch = (range, tag)
                    }
                } else {
                    bestMatch = (range, tag)
                }
            }
        }

        if let match = bestMatch {
            let prefix = String(buffer[..<match.range.lowerBound])
            buffer.removeSubrange(buffer.startIndex..<match.range.upperBound)
            if !prefix.isEmpty {
                emitText(prefix, into: &events)
            }
            if match.tag == Self.qwenOpenTag {
                state = .qwenCallDispatch(rawPrefix: Self.qwenOpenTag, emittedInBlock: false)
            } else {
                // Valid DSML calls open tag: drop any leading/inter-call whitespace separator.
                pendingWhitespace.removeAll(keepingCapacity: false)
                state = .dsmlInCalls
            }
            return true
        }

        // Hold back the longest suffix matching a proper prefix of any active open trigger.
        var holdBytes = 0
        for tag in triggers {
            let len = Self.longestMatchingPrefixLength(of: tag, atEndOf: buffer)
            if len > holdBytes { holdBytes = len }
        }
        let emitUTF8Count = buffer.utf8.count - holdBytes
        if emitUTF8Count > 0 {
            let cutIndex = buffer.utf8.index(buffer.startIndex, offsetBy: emitUTF8Count)
            let safe = String(buffer[..<cutIndex])
            buffer.removeSubrange(buffer.startIndex..<cutIndex)
            if !safe.isEmpty {
                emitText(safe, into: &events)
            }
        }
        return false
    }

    private mutating func emitText(_ text: String, into events: inout [ToolCallStreamEvent]) {
        if !emittedAnyContent || afterToolCall {
            if text.unicodeScalars.allSatisfy(Self.isWhitespace) {
                pendingWhitespace.append(text)
                return
            }
            // Split leading whitespace? No, if this chunk contains real text, flush pendingWhitespace + text.
            flushPendingWhitespace(into: &events)
            afterToolCall = false
        }
        appendContent(text, to: &events)
    }

    private mutating func flushPendingWhitespace(into events: inout [ToolCallStreamEvent]) {
        guard !pendingWhitespace.isEmpty else { return }
        appendContent(pendingWhitespace, to: &events)
        pendingWhitespace.removeAll(keepingCapacity: false)
    }

    private mutating func appendContent(_ text: String, to events: inout [ToolCallStreamEvent]) {
        guard !text.isEmpty else { return }
        emittedAnyContent = true
        if case .content(let existing) = events.last {
            events[events.count - 1] = .content(existing + text)
        } else {
            events.append(.content(text))
        }
    }

    // MARK: - Qwen4 XML & JSON-in-<tool_call>

    private mutating func stepQwenCallDispatch(
        rawPrefix: String, emittedInBlock: Bool, into events: inout [ToolCallStreamEvent]
    ) -> Bool {
        guard !buffer.isEmpty else { return false }
        var prefix = rawPrefix
        let wsEnd = Self.skipLeadingWhitespaceIndex(in: buffer)
        if wsEnd > buffer.startIndex {
            prefix.append(contentsOf: buffer[..<wsEnd])
            buffer.removeSubrange(buffer.startIndex..<wsEnd)
        }
        guard !buffer.isEmpty else {
            state = .qwenCallDispatch(rawPrefix: prefix, emittedInBlock: emittedInBlock)
            return false
        }

        if buffer.utf8.starts(with: Self.qwenCloseTag.utf8) {
            Self.dropPrefixUTF8(Self.qwenCloseTag.utf8.count, from: &buffer)
            if emittedInBlock {
                pendingWhitespace.removeAll(keepingCapacity: false)
                afterToolCall = true
            } else {
                // Empty `<tool_call></tool_call>` block -> do not leak empty tags when tools are active.
                pendingWhitespace.removeAll(keepingCapacity: false)
            }
            state = .text
            return true
        }
        if Self.qwenCloseTag.utf8.starts(with: buffer.utf8) {
            state = .qwenCallDispatch(rawPrefix: prefix, emittedInBlock: emittedInBlock)
            return false
        }

        if buffer.utf8.starts(with: Self.qwenFuncPrefix.utf8) {
            Self.dropPrefixUTF8(Self.qwenFuncPrefix.utf8.count, from: &buffer)
            pendingWhitespace.removeAll(keepingCapacity: false)
            state = .qwenXMLFunctionName(rawPrefix: prefix + Self.qwenFuncPrefix)
            return true
        }
        if Self.qwenFuncPrefix.utf8.starts(with: buffer.utf8) {
            state = .qwenCallDispatch(rawPrefix: prefix, emittedInBlock: emittedInBlock)
            return false
        }

        if !emittedInBlock, buffer.first == "{" {
            state = .qwenJSON(rawPrefix: prefix)
            return true
        }

        // Unrecognized markup inside `<tool_call>`: if nothing was emitted yet, fall back
        // to emitting raw text up through `</tool_call>` or immediately as content.
        if !emittedInBlock {
            flushPendingWhitespace(into: &events)
            appendContent(prefix, to: &events)
            state = .text
            return true
        }

        // Already emitted a tool call inside this block; skip until `</tool_call>` or `<function=`.
        if let closeRange = buffer.range(of: Self.qwenCloseTag, options: .literal) {
            buffer.removeSubrange(buffer.startIndex..<closeRange.upperBound)
            afterToolCall = true
            state = .text
            return true
        }
        let hold = Self.longestMatchingPrefixLength(of: Self.qwenCloseTag, atEndOf: buffer)
        let dropCount = buffer.utf8.count - hold
        if dropCount > 0 {
            let cut = buffer.utf8.index(buffer.startIndex, offsetBy: dropCount)
            buffer.removeSubrange(buffer.startIndex..<cut)
        }
        state = .qwenCallDispatch(rawPrefix: prefix, emittedInBlock: emittedInBlock)
        return false
    }

    private mutating func stepQwenJSON(
        rawPrefix: String, into events: inout [ToolCallStreamEvent]
    ) -> Bool {
        guard let closeRange = buffer.range(of: Self.qwenCloseTag, options: .literal) else {
            return false
        }
        let body = String(buffer[..<closeRange.lowerBound])
        buffer.removeSubrange(buffer.startIndex..<closeRange.upperBound)
        if tryEmitQwenJSON(body, into: &events) {
            pendingWhitespace.removeAll(keepingCapacity: false)
            afterToolCall = true
        } else {
            flushPendingWhitespace(into: &events)
            appendContent(rawPrefix + body + Self.qwenCloseTag, to: &events)
        }
        state = .text
        return true
    }

    private mutating func tryEmitQwenJSON(
        _ body: String, into events: inout [ToolCallStreamEvent]
    ) -> Bool {
        let trimmed = body.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
            let parsed = try? JSONDecoder().decode(OpenAIJSONValue.self, from: Data(trimmed.utf8)),
            case .object(let dict) = parsed,
            case .string(let name) = dict["name"],
            !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else {
            return false
        }

        let argumentsString: String
        if let argsVal = dict["arguments"] {
            switch argsVal {
            case .string(let str):
                argumentsString = str.isEmpty ? "{}" : str
            case .null:
                argumentsString = "{}"
            default:
                argumentsString = argsVal.compactJSONString()
            }
        } else {
            argumentsString = "{}"
        }

        let callIndex = nextCallIndex
        nextCallIndex += 1
        emittedAnyToolCall = true
        events.append(.toolCallStart(index: callIndex, id: idGenerator(), name: name))
        emitArgDelta(index: callIndex, arguments: argumentsString, into: &events)
        return true
    }

    private mutating func stepQwenXMLFunctionName(
        rawPrefix: String, into events: inout [ToolCallStreamEvent]
    ) -> Bool {
        guard let gtIdx = buffer.firstIndex(of: ">") else {
            return false
        }
        let name = String(buffer[..<gtIdx]).trimmingCharacters(in: .whitespacesAndNewlines)
        buffer.removeSubrange(buffer.startIndex...gtIdx)
        guard !name.isEmpty else {
            flushPendingWhitespace(into: &events)
            appendContent(rawPrefix + name + ">", to: &events)
            state = .text
            return true
        }
        let callIndex = nextCallIndex
        nextCallIndex += 1
        emittedAnyToolCall = true
        events.append(.toolCallStart(index: callIndex, id: idGenerator(), name: name))
        state = .qwenXMLInFunction(name: name, callIndex: callIndex, paramCount: 0)
        return true
    }

    private mutating func stepQwenXMLInFunction(
        functionName: String, callIndex: Int, paramCount: Int,
        into events: inout [ToolCallStreamEvent]
    ) -> Bool {
        let wsEnd = Self.skipLeadingWhitespaceIndex(in: buffer)
        if wsEnd > buffer.startIndex {
            buffer.removeSubrange(buffer.startIndex..<wsEnd)
        }
        guard !buffer.isEmpty else { return false }

        if buffer.utf8.starts(with: Self.qwenParamPrefix.utf8) {
            Self.dropPrefixUTF8(Self.qwenParamPrefix.utf8.count, from: &buffer)
            state = .qwenXMLParamName(
                functionName: functionName, callIndex: callIndex, paramCount: paramCount)
            return true
        }
        if buffer.utf8.starts(with: Self.qwenFuncCloseTag.utf8) {
            Self.dropPrefixUTF8(Self.qwenFuncCloseTag.utf8.count, from: &buffer)
            closeFunctionObject(callIndex: callIndex, paramCount: paramCount, into: &events)
            state = .qwenCallDispatch(rawPrefix: "", emittedInBlock: true)
            return true
        }
        if buffer.utf8.starts(with: Self.qwenCloseTag.utf8) {
            // Model omitted `</function>` and closed `</tool_call>` directly.
            Self.dropPrefixUTF8(Self.qwenCloseTag.utf8.count, from: &buffer)
            closeFunctionObject(callIndex: callIndex, paramCount: paramCount, into: &events)
            afterToolCall = true
            state = .text
            return true
        }

        if Self.qwenParamPrefix.utf8.starts(with: buffer.utf8)
            || Self.qwenFuncCloseTag.utf8.starts(with: buffer.utf8)
            || Self.qwenCloseTag.utf8.starts(with: buffer.utf8)
        {
            return false
        }

        // Unexpected stray characters between parameters: skip until next `<`.
        if let nextLT = buffer.dropFirst().firstIndex(of: "<") {
            buffer.removeSubrange(buffer.startIndex..<nextLT)
            return true
        }
        buffer.removeFirst()
        return !buffer.isEmpty
    }

    private mutating func stepQwenXMLParamName(
        functionName: String, callIndex: Int, paramCount: Int,
        into events: inout [ToolCallStreamEvent]
    ) -> Bool {
        guard let gtIdx = buffer.firstIndex(of: ">") else {
            return false
        }
        let paramName = String(buffer[..<gtIdx]).trimmingCharacters(in: .whitespacesAndNewlines)
        buffer.removeSubrange(buffer.startIndex...gtIdx)
        let kind = parameterKind(function: functionName, parameter: paramName)

        if kind == .string {
            let prefix = paramCount == 0 ? "{" : ","
            let header = prefix + OpenAIJSONValue.jsonStringLiteral(paramName) + ":\""
            emitArgDelta(index: callIndex, arguments: header, into: &events)
            state = .qwenXMLParamString(
                functionName: functionName, callIndex: callIndex, paramCount: paramCount + 1,
                pendingLeadingNewline: true)
        } else {
            state = .qwenXMLParamBuffered(
                functionName: functionName, callIndex: callIndex, paramCount: paramCount,
                paramName: paramName, kind: kind, valueBuffer: "")
        }
        return true
    }

    private mutating func stepQwenXMLParamString(
        functionName: String, callIndex: Int, paramCount: Int, pendingLeadingNewline: Bool,
        into events: inout [ToolCallStreamEvent]
    ) -> Bool {
        guard !buffer.isEmpty else { return false }
        var waitingLeadingNL = pendingLeadingNewline

        if waitingLeadingNL {
            let bytes = Array(buffer.utf8)
            if bytes.first == 0x0D {
                if bytes.count == 1 {
                    // Wait to see whether `\n` follows `\r`.
                    return false
                }
                if bytes[1] == 0x0A {
                    Self.dropPrefixUTF8(2, from: &buffer)
                }
                waitingLeadingNL = false
            } else if bytes.first == 0x0A {
                Self.dropPrefixUTF8(1, from: &buffer)
                waitingLeadingNL = false
            } else {
                waitingLeadingNL = false
            }
            if buffer.isEmpty {
                state = .qwenXMLParamString(
                    functionName: functionName, callIndex: callIndex, paramCount: paramCount,
                    pendingLeadingNewline: false)
                return false
            }
        }

        if let closeRange = buffer.range(of: Self.qwenParamCloseTag, options: .literal) {
            let rawPrefix = String(buffer[..<closeRange.lowerBound])
            buffer.removeSubrange(buffer.startIndex..<closeRange.upperBound)
            let cleaned = Self.stripOneTrailingNewline(rawPrefix)
            let escaped = OpenAIJSONValue.escapeJSONStringContent(cleaned)
            emitArgDelta(index: callIndex, arguments: escaped + "\"", into: &events)
            state = .qwenXMLInFunction(
                name: functionName, callIndex: callIndex, paramCount: paramCount)
            return true
        }

        // Hold back: (a) any trailing partial `</parameter>`, plus (b) up to one trailing `\r\n`,
        // `\n`, or `\r` immediately before it so a template newline before `</parameter>` is stripped cleanly.
        let tagHoldBytes = Self.longestMatchingPrefixLength(
            of: Self.qwenParamCloseTag, atEndOf: buffer)
        var emitUTF8Count = buffer.utf8.count - tagHoldBytes
        if emitUTF8Count > 0 {
            let candidateBytes = Array(buffer.utf8.prefix(emitUTF8Count))
            if candidateBytes.count >= 2,
                candidateBytes[candidateBytes.count - 2] == 0x0D,
                candidateBytes[candidateBytes.count - 1] == 0x0A
            {
                emitUTF8Count -= 2
            } else if candidateBytes.last == 0x0A || candidateBytes.last == 0x0D {
                emitUTF8Count -= 1
            }
        }
        if emitUTF8Count > 0 {
            let cut = buffer.utf8.index(buffer.startIndex, offsetBy: emitUTF8Count)
            let safe = String(buffer[..<cut])
            buffer.removeSubrange(buffer.startIndex..<cut)
            emitArgDelta(
                index: callIndex,
                arguments: OpenAIJSONValue.escapeJSONStringContent(safe),
                into: &events)
        }
        state = .qwenXMLParamString(
            functionName: functionName, callIndex: callIndex, paramCount: paramCount,
            pendingLeadingNewline: waitingLeadingNL)
        return false
    }

    private mutating func stepQwenXMLParamBuffered(
        functionName: String, callIndex: Int, paramCount: Int, paramName: String,
        kind: ParameterKind, valueBuffer: String, into events: inout [ToolCallStreamEvent]
    ) -> Bool {
        guard !buffer.isEmpty else { return false }
        var accumulated = valueBuffer

        if let closeRange = buffer.range(of: Self.qwenParamCloseTag, options: .literal) {
            accumulated.append(contentsOf: buffer[..<closeRange.lowerBound])
            buffer.removeSubrange(buffer.startIndex..<closeRange.upperBound)
            let stripped = Self.stripTemplateNewlines(accumulated)
            let jsonValue = Self.formatBufferedValue(stripped, kind: kind)
            let prefix = paramCount == 0 ? "{" : ","
            let fragment = prefix + OpenAIJSONValue.jsonStringLiteral(paramName) + ":" + jsonValue
            emitArgDelta(index: callIndex, arguments: fragment, into: &events)
            state = .qwenXMLInFunction(
                name: functionName, callIndex: callIndex, paramCount: paramCount + 1)
            return true
        }

        let holdBytes = Self.longestMatchingPrefixLength(
            of: Self.qwenParamCloseTag, atEndOf: buffer)
        let moveUTF8Count = buffer.utf8.count - holdBytes
        if moveUTF8Count > 0 {
            let cut = buffer.utf8.index(buffer.startIndex, offsetBy: moveUTF8Count)
            accumulated.append(contentsOf: buffer[..<cut])
            buffer.removeSubrange(buffer.startIndex..<cut)
        }
        state = .qwenXMLParamBuffered(
            functionName: functionName, callIndex: callIndex, paramCount: paramCount,
            paramName: paramName, kind: kind, valueBuffer: accumulated)
        return false
    }

    // MARK: - DeepSeek V4.1 DSML

    private enum DSMLTagParseResult {
        case incomplete
        case notDSML
        case open(name: String, attributes: [String: String], endIndex: String.Index)
        case close(name: String, endIndex: String.Index)
    }

    /// Inspect a DSML tag at the start of `buffer` (which must start with `<`).
    private func parseDSMLTagAtStart() -> DSMLTagParseResult {
        if buffer.hasPrefix(Self.dsmlClosePrefix) {
            let bodyStart = buffer.index(buffer.startIndex, offsetBy: Self.dsmlClosePrefix.count)
            guard let gtIdx = buffer[bodyStart...].firstIndex(of: ">") else {
                return .incomplete
            }
            let tagName = String(buffer[bodyStart..<gtIdx])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return .close(name: tagName, endIndex: buffer.index(after: gtIdx))
        }
        if buffer.hasPrefix(Self.dsmlOpenPrefix) {
            let bodyStart = buffer.index(buffer.startIndex, offsetBy: Self.dsmlOpenPrefix.count)
            guard let gtIdx = buffer[bodyStart...].firstIndex(of: ">") else {
                return .incomplete
            }
            let inner = String(buffer[bodyStart..<gtIdx])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let parts = inner.split(maxSplits: 1, whereSeparator: { $0.isWhitespace })
            let tagName = parts.first.map(String.init) ?? ""
            let attrRaw = parts.count > 1 ? String(parts[1]) : ""
            let attrs = Self.parseXMLAttributes(attrRaw)
            return .open(name: tagName, attributes: attrs, endIndex: buffer.index(after: gtIdx))
        }
        if Self.dsmlOpenPrefix.hasPrefix(buffer) || Self.dsmlClosePrefix.hasPrefix(buffer) {
            return .incomplete
        }
        return .notDSML
    }

    private mutating func stepDSMLInCalls(into events: inout [ToolCallStreamEvent]) -> Bool {
        let wsEnd = Self.skipLeadingWhitespaceIndex(in: buffer)
        if wsEnd > buffer.startIndex {
            buffer.removeSubrange(buffer.startIndex..<wsEnd)
        }
        guard !buffer.isEmpty else { return false }

        switch parseDSMLTagAtStart() {
        case .incomplete:
            return false

        case .open(let name, let attrs, let endIndex) where name == "invoke":
            buffer.removeSubrange(buffer.startIndex..<endIndex)
            let funcName = (attrs["name"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            guard !funcName.isEmpty else {
                return true
            }
            let callIndex = nextCallIndex
            nextCallIndex += 1
            emittedAnyToolCall = true
            events.append(.toolCallStart(index: callIndex, id: idGenerator(), name: funcName))
            state = .dsmlInInvoke(name: funcName, callIndex: callIndex, paramCount: 0)
            return true

        case .close(let name, let endIndex) where name == "calls" || name == "function_calls":
            buffer.removeSubrange(buffer.startIndex..<endIndex)
            afterToolCall = true
            state = .text
            return true

        case .open(_, _, let endIndex), .close(_, let endIndex):
            buffer.removeSubrange(buffer.startIndex..<endIndex)
            return true

        case .notDSML:
            if let nextLT = buffer.dropFirst().firstIndex(of: "<") {
                buffer.removeSubrange(buffer.startIndex..<nextLT)
                return true
            }
            buffer.removeFirst()
            return !buffer.isEmpty
        }
    }

    private mutating func stepDSMLInInvoke(
        functionName: String, callIndex: Int, paramCount: Int,
        into events: inout [ToolCallStreamEvent]
    ) -> Bool {
        let wsEnd = Self.skipLeadingWhitespaceIndex(in: buffer)
        if wsEnd > buffer.startIndex {
            buffer.removeSubrange(buffer.startIndex..<wsEnd)
        }
        guard !buffer.isEmpty else { return false }

        switch parseDSMLTagAtStart() {
        case .incomplete:
            return false

        case .open(let name, let attrs, let endIndex) where name == "parameter":
            buffer.removeSubrange(buffer.startIndex..<endIndex)
            let paramName = attrs["name"] ?? ""
            let stringAttr = attrs["string"]?.lowercased()
            let kind: ParameterKind
            if stringAttr == "true" {
                kind = .string
            } else if stringAttr == "false" {
                kind = .json
            } else {
                kind = parameterKind(function: functionName, parameter: paramName)
            }

            if kind == .string {
                let prefix = paramCount == 0 ? "{" : ","
                let header = prefix + OpenAIJSONValue.jsonStringLiteral(paramName) + ":\""
                emitArgDelta(index: callIndex, arguments: header, into: &events)
                state = .dsmlParamString(
                    functionName: functionName, callIndex: callIndex, paramCount: paramCount + 1)
            } else {
                state = .dsmlParamBuffered(
                    functionName: functionName, callIndex: callIndex, paramCount: paramCount,
                    paramName: paramName, kind: kind, valueBuffer: "")
            }
            return true

        case .close(let name, let endIndex) where name == "invoke":
            buffer.removeSubrange(buffer.startIndex..<endIndex)
            closeFunctionObject(callIndex: callIndex, paramCount: paramCount, into: &events)
            state = .dsmlInCalls
            return true

        case .close(let name, let endIndex) where name == "calls" || name == "function_calls":
            buffer.removeSubrange(buffer.startIndex..<endIndex)
            closeFunctionObject(callIndex: callIndex, paramCount: paramCount, into: &events)
            afterToolCall = true
            state = .text
            return true

        case .open(_, _, let endIndex), .close(_, let endIndex):
            buffer.removeSubrange(buffer.startIndex..<endIndex)
            return true

        case .notDSML:
            if let nextLT = buffer.dropFirst().firstIndex(of: "<") {
                buffer.removeSubrange(buffer.startIndex..<nextLT)
                return true
            }
            buffer.removeFirst()
            return !buffer.isEmpty
        }
    }

    private mutating func stepDSMLParamString(
        functionName: String, callIndex: Int, paramCount: Int,
        into events: inout [ToolCallStreamEvent]
    ) -> Bool {
        guard !buffer.isEmpty else { return false }

        if let closeRange = buffer.range(of: Self.dsmlClosePrefix, options: .literal) {
            if closeRange.lowerBound > buffer.startIndex {
                let safe = String(buffer[..<closeRange.lowerBound])
                buffer.removeSubrange(buffer.startIndex..<closeRange.lowerBound)
                emitArgDelta(
                    index: callIndex,
                    arguments: OpenAIJSONValue.escapeJSONStringContent(safe),
                    into: &events)
                return true
            }
            // Now `buffer` starts with `</｜DSML｜`.
            let afterPrefix = buffer.index(
                buffer.startIndex, offsetBy: Self.dsmlClosePrefix.count)
            if let gtIdx = buffer[afterPrefix...].firstIndex(of: ">") {
                let tagName = String(buffer[afterPrefix..<gtIdx])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if tagName == "parameter" {
                    buffer.removeSubrange(buffer.startIndex...gtIdx)
                    emitArgDelta(index: callIndex, arguments: "\"", into: &events)
                    state = .dsmlInInvoke(
                        name: functionName, callIndex: callIndex, paramCount: paramCount)
                    return true
                } else if tagName == "invoke" || tagName == "calls" || tagName == "function_calls" {
                    // Model omitted `</｜DSML｜ parameter>`; close quote and let `.dsmlInInvoke` handle the close tag.
                    emitArgDelta(index: callIndex, arguments: "\"", into: &events)
                    state = .dsmlInInvoke(
                        name: functionName, callIndex: callIndex, paramCount: paramCount)
                    return true
                } else {
                    // Literal text that happened to start with `</｜DSML｜`: consume only `<`
                    // so a later real `</｜DSML｜ parameter>` close tag is never swallowed.
                    buffer.removeFirst()
                    emitArgDelta(index: callIndex, arguments: "<", into: &events)
                    return true
                }
            }
            // No `>` yet: wait while suffix could still be a valid close tag name.
            let tail = buffer[afterPrefix...]
            if tail.count <= 32
                && tail.unicodeScalars.allSatisfy({ $0 == " " || $0 == "_" || $0.properties.isAlphabetic })
            {
                return false
            }
            // Not a valid close tag: emit `<` and continue.
            buffer.removeFirst()
            emitArgDelta(index: callIndex, arguments: "<", into: &events)
            return true
        }

        let holdBytes = Self.longestMatchingPrefixLength(
            of: Self.dsmlClosePrefix, atEndOf: buffer)
        let emitUTF8Count = buffer.utf8.count - holdBytes
        if emitUTF8Count > 0 {
            let cut = buffer.utf8.index(buffer.startIndex, offsetBy: emitUTF8Count)
            let safe = String(buffer[..<cut])
            buffer.removeSubrange(buffer.startIndex..<cut)
            emitArgDelta(
                index: callIndex,
                arguments: OpenAIJSONValue.escapeJSONStringContent(safe),
                into: &events)
        }
        return false
    }

    private mutating func stepDSMLParamBuffered(
        functionName: String, callIndex: Int, paramCount: Int, paramName: String,
        kind: ParameterKind, valueBuffer: String, into events: inout [ToolCallStreamEvent]
    ) -> Bool {
        guard !buffer.isEmpty else { return false }
        var accumulated = valueBuffer

        if let closeRange = buffer.range(of: Self.dsmlClosePrefix, options: .literal) {
            if closeRange.lowerBound > buffer.startIndex {
                accumulated.append(contentsOf: buffer[..<closeRange.lowerBound])
                buffer.removeSubrange(buffer.startIndex..<closeRange.lowerBound)
            }
            let afterPrefix = buffer.index(
                buffer.startIndex, offsetBy: Self.dsmlClosePrefix.count)
            if let gtIdx = buffer[afterPrefix...].firstIndex(of: ">") {
                let tagName = String(buffer[afterPrefix..<gtIdx])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if tagName == "parameter" {
                    buffer.removeSubrange(buffer.startIndex...gtIdx)
                    let jsonValue = Self.formatBufferedValue(accumulated, kind: kind)
                    let prefix = paramCount == 0 ? "{" : ","
                    let fragment =
                        prefix + OpenAIJSONValue.jsonStringLiteral(paramName) + ":" + jsonValue
                    emitArgDelta(index: callIndex, arguments: fragment, into: &events)
                    state = .dsmlInInvoke(
                        name: functionName, callIndex: callIndex, paramCount: paramCount + 1)
                    return true
                } else if tagName == "invoke" || tagName == "calls" || tagName == "function_calls" {
                    let jsonValue = Self.formatBufferedValue(accumulated, kind: kind)
                    let prefix = paramCount == 0 ? "{" : ","
                    let fragment =
                        prefix + OpenAIJSONValue.jsonStringLiteral(paramName) + ":" + jsonValue
                    emitArgDelta(index: callIndex, arguments: fragment, into: &events)
                    state = .dsmlInInvoke(
                        name: functionName, callIndex: callIndex, paramCount: paramCount + 1)
                    return true
                } else {
                    // Literal text that happened to start with `</｜DSML｜`: consume only `<`
                    // so a later real `</｜DSML｜ parameter>` close tag is never swallowed.
                    accumulated.append(buffer.removeFirst())
                    state = .dsmlParamBuffered(
                        functionName: functionName, callIndex: callIndex, paramCount: paramCount,
                        paramName: paramName, kind: kind, valueBuffer: accumulated)
                    return true
                }
            }
            let tail = buffer[afterPrefix...]
            if tail.count <= 32
                && tail.unicodeScalars.allSatisfy({ $0 == " " || $0 == "_" || $0.properties.isAlphabetic })
            {
                state = .dsmlParamBuffered(
                    functionName: functionName, callIndex: callIndex, paramCount: paramCount,
                    paramName: paramName, kind: kind, valueBuffer: accumulated)
                return false
            }
            accumulated.append(buffer.removeFirst())
            state = .dsmlParamBuffered(
                functionName: functionName, callIndex: callIndex, paramCount: paramCount,
                paramName: paramName, kind: kind, valueBuffer: accumulated)
            return true
        }

        let holdBytes = Self.longestMatchingPrefixLength(
            of: Self.dsmlClosePrefix, atEndOf: buffer)
        let moveUTF8Count = buffer.utf8.count - holdBytes
        if moveUTF8Count > 0 {
            let cut = buffer.utf8.index(buffer.startIndex, offsetBy: moveUTF8Count)
            accumulated.append(contentsOf: buffer[..<cut])
            buffer.removeSubrange(buffer.startIndex..<cut)
        }
        state = .dsmlParamBuffered(
            functionName: functionName, callIndex: callIndex, paramCount: paramCount,
            paramName: paramName, kind: kind, valueBuffer: accumulated)
        return false
    }

    // MARK: - Helpers

    private mutating func closeFunctionObject(
        callIndex: Int, paramCount: Int, into events: inout [ToolCallStreamEvent]
    ) {
        emitArgDelta(index: callIndex, arguments: paramCount == 0 ? "{}" : "}", into: &events)
    }

    private func emitArgDelta(
        index: Int, arguments: String, into events: inout [ToolCallStreamEvent]
    ) {
        guard !arguments.isEmpty else { return }
        if case .toolCallArgumentsDelta(let lastIdx, let existing) = events.last, lastIdx == index {
            events[events.count - 1] = .toolCallArgumentsDelta(
                index: index, arguments: existing + arguments)
        } else {
            events.append(.toolCallArgumentsDelta(index: index, arguments: arguments))
        }
    }

    private func parameterKind(function: String, parameter: String) -> ParameterKind {
        parameterTypes[function]?[parameter] ?? .auto
    }

    private static func extractParameterTypes(from tools: [OpenAIToolDefinition])
        -> [String: [String: ParameterKind]]
    {
        var result: [String: [String: ParameterKind]] = [:]
        for tool in tools {
            guard case .object(let params) = tool.function.parameters,
                case .object(let properties) = params["properties"]
            else {
                continue
            }
            var kinds: [String: ParameterKind] = [:]
            for (propName, propVal) in properties {
                guard case .object(let propObj) = propVal, let typeVal = propObj["type"] else {
                    continue
                }
                switch typeVal {
                case .string("string"):
                    kinds[propName] = .string
                case .string("integer"), .string("number"), .string("boolean"),
                    .string("array"), .string("object"), .string("null"):
                    kinds[propName] = .json
                case .array(let types):
                    let names = types.compactMap { item -> String? in
                        if case .string(let s) = item { return s }
                        return nil
                    }
                    if Set(names) == ["string", "null"] {
                        kinds[propName] = .nullableString
                    } else if names == ["string"] {
                        kinds[propName] = .string
                    } else {
                        kinds[propName] = .auto
                    }
                default:
                    kinds[propName] = .auto
                }
            }
            result[tool.function.name] = kinds
        }
        return result
    }

    private static func formatBufferedValue(_ raw: String, kind: ParameterKind) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        switch kind {
        case .string:
            return OpenAIJSONValue.jsonStringLiteral(raw)
        case .nullableString:
            if trimmed == "null" { return "null" }
            return OpenAIJSONValue.jsonStringLiteral(raw)
        case .json:
            if !trimmed.isEmpty,
                (try? JSONDecoder().decode(OpenAIJSONValue.self, from: Data(trimmed.utf8))) != nil
            {
                return trimmed
            }
            return OpenAIJSONValue.jsonStringLiteral(raw)
        case .auto:
            if !trimmed.isEmpty,
                let decoded = try? JSONDecoder().decode(
                    OpenAIJSONValue.self, from: Data(trimmed.utf8))
            {
                switch decoded {
                case .null, .bool, .int, .double, .array, .object:
                    return trimmed
                case .string:
                    return OpenAIJSONValue.jsonStringLiteral(raw)
                }
            }
            return OpenAIJSONValue.jsonStringLiteral(raw)
        }
    }

    private static func dropPrefixUTF8(_ byteCount: Int, from text: inout String) {
        let cut = text.utf8.index(text.startIndex, offsetBy: byteCount)
        text.removeSubrange(text.startIndex..<cut)
    }

    private static func stripOneLeadingNewline(_ text: String) -> String {
        let bytes = Array(text.utf8)
        if bytes.count >= 2, bytes[0] == 0x0D, bytes[1] == 0x0A {
            let cut = text.utf8.index(text.startIndex, offsetBy: 2)
            return String(text[cut...])
        }
        if bytes.first == 0x0A {
            let cut = text.utf8.index(text.startIndex, offsetBy: 1)
            return String(text[cut...])
        }
        return text
    }

    private static func stripOneTrailingNewline(_ text: String) -> String {
        let bytes = Array(text.utf8)
        if bytes.count >= 2, bytes[bytes.count - 2] == 0x0D, bytes[bytes.count - 1] == 0x0A {
            let cut = text.utf8.index(text.startIndex, offsetBy: bytes.count - 2)
            return String(text[..<cut])
        }
        if bytes.last == 0x0A {
            let cut = text.utf8.index(text.startIndex, offsetBy: bytes.count - 1)
            return String(text[..<cut])
        }
        return text
    }

    private static func stripTemplateNewlines(_ text: String) -> String {
        stripOneTrailingNewline(stripOneLeadingNewline(text))
    }

    private static func skipLeadingWhitespaceIndex(in text: String) -> String.Index {
        var idx = text.startIndex
        while idx < text.endIndex, text[idx].unicodeScalars.allSatisfy(Self.isWhitespace) {
            idx = text.index(after: idx)
        }
        return idx
    }

    private static func isWhitespace(_ scalar: Unicode.Scalar) -> Bool {
        scalar == " " || scalar == "\t" || scalar == "\n" || scalar == "\r"
    }

    /// Length in UTF-8 bytes of the longest non-empty proper prefix of `tag` matching
    /// a suffix of `text`. Every tag begins with ASCII `<` (`0x3C`), which never occurs
    /// inside a multi-byte UTF-8 sequence, so the cut offset is always a valid scalar boundary.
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

    /// Parse `key="value"` / `key='value'` attributes from a DSML open tag body.
    private static func parseXMLAttributes(_ input: String) -> [String: String] {
        var attrs: [String: String] = [:]
        var idx = input.startIndex
        while idx < input.endIndex {
            while idx < input.endIndex, input[idx].isWhitespace {
                idx = input.index(after: idx)
            }
            guard idx < input.endIndex else { break }
            let keyStart = idx
            while idx < input.endIndex, input[idx] != "=", !input[idx].isWhitespace {
                idx = input.index(after: idx)
            }
            let key = String(input[keyStart..<idx])
            while idx < input.endIndex, input[idx].isWhitespace {
                idx = input.index(after: idx)
            }
            guard idx < input.endIndex, input[idx] == "=" else {
                if idx < input.endIndex { idx = input.index(after: idx) }
                continue
            }
            idx = input.index(after: idx)
            while idx < input.endIndex, input[idx].isWhitespace {
                idx = input.index(after: idx)
            }
            guard idx < input.endIndex else { break }
            let quote = input[idx]
            if quote == "\"" || quote == "'" {
                idx = input.index(after: idx)
                let valStart = idx
                while idx < input.endIndex, input[idx] != quote {
                    idx = input.index(after: idx)
                }
                let rawVal = String(input[valStart..<idx])
                attrs[key] = unescapeXMLAttribute(rawVal)
                if idx < input.endIndex {
                    idx = input.index(after: idx)
                }
            } else {
                let valStart = idx
                while idx < input.endIndex, !input[idx].isWhitespace {
                    idx = input.index(after: idx)
                }
                attrs[key] = unescapeXMLAttribute(String(input[valStart..<idx]))
            }
        }
        return attrs
    }

    private static func unescapeXMLAttribute(_ value: String) -> String {
        guard value.contains("&") else { return value }
        return value
            .replacingOccurrences(of: "&quot;", with: "\"")
            .replacingOccurrences(of: "&apos;", with: "'")
            .replacingOccurrences(of: "&lt;", with: "<")
            .replacingOccurrences(of: "&gt;", with: ">")
            .replacingOccurrences(of: "&amp;", with: "&")
    }
}

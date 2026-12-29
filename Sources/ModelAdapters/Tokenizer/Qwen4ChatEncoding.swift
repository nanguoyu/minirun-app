import Foundation

/// The `reasoning_effort` of Qwen4's chat encoder.
///
/// Every level is written into the conversation as a system turn of its own,
/// "Reasoning effort is set to <level>.", ahead of every other message. The
/// publisher's default (no `reasoning_effort`, no `enable_thinking`) is
/// `high`, and renders byte for byte as `high` does. `off` also closes the
/// think block in the generation prompt, so the model answers at once.
public enum Qwen4ReasoningEffort: String, CaseIterable, Sendable {
    case xhigh
    case high
    case low
    case off

    /// What the publisher's encoder uses when no effort is given.
    public static let publisherDefault: Qwen4ReasoningEffort = .high

    var instruction: String { "Reasoning effort is set to \(rawValue)." }
}

/// A historical function tool call on an assistant turn in Qwen4's chat encoder.
public struct Qwen4ToolCall: Equatable, Sendable {
    public let id: String?
    public let name: String
    /// Raw JSON arguments string (e.g. `{"city":"Paris"}`).
    public let arguments: String

    public init(id: String? = nil, name: String, arguments: String) {
        self.id = id
        self.name = name
        self.arguments = arguments
    }
}

/// One message of a Qwen4 text chat.
public struct Qwen4ChatMessage: Equatable, Sendable {
    public enum Role: String, Sendable {
        case system
        case user
        case assistant
        case tool
    }

    public let role: Role
    public let content: String
    /// An assistant turn's `reasoning_content`, rendered inside its think
    /// block. Ignored for the other roles, as the publisher ignores it.
    public let reasoning: String?
    /// Historical function tool calls on an assistant turn.
    public let toolCalls: [Qwen4ToolCall]?
    /// Tool call identifier on a `.tool` result turn (used to reorder contiguous
    /// tool responses to match the preceding assistant turn's `toolCalls`).
    public let toolCallID: String?
    /// Optional tool name on a `.tool` result turn.
    public let name: String?

    public init(
        role: Role,
        content: String,
        reasoning: String? = nil,
        toolCalls: [Qwen4ToolCall]? = nil,
        toolCallID: String? = nil,
        name: String? = nil
    ) {
        self.role = role
        self.content = content
        self.reasoning = reasoning
        self.toolCalls = toolCalls
        self.toolCallID = toolCallID
        self.name = name
    }

    public static func system(_ text: String) -> Self { Self(role: .system, content: text) }
    public static func user(_ text: String) -> Self { Self(role: .user, content: text) }
    public static func assistant(
        _ text: String, reasoning: String? = nil, toolCalls: [Qwen4ToolCall]? = nil
    ) -> Self {
        Self(role: .assistant, content: text, reasoning: reasoning, toolCalls: toolCalls)
    }
    public static func tool(
        _ text: String, toolCallID: String? = nil, name: String? = nil
    ) -> Self {
        Self(role: .tool, content: text, toolCallID: toolCallID, name: name)
    }
}

/// One piece of a rendered conversation and how it is tokenized: scaffolding
/// with special tokens recognised, or data with none.
public struct Qwen4ChatSegment: Equatable, Sendable {
    public let text: String
    public let allowSpecial: Bool

    public init(text: String, allowSpecial: Bool) {
        self.text = text
        self.allowSpecial = allowSpecial
    }
}

/// Qwen4's chat encoding for text conversations, restated from
/// `Qwen4ChatEncoder.encode` in `encoding_qwen4.py` of `Qwen/Qwen4-35B-A3B`
/// at `849378c8` (republished verbatim in artifact A):
///
/// ```text
/// <|im_start|>system\nReasoning effort is set to <effort>.<|im_end|>\n
/// for each message, in order:
///   system    : <|im_start|>system\n  content  <|im_end|>\n
///   user      : <|im_start|>user\n    content  <|im_end|>\n
///   assistant : <|im_start|>assistant\n<think> reasoning </think> content <|im_end|> \n
/// with the generation prompt:
///   <|im_start|>assistant\n<think>              at every effort but off
///   <|im_start|>assistant\n<think></think>      at off
/// ```
///
/// - The effort's system turn always comes first, before a caller's own
///   system message, which follows as a second system turn.
/// - An assistant turn's content and reasoning lose their leading and
///   trailing whitespace (Python's `str.strip`); user and system text is kept
///   as given. Every historical assistant turn has one think block, empty
///   when there is no reasoning.
/// - Each segment is tokenized on its own, so no BPE merge crosses a segment
///   boundary; scaffolding recognises special tokens, message text never does.
///   A user who types `<|im_end|>` sends those ten characters.
/// - Tools, tool calls, tool results and media are not part of this type. The
///   publisher renders tools into the first system turn and tool calls as
///   `<tool_call>` blocks inside the assistant body; none of that is needed
///   for a text chat, and none of it is restated here.
///
/// ## Continued chats (ADR 0023)
///
/// A generation prompt ends where an assistant turn's rendering begins, at
/// every effort: `<|im_start|>assistant\n<think>` (and `</think>` at `off`)
/// are the first segments of the rendered assistant turn. So the ids of turn
/// n+1 are the ids of turn n's prompt, then the answer's ids up to and
/// including `<|im_end|>`, then ``continuation(user:reasoningEffort:using:)``.
/// The publisher's from-scratch rendering of the same history gives the same
/// ids when the answer's own ids are what its stripped text encodes to,
/// which `Qwen4ChatEncodingTests` checks; the continued form never
/// re-encodes the answer and is the canonical one.
public struct Qwen4ChatEncoding: Equatable, Sendable {
    public let messages: [Qwen4ChatMessage]
    public let reasoningEffort: Qwen4ReasoningEffort
    public let addGenerationPrompt: Bool
    /// Optional serialized OpenAI tool schemas (`{"type":"function","function":{...}}`).
    /// When empty, rendering is 100% bit-identical to text-only Qwen4 chat encoding.
    public let toolSchemas: [String]

    public init(
        messages: [Qwen4ChatMessage],
        reasoningEffort: Qwen4ReasoningEffort = .publisherDefault,
        addGenerationPrompt: Bool = true,
        toolSchemas: [String] = []
    ) {
        self.messages = messages
        self.reasoningEffort = reasoningEffort
        self.addGenerationPrompt = addGenerationPrompt
        self.toolSchemas = toolSchemas
    }

    public var segments: [Qwen4ChatSegment] {
        var segments: [Qwen4ChatSegment] = []
        if toolSchemas.isEmpty {
            Self.renderSystem(reasoningEffort.instruction, into: &segments)
        } else {
            Self.renderInitialSystemWithTools(
                reasoningEffort.instruction, toolSchemas: toolSchemas, into: &segments)
        }
        let orderedMessages = Self.reorderToolMessages(messages, precedingToolCalls: nil)
        for message in orderedMessages {
            Self.renderMessage(message, into: &segments)
        }
        if addGenerationPrompt { Self.renderGenerationPrompt(reasoningEffort, into: &segments) }
        return segments
    }

    /// Encode continuation segments following `<|im_end|>` for one or more trailing
    /// messages (system/user/assistant/tool) plus the generation prompt.
    public static func continuationSegments(
        remainingMessages: [Qwen4ChatMessage],
        reasoningEffort: Qwen4ReasoningEffort,
        precedingToolCalls: [Qwen4ToolCall]? = nil
    ) -> [Qwen4ChatSegment] {
        guard !remainingMessages.isEmpty else { return [] }
        var segments: [Qwen4ChatSegment] = []
        scaffold("\n", into: &segments)
        let ordered = reorderToolMessages(
            remainingMessages, precedingToolCalls: precedingToolCalls)
        for message in ordered {
            renderMessage(message, into: &segments)
        }
        renderGenerationPrompt(reasoningEffort, into: &segments)
        return segments
    }

    /// Encode continuation token IDs following `<|im_end|>` for arbitrary trailing messages.
    public static func encodeContinuation(
        remainingMessages: [Qwen4ChatMessage],
        reasoningEffort: Qwen4ReasoningEffort,
        precedingToolCalls: [Qwen4ToolCall]? = nil,
        using tokenizer: Qwen4Tokenizer
    ) throws -> [Int] {
        try encode(
            continuationSegments(
                remainingMessages: remainingMessages,
                reasoningEffort: reasoningEffort,
                precedingToolCalls: precedingToolCalls),
            using: tokenizer)
    }

    /// The conversation as one string (`render_string`). Not for tokenizing:
    /// the ids come from the segments, each with its own rule.
    public var rendered: String { segments.map(\.text).joined() }

    public func encode(using tokenizer: Qwen4Tokenizer) throws -> [Int] {
        try Self.encode(segments, using: tokenizer)
    }

    /// The ids that follow the `<|im_end|>` closing the previous answer, for
    /// one more user turn: the newline after it, the user turn and the
    /// generation prompt.
    public static func continuation(
        user text: String, reasoningEffort: Qwen4ReasoningEffort = .publisherDefault,
        using tokenizer: Qwen4Tokenizer
    ) throws -> [Int] {
        try continuation(
            user: text, reasoningEffort: reasoningEffort, injectEffortSystemTurn: false,
            using: tokenizer)
    }

    /// The ids that follow the `<|im_end|>` closing the previous answer,
    /// optionally injecting a mid-chat system turn announcing a changed
    /// `reasoningEffort` before the user turn and generation prompt.
    public static func continuation(
        user text: String, reasoningEffort: Qwen4ReasoningEffort = .publisherDefault,
        injectEffortSystemTurn: Bool,
        using tokenizer: Qwen4Tokenizer
    ) throws -> [Int] {
        var segments: [Qwen4ChatSegment] = []
        scaffold("\n", into: &segments)
        if injectEffortSystemTurn {
            renderSystem(reasoningEffort.instruction, into: &segments)
        }
        renderUser(text, into: &segments)
        renderGenerationPrompt(reasoningEffort, into: &segments)
        return try encode(segments, using: tokenizer)
    }

    static func encode(_ segments: [Qwen4ChatSegment], using tokenizer: Qwen4Tokenizer) throws
        -> [Int]
    {
        var ids: [Int] = []
        for segment in segments {
            ids += try tokenizer.encode(segment.text, allowSpecial: segment.allowSpecial)
        }
        return ids
    }

    // MARK: - Rendering, as `encoding_qwen4.py` does it

    private static func scaffold(_ text: String, into segments: inout [Qwen4ChatSegment]) {
        if !text.isEmpty { segments.append(Qwen4ChatSegment(text: text, allowSpecial: true)) }
    }

    private static func data(_ text: String, into segments: inout [Qwen4ChatSegment]) {
        if !text.isEmpty { segments.append(Qwen4ChatSegment(text: text, allowSpecial: false)) }
    }

    private static func renderMessage(
        _ message: Qwen4ChatMessage, into segments: inout [Qwen4ChatSegment]
    ) {
        switch message.role {
        case .system:
            renderSystem(message.content, into: &segments)
        case .user:
            renderUser(message.content, into: &segments)
        case .assistant:
            renderAssistant(
                message.content,
                reasoning: message.reasoning,
                toolCalls: message.toolCalls,
                into: &segments)
        case .tool:
            renderTool(message.content, into: &segments)
        }
    }

    private static func renderInitialSystemWithTools(
        _ instruction: String,
        toolSchemas: [String],
        into segments: inout [Qwen4ChatSegment]
    ) {
        scaffold("<|im_start|>system\n", into: &segments)
        data(
            instruction
                + "\n\n# Tools\n\n"
                + "You may call one or more functions to assist with the user query.\n\n"
                + "You are provided with function signatures within <tools></tools> XML tags:\n"
                + "<tools>\n",
            into: &segments)
        data(toolSchemas.joined(separator: "\n"), into: &segments)
        data(
            "\n</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            into: &segments)
        scaffold("<tool_call>", into: &segments)
        data(
            "\n<function={function-name}>\n"
                + "<parameter={parameter-name}>\n"
                + "{parameter-value}\n"
                + "</parameter>\n"
                + "</function>\n",
            into: &segments)
        scaffold("</tool_call>", into: &segments)
        scaffold("<|im_end|>\n", into: &segments)
    }

    private static func renderSystem(_ content: String, into segments: inout [Qwen4ChatSegment]) {
        scaffold("<|im_start|>system\n", into: &segments)
        data(content, into: &segments)
        scaffold("<|im_end|>\n", into: &segments)
    }

    private static func renderUser(_ content: String, into segments: inout [Qwen4ChatSegment]) {
        scaffold("<|im_start|>user\n", into: &segments)
        data(content, into: &segments)
        scaffold("<|im_end|>\n", into: &segments)
    }

    private static func renderTool(_ content: String, into segments: inout [Qwen4ChatSegment]) {
        scaffold("<|im_start|>tool\n", into: &segments)
        data(content, into: &segments)
        scaffold("\n<|im_end|>\n", into: &segments)
    }

    private static func renderAssistant(
        _ content: String,
        reasoning: String?,
        toolCalls: [Qwen4ToolCall]? = nil,
        into segments: inout [Qwen4ChatSegment]
    ) {
        scaffold("<|im_start|>assistant\n", into: &segments)
        scaffold("<think>", into: &segments)
        data(pythonStrip(reasoning ?? ""), into: &segments)
        scaffold("</think>", into: &segments)
        let strippedContent = pythonStrip(content)
        data(strippedContent, into: &segments)
        if let calls = toolCalls, !calls.isEmpty {
            for (idx, call) in calls.enumerated() {
                if !strippedContent.isEmpty || idx > 0 {
                    data("\n", into: &segments)
                }
                scaffold("<tool_call>", into: &segments)
                var body = "\n<function=\(call.name)>"
                for (key, value) in Qwen4ToolArgumentFormatter.parseParameters(call.arguments) {
                    body += "\n<parameter=\(key)>\n\(value.qwenXMLValue)\n</parameter>"
                }
                body += "\n</function>\n"
                data(body, into: &segments)
                scaffold("</tool_call>", into: &segments)
            }
        }
        scaffold("<|im_end|>", into: &segments)
        scaffold("\n", into: &segments)
    }

    private static func renderGenerationPrompt(
        _ effort: Qwen4ReasoningEffort, into segments: inout [Qwen4ChatSegment]
    ) {
        scaffold("<|im_start|>assistant\n", into: &segments)
        scaffold("<think>", into: &segments)
        if effort == .off { scaffold("</think>", into: &segments) }
    }

    /// Reorders contiguous `.tool` runs to match the preceding assistant turn's `toolCalls`
    /// IDs when every explicit `toolCallID` in the run resolves cleanly.
    static func reorderToolMessages(
        _ messages: [Qwen4ChatMessage],
        precedingToolCalls: [Qwen4ToolCall]?
    ) -> [Qwen4ChatMessage] {
        var result: [Qwen4ChatMessage] = []
        result.reserveCapacity(messages.count)
        var lastAssistantCalls = precedingToolCalls
        var index = 0
        while index < messages.count {
            let msg = messages[index]
            if msg.role == .tool {
                var end = index + 1
                while end < messages.count, messages[end].role == .tool {
                    end += 1
                }
                let run = Array(messages[index..<end])
                if let calls = lastAssistantCalls, !calls.isEmpty {
                    let order = toolCallOrderMap(calls.map(\.id))
                    if let order,
                        run.allSatisfy({ item in
                            guard let id = item.toolCallID, !id.isEmpty else { return false }
                            return order[id] != nil
                        })
                    {
                        let sorted = run.enumerated().sorted { lhs, rhs in
                            let lOrder = order[lhs.element.toolCallID!]!
                            let rOrder = order[rhs.element.toolCallID!]!
                            if lOrder != rOrder { return lOrder < rOrder }
                            return lhs.offset < rhs.offset
                        }.map(\.element)
                        result.append(contentsOf: sorted)
                    } else {
                        result.append(contentsOf: run)
                    }
                } else {
                    result.append(contentsOf: run)
                }
                lastAssistantCalls = nil
                index = end
            } else {
                result.append(msg)
                lastAssistantCalls = (msg.role == .assistant) ? msg.toolCalls : nil
                index += 1
            }
        }
        return result
    }

    private static func toolCallOrderMap(_ ids: [String?]) -> [String: Int]? {
        var map: [String: Int] = [:]
        for (idx, maybeID) in ids.enumerated() {
            guard let id = maybeID, !id.isEmpty else { continue }
            if map[id] == nil {
                map[id] = idx
            }
        }
        return map.isEmpty ? nil : map
    }

    /// Python's `str.isspace`: Unicode White_Space and the four information
    /// separators U+001C to U+001F, which Python also counts.
    static func isPythonSpace(_ scalar: Unicode.Scalar) -> Bool {
        Qwen4Tokenizer.isWhiteSpace(scalar.value) || (0x1C...0x1F).contains(scalar.value)
    }

    /// Python's `str.strip()` with no argument.
    public static func pythonStrip(_ text: String) -> String {
        let scalars = text.unicodeScalars
        guard let first = scalars.firstIndex(where: { !isPythonSpace($0) }),
            let last = scalars.lastIndex(where: { !isPythonSpace($0) })
        else { return "" }
        return String(scalars[first...last])
    }
}

/// Deterministic JSON argument parser/formatter shared by `Qwen4ChatEncoding` and
/// `DeepSeekV41NoThinkingChatPrompt` (avoids `NSNumber`/`CFBoolean` bridging ambiguity).
enum Qwen4ToolArgumentFormatter {
    enum Value: Decodable, Equatable {
        case null
        case bool(Bool)
        case int(Int64)
        case double(Double)
        case string(String)
        case array([Value])
        case object([String: Value])

        init(from decoder: Decoder) throws {
            let container = try decoder.singleValueContainer()
            if container.decodeNil() {
                self = .null
            } else if let bool = try? container.decode(Bool.self) {
                self = .bool(bool)
            } else if let int = try? container.decode(Int64.self) {
                self = .int(int)
            } else if let double = try? container.decode(Double.self) {
                self = .double(double)
            } else if let string = try? container.decode(String.self) {
                self = .string(string)
            } else if let array = try? container.decode([Value].self) {
                self = .array(array)
            } else if let object = try? container.decode([String: Value].self) {
                self = .object(object)
            } else {
                throw DecodingError.dataCorruptedError(
                    in: container, debugDescription: "Unsupported JSON value")
            }
        }

        var isString: Bool {
            if case .string = self { return true }
            return false
        }

        var qwenXMLValue: String {
            if case .string(let s) = self { return s }
            return compactJSONString()
        }

        var dsmlValue: (text: String, isString: Bool) {
            if case .string(let s) = self { return (s, true) }
            return (compactJSONString(), false)
        }

        func compactJSONString() -> String {
            switch self {
            case .null: return "null"
            case .bool(let v): return v ? "true" : "false"
            case .int(let v): return String(v)
            case .double(let v):
                guard v.isFinite else { return "null" }
                if let data = try? JSONEncoder().encode([v]),
                    let raw = String(data: data, encoding: .utf8),
                    raw.count >= 2
                {
                    return String(raw.dropFirst().dropLast())
                }
                return String(v)
            case .string(let v):
                return Self.jsonStringLiteral(v)
            case .array(let items):
                return "[" + items.map { $0.compactJSONString() }.joined(separator: ",") + "]"
            case .object(let map):
                let pairs = map.keys.sorted().map { key in
                    Self.jsonStringLiteral(key) + ":" + map[key]!.compactJSONString()
                }
                return "{" + pairs.joined(separator: ",") + "}"
            }
        }

        private static func jsonStringLiteral(_ value: String) -> String {
            var out = "\""
            for scalar in value.unicodeScalars {
                switch scalar.value {
                case 0x22: out.append("\\\"")
                case 0x5C: out.append("\\\\")
                case 0x08: out.append("\\b")
                case 0x0C: out.append("\\f")
                case 0x0A: out.append("\\n")
                case 0x0D: out.append("\\r")
                case 0x09: out.append("\\t")
                case 0x00..<0x20:
                    let hex = String(scalar.value, radix: 16, uppercase: false)
                    out.append("\\u" + String(repeating: "0", count: max(0, 4 - hex.count)) + hex)
                default:
                    out.unicodeScalars.append(scalar)
                }
            }
            out.append("\"")
            return out
        }
    }

    static func parseParameters(_ argumentsJSON: String) -> [(String, Value)] {
        let trimmed = argumentsJSON.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
            let parsed = try? JSONDecoder().decode(Value.self, from: Data(trimmed.utf8)),
            case .object(let dict) = parsed
        else {
            return []
        }
        return dict.keys.sorted().map { ($0, dict[$0]!) }
    }
}

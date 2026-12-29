import Foundation

/// The V4.1 text-chat controls this runner uses.
///
/// Taken from the container's own `encoding.py` at
/// `deepseek-ai/DeepSeek-V4.1-Flash@df42c109`, which the publication carries
/// beside the weights, and unchanged for this subset at `314113f8`
/// (`Tests/Fixtures/deepseek-v41/chat-encoding.json`). The set is V4's four plus `<｜System｜>`: V4.1 supports a
/// *mid-conversation* system message, which is rendered with its own token and
/// which — this is the part a port gets wrong — then behaves like a user message
/// for the purpose of appending the assistant header.
///
/// Everything else `encoding.py` can render is deliberately absent: DSML tool
/// calls, the numeric reasoning-effort prefix, the six task tokens, the latest
/// reminder, and every image form have additional framing and parsing rules that
/// cannot be inferred from this safe subset. `DeepSeekV4ChatControl` made the
/// same choice for the same reason.
public enum DeepSeekV41ChatControl: String, CaseIterable, Sendable {
    case beginningOfSentence = "<｜begin▁of▁sentence｜>"
    case endOfSentence = "<｜end▁of▁sentence｜>"
    case system = "<｜System｜>"
    case user = "<｜User｜>"
    case assistant = "<｜Assistant｜>"
    case thinkingEnd = "</think>"
}

/// DeepSeek V4.1's official text-only chat rendering with thinking disabled.
///
/// `encode_messages(messages, thinking_mode="chat")` for the text path, read off
/// `encoding.py`'s `_encode_messages_text` and `render_message`:
///
/// ```text
/// bos
/// consecutive user messages are first merged into one, their texts joined
/// by a blank line ("\n\n") -- `merge_tool_messages`, which runs on every
/// conversation, not only on one with tools
/// for each message:
///     system  at index 0 : <｜System｜> content        (`render_message` puts
///                                                       the token first when
///                                                       the opening message is
///                                                       a system one)
///     system  later      : <｜System｜> content
///     user               : <｜User｜> content
///     assistant          : content + eos
///     after a user (or a mid-conversation system), when an assistant turn
///     follows or one is being asked for:  <｜Assistant｜> </think>
/// ```
///
/// which, for a single user turn, is exactly what V4's renderer produces:
/// `bos`, `<｜User｜>`, the text, `<｜Assistant｜>`, `</think>`. That the two
/// agree at one turn is a fact about the templates and not an assumption: this
/// type states V4.1's rules independently, and `DeepSeekV41ChatPromptTests`
/// holds the rendering to what upstream's own `encoding.py` renders, at both
/// `df42c109` and `314113f8`, for every conversation in
/// `Tests/Fixtures/deepseek-v41/chat-encoding.json`
/// (`Tools/v41_flash/make_chat_encoding_fixture.py`).
///
/// Message text is never allowed to carry a control. `encoding.py` renders a
/// typed `<｜User｜>` into its prompt string as text, and the tokenizer that
/// reads that string would turn it into the control; ``encode(using:)``
/// refuses instead, through ``DeepSeekV4Vocabulary/encode(_:)``.
public struct DeepSeekV41NoThinkingChatPrompt: Equatable, Sendable {
    public static let dsmlMarker = "\u{FF5C}DSML\u{FF5C}"

    public enum Role: String, Sendable {
        case system
        case user
        case assistant
        case tool
    }

    public struct ToolCall: Equatable, Sendable {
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

    public struct Message: Equatable, Sendable {
        public let role: Role
        public let content: String
        public let toolCalls: [ToolCall]?
        public let toolCallID: String?
        public let name: String?

        public init(
            role: Role,
            content: String,
            toolCalls: [ToolCall]? = nil,
            toolCallID: String? = nil,
            name: String? = nil
        ) {
            self.role = role
            self.content = content
            self.toolCalls = toolCalls
            self.toolCallID = toolCallID
            self.name = name
        }
    }

    public let messages: [Message]
    public let addAssistantGenerationPrefix: Bool
    /// Optional serialized OpenAI tool schemas (`{"type":"function","function":{...}}`).
    /// When empty, rendering is 100% bit-identical to text-only DeepSeek V4.1 chat encoding.
    public let toolSchemas: [String]

    public init(
        messages: [Message],
        addAssistantGenerationPrefix: Bool = true,
        toolSchemas: [String] = []
    ) {
        self.messages = messages
        self.addAssistantGenerationPrefix = addAssistantGenerationPrefix
        self.toolSchemas = toolSchemas
    }

    private enum Segment {
        case text(String)
        case scaffolding(String)
        case control(DeepSeekV41ChatControl)
    }

    public var rendered: String {
        segments.map {
            switch $0 {
            case .text(let value), .scaffolding(let value): return value
            case .control(let value): return value.rawValue
            }
        }.joined()
    }

    public func encode(using vocabulary: DeepSeekV4Vocabulary) throws -> [Int] {
        var ids: [Int] = []
        for segment in segments {
            switch segment {
            case .text(let value):
                ids.append(contentsOf: try vocabulary.encode(value))
            case .scaffolding(let value):
                ids.append(contentsOf: try vocabulary.encodeScaffolding(value))
            case .control(let value):
                ids.append(try vocabulary.id(for: value.rawValue))
            }
        }
        return ids
    }

    /// Reordered and merged message entry for rendering.
    private enum NormalizedTurn {
        case system(String)
        case user(parts: [UserPart])
        case assistant(content: String, toolCalls: [ToolCall]?)

        enum UserPart {
            case userText(String)
            case toolResult(String)
        }

        var role: Role {
            switch self {
            case .system: return .system
            case .user: return .user
            case .assistant: return .assistant
            }
        }
    }

    /// Reorder contiguous `.tool` runs against the preceding assistant's `toolCalls` IDs,
    /// wrap `.tool` results as `<tool_result>...</tool_result>`, and merge consecutive
    /// `.user`/`.tool` turns into a single `<｜User｜>` turn joined by `"\n\n"`.
    private var normalizedTurns: [NormalizedTurn] {
        let reordered = Self.reorderToolMessages(messages)
        var turns: [NormalizedTurn] = []
        for message in reordered {
            switch message.role {
            case .system:
                turns.append(.system(message.content))
            case .assistant:
                turns.append(.assistant(content: message.content, toolCalls: message.toolCalls))
            case .user:
                if case .user(var parts) = turns.last {
                    parts.append(.userText(message.content))
                    turns[turns.count - 1] = .user(parts: parts)
                } else {
                    turns.append(.user(parts: [.userText(message.content)]))
                }
            case .tool:
                if case .user(var parts) = turns.last {
                    parts.append(.toolResult(message.content))
                    turns[turns.count - 1] = .user(parts: parts)
                } else {
                    turns.append(.user(parts: [.toolResult(message.content)]))
                }
            }
        }
        if !toolSchemas.isEmpty {
            if case .system = turns.first {
                // Tools block will be appended to the leading system turn below.
            } else {
                turns.insert(.system(""), at: 0)
            }
        }
        return turns
    }

    private var segments: [Segment] {
        var result: [Segment] = [.control(.beginningOfSentence)]
        let turns = normalizedTurns
        for (index, turn) in turns.enumerated() {
            switch turn {
            case .system(let content):
                // `render_message` emits the token for every system message:
                // at index 0 as `SYSTEM_SP_TOKEN if index == 0 and (... or
                // role == "system")`, later as the mid-conversation marker.
                result.append(.control(.system))
                if !content.isEmpty { result.append(.text(content)) }
                if index == 0 && !toolSchemas.isEmpty {
                    result.append(.scaffolding("\n\n"))
                    Self.appendToolsBlock(toolSchemas, to: &result)
                }

            case .user(let parts):
                result.append(.control(.user))
                if parts.allSatisfy({
                    if case .userText = $0 { return true }
                    return false
                }) {
                    // Pure text user turn(s): join into one `.text` segment so BPE merges
                    // across `"\n\n"` stay 100% bit-identical to text-only DeepSeek V4.1.
                    let joined = parts.map { part -> String in
                        if case .userText(let t) = part { return t }
                        return ""
                    }.joined(separator: "\n\n")
                    if !joined.isEmpty { result.append(.text(joined)) }
                } else {
                    for (partIdx, part) in parts.enumerated() {
                        if partIdx > 0 {
                            result.append(.scaffolding("\n\n"))
                        }
                        switch part {
                        case .userText(let text):
                            if !text.isEmpty { result.append(.text(text)) }
                        case .toolResult(let content):
                            result.append(.scaffolding("<tool_result>"))
                            if !content.isEmpty { result.append(.text(content)) }
                            result.append(.scaffolding("</tool_result>"))
                        }
                    }
                }

            case .assistant(let content, let toolCalls):
                if !content.isEmpty { result.append(.text(content)) }
                if let calls = toolCalls, !calls.isEmpty {
                    Self.appendAssistantToolCalls(calls, to: &result)
                }
                result.append(.control(.endOfSentence))
            }

            let nextRole = index + 1 < turns.count ? turns[index + 1].role : nil
            let opensAssistant = turn.role == .user
                || (turn.role == .system && index > 0)
            if opensAssistant,
                nextRole == .assistant || (nextRole == nil && addAssistantGenerationPrefix)
            {
                result.append(.control(.assistant))
                result.append(.control(.thinkingEnd))
            }
        }
        return result
    }

    private static func appendToolsBlock(_ schemas: [String], to segments: inout [Segment]) {
        let d = dsmlMarker
        let header =
            "## Tools\n\n"
            + "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<\(d) calls>\" block like the following:\n\n"
            + "<\(d) calls>\n"
            + "<\(d) invoke name=\"$TOOL_NAME\">\n"
            + "<\(d) parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</\(d) parameter>\n"
            + "...\n"
            + "</\(d) invoke>\n"
            + "<\(d) invoke name=\"$TOOL_NAME2\">\n"
            + "...\n"
            + "</\(d) invoke>\n"
            + "</\(d) calls>\n\n"
            + "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
            + "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
            + "Otherwise, output directly after </think> with tool calls or final response.\n\n"
            + "### Available Tool Schemas\n\n"
        segments.append(.scaffolding(header))
        segments.append(.text(schemas.joined(separator: "\n")))
        segments.append(
            .scaffolding(
                "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"
            ))
    }

    private static func appendAssistantToolCalls(
        _ calls: [ToolCall], to segments: inout [Segment]
    ) {
        let d = dsmlMarker
        segments.append(.scaffolding("\n\n<\(d) calls>\n"))
        for call in calls {
            segments.append(.scaffolding("<\(d) invoke name=\""))
            segments.append(.text(call.name))
            let params = Qwen4ToolArgumentFormatter.parseParameters(call.arguments)
            if params.isEmpty {
                segments.append(.scaffolding("\">\n\n"))
            } else {
                segments.append(.scaffolding("\">\n"))
                for (key, value) in params {
                    let formatted = value.dsmlValue
                    let stringAttr = formatted.isString ? "true" : "false"
                    segments.append(.scaffolding("<\(d) parameter name=\""))
                    segments.append(.text(key))
                    segments.append(.scaffolding("\" string=\"\(stringAttr)\">"))
                    if !formatted.text.isEmpty {
                        segments.append(.text(formatted.text))
                    }
                    segments.append(.scaffolding("</\(d) parameter>\n"))
                }
            }
            segments.append(.scaffolding("</\(d) invoke>\n"))
        }
        segments.append(.scaffolding("</\(d) calls>"))
    }

    private static func reorderToolMessages(_ messages: [Message]) -> [Message] {
        var result: [Message] = []
        result.reserveCapacity(messages.count)
        var lastAssistantCalls: [ToolCall]?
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
                    var order: [String: Int] = [:]
                    for (idx, call) in calls.enumerated() {
                        if let id = call.id, !id.isEmpty, order[id] == nil {
                            order[id] = idx
                        }
                    }
                    if !order.isEmpty,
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
}

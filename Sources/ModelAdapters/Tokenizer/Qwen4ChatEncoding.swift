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

/// One message of a Qwen4 text chat.
public struct Qwen4ChatMessage: Equatable, Sendable {
    public enum Role: String, Sendable {
        case system
        case user
        case assistant
    }

    public let role: Role
    public let content: String
    /// An assistant turn's `reasoning_content`, rendered inside its think
    /// block. Ignored for the other roles, as the publisher ignores it.
    public let reasoning: String?

    public init(role: Role, content: String, reasoning: String? = nil) {
        self.role = role
        self.content = content
        self.reasoning = reasoning
    }

    public static func system(_ text: String) -> Self { Self(role: .system, content: text) }
    public static func user(_ text: String) -> Self { Self(role: .user, content: text) }
    public static func assistant(_ text: String, reasoning: String? = nil) -> Self {
        Self(role: .assistant, content: text, reasoning: reasoning)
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

    public init(
        messages: [Qwen4ChatMessage],
        reasoningEffort: Qwen4ReasoningEffort = .publisherDefault,
        addGenerationPrompt: Bool = true
    ) {
        self.messages = messages
        self.reasoningEffort = reasoningEffort
        self.addGenerationPrompt = addGenerationPrompt
    }

    public var segments: [Qwen4ChatSegment] {
        var segments: [Qwen4ChatSegment] = []
        Self.renderSystem(reasoningEffort.instruction, into: &segments)
        for message in messages {
            switch message.role {
            case .system: Self.renderSystem(message.content, into: &segments)
            case .user: Self.renderUser(message.content, into: &segments)
            case .assistant:
                Self.renderAssistant(message.content, reasoning: message.reasoning, into: &segments)
            }
        }
        if addGenerationPrompt { Self.renderGenerationPrompt(reasoningEffort, into: &segments) }
        return segments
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

    private static func renderAssistant(
        _ content: String, reasoning: String?, into segments: inout [Qwen4ChatSegment]
    ) {
        scaffold("<|im_start|>assistant\n", into: &segments)
        scaffold("<think>", into: &segments)
        data(pythonStrip(reasoning ?? ""), into: &segments)
        scaffold("</think>", into: &segments)
        data(pythonStrip(content), into: &segments)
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

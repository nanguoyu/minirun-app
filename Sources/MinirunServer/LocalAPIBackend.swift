import Foundation

/// Thread-safe cancellation latch shared between `LocalAPIServer`,
/// `ServerExecutionQueue`, and `LocalAPIBackend`.
public final class LocalAPICancellationToken: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    private var handlers: [UUID: @Sendable () -> Void] = [:]

    public init() {}

    public var isCancelled: Bool {
        lock.withLock { cancelled }
    }

    /// Mark cancelled and invoke all registered handlers exactly once.
    public func cancel() {
        let callbacks: [@Sendable () -> Void] = lock.withLock {
            guard !cancelled else { return [] }
            cancelled = true
            let list = Array(handlers.values)
            handlers.removeAll()
            return list
        }
        for callback in callbacks {
            callback()
        }
    }

    /// Register a cancellation callback. If already cancelled, invokes it immediately.
    /// Returns a token that removes the handler if unregistered before cancellation.
    @discardableResult
    public func onCancel(_ handler: @escaping @Sendable () -> Void) -> UUID {
        let id = UUID()
        let invokeNow: Bool = lock.withLock {
            if cancelled { return true }
            handlers[id] = handler
            return false
        }
        if invokeNow {
            handler()
        }
        return id
    }

    public func removeCancelHandler(_ id: UUID) {
        lock.withLock {
            _ = handlers.removeValue(forKey: id)
        }
    }
}

/// Summary returned by a `LocalAPIBackend` after finishing a chat completion.
public struct LocalAPIChatCompletionResult: Sendable, Equatable {
    /// `"stop"` or `"length"`.
    public let finishReason: String
    public let promptTokens: Int
    public let cachedTokens: Int
    public let completionTokens: Int

    public init(
        finishReason: String,
        promptTokens: Int,
        cachedTokens: Int = 0,
        completionTokens: Int
    ) {
        self.finishReason = finishReason
        self.promptTokens = promptTokens
        self.cachedTokens = cachedTokens
        self.completionTokens = completionTokens
    }
}

/// Native markup format used by a model to emit tool calls in generated text.
public enum OpenAIToolCallFormat: String, Sendable, Equatable {
    /// Automatically detect Qwen4 XML, JSON-in-`<tool_call>`, or DeepSeek V4.1 DSML.
    case auto
    /// Qwen4 XML (`<tool_call><function=...><parameter=...>`) and JSON-in-`<tool_call>`.
    case qwenXML
    /// DeepSeek V4.1 DSML (`<｜DSML｜ calls><｜DSML｜ invoke ...><｜DSML｜ parameter ...>`).
    case deepSeekDSML
    /// Disable tool-call parsing completely.
    case none
}

/// Inference backend contract implemented by `OpenAIRunnerCoordinator` (in `MinirunRunners`)
/// or mock backends in `MinirunServerTests`.
///
/// Keeping this protocol inside `MinirunServer` preserves the module boundary:
/// `MinirunServer` links zero MLX, zero Metal, and zero `ModelAdapters`.
public protocol LocalAPIBackend: Sendable {
    /// Models currently registered and available to serve.
    func listModels() async -> [OpenAIModelObject]

    /// Whether the model's generation prompt already opens a `<think>` block
    /// (e.g. Qwen4 with reasoning effort != off), so the server's `ThinkingStreamSplitter`
    /// begins in reasoning mode.
    func startsInsideThinking(for request: ValidatedChatCompletionRequest) async -> Bool

    /// Native tool-call markup format emitted by the model serving `request`.
    /// Only consulted when `request.tools` is non-empty and `request.toolChoice != .none`.
    func toolCallFormat(for request: ValidatedChatCompletionRequest) async -> OpenAIToolCallFormat

    /// Execute one chat completion request.
    ///
    /// - Parameters:
    ///   - request: Validated request parameters.
    ///   - cancellation: Latch cancelled on client disconnect, server shutdown, or stop-sequence match.
    ///   - onAccepted: Called once the request passes model/budget admission (before prefill begins),
    ///     so streaming responses can flush HTTP `200 OK` + initial role chunk immediately while
    ///     admission refusals still return proper `4xx`/`5xx` HTTP status codes.
    ///   - onTextDelta: Synchronous callback invoked with UTF-8 safe decoded text chunks in order.
    func executeChatCompletion(
        _ request: ValidatedChatCompletionRequest,
        cancellation: LocalAPICancellationToken,
        onAccepted: @escaping @Sendable () -> Void,
        onTextDelta: @escaping @Sendable (String) -> Void
    ) async throws -> LocalAPIChatCompletionResult
}

public extension LocalAPIBackend {
    func startsInsideThinking(for request: ValidatedChatCompletionRequest) async -> Bool {
        false
    }

    func toolCallFormat(for request: ValidatedChatCompletionRequest) async -> OpenAIToolCallFormat {
        .auto
    }
}

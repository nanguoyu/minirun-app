import Foundation

/// Standard OpenAI error JSON envelope:
/// `{"error":{"message":...,"type":...,"param":null,"code":...}}`
public struct OpenAIErrorEnvelope: Encodable, Sendable, Equatable {
    public struct Body: Encodable, Sendable, Equatable {
        public let message: String
        public let type: String
        public let param: String?
        public let code: String?

        private enum CodingKeys: String, CodingKey {
            case message, type, param, code
        }

        public init(message: String, type: String, param: String? = nil, code: String? = nil) {
            self.message = message
            self.type = type
            self.param = param
            self.code = code
        }

        public func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(message, forKey: .message)
            try container.encode(type, forKey: .type)
            if let param {
                try container.encode(param, forKey: .param)
            } else {
                try container.encodeNil(forKey: .param)
            }
            if let code {
                try container.encode(code, forKey: .code)
            } else {
                try container.encodeNil(forKey: .code)
            }
        }
    }

    public let error: Body

    public init(message: String, type: String, param: String? = nil, code: String? = nil) {
        self.error = Body(message: message, type: type, param: param, code: code)
    }
}

/// Structured HTTP error carrying status code and OpenAI wire error payload.
public struct OpenAIAPIError: Error, LocalizedError, Sendable, Equatable {
    public let statusCode: Int
    public let envelope: OpenAIErrorEnvelope

    public var message: String { envelope.error.message }
    public var type: String { envelope.error.type }
    public var param: String? { envelope.error.param }
    public var code: String? { envelope.error.code }
    public var errorDescription: String? { message }

    public init(
        statusCode: Int,
        message: String,
        type: String,
        param: String? = nil,
        code: String? = nil
    ) {
        self.statusCode = statusCode
        self.envelope = OpenAIErrorEnvelope(
            message: message, type: type, param: param, code: code)
    }

    public static func invalidRequest(
        _ message: String, param: String? = nil, code: String? = "invalid_request"
    ) -> OpenAIAPIError {
        OpenAIAPIError(
            statusCode: 400, message: message, type: "invalid_request_error",
            param: param, code: code)
    }

    public static func authentication(_ message: String = "Invalid or missing API key")
        -> OpenAIAPIError
    {
        OpenAIAPIError(
            statusCode: 401, message: message, type: "authentication_error",
            param: nil, code: "invalid_api_key")
    }

    public static func notFound(_ message: String, code: String? = "not_found") -> OpenAIAPIError {
        OpenAIAPIError(
            statusCode: 404, message: message, type: "invalid_request_error",
            param: nil, code: code)
    }

    public static func modelNotFound(_ model: String) -> OpenAIAPIError {
        OpenAIAPIError(
            statusCode: 404, message: "The model '\(model)' does not exist",
            type: "invalid_request_error", param: "model", code: "model_not_found")
    }

    public static func methodNotAllowed(_ method: String, path: String) -> OpenAIAPIError {
        OpenAIAPIError(
            statusCode: 405, message: "Method '\(method)' is not allowed on '\(path)'",
            type: "invalid_request_error", param: nil, code: "method_not_allowed")
    }

    public static func payloadTooLarge(_ message: String) -> OpenAIAPIError {
        OpenAIAPIError(
            statusCode: 413, message: message, type: "invalid_request_error",
            param: nil, code: "payload_too_large")
    }

    public static func rateLimited(_ message: String) -> OpenAIAPIError {
        OpenAIAPIError(
            statusCode: 429, message: message, type: "rate_limit_error",
            param: nil, code: "rate_limit_exceeded")
    }

    public static func insufficientMemory(_ message: String) -> OpenAIAPIError {
        OpenAIAPIError(
            statusCode: 503, message: message, type: "server_error",
            param: nil, code: "insufficient_memory_budget")
    }

    public static func serverError(_ message: String, code: String? = "internal_error")
        -> OpenAIAPIError
    {
        OpenAIAPIError(
            statusCode: 500, message: message, type: "server_error",
            param: nil, code: code)
    }
}

// MARK: - Request Wire Types

public enum OpenAIChatRole: String, Codable, Sendable, Equatable {
    case system
    case developer
    case user
    case assistant
}

public struct OpenAIChatMessage: Sendable, Equatable, Decodable {
    public let role: OpenAIChatRole
    public let content: String
    public let reasoningContent: String?

    public init(role: OpenAIChatRole, content: String, reasoningContent: String? = nil) {
        self.role = role
        self.content = content
        self.reasoningContent = reasoningContent
    }

    private enum CodingKeys: String, CodingKey {
        case role
        case content
        case reasoningContent = "reasoning_content"
    }

    private struct ContentPart: Decodable {
        let type: String
        let text: String?
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let roleRaw = try container.decode(String.self, forKey: .role)
        guard let role = OpenAIChatRole(rawValue: roleRaw) else {
            throw OpenAIAPIError.invalidRequest(
                "Unsupported message role '\(roleRaw)'", param: "messages")
        }
        self.role = role
        self.reasoningContent = try container.decodeIfPresent(String.self, forKey: .reasoningContent)

        if !container.contains(.content) {
            self.content = ""
        } else if try container.decodeNil(forKey: .content) {
            self.content = ""
        } else if let text = try? container.decode(String.self, forKey: .content) {
            self.content = text
        } else if let parts = try? container.decode([ContentPart].self, forKey: .content) {
            var pieces: [String] = []
            pieces.reserveCapacity(parts.count)
            for part in parts {
                guard part.type == "text", let text = part.text else {
                    throw OpenAIAPIError.invalidRequest(
                        "Only text content parts are supported (got type '\(part.type)')",
                        param: "messages")
                }
                pieces.append(text)
            }
            self.content = pieces.joined()
        } else {
            throw OpenAIAPIError.invalidRequest(
                "Message 'content' must be a string, null, or an array of text parts",
                param: "messages")
        }
    }
}

public struct OpenAIStreamOptions: Codable, Sendable, Equatable {
    public let includeUsage: Bool

    private enum CodingKeys: String, CodingKey {
        case includeUsage = "include_usage"
    }

    public init(includeUsage: Bool = false) {
        self.includeUsage = includeUsage
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.includeUsage = try container.decodeIfPresent(Bool.self, forKey: .includeUsage) ?? false
    }
}

public enum OpenAIReasoningEffort: String, Codable, Sendable, CaseIterable, Equatable {
    case off
    case none
    case low
    case medium
    case high
    case xhigh
}

public struct OpenAIChatCompletionRequest: Decodable, Sendable, Equatable {
    public let model: String
    public let messages: [OpenAIChatMessage]
    public let stream: Bool
    public let streamOptions: OpenAIStreamOptions?
    public let maxTokens: Int?
    public let maxCompletionTokens: Int?
    public let temperature: Double?
    public let topP: Double?
    public let seed: UInt64?
    public let stop: [String]
    public let n: Int?
    public let reasoningEffort: OpenAIReasoningEffort?

    private enum CodingKeys: String, CodingKey {
        case model
        case messages
        case stream
        case streamOptions = "stream_options"
        case maxTokens = "max_tokens"
        case maxCompletionTokens = "max_completion_tokens"
        case temperature
        case topP = "top_p"
        case seed
        case stop
        case n
        case reasoningEffort = "reasoning_effort"
    }

    public init(
        model: String,
        messages: [OpenAIChatMessage],
        stream: Bool = false,
        streamOptions: OpenAIStreamOptions? = nil,
        maxTokens: Int? = nil,
        maxCompletionTokens: Int? = nil,
        temperature: Double? = nil,
        topP: Double? = nil,
        seed: UInt64? = nil,
        stop: [String] = [],
        n: Int? = nil,
        reasoningEffort: OpenAIReasoningEffort? = nil
    ) {
        self.model = model
        self.messages = messages
        self.stream = stream
        self.streamOptions = streamOptions
        self.maxTokens = maxTokens
        self.maxCompletionTokens = maxCompletionTokens
        self.temperature = temperature
        self.topP = topP
        self.seed = seed
        self.stop = stop
        self.n = n
        self.reasoningEffort = reasoningEffort
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.model = try container.decode(String.self, forKey: .model)
        self.messages = try container.decode([OpenAIChatMessage].self, forKey: .messages)
        self.stream = try container.decodeIfPresent(Bool.self, forKey: .stream) ?? false
        self.streamOptions = try container.decodeIfPresent(
            OpenAIStreamOptions.self, forKey: .streamOptions)
        self.maxTokens = try container.decodeIfPresent(Int.self, forKey: .maxTokens)
        self.maxCompletionTokens = try container.decodeIfPresent(
            Int.self, forKey: .maxCompletionTokens)
        self.temperature = try container.decodeIfPresent(Double.self, forKey: .temperature)
        self.topP = try container.decodeIfPresent(Double.self, forKey: .topP)
        self.n = try container.decodeIfPresent(Int.self, forKey: .n)

        if container.contains(.seed), !(try container.decodeNil(forKey: .seed)) {
            if let unsigned = try? container.decode(UInt64.self, forKey: .seed) {
                self.seed = unsigned
            } else if let signed = try? container.decode(Int64.self, forKey: .seed) {
                self.seed = UInt64(bitPattern: signed)
            } else {
                throw OpenAIAPIError.invalidRequest("'seed' must be an integer", param: "seed")
            }
        } else {
            self.seed = nil
        }

        if container.contains(.stop), !(try container.decodeNil(forKey: .stop)) {
            if let single = try? container.decode(String.self, forKey: .stop) {
                self.stop = [single]
            } else if let array = try? container.decode([String].self, forKey: .stop) {
                self.stop = array
            } else {
                throw OpenAIAPIError.invalidRequest(
                    "'stop' must be a string or an array of up to 4 strings", param: "stop")
            }
        } else {
            self.stop = []
        }

        if container.contains(.reasoningEffort),
            !(try container.decodeNil(forKey: .reasoningEffort))
        {
            let raw = try container.decode(String.self, forKey: .reasoningEffort).lowercased()
            guard let parsed = OpenAIReasoningEffort(rawValue: raw) else {
                throw OpenAIAPIError.invalidRequest(
                    "Unsupported reasoning_effort '\(raw)'. Expected one of: off, none, low, medium, high, xhigh",
                    param: "reasoning_effort")
            }
            self.reasoningEffort = parsed
        } else {
            self.reasoningEffort = nil
        }
    }

    public func validated() throws -> ValidatedChatCompletionRequest {
        let trimmedModel = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedModel.isEmpty else {
            throw OpenAIAPIError.invalidRequest("'model' must not be empty", param: "model")
        }
        guard !messages.isEmpty else {
            throw OpenAIAPIError.invalidRequest("'messages' must not be empty", param: "messages")
        }
        if let n, n != 1 {
            throw OpenAIAPIError.invalidRequest(
                "Only n=1 is supported (got \(n))", param: "n")
        }
        let effectiveTemp = temperature ?? 0.0
        guard effectiveTemp.isFinite, effectiveTemp >= 0.0, effectiveTemp <= 2.0 else {
            throw OpenAIAPIError.invalidRequest(
                "'temperature' must be between 0 and 2", param: "temperature")
        }
        let effectiveTopP = topP ?? 1.0
        guard effectiveTopP.isFinite, effectiveTopP > 0.0, effectiveTopP <= 1.0 else {
            throw OpenAIAPIError.invalidRequest(
                "'top_p' must be in (0, 1]", param: "top_p")
        }
        let resolvedMaxTokens = maxCompletionTokens ?? maxTokens
        if let resolvedMaxTokens, resolvedMaxTokens < 1 {
            let param = maxCompletionTokens != nil ? "max_completion_tokens" : "max_tokens"
            throw OpenAIAPIError.invalidRequest(
                "'\(param)' must be at least 1", param: param)
        }
        guard stop.count <= 4 else {
            throw OpenAIAPIError.invalidRequest(
                "'stop' accepts at most 4 sequences (got \(stop.count))", param: "stop")
        }
        let nonEmptyStops = stop.filter { !$0.isEmpty }
        return ValidatedChatCompletionRequest(
            model: trimmedModel,
            messages: messages,
            stream: stream,
            includeUsageInStream: stream && (streamOptions?.includeUsage ?? false),
            maxTokens: resolvedMaxTokens,
            temperature: Float(effectiveTemp),
            topP: Float(effectiveTopP),
            seed: seed,
            stopSequences: nonEmptyStops,
            reasoningEffort: reasoningEffort)
    }
}

/// Validated, normalized chat completion request passed to `LocalAPIBackend`.
public struct ValidatedChatCompletionRequest: Sendable, Equatable {
    public let model: String
    public let messages: [OpenAIChatMessage]
    public let stream: Bool
    public let includeUsageInStream: Bool
    /// `max_completion_tokens` if set, otherwise `max_tokens`, otherwise `nil` (backend default).
    public let maxTokens: Int?
    public let temperature: Float
    public let topP: Float
    public let seed: UInt64?
    public let stopSequences: [String]
    public let reasoningEffort: OpenAIReasoningEffort?

    public init(
        model: String,
        messages: [OpenAIChatMessage],
        stream: Bool = false,
        includeUsageInStream: Bool = false,
        maxTokens: Int? = nil,
        temperature: Float = 0,
        topP: Float = 1,
        seed: UInt64? = nil,
        stopSequences: [String] = [],
        reasoningEffort: OpenAIReasoningEffort? = nil
    ) {
        self.model = model
        self.messages = messages
        self.stream = stream
        self.includeUsageInStream = includeUsageInStream
        self.maxTokens = maxTokens
        self.temperature = temperature
        self.topP = topP
        self.seed = seed
        self.stopSequences = stopSequences
        self.reasoningEffort = reasoningEffort
    }
}

// MARK: - Response Wire Types

public struct OpenAIModelObject: Codable, Sendable, Equatable {
    public let id: String
    public let object: String
    public let created: Int
    public let ownedBy: String

    private enum CodingKeys: String, CodingKey {
        case id, object, created
        case ownedBy = "owned_by"
    }

    public init(id: String, created: Int = 1_700_000_000, ownedBy: String = "minirun") {
        self.id = id
        self.object = "model"
        self.created = created
        self.ownedBy = ownedBy
    }
}

public struct OpenAIModelListResponse: Codable, Sendable, Equatable {
    public let object: String
    public let data: [OpenAIModelObject]

    public init(data: [OpenAIModelObject]) {
        self.object = "list"
        self.data = data
    }
}

public struct OpenAIHealthResponse: Codable, Sendable, Equatable {
    public let status: String
    public let models: [String]
    public let busy: Bool
    public let queued: Int

    public init(status: String = "ok", models: [String], busy: Bool, queued: Int) {
        self.status = status
        self.models = models
        self.busy = busy
        self.queued = queued
    }
}

public struct OpenAIUsage: Codable, Sendable, Equatable {
    public struct PromptTokensDetails: Codable, Sendable, Equatable {
        public let cachedTokens: Int

        private enum CodingKeys: String, CodingKey {
            case cachedTokens = "cached_tokens"
        }

        public init(cachedTokens: Int) {
            self.cachedTokens = cachedTokens
        }
    }

    public let promptTokens: Int
    public let completionTokens: Int
    public let totalTokens: Int
    public let promptTokensDetails: PromptTokensDetails

    private enum CodingKeys: String, CodingKey {
        case promptTokens = "prompt_tokens"
        case completionTokens = "completion_tokens"
        case totalTokens = "total_tokens"
        case promptTokensDetails = "prompt_tokens_details"
    }

    public init(promptTokens: Int, completionTokens: Int, cachedTokens: Int = 0) {
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
        self.totalTokens = promptTokens + completionTokens
        self.promptTokensDetails = PromptTokensDetails(cachedTokens: cachedTokens)
    }
}

public struct OpenAIChatCompletionResponse: Codable, Sendable, Equatable {
    public struct Message: Codable, Sendable, Equatable {
        public let role: String
        public let content: String
        public let reasoningContent: String?

        private enum CodingKeys: String, CodingKey {
            case role, content
            case reasoningContent = "reasoning_content"
        }

        public init(role: String = "assistant", content: String, reasoningContent: String? = nil) {
            self.role = role
            self.content = content
            self.reasoningContent = reasoningContent
        }
    }

    public struct Choice: Codable, Sendable, Equatable {
        public let index: Int
        public let message: Message
        public let finishReason: String

        private enum CodingKeys: String, CodingKey {
            case index, message
            case finishReason = "finish_reason"
        }

        public init(index: Int = 0, message: Message, finishReason: String) {
            self.index = index
            self.message = message
            self.finishReason = finishReason
        }
    }

    public let id: String
    public let object: String
    public let created: Int
    public let model: String
    public let choices: [Choice]
    public let usage: OpenAIUsage

    public init(
        id: String,
        created: Int,
        model: String,
        content: String,
        reasoningContent: String?,
        finishReason: String,
        usage: OpenAIUsage
    ) {
        self.id = id
        self.object = "chat.completion"
        self.created = created
        self.model = model
        self.choices = [
            Choice(
                index: 0,
                message: Message(
                    role: "assistant",
                    content: content,
                    reasoningContent: reasoningContent),
                finishReason: finishReason)
        ]
        self.usage = usage
    }
}

public struct OpenAIChatCompletionChunk: Encodable, Sendable, Equatable {
    public struct Delta: Encodable, Sendable, Equatable {
        public let role: String?
        public let content: String?
        public let reasoningContent: String?

        private enum CodingKeys: String, CodingKey {
            case role, content
            case reasoningContent = "reasoning_content"
        }

        public init(role: String? = nil, content: String? = nil, reasoningContent: String? = nil) {
            self.role = role
            self.content = content
            self.reasoningContent = reasoningContent
        }
    }

    public struct Choice: Encodable, Sendable, Equatable {
        public let index: Int
        public let delta: Delta
        public let finishReason: String?

        private enum CodingKeys: String, CodingKey {
            case index, delta
            case finishReason = "finish_reason"
        }

        public init(index: Int = 0, delta: Delta, finishReason: String? = nil) {
            self.index = index
            self.delta = delta
            self.finishReason = finishReason
        }

        public func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(index, forKey: .index)
            try container.encode(delta, forKey: .delta)
            if let finishReason {
                try container.encode(finishReason, forKey: .finishReason)
            } else {
                try container.encodeNil(forKey: .finishReason)
            }
        }
    }

    public let id: String
    public let object: String
    public let created: Int
    public let model: String
    public let choices: [Choice]
    public let usage: OpenAIUsage?

    public init(
        id: String,
        created: Int,
        model: String,
        choices: [Choice],
        usage: OpenAIUsage? = nil
    ) {
        self.id = id
        self.object = "chat.completion.chunk"
        self.created = created
        self.model = model
        self.choices = choices
        self.usage = usage
    }
}

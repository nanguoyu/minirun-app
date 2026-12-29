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

/// Arbitrary JSON value for tool parameter schemas and structured arguments.
public enum OpenAIJSONValue: Codable, Sendable, Equatable {
    case null
    case bool(Bool)
    case int(Int64)
    case double(Double)
    case string(String)
    case array([OpenAIJSONValue])
    case object([String: OpenAIJSONValue])

    public init(from decoder: Decoder) throws {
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
        } else if let array = try? container.decode([OpenAIJSONValue].self) {
            self = .array(array)
        } else if let object = try? container.decode([String: OpenAIJSONValue].self) {
            self = .object(object)
        } else {
            throw DecodingError.dataCorruptedError(
                in: container, debugDescription: "Unsupported JSON value")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .null:
            try container.encodeNil()
        case .bool(let value):
            try container.encode(value)
        case .int(let value):
            try container.encode(value)
        case .double(let value):
            try container.encode(value)
        case .string(let value):
            try container.encode(value)
        case .array(let value):
            try container.encode(value)
        case .object(let value):
            try container.encode(value)
        }
    }

    /// Deterministic compact RFC 8259 JSON representation with sorted object keys
    /// (preserving KV prefix cache stability across turns).
    public func compactJSONString() -> String {
        switch self {
        case .null:
            return "null"
        case .bool(let value):
            return value ? "true" : "false"
        case .int(let value):
            return String(value)
        case .double(let value):
            guard value.isFinite else { return "null" }
            if let data = try? JSONEncoder().encode([value]),
                let raw = String(data: data, encoding: .utf8),
                raw.count >= 2
            {
                return String(raw.dropFirst().dropLast())
            }
            return String(value)
        case .string(let value):
            return Self.jsonStringLiteral(value)
        case .array(let values):
            return "[" + values.map { $0.compactJSONString() }.joined(separator: ",") + "]"
        case .object(let map):
            let pairs = map.keys.sorted().map { key in
                Self.jsonStringLiteral(key) + ":" + map[key]!.compactJSONString()
            }
            return "{" + pairs.joined(separator: ",") + "}"
        }
    }

    /// Encode a raw string as a quoted RFC 8259 JSON string literal.
    public static func jsonStringLiteral(_ value: String) -> String {
        var out = "\""
        out.reserveCapacity(value.count + 2)
        out.append(escapeJSONStringContent(value))
        out.append("\"")
        return out
    }

    /// Escape raw text for placement inside an already-open JSON string literal.
    public static func escapeJSONStringContent(_ value: String) -> String {
        var out = ""
        out.reserveCapacity(value.utf8.count)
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
        return out
    }
}

public struct OpenAIFunctionDefinition: Codable, Sendable, Equatable {
    public let name: String
    public let description: String?
    public let parameters: OpenAIJSONValue?
    public let strict: Bool?

    public init(
        name: String,
        description: String? = nil,
        parameters: OpenAIJSONValue? = nil,
        strict: Bool? = nil
    ) {
        self.name = name
        self.description = description
        self.parameters = parameters
        self.strict = strict
    }

    /// Deterministic compact function schema JSON object (`{"name":...,"description":...,"parameters":...}`)
    /// without the outer `{"type":"function","function":...}` wrapper (used by DeepSeek V4.1).
    public func canonicalJSONString() -> String {
        var functionFields: [String] = []
        functionFields.append("\"name\":" + OpenAIJSONValue.jsonStringLiteral(name))
        if let description {
            functionFields.append(
                "\"description\":" + OpenAIJSONValue.jsonStringLiteral(description))
        }
        if let parameters {
            functionFields.append("\"parameters\":" + parameters.compactJSONString())
        }
        if let strict {
            functionFields.append("\"strict\":" + (strict ? "true" : "false"))
        }
        return "{" + functionFields.joined(separator: ",") + "}"
    }
}

public struct OpenAIToolDefinition: Codable, Sendable, Equatable {
    public let type: String
    public let function: OpenAIFunctionDefinition

    public init(type: String = "function", function: OpenAIFunctionDefinition) {
        self.type = type
        self.function = function
    }

    /// Deterministic compact OpenAI tool schema JSON string (`{"type":"function","function":{...}}`)
    /// for chat prompt rendering (used by Qwen4).
    public func canonicalJSONString() -> String {
        return "{\"type\":" + OpenAIJSONValue.jsonStringLiteral(type)
            + ",\"function\":" + function.canonicalJSONString() + "}"
    }

    /// Deterministic compact unwrapped function schema JSON string (`{"name":...,"description":...,"parameters":...}`)
    /// for chat prompt rendering (used by DeepSeek V4.1).
    public func canonicalFunctionJSONString() -> String {
        function.canonicalJSONString()
    }
}

public enum OpenAIToolChoice: Codable, Sendable, Equatable {
    case auto
    case none
    case required
    case function(name: String)

    private struct NamedChoicePayload: Codable {
        struct FunctionRef: Codable {
            let name: String
        }
        let type: String
        let function: FunctionRef
    }

    public init(from decoder: Decoder) throws {
        let single = try decoder.singleValueContainer()
        if let raw = try? single.decode(String.self) {
            switch raw {
            case "auto": self = .auto
            case "none": self = .none
            case "required": self = .required
            default:
                throw OpenAIAPIError.invalidRequest(
                    "Unsupported tool_choice '\(raw)'. Expected 'auto', 'none', 'required', or a function object",
                    param: "tool_choice")
            }
            return
        }
        if let obj = try? single.decode(NamedChoicePayload.self) {
            guard obj.type == "function" else {
                throw OpenAIAPIError.invalidRequest(
                    "Unsupported tool_choice type '\(obj.type)'. Expected 'function'",
                    param: "tool_choice")
            }
            let trimmed = obj.function.name.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else {
                throw OpenAIAPIError.invalidRequest(
                    "tool_choice.function.name must not be empty",
                    param: "tool_choice")
            }
            self = .function(name: trimmed)
            return
        }
        throw OpenAIAPIError.invalidRequest(
            "'tool_choice' must be 'auto', 'none', 'required', or {\"type\":\"function\",\"function\":{\"name\":\"...\"}}",
            param: "tool_choice")
    }

    public func encode(to encoder: Encoder) throws {
        var single = encoder.singleValueContainer()
        switch self {
        case .auto:
            try single.encode("auto")
        case .none:
            try single.encode("none")
        case .required:
            try single.encode("required")
        case .function(let name):
            try single.encode(NamedChoicePayload(type: "function", function: .init(name: name)))
        }
    }
}

public struct OpenAIToolCall: Codable, Sendable, Equatable {
    public struct FunctionCall: Codable, Sendable, Equatable {
        public let name: String
        public let arguments: String

        public init(name: String, arguments: String) {
            self.name = name
            self.arguments = arguments
        }

        private enum CodingKeys: String, CodingKey {
            case name
            case arguments
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            self.name = try container.decode(String.self, forKey: .name)
            if !container.contains(.arguments) {
                self.arguments = "{}"
            } else if try container.decodeNil(forKey: .arguments) {
                self.arguments = "{}"
            } else if let str = try? container.decode(String.self, forKey: .arguments) {
                self.arguments = str
            } else if let jsonVal = try? container.decode(OpenAIJSONValue.self, forKey: .arguments) {
                self.arguments = jsonVal.compactJSONString()
            } else {
                throw OpenAIAPIError.invalidRequest(
                    "tool_calls[].function.arguments must be a JSON string",
                    param: "messages")
            }
        }
    }

    public let id: String
    public let type: String
    public let function: FunctionCall

    public init(id: String, type: String = "function", function: FunctionCall) {
        self.id = id
        self.type = type
        self.function = function
    }

    private enum CodingKeys: String, CodingKey {
        case id
        case type
        case function
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try container.decodeIfPresent(String.self, forKey: .id) ?? ""
        let rawType = try container.decodeIfPresent(String.self, forKey: .type) ?? "function"
        guard rawType == "function" else {
            throw OpenAIAPIError.invalidRequest(
                "Unsupported tool_call type '\(rawType)'. Expected 'function'",
                param: "messages")
        }
        self.type = rawType
        self.function = try container.decode(FunctionCall.self, forKey: .function)
    }
}

public enum OpenAIChatRole: String, Codable, Sendable, Equatable {
    case system
    case developer
    case user
    case assistant
    case tool
}

public struct OpenAIChatMessage: Sendable, Equatable, Decodable {
    public let role: OpenAIChatRole
    public let content: String
    public let reasoningContent: String?
    public let toolCalls: [OpenAIToolCall]?
    public let toolCallId: String?
    public let name: String?

    public init(
        role: OpenAIChatRole,
        content: String,
        reasoningContent: String? = nil,
        toolCalls: [OpenAIToolCall]? = nil,
        toolCallId: String? = nil,
        name: String? = nil
    ) {
        self.role = role
        self.content = content
        self.reasoningContent = reasoningContent
        self.toolCalls = toolCalls
        self.toolCallId = toolCallId
        self.name = name
    }

    private enum CodingKeys: String, CodingKey {
        case role
        case content
        case reasoningContent = "reasoning_content"
        case toolCalls = "tool_calls"
        case toolCallId = "tool_call_id"
        case name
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
        self.toolCalls = try container.decodeIfPresent([OpenAIToolCall].self, forKey: .toolCalls)
        self.toolCallId = try container.decodeIfPresent(String.self, forKey: .toolCallId)
        self.name = try container.decodeIfPresent(String.self, forKey: .name)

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
    public let tools: [OpenAIToolDefinition]
    public let toolChoice: OpenAIToolChoice?
    public let parallelToolCalls: Bool?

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
        case tools
        case toolChoice = "tool_choice"
        case parallelToolCalls = "parallel_tool_calls"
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
        reasoningEffort: OpenAIReasoningEffort? = nil,
        tools: [OpenAIToolDefinition] = [],
        toolChoice: OpenAIToolChoice? = nil,
        parallelToolCalls: Bool? = nil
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
        self.tools = tools
        self.toolChoice = toolChoice
        self.parallelToolCalls = parallelToolCalls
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

        self.tools = try container.decodeIfPresent([OpenAIToolDefinition].self, forKey: .tools) ?? []
        self.toolChoice = try container.decodeIfPresent(OpenAIToolChoice.self, forKey: .toolChoice)
        self.parallelToolCalls = try container.decodeIfPresent(
            Bool.self, forKey: .parallelToolCalls)
    }

    public func validated() throws -> ValidatedChatCompletionRequest {
        let trimmedModel = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedModel.isEmpty else {
            throw OpenAIAPIError.invalidRequest("'model' must not be empty", param: "model")
        }
        guard !messages.isEmpty else {
            throw OpenAIAPIError.invalidRequest("'messages' must not be empty", param: "messages")
        }
        for (idx, message) in messages.enumerated() {
            if let calls = message.toolCalls, !calls.isEmpty {
                guard message.role == .assistant else {
                    throw OpenAIAPIError.invalidRequest(
                        "messages[\(idx)].tool_calls is only valid for assistant messages",
                        param: "messages")
                }
                for call in calls {
                    guard !call.function.name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    else {
                        throw OpenAIAPIError.invalidRequest(
                            "messages[\(idx)].tool_calls[].function.name must not be empty",
                            param: "messages")
                    }
                }
            }
            if message.role == .tool {
                if let callId = message.toolCallId,
                    callId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                {
                    throw OpenAIAPIError.invalidRequest(
                        "messages[\(idx)].tool_call_id must not be empty",
                        param: "messages")
                }
                guard message.toolCallId != nil else {
                    throw OpenAIAPIError.invalidRequest(
                        "messages[\(idx)] with role 'tool' requires 'tool_call_id'",
                        param: "messages")
                }
            }
        }
        for (idx, tool) in tools.enumerated() {
            guard tool.type == "function" else {
                throw OpenAIAPIError.invalidRequest(
                    "Unsupported tool type '\(tool.type)' at tools[\(idx)]. Expected 'function'",
                    param: "tools")
            }
            guard !tool.function.name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw OpenAIAPIError.invalidRequest(
                    "tools[\(idx)].function.name must not be empty",
                    param: "tools")
            }
        }
        if let toolChoice {
            switch toolChoice {
            case .auto, .none:
                break
            case .required:
                guard !tools.isEmpty else {
                    throw OpenAIAPIError.invalidRequest(
                        "tool_choice 'required' requires at least one tool",
                        param: "tool_choice")
                }
            case .function(let name):
                guard tools.contains(where: { $0.function.name == name }) else {
                    throw OpenAIAPIError.invalidRequest(
                        "tool_choice references unknown function '\(name)'",
                        param: "tool_choice")
                }
            }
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
            reasoningEffort: reasoningEffort,
            tools: tools,
            toolChoice: toolChoice,
            parallelToolCalls: parallelToolCalls)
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
    public let tools: [OpenAIToolDefinition]
    public let toolChoice: OpenAIToolChoice?
    public let parallelToolCalls: Bool?

    /// True when `tools` is non-empty and `tool_choice` is not explicitly `"none"`.
    public var allowsToolCalls: Bool {
        guard !tools.isEmpty else { return false }
        if case .some(.none) = toolChoice { return false }
        return true
    }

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
        reasoningEffort: OpenAIReasoningEffort? = nil,
        tools: [OpenAIToolDefinition] = [],
        toolChoice: OpenAIToolChoice? = nil,
        parallelToolCalls: Bool? = nil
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
        self.tools = tools
        self.toolChoice = toolChoice
        self.parallelToolCalls = parallelToolCalls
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
        public let content: String?
        public let reasoningContent: String?
        public let toolCalls: [OpenAIToolCall]?

        private enum CodingKeys: String, CodingKey {
            case role, content
            case reasoningContent = "reasoning_content"
            case toolCalls = "tool_calls"
        }

        public init(
            role: String = "assistant",
            content: String?,
            reasoningContent: String? = nil,
            toolCalls: [OpenAIToolCall]? = nil
        ) {
            self.role = role
            let normalizedTools = (toolCalls?.isEmpty == false) ? toolCalls : nil
            if let normalizedTools, (content == nil || content == "") {
                self.content = nil
                self.toolCalls = normalizedTools
            } else {
                self.content = content ?? ""
                self.toolCalls = normalizedTools
            }
            self.reasoningContent = reasoningContent
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            self.role = try container.decode(String.self, forKey: .role)
            self.content = try container.decodeIfPresent(String.self, forKey: .content)
            self.reasoningContent = try container.decodeIfPresent(
                String.self, forKey: .reasoningContent)
            self.toolCalls = try container.decodeIfPresent(
                [OpenAIToolCall].self, forKey: .toolCalls)
        }

        public func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(role, forKey: .role)
            if let content {
                try container.encode(content, forKey: .content)
            } else {
                try container.encodeNil(forKey: .content)
            }
            try container.encodeIfPresent(reasoningContent, forKey: .reasoningContent)
            if let toolCalls, !toolCalls.isEmpty {
                try container.encode(toolCalls, forKey: .toolCalls)
            }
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
        toolCalls: [OpenAIToolCall]? = nil,
        finishReason: String,
        usage: OpenAIUsage
    ) {
        self.id = id
        self.object = "chat.completion"
        self.created = created
        self.model = model
        let hasTools = (toolCalls?.isEmpty == false)
        let messageContent: String? = (hasTools && content.isEmpty) ? nil : content
        self.choices = [
            Choice(
                index: 0,
                message: Message(
                    role: "assistant",
                    content: messageContent,
                    reasoningContent: reasoningContent,
                    toolCalls: toolCalls),
                finishReason: finishReason)
        ]
        self.usage = usage
    }
}

public struct OpenAIToolCallDelta: Encodable, Sendable, Equatable {
    public struct FunctionDelta: Encodable, Sendable, Equatable {
        public let name: String?
        public let arguments: String?

        public init(name: String? = nil, arguments: String? = nil) {
            self.name = name
            self.arguments = arguments
        }
    }

    public let index: Int
    public let id: String?
    public let type: String?
    public let function: FunctionDelta?

    public init(
        index: Int,
        id: String? = nil,
        type: String? = nil,
        function: FunctionDelta? = nil
    ) {
        self.index = index
        self.id = id
        self.type = type
        self.function = function
    }
}

public struct OpenAIChatCompletionChunk: Encodable, Sendable, Equatable {
    public struct Delta: Encodable, Sendable, Equatable {
        public let role: String?
        public let content: String?
        public let reasoningContent: String?
        public let toolCalls: [OpenAIToolCallDelta]?

        private enum CodingKeys: String, CodingKey {
            case role, content
            case reasoningContent = "reasoning_content"
            case toolCalls = "tool_calls"
        }

        public init(
            role: String? = nil,
            content: String? = nil,
            reasoningContent: String? = nil,
            toolCalls: [OpenAIToolCallDelta]? = nil
        ) {
            self.role = role
            self.content = content
            self.reasoningContent = reasoningContent
            self.toolCalls = toolCalls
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

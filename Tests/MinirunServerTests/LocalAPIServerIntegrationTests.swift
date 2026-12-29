import Foundation
import Network
import XCTest

@testable import MinirunServer

private final class MockLocalAPIBackend: LocalAPIBackend, @unchecked Sendable {
    struct Behavior: Sendable {
        var models: [OpenAIModelObject] = [
            OpenAIModelObject(id: "qwen4-35b-a3b"),
            OpenAIModelObject(id: "deepseek-v41-flash"),
        ]
        var startsInsideThinking: Bool = false
        var toolCallFormat: OpenAIToolCallFormat = .auto
        var chunks: [String] = ["Hello", " ", "world!"]
        var chunkDelayNs: UInt64 = 0
        var promptTokens: Int = 12
        var cachedTokens: Int = 0
        var completionTokens: Int = 3
        var finishReason: String = "stop"
        var blockUntilCancelled: Bool = false
    }

    private let lock = NSLock()
    private var behavior: Behavior
    private var _observedRequests: [ValidatedChatCompletionRequest] = []
    private var _cancelledCount: Int = 0
    private var _startedSignal: AsyncStream<Void>.Continuation?
    private var _cancelledSignal: AsyncStream<Void>.Continuation?
    private var _holdGate: AsyncStream<Void>?

    init(_ behavior: Behavior = Behavior()) {
        self.behavior = behavior
    }

    var observedRequests: [ValidatedChatCompletionRequest] {
        lock.withLock { _observedRequests }
    }

    var cancelledCount: Int {
        lock.withLock { _cancelledCount }
    }

    func setSignals(
        started: AsyncStream<Void>.Continuation? = nil,
        cancelled: AsyncStream<Void>.Continuation? = nil,
        holdGate: AsyncStream<Void>? = nil
    ) {
        lock.withLock {
            _startedSignal = started
            _cancelledSignal = cancelled
            _holdGate = holdGate
        }
    }

    func listModels() async -> [OpenAIModelObject] {
        lock.withLock { behavior.models }
    }

    func startsInsideThinking(for request: ValidatedChatCompletionRequest) async -> Bool {
        lock.withLock { behavior.startsInsideThinking }
    }

    func toolCallFormat(for request: ValidatedChatCompletionRequest) async -> OpenAIToolCallFormat {
        lock.withLock { behavior.toolCallFormat }
    }

    func executeChatCompletion(
        _ request: ValidatedChatCompletionRequest,
        cancellation: LocalAPICancellationToken,
        onAccepted: @escaping @Sendable () -> Void,
        onTextDelta: @escaping @Sendable (String) -> Void
    ) async throws -> LocalAPIChatCompletionResult {
        let (cfg, startedSig, cancelledSig, holdGate) = lock.withLock {
            _observedRequests.append(request)
            return (behavior, _startedSignal, _cancelledSignal, _holdGate)
        }

        onAccepted()
        startedSig?.yield(())

        if let holdGate {
            for await _ in holdGate { break }
        }

        if cfg.blockUntilCancelled {
            onTextDelta("starting...")
            while !cancellation.isCancelled {
                try await Task.sleep(nanoseconds: 10_000_000)
            }
            lock.withLock { _cancelledCount += 1 }
            cancelledSig?.yield(())
            throw CancellationError()
        }

        var emittedTokens = 0
        for chunk in cfg.chunks {
            if cancellation.isCancelled {
                lock.withLock { _cancelledCount += 1 }
                cancelledSig?.yield(())
                return LocalAPIChatCompletionResult(
                    finishReason: "stop",
                    promptTokens: cfg.promptTokens,
                    cachedTokens: cfg.cachedTokens,
                    completionTokens: emittedTokens)
            }
            if cfg.chunkDelayNs > 0 {
                try await Task.sleep(nanoseconds: cfg.chunkDelayNs)
            }
            onTextDelta(chunk)
            emittedTokens += 1
        }
        return LocalAPIChatCompletionResult(
            finishReason: cfg.finishReason,
            promptTokens: cfg.promptTokens,
            cachedTokens: cfg.cachedTokens,
            completionTokens: cfg.completionTokens)
    }
}

final class LocalAPIServerIntegrationTests: XCTestCase {
    private func makeURLSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 10
        config.timeoutIntervalForResource = 15
        return URLSession(configuration: config)
    }

    func testHealthModelsCORSAndBearerAuth() async throws {
        let backend = MockLocalAPIBackend()
        let server = LocalAPIServer(
            configuration: LocalAPIServerConfiguration(
                host: "127.0.0.1", port: 0, bearerToken: "test-secret-key"),
            backend: backend)
        let port = try await server.start()
        defer { Task { await server.stop() } }

        let session = makeURLSession()

        // 1. GET /health succeeds WITHOUT auth
        let (healthData, healthResp) = try await session.data(
            from: URL(string: "http://127.0.0.1:\(port)/health")!)
        XCTAssertEqual((healthResp as? HTTPURLResponse)?.statusCode, 200)
        let health = try JSONDecoder().decode(OpenAIHealthResponse.self, from: healthData)
        XCTAssertEqual(health.status, "ok")
        XCTAssertEqual(health.models, ["qwen4-35b-a3b", "deepseek-v41-flash"])
        XCTAssertFalse(health.busy)
        XCTAssertEqual(health.queued, 0)

        // 2. OPTIONS CORS preflight succeeds WITHOUT auth
        var optionsReq = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        optionsReq.httpMethod = "OPTIONS"
        let (_, optionsResp) = try await session.data(for: optionsReq)
        let optionsHTTP = try XCTUnwrap(optionsResp as? HTTPURLResponse)
        XCTAssertEqual(optionsHTTP.statusCode, 204)
        XCTAssertEqual(optionsHTTP.value(forHTTPHeaderField: "Access-Control-Allow-Origin"), "*")

        // 3. GET /v1/models without Bearer token -> 401 authentication_error
        let (unauthData, unauthResp) = try await session.data(
            from: URL(string: "http://127.0.0.1:\(port)/v1/models")!)
        XCTAssertEqual((unauthResp as? HTTPURLResponse)?.statusCode, 401)
        let unauthObj = try XCTUnwrap(
            JSONSerialization.jsonObject(with: unauthData) as? [String: [String: Any]])
        XCTAssertEqual(unauthObj["error"]?["type"] as? String, "authentication_error")
        XCTAssertTrue(unauthObj["error"]?["param"] is NSNull)

        // 4. GET /v1/models with valid Bearer token -> 200
        var modelsReq = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/models")!)
        modelsReq.setValue("Bearer test-secret-key", forHTTPHeaderField: "Authorization")
        let (modelsData, modelsResp) = try await session.data(for: modelsReq)
        XCTAssertEqual((modelsResp as? HTTPURLResponse)?.statusCode, 200)
        let list = try JSONDecoder().decode(OpenAIModelListResponse.self, from: modelsData)
        XCTAssertEqual(list.object, "list")
        XCTAssertEqual(list.data.map(\.id), ["qwen4-35b-a3b", "deepseek-v41-flash"])
    }

    func testNonStreamingChatCompletionWithThinkingAndCachedTokens() async throws {
        var behavior = MockLocalAPIBackend.Behavior()
        behavior.startsInsideThinking = true
        behavior.chunks = ["let me ", "think</th", "ink>The answer is 42."]
        behavior.promptTokens = 100
        behavior.cachedTokens = 80
        behavior.completionTokens = 11

        let backend = MockLocalAPIBackend(behavior)
        let server = LocalAPIServer(
            configuration: LocalAPIServerConfiguration(host: "127.0.0.1", port: 0),
            backend: backend)
        let port = try await server.start()
        defer { Task { await server.stop() } }

        var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = Data(
            """
            {
              "model": "qwen4-35b-a3b",
              "messages": [{"role": "user", "content": "What is 6*7?"}],
              "stream": false
            }
            """.utf8)

        let (data, resp) = try await makeURLSession().data(for: req)
        XCTAssertEqual((resp as? HTTPURLResponse)?.statusCode, 200)
        let completion = try JSONDecoder().decode(OpenAIChatCompletionResponse.self, from: data)
        XCTAssertEqual(completion.object, "chat.completion")
        XCTAssertEqual(completion.model, "qwen4-35b-a3b")
        XCTAssertEqual(completion.choices.first?.message.reasoningContent, "let me think")
        XCTAssertEqual(completion.choices.first?.message.content, "The answer is 42.")
        XCTAssertEqual(completion.choices.first?.finishReason, "stop")
        XCTAssertEqual(completion.usage.promptTokens, 100)
        XCTAssertEqual(completion.usage.promptTokensDetails.cachedTokens, 80)
        XCTAssertEqual(completion.usage.completionTokens, 11)
        XCTAssertEqual(completion.usage.totalTokens, 111)
    }

    func testStreamingSSEThinkingSplitRollingStopAndIncludeUsage() async throws {
        var behavior = MockLocalAPIBackend.Behavior()
        behavior.startsInsideThinking = true
        // Feed 1-char chunks across `</think>` and a split stop sequence `STOP!`.
        let rawText = "plan</think>Hello world! STOP! ignored tail"
        behavior.chunks = rawText.map { String($0) }
        behavior.promptTokens = 40
        behavior.cachedTokens = 30
        behavior.completionTokens = 15

        let backend = MockLocalAPIBackend(behavior)
        let server = LocalAPIServer(
            configuration: LocalAPIServerConfiguration(host: "127.0.0.1", port: 0),
            backend: backend)
        let port = try await server.start()
        defer { Task { await server.stop() } }

        var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = Data(
            """
            {
              "model": "qwen4-35b-a3b",
              "messages": [{"role": "user", "content": "Say hello"}],
              "stream": true,
              "stream_options": {"include_usage": true},
              "stop": ["STOP!"]
            }
            """.utf8)

        let (data, resp) = try await makeURLSession().data(for: req)
        let http = try XCTUnwrap(resp as? HTTPURLResponse)
        XCTAssertEqual(http.statusCode, 200)
        XCTAssertTrue(
            http.value(forHTTPHeaderField: "Content-Type")?.contains("text/event-stream") == true)

        let body = try XCTUnwrap(String(data: data, encoding: .utf8))
        let events = body
            .components(separatedBy: "\n\n")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }

        XCTAssertEqual(events.last, "data: [DONE]")
        let jsonEvents = events.dropLast().map { line -> [String: Any] in
            XCTAssertTrue(line.hasPrefix("data: "), line)
            let payload = Data(line.dropFirst(6).utf8)
            return (try? JSONSerialization.jsonObject(with: payload) as? [String: Any]) ?? [:]
        }

        // First chunk has role: assistant, content: ""
        let firstChoices = try XCTUnwrap(jsonEvents.first?["choices"] as? [[String: Any]])
        let firstDelta = try XCTUnwrap(firstChoices.first?["delta"] as? [String: Any])
        XCTAssertEqual(firstDelta["role"] as? String, "assistant")
        XCTAssertEqual(firstDelta["content"] as? String, "")

        var reasoning = ""
        var content = ""
        var sawFinishStop = false
        var sawUsageChunk = false

        for event in jsonEvents {
            if let choices = event["choices"] as? [[String: Any]] {
                if choices.isEmpty, let usage = event["usage"] as? [String: Any] {
                    sawUsageChunk = true
                    XCTAssertEqual(usage["prompt_tokens"] as? Int, 40)
                    let details = usage["prompt_tokens_details"] as? [String: Any]
                    XCTAssertEqual(details?["cached_tokens"] as? Int, 30)
                }
                for choice in choices {
                    if let delta = choice["delta"] as? [String: Any] {
                        if let r = delta["reasoning_content"] as? String { reasoning.append(r) }
                        if let c = delta["content"] as? String { content.append(c) }
                    }
                    if let finish = choice["finish_reason"] as? String, finish == "stop" {
                        sawFinishStop = true
                    }
                }
            }
        }

        XCTAssertEqual(reasoning, "plan")
        XCTAssertEqual(content, "Hello world! ")
        XCTAssertFalse(content.contains("STOP"))
        XCTAssertFalse(reasoning.contains("</think>"))
        XCTAssertTrue(sawFinishStop)
        XCTAssertTrue(sawUsageChunk)
        XCTAssertEqual(backend.cancelledCount, 1, "Stop match cancels backend early")
    }

    func testChunkedTransferEncodingRequestOverRawTCP() async throws {
        let backend = MockLocalAPIBackend()
        let server = LocalAPIServer(
            configuration: LocalAPIServerConfiguration(host: "127.0.0.1", port: 0),
            backend: backend)
        let port = try await server.start()
        defer { Task { await server.stop() } }

        let body = """
        {"model":"deepseek-v41-flash","messages":[{"role":"user","content":"ping"}],"stream":false}
        """
        let bodyBytes = Array(body.utf8)
        let split = bodyBytes.count / 2
        let part1 = Data(bodyBytes[..<split])
        let part2 = Data(bodyBytes[split...])

        var rawReq = Data(
            ("POST /v1/chat/completions HTTP/1.1\r\n"
                + "Host: 127.0.0.1:\(port)\r\n"
                + "Content-Type: application/json\r\n"
                + "Transfer-Encoding: chunked\r\n\r\n").utf8)
        rawReq.append(HTTP1ResponseEncoder.httpChunk(part1))
        rawReq.append(HTTP1ResponseEncoder.httpChunk(part2))
        rawReq.append(HTTP1ResponseEncoder.chunkedTerminator)

        let rawResp = try await sendRawTCP(port: port, payload: rawReq)
        let respText = try XCTUnwrap(String(data: rawResp, encoding: .utf8))
        XCTAssertTrue(respText.hasPrefix("HTTP/1.1 200 OK\r\n"), respText)
        XCTAssertTrue(respText.contains("\"Hello world!\""), respText)
    }

    func testBoundedQueueReturns429AndClientDisconnectCancelsActiveRun() async throws {
        var behavior = MockLocalAPIBackend.Behavior()
        behavior.blockUntilCancelled = true
        let backend = MockLocalAPIBackend(behavior)
        let started = AsyncStream<Void>.makeStream()
        let cancelled = AsyncStream<Void>.makeStream()
        backend.setSignals(started: started.continuation, cancelled: cancelled.continuation)

        let server = LocalAPIServer(
            configuration: LocalAPIServerConfiguration(
                host: "127.0.0.1", port: 0, maxQueuedRequests: 0),
            backend: backend)
        let port = try await server.start()
        defer { Task { await server.stop() } }

        // Connect raw TCP client #1 for a streaming request and keep it open.
        let body = Data(
            """
            {"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hold"}],"stream":true}
            """.utf8)
        let rawReq = Data(
            ("POST /v1/chat/completions HTTP/1.1\r\n"
                + "Host: 127.0.0.1:\(port)\r\n"
                + "Content-Type: application/json\r\n"
                + "Content-Length: \(body.count)\r\n\r\n").utf8) + body

        let conn = NWConnection(
            host: .ipv4(.loopback), port: NWEndpoint.Port(rawValue: port)!, using: .tcp)
        let queue = DispatchQueue(label: "test.disconnect.client")
        conn.start(queue: queue)
        conn.send(content: rawReq, completion: .idempotent)

        // Wait for backend to start executing request #1.
        for await _ in started.stream { break }

        // Request #2 must receive 429 immediately (maxQueuedRequests == 0).
        var req2 = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        req2.httpMethod = "POST"
        req2.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req2.httpBody = body
        let (errData, errResp) = try await makeURLSession().data(for: req2)
        XCTAssertEqual((errResp as? HTTPURLResponse)?.statusCode, 429)
        let errObj = try XCTUnwrap(
            JSONSerialization.jsonObject(with: errData) as? [String: [String: Any]])
        XCTAssertEqual(errObj["error"]?["type"] as? String, "rate_limit_error")

        // Now disconnect client #1 -> backend cancellation token must fire promptly.
        conn.cancel()
        for await _ in cancelled.stream { break }
        XCTAssertEqual(backend.cancelledCount, 1)
    }

    func testUnknownModelReturns404AndWrongMethodReturns405() async throws {
        let backend = MockLocalAPIBackend()
        let server = LocalAPIServer(
            configuration: LocalAPIServerConfiguration(host: "127.0.0.1", port: 0),
            backend: backend)
        let port = try await server.start()
        defer { Task { await server.stop() } }
        let session = makeURLSession()

        // Unknown model -> 404 model_not_found
        var badModel = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        badModel.httpMethod = "POST"
        badModel.httpBody = Data(
            """
            {"model":"nonexistent","messages":[{"role":"user","content":"hi"}]}
            """.utf8)
        let (d1, r1) = try await session.data(for: badModel)
        XCTAssertEqual((r1 as? HTTPURLResponse)?.statusCode, 404)
        let e1 = try XCTUnwrap(JSONSerialization.jsonObject(with: d1) as? [String: [String: Any]])
        XCTAssertEqual(e1["error"]?["code"] as? String, "model_not_found")

        // Wrong method on /v1/models -> 405
        var badMethod = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/models")!)
        badMethod.httpMethod = "POST"
        let (_, r2) = try await session.data(for: badMethod)
        XCTAssertEqual((r2 as? HTTPURLResponse)?.statusCode, 405)
    }

    // MARK: - Tool Calls Streaming SSE & Non-Streaming JSON Integration Tests

    func testStreamingSSEQwen4XMLToolCallsWithThinkingMultipleCallsAndOneCharChunks() async throws {
        var behavior = MockLocalAPIBackend.Behavior()
        behavior.startsInsideThinking = true
        behavior.toolCallFormat = .qwenXML
        let raw =
            "Check <tool_call><function=ignored></function></tool_call> in thought.</think>\n\n"
            + "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
            + "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n"
            + "<tool_call>\n<function=get_time>\n</function>\n</tool_call>"
        behavior.chunks = raw.map { String($0) }
        behavior.promptTokens = 50
        behavior.completionTokens = 30

        let backend = MockLocalAPIBackend(behavior)
        let server = LocalAPIServer(
            configuration: LocalAPIServerConfiguration(host: "127.0.0.1", port: 0),
            backend: backend)
        let port = try await server.start()
        defer { Task { await server.stop() } }

        var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = Data(
            """
            {
              "model": "qwen4-35b-a3b",
              "messages": [{"role": "user", "content": "Paris weather and time"}],
              "tools": [
                {
                  "type": "function",
                  "function": {
                    "name": "get_weather",
                    "parameters": {
                      "type": "object",
                      "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"}
                      }
                    }
                  }
                },
                {
                  "type": "function",
                  "function": {"name": "get_time"}
                }
              ],
              "stream": true,
              "stream_options": {"include_usage": true}
            }
            """.utf8)

        let (data, resp) = try await makeURLSession().data(for: req)
        XCTAssertEqual((resp as? HTTPURLResponse)?.statusCode, 200)
        let body = try XCTUnwrap(String(data: data, encoding: .utf8))
        let events = body
            .components(separatedBy: "\n\n")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        XCTAssertEqual(events.last, "data: [DONE]")

        var reasoning = ""
        var content = ""
        var finishReason: String?
        var callsByIndex: [Int: (id: String, type: String, name: String, args: String)] = [:]
        var startDeltaCount = 0
        var argDeltaCount = 0

        for line in events.dropLast() {
            XCTAssertTrue(line.hasPrefix("data: "), line)
            let obj = try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any])
            guard let choices = obj["choices"] as? [[String: Any]] else { continue }
            for choice in choices {
                if let fr = choice["finish_reason"] as? String {
                    finishReason = fr
                }
                guard let delta = choice["delta"] as? [String: Any] else { continue }
                if let r = delta["reasoning_content"] as? String { reasoning.append(r) }
                if let c = delta["content"] as? String { content.append(c) }
                if let tcList = delta["tool_calls"] as? [[String: Any]] {
                    for tc in tcList {
                        let idx = try XCTUnwrap(tc["index"] as? Int)
                        let fn = try XCTUnwrap(tc["function"] as? [String: Any])
                        if let id = tc["id"] as? String {
                            startDeltaCount += 1
                            XCTAssertTrue(id.hasPrefix("call_"), id)
                            XCTAssertEqual(tc["type"] as? String, "function")
                            XCTAssertEqual(fn["arguments"] as? String, "")
                            let name = try XCTUnwrap(fn["name"] as? String)
                            callsByIndex[idx] = (id: id, type: "function", name: name, args: "")
                        } else {
                            argDeltaCount += 1
                            XCTAssertNil(tc["id"])
                            XCTAssertNil(tc["type"])
                            XCTAssertNil(fn["name"])
                            let frag = try XCTUnwrap(fn["arguments"] as? String)
                            callsByIndex[idx]?.args.append(frag)
                        }
                    }
                }
            }
        }

        XCTAssertEqual(
            reasoning, "Check <tool_call><function=ignored></function></tool_call> in thought.")
        XCTAssertEqual(content, "")
        XCTAssertEqual(finishReason, "tool_calls")
        XCTAssertEqual(startDeltaCount, 2)
        XCTAssertGreaterThan(argDeltaCount, 2)
        XCTAssertEqual(callsByIndex[0]?.name, "get_weather")
        let args0 = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(try XCTUnwrap(callsByIndex[0]?.args).utf8))
                as? [String: Any])
        XCTAssertEqual(args0["city"] as? String, "Paris")
        XCTAssertEqual(args0["days"] as? Int, 3)
        XCTAssertEqual(callsByIndex[1]?.name, "get_time")
        XCTAssertEqual(callsByIndex[1]?.args, "{}")
    }

    func testStreamingSSEDeepSeekDSMLToolCallsOneCharChunks() async throws {
        let d = "\u{FF5C}DSML\u{FF5C}"
        var behavior = MockLocalAPIBackend.Behavior()
        behavior.toolCallFormat = .deepSeekDSML
        let raw =
            "\n\n<\(d) calls>\n"
            + "<\(d) invoke name=\"lookup\">\n"
            + "<\(d) parameter name=\"query\" string=\"true\">Swift concurrency</\(d) parameter>\n"
            + "<\(d) parameter name=\"limit\" string=\"false\">5</\(d) parameter>\n"
            + "</\(d) invoke>\n"
            + "</\(d) calls>"
        behavior.chunks = raw.map { String($0) }

        let backend = MockLocalAPIBackend(behavior)
        let server = LocalAPIServer(
            configuration: LocalAPIServerConfiguration(host: "127.0.0.1", port: 0),
            backend: backend)
        let port = try await server.start()
        defer { Task { await server.stop() } }

        var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = Data(
            """
            {
              "model": "deepseek-v41-flash",
              "messages": [{"role": "user", "content": "Search Swift"}],
              "tools": [{"type": "function", "function": {"name": "lookup"}}],
              "stream": true
            }
            """.utf8)

        let (data, resp) = try await makeURLSession().data(for: req)
        XCTAssertEqual((resp as? HTTPURLResponse)?.statusCode, 200)
        let body = try XCTUnwrap(String(data: data, encoding: .utf8))
        let events = body
            .components(separatedBy: "\n\n")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        XCTAssertEqual(events.last, "data: [DONE]")

        var content = ""
        var finishReason: String?
        var name: String?
        var args = ""
        for line in events.dropLast() {
            let obj = try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any])
            for choice in (obj["choices"] as? [[String: Any]] ?? []) {
                if let fr = choice["finish_reason"] as? String { finishReason = fr }
                if let delta = choice["delta"] as? [String: Any] {
                    if let c = delta["content"] as? String { content.append(c) }
                    for tc in (delta["tool_calls"] as? [[String: Any]] ?? []) {
                        if let fn = tc["function"] as? [String: Any] {
                            if let n = fn["name"] as? String { name = n }
                            if let a = fn["arguments"] as? String { args.append(a) }
                        }
                    }
                }
            }
        }
        XCTAssertEqual(content, "")
        XCTAssertEqual(finishReason, "tool_calls")
        XCTAssertEqual(name, "lookup")
        let parsedArgs = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(args.utf8)) as? [String: Any])
        XCTAssertEqual(parsedArgs["query"] as? String, "Swift concurrency")
        XCTAssertEqual(parsedArgs["limit"] as? Int, 5)
    }

    func testNonStreamingJSONToolCallsLengthPreservationAndNonToolIsolation() async throws {
        // 1. Non-streaming tool call -> message.content is JSON null, finish_reason is "tool_calls".
        do {
            var behavior = MockLocalAPIBackend.Behavior()
            behavior.toolCallFormat = .qwenXML
            behavior.chunks = [
                "<tool_call>\n<function=ping>\n<parameter=host>\n127.0.0.1\n</parameter>\n</function>\n</tool_call>"
            ]
            let backend = MockLocalAPIBackend(behavior)
            let server = LocalAPIServer(
                configuration: LocalAPIServerConfiguration(host: "127.0.0.1", port: 0),
                backend: backend)
            let port = try await server.start()
            defer { Task { await server.stop() } }

            var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
            req.httpMethod = "POST"
            req.httpBody = Data(
                """
                {
                  "model": "qwen4-35b-a3b",
                  "messages": [{"role": "user", "content": "Ping"}],
                  "tools": [{"type": "function", "function": {"name": "ping"}}],
                  "stream": false
                }
                """.utf8)
            let (data, resp) = try await makeURLSession().data(for: req)
            XCTAssertEqual((resp as? HTTPURLResponse)?.statusCode, 200)
            let rawObj = try XCTUnwrap(
                JSONSerialization.jsonObject(with: data) as? [String: Any])
            let choice0 = try XCTUnwrap((rawObj["choices"] as? [[String: Any]])?.first)
            XCTAssertEqual(choice0["finish_reason"] as? String, "tool_calls")
            let msg = try XCTUnwrap(choice0["message"] as? [String: Any])
            XCTAssertTrue(msg["content"] is NSNull, "Empty content with tool_calls must be null")

            let decoded = try JSONDecoder().decode(OpenAIChatCompletionResponse.self, from: data)
            XCTAssertNil(decoded.choices.first?.message.content)
            XCTAssertEqual(decoded.choices.first?.message.toolCalls?.count, 1)
            XCTAssertEqual(decoded.choices.first?.message.toolCalls?.first?.function.name, "ping")
            XCTAssertEqual(
                decoded.choices.first?.message.toolCalls?.first?.function.arguments,
                "{\"host\":\"127.0.0.1\"}")
        }

        // 2. Truncated by max_tokens (`finishReason == "length"`) keeps `"length"` even if a tool call started.
        do {
            var behavior = MockLocalAPIBackend.Behavior()
            behavior.toolCallFormat = .qwenXML
            behavior.finishReason = "length"
            behavior.chunks = ["<tool_call>\n<function=ping>\n<parameter=host>\n127.0"]
            let backend = MockLocalAPIBackend(behavior)
            let server = LocalAPIServer(
                configuration: LocalAPIServerConfiguration(host: "127.0.0.1", port: 0),
                backend: backend)
            let port = try await server.start()
            defer { Task { await server.stop() } }

            var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
            req.httpMethod = "POST"
            req.httpBody = Data(
                """
                {
                  "model": "qwen4-35b-a3b",
                  "messages": [{"role": "user", "content": "Ping"}],
                  "tools": [{"type": "function", "function": {"name": "ping"}}],
                  "max_tokens": 5,
                  "stream": false
                }
                """.utf8)
            let (data, resp) = try await makeURLSession().data(for: req)
            XCTAssertEqual((resp as? HTTPURLResponse)?.statusCode, 200)
            let decoded = try JSONDecoder().decode(OpenAIChatCompletionResponse.self, from: data)
            XCTAssertEqual(decoded.choices.first?.finishReason, "length")
            XCTAssertEqual(decoded.choices.first?.message.toolCalls?.count, 1)
        }

        // 3. No tools or tool_choice: "none" -> raw markup passes verbatim in content, finish_reason: "stop".
        do {
            let rawMarkup = "<tool_call>\n<function=ping>\n</function>\n</tool_call>"
            var behavior = MockLocalAPIBackend.Behavior()
            behavior.toolCallFormat = .qwenXML
            behavior.chunks = [rawMarkup]
            let backend = MockLocalAPIBackend(behavior)
            let server = LocalAPIServer(
                configuration: LocalAPIServerConfiguration(host: "127.0.0.1", port: 0),
                backend: backend)
            let port = try await server.start()
            defer { Task { await server.stop() } }

            var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
            req.httpMethod = "POST"
            req.httpBody = Data(
                """
                {
                  "model": "qwen4-35b-a3b",
                  "messages": [{"role": "user", "content": "Show an example tag"}],
                  "tools": [{"type": "function", "function": {"name": "ping"}}],
                  "tool_choice": "none",
                  "stream": false
                }
                """.utf8)
            let (data, resp) = try await makeURLSession().data(for: req)
            XCTAssertEqual((resp as? HTTPURLResponse)?.statusCode, 200)
            let decoded = try JSONDecoder().decode(OpenAIChatCompletionResponse.self, from: data)
            XCTAssertEqual(decoded.choices.first?.finishReason, "stop")
            XCTAssertEqual(decoded.choices.first?.message.content, rawMarkup)
            XCTAssertNil(decoded.choices.first?.message.toolCalls)
        }
    }

    func testMultiTurnToolRoundTripPassesHistoryToBackend() async throws {
        var behavior = MockLocalAPIBackend.Behavior()
        behavior.chunks = ["It is 21C in Paris."]
        let backend = MockLocalAPIBackend(behavior)
        let server = LocalAPIServer(
            configuration: LocalAPIServerConfiguration(host: "127.0.0.1", port: 0),
            backend: backend)
        let port = try await server.start()
        defer { Task { await server.stop() } }

        var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        req.httpMethod = "POST"
        req.httpBody = Data(
            """
            {
              "model": "qwen4-35b-a3b",
              "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {
                  "role": "assistant",
                  "content": null,
                  "tool_calls": [
                    {"id": "call_abc", "type": "function", "function": {"name": "get_weather", "arguments": "{\\"city\\":\\"Paris\\"}"}}
                  ]
                },
                {"role": "tool", "tool_call_id": "call_abc", "name": "get_weather", "content": "21C sunny"}
              ],
              "tools": [{"type": "function", "function": {"name": "get_weather"}}],
              "stream": false
            }
            """.utf8)
        let (data, resp) = try await makeURLSession().data(for: req)
        XCTAssertEqual((resp as? HTTPURLResponse)?.statusCode, 200)
        let decoded = try JSONDecoder().decode(OpenAIChatCompletionResponse.self, from: data)
        XCTAssertEqual(decoded.choices.first?.message.content, "It is 21C in Paris.")
        XCTAssertEqual(decoded.choices.first?.finishReason, "stop")
        XCTAssertNil(decoded.choices.first?.message.toolCalls)

        let observed = try XCTUnwrap(backend.observedRequests.first)
        XCTAssertEqual(observed.messages.count, 3)
        XCTAssertEqual(observed.messages[1].toolCalls?.first?.id, "call_abc")
        XCTAssertEqual(observed.messages[2].role, .tool)
        XCTAssertEqual(observed.messages[2].toolCallId, "call_abc")
        XCTAssertEqual(observed.messages[2].content, "21C sunny")
    }

    // MARK: - Raw TCP Helper

    private func sendRawTCP(port: UInt16, payload: Data) async throws -> Data {
        let conn = NWConnection(
            host: .ipv4(.loopback), port: NWEndpoint.Port(rawValue: port)!, using: .tcp)
        let queue = DispatchQueue(label: "test.raw.tcp")
        conn.start(queue: queue)
        defer { conn.cancel() }

        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            conn.send(content: payload, completion: .contentProcessed { err in
                if let err { cont.resume(throwing: err) } else { cont.resume() }
            })
        }

        var received = Data()
        while true {
            let (chunk, done): (Data?, Bool) = try await withCheckedThrowingContinuation { cont in
                conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) {
                    data, _, isComplete, error in
                    if let error {
                        cont.resume(throwing: error)
                    } else {
                        cont.resume(returning: (data, isComplete))
                    }
                }
            }
            if let chunk { received.append(chunk) }
            if done { break }
        }
        return received
    }
}

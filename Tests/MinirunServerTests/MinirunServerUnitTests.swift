import Foundation
import XCTest

@testable import MinirunServer

final class MinirunServerUnitTests: XCTestCase {
    // MARK: - HTTP1RequestParser

    func testParseContentLengthRequestInTrickleChunks() throws {
        let raw = Data(
            ("POST /v1/chat/completions?foo=1 HTTP/1.1\r\n"
                + "Host: 127.0.0.1:11435\r\n"
                + "Content-Type: application/json\r\n"
                + "Content-Length: 13\r\n\r\n"
                + "{\"hello\":123}").utf8)
        var parser = HTTP1RequestParser()
        var result: HTTP1RequestParser.ParseResult = .needMoreData
        for byte in raw {
            result = try parser.append(Data([byte]))
        }
        guard case .complete(let request) = result else {
            return XCTFail("Expected complete HTTP request")
        }
        XCTAssertEqual(request.method, "POST")
        XCTAssertEqual(request.path, "/v1/chat/completions")
        XCTAssertEqual(request.query, "foo=1")
        XCTAssertEqual(request.header("content-type"), "application/json")
        XCTAssertEqual(String(data: request.body, encoding: .utf8), "{\"hello\":123}")
    }

    func testParseChunkedRequestWithExtensionsAndTrailers() throws {
        let text = [
            "POST /v1/chat/completions HTTP/1.1",
            "Host: localhost",
            "Transfer-Encoding: chunked",
            "",
            "5;ext=1",
            "Hello",
            "7",
            ", world",
            "0",
            "X-Trailer: yes",
            "",
            "",
        ].joined(separator: "\r\n")
        let raw = Data(text.utf8)
        var parser = HTTP1RequestParser()
        var result: HTTP1RequestParser.ParseResult = .needMoreData
        for i in stride(from: 0, to: raw.count, by: 3) {
            let end = min(raw.count, i + 3)
            result = try parser.append(raw.subdata(in: i..<end))
        }
        guard case .complete(let request) = result else {
            return XCTFail("Expected complete chunked request")
        }
        XCTAssertEqual(String(data: request.body, encoding: .utf8), "Hello, world")
    }

    func testParserEnforcesCapsAndRejectsMalformedRequests() {
        // Header cap -> 413
        do {
            var parser = HTTP1RequestParser(maxHeaderBytes: 32, maxBodyBytes: 1024)
            _ = try parser.append(Data(("GET /health HTTP/1.1\r\nX-Pad: " + String(repeating: "a", count: 40)).utf8))
            XCTFail("Expected 413")
        } catch let error as OpenAIAPIError {
            XCTAssertEqual(error.statusCode, 413)
        } catch {
            XCTFail("Unexpected error: \(error)")
        }

        // Body cap -> 413
        do {
            var parser = HTTP1RequestParser(maxHeaderBytes: 1024, maxBodyBytes: 8)
            _ = try parser.append(Data("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 9\r\n\r\n123456789".utf8))
            XCTFail("Expected 413")
        } catch let error as OpenAIAPIError {
            XCTAssertEqual(error.statusCode, 413)
        } catch {
            XCTFail("Unexpected error: \(error)")
        }

        // Both Transfer-Encoding and Content-Length -> 400
        do {
            var parser = HTTP1RequestParser()
            _ = try parser.append(
                Data("POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n".utf8))
            XCTFail("Expected 400")
        } catch let error as OpenAIAPIError {
            XCTAssertEqual(error.statusCode, 400)
        } catch {
            XCTFail("Unexpected error: \(error)")
        }

        // Conflicting Content-Length -> 400
        do {
            var parser = HTTP1RequestParser()
            _ = try parser.append(
                Data("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\n".utf8))
            XCTFail("Expected 400")
        } catch let error as OpenAIAPIError {
            XCTAssertEqual(error.statusCode, 400)
        } catch {
            XCTFail("Unexpected error: \(error)")
        }
    }

    // MARK: - OpenAI Wire Types & Validation

    func testRequestDecodingSupportsTextPartsDeveloperRoleAndMaxCompletionTokens() throws {
        let json = """
        {
          "model": "qwen4-35b-a3b",
          "messages": [
            {"role": "developer", "content": "Be terse."},
            {"role": "user", "content": [{"type": "text", "text": "Hello "}, {"type": "text", "text": "world"}]}
          ],
          "max_tokens": 50,
          "max_completion_tokens": 25,
          "temperature": 0.7,
          "top_p": 0.9,
          "seed": 42,
          "stop": ["END", "STOP"],
          "reasoning_effort": "low",
          "stream": true,
          "stream_options": {"include_usage": true}
        }
        """
        let decoded = try JSONDecoder().decode(
            OpenAIChatCompletionRequest.self, from: Data(json.utf8))
        let validated = try decoded.validated()
        XCTAssertEqual(validated.model, "qwen4-35b-a3b")
        XCTAssertEqual(validated.messages.count, 2)
        XCTAssertEqual(validated.messages[0].role, .developer)
        XCTAssertEqual(validated.messages[1].content, "Hello world")
        XCTAssertEqual(validated.maxTokens, 25, "max_completion_tokens wins over max_tokens")
        XCTAssertEqual(validated.temperature, 0.7, accuracy: 1e-6)
        XCTAssertEqual(validated.topP, 0.9, accuracy: 1e-6)
        XCTAssertEqual(validated.seed, 42)
        XCTAssertEqual(validated.stopSequences, ["END", "STOP"])
        XCTAssertEqual(validated.reasoningEffort, .low)
        XCTAssertTrue(validated.stream)
        XCTAssertTrue(validated.includeUsageInStream)
    }

    func testRequestRejectsNonTextPartsAndNOverOneAndTooManyStops() {
        let nonText = """
        {"model":"m","messages":[{"role":"user","content":[{"type":"image_url","text":"x"}]}]}
        """
        XCTAssertThrowsError(
            try JSONDecoder().decode(OpenAIChatCompletionRequest.self, from: Data(nonText.utf8))
        ) { error in
            XCTAssertEqual((error as? OpenAIAPIError)?.statusCode, 400)
        }

        let nTwo = """
        {"model":"m","messages":[{"role":"user","content":"hi"}],"n":2}
        """
        XCTAssertThrowsError(
            try JSONDecoder().decode(OpenAIChatCompletionRequest.self, from: Data(nTwo.utf8)).validated()
        ) { error in
            XCTAssertEqual((error as? OpenAIAPIError)?.statusCode, 400)
            XCTAssertEqual((error as? OpenAIAPIError)?.param, "n")
        }

        let fiveStops = """
        {"model":"m","messages":[{"role":"user","content":"hi"}],"stop":["a","b","c","d","e"]}
        """
        XCTAssertThrowsError(
            try JSONDecoder().decode(OpenAIChatCompletionRequest.self, from: Data(fiveStops.utf8)).validated()
        ) { error in
            XCTAssertEqual((error as? OpenAIAPIError)?.statusCode, 400)
            XCTAssertEqual((error as? OpenAIAPIError)?.param, "stop")
        }
    }

    func testErrorEnvelopeAlwaysEncodesParamNull() throws {
        let err = OpenAIAPIError.authentication("Bad token")
        let data = try JSONEncoder().encode(err.envelope)
        let raw = try XCTUnwrap(String(data: data, encoding: .utf8))
        XCTAssertTrue(raw.contains("\"param\":null"), raw)
        XCTAssertTrue(raw.contains("\"type\":\"authentication_error\""), raw)
    }

    // MARK: - ThinkingStreamSplitter

    func testThinkingStreamSplitterArbitraryOneCharacterSplitsNoTagLeakage() {
        let inputs: [(startsInside: Bool, raw: String, expectedReasoning: String, expectedContent: String)] = [
            (true, "step 1\nstep 2</think>Final answer!", "step 1\nstep 2", "Final answer!"),
            (false, "<think>hidden</think>visible", "hidden", "visible"),
            (false, "before<think>mid</think>after", "mid", "beforeafter"),
            (true, "partial </thi not a tag</think>done", "partial </thi not a tag", "done"),
            (true, "still thinking with <tricky tail</thi", "still thinking with <tricky tail</thi", ""),
        ]

        for testCase in inputs {
            var splitter = ThinkingStreamSplitter(startsInsideThinking: testCase.startsInside)
            var reasoning = ""
            var content = ""
            for ch in testCase.raw {
                for seg in splitter.push(String(ch)) {
                    switch seg.channel {
                    case .reasoning: reasoning.append(seg.text)
                    case .content: content.append(seg.text)
                    }
                }
            }
            for seg in splitter.finish() {
                switch seg.channel {
                case .reasoning: reasoning.append(seg.text)
                case .content: content.append(seg.text)
                }
            }
            XCTAssertEqual(reasoning, testCase.expectedReasoning, testCase.raw)
            XCTAssertEqual(content, testCase.expectedContent, testCase.raw)
            XCTAssertFalse(reasoning.contains("<think>"))
            XCTAssertFalse(reasoning.contains("</think>"))
            XCTAssertFalse(content.contains("<think>"))
            XCTAssertFalse(content.contains("</think>"))
        }
    }

    // MARK: - StopSequenceFilter

    func testStopSequenceFilterNeverLeaksPrefixAcrossTokenSplits() {
        var filter = StopSequenceFilter(stopSequences: ["STOP_HERE", "END"])
        let chunks = ["Hello ", "wor", "ld ", "ST", "OP", "_HE", "RE", " trailing"]
        var emitted = ""
        var matched = false
        for chunk in chunks {
            let out = filter.push(chunk)
            emitted.append(out.emitted)
            XCTAssertFalse(emitted.contains("STOP"), "Stop prefix leaked: \(emitted)")
            if out.matchedStop {
                matched = true
                break
            }
        }
        XCTAssertTrue(matched)
        XCTAssertEqual(emitted, "Hello world ")
        XCTAssertEqual(filter.finish(), "")
    }

    func testStopSequenceFilterPreservesMultibyteUTF8Boundaries() {
        var filter = StopSequenceFilter(stopSequences: ["🛑STOP"])
        let chunks = ["你好", "世界", "🚀", "正常文本"]
        var emitted = ""
        for chunk in chunks {
            let out = filter.push(chunk)
            emitted.append(out.emitted)
            XCTAssertFalse(out.matchedStop)
        }
        emitted.append(filter.finish())
        XCTAssertEqual(emitted, "你好世界🚀正常文本")
    }

    func testStopSequenceFilterMatchesLiteralNewlineInsideCRLFRegardlessOfChunkSplit() {
        // Without `.literal`, Swift grapheme-cluster matching treats "\r\n" as one Character
        // and fails to match "\n" when both bytes arrive in one chunk.
        var wholeFilter = StopSequenceFilter(stopSequences: ["\n"])
        let wholeOut = wholeFilter.push("hello\r\nworld")
        XCTAssertTrue(wholeOut.matchedStop)
        XCTAssertEqual(wholeOut.emitted, "hello\r")

        var splitFilter = StopSequenceFilter(stopSequences: ["\n"])
        let part1 = splitFilter.push("hello\r")
        XCTAssertFalse(part1.matchedStop)
        let part2 = splitFilter.push("\nworld")
        XCTAssertTrue(part2.matchedStop)
        XCTAssertEqual(part1.emitted + part2.emitted, "hello\r")
    }

    // MARK: - ServerExecutionQueue

    func testExecutionQueueFIFOOverflowAndCancellationEviction() async throws {
        let queue = ServerExecutionQueue(maxQueuedRequests: 1)
        let firstStarted = AsyncStream<Void>.makeStream()
        let releaseFirst = AsyncStream<Void>.makeStream()
        let orderLock = NSLock()
        var order: [String] = []

        let t1 = Task {
            let token = LocalAPICancellationToken()
            try await queue.runExclusive(cancellation: token) {
                orderLock.withLock { order.append("first-start") }
                firstStarted.continuation.yield(())
                for await _ in releaseFirst.stream { break }
                orderLock.withLock { order.append("first-end") }
            }
        }

        for await _ in firstStarted.stream { break }

        // Enqueue waiter #2 (fills the 1-slot queue).
        let token2 = LocalAPICancellationToken()
        let t2 = Task {
            try await queue.runExclusive(cancellation: token2) {
                orderLock.withLock { order.append("second") }
            }
        }

        // Wait until status reports queued == 1.
        for _ in 0..<100 {
            if await queue.status.queued == 1 { break }
            try await Task.sleep(nanoseconds: 5_000_000)
        }
        let statusWhileFull = await queue.status
        XCTAssertEqual(statusWhileFull, .init(busy: true, queued: 1))

        // 3rd request must fail immediately with 429.
        do {
            try await queue.runExclusive(cancellation: LocalAPICancellationToken()) {
                XCTFail("Should not execute when queue is full")
            }
            XCTFail("Expected 429")
        } catch let err as OpenAIAPIError {
            XCTAssertEqual(err.statusCode, 429)
        }

        // Evict waiter #2 via cancellation; queue count drops to 0 immediately.
        token2.cancel()
        do {
            try await t2.value
            XCTFail("Expected CancellationError")
        } catch is CancellationError {
            // expected
        }
        for _ in 0..<100 {
            if await queue.status.queued == 0 { break }
            try await Task.sleep(nanoseconds: 5_000_000)
        }
        let statusAfterEvict = await queue.status
        XCTAssertEqual(statusAfterEvict.queued, 0)

        // Now waiter #4 can enqueue and run after #1 finishes.
        let t4 = Task {
            try await queue.runExclusive(cancellation: LocalAPICancellationToken()) {
                orderLock.withLock { order.append("fourth") }
            }
        }
        for _ in 0..<100 {
            if await queue.status.queued == 1 { break }
            try await Task.sleep(nanoseconds: 5_000_000)
        }

        releaseFirst.continuation.yield(())
        try await t1.value
        try await t4.value

        XCTAssertEqual(orderLock.withLock { order }, ["first-start", "first-end", "fourth"])
        let finalStatus = await queue.status
        XCTAssertEqual(finalStatus, .init(busy: false, queued: 0))
    }

    func testConstantTimeCompare() {
        XCTAssertTrue(ConstantTimeCompare.equals("secret-token-123", "secret-token-123"))
        XCTAssertFalse(ConstantTimeCompare.equals("secret-token-123", "secret-token-124"))
        XCTAssertFalse(ConstantTimeCompare.equals("secret", "secret-longer"))
    }

    // MARK: - Tool Call Request Decoding, Validation & Response Encoding

    func testRequestDecodingAndValidationForToolsToolChoiceAndToolMessages() throws {
        let json = """
        {
          "model": "qwen4-35b-a3b",
          "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Weather in Paris?"},
            {
              "role": "assistant",
              "content": null,
              "tool_calls": [
                {
                  "id": "call_1",
                  "type": "function",
                  "function": {"name": "get_weather", "arguments": "{\\"city\\":\\"Paris\\"}"}
                }
              ]
            },
            {
              "role": "tool",
              "tool_call_id": "call_1",
              "name": "get_weather",
              "content": "{\\"temp_c\\": 21}"
            }
          ],
          "tools": [
            {
              "type": "function",
              "function": {
                "name": "get_weather",
                "description": "Get current weather",
                "parameters": {
                  "type": "object",
                  "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"}
                  },
                  "required": ["city"]
                }
              }
            }
          ],
          "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
          "parallel_tool_calls": true
        }
        """
        let decoded = try JSONDecoder().decode(
            OpenAIChatCompletionRequest.self, from: Data(json.utf8))
        let validated = try decoded.validated()
        XCTAssertEqual(validated.messages.count, 4)
        XCTAssertEqual(validated.messages[2].role, .assistant)
        XCTAssertEqual(validated.messages[2].content, "")
        XCTAssertEqual(validated.messages[2].toolCalls?.count, 1)
        XCTAssertEqual(validated.messages[2].toolCalls?.first?.id, "call_1")
        XCTAssertEqual(validated.messages[2].toolCalls?.first?.function.name, "get_weather")
        XCTAssertEqual(validated.messages[3].role, .tool)
        XCTAssertEqual(validated.messages[3].toolCallId, "call_1")
        XCTAssertEqual(validated.messages[3].name, "get_weather")
        XCTAssertEqual(validated.tools.count, 1)
        XCTAssertEqual(validated.toolChoice, .function(name: "get_weather"))
        XCTAssertEqual(validated.parallelToolCalls, true)

        // Canonical schema JSON is deterministic.
        let canonical = validated.tools[0].canonicalJSONString()
        XCTAssertTrue(canonical.contains("\"type\":\"function\""), canonical)
        XCTAssertTrue(canonical.contains("\"name\":\"get_weather\""), canonical)
    }

    func testRequestRejectsInvalidToolsToolChoiceAndToolRoleMessages() {
        let missingToolCallID = """
        {"model":"m","messages":[{"role":"tool","content":"ok"}]}
        """
        XCTAssertThrowsError(
            try JSONDecoder().decode(
                OpenAIChatCompletionRequest.self, from: Data(missingToolCallID.utf8)
            ).validated()
        ) { error in
            XCTAssertEqual((error as? OpenAIAPIError)?.statusCode, 400)
            XCTAssertEqual((error as? OpenAIAPIError)?.param, "messages")
        }

        let userWithToolCalls = """
        {
          "model": "m",
          "messages": [{
            "role": "user",
            "content": "hi",
            "tool_calls": [{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]
          }]
        }
        """
        XCTAssertThrowsError(
            try JSONDecoder().decode(
                OpenAIChatCompletionRequest.self, from: Data(userWithToolCalls.utf8)
            ).validated()
        ) { error in
            XCTAssertEqual((error as? OpenAIAPIError)?.statusCode, 400)
            XCTAssertEqual((error as? OpenAIAPIError)?.param, "messages")
        }

        let unknownChoiceFunc = """
        {
          "model": "m",
          "messages": [{"role": "user", "content": "hi"}],
          "tools": [{"type": "function", "function": {"name": "a"}}],
          "tool_choice": {"type": "function", "function": {"name": "missing"}}
        }
        """
        XCTAssertThrowsError(
            try JSONDecoder().decode(
                OpenAIChatCompletionRequest.self, from: Data(unknownChoiceFunc.utf8)
            ).validated()
        ) { error in
            XCTAssertEqual((error as? OpenAIAPIError)?.statusCode, 400)
            XCTAssertEqual((error as? OpenAIAPIError)?.param, "tool_choice")
        }

        let requiredWithoutTools = """
        {"model":"m","messages":[{"role":"user","content":"hi"}],"tool_choice":"required"}
        """
        XCTAssertThrowsError(
            try JSONDecoder().decode(
                OpenAIChatCompletionRequest.self, from: Data(requiredWithoutTools.utf8)
            ).validated()
        ) { error in
            XCTAssertEqual((error as? OpenAIAPIError)?.statusCode, 400)
            XCTAssertEqual((error as? OpenAIAPIError)?.param, "tool_choice")
        }

        let badToolType = """
        {
          "model": "m",
          "messages": [{"role": "user", "content": "hi"}],
          "tools": [{"type": "code_interpreter", "function": {"name": "run"}}]
        }
        """
        XCTAssertThrowsError(
            try JSONDecoder().decode(
                OpenAIChatCompletionRequest.self, from: Data(badToolType.utf8)
            ).validated()
        ) { error in
            XCTAssertEqual((error as? OpenAIAPIError)?.statusCode, 400)
            XCTAssertEqual((error as? OpenAIAPIError)?.param, "tools")
        }
    }

    func testNonStreamingResponseEncodesNullContentWhenToolCallsPresentAndEmptyStringOtherwise()
        throws
    {
        let withTools = OpenAIChatCompletionResponse(
            id: "chatcmpl-1",
            created: 1_700_000_000,
            model: "qwen4-35b-a3b",
            content: "",
            reasoningContent: nil,
            toolCalls: [
                OpenAIToolCall(
                    id: "call_1",
                    function: .init(name: "get_time", arguments: "{}"))
            ],
            finishReason: "tool_calls",
            usage: OpenAIUsage(promptTokens: 10, completionTokens: 5))
        let withToolsData = try JSONEncoder().encode(withTools)
        let withToolsJSON = try XCTUnwrap(String(data: withToolsData, encoding: .utf8))
        XCTAssertTrue(withToolsJSON.contains("\"content\":null"), withToolsJSON)
        XCTAssertTrue(withToolsJSON.contains("\"tool_calls\":["), withToolsJSON)

        let noTools = OpenAIChatCompletionResponse(
            id: "chatcmpl-2",
            created: 1_700_000_000,
            model: "qwen4-35b-a3b",
            content: "",
            reasoningContent: nil,
            toolCalls: nil,
            finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 10, completionTokens: 0))
        let noToolsData = try JSONEncoder().encode(noTools)
        let noToolsJSON = try XCTUnwrap(String(data: noToolsData, encoding: .utf8))
        XCTAssertTrue(noToolsJSON.contains("\"content\":\"\""), noToolsJSON)
        XCTAssertFalse(noToolsJSON.contains("\"tool_calls\""), noToolsJSON)
    }

    // MARK: - ToolCallStreamParser

    private func makeSampleTools() -> [OpenAIToolDefinition] {
        [
            OpenAIToolDefinition(
                function: OpenAIFunctionDefinition(
                    name: "get_weather",
                    description: "Weather lookup",
                    parameters: .object([
                        "type": .string("object"),
                        "properties": .object([
                            "city": .object(["type": .string("string")]),
                            "zip": .object(["type": .string("string")]),
                            "days": .object(["type": .string("integer")]),
                            "include_hourly": .object(["type": .string("boolean")]),
                            "tags": .object(["type": .string("array")]),
                        ]),
                    ]))),
            OpenAIToolDefinition(
                function: OpenAIFunctionDefinition(name: "get_time")),
        ]
    }

    private func collectOneCharSplit(
        _ raw: String,
        format: OpenAIToolCallFormat,
        tools: [OpenAIToolDefinition] = []
    ) -> (content: String, calls: [(id: String, name: String, arguments: String)], rawEvents: [ToolCallStreamEvent]) {
        final class Counter: @unchecked Sendable {
            var n = 0
            func next() -> String {
                n += 1
                return "call_\(n)"
            }
        }
        let counter = Counter()
        var parser = ToolCallStreamParser(
            format: format, tools: tools, idGenerator: { counter.next() })
        var allEvents: [ToolCallStreamEvent] = []
        for ch in raw {
            allEvents.append(contentsOf: parser.push(String(ch)))
        }
        allEvents.append(contentsOf: parser.finish())

        var content = ""
        var calls: [(id: String, name: String, arguments: String)] = []
        for event in allEvents {
            switch event {
            case .content(let text):
                content.append(text)
            case .toolCallStart(let index, let id, let name):
                XCTAssertEqual(index, calls.count, "Tool call indices must be sequential")
                calls.append((id: id, name: name, arguments: ""))
            case .toolCallArgumentsDelta(let index, let args):
                calls[index].arguments.append(args)
            }
        }
        return (content, calls, allEvents)
    }

    func testToolCallStreamParserQwen4XMLOneCharSplitsAndStreamingStringArgs() throws {
        let raw = """
        <tool_call>
        <function=get_weather>
        <parameter=city>
        San "Francisco"
        CA
        </parameter>
        <parameter=zip>
        02139
        </parameter>
        <parameter=days>
        3
        </parameter>
        <parameter=include_hourly>
        true
        </parameter>
        <parameter=tags>
        ["rain", "wind"]
        </parameter>
        </function>
        </tool_call>
        <tool_call>
        <function=get_time>
        </function>
        </tool_call>
        """
        let result = collectOneCharSplit(raw, format: .qwenXML, tools: makeSampleTools())
        XCTAssertEqual(result.content, "")
        XCTAssertEqual(result.calls.count, 2)

        // Verify string parameters streamed incrementally (multiple argument delta events).
        let argDeltasForCall0 = result.rawEvents.filter {
            if case .toolCallArgumentsDelta(0, _) = $0 { return true }
            return false
        }
        XCTAssertGreaterThan(argDeltasForCall0.count, 5, "String arguments should stream live")

        XCTAssertEqual(result.calls[0].id, "call_1")
        XCTAssertEqual(result.calls[0].name, "get_weather")
        let args0 = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(result.calls[0].arguments.utf8))
                as? [String: Any])
        XCTAssertEqual(args0["city"] as? String, "San \"Francisco\"\nCA")
        XCTAssertEqual(args0["zip"] as? String, "02139")
        XCTAssertEqual(args0["days"] as? Int, 3)
        XCTAssertEqual(args0["include_hourly"] as? Bool, true)
        XCTAssertEqual(args0["tags"] as? [String], ["rain", "wind"])

        XCTAssertEqual(result.calls[1].id, "call_2")
        XCTAssertEqual(result.calls[1].name, "get_time")
        XCTAssertEqual(result.calls[1].arguments, "{}")

        // CRLF (`\r\n`) template newlines both as whole chunk and 1-scalar split must strip cleanly.
        let crlfRaw =
            "<tool_call>\r\n<function=get_weather>\r\n<parameter=city>\r\nBerlin\r\n</parameter>\r\n"
            + "</function>\r\n</tool_call>"
        for splitByScalar in [false, true] {
            var p = ToolCallStreamParser(
                format: .qwenXML, tools: makeSampleTools(), idGenerator: { "call_crlf" })
            var evs: [ToolCallStreamEvent] = []
            if splitByScalar {
                for scalar in crlfRaw.unicodeScalars {
                    evs.append(contentsOf: p.push(String(scalar)))
                }
            } else {
                evs.append(contentsOf: p.push(crlfRaw))
            }
            evs.append(contentsOf: p.finish())
            let joinedArgs = evs.compactMap { ev -> String? in
                if case .toolCallArgumentsDelta(0, let a) = ev { return a }
                return nil
            }.joined()
            XCTAssertEqual(joinedArgs, "{\"city\":\"Berlin\"}")
        }
    }

    func testToolCallStreamParserQwen4JSONInToolCallAndMalformedFallback() throws {
        let valid = """
        Checking now.
        <tool_call>
        {"name": "get_weather", "arguments": {"city": "Tokyo", "days": 2}}
        </tool_call>
        <tool_call>
        {"name": "get_time", "arguments": "{}"}
        </tool_call>
        """
        let result = collectOneCharSplit(valid, format: .qwenXML)
        XCTAssertEqual(result.content, "Checking now.\n")
        XCTAssertEqual(result.calls.count, 2)
        XCTAssertEqual(result.calls[0].name, "get_weather")
        let parsed = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(result.calls[0].arguments.utf8))
                as? [String: Any])
        XCTAssertEqual(parsed["city"] as? String, "Tokyo")
        XCTAssertEqual(parsed["days"] as? Int, 2)
        XCTAssertEqual(result.calls[1].name, "get_time")
        XCTAssertEqual(result.calls[1].arguments, "{}")

        // Malformed JSON inside `<tool_call>` falls back to content instead of dropping text.
        let malformed = "Example: <tool_call>{not valid json}</tool_call> end"
        let fallback = collectOneCharSplit(malformed, format: .qwenXML)
        XCTAssertEqual(fallback.calls.count, 0)
        XCTAssertEqual(fallback.content, malformed)
    }

    func testToolCallStreamParserDeepSeekDSMLSpacedAndCompactOneCharSplits() throws {
        let d = "\u{FF5C}DSML\u{FF5C}"
        let spaced = """

        <\(d) calls>
        <\(d) invoke name="get_weather">
        <\(d) parameter name="city" string="true">New York\nNY</\(d) parameter>
        <\(d) parameter string="false" name="days">5</\(d) parameter>
        <\(d) parameter name="meta" string="false">{"unit":"metric"}</\(d) parameter>
        </\(d) invoke>
        <\(d) invoke name="get_time">
        </\(d) invoke>
        </\(d) calls>
        """
        let r1 = collectOneCharSplit(spaced, format: .deepSeekDSML)
        XCTAssertEqual(r1.content, "")
        XCTAssertEqual(r1.calls.count, 2)
        XCTAssertEqual(r1.calls[0].name, "get_weather")
        let args0 = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(r1.calls[0].arguments.utf8)) as? [String: Any])
        XCTAssertEqual(args0["city"] as? String, "New York\nNY")
        XCTAssertEqual(args0["days"] as? Int, 5)
        XCTAssertEqual((args0["meta"] as? [String: String])?["unit"], "metric")
        XCTAssertEqual(r1.calls[1].name, "get_time")
        XCTAssertEqual(r1.calls[1].arguments, "{}")

        // Compact `<｜DSML｜function_calls>` / `<｜DSML｜invoke>` / `<｜DSML｜parameter>` variant
        let compact =
            "<\(d)function_calls>"
            + "<\(d)invoke name=\"search\">"
            + "<\(d)parameter name=\"q\" string=\"true\">hello \"world\"</\(d)parameter>"
            + "<\(d)parameter name=\"limit\" string=\"false\">10</\(d)parameter>"
            + "</\(d)invoke>"
            + "</\(d)function_calls>"
        let r2 = collectOneCharSplit(compact, format: .auto)
        XCTAssertEqual(r2.content, "")
        XCTAssertEqual(r2.calls.count, 1)
        XCTAssertEqual(r2.calls[0].name, "search")
        let args2 = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(r2.calls[0].arguments.utf8)) as? [String: Any])
        XCTAssertEqual(args2["q"] as? String, "hello \"world\"")
        XCTAssertEqual(args2["limit"] as? Int, 10)
    }

    func testToolCallStreamParserDeepSeekDSMLLiteralClosePrefixInsideParameterValues() throws {
        let d = "\u{FF5C}DSML\u{FF5C}"

        // 1. `string="true"` containing literal `</｜DSML｜` (no `>`) before real `</｜DSML｜ parameter>`,
        // followed by a second parameter `b`. Must not swallow the real close tag or parameter `b`.
        let stringCase =
            "<\(d) calls>\n"
            + "<\(d) invoke name=\"echo\">\n"
            + "<\(d) parameter name=\"a\" string=\"true\">prefix </\(d) text</\(d) parameter>\n"
            + "<\(d) parameter name=\"b\" string=\"true\">ok</\(d) parameter>\n"
            + "</\(d) invoke>\n"
            + "</\(d) calls>"
        for wholeChunk in [false, true] {
            let calls: [(id: String, name: String, arguments: String)]
            if wholeChunk {
                var p = ToolCallStreamParser(format: .deepSeekDSML, idGenerator: { "call_1" })
                let events = p.push(stringCase) + p.finish()
                var args = ""
                var name = ""
                for ev in events {
                    if case .toolCallStart(0, _, let n) = ev { name = n }
                    if case .toolCallArgumentsDelta(0, let a) = ev { args.append(a) }
                }
                calls = [(id: "call_1", name: name, arguments: args)]
            } else {
                let r = collectOneCharSplit(stringCase, format: .deepSeekDSML)
                XCTAssertEqual(r.content, "")
                calls = r.calls
            }
            XCTAssertEqual(calls.count, 1)
            XCTAssertEqual(calls[0].name, "echo")
            let parsed = try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(calls[0].arguments.utf8)) as? [String: Any])
            XCTAssertEqual(parsed["a"] as? String, "prefix </\(d) text")
            XCTAssertEqual(parsed["b"] as? String, "ok")
        }

        // 2. `string="false"` containing `{"k":"</｜DSML｜ x"}` before real `</｜DSML｜ parameter>`,
        // followed by parameter `b`.
        let jsonCase =
            "<\(d) calls>\n"
            + "<\(d) invoke name=\"send\">\n"
            + "<\(d) parameter name=\"a\" string=\"false\">{\"k\":\"</\(d) x\"}</\(d) parameter>\n"
            + "<\(d) parameter name=\"b\" string=\"true\">ok</\(d) parameter>\n"
            + "</\(d) invoke>\n"
            + "</\(d) calls>"
        for wholeChunk in [false, true] {
            let calls: [(id: String, name: String, arguments: String)]
            if wholeChunk {
                var p = ToolCallStreamParser(format: .deepSeekDSML, idGenerator: { "call_1" })
                let events = p.push(jsonCase) + p.finish()
                var args = ""
                var name = ""
                for ev in events {
                    if case .toolCallStart(0, _, let n) = ev { name = n }
                    if case .toolCallArgumentsDelta(0, let a) = ev { args.append(a) }
                }
                calls = [(id: "call_1", name: name, arguments: args)]
            } else {
                let r = collectOneCharSplit(jsonCase, format: .deepSeekDSML)
                XCTAssertEqual(r.content, "")
                calls = r.calls
            }
            XCTAssertEqual(calls.count, 1)
            XCTAssertEqual(calls[0].name, "send")
            let parsed = try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(calls[0].arguments.utf8)) as? [String: Any])
            XCTAssertEqual((parsed["a"] as? [String: String])?["k"], "</\(d) x")
            XCTAssertEqual(parsed["b"] as? String, "ok")
        }
    }

    func testToolCallStreamParserNeverParsesInsideThinkBlocksAndNeverLeaksPartialTags() throws {
        let raw =
            "I should maybe call <tool_call><function=fake></function></tool_call> first."
            + "</think>\n\n"
            + "Comparing a < b and <tool_caller> ok.\n"
            + "<tool_call>\n<function=get_time>\n</function>\n</tool_call>"
        var splitter = ThinkingStreamSplitter(startsInsideThinking: true)
        var parser = ToolCallStreamParser(format: .qwenXML, idGenerator: { "call_fixed" })

        var reasoning = ""
        var content = ""
        var calls: [(id: String, name: String, arguments: String)] = []

        func handle(_ segments: [ThinkingSegment]) {
            for seg in segments {
                switch seg.channel {
                case .reasoning:
                    reasoning.append(seg.text)
                case .content:
                    for ev in parser.push(seg.text) {
                        switch ev {
                        case .content(let t):
                            XCTAssertFalse(t.contains("<tool_call>"), "Leaked tag: \(t)")
                            XCTAssertFalse(t.contains("<function="), "Leaked tag: \(t)")
                            content.append(t)
                        case .toolCallStart(let i, let id, let name):
                            XCTAssertEqual(i, calls.count)
                            calls.append((id, name, ""))
                        case .toolCallArgumentsDelta(let i, let a):
                            calls[i].arguments.append(a)
                        }
                    }
                }
            }
        }

        for ch in raw {
            handle(splitter.push(String(ch)))
        }
        handle(splitter.finish())
        for ev in parser.finish() {
            switch ev {
            case .content(let t): content.append(t)
            case .toolCallStart(let i, let id, let name):
                XCTAssertEqual(i, calls.count)
                calls.append((id, name, ""))
            case .toolCallArgumentsDelta(let i, let a):
                calls[i].arguments.append(a)
            }
        }

        XCTAssertTrue(reasoning.contains("<tool_call><function=fake></function></tool_call>"))
        XCTAssertEqual(content, "\n\nComparing a < b and <tool_caller> ok.\n")
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls[0].name, "get_time")
        XCTAssertEqual(calls[0].arguments, "{}")
    }
}

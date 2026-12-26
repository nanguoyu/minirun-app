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
}

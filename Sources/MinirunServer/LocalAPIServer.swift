import Foundation
import Network

/// Native `Network.framework` (`NWListener` / `NWConnection`) OpenAI-compatible HTTP/1.1 + SSE
/// local API server.
///
/// Serves:
/// - `OPTIONS *` (CORS preflight, no auth required)
/// - `GET /health` (liveness + active/queued status, no auth required)
/// - `GET /v1/models`
/// - `POST /v1/chat/completions` (streaming SSE and non-streaming JSON)
public final class LocalAPIServer: @unchecked Sendable {
    public enum ServerError: Error, LocalizedError, Sendable {
        case invalidHost(String)
        case listenerFailed(String)
        case alreadyRunning

        public var errorDescription: String? {
            switch self {
            case .invalidHost(let host):
                return "Invalid bind host '\(host)'"
            case .listenerFailed(let detail):
                return "Failed to bind local API listener: \(detail)"
            case .alreadyRunning:
                return "LocalAPIServer is already running"
            }
        }
    }

    public let configuration: LocalAPIServerConfiguration
    private let backend: any LocalAPIBackend
    public let executionQueue: ServerExecutionQueue

    private let listenerQueue = DispatchQueue(label: "minirun.local-api.listener")
    private let stateLock = NSLock()
    private var listener: NWListener?
    private var _boundPort: UInt16?
    private var activeConnections: [UUID: ActiveConnection] = [:]

    private struct ActiveConnection {
        let connection: NWConnection
        let cancellation: LocalAPICancellationToken
    }

    public init(
        configuration: LocalAPIServerConfiguration = LocalAPIServerConfiguration(),
        backend: any LocalAPIBackend,
        externalArbiter: (any ExternalRunArbiter)? = nil
    ) {
        self.configuration = configuration
        self.backend = backend
        self.executionQueue = ServerExecutionQueue(
            maxQueuedRequests: configuration.maxQueuedRequests,
            externalArbiter: externalArbiter)
    }

    /// The bound TCP port once started, or `nil` when stopped.
    public var boundPort: UInt16? {
        stateLock.withLock { _boundPort }
    }

    /// Start listening on `configuration.host:configuration.port` and return the bound port.
    @discardableResult
    public func start() async throws -> UInt16 {
        let parameters = NWParameters.tcp
        parameters.allowLocalEndpointReuse = true
        let endpointHost = try Self.resolveHost(configuration.host)
        if configuration.port == 0 {
            parameters.requiredLocalEndpoint = NWEndpoint.hostPort(
                host: endpointHost, port: .any)
        } else {
            guard let nwPort = NWEndpoint.Port(rawValue: configuration.port) else {
                throw ServerError.listenerFailed("Invalid port \(configuration.port)")
            }
            parameters.requiredLocalEndpoint = NWEndpoint.hostPort(
                host: endpointHost, port: nwPort)
        }

        let created: NWListener
        do {
            created = try NWListener(using: parameters)
        } catch {
            throw ServerError.listenerFailed(String(describing: error))
        }

        let alreadyRunning: Bool = stateLock.withLock {
            if self.listener != nil { return true }
            self.listener = created
            return false
        }
        if alreadyRunning {
            created.cancel()
            throw ServerError.alreadyRunning
        }

        created.newConnectionHandler = { [weak self] connection in
            self?.accept(connection)
        }

        return try await withCheckedThrowingContinuation { continuation in
            final class ResumeGate: @unchecked Sendable {
                private let lock = NSLock()
                private var resumed = false
                private let continuation: CheckedContinuation<UInt16, Error>

                init(_ continuation: CheckedContinuation<UInt16, Error>) {
                    self.continuation = continuation
                }

                func resume(_ result: Result<UInt16, Error>) {
                    let shouldResume: Bool = lock.withLock {
                        guard !resumed else { return false }
                        resumed = true
                        return true
                    }
                    guard shouldResume else { return }
                    continuation.resume(with: result)
                }
            }
            let gate = ResumeGate(continuation)

            created.stateUpdateHandler = { [weak self] state in
                switch state {
                case .ready:
                    let port = created.port?.rawValue ?? self?.configuration.port ?? 0
                    self?.stateLock.withLock { self?._boundPort = port }
                    gate.resume(.success(port))
                case .failed(let error):
                    self?.stateLock.withLock {
                        if self?.listener === created {
                            self?.listener = nil
                            self?._boundPort = nil
                        }
                    }
                    created.cancel()
                    gate.resume(.failure(ServerError.listenerFailed(String(describing: error))))
                case .cancelled:
                    self?.stateLock.withLock {
                        if self?.listener === created {
                            self?.listener = nil
                            self?._boundPort = nil
                        }
                    }
                    gate.resume(.failure(ServerError.listenerFailed("Listener cancelled before ready")))
                default:
                    break
                }
            }
            created.start(queue: listenerQueue)
        }
    }

    /// Stop listening and cancel all active connections and in-flight requests.
    public func stop() async {
        let (activeListener, connections): (NWListener?, [ActiveConnection]) = stateLock.withLock {
            let l = self.listener
            self.listener = nil
            self._boundPort = nil
            let conns = Array(self.activeConnections.values)
            self.activeConnections.removeAll()
            return (l, conns)
        }
        activeListener?.cancel()
        for entry in connections {
            entry.cancellation.cancel()
            entry.connection.cancel()
        }
    }

    // MARK: - Connection lifecycle

    private func accept(_ connection: NWConnection) {
        let id = UUID()
        let clientCancellation = LocalAPICancellationToken()
        let connQueue = DispatchQueue(label: "minirun.local-api.conn.\(id.uuidString)")

        stateLock.withLock {
            activeConnections[id] = ActiveConnection(
                connection: connection, cancellation: clientCancellation)
        }

        connection.stateUpdateHandler = { [weak self] state in
            switch state {
            case .failed, .cancelled:
                clientCancellation.cancel()
                self?.removeConnection(id: id)
            default:
                break
            }
        }
        connection.start(queue: connQueue)

        Task { [weak self] in
            guard let self else {
                connection.cancel()
                return
            }
            await self.handleConnection(
                id: id, connection: connection, connQueue: connQueue,
                clientCancellation: clientCancellation)
        }
    }

    private func removeConnection(id: UUID) {
        stateLock.withLock {
            _ = activeConnections.removeValue(forKey: id)
        }
    }

    private func handleConnection(
        id: UUID,
        connection: NWConnection,
        connQueue: DispatchQueue,
        clientCancellation: LocalAPICancellationToken
    ) async {
        defer {
            clientCancellation.cancel()
            connection.cancel()
            removeConnection(id: id)
        }

        let request: HTTP1Request
        do {
            request = try await readHTTPRequest(from: connection, cancellation: clientCancellation)
        } catch let apiError as OpenAIAPIError {
            await sendError(apiError, on: connection)
            return
        } catch {
            return
        }

        // Start a background EOF monitor so client TCP FIN / RST cancels queued or
        // in-flight requests immediately even before the next write.
        startDisconnectMonitor(on: connection, cancellation: clientCancellation)

        await route(
            request, on: connection, connQueue: connQueue, clientCancellation: clientCancellation)
    }

    private func readHTTPRequest(
        from connection: NWConnection,
        cancellation: LocalAPICancellationToken
    ) async throws -> HTTP1Request {
        var parser = HTTP1RequestParser(
            maxHeaderBytes: configuration.maxHeaderBytes,
            maxBodyBytes: configuration.maxRequestBodyBytes)

        while !cancellation.isCancelled {
            let chunk: (data: Data?, isComplete: Bool) = try await withCheckedThrowingContinuation {
                continuation in
                connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) {
                    content, _, isComplete, error in
                    if let error {
                        continuation.resume(throwing: error)
                    } else {
                        continuation.resume(returning: (content, isComplete))
                    }
                }
            }
            if let data = chunk.data, !data.isEmpty {
                switch try parser.append(data) {
                case .complete(let request):
                    return request
                case .needMoreData:
                    break
                }
            }
            if chunk.isComplete {
                throw OpenAIAPIError.invalidRequest("Incomplete HTTP request before EOF")
            }
        }
        throw CancellationError()
    }

    /// Keeps one read pending after the HTTP request body has been consumed so a client
    /// closing the socket immediately fires `cancellation.cancel()`.
    private func startDisconnectMonitor(
        on connection: NWConnection,
        cancellation: LocalAPICancellationToken
    ) {
        guard !cancellation.isCancelled else { return }
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1024) {
            [weak self] _, _, isComplete, error in
            if isComplete || error != nil {
                cancellation.cancel()
            } else if !cancellation.isCancelled {
                self?.startDisconnectMonitor(on: connection, cancellation: cancellation)
            }
        }
    }

    // MARK: - Routing

    private func route(
        _ request: HTTP1Request,
        on connection: NWConnection,
        connQueue: DispatchQueue,
        clientCancellation: LocalAPICancellationToken
    ) async {
        // CORS preflight: always allowed without authentication.
        if request.method == "OPTIONS" {
            let response = HTTP1ResponseEncoder.noContentResponse(
                corsOrigin: configuration.corsAllowedOrigin)
            await sendFinal(response, on: connection)
            return
        }

        // Liveness endpoint: always allowed without authentication.
        if request.path == "/health" {
            guard request.method == "GET" else {
                await sendError(
                    .methodNotAllowed(request.method, path: request.path), on: connection)
                return
            }
            let models = await backend.listModels().map(\.id)
            let status = await executionQueue.status
            let payload = OpenAIHealthResponse(
                status: "ok", models: models, busy: status.busy, queued: status.queued)
            await sendJSON(statusCode: 200, payload, on: connection)
            return
        }

        // Bearer authentication on all `/v1/*` routes when configured.
        if request.path.hasPrefix("/v1/") {
            if let expectedToken = configuration.effectiveBearerToken {
                guard let provided = Self.extractBearerToken(from: request),
                    ConstantTimeCompare.equals(provided, expectedToken)
                else {
                    await sendError(.authentication(), on: connection)
                    return
                }
            }
        }

        switch request.path {
        case "/v1/models":
            guard request.method == "GET" else {
                await sendError(
                    .methodNotAllowed(request.method, path: request.path), on: connection)
                return
            }
            let models = await backend.listModels()
            await sendJSON(statusCode: 200, OpenAIModelListResponse(data: models), on: connection)

        case "/v1/chat/completions":
            guard request.method == "POST" else {
                await sendError(
                    .methodNotAllowed(request.method, path: request.path), on: connection)
                return
            }
            await handleChatCompletions(
                request, on: connection, connQueue: connQueue,
                clientCancellation: clientCancellation)

        default:
            await sendError(
                .notFound("Unknown endpoint '\(request.method) \(request.path)'"), on: connection)
        }
    }

    // MARK: - /v1/chat/completions

    private func handleChatCompletions(
        _ httpRequest: HTTP1Request,
        on connection: NWConnection,
        connQueue: DispatchQueue,
        clientCancellation: LocalAPICancellationToken
    ) async {
        let validated: ValidatedChatCompletionRequest
        do {
            let decoded = try JSONDecoder().decode(
                OpenAIChatCompletionRequest.self, from: httpRequest.body)
            validated = try decoded.validated()
        } catch let apiError as OpenAIAPIError {
            await sendError(apiError, on: connection)
            return
        } catch {
            await sendError(
                .invalidRequest("Invalid JSON request body: \(error.localizedDescription)"),
                on: connection)
            return
        }

        // Reject unknown model before queuing so callers receive immediate 404.
        let availableModels = await backend.listModels()
        guard availableModels.contains(where: { $0.id == validated.model }) else {
            await sendError(.modelNotFound(validated.model), on: connection)
            return
        }

        let completionID = "chatcmpl-\(UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased())"
        let created = Int(Date().timeIntervalSince1970)
        let startsInsideThinking = await backend.startsInsideThinking(for: validated)
        let activeToolCallFormat: OpenAIToolCallFormat?
        if validated.allowsToolCalls {
            let format = await backend.toolCallFormat(for: validated)
            activeToolCallFormat = (format == .none) ? nil : format
        } else {
            activeToolCallFormat = nil
        }

        if validated.stream {
            await executeStreamingCompletion(
                validated,
                completionID: completionID,
                created: created,
                startsInsideThinking: startsInsideThinking,
                toolCallFormat: activeToolCallFormat,
                on: connection,
                connQueue: connQueue,
                clientCancellation: clientCancellation)
        } else {
            await executeNonStreamingCompletion(
                validated,
                completionID: completionID,
                created: created,
                startsInsideThinking: startsInsideThinking,
                toolCallFormat: activeToolCallFormat,
                on: connection,
                clientCancellation: clientCancellation)
        }
    }

    private func executeNonStreamingCompletion(
        _ request: ValidatedChatCompletionRequest,
        completionID: String,
        created: Int,
        startsInsideThinking: Bool,
        toolCallFormat: OpenAIToolCallFormat?,
        on connection: NWConnection,
        clientCancellation: LocalAPICancellationToken
    ) async {
        let backendCancellation = LocalAPICancellationToken()
        let linkID = clientCancellation.onCancel { backendCancellation.cancel() }
        defer { clientCancellation.removeCancelHandler(linkID) }

        final class Collector: @unchecked Sendable {
            private struct ToolCallBuilder {
                let id: String
                let name: String
                var arguments: String
            }

            private let lock = NSLock()
            private var stopFilter: StopSequenceFilter
            private var splitter: ThinkingStreamSplitter
            private var toolParser: ToolCallStreamParser?
            private var reasoning = ""
            private var content = ""
            private var toolCallBuilders: [ToolCallBuilder] = []
            private var matchedStop = false

            init(
                stopSequences: [String],
                startsInsideThinking: Bool,
                toolCallFormat: OpenAIToolCallFormat?,
                tools: [OpenAIToolDefinition]
            ) {
                self.stopFilter = StopSequenceFilter(stopSequences: stopSequences)
                self.splitter = ThinkingStreamSplitter(startsInsideThinking: startsInsideThinking)
                if let toolCallFormat {
                    self.toolParser = ToolCallStreamParser(format: toolCallFormat, tools: tools)
                }
            }

            func push(_ text: String, backendCancellation: LocalAPICancellationToken) {
                let shouldCancel: Bool = lock.withLock {
                    guard !matchedStop else { return false }
                    let out = stopFilter.push(text)
                    if !out.emitted.isEmpty {
                        consume(splitter.push(out.emitted))
                    }
                    if out.matchedStop {
                        matchedStop = true
                        consume(splitter.finish())
                        if var parser = toolParser {
                            consumeToolEvents(parser.finish())
                            toolParser = parser
                        }
                        return true
                    }
                    return false
                }
                if shouldCancel {
                    backendCancellation.cancel()
                }
            }

            func finalize() -> (
                content: String, reasoning: String?, toolCalls: [OpenAIToolCall]?,
                matchedStop: Bool
            ) {
                lock.withLock {
                    if !matchedStop {
                        let tail = stopFilter.finish()
                        if !tail.isEmpty {
                            consume(splitter.push(tail))
                        }
                        consume(splitter.finish())
                        if var parser = toolParser {
                            consumeToolEvents(parser.finish())
                            toolParser = parser
                        }
                    }
                    let calls: [OpenAIToolCall]? =
                        toolCallBuilders.isEmpty
                        ? nil
                        : toolCallBuilders.map {
                            OpenAIToolCall(
                                id: $0.id,
                                type: "function",
                                function: .init(name: $0.name, arguments: $0.arguments))
                        }
                    return (content, reasoning.isEmpty ? nil : reasoning, calls, matchedStop)
                }
            }

            private func consume(_ segments: [ThinkingSegment]) {
                for segment in segments {
                    switch segment.channel {
                    case .reasoning:
                        reasoning.append(segment.text)
                    case .content:
                        if var parser = toolParser {
                            let events = parser.push(segment.text)
                            toolParser = parser
                            consumeToolEvents(events)
                        } else {
                            content.append(segment.text)
                        }
                    }
                }
            }

            private func consumeToolEvents(_ events: [ToolCallStreamEvent]) {
                for event in events {
                    switch event {
                    case .content(let text):
                        content.append(text)
                    case .toolCallStart(let index, let id, let name):
                        while toolCallBuilders.count <= index {
                            toolCallBuilders.append(
                                ToolCallBuilder(id: id, name: name, arguments: ""))
                        }
                        toolCallBuilders[index] = ToolCallBuilder(
                            id: id, name: name, arguments: "")
                    case .toolCallArgumentsDelta(let index, let arguments):
                        if index < toolCallBuilders.count {
                            toolCallBuilders[index].arguments.append(arguments)
                        }
                    }
                }
            }
        }

        let collector = Collector(
            stopSequences: request.stopSequences,
            startsInsideThinking: startsInsideThinking,
            toolCallFormat: toolCallFormat,
            tools: request.tools)

        do {
            let result = try await executionQueue.runExclusive(cancellation: clientCancellation) {
                try await self.backend.executeChatCompletion(
                    request,
                    cancellation: backendCancellation,
                    onAccepted: {},
                    onTextDelta: { chunk in
                        collector.push(chunk, backendCancellation: backendCancellation)
                    })
            }
            if clientCancellation.isCancelled { return }
            let collected = collector.finalize()
            let baseReason = collected.matchedStop ? "stop" : result.finishReason
            let hasToolCalls = !(collected.toolCalls?.isEmpty ?? true)
            let finishReason =
                (hasToolCalls && baseReason != "length") ? "tool_calls" : baseReason
            let response = OpenAIChatCompletionResponse(
                id: completionID,
                created: created,
                model: request.model,
                content: collected.content,
                reasoningContent: collected.reasoning,
                toolCalls: collected.toolCalls,
                finishReason: finishReason,
                usage: OpenAIUsage(
                    promptTokens: result.promptTokens,
                    completionTokens: result.completionTokens,
                    cachedTokens: result.cachedTokens))
            await sendJSON(statusCode: 200, response, on: connection)
        } catch is CancellationError {
            if clientCancellation.isCancelled { return }
            let collected = collector.finalize()
            if collected.matchedStop {
                let hasToolCalls = !(collected.toolCalls?.isEmpty ?? true)
                let response = OpenAIChatCompletionResponse(
                    id: completionID,
                    created: created,
                    model: request.model,
                    content: collected.content,
                    reasoningContent: collected.reasoning,
                    toolCalls: collected.toolCalls,
                    finishReason: hasToolCalls ? "tool_calls" : "stop",
                    usage: OpenAIUsage(promptTokens: 0, completionTokens: 0, cachedTokens: 0))
                await sendJSON(statusCode: 200, response, on: connection)
            }
        } catch let apiError as OpenAIAPIError {
            if !clientCancellation.isCancelled {
                await sendError(apiError, on: connection)
            }
        } catch {
            if !clientCancellation.isCancelled {
                await sendError(.serverError(String(describing: error)), on: connection)
            }
        }
    }

    private func executeStreamingCompletion(
        _ request: ValidatedChatCompletionRequest,
        completionID: String,
        created: Int,
        startsInsideThinking: Bool,
        toolCallFormat: OpenAIToolCallFormat?,
        on connection: NWConnection,
        connQueue: DispatchQueue,
        clientCancellation: LocalAPICancellationToken
    ) async {
        let backendCancellation = LocalAPICancellationToken()
        let linkID = clientCancellation.onCancel { backendCancellation.cancel() }
        defer { clientCancellation.removeCancelHandler(linkID) }

        final class SSEPipeline: @unchecked Sendable {
            private let lock = NSLock()
            private let connection: NWConnection
            private let connQueue: DispatchQueue
            private let clientCancellation: LocalAPICancellationToken
            private let completionID: String
            private let created: Int
            private let model: String
            private let corsOrigin: String
            private let encoder = JSONEncoder()
            private var stopFilter: StopSequenceFilter
            private var splitter: ThinkingStreamSplitter
            private var toolParser: ToolCallStreamParser?
            private var emittedToolCalls = false
            private var headersSent = false
            private var matchedStop = false
            private var terminated = false

            init(
                connection: NWConnection,
                connQueue: DispatchQueue,
                clientCancellation: LocalAPICancellationToken,
                completionID: String,
                created: Int,
                model: String,
                corsOrigin: String,
                stopSequences: [String],
                startsInsideThinking: Bool,
                toolCallFormat: OpenAIToolCallFormat?,
                tools: [OpenAIToolDefinition]
            ) {
                self.connection = connection
                self.connQueue = connQueue
                self.clientCancellation = clientCancellation
                self.completionID = completionID
                self.created = created
                self.model = model
                self.corsOrigin = corsOrigin
                self.stopFilter = StopSequenceFilter(stopSequences: stopSequences)
                self.splitter = ThinkingStreamSplitter(startsInsideThinking: startsInsideThinking)
                if let toolCallFormat {
                    self.toolParser = ToolCallStreamParser(format: toolCallFormat, tools: tools)
                }
            }

            var hasSentHeaders: Bool { lock.withLock { headersSent } }
            var didMatchStop: Bool { lock.withLock { matchedStop } }

            func ensureStarted() {
                let frameToSend: Data? = lock.withLock {
                    guard !headersSent, !terminated, !clientCancellation.isCancelled else {
                        return nil
                    }
                    headersSent = true
                    var data = HTTP1ResponseEncoder.sseResponseHead(corsOrigin: corsOrigin)
                    let initial = OpenAIChatCompletionChunk(
                        id: completionID,
                        created: created,
                        model: model,
                        choices: [
                            .init(
                                index: 0,
                                delta: .init(role: "assistant", content: ""),
                                finishReason: nil)
                        ])
                    if let payload = try? encoder.encode(initial) {
                        data.append(HTTP1ResponseEncoder.sseChunkedEvent(payload: payload))
                    }
                    return data
                }
                if let frameToSend {
                    enqueueSend(frameToSend)
                }
            }

            func push(_ text: String, backendCancellation: LocalAPICancellationToken) {
                var frames: [Data] = []
                let shouldCancel: Bool = lock.withLock {
                    guard !terminated, !matchedStop, !clientCancellation.isCancelled else {
                        return false
                    }
                    if !headersSent {
                        headersSent = true
                        var head = HTTP1ResponseEncoder.sseResponseHead(corsOrigin: corsOrigin)
                        let initial = OpenAIChatCompletionChunk(
                            id: completionID,
                            created: created,
                            model: model,
                            choices: [
                                .init(
                                    index: 0,
                                    delta: .init(role: "assistant", content: ""),
                                    finishReason: nil)
                            ])
                        if let payload = try? encoder.encode(initial) {
                            head.append(HTTP1ResponseEncoder.sseChunkedEvent(payload: payload))
                        }
                        frames.append(head)
                    }
                    let out = stopFilter.push(text)
                    if !out.emitted.isEmpty {
                        frames.append(contentsOf: encodeSegments(splitter.push(out.emitted)))
                    }
                    if out.matchedStop {
                        matchedStop = true
                        frames.append(contentsOf: encodeSegments(splitter.finish()))
                        frames.append(contentsOf: finishToolParser())
                        return true
                    }
                    return false
                }
                for frame in frames {
                    enqueueSend(frame)
                }
                if shouldCancel {
                    backendCancellation.cancel()
                }
            }

            func finishStream(
                finishReason: String,
                usage: OpenAIUsage?
            ) async {
                let tailData: Data? = lock.withLock {
                    guard !terminated, !clientCancellation.isCancelled else { return nil }
                    terminated = true
                    var out = Data()
                    if !headersSent {
                        headersSent = true
                        out.append(HTTP1ResponseEncoder.sseResponseHead(corsOrigin: corsOrigin))
                        let initial = OpenAIChatCompletionChunk(
                            id: completionID,
                            created: created,
                            model: model,
                            choices: [
                                .init(
                                    index: 0,
                                    delta: .init(role: "assistant", content: ""),
                                    finishReason: nil)
                            ])
                        if let payload = try? encoder.encode(initial) {
                            out.append(HTTP1ResponseEncoder.sseChunkedEvent(payload: payload))
                        }
                    }
                    if !matchedStop {
                        let tail = stopFilter.finish()
                        if !tail.isEmpty {
                            for frame in encodeSegments(splitter.push(tail)) {
                                out.append(frame)
                            }
                        }
                        for frame in encodeSegments(splitter.finish()) {
                            out.append(frame)
                        }
                        for frame in finishToolParser() {
                            out.append(frame)
                        }
                    }
                    let baseReason = matchedStop ? "stop" : finishReason
                    let resolvedReason =
                        (emittedToolCalls && baseReason != "length") ? "tool_calls" : baseReason
                    let finalChunk = OpenAIChatCompletionChunk(
                        id: completionID,
                        created: created,
                        model: model,
                        choices: [.init(index: 0, delta: .init(), finishReason: resolvedReason)])
                    if let payload = try? encoder.encode(finalChunk) {
                        out.append(HTTP1ResponseEncoder.sseChunkedEvent(payload: payload))
                    }
                    if let usage {
                        let usageChunk = OpenAIChatCompletionChunk(
                            id: completionID,
                            created: created,
                            model: model,
                            choices: [],
                            usage: usage)
                        if let payload = try? encoder.encode(usageChunk) {
                            out.append(HTTP1ResponseEncoder.sseChunkedEvent(payload: payload))
                        }
                    }
                    out.append(HTTP1ResponseEncoder.sseChunkedDone())
                    out.append(HTTP1ResponseEncoder.chunkedTerminator)
                    return out
                }
                guard let tailData else { return }
                await sendFinalOnQueue(tailData)
            }

            private func encodeSegments(_ segments: [ThinkingSegment]) -> [Data] {
                var result: [Data] = []
                for segment in segments where !segment.text.isEmpty {
                    switch segment.channel {
                    case .reasoning:
                        let chunk = OpenAIChatCompletionChunk(
                            id: completionID,
                            created: created,
                            model: model,
                            choices: [
                                .init(
                                    index: 0,
                                    delta: .init(reasoningContent: segment.text),
                                    finishReason: nil)
                            ])
                        if let payload = try? encoder.encode(chunk) {
                            result.append(HTTP1ResponseEncoder.sseChunkedEvent(payload: payload))
                        }
                    case .content:
                        if var parser = toolParser {
                            let events = parser.push(segment.text)
                            toolParser = parser
                            result.append(contentsOf: encodeToolEvents(events))
                        } else {
                            let chunk = OpenAIChatCompletionChunk(
                                id: completionID,
                                created: created,
                                model: model,
                                choices: [
                                    .init(
                                        index: 0,
                                        delta: .init(content: segment.text),
                                        finishReason: nil)
                                ])
                            if let payload = try? encoder.encode(chunk) {
                                result.append(
                                    HTTP1ResponseEncoder.sseChunkedEvent(payload: payload))
                            }
                        }
                    }
                }
                return result
            }

            private func finishToolParser() -> [Data] {
                guard var parser = toolParser else { return [] }
                let events = parser.finish()
                toolParser = parser
                return encodeToolEvents(events)
            }

            private func encodeToolEvents(_ events: [ToolCallStreamEvent]) -> [Data] {
                var result: [Data] = []
                for event in events {
                    let delta: OpenAIChatCompletionChunk.Delta
                    switch event {
                    case .content(let text):
                        guard !text.isEmpty else { continue }
                        delta = .init(content: text)
                    case .toolCallStart(let index, let id, let name):
                        emittedToolCalls = true
                        delta = .init(
                            toolCalls: [
                                OpenAIToolCallDelta(
                                    index: index,
                                    id: id,
                                    type: "function",
                                    function: .init(name: name, arguments: ""))
                            ])
                    case .toolCallArgumentsDelta(let index, let arguments):
                        guard !arguments.isEmpty else { continue }
                        delta = .init(
                            toolCalls: [
                                OpenAIToolCallDelta(
                                    index: index,
                                    function: .init(arguments: arguments))
                            ])
                    }
                    let chunk = OpenAIChatCompletionChunk(
                        id: completionID,
                        created: created,
                        model: model,
                        choices: [.init(index: 0, delta: delta, finishReason: nil)])
                    if let payload = try? encoder.encode(chunk) {
                        result.append(HTTP1ResponseEncoder.sseChunkedEvent(payload: payload))
                    }
                }
                return result
            }

            private func enqueueSend(_ data: Data) {
                guard !data.isEmpty else { return }
                connQueue.async { [connection, clientCancellation] in
                    guard !clientCancellation.isCancelled else { return }
                    connection.send(
                        content: data,
                        completion: .contentProcessed { error in
                            if error != nil {
                                clientCancellation.cancel()
                            }
                        })
                }
            }

            private func sendFinalOnQueue(_ data: Data) async {
                await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                    connQueue.async { [connection] in
                        connection.send(
                            content: data,
                            contentContext: .finalMessage,
                            isComplete: true,
                            completion: .contentProcessed { _ in
                                continuation.resume()
                            })
                    }
                }
            }
        }

        let pipeline = SSEPipeline(
            connection: connection,
            connQueue: connQueue,
            clientCancellation: clientCancellation,
            completionID: completionID,
            created: created,
            model: request.model,
            corsOrigin: configuration.corsAllowedOrigin,
            stopSequences: request.stopSequences,
            startsInsideThinking: startsInsideThinking,
            toolCallFormat: toolCallFormat,
            tools: request.tools)

        do {
            let result = try await executionQueue.runExclusive(cancellation: clientCancellation) {
                try await self.backend.executeChatCompletion(
                    request,
                    cancellation: backendCancellation,
                    onAccepted: {
                        pipeline.ensureStarted()
                    },
                    onTextDelta: { chunk in
                        pipeline.push(chunk, backendCancellation: backendCancellation)
                    })
            }
            if clientCancellation.isCancelled { return }
            let usage = request.includeUsageInStream
                ? OpenAIUsage(
                    promptTokens: result.promptTokens,
                    completionTokens: result.completionTokens,
                    cachedTokens: result.cachedTokens)
                : nil
            await pipeline.finishStream(finishReason: result.finishReason, usage: usage)
        } catch is CancellationError {
            if clientCancellation.isCancelled { return }
            if pipeline.didMatchStop {
                let usage = request.includeUsageInStream
                    ? OpenAIUsage(promptTokens: 0, completionTokens: 0, cachedTokens: 0)
                    : nil
                await pipeline.finishStream(finishReason: "stop", usage: usage)
            }
        } catch let apiError as OpenAIAPIError {
            guard !clientCancellation.isCancelled else { return }
            if !pipeline.hasSentHeaders {
                await sendError(apiError, on: connection)
            } else {
                await sendMidStreamError(apiError, on: connection, connQueue: connQueue)
            }
        } catch {
            guard !clientCancellation.isCancelled else { return }
            let apiError = OpenAIAPIError.serverError(String(describing: error))
            if !pipeline.hasSentHeaders {
                await sendError(apiError, on: connection)
            } else {
                await sendMidStreamError(apiError, on: connection, connQueue: connQueue)
            }
        }
    }

    // MARK: - Helpers

    private func sendJSON<T: Encodable>(
        statusCode: Int, _ value: T, on connection: NWConnection
    ) async {
        let body = (try? JSONEncoder().encode(value)) ?? Data("{}".utf8)
        let response = HTTP1ResponseEncoder.jsonResponse(
            statusCode: statusCode, body: body, corsOrigin: configuration.corsAllowedOrigin)
        await sendFinal(response, on: connection)
    }

    private func sendError(_ error: OpenAIAPIError, on connection: NWConnection) async {
        let body = (try? JSONEncoder().encode(error.envelope)) ?? Data("{}".utf8)
        let response = HTTP1ResponseEncoder.jsonResponse(
            statusCode: error.statusCode, body: body, corsOrigin: configuration.corsAllowedOrigin)
        await sendFinal(response, on: connection)
    }

    private func sendMidStreamError(
        _ error: OpenAIAPIError, on connection: NWConnection, connQueue: DispatchQueue
    ) async {
        let payload = (try? JSONEncoder().encode(error.envelope)) ?? Data("{}".utf8)
        var frame = HTTP1ResponseEncoder.sseChunkedEvent(payload: payload)
        frame.append(HTTP1ResponseEncoder.sseChunkedDone())
        frame.append(HTTP1ResponseEncoder.chunkedTerminator)
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            connQueue.async {
                connection.send(
                    content: frame,
                    contentContext: .finalMessage,
                    isComplete: true,
                    completion: .contentProcessed { _ in
                        continuation.resume()
                    })
            }
        }
    }

    private func sendFinal(_ data: Data, on connection: NWConnection) async {
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            connection.send(
                content: data,
                contentContext: .finalMessage,
                isComplete: true,
                completion: .contentProcessed { _ in
                    continuation.resume()
                })
        }
    }

    private static func extractBearerToken(from request: HTTP1Request) -> String? {
        guard let header = request.header("Authorization") else { return nil }
        let parts = header.split(separator: " ", maxSplits: 1, omittingEmptySubsequences: true)
        guard parts.count == 2, parts[0].caseInsensitiveCompare("Bearer") == .orderedSame else {
            return nil
        }
        return String(parts[1]).trimmingCharacters(in: .whitespaces)
    }

    private static func resolveHost(_ host: String) throws -> NWEndpoint.Host {
        let trimmed = host.trimmingCharacters(in: .whitespacesAndNewlines)
        switch trimmed {
        case "127.0.0.1", "localhost":
            return .ipv4(.loopback)
        case "::1":
            return .ipv6(.loopback)
        case "0.0.0.0":
            return .ipv4(.any)
        case "::":
            return .ipv6(.any)
        default:
            if let v4 = IPv4Address(trimmed) {
                return .ipv4(v4)
            }
            if let v6 = IPv6Address(trimmed) {
                return .ipv6(v6)
            }
            throw ServerError.invalidHost(host)
        }
    }
}

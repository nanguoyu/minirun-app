import Foundation

/// Parsed HTTP/1.1 request head and complete body.
public struct HTTP1Request: Sendable, Equatable {
    public let method: String
    public let target: String
    public let path: String
    public let query: String?
    public let version: String
    public let headers: [(name: String, value: String)]
    public let body: Data

    public init(
        method: String,
        target: String,
        path: String,
        query: String?,
        version: String,
        headers: [(name: String, value: String)],
        body: Data
    ) {
        self.method = method
        self.target = target
        self.path = path
        self.query = query
        self.version = version
        self.headers = headers
        self.body = body
    }

    public func header(_ name: String) -> String? {
        headers.first { $0.name.caseInsensitiveCompare(name) == .orderedSame }?.value
    }

    public func headers(named name: String) -> [String] {
        headers.compactMap {
            $0.name.caseInsensitiveCompare(name) == .orderedSame ? $0.value : nil
        }
    }

    public static func == (lhs: HTTP1Request, rhs: HTTP1Request) -> Bool {
        lhs.method == rhs.method
            && lhs.target == rhs.target
            && lhs.path == rhs.path
            && lhs.query == rhs.query
            && lhs.version == rhs.version
            && lhs.body == rhs.body
            && lhs.headers.count == rhs.headers.count
            && zip(lhs.headers, rhs.headers).allSatisfy { $0.name == $1.name && $0.value == $1.value }
    }
}

/// Incremental HTTP/1.1 request parser supporting both `Content-Length` and
/// `Transfer-Encoding: chunked`, with strict header and body size caps.
public struct HTTP1RequestParser: Sendable {
    public enum ParseResult: Sendable, Equatable {
        case needMoreData
        case complete(HTTP1Request)
    }

    private enum BodyFraming {
        case none
        case contentLength(Int)
        case chunked
    }

    private struct ParsedHead {
        let method: String
        let target: String
        let path: String
        let query: String?
        let version: String
        let headers: [(name: String, value: String)]
        let framing: BodyFraming
    }

    private enum ChunkState {
        case sizeLine
        case payload(remaining: Int)
        case payloadCRLF
        case trailers
    }

    public let maxHeaderBytes: Int
    public let maxBodyBytes: Int

    private var buffer = Data()
    private var head: ParsedHead?
    private var chunkState: ChunkState = .sizeLine
    private var decodedChunkedBody = Data()

    private static let crlf = Data([0x0D, 0x0A])
    private static let doubleCRLF = Data([0x0D, 0x0A, 0x0D, 0x0A])

    public init(maxHeaderBytes: Int = 64 * 1024, maxBodyBytes: Int = 8 * 1024 * 1024) {
        self.maxHeaderBytes = maxHeaderBytes
        self.maxBodyBytes = maxBodyBytes
    }

    public mutating func append(_ chunk: Data) throws -> ParseResult {
        if !chunk.isEmpty {
            buffer.append(chunk)
        }

        if head == nil {
            guard let headerEnd = buffer.range(of: Self.doubleCRLF) else {
                if buffer.count > maxHeaderBytes {
                    throw OpenAIAPIError.payloadTooLarge(
                        "HTTP request headers exceed maximum size of \(maxHeaderBytes) bytes")
                }
                return .needMoreData
            }
            let headByteCount = headerEnd.upperBound - buffer.startIndex
            if headByteCount > maxHeaderBytes {
                throw OpenAIAPIError.payloadTooLarge(
                    "HTTP request headers exceed maximum size of \(maxHeaderBytes) bytes")
            }
            let headData = buffer.subdata(in: buffer.startIndex..<headerEnd.lowerBound)
            buffer.removeSubrange(buffer.startIndex..<headerEnd.upperBound)
            head = try parseHead(headData)
        }

        guard let parsedHead = head else { return .needMoreData }

        switch parsedHead.framing {
        case .none:
            return .complete(
                HTTP1Request(
                    method: parsedHead.method,
                    target: parsedHead.target,
                    path: parsedHead.path,
                    query: parsedHead.query,
                    version: parsedHead.version,
                    headers: parsedHead.headers,
                    body: Data()))

        case .contentLength(let expectedLength):
            guard buffer.count >= expectedLength else {
                return .needMoreData
            }
            let body = Data(buffer.prefix(expectedLength))
            buffer.removeFirst(expectedLength)
            return .complete(
                HTTP1Request(
                    method: parsedHead.method,
                    target: parsedHead.target,
                    path: parsedHead.path,
                    query: parsedHead.query,
                    version: parsedHead.version,
                    headers: parsedHead.headers,
                    body: body))

        case .chunked:
            return try parseChunkedBody(parsedHead: parsedHead)
        }
    }

    private func parseHead(_ data: Data) throws -> ParsedHead {
        guard let text = String(data: data, encoding: .utf8)
            ?? String(data: data, encoding: .isoLatin1)
        else {
            throw OpenAIAPIError.invalidRequest("Malformed HTTP request header encoding")
        }
        let lines = text.components(separatedBy: "\r\n")
        guard let requestLine = lines.first, !requestLine.isEmpty else {
            throw OpenAIAPIError.invalidRequest("Empty HTTP request line")
        }
        let parts = requestLine.split(separator: " ", omittingEmptySubsequences: false)
        guard parts.count == 3 else {
            throw OpenAIAPIError.invalidRequest("Malformed HTTP request line")
        }
        let method = String(parts[0])
        let target = String(parts[1])
        let version = String(parts[2])
        guard !method.isEmpty, !target.isEmpty,
            version == "HTTP/1.1" || version == "HTTP/1.0"
        else {
            throw OpenAIAPIError.invalidRequest("Unsupported or malformed HTTP version '\(version)'")
        }

        let path: String
        let query: String?
        if let qIndex = target.firstIndex(of: "?") {
            path = String(target[..<qIndex])
            query = String(target[target.index(after: qIndex)...])
        } else {
            path = target
            query = nil
        }

        var headers: [(name: String, value: String)] = []
        headers.reserveCapacity(max(0, lines.count - 1))
        for line in lines.dropFirst() {
            guard let colon = line.firstIndex(of: ":") else {
                throw OpenAIAPIError.invalidRequest("Malformed HTTP header line")
            }
            let name = String(line[..<colon]).trimmingCharacters(in: .whitespaces)
            guard !name.isEmpty else {
                throw OpenAIAPIError.invalidRequest("Empty HTTP header name")
            }
            let value = String(line[line.index(after: colon)...])
                .trimmingCharacters(in: .whitespaces)
            headers.append((name: name, value: value))
        }

        let transferEncodings = headers
            .filter { $0.name.caseInsensitiveCompare("Transfer-Encoding") == .orderedSame }
            .map(\.value)
        let contentLengths = headers
            .filter { $0.name.caseInsensitiveCompare("Content-Length") == .orderedSame }
            .map(\.value)

        if !transferEncodings.isEmpty && !contentLengths.isEmpty {
            throw OpenAIAPIError.invalidRequest(
                "Request must not specify both Transfer-Encoding and Content-Length")
        }

        let framing: BodyFraming
        if !transferEncodings.isEmpty {
            let tokens = transferEncodings
                .flatMap { $0.split(separator: ",") }
                .map { $0.trimmingCharacters(in: .whitespaces).lowercased() }
            guard tokens == ["chunked"] else {
                throw OpenAIAPIError.invalidRequest(
                    "Unsupported Transfer-Encoding '\(transferEncodings.joined(separator: ", "))'")
            }
            framing = .chunked
        } else if !contentLengths.isEmpty {
            var parsedLength: Int?
            for raw in contentLengths {
                guard !raw.isEmpty, raw.allSatisfy(\.isASCII), raw.allSatisfy(\.isNumber),
                    let value = Int(raw), value >= 0
                else {
                    throw OpenAIAPIError.invalidRequest("Invalid Content-Length '\(raw)'")
                }
                if let existing = parsedLength, existing != value {
                    throw OpenAIAPIError.invalidRequest("Conflicting Content-Length headers")
                }
                parsedLength = value
            }
            let length = parsedLength ?? 0
            if length > maxBodyBytes {
                throw OpenAIAPIError.payloadTooLarge(
                    "Request body of \(length) bytes exceeds maximum of \(maxBodyBytes) bytes")
            }
            framing = length == 0 ? .none : .contentLength(length)
        } else {
            framing = .none
        }

        return ParsedHead(
            method: method,
            target: target,
            path: path,
            query: query,
            version: version,
            headers: headers,
            framing: framing)
    }

    private mutating func parseChunkedBody(parsedHead: ParsedHead) throws -> ParseResult {
        while true {
            switch chunkState {
            case .sizeLine:
                guard let lineEnd = buffer.range(of: Self.crlf) else {
                    if buffer.count > 1024 {
                        throw OpenAIAPIError.invalidRequest("Malformed HTTP chunk size line")
                    }
                    return .needMoreData
                }
                let lineData = buffer.subdata(in: buffer.startIndex..<lineEnd.lowerBound)
                buffer.removeSubrange(buffer.startIndex..<lineEnd.upperBound)
                guard let lineStr = String(data: lineData, encoding: .ascii) else {
                    throw OpenAIAPIError.invalidRequest("Non-ASCII HTTP chunk size line")
                }
                let sizeToken = (lineStr.split(separator: ";", maxSplits: 1).first.map(String.init) ?? "")
                    .trimmingCharacters(in: .whitespaces)
                guard !sizeToken.isEmpty, let chunkSize = Int(sizeToken, radix: 16), chunkSize >= 0
                else {
                    throw OpenAIAPIError.invalidRequest("Invalid HTTP chunk size '\(sizeToken)'")
                }
                if chunkSize == 0 {
                    chunkState = .trailers
                } else {
                    let (newTotal, overflow) = decodedChunkedBody.count.addingReportingOverflow(
                        chunkSize)
                    if overflow || newTotal > maxBodyBytes {
                        throw OpenAIAPIError.payloadTooLarge(
                            "Chunked request body exceeds maximum of \(maxBodyBytes) bytes")
                    }
                    chunkState = .payload(remaining: chunkSize)
                }

            case .payload(let remaining):
                guard buffer.count >= remaining else {
                    return .needMoreData
                }
                decodedChunkedBody.append(buffer.prefix(remaining))
                buffer.removeFirst(remaining)
                chunkState = .payloadCRLF

            case .payloadCRLF:
                guard buffer.count >= 2 else {
                    return .needMoreData
                }
                let delimiter = buffer.prefix(2)
                guard delimiter == Self.crlf else {
                    throw OpenAIAPIError.invalidRequest("Missing CRLF after HTTP chunk payload")
                }
                buffer.removeFirst(2)
                chunkState = .sizeLine

            case .trailers:
                if buffer.starts(with: Self.crlf) {
                    buffer.removeFirst(2)
                    return .complete(
                        HTTP1Request(
                            method: parsedHead.method,
                            target: parsedHead.target,
                            path: parsedHead.path,
                            query: parsedHead.query,
                            version: parsedHead.version,
                            headers: parsedHead.headers,
                            body: decodedChunkedBody))
                }
                if let trailerEnd = buffer.range(of: Self.doubleCRLF) {
                    buffer.removeSubrange(buffer.startIndex..<trailerEnd.upperBound)
                    return .complete(
                        HTTP1Request(
                            method: parsedHead.method,
                            target: parsedHead.target,
                            path: parsedHead.path,
                            query: parsedHead.query,
                            version: parsedHead.version,
                            headers: parsedHead.headers,
                            body: decodedChunkedBody))
                }
                if buffer.count > maxHeaderBytes {
                    throw OpenAIAPIError.payloadTooLarge("Chunked trailers exceed header size cap")
                }
                return .needMoreData
            }
        }
    }
}

/// HTTP/1.1 + SSE response wire encoder.
public enum HTTP1ResponseEncoder {
    public static func reasonPhrase(for statusCode: Int) -> String {
        switch statusCode {
        case 200: return "OK"
        case 204: return "No Content"
        case 400: return "Bad Request"
        case 401: return "Unauthorized"
        case 404: return "Not Found"
        case 405: return "Method Not Allowed"
        case 413: return "Payload Too Large"
        case 429: return "Too Many Requests"
        case 500: return "Internal Server Error"
        case 503: return "Service Unavailable"
        default: return "Error"
        }
    }

    public static func corsHeaders(origin: String) -> [(String, String)] {
        [
            ("Access-Control-Allow-Origin", origin),
            ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
            ("Access-Control-Allow-Headers", "Authorization, Content-Type"),
            ("Access-Control-Max-Age", "86400"),
        ]
    }

    public static func jsonResponse(
        statusCode: Int,
        body: Data,
        corsOrigin: String,
        extraHeaders: [(String, String)] = []
    ) -> Data {
        var headerLines = [
            "HTTP/1.1 \(statusCode) \(reasonPhrase(for: statusCode))",
            "Content-Type: application/json; charset=utf-8",
            "Content-Length: \(body.count)",
            "Cache-Control: no-store",
            "Connection: close",
        ]
        for (name, value) in corsHeaders(origin: corsOrigin) {
            headerLines.append("\(name): \(value)")
        }
        for (name, value) in extraHeaders {
            headerLines.append("\(name): \(value)")
        }
        var data = Data((headerLines.joined(separator: "\r\n") + "\r\n\r\n").utf8)
        data.append(body)
        return data
    }

    public static func noContentResponse(corsOrigin: String) -> Data {
        var headerLines = [
            "HTTP/1.1 204 No Content",
            "Content-Length: 0",
            "Connection: close",
        ]
        for (name, value) in corsHeaders(origin: corsOrigin) {
            headerLines.append("\(name): \(value)")
        }
        return Data((headerLines.joined(separator: "\r\n") + "\r\n\r\n").utf8)
    }

    /// HTTP/1.1 chunked SSE response head.
    public static func sseResponseHead(corsOrigin: String) -> Data {
        var headerLines = [
            "HTTP/1.1 200 OK",
            "Content-Type: text/event-stream; charset=utf-8",
            "Cache-Control: no-cache, no-transform",
            "Transfer-Encoding: chunked",
            "Connection: close",
            "X-Accel-Buffering: no",
        ]
        for (name, value) in corsHeaders(origin: corsOrigin) {
            headerLines.append("\(name): \(value)")
        }
        return Data((headerLines.joined(separator: "\r\n") + "\r\n\r\n").utf8)
    }

    /// Encode one SSE `data: <payload>\n\n` event wrapped in an HTTP/1.1 chunk frame.
    public static func sseChunkedEvent(payload: Data) -> Data {
        var sse = Data("data: ".utf8)
        sse.append(payload)
        sse.append(Data("\n\n".utf8))
        return httpChunk(sse)
    }

    /// Encode the terminal `data: [DONE]\n\n` SSE event wrapped in an HTTP/1.1 chunk frame.
    public static func sseChunkedDone() -> Data {
        httpChunk(Data("data: [DONE]\n\n".utf8))
    }

    /// HTTP/1.1 zero-length terminating chunk (`0\r\n\r\n`).
    public static let chunkedTerminator = Data("0\r\n\r\n".utf8)

    public static func httpChunk(_ payload: Data) -> Data {
        guard !payload.isEmpty else { return Data() }
        let prefix = String(payload.count, radix: 16) + "\r\n"
        var frame = Data(prefix.utf8)
        frame.append(payload)
        frame.append(Data("\r\n".utf8))
        return frame
    }
}

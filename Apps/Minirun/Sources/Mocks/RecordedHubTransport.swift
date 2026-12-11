#if DEBUG
    import Foundation
    import MinirunKit

    /// Hugging Face's metadata answers, recorded once, served in place of the
    /// network: the model index, each listed repository's tree pages and its
    /// repository-info response.
    ///
    /// A Debug launch with `-MinirunRecordedHub <file>` is an ordinary launch
    /// (``MinirunInitialModel/live``) whose catalogue, Qwen4 binding and
    /// verification read these answers instead of the Hub. The tap-through UI
    /// test opens every Find Models row this way with no network. A Release
    /// binary does not contain this type and ignores the argument.
    ///
    /// The file is `{"responses": [{"url", "body", "next"?}]}`: `url` is the
    /// exact request, `body` the JSON the Hub answered (reduced to the fields
    /// the App reads), and `next` the `Link: rel="next"` target where the Hub
    /// paginated. A request the file does not hold is answered 404. A row
    /// may add `delay`, the seconds it waits before answering, so a review
    /// can hold a launch in the state where that answer has not arrived.
    struct RecordedHubTransport: HTTPTransport {
        static let launchArgument = "-MinirunRecordedHub"

        private let responses: [String: (body: Data, next: String?, delay: Double)]

        init(contentsOf file: URL) throws {
            let data = try Data(contentsOf: file)
            guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                let rows = root["responses"] as? [[String: Any]]
            else {
                throw CatalogError.malformedResponse("\(file.lastPathComponent) holds no responses")
            }
            var responses: [String: (body: Data, next: String?, delay: Double)] = [:]
            for row in rows {
                guard let url = row["url"] as? String, let body = row["body"] else {
                    throw CatalogError.malformedResponse(
                        "\(file.lastPathComponent) holds a response without a url or a body")
                }
                responses[url] = (
                    try JSONSerialization.data(withJSONObject: body, options: [.fragmentsAllowed]),
                    row["next"] as? String,
                    (row["delay"] as? NSNumber)?.doubleValue ?? 0
                )
            }
            self.responses = responses
        }

        /// The transport a launch's arguments ask for, or nil for the Hub. A
        /// file that cannot be read stops the launch rather than letting a
        /// test that asked for no network reach the Hub.
        static func fromLaunchArguments(_ arguments: [String]) -> RecordedHubTransport? {
            guard
                let path = MinirunLaunchArguments.value(for: launchArgument, in: arguments)
            else { return nil }
            do {
                return try RecordedHubTransport(contentsOf: URL(fileURLWithPath: path))
            } catch {
                preconditionFailure("\(launchArgument) \(path): \(error)")
            }
        }

        func data(for request: HTTPRequest) async throws -> HTTPResponse {
            guard let recorded = responses[request.url.absoluteString] else {
                return HTTPResponse(statusCode: 404, headers: [:], body: nil)
            }
            if recorded.delay > 0 { try await Task.sleep(for: .seconds(recorded.delay)) }
            var headers = ["content-type": "application/json"]
            if let next = recorded.next { headers["link"] = "<\(next)>; rel=\"next\"" }
            return HTTPResponse(statusCode: 200, headers: headers, body: recorded.body)
        }

        func download(_ request: HTTPRequest, into sink: HTTPDownloadSink) async throws
            -> HTTPResponse
        {
            throw HTTPTransportError.notHTTP(url: request.url.absoluteString)
        }
    }
#endif

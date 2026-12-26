import Foundation

/// Configuration for the native `Network.framework` OpenAI-compatible HTTP/1.1 server.
public struct LocalAPIServerConfiguration: Sendable, Equatable {
    /// Interface address to bind. Defaults to loopback (`127.0.0.1`).
    public var host: String
    /// TCP port to bind. `0` lets the kernel pick an ephemeral port (observable via `boundPort`).
    public var port: UInt16
    /// Optional Bearer token required on `/v1/*` routes. `nil` or empty disables auth.
    public var bearerToken: String?
    /// Maximum number of requests allowed to wait in the FIFO queue behind the single active run.
    public var maxQueuedRequests: Int
    /// Maximum request body size in bytes (`413` above this limit).
    public var maxRequestBodyBytes: Int
    /// Maximum HTTP request head size in bytes (`413` above this limit).
    public var maxHeaderBytes: Int
    /// Value emitted for `Access-Control-Allow-Origin`.
    public var corsAllowedOrigin: String

    public init(
        host: String = "127.0.0.1",
        port: UInt16 = 11435,
        bearerToken: String? = nil,
        maxQueuedRequests: Int = 8,
        maxRequestBodyBytes: Int = 8 * 1024 * 1024,
        maxHeaderBytes: Int = 64 * 1024,
        corsAllowedOrigin: String = "*"
    ) {
        self.host = host
        self.port = port
        self.bearerToken = bearerToken
        self.maxQueuedRequests = max(0, maxQueuedRequests)
        self.maxRequestBodyBytes = max(1, maxRequestBodyBytes)
        self.maxHeaderBytes = max(256, maxHeaderBytes)
        self.corsAllowedOrigin = corsAllowedOrigin
    }

    /// Non-empty Bearer token if authentication is enabled.
    public var effectiveBearerToken: String? {
        guard let token = bearerToken, !token.isEmpty else { return nil }
        return token
    }
}

/// Constant-time byte comparison to avoid timing side channels on Bearer tokens.
public enum ConstantTimeCompare {
    public static func equals(_ lhs: String, _ rhs: String) -> Bool {
        equals(Array(lhs.utf8), Array(rhs.utf8))
    }

    public static func equals(_ lhs: [UInt8], _ rhs: [UInt8]) -> Bool {
        let maxLen = max(lhs.count, rhs.count)
        var diff: UInt8 = lhs.count == rhs.count ? 0 : 1
        for i in 0..<maxLen {
            let a: UInt8 = i < lhs.count ? lhs[i] : 0
            let b: UInt8 = i < rhs.count ? rhs[i] : 0
            diff |= (a ^ b)
        }
        return diff == 0
    }
}

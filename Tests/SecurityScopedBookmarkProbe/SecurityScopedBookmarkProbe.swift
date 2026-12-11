import Foundation
import iOSBench

#if os(macOS)
    import SystemConfiguration
#endif

/// Whether this process can make and resolve the security-scoped bookmarks
/// that a few tests need, asked once per test process.
///
/// A process of a user with no login session cannot: on the M1 Max runner,
/// whose jobs run as a hidden user that never logs in, creating a
/// `.withSecurityScope` bookmark of a directory in its own temporary directory
/// throws `NSCocoaErrorDomain` 256, "Item URL disallowed by security policy",
/// while the same call works for a developer at the Mac. The tests that need a
/// real bookmark skip where this probe fails, and nowhere else;
/// `SecurityScopedBookmarkProbeTests` fails where the probe fails although this
/// process's user is the one logged in at the console, so a skip cannot hide a
/// regression on a developer's Mac.
///
/// The probe asks exactly what those tests do: ``SystemSecurityScopedURLCoding``
/// creates a bookmark of a directory it just made and resolves it. Only an
/// error thrown by either call counts as "cannot"; a bookmark that resolves to
/// the wrong item is a failure for the tests to report, not a reason to skip
/// them.
///
/// A target of its own, which only test targets depend on, so that
/// `iOSBenchTests` and `MinirunKitTests` share one probe without putting test
/// code in a shipping module. It does not link XCTest: each test target turns
/// ``skipReason(for:)`` into its own `XCTSkip`.
public enum SecurityScopedBookmarkProbe {
    /// The first words of every skip this probe causes.
    public static let skipPrefix =
        "this process cannot create security-scoped bookmarks (no login session)"

    /// The start of the line ``skipReason(for:)`` prints for each test it
    /// skips; the M1 Max workflow's summary names and counts the skipped tests
    /// by it.
    public static let skipMarker = "security-scoped bookmark skip: "

    /// What the probe found in this process.
    public struct Outcome: Sendable {
        /// The error that creating or resolving the security-scoped bookmark
        /// threw, or nil when both worked.
        public let scopedFailure: String?
        /// The same for a bookmark without a security scope, for the record:
        /// it tells a refused scope apart from bookmarks refused altogether.
        public let plainFailure: String?

        public var canBookmark: Bool { scopedFailure == nil }

        /// One line for the test log; the M1 Max workflow's summary prints it.
        public var summary: String {
            let scoped = scopedFailure.map { "fails: \($0)" } ?? "works"
            let plain = plainFailure.map { "fails: \($0)" } ?? "works"
            let console: String
            switch SecurityScopedBookmarkProbe.consoleUserIsThisProcess {
            case .some(true): console = "is logged in at the console"
            case .some(false): console = "is not logged in at the console"
            case .none: console = "has no console on this platform"
            }
            return "security-scoped bookmark probe: user \(getuid()) \(console); "
                + "security-scoped bookmark \(scoped); plain bookmark \(plain)"
        }
    }

    /// Asked once, the first time any test needs it, and printed then.
    public static let outcome: Outcome = {
        let outcome = run()
        print(outcome.summary)
        return outcome
    }()

    /// Why the test `name`, which needs a real security-scoped bookmark, is
    /// skipped here, or nil where it runs. A skip is also printed, one line
    /// per test, so the workflow's summary can name it.
    public static func skipReason(for name: String) -> String? {
        guard let failure = outcome.scopedFailure else { return nil }
        print(skipMarker + name)
        return "\(skipPrefix): \(failure)"
    }

    /// Whether the console's logged-in user is this process's user: true for
    /// a developer running tests at the Mac, false for the M1 Max runner's
    /// user, which never logs in. Asked of the console (loginwindow's record
    /// in the system configuration store) rather than of this process's
    /// security session, because the runner's processes are started through
    /// sudo and may inherit the session of the owner who started them. Nil on
    /// platforms without a console user (iOS).
    public static var consoleUserIsThisProcess: Bool? {
        #if os(macOS)
            var uid: uid_t = 0
            guard SCDynamicStoreCopyConsoleUser(nil, &uid, nil) != nil else { return false }
            return uid == getuid()
        #else
            return nil
        #endif
    }

    private static func run() -> Outcome {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("bookmark-probe-\(UUID().uuidString)", isDirectory: true)
        do {
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
        } catch {
            let reason = "could not make \(directory.path): \(error)"
            return Outcome(scopedFailure: reason, plainFailure: reason)
        }
        defer { try? FileManager.default.removeItem(at: directory) }

        var scopedFailure: String?
        do {
            let coding = SystemSecurityScopedURLCoding()
            _ = try coding.resolve(try coding.bookmarkData(for: directory))
        } catch {
            scopedFailure = String(describing: error)
        }

        var plainFailure: String?
        do {
            var isStale = false
            let data = try directory.bookmarkData(
                options: [], includingResourceValuesForKeys: nil, relativeTo: nil)
            _ = try URL(
                resolvingBookmarkData: data, options: [], relativeTo: nil,
                bookmarkDataIsStale: &isStale)
        } catch {
            plainFailure = String(describing: error)
        }
        return Outcome(scopedFailure: scopedFailure, plainFailure: plainFailure)
    }
}

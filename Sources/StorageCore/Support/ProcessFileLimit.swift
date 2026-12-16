import Darwin
import Foundation

/// Raises the process soft open-file descriptor limit (`RLIMIT_NOFILE`) at
/// startup so multi-layer model containers (60-93 layers) do not hit `EMFILE`
/// against Darwin's default soft limit of 256.
public enum ProcessFileLimit {
    /// Target soft `RLIMIT_NOFILE` limit for app launches and model runners:
    /// comfortably above 60-93 layer models while staying well inside Darwin's
    /// `OPEN_MAX` (10,240) ceiling.
    public static let defaultTarget: Int = 4096
    /// Darwin's `RLIM_INFINITY` (`((1 << 63) - 1)`); `rlim_max >= unlimited`
    /// indicates an unlimited hard ceiling.
    public static let unlimited: UInt64 = UInt64(Int64.max)

    /// Result of an attempted soft-limit raise.
    public struct Outcome: Equatable, Sendable {
        public let previousSoft: UInt64
        public let newSoft: UInt64
        public let hardLimit: UInt64
        public let raised: Bool
        public let errorCode: Int32?

        public init(
            previousSoft: UInt64,
            newSoft: UInt64,
            hardLimit: UInt64,
            raised: Bool,
            errorCode: Int32? = nil
        ) {
            self.previousSoft = previousSoft
            self.newSoft = newSoft
            self.hardLimit = hardLimit
            self.raised = raised
            self.errorCode = errorCode
        }
    }

    /// Injectable Darwin `getrlimit`/`setrlimit` seam for unit tests.
    public struct Calls: Sendable {
        public let getLimit: @Sendable () -> (soft: UInt64, hard: UInt64)?
        public let setLimit: @Sendable (_ soft: UInt64, _ hard: UInt64) -> Int32
        public let openMax: UInt64

        public init(
            getLimit: @escaping @Sendable () -> (soft: UInt64, hard: UInt64)?,
            setLimit: @escaping @Sendable (_ soft: UInt64, _ hard: UInt64) -> Int32,
            openMax: UInt64 = UInt64(OPEN_MAX)
        ) {
            self.getLimit = getLimit
            self.setLimit = setLimit
            self.openMax = openMax
        }

        public static let system = Calls(
            getLimit: {
                var lim = rlimit()
                guard getrlimit(RLIMIT_NOFILE, &lim) == 0 else {
                    return nil
                }
                return (soft: UInt64(lim.rlim_cur), hard: UInt64(lim.rlim_max))
            },
            setLimit: { soft, hard in
                var lim = rlimit(rlim_cur: rlim_t(soft), rlim_max: rlim_t(hard))
                return setrlimit(RLIMIT_NOFILE, &lim) == 0 ? 0 : errno
            },
            openMax: UInt64(OPEN_MAX)
        )
    }

    /// Raises the soft `RLIMIT_NOFILE` limit to at least `target`, clamped by
    /// `OPEN_MAX` and the process hard limit (`rlim_max`), without ever
    /// lowering an already-higher soft limit.
    ///
    /// On macOS and iOS, `rlim_max` may report `RLIM_INFINITY` while
    /// `setrlimit(RLIMIT_NOFILE, ...)` rejects values above `OPEN_MAX` with
    /// `EINVAL`; clamping to `OPEN_MAX` avoids that failure. If the platform
    /// enforces a tighter per-process cap, falls back to 2048 and 1024.
    @discardableResult
    public static func raiseIfNeeded(
        to target: Int = defaultTarget,
        calls: Calls = .system
    ) -> Outcome? {
        guard let current = calls.getLimit() else {
            return nil
        }
        let cappedTarget = Swift.min(UInt64(Swift.max(0, target)), calls.openMax)
        if current.soft >= cappedTarget {
            return Outcome(
                previousSoft: current.soft,
                newSoft: current.soft,
                hardLimit: current.hard,
                raised: false)
        }
        let ceiling =
            current.hard >= unlimited
            ? calls.openMax
            : Swift.min(current.hard, calls.openMax)
        let desired = Swift.min(ceiling, cappedTarget)
        if desired <= current.soft {
            return Outcome(
                previousSoft: current.soft,
                newSoft: current.soft,
                hardLimit: current.hard,
                raised: false)
        }

        var candidates: [UInt64] = [desired]
        for fallback: UInt64 in [2048, 1024] where fallback < desired && fallback > current.soft {
            candidates.append(fallback)
        }

        var lastError: Int32?
        for candidate in candidates {
            let status = calls.setLimit(candidate, current.hard)
            if status == 0 {
                return Outcome(
                    previousSoft: current.soft,
                    newSoft: candidate,
                    hardLimit: current.hard,
                    raised: true)
            }
            lastError = status
        }
        return Outcome(
            previousSoft: current.soft,
            newSoft: current.soft,
            hardLimit: current.hard,
            raised: false,
            errorCode: lastError)
    }
}

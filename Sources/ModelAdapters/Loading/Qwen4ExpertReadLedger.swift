import Foundation
import StorageCore

/// The routed-expert reads a Qwen4 pool did since a window was last taken:
/// what a pass line says about how its experts were read.
public struct Qwen4ExpertReadWindow: Sendable, Equatable {
    /// v1 reads, one projection of one expert each.
    public var tileReads = 0
    /// v2 (`EXPB`) reads, one expert's three projections each.
    public var bundleReads = 0
    /// Experts whose every projection landed.
    public var missedExperts = 0
    public var bytes: UInt64 = 0
    /// Summed over reads, from a reader starting a read to its bytes landing.
    public var readNanoseconds: UInt64 = 0
    /// Summed over reads, from queueing a read to a reader starting it.
    public var queueNanoseconds: UInt64 = 0
    /// The most of the window's reads in flight at one moment; nil when the
    /// window had more reads than the ledger keeps intervals for.
    public var maxInFlight: Int?

    public init() {}

    public var reads: Int { tileReads + bundleReads }
    public var readSeconds: Double { Double(readNanoseconds) / 1e9 }
    public var queueSeconds: Double { Double(queueNanoseconds) / 1e9 }
}

/// A pool's count of its expert reads, kept under the lock the pool already
/// takes when a read lands, so counting adds no lock.
///
/// Why not ``DeepSeekV41ExpertReadTimings``: it is the timed profile's
/// counter, takes its own lock three to four times a read, and keeps the
/// most reads in flight over the whole run, where a pass line needs it for
/// the pass. This keeps one interval a read in buffers reserved once, so a
/// read allocates nothing; the most in flight is worked out from the
/// intervals when a window is taken, on the thread that takes it.
struct Qwen4ExpertReadLedger {
    /// Intervals a window keeps: a decode pass of the 35B reads a few hundred
    /// at most; a window with more reports no most-in-flight figure.
    static let intervalCapacity = 8_192

    private var window = Qwen4ExpertReadWindow()
    private var starts: [UInt64] = []
    private var ends: [UInt64] = []
    private var overflowed = false

    init() {
        starts.reserveCapacity(Self.intervalCapacity)
        ends.reserveCapacity(Self.intervalCapacity)
    }

    /// One read landed. `queued` is when it was queued (equal to `started`
    /// for a read done on the caller's thread), `started` when a reader began
    /// it, `ended` when its bytes were in place. Called with the owner's lock
    /// held.
    @inline(__always)
    mutating func recordRead(
        bundle: Bool, bytes: Int, queued: UInt64, started: UInt64, ended: UInt64
    ) {
        if bundle { window.bundleReads += 1 } else { window.tileReads += 1 }
        window.bytes &+= UInt64(bytes)
        window.readNanoseconds &+= ended &- started
        window.queueNanoseconds &+= started &- queued
        if starts.count < Self.intervalCapacity {
            starts.append(started)
            ends.append(ended)
        } else {
            overflowed = true
        }
    }

    /// An expert's last projection landed. Called with the owner's lock held.
    @inline(__always)
    mutating func recordMissedExpert() {
        window.missedExperts += 1
    }

    /// What a window holds when it is taken, before its most-in-flight figure
    /// is worked out (outside the owner's lock).
    struct Taken {
        var window: Qwen4ExpertReadWindow
        var starts: [UInt64]
        var ends: [UInt64]
        var overflowed: Bool

        func resolved() -> Qwen4ExpertReadWindow {
            var result = window
            result.maxInFlight =
                overflowed ? nil : Qwen4ExpertReadLedger.mostInFlight(starts: starts, ends: ends)
            return result
        }
    }

    /// The window so far, and a new one begun. Called with the owner's lock
    /// held; the copies it hands out are the only allocation, once a window.
    mutating func take() -> Taken {
        let taken = Taken(window: window, starts: starts, ends: ends, overflowed: overflowed)
        window = Qwen4ExpertReadWindow()
        overflowed = false
        starts.removeAll(keepingCapacity: true)
        ends.removeAll(keepingCapacity: true)
        starts.reserveCapacity(Self.intervalCapacity)
        ends.reserveCapacity(Self.intervalCapacity)
        return taken
    }

    /// The most intervals `[start, end)` that overlap at one moment. A read
    /// that ends at the instant another starts is not counted with it.
    static func mostInFlight(starts: [UInt64], ends: [UInt64]) -> Int {
        let starts = starts.sorted()
        let ends = ends.sorted()
        var ended = 0
        var most = 0
        for (index, start) in starts.enumerated() {
            while ended < ends.count, ends[ended] <= start { ended += 1 }
            most = Swift.max(most, index + 1 - ended)
        }
        return most
    }
}

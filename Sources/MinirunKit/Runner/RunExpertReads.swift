import Foundation

/// How one pass's routed experts came from storage, as the pool that read
/// them counted it.
///
/// The pass line's ``RunPhaseTermName/expertIOWait`` says how long the pass
/// waited for experts; this says what that wait was made of: how many reads,
/// of which kind, how many bytes, how long the reads themselves took, how long
/// they sat in the readers' queue first, and how many ran at once. Without it
/// a slower wait for the same bytes cannot be told apart as more reads,
/// slower reads, queueing or less concurrency.
///
/// Counted where a read lands, so a pass's figures are the reads that
/// finished between the previous pass's line and this one's. The seconds are
/// summed over reads that overlap each other and the pass, so they can exceed
/// the pass's own seconds; they describe the readers, not the pass's wait.
public struct RunExpertReads: Sendable, Codable, Equatable {

    /// Container v1 reads: one projection (gate, up or down) of one expert a
    /// read, three files a layer.
    public let tileReads: Int
    /// Container v2 (`EXPB`) reads: one expert's three projections a read,
    /// with one `preadv`.
    public let bundleReads: Int
    /// Experts read because the pool did not hold them.
    public let missedExperts: Int
    public let bytes: UInt64
    /// Summed over reads: from a reader starting the read to its bytes being
    /// in place.
    public let readSeconds: Double
    /// Summed over reads: from the read being queued to a reader starting it.
    /// A read the pass's own thread does when no reader had it waits for no
    /// queue and adds nothing.
    public let queueSeconds: Double
    /// The most of these reads in flight at the same moment. Nil when the
    /// pool could not keep every read's interval (more reads than it keeps
    /// room for, as in a long prefill), never a guess.
    public let maxInFlight: Int?

    public init(
        tileReads: Int, bundleReads: Int, missedExperts: Int, bytes: UInt64,
        readSeconds: Double, queueSeconds: Double, maxInFlight: Int?
    ) {
        self.tileReads = tileReads
        self.bundleReads = bundleReads
        self.missedExperts = missedExperts
        self.bytes = bytes
        self.readSeconds = readSeconds
        self.queueSeconds = queueSeconds
        self.maxInFlight = maxInFlight
    }

    /// Reads issued, of either kind.
    public var reads: Int { tileReads + bundleReads }

    /// Both passes' reads: counts and seconds summed, the larger of the two
    /// most-in-flight figures, nil when either was not measured.
    public func adding(_ other: RunExpertReads) -> RunExpertReads {
        let most: Int? =
            if let a = maxInFlight, let b = other.maxInFlight { Swift.max(a, b) } else { nil }
        return RunExpertReads(
            tileReads: tileReads + other.tileReads, bundleReads: bundleReads + other.bundleReads,
            missedExperts: missedExperts + other.missedExperts, bytes: bytes &+ other.bytes,
            readSeconds: readSeconds + other.readSeconds,
            queueSeconds: queueSeconds + other.queueSeconds, maxInFlight: most)
    }
}

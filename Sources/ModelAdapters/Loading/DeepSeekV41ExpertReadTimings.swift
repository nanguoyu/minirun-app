import Foundation
import StorageCore

/// What an expert pool's reads cost, measured on the threads that do them
/// (profiling only; a pool without one takes no timestamps).
///
/// The reads run on the pool's workers beside the pass, so their seconds
/// overlap the pass and each other: they say how busy the readers were, not
/// how long the pass waited, which the pass measures on its own thread.
public final class DeepSeekV41ExpertReadTimings: @unchecked Sendable {
    private let lock = NSLock()
    private var reads = 0
    private var bytes: UInt64 = 0
    private var demandReads = 0
    private var headerNanoseconds: UInt64 = 0
    private var preadNanoseconds: UInt64 = 0
    private var digestNanoseconds: UInt64 = 0
    private var queueNanoseconds: UInt64 = 0
    private var inFlight = 0
    private var maxInFlight = 0
    private var batches = 0
    private var batchRequests = 0
    private var adjacentInBatch = 0

    public init() {}

    func recordBatch(requests: Int, adjacent: Int) {
        lock.lock()
        batches += 1
        batchRequests += requests
        adjacentInBatch += adjacent
        lock.unlock()
    }

    func recordQueueWait(nanoseconds: UInt64) {
        lock.lock()
        queueNanoseconds &+= nanoseconds
        lock.unlock()
    }

    func beginRead() {
        lock.lock()
        inFlight += 1
        maxInFlight = Swift.max(maxInFlight, inFlight)
        lock.unlock()
    }

    func endRead(bytes count: Int, demand: Bool) {
        lock.lock()
        inFlight -= 1
        reads += 1
        bytes &+= UInt64(count)
        if demand { demandReads += 1 }
        lock.unlock()
    }

    func recordPhases(header: UInt64, pread: UInt64, digest: UInt64) {
        lock.lock()
        headerNanoseconds &+= header
        preadNanoseconds &+= pread
        digestNanoseconds &+= digest
        lock.unlock()
    }

    /// The counts and seconds since `earlier`, divided by `tokens`.
    public struct Summary: Codable, Sendable, Equatable {
        public var reads: Double
        public var bytes: Double
        /// Reads a caller did on its own thread because no worker had it.
        public var demandReads: Double
        /// Opening the tile file's header on every read.
        public var headerSeconds: Double
        public var preadSeconds: Double
        public var digestSeconds: Double
        /// From queueing a read to a worker starting it.
        public var queueSeconds: Double
        /// The most reads in flight at once over the run.
        public var maxInFlight: Int
        /// Prefetch batches, the requests they named, and requests whose
        /// tile is next to another request's tile of the same file in the
        /// same batch (reads that could be merged).
        public var batches: Double
        public var batchRequests: Double
        public var adjacentInBatch: Double
    }

    public struct Snapshot: Sendable {
        let values: [Double]
        let maxInFlight: Int
    }

    public var snapshot: Snapshot {
        lock.lock()
        defer { lock.unlock() }
        return Snapshot(
            values: [
                Double(reads), Double(bytes), Double(demandReads), Double(headerNanoseconds) / 1e9,
                Double(preadNanoseconds) / 1e9, Double(digestNanoseconds) / 1e9,
                Double(queueNanoseconds) / 1e9, Double(batches), Double(batchRequests),
                Double(adjacentInBatch),
            ], maxInFlight: maxInFlight)
    }

    public func summary(since earlier: Snapshot, tokens: Int) -> Summary {
        let now = snapshot
        let n = Double(Swift.max(1, tokens))
        let d = zip(now.values, earlier.values).map { ($0 - $1) / n }
        return Summary(
            reads: d[0], bytes: d[1], demandReads: d[2], headerSeconds: d[3], preadSeconds: d[4],
            digestSeconds: d[5], queueSeconds: d[6], maxInFlight: now.maxInFlight, batches: d[7],
            batchRequests: d[8], adjacentInBatch: d[9])
    }
}

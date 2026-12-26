import Foundation
import StorageCore

/// How a ``Qwen4Model`` reads the weights a pass streams: the dense weights
/// of every layer and the final mixer when they are not pinned, and the
/// output head when it is not.
///
/// Every pass reads the same items in the same order (each layer's dense
/// weights, the final mixer, the head's windows), whatever its tokens, so a
/// reader thread can read them before the pass needs them: the next layer's
/// while this one computes, the head's first window while the last layers
/// compute, the next pass's first layer while the head computes. What it may
/// hold read and not yet taken is a byte bound the memory plan prices
/// (`Qwen4MemoryPlan.readAheadBytes`); zero reads each item on the pass's own
/// thread when the pass needs it, as the model always did. Neither changes a
/// value: the same bytes reach the same operators.
public struct Qwen4StreamSchedule: Sendable, Equatable, Codable {
    /// Bytes a reader thread may hold read ahead of the pass, beyond the item
    /// the pass is using; 0 is no reader thread.
    public var readAheadBytes: UInt64
    /// Head tiles read in one `pread` and evaluated together, at least 1. The
    /// running arg max and the record's top two are taken over the whole
    /// vocabulary after the last window, as with one tile a window.
    public var headWindowTiles: Int
    /// Items the reader reads at once, each on its own thread, at least 1.
    /// An item being read holds its bytes inside ``readAheadBytes`` as one
    /// read and not yet taken does, so more reads in flight never hold more;
    /// the pass takes the items in the cycle's order whatever order they
    /// finish in.
    public var readsInFlight: Int
    /// Read the streamed items with the page cache off for their descriptors
    /// (`F_NOCACHE`): the bytes go from storage to the item's allocation
    /// without staying in the file cache. Changes no byte.
    public var bypassesFileCache: Bool

    public init(
        readAheadBytes: UInt64 = 0, headWindowTiles: Int = 1, readsInFlight: Int = 1,
        bypassesFileCache: Bool = false
    ) {
        self.readAheadBytes = readAheadBytes
        self.headWindowTiles = headWindowTiles
        self.readsInFlight = readsInFlight
        self.bypassesFileCache = bypassesFileCache
    }

    /// Each item read on the pass's thread when needed, one head tile at a
    /// time: the model before read-ahead.
    public static let serial = Qwen4StreamSchedule()
}

/// What a model's read-ahead threads did: the bound they were held to and
/// the most they held, and where their time went.
public struct Qwen4StreamReadAhead: Sendable, Equatable, Codable {
    /// ``Qwen4StreamSchedule/readAheadBytes``.
    public var boundBytes: UInt64
    /// The most they held read, or being read, and not yet taken by the pass.
    public var peakAheadBytes: UInt64
    /// Items a pass streams, and their bytes.
    public var cycleItems: Int
    public var cycleBytes: UInt64
    public var itemsRead: Int
    /// The threads' seconds reading, summed, and the pass's seconds waiting
    /// for them.
    public var readSeconds: Double
    public var waitSeconds: Double
    /// ``Qwen4StreamSchedule/readsInFlight``, and the most that were.
    public var readsInFlight: Int = 1
    public var peakReadsInFlight: Int = 0
    /// Wall seconds with at least one read in flight, and the bytes read.
    public var busySeconds: Double = 0
    public var bytesRead: UInt64 = 0
}

/// What the reader did between two of its counters (one pass's share).
public struct Qwen4StreamReaderPass: Sendable, Equatable, Codable {
    /// Wall seconds with at least one read in flight.
    public var busySeconds: Double
    /// Bytes its reads finished with.
    public var bytes: UInt64
    /// Seconds the pass waited for an item.
    public var waitSeconds: Double
    /// Reads finished.
    public var reads: Int

    public init(busySeconds: Double, bytes: UInt64, waitSeconds: Double, reads: Int) {
        self.busySeconds = busySeconds
        self.bytes = bytes
        self.waitSeconds = waitSeconds
        self.reads = reads
    }

    /// Bytes a second while busy; nil when it was never busy.
    public var bytesPerBusySecond: Double? {
        busySeconds > 0 ? Double(bytes) / busySeconds : nil
    }
}

/// One item of the cycle a pass streams.
enum Qwen4StreamItem: Equatable, Sendable {
    case layer(Int)
    case finalMixer
    case headWindow(first: Int, count: Int)
}

/// Threads that read a fixed cycle of items ahead of a consumer that takes
/// them in the cycle's order, holding at most a stated number of bytes read,
/// or being read, and not yet taken.
///
/// The bound: a thread starts reading the next item only when fewer than
/// ``readsInFlight`` reads are in flight, the bytes held (items being read
/// and items read, not yet taken) plus that item's are at most
/// ``aheadBytes``, and the item is less than one cycle ahead of the one the
/// consumer takes next. One exception keeps it moving whatever the bound: an
/// item the consumer is already waiting for, when nothing is held, is the
/// item the consumer would read itself, which the plan prices as the item in
/// use. Items may finish in any order; the consumer takes them in the
/// cycle's, so it sees exactly what one thread would have given it. A
/// consumer that asks for an item other than the next one (a pass that threw
/// part way) drops what is held and the cycle starts again there.
final class Qwen4StreamReader: @unchecked Sendable {
    typealias Read = @Sendable (Qwen4StreamItem) throws -> Qwen4ReadBytes

    let items: [Qwen4StreamItem]
    let itemBytes: [Int]
    let aheadBytes: UInt64
    let readsInFlight: Int
    private let read: Read

    private let condition = NSCondition()
    /// Reads finished and not yet taken, by sequence number: item
    /// `sequence % items.count` of the cycle numbered from the reader's start.
    private var finished: [Int: Result<Qwen4ReadBytes, Error>] = [:]
    private var heldBytes: UInt64 = 0
    /// The sequence a thread reads next, and the one the consumer takes next.
    private var nextToStart = 0
    private var nextToTake = 0
    private var inFlight = 0
    private var waiting = false
    private var generation = 0
    private var started = false
    private var stopped = false
    private var peakAhead: UInt64 = 0
    private var peakInFlight = 0
    private var readNanoseconds: UInt64 = 0
    private var busyNanoseconds: UInt64 = 0
    private var busySince: UInt64 = 0
    private var bytesRead: UInt64 = 0
    private var itemsRead = 0
    private var waitNanoseconds: UInt64 = 0

    init(
        items: [Qwen4StreamItem], itemBytes: [Int], aheadBytes: UInt64, readsInFlight: Int = 1,
        read: @escaping Read
    ) {
        precondition(!items.isEmpty && items.count == itemBytes.count && readsInFlight >= 1)
        self.items = items
        self.itemBytes = itemBytes
        self.aheadBytes = aheadBytes
        self.readsInFlight = readsInFlight
        self.read = read
    }

    private func bytes(_ sequence: Int) -> UInt64 { UInt64(itemBytes[sequence % items.count]) }

    /// The bytes of item `index` of the cycle, read by a thread, waiting for
    /// them if they are not read yet. Rethrows the read's error.
    func take(_ index: Int) throws -> Qwen4ReadBytes {
        precondition(items.indices.contains(index))
        condition.lock()
        if !started {
            started = true
            for worker in 0..<readsInFlight {
                let thread = Thread { [self] in run() }
                thread.name = "Qwen4 stream reader \(worker)"
                thread.qualityOfService = .userInteractive
                thread.start()
            }
        }
        if nextToTake % items.count != index {
            // Out of order: drop finished items; reads still in flight stay in
            // heldBytes until their workers return.
            generation += 1
            for sequence in finished.keys { heldBytes -= bytes(sequence) }
            finished.removeAll()
            let base = (nextToStart / items.count + 1) * items.count + index
            nextToStart = base
            nextToTake = base
        }
        let sequence = nextToTake
        waiting = true
        condition.broadcast()
        let waitStarted = MonotonicClock.now()
        while finished[sequence] == nil { condition.wait() }
        waitNanoseconds &+= MonotonicClock.now() &- waitStarted
        waiting = false
        let result = finished.removeValue(forKey: sequence)!
        heldBytes -= bytes(sequence)
        nextToTake = sequence + 1
        condition.broadcast()
        condition.unlock()
        return try result.get()
    }

    private func mayStart() -> Bool {
        guard inFlight < readsInFlight, nextToStart - nextToTake < items.count else { return false }
        if heldBytes + bytes(nextToStart) <= aheadBytes { return true }
        return heldBytes == 0 && waiting && nextToStart == nextToTake
    }

    private func run() {
        condition.lock()
        while true {
            while !stopped && !mayStart() { condition.wait() }
            if stopped { break }
            let sequence = nextToStart
            nextToStart += 1
            let reading = generation
            let size = bytes(sequence)
            // Held ahead: what is held and this item, unless the consumer is
            // waiting for it with nothing held, when it is the item in use.
            let inUse = heldBytes == 0 && waiting && sequence == nextToTake
            heldBytes += size
            if !inUse { peakAhead = Swift.max(peakAhead, heldBytes) }
            let now = MonotonicClock.now()
            if inFlight == 0 { busySince = now }
            inFlight += 1
            peakInFlight = Swift.max(peakInFlight, inFlight)
            condition.unlock()
            let result = Result { try read(items[sequence % items.count]) }
            let done = MonotonicClock.now()
            condition.lock()
            readNanoseconds &+= done &- now
            inFlight -= 1
            if inFlight == 0 { busyNanoseconds &+= done &- busySince }
            itemsRead += 1
            if case .success = result { bytesRead &+= size }
            guard reading == generation, !stopped else {
                heldBytes -= size
                condition.broadcast()
                continue
            }
            finished[sequence] = result
            condition.broadcast()
        }
        condition.broadcast()
        condition.unlock()
    }

    /// Ends the threads; what they hold is freed.
    func stop() {
        condition.lock()
        stopped = true
        for sequence in finished.keys { heldBytes -= bytes(sequence) }
        finished.removeAll()
        condition.broadcast()
        condition.unlock()
    }

    /// What the reader did so far.
    struct Statistics: Sendable, Equatable {
        /// The most bytes it held read, or being read, and not yet taken,
        /// leaving out an item read while the consumer waited for it with
        /// nothing held (the item in use).
        var peakAheadBytes: UInt64
        var itemsRead: Int
        /// Thread seconds spent reading, summed over the threads, and the
        /// consumer's seconds waiting.
        var readSeconds: Double
        var waitSeconds: Double
        /// Wall seconds with a read in flight, bytes read, the most reads in
        /// flight at once.
        var busySeconds: Double
        var bytesRead: UInt64
        var peakInFlight: Int
    }

    var statistics: Statistics {
        condition.lock()
        defer { condition.unlock() }
        var busy = busyNanoseconds
        if inFlight > 0 { busy &+= MonotonicClock.now() &- busySince }
        return Statistics(
            peakAheadBytes: peakAhead, itemsRead: itemsRead,
            readSeconds: Double(readNanoseconds) / 1e9, waitSeconds: Double(waitNanoseconds) / 1e9,
            busySeconds: Double(busy) / 1e9, bytesRead: bytesRead, peakInFlight: peakInFlight)
    }
}

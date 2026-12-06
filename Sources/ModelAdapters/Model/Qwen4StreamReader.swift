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

    public init(readAheadBytes: UInt64 = 0, headWindowTiles: Int = 1) {
        self.readAheadBytes = readAheadBytes
        self.headWindowTiles = headWindowTiles
    }

    /// Each item read on the pass's thread when needed, one head tile at a
    /// time: the model before read-ahead.
    public static let serial = Qwen4StreamSchedule()
}

/// What a model's read-ahead thread did: the bound it was held to and the
/// most it held, and where its time went.
public struct Qwen4StreamReadAhead: Sendable, Equatable, Codable {
    /// ``Qwen4StreamSchedule/readAheadBytes``.
    public var boundBytes: UInt64
    /// The most it held read, or being read, and not yet taken by the pass.
    public var peakAheadBytes: UInt64
    /// Items a pass streams, and their bytes.
    public var cycleItems: Int
    public var cycleBytes: UInt64
    public var itemsRead: Int
    /// The thread's seconds reading, and the pass's seconds waiting for it.
    public var readSeconds: Double
    public var waitSeconds: Double
}

/// One item of the cycle a pass streams.
enum Qwen4StreamItem: Equatable, Sendable {
    case layer(Int)
    case finalMixer
    case headWindow(first: Int, count: Int)
}

/// A thread that reads a fixed cycle of items in order, ahead of a consumer
/// that takes them in the same order, holding at most a stated number of
/// bytes read and not yet taken.
///
/// The bound: the thread starts reading the next item only when the bytes
/// queued, plus that item's, are at most ``aheadBytes``, and never queues
/// more than one cycle. One exception keeps it moving whatever the bound: an
/// item the consumer is already waiting for, when nothing is queued, is the
/// item the consumer would read itself, which the plan prices as the item in
/// use. A consumer that asks for an item other than the next one (a pass that
/// threw part way) drops what is queued and starts the cycle again there.
final class Qwen4StreamReader: @unchecked Sendable {
    typealias Read = @Sendable (Qwen4StreamItem) throws -> Qwen4ReadBytes

    let items: [Qwen4StreamItem]
    let itemBytes: [Int]
    let aheadBytes: UInt64
    private let read: Read

    private let condition = NSCondition()
    private var queue: [(index: Int, result: Result<Qwen4ReadBytes, Error>)] = []
    private var queuedBytes: UInt64 = 0
    /// The index the thread reads next, and the one the consumer takes next.
    private var next = 0
    private var expected = 0
    private var waiting = false
    private var generation = 0
    private var started = false
    private var stopped = false
    /// What the thread has held ahead at most, and its reads.
    private var peakAhead: UInt64 = 0
    private var readNanoseconds: UInt64 = 0
    private var itemsRead = 0
    private var waitNanoseconds: UInt64 = 0

    init(items: [Qwen4StreamItem], itemBytes: [Int], aheadBytes: UInt64, read: @escaping Read) {
        precondition(!items.isEmpty && items.count == itemBytes.count)
        self.items = items
        self.itemBytes = itemBytes
        self.aheadBytes = aheadBytes
        self.read = read
    }

    /// The bytes of item `index` of the cycle, read by the thread, waiting
    /// for them if they are not read yet. Rethrows the read's error.
    func take(_ index: Int) throws -> Qwen4ReadBytes {
        precondition(items.indices.contains(index))
        condition.lock()
        if !started {
            started = true
            let thread = Thread { [self] in run() }
            thread.name = "Qwen4 stream reader"
            thread.qualityOfService = .userInitiated
            thread.start()
        }
        if index != expected {
            // Out of order: what is queued is not what the pass will take.
            generation += 1
            queue.removeAll()
            queuedBytes = 0
            next = index
            expected = index
        }
        waiting = true
        condition.broadcast()
        let waitStarted = MonotonicClock.now()
        while queue.first?.index != index { condition.wait() }
        waitNanoseconds &+= MonotonicClock.now() &- waitStarted
        waiting = false
        let entry = queue.removeFirst()
        queuedBytes -= UInt64(itemBytes[index])
        expected = (index + 1) % items.count
        condition.broadcast()
        condition.unlock()
        return try entry.result.get()
    }

    private func mayRead() -> Bool {
        guard queue.count < items.count else { return false }
        if queuedBytes + UInt64(itemBytes[next]) <= aheadBytes { return true }
        return queue.isEmpty && waiting && next == expected
    }

    private func run() {
        condition.lock()
        while true {
            while !stopped && !mayRead() { condition.wait() }
            if stopped { break }
            let index = next
            let reading = generation
            // Held ahead while it reads: what is queued and this item, unless
            // the consumer is waiting for it with nothing queued, when it is
            // the item in use.
            let ahead = queuedBytes + UInt64(itemBytes[index])
            if !(queue.isEmpty && waiting && index == expected) {
                peakAhead = Swift.max(peakAhead, ahead)
            }
            condition.unlock()
            let began = MonotonicClock.now()
            let result = Result { try read(items[index]) }
            let spent = MonotonicClock.now() &- began
            condition.lock()
            readNanoseconds &+= spent
            itemsRead += 1
            guard reading == generation, !stopped else { continue }
            queue.append((index, result))
            queuedBytes += UInt64(itemBytes[index])
            next = (index + 1) % items.count
            condition.broadcast()
        }
        queue.removeAll()
        queuedBytes = 0
        condition.unlock()
    }

    /// Ends the thread; what it holds is freed.
    func stop() {
        condition.lock()
        stopped = true
        queue.removeAll()
        queuedBytes = 0
        condition.broadcast()
        condition.unlock()
    }

    /// What the reader did so far.
    struct Statistics: Sendable, Equatable {
        /// The most bytes it held read, or being read, and not yet taken,
        /// leaving out an item read while the consumer waited for it with
        /// nothing queued (the item in use).
        var peakAheadBytes: UInt64
        var itemsRead: Int
        /// Thread seconds spent reading, and the consumer's seconds waiting.
        var readSeconds: Double
        var waitSeconds: Double
    }

    var statistics: Statistics {
        condition.lock()
        defer { condition.unlock() }
        return Statistics(
            peakAheadBytes: peakAhead, itemsRead: itemsRead,
            readSeconds: Double(readNanoseconds) / 1e9, waitSeconds: Double(waitNanoseconds) / 1e9)
    }
}

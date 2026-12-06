import Darwin
import Foundation

/// Design section 11, measurement 1: what a paged decode token's reads cost on
/// a device's own storage. Each round times 512 reads of 8 KiB at scattered
/// offsets against one read of 4 MiB, the same bytes as one contiguous run.
///
/// Every read lands in a region of the file no earlier read of the run
/// touched, through an `F_NOCACHE` descriptor, in a file the generator wrote
/// around the page cache. The order alternates by round (small reads first in
/// even rounds, the large read first in odd ones). Small reads are spread over
/// `queueDepth` threads, each issuing its share serially.
///
/// Off by default: `SequenceStateReadBenchmarkTests` runs it only when
/// `MINIRUN_SEQSTATE_READ_DIR` names a directory.
public enum SequenceStateReadBenchmark {
    public struct Configuration: Codable, Equatable, Sendable {
        /// Where the file is written (and reused on later runs).
        public var directory: String
        public var fileBytes: UInt64
        public var smallReadBytes: Int
        public var smallReads: Int
        public var largeReadBytes: Int
        public var rounds: Int
        public var queueDepth: Int
        public var seed: UInt64

        public init(
            directory: String, fileBytes: UInt64 = 4 << 30, smallReadBytes: Int = 8_192,
            smallReads: Int = 512, largeReadBytes: Int = 4 << 20, rounds: Int = 8,
            queueDepth: Int = 1, seed: UInt64 = 0x5EC5_7A7E_0027
        ) {
            self.directory = directory
            self.fileBytes = fileBytes
            self.smallReadBytes = smallReadBytes
            self.smallReads = smallReads
            self.largeReadBytes = largeReadBytes
            self.rounds = rounds
            self.queueDepth = queueDepth
            self.seed = seed
        }

        /// Small reads are placed at most one per slot of this size, so no two
        /// share a drive-side read-ahead window.
        public static let slotBytes = 64 << 10

        public var path: String {
            (directory as NSString).appendingPathComponent("minirun-sequence-state-read.bin")
        }

        public func validate() throws {
            let slot = Self.slotBytes
            guard smallReadBytes > 0, smallReadBytes <= slot, slot % smallReadBytes == 0,
                largeReadBytes >= slot, largeReadBytes % slot == 0, smallReads > 0, rounds > 0,
                (1...64).contains(queueDepth), fileBytes % UInt64(largeReadBytes) == 0
            else {
                throw StorageCoreError.invalidArgument(
                    "read benchmark: small reads must divide a 64 KiB slot, the large read must "
                        + "be whole slots, the file whole large reads, queue depth 1 to 64")
            }
            let regions = fileBytes / UInt64(largeReadBytes)
            let slotsPerRegion = UInt64(largeReadBytes / slot)
            let needSlots = UInt64(rounds) * UInt64(smallReads)
            guard regions > UInt64(rounds),
                (regions - UInt64(rounds)) * slotsPerRegion >= needSlots
            else {
                throw StorageCoreError.invalidArgument(
                    "read benchmark: a \(fileBytes)-byte file has too few untouched regions for "
                        + "\(rounds) rounds of \(smallReads) small reads and one large read")
            }
        }
    }

    /// The offsets one round reads.
    public struct RoundPlan: Codable, Equatable, Sendable {
        public let smallOffsets: [UInt64]
        public let largeOffset: UInt64
        public let smallFirst: Bool
    }

    public struct Round: Codable, Equatable, Sendable {
        public let index: Int
        public let smallFirst: Bool
        public let smallSeconds: Double
        public let largeSeconds: Double
        public let smallBytesRead: UInt64
        public let largeBytesRead: UInt64
    }

    public struct Result: Codable, Equatable {
        public let configuration: Configuration
        public let gitRevision: String
        public let fileGenerated: Bool
        public let generationSeconds: Double?
        /// The file is smaller than twice physical memory (``CacheConfounding``).
        public let cacheAtRisk: Bool
        public let rounds: [Round]
        public let smallMedianSeconds: Double
        public let largeMedianSeconds: Double
        /// Median small-read time over median large-read time.
        public let smallOverLarge: Double
        public let environment: EnvironmentReport
    }

    /// Distinct, untouched offsets for every round, from the seed alone.
    public static func plan(_ configuration: Configuration) throws -> [RoundPlan] {
        try configuration.validate()
        let regions = Int(configuration.fileBytes / UInt64(configuration.largeReadBytes))
        var generator = SplitMix64(seed: configuration.seed)
        var order = Array(0..<regions)
        order.shuffle(using: &generator)
        let largeRegions = Array(order[0..<configuration.rounds])
        let slotsPerRegion = configuration.largeReadBytes / Configuration.slotBytes
        var slots = order[configuration.rounds...].flatMap { region in
            (0..<slotsPerRegion).map { region * slotsPerRegion + $0 }
        }
        slots.shuffle(using: &generator)
        let perSlot = Configuration.slotBytes / configuration.smallReadBytes
        return (0..<configuration.rounds).map { round in
            let chosen = slots[(round * configuration.smallReads)..<((round + 1)
                * configuration.smallReads)]
            let offsets = chosen.map { slot -> UInt64 in
                let within = Int(generator.next() % UInt64(perSlot))
                return UInt64(slot) * UInt64(Configuration.slotBytes)
                    + UInt64(within * configuration.smallReadBytes)
            }
            return RoundPlan(
                smallOffsets: offsets,
                largeOffset: UInt64(largeRegions[round]) * UInt64(configuration.largeReadBytes),
                smallFirst: round % 2 == 0)
        }
    }

    public static func run(_ configuration: Configuration) throws -> Result {
        let plans = try plan(configuration)
        let path = configuration.path
        var generated = false
        var generationSeconds: Double?
        var status = stat()
        if stat(path, &status) != 0 || UInt64(max(status.st_size, 0)) != configuration.fileBytes {
            let result = try FileGenerator.generate(
                FileGenerationRequest(
                    path: path, sizeBytes: configuration.fileBytes, seed: configuration.seed))
            generated = true
            generationSeconds = result.elapsedSeconds
        }
        let fd = Darwin.open(path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else {
            throw StorageCoreError.posix(operation: "open", path: path, code: errno)
        }
        defer { Darwin.close(fd) }
        guard fcntl(fd, F_NOCACHE, 1) == 0 else {
            throw StorageCoreError.posix(operation: "fcntl(F_NOCACHE)", path: path, code: errno)
        }
        let large = try AlignedBuffer(count: configuration.largeReadBytes)
        let small = try (0..<configuration.queueDepth).map { _ in
            try AlignedBuffer(count: configuration.smallReadBytes)
        }

        var rounds = [Round]()
        for (index, plan) in plans.enumerated() {
            var smallSeconds = 0.0
            var largeSeconds = 0.0
            var smallBytes: UInt64 = 0
            var largeBytes: UInt64 = 0
            func timeSmall() throws {
                let started = MonotonicClock.now()
                smallBytes = try readScattered(
                    fd, path: path, offsets: plan.smallOffsets, buffers: small)
                smallSeconds = MonotonicClock.seconds(since: started)
            }
            func timeLarge() throws {
                let started = MonotonicClock.now()
                largeBytes = try readOne(
                    fd, path: path, offset: plan.largeOffset, buffer: large)
                largeSeconds = MonotonicClock.seconds(since: started)
            }
            if plan.smallFirst {
                try timeSmall()
                try timeLarge()
            } else {
                try timeLarge()
                try timeSmall()
            }
            rounds.append(
                Round(
                    index: index, smallFirst: plan.smallFirst, smallSeconds: smallSeconds,
                    largeSeconds: largeSeconds, smallBytesRead: smallBytes,
                    largeBytesRead: largeBytes))
        }
        func median(_ values: [Double]) -> Double {
            let sorted = values.sorted()
            return sorted.count % 2 == 1
                ? sorted[sorted.count / 2]
                : (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2
        }
        let smallMedian = median(rounds.map(\.smallSeconds))
        let largeMedian = median(rounds.map(\.largeSeconds))
        let environment = EnvironmentReport.current(path: path)
        return Result(
            configuration: configuration, gitRevision: BuildInfo.gitRevision,
            fileGenerated: generated, generationSeconds: generationSeconds,
            cacheAtRisk: CacheConfounding.isAtRisk(
                fileSizeBytes: configuration.fileBytes,
                physicalMemoryBytes: environment.device.physicalMemoryBytes),
            rounds: rounds, smallMedianSeconds: smallMedian, largeMedianSeconds: largeMedian,
            smallOverLarge: largeMedian > 0 ? smallMedian / largeMedian : 0,
            environment: environment)
    }

    private static func readOne(_ fd: Int32, path: String, offset: UInt64, buffer: AlignedBuffer)
        throws -> UInt64
    {
        var done = 0
        while done < buffer.count {
            let n = pread(fd, buffer.pointer + done, buffer.count - done, off_t(offset) + off_t(done))
            if n < 0 {
                if errno == EINTR { continue }
                throw StorageCoreError.posix(operation: "pread", path: path, code: errno)
            }
            if n == 0 {
                throw StorageCoreError.shortTransfer(
                    operation: "pread", path: path, offset: offset + UInt64(done),
                    expected: buffer.count - done, actual: 0)
            }
            done += n
        }
        return UInt64(done)
    }

    private static func readScattered(
        _ fd: Int32, path: String, offsets: [UInt64], buffers: [AlignedBuffer]
    ) throws -> UInt64 {
        let workers = buffers.count
        let lock = NSLock()
        var total: UInt64 = 0
        var failure: Error?
        DispatchQueue.concurrentPerform(iterations: workers) { worker in
            var bytes: UInt64 = 0
            do {
                for i in stride(from: worker, to: offsets.count, by: workers) {
                    bytes += try readOne(fd, path: path, offset: offsets[i], buffer: buffers[worker])
                }
            } catch {
                lock.lock()
                failure = failure ?? error
                lock.unlock()
            }
            lock.lock()
            total += bytes
            lock.unlock()
        }
        if let failure { throw failure }
        return total
    }
}

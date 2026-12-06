import Darwin
import Foundation

/// The paged placement's file layer: every stream of one sequence as records
/// in files, committed under a manifest, read back with bounded `pread`s and
/// verified block by block the first time this process reads them.
///
/// The file format is ``SequenceStateFileFormat``. What this type adds:
///
/// - **Append** buffers a pass's records in memory; nothing reaches a file
///   before ``commit()``, so positions a rollback removes are never written.
/// - **Commit** writes the records and the digest entries of the blocks they
///   complete, issues `F_BARRIERFSYNC` on both files, then replaces the
///   manifest. ``open(directory:registry:binding:maximumReadBytes:)`` trusts
///   only the manifest: whatever lies past its length is cut off and later
///   overwritten.
/// - **Read** takes ascending, coalesced record ranges. Records in the partial
///   last block and uncommitted records come from memory; the rest are read in
///   whole blocks, adjacent blocks joined into one `pread` of at most
///   ``maximumReadBytes``. A block not yet verified in this process is hashed
///   against its digest entry, read in the same run, before any of its bytes
///   are returned.
/// - **Truncate** below the committed length is a manifest update; the files
///   are cut after it. **Snapshot** is the committed manifest; **restore**
///   checks a snapshot's chain against the files and truncates to it.
///
/// Not thread-safe: one owner reads and writes.
public final class SequenceStateFileStore: SequenceStateStore {
    public typealias Values = [UInt8]
    public typealias Snapshot = SequenceStateManifest

    /// How a new store lays out its blocks.
    public struct Options: Equatable, Sendable {
        /// Records one digest covers. 1 makes every record its own block, so a
        /// read of one record reads one record.
        public var recordsPerBlock: Int
        /// Blocks start at multiples of this (a power of two up to 16,384).
        public var blockAlignment: Int
        /// The largest single `pread`, and the read staging a pass holds.
        public var maximumReadBytes: Int

        public init(recordsPerBlock: Int = 1, blockAlignment: Int = 4_096,
            maximumReadBytes: Int = 1 << 20)
        {
            self.recordsPerBlock = recordsPerBlock
            self.blockAlignment = blockAlignment
            self.maximumReadBytes = maximumReadBytes
        }
    }

    /// What this process has read from the files.
    public struct ReadCounters: Equatable, Sendable {
        /// `pread`s of record blocks, and their bytes.
        public var recordReads = 0
        public var recordReadBytes: UInt64 = 0
        /// `pread`s of digest entries, and their bytes.
        public var digestReads = 0
        public var digestReadBytes: UInt64 = 0
        /// The largest single `pread`.
        public var largestRead = 0
        /// Blocks hashed against their digest.
        public var blocksVerified = 0
    }

    /// Where a commit stops, to simulate a crash (tests only).
    enum CommitFault: Error {
        /// After records and digest entries are written and ordered, before
        /// the manifest is replaced.
        case beforeManifest
    }

    public let directory: URL
    public let configuration: SequenceStoreConfiguration
    public let maximumReadBytes: Int
    public var placement: SequencePlacementKind { .paged }
    public private(set) var positions: Int
    public private(set) var committedPositions: Int
    public private(set) var generation: Int
    public private(set) var counters = ReadCounters()

    private var streams: [Stream]
    private let index: [String: Int]

    // MARK: - Creating and opening

    /// Create a store in `directory` (made if missing) holding no positions.
    /// Refuses a directory that already holds a manifest.
    public static func create(
        directory: URL, configuration: SequenceStoreConfiguration, options: Options = Options(),
        registry: SequenceStateRegistry = .standard
    ) throws -> SequenceStateFileStore {
        try registry.check(configuration)
        let manifestPath = directory.appendingPathComponent(SequenceStateFileFormat.manifestName)
        guard !FileManager.default.fileExists(atPath: manifestPath.path) else {
            throw SequenceStateError.invalidOperation(
                "\(directory.path) already holds a sequence-state store")
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var entries = [SequenceStateManifest.Stream]()
        for stream in configuration.streams {
            let definition = try registry.codec(for: stream)
            let layout = try SequenceStreamFileLayout(
                recordBytes: try registry.encodedRecordBytes(stream),
                recordsPerBlock: options.recordsPerBlock, blockAlignment: options.blockAlignment)
            guard layout.blockStride <= options.maximumReadBytes else {
                throw SequenceStateError.invalidOperation(
                    "stream \(stream.name): a \(layout.blockStride)-byte block does not fit in "
                        + "one \(options.maximumReadBytes)-byte read")
            }
            let header = try SequenceStateFileFormat.encodeHeader(
                SequenceStreamFileHeader(
                    stream: stream, binding: configuration.binding,
                    isLossless: definition.isLossless, layout: layout))
            for (name, bytes) in [
                (SequenceStateFileFormat.recordsFileName(stream.name), header),
                (
                    SequenceStateFileFormat.digestsFileName(stream.name),
                    SequenceStateFileFormat.encodeDigestsHeader(recordsHeader: header)
                ),
            ] {
                let path = directory.appendingPathComponent(name).path
                let fd = Darwin.open(path, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0o600)
                guard fd >= 0 else {
                    throw StorageCoreError.posix(operation: "open", path: path, code: errno)
                }
                defer { Darwin.close(fd) }
                try Self.writeFully(fd, path: path, bytes, at: 0)
                try Self.barrier(fd, path: path)
            }
            entries.append(
                SequenceStateManifest.Stream(
                    name: stream.name, records: 0,
                    headerSHA256: SequenceStateFileFormat.hex(SequenceStateFileFormat.digest(header)),
                    chainSHA256: SequenceStateFileFormat.hex(SequenceStateFileFormat.emptyChain),
                    tailSHA256: nil))
        }
        try publish(
            SequenceStateManifest(
                generation: 0, committedPositions: 0, binding: configuration.binding,
                streams: entries),
            in: directory)
        return try open(
            directory: directory, registry: registry, binding: configuration.binding,
            maximumReadBytes: options.maximumReadBytes)
    }

    /// Open the store in `directory` at its manifest's committed length,
    /// cutting off anything a torn commit left past it.
    ///
    /// - Parameter binding: when given, the binding the store must have been
    ///   created under; a different one is refused by field.
    public static func open(
        directory: URL, registry: SequenceStateRegistry = .standard,
        binding: [String: String]? = nil, maximumReadBytes: Int = Options().maximumReadBytes
    ) throws -> SequenceStateFileStore {
        let manifestPath = directory.appendingPathComponent(SequenceStateFileFormat.manifestName)
        let manifestBytes: [UInt8]
        do {
            manifestBytes = [UInt8](try Data(contentsOf: manifestPath))
        } catch {
            throw SequenceStateError.malformed(
                file: manifestPath.path, detail: "cannot be read: \(error.localizedDescription)")
        }
        let manifest = try SequenceStateManifest.decode(manifestBytes, file: manifestPath.path)
        if let binding {
            try checkBinding(stored: manifest.binding, expected: binding)
        }
        var opened = [Stream]()
        do {
            for entry in manifest.streams {
                opened.append(
                    try Stream.open(
                        directory: directory, entry: entry, manifest: manifest,
                        registry: registry, maximumReadBytes: maximumReadBytes))
            }
        } catch {
            opened.forEach { $0.close() }
            throw error
        }
        let configuration = try SequenceStoreConfiguration(
            binding: manifest.binding, streams: opened.map(\.descriptor))
        return SequenceStateFileStore(
            directory: directory, configuration: configuration, streams: opened,
            committedPositions: manifest.committedPositions, generation: manifest.generation,
            maximumReadBytes: maximumReadBytes)
    }

    private init(
        directory: URL, configuration: SequenceStoreConfiguration, streams: [Stream],
        committedPositions: Int, generation: Int, maximumReadBytes: Int
    ) {
        self.directory = directory
        self.configuration = configuration
        self.streams = streams
        self.committedPositions = committedPositions
        self.positions = committedPositions
        self.generation = generation
        self.maximumReadBytes = maximumReadBytes
        var index = [String: Int]()
        for (i, stream) in streams.enumerated() { index[stream.descriptor.name] = i }
        self.index = index
    }

    deinit { close() }

    /// Close every file. Any later operation fails.
    public func close() {
        streams.forEach { $0.close() }
    }

    /// The block layout of `stream`'s files.
    public func layout(_ stream: String) throws -> SequenceStreamFileLayout {
        try self.stream(stream).layout
    }

    // MARK: - Lifecycle

    public func append(positions count: Int, values: [String: [UInt8]]) throws {
        guard count >= 0 else {
            throw SequenceStateError.invalidOperation("cannot append \(count) positions")
        }
        let end = try SequenceArithmetic.sum([positions, count], "\(positions) + \(count) positions")
        for name in values.keys where index[name] == nil {
            throw SequenceStateError.invalidOperation("the store has no stream \(name)")
        }
        for stream in streams {
            let geometry = stream.descriptor.geometry
            let added =
                geometry.completeRecords(atPositions: end)
                - geometry.completeRecords(atPositions: positions)
            let expected = try SequenceArithmetic.product(
                [added, stream.layout.recordBytes], "\(added) records")
            let given = values[stream.descriptor.name]?.count ?? 0
            guard given == expected else {
                throw SequenceStateError.configurationMismatch(
                    stream: stream.descriptor.name, field: "append",
                    detail: "of \(count) positions at \(positions) adds \(added) records, "
                        + "\(expected) B; given \(given) B")
            }
        }
        for stream in streams {
            if let bytes = values[stream.descriptor.name] { stream.pending += bytes }
        }
        positions = end
    }

    public func commit() throws {
        try commit(fault: nil)
    }

    func commit(fault: CommitFault?) throws {
        guard positions > committedPositions else { return }
        var plans = [Stream.CommitPlan]()
        for stream in streams {
            plans.append(try stream.writePending())
        }
        if let fault { throw fault }
        let next = SequenceStateManifest(
            generation: generation + 1, committedPositions: positions,
            binding: configuration.binding,
            streams: zip(streams, plans).map { $0.manifestEntry(after: $1) })
        try Self.publish(next, in: directory)
        for (stream, plan) in zip(streams, plans) { stream.adopt(plan) }
        committedPositions = positions
        generation += 1
    }

    public func read(_ stream: String, records: SequenceRecordRanges) throws -> [UInt8] {
        try self.stream(stream).read(records, counters: &counters)
    }

    public func truncate(to position: Int) throws {
        guard position >= 0, position <= positions else {
            throw SequenceStateError.invalidOperation(
                "cannot truncate a store of \(positions) positions to \(position)")
        }
        if position >= committedPositions {
            for stream in streams {
                let keep = stream.descriptor.geometry.completeRecords(atPositions: position)
                    - stream.committedRecords
                stream.pending.removeSubrange((keep * stream.layout.recordBytes)...)
            }
            positions = position
            return
        }
        var states = [Stream.CommittedState]()
        for stream in streams {
            states.append(
                try stream.committedState(
                    records: stream.descriptor.geometry.completeRecords(atPositions: position),
                    counters: &counters))
        }
        let next = SequenceStateManifest(
            generation: generation + 1, committedPositions: position,
            binding: configuration.binding,
            streams: zip(streams, states).map { $0.manifestEntry(for: $1) })
        try Self.publish(next, in: directory)
        for (stream, state) in zip(streams, states) { try stream.cut(to: state) }
        positions = position
        committedPositions = position
        generation += 1
    }

    /// The committed manifest. Uncommitted positions are not in it.
    public func snapshot() throws -> SequenceStateManifest {
        SequenceStateManifest(
            generation: generation, committedPositions: committedPositions,
            binding: configuration.binding,
            streams: streams.map { $0.manifestEntry(for: $0.currentState) })
    }

    /// Return to `snapshot`: its binding and every stream's header must be
    /// this store's, and the files must still hold its records, which its
    /// chain values prove. Uncommitted positions are dropped.
    public func restore(_ snapshot: SequenceStateManifest) throws {
        try Self.checkBinding(stored: snapshot.binding, expected: configuration.binding)
        guard snapshot.streams.map(\.name) == streams.map(\.descriptor.name) else {
            throw SequenceStateError.configurationMismatch(
                stream: "*", field: "streams",
                detail: "are \(snapshot.streams.map(\.name)), expected "
                    + "\(streams.map(\.descriptor.name))")
        }
        guard snapshot.committedPositions <= committedPositions else {
            throw SequenceStateError.invalidOperation(
                "the snapshot holds \(snapshot.committedPositions) positions; the store has "
                    + "committed \(committedPositions)")
        }
        for (stream, entry) in zip(streams, snapshot.streams) {
            guard entry.headerSHA256 == stream.headerSHA256 else {
                throw SequenceStateError.configurationMismatch(
                    stream: entry.name, field: "header",
                    detail: "is not the one the snapshot was taken with")
            }
            let records = stream.descriptor.geometry.completeRecords(
                atPositions: snapshot.committedPositions)
            guard entry.records == records else {
                throw SequenceStateError.configurationMismatch(
                    stream: entry.name, field: "records",
                    detail: "\(entry.records) are not \(records) at "
                        + "\(snapshot.committedPositions) positions")
            }
            let state = try stream.committedState(records: records, counters: &counters)
            guard stream.manifestEntry(for: state) == entry else {
                throw SequenceStateError.chainMismatch(stream: entry.name, records: records)
            }
        }
        positions = committedPositions
        for stream in streams { stream.pending = [] }
        try truncate(to: snapshot.committedPositions)
    }

    // MARK: - Verification

    /// What ``verify()`` checked.
    public struct Verification: Equatable, Sendable {
        public let stream: String
        public let records: Int
        public let completeBlocks: Int
        public let partialBlockRecords: Int
    }

    /// Hash every committed block from the files' own bytes, check each
    /// against its digest entry, rebuild every chain value, and check the last
    /// one and the partial block against the manifest. Throws, by name, at the
    /// first disagreement.
    public func verify() throws -> [Verification] {
        try streams.map { try $0.verifyAll() }
    }

    // MARK: - Terms

    public func terms(_ request: SequenceStateTermsRequest) throws -> SequenceStateTerms {
        var resident: [UInt64] = []
        var stored: [UInt64] = []
        var readBytes: [UInt64] = []
        var reads: [UInt64] = []
        var writes: [UInt64] = []
        var transient: [UInt64] = []
        let u = SequenceArithmetic.unsigned
        for stream in streams {
            let geometry = stream.descriptor.geometry
            let layout = stream.layout
            let records = geometry.completeRecords(atPositions: request.positions)
            let blocks = layout.blocks(records)
            let entry = SequenceStateFileFormat.digestEntryBytes
            // The partial block and the verified-block bitmap.
            resident.append(
                try SequenceArithmetic.sum64(
                    [
                        u((layout.recordsPerBlock - 1) * layout.recordBytes),
                        u(SequenceArithmetic.ceilDivide(blocks, 64) * 8),
                    ], "resident bytes"))
            stored.append(
                u(
                    try SequenceArithmetic.sum(
                        [
                            layout.recordsFileBytes(records: records),
                            layout.digestsFileBytes(records: records),
                        ], "stored bytes")))
            let selected = min(request.selectedRecordsPerToken ?? records, records)
            let touched = min(selected, blocks)
            readBytes.append(
                u(try SequenceArithmetic.product([touched, layout.blockStride + entry], "reads")))
            reads.append(u(touched) * 2)
            writes.append(u(layout.recordBytes + entry))
            let pending = try SequenceArithmetic.product(
                [geometry.maximumRecordsCompleted(byPositions: request.passPositions),
                    layout.recordBytes], "an append")
            let staging = min(
                maximumReadBytes,
                try SequenceArithmetic.product([touched, layout.blockStride], "read staging"))
            let result = try SequenceArithmetic.product(
                [selected, layout.recordBytes], "a read's result")
            let entries = try SequenceArithmetic.product(
                [min(touched, maximumReadBytes / layout.blockStride), entry], "digest entries")
            transient.append(
                u(try SequenceArithmetic.sum([pending, staging, result, entries], "transient")))
        }
        return SequenceStateTerms(
            placement: .paged,
            residentBytes: try SequenceArithmetic.sum64(resident, "resident bytes"),
            storedBytes: try SequenceArithmetic.sum64(stored, "stored bytes"),
            readBytesPerToken: try SequenceArithmetic.sum64(readBytes, "read bytes"),
            readsPerToken: try SequenceArithmetic.sum64(reads, "reads"),
            writeBytesPerCommittedPosition: try SequenceArithmetic.sum64(writes, "write bytes"),
            transientBytes: try SequenceArithmetic.sum64(transient, "transient bytes"))
    }

    // MARK: - Internals

    private func stream(_ name: String) throws -> Stream {
        guard let i = index[name] else {
            throw SequenceStateError.invalidOperation("the store has no stream \(name)")
        }
        return streams[i]
    }

    /// Refuse, naming the first field, a binding other than `expected`.
    static func checkBinding(stored: [String: String], expected: [String: String]) throws {
        for key in Set(stored.keys).union(expected.keys).sorted() where stored[key] != expected[key] {
            throw SequenceStateError.bindingMismatch(
                field: key, stored: stored[key] ?? "absent", expected: expected[key] ?? "absent")
        }
    }

    /// Write `manifest` to a temporary name, order it, and rename it over the
    /// manifest: the commit point.
    static func publish(_ manifest: SequenceStateManifest, in directory: URL) throws {
        let bytes = try SequenceStateFileFormat.canonicalJSON(manifest)
        let temporary = directory.appendingPathComponent(
            SequenceStateFileFormat.manifestTemporaryName
        ).path
        let final = directory.appendingPathComponent(SequenceStateFileFormat.manifestName).path
        let fd = Darwin.open(temporary, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0o600)
        guard fd >= 0 else {
            throw StorageCoreError.posix(operation: "open", path: temporary, code: errno)
        }
        do {
            try writeFully(fd, path: temporary, bytes, at: 0)
            try barrier(fd, path: temporary)
        } catch {
            Darwin.close(fd)
            throw error
        }
        Darwin.close(fd)
        guard rename(temporary, final) == 0 else {
            throw StorageCoreError.posix(operation: "rename", path: final, code: errno)
        }
    }

    /// Order everything written to `fd` before anything written after this
    /// call. `F_BARRIERFSYNC` where the file system has it, `fsync` otherwise.
    static func barrier(_ fd: Int32, path: String) throws {
        if fcntl(fd, F_BARRIERFSYNC) == 0 { return }
        guard fsync(fd) == 0 else {
            throw StorageCoreError.posix(operation: "fsync", path: path, code: errno)
        }
    }

    static func writeFully(_ fd: Int32, path: String, _ bytes: [UInt8], at offset: Int) throws {
        try bytes.withUnsafeBytes { buffer in
            try writeFully(fd, path: path, buffer, at: offset)
        }
    }

    static func writeFully(
        _ fd: Int32, path: String, _ buffer: UnsafeRawBufferPointer, at offset: Int
    ) throws {
        var done = 0
        while done < buffer.count {
            let result = pwrite(
                fd, buffer.baseAddress! + done, buffer.count - done, off_t(offset + done))
            if result < 0 {
                if errno == EINTR { continue }
                throw StorageCoreError.posix(operation: "pwrite", path: path, code: errno)
            }
            if result == 0 {
                throw StorageCoreError.shortTransfer(
                    operation: "pwrite", path: path, offset: UInt64(offset + done),
                    expected: buffer.count - done, actual: 0)
            }
            done += result
        }
    }

    static func readFully(
        _ fd: Int32, path: String, into buffer: UnsafeMutableRawBufferPointer, at offset: Int
    ) throws {
        var done = 0
        while done < buffer.count {
            let result = pread(
                fd, buffer.baseAddress! + done, buffer.count - done, off_t(offset + done))
            if result < 0 {
                if errno == EINTR { continue }
                throw StorageCoreError.posix(operation: "pread", path: path, code: errno)
            }
            if result == 0 {
                throw StorageCoreError.shortTransfer(
                    operation: "pread", path: path, offset: UInt64(offset + done),
                    expected: buffer.count - done, actual: 0)
            }
            done += result
        }
    }

    static func fileSize(_ fd: Int32, path: String) throws -> Int {
        var status = stat()
        guard fstat(fd, &status) == 0 else {
            throw StorageCoreError.posix(operation: "fstat", path: path, code: errno)
        }
        return Int(status.st_size)
    }

    static func cutFile(_ fd: Int32, path: String, to length: Int) throws {
        guard ftruncate(fd, off_t(length)) == 0 else {
            throw StorageCoreError.posix(operation: "ftruncate", path: path, code: errno)
        }
    }
}

// MARK: - One stream's files

extension SequenceStateFileStore {
    final class Stream {
        let descriptor: SequenceStreamDescriptor
        let layout: SequenceStreamFileLayout
        let policy: any SequencePolicy
        let headerSHA256: String
        /// The largest single `pread` of blocks.
        let maximumReadBytes: Int
        let recordsPath: String
        let digestsPath: String
        private var recordsFD: Int32
        private var digestsFD: Int32

        private(set) var committedRecords: Int
        /// H after the last complete committed block.
        private(set) var chain: [UInt8]
        /// The partial last block's committed records.
        private(set) var tail: [UInt8]
        /// Uncommitted records, in order.
        var pending: [UInt8] = []
        /// One bit a block: verified in this process.
        private var verified: [UInt64] = []

        /// The committed state at some record count.
        struct CommittedState {
            let records: Int
            let chain: [UInt8]
            let tail: [UInt8]
        }

        /// What a commit wrote, adopted once the manifest names it.
        struct CommitPlan {
            let state: CommittedState
        }

        var currentState: CommittedState {
            CommittedState(records: committedRecords, chain: chain, tail: tail)
        }

        private init(
            descriptor: SequenceStreamDescriptor, layout: SequenceStreamFileLayout,
            policy: any SequencePolicy, headerSHA256: String, maximumReadBytes: Int,
            recordsPath: String, digestsPath: String, recordsFD: Int32, digestsFD: Int32,
            state: CommittedState
        ) {
            self.descriptor = descriptor
            self.layout = layout
            self.policy = policy
            self.headerSHA256 = headerSHA256
            self.maximumReadBytes = maximumReadBytes
            self.recordsPath = recordsPath
            self.digestsPath = digestsPath
            self.recordsFD = recordsFD
            self.digestsFD = digestsFD
            committedRecords = state.records
            chain = state.chain
            tail = state.tail
        }

        func close() {
            if recordsFD >= 0 { Darwin.close(recordsFD) }
            if digestsFD >= 0 { Darwin.close(digestsFD) }
            recordsFD = -1
            digestsFD = -1
        }

        static func open(
            directory: URL, entry: SequenceStateManifest.Stream, manifest: SequenceStateManifest,
            registry: SequenceStateRegistry, maximumReadBytes: Int
        ) throws -> Stream {
            let recordsPath = directory.appendingPathComponent(
                SequenceStateFileFormat.recordsFileName(entry.name)
            ).path
            let digestsPath = directory.appendingPathComponent(
                SequenceStateFileFormat.digestsFileName(entry.name)
            ).path
            let recordsFD = Darwin.open(recordsPath, O_RDWR | O_CLOEXEC)
            guard recordsFD >= 0 else {
                throw StorageCoreError.posix(operation: "open", path: recordsPath, code: errno)
            }
            let digestsFD = Darwin.open(digestsPath, O_RDWR | O_CLOEXEC)
            guard digestsFD >= 0 else {
                let code = errno
                Darwin.close(recordsFD)
                throw StorageCoreError.posix(operation: "open", path: digestsPath, code: code)
            }
            do {
                return try open(
                    entry: entry, manifest: manifest, registry: registry,
                    maximumReadBytes: maximumReadBytes, recordsPath: recordsPath,
                    digestsPath: digestsPath, recordsFD: recordsFD, digestsFD: digestsFD)
            } catch {
                Darwin.close(recordsFD)
                Darwin.close(digestsFD)
                throw error
            }
        }

        private static func open(
            entry: SequenceStateManifest.Stream, manifest: SequenceStateManifest,
            registry: SequenceStateRegistry, maximumReadBytes: Int, recordsPath: String,
            digestsPath: String, recordsFD: Int32, digestsFD: Int32
        ) throws -> Stream {
            let recordsSize = try fileSize(recordsFD, path: recordsPath)
            guard recordsSize >= SequenceStateFileFormat.headerBytes else {
                throw SequenceStateError.shortFile(
                    file: recordsPath, expectedBytes: UInt64(SequenceStateFileFormat.headerBytes),
                    actualBytes: UInt64(max(recordsSize, 0)))
            }
            var headerBytes = [UInt8](repeating: 0, count: SequenceStateFileFormat.headerBytes)
            try headerBytes.withUnsafeMutableBytes {
                try readFully(recordsFD, path: recordsPath, into: $0, at: 0)
            }
            let header = try SequenceStateFileFormat.decodeHeader(
                headerBytes, file: recordsPath, registry: registry)
            let headerSHA256 = SequenceStateFileFormat.hex(
                SequenceStateFileFormat.digest(headerBytes))
            guard header.stream.name == entry.name, headerSHA256 == entry.headerSHA256 else {
                throw SequenceStateError.malformed(
                    file: recordsPath, detail: "header is not the one the manifest names")
            }
            guard header.binding == manifest.binding else {
                throw SequenceStateError.malformed(
                    file: recordsPath, detail: "header binding is not the manifest's")
            }
            let layout = header.layout
            guard layout.blockStride <= maximumReadBytes else {
                throw SequenceStateError.invalidOperation(
                    "stream \(entry.name): a \(layout.blockStride)-byte block does not fit in "
                        + "one \(maximumReadBytes)-byte read")
            }
            let geometry = header.stream.geometry
            guard entry.records == geometry.completeRecords(atPositions: manifest.committedPositions)
            else {
                throw SequenceStateError.malformed(
                    file: SequenceStateFileFormat.manifestName,
                    detail: "stream \(entry.name) has \(entry.records) records at "
                        + "\(manifest.committedPositions) positions of "
                        + "\(geometry.positionsPerRecord) a record")
            }

            // The digests file: its header, then whole entries.
            let digestsSize = try fileSize(digestsFD, path: digestsPath)
            var digestsHeader = [UInt8](
                repeating: 0, count: min(max(digestsSize, 0), SequenceStateFileFormat.digestsHeaderBytes))
            if !digestsHeader.isEmpty {
                try digestsHeader.withUnsafeMutableBytes {
                    try readFully(digestsFD, path: digestsPath, into: $0, at: 0)
                }
            }
            try SequenceStateFileFormat.checkDigestsHeader(
                digestsHeader, file: digestsPath, recordsHeader: headerBytes)

            // Lengths: shorter than committed is refused, longer is cut.
            let recordsNeed = try layout.recordsFileBytes(records: entry.records)
            let digestsNeed = try layout.digestsFileBytes(records: entry.records)
            for (size, need, path) in [
                (recordsSize, recordsNeed, recordsPath), (digestsSize, digestsNeed, digestsPath),
            ] where size < need {
                throw SequenceStateError.shortFile(
                    file: path, expectedBytes: UInt64(need), actualBytes: UInt64(max(size, 0)))
            }

            // The chain at the committed length must be the manifest's.
            let full = layout.completeBlocks(entry.records)
            var chain = SequenceStateFileFormat.emptyChain
            if full > 0 {
                var last = [UInt8](repeating: 0, count: SequenceStateFileFormat.digestEntryBytes)
                try last.withUnsafeMutableBytes {
                    try readFully(
                        digestsFD, path: digestsPath, into: $0,
                        at: try layout.digestEntryOffset(full - 1))
                }
                chain = Array(last[32..<64])
            }
            guard SequenceStateFileFormat.hex(chain) == entry.chainSHA256 else {
                throw SequenceStateError.chainMismatch(stream: entry.name, records: entry.records)
            }
            let tailRecords = entry.records % layout.recordsPerBlock
            var tail = [UInt8](repeating: 0, count: tailRecords * layout.recordBytes)
            if tailRecords > 0 {
                try tail.withUnsafeMutableBytes {
                    try readFully(
                        recordsFD, path: recordsPath, into: $0,
                        at: try layout.blockOffset(full))
                }
                guard entry.tailSHA256
                    == SequenceStateFileFormat.hex(SequenceStateFileFormat.digest(tail))
                else {
                    throw SequenceStateError.digestMismatch(stream: entry.name, block: full)
                }
            } else if entry.tailSHA256 != nil {
                throw SequenceStateError.malformed(
                    file: SequenceStateFileFormat.manifestName,
                    detail: "stream \(entry.name) names a partial block it does not have")
            }

            // Everything agrees: cut what a torn commit left.
            if recordsSize > recordsNeed { try cutFile(recordsFD, path: recordsPath, to: recordsNeed) }
            if digestsSize > digestsNeed { try cutFile(digestsFD, path: digestsPath, to: digestsNeed) }

            return Stream(
                descriptor: header.stream, layout: layout,
                policy: try registry.policy(for: header.stream), headerSHA256: headerSHA256,
                maximumReadBytes: maximumReadBytes, recordsPath: recordsPath, digestsPath: digestsPath, recordsFD: recordsFD,
                digestsFD: digestsFD,
                state: CommittedState(records: entry.records, chain: chain, tail: tail))
        }

        func manifestEntry(for state: CommittedState) -> SequenceStateManifest.Stream {
            SequenceStateManifest.Stream(
                name: descriptor.name, records: state.records, headerSHA256: headerSHA256,
                chainSHA256: SequenceStateFileFormat.hex(state.chain),
                tailSHA256: state.tail.isEmpty
                    ? nil : SequenceStateFileFormat.hex(SequenceStateFileFormat.digest(state.tail)))
        }

        func manifestEntry(after plan: CommitPlan) -> SequenceStateManifest.Stream {
            manifestEntry(for: plan.state)
        }

        // MARK: Commit

        /// Write the pending records and the digest entries of the blocks they
        /// complete, and order both files. Changes nothing in memory.
        func writePending() throws -> CommitPlan {
            let recordBytes = layout.recordBytes
            let count = pending.count / recordBytes
            guard count > 0 else { return CommitPlan(state: currentState) }
            let first = committedRecords
            let end = try SequenceArithmetic.sum([first, count], "records")
            let blockBytes = layout.blockBytes

            // Records, one write a block segment.
            try pending.withUnsafeBytes { buffer in
                var record = first
                while record < end {
                    let segmentEnd = min(end, (record / layout.recordsPerBlock + 1) * layout.recordsPerBlock)
                    let from = (record - first) * recordBytes
                    let to = (segmentEnd - first) * recordBytes
                    try SequenceStateFileStore.writeFully(
                        recordsFD, path: recordsPath,
                        UnsafeRawBufferPointer(rebasing: buffer[from..<to]),
                        at: try layout.recordOffset(record))
                    record = segmentEnd
                }
            }

            // Digest entries of every block completed.
            var block = tail
            var chain = self.chain
            var entries = [UInt8]()
            var cursor = 0
            while cursor < pending.count {
                let take = min(blockBytes - block.count, pending.count - cursor)
                block += pending[cursor..<(cursor + take)]
                cursor += take
                if block.count == blockBytes {
                    let digest = SequenceStateFileFormat.digest(block)
                    chain = SequenceStateFileFormat.chain(chain, digest)
                    entries += digest + chain
                    block.removeAll(keepingCapacity: true)
                }
            }
            if !entries.isEmpty {
                try SequenceStateFileStore.writeFully(
                    digestsFD, path: digestsPath, entries,
                    at: try layout.digestEntryOffset(layout.completeBlocks(first)))
            }
            try SequenceStateFileStore.barrier(recordsFD, path: recordsPath)
            try SequenceStateFileStore.barrier(digestsFD, path: digestsPath)
            return CommitPlan(state: CommittedState(records: end, chain: chain, tail: block))
        }

        func adopt(_ plan: CommitPlan) {
            committedRecords = plan.state.records
            chain = plan.state.chain
            tail = plan.state.tail
            pending = []
        }

        // MARK: Truncate

        /// The committed state at `records` (at most the committed count),
        /// from the digest table and at most one block of the records file.
        func committedState(records: Int, counters: inout ReadCounters) throws -> CommittedState {
            precondition(records >= 0 && records <= committedRecords)
            let full = layout.completeBlocks(records)
            let tailRecords = records % layout.recordsPerBlock
            var chain = SequenceStateFileFormat.emptyChain
            if full > 0 {
                chain = Array(try entries(full - 1..<full, counters: &counters)[32..<64])
            }
            var tail = [UInt8]()
            if tailRecords > 0 {
                let tailBytes = tailRecords * layout.recordBytes
                if full == layout.completeBlocks(committedRecords) {
                    // Inside the partial block this stream holds in memory.
                    tail = Array(self.tail[0..<tailBytes])
                } else {
                    // A prefix of a complete block: read and verify the block.
                    let blockBytes = try readBlocks(full..<(full + 1), counters: &counters)
                    tail = Array(blockBytes[0..<tailBytes])
                }
            }
            return CommittedState(records: records, chain: chain, tail: tail)
        }

        /// Adopt `state` after the manifest naming it is in place, and cut the
        /// files to it.
        func cut(to state: CommittedState) throws {
            try SequenceStateFileStore.cutFile(
                recordsFD, path: recordsPath, to: try layout.recordsFileBytes(records: state.records))
            try SequenceStateFileStore.cutFile(
                digestsFD, path: digestsPath, to: try layout.digestsFileBytes(records: state.records))
            committedRecords = state.records
            chain = state.chain
            tail = state.tail
            pending = []
            let full = layout.completeBlocks(state.records)
            for block in full..<(verified.count * 64) where isVerified(block) {
                verified[block / 64] &= ~(1 << UInt64(block % 64))
            }
        }

        // MARK: Read

        func read(_ selection: SequenceRecordRanges, counters: inout ReadCounters) throws
            -> [UInt8]
        {
            let recordBytes = layout.recordBytes
            let held = committedRecords + pending.count / recordBytes
            guard selection.end <= held else {
                throw SequenceStateError.invalidOperation(
                    "stream \(descriptor.name): records up to \(selection.end) asked, "
                        + "\(held) held")
            }
            guard selection.isSubset(of: policy.candidates(heldRecords: held)) else {
                throw SequenceStateError.invalidOperation(
                    "stream \(descriptor.name): records outside policy \(policy.identity)'s "
                        + "candidates")
            }
            var output = [UInt8](
                repeating: 0,
                count: try SequenceArithmetic.product(
                    [selection.recordCount, recordBytes], "a read"))
            let fileEnd = layout.completeBlocks(committedRecords) * layout.recordsPerBlock
            var cursor = 0

            // Complete blocks: one pread a run of adjacent blocks.
            var blocks = [Int]()
            for range in selection.ranges where range.lowerBound < fileEnd {
                let first = range.lowerBound / layout.recordsPerBlock
                let last = (min(range.upperBound, fileEnd) - 1) / layout.recordsPerBlock
                for block in first...last where blocks.last != block { blocks.append(block) }
            }
            let perRead = max(1, maximumReadBytes / layout.blockStride)
            var selected = selection.ranges.makeIterator()
            var current = selected.next()
            var start = 0
            while start < blocks.count {
                var end = start + 1
                while end < blocks.count, end - start < perRead,
                    blocks[end] == blocks[end - 1] + 1
                {
                    end += 1
                }
                let run = blocks[start]..<(blocks[end - 1] + 1)
                let bytes = try readBlocks(run, counters: &counters)
                let runFirst = run.lowerBound * layout.recordsPerBlock
                let runEnd = run.upperBound * layout.recordsPerBlock
                // Copy the selected records this run holds, in order.
                while let range = current, range.lowerBound < runEnd {
                    let from = max(range.lowerBound, runFirst)
                    let to = min(range.upperBound, runEnd)
                    for record in from..<to {
                        let block = record / layout.recordsPerBlock - run.lowerBound
                        let at = block * layout.blockStride
                            + (record % layout.recordsPerBlock) * recordBytes
                        output.replaceSubrange(
                            cursor..<(cursor + recordBytes), with: bytes[at..<(at + recordBytes)])
                        cursor += recordBytes
                    }
                    if range.upperBound <= runEnd {
                        current = selected.next()
                    } else {
                        current = runEnd..<range.upperBound
                        break
                    }
                }
                start = end
            }

            // The partial block and uncommitted records, from memory.
            while let range = current {
                let from = max(range.lowerBound, fileEnd)
                for record in from..<range.upperBound {
                    let source: ArraySlice<UInt8>
                    if record < committedRecords {
                        let at = (record - fileEnd) * recordBytes
                        source = tail[at..<(at + recordBytes)]
                    } else {
                        let at = (record - committedRecords) * recordBytes
                        source = pending[at..<(at + recordBytes)]
                    }
                    output.replaceSubrange(cursor..<(cursor + recordBytes), with: source)
                    cursor += recordBytes
                }
                current = selected.next()
            }
            precondition(cursor == output.count)
            return output
        }

        /// Complete blocks `run`, read in one `pread` (padding between blocks
        /// included), each verified against its digest entry the first time.
        func readBlocks(_ run: Range<Int>, counters: inout ReadCounters) throws -> [UInt8] {
            let length = (run.count - 1) * layout.blockStride + layout.blockBytes
            var bytes = [UInt8](repeating: 0, count: length)
            try bytes.withUnsafeMutableBytes {
                try SequenceStateFileStore.readFully(
                    recordsFD, path: recordsPath, into: $0,
                    at: try layout.blockOffset(run.lowerBound))
            }
            counters.recordReads += 1
            counters.recordReadBytes += UInt64(length)
            counters.largestRead = max(counters.largestRead, length)
            if run.contains(where: { !isVerified($0) }) {
                let table = try entries(run, counters: &counters)
                for block in run where !isVerified(block) {
                    let at = (block - run.lowerBound) * layout.blockStride
                    let digest = bytes.withUnsafeBytes {
                        SequenceStateFileFormat.digest(
                            UnsafeRawBufferPointer(rebasing: $0[at..<(at + layout.blockBytes)]))
                    }
                    let entry = (block - run.lowerBound) * SequenceStateFileFormat.digestEntryBytes
                    guard digest[...] == table[entry..<(entry + 32)] else {
                        throw SequenceStateError.digestMismatch(
                            stream: descriptor.name, block: block)
                    }
                    markVerified(block)
                    counters.blocksVerified += 1
                }
            }
            return bytes
        }

        /// Digest entries of blocks `run`, in one `pread`.
        private func entries(_ run: Range<Int>, counters: inout ReadCounters) throws -> [UInt8] {
            var table = [UInt8](
                repeating: 0, count: run.count * SequenceStateFileFormat.digestEntryBytes)
            try table.withUnsafeMutableBytes {
                try SequenceStateFileStore.readFully(
                    digestsFD, path: digestsPath, into: $0,
                    at: try layout.digestEntryOffset(run.lowerBound))
            }
            counters.digestReads += 1
            counters.digestReadBytes += UInt64(table.count)
            counters.largestRead = max(counters.largestRead, table.count)
            return table
        }

        private func isVerified(_ block: Int) -> Bool {
            block / 64 < verified.count && verified[block / 64] & (1 << UInt64(block % 64)) != 0
        }

        private func markVerified(_ block: Int) {
            while verified.count <= block / 64 { verified.append(0) }
            verified[block / 64] |= 1 << UInt64(block % 64)
        }

        // MARK: Verify everything

        func verifyAll() throws -> Verification {
            let full = layout.completeBlocks(committedRecords)
            let perRead = max(1, maximumReadBytes / layout.blockStride)
            var chain = SequenceStateFileFormat.emptyChain
            var block = 0
            while block < full {
                let run = block..<min(full, block + perRead)
                let length = (run.count - 1) * layout.blockStride + layout.blockBytes
                var bytes = [UInt8](repeating: 0, count: length)
                try bytes.withUnsafeMutableBytes {
                    try SequenceStateFileStore.readFully(
                        recordsFD, path: recordsPath, into: $0,
                        at: try layout.blockOffset(run.lowerBound))
                }
                var ignored = ReadCounters()
                let table = try entries(run, counters: &ignored)
                for b in run {
                    let at = (b - run.lowerBound) * layout.blockStride
                    let digest = bytes.withUnsafeBytes {
                        SequenceStateFileFormat.digest(
                            UnsafeRawBufferPointer(rebasing: $0[at..<(at + layout.blockBytes)]))
                    }
                    let entry = (b - run.lowerBound) * SequenceStateFileFormat.digestEntryBytes
                    guard digest[...] == table[entry..<(entry + 32)] else {
                        throw SequenceStateError.digestMismatch(stream: descriptor.name, block: b)
                    }
                    chain = SequenceStateFileFormat.chain(chain, digest)
                    guard chain[...] == table[(entry + 32)..<(entry + 64)] else {
                        throw SequenceStateError.chainMismatch(
                            stream: descriptor.name, records: (b + 1) * layout.recordsPerBlock)
                    }
                }
                block = run.upperBound
            }
            guard chain == self.chain else {
                throw SequenceStateError.chainMismatch(
                    stream: descriptor.name, records: committedRecords)
            }
            let tailRecords = committedRecords % layout.recordsPerBlock
            if tailRecords > 0 {
                var bytes = [UInt8](repeating: 0, count: tailRecords * layout.recordBytes)
                try bytes.withUnsafeMutableBytes {
                    try SequenceStateFileStore.readFully(
                        recordsFD, path: recordsPath, into: $0, at: try layout.blockOffset(full))
                }
                guard SequenceStateFileFormat.digest(bytes) == SequenceStateFileFormat.digest(tail)
                else {
                    throw SequenceStateError.digestMismatch(stream: descriptor.name, block: full)
                }
            }
            return Verification(
                stream: descriptor.name, records: committedRecords, completeBlocks: full,
                partialBlockRecords: tailRecords)
        }
    }
}

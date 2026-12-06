import Foundation
import MLX
import StorageCore

/// The resident placement with the `raw` codec and the `keep-all` policy:
/// every stream's rows in MLX arrays in their operator's dtype, as the caches
/// hold them today. With ADR 0027 decision 3 this is the reference
/// configuration, and every model's default.
///
/// ## Storage: fixed blocks
///
/// Each component of each stream is held as full blocks of `blockRows` rows
/// (``blockPositions`` positions' worth) and one shorter tail. A full block is
/// never written again; an append rebuilds only the tail and adds blocks, so
/// it copies at most `blockRows - 1` held rows however long the sequence is.
/// Every array is immutable, so copying the store (``snapshot()``) shares
/// every block, and ``restore(_:)`` puts the copy back bit for bit.
///
/// ## Reads
///
/// ``read(_:records:)`` returns the selected records' rows in ascending order,
/// one array per component; ``readRows(_:_:)`` and ``gatherRows(_:_:)`` read
/// rows by range or by index (the open record's rows included), and
/// ``rowPieces(_:component:_:)`` returns the blocks' views without joining
/// them, for a caller that writes them into a wider dtype itself.
public struct ResidentSequenceStateStore: SequenceStateStore {
    public typealias Values = [MLXArray]

    /// A copy of the store: every array shared, nothing copied.
    public struct Snapshot {
        public let configuration: SequenceStoreConfiguration
        public let blockPositions: Int
        public let positions: Int
        public let committedPositions: Int
        fileprivate let streams: [ResidentSequenceStream]
    }

    /// The released QSA indexer budget, so a dense decode step reads at most
    /// two blocks of a Qwen4 stream.
    public static let defaultBlockPositions = 2_048

    public let configuration: SequenceStoreConfiguration
    /// Positions a full block holds: a multiple of every stream's
    /// `positionsPerRecord`.
    public let blockPositions: Int
    public var placement: SequencePlacementKind { .resident }
    public private(set) var positions = 0
    public private(set) var committedPositions = 0

    private var streams: [ResidentSequenceStream]
    private let index: [String: Int]
    private let policies: [any SequencePolicy]

    public init(
        configuration: SequenceStoreConfiguration, blockPositions: Int = defaultBlockPositions,
        registry: SequenceStateRegistry = .standard
    ) throws {
        try registry.check(configuration)
        guard blockPositions > 0 else {
            throw SequenceStateError.invalidOperation(
                "a block of \(blockPositions) positions is not positive")
        }
        var streams = [ResidentSequenceStream]()
        var policies = [any SequencePolicy]()
        for stream in configuration.streams {
            guard stream.codec == .raw else {
                throw SequenceStateError.configurationMismatch(
                    stream: stream.name, field: "codec",
                    detail: "\(stream.codec) is not held resident by this build; resident "
                        + "placement holds raw values")
            }
            let geometry = stream.geometry
            guard blockPositions.isMultiple(of: geometry.positionsPerRecord) else {
                throw SequenceStateError.invalidOperation(
                    "stream \(stream.name): a block of \(blockPositions) positions is not whole "
                        + "records of \(geometry.positionsPerRecord)")
            }
            let blockRows = try geometry.rows(atPositions: blockPositions)
            streams.append(
                ResidentSequenceStream(
                    descriptor: stream,
                    components: try geometry.components.map {
                        ResidentRowBlocks(
                            blockRows: blockRows, dtype: try SequenceArrayShapes.dtype($0),
                            rowShape: $0.rowShape)
                    }))
            policies.append(try registry.policy(for: stream))
        }
        self.configuration = configuration
        self.blockPositions = blockPositions
        self.streams = streams
        self.policies = policies
        var index = [String: Int]()
        for (i, stream) in configuration.streams.enumerated() { index[stream.name] = i }
        self.index = index
    }

    // MARK: - Lifecycle

    public mutating func append(positions count: Int, values: [String: [MLXArray]]) throws {
        guard count >= 0 else {
            throw SequenceStateError.invalidOperation("cannot append \(count) positions")
        }
        let (end, overflow) = positions.addingReportingOverflow(count)
        guard !overflow else {
            throw SequenceStateError.arithmeticOverflow("\(positions) + \(count) positions")
        }
        for name in values.keys where index[name] == nil {
            throw SequenceStateError.invalidOperation("the store has no stream \(name)")
        }
        var added = [Int]()
        for stream in streams {
            let geometry = stream.descriptor.geometry
            let rows = try geometry.rows(atPositions: end) - geometry.rows(atPositions: positions)
            let name = stream.descriptor.name
            if let arrays = values[name] {
                try SequenceArrayShapes.check(
                    arrays, rows: rows, geometry: geometry, what: "append", stream: name)
            } else if rows > 0 {
                throw SequenceStateError.configurationMismatch(
                    stream: name, field: "append",
                    detail: "of \(count) positions at \(positions) adds \(rows) rows; none given")
            }
            added.append(rows)
        }
        for i in streams.indices where added[i] > 0 {
            streams[i].append(values[streams[i].descriptor.name]!)
        }
        positions = end
    }

    /// The selected complete records' rows, ascending, one array per component.
    public func read(_ stream: String, records: SequenceRecordRanges) throws -> [MLXArray] {
        let i = try self.stream(stream)
        let geometry = streams[i].descriptor.geometry
        let held = geometry.completeRecords(atPositions: positions)
        guard records.end <= held else {
            throw SequenceStateError.invalidOperation(
                "stream \(stream): records up to \(records.end) asked, \(held) complete")
        }
        guard records.isSubset(of: policies[i].candidates(heldRecords: held)) else {
            throw SequenceStateError.invalidOperation(
                "stream \(stream): records outside policy \(policies[i].identity)'s candidates")
        }
        let r = geometry.rowsPerRecord
        let rows = records.ranges.map { ($0.lowerBound * r)..<($0.upperBound * r) }
        return streams[i].components.map { $0.joined(rows.flatMap { $0.isEmpty ? [] : [$0] }) }
    }

    /// Rows `rows` of `stream`, one array per component.
    public func readRows(_ stream: String, _ rows: Range<Int>) throws -> [MLXArray] {
        let i = try self.stream(stream)
        try checkRows(i, rows.lowerBound, rows.upperBound)
        return streams[i].components.map { $0.joined(rows.isEmpty ? [] : [rows]) }
    }

    /// The rows at `indices`, in that order, one array per component: one
    /// gather for each run of indices that fall in the same block.
    public func gatherRows(_ stream: String, _ indices: [Int]) throws -> [MLXArray] {
        let i = try self.stream(stream)
        for row in indices { try checkRows(i, row, row + 1) }
        return streams[i].components.map { $0.gathered(indices) }
    }

    /// Views of the held arrays covering `rows` of one component, in order,
    /// without joining them.
    public func rowPieces(_ stream: String, component: Int, _ rows: Range<Int>) throws
        -> [MLXArray]
    {
        let i = try self.stream(stream)
        try checkRows(i, rows.lowerBound, rows.upperBound)
        return streams[i].components[component].pieces(rows)
    }

    /// One gather for each run of `indices` in the same block, of one
    /// component, in order, without joining them.
    public func rowPieces(_ stream: String, component: Int, at indices: [Int]) throws
        -> [MLXArray]
    {
        let i = try self.stream(stream)
        for row in indices { try checkRows(i, row, row + 1) }
        return streams[i].components[component].pieces(at: indices)
    }

    /// Rows `stream` holds.
    public func rows(_ stream: String) throws -> Int {
        streams[try self.stream(stream)].rows
    }

    public mutating func commit() throws {
        committedPositions = positions
    }

    public mutating func truncate(to position: Int) throws {
        guard position >= 0, position <= positions else {
            throw SequenceStateError.invalidOperation(
                "cannot truncate a store of \(positions) positions to \(position)")
        }
        for i in streams.indices {
            streams[i].truncate(to: try streams[i].descriptor.geometry.rows(atPositions: position))
        }
        positions = position
        committedPositions = min(committedPositions, position)
    }

    public func snapshot() throws -> Snapshot {
        Snapshot(
            configuration: configuration, blockPositions: blockPositions, positions: positions,
            committedPositions: committedPositions, streams: streams)
    }

    public mutating func restore(_ snapshot: Snapshot) throws {
        if let difference = configuration.firstDifference(from: snapshot.configuration) {
            throw difference
        }
        guard snapshot.blockPositions == blockPositions else {
            throw SequenceStateError.configurationMismatch(
                stream: "*", field: "blockPositions",
                detail: "is \(snapshot.blockPositions), expected \(blockPositions)")
        }
        streams = snapshot.streams
        positions = snapshot.positions
        committedPositions = snapshot.committedPositions
    }

    // MARK: - What it holds and costs

    /// Every array held, for a caller that evaluates the store between passes.
    public var arrays: [MLXArray] { streams.flatMap { $0.components.flatMap(\.arrays) } }

    /// The bytes ``arrays`` describe.
    public var residentBytes: Int { arrays.reduce(0) { $0 + $1.nbytes } }

    /// Resident bytes at `positions`, an append of `passPositions` (the old
    /// tails and the new rows, alive together), and a read's result.
    public func terms(_ request: SequenceStateTermsRequest) throws -> SequenceStateTerms {
        var resident: [UInt64] = []
        var transient: [UInt64] = []
        for stream in streams {
            let geometry = stream.descriptor.geometry
            let rows = try geometry.rows(atPositions: request.positions)
            let blockRows = try geometry.rows(atPositions: blockPositions)
            resident.append(
                UInt64(try product([rows, geometry.rowBytes], "resident rows")))
            let append = try product(
                [
                    blockRows - 1 + geometry.maximumRowsAdded(byPositions: request.passPositions),
                    geometry.rowBytes,
                ], "an append")
            let records = request.selectedRecordsPerToken.map {
                min($0, geometry.completeRecords(atPositions: request.positions))
            } ?? geometry.completeRecords(atPositions: request.positions)
            let read = try product([records, geometry.rawRecordBytes], "a read")
            transient.append(UInt64(append) + UInt64(read))
        }
        guard let residentBytes = UInt64Accounting.checkedSum(resident),
            let transientBytes = UInt64Accounting.checkedSum(transient)
        else {
            throw SequenceStateError.arithmeticOverflow("resident terms")
        }
        return SequenceStateTerms(
            placement: .resident, residentBytes: residentBytes, storedBytes: 0,
            readBytesPerToken: 0, readsPerToken: 0, writeBytesPerCommittedPosition: 0,
            transientBytes: transientBytes)
    }

    // MARK: - Internals

    private func stream(_ name: String) throws -> Int {
        guard let i = index[name] else {
            throw SequenceStateError.invalidOperation("the store has no stream \(name)")
        }
        return i
    }

    private func checkRows(_ i: Int, _ lower: Int, _ upper: Int) throws {
        guard lower >= 0, lower <= upper, upper <= streams[i].rows else {
            throw SequenceStateError.invalidOperation(
                "stream \(streams[i].descriptor.name): rows \(lower)..<\(upper) asked, "
                    + "\(streams[i].rows) held")
        }
    }

    private func product(_ factors: [Int], _ what: String) throws -> Int {
        var result = 1
        for factor in factors {
            let next = result.multipliedReportingOverflow(by: factor)
            guard factor >= 0, !next.overflow else {
                throw SequenceStateError.arithmeticOverflow(what)
            }
            result = next.partialValue
        }
        return result
    }
}

/// One stream's components.
struct ResidentSequenceStream {
    let descriptor: SequenceStreamDescriptor
    var components: [ResidentRowBlocks]

    var rows: Int { components[0].count }

    mutating func append(_ arrays: [MLXArray]) {
        for i in components.indices { components[i].append(arrays[i]) }
    }

    mutating func truncate(to rows: Int) {
        for i in components.indices { components[i].truncate(to: rows) }
    }
}

/// Rows `0 ..< count` of one component, as full blocks of `blockRows` rows
/// and one shorter tail. Every block and the tail is its own buffer
/// (`contiguous` copies a view of a larger one), so what the arrays describe is
/// what they keep alive.
struct ResidentRowBlocks {
    let blockRows: Int
    let dtype: DType
    let rowShape: [Int]
    /// Each exactly `blockRows` rows; never written again.
    private(set) var blocks: [MLXArray] = []
    /// `1 ..< blockRows` rows, or nil.
    private(set) var tail: MLXArray?
    private(set) var count = 0

    init(blockRows: Int, dtype: DType, rowShape: [Int]) {
        precondition(blockRows > 0)
        self.blockRows = blockRows
        self.dtype = dtype
        self.rowShape = rowShape
    }

    var arrays: [MLXArray] { tail.map { blocks + [$0] } ?? blocks }

    mutating func append(_ new: MLXArray) {
        let n = new.dim(0)
        guard n > 0 else { return }
        var offset = 0
        if let held = tail {
            let need = blockRows - held.dim(0)
            if n < need {
                tail = concatenated([held, new], axis: 0)
                count += n
                return
            }
            blocks.append(concatenated([held, new[0..<need]], axis: 0))
            tail = nil
            offset = need
        }
        while n - offset >= blockRows {
            blocks.append(contiguous(new[offset..<(offset + blockRows)]))
            offset += blockRows
        }
        if offset < n {
            tail = contiguous(new[offset..<n])
        }
        count += n
    }

    mutating func truncate(to rows: Int) {
        precondition(rows >= 0 && rows <= count)
        guard rows < count else { return }
        let full = rows / blockRows
        let rest = rows - full * blockRows
        let source: MLXArray? = rest == 0 ? nil : (full < blocks.count ? blocks[full] : tail)
        blocks.removeSubrange(full..<blocks.count)
        tail = source.map { contiguous($0[0..<rest]) }
        count = rows
    }

    /// Views of the held arrays that cover `range`, in order.
    func pieces(_ range: Range<Int>) -> [MLXArray] {
        precondition(range.lowerBound >= 0 && range.upperBound <= count)
        var result = [MLXArray]()
        var row = range.lowerBound
        while row < range.upperBound {
            let index = row / blockRows
            let source = index < blocks.count ? blocks[index] : tail!
            let base = index * blockRows
            let end = Swift.min(range.upperBound, base + source.dim(0))
            if row == base, end == base + source.dim(0) {
                result.append(source)
            } else {
                result.append(source[(row - base)..<(end - base)])
            }
            row = end
        }
        return result
    }

    /// One gather for each run of `indices` in the same block, in order.
    func pieces(at indices: [Int]) -> [MLXArray] {
        var result = [MLXArray]()
        var first = 0
        while first < indices.count {
            let index = indices[first] / blockRows
            var last = first + 1
            while last < indices.count, indices[last] / blockRows == index { last += 1 }
            let source = index < blocks.count ? blocks[index] : tail!
            let base = index * blockRows
            let local = indices[first..<last].map { Int32($0 - base) }
            result.append(source.take(MLXArray(local), axis: 0))
            first = last
        }
        return result
    }

    /// The rows of `ranges`, in order, as one array.
    func joined(_ ranges: [Range<Int>]) -> MLXArray {
        let parts = ranges.flatMap { pieces($0) }
        switch parts.count {
        case 0: return MLXArray.zeros([0] + rowShape, dtype: dtype)
        case 1: return parts[0]
        default: return concatenated(parts, axis: 0)
        }
    }

    func gathered(_ indices: [Int]) -> MLXArray {
        let parts = pieces(at: indices)
        switch parts.count {
        case 0: return MLXArray.zeros([0] + rowShape, dtype: dtype)
        case 1: return parts[0]
        default: return concatenated(parts, axis: 0)
        }
    }
}

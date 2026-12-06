import Darwin
import Foundation
import MLX
import MLXBridge
import StorageCore

/// What a Qwen4 run read from storage, by kind, with the seconds the reads
/// took. Thread-safe: the expert pool's workers do not report here (the pool
/// has its own ``DeepSeekV4ReadAccounting``), but a caller may read a
/// snapshot from any thread.
public final class Qwen4ReadCounter: @unchecked Sendable {
    public enum Category: String, Sendable, CaseIterable, Codable {
        /// Layer streams: attention or Gated DeltaNet, the two mixers, the
        /// shared expert and router, the PLE projections.
        case layerDense
        /// The final mixer in `global00`.
        case finalMixer
        /// Head tiles.
        case head
        /// Embedding rows, three small reads a token.
        case embedding
        /// N-gram row pages, one 4 KiB page a distinct row.
        case ngram
    }

    public struct Snapshot: Sendable, Equatable, Codable {
        public var bytes: [String: UInt64] = [:]
        public var reads: [String: Int] = [:]
        public var seconds: [String: Double] = [:]

        public func bytes(_ category: Category) -> UInt64 { bytes[category.rawValue] ?? 0 }
        public func reads(_ category: Category) -> Int { reads[category.rawValue] ?? 0 }
        public var totalBytes: UInt64 { bytes.values.reduce(0, +) }

        /// `self - earlier`, category by category.
        public func since(_ earlier: Snapshot) -> Snapshot {
            var result = Snapshot()
            for category in Category.allCases {
                let key = category.rawValue
                result.bytes[key] = (bytes[key] ?? 0) - (earlier.bytes[key] ?? 0)
                result.reads[key] = (reads[key] ?? 0) - (earlier.reads[key] ?? 0)
                result.seconds[key] = (seconds[key] ?? 0) - (earlier.seconds[key] ?? 0)
            }
            return result
        }
    }

    private let lock = NSLock()
    private var state = Snapshot()

    public init() {}

    public func record(_ category: Category, bytes: Int, reads: Int = 1, seconds: Double) {
        lock.lock()
        defer { lock.unlock() }
        state.bytes[category.rawValue, default: 0] += UInt64(bytes)
        state.reads[category.rawValue, default: 0] += reads
        state.seconds[category.rawValue, default: 0] += seconds
    }

    public var snapshot: Snapshot {
        lock.lock()
        defer { lock.unlock() }
        return state
    }

    /// Adds every count of `other`: reads another counter took for this one
    /// (a read-ahead thread's, charged when the pass takes its bytes).
    public func record(_ other: Snapshot) {
        lock.lock()
        defer { lock.unlock() }
        for (key, value) in other.bytes { state.bytes[key, default: 0] += value }
        for (key, value) in other.reads { state.reads[key, default: 0] += value }
        for (key, value) in other.seconds { state.seconds[key, default: 0] += value }
    }
}

/// Bytes read from a container into host allocations and not yet adopted by
/// arrays, with the reads that brought them. Whoever adopts them owns the
/// allocations from then on; bytes never adopted are freed with this value.
public final class Qwen4ReadBytes: @unchecked Sendable {
    /// Each allocation, and the tensor it holds (nil for a head window).
    let allocations: [(pointer: UnsafeMutableRawPointer, tensor: Qwen4Manifest.Tensor?)]
    /// A head window's first tile and tile count; nil for tensors.
    let headWindow: (first: Int, count: Int)?
    /// The reads, charged to the container's counter when adopted.
    let reads: Qwen4ReadCounter.Snapshot
    /// Bytes the allocations hold of the file (not their 16 KiB rounding).
    public let byteCount: Int
    private let lock = NSLock()
    private var adopted = false

    init(
        allocations: [(pointer: UnsafeMutableRawPointer, tensor: Qwen4Manifest.Tensor?)],
        headWindow: (first: Int, count: Int)?, reads: Qwen4ReadCounter.Snapshot, byteCount: Int
    ) {
        self.allocations = allocations
        self.headWindow = headWindow
        self.reads = reads
        self.byteCount = byteCount
    }

    /// Hands the allocations to the caller, once.
    func adopt() throws -> [(pointer: UnsafeMutableRawPointer, tensor: Qwen4Manifest.Tensor?)] {
        lock.lock()
        defer { lock.unlock() }
        guard !adopted else { throw Qwen4Error.operatorInput("read bytes adopted twice") }
        adopted = true
        return allocations
    }

    deinit {
        if !adopted { for allocation in allocations { allocation.pointer.deallocate() } }
    }
}

/// One Qwen4 container, opened and reconciled, with nothing resident.
///
/// Construction reads `config.json` and `manifest.json`, checks one against
/// the other (``Qwen4Manifest/validate(against:)``), checks every listed
/// file's length, opens every tile header and holds it to the manifest's
/// geometry, and opens the n-gram row pages through ``Qwen4NGramTable``. It
/// reads no weight. Every later read is a bounded `pread` of exactly the
/// bytes one tensor, one tile, one embedding row or one page occupies, into a
/// page-aligned allocation that the resulting `MLXArray` adopts.
public final class Qwen4Container: @unchecked Sendable {
    public let config: Qwen4Config
    public let manifest: Qwen4Manifest
    public var behaviour: Qwen4ArtifactBehaviour { manifest.behaviour }
    public let fileAccess: ModelFileAccess
    public let reads = Qwen4ReadCounter()
    public let ngramGeometry: Qwen4NGramGeometry
    public let ngramTable: Qwen4NGramTable
    /// The head's tile header.
    public let headLayout: QuantizedTileContainer.Layout
    /// `[unit][projection]` tile headers of the routed experts.
    public let expertLayouts: [String: [Qwen4ExpertProjection: QuantizedTileContainer.Layout]]

    private let prefix: String

    /// A container on a filesystem path.
    public convenience init(directory: URL) throws {
        let root = directory.standardizedFileURL.path
        try self.init(
            config: try Data(contentsOf: directory.appendingPathComponent("config.json")),
            manifest: try Data(contentsOf: directory.appendingPathComponent("manifest.json")),
            fileAccess: .filesystem, referencePrefix: root.hasSuffix("/") ? root : root + "/")
    }

    /// - Parameters:
    ///   - referencePrefix: prepended to every manifest path to make the
    ///     reference `fileAccess` opens (a directory with its slash for the
    ///     filesystem; empty for a rooted opener that takes relative paths).
    public init(
        config configData: Data, manifest manifestData: Data, fileAccess: ModelFileAccess,
        referencePrefix: String
    ) throws {
        let config = try Qwen4Config(json: configData)
        let manifest = try Qwen4Manifest(json: manifestData)
        try manifest.validate(against: config)
        self.config = config
        self.manifest = manifest
        self.fileAccess = fileAccess
        self.prefix = referencePrefix
        ngramGeometry = try Qwen4NGramGeometry(config: config)

        for file in manifest.files.values {
            let size = try fileAccess.withDescriptor(referencePrefix + file.path) { descriptor in
                var status = stat()
                guard fstat(descriptor, &status) == 0 else {
                    throw StorageCoreError.posix(operation: "fstat", path: file.path, code: errno)
                }
                return UInt64(status.st_size)
            }
            guard size == file.bytes else {
                throw Qwen4Error.artifact("\(file.path) is \(size) B; the manifest says \(file.bytes)")
            }
        }

        let head = try manifest.tileFile(unit: "global00", kind: "head")
        headLayout = try Self.openTiles(head, fileAccess: fileAccess, prefix: referencePrefix)
        var experts = [String: [Qwen4ExpertProjection: QuantizedTileContainer.Layout]]()
        for layer in 0..<config.numberOfLayers {
            let unit = Qwen4Manifest.layerUnit(layer)
            var layouts = [Qwen4ExpertProjection: QuantizedTileContainer.Layout]()
            for projection in Qwen4ExpertProjection.allCases {
                let file = try manifest.tileFile(unit: unit, kind: projection.rawValue)
                let layout = try Self.openTiles(file, fileAccess: fileAccess, prefix: referencePrefix)
                guard layout.tileCount == config.routedExpertCount else {
                    throw Qwen4Error.artifact(
                        "\(file.path) holds \(layout.tileCount) experts; the model has "
                            + "\(config.routedExpertCount)")
                }
                layouts[projection] = layout
            }
            experts[unit] = layouts
        }
        expertLayouts = experts

        let pages = try manifest.rowPageFile()
        // Through `fileAccess`, like every other file: a rooted opener beneath
        // a verified artifact is the only way a sandboxed product reaches it.
        ngramTable = try Qwen4NGramTable(
            descriptor: try fileAccess.open(referencePrefix + pages.path), path: pages.path)
        guard ngramTable.layout.tableRows == manifest.ngram.tableRows,
            ngramTable.layout.rowValues == manifest.ngram.rowValues,
            ngramTable.layout.bits == manifest.ngram.bits,
            ngramTable.layout.groupSize == manifest.ngram.groupSize
        else {
            throw Qwen4Error.artifact("\(pages.path)'s header is not the manifest's n-gram geometry")
        }
    }

    /// A tile header, held to the manifest and to the one layout every
    /// reader here assumes: packed, scales, biases back to back with no
    /// padding, so a tile is one contiguous image of the expert projection.
    private static func openTiles(
        _ file: Qwen4Manifest.File, fileAccess: ModelFileAccess, prefix: String
    ) throws -> QuantizedTileContainer.Layout {
        guard let stated = file.tiles else {
            throw Qwen4Error.artifact("\(file.path) is not a tile file")
        }
        let layout = try fileAccess.withDescriptor(prefix + file.path) { descriptor in
            try QuantizedTileContainer.open(fileDescriptor: descriptor, path: file.path)
        }
        let geometry = layout.geometry
        guard geometry.quantMode == .affine, geometry.scaleDType == .bfloat16,
            geometry.rows == stated.rows, geometry.cols == stated.cols,
            geometry.bits == stated.bits, geometry.groupSize == stated.groupSize,
            layout.tileCount == stated.tiles, layout.tileStride == stated.tileStride,
            layout.packedRegionBytes == geometry.packedBytes,
            layout.scaleRegionBytes == geometry.scaleBytes,
            layout.biasOffsetInTile == geometry.packedBytes + geometry.scaleBytes,
            layout.tileStride == geometry.packedBytes + 2 * geometry.scaleBytes
        else {
            throw Qwen4Error.artifact("\(file.path)'s header is not the manifest's affine tile geometry")
        }
        return layout
    }

    /// The reference `fileAccess` opens for a manifest path.
    public func reference(_ path: String) -> String { prefix + path }

    // MARK: - Deterministic streams

    /// Every tensor of `names`, each one `pread` into its own adopted
    /// allocation, under one open of each file. Charged to `category`.
    public func readTensors(
        _ names: [String], category: Qwen4ReadCounter.Category
    ) throws -> [String: MLXArray] {
        try adoptTensors(try readTensorBytes(names, category: category))
    }

    /// The bytes ``readTensors(_:category:)`` reads, not yet arrays: what a
    /// read-ahead thread does, which touches no MLX. The reads are charged to
    /// the container's counter when the bytes are adopted
    /// (``adoptTensors(_:)``), so a pass is charged what it uses.
    public func readTensorBytes(
        _ names: [String], category: Qwen4ReadCounter.Category, uncached: Bool = false
    ) throws -> Qwen4ReadBytes {
        var byFile = [String: [Qwen4Manifest.Tensor]]()
        for name in names {
            let tensor = try manifest.tensor(name)
            guard case .stream(let file, _) = tensor.placement else {
                throw Qwen4Error.artifact("\(name) is not in a deterministic stream")
            }
            _ = try Self.dtype(tensor)
            byFile[file, default: []].append(tensor)
        }
        let counter = Qwen4ReadCounter()
        var allocations = [(pointer: UnsafeMutableRawPointer, tensor: Qwen4Manifest.Tensor?)]()
        var total = 0
        do {
            for file in byFile.keys.sorted() {
                try fileAccess.withDescriptor(reference(file)) { descriptor in
                    if uncached { try Self.bypassFileCache(descriptor, path: file) }
                    for tensor in byFile[file]!.sorted(by: { $0.name < $1.name }) {
                        guard case .stream(_, let offset) = tensor.placement else { continue }
                        let buffer = try Self.read(
                            descriptor: descriptor, path: file, offset: offset, bytes: tensor.bytes,
                            reads: counter, category: category)
                        allocations.append((buffer, tensor))
                        total += tensor.bytes
                    }
                }
            }
        } catch {
            for allocation in allocations { allocation.pointer.deallocate() }
            throw error
        }
        return Qwen4ReadBytes(
            allocations: allocations, headWindow: nil, reads: counter.snapshot, byteCount: total)
    }

    /// Arrays of tensor bytes (``readTensorBytes(_:category:)``), each
    /// adopting its allocation, with the reads charged to ``reads``.
    public func adoptTensors(_ bytes: Qwen4ReadBytes) throws -> [String: MLXArray] {
        guard bytes.headWindow == nil else {
            throw Qwen4Error.operatorInput("a head window is not tensors")
        }
        var result = [String: MLXArray]()
        for (buffer, tensor) in try bytes.adopt() {
            let tensor = tensor!
            result[tensor.name] = MLXArray(
                rawPointer: buffer, tensor.shape, dtype: try Self.dtype(tensor),
                finalizer: { buffer.deallocate() })
        }
        reads.record(bytes.reads)
        return result
    }

    /// One affine module out of `arrays` (a ``readTensors(_:category:)`` result).
    public func affine(_ module: String, in arrays: [String: MLXArray]) throws -> AffineWeights {
        let parts = try manifest.module(module)
        guard let packed = arrays[parts.weight.name], let scales = arrays[parts.scales.name],
            let biases = arrays[parts.biases.name], let quantization = parts.weight.quantization
        else {
            throw Qwen4Error.artifact("\(module) was not read")
        }
        return try AffineWeights(
            packed: packed, scales: scales, biases: biases, groupSize: quantization.groupSize,
            bits: quantization.bits)
    }

    /// Turns the file cache off for `descriptor` (`F_NOCACHE`): its reads
    /// fill the caller's buffer without leaving their pages cached. Pages
    /// already cached are still read from the cache.
    static func bypassFileCache(_ descriptor: Int32, path: String) throws {
        guard fcntl(descriptor, F_NOCACHE, 1) != -1 else {
            throw StorageCoreError.posix(operation: "fcntl(F_NOCACHE)", path: path, code: errno)
        }
    }

    static func dtype(_ tensor: Qwen4Manifest.Tensor) throws -> DType {
        switch tensor.dtype {
        case "U32": return .uint32
        case "BF16": return .bfloat16
        case "F32": return .float32
        case "F16": return .float16
        case "I64": return .int64
        default: throw Qwen4Error.artifact("\(tensor.name) has dtype \(tensor.dtype)")
        }
    }

    /// `bytes` at `offset` into a new 16 KiB-aligned allocation the caller
    /// owns; short reads and errors are refusals, never zeros.
    static func read(
        descriptor: Int32, path: String, offset: UInt64, bytes: Int, reads: Qwen4ReadCounter,
        category: Qwen4ReadCounter.Category
    ) throws -> UnsafeMutableRawPointer {
        let alignment = QuantizedTileContainer.regionAlignment
        let capacity = Swift.max(alignment, (bytes + alignment - 1) / alignment * alignment)
        let buffer = UnsafeMutableRawPointer.allocate(byteCount: capacity, alignment: alignment)
        let started = MonotonicClock.now()
        do {
            var done = 0
            while done < bytes {
                let result = pread(
                    descriptor, buffer + done, bytes - done, off_t(offset) + off_t(done))
                if result < 0 {
                    if errno == EINTR { continue }
                    throw StorageCoreError.posix(operation: "pread", path: path, code: errno)
                }
                guard result > 0 else {
                    throw StorageCoreError.shortTransfer(
                        operation: "pread", path: path, offset: offset + UInt64(done),
                        expected: bytes - done, actual: 0)
                }
                done += result
            }
        } catch {
            buffer.deallocate()
            throw error
        }
        reads.record(
            category, bytes: bytes, seconds: MonotonicClock.seconds(since: started))
        return buffer
    }

    // MARK: - Embedding

    /// The rows of `ids` of the 8-bit embedding table, three small reads a
    /// distinct token (design section 5.4), as an affine matrix `[ids, D]`.
    public func embeddingRows(_ ids: [Int]) throws -> AffineWeights {
        let parts = try manifest.module(config.layout.textPrefix + "embed_tokens")
        guard let quantization = parts.weight.quantization else {
            throw Qwen4Error.artifact("the embedding is not quantised")
        }
        let vocabulary = parts.weight.shape[0]
        let rowBytes = [
            parts.weight.bytes / vocabulary, parts.scales.bytes / vocabulary,
            parts.biases.bytes / vocabulary,
        ]
        var buffers = [[UInt8]](repeating: [], count: 3)
        for id in ids {
            guard (0..<vocabulary).contains(id) else {
                throw Qwen4Error.operatorInput("token \(id) is outside the \(vocabulary)-row embedding")
            }
        }
        var cache = [Int: [[UInt8]]]()
        for (part, tensor) in [parts.weight, parts.scales, parts.biases].enumerated() {
            guard case .stream(let file, let offset) = tensor.placement else {
                throw Qwen4Error.artifact("\(tensor.name) is not in a deterministic stream")
            }
            try fileAccess.withDescriptor(reference(file)) { descriptor in
                for id in Set(ids).sorted() {
                    let row = try Self.read(
                        descriptor: descriptor, path: file,
                        offset: offset + UInt64(id * rowBytes[part]), bytes: rowBytes[part],
                        reads: reads, category: .embedding)
                    defer { row.deallocate() }
                    let bytes = [UInt8](
                        UnsafeRawBufferPointer(start: row, count: rowBytes[part]))
                    cache[id, default: [[], [], []]][part] = bytes
                }
            }
        }
        for id in ids {
            for part in 0..<3 { buffers[part].append(contentsOf: cache[id]![part]) }
        }
        return try Qwen4AffineRows.weights(
            packed: buffers[0], scales: buffers[1], biases: buffers[2], rows: ids.count,
            values: config.hiddenSize, bits: quantization.bits, groupSize: quantization.groupSize)
    }

    // MARK: - Head

    /// Head tile `index` (512 output rows), one `pread` of the tile, its three
    /// sub-regions adopted as three arrays of one allocation.
    public func headTile(_ index: Int) throws -> AffineWeights {
        let file = try manifest.tileFile(unit: "global00", kind: "head")
        return try fileAccess.withDescriptor(reference(file.path)) { descriptor in
            try Self.tile(
                descriptor: descriptor, path: file.path, layout: headLayout, index: index,
                reads: reads, category: .head)
        }
    }

    public var headTileCount: Int { headLayout.tileCount }

    /// Head tiles `first ..< first + count`, which lie back to back in the
    /// file: one `pread` of `count` tile strides into one allocation, not yet
    /// arrays (``headTiles(_:)``). The bytes are each tile's, as
    /// ``headTile(_:)`` reads them one at a time.
    public func readHeadWindow(
        first: Int, count: Int, uncached: Bool = false
    ) throws -> Qwen4ReadBytes {
        let file = try manifest.tileFile(unit: "global00", kind: "head")
        guard count >= 1, first >= 0, first + count <= headLayout.tileCount else {
            throw Qwen4Error.artifact(
                "head tiles \(first) ..< \(first + count) are outside 0..<\(headLayout.tileCount)")
        }
        let counter = Qwen4ReadCounter()
        let bytes = count * headLayout.tileStride
        let buffer = try fileAccess.withDescriptor(reference(file.path)) { descriptor in
            if uncached { try Self.bypassFileCache(descriptor, path: file.path) }
            return try Self.read(
                descriptor: descriptor, path: file.path, offset: headLayout.tileOffset(first),
                bytes: bytes, reads: counter, category: .head)
        }
        return Qwen4ReadBytes(
            allocations: [(buffer, nil)], headWindow: (first, count), reads: counter.snapshot,
            byteCount: bytes)
    }

    /// The tiles of a head window (``readHeadWindow(first:count:)``), each
    /// tile's three sub-regions adopted as three arrays of the window's one
    /// allocation, freed with the last of them; the reads are charged to
    /// ``reads``.
    public func headTiles(_ bytes: Qwen4ReadBytes) throws -> [AffineWeights] {
        guard let window = bytes.headWindow else {
            throw Qwen4Error.operatorInput("tensor bytes are not a head window")
        }
        let buffer = try bytes.adopt()[0].pointer
        let holder = Qwen4SharedAllocation(pointer: buffer, holds: 3 * window.count)
        let layout = headLayout
        let g = layout.geometry
        reads.record(bytes.reads)
        return try (0..<window.count).map { index in
            let tile = buffer + index * layout.tileStride
            return try AffineWeights.adopting(
                packedPointer: tile, scalesPointer: tile + layout.scaleOffsetInTile,
                biasesPointer: tile + layout.biasOffsetInTile!, scaleDType: .bfloat16,
                outFeatures: g.rows, inFeatures: g.cols, groupSize: g.groupSize, bits: g.bits,
                packedFinalizer: { holder.release() }, scalesFinalizer: { holder.release() },
                biasesFinalizer: { holder.release() })
        }
    }

    static func tile(
        descriptor: Int32, path: String, layout: QuantizedTileContainer.Layout, index: Int,
        reads: Qwen4ReadCounter, category: Qwen4ReadCounter.Category
    ) throws -> AffineWeights {
        guard (0..<layout.tileCount).contains(index) else {
            throw Qwen4Error.artifact("tile \(index) of \(path) is outside 0..<\(layout.tileCount)")
        }
        let buffer = try read(
            descriptor: descriptor, path: path, offset: layout.tileOffset(index),
            bytes: layout.tileStride, reads: reads, category: category)
        let holder = Qwen4SharedAllocation(pointer: buffer, holds: 3)
        let g = layout.geometry
        return try AffineWeights.adopting(
            packedPointer: buffer, scalesPointer: buffer + layout.scaleOffsetInTile,
            biasesPointer: buffer + layout.biasOffsetInTile!, scaleDType: .bfloat16,
            outFeatures: g.rows, inFeatures: g.cols, groupSize: g.groupSize, bits: g.bits,
            packedFinalizer: { holder.release() }, scalesFinalizer: { holder.release() },
            biasesFinalizer: { holder.release() })
    }
}

/// The three routed-expert projections, named as the tile files are.
public enum Qwen4ExpertProjection: String, Sendable, CaseIterable, Hashable {
    case gate
    case up
    case down

    /// The V4.1 pool's key for the same matrix. Its names are DeepSeek's
    /// (`w1`, `w3`, `w2`); the role is the same.
    var poolProjection: DeepSeekV41ExpertProjection {
        switch self {
        case .gate: return .gate
        case .up: return .up
        case .down: return .down
        }
    }
}

/// One allocation shared by several adopted arrays, freed by the last
/// finalizer (MLX calls each exactly once, on any thread).
final class Qwen4SharedAllocation: @unchecked Sendable {
    private let lock = NSLock()
    private var pointer: UnsafeMutableRawPointer?
    private var holds: Int

    init(pointer: UnsafeMutableRawPointer, holds: Int) {
        self.pointer = pointer
        self.holds = holds
    }

    func release() {
        lock.lock()
        holds -= 1
        let last = holds == 0 ? pointer : nil
        if holds == 0 { pointer = nil }
        lock.unlock()
        last?.deallocate()
    }
}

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
    /// Whether each allocation is a mapping of its own
    /// (``Qwen4HostAllocation``), as a model's resident weights are.
    let resident: Bool
    private let lock = NSLock()
    private var adopted = false

    init(
        allocations: [(pointer: UnsafeMutableRawPointer, tensor: Qwen4Manifest.Tensor?)],
        headWindow: (first: Int, count: Int)?, reads: Qwen4ReadCounter.Snapshot, byteCount: Int,
        resident: Bool = false
    ) {
        self.allocations = allocations
        self.headWindow = headWindow
        self.reads = reads
        self.byteCount = byteCount
        self.resident = resident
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
        guard !adopted else { return }
        for allocation in allocations {
            Qwen4HostAllocation.free(
                allocation.pointer,
                byteCount: Qwen4Container.allocationBytes(allocation.tensor?.bytes ?? byteCount),
                resident: resident)
        }
    }
}

/// Where a read's bytes are put.
///
/// A streamed read goes to the malloc zones, which hand the same blocks to
/// the next token's reads. A model's resident weights are read once for a
/// conversation and freed when it is released; in the malloc zones their
/// freed blocks stayed resident and dirty as empty regions, counted in the
/// process's footprint, so each new conversation started above the last
/// (`docs/experiments/2026-12-08-qwen4-new-chat-residue/`). Each resident
/// allocation is therefore a mapping of its own, and freeing it unmaps it:
/// its pages leave the process with the model.
enum Qwen4HostAllocation {
    /// `byteCount` bytes (a whole number of 16 KiB regions) aligned to
    /// `alignment`: from malloc, or with `resident` an anonymous mapping.
    static func allocate(
        byteCount: Int, alignment: Int, resident: Bool
    ) throws -> UnsafeMutableRawPointer {
        guard resident else {
            return UnsafeMutableRawPointer.allocate(byteCount: byteCount, alignment: alignment)
        }
        let mapped = mmap(nil, byteCount, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0)
        guard let mapped, mapped != MAP_FAILED else {
            throw StorageCoreError.posix(operation: "mmap", path: "", code: errno)
        }
        guard Int(bitPattern: mapped) % alignment == 0 else {
            munmap(mapped, byteCount)
            throw Qwen4Error.configuration(
                "a mapping at \(mapped) is not aligned to \(alignment) bytes (page \(vm_page_size))")
        }
        return mapped
    }

    /// Gives back what ``allocate(byteCount:alignment:resident:)`` made.
    static func free(_ pointer: UnsafeMutableRawPointer, byteCount: Int, resident: Bool) {
        if resident { munmap(pointer, byteCount) } else { pointer.deallocate() }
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
    /// Maximum host-memory byte budget for the pages in the bounded PLE n-gram LRU cache (`4 MiB`).
    public static let maxEngramCacheBytes = 4 * 1024 * 1024
    /// Maximum number of cached n-gram pages (`1,024` 4 KiB pages = `4 MiB`).
    public static let maxEngramCachePages = 1_024
    /// Maximum host-memory byte budget for the rows in the bounded embedding LRU cache (`1 MiB`).
    public static let maxEmbeddingCacheBytes = 1 * 1024 * 1024
    /// Maximum number of cached embedding rows (`256` rows, `<= 1 MiB`).
    public static let maxEmbeddingCacheRows = 256

    public let config: Qwen4Config
    public let manifest: Qwen4Manifest
    public var behaviour: Qwen4ArtifactBehaviour { manifest.behaviour }
    public let fileAccess: ModelFileAccess
    /// Whether this container resides on local, internal, non-removable storage
    /// (`volumeIsInternal && !volumeIsRemovable && volumeIsLocal`). Only such
    /// containers may use read-only file-backed `mmap` for pinned weights;
    /// removable/external storage always uses bounded `pread` (ADR 0001).
    public let isOnInternalNonRemovableStorage: Bool
    /// Whether bounded LRU caching is active for PLE n-gram pages (`<= 4 MiB`)
    /// and token embedding rows (`<= 1 MiB`).
    public let isPLECacheEnabled: Bool
    /// Host-heap bytes the PLE n-gram and embedding LRU caches allocate, index
    /// and allocator rounding included (`0` when ``isPLECacheEnabled`` is `false`).
    public let pleHostCacheBudgetBytes: Int
    public let reads = Qwen4ReadCounter()
    public let ngramGeometry: Qwen4NGramGeometry
    public let ngramTable: Qwen4NGramTable
    /// The head's tile header.
    public let headLayout: QuantizedTileContainer.Layout
    /// `[unit][projection]` tile headers of legacy v1 routed experts.
    public let expertLayouts: [String: [Qwen4ExpertProjection: QuantizedTileContainer.Layout]]
    /// `[unit]` co-located v2 routed-expert bundle headers (`EXPB`).
    public let expertBundles: [String: ExpertBundleContainer.Layout]
    /// The MTP units whose routed experts the container carries
    /// (A's `mtp00`); empty for B.
    public let mtpExpertUnits: [String]

    /// Every unit with routed experts, in the expert store's layer order:
    /// the decoder layers, then the MTP units.
    public var routedExpertUnits: [String] {
        (0..<config.numberOfLayers).map(Qwen4Manifest.layerUnit) + mtpExpertUnits
    }

    private let prefix: String
    private struct EmbeddingGeometry {
        let vocabulary: Int
        let bits: Int
        let groupSize: Int
        let scalesDType: String
        let biasesDType: String
        let files: [String]
        let offsets: [UInt64]
        let rowBytes: [Int]
        var totalRowBytes: Int { rowBytes[0] + rowBytes[1] + rowBytes[2] }
    }
    private let embeddingGeometry: EmbeddingGeometry
    private let embeddingLock = NSLock()
    private var embeddingDescriptors: [String: Int32]
    private let embeddingRowCache: ByteBlockLRUCache<Int>

    /// Whether `directory` is confirmed to live on a local, internal,
    /// non-removable volume (ADR 0001 / Spec 4.5).
    public static func isInternalNonRemovableStorage(_ directory: URL) -> Bool {
        CleanFileMapping.isInternalNonRemovableStorage(directory)
    }

    /// A container on a filesystem path.
    public convenience init(
        directory: URL,
        enablePLECache: Bool = true
    ) throws {
        let root = directory.standardizedFileURL.path
        try self.init(
            config: try Data(contentsOf: directory.appendingPathComponent("config.json")),
            manifest: try Data(contentsOf: directory.appendingPathComponent("manifest.json")),
            fileAccess: .filesystem, referencePrefix: root.hasSuffix("/") ? root : root + "/",
            storageDirectory: directory, enablePLECache: enablePLECache)
    }

    /// - Parameters:
    ///   - referencePrefix: prepended to every manifest path to make the
    ///     reference `fileAccess` opens (a directory with its slash for the
    ///     filesystem; empty for a rooted opener that takes relative paths).
    ///   - storageDirectory: the container's on-disk directory when known,
    ///     used to verify local internal non-removable storage before allowing
    ///     clean file-backed `mmap` of pinned tensors.
    ///   - enablePLECache: enables the bounded `4 MiB` n-gram page LRU cache
    ///     and `1 MiB` embedding row LRU cache (default `true`).
    public init(
        config configData: Data, manifest manifestData: Data, fileAccess: ModelFileAccess,
        referencePrefix: String, storageDirectory: URL? = nil,
        enablePLECache: Bool = true
    ) throws {
        let config = try Qwen4Config(json: configData)
        let manifest = try Qwen4Manifest(json: manifestData)
        try manifest.validate(against: config)
        guard manifest.containerFormatVersion != Qwen4Manifest.ggufFormatVersion,
            config.layout != .gguf
        else {
            throw Qwen4Error.artifact(
                "format_version \(manifest.containerFormatVersion) (\(manifest.layout.rawValue)) "
                    + "containers must be opened with Qwen4GGMLContainer")
        }
        self.config = config
        self.manifest = manifest
        self.fileAccess = fileAccess
        self.isOnInternalNonRemovableStorage =
            storageDirectory.map(Self.isInternalNonRemovableStorage) ?? false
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
        var bundles = [String: ExpertBundleContainer.Layout]()
        for layer in 0..<config.numberOfLayers {
            let unit = Qwen4Manifest.layerUnit(layer)
            if let bundleFile = manifest.bundleFile(unit: unit) {
                let layout = try Self.openBundle(
                    bundleFile, fileAccess: fileAccess, prefix: referencePrefix)
                guard layout.expertCount == config.routedExpertCount else {
                    throw Qwen4Error.artifact(
                        "\(bundleFile.path) holds \(layout.expertCount) experts; the model has "
                            + "\(config.routedExpertCount)")
                }
                bundles[unit] = layout
            } else {
                var layouts = [Qwen4ExpertProjection: QuantizedTileContainer.Layout]()
                for projection in Qwen4ExpertProjection.allCases {
                    let file = try manifest.tileFile(unit: unit, kind: projection.rawValue)
                    let layout = try Self.openTiles(
                        file, fileAccess: fileAccess, prefix: referencePrefix)
                    guard layout.tileCount == config.routedExpertCount else {
                        throw Qwen4Error.artifact(
                            "\(file.path) holds \(layout.tileCount) experts; the model has "
                                + "\(config.routedExpertCount)")
                    }
                    layouts[projection] = layout
                }
                experts[unit] = layouts
            }
        }
        // The MTP head's routed experts (A's `mtp00`), when the container
        // carries their bundle or tiles: the expert store's layer after the last.
        var mtp = [String]()
        for unit in manifest.mtpUnits {
            if let bundleFile = manifest.bundleFile(unit: unit) {
                let layout = try Self.openBundle(
                    bundleFile, fileAccess: fileAccess, prefix: referencePrefix)
                guard layout.expertCount == config.routedExpertCount else {
                    throw Qwen4Error.artifact(
                        "\(bundleFile.path) holds \(layout.expertCount) experts; the model has "
                            + "\(config.routedExpertCount)")
                }
                bundles[unit] = layout
                mtp.append(unit)
            } else if manifest.files.keys.contains(where: {
                $0.hasPrefix(unit + "/") && $0.hasSuffix(".tile")
            }) {
                var layouts = [Qwen4ExpertProjection: QuantizedTileContainer.Layout]()
                for projection in Qwen4ExpertProjection.allCases {
                    let file = try manifest.tileFile(unit: unit, kind: projection.rawValue)
                    let layout = try Self.openTiles(
                        file, fileAccess: fileAccess, prefix: referencePrefix)
                    guard layout.tileCount == config.routedExpertCount else {
                        throw Qwen4Error.artifact(
                            "\(file.path) holds \(layout.tileCount) experts; the model has "
                                + "\(config.routedExpertCount)")
                    }
                    layouts[projection] = layout
                }
                experts[unit] = layouts
                mtp.append(unit)
            }
        }
        expertLayouts = experts
        expertBundles = bundles
        mtpExpertUnits = mtp

        let pages = try manifest.rowPageFile()
        // Through `fileAccess`, like every other file: a rooted opener beneath
        // a verified artifact is the only way a sandboxed product reaches it.
        ngramTable = try Qwen4NGramTable(
            descriptor: try fileAccess.open(referencePrefix + pages.path), path: pages.path,
            enableCache: enablePLECache,
            maxCacheBytes: Self.maxEngramCacheBytes,
            maxCachePages: Self.maxEngramCachePages)
        guard ngramTable.layout.tableRows == manifest.ngram.tableRows,
            ngramTable.layout.rowValues == manifest.ngram.rowValues,
            ngramTable.layout.bits == manifest.ngram.bits,
            ngramTable.layout.groupSize == manifest.ngram.groupSize
        else {
            throw Qwen4Error.artifact("\(pages.path)'s header is not the manifest's n-gram geometry")
        }

        let embParts = try manifest.module(config.layout.textPrefix + "embed_tokens")
        guard let embQuant = embParts.weight.quantization else {
            throw Qwen4Error.artifact("the embedding is not quantised")
        }
        let embVocab = embParts.weight.shape[0]
        guard embVocab > 0 else {
            throw Qwen4Error.artifact("the embedding has no rows")
        }
        var embFiles = [String]()
        var embOffsets = [UInt64]()
        for tensor in [embParts.weight, embParts.scales, embParts.biases] {
            guard case .stream(let file, let offset) = tensor.placement else {
                throw Qwen4Error.artifact("\(tensor.name) is not in a deterministic stream")
            }
            embFiles.append(file)
            embOffsets.append(offset)
        }
        let embRowBytes = [
            embParts.weight.bytes / embVocab,
            embParts.scales.bytes / embVocab,
            embParts.biases.bytes / embVocab,
        ]
        let embGeom = EmbeddingGeometry(
            vocabulary: embVocab, bits: embQuant.bits, groupSize: embQuant.groupSize,
            scalesDType: embParts.scales.dtype, biasesDType: embParts.biases.dtype,
            files: embFiles, offsets: embOffsets, rowBytes: embRowBytes)
        var openedEmbFDs = [String: Int32]()
        do {
            for file in Set(embFiles).sorted() {
                openedEmbFDs[file] = try fileAccess.open(referencePrefix + file)
            }
        } catch {
            for fd in openedEmbFDs.values where fd >= 0 { _ = Darwin.close(fd) }
            throw error
        }
        let embCacheCapacity = enablePLECache
            ? Swift.min(
                Self.maxEmbeddingCacheRows,
                Self.maxEmbeddingCacheBytes / Swift.max(1, embGeom.totalRowBytes))
            : 0
        self.isPLECacheEnabled = enablePLECache
        self.embeddingGeometry = embGeom
        self.embeddingDescriptors = openedEmbFDs
        self.embeddingRowCache = ByteBlockLRUCache<Int>(
            capacity: embCacheCapacity, blockBytes: embGeom.totalRowBytes)
        self.pleHostCacheBudgetBytes =
            ngramTable.cacheBudgetBytes
            + ByteBlockLRUCache<Int>.allocatedBytes(
                capacity: embCacheCapacity, blockBytes: embGeom.totalRowBytes)
    }

    deinit {
        embeddingLock.lock()
        let fds = embeddingDescriptors
        embeddingDescriptors = [:]
        embeddingLock.unlock()
        for fd in fds.values where fd >= 0 {
            _ = Darwin.close(fd)
        }
    }

    /// Current live entry counts and byte footprints of the bounded PLE n-gram
    /// and embedding LRU caches (for tests and diagnostics).
    internal var pleCacheStats: (
        engramPages: Int, engramBytes: Int, engramCapacity: Int,
        embeddingRows: Int, embeddingBytes: Int, embeddingCapacity: Int
    ) {
        let eg = ngramTable.cacheStats
        let emb = embeddingLock.withLock {
            (embeddingRowCache.count, embeddingRowCache.residentBytes, embeddingRowCache.capacity)
        }
        return (eg.pages, eg.bytes, eg.capacity, emb.0, emb.1, emb.2)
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

    /// A co-located expert bundle header (`EXPB`), held to the manifest and to
    /// affine bfloat16 geometry across all three projections.
    private static func openBundle(
        _ file: Qwen4Manifest.File, fileAccess: ModelFileAccess, prefix: String
    ) throws -> ExpertBundleContainer.Layout {
        guard let stated = file.bundle else {
            throw Qwen4Error.artifact("\(file.path) is not an expert bundle file")
        }
        let layout = try fileAccess.withDescriptor(prefix + file.path) { descriptor in
            try ExpertBundleContainer.open(fileDescriptor: descriptor, path: file.path)
        }
        guard layout.expertCount == stated.experts,
            layout.bundlePayloadBytes == stated.bundlePayloadBytes,
            layout.bundleStride == stated.bundleStride,
            layout.firstBundleOffset == stated.firstBundleOffset
        else {
            throw Qwen4Error.artifact(
                "\(file.path)'s EXPB header layout does not match the manifest")
        }
        for slot in ExpertBundleContainer.ProjectionSlot.allCases {
            let actual = layout.projection(slot)
            guard let expected = stated.projections[slot.name] else {
                throw Qwen4Error.artifact("\(file.path): manifest misses projection \(slot.name)")
            }
            let g = actual.geometry
            guard g.quantMode == .affine, g.scaleDType == .bfloat16,
                g.rows == expected.rows, g.cols == expected.cols,
                g.bits == expected.bits, g.groupSize == expected.groupSize,
                actual.offsetInBundle == expected.offsetInBundle,
                actual.packedBytes == expected.packedBytes,
                actual.scaleBytes == expected.scaleBytes,
                actual.biasBytes == expected.biasBytes
            else {
                throw Qwen4Error.artifact(
                    "\(file.path)'s \(slot.name) projection header does not match the manifest")
            }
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

    /// ``readTensors(_:category:)``, with each allocation collected into
    /// `regions`, so a model can keep what it holds in memory. The
    /// allocations are resident ones (``Qwen4HostAllocation``) when `resident`
    /// says so, and by default when they are collected.
    func readTensors(
        _ names: [String], category: Qwen4ReadCounter.Category, regions: Qwen4RegionCollector?,
        resident: Bool? = nil
    ) throws -> [String: MLXArray] {
        try adoptTensors(
            try readTensorBytes(names, category: category, resident: resident ?? (regions != nil)),
            regions: regions)
    }

    /// `segments` of the file open as `descriptor`, mapped clean and read-only
    /// back to back (``Qwen4CleanMapping``) and adopted without a copy as one
    /// array of `shape` and `dtype`, its mapping collected into `regions`;
    /// nil when the segments are not whole pages, the system refuses the
    /// mapping, or MLX declines to adopt it (nothing stays mapped then).
    /// Throws when a segment runs past the end of its file.
    static func adoptCleanMapping(
        descriptor: Int32, segments: [Qwen4CleanMapping.Segment], shape: [Int], dtype: DType,
        regions: Qwen4RegionCollector?
    ) throws -> MLXArray? {
        let bytes = segments.reduce(0) { $0 + $1.bytes }
        guard bytes == shape.reduce(dtype.size, *),
            let mapped = try Qwen4CleanMapping.map(descriptor: descriptor, segments: segments)
        else { return nil }
        let region = Qwen4LockableRegion(
            pointer: mapped.pointer, byteCount: mapped.byteCount, kind: regions?.kind ?? "mapped",
            release: { pointer, count in Qwen4CleanMapping.unmap(pointer, byteCount: count) })
        let array = MLXArray(
            rawPointer: mapped.pointer, shape, dtype: dtype, finalizer: { region.free() })
        // MLX copies a pointer Metal will not wrap and runs the finalizer at
        // once, unmapping it.
        guard !region.isFreed else { return nil }
        regions?.add(region)
        return array
    }

    /// Reads resident stream tensors, using clean read-only file-backed `mmap`
    /// (`PROT_READ, MAP_SHARED`) for 16 KiB-aligned whole-page tensors when
    /// `mapsCleanFiles` is true and the container is confirmed on local,
    /// internal, non-removable storage. Any tensor that is not page-aligned,
    /// not whole-page, or declined for zero-copy adoption by MLX falls back to
    /// bounded `pread` into a resident allocation. Returns the adopted arrays
    /// and the total bytes zero-copy mapped.
    func readTensorsWithMappingStats(
        _ names: [String], category: Qwen4ReadCounter.Category, regions: Qwen4RegionCollector?,
        resident: Bool? = nil, mapsCleanFiles: Bool
    ) throws -> (arrays: [String: MLXArray], mappedBytes: Int) {
        let isResident = resident ?? (regions != nil)
        guard mapsCleanFiles, isOnInternalNonRemovableStorage, isResident else {
            return (
                try readTensors(names, category: category, regions: regions, resident: isResident),
                0
            )
        }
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
        var result = [String: MLXArray]()
        result.reserveCapacity(names.count)
        var mappedBytes = 0
        for file in byFile.keys.sorted() {
            try fileAccess.withDescriptor(reference(file)) { descriptor in
                for tensor in byFile[file]!.sorted(by: { $0.name < $1.name }) {
                    guard case .stream(_, let offset) = tensor.placement else { continue }
                    let dtype = try Self.dtype(tensor)
                    if let array = try Self.adoptCleanMapping(
                        descriptor: descriptor,
                        segments: [Qwen4CleanMapping.Segment(offset: offset, bytes: tensor.bytes)],
                        shape: tensor.shape, dtype: dtype, regions: regions)
                    {
                        mappedBytes += tensor.bytes
                        result[tensor.name] = array
                        continue
                    }
                    // Not whole pages, refused, or MLX declined zero-copy
                    // adoption: bounded `pread`.
                    let buffer = try Self.read(
                        descriptor: descriptor, path: file, offset: offset, bytes: tensor.bytes,
                        reads: counter, category: category, resident: isResident)
                    let byteCount = Self.allocationBytes(tensor.bytes)
                    let finalizer: () -> Void
                    if let regions {
                        let region = regions.add(buffer, byteCount: byteCount, resident: isResident)
                        finalizer = { region.free() }
                    } else {
                        finalizer = {
                            Qwen4HostAllocation.free(
                                buffer, byteCount: byteCount, resident: isResident)
                        }
                    }
                    result[tensor.name] = MLXArray(
                        rawPointer: buffer, tensor.shape, dtype: dtype, finalizer: finalizer)
                }
            }
        }
        reads.record(counter.snapshot)
        return (result, mappedBytes)
    }

    /// The bytes ``readTensors(_:category:)`` reads, not yet arrays: what a
    /// read-ahead thread does, which touches no MLX. The reads are charged to
    /// the container's counter when the bytes are adopted
    /// (``adoptTensors(_:)``), so a pass is charged what it uses.
    public func readTensorBytes(
        _ names: [String], category: Qwen4ReadCounter.Category, uncached: Bool = false
    ) throws -> Qwen4ReadBytes {
        try readTensorBytes(names, category: category, uncached: uncached, resident: false)
    }

    /// ``readTensorBytes(_:category:uncached:)``, into resident allocations
    /// (``Qwen4HostAllocation``) when `resident`.
    func readTensorBytes(
        _ names: [String], category: Qwen4ReadCounter.Category, uncached: Bool = false,
        resident: Bool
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
                            reads: counter, category: category, resident: resident)
                        allocations.append((buffer, tensor))
                        total += tensor.bytes
                    }
                }
            }
        } catch {
            for allocation in allocations {
                Qwen4HostAllocation.free(
                    allocation.pointer, byteCount: Self.allocationBytes(allocation.tensor!.bytes),
                    resident: resident)
            }
            throw error
        }
        return Qwen4ReadBytes(
            allocations: allocations, headWindow: nil, reads: counter.snapshot, byteCount: total,
            resident: resident)
    }

    /// Arrays of tensor bytes (``readTensorBytes(_:category:)``), each
    /// adopting its allocation, with the reads charged to ``reads``.
    public func adoptTensors(_ bytes: Qwen4ReadBytes) throws -> [String: MLXArray] {
        try adoptTensors(bytes, regions: nil)
    }

    /// ``adoptTensors(_:)``, each allocation collected into `regions` when
    /// given; the array's finalizer then frees it through its region.
    func adoptTensors(
        _ bytes: Qwen4ReadBytes, regions: Qwen4RegionCollector?
    ) throws -> [String: MLXArray] {
        guard bytes.headWindow == nil else {
            throw Qwen4Error.operatorInput("a head window is not tensors")
        }
        var result = [String: MLXArray]()
        let resident = bytes.resident
        for (buffer, tensor) in try bytes.adopt() {
            let tensor = tensor!
            let byteCount = Self.allocationBytes(tensor.bytes)
            let finalizer: () -> Void
            if let regions {
                let region = regions.add(buffer, byteCount: byteCount, resident: resident)
                finalizer = { region.free() }
            } else {
                finalizer = {
                    Qwen4HostAllocation.free(buffer, byteCount: byteCount, resident: resident)
                }
            }
            result[tensor.name] = MLXArray(
                rawPointer: buffer, tensor.shape, dtype: try Self.dtype(tensor),
                finalizer: finalizer)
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

    /// Whether `modules` can be read into one row-concatenated `AffineWeights`
    /// whose `quantizedMatmul` matches each constituent projection row for row
    /// (``Qwen4Manifest/canMergeAffineModules(_:within:)``).
    func canMergeAffineModules(_ modules: [String], within allowedNames: Set<String>) -> Bool {
        manifest.canMergeAffineModules(modules, within: allowedNames)
    }

    /// The pieces of each of a merged affine module's three arrays (packed,
    /// scales, biases): the constituents' pieces of that part in order, and
    /// the one file they lie in; nil for a part whose pieces are not all in
    /// one stream file.
    func mergedAffineSegments(
        _ modules: [String]
    ) throws -> [(file: String, segments: [Qwen4CleanMapping.Segment])?] {
        let partsList = try modules.map { try manifest.module($0) }
        return Self.affineParts.map { part in
            var file: String?
            var segments = [Qwen4CleanMapping.Segment]()
            for parts in partsList {
                guard case .stream(let f, let offset) = part(parts).placement,
                    file == nil || file == f
                else { return nil }
                file = f
                segments.append(
                    Qwen4CleanMapping.Segment(offset: offset, bytes: part(parts).bytes))
            }
            return file.map { ($0, segments) }
        }
    }

    /// An affine module's packed values, scales and biases, in that order.
    static let affineParts:
        [(
            (weight: Qwen4Manifest.Tensor, scales: Qwen4Manifest.Tensor, biases: Qwen4Manifest.Tensor)
        ) -> Qwen4Manifest.Tensor] = [{ $0.weight }, { $0.scales }, { $0.biases }]

    /// Bytes ``readMergedAffine(_:category:regions:resident:mapsCleanFiles:)``
    /// maps clean of `modules` on internal storage: each of the packed,
    /// scales and biases arrays whose pieces all lie whole pages in one file.
    func mergedAffineMappableBytes(_ modules: [String], pageSize: Int) throws -> Int {
        try mergedAffineSegments(modules).reduce(0) { total, part in
            guard let part, Qwen4CleanMapping.stitchable(part.segments, pageSize: pageSize) else {
                return total
            }
            return total + part.segments.reduce(0) { $0 + $1.bytes }
        }
    }

    /// Reads compatible stream affine modules into three contiguous arrays
    /// (`packed`, `scales`, `biases`), returning one merged `AffineWeights`
    /// plus zero-copy row slices for each constituent module. No duplicate
    /// weight memory is retained.
    ///
    /// With `mapsCleanFiles`, on internal non-removable storage and for a
    /// resident read, an array whose constituents' pieces all lie whole pages
    /// in one file is not read but stitched from them as a clean read-only
    /// mapping (``Qwen4CleanMapping``): the same bytes in the same order. The
    /// others are read into an allocation of their own, as before. Returns
    /// the bytes mapped.
    func readMergedAffine(
        _ modules: [String], category: Qwen4ReadCounter.Category,
        regions: Qwen4RegionCollector?, resident: Bool? = nil, mapsCleanFiles: Bool = false
    ) throws -> (
        merged: AffineWeights, slices: [AffineWeights], tensorNames: [String], bytes: Int,
        mappedBytes: Int
    ) {
        let isResident = resident ?? (regions != nil)
        let partsList = try modules.map { try manifest.module($0) }
        guard let first = partsList.first, let quantization = first.weight.quantization else {
            throw Qwen4Error.artifact("merged affine read requires at least one quantised module")
        }
        let dtypes = [
            try Self.dtype(first.weight), try Self.dtype(first.scales), try Self.dtype(first.biases),
        ]
        let columns = [first.weight.shape[1], first.scales.shape[1], first.biases.shape[1]]

        var totalRows = 0
        var rowRanges = [Range<Int>]()
        var tensorNames = [String]()
        tensorNames.reserveCapacity(partsList.count * 3)
        for parts in partsList {
            guard case .stream = parts.weight.placement, case .stream = parts.scales.placement,
                case .stream = parts.biases.placement
            else {
                throw Qwen4Error.artifact("\(parts.weight.name) is not in a deterministic stream")
            }
            let rows = parts.weight.shape[0]
            rowRanges.append(totalRows..<(totalRows + rows))
            totalRows += rows
            tensorNames.append(parts.weight.name)
            tensorNames.append(parts.scales.name)
            tensorNames.append(parts.biases.name)
        }
        let maps = mapsCleanFiles && isOnInternalNonRemovableStorage && isResident
        let pieces = try mergedAffineSegments(modules)

        let started = MonotonicClock.now()
        var readCount = 0
        var readBytes = 0
        var mappedBytes = 0
        var arrays = [MLXArray]()
        for (index, select) in Self.affineParts.enumerated() {
            let shape = [totalRows, columns[index]]
            if maps, let piece = pieces[index],
                let mapped = try fileAccess.withDescriptor(reference(piece.file), { descriptor in
                    try Self.adoptCleanMapping(
                        descriptor: descriptor, segments: piece.segments, shape: shape,
                        dtype: dtypes[index], regions: regions)
                })
            {
                mappedBytes += piece.segments.reduce(0) { $0 + $1.bytes }
                arrays.append(mapped)
                continue
            }
            let total = partsList.reduce(0) { $0 + select($1).bytes }
            let capacity = Self.allocationBytes(total)
            let pointer = try Qwen4HostAllocation.allocate(
                byteCount: capacity, alignment: QuantizedTileContainer.regionAlignment,
                resident: isResident)
            var byFile = [String: [(offset: UInt64, bytes: Int, destination: Int)]]()
            var position = 0
            for parts in partsList {
                let tensor = select(parts)
                guard case .stream(let file, let offset) = tensor.placement else { continue }
                byFile[file, default: []].append((offset, tensor.bytes, position))
                position += tensor.bytes
            }
            do {
                for file in byFile.keys.sorted() {
                    try fileAccess.withDescriptor(reference(file)) { descriptor in
                        for item in byFile[file]!.sorted(by: { $0.offset < $1.offset }) {
                            try Qwen4ExpertSlabPool.readExactly(
                                descriptor: descriptor, reference: file, offset: item.offset,
                                into: [
                                    UnsafeMutableRawBufferPointer(
                                        start: pointer + item.destination, count: item.bytes)
                                ])
                            readCount += 1
                        }
                    }
                }
            } catch {
                Qwen4HostAllocation.free(pointer, byteCount: capacity, resident: isResident)
                throw error
            }
            readBytes += total
            let region = regions?.add(pointer, byteCount: capacity, resident: isResident)
            arrays.append(
                MLXArray(
                    rawPointer: pointer, shape, dtype: dtypes[index],
                    finalizer: {
                        if let region { region.free() } else {
                            Qwen4HostAllocation.free(
                                pointer, byteCount: capacity, resident: isResident)
                        }
                    }))
        }
        if readCount > 0 {
            reads.record(
                category, bytes: readBytes, reads: readCount,
                seconds: MonotonicClock.seconds(since: started))
        }
        let merged = try AffineWeights(
            packed: arrays[0], scales: arrays[1], biases: arrays[2],
            groupSize: quantization.groupSize, bits: quantization.bits)
        let slices = try rowRanges.map { range in
            try AffineWeights(
                packed: arrays[0][range], scales: arrays[1][range], biases: arrays[2][range],
                groupSize: quantization.groupSize, bits: quantization.bits)
        }
        return (merged, slices, tensorNames, readBytes + mappedBytes, mappedBytes)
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

    /// The size of the allocation ``read(descriptor:path:offset:bytes:reads:category:)``
    /// makes for `bytes`: whole 16 KiB regions, at least one.
    static func allocationBytes(_ bytes: Int) -> Int {
        let alignment = QuantizedTileContainer.regionAlignment
        return Swift.max(alignment, (bytes + alignment - 1) / alignment * alignment)
    }

    /// `bytes` at `offset` into a new 16 KiB-aligned allocation the caller
    /// owns (of ``allocationBytes(_:)``, a mapping of its own when
    /// `resident`: ``Qwen4HostAllocation``); short reads and errors are
    /// refusals, never zeros.
    static func read(
        descriptor: Int32, path: String, offset: UInt64, bytes: Int, reads: Qwen4ReadCounter,
        category: Qwen4ReadCounter.Category, resident: Bool = false
    ) throws -> UnsafeMutableRawPointer {
        let alignment = QuantizedTileContainer.regionAlignment
        let capacity = allocationBytes(bytes)
        let buffer = try Qwen4HostAllocation.allocate(
            byteCount: capacity, alignment: alignment, resident: resident)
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
            Qwen4HostAllocation.free(buffer, byteCount: capacity, resident: resident)
            throw error
        }
        reads.record(
            category, bytes: bytes, seconds: MonotonicClock.seconds(since: started))
        return buffer
    }

    // MARK: - Embedding

    /// Reads the raw packed, scale, and bias bytes of `ids` from `embed_tokens`
    /// using the persistent file descriptor(s) and bounded `<= 1 MiB` LRU row
    /// cache, without wrapping intermediate rows in `MLXArray`s.
    func readRawEmbeddingRows(_ ids: [Int], requireBF16Scales: Bool = false) throws -> Qwen4RawAffineRows {
        let g = embeddingGeometry
        if requireBF16Scales {
            guard g.scalesDType == "BF16", g.biasesDType == "BF16" else {
                throw Qwen4Error.unsupportedArchitecture(
                    "native embedding: requires BF16 scales/biases, got \(g.scalesDType)/\(g.biasesDType)")
            }
        }
        for id in ids {
            guard (0..<g.vocabulary).contains(id) else {
                throw Qwen4Error.operatorInput("token \(id) is outside the \(g.vocabulary)-row embedding")
            }
        }
        let packedLen = g.rowBytes[0]
        let scalesLen = g.rowBytes[1]
        let biasesLen = g.rowBytes[2]
        let totalRowBytes = g.totalRowBytes
        let unique = Array(Set(ids)).sorted()
        var slotByID = [Int: Int](minimumCapacity: unique.count)
        for (slot, id) in unique.enumerated() { slotByID[id] = slot }

        var scratch = [UInt8](repeating: 0, count: unique.count * totalRowBytes)
        try scratch.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            var misses = [(id: Int, slot: Int)]()
            let fds: [String: Int32] = try embeddingLock.withLock {
                guard !embeddingDescriptors.isEmpty else {
                    throw Qwen4Error.artifact("embedding descriptor is closed")
                }
                for (slot, id) in unique.enumerated() {
                    let dst = base.advanced(by: slot * totalRowBytes)
                    if isPLECacheEnabled, embeddingRowCache.copyIfHit(key: id, into: dst) {
                        continue
                    }
                    misses.append((id: id, slot: slot))
                }
                return embeddingDescriptors
            }

            if !misses.isEmpty {
                let partOffsetsInRow = [0, packedLen, packedLen + scalesLen]
                let started = MonotonicClock.now()
                for part in 0..<3 {
                    let file = g.files[part]
                    guard let fd = fds[file], fd >= 0 else {
                        throw Qwen4Error.artifact("embedding descriptor for \(file) is closed")
                    }
                    let count = g.rowBytes[part]
                    let tensorOffset = g.offsets[part]
                    let inRowOff = partOffsetsInRow[part]
                    for item in misses {
                        let dst = base.advanced(by: item.slot * totalRowBytes + inRowOff)
                        let fileOffset = tensorOffset + UInt64(item.id * count)
                        var done = 0
                        while done < count {
                            let rc = pread(fd, dst + done, count - done, off_t(fileOffset) + off_t(done))
                            if rc < 0 {
                                if errno == EINTR { continue }
                                throw StorageCoreError.posix(operation: "pread", path: file, code: errno)
                            }
                            guard rc > 0 else {
                                throw StorageCoreError.shortTransfer(
                                    operation: "pread", path: file, offset: fileOffset + UInt64(done),
                                    expected: count - done, actual: 0)
                            }
                            done += rc
                        }
                    }
                }
                reads.record(
                    .embedding,
                    bytes: misses.count * totalRowBytes,
                    reads: misses.count * 3,
                    seconds: MonotonicClock.seconds(since: started))

                if isPLECacheEnabled {
                    embeddingLock.withLock {
                        for item in misses {
                            embeddingRowCache.insert(
                                key: item.id, from: base.advanced(by: item.slot * totalRowBytes))
                        }
                    }
                }
            }
        }

        var packed = [UInt8]()
        var scales = [UInt8]()
        var biases = [UInt8]()
        packed.reserveCapacity(ids.count * packedLen)
        scales.reserveCapacity(ids.count * scalesLen)
        biases.reserveCapacity(ids.count * biasesLen)
        for id in ids {
            let start = slotByID[id]! * totalRowBytes
            packed.append(contentsOf: scratch[start..<(start + packedLen)])
            let sStart = start + packedLen
            scales.append(contentsOf: scratch[sStart..<(sStart + scalesLen)])
            let bStart = sStart + scalesLen
            biases.append(contentsOf: scratch[bStart..<(bStart + biasesLen)])
        }
        return Qwen4RawAffineRows(
            packed: packed, scales: scales, biases: biases, rows: ids.count,
            values: config.hiddenSize, bits: g.bits, groupSize: g.groupSize)
    }

    /// The rows of `ids` of the 8-bit embedding table, three small reads a
    /// distinct cold token (served from the bounded `<= 1 MiB` LRU row cache
    /// when warm, design section 5.4), as an affine matrix `[ids, D]`.
    public func embeddingRows(_ ids: [Int]) throws -> AffineWeights {
        let raw = try readRawEmbeddingRows(ids, requireBF16Scales: false)
        return try Qwen4AffineRows.weights(
            packed: raw.packed, scales: raw.scales, biases: raw.biases, rows: raw.rows,
            values: raw.values, bits: raw.bits, groupSize: raw.groupSize)
    }

    // MARK: - Head

    /// Head tile `index` (512 output rows), one `pread` of the tile, its three
    /// sub-regions adopted as three arrays of one allocation.
    public func headTile(_ index: Int) throws -> AffineWeights {
        try headTile(index, regions: nil)
    }

    /// ``headTile(_:)``, its allocation collected into `regions` when given.
    func headTile(_ index: Int, regions: Qwen4RegionCollector?) throws -> AffineWeights {
        let file = try manifest.tileFile(unit: "global00", kind: "head")
        return try fileAccess.withDescriptor(reference(file.path)) { descriptor in
            try Self.tile(
                descriptor: descriptor, path: file.path, layout: headLayout, index: index,
                reads: reads, category: .head, regions: regions)
        }
    }

    /// Every head tile in one file open into three contiguous resident mappings
    /// (`packed`, `scales`, `biases`), adopted as one ``AffineWeights`` matrix
    /// so a pinned head multiplies in one `quantizedMatmul` instead of one per
    /// tile.
    public func pinnedHead() throws -> AffineWeights {
        try pinnedHead(regions: nil)
    }

    func pinnedHead(regions: Qwen4RegionCollector?) throws -> AffineWeights {
        try pinnedHead(regions: regions, mapsCleanFiles: false).weights
    }

    /// The pieces of the pinned head's three arrays (packed, scales, biases):
    /// each tile's sub-region of that part, in tile order, in the head file.
    func pinnedHeadSegments() throws -> (file: String, parts: [[Qwen4CleanMapping.Segment]]) {
        let layout = headLayout
        let g = layout.geometry
        guard let biasOffset = layout.biasOffsetInTile else {
            throw Qwen4Error.artifact("head tile file has no valid affine tiles")
        }
        let file = try manifest.tileFile(unit: "global00", kind: "head")
        let offsets = [0, layout.scaleOffsetInTile, biasOffset]
        let sizes = [g.packedBytes, g.scaleBytes, g.biasBytes]
        return (
            file.path,
            (0..<3).map { part in
                (0..<layout.tileCount).map {
                    Qwen4CleanMapping.Segment(
                        offset: layout.tileOffset($0) + UInt64(offsets[part]), bytes: sizes[part])
                }
            }
        )
    }

    /// Bytes ``pinnedHead(regions:mapsCleanFiles:)`` maps clean on internal
    /// storage: each of the three arrays whose tile sub-regions are whole
    /// pages.
    func pinnedHeadMappableBytes(pageSize: Int) throws -> Int {
        try pinnedHeadSegments().parts.reduce(0) { total, segments in
            guard Qwen4CleanMapping.stitchable(segments, pageSize: pageSize) else { return total }
            return total + segments.reduce(0) { $0 + $1.bytes }
        }
    }

    /// The whole head as one matrix: every tile's packed values, scales and
    /// biases in three contiguous arrays, so a pinned head multiplies in one
    /// `quantizedMatmul` instead of one per tile.
    ///
    /// With `mapsCleanFiles`, on internal non-removable storage, an array
    /// whose tile sub-regions are whole pages (A's 6-bit head: 48 pages of
    /// packed values, 2 of scales and 2 of biases a tile) is stitched from
    /// them as a clean read-only mapping (``Qwen4CleanMapping``), the same
    /// bytes in the same order; the others are read into a resident
    /// allocation of their own. Returns the bytes mapped.
    func pinnedHead(
        regions: Qwen4RegionCollector?, mapsCleanFiles: Bool
    ) throws -> (weights: AffineWeights, mappedBytes: Int) {
        let layout = headLayout
        let count = layout.tileCount
        let g = layout.geometry
        guard count > 0, layout.biasOffsetInTile != nil else {
            throw Qwen4Error.artifact("head tile file has no valid affine tiles")
        }
        let (path, pieces) = try pinnedHeadSegments()
        let words = g.cols * g.bits / 32
        let shapes = [
            [count * g.rows, words], [count * g.rows, g.cols / g.groupSize],
            [count * g.rows, g.cols / g.groupSize],
        ]
        let dtypes: [DType] = [.uint32, .bfloat16, .bfloat16]
        let maps = mapsCleanFiles && isOnInternalNonRemovableStorage
        let started = MonotonicClock.now()
        var readBytes = 0
        var readCount = 0
        var mappedBytes = 0
        var arrays = [MLXArray?](repeating: nil, count: 3)
        do {
            try fileAccess.withDescriptor(reference(path)) { descriptor in
                var unmapped = [Int]()
                for part in 0..<3 {
                    if maps,
                        let mapped = try Self.adoptCleanMapping(
                            descriptor: descriptor, segments: pieces[part], shape: shapes[part],
                            dtype: dtypes[part], regions: regions)
                    {
                        mappedBytes += pieces[part].reduce(0) { $0 + $1.bytes }
                        arrays[part] = mapped
                    } else {
                        unmapped.append(part)
                    }
                }
                guard !unmapped.isEmpty else { return }
                // The parts not mapped are read into resident allocations of
                // their own, tile by tile: one vectored read a tile when they
                // lie back to back in it, as the whole tile does.
                let strides = unmapped.map { pieces[$0][0].bytes }
                var pointers = [(pointer: UnsafeMutableRawPointer, capacity: Int)]()
                do {
                    for stride in strides {
                        let capacity = Self.allocationBytes(count * stride)
                        pointers.append(
                            (
                                try Qwen4HostAllocation.allocate(
                                    byteCount: capacity,
                                    alignment: QuantizedTileContainer.regionAlignment, resident: true),
                                capacity
                            ))
                    }
                    let adjacent = zip(unmapped, unmapped.dropFirst()).allSatisfy { a, b in
                        pieces[a][0].offset + UInt64(pieces[a][0].bytes) == pieces[b][0].offset
                    }
                    for index in 0..<count {
                        let buffers = zip(pointers, strides).map { target, stride in
                            UnsafeMutableRawBufferPointer(
                                start: target.pointer + index * stride, count: stride)
                        }
                        if adjacent {
                            try Qwen4ExpertSlabPool.readExactly(
                                descriptor: descriptor, reference: path,
                                offset: pieces[unmapped[0]][index].offset, into: buffers)
                            readCount += 1
                        } else {
                            for (part, buffer) in zip(unmapped, buffers) {
                                try Qwen4ExpertSlabPool.readExactly(
                                    descriptor: descriptor, reference: path,
                                    offset: pieces[part][index].offset, into: [buffer])
                                readCount += 1
                            }
                        }
                    }
                } catch {
                    for target in pointers {
                        Qwen4HostAllocation.free(
                            target.pointer, byteCount: target.capacity, resident: true)
                    }
                    throw error
                }
                for ((part, target), stride) in zip(zip(unmapped, pointers), strides) {
                    readBytes += count * stride
                    let pointer = target.pointer
                    let capacity = target.capacity
                    let region = regions?.add(pointer, byteCount: capacity, resident: true)
                    arrays[part] = MLXArray(
                        rawPointer: pointer, shapes[part], dtype: dtypes[part],
                        finalizer: {
                            if let region { region.free() } else {
                                Qwen4HostAllocation.free(pointer, byteCount: capacity, resident: true)
                            }
                        })
                }
            }
        } catch {
            // The arrays made so far own their memory; dropping them frees it.
            arrays.removeAll()
            throw error
        }
        if readCount > 0 {
            reads.record(
                .head, bytes: readBytes, reads: readCount,
                seconds: MonotonicClock.seconds(since: started))
        }
        guard let packed = arrays[0], let scales = arrays[1], let biases = arrays[2] else {
            throw Qwen4Error.artifact("the pinned head's arrays were not all made")
        }
        let weights = try AffineWeights(
            packed: packed, scales: scales, biases: biases, groupSize: g.groupSize, bits: g.bits)
        return (weights, mappedBytes)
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
        reads: Qwen4ReadCounter, category: Qwen4ReadCounter.Category,
        regions: Qwen4RegionCollector? = nil
    ) throws -> AffineWeights {
        guard (0..<layout.tileCount).contains(index) else {
            throw Qwen4Error.artifact("tile \(index) of \(path) is outside 0..<\(layout.tileCount)")
        }
        // A collected tile is a resident one: a mapping of its own.
        let buffer = try read(
            descriptor: descriptor, path: path, offset: layout.tileOffset(index),
            bytes: layout.tileStride, reads: reads, category: category, resident: regions != nil)
        let holder = Qwen4SharedAllocation(
            pointer: buffer, holds: 3,
            region: regions?.add(
                buffer, byteCount: allocationBytes(layout.tileStride), resident: true))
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
/// finalizer (MLX calls each exactly once, on any thread); through its
/// region when it has one, which unwires it first.
final class Qwen4SharedAllocation: @unchecked Sendable {
    private let lock = NSLock()
    private var pointer: UnsafeMutableRawPointer?
    private var holds: Int
    private let region: Qwen4LockableRegion?

    init(pointer: UnsafeMutableRawPointer, holds: Int, region: Qwen4LockableRegion? = nil) {
        self.pointer = pointer
        self.holds = holds
        self.region = region
    }

    func release() {
        lock.lock()
        holds -= 1
        let last = holds == 0 ? pointer : nil
        if holds == 0 { pointer = nil }
        lock.unlock()
        guard let last else { return }
        if let region { region.free() } else { last.deallocate() }
    }
}

extension Qwen4Manifest {
    /// Whether `modules` can be read into one row-concatenated `AffineWeights`
    /// whose `quantizedMatmul` matches each constituent projection row for row.
    public func canMergeAffineModules(_ modules: [String], within allowedNames: Set<String>) -> Bool {
        guard modules.count >= 2 else { return false }
        var expectedBits: Int?
        var expectedGroup: Int?
        var expectedPackedCols: Int?
        var expectedScaleCols: Int?
        var expectedWeightDType: String?
        var expectedScaleDType: String?
        var expectedBiasDType: String?
        for module in modules {
            guard let parts = try? self.module(module),
                let q = parts.weight.quantization,
                allowedNames.contains(parts.weight.name),
                allowedNames.contains(parts.scales.name),
                allowedNames.contains(parts.biases.name),
                parts.weight.shape.count == 2,
                parts.scales.shape.count == 2,
                parts.biases.shape.count == 2,
                parts.weight.shape[0] == parts.scales.shape[0],
                parts.weight.shape[0] == parts.biases.shape[0],
                parts.weight.shape[0] > 0,
                // Every constituent (and therefore the merged total) must be a
                // multiple of 8 so MLX stays on the `qmv_fast` kernel for both
                // unmerged and merged projections (bit-exact in float32 too).
                parts.weight.shape[0].isMultiple(of: 8),
                parts.scales.shape[1] == parts.biases.shape[1],
                case .stream = parts.weight.placement,
                case .stream = parts.scales.placement,
                case .stream = parts.biases.placement
            else { return false }
            if let bits = expectedBits {
                guard bits == q.bits, expectedGroup == q.groupSize,
                    expectedPackedCols == parts.weight.shape[1],
                    expectedScaleCols == parts.scales.shape[1],
                    expectedWeightDType == parts.weight.dtype,
                    expectedScaleDType == parts.scales.dtype,
                    expectedBiasDType == parts.biases.dtype
                else { return false }
            } else {
                expectedBits = q.bits
                expectedGroup = q.groupSize
                expectedPackedCols = parts.weight.shape[1]
                expectedScaleCols = parts.scales.shape[1]
                expectedWeightDType = parts.weight.dtype
                expectedScaleDType = parts.scales.dtype
                expectedBiasDType = parts.biases.dtype
            }
        }
        return true
    }
}

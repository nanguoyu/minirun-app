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
    public let config: Qwen4Config
    public let manifest: Qwen4Manifest
    public var behaviour: Qwen4ArtifactBehaviour { manifest.behaviour }
    public let fileAccess: ModelFileAccess
    /// Whether this container resides on local, internal, non-removable storage
    /// (`volumeIsInternal && !volumeIsRemovable && volumeIsLocal`). Only such
    /// containers may use read-only file-backed `mmap` for pinned weights;
    /// removable/external storage always uses bounded `pread` (ADR 0001).
    public let isOnInternalNonRemovableStorage: Bool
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

    /// Whether `directory` is confirmed to live on a local, internal,
    /// non-removable volume (ADR 0001 / Spec 4.5).
    public static func isInternalNonRemovableStorage(_ directory: URL) -> Bool {
        guard directory.isFileURL else { return false }
        guard
            let values = try? directory.resourceValues(forKeys: [
                .volumeIsInternalKey, .volumeIsRemovableKey, .volumeIsLocalKey,
            ])
        else { return false }
        return values.volumeIsInternal == true
            && values.volumeIsRemovable == false
            && values.volumeIsLocal == true
    }

    /// A container on a filesystem path.
    public convenience init(directory: URL) throws {
        let root = directory.standardizedFileURL.path
        try self.init(
            config: try Data(contentsOf: directory.appendingPathComponent("config.json")),
            manifest: try Data(contentsOf: directory.appendingPathComponent("manifest.json")),
            fileAccess: .filesystem, referencePrefix: root.hasSuffix("/") ? root : root + "/",
            storageDirectory: directory)
    }

    /// - Parameters:
    ///   - referencePrefix: prepended to every manifest path to make the
    ///     reference `fileAccess` opens (a directory with its slash for the
    ///     filesystem; empty for a rooted opener that takes relative paths).
    ///   - storageDirectory: the container's on-disk directory when known,
    ///     used to verify local internal non-removable storage before allowing
    ///     clean file-backed `mmap` of pinned tensors.
    public init(
        config configData: Data, manifest manifestData: Data, fileAccess: ModelFileAccess,
        referencePrefix: String, storageDirectory: URL? = nil
    ) throws {
        let config = try Qwen4Config(json: configData)
        let manifest = try Qwen4Manifest(json: manifestData)
        try manifest.validate(against: config)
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
        let page = Int(vm_page_size)
        let pageU64 = UInt64(page)
        let counter = Qwen4ReadCounter()
        var result = [String: MLXArray]()
        result.reserveCapacity(names.count)
        var mappedBytes = 0
        for file in byFile.keys.sorted() {
            try fileAccess.withDescriptor(reference(file)) { descriptor in
                for tensor in byFile[file]!.sorted(by: { $0.name < $1.name }) {
                    guard case .stream(_, let offset) = tensor.placement else { continue }
                    let dtype = try Self.dtype(tensor)
                    if page > 0, offset % pageU64 == 0, tensor.bytes >= page,
                        tensor.bytes % page == 0, let off = off_t(exactly: offset),
                        let mapped = mmap(nil, tensor.bytes, PROT_READ, MAP_SHARED, descriptor, off),
                        mapped != MAP_FAILED
                    {
                        let region = Qwen4LockableRegion(
                            pointer: mapped, byteCount: tensor.bytes,
                            kind: regions?.kind ?? "mapped",
                            release: { pointer, count in _ = munmap(pointer, count) })
                        let array = MLXArray(
                            rawPointer: mapped, tensor.shape, dtype: dtype,
                            finalizer: { region.free() })
                        if !region.isFreed {
                            regions?.add(region)
                            mappedBytes += tensor.bytes
                            result[tensor.name] = array
                            continue
                        }
                        // MLX declined zero-copy adoption and already ran `region.free()`
                        // (unmapping `mapped`); fall back to bounded `pread`.
                    }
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
    /// whose `quantizedMatmul` matches each constituent projection row for row.
    func canMergeAffineModules(_ modules: [String], within allowedNames: Set<String>) -> Bool {
        guard modules.count >= 2 else { return false }
        var expectedBits: Int?
        var expectedGroup: Int?
        var expectedPackedCols: Int?
        var expectedScaleCols: Int?
        var expectedWeightDType: String?
        var expectedScaleDType: String?
        var expectedBiasDType: String?
        for module in modules {
            guard let parts = try? manifest.module(module),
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

    /// Reads compatible stream affine modules directly into three contiguous
    /// allocations (`packed`, `scales`, `biases`), returning one merged
    /// `AffineWeights` plus zero-copy row slices for each constituent module.
    /// No duplicate weight memory is retained.
    func readMergedAffine(
        _ modules: [String], category: Qwen4ReadCounter.Category,
        regions: Qwen4RegionCollector?, resident: Bool? = nil
    ) throws -> (
        merged: AffineWeights, slices: [AffineWeights], tensorNames: [String], bytes: Int
    ) {
        let isResident = resident ?? (regions != nil)
        let partsList = try modules.map { try manifest.module($0) }
        guard let first = partsList.first, let quantization = first.weight.quantization else {
            throw Qwen4Error.artifact("merged affine read requires at least one quantised module")
        }
        let weightDType = try Self.dtype(first.weight)
        let scaleDType = try Self.dtype(first.scales)
        let biasDType = try Self.dtype(first.biases)
        let packedCols = first.weight.shape[1]
        let scaleCols = first.scales.shape[1]

        var totalRows = 0
        var totalPackedBytes = 0
        var totalScaleBytes = 0
        var totalBiasBytes = 0
        var rowRanges = [Range<Int>]()
        var tensorNames = [String]()
        tensorNames.reserveCapacity(partsList.count * 3)
        for parts in partsList {
            let rows = parts.weight.shape[0]
            rowRanges.append(totalRows..<(totalRows + rows))
            totalRows += rows
            totalPackedBytes += parts.weight.bytes
            totalScaleBytes += parts.scales.bytes
            totalBiasBytes += parts.biases.bytes
            tensorNames.append(parts.weight.name)
            tensorNames.append(parts.scales.name)
            tensorNames.append(parts.biases.name)
        }

        let alignment = QuantizedTileContainer.regionAlignment
        let packedCap = Self.allocationBytes(totalPackedBytes)
        let scaleCap = Self.allocationBytes(totalScaleBytes)
        let biasCap = Self.allocationBytes(totalBiasBytes)
        let packedPtr = try Qwen4HostAllocation.allocate(
            byteCount: packedCap, alignment: alignment, resident: isResident)
        let scalesPtr: UnsafeMutableRawPointer
        do {
            scalesPtr = try Qwen4HostAllocation.allocate(
                byteCount: scaleCap, alignment: alignment, resident: isResident)
        } catch {
            Qwen4HostAllocation.free(packedPtr, byteCount: packedCap, resident: isResident)
            throw error
        }
        let biasesPtr: UnsafeMutableRawPointer
        do {
            biasesPtr = try Qwen4HostAllocation.allocate(
                byteCount: biasCap, alignment: alignment, resident: isResident)
        } catch {
            Qwen4HostAllocation.free(scalesPtr, byteCount: scaleCap, resident: isResident)
            Qwen4HostAllocation.free(packedPtr, byteCount: packedCap, resident: isResident)
            throw error
        }

        struct PendingRead {
            let offset: UInt64
            let bytes: Int
            let destination: UnsafeMutableRawPointer
        }
        var byFile = [String: [PendingRead]]()
        var packedOffset = 0
        var scaleOffset = 0
        var biasOffset = 0
        for parts in partsList {
            guard case .stream(let wf, let wo) = parts.weight.placement,
                case .stream(let sf, let so) = parts.scales.placement,
                case .stream(let bf, let bo) = parts.biases.placement
            else {
                Qwen4HostAllocation.free(biasesPtr, byteCount: biasCap, resident: isResident)
                Qwen4HostAllocation.free(scalesPtr, byteCount: scaleCap, resident: isResident)
                Qwen4HostAllocation.free(packedPtr, byteCount: packedCap, resident: isResident)
                throw Qwen4Error.artifact("\(parts.weight.name) is not in a deterministic stream")
            }
            byFile[wf, default: []].append(
                PendingRead(offset: wo, bytes: parts.weight.bytes, destination: packedPtr + packedOffset))
            byFile[sf, default: []].append(
                PendingRead(offset: so, bytes: parts.scales.bytes, destination: scalesPtr + scaleOffset))
            byFile[bf, default: []].append(
                PendingRead(offset: bo, bytes: parts.biases.bytes, destination: biasesPtr + biasOffset))
            packedOffset += parts.weight.bytes
            scaleOffset += parts.scales.bytes
            biasOffset += parts.biases.bytes
        }

        let started = MonotonicClock.now()
        var readCount = 0
        do {
            for file in byFile.keys.sorted() {
                try fileAccess.withDescriptor(reference(file)) { descriptor in
                    for item in byFile[file]!.sorted(by: { $0.offset < $1.offset }) {
                        let dst = UnsafeMutableRawBufferPointer(
                            start: item.destination, count: item.bytes)
                        try Qwen4ExpertSlabPool.readExactly(
                            descriptor: descriptor, reference: file, offset: item.offset, into: [dst])
                        readCount += 1
                    }
                }
            }
        } catch {
            Qwen4HostAllocation.free(biasesPtr, byteCount: biasCap, resident: isResident)
            Qwen4HostAllocation.free(scalesPtr, byteCount: scaleCap, resident: isResident)
            Qwen4HostAllocation.free(packedPtr, byteCount: packedCap, resident: isResident)
            throw error
        }
        let totalBytes = totalPackedBytes + totalScaleBytes + totalBiasBytes
        reads.record(
            category, bytes: totalBytes, reads: readCount,
            seconds: MonotonicClock.seconds(since: started))

        let pRegion = regions?.add(packedPtr, byteCount: packedCap, resident: isResident)
        let sRegion = regions?.add(scalesPtr, byteCount: scaleCap, resident: isResident)
        let bRegion = regions?.add(biasesPtr, byteCount: biasCap, resident: isResident)
        let packedArray = MLXArray(
            rawPointer: packedPtr, [totalRows, packedCols], dtype: weightDType,
            finalizer: {
                if let pRegion { pRegion.free() } else {
                    Qwen4HostAllocation.free(packedPtr, byteCount: packedCap, resident: isResident)
                }
            })
        let scalesArray = MLXArray(
            rawPointer: scalesPtr, [totalRows, scaleCols], dtype: scaleDType,
            finalizer: {
                if let sRegion { sRegion.free() } else {
                    Qwen4HostAllocation.free(scalesPtr, byteCount: scaleCap, resident: isResident)
                }
            })
        let biasesArray = MLXArray(
            rawPointer: biasesPtr, [totalRows, scaleCols], dtype: biasDType,
            finalizer: {
                if let bRegion { bRegion.free() } else {
                    Qwen4HostAllocation.free(biasesPtr, byteCount: biasCap, resident: isResident)
                }
            })
        let merged = try AffineWeights(
            packed: packedArray, scales: scalesArray, biases: biasesArray,
            groupSize: quantization.groupSize, bits: quantization.bits)
        let slices = try rowRanges.map { range in
            try AffineWeights(
                packed: packedArray[range], scales: scalesArray[range], biases: biasesArray[range],
                groupSize: quantization.groupSize, bits: quantization.bits)
        }
        return (merged, slices, tensorNames, totalBytes)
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
        let layout = headLayout
        let count = layout.tileCount
        let g = layout.geometry
        guard count > 0, let biasOffset = layout.biasOffsetInTile else {
            throw Qwen4Error.artifact("head tile file has no valid affine tiles")
        }
        let packedStride = g.packedBytes
        let scaleStride = g.scaleBytes
        let biasStride = g.biasBytes
        let packedCap = Self.allocationBytes(count * packedStride)
        let scaleCap = Self.allocationBytes(count * scaleStride)
        let biasCap = Self.allocationBytes(count * biasStride)
        let alignment = QuantizedTileContainer.regionAlignment
        let packed = try Qwen4HostAllocation.allocate(
            byteCount: packedCap, alignment: alignment, resident: true)
        let scales: UnsafeMutableRawPointer
        do {
            scales = try Qwen4HostAllocation.allocate(
                byteCount: scaleCap, alignment: alignment, resident: true)
        } catch {
            Qwen4HostAllocation.free(packed, byteCount: packedCap, resident: true)
            throw error
        }
        let biases: UnsafeMutableRawPointer
        do {
            biases = try Qwen4HostAllocation.allocate(
                byteCount: biasCap, alignment: alignment, resident: true)
        } catch {
            Qwen4HostAllocation.free(scales, byteCount: scaleCap, resident: true)
            Qwen4HostAllocation.free(packed, byteCount: packedCap, resident: true)
            throw error
        }
        let file = try manifest.tileFile(unit: "global00", kind: "head")
        let contiguousSubregions =
            layout.scaleOffsetInTile == packedStride
            && biasOffset == packedStride + scaleStride
        let started = MonotonicClock.now()
        do {
            try fileAccess.withDescriptor(reference(file.path)) { descriptor in
                for index in 0..<count {
                    let tileOffset = layout.tileOffset(index)
                    let pBuf = UnsafeMutableRawBufferPointer(
                        start: packed + index * packedStride, count: packedStride)
                    let sBuf = UnsafeMutableRawBufferPointer(
                        start: scales + index * scaleStride, count: scaleStride)
                    let bBuf = UnsafeMutableRawBufferPointer(
                        start: biases + index * biasStride, count: biasStride)
                    if contiguousSubregions {
                        try Qwen4ExpertSlabPool.readExactly(
                            descriptor: descriptor, reference: file.path, offset: tileOffset,
                            into: [pBuf, sBuf, bBuf])
                    } else {
                        try Qwen4ExpertSlabPool.readExactly(
                            descriptor: descriptor, reference: file.path, offset: tileOffset,
                            into: [pBuf])
                        try Qwen4ExpertSlabPool.readExactly(
                            descriptor: descriptor, reference: file.path,
                            offset: tileOffset + UInt64(layout.scaleOffsetInTile), into: [sBuf])
                        try Qwen4ExpertSlabPool.readExactly(
                            descriptor: descriptor, reference: file.path,
                            offset: tileOffset + UInt64(biasOffset), into: [bBuf])
                    }
                }
            }
        } catch {
            Qwen4HostAllocation.free(biases, byteCount: biasCap, resident: true)
            Qwen4HostAllocation.free(scales, byteCount: scaleCap, resident: true)
            Qwen4HostAllocation.free(packed, byteCount: packedCap, resident: true)
            throw error
        }
        reads.record(
            .head, bytes: count * (packedStride + scaleStride + biasStride), reads: count,
            seconds: MonotonicClock.seconds(since: started))
        let pRegion = regions?.add(packed, byteCount: packedCap, resident: true)
        let sRegion = regions?.add(scales, byteCount: scaleCap, resident: true)
        let bRegion = regions?.add(biases, byteCount: biasCap, resident: true)
        do {
            return try AffineWeights.adopting(
                packedPointer: packed, scalesPointer: scales, biasesPointer: biases,
                scaleDType: .bfloat16, outFeatures: count * g.rows, inFeatures: g.cols,
                groupSize: g.groupSize, bits: g.bits,
                packedFinalizer: {
                    if let pRegion { pRegion.free() } else {
                        Qwen4HostAllocation.free(packed, byteCount: packedCap, resident: true)
                    }
                },
                scalesFinalizer: {
                    if let sRegion { sRegion.free() } else {
                        Qwen4HostAllocation.free(scales, byteCount: scaleCap, resident: true)
                    }
                },
                biasesFinalizer: {
                    if let bRegion { bRegion.free() } else {
                        Qwen4HostAllocation.free(biases, byteCount: biasCap, resident: true)
                    }
                })
        } catch {
            if let bRegion { bRegion.free() } else {
                Qwen4HostAllocation.free(biases, byteCount: biasCap, resident: true)
            }
            if let sRegion { sRegion.free() } else {
                Qwen4HostAllocation.free(scales, byteCount: scaleCap, resident: true)
            }
            if let pRegion { pRegion.free() } else {
                Qwen4HostAllocation.free(packed, byteCount: packedCap, resident: true)
            }
            throw error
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

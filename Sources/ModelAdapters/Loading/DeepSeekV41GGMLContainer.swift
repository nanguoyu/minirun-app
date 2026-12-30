import Darwin
import Foundation
import Metal
import StorageCore

/// Thread-safe storage read accounting for a DeepSeek-V4.1 GSQ-RCO container.
public final class DeepSeekV41GGMLReadCounter: @unchecked Sendable {
    public enum Category: String, Sendable, CaseIterable, Codable {
        case layerDense
        case globalNorm
        case head
        case embedding
        case engram
    }

    public struct Snapshot: Sendable, Equatable, Codable {
        public var bytes: [String: UInt64] = [:]
        public var reads: [String: Int] = [:]
        public var seconds: [String: Double] = [:]

        public func bytes(_ category: Category) -> UInt64 { bytes[category.rawValue] ?? 0 }
        public func reads(_ category: Category) -> Int { reads[category.rawValue] ?? 0 }
        public var totalBytes: UInt64 { bytes.values.reduce(0, +) }

        /// Delta between `self` and an earlier snapshot `earlier`.
        public func since(_ earlier: Snapshot) -> Snapshot {
            var delta = Snapshot()
            for cat in Category.allCases {
                let k = cat.rawValue
                let bNow = bytes[k] ?? 0
                let bOld = earlier.bytes[k] ?? 0
                delta.bytes[k] = bNow >= bOld ? bNow - bOld : 0
                let rNow = reads[k] ?? 0
                let rOld = earlier.reads[k] ?? 0
                delta.reads[k] = rNow >= rOld ? rNow - rOld : 0
                let sNow = seconds[k] ?? 0
                let sOld = earlier.seconds[k] ?? 0
                delta.seconds[k] = sNow >= sOld ? sNow - sOld : 0
            }
            return delta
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
}

/// One raw GGML/BF16/F32 DeepSeek-V4.1 tensor view backed by either a
/// page-aligned read-only clean file mapping (``CleanFileMapping``) or an
/// anonymous ``LockableRegion`` wrapped zero-copy as an `MTLBuffer`.
///
/// Zero BF16 dequantization inflation: bytes are either mapped read-only from
/// the container's 16 KiB-aligned stream on internal non-removable storage or
/// `pread` verbatim into an anonymous Metal buffer, and when the `MTLBuffer` is
/// released its deallocator deterministically `munmap`s the pages.
public struct DeepSeekV41GGMLTensorBuffer: @unchecked Sendable {
    public let tensor: DeepSeekV41GGMLManifest.Tensor
    public let ggmlType: GGMLQuantType
    /// Upstream GGML dimensions `[ne0, ne1, ...]` (`ne0` = innermost / cols).
    public let ggmlDims: [Int]
    public let buffer: MTLBuffer
    public let byteOffset: Int
    public let byteCount: Int
    /// Backing mapping region (for optional physical wiring via ``MemoryLock``).
    public let region: LockableRegion
    /// Validated row count (`product(ggmlDims[1...])`, overflow-checked at load).
    public let rows: Int
    /// True when backed by a clean read-only file mapping (`PROT_READ`, `MAP_SHARED`)
    /// outside dirty `phys_footprint`; false when backed by an anonymous `pread` region.
    public let isCleanMapped: Bool

    public var cols: Int { ggmlDims[0] }
}

/// One entire unit's deterministic stream (`<unit>/<unit>-deterministic.bin`)
/// backed by one page-aligned `MTLBuffer` (clean read-only ``CleanFileMapping``
/// on internal non-removable storage, or a single contiguous anonymous `pread`
/// otherwise), with zero-copy per-tensor ``DeepSeekV41GGMLTensorBuffer`` views
/// at their exact 16 KiB-aligned file offsets.
public struct DeepSeekV41GGMLUnitStreamBuffer: @unchecked Sendable {
    public let unit: String
    public let filePath: String
    public let buffer: MTLBuffer
    public let region: LockableRegion
    public let byteCount: Int
    public let tensors: [String: DeepSeekV41GGMLTensorBuffer]
    /// True when backed by a clean read-only file mapping (`PROT_READ`, `MAP_SHARED`).
    public let isCleanMapped: Bool

    public func tensor(_ name: String) throws -> DeepSeekV41GGMLTensorBuffer {
        guard let view = tensors[name] else {
            throw DeepSeekV41Error.artifact("unit \(unit) stream has no tensor \(name)")
        }
        return view
    }
}

/// Validated `engram-token-map.json` loaded from a v2 GGUF DeepSeek-V4.1
/// container, mapping each vocabulary token ID to its compressed Engram class.
public struct DeepSeekV41GGMLEngramTokenMap: Sendable, Equatable {
    public let padTokenID: Int
    public let vocabSize: Int
    public let compressedVocabSize: Int
    public let tokenMap: [Int32]

    public subscript(tokenID: Int) -> Int32 {
        tokenMap[tokenID]
    }

    /// Converts into ``DeepSeekV41EngramTokenMap/Map`` for interoperability
    /// with existing Engram hashing helpers.
    public func toEngramTokenMap() -> DeepSeekV41EngramTokenMap.Map {
        DeepSeekV41EngramTokenMap.Map(
            compressedIDs: tokenMap, classCount: compressedVocabSize)
    }
}

/// Exact deterministic byte-budget accounting for a DeepSeek-V4.1 GSQ-RCO
/// `format_version: 2` (`layout: "gguf"`) container with zero BF16 dense
/// dequantization inflation.
///
/// Supports both streamed budgets (`3.41 GB` single-layer dense streaming,
/// `15 GB` / `36 GB` resident dense + SLRU slabs) and full-residency budgets
/// (`128-192 GB` resident dense + full-residency expert slabs).
public struct DeepSeekV41GGMLMemoryBudget: Sendable, Equatable {
    /// Page-aligned `MTLBuffer` bytes per deterministic stream unit
    /// (`layer00`..`layerNN`, `global00`).
    public let streamBytesByUnit: [String: UInt64]
    /// Sum of all deterministic stream files (zero BF16 dequantization inflation).
    public let totalDenseStreamBytes: UInt64
    /// Largest single decoder layer deterministic stream (resident dense peak when
    /// dense layers are streamed one layer at a time).
    public let maxLayerDenseStreamBytes: UInt64
    /// Exact page-aligned `MTLBuffer` bytes for the full `Q5_K` token embedding
    /// (`token_embd.weight`).
    public let embeddingBufferBytes: UInt64
    /// Exact page-aligned `MTLBuffer` bytes for the full `Q5_K` output head
    /// (`output.weight`).
    public let headBufferBytes: UInt64
    /// Exact `width * bundleStride` `MTLBuffer` bytes per routed-expert layer.
    public let expertSlabBytesByLayer: [Int: UInt64]
    /// Sum of ``expertSlabBytesByLayer`` across all routed-expert layers.
    public let totalExpertSlabBytes: UInt64
    /// On-disk size of each split `MNRNENG1` v3 Engram file keyed by layer ID
    /// (e.g. `1` for `engram01`, `14` for `engram14`).
    public let engramFileBytesByLayer: [Int: UInt64]
    /// Sum of on-disk Engram file bytes across all Engram layers.
    public let totalEngramFileBytes: UInt64
    /// Exact resident Metal buffer bytes for Engram tables when resident, else `0`.
    public let residentEngramBytes: UInt64
    /// Exact total resident Metal buffer bytes for the requested configuration.
    public let totalResidentBytes: UInt64
}

/// Zero-MLX container loader for DeepSeek-V4.1 GSQ-RCO `v41_flash_layer_streams`
/// `format_version: 2` (`layout: "gguf"`) containers.
///
/// Opens and validates `config.json`, `manifest.json`, `tokenizer.json` (via
/// ``DeepSeekV4Vocabulary``), `engram-token-map.json`, all 16 KiB-aligned
/// deterministic streams (`Q5_K`/`Q8_0`/`BF16`/`F32`), `Q5_K` embedding and
/// output head streams, every `EXPB` v3 heterogeneous routed-expert bundle
/// (`IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`) wired into ``GGMLExpertSlabPool``,
/// and split `engram01`/`engram14` `MNRNENG1` v3 `IQ4_NL` row-page files for
/// zero-copy 4 KiB page gathers directly into ``GGMLQuantMetalKernels``.
public final class DeepSeekV41GGMLContainer: @unchecked Sendable {
    /// Required byte alignment of every tensor in a v2 deterministic stream.
    public static let streamAlignment = DeepSeekV41GGMLManifest.streamAlignment
    /// Default value for ``isEngramCacheEnabled`` (`MINIRUN_V41_GGML_ENGRAM_CACHE=0|1`, default `1`).
    public static var defaultEnableEngramCache: Bool {
        ProcessInfo.processInfo.environment["MINIRUN_V41_GGML_ENGRAM_CACHE"] != "0"
    }
    /// Default total host-memory byte cap across all per-layer split Engram page LRU caches (`8 MiB`).
    /// Split evenly across declared Engram layers (`4 MiB` = `1,024` 4 KiB pages each for `engram01` and `engram14`).
    public static let maxEngramCacheBytes = 8 * 1024 * 1024
    /// Maximum cached pages per Engram layer (`2,048` 4 KiB pages = `8 MiB`).
    public static let maxEngramCachePagesPerLayer = 2_048
    /// Maximum host-memory byte cap for the bounded token-embedding row LRU cache (`1 MiB`).
    public static let maxEmbeddingCacheBytes = 1 * 1024 * 1024
    /// Maximum cached embedding rows (`256` rows, `<= 1 MiB`).
    public static let maxEmbeddingCacheRows = 256

    public let config: DeepSeekV41Config
    public let manifest: DeepSeekV41GGMLManifest
    public let fileAccess: ModelFileAccess
    public let isOnInternalNonRemovableStorage: Bool
    /// Whether bounded LRU host caching is active for split Engram pages (`<= 8 MiB`)
    /// and token embedding rows (`<= 1 MiB`).
    public let isEngramCacheEnabled: Bool
    /// Exact host bytes allocated by the split Engram page and embedding row
    /// ``ByteBlockLRUCache`` instances, slab page-rounding and index included
    /// (`0` when ``isEngramCacheEnabled`` is `false`). Both caches allocate once
    /// in `init`, so this is also their strict upper bound.
    public let engramHostCacheBudgetBytes: Int
    public let reads = DeepSeekV41GGMLReadCounter()

    /// Validated `EXPB` v3 layouts keyed by unit (`"layer00"`, ...).
    public let expertBundles: [String: ExpertBundleContainer.GGMLLayout]
    /// All routed-expert units in ascending layer order.
    public var routedExpertUnits: [String] {
        (0..<config.numberOfLayers).map(DeepSeekV41GGMLManifest.layerUnit)
    }

    /// Validated split `MNRNENG1` v3 Engram layouts keyed by layer ID (e.g. `1`, `14`).
    public let engramLayouts: [Int: EngramRowPageContainer.GGMLLayout]
    /// Container-relative paths of split Engram files keyed by layer ID.
    public let engramFilePaths: [Int: String]
    /// Manifest Engram slice metadata (multipliers, head offsets, vocab sizes) keyed by layer ID.
    public let engramSlices: [Int: DeepSeekV41GGMLManifest.EngramSlice]
    /// Sorted Engram layer IDs (e.g. `[1, 14]`).
    public var engramLayers: [Int] { config.engramLayerIDs }

    /// Validated output head (`output.weight`) tensor descriptor and geometry.
    public let headTensor: DeepSeekV41GGMLManifest.Tensor
    public let headFilePath: String
    public let headOffset: UInt64
    public let headType: GGMLQuantType
    public let headRows: Int
    public let headCols: Int
    public let headRowBytes: Int

    /// Validated token embedding (`token_embd.weight`) tensor descriptor and geometry.
    public let embeddingTensor: DeepSeekV41GGMLManifest.Tensor
    public let embeddingFilePath: String
    public let embeddingOffset: UInt64
    public let embeddingType: GGMLQuantType
    public let embeddingRows: Int
    public let embeddingCols: Int
    public let embeddingRowBytes: Int

    /// File reference for `tokenizer.json` passed to ``fileAccess``.
    public var tokenizerReference: String { reference("tokenizer.json") }
    /// File reference for `engram-token-map.json` when declared by the manifest.
    public var engramTokenMapReference: String? {
        manifest.model.engram.tokenMapFile.map(reference)
    }

    private let prefix: String
    private let engramLock = NSLock()
    private var engramDescriptors: [Int: Int32]
    private let engramPageCaches: [Int: ByteBlockLRUCache<UInt64>]
    private let embeddingLock = NSLock()
    private var embeddingDescriptor: Int32
    private let embeddingRowCache: ByteBlockLRUCache<Int>

    /// Optional test seam invoked right before reading a deterministic unit stream
    /// into a reusable buffer (for deterministic stagger, error, and cancellation tests).
    internal var readStreamHook: ((_ unit: String) throws -> Void)?
    /// Optional test seam invoked right before reading an output head window into a
    /// reusable buffer (for deterministic stagger, error, and cancellation tests).
    internal var readHeadHook: ((_ rowStart: Int, _ rowCount: Int) throws -> Void)?
    /// Optional test seam invoked right before reading split Engram pages for `layer`
    /// (for deterministic async prefetch overlap, error, and cancellation tests).
    internal var readEngramHook: ((_ layer: Int) throws -> Void)?

    public static func isInternalNonRemovableStorage(_ directory: URL) -> Bool {
        CleanFileMapping.isInternalNonRemovableStorage(directory)
    }

    /// Opens a `format_version: 2` (`layout: "gguf"`) V4.1 container on a local
    /// filesystem directory.
    public convenience init(
        directory: URL,
        enableEngramCache: Bool = DeepSeekV41GGMLContainer.defaultEnableEngramCache,
        maxEngramCacheBytes: Int = DeepSeekV41GGMLContainer.maxEngramCacheBytes
    ) throws {
        let root = directory.standardizedFileURL.path
        try self.init(
            config: try Data(contentsOf: directory.appendingPathComponent("config.json")),
            manifest: try Data(contentsOf: directory.appendingPathComponent("manifest.json")),
            fileAccess: .filesystem,
            referencePrefix: root.hasSuffix("/") ? root : root + "/",
            storageDirectory: directory,
            enableEngramCache: enableEngramCache,
            maxEngramCacheBytes: maxEngramCacheBytes)
    }

    /// Opens and validates a `format_version: 2` (`layout: "gguf"`) V4.1
    /// container through `fileAccess`.
    public init(
        config configData: Data,
        manifest manifestData: Data,
        fileAccess: ModelFileAccess,
        referencePrefix: String,
        storageDirectory: URL? = nil,
        enableEngramCache: Bool = DeepSeekV41GGMLContainer.defaultEnableEngramCache,
        maxEngramCacheBytes: Int = DeepSeekV41GGMLContainer.maxEngramCacheBytes
    ) throws {
        let config = try DeepSeekV41Config(ggufConfigJSON: configData)
        let manifest = try DeepSeekV41GGMLManifest(json: manifestData)
        try manifest.validate(against: config)

        // 1. Validate every payload file path is safe, exists with its exact
        //    declared byte size, and stream files are 16 KiB-aligned multiples.
        for file in manifest.files.values {
            guard DeepSeekV41GGMLManifest.isSafeRelativePath(file.path) else {
                throw DeepSeekV41Error.artifact("unsafe container-relative file path '\(file.path)'")
            }
            if file.kind == "stream" {
                guard file.bytes % UInt64(Self.streamAlignment) == 0 else {
                    throw DeepSeekV41Error.artifact(
                        "\(file.path) stream length \(file.bytes) B is not a multiple of \(Self.streamAlignment) B")
                }
            }
            let size = try Self.statFileBytes(
                fileAccess: fileAccess, ref: referencePrefix + file.path, path: file.path)
            guard size == file.bytes else {
                throw DeepSeekV41Error.artifact(
                    "\(file.path) is \(size) B; the manifest says \(file.bytes) B")
            }
        }

        // 2. Validate declared metadata files (`config.json`, `tokenizer.json`,
        //    `tokenizer_config.json`, `engram-token-map.json`) exist with exact size.
        for (metaName, metaSpec) in manifest.metadataFiles {
            guard DeepSeekV41GGMLManifest.isSafeRelativePath(metaName) else {
                throw DeepSeekV41Error.artifact("unsafe metadata file path '\(metaName)'")
            }
            let size = try Self.statFileBytes(
                fileAccess: fileAccess, ref: referencePrefix + metaName, path: metaName)
            guard size == metaSpec.bytes else {
                throw DeepSeekV41Error.artifact(
                    "\(metaName) is \(size) B; manifest metadata_files says \(metaSpec.bytes) B")
            }
        }

        // 3. Double-check every stream tensor fits in Int and within its stream file.
        for tensor in manifest.tensors.values {
            let expectedBytes = try DeepSeekV41GGMLManifest.checkedMatrixBytes(
                type: tensor.ggmlType, ggmlDims: tensor.ggmlDims, tensorName: tensor.name)
            guard tensor.bytes == expectedBytes else {
                throw DeepSeekV41Error.artifact(
                    "\(tensor.name) declares \(tensor.bytes) B, expected \(expectedBytes) B")
            }
            if case .stream(let filePath, let offset, _) = tensor.placement {
                guard offset % UInt64(Self.streamAlignment) == 0 else {
                    throw DeepSeekV41Error.artifact(
                        "\(tensor.name) stream offset \(offset) is not \(Self.streamAlignment)-byte aligned")
                }
                guard let file = manifest.files[filePath] else {
                    throw DeepSeekV41Error.artifact("\(tensor.name) references missing file \(filePath)")
                }
                let (end, overflow) = offset.addingReportingOverflow(tensor.bytes)
                guard !overflow, end <= file.bytes else {
                    throw DeepSeekV41Error.artifact(
                        "\(tensor.name) [\(offset) ..< \(offset)+\(tensor.bytes)] exceeds \(filePath) (\(file.bytes) B)")
                }
            }
        }

        // 4. Validate output head (`output.weight`) and token embedding (`token_embd.weight`).
        let headTensor = try manifest.tensor("output.weight")
        guard case .stream(let headFilePath, let headOffset, _) = headTensor.placement,
            headTensor.ggmlDims.count == 2,
            headTensor.ggmlDims[0] == config.hiddenSize,
            headTensor.ggmlDims[1] == config.vocabularySize
        else {
            throw DeepSeekV41Error.artifact(
                "output.weight must be a 2-D [\(config.hiddenSize), \(config.vocabularySize)] stream tensor")
        }
        let headRowBytes = try headTensor.ggmlType.rowBytes(cols: headTensor.ggmlDims[0])

        let embTensor = try manifest.tensor("token_embd.weight")
        guard case .stream(let embFilePath, let embOffset, _) = embTensor.placement,
            embTensor.ggmlDims.count == 2,
            embTensor.ggmlDims[0] == config.hiddenSize,
            embTensor.ggmlDims[1] == config.vocabularySize
        else {
            throw DeepSeekV41Error.artifact(
                "token_embd.weight must be a 2-D [\(config.hiddenSize), \(config.vocabularySize)] stream tensor")
        }
        let embRowBytes = try embTensor.ggmlType.rowBytes(cols: embTensor.ggmlDims[0])

        // 5. Open and validate every layer's EXPB v3 header against the manifest.
        var bundles = [String: ExpertBundleContainer.GGMLLayout]()
        bundles.reserveCapacity(config.numberOfLayers)
        for layer in 0..<config.numberOfLayers {
            let unit = DeepSeekV41GGMLManifest.layerUnit(layer)
            let file = try manifest.expertBundleFile(unit: unit)
            let layout = try Self.openGGMLBundle(
                file, fileAccess: fileAccess, prefix: referencePrefix)
            guard layout.expertCount == config.routedExpertCount else {
                throw DeepSeekV41Error.experts(
                    "\(file.path) holds \(layout.expertCount) experts; config expects \(config.routedExpertCount)")
            }
            bundles[unit] = layout
        }

        // 6. Open and validate every split MNRNENG1 v3 Engram file header against
        //    the manifest; close all already-opened descriptors if any layer fails.
        var openedEngramLayouts = [Int: EngramRowPageContainer.GGMLLayout]()
        var openedEngramPaths = [Int: String]()
        var openedEngramSlices = [Int: DeepSeekV41GGMLManifest.EngramSlice]()
        var openedEngramFDs = [Int: Int32]()
        do {
            for slice in manifest.model.engram.slices {
                let file = try manifest.engramRowPageFile(layer: slice.layer)
                guard let spec = file.engramRowPage else {
                    throw DeepSeekV41Error.engram("\(file.path) has no engram_rowpage descriptor")
                }
                let fd = try fileAccess.open(referencePrefix + file.path)
                openedEngramFDs[slice.layer] = fd
                let layout = try EngramRowPageContainer.openGGML(
                    fileDescriptor: fd, path: file.path)
                guard layout.ggmlType == spec.ggmlType,
                    layout.tableRows == spec.tableRows,
                    layout.rowBase == spec.rowBase,
                    layout.partRows == spec.partRows,
                    layout.rowValues == spec.rowValues,
                    layout.rowBytes == spec.rowBytes,
                    layout.pageBytes == spec.pageBytes,
                    layout.rowsPerPage == spec.rowsPerPage,
                    layout.pageCount == spec.pages,
                    layout.partIndex == spec.partIndex
                else {
                    throw DeepSeekV41Error.engram(
                        "\(file.path) MNRNENG1 v3 header disagrees with manifest")
                }
                openedEngramLayouts[slice.layer] = layout
                openedEngramPaths[slice.layer] = file.path
                openedEngramSlices[slice.layer] = slice
            }
        } catch {
            for fd in openedEngramFDs.values where fd >= 0 {
                _ = Darwin.close(fd)
            }
            throw error
        }

        let embeddingFD: Int32
        do {
            embeddingFD = try fileAccess.open(referencePrefix + embFilePath)
        } catch {
            for fd in openedEngramFDs.values where fd >= 0 {
                _ = Darwin.close(fd)
            }
            throw error
        }

        var totalHostCacheBudget = 0
        var engramCaches = [Int: ByteBlockLRUCache<UInt64>]()
        let effectiveEngramBudget = enableEngramCache ? Swift.max(0, maxEngramCacheBytes) : 0
        let perLayerEngramBudget =
            !openedEngramLayouts.isEmpty
            ? effectiveEngramBudget / openedEngramLayouts.count
            : 0
        for (layer, layout) in openedEngramLayouts {
            let maxPagesInFile = Int(Swift.min(layout.pageCount, UInt64(Int.max)))
            let cap = enableEngramCache
                ? Swift.min(
                    Self.maxEngramCachePagesPerLayer,
                    Swift.min(maxPagesInFile, perLayerEngramBudget / Swift.max(1, layout.pageBytes)))
                : 0
            totalHostCacheBudget += ByteBlockLRUCache<UInt64>.allocatedBytes(
                capacity: cap, blockBytes: layout.pageBytes)
            engramCaches[layer] = ByteBlockLRUCache<UInt64>(
                capacity: cap, blockBytes: layout.pageBytes)
        }
        let embRows = embTensor.ggmlDims[1]
        let embeddingCacheCapacity = enableEngramCache
            ? Swift.min(
                Self.maxEmbeddingCacheRows,
                Swift.min(embRows, Self.maxEmbeddingCacheBytes / Swift.max(1, embRowBytes)))
            : 0
        totalHostCacheBudget += ByteBlockLRUCache<Int>.allocatedBytes(
            capacity: embeddingCacheCapacity, blockBytes: embRowBytes)
        let embCache = ByteBlockLRUCache<Int>(
            capacity: embeddingCacheCapacity, blockBytes: embRowBytes)

        self.config = config
        self.manifest = manifest
        self.fileAccess = fileAccess
        self.isOnInternalNonRemovableStorage =
            storageDirectory.map(Self.isInternalNonRemovableStorage) ?? false
        self.isEngramCacheEnabled = enableEngramCache
        self.engramHostCacheBudgetBytes = totalHostCacheBudget
        self.prefix = referencePrefix
        self.expertBundles = bundles
        self.engramLayouts = openedEngramLayouts
        self.engramFilePaths = openedEngramPaths
        self.engramSlices = openedEngramSlices
        self.engramDescriptors = openedEngramFDs
        self.engramPageCaches = engramCaches
        self.headTensor = headTensor
        self.headFilePath = headFilePath
        self.headOffset = headOffset
        self.headType = headTensor.ggmlType
        self.headRows = headTensor.ggmlDims[1]
        self.headCols = headTensor.ggmlDims[0]
        self.headRowBytes = headRowBytes
        self.embeddingTensor = embTensor
        self.embeddingFilePath = embFilePath
        self.embeddingOffset = embOffset
        self.embeddingType = embTensor.ggmlType
        self.embeddingRows = embRows
        self.embeddingCols = embTensor.ggmlDims[0]
        self.embeddingRowBytes = embRowBytes
        self.embeddingDescriptor = embeddingFD
        self.embeddingRowCache = embCache
    }

    deinit {
        engramLock.lock()
        let descriptors = Array(engramDescriptors.values)
        engramDescriptors.removeAll()
        engramLock.unlock()
        for fd in descriptors where fd >= 0 {
            _ = Darwin.close(fd)
        }
        embeddingLock.lock()
        let embFD = embeddingDescriptor
        embeddingDescriptor = -1
        embeddingLock.unlock()
        if embFD >= 0 {
            _ = Darwin.close(embFD)
        }
    }

    /// Live entry counts, resident payload bytes, and capacities of the bounded
    /// split Engram page and embedding row LRU caches (for tests and diagnostics).
    internal var engramCacheStats: (
        engramPages: Int, engramBytes: Int, engramCapacity: Int,
        embeddingRows: Int, embeddingBytes: Int, embeddingCapacity: Int
    ) {
        let (ep, eb, ec) = engramLock.withLock {
            var pages = 0
            var bytes = 0
            var cap = 0
            for cache in engramPageCaches.values {
                pages += cache.count
                bytes += cache.residentBytes
                cap += cache.capacity
            }
            return (pages, bytes, cap)
        }
        let (er, erb, erc) = embeddingLock.withLock {
            (embeddingRowCache.count, embeddingRowCache.residentBytes, embeddingRowCache.capacity)
        }
        return (ep, eb, ec, er, erb, erc)
    }

    /// Measured allocated bytes across all host ``ByteBlockLRUCache`` instances
    /// (`<= engramHostCacheBudgetBytes`).
    internal var engramCacheMeasuredAllocatedBytes: Int {
        let engramBytes = engramLock.withLock {
            engramPageCaches.values.reduce(0) { $0 + $1.measuredAllocatedBytes }
        }
        let embBytes = embeddingLock.withLock {
            embeddingRowCache.measuredAllocatedBytes
        }
        return engramBytes + embBytes
    }

    /// The reference ``fileAccess`` opens for a container-relative manifest path.
    public func reference(_ path: String) -> String { prefix + path }

    // MARK: - Tokenizer & Engram Token Map

    /// Reads the raw `tokenizer.json` bytes through ``fileAccess``.
    public func readTokenizerData() throws -> Data {
        try readMetadataFile("tokenizer.json")
    }

    /// Loads and validates ``DeepSeekV4Vocabulary`` from the container's
    /// `tokenizer.json`, verifying its vocabulary size matches `config.vocabularySize`.
    public func loadVocabulary() throws -> DeepSeekV4Vocabulary {
        let data = try readTokenizerData()
        let vocabulary = try DeepSeekV4Vocabulary(data: data)
        guard vocabulary.vocabularySize == config.vocabularySize else {
            throw DeepSeekV41Error.disagreement(
                "tokenizer.json vocabularySize \(vocabulary.vocabularySize) != config.vocabularySize \(config.vocabularySize)")
        }
        return vocabulary
    }

    /// Reads the raw `engram-token-map.json` bytes through ``fileAccess``.
    public func readEngramTokenMapData() throws -> Data {
        guard let relPath = manifest.model.engram.tokenMapFile else {
            throw DeepSeekV41Error.engram("manifest declares no engram token_map_file")
        }
        return try readMetadataFile(relPath)
    }

    /// Loads and validates `engram-token-map.json` against `config.json`.
    public func loadEngramTokenMap() throws -> DeepSeekV41GGMLEngramTokenMap {
        let data = try readEngramTokenMapData()
        struct Document: Decodable {
            let padTokenID: Int
            let vocabSize: Int
            let compressedVocabSize: Int
            let tokenMap: [Int32]

            enum CodingKeys: String, CodingKey {
                case padTokenID = "pad_token_id"
                case vocabSize = "vocab_size"
                case compressedVocabSize = "compressed_vocab_size"
                case tokenMap = "token_map"
            }
        }
        let doc: Document
        do {
            doc = try JSONDecoder().decode(Document.self, from: data)
        } catch {
            throw DeepSeekV41Error.engram("engram-token-map.json could not be decoded: \(error)")
        }
        guard doc.padTokenID == config.engramPadTokenID else {
            throw DeepSeekV41Error.disagreement(
                "engram-token-map.json pad_token_id \(doc.padTokenID) != config \(config.engramPadTokenID)")
        }
        guard doc.vocabSize == config.vocabularySize, doc.tokenMap.count == config.vocabularySize else {
            throw DeepSeekV41Error.disagreement(
                "engram-token-map.json vocab_size \(doc.vocabSize) (len \(doc.tokenMap.count)) != config \(config.vocabularySize)")
        }
        guard doc.compressedVocabSize == config.engramCompressedVocabularySize else {
            throw DeepSeekV41Error.disagreement(
                "engram-token-map.json compressed_vocab_size \(doc.compressedVocabSize) != config \(config.engramCompressedVocabularySize)")
        }
        var distinct = Set<Int32>()
        distinct.reserveCapacity(doc.compressedVocabSize)
        for id in doc.tokenMap {
            guard id >= -1 else {
                throw DeepSeekV41Error.engram(
                    "engram-token-map.json contains invalid compressed class \(id)")
            }
            if id >= 0 { distinct.insert(id) }
        }
        guard distinct.count == doc.compressedVocabSize else {
            throw DeepSeekV41Error.engram(
                "engram-token-map.json has \(distinct.count) distinct non-negative classes, expected \(doc.compressedVocabSize)")
        }
        return DeepSeekV41GGMLEngramTokenMap(
            padTokenID: doc.padTokenID,
            vocabSize: doc.vocabSize,
            compressedVocabSize: doc.compressedVocabSize,
            tokenMap: doc.tokenMap)
    }

    // MARK: - Deterministic Byte-Budget Accounting

    /// Computes exact deterministic Metal buffer memory requirements for this
    /// container at `expertSlabWidth` experts per layer, with zero BF16 dense
    /// dequantization inflation.
    ///
    /// - Parameters:
    ///   - expertSlabWidth: Number of expert slots held per layer in ``GGMLExpertSlabPool``
    ///     (`1...config.routedExpertCount`). Equal to `routedExpertCount` for full residency.
    ///   - residentDenseStreams: When `true` (default), all per-layer deterministic
    ///     streams reside simultaneously in Metal buffers (`15 GB` / `36 GB` / full-residency).
    ///     When `false` (layer-streamed `3.41 GB` mode), only one layer's dense stream
    ///     plus `global00-deterministic.bin` is resident at peak.
    ///   - includesResidentHead: Whether the full `Q5_K` `output.weight` buffer is resident.
    ///   - includesResidentEmbedding: Whether the full `Q5_K` `token_embd.weight` buffer is resident.
    ///   - includesResidentEngram: Whether the split `MNRNENG1` v3 Engram page payloads are resident.
    public func byteBudget(
        expertSlabWidth: Int,
        residentDenseStreams: Bool = true,
        includesResidentHead: Bool = true,
        includesResidentEmbedding: Bool = false,
        includesResidentEngram: Bool = false
    ) throws -> DeepSeekV41GGMLMemoryBudget {
        var streamByUnit = [String: UInt64]()
        var totalDenseStreams: UInt64 = 0
        var maxLayerDense: UInt64 = 0

        for layer in 0..<config.numberOfLayers {
            let unit = DeepSeekV41GGMLManifest.layerUnit(layer)
            let file = try manifest.streamFile(unit: unit)
            let aligned = Self.pageAlignedByteCount(file.bytes)
            streamByUnit[unit] = aligned
            totalDenseStreams = try Self.checkedAdd(totalDenseStreams, aligned, label: "dense streams")
            if aligned > maxLayerDense { maxLayerDense = aligned }
        }
        let globalNormFile = try manifest.streamFile(unit: "global00")
        let globalNormAligned = Self.pageAlignedByteCount(globalNormFile.bytes)
        streamByUnit["global00"] = globalNormAligned
        totalDenseStreams = try Self.checkedAdd(
            totalDenseStreams, globalNormAligned, label: "dense streams")

        let embeddingAligned = Self.pageAlignedByteCount(embeddingTensor.bytes)
        let headAligned = Self.pageAlignedByteCount(headTensor.bytes)

        let descriptors = try expertLayerDescriptors()
        var slabByLayer = [Int: UInt64]()
        slabByLayer.reserveCapacity(descriptors.count)
        var totalSlabs: UInt64 = 0
        for desc in descriptors {
            let bytes = UInt64(try desc.slabBufferBytes(width: expertSlabWidth))
            slabByLayer[desc.layer] = bytes
            totalSlabs = try Self.checkedAdd(totalSlabs, bytes, label: "expert slabs")
        }

        var engramDiskByLayer = [Int: UInt64]()
        var totalEngramDisk: UInt64 = 0
        var residentEngram: UInt64 = 0
        for layer in engramLayers {
            guard let layout = engramLayouts[layer] else {
                throw DeepSeekV41Error.engram("missing opened Engram layout for layer \(layer)")
            }
            engramDiskByLayer[layer] = layout.totalBytes
            totalEngramDisk = try Self.checkedAdd(
                totalEngramDisk, layout.totalBytes, label: "engram files")
            if includesResidentEngram {
                residentEngram = try Self.checkedAdd(
                    residentEngram, Self.pageAlignedByteCount(layout.payloadBytes),
                    label: "resident engram")
            }
        }

        let denseBudget =
            residentDenseStreams
            ? totalDenseStreams
            : try Self.checkedAdd(maxLayerDense, globalNormAligned, label: "streamed dense peak")

        var totalResident = try Self.checkedAdd(denseBudget, totalSlabs, label: "total resident")
        if includesResidentHead {
            totalResident = try Self.checkedAdd(totalResident, headAligned, label: "total resident")
        }
        if includesResidentEmbedding {
            totalResident = try Self.checkedAdd(
                totalResident, embeddingAligned, label: "total resident")
        }
        if includesResidentEngram {
            totalResident = try Self.checkedAdd(
                totalResident, residentEngram, label: "total resident")
        }

        return DeepSeekV41GGMLMemoryBudget(
            streamBytesByUnit: streamByUnit,
            totalDenseStreamBytes: totalDenseStreams,
            maxLayerDenseStreamBytes: maxLayerDense,
            embeddingBufferBytes: embeddingAligned,
            headBufferBytes: headAligned,
            expertSlabBytesByLayer: slabByLayer,
            totalExpertSlabBytes: totalSlabs,
            engramFileBytesByLayer: engramDiskByLayer,
            totalEngramFileBytes: totalEngramDisk,
            residentEngramBytes: residentEngram,
            totalResidentBytes: totalResident)
    }

    // MARK: - Clean File Mapping Eligibility

    /// Whether `unit`'s deterministic stream file is eligible for read-only
    /// clean `mmap` (`PROT_READ`, `MAP_SHARED`) via ``CleanFileMapping``.
    public func canCleanMapUnitStream(
        unit: String,
        pageSize: Int = CleanFileMapping.pageSize
    ) -> Bool {
        guard isOnInternalNonRemovableStorage,
            let file = try? manifest.streamFile(unit: unit),
            let length = Int(exactly: file.bytes), length > 0
        else { return false }
        return CleanFileMapping.stitchable(
            [CleanFileMapping.Segment(offset: 0, bytes: length)], pageSize: pageSize)
    }

    /// Whether stream tensor `name` is eligible for read-only clean `mmap`
    /// (`PROT_READ`, `MAP_SHARED`) via ``CleanFileMapping``.
    public func canCleanMapStreamTensor(
        _ name: String,
        pageSize: Int = CleanFileMapping.pageSize
    ) -> Bool {
        guard isOnInternalNonRemovableStorage,
            let tensor = try? manifest.tensor(name),
            case .stream(let filePath, let offset, _) = tensor.placement,
            let file = manifest.files[filePath],
            let rawBytes = Int(exactly: tensor.bytes),
            let aligned = Self.checkedPageAlignedByteCount(rawBytes, pageSize: pageSize)
        else { return false }
        let end = offset.addingReportingOverflow(UInt64(aligned))
        guard !end.overflow, end.partialValue <= file.bytes else { return false }
        return CleanFileMapping.stitchable(
            [CleanFileMapping.Segment(offset: offset, bytes: aligned)], pageSize: pageSize)
    }

    /// Whether the full resident output head (`output.weight`) is eligible for
    /// read-only clean `mmap` (`PROT_READ`, `MAP_SHARED`) via ``CleanFileMapping``.
    public func canCleanMapFullHead(pageSize: Int = CleanFileMapping.pageSize) -> Bool {
        guard isOnInternalNonRemovableStorage,
            let file = manifest.files[headFilePath],
            let rawBytes = Int(exactly: headTensor.bytes),
            let aligned = Self.checkedPageAlignedByteCount(rawBytes, pageSize: pageSize)
        else { return false }
        let end = headOffset.addingReportingOverflow(UInt64(aligned))
        guard !end.overflow, end.partialValue <= file.bytes else { return false }
        return CleanFileMapping.stitchable(
            [CleanFileMapping.Segment(offset: headOffset, bytes: aligned)], pageSize: pageSize)
    }

    // MARK: - Deterministic Dense Streams -> MTLBuffer

    /// Loads one 16 KiB-aligned deterministic stream tensor directly into its
    /// own page-aligned `MTLBuffer` via clean ``CleanFileMapping`` on internal
    /// storage (when `!uncached`) or bounded anonymous `pread` (zero BF16 inflation).
    public func loadStreamTensor(
        _ name: String,
        device: MTLDevice,
        category: DeepSeekV41GGMLReadCounter.Category = .layerDense,
        uncached: Bool = false
    ) throws -> DeepSeekV41GGMLTensorBuffer {
        let loaded = try loadStreamTensors(
            [name], device: device, category: category, uncached: uncached)
        guard let result = loaded[name] else {
            throw DeepSeekV41Error.artifact("tensor \(name) was not loaded")
        }
        return result
    }

    /// Loads `names` directly into page-aligned `MTLBuffer`s, using read-only
    /// ``CleanFileMapping`` for page-aligned tensors on internal non-removable
    /// storage when `!uncached` and falling back cleanly to bounded `pread`
    /// into anonymous `LockableRegion` buffers otherwise.
    public func loadStreamTensors(
        _ names: [String],
        device: MTLDevice,
        category: DeepSeekV41GGMLReadCounter.Category = .layerDense,
        uncached: Bool = false
    ) throws -> [String: DeepSeekV41GGMLTensorBuffer] {
        var byFile = [String: [(tensor: DeepSeekV41GGMLManifest.Tensor, offset: UInt64)]]()
        for name in names {
            let tensor = try manifest.tensor(name)
            guard case .stream(let file, let offset, _) = tensor.placement else {
                throw DeepSeekV41Error.artifact("\(name) is not in a deterministic stream")
            }
            byFile[file, default: []].append((tensor, offset))
        }

        var result = [String: DeepSeekV41GGMLTensorBuffer]()
        result.reserveCapacity(names.count)
        let allowsCleanMap = !uncached && isOnInternalNonRemovableStorage

        for file in byFile.keys.sorted() {
            let sorted = byFile[file]!.sorted { $0.offset < $1.offset }
            let fileEntry = manifest.files[file]
            try fileAccess.withDescriptor(reference(file)) { (descriptor: Int32) throws -> Void in
                if uncached {
                    try Self.setNoCache(descriptor, path: file)
                }
                for item in sorted {
                    let tensor = item.tensor
                    guard let byteCount = Int(exactly: tensor.bytes), byteCount > 0 else {
                        throw DeepSeekV41Error.artifact(
                            "\(tensor.name) byte length \(tensor.bytes) overflows Int")
                    }
                    let rows = try DeepSeekV41GGMLManifest.checkedRowCount(
                        ggmlDims: tensor.ggmlDims, tensorName: tensor.name)

                    if allowsCleanMap,
                        let fileBytes = fileEntry?.bytes,
                        let aligned = Self.checkedPageAlignedByteCount(byteCount),
                        !item.offset.addingReportingOverflow(UInt64(aligned)).overflow,
                        item.offset + UInt64(aligned) <= fileBytes,
                        let mapped = try Self.mapCleanMetalBuffer(
                            descriptor: descriptor,
                            offset: item.offset,
                            byteCount: aligned,
                            device: device,
                            kind: "v41GgmlStreamTensor",
                            label: "minirun.v41.ggml.tensor.\(tensor.name)")
                    {
                        result[tensor.name] = DeepSeekV41GGMLTensorBuffer(
                            tensor: tensor,
                            ggmlType: tensor.ggmlType,
                            ggmlDims: tensor.ggmlDims,
                            buffer: mapped.buffer,
                            byteOffset: 0,
                            byteCount: byteCount,
                            region: mapped.region,
                            rows: rows,
                            isCleanMapped: true)
                        continue
                    }

                    let (buffer, region) = try Self.allocateMetalBuffer(
                        device: device, byteCount: byteCount,
                        kind: "v41GgmlStreamTensor",
                        label: "minirun.v41.ggml.tensor.\(tensor.name)")
                    let started = MonotonicClock.now()
                    try Self.readExactly(
                        descriptor: descriptor, path: file, offset: item.offset,
                        length: byteCount, into: region.pointer)
                    reads.record(
                        category, bytes: byteCount, reads: 1,
                        seconds: MonotonicClock.seconds(since: started))
                    result[tensor.name] = DeepSeekV41GGMLTensorBuffer(
                        tensor: tensor,
                        ggmlType: tensor.ggmlType,
                        ggmlDims: tensor.ggmlDims,
                        buffer: buffer,
                        byteOffset: 0,
                        byteCount: byteCount,
                        region: region,
                        rows: rows,
                        isCleanMapped: false)
                }
            }
        }
        return result
    }

    /// Loads an entire unit's deterministic stream (`<unit>/<unit>-deterministic.bin`)
    /// into ONE page-aligned `MTLBuffer`, returning zero-copy
    /// ``DeepSeekV41GGMLTensorBuffer`` views at each tensor's exact 16 KiB-aligned
    /// offset.
    ///
    /// On local internal non-removable storage when `!uncached`, maps the file
    /// read-only via ``CleanFileMapping`` (`PROT_READ`, `MAP_SHARED`) so its
    /// pages remain clean outside dirty `phys_footprint`; falls back cleanly to
    /// a single contiguous anonymous `pread` on external storage, when
    /// `uncached == true`, or when the mapping is ineligible or declined.
    public func loadUnitStream(
        unit: String,
        device: MTLDevice,
        category: DeepSeekV41GGMLReadCounter.Category? = nil,
        uncached: Bool = false
    ) throws -> DeepSeekV41GGMLUnitStreamBuffer {
        let file = try manifest.streamFile(unit: unit)
        guard let length = Int(exactly: file.bytes), length > 0 else {
            throw DeepSeekV41Error.artifact("\(file.path) byte length \(file.bytes) is invalid")
        }
        let resolvedCategory = category ?? (unit == "global00" ? .globalNorm : .layerDense)

        let buffer: MTLBuffer
        let region: LockableRegion
        let isCleanMapped: Bool
        let mapped: (buffer: MTLBuffer, region: LockableRegion)?
        if !uncached, isOnInternalNonRemovableStorage,
            CleanFileMapping.stitchable([CleanFileMapping.Segment(offset: 0, bytes: length)])
        {
            mapped = try fileAccess.withDescriptor(reference(file.path)) {
                (descriptor: Int32) throws -> (buffer: MTLBuffer, region: LockableRegion)? in
                try Self.mapCleanMetalBuffer(
                    descriptor: descriptor,
                    offset: 0,
                    byteCount: length,
                    device: device,
                    kind: "v41GgmlUnitStream",
                    label: "minirun.v41.ggml.stream.\(unit)")
            }
        } else {
            mapped = nil
        }

        if let mapped {
            buffer = mapped.buffer
            region = mapped.region
            isCleanMapped = true
        } else {
            let allocated = try Self.allocateMetalBuffer(
                device: device, byteCount: length,
                kind: "v41GgmlUnitStream",
                label: "minirun.v41.ggml.stream.\(unit)")
            buffer = allocated.buffer
            region = allocated.region
            isCleanMapped = false

            let started = MonotonicClock.now()
            try fileAccess.withDescriptor(reference(file.path)) { (descriptor: Int32) throws -> Void in
                if uncached {
                    try Self.setNoCache(descriptor, path: file.path)
                }
                try Self.readExactly(
                    descriptor: descriptor, path: file.path, offset: 0,
                    length: length, into: region.pointer)
            }
            reads.record(
                resolvedCategory, bytes: length, reads: 1,
                seconds: MonotonicClock.seconds(since: started))
        }

        return try makeUnitStreamBuffer(
            unit: unit,
            file: file,
            length: length,
            buffer: buffer,
            region: region,
            isCleanMapped: isCleanMapped)
    }

    /// Allocates one page-aligned anonymous `MTLBuffer` + ``LockableRegion`` pair
    /// sized to hold at least `byteCount` bytes, suitable for repeated reuse across
    /// ``loadUnitStream(unit:into:region:category:uncached:)`` or
    /// ``loadHeadWindow(rowStart:rowCount:into:region:uncached:)`` calls.
    public static func allocateReusableMetalBuffer(
        device: MTLDevice,
        byteCount: Int,
        kind: String,
        label: String
    ) throws -> (buffer: MTLBuffer, region: LockableRegion) {
        try allocateMetalBuffer(device: device, byteCount: byteCount, kind: kind, label: label)
    }

    /// Exact page-aligned byte capacity needed to hold any single decoder layer's
    /// deterministic stream (`max(layer00..<L)`).
    public func maxLayerDenseStreamByteCount() throws -> Int {
        var worst: UInt64 = 0
        for layer in 0..<config.numberOfLayers {
            let file = try manifest.streamFile(unit: DeepSeekV41GGMLManifest.layerUnit(layer))
            let aligned = Self.pageAlignedByteCount(file.bytes)
            if aligned > worst { worst = aligned }
        }
        guard let result = Int(exactly: worst), result > 0 else {
            throw DeepSeekV41Error.artifact("max layer dense stream byte count \(worst) is invalid")
        }
        return result
    }

    /// Exact page-aligned byte capacity needed to hold one streamed output-head
    /// window of `windowRows` rows (clamped to `1...headRows`).
    public func headWindowByteCount(windowRows: Int) throws -> Int {
        guard windowRows >= 1 else {
            throw DeepSeekV41Error.configuration("head windowRows must be >= 1")
        }
        let clamped = Swift.min(windowRows, headRows)
        let (payloadBytes, mulOverflow) = clamped.multipliedReportingOverflow(by: headRowBytes)
        guard !mulOverflow,
            let aligned = Self.checkedPageAlignedByteCount(payloadBytes, pageSize: Int(vm_page_size))
        else {
            throw DeepSeekV41Error.artifact("head window byte size overflows Int")
        }
        return aligned
    }

    /// Loads an entire unit's deterministic stream (`<unit>/<unit>-deterministic.bin`)
    /// directly into a caller-supplied pre-allocated reusable `(buffer, region)` via
    /// `pread`, avoiding per-layer `MTLBuffer` allocation, page-fault, and `munmap` churn.
    ///
    /// Thread-safe when each concurrent caller targets a distinct `(buffer, region)`.
    public func loadUnitStream(
        unit: String,
        into buffer: MTLBuffer,
        region: LockableRegion,
        category: DeepSeekV41GGMLReadCounter.Category? = nil,
        uncached: Bool = false
    ) throws -> DeepSeekV41GGMLUnitStreamBuffer {
        let file = try manifest.streamFile(unit: unit)
        guard let length = Int(exactly: file.bytes), length > 0 else {
            throw DeepSeekV41Error.artifact("\(file.path) byte length \(file.bytes) is invalid")
        }
        guard buffer.length >= length, region.byteCount >= length else {
            throw DeepSeekV41Error.configuration(
                "reusable buffer (\(buffer.length) B / region \(region.byteCount) B) is smaller than \(file.path) (\(length) B)")
        }
        guard buffer.contents() == region.pointer else {
            throw DeepSeekV41Error.configuration(
                "reusable buffer contents pointer does not match LockableRegion for \(unit)")
        }
        let resolvedCategory = category ?? (unit == "global00" ? .globalNorm : .layerDense)
        try readStreamHook?(unit)

        let started = MonotonicClock.now()
        try fileAccess.withDescriptor(reference(file.path)) { (descriptor: Int32) throws -> Void in
            if uncached {
                try Self.setNoCache(descriptor, path: file.path)
            }
            try Self.readExactly(
                descriptor: descriptor, path: file.path, offset: 0,
                length: length, into: region.pointer)
        }
        reads.record(
            resolvedCategory, bytes: length, reads: 1,
            seconds: MonotonicClock.seconds(since: started))

        return try makeUnitStreamBuffer(
            unit: unit,
            file: file,
            length: length,
            buffer: buffer,
            region: region,
            isCleanMapped: false)
    }

    private func makeUnitStreamBuffer(
        unit: String,
        file: DeepSeekV41GGMLManifest.File,
        length: Int,
        buffer: MTLBuffer,
        region: LockableRegion,
        isCleanMapped: Bool
    ) throws -> DeepSeekV41GGMLUnitStreamBuffer {
        var views = [String: DeepSeekV41GGMLTensorBuffer]()
        for tensor in manifest.streamTensors(inFile: file.path) {
            guard case .stream(_, let offset, _) = tensor.placement,
                let intOffset = Int(exactly: offset),
                let byteCount = Int(exactly: tensor.bytes)
            else {
                throw DeepSeekV41Error.artifact("\(tensor.name) stream offset/length overflows Int")
            }
            let rows = try DeepSeekV41GGMLManifest.checkedRowCount(
                ggmlDims: tensor.ggmlDims, tensorName: tensor.name)
            views[tensor.name] = DeepSeekV41GGMLTensorBuffer(
                tensor: tensor,
                ggmlType: tensor.ggmlType,
                ggmlDims: tensor.ggmlDims,
                buffer: buffer,
                byteOffset: intOffset,
                byteCount: byteCount,
                region: region,
                rows: rows,
                isCleanMapped: isCleanMapped)
        }
        return DeepSeekV41GGMLUnitStreamBuffer(
            unit: unit,
            filePath: file.path,
            buffer: buffer,
            region: region,
            byteCount: length,
            tensors: views,
            isCleanMapped: isCleanMapped)
    }

    // MARK: - Q5_K Output Head Windows -> MTLBuffer

    /// Loads a contiguous window of `rowCount` output rows starting at `rowStart`
    /// from `global00/global00-head.bin` directly into a page-aligned `MTLBuffer`
    /// via a single `pread`.
    public func loadHeadWindow(
        rowStart: Int,
        rowCount: Int,
        device: MTLDevice,
        uncached: Bool = false
    ) throws -> GGMLHeadWindowBuffer {
        guard rowStart >= 0, rowStart <= headRows, rowCount > 0, rowCount <= headRows - rowStart else {
            throw DeepSeekV41Error.configuration(
                "head window rowStart=\(rowStart) rowCount=\(rowCount) is outside 0..<\(headRows)")
        }
        let (payloadBytes, mulOverflow) = rowCount.multipliedReportingOverflow(by: headRowBytes)
        let (startBytes, startOverflow) = UInt64(rowStart).multipliedReportingOverflow(
            by: UInt64(headRowBytes))
        let (fileOffset, offOverflow) = headOffset.addingReportingOverflow(startBytes)
        guard !mulOverflow, !startOverflow, !offOverflow else {
            throw DeepSeekV41Error.artifact("head window byte offset overflows")
        }

        let (buffer, region) = try Self.allocateMetalBuffer(
            device: device, byteCount: payloadBytes,
            kind: "v41GgmlHeadWindow",
            label: "minirun.v41.ggml.head.\(rowStart)_\(rowCount)")

        let started = MonotonicClock.now()
        try fileAccess.withDescriptor(reference(headFilePath)) { (descriptor: Int32) throws -> Void in
            if uncached {
                try Self.setNoCache(descriptor, path: headFilePath)
            }
            try Self.readExactly(
                descriptor: descriptor, path: headFilePath, offset: fileOffset,
                length: payloadBytes, into: region.pointer)
        }
        reads.record(
            .head, bytes: payloadBytes, reads: 1,
            seconds: MonotonicClock.seconds(since: started))

        return GGMLHeadWindowBuffer(
            ggmlType: headType,
            rowStart: rowStart,
            rowCount: rowCount,
            cols: headCols,
            rowBytes: headRowBytes,
            payloadBytes: payloadBytes,
            buffer: buffer,
            region: region,
            isCleanMapped: false)
    }

    /// Loads a contiguous window of `rowCount` output rows starting at `rowStart`
    /// from `global00/global00-head.bin` directly into a caller-supplied
    /// pre-allocated reusable `(buffer, region)` via a single `pread`.
    ///
    /// Thread-safe when each concurrent caller targets a distinct `(buffer, region)`.
    public func loadHeadWindow(
        rowStart: Int,
        rowCount: Int,
        into buffer: MTLBuffer,
        region: LockableRegion,
        uncached: Bool = false
    ) throws -> GGMLHeadWindowBuffer {
        guard rowStart >= 0, rowStart <= headRows, rowCount > 0, rowCount <= headRows - rowStart else {
            throw DeepSeekV41Error.configuration(
                "head window rowStart=\(rowStart) rowCount=\(rowCount) is outside 0..<\(headRows)")
        }
        let (payloadBytes, mulOverflow) = rowCount.multipliedReportingOverflow(by: headRowBytes)
        let (startBytes, startOverflow) = UInt64(rowStart).multipliedReportingOverflow(
            by: UInt64(headRowBytes))
        let (fileOffset, offOverflow) = headOffset.addingReportingOverflow(startBytes)
        guard !mulOverflow, !startOverflow, !offOverflow else {
            throw DeepSeekV41Error.artifact("head window byte offset overflows")
        }
        guard buffer.length >= payloadBytes, region.byteCount >= payloadBytes else {
            throw DeepSeekV41Error.configuration(
                "reusable head buffer (\(buffer.length) B / region \(region.byteCount) B) is smaller than window (\(payloadBytes) B)")
        }
        guard buffer.contents() == region.pointer else {
            throw DeepSeekV41Error.configuration(
                "reusable head buffer contents pointer does not match LockableRegion")
        }
        try readHeadHook?(rowStart, rowCount)

        let started = MonotonicClock.now()
        try fileAccess.withDescriptor(reference(headFilePath)) { (descriptor: Int32) throws -> Void in
            if uncached {
                try Self.setNoCache(descriptor, path: headFilePath)
            }
            try Self.readExactly(
                descriptor: descriptor, path: headFilePath, offset: fileOffset,
                length: payloadBytes, into: region.pointer)
        }
        reads.record(
            .head, bytes: payloadBytes, reads: 1,
            seconds: MonotonicClock.seconds(since: started))

        return GGMLHeadWindowBuffer(
            ggmlType: headType,
            rowStart: rowStart,
            rowCount: rowCount,
            cols: headCols,
            rowBytes: headRowBytes,
            payloadBytes: payloadBytes,
            buffer: buffer,
            region: region,
            isCleanMapped: false)
    }

    /// Loads the entire `Q5_K` output head (`output.weight`) into one
    /// page-aligned `MTLBuffer`, using read-only ``CleanFileMapping`` on
    /// internal non-removable storage when `!uncached` and page-aligned, and
    /// falling back cleanly to a single anonymous `pread` otherwise.
    public func loadFullHead(
        device: MTLDevice,
        uncached: Bool = false
    ) throws -> GGMLHeadWindowBuffer {
        if !uncached, canCleanMapFullHead() {
            let (payloadBytes, mulOverflow) = headRows.multipliedReportingOverflow(by: headRowBytes)
            guard !mulOverflow else {
                throw DeepSeekV41Error.artifact("full head byte size overflows Int")
            }
            if let alignedBytes = Self.checkedPageAlignedByteCount(payloadBytes) {
                let mapped = try fileAccess.withDescriptor(reference(headFilePath)) {
                    (descriptor: Int32) throws -> (buffer: MTLBuffer, region: LockableRegion)? in
                    try Self.mapCleanMetalBuffer(
                        descriptor: descriptor,
                        offset: headOffset,
                        byteCount: alignedBytes,
                        device: device,
                        kind: "v41GgmlHeadFull",
                        label: "minirun.v41.ggml.head.0_\(headRows)")
                }
                if let mapped {
                    return GGMLHeadWindowBuffer(
                        ggmlType: headType,
                        rowStart: 0,
                        rowCount: headRows,
                        cols: headCols,
                        rowBytes: headRowBytes,
                        payloadBytes: payloadBytes,
                        buffer: mapped.buffer,
                        region: mapped.region,
                        isCleanMapped: true)
                }
            }
        }
        return try loadHeadWindow(rowStart: 0, rowCount: headRows, device: device, uncached: uncached)
    }

    // MARK: - Q5_K Token Embedding Rows -> MTLBuffer

    /// Reads the raw `Q5_K` embedding rows for `tokenIDs` from
    /// `global00/global00-embedding.bin` directly into a contiguous page-aligned
    /// `MTLBuffer`.
    public func loadEmbeddingRows(
        _ tokenIDs: [Int],
        device: MTLDevice
    ) throws -> GGMLEmbeddingRowsBuffer {
        guard !tokenIDs.isEmpty else {
            throw DeepSeekV41Error.configuration(
                "loadEmbeddingRows requires at least one token ID")
        }
        for id in tokenIDs {
            guard (0..<embeddingRows).contains(id) else {
                throw DeepSeekV41Error.configuration(
                    "token \(id) is outside 0..<\(embeddingRows) embedding vocabulary")
            }
        }
        let (payloadBytes, mulOverflow) = tokenIDs.count.multipliedReportingOverflow(
            by: embeddingRowBytes)
        guard !mulOverflow else {
            throw DeepSeekV41Error.configuration("embedding rows byte size overflows Int")
        }
        let (buffer, region) = try Self.allocateMetalBuffer(
            device: device, byteCount: payloadBytes,
            kind: "v41GgmlEmbeddingRows",
            label: "minirun.v41.ggml.embedding_rows")

        var firstSlotByID = [Int: Int](minimumCapacity: tokenIDs.count)
        var distinct = [(slot: Int, id: Int)]()
        distinct.reserveCapacity(tokenIDs.count)
        for (slot, id) in tokenIDs.enumerated() {
            if firstSlotByID[id] == nil {
                firstSlotByID[id] = slot
                distinct.append((slot: slot, id: id))
            }
        }

        let base = region.pointer
        let rowBytes = embeddingRowBytes
        var misses = [(slot: Int, id: Int, offset: UInt64)]()
        misses.reserveCapacity(distinct.count)

        let fd: Int32 = try embeddingLock.withLock {
            guard embeddingDescriptor >= 0 else {
                throw DeepSeekV41Error.artifact("embedding descriptor is closed")
            }
            for item in distinct {
                if isEngramCacheEnabled,
                    embeddingRowCache.copyIfHit(
                        key: item.id,
                        into: base.advanced(by: item.slot * rowBytes))
                {
                    continue
                }
                let (rowOff, rMulOverflow) = UInt64(item.id).multipliedReportingOverflow(
                    by: UInt64(rowBytes))
                let (offset, oAddOverflow) = embeddingOffset.addingReportingOverflow(rowOff)
                guard !rMulOverflow, !oAddOverflow else {
                    throw DeepSeekV41Error.artifact("embedding row offset overflows UInt64")
                }
                misses.append((slot: item.slot, id: item.id, offset: offset))
            }
            return embeddingDescriptor
        }

        if !misses.isEmpty {
            let started = MonotonicClock.now()
            if misses.count >= 4 {
                try Self.parallelReadBlocks(
                    descriptor: fd,
                    path: embeddingFilePath,
                    blockBytes: rowBytes,
                    base: base,
                    items: misses.map { (slot: $0.slot, offset: $0.offset) })
            } else {
                for item in misses {
                    try Self.readExactly(
                        descriptor: fd, path: embeddingFilePath, offset: item.offset,
                        length: rowBytes, into: base.advanced(by: item.slot * rowBytes))
                }
            }
            reads.record(
                .embedding, bytes: misses.count * rowBytes, reads: misses.count,
                seconds: MonotonicClock.seconds(since: started))

            if isEngramCacheEnabled {
                embeddingLock.withLock {
                    for item in misses {
                        embeddingRowCache.insert(
                            key: item.id,
                            from: base.advanced(by: item.slot * rowBytes))
                    }
                }
            }
        }

        // Replicate any duplicate token IDs from their first-populated slot.
        if distinct.count < tokenIDs.count {
            for (slot, id) in tokenIDs.enumerated() {
                let firstSlot = firstSlotByID[id]!
                if slot != firstSlot {
                    memcpy(
                        base.advanced(by: slot * rowBytes),
                        base.advanced(by: firstSlot * rowBytes),
                        rowBytes)
                }
            }
        }

        return GGMLEmbeddingRowsBuffer(
            ggmlType: embeddingType,
            tokenIDs: tokenIDs,
            cols: embeddingCols,
            rowBytes: rowBytes,
            payloadBytes: payloadBytes,
            buffer: buffer,
            region: region)
    }

    // MARK: - EXPB v3 Descriptors & Shared GGMLExpertSlabPool Factory

    /// Builds ordered ``GGMLExpertLayerDescriptor``s for layers
    /// `0..<config.numberOfLayers`, ready to pass to ``GGMLExpertSlabPool``.
    public func expertLayerDescriptors() throws -> [GGMLExpertLayerDescriptor] {
        var descriptors = [GGMLExpertLayerDescriptor]()
        descriptors.reserveCapacity(config.numberOfLayers)
        for layer in 0..<config.numberOfLayers {
            let unit = DeepSeekV41GGMLManifest.layerUnit(layer)
            let file = try manifest.expertBundleFile(unit: unit)
            guard let layout = expertBundles[unit] else {
                throw DeepSeekV41Error.experts("\(unit) is missing its opened EXPB v3 bundle layout")
            }
            descriptors.append(
                GGMLExpertLayerDescriptor(
                    layer: layer,
                    unitID: unit,
                    layout: layout,
                    reference: reference(file.path)))
        }
        return descriptors
    }

    /// Creates a shared ``GGMLExpertSlabPool`` bound to this container's `EXPB`
    /// v3 files and ``fileAccess`` (supporting both streaming SLRU and automatic
    /// full-residency fast path when `width == config.routedExpertCount`).
    public func makeExpertSlabPool(
        device: MTLDevice? = MTLCreateSystemDefaultDevice(),
        width: Int,
        queueDepth: Int = 4,
        verifiesDigests: Bool = false,
        bypassesFileCache: Bool = false,
        usesUBCVictimCache: Bool = false,
        ubcVictimCacheConfiguration: UBCVictimCache.Configuration? = nil,
        cachePolicy: ExpertCachePolicy = .slru,
        preloadFullResidency: Bool = false
    ) throws -> GGMLExpertSlabPool {
        try GGMLExpertSlabPool(
            device: device,
            layers: try expertLayerDescriptors(),
            width: width,
            minimumWidth: Swift.min(width, config.expertsPerToken),
            queueDepth: queueDepth,
            fileAccess: fileAccess,
            verifiesDigests: verifiesDigests,
            bypassesFileCache: bypassesFileCache,
            usesUBCVictimCache: usesUBCVictimCache,
            ubcVictimCacheConfiguration: ubcVictimCacheConfiguration,
            cachePolicy: cachePolicy,
            preloadFullResidency: preloadFullResidency)
    }

    // MARK: - Split MNRNENG1 v3 IQ4_NL Engram Reads -> MTLBuffer

    /// Reads the requested layer-local Engram rows from the split `MNRNENG1` v3
    /// file for `layer`, serving warm pages from the bounded host LRU cache and
    /// reading cold distinct 4 KiB pages ascending (in parallel when `>= 4`).
    public func readEngramRows(
        layer: Int, rows: [UInt64]
    ) throws -> [EngramRowPageContainer.GGMLRow] {
        guard let layout = engramLayouts[layer] else {
            throw DeepSeekV41Error.engram("layer \(layer) has no split MNRNENG1 v3 Engram table")
        }
        guard !rows.isEmpty else { return [] }
        let locations = try rows.map { try layout.locate(row: $0) }
        let sortedOffsets = Array(Set(locations.map(\.pageOffset))).sorted()
        var localPageOfOffset = [UInt64: Int](minimumCapacity: sortedOffsets.count)
        for (idx, off) in sortedOffsets.enumerated() {
            localPageOfOffset[off] = idx
        }
        let pageBytes = layout.pageBytes
        let (pagesTotalBytes, pagesOverflow) = sortedOffsets.count.multipliedReportingOverflow(
            by: pageBytes)
        guard !pagesOverflow else {
            throw DeepSeekV41Error.engram("engram pages staging byte size overflows Int")
        }
        var pageScratch = [UInt8](repeating: 0, count: pagesTotalBytes)
        try pageScratch.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) throws -> Void in
            guard let base = raw.baseAddress else { return }
            try fillEngramPages(layer: layer, sortedOffsets: sortedOffsets, into: base)
        }
        let rowBytes = layout.rowBytes
        var out = [EngramRowPageContainer.GGMLRow]()
        out.reserveCapacity(rows.count)
        for (index, loc) in locations.enumerated() {
            let localPage = localPageOfOffset[loc.pageOffset]!
            let start = localPage * pageBytes + loc.rowOffsetInPage
            out.append(
                EngramRowPageContainer.GGMLRow(
                    row: rows[index],
                    bytes: Array(pageScratch[start..<(start + rowBytes)])))
        }
        return out
    }

    /// Reads `rows` from `layer`'s split `MNRNENG1` v3 `IQ4_NL` file and packs
    /// their raw GGML bytes contiguously into a page-aligned `MTLBuffer` ready
    /// for ``GGMLQuantMetalKernels/encodeGatherRows`` (`pageBytes: 0, rowsPerPage: 0`).
    public func loadEngramRowsBuffer(
        layer: Int,
        rows: [UInt64],
        device: MTLDevice
    ) throws -> GGMLEngramRowsBuffer {
        guard let layout = engramLayouts[layer] else {
            throw DeepSeekV41Error.engram("layer \(layer) has no split MNRNENG1 v3 Engram table")
        }
        guard !rows.isEmpty else {
            throw DeepSeekV41Error.engram("loadEngramRowsBuffer requires at least one row")
        }
        let fetched = try readEngramRows(layer: layer, rows: rows)
        let rowBytes = layout.rowBytes
        let (payloadBytes, mulOverflow) = fetched.count.multipliedReportingOverflow(by: rowBytes)
        guard !mulOverflow else {
            throw DeepSeekV41Error.engram("engram rows byte size overflows Int")
        }
        let (buffer, region) = try Self.allocateMetalBuffer(
            device: device, byteCount: payloadBytes,
            kind: "v41GgmlEngramRows",
            label: "minirun.v41.ggml.engram\(layer).rows")
        for (index, item) in fetched.enumerated() {
            let dst = region.pointer.advanced(by: index * rowBytes)
            item.bytes.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
                guard let src = raw.baseAddress else { return }
                memcpy(dst, src, rowBytes)
            }
        }
        return GGMLEngramRowsBuffer(
            ggmlType: layout.ggmlType,
            rows: rows,
            rowValues: layout.rowValues,
            rowBytes: rowBytes,
            payloadBytes: payloadBytes,
            buffer: buffer,
            region: region)
    }

    /// Reads every distinct 4 KiB `MNRNENG1` v3 page touched by `rows` of
    /// `layer` verbatim into one page-aligned `MTLBuffer` and writes the
    /// corresponding `UInt32` local row indices into a second `MTLBuffer` for
    /// zero-copy GPU gather via ``GGMLQuantMetalKernels/encodeGatherRows``
    /// (`pageBytes: layout.pageBytes`, `rowsPerPage: layout.rowsPerPage`).
    public func loadEngramPagesBuffer(
        layer: Int,
        forRows rows: [UInt64],
        device: MTLDevice
    ) throws -> GGMLEngramPagesBuffer {
        guard let layout = engramLayouts[layer], let path = engramFilePaths[layer] else {
            throw DeepSeekV41Error.engram("layer \(layer) has no split MNRNENG1 v3 Engram table")
        }
        guard !rows.isEmpty else {
            throw DeepSeekV41Error.engram("loadEngramPagesBuffer requires at least one row")
        }
        let locations = try rows.map { try layout.locate(row: $0) }
        let sortedOffsets = Array(Set(locations.map(\.pageOffset))).sorted()
        var localPageOfOffset = [UInt64: Int](minimumCapacity: sortedOffsets.count)
        for (idx, off) in sortedOffsets.enumerated() {
            localPageOfOffset[off] = idx
        }

        let pageBytes = layout.pageBytes
        let (pagesTotalBytes, pagesMulOverflow) = sortedOffsets.count.multipliedReportingOverflow(
            by: pageBytes)
        let (indicesBytes, idxMulOverflow) = rows.count.multipliedReportingOverflow(
            by: MemoryLayout<UInt32>.stride)
        let (maxLocalIndex, maxIdxOverflow) = sortedOffsets.count.multipliedReportingOverflow(
            by: layout.rowsPerPage)
        guard !pagesMulOverflow, !idxMulOverflow, !maxIdxOverflow,
            maxLocalIndex <= Int(UInt32.max)
        else {
            throw DeepSeekV41Error.engram("engram paged gather buffer geometry overflows")
        }

        let (pagesBuffer, pagesRegion) = try Self.allocateMetalBuffer(
            device: device, byteCount: pagesTotalBytes,
            kind: "v41GgmlEngramPages",
            label: "minirun.v41.ggml.engram\(layer).pages")

        try fillEngramPages(
            layer: layer,
            sortedOffsets: sortedOffsets,
            into: pagesRegion.pointer)

        let (indicesBuffer, indicesRegion) = try Self.allocateMetalBuffer(
            device: device, byteCount: indicesBytes,
            kind: "v41GgmlEngramRowIndices",
            label: "minirun.v41.ggml.engram\(layer).row_indices")

        let rowBytes = layout.rowBytes
        let rowsPerPage = layout.rowsPerPage
        let indexPtr = indicesRegion.pointer.bindMemory(to: UInt32.self, capacity: rows.count)
        for (i, loc) in locations.enumerated() {
            let localPage = localPageOfOffset[loc.pageOffset]!
            let within = loc.rowOffsetInPage / rowBytes
            indexPtr[i] = UInt32(localPage * rowsPerPage + within)
        }

        return GGMLEngramPagesBuffer(
            ggmlType: layout.ggmlType,
            rows: rows,
            pageCount: sortedOffsets.count,
            pageBytes: pageBytes,
            rowsPerPage: rowsPerPage,
            rowValues: layout.rowValues,
            rowBytes: rowBytes,
            pagesBuffer: pagesBuffer,
            pagesRegion: pagesRegion,
            rowIndicesBuffer: indicesBuffer,
            rowIndicesRegion: indicesRegion)
    }

    private func fillEngramPages(
        layer: Int,
        sortedOffsets: [UInt64],
        into pagesBase: UnsafeMutableRawPointer
    ) throws {
        guard let layout = engramLayouts[layer], let path = engramFilePaths[layer] else {
            throw DeepSeekV41Error.engram("layer \(layer) has no split MNRNENG1 v3 Engram table")
        }
        try readEngramHook?(layer)
        let pageBytes = layout.pageBytes
        var misses = [(slot: Int, offset: UInt64)]()
        let fd: Int32 = try engramLock.withLock {
            guard let descriptor = engramDescriptors[layer], descriptor >= 0 else {
                throw DeepSeekV41Error.engram("engram row-page descriptor for layer \(layer) is closed")
            }
            let cache = engramPageCaches[layer]
            for (index, fileOffset) in sortedOffsets.enumerated() {
                if isEngramCacheEnabled,
                    let cache,
                    cache.copyIfHit(
                        key: fileOffset,
                        into: pagesBase.advanced(by: index * pageBytes))
                {
                    continue
                }
                misses.append((slot: index, offset: fileOffset))
            }
            return descriptor
        }

        guard !misses.isEmpty else { return }

        let started = MonotonicClock.now()
        if misses.count >= 4 {
            try Self.parallelReadBlocks(
                descriptor: fd,
                path: path,
                blockBytes: pageBytes,
                base: pagesBase,
                items: misses)
        } else {
            for item in misses {
                try Self.readExactly(
                    descriptor: fd,
                    path: path,
                    offset: item.offset,
                    length: pageBytes,
                    into: pagesBase.advanced(by: item.slot * pageBytes))
            }
        }
        reads.record(
            .engram, bytes: misses.count * pageBytes, reads: misses.count,
            seconds: MonotonicClock.seconds(since: started))

        if isEngramCacheEnabled {
            engramLock.withLock {
                if let cache = engramPageCaches[layer] {
                    for item in misses {
                        cache.insert(
                            key: item.offset,
                            from: pagesBase.advanced(by: item.slot * pageBytes))
                    }
                }
            }
        }
    }

    // MARK: - Private Helpers

    private func readMetadataFile(_ relPath: String) throws -> Data {
        guard DeepSeekV41GGMLManifest.isSafeRelativePath(relPath) else {
            throw DeepSeekV41Error.artifact("unsafe metadata file path '\(relPath)'")
        }
        return try fileAccess.withDescriptor(reference(relPath)) { descriptor in
            var status = stat()
            guard fstat(descriptor, &status) == 0 else {
                throw StorageCoreError.posix(operation: "fstat", path: relPath, code: errno)
            }
            let length = Int(max(status.st_size, 0))
            var data = Data(count: length)
            try data.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) throws -> Void in
                guard let base = raw.baseAddress, length > 0 else { return }
                try Self.readExactly(
                    descriptor: descriptor, path: relPath, offset: 0,
                    length: length, into: base)
            }
            return data
        }
    }

    private static func statFileBytes(
        fileAccess: ModelFileAccess, ref: String, path: String
    ) throws -> UInt64 {
        try fileAccess.withDescriptor(ref) { descriptor in
            var status = stat()
            guard fstat(descriptor, &status) == 0 else {
                throw StorageCoreError.posix(operation: "fstat", path: path, code: errno)
            }
            return UInt64(max(status.st_size, 0))
        }
    }

    private static func openGGMLBundle(
        _ file: DeepSeekV41GGMLManifest.File, fileAccess: ModelFileAccess, prefix: String
    ) throws -> ExpertBundleContainer.GGMLLayout {
        guard let stated = file.expertBundle else {
            throw DeepSeekV41Error.experts("\(file.path) is not an EXPB v3 bundle")
        }
        let layout = try fileAccess.withDescriptor(prefix + file.path) { descriptor in
            try ExpertBundleContainer.openGGML(fileDescriptor: descriptor, path: file.path)
        }
        guard Int(layout.formatVersion) == stated.formatVersion,
            layout.expertCount == stated.experts,
            layout.bundlePayloadBytes == stated.bundlePayloadBytes,
            layout.bundleStride == stated.bundleStride,
            layout.firstBundleOffset == stated.firstBundleOffset
        else {
            throw DeepSeekV41Error.experts(
                "\(file.path)'s EXPB v3 header layout does not match the manifest")
        }
        for slot in ExpertBundleContainer.ProjectionSlot.allCases {
            let actual = layout.projection(slot)
            guard let expected = stated.projections[slot.name] else {
                throw DeepSeekV41Error.experts("\(file.path): manifest misses projection \(slot.name)")
            }
            guard actual.ggmlType == expected.ggmlType,
                actual.rows == expected.rows,
                actual.cols == expected.cols,
                actual.offsetInBundle == expected.offsetInBundle,
                actual.payloadBytes == expected.payloadBytes
            else {
                throw DeepSeekV41Error.experts(
                    "\(file.path)'s \(slot.name) projection header does not match the manifest")
            }
        }
        return layout
    }

    private static func checkedAdd(_ lhs: UInt64, _ rhs: UInt64, label: String) throws -> UInt64 {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        guard !overflow else {
            throw DeepSeekV41Error.artifact("\(label) byte budget overflows UInt64")
        }
        return sum
    }

    private static func checkedPageAlignedByteCount(
        _ rawBytes: Int,
        pageSize: Int = CleanFileMapping.pageSize
    ) -> Int? {
        guard pageSize > 0, rawBytes > 0 else { return nil }
        let (padded, overflow) = rawBytes.addingReportingOverflow(pageSize - 1)
        guard !overflow else { return nil }
        return (padded / pageSize) * pageSize
    }

    private static func pageAlignedByteCount(_ rawBytes: Int) -> Int {
        let page = Int(vm_page_size)
        let clamped = Swift.max(1, rawBytes)
        let (padded, overflow) = clamped.addingReportingOverflow(page - 1)
        return overflow ? Int.max - (Int.max % page) : (padded / page) * page
    }

    private static func pageAlignedByteCount(_ rawBytes: UInt64) -> UInt64 {
        let page = UInt64(vm_page_size)
        let clamped = Swift.max(1, rawBytes)
        let (padded, overflow) = clamped.addingReportingOverflow(page - 1)
        return overflow ? UInt64.max - (UInt64.max % page) : (padded / page) * page
    }

    private static func mapCleanMetalBuffer(
        descriptor: Int32,
        offset: UInt64,
        byteCount: Int,
        device: MTLDevice,
        kind: String,
        label: String
    ) throws -> (buffer: MTLBuffer, region: LockableRegion)? {
        let segment = CleanFileMapping.Segment(offset: offset, bytes: byteCount)
        guard CleanFileMapping.stitchable([segment]) else { return nil }
        guard byteCount <= device.maxBufferLength else { return nil }
        guard let mapped = try CleanFileMapping.map(descriptor: descriptor, segments: [segment]) else {
            return nil
        }
        _ = madvise(mapped.pointer, mapped.byteCount, MADV_WILLNEED)
        let region = LockableRegion(
            pointer: mapped.pointer,
            byteCount: mapped.byteCount,
            kind: kind,
            release: { (pointer: UnsafeMutableRawPointer, count: Int) -> Void in
                CleanFileMapping.unmap(pointer, byteCount: count)
            })
        guard let buffer = device.makeBuffer(
            bytesNoCopy: region.pointer,
            length: region.byteCount,
            options: .storageModeShared,
            deallocator: { (_: UnsafeMutableRawPointer, _: Int) -> Void in
                region.free()
            })
        else {
            region.free()
            return nil
        }
        buffer.label = label
        return (buffer, region)
    }

    private static func allocateMetalBuffer(
        device: MTLDevice, byteCount: Int, kind: String, label: String
    ) throws -> (buffer: MTLBuffer, region: LockableRegion) {
        let alignedBytes = pageAlignedByteCount(byteCount)
        guard alignedBytes <= device.maxBufferLength else {
            throw DeepSeekV41Error.artifact(
                "\(label) (\(alignedBytes) B) exceeds device maxBufferLength (\(device.maxBufferLength) B)")
        }
        guard let region = LockableRegion.anonymous(byteCount: alignedBytes, kind: kind) else {
            throw DeepSeekV41Error.artifact(
                "failed to allocate \(alignedBytes)-byte anonymous region for \(label)")
        }
        guard let buffer = device.makeBuffer(
            bytesNoCopy: region.pointer,
            length: region.byteCount,
            options: .storageModeShared,
            deallocator: { (_: UnsafeMutableRawPointer, _: Int) -> Void in
                region.free()
            })
        else {
            region.free()
            throw DeepSeekV41Error.artifact(
                "failed to wrap \(region.byteCount)-byte Metal buffer for \(label)")
        }
        buffer.label = label
        return (buffer, region)
    }

    private static func setNoCache(_ descriptor: Int32, path: String) throws {
        if fcntl(descriptor, F_NOCACHE, 1) == -1 {
            let code = errno
            if code != ENOTSUP && code != EINVAL {
                throw StorageCoreError.posix(operation: "fcntl(F_NOCACHE)", path: path, code: code)
            }
        }
    }

    private struct UncheckedMutablePointer: @unchecked Sendable {
        let base: UnsafeMutableRawPointer
    }

    private final class FirstErrorBox: @unchecked Sendable {
        private let lock = NSLock()
        private var firstError: Error?

        var hasError: Bool {
            lock.withLock { firstError != nil }
        }

        func record(_ error: Error) {
            lock.withLock {
                if firstError == nil {
                    firstError = error
                }
            }
        }

        func take() -> Error? {
            lock.withLock { firstError }
        }
    }

    private static func parallelReadBlocks(
        descriptor: Int32,
        path: String,
        blockBytes: Int,
        base: UnsafeMutableRawPointer,
        items: [(slot: Int, offset: UInt64)]
    ) throws {
        let count = items.count
        let workerCount = Swift.min(8, count)
        let ptrBox = UncheckedMutablePointer(base: base)
        let errorBox = FirstErrorBox()
        let baseChunk = count / workerCount
        let extra = count % workerCount

        DispatchQueue.concurrentPerform(iterations: workerCount) { (worker: Int) -> Void in
            let start = worker * baseChunk + Swift.min(worker, extra)
            let end = start + baseChunk + (worker < extra ? 1 : 0)
            for idx in start..<end {
                if errorBox.hasError { return }
                let item = items[idx]
                do {
                    try Self.readExactly(
                        descriptor: descriptor,
                        path: path,
                        offset: item.offset,
                        length: blockBytes,
                        into: ptrBox.base.advanced(by: item.slot * blockBytes))
                } catch {
                    errorBox.record(error)
                    return
                }
            }
        }

        if let firstError = errorBox.take() {
            throw firstError
        }
    }

    private static func readExactly(
        descriptor: Int32, path: String, offset: UInt64, length: Int,
        into destination: UnsafeMutableRawPointer
    ) throws {
        guard length >= 0, let start = off_t(exactly: offset) else {
            throw DeepSeekV41Error.artifact("\(path): unrepresentable offset \(offset)")
        }
        var done = 0
        while done < length {
            let got = pread(
                descriptor, destination.advanced(by: done), length - done, start + off_t(done))
            if got < 0 {
                if errno == EINTR { continue }
                throw StorageCoreError.posix(operation: "pread", path: path, code: errno)
            }
            guard got > 0 else {
                throw StorageCoreError.shortTransfer(
                    operation: "pread", path: path, offset: offset + UInt64(done),
                    expected: length - done, actual: 0)
            }
            done += got
        }
    }
}

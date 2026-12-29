import Darwin
import Foundation
import Metal
import StorageCore

/// One raw GGML/BF16/F32 tensor view backed by either a page-aligned read-only
/// clean file mapping (``CleanFileMapping``) or an anonymous ``LockableRegion``
/// wrapped zero-copy as an `MTLBuffer`.
///
/// Zero BF16 dequantization inflation: bytes are either mapped read-only from
/// the container's 16 KiB-aligned stream on internal non-removable storage or
/// `pread` verbatim into an anonymous Metal buffer, and when the `MTLBuffer` is
/// released its deallocator deterministically `munmap`s the pages.
public struct GGMLTensorBuffer: @unchecked Sendable {
    public let tensor: Qwen4Manifest.Tensor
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
/// otherwise), with zero-copy per-tensor ``GGMLTensorBuffer`` views at their
/// exact 16 KiB-aligned file offsets.
public struct GGMLUnitStreamBuffer: @unchecked Sendable {
    public let unit: String
    public let filePath: String
    public let buffer: MTLBuffer
    public let region: LockableRegion
    public let byteCount: Int
    public let tensors: [String: GGMLTensorBuffer]
    /// True when backed by a clean read-only file mapping (`PROT_READ`, `MAP_SHARED`).
    public let isCleanMapped: Bool

    public func tensor(_ name: String) throws -> GGMLTensorBuffer {
        guard let view = tensors[name] else {
            throw Qwen4Error.artifact("unit \(unit) stream has no tensor \(name)")
        }
        return view
    }
}

/// A contiguous row slice (or full resident image) of the output head
/// (`output.weight`) backed by a page-aligned `MTLBuffer` (clean read-only
/// ``CleanFileMapping`` for full resident heads on internal non-removable
/// storage, or bounded anonymous `pread` for windows and external storage).
public struct GGMLHeadWindowBuffer: @unchecked Sendable {
    public let ggmlType: GGMLQuantType
    public let rowStart: Int
    public let rowCount: Int
    public let cols: Int
    public let rowBytes: Int
    public let payloadBytes: Int
    public let buffer: MTLBuffer
    public let region: LockableRegion
    /// True when backed by a clean read-only file mapping (`PROT_READ`, `MAP_SHARED`).
    public let isCleanMapped: Bool
}

/// Contiguous token embedding rows read from `token_embd.weight` directly into
/// a page-aligned `MTLBuffer`.
public struct GGMLEmbeddingRowsBuffer: @unchecked Sendable {
    public let ggmlType: GGMLQuantType
    public let tokenIDs: [Int]
    public let cols: Int
    public let rowBytes: Int
    public let payloadBytes: Int
    public let buffer: MTLBuffer
    public let region: LockableRegion
}

/// Contiguous raw GGML n-gram rows (`Q8_0`, `IQ4_NL`, or `BF16`) read from an
/// `MNRNENG1` v3 file and packed into a page-aligned `MTLBuffer` ready for
/// ``GGMLQuantMetalKernels/encodeGatherRows`` (`pageBytes: 0, rowsPerPage: 0`).
public struct GGMLEngramRowsBuffer: @unchecked Sendable {
    public let ggmlType: GGMLQuantType
    public let rows: [UInt64]
    public let rowValues: Int
    public let rowBytes: Int
    public let payloadBytes: Int
    public let buffer: MTLBuffer
    public let region: LockableRegion
}

/// Raw 4 KiB `MNRNENG1` v3 pages read verbatim into a page-aligned `MTLBuffer`,
/// paired with a `UInt32` local-row-index `MTLBuffer`, ready for zero-copy
/// GPU gather via ``GGMLQuantMetalKernels/encodeGatherRows`` with
/// `pageBytes: layout.pageBytes, rowsPerPage: layout.rowsPerPage`.
public struct GGMLEngramPagesBuffer: @unchecked Sendable {
    public let ggmlType: GGMLQuantType
    public let rows: [UInt64]
    public let pageCount: Int
    public let pageBytes: Int
    public let rowsPerPage: Int
    public let rowValues: Int
    public let rowBytes: Int
    /// Contiguous raw pages `[pageCount * pageBytes]` read directly from disk.
    public let pagesBuffer: MTLBuffer
    public let pagesRegion: LockableRegion
    /// `UInt32` local row index `localPage * rowsPerPage + slotInPage` for each
    /// entry in ``rows``.
    public let rowIndicesBuffer: MTLBuffer
    public let rowIndicesRegion: LockableRegion
}

/// Exact deterministic byte-budget accounting for a `format_version: 3`
/// (`layout: "gguf"`) Qwen4 GSQ-RCO container with zero BF16 dense inflation.
public struct Qwen4GGMLMemoryBudget: Sendable, Equatable {
    /// On-disk 16 KiB-aligned dense stream bytes per unit (`layerNN`, `global00`, `mtpNN`).
    public let streamBytesByUnit: [String: UInt64]
    /// Sum of all deterministic stream files (zero BF16 dequantization inflation).
    public let totalDenseStreamBytes: UInt64
    /// Exact page-aligned `MTLBuffer` bytes for the full `Q6_K` output head.
    public let headBufferBytes: UInt64
    /// Exact `width * bundleStride` `MTLBuffer` bytes per routed-expert layer.
    public let expertSlabBytesByLayer: [Int: UInt64]
    /// Sum of ``expertSlabBytesByLayer`` across all routed-expert layers.
    public let totalExpertSlabBytes: UInt64
    /// On-disk size of the `MNRNENG1` v3 n-gram row-page table (streamed per token by default).
    public let engramFileBytes: UInt64
    /// Exact total resident Metal buffer bytes for the requested configuration.
    public let totalResidentBytes: UInt64
}

/// Zero-MLX container loader for `qwen4_moe_container` `format_version: 3`
/// (`layout: "gguf"`) GSQ-RCO containers.
///
/// Opens and validates `config.json`, `manifest.json`, `tiktoken.model`, all
/// 16 KiB-aligned deterministic streams, the `Q6_K` output head, every `EXPB`
/// v3 heterogeneous routed-expert bundle, and the `MNRNENG1` v3 n-gram
/// row-page table. Reads weights directly into page-aligned `MTLBuffer`s via
/// bounded `pread` with zero BF16 dense inflation and zero MLX dependency.
public final class Qwen4GGMLContainer: @unchecked Sendable {
    /// Required byte alignment of every tensor in a v3 deterministic stream.
    public static let streamAlignment = 16_384
    /// Default value for ``isPLECacheEnabled`` (`MINIRUN_GGML_PLE_CACHE=0|1`, default `1`).
    public static var defaultEnablePLECache: Bool {
        ProcessInfo.processInfo.environment["MINIRUN_GGML_PLE_CACHE"] != "0"
    }
    /// Maximum host-memory byte budget for the pages in the bounded PLE n-gram LRU cache (`4 MiB`).
    public static let maxEngramCacheBytes = 4 * 1024 * 1024
    /// Maximum number of cached n-gram pages (`1,024` 4 KiB pages = `4 MiB`).
    public static let maxEngramCachePages = 1_024
    /// Maximum host-memory byte budget for the rows in the bounded embedding LRU cache (`1 MiB`).
    public static let maxEmbeddingCacheBytes = 1 * 1024 * 1024
    /// Maximum number of cached embedding rows (`256` 4 KiB rows = `1 MiB`).
    public static let maxEmbeddingCacheRows = 256

    public let config: Qwen4Config
    public let manifest: Qwen4Manifest
    public var behaviour: Qwen4ArtifactBehaviour { manifest.behaviour }
    public let fileAccess: ModelFileAccess
    public let isOnInternalNonRemovableStorage: Bool
    /// Whether bounded LRU caching is active for PLE n-gram pages (`<= 4 MiB`)
    /// and token embedding rows (`<= 1 MiB`).
    public let isPLECacheEnabled: Bool
    /// Host-heap bytes the PLE n-gram and embedding LRU caches allocate, index
    /// and allocator rounding included (`0` when ``isPLECacheEnabled`` is
    /// `false`). Both caches allocate once, so this is also their upper bound.
    public let pleHostCacheBudgetBytes: Int
    public let reads = Qwen4ReadCounter()
    public let ngramGeometry: Qwen4NGramGeometry

    /// Validated `EXPB` v3 layouts keyed by unit (`"layer00"`, ..., `"mtp00"`).
    public let expertBundles: [String: ExpertBundleContainer.GGMLLayout]
    /// MTP units carrying `EXPB` v3 routed experts (e.g. `["mtp00"]` or `[]`).
    public let mtpExpertUnits: [String]
    /// All routed-expert units in layer order: trunk decoder layers, then MTP units.
    public var routedExpertUnits: [String] {
        (0..<config.numberOfLayers).map(Qwen4Manifest.layerUnit) + mtpExpertUnits
    }

    /// Validated `MNRNENG1` v3 n-gram row-page layout and relative file path.
    public let engramLayout: EngramRowPageContainer.GGMLLayout
    public let engramFilePath: String

    /// Validated output head (`output.weight`) tensor descriptor and geometry.
    public let headTensor: Qwen4Manifest.Tensor
    public let headFilePath: String
    public let headOffset: UInt64
    public let headType: GGMLQuantType
    public let headRows: Int
    public let headCols: Int
    public let headRowBytes: Int

    /// Validated token embedding (`token_embd.weight`) tensor descriptor and geometry.
    public let embeddingTensor: Qwen4Manifest.Tensor
    public let embeddingFilePath: String
    public let embeddingOffset: UInt64
    public let embeddingType: GGMLQuantType
    public let embeddingRows: Int
    public let embeddingCols: Int
    public let embeddingRowBytes: Int

    /// File reference for `tiktoken.model` passed to ``fileAccess``.
    public var tiktokenModelReference: String { reference("tiktoken.model") }

    private let prefix: String
    private let engramLock = NSLock()
    private var engramDescriptor: Int32
    private let engramPageCache: ByteBlockLRUCache<UInt64>
    private let embeddingLock = NSLock()
    private var embeddingDescriptor: Int32
    private let embeddingRowCache: ByteBlockLRUCache<Int>

    public static func isInternalNonRemovableStorage(_ directory: URL) -> Bool {
        CleanFileMapping.isInternalNonRemovableStorage(directory)
    }

    /// Opens a `format_version: 3` container on a local filesystem directory.
    public convenience init(
        directory: URL,
        enablePLECache: Bool = Qwen4GGMLContainer.defaultEnablePLECache
    ) throws {
        let root = directory.standardizedFileURL.path
        try self.init(
            config: try Data(contentsOf: directory.appendingPathComponent("config.json")),
            manifest: try Data(contentsOf: directory.appendingPathComponent("manifest.json")),
            fileAccess: .filesystem,
            referencePrefix: root.hasSuffix("/") ? root : root + "/",
            storageDirectory: directory,
            enablePLECache: enablePLECache)
    }

    /// Opens and validates a `format_version: 3` container through `fileAccess`.
    public init(
        config configData: Data,
        manifest manifestData: Data,
        fileAccess: ModelFileAccess,
        referencePrefix: String,
        storageDirectory: URL? = nil,
        enablePLECache: Bool = Qwen4GGMLContainer.defaultEnablePLECache
    ) throws {
        let config = try Qwen4Config(json: configData)
        let manifest = try Qwen4Manifest(json: manifestData)
        guard config.isGGUF else {
            throw Qwen4Error.artifact(
                "Qwen4GGMLContainer requires quantization.mode == 'gguf', got '\(config.layout.rawValue)'")
        }
        guard manifest.isGGUF else {
            throw Qwen4Error.artifact(
                "Qwen4GGMLContainer requires format_version 3 (layout 'gguf'), got v\(manifest.containerFormatVersion) (\(manifest.layout.rawValue))")
        }
        try manifest.validate(against: config)

        guard let storedMultipliers = manifest.ngram.multipliers else {
            throw Qwen4Error.artifact("v3 GGUF manifest is missing model.ngram.multipliers")
        }
        let ngramGeometry = try Qwen4NGramGeometry(
            config: config, explicitMultipliers: storedMultipliers)

        // 1. Validate every payload file path is safe, exists with its exact
        //    declared byte size, and stream files are 16 KiB-aligned multiples.
        for file in manifest.files.values {
            guard Qwen4Manifest.isSafeRelativePath(file.path) else {
                throw Qwen4Error.artifact("unsafe container-relative file path '\(file.path)'")
            }
            if file.kind == "stream" {
                guard file.bytes % UInt64(Self.streamAlignment) == 0 else {
                    throw Qwen4Error.artifact(
                        "\(file.path) stream length \(file.bytes) B is not a multiple of \(Self.streamAlignment) B")
                }
            }
            let size = try fileAccess.withDescriptor(referencePrefix + file.path) { descriptor in
                var status = stat()
                guard fstat(descriptor, &status) == 0 else {
                    throw StorageCoreError.posix(operation: "fstat", path: file.path, code: errno)
                }
                return UInt64(max(status.st_size, 0))
            }
            guard size == file.bytes else {
                throw Qwen4Error.artifact(
                    "\(file.path) is \(size) B; the manifest says \(file.bytes) B")
            }
        }

        // 2. Validate tiktoken.model exists (and matches declared metadata size when present).
        let tiktokenSize = try fileAccess.withDescriptor(referencePrefix + "tiktoken.model") {
            descriptor in
            var status = stat()
            guard fstat(descriptor, &status) == 0 else {
                throw StorageCoreError.posix(
                    operation: "fstat", path: "tiktoken.model", code: errno)
            }
            return UInt64(max(status.st_size, 0))
        }
        if let metaTiktoken = manifest.metadataFiles["tiktoken.model"],
            tiktokenSize != metaTiktoken.bytes
        {
            throw Qwen4Error.artifact(
                "tiktoken.model is \(tiktokenSize) B; manifest metadata_files says \(metaTiktoken.bytes) B")
        }

        // 3. Validate every stream tensor's 16 KiB alignment, bounds, and GGML byte size.
        for tensor in manifest.tensors.values {
            guard let ggmlType = tensor.ggmlType, let ggmlDims = tensor.ggmlDims,
                !ggmlDims.isEmpty
            else {
                throw Qwen4Error.artifact(
                    "\(tensor.name) is missing ggml_type or ggml_dims in v3 manifest")
            }
            let cols = ggmlDims[0]
            let rows = try Self.checkedRowCount(ggmlDims: ggmlDims, tensorName: tensor.name)
            let expectedBytes: Int
            do {
                expectedBytes = try ggmlType.matrixBytes(rows: rows, cols: cols)
            } catch {
                throw Qwen4Error.artifact(
                    "\(tensor.name) has invalid GGML geometry \(ggmlType.name) \(ggmlDims): \(error)")
            }
            guard tensor.bytes == expectedBytes else {
                throw Qwen4Error.artifact(
                    "\(tensor.name) declares \(tensor.bytes) B, expected \(expectedBytes) B for \(ggmlType.name) \(ggmlDims)")
            }
            if case .stream(let filePath, let offset) = tensor.placement {
                guard offset % UInt64(Self.streamAlignment) == 0 else {
                    throw Qwen4Error.artifact(
                        "\(tensor.name) stream offset \(offset) is not \(Self.streamAlignment)-byte aligned")
                }
                guard let file = manifest.files[filePath] else {
                    throw Qwen4Error.artifact("\(tensor.name) references missing file \(filePath)")
                }
                let (end, overflow) = offset.addingReportingOverflow(UInt64(tensor.bytes))
                guard !overflow, end <= file.bytes else {
                    throw Qwen4Error.artifact(
                        "\(tensor.name) [\(offset) ..< \(offset)+\(tensor.bytes)] exceeds \(filePath) (\(file.bytes) B)")
                }
            }
        }

        // 4. Validate output head (output.weight) and embedding (token_embd.weight).
        let headTensor = try manifest.tensor("output.weight")
        guard case .stream(let headFilePath, let headOffset) = headTensor.placement,
            let headType = headTensor.ggmlType,
            let headDims = headTensor.ggmlDims,
            headDims.count == 2,
            headDims[0] == config.hiddenSize,
            headDims[1] == config.vocabularySize
        else {
            throw Qwen4Error.artifact(
                "output.weight must be a 2-D [\(config.hiddenSize), \(config.vocabularySize)] stream tensor")
        }
        let headRowBytes = try headType.rowBytes(cols: headDims[0])

        let embTensor = try manifest.tensor("token_embd.weight")
        guard case .stream(let embFilePath, let embOffset) = embTensor.placement,
            let embType = embTensor.ggmlType,
            let embDims = embTensor.ggmlDims,
            embDims.count == 2,
            embDims[0] == config.hiddenSize,
            embDims[1] == config.vocabularySize
        else {
            throw Qwen4Error.artifact(
                "token_embd.weight must be a 2-D [\(config.hiddenSize), \(config.vocabularySize)] stream tensor")
        }
        let embRowBytes = try embType.rowBytes(cols: embDims[0])

        // 5. Open and verify every EXPB v3 header against manifest.
        var bundles = [String: ExpertBundleContainer.GGMLLayout]()
        for layer in 0..<config.numberOfLayers {
            let unit = Qwen4Manifest.layerUnit(layer)
            guard let file = manifest.ggmlBundleFile(unit: unit) else {
                throw Qwen4Error.artifact("\(unit) is missing EXPB v3 bundle in manifest")
            }
            let layout = try Self.openGGMLBundle(
                file, fileAccess: fileAccess, prefix: referencePrefix)
            guard layout.expertCount == config.routedExpertCount else {
                throw Qwen4Error.artifact(
                    "\(file.path) holds \(layout.expertCount) experts; config expects \(config.routedExpertCount)")
            }
            bundles[unit] = layout
        }
        var mtpUnits = [String]()
        for unit in manifest.mtpUnits {
            guard let file = manifest.ggmlBundleFile(unit: unit) else {
                throw Qwen4Error.artifact("MTP unit \(unit) is missing EXPB v3 bundle in manifest")
            }
            let layout = try Self.openGGMLBundle(
                file, fileAccess: fileAccess, prefix: referencePrefix)
            guard layout.expertCount == config.routedExpertCount else {
                throw Qwen4Error.artifact(
                    "\(file.path) holds \(layout.expertCount) experts; config expects \(config.routedExpertCount)")
            }
            bundles[unit] = layout
            mtpUnits.append(unit)
        }

        // 6. Open and verify MNRNENG1 v3 n-gram row-page header against manifest.
        let engramFile = try manifest.engramRowPageFile()
        guard let engramSpec = engramFile.engramRowPage else {
            throw Qwen4Error.artifact("\(engramFile.path) has no engram_rowpage descriptor")
        }
        let engramFD = try fileAccess.open(referencePrefix + engramFile.path)
        let openedEngramLayout: EngramRowPageContainer.GGMLLayout
        do {
            openedEngramLayout = try EngramRowPageContainer.openGGML(
                fileDescriptor: engramFD, path: engramFile.path)
            guard openedEngramLayout.ggmlType == engramSpec.ggmlType,
                openedEngramLayout.tableRows == engramSpec.tableRows,
                openedEngramLayout.rowBase == engramSpec.rowBase,
                openedEngramLayout.partRows == engramSpec.partRows,
                openedEngramLayout.rowValues == engramSpec.rowValues,
                openedEngramLayout.rowBytes == engramSpec.rowBytes,
                openedEngramLayout.pageBytes == engramSpec.pageBytes,
                openedEngramLayout.rowsPerPage == engramSpec.rowsPerPage,
                openedEngramLayout.pageCount == engramSpec.pages,
                openedEngramLayout.partIndex == engramSpec.partIndex
            else {
                throw Qwen4Error.artifact(
                    "\(engramFile.path) MNRNENG1 v3 header disagrees with manifest")
            }
        } catch {
            _ = Darwin.close(engramFD)
            throw error
        }

        let embeddingFD: Int32
        do {
            embeddingFD = try fileAccess.open(referencePrefix + embFilePath)
        } catch {
            _ = Darwin.close(engramFD)
            throw error
        }

        let engramCacheCapacity = enablePLECache
            ? Swift.min(
                Self.maxEngramCachePages,
                Self.maxEngramCacheBytes / Swift.max(1, openedEngramLayout.pageBytes))
            : 0
        let embeddingCacheCapacity = enablePLECache
            ? Swift.min(
                Self.maxEmbeddingCacheRows,
                Self.maxEmbeddingCacheBytes / Swift.max(1, embRowBytes))
            : 0

        self.config = config
        self.manifest = manifest
        self.fileAccess = fileAccess
        self.isOnInternalNonRemovableStorage =
            storageDirectory.map(Self.isInternalNonRemovableStorage) ?? false
        self.isPLECacheEnabled = enablePLECache
        self.pleHostCacheBudgetBytes =
            ByteBlockLRUCache<UInt64>.allocatedBytes(
                capacity: engramCacheCapacity, blockBytes: openedEngramLayout.pageBytes)
            + ByteBlockLRUCache<Int>.allocatedBytes(
                capacity: embeddingCacheCapacity, blockBytes: embRowBytes)
        self.prefix = referencePrefix
        self.ngramGeometry = ngramGeometry
        self.expertBundles = bundles
        self.mtpExpertUnits = mtpUnits
        self.engramLayout = openedEngramLayout
        self.engramFilePath = engramFile.path
        self.engramDescriptor = engramFD
        self.engramPageCache = ByteBlockLRUCache<UInt64>(
            capacity: engramCacheCapacity, blockBytes: openedEngramLayout.pageBytes)
        self.headTensor = headTensor
        self.headFilePath = headFilePath
        self.headOffset = headOffset
        self.headType = headType
        self.headRows = headDims[1]
        self.headCols = headDims[0]
        self.headRowBytes = headRowBytes
        self.embeddingTensor = embTensor
        self.embeddingFilePath = embFilePath
        self.embeddingOffset = embOffset
        self.embeddingType = embType
        self.embeddingRows = embDims[1]
        self.embeddingCols = embDims[0]
        self.embeddingRowBytes = embRowBytes
        self.embeddingDescriptor = embeddingFD
        self.embeddingRowCache = ByteBlockLRUCache<Int>(
            capacity: embeddingCacheCapacity, blockBytes: embRowBytes)
    }

    deinit {
        engramLock.lock()
        let efd = engramDescriptor
        engramDescriptor = -1
        engramLock.unlock()
        if efd >= 0 {
            _ = Darwin.close(efd)
        }
        embeddingLock.lock()
        let mfd = embeddingDescriptor
        embeddingDescriptor = -1
        embeddingLock.unlock()
        if mfd >= 0 {
            _ = Darwin.close(mfd)
        }
    }

    /// Current live entry counts and byte footprints of the bounded PLE n-gram
    /// and embedding LRU caches (for tests and diagnostics).
    internal var pleCacheStats: (
        engramPages: Int, engramBytes: Int, engramCapacity: Int,
        embeddingRows: Int, embeddingBytes: Int, embeddingCapacity: Int
    ) {
        let (ep, eb, ec) = engramLock.withLock {
            (engramPageCache.count, engramPageCache.residentBytes, engramPageCache.capacity)
        }
        let (er, erb, erc) = embeddingLock.withLock {
            (embeddingRowCache.count, embeddingRowCache.residentBytes, embeddingRowCache.capacity)
        }
        return (ep, eb, ec, er, erb, erc)
    }

    /// The reference ``fileAccess`` opens for a container-relative manifest path.
    public func reference(_ path: String) -> String { prefix + path }

    // MARK: - Tokenizer

    /// Reads the raw `tiktoken.model` bytes through ``fileAccess``.
    public func readTiktokenModelData() throws -> Data {
        try fileAccess.withDescriptor(tiktokenModelReference) { descriptor in
            var status = stat()
            guard fstat(descriptor, &status) == 0 else {
                throw StorageCoreError.posix(
                    operation: "fstat", path: "tiktoken.model", code: errno)
            }
            let length = Int(max(status.st_size, 0))
            var data = Data(count: length)
            try data.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) throws -> Void in
                guard let base = raw.baseAddress, length > 0 else { return }
                try Self.readExactly(
                    descriptor: descriptor, path: "tiktoken.model", offset: 0,
                    length: length, into: base)
            }
            return data
        }
    }

    /// Loads `Qwen4Tokenizer` from the container's `tiktoken.model`.
    ///
    /// - Parameter allowSlice: pass `false` (default) for full 248,044-token
    ///   production containers; pass `true` for reduced-vocabulary synthetic
    ///   test containers (e.g. 264 base tokens).
    public func loadTokenizer(allowSlice: Bool = false) throws -> Qwen4Tokenizer {
        let data = try readTiktokenModelData()
        return allowSlice ? try Qwen4Tokenizer(slice: data) : try Qwen4Tokenizer(data: data)
    }

    // MARK: - Deterministic Byte-Budget Accounting

    /// Computes exact deterministic Metal buffer memory requirements for this
    /// container at `expertSlabWidth` experts per layer, with zero BF16 dense
    /// inflation.
    public func byteBudget(
        expertSlabWidth: Int,
        includesResidentHead: Bool = true,
        includesResidentEngram: Bool = false
    ) throws -> Qwen4GGMLMemoryBudget {
        var streamByUnit = [String: UInt64]()
        var totalStreams: UInt64 = 0
        for file in manifest.files.values
        where file.kind == "stream" && file.path != headFilePath {
            let aligned = Self.pageAlignedByteCount(file.bytes)
            streamByUnit[file.unit, default: 0] += aligned
            totalStreams += aligned
        }

        let headPageAligned = UInt64(Self.pageAlignedByteCount(headTensor.bytes))

        let descriptors = try expertLayerDescriptors()
        var slabByLayer = [Int: UInt64]()
        var totalSlabs: UInt64 = 0
        for desc in descriptors {
            let bytes = UInt64(try desc.slabBufferBytes(width: expertSlabWidth))
            slabByLayer[desc.layer] = bytes
            totalSlabs += bytes
        }

        let engramDiskBytes = engramLayout.totalBytes
        var totalResident = totalStreams + totalSlabs
        if includesResidentHead {
            totalResident += headPageAligned
        }
        if includesResidentEngram {
            totalResident += Self.pageAlignedByteCount(engramLayout.payloadBytes)
        }

        return Qwen4GGMLMemoryBudget(
            streamBytesByUnit: streamByUnit,
            totalDenseStreamBytes: totalStreams,
            headBufferBytes: headPageAligned,
            expertSlabBytesByLayer: slabByLayer,
            totalExpertSlabBytes: totalSlabs,
            engramFileBytes: engramDiskBytes,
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
            case .stream(let filePath, let offset) = tensor.placement,
            let file = manifest.files[filePath],
            let aligned = Self.checkedPageAlignedByteCount(tensor.bytes, pageSize: pageSize)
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
            let aligned = Self.checkedPageAlignedByteCount(headTensor.bytes, pageSize: pageSize)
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
        category: Qwen4ReadCounter.Category = .layerDense,
        uncached: Bool = false
    ) throws -> GGMLTensorBuffer {
        let loaded = try loadStreamTensors(
            [name], device: device, category: category, uncached: uncached)
        guard let result = loaded[name] else {
            throw Qwen4Error.artifact("tensor \(name) was not loaded")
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
        category: Qwen4ReadCounter.Category = .layerDense,
        uncached: Bool = false
    ) throws -> [String: GGMLTensorBuffer] {
        var byFile = [String: [(tensor: Qwen4Manifest.Tensor, offset: UInt64)]]()
        for name in names {
            let tensor = try manifest.tensor(name)
            guard case .stream(let file, let offset) = tensor.placement else {
                throw Qwen4Error.artifact("\(name) is not in a deterministic stream")
            }
            byFile[file, default: []].append((tensor, offset))
        }

        var result = [String: GGMLTensorBuffer]()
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
                    guard let ggmlType = tensor.ggmlType, let ggmlDims = tensor.ggmlDims else {
                        throw Qwen4Error.artifact("\(tensor.name) is missing GGML metadata")
                    }
                    let rows = try Self.checkedRowCount(
                        ggmlDims: ggmlDims, tensorName: tensor.name)

                    if allowsCleanMap,
                        let fileBytes = fileEntry?.bytes,
                        let aligned = Self.checkedPageAlignedByteCount(tensor.bytes),
                        !item.offset.addingReportingOverflow(UInt64(aligned)).overflow,
                        item.offset + UInt64(aligned) <= fileBytes,
                        let mapped = try Self.mapCleanMetalBuffer(
                            descriptor: descriptor,
                            offset: item.offset,
                            byteCount: aligned,
                            device: device,
                            kind: "ggmlStreamTensor",
                            label: "minirun.ggml.tensor.\(tensor.name)")
                    {
                        result[tensor.name] = GGMLTensorBuffer(
                            tensor: tensor,
                            ggmlType: ggmlType,
                            ggmlDims: ggmlDims,
                            buffer: mapped.buffer,
                            byteOffset: 0,
                            byteCount: tensor.bytes,
                            region: mapped.region,
                            rows: rows,
                            isCleanMapped: true)
                        continue
                    }

                    let (buffer, region) = try Self.allocateMetalBuffer(
                        device: device, byteCount: tensor.bytes,
                        kind: "ggmlStreamTensor",
                        label: "minirun.ggml.tensor.\(tensor.name)")
                    let started = MonotonicClock.now()
                    try Self.readExactly(
                        descriptor: descriptor, path: file, offset: item.offset,
                        length: tensor.bytes, into: region.pointer)
                    reads.record(
                        category, bytes: tensor.bytes, reads: 1,
                        seconds: MonotonicClock.seconds(since: started))
                    result[tensor.name] = GGMLTensorBuffer(
                        tensor: tensor,
                        ggmlType: ggmlType,
                        ggmlDims: ggmlDims,
                        buffer: buffer,
                        byteOffset: 0,
                        byteCount: tensor.bytes,
                        region: region,
                        rows: rows,
                        isCleanMapped: false)
                }
            }
        }
        return result
    }

    /// Loads an entire unit's deterministic stream (`<unit>/<unit>-deterministic.bin`)
    /// into ONE page-aligned `MTLBuffer`, returning zero-copy ``GGMLTensorBuffer``
    /// views at each tensor's exact 16 KiB-aligned offset.
    ///
    /// On local internal non-removable storage when `!uncached`, maps the file
    /// read-only via ``CleanFileMapping`` (`PROT_READ`, `MAP_SHARED`) so its
    /// pages remain clean outside dirty `phys_footprint`; falls back cleanly to
    /// a single contiguous anonymous `pread` on external storage, when
    /// `uncached == true`, or when the mapping is ineligible or declined.
    public func loadUnitStream(
        unit: String,
        device: MTLDevice,
        category: Qwen4ReadCounter.Category = .layerDense,
        uncached: Bool = false
    ) throws -> GGMLUnitStreamBuffer {
        let file = try manifest.streamFile(unit: unit)
        guard let length = Int(exactly: file.bytes), length > 0 else {
            throw Qwen4Error.artifact("\(file.path) byte length \(file.bytes) is invalid")
        }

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
                    kind: "ggmlUnitStream",
                    label: "minirun.ggml.stream.\(unit)")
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
                kind: "ggmlUnitStream",
                label: "minirun.ggml.stream.\(unit)")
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
                category, bytes: length, reads: 1,
                seconds: MonotonicClock.seconds(since: started))
        }

        var views = [String: GGMLTensorBuffer]()
        for tensor in manifest.streamTensors(unit: unit) {
            guard case .stream(let path, let offset) = tensor.placement, path == file.path else {
                continue
            }
            guard let ggmlType = tensor.ggmlType, let ggmlDims = tensor.ggmlDims else {
                throw Qwen4Error.artifact("\(tensor.name) is missing GGML metadata")
            }
            let rows = try Self.checkedRowCount(ggmlDims: ggmlDims, tensorName: tensor.name)
            views[tensor.name] = GGMLTensorBuffer(
                tensor: tensor,
                ggmlType: ggmlType,
                ggmlDims: ggmlDims,
                buffer: buffer,
                byteOffset: Int(offset),
                byteCount: tensor.bytes,
                region: region,
                rows: rows,
                isCleanMapped: isCleanMapped)
        }
        return GGMLUnitStreamBuffer(
            unit: unit,
            filePath: file.path,
            buffer: buffer,
            region: region,
            byteCount: length,
            tensors: views,
            isCleanMapped: isCleanMapped)
    }

    // MARK: - Q6_K Output Head Windows -> MTLBuffer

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
            throw Qwen4Error.operatorInput(
                "head window rowStart=\(rowStart) rowCount=\(rowCount) is outside 0..<\(headRows)")
        }
        let (payloadBytes, mulOverflow) = rowCount.multipliedReportingOverflow(by: headRowBytes)
        let (startBytes, startOverflow) = UInt64(rowStart).multipliedReportingOverflow(
            by: UInt64(headRowBytes))
        let (fileOffset, offOverflow) = headOffset.addingReportingOverflow(startBytes)
        guard !mulOverflow, !startOverflow, !offOverflow else {
            throw Qwen4Error.artifact("head window byte offset overflows")
        }

        let (buffer, region) = try Self.allocateMetalBuffer(
            device: device, byteCount: payloadBytes,
            kind: "ggmlHeadWindow",
            label: "minirun.ggml.head.\(rowStart)_\(rowCount)")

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

    /// Loads the entire `Q6_K` output head (`output.weight`) into one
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
                throw Qwen4Error.artifact("full head byte size overflows Int")
            }
            if let alignedBytes = Self.checkedPageAlignedByteCount(payloadBytes) {
                let mapped = try fileAccess.withDescriptor(reference(headFilePath)) {
                    (descriptor: Int32) throws -> (buffer: MTLBuffer, region: LockableRegion)? in
                    try Self.mapCleanMetalBuffer(
                        descriptor: descriptor,
                        offset: headOffset,
                        byteCount: alignedBytes,
                        device: device,
                        kind: "ggmlHeadFull",
                        label: "minirun.ggml.head.0_\(headRows)")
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

    // MARK: - Token Embedding Rows -> MTLBuffer

    /// Reads the raw embedding rows for `tokenIDs` from `token_embd.weight`
    /// directly into a caller-provided `.storageModeShared` `MTLBuffer` with
    /// zero per-call `vm_allocate`/`MTLBuffer` churn, using the persistent
    /// embedding file descriptor and bounded `<= 1 MiB` LRU row cache.
    public func loadEmbeddingRows(
        _ tokenIDs: [Int],
        into buffer: MTLBuffer
    ) throws {
        guard !tokenIDs.isEmpty else {
            throw Qwen4Error.operatorInput("loadEmbeddingRows requires at least one token ID")
        }
        for id in tokenIDs {
            guard (0..<embeddingRows).contains(id) else {
                throw Qwen4Error.operatorInput(
                    "token \(id) is outside 0..<\(embeddingRows) embedding vocabulary")
            }
        }
        let (payloadBytes, mulOverflow) = tokenIDs.count.multipliedReportingOverflow(
            by: embeddingRowBytes)
        guard !mulOverflow else {
            throw Qwen4Error.operatorInput("embedding rows byte size overflows Int")
        }
        guard buffer.length >= payloadBytes else {
            throw Qwen4Error.operatorInput(
                "embedding staging buffer (\(buffer.length) B) is smaller than \(payloadBytes) B")
        }
        try fillEmbeddingRows(tokenIDs, into: buffer.contents())
    }

    /// Reads the raw embedding rows for `tokenIDs` from `token_embd.weight`
    /// directly into a contiguous page-aligned `MTLBuffer`.
    public func loadEmbeddingRows(
        _ tokenIDs: [Int],
        device: MTLDevice
    ) throws -> GGMLEmbeddingRowsBuffer {
        guard !tokenIDs.isEmpty else {
            throw Qwen4Error.operatorInput("loadEmbeddingRows requires at least one token ID")
        }
        for id in tokenIDs {
            guard (0..<embeddingRows).contains(id) else {
                throw Qwen4Error.operatorInput(
                    "token \(id) is outside 0..<\(embeddingRows) embedding vocabulary")
            }
        }
        let (payloadBytes, mulOverflow) = tokenIDs.count.multipliedReportingOverflow(
            by: embeddingRowBytes)
        guard !mulOverflow else {
            throw Qwen4Error.operatorInput("embedding rows byte size overflows Int")
        }
        let (buffer, region) = try Self.allocateMetalBuffer(
            device: device, byteCount: payloadBytes,
            kind: "ggmlEmbeddingRows",
            label: "minirun.ggml.embedding_rows")
        try fillEmbeddingRows(tokenIDs, into: region.pointer)

        return GGMLEmbeddingRowsBuffer(
            ggmlType: embeddingType,
            tokenIDs: tokenIDs,
            cols: embeddingCols,
            rowBytes: embeddingRowBytes,
            payloadBytes: payloadBytes,
            buffer: buffer,
            region: region)
    }

    private func fillEmbeddingRows(
        _ tokenIDs: [Int],
        into base: UnsafeMutableRawPointer
    ) throws {
        // Deduplicate token IDs while tracking the first output slot for each distinct ID.
        var firstSlotByID = [Int: Int](minimumCapacity: tokenIDs.count)
        var distinct = [(id: Int, slot: Int)]()
        distinct.reserveCapacity(tokenIDs.count)
        for (slot, id) in tokenIDs.enumerated() {
            if firstSlotByID[id] == nil {
                firstSlotByID[id] = slot
                distinct.append((id: id, slot: slot))
            }
        }

        let rowBytes = embeddingRowBytes
        var misses = [(id: Int, slot: Int, offset: UInt64)]()
        let fd: Int32 = try embeddingLock.withLock {
            guard embeddingDescriptor >= 0 else {
                throw Qwen4Error.artifact("embedding descriptor is closed")
            }
            for item in distinct {
                let dst = base.advanced(by: item.slot * rowBytes)
                if isPLECacheEnabled, embeddingRowCache.copyIfHit(key: item.id, into: dst) {
                    continue
                }
                let offset = embeddingOffset + UInt64(item.id) * UInt64(rowBytes)
                misses.append((id: item.id, slot: item.slot, offset: offset))
            }
            return embeddingDescriptor
        }

        if !misses.isEmpty {
            misses.sort { (a: (id: Int, slot: Int, offset: UInt64), b: (id: Int, slot: Int, offset: UInt64)) -> Bool in
                a.offset < b.offset
            }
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
                        descriptor: fd,
                        path: embeddingFilePath,
                        offset: item.offset,
                        length: rowBytes,
                        into: base.advanced(by: item.slot * rowBytes))
                }
            }
            reads.record(
                .embedding, bytes: misses.count * rowBytes, reads: misses.count,
                seconds: MonotonicClock.seconds(since: started))

            if isPLECacheEnabled {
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
    }

    // MARK: - EXPB v3 Descriptors & Slab Pool Factory

    /// Builds ordered ``GGMLExpertLayerDescriptor``s for all routed-expert units
    /// (trunk decoder layers followed by any MTP units), ready to pass to
    /// ``GGMLExpertSlabPool``.
    public func expertLayerDescriptors() throws -> [GGMLExpertLayerDescriptor] {
        var descriptors = [GGMLExpertLayerDescriptor]()
        descriptors.reserveCapacity(routedExpertUnits.count)
        for (layer, unit) in routedExpertUnits.enumerated() {
            guard let layout = expertBundles[unit],
                let file = manifest.ggmlBundleFile(unit: unit)
            else {
                throw Qwen4Error.artifact("\(unit) is missing its EXPB v3 bundle layout")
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

    /// Creates a shared ``GGMLExpertSlabPool`` bound to this container's `EXPB` v3
    /// files and ``fileAccess``.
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

    // MARK: - MNRNENG1 v3 PLE N-Gram Row-Page Reads -> MTLBuffer

    /// Reads the requested global n-gram rows from the `MNRNENG1` v3 file
    /// (served from the bounded `<= 4 MiB` LRU page cache when warm, with
    /// parallel `pread` for cold multi-page misses).
    public func readEngramRows(_ rows: [UInt64]) throws -> [EngramRowPageContainer.GGMLRow] {
        guard !rows.isEmpty else { return [] }
        let locations = try rows.map { try engramLayout.locate(row: $0) }
        let sortedOffsets = Array(Set(locations.map(\.pageOffset))).sorted()
        var localPageOfOffset = [UInt64: Int](minimumCapacity: sortedOffsets.count)
        for (idx, off) in sortedOffsets.enumerated() {
            localPageOfOffset[off] = idx
        }
        let pageBytes = engramLayout.pageBytes
        let rowBytes = engramLayout.rowBytes
        var pageScratch = [UInt8](repeating: 0, count: sortedOffsets.count * pageBytes)
        try pageScratch.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) throws -> Void in
            guard let base = raw.baseAddress else { return }
            try fillEngramPages(sortedOffsets: sortedOffsets, into: base)
        }
        return locations.enumerated().map {
            (idx: Int, loc: EngramRowPageContainer.GGMLRowLocation) -> EngramRowPageContainer.GGMLRow in
            let pageIdx = localPageOfOffset[loc.pageOffset]!
            let start = pageIdx * pageBytes + loc.rowOffsetInPage
            return EngramRowPageContainer.GGMLRow(
                row: rows[idx],
                bytes: Array(pageScratch[start..<(start + rowBytes)]))
        }
    }

    /// Reads `rows` from the `MNRNENG1` v3 file and packs their raw GGML bytes
    /// directly into a caller-provided `.storageModeShared` `MTLBuffer` with
    /// zero per-call `vm_allocate`/`MTLBuffer` churn.
    @discardableResult
    public func loadEngramRows(
        _ rows: [UInt64],
        into buffer: MTLBuffer
    ) throws -> Int {
        guard !rows.isEmpty else {
            throw Qwen4Error.ngram("loadEngramRows requires at least one row")
        }
        let rowBytes = engramLayout.rowBytes
        let (payloadBytes, mulOverflow) = rows.count.multipliedReportingOverflow(by: rowBytes)
        guard !mulOverflow else {
            throw Qwen4Error.ngram("engram rows byte size overflows Int")
        }
        guard buffer.length >= payloadBytes else {
            throw Qwen4Error.ngram(
                "engram row staging buffer (\(buffer.length) B) is smaller than \(payloadBytes) B")
        }
        let fetched = try readEngramRows(rows)
        let dstBase = buffer.contents()
        for (index, item) in fetched.enumerated() {
            let dst = dstBase.advanced(by: index * rowBytes)
            item.bytes.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
                guard let src = raw.baseAddress else { return }
                memcpy(dst, src, rowBytes)
            }
        }
        return fetched.count
    }

    /// Reads `rows` from the `MNRNENG1` v3 file and packs their raw GGML bytes
    /// contiguously into a page-aligned `MTLBuffer` ready for
    /// ``GGMLQuantMetalKernels/encodeGatherRows`` (`pageBytes: 0, rowsPerPage: 0`).
    public func loadEngramRowsBuffer(
        _ rows: [UInt64],
        device: MTLDevice
    ) throws -> GGMLEngramRowsBuffer {
        guard !rows.isEmpty else {
            throw Qwen4Error.ngram("loadEngramRowsBuffer requires at least one row")
        }
        let rowBytes = engramLayout.rowBytes
        let (payloadBytes, mulOverflow) = rows.count.multipliedReportingOverflow(by: rowBytes)
        guard !mulOverflow else {
            throw Qwen4Error.ngram("engram rows byte size overflows Int")
        }
        let (buffer, region) = try Self.allocateMetalBuffer(
            device: device, byteCount: payloadBytes,
            kind: "ggmlEngramRows",
            label: "minirun.ggml.engram_rows")
        _ = try loadEngramRows(rows, into: buffer)
        return GGMLEngramRowsBuffer(
            ggmlType: engramLayout.ggmlType,
            rows: rows,
            rowValues: engramLayout.rowValues,
            rowBytes: rowBytes,
            payloadBytes: payloadBytes,
            buffer: buffer,
            region: region)
    }

    /// Reads every distinct 4 KiB `MNRNENG1` v3 page touched by `rows` directly
    /// into caller-provided `.storageModeShared` staging buffers (`pagesBuffer`
    /// and `indicesBuffer`) with zero per-call `vm_allocate`/`MTLBuffer` churn,
    /// serving warm hits from the bounded `<= 4 MiB` LRU page cache and reading
    /// cold multi-page misses (`>= 4` pages) in parallel (`<= 8` workers).
    public func loadEngramPages(
        forRows rows: [UInt64],
        intoPages pagesBuffer: MTLBuffer,
        intoIndices indicesBuffer: MTLBuffer
    ) throws -> (pageCount: Int, rowCount: Int) {
        guard !rows.isEmpty else {
            throw Qwen4Error.ngram("loadEngramPages requires at least one row")
        }
        let locations = try rows.map { try engramLayout.locate(row: $0) }
        let sortedOffsets = Array(Set(locations.map(\.pageOffset))).sorted()
        let pageBytes = engramLayout.pageBytes
        let (pagesTotalBytes, pagesOverflow) = sortedOffsets.count.multipliedReportingOverflow(
            by: pageBytes)
        let (indicesBytes, idxOverflow) = rows.count.multipliedReportingOverflow(
            by: MemoryLayout<UInt32>.stride)
        guard !pagesOverflow, !idxOverflow else {
            throw Qwen4Error.ngram("engram pages or indices byte size overflows Int")
        }
        guard pagesBuffer.length >= pagesTotalBytes else {
            throw Qwen4Error.ngram(
                "engram pages staging buffer (\(pagesBuffer.length) B) is smaller than \(pagesTotalBytes) B")
        }
        guard indicesBuffer.length >= indicesBytes else {
            throw Qwen4Error.ngram(
                "engram indices staging buffer (\(indicesBuffer.length) B) is smaller than \(indicesBytes) B")
        }

        try fillEngramPagesAndIndices(
            locations: locations,
            sortedOffsets: sortedOffsets,
            pagesBase: pagesBuffer.contents(),
            indicesBase: indicesBuffer.contents())
        return (pageCount: sortedOffsets.count, rowCount: rows.count)
    }

    /// Reads every distinct 4 KiB `MNRNENG1` v3 page touched by `rows` verbatim
    /// into one page-aligned `MTLBuffer` and writes the corresponding `UInt32`
    /// local row indices into a second `MTLBuffer` for zero-copy GPU gather via
    /// ``GGMLQuantMetalKernels/encodeGatherRows`` (`pageBytes: engramLayout.pageBytes`,
    /// `rowsPerPage: engramLayout.rowsPerPage`).
    public func loadEngramPagesBuffer(
        forRows rows: [UInt64],
        device: MTLDevice
    ) throws -> GGMLEngramPagesBuffer {
        guard !rows.isEmpty else {
            throw Qwen4Error.ngram("loadEngramPagesBuffer requires at least one row")
        }
        let locations = try rows.map { try engramLayout.locate(row: $0) }
        let sortedOffsets = Array(Set(locations.map(\.pageOffset))).sorted()

        let pageBytes = engramLayout.pageBytes
        let (pagesTotalBytes, pagesOverflow) = sortedOffsets.count.multipliedReportingOverflow(
            by: pageBytes)
        let (indicesBytes, idxOverflow) = rows.count.multipliedReportingOverflow(
            by: MemoryLayout<UInt32>.stride)
        guard !pagesOverflow, !idxOverflow else {
            throw Qwen4Error.ngram("engram pages or indices byte size overflows Int")
        }
        let (pagesBuffer, pagesRegion) = try Self.allocateMetalBuffer(
            device: device, byteCount: pagesTotalBytes,
            kind: "ggmlEngramPages",
            label: "minirun.ggml.engram_pages")

        let (indicesBuffer, indicesRegion) = try Self.allocateMetalBuffer(
            device: device, byteCount: indicesBytes,
            kind: "ggmlEngramRowIndices",
            label: "minirun.ggml.engram_row_indices")

        try fillEngramPagesAndIndices(
            locations: locations,
            sortedOffsets: sortedOffsets,
            pagesBase: pagesRegion.pointer,
            indicesBase: indicesRegion.pointer)

        return GGMLEngramPagesBuffer(
            ggmlType: engramLayout.ggmlType,
            rows: rows,
            pageCount: sortedOffsets.count,
            pageBytes: pageBytes,
            rowsPerPage: engramLayout.rowsPerPage,
            rowValues: engramLayout.rowValues,
            rowBytes: engramLayout.rowBytes,
            pagesBuffer: pagesBuffer,
            pagesRegion: pagesRegion,
            rowIndicesBuffer: indicesBuffer,
            rowIndicesRegion: indicesRegion)
    }

    private func fillEngramPagesAndIndices(
        locations: [EngramRowPageContainer.GGMLRowLocation],
        sortedOffsets: [UInt64],
        pagesBase: UnsafeMutableRawPointer,
        indicesBase: UnsafeMutableRawPointer
    ) throws {
        var localPageOfOffset = [UInt64: Int](minimumCapacity: sortedOffsets.count)
        for (idx, off) in sortedOffsets.enumerated() {
            localPageOfOffset[off] = idx
        }
        let rowBytes = engramLayout.rowBytes
        let rowsPerPage = engramLayout.rowsPerPage
        let indexPtr = indicesBase.bindMemory(to: UInt32.self, capacity: locations.count)
        for (i, loc) in locations.enumerated() {
            let localPage = localPageOfOffset[loc.pageOffset]!
            let within = loc.rowOffsetInPage / rowBytes
            indexPtr[i] = UInt32(localPage * rowsPerPage + within)
        }
        try fillEngramPages(sortedOffsets: sortedOffsets, into: pagesBase)
    }

    private func fillEngramPages(
        sortedOffsets: [UInt64],
        into pagesBase: UnsafeMutableRawPointer
    ) throws {
        let pageBytes = engramLayout.pageBytes
        var misses = [(slot: Int, offset: UInt64)]()
        let fd: Int32 = try engramLock.withLock {
            guard engramDescriptor >= 0 else {
                throw Qwen4Error.artifact("engram row-page descriptor is closed")
            }
            for (index, fileOffset) in sortedOffsets.enumerated() {
                if isPLECacheEnabled,
                    engramPageCache.copyIfHit(
                        key: fileOffset,
                        into: pagesBase.advanced(by: index * pageBytes))
                {
                    continue
                }
                misses.append((slot: index, offset: fileOffset))
            }
            return engramDescriptor
        }

        guard !misses.isEmpty else { return }

        let started = MonotonicClock.now()
        if misses.count >= 4 {
            try Self.parallelReadBlocks(
                descriptor: fd,
                path: engramFilePath,
                blockBytes: pageBytes,
                base: pagesBase,
                items: misses)
        } else {
            for item in misses {
                try Self.readExactly(
                    descriptor: fd,
                    path: engramFilePath,
                    offset: item.offset,
                    length: pageBytes,
                    into: pagesBase.advanced(by: item.slot * pageBytes))
            }
        }
        reads.record(
            .ngram, bytes: misses.count * pageBytes, reads: misses.count,
            seconds: MonotonicClock.seconds(since: started))

        if isPLECacheEnabled {
            engramLock.withLock {
                for item in misses {
                    engramPageCache.insert(
                        key: item.offset,
                        from: pagesBase.advanced(by: item.slot * pageBytes))
                }
            }
        }
    }

    // MARK: - Private Helpers

    private static func checkedRowCount(ggmlDims: [Int], tensorName: String) throws -> Int {
        guard !ggmlDims.isEmpty else {
            throw Qwen4Error.artifact("\(tensorName) has empty ggml_dims")
        }
        var rows = 1
        for dim in ggmlDims.dropFirst() {
            guard dim > 0 else {
                throw Qwen4Error.artifact("\(tensorName) has non-positive dim \(dim)")
            }
            let (next, overflow) = rows.multipliedReportingOverflow(by: dim)
            guard !overflow else {
                throw Qwen4Error.artifact(
                    "\(tensorName) ggml_dims \(ggmlDims) row count overflows Int")
            }
            rows = next
        }
        return rows
    }

    private static func openGGMLBundle(
        _ file: Qwen4Manifest.File, fileAccess: ModelFileAccess, prefix: String
    ) throws -> ExpertBundleContainer.GGMLLayout {
        guard let stated = file.ggmlBundle else {
            throw Qwen4Error.artifact("\(file.path) is not an EXPB v3 bundle")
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
            throw Qwen4Error.artifact(
                "\(file.path)'s EXPB v3 header layout does not match the manifest")
        }
        for slot in ExpertBundleContainer.ProjectionSlot.allCases {
            let actual = layout.projection(slot)
            guard let expected = stated.projections[slot.name] else {
                throw Qwen4Error.artifact("\(file.path): manifest misses projection \(slot.name)")
            }
            guard actual.ggmlType == expected.ggmlType,
                actual.rows == expected.rows,
                actual.cols == expected.cols,
                actual.offsetInBundle == expected.offsetInBundle,
                actual.payloadBytes == expected.payloadBytes
            else {
                throw Qwen4Error.artifact(
                    "\(file.path)'s \(slot.name) projection header does not match the manifest")
            }
        }
        return layout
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
            throw Qwen4Error.artifact(
                "\(label) (\(alignedBytes) B) exceeds device maxBufferLength (\(device.maxBufferLength) B)")
        }
        guard let region = LockableRegion.anonymous(byteCount: alignedBytes, kind: kind) else {
            throw Qwen4Error.artifact(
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
            throw Qwen4Error.artifact(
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
            throw Qwen4Error.artifact("\(path): unrepresentable offset \(offset)")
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

/// Bounded O(1) fixed-block-size LRU cache (external lock required).
/// The blocks live in one anonymous mapping and the index is reserved up front,
/// so the cache never allocates after `init` and holds no more than
/// ``allocatedBytes(capacity:blockBytes:)``. `malloc` cannot promise that: it
/// takes 5 KiB for a 4 KiB array and may hand out a slab a page too large.
final class ByteBlockLRUCache<Key: Hashable> {
    private struct Node {
        var key: Key
        var prev: Int
        var next: Int
    }

    let capacity: Int
    let blockBytes: Int
    private let slab: UnsafeMutableRawPointer?
    private var nodes: [Node] = []
    private var indexByKey: [Key: Int] = [:]
    private var head: Int = -1
    private var tail: Int = -1

    var count: Int { nodes.count }
    var residentBytes: Int { nodes.count * blockBytes }

    init(capacity: Int, blockBytes: Int) {
        var mapped: UnsafeMutableRawPointer?
        if capacity > 0, blockBytes > 0 {
            mapped = mmap(
                nil, Self.slabBytes(capacity: capacity, blockBytes: blockBytes),
                PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0)
            if mapped == MAP_FAILED { mapped = nil }
        }
        // Without a slab the cache is off and every lookup misses.
        self.slab = mapped
        self.capacity = mapped == nil ? 0 : capacity
        self.blockBytes = mapped == nil ? 0 : blockBytes
        if mapped != nil {
            nodes.reserveCapacity(capacity)
            indexByKey.reserveCapacity(capacity)
        }
    }

    deinit {
        if let slab {
            munmap(slab, Self.slabBytes(capacity: capacity, blockBytes: blockBytes))
        }
    }

    /// Bytes a cache of this shape allocates: whole pages for the slab, and the
    /// index as the allocator rounds it.
    static func allocatedBytes(capacity: Int, blockBytes: Int) -> Int {
        guard capacity > 0, blockBytes > 0 else { return 0 }
        return slabBytes(capacity: capacity, blockBytes: blockBytes)
            + malloc_good_size(arrayHeaderBytes + capacity * MemoryLayout<Node>.stride)
            + indexBytes(entries: capacity)
    }

    /// Bytes this instance holds now: the mapping, the node array as measured,
    /// and the dictionary from its live capacity.
    var measuredAllocatedBytes: Int {
        guard slab != nil else { return 0 }
        let nodeBytes = nodes.withUnsafeBufferPointer { (buffer: UnsafeBufferPointer<Node>) -> Int in
            guard let base = buffer.baseAddress else { return 0 }
            return malloc_size(UnsafeRawPointer(base) - Self.arrayHeaderBytes)
        }
        return Self.slabBytes(capacity: capacity, blockBytes: blockBytes)
            + nodeBytes + Self.indexBytes(entries: indexByKey.capacity)
    }

    private static var pageBytes: Int { Int(getpagesize()) }
    private static var arrayHeaderBytes: Int { 32 }

    private static func slabBytes(capacity: Int, blockBytes: Int) -> Int {
        (capacity * blockBytes + pageBytes - 1) / pageBytes * pageBytes
    }

    /// A Swift dictionary holds a power-of-two bucket count at a load of at
    /// most 3/4, one occupancy bit per bucket, and a header under 128 bytes.
    private static func indexBytes(entries: Int) -> Int {
        var buckets = 1
        while buckets * 3 < entries * 4 { buckets *= 2 }
        let bucketBytes = MemoryLayout<Key>.stride + MemoryLayout<Int>.stride
        return malloc_good_size(128 + buckets / 8 + buckets * bucketBytes)
    }

    func copyIfHit(key: Key, into dst: UnsafeMutableRawPointer) -> Bool {
        guard let slab, let idx = indexByKey[key] else { return false }
        moveToHead(idx)
        memcpy(dst, slab + idx * blockBytes, blockBytes)
        return true
    }

    func insert(key: Key, from src: UnsafeRawPointer) {
        guard let slab else { return }
        let idx: Int
        if let existing = indexByKey[key] {
            idx = existing
            moveToHead(idx)
        } else if nodes.count < capacity {
            idx = nodes.count
            nodes.append(Node(key: key, prev: -1, next: head))
            if head >= 0 {
                nodes[head].prev = idx
            } else {
                tail = idx
            }
            head = idx
            indexByKey[key] = idx
        } else {
            // Evict the least recently used entry and reuse its block.
            idx = tail
            indexByKey.removeValue(forKey: nodes[idx].key)
            nodes[idx].key = key
            indexByKey[key] = idx
            moveToHead(idx)
        }
        memcpy(slab + idx * blockBytes, src, blockBytes)
    }

    private func moveToHead(_ idx: Int) {
        guard idx != head else { return }
        let p = nodes[idx].prev
        let n = nodes[idx].next
        if p >= 0 { nodes[p].next = n }
        if n >= 0 { nodes[n].prev = p }
        if idx == tail { tail = p }
        nodes[idx].prev = -1
        nodes[idx].next = head
        if head >= 0 {
            nodes[head].prev = idx
        } else {
            tail = idx
        }
        head = idx
    }
}

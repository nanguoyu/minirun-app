import Foundation
import Metal
import StorageCore

/// Scalar element type for activations and outputs of ``GGMLQuantMetalKernels``.
public enum GGMLScalarType: UInt32, Sendable, Equatable, Hashable {
    case f32 = 0
    case bf16 = 1

    /// Encoded size of one scalar element in bytes.
    @inline(__always)
    public var byteSize: Int {
        switch self {
        case .f32: return 4
        case .bf16: return 2
        }
    }
}

/// Errors thrown by ``GGMLQuantMetalKernels``.
public enum GGMLQuantKernelError: Error, CustomStringConvertible, LocalizedError, Equatable {
    case metalUnavailable
    case unsupportedQuantType(GGMLQuantType)
    case unsupportedGatherType(GGMLQuantType)
    case nonPositiveDimension(name: String, value: Int)
    case colsNotDivisibleByBlock(type: GGMLQuantType, cols: Int, blockElements: Int)
    case unalignedBufferOffset(name: String, offset: Int, alignment: Int)
    case negativeBufferOffset(name: String, offset: Int)
    case bufferTooSmall(name: String, requiredBytes: Int, actualBytes: Int)
    case invalidPageConfiguration(pageBytes: Int, rowsPerPage: Int, rowBytes: Int)
    case pipelineUnavailable(String)
    case commandBufferFailed(String)

    public var description: String {
        switch self {
        case .metalUnavailable:
            return "GGMLQuantMetalKernels: Metal runtime unavailable or shader library failed to compile"
        case .unsupportedQuantType(let type):
            return "GGMLQuantMetalKernels: unsupported quantized type \(type.name)"
        case .unsupportedGatherType(let type):
            return "GGMLQuantMetalKernels: row-gather supports IQ4_NL and Q8_0 only, got \(type.name)"
        case .nonPositiveDimension(let name, let value):
            return "GGMLQuantMetalKernels: \(name) must be positive, got \(value)"
        case .colsNotDivisibleByBlock(let type, let cols, let blockElements):
            return "GGMLQuantMetalKernels: \(type.name) requires cols (\(cols)) divisible by \(blockElements)"
        case .unalignedBufferOffset(let name, let offset, let alignment):
            return "GGMLQuantMetalKernels: \(name) offset \(offset) must be a multiple of \(alignment)"
        case .negativeBufferOffset(let name, let offset):
            return "GGMLQuantMetalKernels: \(name) offset must be non-negative, got \(offset)"
        case .bufferTooSmall(let name, let requiredBytes, let actualBytes):
            return "GGMLQuantMetalKernels: \(name) requires \(requiredBytes) bytes, buffer has \(actualBytes)"
        case .invalidPageConfiguration(let pageBytes, let rowsPerPage, let rowBytes):
            return "GGMLQuantMetalKernels: invalid page config pageBytes=\(pageBytes) rowsPerPage=\(rowsPerPage) rowBytes=\(rowBytes)"
        case .pipelineUnavailable(let name):
            return "GGMLQuantMetalKernels: pipeline unavailable for \(name)"
        case .commandBufferFailed(let detail):
            return "GGMLQuantMetalKernels: command buffer failed: \(detail)"
        }
    }

    public var errorDescription: String? { description }
}

/// Native Metal kernel library for all 15 quantized ``StorageCore/GGMLQuantType``
/// formats: SIMD-group-parallel `M = 1` matvec, `simdgroup_float8x8` multi-row
/// `M >= 1` matmul, and `IQ4_NL`/`Q8_0` row-gather dequantization.
///
/// Compiled and cached via ``NativeMetalRuntime`` (`MTLBinaryArchive`), with
/// all `IQ*` lookup grids stored in one ~25.2 KiB resident `MTLBuffer`
/// registered in the runtime's `MTLResidencySet`. Hot encode methods perform
/// zero heap allocations, zero locks, and zero dictionary lookups.
public final class GGMLQuantMetalKernels: @unchecked Sendable {
    /// Total byte size of the Metal `GGMLGridTables` struct.
    public static let gridTablesByteCount = 25_808

    /// Minimum row count (`N`) at which `encodeMatvec` selects the multi-row
    /// weight-reuse kernels for `batchSize` in `2...5`.
    public static let denseMultiRowMinRows = 256

    /// Below this many rows a multi-row threadgroup is one SIMD group, so that the few there are spread over all cores.
    private static let denseMultiRowSpreadBelowRows = 512

    /// A `Q8_0` matrix of fewer rows and at least as many columns runs the wide kernels, where four SIMD groups share the
    /// columns of four rows. Decided by shape alone, so one row and five get the same bits; the indexed kernels do not do it.
    /// Rows read in windows of fewer than `wideBelowRows` round differently from the whole matrix: no head is `Q8_0` today.
    static let wideBelowRows = 512
    static let wideMinCols = 4_096
    private static let wideSimdgroups = 4

    /// Shared threadgroup memory required by all 15 `simdgroup_float8x8`
    /// matmul kernels (`64*32*4 + 32*32*4 = 12,288` bytes).
    static let matmulThreadgroupMemoryBytes = 12_288

    private static let flagInputBF16: UInt32 = 1 << 0
    private static let flagOutputBF16: UInt32 = 1 << 1
    private static let flagAccumulate: UInt32 = 1 << 2

    /// Exact ABI-matched tuple for `struct GGMLMatParams` (48 bytes).
    private typealias MatParamsTuple = (
        UInt64, UInt64, UInt64,
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    )

    /// Exact ABI-matched tuple for `struct GGMLIndexedMatParams` (80 bytes, 8-byte aligned).
    private typealias IndexedMatParamsTuple = (
        UInt64, UInt64, UInt64, UInt64, UInt64, UInt64, UInt64,
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    )

    /// Exact ABI-matched tuple for `struct GGMLDedupIndexedMatParams` (112 bytes, 8-byte aligned).
    private typealias DedupIndexedMatParamsTuple = (
        UInt64, UInt64, UInt64, UInt64, UInt64, UInt64,
        UInt64, UInt64, UInt64, UInt64, UInt64,
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    )

    /// Exact ABI-matched tuple for `struct GGMLGatherRowsParams` (48 bytes).
    private typealias GatherParamsTuple = (
        UInt64, UInt64, UInt64,
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    )

    private struct MatvecDispatchConfig {
        let pipeline: MTLComputePipelineState
        let rowsPerSimdgroup: Int
        let simdgroups: Int
        let threadgroupMemoryBytes: Int
    }

    public let device: MTLDevice
    private let library: MTLLibrary
    private let pipelineCache: NativePipelineCache
    /// Single resident `MTLBuffer` holding `GGMLGridTables` (~25.2 KiB).
    /// Callers embedding these kernels onto an existing queue should add this
    /// buffer to their own `NativeResidencySet`; standalone sync execution
    /// helpers lazily create a dedicated queue and register it there.
    public let gridTablesBuffer: MTLBuffer

    private let queueLock = NSLock()
    private var _standaloneQueue: MTLCommandQueue?
    private var _standaloneResidency: NativeResidencySet?

    /// Whether the dense & `lm_head` (`rows >= 256`, `M = 2..5`) multi-row
    /// weight-reuse matvec dispatch is enabled. Controlled by
    /// `MINIRUN_GGML_HEAD_MR=0|1` (default `1`) or the `init` override. Off, it
    /// also selects the `Q5_K` body that is faster for one row.
    public let enableHeadMultiRow: Bool

    // Flat 15-element arrays indexed by `Self.slotIndex(for:)` for O(1)
    // lock-free, allocation-free pipeline dispatch.
    private struct InputTypeDispatchConfig {
        let f32: MatvecDispatchConfig
        let bf16: MatvecDispatchConfig
    }

    private let matvecConfigs: [MatvecDispatchConfig]
    private let indexedMatvecConfigs: [InputTypeDispatchConfig]
    private let dedupIndexedConfigs: [InputTypeDispatchConfig?]
    /// For 2, 3, 4 and 5 input rows.
    private let multiRowConfigs: [[MatvecDispatchConfig]?]
    /// `Q8_0` for 1 to 5 input rows.
    private let wideConfigs: [MatvecDispatchConfig]
    private let matmulPipelines: [MTLComputePipelineState]
    private let gatherIQ4NLPipeline: MTLComputePipelineState
    private let gatherQ80Pipeline: MTLComputePipelineState

    /// Whether the lazy standalone `MTLCommandQueue` has been instantiated.
    public var hasAllocatedCommandQueue: Bool {
        queueLock.withLock { _standaloneQueue != nil }
    }

    /// Lazily-created standalone `MTLCommandQueue` for synchronous `run*` helpers.
    /// Avoids allocating a 2nd queue or 2nd `MTLResidencySet` when this instance
    /// is used solely to encode onto a caller's `MTLComputeCommandEncoder`.
    public var commandQueue: MTLCommandQueue {
        do {
            return try ensureStandaloneQueue()
        } catch {
            fatalError("GGMLQuantMetalKernels: \(error)")
        }
    }

    public var residentBufferBytes: Int { gridTablesBuffer.length }
    public var isResidencySetActive: Bool {
        queueLock.withLock { _standaloneResidency?.isActive ?? false }
    }
    public var residencyAllocationCount: Int {
        queueLock.withLock { _standaloneResidency?.allocationCount ?? 0 }
    }

    /// Pipeline binary-archive telemetry for diagnostics and tests.
    var pipelineCacheStats: NativePipelineCache.Stats { pipelineCache.stats }

    /// Diagnostic helper returning `maxTotalThreadsPerThreadgroup` for a format's
    /// `M = 1` matvec pipeline.
    func matvecMaxThreadsPerThreadgroup(for type: GGMLQuantType) -> Int? {
        guard let slot = Self.slotIndex(for: type) else { return nil }
        return matvecConfigs[slot].pipeline.maxTotalThreadsPerThreadgroup
    }

    /// Diagnostic helper returning `maxTotalThreadsPerThreadgroup` for a format's
    /// multi-row (`M = 2..5`) matvec pipeline, if supported.
    func multiRowMaxThreadsPerThreadgroup(for type: GGMLQuantType, batchSize: Int) -> Int? {
        guard let slot = Self.slotIndex(for: type),
              (2...5).contains(batchSize),
              let configs = multiRowConfigs[slot]
        else {
            return nil
        }
        return configs[batchSize - 2].pipeline.maxTotalThreadsPerThreadgroup
    }

    /// Diagnostic helper returning `maxTotalThreadsPerThreadgroup` for a format's
    /// deduplicated indexed MoE matvec pipeline, if supported.
    func dedupMaxThreadsPerThreadgroup(for type: GGMLQuantType, inputType: GGMLScalarType = .f32) -> Int? {
        guard supportsDeduplicatedIndexedMatvec(type),
              let slot = Self.slotIndex(for: type),
              let cfg = dedupIndexedConfigs[slot]
        else {
            return nil
        }
        return (inputType == .bf16 ? cfg.bf16 : cfg.f32).pipeline.maxTotalThreadsPerThreadgroup
    }

    /// Whether ``encodeDeduplicatedIndexedMatvec`` supports `type` on this
    /// kernel instance with bit-identical arithmetic to ``encodeIndexedMatvec``.
    ///
    /// Supported for all 11 hot formats (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`,
    /// `IQ4_XS`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`);
    /// when `enableHeadMultiRow == false`, `.q5_k` uses the V4.1 single-row
    /// kernel so callers should fall back to ``encodeIndexedMatvec``.
    public func supportsDeduplicatedIndexedMatvec(_ type: GGMLQuantType) -> Bool {
        guard let slot = Self.slotIndex(for: type) else { return false }
        if type == .q5_k && !enableHeadMultiRow { return false }
        return dedupIndexedConfigs[slot] != nil
    }

    /// Compiles (or loads from `MTLBinaryArchive`) the 109 GGML Metal kernels
    /// this instance uses (one of the two `Q5_K` single-row pairs) and uploads
    /// the ~25.2 KiB resident lookup-grid buffer directly on `device` without
    /// allocating an unused `MTLCommandQueue` or `MTLResidencySet`.
    public init(
        device: MTLDevice? = MTLCreateSystemDefaultDevice(),
        pipelineCacheDirectory: URL? = nil,
        enableHeadMultiRow: Bool? = nil
    ) throws {
        let resolvedEnableHeadMR = enableHeadMultiRow
            ?? (ProcessInfo.processInfo.environment["MINIRUN_GGML_HEAD_MR"] != "0")
        guard let resolvedDevice = device else {
            throw GGMLQuantKernelError.metalUnavailable
        }
        let (options, signature) = NativeMetalRuntime.mlxCompileOptions()
        guard let library = try? resolvedDevice.makeLibrary(
            source: GGMLQuantMetalSource.source, options: options)
        else {
            throw GGMLQuantKernelError.metalUnavailable
        }
        let pipelineCache = NativePipelineCache(
            device: resolvedDevice,
            label: "minirun.ggml-quant",
            source: GGMLQuantMetalSource.source,
            compileSignature: signature,
            cacheDirectory: pipelineCacheDirectory)

        guard let gridBuf = resolvedDevice.makeBuffer(
            length: Self.gridTablesByteCount, options: .storageModeShared)
        else {
            throw GGMLQuantKernelError.metalUnavailable
        }
        gridBuf.label = "ggml.grid_tables"
        Self.populateGridTablesBuffer(gridBuf)

        func makePipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw GGMLQuantKernelError.pipelineUnavailable(name)
            }
            do {
                return try pipelineCache.makeComputePipelineState(function: function)
            } catch {
                throw GGMLQuantKernelError.pipelineUnavailable("\(name): \(error)")
            }
        }

        var mvConfigs: [MatvecDispatchConfig] = []
        mvConfigs.reserveCapacity(15)
        var indexedConfigs: [InputTypeDispatchConfig] = []
        indexedConfigs.reserveCapacity(15)
        var dedupConfigs: [InputTypeDispatchConfig?] = []
        dedupConfigs.reserveCapacity(15)
        var mrConfigs: [[MatvecDispatchConfig]?] = []
        mrConfigs.reserveCapacity(15)
        var mmPipelines: [MTLComputePipelineState] = []
        mmPipelines.reserveCapacity(15)

        for spec in Self.kernelSpecs {
            func config(_ name: String, rowsPerSimdgroup: Int, simdgroups: Int, threadgroupMemoryBytes: Int) throws -> MatvecDispatchConfig {
                let pipeline = try makePipeline(name)
                return MatvecDispatchConfig(
                    pipeline: pipeline,
                    rowsPerSimdgroup: rowsPerSimdgroup,
                    simdgroups: Swift.min(simdgroups, Swift.max(1, pipeline.maxTotalThreadsPerThreadgroup / 32)),
                    threadgroupMemoryBytes: threadgroupMemoryBytes)
            }
            func matvec(_ name: String) throws -> MatvecDispatchConfig {
                try config(
                    name, rowsPerSimdgroup: spec.rowsPerSimdgroup, simdgroups: spec.simdgroups,
                    threadgroupMemoryBytes: spec.threadgroupMemoryBytes)
            }
            if spec.type == .q5_k, !resolvedEnableHeadMR {
                mvConfigs.append(try config(
                    "ggml_matvec_\(Self.singleRowQ5KName)", rowsPerSimdgroup: 4, simdgroups: 2, threadgroupMemoryBytes: 0))
                let indexed = try config(
                    "ggml_matvec_indexed_\(Self.singleRowQ5KName)", rowsPerSimdgroup: 4, simdgroups: 2, threadgroupMemoryBytes: 0)
                indexedConfigs.append(InputTypeDispatchConfig(f32: indexed, bf16: indexed))
            } else {
                mvConfigs.append(try matvec("ggml_matvec_\(spec.name)"))
                let indexed = try matvec("ggml_matvec_indexed_\(spec.name)")
                indexedConfigs.append(InputTypeDispatchConfig(
                    f32: indexed, bf16: spec.hotPath ? try matvec("ggml_matvec_indexed_\(spec.name)_bf16") : indexed))
            }
            func dedup(_ input: String) throws -> MatvecDispatchConfig {
                let usesThreadgroupTable = (spec.type == .iq3_xxs)
                return try config(
                    "ggml_matvec_dedup_\(spec.name)_\(input)",
                    rowsPerSimdgroup: usesThreadgroupTable ? spec.rowsPerSimdgroup : Self.dedupRowsPerSimdgroup,
                    simdgroups: Self.dedupSimdgroups,
                    threadgroupMemoryBytes: usesThreadgroupTable ? spec.threadgroupMemoryBytes : 0)
            }
            dedupConfigs.append(spec.hotPath ? InputTypeDispatchConfig(f32: try dedup("f32"), bf16: try dedup("bf16")) : nil)
            mrConfigs.append(spec.multiRow ? try (2...5).map { try matvec("ggml_matvec_mr_\(spec.name)_m\($0)") } : nil)
            mmPipelines.append(try makePipeline("ggml_matmul_\(spec.name)"))
        }

        self.wideConfigs = try (1...5).map { m in
            MatvecDispatchConfig(
                pipeline: try makePipeline("ggml_matvec_wide_q8_0_m\(m)"), rowsPerSimdgroup: 1, simdgroups: Self.wideSimdgroups,
                threadgroupMemoryBytes: 16 * m * Self.wideSimdgroups)
        }
        self.gatherIQ4NLPipeline = try makePipeline("ggml_gather_rows_iq4_nl")
        self.gatherQ80Pipeline = try makePipeline("ggml_gather_rows_q8_0")

        self.device = resolvedDevice
        self.library = library
        self.pipelineCache = pipelineCache
        self.gridTablesBuffer = gridBuf
        self.enableHeadMultiRow = resolvedEnableHeadMR
        self.matvecConfigs = mvConfigs
        self.indexedMatvecConfigs = indexedConfigs
        self.dedupIndexedConfigs = dedupConfigs
        self.multiRowConfigs = mrConfigs
        self.matmulPipelines = mmPipelines
        pipelineCache.flush()
    }

    deinit {
        pipelineCache.flush()
        let (q, res): (MTLCommandQueue?, NativeResidencySet?) = queueLock.withLock {
            let pair = (_standaloneQueue, _standaloneResidency)
            _standaloneQueue = nil
            _standaloneResidency = nil
            return pair
        }
        if let q {
            res?.teardown(from: q)
        }
    }

    private func ensureStandaloneQueue() throws -> MTLCommandQueue {
        queueLock.lock()
        if let existing = _standaloneQueue {
            queueLock.unlock()
            return existing
        }
        queueLock.unlock()

        guard let newQueue = device.makeCommandQueue(maxCommandBufferCount: 256)
            ?? device.makeCommandQueue()
        else {
            throw GGMLQuantKernelError.commandBufferFailed("could not create MTLCommandQueue")
        }
        newQueue.label = "minirun.ggml-quant"
        let newResidency = NativeResidencySet(
            device: device, queue: newQueue, requestResidency: false, idleRefreshSeconds: 0)
        newResidency?.add([gridTablesBuffer])

        queueLock.lock()
        if let existing = _standaloneQueue {
            queueLock.unlock()
            newResidency?.teardown(from: newQueue)
            return existing
        }
        _standaloneQueue = newQueue
        _standaloneResidency = newResidency
        queueLock.unlock()
        return newQueue
    }

    // MARK: - Kernel Table & Grid Buffer Upload

    /// The kernels of a format are `ggml_matvec_<name>`, `ggml_matvec_indexed_<name>`, `ggml_matmul_<name>` and, where it
    /// has them, `ggml_matvec_mr_<name>_m2...5`, `ggml_matvec_indexed_<name>_bf16` and `ggml_matvec_dedup_<name>_f32|bf16`.
    private struct KernelSpec {
        let type: GGMLQuantType
        let name: String
        /// Rows a SIMD group computes: 4 a tile in the formats of the hot path, times the tiles their kernel takes in turn
        /// (4 where it first copies a table into threadgroup memory). Must match the kernel source.
        let rowsPerSimdgroup: Int
        let simdgroups: Int
        /// The table of a grid format as halves (`IQ1_M` packed, `IQ4_XS` a pair a byte) and 128 bytes of sign codes where
        /// the format has them.
        let threadgroupMemoryBytes: Int
        let multiRow: Bool
        /// One of the 11 formats with deduplicated kernels and an indexed kernel for each input type.
        let hotPath: Bool
    }

    /// `Q5_K` where the multi-row kernels are off. Its body is faster for one
    /// row but does not match theirs bit for bit.
    private static let singleRowQ5KName = "q5_k_single"

    /// Rows a SIMD group of the deduplicated kernels computes, and their SIMD groups a threadgroup.
    private static let dedupRowsPerSimdgroup = 4
    private static let dedupSimdgroups = 4

    private static let kernelSpecs: [KernelSpec] = [
        KernelSpec(type: .q8_0,    name: "q8_0",    rowsPerSimdgroup:  4, simdgroups: 4, threadgroupMemoryBytes:      0, multiRow: true,  hotPath: true),
        KernelSpec(type: .q2_k,    name: "q2_k",    rowsPerSimdgroup:  4, simdgroups: 2, threadgroupMemoryBytes:      0, multiRow: false, hotPath: false),
        KernelSpec(type: .q3_k,    name: "q3_k",    rowsPerSimdgroup:  2, simdgroups: 2, threadgroupMemoryBytes:      0, multiRow: false, hotPath: false),
        KernelSpec(type: .q4_k,    name: "q4_k",    rowsPerSimdgroup:  4, simdgroups: 4, threadgroupMemoryBytes:      0, multiRow: true,  hotPath: true),
        KernelSpec(type: .q5_k,    name: "q5_k",    rowsPerSimdgroup:  4, simdgroups: 4, threadgroupMemoryBytes:      0, multiRow: true,  hotPath: true),
        KernelSpec(type: .q6_k,    name: "q6_k",    rowsPerSimdgroup:  4, simdgroups: 4, threadgroupMemoryBytes:      0, multiRow: true,  hotPath: true),
        KernelSpec(type: .iq4_nl,  name: "iq4_nl",  rowsPerSimdgroup:  4, simdgroups: 2, threadgroupMemoryBytes:      0, multiRow: false, hotPath: false),
        KernelSpec(type: .iq4_xs,  name: "iq4_xs",  rowsPerSimdgroup: 16, simdgroups: 4, threadgroupMemoryBytes:  1_024, multiRow: true,  hotPath: true),
        KernelSpec(type: .iq1_s,   name: "iq1_s",   rowsPerSimdgroup:  4, simdgroups: 2, threadgroupMemoryBytes:      0, multiRow: false, hotPath: false),
        KernelSpec(type: .iq1_m,   name: "iq1_m",   rowsPerSimdgroup: 16, simdgroups: 4, threadgroupMemoryBytes:  8_192, multiRow: false, hotPath: true),
        KernelSpec(type: .iq2_xxs, name: "iq2_xxs", rowsPerSimdgroup: 16, simdgroups: 4, threadgroupMemoryBytes:  4_224, multiRow: false, hotPath: true),
        KernelSpec(type: .iq2_xs,  name: "iq2_xs",  rowsPerSimdgroup: 16, simdgroups: 4, threadgroupMemoryBytes:  8_320, multiRow: false, hotPath: true),
        KernelSpec(type: .iq2_s,   name: "iq2_s",   rowsPerSimdgroup: 16, simdgroups: 8, threadgroupMemoryBytes: 16_384, multiRow: false, hotPath: true),
        KernelSpec(type: .iq3_xxs, name: "iq3_xxs", rowsPerSimdgroup: 16, simdgroups: 4, threadgroupMemoryBytes:  2_176, multiRow: true,  hotPath: true),
        KernelSpec(type: .iq3_s,   name: "iq3_s",   rowsPerSimdgroup: 16, simdgroups: 4, threadgroupMemoryBytes:  4_096, multiRow: false, hotPath: true),
    ]

    @inline(__always)
    private static func slotIndex(for type: GGMLQuantType) -> Int? {
        switch type {
        case .q8_0:    return 0
        case .q2_k:    return 1
        case .q3_k:    return 2
        case .q4_k:    return 3
        case .q5_k:    return 4
        case .q6_k:    return 5
        case .iq4_nl:  return 6
        case .iq4_xs:  return 7
        case .iq1_s:   return 8
        case .iq1_m:   return 9
        case .iq2_xxs: return 10
        case .iq2_xs:  return 11
        case .iq2_s:   return 12
        case .iq3_xxs: return 13
        case .iq3_s:   return 14
        case .f32, .bf16: return nil
        }
    }

    private static func populateGridTablesBuffer(_ buffer: MTLBuffer) {
        let base = buffer.contents()
        memset(base, 0, gridTablesByteCount)

        func copyArray<T>(_ array: [T], toByteOffset offset: Int) {
            array.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
                guard let src = raw.baseAddress, raw.count > 0 else { return }
                memcpy(base.advanced(by: offset), src, raw.count)
            }
        }

        copyArray(GGMLQuantReference.iq2XXSGrid, toByteOffset: 0)
        copyArray(GGMLQuantReference.iq2XSGrid, toByteOffset: 2_048)
        copyArray(GGMLQuantReference.iq2SGrid, toByteOffset: 6_144)
        copyArray(GGMLQuantReference.iq1SGridGPU, toByteOffset: 14_336)
        copyArray(GGMLQuantReference.iq3XXSGrid, toByteOffset: 22_528)
        copyArray(GGMLQuantReference.iq3SGrid, toByteOffset: 23_552)
        let iq4nlFloat = GGMLQuantReference.kvaluesIQ4NL.map { Float($0) }
        copyArray(iq4nlFloat, toByteOffset: 25_600)
        copyArray(GGMLQuantReference.ksignsIQ2XS, toByteOffset: 25_664)
        copyArray(GGMLQuantReference.kmaskIQ2XS, toByteOffset: 25_792)
    }

    // MARK: - Validation Helpers

    @inline(__always)
    private static func makeFlags(
        inputType: GGMLScalarType,
        outputType: GGMLScalarType,
        accumulate: Bool
    ) -> UInt32 {
        var flags: UInt32 = 0
        if inputType == .bf16 { flags |= flagInputBF16 }
        if outputType == .bf16 { flags |= flagOutputBF16 }
        if accumulate { flags |= flagAccumulate }
        return flags
    }

    @inline(__always)
    private static func validateMatrixBuffers(
        type: GGMLQuantType,
        weights: MTLBuffer,
        weightByteOffset: Int,
        input: MTLBuffer,
        inputByteOffset: Int,
        output: MTLBuffer,
        outputByteOffset: Int,
        batchSize: Int,
        rows: Int,
        cols: Int,
        inputType: GGMLScalarType,
        outputType: GGMLScalarType
    ) throws -> (slot: Int, rowBytes: Int) {
        guard let slot = slotIndex(for: type) else {
            throw GGMLQuantKernelError.unsupportedQuantType(type)
        }
        guard batchSize > 0, batchSize <= Int(Int32.max) else {
            throw GGMLQuantKernelError.nonPositiveDimension(name: "batchSize", value: batchSize)
        }
        guard rows > 0, rows <= Int(Int32.max) else {
            throw GGMLQuantKernelError.nonPositiveDimension(name: "rows", value: rows)
        }
        guard cols > 0, cols <= Int(Int32.max) else {
            throw GGMLQuantKernelError.nonPositiveDimension(name: "cols", value: cols)
        }
        guard cols % type.blockElements == 0 else {
            throw GGMLQuantKernelError.colsNotDivisibleByBlock(
                type: type, cols: cols, blockElements: type.blockElements)
        }
        guard weightByteOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(name: "weights", offset: weightByteOffset)
        }
        guard weightByteOffset % 2 == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "weights", offset: weightByteOffset, alignment: 2)
        }
        let inAlign = inputType.byteSize
        guard inputByteOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(name: "input", offset: inputByteOffset)
        }
        guard inputByteOffset % inAlign == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "input", offset: inputByteOffset, alignment: inAlign)
        }
        let outAlign = outputType.byteSize
        guard outputByteOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(name: "output", offset: outputByteOffset)
        }
        guard outputByteOffset % outAlign == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "output", offset: outputByteOffset, alignment: outAlign)
        }

        let (rowBytes, rowBytesOverflow) = (cols / type.blockElements).multipliedReportingOverflow(by: type.blockBytes)
        guard !rowBytesOverflow, rowBytes <= Int(Int32.max) else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "weights", requiredBytes: Int.max, actualBytes: weights.length)
        }
        let (weightPayload, wpOverflow) = rows.multipliedReportingOverflow(by: rowBytes)
        let (weightRequired, wrOverflow) = weightByteOffset.addingReportingOverflow(weightPayload)
        guard !wpOverflow, !wrOverflow, weightRequired <= weights.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "weights", requiredBytes: (wpOverflow || wrOverflow) ? Int.max : weightRequired, actualBytes: weights.length)
        }
        let (inputElems, ieOverflow) = batchSize.multipliedReportingOverflow(by: cols)
        let (inputPayload, ipOverflow) = inputElems.multipliedReportingOverflow(by: inAlign)
        let (inputRequired, irOverflow) = inputByteOffset.addingReportingOverflow(inputPayload)
        guard !ieOverflow, !ipOverflow, !irOverflow, inputRequired <= input.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "input", requiredBytes: (ieOverflow || ipOverflow || irOverflow) ? Int.max : inputRequired, actualBytes: input.length)
        }
        let (outputElems, oeOverflow) = batchSize.multipliedReportingOverflow(by: rows)
        let (outputPayload, opOverflow) = outputElems.multipliedReportingOverflow(by: outAlign)
        let (outputRequired, orOverflow) = outputByteOffset.addingReportingOverflow(outputPayload)
        guard !oeOverflow, !opOverflow, !orOverflow, outputRequired <= output.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "output", requiredBytes: (oeOverflow || opOverflow || orOverflow) ? Int.max : outputRequired, actualBytes: output.length)
        }
        return (slot, rowBytes)
    }

    // MARK: - Zero-Allocation Hot Encode API

    /// Encodes a SIMD-group-parallel matvec (`Y[M, N] = [Y +] X[M, K] @ W^T`)
    /// into `encoder` with `grid = (batchSize, rowGroups, 1)` so all `M` rows
    /// share L2 weight-row loads while keeping exact `M = 1` matvec arithmetic
    /// (0 bit diffs vs sequential `M = 1` calls). Performs zero heap allocations.
    public func encodeMatvec(
        encoder: MTLComputeCommandEncoder,
        type: GGMLQuantType,
        weights: MTLBuffer,
        weightByteOffset: Int = 0,
        input: MTLBuffer,
        inputByteOffset: Int = 0,
        output: MTLBuffer,
        outputByteOffset: Int = 0,
        batchSize: Int = 1,
        rows: Int,
        cols: Int,
        inputType: GGMLScalarType = .f32,
        outputType: GGMLScalarType = .f32,
        accumulate: Bool = false
    ) throws {
        let (slot, rowBytes) = try Self.validateMatrixBuffers(
            type: type,
            weights: weights,
            weightByteOffset: weightByteOffset,
            input: input,
            inputByteOffset: inputByteOffset,
            output: output,
            outputByteOffset: outputByteOffset,
            batchSize: batchSize,
            rows: rows,
            cols: cols,
            inputType: inputType,
            outputType: outputType)

        var params: MatParamsTuple = (
            UInt64(weightByteOffset),
            UInt64(inputByteOffset),
            UInt64(outputByteOffset),
            UInt32(rows),
            UInt32(cols),
            UInt32(batchSize),
            UInt32(rowBytes),
            Self.makeFlags(inputType: inputType, outputType: outputType, accumulate: accumulate),
            0
        )

        let config: MatvecDispatchConfig
        let columns: Int
        let simdgroups: Int
        if type == .q8_0, rows < Self.wideBelowRows, cols >= Self.wideMinCols {
            let together = batchSize <= wideConfigs.count
            config = wideConfigs[together ? batchSize - 1 : 0]
            columns = together ? 1 : batchSize
            simdgroups = config.simdgroups
        } else if enableHeadMultiRow, rows >= Self.denseMultiRowMinRows, (2...5).contains(batchSize),
           let multiRow = multiRowConfigs[slot]
        {
            config = multiRow[batchSize - 2]
            columns = 1
            simdgroups = rows < Self.denseMultiRowSpreadBelowRows ? 1 : config.simdgroups
        } else {
            config = matvecConfigs[slot]
            columns = batchSize
            simdgroups = config.simdgroups
        }
        encoder.setComputePipelineState(config.pipeline)
        encoder.setBuffer(weights, offset: 0, index: 0)
        encoder.setBuffer(input, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<MatParamsTuple>.stride, index: 3)
        encoder.setBuffer(gridTablesBuffer, offset: 0, index: 4)
        if config.threadgroupMemoryBytes > 0 {
            encoder.setThreadgroupMemoryLength(config.threadgroupMemoryBytes, index: 0)
        }
        let rowsPerGroup = config.rowsPerSimdgroup * simdgroups
        encoder.dispatchThreadgroups(
            MTLSize(width: columns, height: (rows + rowsPerGroup - 1) / rowsPerGroup, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: simdgroups, depth: 1))
    }

    /// Encodes a GPU-indexed batched MoE matvec (`grid.y = expertCount`) into
    /// `encoder`, dispatching all `K` routed experts in a single compute pass
    /// with bit-identical arithmetic to `encodeMatvec`. Performs zero heap
    /// allocations.
    public func encodeIndexedMatvec(
        encoder: MTLComputeCommandEncoder,
        type: GGMLQuantType,
        weights: MTLBuffer,
        weightBaseOffset: Int = 0,
        expertStrideBytes: Int,
        slotIndices: MTLBuffer,
        slotIndicesByteOffset: Int = 0,
        input: MTLBuffer,
        inputBaseOffset: Int = 0,
        inputExpertStrideBytes: Int = 0,
        output: MTLBuffer,
        outputBaseOffset: Int = 0,
        outputExpertStrideBytes: Int,
        rows: Int,
        cols: Int,
        expertCount: Int,
        inputGroupSize: Int = 1,
        inputType: GGMLScalarType = .f32,
        outputType: GGMLScalarType = .f32,
        accumulate: Bool = false
    ) throws {
        guard let slot = Self.slotIndex(for: type) else {
            throw GGMLQuantKernelError.unsupportedQuantType(type)
        }
        guard expertCount > 0, expertCount <= Int(Int32.max) else {
            throw GGMLQuantKernelError.nonPositiveDimension(name: "expertCount", value: expertCount)
        }
        guard inputGroupSize > 0, inputGroupSize <= Int(Int32.max) else {
            throw GGMLQuantKernelError.nonPositiveDimension(name: "inputGroupSize", value: inputGroupSize)
        }
        guard rows > 0, rows <= Int(Int32.max) else {
            throw GGMLQuantKernelError.nonPositiveDimension(name: "rows", value: rows)
        }
        guard cols > 0, cols <= Int(Int32.max) else {
            throw GGMLQuantKernelError.nonPositiveDimension(name: "cols", value: cols)
        }
        guard cols % type.blockElements == 0 else {
            throw GGMLQuantKernelError.colsNotDivisibleByBlock(
                type: type, cols: cols, blockElements: type.blockElements)
        }
        guard weightBaseOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(name: "weights", offset: weightBaseOffset)
        }
        guard weightBaseOffset % 2 == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "weights", offset: weightBaseOffset, alignment: 2)
        }
        guard expertStrideBytes >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(
                name: "expertStrideBytes", offset: expertStrideBytes)
        }
        guard expertStrideBytes % 2 == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "expertStrideBytes", offset: expertStrideBytes, alignment: 2)
        }
        guard slotIndicesByteOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(
                name: "slotIndices", offset: slotIndicesByteOffset)
        }
        guard slotIndicesByteOffset % 4 == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "slotIndices", offset: slotIndicesByteOffset, alignment: 4)
        }
        let inAlign = inputType.byteSize
        guard inputBaseOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(name: "input", offset: inputBaseOffset)
        }
        guard inputBaseOffset % inAlign == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "input", offset: inputBaseOffset, alignment: inAlign)
        }
        guard inputExpertStrideBytes >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(
                name: "inputExpertStrideBytes", offset: inputExpertStrideBytes)
        }
        guard inputExpertStrideBytes % inAlign == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "inputExpertStrideBytes", offset: inputExpertStrideBytes, alignment: inAlign)
        }
        let outAlign = outputType.byteSize
        guard outputBaseOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(name: "output", offset: outputBaseOffset)
        }
        guard outputBaseOffset % outAlign == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "output", offset: outputBaseOffset, alignment: outAlign)
        }
        guard outputExpertStrideBytes >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(
                name: "outputExpertStrideBytes", offset: outputExpertStrideBytes)
        }
        guard outputExpertStrideBytes % outAlign == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "outputExpertStrideBytes", offset: outputExpertStrideBytes, alignment: outAlign)
        }

        let (rowBytes, rowBytesOverflow) = (cols / type.blockElements).multipliedReportingOverflow(by: type.blockBytes)
        guard !rowBytesOverflow, rowBytes <= Int(Int32.max) else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "weights", requiredBytes: Int.max, actualBytes: weights.length)
        }
        let (weightPayload, wpOverflow) = rows.multipliedReportingOverflow(by: rowBytes)
        let (weightRequired, wrOverflow) = weightBaseOffset.addingReportingOverflow(weightPayload)
        guard !wpOverflow, !wrOverflow, weightRequired <= weights.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "weights",
                requiredBytes: (wpOverflow || wrOverflow) ? Int.max : weightRequired,
                actualBytes: weights.length)
        }

        let (idxPayload, idxpOverflow) = expertCount.multipliedReportingOverflow(by: MemoryLayout<UInt32>.stride)
        let (idxRequired, idxrOverflow) = slotIndicesByteOffset.addingReportingOverflow(idxPayload)
        guard !idxpOverflow, !idxrOverflow, idxRequired <= slotIndices.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "slotIndices",
                requiredBytes: (idxpOverflow || idxrOverflow) ? Int.max : idxRequired,
                actualBytes: slotIndices.length)
        }

        let maxInputSlot = (expertCount - 1) / inputGroupSize
        let (inVecBytes, ivOverflow) = cols.multipliedReportingOverflow(by: inAlign)
        let (inLastStride, ilsOverflow) = maxInputSlot.multipliedReportingOverflow(by: inputExpertStrideBytes)
        let (inSpan, ispOverflow) = inLastStride.addingReportingOverflow(inVecBytes)
        let (inRequired, irOverflow) = inputBaseOffset.addingReportingOverflow(inSpan)
        guard !ivOverflow, !ilsOverflow, !ispOverflow, !irOverflow, inRequired <= input.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "input",
                requiredBytes: (ivOverflow || ilsOverflow || ispOverflow || irOverflow) ? Int.max : inRequired,
                actualBytes: input.length)
        }

        let (outVecBytes, ovOverflow) = rows.multipliedReportingOverflow(by: outAlign)
        let (outLastStride, olsOverflow) = (expertCount - 1).multipliedReportingOverflow(by: outputExpertStrideBytes)
        let (outSpan, ospOverflow) = outLastStride.addingReportingOverflow(outVecBytes)
        let (outRequired, orOverflow) = outputBaseOffset.addingReportingOverflow(outSpan)
        guard !ovOverflow, !olsOverflow, !ospOverflow, !orOverflow, outRequired <= output.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "output",
                requiredBytes: (ovOverflow || olsOverflow || ospOverflow || orOverflow) ? Int.max : outRequired,
                actualBytes: output.length)
        }

        let config = inputType == .bf16 ? indexedMatvecConfigs[slot].bf16 : indexedMatvecConfigs[slot].f32
        var params: IndexedMatParamsTuple = (
            UInt64(weightBaseOffset),
            UInt64(expertStrideBytes),
            UInt64(inputBaseOffset),
            UInt64(inputExpertStrideBytes),
            UInt64(outputBaseOffset),
            UInt64(outputExpertStrideBytes),
            UInt64(slotIndicesByteOffset),
            UInt32(rows),
            UInt32(cols),
            UInt32(rowBytes),
            UInt32(expertCount),
            Self.makeFlags(inputType: inputType, outputType: outputType, accumulate: accumulate),
            UInt32(inputGroupSize)
        )

        encoder.setComputePipelineState(config.pipeline)
        encoder.setBuffer(weights, offset: 0, index: 0)
        encoder.setBuffer(input, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<IndexedMatParamsTuple>.stride, index: 3)
        encoder.setBuffer(gridTablesBuffer, offset: 0, index: 4)
        encoder.setBuffer(slotIndices, offset: 0, index: 5)
        if config.threadgroupMemoryBytes > 0 {
            encoder.setThreadgroupMemoryLength(config.threadgroupMemoryBytes, index: 0)
        }

        let rowsPerGroup = config.rowsPerSimdgroup * config.simdgroups
        encoder.dispatchThreadgroups(
            MTLSize(width: (rows + rowsPerGroup - 1) / rowsPerGroup, height: expertCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: config.simdgroups, depth: 1))
    }

    /// Encodes a GPU-indexed deduplicated multi-row MoE matvec
    /// (`grid.y = maxUniqueExperts`, GPU-side early exit at `uniqueCount[0]`)
    /// into `encoder` so each unique expert's quantized weights are read ONCE
    /// for all `m in 1...5` tokens/slots sharing it, with bit-identical
    /// arithmetic to ``encodeIndexedMatvec`` (0 bit diffs) and zero host
    /// readback or heap allocations.
    public func encodeDeduplicatedIndexedMatvec(
        encoder: MTLComputeCommandEncoder,
        type: GGMLQuantType,
        weights: MTLBuffer,
        weightBaseOffset: Int = 0,
        expertStrideBytes: Int,
        uniqueCount: MTLBuffer,
        uniqueCountByteOffset: Int = 0,
        uniqueExperts: MTLBuffer,
        uniqueExpertsByteOffset: Int = 0,
        uniqueMemberCounts: MTLBuffer,
        uniqueMemberCountsByteOffset: Int = 0,
        uniqueInputIndices: MTLBuffer,
        uniqueInputIndicesByteOffset: Int = 0,
        uniqueOutputIndices: MTLBuffer,
        uniqueOutputIndicesByteOffset: Int = 0,
        maxUniqueExperts: Int,
        maxMembersPerExpert: Int = 5,
        input: MTLBuffer,
        inputBaseOffset: Int = 0,
        inputRowStrideBytes: Int,
        output: MTLBuffer,
        outputBaseOffset: Int = 0,
        outputRowStrideBytes: Int,
        rows: Int,
        cols: Int,
        inputType: GGMLScalarType = .f32,
        outputType: GGMLScalarType = .f32,
        accumulate: Bool = false
    ) throws {
        guard supportsDeduplicatedIndexedMatvec(type),
              let slot = Self.slotIndex(for: type),
              let config = dedupIndexedConfigs[slot]
        else {
            throw GGMLQuantKernelError.unsupportedQuantType(type)
        }
        guard maxUniqueExperts > 0, maxUniqueExperts <= Int(Int32.max) else {
            throw GGMLQuantKernelError.nonPositiveDimension(name: "maxUniqueExperts", value: maxUniqueExperts)
        }
        guard maxMembersPerExpert > 0, maxMembersPerExpert <= Int(Int32.max) else {
            throw GGMLQuantKernelError.nonPositiveDimension(name: "maxMembersPerExpert", value: maxMembersPerExpert)
        }
        guard rows > 0, rows <= Int(Int32.max) else {
            throw GGMLQuantKernelError.nonPositiveDimension(name: "rows", value: rows)
        }
        guard cols > 0, cols <= Int(Int32.max) else {
            throw GGMLQuantKernelError.nonPositiveDimension(name: "cols", value: cols)
        }
        guard cols % type.blockElements == 0 else {
            throw GGMLQuantKernelError.colsNotDivisibleByBlock(
                type: type, cols: cols, blockElements: type.blockElements)
        }
        guard weightBaseOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(name: "weights", offset: weightBaseOffset)
        }
        guard weightBaseOffset % 2 == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "weights", offset: weightBaseOffset, alignment: 2)
        }
        guard expertStrideBytes >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(
                name: "expertStrideBytes", offset: expertStrideBytes)
        }
        guard expertStrideBytes % 2 == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "expertStrideBytes", offset: expertStrideBytes, alignment: 2)
        }
        guard uniqueCountByteOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(
                name: "uniqueCount", offset: uniqueCountByteOffset)
        }
        guard uniqueCountByteOffset % 4 == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "uniqueCount", offset: uniqueCountByteOffset, alignment: 4)
        }
        guard uniqueExpertsByteOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(
                name: "uniqueExperts", offset: uniqueExpertsByteOffset)
        }
        guard uniqueExpertsByteOffset % 4 == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "uniqueExperts", offset: uniqueExpertsByteOffset, alignment: 4)
        }
        guard uniqueMemberCountsByteOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(
                name: "uniqueMemberCounts", offset: uniqueMemberCountsByteOffset)
        }
        guard uniqueMemberCountsByteOffset % 4 == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "uniqueMemberCounts", offset: uniqueMemberCountsByteOffset, alignment: 4)
        }
        guard uniqueInputIndicesByteOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(
                name: "uniqueInputIndices", offset: uniqueInputIndicesByteOffset)
        }
        guard uniqueInputIndicesByteOffset % 4 == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "uniqueInputIndices", offset: uniqueInputIndicesByteOffset, alignment: 4)
        }
        guard uniqueOutputIndicesByteOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(
                name: "uniqueOutputIndices", offset: uniqueOutputIndicesByteOffset)
        }
        guard uniqueOutputIndicesByteOffset % 4 == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "uniqueOutputIndices", offset: uniqueOutputIndicesByteOffset, alignment: 4)
        }
        let inAlign = inputType.byteSize
        guard inputBaseOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(name: "input", offset: inputBaseOffset)
        }
        guard inputBaseOffset % inAlign == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "input", offset: inputBaseOffset, alignment: inAlign)
        }
        guard inputRowStrideBytes >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(
                name: "inputRowStrideBytes", offset: inputRowStrideBytes)
        }
        guard inputRowStrideBytes % inAlign == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "inputRowStrideBytes", offset: inputRowStrideBytes, alignment: inAlign)
        }
        let outAlign = outputType.byteSize
        guard outputBaseOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(name: "output", offset: outputBaseOffset)
        }
        guard outputBaseOffset % outAlign == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "output", offset: outputBaseOffset, alignment: outAlign)
        }
        guard outputRowStrideBytes >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(
                name: "outputRowStrideBytes", offset: outputRowStrideBytes)
        }
        guard outputRowStrideBytes % outAlign == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "outputRowStrideBytes", offset: outputRowStrideBytes, alignment: outAlign)
        }

        let (rowBytes, rowBytesOverflow) = (cols / type.blockElements).multipliedReportingOverflow(by: type.blockBytes)
        guard !rowBytesOverflow, rowBytes <= Int(Int32.max) else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "weights", requiredBytes: Int.max, actualBytes: weights.length)
        }
        let (weightPayload, wpOverflow) = rows.multipliedReportingOverflow(by: rowBytes)
        let (weightRequired, wrOverflow) = weightBaseOffset.addingReportingOverflow(weightPayload)
        guard !wpOverflow, !wrOverflow, weightRequired <= weights.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "weights",
                requiredBytes: (wpOverflow || wrOverflow) ? Int.max : weightRequired,
                actualBytes: weights.length)
        }

        let u32Stride = MemoryLayout<UInt32>.stride
        let (ucRequired, ucOverflow) = uniqueCountByteOffset.addingReportingOverflow(u32Stride)
        guard !ucOverflow, ucRequired <= uniqueCount.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "uniqueCount",
                requiredBytes: ucOverflow ? Int.max : ucRequired,
                actualBytes: uniqueCount.length)
        }

        let (uePayload, uepOverflow) = maxUniqueExperts.multipliedReportingOverflow(by: u32Stride)
        let (ueRequired, uerOverflow) = uniqueExpertsByteOffset.addingReportingOverflow(uePayload)
        guard !uepOverflow, !uerOverflow, ueRequired <= uniqueExperts.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "uniqueExperts",
                requiredBytes: (uepOverflow || uerOverflow) ? Int.max : ueRequired,
                actualBytes: uniqueExperts.length)
        }

        let (umRequired, umrOverflow) = uniqueMemberCountsByteOffset.addingReportingOverflow(uePayload)
        guard !uepOverflow, !umrOverflow, umRequired <= uniqueMemberCounts.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "uniqueMemberCounts",
                requiredBytes: (uepOverflow || umrOverflow) ? Int.max : umRequired,
                actualBytes: uniqueMemberCounts.length)
        }

        let (memberElems, meOverflow) = maxUniqueExperts.multipliedReportingOverflow(by: maxMembersPerExpert)
        let (memberPayload, mpOverflow) = memberElems.multipliedReportingOverflow(by: u32Stride)
        let (uiRequired, uirOverflow) = uniqueInputIndicesByteOffset.addingReportingOverflow(memberPayload)
        guard !meOverflow, !mpOverflow, !uirOverflow, uiRequired <= uniqueInputIndices.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "uniqueInputIndices",
                requiredBytes: (meOverflow || mpOverflow || uirOverflow) ? Int.max : uiRequired,
                actualBytes: uniqueInputIndices.length)
        }

        let (uoRequired, uorOverflow) = uniqueOutputIndicesByteOffset.addingReportingOverflow(memberPayload)
        guard !meOverflow, !mpOverflow, !uorOverflow, uoRequired <= uniqueOutputIndices.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "uniqueOutputIndices",
                requiredBytes: (meOverflow || mpOverflow || uorOverflow) ? Int.max : uoRequired,
                actualBytes: uniqueOutputIndices.length)
        }

        let (inVecBytes, ivOverflow) = cols.multipliedReportingOverflow(by: inAlign)
        let (inRequired, irOverflow) = inputBaseOffset.addingReportingOverflow(inVecBytes)
        guard !ivOverflow, !irOverflow, inRequired <= input.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "input",
                requiredBytes: (ivOverflow || irOverflow) ? Int.max : inRequired,
                actualBytes: input.length)
        }

        let (outVecBytes, ovOverflow) = rows.multipliedReportingOverflow(by: outAlign)
        let (outRequired, orOverflow) = outputBaseOffset.addingReportingOverflow(outVecBytes)
        guard !ovOverflow, !orOverflow, outRequired <= output.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "output",
                requiredBytes: (ovOverflow || orOverflow) ? Int.max : outRequired,
                actualBytes: output.length)
        }

        var params: DedupIndexedMatParamsTuple = (
            UInt64(weightBaseOffset),
            UInt64(expertStrideBytes),
            UInt64(inputBaseOffset),
            UInt64(inputRowStrideBytes),
            UInt64(outputBaseOffset),
            UInt64(outputRowStrideBytes),
            UInt64(uniqueCountByteOffset),
            UInt64(uniqueExpertsByteOffset),
            UInt64(uniqueMemberCountsByteOffset),
            UInt64(uniqueInputIndicesByteOffset),
            UInt64(uniqueOutputIndicesByteOffset),
            UInt32(rows),
            UInt32(cols),
            UInt32(rowBytes),
            UInt32(maxUniqueExperts),
            UInt32(maxMembersPerExpert),
            Self.makeFlags(inputType: inputType, outputType: outputType, accumulate: accumulate)
        )

        let kernel = inputType == .bf16 ? config.bf16 : config.f32
        encoder.setComputePipelineState(kernel.pipeline)
        encoder.setBuffer(weights, offset: 0, index: 0)
        encoder.setBuffer(input, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<DedupIndexedMatParamsTuple>.stride, index: 3)
        encoder.setBuffer(gridTablesBuffer, offset: 0, index: 4)
        encoder.setBuffer(uniqueCount, offset: 0, index: 5)
        encoder.setBuffer(uniqueExperts, offset: 0, index: 6)
        encoder.setBuffer(uniqueMemberCounts, offset: 0, index: 7)
        encoder.setBuffer(uniqueInputIndices, offset: 0, index: 8)
        encoder.setBuffer(uniqueOutputIndices, offset: 0, index: 9)
        if kernel.threadgroupMemoryBytes > 0 {
            encoder.setThreadgroupMemoryLength(kernel.threadgroupMemoryBytes, index: 0)
        }

        let rowsPerGroup = kernel.rowsPerSimdgroup * kernel.simdgroups
        encoder.dispatchThreadgroups(
            MTLSize(width: (rows + rowsPerGroup - 1) / rowsPerGroup, height: maxUniqueExperts, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: kernel.simdgroups, depth: 1))
    }

    /// Encodes a multi-row `M >= 1` `simdgroup_float8x8` matmul
    /// (`Y = [Y +] X @ W^T`, `Y[M, N]`, `X[M, K]`, `W[N, K]`) into `encoder`.
    /// Performs zero heap allocations.
    public func encodeMatmul(
        encoder: MTLComputeCommandEncoder,
        type: GGMLQuantType,
        weights: MTLBuffer,
        weightByteOffset: Int = 0,
        input: MTLBuffer,
        inputByteOffset: Int = 0,
        output: MTLBuffer,
        outputByteOffset: Int = 0,
        batchSize: Int,
        rows: Int,
        cols: Int,
        inputType: GGMLScalarType = .f32,
        outputType: GGMLScalarType = .f32,
        accumulate: Bool = false
    ) throws {
        let (slot, rowBytes) = try Self.validateMatrixBuffers(
            type: type,
            weights: weights,
            weightByteOffset: weightByteOffset,
            input: input,
            inputByteOffset: inputByteOffset,
            output: output,
            outputByteOffset: outputByteOffset,
            batchSize: batchSize,
            rows: rows,
            cols: cols,
            inputType: inputType,
            outputType: outputType)

        let pipeline = matmulPipelines[slot]
        var params: MatParamsTuple = (
            UInt64(weightByteOffset),
            UInt64(inputByteOffset),
            UInt64(outputByteOffset),
            UInt32(rows),
            UInt32(cols),
            UInt32(batchSize),
            UInt32(rowBytes),
            Self.makeFlags(inputType: inputType, outputType: outputType, accumulate: accumulate),
            0
        )

        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(weights, offset: 0, index: 0)
        encoder.setBuffer(input, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<MatParamsTuple>.stride, index: 3)
        encoder.setBuffer(gridTablesBuffer, offset: 0, index: 4)
        encoder.setThreadgroupMemoryLength(Self.matmulThreadgroupMemoryBytes, index: 0)

        let groupsX = (batchSize + 31) / 32
        let groupsY = (rows + 63) / 64
        encoder.dispatchThreadgroups(
            MTLSize(width: groupsX, height: groupsY, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    /// Encodes `IQ4_NL` or `Q8_0` row-gather dequantization (`rows -> F32/BF16`)
    /// for Engram / PLE row-page lookups into `encoder`.
    ///
    /// Pass `pageBytes == 0 && rowsPerPage == 0` for a contiguous quantized table,
    /// or `pageBytes > 0 && rowsPerPage > 0` to gather directly from raw
    /// `EngramRowPage` v3 4 KiB pages with zero copy.
    public func encodeGatherRows(
        encoder: MTLComputeCommandEncoder,
        type: GGMLQuantType,
        table: MTLBuffer,
        tableByteOffset: Int = 0,
        rowIndices: MTLBuffer,
        rowIndicesByteOffset: Int = 0,
        output: MTLBuffer,
        outputByteOffset: Int = 0,
        numRows: Int,
        cols: Int,
        outputType: GGMLScalarType = .f32,
        pageBytes: Int = 0,
        rowsPerPage: Int = 0
    ) throws {
        let pipeline: MTLComputePipelineState
        switch type {
        case .iq4_nl: pipeline = gatherIQ4NLPipeline
        case .q8_0:   pipeline = gatherQ80Pipeline
        default:
            throw GGMLQuantKernelError.unsupportedGatherType(type)
        }

        guard numRows > 0, numRows <= Int(Int32.max) else {
            throw GGMLQuantKernelError.nonPositiveDimension(name: "numRows", value: numRows)
        }
        guard cols > 0, cols <= Int(Int32.max) else {
            throw GGMLQuantKernelError.nonPositiveDimension(name: "cols", value: cols)
        }
        guard cols % type.blockElements == 0 else {
            throw GGMLQuantKernelError.colsNotDivisibleByBlock(
                type: type, cols: cols, blockElements: type.blockElements)
        }
        guard tableByteOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(name: "table", offset: tableByteOffset)
        }
        guard tableByteOffset % 2 == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "table", offset: tableByteOffset, alignment: 2)
        }
        guard rowIndicesByteOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(
                name: "rowIndices", offset: rowIndicesByteOffset)
        }
        guard rowIndicesByteOffset % 4 == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "rowIndices", offset: rowIndicesByteOffset, alignment: 4)
        }
        let outAlign = outputType.byteSize
        guard outputByteOffset >= 0 else {
            throw GGMLQuantKernelError.negativeBufferOffset(name: "output", offset: outputByteOffset)
        }
        guard outputByteOffset % outAlign == 0 else {
            throw GGMLQuantKernelError.unalignedBufferOffset(
                name: "output", offset: outputByteOffset, alignment: outAlign)
        }

        let (rowBytes, rowBytesOverflow) = (cols / type.blockElements).multipliedReportingOverflow(by: type.blockBytes)
        guard !rowBytesOverflow, rowBytes <= Int(Int32.max) else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "table", requiredBytes: Int.max, actualBytes: table.length)
        }
        if pageBytes != 0 || rowsPerPage != 0 {
            let (pagePayload, ppOverflow) = rowsPerPage.multipliedReportingOverflow(by: rowBytes)
            guard pageBytes > 0, pageBytes <= Int(Int32.max),
                  pageBytes % 2 == 0,
                  rowsPerPage > 0, rowsPerPage <= Int(Int32.max),
                  !ppOverflow, pagePayload <= pageBytes
            else {
                throw GGMLQuantKernelError.invalidPageConfiguration(
                    pageBytes: pageBytes, rowsPerPage: rowsPerPage, rowBytes: rowBytes)
            }
        }

        let minTableBytes = pageBytes > 0 ? pageBytes : rowBytes
        let (tableRequired, trOverflow) = tableByteOffset.addingReportingOverflow(minTableBytes)
        guard !trOverflow, tableRequired <= table.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "table", requiredBytes: trOverflow ? Int.max : tableRequired, actualBytes: table.length)
        }
        let (idxPayload, idxpOverflow) = numRows.multipliedReportingOverflow(by: MemoryLayout<UInt32>.stride)
        let (indicesRequired, idxrOverflow) = rowIndicesByteOffset.addingReportingOverflow(idxPayload)
        guard !idxpOverflow, !idxrOverflow, indicesRequired <= rowIndices.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "rowIndices",
                requiredBytes: (idxpOverflow || idxrOverflow) ? Int.max : indicesRequired,
                actualBytes: rowIndices.length)
        }
        let (outElems, oeOverflow) = numRows.multipliedReportingOverflow(by: cols)
        let (outPayload, opOverflow) = outElems.multipliedReportingOverflow(by: outAlign)
        let (outputRequired, orOverflow) = outputByteOffset.addingReportingOverflow(outPayload)
        guard !oeOverflow, !opOverflow, !orOverflow, outputRequired <= output.length else {
            throw GGMLQuantKernelError.bufferTooSmall(
                name: "output",
                requiredBytes: (oeOverflow || opOverflow || orOverflow) ? Int.max : outputRequired,
                actualBytes: output.length)
        }

        let flags: UInt32 = outputType == .bf16 ? Self.flagOutputBF16 : 0
        var params: GatherParamsTuple = (
            UInt64(tableByteOffset),
            UInt64(rowIndicesByteOffset),
            UInt64(outputByteOffset),
            UInt32(numRows),
            UInt32(cols),
            UInt32(rowBytes),
            UInt32(pageBytes),
            UInt32(rowsPerPage),
            flags
        )

        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(table, offset: 0, index: 0)
        encoder.setBuffer(rowIndices, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<GatherParamsTuple>.stride, index: 3)

        let threadsPerTG = Swift.min(256, Swift.max(32, ((cols + 31) / 32) * 32))
        encoder.dispatchThreadgroups(
            MTLSize(width: numRows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threadsPerTG, height: 1, depth: 1))
    }

    // MARK: - Synchronous Execution Convenience Helpers

    /// Runs a single matvec synchronously on ``commandQueue``.
    public func runMatvec(
        type: GGMLQuantType,
        weights: MTLBuffer,
        weightByteOffset: Int = 0,
        input: MTLBuffer,
        inputByteOffset: Int = 0,
        output: MTLBuffer,
        outputByteOffset: Int = 0,
        batchSize: Int = 1,
        rows: Int,
        cols: Int,
        inputType: GGMLScalarType = .f32,
        outputType: GGMLScalarType = .f32,
        accumulate: Bool = false
    ) throws {
        try submitSinglePass { encoder in
            try encodeMatvec(
                encoder: encoder,
                type: type,
                weights: weights,
                weightByteOffset: weightByteOffset,
                input: input,
                inputByteOffset: inputByteOffset,
                output: output,
                outputByteOffset: outputByteOffset,
                batchSize: batchSize,
                rows: rows,
                cols: cols,
                inputType: inputType,
                outputType: outputType,
                accumulate: accumulate)
        }
    }

    /// Runs a single GPU-indexed batched MoE matvec synchronously on ``commandQueue``.
    public func runIndexedMatvec(
        type: GGMLQuantType,
        weights: MTLBuffer,
        weightBaseOffset: Int = 0,
        expertStrideBytes: Int,
        slotIndices: MTLBuffer,
        slotIndicesByteOffset: Int = 0,
        input: MTLBuffer,
        inputBaseOffset: Int = 0,
        inputExpertStrideBytes: Int = 0,
        output: MTLBuffer,
        outputBaseOffset: Int = 0,
        outputExpertStrideBytes: Int,
        rows: Int,
        cols: Int,
        expertCount: Int,
        inputGroupSize: Int = 1,
        inputType: GGMLScalarType = .f32,
        outputType: GGMLScalarType = .f32,
        accumulate: Bool = false
    ) throws {
        try submitSinglePass { (encoder: MTLComputeCommandEncoder) throws -> Void in
            try encodeIndexedMatvec(
                encoder: encoder,
                type: type,
                weights: weights,
                weightBaseOffset: weightBaseOffset,
                expertStrideBytes: expertStrideBytes,
                slotIndices: slotIndices,
                slotIndicesByteOffset: slotIndicesByteOffset,
                input: input,
                inputBaseOffset: inputBaseOffset,
                inputExpertStrideBytes: inputExpertStrideBytes,
                output: output,
                outputBaseOffset: outputBaseOffset,
                outputExpertStrideBytes: outputExpertStrideBytes,
                rows: rows,
                cols: cols,
                expertCount: expertCount,
                inputGroupSize: inputGroupSize,
                inputType: inputType,
                outputType: outputType,
                accumulate: accumulate)
        }
    }

    /// Runs a single GPU-indexed deduplicated multi-row MoE matvec synchronously on ``commandQueue``.
    public func runDeduplicatedIndexedMatvec(
        type: GGMLQuantType,
        weights: MTLBuffer,
        weightBaseOffset: Int = 0,
        expertStrideBytes: Int,
        uniqueCount: MTLBuffer,
        uniqueCountByteOffset: Int = 0,
        uniqueExperts: MTLBuffer,
        uniqueExpertsByteOffset: Int = 0,
        uniqueMemberCounts: MTLBuffer,
        uniqueMemberCountsByteOffset: Int = 0,
        uniqueInputIndices: MTLBuffer,
        uniqueInputIndicesByteOffset: Int = 0,
        uniqueOutputIndices: MTLBuffer,
        uniqueOutputIndicesByteOffset: Int = 0,
        maxUniqueExperts: Int,
        maxMembersPerExpert: Int = 5,
        input: MTLBuffer,
        inputBaseOffset: Int = 0,
        inputRowStrideBytes: Int,
        output: MTLBuffer,
        outputBaseOffset: Int = 0,
        outputRowStrideBytes: Int,
        rows: Int,
        cols: Int,
        inputType: GGMLScalarType = .f32,
        outputType: GGMLScalarType = .f32,
        accumulate: Bool = false
    ) throws {
        try submitSinglePass { (encoder: MTLComputeCommandEncoder) throws -> Void in
            try encodeDeduplicatedIndexedMatvec(
                encoder: encoder,
                type: type,
                weights: weights,
                weightBaseOffset: weightBaseOffset,
                expertStrideBytes: expertStrideBytes,
                uniqueCount: uniqueCount,
                uniqueCountByteOffset: uniqueCountByteOffset,
                uniqueExperts: uniqueExperts,
                uniqueExpertsByteOffset: uniqueExpertsByteOffset,
                uniqueMemberCounts: uniqueMemberCounts,
                uniqueMemberCountsByteOffset: uniqueMemberCountsByteOffset,
                uniqueInputIndices: uniqueInputIndices,
                uniqueInputIndicesByteOffset: uniqueInputIndicesByteOffset,
                uniqueOutputIndices: uniqueOutputIndices,
                uniqueOutputIndicesByteOffset: uniqueOutputIndicesByteOffset,
                maxUniqueExperts: maxUniqueExperts,
                maxMembersPerExpert: maxMembersPerExpert,
                input: input,
                inputBaseOffset: inputBaseOffset,
                inputRowStrideBytes: inputRowStrideBytes,
                output: output,
                outputBaseOffset: outputBaseOffset,
                outputRowStrideBytes: outputRowStrideBytes,
                rows: rows,
                cols: cols,
                inputType: inputType,
                outputType: outputType,
                accumulate: accumulate)
        }
    }

    /// Runs a single multi-row matmul synchronously on ``commandQueue``.
    public func runMatmul(
        type: GGMLQuantType,
        weights: MTLBuffer,
        weightByteOffset: Int = 0,
        input: MTLBuffer,
        inputByteOffset: Int = 0,
        output: MTLBuffer,
        outputByteOffset: Int = 0,
        batchSize: Int,
        rows: Int,
        cols: Int,
        inputType: GGMLScalarType = .f32,
        outputType: GGMLScalarType = .f32,
        accumulate: Bool = false
    ) throws {
        try submitSinglePass { encoder in
            try encodeMatmul(
                encoder: encoder,
                type: type,
                weights: weights,
                weightByteOffset: weightByteOffset,
                input: input,
                inputByteOffset: inputByteOffset,
                output: output,
                outputByteOffset: outputByteOffset,
                batchSize: batchSize,
                rows: rows,
                cols: cols,
                inputType: inputType,
                outputType: outputType,
                accumulate: accumulate)
        }
    }

    /// Runs a single row-gather dequantization pass synchronously on ``commandQueue``.
    public func runGatherRows(
        type: GGMLQuantType,
        table: MTLBuffer,
        tableByteOffset: Int = 0,
        rowIndices: MTLBuffer,
        rowIndicesByteOffset: Int = 0,
        output: MTLBuffer,
        outputByteOffset: Int = 0,
        numRows: Int,
        cols: Int,
        outputType: GGMLScalarType = .f32,
        pageBytes: Int = 0,
        rowsPerPage: Int = 0
    ) throws {
        try submitSinglePass { encoder in
            try encodeGatherRows(
                encoder: encoder,
                type: type,
                table: table,
                tableByteOffset: tableByteOffset,
                rowIndices: rowIndices,
                rowIndicesByteOffset: rowIndicesByteOffset,
                output: output,
                outputByteOffset: outputByteOffset,
                numRows: numRows,
                cols: cols,
                outputType: outputType,
                pageBytes: pageBytes,
                rowsPerPage: rowsPerPage)
        }
    }

    private func submitSinglePass(_ encode: (MTLComputeCommandEncoder) throws -> Void) throws {
        let queue = try ensureStandaloneQueue()
        guard let cmd = queue.makeCommandBuffer() else {
            throw GGMLQuantKernelError.commandBufferFailed("could not create MTLCommandBuffer")
        }
        guard let encoder = cmd.makeComputeCommandEncoder() else {
            throw GGMLQuantKernelError.commandBufferFailed("could not create MTLComputeCommandEncoder")
        }
        do {
            try encode(encoder)
        } catch {
            encoder.endEncoding()
            throw error
        }
        encoder.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        if let err = cmd.error {
            throw GGMLQuantKernelError.commandBufferFailed(err.localizedDescription)
        }
    }
}

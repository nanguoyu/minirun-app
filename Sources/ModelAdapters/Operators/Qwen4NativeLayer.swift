import Foundation
import MLX
import MLXBridge
import Metal
import StorageCore

/// One Qwen4 decoder layer for one decode token, encoded as fused Metal
/// kernels in one compute encoder, outside MLX's graph builder (task
/// `qwen4-native-metal-pass-probe`, condition 2).
///
/// The layer is the decode pass's (``Qwen4Model``): the attention mixer, the
/// layer's attention (a Gated DeltaNet step, or Qwen Sparse Attention at a
/// position below its first selecting one), the update, the MLP mixer, the
/// router with its top `k`, the routed experts and the shared expert, the
/// update. What differs is how it runs: MLX builds about 80 kernels a layer
/// into several command buffers and brings the router's scores to the host
/// for the top `k`; here the top `k` stays on the GPU, every routed expert of
/// the layer is resident in one stack, and the expert kernels index that
/// stack by the ids the routing kernel computed (``Qwen4NativeLayerKernels``).
/// ``Qwen4NativeChain`` encodes many layers into one command buffer.
///
/// An instrument and a prototype: nothing in the decode pass calls it. The
/// stated run's arms `MINIRUN_QWEN4_NATIVE_LAYER` and
/// `MINIRUN_QWEN4_NATIVE_CHAIN` build them from a real container and time
/// them against ``mlxReference(hidden:weights:experts:geometry:attention:state:topK:behaviour:eps:evaluate:)``,
/// the same layers through MLX in the same process.
///
/// Weights are bound, not copied: every buffer of a weight is the MLX
/// array's own bytes, wrapped page-aligned (``WeightBinder``). Only arrays
/// smaller than a page are copied; matrices that share an input and that the
/// loader holds apart are each read where they are. ``boundWeightBytes`` and
/// ``copiedWeightBytes`` say which. A sparse-attention layer reads the
/// cache's own key and value arrays the same way (``setCache(_:)``).
public final class Qwen4NativeLayer {

    public enum Kind: String, Sendable, Codable {
        case gatedDeltaNet
        case sparseAttention
    }

    /// The dispatches in encoding order, for ``profileDispatches()``.
    public static let gatedDeltaNetDispatchNames = [
        "attention stream norms", "attention mixer down", "attention mixer up", "Gated DeltaNet in",
        "Gated DeltaNet recurrence", "out projection and update", "MLP stream norms", "MLP mixer down",
        "MLP mixer up", "router and shared gate, up", "top k", "routed gate, up",
        "routed and shared down, update",
    ]
    public static let sparseAttentionDispatchNames = [
        "attention stream norms", "attention mixer down", "attention mixer up", "QSA in",
        "QSA norms, RoPE, cache", "QSA attention", "QSA combine and gate", "out projection and update",
        "MLP stream norms", "MLP mixer down", "MLP mixer up", "router and shared gate, up", "top k",
        "routed gate, up", "routed and shared down, update",
    ]
    public var dispatchNames: [String] {
        kind == .gatedDeltaNet ? Self.gatedDeltaNetDispatchNames : Self.sparseAttentionDispatchNames
    }
    public var dispatchCount: Int { dispatchNames.count }

    /// Quads of output columns a down threadgroup takes in multi-row combine
    /// (`q4n_experts_combine_rows` has 32 threads for up to `4 * downQuads * 4`
    /// columns, so this stays at 2) and non-512 single-row fallback.
    static let downQuads = 2
    /// Quads of output columns a single-row `q4n_experts_down_*_512`
    /// threadgroup takes (16 columns, hoisting `x_thread` once across all four
    /// quads inside `red[9 * 16]`).
    static let singleRowDownQuads = 4
    /// Most chunks of positions the attention splits the keys into, and the
    /// fewest positions a chunk takes.
    static let attentionChunks = 64
    static let attentionChunkFloor = 4

    /// `Q4NParams` of the Metal source, field for field.
    struct Parameters {
        var D: Int32 = 0, S: Int32 = 0, L: Int32 = 0, mixRows: Int32 = 0
        var mixBits: Int32 = 0, mixGS: Int32 = 0, upBits: Int32 = 0, upGS: Int32 = 0
        var normMode: Int32 = 0
        var eps: Float = 0
        var convC: Int32 = 0, vDim: Int32 = 0, Hk: Int32 = 0, Hv: Int32 = 0
        var Dk: Int32 = 0, Dv: Int32 = 0, ck: Int32 = 0, inRows: Int32 = 0
        var inBits: Int32 = 0, inGS: Int32 = 0, outBits: Int32 = 0, outGS: Int32 = 0
        var l2eps: Float = 0, sqrtDk: Float = 0, gdnEps: Float = 0
        var E: Int32 = 0, topK: Int32 = 0, I: Int32 = 0, Is: Int32 = 0
        var gateBits: Int32 = 0, gateGS: Int32 = 0, downBits: Int32 = 0, downGS: Int32 = 0
        var sharedBits: Int32 = 0, sharedGS: Int32 = 0, sharedDownBits: Int32 = 0
        var sharedDownGS: Int32 = 0, segBits: Int32 = 0, segGS: Int32 = 0
        var routerTGs: Int32 = 0, sharedTGs: Int32 = 0, downQuads: Int32 = 0
        var qHeads: Int32 = 0, kvHeads: Int32 = 0, headDim: Int32 = 0, idxHeads: Int32 = 0
        var idxDim: Int32 = 0, ratio: Int32 = 0, position: Int32 = 0, chunkLen: Int32 = 0
        var chunks: Int32 = 0, qsaNormMode: Int32 = 0, groupComplete: Int32 = 0, ropeHalf: Int32 = 0
        var qsaEps: Float = 0, scale: Float = 0
        var mixSplit: Int32 = 0, inSplit1: Int32 = 0, inSplit2: Int32 = 0, inSplit3: Int32 = 0
        var segA: Int32 = 0
        /// Union entries of a verify pass's expert dispatch (``Qwen4NativeLayerRowsKernels``).
        var entries: Int32 = 0
        var groupBudget: Int32 = 0, tieRule: Int32 = 0, kvBlockRows: Int32 = 0, groupBlockRows: Int32 = 0
        var cachedGroups: Int32 = 0, totalGroups: Int32 = 0, scoreStride: Int32 = 0
        var sqrtIdxDim: Float = 0
    }

    /// A buffer and the byte offset a kernel argument starts at.
    struct Ref {
        let buffer: MTLBuffer
        let offset: Int
        init(_ buffer: MTLBuffer, offset: Int = 0) {
            self.buffer = buffer
            self.offset = offset
        }
        var contents: UnsafeMutableRawPointer { buffer.contents() + offset }
    }

    /// An affine matrix (or a stack of them), whose rows may lie in up to
    /// four arrays the loader holds apart (a mixer's down and inject, an
    /// input projection the loader did not merge), each read in place.
    struct Matrix {
        struct Part {
            let packed: Ref
            let scales: Ref
            let biases: Ref
            let rows: Int
            let bits: Int
            let groupSize: Int
        }
        /// In row order.
        let parts: [Part]
        let rows: Int
        let inFeatures: Int
        let bits: Int
        let groupSize: Int
        let bytes: Int
        /// The matrices of a stack (routed experts), 1 for one matrix.
        var experts = 1

        /// Bytes of one matrix of a stack: what a dispatch reads for one
        /// routed expert.
        var bytesPerExpert: Int { bytes / Swift.max(1, experts) }

        var packed: Ref { parts[0].packed }
        var scales: Ref { parts[0].scales }
        var biases: Ref { parts[0].biases }

        /// True when every part's packed buffer offset and row byte stride are
        /// 2-byte aligned (Metal guarantees `MTLBuffer` base addresses are
        /// page/16-byte aligned), enabling zero-overhead wide `uint16_t` loads
        /// (`FC_ALIGNED = 1`) while odd-byte slices fall back to runtime checks
        /// (`F-A3`).
        var isPacked2ByteAligned: Bool {
            parts.allSatisfy { part in
                let rowBytes = (inFeatures * part.bits) / 8
                return (part.packed.offset & 1) == 0 && (rowBytes & 1) == 0
            }
        }

        /// Part `index`'s `(bits, groupSize)`, falling back to part 0 where
        /// there is no such part.
        func partQuant(_ index: Int) -> (Int, Int) {
            let part = index < parts.count ? parts[index] : parts[0]
            return (part.bits, part.groupSize)
        }

        /// The first row of the second, third and fourth part; `rows` for a
        /// part there is not.
        var splits: [Int32] {
            var starts = [Int32]()
            var row = 0
            for part in parts.dropLast() {
                row += part.rows
                starts.append(Int32(row))
            }
            while starts.count < 3 { starts.append(Int32(rows)) }
            return starts
        }

        /// Part `index`'s three arrays, the first part's where there is no
        /// such part (bound, never read).
        func arrays(ofPart index: Int) -> [Ref] {
            let part = index < parts.count ? parts[index] : parts[0]
            return [part.packed, part.scales, part.biases]
        }
    }

    /// The compiled kernels and the queue, shared by the layers of a chain.
    /// A kernel that reads quantised matrices has a pipeline for each width
    /// and group of them (``specialized(_:_:_:)``).
    public final class Kernels {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let library: MTLLibrary
        let driverConfig: Qwen4NativeDriverConfig
        let residency: Qwen4NativeResidency?
        /// Device-local event used to order overlapping command buffers on
        /// `queue` when buffers are untracked.
        let orderEvent: MTLEvent?
        private var orderEventValue: UInt64 = 0
        private var cache = [String: MTLComputePipelineState]()
        private let options: MTLCompileOptions
        let pipelineCacheDirectory: URL?
        let basePipelineCache: Qwen4NativePipelineCache
        private(set) var rowsPipelineCache: Qwen4NativePipelineCache?
        private(set) var rowsNAXPipelineCache: Qwen4NativePipelineCache?
        private var embedPLELibrary: MTLLibrary?
        private(set) var embedPLEPipelineCache: Qwen4NativePipelineCache?
        private let compileSignature: String
        /// Whether this Metal device supports `.apple9` (dual-issue FP32+FP16).
        let supportsApple9: Bool
        /// Whether this Metal device supports `.apple10` (hardware NAX and 1.85x FP16).
        let supportsApple10: Bool
        /// Resolved 4-bit routed expert unpack mode (`.off`, `.dual`, or `.fp16`).
        let resolvedExpertFP16Mode: Qwen4NativeExpertFP16Mode
        private let expertFP16Macro: Int
        /// The rows kernels (``Qwen4NativeLayerRowsKernels``), compiled at the
        /// first ``specializedRows(_:_:_:rows:)``: a library of their own, so
        /// the one-row kernels' library is the source it was.
        private var rowsLibrary: MTLLibrary?
        /// Metal 4.0 NAX rows library (`Q4N_USE_NAX=1`), compiled lazily only
        /// on `.apple10` (or when `driverConfig.rowsMatmulMode == .nax`).
        private var rowsNAXLibrary: MTLLibrary?
        private struct KVWrapperEntry {
            let base: Int
            let length: Int
            let vmObjectID: UInt32
            let buffer: MTLBuffer
            weak var owner: MLXArray?
        }
        private let kvWrapperLock = NSLock()
        private var kvWrappers = [KVWrapperEntry]()
        private(set) var kvWrapperHits = 0
        private(set) var kvWrapperMisses = 0

        /// Current cached KV wrapper count (diagnostics & regression tests).
        var kvWrapperCount: Int {
            kvWrapperLock.lock()
            defer { kvWrapperLock.unlock() }
            return kvWrappers.count
        }

        /// Current dead (`owner == nil`) KV wrapper count (diagnostics & regression tests).
        var deadKVWrapperCount: Int {
            kvWrapperLock.lock()
            defer { kvWrapperLock.unlock() }
            return kvWrappers.reduce(0) { $0 + ($1.owner == nil ? 1 : 0) }
        }

        /// Drops cached KV wrappers whose backing `MLXArray` is no longer live
        /// (e.g. on pass completion, rollback, commit, cache reset, or truncation)
        /// so freed regions are not pinned in Metal/IOGPU.
        func pruneDeadKVWrappers() {
            kvWrapperLock.lock()
            kvWrappers.removeAll { $0.owner == nil }
            kvWrapperLock.unlock()
        }

        /// Returns a zero-copy `MTLBuffer` wrapper for a contiguous, page-sized
        /// QSA cache `MLXArray`, reusing a cached wrapper across all QSA layers
        /// sharing this `Kernels` instance when either the exact same `MLXArray`
        /// is still live or MLX's allocator pool reuses the same page-aligned
        /// range and Mach VM object ID.
        func bindCachedKV(_ array: MLXArray) -> Ref? {
            eval(array)
            let page = Int(getpagesize())
            let bytes = array.nbytes
            guard bytes >= page else { return nil }
            let data = array.asData(access: .noCopy)
            var expected = 1
            for (dim, stride) in zip(data.shape, data.strides).reversed() {
                if dim != 1 && stride != expected { return nil }
                expected *= dim
            }
            let address = data.data.withUnsafeBytes { Int(bitPattern: $0.baseAddress) }
            let base = address & ~(page - 1)
            let offset = address - base
            let length = (offset + bytes + page - 1) / page * page
            kvWrapperLock.lock()
            if let index = kvWrappers.firstIndex(where: {
                $0.owner === array && $0.base == base && $0.length == length
            }) {
                let entry = kvWrappers.remove(at: index)
                kvWrappers.append(entry)
                kvWrapperHits += 1
                kvWrapperLock.unlock()
                return Ref(entry.buffer, offset: offset)
            }
            kvWrapperLock.unlock()

            let objID = Qwen4NativeLayer.vmObjectID(at: base, minLength: length)
            let baseU = UInt(bitPattern: base)
            let endU = baseU &+ UInt(length)
            func overlaps(_ entry: KVWrapperEntry) -> Bool {
                let eBase = UInt(bitPattern: entry.base)
                let eEnd = eBase &+ UInt(entry.length)
                return eBase < endU && baseU < eEnd
            }
            kvWrapperLock.lock()
            if objID != 0,
                let index = kvWrappers.firstIndex(where: {
                    $0.base == base && $0.length == length && $0.vmObjectID == objID
                })
            {
                var entry = kvWrappers.remove(at: index)
                entry.owner = array
                kvWrappers.append(entry)
                kvWrapperHits += 1
                kvWrapperLock.unlock()
                return Ref(entry.buffer, offset: offset)
            }
            kvWrappers.removeAll { $0.owner == nil || overlaps($0) }
            kvWrapperLock.unlock()

            guard let pointer = UnsafeMutableRawPointer(bitPattern: base),
                let buffer = device.makeBuffer(
                    bytesNoCopy: pointer, length: length, options: sharedBufferOptions, deallocator: nil)
            else { return nil }

            kvWrapperLock.lock()
            kvWrappers.removeAll { $0.owner == nil || overlaps($0) }
            kvWrappers.append(
                KVWrapperEntry(base: base, length: length, vmObjectID: objID, buffer: buffer, owner: array))
            // 10 QSA layers + MTP * (K + V + groupKeys) * multi-block caches + ping-pong tails.
            if kvWrappers.count > 512 {
                kvWrappers.removeFirst(kvWrappers.count - 512)
            }
            kvWrapperMisses += 1
            kvWrapperLock.unlock()
            return Ref(buffer, offset: offset)
        }

        var sharedBufferOptions: MTLResourceOptions {
            driverConfig.untrackedBuffers
                ? [.storageModeShared, .hazardTrackingModeUntracked]
                : .storageModeShared
        }

        var privateBufferOptions: MTLResourceOptions {
            driverConfig.untrackedBuffers
                ? [.storageModePrivate, .hazardTrackingModeUntracked]
                : .storageModePrivate
        }

        func makeCommandBuffer() -> MTLCommandBuffer? {
            driverConfig.unretainedCommandBuffers
                ? queue.makeCommandBufferWithUnretainedReferences()
                : queue.makeCommandBuffer()
        }

        func makeComputeEncoder(on commandBuffer: MTLCommandBuffer) -> MTLComputeCommandEncoder? {
            driverConfig.concurrentEncoders
                ? commandBuffer.makeComputeCommandEncoder(dispatchType: .concurrent)
                : commandBuffer.makeComputeCommandEncoder()
        }

        @inline(__always)
        func barrier(_ encoder: MTLComputeCommandEncoder) {
            if driverConfig.concurrentEncoders || driverConfig.untrackedBuffers {
                encoder.memoryBarrier(scope: .buffers)
            }
        }

        func nextOrderEventValue() -> UInt64 {
            orderEventValue += 1
            return orderEventValue
        }

        func refreshResidencyIfIdle() {
            residency?.refreshIfIdle()
        }

        func flushPipelineCaches() {
            basePipelineCache.flush()
            rowsPipelineCache?.flush()
            rowsNAXPipelineCache?.flush()
            embedPLEPipelineCache?.flush()
        }

        /// Compiles ``Qwen4NativeEmbeddingAndPLEKernels/source`` once and
        /// shares its `MTLLibrary` and `MTLBinaryArchive` cache across both
        /// ``Qwen4NativeEmbedding`` and ``Qwen4NativePLE``.
        func embedPLELibraryAndCache() throws -> (library: MTLLibrary, cache: Qwen4NativePipelineCache) {
            if let lib = embedPLELibrary, let cache = embedPLEPipelineCache {
                return (lib, cache)
            }
            let compileOptions = MTLCompileOptions()
            compileOptions.languageVersion = .version3_1
            if #available(macOS 15.0, iOS 18.0, *) {
                compileOptions.mathMode = .safe
                compileOptions.mathFloatingPointFunctions = .precise
            } else {
                compileOptions.fastMathEnabled = false
            }
            let signature = "v=3.1|math=safe-precise|embed-ple|rowsMax=\(Qwen4NativeLayerRowsKernels.maximumRows)|qbits=356m"
            let cache = Qwen4NativePipelineCache(
                device: device, label: "qwen4-embed-ple",
                source: Qwen4NativeEmbeddingAndPLEKernels.source,
                compileSignature: signature, cacheDirectory: pipelineCacheDirectory)
            let library: MTLLibrary
            do {
                library = try device.makeLibrary(
                    source: Qwen4NativeEmbeddingAndPLEKernels.source, options: compileOptions)
            } catch {
                throw Qwen4Error.unsupportedArchitecture(
                    "native embed/PLE: kernels failed to compile: \(error)")
            }
            embedPLELibrary = library
            embedPLEPipelineCache = cache
            return (library, cache)
        }

        /// `a`, `b`, `c`, `d`: the bits and group of up to four matrix parts
        /// (unused ones any value). `aligned` sets `FC_ALIGNED` (function
        /// constant 9): pass `true` only when every bound packed weight buffer
        /// offset and row stride is verified 2-byte aligned.
        func specialized(
            _ name: String, _ a: (Int, Int), _ b: (Int, Int) = (8, 64),
            _ c: (Int, Int) = (8, 64), _ d: (Int, Int) = (8, 64),
            aligned: Bool = true
        ) throws -> MTLComputePipelineState {
            let key = "\(name)/\(a.0)/\(a.1)/\(b.0)/\(b.1)/\(c.0)/\(c.1)/\(d.0)/\(d.1)\(aligned ? "" : "/ua")"
            if let pipeline = cache[key] { return pipeline }
            let values = MTLFunctionConstantValues()
            let bindings: [(Int, Int)] = [
                (0, a.0), (1, a.1), (2, b.0), (3, b.1),
                (5, c.0), (6, c.1), (7, d.0), (8, d.1),
                (9, aligned ? 1 : 0),
            ]
            for (index, value) in bindings {
                var v = Int32(value)
                values.setConstantValue(&v, type: .int, index: index)
            }
            let function = try library.makeFunction(name: name, constantValues: values)
            let pipeline = try basePipelineCache.makeComputePipelineState(function: function)
            cache[key] = pipeline
            return pipeline
        }

        /// A rows kernel for `rows` rows (function constant 4), as
        /// ``specialized(_:_:_:_:_:aligned:)``.
        func specializedRows(
            _ name: String, _ a: (Int, Int), _ b: (Int, Int) = (8, 64),
            _ c: (Int, Int) = (8, 64), _ d: (Int, Int) = (8, 64), rows: Int,
            aligned: Bool = true
        ) throws -> MTLComputePipelineState {
            let key = "\(name)/\(a.0)/\(a.1)/\(b.0)/\(b.1)/\(c.0)/\(c.1)/\(d.0)/\(d.1)/rows \(rows)\(aligned ? "" : "/ua")"
            if let pipeline = cache[key] { return pipeline }
            let library: MTLLibrary
            let rowsCache: Qwen4NativePipelineCache
            if let made = rowsLibrary, let existingCache = rowsPipelineCache {
                library = made
                rowsCache = existingCache
            } else {
                let source = Qwen4NativeLayerKernels.source + Qwen4NativeLayerRowsKernels.source
                do {
                    library = try device.makeLibrary(source: source, options: options)
                } catch {
                    throw Qwen4Error.unsupportedArchitecture("native layer: the rows kernels do not compile: \(error)")
                }
                rowsLibrary = library
                let madeCache = Qwen4NativePipelineCache(
                    device: device, label: "qwen4-layer-rows", source: source,
                    compileSignature: "\(compileSignature)|rowsMax=\(Qwen4NativeLayerRowsKernels.maximumRows)|rsr=1",
                    cacheDirectory: pipelineCacheDirectory)
                rowsPipelineCache = madeCache
                rowsCache = madeCache
            }
            let values = MTLFunctionConstantValues()
            let bindings: [(Int, Int)] = [
                (0, a.0), (1, a.1), (2, b.0), (3, b.1), (4, rows),
                (5, c.0), (6, c.1), (7, d.0), (8, d.1),
                (9, aligned ? 1 : 0),
            ]
            for (index, value) in bindings {
                var v = Int32(value)
                values.setConstantValue(&v, type: .int, index: index)
            }
            let function = try library.makeFunction(name: name, constantValues: values)
            let pipeline = try rowsCache.makeComputePipelineState(function: function)
            cache[key] = pipeline
            return pipeline
        }

        /// Metal 4.0 NAX rows kernel (`Q4N_USE_NAX=1`, `mpp::tensor_ops::matmul2d`)
        /// for `rows` in `5...8`, compiled lazily only on macOS 26+ / iOS 26+
        /// (gated at runtime on `.apple10` unless explicitly requested via
        /// `driverConfig.rowsMatmulMode == .nax`).
        func specializedRowsNAX(
            _ name: String, _ a: (Int, Int), _ b: (Int, Int) = (8, 64),
            _ c: (Int, Int) = (8, 64), _ d: (Int, Int) = (8, 64), rows: Int,
            aligned: Bool = true
        ) throws -> MTLComputePipelineState {
            guard #available(macOS 26.0, iOS 26.0, *) else {
                throw Qwen4Error.unsupportedArchitecture("native layer NAX: requires macOS 26 / iOS 26")
            }
            let key = "\(name)/nax/\(a.0)/\(a.1)/\(b.0)/\(b.1)/\(c.0)/\(c.1)/\(d.0)/\(d.1)/rows \(rows)\(aligned ? "" : "/ua")"
            if let pipeline = cache[key] { return pipeline }
            let library: MTLLibrary
            let naxCache: Qwen4NativePipelineCache
            if let made = rowsNAXLibrary, let existingCache = rowsNAXPipelineCache {
                library = made
                naxCache = existingCache
            } else {
                let naxOptions = MTLCompileOptions()
                var macros: [String: NSObject] = ["Q4N_USE_NAX": NSNumber(value: 1)]
                if activationBytes == 4 {
                    macros["Q4N_F32"] = NSNumber(value: 1)
                }
                if expertFP16Macro != 0 {
                    macros["Q4N_EXPERT_FP16"] = NSNumber(value: expertFP16Macro)
                }
                naxOptions.preprocessorMacros = macros
                naxOptions.languageVersion = .version4_0
                naxOptions.mathMode = .safe
                let source = Qwen4NativeLayerKernels.source + Qwen4NativeLayerRowsKernels.source
                do {
                    library = try device.makeLibrary(source: source, options: naxOptions)
                } catch {
                    throw Qwen4Error.unsupportedArchitecture("native layer NAX: kernels do not compile: \(error)")
                }
                rowsNAXLibrary = library
                let madeCache = Qwen4NativePipelineCache(
                    device: device, label: "qwen4-layer-rows-nax", source: source,
                    compileSignature: "\(compileSignature)|v=4.0|nax=1|rowsMax=\(Qwen4NativeLayerRowsKernels.maximumRows)",
                    cacheDirectory: pipelineCacheDirectory)
                rowsNAXPipelineCache = madeCache
                naxCache = madeCache
            }
            let values = MTLFunctionConstantValues()
            let bindings: [(Int, Int)] = [
                (0, a.0), (1, a.1), (2, b.0), (3, b.1), (4, rows),
                (5, c.0), (6, c.1), (7, d.0), (8, d.1),
                (9, aligned ? 1 : 0),
            ]
            for (index, value) in bindings {
                var v = Int32(value)
                values.setConstantValue(&v, type: .int, index: index)
            }
            let function = try library.makeFunction(name: name, constantValues: values)
            let pipeline = try naxCache.makeComputePipelineState(function: function)
            cache[key] = pipeline
            return pipeline
        }

        /// Resolved dense matmul backend for `M = 5...8` verify passes.
        /// `M = 1...4` always uses scalar `qmv` (0 bit diffs vs `main`).
        var resolvedRowsMatmulMode: Qwen4NativeRowsMatmulMode {
            switch driverConfig.rowsMatmulMode {
            case .qmv:
                return .qmv
            case .mma:
                return .mma
            case .nax:
                if #available(macOS 26.0, iOS 26.0, *) {
                    return .nax
                }
                return .mma
            case .auto:
                if supportsApple10 {
                    return .nax
                }
                // Keep read-once scalar `qmv` as default on non-Apple10 until
                // M1 Max A/B proves `qmv_mma` wins.
                return .qmv
            }
        }

        /// Resolves ``Qwen4NativeExpertFP16Mode`` against hardware GPU family
        /// capabilities: `.apple10` -> `.fp16`, `.apple9` -> `.dual`, earlier
        /// GPUs -> `.off` (bit-identical FP32).
        static func resolveExpertFP16Mode(
            _ mode: Qwen4NativeExpertFP16Mode, supportsApple9: Bool, supportsApple10: Bool
        ) -> Qwen4NativeExpertFP16Mode {
            switch mode {
            case .off: return .off
            case .dual: return .dual
            case .fp16: return .fp16
            case .auto:
                if supportsApple10 { return .fp16 }
                if supportsApple9 { return .dual }
                return .off
            }
        }

        /// Bytes of one activation, and its dtype: BF16, or float32 for the
        /// test-only build that rounds no activation (`Q4N_F32`).
        let activationBytes: Int
        let activationDType: DType

        public convenience init(device given: MTLDevice? = nil) throws {
            try self.init(
                device: given, float32Activations: false, driverConfig: .fromEnvironment(),
                pipelineCacheDirectory: nil)
        }

        /// `float32Activations`: the same kernels with every activation and
        /// accumulation in float32, the weights dequantised as before; for a
        /// check of the kernels' arithmetic, never for the decode pass.
        init(
            device given: MTLDevice?,
            float32Activations: Bool,
            driverConfig: Qwen4NativeDriverConfig = .fromEnvironment(),
            pipelineCacheDirectory: URL? = nil
        ) throws {
            guard let device = given ?? MTLCreateSystemDefaultDevice(),
                let queue = device.makeCommandQueue(maxCommandBufferCount: 256) ?? device.makeCommandQueue()
            else { throw Qwen4Error.unsupportedArchitecture("native layer: no Metal device") }
            activationBytes = float32Activations ? 4 : 2
            activationDType = float32Activations ? .float32 : .bfloat16
            let supportsApple9 = device.supportsFamily(.apple9)
            let supportsApple10: Bool
            if #available(macOS 26.0, iOS 26.0, *) {
                supportsApple10 = device.supportsFamily(.apple10)
            } else {
                supportsApple10 = false
            }
            let resolvedExpertFP16 = Self.resolveExpertFP16Mode(
                driverConfig.expertFP16Mode, supportsApple9: supportsApple9, supportsApple10: supportsApple10)
            let expertFP16Macro: Int
            switch resolvedExpertFP16 {
            case .off, .auto: expertFP16Macro = 0
            case .dual: expertFP16Macro = 1
            case .fp16: expertFP16Macro = 2
            }
            let options = MTLCompileOptions()
            var macros = [String: NSObject]()
            if float32Activations { macros["Q4N_F32"] = NSNumber(value: 1) }
            if expertFP16Macro != 0 { macros["Q4N_EXPERT_FP16"] = NSNumber(value: expertFP16Macro) }
            if !macros.isEmpty { options.preprocessorMacros = macros }
            options.languageVersion = .version3_1
            if #available(macOS 15.0, iOS 18.0, *) {
                options.mathMode = .safe
            } else {
                options.fastMathEnabled = false
            }
            let signature = "f32=\(float32Activations ? 1 : 0)|expfp16=\(expertFP16Macro)|v=3.1|math=safe|qbits=356m6|fcA=1|hc=1"
            let library: MTLLibrary
            do {
                library = try device.makeLibrary(source: Qwen4NativeLayerKernels.source, options: options)
            } catch {
                throw Qwen4Error.unsupportedArchitecture("native layer: the kernels do not compile: \(error)")
            }
            self.device = device
            self.queue = queue
            self.library = library
            self.options = options
            self.pipelineCacheDirectory = pipelineCacheDirectory
            self.compileSignature = signature
            self.supportsApple9 = supportsApple9
            self.supportsApple10 = supportsApple10
            self.resolvedExpertFP16Mode = resolvedExpertFP16
            self.expertFP16Macro = expertFP16Macro
            self.basePipelineCache = Qwen4NativePipelineCache(
                device: device, label: "qwen4-layer", source: Qwen4NativeLayerKernels.source,
                compileSignature: signature, cacheDirectory: pipelineCacheDirectory)
            self.driverConfig = driverConfig
            self.residency =
                driverConfig.staticResidencySet
                ? Qwen4NativeResidency(
                    device: device, queue: queue, requestResidency: driverConfig.requestResidency,
                    idleRefreshSeconds: driverConfig.idleRefreshSeconds,
                    reservedHeadroomBytes: driverConfig.residencyReservedHeadroomBytes)
                : nil
            self.orderEvent = driverConfig.untrackedBuffers ? device.makeEvent() : nil
            for name in Qwen4NativeLayerKernels.names { _ = try specialized(name, (8, 64)) }
            self.basePipelineCache.flush()
        }

        deinit {
            residency?.teardown(from: queue)
        }
    }

    /// Wraps MLX arrays' own bytes as Metal buffers.
    ///
    /// An evaluated, row-contiguous MLX array on the GPU lives in memory
    /// Metal can wrap: the page that holds its first byte through the page
    /// that holds its last, as `makeBuffer(bytesNoCopy:)` with the array's
    /// offset into the first page. The layer keeps the arrays alive. An
    /// array smaller than a page is copied (norm vectors, the shared expert's
    /// scalar gate), and so is one that is not contiguous; both are counted.
    final class WeightBinder {
        let device: MTLDevice
        let bufferOptions: MTLResourceOptions
        private(set) var retained = [MLXArray]()
        private(set) var buffers = [MTLBuffer]()
        private(set) var boundBytes = 0
        private(set) var copiedBytes = 0
        let page = Int(getpagesize())

        init(device: MTLDevice, bufferOptions: MTLResourceOptions = .storageModeShared) {
            self.device = device
            self.bufferOptions = bufferOptions
        }

        func bind(_ array: MLXArray, _ name: String) throws -> Ref {
            eval(array)
            let bytes = array.nbytes
            let data = array.asData(access: .noCopy)
            var expected = 1
            var contiguous = true
            for (dim, stride) in zip(data.shape, data.strides).reversed() {
                if dim != 1 && stride != expected { contiguous = false }
                expected *= dim
            }
            if contiguous && bytes >= page {
                let address = data.data.withUnsafeBytes { Int(bitPattern: $0.baseAddress) }
                let base = address & ~(page - 1)
                let offset = address - base
                let length = (offset + bytes + page - 1) / page * page
                if let pointer = UnsafeMutableRawPointer(bitPattern: base),
                    let buffer = device.makeBuffer(
                        bytesNoCopy: pointer, length: length, options: bufferOptions,
                        deallocator: nil)
                {
                    retained.append(array)
                    buffers.append(buffer)
                    boundBytes += bytes
                    return Ref(buffer, offset: offset)
                }
                guard bytes < (1 << 20) else {
                    throw Qwen4Error.unsupportedArchitecture(
                        "native layer: \(name) (\(bytes) B) cannot be bound without a copy")
                }
            }
            let copied = array.asData(access: .copy).data
            guard let buffer = device.makeBuffer(
                length: Swift.max(16, copied.count), options: bufferOptions)
            else {
                throw Qwen4Error.unsupportedArchitecture("native layer: no buffer for \(name)")
            }
            copied.withUnsafeBytes { raw in
                if let base = raw.baseAddress, raw.count > 0 {
                    buffer.contents().copyMemory(from: base, byteCount: raw.count)
                }
            }
            buffers.append(buffer)
            copiedBytes += bytes
            return Ref(buffer)
        }
    }

    /// An evaluated array's own bytes as a Metal buffer, without a copy, as
    /// ``WeightBinder`` binds a weight; nil for an array under a page or not
    /// row-contiguous. The caller keeps the array alive while the buffer is
    /// read.
    static func boundInPlace(
        _ array: MLXArray, device: MTLDevice, options: MTLResourceOptions = .storageModeShared
    ) -> Ref? {
        eval(array)
        let page = Int(getpagesize())
        let bytes = array.nbytes
        guard bytes >= page else { return nil }
        let data = array.asData(access: .noCopy)
        var expected = 1
        for (dim, stride) in zip(data.shape, data.strides).reversed() {
            if dim != 1 && stride != expected { return nil }
            expected *= dim
        }
        let address = data.data.withUnsafeBytes { Int(bitPattern: $0.baseAddress) }
        let base = address & ~(page - 1)
        let offset = address - base
        let length = (offset + bytes + page - 1) / page * page
        guard let pointer = UnsafeMutableRawPointer(bitPattern: base),
            let buffer = device.makeBuffer(
                bytesNoCopy: pointer, length: length, options: options, deallocator: nil)
        else { return nil }
        return Ref(buffer, offset: offset)
    }

    /// The dimensions the kernels run at.
    public struct Shape: Sendable, Equatable {
        public let hidden: Int
        public let streams: Int
        public let lowRank: Int
        public let gatedDeltaNet: Qwen4GatedDeltaNet.Geometry
        public let sparseAttention: Qwen4SparseAttentionGeometry?
        public let experts: Int
        public let topK: Int
        public let expertIntermediate: Int
        public let sharedIntermediate: Int
    }

    /// The buffers a layer's kernels write and read again within one run of
    /// the layer: the streams, the mixers' products, the attention's and the
    /// experts' intermediates. A decode pass gives every layer one
    /// workspace, since its layers run one after another; a layer made
    /// alone has its own.
    ///
    /// The streams are two buffers that a pass's layers take in turn: layer
    /// `i` reads `hidden[i % 2]` and writes `hidden[(i + 1) % 2]`, so a
    /// layer's input is still there after it has run, until the next layer
    /// has run.
    final class Workspace {
        /// The layers' common dimensions and the Gated DeltaNet geometry.
        let shape: Shape
        /// The sparse-attention geometry its attention buffers are made for;
        /// nil when it has none.
        let attention: Qwen4SparseAttentionGeometry?
        let activationBytes: Int
        let hidden: [MTLBuffer]
        let hiddenMid: MTLBuffer
        let normedA: MTLBuffer
        let normedF: MTLBuffer
        let lowA: MTLBuffer
        let lowF: MTLBuffer
        let mixedA: MTLBuffer
        let mixedF: MTLBuffer
        let sharedAct: MTLBuffer
        let sharedGateLogit: MTLBuffer
        let act: MTLBuffer
        let convOut: MTLBuffer
        let z: MTLBuffer
        let beta: MTLBuffer
        let decay: MTLBuffer
        let gatedNormed: MTLBuffer
        let qkvi: MTLBuffer?
        let queries: MTLBuffer?
        let idxQ: MTLBuffer?
        let partM: MTLBuffer?
        let partL: MTLBuffer?
        let partO: MTLBuffer?
        let gated: MTLBuffer?
        /// Bytes of every buffer.
        let bytes: Int

        init(
            device: MTLDevice, shape s: Shape, attention ag: Qwen4SparseAttentionGeometry?,
            activationBytes e: Int, bufferOptions: MTLResourceOptions = .storageModeShared,
            scratchOptions: MTLResourceOptions? = nil
        ) throws {
            var total = 0
            let scratch = scratchOptions ?? bufferOptions
            func shared(_ bytes: Int) throws -> MTLBuffer {
                guard let b = device.makeBuffer(length: Swift.max(16, bytes), options: bufferOptions) else {
                    throw Qwen4Error.unsupportedArchitecture("native layer: no buffer of \(bytes) B")
                }
                total += b.length
                return b
            }
            func buffer(_ bytes: Int) throws -> MTLBuffer {
                guard let b = device.makeBuffer(length: Swift.max(16, bytes), options: scratch) else {
                    throw Qwen4Error.unsupportedArchitecture("native layer: no buffer of \(bytes) B")
                }
                total += b.length
                return b
            }
            let width = s.streams * s.hidden
            let g = s.gatedDeltaNet
            shape = s
            attention = ag
            activationBytes = e
            hidden = [try shared(e * width), try shared(e * width)]
            hiddenMid = try buffer(e * width)
            normedA = try buffer(e * width)
            normedF = try buffer(e * width)
            lowA = try buffer(e * (s.lowRank + s.streams))
            lowF = try buffer(e * (s.lowRank + s.streams))
            mixedA = try buffer(e * s.hidden)
            mixedF = try buffer(e * s.hidden)
            sharedAct = try buffer(e * s.sharedIntermediate)
            sharedGateLogit = try buffer(e)
            act = try buffer(e * s.topK * s.expertIntermediate)
            convOut = try buffer(e * g.convChannels)
            z = try buffer(e * g.valueDim)
            beta = try buffer(4 * g.valueHeads)
            decay = try buffer(4 * g.valueHeads)
            gatedNormed = try buffer(e * g.valueDim)
            if let ag {
                let queryWidth = ag.heads * ag.headDimension
                qkvi = try buffer(e * Self.inRows(ag))
                queries = try buffer(e * queryWidth)
                idxQ = try buffer(e * ag.indexerHeads * ag.indexerHeadDimension)
                partM = try buffer(4 * ag.heads * attentionChunks)
                partL = try buffer(4 * ag.heads * attentionChunks)
                partO = try buffer(4 * ag.heads * attentionChunks * ag.headDimension)
                gated = try buffer(e * queryWidth)
            } else {
                qkvi = nil
                queries = nil
                idxQ = nil
                partM = nil
                partL = nil
                partO = nil
                gated = nil
            }
            bytes = total
            guard total == Self.bytes(shape: s, attention: ag, activationBytes: e) else {
                throw Qwen4Error.unsupportedArchitecture(
                    "native layer: the workspace made \(total) B; bytes(shape:attention:activationBytes:) prices "
                        + "\(Self.bytes(shape: s, attention: ag, activationBytes: e))")
            }
        }

        /// The rows of a sparse-attention layer's input projection.
        static func inRows(_ ag: Qwen4SparseAttentionGeometry) -> Int {
            2 * ag.heads * ag.headDimension + 2 * ag.keyValueHeads * ag.headDimension
                + (ag.indexerHeads + 1) * ag.indexerHeadDimension
        }

        /// Bytes of the buffers a workspace of `shape` makes.
        static func bytes(shape s: Shape, attention ag: Qwen4SparseAttentionGeometry?, activationBytes e: Int = 2)
            -> Int
        {
            func b(_ bytes: Int) -> Int { Swift.max(16, bytes) }
            let width = s.streams * s.hidden
            let g = s.gatedDeltaNet
            var total = 5 * b(e * width) + 2 * b(e * (s.lowRank + s.streams)) + 2 * b(e * s.hidden)
                + b(e * s.sharedIntermediate) + b(e) + b(e * s.topK * s.expertIntermediate) + b(e * g.convChannels) + 2 * b(e * g.valueDim) + 2 * b(4 * g.valueHeads)
            if let ag {
                let queryWidth = ag.heads * ag.headDimension
                total += b(e * inRows(ag)) + 2 * b(e * queryWidth)
                    + b(e * ag.indexerHeads * ag.indexerHeadDimension)
                    + 2 * b(4 * ag.heads * attentionChunks)
                    + b(4 * ag.heads * attentionChunks * ag.headDimension)
            }
            return total
        }

        /// Every Metal buffer owned by this workspace (for static residency registration).
        var allBuffers: [MTLBuffer] {
            var list: [MTLBuffer] = hidden + [
                hiddenMid, normedA, normedF, lowA, lowF, mixedA, mixedF, sharedAct, sharedGateLogit,
                act, convOut, z, beta, decay, gatedNormed,
            ]
            if let qkvi, let queries, let idxQ, let partM, let partL, let partO, let gated {
                list += [qkvi, queries, idxQ, partM, partL, partO, gated]
            }
            return list
        }

        /// Whether a layer of `shape` (its attention at `ag` for a
        /// sparse-attention layer) can run in it.
        func fits(_ s: Shape, attention ag: Qwen4SparseAttentionGeometry?, activationBytes e: Int) -> Bool {
            s.hidden == shape.hidden && s.streams == shape.streams && s.lowRank == shape.lowRank
                && s.gatedDeltaNet == shape.gatedDeltaNet && s.topK == shape.topK
                && s.expertIntermediate == shape.expertIntermediate
                && s.sharedIntermediate == shape.sharedIntermediate && e == activationBytes
                && (ag == nil || ag == attention)
        }
    }

    /// Where each of a layer's own values lies in its own buffer
    /// (``own``), each at a multiple of 256 bytes: the router's logits, the
    /// routed ids, their weights and their slots, which a pass reads after
    /// its step; a sparse-attention layer's rotary table, the position's key
    /// and value, the open group's raw indexer keys, the group key the
    /// position completes, and a page each for a cache's keys and values
    /// under a page. The buffer is whole pages.
    struct OwnLayout {
        /// Blocks per cache array (`K`, `V`, `groupKeys`) whose GPU addresses fit
        /// inline in ``own`` without allocating an overflow address buffer
        /// (256 blocks = 524,288 tokens at `blockPositions = 2,048`).
        static let inlineBlockAddressCapacity = 256
        var logits = 0, ids = 0, routeWeights = 0, slots = 0
        var rope = 0, newKey = 0, newValue = 0, rawKeys = 0, groupKey = 0
        var selectedGroups = 0, blockAddrs = 0
        var smallKeys = 0, smallValues = 0, smallGroupKeys = 0
        let length: Int

        init(shape s: Shape, activationBytes e: Int) {
            let page = Int(getpagesize())
            var end = 0
            func take(_ bytes: Int) -> Int {
                let start = end
                end = (end + Swift.max(16, bytes) + 255) / 256 * 256
                return start
            }
            logits = take(e * s.experts)
            ids = take(4 * s.topK)
            routeWeights = take(e * s.topK)
            slots = take(4 * s.topK)
            if let ag = s.sparseAttention {
                let kv = ag.keyValueHeads * ag.headDimension
                rope = take(4 * 4 * (ag.rotaryDimension / 2))
                newKey = take(e * kv)
                newValue = take(e * kv)
                rawKeys = take(e * ag.compressRatio * ag.indexerHeadDimension)
                groupKey = take(e * ag.indexerHeadDimension)
                selectedGroups = take(4 * ag.groupBudget)
                blockAddrs = take(3 * Self.inlineBlockAddressCapacity * 8)
                smallKeys = take(page)
                smallValues = take(page)
                smallGroupKeys = take(page)
            }
            length = (end + page - 1) / page * page
        }
    }

    /// Bytes of a layer of `shape`'s own buffers: ``OwnLayout``'s, and, for
    /// a Gated DeltaNet layer made alone, the four state buffers it steps
    /// between (``setState(_:)``). A pass's layer holds no state of its own.
    static func ownBytes(shape s: Shape, activationBytes e: Int = 2, ownsState: Bool) -> Int {
        var total = OwnLayout(shape: s, activationBytes: e).length
        if ownsState && s.sparseAttention == nil {
            let g = s.gatedDeltaNet
            total += 2 * Swift.max(16, e * (g.convKernel - 1) * g.convChannels)
                + 2 * Swift.max(16, 4 * g.valueHeads * g.keyHeadDim * g.valueHeadDim)
        }
        return total
    }

    struct GatedDeltaNetPart {
        let inProjection: Matrix
        let outProjection: Matrix
        let convWeight: Ref
        let aLog: Ref
        let dtBias: Ref
        let gatedNormWeight: Ref
        /// The state the step reads and the state it writes: the layer's own
        /// buffers (a layer made alone), or ones a decode pass binds
        /// (``bindState(convInputs:recurrent:convOut:recurrentOut:positions:)``).
        /// The step may write the state it reads.
        var convStateIn: Ref
        var convStateOut: Ref
        var recurrentIn: Ref
        var recurrentOut: Ref
        /// A layer made alone: its own state buffers. Nil in a pass's layer.
        let own: (convIn: MTLBuffer, convOut: MTLBuffer, recurrentIn: MTLBuffer, recurrentOut: MTLBuffer)?
    }

    struct SparseAttentionPart {
        let geometry: Qwen4SparseAttentionGeometry
        let rotary: Qwen4SparseAttentionRotary
        let inProjection: Matrix
        let outProjection: Matrix
        let queryNorm: Ref
        let keyNorm: Ref
        let indexQueryNorm: Ref
        let indexKeyNorm: Ref
        /// In the layer's own buffer (``OwnLayout``).
        let rope: Ref
        let newKey: Ref
        let newValue: Ref
        let rawKeys: Ref
        let groupKey: Ref
        let selectedGroups: Ref
        let blockAddrs: Ref
        let smallKeys: Ref
        let smallValues: Ref
        let smallGroupKeys: Ref
    }

    /// The cache a sparse-attention step reads, where its arrays are
    /// (``setCache(_:)``). Below ``Qwen4SparseAttentionGeometry/firstSelectingPosition``
    /// with at most two cache blocks, `useBlockTable` is false and the dense
    /// attention reads `keysA`/`keysB` directly; for selecting positions or
    /// caches with more than two blocks, `useBlockTable` is true and the
    /// indexer and sparse/multi-block attention index arbitrary blocks through
    /// GPU virtual address tables backed by `indirectResources`. `arrays` keeps
    /// every wrapped MLX array alive while the layer may read them.
    struct CacheBinding {
        let quantMode: Qwen4KVQuantMode
        let keysA: Ref
        let valuesA: Ref
        let keysB: Ref
        let valuesB: Ref
        let segA: Int
        let useBlockTable: Bool
        let keyBlockAddrs: Ref
        let valueBlockAddrs: Ref
        let groupKeyBlockAddrs: Ref
        let indirectResources: [MTLResource]
        let overflowBlockAddrs: MTLBuffer?
        let arrays: [MLXArray]
    }

    public let kind: Kind
    public let shape: Shape
    let kernels: Kernels
    var device: MTLDevice { kernels.device }
    var queue: MTLCommandQueue { kernels.queue }
    var attention: Parameters
    var feedForward: Parameters
    private let binder: WeightBinder

    // Weights shared by both kinds.
    let attentionNorm: Ref
    let feedForwardNorm: Ref
    let attentionDown: Matrix
    let attentionUp: Matrix
    let feedForwardDown: Matrix
    let feedForwardUp: Matrix
    let router: Ref
    let sharedGate: Matrix
    let sharedUp: Matrix
    let sharedDown: Matrix
    let sharedExpertGate: Matrix
    /// The routed experts the expert kernels read: every expert of the
    /// layer, or a held pool's slab (``bindExperts(_:)``), indexed by
    /// ``expertRows``.
    private(set) var expertGate: Matrix
    private(set) var expertUp: Matrix
    private(set) var expertDown: Matrix
    /// The stacks the layer was built with, and the identity of their packed
    /// gate array so a held slab already bound in `init` is reused without
    /// re-wrapping or committing the residency set.
    let ownExperts: (gate: Matrix, up: Matrix, down: Matrix)
    private let ownExpertsKey: ObjectIdentifier
    /// The arrays a slab binding keeps alive, its Metal buffers, and the gate
    /// array it was made from, so a slab is wrapped once.
    private var boundExperts: [MLXArray] = []
    private var boundExpertBuffers: [MTLBuffer] = []
    private var registeredPermanentBuffers: [MTLBuffer] = []
    private(set) var boundExpertsKey: ObjectIdentifier?
    private(set) var gatedDeltaNetPart: GatedDeltaNetPart?
    let sparseAttentionPart: SparseAttentionPart?
    /// Whether a Gated DeltaNet layer has a state to read: always for a
    /// layer made alone (its own buffers, zero until ``setState(_:)``); for
    /// a pass's layer once the pass has bound one.
    private(set) var stateIsSet = false
    private(set) var cacheBinding: CacheBinding?
    private var lastCachedKVLength = 0
    var cachedKVWrapperHits: Int { kernels.kvWrapperHits }
    var cachedKVWrapperMisses: Int { kernels.kvWrapperMisses }
    /// A verify pass's buffers and pipelines for several rows, made by the
    /// pass at its first verify (``makeRows(workspace:hiddenIn:hiddenOut:)``); nil before.
    var rows: Rows?
    /// Whether a sparse-attention layer has a cache to append to: set by
    /// ``setCache(_:)``. Until then its attention has no positions to
    /// divide over, and ``checkReady()`` refuses it by name.
    var cacheIsSet: Bool { cacheBinding != nil }

    /// The buffers the layer's kernels share with the other layers of a
    /// pass, or its own (``ownsWorkspace``).
    let workspace: Workspace
    let ownsWorkspace: Bool

    // Activations. `hiddenIn` is the previous layer's output in a chain.
    var hiddenIn: Ref
    var hiddenOut: MTLBuffer
    var hiddenMid: MTLBuffer { workspace.hiddenMid }
    var normedA: MTLBuffer { workspace.normedA }
    var normedF: MTLBuffer { workspace.normedF }
    var lowA: MTLBuffer { workspace.lowA }
    var lowF: MTLBuffer { workspace.lowF }
    var mixedA: MTLBuffer { workspace.mixedA }
    var mixedF: MTLBuffer { workspace.mixedF }
    var sharedAct: MTLBuffer { workspace.sharedAct }
    var sharedGateLogit: MTLBuffer { workspace.sharedGateLogit }
    var act: MTLBuffer { workspace.act }
    /// The layer's own buffer (``OwnLayout``).
    let own: MTLBuffer
    let logits: Ref
    let ids: Ref
    let routeWeights: Ref
    /// The row of each routed expert in the expert stacks: ``ids`` itself
    /// over every expert of the layer, ``slots`` over a held pool's slab,
    /// written by the host from the pool's lease.
    private(set) var expertRows: Ref
    let slots: Ref

    /// The pipeline of each kernel role of this layer, specialised to its
    /// matrices' widths and groups.
    var pipelines: [String: MTLComputePipelineState]
    private var expertGateUpAligned = true
    private var expertDownAligned = true
    /// Lazily compiled pipelines for quantized QSA KV cache modes (`.q8` / `.q4`).
    var quantPipelines = [String: MTLComputePipelineState]()

    func quantPipelineKey(_ name: String, mode: Qwen4KVQuantMode, headDimension: Int) -> String {
        let bits = mode.quantBits!
        let gs = Qwen4KVQuantMode.groupSize(for: headDimension)
        return "\(name)/\(bits)/\(gs)"
    }

    func ensureQuantPipelines(
        for mode: Qwen4KVQuantMode, geometry g: Qwen4SparseAttentionGeometry
    ) throws {
        guard let bits = mode.quantBits else { return }
        let gs = Qwen4KVQuantMode.groupSize(for: g.headDimension)
        let perKV = g.heads / g.keyValueHeads
        for name in ["q4n_qsa_prep_q", "q4n_qsa_attend_q", "q4n_qsa_attend_sparse_q"] {
            let key = "\(name)/\(bits)/\(gs)"
            if quantPipelines[key] == nil {
                let pipe = try kernels.specialized(name, (bits, gs))
                if name != "q4n_qsa_prep_q" {
                    guard pipe.maxTotalThreadsPerThreadgroup >= 32 * perKV else {
                        throw Qwen4Error.unsupportedArchitecture(
                            "native layer: \(key) takes \(pipe.maxTotalThreadsPerThreadgroup) threads, "
                                + "fewer than \(32 * perKV)")
                    }
                }
                quantPipelines[key] = pipe
            }
        }
    }

    /// Routed-expert row groups a gate and up threadgroup takes (at most four
    /// simdgroup pairs, 16 rows, keeping 256 threads/TG so three threadgroups
    /// fit per core at 768 max threads), fewer if the pipeline allows fewer
    /// threads.
    let expertRowGroups: Int
    /// Whether the single-row down kernels use the hoisted 512-dim entry points
    /// (`q4n_experts_down_*_512`).
    let useDown512: Bool
    /// Row groups of four a mixer down threadgroup takes (256 threads each);
    /// four took as long as one on the M1 Pro.
    let mixerRowGroups = 1
    /// The decode position: the Gated DeltaNet state's, or the cache's length.
    public private(set) var position = 0

    /// Bytes of the weights the kernels read.
    public let weightBytes: Int
    /// Of them, bytes bound without a copy and bytes copied.
    public var boundWeightBytes: Int { binder.boundBytes }
    /// Arrays smaller than a page (norm vectors, the shared expert's scalar
    /// gate), and any not contiguous. Matrices the loader holds apart are
    /// read where they are, not joined.
    public var copiedWeightBytes: Int { binder.copiedBytes }
    /// Bytes of the layer's own buffers (``ownBytes(shape:activationBytes:ownsState:)``),
    /// its workspace when the workspace is its own, and the copied weights.
    public let activationBytes: Int

    // MARK: - Building

    /// - Parameters:
    ///   - weights: a layer's dense weights, as ``Qwen4Model`` loads them.
    ///   - experts: every routed expert of the layer, stacked, slot `e`
    ///     expert `e`; or a held pool's slab, whose slots the pass names
    ///     (``bindExperts(_:)``, ``setSlots(_:)``).
    ///   - attention: the sparse-attention geometry, for a sparse-attention
    ///     layer.
    ///   - workspace: a decode pass's workspace, shared with its other
    ///     layers; such a layer holds no Gated DeltaNet state of its own and
    ///     steps the states the pass binds. Nil: the layer's own workspace
    ///     and state buffers.
    init(
        weights: Qwen4LayerWeights, experts: Qwen4MoE.ExpertStacks,
        geometry g: Qwen4GatedDeltaNet.Geometry, attention ag: Qwen4SparseAttentionGeometry? = nil,
        topK: Int, behaviour: Qwen4ArtifactBehaviour, eps: Float, kernels given: Kernels? = nil,
        workspace sharedWorkspace: Workspace? = nil, registerInResidency: Bool = true
    ) throws {
        let kernels = try given ?? Kernels()
        let device = kernels.device
        let e = kernels.activationBytes
        let kind: Kind
        switch weights.mixer {
        case .gatedDeltaNet: kind = .gatedDeltaNet
        case .sparseAttention: kind = .sparseAttention
        }
        guard weights.ple == nil else {
            throw Qwen4Error.unsupportedArchitecture("native layer: the PLE layer is not covered")
        }
        guard behaviour.routerArithmetic == .softmaxThenTopK else {
            throw Qwen4Error.unsupportedArchitecture(
                "native layer: router arithmetic \(behaviour.routerArithmetic.rawValue); "
                    + "only softmax-then-top-k is covered")
        }
        if kind == .sparseAttention && ag == nil {
            throw Qwen4Error.unsupportedArchitecture("native layer: a sparse-attention layer needs its geometry")
        }
        let normMode: Int32 = behaviour.normConvention == .offsetOne ? 0 : 2
        let a = weights.attentionMixer
        let f = weights.feedForwardMixer
        let shared = weights.shared
        let streams = a.streams
        let hidden = a.hidden
        let lowRank = a.lowRank

        func check(_ condition: Bool, _ what: @autoclosure () -> String) throws {
            if !condition { throw Qwen4Error.unsupportedArchitecture("native layer: \(what())") }
        }
        func block(_ bits: Int) -> Int { 256 }
        func expertBlock(_ bits: Int) -> Int { bits == 4 ? 512 : 256 }
        try check(f.streams == streams && f.hidden == hidden && f.lowRank == lowRank,
            "the two mixers differ in shape")
        try check([1, 2, 4, 8].contains(streams),
            "\(streams) streams; the mixer down's eighths of S * D must each lie in one stream")
        try check(lowRank <= 512 && hidden % 256 == 0, "rank \(lowRank), hidden \(hidden)")
        try check(topK >= 1 && topK <= 8, "top \(topK)")
        guard let stacked = experts.gate.experts else {
            throw Qwen4Error.unsupportedArchitecture("native layer: experts are not a stack")
        }
        // The router's experts; the stack holds every one of them, or a held
        // pool's slab of fewer, indexed by slots.
        let expertCount = weights.router.dim(0)
        try check(expertCount % 128 == 0 && expertCount <= 1024 && topK <= expertCount,
            "\(expertCount) experts; the routing kernel takes a multiple of 128")
        try check(stacked >= topK && stacked <= expertCount, "a stack of \(stacked) experts")
        try check(experts.hidden == hidden, "experts' hidden \(experts.hidden)")
        let sharedIntermediate = shared.gate.outFeatures
        let shape = Shape(
            hidden: hidden, streams: streams, lowRank: lowRank, gatedDeltaNet: g,
            sparseAttention: kind == .sparseAttention ? ag : nil, experts: expertCount, topK: topK,
            expertIntermediate: experts.intermediate, sharedIntermediate: sharedIntermediate)

        let binder = WeightBinder(device: device, bufferOptions: kernels.sharedBufferOptions)
        var weightBytes = 0
        func plain(_ array: MLXArray, _ name: String) throws -> Ref {
            guard array.dtype == .bfloat16 else {
                throw Qwen4Error.unsupportedArchitecture("native layer: \(name) is \(array.dtype), not BF16")
            }
            weightBytes += array.nbytes
            return try binder.bind(array, name)
        }
        /// Matrices that share an input, read in row order where each is:
        /// a kernel takes four rows at a time from one matrix, so every one
        /// but the last has a multiple of four rows. Parts may differ in
        /// bit width and group size.
        func matrix(_ parts: [AffineWeights], _ name: String) throws -> Matrix {
            let first = parts[0]
            try check(parts.count <= 4, "\(name) has \(parts.count) parts")
            for (index, part) in parts.enumerated() {
                try check(part.inFeatures == first.inFeatures && part.experts == nil,
                    "\(name)'s parts differ in input or expert stack")
                try check(index == parts.count - 1 || part.outFeatures % 4 == 0,
                    "\(name)'s part \(index) has \(part.outFeatures) rows, not a multiple of four")
            }
            return try upload(parts, name: name)
        }
        func stack(_ weights: AffineWeights, _ name: String) throws -> Matrix {
            try upload([weights], name: name)
        }
        func upload(_ parts: [AffineWeights], name: String) throws -> Matrix {
            let first = parts[0]
            var bound = [Matrix.Part]()
            var bytes = 0
            for (index, part) in parts.enumerated() {
                try check([3, 4, 5, 6, 8].contains(part.bits) && [32, 64, 128].contains(part.groupSize),
                    "\(name)[\(index)] is \(part.bits)-bit, group \(part.groupSize)")
                try check(part.inFeatures % part.groupSize == 0 && (part.inFeatures * part.bits) % 32 == 0,
                    "\(name)[\(index)]'s input \(part.inFeatures) is not aligned for \(part.bits)-bit g\(part.groupSize)")
                try check(part.inFeatures % block(part.bits) == 0,
                    "\(name)[\(index)]'s input \(part.inFeatures) is not whole blocks of \(block(part.bits))")
                weightBytes += part.packed.nbytes
                bound.append(
                    Matrix.Part(
                        packed: try binder.bind(part.packed, "\(name) weights"),
                        scales: try plain(part.scales, "\(name) scales"),
                        biases: try plain(part.biases, "\(name) biases"),
                        rows: part.outFeatures, bits: part.bits, groupSize: part.groupSize))
                bytes += part.packed.nbytes + part.scales.nbytes + part.biases.nbytes
            }
            return Matrix(
                parts: bound, rows: parts.reduce(0) { $0 + $1.outFeatures }, inFeatures: first.inFeatures,
                bits: first.bits, groupSize: first.groupSize, bytes: bytes, experts: first.experts ?? 1)
        }
        func mixerDown(_ mixer: Qwen4GatedResidual.Weights, _ name: String) throws -> Matrix {
            switch mixer.inject {
            case .mergedIntoDown: return try matrix([mixer.down], name)
            case .separate(let inject): return try matrix([mixer.down, inject], name)
            case .none: throw Qwen4Error.unsupportedArchitecture("native layer: \(name) has no inject")
            }
        }
        var ownMade = 0
        let sharedOptions = kernels.sharedBufferOptions
        func buffer(_ bytes: Int) throws -> MTLBuffer {
            guard let b = device.makeBuffer(length: Swift.max(16, bytes), options: sharedOptions) else {
                throw Qwen4Error.unsupportedArchitecture("native layer: no buffer of \(bytes) B")
            }
            ownMade += b.length
            return b
        }
        let workspace: Workspace
        if let provided = sharedWorkspace {
            try check(provided.fits(shape, attention: shape.sparseAttention, activationBytes: e)
                && provided.hidden[0].device === device,
                "the workspace was made for another shape or device")
            workspace = provided
        } else {
            workspace = try Workspace(
                device: device, shape: shape, attention: shape.sparseAttention, activationBytes: e,
                bufferOptions: sharedOptions, scratchOptions: kernels.privateBufferOptions)
        }
        let layout = OwnLayout(shape: shape, activationBytes: e)
        let own = try buffer(layout.length)

        self.kind = kind
        self.shape = shape
        self.kernels = kernels
        self.binder = binder
        self.workspace = workspace
        ownsWorkspace = sharedWorkspace == nil
        self.own = own
        attentionNorm = try plain(a.normWeight, "attention hc_norm")
        feedForwardNorm = try plain(f.normWeight, "MLP hc_norm")
        attentionDown = try mixerDown(a, "attention mixer down")
        attentionUp = try matrix([a.up], "attention mixer up")
        feedForwardDown = try mixerDown(f, "MLP mixer down")
        feedForwardUp = try matrix([f.up], "MLP mixer up")
        router = try plain(weights.router, "router")
        sharedGate = try matrix([shared.gate], "shared gate")
        sharedUp = try matrix([shared.up], "shared up")
        sharedDown = try matrix([shared.down], "shared down")
        sharedExpertGate = try matrix([shared.expertGate], "shared_expert_gate")
        expertGate = try stack(experts.gate, "routed gate")
        expertUp = try stack(experts.up, "routed up")
        expertDown = try stack(experts.down, "routed down")
        ownExperts = (expertGate, expertUp, expertDown)
        ownExpertsKey = ObjectIdentifier(experts.gate.packed)
        try check(attentionDown.rows == lowRank + streams && feedForwardDown.rows == lowRank + streams,
            "a mixer's down and inject have \(attentionDown.rows) rows")
        try check(lowRank % block(attentionUp.bits) == 0 && lowRank % block(feedForwardUp.bits) == 0,
            "rank \(lowRank) is not whole blocks of the up projections")
        try check(
            attentionDown.parts.allSatisfy { (streams * hidden / 8) % block($0.bits) == 0 }
                && feedForwardDown.parts.allSatisfy { (streams * hidden / 8) % block($0.bits) == 0 },
            "the mixer down's split of S * D over eight simdgroups")
        try check(hidden % expertBlock(expertGate.bits) == 0
            && hidden % expertBlock(expertUp.bits) == 0
            && experts.intermediate % expertBlock(expertDown.bits) == 0
            && sharedIntermediate % block(sharedDown.bits) == 0,
            "the experts' inputs are not whole blocks")

        func bg(_ m: Matrix) -> (Int, Int) { (m.bits, m.groupSize) }
        var pipelines = [String: MTLComputePipelineState]()
        for name in Qwen4NativeLayerKernels.names { pipelines[name] = try kernels.specialized(name, (8, 64)) }
        pipelines["q4n_mixer_down/attention"] = try kernels.specialized(
            "q4n_mixer_down", attentionDown.partQuant(0), attentionDown.partQuant(1),
            aligned: attentionDown.isPacked2ByteAligned)
        pipelines["q4n_mixer_up/attention"] = try kernels.specialized(
            "q4n_mixer_up", bg(attentionUp), aligned: attentionUp.isPacked2ByteAligned)
        pipelines["q4n_mixer_down/feedForward"] = try kernels.specialized(
            "q4n_mixer_down", feedForwardDown.partQuant(0), feedForwardDown.partQuant(1),
            aligned: feedForwardDown.isPacked2ByteAligned)
        pipelines["q4n_mixer_up/feedForward"] = try kernels.specialized(
            "q4n_mixer_up", bg(feedForwardUp), aligned: feedForwardUp.isPacked2ByteAligned)
        pipelines["q4n_router_shared"] = try kernels.specialized(
            "q4n_router_shared", bg(sharedGate), bg(sharedExpertGate), bg(sharedUp),
            aligned: sharedGate.isPacked2ByteAligned && sharedExpertGate.isPacked2ByteAligned && sharedUp.isPacked2ByteAligned)
        let guAligned = expertGate.isPacked2ByteAligned && expertUp.isPacked2ByteAligned
        let dnAligned = expertDown.isPacked2ByteAligned && sharedDown.isPacked2ByteAligned
        self.expertGateUpAligned = guAligned
        self.expertDownAligned = dnAligned
        pipelines["q4n_experts_gate_up"] = try kernels.specialized(
            "q4n_experts_gate_up", bg(expertGate), bg(expertUp), aligned: guAligned)
        let useDown512 = [3, 4].contains(expertDown.bits) && shape.expertIntermediate == 512
            && shape.sharedIntermediate == 512 && [3, 4, 5, 6, 8].contains(sharedDown.bits)
        self.useDown512 = useDown512
        pipelines["q4n_experts_down_update"] = try kernels.specialized(
            useDown512 ? "q4n_experts_down_update_512" : "q4n_experts_down_update",
            bg(expertDown), bg(sharedDown), aligned: dnAligned)
        // The down in two dispatches, for the native pass's overlap
        // (``encodeHeldHits(_:routed:partials:)``).
        for name in ["q4n_experts_down_part", "q4n_experts_down_finish"] {
            pipelines[name] = try kernels.specialized(
                useDown512 ? "\(name)_512" : name, bg(expertDown), bg(sharedDown), aligned: dnAligned)
        }
        for name in ["q4n_experts_down_update", "q4n_experts_down_part", "q4n_experts_down_finish"] {
            try check(pipelines[name]!.maxTotalThreadsPerThreadgroup >= (topK + 1) * 32,
                "the down kernel needs \((topK + 1) * 32) threads a threadgroup")
        }
        try check(
            pipelines["q4n_mixer_down/attention"]!.maxTotalThreadsPerThreadgroup >= 256
                && pipelines["q4n_mixer_down/feedForward"]!.maxTotalThreadsPerThreadgroup >= 256,
            "the mixer down needs 256 threads a threadgroup")
        expertRowGroups = Swift.max(1, Swift.min(4, pipelines["q4n_experts_gate_up"]!.maxTotalThreadsPerThreadgroup / 64))

        var p = Parameters()
        p.D = Int32(hidden)
        p.S = Int32(streams)
        p.L = Int32(lowRank)
        p.mixRows = Int32(lowRank + streams)
        p.normMode = normMode
        p.eps = eps
        p.E = Int32(expertCount)
        p.topK = Int32(topK)
        p.I = Int32(experts.intermediate)
        p.Is = Int32(sharedIntermediate)
        p.gateBits = Int32(expertGate.bits)
        p.gateGS = Int32(expertGate.groupSize)
        p.downBits = Int32(expertDown.bits)
        p.downGS = Int32(expertDown.groupSize)
        p.sharedBits = Int32(sharedGate.bits)
        p.sharedGS = Int32(sharedGate.groupSize)
        p.sharedDownBits = Int32(sharedDown.bits)
        p.sharedDownGS = Int32(sharedDown.groupSize)
        p.segBits = Int32(sharedExpertGate.bits)
        p.segGS = Int32(sharedExpertGate.groupSize)
        p.routerTGs = Int32((expertCount + 7) / 8)
        p.sharedTGs = Int32((sharedIntermediate + 3) / 4)
        p.downQuads = Int32(Self.downQuads)
        func setSplits(_ projection: Matrix) {
            let splits = projection.splits
            p.inSplit1 = splits[0]
            p.inSplit2 = splits[1]
            p.inSplit3 = splits[2]
        }

        switch weights.mixer {
        case .gatedDeltaNet(let gdn):
            try check(g.hidden == hidden && g.keyHeadDim == 128 && g.valueHeadDim % 32 == 0
                && g.valueHeadDim <= 256 && g.valueHeads % g.keyHeads == 0 && g.convKernel >= 2,
                "Gated DeltaNet geometry \(g)")
            let recurrenceThreads = g.valueHeadDim * 4
            try check(pipelines["q4n_gdn_recurrence"]!.maxTotalThreadsPerThreadgroup >= recurrenceThreads,
                "the recurrence needs \(recurrenceThreads) threads a threadgroup")
            let inProjection = try gdn.mergedInputProjection.map { try matrix([$0], "in_proj") }
                ?? matrix([gdn.inProjQKV, gdn.inProjZ, gdn.inProjB, gdn.inProjA], "in_proj")
            let outProjection = try matrix([gdn.outProj], "out_proj")
            pipelines["q4n_gdn_in"] = try kernels.specialized(
                "q4n_gdn_in", inProjection.partQuant(0), inProjection.partQuant(1),
                inProjection.partQuant(2), inProjection.partQuant(3),
                aligned: inProjection.isPacked2ByteAligned)
            pipelines["q4n_out_update"] = try kernels.specialized(
                "q4n_out_update", bg(outProjection), aligned: outProjection.isPacked2ByteAligned)
            let inRows = g.convChannels + g.valueDim + 2 * g.valueHeads
            try check(inProjection.rows == inRows, "in_proj has \(inProjection.rows) rows, not \(inRows)")
            try check(g.valueDim % (2 * block(outProjection.bits)) == 0, "out_proj's split over K")
            // A layer made alone steps between state buffers of its own,
            // zero until set; a pass's layer reads and writes the states the
            // pass binds.
            var ownState: (convIn: MTLBuffer, convOut: MTLBuffer, recurrentIn: MTLBuffer, recurrentOut: MTLBuffer)?
            if sharedWorkspace == nil {
                let recurrentBytes = 4 * g.valueHeads * g.keyHeadDim * g.valueHeadDim
                ownState = (
                    try buffer(e * (g.convKernel - 1) * g.convChannels),
                    try buffer(e * (g.convKernel - 1) * g.convChannels), try buffer(recurrentBytes),
                    try buffer(recurrentBytes))
            }
            // Until a pass binds a state, its layer's state is unbound and
            // ``checkReady()`` refuses it; these never get read.
            let unbound = Ref(workspace.convOut)
            gatedDeltaNetPart = GatedDeltaNetPart(
                inProjection: inProjection, outProjection: outProjection,
                convWeight: try plain(gdn.conv, "conv1d"), aLog: try plain(gdn.aLog, "A_log"),
                dtBias: try plain(gdn.dtBias, "dt_bias"),
                gatedNormWeight: try plain(gdn.normWeight, "linear_attn.norm"),
                convStateIn: ownState.map { Ref($0.convIn) } ?? unbound,
                convStateOut: ownState.map { Ref($0.convOut) } ?? unbound,
                recurrentIn: ownState.map { Ref($0.recurrentIn) } ?? unbound,
                recurrentOut: ownState.map { Ref($0.recurrentOut) } ?? unbound, own: ownState)
            stateIsSet = ownState != nil
            sparseAttentionPart = nil
            p.convC = Int32(g.convChannels)
            p.vDim = Int32(g.valueDim)
            p.Hk = Int32(g.keyHeads)
            p.Hv = Int32(g.valueHeads)
            p.Dk = Int32(g.keyHeadDim)
            p.Dv = Int32(g.valueHeadDim)
            p.ck = Int32(g.convKernel)
            p.inRows = Int32(inRows)
            p.inBits = Int32(inProjection.bits)
            p.inGS = Int32(inProjection.groupSize)
            p.outBits = Int32(outProjection.bits)
            p.outGS = Int32(outProjection.groupSize)
            p.l2eps = Qwen4GatedDeltaNet.l2Epsilon
            p.sqrtDk = Float(g.keyHeadDim).squareRoot()
            p.gdnEps = g.eps
            setSplits(inProjection)
        case .sparseAttention(let w):
            let ag = ag!
            try w.validate(for: ag)
            let perKV = ag.heads / ag.keyValueHeads
            try check(ag.hiddenSize == hidden && ag.rotaryDimension == 64
                && [64, 96, 128, 160, 192, 224, 256].contains(ag.headDimension)
                && [64, 96, 128, 160, 192, 224, 256].contains(ag.indexerHeadDimension)
                && perKV <= 32,
                "sparse-attention geometry \(ag): heads of 64 to 256 in steps of 32, a rotary "
                    + "dimension of 64, at most 32 query heads a key-value head")
            try check(pipelines["q4n_qsa_attend"]!.maxTotalThreadsPerThreadgroup >= 32 * perKV,
                "the attention needs \(32 * perKV) threads a threadgroup")
            try check(pipelines["q4n_qsa_attend_sparse"]!.maxTotalThreadsPerThreadgroup >= 32 * perKV,
                "the sparse attention needs \(32 * perKV) threads a threadgroup")
            try check(pipelines["q4n_qsa_idx_select"]!.maxTotalThreadsPerThreadgroup >= 256,
                "the indexer selection needs 256 threads a threadgroup")
            let inProjection = try w.mergedInputProjection.map { try matrix([$0], "QSA in") }
                ?? matrix([w.queryAndGate, w.key, w.value, w.indexerProjection], "QSA in")
            let outProjection = try matrix([w.output], "o_proj")
            pipelines["q4n_qsa_in"] = try kernels.specialized(
                "q4n_qsa_in", inProjection.partQuant(0), inProjection.partQuant(1),
                inProjection.partQuant(2), inProjection.partQuant(3),
                aligned: inProjection.isPacked2ByteAligned)
            pipelines["q4n_out_update"] = try kernels.specialized(
                "q4n_out_update", bg(outProjection), aligned: outProjection.isPacked2ByteAligned)
            let width = ag.heads * ag.headDimension
            try check(inProjection.rows == Workspace.inRows(ag),
                "QSA in has \(inProjection.rows) rows, not \(Workspace.inRows(ag))")
            try check(width % (2 * block(outProjection.bits)) == 0, "o_proj's split over K")
            sparseAttentionPart = SparseAttentionPart(
                geometry: ag, rotary: Qwen4SparseAttentionRotary(geometry: ag), inProjection: inProjection,
                outProjection: outProjection, queryNorm: try plain(w.queryNorm, "q_norm"),
                keyNorm: try plain(w.keyNorm, "k_norm"),
                indexQueryNorm: try plain(w.indexerQueryNorm, "indexer q_layernorm"),
                indexKeyNorm: try plain(w.indexerKeyNorm, "indexer k_layernorm"),
                rope: Ref(own, offset: layout.rope), newKey: Ref(own, offset: layout.newKey),
                newValue: Ref(own, offset: layout.newValue), rawKeys: Ref(own, offset: layout.rawKeys),
                groupKey: Ref(own, offset: layout.groupKey),
                selectedGroups: Ref(own, offset: layout.selectedGroups),
                blockAddrs: Ref(own, offset: layout.blockAddrs),
                smallKeys: Ref(own, offset: layout.smallKeys),
                smallValues: Ref(own, offset: layout.smallValues),
                smallGroupKeys: Ref(own, offset: layout.smallGroupKeys))
            gatedDeltaNetPart = nil
            p.vDim = Int32(width)
            p.inRows = Int32(inProjection.rows)
            p.inBits = Int32(inProjection.bits)
            p.inGS = Int32(inProjection.groupSize)
            p.outBits = Int32(outProjection.bits)
            p.outGS = Int32(outProjection.groupSize)
            p.qHeads = Int32(ag.heads)
            p.kvHeads = Int32(ag.keyValueHeads)
            p.headDim = Int32(ag.headDimension)
            p.idxHeads = Int32(ag.indexerHeads)
            p.idxDim = Int32(ag.indexerHeadDimension)
            p.ratio = Int32(ag.compressRatio)
            p.qsaNormMode = ag.normConvention == .offsetOne ? 0 : 1
            p.ropeHalf = Int32(ag.rotaryDimension / 2)
            p.qsaEps = ag.normEpsilon
            p.scale = ag.softmaxScale
            p.groupBudget = Int32(ag.groupBudget)
            p.tieRule = ag.tieRule == .lowerGroupIndex ? 0 : 1
            p.scoreStride = Int32(ag.heads * Self.attentionChunks * ag.headDimension)
            p.sqrtIdxDim = Float(Double(ag.indexerHeadDimension).squareRoot())
            setSplits(inProjection)
        }

        hiddenIn = Ref(workspace.hidden[0])
        hiddenOut = workspace.hidden[1]
        logits = Ref(own, offset: layout.logits)
        ids = Ref(own, offset: layout.ids)
        routeWeights = Ref(own, offset: layout.routeWeights)
        slots = Ref(own, offset: layout.slots)
        expertRows = ids

        self.pipelines = pipelines
        func mixSplit(_ down: Matrix) -> Int32 { Int32(down.parts.count > 1 ? down.parts[0].rows : down.rows) }
        attention = p
        attention.mixBits = Int32(attentionDown.bits)
        attention.mixGS = Int32(attentionDown.groupSize)
        attention.upBits = Int32(attentionUp.bits)
        attention.upGS = Int32(attentionUp.groupSize)
        attention.mixSplit = mixSplit(attentionDown)
        feedForward = p
        feedForward.mixBits = Int32(feedForwardDown.bits)
        feedForward.mixGS = Int32(feedForwardDown.groupSize)
        feedForward.upBits = Int32(feedForwardUp.bits)
        feedForward.upGS = Int32(feedForwardUp.groupSize)
        feedForward.mixSplit = mixSplit(feedForwardDown)
        let priced = Self.ownBytes(shape: shape, activationBytes: e, ownsState: sharedWorkspace == nil)
        try check(ownMade == priced,
            "the layer made \(ownMade) B of its own buffers; ownBytes(shape:) prices \(priced)")
        self.weightBytes = weightBytes
        activationBytes = ownMade + (sharedWorkspace == nil ? workspace.bytes : 0) + binder.copiedBytes
        if registerInResidency, let residency = kernels.residency {
            let buffers = permanentBuffers
            registeredPermanentBuffers = buffers
            residency.add(buffers, commit: true)
        }
    }

    deinit {
        if let residency = kernels.residency {
            let toRemove = registeredPermanentBuffers + boundExpertBuffers
            if !toRemove.isEmpty {
                residency.remove(toRemove, commit: true)
            }
        }
    }

    /// Permanent Metal buffers owned by this layer (for static residency
    /// registration).
    var permanentBuffers: [MTLBuffer] {
        var list = binder.buffers
        list.append(own)
        if ownsWorkspace { list += workspace.allBuffers }
        if let ownState = gatedDeltaNetPart?.own {
            list += [ownState.convIn, ownState.convOut, ownState.recurrentIn, ownState.recurrentOut]
        }
        return list
    }

    /// Strong references to the currently bound routed-expert Metal buffers
    /// and backing MLXArrays, so callers with an in-flight unretained command
    /// buffer can retain them across a subsequent ``bindExperts(_:)`` call.
    func retainBoundExperts() -> (buffers: [MTLBuffer], arrays: [MLXArray]) {
        var buffers = [MTLBuffer]()
        buffers.reserveCapacity(9)
        for matrix in [expertGate, expertUp, expertDown] {
            for part in matrix.parts {
                buffers.append(part.packed.buffer)
                buffers.append(part.scales.buffer)
                buffers.append(part.biases.buffer)
            }
        }
        return (buffers, boundExperts)
    }


    // MARK: - Input and output

    /// Sets the layer's input streams `[1, S*D]` (or `[S*D]`) and the state
    /// the step starts from.
    public func setInput(hidden: MLXArray, state: Qwen4GatedDeltaNet.State) throws {
        try setHidden(hidden)
        try setState(state)
    }

    /// Sets the layer's input streams and the cache the position is
    /// appended to.
    public func setInput(hidden: MLXArray, cache: Qwen4SparseAttentionCache) throws {
        try setHidden(hidden)
        try setCache(cache)
    }

    /// An input in the kernels' activation dtype; BF16 passes unchanged.
    func activation(_ array: MLXArray) -> MLXArray {
        array.dtype == kernels.activationDType ? array : array.asType(kernels.activationDType)
    }

    func setHidden(_ hidden: MLXArray) throws {
        let width = shape.streams * shape.hidden
        guard hidden.size == width, hidden.dtype == .bfloat16 else {
            throw Qwen4Error.operatorInput("native layer: input \(hidden.dtype) \(hidden.shape), not BF16 [\(width)]")
        }
        Self.copy(activation(hidden), into: hiddenIn)
    }

    /// A layer made alone: copies `state` into its own buffers, which the
    /// step reads, and writes the next state into its others.
    func setState(_ state: Qwen4GatedDeltaNet.State) throws {
        guard var part = gatedDeltaNetPart else {
            throw Qwen4Error.operatorInput("native layer: a Gated DeltaNet state for a \(kind) layer")
        }
        guard let own = part.own else {
            throw Qwen4Error.operatorInput(
                "native layer: a decode pass's layer holds no state of its own; the pass binds it")
        }
        try state.validate(geometry: shape.gatedDeltaNet, dtype: .bfloat16)
        Self.copy(activation(state.convInputs), into: Ref(own.convIn))
        Self.copy(state.recurrent, into: Ref(own.recurrentIn))
        part.convStateIn = Ref(own.convIn)
        part.recurrentIn = Ref(own.recurrentIn)
        part.convStateOut = Ref(own.convOut)
        part.recurrentOut = Ref(own.recurrentOut)
        gatedDeltaNetPart = part
        stateIsSet = true
        position = state.positions
    }

    /// A decode pass's state: the step reads `convInputs` and `recurrent`
    /// where they are (the previous step's output, or an MLX array bound
    /// without a copy) and writes the next state into `convOut` and
    /// `recurrentOut`, which the pass hands on as the state's arrays. Each
    /// output may be its input: the step reads every element of the state
    /// before it writes it.
    func bindState(convInputs: Ref, recurrent: Ref, convOut: Ref, recurrentOut: Ref, positions: Int) throws {
        guard var part = gatedDeltaNetPart else {
            throw Qwen4Error.operatorInput("native layer: a Gated DeltaNet state for a \(kind) layer")
        }
        let bytes = stateBytes!
        guard convInputs.offset + bytes.conv <= convInputs.buffer.length,
            recurrent.offset + bytes.recurrent <= recurrent.buffer.length,
            convOut.offset + bytes.conv <= convOut.buffer.length,
            recurrentOut.offset + bytes.recurrent <= recurrentOut.buffer.length
        else {
            throw Qwen4Error.operatorInput("native layer: a state buffer is shorter than the state")
        }
        part.convStateIn = convInputs
        part.recurrentIn = recurrent
        part.convStateOut = convOut
        part.recurrentOut = recurrentOut
        gatedDeltaNetPart = part
        stateIsSet = true
        position = positions
    }

    /// Releases the QSA cache binding (`cacheBinding`, including its retained
    /// `MLXArray`s and `bytesNoCopy` `MTLBuffer` wrappers) after GPU execution
    /// completes so replaced KV tails are not retained until the next pass.
    func clearBoundCache() {
        cacheBinding = nil
    }

    /// Releases transient `StatePool` buffers bound by `bindState(...)` on a
    /// pass's Gated DeltaNet layer and transient QSA `cacheBinding` arrays on
    /// sparse-attention layers so finished passes and turns do not retain
    /// dropped buffers or superseded KV cache tails.
    func clearBoundState() {
        cacheBinding = nil
        guard var part = gatedDeltaNetPart, part.own == nil else { return }
        let unbound = Ref(workspace.convOut)
        part.convStateIn = unbound
        part.convStateOut = unbound
        part.recurrentIn = unbound
        part.recurrentOut = unbound
        gatedDeltaNetPart = part
        stateIsSet = false
    }

    /// Whether transient Gated DeltaNet state buffers are currently bound.
    var hasBoundStateForTesting: Bool { stateIsSet }

    /// Bytes of the Gated DeltaNet state's convolution inputs and recurrent
    /// state, for a pass that allocates them.
    var stateBytes: (conv: Int, recurrent: Int)? {
        guard gatedDeltaNetPart != nil else { return nil }
        let g = shape.gatedDeltaNet
        return (
            kernels.activationBytes * (g.convKernel - 1) * g.convChannels,
            4 * g.valueHeads * g.keyHeadDim * g.valueHeadDim)
    }

    /// Returns the Mach VM object ID covering `[base, base + minLength)`, or 0
    /// if the query fails or does not span the requested range.
    fileprivate static func vmObjectID(at base: Int, minLength: Int) -> UInt32 {
        var address = vm_address_t(UInt(bitPattern: base))
        var size: vm_size_t = 0
        var info = vm_region_top_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<vm_region_top_info_data_t>.stride / MemoryLayout<natural_t>.stride)
        var objectName: mach_port_t = 0
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: Int32.self, capacity: Int(count)) { intPtr in
                vm_region_64(
                    mach_task_self_, &address, &size, VM_REGION_TOP_INFO, intPtr, &count, &objectName)
            }
        }
        if objectName != 0 {
            mach_port_deallocate(mach_task_self_, objectName)
        }
        guard kr == KERN_SUCCESS, info.obj_id != 0 else { return 0 }
        let baseU = UInt(bitPattern: base)
        let regionEnd = UInt(address).addingReportingOverflow(UInt(size))
        let requiredEnd = baseU.addingReportingOverflow(UInt(minLength))
        guard UInt(address) <= baseU, !regionEnd.overflow, !requiredEnd.overflow,
            regionEnd.partialValue >= requiredEnd.partialValue
        else { return 0 }
        return info.obj_id
    }

    /// The cache the next step appends to, read where it is: the step
    /// attends over the cache's own key and value arrays, bound without a
    /// copy (an array under a page is copied into the layer's own buffer),
    /// and the open group's raw indexer keys, at most `c - 1` rows, are
    /// copied in. The step writes the position's key, value and raw key, and
    /// the group key it completes, into the layer's own buffer; the pass
    /// commits them to the cache.
    func setCache(_ cache: Qwen4SparseAttentionCache) throws {
        try setCache(cache, requireGroupKeys: false)
    }

    func setCache(_ cache: Qwen4SparseAttentionCache, requireGroupKeys: Bool) throws {
        guard let part = sparseAttentionPart else {
            throw Qwen4Error.operatorInput("native layer: a sparse-attention cache for a \(kind) layer")
        }
        let g = part.geometry
        guard cache.geometry == g else {
            throw Qwen4Error.operatorInput("native layer: the cache was made for a different geometry")
        }
        let length = cache.length
        if length == 0 || length < lastCachedKVLength {
            kernels.pruneDeadKVWrappers()
        }
        lastCachedKVLength = length
        let c = g.compressRatio
        let first = length / c * c
        guard length == 0 || cache.rawIndexKeyStart <= first else {
            throw Qwen4Error.operatorInput("native layer: the cache holds raw keys only from \(cache.rawIndexKeyStart)")
        }
        let keyPieces = cache.heldKeys
        let valuePieces = cache.heldValues
        guard valuePieces.count == keyPieces.count else {
            throw Qwen4Error.operatorInput("native layer: the cache's keys and values lie in different blocks")
        }
        let selecting = g.selects(at: length)
        let totalGroups = g.completeGroups(through: length)
        if selecting {
            guard totalGroups <= Int(attention.scoreStride) else {
                throw Qwen4Error.unsupportedArchitecture(
                    "native layer: \(totalGroups) complete groups exceed indexer score scratch capacity "
                        + "\(attention.scoreStride)")
            }
        }
        let needsGroupKeys = requireGroupKeys || selecting
        let useBlockTable = needsGroupKeys || keyPieces.count > 2
        let quantMode = cache.quantMode
        if quantMode != .bf16 {
            try ensureQuantPipelines(for: quantMode, geometry: g)
        }
        let convertKV = quantMode == .bf16
        var retained = [MLXArray]()
        let page = Int(getpagesize())

        if !useBlockTable {
            /// `pieces` as one or two regions the kernel reads, and the
            /// positions in the first.
            func regions(_ pieces: [MLXArray], small: Ref, convert: Bool) throws -> (Ref, Ref, Int) {
                var arrays = convert ? pieces.map { activation($0) } : pieces
                var bound = arrays.map { kernels.bindCachedKV($0) }
                if arrays.count == 2 && bound[0] == nil && bound[1] == nil {
                    // Both under a page: one array of them.
                    let joined = concatenated(arrays, axis: 0)
                    arrays = [joined]
                    bound = [kernels.bindCachedKV(joined)]
                }
                var refs = [Ref]()
                for (array, ref) in zip(arrays, bound) {
                    if let ref {
                        retained.append(array)
                        refs.append(ref)
                    } else {
                        let bytes = array.nbytes
                        guard bytes <= page else {
                            throw Qwen4Error.unsupportedArchitecture(
                                "native layer: a cache array of \(bytes) B cannot be bound without a copy")
                        }
                        Self.copy(array, into: small)
                        refs.append(small)
                    }
                }
                switch refs.count {
                case 0: return (part.newKey, part.newKey, 0)
                case 1: return (refs[0], refs[0], arrays[0].dim(0))
                default: return (refs[0], refs[1], arrays[0].dim(0))
                }
            }
            let keys = try regions(keyPieces, small: part.smallKeys, convert: convertKV)
            let values = try regions(valuePieces, small: part.smallValues, convert: convertKV)
            guard keys.2 == values.2 else {
                throw Qwen4Error.operatorInput("native layer: the cache's keys and values lie in different blocks")
            }
            cacheBinding = CacheBinding(
                quantMode: quantMode,
                keysA: keys.0, valuesA: values.0, keysB: keys.1, valuesB: values.1, segA: keys.2,
                useBlockTable: false,
                keyBlockAddrs: part.blockAddrs, valueBlockAddrs: part.blockAddrs,
                groupKeyBlockAddrs: part.blockAddrs,
                indirectResources: [], overflowBlockAddrs: nil, arrays: retained)
            attention.segA = Int32(keys.2)
            attention.kvBlockRows = Int32(Swift.max(1, cache.blockPositions))
            attention.groupBlockRows = Int32(Swift.max(1, cache.groupBlockRows))
        } else {
            var indirectByID = [ObjectIdentifier: MTLResource]()
            func track(_ buffer: MTLBuffer) {
                indirectByID[ObjectIdentifier(buffer)] = buffer
            }
            func bindBlocks(
                _ pieces: [MLXArray], blockRows: Int, small: Ref, convert: Bool
            ) throws -> (
                addrs: [UInt64], effectiveBlockRows: Int
            ) {
                if pieces.isEmpty {
                    return ([], Swift.max(1, blockRows))
                }
                var arrays = convert ? pieces.map { activation($0) } : pieces
                var bound = [Ref?]()
                bound.reserveCapacity(arrays.count)
                var smallTotal = 0
                for i in arrays.indices {
                    var ref = kernels.bindCachedKV(arrays[i])
                    if ref == nil && arrays[i].nbytes >= page {
                        let c = contiguous(arrays[i])
                        arrays[i] = c
                        ref = kernels.bindCachedKV(c)
                    }
                    if ref == nil {
                        smallTotal += arrays[i].nbytes
                    }
                    bound.append(ref)
                }
                if smallTotal <= page {
                    var addrs = [UInt64]()
                    addrs.reserveCapacity(arrays.count)
                    var cursor = 0
                    for (array, ref) in zip(arrays, bound) {
                        if let ref {
                            retained.append(array)
                            track(ref.buffer)
                            addrs.append(ref.buffer.gpuAddress + UInt64(ref.offset))
                        } else {
                            let target = Ref(small.buffer, offset: small.offset + cursor)
                            Self.copy(array, into: target)
                            track(small.buffer)
                            addrs.append(small.buffer.gpuAddress + UInt64(target.offset))
                            cursor += array.nbytes
                        }
                    }
                    return (addrs, Swift.max(1, blockRows))
                } else {
                    let joined = contiguous(arrays.count == 1 ? arrays[0] : concatenated(arrays, axis: 0))
                    guard let ref = kernels.bindCachedKV(joined) else {
                        throw Qwen4Error.unsupportedArchitecture(
                            "native layer: a joined cache array of \(joined.nbytes) B cannot be bound without a copy")
                    }
                    retained.append(joined)
                    track(ref.buffer)
                    return ([ref.buffer.gpuAddress + UInt64(ref.offset)], Swift.max(1, joined.dim(0)))
                }
            }
            let keysRes = try bindBlocks(
                keyPieces, blockRows: cache.blockPositions, small: part.smallKeys, convert: convertKV)
            let valuesRes = try bindBlocks(
                valuePieces, blockRows: cache.blockPositions, small: part.smallValues, convert: convertKV)
            guard keysRes.effectiveBlockRows == valuesRes.effectiveBlockRows,
                keysRes.addrs.count == valuesRes.addrs.count
            else {
                throw Qwen4Error.operatorInput("native layer: the cache's keys and values lie in different blocks")
            }
            let groupRes: (addrs: [UInt64], effectiveBlockRows: Int)
            if needsGroupKeys {
                groupRes = try bindBlocks(
                    cache.heldGroupKeys, blockRows: cache.groupBlockRows, small: part.smallGroupKeys,
                    convert: true)
            } else {
                groupRes = ([], Swift.max(1, cache.groupBlockRows))
            }
            let inlineCap = OwnLayout.inlineBlockAddressCapacity
            let keyAddrsRef: Ref
            let valueAddrsRef: Ref
            let groupAddrsRef: Ref
            let overflowBuf: MTLBuffer?
            if keysRes.addrs.count <= inlineCap && valuesRes.addrs.count <= inlineCap
                && groupRes.addrs.count <= inlineCap
            {
                let tableStride = inlineCap * 8
                keyAddrsRef = Ref(part.blockAddrs.buffer, offset: part.blockAddrs.offset)
                valueAddrsRef = Ref(part.blockAddrs.buffer, offset: part.blockAddrs.offset + tableStride)
                groupAddrsRef = Ref(part.blockAddrs.buffer, offset: part.blockAddrs.offset + 2 * tableStride)
                overflowBuf = nil
            } else {
                let kBytes = Swift.max(16, keysRes.addrs.count * 8)
                let vBytes = Swift.max(16, valuesRes.addrs.count * 8)
                let gBytes = Swift.max(16, groupRes.addrs.count * 8)
                let kOff = 0
                let vOff = (kBytes + 15) / 16 * 16
                let gOff = (vOff + vBytes + 15) / 16 * 16
                let totalBytes = gOff + gBytes
                guard let buf = device.makeBuffer(length: totalBytes, options: kernels.sharedBufferOptions) else {
                    throw Qwen4Error.unsupportedArchitecture(
                        "native layer: no overflow block address buffer of \(totalBytes) B")
                }
                keyAddrsRef = Ref(buf, offset: kOff)
                valueAddrsRef = Ref(buf, offset: vOff)
                groupAddrsRef = Ref(buf, offset: gOff)
                overflowBuf = buf
            }
            func writeAddrs(_ addrs: [UInt64], into ref: Ref) {
                guard !addrs.isEmpty else { return }
                addrs.withUnsafeBytes { raw in
                    ref.contents.copyMemory(from: raw.baseAddress!, byteCount: raw.count)
                }
            }
            writeAddrs(keysRes.addrs, into: keyAddrsRef)
            writeAddrs(valuesRes.addrs, into: valueAddrsRef)
            writeAddrs(groupRes.addrs, into: groupAddrsRef)
            cacheBinding = CacheBinding(
                quantMode: quantMode,
                keysA: part.newKey, valuesA: part.newValue, keysB: part.newKey, valuesB: part.newValue, segA: 0,
                useBlockTable: true,
                keyBlockAddrs: keyAddrsRef, valueBlockAddrs: valueAddrsRef, groupKeyBlockAddrs: groupAddrsRef,
                indirectResources: Array(indirectByID.values), overflowBlockAddrs: overflowBuf, arrays: retained)
            attention.segA = 0
            attention.kvBlockRows = Int32(keysRes.effectiveBlockRows)
            attention.groupBlockRows = Int32(groupRes.effectiveBlockRows)
        }

        if let raw = cache.rawIndexKeys(from: first) {
            Self.copy(activation(raw), into: part.rawKeys)
        }

        position = length
        let groupStart = ((length + 1) / c - 1) * c
        let half = g.rotaryDimension / 2
        let ropePtr = part.rope.contents.bindMemory(to: Float.self, capacity: 4 * half)
        part.rotary.writePair(position0: length, position1: Swift.max(0, groupStart), into: ropePtr)
        attention.position = Int32(length)
        attention.cachedGroups = Int32(cache.completeGroups)
        attention.totalGroups = Int32(totalGroups)
        let attended = selecting ? (g.groupBudget * c + (length + 1) % c) : (length + 1)
        let chunkLength = Swift.max(
            Self.attentionChunkFloor, (attended + Self.attentionChunks - 1) / Self.attentionChunks)
        attention.chunkLen = Int32(chunkLength)
        attention.chunks = Int32((attended + chunkLength - 1) / chunkLength)
        attention.groupComplete = (length + 1) % c == 0 ? 1 : 0
    }

    /// Refuses a run that would compute from nothing: a sparse-attention
    /// layer whose cache was never set (audit C4), a pass's Gated DeltaNet
    /// layer whose state was never bound.
    func checkReady() throws {
        if kind == .sparseAttention && !cacheIsSet {
            throw Qwen4Error.operatorInput(
                "native layer: a sparse-attention layer runs only after its cache is set (setCache)")
        }
        if kind == .gatedDeltaNet && !stateIsSet {
            throw Qwen4Error.operatorInput(
                "native layer: a Gated DeltaNet layer runs only after its state is bound (bindState)")
        }
    }

    /// The routed experts the expert kernels read from here on: a held
    /// pool's slab, indexed by ``slots`` (``setSlots(_:)``), or, with
    /// `nil`, the layer's own stack of every expert indexed by the routing
    /// kernel's ids. A slab is wrapped once and kept while it is bound.
    private func syncExpertAlignment() throws {
        let newGUAligned = expertGate.isPacked2ByteAligned && expertUp.isPacked2ByteAligned
        let newDNAligned = expertDown.isPacked2ByteAligned && sharedDown.isPacked2ByteAligned
        if newGUAligned != expertGateUpAligned {
            expertGateUpAligned = newGUAligned
            pipelines["q4n_experts_gate_up"] = try kernels.specialized(
                "q4n_experts_gate_up", (expertGate.bits, expertGate.groupSize),
                (expertUp.bits, expertUp.groupSize), aligned: newGUAligned)
            if let rows {
                rows.pipelines["q4n_experts_gate_up_rows"] = try kernels.specializedRows(
                    "q4n_experts_gate_up_rows", (expertGate.bits, expertGate.groupSize),
                    (expertUp.bits, expertUp.groupSize), rows: 1, aligned: newGUAligned)
                rows.pipelines["q4n_experts_gate_up_rows_pair"] = try kernels.specializedRows(
                    "q4n_experts_gate_up_rows_pair", (expertGate.bits, expertGate.groupSize),
                    (expertUp.bits, expertUp.groupSize), rows: 1, aligned: newGUAligned)
                rows.expertRowGroups = Swift.max(
                    1, Swift.min(4, rows.pipelines["q4n_experts_gate_up_rows"]!.maxTotalThreadsPerThreadgroup / 64))
                rows.expertPairRowGroups = Swift.max(
                    1, Swift.min(4, rows.pipelines["q4n_experts_gate_up_rows_pair"]!.maxTotalThreadsPerThreadgroup / 64))
            }
        }
        if newDNAligned != expertDownAligned {
            expertDownAligned = newDNAligned
            pipelines["q4n_experts_down_update"] = try kernels.specialized(
                useDown512 ? "q4n_experts_down_update_512" : "q4n_experts_down_update",
                (expertDown.bits, expertDown.groupSize),
                (sharedDown.bits, sharedDown.groupSize), aligned: newDNAligned)
            for name in ["q4n_experts_down_part", "q4n_experts_down_finish"] {
                pipelines[name] = try kernels.specialized(
                    useDown512 ? "\(name)_512" : name,
                    (expertDown.bits, expertDown.groupSize),
                    (sharedDown.bits, sharedDown.groupSize), aligned: newDNAligned)
            }
            if let rows {
                let downKernel =
                    ([3, 4].contains(expertDown.bits) && shape.expertIntermediate == 512)
                    ? "q4n_experts_down_rows_512" : "q4n_experts_down_rows"
                rows.pipelines["q4n_experts_down_rows"] = try kernels.specializedRows(
                    downKernel, (expertDown.bits, expertDown.groupSize), (8, 64), rows: 1, aligned: newDNAligned)
            }
        }
    }

    func bindExperts(_ stacks: Qwen4MoE.ExpertStacks?) throws {
        guard let stacks else {
            expertGate = ownExperts.gate
            expertUp = ownExperts.up
            expertDown = ownExperts.down
            try syncExpertAlignment()
            boundExperts = []
            if !boundExpertBuffers.isEmpty {
                kernels.residency?.remove(boundExpertBuffers, commit: true)
                boundExpertBuffers = []
            }
            boundExpertsKey = nil
            expertRows = ids
            return
        }
        expertRows = slots
        let key = ObjectIdentifier(stacks.gate.packed)
        if key == boundExpertsKey { return }
        if key == ownExpertsKey {
            // The slab passed to `init` is already bound zero-copy in
            // `ownExperts` and already registered in the static residency set.
            expertGate = ownExperts.gate
            expertUp = ownExperts.up
            expertDown = ownExperts.down
            try syncExpertAlignment()
            boundExperts = []
            if !boundExpertBuffers.isEmpty {
                kernels.residency?.remove(boundExpertBuffers, commit: true)
                boundExpertBuffers = []
            }
            boundExpertsKey = key
            return
        }
        var newRetained = [MLXArray]()
        var newBuffers = [MTLBuffer]()
        func matrix(_ w: AffineWeights, like own: Matrix, _ name: String) throws -> Matrix {
            guard w.bits == own.bits, w.groupSize == own.groupSize, w.inFeatures == own.inFeatures,
                w.outFeatures == own.rows
            else {
                throw Qwen4Error.operatorInput("native layer: the slab's \(name) is not the layer's shape")
            }
            let binder = WeightBinder(device: device, bufferOptions: kernels.sharedBufferOptions)
            let m = Matrix(
                parts: [
                    Matrix.Part(
                        packed: try binder.bind(w.packed, name), scales: try binder.bind(w.scales, name),
                        biases: try binder.bind(w.biases, name), rows: own.rows,
                        bits: own.bits, groupSize: own.groupSize)
                ], rows: own.rows, inFeatures: own.inFeatures, bits: own.bits, groupSize: own.groupSize,
                bytes: w.packed.nbytes + w.scales.nbytes + w.biases.nbytes, experts: w.experts ?? 1)
            guard binder.copiedBytes == 0 else {
                throw Qwen4Error.unsupportedArchitecture("native layer: the slab's \(name) cannot be bound in place")
            }
            newRetained += binder.retained
            newBuffers += binder.buffers
            return m
        }
        let gate = try matrix(stacks.gate, like: ownExperts.gate, "routed gate")
        let up = try matrix(stacks.up, like: ownExperts.up, "routed up")
        let down = try matrix(stacks.down, like: ownExperts.down, "routed down")
        let oldBuffers = boundExpertBuffers
        boundExperts = newRetained
        boundExpertBuffers = newBuffers
        expertGate = gate
        expertUp = up
        expertDown = down
        try syncExpertAlignment()
        boundExpertsKey = key
        kernels.residency?.replace(removing: oldBuffers, adding: newBuffers, commit: true)
    }

    /// Each routed expert's row in the bound slab, in the routing kernel's
    /// order (``routedExperts``).
    func setSlots(_ rows: [Int32]) {
        precondition(rows.count == shape.topK)
        rows.withUnsafeBytes { slots.contents.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
    }

    static func copy(_ array: MLXArray, into ref: Ref) {
        let data = array.asData(access: .copy).data
        precondition(ref.offset + data.count <= ref.buffer.length,
            "\(data.count) B at \(ref.offset) into a buffer of \(ref.buffer.length)")
        data.withUnsafeBytes { ref.contents.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
    }

    static func array(_ ref: Ref, _ shape: [Int], _ dtype: DType) -> MLXArray {
        let count = shape.reduce(1, *) * dtype.size
        return MLXArray(Data(bytes: ref.contents, count: count), shape, dtype: dtype)
    }

    static func array(_ buffer: MTLBuffer, _ shape: [Int], _ dtype: DType) -> MLXArray {
        array(Ref(buffer), shape, dtype)
    }

    /// The layer's output streams, `[1, S*D]` in the activation dtype (BF16; float32 in the float32 build).
    public var outputHidden: MLXArray {
        Self.array(hiddenOut, [1, shape.streams * shape.hidden], kernels.activationDType)
    }

    /// Reads `buffer` into an `MLXArray`, staging through a temporary shared
    /// buffer when `buffer` uses `.storageModePrivate` (trace and test
    /// inspection only; never called on the product decode path).
    func readArray(_ buffer: MTLBuffer, _ shape: [Int], _ dtype: DType) -> MLXArray {
        if buffer.storageMode != .private {
            return Self.array(buffer, shape, dtype)
        }
        return autoreleasepool {
            let count = shape.reduce(1, *) * dtype.size
            if count == 0 {
                return MLXArray(Data(), shape, dtype: dtype)
            }
            guard let staging = device.makeBuffer(length: Swift.max(16, count), options: .storageModeShared),
                let commandBuffer = kernels.queue.makeCommandBuffer(),
                let blit = commandBuffer.makeBlitCommandEncoder()
            else {
                preconditionFailure("native layer: cannot stage private buffer readback (\(count) B)")
            }
            blit.copy(from: buffer, sourceOffset: 0, to: staging, destinationOffset: 0, size: count)
            blit.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            return Self.array(staging, shape, dtype)
        }
    }

    /// The streams after the attention half, `[1, S*D]` in the activation
    /// dtype; a pass's layers share the buffer, so only until the next
    /// layer runs.
    public var attentionHalfHidden: MLXArray {
        readArray(hiddenMid, [1, shape.streams * shape.hidden], kernels.activationDType)
    }

    /// The Gated DeltaNet state after the step.
    public var outputState: Qwen4GatedDeltaNet.State {
        let g = shape.gatedDeltaNet
        let part = gatedDeltaNetPart!
        return Qwen4GatedDeltaNet.State(
            convInputs: Self.array(part.convStateOut, [g.convKernel - 1, g.convChannels], kernels.activationDType),
            recurrent: Self.array(part.recurrentOut, [g.valueHeads, g.keyHeadDim, g.valueHeadDim], .float32),
            positions: position + 1)
    }

    /// The key and value the step appended to the cache, `[kv_heads, head_dim]`.
    public var appendedKey: MLXArray { cacheRow(sparseAttentionPart!.newKey) }
    public var appendedValue: MLXArray { cacheRow(sparseAttentionPart!.newValue) }

    private func cacheRow(_ ref: Ref) -> MLXArray {
        let g = sparseAttentionPart!.geometry
        let mode = cacheBinding?.quantMode ?? .bf16
        if mode == .bf16 {
            return Self.array(ref, [g.keyValueHeads, g.headDimension], kernels.activationDType)
        }
        let packedWidth = mode.packedHeadBytes(headDimension: g.headDimension)
        let packed = Self.array(ref, [1, g.keyValueHeads, packedWidth], .uint8)
        return Qwen4KVQuantization.unpackToFloat32(
            packed, headDimension: g.headDimension, mode: mode
        ).reshaped([g.keyValueHeads, g.headDimension]).asType(kernels.activationDType)
    }

    /// Commits the single decode step's key, value, group key, and raw indexer
    /// key directly into `cache` (passing already-packed `.uint8` bytes when
    /// `cache.quantMode != .bf16`).
    func commitAppended(to cache: inout Qwen4SparseAttentionCache) {
        precondition(
            cache.quantMode == (cacheBinding?.quantMode ?? .bf16),
            "commitAppended cache quantMode \(cache.quantMode) disagrees with bound \(cacheBinding?.quantMode ?? .bf16)")
        let part = sparseAttentionPart!
        let g = part.geometry
        let groupKey = completedGroupKey.map { $0.reshaped([1, g.indexerHeadDimension]) }
        let rawKey = appendedRawKey.reshaped([1, g.indexerHeadDimension])
        if cache.quantMode == .bf16 {
            cache.commit(
                keys: appendedKey.reshaped([1, g.keyValueHeads, g.headDimension]),
                values: appendedValue.reshaped([1, g.keyValueHeads, g.headDimension]),
                groupKeys: groupKey, rawIndexKeys: rawKey)
        } else {
            let packedWidth = cache.quantMode.packedHeadBytes(headDimension: g.headDimension)
            let packedKey = Self.array(part.newKey, [1, g.keyValueHeads, packedWidth], .uint8)
            let packedValue = Self.array(part.newValue, [1, g.keyValueHeads, packedWidth], .uint8)
            cache.commitPacked(
                packedKeys: packedKey, packedValues: packedValue,
                groupKeys: groupKey, rawIndexKeys: rawKey)
        }
    }

    /// The raw indexer key the step wrote, `[indexer_head_dim]`.
    public var appendedRawKey: MLXArray {
        let part = sparseAttentionPart!
        let g = part.geometry
        let row = position - position / g.compressRatio * g.compressRatio
        let rowBytes = kernels.activationBytes * g.indexerHeadDimension
        return Self.array(
            Ref(part.rawKeys.buffer, offset: part.rawKeys.offset + row * rowBytes), [g.indexerHeadDimension],
            kernels.activationDType)
    }

    /// The group key the step completed, `[indexer_head_dim]`, or nil.
    public var completedGroupKey: MLXArray? {
        let part = sparseAttentionPart!
        let g = part.geometry
        guard (position + 1) % g.compressRatio == 0 else { return nil }
        return Self.array(part.groupKey, [g.indexerHeadDimension], kernels.activationDType)
    }

    /// The indexer's selected groups at `position`, ascending; `nil` when the
    /// position attended densely.
    public var selectedGroups: [Int]? {
        guard let part = sparseAttentionPart, part.geometry.selects(at: position) else { return nil }
        let count = part.geometry.groupBudget
        let pointer = part.selectedGroups.contents.bindMemory(to: Int32.self, capacity: count)
        return (0..<count).map { Int(pointer[$0]) }
    }

    /// The routed experts, in descending score, ties to the lower id.
    public var routedExperts: [Int] {
        let pointer = ids.contents.bindMemory(to: Int32.self, capacity: shape.topK)
        return (0..<shape.topK).map { Int(pointer[$0]) }
    }

    /// Their weights, widened from the activation dtype.
    public var routingWeights: [Float] {
        Self.array(routeWeights, [shape.topK], kernels.activationDType).asType(.float32).asArray(Float.self)
    }

    /// The router's probabilities over every expert, a float32 softmax of
    /// the BF16 logits the routing kernel wrote, for a trace of the
    /// selection's margins.
    public var routerProbabilities: [Float] {
        let logits = Self.array(self.logits, [shape.experts], kernels.activationDType).asType(.float32)
            .asArray(Float.self)
        let top = logits.max() ?? 0
        let exps = logits.map { Foundation.exp($0 - top) }
        let sum = exps.reduce(0, +)
        return exps.map { $0 / sum }
    }

    // MARK: - Running

    /// Encodes the layer into `commandBuffer`, in one serial compute
    /// encoder (each dispatch sees the one before it).
    public func encode(into commandBuffer: MTLCommandBuffer) throws {
        try encode(into: commandBuffer, only: nil)
    }

    func encode(into commandBuffer: MTLCommandBuffer, only: Int?) throws {
        try checkReady()
        guard let encoder = kernels.makeComputeEncoder(on: commandBuffer) else {
            throw Qwen4Error.operatorInput("native layer: no compute encoder")
        }
        encode(encoder, only: only)
        encoder.endEncoding()
    }

    /// Which dispatches ``encode(_:only:part:)`` encodes: all of them; the
    /// front, through the routing kernel's top `k`; or the back, the routed
    /// experts and the update, which a held pool's pass encodes once the
    /// host has the experts' slots.
    enum Part {
        case whole
        case front
        case back
    }

    /// Dispatches of the back: routed gate and up, then the down and the
    /// update.
    static let backDispatches = 2

    /// Encodes the layer's dispatches into a serial `encoder`; `only`: that
    /// dispatch alone (its buffers bound as in the layer), for a profile.
    /// When `gate` is non-nil, every dispatch is emitted indirectly through
    /// `gate` so skipped hit-chain layers execute `{0, 0, 0}` threadgroups.
    func encode(
        _ encoder: MTLComputeCommandEncoder, only: Int?, part: Part = .whole,
        gate: UnsafeMutablePointer<Qwen4IndirectDispatchGate>? = nil
    ) {
        var index = 0
        var emitted = false
        let front = dispatchCount - Self.backDispatches
        func included(_ index: Int) -> Bool {
            switch part {
            case .whole: return true
            case .front: return index < front
            case .back: return index >= front
            }
        }
        @inline(__always)
        func emit(_ groups: MTLSize, _ threads: MTLSize) {
            if let gate {
                gate.pointee.dispatch(encoder, groups: groups, threads: threads)
            } else {
                encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threads)
            }
        }
        func dispatch(_ groups: MTLSize, _ threads: MTLSize) {
            if (only == nil || only == index) && included(index) {
                if emitted { kernels.barrier(encoder) }
                emit(groups, threads)
                emitted = true
            }
            index += 1
        }
        let s = shape
        func pipeline(_ name: String) { encoder.setComputePipelineState(pipelines[name]!) }
        func buffers(_ list: [Ref]) {
            for (index, ref) in list.enumerated() { encoder.setBuffer(ref.buffer, offset: ref.offset, index: index) }
        }
        func params(_ p: Parameters, at index: Int) {
            var copy = p
            encoder.setBytes(&copy, length: MemoryLayout<Parameters>.stride, index: index)
        }
        func groups(_ width: Int, _ height: Int = 1) -> MTLSize { MTLSize(width: width, height: height, depth: 1) }
        func threads(_ width: Int, _ height: Int = 1) -> MTLSize { MTLSize(width: width, height: height, depth: 1) }
        func r(_ buffer: MTLBuffer) -> Ref { Ref(buffer) }
        let mixRows = s.lowRank + s.streams

        /// Binds `list` from buffer index `start` on.
        func buffers(_ list: [Ref], from start: Int) {
            for (index, ref) in list.enumerated() {
                encoder.setBuffer(ref.buffer, offset: ref.offset, index: start + index)
            }
        }
        /// A projection's second, third and fourth part, from buffer index
        /// `start` on.
        func otherParts(_ m: Matrix, from start: Int) {
            buffers(m.arrays(ofPart: 1) + m.arrays(ofPart: 2) + m.arrays(ofPart: 3), from: start)
        }
        let w = workspace

        func mixer(
            _ role: String, _ p: Parameters, input: Ref, norm: Ref, down: Matrix, up: Matrix,
            low: MTLBuffer, normed: MTLBuffer, mixed: MTLBuffer
        ) {
            pipeline("q4n_stream_norms")
            buffers([input, norm, r(normed)])
            params(p, at: 3)
            dispatch(
                groups(s.streams),
                threads(Swift.min(1024, pipelines["q4n_stream_norms"]!.maxTotalThreadsPerThreadgroup)))
            pipeline("q4n_mixer_down/" + role)
            buffers([r(normed), down.packed, down.scales, down.biases, r(low)])
            params(p, at: 5)
            buffers(down.arrays(ofPart: 1), from: 6)
            let mixerRows = 4 * mixerRowGroups
            dispatch(groups((mixRows + mixerRows - 1) / mixerRows), threads(256 * mixerRowGroups))
            pipeline("q4n_mixer_up/" + role)
            buffers([r(low), r(normed), up.packed, up.scales, up.biases, r(mixed)])
            params(p, at: 6)
            dispatch(groups(s.hidden / 4), threads(32 * s.streams))
        }
        func outUpdate(_ x: MTLBuffer, _ projection: Matrix) {
            pipeline("q4n_out_update")
            buffers([
                r(x), projection.packed, projection.scales, projection.biases, hiddenIn, r(lowA),
                r(hiddenMid),
            ])
            params(attention, at: 7)
            dispatch(groups((s.hidden + 7) / 8), threads(128))
        }

        // The attention half.
        mixer("attention", attention, input: hiddenIn, norm: attentionNorm, down: attentionDown, up: attentionUp,
              low: lowA, normed: normedA, mixed: mixedA)
        if let part = gatedDeltaNetPart {
            let g = s.gatedDeltaNet
            pipeline("q4n_gdn_in")
            buffers([
                r(mixedA), part.inProjection.packed, part.inProjection.scales, part.inProjection.biases,
                part.convWeight, part.convStateIn, part.aLog, part.dtBias, r(w.convOut),
                part.convStateOut, r(w.z), r(w.beta), r(w.decay),
            ])
            params(attention, at: 13)
            otherParts(part.inProjection, from: 14)
            dispatch(groups((part.inProjection.rows + 7) / 8), threads(64))
            pipeline("q4n_gdn_recurrence")
            buffers([
                r(w.convOut), r(w.beta), r(w.decay), part.recurrentIn, part.recurrentOut,
                r(w.z), part.gatedNormWeight, r(w.gatedNormed),
            ])
            params(attention, at: 8)
            dispatch(groups(g.valueHeads), threads(g.valueHeadDim, 4))
            outUpdate(w.gatedNormed, part.outProjection)
        } else if let part = sparseAttentionPart {
            // Set before any encode: ``checkReady()`` refuses a layer without.
            let cache = cacheBinding!
            let g = part.geometry
            let qkvi = w.qkvi!, queries = w.queries!, gated = w.gated!
            let partM = w.partM!, partL = w.partL!, partO = w.partO!
            let selecting = attention.totalGroups > attention.groupBudget
            pipeline("q4n_qsa_in")
            buffers([
                r(mixedA), part.inProjection.packed, part.inProjection.scales, part.inProjection.biases,
                r(qkvi),
            ])
            params(attention, at: 5)
            otherParts(part.inProjection, from: 6)
            dispatch(groups((part.inProjection.rows + 7) / 8), threads(64))
            if (only == nil || only == index) && included(index) {
                if emitted { kernels.barrier(encoder) }
                if cache.quantMode == .bf16 {
                    pipeline("q4n_qsa_prep")
                } else {
                    encoder.setComputePipelineState(
                        quantPipelines[quantPipelineKey("q4n_qsa_prep_q", mode: cache.quantMode, headDimension: g.headDimension)]!)
                }
                buffers([
                    r(qkvi), part.queryNorm, part.keyNorm, part.indexKeyNorm, part.rope,
                    r(queries), part.newKey, part.newValue, part.rawKeys, part.groupKey,
                ])
                params(attention, at: 10)
                emit(groups(g.heads + g.keyValueHeads + 1), threads(32))
                if selecting {
                    pipeline("q4n_qsa_idx_prep")
                    buffers([r(qkvi), part.indexQueryNorm, part.rope, r(w.idxQ!)])
                    params(attention, at: 4)
                    emit(groups(g.indexerHeads), threads(32))
                }
                emitted = true
            }
            index += 1
            if (only == nil || only == index) && included(index) {
                if emitted { kernels.barrier(encoder) }
                if !cache.useBlockTable {
                    if cache.quantMode == .bf16 {
                        pipeline("q4n_qsa_attend")
                    } else {
                        encoder.setComputePipelineState(
                            quantPipelines[quantPipelineKey("q4n_qsa_attend_q", mode: cache.quantMode, headDimension: g.headDimension)]!)
                    }
                    buffers([r(queries), cache.keysA, cache.valuesA, r(partM), r(partL), r(partO)])
                    params(attention, at: 6)
                    buffers([cache.keysB, cache.valuesB, part.newKey, part.newValue], from: 7)
                    emit(groups(Int(attention.chunks), g.keyValueHeads), threads(32 * (g.heads / g.keyValueHeads)))
                } else {
                    if !cache.indirectResources.isEmpty {
                        encoder.useResources(cache.indirectResources, usage: .read)
                    }
                    if selecting {
                        pipeline("q4n_qsa_idx_score")
                        buffers([r(w.idxQ!), cache.groupKeyBlockAddrs, part.groupKey, r(partO)])
                        params(attention, at: 4)
                        emit(groups((Int(attention.totalGroups) + 3) / 4), threads(128))
                        kernels.barrier(encoder)
                        pipeline("q4n_qsa_idx_select")
                        buffers([r(partO), part.selectedGroups])
                        params(attention, at: 2)
                        emit(groups(1), threads(256))
                        kernels.barrier(encoder)
                    }
                    if cache.quantMode == .bf16 {
                        pipeline("q4n_qsa_attend_sparse")
                    } else {
                        encoder.setComputePipelineState(
                            quantPipelines[quantPipelineKey("q4n_qsa_attend_sparse_q", mode: cache.quantMode, headDimension: g.headDimension)]!)
                    }
                    buffers([
                        r(queries), cache.keyBlockAddrs, cache.valueBlockAddrs, r(partM), r(partL), r(partO),
                    ])
                    params(attention, at: 6)
                    buffers([part.selectedGroups, part.newKey, part.newValue], from: 7)
                    emit(groups(Int(attention.chunks), g.keyValueHeads), threads(32 * (g.heads / g.keyValueHeads)))
                }
                emitted = true
            }
            index += 1
            pipeline("q4n_qsa_combine")
            buffers([r(qkvi), r(partM), r(partL), r(partO), r(gated)])
            params(attention, at: 5)
            dispatch(groups(g.heads), threads(Swift.min(256, g.headDimension)))
            outUpdate(gated, part.outProjection)
        }

        // The MLP half.
        mixer("feedForward", feedForward, input: r(hiddenMid), norm: feedForwardNorm, down: feedForwardDown,
              up: feedForwardUp, low: lowF, normed: normedF, mixed: mixedF)
        pipeline("q4n_router_shared")
        buffers([
            r(mixedF), router, sharedGate.packed, sharedGate.scales, sharedGate.biases, sharedUp.packed,
            sharedUp.scales, sharedUp.biases, sharedExpertGate.packed, sharedExpertGate.scales,
            sharedExpertGate.biases, logits, r(sharedAct), r(sharedGateLogit),
        ])
        params(feedForward, at: 14)
        let routerGroups = Int(feedForward.routerTGs + feedForward.sharedTGs) + 1
        dispatch(groups(routerGroups), threads(64))
        pipeline("q4n_route_top_k")
        buffers([logits, ids, routeWeights])
        params(feedForward, at: 3)
        dispatch(groups(1), threads(32))
        pipeline("q4n_experts_gate_up")
        buffers([
            r(mixedF), expertRows, expertGate.packed, expertGate.scales, expertGate.biases, expertUp.packed,
            expertUp.scales, expertUp.biases, r(act),
        ])
        params(feedForward, at: 9)
        let rows = expertRowGroups * 4
        dispatch(groups((s.expertIntermediate + rows - 1) / rows, s.topK), threads(64 * expertRowGroups))
        pipeline("q4n_experts_down_update")
        buffers([
            r(act), r(sharedAct), r(sharedGateLogit), expertRows, routeWeights, expertDown.packed,
            expertDown.scales, expertDown.biases, sharedDown.packed, sharedDown.scales, sharedDown.biases,
            r(hiddenMid), r(lowF), r(hiddenOut),
        ])
        var downParams = feedForward
        let downQuads = useDown512 ? Self.singleRowDownQuads : Self.downQuads
        downParams.downQuads = Int32(downQuads)
        params(downParams, at: 14)
        let columns = 4 * downQuads
        dispatch(groups((s.hidden + columns - 1) / columns), threads(32 * (s.topK + 1)))
        precondition(index == dispatchCount, "\(index) dispatches")
    }

    /// GPU seconds of each dispatch alone, in ``dispatchNames``' order: one
    /// command buffer a dispatch, committed in order on one queue, so each
    /// sees the one before it as in the layer. A profile, not the layer's
    /// time: each buffer adds its own start.
    public func profileDispatches() throws -> [Double] {
        kernels.refreshResidencyIfIdle()
        var buffers = [MTLCommandBuffer]()
        var previousSignal: UInt64?
        do {
            for stage in 0..<dispatchCount {
                guard let commandBuffer = kernels.makeCommandBuffer() else {
                    throw Qwen4Error.operatorInput("native layer: no command buffer")
                }
                if let prev = previousSignal, let event = kernels.orderEvent {
                    commandBuffer.encodeWaitForEvent(event, value: prev)
                }
                try encode(into: commandBuffer, only: stage)
                if let event = kernels.orderEvent {
                    let next = kernels.nextOrderEventValue()
                    commandBuffer.encodeSignalEvent(event, value: next)
                    previousSignal = next
                }
                commandBuffer.commit()
                buffers.append(commandBuffer)
            }
        } catch {
            for buffer in buffers { buffer.waitUntilCompleted() }
            withExtendedLifetime(self) {}
            throw error
        }
        for buffer in buffers {
            buffer.waitUntilCompleted()
            if let error = buffer.error {
                withExtendedLifetime(self) {}
                throw Qwen4Error.operatorInput("native layer: a profile buffer failed: \(error)")
            }
        }
        withExtendedLifetime(self) {}
        return buffers.map { $0.gpuEndTime - $0.gpuStartTime }
    }

    /// GPU seconds each dispatch adds inside one encoder, in
    /// ``dispatchNames``' order: a command buffer of the dispatch once and
    /// one of it `1 + repeats` times in one serial encoder, the difference
    /// over `repeats`. So the buffer's start is left out and the barrier
    /// before each dispatch counted, as in the layer's buffer; the repeats
    /// read what the first read, so weights a cache holds read faster than
    /// in a pass. Only a layer made alone: a repeat may compute from what
    /// the one before it wrote, which changes its values, not its work.
    public func profileDispatchesInEncoder(repeats: Int = 20) throws -> [Double] {
        guard ownsWorkspace, kind == .sparseAttention || gatedDeltaNetPart?.own != nil, repeats > 0 else {
            throw Qwen4Error.operatorInput("native layer: an in-encoder profile needs a layer made alone")
        }
        try checkReady()
        kernels.refreshResidencyIfIdle()
        var seconds = [Double]()
        for stage in 0..<dispatchCount {
            func time(_ copies: Int) throws -> Double {
                try Self.run(on: kernels) { commandBuffer in
                    guard let encoder = kernels.makeComputeEncoder(on: commandBuffer) else {
                        throw Qwen4Error.operatorInput("native layer: no compute encoder")
                    }
                    for copy in 0..<copies {
                        if copy > 0 { kernels.barrier(encoder) }
                        encode(encoder, only: stage)
                    }
                    encoder.endEncoding()
                }.gpuSeconds
            }
            let once = try time(1)
            let many = try time(1 + repeats)
            seconds.append((many - once) / Double(repeats))
        }
        withExtendedLifetime(self) {}
        return seconds
    }

    /// The dispatches ``encode(_:only:part:)`` encodes for `part`, by index
    /// into ``dispatchNames``.
    func dispatches(of part: Part) -> Range<Int> {
        let front = dispatchCount - Self.backDispatches
        switch part {
        case .whole: return 0..<dispatchCount
        case .front: return 0..<front
        case .back: return front..<dispatchCount
        }
    }

    /// Bytes each dispatch reads, in ``dispatchNames``' order: the weights
    /// it multiplies (for the routed experts, the `k` it reads of the
    /// stack), the activations, the state and, for the attention, the
    /// cache's keys and values up to the position. Each array once, however
    /// many threadgroups read it. Writes are not counted. A sparse-attention
    /// layer's figures are for the position ``setCache(_:)`` set.
    public func dispatchReadBytes() -> [Int] {
        let s = shape
        let e = kernels.activationBytes
        let streams = e * s.streams * s.hidden
        let norm = 2 * s.streams * s.hidden
        func mixer(_ down: Matrix, _ up: Matrix) -> [Int] {
            [streams + norm, down.bytes + streams, up.bytes + e * s.lowRank + streams]
        }
        func outUpdate(_ projection: Matrix, input: Int) -> Int {
            projection.bytes + e * input + streams + e * s.streams
        }
        var bytes = mixer(attentionDown, attentionUp)
        if let part = gatedDeltaNetPart {
            let g = s.gatedDeltaNet
            bytes += [
                part.inProjection.bytes + e * s.hidden + 2 * g.convChannels * g.convKernel
                    + e * (g.convKernel - 1) * g.convChannels + 2 * 2 * g.valueHeads,
                e * g.convChannels + 2 * 4 * g.valueHeads + 4 * g.valueHeads * g.keyHeadDim * g.valueHeadDim
                    + e * g.valueDim + 2 * g.valueHeadDim,
                outUpdate(part.outProjection, input: g.valueDim),
            ]
        } else if let part = sparseAttentionPart {
            let g = part.geometry
            let d = g.headDimension
            let queries = g.heads * d
            let kv = g.keyValueHeads * d
            let selecting = g.selects(at: position)
            let positions = selecting ? (g.groupBudget * g.compressRatio + (position + 1) % g.compressRatio) : (position + 1)
            let groupKeys = (position + 1) % g.compressRatio == 0 ? e * (g.compressRatio - 1) * g.indexerHeadDimension : 0
            let idxPrepBytes = selecting ? e * g.indexerHeads * g.indexerHeadDimension + 2 * g.indexerHeadDimension : 0
            let idxScoreBytes = selecting
                ? e * (g.indexerHeads + g.completeGroups(through: position)) * g.indexerHeadDimension
                    + 4 * g.completeGroups(through: position) + 4 * g.groupBudget
                : 0
            let quantMode = cacheBinding?.quantMode ?? .bf16
            let kvBytesPerPos =
                quantMode == .bf16
                ? 2 * e * kv
                : 2 * g.keyValueHeads * quantMode.packedHeadBytes(headDimension: d)
            bytes += [
                part.inProjection.bytes + e * s.hidden,
                e * (queries + 2 * kv + g.indexerHeadDimension) + 2 * (2 * d + g.indexerHeadDimension)
                    + 4 * 4 * (g.rotaryDimension / 2) + groupKeys + idxPrepBytes,
                e * queries + kvBytesPerPos * positions + idxScoreBytes,
                4 * g.heads * Int(attention.chunks) * (2 + d) + e * queries,
                outUpdate(part.outProjection, input: queries),
            ]
        }
        bytes += mixer(feedForwardDown, feedForwardUp)
        let k = s.topK
        bytes += [
            2 * s.experts * s.hidden + sharedGate.bytes + sharedUp.bytes + sharedExpertGate.bytes + e * s.hidden,
            2 * s.experts,
            k * (expertGate.bytesPerExpert + expertUp.bytesPerExpert) + e * s.hidden + 4 * k,
            k * expertDown.bytesPerExpert + sharedDown.bytes + e * k * s.expertIntermediate
                + e * s.sharedIntermediate + e + 4 * k + e * k + streams + e * s.streams,
        ]
        precondition(bytes.count == dispatchCount)
        return bytes
    }

    /// One step in a command buffer of its own, committed and waited for.
    public struct Timing: Sendable, Equatable {
        /// The command buffer's GPU interval.
        public let gpuSeconds: Double
        /// From making the command buffer to the wait's return.
        public let wallSeconds: Double
    }

    @discardableResult
    public func run() throws -> Timing {
        kernels.refreshResidencyIfIdle()
        return try withExtendedLifetime(self) {
            try Self.run(on: kernels) { try encode(into: $0) }
        }
    }

    static func run(on kernels: Kernels, _ body: (MTLCommandBuffer) throws -> Void) throws -> Timing {
        try autoreleasepool {
            let started = MonotonicClock.now()
            guard let commandBuffer = kernels.makeCommandBuffer() else {
                throw Qwen4Error.operatorInput("native layer: no command buffer")
            }
            try body(commandBuffer)
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            let wall = MonotonicClock.seconds(since: started)
            if let error = commandBuffer.error {
                throw Qwen4Error.operatorInput("native layer: the command buffer failed: \(error)")
            }
            return Timing(
                gpuSeconds: commandBuffer.gpuEndTime - commandBuffer.gpuStartTime, wallSeconds: wall)
        }
    }

    static func run(on queue: MTLCommandQueue, _ body: (MTLCommandBuffer) throws -> Void) throws -> Timing {
        try autoreleasepool {
            let started = MonotonicClock.now()
            guard let commandBuffer = queue.makeCommandBuffer() else {
                throw Qwen4Error.operatorInput("native layer: no command buffer")
            }
            try body(commandBuffer)
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            let wall = MonotonicClock.seconds(since: started)
            if let error = commandBuffer.error {
                throw Qwen4Error.operatorInput("native layer: the command buffer failed: \(error)")
            }
            return Timing(
                gpuSeconds: commandBuffer.gpuEndTime - commandBuffer.gpuStartTime, wallSeconds: wall)
        }
    }

    // MARK: - MLX's same layer

    /// A layer's attention state: what a step starts from and leaves.
    public enum MixerState {
        case gatedDeltaNet(Qwen4GatedDeltaNet.State)
        case sparseAttention(Qwen4SparseAttentionCache)

        var arrays: [MLXArray] {
            switch self {
            case .gatedDeltaNet(let state): return [state.convInputs, state.recurrent]
            case .sparseAttention(let cache): return cache.arrays
            }
        }
    }

    /// The decode pass's layer through MLX, as ``Qwen4Model`` computes a
    /// one-token pass with every routed expert resident: the router's scores
    /// read back to the host for the top `k`, the experts gathered from the
    /// whole stacks.
    public struct ReferenceStep {
        public let output: MLXArray
        public let attentionHalf: MLXArray
        public let mixerState: MixerState
        public let experts: [Int]
        public let weights: MLXArray
        /// The router's scores over every expert, `[1, experts]`, and the
        /// steps of their dtype between the `k`-th and the `(k + 1)`-th.
        public let scores: MLXArray
        public let boundaryGapSteps: Int

        /// The Gated DeltaNet state after the step, for such a layer.
        public var state: Qwen4GatedDeltaNet.State {
            guard case .gatedDeltaNet(let state) = mixerState else {
                preconditionFailure("not a Gated DeltaNet layer")
            }
            return state
        }
    }

    static func mlxReference(
        hidden: MLXArray, weights: Qwen4LayerWeights, experts: Qwen4MoE.ExpertStacks,
        geometry: Qwen4GatedDeltaNet.Geometry, state: Qwen4GatedDeltaNet.State, topK: Int,
        behaviour: Qwen4ArtifactBehaviour, eps: Float
    ) throws -> ReferenceStep {
        try mlxReference(
            hidden: hidden, weights: weights, experts: experts, geometry: geometry, attention: nil,
            state: .gatedDeltaNet(state), topK: topK, behaviour: behaviour, eps: eps)
    }

    /// `evaluate`: evaluate the step's output and state at its end, as the
    /// pass does a layer; a chain leaves them to its own end (the router's
    /// read of the scores evaluates what comes before it either way).
    static func mlxReference(
        hidden: MLXArray, weights: Qwen4LayerWeights, experts: Qwen4MoE.ExpertStacks,
        geometry: Qwen4GatedDeltaNet.Geometry, attention ag: Qwen4SparseAttentionGeometry?,
        state: MixerState, topK: Int, behaviour: Qwen4ArtifactBehaviour, eps: Float,
        evaluate: Bool = true
    ) throws -> ReferenceStep {
        let convention = behaviour.normConvention
        let attention = try Qwen4GatedResidual.mix(
            hidden, weights: weights.attentionMixer, convention: convention, eps: eps)
        let branch: MLXArray
        let after: MixerState
        switch (weights.mixer, state) {
        case (.gatedDeltaNet(let gdn), .gatedDeltaNet(let start)):
            let step = try Qwen4GatedDeltaNet.decode(
                attention.mixed, weights: gdn, geometry: geometry, state: start)
            branch = step.output
            after = .gatedDeltaNet(step.state)
        case (.sparseAttention(let w), .sparseAttention(let start)):
            guard let ag else {
                throw Qwen4Error.operatorInput("reference layer: a sparse-attention layer needs its geometry")
            }
            var cache = start
            let result = try Qwen4SparseAttention.decode(
                hidden: attention.mixed, geometry: ag, weights: w, cache: &cache)
            branch = result.output
            after = .sparseAttention(cache)
        default:
            throw Qwen4Error.operatorInput("reference layer: the weights and the state disagree")
        }
        guard let inject = attention.inject else {
            throw Qwen4Error.operatorInput("reference layer: the attention mixer has no inject")
        }
        let middle = try Qwen4GatedResidual.update(residual: hidden, branch: branch, inject: inject)
        let feedForward = try Qwen4GatedResidual.mix(
            middle, weights: weights.feedForwardMixer, convention: convention, eps: eps)
        let x = feedForward.mixed
        let selection = try Qwen4Router.select(
            hidden: x, routerWeight: weights.router, topK: topK, arithmetic: behaviour.routerArithmetic)
        let outputs = try Qwen4MoE.expertOutputs(x, experts: experts, indices: selection.indices)
        let routed = (outputs * expandedDimensions(selection.weights, axis: -1))
            .sum(axis: 1).asType(x.dtype)
        let shared = try Qwen4MoE.shared(x, expert: weights.shared)
        guard let feedForwardInject = feedForward.inject else {
            throw Qwen4Error.operatorInput("reference layer: the MLP mixer has no inject")
        }
        let output = try Qwen4GatedResidual.update(
            residual: middle, branch: routed + shared, inject: feedForwardInject)
        if evaluate { eval([output, middle, selection.weights] + after.arrays) }
        return ReferenceStep(
            output: output, attentionHalf: middle, mixerState: after, experts: selection.ids[0],
            weights: selection.weights, scores: selection.scores,
            boundaryGapSteps: selection.boundaryGapSteps.first ?? 0)
    }
}

/// Layers of ``Qwen4NativeLayer`` chained in one command buffer and one
/// serial compute encoder: each layer reads the streams the one before it
/// wrote, and no value crosses to the host between them.
public final class Qwen4NativeChain {
    public let layers: [Qwen4NativeLayer]
    let kernels: Qwen4NativeLayer.Kernels

    /// The layers must share one ``Qwen4NativeLayer/Kernels``; layer `i`
    /// reads layer `i - 1`'s output from here on.
    public init(layers: [Qwen4NativeLayer]) throws {
        guard let first = layers.first else {
            throw Qwen4Error.operatorInput("native chain: no layers")
        }
        for layer in layers {
            guard layer.kernels === first.kernels, layer.shape.hidden == first.shape.hidden,
                layer.shape.streams == first.shape.streams
            else {
                throw Qwen4Error.operatorInput("native chain: the layers differ in kernels or width")
            }
        }
        for index in layers.indices.dropFirst() {
            layers[index].hiddenIn = Qwen4NativeLayer.Ref(layers[index - 1].hiddenOut)
        }
        self.layers = layers
        kernels = first.kernels
    }

    public var dispatchCount: Int { layers.reduce(0) { $0 + $1.dispatchCount } }

    /// The first layer's input streams.
    public func setInput(hidden: MLXArray) throws { try layers[0].setHidden(hidden) }

    /// The state layer `index` starts from.
    public func setState(layer index: Int, _ state: Qwen4NativeLayer.MixerState) throws {
        switch state {
        case .gatedDeltaNet(let s): try layers[index].setState(s)
        case .sparseAttention(let cache): try layers[index].setCache(cache)
        }
    }

    public var outputHidden: MLXArray { layers[layers.count - 1].outputHidden }

    /// Every layer in one command buffer and one encoder, committed and
    /// waited for once.
    @discardableResult
    public func run() throws -> Qwen4NativeLayer.Timing {
        for layer in layers { try layer.checkReady() }
        kernels.refreshResidencyIfIdle()
        return try withExtendedLifetime(self) {
            try Qwen4NativeLayer.run(on: kernels) { commandBuffer in
                guard let encoder = kernels.makeComputeEncoder(on: commandBuffer) else {
                    throw Qwen4Error.operatorInput("native chain: no compute encoder")
                }
                for (index, layer) in layers.enumerated() {
                    if index > 0 { kernels.barrier(encoder) }
                    layer.encode(encoder, only: nil)
                }
                encoder.endEncoding()
            }
        }
    }
}

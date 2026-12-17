import Foundation
import MLX
import MLXBridge
import Metal
import StorageCore

/// DeepSeek V4.1 Flash decode on one native Metal chain.
///
/// Each block's Engram, mHC mixes and contractions, attention (compressor,
/// indexer and sparse attention included), shared expert and router logits
/// are encoded on the chain's queue as one command buffer, and the pass waits
/// once a block, for the router's scores, whose top-k it takes on the host
/// exactly as ``DeepSeekV41Router`` does. The routed experts
/// (``DeepSeekV41NativePass/encodeChainRouted(ids:weights:swiGLULimit:source:into:)``),
/// their sum with the shared expert and the FFN's expand follow in a second
/// buffer that nothing waits for: the next block's buffer runs after it on the
/// same queue. A selecting block whose compressed rows outnumber `index_topk`
/// scores them on the GPU and waits a second time for the host's top-k; at or
/// under `index_topk` every reachable row is selected and no score is read.
///
/// The caches live in ``DeepSeekV41NativeChainStorage``; the generation state
/// carries MLX views of them, so whatever reads the state after a chained pass
/// reads the chain's bytes. A state the chain did not leave is copied in first.
///
/// The ported kernels write MLX's fused kernels' bits; so does `wo_a`'s grouped
/// product when it reads a streamed block's Block-FP8 weight in place of the
/// bfloat16 copy, decoding each weight to the copy's value. The Block-FP8
/// products (``DeepSeekV41NativeBlockFP8``), the RMS norms, the float32 linears
/// of the compressor and indexer, and Engram's pieces compute in another order.
/// The chain is judged by the four checks and is off unless a run states it on.
public final class DeepSeekV41NativeChain: @unchecked Sendable {
    public struct Stats: Equatable, Sendable {
        /// Decode passes the chain ran, and ones it left to MLX.
        public var passes = 0
        public var fallbackPasses = 0
        /// Blocks of those passes.
        public var nativeBlocks = 0
        public var fallbackBlocks = 0
        /// Host waits on the chain's command buffers: one a block, one for
        /// the head, and the index waits.
        public var hostWaits = 0
        /// Of `hostWaits`, the ones a selecting block past `index_topk` takes
        /// for the host's top-k, and their seconds.
        public var indexWaits = 0
        public var indexWaitSeconds = 0.0
        /// Seconds the host spent in the block waits (the GPU's work and any
        /// expert buffer queued before it), in taking the routed experts
        /// (their reads included), and in the head after its wait.
        public var blockWaitSeconds = 0.0
        public var expertTakeSeconds = 0.0
        public var headSeconds = 0.0
        /// Shared-expert buffers still running when their block's experts
        /// were taken, and seconds spent wrapping streamed weights.
        public var sharedLateWaits = 0
        public var wrapSeconds = 0.0
        /// Of `wrapSeconds`, the seconds MLX took to evaluate an array before
        /// it could be wrapped; and the blocks whose `wo_a` copy, which MLX
        /// builds lazily from the Block-FP8 weights, was not yet evaluated
        /// when its product was reached, and the seconds waited for it.
        public var evalSeconds = 0.0
        public var outputDownWaits = 0
        public var outputDownWaitSeconds = 0.0
        /// Blocks whose `wo_a` was read from its Block-FP8 weight, the copy
        /// left unevaluated.
        public var outputDownBlockFP8 = 0
        public var commandBuffers = 0
        /// States copied in from MLX arrays.
        public var imports = 0
        /// MLX arrays wrapped as Metal buffers.
        public var wraps = 0
    }

    /// `MINIRUN_V41_NATIVE_CHAIN`: `1` on, `0` off, unset on.
    public static func statedSetting(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool? {
        switch environment["MINIRUN_V41_NATIVE_CHAIN"] {
        case "1", "on", "true": return true
        case "0", "off", "false": return false
        default: return nil
        }
    }

    /// On by default (owner approved 2026-12-17 after the four float64 checks
    /// and M1 Max A/Bs on both 15 GB Balanced and the 3.41 GB floor). Set
    /// `MINIRUN_V41_NATIVE_CHAIN=0` to fall back to the MLX decode path.
    public static func isEnabled(stated: Bool?) -> Bool { stated ?? true }

    let config: DeepSeekV41Config
    let runtime: NativeMetalRuntime
    let blockFP8: DeepSeekV41NativeBlockFP8
    let routed: DeepSeekV41NativePass
    private let scratch: Scratch
    private let lock = NSLock()
    private var counters = Stats()
    private var caches: Caches?
    private var wrapped = [ObjectIdentifier: Wrapped]()

    /// Sees a block's values at its router wait, by name: `input` (the
    /// block's input stream, where no Engram ran), `attended`, `feedForward`
    /// and `scores`. For the checks; nil in every run.
    var probe: ((_ block: Int, _ name: String, _ values: [Float]) -> Void)?

    /// Throws at a named point of a block's encoding, with an encoder open:
    /// `block` (the block's first buffer), `shared` (the router's buffer
    /// committed, the shared expert's open) and `tail` (the routed experts
    /// encoded, the combine's encoder open). For the tests; nil in every run.
    var fault: ((_ block: Int, _ point: String) throws -> Void)?

    public var stats: Stats {
        lock.lock()
        defer { lock.unlock() }
        return counters
    }

    private func record(_ change: (inout Stats) -> Void) {
        lock.lock()
        change(&counters)
        lock.unlock()
    }

    public init?(config: DeepSeekV41Config, device: MTLDevice? = MTLCreateSystemDefaultDevice()) {
        guard let device,
            let runtime = NativeMetalRuntime(
                label: "minirun.v41-chain",
                source: DeepSeekV41NativeChainKernels.source(
                    multiplicity: config.hyperConnectionMultiplicity,
                    headDimension: config.attentionHeadDimension, hidden: config.hiddenSize),
                device: device),
            let fp8Runtime = DeepSeekV41NativeBlockFP8.makeRuntime(device: device),
            let routed = DeepSeekV41NativePass(config: config, schedule: .afterReads, device: device),
            let scratch = try? Scratch(config: config, runtime: runtime)
        else { return nil }
        self.config = config
        self.runtime = runtime
        self.blockFP8 = DeepSeekV41NativeBlockFP8(runtime: fp8Runtime)
        self.routed = routed
        self.scratch = scratch
    }

    // MARK: - Memory

    /// What the chain holds beside the plan for a run of `positions`: its
    /// scratch, the caches it keeps for that many positions, its routed
    /// sublayer's buffers, and a 4 MiB allowance for each of its two
    /// libraries, pipelines and queue.
    public static func heldBytes(config: DeepSeekV41Config, positions: Int) -> UInt64 {
        UInt64(Scratch.bytes(config: config)) + UInt64(Caches.bytes(config: config, positions: positions))
            + DeepSeekV41NativePass.heldBytes(config: config) + 2 * 4 * 1_048_576
    }

    /// The page-aligned bytes ``Caches/bytes(config:positions:)`` reserves for
    /// `positions` (used by ``heldBytes(config:positions:)`` and tests).
    internal static func cacheBytes(config: DeepSeekV41Config, positions: Int) -> Int {
        Caches.bytes(config: config, positions: positions)
    }

    /// Allocates a temporary ``Caches`` instance for `positionLimit` and returns
    /// the sum of actual page-aligned buffer lengths across all storages.
    internal func allocatedCacheBytes(positionLimit: Int) throws -> Int {
        let geometries = try (0..<config.numberOfLayers).map {
            try DeepSeekV41AttentionGeometry(block: $0, config: config)
        }
        let temp = try Caches(chain: self, geometries: geometries, positionLimit: positionLimit)
        return temp.actualAllocatedBytes
    }

    // MARK: - Scratch

    private struct Scratch {
        let streams: [MTLBuffer]
        let projected, attentionPre, attentionPost, attentionComb: MTLBuffer
        let feedForwardPre, feedForwardPost, feedForwardComb: MTLBuffer
        let attentionInput, rounded: MTLBuffer
        let queryRaw, queryLatent, queryRounded, keyValueRaw, keyValueNormed: MTLBuffer
        let queries, keysAndValues, attentionOut, attentionBF16, groupedRounded: MTLBuffer
        let latent, latentRounded, attended: MTLBuffer
        let compressorValues, compressorScores, compressorLatent, compressorPooled: MTLBuffer
        let indexKeyF32, indexKey, indexQueries, indexQueriesRounded, indexHeadLogits: MTLBuffer
        let sharedGate, sharedUp, sharedActivation, sharedOut, feedForwardRounded: MTLBuffer
        let routerLogits, routerScores, routerRanked, moeOut, normalized: MTLBuffer
        let engramCodes, engramScales, engramActivation, engramRounded: MTLBuffer
        let engramKeyValue, engramKeyValueBF16, engramWeight: MTLBuffer

        static func sizes(config c: DeepSeekV41Config) -> [Int] {
            let m = c.hyperConnectionMultiplicity
            let d = c.hiddenSize
            let hd = c.attentionHeadDimension
            let heads = c.numberOfAttentionHeads
            let q = c.queryLowRank
            let grouped = c.outputGroups * c.outputLowRank
            let shared = c.expertIntermediateSize * Swift.max(1, c.sharedExpertCount)
            let index = c.indexHeadCount * c.indexHeadDimension
            let mixed = m * (m + 2)
            let rows = Self.engramRows(c)
            return [
                m * d * 2, m * d * 2, mixed * 4, m * 4, m * 4, m * m * 4, m * 4, m * 4,
                m * m * 4, d * 2, d * 2, q * 2, q * 2, q * 2, hd * 2, hd * 2, heads * hd * 2,
                (c.slidingWindow + c.indexTopK) * hd * 2, heads * hd * 4, heads * hd * 2,
                heads * hd * 2, grouped * 2, grouped * 2, d * 2, hd * 4, hd * 4, hd * 2, hd * 2,
                c.indexHeadDimension * 4, c.indexHeadDimension * 2, index * 2, index * 2,
                c.indexHeadCount * 4, shared * 2, shared * 2, shared * 2, d * 2, d * 2,
                c.routedExpertCount * 4, c.routedExpertCount * 4, c.routedExpertCount * 4, d * 2,
                d * 2, rows * c.engramHeadDimension, rows * c.engramHeadDimension / 32,
                rows * c.engramHeadDimension * 4, rows * c.engramHeadDimension * 4,
                (m + 1) * d * 4, (m + 1) * d * 2, m * d * 4,
            ]
        }

        /// Engram rows a token reads, at most: one a head and n-gram order.
        static func engramRows(_ c: DeepSeekV41Config) -> Int {
            c.engramLayerIDs.isEmpty
                ? 1 : c.engramHeadCount * Swift.max(1, c.engramMaximumNGramSize - 1)
        }

        static func bytes(config: DeepSeekV41Config) -> Int {
            sizes(config: config).reduce(0) { $0 + Swift.max(16, $1) }
        }

        init(config: DeepSeekV41Config, runtime: NativeMetalRuntime) throws {
            var made = try Self.sizes(config: config).enumerated().map {
                try runtime.makeResidentBuffer(length: $0.element, label: "v41c.\($0.offset)")
            }
            func next() -> MTLBuffer { made.removeFirst() }
            streams = [next(), next()]
            projected = next(); attentionPre = next(); attentionPost = next()
            attentionComb = next(); feedForwardPre = next(); feedForwardPost = next()
            feedForwardComb = next(); attentionInput = next(); rounded = next()
            queryRaw = next(); queryLatent = next(); queryRounded = next()
            keyValueRaw = next(); keyValueNormed = next(); queries = next()
            keysAndValues = next(); attentionOut = next(); attentionBF16 = next()
            groupedRounded = next(); latent = next(); latentRounded = next(); attended = next()
            compressorValues = next(); compressorScores = next(); compressorLatent = next()
            compressorPooled = next(); indexKeyF32 = next(); indexKey = next()
            indexQueries = next(); indexQueriesRounded = next(); indexHeadLogits = next()
            sharedGate = next(); sharedUp = next(); sharedActivation = next(); sharedOut = next()
            feedForwardRounded = next(); routerLogits = next(); routerScores = next()
            routerRanked = next(); moeOut = next(); normalized = next(); engramCodes = next()
            engramScales = next(); engramActivation = next(); engramRounded = next()
            engramKeyValue = next(); engramKeyValueBF16 = next(); engramWeight = next()
        }
    }

    // MARK: - Caches

    /// One generation's caches, for `positionLimit` positions.
    private final class Caches {
        let positionLimit: Int
        var windows = [DeepSeekV41NativeChainStorage]()
        var compressed = [Int: DeepSeekV41NativeChainStorage]()
        var compressedCount = [Int: Int]()
        var indexKeys = [Int: DeepSeekV41NativeChainStorage]()
        var indexKeyCount = [Int: Int]()
        var compressorState = [Int: DeepSeekV41NativeChainStorage]()
        var indexScores: DeepSeekV41NativeChainStorage
        /// The window views the state was last given: a state that still
        /// holds every one of them holds the chain's caches.
        var exportedWindows = [MLXArray]()

        static func compressedRows(_ geometry: DeepSeekV41AttentionGeometry, _ positions: Int) -> Int {
            geometry.compressionRatio > 0 ? positions / geometry.compressionRatio + 1 : 0
        }

        static func bytes(config c: DeepSeekV41Config, positions: Int) -> Int {
            let windowRowBytes = DeepSeekV41PackedKV.windowRowBytes(
                headDimension: c.attentionHeadDimension)
            let compressedRowBytes = DeepSeekV41PackedKV.compressedRowBytes(
                headDimension: c.attentionHeadDimension)
            let indexKeyRowBytes = DeepSeekV41PackedKV.indexKeyRowBytes(
                indexHeadDimension: c.indexHeadDimension)
            var total =
                c.numberOfLayers
                * DeepSeekV41NativeChainStorage.allocatedBytes(for: c.slidingWindow * windowRowBytes)
            total += DeepSeekV41NativeChainStorage.allocatedBytes(for: (positions + 1) * 4)
            for block in 0..<c.numberOfLayers {
                guard let geometry = try? DeepSeekV41AttentionGeometry(block: block, config: c),
                    geometry.mode == .full, geometry.compressionRatio > 0
                else { continue }
                let rows = compressedRows(geometry, positions)
                total += DeepSeekV41NativeChainStorage.allocatedBytes(for: rows * compressedRowBytes)
                total += DeepSeekV41NativeChainStorage.allocatedBytes(for: rows * indexKeyRowBytes)
                if geometry.compressionRatio > 1 {
                    total += DeepSeekV41NativeChainStorage.allocatedBytes(
                        for: 2 * geometry.compressionRatio * c.attentionHeadDimension * 4)
                }
            }
            return total
        }

        var actualAllocatedBytes: Int {
            var total = indexScores.length
            for s in windows { total += s.length }
            for s in compressed.values { total += s.length }
            for s in indexKeys.values { total += s.length }
            for s in compressorState.values { total += s.length }
            return total
        }

        init(chain: DeepSeekV41NativeChain, geometries: [DeepSeekV41AttentionGeometry], positionLimit: Int) throws {
            self.positionLimit = positionLimit
            let device = chain.runtime.device
            let c = chain.config
            let windowRowBytes = DeepSeekV41PackedKV.windowRowBytes(
                headDimension: c.attentionHeadDimension)
            let compressedRowBytes = DeepSeekV41PackedKV.compressedRowBytes(
                headDimension: c.attentionHeadDimension)
            let indexKeyRowBytes = DeepSeekV41PackedKV.indexKeyRowBytes(
                indexHeadDimension: c.indexHeadDimension)
            for block in geometries.indices {
                windows.append(
                    try DeepSeekV41NativeChainStorage(
                        device: device, bytes: c.slidingWindow * windowRowBytes,
                        label: "v41c.window.\(block)"))
                let geometry = geometries[block]
                guard geometry.mode == .full, geometry.compressionRatio > 0 else { continue }
                let rows = Self.compressedRows(geometry, positionLimit)
                compressed[block] = try DeepSeekV41NativeChainStorage(
                    device: device, bytes: rows * compressedRowBytes,
                    label: "v41c.compressed.\(block)")
                indexKeys[block] = try DeepSeekV41NativeChainStorage(
                    device: device, bytes: rows * indexKeyRowBytes,
                    label: "v41c.indexKeys.\(block)")
                compressedCount[block] = 0
                indexKeyCount[block] = 0
                if geometry.compressionRatio > 1 {
                    let state = try DeepSeekV41NativeChainStorage(
                        device: device,
                        bytes: 2 * geometry.compressionRatio * c.attentionHeadDimension * 4,
                        label: "v41c.compressor.\(block)")
                    compressorState[block] = state
                }
            }
            indexScores = try DeepSeekV41NativeChainStorage(
                device: device, bytes: (positionLimit + 1) * 4, label: "v41c.indexScores")
        }
    }

    // MARK: - Binding MLX arrays

    private struct Wrapped {
        weak var owner: MLXArray?
        let buffer: MTLBuffer
        let offset: Int
    }

    /// Whether `array` is wrapped already.
    private func isBound(_ array: MLXArray) -> Bool {
        wrapped[ObjectIdentifier(array)]?.owner === array
    }

    /// A Metal buffer over an evaluated, row-contiguous MLX array's bytes,
    /// wrapped once for as long as the array lives.
    private func bind(_ array: MLXArray) throws -> (buffer: MTLBuffer, offset: Int) {
        let key = ObjectIdentifier(array)
        if let hit = wrapped[key], hit.owner === array { return (hit.buffer, hit.offset) }
        if array.nbytes <= 4096 {
            // A small vector (the mixes' scales, a norm's weight) is copied:
            // `Data` keeps up to 14 bytes inline, so a no-copy view of one
            // would point at a temporary.
            let data = array.asData(access: .copy).data
            guard
                let made = data.withUnsafeBytes({ raw in
                    runtime.device.makeBuffer(
                        bytes: raw.baseAddress!, length: Swift.max(16, raw.count),
                        options: .storageModeShared)
                })
            else { throw NativeMetalRuntimeError.wrap("a \(array.shape) vector could not be copied") }
            wrapped[key] = Wrapped(owner: array, buffer: made, offset: 0)
            return (made, 0)
        }
        let wrapStarted = MonotonicClock.now()
        defer {
            let seconds = MonotonicClock.seconds(since: wrapStarted)
            record { $0.wrapSeconds += seconds }
        }
        let evalStarted = MonotonicClock.now()
        let data = array.asData(access: .noCopy)
        let evalSeconds = MonotonicClock.seconds(since: evalStarted)
        record { $0.evalSeconds += evalSeconds }
        var expected = 1
        for (dimension, stride) in zip(data.shape, data.strides).reversed() {
            guard dimension == 1 || stride == expected else {
                throw NativeMetalRuntimeError.wrap("a \(array.shape) weight is not row-contiguous")
            }
            expected *= dimension
        }
        guard
            let made = data.data.withUnsafeBytes({ raw -> (buffer: MTLBuffer, offset: Int)? in
                guard let base = raw.baseAddress else { return nil }
                return runtime.wrapNoCopy(base, count: Swift.max(1, array.nbytes))
            })
        else { throw NativeMetalRuntimeError.wrap("a \(array.shape) weight could not be wrapped") }
        wrapped[key] = Wrapped(owner: array, buffer: made.buffer, offset: made.offset)
        record { $0.wraps += 1 }
        return made
    }

    private static func metalType(_ array: MLXArray) throws -> String {
        switch array.dtype {
        case .bfloat16: return "bfloat"
        case .float32: return "float"
        default:
            throw NativeMetalRuntimeError.wrap("the chain takes no \(array.dtype) weight")
        }
    }

    /// An evaluated array's values as float32 on the host, without a GPU op.
    static func hostFloats(_ array: MLXArray) throws -> [Float] {
        switch array.dtype {
        case .float32:
            return array.asArray(Float.self)
        case .bfloat16:
            let data = array.asData(access: .copy).data
            return data.withUnsafeBytes { raw in
                raw.bindMemory(to: UInt16.self).map { Float(bitPattern: UInt32($0) << 16) }
            }
        default:
            throw NativeMetalRuntimeError.wrap("the chain reads no \(array.dtype) vector")
        }
    }

    // MARK: - Encoding

    enum Argument {
        case buffer(MTLBuffer, Int)
        case uint(UInt32)
        case int(Int32)
        case float(Float)
        case ints([Int32])
        case floats([Float])
    }

    func dispatch(
        _ encoder: MTLComputeCommandEncoder, _ name: String, _ arguments: [Argument],
        threads grid: (Int, Int, Int), group: Int, threadgroups: Bool = false
    ) throws {
        encoder.setComputePipelineState(try runtime.pipeline(name))
        for (index, argument) in arguments.enumerated() {
            switch argument {
            case .buffer(let buffer, let offset):
                encoder.setBuffer(buffer, offset: offset, index: index)
            case .uint(var value):
                encoder.setBytes(&value, length: 4, index: index)
            case .int(var value):
                encoder.setBytes(&value, length: 4, index: index)
            case .float(var value):
                encoder.setBytes(&value, length: 4, index: index)
            case .ints(let values):
                values.withUnsafeBytes {
                    encoder.setBytes($0.baseAddress!, length: Swift.max(4, $0.count), index: index)
                }
            case .floats(let values):
                values.withUnsafeBytes {
                    encoder.setBytes($0.baseAddress!, length: Swift.max(4, $0.count), index: index)
                }
            }
        }
        let size = MTLSize(width: grid.0, height: grid.1, depth: grid.2)
        let threads = MTLSize(width: group, height: 1, depth: 1)
        if threadgroups {
            encoder.dispatchThreadgroups(size, threadsPerThreadgroup: threads)
        } else {
            encoder.dispatchThreads(size, threadsPerThreadgroup: threads)
        }
    }

    private typealias Slot = (buffer: MTLBuffer, offset: Int)

    private func slot(_ buffer: MTLBuffer, _ offset: Int = 0) -> Slot { (buffer, offset) }

    private func actQuant(
        _ e: MTLComputeCommandEncoder, _ type: String, _ input: Slot, _ output: Slot, count: Int
    ) throws {
        let blocks = count / 32
        try dispatch(
            e, DeepSeekV41NativeChainKernels.actQuantName(type),
            [
                .buffer(input.buffer, input.offset), .ints([Int32(blocks), 32]),
                .buffer(output.buffer, output.offset),
            ], threads: (128, (blocks + 3) / 4, 1), group: 128)
    }

    private func fp4(
        _ e: MTLComputeCommandEncoder, compressed: Bool, _ input: Slot, _ output: Slot, count: Int
    ) throws {
        let width = compressed ? 16 : 32
        let blocks = count / width
        try dispatch(
            e,
            compressed
                ? DeepSeekV41NativeChainKernels.fp4CompressedName
                : DeepSeekV41NativeChainKernels.fp4IndexName,
            [
                .buffer(input.buffer, input.offset), .ints([Int32(blocks), Int32(width)]),
                .buffer(output.buffer, output.offset),
            ],
            threads: (128, compressed ? (blocks + 7) / 8 : (blocks + 3) / 4, 1), group: 128)
    }

    private func matvecF32(
        _ e: MTLComputeCommandEncoder, input: Slot, inputType: String, weight: MLXArray,
        output: Slot
    ) throws {
        let bound = try bind(weight)
        let rows = weight.shape[0]
        try dispatch(
            e,
            DeepSeekV41NativeChainKernels.matvecName(inputType, try Self.metalType(weight)),
            [
                .buffer(input.buffer, input.offset), .buffer(bound.buffer, bound.offset),
                .ints([Int32(rows), Int32(weight.shape[1])]),
                .buffer(output.buffer, output.offset),
            ], threads: (128, (rows + 7) / 8, 1), group: 128)
    }

    private func rmsNorm(
        _ e: MTLComputeCommandEncoder, input: Slot, inputType: String, weight: MLXArray,
        output: Slot, count: Int, epsilon: Float
    ) throws {
        let bound = try bind(weight)
        try dispatch(
            e,
            DeepSeekV41NativeChainKernels.rmsNormName(inputType, try Self.metalType(weight)),
            [
                .buffer(input.buffer, input.offset), .buffer(bound.buffer, bound.offset),
                .buffer(output.buffer, output.offset), .uint(UInt32(count)),
                .float(Float(1.0 / Double(count))), .float(epsilon),
            ],
            threads: (1, 1, 1), group: DeepSeekV41NativeChainKernels.reductionThreads,
            threadgroups: true)
    }

    private func rope(
        _ e: MTLComputeCommandEncoder, _ data: Slot, vectors: Int, width: Int,
        table: DeepSeekV41RotaryTable, position: Int, inverse: Bool = false
    ) throws {
        let row = try table.row(position: position)
        let half = table.dimension / 2
        let headWidth = width - table.dimension
        let work = headWidth + half
        let group = Swift.min(256, Swift.max(32, ((work + 31) / 32) * 32))
        try dispatch(
            e, DeepSeekV41NativeChainKernels.ropeName,
            [
                .buffer(data.buffer, data.offset), .ints([1, Int32(vectors), Int32(width)]),
                .floats(row.cosines), .ints([1, Int32(half)]),
                .floats(inverse ? row.sines.map(-) : row.sines), .int(Int32(headWidth)),
                .buffer(data.buffer, data.offset),
            ], threads: (((work + group - 1) / group) * group, vectors, 1), group: group)
    }

    private func packWindowRow(
        _ e: MTLComputeCommandEncoder, input: Slot, output: Slot, row: Int, headDimension: Int
    ) throws {
        let blocks = headDimension / DeepSeekV41PackedKV.windowBlockSize
        try dispatch(
            e, "v41c_pack_window_row",
            [
                .buffer(input.buffer, input.offset), .buffer(output.buffer, output.offset),
                .uint(UInt32(row)), .uint(UInt32(headDimension)),
            ], threads: (128, (blocks + 3) / 4, 1), group: 128)
    }

    private func unpackWindow(
        _ e: MTLComputeCommandEncoder, input: Slot, output: Slot, rows: Int, headDimension: Int
    ) throws {
        guard rows > 0 else { return }
        try dispatch(
            e, "v41c_unpack_window_fp8_32",
            [
                .buffer(input.buffer, input.offset), .buffer(output.buffer, output.offset),
                .uint(UInt32(headDimension)), .uint(UInt32(rows)),
            ], threads: (headDimension, rows, 1), group: Swift.min(256, headDimension))
    }

    private func packCompressedRow(
        _ e: MTLComputeCommandEncoder, input: Slot, output: Slot, row: Int, headDimension: Int
    ) throws {
        let blocks = headDimension / DeepSeekV41PackedKV.compressedBlockSize
        try dispatch(
            e, "v41c_pack_compressed_row",
            [
                .buffer(input.buffer, input.offset), .buffer(output.buffer, output.offset),
                .uint(UInt32(row)), .uint(UInt32(headDimension)),
            ], threads: (128, (blocks + 7) / 8, 1), group: 128)
    }

    private func packIndexKeyRow(
        _ e: MTLComputeCommandEncoder, input: Slot, output: Slot, row: Int, indexHeadDimension: Int
    ) throws {
        let blocks = indexHeadDimension / DeepSeekV41PackedKV.indexKeyBlockSize
        try dispatch(
            e, "v41c_pack_index_key_row",
            [
                .buffer(input.buffer, input.offset), .buffer(output.buffer, output.offset),
                .uint(UInt32(row)), .uint(UInt32(indexHeadDimension)),
            ], threads: (128, (blocks + 3) / 4, 1), group: 128)
    }

    private func blockFP8(
        _ e: MTLComputeCommandEncoder, _ weights: BlockFP8Weights, input: Slot, output: Slot,
        inputElement: DeepSeekV41NativeBlockFP8.Element = .bfloat16,
        outputElement: DeepSeekV41NativeBlockFP8.Element = .bfloat16
    ) throws {
        let packed = try bind(weights.packed)
        let scales = try bind(weights.expandedScales)
        try blockFP8.encode(
            e, rows: weights.outFeatures, columns: weights.inFeatures, packed: packed.buffer,
            packedOffset: packed.offset, scales: scales.buffer, scaleOffset: scales.offset,
            scaleLayout: .expanded, input: input.buffer, inputOffset: input.offset,
            inputElement: inputElement, output: output.buffer, outputOffset: output.offset,
            outputElement: outputElement)
    }

    private func blockFP8Pair(
        _ e: MTLComputeCommandEncoder, _ first: BlockFP8Weights, _ second: BlockFP8Weights,
        input: Slot, firstOutput: Slot, secondOutput: Slot
    ) throws {
        func paired(_ weights: BlockFP8Weights, _ output: Slot) throws
            -> DeepSeekV41NativeBlockFP8.PairedWeight
        {
            let packed = try bind(weights.packed)
            let scales = try bind(weights.expandedScales)
            return DeepSeekV41NativeBlockFP8.PairedWeight(
                rows: weights.outFeatures, packed: packed.buffer, packedOffset: packed.offset,
                scales: scales.buffer, scaleOffset: scales.offset, output: output.buffer,
                outputOffset: output.offset)
        }
        guard first.inFeatures == second.inFeatures else {
            throw NativeMetalRuntimeError.wrap("a paired product needs one input width")
        }
        try blockFP8.encodePair(
            e, columns: first.inFeatures, first: try paired(first, firstOutput),
            second: try paired(second, secondOutput), scaleLayout: .expanded,
            input: input.buffer, inputOffset: input.offset, inputElement: .bfloat16,
            outputElement: .bfloat16)
    }

    /// `DeepSeekV41HyperConnections.mixes` as its fused path computes it.
    private func mixes(
        _ e: MTLComputeCommandEncoder, stream: MTLBuffer, function: MLXArray, scale: MLXArray,
        base: MLXArray, pre: MTLBuffer, post: MTLBuffer, comb: MTLBuffer,
        geometry: DeepSeekV41DenseBlock.HyperGeometry
    ) throws {
        let m = geometry.multiplicity
        let mixed = m * (m + 2)
        let fn = try bind(function)
        try dispatch(
            e, DeepSeekV41NativeChainKernels.projectName(try Self.metalType(function)),
            [
                .buffer(stream, 0), .buffer(fn.buffer, fn.offset),
                .ints([Int32(function.shape[0]), Int32(function.shape[1])]),
                .float(geometry.normEpsilon), .buffer(scratch.projected, 0),
            ], threads: (256, mixed, 1), group: 256)
        let scaleBound = try bind(scale)
        let baseBound = try bind(base)
        try dispatch(
            e,
            DeepSeekV41NativeChainKernels.sinkhornName(
                try Self.metalType(scale), try Self.metalType(base), m),
            [
                .buffer(scratch.projected, 0), .buffer(scaleBound.buffer, scaleBound.offset),
                .buffer(baseBound.buffer, baseBound.offset), .float(geometry.epsilon),
                .int(Int32(geometry.sinkhornIterations)), .buffer(pre, 0), .buffer(post, 0),
                .buffer(comb, 0),
            ], threads: (32, 1, 1), group: 32)
    }

    /// `DeepSeekV41HyperConnections.contractAndRMSNorm`, fused.
    private func contract(
        _ e: MTLComputeCommandEncoder, stream: MTLBuffer, preMix: MTLBuffer, weight: MLXArray,
        output: Slot
    ) throws {
        let m = config.hyperConnectionMultiplicity
        let d = config.hiddenSize
        let bound = try bind(weight)
        try dispatch(
            e,
            DeepSeekV41NativeChainKernels.contractName(
                try Self.metalType(weight), m, d <= 256 * 24),
            [
                .buffer(stream, 0), .ints([1, Int32(m), Int32(d)]), .buffer(preMix, 0),
                .buffer(bound.buffer, bound.offset), .float(config.rmsNormEpsilon),
                .buffer(output.buffer, output.offset),
            ], threads: (256, 1, 1), group: 256)
    }

    /// `DeepSeekV41HyperConnections.expand`, fused.
    private func expand(
        _ e: MTLComputeCommandEncoder, branch: MTLBuffer, residual: MTLBuffer, post: MTLBuffer,
        comb: MTLBuffer, output: MTLBuffer
    ) throws {
        let d = config.hiddenSize
        let group = Swift.min(256, Swift.max(32, ((d + 31) / 32) * 32))
        try dispatch(
            e, DeepSeekV41NativeChainKernels.expandName(config.hyperConnectionMultiplicity),
            [
                .buffer(branch, 0), .ints([1, Int32(d)]), .buffer(residual, 0), .buffer(post, 0),
                .buffer(comb, 0), .buffer(output, 0),
            ], threads: (((d + group - 1) / group) * group, 1, 1), group: group)
    }

    // MARK: - Command buffers

    /// A command buffer and its open compute encoder. Metal aborts the
    /// process when an encoder is released before `endEncoding`, so one an
    /// error leaves open is ended when its segment goes; nothing is committed
    /// then.
    private final class Segment {
        let buffer: MTLCommandBuffer
        let encoder: MTLComputeCommandEncoder
        private var open = true

        init(_ chain: DeepSeekV41NativeChain) throws {
            guard let buffer = chain.runtime.queue.makeCommandBuffer(),
                let encoder = buffer.makeComputeCommandEncoder()
            else { throw NativeMetalRuntimeError.commandBuffer("the chain's queue gave no buffer") }
            self.buffer = buffer
            self.encoder = encoder
            chain.record { $0.commandBuffers += 1 }
        }

        /// A compute encoder on `buffer`, which already holds other work.
        init(encoding buffer: MTLCommandBuffer) throws {
            guard let encoder = buffer.makeComputeCommandEncoder() else {
                throw NativeMetalRuntimeError.commandBuffer("no compute encoder")
            }
            self.buffer = buffer
            self.encoder = encoder
        }

        func endEncoding() {
            guard open else { return }
            open = false
            encoder.endEncoding()
        }

        deinit { endEncoding() }
    }

    /// Commits `segment` and waits for it, and for everything queued before it.
    @discardableResult
    private func commitAndWait(_ segment: Segment, pass: inout Pass) throws -> Double {
        try wait(for: segment, commitForWait(segment), pass: &pass)
    }

    /// Ends and commits `segment`, with a signal for ``wait(for:_:pass:)``.
    private func commitForWait(_ segment: Segment) -> DispatchSemaphore {
        segment.endEncoding()
        let done = DispatchSemaphore(value: 0)
        segment.buffer.addCompletedHandler { _ in done.signal() }
        segment.buffer.commit()
        return done
    }

    /// Waits for a committed `segment`, and so for everything queued before
    /// it, looking at its status every 100 ms so a failed buffer is reported
    /// rather than waited on forever; then releases the previous tail's pins.
    @discardableResult
    private func wait(for segment: Segment, _ done: DispatchSemaphore, pass: inout Pass) throws
        -> Double
    {
        let started = MonotonicClock.now()
        let buffer = segment.buffer
        while buffer.status != .completed, buffer.status != .error {
            _ = done.wait(timeout: .now() + .milliseconds(100))
        }
        guard buffer.status == .completed else {
            throw NativeMetalRuntimeError.commandBuffer(
                "a chained command buffer ended \(buffer.status.rawValue): "
                    + "\(buffer.error.map { "\($0)" } ?? "no error")")
        }
        let seconds = MonotonicClock.seconds(since: started)
        record { $0.hostWaits += 1 }
        if let tail = pass.tail {
            pass.tail = nil
            guard tail.status == .completed else {
                throw NativeMetalRuntimeError.commandBuffer(
                    "a chained expert buffer ended \(tail.status.rawValue): "
                        + "\(tail.error.map { "\($0)" } ?? "no error")")
            }
        }
        for bytes in pass.pins { bytes.release() }
        pass.pins.removeAll()
        pass.retained.removeAll()
        for earlier in pass.committed where earlier.status != .completed {
            throw NativeMetalRuntimeError.commandBuffer(
                "a chained command buffer ended \(earlier.status.rawValue): "
                    + "\(earlier.error.map { "\($0)" } ?? "no error")")
        }
        pass.committed.removeAll()
        return seconds
    }

    // MARK: - A pass

    private struct Pass {
        let position: Int
        let windowRow: [Int]
        var stream = 0
        var publishedCompressed: Int?
        var publishedKeys: Int?
        /// The compressed positions the last selecting block chose.
        var selection: [Int]?
        var candidateMask: [[Bool]]?
        var tail: MTLCommandBuffer?
        var pins = [DeepSeekV41NativeExpertBytes]()
        var retained = [AnyObject]()
        /// Buffers committed ahead of the one the next wait is for.
        var committed = [MTLCommandBuffer]()
    }

    /// Whether `model` can decode on the chain now. A forward trace is
    /// written from the chain's own buffers (``traceStream(_:block:pass:)``
    /// and the calls beside it), so a traced arm compares the chain itself.
    func serves(_ model: DeepSeekV41Model) -> Bool {
        model.indexObserver == nil && model.profile == nil
            && model.expertActivation == .referenceFP8
    }

    /// One decode pass on the chain, or nil when it is left to MLX (nothing
    /// in `state` has moved then).
    func decode(
        model: DeepSeekV41Model, tokenID: Int, state: inout DeepSeekV41GenerationState,
        cancellationCheck: () throws -> Void,
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void
    ) throws -> DeepSeekV41Step? {
        let blocks = config.numberOfLayers
        let embedded = try model.source.embeddingRows([tokenID])
        guard serves(model), embedded.dtype == .bfloat16,
            embedded.shape == [1, config.hiddenSize]
        else {
            record {
                $0.fallbackPasses += 1
                $0.fallbackBlocks += blocks
            }
            return nil
        }
        let position = state.nextPosition
        try importIfNeeded(&state, model: model)
        guard let caches else { throw NativeMetalRuntimeError.wrap("the chain holds no caches") }

        var engramRows: [[[Int]]] = []
        if !config.engramLayerIDs.isEmpty {
            guard let indices = state.engramIndices else {
                throw DeepSeekV41Error.engram("this generation carries no Engram row-address source")
            }
            let hashed = try indices.rows(forTokens: [tokenID])
            guard hashed.count == 1, hashed[0].count == config.engramLayerIDs.count else {
                throw DeepSeekV41Error.engram("the row-address source returned the wrong shape")
            }
            engramRows = (0..<config.engramLayerIDs.count).map { [hashed[0][$0]] }
            try model.source.prefetchEngramRows(engramRows)
        }

        // The embedding in every stream, and the identity pre-mix.
        let rowBytes = config.hiddenSize * 2
        let embeddedBytes = embedded.asData(access: .copy).data
        embeddedBytes.withUnsafeBytes { raw in
            for stream in 0..<config.hyperConnectionMultiplicity {
                (scratch.streams[0].contents() + stream * rowBytes).copyMemory(
                    from: raw.baseAddress!, byteCount: rowBytes)
            }
        }
        let identity = scratch.feedForwardPre.contents().bindMemory(
            to: Float.self, capacity: config.hyperConnectionMultiplicity)
        for index in 0..<config.hyperConnectionMultiplicity { identity[index] = index == 0 ? 1 : 0 }

        var pass = Pass(
            position: position,
            windowRow: try DeepSeekV41WindowIndices.rows(
                windowSize: config.slidingWindow, sequenceLength: 1, startPosition: position)[0])
        model.trace?.beginPass(startPosition: position, tokenIDs: [tokenID])
        defer {
            // An error leaves buffers in flight: let them finish before any pin goes.
            for buffer in pass.committed { buffer.waitUntilCompleted() }
            pass.tail?.waitUntilCompleted()
            for bytes in pass.pins { bytes.release() }
        }
        for block in 0..<blocks {
            try cancellationCheck()
            let ordinal = config.engramLayerIDs.firstIndex(of: block)
            try autoreleasepool {
                try model.source.withBlock(block, outputDownSource: true) { weights in
                    try runBlock(
                        block, weights: weights, model: model, caches: caches, pass: &pass,
                        engramRows: ordinal.map { engramRows[$0][0] })
                }
            }
            onBlockCompleted(block + 1, blocks)
        }

        if let trace = model.trace { traceStream(trace, block: blocks, pass: pass) }
        // The head's contraction and norm, then MLX's streamed head.
        let finalNorm = try model.source.finalNormWeight()
        let segment = try Segment(self)
        try contract(
            segment.encoder, stream: scratch.streams[pass.stream],
            preMix: scratch.feedForwardPre, weight: finalNorm, output: slot(scratch.normalized))
        try commitAndWait(segment, pass: &pass)
        let headStarted = MonotonicClock.now()
        let normalized = MLXArray(
            UnsafeBufferPointer(
                start: scratch.normalized.contents().bindMemory(
                    to: UInt16.self, capacity: config.hiddenSize),
                count: config.hiddenSize),
            [1, config.hiddenSize]
        ).view(dtype: .bfloat16)
        let logits = try model.source.logits(normalized: normalized)
        guard logits.shape == [1, config.vocabularySize] else {
            throw DeepSeekV41Error.configuration("the head returned \(logits.shape)")
        }
        let values = logits.asType(.float32).asArray(Float.self)
        let headSeconds = MonotonicClock.seconds(since: headStarted)
        let greedy = try DeepSeekV41Model.greedyToken(in: values)
        model.trace?.endPass(greedyTokenID: greedy)

        exportState(&state, model: model, pass: pass)
        purgeWrapped()
        state.nextPosition = position + 1
        state.consumedTokenIDs.append(tokenID)
        record {
            $0.passes += 1
            $0.nativeBlocks += blocks
            $0.headSeconds += headSeconds
        }
        return DeepSeekV41Step(logits: values, greedyTokenID: greedy, completedBlocks: blocks)
    }

    private func purgeWrapped() {
        wrapped = wrapped.filter { $0.value.owner != nil }
    }

    // MARK: - The forward trace

    /// `count` values of `buffer`, bfloat16 or float32, widened to float32.
    private func values(_ buffer: MTLBuffer, _ count: Int, bf16: Bool) -> [Float] {
        bf16
            ? (0..<count).map {
                Float(bitPattern: UInt32(buffer.contents().load(
                    fromByteOffset: $0 * 2, as: UInt16.self)) << 16)
            }
            : (0..<count).map { buffer.contents().load(fromByteOffset: $0 * 4, as: Float.self) }
    }

    /// A buffer's values as an array of `shape` in the type the MLX path
    /// holds them in, for the trace.
    private func traced(_ buffer: MTLBuffer, _ shape: [Int], bf16: Bool) -> MLXArray {
        let array = MLXArray(values(buffer, shape.reduce(1, *), bf16: bf16), shape)
        return bf16 ? array.asType(.bfloat16) : array
    }

    /// The stream entering `block` and the collapse it is handed, once the
    /// previous block's tail has finished: what the MLX path records there.
    private func traceStream(_ trace: DeepSeekV41ForwardTrace, block: Int, pass: Pass) {
        pass.tail?.waitUntilCompleted()
        let m = config.hyperConnectionMultiplicity
        let stream = traced(scratch.streams[pass.stream], [1, m, config.hiddenSize], bf16: true)
        trace.recordStream(block: block, stream: stream[0])
        trace.recordStreamState(
            block: block, stream: stream, preMix: traced(scratch.feedForwardPre, [1, m], bf16: false))
    }

    // MARK: - A block

    private func runBlock(
        _ block: Int, weights: DeepSeekV41BlockWeights, model: DeepSeekV41Model,
        caches: Caches, pass: inout Pass, engramRows: [Int]?
    ) throws {
        let s = scratch
        let hyper = weights.hyper
        let geometry = model.hyperGeometry
        // When `wo_a`'s Block-FP8 weight is present, `wo_a` is read directly
        // from that and no bfloat16 copy is evaluated; when only an explicit
        // bfloat16 copy is supplied, MLX starts evaluating it now beside the
        // attention encoded below.
        if weights.attention.outputDownSource == nil,
            let outputDown = weights.attention.outputDown,
            !isBound(outputDown)
        {
            asyncEval(outputDown)
        }
        if let trace = model.trace { traceStream(trace, block: block, pass: pass) }
        // Engram's rows are read before any buffer is open: the read can fail.
        var engram: (weights: DeepSeekV41BlockWeights.Engram, queryWidth: Int)?
        if let engramRows {
            guard let engramWeights = weights.engram else {
                throw DeepSeekV41Error.engram("block \(block) has Engram rows and no weights")
            }
            engram = (engramWeights, try prepareEngram(engramWeights, rows: engramRows))
        }
        // A buffer committed ahead of a wait reads the block's weights, which
        // go when this scope ends: an error waits for it first.
        defer { for buffer in pass.committed { buffer.waitUntilCompleted() } }
        var segment = try Segment(self)
        try fault?(block, "block")
        var current = pass.stream
        if let engram, let engramRows {
            try encodeEngram(
                segment.encoder, engram.weights, rows: engramRows, queryWidth: engram.queryWidth,
                input: s.streams[current], output: s.streams[1 - current])
            current = 1 - current
        }
        try mixes(
            segment.encoder, stream: s.streams[current], function: hyper.attentionFunction,
            scale: hyper.attentionScale, base: hyper.attentionBase, pre: s.attentionPre,
            post: s.attentionPost, comb: s.attentionComb, geometry: geometry)
        try contract(
            segment.encoder, stream: s.streams[current], preMix: s.feedForwardPre,
            weight: hyper.attentionNorm, output: slot(s.attentionInput))
        try encodeAttention(
            &segment, block: block, weights: weights.attention, model: model, caches: caches,
            pass: &pass)
        try expand(
            segment.encoder, branch: s.attended, residual: s.streams[current],
            post: s.attentionPost, comb: s.attentionComb, output: s.streams[1 - current])
        current = 1 - current
        try mixes(
            segment.encoder, stream: s.streams[current], function: hyper.feedForwardFunction,
            scale: hyper.feedForwardScale, base: hyper.feedForwardBase,
            pre: s.feedForwardPre, post: s.feedForwardPost, comb: s.feedForwardComb,
            geometry: geometry)
        let input = routed.chainInput
        try contract(
            segment.encoder, stream: s.streams[current], preMix: s.attentionPre,
            weight: hyper.feedForwardNorm, output: slot(input))

        // The router's logits and scores.
        let d = config.hiddenSize
        let experts = try config.routedExpertCount(block: block)
        let perToken = try config.expertsPerToken(block: block)
        guard weights.gateWeight.shape == [experts, d] else {
            throw DeepSeekV41Error.experts("router: gate weight \(weights.gateWeight.shape)")
        }
        try matvecF32(
            segment.encoder, input: slot(input), inputType: "bfloat", weight: weights.gateWeight,
            output: slot(s.routerLogits))
        let bias = try bind(weights.gateBias)
        try dispatch(
            segment.encoder,
            DeepSeekV41NativeChainKernels.routerName(try Self.metalType(weights.gateBias)),
            [
                .buffer(s.routerLogits, 0), .buffer(bias.buffer, bias.offset),
                .buffer(s.routerScores, 0), .buffer(s.routerRanked, 0), .uint(UInt32(experts)),
                .float(DeepSeekV41Router.softplusThreshold),
            ], threads: (experts, 1, 1), group: Swift.min(256, experts))
        // The shared expert in a buffer of its own behind the router's: the
        // host takes the scores and starts the experts' reads while the GPU
        // runs it. It reads the block's weights, so it is done before the
        // block's scope ends.
        let routerDone = commitForWait(segment)
        let router = segment.buffer
        defer { router.waitUntilCompleted() }
        let shared = try Segment(self)
        var sharedCommitted = false
        defer { if sharedCommitted { shared.buffer.waitUntilCompleted() } }
        try encodeShared(shared.encoder, weights: weights, input: input)
        try fault?(block, "shared")
        shared.endEncoding()
        shared.buffer.commit()
        sharedCommitted = true
        let waited = try wait(for: segment, routerDone, pass: &pass)
        record { $0.blockWaitSeconds += waited }
        let trace = model.trace
        if let trace {
            let m = config.hyperConnectionMultiplicity
            if let engramRows {
                trace.recordEngram(
                    block: block, rows: [engramRows],
                    output: traced(s.streams[1 - pass.stream], [1, m, d], bf16: true))
            }
            let attended = traced(s.attended, [1, d], bf16: true)
            trace.recordAttention(block: block, output: attended[0])
            trace.recordAttentionBranch(block: block, output: attended)
        }

        if let probe {
            if engramRows == nil {
                probe(block, "input", values(s.streams[pass.stream], config.hyperConnectionMultiplicity * d, bf16: true))
            }
            probe(block, "attended", values(s.attended, d, bf16: true))
            probe(block, "feedForward", values(input, d, bf16: true))
            probe(block, "scores", values(s.routerScores, experts, bf16: false))
        }
        // The top-k on the host, as the MLX path takes it.
        let scores = UnsafeBufferPointer(
            start: s.routerScores.contents().bindMemory(to: Float.self, capacity: experts),
            count: experts)
        let ranked = UnsafeBufferPointer(
            start: s.routerRanked.contents().bindMemory(to: Float.self, capacity: experts),
            count: experts)
        guard scores.allSatisfy(\.isFinite), ranked.allSatisfy(\.isFinite) else {
            throw DeepSeekV41Error.experts("router: block \(block) produced a non-finite score")
        }
        let chosen = try DeepSeekV41Router.selectToken(
            scoreValues: scores, rankedValues: ranked, start: 0, expertCount: experts,
            expertsPerToken: perToken, normalizeSelectedWeights: config.normalizedTopK,
            routingScale: config.routingScale, token: 0)
        try weights.experts.prefetch(Array(Set(chosen.ids)).sorted())
        trace?.recordRouting(
            block: block,
            selection: DeepSeekV41Router.Selection(
                ids: [chosen.ids], weights: MLXArray(chosen.weights, [1, perToken]),
                weightValues: [chosen.weights], gathered: [chosen.gathered],
                denominators: [chosen.denominator],
                scores: MLXArray(Array(scores), [1, experts]),
                ranked: MLXArray(Array(ranked), [1, experts]),
                relativeMargins: [chosen.margin], boundaryGapULPs: [chosen.gap]))
        guard let source = weights.experts as? DeepSeekV41NativeExpertSource else {
            throw DeepSeekV41Error.experts("the chain needs a native expert source")
        }

        // The routed experts, their sum with the shared expert, the expand.
        guard let tail = runtime.queue.makeCommandBuffer() else {
            throw NativeMetalRuntimeError.commandBuffer("the chain's queue gave no buffer")
        }
        let takeStarted = MonotonicClock.now()
        defer {
            let seconds = MonotonicClock.seconds(since: takeStarted)
            record { $0.expertTakeSeconds += seconds }
        }
        guard
            let pins = try routed.encodeChainRouted(
                ids: chosen.ids, weights: chosen.weights, swiGLULimit: config.swiGLULimit,
                source: source, into: tail)
        else {
            throw DeepSeekV41Error.experts(
                "the chain's expert source cannot pin block \(block)'s experts at once")
        }
        pass.pins = pins
        let combine = try Segment(encoding: tail)
        try fault?(block, "tail")
        try dispatch(
            combine.encoder, "v41c_moe_combine",
            [
                .buffer(routed.chainRoutedSum, 0), .buffer(s.sharedOut, 0), .buffer(s.moeOut, 0),
                .uint(UInt32(d)),
            ], threads: (d, 1, 1), group: 256)
        try expand(
            combine.encoder, branch: s.moeOut, residual: s.streams[current],
            post: s.feedForwardPost, comb: s.feedForwardComb, output: s.streams[1 - current])
        combine.endEncoding()
        tail.commit()
        record { $0.commandBuffers += 1 }
        pass.tail = tail
        pass.stream = 1 - current
        if let trace {
            tail.waitUntilCompleted()
            let combined = traced(s.moeOut, [1, d], bf16: true)
            trace.recordFeedForward(block: block, output: combined[0])
            trace.recordFeedForwardBranch(block: block, output: combined)
        }
        if shared.buffer.status != .completed {
            record { $0.sharedLateWaits += 1 }
            shared.buffer.waitUntilCompleted()
        }
        guard shared.buffer.status == .completed else {
            throw NativeMetalRuntimeError.commandBuffer(
                "block \(block)'s shared expert ended \(shared.buffer.status.rawValue)")
        }
    }

    /// The shared expert, as `DeepSeekV41SharedExpert.forward` with the fused
    /// SwiGLU: bfloat16 products, the FP8 round trip, `w2` to bfloat16.
    private func encodeShared(
        _ encoder: MTLComputeCommandEncoder, weights: DeepSeekV41BlockWeights, input: MTLBuffer
    ) throws {
        let s = scratch
        let d = config.hiddenSize
        try actQuant(encoder, "bfloat", slot(input), slot(s.feedForwardRounded), count: d)
        try blockFP8Pair(
            encoder, weights.sharedGate, weights.sharedUp,
            input: slot(s.feedForwardRounded), firstOutput: slot(s.sharedGate),
            secondOutput: slot(s.sharedUp))
        let width = weights.sharedGate.outFeatures
        try dispatch(
            encoder, DeepSeekV41NativeChainKernels.swiGLUName,
            [
                .buffer(s.sharedGate, 0), .ints([1, Int32(width)]), .buffer(s.sharedUp, 0),
                .floats([1]), .float(config.swiGLULimit), .buffer(s.sharedActivation, 0),
            ], threads: (128, (width / 32 + 3) / 4, 1), group: 128)
        try blockFP8(
            encoder, weights.sharedDown, input: slot(s.sharedActivation),
            output: slot(s.sharedOut))
    }

    // MARK: - Attention

    private func encodeAttention(
        _ segment: inout Segment, block: Int, weights w: DeepSeekV41AttentionWeights,
        model: DeepSeekV41Model, caches: Caches, pass: inout Pass
    ) throws {
        let s = scratch
        let g = model.geometries[block]
        let table = model.tables[block]
        let p = pass.position
        let d = config.hiddenSize
        let hd = g.headDimension
        var e = segment.encoder

        try actQuant(e, "bfloat", slot(s.attentionInput), slot(s.rounded), count: d)
        try blockFP8Pair(
            e, w.queryDown, w.keyValue, input: slot(s.rounded), firstOutput: slot(s.queryRaw),
            secondOutput: slot(s.keyValueRaw))
        try rmsNorm(
            e, input: slot(s.queryRaw), inputType: "bfloat", weight: w.queryNorm,
            output: slot(s.queryLatent), count: g.queryLowRank, epsilon: g.normEpsilon)
        try actQuant(e, "bfloat", slot(s.queryLatent), slot(s.queryRounded), count: g.queryLowRank)
        try blockFP8(e, w.queryUp, input: slot(s.queryRounded), output: slot(s.queries))
        try rope(e, slot(s.queries), vectors: g.heads, width: hd, table: table, position: p)
        try rmsNorm(
            e, input: slot(s.keyValueRaw), inputType: "bfloat", weight: w.keyValueNorm,
            output: slot(s.keyValueNormed), count: hd, epsilon: g.normEpsilon)
        try rope(e, slot(s.keyValueNormed), vectors: 1, width: hd, table: table, position: p)
        let window = caches.windows[block]
        try packWindowRow(
            e, input: slot(s.keyValueNormed), output: slot(window.buffer),
            row: p % g.windowSize, headDimension: hd)

        var selection = [Int]()
        var selected = [Int]()
        if g.compressionRatio > 0 {
            let ratio = g.compressionRatio
            let compressedLength = (p + 1) / ratio
            if g.mode == .full {
                try encodeCompressor(
                    e, block: block, geometry: g, weights: w, table: table, caches: caches,
                    position: p)
                pass.publishedCompressed = block
                pass.publishedKeys = block
            }
            if g.mode == .full || g.mode == .reindex {
                if compressedLength <= g.indexTopK {
                    // Every reachable row, in order: the selection
                    // `DeepSeekV41Indexer.select` makes whatever the scores.
                    selection = Array(0..<compressedLength)
                } else {
                    selection = try scoreAndSelect(
                        &segment, block: block, geometry: g, weights: w, table: table,
                        caches: caches, pass: &pass, compressedLength: compressedLength)
                    e = segment.encoder
                }
                pass.selection = selection
                model.trace?.recordIndexSelection(
                    block: block,
                    indices: [selection.map { $0 < 0 ? -1 : config.slidingWindow + $0 }],
                    offset: config.slidingWindow,
                    candidateMask: g.isCandidateSource ? pass.candidateMask : nil)
            } else {
                guard let published = pass.selection else {
                    throw DeepSeekV41Error.configuration(
                        "block \(block) reuses a Top-K nobody published")
                }
                selection = published
            }
            selected = selection.filter { $0 >= 0 }
        }
        // Always unpack the packed FP8+E8M0 window ring into `s.keysAndValues`
        // (`windowSize * hd * 2` B), then gather + unpack any selected FP4+E4M3
        // compressed rows right behind it.
        try unpackWindow(
            e, input: slot(window.buffer), output: slot(s.keysAndValues),
            rows: g.windowSize, headDimension: hd)
        if !selected.isEmpty {
            let compressedLength = (p + 1) / g.compressionRatio
            guard let source = pass.publishedCompressed,
                let rows = caches.compressed[source],
                (caches.compressedCount[source] ?? 0) >= compressedLength
            else {
                throw DeepSeekV41Error.configuration(
                    "block \(block) needs \(compressedLength) compressed rows and nobody "
                        + "published them")
            }
            try dispatch(
                e, "v41c_gather_fp4_e4m3_16",
                [
                    .buffer(rows.buffer, 0), .buffer(s.keysAndValues, g.windowSize * hd * 2),
                    .ints(selected.map(Int32.init)), .uint(UInt32(hd)),
                    .uint(UInt32(selected.count)),
                ], threads: (hd, selected.count, 1), group: Swift.min(256, hd))
        }
        let keysAndValues = s.keysAndValues
        // The indices `decodeKeysAndValues` renumbers: the ring, then the
        // selected rows in ascending order after it.
        var indices = pass.windowRow
        var rank = 0
        for entry in selection {
            if entry < 0 {
                indices.append(-1)
            } else {
                indices.append(g.windowSize + rank)
                rank += 1
            }
        }
        var flat = [Int32]()
        var offsets: [Int32] = [0]
        var currentTile = -1
        for (position, index) in indices.enumerated() where index != -1 {
            if position / DeepSeekV41SparseAttention.tileWidth != currentTile {
                currentTile = position / DeepSeekV41SparseAttention.tileWidth
                if !flat.isEmpty { offsets.append(Int32(flat.count)) }
            }
            flat.append(Int32(index))
        }
        guard !flat.isEmpty else {
            throw DeepSeekV41Error.configuration("block \(block) attends to no row")
        }
        offsets.append(Int32(flat.count))
        let sinks = try Self.hostFloats(w.sink)
        let shape = DeepSeekV41NativeChainKernels.sparseShape(dimension: hd)
        try dispatch(
            e, DeepSeekV41NativeChainKernels.sparseName(shape.group, shape.slots),
            [
                .buffer(s.queries, 0), .ints([Int32(g.heads), Int32(hd)]),
                .buffer(keysAndValues, 0), .floats(sinks), .ints(flat), .ints(offsets),
                .int(Int32(offsets.count - 1)), .float(g.softmaxScale),
                .buffer(s.attentionOut, 0),
            ], threads: (shape.group, g.heads, 1), group: shape.group)
        let count = g.heads * hd
        try dispatch(
            e, "v41c_cast_f32_bf16",
            [.buffer(s.attentionOut, 0), .buffer(s.attentionBF16, 0), .uint(UInt32(count))],
            threads: (count, 1, 1), group: 256)
        try rope(
            e, slot(s.attentionBF16), vectors: g.heads, width: hd, table: table, position: p,
            inverse: true)
        try actQuant(e, "bfloat", slot(s.attentionBF16), slot(s.groupedRounded), count: count)
        let groups = g.outputGroups
        let rows: Int
        if let source = w.outputDownSource {
            rows = w.outputDown?.shape[0] ?? (groups * g.outputLowRank)
            try groupedBlockFP8(
                e, source, rows: rows, groups: groups, count: count,
                output: slot(s.latent))
        } else {
            guard let explicit = w.outputDown else {
                throw DeepSeekV41Error.configuration(
                    "block \(block) attention weights carry neither outputDown nor outputDownSource"
                )
            }
            guard explicit.shape.count == 2 else {
                throw DeepSeekV41Error.configuration(
                    "block \(block) outputDown must be 2-D, got \(explicit.shape)")
            }
            rows = explicit.shape[0]
            let rankRows = rows / groups
            if !isBound(explicit) {
                // Commit what is encoded, then take the copy once MLX has it.
                segment.endEncoding()
                segment.buffer.commit()
                pass.committed.append(segment.buffer)
                let started = MonotonicClock.now()
                _ = try bind(explicit)
                let seconds = MonotonicClock.seconds(since: started)
                record {
                    $0.outputDownWaits += 1
                    $0.outputDownWaitSeconds += seconds
                }
                segment = try Segment(self)
                e = segment.encoder
            }
            let outputDown = try bind(explicit)
            try dispatch(
                e, DeepSeekV41NativeChainKernels.groupedName(try Self.metalType(explicit)),
                [
                    .buffer(s.groupedRounded, 0),
                    .ints([1, Int32(groups), Int32(count / groups)]),
                    .buffer(outputDown.buffer, outputDown.offset),
                    .ints([Int32(explicit.shape[0]), Int32(explicit.shape[1])]),
                    .int(Int32(rankRows)), .buffer(s.latent, 0),
                ], threads: (128, (rows + 7) / 8, 1), group: 128)
        }
        try actQuant(
            e, "bfloat", slot(s.latent), slot(s.latentRounded), count: rows)
        try blockFP8(e, w.outputUp, input: slot(s.latentRounded), output: slot(s.attended))
    }

    /// `wo_a`'s grouped product read from its Block-FP8 weight: MLX's grouped
    /// body over the codes and expanded scales, each weight decoded to the
    /// bfloat16 value MLX's copy holds, so the product writes the copy's bits.
    /// `rows` is the grouped latent width (`outputGroups * outputLowRank`), and
    /// `count` the grouped input's width, `groups` times a row of `wo_a`.
    private func groupedBlockFP8(
        _ e: MTLComputeCommandEncoder, _ weights: BlockFP8Weights, rows: Int, groups: Int,
        count: Int, output: Slot
    ) throws {
        let columns = weights.inFeatures
        guard groups > 0, weights.outFeatures == rows, columns * groups == count,
            rows % groups == 0, columns % BlockFP8Weights.mlxGroupSize == 0
        else {
            throw NativeMetalRuntimeError.wrap(
                "wo_a's Block-FP8 weight is \(weights.outFeatures) x \(columns); the grouped "
                    + "product takes \(rows) rows in \(groups) groups of "
                    + "\(count / Swift.max(1, groups)) columns")
        }
        let codes = try bind(weights.packed)
        let scales = try bind(weights.expandedScales)
        try dispatch(
            e, DeepSeekV41NativeChainKernels.groupedBlockFP8Name,
            [
                .buffer(scratch.groupedRounded, 0), .ints([1, Int32(groups), Int32(columns)]),
                .buffer(codes.buffer, codes.offset), .buffer(scales.buffer, scales.offset),
                .ints([Int32(rows), Int32(columns)]), .int(Int32(rows / groups)),
                .buffer(output.buffer, output.offset),
            ], threads: (128, (rows + 7) / 8, 1), group: 128)
        record { $0.outputDownBlockFP8 += 1 }
    }

    /// A KV source's compressor step, and when it completes a group, the
    /// index key and the compressed row it appends.
    private func encodeCompressor(
        _ e: MTLComputeCommandEncoder, block: Int, geometry g: DeepSeekV41AttentionGeometry,
        weights w: DeepSeekV41AttentionWeights, table: DeepSeekV41RotaryTable, caches: Caches,
        position p: Int
    ) throws {
        let s = scratch
        let hd = g.headDimension
        let ratio = g.compressionRatio
        guard let keyValue = w.compressorKeyValue, let norm = w.compressorNorm,
            let keyWeight = w.indexerKey, let keyNorm = w.indexerKeyNorm,
            let rows = caches.compressed[block], let keys = caches.indexKeys[block]
        else {
            throw DeepSeekV41Error.configuration("block \(block) is a KV source with no compressor")
        }
        try matvecF32(
            e, input: slot(s.attentionInput), inputType: "bfloat", weight: keyValue,
            output: slot(s.compressorValues))
        let produced: Bool
        if ratio == 1 {
            try rmsNorm(
                e, input: slot(s.compressorValues), inputType: "float", weight: norm,
                output: slot(s.compressorLatent), count: hd, epsilon: g.normEpsilon)
            produced = true
        } else {
            guard let gate = w.compressorGate, let state = caches.compressorState[block] else {
                throw DeepSeekV41Error.configuration("block \(block)'s compressor has no gate")
            }
            try matvecF32(
                e, input: slot(s.attentionInput), inputType: "bfloat", weight: gate,
                output: slot(s.compressorScores))
            produced = (p + 1) % ratio == 0
            try dispatch(
                e, DeepSeekV41NativeChainKernels.compressorName(),
                [
                    .buffer(s.compressorValues, 0), .buffer(s.compressorScores, 0),
                    .buffer(state.buffer, 0), .buffer(state.buffer, ratio * hd * 4),
                    .buffer(s.compressorPooled, 0), .uint(UInt32(hd)), .uint(UInt32(ratio)),
                    .uint(UInt32(p % ratio)), .uint(produced ? 1 : 0),
                ], threads: (hd, 1, 1), group: Swift.min(256, hd))
            if produced {
                try rmsNorm(
                    e, input: slot(s.compressorPooled), inputType: "bfloat", weight: norm,
                    output: slot(s.compressorLatent), count: hd, epsilon: g.normEpsilon)
            }
        }
        guard produced else { return }
        let latentPosition = p + 1 - ratio
        let id = g.indexHeadDimension
        let keyRow = caches.indexKeyCount[block] ?? 0
        let row = caches.compressedCount[block] ?? 0
        let compressedRowBytes = DeepSeekV41PackedKV.compressedRowBytes(headDimension: hd)
        let indexKeyRowBytes = DeepSeekV41PackedKV.indexKeyRowBytes(indexHeadDimension: id)
        guard (row + 1) * compressedRowBytes <= rows.length,
            (keyRow + 1) * indexKeyRowBytes <= keys.length
        else {
            throw DeepSeekV41Error.configuration("block \(block)'s compressed rows are full")
        }
        // The index key, from the latent before its rotation, packed directly.
        try matvecF32(
            e, input: slot(s.compressorLatent), inputType: "bfloat", weight: keyWeight,
            output: slot(s.indexKeyF32))
        try rmsNorm(
            e, input: slot(s.indexKeyF32), inputType: "float", weight: keyNorm,
            output: slot(s.indexKey), count: id, epsilon: g.normEpsilon)
        try rope(e, slot(s.indexKey), vectors: 1, width: id, table: table, position: latentPosition)
        try packIndexKeyRow(
            e, input: slot(s.indexKey), output: slot(keys.buffer), row: keyRow,
            indexHeadDimension: id)
        caches.indexKeyCount[block] = keyRow + 1
        // The compressed row, rotated and packed directly.
        try rope(
            e, slot(s.compressorLatent), vectors: 1, width: hd, table: table,
            position: latentPosition)
        try packCompressedRow(
            e, input: slot(s.compressorLatent), output: slot(rows.buffer), row: row,
            headDimension: hd)
        caches.compressedCount[block] = row + 1
    }

    /// A selecting block past `index_topk`: the scores on the GPU, a wait,
    /// and the reference's top-k on the host.
    private func scoreAndSelect(
        _ segment: inout Segment, block: Int, geometry g: DeepSeekV41AttentionGeometry,
        weights w: DeepSeekV41AttentionWeights, table: DeepSeekV41RotaryTable, caches: Caches,
        pass: inout Pass, compressedLength n: Int
    ) throws -> [Int] {
        let s = scratch
        guard let queryUp = w.indexerQueryUp, let projection = w.indexerWeights,
            let owner = pass.publishedKeys, let keys = caches.indexKeys[owner],
            (caches.indexKeyCount[owner] ?? 0) >= n, (n + 1) * 4 <= caches.indexScores.length
        else {
            throw DeepSeekV41Error.configuration(
                "block \(block) needs \(n) index keys and nobody published them")
        }
        let e = segment.encoder
        let heads = g.indexHeads
        let id = g.indexHeadDimension
        try blockFP8(e, queryUp, input: slot(s.queryRounded), output: slot(s.indexQueries))
        try rope(e, slot(s.indexQueries), vectors: heads, width: id, table: table, position: pass.position)
        try fp4(e, compressed: false, slot(s.indexQueries), slot(s.indexQueriesRounded), count: heads * id)
        try matvecF32(
            e, input: slot(s.attentionInput), inputType: "bfloat", weight: projection,
            output: slot(s.indexHeadLogits))
        let scale =
            Float(1 / Foundation.sqrt(Double(id))) * Float(1 / Foundation.sqrt(Double(heads)))
        try dispatch(
            e, DeepSeekV41NativeChainKernels.indexScoresName(),
            [
                .buffer(s.indexQueriesRounded, 0), .buffer(keys.buffer, 0),
                .buffer(s.indexHeadLogits, 0), .buffer(caches.indexScores.buffer, 0),
                .uint(UInt32(heads)), .uint(UInt32(id)), .uint(UInt32(n)), .float(scale),
            ], threads: (n, 1, 1), group: 32, threadgroups: true)
        let started = MonotonicClock.now()
        try commitAndWait(segment, pass: &pass)
        let values = caches.indexScores.pointer.bindMemory(to: Float.self, capacity: n)
        let rows = [Array(UnsafeBufferPointer(start: values, count: n))]
        let reachable = [n]
        var mask: [[Bool]]?
        if g.isCandidateSource {
            pass.candidateMask = try DeepSeekV41Indexer.candidateBlocks(
                scoreRows: rows, reachableCounts: reachable, topKBlocks: g.candidateTopKBlocks,
                blockSize: g.candidateBlockSize)
        } else if g.usesCandidates {
            guard let published = pass.candidateMask else {
                throw DeepSeekV41Error.configuration(
                    "block \(block) is after the candidate source and no pool was published")
            }
            mask = published
        }
        let masked = try DeepSeekV41Indexer.validatedMasked(rows, by: mask)
        let chosen = try DeepSeekV41Indexer.select(
            scoreRows: masked, reachableCounts: reachable, candidateMask: nil,
            topK: Swift.min(g.indexTopK, n), offset: 0)[0]
        let seconds = MonotonicClock.seconds(since: started)
        record {
            $0.indexWaits += 1
            $0.indexWaitSeconds += seconds
        }
        segment = try Segment(self)
        return chosen
    }

    // MARK: - Engram

    /// Reads Engram's rows into scratch and forms the gate's weight product
    /// on the host; returns the product's width.
    private func prepareEngram(
        _ engram: DeepSeekV41BlockWeights.Engram, rows: [Int]
    ) throws -> Int {
        let s = scratch
        let m = config.hyperConnectionMultiplicity
        let d = config.hiddenSize
        let headDimension = config.engramHeadDimension
        let fetched = try engram.rowProvider.rows(rows)
        let count = rows.count * headDimension
        guard fetched.values.dtype == .uint8, fetched.scales.dtype == .uint8,
            fetched.values.size == count, fetched.scales.size == count / 32,
            count <= s.engramCodes.length, engram.keyValue.inFeatures == count,
            engram.keyValue.outFeatures == (m + 1) * d
        else {
            throw DeepSeekV41Error.engram("the chain cannot take these Engram rows")
        }
        for (array, buffer) in [(fetched.values, s.engramCodes), (fetched.scales, s.engramScales)] {
            let data = array.asData(access: .copy).data
            data.withUnsafeBytes {
                buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
        }
        let query = try Self.hostFloats(engram.queryWeight)
        let key = try Self.hostFloats(engram.keyWeight)
        guard query.count == key.count, query.count == d || query.count == m * d else {
            throw DeepSeekV41Error.engram("the chain cannot take Engram weights of these shapes")
        }
        let product = scratch.engramWeight.contents().bindMemory(to: Float.self, capacity: m * d)
        for index in 0..<query.count { product[index] = query[index] * key[index] }
        return query.count
    }

    /// Engram on every stream, from the rows ``prepareEngram(_:rows:)`` read.
    private func encodeEngram(
        _ e: MTLComputeCommandEncoder, _ engram: DeepSeekV41BlockWeights.Engram, rows: [Int],
        queryWidth: Int, input: MTLBuffer, output: MTLBuffer
    ) throws {
        let s = scratch
        let m = config.hyperConnectionMultiplicity
        let d = config.hiddenSize
        let count = rows.count * config.engramHeadDimension
        try dispatch(
            e, "v41c_engram_dequant",
            [
                .buffer(s.engramCodes, 0), .buffer(s.engramScales, 0),
                .buffer(s.engramActivation, 0), .uint(UInt32(count)),
            ], threads: (count, 1, 1), group: 256)
        try actQuant(e, "float", slot(s.engramActivation), slot(s.engramRounded), count: count)
        try blockFP8(
            e, engram.keyValue, input: slot(s.engramRounded), output: slot(s.engramKeyValue),
            inputElement: .float32, outputElement: .float32)
        let width = (m + 1) * d
        try dispatch(
            e, "v41c_cast_f32_bf16",
            [.buffer(s.engramKeyValue, 0), .buffer(s.engramKeyValueBF16, 0), .uint(UInt32(width))],
            threads: (width, 1, 1), group: 256)
        try dispatch(
            e, DeepSeekV41NativeChainKernels.engramGateName("float"),
            [
                .buffer(input, 0), .buffer(s.engramKeyValueBF16, 0), .buffer(s.engramWeight, 0),
                .buffer(output, 0), .uint(UInt32(d)), .uint(UInt32(queryWidth == d ? 0 : d)),
                .float(config.rmsNormEpsilon), .float(Float(1.0 / Double(d))),
                .float(Float(1.0 / Double(d).squareRoot())), .uint(UInt32(m * d)),
            ], threads: (m, 1, 1), group: DeepSeekV41NativeChainKernels.reductionThreads,
            threadgroups: true)
    }

    // MARK: - The state

    /// Copies `state`'s packed caches in unless it still holds the chain's views.
    private func importIfNeeded(_ state: inout DeepSeekV41GenerationState, model: DeepSeekV41Model) throws {
        if let caches, caches.positionLimit == state.positionLimit,
            caches.exportedWindows.count == state.caches.count,
            zip(caches.exportedWindows, state.caches).allSatisfy({ $0.0 === $0.1.packedWindow })
        {
            return
        }
        let windowRowBytes = DeepSeekV41PackedKV.windowRowBytes(
            headDimension: config.attentionHeadDimension)
        let compressedRowBytes = DeepSeekV41PackedKV.compressedRowBytes(
            headDimension: config.attentionHeadDimension)
        let indexKeyRowBytes = DeepSeekV41PackedKV.indexKeyRowBytes(
            indexHeadDimension: config.indexHeadDimension)
        let made = try Caches(
            chain: self, geometries: model.geometries, positionLimit: state.positionLimit)
        for (block, cache) in state.caches.enumerated() {
            guard cache.packedWindow.dtype == .uint8,
                cache.packedWindow.shape == [config.slidingWindow, windowRowBytes]
            else {
                throw NativeMetalRuntimeError.wrap(
                    "block \(block)'s packed window is \(cache.packedWindow.shape) "
                        + "\(cache.packedWindow.dtype)")
            }
            try made.windows[block].copy(from: cache.packedWindow)
            if let rows = made.compressed[block] {
                if let held = cache.compressedRows, held.count > 0 {
                    var rowOffset = 0
                    for chunk in held.blocks where chunk.shape[0] > 0 {
                        guard chunk.ndim == 2, chunk.dtype == .uint8,
                            chunk.shape[1] == compressedRowBytes
                        else {
                            throw NativeMetalRuntimeError.wrap(
                                "block \(block)'s compressed chunk is \(chunk.shape) \(chunk.dtype)")
                        }
                        try rows.copy(from: chunk, offset: rowOffset * compressedRowBytes)
                        rowOffset += chunk.shape[0]
                    }
                    made.compressedCount[block] = held.count
                }
                if let keys = cache.indexKeyRows, keys.count > 0 {
                    let keyStorage = made.indexKeys[block]!
                    var rowOffset = 0
                    for chunk in keys.blocks where chunk.shape[0] > 0 {
                        guard chunk.ndim == 2, chunk.dtype == .uint8,
                            chunk.shape[1] == indexKeyRowBytes
                        else {
                            throw NativeMetalRuntimeError.wrap(
                                "block \(block)'s index key chunk is \(chunk.shape) \(chunk.dtype)")
                        }
                        try keyStorage.copy(from: chunk, offset: rowOffset * indexKeyRowBytes)
                        rowOffset += chunk.shape[0]
                    }
                    made.indexKeyCount[block] = keys.count
                }
            }
            if let storage = made.compressorState[block] {
                guard let state = cache.compressorState else {
                    throw NativeMetalRuntimeError.wrap("block \(block) has no compressor state")
                }
                let width = model.geometries[block].compressionRatio * config.attentionHeadDimension
                guard state.values.size == width, state.scores.size == width else {
                    throw NativeMetalRuntimeError.wrap(
                        "block \(block)'s compressor state is \(state.values.shape)")
                }
                try storage.copy(from: state.values.asType(.float32))
                try storage.copy(from: state.scores.asType(.float32), offset: width * 4)
            }
        }
        caches = made
        record { $0.imports += 1 }
    }

    /// Gives `state` zero-copy packed MLX views of the chain's caches.
    private func exportState(
        _ state: inout DeepSeekV41GenerationState, model: DeepSeekV41Model, pass: Pass
    ) {
        guard let caches else { return }
        let hd = config.attentionHeadDimension
        let windowRowBytes = DeepSeekV41PackedKV.windowRowBytes(headDimension: hd)
        let compressedRowBytes = DeepSeekV41PackedKV.compressedRowBytes(headDimension: hd)
        let indexKeyRowBytes = DeepSeekV41PackedKV.indexKeyRowBytes(
            indexHeadDimension: config.indexHeadDimension)
        var windows = [MLXArray]()
        for block in state.caches.indices {
            let window = caches.windows[block].view(
                [config.slidingWindow, windowRowBytes], dtype: .uint8)
            windows.append(window)
            state.caches[block].packedWindow = window
            if let rows = caches.compressed[block] {
                let count = caches.compressedCount[block] ?? 0
                state.caches[block].compressedRows =
                    count > 0
                    ? DeepSeekV41CompressedRows(
                        rows.view([count, compressedRowBytes], dtype: .uint8)) : nil
                let keyCount = caches.indexKeyCount[block] ?? 0
                state.caches[block].indexKeyRows =
                    keyCount > 0
                    ? DeepSeekV41CompressedRows(
                        caches.indexKeys[block]!.view([keyCount, indexKeyRowBytes], dtype: .uint8))
                    : nil
            }
            if let storage = caches.compressorState[block] {
                let ratio = model.geometries[block].compressionRatio
                let both = storage.view([2, ratio, hd], dtype: .float32)
                state.caches[block].compressorState = DeepSeekV41Compressor.State(
                    values: both[0], scores: both[1])
            }
        }
        caches.exportedWindows = windows
        // What the MLX path leaves in the shared runtime after a pass.
        let shared = state.shared
        if let source = pass.publishedCompressed {
            shared.publishedCompressed = state.caches[source].compressedRows
        }
        if let owner = pass.publishedKeys {
            shared.publishedIndexKeys = state.caches[owner].indexKeyRows
        }
        if let selection = pass.selection {
            shared.topKIndices = [selection.map { $0 < 0 ? -1 : config.slidingWindow + $0 }]
        }
        if let mask = pass.candidateMask { shared.candidateMask = mask }
    }

    /// The line a run's record carries.
    public func recordLine() -> String {
        let s = stats
        let passes = Double(Swift.max(1, s.passes))
        let perPass = s.passes > 0 ? Double(s.hostWaits) / Double(s.passes) : 0
        return "V4.1 native chain: \(s.passes) passes, \(s.fallbackPasses) left to MLX, "
            + "\(s.nativeBlocks) blocks chained, fallback \(s.fallbackBlocks), "
            + String(format: "%.2f", perPass) + " host waits a pass (\(s.hostWaits)), "
            + "\(s.indexWaits) index waits "
            + String(format: "%.4f", s.indexWaitSeconds) + " s, a pass "
            + String(format: "%.4f", s.blockWaitSeconds / passes) + " s in block waits, "
            + String(format: "%.4f", s.expertTakeSeconds / passes) + " s taking experts, "
            + String(format: "%.4f", s.headSeconds / passes) + " s in the head, "
            + "\(s.commandBuffers) command buffers, \(s.imports) state imports, "
            + "\(s.wraps) wraps " + String(format: "%.4f", s.wrapSeconds / passes)
            + " s a pass (" + String(format: "%.4f", s.evalSeconds / passes)
            + " s evaluating), \(s.sharedLateWaits) late shared experts, "
            + "\(s.outputDownWaits) wo_a waits "
            + String(format: "%.4f", s.outputDownWaitSeconds / passes) + " s a pass, "
            + "\(s.outputDownBlockFP8) wo_a read from Block-FP8"
    }
}

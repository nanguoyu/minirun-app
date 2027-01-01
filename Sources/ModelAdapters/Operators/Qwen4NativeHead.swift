import Foundation
import MLX
import MLXBridge
import Metal
import StorageCore

/// Thread-safe host-readable view of one step's native head logits
/// (`[rows, vocabulary]` in BF16 or FP32), backed by one of
/// ``Qwen4NativeHead``'s ping-pong Metal buffers until either read or detached
/// before that slot is reused.
final class Qwen4NativeLogitsBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var mtlBuffer: MTLBuffer?
    private var ownedBytes: Data?
    private var materializeRow: ((Int) -> [Float])?
    private var cachedRows: [Int: [Float]]?
    let rows: Int
    let vocabularySize: Int
    let activationBytes: Int

    init(buffer: MTLBuffer, rows: Int, vocabularySize: Int, activationBytes: Int) {
        self.mtlBuffer = buffer
        self.rows = rows
        self.vocabularySize = vocabularySize
        self.activationBytes = activationBytes
    }

    /// Lazy-materialization backing for `writeLogits: false` greedy runs:
    /// avoids writing `rows * V * activationBytes` logits to DRAM on every step
    /// while still producing exact bit-identical logits on demand (e.g. once at
    /// turn end for `summary.logitsDigest`).
    init(
        rows: Int, vocabularySize: Int, activationBytes: Int,
        materializeRow: @escaping (Int) -> [Float]
    ) {
        self.rows = rows
        self.vocabularySize = vocabularySize
        self.activationBytes = activationBytes
        self.materializeRow = materializeRow
    }

    /// Copies the live slice out of the shared Metal buffer so the head can
    /// reuse that slot on a subsequent step without overwriting unread logits.
    func detach() {
        lock.lock()
        defer { lock.unlock() }
        guard ownedBytes == nil, let buffer = mtlBuffer else { return }
        let byteCount = rows * vocabularySize * activationBytes
        ownedBytes = Data(bytes: buffer.contents(), count: byteCount)
        mtlBuffer = nil
    }

    /// Widens row `index` (`0 ..< rows`) to `[Float]` on the host.
    func row(_ index: Int) -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        precondition(index >= 0 && index < rows, "row \(index) out of range 0..<\(rows)")
        let count = vocabularySize
        let rowByteOffset = index * count * activationBytes
        if let owned = ownedBytes {
            return owned.withUnsafeBytes { raw in
                Self.widen(raw.baseAddress! + rowByteOffset, count: count, activationBytes: activationBytes)
            }
        }
        if let buffer = mtlBuffer {
            return Self.widen(buffer.contents() + rowByteOffset, count: count, activationBytes: activationBytes)
        }
        if let cached = cachedRows?[index] {
            return cached
        }
        if let materializeRow {
            let values = materializeRow(index)
            var map = cachedRows ?? [:]
            map[index] = values
            cachedRows = map
            if map.count == rows { self.materializeRow = nil }
            return values
        }
        return []
    }

    /// Widens all `rows` rows to `[[Float]]` on the host.
    func allRows() -> [[Float]] {
        lock.lock()
        defer { lock.unlock() }
        let count = vocabularySize
        if let owned = ownedBytes {
            return owned.withUnsafeBytes { raw in
                (0..<rows).map { index in
                    Self.widen(
                        raw.baseAddress! + index * count * activationBytes, count: count,
                        activationBytes: activationBytes)
                }
            }
        }
        if let buffer = mtlBuffer {
            let base = buffer.contents()
            return (0..<rows).map { index in
                Self.widen(
                    base + index * count * activationBytes, count: count,
                    activationBytes: activationBytes)
            }
        }
        if let materializeRow {
            var map = cachedRows ?? [:]
            let result = (0..<rows).map { index -> [Float] in
                if let cached = map[index] { return cached }
                let values = materializeRow(index)
                map[index] = values
                return values
            }
            cachedRows = map
            self.materializeRow = nil
            return result
        }
        if let cachedRows {
            return (0..<rows).map { cachedRows[$0] ?? [] }
        }
        return []
    }

    private static func widen(
        _ pointer: UnsafeRawPointer, count: Int, activationBytes: Int
    ) -> [Float] {
        if activationBytes == 4 {
            let src = pointer.bindMemory(to: Float.self, capacity: count)
            return Array(UnsafeBufferPointer(start: src, count: count))
        }
        let src = pointer.bindMemory(to: UInt16.self, capacity: count)
        return [Float](unsafeUninitializedCapacity: count) { dst, initialized in
            for i in 0..<count {
                dst[i] = Float(bitPattern: UInt32(src[i]) << 16)
            }
            initialized = count
        }
    }
}

/// Fused native Metal `finalMixer` + pinned quantized `lm_head` + GPU greedy
/// `argmax` (with non-finite check) for `1 ..< 5` rows on
/// ``Qwen4NativeLayer/Kernels``'s command queue.
///
/// Runs all five dispatches (`q4nh_stream_norms`, `q4nh_mixer_down`,
/// `q4nh_mixer_up`, `q4nh_lm_head`, `q4nh_argmax_final`) in one Metal command
/// buffer directly after the native decoder layers, eliminating the MLX graph
/// build and cross-queue sync at the end of a decode or verify pass.
///
/// Weights (`finalMixer` and `pinnedHead`) are bound zero-copy through
/// ``Qwen4NativeLayer/WeightBinder``. Two reusable logits buffers ping-pong
/// across consecutive steps so lazy host readers (e.g. final logits digest)
/// incur zero copies in steady state while never seeing overwritten data even
/// if a caller holds arbitrarily many steps.
public final class Qwen4NativeHead {
    public static let maximumRows = Qwen4NativeHeadKernels.maximumRows
    public static let defaultRows = Qwen4NativeLayerRowsKernels.defaultRows
    public static let copyAllowanceBytes = 64 << 10
    public static let defaultSimdgroups = 4
    static let defaultMaxG = 2
    /// Maximum sorted token IDs accepted by the indirect-indexed compact draft
    /// head (`32,768` base + up to `4,096` prompt/seen tokens = `144 KiB`).
    public static let maxCompactDraftTokens = 36_864

    /// `Q4NHParams` of ``Qwen4NativeHeadKernels``, field for field.
    struct Parameters {
        var D: Int32
        var S: Int32
        var L: Int32
        var V: Int32
        var activeV: Int32
        var normMode: Int32
        var eps: Float
        var numTGs: Int32
    }

    public struct Result {
        public let greedy: [Int]
        let logitsBuffer: Qwen4NativeLogitsBuffer
        public let timing: Qwen4NativeLayer.Timing
    }

    public struct MarginResult {
        public let id: Int
        public let margin: Float
        public let timing: Qwen4NativeLayer.Timing
    }

    private struct WeakLogitsOwner {
        weak var value: Qwen4NativeLogitsBuffer?
    }

    private struct BoundMatrix {
        let packed: Qwen4NativeLayer.Ref
        let scales: Qwen4NativeLayer.Ref
        let biases: Qwen4NativeLayer.Ref
        let outFeatures: Int
        let inFeatures: Int
        let bits: Int
        let groupSize: Int
        let fast: Bool
        let bytes: Int
    }

    let kernels: Qwen4NativeLayer.Kernels
    private let library: MTLLibrary
    let pipelineCache: Qwen4NativePipelineCache
    private let binder: Qwen4NativeLayer.WeightBinder

    private let normWeight: Qwen4NativeLayer.Ref
    private let mixerDown: BoundMatrix
    private let mixerUp: BoundMatrix
    private let lmHead: BoundMatrix

    public let streams: Int
    public let hidden: Int
    public let lowRank: Int
    public let vocabularySize: Int
    public let allocatesLogits: Bool
    private var maxRows: Int
    private let normMode: Int32
    private let eps: Float
    private let normTG: Int
    private let lmHeadSimdgroups: Int
    private let lmHeadMaxG: Int
    private let numTGs: Int

    // Reusable workspace buffers (sized for `maxRows`, grown to `Self.maximumRows` on demand).
    private var streamsStaging: MTLBuffer
    private var normed: MTLBuffer
    private var low: MTLBuffer
    private var mixed: MTLBuffer
    private var partialVal: MTLBuffer
    private var partialIdx: MTLBuffer
    private let partialTop2Val: MTLBuffer?
    private var outTokenID: MTLBuffer
    private let outMargin: MTLBuffer?
    private var outNonFinite: MTLBuffer
    private var logitsSlots: [MTLBuffer]
    private let draftTokenIDsBuf: MTLBuffer?
    private var uploadedDraftVersion: UInt64 = 0
    private var uploadedDraftCount: Int = 0
    private var slotOwners: [WeakLogitsOwner] = [WeakLogitsOwner(), WeakLogitsOwner()]
    private var lastSlot = 1
    private let materializeLock = NSLock()

    private let streamNormsPipeline: MTLComputePipelineState
    private let argmaxFinalPipeline: MTLComputePipelineState?
    private let argmaxMarginFinalPipeline: MTLComputePipelineState?
    private var rowPipelines: [String: MTLComputePipelineState] = [:]
    private var precompiledMaxRows = 1
    private var registeredResidencyBuffers: [MTLBuffer] = []

    /// Bytes of the weights bound without a copy and bytes copied (small
    /// sub-page tensors only; `pinnedHead` is always zero-copy).
    public var boundWeightBytes: Int { binder.boundBytes }
    public var copiedWeightBytes: Int { binder.copiedBytes }
    /// Bytes copied specifically for `lm_head` (always 0 for page-aligned `pinnedHead`).
    public let headCopiedWeightBytes: Int
    /// Bytes of all Metal workspace and logits buffers plus copied weights.
    public private(set) var allocatedBytes: Int

    /// Supported affine bit widths and group sizes for ``Qwen4NativeHead``.
    public static func supports(finalMixer: Qwen4GatedResidual.Weights, head: AffineWeights) -> Bool {
        guard case .none = finalMixer.inject else { return false }
        guard finalMixer.streams >= 1, finalMixer.streams <= 8,
            finalMixer.hidden > 0, finalMixer.lowRank > 0
        else { return false }
        guard head.experts == nil, head.outFeatures > 0, head.inFeatures == finalMixer.hidden else {
            return false
        }
        guard finalMixer.normWeight.dtype == .bfloat16 else { return false }
        for matrix in [finalMixer.down, finalMixer.up, head] {
            guard [3, 4, 5, 6, 8].contains(matrix.bits),
                [32, 64, 128].contains(matrix.groupSize),
                matrix.inFeatures % matrix.groupSize == 0,
                (matrix.inFeatures * matrix.bits) % 32 == 0,
                matrix.scales.dtype == .bfloat16,
                matrix.biases.dtype == .bfloat16
            else { return false }
        }
        return true
    }

    /// Exact Metal buffer bytes a head allocates for `vocabularySize`,
    /// `hidden`, `streams`, `lowRank` and `maximumRows`, plus
    /// ``copyAllowanceBytes`` for any sub-page tensors.
    ///
    /// When `allocatesLogits` is `false` (margin-only MTP head), the two
    /// ping-pong logits buffers are omitted and the top-2 partial/margin
    /// buffers are priced instead.
    public static func budgetBytes(
        vocabularySize: Int, hidden: Int, streams: Int, lowRank: Int,
        maximumRows: Int = defaultRows, activationBytes: Int = 2,
        simdgroups: Int = defaultSimdgroups,
        allocatesLogits: Bool = true
    ) -> Int {
        workspaceBytes(
            vocabularySize: vocabularySize, hidden: hidden, streams: streams, lowRank: lowRank,
            maximumRows: maximumRows, activationBytes: activationBytes, simdgroups: simdgroups,
            allocatesLogits: allocatesLogits)
            + copyAllowanceBytes
    }

    static func workspaceBytes(
        vocabularySize: Int, hidden: Int, streams: Int, lowRank: Int,
        maximumRows: Int = defaultRows, activationBytes: Int = 2,
        simdgroups: Int = defaultSimdgroups,
        allocatesLogits: Bool = true
    ) -> Int {
        func b(_ bytes: Int) -> Int { Swift.max(16, bytes) }
        let n = maximumRows
        // Price partials conservatively for at least 2 simdgroups/TG so
        // clamping down on register-limited pipelines never exceeds budget.
        let minSG = Swift.max(1, Swift.min(2, simdgroups))
        let rowsPerTG = minSG * 4
        let tgs = (vocabularySize + rowsPerTG - 1) / rowsPerTG
        var total = b(n * streams * hidden * activationBytes)   // streamsStaging
            + b(n * streams * hidden * activationBytes)         // normed
            + b(n * lowRank * activationBytes)                  // low
            + b(n * hidden * activationBytes)                   // mixed
            + b(n * tgs * 4)                                    // partialVal
            + b(n * tgs * 4)                                    // partialIdx
            + b(n * 4)                                          // outTokenID
            + b(n * 4)                                          // outNonFinite
        if allocatesLogits {
            total += 2 * b(n * vocabularySize * activationBytes) // logitsSlots[0..1]
        } else {
            total += b(n * tgs * 4)                             // partialTop2Val
                + b(n * 4)                                      // outMargin
                + b(Swift.min(vocabularySize, Self.maxCompactDraftTokens) * 4) // draftTokenIDsBuf
        }
        return total
    }

    init(
        finalMixer: Qwen4GatedResidual.Weights,
        head: AffineWeights,
        convention: Qwen4NormWeightConvention,
        eps: Float,
        kernels: Qwen4NativeLayer.Kernels,
        simdgroups: Int = defaultSimdgroups,
        maxG: Int = defaultMaxG,
        maximumRows: Int = defaultRows,
        allocatesLogits: Bool = true,
        registerInResidency: Bool = true
    ) throws {
        guard Self.supports(finalMixer: finalMixer, head: head) else {
            throw Qwen4Error.unsupportedArchitecture(
                "native head: unsupported finalMixer or head shape/quantization "
                    + "(head \(head.outFeatures)x\(head.inFeatures) \(head.bits)-bit g\(head.groupSize))")
        }
        guard maximumRows >= 1 && maximumRows <= Self.maximumRows else {
            throw Qwen4Error.operatorInput(
                "native head: maximumRows \(maximumRows) outside 1...\(Self.maximumRows)")
        }
        if !allocatesLogits && head.outFeatures < 2 {
            throw Qwen4Error.operatorInput(
                "greedy with margin: logits [1, \(head.outFeatures)]")
        }
        let device = kernels.device
        let options = MTLCompileOptions()
        if kernels.activationBytes == 4 {
            options.preprocessorMacros = ["Q4N_F32": NSNumber(value: 1)]
        }
        options.languageVersion = .version3_1
        if #available(macOS 15.0, iOS 18.0, *) {
            options.mathMode = .safe
            options.mathFloatingPointFunctions = .precise
        } else {
            options.fastMathEnabled = false
        }
        let signature = "f32=\(kernels.activationBytes == 4 ? 1 : 0)|v=3.1|math=safe-precise|rowsMax=\(Self.maximumRows)|qbits=356m2"
        let pipelineCache = Qwen4NativePipelineCache(
            device: device, label: "qwen4-head", source: Qwen4NativeHeadKernels.source,
            compileSignature: signature, cacheDirectory: kernels.pipelineCacheDirectory)
        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: Qwen4NativeHeadKernels.source, options: options)
        } catch {
            throw Qwen4Error.unsupportedArchitecture("native head: kernels failed to compile: \(error)")
        }

        let binder = Qwen4NativeLayer.WeightBinder(
            device: device, bufferOptions: kernels.sharedBufferOptions)
        func bindMatrix(_ w: AffineWeights, _ name: String) throws -> BoundMatrix {
            let packed = try binder.bind(w.packed, "\(name) packed")
            let scales = try binder.bind(w.scales, "\(name) scales")
            let biases = try binder.bind(w.biases, "\(name) biases")
            let fast = w.outFeatures % 8 == 0 && w.inFeatures % 512 == 0
            return BoundMatrix(
                packed: packed, scales: scales, biases: biases,
                outFeatures: w.outFeatures, inFeatures: w.inFeatures,
                bits: w.bits, groupSize: w.groupSize, fast: fast,
                bytes: w.packed.nbytes + w.scales.nbytes + w.biases.nbytes)
        }

        let normWeight = try binder.bind(finalMixer.normWeight, "finalMixer hc_norm")
        let mixerDown = try bindMatrix(finalMixer.down, "finalMixer down")
        let mixerUp = try bindMatrix(finalMixer.up, "finalMixer up")
        let copiedBeforeHead = binder.copiedBytes
        let lmHead = try bindMatrix(head, "lm_head")
        let headCopied = binder.copiedBytes - copiedBeforeHead
        // On real shapes (>= 1 page), pinnedHead must bind zero-copy.
        let page = Int(getpagesize())
        if head.packed.nbytes >= page && head.scales.nbytes >= page && head.biases.nbytes >= page {
            guard headCopied == 0 else {
                throw Qwen4Error.unsupportedArchitecture(
                    "native head: pinnedHead copied \(headCopied) B instead of binding zero-copy")
            }
        }

        guard let normFn = library.makeFunction(name: "q4nh_stream_norms") else {
            throw Qwen4Error.unsupportedArchitecture("native head: missing base Metal functions")
        }
        let streamNormsPipeline = try pipelineCache.makeComputePipelineState(function: normFn)
        let argmaxFinalPipeline: MTLComputePipelineState?
        let argmaxMarginFinalPipeline: MTLComputePipelineState?
        if allocatesLogits {
            guard let argmaxFn = library.makeFunction(name: "q4nh_argmax_final") else {
                throw Qwen4Error.unsupportedArchitecture("native head: missing q4nh_argmax_final")
            }
            argmaxFinalPipeline = try pipelineCache.makeComputePipelineState(function: argmaxFn)
            argmaxMarginFinalPipeline = nil
        } else {
            guard let marginFn = library.makeFunction(name: "q4nh_argmax_margin_final") else {
                throw Qwen4Error.unsupportedArchitecture("native head: missing q4nh_argmax_margin_final")
            }
            argmaxFinalPipeline = nil
            argmaxMarginFinalPipeline = try pipelineCache.makeComputePipelineState(function: marginFn)
        }

        let D = finalMixer.hidden
        let S = finalMixer.streams
        let L = finalMixer.lowRank
        let V = head.outFeatures
        let e = kernels.activationBytes
        let maxRows = maximumRows

        let requestedTG = D <= 256 ? 32 : (D <= 1024 ? 128 : 256)
        let normTG = Swift.min(requestedTG, streamNormsPipeline.maxTotalThreadsPerThreadgroup)

        let clampedSG = Swift.max(1, Swift.min(8, simdgroups))
        let clampedG = Swift.max(1, Swift.min(4, maxG))
        let partialSG = Swift.max(1, Swift.min(2, clampedSG))
        let partialRowsPerTG = partialSG * 4
        let numTGs = (V + partialRowsPerTG - 1) / partialRowsPerTG

        var bufferTotal = 0
        let sharedOptions = kernels.sharedBufferOptions
        let privateOptions = kernels.privateBufferOptions
        func makeBuf(_ bytes: Int, options: MTLResourceOptions = sharedOptions) throws -> MTLBuffer {
            guard let buf = device.makeBuffer(length: Swift.max(16, bytes), options: options) else {
                throw Qwen4Error.unsupportedArchitecture("native head: no buffer of \(bytes) B")
            }
            bufferTotal += buf.length
            return buf
        }

        self.kernels = kernels
        self.library = library
        self.pipelineCache = pipelineCache
        self.binder = binder
        self.normWeight = normWeight
        self.mixerDown = mixerDown
        self.mixerUp = mixerUp
        self.lmHead = lmHead
        self.streams = S
        self.hidden = D
        self.lowRank = L
        self.vocabularySize = V
        self.allocatesLogits = allocatesLogits
        self.maxRows = maxRows
        self.normMode = convention == .offsetOne ? 0 : 2
        self.eps = eps
        self.normTG = normTG
        self.lmHeadSimdgroups = clampedSG
        self.lmHeadMaxG = clampedG
        self.numTGs = numTGs
        self.headCopiedWeightBytes = headCopied

        self.streamsStaging = try makeBuf(maxRows * S * D * e)
        self.normed = try makeBuf(maxRows * S * D * e, options: privateOptions)
        self.low = try makeBuf(maxRows * L * e, options: privateOptions)
        self.mixed = try makeBuf(maxRows * D * e, options: sharedOptions)
        self.partialVal = try makeBuf(maxRows * numTGs * 4, options: privateOptions)
        self.partialIdx = try makeBuf(maxRows * numTGs * 4, options: privateOptions)
        self.outTokenID = try makeBuf(maxRows * 4)
        self.outNonFinite = try makeBuf(maxRows * 4)
        if allocatesLogits {
            self.partialTop2Val = nil
            self.outMargin = nil
            self.draftTokenIDsBuf = nil
            self.logitsSlots = [
                try makeBuf(maxRows * V * e),
                try makeBuf(maxRows * V * e),
            ]
        } else {
            self.partialTop2Val = try makeBuf(maxRows * numTGs * 4, options: privateOptions)
            self.outMargin = try makeBuf(maxRows * 4)
            self.draftTokenIDsBuf = try makeBuf(Swift.min(V, Self.maxCompactDraftTokens) * 4)
            self.logitsSlots = []
        }
        self.streamNormsPipeline = streamNormsPipeline
        self.argmaxFinalPipeline = argmaxFinalPipeline
        self.argmaxMarginFinalPipeline = argmaxMarginFinalPipeline
        self.allocatedBytes = bufferTotal + binder.copiedBytes

        // Pre-compile row = 1 pipelines up front so the first decode/draft step
        // has zero pipeline compilation jitter.
        if allocatesLogits {
            _ = try pipelines(forRows: 1, writeLogits: true)
            _ = try pipelines(forRows: 1, writeLogits: false)
        } else {
            _ = try marginPipelines(indexed: false)
            _ = try marginPipelines(indexed: true)
        }
        pipelineCache.flush()
        if registerInResidency, let residency = kernels.residency {
            let buffers = residencyBuffers
            registeredResidencyBuffers = buffers
            residency.add(buffers, commit: true)
        }
    }

    deinit {
        if !registeredResidencyBuffers.isEmpty {
            kernels.residency?.remove(registeredResidencyBuffers, commit: true)
        }
    }

    /// Permanent Metal buffers owned by this head (for static residency
    /// registration).
    var residencyBuffers: [MTLBuffer] {
        var list = binder.buffers
        list += [
            streamsStaging, normed, low, mixed, partialVal, partialIdx, outTokenID, outNonFinite,
        ]
        list += logitsSlots
        if let partialTop2Val { list.append(partialTop2Val) }
        if let outMargin { list.append(outMargin) }
        if let draftTokenIDsBuf { list.append(draftTokenIDsBuf) }
        return list
    }

    private func pipelineKey(
        _ name: String, bits: Int, groupSize: Int, rows: Int, fast: Bool, maxG: Int,
        writeLogits: Bool = true, indexed: Bool = false
    ) -> String {
        "\(name)/\(bits)/\(groupSize)/r\(rows)/f\(fast ? 1 : 0)/g\(maxG)/w\(writeLogits ? 1 : 0)/i\(indexed ? 1 : 0)"
    }

    /// Whether all four row-specialized pipelines (`mixer_down`, `mixer_up`,
    /// `lm_head` eager + greedy-only) for `rows` are already compiled and cached.
    func hasCachedPipelines(forRows rows: Int) -> Bool {
        rowPipelines[pipelineKey("q4nh_mixer_down", bits: mixerDown.bits, groupSize: mixerDown.groupSize, rows: rows, fast: mixerDown.fast, maxG: 4)] != nil
            && rowPipelines[pipelineKey("q4nh_mixer_up", bits: mixerUp.bits, groupSize: mixerUp.groupSize, rows: rows, fast: mixerUp.fast, maxG: 4)] != nil
            && rowPipelines[pipelineKey("q4nh_lm_head", bits: lmHead.bits, groupSize: lmHead.groupSize, rows: rows, fast: lmHead.fast, maxG: lmHeadMaxG, writeLogits: true)] != nil
            && rowPipelines[pipelineKey("q4nh_lm_head", bits: lmHead.bits, groupSize: lmHead.groupSize, rows: rows, fast: lmHead.fast, maxG: lmHeadMaxG, writeLogits: false)] != nil
    }

    var cachedRowPipelineCount: Int { rowPipelines.count }

    /// Pre-compiles `rows = 2...limit` pipelines once when multi-row
    /// verify initializes so the first verify passes incur no cold pipeline
    /// compilation spike. Idempotent: subsequent calls with the same or smaller
    /// limit return immediately.
    func precompileMultiRow(upTo limit: Int? = nil) throws {
        let target = Swift.min(Self.maximumRows, limit ?? Self.maximumRows)
        guard allocatesLogits, target > precompiledMaxRows else { return }
        for rows in (precompiledMaxRows + 1)...target {
            _ = try pipelines(forRows: rows, writeLogits: true)
            _ = try pipelines(forRows: rows, writeLogits: false)
        }
        pipelineCache.flush()
        precompiledMaxRows = target
    }

    /// Grows reusable head workspace and ping-pong logits buffers when `rows`
    /// exceeds the initial `defaultRows` (`4`) capacity, up to `Self.maximumRows` (`8`).
    private func ensureRowCapacity(_ rows: Int) throws {
        guard rows > maxRows else { return }
        guard allocatesLogits, rows <= Self.maximumRows else {
            throw Qwen4Error.operatorInput("native head: rows \(rows) outside 1...\(maxRows)")
        }
        // Detach any live host views referencing the old logits buffers before releasing them.
        for i in slotOwners.indices {
            slotOwners[i].value?.detach()
            slotOwners[i].value = nil
        }
        let target = Self.maximumRows
        let e = kernels.activationBytes
        let sharedOptions = kernels.sharedBufferOptions
        let privateOptions = kernels.privateBufferOptions
        var bufferTotal = 0
        func makeBuf(_ bytes: Int, options: MTLResourceOptions = sharedOptions) throws -> MTLBuffer {
            guard let buf = kernels.device.makeBuffer(length: Swift.max(16, bytes), options: options) else {
                throw Qwen4Error.unsupportedArchitecture("native head: no buffer of \(bytes) B")
            }
            bufferTotal += buf.length
            return buf
        }
        let newStreamsStaging = try makeBuf(target * streams * hidden * e)
        let newNormed = try makeBuf(target * streams * hidden * e, options: privateOptions)
        let newLow = try makeBuf(target * lowRank * e, options: privateOptions)
        let newMixed = try makeBuf(target * hidden * e, options: sharedOptions)
        let newPartialVal = try makeBuf(target * numTGs * 4, options: privateOptions)
        let newPartialIdx = try makeBuf(target * numTGs * 4, options: privateOptions)
        let newOutTokenID = try makeBuf(target * 4)
        let newOutNonFinite = try makeBuf(target * 4)
        let newLogitsSlots = [
            try makeBuf(target * vocabularySize * e),
            try makeBuf(target * vocabularySize * e),
        ]
        let oldBuffers = [
            streamsStaging, normed, low, mixed, partialVal, partialIdx, outTokenID, outNonFinite,
        ] + logitsSlots
        let newBuffers = [
            newStreamsStaging, newNormed, newLow, newMixed, newPartialVal, newPartialIdx,
            newOutTokenID, newOutNonFinite,
        ] + newLogitsSlots
        if !registeredResidencyBuffers.isEmpty {
            kernels.residency?.replace(removing: oldBuffers, adding: newBuffers, commit: true)
            registeredResidencyBuffers.removeAll { buf in oldBuffers.contains { $0 === buf } }
            registeredResidencyBuffers += newBuffers
        }
        streamsStaging = newStreamsStaging
        normed = newNormed
        low = newLow
        mixed = newMixed
        partialVal = newPartialVal
        partialIdx = newPartialIdx
        outTokenID = newOutTokenID
        outNonFinite = newOutNonFinite
        logitsSlots = newLogitsSlots
        maxRows = target
        allocatedBytes = bufferTotal + binder.copiedBytes
    }

    private func specialized(
        _ name: String, bits: Int, groupSize: Int, rows: Int, fast: Bool, maxG: Int,
        writeLogits: Bool = true, indexed: Bool = false
    ) throws -> MTLComputePipelineState {
        let key = pipelineKey(
            name, bits: bits, groupSize: groupSize, rows: rows, fast: fast, maxG: maxG,
            writeLogits: writeLogits, indexed: indexed)
        if let cached = rowPipelines[key] { return cached }
        let values = MTLFunctionConstantValues()
        var vBits = Int32(bits)
        var vGS = Int32(groupSize)
        var vRows = Int32(rows)
        var vFast = fast
        var vMaxG = Int32(maxG)
        var vWriteLogits = writeLogits
        var vIndexed = indexed
        values.setConstantValue(&vBits, type: .int, index: 0)
        values.setConstantValue(&vGS, type: .int, index: 1)
        values.setConstantValue(&vRows, type: .int, index: 2)
        values.setConstantValue(&vFast, type: .bool, index: 3)
        values.setConstantValue(&vMaxG, type: .int, index: 4)
        values.setConstantValue(&vWriteLogits, type: .bool, index: 5)
        values.setConstantValue(&vIndexed, type: .bool, index: 6)
        let fn = try library.makeFunction(name: name, constantValues: values)
        let pipeline = try pipelineCache.makeComputePipelineState(function: fn)
        rowPipelines[key] = pipeline
        return pipeline
    }

    private func pipelines(forRows rows: Int, writeLogits: Bool = true) throws -> (
        down: MTLComputePipelineState, up: MTLComputePipelineState, head: MTLComputePipelineState
    ) {
        let down = try specialized(
            "q4nh_mixer_down", bits: mixerDown.bits, groupSize: mixerDown.groupSize,
            rows: rows, fast: mixerDown.fast, maxG: 4)
        guard down.maxTotalThreadsPerThreadgroup >= 64 else {
            throw Qwen4Error.unsupportedArchitecture(
                "native head: q4nh_mixer_down takes \(down.maxTotalThreadsPerThreadgroup) threads, fewer than 64")
        }
        let up = try specialized(
            "q4nh_mixer_up", bits: mixerUp.bits, groupSize: mixerUp.groupSize,
            rows: rows, fast: mixerUp.fast, maxG: 4)
        guard up.maxTotalThreadsPerThreadgroup >= 32 * streams else {
            throw Qwen4Error.unsupportedArchitecture(
                "native head: q4nh_mixer_up takes \(up.maxTotalThreadsPerThreadgroup) threads, fewer than \(32 * streams)")
        }
        let head = try specialized(
            "q4nh_lm_head", bits: lmHead.bits, groupSize: lmHead.groupSize,
            rows: rows, fast: lmHead.fast, maxG: lmHeadMaxG, writeLogits: writeLogits)
        return (down, up, head)
    }

    private func marginPipelines(indexed: Bool = false) throws -> (
        down: MTLComputePipelineState, up: MTLComputePipelineState, head: MTLComputePipelineState
    ) {
        let down = try specialized(
            "q4nh_mixer_down", bits: mixerDown.bits, groupSize: mixerDown.groupSize,
            rows: 1, fast: mixerDown.fast, maxG: 4)
        guard down.maxTotalThreadsPerThreadgroup >= 64 else {
            throw Qwen4Error.unsupportedArchitecture(
                "native head: q4nh_mixer_down takes \(down.maxTotalThreadsPerThreadgroup) threads, fewer than 64")
        }
        let up = try specialized(
            "q4nh_mixer_up", bits: mixerUp.bits, groupSize: mixerUp.groupSize,
            rows: 1, fast: mixerUp.fast, maxG: 4)
        guard up.maxTotalThreadsPerThreadgroup >= 32 * streams else {
            throw Qwen4Error.unsupportedArchitecture(
                "native head: q4nh_mixer_up takes \(up.maxTotalThreadsPerThreadgroup) threads, fewer than \(32 * streams)")
        }
        let head = try specialized(
            "q4nh_lm_head_margin", bits: lmHead.bits, groupSize: lmHead.groupSize,
            rows: 1, fast: lmHead.fast, maxG: lmHeadMaxG, writeLogits: false, indexed: indexed)
        return (down, up, head)
    }

    private func acquireLogitsSlot() -> (index: Int, buffer: MTLBuffer) {
        if slotOwners[0].value == nil {
            lastSlot = 0
            return (0, logitsSlots[0])
        }
        if slotOwners[1].value == nil {
            lastSlot = 1
            return (1, logitsSlots[1])
        }
        let next = (lastSlot + 1) % 2
        slotOwners[next].value?.detach()
        slotOwners[next].value = nil
        lastSlot = next
        return (next, logitsSlots[next])
    }

    /// Materializes a single row of full-vocabulary logits from a saved
    /// `[1, D]` `mixed` vector (used lazily when a `writeLogits: false` step
    /// later has its logits read, e.g. once at turn end for `summary.logitsDigest`).
    private func materializeRowLogits(from mixedSnapshot: Data, row index: Int) -> [Float] {
        materializeLock.lock()
        defer { materializeLock.unlock() }
        guard allocatesLogits else { return [] }
        let e = kernels.activationBytes
        let rowByteCount = hidden * e
        let rowOffset = index * rowByteCount
        guard rowOffset + rowByteCount <= mixedSnapshot.count else { return [] }
        guard let pipes = try? pipelines(forRows: 1, writeLogits: true) else { return [] }
        let targetSG = lmHeadSimdgroups
        let effectiveSG = Swift.max(1, Swift.min(targetSG, pipes.head.maxTotalThreadsPerThreadgroup / 32))
        let rowsPerTG = effectiveSG * 4
        let activeTGs = (vocabularySize + rowsPerTG - 1) / rowsPerTG
        guard activeTGs <= numTGs else { return [] }

        let (_, logitsMTL) = acquireLogitsSlot()
        mixedSnapshot.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            mixed.contents().copyMemory(from: base + rowOffset, byteCount: rowByteCount)
        }
        var params = Parameters(
            D: Int32(hidden), S: Int32(streams), L: Int32(lowRank), V: Int32(vocabularySize),
            activeV: Int32(vocabularySize), normMode: normMode, eps: eps, numTGs: Int32(activeTGs))
        return autoreleasepool {
            kernels.refreshResidencyIfIdle()
            guard let commandBuffer = kernels.makeCommandBuffer(),
                let encoder = kernels.makeComputeEncoder(on: commandBuffer)
            else { return [] }
            encoder.setComputePipelineState(pipes.head)
            encoder.setBuffer(mixed, offset: 0, index: 0)
            encoder.setBuffer(lmHead.packed.buffer, offset: lmHead.packed.offset, index: 1)
            encoder.setBuffer(lmHead.scales.buffer, offset: lmHead.scales.offset, index: 2)
            encoder.setBuffer(lmHead.biases.buffer, offset: lmHead.biases.offset, index: 3)
            encoder.setBuffer(logitsMTL, offset: 0, index: 4)
            encoder.setBuffer(partialVal, offset: 0, index: 5)
            encoder.setBuffer(partialIdx, offset: 0, index: 6)
            encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 7)
            encoder.setThreadgroupMemoryLength(16, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: activeTGs, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32 * effectiveSG, height: 1, depth: 1))
            encoder.endEncoding()
            withExtendedLifetime((self, pipes)) {
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
            }
            guard commandBuffer.error == nil else { return [] }
            let buf = Qwen4NativeLogitsBuffer(
                buffer: logitsMTL, rows: 1, vocabularySize: vocabularySize, activationBytes: e)
            return buf.row(0)
        }
    }

    /// Runs `finalMixer` + `lm_head` + greedy `argmax` for `rows` (`1 ..< 5`)
    /// directly from a Metal buffer holding `[rows, S * D]` streams.
    ///
    /// When `writeLogits` is `false`, `q4nh_lm_head` computes the exact same
    /// greedy argmax and non-finite check without writing the `rows × V` BF16
    /// logits buffer to DRAM; if a caller later reads `result.logitsBuffer`,
    /// the requested row is materialized lazily from the saved `[rows, D]`
    /// `mixed` vector with bit-for-bit identical values.
    ///
    /// `alongside`, if given, runs on the calling thread immediately after the
    /// single Metal command buffer is committed and before waiting for it to
    /// finish (used to overlap sparse-attention cache updates with the GPU head).
    func run(
        streams inputRef: Qwen4NativeLayer.Ref,
        rows: Int,
        writeLogits: Bool = true,
        alongside: (() -> Void)? = nil
    ) throws -> Result {
        materializeLock.lock()
        defer { materializeLock.unlock() }
        guard allocatesLogits, let argmaxFinalPipeline else {
            throw Qwen4Error.operatorInput("native head: logits buffers were not allocated")
        }
        guard rows >= 1 && rows <= Self.maximumRows else {
            throw Qwen4Error.operatorInput("native head: rows \(rows) outside 1...\(Self.maximumRows)")
        }
        try ensureRowCapacity(rows)
        let pipes = try pipelines(forRows: rows, writeLogits: writeLogits)
        let usesTGScratch = rows >= 2 && lmHead.fast && lmHead.bits == 6 && lmHead.groupSize == 64 && lmHeadMaxG >= 2
        let targetSG = lmHeadSimdgroups
        let effectiveSG = Swift.max(1, Swift.min(targetSG, pipes.head.maxTotalThreadsPerThreadgroup / 32))
        let rowsPerTG = effectiveSG * 4
        let activeTGs = (vocabularySize + rowsPerTG - 1) / rowsPerTG
        guard activeTGs <= numTGs else {
            throw Qwen4Error.unsupportedArchitecture(
                "native head: pipeline supports only \(effectiveSG) simdgroups/TG (\(activeTGs) > \(numTGs))")
        }

        let slotIndex: Int
        let logitsMTL: MTLBuffer
        if writeLogits {
            (slotIndex, logitsMTL) = acquireLogitsSlot()
        } else {
            // Untouched when FC_WRITE_LOGITS == false; avoid acquiring/detaching ping-pong slots.
            slotIndex = -1
            logitsMTL = logitsSlots[0]
        }

        var params = Parameters(
            D: Int32(hidden), S: Int32(streams), L: Int32(lowRank), V: Int32(vocabularySize),
            activeV: Int32(vocabularySize), normMode: normMode, eps: eps, numTGs: Int32(activeTGs))

        return try autoreleasepool {
            kernels.refreshResidencyIfIdle()
            let started = MonotonicClock.now()
            guard let commandBuffer = kernels.makeCommandBuffer(),
                let encoder = kernels.makeComputeEncoder(on: commandBuffer)
            else {
                throw Qwen4Error.operatorInput("native head: no command buffer or compute encoder")
            }

            // 0. Stream RMSNorms: grid (S, rows), TG (normTG).
            encoder.setComputePipelineState(streamNormsPipeline)
            encoder.setBuffer(inputRef.buffer, offset: inputRef.offset, index: 0)
            encoder.setBuffer(normWeight.buffer, offset: normWeight.offset, index: 1)
            encoder.setBuffer(normed, offset: 0, index: 2)
            encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 3)
            encoder.dispatchThreadgroups(
                MTLSize(width: streams, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: normTG, height: 1, depth: 1))

            // 1. Final mixer down: grid (ceil(L / 8), 1), TG (64).
            kernels.barrier(encoder)
            encoder.setComputePipelineState(pipes.down)
            encoder.setBuffer(normed, offset: 0, index: 0)
            encoder.setBuffer(mixerDown.packed.buffer, offset: mixerDown.packed.offset, index: 1)
            encoder.setBuffer(mixerDown.scales.buffer, offset: mixerDown.scales.offset, index: 2)
            encoder.setBuffer(mixerDown.biases.buffer, offset: mixerDown.biases.offset, index: 3)
            encoder.setBuffer(low, offset: 0, index: 4)
            encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: (lowRank + 7) / 8, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            // 2. Final mixer up + mean over streams: grid (ceil(D / 4), 1), TG (32 * S).
            kernels.barrier(encoder)
            encoder.setComputePipelineState(pipes.up)
            encoder.setBuffer(low, offset: 0, index: 0)
            encoder.setBuffer(normed, offset: 0, index: 1)
            encoder.setBuffer(mixerUp.packed.buffer, offset: mixerUp.packed.offset, index: 2)
            encoder.setBuffer(mixerUp.scales.buffer, offset: mixerUp.scales.offset, index: 3)
            encoder.setBuffer(mixerUp.biases.buffer, offset: mixerUp.biases.offset, index: 4)
            encoder.setBuffer(mixed, offset: 0, index: 5)
            encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 6)
            encoder.dispatchThreadgroups(
                MTLSize(width: (hidden + 3) / 4, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32 * streams, height: 1, depth: 1))

            // 3. Pinned lm_head + per-TG argmax & finite partials.
            kernels.barrier(encoder)
            let tgScratchBytes = usesTGScratch ? rows * (256 + 32) * MemoryLayout<Float>.stride : 16
            encoder.setComputePipelineState(pipes.head)
            encoder.setBuffer(mixed, offset: 0, index: 0)
            encoder.setBuffer(lmHead.packed.buffer, offset: lmHead.packed.offset, index: 1)
            encoder.setBuffer(lmHead.scales.buffer, offset: lmHead.scales.offset, index: 2)
            encoder.setBuffer(lmHead.biases.buffer, offset: lmHead.biases.offset, index: 3)
            encoder.setBuffer(logitsMTL, offset: 0, index: 4)
            encoder.setBuffer(partialVal, offset: 0, index: 5)
            encoder.setBuffer(partialIdx, offset: 0, index: 6)
            encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 7)
            encoder.setThreadgroupMemoryLength(tgScratchBytes, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: activeTGs, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32 * effectiveSG, height: 1, depth: 1))

            // 4. Final argmax + finite reduction: grid (rows, 1), TG (min(256, maxTG)).
            kernels.barrier(encoder)
            let argmaxTG = Swift.min(256, (argmaxFinalPipeline.maxTotalThreadsPerThreadgroup / 32) * 32)
            encoder.setComputePipelineState(argmaxFinalPipeline)
            encoder.setBuffer(partialVal, offset: 0, index: 0)
            encoder.setBuffer(partialIdx, offset: 0, index: 1)
            encoder.setBuffer(outTokenID, offset: 0, index: 2)
            encoder.setBuffer(outNonFinite, offset: 0, index: 3)
            encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: rows, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: argmaxTG, height: 1, depth: 1))

            encoder.endEncoding()
            withExtendedLifetime((self, inputRef, pipes)) {
                commandBuffer.commit()
                alongside?()
                commandBuffer.waitUntilCompleted()
            }
            let wall = MonotonicClock.seconds(since: started)
            if let error = commandBuffer.error {
                throw Qwen4Error.operatorInput("native head: command buffer failed: \(error)")
            }

            let badPtr = outNonFinite.contents().bindMemory(to: Int32.self, capacity: rows)
            for t in 0..<rows {
                guard badPtr[t] == 0 else {
                    throw Qwen4Error.operatorInput("logit is not finite; refusing to choose a token")
                }
            }
            let idPtr = outTokenID.contents().bindMemory(to: Int32.self, capacity: rows)
            let greedy = (0..<rows).map { Int(idPtr[$0]) }

            let backing: Qwen4NativeLogitsBuffer
            if writeLogits {
                backing = Qwen4NativeLogitsBuffer(
                    buffer: logitsMTL, rows: rows, vocabularySize: vocabularySize,
                    activationBytes: kernels.activationBytes)
                slotOwners[slotIndex].value = backing
            } else {
                let snapshot = Data(bytes: mixed.contents(), count: rows * hidden * kernels.activationBytes)
                backing = Qwen4NativeLogitsBuffer(
                    rows: rows, vocabularySize: vocabularySize,
                    activationBytes: kernels.activationBytes,
                    materializeRow: { [self] row in
                        self.materializeRowLogits(from: snapshot, row: row)
                    })
            }

            let timing = Qwen4NativeLayer.Timing(
                gpuSeconds: commandBuffer.gpuEndTime - commandBuffer.gpuStartTime, wallSeconds: wall)
            return Result(greedy: greedy, logitsBuffer: backing, timing: timing)
        }
    }

    /// Encodes single-row `finalMixer` + zero-logits pinned `lm_head` + top-1/top-2
    /// margin + non-finite reduction into `encoder` (for fusing directly into the
    /// MTP layer's back command buffer with zero intermediate host wait).
    ///
    /// When `draftTokenIDs` is provided (sorted ascending `UInt32` token IDs of
    /// length `2...min(vocabularySize, maxCompactDraftTokens)`), only those
    /// vocabulary rows are read directly from the existing `lm_head` weights
    /// with zero weight copies.
    func encodeMargin(
        into encoder: MTLComputeCommandEncoder,
        streams inputRef: Qwen4NativeLayer.Ref,
        draftTokenIDs: [UInt32]? = nil,
        draftTokenVersion: UInt64 = 0,
        gate: UnsafeMutablePointer<Qwen4IndirectDispatchGate>? = nil
    ) throws {
        guard !allocatesLogits, let partialTop2Val, let outMargin, let argmaxMarginFinalPipeline,
            let draftTokenIDsBuf
        else {
            throw Qwen4Error.operatorInput("native head: margin buffers were not allocated")
        }
        guard vocabularySize >= 2 else {
            throw Qwen4Error.operatorInput("greedy with margin: logits [1, \(vocabularySize)]")
        }
        let indexed: Bool
        let activeV: Int
        if let ids = draftTokenIDs {
            let maxCount = Swift.min(vocabularySize, Self.maxCompactDraftTokens)
            guard ids.count >= 2, ids.count <= maxCount else {
                throw Qwen4Error.operatorInput(
                    "native head margin: draftTokenIDs count \(ids.count) outside 2...\(maxCount)")
            }
            if ids.count < vocabularySize {
                indexed = true
                activeV = ids.count
                let needsUpload =
                    draftTokenVersion == 0
                    || draftTokenVersion != uploadedDraftVersion
                    || ids.count != uploadedDraftCount
                if needsUpload {
                    var prev: UInt32 = 0
                    for (i, id) in ids.enumerated() {
                        guard Int(id) < vocabularySize else {
                            throw Qwen4Error.operatorInput(
                                "native head margin: draft token \(id) outside 0..<\(vocabularySize)")
                        }
                        if i > 0 {
                            guard id > prev else {
                                throw Qwen4Error.operatorInput(
                                    "native head margin: draftTokenIDs must be strictly ascending")
                            }
                        }
                        prev = id
                    }
                    ids.withUnsafeBytes { raw in
                        guard let base = raw.baseAddress else { return }
                        draftTokenIDsBuf.contents().copyMemory(from: base, byteCount: ids.count * 4)
                    }
                    uploadedDraftVersion = draftTokenVersion
                    uploadedDraftCount = ids.count
                }
            } else {
                indexed = false
                activeV = vocabularySize
            }
        } else {
            indexed = false
            activeV = vocabularySize
        }

        let pipes = try marginPipelines(indexed: indexed)
        let targetSG = lmHeadSimdgroups
        let effectiveSG = Swift.max(1, Swift.min(targetSG, pipes.head.maxTotalThreadsPerThreadgroup / 32))
        let rowsPerTG = effectiveSG * 4
        let activeTGs = (activeV + rowsPerTG - 1) / rowsPerTG
        guard activeTGs <= numTGs else {
            throw Qwen4Error.unsupportedArchitecture(
                "native head: margin pipeline supports only \(effectiveSG) simdgroups/TG (\(activeTGs) > \(numTGs))")
        }

        var params = Parameters(
            D: Int32(hidden), S: Int32(streams), L: Int32(lowRank), V: Int32(vocabularySize),
            activeV: Int32(activeV), normMode: normMode, eps: eps, numTGs: Int32(activeTGs))

        @inline(__always)
        func emit(_ groups: MTLSize, _ threads: MTLSize) {
            if let gate {
                gate.pointee.dispatch(encoder, groups: groups, threads: threads)
            } else {
                encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threads)
            }
        }

        // 0. Stream RMSNorms: grid (S, 1), TG (normTG).
        encoder.setComputePipelineState(streamNormsPipeline)
        encoder.setBuffer(inputRef.buffer, offset: inputRef.offset, index: 0)
        encoder.setBuffer(normWeight.buffer, offset: normWeight.offset, index: 1)
        encoder.setBuffer(normed, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 3)
        emit(
            MTLSize(width: streams, height: 1, depth: 1),
            MTLSize(width: normTG, height: 1, depth: 1))

        // 1. Final mixer down: grid (ceil(L / 8), 1), TG (64).
        kernels.barrier(encoder)
        encoder.setComputePipelineState(pipes.down)
        encoder.setBuffer(normed, offset: 0, index: 0)
        encoder.setBuffer(mixerDown.packed.buffer, offset: mixerDown.packed.offset, index: 1)
        encoder.setBuffer(mixerDown.scales.buffer, offset: mixerDown.scales.offset, index: 2)
        encoder.setBuffer(mixerDown.biases.buffer, offset: mixerDown.biases.offset, index: 3)
        encoder.setBuffer(low, offset: 0, index: 4)
        encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 5)
        emit(
            MTLSize(width: (lowRank + 7) / 8, height: 1, depth: 1),
            MTLSize(width: 64, height: 1, depth: 1))

        // 2. Final mixer up + mean over streams: grid (ceil(D / 4), 1), TG (32 * S).
        kernels.barrier(encoder)
        encoder.setComputePipelineState(pipes.up)
        encoder.setBuffer(low, offset: 0, index: 0)
        encoder.setBuffer(normed, offset: 0, index: 1)
        encoder.setBuffer(mixerUp.packed.buffer, offset: mixerUp.packed.offset, index: 2)
        encoder.setBuffer(mixerUp.scales.buffer, offset: mixerUp.scales.offset, index: 3)
        encoder.setBuffer(mixerUp.biases.buffer, offset: mixerUp.biases.offset, index: 4)
        encoder.setBuffer(mixed, offset: 0, index: 5)
        encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 6)
        emit(
            MTLSize(width: (hidden + 3) / 4, height: 1, depth: 1),
            MTLSize(width: 32 * streams, height: 1, depth: 1))

        // 3. Zero-logits lm_head + per-TG top-1/top-2 & finite partials.
        kernels.barrier(encoder)
        encoder.setComputePipelineState(pipes.head)
        encoder.setBuffer(mixed, offset: 0, index: 0)
        encoder.setBuffer(lmHead.packed.buffer, offset: lmHead.packed.offset, index: 1)
        encoder.setBuffer(lmHead.scales.buffer, offset: lmHead.scales.offset, index: 2)
        encoder.setBuffer(lmHead.biases.buffer, offset: lmHead.biases.offset, index: 3)
        encoder.setBuffer(partialVal, offset: 0, index: 4)
        encoder.setBuffer(partialIdx, offset: 0, index: 5)
        encoder.setBuffer(partialTop2Val, offset: 0, index: 6)
        encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 7)
        encoder.setBuffer(draftTokenIDsBuf, offset: 0, index: 8)
        emit(
            MTLSize(width: activeTGs, height: 1, depth: 1),
            MTLSize(width: 32 * effectiveSG, height: 1, depth: 1))

        // 4. Final top-1 + top-2 margin + finite reduction: grid (1, 1).
        kernels.barrier(encoder)
        let argmaxTG = Swift.min(256, (argmaxMarginFinalPipeline.maxTotalThreadsPerThreadgroup / 32) * 32)
        encoder.setComputePipelineState(argmaxMarginFinalPipeline)
        encoder.setBuffer(partialVal, offset: 0, index: 0)
        encoder.setBuffer(partialIdx, offset: 0, index: 1)
        encoder.setBuffer(partialTop2Val, offset: 0, index: 2)
        encoder.setBuffer(outTokenID, offset: 0, index: 3)
        encoder.setBuffer(outMargin, offset: 0, index: 4)
        encoder.setBuffer(outNonFinite, offset: 0, index: 5)
        encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 6)
        emit(
            MTLSize(width: 1, height: 1, depth: 1),
            MTLSize(width: argmaxTG, height: 1, depth: 1))
    }

    /// Reads the single-row top-1 id and top-1 minus top-2 margin written by
    /// ``encodeMargin(into:streams:)`` once its command buffer has completed.
    func readMarginResult() throws -> (id: Int, margin: Float) {
        guard let outMargin else {
            throw Qwen4Error.operatorInput("native head: margin buffers were not allocated")
        }
        let bad = outNonFinite.contents().bindMemory(to: Int32.self, capacity: 1)[0]
        guard bad == 0 else {
            throw Qwen4Error.operatorInput("logit is not finite; refusing to choose a token")
        }
        let id = Int(outTokenID.contents().bindMemory(to: Int32.self, capacity: 1)[0])
        let margin = outMargin.contents().bindMemory(to: Float.self, capacity: 1)[0]
        return (id, margin)
    }

    /// Runs single-row `finalMixer` + zero-logits `lm_head` + top-1/top-2 margin
    /// directly from a Metal buffer holding `[1, S * D]` streams.
    func runMargin(
        streams inputRef: Qwen4NativeLayer.Ref,
        draftTokenIDs: [UInt32]? = nil,
        draftTokenVersion: UInt64 = 0,
        alongside: (() -> Void)? = nil
    ) throws -> MarginResult {
        try autoreleasepool {
            kernels.refreshResidencyIfIdle()
            let started = MonotonicClock.now()
            guard let commandBuffer = kernels.makeCommandBuffer(),
                let encoder = kernels.makeComputeEncoder(on: commandBuffer)
            else {
                throw Qwen4Error.operatorInput("native head: no command buffer or compute encoder")
            }
            var ended = false
            defer { if !ended { encoder.endEncoding() } }
            try encodeMargin(
                into: encoder, streams: inputRef, draftTokenIDs: draftTokenIDs,
                draftTokenVersion: draftTokenVersion)
            ended = true
            encoder.endEncoding()
            withExtendedLifetime((self, inputRef)) {
                commandBuffer.commit()
                alongside?()
                commandBuffer.waitUntilCompleted()
            }
            let wall = MonotonicClock.seconds(since: started)
            if let error = commandBuffer.error {
                throw Qwen4Error.operatorInput("native head: command buffer failed: \(error)")
            }
            let result = try readMarginResult()
            let timing = Qwen4NativeLayer.Timing(
                gpuSeconds: commandBuffer.gpuEndTime - commandBuffer.gpuStartTime, wallSeconds: wall)
            return MarginResult(id: result.id, margin: result.margin, timing: timing)
        }
    }

    /// Convenience entry point for a `[1, S * D]` ``MLXArray`` (for unit tests
    /// and micro-benchmarks).
    public func runMargin(
        streams input: MLXArray,
        draftTokenIDs: [UInt32]? = nil,
        draftTokenVersion: UInt64 = 0,
        alongside: (() -> Void)? = nil
    ) throws -> MarginResult {
        guard input.ndim == 2, input.shape[0] == 1, input.shape[1] == streams * hidden else {
            throw Qwen4Error.operatorInput(
                "native head margin: expected [1, \(streams * hidden)], got \(input.shape)")
        }
        let typed = input.dtype == kernels.activationDType ? input : input.asType(kernels.activationDType)
        if let bound = Qwen4NativeLayer.boundInPlace(
            typed, device: kernels.device, options: kernels.sharedBufferOptions)
        {
            return try withExtendedLifetime(typed) {
                try runMargin(
                    streams: bound, draftTokenIDs: draftTokenIDs,
                    draftTokenVersion: draftTokenVersion, alongside: alongside)
            }
        }
        eval(typed)
        let ref = Qwen4NativeLayer.Ref(streamsStaging)
        Qwen4NativeLayer.copy(typed, into: ref)
        return try runMargin(
            streams: ref, draftTokenIDs: draftTokenIDs,
            draftTokenVersion: draftTokenVersion, alongside: alongside)
    }

    /// Convenience entry point for an ``MLXArray`` of shape `[rows, S * D]`
    /// (for unit tests and micro-benchmarks).
    public func run(
        streams input: MLXArray,
        writeLogits: Bool = true,
        alongside: (() -> Void)? = nil
    ) throws -> Result {
        guard input.ndim == 2, input.shape[0] >= 1, input.shape[0] <= Self.maximumRows,
            input.shape[1] == streams * hidden
        else {
            throw Qwen4Error.operatorInput(
                "native head: expected [1...\(Self.maximumRows), \(streams * hidden)], got \(input.shape)")
        }
        let typed = input.dtype == kernels.activationDType ? input : input.asType(kernels.activationDType)
        if let bound = Qwen4NativeLayer.boundInPlace(
            typed, device: kernels.device, options: kernels.sharedBufferOptions)
        {
            return try withExtendedLifetime(typed) {
                try run(
                    streams: bound, rows: typed.shape[0], writeLogits: writeLogits,
                    alongside: alongside)
            }
        }
        eval(typed)
        try ensureRowCapacity(typed.shape[0])
        let ref = Qwen4NativeLayer.Ref(streamsStaging)
        Qwen4NativeLayer.copy(typed, into: ref)
        return try run(
            streams: ref, rows: typed.shape[0], writeLogits: writeLogits, alongside: alongside)
    }
}

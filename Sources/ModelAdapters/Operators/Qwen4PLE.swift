import Darwin
import Foundation
import MLX
import MLXBridge
import StorageCore

/// The hashed n-gram table, read through the affine row-page reader
/// (design sections 3.7 and 5.3).
///
/// Row `r` of the file is global n-gram row `r`, so one lookup is one
/// aligned page read; a token reads one row per hash head. Thread-safe:
/// owns a file descriptor (closed on deinit) and an optional bounded
/// `<= 4 MiB` LRU page cache (`ByteBlockLRUCache<UInt64>`).
public final class Qwen4NGramTable: @unchecked Sendable {
    public static let defaultMaxCacheBytes = 4 * 1024 * 1024
    public static let defaultMaxCachePages = 1_024

    public let path: String
    public let layout: EngramRowPageContainer.AffineLayout
    public let isCacheEnabled: Bool
    /// Exact upper bound on host bytes allocated by the bounded n-gram LRU
    /// page cache (`0` when caching is disabled).
    public let cacheBudgetBytes: Int
    private let lock = NSLock()
    private var descriptor: Int32
    private let pageCache: ByteBlockLRUCache<UInt64>

    public convenience init(
        path: String,
        enableCache: Bool = false,
        maxCacheBytes: Int = Qwen4NGramTable.defaultMaxCacheBytes,
        maxCachePages: Int = Qwen4NGramTable.defaultMaxCachePages
    ) throws {
        let descriptor = Darwin.open(path, O_RDONLY | O_CLOEXEC)
        guard descriptor >= 0 else {
            throw StorageCoreError.posix(operation: "open", path: path, code: errno)
        }
        try self.init(
            descriptor: descriptor, path: path, enableCache: enableCache,
            maxCacheBytes: maxCacheBytes, maxCachePages: maxCachePages)
    }

    /// A table over a descriptor someone else opened, such as one a rooted
    /// ``ModelFileAccess`` returned beneath a verified artifact. The table owns
    /// the descriptor from here, and closes it on a refusal too.
    public init(
        descriptor: Int32,
        path: String,
        enableCache: Bool = false,
        maxCacheBytes: Int = Qwen4NGramTable.defaultMaxCacheBytes,
        maxCachePages: Int = Qwen4NGramTable.defaultMaxCachePages
    ) throws {
        do {
            layout = try EngramRowPageContainer.openAffine(fileDescriptor: descriptor, path: path)
        } catch {
            close(descriptor)
            throw error
        }
        self.path = path
        self.descriptor = descriptor
        let capacity = enableCache
            ? Swift.min(maxCachePages, maxCacheBytes / Swift.max(1, layout.pageBytes))
            : 0
        self.isCacheEnabled = capacity > 0
        self.cacheBudgetBytes = ByteBlockLRUCache<UInt64>.allocatedBytes(
            capacity: capacity, blockBytes: layout.pageBytes)
        self.pageCache = ByteBlockLRUCache<UInt64>(capacity: capacity, blockBytes: layout.pageBytes)
    }

    deinit {
        lock.lock()
        let fd = descriptor
        descriptor = -1
        lock.unlock()
        if fd >= 0 { close(fd) }
    }

    internal var cacheStats: (pages: Int, bytes: Int, capacity: Int) {
        lock.withLock { (pageCache.count, pageCache.residentBytes, pageCache.capacity) }
    }

    /// `[T, heads * rowValues]`: each token's rows concatenated in head order
    /// (`e = concat(row_0 .. row_15)`, design section 3.7).
    public func embeddings(
        rows: [[UInt64]], mode: Qwen4RowDequantization = .scaleDType,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        try embeddingsWithStats(rows: rows, mode: mode, stream: stream).embeddings
    }

    /// ``embeddings(rows:mode:stream:)`` together with the number of distinct
    /// 4 KiB pages that missed the bounded LRU cache and were read from disk.
    func embeddingsWithStats(
        rows: [[UInt64]], mode: Qwen4RowDequantization = .scaleDType,
        stream: StreamOrDevice = .default
    ) throws -> (embeddings: MLXArray, pagesRead: Int) {
        let fetched = try readRawRowsWithStats(rows: rows)
        let heads = rows[0].count
        let weights = try Qwen4AffineRows.weights(fetched.rows, layout: layout)
        let array = Qwen4AffineRows.dequantize(weights, mode: mode, stream: stream)
            .reshaped([rows.count, heads * layout.rowValues], stream: stream)
        return (array, fetched.pagesRead)
    }

    /// Raw packed/scale/bias affine rows for `rows`, without wrapping in MLX arrays.
    func readRawRows(rows: [[UInt64]]) throws -> [EngramRowPageContainer.AffineRow] {
        try readRawRowsWithStats(rows: rows).rows
    }

    /// Raw packed/scale/bias affine rows for `rows` together with the count of
    /// cold pages read from storage (0 when every page hit the bounded LRU cache).
    func readRawRowsWithStats(
        rows: [[UInt64]]
    ) throws -> (rows: [EngramRowPageContainer.AffineRow], pagesRead: Int) {
        guard let heads = rows.first?.count, heads > 0, rows.allSatisfy({ $0.count == heads }) else {
            throw Qwen4Error.ngram("every token must read the same number of rows")
        }
        let flatRows = rows.flatMap { $0 }
        guard !flatRows.isEmpty else { return ([], 0) }
        let locations = try flatRows.map { try layout.locate(row: $0) }
        let sortedOffsets = Array(Set(locations.map(\.pageOffset))).sorted()
        var localPageOfOffset = [UInt64: Int](minimumCapacity: sortedOffsets.count)
        for (idx, off) in sortedOffsets.enumerated() {
            localPageOfOffset[off] = idx
        }

        let pageBytes = layout.pageBytes
        var pageScratch = [UInt8](repeating: 0, count: sortedOffsets.count * pageBytes)
        var misses = [(slot: Int, offset: UInt64)]()
        try pageScratch.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            let fd: Int32 = try lock.withLock {
                guard descriptor >= 0 else {
                    throw Qwen4Error.ngram("n-gram table descriptor is closed")
                }
                for (index, fileOffset) in sortedOffsets.enumerated() {
                    if isCacheEnabled,
                        pageCache.copyIfHit(
                            key: fileOffset, into: base.advanced(by: index * pageBytes))
                    {
                        continue
                    }
                    misses.append((slot: index, offset: fileOffset))
                }
                return descriptor
            }

            if !misses.isEmpty {
                if misses.count >= 4 {
                    try Self.parallelReadPages(
                        descriptor: fd, path: path, pageBytes: pageBytes, base: base, items: misses)
                } else {
                    for item in misses {
                        try Self.readPageExactly(
                            descriptor: fd, path: path, offset: item.offset, length: pageBytes,
                            into: base.advanced(by: item.slot * pageBytes))
                    }
                }
                if isCacheEnabled {
                    lock.withLock {
                        for item in misses {
                            pageCache.insert(
                                key: item.offset, from: base.advanced(by: item.slot * pageBytes))
                        }
                    }
                }
            }
        }

        let packedLen = layout.rowPackedBytes
        let scaleLen = layout.rowScaleBytes
        let biasLen = layout.rowBiasBytes
        let result = zip(flatRows, locations).map { row, loc -> EngramRowPageContainer.AffineRow in
            let pageStart = localPageOfOffset[loc.pageOffset]! * pageBytes
            let p = pageStart + loc.packedOffsetInPage
            let s = pageStart + loc.scaleOffsetInPage
            let b = pageStart + loc.biasOffsetInPage
            return EngramRowPageContainer.AffineRow(
                row: row,
                packed: Array(pageScratch[p..<(p + packedLen)]),
                scales: Array(pageScratch[s..<(s + scaleLen)]),
                biases: Array(pageScratch[b..<(b + biasLen)]))
        }
        return (result, misses.count)
    }

    private static func readPageExactly(
        descriptor: Int32, path: String, offset: UInt64, length: Int,
        into destination: UnsafeMutableRawPointer
    ) throws {
        var done = 0
        while done < length {
            let rc = pread(descriptor, destination + done, length - done, off_t(offset) + off_t(done))
            if rc < 0 {
                if errno == EINTR { continue }
                throw StorageCoreError.posix(operation: "pread", path: path, code: errno)
            }
            guard rc > 0 else {
                throw StorageCoreError.shortTransfer(
                    operation: "pread", path: path, offset: offset + UInt64(done),
                    expected: length - done, actual: 0)
            }
            done += rc
        }
    }

    private static func parallelReadPages(
        descriptor: Int32, path: String, pageBytes: Int, base: UnsafeMutableRawPointer,
        items: [(slot: Int, offset: UInt64)]
    ) throws {
        let workerCount = Swift.min(8, items.count)
        let errLock = NSLock()
        var firstError: Error?
        let baseAddr = UInt(bitPattern: base)
        DispatchQueue.concurrentPerform(iterations: workerCount) { worker in
            let dstBase = UnsafeMutableRawPointer(bitPattern: baseAddr)!
            var idx = worker
            while idx < items.count {
                let item = items[idx]
                do {
                    try readPageExactly(
                        descriptor: descriptor, path: path, offset: item.offset, length: pageBytes,
                        into: dstBase.advanced(by: item.slot * pageBytes))
                } catch {
                    errLock.lock()
                    if firstError == nil { firstError = error }
                    errLock.unlock()
                    return
                }
                idx += workerCount
            }
        }
        if let firstError { throw firstError }
    }
}

/// The PLE layer before decoder layer 1 (design section 3.7).
///
/// Transcribed from mlx-vlm's `Qwen4ExpPLELayer` (`language.py:1433-1510` at
/// `d3effe6d`), which matches transformers' `Qwen4MoeTextPLELayer`
/// (`modeling_qwen4_moe.py:912-990`):
///
/// ```text
/// key   = RMSNorm(key_proj(e), group = D), viewed [T, S, D]
/// value = value_proj(e)                           [T, D]
/// q     = RMSNorm(H, group = D), viewed [T, S, D]   (norm_query)
/// g[s]  = sum_d key[s, d] * q[s, d] / sqrt(D)
/// g[s]  = sign(g[s]) * sqrt(max(|g[s]|, 1e-6))
/// gv[s] = sigmoid(g[s]) * value                   [T, S*D]
/// c     = RMSNorm(gv, group = D)                  (norm_conv)
/// out   = gv + silu(conv(c))                      the layer adds out to H
/// conv: depthwise over S*D channels, kernel K, dilation ngram_size:
///       out[t] = sum_j w[:, j] * c[t - (K - 1 - j) * dilation], zero before the start
/// ```
public enum Qwen4PLE {

    public struct Weights {
        public let keyProjection: AffineWeights
        public let valueProjection: AffineWeights
        /// Optional row-concatenated `[key_proj | value_proj]` sharing memory
        /// with `keyProjection` and `valueProjection`.
        public let mergedKeyValue: AffineWeights?
        public let normKey: MLXArray
        public let normQuery: MLXArray
        public let normConv: MLXArray
        /// `[S*D, K]`, from the stored `[S*D, K, 1]` (MLX's conv layout).
        public let convolution: MLXArray
        public let streams: Int
        public let hidden: Int
        public let dilation: Int

        public var kernel: Int { convolution.shape[1] }
        /// Pre-convolution inputs the state keeps: `(K - 1) * dilation`.
        public var stateLength: Int { (kernel - 1) * dilation }

        public init(
            keyProjection: AffineWeights, valueProjection: AffineWeights, normKey: MLXArray,
            normQuery: MLXArray, normConv: MLXArray, convolution: MLXArray, streams: Int,
            hidden: Int, dilation: Int, mergedKeyValue: AffineWeights? = nil
        ) throws {
            let width = streams * hidden
            guard streams > 0, hidden > 0, dilation > 0 else {
                throw Qwen4Error.operatorInput("PLE needs streams, a hidden size and a dilation")
            }
            guard keyProjection.experts == nil, valueProjection.experts == nil,
                keyProjection.outFeatures == width, valueProjection.outFeatures == hidden,
                keyProjection.inFeatures == valueProjection.inFeatures
            else {
                throw Qwen4Error.operatorInput(
                    "PLE key_proj \(keyProjection.outFeatures)x\(keyProjection.inFeatures) and "
                        + "value_proj \(valueProjection.outFeatures)x\(valueProjection.inFeatures) "
                        + "do not fit S*D = \(width), D = \(hidden)")
            }
            for (name, norm) in [("norm_key", normKey), ("norm_query", normQuery), ("norm_conv", normConv)]
            where norm.shape != [width] {
                throw Qwen4Error.operatorInput("PLE \(name) \(norm.shape) is not [\(width)]")
            }
            let kernel: MLXArray
            switch convolution.ndim {
            case 3 where convolution.shape[0] == width && convolution.shape[2] == 1:
                kernel = convolution.reshaped([width, convolution.shape[1]])
            case 2 where convolution.shape[0] == width:
                kernel = convolution
            default:
                throw Qwen4Error.operatorInput(
                    "PLE conv1d weight \(convolution.shape) is not [\(width), K, 1]")
            }
            guard kernel.shape[1] >= 1 else {
                throw Qwen4Error.operatorInput("PLE conv1d kernel is empty")
            }
            if let merged = mergedKeyValue {
                guard merged.experts == nil, merged.outFeatures == width + hidden,
                    merged.inFeatures == keyProjection.inFeatures
                else {
                    throw Qwen4Error.operatorInput(
                        "PLE merged key/value \(merged.outFeatures)x\(merged.inFeatures) does not "
                            + "fit \(width + hidden)x\(keyProjection.inFeatures)")
                }
            }
            self.keyProjection = keyProjection
            self.valueProjection = valueProjection
            self.mergedKeyValue = mergedKeyValue
            self.normKey = normKey
            self.normQuery = normQuery
            self.normConv = normConv
            self.convolution = kernel
            self.streams = streams
            self.hidden = hidden
            self.dilation = dilation
        }
    }

    /// What carries between passes: the n-gram context and the last
    /// `(K - 1) * dilation` convolution inputs (zeros before the start).
    public struct State {
        public var ngram: Qwen4NGramContext
        /// `[stateLength, S*D]`, or nil for zeros.
        public var convolution: MLXArray?

        public init(ngram: Qwen4NGramContext, convolution: MLXArray? = nil) {
            self.ngram = ngram
            self.convolution = convolution
        }
    }

    /// `out`, `[T, S*D]`, the amount the layer adds to `hidden`.
    ///
    /// - Parameters:
    ///   - hidden: `[T, S*D]`, the streams entering decoder layer 1.
    ///   - embeddings: `[T, P]`, the token's n-gram rows (``Qwen4NGramTable``).
    ///   - convolutionState: the last `stateLength` convolution inputs before
    ///     this pass, or nil at the start; replaced by this pass's.
    public static func output(
        hidden: MLXArray,
        embeddings: MLXArray,
        weights: Weights,
        convention: Qwen4NormWeightConvention,
        eps: Float,
        convolutionState: inout MLXArray?,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        var window: MLXArray?
        return try output(
            hidden: hidden, embeddings: embeddings, weights: weights, convention: convention,
            eps: eps, convolutionState: &convolutionState, convolutionWindow: &window,
            stream: stream)
    }

    /// ``output(hidden:embeddings:weights:convention:eps:convolutionState:stream:)``
    /// that also hands back the whole convolution window of the pass, the
    /// `stateLength` inputs before it and its own `T`: rows `q ..< q +
    /// stateLength` are the convolution state after the pass's first `q`
    /// positions, which a runner keeps to roll back to inside the pass.
    public static func output(
        hidden: MLXArray,
        embeddings: MLXArray,
        weights: Weights,
        convention: Qwen4NormWeightConvention,
        eps: Float,
        convolutionState: inout MLXArray?,
        convolutionWindow: inout MLXArray?,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        let width = weights.streams * weights.hidden
        guard hidden.ndim == 2, hidden.shape[1] == width, embeddings.ndim == 2,
            embeddings.shape[0] == hidden.shape[0],
            embeddings.shape[1] == weights.keyProjection.inFeatures
        else {
            throw Qwen4Error.operatorInput(
                "PLE: hidden \(hidden.shape), embeddings \(embeddings.shape), width \(width)")
        }
        let tokens = hidden.shape[0]
        let view = [tokens, weights.streams, weights.hidden]
        let rawKeys: MLXArray
        let values: MLXArray
        if let merged = weights.mergedKeyValue {
            let kv = affineMM(embeddings, merged, stream: stream)
            rawKeys = kv[0..., 0..<width]
            values = kv[0..., width...]
        } else {
            rawKeys = affineMM(embeddings, weights.keyProjection, stream: stream)
            values = affineMM(embeddings, weights.valueProjection, stream: stream)
        }
        let keys = try Qwen4RMSNorm.apply(
            rawKeys, weight: weights.normKey,
            convention: convention, groupSize: weights.hidden, eps: eps, stream: stream
        ).reshaped(view, stream: stream)
        let queries = try Qwen4RMSNorm.apply(
            hidden, weight: weights.normQuery, convention: convention, groupSize: weights.hidden,
            eps: eps, stream: stream
        ).reshaped(view, stream: stream)
        var gate = (keys * queries).sum(axis: -1, keepDims: true, stream: stream)
            / Float(weights.hidden).squareRoot()
        gate = sign(gate, stream: stream)
            * sqrt(maximum(abs(gate, stream: stream), Float(1e-6), stream: stream), stream: stream)
        let gated = (sigmoid(gate, stream: stream) * expandedDimensions(values, axis: 1, stream: stream))
            .reshaped([tokens, width], stream: stream)
        let normed = try Qwen4RMSNorm.apply(
            gated, weight: weights.normConv, convention: convention, groupSize: weights.hidden,
            eps: eps, stream: stream)
        let convolved = try convolve(
            normed, kernel: weights.convolution, dilation: weights.dilation,
            state: &convolutionState, window: &convolutionWindow, stream: stream)
        return gated + qwen4SiLU(convolved, stream: stream)
    }

    /// The causal dilated depthwise convolution: MLX's `conv1d` with one group
    /// per channel over the state and the new inputs, as mlx-vlm's
    /// `nn.Conv1d` runs it (`language.py:1471-1482`), with the weight in the
    /// input's dtype.
    static func convolve(
        _ input: MLXArray, kernel: MLXArray, dilation: Int, state: inout MLXArray?,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        var window: MLXArray?
        return try convolve(
            input, kernel: kernel, dilation: dilation, state: &state, window: &window,
            stream: stream)
    }

    static func convolve(
        _ input: MLXArray, kernel: MLXArray, dilation: Int, state: inout MLXArray?,
        window: inout MLXArray?, stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        let tokens = input.shape[0]
        let channels = input.shape[1]
        let taps = kernel.shape[1]
        let length = (taps - 1) * dilation
        let previous = state ?? MLXArray.zeros([length, channels], dtype: input.dtype)
        guard previous.shape == [length, channels], kernel.shape[0] == channels else {
            throw Qwen4Error.operatorInput(
                "PLE convolution state \(previous.shape) is not [\(length), \(channels)]")
        }
        let full = concatenated(
            [previous.asType(input.dtype, stream: stream), input], axis: 0, stream: stream)
        let output = conv1d(
            expandedDimensions(full, axis: 0, stream: stream),
            kernel.reshaped([channels, taps, 1], stream: stream).asType(input.dtype, stream: stream),
            dilation: dilation, groups: channels, stream: stream)
        state = full[(full.shape[0] - length)...]
        window = full
        return output.reshaped([tokens, channels], stream: stream)
    }

    /// The whole layer for one pass of token ids: hash, read, mix, add.
    /// Returns `hidden + out`.
    public static func forward(
        hidden: MLXArray,
        tokens: [Int],
        hasher: Qwen4NGramHasher,
        table: Qwen4NGramTable,
        weights: Weights,
        convention: Qwen4NormWeightConvention,
        eps: Float,
        state: inout State,
        dequantization: Qwen4RowDequantization = .scaleDType,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        guard tokens.count == hidden.shape.first else {
            throw Qwen4Error.operatorInput("PLE: \(tokens.count) tokens for hidden \(hidden.shape)")
        }
        var context = state.ngram
        let rows = try hasher.rows(tokens: tokens, context: &context)
        let embeddings = try table.embeddings(rows: rows, mode: dequantization, stream: stream)
            .asType(hidden.dtype, stream: stream)
        var convolution = state.convolution
        let out = try output(
            hidden: hidden, embeddings: embeddings, weights: weights, convention: convention,
            eps: eps, convolutionState: &convolution, stream: stream)
        state = State(ngram: context, convolution: convolution)
        return hidden + out
    }
}

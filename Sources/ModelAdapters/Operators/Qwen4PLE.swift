import Darwin
import Foundation
import MLX
import MLXBridge
import StorageCore

/// The hashed n-gram table, read through the affine row-page reader
/// (design sections 3.7 and 5.3).
///
/// Row `r` of the file is global n-gram row `r`, so one lookup is one
/// aligned page read; a token reads one row per hash head. Not `Sendable`: it
/// owns a file descriptor, closed on deinit.
public final class Qwen4NGramTable {
    public let path: String
    public let layout: EngramRowPageContainer.AffineLayout
    private let descriptor: Int32

    public convenience init(path: String) throws {
        let descriptor = Darwin.open(path, O_RDONLY | O_CLOEXEC)
        guard descriptor >= 0 else {
            throw StorageCoreError.posix(operation: "open", path: path, code: errno)
        }
        try self.init(descriptor: descriptor, path: path)
    }

    /// A table over a descriptor someone else opened, such as one a rooted
    /// ``ModelFileAccess`` returned beneath a verified artifact. The table owns
    /// the descriptor from here, and closes it on a refusal too.
    public init(descriptor: Int32, path: String) throws {
        do {
            layout = try EngramRowPageContainer.openAffine(fileDescriptor: descriptor, path: path)
        } catch {
            close(descriptor)
            throw error
        }
        self.path = path
        self.descriptor = descriptor
    }

    deinit { close(descriptor) }

    /// `[T, heads * rowValues]`: each token's rows concatenated in head order
    /// (`e = concat(row_0 .. row_15)`, design section 3.7).
    public func embeddings(
        rows: [[UInt64]], mode: Qwen4RowDequantization = .scaleDType,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        let read = try readRawRows(rows: rows)
        let heads = rows[0].count
        let weights = try Qwen4AffineRows.weights(read, layout: layout)
        return Qwen4AffineRows.dequantize(weights, mode: mode, stream: stream)
            .reshaped([rows.count, heads * layout.rowValues], stream: stream)
    }

    /// Raw packed/scale/bias affine rows for `rows`, without wrapping in MLX arrays.
    func readRawRows(rows: [[UInt64]]) throws -> [EngramRowPageContainer.AffineRow] {
        guard let heads = rows.first?.count, heads > 0, rows.allSatisfy({ $0.count == heads }) else {
            throw Qwen4Error.ngram("every token must read the same number of rows")
        }
        return try EngramRowPageContainer.readAffineRows(
            fileDescriptor: descriptor, path: path, layout: layout, rows: rows.flatMap { $0 })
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

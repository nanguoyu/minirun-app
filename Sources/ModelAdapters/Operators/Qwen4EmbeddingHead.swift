import Foundation
import MLX
import MLXBridge
import StorageCore

/// How affine rows read one at a time become values (design sections 3.7, 3.8).
public enum Qwen4RowDequantization: String, Sendable, Equatable, CaseIterable {
    /// MLX's `dequantize` as the publishers' `QuantizedEmbedding` calls it: it
    /// computes in the scales' dtype (BF16 for both artifacts) and returns
    /// that dtype, so the rows are what the references' embedding and n-gram
    /// lookups produce, bit for bit.
    case scaleDType = "scale-dtype"
    /// Scales and biases widened to float32 first: `scale * q + bias` with one
    /// float32 rounding. For checking against a float64 reference.
    case float32
}

/// Affine rows as ``AffineWeights``, from their bytes.
///
/// The embedding is read one row a token (2,048 packed bytes plus 64 B of
/// scales and 64 B of biases, design section 5.4) and an n-gram row comes out
/// of a row page (``EngramRowPageContainer/AffineRow``); both are a small
/// matrix of `rows` rows to dequantise.
public enum Qwen4AffineRows {

    /// - Parameters:
    ///   - packed: `rows` runs of `values * bits / 8` bytes, little-endian words.
    ///   - scales, biases: `rows` runs of `values / groupSize` BF16 values.
    public static func weights(
        packed: [UInt8], scales: [UInt8], biases: [UInt8], rows: Int, values: Int,
        bits: Int, groupSize: Int
    ) throws -> AffineWeights {
        guard rows > 0, values > 0, values % groupSize == 0, (values * bits) % 32 == 0 else {
            throw Qwen4Error.operatorInput(
                "\(rows) affine rows of \(values) values at \(bits) bits, group \(groupSize)")
        }
        let packedBytes = values * bits / 8
        let groups = values / groupSize
        guard packed.count == rows * packedBytes, scales.count == rows * groups * 2,
            biases.count == rows * groups * 2
        else {
            throw Qwen4Error.operatorInput(
                "affine rows: \(packed.count) packed, \(scales.count) scale and "
                    + "\(biases.count) bias bytes for \(rows) rows of \(values) values")
        }
        return try AffineWeights(
            packed: MLXArray(packed, [rows, packedBytes]).view(dtype: .uint32),
            scales: MLXArray(scales, [rows, groups * 2]).view(dtype: .bfloat16),
            biases: MLXArray(biases, [rows, groups * 2]).view(dtype: .bfloat16),
            groupSize: groupSize, bits: bits)
    }

    /// The rows of ``EngramRowPageContainer/readAffineRows(fileDescriptor:path:layout:rows:)``.
    public static func weights(
        _ rows: [EngramRowPageContainer.AffineRow], layout: EngramRowPageContainer.AffineLayout
    ) throws -> AffineWeights {
        guard layout.scaleDType == .bfloat16 else {
            throw Qwen4Error.operatorInput("affine row pages carry BF16 scales, got \(layout.scaleDType)")
        }
        return try weights(
            packed: rows.flatMap(\.packed), scales: rows.flatMap(\.scales),
            biases: rows.flatMap(\.biases), rows: rows.count, values: layout.rowValues,
            bits: layout.bits, groupSize: layout.groupSize)
    }

    /// `[rows, values]`, dequantised as `mode` says.
    public static func dequantize(
        _ weights: AffineWeights, mode: Qwen4RowDequantization,
        stream: StreamOrDevice = .default
    ) -> MLXArray {
        switch mode {
        case .scaleDType:
            return dequantized(
                weights.packed, scales: weights.scales, biases: weights.biases,
                groupSize: weights.groupSize, bits: weights.bits, mode: .affine, stream: stream)
        case .float32:
            return dequantized(
                weights.packed, scales: weights.scales.asType(.float32, stream: stream),
                biases: weights.biases.asType(.float32, stream: stream),
                groupSize: weights.groupSize, bits: weights.bits, mode: .affine, stream: stream)
        }
    }
}

/// The token embedding and the hyper-connection streams it starts (design
/// sections 2 and 3.8).
public enum Qwen4Embedding {

    /// `[T, D]`: rows `ids` of an affine table `[vocabulary, D]`, gathered
    /// before dequantising, as `QuantizedEmbedding` does.
    public static func rows(
        _ ids: MLXArray, table: AffineWeights, mode: Qwen4RowDequantization = .scaleDType,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        guard ids.ndim == 1, table.experts == nil else {
            throw Qwen4Error.operatorInput("embedding: ids \(ids.shape) must be [T] of a single table")
        }
        let gathered = try AffineWeights(
            packed: table.packed.take(ids, axis: 0, stream: stream),
            scales: table.scales.take(ids, axis: 0, stream: stream),
            biases: table.biases.take(ids, axis: 0, stream: stream),
            groupSize: table.groupSize, bits: table.bits)
        return Qwen4AffineRows.dequantize(gathered, mode: mode, stream: stream)
    }

    /// `repeat(embed(token), S)`: `[T, D]` to `[T, S*D]`, every stream the
    /// same (`hf-modeling:1662`, mlx-vlm's `mx.tile(h, (1, 1, hc_count))`).
    public static func streams(
        _ embedded: MLXArray, count: Int, stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        guard embedded.ndim == 2, count > 0 else {
            throw Qwen4Error.operatorInput("streams: embedded \(embedded.shape), count \(count)")
        }
        return tiled(embedded, repetitions: [1, count], stream: stream)
    }
}

/// The output head (design section 3.8): `logits = h . W^T` over the whole
/// vocabulary, after the final mixer and with no further norm.
public enum Qwen4Head {

    public static func logits(
        _ hidden: MLXArray, head: AffineWeights, stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        guard hidden.ndim == 2, head.experts == nil, hidden.shape[1] == head.inFeatures else {
            throw Qwen4Error.operatorInput("head: hidden \(hidden.shape), head in \(head.inFeatures)")
        }
        return affineMM(hidden, head, stream: stream)
    }

    /// The head as consecutive row tiles (`global00-head.tile`, 512 rows a
    /// tile, design section 5.4). Each output row depends on its own weight
    /// row only, so the concatenation is the untiled product.
    public static func logits(
        _ hidden: MLXArray, tiles: [AffineWeights], stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        guard !tiles.isEmpty else { throw Qwen4Error.operatorInput("head: no tiles") }
        let parts = try tiles.map { try logits(hidden, head: $0, stream: stream) }
        return concatenated(parts, axis: -1, stream: stream)
    }

    /// Greedy ids, one per row: the arg max, the lower id on a tie.
    public static func greedy(_ logits: MLXArray) throws -> [Int] {
        guard logits.ndim == 2, logits.shape[1] > 0 else {
            throw Qwen4Error.operatorInput("greedy: logits \(logits.shape)")
        }
        return try greedy(logits.asType(.float32).asArray(Float.self), rows: logits.shape[0])
    }

    /// Greedy ids computed on the device without copying the vocabulary row to
    /// the host: `argMax` breaks ties to the lower index and `all(isFinite)`
    /// rejects any non-finite logit.
    ///
    /// When `keepLogits` is true, `logits` is evaluated in the same barrier as
    /// `ids`, `finite`, and `alongside` so deferred host materialization
    /// retains no unevaluated parent graph. When false (e.g. MTP drafting),
    /// only `ids` and `finite` are materialized.
    public static func greedyGPU(
        _ logits: MLXArray, alongside: [MLXArray] = [], keepLogits: Bool = false,
        stream: StreamOrDevice = .default
    ) throws -> [Int] {
        guard logits.ndim == 2, logits.shape[1] > 0 else {
            throw Qwen4Error.operatorInput("greedy: logits \(logits.shape)")
        }
        let ids = argMax(logits, axis: -1, stream: stream)
        let finite = all(isFinite(logits, stream: stream), stream: stream)
        var toEval: [MLXArray] = keepLogits ? [logits, ids, finite] : [ids, finite]
        if !alongside.isEmpty {
            toEval += alongside
        }
        eval(toEval)
        guard finite.item(Bool.self) else {
            throw Qwen4Error.operatorInput("logit is not finite; refusing to choose a token")
        }
        return ids.asArray(UInt32.self).map(Int.init)
    }

    /// ``greedyGPU(_:alongside:keepLogits:stream:)``'s ids, and each row's
    /// top-1 to top-2 margin: the chosen logit minus the largest logit at
    /// any other column, in float32 of the logits' own values (0 at a tie).
    /// An MTP draft's margin, which gates the chain's depth
    /// (``Qwen4MTPGate``).
    public static func greedyWithMarginGPU(
        _ logits: MLXArray, stream: StreamOrDevice = .default
    ) throws -> (ids: [Int], margins: [Float]) {
        guard logits.ndim == 2, logits.shape[1] > 1 else {
            throw Qwen4Error.operatorInput("greedy with margin: logits \(logits.shape)")
        }
        // The chosen column is masked on the device: a column index built on
        // the host cost 22 ms a draft over the 248,320-column head.
        let values = logits.asType(.float32, stream: stream)
        let chosen = argMax(values, axis: -1, keepDims: true, stream: stream)
        let ids = chosen.squeezed(axis: -1, stream: stream)
        let others = putAlong(
            values, chosen, values: MLXArray(-Float.infinity), axis: -1, stream: stream)
        let margins = subtract(
            values.max(axis: -1, stream: stream), others.max(axis: -1, stream: stream),
            stream: stream)
        let finite = all(isFinite(logits, stream: stream), stream: stream)
        eval(ids, margins, finite)
        guard finite.item(Bool.self) else {
            throw Qwen4Error.operatorInput("logit is not finite; refusing to choose a token")
        }
        return (ids.asArray(UInt32.self).map(Int.init), margins.asArray(Float.self))
    }

    /// The same rule over logits already on the host, float32, row-major
    /// `[rows, vocabulary]`.
    public static func greedy(_ values: [Float], rows: Int) throws -> [Int] {
        guard rows > 0, values.count % rows == 0, values.count > 0 else {
            throw Qwen4Error.operatorInput("greedy: \(values.count) logits in \(rows) rows")
        }
        let vocabulary = values.count / rows
        return (0..<rows).map { row in
            var best = 0
            var bestValue = values[row * vocabulary]
            for id in 1..<vocabulary where values[row * vocabulary + id] > bestValue {
                best = id
                bestValue = values[row * vocabulary + id]
            }
            return best
        }
    }
}

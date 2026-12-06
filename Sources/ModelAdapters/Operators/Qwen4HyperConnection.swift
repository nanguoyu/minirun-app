import Foundation
import MLX
import MLXBridge

/// Qwen4's gated residual, the hyper-connection mixer (design section 3.3).
///
/// Transcribed from mlx-vlm's `Qwen4ExpGatedResidual` and
/// `_qwen4_hyper_pointwise` (`language.py:1163-1199`, `:1746-1765` at
/// `d3effe6d`), which match transformers (`modeling_qwen4_moe.py:1491-1519`),
/// and from mlx-lm's `GatedResidual` (`qwen4_exp/layers.py:685-712` at
/// `3c5fda5c`) for B's merged inject:
///
/// ```text
/// n    = RMSNorm(H, group = D)                  [T, S*D]
/// m    = silu(Down(n) / S)                      Down: S*D -> L
/// w    = sigmoid(Up(m)), viewed [T, S, D]       Up: L -> S*D
/// x    = mean over s of (w[s] * n[s])           [T, D], the branch input
/// inj  = 2 * sigmoid(Inject(n) / S)             Inject: S*D -> S
/// H'   = H + inj[s] * branch(x)                 for every stream s
/// ```
///
/// Not V4.1's hyper-connections: there is no Sinkhorn and no learned
/// combination matrix (design section 9).
public enum Qwen4GatedResidual {

    /// Where the inject logits come from.
    public enum Inject {
        /// A: a separate `block_inject_weight`, `[S, S*D]`.
        case separate(AffineWeights)
        /// B: rows `L ..< L + S` of the down projection (`lm-layers:695-712`).
        case mergedIntoDown
        /// The final mixer (`use_combine=False`): no inject at all.
        case none
    }

    /// One mixer's tensors. Every projection is 8-bit affine in both
    /// artifacts, but the widths are read from the tensors, not assumed.
    public struct Weights {
        public let normWeight: MLXArray
        public let down: AffineWeights
        public let up: AffineWeights
        public let inject: Inject
        public let streams: Int
        public let hidden: Int
        public let lowRank: Int

        public init(
            normWeight: MLXArray, down: AffineWeights, up: AffineWeights, inject: Inject,
            streams: Int, hidden: Int
        ) throws {
            let width = streams * hidden
            guard streams > 0, hidden > 0 else {
                throw Qwen4Error.operatorInput("a mixer needs streams and a hidden size")
            }
            guard normWeight.ndim == 1, normWeight.shape[0] == width else {
                throw Qwen4Error.operatorInput("hc_norm weight \(normWeight.shape) is not [\(width)]")
            }
            guard down.experts == nil, up.experts == nil, down.inFeatures == width,
                up.outFeatures == width
            else {
                throw Qwen4Error.operatorInput(
                    "mixer down \(down.outFeatures)x\(down.inFeatures) and up "
                        + "\(up.outFeatures)x\(up.inFeatures) do not fit S*D = \(width)")
            }
            let lowRank = up.inFeatures
            switch inject {
            case .separate(let matrix):
                guard down.outFeatures == lowRank, matrix.experts == nil,
                    matrix.outFeatures == streams, matrix.inFeatures == width
                else {
                    throw Qwen4Error.operatorInput(
                        "split inject: down has \(down.outFeatures) rows for rank \(lowRank), "
                            + "inject is \(matrix.outFeatures)x\(matrix.inFeatures)")
                }
            case .mergedIntoDown:
                guard down.outFeatures == lowRank + streams else {
                    throw Qwen4Error.operatorInput(
                        "merged inject: down has \(down.outFeatures) rows, rank \(lowRank) "
                            + "plus \(streams) inject rows is \(lowRank + streams)")
                }
            case .none:
                guard down.outFeatures == lowRank else {
                    throw Qwen4Error.operatorInput(
                        "final mixer: down has \(down.outFeatures) rows for rank \(lowRank)")
                }
            }
            self.normWeight = normWeight
            self.down = down
            self.up = up
            self.inject = inject
            self.streams = streams
            self.hidden = hidden
            self.lowRank = lowRank
        }
    }

    /// What a mixer hands its branch and the update after it.
    public struct Output {
        /// `[T, D]`, the branch input.
        public let mixed: MLXArray
        /// `[T, S]`, the per-stream inject weights; nil for the final mixer.
        public let inject: MLXArray?
    }

    /// The mixer over `hyper`, `[T, S*D]`.
    public static func mix(
        _ hyper: MLXArray,
        weights: Weights,
        convention: Qwen4NormWeightConvention,
        eps: Float,
        stream: StreamOrDevice = .default
    ) throws -> Output {
        let width = weights.streams * weights.hidden
        guard hyper.ndim == 2, hyper.shape[1] == width else {
            throw Qwen4Error.operatorInput("hyper-connection input \(hyper.shape) is not [T, \(width)]")
        }
        let tokens = hyper.shape[0]
        let streams = Float(weights.streams)
        let normed = try Qwen4RMSNorm.apply(
            hyper, weight: weights.normWeight, convention: convention,
            groupSize: weights.hidden, eps: eps, stream: stream)
        let projected = affineMM(normed, weights.down, stream: stream)
        let lowRank =
            weights.down.outFeatures == weights.lowRank
            ? projected : projected[0..., 0..<weights.lowRank]
        let activated = qwen4SiLU(lowRank / streams, stream: stream)
        let mix = sigmoid(affineMM(activated, weights.up, stream: stream), stream: stream)
            .reshaped([tokens, weights.streams, weights.hidden], stream: stream)
        let mixed = mean(
            mix * normed.reshaped([tokens, weights.streams, weights.hidden], stream: stream),
            axis: 1, stream: stream)

        let logits: MLXArray?
        switch weights.inject {
        case .separate(let matrix): logits = affineMM(normed, matrix, stream: stream)
        case .mergedIntoDown: logits = projected[0..., weights.lowRank...]
        case .none: logits = nil
        }
        let inject = logits.map { sigmoid($0 / streams, stream: stream) * Float(2) }
        return Output(mixed: mixed, inject: inject)
    }

    /// `H[s] + inject[s] * branch` for every stream (`vlm-language:1767-1770`).
    ///
    /// - Parameters:
    ///   - residual: `[T, S*D]`, the un-normalised streams the mixer read.
    ///   - branch: `[T, D]`, the attention, Gated DeltaNet or MoE output.
    ///   - inject: `[T, S]`, ``Output/inject``.
    public static func update(
        residual: MLXArray, branch: MLXArray, inject: MLXArray,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        guard residual.ndim == 2, branch.ndim == 2, inject.ndim == 2,
            residual.shape[0] == branch.shape[0], inject.shape[0] == branch.shape[0],
            residual.shape[1] == inject.shape[1] * branch.shape[1]
        else {
            throw Qwen4Error.operatorInput(
                "update: residual \(residual.shape), branch \(branch.shape), inject \(inject.shape)")
        }
        let injection = expandedDimensions(branch, axis: 1, stream: stream)
            * expandedDimensions(inject, axis: 2, stream: stream)
        return residual + injection.reshaped(residual.shape, stream: stream)
    }
}

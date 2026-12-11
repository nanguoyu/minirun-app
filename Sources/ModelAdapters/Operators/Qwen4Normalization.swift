import Foundation
import MLX

/// How an artifact stores the weight of a `1 + w` RMSNorm (design section 3.1).
///
/// A manifest field (`norm_weight_convention`, design section 5.5), never a
/// branch on the artifact's name: A stores `w`, B stores `bf16(1 + w)`.
/// `linear_attn.norm` (the gated norm) is plain `w` in both and is not one of
/// these.
public enum Qwen4NormWeightConvention: String, Sendable, Equatable, Codable, CaseIterable {
    /// A (mlx-vlm layout): the weight is `w`, the scale `1 + w`.
    case offsetOne = "offset_one"
    /// B (mlx-lm layout): the weight is already `bf16(1 + w)`.
    case folded
}

/// Qwen4's RMSNorm, in both weight conventions, per stream or whole.
///
/// The two conventions are not one formula with a pre-added weight: each is
/// written the way its artifact's reference computes it, so that a bf16 pass
/// rounds where that reference rounds.
///
/// - ``Qwen4NormWeightConvention/offsetOne`` is mlx-vlm's `_qwen4_rms_norm`
///   (`language.py:742-754` at `d3effe6d`), the same as transformers'
///   `Qwen4MoeTextRMSNorm` (`modeling_qwen4_moe.py:76-96`): float32 throughout,
///   `y = x * rsqrt(mean(x^2) + eps) * (1 + float32(w))`, one cast back to the
///   input dtype at the end.
/// - ``Qwen4NormWeightConvention/folded`` is mlx-lm's `RMSNorm`
///   (`qwen4_exp/layers.py:42-56` at `3c5fda5c`): over the last axis it is
///   `mx.fast.rms_norm(x, W, eps)`, one rounding; per group it is
///   `mx.fast.rms_norm(x, None, eps)`, rounded to the input dtype, and then
///   `* W` in that dtype, a second rounding.
///
/// With float32 inputs the two agree with the float64 formula to float32
/// rounding; with bf16 inputs they differ where the references differ.
public enum Qwen4RMSNorm {

    /// - Parameters:
    ///   - x: `[..., n]`.
    ///   - weight: `[n]`, as stored (`w` or `bf16(1 + w)`).
    ///   - groupSize: normalise each `groupSize` slice of the last axis alone
    ///     (`D` over the `S * D` stream vector, so each stream is normalised
    ///     alone), or the whole last axis when nil.
    public static func apply(
        _ x: MLXArray,
        weight: MLXArray,
        convention: Qwen4NormWeightConvention,
        groupSize: Int? = nil,
        eps: Float,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        guard x.ndim >= 1, let width = x.shape.last, width > 0 else {
            throw Qwen4Error.operatorInput("RMSNorm input must have a last axis, got \(x.shape)")
        }
        guard weight.ndim == 1, weight.shape[0] == width else {
            throw Qwen4Error.operatorInput(
                "RMSNorm weight \(weight.shape) does not match the last axis \(width)")
        }
        if let groupSize {
            guard groupSize > 0, width % groupSize == 0 else {
                throw Qwen4Error.operatorInput(
                    "RMSNorm group \(groupSize) does not divide the last axis \(width)")
            }
        }
        let shape = x.shape
        let grouped = Array(shape.dropLast()) + [-1, groupSize ?? width]

        switch convention {
        case .offsetOne:
            if let fused = Qwen4MetalKernels.groupedRMSNorm(
                x, weight: weight, groupSize: groupSize, eps: eps, mode: .offsetOne,
                stream: stream)
            {
                return fused
            }
            return applyReference(
                x, weight: weight, convention: convention, groupSize: groupSize, eps: eps,
                stream: stream)

        case .folded:
            guard let groupSize else {
                return MLXFast.rmsNorm(x, weight: weight, eps: eps, stream: stream)
            }
            if let fused = Qwen4MetalKernels.groupedRMSNorm(
                x, weight: weight, groupSize: groupSize, eps: eps, mode: .foldedRounded,
                stream: stream)
            {
                return fused
            }
            return applyReference(
                x, weight: weight, convention: convention, groupSize: groupSize, eps: eps,
                stream: stream)
        }
    }

    static func applyReference(
        _ x: MLXArray,
        weight: MLXArray,
        convention: Qwen4NormWeightConvention,
        groupSize: Int? = nil,
        eps: Float,
        stream: StreamOrDevice = .default
    ) -> MLXArray {
        let shape = x.shape
        let width = shape[shape.count - 1]
        let grouped = Array(shape.dropLast()) + [-1, groupSize ?? width]
        switch convention {
        case .offsetOne:
            var y = x.asType(.float32, stream: stream)
            var w = weight
            if let groupSize {
                y = y.reshaped(grouped, stream: stream)
                w = w.reshaped([-1, groupSize], stream: stream)
            }
            y = y * rsqrt(mean(square(y, stream: stream), axis: -1, keepDims: true, stream: stream) + eps,
                          stream: stream)
            y = y * (w.asType(.float32, stream: stream) + 1)
            return y.reshaped(shape, stream: stream).asType(x.dtype, stream: stream)

        case .folded:
            guard let groupSize else {
                return MLXFast.rmsNorm(x, weight: weight, eps: eps, stream: stream)
            }
            let ones = MLXArray.ones([groupSize], dtype: x.dtype)
            let normed = MLXFast.rmsNorm(
                x.reshaped(grouped, stream: stream), weight: ones, eps: eps, stream: stream
            ).reshaped(shape, stream: stream)
            return normed * weight
        }
    }
}

/// `x * sigmoid(x)`, MLX's `nn.silu`, in the input dtype.
@inline(__always)
func qwen4SiLU(_ x: MLXArray, stream: StreamOrDevice = .default) -> MLXArray {
    x * sigmoid(x, stream: stream)
}

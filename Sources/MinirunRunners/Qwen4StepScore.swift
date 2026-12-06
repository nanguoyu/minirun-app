import Foundation
import MLX
import ModelAdapters

/// One step of a stated Qwen4 run, scored the way the reference records
/// score theirs (`Tools/qwen4/reference/reference_run.py`, `step_record`).
///
/// The references' sampler is mlx-lm's and mlx-vlm's `generate_step`:
/// `logprobs = logits - mx.logsumexp(logits, keepdims=True)` in the logits'
/// own dtype (BF16 for both artifacts), then `mx.argmax`, the first index on a
/// tie. The record takes the top two of that vector widened to float32
/// (exact), with the second found by masking the first index to `-inf`. The
/// same arithmetic runs here, with MLX, on the run's own device: the logits a
/// pass returns are widened float32 copies of the head's output, so they are
/// narrowed back to the activation dtype (exact; refused if a value is not
/// representable there), and the log-softmax and the top two follow.
///
/// The margin is stated in two steps. `marginULPs` uses the reference's own
/// rule, the unit in the last place of the larger log-probability, so it
/// compares with a reference record's `margin_ulps`. `marginSteps` divides by
/// the step of the larger of the two logits in the dtype: a log-probability is
/// `logit - logsumexp`, both of which are rounded to that dtype, so near the
/// top two log-probabilities differ by multiples of the logits' step (0.125
/// for BF16 logits between 16 and 32), not of their own unit in the last place.
public struct Qwen4StepScore: Codable, Equatable, Sendable {
    public let index: Int
    /// The id fed after this step: the greedy id when free-running, the forced
    /// id when forced.
    public let token: Int
    /// The id this step was forced to feed; nil when free-running.
    public let forcedTokenID: Int?
    /// The pass's own greedy id: the arg max of the logits, the lower id on a tie.
    public let greedyTokenID: Int
    public let top1: Int
    public let top1LogProbability: Double
    public let top2: Int
    public let top2LogProbability: Double
    public let top1Logit: Double
    public let top2Logit: Double
    public let logSumExp: Double
    /// `top1LogProbability - top2LogProbability`.
    public let margin: Double
    /// One step of the dtype at the larger of the two logits; nil at zero.
    public let logitStep: Double?
    /// `margin / logitStep`.
    public let marginSteps: Double?
    /// `margin` over the unit in the last place of the larger log-probability,
    /// the reference's `margin_ulps` rule.
    public let marginULPs: Double?
    /// Entries equal to the top log-probability.
    public let tiesAtTop: Int
    /// The forced id's rank in the log-probability vector, 1 for the top, ties
    /// ordered by id as the arg max orders them; nil when free-running.
    public let forcedRank: Int?
    public let forcedLogProbability: Double?
    /// Whether `top1` is the forced id; nil when free-running.
    public let top1IsForced: Bool?
    /// Whether `top1` differs from the id fed (a free run feeds the logits'
    /// arg max, which can differ from the log-probabilities' at a rounding tie).
    public let top1IsNotToken: Bool

    static let mantissaBits: [DType: Int] = [.bfloat16: 7, .float16: 10, .float32: 23]

    /// The rule, in words, for the record.
    public static let rule =
        "logits narrowed to the head's dtype, logits - logsumexp(logits) in that dtype on the "
        + "run's device (mlx-lm's and mlx-vlm's generate_step), widened to float32; top1 the "
        + "first index of the maximum, top2 the first index of the maximum with top1 masked"

    /// One unit in the last place of `value` in `dtype`, as the reference's
    /// `ulp` computes it; nil at zero, for a non-finite value or another dtype.
    public static func ulp(_ value: Double, dtype: DType) -> Double? {
        guard let bits = mantissaBits[dtype], value != 0, value.isFinite else { return nil }
        return pow(2.0, (log2(abs(value))).rounded(.down) - Double(bits))
    }

    public static func dtypeName(_ dtype: DType) -> String {
        switch dtype {
        case .bfloat16: return "bfloat16"
        case .float16: return "float16"
        case .float32: return "float32"
        default: return "\(dtype)"
        }
    }

    /// Score one pass's logits.
    ///
    /// - Parameters:
    ///   - logits: the pass's last-position logits, widened to float32.
    ///   - dtype: the dtype the head computed them in.
    ///   - greedy: the pass's own greedy id.
    ///   - fed: the id fed after this step.
    ///   - forced: the forced id, when forced.
    public static func score(
        index: Int, logits: [Float], dtype: DType, greedy: Int, fed: Int, forced: Int?
    ) throws -> Qwen4StepScore {
        let vocabulary = logits.count
        guard vocabulary >= 2 else {
            throw Qwen4Error.operatorInput("a step needs at least two logits, got \(vocabulary)")
        }
        switch dtype {
        case .bfloat16:
            if let bad = logits.firstIndex(where: { $0.bitPattern & 0xFFFF != 0 }) {
                throw Qwen4Error.operatorInput(
                    "logit \(bad) (\(logits[bad])) is not a bfloat16 value; the head did not "
                        + "compute in the activation dtype")
            }
        case .float32: break
        default:
            throw Qwen4Error.configuration("no log-probability rule for logits in \(dtype)")
        }
        let x = MLXArray(logits, [1, vocabulary]).asType(dtype)
        let lse = x.logSumExp(keepDims: true)
        let logProbabilities = x - lse
        eval(lse, logProbabilities)
        let values = logProbabilities.asType(.float32).asArray(Float.self)
        let lseValue = Double(lse.asType(.float32).item(Float.self))

        var top1 = 0
        for id in 1..<vocabulary where values[id] > values[top1] { top1 = id }
        var top2 = top1 == 0 ? 1 : 0
        for id in 0..<vocabulary where id != top1 && values[id] > values[top2] { top2 = id }
        let ties = values.reduce(0) { $0 + ($1 == values[top1] ? 1 : 0) }

        let value1 = Double(values[top1])
        let value2 = Double(values[top2])
        let margin = value1 - value2
        let logit1 = Double(logits[top1])
        let logit2 = Double(logits[top2])
        let logitStep = ulp(Swift.max(abs(logit1), abs(logit2)), dtype: dtype)
        let ownULP = ulp(Swift.max(abs(value1), abs(value2)), dtype: dtype)

        var rank: Int?
        var forcedValue: Double?
        if let forced {
            guard (0..<vocabulary).contains(forced) else {
                throw Qwen4Error.operatorInput("forced id \(forced) is outside the vocabulary")
            }
            let target = values[forced]
            var above = 0
            for id in 0..<vocabulary where values[id] > target || (values[id] == target && id < forced) {
                above += 1
            }
            rank = above + 1
            forcedValue = Double(target)
        }
        return Qwen4StepScore(
            index: index, token: fed, forcedTokenID: forced, greedyTokenID: greedy, top1: top1,
            top1LogProbability: value1, top2: top2, top2LogProbability: value2, top1Logit: logit1,
            top2Logit: logit2, logSumExp: lseValue, margin: margin, logitStep: logitStep,
            marginSteps: logitStep.map { margin / $0 }, marginULPs: ownULP.map { margin / $0 },
            tiesAtTop: ties, forcedRank: rank, forcedLogProbability: forcedValue,
            top1IsForced: forced.map { $0 == top1 }, top1IsNotToken: top1 != fed)
    }
}

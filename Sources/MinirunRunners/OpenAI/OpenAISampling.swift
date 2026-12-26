import Foundation

/// Token sampling parameters for OpenAI-compatible inference.
///
/// When `temperature <= 0` (the default), decoding is strictly greedy (`0` bit diffs
/// against the reference greedy path, zero eager host logits copy, MTP/SAM intact).
/// When `temperature > 0`, host-side temperature + nucleus `top_p` sampling runs using
/// ``SplitMix64`` (deterministic when `seed` is provided) and greedy-only speculative
/// drafting is disabled for that turn.
public struct SamplingParameters: Sendable, Equatable, Codable {
    public var temperature: Float
    public var topP: Float
    public var seed: UInt64?

    public static let greedy = SamplingParameters(temperature: 0, topP: 1, seed: nil)

    public var isGreedy: Bool {
        temperature <= 0
    }

    public init(temperature: Float = 0, topP: Float = 1, seed: UInt64? = nil) {
        self.temperature = temperature
        self.topP = topP
        self.seed = seed
    }
}

/// Deterministic 64-bit SplitMix64 PRNG for reproducible seeded token sampling.
public struct SplitMix64: RandomNumberGenerator, Sendable {
    private var state: UInt64

    public init(seed: UInt64) {
        self.state = seed
    }

    public mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    /// Uniform IEEE-754 `Double` in `[0, 1)`.
    public mutating func nextUnitDouble() -> Double {
        Double(next() >> 11) * (1.0 / Double(1 << 53))
    }
}

/// Host-side token sampler implementing exact greedy pass-through and seeded
/// temperature + nucleus (`top_p`) sampling.
public struct HostTokenSampler: Sendable {
    public let parameters: SamplingParameters
    private var rng: SplitMix64

    public init(parameters: SamplingParameters) {
        self.parameters = parameters
        let resolvedSeed = parameters.seed ?? UInt64.random(in: UInt64.min...UInt64.max)
        self.rng = SplitMix64(seed: resolvedSeed)
    }

    /// Select the next token ID.
    ///
    /// When `parameters.isGreedy` is `true`, `logits` is never evaluated and
    /// `greedyTokenID` is returned directly (preserving 0 bit diffs and avoiding
    /// any host copy of the vocabulary logits).
    public mutating func sample(
        logits: @autoclosure () -> [Float],
        greedyTokenID: Int
    ) -> Int {
        guard !parameters.isGreedy else { return greedyTokenID }
        return sampleFromValues(logits(), greedyFallback: greedyTokenID)
    }

    /// Sample directly from materialized float32 logits.
    public mutating func sample(logits values: [Float], greedyFallback: Int = 0) -> Int {
        guard !parameters.isGreedy else {
            return Self.argmax(values) ?? greedyFallback
        }
        return sampleFromValues(values, greedyFallback: greedyFallback)
    }

    private mutating func sampleFromValues(_ values: [Float], greedyFallback: Int) -> Int {
        guard !values.isEmpty else { return greedyFallback }

        // Pass 1: find maximum finite logit safely (skipping NaN and -inf).
        var maxLogit = -Float.infinity
        var maxIndex: Int?
        for (index, value) in values.enumerated() {
            if value.isNaN { continue }
            if value == .infinity {
                // Positive infinity dominates all finite logits deterministically.
                return index
            }
            if value.isFinite, value > maxLogit {
                maxLogit = value
                maxIndex = index
            }
        }
        guard let bestIndex = maxIndex else {
            return greedyFallback
        }

        let invTemp = 1.0 / Double(parameters.temperature)
        let maxDouble = Double(maxLogit)
        // exp(-40) ~ 4.2e-18 is below Double ULP relative to exp(0) = 1.0;
        // skipping lower entries preserves Double-precision accuracy while
        // avoiding sorting 248K negligible entries on large vocabularies.
        let cutoff = -40.0

        var candidates: [(index: Int, weight: Double)] = []
        candidates.reserveCapacity(min(values.count, 512))
        var totalWeight = 0.0

        for (index, value) in values.enumerated() {
            guard value.isFinite else { continue }
            let scaled = (Double(value) - maxDouble) * invTemp
            if scaled < cutoff { continue }
            let w = exp(scaled)
            if w > 0, w.isFinite {
                candidates.append((index: index, weight: w))
                totalWeight += w
            }
        }

        guard !candidates.isEmpty, totalWeight > 0, totalWeight.isFinite else {
            return bestIndex
        }

        let topP = Double(min(max(parameters.topP, 0), 1))
        if topP < 1.0 {
            candidates.sort { lhs, rhs in
                if lhs.weight != rhs.weight { return lhs.weight > rhs.weight }
                return lhs.index < rhs.index
            }
            var nucleusWeight = 0.0
            var keepCount = 0
            let threshold = topP * totalWeight
            for candidate in candidates {
                nucleusWeight += candidate.weight
                keepCount += 1
                if nucleusWeight >= threshold { break }
            }
            let draw = rng.nextUnitDouble() * nucleusWeight
            var cumulative = 0.0
            for i in 0..<keepCount {
                cumulative += candidates[i].weight
                if draw < cumulative {
                    return candidates[i].index
                }
            }
            return candidates[keepCount - 1].index
        } else {
            let draw = rng.nextUnitDouble() * totalWeight
            var cumulative = 0.0
            for candidate in candidates {
                cumulative += candidate.weight
                if draw < cumulative {
                    return candidate.index
                }
            }
            return candidates[candidates.count - 1].index
        }
    }

    private static func argmax(_ values: [Float]) -> Int? {
        var bestIndex: Int?
        var bestValue = -Float.infinity
        for (index, value) in values.enumerated() where !value.isNaN {
            if bestIndex == nil || value > bestValue {
                bestValue = value
                bestIndex = index
            }
        }
        return bestIndex
    }
}

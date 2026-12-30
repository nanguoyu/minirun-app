import Foundation

/// Token sampling parameters for OpenAI-compatible inference.
///
/// When `temperature <= 0` (the default), decoding is strictly greedy (`0` bit diffs
/// against the reference greedy path, zero eager host logits copy, MTP/SAM intact).
/// When `temperature > 0`, host-side temperature + nucleus `top_p` sampling runs using
/// position-keyed ``SplitMix64`` draws (deterministic when `seed` is provided),
/// preserving lossless MTP/SAM speculative verification via exact deterministic-draft
/// rejection sampling.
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

    /// Returns a deterministic generator uniquely keyed by `(baseSeed, position)`.
    ///
    /// Directly jumps `position` Weyl steps so calling `next()` once at
    /// `position = 0, 1, 2, ...` yields the exact same stream as advancing
    /// `SplitMix64(seed: baseSeed)` sequentially while remaining independent of
    /// speculative batching or rollback boundaries.
    public static func keyed(seed baseSeed: UInt64, position: Int) -> SplitMix64 {
        let offset = UInt64(bitPattern: Int64(position)) &* 0x9E37_79B9_7F4A_7C15
        return SplitMix64(seed: baseSeed &+ offset)
    }
}

/// Host-side token sampler implementing exact greedy pass-through, position-keyed
/// temperature + nucleus (`top_p`) sampling, and lossless deterministic-draft
/// speculative verification.
public struct HostTokenSampler: Sendable {
    /// Result of verifying a deterministic draft chain `[d_0, ..., d_{k-1}]`
    /// against `k + 1` target verify rows (`0...k`).
    public struct SpeculativeVerification: Sendable, Equatable {
        /// Number of leading drafts confirmed by the target distribution (`0...drafts.count`).
        public let accepted: Int
        /// Emittable tokens: the `accepted` confirmed drafts followed by either
        /// the correction token sampled at the first mismatch or the bonus token
        /// sampled from row `drafts.count`. Always has count `accepted + 1`.
        public let candidates: [Int]
        /// Materialized target logits of row `accepted` when `temperature > 0`,
        /// or `nil` in greedy mode (where host logits are never copied).
        public let lastRowLogits: [Float]?

        public init(accepted: Int, candidates: [Int], lastRowLogits: [Float]? = nil) {
            self.accepted = accepted
            self.candidates = candidates
            self.lastRowLogits = lastRowLogits
        }
    }

    public let parameters: SamplingParameters
    /// Resolved base seed for this turn (`parameters.seed` or one random seed drawn at init).
    public let baseSeed: UInt64
    private var nextPosition: Int

    public init(parameters: SamplingParameters) {
        self.parameters = parameters
        self.baseSeed = parameters.seed ?? UInt64.random(in: UInt64.min...UInt64.max)
        self.nextPosition = 0
    }

    /// Select the token ID at generation index `position` using a position-keyed
    /// ``SplitMix64`` draw independent of speculative batching or rollback history.
    ///
    /// When `parameters.isGreedy` is `true`, `logits` is never evaluated and
    /// `greedyTokenID` is returned directly (preserving 0 bit diffs and avoiding
    /// any host copy of the vocabulary logits).
    public func sample(
        atPosition position: Int,
        logits: @autoclosure () -> [Float],
        greedyTokenID: Int
    ) -> Int {
        guard !parameters.isGreedy else { return greedyTokenID }
        var rng = SplitMix64.keyed(seed: baseSeed, position: position)
        return Self.sampleFromValues(
            logits(), parameters: parameters, rng: &rng, greedyFallback: greedyTokenID)
    }

    /// Sample directly from materialized float32 logits at generation index `position`.
    public func sample(
        atPosition position: Int,
        logits values: [Float],
        greedyFallback: Int = 0
    ) -> Int {
        guard !parameters.isGreedy else {
            return Self.argmax(values) ?? greedyFallback
        }
        var rng = SplitMix64.keyed(seed: baseSeed, position: position)
        return Self.sampleFromValues(
            values, parameters: parameters, rng: &rng, greedyFallback: greedyFallback)
    }

    /// Select the next sequential token ID (advancing the internal generation position).
    ///
    /// When `parameters.isGreedy` is `true`, `logits` is never evaluated and
    /// `greedyTokenID` is returned directly (preserving 0 bit diffs and avoiding
    /// any host copy of the vocabulary logits).
    public mutating func sample(
        logits: @autoclosure () -> [Float],
        greedyTokenID: Int
    ) -> Int {
        let position = nextPosition
        nextPosition += 1
        guard !parameters.isGreedy else { return greedyTokenID }
        var rng = SplitMix64.keyed(seed: baseSeed, position: position)
        return Self.sampleFromValues(
            logits(), parameters: parameters, rng: &rng, greedyFallback: greedyTokenID)
    }

    /// Sample directly from materialized float32 logits (advancing the internal position).
    public mutating func sample(logits values: [Float], greedyFallback: Int = 0) -> Int {
        let position = nextPosition
        nextPosition += 1
        guard !parameters.isGreedy else {
            return Self.argmax(values) ?? greedyFallback
        }
        var rng = SplitMix64.keyed(seed: baseSeed, position: position)
        return Self.sampleFromValues(
            values, parameters: parameters, rng: &rng, greedyFallback: greedyFallback)
    }

    /// Verifies a deterministic draft chain `[d_0, ..., d_{k-1}]` against `k + 1`
    /// target verify rows (`0...k`) using exact position-keyed rejection sampling.
    ///
    /// Because the draft proposal is deterministic (`q_i(x) = 1[x == d_i]`),
    /// drawing `x_i ~ p_target(row i)` with `SplitMix64.keyed(seed: baseSeed, position: startPosition + i)`
    /// and accepting iff `x_i == d_i` is mathematically identical to Leviathan/Chen
    /// speculative rejection sampling while guaranteeing 100% token-for-token parity
    /// with non-speculative (`depth = 0`) decoding for any fixed `seed`.
    ///
    /// When `parameters.isGreedy` is `true`, `rowLogits` is never invoked and
    /// `greedyTokenIDs` is used directly (0 bit diffs, zero host logits copy).
    /// When `parameters.isGreedy` is `false`, `rowLogits(i)` is evaluated lazily
    /// only up to the first rejected row (or bonus row `k` if all drafts match).
    public func verifyDrafts(
        startPosition: Int,
        drafts: [Int],
        greedyTokenIDs: [Int],
        rowLogits: (Int) -> [Float]
    ) -> SpeculativeVerification {
        precondition(
            greedyTokenIDs.count == drafts.count + 1,
            "verifyDrafts requires drafts.count + 1 target verify rows")
        if parameters.isGreedy {
            var accepted = 0
            while accepted < drafts.count, drafts[accepted] == greedyTokenIDs[accepted] {
                accepted += 1
            }
            return SpeculativeVerification(
                accepted: accepted,
                candidates: Array(greedyTokenIDs[0...accepted]),
                lastRowLogits: nil)
        }
        var candidates: [Int] = []
        candidates.reserveCapacity(drafts.count + 1)
        var accepted = 0
        for i in 0..<drafts.count {
            let logits = rowLogits(i)
            let sampled = sample(
                atPosition: startPosition + i,
                logits: logits,
                greedyFallback: greedyTokenIDs[i])
            candidates.append(sampled)
            if sampled == drafts[i] {
                accepted += 1
            } else {
                return SpeculativeVerification(
                    accepted: accepted,
                    candidates: candidates,
                    lastRowLogits: logits)
            }
        }
        let bonusRow = drafts.count
        let bonusLogits = rowLogits(bonusRow)
        let bonus = sample(
            atPosition: startPosition + bonusRow,
            logits: bonusLogits,
            greedyFallback: greedyTokenIDs[bonusRow])
        candidates.append(bonus)
        return SpeculativeVerification(
            accepted: accepted,
            candidates: candidates,
            lastRowLogits: bonusLogits)
    }

    private static func sampleFromValues(
        _ values: [Float],
        parameters: SamplingParameters,
        rng: inout SplitMix64,
        greedyFallback: Int
    ) -> Int {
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

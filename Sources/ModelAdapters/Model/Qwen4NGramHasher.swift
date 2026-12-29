import Foundation

/// The hashed n-gram geometry of Qwen4's PLE layer (design section 3.7).
///
/// Transcribed from transformers' `Qwen4MoeTextNGramEmbedding.__init__` and
/// `_build_layer_multipliers` (`modeling_qwen4_moe.py:757-819` at
/// `3a6f3b3f`), which mlx-vlm and mlx-lm repeat:
///
/// ```text
/// P_h          = the (g + 1)-th prime above base - 1, g = ple_index * heads + h
/// offset_h     = P_0 + ... + P_(h-1)
/// half_bound   = max(1, ((2^63 - 1) / vocab_size) / 2)
/// m_i          = 2 * (splitmix64(seed + 10007 * ple_index + GAMMA * (i + 1)) % half_bound) + 1
/// ```
///
/// with every sum modulo 2^64. Each `m_i` is odd and below `(2^63 - 1) /
/// vocab_size`, so `token * m_i` stays inside Int64 for every token id of the
/// vocabulary.
public struct Qwen4NGramGeometry: Sendable, Equatable {
    /// The unigram vocabulary, which bounds the multipliers.
    public let vocabularySize: Int
    public let ngramSize: Int
    public let headsPerNGram: Int
    public let eosTokenID: Int
    public let headVocabularySizes: [UInt64]
    public let headOffsets: [UInt64]
    /// `ngram_size` multipliers, indexed by lookback (0 = the token itself).
    public let multipliers: [Int64]
    /// Unpadded rows: the sum of the head vocabularies.
    public let rows: UInt64
    /// Rows padded to `make_ngram_vocab_size_divisible_by`; A's table holds
    /// these, the hash never addresses the padding.
    public let paddedRows: UInt64

    public var heads: Int { headVocabularySizes.count }

    /// splitmix64's increment, and the two multipliers of its finaliser.
    static let gamma: UInt64 = 0x9E37_79B9_7F4A_7C15
    static let finaliserA: UInt64 = 0xBF58_476D_1CE4_E5B9
    static let finaliserB: UInt64 = 0x94D0_49BB_1331_11EB
    /// `_PRIME_1`, the per-PLE-layer seed stride.
    static let layerSeedStride: UInt64 = 10007

    public init(config: Qwen4Config, pleLayerOrdinal: Int = 0) throws {
        try self.init(
            vocabularySize: config.vocabularySize, ngramSize: config.ngramSize,
            headsPerNGram: config.headsPerNGram, vocabularySizeBase: config.ngramVocabularySizeBase,
            divisor: config.ngramVocabularyDivisor, seed: config.ngramSeed,
            eosTokenID: config.eosTokenID, pleLayerOrdinal: pleLayerOrdinal)
    }

    /// Constructs the n-gram geometry from `config` while adopting explicit
    /// multipliers stored in a GGUF v3 container manifest
    /// (`qwen4exp.ple.layer_multipliers`).
    public init(
        config: Qwen4Config,
        explicitMultipliers: [Int64],
        pleLayerOrdinal: Int = 0
    ) throws {
        try self.init(
            vocabularySize: config.vocabularySize, ngramSize: config.ngramSize,
            headsPerNGram: config.headsPerNGram, vocabularySizeBase: config.ngramVocabularySizeBase,
            divisor: config.ngramVocabularyDivisor, seed: config.ngramSeed,
            eosTokenID: config.eosTokenID, pleLayerOrdinal: pleLayerOrdinal,
            explicitMultipliers: explicitMultipliers)
    }

    /// - Parameter pleLayerOrdinal: the PLE layer's position in
    ///   `ple_layer_ids` (0 for the one PLE layer), not its decoder index.
    public init(
        vocabularySize: Int, ngramSize: Int, headsPerNGram: Int, vocabularySizeBase: Int,
        divisor: Int, seed: Int, eosTokenID: Int, pleLayerOrdinal: Int = 0,
        explicitMultipliers: [Int64]? = nil
    ) throws {
        guard vocabularySize > 0, ngramSize >= 2, headsPerNGram > 0, vocabularySizeBase > 1,
            divisor > 0, pleLayerOrdinal >= 0
        else {
            throw Qwen4Error.ngram("an n-gram geometry needs positive sizes and n >= 2")
        }
        guard (0..<vocabularySize).contains(eosTokenID) else {
            throw Qwen4Error.ngram("EOS \(eosTokenID) is outside the vocabulary of \(vocabularySize)")
        }
        let heads = (ngramSize - 1) * headsPerNGram
        var sizes = [UInt64]()
        var offsets = [UInt64]()
        var total: UInt64 = 0
        // Each head searches from the base again, as the reference does; the
        // primes found are the consecutive primes from the base on.
        var prime = UInt64(vocabularySizeBase - 1)
        var found = 0
        let skip = pleLayerOrdinal * heads
        while sizes.count < heads {
            prime += 1
            while !Self.isPrime(prime) { prime += 1 }
            found += 1
            guard found > skip else { continue }
            sizes.append(prime)
            offsets.append(total)
            total += prime
        }
        self.vocabularySize = vocabularySize
        self.ngramSize = ngramSize
        self.headsPerNGram = headsPerNGram
        self.eosTokenID = eosTokenID
        self.headVocabularySizes = sizes
        self.headOffsets = offsets
        self.rows = total
        self.paddedRows = (total + UInt64(divisor) - 1) / UInt64(divisor) * UInt64(divisor)
        if let explicitMultipliers {
            guard explicitMultipliers.count == ngramSize else {
                throw Qwen4Error.ngram(
                    "expected \(ngramSize) n-gram multipliers, got \(explicitMultipliers.count)")
            }
            let maxToken = Int64(vocabularySize - 1)
            for (index, multiplier) in explicitMultipliers.enumerated() {
                let (prod, overflow) = maxToken.multipliedReportingOverflow(by: multiplier)
                guard multiplier > 0, !overflow, prod >= 0 else {
                    throw Qwen4Error.ngram(
                        "explicit n-gram multiplier[\(index)]=\(multiplier) is non-positive or overflows Int64 for vocab \(vocabularySize)")
                }
            }
            self.multipliers = explicitMultipliers
        } else {
            self.multipliers = Self.multipliers(
                vocabularySize: vocabularySize, ngramSize: ngramSize,
                pleLayerOrdinal: pleLayerOrdinal, seed: seed)
        }
    }

    static func splitmix64(_ value: UInt64) -> UInt64 {
        var z = value &+ gamma
        z = (z ^ (z >> 30)) &* finaliserA
        z = (z ^ (z >> 27)) &* finaliserB
        return z ^ (z >> 31)
    }

    static func multipliers(
        vocabularySize: Int, ngramSize: Int, pleLayerOrdinal: Int, seed: Int
    ) -> [Int64] {
        let multiplierMax = UInt64(Int64.max) / UInt64(max(vocabularySize, 1))
        let halfBound = max(1, multiplierMax / 2)
        let base = UInt64(bitPattern: Int64(seed)) &+ layerSeedStride &* UInt64(pleLayerOrdinal)
        return (0..<ngramSize).map { index in
            let value = base &+ gamma &* UInt64(index + 1)
            return Int64(2 * (splitmix64(value) % halfBound) + 1)
        }
    }

    /// Trial division, as the reference's `_is_prime`; the candidates are near
    /// 10^7, so the loop is at most about 1,600 divisions.
    static func isPrime(_ value: UInt64) -> Bool {
        if value < 2 { return false }
        if value % 2 == 0 { return value == 2 }
        var divisor: UInt64 = 3
        while divisor * divisor <= value {
            if value % divisor == 0 { return false }
            divisor += 2
        }
        return true
    }
}

/// The ids before a pass: the last `ngram_size - 1` tokens, oldest first.
///
/// At the start of a generation they are all EOS (`hf-modeling:866`), which
/// is also what a sequence start reads as.
public struct Qwen4NGramContext: Sendable, Equatable {
    public var previous: [Int]

    public init(previous: [Int]) {
        self.previous = previous
    }

    public static func start(_ geometry: Qwen4NGramGeometry) -> Qwen4NGramContext {
        Qwen4NGramContext(
            previous: Array(repeating: geometry.eosTokenID, count: geometry.ngramSize - 1))
    }
}

/// Which n-gram rows a token reads (design section 3.7).
///
/// ## The token context
///
/// For the token at position `p`, lookback `s` reads `token[p - s]`, unless
/// an EOS lies in `token[p - s + 1 ... p - 1]` or `p - s` is before the start,
/// in which case it reads EOS. That is transformers' `_shift_right_ignore_eos`
/// (`modeling_qwen4_moe.py:830-852`) applied to the context plus the new
/// tokens: its segment start is one past the last EOS before `p`, and the
/// lookback is valid when `p - s` is inside the segment. mlx-lm's
/// `_ngram_tokens` states the same rule recursively: lookback `s >= 2` is EOS
/// whenever lookback `s - 1` is. Only `ngram_size - 1` ids carry between
/// passes, so a prompt processed at once and one token at a time give the same
/// rows.
///
/// ## The ids
///
/// ```text
/// M_1 = (t_0 * m_0) xor (t_1 * m_1)                 bigram heads 0 ..< 8
/// M_2 = M_1 xor (t_2 * m_2)                         trigram heads 8 ..< 16
/// row = (M mod P_h) + offset_h                      a global row id
/// ```
///
/// Every product is checked: a wrapped product would be a different row,
/// silently, so a token id outside the vocabulary is refused.
public struct Qwen4NGramHasher: Sendable {
    public let geometry: Qwen4NGramGeometry

    public init(geometry: Qwen4NGramGeometry) {
        self.geometry = geometry
    }

    /// Global row ids, `[tokens][heads]`, and the context advanced past them.
    public func rows(tokens: [Int], context: inout Qwen4NGramContext) throws -> [[UInt64]] {
        let lookback = geometry.ngramSize - 1
        guard context.previous.count == lookback else {
            throw Qwen4Error.ngram(
                "the context holds \(context.previous.count) ids, the hash reads \(lookback)")
        }
        let vocabulary = geometry.vocabularySize
        for token in tokens + context.previous where !(0..<vocabulary).contains(token) {
            throw Qwen4Error.ngram("token id \(token) is outside the vocabulary of \(vocabulary)")
        }
        let eos = geometry.eosTokenID
        let history = context.previous + tokens
        var result = [[UInt64]]()
        result.reserveCapacity(tokens.count)
        var lookbacks = [Int](repeating: 0, count: geometry.ngramSize)
        for position in lookback..<history.count {
            lookbacks[0] = history[position]
            for shift in 1...lookback {
                // Lookback 1 is always the previous id; a longer lookback is
                // EOS once a shorter one is, because an EOS between them ends
                // the segment.
                lookbacks[shift] =
                    shift >= 2 && lookbacks[shift - 1] == eos ? eos : history[position - shift]
            }
            var row = [UInt64]()
            row.reserveCapacity(geometry.heads)
            var mixed = try product(lookbacks[0], geometry.multipliers[0])
            for order in 1...lookback {
                mixed ^= try product(lookbacks[order], geometry.multipliers[order])
                let first = (order - 1) * geometry.headsPerNGram
                for head in first..<(first + geometry.headsPerNGram) {
                    row.append(
                        UInt64(mixed) % geometry.headVocabularySizes[head] + geometry.headOffsets[head])
                }
            }
            result.append(row)
        }
        context.previous = Array(history.suffix(lookback))
        return result
    }

    private func product(_ token: Int, _ multiplier: Int64) throws -> Int64 {
        let (value, overflow) = Int64(token).multipliedReportingOverflow(by: multiplier)
        guard !overflow, value >= 0 else {
            throw Qwen4Error.ngram("token \(token) times \(multiplier) leaves Int64")
        }
        return value
    }
}

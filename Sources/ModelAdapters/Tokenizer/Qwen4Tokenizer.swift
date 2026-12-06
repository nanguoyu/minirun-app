import Foundation

/// Qwen4-35B-A3B's tokenizer: the official `tiktoken.model` with the
/// publisher's pre-split pattern and special tokens.
///
/// Restated from `tokenization_qwen4.py` of `Qwen/Qwen4-35B-A3B` at
/// `849378c8`, which artifact A republishes byte for byte:
///
/// - `tiktoken.model` holds 248,044 mergeable byte strings, ranks 0 to
///   248,043, one `base64 rank` pair a line. The publisher adds 276 special
///   tokens after them, ids 248,044 to 248,319, for a vocabulary of 248,320.
///   The 33 named ones come from `tokenizer_config.json` (``namedSpecialTokens``);
///   every other slot is `<|reserved_token_N|>` with its own id as N.
/// - Text is split by the pattern of ``pattern`` (run by tiktoken through
///   Rust's `fancy_regex`), and each piece's UTF-8 bytes are byte-pair merged:
///   the adjacent pair whose concatenation has the lowest rank is joined first,
///   the leftmost on a tie, until no adjacent pair is a token.
/// - `tokenize_segment(text, allow_special:)` is the publisher's only encode
///   path for chats. With `allow_special` false, special-token text is
///   ordinary text (`disallowed_special=()`); with it true, every occurrence of
///   a special token's text, the reserved ones included, is that token
///   (`allowed_special="all"`). The chat encoder passes true only for its own
///   scaffolding and false for every message text, so text a user types can
///   never become a control token. ``encode(_:allowSpecial:)`` defaults to
///   false for the same reason.
/// - `decode` joins the tokens' bytes, a special token's bytes being its text,
///   and decodes them as UTF-8 with replacement (`errors="replace"`).
///
/// The split is written out by hand below rather than given to
/// `NSRegularExpression`: the pattern's lookahead and its case-insensitive
/// group are evaluated with backtracking by `fancy_regex`, and ICU's
/// alternation and `\s` are not guaranteed to agree. Each alternative's
/// backtracking is resolved in closed form; `Tools/qwen4/fixtures/
/// qwen4_bpe_reference.py` states the same algorithm in Python and the
/// fixture generator holds it to the publisher's tokenizer on every case.
///
/// Character classes come from the platform's Unicode tables (general
/// category) and from the fixed White_Space set. A scalar assigned in a
/// Unicode version newer than the one in tiktoken's regex tables may be
/// classified differently; the fixture corpus uses assigned scalars only.
public final class Qwen4Tokenizer: @unchecked Sendable {
    public enum TokenizerError: Error, LocalizedError, Equatable {
        case invalid(String)
        case unknownPiece(String)

        public var errorDescription: String? {
            switch self {
            case .invalid(let message), .unknownPiece(let message): return message
            }
        }
    }

    /// Mergeable byte strings in `tiktoken.model`.
    public static let baseTokenCount = 248_044
    /// `num_reserved_special_tokens` of the publisher's tokenizer.
    public static let specialTokenCount = 276
    /// The model's `vocab_size`.
    public static let vocabularySize = baseTokenCount + specialTokenCount

    /// The pinned file: size and SHA-256 of `tiktoken.model` at `849378c8`,
    /// the same in artifact A. The tokenizer checks the count and contiguity of
    /// the ranks; a product caller checks these before handing the bytes over.
    public static let tiktokenModelBytes = 4_827_458
    public static let tiktokenModelSHA256 =
        "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"

    /// The publisher's `pat_str`, for the record; ``splitPieces(_:)`` is its
    /// hand-written evaluation.
    public static let pattern =
        #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"#
        + #"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#

    /// `added_tokens_decoder` of the official `tokenizer_config.json`.
    public static let namedSpecialTokens: [(id: Int, text: String)] = [
        (248_044, "<|endoftext|>"), (248_045, "<|im_start|>"), (248_046, "<|im_end|>"),
        (248_047, "<|object_ref_start|>"), (248_048, "<|object_ref_end|>"),
        (248_049, "<|box_start|>"), (248_050, "<|box_end|>"), (248_051, "<|quad_start|>"),
        (248_052, "<|quad_end|>"), (248_053, "<|vision_start|>"), (248_054, "<|vision_end|>"),
        (248_055, "<|vision_pad|>"), (248_056, "<|image_pad|>"), (248_057, "<|video_pad|>"),
        (248_058, "<tool_call>"), (248_059, "</tool_call>"), (248_060, "<|fim_prefix|>"),
        (248_061, "<|fim_middle|>"), (248_062, "<|fim_suffix|>"), (248_063, "<|fim_pad|>"),
        (248_064, "<|repo_name|>"), (248_065, "<|file_sep|>"), (248_066, "<tool_response>"),
        (248_067, "</tool_response>"), (248_068, "<think>"), (248_069, "</think>"),
        (248_070, "<|audio_start|>"), (248_071, "<|audio_end|>"), (248_072, "<tts_pad>"),
        (248_073, "<tts_text_bos>"), (248_074, "<tts_text_eod>"),
        (248_075, "<tts_text_bos_single>"), (248_076, "<|audio_pad|>"),
    ]

    public static let endOfText = 248_044
    public static let imStart = 248_045
    public static let imEnd = 248_046
    public static let thinkOpen = 248_068
    public static let thinkClose = 248_069
    /// The text configuration's `eos_token_id`, which the n-gram hash uses.
    public static let eosTokenID = endOfText
    /// `generation_config.json`'s `eos_token_id`: generation stops on either.
    public static let stopTokenIDs: Set<Int> = [imEnd, endOfText]

    /// `bytes -> rank` of the mergeable tokens.
    private let ranks: [Data: Int]
    /// Bytes of every id: the mergeable tokens, then the special tokens' text.
    private let tokenBytes: [Data?]
    private let specialIDs: [String: Int]
    /// The longest special token, in scalars; bounds the search for `>`.
    private let longestSpecial: Int

    public convenience init(contentsOf url: URL) throws {
        try self.init(data: Data(contentsOf: url))
    }

    /// Parse a verified `tiktoken.model`.
    ///
    /// Refuses anything but 248,044 distinct byte strings with ranks 0 to
    /// 248,043: a different file is a different tokenizer, and the ids it
    /// gives would be wrong without any sign of it.
    public convenience init(data: Data) throws {
        let ranks = try Self.parse(data)
        guard ranks.count == Self.baseTokenCount else {
            throw TokenizerError.invalid(
                "tiktoken.model has \(ranks.count) tokens, not \(Self.baseTokenCount)")
        }
        var seen = [Bool](repeating: false, count: Self.baseTokenCount)
        for rank in ranks.values {
            guard rank >= 0, rank < Self.baseTokenCount, !seen[rank] else {
                throw TokenizerError.invalid("tiktoken.model ranks are not 0 ..< 248044")
            }
            seen[rank] = true
        }
        try self.init(ranks: ranks)
    }

    /// A tokenizer over some of the ranks, for fixtures that carry the slice
    /// of the vocabulary their cases touch. Every single byte must be present,
    /// so that any text can at least be split into known pieces.
    convenience init(slice data: Data) throws {
        try self.init(ranks: Self.parse(data))
    }

    private init(ranks: [Data: Int]) throws {
        var tokenBytes = [Data?](repeating: nil, count: Self.vocabularySize)
        for (bytes, rank) in ranks {
            guard rank >= 0, rank < Self.baseTokenCount else {
                throw TokenizerError.invalid("tiktoken.model rank \(rank) is out of range")
            }
            guard tokenBytes[rank] == nil else {
                throw TokenizerError.invalid("tiktoken.model lists rank \(rank) twice")
            }
            tokenBytes[rank] = bytes
        }
        for value in 0...255 where ranks[Data([UInt8(value)])] == nil {
            throw TokenizerError.invalid("tiktoken.model has no token for byte \(value)")
        }
        var specialIDs: [String: Int] = [:]
        let named = Dictionary(uniqueKeysWithValues: Self.namedSpecialTokens.map { ($0.id, $0.text) })
        for id in Self.baseTokenCount..<Self.vocabularySize {
            let text = named[id] ?? "<|reserved_token_\(id)|>"
            specialIDs[text] = id
            tokenBytes[id] = Data(text.utf8)
        }
        self.ranks = ranks
        self.tokenBytes = tokenBytes
        self.specialIDs = specialIDs
        self.longestSpecial = specialIDs.keys.map { $0.unicodeScalars.count }.max() ?? 0
    }

    private static func parse(_ data: Data) throws -> [Data: Int] {
        var ranks: [Data: Int] = [:]
        ranks.reserveCapacity(baseTokenCount)
        let bytes = [UInt8](data)
        var lineStart = 0
        func line(_ start: Int, _ end: Int) throws {
            guard start < end else { return }
            guard let space = bytes[start..<end].firstIndex(of: 0x20), space > start,
                space + 1 < end,
                let encoded = Data(base64Encoded: Data(bytes[start..<space]))
            else {
                throw TokenizerError.invalid("malformed tiktoken.model line")
            }
            var rank = 0
            for digit in bytes[(space + 1)..<end] {
                guard digit >= 0x30, digit <= 0x39, rank < Int.max / 10 else {
                    throw TokenizerError.invalid("malformed tiktoken.model rank")
                }
                rank = rank * 10 + Int(digit - 0x30)
            }
            guard ranks.updateValue(rank, forKey: encoded) == nil else {
                throw TokenizerError.invalid("tiktoken.model lists a byte string twice")
            }
        }
        // The published file ends its lines with CR LF; tiktoken's loader
        // (`splitlines`) takes CR, LF and CR LF alike.
        for (index, byte) in bytes.enumerated() where byte == 0x0A || byte == 0x0D {
            try line(lineStart, index)
            lineStart = index + 1
        }
        try line(lineStart, bytes.count)
        return ranks
    }

    // MARK: - Lookups

    /// The id of a special token's text, named or reserved.
    public func specialTokenID(_ text: String) -> Int? { specialIDs[text] }

    /// The bytes an id decodes to: a mergeable token's bytes, or a special
    /// token's text. Nil for an id outside the vocabulary (or, in a slice,
    /// one the slice does not carry).
    public func bytes(of id: Int) -> Data? {
        guard id >= 0, id < tokenBytes.count else { return nil }
        return tokenBytes[id]
    }

    public func isSpecial(_ id: Int) -> Bool {
        id >= Self.baseTokenCount && id < Self.vocabularySize
    }

    // MARK: - Encode

    /// `tokenize_segment(text, allow_special:)`.
    ///
    /// With `allowSpecial` false (the default), text that spells a special
    /// token is encoded as the ordinary text it is, which is the publisher's
    /// rule for every message: data can never inject a control token. With it
    /// true, the leftmost occurrence of any special token's text becomes that
    /// token, which is how the chat encoder's own scaffolding is encoded.
    public func encode(_ text: String, allowSpecial: Bool = false) throws -> [Int] {
        let input = ScalarText(text)
        var ids: [Int] = []
        guard allowSpecial else {
            try encodeOrdinary(input, 0..<input.count, into: &ids)
            return ids
        }
        // Every special token starts with `<`, ends with `>` and has no other
        // `>`, so at one `<` at most one token can match: the text up to the
        // next `>`.
        var begin = 0
        var index = 0
        while index < input.count {
            if input.scalars[index] == "<", let (id, end) = special(at: index, in: input.scalars) {
                try encodeOrdinary(input, begin..<index, into: &ids)
                ids.append(id)
                index = end
                begin = end
                continue
            }
            index += 1
        }
        try encodeOrdinary(input, begin..<input.count, into: &ids)
        return ids
    }

    private func special(at start: Int, in scalars: [Unicode.Scalar]) -> (Int, Int)? {
        let limit = min(scalars.count, start + longestSpecial)
        var index = start + 1
        while index < limit {
            if scalars[index] == ">" {
                var text = String.UnicodeScalarView()
                text.append(contentsOf: scalars[start...index])
                guard let id = specialIDs[String(text)] else { return nil }
                return (id, index + 1)
            }
            index += 1
        }
        return nil
    }

    private func encodeOrdinary(
        _ input: ScalarText, _ range: Range<Int>, into ids: inout [Int]
    ) throws {
        guard !range.isEmpty else { return }
        for piece in Self.splitPieces(input.classes, range, scalars: input.scalars) {
            try bytePairEncode(
                Array(input.utf8[input.offsets[piece.lowerBound]..<input.offsets[piece.upperBound]]),
                into: &ids)
        }
    }

    // MARK: - Pre-split

    struct Classes: OptionSet {
        let rawValue: UInt8
        static let letter = Classes(rawValue: 1)
        static let mark = Classes(rawValue: 2)
        static let number = Classes(rawValue: 4)
        static let space = Classes(rawValue: 8)
        static let newline = Classes(rawValue: 16)
    }

    /// A text's scalars, their classes, its UTF-8 bytes and the byte offset of
    /// every scalar (and of the end).
    struct ScalarText {
        let scalars: [Unicode.Scalar]
        let classes: [Classes]
        let utf8: [UInt8]
        let offsets: [Int]
        var count: Int { scalars.count }

        init(_ text: String) {
            scalars = Array(text.unicodeScalars)
            classes = scalars.map(Qwen4Tokenizer.classes(of:))
            utf8 = Array(text.utf8)
            var offsets: [Int] = []
            offsets.reserveCapacity(scalars.count + 1)
            var offset = 0
            for scalar in scalars {
                offsets.append(offset)
                offset += UTF8.width(scalar)
            }
            offsets.append(offset)
            self.offsets = offsets
        }
    }

    /// Unicode's White_Space, which is `\s` in Rust's regex.
    static func isWhiteSpace(_ value: UInt32) -> Bool {
        switch value {
        case 0x09...0x0D, 0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F,
            0x205F, 0x3000:
            return true
        default:
            return false
        }
    }

    static func classes(of scalar: Unicode.Scalar) -> Classes {
        if scalar.value < 0x80 {
            switch scalar.value {
            case 0x0A, 0x0D: return [.space, .newline]
            case 0x09, 0x0B, 0x0C, 0x20: return .space
            case 0x30...0x39: return .number
            case 0x41...0x5A, 0x61...0x7A: return .letter
            default: return []
            }
        }
        if isWhiteSpace(scalar.value) { return .space }
        switch scalar.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter:
            return .letter
        case .nonspacingMark, .spacingMark, .enclosingMark:
            return .mark
        case .decimalNumber, .letterNumber, .otherNumber:
            return .number
        default:
            return []
        }
    }

    /// The pieces of the publisher's pattern over `range`, as scalar ranges.
    ///
    /// Leftmost-first, alternative by alternative:
    /// 1. `(?i:'s|'t|'re|'ve|'m|'ll|'d)`, where `(?i)` is simple case folding,
    ///    so `s` also matches U+017F;
    /// 2. `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`: one optional scalar that is no
    ///    newline, letter or number (a mark is allowed), then letters and
    ///    marks; if the optional scalar is not followed by one, the match is
    ///    tried again without it;
    /// 3. `\p{N}`: one number;
    /// 4. ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`: an optional space, symbols, then
    ///    newlines;
    /// 5. `\s*[\r\n]+`: the whitespace run up to and including its last
    ///    newline;
    /// 6. `\s+(?!\S)`: the whitespace run, less its last scalar unless it ends
    ///    the text;
    /// 7. `\s+`: the whitespace run.
    static func splitPieces(
        _ classes: [Classes], _ range: Range<Int>, scalars: [Unicode.Scalar]
    ) -> [Range<Int>] {
        let end = range.upperBound

        func isSymbol(_ index: Int) -> Bool {
            classes[index].isDisjoint(with: [.letter, .mark, .number, .space])
        }

        func lettersOrMarks(from start: Int) -> Int {
            var index = start
            while index < end, !classes[index].isDisjoint(with: [.letter, .mark]) { index += 1 }
            return index
        }

        func letters(at index: Int) -> Int? {
            let first = classes[index]
            if !first.contains(.newline), first.isDisjoint(with: [.letter, .number]) {
                let after = lettersOrMarks(from: index + 1)
                if after > index + 1 { return after }
            }
            let after = lettersOrMarks(from: index)
            return after > index ? after : nil
        }

        func symbols(at index: Int) -> Int? {
            var start = index
            if scalars[index] == " ", index + 1 < end, isSymbol(index + 1) { start = index + 1 }
            var next = start
            while next < end, isSymbol(next) { next += 1 }
            guard next > start else { return nil }
            while next < end, classes[next].contains(.newline) { next += 1 }
            return next
        }

        func spaces(at index: Int) -> Int? {
            guard classes[index].contains(.space) else { return nil }
            var run = index
            while run < end, classes[run].contains(.space) { run += 1 }
            var last = run - 1
            while last >= index {
                if classes[last].contains(.newline) { return last + 1 }
                last -= 1
            }
            if run == end { return run }
            if run - 1 > index { return run - 1 }
            return run
        }

        var pieces: [Range<Int>] = []
        var index = range.lowerBound
        while index < end {
            let match = contraction(scalars, at: index, end: end)
                ?? letters(at: index)
                ?? (classes[index].contains(.number) ? index + 1 : nil)
                ?? symbols(at: index)
                ?? spaces(at: index)
            // Every scalar is a letter, mark, number, space or symbol, so one
            // alternative always matches.
            let next = match ?? index + 1
            pieces.append(index..<next)
            index = next
        }
        return pieces
    }

    private static let contractions: [[Unicode.Scalar]] = [
        ["s"], ["t"], ["r", "e"], ["v", "e"], ["m"], ["l", "l"], ["d"],
    ]

    private static func folds(_ scalar: Unicode.Scalar, to letter: Unicode.Scalar) -> Bool {
        if scalar == letter { return true }
        if scalar.value == letter.value - 0x20 { return true }  // ASCII upper case
        return letter == "s" && scalar.value == 0x017F
    }

    private static func contraction(_ scalars: [Unicode.Scalar], at index: Int, end: Int) -> Int? {
        guard scalars[index] == "'" else { return nil }
        for word in contractions {
            let stop = index + 1 + word.count
            guard stop <= end else { continue }
            var matches = true
            for (offset, letter) in word.enumerated()
            where !folds(scalars[index + 1 + offset], to: letter) {
                matches = false
                break
            }
            if matches { return stop }
        }
        return nil
    }

    // MARK: - Byte-pair merge

    private struct Candidate: Comparable {
        let rank: Int
        let left: Int
        let leftVersion: Int
        let right: Int
        let rightVersion: Int

        /// Lowest rank first, then the leftmost pair, as tiktoken's scan does.
        static func < (lhs: Candidate, rhs: Candidate) -> Bool {
            if lhs.rank != rhs.rank { return lhs.rank < rhs.rank }
            return lhs.left < rhs.left
        }
    }

    private func rank(_ bytes: [UInt8], _ range: Range<Int>) -> Int? {
        ranks[Data(bytes[range])]
    }

    /// tiktoken's `byte_pair_encode` with a heap in place of its linear scan.
    ///
    /// The scan picks the adjacent pair whose join has the lowest rank, the
    /// leftmost on a tie; a heap ordered by (rank, start) with stale entries
    /// skipped picks the same pair at every step, in O(n log n) rather than
    /// O(n squared) for a long run of one character.
    private func bytePairEncode(_ bytes: [UInt8], into ids: inout [Int]) throws {
        guard !bytes.isEmpty else { return }
        if let whole = rank(bytes, 0..<bytes.count) {
            ids.append(whole)
            return
        }
        let count = bytes.count
        var partEnd = Array(1...count)
        var next = (0..<count).map { $0 + 1 < count ? $0 + 1 : -1 }
        var previous = (0..<count).map { $0 - 1 }
        var alive = [Bool](repeating: true, count: count)
        var version = [Int](repeating: 0, count: count)
        var heap = Qwen4MergeHeap<Candidate>()

        func push(_ left: Int) {
            let right = next[left]
            guard right >= 0, let rank = rank(bytes, left..<partEnd[right]) else { return }
            heap.push(Candidate(
                rank: rank, left: left, leftVersion: version[left], right: right,
                rightVersion: version[right]))
        }

        for left in 0..<(count - 1) { push(left) }
        while let candidate = heap.pop() {
            let left = candidate.left
            let right = candidate.right
            guard alive[left], alive[right], version[left] == candidate.leftVersion,
                version[right] == candidate.rightVersion, next[left] == right
            else { continue }
            partEnd[left] = partEnd[right]
            alive[right] = false
            next[left] = next[right]
            if next[right] >= 0 { previous[next[right]] = left }
            version[left] += 1
            if previous[left] >= 0 { push(previous[left]) }
            push(left)
        }
        var part = 0
        while part >= 0 {
            guard let id = rank(bytes, part..<partEnd[part]) else {
                let piece = Array(bytes[part..<partEnd[part]])
                throw TokenizerError.unknownPiece("the vocabulary has no token for bytes \(piece)")
            }
            ids.append(id)
            part = next[part]
        }
    }

    // MARK: - Decode

    /// `decode(ids)`: the ids' bytes joined and decoded as UTF-8, each
    /// maximal invalid subsequence replaced by U+FFFD, as Python's
    /// `errors="replace"` does. A special token decodes to its text. An id
    /// outside the vocabulary, which the publisher's decode refuses with an
    /// error, decodes to `<|invalid_token_N|>` so that nothing is dropped
    /// silently.
    public func decode(_ ids: [Int]) -> String {
        var bytes: [UInt8] = []
        var output = ""
        for id in ids {
            if let token = self.bytes(of: id) {
                bytes.append(contentsOf: token)
            } else {
                output += String(decoding: bytes, as: UTF8.self)
                bytes.removeAll(keepingCapacity: true)
                output += "<|invalid_token_\(id)|>"
            }
        }
        output += String(decoding: bytes, as: UTF8.self)
        return output
    }

    /// A decoder for ids that arrive one at a time.
    public func streamingDecoder() -> Qwen4StreamingDecoder {
        Qwen4StreamingDecoder(tokenizer: self)
    }
}

/// Decodes ids as they are generated without ever emitting part of a
/// character.
///
/// A token may end inside a UTF-8 sequence (a CJK character or an emoji split
/// across two tokens). ``append(_:)`` emits the text of every complete
/// sequence and holds back a trailing incomplete one, at most three bytes,
/// as long as it can still become a valid scalar. Bytes that can no longer
/// become one are emitted at once as U+FFFD, exactly as ``Qwen4Tokenizer/decode(_:)``
/// replaces them. ``finish()`` emits what is held back, replaced if it never
/// completed. The concatenation of everything emitted equals `decode` of all
/// the ids.
///
/// Scalars, not grapheme clusters, are the unit: an emoji joined by U+200D
/// may arrive in two pieces, each a complete scalar sequence, which a string
/// that appends them joins again.
public struct Qwen4StreamingDecoder {
    private let tokenizer: Qwen4Tokenizer
    private var pending: [UInt8] = []

    init(tokenizer: Qwen4Tokenizer) {
        self.tokenizer = tokenizer
    }

    /// The bytes held back, waiting for the rest of a character.
    public var pendingByteCount: Int { pending.count }

    public mutating func append(_ id: Int) -> String {
        guard let bytes = tokenizer.bytes(of: id) else {
            let flushed = String(decoding: pending, as: UTF8.self)
            pending.removeAll()
            return flushed + "<|invalid_token_\(id)|>"
        }
        pending.append(contentsOf: bytes)
        let cut = Self.completePrefixLength(pending)
        guard cut > 0 else { return "" }
        let text = String(decoding: pending[0..<cut], as: UTF8.self)
        pending.removeFirst(cut)
        return text
    }

    public mutating func finish() -> String {
        let text = String(decoding: pending, as: UTF8.self)
        pending.removeAll()
        return text
    }

    /// The length of `bytes` less a trailing sequence that is a proper prefix
    /// of a valid UTF-8 sequence. A lead byte can never continue an earlier
    /// sequence, so decoding the part before it and the part from it apart
    /// gives the same text as decoding them together.
    static func completePrefixLength(_ bytes: [UInt8]) -> Int {
        var start = bytes.count
        while start > 0, bytes.count - start < 3, bytes[start - 1] & 0xC0 == 0x80 { start -= 1 }
        guard start > 0 else { return bytes.count }
        let lead = bytes[start - 1]
        let needed: Int
        var secondLow: UInt8 = 0x80
        var secondHigh: UInt8 = 0xBF
        switch lead {
        case 0xC2...0xDF: needed = 2
        case 0xE0: needed = 3; secondLow = 0xA0
        case 0xE1...0xEC, 0xEE...0xEF: needed = 3
        case 0xED: needed = 3; secondHigh = 0x9F
        case 0xF0: needed = 4; secondLow = 0x90
        case 0xF1...0xF3: needed = 4
        case 0xF4: needed = 4; secondHigh = 0x8F
        default: return bytes.count
        }
        let have = bytes.count - (start - 1)
        guard have < needed else { return bytes.count }
        if have >= 2, !(secondLow...secondHigh).contains(bytes[start]) { return bytes.count }
        return start - 1
    }
}

/// A minimal binary min-heap.
struct Qwen4MergeHeap<Element: Comparable> {
    private var storage: [Element] = []

    var isEmpty: Bool { storage.isEmpty }

    mutating func push(_ value: Element) {
        storage.append(value)
        var child = storage.count - 1
        while child > 0 {
            let parent = (child - 1) / 2
            guard storage[child] < storage[parent] else { break }
            storage.swapAt(child, parent)
            child = parent
        }
    }

    mutating func pop() -> Element? {
        guard !storage.isEmpty else { return nil }
        if storage.count == 1 { return storage.removeLast() }
        let top = storage[0]
        storage[0] = storage.removeLast()
        var parent = 0
        while true {
            let left = parent * 2 + 1
            guard left < storage.count else { break }
            let right = left + 1
            let child = right < storage.count && storage[right] < storage[left] ? right : left
            guard storage[child] < storage[parent] else { break }
            storage.swapAt(parent, child)
            parent = child
        }
        return top
    }
}

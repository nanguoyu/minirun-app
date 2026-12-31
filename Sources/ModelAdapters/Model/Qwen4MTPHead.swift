import Foundation
import MLX
import MLXBridge
import StorageCore

/// The MTP head's resident weights (design section 3.9): the input fusion,
/// one QSA decoder layer with its MoE, and the head's own mixer. Its routed
/// experts are the expert store's unit after the decoder layers (`mtp00`),
/// read through the same pool or held slabs; its embedding and output head
/// are the main model's.
public struct Qwen4MTPHeadWeights {
    /// `pre_fc_norm_embedding`, `[D]`.
    let embeddingNorm: MLXArray
    /// `pre_fc_norm_hidden`, `[S*D]`: one norm over every stream.
    let hiddenNorm: MLXArray
    let fcEmbedding: AffineWeights
    let fcHidden: AffineWeights
    let layer: Qwen4LayerWeights
    /// `hyper_connection_mixer`, without inject.
    let mixer: Qwen4GatedResidual.Weights
    /// The routed experts' unit.
    let unit: String
    /// Bytes the arrays hold.
    public let bytes: Int

    init(
        embeddingNorm: MLXArray, hiddenNorm: MLXArray, fcEmbedding: AffineWeights,
        fcHidden: AffineWeights, layer: Qwen4LayerWeights, mixer: Qwen4GatedResidual.Weights,
        unit: String, bytes: Int
    ) {
        self.embeddingNorm = embeddingNorm
        self.hiddenNorm = hiddenNorm
        self.fcEmbedding = fcEmbedding
        self.fcHidden = fcHidden
        self.layer = layer
        self.mixer = mixer
        self.unit = unit
        self.bytes = bytes
    }
}

/// When an MTP draft chain stops before the depth it may reach: draft
/// `i + 1` is made only when draft `i`'s top-1 to top-2 logit margin is at
/// least `thresholds[i - 1]`, so the deepest chain is `thresholds.count + 1`
/// (Anemll's rule, `docs/design/speedup-100x/anemll-runtime.md` section 4).
/// Draft 1 is always made: it comes with the head's catch-up.
///
/// The gate changes only how many drafts a cycle verifies. Every id is
/// still the main model's own greedy id (``Qwen4MTPDecoding``), so a gate
/// changes no id and no step score, only the rows a verify pass computes and
/// the draft steps before it.
public struct Qwen4MTPGate: Codable, Equatable, Sendable, CustomStringConvertible {
    /// `[i - 1]`: the margin draft `i` needs for draft `i + 1` to be made.
    public let thresholds: [Float]

    public init(thresholds: [Float]) {
        self.thresholds = thresholds
    }

    /// The deepest chain the gate lets through.
    public var deepest: Int { thresholds.count + 1 }

    /// Whether a chain whose draft `drafted` (from 1) had `margin` goes on.
    public func continues(after drafted: Int, margin: Float) -> Bool {
        drafted >= 1 && drafted <= thresholds.count && margin >= thresholds[drafted - 1]
    }

    /// Anemll's gate: 0.6 after drafts 1 and 2, 1.4 after drafts 3 and 4.
    public static let anemll = Qwen4MTPGate(thresholds: [0.6, 0.6, 1.4, 1.4])

    /// A margin of 5 after every draft, for the 12-07 head: of one
    /// threshold after every draft swept from 0 to 12, the one whose
    /// modelled gain is nearest each prompt class's best (prose, reasoning
    /// and code, copy), at depth 3 and at depth 5, where 4 to 6 lie within
    /// 0.4% of it. Picked and scored on the same 13 prompts, with the M1
    /// Max's 12-07 pass costs, so it is an in-sample choice
    /// (`docs/experiments/2026-12-12-qwen4-mtp-dynamic-depth/README.md`).
    /// Chains of 4 and 5 drafts verify 5 and 6 rows: the batched verify is
    /// the decode step bit for bit only up to 5 rows (`qmvRowLimit`), so a
    /// depth of 5 needs ``Qwen4VerifyMode/rows`` until that limit moves.
    public static let calibrated = Qwen4MTPGate(thresholds: [5, 5, 5, 5])

    /// `0.6/0.6/1.4/1.4`, as ``init?(_:)`` reads it.
    public var description: String { thresholds.map { "\($0)" }.joined(separator: "/") }

    /// Thresholds separated by `/` (or `_`, which a workflow's variable
    /// takes), `anemll` or `calibrated`.
    public init?(_ text: String) {
        switch text {
        case "anemll":
            self = .anemll
            return
        case "calibrated":
            self = .calibrated
            return
        default: break
        }
        let values = text.split(whereSeparator: { $0 == "/" || $0 == "_" }).map { Float($0) }
        guard !values.isEmpty, values.allSatisfy({ $0 != nil && $0!.isFinite }) else { return nil }
        thresholds = values.map { $0! }
    }
}

/// Adaptive indirect-indexed compact draft vocabulary subset (`~32,768` base
/// + up to `4,096` prompt/seen tokens = `<= 36,864` sorted `UInt32` IDs,
/// `<= 144 KiB`) for native MTP drafting over Qwen4's `248,320`-row `lm_head`.
///
/// Zero weight copies and zero repacking (`DECISIONS.md` #2): `Qwen4NativeHead`
/// reads only the listed rows directly from the existing clean-mapped `lm_head`
/// (`~54.5 MB` DRAM read instead of `413.2 MB`, `-87%` bandwidth during MTP
/// draft), while verification ALWAYS runs the full `248,320`-row `lm_head` so
/// greedy outputs remain 100% identical (`DECISIONS.md` #4).
///
/// Qwen4's `tiktoken.model` BPE ranks partition cleanly by frequency-ordered
/// script block:
/// - `0 ..< 95_724`: ASCII / English / code / European BPE
/// - `95_724 ..< 148_320`: CJK BPE (starts at `95_724`, `'的'` = `95_726`)
/// - `148_320 ..< 248_044`: other multilingual BPE (kana, Hangul, Arabic, Indic, Cyrillic, ...)
/// - `248_044 ..< 248_077`: the 33 named special tokens (`<|endoftext|>`, `<|im_end|>`, `<think>`, ...)
///
/// The active `32,768`-row base adapts automatically between English/code, CJK,
/// and other multilingual prompts/outputs, always retains prompt and verified
/// tokens (up to `4,096` extra), and falls back to the full `lm_head` if a
/// rolling 16-token verified miss rate exceeds 37.5%.
public struct Qwen4CompactDraftVocab: Sendable, Equatable {
    public enum Band: String, Sendable, Equatable {
        case english
        case cjk
        case otherMultilingual
    }

    public static let cjkRangeStart = 95_724
    public static let cjkRangeEnd = 148_320
    public static let otherRangeStart = 148_320
    public static let otherRangeEnd = 248_044
    public static let specialRangeStart = Qwen4Tokenizer.baseTokenCount // 248_044
    public static let namedSpecialEnd = Qwen4Tokenizer.baseTokenCount + Qwen4Tokenizer.namedSpecialTokens.count // 248_077
    public static let targetBaseCount = 32_768
    public static let maxExtraTokens = Qwen4NativeHead.maxCompactDraftTokens - targetBaseCount // 4_096

    private static let versionLock = NSLock()
    private static var globalVersionCounter: UInt64 = 0
    private static func nextGlobalVersion() -> UInt64 {
        versionLock.lock()
        defer { versionLock.unlock() }
        globalVersionCounter &+= 1
        if globalVersionCounter == 0 { globalVersionCounter = 1 }
        return globalVersionCounter
    }

    public let vocabularySize: Int
    public private(set) var band: Band = .english
    public private(set) var version: UInt64
    /// Disabled automatically when verified tokens repeatedly miss even after band adaptation.
    public private(set) var isDisabledForHighMissRate = false

    private var recentScriptRing = [UInt8]() // 0 = english/ascii, 1 = cjk, 2 = other
    private var recentScriptCursor = 0
    private var extraTokens = Set<UInt32>()
    private var recentMissRing = [Bool]()
    private var recentMissCursor = 0
    private var verifiedObserved = 0
    private var dirty = true
    private var cachedIDs: [UInt32] = []

    public init(vocabularySize: Int) {
        self.vocabularySize = vocabularySize
        self.version = Self.nextGlobalVersion()
    }

    /// Static sorted, disjoint ranges for `band` totalling `targetBaseCount` (`32,768`) rows.
    static func staticRanges(for band: Band) -> [Range<Int>] {
        let special = specialRangeStart..<namedSpecialEnd // 33 tokens
        switch band {
        case .english:
            return [0..<28_672, cjkRangeStart..<(cjkRangeStart + 4_063), special]
        case .cjk:
            return [0..<8_192, cjkRangeStart..<(cjkRangeStart + 24_543), special]
        case .otherMultilingual:
            return [0..<16_384, otherRangeStart..<(otherRangeStart + 16_351), special]
        }
    }

    private static func inStaticRanges(_ id: Int, ranges: [Range<Int>]) -> Bool {
        for r in ranges where r.contains(id) { return true }
        return false
    }

    /// Whether `id` is currently covered by this compact draft vocabulary.
    public func contains(_ id: Int) -> Bool {
        guard !isDisabledForHighMissRate else { return true }
        guard id >= 0, id < vocabularySize else { return false }
        if Self.inStaticRanges(id, ranges: Self.staticRanges(for: band)) { return true }
        return extraTokens.contains(UInt32(id))
    }

    /// Observes prompt or verified tokens to select the language band, retain
    /// out-of-band context tokens, and monitor empirical miss rate.
    public mutating func observe(_ tokens: [Int], verifiedStep: Bool) {
        guard vocabularySize == Qwen4Tokenizer.vocabularySize else { return }
        var ranges = Self.staticRanges(for: band)
        for token in tokens {
            guard token >= 0, token < vocabularySize else { continue }
            if verifiedStep && !isDisabledForHighMissRate {
                verifiedObserved += 1
                let hit = Self.inStaticRanges(token, ranges: ranges) || extraTokens.contains(UInt32(token))
                if verifiedObserved > 8 {
                    if recentMissRing.count < 16 {
                        recentMissRing.append(!hit)
                    } else {
                        recentMissRing[recentMissCursor] = !hit
                        recentMissCursor = (recentMissCursor + 1) % 16
                    }
                    if recentMissRing.count == 16 && recentMissRing.filter({ $0 }).count >= 6 {
                        isDisabledForHighMissRate = true
                    }
                }
            }
            if token < Self.specialRangeStart {
                let script: UInt8
                if token >= Self.cjkRangeStart && token < Self.cjkRangeEnd {
                    script = 1
                } else if token >= Self.otherRangeStart && token < Self.otherRangeEnd {
                    script = 2
                } else {
                    script = 0
                }
                if recentScriptRing.count < 64 {
                    recentScriptRing.append(script)
                } else {
                    recentScriptRing[recentScriptCursor] = script
                    recentScriptCursor = (recentScriptCursor + 1) % 64
                }
            }
            var cjkCount = 0
            var otherCount = 0
            for s in recentScriptRing {
                if s == 1 { cjkCount += 1 }
                else if s == 2 { otherCount += 1 }
            }
            let totalScript = recentScriptRing.count
            let desiredBand: Band
            if cjkCount >= 2 && cjkCount >= otherCount && cjkCount * 5 >= totalScript {
                desiredBand = .cjk
            } else if otherCount >= 2 && otherCount > cjkCount && otherCount * 5 >= totalScript {
                desiredBand = .otherMultilingual
            } else {
                desiredBand = .english
            }
            if desiredBand != band {
                band = desiredBand
                ranges = Self.staticRanges(for: band)
                extraTokens = extraTokens.filter { !Self.inStaticRanges(Int($0), ranges: ranges) }
                recentMissRing.removeAll(keepingCapacity: true)
                recentMissCursor = 0
                dirty = true
            }
            if !Self.inStaticRanges(token, ranges: ranges),
                extraTokens.count < Self.maxExtraTokens
            {
                if extraTokens.insert(UInt32(token)).inserted {
                    dirty = true
                }
            }
        }
    }

    /// Returns the sorted ascending `UInt32` token IDs and version for
    /// `Qwen4NativeHead.encodeMargin`, or `nil` when full `lm_head` should run.
    public mutating func activeTokenIDs() -> (ids: [UInt32], version: UInt64)? {
        guard vocabularySize == Qwen4Tokenizer.vocabularySize, !isDisabledForHighMissRate else {
            return nil
        }
        if dirty {
            let ranges = Self.staticRanges(for: band)
            let extras = extraTokens.sorted()
            var merged = [UInt32]()
            merged.reserveCapacity(Self.targetBaseCount + extras.count)
            var eIdx = 0
            for range in ranges {
                let lo = UInt32(range.lowerBound)
                let hi = UInt32(range.upperBound)
                while eIdx < extras.count && extras[eIdx] < lo {
                    merged.append(extras[eIdx])
                    eIdx += 1
                }
                for id in lo..<hi {
                    merged.append(id)
                }
                while eIdx < extras.count && extras[eIdx] < hi {
                    eIdx += 1
                }
            }
            while eIdx < extras.count {
                merged.append(extras[eIdx])
                eIdx += 1
            }
            cachedIDs = merged
            version = Self.nextGlobalVersion()
            dirty = false
        }
        return (cachedIDs, version)
    }
}

/// An MTP draft chain: the ids and each draft's top-1 to top-2 margin.
public struct Qwen4MTPDraftChain: Equatable, Sendable {
    public var drafts: [Int] = []
    public var margins: [Float] = []
}

/// The MTP head's state in one conversation: its own QSA cache over the
/// positions it has consumed, the rows it has been given and not yet run,
/// and the first draft of the next cycle.
///
/// The head's cache holds an entry for a position `p` only when it was
/// computed from the main model's verified pre-mixer streams at `p` and the
/// committed token at `p + 1` (design section 2, step 6: the exact
/// catch-up). The entries a draft chain appends on its own streams are
/// provisional and trimmed before the next catch-up, whatever the walk
/// accepted. Drafts only ever cost time: nothing here reaches an id.
public struct Qwen4MTPState {
    var cache: Qwen4SparseAttentionCache
    /// Rows given and not yet run: streams `[1, S*D]` each, and the token
    /// after each row's position.
    var pendingStreams: [MLXArray] = []
    var pendingTokens: [Int] = []
    /// The streams of the last consumed position, whose next token is not
    /// known yet.
    var awaiting: MLXArray?
    /// The first draft of the next cycle, its margin and the head's output
    /// streams it came from, once every consumed position is in the cache.
    var seed: (draft: Int, margin: Float, streams: MLXArray)?
    /// Entries the last draft chain appended on its own streams.
    var provisional = 0
    /// Stops a chain early by its drafts' margins; nil drafts to the depth
    /// asked.
    public var gate: Qwen4MTPGate?
    /// The output head's first rows a draft step computes (whole head tiles);
    /// nil is the whole head. A draft is then an id among those rows; the
    /// main model still verifies it against the whole vocabulary.
    public var draftHeadRows: Int?
    /// Adaptive indirect-indexed compact draft vocabulary subset for native
    /// MTP drafting (nil on small fixture vocabularies or when disabled).
    public var compactDraftVocab: Qwen4CompactDraftVocab?

    /// Positions in the head's cache that it computed from verified streams.
    public var verifiedPositions: Int { cache.length - provisional }
    /// The deepest draft chain whose provisional entries the cache can trim.
    public var depthCapacity: Int { cache.rollbackWindow + 1 }
    /// Bytes the head's cache holds.
    public var cacheBytes: Int { cache.residentBytes }
    /// Runtime KV cache quantization mode of the head's QSA cache.
    public var kvQuantMode: Qwen4KVQuantMode { cache.quantMode }
    /// Rows waiting for a catch-up.
    public var pendingRows: Int { pendingTokens.count }
}

extension Qwen4Model {

    /// The MTP unit's dense weights, read once and kept resident.
    func loadMTPHead(
        regions: Qwen4RegionCollector? = nil, mappedBytes: UnsafeMutablePointer<Int>? = nil
    ) throws -> Qwen4MTPHeadWeights {
        let manifest = container.manifest
        guard let unit = container.mtpExpertUnits.first else {
            throw Qwen4Error.artifact("this container carries no MTP head (mtp_units has no routed experts)")
        }
        let names = manifest.streamTensors(unit: unit).filter { $0.family == "mtp_dense" }.map(\.name)
        let prefix = Qwen4ModuleLayout.mtpPrefix
        let spec = Qwen4LayerSpec(index: 0, kind: .sparseAttention, hasPLE: false, isMTP: true)
        let layerPrefix = spec.modulePrefix(config.layout)
        let layerNames = names.filter { $0.hasPrefix(layerPrefix) }
        let otherNames = names.filter { !$0.hasPrefix(layerPrefix) }
        // Held for the conversation like the other resident weights, so in
        // mappings of their own (``Qwen4HostAllocation``) or clean file-backed
        // mappings when on internal storage.
        let loadedOthers = try container.readTensorsWithMappingStats(
            otherNames, category: .layerDense, regions: regions, resident: true,
            mapsCleanFiles: options.mapsCleanResidentTensors)
        let arrays = loadedOthers.arrays
        mappedBytes?.pointee += loadedOthers.mappedBytes
        let layer = try loadLayer(
            spec, arrays: nil, regions: regions, names: layerNames, unit: unit,
            mergeResident: true, mappedBytes: mappedBytes)
        func plain(_ name: String) throws -> MLXArray {
            guard let array = arrays[prefix + name] else {
                throw Qwen4Error.artifact("\(unit) has no tensor \(prefix + name)")
            }
            return array
        }
        let mixerPrefix = prefix + "hyper_connection_mixer."
        let mixer = try Qwen4GatedResidual.Weights(
            normWeight: try plain("hyper_connection_mixer.hc_norm.weight"),
            down: try container.affine(mixerPrefix + "input_mix_weight_down", in: arrays),
            up: try container.affine(mixerPrefix + "input_mix_weight_up", in: arrays), inject: .none,
            streams: config.hyperConnectionCount, hidden: config.hiddenSize)
        let weights = Qwen4MTPHeadWeights(
            embeddingNorm: try plain("pre_fc_norm_embedding.weight"),
            hiddenNorm: try plain("pre_fc_norm_hidden.weight"),
            fcEmbedding: try container.affine(prefix + "fc_embedding", in: arrays),
            fcHidden: try container.affine(prefix + "fc_hidden", in: arrays), layer: layer,
            mixer: mixer, unit: unit,
            bytes: layer.bytes + arrays.values.reduce(0) { $0 + $1.nbytes })
        // Every dense tensor of the unit is read: the layer's (checked by
        // loadLayer) and these fifteen.
        var expected = Set([
            "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight",
            "hyper_connection_mixer.hc_norm.weight",
        ].map { prefix + $0 })
        for module in [
            "fc_embedding", "fc_hidden", "hyper_connection_mixer.input_mix_weight_down",
            "hyper_connection_mixer.input_mix_weight_up",
        ] {
            for part in ["weight", "scales", "biases"] { expected.insert("\(prefix)\(module).\(part)") }
        }
        let others = Set(names).subtracting(layerNames)
        guard others == expected else {
            throw Qwen4Error.artifact(
                "\(unit) holds dense tensors the MTP head does not read, or lacks some: "
                    + "\(others.symmetricDifference(expected).sorted())")
        }
        eval(Array(arrays.values))
        return weights
    }

    /// Installs head weights a test composed (the fixture's head is
    /// assembled from the fixture's own tensors, `Qwen4MTPFixture`).
    func installMTPHead(_ weights: Qwen4MTPHeadWeights) {
        mtpHead = weights
        nativeMTP = nil
    }

    /// A head state at the start of a conversation, or after one whose turns
    /// did not draft: an empty cache that keeps the raw indexer keys a trim
    /// of `depth - 1` provisional entries reopens.
    public func makeMTPState(depth: Int) throws -> Qwen4MTPState {
        var state = Qwen4MTPState(
            cache: try Qwen4SparseAttentionCache(
                geometry: attentionGeometry, rollbackWindow: Swift.max(0, depth),
                quantMode: options.kvQuantMode))
        if config.vocabularySize == Qwen4Tokenizer.vocabularySize,
            ProcessInfo.processInfo.environment["MINIRUN_QWEN4_COMPACT_DRAFT_VOCAB"] != "0"
        {
            state.compactDraftVocab = Qwen4CompactDraftVocab(vocabularySize: config.vocabularySize)
        }
        return state
    }

    /// The main model consumed `consumed`, whose pre-mixer streams are the
    /// rows of `streams` `[n, S*D]`: each row waits for the token after it,
    /// which is the next consumed token or, for the last, one given later
    /// (``mtpResolve(_:next:)``).
    public func mtpRecord(_ state: inout Qwen4MTPState, streams: MLXArray, consumed: [Int]) {
        precondition(streams.shape[0] == consumed.count && !consumed.isEmpty)
        state.compactDraftVocab?.observe(consumed, verifiedStep: false)
        if let awaiting = state.awaiting {
            state.pendingStreams.append(awaiting)
            state.pendingTokens.append(consumed[0])
        }
        for row in 0..<(consumed.count - 1) {
            state.pendingStreams.append(streams[row..<(row + 1)])
            state.pendingTokens.append(consumed[row + 1])
        }
        state.awaiting = streams[(consumed.count - 1)..<consumed.count]
        state.seed = nil
    }

    /// The token after the last consumed position is `next`.
    public func mtpResolve(_ state: inout Qwen4MTPState, next: Int) {
        guard let awaiting = state.awaiting else { return }
        state.compactDraftVocab?.observe([next], verifiedStep: true)
        state.pendingStreams.append(awaiting)
        state.pendingTokens.append(next)
        state.awaiting = nil
        state.seed = nil
    }

    /// Run the head over the rows it was given, in one pass: the exact
    /// catch-up. With `seeding`, the last row's logits give the next cycle's
    /// first draft.
    public func mtpCatchUp(_ state: inout Qwen4MTPState, seeding: Bool) throws {
        guard let head = mtpHead else { throw Qwen4Error.configuration("the model has no MTP head") }
        guard !state.pendingTokens.isEmpty else { return }
        precondition(state.provisional == 0)
        let streams =
            state.pendingStreams.count == 1
            ? state.pendingStreams[0] : concatenated(state.pendingStreams, axis: 0)
        let activeDraftVocab = state.draftHeadRows == nil ? state.compactDraftVocab?.activeTokenIDs() : nil
        let result = try mtpPass(
            streams: streams, nextTokens: state.pendingTokens, head: head, cache: &state.cache,
            drafts: seeding, headRows: state.draftHeadRows,
            draftTokenIDs: activeDraftVocab?.ids,
            draftTokenVersion: activeDraftVocab?.version ?? 0)
        state.pendingStreams = []
        state.pendingTokens = []
        if seeding, let draft = result.draft {
            let n = result.streams.shape[0]
            state.seed = (draft.id, draft.margin, result.streams[(n - 1)..<n])
        }
    }

    /// `depth` drafts for the positions after the pending token: the seed
    /// (the catch-up's last row), then `depth - 1` steps of the head on its
    /// own streams and the draft before. Those entries are provisional
    /// (``mtpTrim(_:)``).
    public func mtpDraft(_ state: inout Qwen4MTPState, depth: Int) throws -> [Int] {
        try mtpDraftChain(&state, depth: depth).drafts
    }

    /// ``mtpDraft(_:depth:)`` with each draft's margin. With the state's
    /// ``Qwen4MTPState/gate``, the chain stops early: after a draft whose
    /// margin the gate does not let on, and at the gate's deepest chain.
    public func mtpDraftChain(_ state: inout Qwen4MTPState, depth: Int) throws
        -> Qwen4MTPDraftChain
    {
        guard let head = mtpHead else { throw Qwen4Error.configuration("the model has no MTP head") }
        guard depth >= 1 else { return Qwen4MTPDraftChain() }
        guard state.awaiting == nil else {
            throw Qwen4Error.operatorInput("the head waits for the token after its last position")
        }
        if state.seed == nil { try mtpCatchUp(&state, seeding: true) }
        // A head given nothing yet (a state reset where no row was recorded)
        // drafts nothing: the cycle is a decode step.
        guard let seed = state.seed else { return Qwen4MTPDraftChain() }
        var chain = Qwen4MTPDraftChain(drafts: [seed.draft], margins: [seed.margin])
        var streams = seed.streams
        let activeDraftVocab = state.draftHeadRows == nil ? state.compactDraftVocab?.activeTokenIDs() : nil
        while chain.drafts.count < depth {
            if let gate = state.gate,
                !gate.continues(after: chain.drafts.count, margin: chain.margins.last!)
            {
                break
            }
            let result = try mtpPass(
                streams: streams, nextTokens: [chain.drafts.last!], head: head,
                cache: &state.cache, drafts: true, headRows: state.draftHeadRows,
                draftTokenIDs: activeDraftVocab?.ids,
                draftTokenVersion: activeDraftVocab?.version ?? 0)
            state.provisional += 1
            chain.drafts.append(result.draft!.id)
            chain.margins.append(result.draft!.margin)
            streams = result.streams
        }
        state.seed = nil
        return chain
    }

    /// Drop the entries the last draft chain appended.
    public func mtpTrim(_ state: inout Qwen4MTPState) throws {
        let arrays = try mtpTrimArrays(&state)
        if !arrays.isEmpty { eval(arrays) }
        pruneNativeKVWrappers()
    }

    /// ``mtpTrim(_:)`` without evaluating the truncated cache arrays, so a
    /// caller rolling back the main state can evaluate both in one barrier.
    public func mtpTrimArrays(_ state: inout Qwen4MTPState) throws -> [MLXArray] {
        guard state.provisional > 0 else { return [] }
        try state.cache.truncate(to: state.cache.length - state.provisional)
        state.provisional = 0
        return state.cache.arrays
    }

    /// One pass of the head over `n` rows at positions `cache.length ..< +n`:
    /// the fusion of each row's streams with the embedding of its next token,
    /// the QSA layer with its MoE, and, with `drafts`, the last row's greedy
    /// id and its top-1 to top-2 margin through the head's mixer and the main
    /// output head (its first `headRows` rows when given). Returns the
    /// layer's output streams `[n, S*D]`.
    func mtpPass(
        streams: MLXArray, nextTokens: [Int], head w: Qwen4MTPHeadWeights,
        cache: inout Qwen4SparseAttentionCache, drafts: Bool, headRows: Int? = nil,
        draftTokenIDs: [UInt32]? = nil, draftTokenVersion: UInt64 = 0
    ) throws -> (streams: MLXArray, draft: (id: Int, margin: Float)?) {
        try autoreleasepool {
            try mtpPassImpl(
                streams: streams, nextTokens: nextTokens, head: w, cache: &cache,
                drafts: drafts, headRows: headRows,
                draftTokenIDs: draftTokenIDs, draftTokenVersion: draftTokenVersion)
        }
    }

    private func mtpPassImpl(
        streams: MLXArray, nextTokens: [Int], head w: Qwen4MTPHeadWeights,
        cache: inout Qwen4SparseAttentionCache, drafts: Bool, headRows: Int? = nil,
        draftTokenIDs: [UInt32]? = nil, draftTokenVersion: UInt64 = 0
    ) throws -> (streams: MLXArray, draft: (id: Int, margin: Float)?) {
        let n = nextTokens.count
        let S = config.hyperConnectionCount
        let D = config.hiddenSize
        guard streams.ndim == 2, streams.shape[0] == n, streams.shape[1] == S * D else {
            throw Qwen4Error.operatorInput("MTP head: streams \(streams.shape) for \(n) tokens")
        }
        let dtype = options.activationDType
        let convention = container.behaviour.normConvention
        let eps = config.rmsNormEpsilon
        experts.countingPhase = .decode
        passPhase = "mtp"
        if options.nativeDecode {
            if let nativePass,
                pinnedHead != nil,
                headRows == nil,
                n >= 1,
                n <= Qwen4NativeMTP.maximumRows,
                dtype == .bfloat16,
                profile == nil
            {
                if let nativeMTP = try ensureNativeMTP(head: w, on: nativePass) {
                    let result: (streams: MLXArray, draft: (id: Int, margin: Float)?)
                    if let nativeEmbedding = nativePass.nativeEmbedding {
                        let raw = try container.readRawEmbeddingRows(nextTokens)
                        let staged = try nativeEmbedding.stage(
                            raw, streams: 1, mode: options.rowDequantization)
                        result = try nativeMTP.run(
                            stagedEmbedding: (nativeEmbedding, staged), streams: streams, cache: &cache,
                            experts: nativeMTP.resident ? nil : experts,
                            heldWidth: experts.held?.width, unit: w.unit, drafts: drafts,
                            draftTokenIDs: draftTokenIDs, draftTokenVersion: draftTokenVersion,
                            rowsWorkspace: {
                                try self.ensureNativeVerifyRows(on: nativePass, rows: n)
                                return nativePass.rowsWorkspace!
                            })
                    } else {
                        let embedded = Qwen4AffineRows.dequantize(
                            try container.embeddingRows(nextTokens), mode: options.rowDequantization
                        ).asType(dtype)
                        result = try nativeMTP.run(
                            embedded: embedded, streams: streams, cache: &cache,
                            experts: nativeMTP.resident ? nil : experts,
                            heldWidth: experts.held?.width, unit: w.unit, drafts: drafts,
                            draftTokenIDs: draftTokenIDs, draftTokenVersion: draftTokenVersion,
                            rowsWorkspace: {
                                try self.ensureNativeVerifyRows(on: nativePass, rows: n)
                                return nativePass.rowsWorkspace!
                            })
                    }
                    let mtpCapacity = Swift.max(
                        nativePass.rowsWorkspace?.rows ?? Qwen4NativeMTP.defaultRows,
                        n <= Qwen4NativeMTP.defaultRows ? Qwen4NativeMTP.defaultRows : Qwen4NativeMTP.maximumRows)
                    let mtpPriced = Qwen4NativeDecodeMemory.mtpBytes(config: config, rows: mtpCapacity)
                    guard nativeMTP.allocatedBytes <= mtpPriced else {
                        throw Qwen4Error.configuration(
                            "native MTP holds \(nativeMTP.allocatedBytes) B; its plan prices \(mtpPriced) B")
                    }
                    nativeMTPPasses += 1
                    return result
                }
            }
            nativeMTPFallbackPasses += 1
        }
        let embedded = Qwen4AffineRows.dequantize(
            try container.embeddingRows(nextTokens), mode: options.rowDequantization
        ).asType(dtype)
        let embedding = affineMM(
            try Qwen4RMSNorm.apply(
                embedded, weight: w.embeddingNorm, convention: convention, groupSize: D, eps: eps),
            w.fcEmbedding)
        let normed = try Qwen4RMSNorm.apply(
            streams.asType(dtype), weight: w.hiddenNorm, convention: convention, groupSize: S * D,
            eps: eps)
        let projected = affineMM(normed.reshaped([n * S, D]), w.fcHidden).reshaped([n, S, D])
        var hidden = (projected + expandedDimensions(embedding, axis: 1)).reshaped([n, S * D])

        let attention = try Qwen4GatedResidual.mix(
            hidden, weights: w.layer.attentionMixer, convention: convention, eps: eps)
        guard let inject = attention.inject, case .sparseAttention(let qsa) = w.layer.mixer else {
            throw Qwen4Error.operatorInput("the MTP layer is not a QSA layer with an inject")
        }
        let result: Qwen4SparseAttention.Result
        if n == 1 {
            result = try Qwen4SparseAttention.decode(
                hidden: attention.mixed, geometry: attentionGeometry, weights: qsa, cache: &cache)
        } else if n <= 4 {
            result = try Qwen4SparseAttention.verify(
                hidden: attention.mixed, geometry: attentionGeometry, weights: qsa, cache: &cache)
        } else {
            result = try Qwen4SparseAttention.prefill(
                hidden: attention.mixed, geometry: attentionGeometry, weights: qsa, cache: &cache,
                attentionScoreBytes: options.attentionScoreBytes)
        }
        hidden = try Qwen4GatedResidual.update(residual: hidden, branch: result.output, inject: inject)
        if n > 4 { eval(hidden) }
        let feedForward = try Qwen4GatedResidual.mix(
            hidden, weights: w.layer.feedForwardMixer, convention: convention, eps: eps)
        guard let feedForwardInject = feedForward.inject else {
            throw Qwen4Error.operatorInput("the MTP layer's MLP mixer has no inject")
        }
        let moeOutput: MLXArray
        var moeOperand: Qwen4ExpertOperand?
        if n >= 2 && n <= 4 {
            let moe = try verifyMixtureOfExperts(
                feedForward.mixed, weights: w.layer, unit: w.unit, mode: .batched, clock: nil)
            moeOutput = moe.output
            moeOperand = moe.operand
        } else {
            let moe = try mixtureOfExperts(feedForward.mixed, weights: w.layer, unit: w.unit)
            moeOutput = moe.output
            moeOperand = moe.operand
        }
        defer { moeOperand?.complete() }
        hidden = try Qwen4GatedResidual.update(
            residual: hidden, branch: moeOutput, inject: feedForwardInject)
        eval([hidden] + cache.arrays)
        guard drafts else { return (hidden, nil) }
        let mixed = try Qwen4GatedResidual.mix(
            hidden[(n - 1)..<n], weights: w.mixer, convention: convention, eps: eps
        ).mixed
        let logits = try headLogitsOutsideCycle(mixed, rows: headRows)
        let chosen = try Qwen4Head.greedyWithMarginGPU(logits)
        return (hidden, (chosen.ids[0], chosen.margins[0]))
    }
}

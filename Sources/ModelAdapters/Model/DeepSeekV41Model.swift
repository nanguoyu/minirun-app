import Foundation
import MLX
import MLXBridge

/// What one V4.1 block needs to run, in the form the operators take it.
///
/// A block is assembled by a *source* — a fixture in a test, an opened unit in
/// the runner — and the model never learns which. That is the same seam V4 has
/// between ``DeepSeekV4ModelArtifact`` and its layer readers, and it exists
/// here for the same reason: the arithmetic was established against fixtures in
/// phases 1 and 2, and phase 3 must be able to run exactly that arithmetic over
/// 517 GB of container without a second implementation of it.
public struct DeepSeekV41BlockWeights {
    /// The six mHC tensors and the two norms.
    public let hyper: DeepSeekV41DenseBlock.HyperWeights
    /// Attention, including whichever of the compressor and indexer this
    /// block's mode publishes.
    public let attention: DeepSeekV41AttentionWeights
    /// `ffn.gate.weight`, `[experts, hidden]` — read as float32 by the router.
    public let gateWeight: MLXArray
    /// `ffn.gate.bias`, `[experts]`.
    public let gateBias: MLXArray
    public let sharedGate: BlockFP8Weights
    public let sharedDown: BlockFP8Weights
    public let sharedUp: BlockFP8Weights
    /// The routed experts, a half-tile at a time.
    public let experts: DeepSeekV41RoutedExpertSource
    /// Present on `engram_layer_ids` and nowhere else.
    public let engram: Engram?

    /// One Engram module's three tensors and its page reader.
    public struct Engram {
        public let keyValue: BlockFP8Weights
        public let queryWeight: MLXArray
        public let keyWeight: MLXArray
        public let rowProvider: DeepSeekV41EngramRowProvider

        public init(
            keyValue: BlockFP8Weights, queryWeight: MLXArray, keyWeight: MLXArray,
            rowProvider: DeepSeekV41EngramRowProvider
        ) {
            self.keyValue = keyValue
            self.queryWeight = queryWeight
            self.keyWeight = keyWeight
            self.rowProvider = rowProvider
        }
    }

    public init(
        hyper: DeepSeekV41DenseBlock.HyperWeights,
        attention: DeepSeekV41AttentionWeights,
        gateWeight: MLXArray,
        gateBias: MLXArray,
        sharedGate: BlockFP8Weights,
        sharedDown: BlockFP8Weights,
        sharedUp: BlockFP8Weights,
        experts: DeepSeekV41RoutedExpertSource,
        engram: Engram? = nil
    ) {
        self.hyper = hyper
        self.attention = attention
        self.gateWeight = gateWeight
        self.gateBias = gateBias
        self.sharedGate = sharedGate
        self.sharedDown = sharedDown
        self.sharedUp = sharedUp
        self.experts = experts
        self.engram = engram
    }
}

/// Where a V4.1 forward gets its weights.
///
/// ``withBlock(_:_:)`` is scoped rather than a getter because that is the whole
/// of the storage-native discipline: a source that pins a block returns the
/// same arrays every call, and a source that streams one reads it, hands it
/// over, and releases it when the body returns. The model expresses no opinion.
public protocol DeepSeekV41WeightSource: AnyObject {
    /// `[tokens, hidden]` bfloat16 embedding rows, in the order given.
    func embeddingRows(_ tokens: [Int]) throws -> MLXArray
    /// `norm.weight` from `global00`.
    func finalNormWeight() throws -> MLXArray
    /// `[tokens, vocabulary]` float32 logits from the normalized hidden state.
    /// The head is 1.32 GB, so how it is read — resident, or in row windows —
    /// is the source's decision and not the model's.
    func logits(normalized: MLXArray) throws -> MLXArray
    /// Run `body` with block `index` available. What happens to those weights
    /// afterwards is the source's business.
    func withBlock<R>(
        _ index: Int, _ body: (DeepSeekV41BlockWeights) throws -> R
    ) throws -> R
    /// ``withBlock(_:_:)``; when `outputDownSource` is true, requests `wo_a`'s
    /// Block-FP8 weight (``DeepSeekV41AttentionWeights/outputDownSource``),
    /// which the native chain reads directly. ``DeepSeekV41ModelArtifact``
    /// always supplies `outputDownSource` on both pinned and streamed blocks;
    /// custom sources may use this flag to hand it over on demand.
    func withBlock<R>(
        _ index: Int, outputDownSource: Bool, _ body: (DeepSeekV41BlockWeights) throws -> R
    ) throws -> R
    /// ``withBlock(_:_:)``; when `stageNext` is false, tells a streaming source
    /// not to begin reading block `index + 1` ahead because this pass will not
    /// visit it (e.g. final block or last active block of a CED-skipped chunk).
    func withBlock<R>(
        _ index: Int, stageNext: Bool, _ body: (DeepSeekV41BlockWeights) throws -> R
    ) throws -> R
    /// Issue the Engram page reads for a token's rows before block 0 runs.
    ///
    /// `rows` is `[engramBlockOrdinal][token][column]` — the hasher's own
    /// output transposed to the order the tables are addressed in. The default
    /// does nothing, which is right for a source whose rows are already in
    /// memory.
    func prefetchEngramRows(_ rows: [[[Int]]]) throws
    /// The resident `[vocabulary, hidden]` output head matrix when pinned in
    /// memory, or `nil` when the head is streamed row-by-row from storage.
    func pinnedHeadWeight() -> MLXArray?
    /// Records pinned output-head bytes served when a native chain reads
    /// ``pinnedHeadWeight()`` directly.
    func recordPinnedHeadServed()
    /// Snapshot of routed experts currently resident in the per-layer slab pool
    /// for `block`, or `nil` when unavailable. Read-only diagnostic hook.
    func heldRoutedExperts(block: Int) -> Set<Int>?
    /// Returns the resident block weights for `block` when that block's dense
    /// tensors are pinned in memory and remain valid without streaming teardown,
    /// or `nil` when `block` is streamed.
    func pinnedBlockWeights(_ index: Int) -> DeepSeekV41BlockWeights?
    /// Records one pinned block served when a native chain reads
    /// ``pinnedBlockWeights(_:)`` directly.
    func recordPinnedBlockServed(_ index: Int)
}

extension DeepSeekV41WeightSource {
    public func withBlock<R>(
        _ index: Int, outputDownSource: Bool, _ body: (DeepSeekV41BlockWeights) throws -> R
    ) throws -> R {
        try withBlock(index, body)
    }

    public func withBlock<R>(
        _ index: Int, stageNext: Bool, _ body: (DeepSeekV41BlockWeights) throws -> R
    ) throws -> R {
        try withBlock(index, body)
    }

    public func prefetchEngramRows(_ rows: [[[Int]]]) throws {}
    public func pinnedHeadWeight() -> MLXArray? { nil }
    public func recordPinnedHeadServed() {}
    public func heldRoutedExperts(block: Int) -> Set<Int>? { nil }
    public func pinnedBlockWeights(_ index: Int) -> DeepSeekV41BlockWeights? { nil }
    public func recordPinnedBlockServed(_ index: Int) {}
}

/// Where a run's Engram row addresses come from.
///
/// The addresses are integers and carry n-gram state across the prefill/decode
/// split, so this is a stateful object rather than a function: one is built per
/// generation and advanced exactly once per token.
///
/// It is a seam rather than a direct use of ``DeepSeekV41EngramHasher`` because
/// that type is built on the **published** constants — the multipliers from
/// `np.random.default_rng(10007 * layer_id)` and the 24 primes per block drawn
/// against a 16,000,000-entry hash space — which are properties of the shipped
/// checkpoint and not of a configuration. A model built at another geometry
/// (the mini checkpoint the end-to-end fixture runs at) has its own primes, and
/// a model that reached for the shipped ones there would be hashing with a
/// different table than the reference it is being compared to.
public protocol DeepSeekV41EngramIndexSource: AnyObject {
    /// `[token][engramBlock][column]` for the next tokens, advancing the
    /// n-gram state by exactly `tokenIDs.count` positions.
    func rows(forTokens tokenIDs: [Int]) throws -> [[[Int]]]

    /// Captures an opaque snapshot of the n-gram state for speculative verify
    /// rollback, or `nil` when this index source does not support rollback.
    func saveSnapshot() -> Any?

    /// Restores a snapshot previously returned by ``saveSnapshot()``.
    func restoreSnapshot(_ snapshot: Any) throws
}

extension DeepSeekV41EngramIndexSource {
    public func saveSnapshot() -> Any? { nil }

    public func restoreSnapshot(_ snapshot: Any) throws {
        throw DeepSeekV41Error.engram("Engram index source does not support rollback")
    }
}

/// The published hasher as an index source.
///
/// Construction is where the configuration and the shipped constants are held
/// against each other: a checkpoint whose compressed vocabulary is not the one
/// the multipliers were drawn from would rehash the whole table, and that is a
/// refusal here rather than 384 million rows of plausible noise.
public final class DeepSeekV41PublishedEngramIndexSource: DeepSeekV41EngramIndexSource {
    var hasher: DeepSeekV41EngramHasher

    public init(map: DeepSeekV41EngramTokenMap.Map, config: DeepSeekV41Config) throws {
        guard config.engramCompressedVocabularySize
            == DeepSeekV41EngramConstants.compressedVocabularySize
        else {
            throw DeepSeekV41Error.engram(
                "this checkpoint declares \(config.engramCompressedVocabularySize) compressed "
                    + "Engram classes; the shipped multipliers are drawn from "
                    + "\(DeepSeekV41EngramConstants.compressedVocabularySize)")
        }
        guard config.engramLayerIDs == DeepSeekV41EngramConstants.layerIDs else {
            throw DeepSeekV41Error.engram(
                "this checkpoint has Engram at \(config.engramLayerIDs); the shipped "
                    + "constants are for \(DeepSeekV41EngramConstants.layerIDs)")
        }
        guard config.engramRowCounts.map({ Int($0) })
            == DeepSeekV41EngramConstants.rowCounts
        else {
            throw DeepSeekV41Error.engram(
                "this checkpoint's Engram tables have \(config.engramRowCounts) rows; the "
                    + "shipped primes sum to \(DeepSeekV41EngramConstants.rowCounts)")
        }
        self.hasher = try DeepSeekV41EngramHasher(map: map)
    }

    public func rows(forTokens tokenIDs: [Int]) throws -> [[[Int]]] {
        try hasher.rows(forTokens: tokenIDs)
    }

    public func saveSnapshot() -> Any? {
        hasher.stateWords
    }

    public func restoreSnapshot(_ snapshot: Any) throws {
        guard let words = snapshot as? [Int64] else {
            throw DeepSeekV41Error.engram("invalid Engram hasher snapshot")
        }
        try hasher.restore(stateWords: words)
    }
}

/// The per-block state a V4.1 run carries between passes.
///
/// Every entry is a cache the reference carries in a module attribute: the
/// sliding-window ring, the main-KV latents and index keys of the four source
/// blocks, the compressor's partial group, and the shared runtime.
///
/// ## The shared runtime is carried, not rebuilt
///
/// `SharedAttentionRuntime` is a **module-level global** in the reference —
/// `shared_attn = SharedAttentionRuntime()` beside the class, with the comment
/// "nothing needs resetting between forwards" — so what a block published in
/// one pass is what a block that publishes nothing reads in the next. At the
/// inference revision before ``DeepSeekV41UpstreamInference/revision`` that was
/// load-bearing: a ratio-2 encoder source published `index_k` only when its
/// group completed, so on every other decode step blocks 2 through 19 scored
/// against block 20's keys from the previous token. Upstream `8b3cec70` made
/// every owner publish its own keys on every step, so no published block reads
/// another pass's keys any more; the runtime is still carried, because that is
/// the reference's structure and a per-pass rebuild would be a second model of
/// it (`docs/experiments/2026-11-10-v41-upstream-october.md`).
public struct DeepSeekV41GenerationState {
    var caches: [DeepSeekV41AttentionCaches]
    let shared: DeepSeekV41SharedAttentionRuntime
    let engramIndices: (any DeepSeekV41EngramIndexSource)?
    var nextPosition: Int
    var positionLimit: Int
    /// Every token id a pass has consumed, in position order. A session
    /// snapshot is bound to exactly these ids (``DeepSeekV41SessionState``).
    var consumedTokenIDs: [Int]
    /// How many of those ids the position-0 prefill took as one block. Every
    /// later id went one pass each, so this number and the ids are the whole
    /// shape of the computation (ADR 0023), and a snapshot records it.
    var firstBlockTokenCount: Int
    /// The longest pass the first block was prefilled in: the block itself
    /// when it went in one pass, shorter when the plan's pass was. Part of the
    /// computation's shape beside ``firstBlockTokenCount``; zero before it.
    var prefillPassTokenCount: Int
    /// Every later turn's block this state took at its offset, in order
    /// (``DeepSeekV41Model/extend(tokenIDs:state:passTokens:cancellationCheck:onBlockCompleted:)``).
    /// Every consumed id after the first block and outside these went one pass
    /// of its own. With the first block, the whole shape of the computation.
    var laterBlockSpans: [DeepSeekV41LaterBlock]

    init(
        caches: [DeepSeekV41AttentionCaches],
        shared: DeepSeekV41SharedAttentionRuntime,
        engramIndices: (any DeepSeekV41EngramIndexSource)?,
        nextPosition: Int,
        positionLimit: Int,
        consumedTokenIDs: [Int] = [],
        firstBlockTokenCount: Int = 0,
        prefillPassTokenCount: Int? = nil,
        laterBlockSpans: [DeepSeekV41LaterBlock] = []
    ) {
        self.caches = caches
        self.shared = shared
        self.engramIndices = engramIndices
        self.nextPosition = nextPosition
        self.positionLimit = positionLimit
        self.consumedTokenIDs = consumedTokenIDs
        self.firstBlockTokenCount = firstBlockTokenCount
        self.prefillPassTokenCount = prefillPassTokenCount ?? firstBlockTokenCount
        self.laterBlockSpans = laterBlockSpans
    }

    /// Absolute position the next decode step consumes.
    public var position: Int { nextPosition }
    /// The run-scoped ceiling chosen before prefill.
    public var decodePositionLimit: Int { positionLimit }
    public var blockCount: Int { caches.count }
    /// The ids the passes so far consumed, position by position.
    public var tokenIDs: [Int] { consumedTokenIDs }
    /// The length of the block the position-0 prefill took; zero before it.
    public var firstBlockTokens: Int { firstBlockTokenCount }
    /// The longest pass that block was prefilled in; zero before it.
    public var prefillPassTokens: Int { prefillPassTokenCount }
    /// The later turns' blocks, in order; empty when every later id went one
    /// pass each.
    public var laterBlocks: [DeepSeekV41LaterBlock] { laterBlockSpans }

    /// Drop every retained cache. A released state is terminal.
    public mutating func release() {
        caches.removeAll(keepingCapacity: false)
        consumedTokenIDs.removeAll(keepingCapacity: false)
        firstBlockTokenCount = 0
        prefillPassTokenCount = 0
        laterBlockSpans.removeAll(keepingCapacity: false)
        nextPosition = 0
    }
}

/// One later turn's block, as a state took it: `tokens` ids from position
/// `start`, in passes of at most `passTokens`.
public struct DeepSeekV41LaterBlock: Codable, Equatable, Sendable {
    public let start: Int
    public let tokens: Int
    public let passTokens: Int

    public init(start: Int, tokens: Int, passTokens: Int) {
        self.start = start
        self.tokens = tokens
        self.passTokens = passTokens
    }
}

/// Where a pass hands out the last token's residual stream, block by block.
///
/// Nothing in a run reads this and the product never installs one. It exists
/// because a whole-model disagreement reports one number — the logits differ —
/// and that number cannot say *which* of forty blocks started it. With this,
/// the same comparison a test makes against the reference's final logits can be
/// made against every block boundary, which turns a bug report into a
/// bisection. The reference has the same seam
/// (`v41_dense_reference.BLOCK_STREAM_TRACE`) and records the same tensor.
public protocol DeepSeekV41ForwardTrace: AnyObject {
    /// `stream` is `[multiplicity, hidden]` for the pass's **last** token,
    /// as it stands *before* `block` runs; `block == blockCount` is the state
    /// after the last block, before the final norm.
    func recordStream(block: Int, stream: MLXArray)
    /// The attention branch's own output for the pass's last token,
    /// `[hidden]` — before the mHC expansion folds it back into the stream.
    func recordAttention(block: Int, output: MLXArray)
    /// The MoE branch's own output for the pass's last token, `[hidden]`.
    func recordFeedForward(block: Int, output: MLXArray)

    // The whole-pass instruments. Every token of the pass rather than the last
    // one, because a prefill disagreement can start at any of its positions and
    // the reference's hooks see every one of them
    // (`Tools/v41_flash/streaming_reference.py --trace-dir`). The default for
    // each is to do nothing, so a trace that wants only the last token's
    // streams is unchanged.

    /// A pass begins: `tokenIDs` at absolute positions `startPosition...`.
    func beginPass(startPosition: Int, tokenIDs: [Int])
    /// `stream` is `[tokens, multiplicity, hidden]` and `preMix`
    /// `[tokens, multiplicity]`, as they stand *before* `block` runs and before
    /// any Engram on that block: what block `block - 1` returned. `block ==
    /// blockCount` is the state the final collapse reads.
    func recordStreamState(block: Int, stream: MLXArray, preMix: MLXArray)
    /// The attention branch's output, `[tokens, hidden]`, before `hc_post`.
    func recordAttentionBranch(block: Int, output: MLXArray)
    /// The MoE branch's output, `[tokens, hidden]`, before `hc_post`.
    func recordFeedForwardBranch(block: Int, output: MLXArray)
    /// Every token's routing decision at `block`, as the router made it.
    func recordRouting(block: Int, selection: DeepSeekV41Router.Selection)
    /// The compressed positions a block that *selects* chose, per token: the
    /// Top-K list exactly as handed to sparse attention (offset applied,
    /// unreachable entries `-1`), and the candidate mask where this block is
    /// the candidate source.
    func recordIndexSelection(
        block: Int, indices: [[Int]], offset: Int, candidateMask: [[Bool]]?)
    /// Engram at `block`: the table rows each token addressed, and the
    /// expanded stream it returned, `[tokens, multiplicity, hidden]`.
    func recordEngram(block: Int, rows: [[Int]], output: MLXArray)
    /// The pass has produced its logits.
    func endPass(greedyTokenID: Int)
}

extension DeepSeekV41ForwardTrace {
    public func recordStream(block: Int, stream: MLXArray) {}
    public func recordAttention(block: Int, output: MLXArray) {}
    public func recordFeedForward(block: Int, output: MLXArray) {}
    public func beginPass(startPosition: Int, tokenIDs: [Int]) {}
    public func recordStreamState(block: Int, stream: MLXArray, preMix: MLXArray) {}
    public func recordAttentionBranch(block: Int, output: MLXArray) {}
    public func recordFeedForwardBranch(block: Int, output: MLXArray) {}
    public func recordRouting(block: Int, selection: DeepSeekV41Router.Selection) {}
    public func recordIndexSelection(
        block: Int, indices: [[Int]], offset: Int, candidateMask: [[Bool]]?
    ) {}
    public func recordEngram(block: Int, rows: [[Int]], output: MLXArray) {}
    public func endPass(greedyTokenID: Int) {}
}

/// Lazy host-readable backing for one native-head step's float32 logits.
protocol DeepSeekV41LazyLogitsSource: AnyObject, Sendable {
    var count: Int { get }
    func values() -> [Float]
}

/// One pass's logits and the token greedy decoding picked.
public struct DeepSeekV41Step: Sendable, Equatable {
    private enum LogitsStorage: Sendable {
        case eager([Float])
        case lazy(any DeepSeekV41LazyLogitsSource)
    }

    private let storage: LogitsStorage
    public let greedyTokenID: Int
    public let completedBlocks: Int

    /// Full float32 logits vector (`[vocabulary]`). Materializes lazily on first
    /// access when backed by a native GPU head buffer.
    public var logits: [Float] {
        switch storage {
        case .eager(let values): return values
        case .lazy(let source): return source.values()
        }
    }

    /// Number of logits in this step without forcing lazy host materialization.
    public var logitsCount: Int {
        switch storage {
        case .eager(let values): return values.count
        case .lazy(let source): return source.count
        }
    }

    /// Whether every logit is known finite without forcing lazy host
    /// materialization (the GPU argmax verifies finiteness of all logits).
    public var allLogitsFinite: Bool {
        switch storage {
        case .eager(let values): return values.allSatisfy(\.isFinite)
        case .lazy: return true
        }
    }

    /// A Sendable closure that returns the logits vector on demand without
    /// materializing eagerly on intermediate decode tokens.
    public var logitsProvider: @Sendable () -> [Float] {
        switch storage {
        case .eager(let values): return { values }
        case .lazy(let source): return { source.values() }
        }
    }

    public init(logits: [Float], greedyTokenID: Int, completedBlocks: Int) {
        self.storage = .eager(logits)
        self.greedyTokenID = greedyTokenID
        self.completedBlocks = completedBlocks
    }

    init(
        lazyLogits: any DeepSeekV41LazyLogitsSource,
        greedyTokenID: Int,
        completedBlocks: Int
    ) {
        self.storage = .lazy(lazyLogits)
        self.greedyTokenID = greedyTokenID
        self.completedBlocks = completedBlocks
    }

    public static func == (lhs: DeepSeekV41Step, rhs: DeepSeekV41Step) -> Bool {
        lhs.greedyTokenID == rhs.greedyTokenID
            && lhs.completedBlocks == rhs.completedBlocks
            && lhs.logits == rhs.logits
    }
}

/// DeepSeek V4.1 Flash's text path: `Transformer.forward` over forty blocks.
///
/// ## What the reference does, and what this does
///
/// ```python
/// h = self.embed(tokens)                       # [b, s, dim]
/// h = h.unsqueeze(2).repeat(1, 1, hc_mult, 1)  # the four residual streams
/// pre_mix = make_identity_pre_mix(h)           # block 0 reads copy 0
/// shared = SharedAttentionRuntime()
/// for layer in self.layers:
///     h, pre_mix = layer(h, start_pos, pre_mix, shared, ...)
/// h = self.norm(layer.hc_pre(h, pre_mix))
/// return self.head(h)
/// ```
///
/// with Engram called on the *expanded* stream before blocks 1 and 14, which is
/// where ``DeepSeekV41DenseBlock/threading(stream:preMix:hyper:hyperGeometry:attention:moe:engram:phaseAccounting:diagnostics:profile:)``
/// puts it.
///
/// ### Prefill is exact
///
/// All forty blocks run over every prompt token. DeepSeek's serving path runs
/// only the encoder over the prompt and then replays the last `window_size`
/// tokens through the decoder, and says in its own report that this is not
/// mathematically equivalent. A gate against a reference run cannot be taken
/// against an approximation, so the exact path is what ships and bounded replay
/// is not implemented at all — an absent optimisation being better than a
/// silent one.
///
/// ### The Engram reads are issued before block 0
///
/// The 48 row addresses a token needs depend only on token ids, so they are
/// known before any compute starts. ``forward(tokens:state:cancellationCheck:onBlockCompleted:)``
/// hashes first, hands the addresses to the source's
/// ``DeepSeekV41WeightSource/prefetchEngramRows(_:)``, and only then runs
/// block 0. Engram sits at blocks 1 and 14, so block 1's rows have one block of
/// compute to hide behind and block 14's have thirteen.
public final class DeepSeekV41Model {
    public let config: DeepSeekV41Config
    /// Which of the four CSA2 jobs each block has, derived once.
    public let modes: [DeepSeekV41AttentionMode]
    let source: any DeepSeekV41WeightSource
    let geometries: [DeepSeekV41AttentionGeometry]
    let tables: [DeepSeekV41RotaryTable]
    let hyperGeometry: DeepSeekV41DenseBlock.HyperGeometry
    let expertActivation: DeepSeekV41ExpertActivation
    /// Whether the routed gather's operands are evaluated as they are built.
    /// See ``DeepSeekV41RoutedExperts/perExpertOutputs(_:expertIDs:routingWeights:swiGLULimit:source:activation:boundsLiveOperands:schedule:diagnostics:phaseAccounting:stream:)``.
    private let boundsLiveOperands: Bool
    /// How a multi-token pass walks each block's routed experts. See
    /// ``DeepSeekV41ExpertSchedule``; a decode step is token-major either way.
    public let expertSchedule: DeepSeekV41ExpertSchedule
    private let diagnostics: DeepSeekV4Diagnostics
    private let phaseAccounting: DeepSeekV4PhaseAccounting?
    let makeEngramIndices: (() throws -> any DeepSeekV41EngramIndexSource)?
    /// Nil in every run. See ``DeepSeekV41ForwardTrace``.
    public var trace: (any DeepSeekV41ForwardTrace)?
    /// Nil in every run unless opt-in `MINIRUN_V41_DSPARK_TRACE` is active.
    /// Records `(tokenID, top-k expert IDs, h.mean(dim=2))` per token (prefill
    /// and decode) with zero overhead when nil.
    public var dsparkTrace: DeepSeekV41DSparkTraceWriter?
    /// Optional callback invoked after prefill, extend, decode, or verify with
    /// `(startPosition, mainHiddensBF16)` where each row is `[targetCount * hidden]`
    /// raw bfloat16 bits of `h.mean(dim=2)` captured at `config.draftTargetLayerIDs`
    /// right after Engram and before attention (`inference/model.py@314113f8` L1257).
    /// Nil unless `DeepSeekV41NativeDSpark` is active (`0 B` and `0` dispatches when nil).
    public var onDSparkMainHiddens: ((_ startPosition: Int, _ mainHiddensBF16: [[UInt16]]) -> Void)?
    /// Nil in every run. See ``DeepSeekV41IndexObserver``.
    public var indexObserver: (any DeepSeekV41IndexObserver)?
    /// Nil unless a run profiles its passes (``DeepSeekV41DecodeProfile``).
    /// Nil takes no timestamps and adds no evaluation.
    public var profile: DeepSeekV41DecodeProfile?
    /// Nil unless a run turns the native decode pass on
    /// (``DeepSeekV41NativePass``); a one-token block's routed experts then
    /// run on its queue.
    public var nativePass: DeepSeekV41NativePass?

    /// The native layer chain (``DeepSeekV41NativeChain``): one-token decode
    /// passes on one Metal queue, waiting once a block. Nil, every pass runs
    /// on MLX.
    public var nativeChain: DeepSeekV41NativeChain?

    /// Exact CED prefill layer skipping telemetry and wide-prefill Engram
    /// deduplication counters accumulated across this model's lifetime.
    public struct PrefillAccelerationStats: Equatable, Sendable {
        public var cedChunksEvaluated = 0
        public var cedChunksWithSkippedBlocks = 0
        public var cedSkippedBlockPasses = 0
        public var cedSkippedTokenBlocks = 0
        public var engramCalls = 0
        public var engramTotalTokens = 0
        public var engramProjectedTuples = 0
        public var engramTotalRowLookups = 0
        public var engramUniqueRowLookups = 0

        public init() {}
    }

    /// When true (the default), non-final prefill/extend chunks skip trailing
    /// decoder blocks `b >= cedStartBlock` whenever at least
    /// `(numberOfLayers - b) * (slidingWindow - 1) + 1` tokens follow in later
    /// chunks of the same call. Preserves bit-identical final logits and all
    /// layers' final sliding-window rings, global KV, index keys, and Engram
    /// state. Automatically bypassed when `trace != nil` or `indexObserver != nil`.
    public var enablesCEDPrefill: Bool = true
    /// When true (the default), multi-token Engram calls deduplicate unique
    /// row IDs before reads/dequantization and unique 24-id tuples before `wkv`.
    public var enablesEngramDeduplication: Bool = true
    /// Cumulative prefill acceleration telemetry for this model instance.
    public private(set) var prefillAccelerationStats = PrefillAccelerationStats()

    /// The first backbone block eligible for exact CED prefill skipping: one
    /// past the last global KV / candidate source layer (21 for published V4.1
    /// Flash). Blocks `>= cedStartBlock` write only their own sliding-window
    /// ring and never publish global KV, index keys, or a candidate mask.
    public var cedStartBlock: Int {
        guard let lastKV = config.keyValueSourceLayers.max() else {
            return config.numberOfLayers
        }
        let lastProducer = max(lastKV, config.candidateSourceLayer)
        return min(config.numberOfLayers, lastProducer + 1)
    }

    /// Exact causal sliding-window tail tokens required after a non-final chunk
    /// for `block` (`cedStartBlock ..< numberOfLayers`) to be skipped at zero
    /// bit differences: `(numberOfLayers - block) * (slidingWindow - 1) + 1`.
    public func cedTailTokens(forBlock block: Int) -> Int {
        guard block >= cedStartBlock, block < config.numberOfLayers else {
            return .max
        }
        let layersFromHere = config.numberOfLayers - block
        return layersFromHere * (config.slidingWindow - 1) + 1
    }

    /// Number of leading blocks `0 ..< count` that must execute on a chunk when
    /// `remainingAfterPass` tokens follow in later chunks of the same
    /// `prefill` or `extend` call.
    public func cedActiveBlockCount(remainingAfterPass: Int) -> Int {
        guard enablesCEDPrefill,
            remainingAfterPass > 0,
            trace == nil,
            indexObserver == nil,
            dsparkTrace == nil
        else {
            return config.numberOfLayers
        }
        let start = cedStartBlock
        guard start < config.numberOfLayers else { return config.numberOfLayers }
        for block in start..<config.numberOfLayers {
            if remainingAfterPass >= cedTailTokens(forBlock: block) {
                return block
            }
        }
        return config.numberOfLayers
    }
    /// Backbone blocks only. The three DSpark blocks are published and named,
    /// and the text path does not run them (ADR 0017 found V4's drafter did
    /// not pay at this arm length; V4.1's is deferred for the same reason).
    public var blockCount: Int { config.numberOfLayers }

    /// The positions this model answers for: a prefill, a restored session
    /// and every decode step must stay inside `0..<positionCount`.
    ///
    /// It costs nothing to state the checkpoint's own ceiling here. The rotary
    /// rows are computed for the positions a pass touches
    /// (``DeepSeekV41RotaryTable/isOnDemand``), so no table is built for the
    /// positions a session has not reached; what remains refused is a count past
    /// `max_position_embeddings`.
    public let positionCount: Int

    /// What *held* per-block rotary tables would cost, at a geometry and a
    /// position count. The model no longer builds them; this is the arithmetic
    /// behind ``rotaryTableBudgetBytes`` and the record it cites.
    ///
    /// One table per backbone block holds `positionCount x ropeHeadDimension/2`
    /// float32 cosines and the same again in sines.
    public static func rotaryTableBytes(
        positionCount: Int, config: DeepSeekV41Config
    ) -> UInt64 {
        let perBlock = UInt64(max(0, positionCount))
            .multipliedReportingOverflow(by: UInt64(max(0, config.ropeHeadDimension) / 2))
            .partialValue
            .multipliedReportingOverflow(by: 8)  // float32 cosine + float32 sine
            .partialValue
        return perBlock
            .multipliedReportingOverflow(by: UInt64(max(0, config.numberOfLayers)))
            .partialValue
    }

    /// The envelope the eager rotary tables were allowed, kept as the record
    /// of why they went. Nothing is refused against it any more: the model
    /// computes rotary rows per pass (see ``positionCount``).
    ///
    /// ## Why there is a ceiling at all
    ///
    /// `max_position_embeddings` is a property of the *checkpoint*, not a
    /// working set: DeepSeek V4.1 Flash declares **1,048,576**. Forty blocks of
    /// float32 cosines and sines over a million positions at
    /// `rope_head_dim = 64` is 40 x 1,048,576 x 32 x 8 =
    /// **10,737,418,240 B — exactly 10.0 GiB**, and ``init`` builds them before
    /// a single weight byte is read.
    ///
    /// On a Mac that disappeared into the floor the budget is measured from,
    /// which is why the phase 3 arms never saw it and why the run record's
    /// "entry footprint" was 10.0 GiB. On the owner's iPhone 16 Pro it was the
    /// whole story: three chats on 2026-09-11 were killed by Jetsam at
    /// 5,234 / 5,084 / ~5,100 MB resident — about nineteen blocks into this
    /// loop — before the flight recorder could write one sample.
    ///
    /// 256 MiB is 26,214 positions at the published geometry: forty-five times
    /// the iPhone product's 512-token prompt plus 64-token reply and
    /// twenty-five times the Mac's 768 plus 256, well above any
    /// stated harness arm, and forty times below the allocation that killed the
    /// phone. A caller that needs more says so by needing more positions, and
    /// gets a refusal it can read instead of a `SIGKILL` it cannot.
    public static let rotaryTableBudgetBytes: UInt64 = 256 << 20

    /// - Parameters:
    ///   - engramIndices: builds the row-address source one generation uses.
    ///     Required when the configuration has Engram blocks — absent is a
    ///     refusal there rather than a model that quietly skips them.
    public init(
        config: DeepSeekV41Config,
        source: any DeepSeekV41WeightSource,
        engramIndices: (() throws -> any DeepSeekV41EngramIndexSource)? = nil,
        positionCount: Int,
        expertActivation: DeepSeekV41ExpertActivation = .referenceFP8,
        boundsLiveOperands: Bool = false,
        expertSchedule: DeepSeekV41ExpertSchedule = .expertMajor,
        phaseAccounting: DeepSeekV4PhaseAccounting? = nil,
        diagnostics: DeepSeekV4Diagnostics = .validating
    ) throws {
        guard positionCount > 0, positionCount <= config.maximumPositionCount else {
            throw DeepSeekV41Error.configuration(
                "position count \(positionCount) is outside 1...\(config.maximumPositionCount)")
        }
        if !config.engramLayerIDs.isEmpty, engramIndices == nil {
            throw DeepSeekV41Error.engram(
                "this configuration has Engram at blocks \(config.engramLayerIDs) and no "
                    + "row-address source was supplied")
        }
        self.config = config
        self.source = source
        self.positionCount = positionCount
        self.makeEngramIndices = engramIndices
        self.expertActivation = expertActivation
        self.boundsLiveOperands = boundsLiveOperands
        self.expertSchedule = expertSchedule
        self.phaseAccounting = phaseAccounting
        self.diagnostics = diagnostics
        self.hyperGeometry = DeepSeekV41DenseBlock.HyperGeometry(config: config)
        var geometries = [DeepSeekV41AttentionGeometry]()
        var tables = [DeepSeekV41RotaryTable]()
        var modes = [DeepSeekV41AttentionMode]()
        geometries.reserveCapacity(config.numberOfLayers)
        for block in 0..<config.numberOfLayers {
            let geometry = try DeepSeekV41AttentionGeometry(block: block, config: config)
            geometries.append(geometry)
            modes.append(geometry.mode)
            tables.append(
                try DeepSeekV41RotaryTable.forBlock(
                    block, config: config, positionCount: positionCount, onDemand: true))
        }
        self.geometries = geometries
        self.tables = tables
        self.modes = modes
    }

    // MARK: - Generation

    /// Prefill the whole prompt and return the first token together with the
    /// state every later decode step advances.
    ///
    /// - Parameter passTokens: the longest pass. A prompt longer than it is
    ///   prefilled in passes of this many ids, the last one shorter: the
    ///   first at position 0, each later one a block at a later position over
    ///   the state the one before left. Nil is one pass. The memory plan
    ///   chooses it from the budget (`DeepSeekV41ProductMemoryPlan.prefillPassTokens`),
    ///   because what a pass holds beside the weights and the state grows
    ///   with its length (``DeepSeekV41PassTransient``).
    ///
    ///   Where a pass boundary changes arithmetic: every row of a later pass
    ///   is computed as the decode step at its position would compute it (the
    ///   window, the compressor groups, the reachable counts and the index
    ///   layout), while every row of the first pass is the reference's
    ///   prefill. The two differ only in the order sparse attention meets a
    ///   row's window slots and in the batched kernels' accumulation order,
    ///   so passes of different lengths agree within rounding, as a prefill
    ///   and a decode loop do; the record states the length.
    ///   `DeepSeekV41PrefillPassTests` measures the difference.
    public func prefill(
        tokenIDs: [Int],
        decodePositionLimit: Int,
        passTokens: Int? = nil,
        cancellationCheck: () throws -> Void = {},
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void = { _, _ in }
    ) throws -> (step: DeepSeekV41Step, state: DeepSeekV41GenerationState) {
        guard !tokenIDs.isEmpty else {
            throw DeepSeekV41Error.configuration("prefill requires at least one token")
        }
        let length = Swift.min(passTokens ?? tokenIDs.count, tokenIDs.count)
        guard length >= 1 else {
            throw DeepSeekV41Error.configuration("a prefill pass of \(length) tokens")
        }
        // Against `positionCount`, the positions this model answers for: a
        // limit past them is a run that would refuse at a rotation somewhere in
        // the middle of a pass rather than here.
        guard decodePositionLimit >= tokenIDs.count,
            decodePositionLimit <= positionCount
        else {
            throw DeepSeekV41Error.configuration(
                "decode position limit \(decodePositionLimit) cannot hold a "
                    + "\(tokenIDs.count)-token prompt inside the \(positionCount) "
                    + "positions this model was built for")
        }
        try validate(tokenIDs)
        var caches = [DeepSeekV41AttentionCaches]()
        caches.reserveCapacity(config.numberOfLayers)
        for block in 0..<config.numberOfLayers {
            caches.append(try DeepSeekV41AttentionCaches(geometry: geometries[block]))
        }
        var state = DeepSeekV41GenerationState(
            caches: caches,
            shared: DeepSeekV41SharedAttentionRuntime(),
            engramIndices: try makeEngramIndices?(),
            nextPosition: 0,
            positionLimit: decodePositionLimit)
        // Each pass reports its own blocks, as every decode pass does: the
        // progress a caller draws is per block, and a pass walks all of them.
        var step: DeepSeekV41Step?
        for first in stride(from: 0, to: tokenIDs.count, by: length) {
            let end = Swift.min(tokenIDs.count, first + length)
            let pass = Array(tokenIDs[first..<end])
            let remainingAfter = tokenIDs.count - end
            let isFinal = (end == tokenIDs.count)
            let activeBlocks = cedActiveBlockCount(remainingAfterPass: remainingAfter)
            prefillAccelerationStats.cedChunksEvaluated += 1
            if let produced = try forward(
                tokens: pass, state: &state,
                activeBlockCount: activeBlocks,
                computesLogits: isFinal || trace != nil,
                cancellationCheck: cancellationCheck,
                onBlockCompleted: onBlockCompleted)
            {
                step = produced
            }
        }
        state.firstBlockTokenCount = tokenIDs.count
        state.prefillPassTokenCount = length
        return (step!, state)
    }

    /// Advance one token through every block cache.
    ///
    /// `state` is `inout` because a V4.1 pass replaces the four main-KV caches
    /// and forty window rings in place: holding a second complete generation so
    /// the step could be retried would double the largest state a run carries,
    /// which is the same reasoning behind V4's consuming session decode.
    public func decode(
        tokenID: Int,
        state: inout DeepSeekV41GenerationState,
        cancellationCheck: () throws -> Void = {},
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void = { _, _ in }
    ) throws -> DeepSeekV41Step {
        try validate([tokenID])
        guard state.nextPosition > 0, state.caches.count == config.numberOfLayers else {
            throw DeepSeekV41Error.configuration("decode requires a prefilled state")
        }
        guard state.nextPosition < state.positionLimit else {
            throw DeepSeekV41Error.configuration(
                "decode position \(state.nextPosition) reaches this run's limit "
                    + "\(state.positionLimit)")
        }
        if let nativeChain,
            let step = try autoreleasepool(invoking: {
                try nativeChain.decode(
                    model: self, tokenID: tokenID, state: &state,
                    cancellationCheck: cancellationCheck, onBlockCompleted: onBlockCompleted)
            })
        {
            return step
        }
        guard let nativePass else {
            return try forward(
                tokens: [tokenID], state: &state,
                activeBlockCount: config.numberOfLayers,
                computesLogits: true,
                cancellationCheck: cancellationCheck, onBlockCompleted: onBlockCompleted)!
        }
        nativePass.recordDecodePass()
        // The native pass's Metal objects go with the pass that made them.
        return try autoreleasepool {
            try forward(
                tokens: [tokenID], state: &state,
                activeBlockCount: config.numberOfLayers,
                computesLogits: true,
                cancellationCheck: cancellationCheck, onBlockCompleted: onBlockCompleted)!
        }
    }

    /// Verifies `candidateTokens` (`[pending, draft_0, ...]` of length
    /// `2...DeepSeekV41NativeChain.maxVerifyRows`) in a single Metal command
    /// buffer when full-residency single-CB verify is active, returning the
    /// `kept` (`1...min(candidateTokens.count, maxEmit)`) accepted steps with
    /// exact rollback of any rejected rows, or `nil` (leaving `state`
    /// untouched) when multi-row verify is unavailable.
    public func verify(
        candidateTokens: [Int],
        state: inout DeepSeekV41GenerationState,
        maxEmit: Int? = nil,
        eosTokenIDs: Set<Int> = [],
        cancellationCheck: () throws -> Void = {},
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void = { _, _ in }
    ) throws -> [DeepSeekV41Step]? {
        guard candidateTokens.count >= 2,
            candidateTokens.count <= DeepSeekV41NativeChain.maxVerifyRows
        else { return nil }
        try validate(candidateTokens)
        guard state.nextPosition > 0, state.caches.count == config.numberOfLayers else {
            throw DeepSeekV41Error.configuration("verify requires a prefilled state")
        }
        guard state.nextPosition + candidateTokens.count <= state.positionLimit else {
            return nil
        }
        let effectiveMaxEmit = Swift.min(
            candidateTokens.count, Swift.max(1, maxEmit ?? candidateTokens.count))
        guard let nativeChain else { return nil }
        return try autoreleasepool {
            try nativeChain.verify(
                model: self,
                candidateTokens: candidateTokens,
                state: &state,
                maxEmit: effectiveMaxEmit,
                eosTokenIDs: eosTokenIDs,
                cancellationCheck: cancellationCheck,
                onBlockCompleted: onBlockCompleted)
        }
    }

    /// Run a later turn's ids through a prefilled state as one block at their
    /// offset, in passes of at most `passTokens` ids, and return the last
    /// pass's step.
    ///
    /// Each pass is the same block-at-a-later-position pass a split first
    /// block takes after its first (``prefill(tokenIDs:decodePositionLimit:passTokens:cancellationCheck:onBlockCompleted:)``):
    /// every row is computed as the decode step at its position would compute
    /// it, and the head reads the last row only. So the turn's last id belongs
    /// in the block. A pass of its own would compute that row the same way and
    /// read every block's weights once more; mlx-lm's `generate_step` holds the
    /// last id back only because its prefill loop leaves the last token to be
    /// the first step of its generation loop.
    ///
    /// Not transactional, like ``decode(tokenID:state:cancellationCheck:onBlockCompleted:)``:
    /// a pass that throws leaves `state` partly advanced, and a caller that
    /// cannot discard it must not call this on its only copy.
    public func extend(
        tokenIDs: [Int],
        state: inout DeepSeekV41GenerationState,
        passTokens: Int? = nil,
        cancellationCheck: () throws -> Void = {},
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void = { _, _ in }
    ) throws -> DeepSeekV41Step {
        guard !tokenIDs.isEmpty else {
            throw DeepSeekV41Error.configuration("an extension needs at least one token")
        }
        try validate(tokenIDs)
        guard state.nextPosition > 0, state.caches.count == config.numberOfLayers else {
            throw DeepSeekV41Error.configuration("an extension requires a prefilled state")
        }
        guard state.nextPosition + tokenIDs.count <= state.positionLimit else {
            throw DeepSeekV41Error.configuration(
                "a \(tokenIDs.count)-id block at position \(state.nextPosition) exceeds this "
                    + "run's limit \(state.positionLimit)")
        }
        let length = Swift.min(passTokens ?? tokenIDs.count, tokenIDs.count)
        guard length >= 1 else {
            throw DeepSeekV41Error.configuration("an extension pass of \(length) tokens")
        }
        let start = state.nextPosition
        var step: DeepSeekV41Step?
        for first in stride(from: 0, to: tokenIDs.count, by: length) {
            let end = Swift.min(tokenIDs.count, first + length)
            let pass = Array(tokenIDs[first..<end])
            let remainingAfter = tokenIDs.count - end
            let isFinal = (end == tokenIDs.count)
            let activeBlocks = cedActiveBlockCount(remainingAfterPass: remainingAfter)
            prefillAccelerationStats.cedChunksEvaluated += 1
            if let produced = try forward(
                tokens: pass, state: &state,
                activeBlockCount: activeBlocks,
                computesLogits: isFinal || trace != nil,
                cancellationCheck: cancellationCheck,
                onBlockCompleted: onBlockCompleted)
            {
                step = produced
            }
        }
        if tokenIDs.count > 1 {
            state.laterBlockSpans.append(
                DeepSeekV41LaterBlock(start: start, tokens: tokenIDs.count, passTokens: length))
        }
        return step!
    }

    // MARK: - One pass

    private func forward(
        tokens: [Int],
        state: inout DeepSeekV41GenerationState,
        activeBlockCount: Int,
        computesLogits: Bool,
        cancellationCheck: () throws -> Void,
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void
    ) throws -> DeepSeekV41Step? {
        try cancellationCheck()
        let startPosition = state.nextPosition
        guard startPosition + tokens.count <= state.positionLimit else {
            throw DeepSeekV41Error.configuration(
                "a \(tokens.count)-token pass at position \(startPosition) exceeds this "
                    + "run's limit \(state.positionLimit)")
        }
        let profile = self.profile
        profile?.beginPass(tokens: tokens.count)
        var completed = false
        defer { if !completed { profile?.abandonPass() } }

        // The Engram addresses first, and the reads issued, before block 0.
        // `rows[engramOrdinal][token][column]`; the hasher advances its n-gram
        // state exactly once per token whether this is a 512-token prefill or a
        // one-token decode, which is what makes the two produce the same rows.
        var engramRows: [[[Int]]] = []
        if !config.engramLayerIDs.isEmpty {
            guard let indices = state.engramIndices else {
                throw DeepSeekV41Error.engram(
                    "this generation carries no Engram row-address source")
            }
            let hashed = try indices.rows(forTokens: tokens)
            guard hashed.count == tokens.count,
                hashed.allSatisfy({ $0.count == config.engramLayerIDs.count })
            else {
                throw DeepSeekV41Error.engram(
                    "the row-address source returned rows for \(hashed.count) tokens and "
                        + "\(hashed.first?.count ?? 0) blocks; this pass has \(tokens.count) "
                        + "tokens and \(config.engramLayerIDs.count) Engram blocks")
            }
            engramRows = (0..<config.engramLayerIDs.count).map { ordinal in
                hashed.map { $0[ordinal] }
            }
            profile?.charge(.engramHash)
            try source.prefetchEngramRows(engramRows)
            profile?.charge(.engramRead)
        }

        var stream = try DeepSeekV41Embedding.expandToResidualStreams(
            try source.embeddingRows(tokens),
            multiplicity: config.hyperConnectionMultiplicity)
        var preMix = try DeepSeekV41HyperConnections.identityPreMix(
            tokens: tokens.count, multiplicity: config.hyperConnectionMultiplicity)
        profile?.charge(.embedding, forcing: [stream, preMix])
        let shared = state.shared
        shared.indexObserver = indexObserver
        trace?.beginPass(startPosition: startPosition, tokenIDs: tokens)

        let activeBlocks = Swift.min(Swift.max(0, activeBlockCount), config.numberOfLayers)
        let activeDSparkTrace = (activeBlocks == config.numberOfLayers) ? dsparkTrace : nil
        let targetLayerIDs = config.draftTargetLayerIDs
        let capturesDSparkHiddens =
            (activeDSparkTrace != nil || onDSparkMainHiddens != nil)
            && !targetLayerIDs.isEmpty
            && activeBlocks == config.numberOfLayers
        var targetLayerOrdinals = [Int: Int](minimumCapacity: targetLayerIDs.count)
        if capturesDSparkHiddens {
            for (ord, layerID) in targetLayerIDs.enumerated() {
                targetLayerOrdinals[layerID] = ord
            }
        }
        var dsparkExperts: [[[Int]]] = activeDSparkTrace != nil
            ? Array(repeating: Array(repeating: [], count: config.numberOfLayers), count: tokens.count)
            : []
        var dsparkMeans: [[[UInt16]]] = capturesDSparkHiddens
            ? Array(repeating: Array(repeating: [], count: targetLayerIDs.count), count: tokens.count)
            : []
        for block in 0..<activeBlocks {
            try cancellationCheck()
            trace?.recordStream(block: block, stream: stream[tokens.count - 1])
            trace?.recordStreamState(block: block, stream: stream, preMix: preMix)
            let engramOrdinal = config.engramLayerIDs.firstIndex(of: block)
            let caches = state.caches[block]
            let loadStart = profile.map { _ in phaseAccounting?.snapshot }
            let stageNext = block + 1 < activeBlocks
            let targetOrd = capturesDSparkHiddens ? targetLayerOrdinals[block] : nil
            let result = try autoreleasepool {
                try source.withBlock(block, stageNext: stageNext) { weights in
                    if let profile, let earlier = loadStart ?? nil,
                        let later = phaseAccounting?.snapshot
                    {
                        profile.carve(
                            from: earlier, to: later,
                            [(.denseAdoption, \.tileAdoptionSeconds)])
                    }
                    profile?.charge(.blockLoadOther)
                    let result = try runBlock(
                        block, weights: weights, stream: stream, preMix: preMix,
                        caches: caches, shared: shared, startPosition: startPosition,
                        engramRows: engramOrdinal.map { engramRows[$0] },
                        observePostEngramStream: targetOrd.map { ord in
                            { [config] postEngram in
                                let raw = postEngram.asType(.bfloat16).asData(access: .copy).data
                                let mult = config.hyperConnectionMultiplicity
                                let d = config.hiddenSize
                                let perTokenStride = mult * d
                                raw.withUnsafeBytes { bytes in
                                    let base = bytes.bindMemory(to: UInt16.self).baseAddress!
                                    for tokIdx in 0..<tokens.count {
                                        dsparkMeans[tokIdx][ord] =
                                            DeepSeekV41DSparkTraceWriter.streamMeanBF16(
                                                streamsBF16: base + tokIdx * perTokenStride,
                                                multiplicity: mult,
                                                hiddenSize: d)
                                    }
                                }
                            }
                        },
                        onRoutedIDs: activeDSparkTrace != nil
                            ? { allTokenIDs in
                                for tokIdx in 0..<Swift.min(tokens.count, allTokenIDs.count) {
                                    dsparkExperts[tokIdx][block] = allTokenIDs[tokIdx]
                                }
                            } : nil,
                        cancellationCheck: cancellationCheck)
                    if profile?.mode != .forced {
                        MLX.asyncEval([result.stream, result.preMix])
                    }
                    profile?.charge(.feedForwardExpand, forcing: [result.stream, result.preMix])
                    return result
                }
            }
            profile?.charge(.blockRelease)
            stream = result.stream
            preMix = result.preMix
            state.caches[block] = result.caches
            onBlockCompleted(block + 1, config.numberOfLayers)
            profile?.charge(.blockProgress)
        }

        if activeBlocks < config.numberOfLayers {
            let skipped = config.numberOfLayers - activeBlocks
            prefillAccelerationStats.cedChunksWithSkippedBlocks += 1
            prefillAccelerationStats.cedSkippedBlockPasses += skipped
            prefillAccelerationStats.cedSkippedTokenBlocks += skipped * tokens.count
            for block in activeBlocks..<config.numberOfLayers {
                try cancellationCheck()
                onBlockCompleted(block + 1, config.numberOfLayers)
            }
        }

        try cancellationCheck()
        guard computesLogits else {
            state.nextPosition = startPosition + tokens.count
            state.consumedTokenIDs.append(contentsOf: tokens)
            if let dspark = activeDSparkTrace {
                for tokIdx in 0..<tokens.count {
                    try dspark.append(
                        position: startPosition + tokIdx,
                        tokenID: tokens[tokIdx],
                        greedyTokenID: -1,
                        routedExperts: dsparkExperts[tokIdx],
                        targetHiddenMeansBF16: dsparkMeans[tokIdx])
                }
            }
            if let onDSparkMainHiddens, capturesDSparkHiddens {
                let flat = dsparkMeans.map { $0.flatMap { $0 } }
                onDSparkMainHiddens(startPosition, flat)
            }
            profile?.endPass()
            completed = true
            return nil
        }
        trace?.recordStream(block: config.numberOfLayers, stream: stream[tokens.count - 1])
        trace?.recordStreamState(block: config.numberOfLayers, stream: stream, preMix: preMix)
        // Only the last token's logits are read, and the collapse and the norm
        // are row by row, so only its row is collapsed: a pass of any length
        // holds one row here (``DeepSeekV41PassTransient/headBytes``).
        let lastRow = tokens.count - 1
        let last = try DeepSeekV41Head.normalized(
            stream: stream[lastRow..., 0..., 0...], preMix: preMix[lastRow..., 0...],
            finalNormWeight: try source.finalNormWeight(),
            normEpsilon: config.rmsNormEpsilon)
        guard last.ndim == 2, last.shape[0] == 1,
            last.shape[1] == config.hiddenSize
        else {
            throw DeepSeekV41Error.configuration(
                "the final hidden state does not match the pass and model geometry")
        }
        MLX.asyncEval([last])
        profile?.charge(.finalNorm, forcing: [last])
        let headStart = profile.map { _ in phaseAccounting?.snapshot }
        let logits = try source.logits(normalized: last)
        guard logits.ndim == 2, logits.shape[0] == 1,
            logits.shape[1] == config.vocabularySize
        else {
            throw DeepSeekV41Error.configuration(
                "the head returned \(logits.shape) for one token of a "
                    + "\(config.vocabularySize)-entry vocabulary")
        }
        if let profile {
            if let earlier = headStart ?? nil, let later = phaseAccounting?.snapshot {
                profile.carve(
                    from: earlier, to: later, [(.headRead, \.outputHeadReadSeconds)])
            }
            profile.charge(.head, forcing: [logits])
        }
        let values = logits.asType(.float32).asArray(Float.self)
        profile?.charge(.logitsReadback)
        state.nextPosition = startPosition + tokens.count
        state.consumedTokenIDs.append(contentsOf: tokens)
        let greedy = try Self.greedyToken(in: values)
        trace?.endPass(greedyTokenID: greedy)
        if let dspark = activeDSparkTrace {
            for tokIdx in 0..<tokens.count {
                try dspark.append(
                    position: startPosition + tokIdx,
                    tokenID: tokens[tokIdx],
                    greedyTokenID: tokIdx == tokens.count - 1 ? greedy : -1,
                    routedExperts: dsparkExperts[tokIdx],
                    targetHiddenMeansBF16: dsparkMeans[tokIdx])
            }
        }
        if let onDSparkMainHiddens, capturesDSparkHiddens {
            let flat = dsparkMeans.map { $0.flatMap { $0 } }
            onDSparkMainHiddens(startPosition, flat)
        }
        profile?.charge(.greedy)
        profile?.endPass()
        completed = true
        return DeepSeekV41Step(
            logits: values,
            greedyTokenID: greedy,
            completedBlocks: config.numberOfLayers)
    }

    private func runBlock(
        _ block: Int,
        weights: DeepSeekV41BlockWeights,
        stream: MLXArray,
        preMix: MLXArray,
        caches: DeepSeekV41AttentionCaches,
        shared: DeepSeekV41SharedAttentionRuntime,
        startPosition: Int,
        engramRows: [[Int]]?,
        observePostEngramStream: ((MLXArray) throws -> Void)? = nil,
        onRoutedIDs: (([[Int]]) -> Void)? = nil,
        cancellationCheck: () throws -> Void
    ) throws -> DeepSeekV41DenseBlock.Result {
        let engramWeights = weights.engram
        if (engramRows == nil) != (engramWeights == nil) {
            throw DeepSeekV41Error.engram(
                "block \(block) has Engram rows \(engramRows == nil ? "absent" : "present") "
                    + "and Engram weights \(engramWeights == nil ? "absent" : "present")")
        }
        let engram: ((MLXArray) throws -> MLXArray)?
        let trace = self.trace
        let profile = self.profile
        let nativePass = self.nativePass
        if let engramRows, let engramWeights {
            let deduplicate = enablesEngramDeduplication
            engram = { [self, config, diagnostics, phaseAccounting] hidden in
                let output = try DeepSeekV41Engram.apply(
                    hidden,
                    rowIndices: engramRows,
                    rowProvider: engramWeights.rowProvider,
                    wkv: engramWeights.keyValue,
                    queryWeight: engramWeights.queryWeight,
                    keyWeight: engramWeights.keyWeight,
                    dimension: config.hiddenSize,
                    multiplicity: config.hyperConnectionMultiplicity,
                    epsilon: config.rmsNormEpsilon,
                    // From the checkpoint, never the shipped constant: the row
                    // width is a property of the table being read.
                    headDimension: config.engramHeadDimension,
                    phaseAccounting: phaseAccounting,
                    diagnostics: diagnostics,
                    deduplicate: deduplicate,
                    onDeduplication: { stats in
                        self.prefillAccelerationStats.engramCalls += 1
                        self.prefillAccelerationStats.engramTotalTokens += stats.totalTokens
                        self.prefillAccelerationStats.engramProjectedTuples += stats.projectedTuples
                        self.prefillAccelerationStats.engramTotalRowLookups += stats.totalRowLookups
                        self.prefillAccelerationStats.engramUniqueRowLookups += stats.uniqueRowLookups
                    })
                trace?.recordEngram(block: block, rows: engramRows, output: output)
                return output
            }
        } else {
            engram = nil
        }

        let expertsPerToken = try config.expertsPerToken(block: block)
        let routedExpertCount = try config.routedExpertCount(block: block)
        // Only a block that runs its own indexer selects; a Reuse block reads
        // what its source published and is not a second observation of it.
        let selects = modes[block] == .full || modes[block] == .reindex
        let isCandidateSource = geometries[block].isCandidateSource
        return try DeepSeekV41DenseBlock.forward(
            stream: stream,
            preMix: preMix,
            hyper: weights.hyper,
            hyperGeometry: hyperGeometry,
            attentionGeometry: geometries[block],
            attentionWeights: weights.attention,
            caches: caches,
            shared: shared,
            table: tables[block],
            startPosition: startPosition,
            observeAttention: trace.map { [geometries] trace in
                { output in
                    let tokens = output.shape[0]
                    trace.recordAttention(block: block, output: output[tokens - 1])
                    trace.recordAttentionBranch(block: block, output: output)
                    if selects, let indices = shared.topKIndices {
                        // The window entries come first in the list sparse
                        // attention reads: the whole chunk at prefill, the ring
                        // at decode, the ring and the pass's rows in a block at
                        // a later position.
                        let offset =
                            startPosition == 0
                            ? tokens
                            : geometries[block].windowSize + (tokens > 1 ? tokens : 0)
                        trace.recordIndexSelection(
                            block: block, indices: indices, offset: offset,
                            candidateMask: isCandidateSource ? shared.candidateMask : nil)
                    }
                }
            },
            observePostEngramStream: observePostEngramStream,
            moe: {
                [
                    config, expertActivation, boundsLiveOperands, expertSchedule, diagnostics,
                    phaseAccounting, profile, nativePass
                ] hidden in
                try cancellationCheck()
                // The whole routed sublayer is one phase bracket, and it has to
                // be: `expertIOWaitSeconds` is measured *inside* it, and the
                // phase identity states the wait as a share of the phase. A run
                // that recorded the wait and not the phase reports a negative
                // remainder, `isAccountingBalanced` refuses it, and every pass
                // comes back with no decomposition at all -- which is how this
                // bracket came to be added.
                return try measuringPhase(
                    phaseAccounting,
                    excludingGPUBoundaryFrom: phaseAccounting?
                        .recordExpertPhase(nanoseconds:)
                ) { () throws -> MLXArray in
                // Route first, then hand the *whole block's* routed set to the
                // source before evaluating any of it. `DeepSeekV41MoE.forward`
                // would do the same two steps; splitting them is what lets the
                // read-ahead see every token's experts at once rather than one
                // token's at a time, which is the seam
                // `docs/experiments/2026-09-11-v41-phase2-moe.md`'s second open
                // item asks for. A prefill of N tokens names up to 6N experts
                // here; a decode step names six. An expert-major prefill hands
                // the source the same whole set as runs in file order instead
                // (``DeepSeekV41ExpertSchedule``).
                let selection = try measuringPhase(
                    phaseAccounting,
                    excludingGPUBoundaryFrom: phaseAccounting?
                        .recordExpertRoute(nanoseconds:)
                ) {
                    // Its own bracket inside the phase, not V4's pass-level
                    // `routingSelectSeconds`: the same seconds under two names
                    // is what `isAccountingBalanced` refuses.
                    try DeepSeekV41Router.route(
                        hidden: hidden,
                        gateWeight: weights.gateWeight,
                        bias: weights.gateBias,
                        expertCount: routedExpertCount,
                        expertsPerToken: expertsPerToken,
                        normalizeSelectedWeights: config.normalizedTopK,
                        routingScale: config.routingScale,
                        phaseAccounting: phaseAccounting)
                }
                trace?.recordRouting(block: block, selection: selection)
                if let onRoutedIDs {
                    onRoutedIDs(selection.ids)
                }
                profile?.charge(.router)
                // An expert-major pass issues its own reads, run by run in file
                // order, and a whole-block request here would queue the first
                // tiles by id instead and have the pool evict them before the
                // walk reached them.
                if selection.ids.count == 1 || expertSchedule == .tokenMajor {
                    try weights.experts.prefetch(
                        Array(Set(selection.ids.flatMap { $0 })).sorted())
                }
                profile?.charge(.expertQueue)
                let expertStart = profile.map { _ in phaseAccounting?.snapshot }
                let combined: MLXArray
                if let native = try nativePass?.evaluateMoE(
                    hidden,
                    selection: selection,
                    swiGLULimit: config.swiGLULimit,
                    source: weights.experts,
                    sharedGate: weights.sharedGate,
                    sharedDown: weights.sharedDown,
                    sharedUp: weights.sharedUp,
                    activation: expertActivation,
                    diagnostics: diagnostics,
                    phaseAccounting: phaseAccounting)
                {
                    combined = native
                } else {
                    combined = try DeepSeekV41MoE.evaluate(
                        hidden,
                        selection: selection,
                        swiGLULimit: config.swiGLULimit,
                        source: weights.experts,
                        sharedGate: weights.sharedGate,
                        sharedDown: weights.sharedDown,
                        sharedUp: weights.sharedUp,
                        activation: expertActivation,
                        boundsLiveOperands: boundsLiveOperands,
                        schedule: expertSchedule,
                        diagnostics: diagnostics,
                        phaseAccounting: phaseAccounting
                    ).combined
                }
                if let profile {
                    if let earlier = expertStart ?? nil, let later = phaseAccounting?.snapshot {
                        profile.carve(
                            from: earlier, to: later,
                            [
                                (.expertWait, \.expertIOWaitSeconds),
                                (.expertCopy, \.expertStackCopySeconds),
                                (.expertCopy, \.expertStackAllocationSeconds),
                                (.expertOperands, \.expertOperandBuildSeconds),
                                (.expertGatherWait, \.expertGatherComputeSeconds),
                            ])
                    }
                    profile.charge(.expertHost)
                    profile.charge(.expertProducts, forcing: [combined])
                }
                trace?.recordFeedForward(
                    block: block, output: combined[combined.shape[0] - 1])
                trace?.recordFeedForwardBranch(block: block, output: combined)
                return combined
                }
            },
            engram: engram,
            phaseAccounting: phaseAccounting,
            diagnostics: diagnostics,
            profile: profile)
    }

    // MARK: - Helpers

    private func validate(_ tokens: [Int]) throws {
        for token in tokens where token < 0 || token >= config.vocabularySize {
            throw DeepSeekV41Error.configuration(
                "token id \(token) is outside the \(config.vocabularySize)-entry vocabulary")
        }
    }

    /// The greedy pick, refusing a non-finite vector rather than choosing from
    /// one — the same fail-closed rule V4's head applies.
    public static func greedyToken(in logits: [Float]) throws -> Int {
        guard !logits.isEmpty else {
            throw DeepSeekV41Error.configuration("cannot choose a token from no logits")
        }
        var best = 0
        var bestValue = -Float.infinity
        for (index, value) in logits.enumerated() {
            guard value.isFinite else {
                throw DeepSeekV41Error.configuration(
                    "logit \(index) is not finite; refusing to choose a token")
            }
            if value > bestValue {
                bestValue = value
                best = index
            }
        }
        return best
    }
}

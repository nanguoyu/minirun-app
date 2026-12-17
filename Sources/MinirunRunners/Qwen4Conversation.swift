import Foundation
import MLX
import MinirunKit
import ModelAdapters

/// How a turn of a Qwen4 conversation ends.
public enum Qwen4StopRule: String, Codable, Sendable {
    /// At the first end-of-turn id the model generates, or at the token
    /// limit: what a chat does, and the default of ``Qwen4Conversation``.
    case endOfTurn = "end-of-turn"
    /// After exactly the token limit, whatever the model generates: the
    /// gate's fixed-length mode, chosen explicitly.
    case fixedLength = "fixed-length"
    /// Every step feeds a stated id, to the end of the stated ids.
    case forced
}

/// One Qwen4 conversation over one model: the state every turn continues,
/// and the generation entry a chat calls.
///
/// A conversation is one generation (ADR 0023: continued is canonical). The
/// first turn's ids are prefilled from position 0; every later turn
/// continues the state the turn before left: the Gated DeltaNet recurrent
/// and convolution states, the QSA caches, the PLE n-gram context and
/// convolution state, and the position. Nothing is prefilled twice.
///
/// ## What a later turn feeds
///
/// A turn's last generated id has not been fed when the turn ends (the model
/// fed every id before it). The next turn feeds it first, then
/// `<|im_end|>` if the answer did not end with one, then its own ids, which
/// are ``Qwen4ChatEncoding/continuation(user:reasoningEffort:using:)``'s: the
/// newline after `<|im_end|>`, the user turn and the generation prompt. That
/// is the publisher's rendering of the same history when the answer closed
/// itself, and what the reference's continued chat feeds
/// (`Tools/qwen4/reference/reference_run.py`, `_conversation_turns`).
///
/// ## Pass shape
///
/// A turn's fed ids go through
/// ``Qwen4Model/prefill(_:state:passTokens:lastTokenAlone:)`` in passes of
/// ``passTokens`` (the memory plan's pass), or of a length the turn states.
/// The first turn is one block, in those passes. A later turn feeds every id
/// but the last in those passes and the last in a pass of its own, as
/// mlx-lm's and mlx-vlm's `generate_step` do with a step longer than the
/// turn (16 then 1 for a 17-id turn), so a block-fed reference record
/// compares like with like. A pass of one token is ADR 0023's canonical
/// shape for a later turn and the reference's default (`prefill_step_size`
/// 1); a longer pass at an offset reads each routed expert of a layer once
/// for the block and agrees with it within float32 reassociation. The turn
/// records which ran (``Turn/passes``).
///
/// ## Stopping
///
/// A free turn stops at the first of ``stopTokenIDs`` it generates: by
/// default `<|im_end|>` and `<|endoftext|>`, `generation_config.json`'s
/// `eos_token_id` (``Qwen4Tokenizer/stopTokenIDs``). ``Qwen4StopRule/fixedLength``
/// runs to the limit instead, and is only ever asked for.
public final class Qwen4Conversation {
    /// `<|im_end|>` and `<|endoftext|>`, in the references' order: the
    /// tokenizer's ``Qwen4Tokenizer/stopTokenIDs``, `<|im_end|>` first.
    public static let endOfTurnTokenIDs = [Qwen4Tokenizer.imEnd, Qwen4Tokenizer.endOfText]

    public let model: Qwen4Model
    /// The ids a free turn stops at; the first also closes an answer the
    /// model did not close itself (`<|im_end|>` by default).
    public let stopTokenIDs: [Int]
    public var closingTokenID: Int { stopTokenIDs[0] }
    /// The longest prefill pass, nil for one pass: the plan's choice.
    public let passTokens: Int?
    public private(set) var state: Qwen4ModelState
    /// Every id the state has consumed, in order.
    public private(set) var consumedTokenIDs: [Int] = []
    /// The previous answer's last id, which the state has not consumed.
    public private(set) var pendingTokenID: Int?
    /// Turns taken.
    public private(set) var turnCount = 0
    /// Drafts an MTP cycle makes at most in a free turn that states none; 0
    /// is the decode loop (``Qwen4MTPDecoding``).
    public var mtpDepth = 0
    /// Stops each cycle's chain early by its drafts' margins
    /// (``Qwen4MTPGate``); nil drafts every cycle to the depth.
    public var mtpGate: Qwen4MTPGate?
    /// The output head's first rows an MTP draft step computes (whole head
    /// tiles); nil is the whole head.
    public var mtpDraftHeadRows: Int?
    /// The MTP head's state, while the turns that drafted cover every
    /// consumed position; nil otherwise.
    public private(set) var mtpState: Qwen4MTPState?
    /// Suffix Automaton drafter over the conversation's committed tokens
    /// (``Qwen4SAMDrafter``). Updated only when a turn drafts (`depth > 0`).
    public private(set) var samDrafter = Qwen4SAMDrafter()
    /// Positions the head has been given: the state's when it is current.
    private var mtpGiven = 0
    /// The verify pass's form; the row-by-row form is the reference the
    /// batched one is held to.
    var mtpVerifyMode = Qwen4VerifyMode.batched
    /// Replaces the head's drafts before each verify pass, for tests.
    var mtpDraftOverride: ((_ drafts: [Int], _ position: Int) -> [Int])?

    public init(
        model: Qwen4Model, passTokens: Int? = nil,
        stopTokenIDs: [Int] = Qwen4Conversation.endOfTurnTokenIDs
    ) throws {
        if let passTokens, passTokens < 1 {
            throw Qwen4Error.configuration("a prefill pass of \(passTokens) tokens")
        }
        guard !stopTokenIDs.isEmpty else {
            throw Qwen4Error.configuration("a conversation needs an end-of-turn id")
        }
        self.model = model
        self.passTokens = passTokens
        self.stopTokenIDs = stopTokenIDs
        state = try model.makeState()
    }

    /// Resume a conversation over `model` from a restored `.qwen4session`.
    public init(
        model: Qwen4Model,
        restored: Qwen4RestoredSession,
        passTokens: Int? = nil,
        stopTokenIDs: [Int] = Qwen4Conversation.endOfTurnTokenIDs
    ) throws {
        if let passTokens, passTokens < 1 {
            throw Qwen4Error.configuration("a prefill pass of \(passTokens) tokens")
        }
        guard !stopTokenIDs.isEmpty else {
            throw Qwen4Error.configuration("a conversation needs an end-of-turn id")
        }
        guard restored.state.position == restored.consumedTokenIDs.count else {
            throw Qwen4Error.configuration(
                "restored state position \(restored.state.position) disagrees with "
                    + "\(restored.consumedTokenIDs.count) consumed token ids")
        }
        self.model = model
        self.passTokens = passTokens
        self.stopTokenIDs = stopTokenIDs
        self.state = restored.state
        self.consumedTokenIDs = restored.consumedTokenIDs
        self.pendingTokenID = restored.pendingTokenID
        self.turnCount = restored.turnCount
    }

    /// One turn: what it fed, generated and cost.
    public struct Turn: Codable, Sendable {
        public let index: Int
        /// The state's position when the turn began.
        public let startPosition: Int
        /// The ids the caller gave.
        public let inputTokenIDs: [Int]
        /// The previous answer's last id, fed first; empty for the first turn.
        public let carriedTokenIDs: [Int]
        /// `<|im_end|>` when the previous answer did not end with it.
        public let closingTokenIDs: [Int]
        /// `model` or `appended`; nil for the first turn.
        public let previousAnswerClosedBy: String?
        /// The pass length asked for; nil is one pass.
        public let passTokens: Int?
        /// The passes the turn's prefill took, in tokens.
        public let passes: [Int]
        public let stopRule: Qwen4StopRule
        /// `eos`, `length` or `forced`.
        public let finishReason: String
        /// A free turn's ids; a forced turn's greedy id at each step.
        public let generatedTokenIDs: [Int]
        /// The ids a forced turn fed, nil for a free turn.
        public let forcedTokenIDs: [Int]?
        public internal(set) var expectedTokenIDs: [Int]?
        /// Whether the generated ids equal the expected ones; nil when unstated.
        public internal(set) var matchesExpected: Bool?
        /// One per generated token: the prefill's last position, then each decode.
        public let steps: [Qwen4StepScore]
        /// Steps whose top1 is the forced id; nil for a free turn.
        public let top1EqualsForcedSteps: Int?
        public let prefillSeconds: Double
        public let decodeSeconds: [Double]
        public let prefillReads: Qwen4StatedRun.Reads
        /// Mean bytes a decode token read, by kind.
        public let decodeReadsPerToken: Qwen4StatedRun.Reads
        /// Held experts each layer held during the turn (0 when streaming or
        /// when every routed expert is resident).
        public let heldExpertsPerLayer: Int
        /// The state's position when the turn ended.
        public let endPosition: Int
        /// What the read-ahead threads did during the prefill, then during
        /// each decode pass: wall seconds busy, bytes, the pass's wait. Nil
        /// without read-ahead.
        public var streamReaderPasses: [Qwen4StreamReaderPass]? = nil
        /// The MTP cycles, when the turn drafted; nil for the decode loop.
        /// ``decodeSeconds`` then holds each emitted id's share of its
        /// cycle's seconds, so their mean is the seconds an emitted id.
        public var mtp: Qwen4MTPTurn? = nil
        /// Each decode pass's line as the App's record writes it: where the
        /// pass's time went and how its experts were read
        /// (``Qwen4RunEngine/phaseSummary(prefill:passIndex:passes:seconds:timings:drafted:accepted:expertReads:)``).
        /// Nil for a turn that drafted, and in older records.
        public var decodePassLines: [RunPhaseSummary]? = nil
        /// Each decode pass's layers, in the order of ``decodePassLines``:
        /// the host's seconds from the first layer's start to the last
        /// layer's end, and, for the native pass, the GPU's seconds
        /// executing the layers' command buffers (nil for MLX's pass, whose
        /// command buffers are MLX's own). Nil for a turn that drafted, and
        /// in older records.
        public var decodePassLayers: [PassLayers]? = nil
        /// The read probe the run made after the turn's last decode step,
        /// when one of its steps took the native pass, as the App's reply
        /// makes it (``Qwen4RunEngine/replyReadProbe(model:nativeStepsAtStart:)``);
        /// outside the turn's seconds. Nil otherwise, and in older records.
        public internal(set) var nativeReadProbe: RunReadProbe? = nil

        /// One pass's layers: see ``decodePassLayers``; and, for the native
        /// pass over a held pool, where the time between its command
        /// buffers went (nil otherwise, and in older records).
        public struct PassLayers: Codable, Sendable, Equatable {
            public let wallSeconds: Double
            public let gpuSeconds: Double?
            public var walk: Qwen4WalkGaps? = nil
        }

        /// State the ids the turn is held to; nil leaves it unstated.
        public mutating func hold(to expected: [Int]?) {
            expectedTokenIDs = expected
            matchesExpected = expected.map { $0 == generatedTokenIDs }
        }

        /// Every id the turn fed: carried, closing and input.
        public var fedTokenIDs: [Int] { carriedTokenIDs + closingTokenIDs + inputTokenIDs }
        /// The answer's ids as they enter the history: forced or generated.
        public var answerTokenIDs: [Int] { forcedTokenIDs ?? generatedTokenIDs }
    }

    /// The ids a turn of `inputTokenIDs` feeds: the previous answer's last
    /// id, `<|im_end|>` when that id is not it, then the input.
    public func fedTokenIDs(for inputTokenIDs: [Int]) -> [Int] {
        guard let pending = pendingTokenID else { return inputTokenIDs }
        return pending == closingTokenID
            ? [pending] + inputTokenIDs : [pending, closingTokenID] + inputTokenIDs
    }

    /// The most positions the state reaches after a turn of `inputTokenIDs`
    /// that generates at most `maxNewTokens` ids: what it holds, what the turn
    /// feeds, and every generated id but the last, which is never fed in the
    /// turn.
    public func positions(afterTurnOf inputTokenIDs: [Int], maxNewTokens: Int) -> Int {
        consumedTokenIDs.count + fedTokenIDs(for: inputTokenIDs).count + max(1, maxNewTokens) - 1
    }

    /// Take one turn.
    ///
    /// - Parameters:
    ///   - inputTokenIDs: the turn's ids: the whole prompt for the first
    ///     turn, the continuation after `<|im_end|>` for a later one.
    ///   - maxNewTokens: the most ids to generate.
    ///   - stop: how a free turn ends; end of turn unless asked otherwise.
    ///     Forced ids make the turn ``Qwen4StopRule/forced``.
    ///   - forcedTokenIDs: ids fed after each step whatever the arg max; the
    ///     turn then has `min(maxNewTokens, forcedTokenIDs.count)` steps.
    ///   - passTokens: this turn's pass, in place of the conversation's.
    ///   - heldExpertsPerLayer: held-expert pool width for this turn, resized
    ///     before prefill when provided and routed experts are not resident.
    ///   - mtpDepth: drafts an MTP cycle makes at most; nil is
    ///     ``mtpDepth``. A forced turn drafts nothing. With a depth, the
    ///     turn runs ``Qwen4MTPDecoding``'s cycle in place of the decode
    ///     loop and emits the same ids with the same step scores.
    public func respond(
        to inputTokenIDs: [Int], maxNewTokens: Int, stop: Qwen4StopRule = .endOfTurn,
        forcedTokenIDs forced: [Int]? = nil, passTokens turnPass: Int? = nil,
        heldExpertsPerLayer: Int? = nil, mtpDepth turnDepth: Int? = nil
    ) throws -> Turn {
        guard !inputTokenIDs.isEmpty else {
            throw Qwen4Error.configuration("a turn needs at least one input id")
        }
        guard maxNewTokens >= 1 else {
            throw Qwen4Error.configuration("a turn generates at least one id, not \(maxNewTokens)")
        }
        if let forced, forced.isEmpty {
            throw Qwen4Error.configuration("a forced turn needs at least one forced id")
        }
        if forced == nil, stop == .forced {
            throw Qwen4Error.configuration("a forced turn needs its forced ids")
        }
        if let turnPass, turnPass < 1 {
            throw Qwen4Error.configuration("a prefill pass of \(turnPass) tokens")
        }
        if let heldExpertsPerLayer, !model.experts.isResident {
            try model.setHeldExpertsPerLayer(heldExpertsPerLayer)
        }
        let rule: Qwen4StopRule = forced == nil ? stop : .forced
        let pass = turnPass ?? passTokens
        let depth = Qwen4MTPDecoding.depth(
            forced == nil ? (turnDepth ?? mtpDepth) : 0, model: model, state: state)
        let hasMTPHead = model.mtpHead != nil
        if depth > 0 && hasMTPHead {
            if mtpState == nil || mtpGiven != state.position
                || mtpState!.depthCapacity < depth
            {
                mtpState = try model.makeMTPState(depth: depth)
                mtpGiven = state.position
            }
            mtpState!.gate = mtpGate
            mtpState!.draftHeadRows = try model.validatedDraftHeadRows(mtpDraftHeadRows)
        } else {
            mtpState = nil
        }

        var carried = [Int]()
        var closing = [Int]()
        var closedBy: String?
        if let pending = pendingTokenID {
            carried = [pending]
            if pending == closingTokenID {
                closedBy = "model"
            } else {
                closing = [closingTokenID]
                closedBy = "appended"
            }
        }
        let fed = carried + closing + inputTokenIDs
        let turnIndex = turnCount
        let startPosition = state.position
        let reads = model.container.reads
        let beforePrefill = reads.snapshot
        let expertsBeforePrefill = model.experts.readAccounting.snapshot.expertBytesRead
        let preMixer: ((MLXArray, [Int]) throws -> Void)? =
            (depth == 0 || !hasMTPHead)
            ? nil
            : { [self] streams, tokens in
                model.mtpRecord(&mtpState!, streams: streams, consumed: tokens)
                try model.mtpCatchUp(&mtpState!, seeding: false)
            }
        let first = try model.prefill(
            fed, state: &state, passTokens: pass, lastTokenAlone: turnIndex > 0,
            preMixer: preMixer)
        // The state now holds the fed ids: the previous answer is closed.
        pendingTokenID = nil
        consumedTokenIDs += fed
        if depth > 0 {
            if hasMTPHead {
                model.mtpResolve(&mtpState!, next: first.greedyTokenID)
                mtpGiven = state.position
            }
            if samDrafter.totalExtended != startPosition {
                samDrafter.reset()
                samDrafter.extend(contentsOf: consumedTokenIDs)
            } else {
                samDrafter.extend(contentsOf: fed)
            }
        }
        let afterPrefill = reads.snapshot
        let expertsAfterPrefill = model.experts.readAccounting.snapshot.expertBytesRead

        let stepCount = Swift.min(maxNewTokens, forced?.count ?? Int.max)
        let dtype = model.options.activationDType
        var generated = [Int]()
        var steps = [Qwen4StepScore]()
        var decodeSeconds = [Double]()
        var readerPasses = first.streamReader.map { [$0] }
        var finishReason = forced == nil ? "length" : "forced"
        var cycles = [Qwen4MTPCycle]()
        var step = first
        var passLines = [RunPhaseSummary]()
        var passLayers = [Turn.PassLayers]()
        // The prefill's reads are not a decode pass's.
        _ = model.experts.takeExpertReadWindow()
        // Once a reply: the first native decode step times one layer of
        // each kind dispatch by dispatch, as the App's turn does.
        if model.options.nativeDecode { MLX.Memory.clearCache() }
        model.requestNativeDispatchProfile()
        defer { model.requestNativeDispatchProfile(false) }
        while depth > 0 {
            var token = first.greedyTokenID
            steps.append(
                try Qwen4StepScore.score(
                    index: 0, logits: first.logits, dtype: dtype, greedy: token, fed: token,
                    forced: nil))
            generated.append(token)
            var stopped = rule == .endOfTurn && stopTokenIDs.contains(token)
            if stopped { finishReason = "eos" }
            while !stopped, steps.count < stepCount {
                let k = Swift.min(depth, stepCount - steps.count - 1)
                let proposal = try Qwen4MTPDecoding.propose(
                    model: model, state: &state, head: &mtpState, sam: samDrafter, pending: token,
                    depth: k, mode: mtpVerifyMode, override: mtpDraftOverride)
                var kept = 0
                for (index, candidate) in proposal.candidates.enumerated() {
                    steps.append(
                        try Qwen4StepScore.score(
                            index: steps.count, logits: proposal.logits(index), dtype: dtype,
                            greedy: candidate, fed: candidate, forced: nil))
                    generated.append(candidate)
                    kept = index + 1
                    if rule == .endOfTurn, stopTokenIDs.contains(candidate) {
                        finishReason = "eos"
                        stopped = true
                        break
                    }
                    if steps.count >= stepCount { break }
                }
                let commit = try Qwen4MTPDecoding.commitWithTiming(
                    model: model, state: &state, head: &mtpState, proposal: proposal,
                    keeping: kept)
                let committed = proposal.fed.prefix(kept)
                consumedTokenIDs += committed
                samDrafter.extend(contentsOf: committed)
                if mtpState != nil { mtpGiven = state.position }
                let cycle = Qwen4MTPDecoding.cycle(
                    proposal, emitted: kept, rollbackSeconds: commit.rollbackSeconds,
                    catchUpSeconds: commit.catchUpSeconds)
                cycles.append(cycle)
                decodeSeconds += Array(repeating: cycle.seconds / Double(kept), count: kept)
                if let reader = proposal.step.streamReader { readerPasses?.append(reader) }
                token = proposal.candidates[kept - 1]
            }
            break
        }
        while depth == 0 {
            let index = steps.count
            let token = forced?[index] ?? step.greedyTokenID
            steps.append(
                try Qwen4StepScore.score(
                    index: index, logits: step.logits, dtype: dtype, greedy: step.greedyTokenID,
                    fed: token, forced: forced?[index]))
            generated.append(step.greedyTokenID)
            // The reference's order: a stop id ends the turn as `eos` even
            // when it is also the last id the limit allows.
            if rule == .endOfTurn, stopTokenIDs.contains(token) {
                finishReason = "eos"
                break
            }
            if steps.count >= stepCount { break }
            step = try model.decode(token, state: &state)
            consumedTokenIDs.append(token)
            decodeSeconds.append(step.seconds)
            if let reader = step.streamReader { readerPasses?.append(reader) }
            let reads = model.experts.takeExpertReadWindow().map(Qwen4RunEngine.runExpertReads)
            if let line = Qwen4RunEngine.phaseSummary(
                prefill: false, passIndex: decodeSeconds.count, passes: 1, seconds: step.seconds,
                timings: step.timings, expertReads: reads)
            {
                passLines.append(line)
                passLayers.append(
                    Turn.PassLayers(
                        wallSeconds: step.timings.layerWallSeconds,
                        gpuSeconds: step.timings.layerGPUSeconds > 0 ? step.timings.layerGPUSeconds : nil,
                        walk: step.timings.walk.buffers > 0 ? step.timings.walk : nil))
            }
        }
        pendingTokenID = steps.last?.token
        let afterDecode = reads.snapshot
        let expertsAfterDecode = model.experts.readAccounting.snapshot.expertBytesRead
        turnCount += 1
        return Turn(
            index: turnIndex, startPosition: startPosition, inputTokenIDs: inputTokenIDs,
            carriedTokenIDs: carried, closingTokenIDs: closing, previousAnswerClosedBy: closedBy,
            passTokens: pass, passes: first.passes, stopRule: rule, finishReason: finishReason,
            generatedTokenIDs: generated, forcedTokenIDs: forced.map { Array($0.prefix(steps.count)) },
            expectedTokenIDs: nil, matchesExpected: nil, steps: steps,
            top1EqualsForcedSteps: forced == nil
                ? nil : steps.filter { $0.top1IsForced == true }.count,
            prefillSeconds: first.seconds, decodeSeconds: decodeSeconds,
            prefillReads: Qwen4StatedRun.Reads(
                afterPrefill.since(beforePrefill),
                experts: expertsAfterPrefill - expertsBeforePrefill),
            decodeReadsPerToken: Qwen4StatedRun.Reads(
                afterDecode.since(afterPrefill), experts: expertsAfterDecode - expertsAfterPrefill
            ).divided(by: decodeSeconds.count),
            heldExpertsPerLayer: model.experts.held?.width ?? 0,
            endPosition: state.position, streamReaderPasses: readerPasses,
            mtp: depth > 0
                ? Qwen4MTPTurn(
                    depth: depth, cycles: cycles, gate: mtpGate,
                    draftHeadRows: mtpState?.draftHeadRows) : nil,
            decodePassLines: depth > 0 ? nil : passLines,
            decodePassLayers: depth > 0 ? nil : passLayers)
    }
}

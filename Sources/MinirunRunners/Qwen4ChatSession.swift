import Foundation
import MLX
import ModelAdapters

/// One Qwen4 conversation's state as a chat product holds it: the state every
/// turn continues, fed by ``Qwen4Conversation``'s rule, with a turn that
/// reports each id as it is generated and stops when asked.
///
/// ## Why not ``Qwen4Conversation`` itself
///
/// That type is the entry the stated runs and the gates call, and its
/// `respond` takes a whole turn in one call: no id reaches a caller before the
/// turn ends, and nothing can stop it between two tokens. A chat needs both.
/// This type feeds exactly what ``Qwen4Conversation/respond(to:maxNewTokens:stop:forcedTokenIDs:passTokens:)``
/// feeds (the previous answer's last id, `<|im_end|>` when the answer did not
/// close itself, then the turn's ids, in the plan's passes and, for a later
/// turn, the last id in a pass of its own, stopping at an end-of-turn id or
/// the limit), and `Qwen4ChatSessionTests` holds the two to
/// the same ids and the same state on the fixture. A per-step callback on
/// ``Qwen4Conversation`` would let this type become a thin wrapper of it.
///
/// ## The model is not the session's
///
/// The state is a function of the ids fed, not of what is resident: the model
/// at any rung of the same container continues it. So a session outlives the
/// model it was started with, and a turn names the model it runs on.
///
/// ## A turn stopped part way
///
/// Stopped between two decode steps, the state is whole: every generated id
/// but the last has been fed, and the last is pending, exactly as after a turn
/// that reached its limit. Stopped inside the prefill, some of the turn's ids
/// have been fed and some not; the session is then ``isUsable`` false and
/// must not be continued.
public final class Qwen4ChatSession {
    public let stopTokenIDs: [Int]
    public var closingTokenID: Int { stopTokenIDs[0] }
    public private(set) var state: Qwen4ModelState
    /// Every id the state has consumed, in order.
    public private(set) var consumedTokenIDs: [Int] = []
    /// The previous answer's last id, which the state has not consumed.
    public private(set) var pendingTokenID: Int?
    public private(set) var turnCount = 0
    /// False once a turn was stopped inside its prefill.
    public private(set) var isUsable = true
    /// The MTP head's state, while the turns that drafted cover every
    /// consumed position; nil otherwise (``Qwen4MTPDecoding``).
    public private(set) var mtpState: Qwen4MTPState?
    /// Suffix Automaton drafter over the session's committed tokens
    /// (``Qwen4SAMDrafter``). Updated only when a turn drafts (`depth > 0`).
    public private(set) var samDrafter = Qwen4SAMDrafter()
    private var mtpGiven = 0

    public init(
        model: Qwen4Model, stopTokenIDs: [Int] = Qwen4Conversation.endOfTurnTokenIDs
    ) throws {
        guard !stopTokenIDs.isEmpty else {
            throw Qwen4Error.configuration("a conversation needs an end-of-turn id")
        }
        self.stopTokenIDs = stopTokenIDs
        state = try model.makeState()
    }

    /// Resume a chat session from a previously persisted ``Qwen4RestoredSession``.
    public init(
        restored: Qwen4RestoredSession,
        stopTokenIDs: [Int] = Qwen4Conversation.endOfTurnTokenIDs
    ) throws {
        guard !stopTokenIDs.isEmpty else {
            throw Qwen4Error.configuration("a conversation needs an end-of-turn id")
        }
        guard restored.state.position == restored.consumedTokenIDs.count else {
            throw Qwen4Error.configuration(
                "restored state position \(restored.state.position) disagrees with "
                    + "\(restored.consumedTokenIDs.count) consumed token ids")
        }
        self.stopTokenIDs = stopTokenIDs
        self.state = restored.state
        self.consumedTokenIDs = restored.consumedTokenIDs
        self.pendingTokenID = restored.pendingTokenID
        self.turnCount = restored.turnCount
        self.isUsable = true
    }

    /// Resume a chat session from an in-memory CoW ``Qwen4ModelState`` snapshot
    /// (e.g. a 1-slot system-prompt checkpoint).
    public init(
        snapshot: Qwen4ModelState,
        consumedTokenIDs: [Int],
        pendingTokenID: Int? = nil,
        turnCount: Int = 0,
        stopTokenIDs: [Int] = Qwen4Conversation.endOfTurnTokenIDs
    ) throws {
        guard !stopTokenIDs.isEmpty else {
            throw Qwen4Error.configuration("a conversation needs an end-of-turn id")
        }
        guard snapshot.position == consumedTokenIDs.count else {
            throw Qwen4Error.configuration(
                "snapshot state position \(snapshot.position) disagrees with "
                    + "\(consumedTokenIDs.count) consumed token ids")
        }
        self.stopTokenIDs = stopTokenIDs
        self.state = snapshot
        self.consumedTokenIDs = consumedTokenIDs
        self.pendingTokenID = pendingTokenID
        self.turnCount = turnCount
        self.isUsable = true
    }

    /// Prefill `tokenIDs` onto the current state without generating a reply token,
    /// leaving `state` positioned at `consumedTokenIDs.count` so a CoW snapshot
    /// can be taken at a prefix boundary (e.g. after a system prompt).
    public func prefillPrefix(
        model: Qwen4Model,
        tokenIDs: [Int],
        passTokens: Int?,
        observer: Observer = Observer()
    ) throws {
        guard isUsable else {
            throw Qwen4Error.configuration("this conversation's state was left part way through a prefill")
        }
        guard !tokenIDs.isEmpty else { return }
        if let passTokens, passTokens < 1 {
            throw Qwen4Error.configuration("a prefill pass of \(passTokens) tokens")
        }
        let chunks = Self.passes(
            of: tokenIDs.count, passTokens: passTokens, lastTokenAlone: false)
        let total = chunks.count
        var done = 0
        do {
            for range in chunks {
                try autoreleasepool {
                    try observer.checkpoint()
                    let pass = Array(tokenIDs[range])
                    isUsable = false
                    _ = try model.prefill(
                        pass, state: &state, passTokens: nil, onLayerCompleted: observer.layer,
                        preMixer: nil)
                    consumedTokenIDs += pass
                    done += 1
                    isUsable = done == total
                    observer.prefillPass(done, total)
                }
            }
        } catch {
            throw Stopped(underlying: error, generatedTokenIDs: [], prefillCompleted: false)
        }
        pendingTokenID = nil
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

    /// Whether every QSA attention cache held by this session (including its
    /// MTP head cache, when present) stores K and V in `mode`.
    public func matchesKVQuantMode(_ mode: Qwen4KVQuantMode) -> Bool {
        guard state.matchesKVQuantMode(mode) else { return false }
        if let mtpState, mtpState.kvQuantMode != mode { return false }
        return true
    }

    /// What a turn sees and may stop.
    public struct Observer {
        /// Called before each prefill pass and each decode step; a throw
        /// stops the turn there (a cancellation, or a budget check).
        public var checkpoint: () throws -> Void
        /// A prefill pass ended: passes done, passes in the turn.
        public var prefillPass: (_ done: Int, _ total: Int) -> Void
        /// One generated id, the first from the prefill's last position.
        public var token: (_ index: Int, _ tokenID: Int, _ seconds: Double) -> Void
        /// A layer of the pass in flight ended: layers done in this pass, and
        /// the pass's layer count. Called on the pass's thread after the
        /// layer's own `eval`, so it adds no forcing point; it should return
        /// at once.
        public var layer: (_ completed: Int, _ total: Int) -> Void
        /// A decode step is about to run; it generates the id of this index.
        public var decodeStep: (_ index: Int) -> Void
        /// The prefill (all of its passes, `passes` of them) or one decode
        /// step ended, before its id is reported: its seconds, where its
        /// thread spent them (``Qwen4PassTimings``) and the logits its id is
        /// chosen from (materialized on the host when this callback is used).
        public var passCompleted:
            (
                _ prefill: Bool, _ passes: Int, _ seconds: Double, _ timings: Qwen4PassTimings,
                _ logits: [Float]
            ) -> Void
        {
            didSet { observesEagerLogits = true }
        }
        /// Whether the caller installed an eager ``passCompleted`` closure that
        /// consumes full host logits on every step.
        private(set) var observesEagerLogits: Bool
        /// Optional deferred variant of ``passCompleted`` that receives a lazy
        /// host-logits closure instead of eagerly copying `[vocabulary]` floats
        /// to CPU on every pass. When set, ``passCompleted`` is not invoked.
        public var passCompletedLazy: (
            (
                _ prefill: Bool, _ passes: Int, _ seconds: Double, _ timings: Qwen4PassTimings,
                _ logits: @escaping @Sendable () -> [Float]
            ) -> Void
        )?
        /// An MTP cycle ended, before its pass is reported: the drafts it
        /// made, those the main model accepted, and the ids it emits.
        public var cycle: (_ drafted: Int, _ accepted: Int, _ emitted: Int) -> Void

        public init(
            checkpoint: @escaping () throws -> Void = {},
            prefillPass: @escaping (Int, Int) -> Void = { _, _ in },
            token: @escaping (Int, Int, Double) -> Void = { _, _, _ in },
            layer: @escaping (Int, Int) -> Void = { _, _ in },
            decodeStep: @escaping (Int) -> Void = { _ in },
            passCompleted: (
                (Bool, Int, Double, Qwen4PassTimings, [Float]) -> Void
            )? = nil,
            passCompletedLazy: (
                (Bool, Int, Double, Qwen4PassTimings, @escaping @Sendable () -> [Float]) -> Void
            )? = nil,
            cycle: @escaping (Int, Int, Int) -> Void = { _, _, _ in }
        ) {
            self.cycle = cycle
            self.checkpoint = checkpoint
            self.prefillPass = prefillPass
            self.token = token
            self.layer = layer
            self.decodeStep = decodeStep
            self.observesEagerLogits = (passCompleted != nil)
            self.passCompleted = passCompleted ?? { _, _, _, _, _ in }
            self.passCompletedLazy = passCompletedLazy
        }
    }

    public struct Turn: Sendable, Equatable {
        public let index: Int
        public let startPosition: Int
        public let fedTokenIDs: [Int]
        /// The passes the prefill took, in tokens.
        public let passes: [Int]
        /// `eos` or `length`.
        public let finishReason: String
        public let generatedTokenIDs: [Int]
        public let prefillSeconds: Double
        public let decodeSeconds: [Double]
        public let heldExpertsPerLayer: Int
        public let endPosition: Int
        /// The MTP cycles, when the turn drafted; nil for the decode loop.
        public var mtp: Qwen4MTPTurn? = nil
    }

    /// The passes a prefill of `count` ids takes, as index ranges.
    static func passes(
        of count: Int, passTokens: Int?, lastTokenAlone: Bool
    ) -> [Range<Int>] {
        let body = lastTokenAlone ? count - 1 : count
        let length = passTokens ?? max(1, body)
        var ranges = stride(from: 0, to: body, by: length).map {
            $0..<min(body, $0 + length)
        }
        if body < count { ranges.append(body..<count) }
        return ranges
    }

    /// Stopped by the observer: what the turn had generated, and whether the
    /// session can still be continued.
    public struct Stopped: Error {
        public let underlying: Error
        public let generatedTokenIDs: [Int]
        public let prefillCompleted: Bool
    }

    /// One free turn.
    ///
    /// - Parameters:
    ///   - passTokens: the longest prefill pass, the plan's; nil is one pass.
    ///   - heldExpertsPerLayer: held-expert pool width for this turn, resized
    ///     before prefill when provided and routed experts are not resident.
    ///   - mtpDepth: drafts an MTP cycle makes at most; 0 is the decode
    ///     loop. With a depth the turn emits the same ids, a cycle's ids
    ///     reported one by one after its verify pass, and a stop between two
    ///     cycles leaves the state as a stop between two decode steps does.
    ///   - mtpGate: stops a cycle's chain early by its drafts' margins
    ///     (``Qwen4MTPGate``); nil drafts every cycle to the depth.
    ///   - mtpDraftHeadRows: the output head's first rows a draft step
    ///     computes; nil is the whole head.
    public func respond(
        model: Qwen4Model, to inputTokenIDs: [Int], maxNewTokens: Int, passTokens: Int?,
        heldExpertsPerLayer: Int? = nil, mtpDepth: Int = 0, mtpGate: Qwen4MTPGate? = nil,
        mtpDraftHeadRows: Int? = nil, sampling: SamplingParameters = .greedy,
        observer: Observer = Observer()
    ) throws -> Turn {
        let fed = fedTokenIDs(for: inputTokenIDs)
        return try respondFeeding(
            model: model, fed: fed, maxNewTokens: maxNewTokens, passTokens: passTokens,
            lastTokenAlone: turnCount > 0, heldExpertsPerLayer: heldExpertsPerLayer,
            mtpDepth: mtpDepth, mtpGate: mtpGate, mtpDraftHeadRows: mtpDraftHeadRows,
            sampling: sampling, observer: observer)
    }

    /// Continue directly from `consumedTokenIDs` by feeding `deltaTokenIDs`
    /// without prepending `pendingTokenID` or `<|im_end|>` (used by stateless
    /// OpenAI strict token-ID prefix continuation where `deltaTokenIDs` is
    /// already `promptIDs[consumedTokenIDs.count...]`).
    public func respondDirect(
        model: Qwen4Model, deltaTokenIDs: [Int], maxNewTokens: Int, passTokens: Int?,
        heldExpertsPerLayer: Int? = nil, mtpDepth: Int = 0, mtpGate: Qwen4MTPGate? = nil,
        mtpDraftHeadRows: Int? = nil, sampling: SamplingParameters = .greedy,
        observer: Observer = Observer()
    ) throws -> Turn {
        try respondFeeding(
            model: model, fed: deltaTokenIDs, maxNewTokens: maxNewTokens, passTokens: passTokens,
            lastTokenAlone: !consumedTokenIDs.isEmpty, heldExpertsPerLayer: heldExpertsPerLayer,
            mtpDepth: mtpDepth, mtpGate: mtpGate, mtpDraftHeadRows: mtpDraftHeadRows,
            sampling: sampling, observer: observer)
    }

    private func respondFeeding(
        model: Qwen4Model, fed: [Int], maxNewTokens: Int, passTokens: Int?,
        lastTokenAlone: Bool, heldExpertsPerLayer: Int?, mtpDepth: Int,
        mtpGate: Qwen4MTPGate?, mtpDraftHeadRows: Int?, sampling: SamplingParameters,
        observer: Observer
    ) throws -> Turn {
        guard isUsable else {
            throw Qwen4Error.configuration("this conversation's state was left part way through a prefill")
        }
        guard !fed.isEmpty else {
            throw Qwen4Error.configuration("a turn needs at least one input id")
        }
        guard maxNewTokens >= 1 else {
            throw Qwen4Error.configuration("a turn generates at least one id, not \(maxNewTokens)")
        }
        if let passTokens, passTokens < 1 {
            throw Qwen4Error.configuration("a prefill pass of \(passTokens) tokens")
        }
        if let heldExpertsPerLayer, !model.experts.isResident {
            try model.setHeldExpertsPerLayer(heldExpertsPerLayer)
        }
        let startPosition = state.position
        let depth = Qwen4MTPDecoding.depth(mtpDepth, model: model, state: state)
        let hasMTPHead = model.mtpHead != nil
        if depth > 0 && hasMTPHead {
            if mtpState == nil || mtpGiven != state.position || mtpState!.depthCapacity < depth {
                mtpState = try model.makeMTPState(depth: depth)
                mtpGiven = state.position
            }
            mtpState!.gate = mtpGate
            mtpState!.draftHeadRows = try model.validatedDraftHeadRows(mtpDraftHeadRows)
        } else {
            mtpState = nil
        }
        // `Qwen4Model.prefill`'s shape: the first turn is one block in the
        // plan's passes; a later turn feeds every id but the last in those
        // passes and the last in a pass of its own (`lastTokenAlone`).
        let chunks = Self.passes(
            of: fed.count, passTokens: passTokens, lastTokenAlone: lastTokenAlone)
        let total = chunks.count

        // With MTP, the head is given each pass's streams and catches up.
        let preMixer: ((MLXArray, [Int]) throws -> Void)? =
            (depth == 0 || !hasMTPHead)
            ? nil
            : { [self] streams, tokens in
                model.mtpRecord(&mtpState!, streams: streams, consumed: tokens)
                try model.mtpCatchUp(&mtpState!, seeding: false)
            }
        // The prefill, one pass at a time, with a checkpoint before each.
        var step: Qwen4Step?
        var passes = [Int]()
        var prefillSeconds = 0.0
        var prefillTimings = Qwen4PassTimings()
        var done = 0
        do {
            for range in chunks {
                try autoreleasepool {
                    try observer.checkpoint()
                    let pass = Array(fed[range])
                    isUsable = false
                    let next = try model.prefill(
                        pass, state: &state, passTokens: nil, onLayerCompleted: observer.layer,
                        preMixer: preMixer)
                    consumedTokenIDs += pass
                    done += 1
                    isUsable = done == total
                    passes.append(pass.count)
                    prefillSeconds += next.seconds
                    prefillTimings = prefillTimings.adding(next.timings)
                    step = next
                    observer.prefillPass(done, total)
                }
            }
        } catch {
            throw Stopped(underlying: error, generatedTokenIDs: [], prefillCompleted: false)
        }
        guard var current = step else {
            throw Qwen4Error.configuration("a turn fed no ids")
        }
        // The fed ids closed the previous answer.
        pendingTokenID = nil
        let sampler = HostTokenSampler(parameters: sampling)
        let firstToken = sampler.sample(
            atPosition: 0, logits: current.logitsProvider(), greedyTokenID: current.greedyTokenID)
        if depth > 0 {
            if hasMTPHead {
                model.mtpResolve(&mtpState!, next: firstToken)
                mtpGiven = state.position
            }
            if samDrafter.totalExtended != startPosition {
                samDrafter.reset()
                samDrafter.extend(contentsOf: consumedTokenIDs)
            } else {
                samDrafter.extend(contentsOf: fed)
            }
        }
        if let lazy = observer.passCompletedLazy {
            lazy(true, passes.count, prefillSeconds, prefillTimings, current.logitsProvider)
        } else {
            observer.passCompleted(true, passes.count, prefillSeconds, prefillTimings, current.logits)
        }
        // Once a reply: the first native decode step times one layer of each
        // kind dispatch by dispatch, for the pass line of the run's record.
        if model.options.nativeDecode { MLX.Memory.clearCache() }
        model.requestNativeDispatchProfile()
        defer { model.requestNativeDispatchProfile(false) }
        if depth > 0 {
            return try respondDrafting(
                model: model, firstToken: firstToken, depth: depth, maxNewTokens: maxNewTokens,
                fed: fed, startPosition: startPosition, passes: passes,
                prefillSeconds: prefillSeconds, sampler: sampler, observer: observer)
        }

        var generated = [Int]()
        var decodeSeconds = [Double]()
        var finishReason = "length"
        var seconds = prefillSeconds
        var token = firstToken
        while true {
            var shouldBreak = false
            try autoreleasepool {
                generated.append(token)
                observer.token(generated.count - 1, token, seconds)
                // The reference's order: a stop id ends the turn as `eos` even when
                // it is also the last id the limit allows.
                if stopTokenIDs.contains(token) {
                    finishReason = "eos"
                    shouldBreak = true
                    return
                }
                if generated.count >= maxNewTokens {
                    shouldBreak = true
                    return
                }
                do {
                    try observer.checkpoint()
                } catch {
                    pendingTokenID = token
                    turnCount += 1
                    throw Stopped(underlying: error, generatedTokenIDs: generated, prefillCompleted: true)
                }
                observer.decodeStep(generated.count)
                let writeLogits = !(sampler.parameters.isGreedy && !observer.observesEagerLogits)
                do {
                    current = try model.decode(
                        token, state: &state, writeLogits: writeLogits,
                        onLayerCompleted: observer.layer)
                } catch {
                    // A step that failed part way leaves no state to continue.
                    isUsable = false
                    throw error
                }
                consumedTokenIDs.append(token)
                decodeSeconds.append(current.seconds)
                seconds = current.seconds
                if let lazy = observer.passCompletedLazy {
                    lazy(false, 1, current.seconds, current.timings, current.logitsProvider)
                } else {
                    observer.passCompleted(false, 1, current.seconds, current.timings, current.logits)
                }
                token = sampler.sample(
                    atPosition: generated.count,
                    logits: current.logitsProvider(),
                    greedyTokenID: current.greedyTokenID)
            }
            if shouldBreak { break }
        }
        pendingTokenID = generated.last
        let index = turnCount
        turnCount += 1
        return Turn(
            index: index, startPosition: startPosition, fedTokenIDs: fed, passes: passes,
            finishReason: finishReason, generatedTokenIDs: generated,
            prefillSeconds: prefillSeconds, decodeSeconds: decodeSeconds,
            heldExpertsPerLayer: model.experts.held?.width ?? 0,
            endPosition: state.position)
    }

    /// The rest of a turn after its prefill, with MTP cycles in place of
    /// decode steps (``Qwen4MTPDecoding``). A cycle's ids are reported after
    /// its verify pass, in order; the observer's checkpoint runs before each
    /// cycle, where the state is whole.
    private func respondDrafting(
        model: Qwen4Model, firstToken: Int, depth: Int, maxNewTokens: Int, fed: [Int],
        startPosition: Int, passes: [Int], prefillSeconds: Double,
        sampler: HostTokenSampler, observer: Observer
    ) throws -> Turn {
        var generated = [firstToken]
        var decodeSeconds = [Double]()
        var cycles = [Qwen4MTPCycle]()
        var finishReason = "length"
        observer.token(0, firstToken, prefillSeconds)
        var token = firstToken
        var stopped = stopTokenIDs.contains(token)
        if stopped { finishReason = "eos" }
        while !stopped, generated.count < maxNewTokens {
            try autoreleasepool {
                do {
                    try observer.checkpoint()
                } catch {
                    pendingTokenID = token
                    turnCount += 1
                    throw Stopped(underlying: error, generatedTokenIDs: generated, prefillCompleted: true)
                }
                observer.decodeStep(generated.count)
                let k = Swift.min(depth, maxNewTokens - generated.count - 1)
                let proposal: Qwen4MTPDecoding.Proposal
                var kept = 0
                let commit: Qwen4MTPDecoding.CommitResult
                do {
                    // The verify pass is the cycle's one pass of the model's
                    // layers, so it tells the grid each of them; the draft
                    // head's one layer is not counted among them.
                    let writeLogits = !(sampler.parameters.isGreedy && !observer.observesEagerLogits)
                    proposal = try Qwen4MTPDecoding.propose(
                        model: model, state: &state, head: &mtpState, sam: samDrafter, pending: token,
                        depth: k, sampler: sampler, generationPosition: generated.count,
                        writeLogits: writeLogits, onLayerCompleted: observer.layer)
                    for (index, candidate) in proposal.candidates.enumerated() {
                        kept = index + 1
                        if stopTokenIDs.contains(candidate) {
                            stopped = true
                            finishReason = "eos"
                            break
                        }
                        if generated.count + kept >= maxNewTokens { break }
                    }
                    commit = try Qwen4MTPDecoding.commitWithTiming(
                        model: model, state: &state, head: &mtpState, proposal: proposal,
                        keeping: kept)
                } catch {
                    // A cycle that failed part way leaves no state to continue.
                    isUsable = false
                    throw error
                }
                let committed = proposal.fed.prefix(kept)
                consumedTokenIDs += committed
                samDrafter.extend(contentsOf: committed)
                if mtpState != nil { mtpGiven = state.position }
                let cycle = Qwen4MTPDecoding.cycle(
                    proposal, emitted: kept, rollbackSeconds: commit.rollbackSeconds,
                    catchUpSeconds: commit.catchUpSeconds)
                cycles.append(cycle)
                var timings = proposal.step.timings
                timings.layers = proposal.step.timings.layers
                timings.mtpDraftSeconds = cycle.draftSeconds
                timings.mtpRollbackSeconds = cycle.rollbackSeconds
                observer.cycle(cycle.drafted, cycle.accepted, kept)
                if let lazy = observer.passCompletedLazy {
                    lazy(false, 1, cycle.seconds, timings, proposal.logitsProvider(kept - 1))
                } else {
                    observer.passCompleted(false, 1, cycle.seconds, timings, proposal.logits(kept - 1))
                }
                for index in 0..<kept {
                    let candidate = proposal.candidates[index]
                    generated.append(candidate)
                    let share = cycle.seconds / Double(kept)
                    decodeSeconds.append(share)
                    observer.token(generated.count - 1, candidate, index == 0 ? cycle.seconds : 0)
                }
                token = proposal.candidates[kept - 1]
            }
        }
        pendingTokenID = generated.last
        let index = turnCount
        turnCount += 1
        var turn = Turn(
            index: index, startPosition: startPosition, fedTokenIDs: fed, passes: passes,
            finishReason: finishReason, generatedTokenIDs: generated,
            prefillSeconds: prefillSeconds, decodeSeconds: decodeSeconds,
            heldExpertsPerLayer: model.experts.held?.width ?? 0,
            endPosition: state.position)
        turn.mtp = Qwen4MTPTurn(
            depth: depth, cycles: cycles, gate: mtpState?.gate,
            draftHeadRows: mtpState?.draftHeadRows)
        return turn
    }
}

import Foundation
import MLX
import MLXBridge
import ModelAdapters
import StorageCore

/// One MTP cycle as a turn records it (`docs/design/qwen4-mtp.md` section 2).
public struct Qwen4MTPCycle: Codable, Sendable, Equatable {
    /// Drafts the head made for this cycle.
    public let drafted: Int
    /// Leading drafts the main model's own greedy ids confirmed.
    public let accepted: Int
    /// Ids the cycle emitted: the accepted drafts and the main model's next,
    /// fewer when a stop id or the reply limit ended the turn inside it.
    public let emitted: Int
    /// The head's catch-up and draft chain, seconds.
    public let draftSeconds: Double
    /// The main model's verify pass over the pending id and the drafts.
    public let verifySeconds: Double
    /// The rollback of rejected rows (0 when every row was kept).
    public let rollbackSeconds: Double
    /// Distinct routed experts a layer read, the mean over the layers.
    public let meanUnionExperts: Double
    /// Each draft's top-1 to top-2 logit margin, in the head's order; nil in
    /// a record made before margins were kept.
    public var margins: [Float]? = nil
    /// The native verify pass's walk gaps; nil when the pass did not run the
    /// native walk timeline.
    public var verifyWalk: Qwen4WalkGaps? = nil
    /// Expert pool wait time inside the verify pass, in seconds.
    public var verifyExpertWaitSeconds: Double? = nil
    /// Longest suffix match length when this cycle's drafts came from
    /// ``Qwen4SAMDrafter``; nil when the neural MTP head drafted (or no drafts
    /// were proposed).
    public var samMatchLength: Int? = nil

    public var seconds: Double { draftSeconds + verifySeconds + rollbackSeconds }
}

/// What a turn with MTP did, cycle by cycle.
public struct Qwen4MTPTurn: Codable, Sendable, Equatable {
    /// The depth the turn drafted to: drafts a cycle at most.
    public let depth: Int
    public let cycles: [Qwen4MTPCycle]
    /// The margin gate the turn's chains stopped by; nil drafts every cycle
    /// to ``depth``.
    public var gate: Qwen4MTPGate? = nil
    /// The draft head's rows; nil is the whole output head.
    public var draftHeadRows: Int? = nil

    /// Ids emitted per main-model pass after the prefill's.
    public var tokensPerPass: Double? {
        cycles.isEmpty ? nil : Double(cycles.reduce(0) { $0 + $1.emitted }) / Double(cycles.count)
    }
    /// Accepted drafts over drafted ones.
    public var acceptedShare: Double? {
        let drafted = cycles.reduce(0) { $0 + $1.drafted }
        return drafted == 0 ? nil : Double(cycles.reduce(0) { $0 + $1.accepted }) / Double(drafted)
    }
}

/// The MTP cycle over one conversation's states: draft, verify, walk, roll
/// back, catch up. Lossless: an id is emitted only where the main model's
/// own verify row chose it, and every verify row is the decode step's at
/// that position (``Qwen4Model/verify(_:state:mode:)``), so the ids and
/// their step scores are those of the decode loop.
///
/// A cycle is two calls so a caller can stop inside it: ``propose(model:state:head:pending:depth:mode:)``
/// drafts and verifies and returns the ids the cycle can emit, in order;
/// the caller takes as many as its stop rule allows; ``commit(model:state:head:proposal:keeping:)``
/// leaves the states exactly as a decode loop that emitted those ids leaves
/// them: every emitted id but the last consumed, the last pending, and the
/// head's cache holding every consumed position computed from the main
/// model's verified streams.
public enum Qwen4MTPDecoding {

    /// Maximum pending MTP rows kept before flushing a native `<= 4`-row
    /// catch-up (`Qwen4NativeMTP.maximumRows == 4`), preventing MLX fallbacks
    /// and unbounded pending-stream retention across consecutive SAM-bypassed
    /// cycles.
    public static let nativeCatchUpRowLimit = 4

    /// Timings returned by ``commitWithTiming(model:state:head:proposal:keeping:)``.
    public struct CommitResult: Sendable, Equatable {
        /// Pure rollback of rejected rows (0 when every row was kept).
        public let rollbackSeconds: Double
        /// Bounded `<= 4`-row catch-up flushed to keep `head.pendingRows`
        /// within ``nativeCatchUpRowLimit`` across consecutive SAM hits.
        public let catchUpSeconds: Double

        public init(rollbackSeconds: Double, catchUpSeconds: Double) {
            self.rollbackSeconds = rollbackSeconds
            self.catchUpSeconds = catchUpSeconds
        }
    }

    /// A cycle's drafts and its verify pass.
    public struct Proposal {
        public let pending: Int
        public let drafts: [Int]
        /// Each draft's top-1 to top-2 margin as the head computed it (empty
        /// when ``samMatchLength`` is non-nil or no drafts were proposed).
        public var margins: [Float] = []
        public let step: Qwen4VerifyStep
        public let draftSeconds: Double
        /// Leading drafts the main model confirmed.
        public let accepted: Int
        /// The ids the cycle may emit: the accepted drafts, then the main
        /// model's own id after them (greedy argmax when `temperature <= 0`,
        /// or exact position-seeded target draw when `temperature > 0`).
        public let candidates: [Int]
        /// Longest suffix match length when drafts came from
        /// ``Qwen4SAMDrafter``; nil when drafts came from the neural MTP head
        /// (or when no drafts were proposed).
        public var samMatchLength: Int? = nil

        /// The verify row each candidate was chosen from.
        public func logits(_ index: Int) -> [Float] { step.logits(row: index) }
        /// Deferred host-logits accessor for the verify row of `index`.
        public func logitsProvider(_ index: Int) -> @Sendable () -> [Float] {
            step.logitsProvider(row: index)
        }
        /// The ids the verify pass consumed, in order.
        public var fed: [Int] { [pending] + drafts }
    }

    /// Proposes up to `depth` drafts after `pending` and verifies `pending`
    /// and the drafts in one main-model pass.
    ///
    /// When `sam` is provided and finds a high-confidence suffix match in the
    /// committed token history, its drafts bypass `model.mtpDraftChain` at
    /// sub-millisecond CPU cost. When `head` is nil (`model.mtpHead == nil`),
    /// `sam` drafts standalone (falling back to a 1-row verify pass on a miss).
    /// `depth` 0 verifies the pending id alone.
    ///
    /// When `sampler` is non-nil and non-greedy (`temperature > 0`), target
    /// verification runs lossless position-seeded deterministic-draft rejection
    /// sampling starting at `generationPosition`, reading host logits lazily
    /// only up to the first rejected (or bonus) row. When `sampler` is nil or
    /// greedy, the fast GPU argmax path runs with zero host logits copies.
    ///
    /// `override`, for tests, replaces the proposed drafts (given them and the
    /// pending id's position) before the verify pass.
    public static func propose(
        model: Qwen4Model, state: inout Qwen4ModelState, head: inout Qwen4MTPState?,
        sam: Qwen4SAMDrafter? = nil,
        pending: Int, depth: Int, mode: Qwen4VerifyMode = .batched,
        sampler: HostTokenSampler? = nil,
        generationPosition: Int = 0,
        writeLogits: Bool = true,
        override: ((_ drafts: [Int], _ position: Int) -> [Int])? = nil,
        onLayerCompleted: ((_ completed: Int, _ total: Int) -> Void)? = nil
    ) throws -> Proposal {
        let drafted = MonotonicClock.now()
        // No more rows than the model verifies as its decode steps would
        // compute them (the native pass's, below the first selecting
        // position).
        let depth = Swift.max(0, Swift.min(depth, model.verifyRowLimit(state: state) - 1))
        MetalCommandTimeline.mark("draft \(depth)")
        var drafts: [Int] = []
        var margins: [Float] = []
        var samMatchLength: Int? = nil
        if depth > 0 {
            if let sam,
                let samMatch = samDraft(sam: sam, head: head, pending: pending, depth: depth)
            {
                drafts = samMatch.drafts
                samMatchLength = samMatch.matchLength
            } else if head != nil {
                let chain = try model.mtpDraftChain(&head!, depth: depth)
                drafts = chain.drafts
                margins = chain.margins
            }
        }
        if let override { drafts = override(drafts, state.position) }
        let draftSeconds = MonotonicClock.seconds(since: drafted)
        MetalCommandTimeline.mark("draft end")
        let needsLogits = writeLogits || (sampler != nil && !sampler!.parameters.isGreedy)
        let step = try model.verify(
            [pending] + drafts, state: &state, mode: mode, writeLogits: needsLogits,
            onLayerCompleted: onLayerCompleted)
        let accepted: Int
        let candidates: [Int]
        if let sampler, !sampler.parameters.isGreedy {
            let verification = sampler.verifyDrafts(
                startPosition: generationPosition,
                drafts: drafts,
                greedyTokenIDs: step.greedy,
                rowLogits: { row in step.logits(row: row) })
            accepted = verification.accepted
            candidates = verification.candidates
        } else {
            var count = 0
            while count < drafts.count, drafts[count] == step.greedy[count] { count += 1 }
            accepted = count
            candidates = Array(step.greedy[0...count])
        }
        return Proposal(
            pending: pending, drafts: drafts, margins: margins, step: step,
            draftSeconds: draftSeconds, accepted: accepted, candidates: candidates,
            samMatchLength: samMatchLength)
    }

    /// Convenience overload taking a non-optional `head`.
    public static func propose(
        model: Qwen4Model, state: inout Qwen4ModelState, head: inout Qwen4MTPState,
        sam: Qwen4SAMDrafter? = nil,
        pending: Int, depth: Int, mode: Qwen4VerifyMode = .batched,
        sampler: HostTokenSampler? = nil,
        generationPosition: Int = 0,
        writeLogits: Bool = true,
        override: ((_ drafts: [Int], _ position: Int) -> [Int])? = nil,
        onLayerCompleted: ((_ completed: Int, _ total: Int) -> Void)? = nil
    ) throws -> Proposal {
        var optionalHead: Qwen4MTPState? = head
        defer { if let updated = optionalHead { head = updated } }
        return try propose(
            model: model, state: &state, head: &optionalHead, sam: sam, pending: pending,
            depth: depth, mode: mode, sampler: sampler, generationPosition: generationPosition,
            writeLogits: writeLogits, override: override, onLayerCompleted: onLayerCompleted)
    }

    /// Evaluates ``Qwen4SAMDrafter`` under the hybrid or standalone match-length
    /// gate while honoring `head.gate` and `head.draftHeadRows` constraints.
    private static func samDraft(
        sam: Qwen4SAMDrafter, head: Qwen4MTPState?, pending: Int, depth: Int
    ) -> Qwen4SAMDrafter.Match? {
        if let head {
            var samDepth = Swift.min(depth, head.gate?.deepest ?? depth)
            if let gate = head.gate {
                var allowed = 1
                while allowed < samDepth,
                    allowed - 1 < gate.thresholds.count,
                    gate.thresholds[allowed - 1] < Float.greatestFiniteMagnitude / 2
                {
                    allowed += 1
                }
                samDepth = Swift.min(samDepth, allowed)
            }
            guard samDepth >= 1 else { return nil }
            guard let match = sam.draft(
                after: pending,
                maxDrafts: samDepth,
                minMatchLength: Qwen4SAMDrafter.defaultHybridMinMatchLength,
                minDraftLength: samDepth)
            else { return nil }
            if let draftRows = head.draftHeadRows,
                !match.drafts.allSatisfy({ $0 < draftRows })
            {
                return nil
            }
            return match
        } else {
            return sam.draft(
                after: pending,
                maxDrafts: depth,
                minMatchLength: Qwen4SAMDrafter.defaultStandaloneMinMatchLength,
                minDraftLength: 1)
        }
    }

    /// Keep the first `kept` of the proposal's candidates (at least one, at
    /// most all): rolls back rejected main-model rows, trims provisional MTP
    /// entries when `head` is non-nil, and records verified streams into `head`
    /// while flushing `<= nativeCatchUpRowLimit` batches whenever consecutive
    /// SAM hits would otherwise push `head.pendingRows` past the native MTP
    /// row limit.
    @discardableResult
    public static func commitWithTiming(
        model: Qwen4Model, state: inout Qwen4ModelState, head: inout Qwen4MTPState?,
        proposal: Proposal, keeping kept: Int
    ) throws -> CommitResult {
        let candidates = proposal.candidates
        precondition(kept >= 1 && kept <= candidates.count)
        let started = MonotonicClock.now()
        MetalCommandTimeline.mark("rollback \(kept)")
        var arrays = try model.rollbackArrays(&state, keeping: kept, after: proposal.step)
        if head != nil {
            arrays += try model.mtpTrimArrays(&head!)
        }
        let rollbackSeconds: Double
        if !arrays.isEmpty {
            eval(arrays)
            model.pruneNativeKVWrappers()
            rollbackSeconds = MonotonicClock.seconds(since: started)
        } else {
            model.pruneNativeKVWrappers()
            rollbackSeconds = 0
        }
        MetalCommandTimeline.mark("rollback end")
        var catchUpSeconds = 0.0
        if head != nil {
            catchUpSeconds = try recordAndCatchUp(
                model: model, head: &head!,
                streams: proposal.step.preMixerStreams[0..<kept],
                consumed: Array(proposal.fed[0..<kept]),
                next: candidates[kept - 1])
        }
        return CommitResult(rollbackSeconds: rollbackSeconds, catchUpSeconds: catchUpSeconds)
    }

    /// Keep the first `kept` of the proposal's candidates (at least one, at
    /// most all). Returns the rollback's seconds.
    @discardableResult
    public static func commit(
        model: Qwen4Model, state: inout Qwen4ModelState, head: inout Qwen4MTPState,
        proposal: Proposal, keeping kept: Int
    ) throws -> Double {
        var optionalHead: Qwen4MTPState? = head
        defer { if let updated = optionalHead { head = updated } }
        return try commitWithTiming(
            model: model, state: &state, head: &optionalHead, proposal: proposal, keeping: kept
        ).rollbackSeconds
    }

    /// Records `kept` verified `(stream, nextToken)` rows into `head`, packing
    /// up to ``nativeCatchUpRowLimit`` (`4`) rows and flushing with
    /// `mtpCatchUp(seeding: false)` whenever adding all `kept` rows would
    /// exceed ``nativeCatchUpRowLimit``.
    private static func recordAndCatchUp(
        model: Qwen4Model, head: inout Qwen4MTPState,
        streams: MLXArray, consumed: [Int], next: Int
    ) throws -> Double {
        let kept = consumed.count
        let limit = nativeCatchUpRowLimit
        if head.pendingRows + kept <= limit {
            model.mtpRecord(&head, streams: streams, consumed: consumed)
            model.mtpResolve(&head, next: next)
            return 0
        }
        var nextTokens = Array(consumed.dropFirst())
        nextTokens.append(next)
        var offset = 0
        var catchUpSeconds = 0.0
        while offset < kept {
            if head.pendingRows >= limit {
                let t0 = MonotonicClock.now()
                MetalCommandTimeline.mark("sam catchup \(head.pendingRows)")
                try model.mtpCatchUp(&head, seeding: false)
                MetalCommandTimeline.mark("sam catchup end")
                catchUpSeconds += MonotonicClock.seconds(since: t0)
            }
            let room = Swift.max(1, limit - head.pendingRows)
            let take = Swift.min(room, kept - offset)
            let chunkStreams = streams[offset..<(offset + take)]
            let chunkTargets = nextTokens[offset..<(offset + take)]
            var chunkConsumed = [Int]()
            chunkConsumed.reserveCapacity(take)
            chunkConsumed.append(0)
            if take > 1 {
                chunkConsumed.append(contentsOf: chunkTargets.dropLast())
            }
            model.mtpRecord(&head, streams: chunkStreams, consumed: chunkConsumed)
            model.mtpResolve(&head, next: chunkTargets.last!)
            offset += take
        }
        return catchUpSeconds
    }

    /// The cycle's record.
    public static func cycle(
        _ proposal: Proposal, emitted: Int, rollbackSeconds: Double, catchUpSeconds: Double = 0
    ) -> Qwen4MTPCycle {
        let unions = proposal.step.unionExperts
        let walk = proposal.step.timings.walk
        return Qwen4MTPCycle(
            drafted: proposal.drafts.count, accepted: proposal.accepted, emitted: emitted,
            draftSeconds: proposal.draftSeconds + catchUpSeconds,
            verifySeconds: proposal.step.seconds,
            rollbackSeconds: rollbackSeconds,
            meanUnionExperts: unions.isEmpty
                ? 0 : Double(unions.reduce(0, +)) / Double(unions.count),
            margins: proposal.samMatchLength != nil ? nil : proposal.margins,
            verifyWalk: walk.buffers > 0 ? walk : nil,
            verifyExpertWaitSeconds: proposal.step.timings.expertWaitSeconds,
            samMatchLength: proposal.samMatchLength)
    }

    /// The depth a turn drafts to: what the caller asks, at most what the
    /// model's states can roll back. Works both with an MTP head and with
    /// standalone ``Qwen4SAMDrafter`` when `model.mtpHead == nil`; `asked == 0`
    /// stays strictly off.
    public static func depth(_ asked: Int, model: Qwen4Model, state: Qwen4ModelState) -> Int {
        guard asked > 0, model.options.rollbackWindow == 0 else { return 0 }
        return Swift.max(0, Swift.min(asked, state.attentionRollbackWindow))
    }
}

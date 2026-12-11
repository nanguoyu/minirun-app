import Foundation
import MLX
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

    public var seconds: Double { draftSeconds + verifySeconds + rollbackSeconds }
}

/// What a turn with MTP did, cycle by cycle.
public struct Qwen4MTPTurn: Codable, Sendable, Equatable {
    /// The depth the turn drafted to: drafts a cycle at most.
    public let depth: Int
    public let cycles: [Qwen4MTPCycle]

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

    /// A cycle's drafts and its verify pass.
    public struct Proposal {
        public let pending: Int
        public let drafts: [Int]
        public let step: Qwen4VerifyStep
        public let draftSeconds: Double
        /// Leading drafts the main model confirmed.
        public let accepted: Int

        /// The ids the cycle may emit: the accepted drafts, then the main
        /// model's own id after them.
        public var candidates: [Int] { Array(step.greedy[0...accepted]) }
        /// The verify row each candidate was chosen from.
        public func logits(_ index: Int) -> [Float] { step.logits(row: index) }
        /// Deferred host-logits accessor for the verify row of `index`.
        public func logitsProvider(_ index: Int) -> @Sendable () -> [Float] {
            step.logitsProvider(row: index)
        }
        /// The ids the verify pass consumed, in order.
        public var fed: [Int] { [pending] + drafts }
    }

    /// The head drafts up to `depth` ids after `pending`, and the main model
    /// verifies `pending` and the drafts in one pass. `depth` 0 verifies the
    /// pending id alone, a decode step that also gives the head its streams.
    ///
    /// `override`, for tests, replaces the head's drafts (given them and the
    /// pending id's position) before the verify pass; the head runs as it
    /// would.
    public static func propose(
        model: Qwen4Model, state: inout Qwen4ModelState, head: inout Qwen4MTPState,
        pending: Int, depth: Int, mode: Qwen4VerifyMode = .batched,
        override: ((_ drafts: [Int], _ position: Int) -> [Int])? = nil,
        onLayerCompleted: ((_ completed: Int, _ total: Int) -> Void)? = nil
    ) throws -> Proposal {
        let drafted = MonotonicClock.now()
        var drafts = try model.mtpDraft(&head, depth: depth)
        if let override { drafts = override(drafts, state.position) }
        let draftSeconds = MonotonicClock.seconds(since: drafted)
        let step = try model.verify(
            [pending] + drafts, state: &state, mode: mode, onLayerCompleted: onLayerCompleted)
        var accepted = 0
        while accepted < drafts.count, drafts[accepted] == step.greedy[accepted] { accepted += 1 }
        return Proposal(
            pending: pending, drafts: drafts, step: step, draftSeconds: draftSeconds,
            accepted: accepted)
    }

    /// Keep the first `kept` of the proposal's candidates (at least one, at
    /// most all): the main state keeps the verify rows that consumed the
    /// pending id and the drafts before the last kept candidate, which
    /// becomes the pending id; the head drops its provisional entries and is
    /// given the kept rows' verified streams. Returns the rollback's seconds.
    @discardableResult
    public static func commit(
        model: Qwen4Model, state: inout Qwen4ModelState, head: inout Qwen4MTPState,
        proposal: Proposal, keeping kept: Int
    ) throws -> Double {
        let candidates = proposal.candidates
        precondition(kept >= 1 && kept <= candidates.count)
        let started = MonotonicClock.now()
        var arrays = try model.rollbackArrays(&state, keeping: kept, after: proposal.step)
        arrays += try model.mtpTrimArrays(&head)
        let seconds: Double
        if !arrays.isEmpty {
            eval(arrays)
            seconds = MonotonicClock.seconds(since: started)
        } else {
            seconds = 0
        }
        model.mtpRecord(
            &head, streams: proposal.step.preMixerStreams[0..<kept],
            consumed: Array(proposal.fed[0..<kept]))
        model.mtpResolve(&head, next: candidates[kept - 1])
        return seconds
    }

    /// The cycle's record.
    public static func cycle(_ proposal: Proposal, emitted: Int, rollbackSeconds: Double)
        -> Qwen4MTPCycle
    {
        let unions = proposal.step.unionExperts
        return Qwen4MTPCycle(
            drafted: proposal.drafts.count, accepted: proposal.accepted, emitted: emitted,
            draftSeconds: proposal.draftSeconds, verifySeconds: proposal.step.seconds,
            rollbackSeconds: rollbackSeconds,
            meanUnionExperts: unions.isEmpty
                ? 0 : Double(unions.reduce(0, +)) / Double(unions.count))
    }

    /// The depth a turn drafts to: what the caller asks, at most what the
    /// model's states can roll back and nothing without a head.
    public static func depth(_ asked: Int, model: Qwen4Model, state: Qwen4ModelState) -> Int {
        guard asked > 0, model.mtpHead != nil, model.options.rollbackWindow == 0 else { return 0 }
        return Swift.max(0, Swift.min(asked, state.attentionRollbackWindow))
    }
}

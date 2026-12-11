import Foundation
import MinirunKit
import ModelAdapters

/// Qwen4's memory dial: which rung a budget runs at, what each rung costs, and
/// how long a conversation a budget holds, all from ``Qwen4MemoryPlan``.
///
/// One type answers the dial and the run, so the screen cannot promise a
/// residency the run would not take: ``choice(budgetBytes:positions:)`` is the
/// rung both use.
///
/// ## Rungs, not layers
///
/// Qwen4's runner pins by class (design section 6): every layer's dense
/// weights and the final mixer, then the output head, then every routed
/// expert. A budget between two rungs buys the lower rung and a longer
/// context; the plan prices both. There is no partial-expert rung (design
/// section 6.2).
///
/// ## The context is the conversation's
///
/// Every term of a plan grows with the positions it is priced at. A rung's
/// price on the dial is its plan at the conversation's own length, the prompt
/// so far and the reply it asks for (``snapPoints(positions:)``), so a longer
/// conversation moves every rung up. A run takes the highest rung whose plan at
/// its whole conversation fits the budget; a conversation longer than any rung
/// holds at the budget is refused with the plan's shortfall. The longest a
/// conversation can grow at a budget is the floor's context there
/// (``largestContext(budgetBytes:)``), up to the model's own limit.
///
/// ## The device's limits
///
/// The policy is the device's (``Qwen4MemoryPolicy/current``: the process
/// limit an iPhone or iPad reports, under the iOS rule; a Mac's memory). The
/// every-expert rung is also held to the most the GPU keeps resident, when the
/// device states it (`residencyCeilingBytes`), as V4.1's expert rungs are.
public struct Qwen4DialLadder: Sendable, Equatable {
    public let census: Qwen4ByteCensus
    public let config: Qwen4Config
    public let policy: Qwen4MemoryPolicy
    /// The most of a plan's pinned weights the GPU keeps resident; nil when
    /// the device states no such limit.
    public let residencyCeilingBytes: UInt64?
    /// How much of the device held experts may take (``Qwen4HeldExpertRule``);
    /// nil sizes them by the budget and the device's ceilings alone.
    public var heldExpertRule: Qwen4HeldExpertRule?
    /// A held width set by hand in place of the rule's (the Development
    /// page's experiment); nil for the rule's.
    public var heldExpertsByHand: Int?

    /// The rungs the runner takes, in the dial's order. The MTP rung needs a
    /// drafter, which this runner does not have.
    public static let rungs: [Qwen4MemoryRung] = [
        .floor, .layerDense, .layerDenseAndHead, .everything,
    ]

    public init(
        census: Qwen4ByteCensus, config: Qwen4Config,
        policy: Qwen4MemoryPolicy = .current, residencyCeilingBytes: UInt64? = nil,
        heldExpertRule: Qwen4HeldExpertRule? = nil, heldExpertsByHand: Int? = nil
    ) {
        self.census = census
        self.config = config
        self.policy = policy
        self.residencyCeilingBytes = residencyCeilingBytes
        self.heldExpertRule = heldExpertRule
        self.heldExpertsByHand = heldExpertsByHand
    }

    /// The ladder of an opened container.
    public init(
        container: Qwen4Container, policy: Qwen4MemoryPolicy = .current,
        residencyCeilingBytes: UInt64? = nil, heldExpertRule: Qwen4HeldExpertRule? = nil,
        heldExpertsByHand: Int? = nil
    ) throws {
        self.init(
            census: try Qwen4ByteCensus(manifest: container.manifest, config: container.config),
            config: container.config, policy: policy,
            residencyCeilingBytes: residencyCeilingBytes, heldExpertRule: heldExpertRule,
            heldExpertsByHand: heldExpertsByHand)
    }

    /// The positions a plan is priced at: at least one, at most the model's.
    func clamped(_ positions: Int) -> Int {
        min(max(1, positions), config.maximumPositionCount)
    }

    /// The plan of `rung` for a conversation reaching `positions`, with the
    /// longest pass `budgetBytes` holds (the shortest when nil or too small).
    /// `blockTokens` is the turn's block, which its passes cover; nil is the
    /// whole context.
    /// When `sizesHeldExpertsByBudget` is true and `budgetBytes` is stated at
    /// ``Qwen4MemoryRung/layerDenseAndHead``, the spare budget above the
    /// context and shortest pass buys held experts across tokens, reusing or
    /// resizing `previousHeldExpertsPerLayer`, no wider than
    /// ``heldExpertRule`` allows, or ``heldExpertsByHand`` where it is set.
    public func plan(
        _ rung: Qwen4MemoryRung, positions: Int, budgetBytes: UInt64? = nil,
        blockTokens: Int? = nil, sizesHeldExpertsByBudget: Bool = false,
        previousHeldExpertsPerLayer: Int = 0
    ) -> Qwen4MemoryPlan {
        var stated = policy.withContext(clamped(positions))
        if let residencyCeilingBytes {
            stated.residencyCeilingBytes = residencyCeilingBytes
        }
        return Qwen4MemoryPlan.plan(
            rung: rung, census: census, config: config,
            policy: stated, budgetBytes: budgetBytes ?? 0,
            blockTokens: blockTokens,
            sizesHeldExpertsByBudget: sizesHeldExpertsByBudget && budgetBytes != nil,
            previousHeldExpertsPerLayer: previousHeldExpertsPerLayer,
            heldExpertRule: heldExpertRule, heldExpertsByHand: heldExpertsByHand)
    }

    /// The smallest budget at which a conversation reaching `positions`
    /// holds the width the held-expert rule's margin allows on this device,
    /// and that width; nil without a rule, with a width set by hand, when
    /// the device's `ceilingBytes` buys a rung other than dense and head or
    /// holds no pool there, or when the margin is not what sets the width at
    /// the ceiling (the budget or the GPU's ceilings would then be what a
    /// larger budget buys up to the ceiling itself).
    ///
    /// The budget is that width's plan with the shortest pass, the price
    /// ``largestHeldWidth`` holds a width to, so ``choice(budgetBytes:positions:blockTokens:holdsExperts:previousHeldExpertsPerLayer:)``
    /// at it holds exactly the width and one byte less holds one fewer. The
    /// dial's Balanced takes it on a device whose Balanced share funds no
    /// pool (design section 19.7).
    public func marginFundedBudget(
        positions: Int, ceilingBytes: UInt64
    ) -> (bytes: UInt64, width: Int)? {
        guard heldExpertRule != nil, heldExpertsByHand == nil,
            let top = choice(budgetBytes: ceilingBytes, positions: positions),
            top.rung == .layerDenseAndHead, let held = top.heldWidthChoice, held.bound == .margin,
            held.width > 0
        else { return nil }
        var stated = policy.withContext(clamped(positions))
        if let residencyCeilingBytes {
            stated.residencyCeilingBytes = residencyCeilingBytes
        }
        let bytes = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: census, config: config, policy: stated,
            budgetBytes: 0, heldExpertsPerLayer: held.width
        ).requiredBytes
        guard bytes <= ceilingBytes else { return nil }
        return (bytes, held.width)
    }

    /// Whether the device offers `rung` at all.
    public func offers(_ rung: Qwen4MemoryRung) -> Bool {
        guard rung == .everything, let ceiling = residencyCeilingBytes else { return true }
        return plan(.everything, positions: 1).pinnedBytes <= ceiling
    }

    /// The rungs this device offers, in order.
    public var offeredRungs: [Qwen4MemoryRung] { Self.rungs.filter(offers) }

    /// The rung a run of a conversation reaching `positions` takes at
    /// `budgetBytes`: the highest offered rung whose plan fits. Nil when not
    /// even the floor fits.
    /// `blockTokens` is the turn's block (what it feeds), which the plan's
    /// passes cover; nil is the whole context.
    public func choice(
        budgetBytes: UInt64, positions: Int, blockTokens: Int? = nil,
        holdsExperts: Bool = true, previousHeldExpertsPerLayer: Int = 0
    ) -> Qwen4MemoryPlan? {
        guard positions <= config.maximumPositionCount else { return nil }
        for rung in offeredRungs.reversed() {
            let sizesHeld = holdsExperts && rung == .layerDenseAndHead
            let candidate = plan(
                rung, positions: positions, budgetBytes: budgetBytes, blockTokens: blockTokens,
                sizesHeldExpertsByBudget: sizesHeld,
                previousHeldExpertsPerLayer: sizesHeld ? previousHeldExpertsPerLayer : 0)
            if candidate.requiredBytes <= budgetBytes,
                candidate.passTransient.largestArrayBytes <= candidate.maximumBufferBytes
            {
                return candidate
            }
        }
        return nil
    }

    /// The rung and plan ``choice(budgetBytes:positions:blockTokens:holdsExperts:previousHeldExpertsPerLayer:)``
    /// takes, and what drafting with the MTP head adds to it
    /// (``Qwen4MTPPlan``). The rung, every refusal and the longest
    /// conversation are those of the plan without MTP: MTP takes only what
    /// that plan leaves. Where held experts took the whole remainder, they
    /// are sized again after MTP's terms, at the same rung; MTP is off when
    /// even that leaves no room.
    public func mtpChoice(
        budgetBytes: UInt64, positions: Int, blockTokens: Int? = nil, holdsExperts: Bool = true,
        previousHeldExpertsPerLayer: Int = 0, enabled: Bool,
        evidence: Qwen4MTPEvidence = .measured
    ) -> (plan: Qwen4MemoryPlan, mtp: Qwen4MTPPlan)? {
        guard
            let plan = choice(
                budgetBytes: budgetBytes, positions: positions, blockTokens: blockTokens,
                holdsExperts: holdsExperts,
                previousHeldExpertsPerLayer: previousHeldExpertsPerLayer)
        else { return nil }
        let mtp = Qwen4MTPPlan.choice(
            for: plan, census: census, config: config, budgetBytes: budgetBytes, enabled: enabled,
            evidence: evidence)
        // Only a head the budget could not fit beside the held experts is
        // tried again: off by the setting, without a head or without a
        // gaining depth stays off.
        guard enabled, mtp.depth == 0, plan.heldExpertsPerLayer > 0, census.mtpDenseBytes > 0,
            census.mtpExpertBytes > 0
        else { return (plan, mtp) }
        for depth in evidence.gainingDepths(rung: plan.rung) {
            let bound = Qwen4MTPPlan.terms(depth: depth, plan: plan, census: census, config: config)
            guard bound.bytes < budgetBytes else { continue }
            let reduced = self.plan(
                plan.rung, positions: positions, budgetBytes: budgetBytes - bound.bytes,
                blockTokens: blockTokens, sizesHeldExpertsByBudget: holdsExperts,
                previousHeldExpertsPerLayer: previousHeldExpertsPerLayer)
            let terms = Qwen4MTPPlan.terms(
                depth: depth, plan: reduced, census: census, config: config,
                reason: "depth \(depth), held experts sized after it")
            if reduced.requiredBytes + terms.bytes <= budgetBytes,
                reduced.passTransient.largestArrayBytes <= reduced.maximumBufferBytes
            {
                return (reduced, terms)
            }
        }
        return (plan, mtp)
    }

    /// The smallest budget at which each offered rung runs a conversation
    /// reaching `positions`: its plan with the shortest pass.
    public func snapPoints(positions: Int) -> [(rung: Qwen4MemoryRung, bytes: UInt64)] {
        offeredRungs.map { ($0, plan($0, positions: positions).requiredBytes) }
    }

    /// Positions the Floor preset holds beyond the conversation it is priced
    /// at: the next message and a short exchange after it.
    ///
    /// The dial prices a conversation at the prompt so far and the reply
    /// limit (``snapPoints(positions:)``). The message being sent is not in
    /// that prompt yet: a turn adds its own ids (the chat template's and the
    /// message's, about 30 for a short first question), so a Floor priced at
    /// the conversation so far was 0.8 to 3 MB short of every turn it was set
    /// for, and the turn was refused. 2,048 positions, the publisher's
    /// prefill step (``Qwen4MemoryPlan/referencePrefillStepTokens``), hold a
    /// first message, a reply shorter than the limit and a follow-up, and
    /// cost about 58 MB at the floor (28 KB a position for A).
    public static let floorTurnAllowanceTokens = Qwen4MemoryPlan.referencePrefillStepTokens

    /// The least budget at which a turn of a conversation reaching
    /// `positions` (the prompt so far and the reply limit) is admitted at the
    /// floor: the floor rung's plan, the same plan the admission prices, at
    /// `positions` and ``floorTurnAllowanceTokens`` more. A turn whose prompt
    /// and reply stay within those positions is admitted at it, by the App's
    /// check (the floor's plan at the prompt and the reply limit) and by the
    /// run's (``choice(budgetBytes:positions:blockTokens:)``).
    public func floorMinimum(positions: Int) -> UInt64 {
        plan(.floor, positions: positions + Self.floorTurnAllowanceTokens).requiredBytes
    }

    /// What the plan's widest head window and its default read-ahead (the
    /// head and one step) add to the floor's shortest plan, for this
    /// artifact: A 570,807,808 B (82 more tiles and 7 steps), B 715,147,776 B
    /// (63 and 9). Design section 18.
    public var floorStreamBytes: UInt64 {
        let terms = Qwen4MemoryPlan.streamTerms(
            census: census, pinsDense: false, pinsHead: false,
            window: census.widestHeadWindowTiles)
        let window = UInt64(Swift.max(0, census.widestHeadWindowTiles - 1)) * census.headTileBytes
        return window + Swift.min(UInt64(terms.holdingTheHead) * terms.step, terms.cycle)
    }

    /// The Floor preset for a conversation reaching `positions`: the floor's
    /// minimum (``floorMinimum(positions:)``) and ``floorStreamBytes``, so a
    /// turn at Floor reads its dense weights ahead and its head in windows
    /// (owner's decision, 2026-12-06). Where that is more than the device's
    /// ceiling, the minimum. The minimum stays a budget the dial reaches.
    public func floorPreset(positions: Int) -> UInt64 {
        let minimum = floorMinimum(positions: positions)
        let streamed = minimum + floorStreamBytes
        return streamed <= policy.resolvedCeilingBytes ? streamed : minimum
    }

    /// The longest conversation, in positions, `budgetBytes` holds: the
    /// floor's context there, up to the model's limit. Nil when not even one
    /// position fits.
    public func largestContext(budgetBytes: UInt64) -> Int? {
        largestContext(rung: .floor, budgetBytes: budgetBytes)
    }

    /// The longest conversation `budgetBytes` holds at `rung`; nil when not
    /// even one position fits there.
    ///
    /// Priced with the shortest pass: a conversation that long prefills in
    /// more, shorter passes, and the plan takes them rather than refuse it.
    public func largestContext(rung: Qwen4MemoryRung, budgetBytes: UInt64) -> Int? {
        Qwen4MemoryPlan.largestContext(
            rung: rung, census: census, config: config, policy: policy,
            ceilingBytes: budgetBytes, passTokens: Qwen4MemoryPlan.minimumPassTokens)
    }

    /// The most ids a turn after a prompt of `promptTokens` can generate at
    /// `budgetBytes`: the context the floor holds there, less the prompt. 0
    /// when not even one fits.
    public func replyCeiling(budgetBytes: UInt64, promptTokens: Int) -> Int {
        guard let positions = largestContext(budgetBytes: budgetBytes) else { return 0 }
        return max(0, positions - max(1, promptTokens) + 1)
    }

    /// The bytes a decode token reads with nothing pinned.
    public var floorReadBytesPerToken: UInt64 { census.floorReadBytesPerToken }
}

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
///
/// ## The native decode pass
///
/// A policy that prices the native decode pass
/// (``Qwen4MemoryPolicy/nativeDecode``) moves no rung's price, no refusal
/// and no conversation length: every one is priced without the pass
/// (``withoutNativePass``). The pass is priced only at the rung a budget
/// buys without it, on a plan the pass runs on (the layers' dense weights
/// resident, and every routed expert resident or a held pool:
/// `Qwen4NativeDecodeMemory.refusal`), out of what that plan leaves: the
/// held pool is sized after it, and the streams take what is left. Where the
/// pass cannot run on the rung's plan, or the plan leaves too little for it,
/// ``choice(budgetBytes:positions:blockTokens:holdsExperts:previousHeldExpertsPerLayer:)``
/// returns the plan without the pass, and that turn decodes through MLX's
/// pass (``nativePassRefusal(budgetBytes:positions:blockTokens:holdsExperts:previousHeldExpertsPerLayer:)``
/// says why).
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

    /// The ladder of an opened container; `mapsCleanFiles` as
    /// ``Qwen4ByteCensus/init(container:mapsCleanFiles:)`` takes it.
    public init(
        container: Qwen4Container, policy: Qwen4MemoryPolicy = .current,
        residencyCeilingBytes: UInt64? = nil, heldExpertRule: Qwen4HeldExpertRule? = nil,
        heldExpertsByHand: Int? = nil, mapsCleanFiles: Bool = true
    ) throws {
        self.init(
            census: try Qwen4ByteCensus(container: container, mapsCleanFiles: mapsCleanFiles),
            config: container.config, policy: policy,
            residencyCeilingBytes: residencyCeilingBytes, heldExpertRule: heldExpertRule,
            heldExpertsByHand: heldExpertsByHand)
    }

    /// This ladder with the native decode pass left out of its policy: the
    /// ladder every rung, preset, refusal and conversation length is priced
    /// on. Itself when its policy prices no pass.
    public var withoutNativePass: Qwen4DialLadder {
        guard policy.nativeDecode == true else { return self }
        var bare = policy
        bare.nativeDecode = nil
        return Qwen4DialLadder(
            census: census, config: config, policy: bare,
            residencyCeilingBytes: residencyCeilingBytes, heldExpertRule: heldExpertRule,
            heldExpertsByHand: heldExpertsByHand)
    }

    /// This ladder priced with `mode` for QSA KV cache blocks.
    public func withKVQuantMode(_ mode: Qwen4KVQuantMode) -> Qwen4DialLadder {
        let updated = policy.withKVQuantMode(mode)
        guard updated != policy else { return self }
        return Qwen4DialLadder(
            census: census, config: config, policy: updated,
            residencyCeilingBytes: residencyCeilingBytes, heldExpertRule: heldExpertRule,
            heldExpertsByHand: heldExpertsByHand)
    }

    /// Why a run of a conversation reaching `positions` at `budgetBytes`
    /// does not take the native decode pass this ladder prices, as the
    /// run's log says it: the pass cannot run on the plan the budget buys,
    /// or that plan leaves too little for it. Nil when this ladder prices no
    /// pass, when not even the floor fits, or when the plan
    /// ``choice(budgetBytes:positions:blockTokens:holdsExperts:previousHeldExpertsPerLayer:)``
    /// returns holds the pass.
    public func nativePassRefusal(
        budgetBytes: UInt64, positions: Int, blockTokens: Int? = nil,
        holdsExperts: Bool = true, previousHeldExpertsPerLayer: Int = 0
    ) -> String? {
        guard policy.nativeDecode == true else { return nil }
        return nativeChoice(
            budgetBytes: budgetBytes, positions: positions, blockTokens: blockTokens,
            holdsExperts: holdsExperts, previousHeldExpertsPerLayer: previousHeldExpertsPerLayer
        )?.refusal
    }

    /// Why the native pass cannot run on `plan`, or nil when it can
    /// (`Qwen4NativeDecodeMemory.refusal`, which the model refuses a step
    /// by).
    static func nativePassRefusal(on plan: Qwen4MemoryPlan) -> String? {
        guard let residency = plan.rung.residency else {
            return "native decode does not run at the \(plan.rung.rawValue) rung"
        }
        return Qwen4NativeDecodeMemory.refusal(
            residency: residency, heldExpertsPerLayer: plan.heldExpertsPerLayer)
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
        if policy.nativeDecode == true {
            return withoutNativePass.marginFundedBudget(
                positions: positions, ceilingBytes: ceilingBytes)
        }
        guard heldExpertRule != nil, heldExpertsByHand == nil,
            let top = choice(budgetBytes: ceilingBytes, positions: positions),
            top.rung == .layerDenseAndHead, let held = top.heldWidthChoice,
            (held.bound == .margin || held.bound == .adaptive),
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
    ///
    /// Where this ladder prices the native decode pass, the rung is the one
    /// the budget buys without it, and the plan is that rung's with the
    /// pass when the pass runs on it and fits beside it (held experts sized
    /// after it), or without the pass otherwise: that turn decodes through
    /// MLX's pass (``nativePassRefusal(budgetBytes:positions:blockTokens:holdsExperts:previousHeldExpertsPerLayer:)``).
    public func choice(
        budgetBytes: UInt64, positions: Int, blockTokens: Int? = nil,
        holdsExperts: Bool = true, previousHeldExpertsPerLayer: Int = 0
    ) -> Qwen4MemoryPlan? {
        guard policy.nativeDecode == true else {
            return rungChoice(
                budgetBytes: budgetBytes, positions: positions, blockTokens: blockTokens,
                holdsExperts: holdsExperts,
                previousHeldExpertsPerLayer: previousHeldExpertsPerLayer)
        }
        return nativeChoice(
            budgetBytes: budgetBytes, positions: positions, blockTokens: blockTokens,
            holdsExperts: holdsExperts, previousHeldExpertsPerLayer: previousHeldExpertsPerLayer
        )?.plan
    }

    /// The plan a ladder that prices the native pass returns, and, when it
    /// is the plan without the pass, why.
    private func nativeChoice(
        budgetBytes: UInt64, positions: Int, blockTokens: Int?, holdsExperts: Bool,
        previousHeldExpertsPerLayer: Int
    ) -> (plan: Qwen4MemoryPlan, refusal: String?)? {
        guard
            let chosen = withoutNativePass.rungChoice(
                budgetBytes: budgetBytes, positions: positions, blockTokens: blockTokens,
                holdsExperts: holdsExperts,
                previousHeldExpertsPerLayer: previousHeldExpertsPerLayer)
        else { return nil }
        let rung = chosen.rung.rawValue
        if let refused = Self.nativePassRefusal(on: chosen) {
            return (chosen, "the plan at \(rung) cannot take the pass: \(refused)")
        }
        let sizesHeld = holdsExperts && chosen.rung == .layerDenseAndHead
        let native = plan(
            chosen.rung, positions: positions, budgetBytes: budgetBytes, blockTokens: blockTokens,
            sizesHeldExpertsByBudget: sizesHeld,
            previousHeldExpertsPerLayer: sizesHeld ? previousHeldExpertsPerLayer : 0)
        if native.requiredBytes > budgetBytes {
            return (
                chosen,
                "the plan at \(rung) leaves \(native.requiredBytes - budgetBytes) B too few for "
                    + "the pass"
            )
        }
        if native.passTransient.largestArrayBytes > native.maximumBufferBytes {
            return (chosen, "the plan at \(rung) with the pass needs an array over one buffer")
        }
        if Self.nativePassRefusal(on: native) != nil {
            let bound = native.heldWidthChoice?.bound.rawValue ?? "budget"
            return (
                chosen,
                "the plan at \(rung) holds no experts a layer beside the pass (\(bound) bound)"
            )
        }
        return (native, nil)
    }

    /// The highest offered rung whose plan, this ladder's policy as it
    /// stands, fits `budgetBytes`.
    private func rungChoice(
        budgetBytes: UInt64, positions: Int, blockTokens: Int?, holdsExperts: Bool,
        previousHeldExpertsPerLayer: Int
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
        // The GPU working-set ceiling counts only permanent Metal GPU residency
        // (including clean-mapped dense weights of both the main model and MTP,
        // excluding CPU-only / already-deducted reserves). Process footprint
        // (`reduced.requiredBytes + terms.bytes <= budgetBytes`) remains strict.
        let residency = plan.policy.resolvedResidencyCeilingBytes
        let (residencyPlusNonGPU, addOverflow) = residency.addingReportingOverflow(
            plan.nonGPUResidencyBytes)
        let residencyBudget = addOverflow ? UInt64.max : residencyPlusNonGPU
        let cleanMTPDense = census.cleanMapping.mtpDenseBytes
        // Keep the plan's native-pass status: never attach the pass to a plan
        // that fell back to MLX, and never drop a native plan to MLX (or to
        // held = 0, which the native pass refuses) just to turn on MTP.
        let preservesNative = plan.nativeDecodeBytes != nil
        let sizingLadder = preservesNative ? self : withoutNativePass
        struct ProbeKey: Hashable {
            let budget: UInt64
            let gpu: UInt64
        }
        func targetBudget(budgetReserve: UInt64, gpuReserve: UInt64) -> UInt64 {
            let budgetLimit = budgetBytes > budgetReserve ? budgetBytes - budgetReserve : 0
            let (gpuFixed, fixedOverflow) = plan.mappedResidentBytes.addingReportingOverflow(gpuReserve)
            let gpuLimit: UInt64
            if fixedOverflow || gpuFixed >= residencyBudget {
                gpuLimit = 0
            } else {
                gpuLimit = residencyBudget - gpuFixed
            }
            return Swift.min(budgetLimit, gpuLimit)
        }
        for depth in evidence.gainingDepths(rung: plan.rung) {
            let gate = evidence.gate(rung: plan.rung, depth: depth)
            let reason = "depth \(depth), held experts sized after it"
            var best: (plan: Qwen4MemoryPlan, mtp: Qwen4MTPPlan)?
            let initialTerms = Qwen4MTPPlan.terms(
                depth: depth, plan: plan, census: census, config: config)
            var budgetReserve = initialTerms.bytes
            var gpuReserve = initialTerms.gpuResidentBytes(cleanMappedDenseBytes: cleanMTPDense)
            var tried = Set<ProbeKey>()
            for _ in 0..<4 {
                let target = targetBudget(budgetReserve: budgetReserve, gpuReserve: gpuReserve)
                guard target > 0,
                    tried.insert(ProbeKey(budget: budgetReserve, gpu: gpuReserve)).inserted
                else { break }
                let reduced = sizingLadder.plan(
                    plan.rung, positions: positions, budgetBytes: target,
                    blockTokens: blockTokens, sizesHeldExpertsByBudget: holdsExperts,
                    previousHeldExpertsPerLayer: previousHeldExpertsPerLayer)
                if preservesNative, Self.nativePassRefusal(on: reduced) != nil {
                    // `reserve` was priced at a wider held slab; check whether
                    // the minimum held width's smaller MTP slab fits.
                    var stated = sizingLadder.policy.withContext(clamped(positions))
                    if let residencyCeilingBytes {
                        stated.residencyCeilingBytes = residencyCeilingBytes
                    }
                    let minHeldPlan = Qwen4MemoryPlan.plan(
                        rung: plan.rung, census: census, config: config, policy: stated,
                        budgetBytes: target, blockTokens: blockTokens,
                        heldExpertsPerLayer: config.expertsPerToken,
                        previousHeldExpertsPerLayer: previousHeldExpertsPerLayer)
                    let minTerms = Qwen4MTPPlan.terms(
                        depth: depth, plan: minHeldPlan, census: census, config: config)
                    let minBudgetReserve = minTerms.bytes
                    let minGPUReserve = minTerms.gpuResidentBytes(
                        cleanMappedDenseBytes: cleanMTPDense)
                    guard minBudgetReserve < budgetReserve || minGPUReserve < gpuReserve else {
                        break
                    }
                    budgetReserve = minBudgetReserve
                    gpuReserve = minGPUReserve
                    continue
                }
                let terms = Qwen4MTPPlan.terms(
                    depth: depth, plan: reduced, census: census, config: config,
                    gate: gate, reason: reason)
                // Compare strictly against permanent Metal GPU residency without
                // double-charging CPU-only or already-deducted reserves.
                let termsGPU = terms.gpuResidentBytes(cleanMappedDenseBytes: cleanMTPDense)
                let onGPU = reduced.gpuResidentBytes + termsGPU
                let heldBufferFits =
                    reduced.heldExpertsPerLayer == 0
                    || Swift.max(
                        census.largestHeldArrayBytes(width: reduced.heldExpertsPerLayer),
                        census.largestHeldMTPArrayBytes(width: reduced.heldExpertsPerLayer))
                        <= reduced.maximumBufferBytes
                let fits =
                    reduced.requiredBytes + terms.bytes <= budgetBytes
                    && onGPU <= reduced.policy.resolvedResidencyCeilingBytes
                    && reduced.passTransient.largestArrayBytes <= reduced.maximumBufferBytes
                    && heldBufferFits
                if fits {
                    if best == nil
                        || reduced.heldExpertsPerLayer > best!.plan.heldExpertsPerLayer
                        || (reduced.heldExpertsPerLayer == best!.plan.heldExpertsPerLayer
                            && reduced.passTokens > best!.plan.passTokens)
                    {
                        best = (reduced, terms)
                    }
                    // Shrinking held experts shrinks MTP's held-layer slab: if
                    // either reserve shrank, probe once more to recover any
                    // expert or pass width the freed bytes hold.
                    guard terms.bytes < budgetReserve || termsGPU < gpuReserve else { break }
                } else {
                    // If `reduced`'s terms grew above our probe reserve (e.g. a
                    // longer pass or streaming pool), retry with the larger reserve.
                    guard terms.bytes > budgetReserve || termsGPU > gpuReserve else { break }
                }
                budgetReserve = terms.bytes
                gpuReserve = termsGPU
            }
            if let best { return best }
        }
        return (plan, mtp)
    }

    /// The smallest budget at which each offered rung runs a conversation
    /// reaching `positions`: its plan with the shortest pass, without the
    /// native decode pass.
    public func snapPoints(positions: Int) -> [(rung: Qwen4MemoryRung, bytes: UInt64)] {
        let bare = withoutNativePass
        return bare.offeredRungs.map { ($0, bare.plan($0, positions: positions).requiredBytes) }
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
        withoutNativePass.plan(.floor, positions: positions + Self.floorTurnAllowanceTokens)
            .requiredBytes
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
    /// minimum (``floorMinimum(positions:)``) plus ``floorStreamBytes`` when
    /// that budget runs the streamed `.floor` rung, so a streamed turn reads
    /// its dense weights ahead and its head in windows (owner's decision,
    /// 2026-12-06). Clean-mapped containers (where `census.cleanMapping` maps
    /// dense and head weights) already run `.layerDenseAndHead` at `minimum`
    /// without head-window or dense read-ahead buffers, so their Floor preset
    /// stays at `minimum`. Where the streamed sum exceeds the device's
    /// ceiling, returns `minimum`.
    public func floorPreset(positions: Int) -> UInt64 {
        let minimum = floorMinimum(positions: positions)
        guard
            withoutNativePass.choice(
                budgetBytes: minimum,
                positions: positions + Self.floorTurnAllowanceTokens
            )?.rung == .floor
        else {
            return minimum
        }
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
            rung: rung, census: census, config: config, policy: withoutNativePass.policy,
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

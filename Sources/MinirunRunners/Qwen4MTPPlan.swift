import Foundation
import MinirunKit
import ModelAdapters

/// What drafting with the MTP head adds to a Qwen4 plan, term by term, and
/// the depth the plan drafts to (`docs/design/qwen4-mtp.md` section 5).
///
/// ## Priced after the plan, never instead of it
///
/// The plan of a turn (``Qwen4DialLadder/choice(budgetBytes:positions:blockTokens:holdsExperts:previousHeldExpertsPerLayer:)``)
/// is the plan without MTP, so the rung a budget buys, every refusal and the
/// longest conversation a budget holds are what they are without it. MTP
/// takes only what that plan leaves of the budget: the deepest depth whose
/// terms fit the remainder, among the depths the evidence says gain at the
/// plan's rung (``Qwen4MTPEvidence``), and depth 0 (off) when none does.
/// Held experts, which also buy from the remainder, are sized after MTP has
/// taken its terms (``Qwen4DialLadder/mtpChoice(_:budgetBytes:positions:blockTokens:holdsExperts:previousHeldExpertsPerLayer:enabled:)``).
public struct Qwen4MTPPlan: Codable, Equatable, Sendable {
    /// Drafts a cycle makes at most; 0 is off.
    public let depth: Int
    /// The head's dense weights, resident: 57,077,376 B for A, less what it
    /// maps clean (``Qwen4ByteCensus/cleanMapping``), which the footprint
    /// does not count.
    public let headDenseBytes: UInt64
    /// The head's KV, value and group-key cache at the plan's context, with
    /// the raw window a trim of `depth - 1` provisional entries reopens, and
    /// what one append holds beside it.
    public let headCacheBytes: UInt64
    /// The raw indexer keys every main QSA cache keeps for a rollback of
    /// `depth` rejected rows.
    public let attentionWindowBytes: UInt64
    /// What a verify pass of `depth + 1` rows holds beyond the plan's own
    /// pass transient, and the rows' float32 logits on the host; with the
    /// native pass, its rows buffers too (``Qwen4NativeDecodeMemory/verifyBytes(config:)``).
    public let verifyTransientBytes: UInt64
    /// Of ``verifyTransientBytes``, the host-side float32 verify logits
    /// (`(depth + 1) * vocabulary * 8 B`), which are CPU memory rather than
    /// permanent Metal GPU working-set residency.
    public let hostLogitsBytes: UInt64
    /// A prefill pass's pre-mixer streams, kept for the head's catch-up.
    public let catchUpStreamsBytes: UInt64
    /// The Gated DeltaNet rows a rollback replays (``Qwen4VerifyStep/replayBytes``).
    public let replayBytes: UInt64
    /// The routed experts the head and the verify pass add: wider pool and
    /// live operand while streaming, one more layer's slab when held, the
    /// head's 256 experts when every expert is resident.
    public let expertBytes: UInt64
    /// Pool slots a streaming run takes with MTP: room for the union of a
    /// verify pass's rows. 0 when the plan's experts are held or resident.
    public let expertPoolSlots: Int
    /// The margin gate each cycle's chain stops by (``Qwen4MTPGate``): the
    /// one the evidence measured this depth with at the plan's rung; nil
    /// drafts every cycle to the depth. It changes no id, only the rows a
    /// verify pass computes, so it prices nothing.
    public let gate: Qwen4MTPGate?
    /// Why the depth is what it is, for the run log.
    public let reason: String

    public var bytes: UInt64 {
        headDenseBytes + headCacheBytes + attentionWindowBytes + verifyTransientBytes
            + catchUpStreamsBytes + replayBytes + expertBytes
    }

    /// CPU-only or prefill-only terms inside ``bytes`` that do not occupy
    /// permanent Metal GPU working-set buffers during steady-state decode:
    /// host-side float32 verify logits (``hostLogitsBytes``) and prefill-only
    /// catch-up streams (``catchUpStreamsBytes``).
    public var nonGPUResidencyBytes: UInt64 {
        hostLogitsBytes + catchUpStreamsBytes
    }

    /// Permanent Metal GPU residency added by this MTP plan beside its base
    /// plan (including `cleanMappedDenseBytes` for clean-mapped MTP dense
    /// weights), excluding CPU-only host logits and prefill-only catch-up
    /// streams.
    public func gpuResidentBytes(cleanMappedDenseBytes: UInt64 = 0) -> UInt64 {
        let dirtyGPU = bytes > nonGPUResidencyBytes ? bytes - nonGPUResidencyBytes : 0
        return dirtyGPU + cleanMappedDenseBytes
    }

    public init(
        depth: Int, headDenseBytes: UInt64, headCacheBytes: UInt64,
        attentionWindowBytes: UInt64, verifyTransientBytes: UInt64,
        hostLogitsBytes: UInt64 = 0, catchUpStreamsBytes: UInt64,
        replayBytes: UInt64, expertBytes: UInt64, expertPoolSlots: Int,
        gate: Qwen4MTPGate?, reason: String
    ) {
        self.depth = depth
        self.headDenseBytes = headDenseBytes
        self.headCacheBytes = headCacheBytes
        self.attentionWindowBytes = attentionWindowBytes
        self.verifyTransientBytes = verifyTransientBytes
        self.hostLogitsBytes = hostLogitsBytes
        self.catchUpStreamsBytes = catchUpStreamsBytes
        self.replayBytes = replayBytes
        self.expertBytes = expertBytes
        self.expertPoolSlots = expertPoolSlots
        self.gate = gate
        self.reason = reason
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        depth = try container.decode(Int.self, forKey: .depth)
        headDenseBytes = try container.decode(UInt64.self, forKey: .headDenseBytes)
        headCacheBytes = try container.decode(UInt64.self, forKey: .headCacheBytes)
        attentionWindowBytes = try container.decode(UInt64.self, forKey: .attentionWindowBytes)
        verifyTransientBytes = try container.decode(UInt64.self, forKey: .verifyTransientBytes)
        hostLogitsBytes = try container.decodeIfPresent(UInt64.self, forKey: .hostLogitsBytes) ?? 0
        catchUpStreamsBytes = try container.decode(UInt64.self, forKey: .catchUpStreamsBytes)
        replayBytes = try container.decode(UInt64.self, forKey: .replayBytes)
        expertBytes = try container.decode(UInt64.self, forKey: .expertBytes)
        expertPoolSlots = try container.decode(Int.self, forKey: .expertPoolSlots)
        gate = try container.decodeIfPresent(Qwen4MTPGate.self, forKey: .gate)
        reason = try container.decode(String.self, forKey: .reason)
    }

    /// Off, with nothing priced.
    public static func off(_ reason: String) -> Qwen4MTPPlan {
        Qwen4MTPPlan(
            depth: 0, headDenseBytes: 0, headCacheBytes: 0, attentionWindowBytes: 0,
            verifyTransientBytes: 0, hostLogitsBytes: 0, catchUpStreamsBytes: 0,
            replayBytes: 0, expertBytes: 0, expertPoolSlots: 0, gate: nil, reason: reason)
    }

    /// The deepest depth the runner drafts to.
    public static let maximumDepth = 3
    /// Verify rows a model's states keep room to roll back, whatever a turn
    /// drafts: a conversation may turn MTP on in a later turn.
    public static let verifyRows = maximumDepth + 1

    /// The terms at `depth` beside `plan` (whose held width, pool and pass
    /// they follow), with the chains stopped by `gate`.
    public static func terms(
        depth: Int, plan: Qwen4MemoryPlan, census: Qwen4ByteCensus, config: Qwen4Config,
        gate: Qwen4MTPGate? = nil, reason: String = ""
    ) -> Qwen4MTPPlan {
        guard depth > 0 else { return .off(reason) }
        let rows = depth + 1
        let e = UInt64(plan.policy.activationBytes)
        let positions = plan.contextPositions
        let k = UInt64(config.expertsPerToken)
        var headCache: UInt64 = 0
        var window: UInt64 = 0
        if let geometry = try? Qwen4SparseAttentionGeometry(
            hiddenSize: config.hiddenSize, heads: config.attentionHeadCount,
            keyValueHeads: config.keyValueHeadCount, headDimension: config.attentionHeadDimension,
            rotaryDimension: config.rotaryDimension, ropeTheta: config.ropeTheta,
            indexerHeads: config.indexerHeadCount, indexerHeadDimension: config.indexerHeadDimension,
            indexerBudget: config.indexerBudget, compressRatio: config.indexerCompressRatio,
            normEpsilon: config.rmsNormEpsilon, normConvention: .offsetOne, tieRule: .lowerGroupIndex)
        {
            let kvQuantMode = plan.policy.resolvedKVQuantMode
            headCache =
                UInt64(
                    Qwen4SparseAttentionCache.bytes(
                        geometry: geometry, length: positions, rollbackWindow: depth,
                        elementBytes: Int(e), quantMode: kvQuantMode))
                + UInt64(
                    Qwen4SparseAttentionCache.appendTransientBytes(
                        geometry: geometry, positions: plan.passTokens, rollbackWindow: depth,
                        elementBytes: Int(e), quantMode: kvQuantMode))
            let qsa = UInt64(config.layerPlan(includingMTP: false).sparseAttentionLayerCount)
            window =
                qsa * UInt64(Swift.max(0, verifyRows - 1 - plan.policy.rollbackWindow))
                * UInt64(geometry.indexerHeadDimension) * e
        }
        let verify = Qwen4PassTransient(
            config: config, tokens: rows, context: positions, activationBytes: Int(e),
            expertsResident: plan.pinnedExpertBytes > 0,
            kvQuantMode: plan.policy.resolvedKVQuantMode)
        let vocabulary = UInt64(config.vocabularySize)
        // A plan with the native pass verifies and drafts through it: the
        // pass's verify rows buffers and the native MTP runner's buffers.
        let nativeRows = plan.nativeDecodeBytes == nil ? 0 : UInt64(Qwen4NativeDecodeMemory.verifyBytes(config: config))
        let nativeMTP = plan.nativeDecodeBytes == nil ? 0 : UInt64(Qwen4NativeDecodeMemory.mtpBytes(config: config))
        let hostLogits = UInt64(rows) * vocabulary * (4 + 4)
        let verifyBytes =
            (verify.totalBytes > plan.passTransient.totalBytes
                ? verify.totalBytes - plan.passTransient.totalBytes : 0)
            + hostLogits + nativeRows + nativeMTP
        let width = UInt64(config.hyperConnectionCount * config.hiddenSize)
        let streams = UInt64(plan.passTokens) * width * e
        // Per Gated DeltaNet layer and row: the convolution input row in the
        // activation dtype, and the query, key and value (float32, value
        // heads) with the two gates.
        let g = config
        let convolutionRow =
            UInt64(2 * g.linearKeyHeadCount * g.linearKeyHeadDimension
                + g.linearValueHeadCount * g.linearValueHeadDimension) * e
        let ruleRow =
            UInt64(
                3 * g.linearValueHeadCount
                    * Swift.max(g.linearKeyHeadDimension, g.linearValueHeadDimension) * 4
                    + 2 * g.linearValueHeadCount * 4)
        let gdn = UInt64(config.layerPlan(includingMTP: false).gatedDeltaNetLayerCount)
        let replay = gdn * UInt64(rows) * (convolutionRow + ruleRow)
        var experts: UInt64 = 0
        var slots = 0
        if plan.pinnedExpertBytes > 0 {
            experts = census.mtpExpertBytes
        } else if plan.heldExpertsPerLayer > 0 {
            experts = census.heldMTPExpertLayerBytes(width: plan.heldExpertsPerLayer)
        } else {
            slots = Swift.max(plan.expertPoolSlots, 3 * Int(k) * rows)
            let widestTile = Swift.max(
                census.largestExpertTileBytes, census.resolvedMTPLargestExpertTileBytes)
            let widestExpert = Swift.max(census.expertBytes, census.resolvedMTPSingleExpertBytes)
            let widenedPoolBytes = UInt64(slots) * widestTile
            let extraPoolBytes =
                widenedPoolBytes > plan.expertPoolBytes
                ? widenedPoolBytes - plan.expertPoolBytes : 0
            let widenedOperandBytes = UInt64(rows) * k * widestExpert
            let extraOperandBytes =
                widenedOperandBytes > plan.liveGatherOperandBytes
                ? widenedOperandBytes - plan.liveGatherOperandBytes : 0
            experts = extraPoolBytes + extraOperandBytes
        }
        return Qwen4MTPPlan(
            depth: depth,
            headDenseBytes: census.mtpDenseBytes - census.cleanMapping.mtpDenseBytes,
            headCacheBytes: headCache,
            attentionWindowBytes: window, verifyTransientBytes: verifyBytes,
            hostLogitsBytes: hostLogits,
            catchUpStreamsBytes: streams, replayBytes: replay, expertBytes: experts,
            expertPoolSlots: slots, gate: gate, reason: reason)
    }

    /// The plan for a turn whose plan without MTP is `plan`, at `budgetBytes`:
    /// the deepest of the depths the evidence says gain at the plan's rung
    /// whose terms fit what the plan leaves of the budget and of the
    /// device's residency ceiling; off when MTP is not enabled, the container
    /// carries no head, or nothing fits.
    public static func choice(
        for plan: Qwen4MemoryPlan, census: Qwen4ByteCensus, config: Qwen4Config,
        budgetBytes: UInt64, enabled: Bool, evidence: Qwen4MTPEvidence = .measured
    ) -> Qwen4MTPPlan {
        guard enabled else { return .off("off by the setting") }
        guard census.mtpDenseBytes > 0, census.mtpExpertBytes > 0 else {
            return .off("the container carries no MTP head")
        }
        let depths = evidence.gainingDepths(rung: plan.rung)
        guard !depths.isEmpty else {
            return .off("no depth gains at \(plan.rung.rawValue) by the measurements")
        }
        if plan.heldExpertsPerLayer > 0 {
            let widestHeldArray = Swift.max(
                census.largestHeldArrayBytes(width: plan.heldExpertsPerLayer),
                census.largestHeldMTPArrayBytes(width: plan.heldExpertsPerLayer))
            guard widestHeldArray <= plan.maximumBufferBytes else {
                return .off(
                    "MTP held slab array (\(widestHeldArray) B) exceeds one Metal buffer "
                        + "(\(plan.maximumBufferBytes) B)")
            }
        }
        guard plan.requiredBytes <= budgetBytes else { return .off("the plan fills the budget") }
        let budgetRemainder = budgetBytes - plan.requiredBytes
        let residency = plan.policy.resolvedResidencyCeilingBytes
        let baseGPU = plan.gpuResidentBytes
        guard baseGPU <= residency else { return .off("the plan fills the GPU residency ceiling") }
        let gpuRemainder = residency - baseGPU
        for depth in depths {
            let terms = terms(
                depth: depth, plan: plan, census: census, config: config,
                gate: evidence.gate(rung: plan.rung, depth: depth),
                reason: "depth \(depth), the best the measurements give at \(plan.rung.rawValue) "
                    + "that the budget holds")
            let mtpGPU = terms.gpuResidentBytes(cleanMappedDenseBytes: census.cleanMapping.mtpDenseBytes)
            if terms.bytes <= budgetRemainder && mtpGPU <= gpuRemainder { return terms }
        }
        let shallowest = terms(depth: depths.last!, plan: plan, census: census, config: config)
        let shallowestGPU = shallowest.gpuResidentBytes(
            cleanMappedDenseBytes: census.cleanMapping.mtpDenseBytes)
        if shallowest.bytes > budgetRemainder {
            return .off(
                "depth \(depths.last!) needs \(shallowest.bytes) B; the plan leaves \(budgetRemainder) B")
        }
        return .off(
            "depth \(depths.last!) needs \(shallowestGPU) B on GPU; the plan leaves \(gpuRemainder) B")
    }
}

/// The measurements a depth is chosen from: per rung, the expected emitted
/// ids per second at each depth relative to the decode loop, from the
/// measured verify cost `V(K) / V(1)` on the M1 Max and the acceptance the
/// study measured with the product's quantisation
/// (`docs/experiments/2026-12-07-qwen4-mtp/README.md`, `speedup.py`).
///
/// A depth is offered at a rung only where its expected gain is at least
/// ``minimumGain``; the depths are tried deepest gain first. The figures are
/// data, not a device's constant: a new measurement replaces them.
public struct Qwen4MTPEvidence: Codable, Equatable, Sendable {
    /// `[rung][depth - 1]`: expected speed relative to MTP off.
    public var expectedGain: [String: [Double]]
    public var minimumGain: Double
    /// `[rung][depth - 1]`: the margin gate the gain at that depth was
    /// measured with, which the plan then drafts with; a rung or depth
    /// without one drafts every cycle to the depth.
    public var gates: [String: [Qwen4MTPGate?]]

    public init(
        expectedGain: [String: [Double]], minimumGain: Double = 1.05,
        gates: [String: [Qwen4MTPGate?]] = [:]
    ) {
        self.expectedGain = expectedGain
        self.minimumGain = minimumGain
        self.gates = gates
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        expectedGain = try container.decode([String: [Double]].self, forKey: .expectedGain)
        minimumGain = try container.decode(Double.self, forKey: .minimumGain)
        gates = try container.decodeIfPresent([String: [Qwen4MTPGate?]].self, forKey: .gates) ?? [:]
    }

    /// The gate the evidence measured `depth` with at `rung`; nil for none.
    public func gate(rung: Qwen4MemoryRung, depth: Int) -> Qwen4MTPGate? {
        guard depth >= 1, let gates = gates[rung.rawValue], depth <= gates.count else { return nil }
        return gates[depth - 1]
    }

    /// The depths that gain at `rung`, the best first.
    public func gainingDepths(rung: Qwen4MemoryRung) -> [Int] {
        guard let gains = expectedGain[rung.rawValue] else { return [] }
        return gains.enumerated()
            .filter { $0.element >= minimumGain && $0.offset < Qwen4MTPPlan.maximumDepth }
            .sorted { $0.element > $1.element }
            .map { $0.offset + 1 }
    }

    /// The 2026-12-07 measurement on the M1 Max (`speedup.py`, the study's
    /// acceptance with thinking off): at "dense and head" depth 1 gains 1.16,
    /// depth 2 1.09, depth 3 loses; at the floor, where every draft step
    /// reads the streamed head again, depth 1 gains 1.16 and depth 2 1.04.
    /// "Layer dense" streams the head as the floor does and takes its
    /// figures; "everything" was not measured (no whole-model load on the
    /// runner) and takes "dense and head"'s, whose decode step it shares but
    /// for the expert reads.
    public static let measured = Qwen4MTPEvidence(expectedGain: [
        Qwen4MemoryRung.floor.rawValue: [1.16, 1.04, 0.87],
        Qwen4MemoryRung.layerDense.rawValue: [1.16, 1.04, 0.87],
        Qwen4MemoryRung.layerDenseAndHead.rawValue: [1.16, 1.09, 0.94],
        Qwen4MemoryRung.everything.rawValue: [1.16, 1.09, 0.94],
    ])

    /// The evidence for the MTP head a container carries, by the commit of
    /// artifact A it repacks, and for a turn that thinks or does not: each
    /// head drafts at the depths its own acceptance gains at, and thinking
    /// text is drafted far better. A container of any other source (a
    /// fixture, or B, which carries no head) takes ``measured``.
    public static func forHead(sourceRevision: String, thinking: Bool = false) -> Qwen4MTPEvidence {
        guard let head = byHead[sourceRevision] else { return .measured }
        return thinking ? head.thinking : head.direct
    }

    static let byHead: [String: (direct: Qwen4MTPEvidence, thinking: Qwen4MTPEvidence)] = [
        // A at `1818a053`, the first head: ``measured``; with thinking on,
        // the same 2026-12-07 costs and the study's thinking-on acceptance.
        "1818a053e7a73515b84be7661dd628c4db7e375f": (
            direct: .measured,
            thinking: Qwen4MTPEvidence(expectedGain: [
                Qwen4MemoryRung.floor.rawValue: [1.29, 1.27, 1.11],
                Qwen4MemoryRung.layerDense.rawValue: [1.29, 1.27, 1.11],
                Qwen4MemoryRung.layerDenseAndHead.rawValue: [1.28, 1.34, 1.20],
                Qwen4MemoryRung.everything.rawValue: [1.28, 1.34, 1.20],
            ])
        ),
        // A at `b2ba2a33`, Qwen's head of 2026-12-07: the M1 Max arms on its
        // container (`docs/experiments/2026-12-07-qwen4-mtp-1207/`), verify
        // and draft seconds per depth at both rungs, with this head's
        // acceptance over the study's 11 prompts; thinking on, depth 2 leads.
        // Thinking off at "dense and head" (and "everything", which takes its
        // figures), measured again on 2026-12-12 at 18 held experts a layer
        // over 12 prompts (M1 Max run 48964288094,
        // `docs/experiments/2026-12-12-qwen4-mtp-default/`): depth 3 with the
        // `calibrated` gate 1.82 and depth 1 1.40, geometric means of the
        // decode loop's speed; depth 2 keeps its 2026-12-07 figure, which that
        // run did not measure.
        "b2ba2a33a33b9885ec2795ad418bcf54735499d1": (
            direct: Qwen4MTPEvidence(
                expectedGain: [
                    Qwen4MemoryRung.floor.rawValue: [1.13, 1.06, 0.94],
                    Qwen4MemoryRung.layerDense.rawValue: [1.13, 1.06, 0.94],
                    Qwen4MemoryRung.layerDenseAndHead.rawValue: [1.40, 1.25, 1.82],
                    Qwen4MemoryRung.everything.rawValue: [1.40, 1.25, 1.82],
                ],
                gates: [
                    Qwen4MemoryRung.layerDenseAndHead.rawValue: [nil, nil, .calibrated],
                    Qwen4MemoryRung.everything.rawValue: [nil, nil, .calibrated],
                ]),
            thinking: Qwen4MTPEvidence(expectedGain: [
                Qwen4MemoryRung.floor.rawValue: [1.27, 1.36, 1.34],
                Qwen4MemoryRung.layerDense.rawValue: [1.27, 1.36, 1.34],
                Qwen4MemoryRung.layerDenseAndHead.rawValue: [1.45, 1.61, 1.60],
                Qwen4MemoryRung.everything.rawValue: [1.45, 1.61, 1.60],
            ])
        ),
        // oQ3e at `1aec04a4`: measured on M1 Max 64 GB (single-run N = 1
        // 2026-12-30 parity and speed runs: 52708682382, 52708706867,
        // 52710219166, 52710626886): direct depth 3 with the `calibrated` gate
        // reached 1.44x (held=16) to 2.01x-2.14x (held=103/145, 86.7% accept)
        // on code and 1.13x on standing (held=16), a 2-prompt geometric mean
        // of 1.57x at dense-and-head. Thinking-on depth 3 has not yet been
        // measured on oQ3e-mtp, so `thinking` keeps `b2ba2a33`'s conservative
        // ungated depth-2 table (`[1.45, 1.61, 1.60]`, `gates: [:]`).
        "1aec04a401ea582d5d6cd50a91e8b4acfe51516e": (
            direct: Qwen4MTPEvidence(
                expectedGain: [
                    Qwen4MemoryRung.floor.rawValue: [1.13, 1.06, 0.94],
                    Qwen4MemoryRung.layerDense.rawValue: [1.13, 1.06, 0.94],
                    Qwen4MemoryRung.layerDenseAndHead.rawValue: [1.40, 1.25, 1.57],
                    Qwen4MemoryRung.everything.rawValue: [1.40, 1.25, 1.57],
                ],
                gates: [
                    Qwen4MemoryRung.layerDenseAndHead.rawValue: [nil, nil, .calibrated],
                    Qwen4MemoryRung.everything.rawValue: [nil, nil, .calibrated],
                ]),
            thinking: Qwen4MTPEvidence(expectedGain: [
                Qwen4MemoryRung.floor.rawValue: [1.27, 1.36, 1.34],
                Qwen4MemoryRung.layerDense.rawValue: [1.27, 1.36, 1.34],
                Qwen4MemoryRung.layerDenseAndHead.rawValue: [1.45, 1.61, 1.60],
                Qwen4MemoryRung.everything.rawValue: [1.45, 1.61, 1.60],
            ])
        ),
    ]
}

/// The setting that drafts with Qwen4's MTP head, read at the start of each
/// turn where no chat states its own: a runner made with its defaults (the
/// command line, the suites). The App's chats keep their own (Draft ahead in
/// Chat Settings); the App's Development page held this switch before them,
/// and a chat stored then takes the value it stands at.
public enum Qwen4MTPSetting {
    public static let defaultsKey = "minirun.development.qwen4MTP"
    /// The row's label.
    public static let label = "Draft ahead with Qwen4's MTP head"
    /// On by default: the plan still drafts only at rungs where the
    /// measurements show a gain (``Qwen4MTPEvidence``).
    public static let defaultValue = true

    public static func isEnabled(in defaults: UserDefaults = .standard) -> Bool {
        guard defaults.object(forKey: defaultsKey) != nil else { return defaultValue }
        return defaults.bool(forKey: defaultsKey)
    }
}

import Foundation
import MinirunKit
import ModelAdapters
import StorageCore

/// A saturating `UInt64` sum, spelled here because the byte arithmetic below
/// must refuse rather than trap: a nonsensical configuration is a run this
/// refuses to accept, not a crash.
struct PlanningUInt64Sum {
    private(set) var value: UInt64 = 0
    private(set) var didOverflow = false

    mutating func add(_ increment: UInt64) {
        let next = value.addingReportingOverflow(increment)
        value = next.overflow ? .max : next.partialValue
        didOverflow = didOverflow || next.overflow
    }
}

/// Product memory policy for the bounded DeepSeek V4.1 chat runtime.
///
/// The shape is V4's — a measured transient envelope, plus every exactly
/// derivable term added again rather than hidden inside it, plus explicit
/// headroom, and an identity that must partition the declared ceiling — because
/// the thing that policy protects against is the same: a future compatible
/// artifact with larger state or pool geometry must raise the floor *before*
/// acceptance rather than discover it during a chat.
///
/// What differs from V4 is every number, and one term.
public struct DeepSeekV41ProductMemoryPlan: Codable, Equatable, Sendable {
    public let declaredBudgetBytes: UInt64
    public let transientExecutionBytes: UInt64
    public let retainedStateBytes: UInt64
    public let replacementBlockStateBytes: UInt64
    public let expertPoolBytes: UInt64
    public let mlxCacheBytes: UInt64
    /// Dense block tensors and, when the plan reached the globals rung, the
    /// output head. Zero at the product scale, which pins nothing.
    public let pinnedDeterministicBytes: UInt64
    /// The routed gather's operands, held alive across a pass.
    ///
    /// Zero when the policy folds them into ``transientExecutionBytes`` — which
    /// is what the macOS policy does, because the arm that measured its
    /// envelope was an eleven-token prefill that held every one of them. A
    /// policy that bounds the live set states this term separately, because
    /// then it is *exactly derivable* rather than measured: three projections
    /// times the stacks alive at once times `expertsPerToken` times one
    /// expert's half-tile. Since 2026-12-03 a multi-token pass stacks runs of
    /// the block's experts rather than tokens' routed sets, a run is at most
    /// `expertsPerToken` experts and one run is alive at a time, so one live
    /// "token" prices exactly one run.
    ///
    /// ADR 0015's rule, applied to the one term of a V4.1 prefill that grows
    /// with the prompt.
    public let liveGatherOperandBytes: UInt64
    /// Host buffers the run keeps between reads for its whole life: the
    /// copying pool's spare entries, the copied-stack scratch (or, on a run
    /// that adopts its operands, the spare operand allocations) and the scale
    /// scratch. See `DeepSeekV41HostRetainedMemory`, which states each one and
    /// whose numbers the pool and the scratch hold as caps.
    ///
    /// Zero in a record written before 2026-12-04, when these buffers were
    /// allocated and freed inside each read and so sat inside the measured
    /// transient envelope.
    public let retainedHostBytes: UInt64
    /// What a pass allocates in proportion to the context and frees before
    /// the next: the index scorer's intermediates over every compressed key,
    /// its host score rows, and a session snapshot's payload past the
    /// transient envelope. See
    /// ``DeepSeekV41ProductMemoryBudget/contextTransientBytes(config:positions:transientExecutionBytes:)``.
    ///
    /// Zero in a record written before 2026-12-05, when the decode pass also
    /// joined the whole compressed cache on every block and nothing priced
    /// either.
    public let contextTransientBytes: UInt64
    /// The longest pass the first block is prefilled in: the block itself
    /// when the budget holds it in one pass, shorter when it does not, never
    /// longer than the policy's ``DeepSeekV41ProductMemoryBudget/Policy/maximumPassTokens``.
    /// The plan takes the longest that fits
    /// (``DeepSeekV41ProductMemoryBudget/plan(declaredBudgetBytes:config:promptTokenCount:maximumNewTokens:expertPoolBytes:mlxCacheBytes:pinnedDeterministicBytes:expertTileStrideBytes:retainedHostBytes:policy:gatherStacksOperands:firstBlockTokenCount:prefillPassTokens:)``).
    ///
    /// Zero in a record written before 2026-12-05, when every first block
    /// went in one pass of at most the policy's first-block limit.
    public let prefillPassTokens: Int
    /// What a pass of ``prefillPassTokens`` over the first block holds beyond
    /// the pass the transient envelope was stated for
    /// (``DeepSeekV41ProductMemoryBudget/prefillPassTransientBytes(config:passTokens:blockTokens:policy:)``).
    /// Zero for a block no longer than that pass; zero in an older record.
    public let prefillPassTransientBytes: UInt64
    public let productFloorPaddingBytes: UInt64
    public let requiredBudgetBytes: UInt64
    public let headroomBytes: UInt64
    /// The next streamed block's dense tensors, read while the current block
    /// computes: one block's widest dense read, or zero when the plan does not
    /// hold it (``denseReadAheadDepth``).
    ///
    /// A **contained** term, like the scale expansion inside the dense read:
    /// it is taken out of ``transientExecutionBytes``, and only from the part
    /// of it no run has measured. The plan holds it when the envelope minus it
    /// still covers the policy's
    /// ``DeepSeekV41ProductMemoryBudget/Policy/measuredTransientBytes``; a
    /// budget whose envelope cannot runs without read-ahead, never refused for
    /// it. The partition is unchanged by it, so no budget's admission moves.
    ///
    /// Zero in a record written before 2026-12-05.
    public let denseReadAheadBytes: UInt64

    /// Blocks read ahead: 1 when the plan holds the term, 0 when it does not.
    public var denseReadAheadDepth: Int { denseReadAheadBytes > 0 ? 1 : 0 }

    public var isAdmitted: Bool { declaredBudgetBytes >= requiredBudgetBytes }

    /// Accepted plans partition the stated ceiling exactly.
    public var accountsForDeclaredBudget: Bool {
        guard isAdmitted else { return false }
        var total: UInt64 = 0
        for value in [
            transientExecutionBytes, retainedStateBytes, replacementBlockStateBytes,
            expertPoolBytes, mlxCacheBytes, pinnedDeterministicBytes,
            liveGatherOperandBytes, retainedHostBytes, contextTransientBytes,
            prefillPassTransientBytes, productFloorPaddingBytes, headroomBytes,
        ] {
            let next = total.addingReportingOverflow(value)
            guard !next.overflow else { return false }
            total = next.partialValue
        }
        return total == declaredBudgetBytes
    }

    /// Records written before the gather term existed decode with it at zero,
    /// which is what a macOS plan writes anyway, and the same for the retained
    /// host term. Spelled out rather than synthesized so a run record
    /// published by an earlier revision stays readable by the gate that
    /// compares against it.
    private enum CodingKeys: String, CodingKey {
        case declaredBudgetBytes, transientExecutionBytes, retainedStateBytes
        case replacementBlockStateBytes, expertPoolBytes, mlxCacheBytes
        case pinnedDeterministicBytes, liveGatherOperandBytes, retainedHostBytes
        case contextTransientBytes, prefillPassTokens, prefillPassTransientBytes
        case productFloorPaddingBytes, requiredBudgetBytes, headroomBytes
        case denseReadAheadBytes
    }

    public init(
        declaredBudgetBytes: UInt64, transientExecutionBytes: UInt64,
        retainedStateBytes: UInt64, replacementBlockStateBytes: UInt64,
        expertPoolBytes: UInt64, mlxCacheBytes: UInt64,
        pinnedDeterministicBytes: UInt64, liveGatherOperandBytes: UInt64,
        retainedHostBytes: UInt64 = 0,
        contextTransientBytes: UInt64 = 0,
        prefillPassTokens: Int = 0,
        prefillPassTransientBytes: UInt64 = 0,
        productFloorPaddingBytes: UInt64, requiredBudgetBytes: UInt64,
        headroomBytes: UInt64,
        denseReadAheadBytes: UInt64 = 0
    ) {
        self.denseReadAheadBytes = denseReadAheadBytes
        self.retainedHostBytes = retainedHostBytes
        self.contextTransientBytes = contextTransientBytes
        self.prefillPassTokens = prefillPassTokens
        self.prefillPassTransientBytes = prefillPassTransientBytes
        self.declaredBudgetBytes = declaredBudgetBytes
        self.transientExecutionBytes = transientExecutionBytes
        self.retainedStateBytes = retainedStateBytes
        self.replacementBlockStateBytes = replacementBlockStateBytes
        self.expertPoolBytes = expertPoolBytes
        self.mlxCacheBytes = mlxCacheBytes
        self.pinnedDeterministicBytes = pinnedDeterministicBytes
        self.liveGatherOperandBytes = liveGatherOperandBytes
        self.productFloorPaddingBytes = productFloorPaddingBytes
        self.requiredBudgetBytes = requiredBudgetBytes
        self.headroomBytes = headroomBytes
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        declaredBudgetBytes = try container.decode(UInt64.self, forKey: .declaredBudgetBytes)
        transientExecutionBytes = try container.decode(
            UInt64.self, forKey: .transientExecutionBytes)
        retainedStateBytes = try container.decode(UInt64.self, forKey: .retainedStateBytes)
        replacementBlockStateBytes = try container.decode(
            UInt64.self, forKey: .replacementBlockStateBytes)
        expertPoolBytes = try container.decode(UInt64.self, forKey: .expertPoolBytes)
        mlxCacheBytes = try container.decode(UInt64.self, forKey: .mlxCacheBytes)
        pinnedDeterministicBytes = try container.decode(
            UInt64.self, forKey: .pinnedDeterministicBytes)
        liveGatherOperandBytes =
            try container.decodeIfPresent(UInt64.self, forKey: .liveGatherOperandBytes) ?? 0
        retainedHostBytes =
            try container.decodeIfPresent(UInt64.self, forKey: .retainedHostBytes) ?? 0
        contextTransientBytes =
            try container.decodeIfPresent(UInt64.self, forKey: .contextTransientBytes) ?? 0
        prefillPassTokens =
            try container.decodeIfPresent(Int.self, forKey: .prefillPassTokens) ?? 0
        prefillPassTransientBytes =
            try container.decodeIfPresent(UInt64.self, forKey: .prefillPassTransientBytes) ?? 0
        productFloorPaddingBytes = try container.decode(
            UInt64.self, forKey: .productFloorPaddingBytes)
        requiredBudgetBytes = try container.decode(UInt64.self, forKey: .requiredBudgetBytes)
        headroomBytes = try container.decode(UInt64.self, forKey: .headroomBytes)
        denseReadAheadBytes =
            try container.decodeIfPresent(UInt64.self, forKey: .denseReadAheadBytes) ?? 0
    }
}

public enum DeepSeekV41ProductMemoryBudget {

    // MARK: - Platform policy

    /// A platform product boundary, kept as a value.
    ///
    /// K3's ``K3ProductMemoryBudget/Policy`` for V4.1, for the same two reasons
    /// it exists there: a boundary is a contract rather than a device-RAM
    /// heuristic, and keeping the policies as values lets the macOS suite
    /// verify the iPhone one without pretending it ran on an iPhone.
    ///
    /// What a V4.1 policy carries that K3's does not is a pair of decisions
    /// about the routed gather's operands, and they are **two** decisions:
    ///
    /// - ``boundsLiveOperands`` is about the *execution* — whether a token's
    ///   contribution is evaluated before the next token's operands are built;
    /// - ``liveGatherOperandTokens`` is about the *pricing* — whether the plan
    ///   adds the term explicitly or the measured envelope already contains it.
    ///
    /// The macOS policy bounds the execution and does **not** price the term,
    /// because its envelope was measured on an arm that held every operand of
    /// an eleven-token prefill; pricing it again would raise a floor that is
    /// already, after this change, a generous upper bound. The iPhone policy
    /// does both, because its envelope is stated bottom-up from measured terms
    /// and contains none of it.
    public struct Policy: Sendable, Equatable {
        /// What it is called in a record.
        public let name: String
        /// The stated envelope, measured on an arm and written down (ADR 0015).
        public let transientExecutionBytes: UInt64
        /// The transient envelope of a run that **pins**, which is the only
        /// kind of run the memory dial's ladder is ever consulted about.
        ///
        /// It is a policy term and not a dial constant because the dial's floor
        /// is a claim about *this platform's* run: a ladder priced with another
        /// platform's envelope offers rungs this device cannot hold, and a rung
        /// a phone cannot hold is the shape of the bug this field exists to
        /// stop. ``DeepSeekV41MemoryDialInputs/floor(pricing:policy:)`` reads
        /// it, and every screen reaches the ladder through that function.
        public let pinnedTransientExecutionBytes: UInt64
        /// What each pinned block adds to a pinning run's transient, beyond
        /// its own residency; zero where ``pinnedTransientExecutionBytes``
        /// alone prices every rung.
        ///
        /// A run that pins `n` blocks is priced with
        /// ``pinnedTransientBytes(pinnedBlocks:)``,
        /// `pinnedTransientExecutionBytes + n x pinnedTransientBytesPerBlock`.
        /// The dial charges the term to each block it holds
        /// (``WorkingSetFloor/transientBytesPerPinnedLayer``), so a rung that
        /// holds one block is not priced as if it held forty.
        public let pinnedTransientBytesPerBlock: UInt64
        public let minimumBudgetBytes: UInt64
        /// The conversation the floor is priced to hold: a prompt of this many
        /// ids and a reply of ``floorNewTokens``. Not a ceiling. A run is held
        /// to its own plan at its own budget
        /// (``DeepSeekV41ProductMemoryBudget/maximumContextPositions(declaredBudgetBytes:config:expertPoolBytes:mlxCacheBytes:pinnedDeterministicBytes:expertTileStrideBytes:retainedHostBytes:policy:gatherStacksOperands:)``),
        /// and every admitted budget holds at least this conversation, because
        /// the floor and the dial's pinning floor are priced at it.
        public let floorPromptTokens: Int
        public let floorNewTokens: Int
        /// The prefill pass the transient envelope holds: a pass of at most
        /// this many ids, at a context of at most as many, needs nothing
        /// beyond ``transientExecutionBytes``. A longer pass, or a later pass
        /// of a longer first block, adds what ``DeepSeekV41PassTransient``
        /// states beyond this pass's own figure
        /// (``DeepSeekV41ProductMemoryBudget/prefillPassTransientBytes(config:passTokens:blockTokens:policy:)``).
        ///
        /// Not a limit. Until 2026-12-05 it was one, `maximumFirstBlockTokens`:
        /// a first message longer than it was refused on every device, because
        /// a pass's transient grows with its length and nothing priced it.
        /// The Mac's 768 is measured: the 759-id first turn added
        /// 2,078,081,720 B above entry at the floor, inside the envelope
        /// (`2026-12-03-v41-expert-major-prefill.md`). The iPhone's 512 is
        /// the prefill its bottom-up envelope was stated for.
        public let envelopePassTokens: Int
        /// The longest prefill pass this policy runs at any budget, or nil
        /// when the budget alone decides. A first block longer than the pass
        /// the plan takes is prefilled in several passes over the same state;
        /// a block of any length is accepted when its plan is admitted.
        public let maximumPassTokens: Int?
        /// Whether the routed gather and the output head's row windows are
        /// evaluated as they are built, so that at most
        /// ``liveGatherOperandTokens`` tokens' operands and one head window are
        /// alive at once.
        public let boundsLiveOperands: Bool
        /// How many tokens' gather operands the policy prices separately, or
        /// `nil` when the measured envelope already contains them.
        ///
        /// `nil` is not "no operands": it is "the arm that measured
        /// ``transientExecutionBytes`` held the whole prompt's, so pricing them
        /// again would count them twice".
        public let liveGatherOperandTokens: Int?
        public let expertReadAhead: Int
        public let expertPoolSlots: Int
        public let headWindowRows: Int
        /// The most a run may cross its declared budget before the refusal
        /// fires — the largest single allocation between two budget checks.
        public let budgetOvershootAllowanceBytes: UInt64
        public let isExperimental: Bool
        /// Slots in each of the three projections of a slab pool at this
        /// policy's floor, for a run that asks for one (`expertSlabPool`). The
        /// copying pool's ``expertPoolSlots`` does not apply to it: a slab slot
        /// is leased by a live operand until its gathers are evaluated, so a
        /// slab needs one routed set a projection plus whatever it keeps for
        /// read-ahead and reuse. See ``slabExpertPoolBytes(slotsPerProjection:packedBytes:scaleBytes:)``
        /// for what it costs and why both floors still hold it.
        public let expertSlabSlotsPerProjection: Int
        /// The widths a run that states none may get, narrowest first: this
        /// policy's floor width and the wider rungs above it. See
        /// ``budgetExpertSlabSlotsPerProjection(declaredBudgetBytes:config:mlxCacheBytes:slabBytes:retainedHostBytes:policy:)``.
        public let expertSlabSlotLadder: [Int]
        /// Spare entry buffers the copying pool keeps between reads, at every
        /// budget this policy admits. Each is one expert's half of a pair tile,
        /// 6,266,880 B at the published geometry, priced in the plan's
        /// ``DeepSeekV41ProductMemoryPlan/retainedHostBytes``.
        ///
        /// Five on the Mac: one for each read that can be in flight at the
        /// default queue depth of four, so no steady-state read allocates.
        /// The Mac floor is 3.41 GB so that five fit at its floor conversation
        /// (3,409,595,746 B since 2026-12-05). One on the iPhone, the most its
        /// 1.9 GB floor holds: two would need 1,901,521,122 B.
        public let expertSpareEntryBuffers: Int
        /// The most a pass of this policy has been **measured** to add, every
        /// term included: the part of ``transientExecutionBytes`` that is
        /// evidence rather than margin. What lies above it may be lent to a
        /// term priced on its own, the dense read-ahead
        /// (``DeepSeekV41ProductMemoryPlan/denseReadAheadBytes``), and nothing
        /// else; the envelope, and with it every floor, is unchanged by it.
        public let measuredTransientBytes: UInt64
        /// The same for a run that pins: the part of
        /// ``pinnedTransientExecutionBytes`` a pinning run has been measured to
        /// use, before the per-block term (which is a fit to measurements and
        /// lends nothing). What lies above it may be lent to the dense
        /// read-ahead of the blocks such a run still streams.
        public let measuredPinnedTransientBytes: UInt64

        /// The pinned transient envelope of a run that holds `pinnedBlocks`
        /// blocks: ``pinnedTransientExecutionBytes`` plus each block's
        /// ``pinnedTransientBytesPerBlock``. Saturating.
        public func pinnedTransientBytes(pinnedBlocks: Int) -> UInt64 {
            let grown = pinnedTransientBytesPerBlock.multipliedReportingOverflow(
                by: UInt64(Swift.max(0, pinnedBlocks)))
            guard !grown.overflow else { return .max }
            let sum = pinnedTransientExecutionBytes.addingReportingOverflow(grown.partialValue)
            return sum.overflow ? .max : sum.partialValue
        }

        public init(
            name: String,
            transientExecutionBytes: UInt64,
            pinnedTransientExecutionBytes: UInt64,
            pinnedTransientBytesPerBlock: UInt64 = 0,
            minimumBudgetBytes: UInt64,
            floorPromptTokens: Int,
            floorNewTokens: Int,
            envelopePassTokens: Int,
            maximumPassTokens: Int? = nil,
            boundsLiveOperands: Bool,
            liveGatherOperandTokens: Int?,
            expertReadAhead: Int,
            expertPoolSlots: Int,
            headWindowRows: Int,
            budgetOvershootAllowanceBytes: UInt64,
            isExperimental: Bool,
            expertSlabSlotsPerProjection: Int = 8,
            widerExpertSlabSlots: [Int] = [12, 20],
            expertSpareEntryBuffers: Int = 5,
            measuredTransientBytes: UInt64? = nil,
            measuredPinnedTransientBytes: UInt64? = nil
        ) {
            precondition(transientExecutionBytes > 0)
            precondition(
                pinnedTransientExecutionBytes >= transientExecutionBytes,
                "a run that pins holds at least what a run that streams holds")
            precondition(minimumBudgetBytes > 0)
            precondition(floorPromptTokens > 0 && floorNewTokens > 0)
            precondition(envelopePassTokens > 0 && (maximumPassTokens ?? 1) > 0)
            precondition(expertReadAhead >= 1 && headWindowRows >= 1)
            precondition(expertPoolSlots >= 3 * expertReadAhead + 1)
            precondition(expertSlabSlotsPerProjection >= expertReadAhead)
            precondition((liveGatherOperandTokens ?? 1) >= 1)
            precondition(expertSpareEntryBuffers >= 0)
            precondition(
                liveGatherOperandTokens == nil || boundsLiveOperands,
                "a policy that prices a bounded live set must bound it")
            self.name = name
            self.transientExecutionBytes = transientExecutionBytes
            self.pinnedTransientExecutionBytes = pinnedTransientExecutionBytes
            self.pinnedTransientBytesPerBlock = pinnedTransientBytesPerBlock
            self.minimumBudgetBytes = minimumBudgetBytes
            self.floorPromptTokens = floorPromptTokens
            self.floorNewTokens = floorNewTokens
            self.envelopePassTokens = envelopePassTokens
            self.maximumPassTokens = maximumPassTokens
            self.boundsLiveOperands = boundsLiveOperands
            self.liveGatherOperandTokens = liveGatherOperandTokens
            self.expertReadAhead = expertReadAhead
            self.expertPoolSlots = expertPoolSlots
            self.headWindowRows = headWindowRows
            self.budgetOvershootAllowanceBytes = budgetOvershootAllowanceBytes
            self.isExperimental = isExperimental
            self.expertSlabSlotsPerProjection = expertSlabSlotsPerProjection
            self.expertSlabSlotLadder =
                [expertSlabSlotsPerProjection]
                + Set(widerExpertSlabSlots.filter { $0 > expertSlabSlotsPerProjection }).sorted()
            self.expertSpareEntryBuffers = expertSpareEntryBuffers
            // A policy that states no measurement lends nothing.
            self.measuredTransientBytes = measuredTransientBytes ?? transientExecutionBytes
            precondition(self.measuredTransientBytes <= transientExecutionBytes)
            self.measuredPinnedTransientBytes =
                measuredPinnedTransientBytes ?? pinnedTransientExecutionBytes
            precondition(self.measuredPinnedTransientBytes <= pinnedTransientExecutionBytes)
        }
    }

    /// The Mac boundary. Every priced number is phase 3's, to the byte.
    ///
    /// `transientExecutionBytes` is still 3.2 GB, the pool is still twenty
    /// slots and the head window is still 4,096 rows, so the terms phase 3
    /// recorded in `docs/experiments/data/2026-09-11-v41-phase3-runner/` are
    /// unchanged: 3,200,000,000 + 5,427,456 + 195,072 + 125,337,600 =
    /// 3,330,960,128, inside what was then a 3,400,000,000 B floor with
    /// 69,039,872 B of padding. The floor is 3,410,000,000 B since 2026-12-04,
    /// for the retained host term; see ``minimumBudgetBytes``.
    ///
    /// What **did** change is `boundsLiveOperands`, and it changes the execution
    /// rather than the arithmetic. The 2026-09-11 term measurements found that
    /// the whole of this arm's 3,082,370,944 B of transient is two lazy
    /// accumulations — 1,204,127,936 B of routed-gather operands over eleven
    /// prompt tokens and 2,010,333,184 B of output-head row windows — and that
    /// both grow with something a product prompt is allowed to make larger. At
    /// this policy's own 768-token prompt limit the gather term alone would be
    /// 86,633,349,120 B, which is not a budget any Mac has. Bounding them is
    /// bit-identical (`DeepSeekV41TransientTermTests`) and leaves 3.2 GB as a
    /// bound the run now comes nowhere near: conservative, not wrong. Making it
    /// *right* needs an arm, and an arm needs the container.
    ///
    /// `pinnedTransientExecutionBytes` is the dial's own term. Before
    /// 2026-12-16 it was 5.2 GB from phase 3's pre-`boundsLiveOperands` stated
    /// arm (5,161,820,992 B). With bounded live operands, the M1 Max 15 GB arms
    /// with all forty blocks and the head pinned measured 3.51–3.73 GB net
    /// transient with the copying pool (`2026-12-05-v41-decode-profile.md`,
    /// runs `49839683858` and `49844049340` at 13.186–13.208 GB peak against
    /// 9.474 GB of named terms) and 3.34–3.65 GB with clean `mmap` + per-layer
    /// SLRU (`2026-12-16-wave4-v41-clean-mapping-credit.md`, runs `49839805810`,
    /// `49843935401`, and `49847631441` with fused kernels off). Recalibrating
    /// to 4.0 GB rounds cleanly above all bounded measurements (plus the
    /// 256 MiB stated pin margin = 4.268 GB total cushion), keeps 400 MB
    /// lendable above ``measuredPinnedTransientBytes`` (3.6 GB) for the 344 MB
    /// dense read-ahead, and lets 15 GB Balanced on internal storage widen
    /// per-layer SLRU from 7 to 9 slots (activating protected SLRU segments).
    ///
    /// The Mac keeps a flat pinned envelope (`pinnedTransientBytesPerBlock == 0`)
    /// rather than iOS's per-block slope (`docs/design/ios-device-limits.md` §2).
    public static let macOSProductPolicy = Policy(
        name: "macOS",
        transientExecutionBytes: 3_200_000_000,
        pinnedTransientExecutionBytes: 4_000_000_000,
        minimumBudgetBytes: 3_410_000_000,
        floorPromptTokens: 768,
        floorNewTokens: 256,
        envelopePassTokens: 768,
        boundsLiveOperands: true,
        liveGatherOperandTokens: nil,
        expertReadAhead: 6,
        expertPoolSlots: 20,
        headWindowRows: 4_096,
        budgetOvershootAllowanceBytes: 192_000_000,
        isExperimental: false,
        // The bounded floor runs since 2026-12-04 added at most 1,034,584,784 B
        // above entry, every term included (MacBook Pro M1 Pro, 32 GB, four
        // arms of `2026-12-04-v41-finiteness-memo-host-dispatch.md`; the M1
        // Max's floor arms of `2026-12-05-v41-decode-profile.md` added
        // 930,628,256 and 980,058,832 B). Rounded up.
        measuredTransientBytes: 1_100_000_000,
        // The M1 Max's 15 GB arm with all forty blocks and the head pinned
        // (`2026-12-05-v41-decode-profile.md`): 4.25 GB above the pinned
        // bytes, about 3.5 GB net of its cache, pool and host buffers.
        measuredPinnedTransientBytes: 3_600_000_000)

    /// The boundary of every device whose system enforces a per-process
    /// limit: every iPhone and iPad (``policy(processLimitBytes:)``).
    ///
    /// ## What it keeps on every such device, and why
    ///
    /// Since 2026-12-05 nothing here is a ceiling on what a larger device may
    /// do: the conversation and the reply are what the declared budget holds,
    /// the budget is bounded by the device's own ceiling, and a device that
    /// reaches the pinning rungs gets them. The terms below stay on every iOS
    /// device because each one protects a process iOS kills with `SIGKILL`
    /// instead of refusing:
    ///
    /// - **the 1.6 GB envelope and its 3.9x margin**, stated bottom-up for
    ///   this platform (the table below). It is a jetsam margin, named as one;
    /// - **the 1,024-row head window**, one of the two terms the envelope is
    ///   built from. A wider window is a larger live set the envelope does not
    ///   contain;
    /// - **prefill passes of at most 512 ids** (``Policy/maximumPassTokens``):
    ///   the envelope is stated for a prefill of that length. A first message
    ///   of any length is accepted when its plan is admitted: a longer one is
    ///   prefilled in several passes, each priced by ``DeepSeekV41PassTransient``
    ///   beyond the envelope's own pass. What the cap keeps is the pass length
    ///   only, because that formula is held to MLX's peak on a Mac and no
    ///   device arm has run a pass longer than 512 ids on iOS, where an
    ///   overshoot is a `SIGKILL`. A device arm that measures one lifts it;
    /// - **the priced live gather operands** (``Policy/liveGatherOperandTokens``);
    /// - **one spare entry buffer**, because the 1.9 GB floor every iOS device
    ///   shares holds one and not two (see below). A spare saves an
    ///   allocation per read; it bounds nothing a user asks for.
    ///
    /// The floor (1.9 GB) and the conversation it is priced at (512 + 64) are
    /// model arithmetic and the smallest budget, not a limit on a larger one.
    ///
    /// ## Where the numbers came from
    ///
    /// Stated after the owner's iPhone 16 Pro was killed by Jetsam twice, in
    /// prefill, at the Mac floor — `vm-pageshortage`, 5,156 MB and 5,044 MB
    /// resident against a 3.4 GB declared budget, on a device that gives one
    /// app about 5 GB.
    ///
    /// Unlike the Mac's, this envelope is built **bottom-up** out of what a
    /// bounded pass holds at its widest moment, because subtracting the two
    /// bounded terms from the Mac arm's measurement leaves nothing to state:
    /// those two terms account for the whole of it.
    ///
    /// | term | bytes | where from |
    /// | --- | ---: | --- |
    /// | widest dense block, expanded (block 14) | 353,595,608 | published census |
    /// | one bounded head window set, 1,024 rows | 52,314,112 | measured |
    /// | **stated envelope** | **1,600,000,000** | 3.9x the two above |
    /// | one token's gather operands | 112,803,840 | priced, exactly |
    /// | bounded state at 512 + 64 positions | 7,976,448 | derived |
    /// | one-block state replacement | 867,072 (540,416 since 2026-12-05) | derived |
    /// | routed-expert pool, 20 slots | 125,337,600 | derived |
    /// | **floor** | **1,900,000,000** | 1,846,117,888 rounded up (1,846,470,882 with the context transient, 2026-12-05) |
    ///
    /// Since 2026-12-04 the plan also prices the host buffers kept between
    /// reads: one spare entry, the stack scratch and the scale scratch,
    /// 48,783,360 B, which made the exact requirement 1,894,901,248 B. Since
    /// 2026-12-05 the main KV grows in blocks and the context transient is
    /// priced: 1,895,254,242 B, leaving 4,745,758 B of the floor. A second
    /// spare would need 1,901,521,122 B, so the phone keeps one and its floor
    /// does not move.
    ///
    /// ### The envelope from the device (2026-12-05)
    ///
    /// The 3.9x margin was stated before any V4.1 run on a phone. The owner's
    /// iPhone 16 Pro has now run one (TestFlight 0.7 build 2026120501 from
    /// main `3ccaa0a2`, the 1017 container, Floor): the run's peak footprint
    /// added 992 MB against a 2.03 GB budget, every term included, with
    /// thermal state nominal and no stop, at 24.7 s a decode pass. So the
    /// 1.6 GB envelope is now read as three parts:
    ///
    /// | part | bytes | what it is |
    /// | --- | ---: | --- |
    /// | measured | 1,000,000,000 | ``Policy/measuredTransientBytes``: the device's 992 MB, every term, rounded up |
    /// | dense read-ahead | up to 600,000,000 | one streamed block's dense tensors read while the block before computes (``DeepSeekV41ProductMemoryPlan/denseReadAheadBytes``); about 344 MB for the published checkpoint's widest block |
    /// | margin | the rest | about 256 MB for the published checkpoint |
    ///
    /// The floor stays 1.9 GB: the read-ahead is taken out of the envelope's
    /// unmeasured part, not added to it. The owner's reasoning: iOS kills on
    /// the process limit (6 GiB on that phone), the Floor budget is far below
    /// it, and inside the budget the sentry stops a run with a reason instead;
    /// a margin no run measured must not block a measured gain. The next
    /// device run with the read-ahead on is the measurement of the new term.
    ///
    /// The read-ahead and the pool are the Mac's deliberately: phase 3 measured
    /// 1.04 s of a 3.02 s expert phase still waiting on storage at a read-ahead
    /// of six, so the pool is not oversized, and its 125 MB is 6.6% of this
    /// floor. The head window is 1,024 rather than 4,096 because bounding makes
    /// the window *the* live set — 52,314,112 B against 167,919,616 B, measured
    /// — where before it was a slice of a table that stayed resident either way.
    ///
    /// **Experimental**: every number above is arithmetic and bench
    /// measurement. None of it is a device arm.
    ///
    /// ## The pinned envelope, per pinned block (2026-12-05)
    ///
    /// Until 2026-12-05 this was the Mac's 5.2 GB, because no device with a
    /// process limit had pinned anything; then a flat 4.0 GB from two pinning
    /// runs. A flat envelope prices a rung that holds one block as if it held
    /// forty, so it is now a base plus a term per pinned block, fitted to the
    /// same two runs:
    ///
    /// | run | blocks pinned | added above the pinned bytes, every term included |
    /// | --- | ---: | ---: |
    /// | iPad mini (A20 Pro, 12.0 GiB limit), Balanced 6.94 GB, TestFlight 0.7 build 2026120501 | 4 (0.73 GB) | 1.86 GB - 0.73 GB = 1.13 GB |
    /// | M1 Max, 15 GB, `docs/experiments/2026-12-05-v41-decode-profile.md` | 40 + head (8,729,882,048 B) | 12.98 GB - 8.73 GB = 4.25 GB |
    ///
    /// The fit, `measured(n) = base + n x k`:
    ///
    /// - **base**: the streaming envelope's measured part on each machine,
    ///   1.0 GB on iOS (the iPhone 16 Pro's Floor run, 992 MB) and 1.1 GB on
    ///   the Mac (the bounded floor arms, 1,034,584,784 B);
    /// - **k = 80,000,000 B**: the M1 Max's forty blocks, (4.25 - 1.1) / 40 =
    ///   78.75 MB a block, rounded up. At four blocks the line gives
    ///   1.0 + 0.32 = 1.32 GB against the iPad's 1.13 GB.
    ///
    /// The margin is stated, not hidden in the slope: both points are the
    /// runs' whole peak above the pinned bytes, every term included, while the
    /// plan prices the MLX cache (up to 0.54 GB on the M1 Max and 0.69 GB on
    /// the iPad were inside those peaks), the 125 MB pool and the host buffers
    /// again beside the envelope, about 0.7 GB at every rung. Neither run had
    /// the dense read-ahead; the base keeps the streaming envelope's 0.6 GB
    /// lendable part for it (``Policy/measuredPinnedTransientBytes`` is the
    /// base's 1.0 GB), so the envelope is
    ///
    /// ```
    /// pinned transient(n) = 1,600,000,000 + n x 80,000,000
    /// ```
    ///
    /// 1.68 GB at one block (4.0 GB before), 4.8 GB at forty (4.0 GB before);
    /// the two meet at thirty blocks. It rests on two points from two
    /// machines, one of them a Mac. What would confirm it: the iPad mini at
    /// Balanced with the blocks this pricing then pins, the dense read-ahead
    /// on, its peak footprint added against the plan. The budget sentry stays
    /// the guard.
    public static let iOSProductPolicy = Policy(
        name: "iOS",
        transientExecutionBytes: 1_600_000_000,
        pinnedTransientExecutionBytes: 1_600_000_000,
        pinnedTransientBytesPerBlock: 80_000_000,
        minimumBudgetBytes: 1_900_000_000,
        floorPromptTokens: 512,
        floorNewTokens: 64,
        envelopePassTokens: 512,
        maximumPassTokens: 512,
        boundsLiveOperands: true,
        liveGatherOperandTokens: 1,
        expertReadAhead: 6,
        expertPoolSlots: 20,
        headWindowRows: 1_024,
        budgetOvershootAllowanceBytes: 192_000_000,
        isExperimental: true,
        expertSpareEntryBuffers: 1,
        // The owner's iPhone 16 Pro on 2026-12-05 (TestFlight 0.7 build
        // 2026120501 from main `3ccaa0a2`, the 1017 container, Floor): the
        // run's peak footprint added 992 MB against a 2.03 GB budget, every
        // term included, thermal nominal, no stop. Rounded up.
        measuredTransientBytes: 1_000_000_000,
        // The base's measured part, as a streaming run's: the per-block term
        // is a fit to the two pinning runs above and lends nothing.
        measuredPinnedTransientBytes: 1_000_000_000)

    /// The policy of a device whose system enforces `processLimitBytes` per
    /// process, or none (nil).
    ///
    /// The iOS policy where there is a limit, on every iPhone and iPad
    /// whatever memory it reports; the Mac's where there is none, which
    /// includes an iPhone or iPad app running on a Mac. What differs between
    /// a small and a large iOS device is not chosen here: the conversation and
    /// the reply are what the declared budget holds
    /// (``maximumContextPositions(declaredBudgetBytes:config:expertPoolBytes:mlxCacheBytes:pinnedDeterministicBytes:expertTileStrideBytes:retainedHostBytes:policy:gatherStacksOperands:)``),
    /// and the budget is bounded by the device's own ceiling
    /// (``StatedDeviceCeiling``), which also decides which pinning rungs it
    /// reaches.
    ///
    /// The terms the iOS policy keeps are protections, each for a process
    /// iOS kills rather than refuses, and are named in ``iOSProductPolicy``:
    /// the bottom-up 1.6 GB envelope with its 3.9x margin, the 1,024-row head
    /// window that envelope is built from, prefill passes of at most the 512
    /// ids it is stated for, the priced live gather operands, and the one
    /// spare entry its 1.9 GB floor holds.
    public static func policy(processLimitBytes: UInt64?) -> Policy {
        processLimitBytes == nil ? macOSProductPolicy : iOSProductPolicy
    }

    public static var currentPolicy: Policy {
        policy(processLimitBytes: StatedDeviceCeiling.runningProcessLimitBytes)
    }

    /// The widest moment a V4.1 pass has evidence for.
    ///
    /// ADR 0015 makes this a **stated** term: measured on a real arm and
    /// written down, never derived from the config. It is larger than V4's
    /// 1.8 GB for two reasons that are properties of this checkpoint rather
    /// than of this runner:
    ///
    /// - a V4.1 block's dense tensors are 170 MB, and the two Engram blocks are
    ///   328 and 344 MB because `engram.wkv` is `[25600, 6144]` FP8 — 157 MB in
    ///   one matrix, which is transient on a streamed block and resident on a
    ///   pinned one;
    /// - the routed gather stacks `expertsPerToken` half-tiles per projection
    ///   before the quantized matmul, which is the term ADR 0015 priced for V4
    ///   at a different tile size.
    ///
    /// **Measured**, at the product limits, on the arm this number is named
    /// after: a streaming run that pins nothing added 3,028,635,520 B above the
    /// floor it started from, of which 125,337,600 B is the pool and 5,421,056 B
    /// the bounded state, leaving **2,897,876,864 B** of transient. 3.2 GB
    /// rounds above that observation, as V4's 1.8 GB rounds above its own
    /// 1,547,716,524 B.
    ///
    /// Recorded in `docs/experiments/2026-09-11-v41-phase3-runner.md`.
    ///
    /// Since 2026-09-11 this is the **current platform policy's** term, and the
    /// macOS policy's value is the one this comment describes. What it does not
    /// contain, on a policy that bounds the live set, is the routed gather's
    /// operands: see ``Policy/liveGatherOperandTokens``.
    public static var transientExecutionBytes: UInt64 {
        currentPolicy.transientExecutionBytes
    }

    /// The current platform's pinned transient envelope. See
    /// ``Policy/pinnedTransientExecutionBytes``.
    public static var pinnedTransientExecutionBytes: UInt64 {
        currentPolicy.pinnedTransientExecutionBytes
    }

    /// The product floor.
    ///
    /// Derived the way V4's 2 GB was (ADR 0015/0016): the transient envelope
    /// plus the terms a product chat always reserves — the routed-expert pool
    /// at the default slot count and the bounded generation state — rounded up,
    /// with the arithmetic stated rather than the number chosen. At the default
    /// twenty slots a V4.1 pool is 20 x 6,266,880 = 125,337,600 B (one expert's
    /// half of a pair tile, per ADR 0021 §5) and the bounded state at 512 + 64
    /// positions is 5,421,056 B, so the floor is 3.20 + 0.125 + 0.005 =
    /// 3.33 GB, rounded to 3.4.
    ///
    /// At the Mac's ceilings since 2026-11-10, 768 prompt and 256 new tokens
    /// (1,023 positions), the state is 8,542,976 B and its one-block
    /// replacement 1,440,512 B, so the exact requirement was 3,335,321,088 B,
    /// which 3.4 GB held with 64,678,912 B of padding.
    ///
    /// **3.41 GB since 2026-12-04, the owner's decision.** The plan now also
    /// prices the host buffers the copying pool and the scale expansion keep
    /// between reads (``DeepSeekV41ProductMemoryPlan/retainedHostBytes``): five
    /// spare entries (``Policy/expertSpareEntryBuffers``), the stack scratch and
    /// the scale scratch, 73,850,880 B at the published geometry. The exact
    /// requirement at the ceilings was 3,409,171,968 B, 9,171,968 B more than
    /// 3.4 GB held, so the Mac floor is 3,410,000,000 B. Since 2026-12-05 (the
    /// main KV in blocks, the context transient priced) it is 3,409,595,746 B
    /// at the same conversation, with 404,254 B of padding. Keeping 3.4 GB would have meant three spares at the floor.
    /// `docs/experiments/2026-12-04-v41-host-retained-memory.md` has the
    /// arithmetic.
    ///
    /// The first stated number was 2.9 GB, from the pre-measurement estimate.
    /// The floor arm added 3.03 GB and was refused by its own budget, which is
    /// the refusal working: a floor is not a guess that a run may exceed.
    ///
    /// Unlike V4's, this floor does **not** buy a chat that pins anything: at
    /// 3.41 GB every block is streamed and the head is walked in windows, and a
    /// decode token reads 11.7 GB. What it buys is a chat that runs, which is
    /// what a floor is for.
    public static var minimumBudgetBytes: UInt64 { currentPolicy.minimumBudgetBytes }

    /// Floors the Mac policy stated before its current one: 3,400,000,000 B
    /// until 2026-12-04. A stored budget exactly equal to one of these was a
    /// floor an earlier build wrote, not a number the operator chose, and is
    /// now refused below the Mac floor; the App moves it to the current
    /// platform's floor, and only it.
    public static let formerMacMinimumBudgetBytes: Set<UInt64> = [3_400_000_000]

    /// How long a V4.1 conversation may be: what the device's memory plan
    /// holds, at the budget the run declares.
    ///
    /// Until 2026-12-05 this was a pair of constants per platform, 768 prompt
    /// and 256 new ids on the Mac (1,023 positions) and 512 and 64 on the
    /// iPhone, set where the project's reference comparison stopped
    /// (`2026-11-10-v41-long-sequence.md`, sequence position 717). That range
    /// is now a recorded fact on every run
    /// (``DeepSeekV41UpstreamInference/referenceComparedThroughPosition``), not
    /// a limit on what a user's device may run, and time per pass is shown to
    /// the user rather than used to refuse. Memory decides, and it decides
    /// from the configuration: every term that grows with the context is
    /// priced per position (``contextBytesPerPosition(config:)``), so a larger
    /// budget holds a longer conversation and the most a device can hold is
    /// ``maximumContextPositions(declaredBudgetBytes:config:expertPoolBytes:mlxCacheBytes:pinnedDeterministicBytes:expertTileStrideBytes:retainedHostBytes:policy:gatherStacksOperands:)``
    /// at its own ceiling.
    ///
    /// One limit remains: the checkpoint's own `max_position_embeddings`
    /// (1,048,576 published), past which there are no positions. The first
    /// block a prefill takes is not limited any more: the plan prices the pass
    /// it is prefilled in and takes the longest pass the budget holds
    /// (``Policy/envelopePassTokens``, ``DeepSeekV41PassTransient``).
    ///
    /// The policy's ``Policy/floorPromptTokens`` and ``Policy/floorNewTokens``
    /// are what the floor is priced at, so every admitted budget holds at least
    /// that conversation.
    public static var envelopePassTokens: Int { currentPolicy.envelopePassTokens }

    // MARK: - Context

    /// The published checkpoint's `max_position_embeddings`, for the one
    /// caller that has no configuration in hand: a runner's capabilities,
    /// which bound the reply a settings field offers. A run is always priced
    /// from its own artifact's configuration.
    public static let publishedPositionCount = 1_048_576

    /// ``contextBytesPerPosition(config:)`` at the published geometry, for the
    /// same caller. `DeepSeekV41ContextPlanTests` holds the two equal.
    ///
    /// With native packed KV caches (`528 B/row` window, `288 B/row` compressed
    /// KV, `68 B/row` blocked index keys): 890 B retained (three ratio-2 KV
    /// sources at 178 B each, the ratio-1 source at 356 B), 0 B replacement
    /// growth (both caches grow in 256-row blocks), and 1,250 B of scoring
    /// transient (1,182 B scoring intermediates + 68 B contiguous packed key
    /// join), 2,140 B a position (down from 4,638 B before packed KV).
    public static let publishedContextBytesPerPosition: UInt64 = 2_140

    /// The most any budget this device declares can be: its stated ceiling
    /// where the system enforces a per-process limit, its physical memory
    /// where it enforces none (``StatedDeviceCeiling/runningLargestBudgetBytes``).
    public static var deviceMemoryBytes: UInt64 { StatedDeviceCeiling.runningLargestBudgetBytes }

    /// The longest reply a budget could hold after a one-id prompt, at the
    /// published geometry: the floor's own conversation, and one position for
    /// every ``publishedContextBytesPerPosition`` the budget has above the
    /// floor, up to the checkpoint's positions. An upper bound for a settings
    /// field to offer; a run is admitted by its plan, which prices its own
    /// prompt, pins and pool exactly.
    public static func replyCeiling(
        declaredBudgetBytes: UInt64, policy: Policy = currentPolicy
    ) -> Int {
        let floorContext = policy.floorPromptTokens + policy.floorNewTokens - 1
        let above =
            declaredBudgetBytes > policy.minimumBudgetBytes
            ? (declaredBudgetBytes - policy.minimumBudgetBytes) / publishedContextBytesPerPosition
            : 0
        let positions = UInt64(floorContext) + above
        return Int(min(positions, UInt64(publishedPositionCount)))
    }


    /// Bytes the plan adds for each position of context, at the published
    /// geometry's shape: the retained state, the one block whose state an
    /// append replaces, and the pass's scoring transient. The sum of the
    /// three slopes below, for documentation and for a device table; the plan
    /// itself prices each term exactly at its position count.
    ///
    /// At the published configuration with native packed KV caches: 890 B
    /// retained (three ratio-2 KV sources at 178 B each, the ratio-1 source at
    /// 356 B), 0 B replacement growth (both compressed KV and index keys grow
    /// in 256-row blocks), and 1,250 B of scoring transient (1,182 B scoring
    /// intermediates + 68 B contiguous packed key join), 2,140 B a position
    /// (down from 4,638 B before packed KV).
    public static func contextBytesPerPosition(config: DeepSeekV41Config) throws -> UInt64 {
        let span = 4_096
        func at(_ positions: Int) throws -> UInt64 {
            let state = try stateBytes(
                config: config, promptTokenCount: 1, maximumNewTokens: positions)
            let transient = try contextTransientBytes(
                config: config, positions: positions, transientExecutionBytes: .max)
            return state.total + state.widestBlock + transient
        }
        let longer = try at(2 * span)
        let shorter = try at(span)
        return (longer - shorter) / UInt64(span)
    }

    /// The pass's context-proportional transient, from the configuration.
    ///
    /// One decode pass scores every compressed key of each selecting block
    /// (`DeepSeekV41Indexer.scores`) and frees the intermediates before the
    /// next block; the widest is the ratio-1 source, whose keys are as many
    /// as the positions. Per key, summed over every intermediate as an upper
    /// bound on what is alive at once:
    ///
    /// | intermediate | bytes a key |
    /// | --- | ---: |
    /// | the packed index keys joined across blocks (`publishedKeys.prefix`) | `index_head_dim / 2 + index_head_dim / 32` (68) |
    /// | the keys widened to float32 | `index_head_dim x 4` (512) |
    /// | `[heads, keys]` float32: the einsum, the rectified, the weighted product, its float32 copy | `index_n_heads x 4 x 4` (512) |
    /// | `[heads, keys]` bfloat16: the einsum and the weighted product rounded | `index_n_heads x 2 x 2` (128) |
    /// | the head sum, float32 and bfloat16 | 6 |
    /// | host rows: the flat copy, the masked rows, the rows kept for diagnostics, the candidate scores | 16 |
    /// | the consumed token id the state keeps, one a position (`Int`) | 8 |
    ///
    /// 1,250 B a key at the published geometry. Before 2026-12-05 the same
    /// pass also joined the window ring and the whole compressed cache on
    /// every block with a compression ratio, 1,024 B a key on each of 38
    /// blocks, and nothing priced it.
    ///
    /// A session snapshot is written between passes, when this transient has
    /// been freed, and its payload is the state; it is covered by the
    /// transient envelope until the state outgrows it, and the excess is
    /// added here.
    public static func contextTransientBytes(
        config: DeepSeekV41Config, positions: Int, transientExecutionBytes: UInt64
    ) throws -> UInt64 {
        guard positions >= 0 else {
            throw DeepSeekV41Error.configuration("a context of \(positions) positions")
        }
        guard config.indexHeadDimension > 0,
            config.indexHeadDimension.isMultiple(of: DeepSeekV41PackedKV.indexKeyBlockSize)
        else {
            throw DeepSeekV41Error.configuration(
                "V4.1 indexHeadDimension (\(config.indexHeadDimension)) must be a positive "
                    + "multiple of \(DeepSeekV41PackedKV.indexKeyBlockSize) for packed index keys")
        }
        var widestKeys: UInt64 = 0
        for block in 0..<config.numberOfLayers {
            let ratio = try config.compressionRatio(block: block)
            guard ratio > 0 else { continue }
            widestKeys = max(widestKeys, UInt64(positions) / UInt64(ratio))
        }
        let heads = UInt64(config.indexHeadCount)
        let packedKeyJoinBytes = UInt64(
            DeepSeekV41PackedKV.indexKeyRowBytes(indexHeadDimension: config.indexHeadDimension))
        let perKey =
            packedKeyJoinBytes
            + UInt64(config.indexHeadDimension) * 4
            + heads * 4 * 4
            + heads * 2 * 2
            + 6
            + 16
            + 8
        var total = PlanningUInt64Sum()
        let scoring = widestKeys.multipliedReportingOverflow(by: perKey)
        total.add(scoring.overflow ? .max : scoring.partialValue)
        if positions > 0 {
            let state = try stateBytes(
                config: config, promptTokenCount: 1, maximumNewTokens: positions)
            if state.total > transientExecutionBytes {
                total.add(state.total - transientExecutionBytes)
            }
        }
        guard !total.didOverflow else {
            throw DeepSeekV41Error.configuration("the V4.1 context transient exceeds UInt64.max")
        }
        return total.value
    }

    /// The most positions (prompt plus reply, less one) a run at this
    /// budget can hold, with these reservations: the largest `n` at which
    /// the plan for a one-id prompt and an `n`-id reply is admitted. Zero
    /// when not even one position fits; the checkpoint's position count at
    /// most.
    ///
    /// Nothing here knows which device it runs on: a 512 GB Mac and an 8 GB
    /// phone differ only in the budget they declare and the policy they
    /// carry. See `docs/experiments/2026-12-05-v41-context-transient.md` for
    /// the table this gives.
    public static func maximumContextPositions(
        declaredBudgetBytes: UInt64,
        config: DeepSeekV41Config,
        expertPoolBytes: UInt64,
        mlxCacheBytes: UInt64,
        pinnedDeterministicBytes: UInt64 = 0,
        expertTileStrideBytes: UInt64 = 0,
        retainedHostBytes: UInt64 = 0,
        policy: Policy = currentPolicy,
        gatherStacksOperands: Bool = true
    ) throws -> Int {
        func admits(_ positions: Int) throws -> Bool {
            try plan(
                declaredBudgetBytes: declaredBudgetBytes, config: config,
                promptTokenCount: 1, maximumNewTokens: positions,
                expertPoolBytes: expertPoolBytes, mlxCacheBytes: mlxCacheBytes,
                pinnedDeterministicBytes: pinnedDeterministicBytes,
                expertTileStrideBytes: expertTileStrideBytes,
                retainedHostBytes: retainedHostBytes, policy: policy,
                gatherStacksOperands: gatherStacksOperands
            ).isAdmitted
        }
        let most = config.maximumPositionCount
        guard most >= 1, try admits(1) else { return 0 }
        if try admits(most) { return most }
        var low = 1
        var high = most
        while high - low > 1 {
            let middle = low + (high - low) / 2
            if try admits(middle) { low = middle } else { high = middle }
        }
        return low
    }

    /// The routed gather's live operands, exactly.
    ///
    /// Three projections — `w1`, `w3`, `w2` — each stacking `expertsPerToken`
    /// half-tiles, for every stack whose operands are alive at once.
    ///
    /// What a stack is depends on the pass. A decode step stacks its one
    /// token's routed set. A multi-token pass is expert-major
    /// (``DeepSeekV41ExpertSchedule``): it stacks runs of at most
    /// `expertsPerToken` of the block's experts, in file order, and evaluates
    /// each run before it builds the next, so one run is alive whatever the
    /// prompt length and whatever `boundsLiveOperands` says. That is the same
    /// number of bytes as one token's stacks, so a policy's
    /// ``Policy/liveGatherOperandTokens`` of one prices it exactly and the
    /// figures below did not move.
    ///
    /// The token-major loop, still reachable for comparison, stacks once per
    /// token per projection per block, and with nothing evaluating between the
    /// calls the count of live stacks is the count of tokens the pass has
    /// reached: the whole prompt when nothing bounds it, and one when
    /// `boundsLiveOperands` does.
    ///
    /// Not in this term, on either schedule: the `[tokens, slots, dim]` float32
    /// contribution table a pass builds before it sums the slots, 94,371,840 B
    /// a copy at 768 tokens on the published geometry (768 x 6 x 5,120 x 4).
    /// It grows with the pass, and ``DeepSeekV41PassTransient/feedForwardBytes``
    /// prices it, three copies, in the prefill pass term.
    ///
    /// Returns zero when the policy folds the term into its measured envelope,
    /// which is what stops it being counted twice on macOS.
    ///
    /// Zero, too, when the gather does not stack (`gatherStacksOperands`
    /// false): a slab run's operand *is* the pool's slab, which
    /// ``plan(declaredBudgetBytes:config:promptTokenCount:maximumNewTokens:expertPoolBytes:mlxCacheBytes:pinnedDeterministicBytes:expertTileStrideBytes:retainedHostBytes:policy:gatherStacksOperands:firstBlockTokenCount:prefillPassTokens:)``
    /// already prices as the expert pool. Counting it again here would price
    /// the same bytes twice.
    public static func liveGatherOperandBytes(
        config: DeepSeekV41Config,
        promptTokenCount: Int,
        expertTileStrideBytes: UInt64,
        policy: Policy = currentPolicy,
        gatherStacksOperands: Bool = true
    ) throws -> UInt64 {
        guard gatherStacksOperands else { return 0 }
        guard let liveTokens = policy.liveGatherOperandTokens else { return 0 }
        guard expertTileStrideBytes > 0 else {
            throw DeepSeekV41Error.configuration(
                "the \(policy.name) V4.1 policy prices the routed gather separately and "
                    + "needs the artifact's expert tile stride to do it")
        }
        var widestExperts = 0
        for block in 0..<config.numberOfLayers {
            widestExperts = max(widestExperts, try config.expertsPerToken(block: block))
        }
        let tokens = UInt64(max(1, min(liveTokens, max(1, promptTokenCount))))
        let projections = UInt64(DeepSeekV41ExpertProjection.allCases.count)
        var product = PlanningUInt64Sum()
        product.add(projections * tokens * UInt64(widestExperts) * expertTileStrideBytes)
        guard !product.didOverflow else {
            throw DeepSeekV41Error.configuration(
                "the V4.1 routed gather's live operands exceed UInt64.max")
        }
        return product.value
    }

    /// What a prefill pass of `passTokens` over a first block of
    /// `blockTokens` holds beyond the pass the policy's envelope holds
    /// (``Policy/envelopePassTokens``): ``DeepSeekV41PassTransient`` at the
    /// pass and the block's whole context, less the same at the envelope's
    /// pass. Zero when the block is no longer than that pass.
    ///
    /// The pass is priced at the block's whole context because every pass of
    /// it ends at or before that context and every term grows with it, so the
    /// last pass bounds them all.
    public static func prefillPassTransientBytes(
        config: DeepSeekV41Config, passTokens: Int, blockTokens: Int,
        policy: Policy = currentPolicy
    ) throws -> UInt64 {
        guard passTokens >= 1, blockTokens >= 1 else {
            throw DeepSeekV41Error.configuration(
                "a prefill pass of \(passTokens) ids over a \(blockTokens)-id block")
        }
        let pass = Swift.min(passTokens, blockTokens)
        let held = DeepSeekV41PassTransient(
            config: config, tokens: pass, context: blockTokens,
            laterPosition: pass < blockTokens
        ).totalBytes
        let covered = DeepSeekV41PassTransient(
            config: config, tokens: policy.envelopePassTokens,
            context: policy.envelopePassTokens, laterPosition: false
        ).totalBytes
        return held > covered ? held - covered : 0
    }

    /// What a pass of `passTokens` over a later turn's block of `blockTokens`
    /// ids holds beyond the pass the policy's envelope holds: the same
    /// ``DeepSeekV41PassTransient`` at a later position, priced at
    /// `contextTokens`, the whole prompt, because a later block ends at or
    /// before it and every term grows with the context. Zero when that is no
    /// more than the envelope's pass.
    public static func laterBlockPassTransientBytes(
        config: DeepSeekV41Config, passTokens: Int, blockTokens: Int, contextTokens: Int,
        policy: Policy = currentPolicy
    ) throws -> UInt64 {
        guard passTokens >= 1, blockTokens >= 1, contextTokens >= blockTokens else {
            throw DeepSeekV41Error.configuration(
                "a pass of \(passTokens) ids over a \(blockTokens)-id later block in a "
                    + "\(contextTokens)-position prompt")
        }
        let held = DeepSeekV41PassTransient(
            config: config, tokens: Swift.min(passTokens, blockTokens), context: contextTokens,
            laterPosition: true
        ).totalBytes
        let covered = DeepSeekV41PassTransient(
            config: config, tokens: policy.envelopePassTokens,
            context: policy.envelopePassTokens, laterPosition: false
        ).totalBytes
        return held > covered ? held - covered : 0
    }

    /// What a run with the native decode pass (``DeepSeekV41NativePass``)
    /// holds beside the pool for its whole life
    /// (``DeepSeekV41NativePass/heldBytes(config:)``): the pass's own buffers,
    /// 185,344 B at the published geometry, and the 4 MiB allowance for its
    /// library, pipelines and queue, 4,379,648 B. The pass reads the pool's
    /// entries and the slabs in place, so it adds no operand.
    ///
    /// Not a term of the plan: the envelope lends it
    /// (``lendsNativePass(heldBytes:denseReadAheadBytes:policy:pinning:)``), so
    /// a run with the pass is admitted against the plan the floor and the
    /// App's reply ceiling price.
    public static func nativePassHeldBytes(config: DeepSeekV41Config) -> UInt64 {
        DeepSeekV41NativePass.heldBytes(config: config)
    }

    /// Whether the envelope lends a native pass its `heldBytes` beside the
    /// dense read-ahead the run holds: the two together within the envelope's
    /// unmeasured part (``Policy/transientExecutionBytes`` minus
    /// ``Policy/measuredTransientBytes``, the pinned pair for a run that pins
    /// a block), the part ``heldDenseReadAheadBytes(_:policy:pinning:)`` lends
    /// from. A run the envelope cannot lend them to runs without the pass and
    /// is never refused for it.
    ///
    /// The measured part does not move with the pass: on the M1 Max at the
    /// 3.41 GB floor the runs with the pass peaked 0.998 and 0.999 GB above
    /// entry (`49866852704`, `49871787522`) and the runs without it 1.012 and
    /// 0.997 GB (`49863169491`, `49870728939`), against the Mac's measured
    /// 1.1 GB; the pass's own growth when made was 0.49 to 1.33 MB.
    public static func lendsNativePass(
        heldBytes: UInt64, denseReadAheadBytes: UInt64, policy: Policy = currentPolicy,
        pinning: Bool = false
    ) -> Bool {
        let envelope =
            pinning ? policy.pinnedTransientExecutionBytes : policy.transientExecutionBytes
        let measured =
            pinning ? policy.measuredPinnedTransientBytes : policy.measuredTransientBytes
        let lendable = envelope >= measured ? envelope - measured : 0
        let wanted = heldBytes.addingReportingOverflow(denseReadAheadBytes)
        return !wanted.overflow && wanted.partialValue <= lendable
    }

    /// The dense read-ahead a run of this policy holds: `requestedBytes`, one
    /// block's widest dense read, when the envelope's unmeasured part
    /// (``Policy/transientExecutionBytes`` minus ``Policy/measuredTransientBytes``)
    /// covers it, and zero when it does not. Zero never refuses a run; it
    /// reads each block when it reaches it, as every run did before.
    ///
    /// For the published 1017 checkpoint the term is the widest block's
    /// dense read, about 344 MB (an Engram block), against 600,000,000 B
    /// lendable on iOS and 2,100,000,000 B on the Mac; for a run that pins
    /// (`pinning`), 600,000,000 B on iOS (the base of its per-block envelope
    /// less the base's measured part; 400,000,000 B under the flat 4.0 GB
    /// envelope) and 1,600,000,000 B on the Mac.
    public static func heldDenseReadAheadBytes(
        _ requestedBytes: UInt64, policy: Policy = currentPolicy, pinning: Bool = false
    ) -> UInt64 {
        let envelope =
            pinning ? policy.pinnedTransientExecutionBytes : policy.transientExecutionBytes
        let measured =
            pinning ? policy.measuredPinnedTransientBytes : policy.measuredTransientBytes
        let lendable = envelope >= measured ? envelope - measured : 0
        return requestedBytes <= lendable ? requestedBytes : 0
    }

    /// - Parameters:
    ///   - firstBlockTokenCount: the block the run prefills at position 0: a
    ///     conversation's first turn (ADR 0023), or the whole prompt of a run
    ///     that keeps no state. Nil is the whole prompt.
    ///   - prefillPassTokens: the pass to price that block in; nil lets the
    ///     plan take the longest pass, up to the longest block and the policy's
    ///     ``Policy/maximumPassTokens``, whose plan the declared budget
    ///     admits, and one id when none does. Every other term does not
    ///     depend on the pass, and this one grows with it, so it is a
    ///     bisection.
    ///   - laterBlockTokenCount: the longest later turn the run may take as
    ///     one block at its offset (``DeepSeekV41LaterTurnShape/block``); 0
    ///     when every later id goes one pass each. Its pass is the same pass,
    ///     priced at the whole prompt's context; the plan's pass term is the
    ///     larger of the two, since a run takes them one after the other.
    public static func plan(
        declaredBudgetBytes: UInt64,
        config: DeepSeekV41Config,
        promptTokenCount: Int,
        maximumNewTokens: Int,
        expertPoolBytes: UInt64,
        mlxCacheBytes: UInt64,
        pinnedDeterministicBytes: UInt64 = 0,
        expertTileStrideBytes: UInt64 = 0,
        retainedHostBytes: UInt64 = 0,
        policy: Policy = currentPolicy,
        gatherStacksOperands: Bool = true,
        firstBlockTokenCount: Int? = nil,
        prefillPassTokens: Int? = nil,
        laterBlockTokenCount: Int = 0,
        denseReadAheadBytes: UInt64 = 0
    ) throws -> DeepSeekV41ProductMemoryPlan {
        let block = Swift.max(1, Swift.min(firstBlockTokenCount ?? promptTokenCount, promptTokenCount))
        let laterBlock = Swift.max(0, Swift.min(laterBlockTokenCount, promptTokenCount))
        let readAhead = heldDenseReadAheadBytes(denseReadAheadBytes, policy: policy)
        let state = try stateBytes(
            config: config, promptTokenCount: promptTokenCount,
            maximumNewTokens: maximumNewTokens)
        let gather = try liveGatherOperandBytes(
            config: config, promptTokenCount: promptTokenCount,
            expertTileStrideBytes: expertTileStrideBytes, policy: policy,
            gatherStacksOperands: gatherStacksOperands)
        let context = try contextTransientBytes(
            config: config, positions: promptTokenCount + maximumNewTokens - 1,
            transientExecutionBytes: policy.transientExecutionBytes)
        var exact = policy.transientExecutionBytes
        for (name, value) in [
            ("context transient", context),
            ("generation state", state.total),
            ("one-block state replacement", state.widestBlock),
            ("routed-expert pool", expertPoolBytes),
            ("MLX cache", mlxCacheBytes),
            ("pinned deterministic weights", pinnedDeterministicBytes),
            ("live routed-gather operands", gather),
            ("retained host buffers", retainedHostBytes),
        ] {
            let next = exact.addingReportingOverflow(value)
            guard !next.overflow else {
                throw DeepSeekV41Error.configuration(
                    "V4.1 \(name) makes the product memory requirement exceed UInt64.max")
            }
            exact = next.partialValue
        }
        let base = exact
        func required(_ pass: Int) throws -> (pass: UInt64, total: UInt64) {
            var bytes = try prefillPassTransientBytes(
                config: config, passTokens: pass, blockTokens: block, policy: policy)
            if laterBlock > 1 {
                bytes = Swift.max(
                    bytes,
                    try laterBlockPassTransientBytes(
                        config: config, passTokens: pass, blockTokens: laterBlock,
                        contextTokens: promptTokenCount, policy: policy))
            }
            let next = base.addingReportingOverflow(bytes)
            guard !next.overflow else {
                throw DeepSeekV41Error.configuration(
                    "a V4.1 prefill pass makes the product memory requirement exceed UInt64.max")
            }
            return (bytes, Swift.max(policy.minimumBudgetBytes, next.partialValue))
        }
        let widest = Swift.max(block, laterBlock)
        let longest = Swift.min(widest, policy.maximumPassTokens ?? widest)
        let pass: Int
        if let prefillPassTokens {
            guard prefillPassTokens >= 1 else {
                throw DeepSeekV41Error.configuration(
                    "a prefill pass of \(prefillPassTokens) ids")
            }
            pass = Swift.min(prefillPassTokens, widest)
        } else if try required(longest).total <= declaredBudgetBytes {
            pass = longest
        } else {
            var low = 1
            var high = longest
            if try required(low).total <= declaredBudgetBytes {
                while high - low > 1 {
                    let middle = low + (high - low) / 2
                    if try required(middle).total <= declaredBudgetBytes {
                        low = middle
                    } else {
                        high = middle
                    }
                }
            }
            pass = low
        }
        let passTerm = try required(pass)
        exact = base + passTerm.pass
        let requiredBytes = passTerm.total
        let plan = DeepSeekV41ProductMemoryPlan(
            declaredBudgetBytes: declaredBudgetBytes,
            transientExecutionBytes: policy.transientExecutionBytes,
            retainedStateBytes: state.total,
            replacementBlockStateBytes: state.widestBlock,
            expertPoolBytes: expertPoolBytes,
            mlxCacheBytes: mlxCacheBytes,
            pinnedDeterministicBytes: pinnedDeterministicBytes,
            liveGatherOperandBytes: gather,
            retainedHostBytes: retainedHostBytes,
            contextTransientBytes: context,
            prefillPassTokens: pass,
            prefillPassTransientBytes: passTerm.pass,
            productFloorPaddingBytes: requiredBytes - exact,
            requiredBudgetBytes: requiredBytes,
            headroomBytes: declaredBudgetBytes >= requiredBytes
                ? declaredBudgetBytes - requiredBytes : 0,
            denseReadAheadBytes: readAhead)
        guard !plan.isAdmitted || plan.accountsForDeclaredBudget else {
            throw DeepSeekV41Error.configuration(
                "the V4.1 product memory plan does not account for the declared budget")
        }
        return plan
    }

    /// What a slab pool reserves at the published geometry, by the same
    /// arithmetic the run prices it with
    /// (``DeepSeekV41ExpertSlabPool/reservedBytes(slotsPerProjection:membersPerSlot:packedBytes:scaleBytes:pageSize:)``),
    /// for a pool that reads halves: three projections, each a packed array and
    /// a scale array, each rounded the way MLX's allocator rounds it.
    ///
    /// ## What changed in the pricing, and why both floors still hold
    ///
    /// A slab replaces two terms of a copying run, not one. The pool term is
    /// the slab's own bytes instead of `expertPoolSlots x stride`, and the live
    /// gather operands are **zero**, because there are no stacks: a gather
    /// reads the slab. At the policies' eight slots a projection, one expert
    /// 5,898,240 packed and 368,640 scale bytes, an even slot count has no
    /// rounding, so the slab is 24 x 6,266,880 = **150,405,120 B**, 25,067,520 B
    /// more than the copying pool's 125,337,600.
    ///
    /// - **macOS, 3.41 GB**: the envelope already contains the operands it
    ///   measured and the policy does not price them, so the slab only adds:
    ///   3,335,744,866 + 25,067,520 = 3,360,812,386 B required at 768 + 256
    ///   (2026-12-05 terms), 3,365,727,586 B with its scale scratch, inside the
    ///   floor with 44,272,414 B of padding. The envelope is not
    ///   reduced by the stacks a slab no longer builds; that would need an arm.
    /// - **iOS, 1.9 GB**: the policy prices one run's operands, 112,803,840 B,
    ///   and a slab has none, so 1,846,470,882 - 112,803,840 + 25,067,520 =
    ///   1,758,734,562 B, with 141,265,438 B of padding.
    ///
    /// Eight is one routed set (six) plus two: the slab cannot reclaim a slot
    /// while an operand naming it is alive, so a decode step's read-ahead of
    /// its own six needs six, and the two spare slots are the reuse and the
    /// read-ahead of the next expert-major run that fit inside the Mac floor.
    /// Twelve, which would let an expert-major run read all of the next run
    /// ahead, is 225,607,680 B and does **not** fit the Mac floor
    /// (3,440,506,368 B with the scale scratch). A budget above the floor gets it by
    /// ``budgetExpertSlabSlotsPerProjection(declaredBudgetBytes:config:mlxCacheBytes:slabBytes:retainedHostBytes:policy:)``,
    /// and any run can state a width with `expertSlabSlots`.
    public static func slabExpertPoolBytes(
        slotsPerProjection: Int, packedBytes: Int = 5_898_240, scaleBytes: Int = 368_640
    ) -> UInt64? {
        guard let one = DeepSeekV41ExpertSlabPool.reservedBytes(
            slotsPerProjection: slotsPerProjection, membersPerSlot: 1,
            packedBytes: packedBytes, scaleBytes: scaleBytes)
        else { return nil }
        let projections = UInt64(DeepSeekV41ExpertProjection.allCases.count)
        let total = one.multipliedReportingOverflow(by: projections)
        return total.overflow ? nil : total.partialValue
    }

    /// The slab width of a run that states none: the widest rung of the
    /// policy's ``Policy/expertSlabSlotLadder`` whose extra bytes over the
    /// floor width fit in the **headroom** the floor-width plan leaves.
    ///
    /// The plan is the product plan at the policy's floor conversation, so the
    /// width is a function of the declared budget and the
    /// policy alone: it does not change from one turn of a chat to the next.
    /// The floor's padding is not headroom, so neither floor buys a wider slab
    /// and neither floor's arithmetic moves.
    ///
    /// At the published geometry a slot costs 3 x 6,266,880 B, so the rungs
    /// above eight cost 75,202,560 B (twelve) and 225,607,680 B (twenty) more,
    /// and with nothing pinned and no MLX cache:
    ///
    /// | policy | floor-width plan requires | twelve from | twenty from |
    /// | --- | ---: | ---: | ---: |
    /// | macOS | 3,410,000,000 | 3,485,202,560 | 3,635,607,680 |
    /// | iOS | 1,900,000,000 | 1,975,202,560 | 2,125,607,680 |
    ///
    /// A stated run's MLX cache is a term of the same plan and raises each
    /// step by its size. The slab run's retained host term, its scale scratch
    /// (4,915,200 B at the published geometry), is a term of it too; at both
    /// floors it fits inside the padding, so the steps above do not move.
    ///
    /// - Parameter slabBytes: what a width reserves, from the artifact's own
    ///   geometry (``DeepSeekV41ModelArtifact``'s `expertSlabWidth`), or nil
    ///   when that exceeds `UInt64.max`.
    public static func budgetExpertSlabSlotsPerProjection(
        declaredBudgetBytes: UInt64,
        config: DeepSeekV41Config,
        mlxCacheBytes: UInt64,
        slabBytes: (Int) -> UInt64?,
        retainedHostBytes: UInt64 = 0,
        policy: Policy = currentPolicy
    ) throws -> Int {
        let floorWidth = policy.expertSlabSlotsPerProjection
        guard let floorBytes = slabBytes(floorWidth) else {
            throw DeepSeekV41Error.configuration(
                "the V4.1 expert slab's reservation exceeds UInt64.max")
        }
        let atFloorWidth = try plan(
            declaredBudgetBytes: declaredBudgetBytes, config: config,
            promptTokenCount: policy.floorPromptTokens,
            maximumNewTokens: policy.floorNewTokens,
            expertPoolBytes: floorBytes, mlxCacheBytes: mlxCacheBytes,
            retainedHostBytes: retainedHostBytes, policy: policy,
            gatherStacksOperands: false)
        var chosen = floorWidth
        for slots in policy.expertSlabSlotLadder where slots > floorWidth {
            guard let bytes = slabBytes(slots), bytes >= floorBytes,
                bytes - floorBytes <= atFloorWidth.headroomBytes
            else { break }
            chosen = slots
        }
        return chosen
    }

    /// Minimum OS physical memory headroom kept unoccupied on macOS systems
    /// without a per-process limit (4 GiB) when sizing high-memory residency
    /// against live host available memory.
    public static let minimumHostAvailableHeadroomBytes: UInt64 = 4 << 30

    /// Fraction denominator of physical RAM reserved as OS headroom on macOS
    /// systems without a per-process limit (1/16 of physical RAM, at least
    /// ``minimumHostAvailableHeadroomBytes`` = 4 GiB). Combined with the
    /// ~3.2 GB of prefill/safety headroom already included inside
    /// `pricedFloor.totalBytes`, this keeps ~7+ GB of physical RAM free on
    /// 64 GiB systems so combined dirty slabs, clean-mapped dense weights, and
    /// Metal GPU page tables do not push macOS into VM compression thrashing.
    public static let macOSHostHeadroomDivisor: UInt64 = 16

    /// Fraction denominator of available headroom reserved when a per-process
    /// memory limit is active (1/4, matching ``Qwen4HeldExpertRule``).
    public static let processLimitedHostHeadroomDivisor: UInt64 = 4

    /// Computes the effective gross physical/GPU residency ceiling for a V4.1
    /// run from what the device reports, with zero device-model constants
    /// (`DECISIONS.md` entry 3):
    ///
    /// 1. GPU working-set ceiling via
    ///    ``NativeGPUResidencyAccounting/effectiveResidencyCeilingBytes(_:entryFootprintBytes:entryGPUAllocatedBytes:nonWeightReserveBytes:)``,
    ///    deducting the live entry baseline and bounded non-weight GPU reserve
    ///    from `MTLDevice.recommendedMaxWorkingSetSize`.
    /// 2. Live host available memory headroom (`hostAvailableBytes` less
    ///    `max(4 GiB, physicalMemoryBytes / 16)` on macOS, or less
    ///    `hostAvailableBytes / 4` when a per-process limit is enforced),
    ///    bounding combined dirty slabs and clean-mapped dense weights so OS
    ///    VM compression does not thrash.
    ///
    /// Returns the tighter of the two bounds, or `nil` only when neither is
    /// provided. Saturates at `0`.
    public static func effectiveResidencyCeilingBytes(
        residencyCeilingBytes: UInt64?,
        entryFootprintBytes: UInt64,
        entryGPUAllocatedBytes: UInt64 = 0,
        hostAvailableBytes: UInt64? = nil,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
        hasProcessMemoryLimit: Bool = ProcessFootprint.availableMemory() != nil,
        nonWeightGPUWorkingSetReserveBytes: UInt64 =
            NativeGPUResidencyAccounting.nonWeightWorkingSetReserveBytes
    ) -> UInt64? {
        let gpuCeiling = NativeGPUResidencyAccounting.effectiveResidencyCeilingBytes(
            residencyCeilingBytes,
            entryFootprintBytes: entryFootprintBytes,
            entryGPUAllocatedBytes: entryGPUAllocatedBytes,
            nonWeightReserveBytes: nonWeightGPUWorkingSetReserveBytes)
        let hostCeiling: UInt64? = hostAvailableBytes.map { available in
            let headroom: UInt64
            if hasProcessMemoryLimit {
                headroom = available / processLimitedHostHeadroomDivisor
            } else {
                headroom = Swift.max(
                    minimumHostAvailableHeadroomBytes,
                    physicalMemoryBytes / macOSHostHeadroomDivisor)
            }
            return available > headroom ? available - headroom : 0
        }
        switch (gpuCeiling, hostCeiling) {
        case (let gpu?, let host?): return Swift.min(gpu, host)
        case (let gpu?, nil): return gpu
        case (nil, let host?): return host
        case (nil, nil): return nil
        }
    }

    /// Staging slot count for pre-attention speculative staging when
    /// `stageTopK > 0` and the per-layer slab does not already hold every
    /// expert of a layer: `2 * stageTopK` when `doubleBuffered` is true, or
    /// `stageTopK` when single-buffered (clamped to `maximumWidth`). Returns
    /// `0` otherwise.
    public static func preAttnStagingSlotCount(
        stageTopK: Int, slabWidth: Int, maximumWidth: Int, doubleBuffered: Bool = true
    ) -> Int {
        guard stageTopK > 0, slabWidth > 0, slabWidth < maximumWidth else { return 0 }
        let requested = doubleBuffered ? 2 * stageTopK : stageTopK
        return Swift.min(requested, maximumWidth)
    }

    /// Reserved bytes for one shared per-layer staging slab of `stagingSlots`
    /// experts across uniform layer layouts (`0` when `stagingSlots <= 0` or
    /// layer geometries differ).
    public static func perLayerStagingReservedBytes(
        layerLayouts: [ExpertLayerLayout], stagingSlots: Int
    ) -> UInt64 {
        guard stagingSlots > 0, let first = layerLayouts.first,
            layerLayouts.allSatisfy({ $0.projections == first.projections })
        else { return 0 }
        return first.reservedBytes(width: stagingSlots)
    }

    /// Chooses the widest per-layer SLRU slab width and matching staging slot
    /// count that fit in `declaredBudgetBytes` and `residencyCeilingBytes`.
    ///
    /// Prefers double-buffered staging (`2 * stageTopK` slots) when it yields
    /// the same slab width `W` as single-buffered (`stageTopK` slots). When
    /// double-buffering would cost an entire per-layer slab slot across all
    /// layers (e.g. `15 GB` Balanced where `W = 11` has `20.43 MB` of unused
    /// budget that fits `1` staging slot of `18.80 MB` but not `2` slots of
    /// `37.60 MB`), preserves the wider `W` with single-buffered staging. Falls
    /// back to `0` staging slots only if even `minimumWidth` cannot fit with
    /// staging, so staging never disables per-layer SLRU.
    public static func selectPerLayerExpertSlabAndStaging(
        declaredBudgetBytes: UInt64,
        config: DeepSeekV41Config,
        census: DeepSeekV4MemoryDial.Census,
        layerLayouts: [ExpertLayerLayout],
        promptTokenCount: Int,
        maximumNewTokens: Int,
        mlxCacheBytes: UInt64,
        retainedHostBytes: UInt64,
        minimumWidth: Int,
        maximumWidth: Int,
        stageTopK: Int,
        policy: Policy = currentPolicy,
        residencyCeilingBytes: UInt64? = nil,
        maximumBufferBytes: UInt64? = nil,
        firstBlockTokenCount: Int? = nil,
        prefillPassTokens: Int? = nil,
        laterBlockTokenCount: Int = 0,
        additionalResidentBytes: UInt64 = 0
    ) throws -> (width: Int, stagingSlots: Int)? {
        func solve(stageTopK k: Int, doubleBuffered: Bool) throws -> Int? {
            try budgetPerLayerExpertSlabWidth(
                declaredBudgetBytes: declaredBudgetBytes,
                config: config,
                census: census,
                promptTokenCount: promptTokenCount,
                maximumNewTokens: maximumNewTokens,
                mlxCacheBytes: mlxCacheBytes,
                retainedHostBytes: retainedHostBytes,
                minimumWidth: minimumWidth,
                maximumWidth: maximumWidth,
                slabBytes: { width in
                    var sum: UInt64 = 0
                    for layout in layerLayouts {
                        let next = sum.addingReportingOverflow(
                            layout.reservedBytes(width: width))
                        guard !next.overflow else { return nil }
                        sum = next.partialValue
                    }
                    let stageSlots = preAttnStagingSlotCount(
                        stageTopK: k, slabWidth: width, maximumWidth: maximumWidth,
                        doubleBuffered: doubleBuffered)
                    let stageBytes = perLayerStagingReservedBytes(
                        layerLayouts: layerLayouts, stagingSlots: stageSlots)
                    let withStage = sum.addingReportingOverflow(stageBytes)
                    guard !withStage.overflow else { return nil }
                    return withStage.partialValue
                },
                largestArrayBytes: { width in
                    layerLayouts.map { $0.largestArrayBytes(width: width) }.max()
                },
                policy: policy,
                residencyCeilingBytes: residencyCeilingBytes,
                maximumBufferBytes: maximumBufferBytes,
                firstBlockTokenCount: firstBlockTokenCount,
                prefillPassTokens: prefillPassTokens,
                laterBlockTokenCount: laterBlockTokenCount,
                additionalResidentBytes: additionalResidentBytes)
        }
        guard stageTopK > 0 else {
            return try solve(stageTopK: 0, doubleBuffered: false).map { ($0, 0) }
        }
        let wDouble = try solve(stageTopK: stageTopK, doubleBuffered: true)
        let wSingle = try solve(stageTopK: stageTopK, doubleBuffered: false)
        if let wSingle, wDouble == nil || wSingle > wDouble! {
            let slots = preAttnStagingSlotCount(
                stageTopK: stageTopK, slabWidth: wSingle, maximumWidth: maximumWidth,
                doubleBuffered: false)
            return (wSingle, slots)
        }
        if let wDouble {
            let slots = preAttnStagingSlotCount(
                stageTopK: stageTopK, slabWidth: wDouble, maximumWidth: maximumWidth,
                doubleBuffered: true)
            return (wDouble, slots)
        }
        return try solve(stageTopK: 0, doubleBuffered: false).map { ($0, 0) }
    }

    /// Computes the monotone non-increasing `(width, stagingSlots)` target for
    /// a per-layer SLRU expert slab pool strictly before growing long-context
    /// KV buffers to `targetPositions`.
    ///
    /// Returns `nil` when even `minimumWidth` (with `0` staging slots) cannot
    /// fit alongside all pinned deterministic blocks, the output head, and the
    /// full memory plan at `targetPositions`, signalling a clean budget refusal
    /// before any larger KV tier is allocated.
    public static func perLayerSlabTargetForKVCapacity(
        targetPositions: Int,
        currentWidth: Int,
        currentStagingSlots: Int,
        declaredBudgetBytes: UInt64,
        config: DeepSeekV41Config,
        census: DeepSeekV4MemoryDial.Census,
        layerLayouts: [ExpertLayerLayout],
        promptTokenCount: Int,
        mlxCacheBytes: UInt64,
        retainedHostBytes: UInt64,
        minimumWidth: Int,
        maximumWidth: Int,
        stageTopK: Int,
        policy: Policy = currentPolicy,
        residencyCeilingBytes: UInt64? = nil,
        maximumBufferBytes: UInt64? = nil,
        firstBlockTokenCount: Int? = nil,
        prefillPassTokens: Int? = nil,
        laterBlockTokenCount: Int = 0,
        additionalResidentBytes: UInt64 = 0
    ) throws -> (width: Int, stagingSlots: Int)? {
        let effectivePositions = Swift.max(promptTokenCount, targetPositions)
        let effectiveNewTokens = Swift.max(1, effectivePositions - promptTokenCount + 1)
        guard let chosen = try selectPerLayerExpertSlabAndStaging(
            declaredBudgetBytes: declaredBudgetBytes,
            config: config,
            census: census,
            layerLayouts: layerLayouts,
            promptTokenCount: promptTokenCount,
            maximumNewTokens: effectiveNewTokens,
            mlxCacheBytes: mlxCacheBytes,
            retainedHostBytes: retainedHostBytes,
            minimumWidth: minimumWidth,
            maximumWidth: maximumWidth,
            stageTopK: stageTopK,
            policy: policy,
            residencyCeilingBytes: residencyCeilingBytes,
            maximumBufferBytes: maximumBufferBytes,
            firstBlockTokenCount: firstBlockTokenCount,
            prefillPassTokens: prefillPassTokens,
            laterBlockTokenCount: laterBlockTokenCount,
            additionalResidentBytes: additionalResidentBytes)
        else {
            return nil
        }
        return (
            width: Swift.min(currentWidth, chosen.width),
            stagingSlots: Swift.min(currentStagingSlots, chosen.stagingSlots)
        )
    }

    /// The widest per-layer SLRU expert slab width (`minimumWidth...maximumWidth`)
    /// that fits in `declaredBudgetBytes` **after** paying the pinning floor,
    /// every deterministic block (charged resident bytes after clean-mapping
    /// credit when active), and the output head, while also staying inside the
    /// device's `residencyCeilingBytes` (gross GPU bytes including clean-mapped
    /// dense weights) and `maximumBufferBytes`.
    ///
    /// Returns `nil` when even `minimumWidth` cannot fit alongside all
    /// deterministic blocks + output head — e.g. at the 3.41 GB product floor,
    /// on removable storage at 15 GB (zero clean-mapping credit), or under a
    /// tight budget — so dense blocks and the output head are never displaced
    /// by expert slab allocations.
    public static func budgetPerLayerExpertSlabWidth(
        declaredBudgetBytes: UInt64,
        config: DeepSeekV41Config,
        census: DeepSeekV4MemoryDial.Census,
        promptTokenCount: Int,
        maximumNewTokens: Int,
        mlxCacheBytes: UInt64,
        retainedHostBytes: UInt64,
        minimumWidth: Int,
        maximumWidth: Int,
        slabBytes: (Int) -> UInt64?,
        largestArrayBytes: ((Int) -> UInt64?)? = nil,
        policy: Policy = currentPolicy,
        residencyCeilingBytes: UInt64? = nil,
        maximumBufferBytes: UInt64? = nil,
        firstBlockTokenCount: Int? = nil,
        prefillPassTokens: Int? = nil,
        laterBlockTokenCount: Int = 0,
        additionalResidentBytes: UInt64 = 0
    ) throws -> Int? {
        guard minimumWidth >= 1, maximumWidth >= minimumWidth else { return nil }
        guard let minPoolBytes = slabBytes(minimumWidth) else { return nil }
        let minWithAdditional = minPoolBytes.addingReportingOverflow(additionalResidentBytes)
        guard !minWithAdditional.overflow, minWithAdditional.partialValue <= declaredBudgetBytes
        else {
            return nil
        }
        var chargedDense = PlanningUInt64Sum()
        for value in census.layerChargedResidentBytes { chargedDense.add(value) }
        var grossDense = PlanningUInt64Sum()
        for value in census.layerResidentBytes { grossDense.add(value) }
        guard !chargedDense.didOverflow, !grossDense.didOverflow else { return nil }
        let headBytes = census.globals.headResidentBytes
        let blockCount = census.layerReadBytes.count

        // Fix the prefill pass length to what the minimum slab width supports so
        // wider slab candidates remain monotone and never shrink prefill passes
        // just to buy extra expert slots.
        let fixedPass = try plan(
            declaredBudgetBytes: declaredBudgetBytes,
            config: config,
            promptTokenCount: promptTokenCount,
            maximumNewTokens: maximumNewTokens,
            expertPoolBytes: minPoolBytes,
            mlxCacheBytes: mlxCacheBytes,
            pinnedDeterministicBytes: 0,
            retainedHostBytes: retainedHostBytes,
            policy: policy,
            gatherStacksOperands: false,
            firstBlockTokenCount: firstBlockTokenCount,
            prefillPassTokens: prefillPassTokens,
            laterBlockTokenCount: laterBlockTokenCount
        ).prefillPassTokens

        func fits(_ width: Int) throws -> Bool {
            guard let poolBytes = slabBytes(width) else { return false }
            if let maximumBufferBytes, let largestArrayBytes {
                guard let largest = largestArrayBytes(width), largest <= maximumBufferBytes else {
                    return false
                }
            }
            let priced = try plan(
                declaredBudgetBytes: .max,
                config: config,
                promptTokenCount: promptTokenCount,
                maximumNewTokens: maximumNewTokens,
                expertPoolBytes: poolBytes,
                mlxCacheBytes: mlxCacheBytes,
                pinnedDeterministicBytes: 0,
                retainedHostBytes: retainedHostBytes,
                policy: policy,
                gatherStacksOperands: false,
                firstBlockTokenCount: firstBlockTokenCount,
                prefillPassTokens: fixedPass,
                laterBlockTokenCount: laterBlockTokenCount)
            guard let baseFloor = DeepSeekV41MemoryDialInputs.floor(pricing: priced, policy: policy),
                let pricedFloor = baseFloor.pricedForPinnedLayers(blockCount)
            else { return false }
            var footprint = PlanningUInt64Sum()
            footprint.add(pricedFloor.totalBytes)
            footprint.add(chargedDense.value)
            footprint.add(headBytes)
            footprint.add(additionalResidentBytes)
            guard !footprint.didOverflow, footprint.value <= declaredBudgetBytes else {
                return false
            }
            if let gpuCeiling = residencyCeilingBytes {
                var gpu = PlanningUInt64Sum()
                gpu.add(pricedFloor.totalBytes)
                gpu.add(grossDense.value)
                gpu.add(headBytes)
                gpu.add(additionalResidentBytes)
                guard !gpu.didOverflow, gpu.value <= gpuCeiling else { return false }
            }
            return true
        }

        guard try fits(minimumWidth) else { return nil }
        if try fits(maximumWidth) { return maximumWidth }
        var low = minimumWidth
        var high = maximumWidth
        while high - low > 1 {
            let mid = low + (high - low) / 2
            if try fits(mid) { low = mid } else { high = mid }
        }
        return low
    }

    // MARK: - DSpark (`mtp00..02`) Surplus Full-Residency Pricing

    /// Minimum post-backbone surplus required before auto-pinning `DSpark`
    /// (`10 GB`). Guarantees `DSpark` never activates on streamed budgets or
    /// tight full-residency budgets, and is always evicted before any Wave 3C-1
    /// backbone slab shedding.
    public static let dsparkMinimumSurplusBytes: UInt64 = 10_000_000_000

    /// Explicit byte breakdown of pinning `DSpark` (`mtp00..02`), derived from
    /// configuration geometry with zero device-model constants (`DECISIONS.md`
    /// entries 1 & 3).
    public struct DSparkMemoryBreakdown: Equatable, Sendable {
        /// Packed FP8 dense bytes across `mtp00..02` (clean-mappable when
        /// `mapsCleanDenseWeights == true`).
        public let densePackedBytes: UInt64
        /// Expanded E8M0 scale bytes across `mtp00..02` (always dirty).
        public let denseExpandedScaleBytes: UInt64
        /// Plain BF16/F32 tensors across `mtp00..02` (including `markov_head`
        /// and `confidence_head`; always dirty).
        public let plainTensorBytes: UInt64
        /// Full-bank `draftRoutedExpertCount` MXFP4 expert slabs across all
        /// draft stages (always dirty).
        public let routedExpertSlabBytes: UInt64
        /// Page-aligned sliding-window packed FP8 KV rings for all draft stages.
        public let windowKVBytes: UInt64
        /// `DeepSeekV41NativeDSpark` GPU scratch and multi-row routed buffers.
        public let scratchBytes: UInt64
        /// Metal library/pipeline runtime allowance for `DeepSeekV41NativeDSpark`.
        public let runtimeAllowanceBytes: UInt64
        /// Largest single Metal/MLX array allocated for `DSpark` (checked
        /// against `MTLDevice.maxBufferLength`).
        public let largestArrayBytes: UInt64
        /// Whether clean-mapping credit was applied to `densePackedBytes`.
        public let mapsCleanDenseWeights: Bool

        /// Charged (dirty) resident bytes counted against `declaredBudgetBytes`.
        public var chargedTotalBytes: UInt64 {
            let denseDirty = mapsCleanDenseWeights
                ? (denseExpandedScaleBytes &+ plainTensorBytes)
                : (densePackedBytes &+ denseExpandedScaleBytes &+ plainTensorBytes)
            return denseDirty &+ routedExpertSlabBytes &+ windowKVBytes
                &+ scratchBytes &+ runtimeAllowanceBytes
        }

        /// Gross physical/GPU resident bytes counted against `residencyCeilingBytes`.
        public var grossTotalBytes: UInt64 {
            densePackedBytes &+ denseExpandedScaleBytes &+ plainTensorBytes
                &+ routedExpertSlabBytes &+ windowKVBytes &+ scratchBytes &+ runtimeAllowanceBytes
        }
    }

    /// Computes the exact `DSpark` resident memory breakdown from `config`.
    public static func dsparkMemoryBreakdown(
        config: DeepSeekV41Config,
        mapsCleanDenseWeights: Bool
    ) -> DSparkMemoryBreakdown {
        let stages = config.numberOfDraftLayers
        guard stages > 0, config.draftBlockSize > 0 else {
            return DSparkMemoryBreakdown(
                densePackedBytes: 0, denseExpandedScaleBytes: 0, plainTensorBytes: 0,
                routedExpertSlabBytes: 0, windowKVBytes: 0, scratchBytes: 0,
                runtimeAllowanceBytes: 0, largestArrayBytes: 0,
                mapsCleanDenseWeights: mapsCleanDenseWeights)
        }
        let d = UInt64(config.hiddenSize)
        let hd = UInt64(config.attentionHeadDimension)
        let heads = UInt64(config.numberOfAttentionHeads)
        let qRank = UInt64(config.queryLowRank)
        let oGroups = UInt64(config.outputGroups)
        let oRank = UInt64(config.outputLowRank)
        let inter = UInt64(config.expertIntermediateSize)
        let sharedCount = UInt64(Swift.max(1, config.sharedExpertCount))
        let m = UInt64(config.hyperConnectionMultiplicity)
        let targets = UInt64(config.draftTargetLayerIDs.count)
        let vocab = UInt64(config.vocabularySize)
        let rank = UInt64(config.draftMarkovRank)
        let draftExperts = config.draftRoutedExpertCount

        var densePacked: UInt64 = 0
        var denseScales: UInt64 = 0
        var plainBytes: UInt64 = 0
        var largestArray: UInt64 = 0

        func addFP8(_ rows: UInt64, _ cols: UInt64) {
            let p = rows &* cols
            let s = rows &* (cols / 32)
            densePacked &+= p
            denseScales &+= s
            largestArray = Swift.max(largestArray, p)
        }
        func addPlain(_ bytes: UInt64) {
            plainBytes &+= bytes
            largestArray = Swift.max(largestArray, bytes)
        }

        let perStageMatrices: [(UInt64, UInt64)] = [
            (qRank, d),
            (heads &* hd, qRank),
            (hd, d),
            (oGroups &* oRank, (heads &* hd) / Swift.max(1, oGroups)),
            (d, oGroups &* oRank),
            (inter &* sharedCount, d),
            (d, inter &* sharedCount),
            (inter &* sharedCount, d),
        ]
        for stage in 0..<stages {
            for (r, c) in perStageMatrices { addFP8(r, c) }
            if stage == 0 {
                addFP8(d, targets &* d) // main_proj.weight
            }
            addPlain(heads &* 4) // attn_sink
            addPlain(qRank &* 2) // q_norm
            addPlain(hd &* 2) // kv_norm
            addPlain(d &* 2) // attn_norm
            addPlain(d &* 2) // ffn_norm
            addPlain(UInt64(draftExperts) &* d &* 2) // gate.weight
            addPlain(UInt64(draftExperts) &* 4) // gate.bias
            addPlain(UInt64(draftExperts) &* 4) // gate.bias_vl
            let hcFn = m &* (m &+ 2) &* m &* d &* 4
            let hcBase = m &* (m &+ 2) &* 4
            addPlain(hcFn); addPlain(hcFn)
            addPlain(hcBase); addPlain(hcBase)
            addPlain(3 * 4); addPlain(3 * 4)
            if stage == 0 {
                addPlain(d &* 2) // main_norm
            }
            if stage == stages - 1 {
                addPlain(d &* 2) // norm
                addPlain(vocab &* rank &* 2) // markov_head.embed
                addPlain(vocab &* rank &* 2) // markov_head.head
                addPlain((d &+ rank) &* 2) // confidence_head.proj
            }
        }

        // Exact page-aligned MXFP4 expert slab reservation matching `ExpertLayerLayout`.
        let pageSize = UInt64(CleanFileMapping.pageSize)
        func pageAligned(_ n: UInt64) -> UInt64 {
            guard n > 0 else { return 0 }
            return ((n &+ pageSize &- 1) / pageSize) &* pageSize
        }
        let expertPackedOne = (inter &* d) / 2
        let expertScaleOne = (inter &* d) / 32
        let perProjectionPacked = pageAligned(UInt64(draftExperts) &* expertPackedOne)
        let perProjectionScale = pageAligned(UInt64(draftExperts) &* expertScaleOne)
        let perStageExperts = 3 &* (perProjectionPacked &+ perProjectionScale)
        let routedSlabBytes = UInt64(stages) &* perStageExperts
        largestArray = Swift.max(largestArray, perProjectionPacked)

        let windowKV = DeepSeekV41NativeDSpark.windowKVBytes(config: config)
        let scratch = DeepSeekV41NativeDSpark.scratchBytes(config: config)
        let runtimeAllowance = DeepSeekV41NativeDSpark.runtimeAllowanceBytes

        return DSparkMemoryBreakdown(
            densePackedBytes: densePacked,
            denseExpandedScaleBytes: denseScales,
            plainTensorBytes: plainBytes,
            routedExpertSlabBytes: routedSlabBytes,
            windowKVBytes: windowKV,
            scratchBytes: scratch,
            runtimeAllowanceBytes: runtimeAllowance,
            largestArrayBytes: largestArray,
            mapsCleanDenseWeights: mapsCleanDenseWeights)
    }

    /// Charged (dirty) bytes required to keep `DSpark` (`mtp00..02`) resident
    /// (clean-mapped dense dirty bytes + routed expert slabs + `DSpark` window
    /// KV + scratch + Metal runtime allowance).
    public static func dsparkResidentBytes(
        config: DeepSeekV41Config,
        mapsCleanDenseWeights: Bool
    ) -> UInt64 {
        dsparkMemoryBreakdown(config: config, mapsCleanDenseWeights: mapsCleanDenseWeights)
            .chargedTotalBytes
    }

    /// Gross GPU working-set bytes required to keep `DSpark` (`mtp00..02`) resident.
    public static func dsparkGrossResidentBytes(config: DeepSeekV41Config) -> UInt64 {
        dsparkMemoryBreakdown(config: config, mapsCleanDenseWeights: false).grossTotalBytes
    }

    /// Computes post-backbone budget & GPU residency surpluses at full-bank
    /// residency (`perLayerSlabWidth == totalExperts`) and returns whether
    /// `DSpark` qualifies for auto-pinning:
    /// `perLayerSlab == totalExperts && surplus >= max(10_000_000_000, dsparkRequiredBytes)`.
    ///
    /// Returns `false` unconditionally whenever `perLayerSlabWidth < totalExperts`
    /// (streamed runs), `config.numberOfDraftLayers == 0`, or surplus falls below
    /// `max(minimumSurplusBytes, dsparkRequiredBytes)` on either `declaredBudgetBytes`
    /// or `residencyCeilingBytes`.
    public static func shouldPinDSpark(
        perLayerSlabWidth: Int,
        totalExperts: Int,
        declaredBudgetBytes: UInt64,
        config: DeepSeekV41Config,
        census: DeepSeekV4MemoryDial.Census,
        layerLayouts: [ExpertLayerLayout],
        promptTokenCount: Int,
        maximumNewTokens: Int,
        mlxCacheBytes: UInt64,
        retainedHostBytes: UInt64,
        mapsCleanDenseWeights: Bool,
        policy: Policy = currentPolicy,
        residencyCeilingBytes: UInt64? = nil,
        maximumBufferBytes: UInt64? = nil,
        firstBlockTokenCount: Int? = nil,
        prefillPassTokens: Int? = nil,
        laterBlockTokenCount: Int = 0,
        additionalResidentBytes: UInt64 = 0,
        minimumSurplusBytes: UInt64 = dsparkMinimumSurplusBytes
    ) throws -> Bool {
        guard config.numberOfDraftLayers > 0,
            config.draftBlockSize > 0,
            totalExperts > 0,
            perLayerSlabWidth >= totalExperts
        else { return false }

        let breakdown = dsparkMemoryBreakdown(
            config: config, mapsCleanDenseWeights: mapsCleanDenseWeights)
        guard breakdown.chargedTotalBytes > 0 else { return false }
        if let maximumBufferBytes, breakdown.largestArrayBytes > maximumBufferBytes {
            return false
        }

        var fullSlabBytes: UInt64 = 0
        for layout in layerLayouts {
            let next = fullSlabBytes.addingReportingOverflow(
                layout.reservedBytes(width: totalExperts))
            guard !next.overflow else { return false }
            fullSlabBytes = next.partialValue
        }
        var chargedDense = PlanningUInt64Sum()
        for value in census.layerChargedResidentBytes { chargedDense.add(value) }
        var grossDense = PlanningUInt64Sum()
        for value in census.layerResidentBytes { grossDense.add(value) }
        guard !chargedDense.didOverflow, !grossDense.didOverflow else { return false }
        let headBytes = census.globals.headResidentBytes
        let blockCount = census.layerReadBytes.count

        let priced = try plan(
            declaredBudgetBytes: .max,
            config: config,
            promptTokenCount: promptTokenCount,
            maximumNewTokens: maximumNewTokens,
            expertPoolBytes: fullSlabBytes,
            mlxCacheBytes: mlxCacheBytes,
            pinnedDeterministicBytes: 0,
            retainedHostBytes: retainedHostBytes,
            policy: policy,
            gatherStacksOperands: false,
            firstBlockTokenCount: firstBlockTokenCount,
            prefillPassTokens: prefillPassTokens,
            laterBlockTokenCount: laterBlockTokenCount)
        guard let baseFloor = DeepSeekV41MemoryDialInputs.floor(pricing: priced, policy: policy),
            let pricedFloor = baseFloor.pricedForPinnedLayers(blockCount)
        else { return false }

        var backboneDirty = PlanningUInt64Sum()
        backboneDirty.add(pricedFloor.totalBytes)
        backboneDirty.add(chargedDense.value)
        backboneDirty.add(headBytes)
        backboneDirty.add(additionalResidentBytes)
        guard !backboneDirty.didOverflow, declaredBudgetBytes > backboneDirty.value else {
            return false
        }
        let budgetSurplus = declaredBudgetBytes - backboneDirty.value
        let requiredDirtySurplus = Swift.max(minimumSurplusBytes, breakdown.chargedTotalBytes)
        guard budgetSurplus >= requiredDirtySurplus else { return false }

        if let gpuCeiling = residencyCeilingBytes {
            var backboneGross = PlanningUInt64Sum()
            backboneGross.add(pricedFloor.totalBytes)
            backboneGross.add(grossDense.value)
            backboneGross.add(headBytes)
            backboneGross.add(additionalResidentBytes)
            guard !backboneGross.didOverflow, gpuCeiling > backboneGross.value else {
                return false
            }
            let gpuSurplus = gpuCeiling - backboneGross.value
            let requiredGrossSurplus = Swift.max(minimumSurplusBytes, breakdown.grossTotalBytes)
            guard gpuSurplus >= requiredGrossSurplus else { return false }
        }
        return true
    }

    /// Exactly what a bounded V4.1 run retains, from the configuration and the
    /// request — never from a measurement, so a compatible artifact with a
    /// wider window or a longer context raises the requirement before it runs.
    ///
    /// Four caches, and the reason each is the size it is:
    ///
    /// - the **sliding-window ring**, `window_size x (head_dim + head_dim / 32)`
    ///   packed FP8 E4M3FN + E8M0 bytes (`528 B/row` for `head_dim = 512`), on
    ///   every block. It is a ring, so it does not grow with the context;
    /// - the **main KV** latents, `head_dim / 2 + head_dim / 16` packed
    ///   FP4 E2M1 + E4M3FN bytes per row (`288 B/row` for `head_dim = 512`), on
    ///   the `kv_source_layers` **only** — every other block reads the most
    ///   recent owner's cache and holds none of its own. An encoder source at
    ///   `compress_ratio` 2 holds one entry per two positions; the decoder
    ///   source at 1 holds one per position;
    /// - the **indexer keys** beside them, `index_head_dim / 2 + index_head_dim / 32`
    ///   packed FP4 E2M1 + E8M0 bytes per row (`68 B/row` for `index_head_dim = 128`),
    ///   also held in blocks of ``DeepSeekV41CompressedRows/defaultBlockRows``;
    /// - the compressor's **partial group**, `ratio x head_dim` float32 twice
    ///   (the latent and its score), on the ratio-2 sources.
    ///
    /// `widestBlock` is what one pass replaces at once on the block that
    /// replaces most: a pass rebuilds its ring and its partial group, and
    /// appends to both its main KV and its index keys in blocks of
    /// ``DeepSeekV41CompressedRows/defaultBlockRows`` rows, so both copies are
    /// bounded by one block whatever the context.
    public static func stateBytes(
        config: DeepSeekV41Config,
        promptTokenCount: Int,
        maximumNewTokens: Int
    ) throws -> (total: UInt64, widestBlock: UInt64) {
        guard promptTokenCount >= 1, maximumNewTokens >= 1 else {
            throw DeepSeekV41Error.configuration(
                "a bounded V4.1 run needs at least one prompt token and one new token")
        }
        guard config.attentionHeadDimension > 0,
            config.attentionHeadDimension.isMultiple(of: DeepSeekV41PackedKV.windowBlockSize),
            config.indexHeadDimension > 0,
            config.indexHeadDimension.isMultiple(of: DeepSeekV41PackedKV.indexKeyBlockSize)
        else {
            throw DeepSeekV41Error.configuration(
                "V4.1 attention headDimension (\(config.attentionHeadDimension)) and "
                    + "indexHeadDimension (\(config.indexHeadDimension)) must be positive "
                    + "multiples of 32 for packed KV caches")
        }
        let reached = promptTokenCount.addingReportingOverflow(maximumNewTokens - 1)
        guard !reached.overflow,
            UInt64(reached.partialValue) <= UInt64(config.maximumPositionCount)
        else {
            throw DeepSeekV41Error.configuration(
                "\(promptTokenCount) + \(maximumNewTokens) - 1 positions exceed the verified "
                    + "V4.1 position limit \(config.maximumPositionCount)")
        }
        let positions = UInt64(reached.partialValue)
        let headDimension = UInt64(config.attentionHeadDimension)
        let windowRowBytes = UInt64(
            DeepSeekV41PackedKV.windowRowBytes(headDimension: config.attentionHeadDimension))
        let compressedRowBytes = UInt64(
            DeepSeekV41PackedKV.compressedRowBytes(headDimension: config.attentionHeadDimension))
        let indexKeyRowBytes = UInt64(
            DeepSeekV41PackedKV.indexKeyRowBytes(indexHeadDimension: config.indexHeadDimension))
        var total = PlanningUInt64Sum()
        var widest: UInt64 = 0
        for block in 0..<config.numberOfLayers {
            var perBlock = PlanningUInt64Sum()
            var replaced = PlanningUInt64Sum()
            // The ring, on every block: bounded by the window, not the context.
            let ring = UInt64(config.slidingWindow) * windowRowBytes
            perBlock.add(ring)
            replaced.add(ring)
            let ratio = try config.compressionRatio(block: block)
            if ratio > 0, config.keyValueSourceLayers.contains(block) {
                let rows = (positions + UInt64(ratio) - 1) / UInt64(ratio)
                perBlock.add(rows * compressedRowBytes)
                perBlock.add(rows * indexKeyRowBytes)
                let blockRows = min(rows, UInt64(DeepSeekV41CompressedRows.defaultBlockRows))
                replaced.add(blockRows * compressedRowBytes)
                replaced.add(blockRows * indexKeyRowBytes)
                if ratio > 1 {
                    // The partial group: the latent and its gate score, both
                    // float32, both `ratio` entries wide.
                    perBlock.add(2 * UInt64(ratio) * headDimension * 4)
                    replaced.add(2 * UInt64(ratio) * headDimension * 4)
                }
            }
            guard !perBlock.didOverflow, !replaced.didOverflow else {
                throw DeepSeekV41Error.configuration(
                    "the V4.1 generation state of block \(block) exceeds UInt64.max")
            }
            widest = max(widest, replaced.value)
            total.add(perBlock.value)
        }
        guard !total.didOverflow else {
            throw DeepSeekV41Error.configuration(
                "the V4.1 generation state exceeds UInt64.max")
        }
        return (total.value, widest)
    }
}

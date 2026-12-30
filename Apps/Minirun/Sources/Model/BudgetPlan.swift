import Foundation
import MinirunKit
import MinirunRunners
import ModelAdapters
import StorageCore

/// The per-model arithmetic the memory dial is drawn from.
///
/// Every field here is a byte count that came from somewhere nameable, and
/// `provenance` says where. That matters because the dial's refusal card quotes
/// these numbers back to the operator as the reason a configuration was
/// refused, and a refusal argued from a guess would be worse than no refusal.
///
/// ## The census is the profile
///
/// This type used to carry five loose scalars — a widest layer, a reserve, a
/// staged-pair peak, an expert size, a hot-set slot count — and the dial did its
/// own arithmetic over them. That arithmetic predated ``MemoryDialPlanner`` and
/// disagreed with it in the way that matters most: it had **no pinned tier at
/// all**, so every byte of budget above the staged pair went to a hot set and
/// then to free, and dragging the slider up appeared to buy nothing but empty
/// space. The planner's derived ladder says the opposite — every byte of surplus
/// below full deterministic residency buys pinned layers, at 1.000 bytes saved
/// per resident byte, and free only grows once all 93 layers are held.
///
/// So the profile now carries the planner's own input, an ``ArtifactCensus``,
/// and every scalar the screens used to store is derived from it. There is one
/// ladder, in one place, and the dial cannot disagree with the run.
struct MemoryProfile: Equatable, Sendable {

    enum Provenance: String, Sendable {
        /// Re-derived from the container headers on disk. Rendered mono.
        case measured
        /// Read out of the published `index.json`, unverified. Rendered italic.
        case declaredByIndex
        /// No revision-matched geometry or run record exists. Zero-valued
        /// fields in this profile are absence, not a measurement.
        case unknown

        var isVerified: Bool { self == .measured }
    }

    /// What the artifact is, in the form the planner reasons about: the stored
    /// and widened size of every deterministic blob, the globals bundle, and the
    /// routed-expert geometry.
    let census: ArtifactCensus
    /// The stated routed-expert pool. Part of the working floor, and not part of
    /// anything the dial can pin.
    let expertPoolBytes: UInt64
    /// KV, session, MLX's own cache and process overhead.
    let workingSetReserveBytes: UInt64
    /// A conservative product safety boundary that may be stricter than the
    /// arithmetic floor. Unlike the field below, this is not presented as a
    /// completed run record.
    let requiredMinimumBudgetBytes: UInt64?
    /// The smallest budget under which this model is ON RECORD as having run.
    /// Nil means no run exists; the dial then refuses at the arithmetic floor.
    let onRecordMinimumBudgetBytes: UInt64?
    let provenance: Provenance

    /// The streamed DeepSeek ladder's own input, when this profile describes
    /// one of those models.
    ///
    /// Neither V4 nor V4.1 can be described by ``ArtifactCensus``: that type
    /// derives resident and saved from one array, and a pinned unit of either
    /// holds more than it stops reading — ~1.031× for a V4 layer
    /// (`docs/design/v4-memory-dial.md` §3.1) and ~1.028× for a V4.1 block,
    /// both because the loaded form carries an expanded FP8 scale grid. So they
    /// carry the kit's second census beside the first rather than being squeezed
    /// through it, and every ladder question below is answered from this field.
    /// Nil for every other model, and nil for an artifact whose manifests have
    /// not been read yet.
    ///
    /// The field is not named after V4 because it is not V4's: the ladder rules
    /// in ``DeepSeekV4MemoryDial`` are about a storage-native decode rather than
    /// about one checkpoint, and V4.1 rides them with its own census.
    let deepSeekLadder: DeepSeekV4MemoryDialInputs.ArtifactProfile?
    /// Qwen4's rung ladder at one conversation's length, when this profile
    /// describes Qwen4 (``Qwen4DialProfile``). Nil for every other model.
    let qwen4: Qwen4DialProfile?
    /// GGML rung ladder at one conversation's length, when this profile
    /// describes a GSQ-RCO GGML container (``GGMLDialProfile``). Nil otherwise.
    let ggml: GGMLDialProfile?

    init(
        census: ArtifactCensus,
        expertPoolBytes: UInt64,
        workingSetReserveBytes: UInt64,
        requiredMinimumBudgetBytes: UInt64?,
        onRecordMinimumBudgetBytes: UInt64?,
        provenance: Provenance,
        deepSeekLadder: DeepSeekV4MemoryDialInputs.ArtifactProfile? = nil,
        qwen4: Qwen4DialProfile? = nil,
        ggml: GGMLDialProfile? = nil
    ) {
        self.census = census
        self.expertPoolBytes = expertPoolBytes
        self.workingSetReserveBytes = workingSetReserveBytes
        self.requiredMinimumBudgetBytes = requiredMinimumBudgetBytes
        self.onRecordMinimumBudgetBytes = onRecordMinimumBudgetBytes
        self.provenance = provenance
        self.deepSeekLadder = deepSeekLadder
        self.qwen4 = qwen4
        self.ggml = ggml
    }

    /// Qwen4's profile: nothing but the ladder. The floor rung's plan at the
    /// conversation's length is the boundary the dial refuses below, so the
    /// refusal threshold every screen reads is the run's own.
    static func forQwen4(_ dial: Qwen4DialProfile, provenance: Provenance = .measured) -> MemoryProfile {
        MemoryProfile(
            census: CatalogFixtures.unknownGeometryCensus, expertPoolBytes: 0,
            workingSetReserveBytes: 0,
            requiredMinimumBudgetBytes: dial.floorBytes, onRecordMinimumBudgetBytes: nil,
            provenance: provenance, qwen4: dial)
    }

    /// GGML GSQ-RCO profile backed directly by ``GGMLDialLadder``. The floor
    /// rung's plan at the conversation's length is the exact refusal boundary.
    static func forGGML(
        _ dial: GGMLDialProfile, provenance: Provenance = .measured
    ) -> MemoryProfile {
        MemoryProfile(
            census: CatalogFixtures.unknownGeometryCensus, expertPoolBytes: 0,
            workingSetReserveBytes: 0,
            requiredMinimumBudgetBytes: dial.floorBytes, onRecordMinimumBudgetBytes: nil,
            provenance: provenance, ggml: dial)
    }

    /// The planner's floor, built from this profile's own terms.
    var floor: WorkingSetFloor {
        WorkingSetFloor(
            widestResidentLayerBytes: census.layerResidentBytes.max() ?? 0,
            expertPoolBytes: expertPoolBytes,
            workingReserveBytes: workingSetReserveBytes)
    }

    /// The widest deterministic layer as it is STORED, in BF16.
    var widestDeterministicLayerStoredBytes: UInt64 { census.layerStoredBytes.max() ?? 0 }

    /// BF16 → float32. Widening is a correctness requirement, not a choice:
    /// it is what makes this device's arithmetic match the reference.
    var widenedResidentBytes: UInt64 { census.layerResidentBytes.max() ?? 0 }

    /// The arithmetic floor: the widest widened layer, the expert pool, and the
    /// working reserve. Below this the model cannot be resident at all.
    ///
    /// The expert pool is in here now and was not before. That was a real gap,
    /// not a rounding difference: a floor that omits a term the run allocates is
    /// a floor the run can walk through.
    var arithmeticFloorBytes: UInt64 { floor.totalBytes }

    /// What the dial actually refuses below.
    ///
    /// The arithmetic floor is the exact sum of known live terms. A product
    /// safety boundary may deliberately sit above it; the historical on-record
    /// minimum remains separate evidence rather than silently weakening either
    /// requirement.
    var refusalThresholdBytes: UInt64 {
        max(
            arithmeticFloorBytes,
            max(requiredMinimumBudgetBytes ?? 0, onRecordMinimumBudgetBytes ?? 0))
    }

    var layerCount: Int {
        ggml?.ladder.numberOfLayers
            ?? qwen4?.ladder.config.numberOfLayers
            ?? deepSeekLadder?.layerCount ?? census.layerStoredBytes.count
    }
    var routedLayerCount: Int { census.moeLayerCount }
    var denseLayerCount: Int { max(0, layerCount - routedLayerCount) }
    /// One expert as stored — the granularity a hot set would pin at.
    var expertStoredBytes: UInt64 { census.expertStrideBytes }
    /// Every deterministic blob, as written. What full residency costs.
    var deterministicStoredBytes: UInt64 { census.deterministicStoredBytes }

    /// The largest stored layer that can ever be *staged*.
    ///
    /// Layer 0 is excluded because nothing precedes it: it has no pair to hide
    /// behind and is read inline whenever it is not pinned. Every read-ahead
    /// record since the feature existed reports exactly that one structural
    /// miss.
    var stagedPairPeakBytes: UInt64 { census.layerStoredBytes.dropFirst().max() ?? 0 }

    /// The budgets at which the plan changes — the floor, then each successive
    /// prefix of the ranked ladder. The dial's presets are chosen out of these
    /// so a preset lands on a boundary that means something.
    ///
    /// Both branches ask a planner in the kit; neither computes a ladder here.
    /// That is the property the K3 relocation was for, and V4 keeps it: the
    /// screen cannot arrive at a boundary the run would not.
    var snapPoints: [UInt64] { snapPoints(residencyCeilingBytes: nil) }

    /// The same points on a device whose GPU keeps at most
    /// `residencyCeilingBytes` resident: a routed-expert point above it is not
    /// one any budget reaches there.
    /// `includingExpertRungs: false` stops at the last deterministic rung.
    func snapPoints(residencyCeilingBytes: UInt64?, includingExpertRungs: Bool = true)
        -> [UInt64]
    {
        if let ggml {
            let points = includingExpertRungs ? ggml.snapPoints : ggml.deterministicSnapPoints
            let filtered: [GGMLDialSnapPoint]
            if let ceiling = residencyCeilingBytes {
                filtered = points.filter { (point: GGMLDialSnapPoint) -> Bool in
                    point.bytes <= ceiling
                }
            } else {
                filtered = points
            }
            return filtered.map { (point: GGMLDialSnapPoint) -> UInt64 in point.bytes }
        }
        if let qwen4 {
            return qwen4.snapPoints
                .filter { includingExpertRungs || $0.rung != .everything }
                .map(\.bytes)
        }
        if let ladder = deepSeekLadder {
            return DeepSeekV4MemoryDial.snapPoints(
                census: ladder.census, floor: ladder.floor,
                residencyCeilingBytes: residencyCeilingBytes,
                includingExpertRungs: includingExpertRungs)
        }
        return MemoryDialPlanner.snapPoints(
            census: census, floor: floor, includingExpertRungs: includingExpertRungs)
    }

    /// Whether this ladder holds every routed expert on a device whose GPU
    /// keeps at most `residencyCeilingBytes` resident, from the kit planner
    /// that owns the ladder.
    func fullExpertResidency(residencyCeilingBytes: UInt64?) -> FullExpertResidency {
        if let ggml {
            if let full = ggml.holdsAllExpertsSnapPoint {
                if let ceiling = residencyCeilingBytes, full.bytes > ceiling {
                    return .aboveResidencyCeiling(
                        requiredBytes: full.bytes, ceilingBytes: ceiling)
                }
                return .reachable(budgetBytes: full.bytes)
            }
            return .noExpertRungs
        }
        if let ladder = deepSeekLadder {
            return DeepSeekV4MemoryDial.fullExpertResidency(
                census: ladder.census, floor: ladder.floor,
                residencyCeilingBytes: residencyCeilingBytes)
        }
        return MemoryDialPlanner.fullExpertResidency(census: census, floor: floor)
    }

    /// The smallest budget at which the ladder reaches an expert at all: full
    /// deterministic residency plus the globals bundle plus a hot set. Quoted so
    /// an empty hot-set tier can say *why* it is empty rather than just being
    /// empty.
    var firstExpertBudgetBytes: UInt64 {
        let points = snapPoints
        // The ladder is layers (93), then the globals bundle, then a hot set —
        // so the first budget that could pin an expert is one step past the
        // globals bundle, which is the last point `snapPoints` reports when no
        // measured hot set is offered.
        return points.last ?? arithmeticFloorBytes
    }
}

/// The read-ahead pair decision, and the storage layer's own sentence for a
/// refusal of it.
///
/// The struct that used to be here mirrored `DeterministicReadAhead.Decision`
/// field for field, by hand, with a comment saying so. It is now the kit's own
/// type — `MemoryDialPlanner`'s pair schedule — so "Show the arithmetic"
/// discloses the same values the planner used rather than a transcription of
/// them.
typealias ReadAheadDecision = ReadAheadPairSchedule.Decision

extension ReadAheadPairSchedule.Decision {
    /// The `StorageCoreError` a refusal produces downstream, spelled the way the
    /// storage layer spells it.
    var refusalError: StorageCoreError {
        .invalidArgument(
            "read-ahead budget \(MRFormat.bytesDecimal(budgetBytes)) is below the "
                + "\(MRFormat.bytesDecimal(requiredBytes)) required to hold layer "
                + "\(residentLayer) resident (\(MRFormat.bytesDecimal(residentBytes))) while "
                + "staging layer \(stagedLayer) (\(MRFormat.bytesDecimal(stagedBytes))) with a "
                + "\(MRFormat.bytesDecimal(reserveBytes)) reserve")
    }
}

/// Why a stated budget was refused. Each case carries the numbers its sentence
/// needs; none of them is ever resolved by clamping the budget.
enum BudgetRefusal: Equatable, Sendable {
    /// Below the arithmetic floor — the layer cannot be made resident.
    case belowArithmeticFloor(required: UInt64, stated: UInt64)
    /// Above the arithmetic floor, but below the smallest budget any run of
    /// this model has been made at.
    case belowOnRecordMinimum(minimum: UInt64, stated: UInt64)
    /// Above the calculated floor, but below a conservative product safety
    /// boundary established from observed process memory.
    case belowRequiredMinimum(minimum: UInt64, stated: UInt64)
    /// The device cannot offer the floor at all.
    case aboveDeviceCeiling(ceiling: UInt64, stated: UInt64)

    var deficitBytes: UInt64 {
        switch self {
        case .belowArithmeticFloor(let required, let stated):
            return required > stated ? required - stated : 0
        case .belowOnRecordMinimum(let minimum, let stated):
            return minimum > stated ? minimum - stated : 0
        case .belowRequiredMinimum(let minimum, let stated):
            return minimum > stated ? minimum - stated : 0
        case .aboveDeviceCeiling(let ceiling, let stated):
            return stated > ceiling ? stated - ceiling : 0
        }
    }

    /// What raising to would clear this refusal.
    var suggestedBudgetBytes: UInt64? {
        switch self {
        case .belowArithmeticFloor(let required, _): return required
        case .belowOnRecordMinimum(let minimum, _): return minimum
        case .belowRequiredMinimum(let minimum, _): return minimum
        case .aboveDeviceCeiling: return nil
        }
    }

    /// The notice above the composer of a chat whose memory is out of
    /// range. Use sets the value only when the person taps it.
    func chatNotice(device: String) -> UserNotice {
        switch self {
        case .belowArithmeticFloor(let minimum, _), .belowOnRecordMinimum(let minimum, _),
            .belowRequiredMinimum(let minimum, _):
            return UserNotice.chatNeedsMemory(atLeast: minimum).with(details: diagnostic)
        case .aboveDeviceCeiling(let ceiling, _):
            return UserNotice.deviceHas(ceiling, device: device).with(details: diagnostic)
        }
    }

    /// The same notice under the memory dial, which names the model rather
    /// than the chat.
    func dialNotice(device: String) -> UserNotice {
        switch self {
        case .belowArithmeticFloor(let minimum, _), .belowOnRecordMinimum(let minimum, _),
            .belowRequiredMinimum(let minimum, _):
            return UserNotice.modelNeedsMemory(atLeast: minimum).with(details: diagnostic)
        case .aboveDeviceCeiling(let ceiling, _):
            return UserNotice.deviceHas(ceiling, device: device).with(details: diagnostic)
        }
    }

    /// The numbers, for Copy Details.
    var diagnostic: String {
        switch self {
        case .belowArithmeticFloor(let required, let stated):
            return "memory \(stated) B is below the arithmetic minimum \(required) B"
        case .belowOnRecordMinimum(let minimum, let stated):
            return "memory \(stated) B is below the minimum on record \(minimum) B"
        case .belowRequiredMinimum(let minimum, let stated):
            return "memory \(stated) B is below the required minimum \(minimum) B"
        case .aboveDeviceCeiling(let ceiling, let stated):
            return "memory \(stated) B is above the device ceiling \(ceiling) B"
        }
    }

    func runError(model: ModelID) -> RunError {
        switch self {
        case .belowArithmeticFloor(let required, let stated):
            return .budgetBelowMinimum(declared: stated, minimum: required, model: model)
        case .belowOnRecordMinimum(let minimum, let stated),
            .belowRequiredMinimum(let minimum, let stated):
            return .budgetBelowMinimum(declared: stated, minimum: minimum, model: model)
        case .aboveDeviceCeiling(let ceiling, let stated):
            return .pinPlanInvalid(
                "the stated budget \(stated) exceeds the device ceiling \(ceiling)")
        }
    }
}

/// A saved read-ahead value that this product cannot honour.
///
/// The wire type remains `Int?`, so an older conversation can contain a depth
/// that a previous UI offered. Preserving that value is important: silently
/// rewriting it would make the document claim a different run. The current
/// product instead refuses it before planning and offers an explicit recovery
/// choice in the dial.
struct ReadAheadRefusal: Equatable, Sendable {
    let requestedDepth: Int

    var message: String {
        notice.text
    }

    /// Above the composer, and in the dial's place. Use Automatic restates
    /// the setting; nothing changes it by itself.
    var notice: UserNotice {
        UserNotice(
            "This chat's read-ahead setting is no longer available.",
            action: .useAutomaticReadAhead, details: namedError)
    }

    var namedError: String {
        "deterministicReadAheadLayers=\(requestedDepth) is outside the supported range 0...1"
    }
}

/// What the read-ahead control states, and what that means in layers.
///
/// The app used to offer a stepper over `Int?` and label nil "unset — the
/// runner's own default". That was opaque in the way only a technically true
/// label can be — it named a default without saying what the default *was* —
/// and since spec v0.6.19 it was also stale: both prefetchers default **on**
/// wherever a budget is stated. So the control now states the two product
/// choices the runtime can honour: Auto (one layer) and Off (serial). The
/// explicit case remains only so an older persisted value can be preserved and
/// either honoured at depth one or refused visibly rather than clamped.
///
/// The wire form is unchanged and still `Int?`, because the knob the runner
/// takes is unchanged: nil is "the runner decides", and nil is a different
/// statement from 0.
enum ReadAheadSetting: Equatable, Sendable {
    /// The knob is not set. The runner prefetches, which is its default.
    case auto
    /// Explicitly zero: serial. The condition every pre-v0.6.19 measurement was
    /// taken under, which is the reason to keep it reachable at all.
    case off
    /// A depth stored by an older build or supplied through the request seam.
    case explicit(Int)

    /// What the runner's default does, in layers. One, per spec v0.6.19.
    static let automaticDepth = 1
    static let supportedDepths = 0...automaticDepth

    init(_ knob: Int?) {
        switch knob {
        case nil: self = .auto
        case 0: self = .off
        case let depth?: self = .explicit(depth)
        }
    }

    /// The value that travels in `RunKnobs.deterministicReadAheadLayers`.
    var knobValue: Int? {
        switch self {
        case .auto: return nil
        case .off: return 0
        case .explicit(let depth): return depth
        }
    }

    /// The depth the dial should draw, which is what the run will actually do.
    var effectiveDepth: Int {
        switch self {
        case .auto: return Self.automaticDepth
        case .off: return 0
        case .explicit(let depth): return depth
        }
    }

    /// Whether K3's product runtime and memory planner can honour this exact
    /// value. Nil/Auto resolves to depth one, so it is covered by the same gate.
    var isProductSupported: Bool {
        Self.supportedDepths.contains(effectiveDepth)
    }

    var refusal: ReadAheadRefusal? {
        isProductSupported ? nil : ReadAheadRefusal(requestedDepth: effectiveDepth)
    }

    var title: String {
        switch self {
        case .auto: return "Automatic"
        case .off: return "Off"
        case .explicit(1): return "On"
        case .explicit: return "Unavailable"
        }
    }

    var explanation: String {
        switch self {
        case .auto:
            return "Prepares the next layer while the current layer is processed. Recommended "
                + "for most storage."
        case .off:
            return "Reads one layer at a time. This can help troubleshoot storage, but is "
                + "usually slower."
        case .explicit(1):
            return "Prepares exactly one layer while the current layer is processed."
        case .explicit(let depth):
            return ReadAheadRefusal(requestedDepth: depth).message
        }
    }
}

/// The model-specific execution contract drawn by the memory dial.
///
/// K3 turns surplus into a concrete ``PinPlan``. The streamed DeepSeek models
/// have a different lifecycle: weights stream and the causal cache is replaced
/// one layer at a time beneath a hard process ceiling. Keeping those strategies
/// explicit is what stops such a chat from being described as a one-layer K3
/// artifact.
struct BudgetPlan: Equatable, Sendable {

    enum Strategy: Equatable, Sendable {
        case residency
        case boundedLayerStreaming
        /// Qwen4: whole classes of weights held by rung, the rest streamed,
        /// and what is left over holding a longer conversation.
        case rungLadder
    }

    /// The models whose dial draws a bounded streaming envelope rather than a
    /// residency plan over a widened census.
    ///
    /// V4.1 is in here and was not: without it the plan fell through to K3's
    /// residency rules over a census of one zero-sized layer, every preset
    /// collapsed onto the 3.4 GB floor, and a Mac chat streamed all forty blocks
    /// every token while the ladder that would have pinned them was never
    /// consulted. The two models share the strategy because they share the
    /// lifecycle, not because they share a checkpoint.
    static let streamedModels: Set<ModelID> = [.deepseekV4Flash, .deepseekV41Flash]

    /// The GSQ-RCO models executed by the native Metal GGML runners.
    static let ggmlModels: Set<ModelID> = [.qwen4_35BA3B_GSQRCO, .deepseekV41Flash_GSQRCO]

    let model: ModelID
    let modelName: String
    let profile: MemoryProfile
    /// The stated budget. Never derived from anything; the operator says it.
    let budgetBytes: UInt64
    /// The response horizon whose first-fill and later-token reuse the plan
    /// describes. It must be the same value the eventual `RunRequest` carries.
    let maximumNewTokens: Int
    /// `os_proc_available_memory()`, or physical RAM on the Mac.
    let deviceCeilingBytes: UInt64
    /// The most of a plan this device's GPU keeps resident: the smaller of
    /// Metal's recommended working set and MLX's memory limit, read on the
    /// device (`GPUResidencyLimits`). The routed-expert rungs stay under it;
    /// nothing else consults it. Nil: no ceiling beyond the budget.
    let residencyCeilingBytes: UInt64?
    let readAheadDepth: Int
    let strategy: Strategy
    /// Non-nil only for a K3-style residency plan whose saved depth cannot be
    /// represented by the runtime's measured 0/1 schedule.
    let readAheadRefusal: ReadAheadRefusal?

    /// The residency plan for this budget, from whichever kit planner owns this
    /// model's ladder.
    ///
    /// V4 used to have none, and that was true when it was written: a stated
    /// budget above the 2 GB product floor bought a 512 MiB MLX cache and
    /// nothing else. Since the V4 memory dial merged, a stated V4 budget pins
    /// deterministic layers out of its own headroom, so the plan exists for
    /// both strategies and the tiers below read it for both.
    let pinPlan: PinPlan?
    /// Qwen4's plan at this budget: the rung the run takes for this
    /// conversation, from the ladder the runner reads. Nil for every other
    /// model and for a refused budget.
    let qwen4Plan: Qwen4MemoryPlan?
    /// GGML GSQ-RCO plan summary at this budget, from ``GGMLDialLadder``.
    /// Nil for non-GGML models and refused budgets.
    let ggmlPlan: GGMLDialPlanSummary?

    init(
        model: ModelID, modelName: String, profile: MemoryProfile, budgetBytes: UInt64,
        maximumNewTokens: Int, deviceCeilingBytes: UInt64,
        residencyCeilingBytes: UInt64? = nil, readAheadDepth: Int
    ) {
        self.model = model
        self.modelName = modelName
        self.profile = profile
        self.budgetBytes = budgetBytes
        self.maximumNewTokens = maximumNewTokens
        self.deviceCeilingBytes = deviceCeilingBytes
        self.residencyCeilingBytes = residencyCeilingBytes
        self.readAheadDepth = readAheadDepth
        let strategy: Strategy =
            (profile.qwen4 != nil || profile.ggml != nil || Self.ggmlModels.contains(model))
            ? .rungLadder
            : Self.streamedModels.contains(model) ? .boundedLayerStreaming : .residency
        self.strategy = strategy
        self.readAheadRefusal = strategy == .residency
            ? ReadAheadSetting.explicit(readAheadDepth).refusal
            : nil

        // The app's own refusal rules are stricter than the planner's: the
        // planner refuses below the arithmetic floor, and the dial additionally
        // refuses below a product safety boundary, below the smallest budget
        // on record, and above the device ceiling. So the refusal is decided
        // first, and the plan is only asked for after all gates pass.
        let refusal = Self.refusal(
            budgetBytes: budgetBytes, deviceCeilingBytes: deviceCeilingBytes, profile: profile)
        self.qwen4Plan = refusal == nil
            ? profile.qwen4.flatMap {
                $0.ladder.choice(
                    budgetBytes: budgetBytes, positions: $0.positions,
                    holdsExperts: $0.holdsExperts)
            }
            : nil
        self.ggmlPlan = refusal == nil
            ? profile.ggml.flatMap { (dial: GGMLDialProfile) -> GGMLDialPlanSummary? in
                dial.planSummary(budgetBytes: budgetBytes)
            }
            : nil
        if refusal != nil || readAheadRefusal != nil || profile.qwen4 != nil || profile.ggml != nil
            || Self.ggmlModels.contains(model)
        {
            self.pinPlan = nil
        } else if let ladder = profile.deepSeekLadder {
            // The dial floor sits above the product floor for both of these
            // models — 2 GB against V4's, 3.41 GB against V4.1's — and a budget
            // between the two is a real, runnable configuration that pins
            // nothing. The planner refuses it by name; `try?` is that refusal
            // becoming "no pinned tier", which is exactly what the run does.
            self.pinPlan = try? DeepSeekV4MemoryDial.plan(
                budgetBytes: budgetBytes,
                census: ladder.census,
                floor: ladder.floor,
                maximumNewTokens: maximumNewTokens,
                residencyCeilingBytes: residencyCeilingBytes)
        } else if strategy == .residency {
            self.pinPlan = try? MemoryDialPlanner.plan(
                budgetBytes: budgetBytes,
                census: profile.census,
                floor: profile.floor,
                readAhead: readAheadDepth >= 1 ? .depthOne : .off,
                maximumNewTokens: maximumNewTokens)
        } else {
            self.pinPlan = nil
        }
    }

    // MARK: Tiers, filled left to right in priority order

    /// Immovable: widest resident deterministic layer, widened, plus the expert
    /// pool and the working reserve.
    ///
    /// Zero when the budget is refused. A refused configuration allocates
    /// nothing, and a legend that reported a working floor beside a bar drawn
    /// as empty hatching would be two answers to the same question.
    /// The floor, less whatever the staged pair is currently occupying of it.
    var floorBytes: UInt64 {
        if strategy == .rungLadder {
            if let plan = ggmlPlan {
                let required = min(plan.requiredBytes, budgetBytes)
                let weights = min(plan.residentWeightBytes, required)
                return required - weights
            }
            if let plan = qwen4Plan {
                // What the budget pays for besides the weights it holds. The
                // weights mapped clean are not among them: the plan does not
                // charge them (`Qwen4MemoryPlan.mappedResidentBytes`).
                return plan.requiredBytes.minus(
                    Self.qwen4ChargedPinnedBytes(plan) + plan.heldExpertBytes)
            }
            guard isRunnable, profile.qwen4 == nil, profile.ggml == nil else { return 0 }
            return min(profile.refusalThresholdBytes, budgetBytes)
        }
        if strategy == .boundedLayerStreaming {
            guard isRunnable else { return 0 }
            // Above V4's dial floor the plan states the envelope exactly, in
            // the same terms the run reserves it. Below it there is no plan,
            // and the admitted product envelope is what the bar can honestly
            // draw.
            if let plan = pinPlan { return plan.workingFloorBytes }
            return min(profile.refusalThresholdBytes, budgetBytes)
        }
        let total = pinPlan?.workingFloorBytes ?? 0
        return total > stagedBytes ? total - stagedBytes : 0
    }

    /// The read-ahead pair's peak staged bytes — drawn as a slice **of the
    /// floor**, not of the slack above it.
    ///
    /// This is where the old bar was wrong in a second, quieter way. It charged
    /// the staged pair against the surplus, as though funding read-ahead
    /// competed with holding layers. It does not: the floor already reserves the
    /// *widest* widened layer, and while a narrower layer is the resident one
    /// that reservation has room to spare — which is exactly what the next
    /// layer's stored bytes are read into. The planner says the same thing by
    /// leaving read-ahead out of the floor and out of the residency identity,
    /// and by deciding each pair against the budget rather than against a tier.
    ///
    /// So the segment is drawn inside the floor: same total, and the operator
    /// can see what the reservation is being used for.
    var stagedBytes: UInt64 {
        guard strategy == .residency else { return 0 }
        guard let plan = pinPlan, readAheadDepth >= 1, plan.projectedStagedLayerCount > 0 else {
            return 0
        }
        return min(profile.stagedPairPeakBytes, plan.workingFloorBytes)
    }

    /// The pinned deterministic tier: whole layers held in RAM for the life of
    /// the run, so a later token reads none of their bytes.
    ///
    /// This is the tier the dial was missing. At 1.000 bytes saved per resident
    /// byte it outranks every other candidate, which is why raising the budget
    /// buys layers long before it buys anything else.
    var pinnedBytes: UInt64 {
        if let plan = ggmlPlan {
            let required = min(plan.requiredBytes, budgetBytes)
            return min(plan.residentWeightBytes, required)
        }
        if let plan = qwen4Plan {
            return Self.qwen4ChargedPinnedBytes(plan).minus(plan.pinnedExpertBytes)
        }
        return pinPlan?.pinnedBytes ?? 0
    }

    /// The pinned weights a Qwen4 plan charges to its budget: every pinned
    /// byte but those mapped clean from the container, which are the file's
    /// pages, outside the footprint the budget bounds. Every pinned byte on
    /// storage that is not internal, where nothing is mapped.
    static func qwen4ChargedPinnedBytes(_ plan: Qwen4MemoryPlan) -> UInt64 {
        plan.pinnedBytes.minus(plan.mappedResidentBytes)
    }

    var pinnedLayerCount: Int {
        if let plan = ggmlPlan {
            return plan.residentDenseStreams ? profile.layerCount : 0
        }
        if let plan = qwen4Plan {
            return plan.pinnedLayerDenseBytes > 0 ? profile.layerCount : 0
        }
        return pinPlan?.pinnedLayers.count ?? 0
    }

    /// Whether the plan reached the ladder's globals rung: V4's output head,
    /// the `[vocabulary, hidden]` table a pass walks for every token.
    var pinsOutputHead: Bool {
        if let plan = ggmlPlan { return plan.residentHead }
        if let plan = qwen4Plan { return plan.pinnedHeadBytes > 0 }
        return pinPlan?.pinnedGlobals?.unit == .outputHead
    }

    /// What is kept in memory, the dial's Kept in memory row: "Nothing",
    /// "12 of 40 layers", "All 40 layers", "All 40 layers and 30 percent of
    /// experts". The output head is Instruments' detail (Memory plan); the
    /// read from disk says what it is worth.
    var residentUnitsLabel: String {
        guard pinnedLayerCount > 0 || pinsOutputHead || residentExpertPartCount > 0
            || qwen4HeldExpertsPerLayer > 0 || ggmlHeldExpertsPerLayer > 0
        else {
            // copy-scan: allow negative-assurance (the audit's value for an empty row, section 4.1)
            return "Nothing"
        }
        let total = profile.layerCount
        let expertShare: Double?
        if residentExpertPartCount > 0, expertPartCount > 0 {
            expertShare = Double(residentExpertPartCount) / Double(expertPartCount)
        } else if qwen4HeldExpertsPerLayer > 0, qwen4RoutedExperts > 0 {
            expertShare = Double(qwen4HeldExpertsPerLayer) / Double(qwen4RoutedExperts)
        } else if ggmlHeldExpertsPerLayer > 0, ggmlRoutedExperts > 0 {
            expertShare = Double(ggmlHeldExpertsPerLayer) / Double(ggmlRoutedExperts)
        } else {
            expertShare = nil
        }
        let percent = expertShare.map { (share: Double) -> Int in
            max(1, Int((share * 100).rounded()))
        }
        if pinnedLayerCount == 0 {
            if pinsOutputHead {
                if let percent {
                    return "The output head and \(percent) percent of experts"
                }
                return "The output head"
            }
            if let percent {
                return "\(percent) percent of experts"
            }
            // copy-scan: allow negative-assurance (the audit's value for an empty row, section 4.1)
            return "Nothing"
        }
        let layers =
            pinnedLayerCount >= total
            ? "All \(total) layers" : "\(pinnedLayerCount) of \(total) layers"
        guard let percent else { return layers }
        return "\(layers) and \(percent) percent of experts"
    }

    /// Extra routed experts per layer kept beyond the floor streaming slab
    /// width on a GGML model, or all routed experts at full residency.
    var ggmlHeldExpertsPerLayer: Int {
        guard let plan = ggmlPlan else { return 0 }
        if plan.holdsAllExperts { return plan.totalExpertsPerLayer }
        let floorWidth = profile.ggml?.snapPoints.first?.expertSlabWidth ?? 0
        return plan.expertSlabWidth > floorWidth ? plan.expertSlabWidth : 0
    }

    /// Total routed experts per layer on a GGML model.
    var ggmlRoutedExperts: Int { ggmlPlan?.totalExpertsPerLayer ?? 0 }

    /// Routed experts each Qwen4 layer holds across tokens in the elastic
    /// LRU pool; 0 for every other model or when streaming experts.
    var qwen4HeldExpertsPerLayer: Int { qwen4Plan?.heldExpertsPerLayer ?? 0 }

    /// GPU bytes reserved by Qwen4's per-layer held expert slabs.
    var qwen4HeldExpertBytes: UInt64 { qwen4Plan?.heldExpertBytes ?? 0 }

    /// Total routed experts per layer on Qwen4 (e.g. 256).
    var qwen4RoutedExperts: Int { profile.qwen4?.ladder.census.routedExperts ?? 0 }

    /// Whole projections of layers' routed experts the plan holds: the rung
    /// after every layer and the head. Each is every expert of one of a
    /// layer's three projections.
    var residentExpertPartCount: Int {
        if let plan = qwen4Plan { return plan.pinnedExpertBytes > 0 ? profile.layerCount : 0 }
        return pinPlan?.residentExperts?.count ?? 0
    }

    /// How many such parts the ladder has on this device. Qwen4's are its
    /// layers, held all at once.
    var expertPartCount: Int {
        if profile.qwen4 != nil { return profile.layerCount }
        return profile.deepSeekLadder?.census.routedExpertParts.count ?? 0
    }

    /// The share of a decode pass's routed-expert reads the held parts serve
    /// from memory: what they save over what the census says the experts
    /// read. Zero without a ladder that states its experts.
    var residentExpertReadFraction: Double {
        if let plan = qwen4Plan { return plan.pinnedExpertBytes > 0 ? 1 : 0 }
        guard let census = profile.deepSeekLadder?.census, census.expertBytesPerToken > 0,
            let parts = pinPlan?.residentExperts, !parts.isEmpty
        else { return 0 }
        let saved = parts.reduce(UInt64(0)) { $0 &+ $1.bytesSavedPerToken }
        return min(1, Double(saved) / Double(census.expertBytesPerToken))
    }

    /// Bytes read once to populate the deterministic resident tier. This is
    /// deliberately separate from the later-token read projection.
    var firstPassPinnedLayerFillBytes: UInt64 {
        pinPlan?.projectedFirstPassPinnedLayerFillBytes ?? 0
    }

    /// Maximum pinned-layer bytes served from memory after the first token if
    /// generation reaches this conversation's response limit.
    var pinnedLayerBytesServedAtTokenLimit: UInt64 {
        pinPlan?.projectedPinnedLayerBytesServedAtTokenLimit ?? 0
    }

    /// The layers held, as ranges — the shape the legend prints.
    var pinnedLayerRanges: [ClosedRange<Int>] { pinPlan?.pinnedLayerRanges ?? [] }

    /// The expert tier: K3's measured hot set, which no plan reaches without a
    /// trace, the streamed models' whole expert projections, or Qwen4's held
    /// expert slabs above the output head.
    var hotSetBytes: UInt64 {
        if let plan = qwen4Plan { return plan.pinnedExpertBytes + plan.heldExpertBytes }
        return pinPlan?.expertHotSetBytes ?? 0
    }

    /// Headroom the run declared but does not allocate. Below full
    /// deterministic residency this is only ever the remainder under the next
    /// layer's size — the ladder spends surplus on layers, not on slack.
    var freeBytes: UInt64 {
        if strategy == .rungLadder {
            if let plan = ggmlPlan {
                return budgetBytes.minus(plan.requiredBytes)
            }
            if let plan = qwen4Plan {
                return budgetBytes.minus(plan.requiredBytes)
            }
            guard isRunnable, profile.qwen4 == nil, profile.ggml == nil else { return 0 }
            return budgetBytes - floorBytes
        }
        if strategy == .boundedLayerStreaming {
            guard isRunnable else { return 0 }
            if let plan = pinPlan { return plan.unusedBudgetBytes }
            return budgetBytes - floorBytes
        }
        return pinPlan?.unusedBudgetBytes ?? 0
    }

    /// The identity every tier drawing rests on: the tiers account for exactly
    /// what was allocated, which is the whole budget when it was accepted and
    /// nothing at all when it was refused. If this is false the dial is lying
    /// about where the bytes went.
    var tiersAccountForBudget: Bool {
        var total: UInt64 = 0
        for value in [floorBytes, stagedBytes, pinnedBytes, hotSetBytes, freeBytes] {
            let next = total.addingReportingOverflow(value)
            guard !next.overflow else { return false }
            total = next.partialValue
        }
        return total == (isRunnable ? budgetBytes : 0)
    }

    /// Every pair the budget was asked about was affordable.
    ///
    /// Not "the staged segment is as wide as the peak" — that was a byte
    /// comparison standing in for a decision the planner already makes, pair by
    /// pair, with the same function the run will call. A refused pair is the
    /// thing that costs seconds, so a refused pair is what "not funded" should
    /// mean. Layer 0 is not counted against it: nothing precedes layer 0, so it
    /// is read inline until it is *pinned*, which is a different lever.
    var stagedTierIsFunded: Bool {
        guard strategy == .residency else { return false }
        guard isRunnable, readAheadDepth >= 1, let plan = pinPlan else { return false }
        return plan.projectedRefusedPairCount == 0
    }

    /// The pairs the budget refused, and how far over each one was. A skip is
    /// normal operation, not an error — but it costs inline seconds, so it is
    /// reported rather than left implicit.
    var refusedPairCount: Int { pinPlan?.projectedRefusedPairCount ?? 0 }

    /// What the next GB of budget would actually buy, from the plan itself.
    var nextPinBudgetBytes: UInt64? {
        if let ggml = profile.ggml {
            return ggml.snapPoints.first { (point: GGMLDialSnapPoint) -> Bool in
                point.bytes > budgetBytes
            }?.bytes
        }
        if let qwen4 = profile.qwen4 {
            return qwen4.snapPoints.first { $0.bytes > budgetBytes }?.bytes
        }
        return pinPlan?.nextPinBudgetBytes
    }

    /// Instruments' Next step row: what the next increase keeps in memory
    /// and what it costs, "1.06 GB more keeps the output head".
    var nextPinSentence: String? {
        if let ggml = profile.ggml {
            guard isRunnable,
                let next = ggml.snapPoints.first(where: { (point: GGMLDialSnapPoint) -> Bool in
                    point.bytes > budgetBytes
                }),
                next.bytes <= deviceCeilingBytes
            else { return nil }
            let name: String
            if next.holdsAllExperts {
                name = "every expert"
            } else if next.label == "Resident dense layers" {
                name = "every layer"
            } else if next.label == "Resident output head"
                || next.label == "Resident dense layers and output head"
            {
                name = "the output head"
            } else if next.expertSlabWidth > (ggml.snapPoints.first?.expertSlabWidth ?? 0) {
                name = "\(next.expertSlabWidth) experts per layer"
            } else {
                return nil
            }
            return "\(MRFormat.size(next.bytes - budgetBytes)) more keeps \(name)"
        }
        if let qwen4 = profile.qwen4 {
            // A rung past what the device offers is not one a budget buys here.
            guard isRunnable,
                let next = qwen4.snapPoints.first(where: { $0.bytes > budgetBytes }),
                next.bytes <= deviceCeilingBytes
            else { return nil }
            let name: String
            switch next.rung {
            case .layerDense: name = "every layer"
            case .layerDenseAndHead: name = "the output head"
            case .everything: name = "every expert"
            case .floor, .mtpDense: return nil
            }
            return "\(MRFormat.size(next.bytes - budgetBytes)) more keeps \(name)"
        }
        guard let plan = pinPlan, let budget = plan.nextPinBudgetBytes, budget > budgetBytes,
            let unit = plan.nextPinUnit
        else { return nil }
        let name: String
        switch unit {
        case .deterministicLayer(let layer): name = "layer \(layer)"
        case .globalsBundle: name = "the shared weights"
        case .outputHead: name = "the output head"
        case .expertHotSet(let experts): name = "\(experts) experts per layer"
        case .routedExperts(let layer, let projection):
            name = "part \(projection + 1) of 3 of layer \(layer)'s experts"
        }
        return "\(MRFormat.size(budget - budgetBytes)) more keeps \(name)"
    }

    /// Per-token bytes this plan still reads, and what it saves. Both come from
    /// the plan, so the dial and a run's JSON cannot disagree.
    var bytesReadPerToken: UInt64 {
        if let plan = qwen4Plan { return plan.readBytesPerToken }
        if let plan = pinPlan { return plan.projectedBytesPerTokenRead }
        // A streamed budget between the product floor and the dial's floor is
        // runnable and has no plan, because it pins nothing. It still reads,
        // and the whole census is what it reads — reporting 0 there said the
        // opposite of the truth.
        if isRunnable, strategy == .boundedLayerStreaming, let ladder = profile.deepSeekLadder {
            return ladder.census.bytesPerToken
        }
        return 0
    }
    var bytesSavedPerToken: UInt64 {
        if let plan = ggmlPlan { return plan.savedBytesPerToken }
        if let plan = qwen4Plan, let qwen4 = profile.qwen4 {
            let floor = qwen4.ladder.plan(.floor, positions: qwen4.positions).readBytesPerToken
            return floor > plan.readBytesPerToken ? floor - plan.readBytesPerToken : 0
        }
        return pinPlan?.projectedBytesPerTokenSaved ?? 0
    }

    /// The longest conversation, in tokens, this budget holds at the rung it
    /// buys; nil for models whose ladder does not price context length.
    var conversationTokenCeiling: Int? {
        if let ggml = profile.ggml, ggmlPlan != nil {
            return ggml.ladder.largestContext(budgetBytes: budgetBytes)
        }
        guard let plan = qwen4Plan, let qwen4 = profile.qwen4 else { return nil }
        return qwen4.ladder.largestContext(rung: plan.rung, budgetBytes: budgetBytes)
    }

    // MARK: Decision and refusal

    /// The pair the budget is hardest on: layer 0 resident, layer 1 staged.
    /// The decision the storage layer would print, from the kit's own schedule.
    var decision: ReadAheadDecision {
        ReadAheadPairSchedule.decide(
            residentLayer: 0,
            resident: .init(
                storedBytes: profile.census.layerStoredBytes.first ?? 0,
                residentBytes: profile.census.layerResidentBytes.first ?? 0),
            stagedLayer: 1,
            next: .init(
                storedBytes: readAheadDepth >= 1
                    ? (profile.census.layerStoredBytes.dropFirst().first ?? 0) : 0,
                residentBytes: profile.census.layerResidentBytes.dropFirst().first ?? 0),
            budgetBytes: budgetBytes,
            reserveBytes: profile.workingSetReserveBytes)
    }

    private static func refusal(
        budgetBytes: UInt64, deviceCeilingBytes: UInt64, profile: MemoryProfile
    ) -> BudgetRefusal? {
        if budgetBytes > deviceCeilingBytes {
            return .aboveDeviceCeiling(ceiling: deviceCeilingBytes, stated: budgetBytes)
        }
        let threshold = profile.refusalThresholdBytes
        guard budgetBytes < threshold else { return nil }

        // Name the highest gate, not merely the first gate the stated budget
        // crossed. Otherwise an old 5.80 GB K3 chat is first offered the
        // 7.31 GB arithmetic floor and immediately refused again at the
        // 8.00 GB product boundary. A single recovery action must reach the
        // configuration that can actually run. Prompt-specific arithmetic can
        // still win when its exact MLA state grows past the product minimum.
        if profile.requiredMinimumBudgetBytes == threshold {
            return .belowRequiredMinimum(minimum: threshold, stated: budgetBytes)
        }
        if profile.onRecordMinimumBudgetBytes == threshold {
            return .belowOnRecordMinimum(minimum: threshold, stated: budgetBytes)
        }
        return .belowArithmeticFloor(required: threshold, stated: budgetBytes)
    }

    var refusal: BudgetRefusal? {
        if let base = Self.refusal(
            budgetBytes: budgetBytes, deviceCeilingBytes: deviceCeilingBytes, profile: profile)
        {
            return base
        }
        if let ggml = profile.ggml, ggmlPlan == nil {
            if ggml.floorBytes > budgetBytes {
                return .belowRequiredMinimum(minimum: ggml.floorBytes, stated: budgetBytes)
            }
            let ceiling = min(
                deviceCeilingBytes, ggml.ladder.residencyCeilingBytes ?? deviceCeilingBytes)
            return .aboveDeviceCeiling(ceiling: ceiling, stated: budgetBytes)
        }
        return nil
    }

    var isRunnable: Bool { refusal == nil && readAheadRefusal == nil }

    /// True when the whole domain is refused — the device cannot host the model
    /// at any budget it can offer.
    var deviceCannotHostModel: Bool {
        if deviceCeilingBytes < profile.refusalThresholdBytes { return true }
        if let ggml = profile.ggml,
            let gpuCeiling = ggml.ladder.residencyCeilingBytes,
            gpuCeiling < ggml.floorBytes
        {
            return true
        }
        return false
    }

    // MARK: Presets

    /// Three positions on the ladder, each landing one staged pair above a real
    /// pin boundary.
    ///
    /// The presets this replaces were "floor", "floor + staged pair" and "floor
    /// + staged pair + a full hot set + 10 %", and the last two of those bought
    /// nothing the ladder recognises: there is no reachable hot set, and 10 %
    /// over is not a boundary. A preset should land where the plan *changes*, so
    /// each one is now a snap point — a budget at which one more unit becomes
    /// affordable — plus the staged pair, so the tier the operator is being
    /// offered is actually funded rather than one byte short of it.
    enum Preset: String, CaseIterable, Identifiable, Sendable {
        case floor = "Minimum"
        case balanced = "Balanced"
        case generous = "Maximum"

        var id: String { rawValue }
    }

    func budget(for preset: Preset) -> UInt64 {
        if strategy == .boundedLayerStreaming {
            return streamedBudget(for: preset)
        }
        if strategy == .rungLadder {
            return rungBudget(for: preset)
        }
        let points = snapPoints
        let pad = profile.stagedPairPeakBytes
        switch preset {
        case .floor:
            return profile.refusalThresholdBytes
        case .balanced:
            return boundary(
                in: balancedSnapPoints, atOrBelow: balancedShareBytes, fallbackIndex: 1) &+ pad
        case .generous:
            return boundary(
                in: points, atOrBelow: deviceCeilingBytes > pad ? deviceCeilingBytes - pad : 0,
                fallbackIndex: 4) &+ pad
        }
    }

    /// The budgets at which this plan's ladder changes on this device: the
    /// profile's, with the routed-expert points past the GPU residency
    /// ceiling left out.
    var snapPoints: [UInt64] {
        profile.snapPoints(residencyCeilingBytes: residencyCeilingBytes)
    }

    /// The same points up to the last deterministic rung: no expert rung.
    var deterministicSnapPoints: [UInt64] {
        profile.snapPoints(
            residencyCeilingBytes: residencyCeilingBytes, includingExpertRungs: false)
    }

    /// Whether this plan's ladder holds every routed expert on this device,
    /// and at what budget.
    var fullExpertResidency: FullExpertResidency {
        profile.fullExpertResidency(residencyCeilingBytes: residencyCeilingBytes)
    }

    /// The points Balanced chooses from, on every model (owner's decision,
    /// 2026-12-05, `docs/design/expert-residency.md` section 5): every
    /// deterministic rung, then one expert stop, every routed expert held,
    /// where this device's GPU can hold them all. Never a partial expert set.
    var balancedSnapPoints: [UInt64] {
        var points = deterministicSnapPoints
        if let full = fullExpertResidency.budgetBytes, full > (points.last ?? 0) {
            points.append(full)
        }
        return points
    }

    /// Balanced's share of the device: three fifths of its ceiling, computed
    /// without an intermediate product that could overflow.
    var balancedShareBytes: UInt64 {
        let (fifths, remainder) = deviceCeilingBytes.quotientAndRemainder(dividingBy: 5)
        return fifths * 3 + remainder * 3 / 5
    }

    /// Why Balanced does not hold every routed expert on a device whose
    /// Balanced share would: the GPU's residency ceiling, or expert arrays
    /// larger than its largest buffer. Nil when the share itself is what
    /// stops it, or when nothing does.
    var balancedFullResidencyLimit: FullExpertResidency? {
        let verdict = fullExpertResidency
        switch verdict {
        case .aboveResidencyCeiling(let required, _):
            return required <= balancedShareBytes ? verdict : nil
        case .notEveryExpertOffered:
            // The parts the ladder does offer fit in the share, so the share
            // is not what leaves the rest out.
            guard profile.deepSeekLadder != nil,
                let offered = profile.snapPoints(residencyCeilingBytes: nil).last,
                offered <= balancedShareBytes
            else { return nil }
            return verdict
        case .reachable, .noExpertRungs, .unrepresentable:
            return nil
        }
    }

    /// The streamed models' three positions, under K3's rules and on each
    /// model's own ladder.
    ///
    /// What this replaces was written before V4 had a memory dial: Balanced was
    /// a flat three-fifths of whatever the device offered, and its label called
    /// that "a moderate hard ceiling with additional headroom". Both were true
    /// then and neither is now. Since the dial merged, a stated budget pins
    /// deterministic layers out of its own headroom. V4's rungs are its 43
    /// deterministic layers and then the output head; V4.1's are its 40 blocks,
    /// its own head, and since 2026-12-05 every projection of every block's
    /// routed experts held whole, up to what the device's GPU keeps resident
    /// (`docs/design/expert-residency.md`).
    ///
    /// So Balanced takes expert rungs only as a whole. When three fifths of
    /// the ceiling hold every routed expert (and the device's GPU can hold
    /// them all), Balanced is that stop. Otherwise it is the point where every
    /// deterministic rung is held, when that is under three fifths, and
    /// takes no expert rung: a partial set stays on the dial for dragging and
    /// for Generous. On the M1 Max on 2026-12-05, 15 GB with nothing held
    /// decoded at 1.20 s a pass and 19.8 GB with two parts held at 1.75 s,
    /// because held parts fill on first use.
    /// Otherwise the rule is K3's
    /// unchanged: the largest snap point under three-fifths of the ceiling,
    /// and if not even the first pin fits, the first pin boundary anyway —
    /// over the ceiling, shown disabled with its deficit rather than quietly
    /// collapsing onto the floor.
    ///
    /// There is no staged pair to pad with. Neither model builds a deterministic
    /// read-ahead — V4's is named and not built
    /// (`docs/design/v4-memory-dial.md` §6), and V4.1's decode replaces one
    /// block's state at a time — so a preset that reserved for one would be
    /// reserving for a tier the run has no code to fill.
    private func streamedBudget(for preset: Preset) -> UInt64 {
        switch preset {
        case .floor:
            // The admitted product envelope, which is what a chat that never
            // touched the dial carries. Nothing is pinned here.
            return profile.refusalThresholdBytes
        case .balanced:
            let points = balancedSnapPoints
            guard points.count > 1 else { return profile.refusalThresholdBytes }
            let target = balancedShareBytes
            // The last of these is every routed expert held where the device
            // can hold them all, else every deterministic layer and the head.
            if let everyUnit = points.last, everyUnit <= target { return everyUnit }
            return boundary(in: points, atOrBelow: target, fallbackIndex: 1)
        case .generous:
            // "Spend what the device has" — but only where the ladder can use
            // it. On a device that cannot reach the **first** rung, every byte
            // above the floor buys nothing at all, and a preset that quietly
            // became "all of it, pinning nothing" would be the dial offering a
            // residency it has no rung for. That was every iPhone while the
            // pinned envelope was 5.2 GB, and is still any device whose
            // ceiling is under its first pinning rung. So the preset
            // reports the boundary instead, and the dial draws it disabled with
            // its deficit — the same thing Balanced does, because on such a
            // device they are the same sentence.
            let points = snapPoints
            if let firstPin = points.dropFirst().first, firstPin > deviceCeilingBytes {
                return firstPin
            }
            return max(profile.refusalThresholdBytes, deviceCeilingBytes)
        }
    }

    /// The conversation Qwen4's Balanced is priced for, in tokens: a new chat
    /// at Balanced runs this long before its budget needs raising. A
    /// default, not a ceiling: the dial still reaches the device's, and a
    /// longer chat is the budget's to buy. The owner's choice, 2026-12-05.
    static let qwen4BalancedConversationTokens = 32_768

    /// Qwen4's three positions.
    ///
    /// Floor is the floor rung's plan at the conversation's length and the
    /// next turn's, with the widest head window and the read-ahead where the
    /// device holds them (`Qwen4DialLadder.floorPreset`), so a message sent at
    /// it is admitted and reads ahead. Balanced
    /// is the highest rung whose plan at that length fits three fifths of the
    /// device's ceiling (the every-expert rung only where the device holds
    /// every expert), priced for a conversation of
    /// ``qwen4BalancedConversationTokens``, or the share where that does not
    /// fit. Generous is all the device offers: every routed expert where it
    /// holds them, the longest conversation where it does not. A preset above
    /// the ceiling is shown disabled with its deficit, as every model's is.
    ///
    /// Every preset, and the refusal line Floor and Generous rest on, is
    /// priced without the native decode pass
    /// (``Qwen4DialProfile/presetLadder``), so the Development switch moves
    /// no preset and no rung: a run with the pass takes its bytes out of
    /// what the budget holds at that rung, or decodes through MLX where they
    /// do not fit. Balanced's rungs are priced with their weights mapped
    /// clean counted (``Qwen4DialProfile/presetSnapPoints``), so the mapping
    /// does not lower it: it holds more at the same budget instead.
    private func rungBudget(for preset: Preset) -> UInt64 {
        if let ggml = profile.ggml {
            return ggmlBudget(for: preset, dial: ggml)
        }
        guard let qwen4 = profile.qwen4 else {
            switch preset {
            case .floor, .balanced:
                return profile.refusalThresholdBytes
            case .generous:
                return max(profile.refusalThresholdBytes, deviceCeilingBytes)
            }
        }
        switch preset {
        case .floor:
            // The floor at this conversation and the next turn, with the
            // plan's widest head window and its read-ahead where the device
            // holds them (`Qwen4DialLadder.floorPreset`). The refusal line
            // stays the conversation's own minimum, which the dial reaches.
            return max(
                profile.refusalThresholdBytes,
                qwen4.presetLadder.floorPreset(positions: qwen4.positions))
        case .balanced:
            let shared = qwen4ShareBalancedBudget
            return qwen4PoolBalancedBudget(above: shared) ?? shared
        case .generous:
            return max(profile.refusalThresholdBytes, deviceCeilingBytes)
        }
    }

    /// GSQ-RCO GGML presets.
    ///
    /// - `.floor`: the planner's exact physical minimum (`>= refusalThresholdBytes`).
    /// - `.balanced`: caps at `fullExpertResidency` when full residency fits within
    ///   `balancedShareBytes`; otherwise spends `min(deviceCeilingBytes, balancedShareBytes)`
    ///   (bounded by any tighter GPU `residencyCeilingBytes`) on the SLRU expert pool when
    ///   above `floor`; otherwise stays at `floor`.
    /// - `.generous`: the full device ceiling (never below `floor`).
    private func ggmlBudget(for preset: Preset, dial: GGMLDialProfile) -> UInt64 {
        let floor = max(profile.refusalThresholdBytes, dial.floorBytes)
        switch preset {
        case .floor:
            return floor
        case .balanced:
            let share = min(deviceCeilingBytes, balancedShareBytes)
            if let full = fullExpertResidency.budgetBytes, full <= share {
                return max(floor, full)
            }
            let gpuCeiling = [residencyCeilingBytes, dial.ladder.residencyCeilingBytes]
                .compactMap { $0 }
                .min()
            let target = gpuCeiling.map { min(share, $0) } ?? share
            if target > floor {
                return target
            }
            return floor
        case .generous:
            return max(floor, deviceCeilingBytes)
        }
    }

    /// Qwen4's Balanced by the share. The rung: the highest whose price fits
    /// three fifths of the device, every expert only as a whole. The budget:
    /// that rung priced for a conversation of
    /// `qwen4BalancedConversationTokens`, or, where the share cannot hold
    /// that, the share itself, which is the longest chat the share holds at
    /// that rung; when `holdsExperts` is active at ``Qwen4MemoryRung/layerDenseAndHead``
    /// and the share exceeds that conversation price, Balanced spends the full
    /// share on the held-expert pool. A rung is never dropped to keep the length.
    ///
    /// Every price here counts the weights mapped clean and leaves out the
    /// native pass (``Qwen4DialProfile/presetSnapPoints``): what the share
    /// buys is the rung and conversation it bought with nothing mapped, and
    /// what the mapping frees goes to the held pool at that budget.
    private var qwen4ShareBalancedBudget: UInt64 {
        let share = balancedShareBytes
        guard let qwen4 = profile.qwen4 else {
            return boundary(in: snapPoints, atOrBelow: share, fallbackIndex: 1)
        }
        let points = qwen4.presetSnapPoints
        let rungBytes = boundary(in: points.map(\.bytes), atOrBelow: share, fallbackIndex: 1)
        guard rungBytes <= share,
            let rung = points.first(where: { $0.bytes == rungBytes })?.rung
        else { return rungBytes }
        let conversation = Qwen4DialProfile.unmappedBytes(
            qwen4.presetLadder.plan(
                rung, positions: max(qwen4.positions, Self.qwen4BalancedConversationTokens)))
        if qwen4.holdsExperts, rung == .layerDenseAndHead, share > conversation {
            return share
        }
        return max(rungBytes, min(conversation, share))
    }

    /// Where Qwen4's Balanced by the share (`shared`) holds the dense weights
    /// and head but funds no held experts, and the device's rule allows a
    /// pool its margin sets: the smallest budget that funds that pool
    /// (`Qwen4DialLadder.marginFundedBudget`), never above the ceiling. The
    /// owner's decision of 2026-12-07; on the 8 GB iPhone with nothing mapped
    /// it is the dense weights and head and 19 experts a layer, 4.67 GB, at
    /// the records' 96 MB entry (14 and 4.32 GB before the margin became a
    /// quarter of the device's memory on 2026-12-10). Nil everywhere else:
    /// where Balanced already holds a pool (the iPad mini, and the phone
    /// with its weights mapped clean, whose share holds 19 a layer) or the
    /// pool is off, it is the share's. Priced without the native pass, as
    /// the share is.
    private func qwen4PoolBalancedBudget(above shared: UInt64) -> UInt64? {
        guard let qwen4 = profile.qwen4, qwen4.holdsExperts,
            let current = qwen4.presetLadder.choice(
                budgetBytes: shared, positions: qwen4.positions, holdsExperts: true),
            current.rung == .layerDenseAndHead, current.heldExpertsPerLayer == 0,
            let funded = qwen4.presetLadder.marginFundedBudget(
                positions: qwen4.positions, ceilingBytes: deviceCeilingBytes),
            funded.bytes > shared
        else { return nil }
        return funded.bytes
    }

    /// Whether Qwen4's Balanced is the budget that funds the rule's pool
    /// rather than the share's: a new chat starts there even though it is
    /// above Balanced's share.
    var balancedFundsTheRulesPool: Bool {
        strategy == .rungLadder && qwen4PoolBalancedBudget(above: qwen4ShareBalancedBudget) != nil
    }

    /// The largest snap point that fits under `target`.
    ///
    /// When even the first pin is out of reach the preset does **not** collapse
    /// onto the floor: it reports a fixed position on the ladder, which is over
    /// the ceiling and therefore shown disabled with its deficit. A preset that
    /// quietly became the floor on a small device would tell the operator that
    /// the device can do something it cannot.
    private func boundary(in points: [UInt64], atOrBelow target: UInt64, fallbackIndex: Int)
        -> UInt64
    {
        guard points.count > 1 else { return profile.refusalThresholdBytes }
        if let best = points.dropFirst().last(where: { $0 <= target }) { return best }
        return points[min(fallbackIndex, points.count - 1)]
    }

    /// The held-width decision (budget, margin, adaptive, device bounds) for
    /// Qwen4 at this budget, or nil for other models or rungs without a pool.
    var qwen4HeldWidthChoice: Qwen4HeldWidthChoice? {
        qwen4Plan?.heldWidthChoice
    }

    /// A preset above the device ceiling is shown disabled with the deficit,
    /// never hidden.
    func presetDeficit(_ preset: Preset) -> UInt64? {
        let wanted = budget(for: preset)
        return wanted > deviceCeilingBytes ? wanted - deviceCeilingBytes : nil
    }

    func with(budgetBytes: UInt64) -> BudgetPlan {
        BudgetPlan(
            model: model, modelName: modelName, profile: profile, budgetBytes: budgetBytes,
            maximumNewTokens: maximumNewTokens,
            deviceCeilingBytes: deviceCeilingBytes,
            residencyCeilingBytes: residencyCeilingBytes, readAheadDepth: readAheadDepth)
    }

    func with(readAheadDepth: Int) -> BudgetPlan {
        BudgetPlan(
            model: model, modelName: modelName, profile: profile, budgetBytes: budgetBytes,
            maximumNewTokens: maximumNewTokens,
            deviceCeilingBytes: deviceCeilingBytes,
            residencyCeilingBytes: residencyCeilingBytes, readAheadDepth: readAheadDepth)
    }
}

/// Qwen4's ladder at one conversation's length: what ``BudgetPlan`` draws
/// for Qwen4.
///
/// `positions` is the conversation the next turn reaches, its prompt so far
/// and the reply it asks for; every rung's price is its plan there, so the
/// dial and the run read the same numbers.
struct Qwen4DialProfile: Equatable, Sendable {
    struct SnapPoint: Equatable, Sendable {
        let rung: Qwen4MemoryRung
        let bytes: UInt64
    }

    let ladder: Qwen4DialLadder
    let positions: Int
    /// Whether spare budget at ``Qwen4MemoryRung/layerDenseAndHead`` sizes an
    /// elastic held-expert pool across tokens.
    let holdsExperts: Bool
    /// The smallest budget of each rung the device offers, in order.
    let snapPoints: [SnapPoint]
    /// The ladder the presets are priced on: ``ladder`` without the native
    /// decode pass (`Qwen4DialLadder.withoutNativePass`), as its rungs, its
    /// refusal and its conversation lengths are, so the Development switch
    /// changes no preset's budget and no rung. A run with the pass takes its
    /// bytes out of what the budget holds at that rung, or decodes through
    /// MLX where they do not fit (`Qwen4DialLadder.choice`).
    let presetLadder: Qwen4DialLadder
    /// Each offered rung's smallest budget on ``presetLadder``, with the
    /// weights it maps clean counted (``unmappedBytes(_:)``): the price it
    /// had with nothing mapped, which Balanced chooses its rung by.
    let presetSnapPoints: [SnapPoint]

    /// Capability-driven default for holding routed experts on `ladder` at
    /// `positions`: delegates to ``Qwen4ExpertPoolSetting/defaultValue(physicalMemoryBytes:processLimitBytes:residencyCeilingBytes:everythingRequiredBytes:)``
    /// using the exact `.everything` price of this ladder.
    static func defaultHoldsExperts(for ladder: Qwen4DialLadder, positions: Int) -> Bool {
        let everythingBytes = ladder.withoutNativePass.plan(.everything, positions: max(1, positions))
            .requiredBytes
        return Qwen4ExpertPoolSetting.defaultValue(
            physicalMemoryBytes: ladder.policy.resolvedPhysicalMemoryBytes,
            processLimitBytes: ladder.policy.processLimitBytes,
            residencyCeilingBytes: ladder.residencyCeilingBytes,
            everythingRequiredBytes: everythingBytes)
    }

    init(
        ladder: Qwen4DialLadder,
        positions: Int,
        holdsExperts: Bool? = nil
    ) {
        let positions = max(1, positions)
        self.ladder = ladder
        self.positions = positions
        self.holdsExperts = holdsExperts ?? Self.defaultHoldsExperts(for: ladder, positions: positions)
        self.snapPoints = ladder.snapPoints(positions: positions).map {
            SnapPoint(rung: $0.rung, bytes: $0.bytes)
        }
        let presetLadder = ladder.withoutNativePass
        self.presetLadder = presetLadder
        self.presetSnapPoints = presetLadder.offeredRungs.map {
            SnapPoint(
                rung: $0, bytes: Self.unmappedBytes(presetLadder.plan($0, positions: positions)))
        }
    }

    /// What `plan` would require with nothing mapped clean: its budget and
    /// the pinned bytes it maps, which it does not charge.
    static func unmappedBytes(_ plan: Qwen4MemoryPlan) -> UInt64 {
        plan.requiredBytes + plan.mappedResidentBytes
    }

    /// The floor rung's budget at the dial's positions: the least that runs
    /// and the dial's lowest position. The Floor preset sits above it.
    var floorBytes: UInt64 { snapPoints.first?.bytes ?? 0 }
}

/// GGML rung ladder at one conversation's planned sequence length: what
/// ``BudgetPlan`` draws for Qwen4 and DeepSeek V4.1 GSQ-RCO containers.
///
/// Every floor, snap point, plan summary, and reply ceiling comes directly from
/// ``GGMLDialLadder``, backed by ``Qwen4GGMLMemoryPlan`` and
/// ``DeepSeekV41GGMLMemoryPlan``, so the Memory Dial and the runner never
/// disagree.
struct GGMLDialProfile: Equatable, Sendable {
    let ladder: GGMLDialLadder
    let plannedPositions: Int
    let floorBytes: UInt64
    let snapPoints: [GGMLDialSnapPoint]
    let deterministicSnapPoints: [GGMLDialSnapPoint]

    init(ladder: GGMLDialLadder, plannedPositions: Int) {
        let positions = max(1, min(plannedPositions, max(1, ladder.maximumPositionCount)))
        self.ladder = ladder
        self.plannedPositions = positions
        self.floorBytes = ladder.floorBytes(plannedPositions: positions)
        self.snapPoints = ladder.snapPoints(
            plannedPositions: positions, includingExpertRungs: true)
        self.deterministicSnapPoints = ladder.snapPoints(
            plannedPositions: positions, includingExpertRungs: false)
    }

    func planSummary(budgetBytes: UInt64) -> GGMLDialPlanSummary? {
        ladder.planSummary(budgetBytes: budgetBytes, plannedPositions: plannedPositions)
    }

    var holdsAllExpertsSnapPoint: GGMLDialSnapPoint? {
        snapPoints.first { (point: GGMLDialSnapPoint) -> Bool in point.holdsAllExperts }
    }
}

extension UInt64 {
    /// `self - other`, or zero where `other` is larger: a figure on a screen
    /// never traps.
    fileprivate func minus(_ other: UInt64) -> UInt64 {
        self > other ? self - other : 0
    }
}

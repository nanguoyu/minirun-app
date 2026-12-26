import Foundation

/// What a run is asked to continue from.
public enum Prompt: Sendable, Equatable {
    case tokenIDs([Int])
    /// Refused by any runner whose ``RunnerCapabilities/acceptsTextPrompts`` is
    /// false. Never tokenized by a guess: a wrong tokenization produces logits
    /// that are wrong for a reason no metric in the run's record would name.
    case text(String)
}

/// Where the artifact is, and the grant that reaches it.
public struct ArtifactReference: Sendable {
    public let root: URL
    /// Held for the whole run. The runner's own bracket releases it, on the
    /// failure paths too.
    public let scope: StorageScope?
    /// Full-verification evidence plus the rooted descriptors a product runner
    /// must consume. Preview fixtures may omit this because their runners read
    /// no artifact bytes; a live runtime must not substitute `root` for it.
    public let runtimeAuthority: ArtifactRuntimeAuthority?
    /// Layouts that need more than one root — the Qwen container set wants a
    /// checkpoint directory as well as a container directory.
    public let auxiliaryRoots: [String: URL]

    public init(
        root: URL, scope: StorageScope? = nil,
        runtimeAuthority: ArtifactRuntimeAuthority? = nil,
        auxiliaryRoots: [String: URL] = [:]
    ) {
        self.root = root
        self.scope = scope
        self.runtimeAuthority = runtimeAuthority
        self.auxiliaryRoots = auxiliaryRoots
    }
}

public enum ExpertFetchGranularity: String, Sendable, Codable, CaseIterable {
    case perExpert, perTile
}

/// The tuning surface of a run.
///
/// Every knob is optional and every knob a runner cannot honour is **refused by
/// name**. Dropping an unsupported knob on the floor would leave a run recorded
/// under settings it did not use, which is the same class of error as clamping
/// a budget: the record stops describing the thing that happened.
public struct RunKnobs: Sendable, Equatable, Codable {
    public var expertReadAhead: Int?
    public var expertsPerDispatch: Int?
    public var queueDepth: Int?
    /// How many routed experts the pool may hold. V4 honours it; K3 does not.
    public var expertPoolSlots: Int?
    public var deterministicReadAheadLayers: Int?
    public var readAheadReserveBytes: UInt64?
    public var mlxCacheLimitBytes: Int?
    public var logitChunkRows: Int?
    public var granularity: ExpertFetchGranularity?
    /// Capturing routing margins changes the thing being timed. A run with this
    /// on must not be quoted for tokens per second.
    public var captureRoutingMargins: Bool?
    /// Start every projection's expert reads the moment the router names the
    /// ids, instead of at each projection's own gather.
    ///
    /// A routed layer reads `w1`, `w3` and `w2` for the *same* selected
    /// experts, so all three schedules are known at `routingSelect` and the
    /// last two are being waited for later than they had to be. Turning this on
    /// widens the pool the layer needs — the reads are in flight together — so
    /// V4 refuses it rather than clamping when `expertPoolSlots` cannot cover
    /// the widened window. K3 does not honour it: its router consumes the
    /// layer's own hidden state, so there is nothing earlier to move it to.
    public var expertProjectionPrefetch: Bool?
    /// Keep one routed-expert backend per layer alive for the whole run,
    /// sharing one pool, instead of building and destroying one per layer per
    /// pass.
    ///
    /// It is a lifetime, not a width: the containers, the window and the gather
    /// are unchanged. What changes is that readers and the pool are created
    /// once rather than `layers x passes` times, and that a schedule issued for
    /// a layer that has not started yet has somewhere to live. V4 honours it;
    /// K3's expert backend is already run-scoped.
    public var expertRunScopedBackends: Bool?
    /// Tiles a layer that has not started yet may hold in the shared pool.
    ///
    /// Only reachable with ``expertRunScopedBackends``, and only useful where
    /// ids are knowable early — in V4 that is the hash-routed layers, whose
    /// experts are a table lookup on the token id. It widens the pool the run
    /// needs by exactly this many slots, and V4 refuses rather than clamps when
    /// ``expertPoolSlots`` cannot cover it.
    public var expertCrossLayerPrefetch: Int?
    /// Hand MLX the pager's own bytes instead of copying each tile into
    /// MLX-owned arrays (ADR-0002).
    ///
    /// Adoption removes the per-tile `memmove`, and in exchange every tile in a
    /// dispatch stays leased until MLX evaluates the graph — so the pool must
    /// cover the gather width on top of the read-ahead windows. Refused, not
    /// clamped, when it cannot.
    public var expertTileAdoption: Bool?
    /// Hold the routed experts in one MLX array per projection and gather from
    /// it in place, instead of copying a stack out of the pool for every
    /// gather. DeepSeek V4.1 honours it; the copying pool stays the default
    /// until an arm shows the slab wins.
    public var expertSlabPool: Bool?
    /// Slots per projection of that slab. Only meaningful with
    /// ``expertSlabPool``, and refused without it.
    public var expertSlabSlots: Int?

    public init() {}

    /// Names of the knobs actually set, in a stable order.
    public var setKnobNames: [String] {
        var names: [String] = []
        if expertReadAhead != nil { names.append("expertReadAhead") }
        if expertsPerDispatch != nil { names.append("expertsPerDispatch") }
        if queueDepth != nil { names.append("queueDepth") }
        if expertPoolSlots != nil { names.append("expertPoolSlots") }
        if deterministicReadAheadLayers != nil { names.append("deterministicReadAheadLayers") }
        if readAheadReserveBytes != nil { names.append("readAheadReserveBytes") }
        if mlxCacheLimitBytes != nil { names.append("mlxCacheLimitBytes") }
        if logitChunkRows != nil { names.append("logitChunkRows") }
        if granularity != nil { names.append("granularity") }
        if captureRoutingMargins != nil { names.append("captureRoutingMargins") }
        if expertProjectionPrefetch != nil { names.append("expertProjectionPrefetch") }
        if expertRunScopedBackends != nil { names.append("expertRunScopedBackends") }
        if expertCrossLayerPrefetch != nil { names.append("expertCrossLayerPrefetch") }
        if expertTileAdoption != nil { names.append("expertTileAdoption") }
        if expertSlabPool != nil { names.append("expertSlabPool") }
        if expertSlabSlots != nil { names.append("expertSlabSlots") }
        return names
    }

    public func validated(for capabilities: RunnerCapabilities) throws -> RunKnobs {
        for name in setKnobNames where !capabilities.supportedKnobs.contains(name) {
            throw RunError.knobNotSupported(name: name, byModel: capabilities.model)
        }
        if let value = expertReadAhead, value < 0 {
            throw RunError.knobOutOfRange(
                name: "expertReadAhead", value: "\(value)", allowed: ">= 0")
        }
        if let value = expertsPerDispatch, value < 1 {
            throw RunError.knobOutOfRange(
                name: "expertsPerDispatch", value: "\(value)", allowed: ">= 1")
        }
        if let value = queueDepth, value < 1 {
            throw RunError.knobOutOfRange(name: "queueDepth", value: "\(value)", allowed: ">= 1")
        }
        if let value = expertPoolSlots, value < 1 {
            throw RunError.knobOutOfRange(
                name: "expertPoolSlots", value: "\(value)", allowed: ">= 1")
        }
        if let value = expertSlabSlots, value < 1 {
            throw RunError.knobOutOfRange(
                name: "expertSlabSlots", value: "\(value)", allowed: ">= 1")
        }
        if let value = deterministicReadAheadLayers, value < 0 {
            throw RunError.knobOutOfRange(
                name: "deterministicReadAheadLayers", value: "\(value)", allowed: ">= 0")
        }
        if let value = logitChunkRows, value < 1 {
            throw RunError.knobOutOfRange(
                name: "logitChunkRows", value: "\(value)", allowed: ">= 1")
        }
        if let value = mlxCacheLimitBytes, value < 0 {
            throw RunError.knobOutOfRange(
                name: "mlxCacheLimitBytes", value: "\(value)", allowed: ">= 0")
        }
        if let value = expertCrossLayerPrefetch, value < 0 {
            throw RunError.knobOutOfRange(
                name: "expertCrossLayerPrefetch", value: "\(value)", allowed: ">= 0")
        }
        return self
    }
}

public struct RunRequest: Sendable {
    public let model: ModelID
    public let artifact: ArtifactReference
    public let prompt: Prompt
    /// Stated before the run. Never inferred from what the run turned out to
    /// need, and never clamped up to what it needed (spec §5.3).
    public let memoryBudgetBytes: UInt64
    /// The residency decision the memory dial made for this exact budget.
    ///
    /// `nil` preserves the streamed-everything arm used by records made before
    /// the dial existed. When present, a runner must either honour the plan or
    /// refuse it by name; silently using only the byte budget would make the
    /// run disagree with the screen that launched it.
    public let pinPlan: PinPlan?
    public let maximumNewTokens: Int
    public let knobs: RunKnobs
    public let workingDirectory: URL

    public init(
        model: ModelID, artifact: ArtifactReference, prompt: Prompt,
        memoryBudgetBytes: UInt64, pinPlan: PinPlan? = nil, maximumNewTokens: Int,
        knobs: RunKnobs = RunKnobs(), workingDirectory: URL
    ) {
        self.model = model
        self.artifact = artifact
        self.prompt = prompt
        self.memoryBudgetBytes = memoryBudgetBytes
        self.pinPlan = pinPlan
        self.maximumNewTokens = maximumNewTokens
        self.knobs = knobs
        self.workingDirectory = workingDirectory
    }
}

/// Whether tokens arrive one at a time or in batches at pass boundaries.
public enum TokenEventGranularity: String, Sendable, Codable { case perToken, perPass }

public struct RunnerCapabilities: Sendable, Equatable {
    public let model: ModelID
    public let layout: ArtifactLayout
    public let supportedKnobs: Set<String>
    public let minimumBudgetBytes: UInt64
    public let maximumNewTokens: Int
    /// What a new conversation asks for until the operator changes it. Equal
    /// to ``maximumNewTokens`` unless the runner states a smaller default,
    /// which a runner whose real ceiling comes from the declared budget does:
    /// its ``maximumNewTokens`` is then the model's own limit, and a reply
    /// above what the budget holds is refused with the shortfall.
    public let defaultNewTokens: Int
    public let acceptsTextPrompts: Bool
    public let requiresMLX: Bool
    /// Whether this runner can honour the K3-shaped residency plan carried by
    /// ``RunRequest/pinPlan``. A byte budget is model-neutral; a pin plan is
    /// not. Callers must not attach one merely because the memory dial was able
    /// to draw one for another model family.
    public let supportsPinPlan: Bool
    /// States, rather than implies, when tokens appear. A caller that draws a
    /// per-token cursor against a `.perPass` runner draws a cursor that jumps.
    public let tokenEventGranularity: TokenEventGranularity
    /// The levels of thinking this runner's prompt encoder renders, by the
    /// encoder's own names, the one that answers at once first. Empty: the
    /// model does not think, and a chat offers no control for it.
    public let thinkingLevels: [String]
    /// The text that opens and closes a reply's reasoning, as the model writes
    /// it. Nil: the model does not think, or writes no reasoning apart.
    public let thinkingMarkers: ThinkingMarkers?
    /// Whether the model has a draft head the runner can draft tokens ahead
    /// with and check in one pass (Qwen4's MTP head). A chat of such a model
    /// offers the choice; the runner is told it for each turn.
    public let hasDraftHead: Bool
    /// Whether the runner supports runtime KV cache quantization (such as
    /// Qwen4's 8-bit and 4-bit QSA cache modes). A chat of such a model offers
    /// the KV cache precision control in Chat Settings.
    public let supportsKVQuantization: Bool

    public init(
        model: ModelID, layout: ArtifactLayout, supportedKnobs: Set<String>,
        minimumBudgetBytes: UInt64, maximumNewTokens: Int, defaultNewTokens: Int? = nil,
        acceptsTextPrompts: Bool,
        requiresMLX: Bool, supportsPinPlan: Bool = false,
        tokenEventGranularity: TokenEventGranularity,
        thinkingLevels: [String] = [],
        thinkingMarkers: ThinkingMarkers? = nil,
        hasDraftHead: Bool = false,
        supportsKVQuantization: Bool = false
    ) {
        self.hasDraftHead = hasDraftHead
        self.supportsKVQuantization = supportsKVQuantization
        self.model = model
        self.layout = layout
        self.supportedKnobs = supportedKnobs
        self.minimumBudgetBytes = minimumBudgetBytes
        self.maximumNewTokens = maximumNewTokens
        self.defaultNewTokens = min(
            max(1, defaultNewTokens ?? maximumNewTokens), max(1, maximumNewTokens))
        self.acceptsTextPrompts = acceptsTextPrompts
        self.requiresMLX = requiresMLX
        self.supportsPinPlan = supportsPinPlan
        self.tokenEventGranularity = tokenEventGranularity
        self.thinkingLevels = thinkingLevels
        self.thinkingMarkers = thinkingMarkers
    }
}

/// The text around a reply's reasoning. A reply written at a level that
/// thinks reads: reasoning, `close`, answer. `open` is what the model may
/// write before the reasoning when its prompt did not.
public struct ThinkingMarkers: Equatable, Sendable {
    public let open: String
    public let close: String

    public init(open: String, close: String) {
        self.open = open
        self.close = close
    }
}

public struct RunHandleID: Hashable, Sendable, Codable {
    public let rawValue: UUID
    public init(rawValue: UUID = UUID()) { self.rawValue = rawValue }
}

public enum ThermalStateName: String, Sendable, Codable, CaseIterable {
    case nominal, fair, serious, critical, unknown

    public init(name: String) {
        self = ThermalStateName(rawValue: name) ?? .unknown
    }
}

/// Every byte a run read, in exactly one bucket.
///
/// The split is optional because the existing scenarios report only the total
/// while running and break it down in their result JSON; the buckets are
/// populated on `finished`. ``isBalanced`` says whether the identity currently
/// holds, so a consumer never has to guess whether a nil means "not split yet"
/// or "split and lost some".
public struct ByteAccounting: Sendable, Codable, Equatable {
    public let totalBytesRead: UInt64
    public let deterministicBytesRead: UInt64?
    public let expertBytesRead: UInt64?

    public init(
        totalBytesRead: UInt64, deterministicBytesRead: UInt64? = nil,
        expertBytesRead: UInt64? = nil
    ) {
        self.totalBytesRead = totalBytesRead
        self.deterministicBytesRead = deterministicBytesRead
        self.expertBytesRead = expertBytesRead
    }

    /// Bytes the split does not name. Nil while the split is not available, and
    /// also when the buckets overrun the total — an over-attributed run has no
    /// remainder to report, it has a broken identity, and answering `0` there
    /// would read exactly like a run that balanced.
    public var unattributedBytes: UInt64? {
        guard let deterministic = deterministicBytesRead, let expert = expertBytesRead else {
            return nil
        }
        let named = deterministic.addingReportingOverflow(expert)
        guard !named.overflow else { return nil }
        return totalBytesRead >= named.partialValue ? totalBytesRead - named.partialValue : nil
    }

    /// The split accounts for the total exactly. False when the parts overrun
    /// the whole, which is what a double-counted read looks like.
    public var isBalanced: Bool {
        guard let deterministic = deterministicBytesRead, let expert = expertBytesRead else {
            return true
        }
        let named = deterministic.addingReportingOverflow(expert)
        return !named.overflow && named.partialValue == totalBytesRead
    }

    /// Returns the bytes completed after an earlier cumulative boundary.
    ///
    /// Run byte counters are monotonic. A component moving backwards is not a
    /// negative amount of work; it is evidence that the two samples cannot be
    /// compared, so subtraction fails closed. A split is retained only when it
    /// is available at both boundaries.
    public func subtracting(_ earlier: ByteAccounting) -> ByteAccounting? {
        guard totalBytesRead >= earlier.totalBytesRead else { return nil }

        let deterministic: UInt64?
        let expert: UInt64?
        switch (
            deterministicBytesRead, expertBytesRead,
            earlier.deterministicBytesRead, earlier.expertBytesRead
        ) {
        case let (currentDeterministic?, currentExpert?, earlierDeterministic?, earlierExpert?):
            guard currentDeterministic >= earlierDeterministic,
                currentExpert >= earlierExpert
            else { return nil }
            deterministic = currentDeterministic - earlierDeterministic
            expert = currentExpert - earlierExpert
        default:
            deterministic = nil
            expert = nil
        }

        let result = ByteAccounting(
            totalBytesRead: totalBytesRead - earlier.totalBytesRead,
            deterministicBytesRead: deterministic,
            expertBytesRead: expert)
        return result.isBalanced ? result : nil
    }
}

/// Routed-expert observations that can be sampled without exposing a
/// model-specific backend to the product. Every field is cumulative from the
/// start of this run; a consumer may safely derive rates from successive
/// samples without inventing another counter.
public struct RunExpertTelemetry: Sendable, Codable, Equatable {
    public let phaseSeconds: Double
    public let ioWaitSeconds: Double
    public let bytesRead: UInt64
    public let cachePolicy: String
    public let cacheHits: Int
    public let cacheMisses: Int
    public let cacheEvictions: Int
    public let cacheRejectedAdmissions: Int
    public let pinnedExpertCount: Int
    /// Decode-only cache hits and misses (prefill excluded), when reported.
    public let decodeCacheHits: Int?
    public let decodeCacheMisses: Int?

    public init(
        phaseSeconds: Double, ioWaitSeconds: Double, bytesRead: UInt64,
        cachePolicy: String, cacheHits: Int, cacheMisses: Int,
        cacheEvictions: Int, cacheRejectedAdmissions: Int,
        pinnedExpertCount: Int,
        decodeCacheHits: Int? = nil, decodeCacheMisses: Int? = nil
    ) {
        self.phaseSeconds = phaseSeconds
        self.ioWaitSeconds = ioWaitSeconds
        self.bytesRead = bytesRead
        self.cachePolicy = cachePolicy
        self.cacheHits = cacheHits
        self.cacheMisses = cacheMisses
        self.cacheEvictions = cacheEvictions
        self.cacheRejectedAdmissions = cacheRejectedAdmissions
        self.pinnedExpertCount = pinnedExpertCount
        self.decodeCacheHits = decodeCacheHits
        self.decodeCacheMisses = decodeCacheMisses
    }
}

/// Deterministic read-ahead observations at the same instant as a
/// ``RunTelemetry`` sample. The three byte exits remain separate so a product
/// can prove the lifecycle identity instead of treating a non-zero total as a
/// success signal.
public struct RunReadAheadTelemetry: Sendable, Codable, Equatable {
    public let depth: Int
    public let stagedBytes: UInt64
    public let peakStagedBytes: UInt64
    public let materialisedStagedBytes: UInt64
    public let discardedStagedBytes: UInt64
    public let outstandingStagedBytes: UInt64
    public let prefetchWaitSeconds: Double
    public let stageReadSeconds: Double
    /// Present only for a terminal census. A live sample cannot infer a slot
    /// count from outstanding bytes, and must not manufacture one.
    public let nonFreeSlots: Int?

    public init(
        depth: Int, stagedBytes: UInt64, peakStagedBytes: UInt64,
        materialisedStagedBytes: UInt64, discardedStagedBytes: UInt64,
        outstandingStagedBytes: UInt64, prefetchWaitSeconds: Double,
        stageReadSeconds: Double, nonFreeSlots: Int?
    ) {
        self.depth = depth
        self.stagedBytes = stagedBytes
        self.peakStagedBytes = peakStagedBytes
        self.materialisedStagedBytes = materialisedStagedBytes
        self.discardedStagedBytes = discardedStagedBytes
        self.outstandingStagedBytes = outstandingStagedBytes
        self.prefetchWaitSeconds = prefetchWaitSeconds
        self.stageReadSeconds = stageReadSeconds
        self.nonFreeSlots = nonFreeSlots
    }
}

/// Optional evidence for instruments that are not universal runner concepts.
/// A missing field means “not reported”; it never means a measured zero.
/// How often a runtime looked at its own budget, and by how much the widest
/// observation stood above it.
///
/// "The runner stops rather than crossing its budget" is a claim about a
/// *cadence*, and a record that states a peak without stating how many times
/// the peak was sampled cannot tell a run that stayed inside its ceiling from a
/// run nobody measured. V4.1's engine already writes both numbers into its
/// terminal summary as prose; this is the same pair per sample, so a flight
/// recorder that survives a `SIGKILL` can say whether enforcement was even
/// awake when the kernel intervened.
public struct RunBudgetSentryTelemetry: Sendable, Codable, Equatable {
    /// Budget checks performed so far, across every seam the runtime enforces
    /// at — not only the ones that produced a telemetry event.
    public let checks: UInt64
    /// The largest amount by which an observed peak stood above the declared
    /// budget. Zero on a run that stayed inside it.
    public let worstOvershootBytes: UInt64
    /// The most the runtime's own policy allows a run to cross by before the
    /// refusal fires — the largest single allocation between two checks.
    public let allowanceBytes: UInt64

    public init(checks: UInt64, worstOvershootBytes: UInt64, allowanceBytes: UInt64) {
        self.checks = checks
        self.worstOvershootBytes = worstOvershootBytes
        self.allowanceBytes = allowanceBytes
    }
}

public struct RunInstrumentationTelemetry: Sendable, Codable, Equatable {
    public let expert: RunExpertTelemetry?
    public let readAhead: RunReadAheadTelemetry?
    /// Present on a runtime that enforces its budget between allocations.
    /// Older records decode this as nil.
    public let budgetSentry: RunBudgetSentryTelemetry?

    public init(
        expert: RunExpertTelemetry? = nil,
        readAhead: RunReadAheadTelemetry? = nil,
        budgetSentry: RunBudgetSentryTelemetry? = nil
    ) {
        self.expert = expert
        self.readAhead = readAhead
        self.budgetSentry = budgetSentry
    }
}

public enum RunGenerationStage: String, Sendable, Codable, Equatable {
    case preparing
    case prefill
    case decode
    case terminal
}

public struct RunTelemetry: Sendable, Codable, Equatable {
    public let at: Date
    public let elapsed: TimeInterval
    public let phase: String
    /// Structured generation stage. Nil only for records written before this
    /// field existed or for a runner that cannot name its stage.
    public let generationStage: RunGenerationStage?
    public let tokensPerSecond: Double?
    public let bytes: ByteAccounting
    public let bytesPerSecond: Double?
    /// The byte counters sampled at the most recent completed-token boundary.
    ///
    /// Progressive `bytes` includes work already performed for the token that
    /// is currently in flight. Dividing that value by the number of completed
    /// tokens makes the apparent per-token cost rise throughout the next pass.
    /// A runner that can name token boundaries publishes this snapshot so a UI
    /// can keep the completed-token average stable and report the in-flight
    /// bytes separately. Older runners may leave it nil.
    public let completedTokenBytes: ByteAccounting?
    /// Cumulative byte boundary at the completion of prefill. Decode-only
    /// bytes/token subtracts this once rather than charging prompt ingestion to
    /// every generated token.
    public let prefillBytes: ByteAccounting?
    public let bytesPerToken: UInt64?
    /// Prefill and decode are different workloads. These fields keep their
    /// elapsed time and denominator explicit instead of averaging them into a
    /// number that cannot be compared across prompt lengths.
    public let prefillSeconds: TimeInterval?
    public let decodeSeconds: TimeInterval?
    public let decodeTokensCompleted: Int?
    /// Whether `bytes` and its derived rates are measurements from this run.
    ///
    /// Some runners do not yet have a trustworthy observer for every read.
    /// They still publish the rest of their telemetry, but set this to false
    /// so a zero placeholder cannot be presented as measured traffic. Nil is
    /// reserved for records written before this field existed and preserves
    /// their original, reported-byte interpretation.
    public let byteAccountingReported: Bool?
    /// The promise the run made about itself.
    public let declaredBudgetBytes: UInt64
    /// `phys_footprint` — what iOS enforces its limit against. Always the
    /// absolute process figure, whichever basis the runtime enforces.
    public let footprintBytes: UInt64
    /// The high-water mark **on the basis the runtime enforces**, which is the
    /// number `declaredBudgetBytes` bounds and the number a breach is declared
    /// from. See ``entryFootprintBytes``.
    public let peakFootprintBytes: UInt64
    /// The basis declaration: the process footprint this run started from, when
    /// the runtime bounds its budget against what the run *adds* above it.
    ///
    /// Nil — and it is nil for every runtime that enforces the absolute
    /// footprint, which is all of them except V4.1 — means the budget bounds
    /// the absolute figure, and ``footprintBytes`` and ``peakFootprintBytes``
    /// are already on that one basis.
    ///
    /// When it is present the run does not begin in an empty process (ADR
    /// 0021: a complete 517 GB verification leaves ~10.8 GB behind that
    /// `malloc_zone_pressure_relief` does not return), so the budget bounds
    /// `peak - entry`. ``peakFootprintBytes`` is then already relative while
    /// ``footprintBytes`` is still absolute — which is exactly the mismatch
    /// that let one row read "23.7 GB of 14.9 GB" beside "peak 14.7 GB". Read the
    /// current value on the budget's basis from
    /// ``budgetedFootprintBytes``, never from ``footprintBytes`` directly.
    ///
    /// This is a property the runtime declares about itself. No consumer may
    /// infer the basis from a model id.
    public let entryFootprintBytes: UInt64?
    public let residentBytes: UInt64
    /// The process's pages the system holds compressed
    /// (`task_vm_info.compressed`), part of ``footprintBytes``; nil where the
    /// runner did not sample it.
    public let compressedBytes: UInt64?
    /// `os_proc_available_memory()`, where the platform has it.
    public let availableBytes: UInt64?
    public let mlxActiveBytes: UInt64
    public let mlxCacheBytes: UInt64
    public let mlxPeakBytes: UInt64
    public let thermalState: ThermalStateName
    public let lowPowerMode: Bool
    public let batteryLevel: Float?
    /// Optional, runner-supplied evidence for the extended instrument panel.
    /// Older records decode this as nil.
    public let instrumentation: RunInstrumentationTelemetry?

    public init(
        at: Date, elapsed: TimeInterval, phase: String, tokensPerSecond: Double?,
        generationStage: RunGenerationStage? = nil,
        bytes: ByteAccounting, bytesPerSecond: Double?,
        completedTokenBytes: ByteAccounting? = nil,
        prefillBytes: ByteAccounting? = nil,
        bytesPerToken: UInt64?,
        prefillSeconds: TimeInterval? = nil,
        decodeSeconds: TimeInterval? = nil,
        decodeTokensCompleted: Int? = nil,
        byteAccountingReported: Bool? = true,
        declaredBudgetBytes: UInt64, footprintBytes: UInt64, peakFootprintBytes: UInt64,
        entryFootprintBytes: UInt64? = nil,
        residentBytes: UInt64, compressedBytes: UInt64? = nil,
        availableBytes: UInt64?, mlxActiveBytes: UInt64,
        mlxCacheBytes: UInt64, mlxPeakBytes: UInt64, thermalState: ThermalStateName,
        lowPowerMode: Bool, batteryLevel: Float?,
        instrumentation: RunInstrumentationTelemetry? = nil
    ) {
        self.compressedBytes = compressedBytes
        self.at = at
        self.elapsed = elapsed
        self.phase = phase
        self.generationStage = generationStage
        self.tokensPerSecond = tokensPerSecond
        self.bytes = bytes
        self.bytesPerSecond = bytesPerSecond
        self.completedTokenBytes = completedTokenBytes
        self.prefillBytes = prefillBytes
        self.bytesPerToken = bytesPerToken
        self.prefillSeconds = prefillSeconds
        self.decodeSeconds = decodeSeconds
        self.decodeTokensCompleted = decodeTokensCompleted
        self.byteAccountingReported = byteAccountingReported
        self.declaredBudgetBytes = declaredBudgetBytes
        self.footprintBytes = footprintBytes
        self.peakFootprintBytes = peakFootprintBytes
        // Zero is not a floor anybody started from; it is a footprint the
        // platform could not report. Store it as "no declaration" so a missing
        // sample cannot silently become an absolute-basis claim of nothing.
        self.entryFootprintBytes = (entryFootprintBytes ?? 0) > 0 ? entryFootprintBytes : nil
        self.residentBytes = residentBytes
        self.availableBytes = availableBytes
        self.mlxActiveBytes = mlxActiveBytes
        self.mlxCacheBytes = mlxCacheBytes
        self.mlxPeakBytes = mlxPeakBytes
        self.thermalState = thermalState
        self.lowPowerMode = lowPowerMode
        self.batteryLevel = batteryLevel
        self.instrumentation = instrumentation
    }

    public var budgetFraction: Double {
        declaredBudgetBytes == 0 ? 0 : Double(peakFootprintBytes) / Double(declaredBudgetBytes)
    }

    /// The promise was kept.
    public var budgetRespected: Bool { peakFootprintBytes <= declaredBudgetBytes }

    /// Whether the declared budget bounds what this run *added* rather than
    /// what the process holds. The runtime declares it; nothing derives it.
    public var budgetsWhatTheRunAdds: Bool { entryFootprintBytes != nil }

    /// The current footprint on the same basis as ``declaredBudgetBytes`` and
    /// ``peakFootprintBytes`` — which is what a reader is comparing when a row
    /// prints "current of budget". Identical to ``footprintBytes`` on the
    /// absolute basis.
    public var budgetedFootprintBytes: UInt64 {
        guard let entry = entryFootprintBytes else { return footprintBytes }
        return footprintBytes > entry ? footprintBytes - entry : 0
    }

    /// What is left of the promise, measured from the high-water mark because
    /// the watermark never moves left: once a run has peaked this is the room
    /// it still has before the budget breaks. Zero once it has broken.
    public var budgetSpareBytes: UInt64 {
        declaredBudgetBytes > peakFootprintBytes ? declaredBudgetBytes - peakFootprintBytes : 0
    }

    /// Legacy telemetry predates the explicit availability bit and therefore
    /// retains the byte-accounting semantics it had when it was recorded.
    public var reportsByteAccounting: Bool { byteAccountingReported ?? true }
}

/// One fixed-window observation of model payload bytes completed into this
/// process.
///
/// This is deliberately narrower than a disk benchmark and stricter than a
/// request counter:
///
/// - it includes deterministic layer/global weights and routed-expert payloads;
/// - it includes successful read-ahead that is later discarded;
/// - it excludes catalogue, tokenizer, manifest, header, and download traffic;
/// - a byte is recorded only after the complete read succeeds;
/// - the interval is measured with a monotonic clock by the runner.
///
/// Page-cache hits are still reads completed into the process, so the derived
/// rate may exceed the physical link rate. Consumers should label this “model
/// data flow”, not “drive speed”.
public struct RunPayloadFlowSample: Sendable, Codable, Equatable {
    public let sequence: UInt64
    public let at: Date
    public let intervalSeconds: TimeInterval
    public let deterministicBytes: UInt64
    public let expertBytes: UInt64
    /// Sticky. Once a run loses exact byte evidence, later samples remain
    /// unusable even if their individual window would fit in UInt64.
    public let didOverflow: Bool

    public init(
        sequence: UInt64, at: Date, intervalSeconds: TimeInterval,
        deterministicBytes: UInt64, expertBytes: UInt64,
        didOverflow: Bool = false
    ) {
        self.sequence = sequence
        self.at = at
        self.intervalSeconds = intervalSeconds
        self.deterministicBytes = deterministicBytes
        self.expertBytes = expertBytes
        self.didOverflow = didOverflow
    }

    public var totalBytes: UInt64? {
        guard !didOverflow else { return nil }
        let total = deterministicBytes.addingReportingOverflow(expertBytes)
        return total.overflow ? nil : total.partialValue
    }

    public var isValid: Bool {
        intervalSeconds.isFinite && intervalSeconds > 0 && totalBytes != nil
    }

    public var deterministicBytesPerSecond: Double? {
        guard isValid else { return nil }
        return Double(deterministicBytes) / intervalSeconds
    }

    public var expertBytesPerSecond: Double? {
        guard isValid else { return nil }
        return Double(expertBytes) / intervalSeconds
    }
}

public struct RunPhase: Sendable, Equatable {
    public let name: String
    public let generationStage: RunGenerationStage?
    public let fraction: Double?
    public let detail: String
    /// Set while a prompt is being replayed: a conversation whose saved state
    /// was missing, refused or stale is rebuilt before the reply, and this
    /// says which id of how many the rebuild has reached. Nil for every other
    /// pass, and for every runner that never replays.
    public let replay: RunReplayProgress?
    /// Set while a prompt is being read in: which of its passes is running,
    /// of how many it takes before the first generated token. Nil once the
    /// reply has begun, and for every runner that does not count its prompt
    /// passes.
    public let promptPass: RunPromptPassProgress?

    public init(
        name: String, generationStage: RunGenerationStage? = nil,
        fraction: Double? = nil, detail: String = "", replay: RunReplayProgress? = nil,
        promptPass: RunPromptPassProgress? = nil
    ) {
        self.name = name
        self.generationStage = generationStage
        self.fraction = fraction
        self.detail = detail
        self.replay = replay
        self.promptPass = promptPass
    }
}

/// Which pass of a prompt is running: `pass` of `of`, both one-based,
/// `pass <= of`.
public struct RunPromptPassProgress: Sendable, Codable, Equatable {
    public let pass: Int
    public let of: Int

    public init(pass: Int, of: Int) {
        self.pass = pass
        self.of = of
    }
}

/// Which prompt id a replay is on, counted over the whole conversation's
/// prompt: `token` of `of`, both one-based, `token <= of`.
public struct RunReplayProgress: Sendable, Codable, Equatable {
    public let token: Int
    public let of: Int

    public init(token: Int, of: Int) {
        self.token = token
        self.of = of
    }
}

public struct TokenEvent: Sendable, Equatable, Identifiable {
    /// 0 is the token the prefill produced. Also the identity: within one run a
    /// token's position is what distinguishes it, and two runs' events are
    /// never mixed in one list.
    public var id: Int { index }
    public let index: Int
    public let tokenID: Int
    /// Nil when the runner carries no vocabulary.
    public let text: String?
    public let secondsSincePreviousToken: Double
    public let isPrefillToken: Bool
    /// Nil unless `captureRoutingMargins` was on.
    public let top1Top2Gap: Double?
    /// What the runner's stream reader did since the previous token, where it
    /// has one: for the prefill token the whole prefill, then one decode pass.
    public var streamReader: RunStreamReaderPass?

    public init(
        index: Int, tokenID: Int, text: String?, secondsSincePreviousToken: Double,
        isPrefillToken: Bool, top1Top2Gap: Double? = nil,
        streamReader: RunStreamReaderPass? = nil
    ) {
        self.index = index
        self.tokenID = tokenID
        self.text = text
        self.secondsSincePreviousToken = secondsSincePreviousToken
        self.isPrefillToken = isPrefillToken
        self.top1Top2Gap = top1Top2Gap
        self.streamReader = streamReader
    }
}

/// A stream reader's share of one pass: the threads that read a model's
/// streamed weights ahead of the pass (Qwen4's). Whether the pass waited on
/// storage, and at what rate the reader read, without guessing from the
/// token's seconds.
public struct RunStreamReaderPass: Sendable, Codable, Equatable {
    /// Wall seconds with at least one read in flight.
    public var busySeconds: Double
    /// Bytes its reads finished with.
    public var bytes: UInt64
    /// Seconds the pass waited for an item.
    public var waitSeconds: Double
    /// Reads finished, and the reads it keeps in flight.
    public var reads: Int
    public var readsInFlight: Int

    public init(busySeconds: Double, bytes: UInt64, waitSeconds: Double, reads: Int, readsInFlight: Int) {
        self.busySeconds = busySeconds
        self.bytes = bytes
        self.waitSeconds = waitSeconds
        self.reads = reads
        self.readsInFlight = readsInFlight
    }
}

/// What the runner agreed to after metadata and runtime preflight, but before
/// model payload materialisation begins.
public struct RunAcceptance: Sendable, Equatable {
    public let handle: RunHandleID
    public let model: ModelID
    public let declaredBudgetBytes: UInt64
    /// The plan the runner accepted, not a plan reconstructed after the run.
    public let pinPlan: PinPlan?
    public let effectiveKnobs: RunKnobs
    public let artifactRoot: String
    public let startedAt: Date
    /// What the budget bought, for a runner whose plan is not a ``PinPlan``
    /// (Qwen4's rungs): stated once the weights are open, from the arrays.
    public let residency: RunResidency?

    public init(
        handle: RunHandleID, model: ModelID, declaredBudgetBytes: UInt64,
        pinPlan: PinPlan? = nil,
        effectiveKnobs: RunKnobs, artifactRoot: String, startedAt: Date,
        residency: RunResidency? = nil
    ) {
        self.handle = handle
        self.model = model
        self.declaredBudgetBytes = declaredBudgetBytes
        self.pinPlan = pinPlan
        self.effectiveKnobs = effectiveKnobs
        self.artifactRoot = artifactRoot
        self.startedAt = startedAt
        self.residency = residency
    }
}

/// What a run holds in memory for its whole length and what it reads from
/// storage every pass, as the runner states it at acceptance.
public struct RunResidency: Sendable, Codable, Equatable {
    /// The runner's name for the plan (a Qwen4 rung: `floor`, `layer-dense`,
    /// `layer-dense-and-head`, `everything`).
    public let plan: String
    /// Bytes held for the run, by kind, measured from what was loaded.
    /// Kinds with nothing held are absent.
    public let residentBytes: [String: UInt64]
    /// The kinds read from storage every pass, in the order a pass reads them.
    public let streams: [String]
    /// What the plan was priced at, when the runner prices one.
    public let requiredBytes: UInt64?
    /// Routed experts each layer holds across tokens in an elastic pool
    /// (0 when streaming; nil when the runner uses no elastic pool).
    public let heldExpertsPerLayer: Int?
    /// Bytes reserved by those slabs once every layer has run.
    public let heldExpertBytes: UInt64?
    /// Drafts a speculative cycle makes at most (Qwen4's MTP head); 0 when
    /// the run decodes one token a pass; nil when the runner has no drafter.
    public let mtpDepth: Int?
    /// What drafting adds to the plan, priced (``mtpDepth`` > 0).
    public let mtpBytes: UInt64?
    /// What the run asked the system to keep in memory of what it holds, and
    /// what it was granted; nil when it asked nothing.
    public let weightLock: RunWeightLock?
    /// How the held width was chosen: the rule's inputs, the width each bound
    /// allows, and which one bound; nil when the runner sizes no pool.
    public let heldExpertRule: RunHeldExpertRule?

    public init(
        plan: String, residentBytes: [String: UInt64], streams: [String],
        requiredBytes: UInt64? = nil,
        heldExpertsPerLayer: Int? = nil, heldExpertBytes: UInt64? = nil,
        mtpDepth: Int? = nil, mtpBytes: UInt64? = nil,
        weightLock: RunWeightLock? = nil, heldExpertRule: RunHeldExpertRule? = nil
    ) {
        self.heldExpertRule = heldExpertRule
        self.mtpDepth = mtpDepth
        self.mtpBytes = mtpBytes
        self.plan = plan
        self.residentBytes = residentBytes
        self.streams = streams
        self.requiredBytes = requiredBytes
        self.heldExpertsPerLayer = heldExpertsPerLayer
        self.heldExpertBytes = heldExpertBytes
        self.weightLock = weightLock
    }

    public var totalResidentBytes: UInt64 { residentBytes.values.reduce(0, +) }
}

/// A request to keep a run's resident weights in physical memory, so the
/// system neither pages them out nor compresses them (`mlock`), and what the
/// system granted. The bytes are ones the run already holds: a lock adds
/// nothing to the footprint.
public struct RunWeightLock: Sendable, Codable, Equatable {
    /// The call made: `mlock`.
    public let call: String
    /// What was asked to be kept: the kinds (`layerDense`, `finalMixer`,
    /// `head`) whose allocations were asked for, and their bytes.
    public let kinds: [String]
    public let requestedBytes: UInt64
    public let requestedRegions: Int
    /// What the system keeps.
    public let lockedBytes: UInt64
    public let lockedRegions: Int
    /// `locked` when every region was granted, `partial` when some were,
    /// `refused` when none was.
    public let result: String
    /// The first refusal as the call reported it (`ENOMEM (12): ...`); nil
    /// when nothing was refused.
    public let error: String?
    /// The process's `RLIMIT_MEMLOCK` soft limit when the lock was asked for;
    /// nil when it is unlimited.
    public let memlockLimitBytes: UInt64?
    /// The bytes kept, by kind; nil in records written before it existed.
    public let lockedBytesByKind: [String: UInt64]?

    public init(
        call: String = "mlock", kinds: [String], requestedBytes: UInt64, requestedRegions: Int,
        lockedBytes: UInt64, lockedRegions: Int, error: String?, memlockLimitBytes: UInt64?,
        lockedBytesByKind: [String: UInt64]? = nil
    ) {
        self.lockedBytesByKind = lockedBytesByKind
        self.call = call
        self.kinds = kinds
        self.requestedBytes = requestedBytes
        self.requestedRegions = requestedRegions
        self.lockedBytes = lockedBytes
        self.lockedRegions = lockedRegions
        self.result =
            lockedRegions == requestedRegions && requestedRegions > 0
            ? "locked" : lockedRegions == 0 ? "refused" : "partial"
        self.error = error
        self.memlockLimitBytes = memlockLimitBytes
    }

    /// Whether every region asked for is kept.
    public var isComplete: Bool { result == "locked" }
}

/// How a run chose the routed experts each layer holds across tokens: the
/// device's terms, the turn's, and the width each bound allows. The width is
/// the least of them; ``bound`` names which one set it.
public struct RunHeldExpertRule: Sendable, Codable, Equatable {
    /// The device's physical memory.
    public let physicalMemoryBytes: UInt64
    /// The per-process limit the system enforces; nil where it enforces none.
    public let processLimitBytes: UInt64?
    /// The process footprint the turn's budget is measured from.
    public let entryFootprintBytes: UInt64
    /// `os_proc_available_memory()` when the turn started; nil where the
    /// platform has none.
    public let availableAtStartBytes: UInt64?
    /// What the rule keeps available to the process after the plan.
    public let marginBytes: UInt64
    /// The device's memory the rule works in: the process limit, never more
    /// than physical memory; physical memory where there is no limit. Nil in
    /// records written before 2026-12-10, when the margin was a share of
    /// physical memory.
    public let deviceMemoryBytes: UInt64?
    /// The margin is one part in this many of ``deviceMemoryBytes``; nil in
    /// records written before 2026-12-10.
    public let marginDivisor: UInt64?
    /// The most a plan may require so that the margin stays: the device's
    /// memory less the entry footprint and the margin.
    public let ceilingBytes: UInt64
    /// The widest the budget funds, the widest the margin allows, the widest
    /// the GPU's residency ceiling and buffer limit allow, and a width set by
    /// hand; nil where that bound does not apply.
    public let budgetWidth: Int
    public let marginWidth: Int?
    public let deviceWidth: Int
    public let statedWidth: Int?
    /// The width chosen by the adaptive cost model (memory headroom, read rate,
    /// compute cost, and hit curve); nil when no cost profile was supplied.
    public let adaptiveWidth: Int?
    /// The width taken.
    public let width: Int
    /// `budget`, `margin`, `adaptive`, `device`, `stated`, `everyExpert` or `none`
    /// (the budget funds not even one token's experts).
    public let bound: String

    public init(
        physicalMemoryBytes: UInt64, processLimitBytes: UInt64?, entryFootprintBytes: UInt64,
        availableAtStartBytes: UInt64?, marginBytes: UInt64, ceilingBytes: UInt64,
        budgetWidth: Int, marginWidth: Int?, deviceWidth: Int, statedWidth: Int?, width: Int,
        bound: String, deviceMemoryBytes: UInt64? = nil, marginDivisor: UInt64? = nil,
        adaptiveWidth: Int? = nil
    ) {
        self.deviceMemoryBytes = deviceMemoryBytes
        self.marginDivisor = marginDivisor
        self.physicalMemoryBytes = physicalMemoryBytes
        self.processLimitBytes = processLimitBytes
        self.entryFootprintBytes = entryFootprintBytes
        self.availableAtStartBytes = availableAtStartBytes
        self.marginBytes = marginBytes
        self.ceilingBytes = ceilingBytes
        self.budgetWidth = budgetWidth
        self.marginWidth = marginWidth
        self.deviceWidth = deviceWidth
        self.statedWidth = statedWidth
        self.adaptiveWidth = adaptiveWidth
        self.width = width
        self.bound = bound
    }
}

public struct ThermalTransition: Sendable, Codable, Equatable {
    public let state: ThermalStateName
    public let atSeconds: Double
    public let phase: String

    public init(state: ThermalStateName, atSeconds: Double, phase: String) {
        self.state = state
        self.atSeconds = atSeconds
        self.phase = phase
    }
}

/// A digest is evidence about one specific logits vector, not about a run in
/// the abstract. The token index prevents a multi-token run from silently
/// comparing its final logits with an earlier pass's keeper value.
public struct RunLogitsDigest: Sendable, Codable, Equatable {
    public enum Algorithm: String, Sendable, Codable { case sha256 }

    public let algorithm: Algorithm
    public let tokenIndex: Int
    public let hex: String

    public init(algorithm: Algorithm = .sha256, tokenIndex: Int, hex: String) {
        self.algorithm = algorithm
        self.tokenIndex = tokenIndex
        self.hex = hex
    }

    public var isValid: Bool {
        tokenIndex >= 0 && hex.count == 64 && hex.utf8.allSatisfy {
            (48...57).contains($0) || (97...102).contains($0)
        }
    }
}

/// Which pass a run's one-token decode steps took, for a runner with more
/// than one (Qwen4's native decode pass beside MLX's), and how many steps
/// each took in this run.
public struct RunDecodePass: Sendable, Codable, Equatable {
    public enum Kind: String, Sendable, Codable {
        case native
        case mlx
    }

    /// The pass that ran: `native` when at least one step went through the
    /// native pass, `mlx` otherwise.
    public let pass: Kind
    /// One-token decode steps through the native pass.
    public let nativeSteps: Int
    /// One-token decode steps the native pass left to MLX's (a position it
    /// does not cover); 0 when the run did not ask for the native pass.
    public let fallbackSteps: Int
    /// Speculative verify passes, through the native pass when the run asks
    /// for it, otherwise through MLX's; 0 for a run that did not draft.
    public let verifyPasses: Int
    /// Bytes the native pass held beside the model's arrays at the run's
    /// end; 0 when none was made.
    public let nativeBytes: UInt64
    /// Bytes the run's plan priced for the native pass; 0 when it priced none.
    public let plannedNativeBytes: UInt64
    /// With the native pass's overlap of held experts and missed reads
    /// asked for, the layers that overlapped over the run's native steps;
    /// nil when it was not asked for, or the native pass was not.
    public let overlappedLayers: Int?
    /// The read and FMA probe the reply made after its last decode step,
    /// when at least one step took the native pass; nil otherwise, and in
    /// records written before 2026-12-13.
    public var readProbe: RunReadProbe? = nil
    /// With the native pass's reads of guessed experts asked for and priced,
    /// what they did over the reply; nil otherwise, and in older records.
    public var prefetch: RunExpertPrefetch? = nil

    public init(
        pass: Kind, nativeSteps: Int, fallbackSteps: Int, verifyPasses: Int,
        nativeBytes: UInt64, plannedNativeBytes: UInt64, overlappedLayers: Int? = nil
    ) {
        self.pass = pass
        self.nativeSteps = nativeSteps
        self.fallbackSteps = fallbackSteps
        self.verifyPasses = verifyPasses
        self.nativeBytes = nativeBytes
        self.plannedNativeBytes = plannedNativeBytes
        self.overlappedLayers = overlappedLayers
    }
}

/// What a native decode pass's reads of guessed experts did: each layer's
/// experts guessed once the layer before it had run, and the guesses its
/// held pool did not hold read while the layer's attention half ran.
public struct RunExpertPrefetch: Sendable, Codable, Equatable {
    /// Layers whose guesses were read, and of them those whose own routing
    /// had not finished on the GPU when the reads were queued.
    public let guessedLayers: Int
    public let ledLayers: Int
    /// Guessed experts read, and those skipped for want of a staging slot,
    /// and staged reads that failed.
    public let guessReads: Int
    public let skipped: Int
    public let failed: Int
    /// Experts the guessed layers' routing found not held, and of them those
    /// a guess had read: the guesses' recall is `covered / misses`, the
    /// bytes they read against the misses' `guessReads / misses`.
    public let misses: Int
    public let covered: Int

    public init(
        guessedLayers: Int, ledLayers: Int, guessReads: Int, skipped: Int, failed: Int, misses: Int,
        covered: Int
    ) {
        self.guessedLayers = guessedLayers
        self.ledLayers = ledLayers
        self.guessReads = guessReads
        self.skipped = skipped
        self.failed = failed
        self.misses = misses
        self.covered = covered
    }

    /// What was done since `earlier`, counts of the same life.
    public func subtracting(_ earlier: RunExpertPrefetch) -> RunExpertPrefetch {
        RunExpertPrefetch(
            guessedLayers: guessedLayers - earlier.guessedLayers, ledLayers: ledLayers - earlier.ledLayers,
            guessReads: guessReads - earlier.guessReads, skipped: skipped - earlier.skipped,
            failed: failed - earlier.failed, misses: misses - earlier.misses, covered: covered - earlier.covered)
    }
}

public struct RunSummary: Sendable, Codable, Equatable {
    public let handle: RunHandleID
    public let model: ModelID
    public let tokenIDs: [Int]
    public let text: String?
    public let wallSeconds: Double
    public let tokensPerSecond: Double?
    public let finalTelemetry: RunTelemetry
    public let peakFootprintBytes: UInt64
    public let budgetRespected: Bool
    public let thermalTrail: [ThermalTransition]
    /// SHA-256 of the logits bytes the runner actually produced, when the
    /// runner captured them. `nil` is deliberately different from a fixture
    /// digest: callers may omit the reproducibility footer, but must never
    /// invent a measurement the runner did not make.
    public let logitsDigest: RunLogitsDigest?
    /// The scenario's own result JSON, byte for byte. MinirunKit does not
    /// re-summarize it: spec §17.4's record belongs to the scenario that
    /// produced it, and a second summary is a second thing to keep in sync.
    public let resultJSON: Data?
    public let resultJSONFilename: String?
    public let headline: String
    public let lines: [String]
    public let gitRevision: String
    /// Why the generated ids end: `eos` when the last of ``tokenIDs`` is the
    /// model's end-of-turn id (it is counted among them), `length` at the
    /// limit; nil when the runner does not say, and for a stopped run.
    public let finishReason: String?
    /// Which pass the decode steps took, for a runner that has more than one;
    /// nil otherwise.
    public var decodePass: RunDecodePass? = nil
    /// Cumulative Dual-FD Selective UBC Victim Cache telemetry for this turn,
    /// when enabled on the active v2 expert reader; nil otherwise.
    public var ubcVictimCache: RunUBCVictimCacheStats? = nil
    /// Aggregate native held-walk command-buffer gaps summed over this turn's
    /// native passes; nil when no pass measured walk gaps.
    public var walkGaps: RunWalkGaps? = nil
    /// Metal GPU capability snapshot reported by the system default device;
    /// nil when no Metal device is available.
    public var gpuCapabilities: MetalCapabilities? = nil

    public init(
        handle: RunHandleID, model: ModelID, tokenIDs: [Int], text: String?,
        wallSeconds: Double, tokensPerSecond: Double?, finalTelemetry: RunTelemetry,
        peakFootprintBytes: UInt64, budgetRespected: Bool,
        thermalTrail: [ThermalTransition], logitsDigest: RunLogitsDigest? = nil,
        resultJSON: Data?, resultJSONFilename: String?,
        headline: String, lines: [String], gitRevision: String,
        finishReason: String? = nil
    ) {
        self.finishReason = finishReason
        self.handle = handle
        self.model = model
        self.tokenIDs = tokenIDs
        self.text = text
        self.wallSeconds = wallSeconds
        self.tokensPerSecond = tokensPerSecond
        self.finalTelemetry = finalTelemetry
        self.peakFootprintBytes = peakFootprintBytes
        self.budgetRespected = budgetRespected
        self.thermalTrail = thermalTrail
        self.logitsDigest = logitsDigest
        self.resultJSON = resultJSON
        self.resultJSONFilename = resultJSONFilename
        self.headline = headline
        self.lines = lines
        self.gitRevision = gitRevision
    }
}

public enum RunEvent: Sendable {
    case accepted(RunAcceptance)
    case phase(RunPhase)
    case token(TokenEvent)
    case telemetry(RunTelemetry)
    /// Where one completed pass's wall time went. Emitted at the same boundary
    /// as the pass's token, and only when the engine's own subtraction produced
    /// a decomposition it can stand behind — a split that cannot be trusted is
    /// worse than none, so a runner that cannot attribute a pass says nothing
    /// rather than publishing zeros.
    case phaseSummary(RunPhaseSummary)
    case log(String)
    case finished(RunSummary)
    case cancelled(RunSummary)
}

public enum RunError: Error, Equatable, CustomStringConvertible {
    case budgetBelowMinimum(declared: UInt64, minimum: UInt64, model: ModelID)
    case knobNotSupported(name: String, byModel: ModelID)
    case knobOutOfRange(name: String, value: String, allowed: String)
    case promptNotSupported(reason: String)
    case tooManyTokens(requested: Int, maximum: Int, model: ModelID)
    case artifactNotReady(String)
    case artifactLayoutMismatch(expected: ArtifactLayout, atPath: String)
    case scopeRefused(path: String)
    case budgetExceeded(peakBytes: UInt64, declaredBytes: UInt64)
    case pinPlanBudgetMismatch(planBytes: UInt64, declaredBytes: UInt64)
    case pinPlanAccountingMismatch
    case pinPlanInvalid(String)
    case pinPlanUnitUnsupported(String)
    case runnerUnavailable(ModelID, reason: String)
    case cancelled
    /// The scenario's own error text, verbatim. Never reworded — a reworded
    /// error is a second story about the same failure.
    case underlying(String)

    public var description: String {
        switch self {
        case .budgetBelowMinimum(let declared, let minimum, let model):
            return
                "\(model) asked for \(declared) bytes; this runtime requires at least \(minimum)"
        case .knobNotSupported(let name, let model):
            return "\(model)'s runner cannot honour '\(name)'"
        case .knobOutOfRange(let name, let value, let allowed):
            return "\(name) is \(value); allowed: \(allowed)"
        case .promptNotSupported(let reason):
            return "this prompt cannot be used: \(reason)"
        case .tooManyTokens(let requested, let maximum, let model):
            return "\(model)'s runner produces at most \(maximum) tokens; \(requested) were asked for"
        case .artifactNotReady(let what):
            return "the artifact is not ready: \(what)"
        case .artifactLayoutMismatch(let expected, let path):
            return "'\(path)' is not a \(expected.rawValue) artifact"
        case .scopeRefused(let path):
            return "access to '\(path)' was refused"
        case .budgetExceeded(let peak, let declared):
            return "peak footprint \(peak) exceeded the declared budget \(declared)"
        case .pinPlanBudgetMismatch(let plan, let declared):
            return "the memory plan is for \(plan) bytes, but this run declares \(declared)"
        case .pinPlanAccountingMismatch:
            return "the memory plan does not balance its residency and per-token byte accounts"
        case .pinPlanInvalid(let reason):
            return "the memory plan is invalid: \(reason)"
        case .pinPlanUnitUnsupported(let unit):
            return "this runner cannot honour the memory plan's \(unit) tier"
        case .runnerUnavailable(let model, let reason):
            return "no runner for \(model): \(reason)"
        case .cancelled:
            return "cancelled"
        case .underlying(let text):
            return text
        }
    }
}

/// A run in progress.
public struct RunSession: Sendable {
    public let handle: RunHandleID
    /// The stream **is** the run: consuming it is what observes progress, and
    /// abandoning it is one of the two ways to stop.
    public let events: AsyncThrowingStream<RunEvent, Error>
    /// Fixed-window model payload flow, independent of layer/token events.
    /// Nil means this runner does not provide comparable flow evidence.
    public let payloadFlow: AsyncStream<RunPayloadFlowSample>?
    public let cancel: @Sendable () -> Void

    public init(
        handle: RunHandleID, events: AsyncThrowingStream<RunEvent, Error>,
        payloadFlow: AsyncStream<RunPayloadFlowSample>? = nil,
        cancel: @escaping @Sendable () -> Void
    ) {
        self.handle = handle
        self.events = events
        self.payloadFlow = payloadFlow
        self.cancel = cancel
    }
}

/// What the app binds against.
///
/// Cancellation has two doors and both close the same latch: ``RunSession/cancel``
/// or cancelling the task consuming ``RunSession/events``. A cancelled run ends
/// as `RunEvent.cancelled(RunSummary)` — a named failure class, never a
/// silently short result.
public protocol RunnerFacade: Sendable {
    var capabilities: RunnerCapabilities { get }

    /// Refuses **before a byte is read**: a budget below the measured minimum,
    /// a knob this runner cannot honour, a text prompt with no tokenizer, a
    /// root that is not this layout.
    func validate(_ request: RunRequest) throws

    /// Calls ``validate(_:)`` first.
    func start(_ request: RunRequest) throws -> RunSession
}

extension RunnerFacade {
    /// The checks every runner owes, in one place so they cannot drift apart.
    /// A runner's own `validate` calls this and then adds what only it knows.
    public func validateCommon(_ request: RunRequest) throws {
        let capabilities = self.capabilities
        guard request.model == capabilities.model else {
            throw RunError.runnerUnavailable(
                request.model, reason: "this runner runs \(capabilities.model)")
        }
        guard request.memoryBudgetBytes >= capabilities.minimumBudgetBytes else {
            throw RunError.budgetBelowMinimum(
                declared: request.memoryBudgetBytes,
                minimum: capabilities.minimumBudgetBytes, model: capabilities.model)
        }
        guard request.maximumNewTokens >= 1 else {
            throw RunError.knobOutOfRange(
                name: "maximumNewTokens", value: "\(request.maximumNewTokens)", allowed: ">= 1")
        }
        guard request.maximumNewTokens <= capabilities.maximumNewTokens else {
            throw RunError.tooManyTokens(
                requested: request.maximumNewTokens, maximum: capabilities.maximumNewTokens,
                model: capabilities.model)
        }
        if case .text = request.prompt, !capabilities.acceptsTextPrompts {
            throw RunError.promptNotSupported(
                reason: "\(capabilities.model)'s runner carries no tokenizer vocabulary, so it takes token ids")
        }
        if case .tokenIDs(let ids) = request.prompt, ids.isEmpty {
            throw RunError.promptNotSupported(reason: "the prompt has no tokens")
        }
        if let plan = request.pinPlan {
            guard capabilities.supportsPinPlan else {
                throw RunError.pinPlanUnitUnsupported(
                    "\(capabilities.model.rawValue) runtime")
            }
            guard plan.budgetBytes == request.memoryBudgetBytes else {
                throw RunError.pinPlanBudgetMismatch(
                    planBytes: plan.budgetBytes, declaredBytes: request.memoryBudgetBytes)
            }
            if let reason = plan.runtimeValidationError {
                if !plan.isResidencyBalanced || !plan.isAccountingBalanced {
                    throw RunError.pinPlanAccountingMismatch
                }
                throw RunError.pinPlanInvalid(reason)
            }
            guard plan.requestedMaximumNewTokens == request.maximumNewTokens else {
                throw RunError.pinPlanInvalid(
                    "the plan is for \(plan.requestedMaximumNewTokens ?? 0) new tokens, but "
                        + "this run requests \(request.maximumNewTokens)")
            }
        }
        _ = try request.knobs.validated(for: capabilities)
    }
}

/// The one latch both cancellation doors close.
///
/// A small class rather than a `Task`-based mechanism because the thing being
/// cancelled is a *blocking* forward pass on a dedicated thread: it cannot
/// await anything, so it polls, and what it polls has to be safe to read from
/// any thread.
public final class RunCancellationLatch: @unchecked Sendable {

    private let lock = NSLock()
    private var cancelled = false

    public init() {}

    public var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancelled
    }

    public func cancel() {
        lock.lock()
        cancelled = true
        lock.unlock()
    }

    /// Throws ``RunError/cancelled`` if the latch is closed. Called at every
    /// point a run can be interrupted; a loop that does not call it is a loop
    /// the Stop button cannot stop.
    public func check() throws {
        if isCancelled { throw RunError.cancelled }
    }
}

import Foundation
import MLXBridge
import MinirunKit
import ModelAdapters
import StorageCore

/// DeepSeek V4.1 Flash decoded from one completely verified unit-bundle
/// artifact.
///
/// The shape is ``DeepSeekV4DecodeRunner``'s, deliberately: two scales, the same
/// evidence gate before a session may start, the same refusal-not-clamp rule on
/// every knob, and the same rooted authority on every open. What differs is what
/// the knobs *mean*, because a V4.1 expert is half a tile and a V4 expert is a
/// whole one.
public struct DeepSeekV41DecodeRunner: RunnerFacade {
    public enum Scale: Sendable, Equatable {
        case stated(minimumBudgetBytes: UInt64, maximumNewTokens: Int)
        /// The measured product boundary.
        case product
    }

    /// Only knobs the V4.1 pool and output head consume.
    ///
    /// `expertProjectionPrefetch` and `expertCrossLayerPrefetch` are absent, and
    /// not by oversight: the V4.1 pool is keyed on `(unit, projection, tile)`
    /// and one `prefetch` call queues **all three** projections of the block's
    /// routed set, so projection prefetch is not an option a run can turn off.
    /// A cross-block window has nothing to queue for the same reason V4's needs
    /// run-scoped backends and V4.1 has no per-block backend to be scoped
    /// against: the pool is already the run's.
    public static let knobs: Set<String> = [
        "expertReadAhead", "queueDepth", "expertPoolSlots",
        "mlxCacheLimitBytes", "logitChunkRows", "expertTileAdoption",
        "expertSlabPool", "expertSlabSlots",
    ]

    public let scale: Scale
    private let factory: any DeepSeekV41RunWorkloadFactory
    /// Whether the first block goes in one pass whatever the plan would
    /// take. False for every runner the product builds, whose plan takes the
    /// longest pass its budget holds and prefills a longer block in several
    /// (``DeepSeekV41ProductMemoryPlan/prefillPassTokens``). Only a
    /// measurement arm that must reproduce the reference's shape (one block
    /// at position 0) turns it on, through the internal initializer; its plan
    /// then prices that one pass and refuses a budget that cannot hold it.
    let prefillsFirstBlockInOnePass: Bool
    /// Where per-position logits go: the one a test names, else the
    /// environment's sink when ``instruments`` allows it, else none.
    let logitsDump: DeepSeekV4LogitsDump?
    /// Whether this run may take its instruments from the process environment
    /// (``DeepSeekV41Instruments``). `.off` for every runner the public
    /// initializers build, which are the only ones the App can reach.
    let instruments: DeepSeekV41Instruments

    /// False for every runner the App can build: such a run reads none of the
    /// `MINIRUN_V41_*` instrument variables (``DeepSeekV41Instruments``).
    public var claimsEnvironmentInstruments: Bool { instruments.claimsEnvironment }

    public init(scale: Scale) {
        self.init(
            scale: scale,
            factory: DeepSeekV41ArtifactWorkloadFactory(
                allowsAdaptivePerLayerSlab: scale != .product))
    }

    /// A run that restores and/or writes a conversation's generation state.
    /// See ``DeepSeekV41SessionOptions``.
    public init(scale: Scale, session: DeepSeekV41SessionOptions) {
        self.init(
            scale: scale,
            factory: DeepSeekV41ArtifactWorkloadFactory(
                session: session, allowsAdaptivePerLayerSlab: scale != .product))
    }

    init(
        scale: Scale, factory: any DeepSeekV41RunWorkloadFactory,
        prefillsFirstBlockInOnePass: Bool = false,
        logitsDump: DeepSeekV4LogitsDump? = nil,
        instruments: DeepSeekV41Instruments = .off
    ) {
        self.scale = scale
        self.factory = factory
        self.prefillsFirstBlockInOnePass = prefillsFirstBlockInOnePass
        self.logitsDump = logitsDump ?? instruments.logitsDump()
        self.instruments = instruments
    }

    /// A product-scale or stated run that prefills its first block in one
    /// pass, the reference's shape, for an arm compared against a reference
    /// run, and the measurement arms' way to allow the instruments
    /// (`instruments: .fromEnvironment`). Not reachable from the App.
    init(
        scale: Scale, session: DeepSeekV41SessionOptions?,
        prefillsFirstBlockInOnePass: Bool,
        logitsDump: DeepSeekV4LogitsDump? = nil,
        instruments: DeepSeekV41Instruments = .off
    ) {
        self.init(
            scale: scale,
            factory: DeepSeekV41ArtifactWorkloadFactory(
                session: session, instruments: instruments,
                allowsAdaptivePerLayerSlab: scale != .product,
                prefillsFirstBlockInOnePass: prefillsFirstBlockInOnePass),
            prefillsFirstBlockInOnePass: prefillsFirstBlockInOnePass,
            logitsDump: logitsDump, instruments: instruments)
    }

    public var capabilities: RunnerCapabilities {
        let minimum: UInt64
        let maximum: Int
        switch scale {
        case .stated(let minimumBudgetBytes, let maximumNewTokens):
            minimum = minimumBudgetBytes
            maximum = maximumNewTokens
        case .product:
            minimum = DeepSeekV41ProductMemoryBudget.minimumBudgetBytes
            // The longest reply any budget this device can declare could hold.
            // A run is admitted by its own plan at its own budget.
            maximum = DeepSeekV41ProductMemoryBudget.replyCeiling(
                declaredBudgetBytes: DeepSeekV41ProductMemoryBudget.deviceMemoryBytes)
        }
        return RunnerCapabilities(
            model: .deepseekV41Flash,
            layout: .v41FlashUnitBundle,
            supportedKnobs: Self.knobs,
            minimumBudgetBytes: minimum,
            maximumNewTokens: maximum,
            // A new chat asks for the reply the platform's floor is priced at;
            // the field offers up to what its budget holds.
            defaultNewTokens: DeepSeekV41ProductMemoryBudget.currentPolicy.floorNewTokens,
            acceptsTextPrompts: false,
            requiresMLX: true,
            tokenEventGranularity: .perPass)
    }

    /// The most new tokens a turn of `promptTokenCount` ids can ask for at
    /// this budget: the context ``DeepSeekV41ProductMemoryBudget/maximumContextPositions(declaredBudgetBytes:config:expertPoolBytes:mlxCacheBytes:pinnedDeterministicBytes:expertTileStrideBytes:retainedHostBytes:policy:gatherStacksOperands:)``
    /// holds with the scale's default MLX cache and nothing pinned, less the
    /// prompt. Nothing pinned at either scale, because a stated run pins only
    /// from what its conversation leaves (`planPinnedTier` prices the
    /// conversation first). 0 when not even one token fits.
    public static func replyCeiling(
        scale: Scale, declaredBudgetBytes: UInt64, config: DeepSeekV41Config,
        promptTokenCount: Int, expertPoolBytes: UInt64, expertTileStrideBytes: UInt64,
        retainedHostBytes: UInt64,
        policy: DeepSeekV41ProductMemoryBudget.Policy = DeepSeekV41ProductMemoryBudget
            .currentPolicy
    ) throws -> Int {
        let cache = DeepSeekV41EffectiveKnobs.defaultMLXCacheLimitBytes(
            scale: scale, declaredBudgetBytes: declaredBudgetBytes)
        let positions = try DeepSeekV41ProductMemoryBudget.maximumContextPositions(
            declaredBudgetBytes: declaredBudgetBytes, config: config,
            expertPoolBytes: expertPoolBytes, mlxCacheBytes: UInt64(max(0, cache)),
            expertTileStrideBytes: expertTileStrideBytes,
            retainedHostBytes: retainedHostBytes, policy: policy)
        return max(0, positions - max(1, promptTokenCount) + 1)
    }

    public func validate(_ request: RunRequest) throws {
        #if !arch(arm64)
            throw RunError.runnerUnavailable(
                .deepseekV41Flash,
                reason: "the MLX V4.1 runtime requires Apple silicon")
        #else
            try validateCommon(request)
            guard capabilities.maximumNewTokens >= 1 else {
                throw RunError.runnerUnavailable(
                    .deepseekV41Flash,
                    reason: "this runner was created without a positive token ceiling")
            }
            if request.artifact.scope?.isReleased == true {
                throw RunError.scopeRefused(path: request.artifact.root.path)
            }
            _ = try DeepSeekV41EffectiveKnobs.resolve(
                request.knobs, scale: scale,
                declaredBudgetBytes: request.memoryBudgetBytes)

            if factory.requiresRuntimeAuthority {
                guard let authority = request.artifact.runtimeAuthority else {
                    throw RunError.artifactNotReady(
                        "DeepSeek V4.1 requires complete verification and a rooted runtime "
                            + "authority")
                }
                guard authority.rootURL.standardizedFileURL.path
                    == request.artifact.root.standardizedFileURL.path
                else {
                    throw RunError.artifactNotReady(
                        "the rooted runtime authority does not name the requested V4.1 artifact")
                }
                try Self.validateExecutionEvidence(authority)
                try authority.validateCurrentBinding()
            }
        #endif
    }

    public func start(_ request: RunRequest) throws -> RunSession {
        try validate(request)
        let knobs = try DeepSeekV41EffectiveKnobs.resolve(
            request.knobs, scale: scale,
            declaredBudgetBytes: request.memoryBudgetBytes)
        let handle = RunHandleID()
        let cancellation = DeepSeekV4RunCancellation(
            boundaryReclaim: knobs.boundaryReclaim(
                declaredBudgetBytes: request.memoryBudgetBytes))
        let (events, continuation) = AsyncThrowingStream<RunEvent, Error>.makeStream()
        let engine = DeepSeekV41RunEngine(
            request: request, capabilities: capabilities, knobs: knobs,
            enforcesProductMemoryPolicy: scale == .product,
            prefillsFirstBlockInOnePass: prefillsFirstBlockInOnePass,
            handle: handle, cancellation: cancellation, factory: factory,
            logitsDump: logitsDump,
            continuation: continuation)

        continuation.onTermination = { _ in cancellation.cancel() }
        let thread = Thread { engine.run() }
        thread.name = "minirun.v41-decode"
        thread.qualityOfService = .userInitiated
        thread.stackSize = 8 << 20
        thread.start()

        return RunSession(
            handle: handle, events: events,
            payloadFlow: cancellation.payloadFlow.stream,
            cancel: { cancellation.cancel() })
    }

    /// The publication facts that can be checked without reading a model byte.
    static func validateExecutionEvidence(
        _ authority: ArtifactRuntimeAuthority
    ) throws {
        let evidence = authority.evidence
        guard evidence.model == .deepseekV41Flash else {
            throw RunError.artifactNotReady(
                "verification evidence belongs to \(evidence.model), not DeepSeek V4.1 Flash")
        }
        guard evidence.index.shape == .singleSourceUnits,
            evidence.index.repositories.count == 1,
            let source = evidence.index.repositories.first,
            let sourceRevision = source.revision,
            !sourceRevision.isEmpty
        else {
            throw RunError.artifactLayoutMismatch(
                expected: .v41FlashUnitBundle, atPath: authority.rootURL.path)
        }
        guard let configuration = evidence.index.configuration else {
            throw RunError.artifactNotReady(
                "index.json does not bind a verified DeepSeek V4.1 config")
        }
        guard let tokenizer = evidence.index.tokenizer else {
            throw RunError.artifactNotReady(
                "index.json does not bind a verified DeepSeek V4.1 tokenizer")
        }
        guard configuration.sourceRepo == source.repoID,
            configuration.sourceRevision == sourceRevision,
            tokenizer.sourceRepo == source.repoID,
            tokenizer.sourceRevision == sourceRevision
        else {
            throw RunError.artifactNotReady(
                "the V4.1 config, tokenizer, and unit index do not share one source revision")
        }
        // The weights must be a release this runner's arithmetic is known to
        // serve (ADR 0024): the configuration and tokenizer are checked above
        // to be the container's own, and only a listed release is known to
        // carry the original's configuration, tokenizer and tensor table.
        guard
            DeepSeekV41Release.identify(
                sourceRepository: source.repoID, sourceRevision: sourceRevision) != nil
        else {
            throw RunError.artifactNotReady(
                "the container's weights, \(source.repoID)@\(sourceRevision), are not a "
                    + "known DeepSeek V4.1 release")
        }
        let paths = Set(authority.verifiedRepositoryPaths)
        // `inference-config.json` joins V4's four. It is the file the reference
        // runner reads and the one ADR 0020 made the authority, so a tree that
        // verified everything else and not it is a tree this runner refuses.
        let required = [
            "index.json", configuration.file, tokenizer.file, tokenizer.license,
            "inference-config.json",
        ]
        guard required.allSatisfy(paths.contains) else {
            throw RunError.artifactNotReady(
                "the fully verified tree omits a V4.1 runtime metadata file")
        }
    }
}

struct DeepSeekV41EffectiveKnobs: Sendable, Equatable {
    /// Tiles the pool reads ahead when a block's routed set is named.
    var expertReadAhead: Int
    var queueDepth: Int
    var expertPoolSlots: Int
    var mlxCacheLimitBytes: Int
    var logitChunkRows: Int
    var expertTileAdoption: Bool
    /// Whether the routed gather's operands and the output head's row windows
    /// are evaluated as they are built.
    ///
    /// Off is what every phase 3 arm measured: nothing evaluates inside
    /// `perExpertOutputs`' token loop or `streamedLogits`' window loop, so an
    /// N-token prefill holds 3N gather operands and the whole 1.32 GB head
    /// table alive until the next block's router evaluates. On, at most one
    /// token's three operands and one window are alive, and the run's widest
    /// term stops scaling with the prompt.
    ///
    /// It changes no arithmetic — `eval` forces a computation MLX would perform
    /// anyway, in the same order — which is why the fixture's whole-model test
    /// asserts both modes against the same reference logits.
    ///
    /// Its neighbour ``expertTileAdoption`` says whether a gather operand
    /// adopts its own page-aligned allocation instead of being copied into
    /// MLX-owned arrays — V4's knob of the same name, for the term V4.1's phase
    /// 3 record measured at 11.10 s of a 66.30 s pinned decode.
    var boundsLiveOperands: Bool
    /// How a multi-token pass walks each block's routed experts.
    ///
    /// Not a `RunKnobs` field, for the reason ``boundsLiveOperands`` is not:
    /// the product runs one schedule, and the record says which. Expert-major
    /// reads each block's union of routed experts once in file order instead
    /// of each token's six for that token alone; decode is the same either way.
    /// `DeepSeekV41ExpertScheduleTests` holds the two to the same ids.
    var expertSchedule: DeepSeekV41ExpertSchedule
    /// Whether routed experts live in a slab the gather reads in place
    /// (``DeepSeekV41ExpertSlabPool``) instead of the copying tile pool.
    ///
    /// **Off** until an arm shows it wins. It moves bytes and not arithmetic,
    /// so a slab run is held to the copying run's ids and digest.
    var expertSlabPool: Bool = false
    /// How many `pread`s a streamed block's dense tensor and a head window
    /// keep in flight on the pass's thread. The expert pool's queue depth, by
    /// the same rule on every platform: when a dense block is read the pool's
    /// reads for the block before have been waited for, so the two depths do
    /// not add up on the drive.
    var denseReadDepth: Int { queueDepth }
    /// Slots in each of the slab's three projections. Ignored, and not
    /// recorded, when ``expertSlabPool`` is off.
    ///
    /// When the run states none this is the policy's floor width until the
    /// artifact is open, and then the width the budget chose
    /// (``DeepSeekV41ProductMemoryBudget/budgetExpertSlabSlotsPerProjection(declaredBudgetBytes:config:mlxCacheBytes:slabBytes:retainedHostBytes:policy:)``),
    /// because what a width costs is read from the manifests.
    var expertSlabSlotsPerProjection: Int = 0
    /// Whether ``expertSlabSlotsPerProjection`` was stated, or follows the
    /// declared budget. The record says which.
    var expertSlabSlotsSource: ExpertSlabSlotsSource = .budget

    enum ExpertSlabSlotsSource: String, Sendable {
        /// The widest rung of the policy's ladder the declared budget pays for.
        case budget
        /// `expertSlabSlots`, which wins and is refused when it does not fit.
        case explicit
    }

    /// `w1`, `w3`, `w2` — the three projections one block reads for the same
    /// selected experts, and therefore the number of pool entries one expert
    /// costs.
    static let projectionsPerBlock = DeepSeekV41ExpertProjection.allCases.count

    /// The pool a run gets when the operator states none.
    ///
    /// V4's defaults, arrived at from V4's own arms and kept here **as a
    /// starting point that this record measures rather than inherits**: a
    /// read-ahead of 6 is one decode token's whole routed set, a queue depth of
    /// 4 lets that window drain concurrently, and 20 slots is
    /// 3 projections x 6 + 1 for the tile the consumer is inside. At V4.1's
    /// 12.5 MB pair tile that pool is 251 MB against V4's 20 x 44.6 MB = 892 MB,
    /// so the same slot count is a *smaller* reservation here.
    ///
    /// Since the iPhone-floor work these follow the **platform policy**, the way
    /// K3's do: `DeepSeekV41ProductMemoryBudget.currentPolicy` is the macOS
    /// policy on a Mac, so every number below is unchanged there, and the
    /// iPhone policy states its own.
    static var defaultExpertReadAhead: Int {
        DeepSeekV41ProductMemoryBudget.currentPolicy.expertReadAhead
    }
    static let defaultQueueDepth = 4
    static var defaultExpertPoolSlots: Int {
        DeepSeekV41ProductMemoryBudget.currentPolicy.expertPoolSlots
    }
    static var defaultLogitChunkRows: Int {
        DeepSeekV41ProductMemoryBudget.currentPolicy.headWindowRows
    }

    /// Whether a run that states nothing adopts its gather operands.
    ///
    /// **Off**, and that is a measurement rather than caution.
    /// `docs/experiments/2026-09-11-v41-phase3-runner.md` §6 ran the two modes
    /// from one binary, minutes apart, at 15 GB with all forty blocks and the
    /// head pinned. Adoption does what it was built to do — the copy and the
    /// operand build fall from 10.22 s to 5.38 s over seventeen decode passes —
    /// and the pass gets **slower**, 3.046 s a token against 4.160, because
    /// `gpuWaitSeconds` rises 22.53 s to 38.41 s and `expertIOWaitSeconds`
    /// 11.31 s to 18.20 s. A pinned V4.1 decode wraps 240 external buffers a
    /// pass, and what Metal charges for that is larger than the memcpy it
    /// replaces. ADR 0002 priced adoption's own cost at ~52 us per wrapped
    /// buffer for V4's pager, which streams far fewer, far larger tiles.
    ///
    /// At the product floor it does not even fit: that arm reached a peak of
    /// 4,163,426,176 B against the declared 3,400,000,000 and its own budget
    /// refused it, in prefill, before a token was decoded — an adopted operand
    /// is a separate mapping per *live* stack and a lazy graph keeps many more
    /// of them alive across an eleven-token prefill than across a decode step.
    ///
    /// The mode is kept, tested and bit-identical to the copy, which is the
    /// shape ADR 0002 keeps V4's copy mode in for the mirror-image reason: a
    /// retained alternative whose cost is a measured number.
    static let defaultExpertTileAdoption = false

    static let defaultExpertSlabPool = false
    static var defaultExpertSlabSlotsPerProjection: Int {
        DeepSeekV41ProductMemoryBudget.currentPolicy.expertSlabSlotsPerProjection
    }

    static let maximumDefaultMLXCacheBytes: UInt64 = DeepSeekV4EffectiveKnobs
        .maximumDefaultMLXCacheBytes

    static func defaultMLXCacheLimitBytes(
        scale: DeepSeekV41DecodeRunner.Scale, declaredBudgetBytes: UInt64
    ) -> Int {
        switch scale {
        case .product:
            return 0
        case .stated:
            return Int(clamping: min(declaredBudgetBytes / 10, maximumDefaultMLXCacheBytes))
        }
    }

    static func resolve(
        _ knobs: RunKnobs,
        scale: DeepSeekV41DecodeRunner.Scale,
        declaredBudgetBytes: UInt64
    ) throws -> DeepSeekV41EffectiveKnobs {
        let result = DeepSeekV41EffectiveKnobs(
            expertReadAhead: knobs.expertReadAhead ?? defaultExpertReadAhead,
            queueDepth: knobs.queueDepth ?? defaultQueueDepth,
            expertPoolSlots: knobs.expertPoolSlots ?? defaultExpertPoolSlots,
            mlxCacheLimitBytes: knobs.mlxCacheLimitBytes
                ?? defaultMLXCacheLimitBytes(
                    scale: scale, declaredBudgetBytes: declaredBudgetBytes),
            logitChunkRows: knobs.logitChunkRows ?? defaultLogitChunkRows,
            expertTileAdoption: knobs.expertTileAdoption ?? defaultExpertTileAdoption,
            // Not a `RunKnobs` field: whether the live set is bounded is a
            // property of the platform's stated memory policy, and the plan
            // that prices the gather term and the execution that produces it
            // have to be the same decision or the budget is a claim about a
            // different run. A stated-scale harness run gets the same policy;
            // what the scale changes is the residency, not the liveness.
            boundsLiveOperands: DeepSeekV41ProductMemoryBudget.currentPolicy
                .boundsLiveOperands,
            expertSchedule: .expertMajor,
            expertSlabPool: knobs.expertSlabPool ?? defaultExpertSlabPool,
            expertSlabSlotsPerProjection: knobs.expertSlabSlots
                ?? defaultExpertSlabSlotsPerProjection,
            expertSlabSlotsSource: knobs.expertSlabSlots == nil ? .budget : .explicit)
        guard result.expertReadAhead >= 1 else {
            throw RunError.knobOutOfRange(
                name: "expertReadAhead", value: "\(result.expertReadAhead)",
                allowed: ">= 1 for the V4.1 tile pool")
        }
        guard (1...8).contains(result.queueDepth) else {
            throw RunError.knobOutOfRange(
                name: "queueDepth", value: "\(result.queueDepth)", allowed: "1...8")
        }
        // Every prefetch names all three projections at once, so the window in
        // flight is `3 x readAhead` tiles and the consumer holds one more.
        // Refused rather than clamped, and refused before 517 GB are opened: a
        // run that narrowed its own window would be recorded under a window it
        // did not use.
        let required = projectionsPerBlock * result.expertReadAhead + 1
        guard result.expertPoolSlots >= required else {
            throw RunError.knobOutOfRange(
                name: "expertPoolSlots", value: "\(result.expertPoolSlots)",
                allowed: ">= \(required), which is \(projectionsPerBlock) projections x "
                    + "expertReadAhead \(result.expertReadAhead) + 1 for the tile the "
                    + "consumer is inside")
        }
        guard result.logitChunkRows >= 1 else {
            throw RunError.knobOutOfRange(
                name: "logitChunkRows", value: "\(result.logitChunkRows)",
                allowed: ">= 1")
        }
        // A slab is the operand, so there is nothing for adoption to adopt, and
        // a slab width stated for a copying run would be recorded under a pool
        // the run did not have. Both refused rather than ignored.
        if !result.expertSlabPool, knobs.expertSlabSlots != nil {
            throw RunError.knobOutOfRange(
                name: "expertSlabSlots", value: "\(result.expertSlabSlotsPerProjection)",
                allowed: "only with expertSlabPool on")
        }
        if result.expertSlabPool {
            guard !result.expertTileAdoption else {
                throw RunError.knobOutOfRange(
                    name: "expertTileAdoption", value: "true",
                    allowed: "false with expertSlabPool on")
            }
            // One routed set of one projection is leased at a time, and a
            // read-ahead of one set needs a slot for each of its experts.
            guard result.expertSlabSlotsPerProjection >= result.expertReadAhead else {
                throw RunError.knobOutOfRange(
                    name: "expertSlabSlots", value: "\(result.expertSlabSlotsPerProjection)",
                    allowed: ">= expertReadAhead \(result.expertReadAhead), one routed set "
                        + "of one projection")
            }
        }
        return result
    }

    func boundaryReclaim(
        declaredBudgetBytes: UInt64
    ) -> DeepSeekV4BoundaryReclaimPolicy {
        mlxCacheLimitBytes > 0
            ? DeepSeekV4BoundaryReclaimPolicy(nearBudgetBytes: declaredBudgetBytes)
            : DeepSeekV4BoundaryReclaimPolicy()
    }

    var asRunKnobs: RunKnobs {
        var result = RunKnobs()
        result.expertReadAhead = expertReadAhead
        result.queueDepth = queueDepth
        result.expertPoolSlots = expertPoolSlots
        result.mlxCacheLimitBytes = mlxCacheLimitBytes
        result.logitChunkRows = logitChunkRows
        result.expertTileAdoption = expertTileAdoption
        if expertSlabPool {
            result.expertSlabPool = true
            result.expertSlabSlots = expertSlabSlotsPerProjection
        }
        return result
    }

    /// The configuration a run record states. `expertPool` is always present,
    /// the way `expertSchedule` is, so a record says which pool it ran on
    /// without the reader inferring it from an absent key.
    var asStrings: [String: String] {
        var strings = [
            "expertReadAhead": "\(expertReadAhead)",
            "queueDepth": "\(queueDepth)",
            "denseReadDepth": "\(denseReadDepth)",
            "expertPoolSlots": "\(expertPoolSlots)",
            "mlxCacheLimitBytes": "\(mlxCacheLimitBytes)",
            "logitChunkRows": "\(logitChunkRows)",
            "expertTileAdoption": "\(expertTileAdoption)",
            "boundsLiveOperands": "\(boundsLiveOperands)",
            "expertSchedule": expertSchedule.rawValue,
            "expertPool": expertSlabPool ? "slab" : "copy",
        ]
        if expertSlabPool {
            strings["expertSlabSlotsPerProjection"] = "\(expertSlabSlotsPerProjection)"
            strings["expertSlabSlotsSource"] = expertSlabSlotsSource.rawValue
        }
        return strings
    }
}

/// What a run kept in host buffers between reads, beside what its plan priced.
///
/// `planned` is the term the memory plan added and the caps the pools held;
/// `peak` is the most each pool held at once during the run (each at most its
/// planned term, so their sum is at most the planned total); `atRelease` is
/// what they held just before the artifact was released, nil while it is open.
struct DeepSeekV41HostRetainedMemoryRecord: Codable, Equatable, Sendable {
    let planned: DeepSeekV41HostRetainedMemory
    let peak: DeepSeekV41HostRetainedMemory
    let atRelease: DeepSeekV41HostRetainedMemory?

    /// One line for the run's summary.
    var summaryLine: String {
        "retained host buffers: planned \(ByteSize.format(planned.totalBytes)) ("
            + "\(planned.spareEntryBuffers) spare entries \(ByteSize.format(planned.spareEntryBytes)), "
            + "stack \(ByteSize.format(planned.stackScratchBytes)), "
            + "operands \(ByteSize.format(planned.operandSpareBytes)), "
            + "scale \(ByteSize.format(planned.scaleScratchBytes))); peak "
            + ByteSize.format(peak.totalBytes)
            + (atRelease.map { "; at release " + ByteSize.format($0.totalBytes) } ?? "")
    }
}

struct DeepSeekV41WorkloadStep: Sendable {
    let tokenID: Int
    let logitsCount: Int
    let allLogitsFinite: Bool
    let logitsProvider: @Sendable () -> [Float]
    let completedBlocks: Int

    var logits: [Float] { logitsProvider() }

    init(tokenID: Int, logits: [Float], completedBlocks: Int) {
        self.tokenID = tokenID
        self.logitsCount = logits.count
        self.allLogitsFinite = logits.allSatisfy(\.isFinite)
        self.logitsProvider = { logits }
        self.completedBlocks = completedBlocks
    }

    init(step: DeepSeekV41Step) {
        self.tokenID = step.greedyTokenID
        self.logitsCount = step.logitsCount
        self.allLogitsFinite = step.allLogitsFinite
        self.logitsProvider = step.logitsProvider
        self.completedBlocks = step.completedBlocks
    }
}

protocol DeepSeekV41RunWorkload: AnyObject {
    var blockCount: Int { get }
    /// The instruments the run claimed (``DeepSeekV41Instruments``), nil when
    /// none: every product run.
    var instrumentRecord: DeepSeekV41InstrumentRecord? { get }
    var vocabularySize: Int { get }
    var eosTokenIDs: Set<Int> { get }
    var maximumPositionCount: Int { get }
    var sourceRepository: String { get }
    var sourceRevision: String { get }
    var expertPoolBudgetBytes: UInt64 { get }
    var readAccountingSnapshot: DeepSeekV4ReadAccountingSnapshot? { get }
    var phaseMetricsSnapshot: DeepSeekV4PhaseMetrics? { get }
    var deterministicCensus: DeepSeekV4MemoryDial.Census? { get }

    /// The `maximumNewTokens` count `planPinnedTier` prices upfront for this
    /// workload: the initial stepped KV tier when adaptive per-layer slab
    /// shedding is active on the native chain, or `requestedMaximumNewTokens`
    /// otherwise.
    func initialPlanningMaximumNewTokens(
        promptTokenCount: Int, requestedMaximumNewTokens: Int
    ) -> Int

    func productMemoryPlan(
        declaredBudgetBytes: UInt64,
        promptTokenCount: Int,
        maximumNewTokens: Int,
        mlxCacheBytes: UInt64,
        pinnedDeterministicBytes: UInt64,
        firstBlockTokenCount: Int,
        prefillPassTokens: Int?,
        laterBlockTokenCount: Int
    ) throws -> DeepSeekV41ProductMemoryPlan

    /// Set the run's MLX cache ceiling and return everything the process was
    /// holding before it. Called once, after acceptance and **before** the
    /// pinned tier is installed.
    ///
    /// Its own call rather than a side effect of the first pass because of what
    /// runs before a gate's run: a complete verification of 517 GB, in this
    /// process, whose freed buffers macOS's allocator keeps in the zone. A run
    /// admitted against a declared ceiling has to start from a floor it owns,
    /// or it is measured against somebody else's high-water mark.
    func prepareForExecution() throws
    /// `residentExperts` names, per block, the projections whose every routed
    /// expert the plan holds (``DeepSeekV4MemoryDial/RoutedExpertPart``).
    func installPinnedTier(
        blocks: Set<Int>, outputHead: Bool,
        residentExperts: [Int: Set<DeepSeekV41ExpertProjection>]) throws
    var pinnedResidentBytes: UInt64 { get }
    /// What the whole-projection expert pools reserve. Zero without any.
    var residentExpertBytes: UInt64 { get }
    /// The whole-projection pools' own reads and hits.
    var residentExpertTileCounts: DeepSeekV41ExpertTileCounts { get }
    var pinnedBlockCount: Int { get }
    var pinsOutputHead: Bool { get }
    var expertTileReads: Int { get }
    var expertTileHits: Int { get }
    /// How the copying pool came by its host buffers, for the run's log. Nil
    /// for a workload without one.
    var expertPoolHostBufferLine: String? { get }
    /// The host buffers the run keeps between reads, planned and measured.
    /// Nil for a workload without an artifact.
    var hostRetainedMemoryRecord: DeepSeekV41HostRetainedMemoryRecord? { get }
    /// Where the pool's reads and hits are counted from now on. Called by the
    /// engine between passes.
    func countExpertTiles(as phase: DeepSeekV41ExpertCountingPhase)
    /// ``expertTileReads`` and ``expertTileHits`` counted in one phase.
    func expertTileCounts(_ phase: DeepSeekV41ExpertCountingPhase) -> DeepSeekV41ExpertTileCounts
    /// The slab width the artifact was opened with, or nil without a slab.
    var expertSlabSlotsPerProjection: Int? { get }
    /// Whether the artifact uses the Layer 2 per-layer SLRU slab pool.
    var usesPerLayerExpertSlab: Bool { get }
    /// Per-layer SLRU slab width (experts/layer), or nil when inactive.
    var perLayerExpertSlabWidth: Int? { get }
    /// Pre-attention speculative staging slots allocated on the per-layer slab
    /// pool (`0` when disabled or on Floor budgets).
    var perLayerStagingSlots: Int { get }
    /// Bytes reserved by the pre-attention staging slab (`0` when disabled).
    var perLayerStagingBytes: UInt64 { get }
    /// Effective pre-attention staging top-K count (`0` when disabled).
    var preAttnStageTopK: Int { get }
    /// Cumulative speculative staging counters from the per-layer slab pool.
    var perLayerStagingCounts: ExpertSlabPool.StagingCounts? { get }
    /// Whether pinned dense FP8 weights use clean read-only `mmap`.
    var mapsCleanDenseWeights: Bool { get }
    /// Bytes of pinned dense FP8 weights backed by clean read-only `mmap`.
    var mappedDenseBytes: Int { get }
    /// Whether expert reads bypass OS file cache (`F_NOCACHE`) on primary FDs.
    var expertsBypassFileCache: Bool { get }
    /// Whether expert misses use the Dual-FD Selective UBC Victim Cache.
    var expertsUseUBCVictimCache: Bool { get }
    /// Nil unless the run was given session options.
    var sessionRecord: DeepSeekV41SessionRecord? { get }
    /// Nil unless the run profiled its passes (`MINIRUN_V41_PROFILE`).
    var profileRecord: DeepSeekV41DecodeProfile.Record? { get }
    /// Nil unless the run's native decode pass is on (``DeepSeekV41NativePass``).
    var nativePassRecord: String? { get }
    /// Nil unless the run's native layer chain is on (``DeepSeekV41NativeChain``).
    var nativeChainRecord: String? { get }
    /// Effective GPU and host-available gross residency ceiling sampled before
    /// the artifact opened, shared by adaptive per-layer slab sizing and the
    /// memory dial so neither allocates past working-set or OS headroom.
    var effectiveResidencyCeilingBytes: UInt64? { get }
    /// Live host available memory sampled alongside ``effectiveResidencyCeilingBytes``.
    var hostAvailableAtPrepareBytes: UInt64? { get }
    /// Keeps the native pass when the envelope lends it its bytes beside the
    /// dense read-ahead the run holds, turns it off otherwise, and says
    /// which; nil for a run without the pass.
    func lendNativePass(denseReadAheadBytes: UInt64, pinning: Bool) -> String?
    /// Read the next streamed block's dense tensors while the current one
    /// computes, when `allowed` and the policy's envelope can lend the term
    /// (``DeepSeekV41ProductMemoryBudget/heldDenseReadAheadBytes(_:policy:pinning:)``).
    /// Returns the depth set, 1 or 0, and the bytes held.
    func setDenseReadAhead(allowed: Bool, pinning: Bool) -> (depth: Int, bytes: UInt64)

    /// How this run's prompt reaches its first generated token (ADR 0023): a
    /// block prefilled at position 0 and then the rest in the conversation's
    /// shape, or the rest over a state this call restored and now holds. The
    /// engine runs the block through ``prefill(tokenIDs:decodePositionLimit:passTokens:cancellationCheck:onBlockCompleted:)``,
    /// every single id through ``decode(tokenID:cancellationCheck:onBlockCompleted:)``
    /// and every later turn's block through ``extend(tokenIDs:passTokens:cancellationCheck:onBlockCompleted:)``,
    /// so each pass is checked, sampled and budgeted like any decode pass.
    /// `passTokens` is the plan's pass, which the session record counts in.
    func schedulePrompt(
        tokenIDs: [Int], decodePositionLimit: Int, passTokens: Int
    ) throws -> DeepSeekV41PromptSchedule

    /// The block in passes of at most `passTokens` ids, the plan's
    /// ``DeepSeekV41ProductMemoryPlan/prefillPassTokens``.
    func prefill(
        tokenIDs: [Int], decodePositionLimit: Int, passTokens: Int,
        cancellationCheck: () throws -> Void,
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep

    /// Whether this workload currently satisfies full-residency single-CB
    /// multi-row verify preconditions (`artifact.isFullBankResident &&
    /// chain.singleCBMoEEnabled && chain.singleCBVerifyEnabled`).
    var supportsSingleCBVerify: Bool { get }

    func decode(
        tokenID: Int, cancellationCheck: () throws -> Void,
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep

    /// Verifies `candidateTokens` (`[pending, draft_0, ...]`, length `2...6`)
    /// in a single Metal command buffer with exact rollback on partial
    /// rejection, or returns `nil` when multi-row verify is unavailable.
    func verify(
        candidateTokens: [Int], maxEmit: Int, eosTokenIDs: Set<Int>,
        cancellationCheck: () throws -> Void,
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void
    ) throws -> [DeepSeekV41WorkloadStep]?

    /// Evaluates whether `DSpark` (`mtp00..02`) qualifies for surplus
    /// full-residency pinning and pins it lazily. Called strictly after
    /// `lendNativePass` has established `singleCBVerifyLent`.
    func maybePinDSpark() throws

    /// Whether `DeepSeekV41NativeDSpark` (`mtp00..02`) is pinned resident and
    /// ready to propose drafts for hybrid `SAM -> DSpark -> verify`.
    var supportsDSpark: Bool { get }

    /// Charged resident bytes held by pinned `DSpark` (`0` when unpinned).
    var dsparkResidentBytes: UInt64 { get }

    /// Proposes up to `maxDrafts` speculative continuation tokens after
    /// `tokenID` via single-CB `DeepSeekV41NativeDSpark`, or returns `nil`
    /// when `DSpark` is inactive or has no committed hidden state yet.
    func draftDSpark(after tokenID: Int, maxDrafts: Int) throws -> [Int]?

    /// A later turn's ids as one block at their offset over the state the
    /// run holds, in passes of at most `passTokens`.
    func extend(
        tokenIDs: [Int], passTokens: Int, cancellationCheck: () throws -> Void,
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep

    func validateTerminalBinding() throws
    func shutdown()
}

extension DeepSeekV41RunWorkload {
    var instrumentRecord: DeepSeekV41InstrumentRecord? { nil }
    func initialPlanningMaximumNewTokens(
        promptTokenCount: Int, requestedMaximumNewTokens: Int
    ) -> Int {
        requestedMaximumNewTokens
    }
    func prepareForExecution() throws {}
    var phaseMetricsSnapshot: DeepSeekV4PhaseMetrics? { nil }
    var deterministicCensus: DeepSeekV4MemoryDial.Census? { nil }
    func installPinnedTier(
        blocks: Set<Int>, outputHead: Bool,
        residentExperts: [Int: Set<DeepSeekV41ExpertProjection>]
    ) throws {}
    var pinnedResidentBytes: UInt64 { 0 }
    var residentExpertBytes: UInt64 { 0 }
    var residentExpertTileCounts: DeepSeekV41ExpertTileCounts { DeepSeekV41ExpertTileCounts() }
    var pinnedBlockCount: Int { 0 }
    var pinsOutputHead: Bool { false }
    var expertTileReads: Int { 0 }
    var expertTileHits: Int { 0 }
    var expertPoolHostBufferLine: String? { nil }
    var hostRetainedMemoryRecord: DeepSeekV41HostRetainedMemoryRecord? { nil }
    func countExpertTiles(as phase: DeepSeekV41ExpertCountingPhase) {}
    func expertTileCounts(
        _ phase: DeepSeekV41ExpertCountingPhase
    ) -> DeepSeekV41ExpertTileCounts { DeepSeekV41ExpertTileCounts() }
    var expertSlabSlotsPerProjection: Int? { nil }
    var usesPerLayerExpertSlab: Bool { false }
    var perLayerExpertSlabWidth: Int? { nil }
    var perLayerStagingSlots: Int { 0 }
    var perLayerStagingBytes: UInt64 { 0 }
    var preAttnStageTopK: Int { 0 }
    var perLayerStagingCounts: ExpertSlabPool.StagingCounts? { nil }
    var mapsCleanDenseWeights: Bool { false }
    var mappedDenseBytes: Int { 0 }
    var expertsBypassFileCache: Bool { false }
    var expertsUseUBCVictimCache: Bool { false }
    var sessionRecord: DeepSeekV41SessionRecord? { nil }
    var profileRecord: DeepSeekV41DecodeProfile.Record? { nil }
    var nativePassRecord: String? { nil }
    var nativeChainRecord: String? { nil }
    var effectiveResidencyCeilingBytes: UInt64? { nil }
    var hostAvailableAtPrepareBytes: UInt64? { nil }
    func lendNativePass(denseReadAheadBytes: UInt64, pinning: Bool) -> String? { nil }
    func setDenseReadAhead(allowed: Bool, pinning: Bool) -> (depth: Int, bytes: UInt64) {
        (0, 0)
    }

    var supportsSingleCBVerify: Bool { false }
    func maybePinDSpark() throws {}
    var supportsDSpark: Bool { false }
    var dsparkResidentBytes: UInt64 { 0 }

    func draftDSpark(after tokenID: Int, maxDrafts: Int) throws -> [Int]? { nil }

    func verify(
        candidateTokens: [Int], maxEmit: Int, eosTokenIDs: Set<Int>,
        cancellationCheck: () throws -> Void,
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void
    ) throws -> [DeepSeekV41WorkloadStep]? {
        nil
    }

    /// A run that carries no conversation: the whole prompt is one block.
    func schedulePrompt(
        tokenIDs: [Int], decodePositionLimit: Int, passTokens: Int
    ) throws -> DeepSeekV41PromptSchedule {
        try DeepSeekV41PromptSchedule.make(
            prompt: tokenIDs, firstBlockTokens: tokenIDs.count, restored: nil)
    }

    /// A workload with no block path refuses a later block by name rather
    /// than running it some other way.
    func extend(
        tokenIDs: [Int], passTokens: Int, cancellationCheck: () throws -> Void,
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        throw RunError.artifactNotReady("this V4.1 workload takes no later block")
    }
}

/// One completed step of preparation, announced as it finishes.
///
/// Preparation used to be silent: the runner's first event of any kind was
/// `.accepted`, after the whole artifact had been opened and the model built,
/// so a process killed during it left a flight recorder holding a start line
/// and nothing else — which is exactly what the owner's iPhone produced three
/// times on 2026-09-11. With this, a kill lands **between two named steps** and
/// the trace says which one it was inside.
typealias DeepSeekV41PreparationReporter = (_ step: String) -> Void

extension DeepSeekV41RunWorkloadFactory {
    var firstTurnTokenCount: Int? { nil }
    var laterTurns: DeepSeekV41LaterTurnShape { .oneIDPerPass }
    var laterTurnBlocks: [Range<Int>] { [] }
}

protocol DeepSeekV41RunWorkloadFactory: Sendable {
    var requiresRuntimeAuthority: Bool { get }
    /// The first turn's length when the run carries a conversation's state;
    /// nil when its whole prompt is one block.
    var firstTurnTokenCount: Int? { get }
    /// The conversation's later-turn shape and blocks
    /// (``DeepSeekV41SessionOptions``), which the plan prices a later block
    /// from before the state is opened.
    var laterTurns: DeepSeekV41LaterTurnShape { get }
    var laterTurnBlocks: [Range<Int>] { get }

    /// - Parameter sentry: the budget's watchman. It replaces the bare
    ///   cancellation check inside the artifact, so that a check at an
    ///   allocation seam is also a budget check. See
    ///   ``DeepSeekV41BudgetSentry``.
    /// - Parameter preparation: called with the name of each preparation step
    ///   as it completes. See ``DeepSeekV41PreparationReporter``.
    func prepare(
        request: RunRequest, knobs: DeepSeekV41EffectiveKnobs,
        cancellation: DeepSeekV4RunCancellation,
        sentry: DeepSeekV41BudgetSentry,
        preparation: @escaping DeepSeekV41PreparationReporter
    ) throws -> any DeepSeekV41RunWorkload
}

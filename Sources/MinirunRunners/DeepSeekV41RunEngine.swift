import BenchScenarios
import Darwin
import Foundation
import MLX
import MinirunKit
import ModelAdapters
import StorageCore

#if canImport(UIKit)
    import UIKit
#endif

/// What keeps a declared budget from being a number nobody enforces in time.
///
/// ## Why it exists
///
/// ``DeepSeekV41RunEngine`` already compared `peak - floor` against the
/// declared budget. It did it from two places — after a token, and in
/// `onBlockCompleted` — and on the owner's iPhone 16 Pro, at the 3.4 GB floor,
/// that was not enough: the app was killed by Jetsam twice during **prefill**,
/// `vm-pageshortage`, 5,156 MB and 5,044 MB resident, without the runner's own
/// refusal firing once.
///
/// Three things were wrong with sampling only at those two points, and they
/// compound:
///
/// 1. **`onBlockCompleted` is the narrowest moment of a block, not the widest.**
///    `DeepSeekV41Model.forward` calls it after `source.withBlock`, whose
///    `autoreleasepool` and `DeepSeekV4TransientMemory.reclaim()` have already
///    returned the block's dense weights; the routed gather's operands went
///    with them. Every sample was taken at the trough.
/// 2. **The widest term is inside a block and scales with the prompt.** A
///    prefill holds `3 x tokens x expertsPerToken` half-tiles of one block at
///    once — 112,803,840 B a token at the published geometry. Nothing sampled
///    between the first and the last of them.
/// 3. **The lifetime peak could not rescue it.** `FootprintPeak` consulted
///    `ledger_phys_footprint_peak`, but only above the baseline the process
///    already had, and a phone that is killed never reaches a sample at all.
///
/// So this samples at the seam where the bytes are actually allocated: before
/// every gather operand and every block tensor, through the same closure the
/// cancellation check travels down. The most a run can cross its ceiling by is
/// then one allocation between two checks — ``Policy/budgetOvershootAllowanceBytes``
/// states it.
///
/// The high-water mark of what **this run** is holding.
///
/// ## Why it is measured against a floor
///
/// A V4.1 run does not begin in an empty process. The gate performs a
/// complete verification of 517 GB before it starts, and the App verifies
/// in-process too; measured on this machine, the process footprint after
/// that pass and after the run's own reclaim was **10.0 GiB**, and
/// `malloc_zone_pressure_relief` did not return it.
///
/// That figure is now known to have been almost entirely one allocation,
/// and not the verification pass at all: ``DeepSeekV41RunPositions`` has
/// the arithmetic and the iPhone kills it caused. With the rotary tables
/// sized to the run rather than to `max_position_embeddings`, the floor a
/// V4.1 run starts from is 10.0 GiB smaller — which changes nothing about
/// what this type enforces, because the budget has always bounded what the
/// run **adds** above whatever it found. Enforcing a declared
/// budget against the absolute footprint therefore charges the run for
/// bytes it never allocated and makes every in-process gate impossible at
/// this artifact's scale — the 24 GB probe was cancelled at 24.07 GB while
/// holding 8.1 GiB of pinned weights.
///
/// So the budget bounds what the run **adds**: `peak - floor`, where the
/// floor is the footprint at ``prepareForExecution()``, after the run's own
/// cache clear and allocator reclaim. Both numbers are recorded — the run
/// record carries `entryFootprintBytes` beside `peakFootprintBytes` — so
/// the absolute high-water mark is one addition away and nothing is hidden
/// behind the floor.
///
/// This is a deliberate divergence from ``DeepSeekV4RunEngine``, whose
/// absolute rule has never been the binding constraint at V4's 166 GB, and
/// it is recorded as such in ADR 0021.
final class DeepSeekV41BudgetSentry: @unchecked Sendable {
    private let lock = NSLock()
    private let lifetimeBaseline: UInt64?
    private var floorBytes: UInt64 = 0
    private var absoluteBytes: UInt64 = 0
    private var armed = false
    private var sampleCount: UInt64 = 0
    private var worstOvershootBytes: UInt64 = 0

    let declaredBudgetBytes: UInt64
    private let cancellationCheck: () throws -> Void
    private let exceeded: (UInt64) -> Void

    init(
        declaredBudgetBytes: UInt64,
        cancellationCheck: @escaping () throws -> Void,
        exceeded: @escaping (UInt64) -> Void
    ) {
        self.declaredBudgetBytes = declaredBudgetBytes
        self.cancellationCheck = cancellationCheck
        self.exceeded = exceeded
        self.lifetimeBaseline = ProcessFootprint.current()?.peakFootprintBytes
    }

    /// The floor this run starts from. Set once, before the first allocation,
    /// and never lowered by a later sample. Arms the enforcement.
    func setFloor(_ bytes: UInt64) {
        lock.lock()
        floorBytes = bytes
        armed = true
        lock.unlock()
    }

    var floor: UInt64 { lock.withLock { floorBytes } }
    /// What the process is holding, absolutely.
    var absolute: UInt64 { lock.withLock { absoluteBytes } }
    /// What this run added, which is the number the budget bounds.
    var addedBytes: UInt64 {
        lock.withLock { absoluteBytes > floorBytes ? absoluteBytes - floorBytes : 0 }
    }
    /// How many times the budget was actually looked at. Published because
    /// "the runner enforces its budget" is a claim about a cadence.
    var samples: UInt64 { lock.withLock { sampleCount } }
    /// The largest amount by which an observed peak stood above the declared
    /// budget. Zero on a run that stayed inside it.
    var worstOvershoot: UInt64 { lock.withLock { worstOvershootBytes } }

    /// Fold one footprint reading in and return what this run has added.
    @discardableResult
    func observe(current: UInt64, lifetime: UInt64) -> UInt64 {
        lock.lock()
        sampleCount &+= 1
        absoluteBytes = max(absoluteBytes, current)
        if let lifetimeBaseline, lifetime > lifetimeBaseline {
            absoluteBytes = max(absoluteBytes, lifetime)
        }
        let added = absoluteBytes > floorBytes ? absoluteBytes - floorBytes : 0
        if added > declaredBudgetBytes {
            worstOvershootBytes = max(worstOvershootBytes, added - declaredBudgetBytes)
        }
        lock.unlock()
        return added
    }

    /// Sample the platform and fold the reading in.
    @discardableResult
    func sample() -> UInt64 {
        guard let footprint = ProcessFootprint.current() else { return addedBytes }
        return observe(
            current: footprint.footprintBytes, lifetime: footprint.peakFootprintBytes)
    }

    /// The closure that travels down into the artifact in place of the bare
    /// cancellation check: sample, enforce, then answer the ordinary question.
    ///
    /// Enforcement is armed only once the floor is known, because before that
    /// `peak - floor` is `peak` and every run would refuse itself.
    func check() throws {
        try cancellationCheck()
        let isArmed = lock.withLock { armed }
        guard isArmed else { return }
        let added = sample()
        if added > declaredBudgetBytes { exceeded(added) }
        try cancellationCheck()
    }
}

/// The positions a run can actually reach, which is what its model is built
/// for.
///
/// ## Why this is not `max_position_embeddings`
///
/// It was, until 2026-09-11, and that is what killed the owner's iPhone three
/// times. ``DeepSeekV41Model`` builds one rotary table per backbone block
/// eagerly in its initializer, `positionCount x rope_head_dim/2` float32
/// cosines and the same in sines; DeepSeek V4.1 Flash declares
/// `max_position_embeddings = 1,048,576`, so forty blocks at `rope_head_dim
/// = 64` is **exactly 10.0 GiB of tables** — allocated inside
/// `factory.prepare`, before the budget floor is taken, before the first
/// payload byte is read, and before the flight recorder has anything to
/// record. A Mac absorbed it into the floor the budget is measured from (the
/// run record's 10.0 GiB "entry footprint" was these tables, not the
/// verification pass). An 8 GB phone was killed about nineteen blocks in.
///
/// A chat reaches `promptTokens + maximumNewTokens - 1`, which is the same
/// number ``DeepSeekV41RunEngine`` passes to `prefill` as its decode position
/// limit — 74 for the eleven-token chat that was killed, against 1,048,576.
enum DeepSeekV41RunPositions {
    /// - Returns: a count in `1...config.maximumPositionCount`. A request that
    ///   asks for more positions than the checkpoint has is *not* refused here:
    ///   the engine refuses it by name once it has validated the prompt, and
    ///   clamping only decides how many table rows get built in the meantime.
    static func count(
        promptTokenCount: Int, maximumNewTokens: Int, configuredMaximum: Int
    ) -> Int {
        let reached = max(0, promptTokenCount)
            .addingReportingOverflow(max(1, maximumNewTokens) - 1)
        guard !reached.overflow else { return max(1, configuredMaximum) }
        return min(max(1, reached.partialValue), max(1, configuredMaximum))
    }

    /// The same number, from a request. The prompt is ids or the run is already
    /// refused: ``DeepSeekV41DecodeRunner`` declares `acceptsTextPrompts: false`
    /// and `validate` has run before this.
    static func count(for request: RunRequest, configuredMaximum: Int) -> Int {
        let promptTokenCount: Int
        if case .tokenIDs(let ids) = request.prompt {
            promptTokenCount = ids.count
        } else {
            promptTokenCount = 0
        }
        return count(
            promptTokenCount: promptTokenCount,
            maximumNewTokens: request.maximumNewTokens,
            configuredMaximum: configuredMaximum)
    }
}

/// Opens the exact V4.1 files named by full-verification evidence and performs
/// complete metadata/header admission before a run may be accepted.
///
/// The one structural difference from V4's factory is that **two** configuration
/// documents are opened, not one. ADR 0020 made `inference/config.json` — the
/// file DeepSeek's own runner reads — the authority and the Transformers
/// `config.json` a cross-check, and the container republishes the first at its
/// root as `inference-config.json` with `index.json` naming it under
/// `arguments`. A runner that read only the file `index.json` calls
/// `configuration` would be running a different model than the reference.
/// Layer 1+2 storage, clean-mapping, and per-layer SLRU configuration for a
/// DeepSeek V4.1 run, resolved from storage capability, scale, knobs, and
/// (only when the run claims environment instruments) `MINIRUN_V41_*` overrides.
struct DeepSeekV41Layer12Configuration: Equatable, Sendable {
    static let maximumOverrideUBCGhostCapacity = 4096

    let mapsCleanDenseWeights: Bool
    let allowsAdaptivePerLayerSlab: Bool
    let explicitPerLayerSlabWidth: Int?
    let expertCachePolicy: ExpertCachePolicy
    let expertsBypassFileCache: Bool
    let expertsUseUBCVictimCache: Bool
    let ubcGhostCapacity: Int
    let ubcCompressedBytesTripThreshold: UInt64
    let ubcCompressedBytesRecoverThreshold: UInt64
    let locksResidentWeights: Bool
    let enablesCEDPrefill: Bool
    let enablesEngramDeduplication: Bool
    /// Pre-attention speculative staging top-K (`0` disabled, `1...3` active).
    let preAttnStageTopK: Int

    var ubcVictimCacheConfiguration: UBCVictimCache.Configuration? {
        guard expertsUseUBCVictimCache else { return nil }
        return UBCVictimCache.Configuration(
            ghostCapacity: ubcGhostCapacity,
            compressedBytesTripThreshold: ubcCompressedBytesTripThreshold,
            compressedBytesRecoverThreshold: ubcCompressedBytesRecoverThreshold)
    }

    static func resolve(
        artifactRoot: URL,
        allowsAdaptivePerLayerSlab: Bool,
        knobs: DeepSeekV41EffectiveKnobs,
        declaredBudgetBytes: UInt64 = 0,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
        hasProcessMemoryLimit: Bool = ProcessFootprint.availableMemory() != nil,
        expertCount: Int? = nil,
        environment: [String: String]?
    ) throws -> DeepSeekV41Layer12Configuration {
        try resolve(
            isInternalNonRemovableStorage: CleanFileMapping.isInternalNonRemovableStorage(
                artifactRoot),
            allowsAdaptivePerLayerSlab: allowsAdaptivePerLayerSlab,
            knobs: knobs,
            declaredBudgetBytes: declaredBudgetBytes,
            physicalMemoryBytes: physicalMemoryBytes,
            hasProcessMemoryLimit: hasProcessMemoryLimit,
            expertCount: expertCount,
            environment: environment)
    }

    static func resolve(
        isInternalNonRemovableStorage: Bool,
        allowsAdaptivePerLayerSlab: Bool,
        knobs: DeepSeekV41EffectiveKnobs,
        declaredBudgetBytes: UInt64 = 0,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
        hasProcessMemoryLimit: Bool = ProcessFootprint.availableMemory() != nil,
        expertCount: Int? = nil,
        environment: [String: String]?
    ) throws -> DeepSeekV41Layer12Configuration {
        var mapsClean = isInternalNonRemovableStorage
        var adaptiveSlab =
            allowsAdaptivePerLayerSlab && !knobs.expertSlabPool && !knobs.expertTileAdoption
        var explicitWidth: Int? = nil
        var cachePolicy: ExpertCachePolicy = .slru
        var bypassFileCache = true
        var useUBCVictimCache = true
        let scaledUBC = UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: declaredBudgetBytes,
            physicalMemoryBytes: physicalMemoryBytes,
            hasProcessMemoryLimit: hasProcessMemoryLimit,
            expertCount: expertCount)
        var ubcGhostCapacity = scaledUBC.ghostCapacity
        var ubcTripThreshold = scaledUBC.compressedBytesTripThreshold
        var ubcRecoverThreshold = scaledUBC.compressedBytesRecoverThreshold
        var lockWeights = false
        var cedPrefill = true
        var engramDedup = true
        var preAttnStageTopK = DeepSeekV41NativeChain.defaultPreAttnStageTopK

        if let env = environment {
            func parseFlag(_ key: String) throws -> Bool? {
                guard let raw = env[key]?.trimmingCharacters(in: .whitespacesAndNewlines),
                    !raw.isEmpty
                else { return nil }
                switch raw.lowercased() {
                case "1", "true", "yes": return true
                case "0", "false", "no": return false
                default:
                    throw RunError.knobOutOfRange(
                        name: key, value: raw, allowed: "0/false/no or 1/true/yes")
                }
            }

            if let raw = env["MINIRUN_V41_PER_LAYER_SLAB_WIDTH"]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
                !raw.isEmpty
            {
                guard let parsed = Int(raw), parsed >= 0 else {
                    throw RunError.knobOutOfRange(
                        name: "MINIRUN_V41_PER_LAYER_SLAB_WIDTH", value: raw,
                        allowed: "a non-negative integer (0 to disable)")
                }
                if parsed == 0 {
                    adaptiveSlab = false
                    explicitWidth = nil
                } else {
                    adaptiveSlab = false
                    explicitWidth = parsed
                }
            }
            if let raw = env["MINIRUN_V41_EXPERT_CACHE_POLICY"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
                !raw.isEmpty
            {
                switch raw {
                case "slru": cachePolicy = .slru
                case "lru": cachePolicy = .lru
                default:
                    throw RunError.knobOutOfRange(
                        name: "MINIRUN_V41_EXPERT_CACHE_POLICY", value: raw,
                        allowed: "slru or lru")
                }
            }
            if let value = try parseFlag("MINIRUN_V41_EXPERT_NOCACHE") {
                bypassFileCache = value
            }
            if let value = try parseFlag("MINIRUN_V41_EXPERT_UBC_VICTIM_CACHE") {
                useUBCVictimCache = value
            }
            if let raw = env["MINIRUN_V41_UBC_TRIP_MIB"]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
                !raw.isEmpty
            {
                guard let mib = UInt64(raw), mib >= 1,
                    !mib.multipliedReportingOverflow(by: 1 << 20).overflow
                else {
                    throw RunError.knobOutOfRange(
                        name: "MINIRUN_V41_UBC_TRIP_MIB", value: raw,
                        allowed: "a positive integer in MiB")
                }
                ubcTripThreshold = mib << 20
                ubcRecoverThreshold = (ubcTripThreshold / 4) * 3
            }
            if let raw = env["MINIRUN_V41_UBC_GHOST_CAPACITY"]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
                !raw.isEmpty
            {
                guard let parsed = Int(raw),
                    (1...Self.maximumOverrideUBCGhostCapacity).contains(parsed)
                else {
                    throw RunError.knobOutOfRange(
                        name: "MINIRUN_V41_UBC_GHOST_CAPACITY", value: raw,
                        allowed: "an integer in 1...\(Self.maximumOverrideUBCGhostCapacity)")
                }
                ubcGhostCapacity = parsed
            }
            if let value = try parseFlag("MINIRUN_V41_CLEAN_MMAP") {
                // Strict removable-storage guard: clean `mmap` is never enabled
                // on external/removable storage even if requested.
                mapsClean = value && isInternalNonRemovableStorage
            }
            if let value = try parseFlag("MINIRUN_V41_LOCK_WEIGHTS") {
                lockWeights = value
            }
            if let value = try parseFlag("MINIRUN_V41_CED_PREFILL") {
                cedPrefill = value
            }
            if let value = try parseFlag("MINIRUN_V41_ENGRAM_DEDUP") {
                engramDedup = value
            }
            if let raw = env["MINIRUN_V41_PREATTN_STAGE_TOP"]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
                !raw.isEmpty
            {
                guard let parsed = Int(raw),
                    (0...DeepSeekV41NativeChain.maximumPreAttnStageTopK).contains(parsed)
                else {
                    throw RunError.knobOutOfRange(
                        name: "MINIRUN_V41_PREATTN_STAGE_TOP", value: raw,
                        allowed: "0, 1, 2, or 3")
                }
                preAttnStageTopK = parsed
            }
        }

        return DeepSeekV41Layer12Configuration(
            mapsCleanDenseWeights: mapsClean,
            allowsAdaptivePerLayerSlab: adaptiveSlab,
            explicitPerLayerSlabWidth: explicitWidth,
            expertCachePolicy: cachePolicy,
            expertsBypassFileCache: bypassFileCache,
            expertsUseUBCVictimCache: useUBCVictimCache,
            ubcGhostCapacity: ubcGhostCapacity,
            ubcCompressedBytesTripThreshold: ubcTripThreshold,
            ubcCompressedBytesRecoverThreshold: ubcRecoverThreshold,
            locksResidentWeights: lockWeights,
            enablesCEDPrefill: cedPrefill,
            enablesEngramDeduplication: engramDedup,
            preAttnStageTopK: preAttnStageTopK)
    }
}

struct DeepSeekV41ArtifactWorkloadFactory: DeepSeekV41RunWorkloadFactory {
    let requiresRuntimeAuthority = true
    /// Nil for every run that does not carry a conversation across turns.
    var session: DeepSeekV41SessionOptions?
    /// `.off` for every product run; see ``DeepSeekV41Instruments``.
    var instruments: DeepSeekV41Instruments = .off
    /// Whether this run's scale may adaptively size a Layer 2 per-layer SLRU
    /// expert slab pool from headroom after deterministic pinning (true for
    /// `.stated`, false for `.product`).
    var allowsAdaptivePerLayerSlab: Bool = false
    /// Mirrors ``DeepSeekV41DecodeRunner/prefillsFirstBlockInOnePass`` so the
    /// adaptive slab sizer prices the same prefill pass length as the engine.
    var prefillsFirstBlockInOnePass: Bool = false
    var firstTurnTokenCount: Int? { session?.firstTurnTokenCount }
    var laterTurns: DeepSeekV41LaterTurnShape { session?.laterTurns ?? .oneIDPerPass }
    var laterTurnBlocks: [Range<Int>] { session?.laterTurnBlocks ?? [] }

    func prepare(
        request: RunRequest, knobs: DeepSeekV41EffectiveKnobs,
        cancellation: DeepSeekV4RunCancellation,
        sentry: DeepSeekV41BudgetSentry,
        preparation: @escaping DeepSeekV41PreparationReporter
    ) throws -> any DeepSeekV41RunWorkload {
        guard let authority = request.artifact.runtimeAuthority else {
            throw RunError.artifactNotReady(
                "DeepSeek V4.1 requires a rooted runtime authority")
        }
        try cancellation.check()
        try DeepSeekV41DecodeRunner.validateExecutionEvidence(authority)
        preparation("execution evidence validated")

        let identity = authority.evidence.index
        guard let configurationIdentity = identity.configuration,
            let tokenizerIdentity = identity.tokenizer
        else {
            throw RunError.artifactNotReady(
                "the V4.1 execution identities disappeared after validation")
        }
        let huggingFaceData = try Self.verifiedData(
            file: configurationIdentity.file, expectedBytes: configurationIdentity.bytes,
            expectedSHA256: configurationIdentity.sha256, beneath: authority,
            maximumBytes: 1 << 20, cancellation: cancellation)
        let tokenizerData = try Self.verifiedData(
            file: tokenizerIdentity.file, expectedBytes: tokenizerIdentity.bytes,
            expectedSHA256: tokenizerIdentity.sha256, beneath: authority,
            maximumBytes: 32 << 20, cancellation: cancellation)
        let indexData = try authority.openFile("index.json").readAll(maximumBytes: 8 << 20)
        let index = try DeepSeekV41ArtifactIndex(json: indexData)
        // The authority: read through the same rooted opener, and its digest
        // checked against the *index's* own record of it rather than against a
        // constant here.
        let inferenceData = try authority.openFile(index.argumentsFile).readAll(
            maximumBytes: 1 << 20)
        try cancellation.check()

        let config = try DeepSeekV41Config(
            inferenceJSON: inferenceData, huggingFaceJSON: huggingFaceData)
        preparation("configuration loaded")

        let vocabulary = try autoreleasepool {
            try DeepSeekV4Vocabulary(data: tokenizerData)
        }
        preparation("tokenizer loaded")
        for control in DeepSeekV41ChatControl.allCases {
            _ = try vocabulary.id(for: control.rawValue)
        }
        let beginningOfSentence = try vocabulary.id(
            for: DeepSeekV41ChatControl.beginningOfSentence.rawValue)
        let endOfSentence = try vocabulary.id(
            for: DeepSeekV41ChatControl.endOfSentence.rawValue)
        guard vocabulary.vocabularySize == config.vocabularySize else {
            throw RunError.artifactNotReady(
                "the V4.1 tokenizer and model config declare different vocabulary sizes")
        }
        guard beginningOfSentence == config.bosTokenID,
            endOfSentence == config.eosTokenID
        else {
            throw RunError.artifactNotReady(
                "the V4.1 tokenizer controls do not match config bos/eos token ids")
        }

        let access = ModelFileAccess(identityAssurance: .rootedDescriptorIdentity) {
            repositoryPath in
            try authority.openFileDescriptor(repositoryPath)
        }
        // `MINIRUN_V41_PROFILE`, off unless stated and the run allows the
        // instruments: see ``DeepSeekV41DecodeProfile``. A profiled run also
        // counts its forcing points (the eval census), which costs nothing
        // measurable.
        let profileMode = try instruments.profileMode()
        let profile = profileMode == .off ? nil : DeepSeekV41DecodeProfile(mode: profileMode)
        let phaseAccounting =
            profile == nil
            ? DeepSeekV4PhaseAccounting()
            : DeepSeekV4PhaseAccounting(evalCensus: DeepSeekV4EvalCensusCounter(enabled: true))
        let readAccounting = DeepSeekV4ReadAccounting(
            successfulDeterministicReadObserver: {
                [payloadFlow = cancellation.payloadFlow] bytes in
                payloadFlow.recordDeterministic(bytes)
            },
            successfulExpertReadObserver: {
                [payloadFlow = cancellation.payloadFlow] bytes in
                payloadFlow.recordExpert(bytes)
            })

        // A slab width the run did not state follows its budget, priced from
        // these manifests' slab geometry with the plan's own terms.
        guard let cacheBytes = UInt64(exactly: knobs.mlxCacheLimitBytes) else {
            throw RunError.knobOutOfRange(
                name: "mlxCacheLimitBytes", value: "\(knobs.mlxCacheLimitBytes)",
                allowed: "a non-negative UInt64 byte count")
        }
        let declaredBudgetBytes = request.memoryBudgetBytes
        let layer12 = try DeepSeekV41Layer12Configuration.resolve(
            artifactRoot: request.artifact.root,
            allowsAdaptivePerLayerSlab: allowsAdaptivePerLayerSlab,
            knobs: knobs,
            declaredBudgetBytes: declaredBudgetBytes,
            expertCount: config.routedExpertCount,
            environment: instruments.claimsEnvironment ? ProcessInfo.processInfo.environment : nil)
        let perLayerSlabWidth = layer12.explicitPerLayerSlabWidth
        let expertCachePolicy = layer12.expertCachePolicy
        let expertsBypassFileCache = layer12.expertsBypassFileCache
        let expertsUseUBCVictimCache = layer12.expertsUseUBCVictimCache
        let mapsCleanDenseWeights = layer12.mapsCleanDenseWeights
        let locksResidentWeights = layer12.locksResidentWeights
        let nativeChainEnabled = DeepSeekV41NativeChain.isEnabled(
            stated: DeepSeekV41ArtifactWorkload.nativeChainSetting(instruments: instruments))
        let effectivePreAttnStageTopK = nativeChainEnabled ? layer12.preAttnStageTopK : 0
        let requestedPerLayerStagingSlots =
            effectivePreAttnStageTopK > 0 ? 2 * effectivePreAttnStageTopK : 0

        let limits = GPUResidencyLimits.current()
        let prepareEntryFootprint = ProcessFootprint.current()?.footprintBytes ?? 0
        let prepareEntryGPUAllocated = NativeGPUResidencyAccounting.currentGPUAllocatedBytes()
        let prepareHostAvailable = ProcessFootprint.hostAvailableMemory()
        let effectiveResidencyCeiling = DeepSeekV41ProductMemoryBudget
            .effectiveResidencyCeilingBytes(
                residencyCeilingBytes: limits.residencyCeilingBytes,
                entryFootprintBytes: prepareEntryFootprint,
                entryGPUAllocatedBytes: prepareEntryGPUAllocated,
                hostAvailableBytes: prepareHostAvailable)

        let positionCount = DeepSeekV41RunPositions.count(
            for: request, configuredMaximum: config.maximumPositionCount)
        let promptTokenCount: Int
        if case .tokenIDs(let promptIDs) = request.prompt {
            promptTokenCount = promptIDs.count
        } else {
            promptTokenCount = 0
        }
        let initialKVCapacity: Int
        if nativeChainEnabled, promptTokenCount > 0 {
            let neededAtStart = Swift.min(positionCount, promptTokenCount + 1)
            initialKVCapacity = DeepSeekV41NativeChain.steppedCapacity(
                forNeededPositions: neededAtStart, positionLimit: positionCount)
        } else {
            initialKVCapacity = positionCount
        }
        var capturedSheddingContext: DeepSeekV41PerLayerSlabSheddingContext?
        var perLayerSlabSelector: (
            (
                _ layerLayouts: [ExpertLayerLayout],
                _ census: DeepSeekV4MemoryDial.Census,
                _ minimumWidth: Int,
                _ maximumWidth: Int,
                _ retainedHostBytes: UInt64
            ) throws -> (width: Int, stagingSlots: Int)?
        )?
        if layer12.allowsAdaptivePerLayerSlab,
            case .tokenIDs(let promptIDs) = request.prompt,
            !promptIDs.isEmpty
        {
            let positionLimit = promptIDs.count.addingReportingOverflow(
                request.maximumNewTokens - 1)
            if !positionLimit.overflow, positionLimit.partialValue <= config.maximumPositionCount {
                let firstBlock = min(
                    promptIDs.count, firstTurnTokenCount ?? promptIDs.count)
                let laterBlock = DeepSeekV41PromptSchedule.longestLaterBlock(
                    promptTokens: promptIDs.count, firstBlockTokens: firstBlock,
                    laterTurns: laterTurns, laterTurnBlocks: laterTurnBlocks)
                let statedPass = prefillsFirstBlockInOnePass ? firstBlock : nil
                let selectorNewTokens = Swift.max(
                    1, initialKVCapacity - promptIDs.count + 1)
                perLayerSlabSelector = {
                    layerLayouts, census, minimumWidth, maximumWidth, retainedHostBytes in
                    guard let chosen = try DeepSeekV41ProductMemoryBudget
                        .selectPerLayerExpertSlabAndStaging(
                            declaredBudgetBytes: declaredBudgetBytes,
                            config: config,
                            census: census,
                            layerLayouts: layerLayouts,
                            promptTokenCount: promptIDs.count,
                            maximumNewTokens: selectorNewTokens,
                            mlxCacheBytes: cacheBytes,
                            retainedHostBytes: retainedHostBytes,
                            minimumWidth: minimumWidth,
                            maximumWidth: maximumWidth,
                            stageTopK: effectivePreAttnStageTopK,
                            residencyCeilingBytes: effectiveResidencyCeiling,
                            maximumBufferBytes: limits.maximumBufferBytes,
                            firstBlockTokenCount: firstBlock,
                            prefillPassTokens: statedPass,
                            laterBlockTokenCount: laterBlock)
                    else {
                        return nil
                    }
                    capturedSheddingContext = DeepSeekV41PerLayerSlabSheddingContext(
                        declaredBudgetBytes: declaredBudgetBytes,
                        config: config,
                        census: census,
                        layerLayouts: layerLayouts,
                        promptTokenCount: promptIDs.count,
                        mlxCacheBytes: cacheBytes,
                        retainedHostBytes: retainedHostBytes,
                        minimumWidth: minimumWidth,
                        maximumWidth: maximumWidth,
                        stageTopK: effectivePreAttnStageTopK,
                        policy: DeepSeekV41ProductMemoryBudget.currentPolicy,
                        residencyCeilingBytes: effectiveResidencyCeiling,
                        maximumBufferBytes: limits.maximumBufferBytes,
                        firstBlockTokenCount: firstBlock,
                        prefillPassTokens: statedPass,
                        laterBlockTokenCount: laterBlock)
                    return chosen
                }
            }
        }
        var slabWidth: ((_ reservedBytes: (Int) -> UInt64?, _ retained: UInt64) throws -> Int)?
        if perLayerSlabWidth == nil, perLayerSlabSelector == nil, knobs.expertSlabPool,
            knobs.expertSlabSlotsSource == .budget
        {
            slabWidth = { slabBytes, retainedHostBytes in
                try DeepSeekV41ProductMemoryBudget.budgetExpertSlabSlotsPerProjection(
                    declaredBudgetBytes: declaredBudgetBytes, config: config,
                    mlxCacheBytes: cacheBytes, slabBytes: slabBytes,
                    retainedHostBytes: retainedHostBytes)
            }
        }
        // The copying pool keeps the policy's spare entries at every budget;
        // the plan prices them through the artifact's retained host term.
        let spareEntryBuffers = DeepSeekV41ProductMemoryBudget.currentPolicy
            .expertSpareEntryBuffers
        let artifact = try DeepSeekV41ModelArtifact(
            config: config,
            indexData: indexData,
            fileAccess: access,
            expertPoolSlots: knobs.expertPoolSlots,
            expertQueueDepth: knobs.queueDepth,
            // ADR 0013's held-authority path, and its premise is exactly met
            // here: this run has already hashed every one of these bytes in the
            // complete verification pass over this exact revision, the
            // authority is held open for the run's lifetime, and every open
            // goes back through it with the recorded identity rechecked. ADR
            // 0013 measured the same term at 45.1 s of a 58.2 s V4 decode pass;
            // V4.1 re-reads 72 GB of expert tiles for one prefill, and pure-
            // Swift SHA-256 over that is the pass rather than a check on it.
            // With `access`'s rooted identity check, the same premise lets
            // each dense matrix's E4M3 finiteness scan run once per run rather
            // than once per pass (`DeepSeekV41PackedFinitenessMemo`).
            verifiesTileDigests: false,
            adoptsExpertOperands: knobs.expertTileAdoption,
            expertSlabSlotsPerProjection: (perLayerSlabWidth == nil && knobs.expertSlabPool)
                ? knobs.expertSlabSlotsPerProjection : nil,
            expertSlabWidth: slabWidth,
            expertSpareEntryBuffers: spareEntryBuffers,
            headWindowRows: knobs.logitChunkRows,
            boundsLiveOperands: knobs.boundsLiveOperands,
            readAccounting: readAccounting,
            phaseAccounting: phaseAccounting,
            diagnostics: .off,
            // The sentry's check and not the bare cancellation check: every
            // seam that asks "should I stop?" now also asks "am I over?", and
            // the seams are where the bytes are — before a block tensor is
            // read and before a gather operand is stacked.
            cancellationCheck: profiledBudgetCheck(sentry.check, profile: profile),
            profile: profile,
            denseReadDepth: knobs.denseReadDepth,
            perLayerExpertSlabWidth: perLayerSlabWidth,
            perLayerExpertSlabWidthSelector: perLayerSlabSelector,
            expertCachePolicy: expertCachePolicy,
            expertsBypassFileCache: expertsBypassFileCache,
            perLayerExpertQueueDepth: request.knobs.queueDepth == nil
                ? DeepSeekV41ModelArtifact.defaultPerLayerExpertQueueDepth : nil,
            perLayerExpertStagingSlots: requestedPerLayerStagingSlots,
            expertsUseUBCVictimCache: expertsUseUBCVictimCache,
            ubcVictimCacheConfiguration: layer12.ubcVictimCacheConfiguration,
            mapsCleanDenseWeights: mapsCleanDenseWeights,
            loadManifest: { unitID in
                try cancellation.check()
                return try authority.openFile("\(unitID)/manifest.json").readAll(
                    maximumBytes: 8 << 20)
            })
        guard artifact.sourceRepository == configurationIdentity.sourceRepo,
            artifact.sourceRevision == configurationIdentity.sourceRevision,
            artifact.sourceRepository == tokenizerIdentity.sourceRepo,
            artifact.sourceRevision == tokenizerIdentity.sourceRevision
        else {
            throw RunError.artifactNotReady(
                "the opened V4.1 units, config, and tokenizer do not share one source identity")
        }

        preparation("unit manifests reconciled")

        let licence = try authority.openFileDescriptor(tokenizerIdentity.license)
        _ = close(licence)
        try authority.validateCurrentBinding()
        try cancellation.check()

        // The Engram compressed-token map is built from the *verified*
        // tokenizer, and the hasher refuses a checkpoint whose compressed
        // vocabulary is not the one the shipped multipliers were drawn from.
        let tokenMap = try DeepSeekV41EngramTokenMap.build(vocabulary: vocabulary)
        preparation("engram token map built")
        let workload = try DeepSeekV41ArtifactWorkload(
            artifact: artifact, authority: authority, tokenMap: tokenMap,
            knobs: knobs, cancellation: cancellation, sentry: sentry,
            endOfSentenceIDs: [endOfSentence],
            positionCount: positionCount,
            initialKVCapacity: initialKVCapacity,
            slabSheddingContext: capturedSheddingContext,
            session: session,
            sessionBinding: session.map { _ in
                DeepSeekV41SessionBinding(authority: authority, indexData: indexData)
            },
            instruments: instruments,
            locksResidentWeights: locksResidentWeights,
            enablesCEDPrefill: layer12.enablesCEDPrefill,
            enablesEngramDeduplication: layer12.enablesEngramDeduplication,
            preAttnStageTopK: effectivePreAttnStageTopK,
            ubcGhostCapacity: layer12.ubcGhostCapacity,
            effectiveResidencyCeilingBytes: effectiveResidencyCeiling,
            hostAvailableAtPrepareBytes: prepareHostAvailable)
        // The step that killed three chats, and the reason it is named: this is
        // where forty blocks of rotary tables are built. See
        // ``DeepSeekV41RunPositions``.
        preparation("model built")
        return workload
    }

    private static func verifiedData(
        file: String, expectedBytes: UInt64, expectedSHA256: String,
        beneath authority: ArtifactRuntimeAuthority,
        maximumBytes: UInt64,
        cancellation: DeepSeekV4RunCancellation
    ) throws -> Data {
        try cancellation.check()
        let data = try authority.openFile(file).readAll(maximumBytes: maximumBytes)
        guard UInt64(data.count) == expectedBytes,
            SHA256.hexString(SHA256.hash(data)) == expectedSHA256
        else {
            throw RunError.artifactNotReady(
                "\(file) does not match the size and SHA-256 recorded by index.json")
        }
        try cancellation.check()
        return data
    }
}

/// Inputs captured at preparation time for re-sizing a per-layer SLRU expert
/// slab pool strictly before crossing a long-context KV cache tier.
struct DeepSeekV41PerLayerSlabSheddingContext: Sendable {
    let declaredBudgetBytes: UInt64
    let config: DeepSeekV41Config
    let census: DeepSeekV4MemoryDial.Census
    let layerLayouts: [ExpertLayerLayout]
    let promptTokenCount: Int
    let mlxCacheBytes: UInt64
    let retainedHostBytes: UInt64
    let minimumWidth: Int
    let maximumWidth: Int
    let stageTopK: Int
    let policy: DeepSeekV41ProductMemoryBudget.Policy
    let residencyCeilingBytes: UInt64?
    let maximumBufferBytes: UInt64?
    let firstBlockTokenCount: Int
    let prefillPassTokens: Int?
    let laterBlockTokenCount: Int
}

/// The production workload: the admitted artifact, the model over it, and one
/// bounded generation state. All three are dropped by ``shutdown()`` before the
/// engine emits a terminal event.
final class DeepSeekV41ArtifactWorkload: DeepSeekV41RunWorkload {
    private var artifact: DeepSeekV41ModelArtifact?
    private var authority: ArtifactRuntimeAuthority?
    private var model: DeepSeekV41Model?
    private var state: DeepSeekV41GenerationState?
    private let knobs: DeepSeekV41EffectiveKnobs
    private let cancellation: DeepSeekV4RunCancellation
    private let sentry: DeepSeekV41BudgetSentry
    private var beganExecution = false
    private let session: DeepSeekV41SessionOptions?
    private let sessionBinding: DeepSeekV41SessionBinding?
    private var sessionAccount: DeepSeekV41SessionRecord?
    private let checkpointer: DeepSeekV41SessionCheckpointer?
    private var profile: DeepSeekV41DecodeProfile?
    var profileRecord: DeepSeekV41DecodeProfile.Record? { profile?.record }
    var nativePassRecord: String? { model?.nativePass?.recordLine() }
    var nativeChainRecord: String? { model?.nativeChain?.recordLine() }
    let effectiveResidencyCeilingBytes: UInt64?
    let hostAvailableAtPrepareBytes: UInt64?

    /// What the run states about the native layer chain
    /// (`MINIRUN_V41_NATIVE_CHAIN`), read only by a run that claims the
    /// environment; every other run states nothing and takes the shipped
    /// default (``DeepSeekV41NativeChain/isEnabled(stated:)``).
    static func nativeChainSetting(instruments: DeepSeekV41Instruments) -> Bool? {
        instruments.claimsEnvironment ? DeepSeekV41NativeChain.statedSetting() : nil
    }
    /// What the native chain holds for the run's positions, lent from the
    /// envelope with the native pass's bytes; zero without it.
    private var nativeChainHeldBytes: UInt64 = 0

    /// What the run states about the native decode pass, and its schedule:
    /// `MINIRUN_V41_NATIVE` and `MINIRUN_V41_NATIVE_OVERLAP`, read only by a
    /// run that claims the environment; every other run states nothing and
    /// takes the shipped defaults
    /// (``DeepSeekV41NativePass/isEnabled(stated:expertsUseSlab:)``).
    static func nativePassSetting(
        instruments: DeepSeekV41Instruments
    ) -> (stated: Bool?, schedule: DeepSeekV41NativePass.Schedule) {
        guard instruments.claimsEnvironment else {
            return (nil, DeepSeekV41NativePass.defaultSchedule)
        }
        return (
            DeepSeekV41NativePass.environmentSetting,
            DeepSeekV41NativePass.overlapSetting ?? DeepSeekV41NativePass.defaultSchedule
        )
    }
    /// What the native pass holds, lent from the envelope
    /// (``lendNativePass(denseReadAheadBytes:pinning:)``); zero without it.
    private var nativePassHeldBytes: UInt64 = 0
    var sessionRecord: DeepSeekV41SessionRecord? {
        guard var record = sessionAccount else { return nil }
        checkpointer?.fill(&record)
        return record
    }

    let blockCount: Int
    let vocabularySize: Int
    let eosTokenIDs: Set<Int>
    let maximumPositionCount: Int
    let sourceRepository: String
    let sourceRevision: String
    private var releasedExpertPoolBudgetBytes: UInt64
    var expertPoolBudgetBytes: UInt64 {
        artifact?.expertPoolBudgetBytes ?? releasedExpertPoolBudgetBytes
    }
    /// Context for on-demand per-layer SLRU slab shedding before crossing
    /// stepped KV capacity tiers; `nil` when adaptive per-layer slab is off.
    private let slabSheddingContext: DeepSeekV41PerLayerSlabSheddingContext?
    /// Active stepped KV capacity already priced and funded by the current slab
    /// width (`initialKVCapacity` at preparation, advancing monotonically as
    /// tiers are crossed).
    private let initialKVCapacity: Int
    private var activeKVCapacity: Int
    /// One expert's half of a pair tile, in bytes: the unit the pool reserves
    /// in and the unit the routed gather's operands are counted in.
    let expertTileStrideBytes: UInt64
    /// Whether the routed experts are a slab the gather reads in place, which
    /// leaves no gather operands for the plan to price.
    let usesExpertSlab: Bool
    private let config: DeepSeekV41Config
    private let readAccounting: DeepSeekV4ReadAccounting
    private let phaseAccounting: DeepSeekV4PhaseAccounting
    private var releasedPinnedBytes: UInt64 = 0
    private var releasedPinnedBlocks = 0
    private var releasedPinsHead = false
    private var releasedTileReads = 0
    private var releasedTileHits = 0
    private var releasedResidentExpertBytes: UInt64 = 0
    private var releasedResidentExpertCounts = DeepSeekV41ExpertTileCounts()
    private var releasedHostBufferLine: String?
    /// The artifact's priced caps, kept past release for the record.
    private let plannedHostRetained: DeepSeekV41HostRetainedMemory
    private var releasedHostRetained: DeepSeekV41HostRetainedMemoryRecord?
    private var releasedTileCounts = [DeepSeekV41ExpertTileCounts](
        repeating: DeepSeekV41ExpertTileCounts(),
        count: DeepSeekV41ExpertCountingPhase.allCases.count)
    private var releasedSlabSlots: Int?
    private var releasedUsesPerLayerSlab = false
    private var releasedPerLayerSlabWidth: Int?
    private var releasedPerLayerStagingSlots = 0
    private var releasedPerLayerStagingBytes: UInt64 = 0
    private var releasedPerLayerStagingCounts: ExpertSlabPool.StagingCounts?
    private let configuredPreAttnStageTopK: Int
    private let configuredUBCGhostCapacity: Int
    private var releasedMapsCleanDenseWeights = false
    private var releasedMappedDenseBytes = 0
    private var releasedExpertsBypassFileCache = false
    private var releasedExpertsUseUBCVictimCache = false
    private let locksResidentWeights: Bool
    private var appliedResidentWeightLock = false
    private let enablesCEDPrefill: Bool
    private let enablesEngramDeduplication: Bool
    private var singleCBVerifyLent = false
    private var lentDenseReadAheadBytes: UInt64 = 0
    private var lentPinning = false
    private var lentPolicy: DeepSeekV41ProductMemoryBudget.Policy =
        DeepSeekV41ProductMemoryBudget.currentPolicy
    private let dsparkEnabledBySetting: Bool
    private let dsparkEnvironment: [String: String]
    private var dspark: DeepSeekV41NativeDSpark?
    private var releasedDSparkResidentBytes: UInt64 = 0
    private(set) var dsparkEvictionCount = 0

    init(
        artifact: DeepSeekV41ModelArtifact,
        authority: ArtifactRuntimeAuthority,
        tokenMap: DeepSeekV41EngramTokenMap.Map,
        knobs: DeepSeekV41EffectiveKnobs,
        cancellation: DeepSeekV4RunCancellation,
        sentry: DeepSeekV41BudgetSentry,
        endOfSentenceIDs: Set<Int>,
        positionCount: Int,
        initialKVCapacity: Int? = nil,
        slabSheddingContext: DeepSeekV41PerLayerSlabSheddingContext? = nil,
        session: DeepSeekV41SessionOptions? = nil,
        sessionBinding: DeepSeekV41SessionBinding? = nil,
        instruments: DeepSeekV41Instruments = .off,
        locksResidentWeights: Bool = false,
        enablesCEDPrefill: Bool = true,
        enablesEngramDeduplication: Bool = true,
        preAttnStageTopK: Int = DeepSeekV41NativeChain.defaultPreAttnStageTopK,
        ubcGhostCapacity: Int = UBCVictimCache.Configuration.defaultGhostCapacity,
        effectiveResidencyCeilingBytes: UInt64? = nil,
        hostAvailableAtPrepareBytes: UInt64? = nil
    ) throws {
        let config = artifact.config
        self.effectiveResidencyCeilingBytes = effectiveResidencyCeilingBytes
        self.hostAvailableAtPrepareBytes = hostAvailableAtPrepareBytes
        self.locksResidentWeights = locksResidentWeights
        self.enablesCEDPrefill = enablesCEDPrefill
        self.enablesEngramDeduplication = enablesEngramDeduplication
        self.configuredPreAttnStageTopK = preAttnStageTopK
        self.configuredUBCGhostCapacity = ubcGhostCapacity
        self.session = session
        self.sessionBinding = sessionBinding
        self.sessionAccount = session.map { _ in DeepSeekV41SessionRecord() }
        self.checkpointer = session.flatMap { options in
            options.writeTo.map {
                DeepSeekV41SessionCheckpointer(url: $0, cadence: options.checkpoint)
            }
        }
        self.artifact = artifact
        self.authority = authority
        self.knobs = knobs
        self.cancellation = cancellation
        self.sentry = sentry
        self.blockCount = config.numberOfLayers
        self.vocabularySize = config.vocabularySize
        self.eosTokenIDs = endOfSentenceIDs
        self.maximumPositionCount = config.maximumPositionCount
        self.sourceRepository = artifact.sourceRepository
        self.sourceRevision = artifact.sourceRevision
        let resolvedInitialKVCapacity = Swift.max(
            1, Swift.min(initialKVCapacity ?? positionCount, positionCount))
        self.initialKVCapacity = resolvedInitialKVCapacity
        self.activeKVCapacity = resolvedInitialKVCapacity
        self.slabSheddingContext = slabSheddingContext
        let initialExpertPoolBudget = artifact.expertPoolBudgetBytes
        self.releasedExpertPoolBudgetBytes = initialExpertPoolBudget
        self.plannedHostRetained = artifact.hostRetainedMemory
        self.usesExpertSlab = artifact.usesExpertSlab
        // `try?`, so that an artifact with no representable stride is refused
        // by the pool-budget guard below with the sentence it already had,
        // rather than by a different error from one line earlier.
        self.expertTileStrideBytes = (try? artifact.expertTileStrideBytes())
            .map(UInt64.init) ?? 0
        self.config = config
        self.readAccounting = artifact.readAccounting
        self.phaseAccounting = artifact.phaseAccounting
        guard initialExpertPoolBudget > 0 else {
            throw RunError.artifactNotReady(
                "the V4.1 artifact has no representable routed-expert tile stride")
        }
        self.model = try DeepSeekV41Model(
            config: config,
            source: artifact,
            engramIndices: {
                try DeepSeekV41PublishedEngramIndexSource(map: tokenMap, config: config)
            },
            // The positions this run can reach, and not the checkpoint's
            // declared ceiling: see ``DeepSeekV41RunPositions``.
            positionCount: positionCount,
            // The reference quantizes the activation to E4M3 before every
            // expert GEMM and it costs percent, not ulps
            // (`docs/experiments/2026-09-11-v41-phase2-moe.md` §5). A run that
            // skipped it would not be slightly more accurate; it would compute
            // a different function.
            expertActivation: .referenceFP8,
            boundsLiveOperands: knobs.boundsLiveOperands,
            expertSchedule: knobs.expertSchedule,
            phaseAccounting: artifact.phaseAccounting,
            // The guard-only finiteness sweeps are diagnostics and this run
            // still fails closed: the head refuses a non-finite window and the
            // greedy pick refuses a non-finite vector.
            diagnostics: .off)
        self.model?.enablesCEDPrefill = enablesCEDPrefill
        self.model?.enablesEngramDeduplication = enablesEngramDeduplication
        self.model?.profile = artifact.profile
        self.profile = artifact.profile
        let env = instruments.claimsEnvironment ? ProcessInfo.processInfo.environment : [:]
        self.dsparkEnvironment = env
        self.dsparkEnabledBySetting = DeepSeekV41NativeDSpark.statedSetting(env) ?? true
        let native = Self.nativePassSetting(instruments: instruments)
        if DeepSeekV41NativePass.isEnabled(
            stated: native.stated, expertsUseSlab: artifact.usesExpertSlab),
            let pass = DeepSeekV41NativePass(
                config: config, schedule: native.schedule, environment: env)
        {
            self.model?.nativePass = pass
            self.nativePassHeldBytes = DeepSeekV41ProductMemoryBudget.nativePassHeldBytes(
                config: config)
        }
        if DeepSeekV41NativeChain.isEnabled(
            stated: Self.nativeChainSetting(instruments: instruments)),
            let chain = DeepSeekV41NativeChain(
                config: config, preAttnStageTopK: preAttnStageTopK, environment: env)
        {
            self.model?.nativeChain = chain
            self.nativeChainHeldBytes = DeepSeekV41NativeChain.heldBytes(
                config: config, positions: resolvedInitialKVCapacity)
            if slabSheddingContext != nil {
                chain.willGrowKVCache = { [weak self] targetPositions in
                    try self?.ensureBudgetForKVCapacity(targetPositions: targetPositions)
                }
            }
        }
        // Off in every product run; in an arm that allows the instruments, off
        // unless `MINIRUN_V41_DUMP_TRACE` names a directory or
        // `MINIRUN_V41_INDEX_PROBE` / `MINIRUN_V41_FORCE_SELECTIONS` is set.
        // See ``DeepSeekV41Instruments``.
        let trace = instruments.trace(metadata: [
            "source_repository": artifact.sourceRepository,
            "source_revision": artifact.sourceRevision,
            "inference_revision": DeepSeekV41UpstreamInference.revision,
            "position_count": String(positionCount),
        ])
        let probe = try instruments.indexProbe()
        let dsparkTrace = try instruments.dsparkTrace(config: config)
        self.model?.trace = trace
        self.model?.indexObserver = probe
        self.model?.dsparkTrace = dsparkTrace
        self.trace = trace
        self.indexProbe = probe
        self.dsparkTrace = dsparkTrace
        self.profileMode = artifact.profile.map { $0.mode.rawValue }
    }

    private var trace: DeepSeekV41TraceWriter?
    private var indexProbe: DeepSeekV41IndexProbe?
    private var dsparkTrace: DeepSeekV41DSparkTraceWriter?
    private var profileMode: String?

    /// What this run claimed, for its record; nil when it claimed nothing.
    var instrumentRecord: DeepSeekV41InstrumentRecord? {
        var record = DeepSeekV41InstrumentRecord()
        if let trace {
            record.trace = trace.directory.path
            record.tracePasses = trace.tensorPasses
        }
        if let probe = indexProbe {
            if let directory = probe.directory {
                record.indexProbe = directory.path
                record.indexProbeRows = probe.rows.sorted()
                record.indexProbeBlocks = probe.blocks?.sorted()
            }
            if let reference = probe.reference {
                record.forcedSelections = reference.path
                record.forcedRows = probe.forcedRows
                record.forcedRowsDiffering = probe.forcedRowsDiffering
            }
        }
        if let dsparkTrace {
            record.dsparkTrace = dsparkTrace.fileURL.path
        }
        record.profile = profileMode
        return record.isEmpty ? nil : record
    }

    var readAccountingSnapshot: DeepSeekV4ReadAccountingSnapshot? {
        readAccounting.snapshot
    }

    var phaseMetricsSnapshot: DeepSeekV4PhaseMetrics? { phaseAccounting.snapshot }

    var deterministicCensus: DeepSeekV4MemoryDial.Census? { artifact?.census }

    func initialPlanningMaximumNewTokens(
        promptTokenCount: Int, requestedMaximumNewTokens: Int
    ) -> Int {
        guard slabSheddingContext != nil else {
            return requestedMaximumNewTokens
        }
        return Swift.max(1, initialKVCapacity - promptTokenCount + 1)
    }

    /// Re-evaluates `DSpark` residency and per-layer expert slab width/staging
    /// for `targetPositions`, evicting `DSpark` FIRST before any Wave 3C-1
    /// backbone slab shedding, and refusing cleanly when even `minimumWidth`
    /// cannot fit.
    func ensureBudgetForKVCapacity(targetPositions: Int) throws {
        guard targetPositions > activeKVCapacity else { return }
        guard let ctx = slabSheddingContext, let artifact, let pool = artifact.perLayerSlabPool
        else {
            activeKVCapacity = targetPositions
            refreshSingleCBVerifyBudget(kvCapacity: targetPositions)
            return
        }
        // Evict DSpark FIRST before any Wave 3C-1 backbone slab shedding.
        if dspark != nil {
            let effectivePositions = Swift.max(ctx.promptTokenCount, targetPositions)
            let effectiveNewTokens = Swift.max(1, effectivePositions - ctx.promptTokenCount + 1)
            let stillFitsDSpark = (try? DeepSeekV41ProductMemoryBudget.shouldPinDSpark(
                perLayerSlabWidth: pool.width,
                totalExperts: ctx.maximumWidth,
                declaredBudgetBytes: ctx.declaredBudgetBytes,
                config: ctx.config,
                census: ctx.census,
                layerLayouts: ctx.layerLayouts,
                promptTokenCount: ctx.promptTokenCount,
                maximumNewTokens: effectiveNewTokens,
                mlxCacheBytes: ctx.mlxCacheBytes,
                retainedHostBytes: ctx.retainedHostBytes,
                mapsCleanDenseWeights: artifact.mapsCleanDenseWeights,
                policy: ctx.policy,
                residencyCeilingBytes: ctx.residencyCeilingBytes,
                maximumBufferBytes: ctx.maximumBufferBytes,
                firstBlockTokenCount: ctx.firstBlockTokenCount,
                prefillPassTokens: ctx.prefillPassTokens,
                laterBlockTokenCount: ctx.laterBlockTokenCount,
                additionalResidentBytes: artifact.residentExpertBytes)) ?? false
            if !stillFitsDSpark {
                evictDSpark()
            }
        }
        let additionalResidentBytes = artifact.residentExpertBytes
        guard
            let target = try DeepSeekV41ProductMemoryBudget.perLayerSlabTargetForKVCapacity(
                targetPositions: targetPositions,
                currentWidth: pool.width,
                currentStagingSlots: pool.stagingSlots,
                declaredBudgetBytes: ctx.declaredBudgetBytes,
                config: ctx.config,
                census: ctx.census,
                layerLayouts: ctx.layerLayouts,
                promptTokenCount: ctx.promptTokenCount,
                mlxCacheBytes: ctx.mlxCacheBytes,
                retainedHostBytes: ctx.retainedHostBytes,
                minimumWidth: ctx.minimumWidth,
                maximumWidth: ctx.maximumWidth,
                stageTopK: ctx.stageTopK,
                policy: ctx.policy,
                residencyCeilingBytes: ctx.residencyCeilingBytes,
                maximumBufferBytes: ctx.maximumBufferBytes,
                firstBlockTokenCount: ctx.firstBlockTokenCount,
                prefillPassTokens: ctx.prefillPassTokens,
                laterBlockTokenCount: ctx.laterBlockTokenCount,
                additionalResidentBytes: additionalResidentBytes)
        else {
            throw Self.budgetRefusalError(
                forTargetPositions: targetPositions,
                additionalResidentBytes: additionalResidentBytes,
                context: ctx)
        }
        if target.width < ctx.maximumWidth, dspark != nil {
            evictDSpark()
        }
        let shed = try artifact.shedPerLayerExpertSlab(
            width: target.width, stagingSlots: target.stagingSlots)
        if shed {
            model?.nativeChain?.recordSlabWidthShed()
        }
        activeKVCapacity = targetPositions
        refreshSingleCBVerifyBudget(kvCapacity: targetPositions)
    }

    /// Releases `DeepSeekV41NativeDSpark` and all pinned `mtp00..02` weights
    /// without disturbing backbone slabs or KV state.
    func evictDSpark() {
        model?.onDSparkMainHiddens = nil
        guard dspark != nil || artifact?.hasPinnedDSpark == true else { return }
        dspark = nil
        artifact?.releaseDSpark()
        dsparkEvictionCount += 1
        MLX.Memory.clearCache()
    }

    /// Evaluates whether `DSpark` (`mtp00..02`) qualifies for auto-pinning on
    /// surplus full residency (`perLayerSlab == totalExperts && surplus >= max(10 GB, dsparkRequiredBytes)`)
    /// and pins it lazily if so. Invoked strictly *after* `lendNativePass`
    /// establishes `singleCBVerifyLent` so `0` draft files are opened and `0 B`
    /// allocated whenever native chain, single-CB MoE, or single-CB verify is
    /// disabled or cannot be lent by the envelope.
    func maybePinDSpark() throws {
        guard dsparkEnabledBySetting,
            dspark == nil,
            supportsSingleCBVerify,
            let artifact,
            let model,
            let ctx = slabSheddingContext,
            let pool = artifact.perLayerSlabPool,
            pool.isFullBankResident,
            artifact.pinsOutputHead,
            config.numberOfDraftLayers > 0,
            config.draftBlockSize > 0
        else { return }
        let effectivePositions = Swift.max(ctx.promptTokenCount, activeKVCapacity)
        let effectiveNewTokens = Swift.max(1, effectivePositions - ctx.promptTokenCount + 1)
        let qualifies = try DeepSeekV41ProductMemoryBudget.shouldPinDSpark(
            perLayerSlabWidth: pool.width,
            totalExperts: ctx.maximumWidth,
            declaredBudgetBytes: ctx.declaredBudgetBytes,
            config: ctx.config,
            census: ctx.census,
            layerLayouts: ctx.layerLayouts,
            promptTokenCount: ctx.promptTokenCount,
            maximumNewTokens: effectiveNewTokens,
            mlxCacheBytes: ctx.mlxCacheBytes,
            retainedHostBytes: ctx.retainedHostBytes,
            mapsCleanDenseWeights: artifact.mapsCleanDenseWeights,
            policy: ctx.policy,
            residencyCeilingBytes: ctx.residencyCeilingBytes,
            maximumBufferBytes: ctx.maximumBufferBytes,
            firstBlockTokenCount: ctx.firstBlockTokenCount,
            prefillPassTokens: ctx.prefillPassTokens,
            laterBlockTokenCount: ctx.laterBlockTokenCount,
            additionalResidentBytes: artifact.residentExpertBytes)
        guard qualifies else { return }
        let dsparkWeights = try artifact.pinDSpark()
        let engine = try DeepSeekV41NativeDSpark(
            config: config, weights: dsparkWeights, environment: dsparkEnvironment)
        model.onDSparkMainHiddens = { [weak engine] startPosition, mainHiddens in
            engine?.recordCommittedMainHiddens(
                startPosition: startPosition, mainHiddensBF16: mainHiddens)
        }
        self.dspark = engine
        if locksResidentWeights {
            _ = try artifact.setLocksResidentWeights(true)
            appliedResidentWeightLock = true
        }
    }

    static func budgetRefusalError(
        forTargetPositions targetPositions: Int,
        additionalResidentBytes: UInt64 = 0,
        context ctx: DeepSeekV41PerLayerSlabSheddingContext
    ) -> Error {
        let minPoolBytes = ctx.layerLayouts.reduce(UInt64(0)) {
            $0 &+ $1.reservedBytes(width: ctx.minimumWidth)
        }
        let effectivePositions = Swift.max(ctx.promptTokenCount, targetPositions)
        let effectiveNewTokens = Swift.max(1, effectivePositions - ctx.promptTokenCount + 1)
        if let priced = try? DeepSeekV41ProductMemoryBudget.plan(
            declaredBudgetBytes: .max,
            config: ctx.config,
            promptTokenCount: ctx.promptTokenCount,
            maximumNewTokens: effectiveNewTokens,
            expertPoolBytes: minPoolBytes,
            mlxCacheBytes: ctx.mlxCacheBytes,
            pinnedDeterministicBytes: 0,
            retainedHostBytes: ctx.retainedHostBytes,
            policy: ctx.policy,
            gatherStacksOperands: false,
            firstBlockTokenCount: ctx.firstBlockTokenCount,
            prefillPassTokens: ctx.prefillPassTokens,
            laterBlockTokenCount: ctx.laterBlockTokenCount),
            let floor = DeepSeekV41MemoryDialInputs.floor(pricing: priced, policy: ctx.policy),
            let pricedFloor = floor.pricedForPinnedLayers(ctx.census.layerReadBytes.count)
        {
            let dense = ctx.census.chargedDeterministicLayerResidentBytes
            let head = ctx.census.globals.headResidentBytes
            let sum = UInt64Accounting.saturatingSum([
                pricedFloor.totalBytes, dense, head, additionalResidentBytes,
            ])
            if !sum.didOverflow, sum.value > ctx.declaredBudgetBytes {
                return RunError.budgetBelowMinimum(
                    declared: ctx.declaredBudgetBytes,
                    minimum: sum.value,
                    model: .deepseekV41Flash)
            }
        }
        return RunError.runnerUnavailable(
            .deepseekV41Flash,
            reason: "growing V4.1 KV cache to \(targetPositions) positions exceeds the device "
                + "residency ceiling even at minimum per-layer slab width \(ctx.minimumWidth)")
    }

    func productMemoryPlan(
        declaredBudgetBytes: UInt64,
        promptTokenCount: Int,
        maximumNewTokens: Int,
        mlxCacheBytes: UInt64,
        pinnedDeterministicBytes: UInt64,
        firstBlockTokenCount: Int,
        prefillPassTokens: Int?,
        laterBlockTokenCount: Int
    ) throws -> DeepSeekV41ProductMemoryPlan {
        try Self.runPlan(
            declaredBudgetBytes: declaredBudgetBytes,
            config: config,
            promptTokenCount: promptTokenCount,
            maximumNewTokens: maximumNewTokens,
            expertPoolBytes: expertPoolBudgetBytes,
            mlxCacheBytes: mlxCacheBytes,
            pinnedDeterministicBytes: pinnedDeterministicBytes,
            expertTileStrideBytes: expertTileStrideBytes,
            hostRetainedBytes: plannedHostRetained.totalBytes,
            usesExpertSlab: usesExpertSlab,
            firstBlockTokenCount: firstBlockTokenCount,
            prefillPassTokens: prefillPassTokens,
            laterBlockTokenCount: laterBlockTokenCount,
            denseReadAheadBytes: artifact?.widestStreamedDenseReadBytes ?? 0,
            nativePassHeldBytes: nativePassHeldBytes + nativeChainHeldBytes
        ).plan
    }

    /// A run's plan, from its terms, and whether the envelope lends its
    /// native pass (``DeepSeekV41NativePass``, `nativePassHeldBytes` its
    /// buffers; zero without one) its bytes beside the read-ahead the plan
    /// holds. The pass is not a term of the plan
    /// (``DeepSeekV41ProductMemoryBudget/lendsNativePass(heldBytes:denseReadAheadBytes:policy:pinning:)``),
    /// so a run with it is admitted against the plan the floor and the App's
    /// reply ceiling price.
    static func runPlan(
        declaredBudgetBytes: UInt64,
        config: DeepSeekV41Config,
        promptTokenCount: Int,
        maximumNewTokens: Int,
        expertPoolBytes: UInt64,
        mlxCacheBytes: UInt64,
        pinnedDeterministicBytes: UInt64,
        expertTileStrideBytes: UInt64,
        hostRetainedBytes: UInt64,
        usesExpertSlab: Bool,
        firstBlockTokenCount: Int,
        prefillPassTokens: Int?,
        laterBlockTokenCount: Int,
        denseReadAheadBytes: UInt64,
        nativePassHeldBytes: UInt64,
        policy: DeepSeekV41ProductMemoryBudget.Policy = DeepSeekV41ProductMemoryBudget
            .currentPolicy
    ) throws -> (plan: DeepSeekV41ProductMemoryPlan, nativePassLent: Bool) {
        let plan = try DeepSeekV41ProductMemoryBudget.plan(
            declaredBudgetBytes: declaredBudgetBytes,
            config: config,
            promptTokenCount: promptTokenCount,
            maximumNewTokens: maximumNewTokens,
            expertPoolBytes: expertPoolBytes,
            mlxCacheBytes: mlxCacheBytes,
            pinnedDeterministicBytes: pinnedDeterministicBytes,
            expertTileStrideBytes: expertTileStrideBytes,
            retainedHostBytes: hostRetainedBytes,
            policy: policy,
            // A slab run's gather reads the pool in place, and the pool is
            // already priced above as the slab's own bytes.
            gatherStacksOperands: !usesExpertSlab,
            firstBlockTokenCount: firstBlockTokenCount,
            prefillPassTokens: prefillPassTokens,
            laterBlockTokenCount: laterBlockTokenCount,
            denseReadAheadBytes: denseReadAheadBytes)
        return (
            plan,
            DeepSeekV41ProductMemoryBudget.lendsNativePass(
                heldBytes: nativePassHeldBytes, denseReadAheadBytes: plan.denseReadAheadBytes,
                policy: policy)
        )
    }

    /// Whether the transient envelope can lend the lazily-allocated full-
    /// residency multi-row verify scratch (fixed buffers, `candidateMasks` at
    /// `kvCapacity`, and 3 lazy Metal runtimes) plus `SAMDrafter` beside the
    /// native chain, native pass, and dense read-ahead (`DECISIONS.md` entry 1).
    static func canLendSingleCBVerify(
        config: DeepSeekV41Config,
        kvCapacity: Int,
        nativePassHeldBytes: UInt64,
        denseReadAheadBytes: UInt64,
        pinning: Bool,
        policy: DeepSeekV41ProductMemoryBudget.Policy = DeepSeekV41ProductMemoryBudget.currentPolicy
    ) -> Bool {
        let chainHeld = DeepSeekV41NativeChain.heldBytes(config: config, positions: kvCapacity)
        let verifyHeld = DeepSeekV41NativeChain.verifyScratchBytes(
            config: config, maxRows: DeepSeekV41NativeChain.maxVerifyRows, kvCapacity: kvCapacity)
        let samHeld = SAMDrafter.estimatedMaxMemoryBytes
        let sum = UInt64Accounting.saturatingSum([
            chainHeld, nativePassHeldBytes, verifyHeld, samHeld,
        ])
        guard !sum.didOverflow else { return false }
        return DeepSeekV41ProductMemoryBudget.lendsNativePass(
            heldBytes: sum.value, denseReadAheadBytes: denseReadAheadBytes,
            policy: policy, pinning: pinning)
    }

    /// Re-checks envelope headroom for full-residency single-CB verify at
    /// `kvCapacity` (called from `lendNativePass` and after every stepped KV
    /// growth in `ensureBudgetForKVCapacity`). Disables verify cleanly when
    /// headroom shrinks below `verifyScratchBytes + SAMDrafter`.
    @discardableResult
    func refreshSingleCBVerifyBudget(kvCapacity: Int) -> Bool {
        guard let chain = model?.nativeChain else {
            singleCBVerifyLent = false
            return false
        }
        let fits = Self.canLendSingleCBVerify(
            config: config, kvCapacity: kvCapacity,
            nativePassHeldBytes: nativePassHeldBytes,
            denseReadAheadBytes: lentDenseReadAheadBytes,
            pinning: lentPinning, policy: lentPolicy)
        singleCBVerifyLent = fits
        if !fits {
            chain.singleCBVerifyEnabled = false
            evictDSpark()
        }
        return fits
    }

    /// Keeps the native pass when the envelope lends it its bytes beside the
    /// dense read-ahead this run holds, and turns it off when it does not;
    /// the line says which. Nil for a run without the pass.
    func lendNativePass(denseReadAheadBytes: UInt64, pinning: Bool) -> String? {
        lendNativePass(
            denseReadAheadBytes: denseReadAheadBytes, pinning: pinning,
            policy: DeepSeekV41ProductMemoryBudget.currentPolicy)
    }

    func lendNativePass(
        denseReadAheadBytes: UInt64, pinning: Bool,
        policy: DeepSeekV41ProductMemoryBudget.Policy
    ) -> String? {
        lentDenseReadAheadBytes = denseReadAheadBytes
        lentPinning = pinning
        lentPolicy = policy
        var lines = [String]()
        if model?.nativeChain != nil {
            // The chain first, with the pass's bytes beside it: a run that
            // cannot lend both keeps the pass alone when that fits.
            let held = nativeChainHeldBytes + nativePassHeldBytes
            if DeepSeekV41ProductMemoryBudget.lendsNativePass(
                heldBytes: held, denseReadAheadBytes: denseReadAheadBytes,
                policy: policy, pinning: pinning)
            {
                lines.append(
                    "V4.1 native chain: on, \(nativeChainHeldBytes) B lent from the envelope "
                        + "beside the pass's \(nativePassHeldBytes) B and a "
                        + "\(denseReadAheadBytes) B read-ahead")
                let verifyFits = refreshSingleCBVerifyBudget(kvCapacity: activeKVCapacity)
                if !verifyFits, artifact?.isFullBankResident == true {
                    let needed = DeepSeekV41NativeChain.verifyScratchBytes(
                        config: config, maxRows: DeepSeekV41NativeChain.maxVerifyRows,
                        kvCapacity: activeKVCapacity) + SAMDrafter.estimatedMaxMemoryBytes
                    lines.append(
                        "V4.1 single-CB verify: off, the envelope cannot lend its "
                            + "\(needed) B beside the chain and pass")
                }
            } else {
                model?.nativeChain = nil
                singleCBVerifyLent = false
                evictDSpark()
                lines.append(
                    "V4.1 native chain: off, the envelope cannot lend its "
                        + "\(nativeChainHeldBytes) B beside the pass's \(nativePassHeldBytes) B "
                        + "and a \(denseReadAheadBytes) B read-ahead")
                nativeChainHeldBytes = 0
            }
        }
        if let pass = lendNativePassAlone(
            denseReadAheadBytes: denseReadAheadBytes, chainBytes: nativeChainHeldBytes,
            pinning: pinning, policy: policy)
        {
            lines.append(pass)
        }
        return lines.isEmpty ? nil : lines.joined(separator: "\n")
    }

    private func lendNativePassAlone(
        denseReadAheadBytes: UInt64, chainBytes: UInt64, pinning: Bool,
        policy: DeepSeekV41ProductMemoryBudget.Policy = DeepSeekV41ProductMemoryBudget.currentPolicy
    ) -> String? {
        guard model?.nativePass != nil else { return nil }
        let held = nativePassHeldBytes
        let beside =
            "\(denseReadAheadBytes) B read-ahead"
            + (chainBytes > 0 ? " and the chain's \(chainBytes) B" : "")
        if DeepSeekV41ProductMemoryBudget.lendsNativePass(
            heldBytes: held + chainBytes, denseReadAheadBytes: denseReadAheadBytes,
            policy: policy, pinning: pinning)
        {
            return "V4.1 native pass: on, \(held) B lent from the envelope beside a " + beside
        }
        model?.nativePass = nil
        nativePassHeldBytes = 0
        return "V4.1 native pass: off, the envelope cannot lend its \(held) B beside a "
            + beside
    }

    func setDenseReadAhead(allowed: Bool, pinning: Bool) -> (depth: Int, bytes: UInt64) {
        let held =
            allowed
            ? DeepSeekV41ProductMemoryBudget.heldDenseReadAheadBytes(
                artifact?.widestStreamedDenseReadBytes ?? 0, pinning: pinning)
            : 0
        let depth = held > 0 ? 1 : 0
        artifact?.denseReadAheadDepth = depth
        return (depth, held)
    }

    /// What the run keeps in host buffers between reads: the planned caps
    /// from the artifact, and while it is open what the pools hold. After
    /// ``shutdown()`` the measurement is the one taken just before release.
    var hostRetainedMemoryRecord: DeepSeekV41HostRetainedMemoryRecord? {
        guard let artifact else {
            return releasedHostRetained
                ?? DeepSeekV41HostRetainedMemoryRecord(
                    planned: plannedHostRetained, peak: .none, atRelease: nil)
        }
        return DeepSeekV41HostRetainedMemoryRecord(
            planned: plannedHostRetained, peak: artifact.hostRetainedPeak, atRelease: nil)
    }

    func installPinnedTier(
        blocks: Set<Int>, outputHead: Bool,
        residentExperts: [Int: Set<DeepSeekV41ExpertProjection>]
    ) throws {
        try artifact?.installPinnedTier(
            blocks: blocks, outputHead: outputHead, residentExperts: residentExperts)
        if locksResidentWeights, !appliedResidentWeightLock {
            _ = try artifact?.setLocksResidentWeights(true)
            appliedResidentWeightLock = true
        }
    }

    var pinnedResidentBytes: UInt64 { artifact?.pinnedResidentBytes ?? releasedPinnedBytes }
    var residentExpertBytes: UInt64 {
        artifact?.residentExpertBytes ?? releasedResidentExpertBytes
    }
    var residentExpertTileCounts: DeepSeekV41ExpertTileCounts {
        artifact?.residentExpertTileCounts ?? releasedResidentExpertCounts
    }
    var pinnedBlockCount: Int { artifact?.pinnedBlockCount ?? releasedPinnedBlocks }
    var pinsOutputHead: Bool { artifact?.pinsOutputHead ?? releasedPinsHead }
    var expertTileReads: Int { artifact?.expertTileReads ?? releasedTileReads }
    var expertTileHits: Int { artifact?.expertTileHits ?? releasedTileHits }
    var expertPoolHostBufferLine: String? {
        artifact?.expertPoolHostBufferLine ?? releasedHostBufferLine
    }

    func countExpertTiles(as phase: DeepSeekV41ExpertCountingPhase) {
        artifact?.expertTileCountingPhase = phase
    }

    func expertTileCounts(
        _ phase: DeepSeekV41ExpertCountingPhase
    ) -> DeepSeekV41ExpertTileCounts {
        artifact?.expertTileCounts(phase) ?? releasedTileCounts[phase.rawValue]
    }

    var expertSlabSlotsPerProjection: Int? {
        guard let artifact else { return releasedSlabSlots }
        return artifact.expertSlabSlotsPerProjection
    }
    var usesPerLayerExpertSlab: Bool {
        artifact?.usesPerLayerExpertSlab ?? releasedUsesPerLayerSlab
    }
    var perLayerExpertSlabWidth: Int? {
        artifact?.perLayerSlabPool?.width ?? releasedPerLayerSlabWidth
    }
    var perLayerStagingSlots: Int {
        artifact?.perLayerStagingSlots ?? releasedPerLayerStagingSlots
    }
    var perLayerStagingBytes: UInt64 {
        artifact?.perLayerStagingBytes ?? releasedPerLayerStagingBytes
    }
    var preAttnStageTopK: Int {
        perLayerStagingSlots > 0 ? configuredPreAttnStageTopK : 0
    }
    var perLayerStagingCounts: ExpertSlabPool.StagingCounts? {
        artifact?.perLayerStagingCounts ?? releasedPerLayerStagingCounts
    }
    var mapsCleanDenseWeights: Bool {
        artifact?.mapsCleanDenseWeights ?? releasedMapsCleanDenseWeights
    }
    var mappedDenseBytes: Int {
        artifact?.mappedResidentBytes ?? releasedMappedDenseBytes
    }
    var expertsBypassFileCache: Bool {
        artifact?.expertsBypassFileCache ?? releasedExpertsBypassFileCache
    }
    var expertsUseUBCVictimCache: Bool {
        artifact?.expertsUseUBCVictimCache ?? releasedExpertsUseUBCVictimCache
    }

    func prefill(
        tokenIDs: [Int], decodePositionLimit: Int, passTokens: Int,
        cancellationCheck: () throws -> Void,
        onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        try beginIfNeeded(cancellationCheck: cancellationCheck)
        guard let model else {
            throw RunError.artifactNotReady("the V4.1 workload was already released")
        }
        state?.release()
        state = nil
        let result = try model.prefill(
            tokenIDs: tokenIDs,
            decodePositionLimit: decodePositionLimit,
            passTokens: passTokens,
            cancellationCheck: cancellationCheck,
            onBlockCompleted: onBlockCompleted)
        state = result.state
        if model.nativeChain != nil {
            artifact?.perLayerSlabPool?.releaseMLXViews()
            MLX.Memory.clearCache()
        }
        checkpointIfAsked()
        return DeepSeekV41WorkloadStep(step: result.step)
    }

    func schedulePrompt(
        tokenIDs: [Int], decodePositionLimit: Int, passTokens: Int
    ) throws -> DeepSeekV41PromptSchedule {
        guard let session else {
            return try DeepSeekV41PromptSchedule.make(
                prompt: tokenIDs, firstBlockTokens: tokenIDs.count, restored: nil)
        }
        guard let model else {
            throw RunError.artifactNotReady("the V4.1 workload was already released")
        }
        var restored: DeepSeekV41GenerationState?
        var unusable: String?
        if let url = session.restoreFrom, let binding = sessionBinding {
            sessionAccount?.restoredFrom = url.path
            if FileManager.default.fileExists(atPath: url.path) {
                let started = MonotonicClock.now()
                do {
                    restored = try DeepSeekV41SessionState.restore(
                        from: url, model: model, binding: binding,
                        decodePositionLimit: decodePositionLimit,
                        firstBlockTokens: session.firstTurnTokenCount)
                } catch {
                    unusable = "the session state was not restored: \(error)"
                }
                sessionAccount?.restoreSeconds = MonotonicClock.seconds(since: started)
            } else {
                unusable = "no session state was found"
            }
        }
        let schedule: DeepSeekV41PromptSchedule
        do {
            schedule = try DeepSeekV41PromptSchedule.make(
                prompt: tokenIDs,
                firstBlockTokens: session.firstTurnTokenCount ?? tokenIDs.count,
                restored: restored.map { ($0.tokenIDs, $0.firstBlockTokens) },
                unusableReason: unusable,
                laterTurns: session.laterTurns, laterTurnBlocks: session.laterTurnBlocks)
        } catch {
            restored?.release()
            throw RunError.promptNotSupported(reason: "\(error)")
        }
        if case .continued = schedule.path {
            if let restoredState = restored {
                let target = DeepSeekV41NativeChain.steppedCapacity(
                    forNeededPositions: restoredState.position + 1,
                    positionLimit: decodePositionLimit)
                do {
                    try ensureBudgetForKVCapacity(targetPositions: target)
                } catch {
                    restored?.release()
                    throw error
                }
            }
            state = restored
        } else {
            restored?.release()
        }
        sessionAccount?.record(
            schedule, statedFirstTurn: session.firstTurnTokenCount != nil,
            passTokens: passTokens)
        return schedule
    }

    func extend(
        tokenIDs: [Int], passTokens: Int, cancellationCheck: () throws -> Void,
        onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        try beginIfNeeded(cancellationCheck: cancellationCheck)
        guard let model, state != nil else {
            throw RunError.artifactNotReady(
                "a V4.1 later block has no admitted artifact and prefill state")
        }
        // Consuming, as decode is: a pass that throws drops the state rather
        // than leaving a half-advanced one to be written or continued.
        var advancing = state!
        state = nil
        do {
            let target = DeepSeekV41NativeChain.steppedCapacity(
                forNeededPositions: advancing.position + tokenIDs.count,
                positionLimit: advancing.decodePositionLimit)
            try ensureBudgetForKVCapacity(targetPositions: target)
            let step = try model.extend(
                tokenIDs: tokenIDs, state: &advancing, passTokens: passTokens,
                cancellationCheck: cancellationCheck, onBlockCompleted: onBlockCompleted)
            state = advancing
            checkpointIfAsked()
            return DeepSeekV41WorkloadStep(step: step)
        } catch {
            advancing.release()
            throw error
        }
    }

    var supportsSingleCBVerify: Bool {
        guard singleCBVerifyLent,
            let artifact, artifact.isFullBankResident,
            let chain = model?.nativeChain,
            chain.singleCBMoEEnabled,
            chain.singleCBVerifyEnabled,
            model?.trace == nil,
            model?.dsparkTrace == nil
        else { return false }
        return true
    }

    var supportsDSpark: Bool {
        supportsSingleCBVerify && dspark != nil
    }

    var hasDSparkMainHiddensObserver: Bool {
        model?.onDSparkMainHiddens != nil
    }

    var dsparkResidentBytes: UInt64 {
        artifact?.dsparkResidentBytes ?? releasedDSparkResidentBytes
    }

    func draftDSpark(after tokenID: Int, maxDrafts: Int) throws -> [Int]? {
        guard supportsDSpark, let dspark, maxDrafts >= 1,
            dspark.pendingCommittedCount > 0
        else { return nil }
        let result = try dspark.draft(inputTokenID: tokenID)
        return Array(result.drafts.prefix(maxDrafts))
    }

    func decode(
        tokenID: Int, cancellationCheck: () throws -> Void,
        onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        try beginIfNeeded(cancellationCheck: cancellationCheck)
        guard let model, state != nil else {
            throw RunError.artifactNotReady(
                "V4.1 decode has no admitted artifact and prefill state")
        }
        // Consuming, like V4's session decode and for the same reason: the
        // caches are replaced in place, so a run's declared ceiling never funds
        // a complete old generation and a complete new one at once.
        var advancing = state!
        state = nil
        do {
            if let chain = model.nativeChain, chain.serves(model) {
                // Native chain invokes `willGrowKVCache` strictly before `Caches.grow`.
            } else {
                let target = DeepSeekV41NativeChain.steppedCapacity(
                    forNeededPositions: advancing.position + 1,
                    positionLimit: advancing.decodePositionLimit)
                try ensureBudgetForKVCapacity(targetPositions: target)
            }
            let step = try model.decode(
                tokenID: tokenID, state: &advancing,
                cancellationCheck: cancellationCheck,
                onBlockCompleted: onBlockCompleted)
            state = advancing
            checkpointIfAsked()
            return DeepSeekV41WorkloadStep(step: step)
        } catch {
            advancing.release()
            throw error
        }
    }

    func verify(
        candidateTokens: [Int], maxEmit: Int, eosTokenIDs: Set<Int>,
        cancellationCheck: () throws -> Void,
        onBlockCompleted: (Int, Int) -> Void
    ) throws -> [DeepSeekV41WorkloadStep]? {
        guard supportsSingleCBVerify else { return nil }
        try beginIfNeeded(cancellationCheck: cancellationCheck)
        guard let model, state != nil else {
            throw RunError.artifactNotReady(
                "V4.1 verify has no admitted artifact and prefill state")
        }
        var advancing = state!
        state = nil
        do {
            guard let steps = try model.verify(
                candidateTokens: candidateTokens,
                state: &advancing,
                maxEmit: maxEmit,
                eosTokenIDs: eosTokenIDs,
                cancellationCheck: cancellationCheck,
                onBlockCompleted: onBlockCompleted)
            else {
                state = advancing
                return nil
            }
            state = advancing
            checkpointIfAsked()
            return steps.map(DeepSeekV41WorkloadStep.init(step:))
        } catch {
            advancing.release()
            throw error
        }
    }

    func validateTerminalBinding() throws {
        guard let authority else {
            throw RunError.artifactNotReady("the V4.1 runtime authority was released early")
        }
        try authority.validateAllFilesCurrent()
    }

    func shutdown() {
        releasedExpertPoolBudgetBytes =
            artifact?.expertPoolBudgetBytes ?? releasedExpertPoolBudgetBytes
        releasedPinnedBytes = artifact?.pinnedResidentBytes ?? releasedPinnedBytes
        releasedPinnedBlocks = artifact?.pinnedBlockCount ?? releasedPinnedBlocks
        releasedPinsHead = artifact?.pinsOutputHead ?? releasedPinsHead
        releasedTileReads = artifact?.expertTileReads ?? releasedTileReads
        releasedTileHits = artifact?.expertTileHits ?? releasedTileHits
        releasedResidentExpertBytes = artifact?.residentExpertBytes ?? releasedResidentExpertBytes
        releasedResidentExpertCounts =
            artifact?.residentExpertTileCounts ?? releasedResidentExpertCounts
        releasedHostBufferLine = artifact?.expertPoolHostBufferLine ?? releasedHostBufferLine
        if let artifact {
            releasedHostRetained = DeepSeekV41HostRetainedMemoryRecord(
                planned: plannedHostRetained, peak: artifact.hostRetainedPeak,
                atRelease: artifact.hostRetainedNow)
            releasedTileCounts = DeepSeekV41ExpertCountingPhase.allCases.map {
                artifact.expertTileCounts($0)
            }
            releasedSlabSlots = artifact.expertSlabSlotsPerProjection
            releasedUsesPerLayerSlab = artifact.usesPerLayerExpertSlab
            releasedPerLayerSlabWidth = artifact.perLayerSlabPool?.width
            releasedPerLayerStagingSlots = artifact.perLayerStagingSlots
            releasedPerLayerStagingBytes = artifact.perLayerStagingBytes
            releasedPerLayerStagingCounts = artifact.perLayerStagingCounts
            releasedMapsCleanDenseWeights = artifact.mapsCleanDenseWeights
            releasedMappedDenseBytes = artifact.mappedResidentBytes
            releasedExpertsBypassFileCache = artifact.expertsBypassFileCache
            releasedExpertsUseUBCVictimCache = artifact.expertsUseUBCVictimCache
            if artifact.usesPerLayerExpertSlab || artifact.mapsCleanDenseWeights
                || locksResidentWeights
            {
                let lockBytes = artifact.weightLockOutcome?.lockedBytes ?? 0
                let lockErr = artifact.weightLockOutcome?.error ?? "none"
                let ubc = artifact.ubcVictimCacheStats.map {
                    let peakCompressed = $0.peakCompressedBytes.map(String.init) ?? "none"
                    return "ubcGhostCap=\(configuredUBCGhostCapacity) "
                        + "ubcGhostHits=\($0.ghostHits) ubcCachedReads=\($0.cachedReads) "
                        + "ubcNocacheReads=\($0.nocacheReads) ubcBreakerTrips=\($0.breakerTrips) "
                        + "ubcPeakCompressedBytes=\(peakCompressed)"
                } ?? "ubc=off"
                let stageSummary: String
                if let pool = artifact.perLayerSlabPool, pool.stagingSlots > 0 {
                    let sc = pool.stagingCounts
                    stageSummary =
                        " stagingSlots=\(pool.stagingSlots) stagingBytes=\(pool.stagingBytes) "
                        + "stageTopK=\(configuredPreAttnStageTopK) stageReads=\(sc.reads) "
                        + "stageCovered=\(sc.covered) stageMisses=\(sc.misses) "
                        + "stageSkipped=\(sc.skipped) stageFailed=\(sc.failed)"
                } else {
                    stageSummary = " stagingSlots=0"
                }
                print(
                    "[v41-layer12] perLayerSlab=\(artifact.perLayerSlabPool?.width ?? 0) "
                        + "mappedDenseBytes=\(artifact.mappedResidentBytes) "
                        + "lockedBytes=\(lockBytes) lockErr=\(lockErr) "
                        + "tileReads=\(artifact.expertTileReads) tileHits=\(artifact.expertTileHits) "
                        + ubc + stageSummary)
            }
        }
        if let stats = model?.prefillAccelerationStats {
            print(
                "[v41-prefill-accel] ced=\(enablesCEDPrefill) "
                    + "cedChunksSkipped=\(stats.cedChunksWithSkippedBlocks)/\(stats.cedChunksEvaluated) "
                    + "cedSkippedBlockPasses=\(stats.cedSkippedBlockPasses) "
                    + "cedSkippedTokenBlocks=\(stats.cedSkippedTokenBlocks) "
                    + "engramDedup=\(enablesEngramDeduplication) "
                    + "engramTuples=\(stats.engramProjectedTuples)/\(stats.engramTotalTokens) "
                    + "engramRows=\(stats.engramUniqueRowLookups)/\(stats.engramTotalRowLookups)")
        }
        dsparkTrace?.close()
        dsparkTrace = nil
        releasedDSparkResidentBytes = artifact?.dsparkResidentBytes ?? releasedDSparkResidentBytes
        model?.onDSparkMainHiddens = nil
        dspark = nil
        writeSessionSnapshotIfAsked()
        state?.release()
        state = nil
        model = nil
        artifact?.release()
        artifact = nil
        authority = nil
        Self.reclaimTransientMemory()
    }

    /// After a completed pass: written only when the session asks for every
    /// pass.
    private func checkpointIfAsked() {
        guard let checkpointer, let model, let state, let binding = sessionBinding else {
            return
        }
        checkpointer.passCompleted(positions: state.position) { url in
            try DeepSeekV41SessionState.snapshot(state, model: model, binding: binding, to: url)
        }
    }

    /// At release, and only for a state that stands at a pass boundary: a
    /// pass that threw has already dropped it, and whatever an earlier pass
    /// wrote stays on disk.
    private func writeSessionSnapshotIfAsked() {
        guard let checkpointer, let binding = sessionBinding else { return }
        guard let model, let state else {
            checkpointer.released(positions: nil) { _ in
                preconditionFailure("nothing is written without a state")
            }
            return
        }
        checkpointer.released(positions: state.position) { url in
            try DeepSeekV41SessionState.snapshot(state, model: model, binding: binding, to: url)
        }
    }

    func prepareForExecution() throws {
        if locksResidentWeights, !appliedResidentWeightLock {
            _ = try artifact?.setLocksResidentWeights(true)
            appliedResidentWeightLock = true
        }
        MLX.Memory.cacheLimit = knobs.mlxCacheLimitBytes
        Self.reclaimTransientMemory()
        beganExecution = true
    }

    private func beginIfNeeded(cancellationCheck: () throws -> Void) throws {
        try cancellationCheck()
        if !beganExecution { try prepareForExecution() }
    }

    private static func reclaimTransientMemory() {
        MLX.Memory.clearCache()
        _ = malloc_zone_pressure_relief(nil, 0)
    }
}

/// The product engine for V4.1: acceptance, the pass loop, the events a chat
/// draws, and the run record a gate compares.
///
/// Byte for byte the same *shape* as ``DeepSeekV4RunEngine``, because a record
/// a reader can put beside a V4 record is worth more than a tidier one, and
/// because the logits digest has to be comparable: ``logitsDigest(_:)`` uses
/// `DeepSeekV4LogitsDump.rawBytes`, so a V4 and a V4.1 digest of the same vector
/// are the same string.
final class DeepSeekV41RunEngine {
    struct TeardownRecord: Codable, Sendable, Equatable {
        var workloadWasPrepared = false
        var workloadReleased = false
        var scopeWasHeld = false
        var scopeReleased = false
        var mlxCacheBytesAfterClear: UInt64 = 0
    }

    private enum Outcome: String { case finished, cancelled }

    private let request: RunRequest
    private let capabilities: RunnerCapabilities
    /// What the run was asked for, and after preparation what it got: a slab
    /// width the run did not state is chosen once the artifact is open.
    private var knobs: DeepSeekV41EffectiveKnobs
    private let enforcesProductMemoryPolicy: Bool
    /// Whether the first block goes in one pass whatever the plan would take
    /// (``DeepSeekV41DecodeRunner/prefillsFirstBlockInOnePass``). False
    /// outside an arm held to a reference run's shape.
    private let prefillsFirstBlockInOnePass: Bool
    /// The pass the plan took for the first block and every later block, and
    /// the first block.
    private var prefillPassTokens = 0
    private var firstBlockTokenCount = 0
    /// The longest later turn the plan priced as one block at its offset; 0
    /// when the conversation's later ids go one pass each.
    private var laterBlockTokenCount = 0
    /// The prompt's passes up to the first generated token, and how many of
    /// them have completed, for the phase's ``RunPromptPassProgress``.
    private var promptPassTotal = 0
    private var promptPassesCompleted = 0
    private var prefillPasses: Int {
        let pass = max(1, prefillPassTokens)
        return (firstBlockTokenCount + pass - 1) / pass
    }
    private let handle: RunHandleID
    private let cancellation: DeepSeekV4RunCancellation
    private let factory: any DeepSeekV41RunWorkloadFactory
    private let continuation: AsyncThrowingStream<RunEvent, Error>.Continuation

    private let started = Date()
    private let startedTick = MonotonicClock.now()
    private var phaseName = "starting"
    private var generationStage: RunGenerationStage = .preparing
    private var thermalTrail: [ThermalTransition] = []
    private let sentry: DeepSeekV41BudgetSentry
    private var tokenIDs: [Int] = []
    /// Which prompt id a replay is on; nil outside a replay.
    private var replay: RunReplayProgress?
    private var passSeconds: [Double] = []
    private var lastLogitsProvider: (@Sendable () -> [Float])?
    private var terminalLogitsDigest: String?
    /// `eos` or `length` once the turn's last pass is in; nil before.
    private var finishReason: String?
    private let logitsDump: DeepSeekV4LogitsDump?
    private var workload: (any DeepSeekV41RunWorkload)?
    private var environment: EnvironmentReport?
    private var sourceRepository = ""
    private var sourceRevision = ""
    private var productMemoryPlan: DeepSeekV41ProductMemoryPlan?
    private var pinPlan: PinPlan?
    private var completedTokenBytes: ByteAccounting?
    private var prefillBytes: ByteAccounting?
    private var phaseBoundary: DeepSeekV4PhaseMetrics?
    private var prefillPhaseMetrics: DeepSeekV4PhaseMetrics?
    private var denseReadAheadDepth = 0
    private var denseReadAheadBytes: UInt64 = 0
    private var decodePhaseMetrics: [DeepSeekV4PhaseMetrics] = []
    private var terminalReadAccounting: DeepSeekV4ReadAccountingSnapshot?
    private var teardownRecord: TeardownRecord?
    private var terminalPinnedBytes: UInt64 = 0
    /// What the process was already holding when this run's first allocation
    /// was made. See where it is set.
    private var entryFootprintBytes: UInt64 = 0
    private var terminalPinnedBlocks = 0
    private var terminalPinsHead = false
    /// Cumulative `ri_diskio_bytesread` sampled at execution entry, right
    /// before decode starts, and at teardown (nil on platforms without
    /// `proc_pid_rusage`).
    private var diskBytesReadAtEntry: UInt64?
    private var diskBytesReadAtDecodeStart: UInt64?
    private var diskBytesReadAtEnd: UInt64?

    init(
        request: RunRequest, capabilities: RunnerCapabilities,
        knobs: DeepSeekV41EffectiveKnobs,
        enforcesProductMemoryPolicy: Bool,
        prefillsFirstBlockInOnePass: Bool = false,
        handle: RunHandleID,
        cancellation: DeepSeekV4RunCancellation,
        factory: any DeepSeekV41RunWorkloadFactory,
        logitsDump: DeepSeekV4LogitsDump? = nil,
        continuation: AsyncThrowingStream<RunEvent, Error>.Continuation
    ) {
        self.request = request
        self.capabilities = capabilities
        self.knobs = knobs
        self.enforcesProductMemoryPolicy = enforcesProductMemoryPolicy
        self.prefillsFirstBlockInOnePass = prefillsFirstBlockInOnePass
        self.logitsDump = logitsDump
        self.handle = handle
        self.cancellation = cancellation
        self.factory = factory
        self.continuation = continuation
        sentry = DeepSeekV41BudgetSentry(
            declaredBudgetBytes: request.memoryBudgetBytes,
            cancellationCheck: cancellation.check,
            exceeded: { [cancellation] added in cancellation.exceedBudget(peakBytes: added) })
    }

    func run() {
        recordThermal(.unknown, at: 0, phase: phaseName)
        do {
            try execute()
            let teardown = tearDown()
            continuation.yield(.finished(summary(outcome: .finished, teardown: teardown)))
            continuation.finish()
        } catch {
            let overBudget = cancellation.budgetExceededPeak
            let artifactFailure = cancellation.artifactFailure
            let wasCancelled = Self.isCancellation(error) || cancellation.isCancelled
            let teardown = tearDown()
            if let peak = overBudget {
                continuation.finish(
                    throwing: RunError.budgetExceeded(
                        peakBytes: peak, declaredBytes: request.memoryBudgetBytes))
            } else if let artifactFailure {
                continuation.finish(throwing: RunError.artifactNotReady(artifactFailure))
            } else if wasCancelled {
                continuation.yield(.cancelled(summary(outcome: .cancelled, teardown: teardown)))
                continuation.finish()
            } else {
                continuation.finish(throwing: error)
            }
        }
    }

    private func execute() throws {
        try cancellation.check()
        // Release any held App/OpenAI models before preparing a V4.1 run so
        // two models never coexist in process memory.
        ActiveHeldModelStore.releaseAll()
        environment = EnvironmentReport.current(path: request.artifact.root.path)
        let prepared = try factory.prepare(
            request: request, knobs: knobs, cancellation: cancellation, sentry: sentry,
            preparation: notePreparation)
        workload = prepared
        sourceRepository = prepared.sourceRepository
        sourceRevision = prepared.sourceRevision
        if knobs.expertSlabPool, let slots = prepared.expertSlabSlotsPerProjection {
            knobs.expertSlabSlotsPerProjection = slots
        }

        guard prepared.blockCount > 0, prepared.vocabularySize > 0 else {
            throw RunError.artifactNotReady(
                "the admitted V4.1 workload has no blocks or vocabulary")
        }
        guard let cacheBytes = UInt64(exactly: knobs.mlxCacheLimitBytes) else {
            throw RunError.knobOutOfRange(
                name: "mlxCacheLimitBytes", value: "\(knobs.mlxCacheLimitBytes)",
                allowed: "a non-negative UInt64 byte count")
        }
        guard case .tokenIDs(let promptTokenIDs) = request.prompt else {
            throw RunError.promptNotSupported(
                reason: "the V4.1 runner accepts only ids from its verified tokenizer")
        }
        guard promptTokenIDs.allSatisfy({ $0 >= 0 && $0 < prepared.vocabularySize }) else {
            throw RunError.promptNotSupported(
                reason: "the prompt contains an id outside the verified V4.1 vocabulary")
        }
        let positionLimit = promptTokenIDs.count.addingReportingOverflow(
            request.maximumNewTokens - 1)
        guard !positionLimit.overflow,
            positionLimit.partialValue <= prepared.maximumPositionCount
        else {
            throw RunError.promptNotSupported(
                reason: "the prompt and requested response exceed the verified V4.1 "
                    + "position limit")
        }

        // The pool, the cache and the host buffers the run keeps between
        // reads: what a stated run reserves before it pins anything.
        let explicitlyReserved = UInt64Accounting.saturatingSum([
            prepared.expertPoolBudgetBytes, cacheBytes,
            prepared.hostRetainedMemoryRecord?.planned.totalBytes ?? 0,
        ])
        guard !explicitlyReserved.didOverflow else {
            throw RunError.artifactNotReady(
                "the V4.1 expert pool, MLX cache and retained host reservation exceed "
                    + "UInt64.max")
        }
        // The block a position-0 prefill takes: a conversation that keeps its
        // state prefills its first turn and runs every later id one pass each
        // (ADR 0023); one that does not prefills its whole prompt. A restored
        // state prefills nothing, and a refused restore replays from the same
        // block, so the first turn is what the plan prices.
        firstBlockTokenCount = min(
            promptTokenIDs.count, factory.firstTurnTokenCount ?? promptTokenIDs.count)
        // A later turn's block, in the conversation's block shape, is priced
        // before the state is opened: the longest a replay could take, which
        // bounds what a continued turn takes.
        laterBlockTokenCount = DeepSeekV41PromptSchedule.longestLaterBlock(
            promptTokens: promptTokenIDs.count, firstBlockTokens: firstBlockTokenCount,
            laterTurns: factory.laterTurns, laterTurnBlocks: factory.laterTurnBlocks)
        let statedPass = prefillsFirstBlockInOnePass ? firstBlockTokenCount : nil
        let requiredBudget: UInt64
        if enforcesProductMemoryPolicy {
            // The plan takes the longest pass of the block the budget holds.
            let plan = try prepared.productMemoryPlan(
                declaredBudgetBytes: request.memoryBudgetBytes,
                promptTokenCount: promptTokenIDs.count,
                maximumNewTokens: request.maximumNewTokens,
                mlxCacheBytes: cacheBytes,
                pinnedDeterministicBytes: 0,
                firstBlockTokenCount: firstBlockTokenCount,
                prefillPassTokens: statedPass,
                laterBlockTokenCount: laterBlockTokenCount)
            productMemoryPlan = plan
            prefillPassTokens = plan.prefillPassTokens
            requiredBudget = plan.requiredBudgetBytes
        } else {
            // A workload that cannot price its conversation (no census)
            // prefills its block in one pass, as every stated run did before
            // passes existed; one that can takes its pass in `planPinnedTier`.
            prefillPassTokens = firstBlockTokenCount
            let (planned, conversation) = try planPinnedTier(
                workload: prepared, promptTokenCount: promptTokenIDs.count,
                cacheBytes: cacheBytes)
            pinPlan = planned
            // The resident expert parts are priced beside the pinned tier: the
            // plan's `expertHotSetBytes` is their reservation, to the byte.
            let held = (planned?.pinnedBytes ?? 0).addingReportingOverflow(
                planned?.expertHotSetBytes ?? 0)
            let withPins = explicitlyReserved.value.addingReportingOverflow(
                held.overflow ? .max : held.partialValue)
            guard !withPins.overflow, !held.overflow else {
                throw RunError.artifactNotReady(
                    "the V4.1 reservation and pinned tier exceed UInt64.max")
            }
            // A stated run that pins nothing still holds its conversation: the
            // envelope, the state, its replacement and the context transient
            // beside the pool, the cache and the host buffers. Without this a
            // long conversation at a stated budget was held only by the
            // runtime sentry. A run that pins is priced by its pin floor,
            // which carries the same terms.
            requiredBudget =
                planned == nil
                ? max(withPins.partialValue, conversation ?? 0) : withPins.partialValue
        }
        guard requiredBudget <= request.memoryBudgetBytes else {
            throw RunError.budgetBelowMinimum(
                declared: request.memoryBudgetBytes,
                minimum: requiredBudget,
                model: capabilities.model)
        }
        try refuseABudgetTheDeviceCannotGive(requiredBudget: requiredBudget)
        try cancellation.check()

        try prepared.prepareForExecution()
        // The floor this run starts from, after its own reclaim and before it
        // allocates anything. Recorded because a run does not begin in an empty
        // process: this harness verifies 517 GB in-process first, and the App
        // verifies in-process too, so "peak footprint" is only interpretable
        // beside the number it started from.
        entryFootprintBytes = ProcessFootprint.current()?.footprintBytes ?? 0
        diskBytesReadAtEntry = ProcessDiskIO.bytesRead()
        sentry.setFloor(entryFootprintBytes)
        continuation.yield(
            .log(
                "V4.1 entry footprint " + ByteSize.format(entryFootprintBytes)
                    + " before pinning"))
        if let pinPlan,
            !pinPlan.pinnedLayers.isEmpty || pinPlan.pinnedGlobals != nil
                || pinPlan.pinnedBytes > 0 || pinPlan.expertHotSetBytes > 0
        {
            try prepared.installPinnedTier(
                blocks: Set(
                    pinPlan.pinnedLayers.compactMap { decision in
                        guard case .deterministicLayer(let block) = decision.unit else {
                            return nil
                        }
                        return block
                    }),
                outputHead: pinPlan.pinnedGlobals?.unit == .outputHead,
                residentExperts: try Self.residentExperts(of: pinPlan))
            if prepared.residentExpertBytes != pinPlan.expertHotSetBytes {
                throw RunError.pinPlanInvalid(
                    "the plan holds \(pinPlan.expertHotSetBytes) B of routed experts and the "
                        + "artifact reserved \(prepared.residentExpertBytes) B for them")
            }
        }
        // The dense read-ahead, after the pins: a product run holds it when
        // its plan does; a stated run when the envelope it is priced with
        // (the pinned one when it pins a block) can lend it past what a run
        // of that kind has been measured to use. Either way a run that cannot
        // hold it reads each block when it reaches it, and is never refused.
        let pinsABlock = pinPlan?.pinnedLayers.contains { decision in
            if case .deterministicLayer = decision.unit { return true }
            return false
        } ?? false
        let readAhead = prepared.setDenseReadAhead(
            allowed: productMemoryPlan.map { $0.denseReadAheadDepth > 0 } ?? true,
            pinning: pinsABlock)
        denseReadAheadDepth = readAhead.depth
        denseReadAheadBytes = readAhead.bytes
        continuation.yield(
            .log(
                "V4.1 dense read-ahead: \(readAhead.depth) block"
                    + (readAhead.depth > 0
                        ? ", " + ByteSize.format(readAhead.bytes) + " held" : "")))
        // The native pass rides on the same envelope as the read-ahead, after it.
        if let native = prepared.lendNativePass(
            denseReadAheadBytes: readAhead.bytes, pinning: pinsABlock)
        {
            continuation.yield(.log(native))
        }
        // DSpark auto-pinning runs strictly after `lendNativePass` has
        // established `singleCBVerifyLent`, so disabled chain/verify or tight
        // envelopes open 0 draft files and allocate 0 B.
        try prepared.maybePinDSpark()

        // The knobs the run took, with the read-ahead it holds stated in
        // RunKnobs' own two fields: the blocks read ahead and the bytes the
        // term holds, so an App record says whether it ran.
        var effectiveKnobs = knobs.asRunKnobs
        effectiveKnobs.deterministicReadAheadLayers = readAhead.depth
        effectiveKnobs.readAheadReserveBytes = readAhead.bytes

        // The floor is set, so this one folds: it is the first reading the
        // budget is actually measured from, and on a pinning run it is taken
        // after the tier is resident.
        continuation.yield(.telemetry(sample(phase: "execution floor", stage: .preparing)))

        continuation.yield(
            .accepted(
                RunAcceptance(
                    handle: handle, model: capabilities.model,
                    declaredBudgetBytes: request.memoryBudgetBytes,
                    pinPlan: pinPlan, effectiveKnobs: effectiveKnobs,
                    artifactRoot: request.artifact.root.path,
                    startedAt: started)))
        if let pinPlan {
            let head = pinPlan.pinnedGlobals?.unit == .outputHead ? " + output head" : ""
            let parts = pinPlan.residentExperts?.count ?? 0
            let experts = parts > 0
                ? ", routed experts held whole for \(parts) of "
                    + "\(3 * (pinPlan.layerCount ?? 0)) block projections ("
                    + ByteSize.format(pinPlan.expertHotSetBytes) + ")"
                : ""
            continuation.yield(
                .log(
                    "V4.1 memory dial: \(pinPlan.pinnedLayers.count) of "
                        + "\(pinPlan.layerCount ?? 0) blocks\(head) pinned, "
                        + ByteSize.format(pinPlan.pinnedBytes) + " resident\(experts), "
                        + ByteSize.format(pinPlan.projectedBytesPerTokenSaved)
                        + " saved per later pass"))
        }
        continuation.yield(
            .log(
                "V4.1 source \(sourceRepository)@\(sourceRevision); "
                    + "\(prepared.blockCount) blocks; expert pool "
                    + ByteSize.format(prepared.expertPoolBudgetBytes)))
        if prepared.mapsCleanDenseWeights || prepared.usesPerLayerExpertSlab {
            continuation.yield(
                .log(
                    "V4.1 Layer 1+2: clean mmap \(prepared.mapsCleanDenseWeights) "
                        + "(\(ByteSize.format(UInt64(max(0, prepared.mappedDenseBytes)))) mapped), "
                        + "perLayerSlab=\(prepared.perLayerExpertSlabWidth ?? 0), "
                        + "stagingSlots=\(prepared.perLayerStagingSlots) "
                        + "(\(ByteSize.format(prepared.perLayerStagingBytes)), "
                        + "topK=\(prepared.preAttnStageTopK)), "
                        + "F_NOCACHE=\(prepared.expertsBypassFileCache), "
                        + "UBC=\(prepared.expertsUseUBCVictimCache)"))
        }
        if prepared.supportsDSpark {
            continuation.yield(
                .log(
                    "V4.1 DSpark MTP: pinned resident "
                        + ByteSize.format(prepared.dsparkResidentBytes)
                        + " (hybrid SAM minMatch=\(SAMDrafter.defaultHybridMinMatchLength) -> DSpark -> K<=6 verify)"))
        }
        if let plan = productMemoryPlan {
            continuation.yield(
                .log(
                    "V4.1 bounded memory plan: retained state "
                        + ByteSize.format(plan.retainedStateBytes)
                        + ", one-block replacement "
                        + ByteSize.format(plan.replacementBlockStateBytes)
                        + ", retained host buffers "
                        + ByteSize.format(plan.retainedHostBytes)
                        + ", prefill pass beyond the envelope's "
                        + ByteSize.format(plan.prefillPassTransientBytes)
                        + ", headroom " + ByteSize.format(plan.headroomBytes)))
        }
        continuation.yield(
            .log(
                "V4.1 prefill: a \(firstBlockTokenCount)-id first block in "
                    + "\(prefillPasses) pass\(prefillPasses == 1 ? "" : "es") of at most "
                    + "\(prefillPassTokens) ids"
                    + (laterBlockTokenCount > 1
                        ? "; a later turn of up to \(laterBlockTokenCount) ids as one block in "
                            + "passes of at most \(prefillPassTokens)" : "")))
        if let retained = prepared.hostRetainedMemoryRecord {
            continuation.yield(.log("V4.1 " + retained.summaryLine))
        }

        phaseName = "prefill"
        generationStage = .prefill
        let pass = max(1, prefillPassTokens)
        let schedule = try prepared.schedulePrompt(
            tokenIDs: promptTokenIDs, decodePositionLimit: positionLimit.partialValue,
            passTokens: pass)
        let singles = schedule.groups.filter { $0.count == 1 }.count
        let blocks = schedule.groups.filter { $0.count > 1 }.map(\.count)
        let rest =
            "\(singles) one-id pass\(singles == 1 ? "" : "es")"
            + (blocks.isEmpty
                ? "" : " and later-turn blocks of \(blocks.map(String.init).joined(separator: ", ")) ids")
            + " (\(schedule.laterTurns.rawValue))"
        if schedule.path == .replayed {
            continuation.yield(
                .log(
                    "V4.1 replay: \(schedule.block.count)-id first block, then \(rest); "
                        + (schedule.fallbackReason ?? "no session state")))
        } else if case .continued(let reused) = schedule.path {
            continuation.yield(
                .log("V4.1 continued: \(reused) positions restored, then \(rest)"))
        }
        promptPassTotal = schedule.passCount(passTokens: pass)
        promptPassesCompleted = 0
        replay = schedule.path == .replayed
            ? RunReplayProgress(token: schedule.block.count, of: schedule.promptTokens) : nil
        continuation.yield(
            .phase(
                RunPhase(
                    name: phaseName, generationStage: generationStage,
                    fraction: 0, detail: "reading prompt", replay: replay,
                    promptPass: promptPassProgress)))
        phaseBoundary = prepared.phaseMetricsSnapshot
        // Every pass up to the first token is prefill, replayed ids included,
        // as it is for `prefillBytes` and `prefillPhaseMetrics`.
        prepared.countExpertTiles(as: .prefill)
        let prefillStarted = MonotonicClock.now()
        // The prompt's passes: the block, if there is one, and then one pass
        // per remaining id. Only the last pass's step is the run's first token;
        // every earlier one is checked like a decode pass and then dropped.
        var first: DeepSeekV41WorkloadStep?
        // Which prompt id `first` consumed, for the logits dump.
        var firstPromptPosition = schedule.block.count - 1
        if !schedule.block.isEmpty {
            first = try autoreleasepool {
                try prepared.prefill(
                    tokenIDs: schedule.block,
                    decodePositionLimit: positionLimit.partialValue,
                    passTokens: max(1, prefillPassTokens),
                    // The sentry's check, so the model's own per-block seam is
                    // a budget check too and not only a cancellation one.
                    cancellationCheck: sentry.check,
                    onBlockCompleted: observeBlock)
            }
        }
        var consumed = schedule.startPosition
        var earlierWasBlock = !schedule.block.isEmpty
        for group in schedule.groups {
            if let earlier = first {
                try promptPassCompleted(
                    earlier, promptPosition: firstPromptPosition, isBlock: earlierWasBlock)
            }
            if replay != nil {
                replay = RunReplayProgress(
                    token: consumed + group.count, of: schedule.promptTokens)
            }
            continuation.yield(
                .phase(
                    RunPhase(
                        name: phaseName, generationStage: generationStage,
                        fraction: 0, detail: "reading prompt", replay: replay,
                        promptPass: promptPassProgress)))
            first = try autoreleasepool { () throws -> DeepSeekV41WorkloadStep in
                if group.count == 1 {
                    return try prepared.decode(
                        tokenID: group[0],
                        cancellationCheck: sentry.check,
                        onBlockCompleted: observeBlock)
                }
                return try prepared.extend(
                    tokenIDs: group, passTokens: pass,
                    cancellationCheck: sentry.check,
                    onBlockCompleted: observeBlock)
            }
            consumed += group.count
            firstPromptPosition = consumed - 1
            earlierWasBlock = group.count > 1
        }
        replay = nil
        promptPassTotal = 0
        guard let first else {
            throw RunError.artifactNotReady("the V4.1 prompt schedule ran no pass")
        }
        try record(
            first, seconds: MonotonicClock.seconds(since: prefillStarted), prefill: true)
        prepared.countExpertTiles(as: .decode)
        diskBytesReadAtDecodeStart = ProcessDiskIO.bytesRead()

        if !prepared.eosTokenIDs.contains(first.tokenID), request.maximumNewTokens > 1 {
            // Wire lossless SAMDrafter (+ optional DSpark neural drafter on
            // surplus full residency) strictly when full-residency single-CB
            // multi-row verify is active (`0 B` allocated on streamed runs).
            var samDrafter: SAMDrafter? = prepared.supportsSingleCBVerify ? SAMDrafter() : nil
            samDrafter?.extend(contentsOf: promptTokenIDs)
            var samVerifyCycles = 0
            var samVerifyProposed = 0
            var samVerifyKept = 0
            var dsparkVerifyCycles = 0
            var dsparkVerifyProposed = 0
            var dsparkVerifyKept = 0

            while tokenIDs.count < request.maximumNewTokens {
                try cancellation.check()
                let pending = tokenIDs.last!
                let remaining = request.maximumNewTokens - tokenIDs.count
                phaseName = "decode token \(tokenIDs.count + 1)"
                generationStage = .decode
                continuation.yield(
                    .phase(
                        RunPhase(
                            name: phaseName, generationStage: generationStage,
                            fraction: 0, detail: "reading blocks")))
                phaseBoundary = prepared.phaseMetricsSnapshot

                if remaining >= 2, prepared.supportsSingleCBVerify {
                    let maxDrafts = min(DeepSeekV41NativeChain.maxVerifyRows - 1, remaining - 1)
                    let dsparkActive = prepared.supportsDSpark
                    let samMinMatch = dsparkActive
                        ? SAMDrafter.defaultHybridMinMatchLength
                        : SAMDrafter.defaultStandaloneMinMatchLength
                    let passStarted = MonotonicClock.now()
                    var candidates: [Int]?
                    var usedDSpark = false
                    if let sam = samDrafter,
                        let match = sam.draft(
                            after: pending,
                            maxDrafts: maxDrafts,
                            minMatchLength: samMinMatch,
                            minDraftLength: 1),
                        !match.drafts.isEmpty
                    {
                        candidates = [pending] + match.drafts
                    } else if dsparkActive,
                        let drafts = try prepared.draftDSpark(after: pending, maxDrafts: maxDrafts),
                        !drafts.isEmpty
                    {
                        candidates = [pending] + drafts
                        usedDSpark = true
                    }
                    if let candidates,
                        let steps = try autoreleasepool(invoking: {
                            try prepared.verify(
                                candidateTokens: candidates,
                                maxEmit: remaining,
                                eosTokenIDs: prepared.eosTokenIDs,
                                cancellationCheck: sentry.check,
                                onBlockCompleted: observeBlock)
                        })
                    {
                        let elapsed = MonotonicClock.seconds(since: passStarted)
                        let kept = steps.count
                        samDrafter?.extend(contentsOf: candidates.prefix(kept))
                        if usedDSpark {
                            dsparkVerifyCycles += 1
                            dsparkVerifyProposed += candidates.count
                            dsparkVerifyKept += kept
                        } else {
                            samVerifyCycles += 1
                            samVerifyProposed += candidates.count
                            samVerifyKept += kept
                        }
                        let perTokenSeconds = elapsed / Double(max(1, kept))
                        for step in steps {
                            try record(step, seconds: perTokenSeconds, prefill: false)
                        }
                        if prepared.eosTokenIDs.contains(tokenIDs.last!) { break }
                        continue
                    }
                }

                let passStarted = MonotonicClock.now()
                let next = try autoreleasepool {
                    try prepared.decode(
                        tokenID: pending,
                        cancellationCheck: sentry.check,
                        onBlockCompleted: observeBlock)
                }
                samDrafter?.extend(pending)
                try record(
                    next, seconds: MonotonicClock.seconds(since: passStarted),
                    prefill: false)
                if prepared.eosTokenIDs.contains(next.tokenID) { break }
            }
            if samVerifyCycles > 0 {
                let tokPerPass = Double(samVerifyKept) / Double(samVerifyCycles)
                continuation.yield(
                    .log(
                        String(
                            format: "V4.1 SAM verify: %d cycles, %d/%d kept (%.2f tok/pass)",
                            samVerifyCycles, samVerifyKept, samVerifyProposed, tokPerPass)))
            }
            if dsparkVerifyCycles > 0 {
                let tokPerPass = Double(dsparkVerifyKept) / Double(dsparkVerifyCycles)
                continuation.yield(
                    .log(
                        String(
                            format: "V4.1 DSpark verify: %d cycles, %d/%d kept (%.2f tok/pass)",
                            dsparkVerifyCycles, dsparkVerifyKept, dsparkVerifyProposed, tokPerPass)))
            }
        }
        finishReason = tokenIDs.last.map { prepared.eosTokenIDs.contains($0) } == true
            ? "eos" : "length"
        diskBytesReadAtEnd = ProcessDiskIO.bytesRead()
        if let totalNand = ProcessDiskIO.delta(from: diskBytesReadAtEntry, to: diskBytesReadAtEnd) {
            let decodeNand = ProcessDiskIO.delta(
                from: diskBytesReadAtDecodeStart, to: diskBytesReadAtEnd)
            let decodeTokens = max(0, tokenIDs.count - 1)
            let perToken = decodeNand.map {
                decodeTokens > 0 ? " (\($0 / UInt64(decodeTokens)) B/tok)" : ""
            } ?? ""
            let decodePart = decodeNand.map { ", decode \($0) B\(perToken)" } ?? ""
            continuation.yield(
                .log("V4.1 physical NAND read (ri_diskio_bytesread): total \(totalNand) B\(decodePart)"))
        }
        if prepared.perLayerStagingSlots > 0, let sc = prepared.perLayerStagingCounts {
            let pct = sc.misses > 0
                ? String(format: "%.1f%%", 100.0 * Double(sc.covered) / Double(sc.misses))
                : "n/a"
            continuation.yield(
                .log(
                    "V4.1 pre-attn staging: slots=\(prepared.perLayerStagingSlots) "
                        + "(\(ByteSize.format(prepared.perLayerStagingBytes)), "
                        + "topK=\(prepared.preAttnStageTopK)), covered=\(sc.covered)/\(sc.misses) "
                        + "(\(pct)), reads=\(sc.reads), skipped=\(sc.skipped), failed=\(sc.failed)"))
        }

        try cancellation.check()
        try prepared.validateTerminalBinding()
        try cancellation.check()
    }

    /// Ask the device whether it can give this budget, and refuse in a sentence
    /// if it cannot — **before** the first allocation.
    ///
    /// Spec §4.4 asks the runtime to treat the budget as advisory and moving
    /// rather than fixed, and names `os_proc_available_memory()` as the source.
    /// ``ProcessFootprint/availableMemory()`` is that call; it exists only on
    /// the platforms that impose a per-process limit, and it returns what this
    /// process may still allocate before it is at risk — which is exactly the
    /// question a declared budget asks.
    ///
    /// The comparison is against `required + overshoot`, not `required`: the
    /// budget promise this runner makes is "stops rather than crossing, by at
    /// most ``DeepSeekV41ProductMemoryBudget/Policy/budgetOvershootAllowanceBytes``",
    /// and a device that cannot fund the overshoot cannot fund the promise.
    ///
    /// On macOS the call does not exist and this is a no-op: a Mac's answer to
    /// an over-large budget is paging, and phase 3's arms are what say what a
    /// Mac can hold. The iPhone 16 Pro's answer was `SIGKILL`.
    private func refuseABudgetTheDeviceCannotGive(requiredBudget: UInt64) throws {
        guard let available = ProcessFootprint.availableMemory() else { return }
        let allowance = DeepSeekV41ProductMemoryBudget.currentPolicy
            .budgetOvershootAllowanceBytes
        let needed = requiredBudget.addingReportingOverflow(allowance)
        guard needed.overflow || needed.partialValue > available else {
            continuation.yield(
                .log(
                    "V4.1 device memory: " + ByteSize.format(available)
                        + " still available to this process, "
                        + ByteSize.format(needed.partialValue) + " needed"))
            return
        }
        throw RunError.runnerUnavailable(
            capabilities.model,
            reason: "this device says \(ByteSize.format(available)) is still available to "
                + "Minirun and this chat needs \(ByteSize.format(requiredBudget)) plus "
                + "\(ByteSize.format(allowance)) of stated overshoot; close something or "
                + "state a smaller budget, because a run that starts here is killed "
                + "rather than refused")
    }

    /// Turn a stated budget into a residency plan, or refuse it by name.
    ///
    /// The dial's floor is priced from the product plan's own terms, built with
    /// an unbounded declared budget so it prices the run rather than admitting
    /// it. The 2.9 GB product floor is deliberately not part of it: that is the
    /// product scale's policy, and a stated harness declares its own.
    /// The pin plan, and the exact requirement of the run's conversation with
    /// nothing pinned (the product plan's terms without its floor's padding).
    private func planPinnedTier(
        workload: any DeepSeekV41RunWorkload, promptTokenCount: Int, cacheBytes: UInt64
    ) throws -> (PinPlan?, UInt64?) {
        guard let census = workload.deterministicCensus else { return (nil, nil) }
        let planningNewTokens = workload.initialPlanningMaximumNewTokens(
            promptTokenCount: promptTokenCount,
            requestedMaximumNewTokens: request.maximumNewTokens)
        // The pass first, with nothing pinned, so the block's passes are a
        // function of the budget and the block and not of what the dial then
        // pins; the pins take what is left after it.
        prefillPassTokens = try workload.productMemoryPlan(
            declaredBudgetBytes: request.memoryBudgetBytes,
            promptTokenCount: promptTokenCount,
            maximumNewTokens: planningNewTokens,
            mlxCacheBytes: cacheBytes,
            pinnedDeterministicBytes: 0,
            firstBlockTokenCount: firstBlockTokenCount,
            prefillPassTokens: prefillsFirstBlockInOnePass ? firstBlockTokenCount : nil,
            laterBlockTokenCount: laterBlockTokenCount
        ).prefillPassTokens
        let priced = try workload.productMemoryPlan(
            declaredBudgetBytes: .max,
            promptTokenCount: promptTokenCount,
            maximumNewTokens: planningNewTokens,
            mlxCacheBytes: cacheBytes,
            pinnedDeterministicBytes: 0,
            firstBlockTokenCount: firstBlockTokenCount,
            prefillPassTokens: prefillPassTokens,
            laterBlockTokenCount: laterBlockTokenCount)
        let conversation = priced.requiredBudgetBytes - priced.productFloorPaddingBytes
        guard let floor = DeepSeekV41MemoryDialInputs.floor(pricing: priced) else {
            return (nil, conversation)
        }
        guard request.memoryBudgetBytes >= floor.totalBytes else { return (nil, conversation) }
        let limits = GPUResidencyLimits.current()
        let hostAvailable =
            workload.hostAvailableAtPrepareBytes ?? ProcessFootprint.hostAvailableMemory()
        let effectiveCeiling =
            workload.effectiveResidencyCeilingBytes
            ?? DeepSeekV41ProductMemoryBudget.effectiveResidencyCeilingBytes(
                residencyCeilingBytes: limits.residencyCeilingBytes,
                entryFootprintBytes: ProcessFootprint.current()?.footprintBytes ?? 0,
                entryGPUAllocatedBytes: NativeGPUResidencyAccounting.currentGPUAllocatedBytes(),
                hostAvailableBytes: hostAvailable)
        continuation.yield(
            .log(
                "V4.1 GPU residency: recommended working set "
                    + (limits.recommendedWorkingSetBytes.map { ByteSize.format($0) } ?? "unknown")
                    + ", MLX memory limit "
                    + (limits.mlxMemoryLimitBytes.map { ByteSize.format($0) } ?? "unknown")
                    + ", largest buffer "
                    + (limits.maximumBufferBytes.map { ByteSize.format($0) } ?? "unknown")
                    + ", effective ceiling "
                    + (effectiveCeiling.map { ByteSize.format($0) } ?? "none")
                    + ", host available "
                    + (hostAvailable.map { ByteSize.format($0) } ?? "unknown")))
        return (
            try DeepSeekV4MemoryDial.plan(
                budgetBytes: request.memoryBudgetBytes,
                census: census,
                floor: floor,
                maximumNewTokens: request.maximumNewTokens,
                residencyCeilingBytes: effectiveCeiling),
            conversation
        )
    }

    /// The plan's resident expert parts as the artifact takes them: per
    /// block, the projections held whole. Refused by name when a part names a
    /// projection this model has not.
    static func residentExperts(
        of plan: PinPlan
    ) throws -> [Int: Set<DeepSeekV41ExpertProjection>] {
        var result = [Int: Set<DeepSeekV41ExpertProjection>]()
        let projections = DeepSeekV41ExpertProjection.allCases
        for decision in plan.residentExperts ?? [] {
            guard case .routedExperts(let layer, let projection) = decision.unit,
                projections.indices.contains(projection)
            else {
                throw RunError.pinPlanInvalid(
                    "the plan holds a routed-expert unit V4.1 has no projection for")
            }
            result[layer, default: []].insert(projections[projection])
        }
        return result
    }

    /// A prompt pass that is not the last: held to the same completeness check
    /// as a token, sampled, budgeted and given a cancellation boundary, and
    /// then dropped. Nothing about it is a generated token.
    private func promptPassCompleted(
        _ step: DeepSeekV41WorkloadStep, promptPosition: Int, isBlock: Bool
    ) throws {
        try requireComplete(step)
        logitsDump?.recordPromptPass(
            promptPosition: promptPosition, logits: step.logits, tokenID: step.tokenID,
            isBlock: isBlock)
        let telemetry = sample(phase: phaseName)
        recordThermal(
            telemetry.thermalState, at: telemetry.elapsed, phase: telemetry.phase)
        continuation.yield(.telemetry(telemetry))
        enforceBudget(telemetry)
        try cancellation.check()
    }

    private func requireComplete(_ step: DeepSeekV41WorkloadStep) throws {
        guard step.completedBlocks == workload?.blockCount,
            step.tokenID >= 0,
            step.tokenID < (workload?.vocabularySize ?? 0),
            step.logitsCount > 0,
            step.logitsCount == workload?.vocabularySize,
            step.allLogitsFinite
        else {
            throw RunError.artifactNotReady(
                "the V4.1 generation step returned incomplete blocks, token, or logits")
        }
    }

    private func record(
        _ step: DeepSeekV41WorkloadStep, seconds: Double, prefill: Bool
    ) throws {
        guard step.completedBlocks == workload?.blockCount,
            step.tokenID >= 0,
            step.tokenID < (workload?.vocabularySize ?? 0),
            step.logitsCount > 0,
            step.logitsCount == workload?.vocabularySize,
            step.allLogitsFinite
        else {
            throw RunError.artifactNotReady(
                "the V4.1 generation step returned incomplete blocks, token, or logits")
        }
        passSeconds.append(seconds)
        completedTokenBytes = byteAccounting()
        if prefill { prefillBytes = completedTokenBytes }
        recordPhaseSplit(seconds: seconds, prefill: prefill)
        // After every pass: a chained pass keeps no phase accounting, so the
        // split's lines above are not written for it.
        if let chain = workload?.nativeChainRecord { continuation.yield(.log(chain)) }
        tokenIDs.append(step.tokenID)
        lastLogitsProvider = step.logitsProvider
        if let logitsDump {
            logitsDump.record(
                position: tokenIDs.count - 1, logits: step.logits, tokenID: step.tokenID,
                isPrefillToken: prefill)
        }
        continuation.yield(
            .token(
                TokenEvent(
                    index: tokenIDs.count - 1, tokenID: step.tokenID,
                    text: nil, secondsSincePreviousToken: seconds,
                    isPrefillToken: prefill)))
        let telemetry = sample(phase: phaseName)
        recordThermal(
            telemetry.thermalState, at: telemetry.elapsed, phase: telemetry.phase)
        continuation.yield(.telemetry(telemetry))
        enforceBudget(telemetry)
        try cancellation.check()
    }

    private func recordPhaseSplit(seconds: Double, prefill: Bool) {
        guard let earlier = phaseBoundary,
            let current = workload?.phaseMetricsSnapshot,
            let split = current.subtracting(earlier)?.withPassSeconds(seconds),
            split.isAccountingBalanced
        else {
            phaseBoundary = nil
            return
        }
        phaseBoundary = nil
        if prefill {
            prefillPhaseMetrics = split
        } else {
            decodePhaseMetrics.append(split)
        }
        if let summary = split.runPhaseSummary(
            passKind: prefill ? .prefill : .decode,
            passIndex: prefill ? 0 : decodePhaseMetrics.count)
        {
            continuation.yield(.phaseSummary(summary))
        }
        continuation.yield(.log(split.summaryLine))
        // Its own line beside the phase's: a V4 pass measures none of it, and a
        // V4 record has to read exactly as it did before the split existed.
        if let gather = split.expertGatherLine { continuation.yield(.log(gather)) }
        if let pass = workload?.profileRecord?.passes.last {
            continuation.yield(.log(Self.profileLine(pass)))
        }
        if let native = workload?.nativePassRecord { continuation.yield(.log(native)) }
    }

    /// One profiled pass in a line: its seconds, then every phase of at
    /// least 5 ms, largest first.
    static func profileLine(_ pass: DeepSeekV41DecodeProfile.Pass) -> String {
        let phases = pass.phaseSeconds.filter { $0.value >= 0.005 }
            .sorted { $0.value > $1.value }
            .map { String(format: "%@ %.3f", $0.key, $0.value) }
            .joined(separator: ", ")
        var line = String(format: "[v41 profile] %.3f s pass: ", pass.seconds) + phases
        line += String(
            format: "; dense %d preads %.0f MB in %.3f s; %d forced syncs; "
                + "%d budget checks %.3f s",
            pass.densePreads, Double(pass.densePreadBytes) / 1e6, pass.densePreadSeconds,
            pass.forcedSyncs, pass.budgetChecks, pass.budgetCheckSeconds)
        if let reads = pass.reads {
            line += String(
                format: "; readers %.0f reads %.0f MB, pread %.3f s, open %.3f s, "
                    + "queue %.3f s, max in flight %d",
                reads.reads, reads.bytes / 1e6, reads.preadSeconds, reads.headerSeconds,
                reads.queueSeconds, reads.maxInFlight)
        }
        return line
    }

    private func observeBlock(completed: Int, total: Int) {
        guard completed >= 1, total >= 1, completed <= total else {
            cancellation.failArtifact(
                "the V4.1 workload reported an invalid block progress boundary")
            return
        }
        let telemetry = sample(phase: phaseName)
        recordThermal(
            telemetry.thermalState, at: telemetry.elapsed, phase: telemetry.phase)
        continuation.yield(
            .phase(
                RunPhase(
                    name: phaseName, generationStage: generationStage,
                    fraction: Double(completed) / Double(total),
                    detail: "block \(completed)/\(total)", replay: replay,
                    promptPass: promptPassProgress)))
        // The pass in flight ends with its last block, so the next phase
        // names the next pass.
        if completed == total, promptPassTotal > 0 {
            promptPassesCompleted = min(promptPassTotal, promptPassesCompleted + 1)
        }
        continuation.yield(.telemetry(telemetry))
        enforceBudget(telemetry)
    }

    /// Which of the prompt's passes is in flight, while the prompt is read
    /// in; nil once the reply has begun.
    private var promptPassProgress: RunPromptPassProgress? {
        guard promptPassTotal > 0 else { return nil }
        return RunPromptPassProgress(
            pass: min(promptPassTotal, promptPassesCompleted + 1), of: promptPassTotal)
    }

    /// One named preparation step, as a telemetry sample.
    ///
    /// Telemetry and a log line, deliberately **not** a `.phase`: the chat's
    /// phase label belongs to the generation, and what this is for is the
    /// flight recorder. Before it existed the runner's first event of any kind
    /// was `.accepted`, so a process killed while preparing left a trace with a
    /// start line and nothing after it — three times, on the owner's iPhone.
    ///
    /// `folds: false` because the sentry's floor is not set yet. Folding these
    /// readings in would make `absolute` the whole process's footprint before
    /// the floor was taken, and `peak - floor` would then refuse every run at
    /// its first real sample.
    private func notePreparation(_ step: String) {
        let telemetry = sample(phase: step, stage: .preparing, folds: false)
        continuation.yield(
            .log(
                "V4.1 preparing: \(step), footprint "
                    + ByteSize.format(telemetry.footprintBytes)))
        continuation.yield(.telemetry(telemetry))
    }

    private func enforceBudget(_ telemetry: RunTelemetry) {
        if telemetry.peakFootprintBytes > request.memoryBudgetBytes {
            cancellation.exceedBudget(peakBytes: telemetry.peakFootprintBytes)
        }
    }

    /// - Parameter folds: whether this reading joins the run's high-water mark.
    ///   False only for the preparation samples taken before
    ///   ``DeepSeekV41BudgetSentry/setFloor(_:)``; see ``notePreparation(_:)``.
    private func sample(
        phase: String, stage: RunGenerationStage? = nil, folds: Bool = true
    ) -> RunTelemetry {
        let harness = HarnessTelemetry.sample(
            declaredBudgetBytes: request.memoryBudgetBytes)
        let peak: UInt64
        if folds {
            peak = sentry.observe(
                current: harness.footprintBytes, lifetime: harness.peakFootprintBytes)
            cancellation.executionControl.boundaryReclaim.observeFootprint(
                harness.footprintBytes)
        } else {
            peak = sentry.addedBytes
        }
        let elapsed = MonotonicClock.seconds(since: startedTick)
        let prefillSeconds = passSeconds.first
        let decodeSeconds = passSeconds.dropFirst().reduce(0, +)
        let decodeTokens = max(0, tokenIDs.count - 1)
        let observed = byteAccounting()
        let accounting = observed ?? ByteAccounting(totalBytesRead: 0)
        let completed = completedTokenBytes
        let decodeAccounting = completed.flatMap { completed in
            prefillBytes.flatMap { completed.subtracting($0) }
        }
        // A replay names the prompt id it is on in the sample's phase, so a
        // trace read without the phase events still says how far it got.
        let label = replay.map { "\(phase), replay token \($0.token) of \($0.of)" } ?? phase
        return RunTelemetry(
            at: Date(), elapsed: elapsed, phase: label,
            tokensPerSecond: decodeTokens > 0 && decodeSeconds > 0
                ? Double(decodeTokens) / decodeSeconds : nil,
            generationStage: stage ?? generationStage,
            bytes: accounting,
            bytesPerSecond: observed != nil && elapsed > 0
                ? Double(accounting.totalBytesRead) / elapsed : nil,
            completedTokenBytes: completed,
            prefillBytes: prefillBytes,
            bytesPerToken: decodeTokens > 0
                ? decodeAccounting.map { $0.totalBytesRead / UInt64(decodeTokens) } : nil,
            prefillSeconds: prefillSeconds,
            decodeSeconds: decodeSeconds,
            decodeTokensCompleted: decodeTokens,
            byteAccountingReported: observed != nil,
            declaredBudgetBytes: request.memoryBudgetBytes,
            footprintBytes: harness.footprintBytes,
            peakFootprintBytes: peak,
            // The basis declaration. `peak` is already `absolute - floor`,
            // which is what `enforceBudget` compares, so a reader that does not
            // also know the floor cannot put `footprintBytes` beside it without
            // comparing two different measurements. Publishing the floor is
            // what makes the pair readable; it changes nothing about what is
            // enforced. Zero means the platform gave no entry sample, and
            // `RunTelemetry` stores that as "no declaration".
            entryFootprintBytes: sentry.floor,
            residentBytes: harness.residentBytes,
            compressedBytes: harness.compressedBytes,
            availableBytes: harness.availableBytes,
            mlxActiveBytes: UInt64(max(0, MLX.Memory.activeMemory)),
            mlxCacheBytes: UInt64(max(0, MLX.Memory.cacheMemory)),
            mlxPeakBytes: UInt64(max(0, MLX.Memory.peakMemory)),
            thermalState: ThermalStateName(name: harness.thermalState),
            lowPowerMode: harness.lowPowerModeEnabled,
            batteryLevel: nil,
            // The cadence, per sample rather than only in the terminal
            // summary's prose. A phone that is killed never reaches a terminal
            // summary, and the flight recorder's last written line is then the
            // only evidence of whether the budget was being watched at all.
            instrumentation: RunInstrumentationTelemetry(
                budgetSentry: RunBudgetSentryTelemetry(
                    checks: sentry.samples,
                    worstOvershootBytes: sentry.worstOvershoot,
                    allowanceBytes: DeepSeekV41ProductMemoryBudget.currentPolicy
                        .budgetOvershootAllowanceBytes)))
    }

    @discardableResult
    private func tearDown() -> TeardownRecord {
        if let teardownRecord { return teardownRecord }
        if terminalLogitsDigest == nil, let provider = lastLogitsProvider {
            let values = provider()
            terminalLogitsDigest = values.isEmpty ? nil : Self.logitsDigest(values)
        }
        lastLogitsProvider = nil
        var record = TeardownRecord()
        record.workloadWasPrepared = workload != nil
        terminalReadAccounting = workload?.readAccountingSnapshot
        terminalPinnedBytes = workload?.pinnedResidentBytes ?? 0
        terminalPinnedBlocks = workload?.pinnedBlockCount ?? 0
        terminalPinsHead = workload?.pinsOutputHead ?? false
        workload?.shutdown()
        record.workloadReleased = true
        cancellation.payloadFlow.finish()

        if let scope = request.artifact.scope {
            record.scopeWasHeld = true
            scope.release()
            record.scopeReleased = scope.isReleased
        }
        Self.reclaimTransientMemory()
        record.mlxCacheBytesAfterClear = UInt64(max(0, MLX.Memory.cacheMemory))
        teardownRecord = record
        return record
    }

    private func summary(outcome: Outcome, teardown: TeardownRecord) -> RunSummary {
        let telemetry = sample(phase: outcome.rawValue, stage: .terminal)
        let wall = MonotonicClock.seconds(since: startedTick)
        let prefillSeconds = passSeconds.first
        let decodeSeconds = passSeconds.dropFirst().reduce(0, +)
        let decodeTokens = max(0, tokenIDs.count - 1)
        let rate = decodeTokens > 0 && decodeSeconds > 0
            ? Double(decodeTokens) / decodeSeconds : nil
        let digest = terminalLogitsDigest
        let publication = request.artifact.runtimeAuthority?.evidence.repository
        let tileReads = workload?.expertTileReads ?? 0
        let tileHits = workload?.expertTileHits ?? 0
        let prefillTiles = workload?.expertTileCounts(.prefill) ?? DeepSeekV41ExpertTileCounts()
        let decodeTiles = workload?.expertTileCounts(.decode) ?? DeepSeekV41ExpertTileCounts()
        let residentBytes = workload?.residentExpertBytes ?? 0
        let residentTiles = workload?.residentExpertTileCounts ?? DeepSeekV41ExpertTileCounts()
        // What the run claimed from the environment, for an arm that allowed
        // it; nil in every product run.
        var instrumentRecord = workload?.instrumentRecord
        if let directory = logitsDump?.directory {
            var record = instrumentRecord ?? DeepSeekV41InstrumentRecord()
            record.logitsDump = directory.path
            instrumentRecord = record
        }
        var configurationStrings = knobs.asStrings
        if let workload {
            if workload.usesPerLayerExpertSlab, let width = workload.perLayerExpertSlabWidth {
                configurationStrings["expertPool"] = "per-layer-slru"
                configurationStrings["perLayerExpertSlabWidth"] = "\(width)"
                configurationStrings["perLayerStagingSlots"] = "\(workload.perLayerStagingSlots)"
                configurationStrings["preAttnStageTopK"] = "\(workload.preAttnStageTopK)"
                configurationStrings["expertsBypassFileCache"] = "\(workload.expertsBypassFileCache)"
                configurationStrings["expertsUseUBCVictimCache"] =
                    "\(workload.expertsUseUBCVictimCache)"
            }
            if workload.mapsCleanDenseWeights {
                configurationStrings["mapsCleanDenseWeights"] = "true"
                configurationStrings["mappedDenseBytes"] = "\(workload.mappedDenseBytes)"
            }
        }
        let endDiskBytes = diskBytesReadAtEnd ?? ProcessDiskIO.bytesRead()
        let nandReadBytesTotal = ProcessDiskIO.delta(from: diskBytesReadAtEntry, to: endDiskBytes)
        let nandReadBytesDecode = ProcessDiskIO.delta(
            from: diskBytesReadAtDecodeStart, to: endDiskBytes)
        let stagingSlots = workload?.perLayerStagingSlots ?? 0
        let stagingBytes = workload?.perLayerStagingBytes ?? 0
        let stagingCounts = stagingSlots > 0 ? workload?.perLayerStagingCounts : nil
        let payload = Payload(
            runner: "deepseek-v41-decode",
            handle: handle.rawValue.uuidString,
            revision: BuildInfo.gitRevision,
            outcome: outcome.rawValue,
            environment: environment
                ?? EnvironmentReport.current(path: request.artifact.root.path),
            artifactRoot: request.artifact.root.path,
            publicationRepository: publication?.repoID ?? "",
            publicationRevision: publication?.revision ?? "",
            sourceRepository: sourceRepository,
            sourceRevision: sourceRevision,
            inferenceRepository: DeepSeekV41UpstreamInference.repository,
            inferenceRevision: DeepSeekV41UpstreamInference.revision,
            promptTokenIDs: {
                if case .tokenIDs(let ids) = request.prompt { return ids }
                return []
            }(),
            requestedNewTokens: request.maximumNewTokens,
            generatedTokenIDs: tokenIDs,
            logitsSHA256: digest,
            wallSeconds: wall,
            prefillSeconds: prefillSeconds,
            decodeSeconds: decodeSeconds,
            decodeTokensCompleted: decodeTokens,
            passSeconds: passSeconds,
            prefillPhaseMetrics: prefillPhaseMetrics,
            decodePhaseMetrics: decodePhaseMetrics,
            tokensPerSecond: rate,
            byteAccountingReported: telemetry.reportsByteAccounting,
            declaredBudgetBytes: request.memoryBudgetBytes,
            peakFootprintBytes: telemetry.peakFootprintBytes,
            budgetRespected: telemetry.budgetRespected,
            telemetry: telemetry,
            thermalTrail: thermalTrail,
            configuration: configurationStrings,
            productMemoryPlan: productMemoryPlan,
            pinPlan: pinPlan,
            firstBlockTokens: firstBlockTokenCount > 0 ? firstBlockTokenCount : nil,
            prefillPassTokens: prefillPassTokens > 0 ? prefillPassTokens : nil,
            prefillPasses: prefillPassTokens > 0 ? prefillPasses : nil,
            laterBlockTokens: laterBlockTokenCount > 1 ? laterBlockTokenCount : nil,
            entryFootprintBytes: entryFootprintBytes,
            absolutePeakFootprintBytes: sentry.absolute,
            pinnedResidentBytes: terminalPinnedBytes,
            pinnedBlockCount: terminalPinnedBlocks,
            pinnedOutputHead: terminalPinsHead,
            expertTileReads: tileReads,
            expertTileHits: tileHits,
            prefillExpertTileReads: prefillTiles.reads,
            prefillExpertTileHits: prefillTiles.hits,
            decodeExpertTileReads: decodeTiles.reads,
            decodeExpertTileHits: decodeTiles.hits,
            residentExpertBytes: residentBytes > 0 ? residentBytes : nil,
            residentExpertTileReads: residentBytes > 0 ? residentTiles.reads : nil,
            residentExpertTileHits: residentBytes > 0 ? residentTiles.hits : nil,
            teardown: teardown,
            session: workload?.sessionRecord,
            hostRetainedMemory: workload?.hostRetainedMemoryRecord,
            profile: workload?.profileRecord,
            instruments: instrumentRecord,
            denseReadAheadDepth: denseReadAheadDepth,
            denseReadAheadBytes: denseReadAheadBytes,
            nandReadBytesTotal: nandReadBytesTotal,
            nandReadBytesDecode: nandReadBytesDecode,
            stagingSlots: stagingSlots > 0 ? stagingSlots : nil,
            stagingBytes: stagingSlots > 0 ? stagingBytes : nil,
            stagingReads: stagingCounts?.reads,
            stagingCovered: stagingCounts?.covered,
            stagingMisses: stagingCounts?.misses,
            stagingSkipped: stagingCounts?.skipped,
            stagingFailed: stagingCounts?.failed,
            referenceComparison: DeepSeekV41ReferenceCoverage(
                promptTokenCount: {
                    if case .tokenIDs(let ids) = request.prompt { return ids.count }
                    return 0
                }(),
                generatedTokenCount: tokenIDs.count))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]

        let headline: String
        switch outcome {
        case .finished:
            headline = String(
                format: "%d V4.1 token%@ in %.1f s, peak %@",
                tokenIDs.count, tokenIDs.count == 1 ? "" : "s", wall,
                ByteSize.format(telemetry.peakFootprintBytes))
        case .cancelled:
            headline = String(
                format: "V4.1 stopped after %d of %d token%@, %.1f s, peak %@",
                tokenIDs.count, request.maximumNewTokens,
                request.maximumNewTokens == 1 ? "" : "s", wall,
                ByteSize.format(telemetry.peakFootprintBytes))
        }
        var lines = [
            "source \(sourceRepository)@\(sourceRevision)",
            "inference \(DeepSeekV41UpstreamInference.repository)@"
                + DeepSeekV41UpstreamInference.revision,
            "thermal " + thermalTrail.map(\.state.rawValue).joined(separator: " -> "),
            "teardown: workload released before terminal event",
        ]
        if telemetry.reportsByteAccounting {
            lines.insert(
                "payload read \(ByteSize.format(telemetry.bytes.totalBytesRead)); "
                    + "deterministic \(ByteSize.format(telemetry.bytes.deterministicBytesRead ?? 0)); "
                    + "expert \(ByteSize.format(telemetry.bytes.expertBytesRead ?? 0))",
                at: 1)
        }
        lines.insert(
            "expert tiles: \(tileReads) read, \(tileHits) served resident; prefill "
                + "\(prefillTiles.reads) read, \(prefillTiles.hits) resident; decode "
                + "\(decodeTiles.reads) read, \(decodeTiles.hits) resident"
                + (residentBytes > 0
                    ? "; held whole (\(ByteSize.format(residentBytes))) "
                        + "\(residentTiles.reads) read, \(residentTiles.hits) resident" : ""),
            at: 1)
        if let retained = workload?.hostRetainedMemoryRecord {
            lines.insert(retained.summaryLine, at: 1)
        }
        if let line = workload?.expertPoolHostBufferLine { lines.insert(line, at: 1) }
        lines.insert(
            "entry footprint " + ByteSize.format(entryFootprintBytes)
                + "; this run added " + ByteSize.format(telemetry.peakFootprintBytes)
                + "; process peak " + ByteSize.format(sentry.absolute),
            at: 1)
        // The cadence, beside the peak. "The runner stops rather than crossing
        // this budget" is a claim about how often it looked, and a record that
        // states a peak without stating the sample count is a record that
        // cannot distinguish a run that stayed inside its ceiling from a run
        // nobody measured.
        lines.insert(
            "budget checked \(sentry.samples) times; worst overshoot "
                + ByteSize.format(sentry.worstOvershoot) + " of an allowed "
                + ByteSize.format(
                    DeepSeekV41ProductMemoryBudget.currentPolicy
                        .budgetOvershootAllowanceBytes),
            at: 2)
        if terminalPinnedBlocks > 0 {
            lines.insert(
                "pinned \(terminalPinnedBlocks) blocks"
                    + (terminalPinsHead ? " + output head" : "") + ", "
                    + ByteSize.format(terminalPinnedBytes) + " resident",
                at: 1)
        }
        if let last = decodePhaseMetrics.last ?? prefillPhaseMetrics {
            lines.insert(last.summaryLine, at: 1)
            if let gather = last.expertGatherLine { lines.insert(gather, at: 1) }
        }
        if let nandTotal = nandReadBytesTotal {
            let decodePart = nandReadBytesDecode.map {
                let perTok = decodeTokens > 0 ? " (\($0 / UInt64(decodeTokens)) B/tok)" : ""
                return ", decode \($0) B\(perTok)"
            } ?? ""
            lines.insert("physical NAND read: total \(nandTotal) B\(decodePart)", at: 1)
        }
        if stagingSlots > 0, let sc = stagingCounts {
            lines.insert(
                "pre-attn staging: slots \(stagingSlots) (\(ByteSize.format(stagingBytes))), "
                    + "covered \(sc.covered)/\(sc.misses), reads \(sc.reads), "
                    + "skipped \(sc.skipped), failed \(sc.failed)",
                at: 1)
        }
        if let digest { lines.insert("logits sha256 \(digest)", at: 1) }
        if let instrumentRecord { lines.insert(instrumentRecord.summaryLine, at: 1) }

        return RunSummary(
            handle: handle, model: capabilities.model,
            tokenIDs: tokenIDs, text: nil,
            wallSeconds: wall, tokensPerSecond: rate,
            finalTelemetry: telemetry,
            peakFootprintBytes: telemetry.peakFootprintBytes,
            budgetRespected: telemetry.budgetRespected,
            thermalTrail: thermalTrail,
            logitsDigest: tokenIDs.indices.last.flatMap { index in
                digest.map { RunLogitsDigest(tokenIndex: index, hex: $0) }
            },
            resultJSON: try? encoder.encode(payload),
            resultJSONFilename: "deepseek-v41-decode-run.json",
            headline: headline, lines: lines,
            gitRevision: BuildInfo.gitRevision,
            finishReason: outcome == .finished ? finishReason : nil)
    }

    private func byteAccounting() -> ByteAccounting? {
        guard let snapshot = terminalReadAccounting ?? workload?.readAccountingSnapshot,
            snapshot.isBalanced
        else { return nil }
        return ByteAccounting(
            totalBytesRead: snapshot.totalBytesRead,
            deterministicBytesRead: snapshot.deterministicBytesRead,
            expertBytesRead: snapshot.expertBytesRead)
    }

    private func recordThermal(
        _ state: ThermalStateName, at seconds: Double, phase: String
    ) {
        let resolved = state == .unknown
            ? ThermalStateName(name: ThermalState.currentName) : state
        guard thermalTrail.last?.state != resolved else { return }
        thermalTrail.append(
            ThermalTransition(state: resolved, atSeconds: seconds, phase: phase))
    }

    /// SHA-256 over the float32 bit patterns, little-endian, in vocabulary
    /// order — the same packing V4's digest uses, deliberately, so the two
    /// gates' digests are the same kind of string.
    static func logitsDigest(_ logits: [Float]) -> String {
        SHA256.hexString(SHA256.hash(DeepSeekV4LogitsDump.rawBytes(logits)))
    }

    private static func isCancellation(_ error: Error) -> Bool {
        if error is CancellationError { return true }
        return (error as? RunError) == .cancelled
    }

    private static func reclaimTransientMemory() {
        MLX.Memory.clearCache()
        _ = malloc_zone_pressure_relief(nil, 0)
    }

    private struct Payload: Codable {
        let runner: String
        let handle: String
        let revision: String
        let outcome: String
        let environment: EnvironmentReport
        let artifactRoot: String
        let publicationRepository: String
        let publicationRevision: String
        let sourceRepository: String
        let sourceRevision: String
        /// The upstream inference code this run's arithmetic implements. Not
        /// the same revision as the weights' source: DeepSeek can change
        /// `inference/model.py` without touching a weight (ADR 0022).
        let inferenceRepository: String
        let inferenceRevision: String
        let promptTokenIDs: [Int]
        let requestedNewTokens: Int
        let generatedTokenIDs: [Int]
        let logitsSHA256: String?
        let wallSeconds: Double
        let prefillSeconds: Double?
        let decodeSeconds: Double
        let decodeTokensCompleted: Int
        let passSeconds: [Double]
        let prefillPhaseMetrics: DeepSeekV4PhaseMetrics?
        let decodePhaseMetrics: [DeepSeekV4PhaseMetrics]
        let tokensPerSecond: Double?
        let byteAccountingReported: Bool
        let declaredBudgetBytes: UInt64
        let peakFootprintBytes: UInt64
        let budgetRespected: Bool
        let telemetry: RunTelemetry
        let thermalTrail: [ThermalTransition]
        let configuration: [String: String]
        let productMemoryPlan: DeepSeekV41ProductMemoryPlan?
        let pinPlan: PinPlan?
        /// The block a position-0 prefill was planned for (the first turn, or
        /// the whole prompt), the longest pass the plan took for it, and how
        /// many passes that is. A run that continued a restored state
        /// prefilled none of them. Absent in a record from before 2026-12-05.
        let firstBlockTokens: Int?
        let prefillPassTokens: Int?
        let prefillPasses: Int?
        /// The longest later turn the plan priced as one block at its offset
        /// (``DeepSeekV41LaterTurnShape/block``), in passes of
        /// `prefillPassTokens`; absent when later ids go one pass each. The
        /// session record says which shape ran and which blocks it took.
        let laterBlockTokens: Int?
        /// The process footprint when this run began, after its own reclaim.
        /// A peak is only interpretable against it.
        let entryFootprintBytes: UInt64
        /// The whole process's high-water mark, floor included. `peakFootprint`
        /// above is this minus the floor, which is what the budget bounds.
        let absolutePeakFootprintBytes: UInt64
        let pinnedResidentBytes: UInt64
        let pinnedBlockCount: Int
        let pinnedOutputHead: Bool
        /// What the pool actually did, beside what the dial planned: a tile
        /// read is a tile that crossed the link and a hit is one that did not.
        let expertTileReads: Int
        let expertTileHits: Int
        /// The two above split at the first token: every pass before it,
        /// replayed ids included, is prefill. Each pair sums to its total.
        let prefillExpertTileReads: Int
        let prefillExpertTileHits: Int
        let decodeExpertTileReads: Int
        let decodeExpertTileHits: Int
        /// What the whole-projection expert pools reserved, and their own
        /// share of the reads and hits above. Absent when the plan held no
        /// routed expert whole.
        let residentExpertBytes: UInt64?
        let residentExpertTileReads: Int?
        let residentExpertTileHits: Int?
        let teardown: TeardownRecord
        /// Present only for a run given ``DeepSeekV41SessionOptions``: which
        /// path the prompt took, why a full prefill was chosen, and what was
        /// written at release.
        let session: DeepSeekV41SessionRecord?
        /// The host buffers the run kept between reads: the caps its plan
        /// priced, the most each pool held, and what they held at release.
        /// Absent for a workload without an artifact.
        let hostRetainedMemory: DeepSeekV41HostRetainedMemoryRecord?
        /// Where each pass's wall time went, when `MINIRUN_V41_PROFILE` asked
        /// (``DeepSeekV41DecodeProfile``): the prefill passes first, then one
        /// a decode pass. Absent in an unprofiled run.
        let profile: DeepSeekV41DecodeProfile.Record?
        /// The instruments the run claimed from the environment
        /// (``DeepSeekV41Instruments``): absent in every product run, and in
        /// any run that claimed none.
        let instruments: DeepSeekV41InstrumentRecord?
        /// Streamed blocks whose dense tensors were read while the block before
        /// computed (1) or none (0), and the bytes the term held
        /// (``DeepSeekV41ProductMemoryPlan/denseReadAheadBytes``). Absent in a
        /// record written before 2026-12-05.
        let denseReadAheadDepth: Int
        let denseReadAheadBytes: UInt64
        /// Physical NAND read bytes from `proc_pid_rusage(RUSAGE_INFO_V4)->ri_diskio_bytesread`
        /// across the run and during decode only; absent when unavailable.
        let nandReadBytesTotal: UInt64?
        let nandReadBytesDecode: UInt64?
        /// Pre-attention speculative staging reservation and counters; absent
        /// when staging is inactive (`stagingSlots == 0`).
        let stagingSlots: Int?
        let stagingBytes: UInt64?
        let stagingReads: Int?
        let stagingCovered: Int?
        let stagingMisses: Int?
        let stagingSkipped: Int?
        let stagingFailed: Int?
        /// How far this run went against how far this build has been compared
        /// with DeepSeek's reference.
        let referenceComparison: DeepSeekV41ReferenceCoverage
    }
}

/// The range of positions this build's runner has been held to DeepSeek's
/// own code in, and whether a run went past it. A fact for the record; no run
/// is refused or shortened for it.
struct DeepSeekV41ReferenceCoverage: Codable, Sendable, Equatable {
    /// ``DeepSeekV41UpstreamInference/referenceComparedThroughPosition``.
    let comparedThroughPosition: Int
    /// The position of the last pass that ran: a prompt of `p` ids and `n`
    /// generated ids reach `p + n - 2`, because the last id is never fed back.
    /// `-1` for a run that completed no pass.
    let highestPositionReached: Int
    let beyondComparedRange: Bool

    init(promptTokenCount: Int, generatedTokenCount: Int) {
        comparedThroughPosition = DeepSeekV41UpstreamInference.referenceComparedThroughPosition
        highestPositionReached =
            generatedTokenCount > 0 ? promptTokenCount + generatedTokenCount - 2 : -1
        beyondComparedRange = highestPositionReached > comparedThroughPosition
    }
}

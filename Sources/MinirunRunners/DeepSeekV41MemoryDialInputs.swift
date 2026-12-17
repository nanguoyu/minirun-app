import Foundation
import MLXBridge
import MinirunKit
import ModelAdapters
import StorageCore

/// The two operands the memory dial needs — a census and a floor — for V4.1.
///
/// The **rules** are not forked. `DeepSeekV4MemoryDial` is pure arithmetic over
/// a two-column census: rank by bytes saved per resident byte, break ties by
/// block order, skip a unit the budget cannot afford instead of stopping, refuse
/// a budget below the floor by name, clamp nothing. Those rules are about a
/// storage-native decode and not about V4, and V4.1's census has the same two
/// columns for the same reason V4's does — a pinned block holds the *loaded*
/// `BlockFP8Weights` form, whose expanded scale grid is larger than the stored
/// tile's, so resident and saved are different numbers and a census that derived
/// both from one array would be wrong in whichever direction it chose.
///
/// What is V4.1's own is the arithmetic of the columns:
///
/// | rung | resident | read per token | saved per resident byte |
/// | --- | --- | --- | --- |
/// | a dense block | ~176 MB | ~170 MB | ~0.969 |
/// | blocks 1 and 14 | ~338 / ~355 MB | 328 / 344 MB | ~0.969 |
/// | output head | 1.324 GB | 1.324 GB | 1.000 |
/// | one projection of one block's routed experts | 2.406 GB | 37.6 MB | 0.0156 |
/// | embedding table | 1.324 GB | 10,240 B | 0.0000077 |
///
/// so the ladder is forty blocks, then the head, then the hundred and twenty
/// routed-expert parts up to what the device's GPU keeps resident
/// (`docs/design/expert-residency.md`), and the embedding table is censused and
/// never ranked — the same verdict V4 and K3 reached from the same column.
public enum DeepSeekV41MemoryDialInputs {

    /// Held back from the pin budget on top of every named term, exactly as
    /// V4's is and for the same reason: the census is a manifest-derived upper
    /// bound on tensor bytes and does not account for what MLX's allocator adds
    /// around each resident array. 256 MiB over an 8.8 GB tier is ~3%.
    public static let statedPinMarginBytes: UInt64 = DeepSeekV4MemoryDialInputs
        .statedPinMarginBytes

    /// The transient envelope of a run that **pins**, which is the only kind of
    /// run this ladder is ever consulted about.
    ///
    /// `DeepSeekV41ProductMemoryBudget.transientExecutionBytes` is 3.2 GB, and
    /// it is correct for what it measures: the floor arm, which pins nothing and
    /// streams every block. A ladder priced with it is under-priced at **every
    /// rung**, because a snap point is the floor plus a prefix and therefore
    /// spends its budget exactly — so a floor that is short by any amount at all
    /// produces a preset the run is stopped by. It did, twice, at the two
    /// budgets `docs/experiments/2026-09-11-v41-app-dial.md` records: a
    /// 12,868,502,464 B budget peaked at 12,875,485,504 B and a 13,002,720,192 B
    /// budget peaked at 13,025,776,064 B, both after pinning all forty blocks
    /// and the head, both refused by their own budget. The overshoot **grew**
    /// with the budget, which is what says it is not a margin.
    ///
    /// **Measured, from the arm that passed.** Phase 3's stated arm ran the same
    /// residency inside 15 GB and added 14,561,888,000 B. Subtract what that run
    /// held and the terms this plan names — 8,729,882,048 B of resident weights,
    /// the 125,337,600 B pool, the 536,870,912 B saturated cache and 7,976,448 B
    /// of bounded state — and its transient was **5,161,820,992 B**, 1.78× the
    /// floor arm's 2,897,876,864 B. Pinning does not only move bytes from the
    /// drive into residency; the matmuls those resident weights feed have
    /// intermediates of their own, and MLX's allocator keeps more around them.
    ///
    /// 5.2 GB rounds above that observation exactly as the product floor's
    /// 3.2 GB rounds above its own. It is used **only by the ladder**: the
    /// product floor is a claim about a run that pins nothing, 3.41 GB, whose
    /// envelope phase 3 measured and which this does not touch.
    ///
    /// Since the iPhone-dial work the number lives on the **platform policy**
    /// rather than here, because a ladder is a claim about this platform's run
    /// and a floor priced with another platform's terms offers rungs this
    /// device cannot hold. The Mac's value did not change; the iPhone states
    /// the same one and says why (``DeepSeekV41ProductMemoryBudget/iOSProductPolicy``).
    public static var pinnedTransientExecutionBytes: UInt64 {
        DeepSeekV41ProductMemoryBudget.currentPolicy.pinnedTransientExecutionBytes
    }

    /// A **lower bound** on the smallest budget at which this platform's ladder
    /// can pin anything at all, priced from the policy and the dial's own
    /// stated terms — the pinned envelope at one block (its base plus one
    /// block's ``DeepSeekV41ProductMemoryBudget/Policy/pinnedTransientBytesPerBlock``),
    /// the saturated MLX cache a stated run is allowed, and the pin margin.
    ///
    /// It is a lower bound and is documented as one: a real floor also carries
    /// the routed-expert pool and the bounded state, both of which are read
    /// from a published census this function has not been given. That makes it
    /// exactly the right shape for the one question it is asked — *can a stated
    /// budget buy a rung on this device at all?* — because below it the answer
    /// is no for certain, and above it the run's own plan still decides.
    public static func smallestPinningBudgetBytes(
        policy: DeepSeekV41ProductMemoryBudget.Policy = DeepSeekV41ProductMemoryBudget
            .currentPolicy
    ) -> UInt64 {
        let sum = UInt64Accounting.saturatingSum([
            policy.pinnedTransientBytes(pinnedBlocks: 1),
            DeepSeekV41EffectiveKnobs.maximumDefaultMLXCacheBytes,
            statedPinMarginBytes,
        ])
        return sum.didOverflow ? .max : sum.value
    }

    /// The floor in the three terms ``WorkingSetFloor`` names, from a product
    /// plan priced with an unbounded declared budget.
    ///
    /// The transient execution envelope takes the "widest resident layer" slot
    /// for the same reason it does in V4: it is the same quantity — the widest
    /// moment the run has evidence for — and it was measured rather than
    /// derived. The 3.41 GB product floor is deliberately absent; that is the
    /// product scale's policy, and a stated run declares its own.
    ///
    /// It is ``pinnedTransientExecutionBytes`` and not the plan's own, because a
    /// floor that is consulted to decide what to *pin* has to price a run that
    /// pins. The plan's term describes the floor arm, and using it produced two
    /// recorded chats that pinned everything the dial promised and were then
    /// stopped by the budget the dial had chosen.
    ///
    /// The floor carries the policy's per-block term
    /// (``WorkingSetFloor/transientBytesPerPinnedLayer``): the envelope here is
    /// the base, a run with nothing pinned, and the dial charges each block
    /// it holds the term beside its residency.
    public static func floor(
        pricing plan: DeepSeekV41ProductMemoryPlan,
        policy: DeepSeekV41ProductMemoryBudget.Policy = DeepSeekV41ProductMemoryBudget
            .currentPolicy
    ) -> WorkingSetFloor? {
        // The retained host buffers are part of the reserve: a run at any rung
        // keeps them for its whole life, beside the state and the cache. So is
        // the pass's context transient, which grows with the conversation,
        // and what a first block's prefill pass holds beyond the envelope's.
        let reserve = UInt64Accounting.saturatingSum([
            plan.retainedStateBytes, plan.replacementBlockStateBytes,
            plan.contextTransientBytes, plan.prefillPassTransientBytes,
            plan.mlxCacheBytes, plan.retainedHostBytes, statedPinMarginBytes,
        ])
        guard !reserve.didOverflow else { return nil }
        return WorkingSetFloor(
            widestResidentLayerBytes: max(
                plan.transientExecutionBytes, policy.pinnedTransientExecutionBytes),
            expertPoolBytes: plan.expertPoolBytes,
            workingReserveBytes: reserve.value,
            transientBytesPerPinnedLayer: policy.pinnedTransientBytesPerBlock)
    }

    /// Everything a screen needs to draw V4.1's ladder for an artifact that is
    /// on disk and not running.
    ///
    /// The **same type** V4's inputs publish, and declared as an alias rather
    /// than as a second struct with the same three fields. The dial's operands
    /// are a census, a floor and a pool size; the census is already
    /// ``DeepSeekV4MemoryDial/Census`` here because the rules are shared, so a
    /// parallel struct would have added a conversion between two spellings of
    /// one thing and a second place for them to drift. The screens hold one
    /// field, and it is honest for both models.
    public typealias ArtifactProfile = DeepSeekV4MemoryDialInputs.ArtifactProfile

    /// The smallest budget that pins every dense block and the output head.
    ///
    /// Stated as a function rather than a constant because it is arithmetic over
    /// a census, and a census is a property of a published artifact: a revision
    /// that widened a block would move this number, and a constant would not
    /// notice.
    public static func budgetThatPinsEverything(
        census: DeepSeekV4MemoryDial.Census, floor: WorkingSetFloor
    ) -> UInt64 {
        let blocks = UInt64Accounting.saturatingSum(census.layerChargedResidentBytes)
        // Each block's transient where the floor states one (V4.1 on iOS).
        guard let pricedFloor = floor.pricedForPinnedLayers(census.layerResidentBytes.count)
        else { return .max }
        let sum = UInt64Accounting.saturatingSum([
            pricedFloor.totalBytes, blocks.value, census.globals.headResidentBytes,
        ])
        return sum.didOverflow ? .max : sum.value
    }

    // MARK: - The ladder, before anything is opened

    /// Read the census and price the floor for a verified V4.1 artifact.
    ///
    /// ``DeepSeekV4MemoryDialInputs/inspect(_:)`` for V4.1, and it exists for
    /// the same reason: the memory dial has to draw a ladder *before* the run
    /// that would consume it, so the operand cannot come from an opened
    /// workload. Without it the app had no ladder for V4.1 at all — every preset
    /// collapsed onto the 3.4 GB floor and a Mac chat streamed all forty blocks
    /// every token while 30 GB sat unused.
    ///
    /// **No payload byte is read.** The reads are `index.json`, the two
    /// configuration documents ADR 0020 binds together, one `manifest.json` per
    /// block and one for `global00` — metadata the verification pass already
    /// covered. The per-block columns are recovered from the manifest's own
    /// published geometry rather than by opening a container, which is exact
    /// because the constructor asserts the identity that makes it exact: a
    /// manifest tile-container's `bytes` equals its header's `totalBytes`, which
    /// is `QuantizedTileContainer.headerBytes + tileCount × tileStride`. A
    /// manifest that disagrees with its header is refused there, when the run
    /// opens it, rather than smoothed over here.
    ///
    /// The floor is priced at the **policy's floor conversation** — 768 prompt
    /// tokens and 256 generated on a Mac, 512 and 64 on an iPhone — and at the
    /// saturated MLX cache. Since 2026-12-05 that conversation is not the
    /// longest a run may hold: a run that pins prices its own conversation
    /// (`planPinnedTier` in the run engine), so a longer chat at the same
    /// budget pins less rather than overruns. A preset chosen off this ladder
    /// holds at least the floor conversation with everything it pins.
    public static func inspect(_ artifact: ArtifactReference) throws -> ArtifactProfile {
        try inspect(artifact, policy: DeepSeekV41ProductMemoryBudget.currentPolicy)
    }

    /// The same read, priced by a named platform policy.
    ///
    /// Spelled as a second entry point rather than as a defaulted parameter
    /// because the app holds ``inspect(_:)`` as a plain
    /// `(ArtifactReference) throws -> ArtifactProfile` in its per-model table,
    /// and a function with a defaulted argument cannot be referenced at that
    /// type. The macOS suite uses this one to price the iPhone ladder without
    /// pretending it ran on an iPhone.
    public static func inspect(
        _ artifact: ArtifactReference,
        policy: DeepSeekV41ProductMemoryBudget.Policy
    ) throws -> ArtifactProfile {
        try inspect(
            artifact, policy: policy,
            mapsCleanDenseWeights: CleanFileMapping.isInternalNonRemovableStorage(artifact.root))
    }

    /// The same read with an explicit clean-mapping flag (always false on
    /// removable storage in ``inspect(_:policy:)``).
    public static func inspect(
        _ artifact: ArtifactReference,
        policy: DeepSeekV41ProductMemoryBudget.Policy,
        mapsCleanDenseWeights: Bool
    ) throws -> ArtifactProfile {
        guard let authority = artifact.runtimeAuthority else {
            throw RunError.artifactNotReady(
                "the V4.1 memory dial requires complete rooted verification authority")
        }
        let creditsCleanMappings =
            mapsCleanDenseWeights && CleanFileMapping.isInternalNonRemovableStorage(artifact.root)
        let indexData = try authority.openFile("index.json").readAll(maximumBytes: 8 << 20)
        let index = try DeepSeekV41ArtifactIndex(json: indexData)
        let config = try DeepSeekV41Config(
            inferenceJSON: try authority.openFile(index.argumentsFile).readAll(
                maximumBytes: 1 << 20),
            huggingFaceJSON: try authority.openFile(index.configurationFile).readAll(
                maximumBytes: 1 << 20))

        var readBytes = [UInt64]()
        var residentBytes = [UInt64]()
        var cleanMappableBytes = [UInt64]()
        var widestExpertStride: UInt64 = 0
        var widestScaleGrid: UInt64 = 0
        var expertParts = [DeepSeekV4MemoryDial.RoutedExpertPart]()
        var expertReads: UInt64 = 0
        let maximumBufferBytes = GPUResidencyLimits.current().maximumBufferBytes
        readBytes.reserveCapacity(index.blockUnits.count)
        residentBytes.reserveCapacity(index.blockUnits.count)
        cleanMappableBytes.reserveCapacity(index.blockUnits.count)
        for (ordinal, unit) in index.blockUnits.enumerated() {
            let manifest = try authority.openFile("\(unit.id)/manifest.json").readAll(
                maximumBytes: 8 << 20)
            let block = try blockCensus(manifestData: manifest, unitReference: unit.id)
            readBytes.append(block.readBytesPerPass)
            residentBytes.append(block.pinnedResidentBytes)
            cleanMappableBytes.append(creditsCleanMappings ? block.cleanMappableDenseBytes : 0)
            widestExpertStride = max(widestExpertStride, block.widestExpertSlotBytes)
            widestScaleGrid = max(widestScaleGrid, block.widestExpandedScaleGridBytes)
            guard let parts = routedExpertParts(
                block: ordinal, census: block,
                expertsPerToken: try config.expertsPerToken(block: ordinal),
                maximumBufferBytes: maximumBufferBytes)
            else {
                throw RunError.artifactNotReady(
                    "\(unit.id)'s whole-projection expert residency exceeds UInt64.max")
            }
            expertParts += parts.parts
            expertReads &+= parts.readBytesPerToken
        }
        let globalUnit = index.globalUnit.id
        let globals = try self.globals(
            manifestData: try authority.openFile("\(globalUnit)/manifest.json").readAll(
                maximumBytes: 8 << 20),
            unitReference: globalUnit)
        try authority.validateCurrentBinding()

        let census = try DeepSeekV4MemoryDial.Census(
            layerReadBytes: readBytes,
            layerResidentBytes: residentBytes,
            layerCleanMappableDenseBytes: cleanMappableBytes,
            globals: globals,
            // What a decode pass reads of the routed experts, and the rungs
            // that hold them whole, after every block and the head. The run
            // prices the same parts from the opened artifact.
            expertBytesPerToken: expertReads,
            routedExpertParts: expertParts)

        // Every floor term below is the **policy's**, not a constant: the pool
        // is its slot count, the conversation is the one its floor is priced at, and the
        // pinned envelope reaches the floor through `floor(pricing:policy:)`.
        // A ladder priced with another platform's terms is the defect this
        // threading exists to stop.
        let pool = widestExpertStride.multipliedReportingOverflow(
            by: UInt64(policy.expertPoolSlots))
        guard !pool.overflow else {
            throw RunError.artifactNotReady(
                "the V4.1 expert pool byte count exceeds UInt64.max")
        }
        let priced = try DeepSeekV41ProductMemoryBudget.plan(
            declaredBudgetBytes: .max,
            config: config,
            promptTokenCount: policy.floorPromptTokens,
            maximumNewTokens: policy.floorNewTokens,
            expertPoolBytes: pool.partialValue,
            mlxCacheBytes: DeepSeekV41EffectiveKnobs.maximumDefaultMLXCacheBytes,
            pinnedDeterministicBytes: 0,
            expertTileStrideBytes: widestExpertStride,
            retainedHostBytes: try ladderRetainedHostMemory(
                config: config, entryBytes: widestExpertStride,
                scaleGridBytes: widestScaleGrid, policy: policy
            ).totalBytes,
            policy: policy)
        guard let floor = floor(pricing: priced, policy: policy) else {
            throw RunError.artifactNotReady("the V4.1 working-set floor exceeds UInt64.max")
        }
        return ArtifactProfile(
            census: census, floor: floor, expertPoolBytes: pool.partialValue)
    }

    /// What a run at any rung of the ladder keeps in host buffers between
    /// reads, from the manifests before anything is opened.
    ///
    /// The copying pool's default under the named policy: its
    /// ``DeepSeekV41ProductMemoryBudget/Policy/expertSpareEntryBuffers``
    /// spares, a stack of the widest routed set and the widest scale grid. The
    /// entry and the stack slot are both priced at the widest half-tile slot,
    /// which is what one expert's packed and scale runs occupy in the
    /// published container and an upper bound on them in any other. At the
    /// published geometry this is 5 x 6,266,880 + 6 x 6,266,880 + 4,915,200 =
    /// 73,850,880 B on the Mac and 48,783,360 B (one spare) on the iPhone.
    static func ladderRetainedHostMemory(
        config: DeepSeekV41Config, entryBytes: UInt64, scaleGridBytes: UInt64,
        policy: DeepSeekV41ProductMemoryBudget.Policy = DeepSeekV41ProductMemoryBudget
            .currentPolicy
    ) throws -> DeepSeekV41HostRetainedMemory {
        var expertsPerStack = 0
        for block in 0..<config.numberOfLayers {
            expertsPerStack = max(expertsPerStack, try config.expertsPerToken(block: block))
        }
        return DeepSeekV41HostRetainedMemory.capped(
            path: .copiedStacks,
            spareEntryBuffers: min(
                policy.expertSpareEntryBuffers,
                DeepSeekV41EffectiveKnobs.defaultQueueDepth + 1),
            entryBytes: Int(clamping: entryBytes), expertsPerStack: expertsPerStack,
            expertBytes: Int(clamping: entryBytes), operandBytes: 0,
            scaleGridBytes: Int(clamping: scaleGridBytes))
    }

    /// ``ladderRetainedHostMemory(config:entryBytes:scaleGridBytes:policy:)``
    /// at the published geometry: 6,266,880 B an entry and a stack slot, six
    /// experts a stack, a 4,915,200 B widest scale grid. For a ladder drawn
    /// before a copy is read, such as the catalog entry's; `inspect` prices the
    /// artifact's own manifests. 73,850,880 B on the Mac, 48,783,360 B on the
    /// iPhone.
    public static func publishedRetainedHostBytes(
        policy: DeepSeekV41ProductMemoryBudget.Policy = DeepSeekV41ProductMemoryBudget
            .currentPolicy
    ) -> UInt64 {
        DeepSeekV41HostRetainedMemory.capped(
            path: .copiedStacks,
            spareEntryBuffers: min(
                policy.expertSpareEntryBuffers,
                DeepSeekV41EffectiveKnobs.defaultQueueDepth + 1),
            entryBytes: 6_266_880, expertsPerStack: 6, expertBytes: 6_266_880,
            operandBytes: 0, scaleGridBytes: 4_915_200
        ).totalBytes
    }

    /// The whole-projection rungs at the published geometry, for a ladder
    /// drawn before a copy is read (the catalog entry's): forty blocks of 384
    /// experts, each projection's expert 5,898,240 packed and 368,640 scale
    /// bytes, six routed a token. Each part holds 2,406,481,920 B and saves
    /// 37,601,280 B a decode pass; the hundred and twenty parts hold
    /// 288,777,830,400 B and a pass reads 4,512,153,600 B of routed experts.
    /// `inspect` prices the artifact's own manifests the same way.
    public static func publishedRoutedExpertParts(
        maximumBufferBytes: UInt64? = GPUResidencyLimits.current().maximumBufferBytes
    ) -> (parts: [DeepSeekV4MemoryDial.RoutedExpertPart], readBytesPerToken: UInt64) {
        let projections = DeepSeekV41ExpertProjection.allCases.indices.map {
            BlockCensus.ExpertProjection(
                projection: $0, experts: 384, membersPerTile: 2, packedBytes: 5_898_240,
                scaleBytes: 368_640)
        }
        var parts = [DeepSeekV4MemoryDial.RoutedExpertPart]()
        var reads: UInt64 = 0
        for block in 0..<40 {
            let census = BlockCensus(
                readBytesPerPass: 0, pinnedResidentBytes: 0, widestExpertSlotBytes: 6_266_880,
                expertProjections: projections)
            if let priced = routedExpertParts(
                block: block, census: census, expertsPerToken: 6,
                maximumBufferBytes: maximumBufferBytes)
            {
                parts += priced.parts
                reads &+= priced.readBytesPerToken
            }
        }
        return (parts, reads)
    }

    /// One block's two ladder columns, and the pool granularity beside them.
    struct BlockCensus: Equatable {
        /// Dense bytes a pass re-reads when the block is not pinned: every FP8
        /// matrix container and the plain-tensor blob. No routed-expert tile —
        /// those are chosen per token — and no Engram part, because a ~100 GB
        /// table of which a token reads 24 pages is neither a per-block quantity
        /// nor a pinnable one.
        let readBytesPerPass: UInt64
        /// What pinning those tensors costs. Larger than the column above by the
        /// FP8 scale expansion: a stored tile carries one E8M0 exponent per
        /// 32×32 block and the resident `BlockFP8Weights` form carries one per
        /// row per 32 columns.
        let pinnedResidentBytes: UInt64
        /// Packed FP8 bytes of retained dense matrices (including `attn.wo_a`,
        /// which is retained as `BlockFP8Weights`) whose single-tile containers
        /// are page-aligned and clean-mappable via ``CleanFileMapping``. Always
        /// `<= pinnedResidentBytes`; never credits expanded scale grids or
        /// non-mapped tensors.
        var cleanMappableDenseBytes: UInt64 = 0
        /// One pool slot: one expert's half of the widest published pair tile,
        /// which is what the product pool reserves (ADR 0021 §5). Not part of
        /// either column — the pool is its own floor term, and this is only the
        /// granularity it is priced in.
        let widestExpertSlotBytes: UInt64
        /// The widest scale grid one of the block's dense matrices expands
        /// into when it is loaded, one exponent per row per 32 columns: what
        /// the run's scale scratch must hold for this block.
        var widestExpandedScaleGridBytes: UInt64 = 0
        /// One entry per routed-expert projection container, in projection
        /// order: what one expert's packed and scale runs are and how many
        /// experts the container holds. The geometry the whole-projection
        /// rungs are priced from.
        var expertProjections: [ExpertProjection] = []

        struct ExpertProjection: Equatable {
            /// ``DeepSeekV41ExpertProjection``'s index: `w1`, `w2`, `w3`.
            let projection: Int
            let experts: Int
            let membersPerTile: Int
            let packedBytes: Int
            let scaleBytes: Int
        }
    }

    /// The whole-projection rungs one block offers, priced exactly as the
    /// artifact reserves them (``DeepSeekV41ResidentExperts``) for a run that
    /// reads halves, which is what the product runs. A part whose packed
    /// array would not fit in one buffer of `maximumBufferBytes` is left out.
    static func routedExpertParts(
        block: Int, census: BlockCensus, expertsPerToken: Int, maximumBufferBytes: UInt64?
    ) -> (parts: [DeepSeekV4MemoryDial.RoutedExpertPart], readBytesPerToken: UInt64)? {
        var parts = [DeepSeekV4MemoryDial.RoutedExpertPart]()
        var reads: UInt64 = 0
        for entry in census.expertProjections {
            let read = UInt64(expertsPerToken) * UInt64(entry.packedBytes + entry.scaleBytes)
            reads &+= read
            guard let resident = DeepSeekV41ResidentExperts.reservedBytes(
                routedExpertCount: entry.experts, membersPerTile: entry.membersPerTile,
                verifiesTileDigests: false, packedBytes: entry.packedBytes,
                scaleBytes: entry.scaleBytes),
                let largest = DeepSeekV41ResidentExperts.largestArrayBytes(
                    routedExpertCount: entry.experts, membersPerTile: entry.membersPerTile,
                    verifiesTileDigests: false, packedBytes: entry.packedBytes)
            else { return nil }
            if let maximumBufferBytes, largest > maximumBufferBytes { continue }
            parts.append(
                DeepSeekV4MemoryDial.RoutedExpertPart(
                    layer: block, projection: entry.projection, residentBytes: resident,
                    readBytesPerToken: read))
        }
        return (parts, reads)
    }

    static func blockCensus(
        manifestData: Data, unitReference: String,
        pageSize: Int = CleanFileMapping.pageSize
    ) throws -> BlockCensus {
        let document = try decode(manifestData, unitReference: unitReference)
        let headerBytes = UInt64(QuantizedTileContainer.headerBytes)
        var read = UInt64Accounting.SaturatingSum()
        var resident = UInt64Accounting.SaturatingSum()
        var cleanMappable = UInt64Accounting.SaturatingSum()
        var widestSlot: UInt64 = 0
        var widestGrid: UInt64 = 0
        var experts = [BlockCensus.ExpertProjection]()

        for file in document.files {
            switch file.kind {
            case "tile-container":
                guard let tiles = file.count, tiles > 0, file.bytes > headerBytes else {
                    throw DeepSeekV41Error.artifact(
                        "\(file.name) declares no tile count or no payload beyond its header")
                }
                let stride = (file.bytes - headerBytes) / UInt64(tiles)
                guard let tensor = file.sourceTensor, !tensor.isEmpty else {
                    // No `source_tensor` is what makes a container routed
                    // experts rather than a dense matrix — the same test the
                    // block constructor applies. A slot holds one expert's half
                    // of the pair the tile publishes.
                    let members = UInt64(max(1, file.membersPerTile ?? 1))
                    widestSlot = max(widestSlot, stride / members)
                    // The whole-projection geometry, when the manifest states
                    // it: an MXFP4 expert is `rows_per_member x cols` at four
                    // bits with one scale byte per `group` columns.
                    if let index = DeepSeekV41ExpertProjection.allCases.firstIndex(where: {
                        file.name.hasSuffix("-\($0.rawValue).mxfp4tile")
                    }),
                        let rows = file.rowsPerMember, let columns = file.cols,
                        let group = file.group, let bits = file.elementBits,
                        rows > 0, columns > 0, group > 0, bits > 0
                    {
                        let packed = rows * columns * bits / 8
                        let scale = rows * columns / group
                        guard UInt64(packed + scale) * members <= stride else {
                            throw DeepSeekV41Error.artifact(
                                "\(file.name) states experts larger than its tiles")
                        }
                        experts.append(
                            .init(
                                projection: index, experts: tiles * Int(members),
                                membersPerTile: Int(members), packedBytes: packed,
                                scaleBytes: scale))
                    }
                    continue
                }
                guard let rows = file.rows, let columns = file.cols, let group = file.group,
                    let bits = file.elementBits, rows > 0, columns > 0, group > 0, bits > 0
                else {
                    throw DeepSeekV41Error.artifact(
                        "\(file.name) names a source tensor without a declared geometry")
                }
                read.add(file.bytes)
                let packedBytes = UInt64(rows) * UInt64(columns) * UInt64(bits) / 8
                resident.add(packedBytes)
                // The expanded grid: one exponent per row per `group` columns.
                resident.add(UInt64(rows) * UInt64(columns / group))
                // Retained FP8 matrices (including `attn.wo_a`) in page-aligned
                // single-tile containers earn clean-mapping credit, strictly
                // for their `packedBytes`.
                if tiles == 1,
                    let strideInt = Int(exactly: stride),
                    CleanFileMapping.stitchable(
                        [CleanFileMapping.Segment(offset: headerBytes, bytes: strideInt)],
                        pageSize: pageSize)
                {
                    cleanMappable.add(packedBytes)
                }
                // What the scale scratch holds while this matrix loads, at the
                // width MLX's operator reads it in.
                widestGrid = max(
                    widestGrid,
                    BlockFP8Weights.expandedScaleByteCount(
                        outFeatures: rows, inFeatures: columns
                    ).map(UInt64.init) ?? .max)

            case "blob":
                // A bundled blob's members partition its bytes exactly — the
                // constructor refuses one that does not — and a standalone blob
                // is one tensor. Either way the file is what a pass reads and
                // what a pinned block holds.
                read.add(file.bytes)
                resident.add(file.bytes)

            case "engram-part":
                continue

            default:
                throw DeepSeekV41Error.artifact(
                    "\(file.name) uses unsupported payload kind '\(file.kind)'")
            }
        }
        guard !read.didOverflow, !resident.didOverflow, !cleanMappable.didOverflow, read.value > 0
        else {
            throw DeepSeekV41Error.artifact(
                "\(unitReference) declares no deterministic bytes for a pass to read")
        }
        return BlockCensus(
            readBytesPerPass: read.value,
            pinnedResidentBytes: resident.value,
            cleanMappableDenseBytes: cleanMappable.value,
            widestExpertSlotBytes: widestSlot,
            widestExpandedScaleGridBytes: widestGrid,
            expertProjections: experts.sorted { $0.projection < $1.projection })
    }

    /// The globals rung, from `global00`'s own manifest.
    ///
    /// The head is read whole every pass, in `logitChunkRows` windows, so
    /// pinning it saves exactly what it costs and it ranks at 1.000. The
    /// embedding table is the same size and a decode token reads one row of it,
    /// so it is censused and never ranked.
    static func globals(
        manifestData: Data, unitReference: String
    ) throws -> DeepSeekV4MemoryDial.Globals {
        let document = try decode(manifestData, unitReference: unitReference)
        var tables = [String: (bytes: UInt64, rows: UInt64)]()
        for file in document.files where file.kind == "blob" {
            if let members = file.members {
                for member in members {
                    tables[member.sourceTensor] = (
                        member.bytes, UInt64(max(1, member.shape.first ?? 1))
                    )
                }
            } else if let tensor = file.sourceTensor {
                tables[tensor] = (file.bytes, UInt64(max(1, file.shape?.first ?? 1)))
            }
        }
        guard let head = tables[DeepSeekV41GlobalTensor.head.rawValue],
            let embedding = tables[DeepSeekV41GlobalTensor.embed.rawValue]
        else {
            throw DeepSeekV41Error.artifact(
                "\(unitReference) publishes no output head and embedding table")
        }
        return DeepSeekV4MemoryDial.Globals(
            headResidentBytes: head.bytes,
            headReadBytesPerToken: head.bytes,
            embeddingResidentBytes: embedding.bytes,
            embeddingReadBytesPerToken: embedding.bytes / embedding.rows)
    }

    private static func decode(
        _ manifestData: Data, unitReference: String
    ) throws -> Manifest {
        let document: Manifest
        do {
            document = try JSONDecoder().decode(Manifest.self, from: manifestData)
        } catch {
            throw DeepSeekV41Error.artifact("manifest.json could not be decoded: \(error)")
        }
        guard document.unit == unitReference else {
            throw DeepSeekV41Error.artifact(
                "manifest unit '\(document.unit)' does not name rooted unit "
                    + "'\(unitReference)'")
        }
        guard !document.files.isEmpty else {
            throw DeepSeekV41Error.artifact("\(unitReference) contains no payload files")
        }
        return document
    }

    /// The manifest fields this census needs, and no others.
    ///
    /// Deliberately not ``DeepSeekV41BlockArtifact``'s own wire type: that one
    /// is the *constructor's* reading, with every field the reconciliation
    /// checks, and it reaches the filesystem for each of them. This reads the
    /// published document and nothing else.
    struct Manifest: Decodable {
        struct Member: Decodable {
            let sourceTensor: String
            let shape: [Int]
            let bytes: UInt64

            enum CodingKeys: String, CodingKey {
                case shape, bytes
                case sourceTensor = "source_tensor"
            }
        }

        struct File: Decodable {
            let name: String
            let kind: String
            let bytes: UInt64
            let rows: Int?
            let cols: Int?
            let count: Int?
            let group: Int?
            let elementBits: Int?
            let membersPerTile: Int?
            let rowsPerMember: Int?
            let sourceTensor: String?
            let shape: [Int]?
            /// Present on a bundled blob. The same key carries an integer on a
            /// routed-expert container, which this census does not read, so the
            /// decode is attempted rather than required.
            let members: [Member]?

            enum CodingKeys: String, CodingKey {
                case name, kind, bytes, rows, cols, count, group, shape, members
                case elementBits = "element_bits"
                case membersPerTile = "members_per_tile"
                case rowsPerMember = "rows_per_member"
                case sourceTensor = "source_tensor"
            }

            init(from decoder: Decoder) throws {
                let container = try decoder.container(keyedBy: CodingKeys.self)
                name = try container.decode(String.self, forKey: .name)
                kind = try container.decode(String.self, forKey: .kind)
                bytes = try container.decode(UInt64.self, forKey: .bytes)
                rows = try container.decodeIfPresent(Int.self, forKey: .rows)
                cols = try container.decodeIfPresent(Int.self, forKey: .cols)
                count = try container.decodeIfPresent(Int.self, forKey: .count)
                group = try container.decodeIfPresent(Int.self, forKey: .group)
                elementBits = try container.decodeIfPresent(Int.self, forKey: .elementBits)
                membersPerTile = try container.decodeIfPresent(
                    Int.self, forKey: .membersPerTile)
                rowsPerMember = try container.decodeIfPresent(Int.self, forKey: .rowsPerMember)
                sourceTensor = try container.decodeIfPresent(String.self, forKey: .sourceTensor)
                shape = try container.decodeIfPresent([Int].self, forKey: .shape)
                members = try? container.decodeIfPresent([Member].self, forKey: .members)
            }
        }

        let unit: String
        let files: [File]
    }
}

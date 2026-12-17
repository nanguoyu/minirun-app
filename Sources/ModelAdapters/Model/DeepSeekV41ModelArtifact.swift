import Darwin
import Foundation
import MLX
import MLXBridge
import StorageCore

/// `index.json` of a published V4.1 container, as the runner reads it.
///
/// Narrower than ``DeepSeekV4ArtifactIndex`` on purpose: V4.1's units are named
/// by the checkpoint's own layer numbering (`layers07`, `mtp01`, `global00`),
/// there is exactly one source repository, and the three metadata identities —
/// `configuration`, `tokenizer`, `arguments` — are all required, because
/// ADR 0020 made `inference-config.json` the authority and `config.json` a
/// cross-check and a runner may not open a unit without both.
public struct DeepSeekV41ArtifactIndex: Sendable, Equatable {
    public struct Unit: Sendable, Equatable {
        public let id: String
        public let fileCount: Int
        public let bytes: UInt64
    }

    public let sourceRepository: String
    public let sourceRevision: String
    public let relationship: String
    /// `layers00 ... layersNN`, in block order.
    public let blockUnits: [Unit]
    /// `mtp00 ...`, present and named; the text path runs none of them.
    public let draftUnits: [Unit]
    public let globalUnit: Unit
    public let totalBytes: UInt64
    /// The repository-relative file names of the three metadata documents.
    public let configurationFile: String
    public let argumentsFile: String
    public let tokenizerFile: String

    public init(json data: Data) throws {
        let document: Document
        do {
            document = try JSONDecoder().decode(Document.self, from: data)
        } catch {
            throw DeepSeekV41Error.artifact("index.json could not be decoded: \(error)")
        }
        guard !document.sourceRepo.isEmpty, !document.sourceRevision.isEmpty else {
            throw DeepSeekV41Error.artifact("index.json names no source revision")
        }
        var blocks = [Int: Unit]()
        var drafts = [Int: Unit]()
        var global: Unit?
        for unit in document.units {
            guard Self.isSafeComponent(unit.unit) else {
                throw DeepSeekV41Error.artifact(
                    "index.json names a unit that is not one safe path component: "
                        + "\(unit.unit)")
            }
            let value = Unit(id: unit.unit, fileCount: unit.files, bytes: unit.bytes)
            if let block = Self.suffix(unit.unit, after: "layers") {
                guard blocks.updateValue(value, forKey: block) == nil else {
                    throw DeepSeekV41Error.artifact("index.json names \(unit.unit) twice")
                }
            } else if let draft = Self.suffix(unit.unit, after: "mtp") {
                guard drafts.updateValue(value, forKey: draft) == nil else {
                    throw DeepSeekV41Error.artifact("index.json names \(unit.unit) twice")
                }
            } else if unit.unit == "global00" {
                guard global == nil else {
                    throw DeepSeekV41Error.artifact("index.json names global00 twice")
                }
                global = value
            } else {
                throw DeepSeekV41Error.artifact(
                    "index.json names a unit this adapter does not know: \(unit.unit)")
            }
        }
        guard let global else {
            throw DeepSeekV41Error.artifact("index.json names no global00 unit")
        }
        guard blocks.keys.sorted() == Array(0..<blocks.count) else {
            throw DeepSeekV41Error.artifact(
                "index.json's layer units are not 0..<\(blocks.count) without gaps")
        }
        guard drafts.keys.sorted() == Array(0..<drafts.count) else {
            throw DeepSeekV41Error.artifact(
                "index.json's mtp units are not 0..<\(drafts.count) without gaps")
        }
        self.sourceRepository = document.sourceRepo
        self.sourceRevision = document.sourceRevision
        self.relationship = document.relationship
        self.blockUnits = blocks.keys.sorted().map { blocks[$0]! }
        self.draftUnits = drafts.keys.sorted().map { drafts[$0]! }
        self.globalUnit = global
        self.totalBytes = document.totalBytes
        self.configurationFile = document.configuration.file
        self.argumentsFile = document.arguments.file
        self.tokenizerFile = document.tokenizer.file
        for file in [configurationFile, argumentsFile, tokenizerFile] {
            guard Self.isSafeComponent(file) else {
                throw DeepSeekV41Error.artifact(
                    "index.json names a metadata file that is not one safe component: \(file)")
            }
        }
    }

    private struct Document: Decodable {
        struct Unit: Decodable {
            let unit: String
            let files: Int
            let bytes: UInt64
        }
        struct Identity: Decodable {
            let file: String
        }
        let sourceRepo: String
        let sourceRevision: String
        let relationship: String
        let units: [Unit]
        let totalBytes: UInt64
        let configuration: Identity
        let tokenizer: Identity
        let arguments: Identity

        enum CodingKeys: String, CodingKey {
            case sourceRepo = "source_repo"
            case sourceRevision = "source_revision"
            case relationship
            case units
            case totalBytes = "total_bytes"
            case configuration, tokenizer, arguments
        }
    }

    private static func suffix(_ unit: String, after prefix: String) -> Int? {
        guard unit.hasPrefix(prefix) else { return nil }
        let digits = unit.dropFirst(prefix.count)
        guard digits.count == 2, digits.allSatisfy(\.isNumber) else { return nil }
        return Int(digits)
    }

    private static func isSafeComponent(_ value: String) -> Bool {
        !value.isEmpty && value != "." && value != ".."
            && !value.contains("/") && !value.contains("\\")
            && value.unicodeScalars.allSatisfy {
                CharacterSet.alphanumerics.contains($0) || $0 == "." || $0 == "-"
                    || $0 == "_"
            }
    }
}

/// The published V4.1 container as a ``DeepSeekV41WeightSource``.
///
/// This is the storage-native half of phase 3, and everything in it is a
/// decision about *when bytes are read* rather than about what is computed —
/// the arithmetic is `DeepSeekV41Model`'s and is the same whether it runs over
/// this or over the fixture the end-to-end test uses.
///
/// ## What is resident, and why
///
/// - **Dense block tensors** (≈172 MB a block, 6.9 GB over forty) are pinned
///   when the memory dial's plan pays for them, and otherwise loaded as a unit
///   at the top of the block and released at the bottom. "As a unit" is the
///   point: a block's nine FP8 matrices and its plain tensors are one
///   residency decision, because a half-loaded block is a block that reads
///   twice.
/// - **The output head** (1.32 GB BF16) is resident like V4's, when the plan
///   reaches the globals rung. Unpinned it is walked in `logitChunkRows`
///   windows, which is the same discipline and the same arithmetic — phase 1
///   asserted the streamed and resident forms produce the identical tensor.
/// - **Embedding rows** are read on demand, one row per distinct token id. The
///   table is the same 1.32 GB as the head and a decode token reads 10,240
///   bytes of it, so pinning it would be ~130,000x worse per resident byte than
///   pinning a block (`DeepSeekV4MemoryDial.Globals` reached the same verdict
///   for V4 and K3 before it).
/// - **Routed experts** live in one run-scoped ``DeepSeekV41ExpertTilePool``
///   keyed on `(unit, projection, tile)`, per ADR 0016's rule that a run's
///   expert residency is one shared pool and not one per block — or, when the
///   run asks for it, in one ``DeepSeekV41ExpertSlabPool`` under the same keys,
///   whose slots the gather reads in place.
/// - **Engram pages** are transient. 96 KiB a token, read at the *start* of the
///   token because the addresses depend only on token ids, and dropped when the
///   token finishes.
public final class DeepSeekV41ModelArtifact: DeepSeekV41WeightSource, @unchecked Sendable {
    public typealias ManifestLoader = (_ unitID: String) throws -> Data

    public let config: DeepSeekV41Config
    public let index: DeepSeekV41ArtifactIndex
    public let blocks: [DeepSeekV41BlockArtifact]
    public let global: DeepSeekV41GlobalArtifact
    public let readAccounting: DeepSeekV4ReadAccounting
    public let phaseAccounting: DeepSeekV4PhaseAccounting

    public var sourceRepository: String { index.sourceRepository }
    public var sourceRevision: String { index.sourceRevision }

    private let expertPool: DeepSeekV41ExpertTilePool
    /// The host buffer this run's block-FP8 scale grids are expanded into,
    /// bound around every block load and dropped by ``release()``. Its limit
    /// is the widest grid these manifests publish.
    private let scaleScratch: ScaleExpansionScratch
    /// The most this run keeps in host buffers between reads, pool by pool,
    /// which is the term its memory plan prices. Every number is also the cap
    /// the pool or the scratch checks when it keeps a buffer.
    public let hostRetainedMemory: DeepSeekV41HostRetainedMemory
    /// The slab pool, when the run chose it; ``expertPool`` is then never read
    /// from and holds nothing.
    private let slabPool: DeepSeekV41ExpertSlabPool?
    /// Parameterized Layer 2 per-layer SLRU / `mlock` / Dual-FD UBC slab pool,
    /// when `perLayerExpertSlabWidth` is stated.
    public let perLayerSlabPool: ExpertSlabPool?
    /// What the slab pool reserves, priced from the manifests before a byte is
    /// read. Zero when the run copies.
    private let slabReservedBytes: UInt64
    /// Whether pinned dense FP8 matrices use read-only clean `mmap`
    /// (``CleanFileMapping``) on confirmed local internal non-removable storage.
    public let mapsCleanDenseWeights: Bool
    private let denseRegions = RegionCollector(kind: "denseBlock")
    private var pinnedMappedDenseBytes = 0
    private var denseWeightLock: MemoryLockOutcome?
    private let diagnostics: DeepSeekV4Diagnostics
    private let verifiesTileDigests: Bool
    /// Whether a gather operand adopts its own page-aligned allocation rather
    /// than being copied into MLX-owned arrays — V4's `transferMode` for V4.1,
    /// in the shape a *stack* can take. See
    /// ``DeepSeekV41PooledExpertSource/StackLayout``.
    private let adoptsExpertOperands: Bool
    private let cancellationCheck: () throws -> Void
    private let headWindowRows: Int
    /// Whether the output head's row windows are evaluated as they are walked,
    /// and whether the pooled expert source calls ``cancellationCheck`` before
    /// each gather operand it builds.
    private let boundsLiveOperands: Bool

    private let lock = NSLock()
    /// The file access the run opened its units with, for the pools that hold
    /// whole expert projections.
    private let fileAccess: ModelFileAccess
    private let expertQueueDepth: Int
    /// Per block, the pool holding its resident projections, and which ones.
    /// Written once by ``installPinnedTier(blocks:outputHead:residentExperts:)``,
    /// before any block is loaded.
    private var residentExpertPools: [Int: DeepSeekV41ExpertSlabPool] = [:]
    private var residentExpertProjections: [Int: Set<DeepSeekV41ExpertProjection>] = [:]
    private var residentExpertTierBytes: UInt64 = 0
    private var pinnedBlocks: [Int: DeepSeekV41BlockWeights] = [:]
    private var pinnedHead: MLXArray?
    private var finalNorm: MLXArray?
    /// `[engram ordinal][row] -> row bytes`, filled at the start of a token and
    /// dropped at the start of the next one.
    private var engramRows: [[UInt64: EngramRowPageContainer.Row]] = []
    private var pinnedTierBytes: UInt64 = 0
    /// Where a profiled run charges its passes (``DeepSeekV41DecodeProfile``);
    /// nil in every other run, which then takes no timestamps.
    public let profile: DeepSeekV41DecodeProfile?

    /// The next streamed block's dense tensors, read on their own thread while
    /// the current block computes (``denseReadAheadDepth``). One block at a
    /// time: what it holds beyond a run without it is one block's dense
    /// tensors, ``widestStreamedDenseReadBytes`` at most, the plan's
    /// `denseReadAheadBytes` term.
    private let readAheadQueue = DispatchQueue(
        label: "minirun.v41-dense-read-ahead", qos: .userInitiated)
    private var readAheadDepth = 0
    private var pendingStage: (block: Int, done: DispatchGroup)?

    public init(
        config: DeepSeekV41Config,
        indexData: Data,
        fileAccess: ModelFileAccess,
        expertPoolSlots: Int,
        expertQueueDepth: Int,
        verifiesTileDigests: Bool = true,
        adoptsExpertOperands: Bool = true,
        /// Slots per projection of a slab pool, or nil for the copying pool.
        /// ``expertPoolSlots`` is the copying pool's and is ignored when this
        /// is set.
        expertSlabSlotsPerProjection: Int? = nil,
        /// Chooses the slab's width once its geometry is known, given what a
        /// width would reserve (nil when that exceeds `UInt64.max`) and the
        /// host bytes a slab run keeps beside it (its scale scratch). Replaces
        /// `expertSlabSlotsPerProjection` when both are set; ignored without a
        /// slab. A run whose width follows its budget passes this, because
        /// what a width costs is a property of these manifests.
        expertSlabWidth: (
            (_ reservedBytes: (Int) -> UInt64?, _ retainedHostBytes: UInt64) throws -> Int
        )? = nil,
        /// How many spare entry buffers the copying pool keeps, at most
        /// `expertQueueDepth + 1` (a larger number is kept at that). Nil keeps
        /// one for each read that can be in flight, `expertQueueDepth + 1`.
        /// The run passes its platform policy's count, which its memory plan
        /// prices through ``hostRetainedMemory``.
        expertSpareEntryBuffers: Int? = nil,
        headWindowRows: Int = 4_096,
        boundsLiveOperands: Bool = false,
        readAccounting: DeepSeekV4ReadAccounting = DeepSeekV4ReadAccounting(),
        phaseAccounting: DeepSeekV4PhaseAccounting = DeepSeekV4PhaseAccounting(),
        diagnostics: DeepSeekV4Diagnostics = .off,
        cancellationCheck: @escaping () throws -> Void = {},
        profile: DeepSeekV41DecodeProfile? = nil,
        /// How many `pread`s a dense tensor or a head window keeps in flight
        /// on the pass's thread (``DeepSeekV41ConcurrentRead``). One is the
        /// serial reader.
        denseReadDepth: Int = 1,
        /// Per-layer SLRU slab width (in experts per layer) backed by Layer 2
        /// ``ExpertSlabPool``; mutually exclusive with `expertSlabSlotsPerProjection`.
        perLayerExpertSlabWidth: Int? = nil,
        /// Adaptive selector for the per-layer SLRU slab width once manifests
        /// and clean-mapping credit are known. Ignored if `perLayerExpertSlabWidth`
        /// or `expertSlabSlotsPerProjection` is explicitly set.
        perLayerExpertSlabWidthSelector: (
            (
                _ layerLayouts: [ExpertLayerLayout],
                _ census: DeepSeekV4MemoryDial.Census,
                _ minimumWidth: Int,
                _ maximumWidth: Int,
                _ retainedHostBytes: UInt64
            ) throws -> Int?
        )? = nil,
        expertCachePolicy: ExpertCachePolicy = .slru,
        expertsBypassFileCache: Bool = false,
        expertsUseUBCVictimCache: Bool = false,
        ubcVictimCacheConfiguration: UBCVictimCache.Configuration? = nil,
        expertSlotBacking: ExpertSlotBacking = .perArrayAnonymous,
        /// Whether pinned dense FP8 matrices use read-only clean file-backed
        /// mappings (``CleanFileMapping``). Callers should set this only for
        /// containers confirmed on local internal non-removable storage.
        mapsCleanDenseWeights: Bool = false,
        loadManifest: ManifestLoader
    ) throws {
        let index = try DeepSeekV41ArtifactIndex(json: indexData)
        guard index.blockUnits.count == config.numberOfLayers else {
            throw DeepSeekV41Error.artifact(
                "index.json publishes \(index.blockUnits.count) backbone units; the "
                    + "configuration says \(config.numberOfLayers)")
        }
        guard index.draftUnits.count == config.numberOfDraftLayers else {
            throw DeepSeekV41Error.artifact(
                "index.json publishes \(index.draftUnits.count) DSpark units; the "
                    + "configuration says \(config.numberOfDraftLayers)")
        }
        var blocks = [DeepSeekV41BlockArtifact]()
        blocks.reserveCapacity(index.blockUnits.count)
        for (block, unit) in index.blockUnits.enumerated() {
            try cancellationCheck()
            let artifact = try DeepSeekV41BlockArtifact(
                manifestData: try loadManifest(unit.id),
                unitReference: unit.id,
                fileAccess: fileAccess,
                expectedSourceRepository: index.sourceRepository,
                expectedSourceRevision: index.sourceRevision)
            guard artifact.family == .backbone, artifact.block == block else {
                throw DeepSeekV41Error.artifact(
                    "\(unit.id) is \(artifact.family.rawValue) block \(artifact.block); "
                        + "index.json places it at backbone block \(block)")
            }
            guard artifact.manifestFileCount == unit.fileCount,
                artifact.manifestBytes == unit.bytes
            else {
                throw DeepSeekV41Error.artifact(
                    "\(unit.id)'s manifest and index.json disagree about its files or bytes")
            }
            try artifact.validateAgainst(config: config)
            blocks.append(artifact)
        }
        try cancellationCheck()
        let global = try DeepSeekV41GlobalArtifact(
            manifestData: try loadManifest(index.globalUnit.id),
            unitReference: index.globalUnit.id,
            fileAccess: fileAccess,
            expectedSourceRepository: index.sourceRepository,
            expectedSourceRevision: index.sourceRevision,
            maximumRowsPerRead: headWindowRows)
        try global.validateAgainst(config: config)

        for block in blocks {
            block.profile = profile
            block.readDepth = max(1, denseReadDepth)
        }
        global.readDepth = max(1, denseReadDepth)
        self.profile = profile
        self.config = config
        self.index = index
        self.blocks = blocks
        self.global = global
        self.readAccounting = readAccounting
        self.phaseAccounting = phaseAccounting
        self.diagnostics = diagnostics
        self.verifiesTileDigests = verifiesTileDigests
        self.adoptsExpertOperands = adoptsExpertOperands
        self.cancellationCheck = cancellationCheck
        self.headWindowRows = headWindowRows
        self.boundsLiveOperands = boundsLiveOperands
        self.fileAccess = fileAccess
        self.expertQueueDepth = expertQueueDepth
        self.mapsCleanDenseWeights = mapsCleanDenseWeights
        let host = try DeepSeekV41ModelArtifact.hostGeometry(
            blocks: blocks, config: config, verifiesTileDigests: verifiesTileDigests)
        var resolvedPerLayerWidth = perLayerExpertSlabWidth
        var prebuiltLayerLayouts: [ExpertLayerLayout]?
        var prebuiltMinWidth = 1
        var prebuiltMaxWidth = 0
        if resolvedPerLayerWidth == nil, expertSlabSlotsPerProjection == nil,
            let selector = perLayerExpertSlabWidthSelector
        {
            var layerLayouts = [ExpertLayerLayout]()
            layerLayouts.reserveCapacity(blocks.count)
            var minWidth = 1
            var maxWidth = 0
            for (index, block) in blocks.enumerated() {
                let layout = try block.expertLayerLayout(layer: index)
                layerLayouts.append(layout)
                let perToken = try config.expertsPerToken(block: index)
                minWidth = max(minWidth, perToken)
                maxWidth = max(maxWidth, block.routedExpertCount)
            }
            if let census = Self.buildCensus(
                blocks: blocks, global: global, config: config,
                verifiesTileDigests: verifiesTileDigests,
                mapsCleanDenseWeights: mapsCleanDenseWeights,
                maximumBufferBytes: GPUResidencyLimits.current().maximumBufferBytes)
            {
                if let chosen = try selector(
                    layerLayouts, census, minWidth, max(minWidth, maxWidth),
                    UInt64(host.scaleGridBytes))
                {
                    resolvedPerLayerWidth = chosen
                    prebuiltLayerLayouts = layerLayouts
                    prebuiltMinWidth = minWidth
                    prebuiltMaxWidth = maxWidth
                }
            }
        }
        if let perLayerWidth = resolvedPerLayerWidth {
            guard expertSlabSlotsPerProjection == nil else {
                throw DeepSeekV41Error.configuration(
                    "perLayerExpertSlabWidth and expertSlabSlotsPerProjection cannot both be set")
            }
            let layerLayouts: [ExpertLayerLayout]
            var minWidth: Int
            var maxWidth: Int
            if let prebuilt = prebuiltLayerLayouts {
                layerLayouts = prebuilt
                minWidth = prebuiltMinWidth
                maxWidth = prebuiltMaxWidth
            } else {
                var built = [ExpertLayerLayout]()
                built.reserveCapacity(blocks.count)
                minWidth = 1
                maxWidth = 0
                for (index, block) in blocks.enumerated() {
                    let layout = try block.expertLayerLayout(layer: index)
                    built.append(layout)
                    let perToken = try config.expertsPerToken(block: index)
                    minWidth = max(minWidth, perToken)
                    maxWidth = max(maxWidth, block.routedExpertCount)
                }
                layerLayouts = built
            }
            var reserved: UInt64 = 0
            for layout in layerLayouts {
                reserved &+= layout.reservedBytes(width: perLayerWidth)
            }
            self.perLayerSlabPool = try ExpertSlabPool(
                layers: layerLayouts,
                width: perLayerWidth,
                minimumWidth: minWidth,
                maximumWidth: max(minWidth, maxWidth),
                eagerLockLayerCount: blocks.count,
                queueDepth: expertQueueDepth,
                fileAccess: fileAccess,
                verifiesTileDigests: verifiesTileDigests,
                readAccounting: readAccounting,
                readTimings: profile?.readTimings,
                phaseAccounting: phaseAccounting,
                bypassesFileCache: expertsBypassFileCache,
                usesUBCVictimCache: expertsUseUBCVictimCache,
                allowsUBCVictimCacheOnSplitTiles: true,
                ubcVictimCacheConfiguration: ubcVictimCacheConfiguration,
                cachePolicy: expertCachePolicy,
                slotBacking: expertSlotBacking)
            self.slabPool = nil
            self.slabReservedBytes = reserved
        } else if let statedSlabSlots = expertSlabSlotsPerProjection {
            guard !adoptsExpertOperands else {
                throw DeepSeekV41Error.configuration(
                    "a slab pool has no operand to adopt; turn tile adoption off to use it")
            }
            let geometry = try DeepSeekV41ModelArtifact.slabGeometry(
                blocks: blocks, verifiesTileDigests: verifiesTileDigests)
            func reservedBytes(_ slots: Int) -> UInt64? {
                var reserved: UInt64 = 0
                for (packedBytes, scaleBytes) in geometry.projections {
                    guard let bytes = DeepSeekV41ExpertSlabPool.reservedBytes(
                        slotsPerProjection: slots, membersPerSlot: geometry.membersPerSlot,
                        packedBytes: packedBytes, scaleBytes: scaleBytes)
                    else { return nil }
                    let next = reserved.addingReportingOverflow(bytes)
                    guard !next.overflow else { return nil }
                    reserved = next.partialValue
                }
                return reserved
            }
            let slabSlots =
                try expertSlabWidth?(reservedBytes, UInt64(host.scaleGridBytes))
                ?? statedSlabSlots
            guard let reserved = reservedBytes(slabSlots) else {
                throw DeepSeekV41Error.configuration(
                    "the V4.1 expert slab's reservation exceeds UInt64.max")
            }
            self.slabReservedBytes = reserved
            self.perLayerSlabPool = nil
            self.slabPool = try DeepSeekV41ExpertSlabPool(
                slotsPerProjection: slabSlots,
                membersPerTile: geometry.membersPerTile,
                queueDepth: expertQueueDepth,
                fileAccess: fileAccess,
                verifiesTileDigests: verifiesTileDigests,
                readAccounting: readAccounting,
                phaseAccounting: phaseAccounting,
                readTimings: profile?.readTimings)
        } else {
            self.slabReservedBytes = 0
            self.perLayerSlabPool = nil
            self.slabPool = nil
        }

        // The host buffers the run keeps between reads, priced and capped
        // before the pool exists. See ``DeepSeekV41HostRetainedMemory``.
        let path: DeepSeekV41HostRetainedMemory.ExpertPath =
            (expertSlabSlotsPerProjection != nil || resolvedPerLayerWidth != nil)
            ? .slab : adoptsExpertOperands ? .adoptedStacks : .copiedStacks
        let maximumSpares = expertQueueDepth + 1
        let price = { (spares: Int) in
            DeepSeekV41HostRetainedMemory.capped(
                path: path, spareEntryBuffers: spares, entryBytes: host.entryBytes,
                expertsPerStack: host.expertsPerStack, expertBytes: host.expertBytes,
                operandBytes: host.operandBytes, scaleGridBytes: host.scaleGridBytes)
        }
        guard (expertSpareEntryBuffers ?? 0) >= 0 else {
            throw DeepSeekV41Error.configuration(
                "the V4.1 pool cannot keep \(expertSpareEntryBuffers ?? 0) spare entries")
        }
        let spares =
            path == .slab
            ? 0 : min(expertSpareEntryBuffers ?? maximumSpares, maximumSpares)
        let retained = price(spares)
        self.hostRetainedMemory = retained
        self.expertPool = try DeepSeekV41ExpertTilePool(
            slots: expertPoolSlots,
            queueDepth: expertQueueDepth,
            fileAccess: fileAccess,
            verifiesTileDigests: verifiesTileDigests,
            readAccounting: readAccounting,
            phaseAccounting: phaseAccounting,
            spareTileBufferLimit: spares,
            stackScratchLimitBytes: Int(clamping: retained.stackScratchBytes),
            readTimings: profile?.readTimings)
        self.scaleScratch = ScaleExpansionScratch(retainedLimitBytes: host.scaleGridBytes)
        self.engramRows = Array(
            repeating: [:], count: config.engramLayerIDs.count)
    }

    /// The widths the run's retained host buffers are priced in, from the
    /// reconciled manifests: one pool entry, one stack slot, the widest
    /// routed set, one adopted operand allocation and the widest scale grid.
    struct HostGeometry: Sendable {
        let entryBytes: Int
        let expertBytes: Int
        let expertsPerStack: Int
        let operandBytes: Int
        let scaleGridBytes: Int
    }

    static func hostGeometry(
        blocks: [DeepSeekV41BlockArtifact], config: DeepSeekV41Config,
        verifiesTileDigests: Bool
    ) throws -> HostGeometry {
        var entry = 0
        var expert = 0
        var operand = 0
        var scale = 0
        var perStack = 0
        var placements = [DeepSeekV41ExpertPlacement]()
        for (index, block) in blocks.enumerated() {
            scale = max(scale, block.widestExpandedScaleGridBytes)
            perStack = max(perStack, try config.expertsPerToken(block: index))
            guard block.routedExpertCount > 0 else { continue }
            for projection in DeepSeekV41ExpertProjection.allCases {
                let placement = try block.expert(0, projection: projection)
                let slot = placement.packedBytes + placement.scaleBytes
                expert = max(expert, slot)
                entry = max(entry, verifiesTileDigests ? placement.tileStride : slot)
                placements.append(placement)
            }
        }
        // After the loop, so every operand is priced at the widest routed set
        // of any block.
        for placement in placements {
            operand = max(
                operand,
                try DeepSeekV41PooledExpertSource.StackLayout(
                    experts: max(1, perStack), placement: placement
                ).totalBytes)
        }
        return HostGeometry(
            entryBytes: entry, expertBytes: expert, expertsPerStack: perStack,
            operandBytes: operand, scaleGridBytes: scale)
    }

    // MARK: - Residency

    /// The dial's census of this artifact, from the manifests it already
    /// reconciled. No payload byte is read to build it.
    public var census: DeepSeekV4MemoryDial.Census? {
        census(maximumBufferBytes: GPUResidencyLimits.current().maximumBufferBytes)
    }

    /// The census, with a routed-expert part for every projection of every
    /// block whose whole-projection slab fits in one buffer of
    /// `maximumBufferBytes` (nil: no limit). A part that does not fit is not
    /// offered; MLX would refuse to allocate it.
    ///
    /// A part's read is what one decode pass reads of it when it is not held:
    /// `expertsPerToken` experts' packed and scale runs (whole pair tiles on a
    /// run that verifies them). The census's expert total is the sum over
    /// every projection of every block, so the plan's per-token read now
    /// includes the routed experts; before 2026-12-05 it stated them as zero.
    public func census(maximumBufferBytes: UInt64?) -> DeepSeekV4MemoryDial.Census? {
        Self.buildCensus(
            blocks: blocks, global: global, config: config,
            verifiesTileDigests: verifiesTileDigests,
            mapsCleanDenseWeights: mapsCleanDenseWeights,
            maximumBufferBytes: maximumBufferBytes)
    }

    private static func buildCensus(
        blocks: [DeepSeekV41BlockArtifact],
        global: DeepSeekV41GlobalArtifact,
        config: DeepSeekV41Config,
        verifiesTileDigests: Bool,
        mapsCleanDenseWeights: Bool,
        maximumBufferBytes: UInt64?
    ) -> DeepSeekV4MemoryDial.Census? {
        guard let embed = global.record(of: DeepSeekV41GlobalTensor.embed.rawValue),
            let head = global.record(of: DeepSeekV41GlobalTensor.head.rawValue),
            embed.shape.count == 2
        else { return nil }
        let rowBytes = UInt64(embed.shape[1] * embed.dtype.byteWidth)
        var parts = [DeepSeekV4MemoryDial.RoutedExpertPart]()
        var expertReads = UInt64Accounting.SaturatingSum()
        for (index, block) in blocks.enumerated() where block.routedExpertCount > 0 {
            guard let perToken = try? config.expertsPerToken(block: index) else { return nil }
            let members = Self.membersPerTile(block)
            for (ordinal, projection) in DeepSeekV41ExpertProjection.allCases.enumerated() {
                guard let placement = try? block.expert(0, projection: projection) else {
                    return nil
                }
                let perExpert = verifiesTileDigests
                    ? placement.tileStride : placement.packedBytes + placement.scaleBytes
                let read = UInt64(perToken) * UInt64(perExpert)
                expertReads.add(read)
                guard let resident = DeepSeekV41ResidentExperts.reservedBytes(
                    routedExpertCount: block.routedExpertCount, membersPerTile: members,
                    verifiesTileDigests: verifiesTileDigests,
                    packedBytes: placement.packedBytes, scaleBytes: placement.scaleBytes),
                    let largest = DeepSeekV41ResidentExperts.largestArrayBytes(
                        routedExpertCount: block.routedExpertCount, membersPerTile: members,
                        verifiesTileDigests: verifiesTileDigests,
                        packedBytes: placement.packedBytes)
                else { continue }
                if let maximumBufferBytes, largest > maximumBufferBytes { continue }
                parts.append(
                    DeepSeekV4MemoryDial.RoutedExpertPart(
                        layer: index, projection: ordinal, residentBytes: resident,
                        readBytesPerToken: read))
            }
        }
        guard !expertReads.didOverflow else { return nil }
        let cleanMappable: [UInt64] =
            mapsCleanDenseWeights
            ? blocks.map { $0.cleanMappableResidentBytes() }
            : [UInt64](repeating: 0, count: blocks.count)
        return try? DeepSeekV4MemoryDial.Census(
            layerReadBytes: blocks.map(\.denseReadBytesPerPass),
            layerResidentBytes: blocks.map(\.pinnedResidentBytes),
            layerCleanMappableDenseBytes: cleanMappable,
            globals: DeepSeekV4MemoryDial.Globals(
                headResidentBytes: head.bytes,
                headReadBytesPerToken: head.bytes,
                embeddingResidentBytes: embed.bytes,
                embeddingReadBytesPerToken: rowBytes),
            expertBytesPerToken: expertReads.value,
            routedExpertParts: parts)
    }

    /// What one pool slot holds, from the container's own header.
    ///
    /// A whole pair tile when this run verifies tile digests — the digest
    /// covers the pair, so a run that checks it must hold the pair — and one
    /// expert's half of one when it does not. The memory dial prices the pool
    /// as `slots x this`, so the two modes are two different reservations and
    /// the plan says which one it made.
    public func expertTileStrideBytes() throws -> Int {
        try Self.widestExpertTileStride(blocks: blocks, verifiesTileDigests: verifiesTileDigests)
    }

    static func widestExpertTileStride(
        blocks: [DeepSeekV41BlockArtifact], verifiesTileDigests: Bool
    ) throws -> Int {
        var widest = 0
        for block in blocks {
            for projection in DeepSeekV41ExpertProjection.allCases {
                let stride = try block.expertTileStride(projection)
                let members = max(1, verifiesTileDigests ? 1 : membersPerTile(block))
                widest = max(widest, stride / members)
            }
        }
        guard widest > 0 else {
            throw DeepSeekV41Error.experts(
                "this artifact publishes no routed-expert tile stride")
        }
        return widest
    }

    /// What the run's retained host buffers hold now, pool by pool.
    public var hostRetainedNow: DeepSeekV41HostRetainedMemory {
        .measured(expertPool.retainedHost, scaleScratchBytes: scaleScratch.retainedBytes)
    }

    /// The most each retained pool has held at once during this run. Each is
    /// at most its term of ``hostRetainedMemory``.
    public var hostRetainedPeak: DeepSeekV41HostRetainedMemory {
        .measured(
            expertPool.peakRetainedHost, scaleScratchBytes: scaleScratch.peakRetainedBytes)
    }

    /// Experts to a published tile — two, everywhere this checkpoint publishes.
    private static func membersPerTile(_ block: DeepSeekV41BlockArtifact) -> Int {
        guard block.routedExpertCount > 0,
            let count = try? block.expertTileCount(.gate), count > 0
        else { return 1 }
        return max(1, block.routedExpertCount / count)
    }

    /// The routed-expert residency this run reserves: the slab's two arrays a
    /// projection as MLX allocates them, or the copying pool's
    /// `slots x stride`.
    public var expertPoolBudgetBytes: UInt64 {
        if slabPool != nil || perLayerSlabPool != nil { return slabReservedBytes }
        return (try? expertTileStrideBytes()).map {
            UInt64($0).multipliedReportingOverflow(
                by: UInt64(expertPool.slots)).partialValue
        } ?? 0
    }

    /// Hold these blocks — and, when the plan reached the globals rung, the
    /// output head — resident for the run.
    ///
    /// Called once, after the plan is accepted and before the first payload
    /// read, exactly as V4's pinned tier is.
    ///
    /// `residentExperts` names, per block, the projections whose every routed
    /// expert the plan holds. Their pools are made first, because a pinned
    /// block's routed source is built when the block is loaded below. A pool
    /// allocates each projection's slab the first time a pass asks for it and
    /// fills each expert the first time a pass routes to it, so installing
    /// reads nothing and the first passes pay the fill as ordinary reads.
    public func installPinnedTier(
        blocks pinned: Set<Int>, outputHead: Bool,
        residentExperts: [Int: Set<DeepSeekV41ExpertProjection>] = [:]
    ) throws {
        for (block, projections) in residentExperts.sorted(by: { $0.key < $1.key })
        where !projections.isEmpty {
            try cancellationCheck()
            guard block >= 0, block < blocks.count, blocks[block].routedExpertCount > 0 else {
                throw DeepSeekV41Error.artifact(
                    "the pin plan holds routed experts of block \(block), which this "
                        + "artifact has not")
            }
            let artifact = blocks[block]
            let members = Self.membersPerTile(artifact)
            var reserved: UInt64 = 0
            for projection in projections {
                let placement = try artifact.expert(0, projection: projection)
                guard let bytes = DeepSeekV41ResidentExperts.reservedBytes(
                    routedExpertCount: artifact.routedExpertCount, membersPerTile: members,
                    verifiesTileDigests: verifiesTileDigests,
                    packedBytes: placement.packedBytes, scaleBytes: placement.scaleBytes)
                else {
                    throw DeepSeekV41Error.configuration(
                        "block \(block)'s resident experts exceed UInt64.max")
                }
                reserved &+= bytes
            }
            let pool = try DeepSeekV41ExpertSlabPool(
                slotsPerProjection: DeepSeekV41ResidentExperts.slots(
                    routedExpertCount: artifact.routedExpertCount, membersPerTile: members,
                    verifiesTileDigests: verifiesTileDigests),
                membersPerTile: members,
                queueDepth: expertQueueDepth,
                fileAccess: fileAccess,
                verifiesTileDigests: verifiesTileDigests,
                readAccounting: readAccounting,
                phaseAccounting: phaseAccounting,
                readTimings: profile?.readTimings)
            pool.countingPhase = expertTileCountingPhase
            lock.lock()
            residentExpertPools[block] = pool
            residentExpertProjections[block] = projections
            residentExpertTierBytes &+= reserved
            lock.unlock()
        }
        for block in pinned.sorted() {
            try cancellationCheck()
            guard block >= 0, block < blocks.count else {
                throw DeepSeekV41Error.artifact(
                    "the pin plan names block \(block), which this artifact has not")
            }
            var blockMapped = 0
            let weights: DeepSeekV41BlockWeights
            if mapsCleanDenseWeights {
                weights = try withUnsafeMutablePointer(to: &blockMapped) { mappedPtr in
                    try loadBlock(
                        block,
                        mapsCleanFiles: true,
                        regions: denseRegions,
                        mappedBytes: mappedPtr)
                }
            } else {
                weights = try loadBlock(block)
            }
            lock.lock()
            pinnedBlocks[block] = weights
            pinnedTierBytes &+= blocks[block].pinnedResidentBytes
            pinnedMappedDenseBytes += blockMapped
            lock.unlock()
        }
        if outputHead {
            try cancellationCheck()
            // In `headWindowRows` windows, and not in one call: the reader
            // refuses a read wider than its own declared window, which is the
            // rule that keeps an unpinned pass from materializing 1.32 GB by
            // accident. Pinning is the one place that legitimately wants the
            // whole table, and it says so by asking for it a window at a time
            // and concatenating -- so the peak while the tier fills is one
            // window above the table, not two tables.
            let table = try measuringPhase(
                phaseAccounting,
                excludingGPUBoundaryFrom: phaseAccounting.recordOutputHeadRead(nanoseconds:)
            ) { () throws -> MLXArray in
                var windows = [MLXArray]()
                var first = 0
                while first < config.vocabularySize {
                    try cancellationCheck()
                    let count = Swift.min(headWindowRows, config.vocabularySize - first)
                    windows.append(
                        try global.loadRows(
                            .head, first: first, count: count,
                            cancellationCheck: cancellationCheck))
                    first += count
                }
                let joined = concatenated(windows, axis: 0)
                joined.eval()
                return joined
            }
            lock.lock()
            pinnedHead = table
            pinnedTierBytes &+= UInt64(
                config.vocabularySize * config.hiddenSize * 2)
            lock.unlock()
        }
    }

    public var pinnedResidentBytes: UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return pinnedTierBytes
    }

    public var pinnedBlockCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return pinnedBlocks.count
    }

    public var pinsOutputHead: Bool {
        lock.lock()
        defer { lock.unlock() }
        return pinnedHead != nil
    }

    /// What the whole-projection expert pools reserve, priced exactly as the
    /// plan priced them. Zero when the plan holds none.
    public var residentExpertBytes: UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return residentExpertTierBytes
    }

    /// How many (block, projection) parts are held whole.
    public var residentExpertPartCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return residentExpertProjections.values.reduce(0) { $0 + $1.count }
    }

    /// What the slab arrays of the held parts occupy now: each projection's
    /// slab is allocated the first time a pass asks for it.
    public var residentExpertAllocatedBytes: UInt64 {
        lock.lock()
        let pools = Array(residentExpertPools.values)
        lock.unlock()
        return pools.reduce(UInt64(0)) { $0 &+ $1.allocatedBytes }
    }

    private var allResidentPools: [DeepSeekV41ExpertSlabPool] {
        lock.lock()
        defer { lock.unlock() }
        return Array(residentExpertPools.values)
    }

    /// Whether the routed gather reads a slab in place rather than stacks
    /// copied out of the pool. A slab run has no gather operands to price.
    public var usesExpertSlab: Bool { slabPool != nil || perLayerSlabPool != nil }

    /// Whether the routed gather uses the Layer 2 per-layer SLRU slab pool.
    public var usesPerLayerExpertSlab: Bool { perLayerSlabPool != nil }

    /// Bytes of pinned dense FP8 matrices backed by clean read-only `mmap`
    /// (``CleanFileMapping``) outside dirty `phys_footprint`.
    public var mappedResidentBytes: Int {
        lock.lock()
        defer { lock.unlock() }
        return pinnedMappedDenseBytes
    }

    /// Whether the Layer 2 per-layer slab pool bypasses OS file cache on primary FDs.
    public var expertsBypassFileCache: Bool { perLayerSlabPool?.bypassesFileCache ?? false }

    /// Whether the Layer 2 per-layer slab pool enables Dual-FD Selective UBC Victim Cache.
    public var expertsUseUBCVictimCache: Bool { perLayerSlabPool?.usesUBCVictimCache ?? false }

    /// Dual-FD Selective UBC Victim Cache telemetry when using the Layer 2
    /// per-layer slab pool; `nil` otherwise.
    public var ubcVictimCacheStats: UBCVictimCacheStats? {
        perLayerSlabPool?.ubcVictimCacheStats
    }

    /// Wires pinned dense clean mappings and/or Layer 2 per-layer expert slabs
    /// in physical memory via Layer 1 ``MemoryLock``, or unwires them.
    @discardableResult
    public func setLocksResidentWeights(
        _ locks: Bool, calls: MemoryLockCalls = .system
    ) throws -> MemoryLockOutcome? {
        if !locks {
            for region in denseRegions.regions { region.unlock() }
            lock.lock()
            denseWeightLock = nil
            lock.unlock()
            _ = try perLayerSlabPool?.setLocksSlabs(false, calls: calls)
            return nil
        }
        let regions = denseRegions.regions
        let denseOutcome: MemoryLockOutcome? =
            regions.isEmpty ? nil : MemoryLock.lock(regions, calls: calls)
        lock.lock()
        denseWeightLock = denseOutcome
        lock.unlock()
        let slabOutcome = try perLayerSlabPool?.setLocksSlabs(
            true, calls: calls, alongsideLockedBytes: denseOutcome?.lockedBytes ?? 0)
        return MemoryLock.merged(denseOutcome, slabOutcome)
    }

    /// Combined physical-memory lock status of pinned dense mappings and Layer 2
    /// per-layer expert slabs.
    public var weightLockOutcome: MemoryLockOutcome? {
        lock.lock()
        let dense = denseWeightLock
        lock.unlock()
        let liveDense = dense.map {
            MemoryLock.state(
                of: denseRegions.regions, error: $0.error, memlockLimitBytes: $0.memlockLimitBytes)
        }
        return MemoryLock.merged(liveDense, perLayerSlabPool?.lockOutcome)
    }

    /// What one block's read-ahead holds at most: the widest dense read of a
    /// block this run streams. The plan prices it as its own term.
    public var widestStreamedDenseReadBytes: UInt64 {
        lock.lock()
        let pinned = Set(pinnedBlocks.keys)
        lock.unlock()
        return blocks.indices.filter { !pinned.contains($0) }
            .map { blocks[$0].denseReadBytesPerPass }.max() ?? 0
    }

    /// How many streamed blocks ahead of the current one have their dense
    /// tensors read while it computes: 1, or 0 for none. Set before the first
    /// pass, from the plan: a budget that cannot hold the term runs with 0.
    public var denseReadAheadDepth: Int {
        get {
            lock.lock()
            defer { lock.unlock() }
            return readAheadDepth
        }
        set {
            lock.lock()
            readAheadDepth = max(0, min(1, newValue))
            lock.unlock()
        }
    }

    /// The slab's width, or nil for the copying pool.
    public var expertSlabSlotsPerProjection: Int? {
        perLayerSlabPool?.width ?? slabPool?.slotsPerProjection
    }

    /// Tiles the pool read, and tiles a caller found already resident, with
    /// the whole-projection pools' reads and hits added in.
    public var expertTileReads: Int {
        allResidentPools.reduce(
            perLayerSlabPool?.tileReads ?? slabPool?.tileReads ?? expertPool.tileReads
        ) { $0 + $1.tileReads }
    }
    public var expertTileHits: Int {
        allResidentPools.reduce(
            perLayerSlabPool?.tileHits ?? slabPool?.tileHits ?? expertPool.tileHits
        ) { $0 + $1.tileHits }
    }

    /// The whole-projection pools' own reads and hits, apart from the shared
    /// pool's: after the first touch of each expert every request is a hit.
    public var residentExpertTileCounts: DeepSeekV41ExpertTileCounts {
        allResidentPools.reduce(DeepSeekV41ExpertTileCounts()) {
            DeepSeekV41ExpertTileCounts(reads: $0.reads + $1.tileReads, hits: $0.hits + $1.tileHits)
        }
    }

    /// How the copying pool came by its host buffers: entry buffers allocated
    /// and taken from its free list, and copied-stack buffers allocated and
    /// reused. All zero on a slab run, which uses neither.
    ///
    /// The line ends with what the run kept between reads: the planned cap,
    /// the most each pool held, and what they hold now, so an arm shows the
    /// retained bytes beside the plan that priced them.
    public var expertPoolHostBufferLine: String {
        "expert pool host buffers: entries \(expertPool.tileBufferAllocations) allocated, "
            + "\(expertPool.tileBufferReuses) reused; stacks "
            + "\(expertPool.stackScratchAllocations) allocated, "
            + "\(expertPool.stackScratchReuses) reused; retained at most "
            + "\(hostRetainedMemory.totalBytes) B planned, "
            + "\(hostRetainedPeak.totalBytes) B peak, \(hostRetainedNow.totalBytes) B now"
    }

    /// The phase the pool counts its reads and hits against. See
    /// ``DeepSeekV41ExpertCountingPhase``.
    public var expertTileCountingPhase: DeepSeekV41ExpertCountingPhase {
        get {
            perLayerSlabPool?.countingPhase ?? slabPool?.countingPhase ?? expertPool.countingPhase
        }
        set {
            expertPool.countingPhase = newValue
            slabPool?.countingPhase = newValue
            perLayerSlabPool?.countingPhase = newValue
            for pool in allResidentPools { pool.countingPhase = newValue }
        }
    }

    /// ``expertTileReads`` and ``expertTileHits`` counted in one phase.
    public func expertTileCounts(
        _ phase: DeepSeekV41ExpertCountingPhase
    ) -> DeepSeekV41ExpertTileCounts {
        let shared =
            perLayerSlabPool?.tileCounts(phase) ?? slabPool?.tileCounts(phase)
            ?? expertPool.tileCounts(phase)
        return allResidentPools.reduce(shared) {
            let counts = $1.tileCounts(phase)
            return DeepSeekV41ExpertTileCounts(
                reads: $0.reads + counts.reads, hits: $0.hits + counts.hits)
        }
    }

    /// One expert's packed and scale runs for each projection, the same in
    /// every block, and the experts a tile holds. A slab holds one geometry a
    /// projection, so a checkpoint whose blocks disagree is refused here,
    /// before anything is allocated.
    static func slabGeometry(
        blocks: [DeepSeekV41BlockArtifact], verifiesTileDigests: Bool
    ) throws -> (
        projections: [(packedBytes: Int, scaleBytes: Int)], membersPerTile: Int,
        membersPerSlot: Int
    ) {
        guard let first = blocks.first else {
            throw DeepSeekV41Error.experts("a slab pool needs at least one block")
        }
        var projections = [(packedBytes: Int, scaleBytes: Int)]()
        var members: Int?
        for projection in DeepSeekV41ExpertProjection.allCases {
            let reference = try first.expert(0, projection: projection)
            for block in blocks {
                let placement = try block.expert(0, projection: projection)
                let tiles = try block.expertTileCount(projection)
                guard placement.rows == reference.rows,
                    placement.columns == reference.columns,
                    placement.packedBytes == reference.packedBytes,
                    placement.scaleBytes == reference.scaleBytes,
                    tiles > 0, block.routedExpertCount % tiles == 0
                else {
                    throw DeepSeekV41Error.experts(
                        "\(block.unitID)'s \(projection.rawValue) experts differ in geometry "
                            + "from \(first.unitID)'s; one slab cannot hold both")
                }
                let perTile = block.routedExpertCount / tiles
                if let members, members != perTile {
                    throw DeepSeekV41Error.experts(
                        "\(block.unitID) puts \(perTile) experts in a tile, not \(members); "
                            + "one slab cannot hold both")
                }
                members = perTile
            }
            projections.append((packedBytes: reference.packedBytes, scaleBytes: reference.scaleBytes))
        }
        let perTile = max(1, members ?? 1)
        return (
            projections: projections, membersPerTile: perTile,
            membersPerSlot: verifiesTileDigests ? perTile : 1)
    }

    /// Drop every resident byte. A run that finished must not still hold them.
    public func release() {
        finishPendingStage(keeping: nil)
        for region in denseRegions.regions { region.unlock() }
        denseRegions.removeAll()
        lock.lock()
        pinnedBlocks.removeAll(keepingCapacity: false)
        pinnedHead = nil
        finalNorm = nil
        engramRows = Array(repeating: [:], count: config.engramLayerIDs.count)
        pinnedTierBytes = 0
        pinnedMappedDenseBytes = 0
        denseWeightLock = nil
        let residentPools = Array(residentExpertPools.values)
        residentExpertPools.removeAll(keepingCapacity: false)
        residentExpertProjections.removeAll(keepingCapacity: false)
        residentExpertTierBytes = 0
        lock.unlock()
        for pool in residentPools { pool.shutdown() }
        expertPool.shutdown()
        slabPool?.shutdown()
        perLayerSlabPool?.shutdown()
        scaleScratch.release()
    }

    // MARK: - DeepSeekV41WeightSource

    public func embeddingRows(_ tokens: [Int]) throws -> MLXArray {
        try measuringPhase(
            phaseAccounting,
            excludingGPUBoundaryFrom: phaseAccounting.recordDeterministicRead(nanoseconds:)
        ) {
            try DeepSeekV41Embedding.rows(
                for: tokens, from: global, cancellationCheck: cancellationCheck)
        }
    }

    public func finalNormWeight() throws -> MLXArray {
        lock.lock()
        if let finalNorm {
            lock.unlock()
            return finalNorm
        }
        lock.unlock()
        let weight = try global.loadVector(
            .finalNorm, cancellationCheck: cancellationCheck)
        lock.lock()
        finalNorm = weight
        lock.unlock()
        return weight
    }

    /// The logits, in row windows whether the head is resident or not.
    ///
    /// Pinning changes where a window comes *from* — a slice of the resident
    /// table instead of a read — and not how wide it is, and that is
    /// deliberate. `ParallelHead.forward` is `F.linear(x.float(),
    /// weight.float())`, so a pinned bfloat16 table handed to it whole is cast
    /// to float32 whole: **2.65 GB of transient on every pass**, which is a
    /// larger allocation than the residency it was supposed to be saving. A
    /// 4,096-row window casts 84 MB instead, and phase 1 asserted that the
    /// windowed and whole forms produce the identical tensor, so the choice
    /// costs no arithmetic.
    public func logits(normalized: MLXArray) throws -> MLXArray {
        lock.lock()
        let resident = pinnedHead
        lock.unlock()
        if let resident {
            return try DeepSeekV41Head.streamedLogits(
                normalized: normalized,
                vocabularySize: config.vocabularySize,
                windowRows: headWindowRows,
                boundsLiveWindows: boundsLiveOperands,
                cancellationCheck: cancellationCheck,
                phaseAccounting: phaseAccounting
            ) { first, count in
                self.readAccounting.recordPinnedServed(
                    UInt64(count * self.config.hiddenSize * 2))
                return resident[first..<(first + count), 0...]
            }
        }
        return try DeepSeekV41Head.streamedLogits(
            normalized: normalized,
            artifact: global,
            vocabularySize: config.vocabularySize,
            windowRows: headWindowRows,
            boundsLiveWindows: boundsLiveOperands,
            readsNextWindowAhead: headReadsNextWindowAhead,
            cancellationCheck: cancellationCheck,
            phaseAccounting: phaseAccounting)
    }

    /// Whether the head walk reads its next window while it multiplies this
    /// one (``DeepSeekV41Head/WindowReadAhead``): when the run holds the dense
    /// read-ahead term and the term is at least one head window wide. The term
    /// is idle while the head is walked, since a pass's first block is never
    /// read ahead, so the window in flight is inside what the plan already
    /// holds; a run without the term walks the head as before.
    public var headReadsNextWindowAhead: Bool {
        let window = UInt64(headWindowRows) * UInt64(config.hiddenSize)
            * UInt64(DeepSeekV41PlainDType.bfloat16.byteWidth)
        return denseReadAheadDepth > 0 && widestStreamedDenseReadBytes >= window
    }

    public func withBlock<R>(
        _ index: Int, _ body: (DeepSeekV41BlockWeights) throws -> R
    ) throws -> R {
        try withBlock(index, outputDownSource: false, body)
    }

    /// Both pinned and streamed blocks carry `attn.wo_a` as `outputDownSource`
    /// (`BlockFP8Weights`) without pre-materializing a bfloat16 `outputDown`
    /// copy.
    public func withBlock<R>(
        _ index: Int, outputDownSource: Bool, _ body: (DeepSeekV41BlockWeights) throws -> R
    ) throws -> R {
        _ = outputDownSource
        lock.lock()
        let held = pinnedBlocks[index]
        lock.unlock()
        if let held {
            phaseAccounting.recordPinnedServed()
            readAccounting.recordPinnedServed(blocks[index].denseReadBytesPerPass)
            return try body(held)
        }
        // Streamed: read the block's dense tensors as one unit, run, and let
        // them go. `autoreleasepool` and the scope together are what make the
        // release happen before the next block's read starts. With read-ahead
        // the next streamed block's tensors are read beside this one's run,
        // and this block's load takes what the previous one staged for it.
        return try autoreleasepool {
            if hasPendingStage {
                // The wait for the read-ahead is this block's dense read, as
                // far as the pass's thread is concerned.
                measuringPhase(
                    phaseAccounting,
                    excludingGPUBoundaryFrom: phaseAccounting.recordDeterministicRead(
                        nanoseconds:)
                ) {
                    let started = profile == nil ? 0 : MonotonicClock.now()
                    finishPendingStage(keeping: index)
                    profile?.carve(
                        .denseReadAheadWait, nanoseconds: MonotonicClock.now() &- started)
                }
            }
            let weights: DeepSeekV41BlockWeights
            do {
                defer { blocks[index].discardStagedTensors() }
                weights = try loadBlock(index)
            }
            startStage(after: index)
            defer { DeepSeekV4TransientMemory.reclaim() }
            return try body(weights)
        }
    }

    private var hasPendingStage: Bool {
        lock.lock()
        defer { lock.unlock() }
        return pendingStage != nil
    }

    /// Wait for the read-ahead in flight, if any. Its tensors stay staged for
    /// the load of `keeping`; staged for any other block, they are freed.
    private func finishPendingStage(keeping block: Int?) {
        lock.lock()
        let pending = pendingStage
        pendingStage = nil
        lock.unlock()
        guard let pending else { return }
        pending.done.wait()
        if pending.block != block { blocks[pending.block].discardStagedTensors() }
    }

    /// Start reading the next streamed block after `index`, within this pass.
    /// The next pass's first block is not read ahead: a chat that stops after
    /// this pass would hold it while it waits for the user.
    private func startStage(after index: Int) {
        lock.lock()
        let depth = readAheadDepth
        var next = index + 1
        while next < blocks.count, pinnedBlocks[next] != nil { next += 1 }
        guard depth > 0, next < blocks.count, pendingStage == nil else {
            lock.unlock()
            return
        }
        let done = DispatchGroup()
        pendingStage = (next, done)
        lock.unlock()
        let block = blocks[next]
        let check = cancellationCheck
        let profile = self.profile
        done.enter()
        readAheadQueue.async {
            defer { done.leave() }
            let started = MonotonicClock.now()
            // A failure leaves nothing staged; the load reads the block
            // itself and meets the error on the pass's thread.
            let bytes = (try? block.stageDenseTensors(cancellationCheck: check)) ?? 0
            profile?.recordStagedRead(
                bytes: bytes, nanoseconds: MonotonicClock.now() &- started)
        }
    }

    /// Issue the token's Engram page reads before block 0.
    ///
    /// One batch per Engram block, one read per *distinct* 4 KiB page — the
    /// `.engrampage` layout co-locates a row's 256 values and its own eight
    /// exponents in one page, so a row is one read and fifteen rows can share
    /// one. The addresses depend only on token ids, so this is issued before
    /// any compute starts: block 1's rows have one block to hide behind and
    /// block 14's have thirteen.
    public func prefetchEngramRows(_ rows: [[[Int]]]) throws {
        guard rows.count == config.engramLayerIDs.count else {
            throw DeepSeekV41Error.engram(
                "the pass presented rows for \(rows.count) Engram blocks; this "
                    + "checkpoint has \(config.engramLayerIDs.count)")
        }
        var loaded = [[UInt64: EngramRowPageContainer.Row]]()
        loaded.reserveCapacity(rows.count)
        for (ordinal, blockID) in config.engramLayerIDs.enumerated() {
            try cancellationCheck()
            let wanted = Array(Set(rows[ordinal].flatMap { $0 }.map(UInt64.init))).sorted()
            guard !wanted.isEmpty else {
                loaded.append([:])
                continue
            }
            let started = MonotonicClock.now()
            let read = try blocks[blockID].engramRows(wanted)
            phaseAccounting.recordEngramPageRead(
                nanoseconds: MonotonicClock.nanoseconds(
                    MonotonicClock.seconds(since: started)),
                pages: wanted.count)
            var bytes = UInt64Accounting.SaturatingSum()
            for row in read { bytes.add(UInt64(row.values.count + row.scales.count)) }
            readAccounting.recordDeterministic(bytes.value)
            var table = [UInt64: EngramRowPageContainer.Row]()
            table.reserveCapacity(read.count)
            for row in read { table[row.row] = row }
            loaded.append(table)
        }
        lock.lock()
        engramRows = loaded
        lock.unlock()
    }

    // MARK: - Loading one block

    /// Read one block's dense tensors. See ``measuringBlockRead(_:_:)`` for
    /// how the matrix adoptions inside keep their own term.
    private func loadBlock(
        _ index: Int,
        mapsCleanFiles: Bool = false,
        regions: RegionCollector? = nil,
        mappedBytes: UnsafeMutablePointer<Int>? = nil
    ) throws -> DeepSeekV41BlockWeights {
        // The scale expansions inside these loads report to the run's
        // accounting as a contained term of the deterministic read, and
        // expand into the run's own scratch.
        try BlockFP8ScaleExpansion.$scratch.withValue(scaleScratch) {
            try BlockFP8ScaleExpansion.$observer.withValue(phaseAccounting) {
                try loadBlockMeasured(
                    index, mapsCleanFiles: mapsCleanFiles, regions: regions,
                    mappedBytes: mappedBytes)
            }
        }
    }

    private func loadBlockMeasured(
        _ index: Int,
        mapsCleanFiles: Bool = false,
        regions: RegionCollector? = nil,
        mappedBytes: UnsafeMutablePointer<Int>? = nil
    ) throws -> DeepSeekV41BlockWeights {
        let artifact = blocks[index]
        return try measuringBlockRead(phaseAccounting) {
            func matrix(_ name: DeepSeekV41BlockMatrix) throws -> BlockFP8Weights {
                try artifact.loadBlockFP8(
                    name, verifyDigest: verifiesTileDigests,
                    phaseAccounting: phaseAccounting,
                    mapsCleanFiles: mapsCleanFiles,
                    regions: regions,
                    mappedBytes: mappedBytes,
                    cancellationCheck: cancellationCheck)
            }
            func optionalMatrix(_ name: DeepSeekV41BlockMatrix) throws -> BlockFP8Weights? {
                artifact.contains(name) ? try matrix(name) : nil
            }
            func vector(_ name: DeepSeekV41BlockVector) throws -> MLXArray {
                try artifact.loadVector(name, cancellationCheck: cancellationCheck)
            }
            func optionalVector(_ name: DeepSeekV41BlockVector) throws -> MLXArray? {
                artifact.contains(name) ? try vector(name) : nil
            }

            readAccounting.recordDeterministic(artifact.denseReadBytesPerPass)
            let hyper = try DeepSeekV41DenseBlock.HyperWeights(
                artifact: artifact, cancellationCheck: cancellationCheck)
            // `attn.wo_a` stays in its published Block-FP8 [32, 32] form on
            // both pinned and streamed blocks (clean-mapped when pinned with
            // `mapsCleanFiles`). The native decode chain reads `outputDownSource`
            // directly through `v41p_grouped_matvec_block_fp8`; MLX prefill and
            // `MINIRUN_V41_NATIVE_CHAIN=0` fallback lazily dequantize it per
            // block without retaining a 67.11 MB bfloat16 copy on pinned blocks.
            let outputDownSource = try matrix(.attentionOutputDown)
            let attention = DeepSeekV41AttentionWeights(
                sink: try vector(.attentionSink),
                queryDown: try matrix(.attentionQueryDown),
                queryNorm: try vector(.attentionQueryNorm),
                queryUp: try matrix(.attentionQueryUp),
                keyValue: try matrix(.attentionKeyValue),
                keyValueNorm: try vector(.attentionKeyValueNorm),
                outputDown: nil,
                outputUp: try matrix(.attentionOutputUp),
                compressorKeyValue: try optionalVector(.compressorKeyValue),
                compressorGate: try optionalVector(.compressorGate),
                compressorNorm: try optionalVector(.compressorNorm),
                indexerKey: try optionalVector(.indexerKey),
                indexerKeyNorm: try optionalVector(.indexerKeyNorm),
                indexerQueryUp: try optionalMatrix(.indexerQueryUp),
                indexerWeights: try optionalVector(.indexerWeights),
                outputDownSource: outputDownSource)

            var engram: DeepSeekV41BlockWeights.Engram?
            if let ordinal = config.engramLayerIDs.firstIndex(of: index) {
                engram = DeepSeekV41BlockWeights.Engram(
                    keyValue: try matrix(.engramKeyValue),
                    queryWeight: try vector(.engramQuery),
                    keyWeight: try vector(.engramKey),
                    rowProvider: EngramRows(artifact: self, ordinal: ordinal))
            }

            let shared: any DeepSeekV41ProjectionScopedSource
            if let perLayerSlabPool {
                shared = DeepSeekV41PerLayerSlabSource(
                    artifact: artifact, layer: index, pool: perLayerSlabPool,
                    operandGuard: cancellationCheck)
            } else if let slabPool {
                shared = DeepSeekV41SlabExpertSource(
                    artifact: artifact, pool: slabPool, operandGuard: cancellationCheck)
            } else {
                shared = DeepSeekV41PooledExpertSource(
                    artifact: artifact, pool: expertPool,
                    adoptsOperands: adoptsExpertOperands,
                    // Three calls a token per block, which is the finest
                    // cadence a budget check has inside a prefill: the runner's
                    // own sampler only sees block boundaries, and a block
                    // boundary is measured *after* the block's weights and
                    // operands have been released. See the 2026-09-11 append to
                    // the phase 3 record, §"Why the runner did not stop first".
                    operandGuard: cancellationCheck)
            }
            lock.lock()
            let residentPool = residentExpertPools[index]
            let residentProjections = residentExpertProjections[index] ?? []
            lock.unlock()
            let routedExperts: DeepSeekV41RoutedExpertSource
            if let residentPool, !residentProjections.isEmpty {
                routedExperts = DeepSeekV41SplitExpertSource(
                    resident: DeepSeekV41SlabExpertSource(
                        artifact: artifact, pool: residentPool, operandGuard: cancellationCheck),
                    residentProjections: residentProjections,
                    streamed: shared)
            } else {
                routedExperts = shared
            }

            return DeepSeekV41BlockWeights(
                hyper: hyper,
                attention: attention,
                gateWeight: try vector(.gateWeight),
                gateBias: try vector(.gateBias),
                sharedGate: try matrix(.sharedExpertGate),
                sharedDown: try matrix(.sharedExpertDown),
                sharedUp: try matrix(.sharedExpertUp),
                experts: routedExperts,
                engram: engram)
        }
    }

    /// The rows one Engram module reads, out of what
    /// ``prefetchEngramRows(_:)`` brought in before block 0.
    ///
    /// A row that is missing is a refusal and not a zero row: the addresses
    /// were computed from token ids the pass already validated, so a miss means
    /// the prefetch and the operator disagree about which token they are on,
    /// and 24 zero rows would be a plausible-looking wrong answer.
    private struct EngramRows: DeepSeekV41EngramRowProvider {
        let artifact: DeepSeekV41ModelArtifact
        let ordinal: Int

        func rows(_ indices: [Int]) throws -> (values: MLXArray, scales: MLXArray) {
            artifact.lock.lock()
            let table = artifact.engramRows.indices.contains(ordinal)
                ? artifact.engramRows[ordinal] : [:]
            artifact.lock.unlock()
            var values = [UInt8]()
            var scales = [UInt8]()
            var valueWidth = 0
            var scaleWidth = 0
            values.reserveCapacity(indices.count * 256)
            for index in indices {
                guard index >= 0, let row = table[UInt64(index)] else {
                    throw DeepSeekV41Error.engram(
                        "Engram block \(ordinal) asked for row \(index), which this "
                            + "token's page reads did not bring in")
                }
                if valueWidth == 0 {
                    valueWidth = row.values.count
                    scaleWidth = row.scales.count
                }
                guard row.values.count == valueWidth, row.scales.count == scaleWidth else {
                    throw DeepSeekV41Error.engram(
                        "Engram block \(ordinal) read rows of two different widths")
                }
                values.append(contentsOf: row.values)
                scales.append(contentsOf: row.scales)
            }
            return (
                MLXArray(values, [indices.count, valueWidth]),
                MLXArray(scales, [indices.count, scaleWidth])
            )
        }
    }
}

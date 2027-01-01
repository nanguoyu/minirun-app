import Foundation
import MinirunKit
import ModelAdapters

/// The byte figures of one Qwen4 container that the memory plan prices,
/// every one of them read from the manifest (``init(manifest:config:)``).
///
/// "Layer dense" is what the runner reads of each layer's stream: every
/// `layer_dense` tensor except A's stored n-gram constants and the 2-byte
/// `weight_scale`, which the builder checked and the runner never reads
/// (280 + 2 B in A, nothing in B).
public struct Qwen4ByteCensus: Codable, Equatable, Sendable {
    public var layers: Int
    public var expertsPerToken: Int
    public var routedExperts: Int
    public var layerDenseBytes: UInt64
    /// The widest one layer's dense working set (A's and B's PLE layer).
    public var largestLayerDenseBytes: UInt64
    public var finalMixerBytes: UInt64
    public var headBytes: UInt64
    public var headTileBytes: UInt64
    /// One token's embedding row: packed, scales and biases.
    public var embeddingRowBytes: UInt64
    public var ngramPageBytes: UInt64
    public var ngramHeads: Int
    public var routedExpertBytes: UInt64
    /// One expert's three projections, one tile each.
    public var expertBytes: UInt64
    /// The widest single tile (B's 5-bit down is wider than its gate and up).
    public var largestExpertTileBytes: UInt64
    public var mtpDenseBytes: UInt64
    public var mtpExpertBytes: UInt64
    /// One expert's gate, up and down tiles, as a held slot stores them
    /// (``Qwen4ExpertTileBytes``); the same in every layer. Empty when the
    /// census was stated without them, and then a held slot is priced at
    /// ``expertBytes`` with no allocator rounding.
    public var expertTiles: [Qwen4ExpertTileBytes]
    /// What a resident model maps clean and read-only from the container
    /// instead of reading into memory of its own, by class
    /// (``Qwen4CleanMappingCensus``): outside the process's footprint, so a
    /// plan does not charge it to the budget (``Qwen4MemoryPlan/mappedResidentBytes``).
    /// ``Qwen4CleanMappingCensus/none`` for a container on removable or
    /// external storage, or with the mapping off: every pinned byte priced.
    public var cleanMapping: Qwen4CleanMappingCensus
    /// One MTP expert's gate, up and down tiles, as a held slot stores them
    /// (``Qwen4ExpertTileBytes``); empty when the container carries no MTP head
    /// or the census was stated without separate MTP tile geometry.
    public var mtpExpertTiles: [Qwen4ExpertTileBytes]
    /// One MTP expert's three projections, one tile each; 0 falls back to
    /// ``expertBytes``.
    public var mtpSingleExpertBytes: UInt64
    /// The widest single tile of an MTP expert; 0 falls back to
    /// ``largestExpertTileBytes``.
    public var mtpLargestExpertTileBytes: UInt64

    public init(
        layers: Int, expertsPerToken: Int, routedExperts: Int, layerDenseBytes: UInt64,
        largestLayerDenseBytes: UInt64, finalMixerBytes: UInt64, headBytes: UInt64,
        headTileBytes: UInt64, embeddingRowBytes: UInt64, ngramPageBytes: UInt64, ngramHeads: Int,
        routedExpertBytes: UInt64, expertBytes: UInt64, largestExpertTileBytes: UInt64,
        mtpDenseBytes: UInt64, mtpExpertBytes: UInt64, expertTiles: [Qwen4ExpertTileBytes] = [],
        cleanMapping: Qwen4CleanMappingCensus = .none,
        mtpExpertTiles: [Qwen4ExpertTileBytes] = [],
        mtpSingleExpertBytes: UInt64 = 0,
        mtpLargestExpertTileBytes: UInt64 = 0
    ) {
        self.expertTiles = expertTiles
        self.cleanMapping = cleanMapping
        self.mtpExpertTiles = mtpExpertTiles
        self.mtpSingleExpertBytes = mtpSingleExpertBytes
        self.mtpLargestExpertTileBytes = mtpLargestExpertTileBytes
        self.layers = layers
        self.expertsPerToken = expertsPerToken
        self.routedExperts = routedExperts
        self.layerDenseBytes = layerDenseBytes
        self.largestLayerDenseBytes = largestLayerDenseBytes
        self.finalMixerBytes = finalMixerBytes
        self.headBytes = headBytes
        self.headTileBytes = headTileBytes
        self.embeddingRowBytes = embeddingRowBytes
        self.ngramPageBytes = ngramPageBytes
        self.ngramHeads = ngramHeads
        self.routedExpertBytes = routedExpertBytes
        self.expertBytes = expertBytes
        self.largestExpertTileBytes = largestExpertTileBytes
        self.mtpDenseBytes = mtpDenseBytes
        self.mtpExpertBytes = mtpExpertBytes
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        layers = try container.decode(Int.self, forKey: .layers)
        expertsPerToken = try container.decode(Int.self, forKey: .expertsPerToken)
        routedExperts = try container.decode(Int.self, forKey: .routedExperts)
        layerDenseBytes = try container.decode(UInt64.self, forKey: .layerDenseBytes)
        largestLayerDenseBytes = try container.decode(UInt64.self, forKey: .largestLayerDenseBytes)
        finalMixerBytes = try container.decode(UInt64.self, forKey: .finalMixerBytes)
        headBytes = try container.decode(UInt64.self, forKey: .headBytes)
        headTileBytes = try container.decode(UInt64.self, forKey: .headTileBytes)
        embeddingRowBytes = try container.decode(UInt64.self, forKey: .embeddingRowBytes)
        ngramPageBytes = try container.decode(UInt64.self, forKey: .ngramPageBytes)
        ngramHeads = try container.decode(Int.self, forKey: .ngramHeads)
        routedExpertBytes = try container.decode(UInt64.self, forKey: .routedExpertBytes)
        expertBytes = try container.decode(UInt64.self, forKey: .expertBytes)
        largestExpertTileBytes = try container.decode(UInt64.self, forKey: .largestExpertTileBytes)
        mtpDenseBytes = try container.decode(UInt64.self, forKey: .mtpDenseBytes)
        mtpExpertBytes = try container.decode(UInt64.self, forKey: .mtpExpertBytes)
        expertTiles =
            try container.decodeIfPresent([Qwen4ExpertTileBytes].self, forKey: .expertTiles) ?? []
        cleanMapping =
            try container.decodeIfPresent(Qwen4CleanMappingCensus.self, forKey: .cleanMapping)
            ?? .none
        mtpExpertTiles =
            try container.decodeIfPresent([Qwen4ExpertTileBytes].self, forKey: .mtpExpertTiles)
            ?? []
        mtpSingleExpertBytes =
            try container.decodeIfPresent(UInt64.self, forKey: .mtpSingleExpertBytes) ?? 0
        mtpLargestExpertTileBytes =
            try container.decodeIfPresent(UInt64.self, forKey: .mtpLargestExpertTileBytes) ?? 0
    }

    public init(manifest: Qwen4Manifest, config: Qwen4Config) throws {
        var perLayer = [String: UInt64]()
        var families = [String: UInt64]()
        for tensor in manifest.tensors.values {
            families[tensor.family, default: 0] += UInt64(tensor.bytes)
            if tensor.family == "layer_dense", !tensor.name.contains(".ple_embedding.") {
                perLayer[tensor.unit, default: 0] += UInt64(tensor.bytes)
            }
        }
        let head = try manifest.tileFile(unit: "global00", kind: "head")
        let embedding = try manifest.module(config.layout.textPrefix + "embed_tokens")
        let vocabulary = UInt64(embedding.weight.shape[0])
        var strides = [UInt64]()
        var tiles = [Qwen4ExpertTileBytes]()
        for projection in ["gate", "up", "down"] {
            let (path, stated) = try manifest.expertProjectionTile(unit: "layer00", kind: projection)
            strides.append(UInt64(stated.tileStride))
            let tile = Qwen4ExpertTileBytes(
                packedBytes: UInt64(stated.rows * stated.cols * stated.bits / 8),
                scaleBytes: UInt64(stated.rows * (stated.cols / stated.groupSize) * 2))
            guard tile.tileBytes == UInt64(stated.tileStride) else {
                throw Qwen4Error.artifact(
                    "\(path): a \(stated.tileStride)-byte tile is not \(tile.packedBytes) "
                        + "packed and twice \(tile.scaleBytes) scale bytes")
            }
            // A held slot is one shape in every layer.
            for layer in 1..<config.numberOfLayers {
                let (otherPath, theirs) = try manifest.expertProjectionTile(
                    unit: Qwen4Manifest.layerUnit(layer), kind: projection)
                guard theirs.rows == stated.rows,
                    theirs.cols == stated.cols, theirs.bits == stated.bits,
                    theirs.groupSize == stated.groupSize, theirs.tileStride == stated.tileStride
                else {
                    throw Qwen4Error.artifact(
                        "\(otherPath)'s \(projection) tiles are not layer 0's shape")
                }
            }
            tiles.append(tile)
        }
        let carriesMTP = Self.carriesMTPHead(manifest)
        var mtpStrides = [UInt64]()
        var mtpTiles = [Qwen4ExpertTileBytes]()
        if carriesMTP, let mtpUnit = manifest.mtpUnits.first {
            for projection in ["gate", "up", "down"] {
                let (path, stated) = try manifest.expertProjectionTile(
                    unit: mtpUnit, kind: projection)
                mtpStrides.append(UInt64(stated.tileStride))
                let tile = Qwen4ExpertTileBytes(
                    packedBytes: UInt64(stated.rows * stated.cols * stated.bits / 8),
                    scaleBytes: UInt64(stated.rows * (stated.cols / stated.groupSize) * 2))
                guard tile.tileBytes == UInt64(stated.tileStride) else {
                    throw Qwen4Error.artifact(
                        "\(path): a \(stated.tileStride)-byte tile is not \(tile.packedBytes) "
                            + "packed and twice \(tile.scaleBytes) scale bytes")
                }
                mtpTiles.append(tile)
            }
        }
        self.init(
            layers: config.numberOfLayers, expertsPerToken: config.expertsPerToken,
            routedExperts: config.routedExpertCount,
            layerDenseBytes: perLayer.values.reduce(0, +),
            largestLayerDenseBytes: perLayer.values.max() ?? 0,
            finalMixerBytes: families["final_mixer"] ?? 0, headBytes: families["head"] ?? 0,
            headTileBytes: UInt64(head.tiles!.tileStride),
            embeddingRowBytes: UInt64(
                embedding.weight.bytes + embedding.scales.bytes + embedding.biases.bytes)
                / vocabulary,
            ngramPageBytes: 4096, ngramHeads: config.ngramHeadCount,
            routedExpertBytes: families["routed_expert"] ?? 0, expertBytes: strides.reduce(0, +),
            largestExpertTileBytes: strides.max() ?? 0,
            mtpDenseBytes: carriesMTP ? families["mtp_dense"] ?? 0 : 0,
            mtpExpertBytes: carriesMTP ? families["mtp_routed_expert"] ?? 0 : 0,
            expertTiles: tiles,
            mtpExpertTiles: mtpTiles,
            mtpSingleExpertBytes: mtpStrides.reduce(0, +),
            mtpLargestExpertTileBytes: mtpStrides.max() ?? 0)
    }

    /// The census of an opened container: the manifest's figures, and what a
    /// resident model maps clean where the container is on internal
    /// non-removable storage and `mapsCleanFiles` (the model's
    /// ``Qwen4ModelOptions/mapsCleanResidentTensors``) is on; elsewhere
    /// nothing is mapped and every pinned byte is priced.
    public init(container: Qwen4Container, mapsCleanFiles: Bool = true) throws {
        try self.init(manifest: container.manifest, config: container.config)
        if mapsCleanFiles, container.isOnInternalNonRemovableStorage {
            cleanMapping = try Qwen4Model.cleanMappingCensus(container: container)
        }
    }

    /// Pinned bytes a rung holds as clean file mappings: the dense weights'
    /// and the final mixer's when it pins them, the head's when it pins it.
    public func mappedBytes(pinsDense: Bool, pinsHead: Bool) -> UInt64 {
        (pinsDense ? cleanMapping.layerDenseBytes + cleanMapping.finalMixerBytes : 0)
            + (pinsHead ? cleanMapping.headBytes : 0)
    }

    /// Whether the manifest holds a whole MTP head the runner drafts with:
    /// its fusion, its layer's attention, router and mixers, its own mixer,
    /// and routed expert tiles. A census of a container without one prices
    /// no MTP term (its MTP figures are 0).
    static func carriesMTPHead(_ manifest: Qwen4Manifest) -> Bool {
        guard let unit = manifest.mtpUnits.first,
            manifest.hasRoutedExpertFiles(unit: unit)
        else { return false }
        let prefix = Qwen4ModuleLayout.mtpPrefix
        return [
            "fc_embedding.weight", "fc_hidden.weight", "pre_fc_norm_embedding.weight",
            "pre_fc_norm_hidden.weight", "hyper_connection_mixer.input_mix_weight_down.weight",
            "layers.0.self_attn.q_proj.weight", "layers.0.self_attn.o_proj.weight",
            "layers.0.mlp.gate.weight", "layers.0.attn_hyper_connection.hc_norm.weight",
        ].allSatisfy { manifest.tensors[prefix + $0] != nil }
    }

    /// What one layer of a held pool of `width` experts reserves: per
    /// projection, the packed, scale and bias arrays at `width` slots, each
    /// rounded as MLX's allocator rounds it
    /// (``Qwen4ExpertSlabPool/reservedBytes(width:packedBytes:scaleBytes:pageSize:)``).
    public func heldExpertLayerBytes(width: Int) -> UInt64 {
        guard width > 0 else { return 0 }
        if expertTiles.isEmpty {
            return UInt64(width) * expertBytes
        }
        return expertTiles.reduce(0) {
            $0
                + Qwen4ExpertSlabPool.reservedBytes(
                    width: width, packedBytes: Int($1.packedBytes),
                    scaleBytes: Int($1.scaleBytes))
        }
    }

    /// What a held pool of `width` experts a layer reserves over every
    /// layer: per layer and projection, the packed, scale and bias arrays at
    /// `width` slots, each rounded as MLX's allocator rounds it
    /// (``Qwen4ExpertSlabPool/reservedBytes(width:packedBytes:scaleBytes:pageSize:)``).
    public func heldExpertBytes(width: Int) -> UInt64 {
        UInt64(layers) * heldExpertLayerBytes(width: width)
    }

    /// One MTP expert's three projections, falling back to ``expertBytes``
    /// when no separate MTP expert byte count is stored.
    public var resolvedMTPSingleExpertBytes: UInt64 {
        if mtpSingleExpertBytes > 0 { return mtpSingleExpertBytes }
        if !mtpExpertTiles.isEmpty { return mtpExpertTiles.reduce(0) { $0 + $1.tileBytes } }
        return expertBytes
    }

    /// The widest single tile of an MTP expert, falling back to
    /// ``largestExpertTileBytes`` when no separate MTP tile stride is stored.
    public var resolvedMTPLargestExpertTileBytes: UInt64 {
        if mtpLargestExpertTileBytes > 0 { return mtpLargestExpertTileBytes }
        if let widest = mtpExpertTiles.map(\.tileBytes).max() { return widest }
        return largestExpertTileBytes
    }

    /// What the MTP head's layer of a held pool of `width` experts reserves:
    /// per projection, the packed, scale and bias arrays at `width` slots,
    /// using ``mtpExpertTiles`` when present so a higher-bit MTP head on a
    /// lower-bit model prices its real slab size, and falling back to
    /// ``heldExpertLayerBytes(width:)`` otherwise.
    public func heldMTPExpertLayerBytes(width: Int) -> UInt64 {
        guard width > 0 else { return 0 }
        if !mtpExpertTiles.isEmpty {
            return mtpExpertTiles.reduce(0) {
                $0
                    + Qwen4ExpertSlabPool.reservedBytes(
                        width: width, packedBytes: Int($1.packedBytes),
                        scaleBytes: Int($1.scaleBytes))
            }
        }
        if mtpSingleExpertBytes > 0 {
            return UInt64(width) * mtpSingleExpertBytes
        }
        return heldExpertLayerBytes(width: width)
    }

    /// The largest single array the MTP head's held slab of `width` allocates:
    /// one projection's packed values over `width` slots, falling back to the
    /// main decoder layer's widest packed tile when no separate MTP tile
    /// geometry is stored.
    public func largestHeldMTPArrayBytes(width: Int) -> UInt64 {
        guard width > 0 else { return 0 }
        if let widest = mtpExpertTiles.map(\.packedBytes).max() {
            return UInt64(width) * widest
        }
        if mtpLargestExpertTileBytes > 0 {
            return UInt64(width) * mtpLargestExpertTileBytes
        }
        let mainWidest = expertTiles.map(\.packedBytes).max() ?? largestExpertTileBytes
        return UInt64(width) * mainWidest
    }

    /// The largest single array a held pool of `width` allocates: one
    /// projection's packed values over `width` slots, across main decoder
    /// layers and (when the container carries an MTP head) the MTP layer.
    public func largestHeldArrayBytes(width: Int) -> UInt64 {
        guard width > 0 else { return 0 }
        let widest = expertTiles.map(\.packedBytes).max() ?? largestExpertTileBytes
        let mainBytes = UInt64(width) * widest
        guard mtpExpertBytes > 0 else { return mainBytes }
        return Swift.max(mainBytes, largestHeldMTPArrayBytes(width: width))
    }

    /// Total resident non-expert model weights (`layerDense + finalMixer + head + mtpDense`).
    public var nonExpertModelBytes: UInt64 {
        layerDenseBytes + finalMixerBytes + headBytes + mtpDenseBytes
    }

    /// Bytes a decode token reads with nothing pinned and no expert found in
    /// the pool: every layer's dense weights, the final mixer, the head, one
    /// embedding row, one page per hash head and `k` experts in every layer.
    public var floorReadBytesPerToken: UInt64 {
        layerDenseBytes + finalMixerBytes + headBytes + fixedReadBytesPerToken
            + expertReadBytesPerToken
    }

    /// The embedding row and the n-gram pages: read at every rung.
    public var fixedReadBytesPerToken: UInt64 {
        embeddingRowBytes + UInt64(ngramHeads) * ngramPageBytes
    }

    public var expertReadBytesPerToken: UInt64 {
        UInt64(layers * expertsPerToken) * expertBytes
    }

    /// The head's tiles.
    public var headTileCount: Int {
        headTileBytes == 0 ? 0 : Int(headBytes / headTileBytes)
    }

    /// The widest head window: as many tiles as fit in the largest layer's
    /// dense bytes, so a window is a read the size of a layer's at most and
    /// the read-ahead's step stays one layer (A 83 tiles, B 64), and at least
    /// one tile.
    public var widestHeadWindowTiles: Int {
        guard headTileBytes > 0 else { return 0 }
        return Swift.min(headTileCount, Swift.max(1, Int(largestLayerDenseBytes / headTileBytes)))
    }
}

/// One expert projection's tile as a held slot stores it: the packed values,
/// then the scales and the biases, each `scaleBytes`.
public struct Qwen4ExpertTileBytes: Codable, Equatable, Sendable {
    public var packedBytes: UInt64
    public var scaleBytes: UInt64
    public var tileBytes: UInt64 { packedBytes + 2 * scaleBytes }

    public init(packedBytes: UInt64, scaleBytes: UInt64) {
        self.packedBytes = packedBytes
        self.scaleBytes = scaleBytes
    }
}

/// The rungs of the memory dial for Qwen4 (ADR 0026 decision 4, design
/// section 6), in order.
public enum Qwen4MemoryRung: String, Codable, Sendable, CaseIterable {
    case floor
    /// Every layer's dense weights and the final mixer.
    case layerDense = "layer-dense"
    /// The above and the output head.
    case layerDenseAndHead = "layer-dense-and-head"
    /// The above and A's MTP dense weights, for a run with MTP on. Not
    /// offered without the MTP drafter, which this runner does not have.
    case mtpDense = "mtp-dense"
    /// Every routed expert as well.
    case everything

    /// The residency the runner takes for this rung; nil for the MTP rung.
    public var residency: Qwen4Residency? {
        switch self {
        case .floor: return .floor
        case .layerDense: return .layerDense
        case .layerDenseAndHead: return .layerDenseAndHead
        case .mtpDense: return nil
        case .everything: return .everything
        }
    }
}

/// The limits a plan is priced at, and the two stated terms beside the
/// derived ones.
///
/// ## The pass takes what the context leaves
///
/// What a prefill pass allocates is ``Qwen4PassTransient``, a function of the
/// pass length and the context, derived from the operators (design section
/// 6.3). A plan prices the context the conversation needs, then takes the
/// longest pass the rest of the budget holds, up to the block being
/// prefilled (``Qwen4MemoryPlan/plan(rung:census:config:policy:budgetBytes:expertPoolSlots:mtp:blockTokens:heldExpertsPerLayer:sizesHeldExpertsByBudget:)``).
/// No device carries a pass length of its own. Two bounds remain beside the
/// budget, and both are real limits: the block (there is nothing more to
/// prefill) and the largest array a pass allocates, which must fit in one
/// Metal buffer (``maximumBufferBytes``). The first plans stated the
/// transient instead, as bounds at a fixed pass
/// (``provisionalTransientBytes(passTokens:config:)``: 1.1 GB on the Mac,
/// 0.4 GB on an iPhone); the first long prompt on a real container peaked
/// 5.2 GB above such a plan.
///
/// ``transientExecutionBytes`` is an allowance for what no operator
/// allocates (MLX's and Metal's own objects, host buffers of the reads),
/// provisional until an arm states it; ``mlxCacheBytes`` is the buffer cache
/// MLX may keep, which the runner sets as its cache limit.
///
/// ## The context is computed, not chosen per device
///
/// A policy fixes no context of its own by default
/// (``maximumPositions`` is nil): asked how long a conversation the device
/// holds, the plan takes the longest context that fits the budget at the
/// rung with a pass of ``Qwen4MemoryPlan/capacityPassTokens(rung:)``, up to
/// the model's `max_position_embeddings`
/// (``Qwen4MemoryPlan/largestContext(rung:census:config:policy:ceilingBytes:passTokens:expertPoolSlots:mtp:)``).
/// So a device with more memory holds a longer context with no number to
/// change, and nothing is capped at what the project's own test devices
/// hold. A context stated explicitly (``withContext(_:)``), which is what a
/// conversation states, is priced as stated and refused, with its
/// shortfall, when it does not fit even with the shortest pass
/// (``Qwen4MemoryPlan/admitted(rung:census:config:policy:budgetBytes:expertPoolSlots:mtp:blockTokens:)``).
///
/// The ceiling is the device's own: on iOS the stated rule applied to the
/// process limit the device reports (``forIOS(processLimitBytes:name:)``,
/// ``forDevice(_:)``), on a Mac its memory (``forMac(memoryBytes:)``, or nil for
/// the running machine's).
public struct Qwen4MemoryPolicy: Codable, Equatable, Sendable {
    public var name: String
    public var transientExecutionBytes: UInt64
    public var mlxCacheBytes: UInt64
    /// The context, in positions, that the attention caches, an append and a
    /// prefill's operands are priced at; nil (the devices' default) for the
    /// longest the budget holds at the rung.
    public var maximumPositions: Int?
    /// The longest pass a caller allows (a fixture or an experiment that
    /// wants a pass shape); nil, every device's, for the longest the budget
    /// holds up to the block.
    public var statedPassTokens: Int?
    public var rollbackWindow: Int
    /// Bytes of one activation element: 2 for the product's BF16, 4 for a
    /// float32 check against a reference.
    public var activationBytes: Int
    /// The device's ceiling, which a plan must fit; nil for the running
    /// machine's physical memory, the limit a Mac has.
    public var deviceCeilingBytes: UInt64?
    /// The largest one Metal buffer may be on the device the plan is for
    /// (`MTLDevice.maxBufferLength`); nil for the running device's, read from
    /// it (``runningMaximumBufferBytes``). A plan for a device that is not
    /// the one running states it or leaves it unbounded (`UInt64.max`).
    public var maximumBufferBytes: UInt64?
    /// The most the GPU keeps resident on the device the plan is for
    /// (``GPUResidencyLimits/residencyCeilingBytes``): a plan that holds
    /// routed experts across tokens stays at or under it. Nil for the running
    /// device's, read from it (``runningResidencyCeilingBytes``); a plan for
    /// another device states it or leaves it unbounded (`UInt64.max`).
    public var residencyCeilingBytes: UInt64?
    /// The deepest read-ahead a caller asks for, in steps of the largest
    /// streamed item (``Qwen4MemoryPlan/readAheadStepBytes``), up to a whole
    /// cycle; nil, every device's, for the deepest the budget's remainder
    /// holds up to the depth that holds the head and one step more. 0 reads
    /// every streamed item on the pass's thread.
    public var statedReadAheadDepth: Int?
    /// The widest head window a caller allows, in tiles; nil, every
    /// device's, for the widest the remainder holds up to
    /// ``Qwen4ByteCensus/widestHeadWindowTiles``.
    public var statedHeadWindowTiles: Int?
    /// Reads the stream reader keeps in flight; nil for
    /// ``Qwen4MemoryPlan/defaultReadsInFlight``. Never more than the
    /// read-ahead's depth: every read in flight holds its bytes inside the
    /// read-ahead term.
    public var statedReadsInFlight: Int?
    /// Read streamed items with the file cache off (`F_NOCACHE`); nil for
    /// ``Qwen4MemoryPlan/defaultBypassesFileCache``.
    public var streamsBypassFileCache: Bool?
    /// Open routed-expert tile descriptors with the file cache off (`F_NOCACHE`)
    /// so expert misses do not flood UBC and drive VM compression; nil derives
    /// from device and model capabilities
    /// (``resolvedExpertsBypassFileCache(routedExpertBytes:nonExpertModelBytes:isResident:)``):
    /// enabled whenever a per-process memory limit is enforced or (when routed
    /// experts are not fully resident) `routedExpertBytes + nonExpertModelBytes`
    /// exceeds three quarters of physical memory.
    public var expertsBypassFileCache: Bool?
    /// Enable the Dual-FD Selective UBC Victim Cache when `F_NOCACHE` is active
    /// on v2 `EXPB` expert bundles; nil defaults to
    /// ``resolvedExpertsBypassFileCache(routedExpertBytes:)``.
    public var expertsUseUBCVictimCache: Bool? = nil
    /// The device's physical memory bytes, when known; nil falls back to
    /// `deviceCeilingBytes` or the running machine's physical memory.
    public var physicalMemoryBytes: UInt64? = nil
    /// The OS-enforced per-process memory limit (`os_proc_available_memory() + phys_footprint`),
    /// nil when the OS enforces no per-process ceiling.
    public var processLimitBytes: UInt64? = nil
    /// Price the native decode pass (``Qwen4ModelOptions/nativeDecode``):
    /// ``Qwen4MemoryPlan/nativeDecodeBytes``. Nil or false prices none.
    public var nativeDecode: Bool? = nil
    /// Price the native pass's reads of guessed experts
    /// (``Qwen4ModelOptions/nativePrefetch``): the held pool's staging slots,
    /// ``Qwen4MemoryPlan/nativeExpertStagingBytes``. Means nothing without
    /// ``nativeDecode`` and a held pool; nil or false prices none.
    public var nativePrefetch: Bool? = nil
    /// Runtime quantization mode for Qwen4 Sparse Attention K and V cache
    /// blocks; nil defaults to `.bf16`.
    public var kvQuantMode: Qwen4KVQuantMode? = nil

    /// Resolved KV cache quantization mode (`.bf16` when unset).
    public var resolvedKVQuantMode: Qwen4KVQuantMode { kvQuantMode ?? .bf16 }

    /// The same policy priced with `mode` for QSA KV cache blocks.
    public func withKVQuantMode(_ mode: Qwen4KVQuantMode) -> Qwen4MemoryPolicy {
        var policy = self
        policy.kvQuantMode = mode == .bf16 ? nil : mode
        return policy
    }

    public init(
        name: String, transientExecutionBytes: UInt64, mlxCacheBytes: UInt64,
        maximumPositions: Int?, statedPassTokens: Int? = nil, rollbackWindow: Int,
        activationBytes: Int = 2, deviceCeilingBytes: UInt64? = nil,
        maximumBufferBytes: UInt64? = nil, statedReadAheadDepth: Int? = nil,
        statedHeadWindowTiles: Int? = nil, residencyCeilingBytes: UInt64? = nil,
        expertsBypassFileCache: Bool? = nil
    ) {
        self.residencyCeilingBytes = residencyCeilingBytes
        self.activationBytes = activationBytes
        self.name = name
        self.transientExecutionBytes = transientExecutionBytes
        self.mlxCacheBytes = mlxCacheBytes
        self.maximumPositions = maximumPositions
        self.statedPassTokens = statedPassTokens
        self.rollbackWindow = rollbackWindow
        self.deviceCeilingBytes = deviceCeilingBytes
        self.maximumBufferBytes = maximumBufferBytes
        self.statedReadAheadDepth = statedReadAheadDepth
        self.statedHeadWindowTiles = statedHeadWindowTiles
        self.expertsBypassFileCache = expertsBypassFileCache
    }

    /// Capability rule for `F_NOCACHE` on routed-expert descriptors: enabled
    /// whenever the OS enforces a per-process memory limit OR (when routed
    /// experts are not fully resident) the full unheld model footprint
    /// (`routedExpertBytes + nonExpertModelBytes`) exceeds three quarters of
    /// physical memory (so streaming misses would flood UBC and drive VM
    /// compression / swap thrashing on 16–24 GB Macs while preserving warm UBC
    /// on 32/64 GB Macs).
    public static func defaultExpertsBypassFileCache(
        physicalMemoryBytes: UInt64,
        processLimitBytes: UInt64?,
        routedExpertBytes: UInt64? = nil,
        nonExpertModelBytes: UInt64 = 0,
        isResident: Bool = false
    ) -> Bool {
        if processLimitBytes != nil { return true }
        if isResident { return false }
        if let routedExpertBytes {
            let (sum, overflow) = routedExpertBytes.addingReportingOverflow(nonExpertModelBytes)
            let footprint = overflow ? UInt64.max : sum
            let threshold = physicalMemoryBytes - (physicalMemoryBytes / 4)
            if footprint > threshold {
                return true
            }
        }
        return false
    }

    /// Physical memory bytes for capability rules: explicit `physicalMemoryBytes`,
    /// else `processLimitBytes`, else `deviceCeilingBytes`, else the running
    /// machine's physical memory.
    public var resolvedPhysicalMemoryBytes: UInt64 {
        physicalMemoryBytes ?? processLimitBytes ?? deviceCeilingBytes
            ?? ProcessInfo.processInfo.physicalMemory
    }

    /// Whether routed-expert reads open tile files with `F_NOCACHE`, resolved
    /// against `routedExpertBytes` and `nonExpertModelBytes` when the policy
    /// states no explicit override.
    public func resolvedExpertsBypassFileCache(
        routedExpertBytes: UInt64?,
        nonExpertModelBytes: UInt64 = 0,
        isResident: Bool = false
    ) -> Bool {
        if let explicit = expertsBypassFileCache { return explicit }
        return Self.defaultExpertsBypassFileCache(
            physicalMemoryBytes: resolvedPhysicalMemoryBytes,
            processLimitBytes: processLimitBytes,
            routedExpertBytes: routedExpertBytes,
            nonExpertModelBytes: nonExpertModelBytes,
            isResident: isResident)
    }

    /// Whether routed-expert reads open tile files with `F_NOCACHE` (without a
    /// model census; true when explicitly set or under a per-process limit).
    public var resolvedExpertsBypassFileCache: Bool {
        resolvedExpertsBypassFileCache(routedExpertBytes: nil)
    }

    /// Whether v2 routed-expert bundle misses use the Dual-FD Selective UBC
    /// Victim Cache, resolved against `routedExpertBytes` and
    /// `nonExpertModelBytes` when unset.
    public func resolvedExpertsUseUBCVictimCache(
        routedExpertBytes: UInt64?,
        nonExpertModelBytes: UInt64 = 0,
        isResident: Bool = false
    ) -> Bool {
        expertsUseUBCVictimCache
            ?? resolvedExpertsBypassFileCache(
                routedExpertBytes: routedExpertBytes,
                nonExpertModelBytes: nonExpertModelBytes,
                isResident: isResident)
    }

    /// Whether v2 routed-expert bundle misses use the Dual-FD Selective UBC
    /// Victim Cache (only takes effect when ``resolvedExpertsBypassFileCache`` is true).
    public var resolvedExpertsUseUBCVictimCache: Bool {
        resolvedExpertsUseUBCVictimCache(routedExpertBytes: nil)
    }

    /// The same policy priced for a context of `positions`.
    public func withContext(_ positions: Int) -> Qwen4MemoryPolicy {
        var policy = self
        policy.maximumPositions = positions
        return policy
    }

    /// The ceiling this policy plans against: the device's, or the running
    /// machine's physical memory where the policy states none.
    public var resolvedCeilingBytes: UInt64 {
        deviceCeilingBytes ?? ProcessInfo.processInfo.physicalMemory
    }

    /// The largest array a pass may allocate: the policy's, or the running
    /// device's Metal buffer limit; unbounded where neither is known.
    public var resolvedMaximumBufferBytes: UInt64 {
        maximumBufferBytes ?? Self.runningMaximumBufferBytes ?? .max
    }

    /// `MTLDevice.maxBufferLength` of the running device, as MLX reports it
    /// (``GPUResidencyLimits/current()``); nil without a Metal device. Read
    /// once: it does not change while the process runs.
    public static let runningMaximumBufferBytes: UInt64? =
        GPUResidencyLimits.current().maximumBufferBytes

    /// The ceiling held experts stay under: the policy's, or the running
    /// device's; unbounded where neither is known.
    public var resolvedResidencyCeilingBytes: UInt64 {
        residencyCeilingBytes ?? Self.runningResidencyCeilingBytes ?? .max
    }

    /// The running device's residency ceiling (``GPUResidencyLimits/current()``):
    /// zero in a simulator or without a Metal device, so no expert is held
    /// there. Read once.
    public static let runningResidencyCeilingBytes: UInt64? =
        GPUResidencyLimits.current().residencyCeilingBytes

    /// The allowance for what no operator allocates, the same on every
    /// device; provisional until an arm measures it.
    public static let unattributedBytes: UInt64 = 256_000_000

    /// The MLX buffer cache ceiling when the native Metal decode pass runs:
    /// MLX executes only prefill and lightweight step glue while decode and
    /// verify steps run on pre-allocated native Metal buffers
    /// (``Qwen4MemoryPlan/nativeDecodeBytes``). Runners enforce this limit via
    /// `MLX.Memory.cacheLimit` and clear the MLX cache after prefill so idle
    /// buffers do not accumulate during native decode.
    public static let nativeDecodeMLXCacheBytes: UInt64 = 32_000_000

    /// The unattributed runtime allowance when the native Metal decode pass
    /// runs: the native pass prices its own buffers explicitly, and measured
    /// iOS and M1 Max native runs stay >400 MB below `requiredBytes` even with
    /// MTP depth 3.
    public static let nativeDecodeUnattributedBytes: UInt64 = 128_000_000

    /// Capability-driven memory policy for a device reporting
    /// `physicalMemoryBytes` and an optional OS-enforced `processLimitBytes`
    /// (`DECISIONS.md` entry 3).
    ///
    /// - Ceiling: `StatedDeviceCeiling.statedCeiling(forProcessLimit:)` when
    ///   `processLimitBytes` is present, else `physicalMemoryBytes`.
    /// - MLX cache: 256 MB under a per-process limit, 512 MB otherwise.
    /// - `expertsBypassFileCache`: derived via
    ///   ``defaultExpertsBypassFileCache(physicalMemoryBytes:processLimitBytes:routedExpertBytes:)``
    ///   when `routedExpertBytes` is provided, or left `nil` for deferred
    ///   resolution once a model census is opened.
    public static func forDevice(
        physicalMemoryBytes: UInt64? = nil,
        processLimitBytes: UInt64?,
        routedExpertBytes: UInt64? = nil,
        nonExpertModelBytes: UInt64 = 0,
        name: String? = nil
    ) -> Qwen4MemoryPolicy {
        let resolvedName = name ?? (processLimitBytes != nil ? "iOS" : "Mac")
        let ceiling: UInt64?
        let mlxCache: UInt64
        if let limit = processLimitBytes {
            ceiling = StatedDeviceCeiling.statedCeiling(forProcessLimit: limit)
            mlxCache = 256_000_000
        } else {
            ceiling = physicalMemoryBytes
            mlxCache = 512_000_000
        }
        let bypass: Bool? = routedExpertBytes.map {
            defaultExpertsBypassFileCache(
                physicalMemoryBytes: physicalMemoryBytes ?? processLimitBytes
                    ?? ProcessInfo.processInfo.physicalMemory,
                processLimitBytes: processLimitBytes,
                routedExpertBytes: $0,
                nonExpertModelBytes: nonExpertModelBytes)
        }
        var policy = Qwen4MemoryPolicy(
            name: resolvedName, transientExecutionBytes: unattributedBytes,
            mlxCacheBytes: mlxCache, maximumPositions: nil, rollbackWindow: 0,
            deviceCeilingBytes: ceiling, expertsBypassFileCache: bypass)
        if processLimitBytes != nil {
            policy.physicalMemoryBytes = physicalMemoryBytes
        }
        policy.processLimitBytes = processLimitBytes
        return policy
    }

    /// Convenience factory for a device enforcing `processLimitBytes`
    /// (`os_proc_available_memory() + phys_footprint`), delegating to
    /// ``forDevice(physicalMemoryBytes:processLimitBytes:routedExpertBytes:name:)``.
    public static func forIOS(
        processLimitBytes: UInt64, name: String = "iOS"
    ) -> Qwen4MemoryPolicy {
        forDevice(
            physicalMemoryBytes: nil, processLimitBytes: processLimitBytes, name: name)
    }

    /// Convenience factory for a device with no per-process memory limit and
    /// `memoryBytes` of physical memory (or the running machine's when nil),
    /// delegating to ``forDevice(physicalMemoryBytes:processLimitBytes:routedExpertBytes:name:)``.
    public static func forMac(memoryBytes: UInt64? = nil) -> Qwen4MemoryPolicy {
        forDevice(
            physicalMemoryBytes: memoryBytes, processLimitBytes: nil, name: "Mac")
    }

    /// The policy of the device `profile` describes: derives ceiling, MLX
    /// cache, and file-cache bypass rules from `profile.processLimitBytes` and
    /// `profile.processMemoryBudgetBytes`.
    public static func forDevice(_ profile: DeviceProfile) -> Qwen4MemoryPolicy {
        forDevice(
            physicalMemoryBytes: profile.processLimitBytes == nil
                ? profile.processMemoryBudgetBytes : nil,
            processLimitBytes: profile.processLimitBytes)
    }

    /// The running device's policy: ``forDevice(physicalMemoryBytes:processLimitBytes:routedExpertBytes:name:)``
    /// with physical memory and the process limit read at launch.
    public static var current: Qwen4MemoryPolicy {
        forDevice(
            physicalMemoryBytes: nil,
            processLimitBytes: StatedDeviceCeiling.runningProcessLimitBytes)
    }

    /// The iPhone the iOS rule was evidenced on (6,442,450,944 B limit, a
    /// 5.8 GB ceiling): a named instance of ``forIOS(processLimitBytes:name:)``.
    public static let iPhone8GB = forIOS(
        processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes, name: "iPhone 8 GB")

    /// The owner's iPad mini (A20 Pro), at its measured 12.0 GiB limit: an
    /// 11.60 GB ceiling. A named instance; another iPad gets its own limit
    /// through ``forIOS(processLimitBytes:name:)``.
    public static let iPadMini = forIOS(
        processLimitBytes: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes,
        name: "iPad mini")

    /// The running Mac, whatever its memory.
    public static let mac = forMac()

    /// The first plans' provisional transient bound at `passTokens`: about ten
    /// float32 copies of the streams (327,680 B a token), the expert-major
    /// table and its weighted copy (131,072 B a token) and QSA's score block.
    /// Superseded by ``Qwen4PassTransient``.
    public static func provisionalTransientBytes(
        passTokens: Int, config: Qwen4Config
    ) -> UInt64 {
        let width = UInt64(config.hyperConnectionCount * config.hiddenSize)
        let perToken = 10 * width * 4
            + 2 * UInt64(config.expertsPerToken * config.hiddenSize) * 4
        return UInt64(passTokens) * perToken + UInt64(Qwen4SparseAttention.defaultAttentionScoreBytes)
    }
}

/// What stopped a plan's pass from being longer.
public enum Qwen4PassLimit: String, Codable, Sendable {
    /// The pass is the whole block being prefilled.
    case block
    /// One more token and the plan would not fit the budget.
    case budget
    /// One more token and a pass's largest array would not fit in one Metal
    /// buffer (``Qwen4MemoryPolicy/maximumBufferBytes``).
    case buffer
    /// The caller's pass (``Qwen4MemoryPolicy/statedPassTokens``).
    case stated
    /// Nothing fits: the plan shows the shortest pass, and is refused.
    case nothingFits = "nothing-fits"
}

/// The memory a Qwen4 run holds at one rung, term by term, in bytes.
///
/// Every term but the two the policy states is derived from the manifest and
/// the configuration. The plan is what the runner is held to: the fixture
/// suite builds the model at every rung and asserts that the arrays it
/// pins, the expert pool it reserves and the state it carries are these
/// terms (`Qwen4MemoryPlanTests`).
public struct Qwen4MemoryPlan: Codable, Equatable, Sendable {
    public let rung: Qwen4MemoryRung
    /// The policy as priced: its context always stated.
    public let policy: Qwen4MemoryPolicy
    public let expertPoolSlots: Int

    // Pinned weights.
    public let pinnedLayerDenseBytes: UInt64
    public let pinnedFinalMixerBytes: UInt64
    public let pinnedHeadBytes: UInt64
    public let pinnedMTPDenseBytes: UInt64
    public let pinnedExpertBytes: UInt64
    /// Of the pinned bytes, those held as clean read-only file mappings
    /// (``Qwen4ByteCensus/cleanMapping``): resident while the GPU reads them,
    /// but the file's pages, not the process's, so the system counts them
    /// outside its footprint and ``derivedBytes`` does not charge them. They
    /// still count against the GPU's residency ceiling. 0 where the
    /// container is not on internal non-removable storage.
    public let mappedResidentBytes: UInt64

    // Streamed working sets: what a pass holds of what it reads.
    /// One layer's dense tensors, while that layer runs (zero when pinned).
    public let streamedLayerDenseBytes: UInt64
    /// One head window, while its tiles multiply: ``headWindowTiles`` tiles
    /// (zero when pinned).
    public let headTileBufferBytes: UInt64
    /// Head tiles read in one `pread` and evaluated together; 0 when the
    /// head is pinned. One at least; the plan widens it from the budget's
    /// remainder (``plan(rung:census:config:policy:budgetBytes:expertPoolSlots:mtp:blockTokens:)``).
    public let headWindowTiles: Int
    /// The largest item a pass streams (a layer's dense weights, the final
    /// mixer, a head window): one step of read-ahead. 0 when nothing streams.
    public let readAheadStepBytes: UInt64
    /// Bytes a pass streams, every item once: what a read-ahead of a whole
    /// cycle holds, and so the most any depth holds.
    public let streamCycleBytes: UInt64
    /// Steps of read-ahead the plan holds; 0 is none (every streamed item is
    /// read on the pass's thread when needed).
    public let readAheadDepth: Int
    /// What the reader thread may hold read ahead of the pass:
    /// `min(readAheadDepth x readAheadStepBytes, streamCycleBytes)`.
    public let readAheadBytes: UInt64
    /// `slots x` the widest tile: the pool's bound (zero when every expert is
    /// pinned).
    public let expertPoolBytes: UInt64
    /// One run's three stacks, `k` experts each, copied out of the pool
    /// (zero when experts are held: a gather reads the held slabs in place).
    public let liveGatherOperandBytes: UInt64
    /// Routed experts each layer holds across tokens (``Qwen4ExpertSlabPool``):
    /// 0 streams them through the pool of ``expertPoolSlots``; from
    /// `num_experts_per_tok` (the previous token's set) to every routed
    /// expert. Only at ``Qwen4MemoryRung/layerDenseAndHead``.
    public let heldExpertsPerLayer: Int
    /// What the held experts reserve: every layer's slabs at
    /// ``heldExpertsPerLayer`` slots, as MLX's allocator rounds them
    /// (``Qwen4ByteCensus/heldExpertBytes(width:)``).
    public let heldExpertBytes: UInt64
    /// One layer's new slabs held alongside the old layer's while resizing an
    /// existing held pool to a different positive width between turns; 0 when
    /// allocating fresh, keeping the previous width, or dropping to streaming.
    public let heldExpertResizeBytes: UInt64

    // State.
    public let recurrentStateBytes: UInt64
    public let pleStateBytes: UInt64
    /// Keys, values and group keys of every QSA layer at `maximumPositions`,
    /// with the raw indexer-key window.
    public let attentionCacheBytes: UInt64
    /// What one layer's append holds beyond its cache: the old tails of its
    /// blocks and the pass's new rows, at most a block and a pass whatever
    /// the context (`Qwen4SparseAttentionCache.appendTransientBytes`, design
    /// section 4).
    public let attentionAppendBytes: UInt64
    /// The float32 operands a QSA layer's pass holds beside its cache: the
    /// indexer's scores against every group or every key and value, whichever
    /// is larger (`Qwen4SparseAttention.prefillOperandBytes`, design section
    /// 4.1). Stated for the record; ``passTransient`` contains it.
    public let attentionOperandBytes: UInt64
    /// The pass the plan prefills in, in tokens: the longest that fits, up
    /// to the block.
    public let passTokens: Int
    /// The block the pass was bounded by: the longest the caller prefills in
    /// one go, or the context when the caller states none.
    public let blockTokens: Int
    /// What stopped the pass from being longer.
    public let passLimit: Qwen4PassLimit
    /// What a pass of ``passTokens`` allocates at the plan's context.
    public let passTransient: Qwen4PassTransient
    /// The Metal buffer limit the pass's largest array was held to.
    public let maximumBufferBytes: UInt64
    /// The rollback window's checkpoints.
    public let rollbackBytes: UInt64

    // Stated.
    public let transientExecutionBytes: UInt64
    public let mlxCacheBytes: UInt64

    /// Bytes a decode token reads from storage at this rung, with no expert
    /// found in the pool.
    public let readBytesPerToken: UInt64

    /// The native decode pass's buffers (``Qwen4NativeDecodeMemory``), when
    /// the policy asks for it; nil otherwise, and in older records.
    public var nativeDecodeBytes: UInt64? = nil
    /// The held pool's staging slots for the native pass's guesses, `k`
    /// experts as one layer's slab of that width reserves them
    /// (``Qwen4ByteCensus/heldExpertLayerBytes(width:)``), when the policy
    /// asks for them on a plan with the native pass and held experts; nil
    /// otherwise, and in older records.
    public var nativeExpertStagingBytes: UInt64? = nil

    /// How the held width was chosen, when the plan sized it
    /// (``heldWidthChoice(after:census:config:policy:budgetBytes:rule:statedWidth:previousHeldExpertsPerLayer:)``);
    /// nil for a stated width or none.
    public var heldWidthChoice: Qwen4HeldWidthChoice? = nil

    public var pinnedBytes: UInt64 {
        pinnedLayerDenseBytes + pinnedFinalMixerBytes + pinnedHeadBytes + pinnedMTPDenseBytes
            + pinnedExpertBytes
    }

    public var derivedBytes: UInt64 {
        pinnedBytes - mappedResidentBytes + streamedLayerDenseBytes + headTileBufferBytes + readAheadBytes
            + expertPoolBytes + liveGatherOperandBytes + heldExpertBytes + heldExpertResizeBytes
            + recurrentStateBytes + pleStateBytes
            + attentionCacheBytes + attentionAppendBytes + passTransient.totalBytes + rollbackBytes
            + (nativeDecodeBytes ?? 0) + (nativeExpertStagingBytes ?? 0)
    }

    /// The model's options for this plan's streamed reads.
    public var streamSchedule: Qwen4StreamSchedule {
        Qwen4StreamSchedule(
            readAheadBytes: readAheadBytes, headWindowTiles: Swift.max(1, headWindowTiles),
            readsInFlight: readsInFlight,
            bypassesFileCache: readAheadBytes > 0
                && (policy.streamsBypassFileCache ?? Self.defaultBypassesFileCache))
    }

    /// Reads in flight the read-ahead takes: the policy's, or
    /// ``defaultReadsInFlight``, at most its depth, and 1 without read-ahead.
    /// They hold no byte the read-ahead term does not price: an item being
    /// read counts against ``readAheadBytes`` as an item read does.
    public var readsInFlight: Int {
        guard readAheadDepth > 0 else { return 1 }
        return Swift.min(
            Swift.max(1, policy.statedReadsInFlight ?? Self.defaultReadsInFlight), readAheadDepth)
    }

    /// See ``readsInFlight``; the evidence is in design section 18.
    public static let defaultReadsInFlight = 4
    /// See ``streamSchedule``; the evidence is in design section 18.
    public static let defaultBypassesFileCache = false

    /// The budget this rung needs.
    public var requiredBytes: UInt64 { derivedBytes + transientExecutionBytes + mlxCacheBytes }

    /// CPU-only or already-accounted reserves inside ``requiredBytes`` that do
    /// not occupy permanent Metal GPU working-set buffers beside
    /// ``Qwen4MemoryPolicy/resolvedResidencyCeilingBytes`` (which already
    /// deducts the live entry baseline plus the 256 MiB non-weight Metal
    /// pipeline/queue/compositor reserve):
    /// - ``transientExecutionBytes`` (unattributed host/runtime overhead);
    /// - ``mlxCacheBytes`` when the native decode pass runs
    ///   (`nativeDecodeBytes != nil`, cleared after prefill and covered by
    ///   `gpuQueueAndCompositorHeadroomBytes`).
    public var nonGPUResidencyBytes: UInt64 {
        transientExecutionBytes + (nativeDecodeBytes != nil ? mlxCacheBytes : 0)
    }

    /// Permanent Metal GPU residency of this plan: pinned weights (both dirty
    /// and clean-mapped), held/streamed expert buffers, KV/recurrent states,
    /// pass transient, and native Metal buffers, excluding CPU-only or
    /// already-deducted reserves (``nonGPUResidencyBytes``).
    public var gpuResidentBytes: UInt64 {
        let dirtyGPU = requiredBytes > nonGPUResidencyBytes
            ? requiredBytes - nonGPUResidencyBytes : 0
        return dirtyGPU + mappedResidentBytes
    }

    /// The context the plan is priced for, in positions.
    public var contextPositions: Int { policy.maximumPositions ?? 1 }

    /// The passes a block of `tokens` takes in this plan's pass.
    public func passes(forBlockOf tokens: Int) -> Int {
        (tokens + passTokens - 1) / passTokens
    }

    /// The shortest pass the plan takes, at a block at least this long; a
    /// budget that holds no pass this long is refused. It is the Gated
    /// DeltaNet rule's evaluation chunk: the pass transient holds a chunk of
    /// states whatever the pass, so a shorter pass saves little and
    /// multiplies the reads.
    public static let minimumPassTokens = Qwen4GatedDeltaNet.evaluationChunk

    /// The prefill step of mlx-lm's and mlx-vlm's `generate_step`
    /// (`prefill_step_size`, default 2,048; the reference harness's
    /// `DEFAULT_PREFILL_STEP`). It is not a ceiling on any pass: only the
    /// capacity question prices a pass of this length
    /// (``capacityPassTokens(rung:)``).
    public static let referencePrefillStepTokens = 2_048

    /// The pass a plan with no context stated prices: the answer to "how long
    /// a conversation does this device hold" (the dial, capabilities), which
    /// has no turn to bound its pass, so the policy states one. The
    /// conversation itself states its context and its pass takes whatever
    /// that context leaves.
    ///
    /// - A rung that streams routed experts: ``referencePrefillStepTokens``.
    ///   Every pass reads again the experts its tokens select, so a context
    ///   bought by shortening the pass is paid for in reads on every prompt
    ///   at that length: in passes of 16 a 3,018-id prompt takes 189 passes,
    ///   each reading up to every layer's selected experts. At 2,048 a pass
    ///   reads at most every routed expert once (18.1 GB for A), under 9 MB a
    ///   prefilled token against 566 MB a decode token, and the passes have
    ///   the shapes the publisher's code prefills in.
    /// - Every routed expert resident: ``minimumPassTokens``. A pass reads
    ///   nothing from storage, so more passes cost no reads, and the context
    ///   takes the whole budget.
    public static func capacityPassTokens(rung: Qwen4MemoryRung) -> Int {
        rung == .everything ? minimumPassTokens : referencePrefillStepTokens
    }

    /// - Parameters:
    ///   - policy: when its context is nil, the plan takes the longest
    ///     context that fits `budgetBytes` (the policy's ceiling when nil) at
    ///     this rung with a pass of ``capacityPassTokens(rung:)`` (with
    ///     ``minimumPassTokens`` where that pass fits no context), up to the
    ///     model's limit; one position when none fits, so that the plan shows
    ///     what the rung needs at least. At that context, or at a stated one,
    ///     it takes the longest pass the budget holds, up to the block; the
    ///     shortest when none does.
    ///   - blockTokens: the longest block the caller prefills in one go (a
    ///     prompt, or a later turn's ids but the last); nil for the context.
    ///   - mtp: price a run with MTP on: the MTP rung, and the MTP layer's
    ///     experts in the last rung (design section 6). This runner has no
    ///     drafter, so it runs with `mtp` false.
    ///   - heldExpertsPerLayer: routed experts each layer holds across tokens,
    ///     at ``Qwen4MemoryRung/layerDenseAndHead`` only (every other rung
    ///     holds none). Nil holds none, unless `sizesHeldExpertsByBudget`
    ///     asks and `budgetBytes` is stated: then the widest the budget
    ///     holds after the context with the shortest pass, from
    ///     `num_experts_per_tok` up to every routed expert, under the device's
    ///     residency ceiling and buffer limit
    ///     (``largestHeldWidth(after:census:config:policy:budgetBytes:)``), or
    ///     none when not even one token's set fits. A stated width is priced as stated, raised to
    ///     `num_experts_per_tok` and capped at every routed expert. Either
    ///     way the pass then takes what the held experts leave, as it takes
    ///     what a rung leaves: a held width is a rung, bought before the pass,
    ///     so a budget at a held rung's price holds that width.
    ///   - previousHeldExpertsPerLayer: existing held pool width from an
    ///     earlier turn on the same model; when positive and different from
    ///     the chosen positive width, one layer's new slab is priced in
    ///     ``heldExpertResizeBytes`` so the layer-at-a-time resize fits the
    ///     budget too.
    ///   - heldExpertRule: with `sizesHeldExpertsByBudget`, the device's rule
    ///     for how much it may hold (``Qwen4HeldExpertRule``): the width is
    ///     also no wider than the rule's margin allows. Nil sizes by the
    ///     budget and the device's ceilings alone.
    ///   - heldExpertsByHand: with `sizesHeldExpertsByBudget`, a width set by
    ///     hand in place of the rule's, still no wider than the budget and the
    ///     device allow (the Development page's experiment). The plan's
    ///     ``heldWidthChoice`` says what each bound allowed.
    public static func plan(
        rung: Qwen4MemoryRung, census: Qwen4ByteCensus, config: Qwen4Config,
        policy: Qwen4MemoryPolicy, budgetBytes: UInt64? = nil, expertPoolSlots: Int? = nil,
        mtp: Bool = false, blockTokens: Int? = nil, heldExpertsPerLayer: Int? = nil,
        sizesHeldExpertsByBudget: Bool = false, previousHeldExpertsPerLayer: Int = 0,
        heldExpertRule: Qwen4HeldExpertRule? = nil, heldExpertsByHand: Int? = nil
    ) -> Qwen4MemoryPlan {
        let base = plan(
            rung: rung, census: census, config: config, policy: policy, budgetBytes: budgetBytes,
            expertPoolSlots: expertPoolSlots, mtp: mtp, blockTokens: blockTokens, held: 0,
            previousHeld: 0)
        guard rung == .layerDenseAndHead else { return base }
        let width: Int
        var choice: Qwen4HeldWidthChoice?
        if let stated = heldExpertsPerLayer {
            width = heldWidth(stated, census: census)
        } else if sizesHeldExpertsByBudget, let budgetBytes {
            let chosen = heldWidthChoice(
                after: base, census: census, config: config, policy: policy,
                budgetBytes: budgetBytes, rule: heldExpertRule, statedWidth: heldExpertsByHand,
                previousHeldExpertsPerLayer: previousHeldExpertsPerLayer)
            choice = chosen
            width = chosen.width
        } else {
            width = 0
        }
        guard width > 0 else {
            var unheld = base
            unheld.heldWidthChoice = choice
            return unheld
        }
        // The context the base plan priced, then the pass with the experts
        // held, under the residency ceiling too: held experts are GPU arrays.
        let ceiling = Swift.min(
            budgetBytes ?? policy.resolvedCeilingBytes,
            residencyRoom(rung: rung, census: census, policy: policy))
        var held = plan(
            rung: rung, census: census, config: config, policy: base.policy,
            budgetBytes: ceiling, expertPoolSlots: expertPoolSlots, mtp: mtp,
            blockTokens: base.blockTokens, held: width,
            previousHeld: previousHeldExpertsPerLayer)
        held.heldWidthChoice = choice
        return held
    }

    /// What the GPU's residency ceiling leaves for a plan's footprint at
    /// `rung`: the ceiling less the pinned bytes the rung maps clean, which
    /// the footprint does not count but the GPU keeps resident too.
    static func residencyRoom(
        rung: Qwen4MemoryRung, census: Qwen4ByteCensus, policy: Qwen4MemoryPolicy
    ) -> UInt64 {
        let ceiling = policy.resolvedResidencyCeilingBytes
        let mapped = census.mappedBytes(
            pinsDense: rung != .floor,
            pinsHead: rung == .layerDenseAndHead || rung == .mtpDense || rung == .everything)
        return ceiling > mapped ? ceiling - mapped : 0
    }

    /// A stated held width as a plan takes it: 0 stays 0; anything else is at
    /// least one token's experts and at most every routed expert.
    static func heldWidth(_ stated: Int, census: Qwen4ByteCensus) -> Int {
        guard stated > 0 else { return 0 }
        return Swift.min(census.routedExperts, Swift.max(census.expertsPerToken, stated))
    }

    /// The widest held pool, in experts a layer, that `plan` (a plan at
    /// ``Qwen4MemoryRung/layerDenseAndHead`` holding none) can add within
    /// `budgetBytes`, the device's residency ceiling, and its buffer limit,
    /// at its context with the shortest pass; nil when not even
    /// `num_experts_per_tok` fits. When `previousHeldExpertsPerLayer` is
    /// positive, growing or shrinking charges one layer's resize transient
    /// while keeping the existing width charges none; each monotonic interval
    /// is searched separately.
    public static func largestHeldWidth(
        after plan: Qwen4MemoryPlan, census: Qwen4ByteCensus, config: Qwen4Config,
        policy: Qwen4MemoryPolicy, budgetBytes: UInt64, previousHeldExpertsPerLayer: Int = 0
    ) -> Int? {
        let ceiling = Swift.min(
            budgetBytes, residencyRoom(rung: plan.rung, census: census, policy: policy))
        let buffer = policy.resolvedMaximumBufferBytes
        let minWidth = census.expertsPerToken
        let maxWidth = census.routedExperts
        guard minWidth <= maxWidth else { return nil }
        let previous =
            previousHeldExpertsPerLayer > 0
            ? heldWidth(previousHeldExpertsPerLayer, census: census) : 0
        func fits(_ width: Int) -> Bool {
            let held = priced(
                rung: plan.rung, census: census, config: config, policy: plan.policy,
                passTokens: Swift.min(minimumPassTokens, plan.blockTokens), expertPoolSlots: nil,
                mtp: false, blockTokens: plan.blockTokens, passLimit: .budget,
                heldExpertsPerLayer: width, previousHeldExpertsPerLayer: previous)
            return held.requiredBytes <= ceiling && census.largestHeldArrayBytes(width: width) <= buffer
        }
        func bisect(low initialLow: Int, high initialHigh: Int) -> Int? {
            guard initialLow <= initialHigh, fits(initialLow) else { return nil }
            if fits(initialHigh) { return initialHigh }
            var low = initialLow
            var high = initialHigh
            while high - low > 1 {
                let middle = low + (high - low) / 2
                if fits(middle) { low = middle } else { high = middle }
            }
            return low
        }
        if previous == 0 {
            return bisect(low: minWidth, high: maxWidth)
        }
        if previous < maxWidth,
            let grown = bisect(low: Swift.max(minWidth, previous + 1), high: maxWidth)
        {
            return grown
        }
        if previous >= minWidth, previous <= maxWidth, fits(previous) {
            return previous
        }
        if previous > minWidth {
            return bisect(low: minWidth, high: Swift.min(maxWidth, previous - 1))
        }
        return nil
    }

    /// The widths the dial offers as rungs between
    /// ``Qwen4MemoryRung/layerDenseAndHead`` and ``Qwen4MemoryRung/everything``:
    /// one token's experts, then twice as many each step, below every routed
    /// expert (8, 16, 32, 64 and 128 of 256 for both artifacts). A budget
    /// between two of them holds the widest it can (``plan(rung:census:config:policy:budgetBytes:expertPoolSlots:mtp:blockTokens:heldExpertsPerLayer:sizesHeldExpertsByBudget:)``).
    public static func heldExpertWidths(census: Qwen4ByteCensus) -> [Int] {
        var widths = [Int]()
        var width = census.expertsPerToken
        while width > 0, width < census.routedExperts {
            widths.append(width)
            width *= 2
        }
        return widths
    }

    /// The held rungs this device offers, as plans at
    /// ``Qwen4MemoryRung/layerDenseAndHead`` with each width of
    /// ``heldExpertWidths(census:)`` and the shortest pass, at the policy's
    /// context (one position when it states none): those whose plan fits the
    /// device's ceiling and its residency ceiling and whose arrays fit one
    /// buffer.
    public static func heldExpertRungs(
        census: Qwen4ByteCensus, config: Qwen4Config, policy: Qwen4MemoryPolicy
    ) -> [Qwen4MemoryPlan] {
        let stated = policy.maximumPositions == nil ? policy.withContext(1) : policy
        let ceiling = Swift.min(
            stated.resolvedCeilingBytes,
            residencyRoom(rung: .layerDenseAndHead, census: census, policy: stated))
        return heldExpertWidths(census: census).map {
            plan(
                rung: .layerDenseAndHead, census: census, config: config, policy: stated,
                budgetBytes: 0, heldExpertsPerLayer: $0)
        }.filter {
            $0.requiredBytes <= ceiling
                && census.largestHeldArrayBytes(width: $0.heldExpertsPerLayer)
                    <= stated.resolvedMaximumBufferBytes
        }
    }

    /// The context, then the pass with `held` experts a layer held.
    private static func plan(
        rung: Qwen4MemoryRung, census: Qwen4ByteCensus, config: Qwen4Config,
        policy: Qwen4MemoryPolicy, budgetBytes: UInt64?, expertPoolSlots: Int?,
        mtp: Bool, blockTokens: Int?, held: Int, previousHeld: Int
    ) -> Qwen4MemoryPlan {
        var policy = policy
        // Read once: every candidate plan below is held to the same limit.
        policy.maximumBufferBytes = policy.resolvedMaximumBufferBytes
        let budget = budgetBytes ?? policy.resolvedCeilingBytes
        let positions: Int
        if let stated = policy.maximumPositions {
            positions = stated
        } else {
            let capacity = Swift.min(
                capacityPassTokens(rung: rung), policy.statedPassTokens ?? .max)
            positions =
                largestContext(
                    rung: rung, census: census, config: config, policy: policy,
                    ceilingBytes: budget, passTokens: capacity, expertPoolSlots: expertPoolSlots,
                    mtp: mtp)
                ?? largestContext(
                    rung: rung, census: census, config: config, policy: policy,
                    ceilingBytes: budget, passTokens: minimumPassTokens,
                    expertPoolSlots: expertPoolSlots, mtp: mtp)
                ?? 1
        }
        let stated = policy.withContext(positions)
        let block = Swift.max(1, Swift.min(blockTokens ?? positions, positions))
        let choice =
            passChoice(
                rung: rung, census: census, config: config, policy: stated, ceilingBytes: budget,
                expertPoolSlots: expertPoolSlots, mtp: mtp, blockTokens: block, held: held,
                previousHeld: previousHeld)
            ?? (Swift.min(minimumPassTokens, block), .nothingFits)
        let shortest = priced(
            rung: rung, census: census, config: config, policy: stated, passTokens: choice.tokens,
            expertPoolSlots: expertPoolSlots, mtp: mtp, blockTokens: block,
            passLimit: choice.limit, heldExpertsPerLayer: held,
            previousHeldExpertsPerLayer: previousHeld)
        let streams = streamChoice(
            census: census, policy: stated, base: shortest, ceilingBytes: budget)
        return priced(
            rung: rung, census: census, config: config, policy: stated, passTokens: choice.tokens,
            expertPoolSlots: expertPoolSlots, mtp: mtp, blockTokens: block,
            passLimit: choice.limit, heldExpertsPerLayer: held,
            previousHeldExpertsPerLayer: previousHeld, headWindowTiles: streams.window,
            readAheadDepth: streams.depth)
    }

    /// The head window and the read-ahead depth the remainder holds after
    /// the context and the pass: what `base` (window 1, depth 0) leaves of
    /// `ceilingBytes`.
    ///
    /// The window first, up to ``Qwen4ByteCensus/widestHeadWindowTiles``:
    /// it costs a tile's bytes a tile, at most one layer's, and takes a
    /// forcing point a tile out of every pass (485 at window 1). Then the
    /// depth, as deep as the rest holds, up to the depth that holds the head
    /// and one step more (``streamTerms(census:pinsDense:pinsHead:window:)``,
    /// or the caller's) and never past a whole cycle: one step,
    /// ``readAheadStepBytes``, is the largest streamed item, so a depth of
    /// `d` holds at least `d` items whatever their order. Nothing is held
    /// that the plan does not price; a budget that holds no more than the
    /// shortest plan gets window 1 and depth 0, the model before read-ahead.
    /// The caller may bound both (``Qwen4MemoryPolicy``) and may state a
    /// deeper read-ahead, up to a cycle.
    static func streamChoice(
        census: Qwen4ByteCensus, policy: Qwen4MemoryPolicy, base: Qwen4MemoryPlan,
        ceilingBytes: UInt64
    ) -> (window: Int, depth: Int) {
        guard base.streamCycleBytes > 0, base.requiredBytes <= ceilingBytes else {
            return (base.headWindowTiles, 0)
        }
        var remainder = ceilingBytes - base.requiredBytes
        var window = base.headWindowTiles
        if window > 0 {
            let widest = Swift.min(
                census.widestHeadWindowTiles, Swift.max(1, policy.statedHeadWindowTiles ?? .max))
            let more = Swift.min(widest - 1, Int(Swift.min(remainder / census.headTileBytes, UInt64(Int.max))))
            if more > 0 {
                window += more
                remainder -= UInt64(more) * census.headTileBytes
            }
        }
        let terms = streamTerms(
            census: census, pinsDense: base.pinnedLayerDenseBytes > 0,
            pinsHead: base.pinnedHeadBytes > 0, window: window)
        let deepest = Swift.min(
            terms.deepest, Swift.max(0, policy.statedReadAheadDepth ?? terms.holdingTheHead))
        let depth: Int
        if remainder >= terms.cycle || terms.step == 0 {
            depth = deepest
        } else {
            depth = Swift.min(deepest, Int(remainder / terms.step))
        }
        return (window, depth)
    }


    /// The step, the cycle and two depths of a rung's streamed reads at a
    /// head window of `window` tiles: `deepest`, a whole cycle, past which
    /// there is nothing more to read before the pass needs it; and
    /// `holdingTheHead`, the head's bytes and one step more, the depth a plan
    /// takes unless the caller states one.
    ///
    /// Why the head: it is the one run of items with almost nothing to
    /// compute between them (a window's products take about 3 ms against
    /// about 10 ms to read it), so a reader that has not read it before the
    /// head starts makes the pass wait for it whatever its depth; the layers
    /// compute about as long as they take to read, so a step or two keeps up
    /// with them. Measured on the M1 Max at the floor (A, the standing prompt,
    /// warm cache): the pass waited 37 ms a token for the reader at depth 1,
    /// 28 ms at depth 2, all of it in the head, and 0.4 ms with a whole cycle
    /// ahead (2.35 GB), which held 1.85 GB more than the head and a step need
    /// (`docs/experiments/2026-12-05-qwen4-decode-profile.md`, "Read-ahead at
    /// the floor"). A 7 steps (501 MB) at the floor, B 9 (645 MB); at "layer
    /// dense" the cycle is the head, so the whole of it.
    static func streamTerms(
        census: Qwen4ByteCensus, pinsDense: Bool, pinsHead: Bool, window: Int
    ) -> (step: UInt64, cycle: UInt64, deepest: Int, holdingTheHead: Int) {
        var step: UInt64 = 0
        var cycle: UInt64 = 0
        if !pinsDense {
            step = Swift.max(census.largestLayerDenseBytes, census.finalMixerBytes)
            cycle += census.layerDenseBytes + census.finalMixerBytes
        }
        if !pinsHead {
            step = Swift.max(step, UInt64(Swift.max(1, window)) * census.headTileBytes)
            cycle += census.headBytes
        }
        guard step > 0 else { return (0, 0, 0, 0) }
        let deepest = Int((cycle + step - 1) / step)
        let head = pinsHead ? 0 : census.headBytes
        let holding = Int((head + step + step - 1) / step)
        return (step, cycle, deepest, Swift.min(deepest, holding))
    }

    /// The longest pass, from ``minimumPassTokens`` (or the block, when
    /// shorter) to the block (the context when nil), whose plan at the
    /// policy's stated context fits `ceilingBytes` and whose largest array
    /// fits one Metal buffer; nil when none does. Every term is
    /// non-decreasing in the pass, so it is a bisection.
    public static func largestPass(
        rung: Qwen4MemoryRung, census: Qwen4ByteCensus, config: Qwen4Config,
        policy: Qwen4MemoryPolicy, ceilingBytes: UInt64? = nil, expertPoolSlots: Int? = nil,
        mtp: Bool = false, blockTokens: Int? = nil
    ) -> Int? {
        passChoice(
            rung: rung, census: census, config: config, policy: policy,
            ceilingBytes: ceilingBytes, expertPoolSlots: expertPoolSlots, mtp: mtp,
            blockTokens: blockTokens)?.tokens
    }

    static func passChoice(
        rung: Qwen4MemoryRung, census: Qwen4ByteCensus, config: Qwen4Config,
        policy: Qwen4MemoryPolicy, ceilingBytes: UInt64?, expertPoolSlots: Int?, mtp: Bool,
        blockTokens: Int?, held: Int = 0, previousHeld: Int = 0
    ) -> (tokens: Int, limit: Qwen4PassLimit)? {
        let ceiling = ceilingBytes ?? policy.resolvedCeilingBytes
        let buffer = policy.resolvedMaximumBufferBytes
        let context = policy.maximumPositions ?? 1
        var high = Swift.max(1, Swift.min(blockTokens ?? context, context))
        let block = high
        var limit = Qwen4PassLimit.block
        if let stated = policy.statedPassTokens, stated < high {
            high = Swift.max(1, stated)
            limit = .stated
        }
        func plan(_ tokens: Int) -> Qwen4MemoryPlan {
            priced(
                rung: rung, census: census, config: config, policy: policy, passTokens: tokens,
                expertPoolSlots: expertPoolSlots, mtp: mtp, blockTokens: block, passLimit: limit,
                heldExpertsPerLayer: held, previousHeldExpertsPerLayer: previousHeld)
        }
        func fitsBudget(_ tokens: Int) -> Bool { plan(tokens).requiredBytes <= ceiling }
        func fitsBuffer(_ tokens: Int) -> Bool {
            plan(tokens).passTransient.largestArrayBytes <= buffer
        }
        func fits(_ tokens: Int) -> Bool { fitsBudget(tokens) && fitsBuffer(tokens) }
        var low = Swift.min(minimumPassTokens, high)
        guard fits(low) else { return nil }
        if fits(high) { return (high, limit) }
        while high - low > 1 {
            let middle = low + (high - low) / 2
            if fits(middle) { low = middle } else { high = middle }
        }
        return (low, fitsBudget(low + 1) ? .buffer : .budget)
    }

    /// The plan at the policy's stated context and a pass of `passTokens`.
    static func priced(
        rung: Qwen4MemoryRung, census: Qwen4ByteCensus, config: Qwen4Config,
        policy: Qwen4MemoryPolicy, passTokens: Int, expertPoolSlots: Int?, mtp: Bool,
        blockTokens: Int? = nil, passLimit: Qwen4PassLimit = .block, heldExpertsPerLayer: Int = 0,
        previousHeldExpertsPerLayer: Int = 0, headWindowTiles: Int = 1, readAheadDepth: Int = 0
    ) -> Qwen4MemoryPlan {
        let held = rung == .layerDenseAndHead ? heldWidth(heldExpertsPerLayer, census: census) : 0
        let prevHeld =
            rung == .layerDenseAndHead ? heldWidth(previousHeldExpertsPerLayer, census: census) : 0
        let resizeBytes =
            (held > 0 && prevHeld > 0 && held != prevHeld)
            ? census.heldExpertLayerBytes(width: held) : 0
        let pinsDense = rung != .floor
        let pinsHead = rung == .layerDenseAndHead || rung == .mtpDense || rung == .everything
        let pinsMTP = mtp && (rung == .mtpDense || rung == .everything)
        let pinsExperts = rung == .everything
        let slots = expertPoolSlots ?? 3 * config.expertsPerToken
        let mapped = census.mappedBytes(pinsDense: pinsDense, pinsHead: pinsHead)

        let positions = policy.maximumPositions ?? 1
        let pass = Swift.min(passTokens, positions)
        let state = stateTerms(config: config, policy: policy, passTokens: pass)
        let transient = Qwen4PassTransient(
            config: config, tokens: pass, context: positions,
            activationBytes: policy.activationBytes, expertsResident: pinsExperts,
            kvQuantMode: policy.resolvedKVQuantMode)
        let k = UInt64(config.expertsPerToken)
        var reads = census.fixedReadBytesPerToken
        if !pinsDense { reads += census.layerDenseBytes + census.finalMixerBytes }
        if !pinsHead { reads += census.headBytes }
        if !pinsExperts { reads += census.expertReadBytesPerToken }
        let window = pinsHead ? 0 : Swift.max(1, headWindowTiles)
        let streams = streamTerms(
            census: census, pinsDense: pinsDense, pinsHead: pinsHead, window: window)
        let depth = streams.step == 0 ? 0 : Swift.max(0, readAheadDepth)

        let usesNativeDecode =
            policy.nativeDecode == true
            && rung.residency.map {
                Qwen4NativeDecodeMemory.refusal(residency: $0, heldExpertsPerLayer: held) == nil
            } == true
        let effectiveTransient =
            usesNativeDecode
            ? Swift.min(
                policy.transientExecutionBytes, Qwen4MemoryPolicy.nativeDecodeUnattributedBytes)
            : policy.transientExecutionBytes
        let effectiveMLXCache =
            usesNativeDecode
            ? Swift.min(policy.mlxCacheBytes, Qwen4MemoryPolicy.nativeDecodeMLXCacheBytes)
            : policy.mlxCacheBytes

        return Qwen4MemoryPlan(
            rung: rung, policy: policy, expertPoolSlots: pinsExperts || held > 0 ? 0 : slots,
            pinnedLayerDenseBytes: pinsDense ? census.layerDenseBytes : 0,
            pinnedFinalMixerBytes: pinsDense ? census.finalMixerBytes : 0,
            pinnedHeadBytes: pinsHead ? census.headBytes : 0,
            pinnedMTPDenseBytes: pinsMTP ? census.mtpDenseBytes : 0,
            pinnedExpertBytes: pinsExperts ? census.routedExpertBytes + (pinsMTP ? census.mtpExpertBytes : 0) : 0,
            mappedResidentBytes: mapped,
            streamedLayerDenseBytes: pinsDense ? 0 : census.largestLayerDenseBytes,
            headTileBufferBytes: UInt64(window) * census.headTileBytes,
            headWindowTiles: window, readAheadStepBytes: streams.step,
            streamCycleBytes: streams.cycle, readAheadDepth: depth,
            readAheadBytes: Swift.min(UInt64(depth) * streams.step, streams.cycle),
            expertPoolBytes: pinsExperts || held > 0
                ? 0 : UInt64(slots) * census.largestExpertTileBytes,
            liveGatherOperandBytes: pinsExperts || held > 0 ? 0 : k * census.expertBytes,
            heldExpertsPerLayer: held, heldExpertBytes: census.heldExpertBytes(width: held),
            heldExpertResizeBytes: resizeBytes,
            recurrentStateBytes: state.recurrent, pleStateBytes: state.ple,
            attentionCacheBytes: state.attention, attentionAppendBytes: state.append,
            attentionOperandBytes: state.operands, passTokens: pass,
            blockTokens: Swift.min(blockTokens ?? positions, positions), passLimit: passLimit,
            passTransient: transient, maximumBufferBytes: policy.resolvedMaximumBufferBytes,
            rollbackBytes: state.rollback,
            transientExecutionBytes: effectiveTransient,
            mlxCacheBytes: effectiveMLXCache, readBytesPerToken: reads,
            nativeDecodeBytes: policy.nativeDecode == true
                ? UInt64(Qwen4NativeDecodeMemory.bytes(config: config)) : nil,
            nativeExpertStagingBytes: policy.nativeDecode == true && policy.nativePrefetch == true
                && held > 0 ? census.heldExpertLayerBytes(width: config.expertsPerToken) : nil)
    }

    /// The plan, refused when it does not fit `budgetBytes` (the policy's
    /// ceiling when nil: the device's, or the machine's memory) or when even
    /// its shortest pass allocates an array larger than one Metal buffer.
    /// With the policy's context nil the plan takes the longest that fits,
    /// so only a rung that fits no context is refused; a stated context that
    /// does not fit with the shortest pass is refused too. The refusal names
    /// the context, the bytes it needs, how many more than the budget that
    /// is, and the longest context that would fit with the shortest pass.
    ///
    /// `heldExpertsPerLayer` and `sizesHeldExpertsByBudget` are
    /// ``plan(rung:census:config:policy:budgetBytes:expertPoolSlots:mtp:blockTokens:heldExpertsPerLayer:sizesHeldExpertsByBudget:)``'s;
    /// a stated width that does not fit is refused like a context.
    public static func admitted(
        rung: Qwen4MemoryRung, census: Qwen4ByteCensus, config: Qwen4Config,
        policy: Qwen4MemoryPolicy, budgetBytes: UInt64? = nil, expertPoolSlots: Int? = nil,
        mtp: Bool = false, blockTokens: Int? = nil, heldExpertsPerLayer: Int? = nil,
        sizesHeldExpertsByBudget: Bool = false, previousHeldExpertsPerLayer: Int = 0,
        heldExpertRule: Qwen4HeldExpertRule? = nil, heldExpertsByHand: Int? = nil
    ) throws -> Qwen4MemoryPlan {
        let budget = budgetBytes ?? policy.resolvedCeilingBytes
        let result = plan(
            rung: rung, census: census, config: config, policy: policy, budgetBytes: budget,
            expertPoolSlots: expertPoolSlots, mtp: mtp, blockTokens: blockTokens,
            heldExpertsPerLayer: heldExpertsPerLayer,
            sizesHeldExpertsByBudget: sizesHeldExpertsByBudget && budgetBytes != nil,
            previousHeldExpertsPerLayer: previousHeldExpertsPerLayer,
            heldExpertRule: heldExpertRule, heldExpertsByHand: heldExpertsByHand)
        let fitsBudget = result.requiredBytes <= budget
        let fitsBuffer = result.passTransient.largestArrayBytes <= result.maximumBufferBytes
        if fitsBudget && fitsBuffer { return result }
        let largest = largestContext(
            rung: rung, census: census, config: config, policy: policy, ceilingBytes: budget,
            passTokens: Swift.min(minimumPassTokens, result.blockTokens),
            expertPoolSlots: expertPoolSlots, mtp: mtp)
        guard fitsBudget else {
            throw Qwen4MemoryPlanError.contextDoesNotFit(
                rung: rung, positions: result.contextPositions,
                requiredBytes: result.requiredBytes, budgetBytes: budget,
                largestFittingPositions: largest)
        }
        throw Qwen4MemoryPlanError.arrayExceedsBuffer(
            rung: rung, positions: result.contextPositions, passTokens: result.passTokens,
            arrayBytes: result.passTransient.largestArrayBytes,
            maximumBufferBytes: result.maximumBufferBytes, largestFittingPositions: largest)
    }

    /// The longest context, in positions, whose plan at `rung` with passes of
    /// `passTokens` (``capacityPassTokens(rung:)`` when nil) fits
    /// `ceilingBytes` (the policy's device ceiling when nil, and the
    /// machine's physical memory where the policy states none) and whose
    /// pass allocates no array larger than one Metal buffer. At most the
    /// model's `max_position_embeddings`; nil when the rung does not fit at
    /// one position.
    ///
    /// Every term of the plan is non-decreasing in the context, so the answer
    /// is a bisection over plans; each is the plan the runner would be held to.
    public static func largestContext(
        rung: Qwen4MemoryRung, census: Qwen4ByteCensus, config: Qwen4Config,
        policy: Qwen4MemoryPolicy, ceilingBytes: UInt64? = nil, passTokens: Int? = nil,
        expertPoolSlots: Int? = nil, mtp: Bool = false
    ) -> Int? {
        let ceiling = ceilingBytes ?? policy.resolvedCeilingBytes
        let buffer = policy.resolvedMaximumBufferBytes
        let pass = passTokens ?? capacityPassTokens(rung: rung)
        func fits(_ positions: Int) -> Bool {
            let plan = priced(
                rung: rung, census: census, config: config, policy: policy.withContext(positions),
                passTokens: pass, expertPoolSlots: expertPoolSlots, mtp: mtp)
            return plan.requiredBytes <= ceiling && plan.passTransient.largestArrayBytes <= buffer
        }
        guard fits(1) else { return nil }
        var low = 1
        var high = config.maximumPositionCount
        if fits(high) { return high }
        while high - low > 1 {
            let middle = low + (high - low) / 2
            if fits(middle) { low = middle } else { high = middle }
        }
        return low
    }

    /// Every rung: the MTP rung only with MTP on and where the artifact has
    /// MTP weights.
    public static func ladder(
        census: Qwen4ByteCensus, config: Qwen4Config, policy: Qwen4MemoryPolicy,
        expertPoolSlots: Int? = nil, mtp: Bool = false
    ) -> [Qwen4MemoryPlan] {
        Qwen4MemoryRung.allCases
            .filter { $0 != .mtpDense || (mtp && census.mtpDenseBytes > 0) }
            .map {
                plan(
                    rung: $0, census: census, config: config, policy: policy,
                    expertPoolSlots: expertPoolSlots, mtp: mtp)
            }
    }

    /// The state terms of section 4 at the policy's limits and activation
    /// width, for a pass of `passTokens` (a decode token's when nil).
    static func stateTerms(
        config: Qwen4Config, policy: Qwen4MemoryPolicy, passTokens: Int? = nil
    ) -> (
        recurrent: UInt64, ple: UInt64, attention: UInt64, append: UInt64, operands: UInt64,
        rollback: UInt64
    ) {
        let positions = policy.maximumPositions ?? 1
        let gdn = Qwen4GatedDeltaNet.MemoryTerms.of(
            Qwen4GatedDeltaNet.Geometry(
                hidden: config.hiddenSize, keyHeads: config.linearKeyHeadCount,
                valueHeads: config.linearValueHeadCount,
                keyHeadDim: config.linearKeyHeadDimension,
                valueHeadDim: config.linearValueHeadDimension,
                convKernel: config.linearConvolutionKernel, eps: config.rmsNormEpsilon),
            activationBytes: policy.activationBytes)
        let plan = config.layerPlan(includingMTP: false)
        let recurrent = UInt64(plan.gatedDeltaNetLayerCount * gdn.keptBytes)
        let ple = UInt64(
            (config.pleConvolutionKernel - 1) * config.ngramSize * config.hyperConnectionCount
                * config.hiddenSize * policy.activationBytes)
        var attention: UInt64 = 0
        var append: UInt64 = 0
        var operands: UInt64 = 0
        if let geometry = try? Qwen4SparseAttentionGeometry(
            hiddenSize: config.hiddenSize, heads: config.attentionHeadCount,
            keyValueHeads: config.keyValueHeadCount, headDimension: config.attentionHeadDimension,
            rotaryDimension: config.rotaryDimension, ropeTheta: config.ropeTheta,
            indexerHeads: config.indexerHeadCount, indexerHeadDimension: config.indexerHeadDimension,
            indexerBudget: config.indexerBudget, compressRatio: config.indexerCompressRatio,
            normEpsilon: config.rmsNormEpsilon, normConvention: .offsetOne, tieRule: .lowerGroupIndex)
        {
            let kvQuantMode = policy.resolvedKVQuantMode
            let one = UInt64(
                Qwen4SparseAttentionCache.bytes(
                    geometry: geometry, length: positions,
                    rollbackWindow: policy.rollbackWindow, elementBytes: policy.activationBytes,
                    quantMode: kvQuantMode))
            attention = one * UInt64(plan.sparseAttentionLayerCount)
            let pass = Swift.min(passTokens ?? 1, positions)
            append = UInt64(
                Qwen4SparseAttentionCache.appendTransientBytes(
                    geometry: geometry, positions: pass, rollbackWindow: policy.rollbackWindow,
                    elementBytes: policy.activationBytes, quantMode: kvQuantMode))
            operands = UInt64(
                Qwen4SparseAttention.prefillOperandBytes(
                    geometry: geometry, length: positions, tokens: pass,
                    elementBytes: policy.activationBytes, quantMode: kvQuantMode))
        }
        let rollback = UInt64(policy.rollbackWindow) * (recurrent + ple)
        return (recurrent, ple, attention, append, operands, rollback)
    }
}

/// A plan the budget cannot hold.
public enum Qwen4MemoryPlanError: Error, Equatable, CustomStringConvertible {
    /// The plan at `rung` for a context of `positions` needs `requiredBytes`;
    /// the budget is `budgetBytes`. `largestFittingPositions` is the longest
    /// context that would fit at this rung with the shortest pass, nil when
    /// none does.
    case contextDoesNotFit(
        rung: Qwen4MemoryRung, positions: Int, requiredBytes: UInt64, budgetBytes: UInt64,
        largestFittingPositions: Int?)
    /// The plan fits the budget, but a pass of `passTokens`, the shortest it
    /// takes, allocates an array of `arrayBytes`, more than one Metal buffer
    /// holds on the device (`maximumBufferBytes`).
    case arrayExceedsBuffer(
        rung: Qwen4MemoryRung, positions: Int, passTokens: Int, arrayBytes: UInt64,
        maximumBufferBytes: UInt64, largestFittingPositions: Int?)

    /// How many bytes the plan needs beyond the limit it does not fit.
    public var excessBytes: UInt64 {
        switch self {
        case .contextDoesNotFit(_, _, let required, let budget, _): return required - budget
        case .arrayExceedsBuffer(_, _, _, let array, let buffer, _): return array - buffer
        }
    }

    public var description: String {
        func fits(_ largest: Int?) -> String {
            largest.map { "the longest context that fits at this rung is \($0) positions" }
                ?? "no context fits at this rung"
        }
        switch self {
        case .contextDoesNotFit(let rung, let positions, let required, let budget, let largest):
            return "Qwen4 at \(rung.rawValue) with a context of \(positions) positions needs "
                + "\(required) B, \(required - budget) B more than the budget of \(budget) B; "
                + fits(largest)
        case .arrayExceedsBuffer(
            let rung, let positions, let pass, let array, let buffer, let largest):
            return "Qwen4 at \(rung.rawValue) with a context of \(positions) positions and a "
                + "pass of \(pass) allocates an array of \(array) B, \(array - buffer) B more than "
                + "one Metal buffer of \(buffer) B; " + fits(largest)
        }
    }
}

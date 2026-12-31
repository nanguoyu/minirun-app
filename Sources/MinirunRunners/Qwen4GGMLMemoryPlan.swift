import Darwin
import Foundation
import Metal
import MinirunKit
import ModelAdapters
import StorageCore

/// Exact byte and geometry census of a `format_version: 3` (`layout: "gguf"`)
/// Qwen4 GSQ-RCO container priced by ``Qwen4GGMLMemoryPlan``.
///
/// Every resident byte figure comes directly from ``Qwen4GGMLContainer/byteBudget(expertSlabWidth:includesResidentHead:includesResidentEngram:)``
/// and the v3 manifest with zero BF16 dense dequantization inflation and zero
/// MLX dependency.
public struct Qwen4GGMLMemoryCensus: Codable, Equatable, Sendable {
    // MARK: Model Geometry

    public var numberOfLayers: Int
    public var gdnLayerCount: Int
    public var qsaLayerCount: Int
    public var hiddenSize: Int
    public var vocabularySize: Int
    public var maximumPositionCount: Int
    public var hyperConnectionCount: Int
    public var hyperConnectionLowRank: Int
    public var linearKeyHeadCount: Int
    public var linearValueHeadCount: Int
    public var linearKeyHeadDimension: Int
    public var linearValueHeadDimension: Int
    public var linearConvolutionKernel: Int
    public var attentionHeadCount: Int
    public var keyValueHeadCount: Int
    public var attentionHeadDimension: Int
    public var rotaryDimension: Int
    public var indexerHeadCount: Int
    public var indexerHeadDimension: Int
    public var indexerCompressRatio: Int
    public var indexerBudget: Int
    public var routedExpertCount: Int
    public var expertsPerToken: Int
    public var expertIntermediateSize: Int
    public var sharedExpertIntermediateSize: Int
    public var pleEmbedDimension: Int
    public var pleConvolutionKernel: Int
    public var ngramSize: Int
    public var ngramHeadCount: Int

    // MARK: Exact Byte Census (Page-Aligned Resident Metal Buffers)

    /// Sum of page-aligned deterministic stream buffers for trunk layers `layer00..<L`.
    public var layerDenseStreamBytes: UInt64
    /// Largest single resident dense stream or final-mixer `MTLBuffer` size.
    public var maxDenseStreamBufferBytes: UInt64
    /// Sum of page-aligned buffers for `output_hc_norm.weight`, `output_hc_down.weight`,
    /// and `output_hc_up.weight`.
    public var finalMixerBytes: UInt64
    /// Exact page-aligned `MTLBuffer` bytes for the full `Q6_K` output head (`output.weight`).
    public var headBufferBytes: UInt64
    /// Encoded bytes per row of `output.weight` (`Q6_K` row stride).
    public var headRowBytes: UInt64
    /// Encoded bytes per row of `token_embd.weight` (streamed per token, never resident).
    public var embeddingRowBytes: UInt64
    /// Page size of the `MNRNENG1` v3 PLE n-gram table (typically 4 KiB).
    public var engramPageBytes: UInt64
    /// Total on-disk bytes of the `MNRNENG1` v3 PLE n-gram table (streamed per token).
    public var engramFileBytes: UInt64
    /// Exact 1-slot `bundleStride` bytes for each routed-expert layer in the pool
    /// (already 16 KiB / page-aligned from `EXPB` v3).
    public var expertBundleStridesByLayer: [UInt64]
    /// Whether this container carries a PLE layer (`0 <= pleLayerIndex < numberOfLayers`).
    public var hasPLE: Bool
    /// Whether this container carries an MTP unit (`mtp00`).
    public var hasMTP: Bool
    /// Exact page-aligned `MTLBuffer` bytes for `mtp00/mtp00-deterministic.bin` (`0` when absent).
    public var mtpDenseStreamBytes: UInt64
    /// Whether resident dense/head/MTP streams are eligible for read-only
    /// ``CleanFileMapping`` (`PROT_READ`, `MAP_SHARED`) outside dirty `phys_footprint`
    /// (true on local internal non-removable storage; false on external drives).
    public var mapsCleanResidentWeights: Bool
    /// Clean-mappable resident dense stream bytes (`layer00..<L` + `output_hc_*`).
    public var cleanMappableDenseBytes: UInt64
    /// Clean-mappable full `Q6_K` output head bytes (`0` when ineligible).
    public var cleanMappableHeadBytes: UInt64
    /// Clean-mappable `mtp00/mtp00-deterministic.bin` bytes (`0` when absent or ineligible).
    public var cleanMappableMTPDenseBytes: UInt64
    /// Host-heap bytes the PLE n-gram & embedding LRU caches in ``Qwen4GGMLContainer``
    /// allocate, index and allocator rounding included (`0` when disabled).
    public var pleHostCacheBytes: UInt64

    public init(
        numberOfLayers: Int,
        gdnLayerCount: Int,
        qsaLayerCount: Int,
        hiddenSize: Int,
        vocabularySize: Int,
        maximumPositionCount: Int,
        hyperConnectionCount: Int,
        hyperConnectionLowRank: Int,
        linearKeyHeadCount: Int,
        linearValueHeadCount: Int,
        linearKeyHeadDimension: Int,
        linearValueHeadDimension: Int,
        linearConvolutionKernel: Int,
        attentionHeadCount: Int,
        keyValueHeadCount: Int,
        attentionHeadDimension: Int,
        rotaryDimension: Int,
        indexerHeadCount: Int,
        indexerHeadDimension: Int,
        indexerCompressRatio: Int,
        indexerBudget: Int = 2_048,
        routedExpertCount: Int,
        expertsPerToken: Int,
        expertIntermediateSize: Int,
        sharedExpertIntermediateSize: Int,
        pleEmbedDimension: Int,
        pleConvolutionKernel: Int,
        ngramSize: Int,
        ngramHeadCount: Int,
        layerDenseStreamBytes: UInt64,
        maxDenseStreamBufferBytes: UInt64 = 0,
        finalMixerBytes: UInt64,
        headBufferBytes: UInt64,
        headRowBytes: UInt64,
        embeddingRowBytes: UInt64,
        engramPageBytes: UInt64,
        engramFileBytes: UInt64,
        expertBundleStridesByLayer: [UInt64],
        hasPLE: Bool = true,
        hasMTP: Bool = false,
        mtpDenseStreamBytes: UInt64 = 0,
        mapsCleanResidentWeights: Bool = false,
        cleanMappableDenseBytes: UInt64? = nil,
        cleanMappableHeadBytes: UInt64? = nil,
        cleanMappableMTPDenseBytes: UInt64? = nil,
        pleHostCacheBytes: UInt64 = 0
    ) {
        self.numberOfLayers = numberOfLayers
        self.gdnLayerCount = gdnLayerCount
        self.qsaLayerCount = qsaLayerCount
        self.hiddenSize = hiddenSize
        self.vocabularySize = vocabularySize
        self.maximumPositionCount = maximumPositionCount
        self.hyperConnectionCount = hyperConnectionCount
        self.hyperConnectionLowRank = hyperConnectionLowRank
        self.linearKeyHeadCount = linearKeyHeadCount
        self.linearValueHeadCount = linearValueHeadCount
        self.linearKeyHeadDimension = linearKeyHeadDimension
        self.linearValueHeadDimension = linearValueHeadDimension
        self.linearConvolutionKernel = linearConvolutionKernel
        self.attentionHeadCount = attentionHeadCount
        self.keyValueHeadCount = keyValueHeadCount
        self.attentionHeadDimension = attentionHeadDimension
        self.rotaryDimension = rotaryDimension
        self.indexerHeadCount = indexerHeadCount
        self.indexerHeadDimension = indexerHeadDimension
        self.indexerCompressRatio = indexerCompressRatio
        self.indexerBudget = indexerBudget
        self.routedExpertCount = routedExpertCount
        self.expertsPerToken = expertsPerToken
        self.expertIntermediateSize = expertIntermediateSize
        self.sharedExpertIntermediateSize = sharedExpertIntermediateSize
        self.pleEmbedDimension = pleEmbedDimension
        self.pleConvolutionKernel = pleConvolutionKernel
        self.ngramSize = ngramSize
        self.ngramHeadCount = ngramHeadCount
        self.layerDenseStreamBytes = layerDenseStreamBytes
        self.maxDenseStreamBufferBytes = maxDenseStreamBufferBytes
        self.finalMixerBytes = finalMixerBytes
        self.headBufferBytes = headBufferBytes
        self.headRowBytes = headRowBytes
        self.embeddingRowBytes = embeddingRowBytes
        self.engramPageBytes = engramPageBytes
        self.engramFileBytes = engramFileBytes
        self.expertBundleStridesByLayer = expertBundleStridesByLayer
        self.hasPLE = hasPLE
        self.hasMTP = hasMTP
        self.mtpDenseStreamBytes = mtpDenseStreamBytes
        self.mapsCleanResidentWeights = mapsCleanResidentWeights
        let (denseSum, denseOverflow) = layerDenseStreamBytes.addingReportingOverflow(finalMixerBytes)
        let maxDense = denseOverflow ? UInt64.max : denseSum
        self.cleanMappableDenseBytes = mapsCleanResidentWeights
            ? Swift.min(cleanMappableDenseBytes ?? maxDense, maxDense)
            : 0
        self.cleanMappableHeadBytes = mapsCleanResidentWeights
            ? Swift.min(cleanMappableHeadBytes ?? headBufferBytes, headBufferBytes)
            : 0
        self.cleanMappableMTPDenseBytes = mapsCleanResidentWeights
            ? Swift.min(cleanMappableMTPDenseBytes ?? mtpDenseStreamBytes, mtpDenseStreamBytes)
            : 0
        self.pleHostCacheBytes = pleHostCacheBytes
    }

    /// Derives the exact byte and geometry census from an opened ``Qwen4GGMLContainer``
    /// via ``Qwen4GGMLContainer/byteBudget(expertSlabWidth:includesResidentHead:includesResidentEngram:)``.
    public init(container: Qwen4GGMLContainer) throws {
        let c = container.config
        let unitBudget = try container.byteBudget(
            expertSlabWidth: 1,
            includesResidentHead: true,
            includesResidentEngram: false)

        var layerDenseTotal: UInt64 = 0
        var maxDenseBuffer: UInt64 = 0
        var cleanDenseTotal: UInt64 = 0
        for il in 0..<c.numberOfLayers {
            let unit = Qwen4Manifest.layerUnit(il)
            guard let unitBytes = unitBudget.streamBytesByUnit[unit] else {
                throw Qwen4Error.artifact(
                    "Qwen4GGMLMemoryCensus: container byteBudget missing stream unit \(unit)")
            }
            layerDenseTotal = try Qwen4GGMLMemoryPlan.checkedAdd(layerDenseTotal, unitBytes)
            maxDenseBuffer = Swift.max(maxDenseBuffer, unitBytes)
            if container.canCleanMapUnitStream(unit: unit) {
                cleanDenseTotal = try Qwen4GGMLMemoryPlan.checkedAdd(cleanDenseTotal, unitBytes)
            }
        }

        var finalMixerTotal: UInt64 = 0
        for name in ["output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"] {
            let tensor = try container.manifest.tensor(name)
            let aligned = Qwen4GGMLMemoryPlan.pageAligned(UInt64(Swift.max(1, tensor.bytes)))
            finalMixerTotal = try Qwen4GGMLMemoryPlan.checkedAdd(finalMixerTotal, aligned)
            maxDenseBuffer = Swift.max(maxDenseBuffer, aligned)
            if container.canCleanMapStreamTensor(name) {
                cleanDenseTotal = try Qwen4GGMLMemoryPlan.checkedAdd(cleanDenseTotal, aligned)
            }
        }

        let orderedExpertLayers = unitBudget.expertSlabBytesByLayer.keys.sorted()
        let strides: [UInt64] = orderedExpertLayers.compactMap {
            unitBudget.expertSlabBytesByLayer[$0]
        }
        guard strides.count == orderedExpertLayers.count, !strides.isEmpty else {
            throw Qwen4Error.artifact(
                "Qwen4GGMLMemoryCensus: container byteBudget reported no routed-expert slabs")
        }

        var gdnCount = 0
        var qsaCount = 0
        for kind in c.layerKinds {
            switch kind {
            case .gatedDeltaNet: gdnCount += 1
            case .sparseAttention: qsaCount += 1
            }
        }

        let hasPLE = (c.pleLayerIndex >= 0 && c.pleLayerIndex < c.numberOfLayers)
        let hasMTP = !container.mtpExpertUnits.isEmpty
        let mtpDenseBytes: UInt64
        let cleanMTPDenseBytes: UInt64
        if let mtpUnit = container.mtpExpertUnits.first {
            guard let bytes = unitBudget.streamBytesByUnit[mtpUnit] else {
                throw Qwen4Error.artifact(
                    "Qwen4GGMLMemoryCensus: container byteBudget missing MTP stream unit \(mtpUnit)")
            }
            mtpDenseBytes = bytes
            cleanMTPDenseBytes = container.canCleanMapUnitStream(unit: mtpUnit) ? bytes : 0
        } else {
            mtpDenseBytes = 0
            cleanMTPDenseBytes = 0
        }

        let cleanHeadBytes: UInt64 = container.canCleanMapFullHead() ? unitBudget.headBufferBytes : 0
        let mapsClean =
            container.isOnInternalNonRemovableStorage
            && (cleanDenseTotal > 0 || cleanHeadBytes > 0 || cleanMTPDenseBytes > 0)

        self.init(
            numberOfLayers: c.numberOfLayers,
            gdnLayerCount: gdnCount,
            qsaLayerCount: qsaCount,
            hiddenSize: c.hiddenSize,
            vocabularySize: c.vocabularySize,
            maximumPositionCount: c.maximumPositionCount,
            hyperConnectionCount: c.hyperConnectionCount,
            hyperConnectionLowRank: c.hyperConnectionLowRank,
            linearKeyHeadCount: c.linearKeyHeadCount,
            linearValueHeadCount: c.linearValueHeadCount,
            linearKeyHeadDimension: c.linearKeyHeadDimension,
            linearValueHeadDimension: c.linearValueHeadDimension,
            linearConvolutionKernel: c.linearConvolutionKernel,
            attentionHeadCount: c.attentionHeadCount,
            keyValueHeadCount: c.keyValueHeadCount,
            attentionHeadDimension: c.attentionHeadDimension,
            rotaryDimension: c.rotaryDimension,
            indexerHeadCount: c.indexerHeadCount,
            indexerHeadDimension: c.indexerHeadDimension,
            indexerCompressRatio: c.indexerCompressRatio,
            indexerBudget: c.indexerBudget,
            routedExpertCount: c.routedExpertCount,
            expertsPerToken: c.expertsPerToken,
            expertIntermediateSize: c.expertIntermediateSize,
            sharedExpertIntermediateSize: c.sharedExpertIntermediateSize,
            pleEmbedDimension: c.pleEmbedDimension,
            pleConvolutionKernel: c.pleConvolutionKernel,
            ngramSize: c.ngramSize,
            ngramHeadCount: c.ngramHeadCount,
            layerDenseStreamBytes: layerDenseTotal,
            maxDenseStreamBufferBytes: maxDenseBuffer,
            finalMixerBytes: finalMixerTotal,
            headBufferBytes: unitBudget.headBufferBytes,
            headRowBytes: UInt64(container.headRowBytes),
            embeddingRowBytes: UInt64(container.embeddingRowBytes),
            engramPageBytes: UInt64(container.engramLayout.pageBytes),
            engramFileBytes: unitBudget.engramFileBytes,
            expertBundleStridesByLayer: strides,
            hasPLE: hasPLE,
            hasMTP: hasMTP,
            mtpDenseStreamBytes: mtpDenseBytes,
            mapsCleanResidentWeights: mapsClean,
            cleanMappableDenseBytes: cleanDenseTotal,
            cleanMappableHeadBytes: cleanHeadBytes,
            cleanMappableMTPDenseBytes: cleanMTPDenseBytes,
            pleHostCacheBytes: UInt64(Swift.max(0, container.pleHostCacheBudgetBytes)))
    }

    /// Total resident dense stream bytes (`layer00..<L` + `output_hc_*`).
    public func denseStreamBytes() throws -> UInt64 {
        try Qwen4GGMLMemoryPlan.checkedAdd(layerDenseStreamBytes, finalMixerBytes)
    }

    /// Sum of 1-slot bundle strides across all routed-expert layers in the slab pool.
    public func expertStrideSumPerSlot() throws -> UInt64 {
        var total: UInt64 = 0
        for stride in expertBundleStridesByLayer {
            total = try Qwen4GGMLMemoryPlan.checkedAdd(total, stride)
        }
        return total
    }

    /// Largest single-layer 1-slot bundle stride across all routed-expert layers.
    public var maxExpertBundleStride: UInt64 {
        expertBundleStridesByLayer.max() ?? 0
    }

    /// Exact total `MTLBuffer` bytes for the routed-expert slab pool at `width` slots per layer.
    public func expertSlabBytes(width: Int) throws -> UInt64 {
        guard width >= 1, width <= routedExpertCount else {
            throw RunError.knobOutOfRange(
                name: "expertSlabWidth", value: "\(width)",
                allowed: "1...\(routedExpertCount)")
        }
        let perSlot = try expertStrideSumPerSlot()
        return try Qwen4GGMLMemoryPlan.checkedMul(perSlot, UInt64(width))
    }

    /// Largest single-layer `MTLBuffer` slab size at `width` slots (bounded by `MTLDevice.maxBufferLength`).
    public func maxLayerExpertSlabBytes(width: Int) throws -> UInt64 {
        guard width >= 1, width <= routedExpertCount else {
            throw RunError.knobOutOfRange(
                name: "expertSlabWidth", value: "\(width)",
                allowed: "1...\(routedExpertCount)")
        }
        return try Qwen4GGMLMemoryPlan.checkedMul(maxExpertBundleStride, UInt64(width))
    }

    /// Exact total sequence-state Metal buffer bytes (PLE conv + GDN conv/recurrent + QSA KV/indexer)
    /// at `positions` token capacity, matching ``Qwen4GGMLPass`` allocations byte-for-byte.
    public func stateBufferBytes(forPositions positions: Int) throws -> UInt64 {
        guard positions >= 1 else {
            throw RunError.knobOutOfRange(
                name: "plannedPositions", value: "\(positions)",
                allowed: "1...\(maximumPositionCount)")
        }
        let f32: UInt64 = 4
        let cap = UInt64(Swift.min(positions, maximumPositionCount))

        // PLE dilated depthwise conv double buffer.
        let pleHist = try Qwen4GGMLMemoryPlan.checkedMul(
            UInt64(Swift.max(0, pleConvolutionKernel - 1)), UInt64(Swift.max(1, ngramSize)))
        let streamWidth = try Qwen4GGMLMemoryPlan.checkedMul(
            UInt64(hyperConnectionCount), UInt64(hiddenSize))
        let pleElems = try Qwen4GGMLMemoryPlan.checkedMul(pleHist, streamWidth)
        let pleBuf = Swift.max(16, try Qwen4GGMLMemoryPlan.checkedMul(pleElems, f32))
        let pleTotal = try Qwen4GGMLMemoryPlan.checkedMul(pleBuf, 2)

        // GDN conv double buffer + recurrent matrix per GDN layer.
        let keyDim = try Qwen4GGMLMemoryPlan.checkedMul(
            UInt64(linearKeyHeadCount), UInt64(linearKeyHeadDimension))
        let valDim = try Qwen4GGMLMemoryPlan.checkedMul(
            UInt64(linearValueHeadCount), UInt64(linearValueHeadDimension))
        let convChannels = try Qwen4GGMLMemoryPlan.checkedAdd(
            try Qwen4GGMLMemoryPlan.checkedMul(keyDim, 2), valDim)
        let gdnConvHist = UInt64(Swift.max(0, linearConvolutionKernel - 1))
        let gdnConvElems = try Qwen4GGMLMemoryPlan.checkedMul(gdnConvHist, convChannels)
        let gdnConvBuf = Swift.max(16, try Qwen4GGMLMemoryPlan.checkedMul(gdnConvElems, f32))
        let gdnRecElems = try Qwen4GGMLMemoryPlan.checkedMul(
            valDim, UInt64(linearKeyHeadDimension))
        let gdnRecBuf = Swift.max(16, try Qwen4GGMLMemoryPlan.checkedMul(gdnRecElems, f32))
        let gdnPerLayer = try Qwen4GGMLMemoryPlan.checkedAdd(
            try Qwen4GGMLMemoryPlan.checkedMul(gdnConvBuf, 2), gdnRecBuf)
        let gdnTotal = try Qwen4GGMLMemoryPlan.checkedMul(gdnPerLayer, UInt64(gdnLayerCount))

        // QSA K/V cache + raw/pooled indexer keys per QSA layer.
        let compress = UInt64(Swift.max(1, indexerCompressRatio))
        let maxGroups = Swift.max(UInt64(1), UInt64(maximumPositionCount) / compress)
        let groupCap = Swift.min(maxGroups, Swift.max(UInt64(1), cap / compress))
        let kvHeadDim = try Qwen4GGMLMemoryPlan.checkedMul(
            UInt64(keyValueHeadCount), UInt64(attentionHeadDimension))
        let kvElems = try Qwen4GGMLMemoryPlan.checkedMul(cap, kvHeadDim)
        let kvBuf = Swift.max(16, try Qwen4GGMLMemoryPlan.checkedMul(kvElems, f32))
        let rawIdxElems = try Qwen4GGMLMemoryPlan.checkedMul(cap, UInt64(indexerHeadDimension))
        let rawIdxBuf = Swift.max(16, try Qwen4GGMLMemoryPlan.checkedMul(rawIdxElems, f32))
        let poolIdxElems = try Qwen4GGMLMemoryPlan.checkedMul(groupCap, UInt64(indexerHeadDimension))
        let poolIdxBuf = Swift.max(16, try Qwen4GGMLMemoryPlan.checkedMul(poolIdxElems, f32))
        let qsaKVBoth = try Qwen4GGMLMemoryPlan.checkedMul(kvBuf, 2)
        let qsaIdxBoth = try Qwen4GGMLMemoryPlan.checkedAdd(rawIdxBuf, poolIdxBuf)
        let qsaPerLayer = try Qwen4GGMLMemoryPlan.checkedAdd(qsaKVBoth, qsaIdxBoth)
        let qsaTotal = try Qwen4GGMLMemoryPlan.checkedMul(qsaPerLayer, UInt64(qsaLayerCount))

        return try Qwen4GGMLMemoryPlan.checkedAdd(
            try Qwen4GGMLMemoryPlan.checkedAdd(pleTotal, gdnTotal), qsaTotal)
    }

    /// Exact resident scratch workspace bytes (`Workspace(tokenCapacity:)` + `logitsBuf`
    /// + `rotaryInvFreqBuf`) matching ``Qwen4GGMLPass/memoryAccounting`` byte-for-byte.
    public func residentWorkspaceBytes(
        prefillPassTokens: Int,
        logitsTokenCapacity: Int = 1
    ) throws -> UInt64 {
        guard prefillPassTokens >= 1 else {
            throw RunError.knobOutOfRange(
                name: "prefillPassTokens", value: "\(prefillPassTokens)", allowed: ">= 1")
        }
        guard logitsTokenCapacity >= 1 else {
            throw RunError.knobOutOfRange(
                name: "logitsTokenCapacity", value: "\(logitsTokenCapacity)", allowed: ">= 1")
        }
        let T = UInt64(prefillPassTokens)
        let f32: UInt64 = 4
        func buf(_ elems: UInt64) throws -> UInt64 {
            Swift.max(16, try Qwen4GGMLMemoryPlan.checkedMul(elems, f32))
        }

        let D = UInt64(hiddenSize)
        let S = UInt64(hyperConnectionCount)
        let SD = try Qwen4GGMLMemoryPlan.checkedMul(S, D)
        let L = UInt64(hyperConnectionLowRank)
        let Hk = UInt64(linearKeyHeadCount)
        let Hv = UInt64(linearValueHeadCount)
        let Dk = UInt64(linearKeyHeadDimension)
        let Dv = UInt64(linearValueHeadDimension)
        let keyDim = try Qwen4GGMLMemoryPlan.checkedMul(Hk, Dk)
        let valDim = try Qwen4GGMLMemoryPlan.checkedMul(Hv, Dv)
        let convChannels = try Qwen4GGMLMemoryPlan.checkedAdd(
            try Qwen4GGMLMemoryPlan.checkedMul(keyDim, 2), valDim)
        let Hq = UInt64(attentionHeadCount)
        let Hkv = UInt64(keyValueHeadCount)
        let headDim = UInt64(attentionHeadDimension)
        let idxDimTotal = try Qwen4GGMLMemoryPlan.checkedMul(
            UInt64(indexerHeadCount), UInt64(indexerHeadDimension))

        let perTokenShapes: [(count: UInt64, width: UInt64)] = [
            (8, SD),                                                    // hidden, hcNormed, hcGate, pleRawKey, pleKey, pleQuery, pleGV, pleConvIn
            (1, Swift.max(try Qwen4GGMLMemoryPlan.checkedAdd(L, S), SD)), // hcProj
            (1, L),                                                     // hcLowRank
            (4, D),                                                     // hcMixed, branchOut, pleValue, sharedDown
            (1, S),                                                     // hcInject
            (1, UInt64(pleEmbedDimension)),                             // pleEmbed
            (1, try Qwen4GGMLMemoryPlan.checkedAdd(convChannels, valDim)), // gdnQKVGate
            (3, valDim),                                                // gdnZSeparate, gdnCoreOut, gdnNormOut
            (1, try Qwen4GGMLMemoryPlan.checkedMul(2, Hv)),             // gdnBA
            (3, Hv),                                                    // gdnAlphaSeparate, gdnBeta, gdnDecay
            (1, convChannels),                                          // gdnConvOut
            (2, keyDim),                                                // gdnQNorm, gdnKNorm
            (1, try Qwen4GGMLMemoryPlan.checkedMul(try Qwen4GGMLMemoryPlan.checkedMul(Hq, 2), headDim)), // qsaQFull
            (3, try Qwen4GGMLMemoryPlan.checkedMul(Hq, headDim)),       // qsaQ, qsaGate, qsaAttnOut
            (2, try Qwen4GGMLMemoryPlan.checkedMul(Hkv, headDim)),      // qsaK, qsaV
            (2, idxDimTotal),                                           // qsaIdxQRaw, qsaIdxQ
            (1, UInt64(routedExpertCount)),                             // routerLogits
            (3, UInt64(sharedExpertIntermediateSize)),                  // sharedGate, sharedUp, sharedMid
            (1, 1),                                                     // sharedScalarGate
        ]

        var total: UInt64 = 0
        for (count, width) in perTokenShapes {
            let elems = try Qwen4GGMLMemoryPlan.checkedMul(T, width)
            let one = try buf(elems)
            let group = try Qwen4GGMLMemoryPlan.checkedMul(one, count)
            total = try Qwen4GGMLMemoryPlan.checkedAdd(total, group)
        }

        // Token-independent batched routed expert scratch buffers:
        // 3 * [K, expertInter] + [K, D] + [K] routedSlots (UInt32) + [K] routedWeights (Float).
        let K = UInt64(expertsPerToken)
        let routedInterElems = try Qwen4GGMLMemoryPlan.checkedMul(K, UInt64(expertIntermediateSize))
        let routedInterBuf = try buf(routedInterElems)
        total = try Qwen4GGMLMemoryPlan.checkedAdd(
            total, try Qwen4GGMLMemoryPlan.checkedMul(routedInterBuf, 3))
        let routedDownElems = try Qwen4GGMLMemoryPlan.checkedMul(K, D)
        total = try Qwen4GGMLMemoryPlan.checkedAdd(total, try buf(routedDownElems))
        let routedMetaBuf = try buf(K)
        total = try Qwen4GGMLMemoryPlan.checkedAdd(
            total, try Qwen4GGMLMemoryPlan.checkedMul(routedMetaBuf, 2))

        // Reusable hostPrep staging buffers in Workspace (zero per-call vm_allocate/MTLBuffer churn):
        // embStaging [T * embeddingRowBytes], engramPagesStaging [T * ngramHeadCount * engramPageBytes],
        // engramIndicesStaging [T * ngramHeadCount * 4].
        let embStagingBytes = Swift.max(
            UInt64(16), try Qwen4GGMLMemoryPlan.checkedMul(T, embeddingRowBytes))
        let totalNgramRows = try Qwen4GGMLMemoryPlan.checkedMul(T, UInt64(Swift.max(1, ngramHeadCount)))
        let engramPagesStagingBytes = Swift.max(
            UInt64(16), try Qwen4GGMLMemoryPlan.checkedMul(totalNgramRows, engramPageBytes))
        let engramIndicesStagingBytes = Swift.max(
            UInt64(16), try Qwen4GGMLMemoryPlan.checkedMul(totalNgramRows, 4))
        total = try Qwen4GGMLMemoryPlan.checkedAdd(total, embStagingBytes)
        total = try Qwen4GGMLMemoryPlan.checkedAdd(total, engramPagesStagingBytes)
        total = try Qwen4GGMLMemoryPlan.checkedAdd(total, engramIndicesStagingBytes)

        // Output logits buffer (`logitsTokenCapacity` rows of V floats) +
        // 2-stage GPU argmax+top2 buffers (`argmaxPartialBuf` + `argmaxResultBuf`).
        let logitsElems = try Qwen4GGMLMemoryPlan.checkedMul(
            UInt64(logitsTokenCapacity), UInt64(vocabularySize))
        total = try Qwen4GGMLMemoryPlan.checkedAdd(total, try buf(logitsElems))
        let argmaxPartialBytes = Swift.max(
            UInt64(16),
            try Qwen4GGMLMemoryPlan.checkedMul(
                try Qwen4GGMLMemoryPlan.checkedMul(UInt64(logitsTokenCapacity), 256), 16))
        let argmaxResultBytes = Swift.max(
            UInt64(16),
            try Qwen4GGMLMemoryPlan.checkedMul(UInt64(logitsTokenCapacity), 16))
        total = try Qwen4GGMLMemoryPlan.checkedAdd(total, argmaxPartialBytes)
        total = try Qwen4GGMLMemoryPlan.checkedAdd(total, argmaxResultBytes)
        // Partial RoPE inverse frequencies buffer.
        total = try Qwen4GGMLMemoryPlan.checkedAdd(total, try buf(UInt64(rotaryDimension / 2)))
        return total
    }

    /// Exact dedicated `mtp00` QSA KV/indexer cache bytes at `positions` token capacity
    /// (`0` when `hasMTP == false`), matching ``Qwen4GGMLPass/memoryAccounting/mtpStateBytes``.
    public func mtpStateBufferBytes(forPositions positions: Int) throws -> UInt64 {
        guard hasMTP else { return 0 }
        guard positions >= 1 else {
            throw RunError.knobOutOfRange(
                name: "plannedPositions", value: "\(positions)",
                allowed: "1...\(maximumPositionCount)")
        }
        let f32: UInt64 = 4
        let cap = UInt64(Swift.min(positions, maximumPositionCount))
        let compress = UInt64(Swift.max(1, indexerCompressRatio))
        let maxGroups = Swift.max(UInt64(1), UInt64(maximumPositionCount) / compress)
        let groupCap = Swift.min(maxGroups, Swift.max(UInt64(1), cap / compress))
        let kvHeadDim = try Qwen4GGMLMemoryPlan.checkedMul(
            UInt64(keyValueHeadCount), UInt64(attentionHeadDimension))
        let kvBuf = Swift.max(
            16, try Qwen4GGMLMemoryPlan.checkedMul(
                try Qwen4GGMLMemoryPlan.checkedMul(cap, kvHeadDim), f32))
        let rawIdxBuf = Swift.max(
            16, try Qwen4GGMLMemoryPlan.checkedMul(
                try Qwen4GGMLMemoryPlan.checkedMul(cap, UInt64(indexerHeadDimension)), f32))
        let poolIdxBuf = Swift.max(
            16, try Qwen4GGMLMemoryPlan.checkedMul(
                try Qwen4GGMLMemoryPlan.checkedMul(groupCap, UInt64(indexerHeadDimension)), f32))
        let kvBoth = try Qwen4GGMLMemoryPlan.checkedMul(kvBuf, 2)
        let idxBoth = try Qwen4GGMLMemoryPlan.checkedAdd(rawIdxBuf, poolIdxBuf)
        return try Qwen4GGMLMemoryPlan.checkedAdd(kvBoth, idxBoth)
    }

    /// Exact dedicated `MTPWorkspace` Metal buffer bytes at `maxVerifyTokens`
    /// (`0` when `hasMTP == false`), matching ``Qwen4GGMLPass/memoryAccounting/mtpWorkspaceBytes``.
    public func mtpWorkspaceBytes(maxVerifyTokens: Int) throws -> UInt64 {
        guard hasMTP else { return 0 }
        guard maxVerifyTokens >= 2 else {
            throw RunError.knobOutOfRange(
                name: "maxVerifyTokens", value: "\(maxVerifyTokens)", allowed: ">= 2")
        }
        let R = UInt64(maxVerifyTokens)
        let f32: UInt64 = 4
        func buf(_ elems: UInt64) throws -> UInt64 {
            Swift.max(16, try Qwen4GGMLMemoryPlan.checkedMul(elems, f32))
        }
        let D = UInt64(hiddenSize)
        let S = UInt64(hyperConnectionCount)
        let SD = try Qwen4GGMLMemoryPlan.checkedMul(S, D)
        let K = UInt64(expertsPerToken)

        let eBuf = try buf(try Qwen4GGMLMemoryPlan.checkedMul(R, D))               // eRaw, eNorm
        let sdBuf = try buf(try Qwen4GGMLMemoryPlan.checkedMul(R, SD))             // hInput, hNorm, verifyPreMixerStreams
        let ehBuf = try buf(try Qwen4GGMLMemoryPlan.checkedMul(
            try Qwen4GGMLMemoryPlan.checkedMul(R, SD), 2))                         // ehIn [R * S, 2 * D]
        let rkBuf = try buf(try Qwen4GGMLMemoryPlan.checkedMul(R, K))              // verifyRoutedSlots, verifyRoutedWeights
        let rkInter = try buf(
            try Qwen4GGMLMemoryPlan.checkedMul(
                try Qwen4GGMLMemoryPlan.checkedMul(R, K), UInt64(expertIntermediateSize))) // verifyRoutedGate, Up, Mid
        let rkDown = try buf(
            try Qwen4GGMLMemoryPlan.checkedMul(
                try Qwen4GGMLMemoryPlan.checkedMul(R, K), D))                       // verifyRoutedDown
        let seqIdxBuf = try buf(R)                                                 // seqIdx [R] UInt32

        // Packed 16-byte-aligned 1-TG dedup scratch (`uniqueCount` + `uniqueExperts` +
        // `uniqueMemberCounts` + `uniqueTokenIndices[maxUnique*5]` + `uniqueSlotIndices[maxUnique*5]`).
        func align16(_ bytes: UInt64) throws -> UInt64 {
            let sum = try Qwen4GGMLMemoryPlan.checkedAdd(bytes, 15)
            return sum & ~UInt64(15)
        }
        let maxUnique = try Qwen4GGMLMemoryPlan.checkedMul(R, K)
        let uniqueVecBytes = try align16(try Qwen4GGMLMemoryPlan.checkedMul(maxUnique, 4))
        let memberMatBytes = try align16(
            try Qwen4GGMLMemoryPlan.checkedMul(
                try Qwen4GGMLMemoryPlan.checkedMul(maxUnique, 5), 4))
        let dedupScratchBytes = try Qwen4GGMLMemoryPlan.checkedAdd(
            16,
            try Qwen4GGMLMemoryPlan.checkedAdd(
                try Qwen4GGMLMemoryPlan.checkedMul(uniqueVecBytes, 2),
                try Qwen4GGMLMemoryPlan.checkedMul(memberMatBytes, 2)))

        var total = try Qwen4GGMLMemoryPlan.checkedMul(eBuf, 2)
        total = try Qwen4GGMLMemoryPlan.checkedAdd(
            total, try Qwen4GGMLMemoryPlan.checkedMul(sdBuf, 3))
        total = try Qwen4GGMLMemoryPlan.checkedAdd(total, ehBuf)
        total = try Qwen4GGMLMemoryPlan.checkedAdd(
            total, try Qwen4GGMLMemoryPlan.checkedMul(rkBuf, 2))
        total = try Qwen4GGMLMemoryPlan.checkedAdd(
            total, try Qwen4GGMLMemoryPlan.checkedMul(rkInter, 3))
        total = try Qwen4GGMLMemoryPlan.checkedAdd(total, rkDown)
        total = try Qwen4GGMLMemoryPlan.checkedAdd(total, seqIdxBuf)
        total = try Qwen4GGMLMemoryPlan.checkedAdd(total, dedupScratchBytes)
        return total
    }

    /// Exact pre-verify GDN/PLE snapshot + prefix-replay Metal buffer bytes at
    /// `maxVerifyTokens` (`0` when `hasMTP == false`), matching
    /// ``Qwen4GGMLPass/memoryAccounting/rollbackBufferBytes``.
    public func rollbackBufferBytes(maxVerifyTokens: Int) throws -> UInt64 {
        guard hasMTP else { return 0 }
        guard maxVerifyTokens >= 2 else {
            throw RunError.knobOutOfRange(
                name: "maxVerifyTokens", value: "\(maxVerifyTokens)", allowed: ">= 2")
        }
        let R = UInt64(maxVerifyTokens)
        let f32: UInt64 = 4
        func buf(_ elems: UInt64) throws -> UInt64 {
            Swift.max(16, try Qwen4GGMLMemoryPlan.checkedMul(elems, f32))
        }
        let D = UInt64(hiddenSize)
        let S = UInt64(hyperConnectionCount)
        let SD = try Qwen4GGMLMemoryPlan.checkedMul(S, D)

        var total: UInt64 = 0
        if hasPLE {
            let pleHist = try Qwen4GGMLMemoryPlan.checkedMul(
                UInt64(Swift.max(0, pleConvolutionKernel - 1)), UInt64(Swift.max(1, ngramSize)))
            let pleSnap = try buf(try Qwen4GGMLMemoryPlan.checkedMul(pleHist, SD))
            let pleSaved = try buf(try Qwen4GGMLMemoryPlan.checkedMul(R, SD))
            total = try Qwen4GGMLMemoryPlan.checkedAdd(pleSnap, pleSaved)
        }

        if gdnLayerCount > 0 {
            let keyDim = try Qwen4GGMLMemoryPlan.checkedMul(
                UInt64(linearKeyHeadCount), UInt64(linearKeyHeadDimension))
            let valDim = try Qwen4GGMLMemoryPlan.checkedMul(
                UInt64(linearValueHeadCount), UInt64(linearValueHeadDimension))
            let convChannels = try Qwen4GGMLMemoryPlan.checkedAdd(
                try Qwen4GGMLMemoryPlan.checkedMul(keyDim, 2), valDim)
            let gdnConvHist = UInt64(Swift.max(0, linearConvolutionKernel - 1))
            let convSnap = try buf(try Qwen4GGMLMemoryPlan.checkedMul(gdnConvHist, convChannels))
            let recSnap = try buf(try Qwen4GGMLMemoryPlan.checkedMul(valDim, UInt64(linearKeyHeadDimension)))
            let savedQKV = try buf(try Qwen4GGMLMemoryPlan.checkedMul(R, convChannels))
            let savedGate = try buf(try Qwen4GGMLMemoryPlan.checkedMul(R, UInt64(linearValueHeadCount)))

            var perLayer = try Qwen4GGMLMemoryPlan.checkedAdd(convSnap, recSnap)
            perLayer = try Qwen4GGMLMemoryPlan.checkedAdd(perLayer, savedQKV)
            perLayer = try Qwen4GGMLMemoryPlan.checkedAdd(
                perLayer, try Qwen4GGMLMemoryPlan.checkedMul(savedGate, 2))
            let gdnTotal = try Qwen4GGMLMemoryPlan.checkedMul(perLayer, UInt64(gdnLayerCount))
            total = try Qwen4GGMLMemoryPlan.checkedAdd(total, gdnTotal)
        }
        return total
    }

    /// Largest single QSA KV or indexer `MTLBuffer` size at `positions` token capacity.
    public func maxQSAStateBufferBytes(forPositions positions: Int) throws -> UInt64 {
        guard qsaLayerCount > 0 else { return 0 }
        guard positions >= 1 else {
            throw RunError.knobOutOfRange(
                name: "plannedPositions", value: "\(positions)",
                allowed: "1...\(maximumPositionCount)")
        }
        let f32: UInt64 = 4
        let cap = UInt64(Swift.min(positions, maximumPositionCount))
        let compress = UInt64(Swift.max(1, indexerCompressRatio))
        let maxGroups = Swift.max(UInt64(1), UInt64(maximumPositionCount) / compress)
        let groupCap = Swift.min(maxGroups, Swift.max(UInt64(1), cap / compress))
        let kvHeadDim = try Qwen4GGMLMemoryPlan.checkedMul(
            UInt64(keyValueHeadCount), UInt64(attentionHeadDimension))
        let kvBuf = Swift.max(
            16, try Qwen4GGMLMemoryPlan.checkedMul(
                try Qwen4GGMLMemoryPlan.checkedMul(cap, kvHeadDim), f32))
        let rawIdxBuf = Swift.max(
            16, try Qwen4GGMLMemoryPlan.checkedMul(
                try Qwen4GGMLMemoryPlan.checkedMul(cap, UInt64(indexerHeadDimension)), f32))
        let poolIdxBuf = Swift.max(
            16, try Qwen4GGMLMemoryPlan.checkedMul(
                try Qwen4GGMLMemoryPlan.checkedMul(groupCap, UInt64(indexerHeadDimension)), f32))
        return Swift.max(kvBuf, Swift.max(rawIdxBuf, poolIdxBuf))
    }

    /// Maximum streamed head `windowRows` whose page-aligned `MTLBuffer` fits in `maximumBufferBytes`.
    public func maxStreamedHeadWindowRows(maximumBufferBytes: UInt64) -> Int {
        guard headRowBytes > 0 else { return vocabularySize }
        let page = UInt64(vm_page_size)
        let alignedLimit = (maximumBufferBytes / page) * page
        let rows = alignedLimit / headRowBytes
        return Int(Swift.min(rows, UInt64(vocabularySize)))
    }

    /// Transient per-step Metal and host buffers allocated during a forward/verify pass
    /// and released when the step completes: QSA sparse-selection score & index buffers
    /// (when `plannedPositions` enters sparse selection) and (when `.streamed`) one `Q6_K`
    /// output head window buffer plus multi-row `runStreamedHead` buffers (`winOutBuf`,
    /// host `slice`, host `assembled`) when `logitsTokenCapacity > 1`.
    /// (Token embedding and PLE n-gram staging buffers are resident in ``residentWorkspaceBytes``.)
    public func transientStepBytes(
        prefillPassTokens: Int,
        plannedPositions: Int = 1,
        headMode: Qwen4GGMLPass.HeadMode,
        logitsTokenCapacity: Int = 1
    ) throws -> UInt64 {
        let T = UInt64(Swift.max(1, prefillPassTokens))

        let headTransient: UInt64
        switch headMode {
        case .resident:
            headTransient = 0
        case .streamed(let windowRows):
            let clampedRows = UInt64(Swift.min(Swift.max(1, windowRows), vocabularySize))
            let raw = try Qwen4GGMLMemoryPlan.checkedMul(clampedRows, headRowBytes)
            let headWindowBytes = Qwen4GGMLMemoryPlan.pageAligned(raw)
            let logitsTokens = UInt64(Swift.max(1, logitsTokenCapacity))
            if logitsTokens > 1 {
                let winElems = try Qwen4GGMLMemoryPlan.checkedMul(logitsTokens, clampedRows)
                let sliceBytes = try Qwen4GGMLMemoryPlan.checkedMul(winElems, 4)
                let winOutBufBytes = Swift.max(16, sliceBytes)
                let assembledElems = try Qwen4GGMLMemoryPlan.checkedMul(
                    logitsTokens, UInt64(vocabularySize))
                let assembledBytes = try Qwen4GGMLMemoryPlan.checkedMul(assembledElems, 4)
                let multiRowExtra = try Qwen4GGMLMemoryPlan.checkedAdd(
                    try Qwen4GGMLMemoryPlan.checkedAdd(winOutBufBytes, sliceBytes),
                    assembledBytes)
                headTransient = try Qwen4GGMLMemoryPlan.checkedAdd(headWindowBytes, multiRowExtra)
            } else {
                headTransient = headWindowBytes
            }
        }

        // QSA sparse-selection transient buffers (`Qwen4GGMLPass.runQSALayerFrontAndMoEPrep`):
        // Metal `scoresBuf` + host `scoreFloats`, plus `attendedBuf`/`offsetsBuf`/`countsBuf`
        // (Metal + host arrays) whenever `plannedPositions` exceeds `firstSelectingPos`.
        var qsaSparseTransient: UInt64 = 0
        if qsaLayerCount > 0 {
            let compress = Swift.max(1, indexerCompressRatio)
            let groupBudget = Swift.max(1, indexerBudget / compress)
            let firstSelectingPos = (groupBudget + 1) * compress - 1
            let cap = Swift.min(Swift.max(1, plannedPositions), maximumPositionCount)
            if cap > firstSelectingPos {
                let maxGroups = UInt64(Swift.max(1, cap / compress))
                let scoresElems = try Qwen4GGMLMemoryPlan.checkedMul(T, maxGroups)
                let scoresOne = Swift.max(16, try Qwen4GGMLMemoryPlan.checkedMul(scoresElems, 4))
                let scoresBoth = try Qwen4GGMLMemoryPlan.checkedMul(scoresOne, 2)

                let maxAttendedPerToken = UInt64(Swift.min(cap, (groupBudget + 2) * compress))
                let attendedElems = try Qwen4GGMLMemoryPlan.checkedMul(T, maxAttendedPerToken)
                let attendedOne = Swift.max(16, try Qwen4GGMLMemoryPlan.checkedMul(attendedElems, 4))
                let attendedBoth = try Qwen4GGMLMemoryPlan.checkedMul(attendedOne, 2)

                let metaOne = Swift.max(16, try Qwen4GGMLMemoryPlan.checkedMul(T, 4))
                let metaTotal = try Qwen4GGMLMemoryPlan.checkedMul(metaOne, 4)

                qsaSparseTransient = try Qwen4GGMLMemoryPlan.checkedAdd(
                    try Qwen4GGMLMemoryPlan.checkedAdd(scoresBoth, attendedBoth), metaTotal)
            }
        }

        return try Qwen4GGMLMemoryPlan.checkedAdd(headTransient, qsaSparseTransient)
    }
}

/// Residency tiers planned for a `format_version: 3` Qwen4 GSQ-RCO container.
public enum Qwen4GGMLMemoryRung: String, Codable, Equatable, Sendable, CaseIterable {
    /// Every routed expert (`width == routedExpertCount`, `preloadFullResidency = true`)
    /// and the full `Q6_K` output head stay resident in Metal memory.
    case fullResidency = "full-residency"
    /// Full `Q6_K` output head stays resident; routed experts stream through an
    /// SLRU `GGMLExpertSlabPool` (`expertsPerToken <= width < routedExpertCount`).
    case residentHeadStreamingSLRU = "resident-head-slru"
    /// Tightest mobile tier: `Q6_K` output head streams in row windows
    /// (`headBufferBytes == 0`) while routed experts stream through an SLRU slab pool.
    case streamedHeadStreamingSLRU = "streamed-head-slru"
}

/// Device-capability-driven memory policy for ``Qwen4GGMLMemoryPlan`` (`DECISIONS.md` entry 3).
///
/// Carries no device-model constants: limits come from the caller, the running
/// `MTLDevice`, or `ProcessInfo` / `StatedDeviceCeiling`.
public struct Qwen4GGMLMemoryPolicy: Codable, Equatable, Sendable {
    public static let defaultPrefillChunkTokens = 64
    public static let defaultStreamedHeadWindowRows = 16_384
    public static let minimumStreamedHeadWindowRows = 1_024

    public var name: String
    /// Device budget ceiling (`nil` = running machine's physical memory).
    public var deviceCeilingBytes: UInt64?
    /// Physical memory of the target device (`nil` = running machine's).
    public var physicalMemoryBytes: UInt64?
    /// OS-enforced per-process memory limit (`nil` on macOS).
    public var processLimitBytes: UInt64?
    /// Effective GPU working-set ceiling after deducting entry footprint and non-weight reserve.
    /// `nil` means no additional GPU residency ceiling beyond `budgetBytes`.
    public var residencyCeilingBytes: UInt64?
    /// Largest single `MTLBuffer` allowed (`MTLDevice.maxBufferLength`); `nil` reads running device.
    public var maximumBufferBytes: UInt64?
    /// Bounded physical non-weight GPU reserve (compiled pipelines, command queues, compositor).
    public var nonWeightGPUReserveBytes: UInt64
    /// Default prefill chunk width in tokens (scaled down to 1 on ultra-tight budgets).
    public var defaultPrefillPassTokens: Int
    /// Optional explicit prefill pass length override.
    public var statedPrefillPassTokens: Int?
    /// Preferred row window size when the `Q6_K` head streams from disk.
    public var streamedHeadWindowRows: Int
    /// Optional explicit expert slab width override (still enforced against budget and `maxBufferLength`).
    public var statedExpertSlabWidth: Int?
    /// Force `.streamed(windowRows:)` output head even when a resident head would fit.
    public var prefersStreamedHead: Bool
    /// Explicit `F_NOCACHE` override for streamed reads (`nil` derives from process
    /// limit and residency). Independent of ``mapsCleanResidentWeights``.
    public var bypassesFileCache: Bool?
    /// Whether clean read-only file mappings (`PROT_READ`, `MAP_SHARED`) of
    /// resident dense/head/MTP streams are credited outside dirty `phys_footprint`
    /// when `census.mapsCleanResidentWeights` is true (default `true`).
    public var mapsCleanResidentWeights: Bool
    /// Whether ``GGMLExpertSlabPool`` hashes every expert bundle on load.
    public var verifiesExpertDigests: Bool
    /// Explicit MTP override (`nil` = auto-enable when the container carries `mtp00`
    /// and it fits within `effectiveBudgetBytes`; `false` = force off; `true` = require on).
    public var enableMTP: Bool?
    /// Maximum speculative verify batch width (`1` pending + drafts, default `5`).
    public var maxVerifyTokens: Int
    /// Optional margin gate for early stopping of MTP draft chains (default `.calibrated`).
    public var mtpGate: Qwen4MTPGate?
    /// Live process footprint held before the model was opened (`0` when unknown,
    /// e.g. in standalone dial previews). Deducted from the `3/4` device-memory
    /// working-set ceiling whenever `processLimitBytes != nil`.
    public var entryFootprintBytes: UInt64
    /// Whether a plan under an OS per-process memory limit (`processLimitBytes != nil`)
    /// may wire streamed expert slabs with best-effort `mlock` for the duration of each
    /// reply (``Qwen4GGMLMemoryPlan/locksExpertSlabs``).
    ///
    /// Capability-driven default (`DECISIONS.md` entry 3): `true` when
    /// `processLimitBytes != nil`, `false` on macOS (`processLimitBytes == nil`).
    public var locksExpertSlabs: Bool

    public init(
        name: String = "Device",
        deviceCeilingBytes: UInt64? = nil,
        physicalMemoryBytes: UInt64? = nil,
        processLimitBytes: UInt64? = nil,
        residencyCeilingBytes: UInt64? = nil,
        maximumBufferBytes: UInt64? = nil,
        nonWeightGPUReserveBytes: UInt64 = NativeGPUResidencyAccounting.nonWeightWorkingSetReserveBytes,
        defaultPrefillPassTokens: Int = Qwen4GGMLMemoryPolicy.defaultPrefillChunkTokens,
        statedPrefillPassTokens: Int? = nil,
        streamedHeadWindowRows: Int = Qwen4GGMLMemoryPolicy.defaultStreamedHeadWindowRows,
        statedExpertSlabWidth: Int? = nil,
        prefersStreamedHead: Bool = false,
        bypassesFileCache: Bool? = nil,
        mapsCleanResidentWeights: Bool = true,
        verifiesExpertDigests: Bool = false,
        enableMTP: Bool? = nil,
        maxVerifyTokens: Int = Qwen4GGMLPass.Configuration.defaultMaxVerifyTokens,
        mtpGate: Qwen4MTPGate? = .calibrated,
        entryFootprintBytes: UInt64 = 0,
        locksExpertSlabs: Bool? = nil
    ) {
        self.name = name
        self.deviceCeilingBytes = deviceCeilingBytes
        self.physicalMemoryBytes = physicalMemoryBytes
        self.processLimitBytes = processLimitBytes
        self.residencyCeilingBytes = residencyCeilingBytes
        self.maximumBufferBytes = maximumBufferBytes
        self.nonWeightGPUReserveBytes = nonWeightGPUReserveBytes
        self.defaultPrefillPassTokens = Swift.max(1, defaultPrefillPassTokens)
        self.statedPrefillPassTokens = statedPrefillPassTokens
        self.streamedHeadWindowRows = Swift.max(1, streamedHeadWindowRows)
        self.statedExpertSlabWidth = statedExpertSlabWidth
        self.prefersStreamedHead = prefersStreamedHead
        self.bypassesFileCache = bypassesFileCache
        self.mapsCleanResidentWeights = mapsCleanResidentWeights
        self.verifiesExpertDigests = verifiesExpertDigests
        self.enableMTP = enableMTP
        self.maxVerifyTokens = maxVerifyTokens
        self.mtpGate = mtpGate
        self.entryFootprintBytes = entryFootprintBytes
        self.locksExpertSlabs = locksExpertSlabs ?? (processLimitBytes != nil)
    }

    public var resolvedCeilingBytes: UInt64 {
        deviceCeilingBytes ?? ProcessInfo.processInfo.physicalMemory
    }

    public var resolvedMaximumBufferBytes: UInt64 {
        maximumBufferBytes ?? Self.runningMaximumBufferBytes ?? .max
    }

    public static let runningMaximumBufferBytes: UInt64? = {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        let len = device.maxBufferLength
        return len > 0 ? UInt64(len) : nil
    }()

    public static let runningRecommendedWorkingSetBytes: UInt64? = {
        #if targetEnvironment(simulator)
            return nil
        #else
            guard let device = MTLCreateSystemDefaultDevice() else { return nil }
            let ws = device.recommendedMaxWorkingSetSize
            return ws > 0 ? UInt64(ws) : nil
        #endif
    }()

    public static func forDevice(
        physicalMemoryBytes: UInt64? = nil,
        processLimitBytes: UInt64?,
        residencyCeilingBytes: UInt64? = nil,
        maximumBufferBytes: UInt64? = nil,
        name: String? = nil,
        entryFootprintBytes: UInt64 = 0,
        locksExpertSlabs: Bool? = nil
    ) -> Qwen4GGMLMemoryPolicy {
        let resolvedName = name ?? (processLimitBytes != nil ? "iOS" : "Mac")
        let ceiling: UInt64?
        if let limit = processLimitBytes {
            ceiling = StatedDeviceCeiling.statedCeiling(forProcessLimit: limit)
        } else {
            ceiling = physicalMemoryBytes
        }
        return Qwen4GGMLMemoryPolicy(
            name: resolvedName,
            deviceCeilingBytes: ceiling,
            physicalMemoryBytes: physicalMemoryBytes,
            processLimitBytes: processLimitBytes,
            residencyCeilingBytes: residencyCeilingBytes,
            maximumBufferBytes: maximumBufferBytes,
            entryFootprintBytes: entryFootprintBytes,
            locksExpertSlabs: locksExpertSlabs)
    }

    public static func forIOS(
        processLimitBytes: UInt64,
        physicalMemoryBytes: UInt64? = nil,
        residencyCeilingBytes: UInt64? = nil,
        maximumBufferBytes: UInt64? = nil,
        name: String = "iOS",
        entryFootprintBytes: UInt64 = 0,
        locksExpertSlabs: Bool? = nil
    ) -> Qwen4GGMLMemoryPolicy {
        forDevice(
            physicalMemoryBytes: physicalMemoryBytes,
            processLimitBytes: processLimitBytes,
            residencyCeilingBytes: residencyCeilingBytes,
            maximumBufferBytes: maximumBufferBytes,
            name: name,
            entryFootprintBytes: entryFootprintBytes,
            locksExpertSlabs: locksExpertSlabs)
    }

    public static func forMac(
        memoryBytes: UInt64? = nil,
        residencyCeilingBytes: UInt64? = nil,
        maximumBufferBytes: UInt64? = nil
    ) -> Qwen4GGMLMemoryPolicy {
        forDevice(
            physicalMemoryBytes: memoryBytes,
            processLimitBytes: nil,
            residencyCeilingBytes: residencyCeilingBytes,
            maximumBufferBytes: maximumBufferBytes,
            name: "Mac")
    }

    public static var current: Qwen4GGMLMemoryPolicy {
        forDevice(
            physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory,
            processLimitBytes: StatedDeviceCeiling.runningProcessLimitBytes,
            residencyCeilingBytes: runningRecommendedWorkingSetBytes,
            maximumBufferBytes: runningMaximumBufferBytes)
    }
}

/// Deterministic, zero-MLX, zero-inflation memory plan for ``Qwen4GGMLPass``
/// and ``Qwen4GGMLDecodeRunner``.
///
/// Prices every resident Metal buffer byte directly from
/// ``Qwen4GGMLContainer/byteBudget(expertSlabWidth:includesResidentHead:includesResidentEngram:)``
/// plus exact KV/GDN/PLE state, activation workspace, quant grid tables,
/// transient step buffers, and the bounded non-weight GPU reserve.
///
/// Automatically selects full residency (`expertSlabWidth == routedExpertCount`,
/// `preloadFullResidency == true`, `headMode == .resident`) when it fits inside
/// `effectiveBudgetBytes`; otherwise scales `expertSlabWidth` downward under
/// SLRU streaming and drops the output head to `.streamed(windowRows:)` when
/// tight, refusing budgets below the physical floor (`DECISIONS.md` entries 1 & 3).
public struct Qwen4GGMLMemoryPlan: Equatable, Sendable {
    public let rung: Qwen4GGMLMemoryRung
    /// Caller's declared budget bytes.
    public let budgetBytes: UInt64
    /// Effective planning ceiling: `min(budgetBytes, policy.residencyCeilingBytes ?? .max)`.
    public let effectiveBudgetBytes: UInt64
    /// Total sequence positions priced by this plan (`1...maximumPositionCount`).
    public let plannedPositions: Int
    /// Initial QSA KV / indexer capacity passed to ``Qwen4GGMLPass/Configuration``.
    public let initialKVCapacity: Int
    /// Maximum tokens per prefill chunk passed to ``Qwen4GGMLPass/forward(tokens:allTokenLogits:captureTrace:)``.
    public let prefillPassTokens: Int
    /// Routed-expert slab width per layer (`expertsPerToken...routedExpertCount`).
    public let expertSlabWidth: Int
    /// Total routed experts per layer in the model.
    public let routedExpertCount: Int
    /// True iff `expertSlabWidth == routedExpertCount` (triggers direct-mapped
    /// lock-free full-residency fast path with `preloadFullResidency = true`).
    public let isFullResidency: Bool
    /// Resident full `Q6_K` head or streamed row windows.
    public let headMode: Qwen4GGMLPass.HeadMode
    /// Whether descriptors open with `F_NOCACHE`.
    public let bypassesFileCache: Bool
    /// Whether `EXPB` v3 reads verify per-expert SHA-256 digests.
    public let verifiesExpertDigests: Bool
    /// Whether native Metal MTP (`mtp00`) + rollback buffers are enabled in this plan.
    public let enableMTP: Bool
    /// Maximum speculative verify batch width (`1` pending + drafts; `1` when MTP disabled).
    public let maxVerifyTokens: Int
    /// Margin gate configured for MTP draft chains (`nil` when MTP disabled or ungated).
    public let mtpGate: Qwen4MTPGate?
    /// Whether the pass wires streamed expert slabs with best-effort `mlock` for each reply
    /// (``Qwen4GGMLPass/Configuration/locksExpertSlabs``). Slabs are priced either way.
    public let locksExpertSlabs: Bool

    // MARK: Exact Byte Breakdown (Overflow-Checked UInt64)

    /// Verbatim GGML/BF16/F32 dense stream buffers (`layer00..<L` + `output_hc_*`).
    public let denseStreamBytes: UInt64
    /// Exact `EXPB` v3 slab `MTLBuffer` bytes at ``expertSlabWidth``.
    public let expertSlabBytes: UInt64
    /// Resident `Q6_K` output head bytes (`0` when ``headMode`` is `.streamed`).
    public let headBufferBytes: UInt64
    /// Exact PLE + GDN + QSA KV/indexer state bytes at ``initialKVCapacity``.
    public let stateBufferBytes: UInt64
    /// Exact ``Qwen4GGMLPass`` workspace + logits + RoPE frequency buffer bytes, and the gap
    /// filler's where experts are streamed.
    public let residentWorkspaceBytes: UInt64
    /// Resident ``GGMLQuantMetalKernels`` grid lookup table bytes.
    public let quantKernelResidentBytes: UInt64
    /// Verbatim `mtp00/mtp00-deterministic.bin` dense stream bytes (`0` when MTP disabled).
    public let mtpDenseStreamBytes: UInt64
    /// Dedicated `mtp00` QSA KV/indexer state bytes (`0` when MTP disabled).
    public let mtpStateBytes: UInt64
    /// Dedicated `MTPWorkspace` buffer bytes (`0` when MTP disabled).
    public let mtpWorkspaceBytes: UInt64
    /// Pre-verify GDN/PLE snapshot + prefix-replay buffer bytes (`0` when MTP disabled).
    public let rollbackBufferBytes: UInt64
    /// Host-heap bytes the PLE n-gram & embedding LRU caches in ``Qwen4GGMLContainer``
    /// allocate (`0` when disabled; excluded from ``totalResidentMetalBytes``
    /// and charged against ``requiredBytes`` and ``totalWorkingSetBytes``).
    public let pleHostCacheBytes: UInt64
    /// Transient per-step QSA sparse-selection and (if streamed) head window buffers.
    public let transientStepBytes: UInt64
    /// Bounded physical non-weight GPU reserve (pipelines, queues, compositor).
    public let nonWeightGPUReserveBytes: UInt64
    /// Subset of ``totalResidentMetalBytes`` backed by read-only ``CleanFileMapping``
    /// (`PROT_READ`, `MAP_SHARED`): excluded from dirty ``requiredBytes`` (`phys_footprint`)
    /// while remaining strictly capped inside GPU residency and physical RAM ceilings.
    /// Always `0` on external drives or when `policy.mapsCleanResidentWeights == false`.
    public let cleanMappedResidentBytes: UInt64

    /// Exact sum of all resident Metal buffer buckets (clean-mapped + anonymous;
    /// matches ``Qwen4GGMLPass/MemoryAccounting/totalResidentBytes``).
    public var totalResidentMetalBytes: UInt64 {
        denseStreamBytes + expertSlabBytes + headBufferBytes + stateBufferBytes
            + residentWorkspaceBytes + quantKernelResidentBytes
            + mtpDenseStreamBytes + mtpStateBytes + mtpWorkspaceBytes + rollbackBufferBytes
    }

    /// Dirty anonymous portion of ``totalResidentMetalBytes`` counted in `phys_footprint`.
    public var dirtyResidentMetalBytes: UInt64 {
        totalResidentMetalBytes >= cleanMappedResidentBytes
            ? totalResidentMetalBytes - cleanMappedResidentBytes : 0
    }

    /// Total peak GPU + host working set including clean-mapped resident buffers.
    public var totalWorkingSetBytes: UInt64 {
        totalResidentMetalBytes + pleHostCacheBytes + transientStepBytes + nonWeightGPUReserveBytes
    }

    /// Total dirty peak bytes charged against ``budgetBytes`` (`phys_footprint`):
    /// dirty anonymous resident Metal + bounded PLE host cache + transient step + non-weight GPU reserve.
    public var requiredBytes: UInt64 {
        dirtyResidentMetalBytes + pleHostCacheBytes + transientStepBytes + nonWeightGPUReserveBytes
    }

    /// Unused bytes remaining inside ``effectiveBudgetBytes``.
    public var headroomBytes: UInt64 {
        effectiveBudgetBytes >= requiredBytes ? effectiveBudgetBytes - requiredBytes : 0
    }

    /// Mirrors ``Qwen4GGMLPass`` auto-preload semantics (`true` iff ``isFullResidency``).
    public var preloadFullResidency: Bool { isFullResidency }

    /// Builds the matching ``Qwen4GGMLPass/Configuration`` for this plan.
    public func passConfiguration(
        pipelineCacheDirectory: URL? = nil
    ) -> Qwen4GGMLPass.Configuration {
        Qwen4GGMLPass.Configuration(
            expertSlabWidth: expertSlabWidth,
            headMode: headMode,
            initialKVCapacity: initialKVCapacity,
            verifiesExpertDigests: verifiesExpertDigests,
            bypassesFileCache: bypassesFileCache,
            pipelineCacheDirectory: pipelineCacheDirectory,
            enableMTP: enableMTP,
            maxVerifyTokens: enableMTP ? maxVerifyTokens : Qwen4GGMLPass.Configuration.defaultMaxVerifyTokens,
            mtpGate: enableMTP ? mtpGate : nil,
            locksExpertSlabs: locksExpertSlabs)
    }

    // MARK: Planning Entry Points

    /// Plans residency, slab width, head mode, and KV capacity directly from an
    /// opened ``Qwen4GGMLContainer``, cross-checking against
    /// ``Qwen4GGMLContainer/byteBudget(expertSlabWidth:includesResidentHead:includesResidentEngram:)``.
    public static func plan(
        container: Qwen4GGMLContainer,
        budgetBytes: UInt64,
        plannedPositions: Int,
        policy: Qwen4GGMLMemoryPolicy = .current
    ) throws -> Qwen4GGMLMemoryPlan {
        let census = try Qwen4GGMLMemoryCensus(container: container)
        let planned = try plan(
            census: census,
            budgetBytes: budgetBytes,
            plannedPositions: plannedPositions,
            policy: policy)
        let verified = try container.byteBudget(
            expertSlabWidth: planned.expertSlabWidth,
            includesResidentHead: planned.headMode == .resident,
            includesResidentEngram: false)
        let expectedHead: UInt64 = planned.headMode == .resident ? verified.headBufferBytes : 0
        let expectedMTPDense: UInt64
        if planned.enableMTP, let mtpUnit = container.mtpExpertUnits.first {
            expectedMTPDense = verified.streamBytesByUnit[mtpUnit] ?? 0
        } else {
            expectedMTPDense = 0
        }
        guard verified.totalExpertSlabBytes == planned.expertSlabBytes,
            expectedHead == planned.headBufferBytes,
            expectedMTPDense == planned.mtpDenseStreamBytes
        else {
            throw RunError.pinPlanAccountingMismatch
        }
        return planned
    }

    /// Returns the absolute physical minimum bytes required at the floor
    /// (`expertSlabWidth == statedExpertSlabWidth ?? expertsPerToken`, `.streamed`
    /// output head, `prefillPassTokens == statedPrefillPassTokens ?? 1`).
    public static func minimumFloorBytes(
        census: Qwen4GGMLMemoryCensus,
        plannedPositions: Int,
        policy: Qwen4GGMLMemoryPolicy = .current
    ) throws -> UInt64 {
        try validateGeometry(census: census, plannedPositions: plannedPositions)
        if let statedPass = policy.statedPrefillPassTokens, statedPass < 1 {
            throw RunError.knobOutOfRange(
                name: "prefillPassTokens", value: "\(statedPass)", allowed: ">= 1")
        }
        let requireMTP = (policy.enableMTP == true) && census.hasMTP
        if requireMTP && policy.maxVerifyTokens < 2 {
            throw RunError.knobOutOfRange(
                name: "maxVerifyTokens", value: "\(policy.maxVerifyTokens)", allowed: ">= 2")
        }
        let maxBufferBytes = policy.resolvedMaximumBufferBytes
        let maxWindowByBuffer = census.maxStreamedHeadWindowRows(maximumBufferBytes: maxBufferBytes)
        let rawMinWindow = resolvedMinimumHeadWindowRows(census: census, policy: policy)
        let minWindow = Swift.max(1, Swift.min(rawMinWindow, Swift.max(1, maxWindowByBuffer)))
        let floorWidth = policy.statedExpertSlabWidth ?? census.expertsPerToken
        guard floorWidth >= census.expertsPerToken, floorWidth <= census.routedExpertCount else {
            throw RunError.knobOutOfRange(
                name: "expertSlabWidth", value: "\(floorWidth)",
                allowed: "\(census.expertsPerToken)...\(census.routedExpertCount)")
        }
        let floorPassTokens = Swift.min(
            plannedPositions,
            Swift.max(1, policy.statedPrefillPassTokens ?? 1))
        let streamedBreakdown = try price(
            census: census,
            width: floorWidth,
            headMode: .streamed(windowRows: minWindow),
            plannedPositions: plannedPositions,
            prefillPassTokens: floorPassTokens,
            enableMTP: requireMTP,
            maxVerifyTokens: requireMTP ? policy.maxVerifyTokens : 1,
            policy: policy)
        var best = streamedBreakdown.requiredBytes
        if !policy.prefersStreamedHead && census.headBufferBytes <= maxBufferBytes {
            let residentBreakdown = try price(
                census: census,
                width: floorWidth,
                headMode: .resident,
                plannedPositions: plannedPositions,
                prefillPassTokens: floorPassTokens,
                enableMTP: requireMTP,
                maxVerifyTokens: requireMTP ? policy.maxVerifyTokens : 1,
                policy: policy)
            let fitsWorkingSet: Bool
            if let wsCeiling = workingSetCeilingBytes(
                policy: policy, cleanMappedBytes: residentBreakdown.cleanMappedResidentBytes)
            {
                fitsWorkingSet = residentBreakdown.totalWorkingSetBytes <= wsCeiling
            } else {
                fitsWorkingSet = true
            }
            let fitsDirtyLimit: Bool
            if let dirtyLimit = dirtyProcessLimitCeilingBytes(policy: policy) {
                fitsDirtyLimit = residentBreakdown.requiredBytes <= dirtyLimit
            } else {
                fitsDirtyLimit = true
            }
            if fitsWorkingSet && fitsDirtyLimit {
                best = Swift.min(best, residentBreakdown.requiredBytes)
            }
        }
        return best
    }

    /// Plans residency, slab width, head mode, prefill chunk width, MTP, and KV
    /// capacity from `census` and `budgetBytes`.
    public static func plan(
        census: Qwen4GGMLMemoryCensus,
        budgetBytes: UInt64,
        plannedPositions: Int,
        policy: Qwen4GGMLMemoryPolicy = .current
    ) throws -> Qwen4GGMLMemoryPlan {
        try validateGeometry(census: census, plannedPositions: plannedPositions)

        if let statedWidth = policy.statedExpertSlabWidth {
            guard statedWidth >= census.expertsPerToken, statedWidth <= census.routedExpertCount
            else {
                throw RunError.knobOutOfRange(
                    name: "expertSlabWidth", value: "\(statedWidth)",
                    allowed: "\(census.expertsPerToken)...\(census.routedExpertCount)")
            }
        }
        if let statedPass = policy.statedPrefillPassTokens, statedPass < 1 {
            throw RunError.knobOutOfRange(
                name: "prefillPassTokens", value: "\(statedPass)", allowed: ">= 1")
        }
        if policy.enableMTP == true && census.hasMTP && policy.maxVerifyTokens < 2 {
            throw RunError.knobOutOfRange(
                name: "maxVerifyTokens", value: "\(policy.maxVerifyTokens)", allowed: ">= 2")
        }

        let effectiveBudget: UInt64
        if let residencyCeiling = policy.residencyCeilingBytes {
            effectiveBudget = Swift.min(budgetBytes, residencyCeiling)
        } else {
            effectiveBudget = budgetBytes
        }

        let maxBufferBytes = policy.resolvedMaximumBufferBytes

        // Check single-buffer `MTLDevice.maxBufferLength` constraints on dense streams and QSA KV caches.
        if census.maxDenseStreamBufferBytes > maxBufferBytes {
            let floorRequired = try minimumFloorBytes(
                census: census, plannedPositions: plannedPositions, policy: policy)
            throw RunError.budgetBelowMinimum(
                declared: Swift.min(effectiveBudget, maxBufferBytes),
                minimum: Swift.max(floorRequired, census.maxDenseStreamBufferBytes),
                model: .qwen4_35BA3B)
        }
        let maxQSABuf = try census.maxQSAStateBufferBytes(forPositions: plannedPositions)
        if maxQSABuf > maxBufferBytes {
            throw RunError.promptNotSupported(
                reason: "QSA KV cache buffer at \(plannedPositions) positions (\(maxQSABuf) B) "
                    + "exceeds device maxBufferLength (\(maxBufferBytes) B)")
        }

        let maxStride = census.maxExpertBundleStride
        let maxWidthByBuffer: Int
        if maxStride == 0 {
            maxWidthByBuffer = census.routedExpertCount
        } else {
            let quotient = maxBufferBytes / maxStride
            maxWidthByBuffer = Int(Swift.min(quotient, UInt64(census.routedExpertCount)))
        }

        let initialPassTokens = Swift.min(
            plannedPositions,
            Swift.max(1, policy.statedPrefillPassTokens ?? policy.defaultPrefillPassTokens))
        let maxWindowByBuffer = census.maxStreamedHeadWindowRows(maximumBufferBytes: maxBufferBytes)
        let preferredWindow = Swift.min(
            Swift.min(Swift.max(1, policy.streamedHeadWindowRows), census.vocabularySize),
            maxWindowByBuffer)
        let minimumWindow = Swift.min(
            resolvedMinimumHeadWindowRows(census: census, policy: policy),
            maxWindowByBuffer)

        let minAllowedWidth = policy.statedExpertSlabWidth ?? census.expertsPerToken
        guard maxWidthByBuffer >= minAllowedWidth else {
            let floorRequired = try minimumFloorBytes(
                census: census, plannedPositions: plannedPositions, policy: policy)
            throw RunError.budgetBelowMinimum(
                declared: Swift.min(effectiveBudget, maxBufferBytes),
                minimum: Swift.max(floorRequired, try census.maxLayerExpertSlabBytes(width: minAllowedWidth)),
                model: .qwen4_35BA3B)
        }

        let maxAllowedWidth = Swift.min(
            policy.statedExpertSlabWidth ?? census.routedExpertCount,
            maxWidthByBuffer)

        // Candidate prefill chunk sizes: preferred first, then fallback down to 1
        // (unless the caller pinned an explicit pass size).
        var passCandidates: [Int] = [initialPassTokens]
        if policy.statedPrefillPassTokens == nil && initialPassTokens > 1 {
            var next = initialPassTokens / 2
            while next > 1 {
                passCandidates.append(next)
                next /= 2
            }
            passCandidates.append(1)
        }

        // Candidate MTP flags:
        // - explicit `false` or container has no `mtp00`: `[false]`
        // - explicit `true`: `[true]` (enforces `mtpDenseStreamBytes <= maxBufferBytes`)
        // - `nil` (auto): `[true, false]` when container has `mtp00`, `maxVerifyTokens >= 2`,
        //   and `mtpDenseStreamBytes <= maxBufferBytes`, else `[false]`.
        let mtpCandidates: [Bool]
        if !census.hasMTP || policy.enableMTP == false {
            mtpCandidates = [false]
        } else if policy.enableMTP == true {
            if census.mtpDenseStreamBytes > maxBufferBytes {
                let floorRequired = try minimumFloorBytes(
                    census: census, plannedPositions: plannedPositions, policy: policy)
                throw RunError.budgetBelowMinimum(
                    declared: Swift.min(effectiveBudget, maxBufferBytes),
                    minimum: Swift.max(floorRequired, census.mtpDenseStreamBytes),
                    model: .qwen4_35BA3B)
            }
            mtpCandidates = [true]
        } else if policy.maxVerifyTokens >= 2 && census.mtpDenseStreamBytes <= maxBufferBytes {
            mtpCandidates = [true, false]
        } else {
            mtpCandidates = [false]
        }

        for tryMTP in mtpCandidates {
            let verifyTokens = tryMTP ? policy.maxVerifyTokens : 1
            // 1. Try Rung 1 (full residency) and Rung 2 (resident head + SLRU) across pass sizes,
            //    only when the full head buffer itself fits in `MTLDevice.maxBufferLength`.
            if !policy.prefersStreamedHead && census.headBufferBytes <= maxBufferBytes {
                for passTokens in passCandidates {
                    if let candidate = try selectCandidate(
                        census: census,
                        headMode: .resident,
                        minWidth: minAllowedWidth,
                        maxWidth: maxAllowedWidth,
                        budgetBytes: budgetBytes,
                        plannedPositions: plannedPositions,
                        prefillPassTokens: passTokens,
                        enableMTP: tryMTP,
                        maxVerifyTokens: verifyTokens,
                        policy: policy)
                    {
                        return candidate
                    }
                }
            }

            // 2. Try Rung 3 (streamed Q6_K head + SLRU) across pass sizes and buffer-clamped window sizes.
            if maxWindowByBuffer >= 1 {
                var windowCandidates = [preferredWindow]
                if minimumWindow < preferredWindow {
                    windowCandidates.append(minimumWindow)
                }
                for passTokens in passCandidates {
                    for windowRows in windowCandidates where windowRows >= 1 {
                        if let candidate = try selectCandidate(
                            census: census,
                            headMode: .streamed(windowRows: windowRows),
                            minWidth: minAllowedWidth,
                            maxWidth: maxAllowedWidth,
                            budgetBytes: budgetBytes,
                            plannedPositions: plannedPositions,
                            prefillPassTokens: passTokens,
                            enableMTP: tryMTP,
                            maxVerifyTokens: verifyTokens,
                            policy: policy)
                        {
                            return candidate
                        }
                    }
                }
            } else {
                let oneRowAligned = pageAligned(census.headRowBytes)
                throw RunError.budgetBelowMinimum(
                    declared: Swift.min(effectiveBudget, maxBufferBytes),
                    minimum: oneRowAligned,
                    model: .qwen4_35BA3B)
            }
        }

        // 3. Even the physical floor exceeds effectiveBudget, dirty Jetsam ceiling, or working-set ceiling -> refuse cleanly.
        let floorRequired = try minimumFloorBytes(
            census: census, plannedPositions: plannedPositions, policy: policy)
        let dirtyBudgetCap = Swift.min(
            effectiveBudget,
            dirtyProcessLimitCeilingBytes(policy: policy) ?? UInt64.max)
        let reportedDeclared: UInt64
        if dirtyBudgetCap < floorRequired {
            reportedDeclared = dirtyBudgetCap
        } else {
            let cleanFloor = cleanMappedBytes(
                census: census,
                headMode: .streamed(windowRows: Swift.max(1, minimumWindow)),
                enableMTP: (policy.enableMTP == true) && census.hasMTP,
                policy: policy)
            if let wsCeiling = workingSetCeilingBytes(policy: policy, cleanMappedBytes: cleanFloor) {
                let wsDirty = wsCeiling > cleanFloor ? wsCeiling - cleanFloor : 0
                reportedDeclared = Swift.min(
                    dirtyBudgetCap,
                    wsDirty < floorRequired ? wsDirty : (floorRequired > 0 ? floorRequired - 1 : 0))
            } else {
                reportedDeclared = dirtyBudgetCap
            }
        }
        throw RunError.budgetBelowMinimum(
            declared: reportedDeclared,
            minimum: floorRequired,
            model: .qwen4_35BA3B)
    }

    // MARK: - Private Pricing & Selection Helpers

    /// `3/4` Jetsam dirty-footprint ceiling under an OS per-process memory limit:
    /// `processLimitBytes - processLimitBytes / 4 - policy.entryFootprintBytes`
    /// (saturating at `0`). Clean read-only `mmap` pages sit outside `phys_footprint`
    /// and are bounded separately by ``physicalMemoryCeilingBytes(policy:)``.
    /// Returns `nil` when `policy.processLimitBytes == nil`.
    static func dirtyProcessLimitCeilingBytes(policy: Qwen4GGMLMemoryPolicy) -> UInt64? {
        guard let processLimit = policy.processLimitBytes else { return nil }
        let margin = processLimit / 4
        let (taken, overflow) = policy.entryFootprintBytes.addingReportingOverflow(margin)
        return (!overflow && processLimit > taken) ? (processLimit - taken) : 0
    }

    /// `3/4` physical-RAM working-set ceiling under an OS per-process memory limit:
    /// `phys - phys / 4 - policy.entryFootprintBytes` (saturating at `0`), leaving
    /// a quarter of physical RAM free for iOS / iPadOS alongside clean-mapped weights.
    /// Returns `nil` when `policy.processLimitBytes == nil`.
    static func physicalMemoryCeilingBytes(policy: Qwen4GGMLMemoryPolicy) -> UInt64? {
        guard policy.processLimitBytes != nil else { return nil }
        let phys = policy.physicalMemoryBytes ?? ProcessInfo.processInfo.physicalMemory
        let margin = phys / 4
        let (taken, overflow) = policy.entryFootprintBytes.addingReportingOverflow(margin)
        return (!overflow && phys > taken) ? (phys - taken) : 0
    }

    /// Combined ceiling on `totalWorkingSetBytes` (`requiredBytes + cleanMappedResidentBytes`):
    /// - Always enforces `policy.residencyCeilingBytes`.
    /// - Whenever `policy.processLimitBytes != nil` (iOS / iPadOS), caps total working set to
    ///   `phys - phys / 4 - policy.entryFootprintBytes` (leaving `1/4` of physical RAM free),
    ///   while ``dirtyProcessLimitCeilingBytes(policy:)`` separately caps dirty `requiredBytes`
    ///   to `processLimitBytes - processLimitBytes / 4 - policy.entryFootprintBytes` (leaving
    ///   `1/4` of Jetsam headroom free without double-penalizing clean read-only `mmap` pages).
    /// - On macOS (`policy.processLimitBytes == nil`), when clean-mapped bytes are credited
    ///   outside dirty `phys_footprint`, caps total working set below `phys - phys / 16`.
    static func workingSetCeilingBytes(
        policy: Qwen4GGMLMemoryPolicy,
        cleanMappedBytes: UInt64
    ) -> UInt64? {
        var ceiling = policy.residencyCeilingBytes
        if let physCeiling = physicalMemoryCeilingBytes(policy: policy) {
            ceiling = ceiling.map { (existing: UInt64) -> UInt64 in
                Swift.min(existing, physCeiling)
            } ?? physCeiling
        } else if cleanMappedBytes > 0 {
            let phys = policy.physicalMemoryBytes ?? ProcessInfo.processInfo.physicalMemory
            let osHeadroom = phys / 16
            let physCeiling = phys > osHeadroom ? phys - osHeadroom : 0
            ceiling = ceiling.map { (existing: UInt64) -> UInt64 in
                Swift.min(existing, physCeiling)
            } ?? physCeiling
        }
        return ceiling
    }

    /// Whether streamed expert slabs may be wired with best-effort `mlock` for the duration of
    /// each reply (unwired immediately on reply end, failure, cancellation, shutdown, or OS
    /// memory pressure). Enabled on `processLimitBytes != nil` devices when
    /// `policy.locksExpertSlabs` is `true`, dirty `requiredBytes` fits within the `3/4`
    /// Jetsam ceiling (`dirtyProcessLimitCeilingBytes(policy:)`), and `totalWorkingSetBytes`
    /// fits within the `3/4` physical-RAM ceiling (`physicalMemoryCeilingBytes(policy:)`).
    /// Never wires on macOS (`policy.processLimitBytes == nil`).
    static func mayLockExpertSlabs(
        requiredBytes: UInt64? = nil,
        totalWorkingSetBytes: UInt64,
        policy: Qwen4GGMLMemoryPolicy
    ) -> Bool {
        guard policy.locksExpertSlabs,
            let dirtyCeiling = dirtyProcessLimitCeilingBytes(policy: policy),
            let physCeiling = physicalMemoryCeilingBytes(policy: policy)
        else { return false }
        let dirty = requiredBytes ?? totalWorkingSetBytes
        return dirty <= dirtyCeiling && totalWorkingSetBytes <= physCeiling
    }

    static func cleanMappedBytes(
        census: Qwen4GGMLMemoryCensus,
        headMode: Qwen4GGMLPass.HeadMode,
        enableMTP: Bool,
        policy: Qwen4GGMLMemoryPolicy
    ) -> UInt64 {
        guard census.mapsCleanResidentWeights && policy.mapsCleanResidentWeights else { return 0 }
        let denseMax = (try? census.denseStreamBytes()) ?? UInt64.max
        let cleanDense = Swift.min(census.cleanMappableDenseBytes, denseMax)
        let cleanHead: UInt64 =
            headMode == .resident
            ? Swift.min(census.cleanMappableHeadBytes, census.headBufferBytes)
            : 0
        let cleanMTP: UInt64 =
            enableMTP
            ? Swift.min(census.cleanMappableMTPDenseBytes, census.mtpDenseStreamBytes)
            : 0
        let (s1, o1) = cleanDense.addingReportingOverflow(cleanHead)
        let (s2, o2) = (o1 ? UInt64.max : s1).addingReportingOverflow(cleanMTP)
        return (o1 || o2) ? UInt64.max : s2
    }

    private struct PriceBreakdown {
        let denseStreamBytes: UInt64
        let expertSlabBytes: UInt64
        let headBufferBytes: UInt64
        let stateBufferBytes: UInt64
        let residentWorkspaceBytes: UInt64
        let quantKernelResidentBytes: UInt64
        let mtpDenseStreamBytes: UInt64
        let mtpStateBytes: UInt64
        let mtpWorkspaceBytes: UInt64
        let rollbackBufferBytes: UInt64
        let pleHostCacheBytes: UInt64
        let transientStepBytes: UInt64
        let nonWeightGPUReserveBytes: UInt64
        let cleanMappedResidentBytes: UInt64
        let totalWorkingSetBytes: UInt64
        let requiredBytes: UInt64
    }

    private static func selectCandidate(
        census: Qwen4GGMLMemoryCensus,
        headMode: Qwen4GGMLPass.HeadMode,
        minWidth: Int,
        maxWidth: Int,
        budgetBytes: UInt64,
        plannedPositions: Int,
        prefillPassTokens: Int,
        enableMTP: Bool,
        maxVerifyTokens: Int,
        policy: Qwen4GGMLMemoryPolicy
    ) throws -> Qwen4GGMLMemoryPlan? {
        guard minWidth <= maxWidth else { return nil }

        let fixedCost = try fixedBytesExcludingExperts(
            census: census,
            headMode: headMode,
            plannedPositions: plannedPositions,
            prefillPassTokens: prefillPassTokens,
            enableMTP: enableMTP,
            maxVerifyTokens: maxVerifyTokens,
            policy: policy)

        let cleanMapped = fixedCost.cleanMappedResidentBytes
        var dirtyBudgetCap = budgetBytes
        if let jetsamDirtyCeiling = dirtyProcessLimitCeilingBytes(policy: policy) {
            dirtyBudgetCap = Swift.min(dirtyBudgetCap, jetsamDirtyCeiling)
        }
        let wsCeiling = workingSetCeilingBytes(policy: policy, cleanMappedBytes: cleanMapped)
        let candidateEffectiveDirtyBudget: UInt64
        if let wsCeiling {
            guard wsCeiling >= fixedCost.totalFixedWorkingSet else { return nil }
            let wsDirtyCeiling = wsCeiling - cleanMapped
            candidateEffectiveDirtyBudget = Swift.min(dirtyBudgetCap, wsDirtyCeiling)
        } else {
            candidateEffectiveDirtyBudget = dirtyBudgetCap
        }
        guard candidateEffectiveDirtyBudget >= fixedCost.totalFixedDirty else { return nil }
        let remainingForExperts = candidateEffectiveDirtyBudget - fixedCost.totalFixedDirty

        let perSlot = try census.expertStrideSumPerSlot()
        let chosenWidth: Int
        if perSlot == 0 {
            chosenWidth = maxWidth
        } else {
            var maxAffordable = remainingForExperts / perSlot
            if maxAffordable < UInt64(census.routedExpertCount) {
                // Streamed experts bring the gap filler's buffer with them.
                let filler = gapFillerBytes(census: census, width: minWidth)
                maxAffordable = (remainingForExperts - Swift.min(filler, remainingForExperts)) / perSlot
            }
            guard maxAffordable >= UInt64(minWidth) else { return nil }
            chosenWidth = Int(Swift.min(maxAffordable, UInt64(maxWidth)))
        }

        let breakdown = try price(
            census: census,
            width: chosenWidth,
            headMode: headMode,
            plannedPositions: plannedPositions,
            prefillPassTokens: prefillPassTokens,
            enableMTP: enableMTP,
            maxVerifyTokens: maxVerifyTokens,
            policy: policy)
        guard breakdown.requiredBytes <= candidateEffectiveDirtyBudget else { return nil }
        if let wsCeiling {
            guard breakdown.totalWorkingSetBytes <= wsCeiling else { return nil }
        }

        let isFull = (chosenWidth == census.routedExpertCount)
        let rung: Qwen4GGMLMemoryRung
        switch headMode {
        case .resident:
            rung = isFull ? .fullResidency : .residentHeadStreamingSLRU
        case .streamed:
            rung = .streamedHeadStreamingSLRU
        }

        let resolvedBypass: Bool
        if let explicit = policy.bypassesFileCache {
            resolvedBypass = explicit
        } else {
            resolvedBypass = (policy.processLimitBytes != nil) || !isFull
        }

        return Qwen4GGMLMemoryPlan(
            rung: rung,
            budgetBytes: budgetBytes,
            effectiveBudgetBytes: candidateEffectiveDirtyBudget,
            plannedPositions: plannedPositions,
            initialKVCapacity: Swift.min(plannedPositions, census.maximumPositionCount),
            prefillPassTokens: prefillPassTokens,
            expertSlabWidth: chosenWidth,
            routedExpertCount: census.routedExpertCount,
            isFullResidency: isFull,
            headMode: headMode,
            bypassesFileCache: resolvedBypass,
            verifiesExpertDigests: policy.verifiesExpertDigests,
            enableMTP: enableMTP,
            maxVerifyTokens: enableMTP ? maxVerifyTokens : 1,
            mtpGate: enableMTP ? policy.mtpGate : nil,
            locksExpertSlabs: !isFull
                && mayLockExpertSlabs(
                    requiredBytes: breakdown.requiredBytes,
                    totalWorkingSetBytes: breakdown.totalWorkingSetBytes,
                    policy: policy),
            denseStreamBytes: breakdown.denseStreamBytes,
            expertSlabBytes: breakdown.expertSlabBytes,
            headBufferBytes: breakdown.headBufferBytes,
            stateBufferBytes: breakdown.stateBufferBytes,
            residentWorkspaceBytes: breakdown.residentWorkspaceBytes,
            quantKernelResidentBytes: breakdown.quantKernelResidentBytes,
            mtpDenseStreamBytes: breakdown.mtpDenseStreamBytes,
            mtpStateBytes: breakdown.mtpStateBytes,
            mtpWorkspaceBytes: breakdown.mtpWorkspaceBytes,
            rollbackBufferBytes: breakdown.rollbackBufferBytes,
            pleHostCacheBytes: breakdown.pleHostCacheBytes,
            transientStepBytes: breakdown.transientStepBytes,
            nonWeightGPUReserveBytes: breakdown.nonWeightGPUReserveBytes,
            cleanMappedResidentBytes: breakdown.cleanMappedResidentBytes)
    }

    private struct FixedCost {
        let denseStreamBytes: UInt64
        let headBufferBytes: UInt64
        let stateBufferBytes: UInt64
        let residentWorkspaceBytes: UInt64
        let quantKernelResidentBytes: UInt64
        let mtpDenseStreamBytes: UInt64
        let mtpStateBytes: UInt64
        let mtpWorkspaceBytes: UInt64
        let rollbackBufferBytes: UInt64
        let pleHostCacheBytes: UInt64
        let transientStepBytes: UInt64
        let nonWeightGPUReserveBytes: UInt64
        let cleanMappedResidentBytes: UInt64
        let totalFixedWorkingSet: UInt64
        let totalFixedDirty: UInt64
    }

    private static func fixedBytesExcludingExperts(
        census: Qwen4GGMLMemoryCensus,
        headMode: Qwen4GGMLPass.HeadMode,
        plannedPositions: Int,
        prefillPassTokens: Int,
        enableMTP: Bool,
        maxVerifyTokens: Int,
        policy: Qwen4GGMLMemoryPolicy
    ) throws -> FixedCost {
        let dense = try census.denseStreamBytes()
        let head: UInt64 = headMode == .resident ? census.headBufferBytes : 0
        let state = try census.stateBufferBytes(forPositions: plannedPositions)
        let workspaceTokens = enableMTP ? Swift.max(prefillPassTokens, maxVerifyTokens) : prefillPassTokens
        let logitsTokens = enableMTP ? maxVerifyTokens : 1
        let workspace = try census.residentWorkspaceBytes(
            prefillPassTokens: workspaceTokens,
            logitsTokenCapacity: logitsTokens)
        let quant = UInt64(GGMLQuantMetalKernels.gridTablesByteCount)
        let mtpDense: UInt64 = enableMTP ? census.mtpDenseStreamBytes : 0
        let mtpState: UInt64 = enableMTP ? try census.mtpStateBufferBytes(forPositions: plannedPositions) : 0
        let mtpWorkspace: UInt64 = enableMTP ? try census.mtpWorkspaceBytes(maxVerifyTokens: maxVerifyTokens) : 0
        let rollback: UInt64 = enableMTP ? try census.rollbackBufferBytes(maxVerifyTokens: maxVerifyTokens) : 0
        let pleHostCache: UInt64 = census.pleHostCacheBytes
        let transient = try census.transientStepBytes(
            prefillPassTokens: workspaceTokens,
            plannedPositions: plannedPositions,
            headMode: headMode,
            logitsTokenCapacity: logitsTokens)

        var sum = try checkedAdd(dense, head)
        sum = try checkedAdd(sum, state)
        sum = try checkedAdd(sum, workspace)
        sum = try checkedAdd(sum, quant)
        sum = try checkedAdd(sum, mtpDense)
        sum = try checkedAdd(sum, mtpState)
        sum = try checkedAdd(sum, mtpWorkspace)
        sum = try checkedAdd(sum, rollback)
        sum = try checkedAdd(sum, pleHostCache)
        sum = try checkedAdd(sum, transient)
        sum = try checkedAdd(sum, policy.nonWeightGPUReserveBytes)

        let rawClean = cleanMappedBytes(
            census: census, headMode: headMode, enableMTP: enableMTP, policy: policy)
        let cleanCap = try checkedAdd(try checkedAdd(dense, head), mtpDense)
        let cleanMapped = Swift.min(rawClean, cleanCap)
        let totalFixedDirty = sum - cleanMapped

        return FixedCost(
            denseStreamBytes: dense,
            headBufferBytes: head,
            stateBufferBytes: state,
            residentWorkspaceBytes: workspace,
            quantKernelResidentBytes: quant,
            mtpDenseStreamBytes: mtpDense,
            mtpStateBytes: mtpState,
            mtpWorkspaceBytes: mtpWorkspace,
            rollbackBufferBytes: rollback,
            pleHostCacheBytes: pleHostCache,
            transientStepBytes: transient,
            nonWeightGPUReserveBytes: policy.nonWeightGPUReserveBytes,
            cleanMappedResidentBytes: cleanMapped,
            totalFixedWorkingSet: sum,
            totalFixedDirty: totalFixedDirty)
    }

    private static func price(
        census: Qwen4GGMLMemoryCensus,
        width: Int,
        headMode: Qwen4GGMLPass.HeadMode,
        plannedPositions: Int,
        prefillPassTokens: Int,
        enableMTP: Bool,
        maxVerifyTokens: Int,
        policy: Qwen4GGMLMemoryPolicy
    ) throws -> PriceBreakdown {
        let fixed = try fixedBytesExcludingExperts(
            census: census,
            headMode: headMode,
            plannedPositions: plannedPositions,
            prefillPassTokens: prefillPassTokens,
            enableMTP: enableMTP,
            maxVerifyTokens: maxVerifyTokens,
            policy: policy)
        let experts = try census.expertSlabBytes(width: width)
        let filler = gapFillerBytes(census: census, width: width)
        let variable = try checkedAdd(experts, filler)
        let totalWorkingSet = try checkedAdd(fixed.totalFixedWorkingSet, variable)
        let required = try checkedAdd(fixed.totalFixedDirty, variable)
        return PriceBreakdown(
            denseStreamBytes: fixed.denseStreamBytes,
            expertSlabBytes: experts,
            headBufferBytes: fixed.headBufferBytes,
            stateBufferBytes: fixed.stateBufferBytes,
            residentWorkspaceBytes: try checkedAdd(fixed.residentWorkspaceBytes, filler),
            quantKernelResidentBytes: fixed.quantKernelResidentBytes,
            mtpDenseStreamBytes: fixed.mtpDenseStreamBytes,
            mtpStateBytes: fixed.mtpStateBytes,
            mtpWorkspaceBytes: fixed.mtpWorkspaceBytes,
            rollbackBufferBytes: fixed.rollbackBufferBytes,
            pleHostCacheBytes: fixed.pleHostCacheBytes,
            transientStepBytes: fixed.transientStepBytes,
            nonWeightGPUReserveBytes: fixed.nonWeightGPUReserveBytes,
            cleanMappedResidentBytes: fixed.cleanMappedResidentBytes,
            totalWorkingSetBytes: totalWorkingSet,
            requiredBytes: required)
    }

    /// What the pass holds at slab width `width` to fill the GPU's gaps.
    private static func gapFillerBytes(census: Qwen4GGMLMemoryCensus, width: Int) -> UInt64 {
        UInt64(Qwen4GGMLPass.Configuration.defaultGapFillerBytes(
            streamsExperts: width < census.routedExpertCount))
    }

    private static func validateGeometry(
        census: Qwen4GGMLMemoryCensus,
        plannedPositions: Int
    ) throws {
        guard census.numberOfLayers >= 1,
            census.expertsPerToken >= 1,
            census.routedExpertCount >= census.expertsPerToken,
            census.vocabularySize >= 1,
            census.maximumPositionCount >= 1,
            !census.expertBundleStridesByLayer.isEmpty
        else {
            throw RunError.pinPlanInvalid("invalid Qwen4 GGML container geometry")
        }
        guard plannedPositions >= 1 else {
            throw RunError.knobOutOfRange(
                name: "plannedPositions", value: "\(plannedPositions)",
                allowed: "1...\(census.maximumPositionCount)")
        }
        guard plannedPositions <= census.maximumPositionCount else {
            throw RunError.promptNotSupported(
                reason: "this conversation would reach \(plannedPositions) positions; "
                    + "container holds at most \(census.maximumPositionCount)")
        }
    }

    private static func resolvedMinimumHeadWindowRows(
        census: Qwen4GGMLMemoryCensus,
        policy: Qwen4GGMLMemoryPolicy
    ) -> Int {
        let preferred = Swift.min(Swift.max(1, policy.streamedHeadWindowRows), census.vocabularySize)
        return Swift.min(
            preferred,
            Swift.min(Qwen4GGMLMemoryPolicy.minimumStreamedHeadWindowRows, census.vocabularySize))
    }

    static func pageAligned(_ rawBytes: UInt64) -> UInt64 {
        let page = UInt64(vm_page_size)
        let clamped = Swift.max(1, rawBytes)
        let (padded, overflow) = clamped.addingReportingOverflow(page - 1)
        return overflow ? UInt64.max - (UInt64.max % page) : (padded / page) * page
    }

    static func checkedAdd(_ lhs: UInt64, _ rhs: UInt64) throws -> UInt64 {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        guard !overflow else {
            throw RunError.pinPlanInvalid("Qwen4 GGML memory accounting overflow on addition")
        }
        return sum
    }

    static func checkedMul(_ lhs: UInt64, _ rhs: UInt64) throws -> UInt64 {
        let (prod, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow else {
            throw RunError.pinPlanInvalid("Qwen4 GGML memory accounting overflow on multiplication")
        }
        return prod
    }
}

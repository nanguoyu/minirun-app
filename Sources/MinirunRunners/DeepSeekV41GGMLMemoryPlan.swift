import Darwin
import Foundation
import Metal
import MinirunKit
import ModelAdapters
import StorageCore

/// Exact byte and geometry census of a `format_version: 2` (`layout: "gguf"`)
/// DeepSeek-V4.1 GSQ-RCO container priced by ``DeepSeekV41GGMLMemoryPlan``.
///
/// Every resident byte figure comes directly from
/// ``DeepSeekV41GGMLContainer/byteBudget(expertSlabWidth:residentDenseStreams:includesResidentHead:includesResidentEmbedding:includesResidentEngram:)``
/// and the v2 manifest with zero BF16 dense dequantization inflation and zero
/// MLX dependency.
public struct DeepSeekV41GGMLMemoryCensus: Codable, Equatable, Sendable {
    // MARK: Model Geometry

    public var numberOfLayers: Int
    public var hiddenSize: Int
    public var vocabularySize: Int
    public var maximumPositionCount: Int
    public var hyperConnectionMultiplicity: Int
    public var numberOfAttentionHeads: Int
    public var attentionHeadDimension: Int
    public var ropeHeadDimension: Int
    public var queryLowRank: Int
    public var outputGroups: Int
    public var outputLowRank: Int
    public var slidingWindow: Int
    /// Compression ratio for each KV-source layer (`config.keyValueSourceLayers`).
    public var kvSourceRatios: [Int]
    /// Compression ratio for each index-source layer (`config.indexSourceLayers`).
    public var indexSourceRatios: [Int]
    public var indexHeadCount: Int
    public var indexHeadDimension: Int
    public var indexTopK: Int
    public var routedExpertCount: Int
    public var expertsPerToken: Int
    public var expertIntermediateSize: Int
    public var engramLayerCount: Int
    public var engramMaximumNGramSize: Int
    public var engramHeadCount: Int
    public var engramHeadDimension: Int

    // MARK: Exact Byte Census (Page-Aligned Resident Metal Buffers)

    /// Sum of page-aligned deterministic stream buffers for decoder layers `layer00..<L`.
    public var layerDenseStreamBytes: UInt64
    /// Largest single decoder layer deterministic stream buffer (`max(layer00..<L)`).
    public var maxLayerDenseStreamBytes: UInt64
    /// Page-aligned `global00-deterministic.bin` (`output_norm.weight`) buffer, always resident.
    public var globalNormStreamBytes: UInt64
    /// Exact page-aligned `MTLBuffer` bytes for the full `Q5_K` output head (`output.weight`).
    public var headBufferBytes: UInt64
    /// Encoded bytes per row of `output.weight` (`Q5_K` row stride).
    public var headRowBytes: UInt64
    /// Encoded bytes per row of `token_embd.weight` (streamed per token, never resident).
    public var embeddingRowBytes: UInt64
    /// Maximum page size of the split `MNRNENG1` v3 Engram tables (typically 4 KiB; `0` when absent).
    public var engramPageBytes: UInt64
    /// Total on-disk bytes across all split `MNRNENG1` v3 Engram tables (streamed per token).
    public var engramFileBytes: UInt64
    /// Exact 1-slot `bundleStride` bytes for each routed-expert layer `0..<L` in the slab pool.
    public var expertBundleStridesByLayer: [UInt64]
    /// Whether resident dense/head streams are eligible for read-only
    /// ``CleanFileMapping`` (`PROT_READ`, `MAP_SHARED`) outside dirty `phys_footprint`
    /// (true on local internal non-removable storage; false on external drives).
    public var mapsCleanResidentWeights: Bool
    /// Clean-mappable resident dense stream bytes (`layer00..<L` + `global00`).
    public var cleanMappableDenseBytes: UInt64
    /// Clean-mappable `global00-deterministic.bin` bytes (credited in Rung 4 streamed-dense mode).
    public var cleanMappableGlobalNormBytes: UInt64
    /// Clean-mappable full `Q5_K` output head bytes (`0` when ineligible).
    public var cleanMappableHeadBytes: UInt64
    /// Clean-mappable MTP dense stream bytes (always `0` for V4.1 backbone containers).
    public var cleanMappableMTPDenseBytes: UInt64
    /// Exact host bytes allocated by the bounded split Engram page and embedding row
    /// ``ByteBlockLRUCache`` instances in ``DeepSeekV41GGMLContainer`` (`0` when disabled).
    public var engramHostCacheBytes: UInt64

    public init(
        numberOfLayers: Int,
        hiddenSize: Int,
        vocabularySize: Int,
        maximumPositionCount: Int,
        hyperConnectionMultiplicity: Int,
        numberOfAttentionHeads: Int,
        attentionHeadDimension: Int,
        ropeHeadDimension: Int,
        queryLowRank: Int,
        outputGroups: Int,
        outputLowRank: Int,
        slidingWindow: Int,
        kvSourceRatios: [Int],
        indexSourceRatios: [Int],
        indexHeadCount: Int,
        indexHeadDimension: Int,
        indexTopK: Int,
        routedExpertCount: Int,
        expertsPerToken: Int,
        expertIntermediateSize: Int,
        engramLayerCount: Int,
        engramMaximumNGramSize: Int,
        engramHeadCount: Int,
        engramHeadDimension: Int,
        layerDenseStreamBytes: UInt64,
        maxLayerDenseStreamBytes: UInt64,
        globalNormStreamBytes: UInt64,
        headBufferBytes: UInt64,
        headRowBytes: UInt64,
        embeddingRowBytes: UInt64,
        engramPageBytes: UInt64,
        engramFileBytes: UInt64,
        expertBundleStridesByLayer: [UInt64],
        mapsCleanResidentWeights: Bool = false,
        cleanMappableDenseBytes: UInt64? = nil,
        cleanMappableHeadBytes: UInt64? = nil,
        cleanMappableGlobalNormBytes: UInt64? = nil,
        cleanMappableMTPDenseBytes: UInt64 = 0,
        engramHostCacheBytes: UInt64 = 0
    ) {
        self.numberOfLayers = numberOfLayers
        self.hiddenSize = hiddenSize
        self.vocabularySize = vocabularySize
        self.maximumPositionCount = maximumPositionCount
        self.hyperConnectionMultiplicity = hyperConnectionMultiplicity
        self.numberOfAttentionHeads = numberOfAttentionHeads
        self.attentionHeadDimension = attentionHeadDimension
        self.ropeHeadDimension = ropeHeadDimension
        self.queryLowRank = queryLowRank
        self.outputGroups = outputGroups
        self.outputLowRank = outputLowRank
        self.slidingWindow = slidingWindow
        self.kvSourceRatios = kvSourceRatios
        self.indexSourceRatios = indexSourceRatios
        self.indexHeadCount = indexHeadCount
        self.indexHeadDimension = indexHeadDimension
        self.indexTopK = indexTopK
        self.routedExpertCount = routedExpertCount
        self.expertsPerToken = expertsPerToken
        self.expertIntermediateSize = expertIntermediateSize
        self.engramLayerCount = engramLayerCount
        self.engramMaximumNGramSize = engramMaximumNGramSize
        self.engramHeadCount = engramHeadCount
        self.engramHeadDimension = engramHeadDimension
        self.layerDenseStreamBytes = layerDenseStreamBytes
        self.maxLayerDenseStreamBytes = maxLayerDenseStreamBytes
        self.globalNormStreamBytes = globalNormStreamBytes
        self.headBufferBytes = headBufferBytes
        self.headRowBytes = headRowBytes
        self.embeddingRowBytes = embeddingRowBytes
        self.engramPageBytes = engramPageBytes
        self.engramFileBytes = engramFileBytes
        self.expertBundleStridesByLayer = expertBundleStridesByLayer
        self.mapsCleanResidentWeights = mapsCleanResidentWeights
        let (denseSum, denseOverflow) = layerDenseStreamBytes.addingReportingOverflow(
            globalNormStreamBytes)
        let maxDense = denseOverflow ? UInt64.max : denseSum
        self.cleanMappableDenseBytes = mapsCleanResidentWeights
            ? Swift.min(cleanMappableDenseBytes ?? maxDense, maxDense)
            : 0
        self.cleanMappableGlobalNormBytes = mapsCleanResidentWeights
            ? Swift.min(cleanMappableGlobalNormBytes ?? globalNormStreamBytes, globalNormStreamBytes)
            : 0
        self.cleanMappableHeadBytes = mapsCleanResidentWeights
            ? Swift.min(cleanMappableHeadBytes ?? headBufferBytes, headBufferBytes)
            : 0
        self.cleanMappableMTPDenseBytes = mapsCleanResidentWeights ? cleanMappableMTPDenseBytes : 0
        self.engramHostCacheBytes = engramHostCacheBytes
    }

    /// Derives the exact byte and geometry census from an opened ``DeepSeekV41GGMLContainer``
    /// via ``DeepSeekV41GGMLContainer/byteBudget(expertSlabWidth:residentDenseStreams:includesResidentHead:includesResidentEmbedding:includesResidentEngram:)``.
    public init(container: DeepSeekV41GGMLContainer) throws {
        let c = container.config
        let unitBudget = try container.byteBudget(
            expertSlabWidth: 1,
            residentDenseStreams: true,
            includesResidentHead: true,
            includesResidentEmbedding: false,
            includesResidentEngram: false)

        var layerDenseTotal: UInt64 = 0
        var maxLayerDense: UInt64 = 0
        var cleanDenseTotal: UInt64 = 0
        for il in 0..<c.numberOfLayers {
            let unit = DeepSeekV41GGMLManifest.layerUnit(il)
            guard let unitBytes = unitBudget.streamBytesByUnit[unit] else {
                throw DeepSeekV41Error.artifact(
                    "DeepSeekV41GGMLMemoryCensus: container byteBudget missing stream unit \(unit)")
            }
            layerDenseTotal = try DeepSeekV41GGMLMemoryPlan.checkedAdd(layerDenseTotal, unitBytes)
            maxLayerDense = Swift.max(maxLayerDense, unitBytes)
            if container.canCleanMapUnitStream(unit: unit) {
                cleanDenseTotal = try DeepSeekV41GGMLMemoryPlan.checkedAdd(cleanDenseTotal, unitBytes)
            }
        }
        guard let globalNormBytes = unitBudget.streamBytesByUnit["global00"] else {
            throw DeepSeekV41Error.artifact(
                "DeepSeekV41GGMLMemoryCensus: container byteBudget missing stream unit global00")
        }
        let cleanGlobalNormBytes: UInt64 =
            container.canCleanMapUnitStream(unit: "global00") ? globalNormBytes : 0
        cleanDenseTotal = try DeepSeekV41GGMLMemoryPlan.checkedAdd(
            cleanDenseTotal, cleanGlobalNormBytes)
        let cleanHeadBytes: UInt64 =
            container.canCleanMapFullHead() ? unitBudget.headBufferBytes : 0
        let mapsClean =
            container.isOnInternalNonRemovableStorage
            && (cleanDenseTotal > 0 || cleanHeadBytes > 0)

        let orderedExpertLayers = unitBudget.expertSlabBytesByLayer.keys.sorted()
        let strides: [UInt64] = orderedExpertLayers.compactMap {
            unitBudget.expertSlabBytesByLayer[$0]
        }
        guard strides.count == orderedExpertLayers.count, !strides.isEmpty else {
            throw DeepSeekV41Error.artifact(
                "DeepSeekV41GGMLMemoryCensus: container byteBudget reported no routed-expert slabs")
        }

        let kvRatios = try c.keyValueSourceLayers.map { try c.compressionRatio(block: $0) }
        let idxRatios = try c.indexSourceLayers.map { try c.compressionRatio(block: $0) }
        let maxEngramPage = UInt64(container.engramLayouts.values.map(\.pageBytes).max() ?? 0)

        self.init(
            numberOfLayers: c.numberOfLayers,
            hiddenSize: c.hiddenSize,
            vocabularySize: c.vocabularySize,
            maximumPositionCount: c.maximumPositionCount,
            hyperConnectionMultiplicity: c.hyperConnectionMultiplicity,
            numberOfAttentionHeads: c.numberOfAttentionHeads,
            attentionHeadDimension: c.attentionHeadDimension,
            ropeHeadDimension: c.ropeHeadDimension,
            queryLowRank: c.queryLowRank,
            outputGroups: c.outputGroups,
            outputLowRank: c.outputLowRank,
            slidingWindow: c.slidingWindow,
            kvSourceRatios: kvRatios,
            indexSourceRatios: idxRatios,
            indexHeadCount: c.indexHeadCount,
            indexHeadDimension: c.indexHeadDimension,
            indexTopK: c.indexTopK,
            routedExpertCount: c.routedExpertCount,
            expertsPerToken: c.expertsPerToken,
            expertIntermediateSize: c.expertIntermediateSize,
            engramLayerCount: c.engramLayerIDs.count,
            engramMaximumNGramSize: c.engramMaximumNGramSize,
            engramHeadCount: c.engramHeadCount,
            engramHeadDimension: c.engramHeadDimension,
            layerDenseStreamBytes: layerDenseTotal,
            maxLayerDenseStreamBytes: maxLayerDense,
            globalNormStreamBytes: globalNormBytes,
            headBufferBytes: unitBudget.headBufferBytes,
            headRowBytes: UInt64(container.headRowBytes),
            embeddingRowBytes: UInt64(container.embeddingRowBytes),
            engramPageBytes: maxEngramPage,
            engramFileBytes: unitBudget.totalEngramFileBytes,
            expertBundleStridesByLayer: strides,
            mapsCleanResidentWeights: mapsClean,
            cleanMappableDenseBytes: cleanDenseTotal,
            cleanMappableHeadBytes: cleanHeadBytes,
            cleanMappableGlobalNormBytes: cleanGlobalNormBytes,
            cleanMappableMTPDenseBytes: 0,
            engramHostCacheBytes: UInt64(Swift.max(0, container.engramHostCacheBudgetBytes)))
    }

    /// Rows gathered per token from one split Engram table (`0` when no Engram layers exist).
    public var engramRowsPerToken: Int {
        guard engramLayerCount > 0 else { return 0 }
        return Swift.max(0, engramMaximumNGramSize - 1) * engramHeadCount
    }

    /// Largest single deterministic dense stream `MTLBuffer` size (`max(layer00..<L, global00)`).
    public var maxDenseStreamBufferBytes: UInt64 {
        Swift.max(maxLayerDenseStreamBytes, globalNormStreamBytes)
    }

    /// Resident dense stream bytes matching ``DeepSeekV41GGMLPass/memoryAccounting``:
    /// `layer00..<L + global00` when `residentDenseStreams == true`, or
    /// `global00 + effectiveDepth * maxLayerDenseStreamBytes` when `residentDenseStreams == false`
    /// (pre-allocated reusable ping-pong dense stream buffer(s)).
    public func denseStreamBytes(
        residentDenseStreams: Bool,
        streamedDenseReadAheadDepth: Int = 1
    ) throws -> UInt64 {
        if residentDenseStreams {
            return try DeepSeekV41GGMLMemoryPlan.checkedAdd(
                layerDenseStreamBytes, globalNormStreamBytes)
        }
        guard (1...2).contains(streamedDenseReadAheadDepth) else {
            throw RunError.knobOutOfRange(
                name: "streamedDenseReadAheadDepth",
                value: "\(streamedDenseReadAheadDepth)",
                allowed: "1...2")
        }
        let effectiveDepth = numberOfLayers > 1 ? streamedDenseReadAheadDepth : 1
        let reusableSlots = try DeepSeekV41GGMLMemoryPlan.checkedMul(
            maxLayerDenseStreamBytes, UInt64(effectiveDepth))
        return try DeepSeekV41GGMLMemoryPlan.checkedAdd(globalNormStreamBytes, reusableSlots)
    }

    /// Resident output head buffer bytes matching ``DeepSeekV41GGMLPass/memoryAccounting``:
    /// full `Q5_K` head (`headBufferBytes`) when `.resident`, or
    /// `effectiveDepth * pageAligned(clampedRows * headRowBytes)` when `.streamed`
    /// (pre-allocated reusable output-head window buffer(s)).
    public func headBufferBytes(
        headMode: DeepSeekV41GGMLPass.HeadMode,
        streamedHeadReadAheadDepth: Int = 1
    ) throws -> UInt64 {
        switch headMode {
        case .resident:
            return headBufferBytes
        case .streamed(let windowRows):
            guard (1...2).contains(streamedHeadReadAheadDepth) else {
                throw RunError.knobOutOfRange(
                    name: "streamedHeadReadAheadDepth",
                    value: "\(streamedHeadReadAheadDepth)",
                    allowed: "1...2")
            }
            let clampedRows = Swift.min(Swift.max(1, windowRows), vocabularySize)
            let effectiveDepth = clampedRows < vocabularySize ? streamedHeadReadAheadDepth : 1
            let raw = try DeepSeekV41GGMLMemoryPlan.checkedMul(UInt64(clampedRows), headRowBytes)
            let oneWindow = DeepSeekV41GGMLMemoryPlan.pageAligned(raw)
            return try DeepSeekV41GGMLMemoryPlan.checkedMul(oneWindow, UInt64(effectiveDepth))
        }
    }

    /// Sum of 1-slot bundle strides across all routed-expert layers in the slab pool.
    public func expertStrideSumPerSlot() throws -> UInt64 {
        var total: UInt64 = 0
        for stride in expertBundleStridesByLayer {
            total = try DeepSeekV41GGMLMemoryPlan.checkedAdd(total, stride)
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
        return try DeepSeekV41GGMLMemoryPlan.checkedMul(perSlot, UInt64(width))
    }

    /// Largest single-layer `MTLBuffer` slab size at `width` slots (bounded by `MTLDevice.maxBufferLength`).
    public func maxLayerExpertSlabBytes(width: Int) throws -> UInt64 {
        guard width >= 1, width <= routedExpertCount else {
            throw RunError.knobOutOfRange(
                name: "expertSlabWidth", value: "\(width)",
                allowed: "1...\(routedExpertCount)")
        }
        return try DeepSeekV41GGMLMemoryPlan.checkedMul(maxExpertBundleStride, UInt64(width))
    }

    /// Exact total sequence-state Metal buffer bytes (sliding-window rings + per-KV-source
    /// compressed KV, index keys, and ratio>1 compressor pending double buffers) at `positions`
    /// token capacity, matching ``DeepSeekV41GGMLPass/memoryAccounting`` byte-for-byte.
    public func stateBufferBytes(forPositions positions: Int) throws -> UInt64 {
        guard positions >= 1 else {
            throw RunError.knobOutOfRange(
                name: "plannedPositions", value: "\(positions)",
                allowed: "1...\(maximumPositionCount)")
        }
        let f32: UInt64 = 4
        let cap = UInt64(Swift.min(positions, maximumPositionCount))
        let maxPos = UInt64(maximumPositionCount)
        let Dh = UInt64(attentionHeadDimension)
        let idxD = UInt64(indexHeadDimension)

        // Sliding-window ring buffer per decoder layer.
        let ringElems = try DeepSeekV41GGMLMemoryPlan.checkedMul(UInt64(slidingWindow), Dh)
        let ringBuf = Swift.max(16, try DeepSeekV41GGMLMemoryPlan.checkedMul(ringElems, f32))
        var total = try DeepSeekV41GGMLMemoryPlan.checkedMul(ringBuf, UInt64(numberOfLayers))

        // Per-KV-source compressed KV cache, index K cache, and ratio>1 pending double buffers.
        for ratioInt in kvSourceRatios {
            guard ratioInt >= 1 else {
                throw RunError.pinPlanInvalid("KV source layer has non-positive compression ratio \(ratioInt)")
            }
            let ratio = UInt64(ratioInt)
            let maxComp = Swift.max(UInt64(1), maxPos / ratio)
            let initCap = Swift.min(maxComp, Swift.max(UInt64(1), cap / ratio))

            let compBuf = Swift.max(
                16, try DeepSeekV41GGMLMemoryPlan.checkedMul(
                    try DeepSeekV41GGMLMemoryPlan.checkedMul(initCap, Dh), f32))
            let idxBuf = Swift.max(
                16, try DeepSeekV41GGMLMemoryPlan.checkedMul(
                    try DeepSeekV41GGMLMemoryPlan.checkedMul(initCap, idxD), f32))
            var layerTotal = try DeepSeekV41GGMLMemoryPlan.checkedAdd(compBuf, idxBuf)
            if ratio > 1 {
                let pendBuf = Swift.max(
                    16, try DeepSeekV41GGMLMemoryPlan.checkedMul(
                        try DeepSeekV41GGMLMemoryPlan.checkedMul(ratio, Dh), f32))
                let pendTotal = try DeepSeekV41GGMLMemoryPlan.checkedMul(pendBuf, 4)
                layerTotal = try DeepSeekV41GGMLMemoryPlan.checkedAdd(layerTotal, pendTotal)
            }
            total = try DeepSeekV41GGMLMemoryPlan.checkedAdd(total, layerTotal)
        }

        // Reusable GPU sparse-indexer buffers (`GPUIndexerState`: scores, candBMax,
        // candBlockMask, compIdxs, compOffs, compCounts) when any index source has ratio > 0.
        let nonzeroIndexRatios = indexSourceRatios.filter { (r: Int) -> Bool in r > 0 }
        if let minIndexRatioInt = nonzeroIndexRatios.min() {
            let minRatio = UInt64(minIndexRatioInt)
            let maxComp = Swift.max(UInt64(1), maxPos / minRatio)
            let initCap = Swift.min(maxComp, Swift.max(UInt64(1), cap / minRatio))
            let scoresBuf = Swift.max(16, try DeepSeekV41GGMLMemoryPlan.checkedMul(initCap, f32))
            let candBMaxBuf = scoresBuf
            let candMaskBuf = Swift.max(16, initCap)
            let compIdxsBuf = Swift.max(
                16,
                try DeepSeekV41GGMLMemoryPlan.checkedMul(
                    UInt64(Swift.max(1, indexTopK)), f32))
            let compMetaTotal: UInt64 = 32  // compOffsBuf (16) + compCountsBuf (16)
            var idxTotal = try DeepSeekV41GGMLMemoryPlan.checkedAdd(scoresBuf, candBMaxBuf)
            idxTotal = try DeepSeekV41GGMLMemoryPlan.checkedAdd(idxTotal, candMaskBuf)
            idxTotal = try DeepSeekV41GGMLMemoryPlan.checkedAdd(idxTotal, compIdxsBuf)
            idxTotal = try DeepSeekV41GGMLMemoryPlan.checkedAdd(idxTotal, compMetaTotal)
            total = try DeepSeekV41GGMLMemoryPlan.checkedAdd(total, idxTotal)
        }
        return total
    }

    /// Largest single window-ring, compressed-KV, index-key, or pending `MTLBuffer` size
    /// at `positions` token capacity (bounded by `MTLDevice.maxBufferLength`).
    public func maxKVStateBufferBytes(forPositions positions: Int) throws -> UInt64 {
        guard positions >= 1 else {
            throw RunError.knobOutOfRange(
                name: "plannedPositions", value: "\(positions)",
                allowed: "1...\(maximumPositionCount)")
        }
        let f32: UInt64 = 4
        let cap = UInt64(Swift.min(positions, maximumPositionCount))
        let maxPos = UInt64(maximumPositionCount)
        let Dh = UInt64(attentionHeadDimension)
        let idxD = UInt64(indexHeadDimension)

        let ringBuf = Swift.max(
            16, try DeepSeekV41GGMLMemoryPlan.checkedMul(
                try DeepSeekV41GGMLMemoryPlan.checkedMul(UInt64(slidingWindow), Dh), f32))
        var worst = ringBuf

        for ratioInt in kvSourceRatios {
            guard ratioInt >= 1 else {
                throw RunError.pinPlanInvalid("KV source layer has non-positive compression ratio \(ratioInt)")
            }
            let ratio = UInt64(ratioInt)
            let maxComp = Swift.max(UInt64(1), maxPos / ratio)
            let initCap = Swift.min(maxComp, Swift.max(UInt64(1), cap / ratio))

            let compBuf = Swift.max(
                16, try DeepSeekV41GGMLMemoryPlan.checkedMul(
                    try DeepSeekV41GGMLMemoryPlan.checkedMul(initCap, Dh), f32))
            let idxBuf = Swift.max(
                16, try DeepSeekV41GGMLMemoryPlan.checkedMul(
                    try DeepSeekV41GGMLMemoryPlan.checkedMul(initCap, idxD), f32))
            worst = Swift.max(worst, Swift.max(compBuf, idxBuf))
            if ratio > 1 {
                let pendBuf = Swift.max(
                    16, try DeepSeekV41GGMLMemoryPlan.checkedMul(
                        try DeepSeekV41GGMLMemoryPlan.checkedMul(ratio, Dh), f32))
                worst = Swift.max(worst, pendBuf)
            }
        }

        let nonzeroIndexRatios = indexSourceRatios.filter { (r: Int) -> Bool in r > 0 }
        if let minIndexRatioInt = nonzeroIndexRatios.min() {
            let minRatio = UInt64(minIndexRatioInt)
            let maxComp = Swift.max(UInt64(1), maxPos / minRatio)
            let initCap = Swift.min(maxComp, Swift.max(UInt64(1), cap / minRatio))
            let scoresBuf = Swift.max(16, try DeepSeekV41GGMLMemoryPlan.checkedMul(initCap, f32))
            let compIdxsBuf = Swift.max(
                16,
                try DeepSeekV41GGMLMemoryPlan.checkedMul(
                    UInt64(Swift.max(1, indexTopK)), f32))
            worst = Swift.max(worst, Swift.max(scoresBuf, compIdxsBuf))
        }
        return worst
    }

    /// Exact resident scratch workspace bytes (`Workspace(tokenCapacity:)` + `logitsBuf`
    /// + `plainRoPEFreqsBuf` + `compRoPEFreqsBuf`), without what a streamed decode adds, matching
    /// ``DeepSeekV41GGMLPass/memoryAccounting`` byte-for-byte.
    public func residentWorkspaceBytes(prefillPassTokens: Int) throws -> UInt64 {
        let (total, _) = try workspaceMetrics(prefillPassTokens: prefillPassTokens)
        return total
    }

    /// Largest single resident workspace / logits / RoPE `MTLBuffer` at `prefillPassTokens`.
    public func maxWorkspaceBufferBytes(prefillPassTokens: Int) throws -> UInt64 {
        let (_, maxBuf) = try workspaceMetrics(prefillPassTokens: prefillPassTokens)
        return maxBuf
    }

    private func workspaceMetrics(prefillPassTokens: Int) throws -> (total: UInt64, maxBuffer: UInt64) {
        guard prefillPassTokens >= 1 else {
            throw RunError.knobOutOfRange(
                name: "prefillPassTokens", value: "\(prefillPassTokens)", allowed: ">= 1")
        }
        let T = UInt64(prefillPassTokens)
        let f32: UInt64 = 4
        func buf(_ elems: UInt64) throws -> UInt64 {
            Swift.max(16, try DeepSeekV41GGMLMemoryPlan.checkedMul(elems, f32))
        }

        let D = UInt64(hiddenSize)
        let hc = UInt64(hyperConnectionMultiplicity)
        let hcD = try DeepSeekV41GGMLMemoryPlan.checkedMul(hc, D)
        let mixDim = try DeepSeekV41GGMLMemoryPlan.checkedMul(
            try DeepSeekV41GGMLMemoryPlan.checkedAdd(2, hc), hc)
        let H = UInt64(numberOfAttentionHeads)
        let Dh = UInt64(attentionHeadDimension)
        let qLora = UInt64(queryLowRank)
        let oGroups = UInt64(outputGroups)
        let oLora = UInt64(outputLowRank)
        let idxH = UInt64(indexHeadCount)
        let idxD = UInt64(indexHeadDimension)
        let E = UInt64(routedExpertCount)
        let inter = UInt64(expertIntermediateSize)
        let engramFeat: UInt64 = engramLayerCount == 0
            ? 1
            : try DeepSeekV41GGMLMemoryPlan.checkedMul(
                UInt64(engramRowsPerToken), UInt64(engramHeadDimension))
        let engramKVDim: UInt64 = engramLayerCount == 0
            ? 1
            : try DeepSeekV41GGMLMemoryPlan.checkedMul(
                try DeepSeekV41GGMLMemoryPlan.checkedAdd(hc, 1), D)
        let maxWinRows = try DeepSeekV41GGMLMemoryPlan.checkedAdd(
            UInt64(Swift.max(0, slidingWindow - 1)), T)

        let hDh = try DeepSeekV41GGMLMemoryPlan.checkedMul(H, Dh)
        let hcSq = try DeepSeekV41GGMLMemoryPlan.checkedMul(hc, hc)
        let idxHD = try DeepSeekV41GGMLMemoryPlan.checkedMul(idxH, idxD)
        let oGL = try DeepSeekV41GGMLMemoryPlan.checkedMul(oGroups, oLora)

        // Exact 33 per-token buffers in `DeepSeekV41GGMLPass.Workspace`:
        let perTokenShapes: [(count: UInt64, width: UInt64)] = [
            (2, hcD),          // hiddenA, hiddenB
            (1, 1),            // hcInvRMS
            (1, mixDim),       // hcProj
            (3, hc),           // prePrev, attnPre, hcPost
            (1, hcSq),         // hcComb
            (3, D),            // cur, normed, branchOut
            (1, engramFeat),   // engramRows
            (1, engramKVDim),  // engramKV
            (2, qLora),        // qrRaw, qr
            (3, hDh),          // q, attnOut, attnOutGTD
            (6, Dh),           // kvRaw, kv, compStateKV, compStateScore, compPooled, compLatent
            (1, idxD),         // idxKRaw
            (1, idxHD),        // idxQ
            (1, idxH),         // idxW
            (2, oGL),          // oaGTD, oaTGD
            (1, E),            // routerLogits
            (3, inter),        // sharedGate, sharedUp, sharedMid
        ]

        var total: UInt64 = 0
        var maxBuf: UInt64 = 0
        for (count, width) in perTokenShapes {
            let elems = try DeepSeekV41GGMLMemoryPlan.checkedMul(T, width)
            let one = try buf(elems)
            maxBuf = Swift.max(maxBuf, one)
            let group = try DeepSeekV41GGMLMemoryPlan.checkedMul(one, count)
            total = try DeepSeekV41GGMLMemoryPlan.checkedAdd(total, group)
        }

        // `windowKeys`: [(slidingWindow - 1 + T), Dh]
        let winBuf = try buf(try DeepSeekV41GGMLMemoryPlan.checkedMul(maxWinRows, Dh))
        maxBuf = Swift.max(maxBuf, winBuf)
        total = try DeepSeekV41GGMLMemoryPlan.checkedAdd(total, winBuf)

        // Token-independent batched routed expert scratch buffers:
        // 3 * [K, inter] + [K, D] + [K] routedSlots (UInt32) + [K] routedWeights (Float) + dummyU32(4)
        // + GPU 2-stage argmax scratch: partialVals [256] + partialIdxs [256] + result [4].
        let K = UInt64(expertsPerToken)
        let routedInterBuf = try buf(try DeepSeekV41GGMLMemoryPlan.checkedMul(K, inter))
        let routedDownBuf = try buf(try DeepSeekV41GGMLMemoryPlan.checkedMul(K, D))
        let routedMetaBuf = try buf(K)
        let dummyBuf = try buf(4)
        let argmaxPartialBuf = try buf(256)
        let argmaxResultBuf = try buf(4)
        maxBuf = Swift.max(
            maxBuf,
            Swift.max(
                Swift.max(routedInterBuf, routedDownBuf),
                Swift.max(
                    Swift.max(routedMetaBuf, dummyBuf),
                    Swift.max(argmaxPartialBuf, argmaxResultBuf))))
        total = try DeepSeekV41GGMLMemoryPlan.checkedAdd(
            total, try DeepSeekV41GGMLMemoryPlan.checkedMul(routedInterBuf, 3))
        total = try DeepSeekV41GGMLMemoryPlan.checkedAdd(total, routedDownBuf)
        total = try DeepSeekV41GGMLMemoryPlan.checkedAdd(
            total, try DeepSeekV41GGMLMemoryPlan.checkedMul(routedMetaBuf, 2))
        total = try DeepSeekV41GGMLMemoryPlan.checkedAdd(total, dummyBuf)
        total = try DeepSeekV41GGMLMemoryPlan.checkedAdd(
            total, try DeepSeekV41GGMLMemoryPlan.checkedMul(argmaxPartialBuf, 2))
        total = try DeepSeekV41GGMLMemoryPlan.checkedAdd(total, argmaxResultBuf)

        // Output logits buffer (`allTokenLogits == false` -> 1 token row of V floats).
        let logitsBuf = try buf(UInt64(vocabularySize))
        maxBuf = Swift.max(maxBuf, logitsBuf)
        total = try DeepSeekV41GGMLMemoryPlan.checkedAdd(total, logitsBuf)

        // Plain & YaRN compressed RoPE inverse frequency buffers (2 * ropeHeadDimension / 2).
        let ropeBuf = try buf(UInt64(ropeHeadDimension / 2))
        maxBuf = Swift.max(maxBuf, ropeBuf)
        total = try DeepSeekV41GGMLMemoryPlan.checkedAdd(
            total, try DeepSeekV41GGMLMemoryPlan.checkedMul(ropeBuf, 2))

        return (total, maxBuf)
    }

    /// Maximum streamed head `windowRows` whose page-aligned `MTLBuffer` fits in `maximumBufferBytes`.
    public func maxStreamedHeadWindowRows(maximumBufferBytes: UInt64) -> Int {
        guard headRowBytes > 0 else { return vocabularySize }
        let page = UInt64(vm_page_size)
        let alignedLimit = (maximumBufferBytes / page) * page
        let rows = alignedLimit / headRowBytes
        return Int(Swift.min(rows, UInt64(vocabularySize)))
    }

    /// Largest single transient indexer `scoresBuf` `MTLBuffer` size (`[T, maxNComp]`)
    /// at `(prefillPassTokens, plannedPositions)`.
    public func maxIndexerScoresBufferBytes(
        prefillPassTokens: Int,
        plannedPositions: Int
    ) throws -> UInt64 {
        let nonzeroRatios = indexSourceRatios.filter { $0 > 0 }
        guard let minRatio = nonzeroRatios.min() else { return 0 }
        let cap = Swift.min(Swift.max(1, plannedPositions), maximumPositionCount)
        let maxNComp = cap / minRatio
        guard maxNComp > 0 else { return 0 }
        let T = UInt64(Swift.max(1, prefillPassTokens))
        let elems = try DeepSeekV41GGMLMemoryPlan.checkedMul(T, UInt64(maxNComp))
        return Swift.max(16, try DeepSeekV41GGMLMemoryPlan.checkedMul(elems, 4))
    }

    /// Transient per-step buffers allocated during a forward pass and released when
    /// the step completes:
    /// - token embedding rows (`T * embeddingRowBytes`, page-aligned),
    /// - worst-case split Engram pages + row indices (`max` of one Engram layer at
    ///   prefill width `T` or all `engramLayerCount` layers simultaneously preloaded
    ///   during `T = 1` full-residency zero-sync decode),
    /// - indexer transient buffers (`scoresBuf` Metal + `rawScores` host + `idxsBuf`/`offsBuf`/`countsBuf`).
    ///
    /// Reusable streamed dense-stream and output-head window buffers are pre-allocated
    /// for the pass lifetime and priced in ``denseStreamBytes(residentDenseStreams:streamedDenseReadAheadDepth:)``
    /// and ``headBufferBytes(headMode:streamedHeadReadAheadDepth:)`` rather than here.
    public func transientStepBytes(
        prefillPassTokens: Int,
        plannedPositions: Int = 1,
        residentDenseStreams: Bool = true,
        headMode: DeepSeekV41GGMLPass.HeadMode
    ) throws -> UInt64 {
        _ = residentDenseStreams
        _ = headMode
        let T = UInt64(Swift.max(1, prefillPassTokens))
        let embRaw = try DeepSeekV41GGMLMemoryPlan.checkedMul(T, embeddingRowBytes)
        let embBytes = DeepSeekV41GGMLMemoryPlan.pageAligned(embRaw)

        var engramBytes: UInt64 = 0
        if engramLayerCount > 0 && engramRowsPerToken > 0 {
            func oneLayerBytes(tokens: UInt64) throws -> UInt64 {
                let totalRows = try DeepSeekV41GGMLMemoryPlan.checkedMul(
                    tokens, UInt64(engramRowsPerToken))
                let pagesRaw = try DeepSeekV41GGMLMemoryPlan.checkedMul(
                    totalRows, Swift.max(1, engramPageBytes))
                let indicesRaw = try DeepSeekV41GGMLMemoryPlan.checkedMul(totalRows, 4)
                return try DeepSeekV41GGMLMemoryPlan.checkedAdd(
                    DeepSeekV41GGMLMemoryPlan.pageAligned(pagesRaw),
                    DeepSeekV41GGMLMemoryPlan.pageAligned(indicesRaw))
            }
            let multiTokenOneLayer = try oneLayerBytes(tokens: T)
            let singleTokenAllLayers = try DeepSeekV41GGMLMemoryPlan.checkedMul(
                UInt64(engramLayerCount), try oneLayerBytes(tokens: 1))
            engramBytes = Swift.max(multiTokenOneLayer, singleTokenAllLayers)
        }

        // Indexer transient buffers (`DeepSeekV41GGMLPass.runAttentionAndMoEPrep`):
        // Metal `scoresBuf` + host `rawScores`, plus `idxsBuf`/`offsBuf`/`countsBuf`
        // (Metal + host arrays) and candidate boolean mask when `maxNComp > 0`.
        var indexerTransient: UInt64 = 0
        let nonzeroRatios = indexSourceRatios.filter { $0 > 0 }
        if let minRatio = nonzeroRatios.min() {
            let cap = Swift.min(Swift.max(1, plannedPositions), maximumPositionCount)
            let maxNComp = cap / minRatio
            if maxNComp > 0 {
                let nCompU64 = UInt64(maxNComp)
                let scoresElems = try DeepSeekV41GGMLMemoryPlan.checkedMul(T, nCompU64)
                let scoresOne = Swift.max(16, try DeepSeekV41GGMLMemoryPlan.checkedMul(scoresElems, 4))
                let scoresBoth = try DeepSeekV41GGMLMemoryPlan.checkedMul(scoresOne, 2)

                let kSel = UInt64(Swift.min(Swift.max(1, indexTopK), maxNComp))
                let idxsElems = try DeepSeekV41GGMLMemoryPlan.checkedMul(T, kSel)
                let idxsOne = Swift.max(16, try DeepSeekV41GGMLMemoryPlan.checkedMul(idxsElems, 4))
                let idxsBoth = try DeepSeekV41GGMLMemoryPlan.checkedMul(idxsOne, 2)

                // `offsBuf` + `countsBuf` (Metal + host) = 4 buffers of `T * 4` bytes.
                let metaOne = Swift.max(16, try DeepSeekV41GGMLMemoryPlan.checkedMul(T, 4))
                let metaTotal = try DeepSeekV41GGMLMemoryPlan.checkedMul(metaOne, 4)

                // Candidate mask `[T][maxNComp]` (`Bool` = 1 B).
                let candMaskBytes = scoresElems

                indexerTransient = try DeepSeekV41GGMLMemoryPlan.checkedAdd(
                    try DeepSeekV41GGMLMemoryPlan.checkedAdd(scoresBoth, idxsBoth),
                    try DeepSeekV41GGMLMemoryPlan.checkedAdd(metaTotal, candMaskBytes))
            }
        }

        var total = try DeepSeekV41GGMLMemoryPlan.checkedAdd(embBytes, engramBytes)
        total = try DeepSeekV41GGMLMemoryPlan.checkedAdd(total, indexerTransient)
        return total
    }
}

/// Four residency tiers planned for a `format_version: 2` DeepSeek-V4.1 GSQ-RCO container.
public enum DeepSeekV41GGMLMemoryRung: String, Codable, Equatable, Sendable, CaseIterable {
    /// Every routed expert (`width == routedExpertCount`, `preloadFullResidency = true`),
    /// all layer deterministic dense streams, and the full `Q5_K` output head stay resident.
    case fullResidency = "full-residency"
    /// All layer deterministic dense streams and the full `Q5_K` output head stay resident;
    /// routed experts stream through an SLRU `GGMLExpertSlabPool`
    /// (`expertsPerToken <= width < routedExpertCount`).
    case residentDenseResidentHeadSLRU = "resident-dense-resident-head-slru"
    /// All layer deterministic dense streams stay resident; `Q5_K` output head streams in
    /// row windows (`headBufferBytes == 0`) while routed experts stream through an SLRU slab pool.
    case residentDenseStreamedHeadSLRU = "resident-dense-streamed-head-slru"
    /// Tightest mobile/laptop floor tier: dense layers stream one layer at a time
    /// (`residentDenseStreams == false`, only `global00` stays resident), `Q5_K` output
    /// head streams in row windows, and routed experts stream through an SLRU slab pool.
    case streamedDenseStreamedHeadSLRU = "streamed-dense-streamed-head-slru"
}

/// Device-capability-driven memory policy for ``DeepSeekV41GGMLMemoryPlan``
/// (`DECISIONS.md` entry 3).
///
/// Carries no device-model constants: limits come from the caller, the running
/// `MTLDevice`, or `ProcessInfo` / `StatedDeviceCeiling`.
public struct DeepSeekV41GGMLMemoryPolicy: Codable, Equatable, Sendable {
    public static let defaultPrefillChunkTokens = 64
    public static let defaultStreamedHeadWindowRows = 16_384
    public static let minimumStreamedHeadWindowRows = 1_024
    /// Default value for ``locksExpertSlabs``: on macOS only.
    public static var defaultLocksExpertSlabs: Bool {
        #if os(macOS)
        return true
        #else
        return false
        #endif
    }

    public var name: String
    /// Device budget ceiling (`nil` = running machine's physical memory).
    public var deviceCeilingBytes: UInt64?
    /// Physical memory of the target device (`nil` = running machine's).
    public var physicalMemoryBytes: UInt64?
    /// OS-enforced per-process memory limit (`nil` on macOS).
    public var processLimitBytes: UInt64?
    /// Effective GPU working-set ceiling after deducting entry footprint.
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
    /// Preferred row window size when the `Q5_K` head streams from disk.
    public var streamedHeadWindowRows: Int
    /// Optional explicit expert slab width override (still enforced against budget and `maxBufferLength`).
    public var statedExpertSlabWidth: Int?
    /// Force `.streamed(windowRows:)` output head even when a resident head would fit.
    public var prefersStreamedHead: Bool
    /// Force single-layer streamed dense (`residentDenseStreams == false`, Rung 4)
    /// even when all layer dense streams would fit in memory.
    public var prefersStreamedDense: Bool
    /// Explicit `F_NOCACHE` override for streamed reads (`nil` derives from process
    /// limit and residency). Independent of ``mapsCleanResidentWeights``.
    public var bypassesFileCache: Bool?
    /// Whether clean read-only file mappings (`PROT_READ`, `MAP_SHARED`) of
    /// resident dense/head streams are credited outside dirty `phys_footprint`
    /// when `census.mapsCleanResidentWeights` is true (default `true`).
    public var mapsCleanResidentWeights: Bool
    /// Whether ``GGMLExpertSlabPool`` hashes every expert bundle on load.
    public var verifiesExpertDigests: Bool
    /// Experts a layer of a decode step may read early on a guess
    /// (``DeepSeekV41GGMLPass/Configuration/expertGuessesPerLayer``).
    public var expertGuessesPerLayer: Int
    /// Whether a plan without an OS process limit may wire the slabs of streamed experts
    /// (``DeepSeekV41GGMLMemoryPlan/locksExpertSlabs``).
    public var locksExpertSlabs: Bool
    /// Live process footprint held before the model was opened (`0` when unknown,
    /// e.g. in standalone dial previews). Deducted from the `3/4` device-memory
    /// working-set ceiling whenever `processLimitBytes != nil`.
    public var entryFootprintBytes: UInt64

    public init(
        name: String = "Device",
        deviceCeilingBytes: UInt64? = nil,
        physicalMemoryBytes: UInt64? = nil,
        processLimitBytes: UInt64? = nil,
        residencyCeilingBytes: UInt64? = nil,
        maximumBufferBytes: UInt64? = nil,
        nonWeightGPUReserveBytes: UInt64 = NativeGPUResidencyAccounting.nonWeightWorkingSetReserveBytes,
        defaultPrefillPassTokens: Int = DeepSeekV41GGMLMemoryPolicy.defaultPrefillChunkTokens,
        statedPrefillPassTokens: Int? = nil,
        streamedHeadWindowRows: Int = DeepSeekV41GGMLMemoryPolicy.defaultStreamedHeadWindowRows,
        statedExpertSlabWidth: Int? = nil,
        prefersStreamedHead: Bool = false,
        prefersStreamedDense: Bool = false,
        bypassesFileCache: Bool? = nil,
        mapsCleanResidentWeights: Bool = true,
        verifiesExpertDigests: Bool = false,
        expertGuessesPerLayer: Int = DeepSeekV41GGMLPass.Configuration.defaultExpertGuessesPerLayer,
        locksExpertSlabs: Bool = DeepSeekV41GGMLMemoryPolicy.defaultLocksExpertSlabs,
        entryFootprintBytes: UInt64 = 0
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
        self.prefersStreamedDense = prefersStreamedDense
        self.bypassesFileCache = bypassesFileCache
        self.mapsCleanResidentWeights = mapsCleanResidentWeights
        self.verifiesExpertDigests = verifiesExpertDigests
        self.expertGuessesPerLayer = expertGuessesPerLayer
        self.locksExpertSlabs = locksExpertSlabs
        self.entryFootprintBytes = entryFootprintBytes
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
        entryFootprintBytes: UInt64 = 0
    ) -> DeepSeekV41GGMLMemoryPolicy {
        let resolvedName = name ?? (processLimitBytes != nil ? "iOS" : "Mac")
        let ceiling: UInt64?
        if let limit = processLimitBytes {
            ceiling = StatedDeviceCeiling.statedCeiling(forProcessLimit: limit)
        } else {
            ceiling = physicalMemoryBytes
        }
        return DeepSeekV41GGMLMemoryPolicy(
            name: resolvedName,
            deviceCeilingBytes: ceiling,
            physicalMemoryBytes: physicalMemoryBytes,
            processLimitBytes: processLimitBytes,
            residencyCeilingBytes: residencyCeilingBytes,
            maximumBufferBytes: maximumBufferBytes,
            entryFootprintBytes: entryFootprintBytes)
    }

    public static func forIOS(
        processLimitBytes: UInt64,
        physicalMemoryBytes: UInt64? = nil,
        residencyCeilingBytes: UInt64? = nil,
        maximumBufferBytes: UInt64? = nil,
        name: String = "iOS",
        entryFootprintBytes: UInt64 = 0
    ) -> DeepSeekV41GGMLMemoryPolicy {
        forDevice(
            physicalMemoryBytes: physicalMemoryBytes,
            processLimitBytes: processLimitBytes,
            residencyCeilingBytes: residencyCeilingBytes,
            maximumBufferBytes: maximumBufferBytes,
            name: name,
            entryFootprintBytes: entryFootprintBytes)
    }

    public static func forMac(
        memoryBytes: UInt64? = nil,
        residencyCeilingBytes: UInt64? = nil,
        maximumBufferBytes: UInt64? = nil
    ) -> DeepSeekV41GGMLMemoryPolicy {
        forDevice(
            physicalMemoryBytes: memoryBytes,
            processLimitBytes: nil,
            residencyCeilingBytes: residencyCeilingBytes,
            maximumBufferBytes: maximumBufferBytes,
            name: "Mac")
    }

    public static var current: DeepSeekV41GGMLMemoryPolicy {
        forDevice(
            physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory,
            processLimitBytes: StatedDeviceCeiling.runningProcessLimitBytes,
            residencyCeilingBytes: runningRecommendedWorkingSetBytes,
            maximumBufferBytes: runningMaximumBufferBytes)
    }
}

/// Deterministic, zero-MLX, zero-inflation memory plan for ``DeepSeekV41GGMLPass``
/// and ``DeepSeekV41GGMLDecodeRunner``.
///
/// Prices every resident Metal buffer byte directly from
/// ``DeepSeekV41GGMLContainer/byteBudget(expertSlabWidth:residentDenseStreams:includesResidentHead:includesResidentEmbedding:includesResidentEngram:)``
/// plus exact sliding-window/compressed-KV/pending state, activation workspace,
/// quant grid tables, transient step buffers (including single-layer dense stream
/// when streamed and indexer score/selection buffers), and the bounded non-weight
/// GPU reserve.
///
/// Selects across all four residency rungs automatically:
/// 1. `.fullResidency` (`residentDenseStreams == true`, `.resident` head,
///    `expertSlabWidth == routedExpertCount`, `preloadFullResidency == true`)
/// 2. `.residentDenseResidentHeadSLRU` (`residentDenseStreams == true`, `.resident` head, SLRU)
/// 3. `.residentDenseStreamedHeadSLRU` (`residentDenseStreams == true`, `.streamed` head, SLRU)
/// 4. `.streamedDenseStreamedHeadSLRU` (`residentDenseStreams == false`, `.streamed` head, SLRU)
/// Refuses any budget below the physical floor (`DECISIONS.md` entries 1 & 3).
public struct DeepSeekV41GGMLMemoryPlan: Equatable, Sendable {
    public let rung: DeepSeekV41GGMLMemoryRung
    /// Caller's declared budget bytes.
    public let budgetBytes: UInt64
    /// Effective planning ceiling: `min(budgetBytes, policy.residencyCeilingBytes ?? .max)`.
    public let effectiveBudgetBytes: UInt64
    /// Total sequence positions priced by this plan (`1...maximumPositionCount`).
    public let plannedPositions: Int
    /// Initial compressed KV / index-key capacity passed to ``DeepSeekV41GGMLPass/Configuration``.
    public let initialKVCapacity: Int
    /// Maximum tokens per prefill chunk passed to ``DeepSeekV41GGMLPass/forward(tokens:allTokenLogits:captureTrace:)``.
    public let prefillPassTokens: Int
    /// Routed-expert slab width per layer (`expertsPerToken...routedExpertCount`).
    public let expertSlabWidth: Int
    /// Total routed experts per layer in the model.
    public let routedExpertCount: Int
    /// Whether all per-layer deterministic dense streams remain resident (`true` on Rungs 1–3,
    /// `false` on Rung 4 single-layer dense streaming).
    public let residentDenseStreams: Bool
    /// True iff `expertSlabWidth == routedExpertCount` (triggers direct-mapped
    /// lock-free full-residency fast path with `preloadFullResidency = true`).
    public let isFullResidency: Bool
    /// Resident full `Q5_K` head or streamed row windows.
    public let headMode: DeepSeekV41GGMLPass.HeadMode
    /// Number of pre-allocated reusable dense-stream `MTLBuffer`s (`0` when
    /// ``residentDenseStreams`` is `true`; `2` for ping-pong read-ahead when the
    /// budget fits, falling back to `1` on tighter budgets).
    public let streamedDenseReadAheadDepth: Int
    /// Number of pre-allocated reusable output-head window `MTLBuffer`s (`0` when
    /// ``headMode`` is `.resident`; `2` for ping-pong read-ahead when the budget
    /// fits and `windowRows < vocabularySize`, falling back to `1` otherwise).
    public let streamedHeadReadAheadDepth: Int
    /// Whether descriptors open with `F_NOCACHE`.
    public let bypassesFileCache: Bool
    /// Whether `EXPB` v3 reads verify per-expert SHA-256 digests.
    public let verifiesExpertDigests: Bool
    /// Experts a layer of a decode step may read early on a guess.
    public let expertGuessesPerLayer: Int
    /// Whether the pass wires its expert slabs
    /// (``DeepSeekV41GGMLPass/Configuration/locksExpertSlabs``). They are priced either way.
    public let locksExpertSlabs: Bool

    // MARK: Exact Byte Breakdown (Overflow-Checked UInt64)

    /// Resident verbatim GGML/BF16/F32 dense stream buffers (`layer00..<L + global00` when
    /// ``residentDenseStreams`` is `true`, or `global00` only when `false`).
    public let denseStreamBytes: UInt64
    /// Exact `EXPB` v3 slab `MTLBuffer` bytes at ``expertSlabWidth``.
    public let expertSlabBytes: UInt64
    /// Resident `Q5_K` output head bytes (`0` when ``headMode`` is `.streamed`).
    public let headBufferBytes: UInt64
    /// Exact sliding-window ring + compressed KV + index-key + pending state bytes at ``initialKVCapacity``.
    public let stateBufferBytes: UInt64
    /// Exact ``DeepSeekV41GGMLPass`` workspace + logits + plain/compressed RoPE table bytes at ``prefillPassTokens``,
    /// plus what the decode of streamed experts adds (gap filler, guesses).
    public let residentWorkspaceBytes: UInt64
    /// Resident ``GGMLQuantMetalKernels`` grid lookup table bytes.
    public let quantKernelResidentBytes: UInt64
    /// Host bytes allocated by the bounded split Engram page and embedding row LRU caches
    /// in ``DeepSeekV41GGMLContainer`` (`0` when disabled; excluded from ``totalResidentMetalBytes``
    /// and explicitly charged against ``requiredBytes`` and ``totalWorkingSetBytes``).
    public let engramHostCacheBytes: UInt64
    /// Transient per-step embedding, split Engram page, indexer, optional single-layer dense stream,
    /// and optional streamed head window buffers.
    public let transientStepBytes: UInt64
    /// Bounded physical non-weight GPU reserve (pipelines, queues, compositor).
    public let nonWeightGPUReserveBytes: UInt64
    /// Subset of ``totalResidentMetalBytes`` backed by read-only ``CleanFileMapping``
    /// (`PROT_READ`, `MAP_SHARED`): excluded from dirty ``requiredBytes`` (`phys_footprint`)
    /// while remaining strictly capped inside GPU residency and physical RAM ceilings.
    /// Always `0` on external drives or when `policy.mapsCleanResidentWeights == false`.
    public let cleanMappedResidentBytes: UInt64

    /// Exact sum of the six resident Metal buffer buckets (clean-mapped + anonymous;
    /// matches ``DeepSeekV41GGMLPass/MemoryAccounting/totalResidentBytes``).
    public var totalResidentMetalBytes: UInt64 {
        denseStreamBytes + expertSlabBytes + headBufferBytes + stateBufferBytes
            + residentWorkspaceBytes + quantKernelResidentBytes
    }

    /// Dirty anonymous portion of ``totalResidentMetalBytes`` counted in `phys_footprint`.
    public var dirtyResidentMetalBytes: UInt64 {
        totalResidentMetalBytes >= cleanMappedResidentBytes
            ? totalResidentMetalBytes - cleanMappedResidentBytes : 0
    }

    /// Total peak GPU + host working set including clean-mapped resident buffers.
    public var totalWorkingSetBytes: UInt64 {
        totalResidentMetalBytes + engramHostCacheBytes + transientStepBytes + nonWeightGPUReserveBytes
    }

    /// Total dirty peak bytes charged against ``budgetBytes`` (`phys_footprint`):
    /// dirty anonymous resident Metal + bounded Engram host cache + transient step + non-weight GPU reserve.
    public var requiredBytes: UInt64 {
        dirtyResidentMetalBytes + engramHostCacheBytes + transientStepBytes + nonWeightGPUReserveBytes
    }

    /// Unused bytes remaining inside ``effectiveBudgetBytes``.
    public var headroomBytes: UInt64 {
        effectiveBudgetBytes >= requiredBytes ? effectiveBudgetBytes - requiredBytes : 0
    }

    /// Mirrors ``DeepSeekV41GGMLPass`` auto-preload semantics (`true` iff ``isFullResidency``).
    public var preloadFullResidency: Bool { isFullResidency }

    /// Builds the matching ``DeepSeekV41GGMLPass/Configuration`` for this plan.
    public func passConfiguration(
        pipelineCacheDirectory: URL? = nil
    ) -> DeepSeekV41GGMLPass.Configuration {
        DeepSeekV41GGMLPass.Configuration(
            expertSlabWidth: expertSlabWidth,
            residentDenseStreams: residentDenseStreams,
            headMode: headMode,
            streamedDenseReadAheadDepth: Swift.max(1, streamedDenseReadAheadDepth),
            streamedHeadReadAheadDepth: Swift.max(1, streamedHeadReadAheadDepth),
            initialKVCapacity: initialKVCapacity,
            verifiesExpertDigests: verifiesExpertDigests,
            bypassesFileCache: bypassesFileCache,
            pipelineCacheDirectory: pipelineCacheDirectory,
            expertGuessesPerLayer: expertGuessesPerLayer,
            locksExpertSlabs: locksExpertSlabs)
    }

    // MARK: Planning Entry Points

    /// Plans residency, slab width, dense streaming mode, head mode, and KV capacity directly
    /// from an opened ``DeepSeekV41GGMLContainer``, cross-checking against
    /// ``DeepSeekV41GGMLContainer/byteBudget(expertSlabWidth:residentDenseStreams:includesResidentHead:includesResidentEmbedding:includesResidentEngram:)``.
    public static func plan(
        container: DeepSeekV41GGMLContainer,
        budgetBytes: UInt64,
        plannedPositions: Int,
        policy: DeepSeekV41GGMLMemoryPolicy = .current
    ) throws -> DeepSeekV41GGMLMemoryPlan {
        let census = try DeepSeekV41GGMLMemoryCensus(container: container)
        let planned = try plan(
            census: census,
            budgetBytes: budgetBytes,
            plannedPositions: plannedPositions,
            policy: policy)
        let verified = try container.byteBudget(
            expertSlabWidth: planned.expertSlabWidth,
            residentDenseStreams: planned.residentDenseStreams,
            includesResidentHead: planned.headMode == .resident,
            includesResidentEmbedding: false,
            includesResidentEngram: false)
        let expectedHead = try census.headBufferBytes(
            headMode: planned.headMode,
            streamedHeadReadAheadDepth: Swift.max(1, planned.streamedHeadReadAheadDepth))
        let expectedVerifiedHead: UInt64 = planned.headMode == .resident ? verified.headBufferBytes : 0
        let expectedDense = try census.denseStreamBytes(
            residentDenseStreams: planned.residentDenseStreams,
            streamedDenseReadAheadDepth: Swift.max(1, planned.streamedDenseReadAheadDepth))
        let expectedVerifiedDense: UInt64 =
            planned.residentDenseStreams
            ? expectedDense
            : try checkedAdd(census.globalNormStreamBytes, census.maxLayerDenseStreamBytes)
        let expectedContainerResident = try checkedAdd(
            try checkedAdd(expectedVerifiedDense, planned.expertSlabBytes),
            expectedVerifiedHead)
        guard verified.totalExpertSlabBytes == planned.expertSlabBytes,
            expectedDense == planned.denseStreamBytes,
            expectedHead == planned.headBufferBytes,
            verified.totalResidentBytes == expectedContainerResident
        else {
            throw RunError.pinPlanAccountingMismatch
        }
        return planned
    }

    /// Returns the absolute physical minimum bytes required at the Rung 4 floor
    /// (`residentDenseStreams == false`, `expertSlabWidth == statedExpertSlabWidth ?? expertsPerToken`,
    /// `.streamed` output head, `prefillPassTokens == statedPrefillPassTokens ?? 1`).
    public static func minimumFloorBytes(
        census: DeepSeekV41GGMLMemoryCensus,
        plannedPositions: Int,
        policy: DeepSeekV41GGMLMemoryPolicy = .current
    ) throws -> UInt64 {
        try validateGeometry(census: census, plannedPositions: plannedPositions)
        if let statedPass = policy.statedPrefillPassTokens, statedPass < 1 {
            throw RunError.knobOutOfRange(
                name: "prefillPassTokens", value: "\(statedPass)", allowed: ">= 1")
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
            residentDenseStreams: false,
            headMode: .streamed(windowRows: minWindow),
            streamedDenseReadAheadDepth: 1,
            streamedHeadReadAheadDepth: 1,
            plannedPositions: plannedPositions,
            prefillPassTokens: floorPassTokens,
            policy: policy)
        var best = streamedBreakdown.requiredBytes

        func consider(_ candidate: PriceBreakdown) {
            if let wsCeiling = workingSetCeilingBytes(
                policy: policy, cleanMappedBytes: candidate.cleanMappedResidentBytes)
            {
                guard candidate.totalWorkingSetBytes <= wsCeiling else { return }
            }
            if let dirtyLimit = dirtyProcessLimitCeilingBytes(policy: policy) {
                guard candidate.requiredBytes <= dirtyLimit else { return }
            }
            best = Swift.min(best, candidate.requiredBytes)
        }

        if !policy.prefersStreamedDense {
            let r3 = try price(
                census: census,
                width: floorWidth,
                residentDenseStreams: true,
                headMode: .streamed(windowRows: minWindow),
                streamedDenseReadAheadDepth: 1,
                streamedHeadReadAheadDepth: 1,
                plannedPositions: plannedPositions,
                prefillPassTokens: floorPassTokens,
                policy: policy)
            consider(r3)
            if !policy.prefersStreamedHead && census.headBufferBytes <= maxBufferBytes {
                let r2 = try price(
                    census: census,
                    width: floorWidth,
                    residentDenseStreams: true,
                    headMode: .resident,
                    streamedDenseReadAheadDepth: 1,
                    streamedHeadReadAheadDepth: 1,
                    plannedPositions: plannedPositions,
                    prefillPassTokens: floorPassTokens,
                    policy: policy)
                consider(r2)
            }
        }
        return best
    }

    /// Plans residency rung, slab width, dense streaming mode, head mode, prefill chunk width,
    /// and KV capacity from `census` and `budgetBytes`.
    public static func plan(
        census: DeepSeekV41GGMLMemoryCensus,
        budgetBytes: UInt64,
        plannedPositions: Int,
        policy: DeepSeekV41GGMLMemoryPolicy = .current
    ) throws -> DeepSeekV41GGMLMemoryPlan {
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

        let effectiveBudget: UInt64
        if let residencyCeiling = policy.residencyCeilingBytes {
            effectiveBudget = Swift.min(budgetBytes, residencyCeiling)
        } else {
            effectiveBudget = budgetBytes
        }

        let maxBufferBytes = policy.resolvedMaximumBufferBytes

        // Enforce `MTLDevice.maxBufferLength` on single dense stream and KV state buffers.
        if census.maxDenseStreamBufferBytes > maxBufferBytes {
            let floorRequired = try minimumFloorBytes(
                census: census, plannedPositions: plannedPositions, policy: policy)
            throw RunError.budgetBelowMinimum(
                declared: Swift.min(effectiveBudget, maxBufferBytes),
                minimum: Swift.max(floorRequired, census.maxDenseStreamBufferBytes),
                model: .deepseekV41Flash)
        }
        let maxKVBuf = try census.maxKVStateBufferBytes(forPositions: plannedPositions)
        if maxKVBuf > maxBufferBytes {
            throw RunError.promptNotSupported(
                reason: "V4.1 KV cache buffer at \(plannedPositions) positions (\(maxKVBuf) B) "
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

        let minAllowedWidth = policy.statedExpertSlabWidth ?? census.expertsPerToken
        guard maxWidthByBuffer >= minAllowedWidth else {
            let floorRequired = try minimumFloorBytes(
                census: census, plannedPositions: plannedPositions, policy: policy)
            throw RunError.budgetBelowMinimum(
                declared: Swift.min(effectiveBudget, maxBufferBytes),
                minimum: Swift.max(
                    floorRequired, try census.maxLayerExpertSlabBytes(width: minAllowedWidth)),
                model: .deepseekV41Flash)
        }

        let maxAllowedWidth = Swift.min(
            policy.statedExpertSlabWidth ?? census.routedExpertCount,
            maxWidthByBuffer)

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

        // Candidate prefill chunk sizes: preferred first, halving down to 1 unless pinned.
        var rawPassCandidates: [Int] = [initialPassTokens]
        if policy.statedPrefillPassTokens == nil && initialPassTokens > 1 {
            var next = initialPassTokens / 2
            while next > 1 {
                rawPassCandidates.append(next)
                next /= 2
            }
            rawPassCandidates.append(1)
        }

        // Filter prefill chunk candidates against `MTLDevice.maxBufferLength` for workspace & indexer buffers.
        var passCandidates: [Int] = []
        var smallestRejectedBuffer: UInt64 = 0
        for passTokens in rawPassCandidates {
            let maxWS = try census.maxWorkspaceBufferBytes(prefillPassTokens: passTokens)
            let maxIdxScores = try census.maxIndexerScoresBufferBytes(
                prefillPassTokens: passTokens, plannedPositions: plannedPositions)
            let worst = Swift.max(maxWS, maxIdxScores)
            if worst <= maxBufferBytes {
                passCandidates.append(passTokens)
            } else {
                smallestRejectedBuffer = smallestRejectedBuffer == 0
                    ? worst : Swift.min(smallestRejectedBuffer, worst)
            }
        }
        guard !passCandidates.isEmpty else {
            let floorRequired = try minimumFloorBytes(
                census: census, plannedPositions: plannedPositions, policy: policy)
            throw RunError.budgetBelowMinimum(
                declared: Swift.min(effectiveBudget, maxBufferBytes),
                minimum: Swift.max(floorRequired, smallestRejectedBuffer),
                model: .deepseekV41Flash)
        }

        // 1. Try Rung 1 (full residency) and Rung 2 (resident dense + resident head + SLRU),
        //    only when full dense streams and the full head buffer fit within `maxBufferBytes`.
        if !policy.prefersStreamedDense
            && !policy.prefersStreamedHead
            && census.headBufferBytes <= maxBufferBytes
        {
            for passTokens in passCandidates {
                if let candidate = try selectCandidate(
                    census: census,
                    residentDenseStreams: true,
                    headMode: .resident,
                    streamedDenseReadAheadDepth: 1,
                    streamedHeadReadAheadDepth: 1,
                    minWidth: minAllowedWidth,
                    maxWidth: maxAllowedWidth,
                    budgetBytes: budgetBytes,
                    plannedPositions: plannedPositions,
                    prefillPassTokens: passTokens,
                    policy: policy)
                {
                    return candidate
                }
            }
        }

        guard maxWindowByBuffer >= 1 else {
            let oneRowAligned = pageAligned(census.headRowBytes)
            throw RunError.budgetBelowMinimum(
                declared: Swift.min(effectiveBudget, maxBufferBytes),
                minimum: oneRowAligned,
                model: .deepseekV41Flash)
        }

        var windowCandidates = [preferredWindow]
        if minimumWindow < preferredWindow {
            windowCandidates.append(minimumWindow)
        }

        // 2. Try Rung 3 (resident dense + streamed Q5_K head + SLRU).
        //    Prefer double-buffered head windows (depth 2) when windowRows < V and budget fits.
        if !policy.prefersStreamedDense {
            for passTokens in passCandidates {
                for windowRows in windowCandidates where windowRows >= 1 {
                    let headDepths = windowRows < census.vocabularySize ? [2, 1] : [1]
                    for headDepth in headDepths {
                        if let candidate = try selectCandidate(
                            census: census,
                            residentDenseStreams: true,
                            headMode: .streamed(windowRows: windowRows),
                            streamedDenseReadAheadDepth: 1,
                            streamedHeadReadAheadDepth: headDepth,
                            minWidth: minAllowedWidth,
                            maxWidth: maxAllowedWidth,
                            budgetBytes: budgetBytes,
                            plannedPositions: plannedPositions,
                            prefillPassTokens: passTokens,
                            policy: policy)
                        {
                            return candidate
                        }
                    }
                }
            }
        }

        // 3. Try Rung 4 (single-layer streamed dense + streamed Q5_K head + SLRU).
        //    Prefer ping-pong depth 2 dense read-ahead (eliminating serial per-layer dense
        //    I/O stalls) and depth 2 head windows when budget fits; fall back cleanly to
        //    depth 1 reusable buffers on tighter budgets.
        let denseDepthCandidates = census.numberOfLayers > 1 ? [2, 1] : [1]
        for denseDepth in denseDepthCandidates {
            for passTokens in passCandidates {
                for windowRows in windowCandidates where windowRows >= 1 {
                    let headDepths = windowRows < census.vocabularySize ? [2, 1] : [1]
                    for headDepth in headDepths {
                        if let candidate = try selectCandidate(
                            census: census,
                            residentDenseStreams: false,
                            headMode: .streamed(windowRows: windowRows),
                            streamedDenseReadAheadDepth: denseDepth,
                            streamedHeadReadAheadDepth: headDepth,
                            minWidth: minAllowedWidth,
                            maxWidth: maxAllowedWidth,
                            budgetBytes: budgetBytes,
                            plannedPositions: plannedPositions,
                            prefillPassTokens: passTokens,
                            policy: policy)
                        {
                            return candidate
                        }
                    }
                }
            }
        }

        // 4. Even the Rung 4 physical floor exceeds effectiveBudget, dirty Jetsam ceiling, or working-set ceiling -> refuse cleanly.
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
                residentDenseStreams: false,
                headMode: .streamed(windowRows: Swift.max(1, minimumWindow)),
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
            model: .deepseekV41Flash)
    }

    // MARK: - Private Pricing & Selection Helpers

    /// `3/4` Jetsam dirty-footprint ceiling under an OS per-process memory limit:
    /// `processLimitBytes - processLimitBytes / 4 - policy.entryFootprintBytes`
    /// (saturating at `0`). Clean read-only `mmap` pages sit outside `phys_footprint`
    /// and are bounded separately by ``physicalMemoryCeilingBytes(policy:)``.
    /// Returns `nil` when `policy.processLimitBytes == nil`.
    static func dirtyProcessLimitCeilingBytes(policy: DeepSeekV41GGMLMemoryPolicy) -> UInt64? {
        guard let processLimit = policy.processLimitBytes else { return nil }
        let margin = processLimit / 4
        let (taken, overflow) = policy.entryFootprintBytes.addingReportingOverflow(margin)
        return (!overflow && processLimit > taken) ? (processLimit - taken) : 0
    }

    /// `3/4` physical-RAM working-set ceiling under an OS per-process memory limit:
    /// `phys - phys / 4 - policy.entryFootprintBytes` (saturating at `0`), leaving
    /// a quarter of physical RAM free for iOS / iPadOS alongside clean-mapped weights.
    /// Returns `nil` when `policy.processLimitBytes == nil`.
    static func physicalMemoryCeilingBytes(policy: DeepSeekV41GGMLMemoryPolicy) -> UInt64? {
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
        policy: DeepSeekV41GGMLMemoryPolicy,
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

    /// Whether the slabs may be wired for the duration of each reply (unwired immediately when
    /// the reply ends or on macOS `.warning`/`.critical` memory pressure, so zero bytes stay wired
    /// while idle). The rest of the working set is wired by the GPU driver during a reply, so all
    /// of it counts: at most 3/4 of physical memory, which leaves a quarter to the system and
    /// other programs and stays below `vm.user_wire_limit` (79% on a 32 GB Mac). Under an OS
    /// process limit nothing is wired.
    static func mayLockExpertSlabs(
        totalWorkingSetBytes: UInt64, policy: DeepSeekV41GGMLMemoryPolicy
    ) -> Bool {
        guard policy.locksExpertSlabs, policy.processLimitBytes == nil else { return false }
        let physical = policy.physicalMemoryBytes ?? ProcessInfo.processInfo.physicalMemory
        return totalWorkingSetBytes <= physical / 4 * 3
    }

    static func cleanMappedBytes(
        census: DeepSeekV41GGMLMemoryCensus,
        residentDenseStreams: Bool,
        headMode: DeepSeekV41GGMLPass.HeadMode,
        policy: DeepSeekV41GGMLMemoryPolicy
    ) -> UInt64 {
        guard census.mapsCleanResidentWeights && policy.mapsCleanResidentWeights else { return 0 }
        let cleanDense: UInt64
        if residentDenseStreams {
            let denseMax = (try? census.denseStreamBytes(residentDenseStreams: true)) ?? UInt64.max
            cleanDense = Swift.min(census.cleanMappableDenseBytes, denseMax)
        } else {
            cleanDense = Swift.min(census.cleanMappableGlobalNormBytes, census.globalNormStreamBytes)
        }
        let cleanHead: UInt64 =
            headMode == .resident
            ? Swift.min(census.cleanMappableHeadBytes, census.headBufferBytes)
            : 0
        let (sum, overflow) = cleanDense.addingReportingOverflow(cleanHead)
        return overflow ? UInt64.max : sum
    }

    private struct PriceBreakdown {
        let denseStreamBytes: UInt64
        let expertSlabBytes: UInt64
        let headBufferBytes: UInt64
        let stateBufferBytes: UInt64
        let residentWorkspaceBytes: UInt64
        let quantKernelResidentBytes: UInt64
        let engramHostCacheBytes: UInt64
        let transientStepBytes: UInt64
        let nonWeightGPUReserveBytes: UInt64
        let cleanMappedResidentBytes: UInt64
        let totalWorkingSetBytes: UInt64
        let requiredBytes: UInt64
    }

    private static func selectCandidate(
        census: DeepSeekV41GGMLMemoryCensus,
        residentDenseStreams: Bool,
        headMode: DeepSeekV41GGMLPass.HeadMode,
        streamedDenseReadAheadDepth: Int,
        streamedHeadReadAheadDepth: Int,
        minWidth: Int,
        maxWidth: Int,
        budgetBytes: UInt64,
        plannedPositions: Int,
        prefillPassTokens: Int,
        policy: DeepSeekV41GGMLMemoryPolicy
    ) throws -> DeepSeekV41GGMLMemoryPlan? {
        guard minWidth <= maxWidth else { return nil }

        let fixedCost = try fixedBytesExcludingExperts(
            census: census,
            residentDenseStreams: residentDenseStreams,
            headMode: headMode,
            streamedDenseReadAheadDepth: streamedDenseReadAheadDepth,
            streamedHeadReadAheadDepth: streamedHeadReadAheadDepth,
            plannedPositions: plannedPositions,
            prefillPassTokens: prefillPassTokens,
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
                // Streamed experts bring the buffers of their decode with them.
                let extra = streamedDecodeBytes(census: census, width: minWidth, policy: policy)
                maxAffordable = (remainingForExperts - Swift.min(extra, remainingForExperts)) / perSlot
            }
            guard maxAffordable >= UInt64(minWidth) else { return nil }
            chosenWidth = Int(Swift.min(maxAffordable, UInt64(maxWidth)))
        }

        let breakdown = try price(
            census: census,
            width: chosenWidth,
            residentDenseStreams: residentDenseStreams,
            headMode: headMode,
            streamedDenseReadAheadDepth: streamedDenseReadAheadDepth,
            streamedHeadReadAheadDepth: streamedHeadReadAheadDepth,
            plannedPositions: plannedPositions,
            prefillPassTokens: prefillPassTokens,
            policy: policy)
        guard breakdown.requiredBytes <= candidateEffectiveDirtyBudget else { return nil }
        if let wsCeiling {
            guard breakdown.totalWorkingSetBytes <= wsCeiling else { return nil }
        }

        let isFull = (chosenWidth == census.routedExpertCount)
        let rung: DeepSeekV41GGMLMemoryRung
        if !residentDenseStreams {
            rung = .streamedDenseStreamedHeadSLRU
        } else {
            switch headMode {
            case .resident:
                rung = isFull ? .fullResidency : .residentDenseResidentHeadSLRU
            case .streamed:
                rung = .residentDenseStreamedHeadSLRU
            }
        }

        let resolvedBypass: Bool
        if let explicit = policy.bypassesFileCache {
            resolvedBypass = explicit
        } else {
            resolvedBypass = (policy.processLimitBytes != nil) || (rung != .fullResidency)
        }

        let recordedDenseDepth: Int = residentDenseStreams
            ? 0
            : (census.numberOfLayers > 1 ? streamedDenseReadAheadDepth : 1)
        let recordedHeadDepth: Int
        switch headMode {
        case .resident:
            recordedHeadDepth = 0
        case .streamed(let windowRows):
            let clamped = Swift.min(Swift.max(1, windowRows), census.vocabularySize)
            recordedHeadDepth = clamped < census.vocabularySize ? streamedHeadReadAheadDepth : 1
        }

        return DeepSeekV41GGMLMemoryPlan(
            rung: rung,
            budgetBytes: budgetBytes,
            effectiveBudgetBytes: candidateEffectiveDirtyBudget,
            plannedPositions: plannedPositions,
            initialKVCapacity: Swift.min(plannedPositions, census.maximumPositionCount),
            prefillPassTokens: prefillPassTokens,
            expertSlabWidth: chosenWidth,
            routedExpertCount: census.routedExpertCount,
            residentDenseStreams: residentDenseStreams,
            isFullResidency: isFull,
            headMode: headMode,
            streamedDenseReadAheadDepth: recordedDenseDepth,
            streamedHeadReadAheadDepth: recordedHeadDepth,
            bypassesFileCache: resolvedBypass,
            verifiesExpertDigests: policy.verifiesExpertDigests,
            expertGuessesPerLayer: policy.expertGuessesPerLayer,
            locksExpertSlabs: !isFull
                && mayLockExpertSlabs(totalWorkingSetBytes: breakdown.totalWorkingSetBytes, policy: policy),
            denseStreamBytes: breakdown.denseStreamBytes,
            expertSlabBytes: breakdown.expertSlabBytes,
            headBufferBytes: breakdown.headBufferBytes,
            stateBufferBytes: breakdown.stateBufferBytes,
            residentWorkspaceBytes: breakdown.residentWorkspaceBytes,
            quantKernelResidentBytes: breakdown.quantKernelResidentBytes,
            engramHostCacheBytes: breakdown.engramHostCacheBytes,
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
        let engramHostCacheBytes: UInt64
        let transientStepBytes: UInt64
        let nonWeightGPUReserveBytes: UInt64
        let cleanMappedResidentBytes: UInt64
        let totalFixedWorkingSet: UInt64
        let totalFixedDirty: UInt64
    }

    private static func fixedBytesExcludingExperts(
        census: DeepSeekV41GGMLMemoryCensus,
        residentDenseStreams: Bool,
        headMode: DeepSeekV41GGMLPass.HeadMode,
        streamedDenseReadAheadDepth: Int,
        streamedHeadReadAheadDepth: Int,
        plannedPositions: Int,
        prefillPassTokens: Int,
        policy: DeepSeekV41GGMLMemoryPolicy
    ) throws -> FixedCost {
        let dense = try census.denseStreamBytes(
            residentDenseStreams: residentDenseStreams,
            streamedDenseReadAheadDepth: streamedDenseReadAheadDepth)
        let head = try census.headBufferBytes(
            headMode: headMode,
            streamedHeadReadAheadDepth: streamedHeadReadAheadDepth)
        let state = try census.stateBufferBytes(forPositions: plannedPositions)
        let workspace = try census.residentWorkspaceBytes(prefillPassTokens: prefillPassTokens)
        let quant = UInt64(GGMLQuantMetalKernels.gridTablesByteCount)
        let engramHostCache = census.engramHostCacheBytes
        let transient = try census.transientStepBytes(
            prefillPassTokens: prefillPassTokens,
            plannedPositions: plannedPositions,
            residentDenseStreams: residentDenseStreams,
            headMode: headMode)

        var sum = try checkedAdd(dense, head)
        sum = try checkedAdd(sum, state)
        sum = try checkedAdd(sum, workspace)
        sum = try checkedAdd(sum, quant)
        sum = try checkedAdd(sum, engramHostCache)
        sum = try checkedAdd(sum, transient)
        sum = try checkedAdd(sum, policy.nonWeightGPUReserveBytes)

        let rawClean = cleanMappedBytes(
            census: census,
            residentDenseStreams: residentDenseStreams,
            headMode: headMode,
            policy: policy)
        let cleanCap = try checkedAdd(dense, head)
        let cleanMapped = Swift.min(rawClean, cleanCap)
        let totalFixedDirty = sum - cleanMapped

        return FixedCost(
            denseStreamBytes: dense,
            headBufferBytes: head,
            stateBufferBytes: state,
            residentWorkspaceBytes: workspace,
            quantKernelResidentBytes: quant,
            engramHostCacheBytes: engramHostCache,
            transientStepBytes: transient,
            nonWeightGPUReserveBytes: policy.nonWeightGPUReserveBytes,
            cleanMappedResidentBytes: cleanMapped,
            totalFixedWorkingSet: sum,
            totalFixedDirty: totalFixedDirty)
    }

    private static func price(
        census: DeepSeekV41GGMLMemoryCensus,
        width: Int,
        residentDenseStreams: Bool,
        headMode: DeepSeekV41GGMLPass.HeadMode,
        streamedDenseReadAheadDepth: Int,
        streamedHeadReadAheadDepth: Int,
        plannedPositions: Int,
        prefillPassTokens: Int,
        policy: DeepSeekV41GGMLMemoryPolicy
    ) throws -> PriceBreakdown {
        let fixed = try fixedBytesExcludingExperts(
            census: census,
            residentDenseStreams: residentDenseStreams,
            headMode: headMode,
            streamedDenseReadAheadDepth: streamedDenseReadAheadDepth,
            streamedHeadReadAheadDepth: streamedHeadReadAheadDepth,
            plannedPositions: plannedPositions,
            prefillPassTokens: prefillPassTokens,
            policy: policy)
        let experts = try census.expertSlabBytes(width: width)
        let streamed = streamedDecodeBytes(census: census, width: width, policy: policy)
        let variable = try checkedAdd(experts, streamed)
        let totalWorkingSet = try checkedAdd(fixed.totalFixedWorkingSet, variable)
        let required = try checkedAdd(fixed.totalFixedDirty, variable)
        return PriceBreakdown(
            denseStreamBytes: fixed.denseStreamBytes,
            expertSlabBytes: experts,
            headBufferBytes: fixed.headBufferBytes,
            stateBufferBytes: fixed.stateBufferBytes,
            residentWorkspaceBytes: try checkedAdd(fixed.residentWorkspaceBytes, streamed),
            quantKernelResidentBytes: fixed.quantKernelResidentBytes,
            engramHostCacheBytes: fixed.engramHostCacheBytes,
            transientStepBytes: fixed.transientStepBytes,
            nonWeightGPUReserveBytes: fixed.nonWeightGPUReserveBytes,
            cleanMappedResidentBytes: fixed.cleanMappedResidentBytes,
            totalWorkingSetBytes: totalWorkingSet,
            requiredBytes: required)
    }

    /// What the pass holds at slab width `width` to fill the GPU's gaps and to guess experts.
    private static func streamedDecodeBytes(
        census: DeepSeekV41GGMLMemoryCensus, width: Int, policy: DeepSeekV41GGMLMemoryPolicy
    ) -> UInt64 {
        guard width < census.routedExpertCount else { return 0 }
        return UInt64(
            DeepSeekV41GGMLPass.Configuration.defaultGapFillerBytes(streamsExperts: true)
                + DeepSeekV41GGMLPass.Configuration.expertGuessBytes(
                    guessesPerLayer: policy.expertGuessesPerLayer,
                    expertsPerToken: census.expertsPerToken, expertCount: census.routedExpertCount))
    }

    private static func validateGeometry(
        census: DeepSeekV41GGMLMemoryCensus,
        plannedPositions: Int
    ) throws {
        guard census.numberOfLayers >= 1,
            census.hiddenSize >= 1,
            census.expertsPerToken >= 1,
            census.routedExpertCount >= census.expertsPerToken,
            census.vocabularySize >= 1,
            census.maximumPositionCount >= 1,
            census.slidingWindow >= 1,
            census.ropeHeadDimension >= 2,
            census.ropeHeadDimension % 2 == 0,
            census.layerDenseStreamBytes >= census.maxLayerDenseStreamBytes,
            !census.expertBundleStridesByLayer.isEmpty
        else {
            throw RunError.pinPlanInvalid("invalid DeepSeek V4.1 GGML container geometry")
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
        census: DeepSeekV41GGMLMemoryCensus,
        policy: DeepSeekV41GGMLMemoryPolicy
    ) -> Int {
        let preferred = Swift.min(Swift.max(1, policy.streamedHeadWindowRows), census.vocabularySize)
        return Swift.min(
            preferred,
            Swift.min(
                DeepSeekV41GGMLMemoryPolicy.minimumStreamedHeadWindowRows,
                census.vocabularySize))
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
            throw RunError.pinPlanInvalid("DeepSeek V4.1 GGML memory accounting overflow on addition")
        }
        return sum
    }

    static func checkedMul(_ lhs: UInt64, _ rhs: UInt64) throws -> UInt64 {
        let (prod, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow else {
            throw RunError.pinPlanInvalid("DeepSeek V4.1 GGML memory accounting overflow on multiplication")
        }
        return prod
    }
}

import Foundation
import MLX
import MLXBridge
import Metal
import StorageCore

// MARK: - Full-Residency Single-CB Multi-Row Verify (K = 2..4)

extension DeepSeekV41NativeChain {

    /// Lazily allocated multi-row verify scratch, Metal runtimes, and rollback
    /// backup buffers. Allocated ONLY when full-residency verify activates
    /// (`0 B` and `0` verify pipelines compiled on streamed `width < expertCount`
    /// runs or `K = 1`-only runs).
    final class SingleCBVerifyScratch {
        let maxRows: Int
        let verifyRuntime: NativeMetalRuntime
        let verifyBlockFP8: DeepSeekV41NativeBlockFP8

        let streams: [MTLBuffer]
        let projected, attentionPre, attentionPost, attentionComb: MTLBuffer
        let feedForwardPre, feedForwardPost, feedForwardComb: MTLBuffer
        let attentionInput, rounded: MTLBuffer
        let queryRaw, queryLatent, queryRounded, keyValueRaw, keyValueNormed: MTLBuffer
        let queries, keysAndValues, attentionOut, attentionBF16, groupedRounded: MTLBuffer
        let latent, latentRounded, attended: MTLBuffer
        let compressorValues, compressorScores, compressorLatent, compressorPooled: MTLBuffer
        let indexKeyF32, indexKey, indexQueries, indexQueriesRounded, indexHeadLogits: MTLBuffer
        let sharedGate, sharedUp, sharedActivation, sharedOut, feedForwardRounded: MTLBuffer
        let routerLogits, routerScores, routerRanked, moeOut, normalized: MTLBuffer
        let selectedExperts, selectedWeights, routerStatus: MTLBuffer
        let engramStaging: [(codes: MTLBuffer, scales: MTLBuffer)]
        let engramActivation, engramRounded, engramKeyValue, engramKeyValueBF16, engramWeight: MTLBuffer
        let headLogits: [MTLBuffer]
        let argmaxPartialVal, argmaxPartialIdx, argmaxPartialNF, argmaxOut: MTLBuffer
        let selectedIndices: MTLBuffer
        /// Flat backup of `K` overwritten window slots per layer:
        /// `[blocks * maxRows * windowRowBytes]` (`40 * 6 * 528 B = 126.7 KB` at V4.1).
        let windowBackup: MTLBuffer
        /// Per-row captured `h.mean(dim=2)` at `config.draftTargetLayerIDs`:
        /// `[maxRows * max(1, targetCount) * dim * 2]` (`184 KB` at V4.1),
        /// populated only when `model.onDSparkMainHiddens != nil`.
        let dsparkTargetMeans: MTLBuffer
        /// Per-`.full` (`ratio > 1`) layer backup of `maxRows` `compressorState` snapshots:
        /// `[maxRows * 2 * ratio * hd * 4]` (`3 * 4 * 8 KB = 98.3 KB` at V4.1).
        let compressorBackup: [Int: MTLBuffer]
        let windowRowBytes: Int
        let kvRowCapacity: Int
        let selectCapacity: Int
        let allocatedFixedBytes: Int

        /// Per-row candidate masks (sized dynamically to `caches.capacity + 1`).
        var candidateMasks: [DeepSeekV41NativeChainStorage] = []
        var candidateMaskCapacity: Int = 0

        var allocatedCandidateMaskBytes: Int {
            candidateMasks.reduce(0) { $0 + $1.length }
        }

        var allocatedBufferBytes: Int {
            allocatedFixedBytes + allocatedCandidateMaskBytes
        }

        static func fixedSizes(config c: DeepSeekV41Config, maxRows: Int) -> (
            core: [Int], engram: [(codes: Int, scales: Int)], compressorBackup: [(block: Int, bytes: Int)]
        ) {
            let k = Swift.max(2, maxRows)
            let m = c.hyperConnectionMultiplicity
            let d = c.hiddenSize
            let hd = c.attentionHeadDimension
            let heads = c.numberOfAttentionHeads
            let q = c.queryLowRank
            let grouped = c.outputGroups * c.outputLowRank
            let shared = c.expertIntermediateSize * Swift.max(1, c.sharedExpertCount)
            let index = c.indexHeadCount * c.indexHeadDimension
            let mixed = m * (m + 2)
            let engramRowsPerToken = Scratch.engramRows(c)
            let vocabBytes = Swift.max(1, c.vocabularySize) * 4
            let argmaxPartials = k * DeepSeekV41NativeChain.argmaxMaxThreadgroups * 4
            let selectCap = Swift.max(1, Swift.max(c.indexTopK, c.candidateTopKBlocks))
            let kvCap = c.slidingWindow + c.indexTopK
            let expertsBytes = Swift.max(1, c.routedExpertCount) * 4
            let routedSlotBytes = k * DeepSeekV41NativePass.maximumSlots * 4
            let windowRowBytes = DeepSeekV41PackedKV.windowRowBytes(headDimension: hd)

            let core: [Int] = [
                k * m * d * 2,                          // streams[0]
                k * m * d * 2,                          // streams[1]
                k * mixed * 4,                          // projected
                k * m * 4,                              // attentionPre
                k * m * 4,                              // attentionPost
                k * m * m * 4,                          // attentionComb
                k * m * 4,                              // feedForwardPre
                k * m * 4,                              // feedForwardPost
                k * m * m * 4,                          // feedForwardComb
                k * d * 2,                              // attentionInput
                k * d * 2,                              // rounded
                k * q * 2,                              // queryRaw
                k * q * 2,                              // queryLatent
                k * q * 2,                              // queryRounded
                k * hd * 2,                             // keyValueRaw
                k * hd * 2,                             // keyValueNormed
                k * heads * hd * 2,                     // queries
                k * kvCap * hd * 2,                     // keysAndValues
                k * heads * hd * 4,                     // attentionOut
                k * heads * hd * 2,                     // attentionBF16
                k * heads * hd * 2,                     // groupedRounded
                k * grouped * 2,                        // latent
                k * grouped * 2,                        // latentRounded
                k * d * 2,                              // attended
                k * hd * 4,                             // compressorValues
                k * hd * 4,                             // compressorScores
                hd * 2,                                 // compressorLatent
                hd * 2,                                 // compressorPooled
                c.indexHeadDimension * 4,               // indexKeyF32
                c.indexHeadDimension * 2,               // indexKey
                k * index * 2,                          // indexQueries
                k * index * 2,                          // indexQueriesRounded
                k * c.indexHeadCount * 4,               // indexHeadLogits
                k * shared * 2,                         // sharedGate
                k * shared * 2,                         // sharedUp
                k * shared * 2,                         // sharedActivation
                k * d * 2,                              // sharedOut
                k * d * 2,                              // feedForwardRounded
                k * expertsBytes,                       // routerLogits
                k * expertsBytes,                       // routerScores
                k * expertsBytes,                       // routerRanked
                k * d * 2,                              // moeOut
                k * d * 2,                              // normalized
                routedSlotBytes,                        // selectedExperts
                routedSlotBytes,                        // selectedWeights
                k * 4,                                  // routerStatus
                k * engramRowsPerToken * c.engramHeadDimension * 4, // engramActivation
                k * engramRowsPerToken * c.engramHeadDimension * 4, // engramRounded
                k * (m + 1) * d * 4,                    // engramKeyValue
                k * (m + 1) * d * 2,                    // engramKeyValueBF16
                m * d * 4,                              // engramWeight
                k * vocabBytes,                         // headLogits[0]
                k * vocabBytes,                         // headLogits[1]
                argmaxPartials,                         // argmaxPartialVal
                argmaxPartials,                         // argmaxPartialIdx
                argmaxPartials,                         // argmaxPartialNF
                k * 8,                                  // argmaxOut
                k * selectCap * 4,                      // selectedIndices
                c.numberOfLayers * k * windowRowBytes,  // windowBackup
                k * Swift.max(1, c.draftTargetLayerIDs.count) * d * 2, // dsparkTargetMeans
            ]

            let codeBytes = k * engramRowsPerToken * c.engramHeadDimension
            let scaleBytes = codeBytes / 32
            let engram = c.engramLayerIDs.map { _ in (codes: codeBytes, scales: scaleBytes) }

            var compBackups = [(block: Int, bytes: Int)]()
            for block in 0..<c.numberOfLayers {
                guard let g = try? DeepSeekV41AttentionGeometry(block: block, config: c),
                    g.mode == .full, g.compressionRatio > 1
                else { continue }
                compBackups.append((block: block, bytes: k * 2 * g.compressionRatio * hd * 4))
            }
            return (core, engram, compBackups)
        }

        static func fixedBytes(config: DeepSeekV41Config, maxRows: Int) -> UInt64 {
            let spec = fixedSizes(config: config, maxRows: maxRows)
            var total = 0
            for sz in spec.core { total += Swift.max(16, sz) }
            for e in spec.engram {
                total += Swift.max(16, e.codes) + Swift.max(16, e.scales)
            }
            for cb in spec.compressorBackup { total += Swift.max(16, cb.bytes) }
            return UInt64(total)
        }

        init(config: DeepSeekV41Config, maxRows: Int, device: MTLDevice) throws {
            let k = Swift.max(2, maxRows)
            guard let vRuntime = NativeMetalRuntime(
                label: "minirun.v41-chain-verify",
                source: DeepSeekV41NativeChainKernels.verifySource,
                device: device),
                let fp8Runtime = DeepSeekV41NativeBlockFP8.makeMultiRowRuntime(device: device)
            else {
                throw NativeMetalRuntimeError.commandBuffer(
                    "multi-row verify Metal runtimes unavailable")
            }
            self.maxRows = k
            self.verifyRuntime = vRuntime
            self.verifyBlockFP8 = DeepSeekV41NativeBlockFP8(runtime: fp8Runtime)
            self.windowRowBytes = DeepSeekV41PackedKV.windowRowBytes(
                headDimension: config.attentionHeadDimension)
            self.kvRowCapacity = config.slidingWindow + config.indexTopK
            self.selectCapacity = Swift.max(1, Swift.max(config.indexTopK, config.candidateTopKBlocks))

            let spec = Self.fixedSizes(config: config, maxRows: k)
            var made = try spec.core.enumerated().map {
                try vRuntime.makeResidentBuffer(
                    length: $0.element, label: "v41c.verify.\($0.offset)")
            }
            func next() -> MTLBuffer { made.removeFirst() }
            streams = [next(), next()]
            projected = next(); attentionPre = next(); attentionPost = next()
            attentionComb = next(); feedForwardPre = next(); feedForwardPost = next()
            feedForwardComb = next(); attentionInput = next(); rounded = next()
            queryRaw = next(); queryLatent = next(); queryRounded = next()
            keyValueRaw = next(); keyValueNormed = next(); queries = next()
            keysAndValues = next(); attentionOut = next(); attentionBF16 = next()
            groupedRounded = next(); latent = next(); latentRounded = next(); attended = next()
            compressorValues = next(); compressorScores = next(); compressorLatent = next()
            compressorPooled = next(); indexKeyF32 = next(); indexKey = next()
            indexQueries = next(); indexQueriesRounded = next(); indexHeadLogits = next()
            sharedGate = next(); sharedUp = next(); sharedActivation = next(); sharedOut = next()
            feedForwardRounded = next(); routerLogits = next(); routerScores = next()
            routerRanked = next(); moeOut = next(); normalized = next()
            selectedExperts = next(); selectedWeights = next(); routerStatus = next()
            engramActivation = next(); engramRounded = next(); engramKeyValue = next()
            engramKeyValueBF16 = next(); engramWeight = next()
            headLogits = [next(), next()]
            argmaxPartialVal = next(); argmaxPartialIdx = next(); argmaxPartialNF = next()
            argmaxOut = next(); selectedIndices = next(); windowBackup = next()
            dsparkTargetMeans = next()

            var staging = [(codes: MTLBuffer, scales: MTLBuffer)]()
            staging.reserveCapacity(spec.engram.count)
            for (ordinal, sz) in spec.engram.enumerated() {
                let codes = try vRuntime.makeResidentBuffer(
                    length: sz.codes, label: "v41c.verify.engramCodes.\(ordinal)")
                let scales = try vRuntime.makeResidentBuffer(
                    length: sz.scales, label: "v41c.verify.engramScales.\(ordinal)")
                staging.append((codes: codes, scales: scales))
            }
            engramStaging = staging

            var compBackups = [Int: MTLBuffer]()
            compBackups.reserveCapacity(spec.compressorBackup.count)
            for item in spec.compressorBackup {
                compBackups[item.block] = try vRuntime.makeResidentBuffer(
                    length: item.bytes, label: "v41c.verify.compBackup.\(item.block)")
            }
            compressorBackup = compBackups
            allocatedFixedBytes = vRuntime.residentBufferBytes
        }

        func ensureCandidateMaskCapacity(_ capacity: Int, device: MTLDevice) throws {
            guard capacity > candidateMaskCapacity || candidateMasks.count != maxRows else { return }
            candidateMasks.removeAll(keepingCapacity: false)
            var masks = [DeepSeekV41NativeChainStorage]()
            masks.reserveCapacity(maxRows)
            for r in 0..<maxRows {
                masks.append(
                    try DeepSeekV41NativeChainStorage(
                        device: device, bytes: capacity + 1,
                        label: "v41c.verify.candidateMask.\(r)"))
            }
            candidateMasks = masks
            candidateMaskCapacity = capacity
        }
    }

    /// Allowance for the 3 lazily-created verify `NativeMetalRuntime` instances
    /// (`verifyRuntime`, `verifyBlockFP8`, and `DeepSeekV41NativePass.VerifyState`),
    /// 4 MiB each, matching ``heldBytes(config:positions:)``.
    public static let verifyRuntimeAllowanceBytes: UInt64 = 3 * 4 * 1_048_576

    /// Page-aligned bytes held by `SingleCBVerifyScratch.candidateMasks` for
    /// `maxRows` rows at `kvCapacity` positions (`0` when `kvCapacity <= 0`).
    public static func verifyCandidateMaskBytes(
        kvCapacity: Int, maxRows: Int = maxVerifyRows
    ) -> UInt64 {
        guard kvCapacity > 0 else { return 0 }
        let k = Swift.max(2, maxRows)
        return UInt64(k * DeepSeekV41NativeChainStorage.allocatedBytes(for: kvCapacity + 1))
    }

    /// Buffer bytes priced for the lazily-allocated full-residency multi-row
    /// verify scratch (chain fixed buffers + page-aligned `candidateMasks` at
    /// `kvCapacity` + routed multi-row verify buffers).
    public static func verifyScratchBufferBytes(
        config: DeepSeekV41Config, maxRows: Int = maxVerifyRows, kvCapacity: Int = 0
    ) -> UInt64 {
        SingleCBVerifyScratch.fixedBytes(config: config, maxRows: maxRows)
            + verifyCandidateMaskBytes(kvCapacity: kvCapacity, maxRows: maxRows)
            + DeepSeekV41NativePass.verifyScratchBytes(config: config, maxRows: maxRows)
    }

    /// Total bytes priced for full-residency multi-row verify: all lazily-
    /// allocated Metal buffers (``verifyScratchBufferBytes(config:maxRows:kvCapacity:)``)
    /// plus ``verifyRuntimeAllowanceBytes`` (`3 * 4 MiB` for the 3 lazy Metal
    /// libraries/pipelines, matching ``heldBytes(config:positions:)``).
    /// `0 B` are allocated when `width < expertCount` or verify never activates.
    public static func verifyScratchBytes(
        config: DeepSeekV41Config, maxRows: Int = maxVerifyRows, kvCapacity: Int = 0
    ) -> UInt64 {
        verifyScratchBufferBytes(config: config, maxRows: maxRows, kvCapacity: kvCapacity)
            + verifyRuntimeAllowanceBytes
    }

    private func resolveSingleCBVerifyScratch() throws -> SingleCBVerifyScratch {
        if let existing = singleCBVerifyScratch { return existing }
        let made = try SingleCBVerifyScratch(
            config: config, maxRows: Self.maxVerifyRows, device: runtime.device)
        singleCBVerifyScratch = made
        return made
    }

    // MARK: - Dispatch helpers for verifyRuntime

    private func dispatchVerify(
        _ encoder: MTLComputeCommandEncoder,
        _ vRuntime: NativeMetalRuntime,
        _ name: String,
        _ arguments: [Argument],
        threads grid: (Int, Int, Int),
        group: Int,
        threadgroups: Bool = false
    ) throws {
        encoder.setComputePipelineState(try vRuntime.pipeline(name))
        for (index, argument) in arguments.enumerated() {
            switch argument {
            case .buffer(let buffer, let offset):
                encoder.setBuffer(buffer, offset: offset, index: index)
            case .uint(var value):
                encoder.setBytes(&value, length: 4, index: index)
            case .int(var value):
                encoder.setBytes(&value, length: 4, index: index)
            case .float(var value):
                encoder.setBytes(&value, length: 4, index: index)
            case .ints(let values):
                values.withUnsafeBytes {
                    encoder.setBytes($0.baseAddress!, length: Swift.max(4, $0.count), index: index)
                }
            case .floats(let values):
                values.withUnsafeBytes {
                    encoder.setBytes($0.baseAddress!, length: Swift.max(4, $0.count), index: index)
                }
            }
        }
        let size = MTLSize(width: grid.0, height: grid.1, depth: grid.2)
        let threads = MTLSize(width: group, height: 1, depth: 1)
        if threadgroups {
            encoder.dispatchThreadgroups(size, threadsPerThreadgroup: threads)
        } else {
            encoder.dispatchThreads(size, threadsPerThreadgroup: threads)
        }
    }

    private func verifyMatvecF32(
        _ e: MTLComputeCommandEncoder,
        vScratch: SingleCBVerifyScratch,
        input: Slot,
        inputType: String,
        weight: MLXArray,
        output: Slot,
        rows batch: Int
    ) throws {
        let bound = try bind(weight)
        let outRows = weight.shape[0]
        try dispatchVerify(
            e, vScratch.verifyRuntime,
            DeepSeekV41NativeChainKernels.verifyMatvecName(
                inputType, try Self.metalType(weight), rows: batch),
            [
                .buffer(input.buffer, input.offset),
                .buffer(bound.buffer, bound.offset),
                .ints([Int32(outRows), Int32(weight.shape[1])]),
                .buffer(output.buffer, output.offset),
            ],
            threads: (128, (outRows + 7) / 8, 1),
            group: 128)
    }

    private func verifyBlockFP8(
        _ e: MTLComputeCommandEncoder,
        vScratch: SingleCBVerifyScratch,
        _ weights: BlockFP8Weights,
        input: Slot,
        output: Slot,
        batch: Int,
        inputElement: DeepSeekV41NativeBlockFP8.Element = .bfloat16,
        outputElement: DeepSeekV41NativeBlockFP8.Element = .bfloat16
    ) throws {
        let packed = try bind(weights.packed)
        let scales = try bind(weights.expandedScales)
        try vScratch.verifyBlockFP8.encodeMultiRow(
            e, rows: weights.outFeatures, columns: weights.inFeatures, batch: batch,
            packed: packed.buffer, packedOffset: packed.offset,
            scales: scales.buffer, scaleOffset: scales.offset,
            scaleLayout: .expanded, input: input.buffer, inputOffset: input.offset,
            inputElement: inputElement, output: output.buffer, outputOffset: output.offset,
            outputElement: outputElement)
    }

    private func verifyBlockFP8Pair(
        _ e: MTLComputeCommandEncoder,
        vScratch: SingleCBVerifyScratch,
        _ first: BlockFP8Weights,
        _ second: BlockFP8Weights,
        input: Slot,
        firstOutput: Slot,
        secondOutput: Slot,
        batch: Int
    ) throws {
        func paired(_ weights: BlockFP8Weights, _ output: Slot) throws
            -> DeepSeekV41NativeBlockFP8.PairedWeight
        {
            let packed = try bind(weights.packed)
            let scales = try bind(weights.expandedScales)
            return DeepSeekV41NativeBlockFP8.PairedWeight(
                rows: weights.outFeatures, packed: packed.buffer, packedOffset: packed.offset,
                scales: scales.buffer, scaleOffset: scales.offset,
                output: output.buffer, outputOffset: output.offset)
        }
        guard first.inFeatures == second.inFeatures else {
            throw NativeMetalRuntimeError.wrap("a paired verify product needs one input width")
        }
        try vScratch.verifyBlockFP8.encodePairMultiRow(
            e, columns: first.inFeatures, batch: batch,
            first: try paired(first, firstOutput),
            second: try paired(second, secondOutput),
            scaleLayout: .expanded, input: input.buffer, inputOffset: input.offset,
            inputElement: .bfloat16, outputElement: .bfloat16)
    }

    // MARK: - Verify pass state

    private struct VerifyPass {
        let position: Int
        let rows: Int
        let windowRows: [[Int]]
        var stream = 0
        var publishedCompressed: Int?
        var publishedKeys: Int?
        var hasSelection: [Bool]
        var selectionBlock: [Int?]
        var selectionCount: [Int]
        var hasCandidateMask: [Bool]
        var candidateMaskLength: [Int]
        var unpackedCompressed: [UnpackedCompressedKey?]
        /// `[block][row]` counts of compressed & index key rows after row `r`.
        var compressedCountAfterRow: [Int: [Int]] = [:]
        var indexKeyCountAfterRow: [Int: [Int]] = [:]

        init(position: Int, windowRows: [[Int]]) {
            let k = windowRows.count
            self.position = position
            self.rows = k
            self.windowRows = windowRows
            self.hasSelection = [Bool](repeating: false, count: k)
            self.selectionBlock = [Int?](repeating: nil, count: k)
            self.selectionCount = [Int](repeating: 0, count: k)
            self.hasCandidateMask = [Bool](repeating: false, count: k)
            self.candidateMaskLength = [Int](repeating: 0, count: k)
            self.unpackedCompressed = [UnpackedCompressedKey?](repeating: nil, count: k)
        }
    }

    // MARK: - Entry point

    /// Runtime-triggered full-residency `K = 2..4` single-CB multi-row verify.
    ///
    /// Returns `[DeepSeekV41Step]` of length `kept in 1...min(K, maxEmit)` with
    /// exact rollback of any rejected rows (`kept < K`), or `nil` without side
    /// effects whenever full-residency preconditions are unmet (`width < expertCount`,
    /// unpinned dense blocks/head, opt-out `MINIRUN_V41_SINGLE_CB_VERIFY=0`,
    /// tracing active, or non-rollbackable Engram index source).
    func verify(
        model: DeepSeekV41Model,
        candidateTokens: [Int],
        state: inout DeepSeekV41GenerationState,
        maxEmit: Int,
        eosTokenIDs: Set<Int>,
        cancellationCheck: () throws -> Void,
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void
    ) throws -> [DeepSeekV41Step]? {
        let k = candidateTokens.count
        guard singleCBMoEEnabled,
            singleCBVerifyEnabled,
            serves(model),
            model.trace == nil,
            model.dsparkTrace == nil,
            probe == nil,
            !preAttnRecallProbeEnabled,
            k >= 2, k <= Self.maxVerifyRows,
            k <= config.slidingWindow,
            maxEmit >= 1,
            state.nextPosition + k <= state.positionLimit
        else { return nil }

        guard let pinnedHead = model.source.pinnedHeadWeight(),
            pinnedHead.shape == [config.vocabularySize, config.hiddenSize],
            pinnedHead.dtype == .bfloat16 || pinnedHead.dtype == .float32
        else { return nil }

        let blocks = config.numberOfLayers
        let d = config.hiddenSize
        var pinnedBlocks = [DeepSeekV41BlockWeights]()
        pinnedBlocks.reserveCapacity(blocks)
        var blockExpertCounts = [Int]()
        var blockPerToken = [Int]()
        blockExpertCounts.reserveCapacity(blocks)
        blockPerToken.reserveCapacity(blocks)

        // Cheap pre-check BEFORE touching caches, Engram, or allocating verify scratch.
        for block in 0..<blocks {
            guard let weights = model.source.pinnedBlockWeights(block),
                let nativeSource = weights.experts as? DeepSeekV41NativeExpertSource,
                nativeSource.isFullBankResident
            else { return nil }
            let experts = try config.routedExpertCount(block: block)
            let perToken = try config.expertsPerToken(block: block)
            guard perToken >= 1, perToken <= routed.slotCapacity,
                perToken <= DeepSeekV41NativePass.maximumSlots,
                experts > perToken,
                weights.gateWeight.shape == [experts, d]
            else { return nil }
            pinnedBlocks.append(weights)
            blockExpertCounts.append(experts)
            blockPerToken.append(perToken)
        }

        // Check Engram rollback capability BEFORE mutating anything.
        let savedEngramSnapshot: Any?
        if !config.engramLayerIDs.isEmpty {
            guard let indices = state.engramIndices,
                let snap = indices.saveSnapshot()
            else { return nil }
            savedEngramSnapshot = snap
        } else {
            savedEngramSnapshot = nil
        }

        // Check embeddings shape/dtype before importing caches.
        let embedded = try model.source.embeddingRows(candidateTokens)
        guard embedded.dtype == .bfloat16, embedded.shape == [k, d] else { return nil }

        // Import/grow caches for `position + K` positions. Note: `willGrowKVCache`
        // may trigger Wave 3C-1 slab shedding (shrinking `width < expertCount`)
        // or disable `singleCBVerifyEnabled` if envelope headroom shrinks below
        // `verifyScratchBytes(kvCapacity:)`; re-check both below before allocating
        // verify scratch!
        let position = state.nextPosition
        try importIfNeeded(&state, model: model, additionalPositions: k)
        guard singleCBVerifyEnabled else { return nil }
        guard let caches else { throw NativeMetalRuntimeError.wrap("the chain holds no caches") }

        var fullBanks = [DeepSeekV41NativeFullBank]()
        fullBanks.reserveCapacity(blocks)
        defer { for bank in fullBanks { bank.release() } }
        for block in 0..<blocks {
            try cancellationCheck()
            let nativeSource = pinnedBlocks[block].experts as! DeepSeekV41NativeExpertSource
            guard let bank = try nativeSource.nativeFullBank(wrap: routed.nativeWrap),
                routed.supportsFullBank(bank)
            else { return nil }
            fullBanks.append(bank)
        }

        guard let boundHead = try? bind(pinnedHead) else { return nil }

        // Lazily allocate verify scratch & pipelines strictly AFTER full-bank
        // residency is confirmed.
        let vScratch = try resolveSingleCBVerifyScratch()
        try vScratch.ensureCandidateMaskCapacity(caches.capacity, device: runtime.device)
        let (routedVerifyInput, routedVerifyOutput) = try routed.prepareVerifyRouted(
            maxRows: Self.maxVerifyRows)

        // Hash & prefetch deduplicated Engram rows across all `K` tokens.
        var engramRows: [[[Int]]] = []
        var engramInfo = [Int: (ordinal: Int, queryWidth: Int)]()
        var engramAdvanced = false
        var engramCommitted = false
        func restoreEngramToStart() {
            if engramAdvanced, let snap = savedEngramSnapshot {
                try? state.engramIndices?.restoreSnapshot(snap)
                engramAdvanced = false
            }
        }
        defer {
            if !engramCommitted { restoreEngramToStart() }
        }
        if !config.engramLayerIDs.isEmpty {
            guard let indices = state.engramIndices else {
                throw DeepSeekV41Error.engram("this generation carries no Engram row-address source")
            }
            let hashed = try indices.rows(forTokens: candidateTokens)
            engramAdvanced = true
            guard hashed.count == k,
                hashed.allSatisfy({ $0.count == config.engramLayerIDs.count })
            else {
                restoreEngramToStart()
                throw DeepSeekV41Error.engram("the row-address source returned the wrong shape")
            }
            engramRows = (0..<config.engramLayerIDs.count).map { ordinal in
                (0..<k).map { hashed[$0][ordinal] }
            }
            do {
                try model.source.prefetchEngramRows(engramRows)
                engramInfo.reserveCapacity(config.engramLayerIDs.count)
                let headDim = config.engramHeadDimension
                for (ordinal, blockID) in config.engramLayerIDs.enumerated() {
                    try cancellationCheck()
                    guard let engramWeights = pinnedBlocks[blockID].engram else {
                        throw DeepSeekV41Error.engram(
                            "block \(blockID) has Engram rows and no weights")
                    }
                    let staging = vScratch.engramStaging[ordinal]
                    var queryWidth = 0
                    for r in 0..<k {
                        let rowList = engramRows[ordinal][r]
                        let codeBytes = rowList.count * headDim
                        let scaleBytes = codeBytes / 32
                        queryWidth = try prepareEngram(
                            engramWeights, rows: rowList,
                            intoCodes: staging.codes, codesOffset: r * codeBytes,
                            intoScales: staging.scales, scalesOffset: r * scaleBytes)
                    }
                    engramInfo[blockID] = (ordinal: ordinal, queryWidth: queryWidth)
                }
            } catch {
                restoreEngramToStart()
                throw error
            }
        }

        // Pre-bind final norm and any explicit bfloat16 `outputDown`.
        let finalNorm = try model.source.finalNormWeight()
        _ = try bind(finalNorm)
        for block in 0..<blocks {
            if pinnedBlocks[block].attention.outputDownSource == nil,
                let explicit = pinnedBlocks[block].attention.outputDown,
                !isBound(explicit)
            {
                _ = try bind(explicit)
            }
        }

        // Copy `K` embeddings into `vScratch.streams[0]` (`[K, m, d]`) and
        // initialize identity `feedForwardPre` (`[K, m]`).
        let m = config.hyperConnectionMultiplicity
        let rowBytes = d * 2
        let embeddedBytes = embedded.asData(access: .copy).data
        embeddedBytes.withUnsafeBytes { raw in
            for r in 0..<k {
                let src = raw.baseAddress! + r * rowBytes
                for streamIdx in 0..<m {
                    (vScratch.streams[0].contents() + (r * m + streamIdx) * rowBytes).copyMemory(
                        from: src, byteCount: rowBytes)
                }
            }
        }
        let identity = vScratch.feedForwardPre.contents().bindMemory(to: Float.self, capacity: k * m)
        for r in 0..<k {
            for streamIdx in 0..<m {
                identity[r * m + streamIdx] = streamIdx == 0 ? 1 : 0
            }
        }

        // Backup State (i): `Caches.windows` `K` overwritten slots per layer BEFORE encoding CB.
        let winSize = config.slidingWindow
        let winRowBytes = vScratch.windowRowBytes
        let winBackupBase = vScratch.windowBackup.contents()
        for block in 0..<blocks {
            let winSrc = caches.windows[block].pointer
            for r in 0..<k {
                let slotIdx = (position + r) % winSize
                (winBackupBase + (block * vScratch.maxRows + r) * winRowBytes).copyMemory(
                    from: winSrc + slotIdx * winRowBytes, byteCount: winRowBytes)
            }
        }

        // Backup State (ii) initial host copy (for error unwind): `Caches.compressorState`.
        var compressorInitialBackup = [Int: [UInt8]]()
        for (block, storage) in caches.compressorState {
            let bytes = 2 * model.geometries[block].compressionRatio * config.attentionHeadDimension * 4
            var copy = [UInt8](repeating: 0, count: bytes)
            copy.withUnsafeMutableBytes { dst in
                dst.baseAddress!.copyMemory(from: storage.pointer, byteCount: bytes)
            }
            compressorInitialBackup[block] = copy
        }

        // Backup State (iii): compressed & indexKey row counts.
        let savedCompressedCount = caches.compressedCount
        let savedIndexKeyCount = caches.indexKeyCount

        func restoreAllOnError() {
            for block in 0..<blocks {
                let winDst = caches.windows[block].pointer
                for r in 0..<k {
                    let slotIdx = (position + r) % winSize
                    (winDst + slotIdx * winRowBytes).copyMemory(
                        from: winBackupBase + (block * vScratch.maxRows + r) * winRowBytes,
                        byteCount: winRowBytes)
                }
            }
            for (block, copy) in compressorInitialBackup {
                if let storage = caches.compressorState[block] {
                    copy.withUnsafeBytes { src in
                        storage.pointer.copyMemory(from: src.baseAddress!, byteCount: copy.count)
                    }
                }
            }
            caches.compressedCount = savedCompressedCount
            caches.indexKeyCount = savedIndexKeyCount
            restoreEngramToStart()
        }

        // Zero per-row router status flags.
        let statusPtr = vScratch.routerStatus.contents().bindMemory(to: UInt32.self, capacity: k)
        for r in 0..<k { statusPtr[r] = 0 }

        var windowRowsPerToken = [[Int]]()
        windowRowsPerToken.reserveCapacity(k)
        for r in 0..<k {
            windowRowsPerToken.append(
                try DeepSeekV41WindowIndices.rows(
                    windowSize: winSize, sequenceLength: 1, startPosition: position + r)[0])
        }
        var pass = VerifyPass(position: position, windowRows: windowRowsPerToken)
        let segment = try Segment(self)
        var committed = false
        defer {
            segment.endEncoding()
            if committed { segment.buffer.waitUntilCompleted() }
        }

        let geometry = model.hyperGeometry
        let vocab = config.vocabularySize
        let slotIndex: Int
        let logitsBuf: MTLBuffer
        let capturesDSparkHiddens =
            model.onDSparkMainHiddens != nil && !config.draftTargetLayerIDs.isEmpty
        var targetLayerOrdinals = [Int: Int](minimumCapacity: config.draftTargetLayerIDs.count)
        if capturesDSparkHiddens {
            for (ord, layerID) in config.draftTargetLayerIDs.enumerated() {
                targetLayerOrdinals[layerID] = ord
            }
        }
        let dsparkRowStride = Swift.max(1, config.draftTargetLayerIDs.count) * d

        do {
            for block in 0..<blocks {
                try cancellationCheck()
                try fault?(block, "block")
                let weights = pinnedBlocks[block]
                let hyper = weights.hyper
                let experts = blockExpertCounts[block]
                let perToken = blockPerToken[block]
                var current = pass.stream

                if let info = engramInfo[block], let engramWeights = weights.engram {
                    try encodeEngramVerify(
                        segment.encoder, vScratch: vScratch, engramWeights,
                        rowsPerToken: engramRows[info.ordinal][0].count,
                        queryWidth: info.queryWidth,
                        input: vScratch.streams[current],
                        output: vScratch.streams[1 - current],
                        staging: vScratch.engramStaging[info.ordinal],
                        batch: k)
                    current = 1 - current
                }
                if let targetOrd = targetLayerOrdinals[block] {
                    try dispatchVerify(
                        segment.encoder, vScratch.verifyRuntime,
                        DeepSeekV41NativeChainKernels.verifyStreamMeanBF16Name,
                        [
                            .buffer(vScratch.streams[current], 0),
                            .buffer(vScratch.dsparkTargetMeans, 0),
                            .uint(UInt32(d)),
                            .uint(UInt32(config.hyperConnectionMultiplicity)),
                            .uint(UInt32(dsparkRowStride)),
                            .uint(UInt32(targetOrd * d)),
                        ], threads: (d, k, 1), group: Swift.min(256, d))
                }

                try mixes(
                    segment.encoder, stream: vScratch.streams[current],
                    function: hyper.attentionFunction, scale: hyper.attentionScale,
                    base: hyper.attentionBase, pre: vScratch.attentionPre,
                    post: vScratch.attentionPost, comb: vScratch.attentionComb,
                    geometry: geometry, projectedBuffer: vScratch.projected, rows: k)
                try contract(
                    segment.encoder, stream: vScratch.streams[current],
                    preMix: vScratch.feedForwardPre, weight: hyper.attentionNorm,
                    output: slot(vScratch.attentionInput), rows: k)
                try encodeAttentionVerify(
                    segment.encoder, vScratch: vScratch, block: block,
                    weights: weights.attention, model: model, caches: caches, pass: &pass)
                try expand(
                    segment.encoder, branch: vScratch.attended,
                    residual: vScratch.streams[current],
                    post: vScratch.attentionPost, comb: vScratch.attentionComb,
                    output: vScratch.streams[1 - current], rows: k)
                current = 1 - current

                try mixes(
                    segment.encoder, stream: vScratch.streams[current],
                    function: hyper.feedForwardFunction, scale: hyper.feedForwardScale,
                    base: hyper.feedForwardBase, pre: vScratch.feedForwardPre,
                    post: vScratch.feedForwardPost, comb: vScratch.feedForwardComb,
                    geometry: geometry, projectedBuffer: vScratch.projected, rows: k)
                try contract(
                    segment.encoder, stream: vScratch.streams[current],
                    preMix: vScratch.attentionPre, weight: hyper.feedForwardNorm,
                    output: slot(routedVerifyInput), rows: k)

                // Multi-row router logits + scores/ranked + GPU Top-K selection.
                try verifyMatvecF32(
                    segment.encoder, vScratch: vScratch,
                    input: slot(routedVerifyInput), inputType: "bfloat",
                    weight: weights.gateWeight, output: slot(vScratch.routerLogits), rows: k)
                let bias = try bind(weights.gateBias)
                try dispatchVerify(
                    segment.encoder, vScratch.verifyRuntime,
                    DeepSeekV41NativeChainKernels.verifyRouterScoresName(
                        try Self.metalType(weights.gateBias)),
                    [
                        .buffer(vScratch.routerLogits, 0), .buffer(bias.buffer, bias.offset),
                        .buffer(vScratch.routerScores, 0), .buffer(vScratch.routerRanked, 0),
                        .uint(UInt32(experts)), .float(DeepSeekV41Router.softplusThreshold),
                    ], threads: (experts, k, 1), group: Swift.min(256, experts))
                try dispatchVerify(
                    segment.encoder, vScratch.verifyRuntime,
                    DeepSeekV41NativeChainKernels.verifyRouterTopKName,
                    [
                        .buffer(vScratch.routerScores, 0), .buffer(vScratch.routerRanked, 0),
                        .buffer(vScratch.selectedExperts, 0), .buffer(vScratch.selectedWeights, 0),
                        .buffer(vScratch.routerStatus, 0),
                        .uint(UInt32(experts)), .uint(UInt32(perToken)),
                        .uint((config.normalizedTopK && perToken > 1) ? 1 : 0),
                        .float(config.routingScale),
                        .float(DeepSeekV41Router.normalizationEpsilon),
                    ], threads: (k, 1, 1), group: 32, threadgroups: true)

                // Multi-row shared expert + GPU-indirect full-bank routed MoE + combine + expand.
                try encodeSharedVerify(
                    segment.encoder, vScratch: vScratch, weights: weights,
                    input: routedVerifyInput, batch: k)
                try fault?(block, "shared")
                try routed.encodeIndirectChainRoutedMultiRow(
                    on: segment.encoder, bank: fullBanks[block],
                    selectedExperts: vScratch.selectedExperts,
                    selectedWeights: vScratch.selectedWeights,
                    rows: k, slotsPerRow: perToken, swiGLULimit: config.swiGLULimit,
                    isConcurrent: false)
                try fault?(block, "tail")
                try dispatch(
                    segment.encoder, "v41c_moe_combine",
                    [
                        .buffer(routedVerifyOutput, 0), .buffer(vScratch.sharedOut, 0),
                        .buffer(vScratch.moeOut, 0), .uint(UInt32(k * d)),
                    ], threads: (k * d, 1, 1), group: 256)
                try expand(
                    segment.encoder, branch: vScratch.moeOut,
                    residual: vScratch.streams[current],
                    post: vScratch.feedForwardPost, comb: vScratch.feedForwardComb,
                    output: vScratch.streams[1 - current], rows: k)
                pass.stream = 1 - current
            }

            // Final RMSNorm + multi-row pinned `lm_head` + multi-row GPU argmax in the SAME CB.
            try contract(
                segment.encoder, stream: vScratch.streams[pass.stream],
                preMix: vScratch.feedForwardPre, weight: finalNorm,
                output: slot(vScratch.normalized), rows: k)
            slotIndex = 1 - lastVerifyHeadLogitsSlot
            for owner in verifyHeadLogitsOwners[slotIndex] { owner.value?.detach() }
            verifyHeadLogitsOwners[slotIndex].removeAll(keepingCapacity: true)
            logitsBuf = vScratch.headLogits[slotIndex]
            try dispatchVerify(
                segment.encoder, vScratch.verifyRuntime,
                DeepSeekV41NativeChainKernels.verifyMatvecName(
                    "bfloat", try Self.metalType(pinnedHead), rows: k),
                [
                    .buffer(vScratch.normalized, 0), .buffer(boundHead.buffer, boundHead.offset),
                    .ints([Int32(vocab), Int32(d)]),
                    .buffer(logitsBuf, 0),
                ], threads: (128, (vocab + 7) / 8, 1), group: 128)
            let argmaxTGs = Swift.min(
                Self.argmaxMaxThreadgroups, Swift.max(1, (vocab + 255) / 256))
            try dispatchVerify(
                segment.encoder, vScratch.verifyRuntime,
                DeepSeekV41NativeChainKernels.verifyArgmaxStage1Name,
                [
                    .buffer(logitsBuf, 0), .buffer(vScratch.argmaxPartialVal, 0),
                    .buffer(vScratch.argmaxPartialIdx, 0), .buffer(vScratch.argmaxPartialNF, 0),
                    .uint(UInt32(vocab)), .uint(UInt32(argmaxTGs)),
                ], threads: (argmaxTGs, k, 1), group: 256, threadgroups: true)
            try dispatchVerify(
                segment.encoder, vScratch.verifyRuntime,
                DeepSeekV41NativeChainKernels.verifyArgmaxStage2Name,
                [
                    .buffer(vScratch.argmaxPartialVal, 0), .buffer(vScratch.argmaxPartialIdx, 0),
                    .buffer(vScratch.argmaxPartialNF, 0), .buffer(vScratch.argmaxOut, 0),
                    .uint(UInt32(argmaxTGs)),
                ], threads: (1, k, 1), group: 256, threadgroups: true)

            let done = commitForWait(segment)
            committed = true
            let waited = try waitSingleCB(for: segment, done)
            record { $0.blockWaitSeconds += waited }
        } catch {
            restoreAllOnError()
            throw error
        }

        // Acceptance walk + finiteness validation over kept rows `0..<kept`.
        let headStarted = MonotonicClock.now()
        let argmaxOut = vScratch.argmaxOut.contents().bindMemory(to: UInt32.self, capacity: k * 2)
        let effectiveMaxEmit = Swift.min(k, maxEmit)
        var acceptedGreedy = [Int]()
        acceptedGreedy.reserveCapacity(effectiveMaxEmit)

        for r in 0..<effectiveMaxEmit {
            let st = statusPtr[r]
            if (st & 1) != 0 {
                restoreAllOnError()
                throw DeepSeekV41Error.experts("router: produced a non-finite score")
            }
            if (st & 2) != 0 {
                restoreAllOnError()
                throw DeepSeekV41Error.experts("router: selected scores cannot be normalized")
            }
            let nonFinite = argmaxOut[r * 2 + 1]
            if nonFinite != 0 {
                restoreAllOnError()
                let ptr = (logitsBuf.contents() + r * vocab * 4).bindMemory(
                    to: Float.self, capacity: vocab)
                for index in 0..<vocab where !ptr[index].isFinite {
                    throw DeepSeekV41Error.configuration(
                        "logit \(index) is not finite; refusing to choose a token")
                }
                throw DeepSeekV41Error.configuration(
                    "logit is not finite; refusing to choose a token")
            }
            let greedy = Int(argmaxOut[r * 2])
            acceptedGreedy.append(greedy)
            if r + 1 >= effectiveMaxEmit || eosTokenIDs.contains(greedy)
                || r + 1 >= k || greedy != candidateTokens[r + 1]
            {
                break
            }
        }
        let kept = acceptedGreedy.count

        // Exact partial-rejection rollback across all 5 mutable states when `kept < k`.
        if kept < k {
            // (i) Restore `Caches.windows` slots `r in kept..<k` (`p >= windowSize` wraparound safe!).
            for block in 0..<blocks {
                let winDst = caches.windows[block].pointer
                for r in kept..<k {
                    let slotIdx = (position + r) % winSize
                    (winDst + slotIdx * winRowBytes).copyMemory(
                        from: winBackupBase + (block * vScratch.maxRows + r) * winRowBytes,
                        byteCount: winRowBytes)
                }
            }
            // (ii) Restore `Caches.compressorState[block]` from row `kept - 1` snapshot.
            for (block, storage) in caches.compressorState {
                if let backup = vScratch.compressorBackup[block] {
                    let bytes =
                        2 * model.geometries[block].compressionRatio * config.attentionHeadDimension * 4
                    storage.pointer.copyMemory(
                        from: backup.contents() + (kept - 1) * bytes, byteCount: bytes)
                }
            }
            // (iii) Truncate `compressedCount` & `indexKeyCount` to row `kept - 1`.
            for (block, perRow) in pass.compressedCountAfterRow {
                caches.compressedCount[block] = perRow[kept - 1]
            }
            for (block, perRow) in pass.indexKeyCountAfterRow {
                caches.indexKeyCount[block] = perRow[kept - 1]
            }
            // (iv) Restore `DeepSeekV41EngramHasher` to pre-verify snapshot & re-advance `0..<kept`.
            if !config.engramLayerIDs.isEmpty, let snap = savedEngramSnapshot,
                let indices = state.engramIndices
            {
                try indices.restoreSnapshot(snap)
                _ = try indices.rows(forTokens: Array(candidateTokens.prefix(kept)))
            }
        }
        engramCommitted = true

        // Build lazy zero-copy `DeepSeekV41Step`s for each emitted step `0..<kept`.
        var steps = [DeepSeekV41Step]()
        steps.reserveCapacity(kept)
        for r in 0..<kept {
            let box = DeepSeekV41NativeLogitsBuffer(
                buffer: logitsBuf, count: vocab, offsetBytes: r * vocab * 4)
            verifyHeadLogitsOwners[slotIndex].append(WeakLogitsOwner(value: box))
            steps.append(
                DeepSeekV41Step(
                    lazyLogits: box, greedyTokenID: acceptedGreedy[r], completedBlocks: blocks))
        }
        lastVerifyHeadLogitsSlot = slotIndex
        let headSeconds = MonotonicClock.seconds(since: headStarted)

        for block in 0..<blocks {
            model.source.recordPinnedBlockServed(block)
            fullBanks[block].recordRoutedPass(expertsPerToken: kept * blockPerToken[block])
            onBlockCompleted(block + 1, blocks)
        }
        model.source.recordPinnedHeadServed()

        // (v) Export state & advance `DeepSeekV41GenerationState` by exact `kept`.
        exportVerifyState(&state, model: model, pass: pass, kept: kept, vScratch: vScratch)
        purgeWrapped()
        state.nextPosition = position + kept
        state.consumedTokenIDs.append(contentsOf: candidateTokens.prefix(kept))
        if let onDSparkMainHiddens = model.onDSparkMainHiddens, capturesDSparkHiddens {
            let ptr = vScratch.dsparkTargetMeans.contents().bindMemory(
                to: UInt16.self, capacity: k * dsparkRowStride)
            let committedMains = (0..<kept).map { r in
                Array(UnsafeBufferPointer(start: ptr + r * dsparkRowStride, count: dsparkRowStride))
            }
            onDSparkMainHiddens(position, committedMains)
        }
        record {
            $0.passes += 1
            $0.singleCBVerifyPasses += 1
            $0.singleCBVerifyProposed += k
            $0.singleCBVerifyKept += kept
            if kept < k { $0.singleCBVerifyRollbacks += 1 }
            $0.nativeBlocks += blocks
            $0.nativeHeads += 1
            $0.headSeconds += headSeconds
        }
        return steps
    }

    // MARK: - Multi-row block sub-encoders

    private func encodeEngramVerify(
        _ e: MTLComputeCommandEncoder,
        vScratch: SingleCBVerifyScratch,
        _ engram: DeepSeekV41BlockWeights.Engram,
        rowsPerToken: Int,
        queryWidth: Int,
        input: MTLBuffer,
        output: MTLBuffer,
        staging: (codes: MTLBuffer, scales: MTLBuffer),
        batch k: Int
    ) throws {
        let m = config.hyperConnectionMultiplicity
        let d = config.hiddenSize
        let countPerToken = rowsPerToken * config.engramHeadDimension
        let totalCount = k * countPerToken
        let qBound = try bind(engram.queryWeight)
        let kBound = try bind(engram.keyWeight)
        try dispatch(
            e,
            DeepSeekV41NativeChainKernels.engramMulWeightsName(
                try Self.metalType(engram.queryWeight), try Self.metalType(engram.keyWeight)),
            [
                .buffer(qBound.buffer, qBound.offset), .buffer(kBound.buffer, kBound.offset),
                .buffer(vScratch.engramWeight, 0), .uint(UInt32(queryWidth)),
            ], threads: (queryWidth, 1, 1), group: 256)
        try dispatch(
            e, "v41c_engram_dequant",
            [
                .buffer(staging.codes, 0), .buffer(staging.scales, 0),
                .buffer(vScratch.engramActivation, 0), .uint(UInt32(totalCount)),
            ], threads: (totalCount, 1, 1), group: 256)
        try actQuant(
            e, "float", slot(vScratch.engramActivation), slot(vScratch.engramRounded),
            count: totalCount)
        try verifyBlockFP8(
            e, vScratch: vScratch, engram.keyValue,
            input: slot(vScratch.engramRounded), output: slot(vScratch.engramKeyValue),
            batch: k, inputElement: .float32, outputElement: .float32)
        let width = k * (m + 1) * d
        try dispatch(
            e, "v41c_cast_f32_bf16",
            [
                .buffer(vScratch.engramKeyValue, 0), .buffer(vScratch.engramKeyValueBF16, 0),
                .uint(UInt32(width)),
            ], threads: (width, 1, 1), group: 256)
        try dispatchVerify(
            e, vScratch.verifyRuntime, DeepSeekV41NativeChainKernels.verifyEngramGateName,
            [
                .buffer(input, 0), .buffer(vScratch.engramKeyValueBF16, 0),
                .buffer(vScratch.engramWeight, 0), .buffer(output, 0),
                .uint(UInt32(d)), .uint(UInt32(queryWidth == d ? 0 : d)),
                .float(config.rmsNormEpsilon), .float(Float(1.0 / Double(d))),
                .float(Float(1.0 / Double(d).squareRoot())), .uint(UInt32(m * d)),
                .uint(UInt32(m)),
            ], threads: (m, k, 1), group: DeepSeekV41NativeChainKernels.reductionThreads,
            threadgroups: true)
    }

    private func encodeSharedVerify(
        _ encoder: MTLComputeCommandEncoder,
        vScratch: SingleCBVerifyScratch,
        weights: DeepSeekV41BlockWeights,
        input: MTLBuffer,
        batch k: Int
    ) throws {
        let d = config.hiddenSize
        try actQuant(
            encoder, "bfloat", slot(input), slot(vScratch.feedForwardRounded), count: k * d)
        try verifyBlockFP8Pair(
            encoder, vScratch: vScratch, weights.sharedGate, weights.sharedUp,
            input: slot(vScratch.feedForwardRounded),
            firstOutput: slot(vScratch.sharedGate), secondOutput: slot(vScratch.sharedUp),
            batch: k)
        let width = weights.sharedGate.outFeatures
        try dispatch(
            encoder, DeepSeekV41NativeChainKernels.swiGLUName,
            [
                .buffer(vScratch.sharedGate, 0), .ints([Int32(k), Int32(width)]),
                .buffer(vScratch.sharedUp, 0), .floats([1]),
                .float(config.swiGLULimit), .buffer(vScratch.sharedActivation, 0),
            ], threads: (128, (k * (width / 32) + 3) / 4, 1), group: 128)
        try verifyBlockFP8(
            encoder, vScratch: vScratch, weights.sharedDown,
            input: slot(vScratch.sharedActivation), output: slot(vScratch.sharedOut), batch: k)
    }

    private func encodeAttentionVerify(
        _ e: MTLComputeCommandEncoder,
        vScratch: SingleCBVerifyScratch,
        block: Int,
        weights w: DeepSeekV41AttentionWeights,
        model: DeepSeekV41Model,
        caches: Caches,
        pass: inout VerifyPass
    ) throws {
        let g = model.geometries[block]
        let table = model.tables[block]
        let p = pass.position
        let k = pass.rows
        let d = config.hiddenSize
        let hd = g.headDimension

        // 1. Multi-row Q & KV projections (each weight matrix read ONCE across all `K` rows!).
        try actQuant(e, "bfloat", slot(vScratch.attentionInput), slot(vScratch.rounded), count: k * d)
        try verifyBlockFP8Pair(
            e, vScratch: vScratch, w.queryDown, w.keyValue,
            input: slot(vScratch.rounded), firstOutput: slot(vScratch.queryRaw),
            secondOutput: slot(vScratch.keyValueRaw), batch: k)
        try rmsNorm(
            e, input: slot(vScratch.queryRaw), inputType: "bfloat", weight: w.queryNorm,
            output: slot(vScratch.queryLatent), count: g.queryLowRank, epsilon: g.normEpsilon,
            rows: k)
        try actQuant(
            e, "bfloat", slot(vScratch.queryLatent), slot(vScratch.queryRounded),
            count: k * g.queryLowRank)
        try verifyBlockFP8(
            e, vScratch: vScratch, w.queryUp,
            input: slot(vScratch.queryRounded), output: slot(vScratch.queries), batch: k)
        try ropeMultiRow(
            e, slot(vScratch.queries), rows: k, vectors: g.heads, width: hd,
            table: table, startPosition: p)
        try rmsNorm(
            e, input: slot(vScratch.keyValueRaw), inputType: "bfloat", weight: w.keyValueNorm,
            output: slot(vScratch.keyValueNormed), count: hd, epsilon: g.normEpsilon, rows: k)
        try ropeMultiRow(
            e, slot(vScratch.keyValueNormed), rows: k, vectors: 1, width: hd,
            table: table, startPosition: p)

        // Precompute multi-row compressor projections (`compressorKeyValue` & `compressorGate`)
        // and indexer query/head-logit projections once across all `K` rows when active!
        if g.compressionRatio > 0, g.mode == .full {
            guard let keyValue = w.compressorKeyValue else {
                throw DeepSeekV41Error.configuration("block \(block) is a KV source with no compressor")
            }
            try verifyMatvecF32(
                e, vScratch: vScratch, input: slot(vScratch.attentionInput), inputType: "bfloat",
                weight: keyValue, output: slot(vScratch.compressorValues), rows: k)
            if g.compressionRatio > 1 {
                guard let gate = w.compressorGate else {
                    throw DeepSeekV41Error.configuration("block \(block)'s compressor has no gate")
                }
                try verifyMatvecF32(
                    e, vScratch: vScratch, input: slot(vScratch.attentionInput), inputType: "bfloat",
                    weight: gate, output: slot(vScratch.compressorScores), rows: k)
            }
        }
        let maxCompressedLen = g.compressionRatio > 0 ? (p + k) / g.compressionRatio : 0
        if g.compressionRatio > 0, (g.mode == .full || g.mode == .reindex),
            maxCompressedLen > g.indexTopK
        {
            guard let queryUp = w.indexerQueryUp, let projection = w.indexerWeights else {
                throw DeepSeekV41Error.configuration("block \(block) needs indexer weights")
            }
            let iHeads = g.indexHeads
            let id = g.indexHeadDimension
            try verifyBlockFP8(
                e, vScratch: vScratch, queryUp,
                input: slot(vScratch.queryRounded), output: slot(vScratch.indexQueries), batch: k)
            try ropeMultiRow(
                e, slot(vScratch.indexQueries), rows: k, vectors: iHeads, width: id,
                table: table, startPosition: p)
            try fp4(
                e, compressed: false, slot(vScratch.indexQueries),
                slot(vScratch.indexQueriesRounded), count: k * iHeads * id)
            try verifyMatvecF32(
                e, vScratch: vScratch, input: slot(vScratch.attentionInput), inputType: "bfloat",
                weight: projection, output: slot(vScratch.indexHeadLogits), rows: k)
        }

        let window = caches.windows[block]
        let sinks = try Self.hostFloats(w.sink)
        let useMatrixMLA = matrixMLAEnabled && runtime.device.supportsFamily(.apple7)
        let matrixNSG = useMatrixMLA
            ? DeepSeekV41NativeChainKernels.matrixMLASimdgroups(headDimension: hd) : nil
        let kvRowStrideBytes = vScratch.kvRowCapacity * hd * 2
        let selectStrideBytes = vScratch.selectCapacity * 4

        var compCounts = [Int]()
        var keyCounts = [Int]()
        if g.compressionRatio > 0, g.mode == .full {
            compCounts.reserveCapacity(k)
            keyCounts.reserveCapacity(k)
        }

        // 2. Per-row causal KV update, compressor snapshot, indexer selection, and attention
        //    (`r = 0..<K` sequentially -> 100% bit-identical to `K = 1` at `p + r`).
        for r in 0..<k {
            let pos = p + r
            try packWindowRow(
                e, input: slot(vScratch.keyValueNormed, r * hd * 2),
                output: slot(window.buffer), row: pos % g.windowSize, headDimension: hd)

            var selectedCount = 0
            if g.compressionRatio > 0 {
                let ratio = g.compressionRatio
                let compressedLength = (pos + 1) / ratio
                if g.mode == .full {
                    try encodeCompressorVerifyRow(
                        e, vScratch: vScratch, block: block, row: r, geometry: g, weights: w,
                        table: table, caches: caches, position: pos)
                    compCounts.append(caches.compressedCount[block] ?? 0)
                    keyCounts.append(caches.indexKeyCount[block] ?? 0)
                    pass.publishedCompressed = block
                    pass.publishedKeys = block
                    pass.unpackedCompressed[r] = nil
                }
                if g.mode == .full || g.mode == .reindex {
                    selectedCount = Swift.min(g.indexTopK, compressedLength)
                    pass.hasSelection[r] = true
                    pass.selectionBlock[r] = block
                    pass.selectionCount[r] = selectedCount
                    pass.unpackedCompressed[r] = nil
                    if compressedLength <= g.indexTopK {
                        if selectedCount > 0 {
                            try dispatch(
                                e, "v41c_iota",
                                [
                                    .buffer(vScratch.selectedIndices, r * selectStrideBytes),
                                    .uint(UInt32(selectedCount)),
                                ],
                                threads: (selectedCount, 1, 1),
                                group: Swift.min(256, selectedCount))
                        }
                        if g.isCandidateSource {
                            pass.hasCandidateMask[r] = false
                            pass.candidateMaskLength[r] = 0
                        }
                    } else {
                        try encodeScoreAndSelectVerifyRow(
                            e, vScratch: vScratch, block: block, row: r, geometry: g,
                            caches: caches, pass: &pass, compressedLength: compressedLength)
                    }
                } else {
                    guard pass.hasSelection[r], pass.selectionBlock[r] != nil else {
                        throw DeepSeekV41Error.configuration(
                            "block \(block) reuses a Top-K nobody published")
                    }
                    selectedCount = pass.selectionCount[r]
                }
            }

            let kvOffset = r * kvRowStrideBytes
            try unpackWindow(
                e, input: slot(window.buffer), output: slot(vScratch.keysAndValues, kvOffset),
                rows: g.windowSize, headDimension: hd)
            if selectedCount > 0 {
                let compressedLength = (pos + 1) / g.compressionRatio
                guard let source = pass.publishedCompressed,
                    let rowsStorage = caches.compressed[source],
                    (caches.compressedCount[source] ?? 0) >= compressedLength
                else {
                    throw DeepSeekV41Error.configuration(
                        "block \(block) needs \(compressedLength) compressed rows and nobody "
                            + "published them")
                }
                let unpackedKey = pass.selectionBlock[r].map {
                    UnpackedCompressedKey(
                        sourceBlock: source, selectionBlock: $0, headDimension: hd,
                        windowSize: g.windowSize, selectedCount: selectedCount,
                        compressionRatio: g.compressionRatio)
                }
                if g.mode == .reuse, let unpackedKey, pass.unpackedCompressed[r] == unpackedKey {
                    record { $0.reuseGatherSkips += 1 }
                } else {
                    try dispatch(
                        e, "v41c_gather_fp4_e4m3_16",
                        [
                            .buffer(rowsStorage.buffer, 0),
                            .buffer(vScratch.keysAndValues, kvOffset + g.windowSize * hd * 2),
                            .buffer(vScratch.selectedIndices, r * selectStrideBytes),
                            .uint(UInt32(hd)), .uint(UInt32(selectedCount)),
                        ], threads: (hd, selectedCount, 1), group: Swift.min(256, hd))
                    pass.unpackedCompressed[r] = unpackedKey
                }
            }

            var indices = pass.windowRows[r]
            if selectedCount > 0 {
                indices.reserveCapacity(indices.count + selectedCount)
                for rank in 0..<selectedCount {
                    indices.append(g.windowSize + rank)
                }
            }
            var flat = [Int32]()
            var offsets: [Int32] = [0]
            var currentTile = -1
            for (idxPos, index) in indices.enumerated() where index != -1 {
                if idxPos / DeepSeekV41SparseAttention.tileWidth != currentTile {
                    currentTile = idxPos / DeepSeekV41SparseAttention.tileWidth
                    if !flat.isEmpty { offsets.append(Int32(flat.count)) }
                }
                flat.append(Int32(index))
            }
            guard !flat.isEmpty else {
                throw DeepSeekV41Error.configuration("block \(block) attends to no row")
            }
            offsets.append(Int32(flat.count))

            let qOffset = r * g.heads * hd * 2
            let outOffset = r * g.heads * hd * 4
            if let nsg = matrixNSG {
                try encodeMatrixMLA(
                    e, queries: vScratch.queries, queriesOffset: qOffset,
                    kv: vScratch.keysAndValues, kvOffset: kvOffset,
                    sinks: sinks, flatIndices: flat, heads: g.heads, headDimension: hd,
                    simdgroups: nsg, headBlocks: Self.matrixMLAHeadBlocks,
                    scale: g.softmaxScale, output: vScratch.attentionOut, outputOffset: outOffset)
                record { $0.matrixMLABlocks += 1 }
            } else {
                let shape = DeepSeekV41NativeChainKernels.sparseShape(dimension: hd)
                try dispatch(
                    e, DeepSeekV41NativeChainKernels.sparseName(shape.group, shape.slots),
                    [
                        .buffer(vScratch.queries, qOffset), .ints([Int32(g.heads), Int32(hd)]),
                        .buffer(vScratch.keysAndValues, kvOffset), .floats(sinks),
                        .ints(flat), .ints(offsets), .int(Int32(offsets.count - 1)),
                        .float(g.softmaxScale), .buffer(vScratch.attentionOut, outOffset),
                    ], threads: (shape.group, g.heads, 1), group: shape.group)
            }
        }

        if g.compressionRatio > 0, g.mode == .full {
            pass.compressedCountAfterRow[block] = compCounts
            pass.indexKeyCountAfterRow[block] = keyCounts
        }

        // 3. Multi-row output cast, inverse RoPE, `wo_a`, and `wo_b` (each weight read ONCE!).
        let countPerToken = g.heads * hd
        let totalCount = k * countPerToken
        try dispatch(
            e, "v41c_cast_f32_bf16",
            [
                .buffer(vScratch.attentionOut, 0), .buffer(vScratch.attentionBF16, 0),
                .uint(UInt32(totalCount)),
            ], threads: (totalCount, 1, 1), group: 256)
        try ropeMultiRow(
            e, slot(vScratch.attentionBF16), rows: k, vectors: g.heads, width: hd,
            table: table, startPosition: p, inverse: true)
        try actQuant(
            e, "bfloat", slot(vScratch.attentionBF16), slot(vScratch.groupedRounded),
            count: totalCount)

        let groups = g.outputGroups
        let outRows: Int
        if let source = w.outputDownSource {
            outRows = w.outputDown?.shape[0] ?? (groups * g.outputLowRank)
            let columns = source.inFeatures
            guard groups > 0, source.outFeatures == outRows, columns * groups == countPerToken,
                outRows % groups == 0, columns % BlockFP8Weights.mlxGroupSize == 0
            else {
                throw NativeMetalRuntimeError.wrap("wo_a Block-FP8 geometry mismatch in verify")
            }
            let codes = try bind(source.packed)
            let scales = try bind(source.expandedScales)
            try dispatchVerify(
                e, vScratch.verifyRuntime,
                DeepSeekV41NativeChainKernels.verifyGroupedBlockFP8Name(rows: k),
                [
                    .buffer(vScratch.groupedRounded, 0),
                    .ints([Int32(k), Int32(groups), Int32(columns)]),
                    .buffer(codes.buffer, codes.offset), .buffer(scales.buffer, scales.offset),
                    .ints([Int32(outRows), Int32(columns)]), .int(Int32(outRows / groups)),
                    .buffer(vScratch.latent, 0),
                ], threads: (128, (outRows + 7) / 8, 1), group: 128)
            record { $0.outputDownBlockFP8 += 1 }
        } else {
            guard let explicit = w.outputDown, explicit.shape.count == 2 else {
                throw DeepSeekV41Error.configuration(
                    "block \(block) attention weights carry neither outputDown nor outputDownSource")
            }
            outRows = explicit.shape[0]
            let outputDown = try bind(explicit)
            try dispatch(
                e, DeepSeekV41NativeChainKernels.groupedName(try Self.metalType(explicit)),
                [
                    .buffer(vScratch.groupedRounded, 0),
                    .ints([Int32(k), Int32(groups), Int32(countPerToken / groups)]),
                    .buffer(outputDown.buffer, outputDown.offset),
                    .ints([Int32(explicit.shape[0]), Int32(explicit.shape[1])]),
                    .int(Int32(outRows / groups)), .buffer(vScratch.latent, 0),
                ], threads: (128, (outRows + 7) / 8, k), group: 128)
        }
        try actQuant(
            e, "bfloat", slot(vScratch.latent), slot(vScratch.latentRounded), count: k * outRows)
        try verifyBlockFP8(
            e, vScratch: vScratch, w.outputUp,
            input: slot(vScratch.latentRounded), output: slot(vScratch.attended), batch: k)
    }

    private func encodeCompressorVerifyRow(
        _ e: MTLComputeCommandEncoder,
        vScratch: SingleCBVerifyScratch,
        block: Int,
        row r: Int,
        geometry g: DeepSeekV41AttentionGeometry,
        weights w: DeepSeekV41AttentionWeights,
        table: DeepSeekV41RotaryTable,
        caches: Caches,
        position p: Int
    ) throws {
        let hd = g.headDimension
        let ratio = g.compressionRatio
        guard let norm = w.compressorNorm,
            let keyWeight = w.indexerKey, let keyNorm = w.indexerKeyNorm,
            let rowsStorage = caches.compressed[block], let keysStorage = caches.indexKeys[block]
        else {
            throw DeepSeekV41Error.configuration("block \(block) is a KV source with no compressor")
        }
        let valSlot = slot(vScratch.compressorValues, r * hd * 4)
        let produced: Bool
        if ratio == 1 {
            try rmsNorm(
                e, input: valSlot, inputType: "float", weight: norm,
                output: slot(vScratch.compressorLatent), count: hd, epsilon: g.normEpsilon)
            produced = true
        } else {
            guard let state = caches.compressorState[block],
                let backup = vScratch.compressorBackup[block]
            else {
                throw DeepSeekV41Error.configuration("block \(block)'s compressor has no state")
            }
            produced = (p + 1) % ratio == 0
            try dispatch(
                e, DeepSeekV41NativeChainKernels.compressorName(),
                [
                    .buffer(valSlot.buffer, valSlot.offset),
                    .buffer(vScratch.compressorScores, r * hd * 4),
                    .buffer(state.buffer, 0), .buffer(state.buffer, ratio * hd * 4),
                    .buffer(vScratch.compressorPooled, 0), .uint(UInt32(hd)),
                    .uint(UInt32(ratio)), .uint(UInt32(p % ratio)), .uint(produced ? 1 : 0),
                ], threads: (hd, 1, 1), group: Swift.min(256, hd))
            // Snapshot `compressorState[block]` after row `r` for exact partial rollback.
            let stateFloats = 2 * ratio * hd
            try dispatchVerify(
                e, vScratch.verifyRuntime, DeepSeekV41NativeChainKernels.verifyCopyF32Name,
                [
                    .buffer(state.buffer, 0),
                    .buffer(backup, r * stateFloats * 4),
                    .uint(UInt32(stateFloats)),
                ], threads: (stateFloats, 1, 1), group: Swift.min(256, stateFloats))
            if produced {
                try rmsNorm(
                    e, input: slot(vScratch.compressorPooled), inputType: "bfloat", weight: norm,
                    output: slot(vScratch.compressorLatent), count: hd, epsilon: g.normEpsilon)
            }
        }
        guard produced else { return }
        let latentPosition = p + 1 - ratio
        let id = g.indexHeadDimension
        let keyRow = caches.indexKeyCount[block] ?? 0
        let row = caches.compressedCount[block] ?? 0
        let compressedRowBytes = DeepSeekV41PackedKV.compressedRowBytes(headDimension: hd)
        let indexKeyRowBytes = DeepSeekV41PackedKV.indexKeyRowBytes(indexHeadDimension: id)
        guard (row + 1) * compressedRowBytes <= rowsStorage.length,
            (keyRow + 1) * indexKeyRowBytes <= keysStorage.length
        else {
            throw DeepSeekV41Error.configuration("block \(block)'s compressed rows are full")
        }
        try matvecF32(
            e, input: slot(vScratch.compressorLatent), inputType: "bfloat", weight: keyWeight,
            output: slot(vScratch.indexKeyF32))
        try rmsNorm(
            e, input: slot(vScratch.indexKeyF32), inputType: "float", weight: keyNorm,
            output: slot(vScratch.indexKey), count: id, epsilon: g.normEpsilon)
        try rope(
            e, slot(vScratch.indexKey), vectors: 1, width: id, table: table,
            position: latentPosition)
        try packIndexKeyRow(
            e, input: slot(vScratch.indexKey), output: slot(keysStorage.buffer), row: keyRow,
            indexHeadDimension: id)
        caches.indexKeyCount[block] = keyRow + 1
        try rope(
            e, slot(vScratch.compressorLatent), vectors: 1, width: hd, table: table,
            position: latentPosition)
        try packCompressedRow(
            e, input: slot(vScratch.compressorLatent), output: slot(rowsStorage.buffer), row: row,
            headDimension: hd)
        caches.compressedCount[block] = row + 1
    }

    private func encodeScoreAndSelectVerifyRow(
        _ e: MTLComputeCommandEncoder,
        vScratch: SingleCBVerifyScratch,
        block: Int,
        row r: Int,
        geometry g: DeepSeekV41AttentionGeometry,
        caches: Caches,
        pass: inout VerifyPass,
        compressedLength n: Int
    ) throws {
        guard let owner = pass.publishedKeys, let keys = caches.indexKeys[owner],
            (caches.indexKeyCount[owner] ?? 0) >= n, (n + 1) * 4 <= caches.indexScores.length
        else {
            throw DeepSeekV41Error.configuration(
                "block \(block) needs \(n) index keys and nobody published them")
        }
        let heads = g.indexHeads
        let id = g.indexHeadDimension
        let selectOffset = r * vScratch.selectCapacity * 4
        let rowMask = vScratch.candidateMasks[r]
        let scale =
            Float(1 / Foundation.sqrt(Double(id))) * Float(1 / Foundation.sqrt(Double(heads)))
        try dispatch(
            e, DeepSeekV41NativeChainKernels.indexScoresName(),
            [
                .buffer(vScratch.indexQueriesRounded, r * heads * id * 2),
                .buffer(keys.buffer, 0),
                .buffer(vScratch.indexHeadLogits, r * heads * 4),
                .buffer(caches.indexScores.buffer, 0),
                .uint(UInt32(heads)), .uint(UInt32(id)), .uint(UInt32(n)), .float(scale),
            ], threads: (n, 1, 1), group: 32, threadgroups: true)

        var useMask = false
        if g.isCandidateSource {
            let blockSize = g.candidateBlockSize
            let topKBlocks = g.candidateTopKBlocks
            guard blockSize > 0, topKBlocks > 0, n <= rowMask.length else {
                throw DeepSeekV41Error.configuration(
                    "block \(block) candidate parameters out of range")
            }
            let blockCount = (n + blockSize - 1) / blockSize
            guard blockCount * 4 <= caches.candidateBlockScores.length else {
                throw DeepSeekV41Error.configuration(
                    "block \(block) candidate block scores exceed cache")
            }
            let newestBlock = (n - 1) / blockSize
            try dispatch(
                e, "v41c_candidate_block_scores",
                [
                    .buffer(caches.indexScores.buffer, 0),
                    .buffer(caches.candidateBlockScores.buffer, 0),
                    .uint(UInt32(n)), .uint(UInt32(blockSize)), .uint(UInt32(blockCount)),
                    .uint(UInt32(newestBlock)),
                ], threads: (blockCount, 1, 1), group: Swift.min(256, blockCount))
            if blockCount <= topKBlocks {
                try dispatch(
                    e, "v41c_candidate_mask_from_all",
                    [
                        .buffer(caches.candidateBlockScores.buffer, 0),
                        .buffer(rowMask.buffer, 0),
                        .uint(UInt32(n)), .uint(UInt32(blockSize)),
                    ], threads: (n, 1, 1), group: Swift.min(256, n))
            } else {
                try encodeRadixTopK(
                    e, scores: caches.candidateBlockScores.buffer,
                    mask: rowMask.buffer, useMask: false,
                    count: blockCount, topK: topKBlocks,
                    outIndices: vScratch.selectedIndices, outIndicesOffset: selectOffset)
                try dispatch(
                    e, "v41c_zero_bytes", [.buffer(rowMask.buffer, 0), .uint(UInt32(n))],
                    threads: (n, 1, 1), group: Swift.min(256, n))
                try dispatch(
                    e, "v41c_candidate_mask_scatter",
                    [
                        .buffer(vScratch.selectedIndices, selectOffset),
                        .buffer(caches.candidateBlockScores.buffer, 0),
                        .buffer(rowMask.buffer, 0),
                        .uint(UInt32(topKBlocks)), .uint(UInt32(blockSize)), .uint(UInt32(n)),
                    ], threads: (topKBlocks, 1, 1), group: Swift.min(256, topKBlocks))
            }
            pass.hasCandidateMask[r] = true
            pass.candidateMaskLength[r] = n
        } else if g.usesCandidates {
            guard pass.hasCandidateMask[r], pass.candidateMaskLength[r] == n else {
                throw DeepSeekV41Error.configuration(
                    "block \(block) is after the candidate source and no pool was published")
            }
            useMask = true
        }

        let topK = Swift.min(g.indexTopK, n)
        try encodeRadixTopK(
            e, scores: caches.indexScores.buffer, mask: rowMask.buffer,
            useMask: useMask, count: n, topK: topK,
            outIndices: vScratch.selectedIndices, outIndicesOffset: selectOffset)
        record { $0.gpuIndexSelections += 1 }
    }

    private func exportVerifyState(
        _ state: inout DeepSeekV41GenerationState,
        model: DeepSeekV41Model,
        pass: VerifyPass,
        kept: Int,
        vScratch: SingleCBVerifyScratch
    ) {
        guard let caches else { return }
        let hd = config.attentionHeadDimension
        let windowRowBytes = DeepSeekV41PackedKV.windowRowBytes(headDimension: hd)
        let compressedRowBytes = DeepSeekV41PackedKV.compressedRowBytes(headDimension: hd)
        let indexKeyRowBytes = DeepSeekV41PackedKV.indexKeyRowBytes(
            indexHeadDimension: config.indexHeadDimension)
        var windows = [MLXArray]()
        for block in state.caches.indices {
            let window = caches.windows[block].view(
                [config.slidingWindow, windowRowBytes], dtype: .uint8)
            windows.append(window)
            state.caches[block].packedWindow = window
            if let rows = caches.compressed[block] {
                let count = caches.compressedCount[block] ?? 0
                state.caches[block].compressedRows =
                    count > 0
                    ? DeepSeekV41CompressedRows(
                        rows.view([count, compressedRowBytes], dtype: .uint8)) : nil
                let keyCount = caches.indexKeyCount[block] ?? 0
                state.caches[block].indexKeyRows =
                    keyCount > 0
                    ? DeepSeekV41CompressedRows(
                        caches.indexKeys[block]!.view([keyCount, indexKeyRowBytes], dtype: .uint8))
                    : nil
            }
            if let storage = caches.compressorState[block] {
                let ratio = model.geometries[block].compressionRatio
                let both = storage.view([2, ratio, hd], dtype: .float32)
                state.caches[block].compressorState = DeepSeekV41Compressor.State(
                    values: both[0], scores: both[1])
            }
        }
        caches.exportedWindows = windows
        let lastRow = kept - 1
        let shared = state.shared
        if let source = pass.publishedCompressed {
            shared.publishedCompressed = state.caches[source].compressedRows
        }
        if let owner = pass.publishedKeys {
            shared.publishedIndexKeys = state.caches[owner].indexKeyRows
        }
        if pass.hasSelection[lastRow] {
            let count = pass.selectionCount[lastRow]
            let selPtr = (vScratch.selectedIndices.contents()
                + lastRow * vScratch.selectCapacity * 4)
                .bindMemory(to: Int32.self, capacity: Swift.max(1, count))
            shared.topKIndices = [
                (0..<count).map { config.slidingWindow + Int(selPtr[$0]) }
            ]
        }
        if pass.hasCandidateMask[lastRow] {
            let len = pass.candidateMaskLength[lastRow]
            let maskPtr = vScratch.candidateMasks[lastRow].pointer.bindMemory(
                to: UInt8.self, capacity: Swift.max(1, len))
            shared.candidateMask = [(0..<len).map { maskPtr[$0] != 0 }]
        }
    }
}

import Foundation
import MLX
import MLXBridge
import Metal
import StorageCore

/// Native Metal execution of `Qwen4Model.mtpPass` (`n = 1...4` rows,
/// `headRows == nil`) on ``Qwen4NativePass``'s command queue:
///
/// 1. Fuses `pre_fc_norm_embedding`, `pre_fc_norm_hidden` (one RMSNorm over all
///    `S * D` elements), `fc_embedding`, and `fc_hidden` + broadcast embedding
///    add, writing directly into the MTP layer's input buffer.
/// 2. Reuses ``Qwen4NativeLayer`` for the single `mtp00` QSA + MoE layer,
///    sharing ``Qwen4NativePass``'s `workspace` (and `rowsWorkspace` when
///    `n = 2...4`) so no duplicate decoder workspace is allocated.
/// 3. Reuses ``Qwen4NativeHead`` in zero-logits margin-only mode
///    (`maximumRows: 1, allocatesLogits: false`), binding `w.mixer` and
///    `pinnedHead` zero-copy and fusing `w.mixer` + `lm_head` + top-1/top-2
///    margin directly into the layer's back command buffer (1 CB total for
///    single-row resident, 2 CBs total for single-row held pool).
public final class Qwen4NativeMTP {
    public static let maximumRows = Qwen4NativeMTPKernels.maximumRows
    public static let defaultRows = Qwen4NativeLayerRowsKernels.defaultRows
    public static let fusionCopyAllowanceBytes = 64 << 10

    /// `Q4NMParams` of ``Qwen4NativeMTPKernels``, field for field.
    struct Parameters {
        var D: Int32
        var S: Int32
        var normMode: Int32
        var eps: Float
    }

    private struct BoundMatrix {
        let packed: Qwen4NativeLayer.Ref
        let scales: Qwen4NativeLayer.Ref
        let biases: Qwen4NativeLayer.Ref
        let outFeatures: Int
        let inFeatures: Int
        let bits: Int
        let groupSize: Int
        let fast: Bool
    }

    let kernels: Qwen4NativeLayer.Kernels
    let mtpLayer: Qwen4NativeLayer
    let mtpHead: Qwen4NativeHead
    let resident: Bool
    let attention: Qwen4SparseAttentionGeometry
    public let hidden: Int
    public let streams: Int

    private let library: MTLLibrary
    let pipelineCache: Qwen4NativePipelineCache
    private let fusionBinder: Qwen4NativeLayer.WeightBinder
    private let embeddingNorm: Qwen4NativeLayer.Ref
    private let hiddenNorm: Qwen4NativeLayer.Ref
    private let fcEmbedding: BoundMatrix
    private let fcHidden: BoundMatrix
    private let normMode: Int32
    private let eps: Float

    private let normEmbedPipeline: MTLComputePipelineState
    private let normHiddenPipeline: MTLComputePipelineState
    private let fcHiddenAddPipeline: MTLComputePipelineState
    private var fcEmbedPipelines: [Int: MTLComputePipelineState] = [:]
    private let normEmbedTG: Int
    private let normHiddenTG: Int

    // Reusable fusion staging and intermediate buffers (sized for `rowCapacity`,
    // `defaultRows = 4` initially, grown to `maximumRows = 8` on demand).
    private var rowCapacity: Int
    private var embeddedStaging: MTLBuffer
    private var streamsStaging: MTLBuffer
    private var normedEmbed: MTLBuffer
    private var projEmbed: MTLBuffer
    private var normedHidden: MTLBuffer
    private var fusionBufferBytes: Int

    // Only created when standalone (no shared `rowsWorkspace` provider).
    private var ownRowsWorkspace: Qwen4NativeLayer.RowsWorkspace?
    private var registeredResidencyBuffers: [MTLBuffer] = []
    private var registeredRowsBuffers: [MTLBuffer] = []

    // 1-layer GPU slot-resolve hit-chain state (shared with `Qwen4NativePass`
    // in production so zero extra buffers are allocated; allocated lazily only
    // for standalone held-pool tests without a parent `Qwen4NativePass`).
    private let sharedHitChain: Qwen4NativeHitChain?
    private var ownHitChain: Qwen4NativeHitChain?
    private weak var attachedSlotTablePool: Qwen4ExpertSlabPool?
    private var boundSlabGeneration: UInt64 = 0

    /// Observability counters (unit tests & diagnostics).
    private(set) var lastRunCommandBufferCount = 0
    private(set) var hitChainHits = 0
    private(set) var hitChainMisses = 0

    /// Tests only: forces multi-run expert-major execution on `n = 2...4` even
    /// when experts are resident or the held pool is wide enough for the union.
    var expertRunWidthForTesting: Int?

    /// Bytes of fusion staging and intermediate buffers for `hidden`, `streams`
    /// and `maximumRows`.
    static func fusionWorkspaceBytes(
        hidden: Int, streams: Int, maximumRows: Int = defaultRows, activationBytes: Int = 2
    ) -> Int {
        func b(_ bytes: Int) -> Int { Swift.max(16, bytes) }
        let n = maximumRows
        let e = activationBytes
        return b(n * hidden * e)            // embeddedStaging
            + b(n * streams * hidden * e)   // streamsStaging
            + b(n * hidden * e)             // normedEmbed
            + b(n * hidden * e)             // projEmbed
            + b(n * streams * hidden * e)   // normedHidden
    }

    /// Fusion workspace bytes plus sub-page copy allowance for fusion weights.
    public static func fusionBudgetBytes(
        hidden: Int, streams: Int, maximumRows: Int = defaultRows, activationBytes: Int = 2
    ) -> Int {
        fusionWorkspaceBytes(
            hidden: hidden, streams: streams, maximumRows: maximumRows,
            activationBytes: activationBytes) + fusionCopyAllowanceBytes
    }

    /// Total bytes allocated by this native MTP runner beside shared
    /// `nativePass` workspaces and bound resident weights.
    public var allocatedBytes: Int {
        mtpLayer.activationBytes
            + (mtpLayer.rows?.buffer.length ?? 0)
            + (ownRowsWorkspace?.bytes ?? 0)
            + (ownHitChain?.allocatedBytes ?? 0)
            + fusionBufferBytes
            + fusionBinder.copiedBytes
            + mtpHead.allocatedBytes
    }

    /// Total weight bytes copied (sub-page norm vectors only on real shapes).
    public var copiedWeightBytes: Int {
        mtpLayer.copiedWeightBytes + fusionBinder.copiedBytes + mtpHead.copiedWeightBytes
    }

    /// Bytes copied specifically for `pinnedHead` (always 0 on page-aligned weights).
    public var headCopiedWeightBytes: Int { mtpHead.headCopiedWeightBytes }

    /// Whether `weights` and `head` satisfy the fusion and head constraints of
    /// ``Qwen4NativeMTP``. (``Qwen4NativeLayer`` validates the QSA + MoE layer.)
    public static func supports(weights: Qwen4MTPHeadWeights, head: AffineWeights) -> Bool {
        guard case .sparseAttention = weights.layer.mixer, weights.layer.ple == nil else {
            return false
        }
        let S = weights.layer.attentionMixer.streams
        let D = weights.layer.attentionMixer.hidden
        guard S >= 1, S <= 8, D > 0 else { return false }
        guard weights.embeddingNorm.dtype == .bfloat16,
            weights.embeddingNorm.ndim == 1, weights.embeddingNorm.dim(0) == D,
            weights.hiddenNorm.dtype == .bfloat16,
            weights.hiddenNorm.ndim == 1, weights.hiddenNorm.dim(0) == S * D
        else { return false }
        for matrix in [weights.fcEmbedding, weights.fcHidden] {
            guard matrix.experts == nil,
                matrix.inFeatures == D, matrix.outFeatures == D,
                [3, 4, 5, 6, 8].contains(matrix.bits),
                [32, 64, 128].contains(matrix.groupSize),
                matrix.inFeatures % matrix.groupSize == 0,
                (matrix.inFeatures * matrix.bits) % 32 == 0,
                matrix.scales.dtype == .bfloat16,
                matrix.biases.dtype == .bfloat16
            else { return false }
        }
        return Qwen4NativeHead.supports(finalMixer: weights.mixer, head: head)
            && head.outFeatures >= 2
    }

    init(
        weights: Qwen4MTPHeadWeights,
        experts: Qwen4MoE.ExpertStacks,
        resident: Bool,
        head: AffineWeights,
        geometry: Qwen4GatedDeltaNet.Geometry,
        attention: Qwen4SparseAttentionGeometry,
        topK: Int,
        behaviour: Qwen4ArtifactBehaviour,
        eps: Float,
        kernels: Qwen4NativeLayer.Kernels,
        workspace sharedWorkspace: Qwen4NativeLayer.Workspace? = nil,
        hitChain sharedHitChain: Qwen4NativeHitChain? = nil
    ) throws {
        guard Self.supports(weights: weights, head: head) else {
            throw Qwen4Error.unsupportedArchitecture(
                "native MTP: unsupported weights or head shape/quantization")
        }
        let device = kernels.device
        let compileOptions = MTLCompileOptions()
        if kernels.activationBytes == 4 {
            compileOptions.preprocessorMacros = ["Q4N_F32": NSNumber(value: 1)]
        }
        compileOptions.languageVersion = .version3_1
        if #available(macOS 15.0, iOS 18.0, *) {
            compileOptions.mathMode = .safe
            compileOptions.mathFloatingPointFunctions = .precise
        } else {
            compileOptions.fastMathEnabled = false
        }
        let signature = "f32=\(kernels.activationBytes == 4 ? 1 : 0)|v=3.1|math=safe-precise|rowsMax=\(Self.maximumRows)|qbits=356m2"
        let pipelineCache = Qwen4NativePipelineCache(
            device: device, label: "qwen4-mtp", source: Qwen4NativeMTPKernels.source,
            compileSignature: signature, cacheDirectory: kernels.pipelineCacheDirectory)
        let library: MTLLibrary
        do {
            library = try device.makeLibrary(
                source: Qwen4NativeMTPKernels.source, options: compileOptions)
        } catch {
            throw Qwen4Error.unsupportedArchitecture(
                "native MTP: fusion kernels failed to compile: \(error)")
        }

        let mtpLayer = try Qwen4NativeLayer(
            weights: weights.layer, experts: experts, geometry: geometry, attention: attention,
            topK: topK, behaviour: behaviour, eps: eps, kernels: kernels,
            workspace: sharedWorkspace, registerInResidency: false)
        let mtpHead = try Qwen4NativeHead(
            finalMixer: weights.mixer, head: head, convention: behaviour.normConvention,
            eps: eps, kernels: kernels, maximumRows: 1, allocatesLogits: false,
            registerInResidency: false)

        let fusionBinder = Qwen4NativeLayer.WeightBinder(
            device: device, bufferOptions: kernels.sharedBufferOptions)
        func bindMatrix(_ w: AffineWeights, _ name: String) throws -> BoundMatrix {
            let packed = try fusionBinder.bind(w.packed, "\(name) packed")
            let scales = try fusionBinder.bind(w.scales, "\(name) scales")
            let biases = try fusionBinder.bind(w.biases, "\(name) biases")
            let fast = w.outFeatures % 8 == 0 && w.inFeatures % 512 == 0
            return BoundMatrix(
                packed: packed, scales: scales, biases: biases,
                outFeatures: w.outFeatures, inFeatures: w.inFeatures,
                bits: w.bits, groupSize: w.groupSize, fast: fast)
        }

        let embeddingNorm = try fusionBinder.bind(weights.embeddingNorm, "pre_fc_norm_embedding")
        let hiddenNorm = try fusionBinder.bind(weights.hiddenNorm, "pre_fc_norm_hidden")
        let fcEmbedding = try bindMatrix(weights.fcEmbedding, "fc_embedding")
        let fcHidden = try bindMatrix(weights.fcHidden, "fc_hidden")

        guard let normEmbedFn = library.makeFunction(name: "q4nm_norm_embed"),
            let normHiddenFn = library.makeFunction(name: "q4nm_norm_hidden")
        else {
            throw Qwen4Error.unsupportedArchitecture("native MTP: missing norm Metal functions")
        }
        let normEmbedPipeline = try pipelineCache.makeComputePipelineState(function: normEmbedFn)
        let normHiddenPipeline = try pipelineCache.makeComputePipelineState(function: normHiddenFn)

        func makeMatrixPipeline(
            _ name: String, matrix: BoundMatrix, rows: Int
        ) throws -> MTLComputePipelineState {
            let values = MTLFunctionConstantValues()
            var vBits = Int32(matrix.bits)
            var vGS = Int32(matrix.groupSize)
            var vRows = Int32(rows)
            var vFast = matrix.fast
            values.setConstantValue(&vBits, type: .int, index: 0)
            values.setConstantValue(&vGS, type: .int, index: 1)
            values.setConstantValue(&vRows, type: .int, index: 2)
            values.setConstantValue(&vFast, type: .bool, index: 3)
            let fn = try library.makeFunction(name: name, constantValues: values)
            let pipeline = try pipelineCache.makeComputePipelineState(function: fn)
            guard pipeline.maxTotalThreadsPerThreadgroup >= 64 else {
                throw Qwen4Error.unsupportedArchitecture(
                    "native MTP: \(name) takes \(pipeline.maxTotalThreadsPerThreadgroup) threads, fewer than 64")
            }
            return pipeline
        }

        let fcHiddenAddPipeline = try makeMatrixPipeline(
            "q4nm_fc_hidden_add", matrix: fcHidden, rows: 1)
        let initRows = Self.defaultRows
        var fcEmbedPipelines = [Int: MTLComputePipelineState]()
        for rows in 1...initRows {
            fcEmbedPipelines[rows] = try makeMatrixPipeline(
                "q4nm_fc_embed", matrix: fcEmbedding, rows: rows)
        }
        pipelineCache.flush()

        let D = mtpLayer.shape.hidden
        let S = mtpLayer.shape.streams
        let e = kernels.activationBytes

        func chooseNormTG(_ width: Int, maxTG: Int) -> Int {
            let requested = width <= 256 ? 32 : (width <= 1024 ? 128 : 256)
            return Swift.max(32, Swift.min(requested, (maxTG / 32) * 32))
        }
        let normEmbedTG = chooseNormTG(D, maxTG: normEmbedPipeline.maxTotalThreadsPerThreadgroup)
        let normHiddenTG = chooseNormTG(S * D, maxTG: normHiddenPipeline.maxTotalThreadsPerThreadgroup)

        var bufTotal = 0
        let sharedOptions = kernels.sharedBufferOptions
        let privateOptions = kernels.privateBufferOptions
        func makeBuf(_ bytes: Int, options: MTLResourceOptions = sharedOptions) throws -> MTLBuffer {
            guard let buf = device.makeBuffer(length: Swift.max(16, bytes), options: options) else {
                throw Qwen4Error.unsupportedArchitecture("native MTP: no buffer of \(bytes) B")
            }
            bufTotal += buf.length
            return buf
        }

        self.kernels = kernels
        self.mtpLayer = mtpLayer
        self.mtpHead = mtpHead
        self.resident = resident
        self.attention = attention
        self.hidden = D
        self.streams = S
        self.library = library
        self.pipelineCache = pipelineCache
        self.fusionBinder = fusionBinder
        self.embeddingNorm = embeddingNorm
        self.hiddenNorm = hiddenNorm
        self.fcEmbedding = fcEmbedding
        self.fcHidden = fcHidden
        self.normMode = behaviour.normConvention == .offsetOne ? 0 : 2
        self.eps = eps
        self.normEmbedPipeline = normEmbedPipeline
        self.normHiddenPipeline = normHiddenPipeline
        self.fcHiddenAddPipeline = fcHiddenAddPipeline
        self.fcEmbedPipelines = fcEmbedPipelines
        self.normEmbedTG = normEmbedTG
        self.normHiddenTG = normHiddenTG
        self.rowCapacity = initRows
        self.sharedHitChain = sharedHitChain

        self.embeddedStaging = try makeBuf(initRows * D * e)
        self.streamsStaging = try makeBuf(initRows * S * D * e)
        self.normedEmbed = try makeBuf(initRows * D * e, options: privateOptions)
        self.projEmbed = try makeBuf(initRows * D * e, options: privateOptions)
        self.normedHidden = try makeBuf(initRows * S * D * e, options: privateOptions)
        self.fusionBufferBytes = bufTotal
        let expectedFusion = Self.fusionWorkspaceBytes(
            hidden: D, streams: S, maximumRows: initRows, activationBytes: e)
        guard bufTotal == expectedFusion else {
            throw Qwen4Error.unsupportedArchitecture(
                "native MTP: fusion buffers made \(bufTotal) B; fusionWorkspaceBytes prices \(expectedFusion) B")
        }
        if let residency = kernels.residency {
            var buffers = mtpLayer.permanentBuffers
            buffers += mtpHead.residencyBuffers
            buffers += fusionBinder.buffers
            buffers += [embeddedStaging, streamsStaging, normedEmbed, projEmbed, normedHidden]
            registeredResidencyBuffers = buffers
            residency.add(buffers, commit: true)
        }
    }

    deinit {
        if let ownHitChain,
            attachedSlotTablePool?.attachedGPUSlotTable === ownHitChain.slotTableBuffer
        {
            attachedSlotTablePool?.detachGPUSlotTable()
        }
        if let residency = kernels.residency {
            var toRemove = registeredResidencyBuffers + registeredRowsBuffers
            if let ownHitChain { toRemove += ownHitChain.allBuffers }
            if !toRemove.isEmpty {
                residency.remove(toRemove, commit: true)
            }
        }
    }

    // MARK: - 1-layer GPU hit-chain helpers

    /// Resolves the shared `Qwen4NativeHitChain` (or lazily allocates a
    /// standalone one for tests without a parent `Qwen4NativePass`), binds
    /// `mtp00`'s live slab stacks when needed, and ensures `pool`'s GPU slot
    /// table is attached to `hitChain.slotTableBuffer`.
    private func prepareHitChain(
        for pool: Qwen4ExpertSlabPool, layerIndex: Int
    ) throws -> Qwen4NativeHitChain {
        let expertCount = mtpLayer.shape.experts
        let hc: Qwen4NativeHitChain
        if let shared = sharedHitChain,
            layerIndex < shared.layerCount,
            shared.expertCount == expertCount
        {
            hc = shared
        } else if let own = ownHitChain,
            layerIndex < own.layerCount,
            own.expertCount == expertCount
        {
            hc = own
        } else {
            let made = try Qwen4NativeHitChain(
                device: kernels.device,
                layerCount: Swift.max(1, layerIndex + 1),
                expertCount: expertCount,
                bufferOptions: kernels.sharedBufferOptions)
            if let old = ownHitChain {
                if attachedSlotTablePool?.attachedGPUSlotTable === old.slotTableBuffer {
                    attachedSlotTablePool?.detachGPUSlotTable()
                }
                kernels.residency?.replace(removing: old.allBuffers, adding: made.allBuffers, commit: true)
            } else {
                kernels.residency?.add(made.allBuffers, commit: true)
            }
            ownHitChain = made
            hc = made
        }

        // Ensure `slabs[layerIndex]` is allocated and bound before attaching
        // the GPU slot table or pinning the GPU batch.
        let gen = pool.slabGeneration
        if attachedSlotTablePool !== pool || boundSlabGeneration != gen || mtpLayer.boundExpertsKey == nil {
            try mtpLayer.bindExperts(try pool.slabStacks(layer: layerIndex))
            boundSlabGeneration = gen
        }
        if pool.attachedGPUSlotTable !== hc.slotTableBuffer {
            if ownHitChain === hc,
                attachedSlotTablePool !== pool,
                attachedSlotTablePool?.attachedGPUSlotTable === hc.slotTableBuffer
            {
                attachedSlotTablePool?.detachGPUSlotTable()
            }
            try pool.attachGPUSlotTable(
                hc.slotTableBuffer, layerCount: hc.layerCount, expertCount: hc.expertCount)
        }
        attachedSlotTablePool = pool
        return hc
    }

    /// Encodes `q4n_resolve_expert_slots` (single-row) or
    /// `q4n_resolve_expert_slots_rows` (multi-row) for `mtpLayer`.
    private func encodeResolveSlots(
        _ encoder: MTLComputeCommandEncoder,
        hitChain: Qwen4NativeHitChain,
        layerIndex: Int,
        multiRow: Bool
    ) {
        let idsRef: Qwen4NativeLayer.Ref
        let outRef: Qwen4NativeLayer.Ref
        let pipelineName: String
        if multiRow {
            let r = mtpLayer.rows!
            idsRef = r.ref(r.layout.ids)
            outRef = r.ref(r.layout.entries)
            pipelineName = "q4n_resolve_expert_slots_rows"
        } else {
            idsRef = mtpLayer.ids
            outRef = mtpLayer.slots
            pipelineName = "q4n_resolve_expert_slots"
        }
        encoder.setComputePipelineState(mtpLayer.pipelines[pipelineName]!)
        encoder.setBuffer(idsRef.buffer, offset: idsRef.offset, index: 0)
        encoder.setBuffer(hitChain.slotTableBuffer, offset: 0, index: 1)
        encoder.setBuffer(outRef.buffer, offset: outRef.offset, index: 2)
        encoder.setBuffer(hitChain.controlBuffer, offset: 0, index: 3)
        encoder.setBuffer(hitChain.controlBuffer, offset: hitChain.templateArgsOffset, index: 4)
        encoder.setBuffer(hitChain.controlBuffer, offset: hitChain.activeArgsOffset, index: 5)
        encoder.setBuffer(
            hitChain.controlBuffer, offset: hitChain.resolveParamsOffset(layer: layerIndex), index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    // MARK: - Input fusion

    /// Encodes `pre_fc_norm_embedding`, `pre_fc_norm_hidden`, `fc_embedding`,
    /// and `fc_hidden` + broadcast embedding add for `rows` (`1...4`), writing
    /// directly into `output` (`mtpLayer.hiddenIn` or `mtpLayer.rows!.hiddenIn`).
    func encodeFusion(
        into encoder: MTLComputeCommandEncoder,
        embedded embeddedRef: Qwen4NativeLayer.Ref,
        streams streamsRef: Qwen4NativeLayer.Ref,
        rows n: Int,
        output hiddenOutRef: Qwen4NativeLayer.Ref
    ) {
        var params = Parameters(D: Int32(hidden), S: Int32(streams), normMode: normMode, eps: eps)

        // 0. pre_fc_norm_embedding: [n, D], groupSize = D.
        encoder.setComputePipelineState(normEmbedPipeline)
        encoder.setBuffer(embeddedRef.buffer, offset: embeddedRef.offset, index: 0)
        encoder.setBuffer(embeddingNorm.buffer, offset: embeddingNorm.offset, index: 1)
        encoder.setBuffer(normedEmbed, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: n, depth: 1),
            threadsPerThreadgroup: MTLSize(width: normEmbedTG, height: 1, depth: 1))

        // 1. pre_fc_norm_hidden: [n, S * D], single RMSNorm over all S * D elements.
        // Independent of `q4nm_norm_embed` (disjoint inputs and outputs), so both
        // norms overlap concurrently in a concurrent encoder.
        encoder.setComputePipelineState(normHiddenPipeline)
        encoder.setBuffer(streamsRef.buffer, offset: streamsRef.offset, index: 0)
        encoder.setBuffer(hiddenNorm.buffer, offset: hiddenNorm.offset, index: 1)
        encoder.setBuffer(normedHidden, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: n, depth: 1),
            threadsPerThreadgroup: MTLSize(width: normHiddenTG, height: 1, depth: 1))

        // 2. fc_embedding: [n, D] -> [n, D].
        kernels.barrier(encoder)
        encoder.setComputePipelineState(fcEmbedPipelines[n]!)
        encoder.setBuffer(normedEmbed, offset: 0, index: 0)
        encoder.setBuffer(fcEmbedding.packed.buffer, offset: fcEmbedding.packed.offset, index: 1)
        encoder.setBuffer(fcEmbedding.scales.buffer, offset: fcEmbedding.scales.offset, index: 2)
        encoder.setBuffer(fcEmbedding.biases.buffer, offset: fcEmbedding.biases.offset, index: 3)
        encoder.setBuffer(projEmbed, offset: 0, index: 4)
        encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: (hidden + 7) / 8, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        // 3. fc_hidden + broadcast add -> hiddenOutRef ([n, S * D]).
        kernels.barrier(encoder)
        encoder.setComputePipelineState(fcHiddenAddPipeline)
        encoder.setBuffer(normedHidden, offset: 0, index: 0)
        encoder.setBuffer(projEmbed, offset: 0, index: 1)
        encoder.setBuffer(fcHidden.packed.buffer, offset: fcHidden.packed.offset, index: 2)
        encoder.setBuffer(fcHidden.scales.buffer, offset: fcHidden.scales.offset, index: 3)
        encoder.setBuffer(fcHidden.biases.buffer, offset: fcHidden.biases.offset, index: 4)
        encoder.setBuffer(hiddenOutRef.buffer, offset: hiddenOutRef.offset, index: 5)
        encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: (hidden + 7) / 8, height: n, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }

    /// Grows fusion buffers and compiles `fcEmbedPipelines` up to `Self.maximumRows`
    /// when `rows > rowCapacity` (`5...8`), leaving `<= 4`-row runs at zero extra memory.
    private func ensureRowCapacity(_ rows: Int) throws {
        guard rows > rowCapacity else { return }
        guard rows <= Self.maximumRows else {
            throw Qwen4Error.operatorInput("native MTP: \(rows) rows outside 1...\(Self.maximumRows)")
        }
        let target = Self.maximumRows
        for r in (rowCapacity + 1)...target where fcEmbedPipelines[r] == nil {
            let values = MTLFunctionConstantValues()
            var vBits = Int32(fcEmbedding.bits)
            var vGS = Int32(fcEmbedding.groupSize)
            var vRows = Int32(r)
            var vFast = fcEmbedding.fast
            values.setConstantValue(&vBits, type: .int, index: 0)
            values.setConstantValue(&vGS, type: .int, index: 1)
            values.setConstantValue(&vRows, type: .int, index: 2)
            values.setConstantValue(&vFast, type: .bool, index: 3)
            let fn = try library.makeFunction(name: "q4nm_fc_embed", constantValues: values)
            let pipeline = try pipelineCache.makeComputePipelineState(function: fn)
            guard pipeline.maxTotalThreadsPerThreadgroup >= 64 else {
                throw Qwen4Error.unsupportedArchitecture(
                    "native MTP: q4nm_fc_embed takes \(pipeline.maxTotalThreadsPerThreadgroup) threads, fewer than 64")
            }
            fcEmbedPipelines[r] = pipeline
        }
        pipelineCache.flush()

        let e = kernels.activationBytes
        let sharedOptions = kernels.sharedBufferOptions
        let privateOptions = kernels.privateBufferOptions
        var bufTotal = 0
        func makeBuf(_ bytes: Int, options: MTLResourceOptions = sharedOptions) throws -> MTLBuffer {
            guard let buf = kernels.device.makeBuffer(length: Swift.max(16, bytes), options: options) else {
                throw Qwen4Error.unsupportedArchitecture("native MTP: no buffer of \(bytes) B")
            }
            bufTotal += buf.length
            return buf
        }
        let newEmbeddedStaging = try makeBuf(target * hidden * e)
        let newStreamsStaging = try makeBuf(target * streams * hidden * e)
        let newNormedEmbed = try makeBuf(target * hidden * e, options: privateOptions)
        let newProjEmbed = try makeBuf(target * hidden * e, options: privateOptions)
        let newNormedHidden = try makeBuf(target * streams * hidden * e, options: privateOptions)
        let oldBuffers = [embeddedStaging, streamsStaging, normedEmbed, projEmbed, normedHidden]
        let newBuffers = [newEmbeddedStaging, newStreamsStaging, newNormedEmbed, newProjEmbed, newNormedHidden]
        if !registeredResidencyBuffers.isEmpty {
            kernels.residency?.replace(removing: oldBuffers, adding: newBuffers, commit: true)
            registeredResidencyBuffers.removeAll { buf in oldBuffers.contains { $0 === buf } }
            registeredResidencyBuffers += newBuffers
        }
        embeddedStaging = newEmbeddedStaging
        streamsStaging = newStreamsStaging
        normedEmbed = newNormedEmbed
        projEmbed = newProjEmbed
        normedHidden = newNormedHidden
        fusionBufferBytes = bufTotal
        rowCapacity = target
    }

    /// Runs the input fusion stage alone, returning `[n, S * D]` (for unit tests).
    func runFusion(embedded: MLXArray, streams: MLXArray) throws -> MLXArray {
        try autoreleasepool {
            let n = embedded.dim(0)
            guard embedded.ndim == 2, n >= 1, n <= Self.maximumRows, embedded.dim(1) == hidden,
                streams.ndim == 2, streams.dim(0) == n, streams.dim(1) == self.streams * hidden
            else {
                throw Qwen4Error.operatorInput(
                    "native MTP fusion: embedded \(embedded.shape), streams \(streams.shape)")
            }
            try ensureRowCapacity(n)
            let e = kernels.activationBytes
            let dtype = kernels.activationDType
            let typedEmbed = embedded.dtype == dtype ? embedded : embedded.asType(dtype)
            let typedStreams = streams.dtype == dtype ? streams : streams.asType(dtype)
            Qwen4NativeLayer.copy(typedEmbed, into: Qwen4NativeLayer.Ref(embeddedStaging))
            let streamsRef: Qwen4NativeLayer.Ref
            if let bound = Qwen4NativeLayer.boundInPlace(
                typedStreams, device: kernels.device, options: kernels.sharedBufferOptions)
            {
                streamsRef = bound
            } else {
                Qwen4NativeLayer.copy(typedStreams, into: Qwen4NativeLayer.Ref(streamsStaging))
                streamsRef = Qwen4NativeLayer.Ref(streamsStaging)
            }
            guard let outBuf = kernels.device.makeBuffer(
                length: Swift.max(16, n * self.streams * hidden * e), options: kernels.sharedBufferOptions)
            else {
                throw Qwen4Error.operatorInput("native MTP fusion: no output buffer")
            }
            kernels.refreshResidencyIfIdle()
            try withExtendedLifetime((self, typedStreams, streamsRef, outBuf)) {
                _ = try Qwen4NativeLayer.run(on: kernels) { commandBuffer in
                    guard let encoder = kernels.makeComputeEncoder(on: commandBuffer) else {
                        throw Qwen4Error.operatorInput("native MTP fusion: no compute encoder")
                    }
                    encodeFusion(
                        into: encoder, embedded: Qwen4NativeLayer.Ref(embeddedStaging),
                        streams: streamsRef, rows: n, output: Qwen4NativeLayer.Ref(outBuf))
                    encoder.endEncoding()
                }
            }
            return Qwen4NativeLayer.array(outBuf, [n, self.streams * hidden], dtype)
        }
    }

    // MARK: - Full pass

    /// Executes one native MTP pass for `1...4` rows: input fusion, `mtp00`
    /// QSA + MoE layer, sparse-attention cache commit, and (when `drafts` is
    /// true) `w.mixer` + zero-logits pinned `lm_head` + top-1/top-2 margin on
    /// the last row `n - 1`.
    ///
    /// Returned `streams` is always a fresh `MLXArray` copy (never aliased
    /// with `nativePass`'s shared workspaces).
    func run(
        embedded: MLXArray? = nil,
        stagedEmbedding: (embedding: Qwen4NativeEmbedding, staged: Qwen4NativeEmbedding.Staged)? = nil,
        streams inputStreams: MLXArray,
        cache: inout Qwen4SparseAttentionCache,
        experts: Qwen4NativeHeldExperts?,
        heldWidth: Int?,
        unit: String,
        drafts: Bool,
        draftTokenIDs: [UInt32]? = nil,
        draftTokenVersion: UInt64 = 0,
        rowsWorkspace: (() throws -> Qwen4NativeLayer.RowsWorkspace)? = nil
    ) throws -> (streams: MLXArray, draft: (id: Int, margin: Float)?) {
        let n: Int
        if let embedded {
            n = embedded.dim(0)
            guard embedded.ndim == 2, n >= 1, n <= Self.maximumRows, embedded.dim(1) == hidden else {
                throw Qwen4Error.operatorInput(
                    "native MTP: embedded \(embedded.shape), streams \(inputStreams.shape)")
            }
        } else if let stagedEmbedding {
            n = Int(stagedEmbedding.staged.params.rows)
            guard n >= 1, n <= Self.maximumRows, Int(stagedEmbedding.staged.params.values) == hidden else {
                throw Qwen4Error.operatorInput(
                    "native MTP: staged embedding \(n)x\(stagedEmbedding.staged.params.values)")
            }
        } else {
            throw Qwen4Error.operatorInput("native MTP: missing embedded input or staged embedding")
        }
        guard inputStreams.ndim == 2, inputStreams.dim(0) == n,
            inputStreams.dim(1) == streams * hidden
        else {
            throw Qwen4Error.operatorInput(
                "native MTP: streams \(inputStreams.shape) for \(n) rows")
        }
        return try Qwen4NativeQoS.withUserInteractive {
            try autoreleasepool {
                try ensureRowCapacity(n)

            let dtype = kernels.activationDType
            let typedStreams = inputStreams.dtype == dtype ? inputStreams : inputStreams.asType(dtype)

            let embedRef = Qwen4NativeLayer.Ref(embeddedStaging)
            let embedEncode: ((MTLComputeCommandEncoder) -> Void)?
            if let stagedEmbedding {
                embedEncode = { encoder in
                    stagedEmbedding.embedding.encode(
                        into: encoder, staged: stagedEmbedding.staged, output: embedRef)
                }
            } else {
                let typedEmbed = embedded!.dtype == dtype ? embedded! : embedded!.asType(dtype)
                Qwen4NativeLayer.copy(typedEmbed, into: embedRef)
                embedEncode = nil
            }
            let streamsRef: Qwen4NativeLayer.Ref
            if let bound = Qwen4NativeLayer.boundInPlace(
                typedStreams, device: kernels.device, options: kernels.sharedBufferOptions)
            {
                streamsRef = bound
            } else {
                Qwen4NativeLayer.copy(typedStreams, into: Qwen4NativeLayer.Ref(streamsStaging))
                streamsRef = Qwen4NativeLayer.Ref(streamsStaging)
            }

            kernels.refreshResidencyIfIdle()
            return try withExtendedLifetime((self, typedStreams, streamsRef)) {
                if n == 1 {
                    return try runOneRow(
                        embedded: embedRef, embedEncode: embedEncode, streams: streamsRef, cache: &cache,
                        experts: experts, unit: unit, drafts: drafts,
                        draftTokenIDs: draftTokenIDs, draftTokenVersion: draftTokenVersion)
                } else {
                    return try runMultiRow(
                        embedded: embedRef, embedEncode: embedEncode, streams: streamsRef, rows: n,
                        cache: &cache, experts: experts, heldWidth: heldWidth, unit: unit,
                        drafts: drafts, draftTokenIDs: draftTokenIDs,
                        draftTokenVersion: draftTokenVersion, rowsWorkspace: rowsWorkspace)
                }
            }
            }
        }
    }

    private func runOneRow(
        embedded embedRef: Qwen4NativeLayer.Ref,
        embedEncode: ((MTLComputeCommandEncoder) -> Void)?,
        streams streamsRef: Qwen4NativeLayer.Ref,
        cache: inout Qwen4SparseAttentionCache,
        experts: Qwen4NativeHeldExperts?,
        unit: String,
        drafts: Bool,
        draftTokenIDs: [UInt32]?,
        draftTokenVersion: UInt64
    ) throws -> (streams: MLXArray, draft: (id: Int, margin: Float)?) {
        defer {
            mtpLayer.clearBoundCache()
            kernels.pruneDeadKVWrappers()
        }
        mtpLayer.hiddenIn = Qwen4NativeLayer.Ref(mtpLayer.workspace.hidden[0])
        mtpLayer.hiddenOut = mtpLayer.workspace.hidden[1]
        try mtpLayer.setCache(cache)
        try mtpLayer.checkReady()

        if resident {
            try mtpLayer.bindExperts(nil)
            guard let commandBuffer = kernels.makeCommandBuffer(),
                let encoder = kernels.makeComputeEncoder(on: commandBuffer)
            else {
                throw Qwen4Error.operatorInput("native MTP: no command buffer or compute encoder")
            }
            var ended = false
            defer { if !ended { encoder.endEncoding() } }
            if let embedEncode {
                embedEncode(encoder)
                kernels.barrier(encoder)
            }
            encodeFusion(
                into: encoder, embedded: embedRef, streams: streamsRef, rows: 1,
                output: mtpLayer.hiddenIn)
            kernels.barrier(encoder)
            mtpLayer.encode(encoder, only: nil, part: .whole)
            if drafts {
                kernels.barrier(encoder)
                try mtpHead.encodeMargin(
                    into: encoder, streams: Qwen4NativeLayer.Ref(mtpLayer.hiddenOut),
                    draftTokenIDs: draftTokenIDs, draftTokenVersion: draftTokenVersion)
            }
            ended = true
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error {
                throw Qwen4Error.operatorInput("native MTP: command buffer failed: \(error)")
            }

            let draftResult = drafts ? try mtpHead.readMarginResult() : nil
            lastRunCommandBufferCount = 1
            var nextCache = cache
            mtpLayer.commitAppended(to: &nextCache)
            eval(nextCache.arrays)
            cache = nextCache
            return (mtpLayer.outputHidden, draftResult)
        }

        // Held expert pool: when backed by a real slab pool, fuse fusion + front
        // + GPU slot resolve + gated (back + optional margin head) into ONE
        // command buffer on all-hit; on any miss, release the batch pin without
        // mutating SLRU state and run CB 2 (back + optional margin head) after
        // acquiring the missed experts via `operand`.
        guard let experts else {
            throw Qwen4Error.operatorInput("native MTP: held experts store missing")
        }
        var ranFront = false
        if let heldPool = experts.heldSlabPool,
            heldPool.width <= Int(Int16.max),
            mtpLayer.shape.topK <= 8,
            let mtpLayerIdx = heldPool.layerIndex(forUnit: unit)
        {
            let hc = try prepareHitChain(for: heldPool, layerIndex: mtpLayerIdx)
            if let batchPin = heldPool.beginGPUBatch(layers: mtpLayerIdx..<(mtpLayerIdx + 1)) {
                var activePin: ExpertSlabPool.GPUBatchPin? = batchPin
                defer { activePin?.releaseWithoutHits() }

                guard let cb1 = kernels.makeCommandBuffer(),
                    let enc1 = kernels.makeComputeEncoder(on: cb1)
                else {
                    throw Qwen4Error.operatorInput("native MTP: no command buffer or compute encoder")
                }
                var enc1Ended = false
                defer { if !enc1Ended { enc1.endEncoding() } }
                hc.resetControl()
                var gate = hc.makeGate()
                if let embedEncode {
                    embedEncode(enc1)
                    kernels.barrier(enc1)
                }
                encodeFusion(
                    into: enc1, embedded: embedRef, streams: streamsRef, rows: 1,
                    output: mtpLayer.hiddenIn)
                kernels.barrier(enc1)
                mtpLayer.encode(enc1, only: nil, part: .front)
                kernels.barrier(enc1)
                encodeResolveSlots(enc1, hitChain: hc, layerIndex: mtpLayerIdx, multiRow: false)
                enc1.memoryBarrier(scope: .buffers)
                let enableStart = gate.count
                mtpLayer.encode(enc1, only: nil, part: .back, gate: &gate)
                if drafts {
                    kernels.barrier(enc1)
                    try mtpHead.encodeMargin(
                        into: enc1, streams: Qwen4NativeLayer.Ref(mtpLayer.hiddenOut),
                        draftTokenIDs: draftTokenIDs, draftTokenVersion: draftTokenVersion,
                        gate: &gate)
                }
                hc.writeResolveParams(
                    Qwen4NativeHitChain.ResolveParams(
                        layerIndex: Int32(mtpLayerIdx),
                        expertStride: Int32(mtpLayer.shape.experts),
                        rows: 1,
                        topK: Int32(mtpLayer.shape.topK),
                        enableStart: Int32(enableStart),
                        enableCount: Int32(gate.count - enableStart)),
                    layer: mtpLayerIdx)
                hc.zeroActiveArgs(count: gate.count)
                enc1Ended = true
                enc1.endEncoding()
                cb1.commit()
                cb1.waitUntilCompleted()
                if let error = cb1.error {
                    throw Qwen4Error.operatorInput("native MTP: hit-chain command buffer failed: \(error)")
                }

                let ctrl = hc.readControl()
                if ctrl.stopped == 0 {
                    guard ctrl.completedLayers == 1 else {
                        throw Qwen4Error.operatorInput(
                            "native MTP hit-chain: completed \(ctrl.completedLayers) of 1 layer")
                    }
                    let ids = mtpLayer.routedExperts
                    let union = Array(Set(ids)).sorted()
                    batchPin.complete(recordingHits: [(layer: mtpLayerIdx, experts: union)])
                    activePin = nil
                    hitChainHits += 1
                    lastRunCommandBufferCount = 1
                    let draftResult = drafts ? try mtpHead.readMarginResult() : nil
                    var nextCache = cache
                    mtpLayer.commitAppended(to: &nextCache)
                    eval(nextCache.arrays)
                    cache = nextCache
                    return (mtpLayer.outputHidden, draftResult)
                }
                guard Int(ctrl.stoppedLayer) == mtpLayerIdx else {
                    throw Qwen4Error.operatorInput(
                        "native MTP hit-chain: invalid stoppedLayer \(ctrl.stoppedLayer) for \(mtpLayerIdx)")
                }
                batchPin.releaseWithoutHits()
                activePin = nil
                hitChainMisses += 1
                ranFront = true
            }
        }
        if !ranFront {
            guard let cb1 = kernels.makeCommandBuffer(),
                let enc1 = kernels.makeComputeEncoder(on: cb1)
            else {
                throw Qwen4Error.operatorInput("native MTP: no command buffer or compute encoder")
            }
            if let embedEncode {
                embedEncode(enc1)
                kernels.barrier(enc1)
            }
            encodeFusion(
                into: enc1, embedded: embedRef, streams: streamsRef, rows: 1,
                output: mtpLayer.hiddenIn)
            kernels.barrier(enc1)
            mtpLayer.encode(enc1, only: nil, part: .front)
            enc1.endEncoding()
            cb1.commit()
            cb1.waitUntilCompleted()
            if let error = cb1.error {
                throw Qwen4Error.operatorInput("native MTP: front command buffer failed: \(error)")
            }
        }

        let ids = mtpLayer.routedExperts
        let union = Array(Set(ids)).sorted()
        try experts.prefetch(unit: unit, experts: union)
        let operand = try experts.operand(
            unit: unit, experts: union, profile: nil, clock: nil, prefetched: true)
        defer { operand.complete() }

        try mtpLayer.bindExperts(operand.stacks)
        let slotRows = try ids.map { id -> Int32 in
            guard let slot = operand.slot[id] else {
                throw Qwen4Error.operatorInput("native MTP: expert \(id) of \(unit) has no slot")
            }
            return slot
        }
        mtpLayer.setSlots(slotRows)

        // QSA prep already finished in CB 1, so we can overlap cache commit + eval
        // on the host/MLX queue while CB 2 runs MoE back + 413 MB lm_head on GPU.
        var nextCache = cache
        mtpLayer.commitAppended(to: &nextCache)

        guard let cb2 = kernels.makeCommandBuffer(),
            let enc2 = kernels.makeComputeEncoder(on: cb2)
        else {
            throw Qwen4Error.operatorInput("native MTP: no command buffer or compute encoder")
        }
        var enc2Ended = false
        defer { if !enc2Ended { enc2.endEncoding() } }
        mtpLayer.encode(enc2, only: nil, part: .back)
        if drafts {
            kernels.barrier(enc2)
            try mtpHead.encodeMargin(
                into: enc2, streams: Qwen4NativeLayer.Ref(mtpLayer.hiddenOut),
                draftTokenIDs: draftTokenIDs, draftTokenVersion: draftTokenVersion)
        }
        enc2Ended = true
        enc2.endEncoding()
        cb2.commit()
        eval(nextCache.arrays)
        cb2.waitUntilCompleted()
        if let error = cb2.error {
            throw Qwen4Error.operatorInput("native MTP: back command buffer failed: \(error)")
        }

        let draftResult = drafts ? try mtpHead.readMarginResult() : nil
        lastRunCommandBufferCount = 2
        cache = nextCache
        return (mtpLayer.outputHidden, draftResult)
    }

    /// Allocates `mtpLayer.rows` and compiles its multi-row Metal pipelines
    /// against `rw` (typically `nativePass.rowsWorkspace`), registering the
    /// new buffer in the static residency set. Idempotent when `mtpLayer.rows`
    /// already shares `rw`.
    func prepareRows(workspace rw: Qwen4NativeLayer.RowsWorkspace) throws {
        try ensureRowCapacity(rw.rows)
        if mtpLayer.rows == nil || mtpLayer.rows!.workspace !== rw {
            let previousRowBuf = mtpLayer.rows?.buffer
            try mtpLayer.makeRows(
                workspace: rw, hiddenIn: Qwen4NativeLayer.Ref(rw.hidden[0]),
                hiddenOut: rw.hidden[1])
            var addedRowsBuffers = [MTLBuffer]()
            if let newRowBuf = mtpLayer.rows?.buffer {
                addedRowsBuffers.append(newRowBuf)
            }
            let removing: [MTLBuffer]
            if let previousRowBuf {
                removing = [previousRowBuf]
                registeredRowsBuffers.removeAll { $0 === previousRowBuf }
            } else {
                removing = []
            }
            if !removing.isEmpty || !addedRowsBuffers.isEmpty {
                registeredRowsBuffers += addedRowsBuffers
                kernels.residency?.replace(removing: removing, adding: addedRowsBuffers, commit: true)
            }
        } else {
            mtpLayer.rows!.hiddenIn = Qwen4NativeLayer.Ref(rw.hidden[0])
            mtpLayer.rows!.hiddenOut = rw.hidden[1]
        }
    }

    private func runMultiRow(
        embedded embedRef: Qwen4NativeLayer.Ref,
        embedEncode: ((MTLComputeCommandEncoder) -> Void)?,
        streams streamsRef: Qwen4NativeLayer.Ref,
        rows n: Int,
        cache: inout Qwen4SparseAttentionCache,
        experts: Qwen4NativeHeldExperts?,
        heldWidth: Int?,
        unit: String,
        drafts: Bool,
        draftTokenIDs: [UInt32]?,
        draftTokenVersion: UInt64,
        rowsWorkspace: (() throws -> Qwen4NativeLayer.RowsWorkspace)?
    ) throws -> (streams: MLXArray, draft: (id: Int, margin: Float)?) {
        let rw: Qwen4NativeLayer.RowsWorkspace
        let targetRows = n <= Self.defaultRows ? Self.defaultRows : Self.maximumRows
        if let provider = rowsWorkspace {
            rw = try provider()
        } else if let own = ownRowsWorkspace, own.rows >= targetRows {
            rw = own
        } else {
            let previousOwn = ownRowsWorkspace?.allBuffers ?? []
            let made = try Qwen4NativeLayer.RowsWorkspace(
                device: kernels.device, shape: mtpLayer.shape, attention: attention,
                rows: targetRows, activationBytes: kernels.activationBytes,
                bufferOptions: kernels.sharedBufferOptions, scratchOptions: kernels.privateBufferOptions)
            ownRowsWorkspace = made
            if !previousOwn.isEmpty {
                registeredRowsBuffers.removeAll { buf in previousOwn.contains { $0 === buf } }
                kernels.residency?.replace(removing: previousOwn, adding: made.allBuffers, commit: true)
            } else {
                kernels.residency?.add(made.allBuffers, commit: true)
            }
            registeredRowsBuffers += made.allBuffers
            rw = made
        }
        try prepareRows(workspace: rw)

        defer {
            mtpLayer.clearBoundCache()
            kernels.pruneDeadKVWrappers()
        }
        try mtpLayer.setCacheRows(cache, rows: n)
        try mtpLayer.checkReady()

        // Held slab pool 1-layer GPU hit-chain fast path: fuse [embed?] + fusion
        // + rows front + GPU slot resolve + gated (rows experts + rows combine +
        // optional margin head) into ONE command buffer on all-hit. On any miss
        // (including `union.count > heldPool.width`), release the pin untouched
        // and fall through to the multi-run CPU `operand` back path.
        var ranFront = false
        if !resident,
            expertRunWidthForTesting == nil,
            let heldPool = experts?.heldSlabPool,
            heldPool.width <= Int(Int16.max),
            mtpLayer.shape.topK <= 8,
            n * mtpLayer.shape.topK <= 64,
            let mtpLayerIdx = heldPool.layerIndex(forUnit: unit)
        {
            let hc = try prepareHitChain(for: heldPool, layerIndex: mtpLayerIdx)
            if let batchPin = heldPool.beginGPUBatch(layers: mtpLayerIdx..<(mtpLayerIdx + 1)) {
                var activePin: ExpertSlabPool.GPUBatchPin? = batchPin
                defer { activePin?.releaseWithoutHits() }

                guard let cb1 = kernels.makeCommandBuffer(),
                    let enc1 = kernels.makeComputeEncoder(on: cb1)
                else {
                    throw Qwen4Error.operatorInput("native MTP: no command buffer or compute encoder")
                }
                var enc1Ended = false
                defer { if !enc1Ended { enc1.endEncoding() } }
                hc.resetControl()
                var gate = hc.makeGate()
                if let embedEncode {
                    embedEncode(enc1)
                    kernels.barrier(enc1)
                }
                encodeFusion(
                    into: enc1, embedded: embedRef, streams: streamsRef, rows: n,
                    output: mtpLayer.rows!.hiddenIn)
                kernels.barrier(enc1)
                mtpLayer.encodeRowsFront(enc1, rows: n)
                kernels.barrier(enc1)
                encodeResolveSlots(enc1, hitChain: hc, layerIndex: mtpLayerIdx, multiRow: true)
                enc1.memoryBarrier(scope: .buffers)
                let enableStart = gate.count
                mtpLayer.encodeRowsExperts(
                    enc1, rows: n, first: 0, count: n * mtpLayer.shape.topK, gate: &gate)
                kernels.barrier(enc1)
                mtpLayer.encodeRowsCombine(enc1, rows: n, gate: &gate)
                if drafts {
                    kernels.barrier(enc1)
                    let lastOffset = (n - 1) * streams * hidden * kernels.activationBytes
                    let lastRef = Qwen4NativeLayer.Ref(mtpLayer.rows!.hiddenOut, offset: lastOffset)
                    try mtpHead.encodeMargin(
                        into: enc1, streams: lastRef, draftTokenIDs: draftTokenIDs,
                        draftTokenVersion: draftTokenVersion, gate: &gate)
                }
                hc.writeResolveParams(
                    Qwen4NativeHitChain.ResolveParams(
                        layerIndex: Int32(mtpLayerIdx),
                        expertStride: Int32(mtpLayer.shape.experts),
                        rows: Int32(n),
                        topK: Int32(mtpLayer.shape.topK),
                        enableStart: Int32(enableStart),
                        enableCount: Int32(gate.count - enableStart)),
                    layer: mtpLayerIdx)
                hc.zeroActiveArgs(count: gate.count)
                enc1Ended = true
                enc1.endEncoding()
                cb1.commit()
                cb1.waitUntilCompleted()
                if let error = cb1.error {
                    throw Qwen4Error.operatorInput("native MTP: rows hit-chain command buffer failed: \(error)")
                }

                let ctrl = hc.readControl()
                if ctrl.stopped == 0 {
                    guard ctrl.completedLayers == 1 else {
                        throw Qwen4Error.operatorInput(
                            "native MTP rows hit-chain: completed \(ctrl.completedLayers) of 1 layer")
                    }
                    let ids = mtpLayer.routedExperts(rows: n)
                    let union = Array(Set(ids.flatMap { $0 })).sorted()
                    batchPin.complete(recordingHits: [(layer: mtpLayerIdx, experts: union)])
                    activePin = nil
                    hitChainHits += 1
                    lastRunCommandBufferCount = 1
                    let draftResult = drafts ? try mtpHead.readMarginResult() : nil
                    var nextCache = cache
                    mtpLayer.commitRows(count: n, to: &nextCache)
                    eval(nextCache.arrays)
                    cache = nextCache
                    return (mtpLayer.rowsOutputHidden(n), draftResult)
                }
                guard Int(ctrl.stoppedLayer) == mtpLayerIdx else {
                    throw Qwen4Error.operatorInput(
                        "native MTP rows hit-chain: invalid stoppedLayer \(ctrl.stoppedLayer) for \(mtpLayerIdx)")
                }
                batchPin.releaseWithoutHits()
                activePin = nil
                hitChainMisses += 1
                ranFront = true
            }
        }

        if !ranFront {
            // CB 1: [embed?] + fusion -> rows.hiddenIn + rows front.
            guard let cb1 = kernels.makeCommandBuffer(),
                let enc1 = kernels.makeComputeEncoder(on: cb1)
            else {
                throw Qwen4Error.operatorInput("native MTP: no command buffer or compute encoder")
            }
            if let embedEncode {
                embedEncode(enc1)
                kernels.barrier(enc1)
            }
            encodeFusion(
                into: enc1, embedded: embedRef, streams: streamsRef, rows: n,
                output: mtpLayer.rows!.hiddenIn)
            kernels.barrier(enc1)
            mtpLayer.encodeRowsFront(enc1, rows: n)
            enc1.endEncoding()
            cb1.commit()
            cb1.waitUntilCompleted()
            if let error = cb1.error {
                throw Qwen4Error.operatorInput("native MTP: rows front command buffer failed: \(error)")
            }
        }

        let ids = mtpLayer.routedExperts(rows: n)
        let union = Array(Set(ids.flatMap { $0 })).sorted()
        let width: Int
        if let override = expertRunWidthForTesting {
            width = Swift.max(1, override)
        } else if resident {
            width = Swift.max(1, union.count)
        } else {
            width = Swift.max(1, heldWidth ?? union.count)
        }
        let runs =
            union.count <= width
            ? [union]
            : try DeepSeekV41ExpertStaging.expertMajorRuns(
                experts: union, width: width, placement: { (tile: $0, half: 0) })

        var nextCache = cache
        mtpLayer.commitRows(count: n, to: &nextCache)
        var cacheEvaluated = false

        var first = 0
        for (runIndex, run) in runs.enumerated() {
            try autoreleasepool {
                var operand: Qwen4ExpertOperand?
                if !resident {
                    guard let experts else {
                        throw Qwen4Error.operatorInput("native MTP: held experts store missing")
                    }
                    try experts.prefetch(unit: unit, experts: run)
                    operand = try experts.operand(
                        unit: unit, experts: run, profile: nil, clock: nil, prefetched: true)
                }
                defer { operand?.complete() }
                try mtpLayer.bindExperts(operand?.stacks)
                let pairEntries: [(stackRow: Int32, slots: [Int32])] = try run.map { expert in
                    let stackRow: Int32
                    if let operand {
                        guard let slot = operand.slot[expert] else {
                            throw Qwen4Error.operatorInput(
                                "native MTP: expert \(expert) of \(unit) has no slot")
                        }
                        stackRow = slot
                    } else {
                        stackRow = Int32(expert)
                    }
                    return (stackRow, ids.map { Int32($0.firstIndex(of: expert) ?? -1) })
                }
                let pairCount = mtpLayer.setEntries(pairEntries, first: first)
                let isLast = (runIndex + 1 == runs.count)

                guard let cb = kernels.makeCommandBuffer(),
                    let enc = kernels.makeComputeEncoder(on: cb)
                else {
                    throw Qwen4Error.operatorInput("native MTP: no command buffer or compute encoder")
                }
                var encEnded = false
                defer { if !encEnded { enc.endEncoding() } }
                mtpLayer.encodeRowsExperts(enc, rows: n, first: first, count: pairCount)
                if isLast {
                    kernels.barrier(enc)
                    mtpLayer.encodeRowsCombine(enc, rows: n)
                    if drafts {
                        kernels.barrier(enc)
                        let lastOffset = (n - 1) * streams * hidden * kernels.activationBytes
                        let lastRef = Qwen4NativeLayer.Ref(mtpLayer.rows!.hiddenOut, offset: lastOffset)
                        try mtpHead.encodeMargin(
                            into: enc, streams: lastRef, draftTokenIDs: draftTokenIDs,
                            draftTokenVersion: draftTokenVersion)
                    }
                }
                encEnded = true
                enc.endEncoding()
                cb.commit()
                if isLast && !cacheEvaluated {
                    eval(nextCache.arrays)
                    cacheEvaluated = true
                }
                cb.waitUntilCompleted()
                if let error = cb.error {
                    throw Qwen4Error.operatorInput("native MTP: rows back command buffer failed: \(error)")
                }
                first += pairCount
            }
        }
        if !cacheEvaluated { eval(nextCache.arrays) }

        let draftResult = drafts ? try mtpHead.readMarginResult() : nil
        lastRunCommandBufferCount = 1 + runs.count
        cache = nextCache
        return (mtpLayer.rowsOutputHidden(n), draftResult)
    }
}

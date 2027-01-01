import Foundation
import MLX
import MLXBridge
import Metal
import StorageCore

/// A Qwen4 decode step through ``Qwen4NativeLayer``s instead of MLX's
/// per-operator graph, behind ``Qwen4ModelOptions/nativeDecode``.
///
/// ## What runs where
///
/// The embedding, the PLE layer's addition and the final mixer with the
/// head stay MLX's, the same calls the MLX pass makes on the same inputs.
/// The 40 decoder layers run as the native layers' fused kernels:
///
/// - **Every routed expert resident** (``Qwen4ExpertStore/isResident``):
///   the layers before the PLE layer in one command buffer, then the rest in
///   one more, each layer's experts indexed on the GPU by the ids its
///   routing kernel wrote. Two host waits for the layers.
/// - **A held pool** (``Qwen4ExpertSlabPool``): each layer's front (its
///   attention half, the router and the top `k`) ends a command buffer; the
///   host reads the eight ids and asks the pool for them as the MLX pass
///   does (``Qwen4ExpertStore/prefetch(unit:experts:)``, then
///   ``Qwen4ExpertStore/operand(unit:experts:profile:clock:prefetched:)``,
///   which reads the misses into the layer's slab and waits for them), and
///   writes their slots; the layer's back (the routed experts reading the
///   slab in place, the shared expert and the update) goes into the next
///   command buffer with the next layer's front. One host wait a layer. A
///   lease completes once the command buffer that read its slots has.
///   With ``overlapsMissedReads`` (``Qwen4ModelOptions/nativeHitWhileMiss``),
///   a layer with a missed expert leases its held experts at once
///   (``Qwen4ExpertStore/heldOperand(unit:experts:clock:)``) and commits
///   their part of the back and the shared expert's down, not waited for,
///   before it waits for the misses; the misses' part, the sum and the
///   update go where the whole back went, with the same output. With
///   ``prefetchesGuesses`` (``Qwen4ModelOptions/nativePrefetch``), each
///   layer's experts are guessed once the layer before it has run, and the
///   guesses not held are read while the layer's front runs.
///
/// ## The state
///
/// The step reads the ``Qwen4ModelState`` it is given and returns the next
/// one, as the MLX pass does; the state stays a value.
///
/// - A Gated DeltaNet layer reads its state where the arrays are (bound
///   without a copy) and writes the next state into buffers of the pass's
///   pool, which the new state's arrays wrap without a copy
///   (`MLXArray(rawPointer:)`); a buffer returns to the pool when its array
///   is freed. A zero state, or one too small or not contiguous to bind, is
///   written into the output buffers first and stepped in place.
/// - A sparse-attention layer reads the cache's own key and value arrays
///   where they are (``Qwen4NativeLayer/setCache(_:)``) and writes the
///   position's key, value, raw indexer key and a completed group's key into
///   its own buffer; the step commits them to the MLX cache.
///
/// ## Memory
///
/// The layers share one ``Qwen4NativeLayer/Workspace`` of activations: they
/// run one after another, and each reads only what it or the layer before
/// it wrote. Each layer keeps its own routing results and attention rows.
/// Weights are read where the loader put them.
///
/// ## Coverage
///
/// Covers both dense positions below ``Qwen4SparseAttentionGeometry/firstSelectingPosition``
/// and selecting positions at or past it via the native Metal QSA indexer and
/// sparse multi-block attention kernels.
final class Qwen4NativePass {
    let kernels: Qwen4NativeLayer.Kernels
    let layers: [Qwen4NativeLayer]
    /// The layer the PLE addition comes before, and its weights.
    let pleLayer: Int?
    let pleWeights: Qwen4PLE.Weights?
    /// Native Metal embedding dequantization + stream tiling, when enabled by the model.
    let nativeEmbedding: Qwen4NativeEmbedding?
    /// Native Metal PLE operator at `pleLayer`, when `pleWeights` is supported.
    let nativePLE: Qwen4NativePLE?
    /// Every routed expert in the layers' own stacks; otherwise a held
    /// pool's slabs, named by slots.
    let resident: Bool
    let pool: StatePool
    /// A verify pass's activations (``Qwen4NativeLayer/RowsWorkspace``),
    /// made at the first verify with every layer's rows; nil before.
    var rowsWorkspace: Qwen4NativeLayer.RowsWorkspace?
    /// Verify passes run, which a rollback checks its record against: the
    /// layers' rows buffers hold the last one's rows.
    var verifies = 0
    /// Tests only: a verify pass with every expert resident takes a layer's
    /// union in runs of this many, as a held pool narrower than the union
    /// does. Nil in the product.
    var expertRunWidthForTesting: Int?
    /// The activations every layer shares.
    let workspace: Qwen4NativeLayer.Workspace
    /// The down rows a held walk keeps between a split back's two stages
    /// (``Qwen4NativeLayer/splitBackBytes(shape:)``). Every pass has it, as
    /// ``Qwen4NativeDecodeMemory`` prices it.
    private let partials: MTLBuffer
    /// A held walk's guess at a layer's experts (``prefetchesGuesses``),
    /// one buffer every layer shares (``Qwen4NativeLayer/GuessLayout``).
    /// Every pass has it, as ``Qwen4NativeDecodeMemory`` prices it.
    private let guesses: MTLBuffer
    let guessLayout: Qwen4NativeLayer.GuessLayout
    /// Shared GPU slot table and indirect dispatch buffers for single-CB
    /// SLRU hit-chaining across consecutive 100%-hit layers.
    let hitChain: Qwen4NativeHitChain
    var singleHitChainWindow: Qwen4NativeHitChain.AdaptiveWindow
    var verifyHitChainWindow: Qwen4NativeHitChain.AdaptiveWindow
    private weak var attachedSlotTablePool: Qwen4ExpertSlabPool?
    private var boundSlabGeneration: UInt64 = 0
    /// Each layer's router weight and the artifact's router arithmetic, for
    /// ``Trace/mlxRouter``.
    private let routerWeights: [MLXArray]
    private let routerArithmetic: Qwen4RouterArithmetic
    /// The layers a profiled step (``step(hidden:state:model:token:clock:profile:)``)
    /// times dispatch by dispatch: the first Gated DeltaNet layer from the
    /// middle of the model on that is not the PLE layer, and the first
    /// sparse-attention layer from the middle on (from the first layer when
    /// the second half has none of a kind).
    let profiledLayers: [Int]
    /// During a profiled step: each profiled layer's GPU seconds by dispatch,
    /// filled as its dispatches complete.
    private var profiling: [Int: [Double?]]?

    /// A diagnostic walk instead of the step's own (the trace arm): one
    /// layer at a time, its front and its back each a command buffer waited
    /// for, every layer's output kept (``traced``). Nil in every product
    /// path.
    struct Trace {
        /// Each layer's input, written over what the previous layer left:
        /// every layer runs on these streams (teacher forcing). The PLE
        /// addition is not made; the inputs are taken to include it.
        var forcedInputs: [MLXArray]?
        /// Each layer's input, attention half and mixed inputs copied after
        /// its step (``captured``).
        var capture = false
        /// Each layer routed by MLX's router (``Qwen4Router/select(hidden:routerWeight:topK:arithmetic:stream:)``)
        /// on the native layer's own MoE input, its ids and weights written
        /// over the routing kernel's before the layer's experts run.
        var mlxRouter = false
    }
    var trace: Trace?
    /// What the last traced step kept: each layer's output streams, its
    /// routed experts and the margin between the `k`-th and `(k + 1)`-th in
    /// BF16 steps (MLX's router's under ``Trace/mlxRouter``).
    private(set) var traced: (outputs: [MLXArray], experts: [[Int]], gaps: [Int]) = ([], [], [])
    /// Under ``Trace/capture``, each layer's intermediates from the last
    /// traced step, which the layers' shared buffers hold only until the
    /// next layer runs.
    private(set) var captured: [Capture] = []

    /// Over a held pool, whether a layer whose routed experts are not all
    /// held runs the held ones on the GPU while its missed ones are read
    /// (``Qwen4ModelOptions/nativeHitWhileMiss``, which the model sets
    /// before each step). Off until set.
    var overlapsMissedReads = false
    /// Over a held pool, whether each layer's experts are guessed once the
    /// layer before it has run, and the guesses not held read
    /// (``Qwen4NativeHeldExperts/stage(unit:experts:)``) while the layer's
    /// front runs (``Qwen4ModelOptions/nativePrefetch``, which the model
    /// sets before each step). Off until set.
    var prefetchesGuesses = false
    /// Test seams of the held walk, nil in every product path: the experts
    /// a pass without a model reads (otherwise the model's store), and what
    /// each layer's gather did.
    var heldExperts: Qwen4NativeHeldExperts?
    var heldGatherTrace: ((Qwen4HeldGatherEvent) -> Void)?
    /// Test seam, nil in every product path: with guesses, each layer's
    /// front waits on the GPU for this event to reach the count of guesses
    /// staged so far in the pass's life, which the test's experts signal
    /// when a guess is staged; so a guess staged after its front finished
    /// cannot happen.
    var frontGateForTesting: MTLSharedEvent?
    private var frontGateValue: UInt64 = 0
    /// The command buffer of a layer's held experts (and, for one row, its
    /// shared expert) while the layer's missed experts are read; nil otherwise.
    var launchedHits: MTLCommandBuffer?
    /// The held walk's event: each buffer the walk waits for signals the
    /// next value at its end, and the host waits for that value rather
    /// than for the buffer's completion (``runHeld``).
    let walkEvent: MTLSharedEvent
    var walkValue: UInt64 = 0
    private var registeredPermanentBuffers: [MTLBuffer] = []

    /// A layer's intermediates, copied after its step (``Trace/capture``).
    struct Capture {
        /// `[1, S*D]`: the layer's input streams and its attention half's.
        let input: MLXArray
        let middle: MLXArray
        /// `[1, D]`: the attention's and the MoE's mixed inputs.
        let mixedA: MLXArray
        let mixedF: MLXArray
    }

    /// Bytes the pass adds beside the model's arrays: every layer's own
    /// buffer and copied weights (``Qwen4NativeLayer/activationBytes``), the
    /// shared workspace, and one Gated DeltaNet state a layer in the pool,
    /// the one a step writes while the state it reads is alive. The states
    /// the model holds are pool buffers its arrays wrap: they stand where
    /// MLX's state arrays would, which the plan prices as the model's state
    /// (and a rollback window's checkpoint as the window's), the
    /// ``partials`` and the ``guesses``.
    let addedBytes: Int
    /// Of ``addedBytes``, the weights copied rather than bound.
    let copiedWeightBytes: Int
    /// Bytes the pass has allocated beside the model's arrays so far: its
    /// layers' buffers and copies, the workspace, the pool's buffers no
    /// state array wraps (``StatePool/spareBytes``), the ``partials`` and
    /// the ``guesses``.
    var allocatedBytes: Int {
        layers.reduce(0) { $0 + $1.activationBytes } + workspace.bytes + pool.spareBytes
            + pool.rounded(partials.length) + pool.rounded(guesses.length)
            + hitChain.allocatedBytes
            + (nativeEmbedding?.allocatedBytes ?? 0) + (nativePLE?.allocatedBytes ?? 0)
    }
    /// Bytes of the pool's buffers that the model's state arrays wrap now.
    var stateBytes: Int { pool.liveBytes }

    init(
        layerWeights: [Qwen4LayerWeights], experts: [Qwen4MoE.ExpertStacks], resident: Bool,
        geometry: Qwen4GatedDeltaNet.Geometry, attention: Qwen4SparseAttentionGeometry, topK: Int,
        behaviour: Qwen4ArtifactBehaviour, eps: Float,
        driverConfig: Qwen4NativeDriverConfig = .fromEnvironment(),
        pipelineCacheDirectory: URL? = nil,
        enableNativeEmbedding: Bool = false
    ) throws {
        guard layerWeights.count == experts.count, !layerWeights.isEmpty else {
            throw Qwen4Error.operatorInput(
                "native decode: \(layerWeights.count) layers, \(experts.count) expert stacks")
        }
        let kernels = try Qwen4NativeLayer.Kernels(
            device: nil, float32Activations: false, driverConfig: driverConfig,
            pipelineCacheDirectory: pipelineCacheDirectory)
        let first = layerWeights[0]
        let hasAttention = layerWeights.contains {
            if case .sparseAttention = $0.mixer { return true } else { return false }
        }
        let workspace = try Qwen4NativeLayer.Workspace(
            device: kernels.device,
            shape: Qwen4NativeLayer.Shape(
                hidden: first.attentionMixer.hidden, streams: first.attentionMixer.streams,
                lowRank: first.attentionMixer.lowRank, gatedDeltaNet: geometry, sparseAttention: nil,
                experts: first.router.dim(0), topK: topK, expertIntermediate: experts[0].intermediate,
                sharedIntermediate: first.shared.gate.outFeatures),
            attention: hasAttention ? attention : nil, activationBytes: kernels.activationBytes,
            bufferOptions: kernels.sharedBufferOptions, scratchOptions: kernels.privateBufferOptions)
        var pleLayer: Int?
        var pleWeights: Qwen4PLE.Weights?
        var layers = [Qwen4NativeLayer]()
        for (index, weights) in layerWeights.enumerated() {
            if let ple = weights.ple {
                guard pleLayer == nil else {
                    throw Qwen4Error.unsupportedArchitecture("native decode: more than one PLE layer")
                }
                pleLayer = index
                pleWeights = ple
            }
            let dense = Qwen4LayerWeights(
                attentionMixer: weights.attentionMixer, feedForwardMixer: weights.feedForwardMixer,
                mixer: weights.mixer, router: weights.router, shared: weights.shared, ple: nil,
                bytes: weights.bytes)
            layers.append(
                try Qwen4NativeLayer(
                    weights: dense, experts: experts[index], geometry: geometry, attention: attention,
                    topK: topK, behaviour: behaviour, eps: eps, kernels: kernels, workspace: workspace,
                    registerInResidency: false))
        }
        guard pleLayer != 0 else {
            throw Qwen4Error.unsupportedArchitecture("native decode: a PLE addition before the first layer")
        }
        // Layer i reads the streams layer i - 1 wrote, and writes the other
        // buffer of the two.
        for (index, layer) in layers.enumerated() {
            layer.hiddenIn = Qwen4NativeLayer.Ref(workspace.hidden[index % 2])
            layer.hiddenOut = workspace.hidden[(index + 1) % 2]
        }
        self.kernels = kernels
        self.layers = layers
        self.workspace = workspace
        routerWeights = layerWeights.map(\.router)
        routerArithmetic = behaviour.routerArithmetic
        self.pleLayer = pleLayer
        self.pleWeights = pleWeights
        self.nativeEmbedding = enableNativeEmbedding
            ? try Qwen4NativeEmbedding(kernels: kernels) : nil
        if let pleWeights, Qwen4NativePLE.supports(weights: pleWeights) {
            self.nativePLE = try Qwen4NativePLE(
                weights: pleWeights, convention: behaviour.normConvention, eps: eps,
                kernels: kernels, registerInResidency: true)
        } else {
            self.nativePLE = nil
        }
        self.resident = resident
        let middle = layers.count / 2
        let order = Array(layers.indices[middle...]) + Array(layers.indices[..<middle])
        profiledLayers = [Qwen4NativeLayer.Kind.gatedDeltaNet, .sparseAttention].compactMap { kind in
            order.first { layers[$0].kind == kind && $0 != pleLayer }
        }
        // One spare of each state buffer a Gated DeltaNet layer: two of a
        // length where a layer's convolution and recurrent buffers are one.
        let states = layers.compactMap(\.stateBytes)
        let page = Int(getpagesize())
        func pages(_ bytes: Int) -> Int { (bytes + page - 1) / page }
        let sameLength = states.first.map { pages($0.conv) == pages($0.recurrent) } ?? false
        let pool = StatePool(
            device: kernels.device, sparePerLength: states.count * (sameLength ? 2 : 1),
            bufferOptions: kernels.sharedBufferOptions)
        self.pool = pool
        var added = layers.reduce(0) { $0 + $1.activationBytes } + workspace.bytes
        for layer in layers {
            if let bytes = layer.stateBytes {
                added += pool.rounded(bytes.conv) + pool.rounded(bytes.recurrent)
            }
        }
        let partialBytes = layers.map { Qwen4NativeLayer.splitBackBytes(shape: $0.shape) }.max()!
        guard let partials = kernels.device.makeBuffer(length: partialBytes, options: kernels.privateBufferOptions) else {
            throw Qwen4Error.operatorInput("native decode: no buffer of \(partialBytes) B for a split back")
        }
        self.partials = partials
        added += pool.rounded(partialBytes)
        let guessLayout = Qwen4NativeLayer.GuessLayout(shape: layers[0].shape, activationBytes: kernels.activationBytes)
        guard let guesses = kernels.device.makeBuffer(length: guessLayout.length, options: kernels.sharedBufferOptions) else {
            throw Qwen4Error.operatorInput("native decode: no buffer of \(guessLayout.length) B for a guess")
        }
        self.guesses = guesses
        self.guessLayout = guessLayout
        guard let walkEvent = kernels.device.makeSharedEvent() else {
            throw Qwen4Error.operatorInput("native decode: no shared event")
        }
        self.walkEvent = walkEvent
        added += pool.rounded(guessLayout.length)
        // Reserve +1 slot-table/resolve-params entry at index `layers.count` so
        // `Qwen4NativeMTP` (`mtp00`) shares the exact same GPU slot table and
        // hit-chain control buffer without detaching/re-attaching between passes.
        let hitChain = try Qwen4NativeHitChain(
            device: kernels.device, layerCount: layers.count + 1, expertCount: layers[0].shape.experts,
            bufferOptions: kernels.sharedBufferOptions)
        self.hitChain = hitChain
        self.singleHitChainWindow = Qwen4NativeHitChain.AdaptiveWindow(initial: 4, maxSize: layers.count)
        self.verifyHitChainWindow = Qwen4NativeHitChain.AdaptiveWindow(initial: 4, maxSize: layers.count)
        added += hitChain.allocatedBytes
        added += (self.nativeEmbedding?.allocatedBytes ?? 0) + (self.nativePLE?.allocatedBytes ?? 0)
        addedBytes = added
        copiedWeightBytes = layers.reduce(0) { $0 + $1.copiedWeightBytes }
            + (self.nativePLE?.copiedWeightBytes ?? 0)
        if let residency = kernels.residency {
            var permanent = workspace.allBuffers
            permanent.append(partials)
            permanent.append(guesses)
            permanent += hitChain.allBuffers
            for layer in layers { permanent += layer.permanentBuffers }
            registeredPermanentBuffers = permanent
            residency.add(permanent, commit: true)
        }
        kernels.flushPipelineCaches()
    }

    deinit {
        attachedSlotTablePool?.detachGPUSlotTable()
        if let residency = kernels.residency {
            var toRemove = registeredPermanentBuffers
            if let rows = rowsWorkspace {
                toRemove += rows.allBuffers
                for layer in layers {
                    if let rowBuf = layer.rows?.buffer { toRemove.append(rowBuf) }
                }
            }
            if !toRemove.isEmpty {
                residency.remove(toRemove, commit: true)
            }
        }
    }

    // MARK: - The step

    /// What a step hands back to the model's pass.
    struct Output {
        /// `[1, S*D]` BF16, the last layer's streams.
        let hidden: MLXArray
        let layers: [Qwen4ModelState.Layer]
        let ple: Qwen4PLE.State
        let routing: [[Int]]
        let gaps: [Int]
        let attentionRows: [Int: [Qwen4SparseAttention.Row]]
        /// The new attention caches' arrays, to evaluate with the head.
        let pending: [MLXArray]
        /// Layers whose held experts ran while their missed experts were
        /// read (``overlapsMissedReads``).
        var overlappedLayers = 0
        /// Layers whose guesses were staged (``prefetchesGuesses``), and of
        /// them those whose front had not finished on the GPU when the
        /// guesses' reads were queued.
        var guessedLayers = 0
        var ledLayers = 0
        /// Buffers of a held walk committed as they were encoded ahead,
        /// while the buffer before them ran or the misses were read.
        var aheadBuffers = 0
        /// True when `ple.convolution` came from native PLE (already contiguous
        /// and evaluated on host memory, requiring no extra MLX `eval`).
        var pleAlreadyEvaluated = false
    }

    /// One token at `state.position` through every layer, from the streams
    /// `hidden` (`[1, S*D]` BF16, the embedding) or from `stagedEmbedding`
    /// (native Metal embedding dequantization + stream tiling encoded directly
    /// into layer 0's input buffer). `model` runs the PLE addition and holds
    /// the expert pool; a pass with neither may go without it.
    ///
    /// `profile`: each dispatch of the ``profiledLayers`` in a command
    /// buffer of its own, committed in the step's order with the rest, so
    /// the step computes what it computes without; their GPU seconds go to
    /// the clock's ``Qwen4PassTimings/nativeDispatchProfiles``. Not under a
    /// ``trace``.
    func step(
        hidden: MLXArray?, stagedEmbedding: Qwen4NativeEmbedding.Staged? = nil,
        preStagedPLE: Qwen4NativePLE.Staged? = nil,
        state: Qwen4ModelState, model: Qwen4Model?, token: Int, clock: Qwen4PassClock,
        profile: Bool = false, recordGapSteps: Bool = false
    ) throws -> Output {
        try Qwen4NativeQoS.withUserInteractive {
            try autoreleasepool {
            let start = state.position
            guard state.layers.count == layers.count else {
                throw Qwen4Error.operatorInput("native decode: a state of \(state.layers.count) layers")
            }
            // Every array or native state handle the step reads stays alive until its buffers are done.
            var held = [MLXArray]()
            var heldHandles = [Qwen4GatedDeltaNet.NativeStateHandle]()
            var outputs = [Int: (conv: MTLBuffer, recurrent: MTLBuffer)]()
            defer {
                for layer in layers { layer.clearBoundState() }
                kernels.pruneDeadKVWrappers()
                // What a failed step took goes back.
                for (_, out) in outputs {
                    pool.give(out.conv)
                    pool.give(out.recurrent)
                }
            }
            /// A state array where its bytes are; else copied (zero for no
            /// array) into the output buffer `out`, which the step then reads and
            /// writes in place.
            func input(_ array: MLXArray?, out: MTLBuffer) throws -> Qwen4NativeLayer.Ref {
                guard let array else {
                    memset(out.contents(), 0, out.length)
                    return Qwen4NativeLayer.Ref(out)
                }
                if let bound = try pool.bind(array) {
                    held.append(array)
                    return bound
                }
                guard array.nbytes <= out.length else {
                    throw Qwen4Error.operatorInput(
                        "native decode: a state of \(array.nbytes) B for a buffer of \(out.length) B")
                }
                Qwen4NativeLayer.copy(array, into: Qwen4NativeLayer.Ref(out))
                return Qwen4NativeLayer.Ref(out)
            }

            for (index, layer) in layers.enumerated() {
                switch state.layers[index] {
                case .gatedDeltaNet(let previous):
                    guard let bytes = layer.stateBytes else {
                        throw Qwen4Error.operatorInput("native decode: layer \(index)'s state is not its kind")
                    }
                    try previous?.validate(geometry: layer.shape.gatedDeltaNet, dtype: .bfloat16)
                    let out = (conv: try pool.take(bytes.conv), recurrent: try pool.take(bytes.recurrent))
                    outputs[index] = out
                    if let handle = previous?.nativeHandle,
                        let direct = handle.directBuffers(for: kernels.device)
                    {
                        heldHandles.append(handle)
                        try layer.bindState(
                            convInputs: Qwen4NativeLayer.Ref(direct.conv),
                            recurrent: Qwen4NativeLayer.Ref(direct.recurrent),
                            convOut: Qwen4NativeLayer.Ref(out.conv),
                            recurrentOut: Qwen4NativeLayer.Ref(out.recurrent),
                            positions: previous?.positions ?? 0)
                    } else {
                        try layer.bindState(
                            convInputs: try input(previous?.convInputs, out: out.conv),
                            recurrent: try input(previous?.recurrent, out: out.recurrent),
                            convOut: Qwen4NativeLayer.Ref(out.conv),
                            recurrentOut: Qwen4NativeLayer.Ref(out.recurrent),
                            positions: previous?.positions ?? 0)
                    }
                case .sparseAttention(let cache):
                    guard cache.length == start else {
                        throw Qwen4Error.operatorInput(
                            "native decode: layer \(index)'s cache holds \(cache.length) positions at \(start)")
                    }
                    try layer.setCache(cache)
                }
            }

            var embedEncode: ((MTLComputeCommandEncoder) -> Void)?
            if let stagedEmbedding, let nativeEmbedding {
                if trace != nil || (profile && resident) {
                    try submitOne(clock: clock) { encoder in
                        nativeEmbedding.encode(
                            into: encoder, staged: stagedEmbedding, output: self.layers[0].hiddenIn)
                    }
                } else {
                    embedEncode = { encoder in
                        nativeEmbedding.encode(
                            into: encoder, staged: stagedEmbedding, output: self.layers[0].hiddenIn)
                    }
                }
            } else if let hidden {
                try layers[0].setHidden(hidden)
            } else {
                throw Qwen4Error.operatorInput("native decode: missing input hidden streams or staged embedding")
            }

            kernels.refreshResidencyIfIdle()
            var pleState = state.ple
            var pleAlreadyEvaluated = false
            let split = pleLayer ?? layers.count
            let stagedPLE: Qwen4NativePLE.Staged?
            if let preStagedPLE, pleLayer != nil, nativePLE != nil, trace == nil {
                stagedPLE = preStagedPLE
            } else if let pleLayer, let nativePLE, let model, trace == nil {
                _ = pleLayer
                stagedPLE = try clock.time(\.ngramSeconds) {
                    try nativePLE.stage(
                        tokens: [token], hasher: model.hasher, table: model.container.ngramTable,
                        reads: model.container.reads, state: state.ple,
                        mode: model.options.rowDequantization)
                }
            } else {
                stagedPLE = nil
            }
            let layersStarted = MonotonicClock.now()
            defer { clock.add(\.layerWallSeconds, nanoseconds: MonotonicClock.now() &- layersStarted) }
            profiling = nil
            if profile && trace == nil {
                profiling = Dictionary(
                    uniqueKeysWithValues: profiledLayers.map {
                        ($0, [Double?](repeating: nil, count: layers[$0].dispatchCount))
                    })
            }
            defer { profiling = nil }
            // Read before the step: a sparse-attention layer's bytes are those
            // of the position it attends at.
            let profiledBytes = profiling.map { _ in profiledLayers.map { layers[$0].dispatchReadBytes() } }
            var walk = HeldWalk()
            if let trace {
                try runTraced(
                    trace, model: model, split: split, clock: clock,
                    ple: { try self.addPLE(at: $0, model: model, token: token, state: state.ple, clock: clock) },
                    pleState: &pleState)
            } else if resident {
                if profiling == nil {
                    for layer in layers { try layer.checkReady() }
                    if let pleLayer, let nativePLE, let stagedPLE {
                        // Fuse [embed?] + layers[0..<pleLayer] + native PLE + layers[pleLayer...]
                        // into a single command buffer with zero MLX syncs.
                        try submitOne(clock: clock) { encoder in
                            if let embedEncode {
                                embedEncode(encoder)
                                self.kernels.barrier(encoder)
                            }
                            for (offset, layer) in self.layers[0..<pleLayer].enumerated() {
                                if offset > 0 { self.kernels.barrier(encoder) }
                                layer.encode(encoder, only: nil, part: .whole)
                            }
                            self.kernels.barrier(encoder)
                            nativePLE.encode(
                                into: encoder, staged: stagedPLE,
                                before: self.layers[pleLayer].hiddenIn,
                                after: self.layers[pleLayer].hiddenIn)
                            self.kernels.barrier(encoder)
                            for (offset, layer) in self.layers[pleLayer...].enumerated() {
                                if offset > 0 { self.kernels.barrier(encoder) }
                                layer.encode(encoder, only: nil, part: .whole)
                            }
                        }
                        pleState = nativePLE.finishStates(staged: stagedPLE).state
                        pleAlreadyEvaluated = true
                    } else {
                        try submitOne(clock: clock) { encoder in
                            if let embedEncode {
                                embedEncode(encoder)
                                self.kernels.barrier(encoder)
                            }
                            for (offset, layer) in self.layers[0..<split].enumerated() {
                                if offset > 0 { self.kernels.barrier(encoder) }
                                layer.encode(encoder, only: nil, part: .whole)
                            }
                        }
                        if let pleLayer {
                            pleState = try addPLE(at: pleLayer, model: model, token: token, state: state.ple, clock: clock)
                            try run(layers[pleLayer...], clock: clock)
                        }
                    }
                } else {
                    try run(layers[0..<split], clock: clock)
                    if let pleLayer {
                        if let nativePLE, let stagedPLE {
                            try submitOne(clock: clock) { encoder in
                                nativePLE.encode(
                                    into: encoder, staged: stagedPLE,
                                    before: self.layers[pleLayer].hiddenIn,
                                    after: self.layers[pleLayer].hiddenIn)
                            }
                            pleState = nativePLE.finishStates(staged: stagedPLE).state
                            pleAlreadyEvaluated = true
                        } else {
                            pleState = try addPLE(at: pleLayer, model: model, token: token, state: state.ple, clock: clock)
                        }
                        try run(layers[pleLayer...], clock: clock)
                    }
                }
            } else {
                guard let experts = heldExperts ?? model?.experts else {
                    throw Qwen4Error.operatorInput("native decode: a held pool without its model")
                }
                let pleEncode: ((MTLComputeCommandEncoder, UnsafeMutablePointer<Qwen4IndirectDispatchGate>?) -> Void)?
                if let pleLayer, let nativePLE, let stagedPLE, profiling == nil {
                    pleEncode = { encoder, gate in
                        nativePLE.encode(
                            into: encoder, staged: stagedPLE,
                            before: self.layers[pleLayer].hiddenIn,
                            after: self.layers[pleLayer].hiddenIn,
                            gate: gate)
                    }
                } else {
                    pleEncode = nil
                }
                walk = try runHeld(
                    experts: experts, trace: heldGatherTrace ?? model?.heldGatherTrace, split: split, clock: clock,
                    embedEncode: embedEncode, pleEncode: pleEncode,
                    ple: { index in
                        if let nativePLE, let stagedPLE {
                            try self.submitOne(clock: clock) { encoder in
                                nativePLE.encode(
                                    into: encoder, staged: stagedPLE,
                                    before: self.layers[index].hiddenIn,
                                    after: self.layers[index].hiddenIn)
                            }
                            pleAlreadyEvaluated = true
                            return nativePLE.finishStates(staged: stagedPLE).state
                        }
                        return try self.addPLE(at: index, model: model, token: token, state: state.ple, clock: clock)
                    },
                    pleState: &pleState)
                if let nativePLE, let stagedPLE, pleEncode != nil {
                    pleState = nativePLE.finishStates(staged: stagedPLE).state
                    pleAlreadyEvaluated = true
                }
                clock.timings.walk = clock.timings.walk.adding(walk.gaps)
            }
            withExtendedLifetime((self, held, heldHandles)) {}
            if let profiling, let profiledBytes {
                for (slot, index) in profiledLayers.enumerated() {
                    let layer = layers[index]
                    let seconds = profiling[index] ?? []
                    guard seconds.count == layer.dispatchCount, seconds.allSatisfy({ $0 != nil }) else {
                        throw Qwen4Error.operatorInput("native decode: layer \(index)'s profile missed a dispatch")
                    }
                    clock.timings.nativeDispatchProfiles.append(
                        Qwen4NativeDispatchProfile(
                            layer: index, kind: layer.kind.rawValue, names: layer.dispatchNames,
                            gpuSeconds: seconds.map { $0! }, readBytes: profiledBytes[slot]))
                }
            }

            // What the step leaves.
            var nextLayers = state.layers
            var routing = [[Int]]()
            var gaps = [Int]()
            var rows = [Int: [Qwen4SparseAttention.Row]]()
            var pending = [MLXArray]()
            let computeGaps = trace != nil || recordGapSteps || (model?.options.recordsRouting ?? false)
            if trace != nil {
                gaps = traced.gaps
            }
            for (index, layer) in layers.enumerated() {
                routing.append(layer.routedExperts)
                if computeGaps && trace == nil {
                    gaps.append(Self.gapSteps(layer))
                }
                switch state.layers[index] {
                case .gatedDeltaNet(let previous):
                    let out = outputs.removeValue(forKey: index)!
                    let g = layer.shape.gatedDeltaNet
                    let handle = pool.makeHandle(
                        conv: out.conv, convShape: [g.convKernel - 1, g.convChannels], convDType: .bfloat16,
                        recurrent: out.recurrent, recurrentShape: [g.valueHeads, g.keyHeadDim, g.valueHeadDim])
                    nextLayers[index] = .gatedDeltaNet(
                        Qwen4GatedDeltaNet.State(
                            nativeHandle: handle,
                            positions: (previous?.positions ?? 0) + 1))
                case .sparseAttention(var cache):
                    layer.commitAppended(to: &cache)
                    pending += cache.arrays
                    nextLayers[index] = .sparseAttention(cache)
                    rows[index] = [
                        Qwen4SparseAttention.Row(
                            position: start, selectedGroups: layer.selectedGroups, boundaryGapULPs: nil)
                    ]
                }
            }
            return Output(
                hidden: layers[layers.count - 1].outputHidden, layers: nextLayers, ple: pleState,
                routing: routing, gaps: gaps, attentionRows: rows, pending: pending,
                overlappedLayers: walk.overlapped, guessedLayers: walk.guessed, ledLayers: walk.led,
                aheadBuffers: walk.ahead, pleAlreadyEvaluated: pleAlreadyEvaluated)
            }
        }
    }

    /// Layers in one command buffer, waited for.
    private func run(_ slice: ArraySlice<Qwen4NativeLayer>, clock: Qwen4PassClock) throws {
        guard !slice.isEmpty else { return }
        for layer in slice { try layer.checkReady() }
        try submit(slice.map { (layer: $0, part: Qwen4NativeLayer.Part.whole) }, clock: clock)
    }

    /// `work`, layer parts in order, in one command buffer, committed and
    /// waited for: one host wait, its GPU seconds to the clock. In a
    /// profiled step each dispatch of a profiled layer goes into a command
    /// buffer of its own and the rest into buffers between them, all
    /// committed in order on the pass's one queue, so each sees the buffer
    /// before it as the dispatches of one encoder see each other; the host
    /// still waits once, and every buffer's GPU seconds go to the clock.
    private func submit(_ work: [(layer: Qwen4NativeLayer, part: Qwen4NativeLayer.Part)], clock: Qwen4PassClock)
        throws
    {
        guard profiling != nil, work.contains(where: { profiledIndex($0.layer) != nil }) else {
            try submitOne(clock: clock) { encoder in
                for (index, (layer, part)) in work.enumerated() {
                    if index > 0 { kernels.barrier(encoder) }
                    layer.encode(encoder, only: nil, part: part)
                }
            }
            return
        }
        try clock.time(\.layerEvalSeconds) {
            var buffers = [(buffer: MTLCommandBuffer, dispatch: (layer: Int, index: Int)?)]()
            var previousSignal: UInt64?
            func commit(_ dispatch: (layer: Int, index: Int)?, _ body: (MTLComputeCommandEncoder) -> Void) throws {
                guard let commandBuffer = kernels.makeCommandBuffer() else {
                    throw Qwen4Error.operatorInput("native decode: no command buffer or encoder")
                }
                if let prev = previousSignal, let event = kernels.orderEvent {
                    commandBuffer.encodeWaitForEvent(event, value: prev)
                }
                guard let encoder = kernels.makeComputeEncoder(on: commandBuffer) else {
                    throw Qwen4Error.operatorInput("native decode: no command buffer or encoder")
                }
                body(encoder)
                encoder.endEncoding()
                if let event = kernels.orderEvent {
                    let next = kernels.nextOrderEventValue()
                    commandBuffer.encodeSignalEvent(event, value: next)
                    previousSignal = next
                }
                commandBuffer.commit()
                buffers.append((commandBuffer, dispatch))
            }
            var batch = [(layer: Qwen4NativeLayer, part: Qwen4NativeLayer.Part)]()
            func flush() throws {
                guard !batch.isEmpty else { return }
                let parts = batch
                batch = []
                try commit(nil) { encoder in
                    for (index, (layer, part)) in parts.enumerated() {
                        if index > 0 { kernels.barrier(encoder) }
                        layer.encode(encoder, only: nil, part: part)
                    }
                }
            }
            do {
                for (layer, part) in work {
                    guard let index = profiledIndex(layer) else {
                        batch.append((layer, part))
                        continue
                    }
                    try flush()
                    for dispatch in layer.dispatches(of: part) {
                        try commit((index, dispatch)) { layer.encode($0, only: dispatch, part: part) }
                    }
                }
                try flush()
            } catch {
                // Nothing the committed buffers write is read before they end.
                for (buffer, _) in buffers { buffer.waitUntilCompleted() }
                throw error
            }
            for (buffer, _) in buffers { buffer.waitUntilCompleted() }
            for (buffer, dispatch) in buffers {
                if let error = buffer.error {
                    throw Qwen4Error.operatorInput("native decode: a command buffer failed: \(error)")
                }
                let seconds = buffer.gpuEndTime - buffer.gpuStartTime
                clock.timings.layerGPUSeconds += seconds
                if let dispatch { profiling?[dispatch.layer]?[dispatch.index] = seconds }
            }
        }
        clock.timings.layerWaits += 1
    }

    /// `encode`'s dispatches in one command buffer, committed and waited
    /// for: one host wait, its GPU seconds to the clock. A held walk's
    /// `timeline` takes the encoding, the commit and the wait's return.
    private func submitOne(
        clock: Qwen4PassClock, timeline: WalkTimeline? = nil, waitEventValue: UInt64? = nil,
        _ encode: (MTLComputeCommandEncoder) -> Void
    ) throws {
        guard let timeline else {
            let timing = try clock.time(\.layerEvalSeconds) {
                try Qwen4NativeLayer.run(on: kernels) { commandBuffer in
                    if let waitEventValue, let event = kernels.orderEvent {
                        commandBuffer.encodeWaitForEvent(event, value: waitEventValue)
                    }
                    guard let encoder = kernels.makeComputeEncoder(on: commandBuffer) else {
                        throw Qwen4Error.operatorInput("native decode: no compute encoder")
                    }
                    encode(encoder)
                    encoder.endEncoding()
                }
            }
            clock.timings.layerGPUSeconds += timing.gpuSeconds
            clock.timings.layerWaits += 1
            return
        }
        let commandBuffer = try clock.time(\.layerEvalSeconds) { () throws -> MTLCommandBuffer in
            guard let commandBuffer = kernels.makeCommandBuffer() else {
                throw Qwen4Error.operatorInput("native decode: no command buffer or encoder")
            }
            if let waitEventValue, let event = kernels.orderEvent {
                commandBuffer.encodeWaitForEvent(event, value: waitEventValue)
            }
            guard let encoder = kernels.makeComputeEncoder(on: commandBuffer) else {
                throw Qwen4Error.operatorInput("native decode: no command buffer or encoder")
            }
            encode(encoder)
            encoder.endEncoding()
            timeline.mark(\.encodeSeconds)
            timeline.commit(commandBuffer)
            commandBuffer.waitUntilCompleted()
            timeline.woke(commandBuffer)
            return commandBuffer
        }
        if let error = commandBuffer.error {
            throw Qwen4Error.operatorInput("native layer: the command buffer failed: \(error)")
        }
        clock.timings.layerGPUSeconds += commandBuffer.gpuEndTime - commandBuffer.gpuStartTime
        clock.timings.layerWaits += 1
    }

    /// A held walk's clock for ``Qwen4WalkGaps``: the host's time from one
    /// mark to the next goes to the term the later one names, and every
    /// buffer the walk commits is kept with the time of its commit and of
    /// the wait that saw its end, read once all of them have completed.
    final class WalkTimeline {
        private var gaps = Qwen4WalkGaps()
        private var last = MonotonicClock.now()
        private var commits = [(buffer: MTLCommandBuffer, at: UInt64)]()
        private var wakes = [(buffer: MTLCommandBuffer, at: UInt64)]()

        /// The host's time since the last mark, to `term`.
        func mark(_ term: WritableKeyPath<Qwen4WalkGaps, Double>) {
            let now = MonotonicClock.now()
            gaps[keyPath: term] += MonotonicClock.seconds(from: last, to: now)
            last = now
        }

        /// Commits `buffer`, the commit's time to ``Qwen4WalkGaps/commitSeconds``.
        func commit(_ buffer: MTLCommandBuffer) {
            buffer.commit()
            mark(\.commitSeconds)
            commits.append((buffer, last))
        }

        /// `buffer` was committed just now, the time since the last mark
        /// going to `term`.
        func committed(_ buffer: MTLCommandBuffer, _ term: WritableKeyPath<Qwen4WalkGaps, Double>) {
            mark(term)
            commits.append((buffer, last))
        }

        /// A wait for `buffer`'s end returned just now.
        func woke(_ buffer: MTLCommandBuffer) {
            last = MonotonicClock.now()
            wakes.append((buffer, last))
        }

        /// The gaps, once every buffer committed has completed.
        func finish() -> Qwen4WalkGaps {
            var result = gaps
            func seconds(_ time: UInt64) -> Double { Double(time) / 1e9 }
            result.buffers = commits.count
            result.waits = wakes.count
            for (buffer, at) in wakes { result.wakeSeconds += max(0, seconds(at) - buffer.gpuEndTime) }
            for index in commits.indices.dropFirst() {
                let end = commits[index - 1].buffer.gpuEndTime
                let start = commits[index].buffer.gpuStartTime
                result.gaps += 1
                result.gpuIdleSeconds += max(0, start - end)
                result.launchSeconds += max(0, start - max(seconds(commits[index].at), end))
            }
            return result
        }
    }

    /// The model's index of `layer` when the step profiles it.
    private func profiledIndex(_ layer: Qwen4NativeLayer) -> Int? {
        guard let profiling else { return nil }
        return profiledLayers.first { layers[$0] === layer && profiling[$0] != nil }
    }

    /// The held pool's walk: one command buffer a layer waited for, each the
    /// previous layer's back and this layer's front.
    ///
    /// With ``overlapsMissedReads``, outside a step that profiles its
    /// dispatches, a layer whose routed experts are not all held runs its
    /// back in two stages: its held experts and the shared expert's down go
    /// to the GPU in a command buffer of their own, not waited for, before
    /// the walk waits for the missed experts' reads; the missed experts, the
    /// sum and the update then go into the next command buffer, where the
    /// whole back would have gone. A layer whose experts are all held runs
    /// its back whole. The output is the whole back's bit for bit
    /// (``Qwen4NativeLayer/encodeHeldHits(_:routed:partials:)``).
    ///
    /// With ``prefetchesGuesses``, outside a step that profiles its
    /// dispatches, each layer's front goes into a command buffer of its own,
    /// committed straight after the one with the previous layer's back and
    /// this layer's guess (``Qwen4NativeLayer/encodeGuess(_:into:layout:)``):
    /// the walk waits for the first, has the guesses not held read
    /// (``Qwen4NativeHeldExperts/stage(unit:experts:)``) while the front runs,
    /// then waits for the front. Two host waits a layer; the output is the
    /// same bit for bit, since the guess writes only its own buffer.
    ///
    /// Otherwise, outside a profiled, overlapping (`!splits`), or flash-bypass
    /// (`!experts.expertsBypassFileCache`) step, the walk's buffers are chained
    /// by ``walkEvent``: each signals the next
    /// value at its end and the host waits for the value, not for the buffer's
    /// completion, whose GPU times and status are read once the walk's last
    /// buffer has ended. While a layer's front runs, the host encodes the next
    /// buffer, the layer's whole back and the next front, over the slab bound
    /// to the layer. Once the slots are written, a buffer encoded ahead is
    /// committed if it is the one the walk needs over the slab now bound;
    /// otherwise it is dropped uncommitted and the buffer encoded then.
    /// Ensures `pool`'s GPU slot table is attached to `hitChain.slotTableBuffer`
    /// and every layer has its current slab stacks bound (`expertRows = slots`).
    func prepareHitChain(pool: Qwen4ExpertSlabPool) throws {
        if attachedSlotTablePool !== pool || pool.attachedGPUSlotTable !== hitChain.slotTableBuffer {
            attachedSlotTablePool?.detachGPUSlotTable()
            try pool.attachGPUSlotTable(
                hitChain.slotTableBuffer, layerCount: hitChain.layerCount, expertCount: layers[0].shape.experts)
            attachedSlotTablePool = pool
            boundSlabGeneration = 0
        }
        let gen = pool.slabGeneration
        if boundSlabGeneration != gen {
            for (index, layer) in layers.enumerated() {
                try layer.bindExperts(try pool.slabStacks(layer: index))
            }
            boundSlabGeneration = gen
        }
    }

    /// Encodes `q4n_resolve_expert_slots` (single-row) or `q4n_resolve_expert_slots_rows`
    /// (multi-row) for `layerIndex`, reading `hitChain.resolveParamsOffset(layer: layerIndex)`.
    func encodeResolveSlots(
        _ encoder: MTLComputeCommandEncoder,
        layerIndex: Int,
        multiRow: Bool,
        gate: UnsafeMutablePointer<Qwen4IndirectDispatchGate>?
    ) {
        let layer = layers[layerIndex]
        let idsRef: Qwen4NativeLayer.Ref
        let outRef: Qwen4NativeLayer.Ref
        let pipelineName: String
        if multiRow {
            let r = layer.rows!
            idsRef = r.ref(r.layout.ids)
            outRef = r.ref(r.layout.entries)
            pipelineName = "q4n_resolve_expert_slots_rows"
        } else {
            idsRef = layer.ids
            outRef = layer.slots
            pipelineName = "q4n_resolve_expert_slots"
        }
        encoder.setComputePipelineState(layer.pipelines[pipelineName]!)
        encoder.setBuffer(idsRef.buffer, offset: idsRef.offset, index: 0)
        encoder.setBuffer(hitChain.slotTableBuffer, offset: 0, index: 1)
        encoder.setBuffer(outRef.buffer, offset: outRef.offset, index: 2)
        encoder.setBuffer(hitChain.controlBuffer, offset: 0, index: 3)
        encoder.setBuffer(hitChain.controlBuffer, offset: hitChain.templateArgsOffset, index: 4)
        encoder.setBuffer(hitChain.controlBuffer, offset: hitChain.activeArgsOffset, index: 5)
        encoder.setBuffer(
            hitChain.controlBuffer, offset: hitChain.resolveParamsOffset(layer: layerIndex), index: 6)
        let groups = MTLSize(width: 1, height: 1, depth: 1)
        let threads = MTLSize(width: 32, height: 1, depth: 1)
        if let gate {
            gate.pointee.dispatch(encoder, groups: groups, threads: threads)
        } else {
            encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threads)
        }
    }

    private func runHeld(
        experts: Qwen4NativeHeldExperts, trace: ((Qwen4HeldGatherEvent) -> Void)?, split: Int,
        clock: Qwen4PassClock,
        embedEncode: ((MTLComputeCommandEncoder) -> Void)? = nil,
        pleEncode: ((MTLComputeCommandEncoder, UnsafeMutablePointer<Qwen4IndirectDispatchGate>?) -> Void)? = nil,
        ple: (Int) throws -> Qwen4PLE.State, pleState: inout Qwen4PLE.State
    ) throws -> HeldWalk {
        for layer in layers { try layer.checkReady() }
        // A profiled step times its profiled layers' dispatches each alone.
        let splits = overlapsMissedReads && profiling == nil
        let guesses = prefetchesGuesses && profiling == nil
        if profiling == nil, !guesses, let heldPool = experts.heldSlabPool,
            heldPool.width <= Int(Int16.max),
            layers.allSatisfy({ $0.shape.topK <= 8 && $0.shape.experts == layers[0].shape.experts })
        {
            return try runHeldHitChain(
                experts: experts, heldPool: heldPool, splits: splits, trace: trace, split: split,
                clock: clock, embedEncode: embedEncode, pleEncode: pleEncode, ple: ple,
                pleState: &pleState)
        }
        // Where the time between buffers goes, outside a profiled step.
        let timeline = profiling == nil ? WalkTimeline() : nil
        // Buffers chained by the walk's event, each encoded ahead where it can
        // be. Disabled when overlapping missed reads so speculative whole-back
        // buffers are not encoded and discarded uncommitted, and disabled on
        // non-resident flash-bypass (`F_NOCACHE`) runs where blocking storage
        // reads between chained event waits depress GPU DVFS residency.
        let chains = profiling == nil && !guesses && !splits && !experts.expertsBypassFileCache
        var walk = HeldWalk()
        // The back still to encode, and the leases of the slots it reads:
        // the whole back, or, once its hits ran, the routed experts at
        // `misses` (indices into the layer's routed experts) and the rest.
        var pending: (layer: Qwen4NativeLayer, operand: Qwen4ExpertOperand, misses: [Int]?)?
        // The held experts' lease while a layer's misses are read.
        var launched: Qwen4ExpertOperand?
        // Every buffer a chained walk committed, the held experts' ones
        // included: their GPU times and status are read at the end.
        var committed = [MTLCommandBuffer]()
        // Strong retention for expert stacks/buffers read by an in-flight
        // `launchedHits` unretained command buffer across a subsequent
        // `bindExperts(rest.stacks)` call, released only after GPU completion.
        var inFlightHitsRetention = [(operand: Qwen4ExpertOperand?, buffers: [MTLBuffer], arrays: [MLXArray])]()
        // Order-event value signaled by `launchedHits` when buffers are
        // untracked, waited on by the misses back command buffer.
        var pendingHitsSignal: UInt64?
        /// A chained buffer encoded, not committed: the back of `back` (whole,
        /// or the misses at `misses`) over the slab `bound`, and `front`.
        struct Ahead {
            let buffer: MTLCommandBuffer
            let value: UInt64
            let back: Qwen4NativeLayer
            let misses: [Int]?
            let front: Qwen4NativeLayer?
            let bound: ObjectIdentifier
            let waitEventValue: UInt64?
        }
        var ahead: Ahead?
        defer {
            // A lease is given back only once nothing on the GPU reads it.
            for buffer in committed { buffer.waitUntilCompleted() }
            launchedHits?.waitUntilCompleted()
            launchedHits = nil
            inFlightHitsRetention.removeAll()
            launched?.complete()
            pending?.operand.complete()
        }
        /// Once the command buffer with the back has run: the hits' buffer,
        /// committed before it, waited for (a chained walk reads it at the
        /// end: the back's buffer, which ran after it, read what it wrote),
        /// and the back's leases given back.
        func settle() throws {
            pendingHitsSignal = nil
            if let hits = launchedHits {
                launchedHits = nil
                if !chains {
                    hits.waitUntilCompleted()
                    inFlightHitsRetention.removeAll()
                    clock.timings.layerGPUSeconds += hits.gpuEndTime - hits.gpuStartTime
                    if let error = hits.error {
                        throw Qwen4Error.operatorInput("native decode: the held experts' command buffer failed: \(error)")
                    }
                }
            }
            // The back's slots were read: they may take other experts now.
            pending?.operand.complete()
            pending = nil
        }
        /// The front after layer `index`'s back in the walk's buffer: the
        /// next layer's, except where the PLE addition comes between.
        func front(after index: Int) -> Qwen4NativeLayer? {
            index + 1 < layers.count && index + 1 != split ? layers[index + 1] : nil
        }
        /// A buffer of `encode`'s dispatches that signals the walk's next
        /// value at its end; nil where Metal gives no buffer or encoder.
        func chained(
            waitEventValue: UInt64? = nil, _ encode: (MTLComputeCommandEncoder) -> Void
        ) -> (buffer: MTLCommandBuffer, value: UInt64)? {
            guard let buffer = kernels.makeCommandBuffer() else { return nil }
            if let waitEventValue, let event = kernels.orderEvent {
                buffer.encodeWaitForEvent(event, value: waitEventValue)
            }
            guard let encoder = kernels.makeComputeEncoder(on: buffer) else { return nil }
            encode(encoder)
            encoder.endEncoding()
            walkValue += 1
            buffer.encodeSignalEvent(walkEvent, value: walkValue)
            return (buffer, walkValue)
        }
        /// Encodes the buffer the walk will need next if `back`'s slab stays
        /// bound: `back`'s back (whole, or its misses) and `front`.
        func encodeAhead(
            back: Qwen4NativeLayer, misses: [Int]?, front: Qwen4NativeLayer?,
            waitEventValue: UInt64? = nil
        ) {
            ahead = nil
            guard let bound = back.boundExpertsKey else { return }
            guard
                let made = chained(waitEventValue: waitEventValue, { encoder in
                    encodeBack((back, misses), encoder)
                    if let front {
                        kernels.barrier(encoder)
                        front.encode(encoder, only: nil, part: .front)
                    }
                })
            else { return }
            ahead = Ahead(
                buffer: made.buffer, value: made.value, back: back, misses: misses, front: front,
                bound: bound, waitEventValue: waitEventValue)
            timeline?.mark(\.aheadSeconds)
        }
        /// Waits for the walk's event to reach `value`, which `buffer`
        /// signals at its end, or for the buffer (or an in-flight `launchedHits`
        /// command buffer it waits on) to fail.
        func wait(for buffer: MTLCommandBuffer, value: UInt64) throws {
            while !walkEvent.wait(untilSignaledValue: value, timeoutMS: 100) {
                // A failed buffer signals nothing.
                if buffer.status == .error || buffer.status == .completed { break }
                if let hits = launchedHits, hits.status == .error {
                    throw Qwen4Error.operatorInput(
                        "native decode: the held experts' command buffer failed: "
                            + "\(hits.error.map { "\($0)" } ?? "unknown error")")
                }
            }
            if let error = buffer.error {
                throw Qwen4Error.operatorInput("native layer: the command buffer failed: \(error)")
            }
        }
        /// The back and front in the buffer encoded ahead if it is that one,
        /// over the slab bound now, else in one encoded now; committed and
        /// waited for, with the buffer after it (`next`'s whole back and
        /// front) encoded while it runs.
        func submitChained(
            back: (layer: Qwen4NativeLayer, misses: [Int]?)?, front: Qwen4NativeLayer?,
            next: (back: Qwen4NativeLayer, front: Qwen4NativeLayer?)?,
            between: ((MTLComputeCommandEncoder) -> Void)? = nil
        ) throws {
            let made: (buffer: MTLCommandBuffer, value: UInt64)
            let waitValue = pendingHitsSignal
            if between == nil, let encoded = ahead, let back, encoded.back === back.layer,
                encoded.misses == back.misses,
                encoded.front === front, encoded.bound == back.layer.boundExpertsKey,
                encoded.waitEventValue == waitValue
            {
                made = (encoded.buffer, encoded.value)
                walk.ahead += 1
            } else {
                guard
                    let now = chained(waitEventValue: waitValue, { encoder in
                        if let back {
                            encodeBack(back, encoder)
                            if between != nil || front != nil { kernels.barrier(encoder) }
                        }
                        if let between {
                            between(encoder)
                            if front != nil { kernels.barrier(encoder) }
                        }
                        front?.encode(encoder, only: nil, part: .front)
                    })
                else { throw Qwen4Error.operatorInput("native decode: no command buffer or encoder") }
                made = now
                timeline?.mark(\.encodeSeconds)
            }
            ahead = nil
            if let timeline { timeline.commit(made.buffer) } else { made.buffer.commit() }
            committed.append(made.buffer)
            if let next { encodeAhead(back: next.back, misses: nil, front: next.front) }
            try clock.time(\.layerEvalSeconds) { try wait(for: made.buffer, value: made.value) }
            timeline?.woke(made.buffer)
            clock.timings.layerWaits += 1
            try settle()
            timeline?.mark(\.settleSeconds)
        }
        func encodeBack(_ back: (layer: Qwen4NativeLayer, misses: [Int]?), _ encoder: MTLComputeCommandEncoder) {
            if let misses = back.misses {
                back.layer.encodeHeldMisses(encoder, routed: misses, partials: partials)
            } else {
                back.layer.encode(encoder, only: nil, part: .back)
            }
        }
        func submit(
            back: (layer: Qwen4NativeLayer, misses: [Int]?)?, front: Qwen4NativeLayer?,
            next: (back: Qwen4NativeLayer, front: Qwen4NativeLayer?)? = nil,
            between: ((MTLComputeCommandEncoder) -> Void)? = nil
        ) throws {
            if chains {
                try submitChained(back: back, front: front, next: next, between: between)
                return
            }
            if (back != nil && back!.misses != nil) || between != nil {
                try submitOne(clock: clock, timeline: timeline, waitEventValue: pendingHitsSignal) { encoder in
                    if let back {
                        encodeBack(back, encoder)
                        if between != nil || front != nil { kernels.barrier(encoder) }
                    }
                    if let between {
                        between(encoder)
                        if front != nil { kernels.barrier(encoder) }
                    }
                    front?.encode(encoder, only: nil, part: .front)
                }
            } else {
                var work = [(layer: Qwen4NativeLayer, part: Qwen4NativeLayer.Part)]()
                if let back { work.append((back.layer, .back)) }
                if let front { work.append((front, .front)) }
                if let timeline {
                    try submitOne(clock: clock, timeline: timeline) { encoder in
                        for (index, (layer, part)) in work.enumerated() {
                            if index > 0 { kernels.barrier(encoder) }
                            layer.encode(encoder, only: nil, part: part)
                        }
                    }
                } else {
                    try self.submit(work, clock: clock)
                }
            }
            try settle()
            timeline?.mark(\.settleSeconds)
        }
        /// The back, if any, and layer `index`'s guess in one command buffer,
        /// the layer's front in a second, both committed; the guesses are
        /// staged between the waits for the two.
        func submitGuessing(
            back: (layer: Qwen4NativeLayer, misses: [Int]?)?, index: Int,
            between: ((MTLComputeCommandEncoder) -> Void)? = nil
        ) throws {
            let layer = layers[index]
            guard let first = kernels.makeCommandBuffer(), let second = kernels.makeCommandBuffer()
            else { throw Qwen4Error.operatorInput("native decode: no command buffer") }
            if let waitValue = pendingHitsSignal, let event = kernels.orderEvent {
                first.encodeWaitForEvent(event, value: waitValue)
            }
            guard let encoder = kernels.makeComputeEncoder(on: first) else {
                throw Qwen4Error.operatorInput("native decode: no compute encoder")
            }
            if let back {
                encodeBack(back, encoder)
                kernels.barrier(encoder)
            }
            if let between {
                between(encoder)
                kernels.barrier(encoder)
            }
            layer.encodeGuess(encoder, into: self.guesses, layout: guessLayout)
            encoder.endEncoding()
            if let event = kernels.orderEvent {
                let orderValue = kernels.nextOrderEventValue()
                first.encodeSignalEvent(event, value: orderValue)
                second.encodeWaitForEvent(event, value: orderValue)
            }
            if let gate = frontGateForTesting {
                frontGateValue += 1
                second.encodeWaitForEvent(gate, value: frontGateValue)
            }
            guard let frontEncoder = kernels.makeComputeEncoder(on: second) else {
                throw Qwen4Error.operatorInput("native decode: no compute encoder")
            }
            layer.encode(frontEncoder, only: nil, part: .front)
            frontEncoder.endEncoding()
            timeline?.mark(\.encodeSeconds)
            if let timeline {
                timeline.commit(first)
                timeline.commit(second)
            } else {
                first.commit()
                second.commit()
            }
            // Whatever happens between, the front is waited for before the
            // walk goes on or throws: its buffers are the walk's.
            var failure: Error?
            clock.time(\.layerEvalSeconds) { first.waitUntilCompleted() }
            timeline?.woke(first)
            clock.timings.layerGPUSeconds += first.gpuEndTime - first.gpuStartTime
            clock.timings.layerWaits += 1
            do {
                if let error = first.error {
                    throw Qwen4Error.operatorInput("native decode: a command buffer failed: \(error)")
                }
                let guessed = layer.guessedExperts(in: self.guesses, layout: guessLayout)
                let ahead = second.status != .completed
                timeline?.mark(\.routingSeconds)
                try experts.stage(unit: Qwen4Manifest.layerUnit(index), experts: guessed)
                timeline?.mark(\.prefetchSeconds)
                walk.guessed += 1
                if ahead { walk.led += 1 }
                try settle()
                timeline?.mark(\.settleSeconds)
            } catch {
                failure = error
                // A test's gate the stage did not open would hold the front.
                frontGateForTesting?.signaledValue = frontGateValue
            }
            clock.time(\.layerEvalSeconds) { second.waitUntilCompleted() }
            timeline?.woke(second)
            clock.timings.layerGPUSeconds += second.gpuEndTime - second.gpuStartTime
            clock.timings.layerWaits += 1
            if let failure { throw failure }
            if let error = second.error {
                throw Qwen4Error.operatorInput("native decode: a command buffer failed: \(error)")
            }
        }
        func slots(_ operand: Qwen4ExpertOperand, _ ids: [Int], at indices: [Int], layer: Int) throws -> [Int32] {
            try indices.map {
                guard let slot = operand.slot[ids[$0]] else {
                    throw Qwen4Error.operatorInput("native decode: expert \(ids[$0]) of layer \(layer) has no slot")
                }
                return slot
            }
        }
        for (index, layer) in layers.enumerated() {
            try autoreleasepool {
                let back = pending.map { ($0.layer, $0.misses) }
                let prefixEncode: ((MTLComputeCommandEncoder) -> Void)? = (index == 0) ? embedEncode : nil
                if index == split {
                    if let pleEncode {
                        // Fuse layer[split - 1].back + native PLE + layer[split].front in one CB.
                        let directPLE: (MTLComputeCommandEncoder) -> Void = { pleEncode($0, nil) }
                        if guesses {
                            try submitGuessing(back: back, index: index, between: directPLE)
                        } else {
                            try submit(
                                back: back, front: layer, next: (layer, front(after: index)),
                                between: directPLE)
                        }
                    } else {
                        // The PLE addition reads the previous layer's finished output.
                        try submit(back: back, front: nil)
                        pleState = try ple(index)
                        timeline?.mark(\.pleSeconds)
                        if guesses {
                            try submitGuessing(back: nil, index: index)
                        } else {
                            try submit(back: nil, front: layer, next: (layer, front(after: index)))
                        }
                    }
                } else if guesses {
                    try submitGuessing(back: back, index: index, between: prefixEncode)
                } else {
                    try submit(
                        back: back, front: layer, next: (layer, front(after: index)),
                        between: prefixEncode)
                }
                let unit = Qwen4Manifest.layerUnit(index)
                let ids = layer.routedExperts
                let union = Array(Set(ids)).sorted()
                let every = Array(ids.indices)
                timeline?.mark(\.routingSeconds)
                // The pool's own waits are charged to `expertWaitSeconds`.
                try experts.prefetch(unit: unit, experts: union)
                timeline?.mark(\.prefetchSeconds)
                guard splits else {
                    let operand = try experts.operand(
                        unit: unit, experts: union, profile: nil, clock: clock, prefetched: true)
                    timeline?.mark(\.operandSeconds)
                    pending = (layer, operand, nil)
                    try layer.bindExperts(operand.stacks)
                    layer.setSlots(try slots(operand, ids, at: every, layer: index))
                    timeline?.mark(\.bindSeconds)
                    return
                }
                guard let acquired = try experts.heldOperand(unit: unit, experts: union, clock: clock) else {
                    throw Qwen4Error.operatorInput("native decode: an overlap of expert reads without a held pool")
                }
                timeline?.mark(\.operandSeconds)
                if acquired.pending.isEmpty, let ready = acquired.ready {
                    trace?(.allHeld(unit: unit, experts: union))
                    pending = (layer, ready, nil)
                    try layer.bindExperts(ready.stacks)
                    layer.setSlots(try slots(ready, ids, at: every, layer: index))
                    timeline?.mark(\.bindSeconds)
                    return
                }
                launched = acquired.ready
                let missing = Set(acquired.pending)
                let hits = every.filter { !missing.contains(ids[$0]) }
                let misses = every.filter { missing.contains(ids[$0]) }
                if let ready = acquired.ready {
                    try layer.bindExperts(ready.stacks)
                    layer.setSlots(try slots(ready, ids, at: hits, layer: index), at: hits)
                }
                timeline?.mark(\.bindSeconds)
                guard let commandBuffer = kernels.makeCommandBuffer(),
                    let encoder = kernels.makeComputeEncoder(on: commandBuffer)
                else { throw Qwen4Error.operatorInput("native decode: no command buffer") }
                layer.encodeHeldHits(encoder, routed: hits, partials: partials)
                encoder.endEncoding()
                let hitsSignal: UInt64?
                if let event = kernels.orderEvent {
                    let v = kernels.nextOrderEventValue()
                    commandBuffer.encodeSignalEvent(event, value: v)
                    hitsSignal = v
                } else {
                    hitsSignal = nil
                }
                pendingHitsSignal = hitsSignal
                let retainedHits = layer.retainBoundExperts()
                inFlightHitsRetention.append((acquired.ready, retainedHits.buffers, retainedHits.arrays))
                commandBuffer.commit()
                timeline?.committed(commandBuffer, \.hitsSeconds)
                launchedHits = commandBuffer
                if chains { committed.append(commandBuffer) }
                walk.overlapped += 1
                trace?(.launched(unit: unit, hits: union.filter { !missing.contains($0) }, misses: acquired.pending))
                if chains {
                    encodeAhead(
                        back: layer, misses: misses, front: front(after: index),
                        waitEventValue: hitsSignal)
                }
                let rest = try experts.operand(
                    unit: unit, experts: acquired.pending, profile: nil, clock: clock, prefetched: true)
                timeline?.mark(\.operandSeconds)
                var slot = acquired.ready?.slot ?? [:]
                slot.merge(rest.slot) { _, missed in missed }
                pending = (
                    layer,
                    Qwen4ExpertOperand(
                        stacks: rest.stacks, slot: slot, leases: (acquired.ready?.leases ?? []) + rest.leases),
                    misses
                )
                launched = nil
                try layer.bindExperts(rest.stacks)
                layer.setSlots(try slots(rest, ids, at: misses, layer: index), at: misses)
                timeline?.mark(\.bindSeconds)
            }
        }
        try submit(back: pending.map { ($0.layer, $0.misses) }, front: nil)
        for buffer in committed {
            buffer.waitUntilCompleted()
            clock.timings.layerGPUSeconds += buffer.gpuEndTime - buffer.gpuStartTime
            if let error = buffer.error {
                throw Qwen4Error.operatorInput("native decode: a command buffer failed: \(error)")
            }
        }
        inFlightHitsRetention.removeAll()
        walk.gaps = timeline?.finish() ?? Qwen4WalkGaps()
        walk.gaps.aheadBuffers = walk.ahead
        return walk
    }

    /// Single-row GPU hit-chain walk over a real ``Qwen4ExpertSlabPool``:
    /// resolves SLRU slab hits on the GPU (`q4n_resolve_expert_slots`) and
    /// chains consecutive 100%-hit layers inside a single command buffer and
    /// single compute encoder with zero host syncs between hit layers.
    private func runHeldHitChain(
        experts: Qwen4NativeHeldExperts,
        heldPool: Qwen4ExpertSlabPool,
        splits: Bool,
        trace: ((Qwen4HeldGatherEvent) -> Void)?,
        split: Int,
        clock: Qwen4PassClock,
        embedEncode: ((MTLComputeCommandEncoder) -> Void)?,
        pleEncode: ((MTLComputeCommandEncoder, UnsafeMutablePointer<Qwen4IndirectDispatchGate>?) -> Void)?,
        ple: (Int) throws -> Qwen4PLE.State,
        pleState: inout Qwen4PLE.State
    ) throws -> HeldWalk {
        try prepareHitChain(pool: heldPool)
        let timeline = WalkTimeline()
        let usesWalkEvent = !splits && !experts.expertsBypassFileCache
        var committed = [MTLCommandBuffer]()
        var walk = HeldWalk()
        var pending: (layer: Qwen4NativeLayer, operand: Qwen4ExpertOperand, misses: [Int]?)?
        var launched: Qwen4ExpertOperand?
        var inFlightHitsRetention = [(operand: Qwen4ExpertOperand?, buffers: [MTLBuffer], arrays: [MLXArray])]()
        var pendingHitsSignal: UInt64?
        defer {
            for buffer in committed { buffer.waitUntilCompleted() }
            launchedHits?.waitUntilCompleted()
            launchedHits = nil
            inFlightHitsRetention.removeAll()
            launched?.complete()
            pending?.operand.complete()
        }
        func waitForEvent(_ buffer: MTLCommandBuffer, value: UInt64) throws {
            while !walkEvent.wait(untilSignaledValue: value, timeoutMS: 100) {
                if buffer.status == .error || buffer.status == .completed { break }
            }
            if let error = buffer.error {
                throw Qwen4Error.operatorInput("native decode: the hit-chain command buffer failed: \(error)")
            }
        }
        func settle() throws {
            pendingHitsSignal = nil
            if let hits = launchedHits {
                launchedHits = nil
                hits.waitUntilCompleted()
                inFlightHitsRetention.removeAll()
                clock.timings.layerGPUSeconds += hits.gpuEndTime - hits.gpuStartTime
                if let error = hits.error {
                    throw Qwen4Error.operatorInput("native decode: the held experts' command buffer failed: \(error)")
                }
            }
            pending?.operand.complete()
            pending = nil
        }
        func encodeBack(_ back: (layer: Qwen4NativeLayer, misses: [Int]?), _ encoder: MTLComputeCommandEncoder) {
            if let misses = back.misses {
                back.layer.encodeHeldMisses(encoder, routed: misses, partials: partials)
            } else {
                back.layer.encode(encoder, only: nil, part: .back)
            }
        }
        func slots(_ operand: Qwen4ExpertOperand, _ ids: [Int], at indices: [Int], layer: Int) throws -> [Int32] {
            try indices.map {
                guard let slot = operand.slot[ids[$0]] else {
                    throw Qwen4Error.operatorInput("native decode: expert \(ids[$0]) of layer \(layer) has no slot")
                }
                return slot
            }
        }
        let fuseNativePLE = (pleEncode != nil)
        let expertStride = layers[0].shape.experts
        var index = 0
        while index < layers.count {
            try autoreleasepool {
                if !fuseNativePLE && index == split {
                    if let back = pending.map({ ($0.layer, $0.misses) }) {
                        try submitOne(clock: clock, timeline: timeline, waitEventValue: pendingHitsSignal) { encoder in
                            encodeBack(back, encoder)
                        }
                        try settle()
                        timeline.mark(\.settleSeconds)
                    }
                    pleState = try ple(index)
                    timeline.mark(\.pleSeconds)
                }
                let missIndex: Int
                if singleHitChainWindow.isBypassed {
                    singleHitChainWindow.consumeBypassLayer()
                    guard let commandBuffer = kernels.makeCommandBuffer() else {
                        throw Qwen4Error.operatorInput("native decode: no command buffer")
                    }
                    if let waitValue = pendingHitsSignal, let event = kernels.orderEvent {
                        commandBuffer.encodeWaitForEvent(event, value: waitValue)
                    }
                    guard let encoder = kernels.makeComputeEncoder(on: commandBuffer) else {
                        throw Qwen4Error.operatorInput("native decode: no compute encoder")
                    }
                    if let back = pending.map({ ($0.layer, $0.misses) }) {
                        encodeBack(back, encoder)
                        kernels.barrier(encoder)
                    }
                    if index == 0, let embedEncode {
                        embedEncode(encoder)
                        kernels.barrier(encoder)
                    }
                    if index == split && fuseNativePLE, let pleEncode {
                        pleEncode(encoder, nil)
                        kernels.barrier(encoder)
                    }
                    layers[index].encode(encoder, only: nil, part: .front)
                    encoder.endEncoding()
                    if usesWalkEvent {
                        walkValue += 1
                        let signalValue = walkValue
                        commandBuffer.encodeSignalEvent(walkEvent, value: signalValue)
                        timeline.mark(\.encodeSeconds)
                        try clock.time(\.layerEvalSeconds) {
                            timeline.commit(commandBuffer)
                            committed.append(commandBuffer)
                            try waitForEvent(commandBuffer, value: signalValue)
                        }
                        timeline.woke(commandBuffer)
                    } else {
                        timeline.mark(\.encodeSeconds)
                        clock.time(\.layerEvalSeconds) {
                            timeline.commit(commandBuffer)
                            commandBuffer.waitUntilCompleted()
                        }
                        timeline.woke(commandBuffer)
                        if let error = commandBuffer.error {
                            throw Qwen4Error.operatorInput("native decode: a command buffer failed: \(error)")
                        }
                        clock.timings.layerGPUSeconds += commandBuffer.gpuEndTime - commandBuffer.gpuStartTime
                    }
                    clock.timings.layerWaits += 1
                    try settle()
                    timeline.mark(\.settleSeconds)
                    missIndex = index
                } else {
                    let batchStart = index
                    var desiredEnd = Swift.min(layers.count, batchStart + singleHitChainWindow.size)
                    if !fuseNativePLE && batchStart < split {
                        desiredEnd = Swift.min(desiredEnd, split)
                    }
                    guard let batchPin = heldPool.beginGPUBatch(layers: batchStart..<desiredEnd) else {
                        throw Qwen4Error.operatorInput(
                            "native hit-chain: failed to pin held slabs for layers \(batchStart)..<\(desiredEnd)")
                    }
                    var activePin: ExpertSlabPool.GPUBatchPin? = batchPin
                    defer { activePin?.releaseWithoutHits() }

                    guard let commandBuffer = kernels.makeCommandBuffer() else {
                        throw Qwen4Error.operatorInput("native decode: no command buffer")
                    }
                    if let waitValue = pendingHitsSignal, let event = kernels.orderEvent {
                        commandBuffer.encodeWaitForEvent(event, value: waitValue)
                    }
                    guard let encoder = kernels.makeComputeEncoder(on: commandBuffer) else {
                        throw Qwen4Error.operatorInput("native decode: no compute encoder")
                    }
                    hitChain.resetControl()
                    var gate = hitChain.makeGate()
                    var encodedEnd = batchStart
                    var pendingEnable: (layer: Int, start: Int)?

                    for L in batchStart..<desiredEnd {
                        let layer = layers[L]
                        let isSplit = (L == split && fuseNativePLE)
                        if L > batchStart {
                            let need = Qwen4NativeHitChain.maxDispatchesPerLayer(
                                isSparseAttention: layer.kind == .sparseAttention, rows: 1, includesPLE: isSplit)
                            if gate.remaining < need { break }
                        }
                        if L == batchStart {
                            if let back = pending.map({ ($0.layer, $0.misses) }) {
                                encodeBack(back, encoder)
                                kernels.barrier(encoder)
                            }
                            if L == 0, let embedEncode {
                                embedEncode(encoder)
                                kernels.barrier(encoder)
                            }
                            if isSplit, let pleEncode {
                                pleEncode(encoder, nil)
                                kernels.barrier(encoder)
                            }
                            layer.encode(encoder, only: nil, part: .front)
                            kernels.barrier(encoder)
                            encodeResolveSlots(encoder, layerIndex: L, multiRow: false, gate: nil)
                            encoder.memoryBarrier(scope: .buffers)
                            let enableStart = gate.count
                            layer.encode(encoder, only: nil, part: .back, gate: &gate)
                            pendingEnable = (L, enableStart)
                        } else {
                            kernels.barrier(encoder)
                            if isSplit, let pleEncode {
                                pleEncode(encoder, &gate)
                                kernels.barrier(encoder)
                            }
                            layer.encode(encoder, only: nil, part: .front, gate: &gate)
                            kernels.barrier(encoder)
                            encodeResolveSlots(encoder, layerIndex: L, multiRow: false, gate: &gate)
                            if let prev = pendingEnable {
                                hitChain.writeResolveParams(
                                    Qwen4NativeHitChain.ResolveParams(
                                        layerIndex: Int32(prev.layer),
                                        expertStride: Int32(expertStride),
                                        rows: 1,
                                        topK: Int32(layers[prev.layer].shape.topK),
                                        enableStart: Int32(prev.start),
                                        enableCount: Int32(gate.count - prev.start)),
                                    layer: prev.layer)
                            }
                            encoder.memoryBarrier(scope: .buffers)
                            let enableStart = gate.count
                            layer.encode(encoder, only: nil, part: .back, gate: &gate)
                            pendingEnable = (L, enableStart)
                        }
                        encodedEnd = L + 1
                    }
                    if let last = pendingEnable {
                        hitChain.writeResolveParams(
                            Qwen4NativeHitChain.ResolveParams(
                                layerIndex: Int32(last.layer),
                                expertStride: Int32(expertStride),
                                rows: 1,
                                topK: Int32(layers[last.layer].shape.topK),
                                enableStart: Int32(last.start),
                                enableCount: Int32(gate.count - last.start)),
                            layer: last.layer)
                    }
                    hitChain.zeroActiveArgs(count: gate.count)
                    encoder.endEncoding()
                    if usesWalkEvent {
                        walkValue += 1
                        let signalValue = walkValue
                        commandBuffer.encodeSignalEvent(walkEvent, value: signalValue)
                        timeline.mark(\.encodeSeconds)
                        try clock.time(\.layerEvalSeconds) {
                            timeline.commit(commandBuffer)
                            committed.append(commandBuffer)
                            try waitForEvent(commandBuffer, value: signalValue)
                        }
                        timeline.woke(commandBuffer)
                    } else {
                        timeline.mark(\.encodeSeconds)
                        clock.time(\.layerEvalSeconds) {
                            timeline.commit(commandBuffer)
                            commandBuffer.waitUntilCompleted()
                        }
                        timeline.woke(commandBuffer)
                        if let error = commandBuffer.error {
                            throw Qwen4Error.operatorInput("native decode: the hit-chain command buffer failed: \(error)")
                        }
                        clock.timings.layerGPUSeconds += commandBuffer.gpuEndTime - commandBuffer.gpuStartTime
                    }
                    clock.timings.layerWaits += 1
                    try settle()
                    timeline.mark(\.settleSeconds)

                    let ctrl = hitChain.readControl()
                    let encodedCount = encodedEnd - batchStart
                    let stopped = ctrl.stopped != 0
                    let hitEnd: Int
                    if stopped {
                        let missLayer = Int(ctrl.stoppedLayer)
                        guard missLayer >= batchStart && missLayer < encodedEnd else {
                            throw Qwen4Error.operatorInput(
                                "native decode hit-chain: invalid stoppedLayer \(missLayer) for \(batchStart)..<\(encodedEnd)")
                        }
                        hitEnd = missLayer
                    } else {
                        guard Int(ctrl.completedLayers) == encodedCount else {
                            throw Qwen4Error.operatorInput(
                                "native decode hit-chain: completed \(ctrl.completedLayers) of \(encodedCount) layers")
                        }
                        hitEnd = encodedEnd
                    }
                    singleHitChainWindow.record(
                        encoded: encodedCount, completed: hitEnd - batchStart, stopped: stopped)

                    var completedHits = [(layer: Int, experts: [Int])]()
                    completedHits.reserveCapacity(hitEnd - batchStart)
                    for L in batchStart..<hitEnd {
                        let ids = layers[L].routedExperts
                        let union = Array(Set(ids)).sorted()
                        completedHits.append((L, union))
                        if splits {
                            trace?(.allHeld(unit: Qwen4Manifest.layerUnit(L), experts: union))
                        }
                    }
                    batchPin.complete(recordingHits: completedHits)
                    activePin = nil
                    timeline.mark(\.routingSeconds)

                    if !stopped {
                        index = encodedEnd
                        return
                    }
                    missIndex = hitEnd
                }

                // Handle the miss (or bypassed) layer at `missIndex` (its front has
                // already run and its intermediates are intact in `workspace`).
                let layer = layers[missIndex]
                let unit = Qwen4Manifest.layerUnit(missIndex)
                let ids = layer.routedExperts
                let union = Array(Set(ids)).sorted()
                let every = Array(ids.indices)
                timeline.mark(\.routingSeconds)
                try experts.prefetch(unit: unit, experts: union)
                timeline.mark(\.prefetchSeconds)
                if !splits {
                    let operand = try experts.operand(
                        unit: unit, experts: union, profile: nil, clock: clock, prefetched: true)
                    timeline.mark(\.operandSeconds)
                    pending = (layer, operand, nil)
                    try layer.bindExperts(operand.stacks)
                    layer.setSlots(try slots(operand, ids, at: every, layer: missIndex))
                    timeline.mark(\.bindSeconds)
                } else {
                    guard let acquired = try experts.heldOperand(unit: unit, experts: union, clock: clock) else {
                        throw Qwen4Error.operatorInput("native decode: an overlap of expert reads without a held pool")
                    }
                    timeline.mark(\.operandSeconds)
                    if acquired.pending.isEmpty, let ready = acquired.ready {
                        trace?(.allHeld(unit: unit, experts: union))
                        pending = (layer, ready, nil)
                        try layer.bindExperts(ready.stacks)
                        layer.setSlots(try slots(ready, ids, at: every, layer: missIndex))
                        timeline.mark(\.bindSeconds)
                    } else {
                        launched = acquired.ready
                        let missing = Set(acquired.pending)
                        let hits = every.filter { !missing.contains(ids[$0]) }
                        let misses = every.filter { missing.contains(ids[$0]) }
                        if let ready = acquired.ready {
                            try layer.bindExperts(ready.stacks)
                            layer.setSlots(try slots(ready, ids, at: hits, layer: missIndex), at: hits)
                        }
                        timeline.mark(\.bindSeconds)
                        guard let hitsCB = kernels.makeCommandBuffer(),
                            let hitsEnc = kernels.makeComputeEncoder(on: hitsCB)
                        else { throw Qwen4Error.operatorInput("native decode: no command buffer") }
                        layer.encodeHeldHits(hitsEnc, routed: hits, partials: partials)
                        hitsEnc.endEncoding()
                        if let event = kernels.orderEvent {
                            let v = kernels.nextOrderEventValue()
                            hitsCB.encodeSignalEvent(event, value: v)
                            pendingHitsSignal = v
                        } else {
                            pendingHitsSignal = nil
                        }
                        let retainedHits = layer.retainBoundExperts()
                        inFlightHitsRetention.append((acquired.ready, retainedHits.buffers, retainedHits.arrays))
                        hitsCB.commit()
                        timeline.committed(hitsCB, \.hitsSeconds)
                        launchedHits = hitsCB
                        walk.overlapped += 1
                        trace?(.launched(unit: unit, hits: union.filter { !missing.contains($0) }, misses: acquired.pending))
                        let rest = try experts.operand(
                            unit: unit, experts: acquired.pending, profile: nil, clock: clock, prefetched: true)
                        timeline.mark(\.operandSeconds)
                        var slotMap = acquired.ready?.slot ?? [:]
                        slotMap.merge(rest.slot) { _, missed in missed }
                        pending = (
                            layer,
                            Qwen4ExpertOperand(
                                stacks: rest.stacks, slot: slotMap,
                                leases: (acquired.ready?.leases ?? []) + rest.leases),
                            misses
                        )
                        launched = nil
                        try layer.bindExperts(rest.stacks)
                        layer.setSlots(try slots(rest, ids, at: misses, layer: missIndex), at: misses)
                        timeline.mark(\.bindSeconds)
                    }
                }
                index = missIndex + 1
            }
        }
        if let back = pending.map({ ($0.layer, $0.misses) }) {
            try submitOne(clock: clock, timeline: timeline, waitEventValue: pendingHitsSignal) { encoder in
                encodeBack(back, encoder)
            }
            try settle()
            timeline.mark(\.settleSeconds)
        }
        for buffer in committed {
            buffer.waitUntilCompleted()
            clock.timings.layerGPUSeconds += buffer.gpuEndTime - buffer.gpuStartTime
            if let error = buffer.error {
                throw Qwen4Error.operatorInput("native decode: the hit-chain command buffer failed: \(error)")
            }
        }
        committed.removeAll()
        inFlightHitsRetention.removeAll()
        walk.gaps = timeline.finish()
        walk.gaps.aheadBuffers = 0
        return walk
    }

    /// What a held walk did: the layers that ran their back in two stages
    /// (``overlapsMissedReads``), the layers whose guesses were staged, and
    /// of them those whose front had not finished when they were
    /// (``prefetchesGuesses``); and where its time between buffers went.
    struct HeldWalk {
        var overlapped = 0
        var guessed = 0
        var led = 0
        var ahead = 0
        var gaps = Qwen4WalkGaps()
    }

    /// ``Trace``'s walk: per layer, the input (forced, or the PLE addition),
    /// the front waited for, MLX's routing written over the kernel's when
    /// asked, the held pool's slots, then the back waited for and the output
    /// kept.
    private func runTraced(
        _ trace: Trace, model: Qwen4Model?, split: Int, clock: Qwen4PassClock,
        ple: (Int) throws -> Qwen4PLE.State, pleState: inout Qwen4PLE.State
    ) throws {
        if let forced = trace.forcedInputs, forced.count != layers.count {
            throw Qwen4Error.operatorInput("native trace: \(forced.count) forced inputs for \(layers.count) layers")
        }
        if !resident, model == nil {
            throw Qwen4Error.operatorInput("native trace: a held pool without its model")
        }
        for layer in layers { try layer.checkReady() }
        func submit(_ layer: Qwen4NativeLayer, _ part: Qwen4NativeLayer.Part) throws {
            let timing = try clock.time(\.layerEvalSeconds) {
                try Qwen4NativeLayer.run(on: kernels) { commandBuffer in
                    guard let encoder = kernels.makeComputeEncoder(on: commandBuffer) else {
                        throw Qwen4Error.operatorInput("native trace: no compute encoder")
                    }
                    layer.encode(encoder, only: nil, part: part)
                    encoder.endEncoding()
                }
            }
            clock.timings.layerGPUSeconds += timing.gpuSeconds
            clock.timings.layerWaits += 1
        }
        var outputs = [MLXArray]()
        var experts = [[Int]]()
        var gaps = [Int]()
        var captures = [Capture]()
        for (index, layer) in layers.enumerated() {
            try autoreleasepool {
                if let forced = trace.forcedInputs {
                    try layer.setHidden(forced[index])
                } else if index == split {
                    pleState = try ple(index)
                }
                let width = [1, layer.shape.streams * layer.shape.hidden]
                let input = trace.capture
                    ? Qwen4NativeLayer.array(layer.hiddenIn, width, kernels.activationDType) : nil
                try submit(layer, .front)
                var gap = Self.gapSteps(layer)
                if trace.mlxRouter {
                    let d = layer.shape.hidden
                    let x = layer.readArray(layer.mixedF, [1, d], .bfloat16)
                    let selection = try Qwen4Router.select(
                        hidden: x, routerWeight: routerWeights[index], topK: layer.shape.topK,
                        arithmetic: routerArithmetic)
                    let ids = selection.ids[0].map(Int32.init)
                    ids.withUnsafeBytes { layer.ids.contents.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
                    let weights = selection.weights.reshaped([-1]).asType(.bfloat16)
                    Qwen4NativeLayer.copy(weights, into: layer.routeWeights)
                    gap = selection.boundaryGapSteps[0]
                }
                var operand: Qwen4ExpertOperand?
                defer { operand?.complete() }
                if !resident, let model {
                    let ids = layer.routedExperts
                    let union = Array(Set(ids)).sorted()
                    let unit = Qwen4Manifest.layerUnit(index)
                    try model.experts.prefetch(unit: unit, experts: union)
                    let leased = try model.experts.operand(unit: unit, experts: union, clock: clock, prefetched: true)
                    operand = leased
                    try layer.bindExperts(leased.stacks)
                    layer.setSlots(try ids.map {
                        guard let slot = leased.slot[$0] else {
                            throw Qwen4Error.operatorInput("native trace: expert \($0) of layer \(index) has no slot")
                        }
                        return slot
                    })
                }
                try submit(layer, .back)
                outputs.append(layer.outputHidden)
                experts.append(layer.routedExperts)
                gaps.append(gap)
                if let input {
                    let d = [1, layer.shape.hidden]
                    let a = kernels.activationDType
                    captures.append(
                        Capture(
                            input: input, middle: layer.attentionHalfHidden,
                            mixedA: layer.readArray(layer.mixedA, d, a),
                            mixedF: layer.readArray(layer.mixedF, d, a)))
                }
            }
        }
        traced = (outputs, experts, gaps)
        captured = captures
    }

    /// The PLE addition before `layer`: the previous layer's output, plus
    /// MLX's PLE of it, into `layer`'s input.
    private func addPLE(
        at layer: Int, model: Qwen4Model?, token: Int, state: Qwen4PLE.State, clock: Qwen4PassClock
    ) throws -> Qwen4PLE.State {
        guard let pleWeights, let model else {
            throw Qwen4Error.operatorInput("native decode: no PLE weights or model")
        }
        let before = layers[layer - 1].outputHidden
        let result = try clock.time(\.ngramSeconds) {
            try model.runPLE(hidden: before, tokens: [token], weights: pleWeights, state: state)
        }
        let after = before + result.output
        eval(after)
        try layers[layer].setHidden(after)
        return result.state
    }

    /// The router's margin between its `k`-th and `(k + 1)`-th expert in
    /// BF16 steps: a float32 softmax of the native router's BF16 logits,
    /// each rounded to BF16, as MLX's selection compares its BF16 scores.
    static func gapSteps(_ layer: Qwen4NativeLayer) -> Int {
        let count = layer.shape.experts
        let topK = layer.shape.topK
        guard count > topK else { return Int.max }
        let raw = layer.logits.contents.bindMemory(to: UInt16.self, capacity: count)
        var values = [Float](repeating: 0, count: count)
        for i in 0..<count { values[i] = Float(bitPattern: UInt32(raw[i]) << 16) }
        let top = values.max() ?? 0
        var sum: Float = 0
        for i in 0..<count {
            values[i] = Foundation.exp(values[i] - top)
            sum += values[i]
        }
        func bfloat(_ value: Float) -> Float {
            let bits = value.bitPattern
            return Float(bitPattern: (bits &+ 0x7FFF &+ ((bits >> 16) & 1)) & 0xFFFF_0000)
        }
        let sorted = values.map { bfloat($0 / sum) }.sorted(by: >)
        return Qwen4Router.steps(sorted[topK - 1], sorted[topK], bfloat16: true)
    }

    // MARK: - State buffers

    /// The buffers a Gated DeltaNet state is written into, and the arrays
    /// that wrap them. A buffer is handed out to one step's output, wrapped
    /// as that state's array without a copy, and taken back when the array
    /// is freed; a step reads its input state from the buffer its array
    /// wraps. The pool keeps at most `sparePerLength` free buffers of a
    /// length, one for each Gated DeltaNet layer's next output, and lets
    /// the rest go.
    final class StatePool: @unchecked Sendable {
        let device: MTLDevice
        let sparePerLength: Int
        let bufferOptions: MTLResourceOptions
        private let lock = NSLock()
        private var free = [Int: [MTLBuffer]]()
        /// Wrapped or native-handle buffers by the address of their contents.
        private var live = [Int: MTLBuffer]()
        private var made = 0
        private var wraps = 0
        let page = Int(getpagesize())

        /// Number of `MLXArray(rawPointer:)` wraps performed by this pool.
        var wrapCount: Int {
            lock.lock()
            defer { lock.unlock() }
            return wraps
        }

        /// Bytes of every buffer the pool holds: free, taken or wrapped.
        var madeBytes: Int {
            lock.lock()
            defer { lock.unlock() }
            return made
        }

        /// Bytes of the buffers state arrays wrap now.
        var liveBytes: Int {
            lock.lock()
            defer { lock.unlock() }
            return live.values.reduce(0) { $0 + $1.length }
        }

        /// Bytes of the buffers no state array wraps: free, or taken by a
        /// step that has not handed them on.
        var spareBytes: Int {
            lock.lock()
            defer { lock.unlock() }
            return made - live.values.reduce(0) { $0 + $1.length }
        }

        init(
            device: MTLDevice, sparePerLength: Int,
            bufferOptions: MTLResourceOptions = .storageModeShared
        ) {
            self.device = device
            self.sparePerLength = sparePerLength
            self.bufferOptions = bufferOptions
        }

        func rounded(_ bytes: Int) -> Int { (bytes + page - 1) / page * page }

        func take(_ bytes: Int) throws -> MTLBuffer {
            let length = rounded(bytes)
            lock.lock()
            if var list = free[length], let buffer = list.popLast() {
                free[length] = list
                lock.unlock()
                return buffer
            }
            lock.unlock()
            guard let buffer = device.makeBuffer(length: length, options: bufferOptions) else {
                throw Qwen4Error.operatorInput("native decode: no state buffer of \(length) B")
            }
            lock.lock()
            made += length
            lock.unlock()
            return buffer
        }

        func give(_ buffer: MTLBuffer) {
            lock.lock()
            keep(buffer)
            lock.unlock()
        }

        /// Under the lock: `buffer` back on the free list, or let go.
        private func keep(_ buffer: MTLBuffer) {
            if free[buffer.length, default: []].count < sparePerLength {
                free[buffer.length, default: []].append(buffer)
            } else {
                made -= buffer.length
            }
        }

        /// Registers `conv` and `recurrent` as live ping-pong native state
        /// buffers and returns a lightweight handle with zero `MLXArray`
        /// allocations or finalizer closures.
        func makeHandle(
            conv: MTLBuffer, convShape: [Int], convDType: DType,
            recurrent: MTLBuffer, recurrentShape: [Int]
        ) -> Qwen4GatedDeltaNet.NativeStateHandle {
            let convAddr = Int(bitPattern: conv.contents())
            let recAddr = Int(bitPattern: recurrent.contents())
            lock.lock()
            live[convAddr] = conv
            live[recAddr] = recurrent
            lock.unlock()
            return Qwen4GatedDeltaNet.NativeStateHandle(
                pool: self, convBuffer: conv, recurrentBuffer: recurrent,
                convShape: convShape, convDType: convDType, recurrentShape: recurrentShape)
        }

        /// Returns an unmaterialized native handle's buffers back to the pool.
        func releaseLiveHandle(conv: MTLBuffer, recurrent: MTLBuffer) {
            let convAddr = Int(bitPattern: conv.contents())
            let recAddr = Int(bitPattern: recurrent.contents())
            lock.lock()
            live[convAddr] = nil
            live[recAddr] = nil
            keep(conv)
            keep(recurrent)
            lock.unlock()
        }

        /// Wraps a buffer that is already registered in `live` (called lazily
        /// when a `NativeStateHandle` materializes into `MLXArray`s).
        /// Returns `keptLive == true` when MLX adopted the pointer without
        /// copying (so the buffer remains live until the `MLXArray` is freed).
        func wrapAlreadyLive(
            _ buffer: MTLBuffer, _ shape: [Int], _ dtype: DType
        ) -> (array: MLXArray, keptLive: Bool) {
            let address = Int(bitPattern: buffer.contents())
            lock.lock()
            wraps += 1
            live[address] = buffer
            lock.unlock()
            let wrapped = Wrapped(buffer)
            let array = MLXArray(rawPointer: buffer.contents(), shape, dtype: dtype) { [weak self] in
                guard let buffer = wrapped.take(), let self else { return }
                self.lock.lock()
                self.live[address] = nil
                self.keep(buffer)
                self.lock.unlock()
            }
            return (array, !wrapped.isEmpty)
        }

        /// The buffer as an MLX array of `shape`, without a copy where MLX
        /// can wrap it (MLX copies otherwise, and the buffer comes back at
        /// once). The array keeps the buffer until it is freed, whether the
        /// pool is there then or not; then the buffer comes back to the
        /// pool, or goes with it.
        func wrap(_ buffer: MTLBuffer, _ shape: [Int], _ dtype: DType) -> MLXArray {
            let address = Int(bitPattern: buffer.contents())
            lock.lock()
            wraps += 1
            live[address] = buffer
            lock.unlock()
            let wrapped = Wrapped(buffer)
            return MLXArray(rawPointer: buffer.contents(), shape, dtype: dtype) { [weak self] in
                guard let buffer = wrapped.take(), let self else { return }
                self.lock.lock()
                self.live[address] = nil
                self.keep(buffer)
                self.lock.unlock()
            }
        }

        /// The buffer a wrapped array keeps, handed over once, when the array
        /// is freed. MLX keeps every finalizer it is given for the life of
        /// the process (mlx-swift 0.31.4's trampoline runs it and never
        /// releases it), so a finalizer that held the buffer itself would
        /// keep the buffer too: every state buffer of every released pass,
        /// two state sets (129 MB on the released model) a new chat.
        final class Wrapped: @unchecked Sendable {
            private let lock = NSLock()
            private var buffer: MTLBuffer?

            init(_ buffer: MTLBuffer) { self.buffer = buffer }

            var isEmpty: Bool {
                lock.lock()
                defer { lock.unlock() }
                return buffer == nil
            }

            /// The buffer, the first time; nil after.
            func take() -> MTLBuffer? {
                lock.lock()
                defer { lock.unlock() }
                defer { buffer = nil }
                return buffer
            }
        }

        /// Where a state array's bytes are: the pool's own buffer or MLX's
        /// memory wrapped in place; nil for an array too small or not
        /// contiguous, which the step copies.
        func bind(_ array: MLXArray) throws -> Qwen4NativeLayer.Ref? {
            eval(array)
            let data = array.asData(access: .noCopy)
            let address = data.data.withUnsafeBytes { Int(bitPattern: $0.baseAddress) }
            var expected = 1
            var contiguous = true
            for (dim, stride) in zip(data.shape, data.strides).reversed() {
                if dim != 1 && stride != expected { contiguous = false }
                expected *= dim
            }
            lock.lock()
            let own = live[address]
            lock.unlock()
            if let own, contiguous { return Qwen4NativeLayer.Ref(own) }
            let bytes = array.nbytes
            if contiguous && bytes >= page {
                let base = address & ~(page - 1)
                let offset = address - base
                let length = (offset + bytes + page - 1) / page * page
                if let pointer = UnsafeMutableRawPointer(bitPattern: base),
                    let buffer = device.makeBuffer(
                        bytesNoCopy: pointer, length: length, options: bufferOptions, deallocator: nil)
                {
                    return Qwen4NativeLayer.Ref(buffer, offset: offset)
                }
            }
            return nil
        }
    }
}

/// What ``Qwen4ModelOptions/nativeDecode`` adds to a model's memory: the
/// layers' shared workspace (``Qwen4NativeLayer/Workspace``), each layer's
/// own buffer (``Qwen4NativeLayer/ownBytes(shape:activationBytes:ownsState:)``),
/// one Gated DeltaNet state a layer in the pass's pool (the one a step
/// writes while the one it reads is the model's), the held walk's split
/// back (``Qwen4NativeLayer/splitBackBytes(shape:)``, 81,920 B on the
/// released geometry with 16 KiB pages), and
/// ``copyAllowanceBytesPerLayer`` for the weights a layer copies (arrays
/// under a page: norm vectors and the shared expert's gate, 2.8 kB a layer
/// on the released container). Every other weight, the mixers' injects and
/// the projections the loader holds apart included, is read where it is.
/// The model refuses a pass that adds more than this
/// (``Qwen4Model/usesNativeDecode(state:)``).
public enum Qwen4NativeDecodeMemory {
    public static let copyAllowanceBytesPerLayer = 64 << 10

    /// Why the native decode pass cannot run on a model at `residency`
    /// holding `heldExpertsPerLayer` routed experts a layer, or nil when it
    /// can: it reads the layers' dense weights where they are resident, and
    /// every routed expert resident or a held pool's slabs. The model refuses
    /// a step by this reason (``Qwen4Model/usesNativeDecode(state:)``), and
    /// the memory dial prices the pass only on a plan where it is nil.
    public static func refusal(residency: Qwen4Residency, heldExpertsPerLayer: Int) -> String? {
        guard residency.pinsLayerDense else {
            return "native decode needs the layers' dense weights resident (rung "
                + "\(residency.description) streams them)"
        }
        guard residency.pinsExperts || heldExpertsPerLayer > 0 else {
            return "native decode needs every routed expert resident or a held pool; "
                + "this model streams them"
        }
        return nil
    }

    /// Bytes the fused native head (``Qwen4NativeHead``) adds beside the
    /// pinned `finalMixer` and `lm_head` arrays: reusable scratch, partial
    /// argmax buffers, two ping-pong logits slots, and the sub-page copy
    /// allowance.
    public static func headBytes(config: Qwen4Config) -> Int {
        Qwen4NativeHead.budgetBytes(
            vocabularySize: config.vocabularySize, hidden: config.hiddenSize,
            streams: config.hyperConnectionCount, lowRank: config.hyperConnectionLowRank)
    }

    /// The whole figure, from the configuration.
    public static func bytes(config: Qwen4Config) -> Int {
        let s = shapes(config: config)
        return bytes(
            gatedDeltaNet: s.gatedDeltaNet, gatedDeltaNetLayers: s.gatedDeltaNetLayers,
            sparseAttention: s.sparseAttention, sparseAttentionLayers: s.sparseAttentionLayers)
            + headBytes(config: config)
    }

    /// What the pass's verify passes of several rows add, made at the first
    /// (``Qwen4NativePass/makeRows(rows:)``): the rows' shared workspace
    /// (``Qwen4NativeLayer/RowsWorkspace``) and each layer's rows buffer
    /// (``Qwen4NativeLayer/rowsBytes(shape:rows:activationBytes:)``), for the
    /// default 4-row capacity (`9,700,432 B` on Qwen4-35B-A3B).
    public static func verifyBytes(config: Qwen4Config) -> Int {
        verifyBytes(config: config, rows: Qwen4NativeLayerRowsKernels.defaultRows)
    }

    /// What the pass's verify passes add for a capacity of `rows` rows
    /// (`1...Qwen4NativeLayerRowsKernels.maximumRows`). The model refuses a
    /// verify pass whose rows hold more.
    public static func verifyBytes(config: Qwen4Config, rows: Int) -> Int {
        let s = shapes(config: config)
        var total = Qwen4NativeLayer.RowsWorkspace.bytes(
            shape: s.gatedDeltaNet,
            attention: s.sparseAttentionLayers > 0 ? s.sparseAttention?.sparseAttention : nil, rows: rows)
        total += s.gatedDeltaNetLayers * Qwen4NativeLayer.rowsBytes(shape: s.gatedDeltaNet, rows: rows)
        if let attention = s.sparseAttention {
            total += s.sparseAttentionLayers * Qwen4NativeLayer.rowsBytes(shape: attention, rows: rows)
        }
        return total
    }

    /// What ``Qwen4NativeMTP`` adds beside the native pass's shared workspaces
    /// and the model's resident arrays for the default 4-row capacity: the
    /// single `mtp00` QSA layer's own buffer, its rows buffer, the input fusion
    /// buffers, the zero-logits margin-only output head
    /// (``Qwen4NativeHead`` with `maximumRows: 1, allocatesLogits: false`),
    /// and the sub-page copy allowances.
    public static func mtpBytes(config: Qwen4Config) -> Int {
        mtpBytes(config: config, rows: Qwen4NativeLayerRowsKernels.defaultRows)
    }

    /// What ``Qwen4NativeMTP`` adds for a capacity of `rows` rows.
    public static func mtpBytes(config: Qwen4Config, rows: Int) -> Int {
        let s = shapes(config: config)
        guard let attention = s.sparseAttention else { return 0 }
        return Qwen4NativeLayer.ownBytes(shape: attention, ownsState: false)
            + Qwen4NativeLayer.rowsBytes(shape: attention, rows: rows)
            + copyAllowanceBytesPerLayer
            + Qwen4NativeMTP.fusionBudgetBytes(
                hidden: config.hiddenSize, streams: config.hyperConnectionCount,
                maximumRows: rows)
            + Qwen4NativeHead.budgetBytes(
                vocabularySize: config.vocabularySize, hidden: config.hiddenSize,
                streams: config.hyperConnectionCount, lowRank: config.hyperConnectionLowRank,
                maximumRows: 1, allocatesLogits: false)
    }

    /// The layers' shapes of each kind and their counts.
    private static func shapes(config: Qwen4Config) -> (
        gatedDeltaNet: Qwen4NativeLayer.Shape, gatedDeltaNetLayers: Int,
        sparseAttention: Qwen4NativeLayer.Shape?, sparseAttentionLayers: Int
    ) {
        let g = Qwen4GatedDeltaNet.Geometry(
            hidden: config.hiddenSize, keyHeads: config.linearKeyHeadCount,
            valueHeads: config.linearValueHeadCount, keyHeadDim: config.linearKeyHeadDimension,
            valueHeadDim: config.linearValueHeadDimension,
            convKernel: config.linearConvolutionKernel, eps: config.rmsNormEpsilon)
        let plan = config.layerPlan(includingMTP: false)
        func shape(_ attention: Qwen4SparseAttentionGeometry?) -> Qwen4NativeLayer.Shape {
            Qwen4NativeLayer.Shape(
                hidden: config.hiddenSize, streams: config.hyperConnectionCount,
                lowRank: config.hyperConnectionLowRank, gatedDeltaNet: g, sparseAttention: attention,
                experts: config.routedExpertCount, topK: config.expertsPerToken,
                expertIntermediate: config.expertIntermediateSize,
                sharedIntermediate: config.sharedExpertIntermediateSize)
        }
        var attentionShape: Qwen4NativeLayer.Shape?
        if plan.sparseAttentionLayerCount > 0,
            let attention = try? Qwen4SparseAttentionGeometry(
                hiddenSize: config.hiddenSize, heads: config.attentionHeadCount,
                keyValueHeads: config.keyValueHeadCount, headDimension: config.attentionHeadDimension,
                rotaryDimension: config.rotaryDimension, ropeTheta: config.ropeTheta,
                indexerHeads: config.indexerHeadCount, indexerHeadDimension: config.indexerHeadDimension,
                indexerBudget: config.indexerBudget, compressRatio: config.indexerCompressRatio,
                normEpsilon: config.rmsNormEpsilon, normConvention: .offsetOne, tieRule: .lowerGroupIndex)
        {
            attentionShape = shape(attention)
        }
        return (shape(nil), plan.gatedDeltaNetLayerCount, attentionShape, plan.sparseAttentionLayerCount)
    }

    /// The figure from the layers' shapes: the workspace, each layer's own
    /// buffer, one Gated DeltaNet state a Gated DeltaNet layer (each kind
    /// rounded to whole pages as the pass's pool makes them), the held
    /// walk's split back (``Qwen4NativeLayer/splitBackBytes(shape:)``) and
    /// its guess (``Qwen4NativeLayer/GuessLayout``), and the copy allowance.
    static func bytes(
        gatedDeltaNet: Qwen4NativeLayer.Shape, gatedDeltaNetLayers: Int,
        sparseAttention: Qwen4NativeLayer.Shape?, sparseAttentionLayers: Int
    ) -> Int {
        let g = gatedDeltaNet.gatedDeltaNet
        let page = Int(getpagesize())
        func rounded(_ bytes: Int) -> Int { (bytes + page - 1) / page * page }
        var total = Qwen4NativeLayer.Workspace.bytes(
            shape: gatedDeltaNet, attention: sparseAttentionLayers > 0 ? sparseAttention?.sparseAttention : nil)
        total += gatedDeltaNetLayers
            * (Qwen4NativeLayer.ownBytes(shape: gatedDeltaNet, ownsState: false)
                + rounded(2 * (g.convKernel - 1) * g.convChannels)
                + rounded(4 * g.valueHeads * g.keyHeadDim * g.valueHeadDim))
        if let sparseAttention {
            total += sparseAttentionLayers * Qwen4NativeLayer.ownBytes(shape: sparseAttention, ownsState: false)
        }
        total += rounded(
            Swift.max(
                Qwen4NativeLayer.splitBackBytes(shape: gatedDeltaNet),
                sparseAttention.map { Qwen4NativeLayer.splitBackBytes(shape: $0) } ?? 0))
        total += Qwen4NativeLayer.GuessLayout(shape: gatedDeltaNet, activationBytes: 2).length
        total += Qwen4NativeHitChain.budgetBytes(
            layerCount: gatedDeltaNetLayers + sparseAttentionLayers + 1,
            expertCount: gatedDeltaNet.experts, page: page)
        return total + (gatedDeltaNetLayers + sparseAttentionLayers) * copyAllowanceBytesPerLayer
    }
}

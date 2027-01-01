import Foundation
import MLX
import MLXBridge
import Metal
import StorageCore

/// A verify pass through the native layers: an MTP cycle's pending id and
/// its drafts, `T` rows at consecutive positions, through every layer at
/// once (``Qwen4NativeLayer/encodeRowsFront(_:rows:)`` and the rows
/// kernels), each weight read and unpacked once for all rows, every row
/// computed as ``Qwen4NativePass/step(hidden:state:model:token:clock:profile:)``
/// computes it at its position.
///
/// ## The walk
///
/// One walk for every routed expert resident and for a held pool: each
/// layer's front (attention half, mixer, router, each row's top `k`) ends a
/// command buffer; the host reads the rows' ids, makes their union, and
/// writes the flattened `(stackRow, row, slot)` pairs the expert kernels
/// read. The union's experts go into the next command buffer with the
/// layer's combine and the next layer's front, or, when the union is wider
/// than the held pool, run by run as the MLX verify reads them
/// (``Qwen4Model/expertMajorOutputs(_:ids:unit:clock:)``), each run but the
/// last in a command buffer of its own. Over a held pool with
/// ``Qwen4NativePass/overlapsMissedReads`` and `union.count <= width`, when
/// a layer has both held and missed experts, the held routed experts launch
/// in their own command buffer while the host waits for the missed reads,
/// and the missed experts run with the combine in the next command buffer.
/// Outside a profiled, overlapping (`!splits`), or non-resident flash-bypass
/// (`F_NOCACHE`) pass, the walk's buffers are chained by
/// ``Qwen4NativePass/walkEvent`` (the host
/// waiting on the event rather than `waitUntilCompleted()`, reading GPU times
/// and status once the last buffer ends) and each back buffer is encoded ahead
/// while the preceding front or intermediate run is in flight, committed as
/// encoded when its pair span, next front and bound expert stack match.
///
/// ## A rollback
///
/// The pass leaves the states after every row. A rollback to the first `k`
/// rows (``rollback(_:keeping:layers:)``) replays each Gated DeltaNet
/// layer's recurrence for those rows from its state before the pass, with
/// the recurrence kernel the pass ran, into the buffers the pass wrote; the
/// convolution state is the last rows of the state before and the kept rows'
/// inputs. The rows' convolution outputs, gates and inputs stay in the
/// layers' rows buffers until the next verify. No state is kept a row: that
/// would add one state (64 MB at the released shape) a row; the replay costs
/// one recurrence a Gated DeltaNet layer, on a partial accept only.
extension Qwen4NativePass {

    /// What a verify pass hands back to the model's verify.
    struct VerifyOutput {
        /// `[T, S*D]` BF16, the last layer's streams of every row.
        let hidden: MLXArray
        let layers: [Qwen4ModelState.Layer]
        let ple: Qwen4PLE.State
        /// The PLE state after each row; empty without a PLE layer.
        let pleStates: [Qwen4PLE.State]
        /// `[layer][row]`, each row's experts in descending score.
        let routing: [[[Int]]]
        /// `[layer]`: the experts of the rows' union.
        let unions: [Int]
        /// The new attention caches' arrays, to evaluate with the head.
        let pending: [MLXArray]
        let rollback: VerifyRollback
        /// Layers whose held routed experts ran on the GPU while their
        /// missed experts were read (``Qwen4NativePass/overlapsMissedReads``).
        var overlappedLayers = 0
        /// Buffers of a chained verify walk committed as they were encoded
        /// ahead, while the buffer before them ran or the misses were read.
        var aheadBuffers = 0
        /// True when `ple.convolution` came from native PLE (already contiguous
        /// and evaluated on host memory, requiring no extra MLX `eval`).
        var pleAlreadyEvaluated = false
    }

    /// What ``rollback(_:keeping:layers:)`` replays from: each Gated
    /// DeltaNet layer's state before the pass (nil for a zero state), which
    /// the record keeps alive; the rows' inputs are in the layers' rows
    /// buffers while ``verifies`` is the record's.
    struct VerifyRollback {
        let verify: Int
        let rows: Int
        let before: [Int: Qwen4GatedDeltaNet.State?]
    }

    /// Bytes of the rows buffers: the shared workspace and each layer's.
    var rowsBytes: Int {
        (rowsWorkspace?.bytes ?? 0) + layers.reduce(0) { $0 + ($1.rows?.buffer.length ?? 0) }
    }

    /// The rows buffers and pipelines for `4` rows by default (when `rows <= 4`),
    /// growing to ``Qwen4NativeLayerRowsKernels/maximumRows`` (`8`) on demand
    /// when `rows > 4`. Idempotent when existing capacity already covers `rows`.
    func makeRows(rows requested: Int = Qwen4NativeLayerRowsKernels.defaultRows) throws {
        let target =
            requested <= Qwen4NativeLayerRowsKernels.defaultRows
            ? Qwen4NativeLayerRowsKernels.defaultRows
            : Qwen4NativeLayerRowsKernels.maximumRows
        if let existing = rowsWorkspace, existing.rows >= target { return }
        var previousBuffers = [MTLBuffer]()
        if let existing = rowsWorkspace {
            previousBuffers += existing.allBuffers
            for layer in layers {
                if let rowBuf = layer.rows?.buffer { previousBuffers.append(rowBuf) }
            }
        }
        let made = try Qwen4NativeLayer.RowsWorkspace(
            device: kernels.device, shape: workspace.shape, attention: workspace.attention,
            rows: target, activationBytes: kernels.activationBytes,
            bufferOptions: kernels.sharedBufferOptions, scratchOptions: kernels.privateBufferOptions)
        // Layer i reads the rows layer i - 1 wrote, as in a step.
        for (index, layer) in layers.enumerated() {
            try layer.makeRows(
                workspace: made, hiddenIn: Qwen4NativeLayer.Ref(made.hidden[index % 2]),
                hiddenOut: made.hidden[(index + 1) % 2])
        }
        rowsWorkspace = made
        if let residency = kernels.residency {
            var buffers = made.allBuffers
            for layer in layers {
                if let rowBuf = layer.rows?.buffer { buffers.append(rowBuf) }
            }
            if previousBuffers.isEmpty {
                residency.add(buffers, commit: true)
            } else {
                residency.replace(removing: previousBuffers, adding: buffers, commit: true)
            }
        }
        try nativePLE?.precompileMultiRow(upTo: target)
        kernels.flushPipelineCaches()
    }

    /// Let go of the rows buffers ``makeRows()`` made, for a turn whose plan
    /// does not price them; the next verify of several rows makes them again
    /// (the pipelines stay compiled in ``Qwen4NativeLayer/Kernels``). A
    /// rollback recorded before is refused by name, as after another verify.
    func releaseRows() {
        guard let existing = rowsWorkspace else { return }
        if let residency = kernels.residency {
            var buffers = existing.allBuffers
            for layer in layers {
                if let rowBuf = layer.rows?.buffer { buffers.append(rowBuf) }
            }
            residency.remove(buffers, commit: true)
        }
        for layer in layers { layer.rows = nil }
        rowsWorkspace = nil
        verifies += 1
    }

    /// A layer's share of a command buffer: its dispatches `range` of
    /// ``Qwen4NativeLayer/rowsDispatchNames``, which `encode` encodes all
    /// (nil) or one alone (its index).
    typealias RowsWork = (layer: Int, range: Range<Int>, encode: (MTLComputeCommandEncoder, Int?) -> Void)

    /// `tokens` at `state.position ..< state.position + T` (`2 ... 8`)
    /// through every layer, from their streams `hidden` (`[T, S*D]` BF16,
    /// the embedding). `model` runs the PLE addition and holds the expert
    /// pool, as for a step.
    ///
    /// `profile`: each dispatch of the ``profiledLayers`` in a command
    /// buffer of its own, as a profiled step's (``runRows(_:profiling:clock:)``),
    /// its GPU seconds summed over the buffers that carry it (a union read
    /// run by run carries its experts' in several) into the clock's
    /// ``Qwen4PassTimings/nativeDispatchProfiles`` under
    /// ``Qwen4NativeLayer/rowsDispatchNames``. A profile of rows counts no
    /// bytes: its `readBytes` are zero.
    func verify(
        hidden: MLXArray?, stagedEmbedding: Qwen4NativeEmbedding.Staged? = nil,
        preStagedPLE: Qwen4NativePLE.Staged? = nil,
        tokens: [Int], state: Qwen4ModelState, model: Qwen4Model?, clock: Qwen4PassClock,
        profile: Bool = false
    ) throws -> VerifyOutput {
        try Qwen4NativeQoS.withUserInteractive {
            try autoreleasepool {
                try verifyImpl(
                    hidden: hidden, stagedEmbedding: stagedEmbedding, preStagedPLE: preStagedPLE,
                    tokens: tokens, state: state, model: model, clock: clock, profile: profile)
            }
        }
    }

    private func verifyImpl(
        hidden: MLXArray?, stagedEmbedding: Qwen4NativeEmbedding.Staged?,
        preStagedPLE: Qwen4NativePLE.Staged?,
        tokens: [Int], state: Qwen4ModelState, model: Qwen4Model?, clock: Qwen4PassClock,
        profile: Bool
    ) throws -> VerifyOutput {
        let n = tokens.count
        let start = state.position
        let hiddenRowsOK = hidden.map { $0.dim(0) == n } ?? (stagedEmbedding != nil && Int(stagedEmbedding!.params.rows) == n)
        guard n >= 2, n <= Qwen4NativeLayerRowsKernels.maximumRows, hiddenRowsOK else {
            throw Qwen4Error.operatorInput(
                "native verify: \(n) rows of \(hidden.map { "\($0.shape)" } ?? "staged"); it takes 2 to "
                    + "\(Qwen4NativeLayerRowsKernels.maximumRows)")
        }
        guard trace == nil else { throw Qwen4Error.operatorInput("native verify: not under a trace") }
        guard state.layers.count == layers.count else {
            throw Qwen4Error.operatorInput("native verify: a state of \(state.layers.count) layers")
        }
        let expertsStore: Qwen4NativeHeldExperts? = resident ? nil : (heldExperts ?? model?.experts)
        if !resident, expertsStore == nil {
            throw Qwen4Error.operatorInput("native verify: a held pool without its model")
        }
        try makeRows(rows: n)
        // From here the rows buffers are this pass's: a rollback of an
        // earlier one is refused by its record.
        verifies += 1

        var held = [MLXArray]()
        var heldHandles = [Qwen4GatedDeltaNet.NativeStateHandle]()
        var outputs = [Int: (conv: MTLBuffer, recurrent: MTLBuffer)]()
        defer {
            for layer in layers { layer.clearBoundState() }
            kernels.pruneDeadKVWrappers()
            for (_, out) in outputs {
                pool.give(out.conv)
                pool.give(out.recurrent)
            }
        }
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
                    "native verify: a state of \(array.nbytes) B for a buffer of \(out.length) B")
            }
            Qwen4NativeLayer.copy(array, into: Qwen4NativeLayer.Ref(out))
            return Qwen4NativeLayer.Ref(out)
        }
        var before = [Int: Qwen4GatedDeltaNet.State?]()
        for (index, layer) in layers.enumerated() {
            switch state.layers[index] {
            case .gatedDeltaNet(let previous):
                guard let bytes = layer.stateBytes else {
                    throw Qwen4Error.operatorInput("native verify: layer \(index)'s state is not its kind")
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
                before[index] = .some(previous)
            case .sparseAttention(let cache):
                guard cache.length == start else {
                    throw Qwen4Error.operatorInput(
                        "native verify: layer \(index)'s cache holds \(cache.length) positions at \(start)")
                }
                try layer.setCacheRows(cache, rows: n)
            }
        }
        for layer in layers { try layer.checkReady() }
        var embedEncode: ((MTLComputeCommandEncoder) -> Void)?
        if let stagedEmbedding, let nativeEmbedding {
            let rowsIn = layers[0].rows!.hiddenIn
            if profile {
                try encodeAndWait(clock) { encoder in
                    nativeEmbedding.encode(into: encoder, staged: stagedEmbedding, output: rowsIn)
                }
            } else {
                embedEncode = { encoder in
                    nativeEmbedding.encode(into: encoder, staged: stagedEmbedding, output: rowsIn)
                }
            }
        } else if let hidden {
            try layers[0].setRowsHidden(hidden)
        } else {
            throw Qwen4Error.operatorInput("native verify: missing input hidden streams or staged embedding")
        }
        kernels.refreshResidencyIfIdle()

        let layersStarted = MonotonicClock.now()
        defer { clock.add(\.layerWallSeconds, nanoseconds: MonotonicClock.now() &- layersStarted) }
        let split = pleLayer ?? layers.count
        var pleState = state.ple
        var pleStates = [Qwen4PLE.State]()
        var pleAlreadyEvaluated = false
        let stagedPLE: Qwen4NativePLE.Staged?
        if let preStagedPLE, pleLayer != nil, nativePLE != nil {
            stagedPLE = preStagedPLE
        } else if pleLayer != nil, let nativePLE, let model {
            stagedPLE = try clock.time(\.ngramSeconds) {
                try nativePLE.stage(
                    tokens: tokens, hasher: model.hasher, table: model.container.ngramTable,
                    reads: model.container.reads, state: state.ple,
                    mode: model.options.rowDequantization)
            }
        } else {
            stagedPLE = nil
        }
        var routing = [[[Int]]]()
        var unions = [Int]()
        var profiling: [Int: [Double?]]? =
            profile
            ? Dictionary(
                uniqueKeysWithValues: profiledLayers.map {
                    ($0, [Double?](repeating: nil, count: layers[$0].rowsDispatchNames.count))
                }) : nil
        /// The routed experts of union entries `first ..< first + count`.
        func experts(_ index: Int, first: Int, count: Int) -> RowsWork {
            let layer = layers[index]
            let front = layer.rowsFrontDispatches
            return (index, front..<(front + 2), {
                layer.encodeRowsExperts($0, rows: n, first: first, count: count, only: $1.map { $0 - front })
            })
        }
        // The layer whose experts and combine go into the next command
        // buffer, the run of entries they read, and its lease.
        var back: (index: Int, operand: Qwen4ExpertOperand?, first: Int, count: Int)?
        // The held experts' lease while a layer's misses are read.
        var launched: Qwen4ExpertOperand?
        let splits = !resident && overlapsMissedReads && !profile
        let bypassesFileCache = !resident && (expertsStore?.expertsBypassFileCache ?? false)
        let heldPool = !resident ? expertsStore?.heldSlabPool : nil
        let usesHitChain = !resident && !profile && expertRunWidthForTesting == nil
            && (heldPool.map { $0.width <= Int(Int16.max) } ?? false)
            && n * layers[0].shape.topK <= 64
            && layers.allSatisfy { $0.shape.topK <= 8 && $0.shape.experts == layers[0].shape.experts }
        // Buffers chained by the walk's event, each encoded ahead where it can
        // be. Disabled when overlapping missed reads so speculative whole-back
        // buffers are not encoded and discarded, and disabled on non-resident
        // flash-bypass (`F_NOCACHE`) runs where blocking storage reads between
        // chained event waits depress GPU DVFS residency.
        let chains = !profile && !splits && !bypassesFileCache && !usesHitChain
        // Where the time between buffers goes, for a chained or hit-chained walk.
        let timeline = (chains || usesHitChain) ? WalkTimeline() : nil
        // Every buffer a chained walk committed: their GPU times and status are
        // read at the end.
        var committed = [MTLCommandBuffer]()
        // Strong retention for expert stacks/buffers read by an in-flight
        // `launchedHits` unretained command buffer across `bindExperts(rest.stacks)`.
        var inFlightHitsRetention = [(operand: Qwen4ExpertOperand?, buffers: [MTLBuffer], arrays: [MLXArray])]()
        var pendingHitsSignal: UInt64?
        /// A chained buffer encoded, not committed: `index`'s routed experts
        /// for flattened pairs `first ..< first + count` over `bound` (nil for
        /// resident stacks), its combine, and `front`.
        struct Ahead {
            let buffer: MTLCommandBuffer
            let value: UInt64
            let index: Int
            let first: Int
            let count: Int
            let front: Int?
            let bound: ObjectIdentifier?
        }
        var ahead: Ahead?
        var aheadBuffers = 0
        defer {
            // A lease is given back only once nothing on the GPU reads it.
            for buffer in committed { buffer.waitUntilCompleted() }
            launchedHits?.waitUntilCompleted()
            launchedHits = nil
            inFlightHitsRetention.removeAll()
            launched?.complete()
            back?.operand?.complete()
        }
        let trace = heldGatherTrace ?? model?.heldGatherTrace
        var overlappedLayers = 0
        func settle() throws {
            pendingHitsSignal = nil
            if let hits = launchedHits {
                launchedHits = nil
                hits.waitUntilCompleted()
                inFlightHitsRetention.removeAll()
                clock.timings.layerGPUSeconds += hits.gpuEndTime - hits.gpuStartTime
                if let error = hits.error {
                    throw Qwen4Error.operatorInput(
                        "native verify: the held experts' command buffer failed: \(error)")
                }
            }
            // The back's slots were read: they may take other experts now.
            back?.operand?.complete()
            back = nil
        }
        /// The front after layer `index`'s back in the walk's buffer: the
        /// next layer's, except where the PLE addition comes between.
        func front(after index: Int) -> Int? {
            index + 1 < layers.count && index + 1 != split ? index + 1 : nil
        }
        /// A buffer of `encode`'s dispatches that signals the walk's next
        /// value at its end; nil where Metal gives no buffer or encoder.
        func chained(_ encode: (MTLComputeCommandEncoder) -> Void) -> (buffer: MTLCommandBuffer, value: UInt64)? {
            guard let buffer = kernels.makeCommandBuffer(),
                let encoder = kernels.makeComputeEncoder(on: buffer)
            else { return nil }
            encode(encoder)
            encoder.endEncoding()
            walkValue += 1
            buffer.encodeSignalEvent(walkEvent, value: walkValue)
            return (buffer, walkValue)
        }
        /// Encodes layer `index`'s back (`first ..< first + count` and combine),
        /// an optional `between` stage (e.g. embedding or PLE), and `front` into
        /// `encoder`.
        func encodeBackAndFront(
            _ encoder: MTLComputeCommandEncoder, back: (index: Int, first: Int, count: Int)?,
            front: Int?, between: ((MTLComputeCommandEncoder) -> Void)? = nil
        ) {
            if let parts = back {
                let layer = layers[parts.index]
                if parts.count > 0 {
                    layer.encodeRowsExperts(encoder, rows: n, first: parts.first, count: parts.count)
                    kernels.barrier(encoder)
                }
                layer.encodeRowsCombine(encoder, rows: n)
                if between != nil || front != nil { kernels.barrier(encoder) }
            }
            if let between {
                between(encoder)
                if front != nil { kernels.barrier(encoder) }
            }
            if let front {
                layers[front].encodeRowsFront(encoder, rows: n)
            }
        }
        /// Encodes the buffer the walk will need next if layer `index`'s slab
        /// stays bound: its experts `first ..< first + count`, combine and `front`.
        func encodeAhead(index: Int, first: Int, count: Int, front: Int?) {
            ahead = nil
            let layer = layers[index]
            guard resident || layer.boundExpertsKey != nil else { return }
            let bound = layer.boundExpertsKey
            guard
                let made = chained({ encoder in
                    encodeBackAndFront(encoder, back: (index, first, count), front: front)
                })
            else { return }
            ahead = Ahead(
                buffer: made.buffer, value: made.value, index: index, first: first, count: count, front: front,
                bound: bound)
            timeline?.mark(\.aheadSeconds)
        }
        /// Waits for the walk's event to reach `value`, which `buffer`
        /// signals at its end, or for the buffer to fail.
        func wait(for buffer: MTLCommandBuffer, value: UInt64) throws {
            while !walkEvent.wait(untilSignaledValue: value, timeoutMS: 100) {
                // A failed buffer signals nothing.
                if buffer.status == .error || buffer.status == .completed { break }
            }
            if let error = buffer.error {
                throw Qwen4Error.operatorInput("native verify: a command buffer failed: \(error)")
            }
        }
        func submit(
            front: Int?, next: (index: Int, front: Int?)? = nil,
            between: ((MTLComputeCommandEncoder) -> Void)? = nil
        ) throws {
            if chains {
                let made: (buffer: MTLCommandBuffer, value: UInt64)
                if between == nil, let encoded = ahead, let parts = back, encoded.index == parts.index,
                    encoded.first == parts.first, encoded.count == parts.count, encoded.front == front,
                    encoded.bound == layers[parts.index].boundExpertsKey
                {
                    made = (encoded.buffer, encoded.value)
                    aheadBuffers += 1
                } else {
                    let parts = back.map { ($0.index, $0.first, $0.count) }
                    guard let now = chained({ encodeBackAndFront($0, back: parts, front: front, between: between) })
                    else {
                        throw Qwen4Error.operatorInput("native verify: no command buffer or encoder")
                    }
                    made = now
                    timeline?.mark(\.encodeSeconds)
                }
                ahead = nil
                if let timeline { timeline.commit(made.buffer) } else { made.buffer.commit() }
                committed.append(made.buffer)
                if let next {
                    encodeAhead(
                        index: next.index, first: 0, count: n * layers[next.index].shape.topK, front: next.front)
                }
                try clock.time(\.layerEvalSeconds) { try wait(for: made.buffer, value: made.value) }
                timeline?.woke(made.buffer)
                clock.timings.layerWaits += 1
                try settle()
                timeline?.mark(\.settleSeconds)
                return
            }
            if let between, !profile {
                let parts = back.map { ($0.index, $0.first, $0.count) }
                try encodeAndWait(clock, waitEventValue: pendingHitsSignal) { encoder in
                    encodeBackAndFront(encoder, back: parts, front: front, between: between)
                }
                try settle()
                return
            }
            var work = [RowsWork]()
            if let parts = back {
                let layer = layers[parts.index]
                let combine = layer.rowsFrontDispatches + 2
                work.append(experts(parts.index, first: parts.first, count: parts.count))
                work.append((parts.index, combine..<(combine + 1), { encoder, _ in
                    layer.encodeRowsCombine(encoder, rows: n)
                }))
            }
            if let front {
                let layer = layers[front]
                work.append((front, 0..<layer.rowsFrontDispatches, { layer.encodeRowsFront($0, rows: n, only: $1) }))
            }
            try runRows(work, profiling: &profiling, waitEventValue: pendingHitsSignal, clock: clock)
            try settle()
        }
        if usesHitChain, let heldPool, let expertsStore {
            try prepareHitChain(pool: heldPool)
            let usesWalkEvent = !splits && !bypassesFileCache
            let fuseNativePLE = (pleLayer != nil && nativePLE != nil && stagedPLE != nil)
            let expertStride = layers[0].shape.experts
            var index = 0
            while index < layers.count {
                try autoreleasepool {
                    if !fuseNativePLE && index == split {
                        if let parts = back.map({ ($0.index, $0.first, $0.count) }) {
                            guard let flushCB = kernels.makeCommandBuffer() else {
                                throw Qwen4Error.operatorInput("native verify: no command buffer")
                            }
                            if let waitValue = pendingHitsSignal, let event = kernels.orderEvent {
                                flushCB.encodeWaitForEvent(event, value: waitValue)
                            }
                            guard let flushEnc = kernels.makeComputeEncoder(on: flushCB) else {
                                throw Qwen4Error.operatorInput("native verify: no compute encoder")
                            }
                            encodeBackAndFront(flushEnc, back: parts, front: nil)
                            flushEnc.endEncoding()
                            timeline?.mark(\.encodeSeconds)
                            clock.time(\.layerEvalSeconds) {
                                if let timeline { timeline.commit(flushCB) } else { flushCB.commit() }
                                flushCB.waitUntilCompleted()
                            }
                            timeline?.woke(flushCB)
                            if let error = flushCB.error {
                                throw Qwen4Error.operatorInput("native verify: a command buffer failed: \(error)")
                            }
                            clock.timings.layerGPUSeconds += flushCB.gpuEndTime - flushCB.gpuStartTime
                            clock.timings.layerWaits += 1
                            try settle()
                            timeline?.mark(\.settleSeconds)
                        }
                        let added = try addRowsPLE(
                            at: index, model: model, tokens: tokens, state: state.ple, clock: clock)
                        pleState = added.state
                        pleStates = added.states
                        timeline?.mark(\.pleSeconds)
                    }
                    let missIndex: Int
                    if verifyHitChainWindow.isBypassed {
                        verifyHitChainWindow.consumeBypassLayer()
                        guard let commandBuffer = kernels.makeCommandBuffer() else {
                            throw Qwen4Error.operatorInput("native verify: no command buffer")
                        }
                        if let waitValue = pendingHitsSignal, let event = kernels.orderEvent {
                            commandBuffer.encodeWaitForEvent(event, value: waitValue)
                        }
                        guard let encoder = kernels.makeComputeEncoder(on: commandBuffer) else {
                            throw Qwen4Error.operatorInput("native verify: no compute encoder")
                        }
                        let between: ((MTLComputeCommandEncoder) -> Void)?
                        if index == 0, let embedEncode {
                            between = embedEncode
                        } else if index == split && fuseNativePLE, let nativePLE, let stagedPLE {
                            let rowsIn = layers[index].rows!.hiddenIn
                            between = { encoder in
                                nativePLE.encode(into: encoder, staged: stagedPLE, before: rowsIn, after: rowsIn)
                            }
                        } else {
                            between = nil
                        }
                        encodeBackAndFront(
                            encoder, back: back.map { ($0.index, $0.first, $0.count) },
                            front: index, between: between)
                        encoder.endEncoding()
                        if usesWalkEvent {
                            walkValue += 1
                            let signalValue = walkValue
                            commandBuffer.encodeSignalEvent(walkEvent, value: signalValue)
                            timeline?.mark(\.encodeSeconds)
                            try clock.time(\.layerEvalSeconds) {
                                if let timeline { timeline.commit(commandBuffer) } else { commandBuffer.commit() }
                                committed.append(commandBuffer)
                                try wait(for: commandBuffer, value: signalValue)
                            }
                            timeline?.woke(commandBuffer)
                        } else {
                            timeline?.mark(\.encodeSeconds)
                            clock.time(\.layerEvalSeconds) {
                                if let timeline { timeline.commit(commandBuffer) } else { commandBuffer.commit() }
                                commandBuffer.waitUntilCompleted()
                            }
                            timeline?.woke(commandBuffer)
                            if let error = commandBuffer.error {
                                throw Qwen4Error.operatorInput(
                                    "native verify: a command buffer failed: \(error)")
                            }
                            clock.timings.layerGPUSeconds += commandBuffer.gpuEndTime - commandBuffer.gpuStartTime
                        }
                        clock.timings.layerWaits += 1
                        try settle()
                        timeline?.mark(\.settleSeconds)
                        missIndex = index
                    } else {
                        let batchStart = index
                        var desiredEnd = Swift.min(layers.count, batchStart + verifyHitChainWindow.size)
                        if !fuseNativePLE && batchStart < split {
                            desiredEnd = Swift.min(desiredEnd, split)
                        }
                        guard let batchPin = heldPool.beginGPUBatch(layers: batchStart..<desiredEnd) else {
                            throw Qwen4Error.operatorInput(
                                "native verify hit-chain: failed to pin held slabs for layers \(batchStart)..<\(desiredEnd)")
                        }
                        var activePin: ExpertSlabPool.GPUBatchPin? = batchPin
                        defer { activePin?.releaseWithoutHits() }

                        guard let commandBuffer = kernels.makeCommandBuffer() else {
                            throw Qwen4Error.operatorInput("native verify: no command buffer")
                        }
                        if let waitValue = pendingHitsSignal, let event = kernels.orderEvent {
                            commandBuffer.encodeWaitForEvent(event, value: waitValue)
                        }
                        guard let encoder = kernels.makeComputeEncoder(on: commandBuffer) else {
                            throw Qwen4Error.operatorInput("native verify: no compute encoder")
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
                                    isSparseAttention: layer.kind == .sparseAttention, rows: n, includesPLE: isSplit)
                                if gate.remaining < need { break }
                            }
                            if L == batchStart {
                                if let parts = back {
                                    let prevLayer = layers[parts.index]
                                    if parts.count > 0 {
                                        prevLayer.encodeRowsExperts(
                                            encoder, rows: n, first: parts.first, count: parts.count)
                                        kernels.barrier(encoder)
                                    }
                                    prevLayer.encodeRowsCombine(encoder, rows: n)
                                    kernels.barrier(encoder)
                                }
                                if L == 0, let embedEncode {
                                    embedEncode(encoder)
                                    kernels.barrier(encoder)
                                }
                                if isSplit, let nativePLE, let stagedPLE {
                                    let rowsIn = layer.rows!.hiddenIn
                                    nativePLE.encode(into: encoder, staged: stagedPLE, before: rowsIn, after: rowsIn)
                                    kernels.barrier(encoder)
                                }
                                layer.encodeRowsFront(encoder, rows: n)
                                kernels.barrier(encoder)
                                encodeResolveSlots(encoder, layerIndex: L, multiRow: true, gate: nil)
                                encoder.memoryBarrier(scope: .buffers)
                                let enableStart = gate.count
                                layer.encodeRowsExperts(
                                    encoder, rows: n, first: 0, count: n * layer.shape.topK, gate: &gate)
                                kernels.barrier(encoder)
                                layer.encodeRowsCombine(encoder, rows: n, gate: &gate)
                                pendingEnable = (L, enableStart)
                            } else {
                                kernels.barrier(encoder)
                                if isSplit, let nativePLE, let stagedPLE {
                                    let rowsIn = layer.rows!.hiddenIn
                                    nativePLE.encode(
                                        into: encoder, staged: stagedPLE, before: rowsIn, after: rowsIn, gate: &gate)
                                    kernels.barrier(encoder)
                                }
                                layer.encodeRowsFront(encoder, rows: n, gate: &gate)
                                kernels.barrier(encoder)
                                encodeResolveSlots(encoder, layerIndex: L, multiRow: true, gate: &gate)
                                if let prev = pendingEnable {
                                    hitChain.writeResolveParams(
                                        Qwen4NativeHitChain.ResolveParams(
                                            layerIndex: Int32(prev.layer),
                                            expertStride: Int32(expertStride),
                                            rows: Int32(n),
                                            topK: Int32(layers[prev.layer].shape.topK),
                                            enableStart: Int32(prev.start),
                                            enableCount: Int32(gate.count - prev.start)),
                                        layer: prev.layer)
                                }
                                encoder.memoryBarrier(scope: .buffers)
                                let enableStart = gate.count
                                layer.encodeRowsExperts(
                                    encoder, rows: n, first: 0, count: n * layer.shape.topK, gate: &gate)
                                kernels.barrier(encoder)
                                layer.encodeRowsCombine(encoder, rows: n, gate: &gate)
                                pendingEnable = (L, enableStart)
                            }
                            encodedEnd = L + 1
                        }
                        if let last = pendingEnable {
                            hitChain.writeResolveParams(
                                Qwen4NativeHitChain.ResolveParams(
                                    layerIndex: Int32(last.layer),
                                    expertStride: Int32(expertStride),
                                    rows: Int32(n),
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
                            timeline?.mark(\.encodeSeconds)
                            try clock.time(\.layerEvalSeconds) {
                                if let timeline { timeline.commit(commandBuffer) } else { commandBuffer.commit() }
                                committed.append(commandBuffer)
                                try wait(for: commandBuffer, value: signalValue)
                            }
                            timeline?.woke(commandBuffer)
                        } else {
                            timeline?.mark(\.encodeSeconds)
                            clock.time(\.layerEvalSeconds) {
                                if let timeline { timeline.commit(commandBuffer) } else { commandBuffer.commit() }
                                commandBuffer.waitUntilCompleted()
                            }
                            timeline?.woke(commandBuffer)
                            if let error = commandBuffer.error {
                                throw Qwen4Error.operatorInput(
                                    "native verify: the hit-chain command buffer failed: \(error)")
                            }
                            clock.timings.layerGPUSeconds += commandBuffer.gpuEndTime - commandBuffer.gpuStartTime
                        }
                        clock.timings.layerWaits += 1
                        try settle()
                        timeline?.mark(\.settleSeconds)

                        let ctrl = hitChain.readControl()
                        let encodedCount = encodedEnd - batchStart
                        let stopped = ctrl.stopped != 0
                        let hitEnd: Int
                        if stopped {
                            let missLayer = Int(ctrl.stoppedLayer)
                            guard missLayer >= batchStart && missLayer < encodedEnd else {
                                throw Qwen4Error.operatorInput(
                                    "native verify hit-chain: invalid stoppedLayer \(missLayer) for \(batchStart)..<\(encodedEnd)")
                            }
                            hitEnd = missLayer
                        } else {
                            guard Int(ctrl.completedLayers) == encodedCount else {
                                throw Qwen4Error.operatorInput(
                                    "native verify hit-chain: completed \(ctrl.completedLayers) of \(encodedCount) layers")
                            }
                            hitEnd = encodedEnd
                        }
                        verifyHitChainWindow.record(
                            encoded: encodedCount, completed: hitEnd - batchStart, stopped: stopped)

                        var completedHits = [(layer: Int, experts: [Int])]()
                        completedHits.reserveCapacity(hitEnd - batchStart)
                        for L in batchStart..<hitEnd {
                            let ids = layers[L].routedExperts(rows: n)
                            routing.append(ids)
                            let union = Array(Set(ids.flatMap { $0 })).sorted()
                            unions.append(union.count)
                            completedHits.append((L, union))
                            if splits {
                                trace?(.allHeld(unit: Qwen4Manifest.layerUnit(L), experts: union))
                            }
                        }
                        batchPin.complete(recordingHits: completedHits)
                        activePin = nil
                        timeline?.mark(\.routingSeconds)

                        if !stopped {
                            index = encodedEnd
                            return
                        }
                        missIndex = hitEnd
                    }

                    // Handle the miss (or bypassed) layer at `missIndex` (its front has
                    // already run and its intermediates are intact in `rowsWorkspace`).
                    let layer = layers[missIndex]
                    let ids = layer.routedExperts(rows: n)
                    routing.append(ids)
                    let union = Array(Set(ids.flatMap { $0 })).sorted()
                    unions.append(union.count)
                    timeline?.mark(\.routingSeconds)
                    func entries(_ run: [Int], stackRow: (Int) throws -> Int32) throws
                        -> [(stackRow: Int32, slots: [Int32])]
                    {
                        try run.map { expert in
                            (try stackRow(expert), ids.map { Int32($0.firstIndex(of: expert) ?? -1) })
                        }
                    }
                    func slotRow(_ operand: Qwen4ExpertOperand, _ expert: Int) throws -> Int32 {
                        guard let slot = operand.slot[expert] else {
                            throw Qwen4Error.operatorInput(
                                "native verify: expert \(expert) of layer \(missIndex) has no slot")
                        }
                        return slot
                    }
                    let unit = Qwen4Manifest.layerUnit(missIndex)
                    let width = Swift.max(1, heldPool.width)
                    if splits, union.count <= width {
                        try expertsStore.prefetch(unit: unit, experts: union)
                        timeline?.mark(\.prefetchSeconds)
                        guard let acquired = try expertsStore.heldOperand(unit: unit, experts: union, clock: clock) else {
                            throw Qwen4Error.operatorInput(
                                "native verify: an overlap of expert reads without a held pool")
                        }
                        timeline?.mark(\.operandSeconds)
                        if acquired.pending.isEmpty, let ready = acquired.ready {
                            trace?(.allHeld(unit: unit, experts: union))
                            let pairCount: Int
                            do {
                                try layer.bindExperts(ready.stacks)
                                pairCount = layer.setEntries(try entries(union) { try slotRow(ready, $0) }, first: 0)
                            } catch {
                                ready.complete()
                                throw error
                            }
                            back = (missIndex, ready, 0, pairCount)
                            timeline?.mark(\.bindSeconds)
                        } else {
                            let missing = Set(acquired.pending)
                            let hits = union.filter { !missing.contains($0) }
                            if !hits.isEmpty, let ready = acquired.ready {
                                let misses = acquired.pending
                                launched = ready
                                try layer.bindExperts(ready.stacks)
                                let hitPairs = layer.setEntries(try entries(hits) { try slotRow(ready, $0) }, first: 0)
                                timeline?.mark(\.bindSeconds)
                                guard let hitsCB = kernels.makeCommandBuffer(),
                                    let hitsEnc = kernels.makeComputeEncoder(on: hitsCB)
                                else { throw Qwen4Error.operatorInput("native verify: no command buffer") }
                                layer.encodeRowsExperts(hitsEnc, rows: n, first: 0, count: hitPairs)
                                hitsEnc.endEncoding()
                                if let event = kernels.orderEvent {
                                    let v = kernels.nextOrderEventValue()
                                    hitsCB.encodeSignalEvent(event, value: v)
                                    pendingHitsSignal = v
                                } else {
                                    pendingHitsSignal = nil
                                }
                                let retainedHits = layer.retainBoundExperts()
                                inFlightHitsRetention.append((ready, retainedHits.buffers, retainedHits.arrays))
                                hitsCB.commit()
                                timeline?.committed(hitsCB, \.hitsSeconds)
                                launchedHits = hitsCB
                                overlappedLayers += 1
                                trace?(.launched(unit: unit, hits: hits, misses: misses))
                                let rest = try expertsStore.operand(
                                    unit: unit, experts: misses, profile: nil, clock: clock, prefetched: true)
                                timeline?.mark(\.operandSeconds)
                                var slot = ready.slot
                                slot.merge(rest.slot) { _, missed in missed }
                                let combined = Qwen4ExpertOperand(
                                    stacks: rest.stacks, slot: slot, leases: ready.leases + rest.leases)
                                back = (missIndex, combined, hitPairs, 0)
                                launched = nil
                                try layer.bindExperts(rest.stacks)
                                let missPairs = layer.setEntries(
                                    try entries(misses) { try slotRow(rest, $0) }, first: hitPairs)
                                back = (missIndex, combined, hitPairs, missPairs)
                                timeline?.mark(\.bindSeconds)
                            } else {
                                acquired.ready?.complete()
                                let operand = try expertsStore.operand(
                                    unit: unit, experts: union, profile: nil, clock: clock, prefetched: true)
                                timeline?.mark(\.operandSeconds)
                                let pairCount: Int
                                do {
                                    try layer.bindExperts(operand.stacks)
                                    pairCount = layer.setEntries(
                                        try entries(union) { try slotRow(operand, $0) }, first: 0)
                                } catch {
                                    operand.complete()
                                    throw error
                                }
                                back = (missIndex, operand, 0, pairCount)
                                timeline?.mark(\.bindSeconds)
                            }
                        }
                    } else {
                        let runs =
                            union.count <= width
                            ? [union]
                            : try DeepSeekV41ExpertStaging.expertMajorRuns(
                                experts: union, width: width, placement: { (tile: $0, half: 0) })
                        var first = 0
                        for (number, run) in runs.enumerated() {
                            try expertsStore.prefetch(unit: unit, experts: run)
                            timeline?.mark(\.prefetchSeconds)
                            let operand = try expertsStore.operand(
                                unit: unit, experts: run, profile: nil, clock: clock, prefetched: true)
                            timeline?.mark(\.operandSeconds)
                            let pairCount: Int
                            do {
                                try layer.bindExperts(operand.stacks)
                                pairCount = layer.setEntries(
                                    try entries(run) { try slotRow(operand, $0) }, first: first)
                            } catch {
                                operand.complete()
                                throw error
                            }
                            timeline?.mark(\.bindSeconds)
                            if number + 1 < runs.count {
                                defer { operand.complete() }
                                guard let runCB = kernels.makeCommandBuffer(),
                                    let runEnc = kernels.makeComputeEncoder(on: runCB)
                                else {
                                    throw Qwen4Error.operatorInput("native verify: no command buffer or encoder")
                                }
                                layer.encodeRowsExperts(runEnc, rows: n, first: first, count: pairCount)
                                runEnc.endEncoding()
                                timeline?.mark(\.encodeSeconds)
                                clock.time(\.layerEvalSeconds) {
                                    if let timeline { timeline.commit(runCB) } else { runCB.commit() }
                                    runCB.waitUntilCompleted()
                                }
                                timeline?.woke(runCB)
                                if let error = runCB.error {
                                    throw Qwen4Error.operatorInput("native verify: a command buffer failed: \(error)")
                                }
                                clock.timings.layerGPUSeconds += runCB.gpuEndTime - runCB.gpuStartTime
                                clock.timings.layerWaits += 1
                                timeline?.mark(\.settleSeconds)
                            } else {
                                back = (missIndex, operand, first, pairCount)
                            }
                            first += pairCount
                        }
                    }
                    index = missIndex + 1
                }
            }
            if let parts = back.map({ ($0.index, $0.first, $0.count) }) {
                guard let finalCB = kernels.makeCommandBuffer() else {
                    throw Qwen4Error.operatorInput("native verify: no command buffer")
                }
                if let waitValue = pendingHitsSignal, let event = kernels.orderEvent {
                    finalCB.encodeWaitForEvent(event, value: waitValue)
                }
                guard let finalEnc = kernels.makeComputeEncoder(on: finalCB) else {
                    throw Qwen4Error.operatorInput("native verify: no compute encoder")
                }
                encodeBackAndFront(finalEnc, back: parts, front: nil)
                finalEnc.endEncoding()
                timeline?.mark(\.encodeSeconds)
                clock.time(\.layerEvalSeconds) {
                    if let timeline { timeline.commit(finalCB) } else { finalCB.commit() }
                    finalCB.waitUntilCompleted()
                }
                timeline?.woke(finalCB)
                if let error = finalCB.error {
                    throw Qwen4Error.operatorInput("native verify: a command buffer failed: \(error)")
                }
                clock.timings.layerGPUSeconds += finalCB.gpuEndTime - finalCB.gpuStartTime
                clock.timings.layerWaits += 1
                try settle()
                timeline?.mark(\.settleSeconds)
            }
        } else {
        for (index, layer) in layers.enumerated() {
            try autoreleasepool {
                var betweenEncode: ((MTLComputeCommandEncoder) -> Void)? = (index == 0) ? embedEncode : nil
                if index == split {
                    if let nativePLE, let stagedPLE, !profile {
                        let rowsIn = layer.rows!.hiddenIn
                        betweenEncode = { encoder in
                            nativePLE.encode(into: encoder, staged: stagedPLE, before: rowsIn, after: rowsIn)
                        }
                    } else if let nativePLE, let stagedPLE {
                        // Profiled verify: run PLE in its own CB between split - 1 and split.
                        try submit(front: nil)
                        let rowsIn = layer.rows!.hiddenIn
                        try encodeAndWait(clock) { encoder in
                            nativePLE.encode(into: encoder, staged: stagedPLE, before: rowsIn, after: rowsIn)
                        }
                        let finished = nativePLE.finishStates(staged: stagedPLE)
                        pleState = finished.state
                        pleStates = finished.states
                        pleAlreadyEvaluated = true
                        timeline?.mark(\.pleSeconds)
                    } else {
                        // The PLE addition reads the previous layer's finished rows.
                        try submit(front: nil)
                        let added = try addRowsPLE(at: index, model: model, tokens: tokens, state: state.ple, clock: clock)
                        pleState = added.state
                        pleStates = added.states
                        timeline?.mark(\.pleSeconds)
                    }
                }
                try submit(front: index, next: (index, front(after: index)), between: betweenEncode)
                let ids = layer.routedExperts(rows: n)
                routing.append(ids)
                let union = Array(Set(ids.flatMap { $0 })).sorted()
                unions.append(union.count)
                timeline?.mark(\.routingSeconds)
                /// Each expert of `run` with its row in the bound stack and each
                /// row's slot of it.
                func entries(_ run: [Int], stackRow: (Int) throws -> Int32) throws
                    -> [(stackRow: Int32, slots: [Int32])]
                {
                    try run.map { expert in
                        (try stackRow(expert), ids.map { Int32($0.firstIndex(of: expert) ?? -1) })
                    }
                }
                func slotRow(_ operand: Qwen4ExpertOperand, _ expert: Int) throws -> Int32 {
                    guard let slot = operand.slot[expert] else {
                        throw Qwen4Error.operatorInput("native verify: expert \(expert) of layer \(index) has no slot")
                    }
                    return slot
                }
                let unit = Qwen4Manifest.layerUnit(index)
                let width = Swift.max(
                    1, resident
                        ? (expertRunWidthForTesting ?? union.count)
                        : (expertRunWidthForTesting ?? model?.experts.held?.width ?? union.count))
                if splits, union.count <= width, let expertsStore {
                    try expertsStore.prefetch(unit: unit, experts: union)
                    guard let acquired = try expertsStore.heldOperand(unit: unit, experts: union, clock: clock) else {
                        throw Qwen4Error.operatorInput("native verify: an overlap of expert reads without a held pool")
                    }
                    if acquired.pending.isEmpty, let ready = acquired.ready {
                        trace?(.allHeld(unit: unit, experts: union))
                        let pairCount: Int
                        do {
                            try layer.bindExperts(ready.stacks)
                            pairCount = layer.setEntries(try entries(union) { try slotRow(ready, $0) }, first: 0)
                        } catch {
                            ready.complete()
                            throw error
                        }
                        back = (index, ready, 0, pairCount)
                        return
                    }
                    let missing = Set(acquired.pending)
                    let hits = union.filter { !missing.contains($0) }
                    if !hits.isEmpty, let ready = acquired.ready {
                        let misses = acquired.pending
                        launched = ready
                        try layer.bindExperts(ready.stacks)
                        let hitPairs = layer.setEntries(try entries(hits) { try slotRow(ready, $0) }, first: 0)
                        guard let commandBuffer = kernels.makeCommandBuffer(),
                            let encoder = kernels.makeComputeEncoder(on: commandBuffer)
                        else { throw Qwen4Error.operatorInput("native verify: no command buffer") }
                        layer.encodeRowsExperts(encoder, rows: n, first: 0, count: hitPairs)
                        encoder.endEncoding()
                        if let event = kernels.orderEvent {
                            let v = kernels.nextOrderEventValue()
                            commandBuffer.encodeSignalEvent(event, value: v)
                            pendingHitsSignal = v
                        }
                        let retainedHits = layer.retainBoundExperts()
                        inFlightHitsRetention.append((ready, retainedHits.buffers, retainedHits.arrays))
                        commandBuffer.commit()
                        launchedHits = commandBuffer
                        overlappedLayers += 1
                        trace?(.launched(unit: unit, hits: hits, misses: misses))
                        let rest = try expertsStore.operand(
                            unit: unit, experts: misses, profile: nil, clock: clock, prefetched: true)
                        var slot = ready.slot
                        slot.merge(rest.slot) { _, missed in missed }
                        let combined = Qwen4ExpertOperand(
                            stacks: rest.stacks, slot: slot, leases: ready.leases + rest.leases)
                        back = (index, combined, hitPairs, 0)
                        launched = nil
                        try layer.bindExperts(rest.stacks)
                        let missPairs = layer.setEntries(try entries(misses) { try slotRow(rest, $0) }, first: hitPairs)
                        back = (index, combined, hitPairs, missPairs)
                        return
                    }
                    acquired.ready?.complete()
                    let operand = try expertsStore.operand(
                        unit: unit, experts: union, profile: nil, clock: clock, prefetched: true)
                    let pairCount: Int
                    do {
                        try layer.bindExperts(operand.stacks)
                        pairCount = layer.setEntries(try entries(union) { try slotRow(operand, $0) }, first: 0)
                    } catch {
                        operand.complete()
                        throw error
                    }
                    back = (index, operand, 0, pairCount)
                    return
                }
                let runs =
                    union.count <= width
                    ? [union]
                    : try DeepSeekV41ExpertStaging.expertMajorRuns(
                        experts: union, width: width, placement: { (tile: $0, half: 0) })
                if runs.count > 1 { ahead = nil }
                var first = 0
                for (number, run) in runs.enumerated() {
                    // Every expert in the layer's own stacks, or the run's
                    // lease of the held pool. The pool's own wait is charged to
                    // `expertWaitSeconds`.
                    var operand: Qwen4ExpertOperand?
                    if !resident, let expertsStore {
                        try expertsStore.prefetch(unit: unit, experts: run)
                        timeline?.mark(\.prefetchSeconds)
                        operand = try expertsStore.operand(
                            unit: unit, experts: run, profile: nil, clock: clock, prefetched: true)
                        timeline?.mark(\.operandSeconds)
                    }
                    let pairCount: Int
                    do {
                        try layer.bindExperts(operand?.stacks)
                        pairCount = layer.setEntries(
                            try entries(run) { expert in
                                guard let operand else { return Int32(expert) }
                                return try slotRow(operand, expert)
                            }, first: first)
                    } catch {
                        operand?.complete()
                        throw error
                    }
                    timeline?.mark(\.bindSeconds)
                    if number + 1 < runs.count {
                        // A run before the last: its own command buffer, its
                        // slots free once it has run.
                        if chains {
                            guard
                                let made = chained({ encoder in
                                    layer.encodeRowsExperts(encoder, rows: n, first: first, count: pairCount)
                                })
                            else {
                                operand?.complete()
                                throw Qwen4Error.operatorInput("native verify: no command buffer or encoder")
                            }
                            timeline?.mark(\.encodeSeconds)
                            if let timeline { timeline.commit(made.buffer) } else { made.buffer.commit() }
                            committed.append(made.buffer)
                            if number + 2 == runs.count {
                                let lastRun = runs[number + 1]
                                let lastPairs = lastRun.reduce(0) { sum, expert in
                                    sum + ids.reduce(0) { $0 + ($1.contains(expert) ? 1 : 0) }
                                }
                                encodeAhead(
                                    index: index, first: first + pairCount, count: lastPairs,
                                    front: front(after: index))
                            }
                            do {
                                try clock.time(\.layerEvalSeconds) { try wait(for: made.buffer, value: made.value) }
                            } catch {
                                made.buffer.waitUntilCompleted()
                                operand?.complete()
                                throw error
                            }
                            timeline?.woke(made.buffer)
                            clock.timings.layerWaits += 1
                            operand?.complete()
                            timeline?.mark(\.settleSeconds)
                        } else {
                            defer { operand?.complete() }
                            try runRows(
                                [experts(index, first: first, count: pairCount)], profiling: &profiling, clock: clock)
                        }
                    } else {
                        back = (index, operand, first, pairCount)
                    }
                    first += pairCount
                }
            }
        }
        try submit(front: nil)
        }
        for buffer in committed {
            buffer.waitUntilCompleted()
            clock.timings.layerGPUSeconds += buffer.gpuEndTime - buffer.gpuStartTime
            if let error = buffer.error {
                throw Qwen4Error.operatorInput("native verify: a command buffer failed: \(error)")
            }
        }
        if let nativePLE, let stagedPLE, !pleAlreadyEvaluated {
            let finished = nativePLE.finishStates(staged: stagedPLE)
            pleState = finished.state
            pleStates = finished.states
            pleAlreadyEvaluated = true
        }
        if var gaps = timeline?.finish() {
            gaps.aheadBuffers = aheadBuffers
            clock.timings.walk = clock.timings.walk.adding(gaps)
        }
        withExtendedLifetime((self, held, heldHandles)) {}
        if let profiling {
            for index in profiledLayers {
                let layer = layers[index]
                let seconds = profiling[index] ?? []
                guard seconds.count == layer.rowsDispatchNames.count, seconds.allSatisfy({ $0 != nil }) else {
                    throw Qwen4Error.operatorInput("native verify: layer \(index)'s profile missed a dispatch")
                }
                clock.timings.nativeDispatchProfiles.append(
                    Qwen4NativeDispatchProfile(
                        layer: index, kind: layer.kind.rawValue, names: layer.rowsDispatchNames,
                        gpuSeconds: seconds.map { $0! }, readBytes: seconds.map { _ in 0 }))
            }
        }

        // What the pass leaves: the states after every row.
        var nextLayers = state.layers
        var pending = [MLXArray]()
        for (index, layer) in layers.enumerated() {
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
                        positions: (previous?.positions ?? 0) + n))
            case .sparseAttention(var cache):
                layer.commitRows(count: n, to: &cache)
                pending += cache.arrays
                nextLayers[index] = .sparseAttention(cache)
            }
        }
        return VerifyOutput(
            hidden: layers[layers.count - 1].rowsOutputHidden(n), layers: nextLayers, ple: pleState,
            pleStates: pleStates, routing: routing, unions: unions, pending: pending,
            rollback: VerifyRollback(verify: verifies, rows: n, before: before),
            overlappedLayers: overlappedLayers, aheadBuffers: aheadBuffers,
            pleAlreadyEvaluated: pleAlreadyEvaluated)
    }

    /// The states after the first `kept` rows of the verify `record` left
    /// `layers` (its rows' states), its Gated DeltaNet states written in
    /// place: each recurrence replayed for the kept rows from the state
    /// before the pass, each convolution state the last rows of the state
    /// before and the kept rows' inputs. The caller truncates the caches.
    func rollback(_ record: VerifyRollback, keeping kept: Int, layers states: inout [Qwen4ModelState.Layer])
        throws
    {
        guard record.verify == verifies else {
            throw Qwen4Error.operatorInput(
                "native rollback: the rows of verify \(record.verify) were written over by verify \(verifies)")
        }
        guard kept >= 1, kept < record.rows, states.count == layers.count else {
            throw Qwen4Error.operatorInput("native rollback: \(kept) rows of a \(record.rows)-row pass")
        }
        var held = [MLXArray]()
        var heldHandles = [Qwen4GatedDeltaNet.NativeStateHandle]()
        var replays = [(layer: Qwen4NativeLayer, stateIn: Qwen4NativeLayer.Ref, stateOut: Qwen4NativeLayer.Ref)]()
        var restored = [Int: Qwen4GatedDeltaNet.State]()
        for (index, layer) in layers.enumerated() {
            guard case .gatedDeltaNet(let after?) = states[index] else { continue }
            guard let entry = record.before[index] else {
                throw Qwen4Error.operatorInput("native rollback: layer \(index) kept no state before the pass")
            }
            let previous = entry
            let g = layer.shape.gatedDeltaNet
            let recurrentOut: Qwen4NativeLayer.Ref
            let convOut: Qwen4NativeLayer.Ref
            let afterHandle = after.nativeHandle
            let recurrentByteCount: Int
            if let afterHandle, let direct = afterHandle.directBuffers(for: kernels.device) {
                heldHandles.append(afterHandle)
                recurrentOut = Qwen4NativeLayer.Ref(direct.recurrent)
                convOut = Qwen4NativeLayer.Ref(direct.conv)
                recurrentByteCount = afterHandle.recurrentByteCount
            } else {
                guard let recRef = try pool.bind(after.recurrent), let convRef = try pool.bind(after.convInputs)
                else {
                    throw Qwen4Error.operatorInput("native rollback: layer \(index)'s state is not where the pass left it")
                }
                held += [after.recurrent, after.convInputs]
                recurrentOut = recRef
                convOut = convRef
                recurrentByteCount = after.recurrent.nbytes
            }
            let stateIn: Qwen4NativeLayer.Ref
            let prevDirect = previous?.nativeHandle?.directBuffers(for: kernels.device)
            if let prevHandle = previous?.nativeHandle, let prevDirect {
                heldHandles.append(prevHandle)
                stateIn = Qwen4NativeLayer.Ref(prevDirect.recurrent)
            } else if let previous, let bound = try pool.bind(previous.recurrent) {
                held.append(previous.recurrent)
                stateIn = bound
            } else if let previous {
                Qwen4NativeLayer.copy(previous.recurrent, into: recurrentOut)
                stateIn = recurrentOut
            } else {
                memset(recurrentOut.contents, 0, recurrentByteCount)
                stateIn = recurrentOut
            }
            // The convolution's last `K - 1` inputs after the kept rows.
            let rowBytes = kernels.activationBytes * g.convChannels
            let keptRows = g.convKernel - 1
            let keptBytes = keptRows * rowBytes
            if kept >= keptRows {
                let srcOffset = (kept - keptRows) * rowBytes
                convOut.contents.copyMemory(
                    from: layer.rawConvolutionRows() + srcOffset, byteCount: keptBytes)
            } else {
                let fromPrev = keptRows - kept
                let fromPrevBytes = fromPrev * rowBytes
                let prevOffset = kept * rowBytes
                if let prevDirect {
                    memmove(convOut.contents, prevDirect.conv.contents() + prevOffset, fromPrevBytes)
                } else if let previous {
                    let prevData = previous.convInputs.asData(access: .copy).data
                    guard prevData.count == keptBytes else {
                        throw Qwen4Error.operatorInput(
                            "native rollback: layer \(index)'s convolution state is \(prevData.count) B")
                    }
                    prevData.withUnsafeBytes {
                        convOut.contents.copyMemory(from: $0.baseAddress! + prevOffset, byteCount: fromPrevBytes)
                    }
                } else {
                    memset(convOut.contents, 0, fromPrevBytes)
                }
                (convOut.contents + fromPrevBytes).copyMemory(
                    from: layer.rawConvolutionRows(), byteCount: kept * rowBytes)
            }
            replays.append((layer, stateIn, recurrentOut))
            if let afterHandle, afterHandle.directBuffers(for: kernels.device) != nil {
                restored[index] = Qwen4GatedDeltaNet.State(
                    nativeHandle: afterHandle, positions: (previous?.positions ?? 0) + kept)
            } else {
                restored[index] = Qwen4GatedDeltaNet.State(
                    convInputs: after.convInputs, recurrent: after.recurrent,
                    positions: (previous?.positions ?? 0) + kept)
            }
        }
        if !replays.isEmpty {
            kernels.refreshResidencyIfIdle()
            _ = try withExtendedLifetime((self, held, heldHandles, replays)) {
                try Qwen4NativeLayer.run(on: kernels) { commandBuffer in
                    guard let encoder = kernels.makeComputeEncoder(on: commandBuffer) else {
                        throw Qwen4Error.operatorInput("native rollback: no compute encoder")
                    }
                    // Each layer writes its own `stateOut` (its `out` scratch
                    // is unread after rollback), so all layers can overlap in
                    // the concurrent encoder.
                    for replay in replays {
                        replay.layer.encodeRecurrence(
                            encoder, rows: kept, stateIn: replay.stateIn, stateOut: replay.stateOut,
                            out: rowsWorkspace!.gatedNormed)
                    }
                    encoder.endEncoding()
                }
            }
        }
        for (index, state) in restored { states[index] = .gatedDeltaNet(state) }
        kernels.pruneDeadKVWrappers()
    }

    /// The rows' PLE addition before layer `layer`, as the MLX verify makes
    /// it (``Qwen4Model/runPLEVerify(hidden:tokens:weights:state:)``), into
    /// the layer's input rows.
    private func addRowsPLE(
        at layer: Int, model: Qwen4Model?, tokens: [Int], state: Qwen4PLE.State, clock: Qwen4PassClock
    ) throws -> (state: Qwen4PLE.State, states: [Qwen4PLE.State]) {
        guard let pleWeights, let model else {
            throw Qwen4Error.operatorInput("native verify: no PLE weights or model")
        }
        let before = layers[layer - 1].rowsOutputHidden(tokens.count)
        let result = try clock.time(\.ngramSeconds) {
            try model.runPLEVerify(hidden: before, tokens: tokens, weights: pleWeights, state: state)
        }
        eval([result.hidden] + result.states.compactMap(\.convolution))
        try layers[layer].setRowsHidden(result.hidden)
        return (result.state, result.states)
    }

    /// `work` in order in one command buffer, committed and waited for
    /// (``encodeAndWait(_:_:)``). In a profiled pass, each dispatch of a
    /// layer in `profiling` goes into a command buffer of its own and the
    /// rest into buffers between them, all committed in order on the pass's
    /// one queue, so each sees the buffer before it as the dispatches of one
    /// encoder see each other; the host still waits once, every buffer's GPU
    /// seconds go to the clock, and each profiled dispatch's are added to
    /// its entry in `profiling`.
    private func runRows(
        _ work: [RowsWork], profiling: inout [Int: [Double?]]?, waitEventValue: UInt64? = nil,
        clock: Qwen4PassClock
    ) throws {
        guard let profiled = profiling.map({ Set($0.keys) }), work.contains(where: { profiled.contains($0.layer) })
        else {
            try encodeAndWait(clock, waitEventValue: waitEventValue) { encoder in
                for (index, item) in work.enumerated() {
                    if index > 0 { kernels.barrier(encoder) }
                    item.encode(encoder, nil)
                }
            }
            return
        }
        let buffers = try clock.time(\.layerEvalSeconds) {
            var buffers = [(buffer: MTLCommandBuffer, dispatch: (layer: Int, index: Int)?)]()
            var previousSignal = waitEventValue
            func commit(_ dispatch: (layer: Int, index: Int)?, _ body: (MTLComputeCommandEncoder) -> Void) throws {
                guard let commandBuffer = kernels.makeCommandBuffer() else {
                    throw Qwen4Error.operatorInput("native verify: no command buffer or encoder")
                }
                if let prev = previousSignal, let event = kernels.orderEvent {
                    commandBuffer.encodeWaitForEvent(event, value: prev)
                }
                guard let encoder = kernels.makeComputeEncoder(on: commandBuffer) else {
                    throw Qwen4Error.operatorInput("native verify: no command buffer or encoder")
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
            var batch = [RowsWork]()
            func flush() throws {
                guard !batch.isEmpty else { return }
                let items = batch
                batch = []
                try commit(nil) { encoder in
                    for (index, item) in items.enumerated() {
                        if index > 0 { kernels.barrier(encoder) }
                        item.encode(encoder, nil)
                    }
                }
            }
            do {
                for item in work {
                    guard profiled.contains(item.layer) else {
                        batch.append(item)
                        continue
                    }
                    try flush()
                    for index in item.range {
                        try commit((item.layer, index)) { item.encode($0, index) }
                    }
                }
                try flush()
            } catch {
                // Nothing the committed buffers write is read before they end.
                for (buffer, _) in buffers { buffer.waitUntilCompleted() }
                throw error
            }
            for (buffer, _) in buffers { buffer.waitUntilCompleted() }
            return buffers
        }
        for (buffer, dispatch) in buffers {
            if let error = buffer.error {
                throw Qwen4Error.operatorInput("native verify: a command buffer failed: \(error)")
            }
            let seconds = buffer.gpuEndTime - buffer.gpuStartTime
            clock.timings.layerGPUSeconds += seconds
            if let dispatch, let entries = profiling?[dispatch.layer] {
                profiling?[dispatch.layer]?[dispatch.index] = (entries[dispatch.index] ?? 0) + seconds
            }
        }
        clock.timings.layerWaits += 1
    }

    /// `body` in one compute encoder of one command buffer, committed and
    /// waited for: one host wait, its GPU seconds to the clock.
    private func encodeAndWait(
        _ clock: Qwen4PassClock, waitEventValue: UInt64? = nil, _ body: (MTLComputeCommandEncoder) -> Void
    ) throws {
        let timing = try clock.time(\.layerEvalSeconds) {
            try Qwen4NativeLayer.run(on: kernels) { commandBuffer in
                if let waitEventValue, let event = kernels.orderEvent {
                    commandBuffer.encodeWaitForEvent(event, value: waitEventValue)
                }
                guard let encoder = kernels.makeComputeEncoder(on: commandBuffer) else {
                    throw Qwen4Error.operatorInput("native verify: no compute encoder")
                }
                body(encoder)
                encoder.endEncoding()
            }
        }
        clock.timings.layerGPUSeconds += timing.gpuSeconds
        clock.timings.layerWaits += 1
    }
}

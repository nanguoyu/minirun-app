import Foundation
import MLX
import MLXBridge
import StorageCore

/// How a verify pass computes its `K` rows (`docs/design/qwen4-mtp.md`,
/// section 3).
public enum Qwen4VerifyMode: String, Codable, Sendable, CaseIterable {
    /// Every operation on one row at a time, as a decode step runs it. The
    /// pass shares only the weight reads: the streamed layer and head bytes
    /// once, the routed experts as one union. Identical to decode by
    /// construction; the reference the batched form is held to.
    case rows
    /// The affine products, the hyper-connection mixers, the residual
    /// updates, the routed and shared experts, the final mixer and the head
    /// on all `K` rows at once; the router, the PLE layer and QSA's attention
    /// row by row, the Gated DeltaNet rule position after position. Identical
    /// to decode because every batched operation computes each row as a
    /// one-row operation does: MLX runs an affine product of fewer rows than
    /// its batch limit (6 or more) with the vector kernel row by row, a
    /// routed expert product is a gather of one-row products, and the
    /// elementwise operations and the reductions over one row or over the
    /// slots of one row do not depend on the other rows. The router's
    /// unquantised product would change kernel with the row count, so it is
    /// not batched. `Qwen4VerifyPassTests` holds every row to the decode loop
    /// bit for bit.
    case batched
}

/// Thread-safe lazy host materialization for `[K, vocabulary]` verify logits.
final class Qwen4LazyHostRowLogits: @unchecked Sendable {
    private let lock = NSLock()
    private var array: MLXArray?
    private var nativeBuffer: Qwen4NativeLogitsBuffer?
    private let rowCount: Int
    private let vocabularySize: Int
    private var cachedRows: [Int: [Float]] = [:]
    private var cachedAll: [[Float]]?

    init(rows: [[Float]]) {
        self.cachedAll = rows
        self.rowCount = rows.count
        self.vocabularySize = rows.first?.count ?? 0
    }

    init(array: MLXArray, rows: Int, vocabularySize: Int) {
        self.array = array
        self.rowCount = rows
        self.vocabularySize = vocabularySize
    }

    init(nativeBuffer: Qwen4NativeLogitsBuffer) {
        self.nativeBuffer = nativeBuffer
        self.rowCount = nativeBuffer.rows
        self.vocabularySize = nativeBuffer.vocabularySize
    }

    func row(_ index: Int) -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        if let cachedAll { return cachedAll[index] }
        if let cached = cachedRows[index] { return cached }
        if let nativeBuffer {
            let values = nativeBuffer.row(index)
            cachedRows[index] = values
            if cachedRows.count == rowCount {
                cachedAll = (0..<rowCount).map { cachedRows[$0]! }
                cachedRows.removeAll()
                self.nativeBuffer = nil
            }
            return values
        }
        guard let array else { return [] }
        let values = array[index].asType(.float32).asArray(Float.self)
        cachedRows[index] = values
        return values
    }

    func allRows() -> [[Float]] {
        lock.lock()
        defer { lock.unlock() }
        if let cachedAll { return cachedAll }
        if let nativeBuffer {
            let rows = nativeBuffer.allRows()
            cachedAll = rows
            cachedRows.removeAll()
            self.nativeBuffer = nil
            return rows
        }
        guard let array else { return [] }
        let flat = array.asType(.float32).asArray(Float.self)
        let v = vocabularySize
        let rows = (0..<rowCount).map { Array(flat[($0 * v)..<(($0 + 1) * v)]) }
        cachedAll = rows
        cachedRows.removeAll()
        self.array = nil
        return rows
    }
}

/// One verify pass: `K` rows of logits, the streams the MTP head consumes,
/// and what a rollback needs.
public struct Qwen4VerifyStep {
    private let logitsStorage: Qwen4LazyHostRowLogits
    /// `[K][vocabulary]` float32 logits; row `j` predicts the token after the
    /// pass's row `j`. Materialized lazily on first access.
    public var logits: [[Float]] { logitsStorage.allRows() }
    public let greedy: [Int]
    /// `[K, S*D]`: every row's pre-mixer streams.
    public let preMixerStreams: MLXArray
    /// `[layer][row]` routed expert ids, descending score.
    public let routing: [[[Int]]]
    /// `[layer]` distinct routed experts the pass read for its rows.
    public let unionExperts: [Int]
    public let seconds: Double
    public var timings = Qwen4PassTimings()
    /// What the read-ahead threads did during this pass; nil without them.
    public var streamReader: Qwen4StreamReaderPass?
    /// The pass's first position.
    public let start: Int
    /// For each Gated DeltaNet layer, the state before the pass and each
    /// row's rule inputs: a few tens of kB a row, from which a rollback
    /// replays.
    let gatedDeltaNet: [Int: (before: Qwen4GatedDeltaNet.State, rows: [Qwen4GatedDeltaNet.RowInputs])]
    /// The PLE state after each row.
    let pleStates: [Qwen4PLE.State]
    /// A pass of several rows through the native layers: what its rollback
    /// replays from (``Qwen4NativePass/rollback(_:keeping:layers:)``) in
    /// place of ``gatedDeltaNet``.
    let native: Qwen4NativePass.VerifyRollback?

    init(
        logitsStorage: Qwen4LazyHostRowLogits, greedy: [Int], preMixerStreams: MLXArray,
        routing: [[[Int]]], unionExperts: [Int], seconds: Double,
        timings: Qwen4PassTimings = Qwen4PassTimings(), start: Int,
        gatedDeltaNet: [Int: (before: Qwen4GatedDeltaNet.State, rows: [Qwen4GatedDeltaNet.RowInputs])],
        pleStates: [Qwen4PLE.State], native: Qwen4NativePass.VerifyRollback? = nil
    ) {
        self.logitsStorage = logitsStorage
        self.greedy = greedy
        self.preMixerStreams = preMixerStreams
        self.routing = routing
        self.unionExperts = unionExperts
        self.seconds = seconds
        self.timings = timings
        self.start = start
        self.gatedDeltaNet = gatedDeltaNet
        self.pleStates = pleStates
        self.native = native
    }

    public var rows: Int { greedy.count }

    /// Materialize a single row `index` of float32 logits on the host without
    /// copying the other rows.
    public func logits(row index: Int) -> [Float] {
        logitsStorage.row(index)
    }

    /// Deferred host-logits accessor for row `index`.
    public func logitsProvider(row index: Int) -> @Sendable () -> [Float] {
        let storage = logitsStorage
        return { storage.row(index) }
    }

    /// Bytes the rollback's replay inputs hold.
    public var replayBytes: Int {
        gatedDeltaNet.values.reduce(0) { total, entry in
            total + entry.rows.reduce(0) { $0 + $1.bytes }
        }
    }
}

extension Qwen4Model {

    /// `tokens` at positions `state.position ..< state.position + K`: the
    /// pending token and `K - 1` drafts, every row computed as a one-token
    /// decode step computes it (``Qwen4VerifyMode``). The streamed weights
    /// are read once for the pass, as one decode step reads them, and each
    /// layer's routed experts once for the union of its rows. The state
    /// advances by all `K` rows; ``rollback(_:keeping:after:)`` takes it back
    /// to the rows the walk accepted. `onLayerCompleted` is told each layer's
    /// boundary after its own evaluation, as ``decode(_:state:onLayerCompleted:)``
    /// tells a decode step's.
    ///
    /// With ``Qwen4ModelOptions/nativeDecode``, the rows go through
    /// ``Qwen4NativePass`` as decode steps there would take them, whatever
    /// `mode` says: one row as a native step, several in one native pass
    /// (``Qwen4NativePass/verify(hidden:tokens:state:model:clock:)``). Rows
    /// that reach the first selecting position, where a decode step leaves
    /// the native pass, go through MLX's (``verifyRowLimit(state:)``).
    ///
    /// Either way, once prepared, the pass is followed by one FMA sample
    /// after its seconds were taken, as a decode step is.
    public func verify(
        _ tokens: [Int], state: inout Qwen4ModelState, mode: Qwen4VerifyMode = .batched,
        writeLogits: Bool = true,
        onLayerCompleted: ((_ completed: Int, _ total: Int) -> Void)? = nil
    ) throws -> Qwen4VerifyStep {
        var step = try verifyPass(
            tokens, state: &state, mode: mode, writeLogits: writeLogits,
            onLayerCompleted: onLayerCompleted)
        samplePassFMA(into: &step.timings)
        return step
    }

    /// ``verify(_:state:mode:writeLogits:onLayerCompleted:)`` without its FMA sample.
    private func verifyPass(
        _ tokens: [Int], state: inout Qwen4ModelState, mode: Qwen4VerifyMode,
        writeLogits: Bool,
        onLayerCompleted: ((_ completed: Int, _ total: Int) -> Void)?
    ) throws -> Qwen4VerifyStep {
        let started = MonotonicClock.now()
        MetalCommandTimeline.mark("pass verify \(tokens.count)")
        let readerAtStart = streamReadAhead
        let clock = Qwen4PassClock()
        let config = self.config
        let rows = tokens.count
        let start = state.position
        guard rows >= 1, start + rows <= config.maximumPositionCount else {
            throw Qwen4Error.operatorInput("a verify pass of \(rows) rows at position \(start)")
        }
        guard state.layers.count == plan.layers.count,
            state.rollbackWindow == options.rollbackWindow
        else {
            throw Qwen4Error.operatorInput("the state was not made by this model")
        }
        guard options.rollbackWindow == 0 else {
            throw Qwen4Error.configuration(
                "a verify pass rolls back by replay; this model keeps checkpoints "
                    + "(rollback window \(options.rollbackWindow))")
        }
        for token in tokens where !(0..<config.vocabularySize).contains(token) {
            throw Qwen4Error.operatorInput("token \(token) is outside the vocabulary")
        }
        experts.countingPhase = .decode
        passPhase = "verify"
        if options.nativeDecode {
            if rows <= Qwen4NativeLayerRowsKernels.maximumRows, try usesNativeDecode(state: state)
            {
                return try nativeVerify(
                    tokens, state: &state, started: started, clock: clock, readerAtStart: readerAtStart,
                    writeLogits: writeLogits, onLayerCompleted: onLayerCompleted)
            }
            nativeVerifyFallbackPasses += 1
        }
        let dtype = options.activationDType
        let convention = container.behaviour.normConvention
        let eps = config.rmsNormEpsilon
        let streams = config.hyperConnectionCount
        let topK = config.expertsPerToken

        func split(_ x: MLXArray) -> [MLXArray] {
            (0..<rows).map { x[$0..<($0 + 1)] }
        }
        func joined(_ parts: [MLXArray]) -> MLXArray {
            parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
        }
        func mix(_ x: MLXArray, _ weights: Qwen4GatedResidual.Weights) throws
            -> (mixed: MLXArray, inject: MLXArray?)
        {
            switch mode {
            case .batched:
                let result = try Qwen4GatedResidual.mix(
                    x, weights: weights, convention: convention, eps: eps)
                return (result.mixed, result.inject)
            case .rows:
                let parts = try split(x).map {
                    try Qwen4GatedResidual.mix($0, weights: weights, convention: convention, eps: eps)
                }
                let injects = parts.compactMap(\.inject)
                return (joined(parts.map(\.mixed)), injects.isEmpty ? nil : joined(injects))
            }
        }
        func update(_ residual: MLXArray, _ branch: MLXArray, _ inject: MLXArray) throws -> MLXArray {
            switch mode {
            case .batched:
                return try Qwen4GatedResidual.update(residual: residual, branch: branch, inject: inject)
            case .rows:
                let r = split(residual)
                let b = split(branch)
                let i = split(inject)
                return joined(
                    try (0..<rows).map {
                        try Qwen4GatedResidual.update(residual: r[$0], branch: b[$0], inject: i[$0])
                    })
            }
        }

        let embedded = Qwen4AffineRows.dequantize(
            try container.embeddingRows(tokens), mode: options.rowDequantization
        ).asType(dtype)
        var hidden = try Qwen4Embedding.streams(embedded, count: streams)

        var layers = state.layers
        var ple = state.ple
        var pleStates = [Qwen4PLE.State]()
        var replay = [Int: (before: Qwen4GatedDeltaNet.State, rows: [Qwen4GatedDeltaNet.RowInputs])]()
        var routing = [[[Int]]]()
        var unions = [Int]()
        // Inter-layer `asyncEval` wins strongly on narrow passes (K <= 2, i.e.
        // single-token decode and MTP d=1), whereas wider verify passes
        // (K >= 3, MTP d>=2) already saturate the GPU per layer and regressed
        // on M1 Max cold-cache A/B runs (verify 0.253s -> 0.305-0.320s, draft
        // 0.020s -> 0.029s) when deferring state across layers.
        let asyncInterLayer =
            options.interLayerAsyncEval && rows <= 2 && pinnedLayers != nil
            && pinnedFinalMixer != nil && (experts.isResident || experts.held != nil)
        var previousOperand: Qwen4ExpertOperand?
        var deferredStates = [MLXArray]()
        defer {
            previousOperand?.complete()
        }

        for spec in plan.layers {
            let layer = spec.index
            try autoreleasepool {
                var layerState = [MLXArray]()
                let weights: Qwen4LayerWeights
                if let pinned = pinnedLayers?[layer] {
                    weights = pinned
                } else {
                    let bytes = try streamed(layer, clock: clock, head: false)
                    weights = try loadLayer(spec, arrays: container.adoptTensors(bytes))
                }
                // The PLE layer: batch all `K` tokens' n-gram row reads into
                // one table lookup and one `eval`, then advance the convolution
                // state row by row so every row matches decode bit for bit.
                if let pleWeights = weights.ple {
                    let pleResult = try clock.time(\.ngramSeconds) {
                        try runPLEVerify(
                            hidden: hidden, tokens: tokens, weights: pleWeights, state: ple)
                    }
                    hidden = pleResult.hidden
                    ple = pleResult.state
                    pleStates = pleResult.states
                    eval([hidden] + pleStates.compactMap(\.convolution))
                }

                let attention = try mix(hidden, weights.attentionMixer)
                guard let inject = attention.inject else {
                    throw Qwen4Error.operatorInput("layer \(layer)'s attention mixer has no inject")
                }
                let branch: MLXArray
                switch (weights.mixer, layers[layer]) {
                case (.gatedDeltaNet(let w), .gatedDeltaNet(let previous)):
                    let g = gatedDeltaNetGeometry
                    let before = previous ?? .zero(geometry: g, dtype: dtype)
                    switch mode {
                    case .batched:
                        let result = try Qwen4GatedDeltaNet.verifyRows(
                            attention.mixed, weights: w, geometry: g, state: before)
                        branch = result.output
                        layers[layer] = .gatedDeltaNet(result.state)
                        layerState += [result.state.convInputs, result.state.recurrent]
                        replay[layer] = (before, result.rows)
                    case .rows:
                        var current = before
                        var outputs = [MLXArray]()
                        var inputs = [Qwen4GatedDeltaNet.RowInputs]()
                        for row in split(attention.mixed) {
                            let result = try Qwen4GatedDeltaNet.verifyRows(
                                row, weights: w, geometry: g, state: current)
                            outputs.append(result.output)
                            inputs += result.rows
                            current = result.state
                        }
                        branch = joined(outputs)
                        layers[layer] = .gatedDeltaNet(current)
                        layerState += [current.convInputs, current.recurrent]
                        replay[layer] = (before, inputs)
                    }
                case (.sparseAttention(let w), .sparseAttention(var cache)):
                    let result = try Qwen4SparseAttention.verify(
                        hidden: attention.mixed, geometry: attentionGeometry, weights: w,
                        cache: &cache)
                    branch = result.output
                    layerState += cache.arrays
                    layers[layer] = .sparseAttention(cache)
                default:
                    throw Qwen4Error.operatorInput("layer \(layer)'s weights and state disagree")
                }
                hidden = try update(hidden, branch, inject)

                let feedForward = try mix(hidden, weights.feedForwardMixer)
                guard let feedForwardInject = feedForward.inject else {
                    throw Qwen4Error.operatorInput("layer \(layer)'s MLP mixer has no inject")
                }
                let moe = try verifyMixtureOfExperts(
                    feedForward.mixed, weights: weights, unit: Qwen4Manifest.layerUnit(layer),
                    mode: mode, clock: clock)
                if let finished = previousOperand {
                    finished.complete()
                    previousOperand = nil
                }
                var operandToRelease = moe.operand
                defer { operandToRelease?.complete() }
                routing.append(moe.ids)
                unions.append(moe.union)
                hidden = try update(hidden, moe.output, feedForwardInject)
                let layerOutputs = [hidden] + layerState
                if asyncInterLayer {
                    if let operand = operandToRelease {
                        operand.fence([hidden])
                        previousOperand = operand
                        operandToRelease = nil
                    }
                    deferredStates += layerState
                    clock.time(\.layerEvalSeconds) { asyncEval(layerOutputs) }
                } else {
                    clock.time(\.layerEvalSeconds) { eval(layerOutputs) }
                }
            }
            clock.timings.layers += 1
            MetalCommandTimeline.mark("layer \(layer)")
            onLayerCompleted?(layer + 1, plan.layers.count)
        }

        MetalCommandTimeline.mark("head")
        let finalMixer: Qwen4GatedResidual.Weights
        if let pinnedFinalMixer {
            finalMixer = pinnedFinalMixer
        } else {
            let bytes = try streamed(plan.layers.count, clock: clock, head: false)
            finalMixer = try loadFinalMixer(arrays: container.adoptTensors(bytes))
        }
        let mixed = try mix(hidden, finalMixer).mixed
        let drainArrays = [hidden] + deferredStates
        let logits: MLXArray
        let greedy: [Int]
        if pinnedHead != nil {
            let headStarted = MonotonicClock.now()
            switch mode {
            case .batched:
                logits = try headLogits(mixed, clock: clock)
            case .rows:
                logits = try headLogitsRowByRow(split(mixed), clock: clock)
            }
            guard logits.ndim == 2, logits.shape[0] == rows,
                logits.shape[1] == config.vocabularySize
            else {
                throw Qwen4Error.operatorInput(
                    "a verify pass of \(rows) rows gave logits of shape \(logits.shape)")
            }
            greedy = try Qwen4Head.greedyGPU(
                logits, alongside: drainArrays, keepLogits: true)
            if let finished = previousOperand {
                finished.complete()
                previousOperand = nil
            }
            clock.add(\.headComputeSeconds, nanoseconds: MonotonicClock.now() &- headStarted)
        } else {
            clock.time(\.headComputeSeconds) { eval([mixed] + drainArrays) }
            if let finished = previousOperand {
                finished.complete()
                previousOperand = nil
            }
            switch mode {
            case .batched:
                logits = try headLogits(mixed, clock: clock)
            case .rows:
                logits = try headLogitsRowByRow(split(mixed), clock: clock)
            }
            let readbackStarted = MonotonicClock.now()
            guard logits.ndim == 2, logits.shape[0] == rows,
                logits.shape[1] == config.vocabularySize
            else {
                throw Qwen4Error.operatorInput(
                    "a verify pass of \(rows) rows gave logits of shape \(logits.shape)")
            }
            greedy = try Qwen4Head.greedyGPU(logits, keepLogits: true)
            clock.add(\.headComputeSeconds, nanoseconds: MonotonicClock.now() &- readbackStarted)
        }

        state.layers = layers
        pruneNativeKVWrappers()
        state.ple = ple
        state.position = start + rows
        if options.recordsRouting {
            appendRouting(
                Qwen4PassRouting(
                    phase: "verify", tokens: rows,
                    layers: routing.map { Array(Set($0.flatMap { $0 })).sorted() }))
        }
        MetalCommandTimeline.mark("end")
        var step = Qwen4VerifyStep(
            logitsStorage: Qwen4LazyHostRowLogits(
                array: logits, rows: rows, vocabularySize: config.vocabularySize),
            greedy: greedy, preMixerStreams: hidden, routing: routing,
            unionExperts: unions, seconds: MonotonicClock.seconds(since: started),
            timings: clock.timings, start: start, gatedDeltaNet: replay, pleStates: pleStates)
        if let before = readerAtStart, let after = streamReadAhead {
            step.streamReader = Qwen4StreamReaderPass(
                busySeconds: after.busySeconds - before.busySeconds,
                bytes: after.bytesRead - before.bytesRead,
                waitSeconds: after.waitSeconds - before.waitSeconds,
                reads: after.itemsRead - before.itemsRead)
        }
        return step
    }

    /// The state after the first `rows` rows of `step`, the last pass `state`
    /// took: the QSA caches truncate, the Gated DeltaNet states are replayed
    /// from the state before the pass, the PLE state is the one kept after
    /// that row. Nothing changes when every row is kept.
    public func rollback(
        _ state: inout Qwen4ModelState, keeping rows: Int, after step: Qwen4VerifyStep
    ) throws {
        let arrays = try rollbackArrays(&state, keeping: rows, after: step)
        if !arrays.isEmpty { eval(arrays) }
        pruneNativeKVWrappers()
    }

    /// ``rollback(_:keeping:after:)`` without evaluating the restored state
    /// arrays, so a caller that also trims an MTP cache can evaluate both in
    /// one barrier.
    public func rollbackArrays(
        _ state: inout Qwen4ModelState, keeping rows: Int, after step: Qwen4VerifyStep
    ) throws -> [MLXArray] {
        guard rows >= 1, rows <= step.rows, state.position == step.start + step.rows else {
            throw Qwen4Error.operatorInput(
                "cannot keep \(rows) rows of a \(step.rows)-row pass at \(step.start) in a state "
                    + "at \(state.position)")
        }
        let target = step.start + rows
        guard target < state.position else { return [] }
        var arrays = [MLXArray]()
        if let native = step.native {
            // The native pass replays its Gated DeltaNet layers in place,
            // computed by the time it returns.
            guard let nativePass else {
                throw Qwen4Error.operatorInput("a native verify pass's rollback without its pass")
            }
            try nativePass.rollback(native, keeping: rows, layers: &state.layers)
        }
        for (layer, entry) in state.layers.enumerated() {
            switch entry {
            case .gatedDeltaNet:
                if step.native != nil { continue }
                guard let kept = step.gatedDeltaNet[layer] else {
                    throw Qwen4Error.operatorInput("layer \(layer) kept no replay inputs")
                }
                let restored = Qwen4GatedDeltaNet.replay(
                    before: kept.before, rows: kept.rows, keeping: rows,
                    geometry: gatedDeltaNetGeometry)
                state.layers[layer] = .gatedDeltaNet(restored)
                arrays += [restored.convInputs, restored.recurrent]
            case .sparseAttention(var cache):
                try cache.truncate(to: target)
                state.layers[layer] = .sparseAttention(cache)
                arrays += cache.arrays
            }
        }
        if !step.pleStates.isEmpty {
            state.ple = step.pleStates[rows - 1]
        }
        state.position = target
        return arrays
    }

    /// ``verify(_:state:mode:onLayerCompleted:)`` through ``Qwen4NativePass``:
    /// the same embedding, final mixer, head, greedy choice and record as the
    /// MLX verify's batched form, the layers native. One row is a native
    /// decode step (``Qwen4NativePass/step(hidden:state:model:token:clock:profile:)``);
    /// several, one native pass of them.
    private func nativeVerify(
        _ tokens: [Int], state: inout Qwen4ModelState, started: UInt64, clock: Qwen4PassClock,
        readerAtStart: Qwen4StreamReadAhead?,
        writeLogits: Bool = true,
        onLayerCompleted: ((_ completed: Int, _ total: Int) -> Void)?
    ) throws -> Qwen4VerifyStep {
        guard let native = nativePass, let finalMixer = pinnedFinalMixer else {
            throw Qwen4Error.operatorInput("native verify: the pass was not made")
        }
        let config = self.config
        let rows = tokens.count
        let start = state.position
        let hidden: MLXArray?
        let stagedEmbedding: Qwen4NativeEmbedding.Staged?
        if let nativeEmbedding = native.nativeEmbedding {
            let raw = try container.readRawEmbeddingRows(tokens)
            stagedEmbedding = try nativeEmbedding.stage(
                raw, streams: config.hyperConnectionCount, mode: options.rowDequantization)
            hidden = nil
        } else {
            let embedded = Qwen4AffineRows.dequantize(
                try container.embeddingRows(tokens), mode: options.rowDequantization
            ).asType(options.activationDType)
            let h = try Qwen4Embedding.streams(embedded, count: config.hyperConnectionCount)
            eval(h)
            hidden = h
            stagedEmbedding = nil
        }

        let streams: MLXArray
        let layers: [Qwen4ModelState.Layer]
        let ple: Qwen4PLE.State
        let pleAlreadyEvaluated: Bool
        var pleStates = [Qwen4PLE.State]()
        let routing: [[[Int]]]
        let unions: [Int]
        let pending: [MLXArray]
        var rollback: Qwen4NativePass.VerifyRollback?
        if rows == 1 {
            // One row is a decode step, its held layers' missed reads
            // overlapped as a step's are under the switch.
            let output = try nativeOneRow(
                native, hidden: hidden, stagedEmbedding: stagedEmbedding, state: state,
                token: tokens[0], clock: clock)
            streams = output.hidden
            layers = output.layers
            ple = output.ple
            pleAlreadyEvaluated = output.pleAlreadyEvaluated
            routing = output.routing.map { [$0] }
            unions = output.routing.map { Set($0).count }
            pending = output.pending
        } else {
            try ensureNativeVerifyRows(on: native, rows: rows)
            native.overlapsMissedReads = options.nativeHitWhileMiss
            let output = try native.verify(
                hidden: hidden, stagedEmbedding: stagedEmbedding, tokens: tokens, state: state,
                model: self, clock: clock, profile: nativePassProfileSink != nil)
            nativeOverlappedLayers += output.overlappedLayers
            streams = output.hidden
            layers = output.layers
            ple = output.ple
            pleAlreadyEvaluated = output.pleAlreadyEvaluated
            pleStates = output.pleStates
            routing = output.routing
            unions = output.unions
            pending = output.pending
            rollback = output.rollback
        }
        clock.timings.layers += plan.layers.count
        for layer in plan.layers.indices {
            onLayerCompleted?(layer + 1, plan.layers.count)
        }

        MetalCommandTimeline.mark("head")
        let logitsStorage: Qwen4LazyHostRowLogits
        let greedy: [Int]
        if let nativeHead, rows <= Qwen4NativeHead.maximumRows {
            let headStarted = MonotonicClock.now()
            let lastLayer = native.layers[native.layers.count - 1]
            let streamsRef: Qwen4NativeLayer.Ref
            if rows == 1 {
                streamsRef = Qwen4NativeLayer.Ref(lastLayer.hiddenOut)
            } else {
                guard let rowsOut = lastLayer.rows?.hiddenOut else {
                    throw Qwen4Error.operatorInput("native verify: missing multi-row output buffer")
                }
                streamsRef = Qwen4NativeLayer.Ref(rowsOut)
            }
            let headResult = try nativeHead.run(
                streams: streamsRef, rows: rows, writeLogits: writeLogits,
                alongside: { if !pending.isEmpty { eval(pending) } })
            clock.add(\.headComputeSeconds, nanoseconds: MonotonicClock.now() &- headStarted)
            greedy = headResult.greedy
            logitsStorage = Qwen4LazyHostRowLogits(nativeBuffer: headResult.logitsBuffer)
        } else {
            let mixed = try Qwen4GatedResidual.mix(
                streams, weights: finalMixer, convention: container.behaviour.normConvention,
                eps: config.rmsNormEpsilon
            ).mixed
            let headStarted = MonotonicClock.now()
            let logits = try headLogits(mixed, clock: clock)
            guard logits.ndim == 2, logits.shape[0] == rows, logits.shape[1] == config.vocabularySize else {
                throw Qwen4Error.operatorInput("a verify pass of \(rows) rows gave logits of shape \(logits.shape)")
            }
            greedy = try Qwen4Head.greedyGPU(logits, alongside: pending, keepLogits: true)
            clock.add(\.headComputeSeconds, nanoseconds: MonotonicClock.now() &- headStarted)
            logitsStorage = Qwen4LazyHostRowLogits(array: logits, rows: rows, vocabularySize: config.vocabularySize)
        }

        state.layers = layers
        pruneNativeKVWrappers()
        if pleAlreadyEvaluated {
            state.ple = ple
        } else {
            state.ple = Qwen4PLE.State(ngram: ple.ngram, convolution: ple.convolution.map { contiguous($0) })
            if let convolution = state.ple.convolution { eval(convolution) }
        }
        state.position = start + rows
        if options.recordsRouting {
            appendRouting(
                Qwen4PassRouting(
                    phase: "verify", tokens: rows,
                    layers: routing.map { Array(Set($0.flatMap { $0 })).sorted() }))
        }
        nativeVerifyPasses += 1
        MetalCommandTimeline.mark("end")
        var step = Qwen4VerifyStep(
            logitsStorage: logitsStorage,
            greedy: greedy, preMixerStreams: streams, routing: routing, unionExperts: unions,
            seconds: MonotonicClock.seconds(since: started), timings: clock.timings, start: start,
            gatedDeltaNet: [:], pleStates: pleStates, native: rollback)
        if let before = readerAtStart, let after = streamReadAhead {
            step.streamReader = Qwen4StreamReaderPass(
                busySeconds: after.busySeconds - before.busySeconds,
                bytes: after.bytesRead - before.bytesRead,
                waitSeconds: after.waitSeconds - before.waitSeconds,
                reads: after.itemsRead - before.itemsRead)
        }
        nativePassProfileSink?(
            NativePassProfile(rows: rows, seconds: step.seconds, timings: clock.timings, unions: unions))
        return step
    }

    /// The most rows a verify pass at `state` takes so that each row is
    /// computed as a decode step at its position is: with the native pass
    /// on, at most ``Qwen4NativeLayerRowsKernels/maximumRows``; otherwise any.
    public func verifyRowLimit(state: Qwen4ModelState) -> Int {
        _ = state
        guard options.nativeDecode else { return Int.max }
        return Qwen4NativeLayerRowsKernels.maximumRows
    }

    /// The routed and shared experts of a verify pass's `K` rows: each row
    /// routed alone, the union's experts read once, each (row, slot) product
    /// a one-row gather as in a decode step.
    func verifyMixtureOfExperts(
        _ x: MLXArray, weights: Qwen4LayerWeights, unit: String, mode: Qwen4VerifyMode,
        clock: Qwen4PassClock?
    ) throws -> (output: MLXArray, ids: [[Int]], union: Int, operand: Qwen4ExpertOperand?) {
        let rows = x.shape[0]
        let topK = config.expertsPerToken
        let xRows = (0..<rows).map { x[$0..<($0 + 1)] }
        let select = {
            try Qwen4Router.selectEach(
                xRows, routerWeight: weights.router, topK: topK,
                arithmetic: self.container.behaviour.routerArithmetic)
        }
        let selections = try clock.map { try $0.time(\.routerSeconds, select) } ?? select()
        MetalCommandTimeline.mark("router")
        let ids = selections.flatMap(\.ids)
        let union = Array(Set(ids.flatMap { $0 })).sorted()
        var stacks: Qwen4MoE.ExpertStacks?
        var local = [MLXArray]()
        var leased: Qwen4ExpertOperand?
        var majorOutputs: MLXArray?
        // The shared expert, per mode, built before the routed gathers only
        // when the held experts may go to the GPU while the missing ones are
        // read.
        var earlyShared: [MLXArray]?
        if experts.isResident {
            stacks = try experts.stacks(unit: unit, experts: [0]).stacks
            local = selections.map(\.indices)
        } else if let held = experts.held, union.count > held.width {
            // The union does not fit the held slabs at once: the expert-major
            // walk reads it in runs of the held width, each (row, slot)
            // product the same one-row gather.
            majorOutputs = try expertMajorOutputs(x, ids: ids, unit: unit, clock: clock)
        } else {
            try experts.prefetch(unit: unit, experts: union)
            var allHeld: Qwen4ExpertOperand?
            if splitsHeldGathers {
                let shared =
                    mode == .batched
                    ? [try Qwen4MoE.shared(x, expert: weights.shared)]
                    : try xRows.map { try Qwen4MoE.shared($0, expert: weights.shared) }
                earlyShared = shared
                switch try heldGather(
                    x, ids: ids, union: union, unit: unit, launching: shared, clock: clock)
                {
                case .allHeld(let operand):
                    allHeld = operand
                case .split(let assembled, let operand):
                    // `.rows` takes each row's slice, as from the expert-major walk.
                    majorOutputs = assembled
                    leased = operand
                }
            }
            if majorOutputs == nil {
                let operand = try allHeld
                    ?? experts.operand(
                        unit: unit, experts: union, profile: nil, clock: clock, prefetched: true)
                MetalCommandTimeline.mark("experts")
                stacks = operand.stacks
                local = ids.map { row in MLXArray(row.map { operand.slot[$0]! }, [1, topK]) }
                leased = operand
            }
        }
        let output: MLXArray
        switch mode {
        case .batched:
            let outputs = try majorOutputs
                ?? Qwen4MoE.expertOutputs(
                    x, experts: stacks!,
                    indices: local.count == 1 ? local[0] : concatenated(local, axis: 0))
            leased?.fence([outputs])
            let routingWeights =
                selections.count == 1
                ? selections[0].weights : concatenated(selections.map(\.weights), axis: 0)
            let routed = (outputs * expandedDimensions(routingWeights, axis: -1))
                .sum(axis: 1).asType(x.dtype)
            output = routed + (try earlyShared?[0] ?? Qwen4MoE.shared(x, expert: weights.shared))
        case .rows:
            var parts = [MLXArray]()
            for (j, row) in xRows.enumerated() {
                let outputs =
                    try majorOutputs.map { $0[j..<(j + 1)] }
                    ?? Qwen4MoE.expertOutputs(row, experts: stacks!, indices: local[j])
                leased?.fence([outputs])
                let routed = (outputs * expandedDimensions(selections[j].weights, axis: -1))
                    .sum(axis: 1).asType(row.dtype)
                parts.append(
                    routed + (try earlyShared?[j] ?? Qwen4MoE.shared(row, expert: weights.shared)))
            }
            output = parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
        }
        return (output, ids, union.count, leased)
    }

    /// Batched PLE for a verify pass: hashes every token in order (keeping
    /// each step's n-gram context for rollback), fetches all `K` rows from
    /// `ngramTable` in one deduplicated read + one `eval`, and steps the PLE
    /// operator row by row so every row is bit-identical to `decode`.
    func runPLEVerify(
        hidden: MLXArray, tokens: [Int], weights: Qwen4PLE.Weights, state: Qwen4PLE.State
    ) throws -> (hidden: MLXArray, state: Qwen4PLE.State, states: [Qwen4PLE.State]) {
        var context = state.ngram
        var allRows = [[UInt64]]()
        var contexts = [Qwen4NGramContext]()
        allRows.reserveCapacity(tokens.count)
        contexts.reserveCapacity(tokens.count)
        for token in tokens {
            let row = try hasher.rows(tokens: [token], context: &context)
            allRows.append(row[0])
            contexts.append(context)
        }
        let table = container.ngramTable
        let started = MonotonicClock.now()
        let fetched = try table.embeddingsWithStats(rows: allRows, mode: options.rowDequantization)
        let embeddings = fetched.embeddings.asType(hidden.dtype)
        eval(embeddings)
        if fetched.pagesRead > 0 {
            container.reads.record(
                .ngram, bytes: fetched.pagesRead * table.layout.pageBytes, reads: fetched.pagesRead,
                seconds: MonotonicClock.seconds(since: started))
        }

        var convolution = state.convolution
        var outRows = [MLXArray]()
        var states = [Qwen4PLE.State]()
        outRows.reserveCapacity(tokens.count)
        states.reserveCapacity(tokens.count)
        for j in 0..<tokens.count {
            let row = hidden[j..<(j + 1)]
            var window: MLXArray?
            let out = try Qwen4PLE.output(
                hidden: row, embeddings: embeddings[j..<(j + 1)], weights: weights,
                convention: container.behaviour.normConvention, eps: config.rmsNormEpsilon,
                convolutionState: &convolution, convolutionWindow: &window)
            outRows.append(row + out)
            let kept = convolution.map { contiguous($0) }
            convolution = kept
            states.append(Qwen4PLE.State(ngram: contexts[j], convolution: kept))
        }
        let joinedHidden = outRows.count == 1 ? outRows[0] : concatenated(outRows, axis: 0)
        return (joinedHidden, states.last ?? state, states)
    }

    /// The head's logits of each row of `rows`, each row its own product, the
    /// head read once.
    func headLogitsRowByRow(_ rows: [MLXArray], clock: Qwen4PassClock?) throws -> MLXArray {
        if pinnedHead != nil {
            return concatenated(try rows.map { try headLogits($0, clock: clock) }, axis: 0)
        }
        var parts = Array(repeating: [MLXArray](), count: rows.count)
        for index in firstHeadItem..<streamItems.count {
            try autoreleasepool {
                let bytes = try clock.map { try streamed(index, clock: $0, head: true) }
                    ?? streamed(index)
                let tiles = try container.headTiles(bytes)
                let compute = {
                    var window = [MLXArray]()
                    for (row, hidden) in rows.enumerated() {
                        let products = try tiles.map { try Qwen4Head.logits(hidden, head: $0) }
                        parts[row] += products
                        window += products
                    }
                    eval(window)
                }
                if let clock {
                    try clock.time(\.headComputeSeconds, compute)
                } else {
                    try compute()
                }
            }
        }
        return concatenated(parts.map { concatenated($0, axis: -1) }, axis: 0)
    }

    /// The head's logits of `hidden` with the head read on this thread when
    /// it streams, outside the read-ahead's cycle: an MTP draft step's head.
    /// With `rows`, only the head's first `rows` rows (the draft head's row
    /// subset, ``validatedDraftHeadRows(_:)``): the same products as the
    /// first `rows` columns of the whole head's, and a streamed head reads
    /// only the windows that hold them.
    func headLogitsOutsideCycle(_ hidden: MLXArray, rows: Int? = nil) throws -> MLXArray {
        let rows = try validatedDraftHeadRows(rows)
        if let pinnedHead {
            guard let rows else { return try Qwen4Head.logits(hidden, head: pinnedHead) }
            // Leading rows of a row-major matrix: views, nothing copied.
            let subset = try AffineWeights(
                packed: pinnedHead.packed[0..<rows], scales: pinnedHead.scales[0..<rows],
                biases: pinnedHead.biases[0..<rows], groupSize: pinnedHead.groupSize,
                bits: pinnedHead.bits)
            return try Qwen4Head.logits(hidden, head: subset)
        }
        let tileRows = container.headLayout.geometry.rows
        let neededTiles = rows.map { $0 / tileRows } ?? container.headTileCount
        var parts = [MLXArray]()
        for index in firstHeadItem..<streamItems.count {
            guard case .headWindow(let first, let count) = streamItems[index], first < neededTiles
            else { continue }
            try autoreleasepool {
                let tiles = try container.headTiles(readOutsideCycle(index))
                    .prefix(Swift.min(count, neededTiles - first))
                let window = try tiles.map { try Qwen4Head.logits(hidden, head: $0) }
                eval(window)
                parts += window
            }
        }
        return concatenated(parts, axis: -1)
    }

    /// A draft head's row count as asked, nil for the whole head: whole
    /// head tiles (rows a multiple of the container's tile rows), at least
    /// one tile and fewer rows than the vocabulary.
    public func validatedDraftHeadRows(_ rows: Int?) throws -> Int? {
        guard let rows, rows < config.vocabularySize else { return nil }
        let tileRows = container.headLayout.geometry.rows
        guard rows >= tileRows, rows % tileRows == 0 else {
            throw Qwen4Error.configuration(
                "a draft head of \(rows) rows: it takes whole head tiles of \(tileRows) rows")
        }
        return rows
    }
}

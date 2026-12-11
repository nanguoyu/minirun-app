import Foundation
import MLX
import MLXBridge
import StorageCore

/// The MTP head's resident weights (design section 3.9): the input fusion,
/// one QSA decoder layer with its MoE, and the head's own mixer. Its routed
/// experts are the expert store's unit after the decoder layers (`mtp00`),
/// read through the same pool or held slabs; its embedding and output head
/// are the main model's.
public struct Qwen4MTPHeadWeights {
    /// `pre_fc_norm_embedding`, `[D]`.
    let embeddingNorm: MLXArray
    /// `pre_fc_norm_hidden`, `[S*D]`: one norm over every stream.
    let hiddenNorm: MLXArray
    let fcEmbedding: AffineWeights
    let fcHidden: AffineWeights
    let layer: Qwen4LayerWeights
    /// `hyper_connection_mixer`, without inject.
    let mixer: Qwen4GatedResidual.Weights
    /// The routed experts' unit.
    let unit: String
    /// Bytes the arrays hold.
    public let bytes: Int

    init(
        embeddingNorm: MLXArray, hiddenNorm: MLXArray, fcEmbedding: AffineWeights,
        fcHidden: AffineWeights, layer: Qwen4LayerWeights, mixer: Qwen4GatedResidual.Weights,
        unit: String, bytes: Int
    ) {
        self.embeddingNorm = embeddingNorm
        self.hiddenNorm = hiddenNorm
        self.fcEmbedding = fcEmbedding
        self.fcHidden = fcHidden
        self.layer = layer
        self.mixer = mixer
        self.unit = unit
        self.bytes = bytes
    }
}

/// The MTP head's state in one conversation: its own QSA cache over the
/// positions it has consumed, the rows it has been given and not yet run,
/// and the first draft of the next cycle.
///
/// The head's cache holds an entry for a position `p` only when it was
/// computed from the main model's verified pre-mixer streams at `p` and the
/// committed token at `p + 1` (design section 2, step 6: the exact
/// catch-up). The entries a draft chain appends on its own streams are
/// provisional and trimmed before the next catch-up, whatever the walk
/// accepted. Drafts only ever cost time: nothing here reaches an id.
public struct Qwen4MTPState {
    var cache: Qwen4SparseAttentionCache
    /// Rows given and not yet run: streams `[1, S*D]` each, and the token
    /// after each row's position.
    var pendingStreams: [MLXArray] = []
    var pendingTokens: [Int] = []
    /// The streams of the last consumed position, whose next token is not
    /// known yet.
    var awaiting: MLXArray?
    /// The first draft of the next cycle and the head's output streams it
    /// came from, once every consumed position is in the cache.
    var seed: (draft: Int, streams: MLXArray)?
    /// Entries the last draft chain appended on its own streams.
    var provisional = 0

    /// Positions in the head's cache that it computed from verified streams.
    public var verifiedPositions: Int { cache.length - provisional }
    /// The deepest draft chain whose provisional entries the cache can trim.
    public var depthCapacity: Int { cache.rollbackWindow + 1 }
    /// Bytes the head's cache holds.
    public var cacheBytes: Int { cache.residentBytes }
    /// Rows waiting for a catch-up.
    public var pendingRows: Int { pendingTokens.count }
}

extension Qwen4Model {

    /// The MTP unit's dense weights, read once and kept resident.
    func loadMTPHead(
        regions: Qwen4RegionCollector? = nil, mappedBytes: UnsafeMutablePointer<Int>? = nil
    ) throws -> Qwen4MTPHeadWeights {
        let manifest = container.manifest
        guard let unit = container.mtpExpertUnits.first else {
            throw Qwen4Error.artifact("this container carries no MTP head (mtp_units has no routed experts)")
        }
        let names = manifest.streamTensors(unit: unit).filter { $0.family == "mtp_dense" }.map(\.name)
        let prefix = Qwen4ModuleLayout.mtpPrefix
        let spec = Qwen4LayerSpec(index: 0, kind: .sparseAttention, hasPLE: false, isMTP: true)
        let layerPrefix = spec.modulePrefix(config.layout)
        let layerNames = names.filter { $0.hasPrefix(layerPrefix) }
        let otherNames = names.filter { !$0.hasPrefix(layerPrefix) }
        // Held for the conversation like the other resident weights, so in
        // mappings of their own (``Qwen4HostAllocation``) or clean file-backed
        // mappings when on internal storage.
        let loadedOthers = try container.readTensorsWithMappingStats(
            otherNames, category: .layerDense, regions: regions, resident: true,
            mapsCleanFiles: options.mapsCleanResidentTensors)
        let arrays = loadedOthers.arrays
        mappedBytes?.pointee += loadedOthers.mappedBytes
        let layer = try loadLayer(
            spec, arrays: nil, regions: regions, names: layerNames, unit: unit,
            mergeResident: true, mappedBytes: mappedBytes)
        func plain(_ name: String) throws -> MLXArray {
            guard let array = arrays[prefix + name] else {
                throw Qwen4Error.artifact("\(unit) has no tensor \(prefix + name)")
            }
            return array
        }
        let mixerPrefix = prefix + "hyper_connection_mixer."
        let mixer = try Qwen4GatedResidual.Weights(
            normWeight: try plain("hyper_connection_mixer.hc_norm.weight"),
            down: try container.affine(mixerPrefix + "input_mix_weight_down", in: arrays),
            up: try container.affine(mixerPrefix + "input_mix_weight_up", in: arrays), inject: .none,
            streams: config.hyperConnectionCount, hidden: config.hiddenSize)
        let weights = Qwen4MTPHeadWeights(
            embeddingNorm: try plain("pre_fc_norm_embedding.weight"),
            hiddenNorm: try plain("pre_fc_norm_hidden.weight"),
            fcEmbedding: try container.affine(prefix + "fc_embedding", in: arrays),
            fcHidden: try container.affine(prefix + "fc_hidden", in: arrays), layer: layer,
            mixer: mixer, unit: unit,
            bytes: layer.bytes + arrays.values.reduce(0) { $0 + $1.nbytes })
        // Every dense tensor of the unit is read: the layer's (checked by
        // loadLayer) and these fifteen.
        var expected = Set([
            "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight",
            "hyper_connection_mixer.hc_norm.weight",
        ].map { prefix + $0 })
        for module in [
            "fc_embedding", "fc_hidden", "hyper_connection_mixer.input_mix_weight_down",
            "hyper_connection_mixer.input_mix_weight_up",
        ] {
            for part in ["weight", "scales", "biases"] { expected.insert("\(prefix)\(module).\(part)") }
        }
        let others = Set(names).subtracting(layerNames)
        guard others == expected else {
            throw Qwen4Error.artifact(
                "\(unit) holds dense tensors the MTP head does not read, or lacks some: "
                    + "\(others.symmetricDifference(expected).sorted())")
        }
        eval(Array(arrays.values))
        return weights
    }

    /// Installs head weights a test composed (the fixture's head is
    /// assembled from the fixture's own tensors, `Qwen4MTPFixture`).
    func installMTPHead(_ weights: Qwen4MTPHeadWeights) {
        mtpHead = weights
    }

    /// A head state at the start of a conversation, or after one whose turns
    /// did not draft: an empty cache that keeps the raw indexer keys a trim
    /// of `depth - 1` provisional entries reopens.
    public func makeMTPState(depth: Int) throws -> Qwen4MTPState {
        Qwen4MTPState(
            cache: try Qwen4SparseAttentionCache(
                geometry: attentionGeometry, rollbackWindow: Swift.max(0, depth)))
    }

    /// The main model consumed `consumed`, whose pre-mixer streams are the
    /// rows of `streams` `[n, S*D]`: each row waits for the token after it,
    /// which is the next consumed token or, for the last, one given later
    /// (``mtpResolve(_:next:)``).
    public func mtpRecord(_ state: inout Qwen4MTPState, streams: MLXArray, consumed: [Int]) {
        precondition(streams.shape[0] == consumed.count && !consumed.isEmpty)
        if let awaiting = state.awaiting {
            state.pendingStreams.append(awaiting)
            state.pendingTokens.append(consumed[0])
        }
        for row in 0..<(consumed.count - 1) {
            state.pendingStreams.append(streams[row..<(row + 1)])
            state.pendingTokens.append(consumed[row + 1])
        }
        state.awaiting = streams[(consumed.count - 1)..<consumed.count]
        state.seed = nil
    }

    /// The token after the last consumed position is `next`.
    public func mtpResolve(_ state: inout Qwen4MTPState, next: Int) {
        guard let awaiting = state.awaiting else { return }
        state.pendingStreams.append(awaiting)
        state.pendingTokens.append(next)
        state.awaiting = nil
        state.seed = nil
    }

    /// Run the head over the rows it was given, in one pass: the exact
    /// catch-up. With `seeding`, the last row's logits give the next cycle's
    /// first draft.
    public func mtpCatchUp(_ state: inout Qwen4MTPState, seeding: Bool) throws {
        guard let head = mtpHead else { throw Qwen4Error.configuration("the model has no MTP head") }
        guard !state.pendingTokens.isEmpty else { return }
        precondition(state.provisional == 0)
        let streams =
            state.pendingStreams.count == 1
            ? state.pendingStreams[0] : concatenated(state.pendingStreams, axis: 0)
        let result = try mtpPass(
            streams: streams, nextTokens: state.pendingTokens, head: head, cache: &state.cache,
            drafts: seeding)
        state.pendingStreams = []
        state.pendingTokens = []
        if seeding, let draft = result.draft {
            let n = result.streams.shape[0]
            state.seed = (draft, result.streams[(n - 1)..<n])
        }
    }

    /// `depth` drafts for the positions after the pending token: the seed
    /// (the catch-up's last row), then `depth - 1` steps of the head on its
    /// own streams and the draft before. Those entries are provisional
    /// (``mtpTrim(_:)``).
    public func mtpDraft(_ state: inout Qwen4MTPState, depth: Int) throws -> [Int] {
        guard let head = mtpHead else { throw Qwen4Error.configuration("the model has no MTP head") }
        guard depth >= 1 else { return [] }
        guard state.awaiting == nil else {
            throw Qwen4Error.operatorInput("the head waits for the token after its last position")
        }
        if state.seed == nil { try mtpCatchUp(&state, seeding: true) }
        // A head given nothing yet (a state reset where no row was recorded)
        // drafts nothing: the cycle is a decode step.
        guard let seed = state.seed else { return [] }
        var drafts = [seed.draft]
        var streams = seed.streams
        while drafts.count < depth {
            let result = try mtpPass(
                streams: streams, nextTokens: [drafts.last!], head: head, cache: &state.cache,
                drafts: true)
            state.provisional += 1
            drafts.append(result.draft!)
            streams = result.streams
        }
        state.seed = nil
        return drafts
    }

    /// Drop the entries the last draft chain appended.
    public func mtpTrim(_ state: inout Qwen4MTPState) throws {
        let arrays = try mtpTrimArrays(&state)
        if !arrays.isEmpty { eval(arrays) }
    }

    /// ``mtpTrim(_:)`` without evaluating the truncated cache arrays, so a
    /// caller rolling back the main state can evaluate both in one barrier.
    public func mtpTrimArrays(_ state: inout Qwen4MTPState) throws -> [MLXArray] {
        guard state.provisional > 0 else { return [] }
        try state.cache.truncate(to: state.cache.length - state.provisional)
        state.provisional = 0
        return state.cache.arrays
    }

    /// One pass of the head over `n` rows at positions `cache.length ..< +n`:
    /// the fusion of each row's streams with the embedding of its next token,
    /// the QSA layer with its MoE, and, with `drafts`, the last row's greedy
    /// id through the head's mixer and the main output head. Returns the
    /// layer's output streams `[n, S*D]`.
    func mtpPass(
        streams: MLXArray, nextTokens: [Int], head w: Qwen4MTPHeadWeights,
        cache: inout Qwen4SparseAttentionCache, drafts: Bool
    ) throws -> (streams: MLXArray, draft: Int?) {
        let n = nextTokens.count
        let S = config.hyperConnectionCount
        let D = config.hiddenSize
        guard streams.ndim == 2, streams.shape[0] == n, streams.shape[1] == S * D else {
            throw Qwen4Error.operatorInput("MTP head: streams \(streams.shape) for \(n) tokens")
        }
        let dtype = options.activationDType
        let convention = container.behaviour.normConvention
        let eps = config.rmsNormEpsilon
        experts.countingPhase = .decode
        passPhase = "mtp"
        let embedded = Qwen4AffineRows.dequantize(
            try container.embeddingRows(nextTokens), mode: options.rowDequantization
        ).asType(dtype)
        let embedding = affineMM(
            try Qwen4RMSNorm.apply(
                embedded, weight: w.embeddingNorm, convention: convention, groupSize: D, eps: eps),
            w.fcEmbedding)
        let normed = try Qwen4RMSNorm.apply(
            streams.asType(dtype), weight: w.hiddenNorm, convention: convention, groupSize: S * D,
            eps: eps)
        let projected = affineMM(normed.reshaped([n * S, D]), w.fcHidden).reshaped([n, S, D])
        var hidden = (projected + expandedDimensions(embedding, axis: 1)).reshaped([n, S * D])

        let attention = try Qwen4GatedResidual.mix(
            hidden, weights: w.layer.attentionMixer, convention: convention, eps: eps)
        guard let inject = attention.inject, case .sparseAttention(let qsa) = w.layer.mixer else {
            throw Qwen4Error.operatorInput("the MTP layer is not a QSA layer with an inject")
        }
        let result: Qwen4SparseAttention.Result
        if n == 1 {
            result = try Qwen4SparseAttention.decode(
                hidden: attention.mixed, geometry: attentionGeometry, weights: qsa, cache: &cache)
        } else if n <= 4 {
            result = try Qwen4SparseAttention.verify(
                hidden: attention.mixed, geometry: attentionGeometry, weights: qsa, cache: &cache)
        } else {
            result = try Qwen4SparseAttention.prefill(
                hidden: attention.mixed, geometry: attentionGeometry, weights: qsa, cache: &cache,
                attentionScoreBytes: options.attentionScoreBytes)
        }
        hidden = try Qwen4GatedResidual.update(residual: hidden, branch: result.output, inject: inject)
        if n > 4 { eval(hidden) }
        let feedForward = try Qwen4GatedResidual.mix(
            hidden, weights: w.layer.feedForwardMixer, convention: convention, eps: eps)
        guard let feedForwardInject = feedForward.inject else {
            throw Qwen4Error.operatorInput("the MTP layer's MLP mixer has no inject")
        }
        let moeOutput: MLXArray
        var moeOperand: Qwen4ExpertOperand?
        if n >= 2 && n <= 4 {
            let moe = try verifyMixtureOfExperts(
                feedForward.mixed, weights: w.layer, unit: w.unit, mode: .batched, clock: nil)
            moeOutput = moe.output
            moeOperand = moe.operand
        } else {
            let moe = try mixtureOfExperts(feedForward.mixed, weights: w.layer, unit: w.unit)
            moeOutput = moe.output
            moeOperand = moe.operand
        }
        defer { moeOperand?.complete() }
        hidden = try Qwen4GatedResidual.update(
            residual: hidden, branch: moeOutput, inject: feedForwardInject)
        eval([hidden] + cache.arrays)
        guard drafts else { return (hidden, nil) }
        let mixed = try Qwen4GatedResidual.mix(
            hidden[(n - 1)..<n], weights: w.mixer, convention: convention, eps: eps
        ).mixed
        let logits = try headLogitsOutsideCycle(mixed)
        return (hidden, try Qwen4Head.greedyGPU(logits)[0])
    }
}

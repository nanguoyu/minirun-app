import Darwin
import Foundation
import StorageCore

/// Exact float64 (`Double`) CPU reference implementation of the complete
/// `qwen4exp.cpp` GGUF forward and stateful decode pass over a
/// `format_version: 3` (`layout: "gguf"`) ``Qwen4GGMLContainer``.
///
/// Links only `Darwin`, `Foundation`, and `StorageCore` (zero `MLX`, zero
/// `MLXBridge`, zero `Metal`). Used as the float64 ground truth under the
/// `AGENTS.md` 4-check rounding gate (`DECISIONS.md` entry 5) to verify
/// ``Qwen4GGMLPass``.
public final class Qwen4GGMLReference {
    /// Mutable per-sequence recurrent, PLE, and KV/indexer cache state.
    public struct State: Sendable, Equatable {
        /// Number of tokens processed so far.
        public var position: Int
        /// PLE n-gram lookback token history.
        public var pleNGramContext: Qwen4NGramContext
        /// PLE dilated depthwise conv history `[(pleConvKernel - 1) * ngramSize, S * D]`.
        public var pleConvState: [Double]
        /// Per GDN layer conv history `[(convKernel - 1), convChannels]`.
        public var gdnConvStates: [Int: [Double]]
        /// Per GDN layer recurrent matrix `[Hv, Dv, Dk]` (row-major `dv`-first).
        public var gdnRecurrentStates: [Int: [Double]]
        /// Per QSA layer cached rotated keys `[L, Hkv, headDim]`.
        public var qsaKeyCaches: [Int: [Double]]
        /// Per QSA layer cached values `[L, Hkv, headDim]`.
        public var qsaValueCaches: [Int: [Double]]
        /// Per QSA layer raw (pre-pool, pre-norm, pre-RoPE) indexer keys `[L, idxDim]`.
        public var qsaRawIndexKeys: [Int: [Double]]
        /// Per QSA layer completed pooled/normed/rotated indexer keys `[G, idxDim]`.
        public var qsaPooledIndexKeys: [Int: [Double]]

        public init(config: Qwen4Config, ngramGeometry: Qwen4NGramGeometry) {
            let hcWidth = config.streamWidth
            let pleHistory = (config.pleConvolutionKernel - 1) * config.ngramSize
            let keyDim = config.linearKeyHeadCount * config.linearKeyHeadDimension
            let valDim = config.linearValueHeadCount * config.linearValueHeadDimension
            let convChannels = 2 * keyDim + valDim
            let gdnConvHist = config.linearConvolutionKernel - 1
            let gdnRecElems =
                config.linearValueHeadCount * config.linearValueHeadDimension
                * config.linearKeyHeadDimension

            var gdnConv: [Int: [Double]] = [:]
            var gdnRec: [Int: [Double]] = [:]
            var qsaK: [Int: [Double]] = [:]
            var qsaV: [Int: [Double]] = [:]
            var qsaRawIdx: [Int: [Double]] = [:]
            var qsaPooledIdx: [Int: [Double]] = [:]

            for (layer, kind) in config.layerKinds.enumerated() {
                switch kind {
                case .gatedDeltaNet:
                    gdnConv[layer] = [Double](repeating: 0, count: gdnConvHist * convChannels)
                    gdnRec[layer] = [Double](repeating: 0, count: gdnRecElems)
                case .sparseAttention:
                    qsaK[layer] = []
                    qsaV[layer] = []
                    qsaRawIdx[layer] = []
                    qsaPooledIdx[layer] = []
                }
            }

            self.position = 0
            self.pleNGramContext = .start(ngramGeometry)
            self.pleConvState = [Double](repeating: 0, count: pleHistory * hcWidth)
            self.gdnConvStates = gdnConv
            self.gdnRecurrentStates = gdnRec
            self.qsaKeyCaches = qsaK
            self.qsaValueCaches = qsaV
            self.qsaRawIndexKeys = qsaRawIdx
            self.qsaPooledIndexKeys = qsaPooledIdx
        }
    }

    /// Optional per-layer diagnostics captured during a reference forward pass.
    public struct Trace: Sendable {
        /// Output hyper-connection stream `[T * S * D]` after each decoder layer `0..<L`.
        public let layerOutputs: [[Double]]
        /// Selected routed expert IDs `[T][K]` per decoder layer.
        public let routedExperts: [Int: [[Int]]]
        /// Selected routed expert weights `[T][K]` per decoder layer.
        public let routedWeights: [Int: [[Double]]]
        /// Selected QSA group indices `[T][selectedGroups?]` per QSA layer (`nil` = dense).
        public let qsaSelectedGroups: [Int: [[Int]?]]
        /// Final mixed hidden state `[T * D]` entering `output.weight`.
        public let finalHidden: [Double]
    }

    /// Output of a float64 reference forward or decode call.
    public struct ForwardOutput: Sendable {
        /// Vocabulary logits for all `T` input tokens `[T * vocabSize]` (or
        /// `[vocabSize]` when `allTokenLogits == false`).
        public let logits: [Double]
        /// Vocabulary logits for the last token `[vocabSize]`.
        public let lastTokenLogits: [Double]
        /// Deterministic argmax token ID of `lastTokenLogits` (ties to lower ID).
        public let lastTokenArgmax: Int
        /// Optional layer-by-layer trace when `captureTrace == true`.
        public let trace: Trace?
    }

    public let container: Qwen4GGMLContainer
    public var config: Qwen4Config { container.config }
    public var behaviour: Qwen4ArtifactBehaviour { container.behaviour }

    private let hasher: Qwen4NGramHasher
    private let pleScale: Double
    private let rotaryInvFreq: [Double]
    private var tensorCache: [String: [Double]] = [:]
    private var headMatrixCache: [Double]?

    public init(container: Qwen4GGMLContainer) throws {
        guard container.config.indexerKeyValueHeadCount == 1 else {
            throw Qwen4Error.artifact(
                "Qwen4GGMLReference requires indexer_kv_heads == 1, got \(container.config.indexerKeyValueHeadCount)")
        }
        self.container = container
        self.hasher = Qwen4NGramHasher(geometry: container.ngramGeometry)

        if container.manifest.tensors["per_layer_token_embd.scale"] != nil {
            let scaleVec = try Self.loadStreamTensorFloat64(
                container: container, name: "per_layer_token_embd.scale")
            guard scaleVec.count == 1 else {
                throw Qwen4Error.artifact(
                    "per_layer_token_embd.scale must be scalar, got \(scaleVec.count)")
            }
            self.pleScale = scaleVec[0]
        } else {
            self.pleScale = 1.0
        }

        let rotaryDim = container.config.rotaryDimension
        let theta = container.config.ropeTheta
        self.rotaryInvFreq = (0..<(rotaryDim / 2)).map { pair in
            1.0 / Foundation.pow(theta, Double(2 * pair) / Double(rotaryDim))
        }
    }

    /// Mutable per-sequence state for the `mtp00` (`blk.<L>`) Multi-Token Prediction layer.
    public struct MTPState: Sendable, Equatable {
        /// Number of positions currently stored in the MTP QSA cache.
        public var position: Int
        /// Cached rotated keys `[position, Hkv, headDim]`.
        public var qsaKeyCache: [Double]
        /// Cached values `[position, Hkv, headDim]`.
        public var qsaValueCache: [Double]
        /// Raw (pre-pool, pre-norm, pre-RoPE) indexer keys `[position, idxDim]`.
        public var qsaRawIndexKeys: [Double]
        /// Completed pooled/normed/rotated indexer keys `[G, idxDim]`.
        public var qsaPooledIndexKeys: [Double]

        public init() {
            self.position = 0
            self.qsaKeyCache = []
            self.qsaValueCache = []
            self.qsaRawIndexKeys = []
            self.qsaPooledIndexKeys = []
        }
    }

    /// Output of a float64 reference `mtpStep` call.
    public struct MTPStepOutput: Sendable {
        /// Post-MTP-layer hyper-connection streams `[n * S * D]`.
        public let streams: [Double]
        /// Last-row vocabulary logits `[V]` when `drafts == true`, `nil` otherwise.
        public let logits: [Double]?
        /// Deterministic argmax token ID of `logits` (ties to lower ID) when `drafts == true`.
        public let draftTokenID: Int?
        /// Top-1 minus top-2 logit margin when `drafts == true`.
        public let draftMargin: Double?
    }

    /// Creates a fresh zero state for a new sequence.
    public func makeState() -> State {
        State(config: config, ngramGeometry: container.ngramGeometry)
    }

    /// Creates a fresh zero state for the `mtp00` MTP head.
    public func makeMTPState() -> MTPState {
        MTPState()
    }

    /// Runs one exact float64 MTP pass (`blk.<L>` QSA + MoE + optional head) over
    /// `n` rows at positions `state.position ..< state.position + n`.
    ///
    /// Matches `convert_hf_to_gguf.py` fusion order:
    /// `eh_in[t, s] = [RMSNorm(embed(nextTokens[t]), enorm), RMSNorm(streams[t], hnorm)[s]]`
    /// projected by `blk.<L>.nextn.eh_proj.weight` (`[D, 2*D]`).
    public func mtpStep(
        streams: [Double],
        nextTokens: [Int],
        state: inout MTPState,
        drafts: Bool
    ) throws -> MTPStepOutput {
        guard let unit = container.mtpExpertUnits.first else {
            throw Qwen4Error.artifact("Qwen4GGMLReference.mtpStep: container carries no MTP unit")
        }
        guard !nextTokens.isEmpty else {
            throw Qwen4Error.operatorInput("Qwen4GGMLReference.mtpStep requires at least one token")
        }
        let c = config
        let n = nextTokens.count
        let D = c.hiddenSize
        let S = c.hyperConnectionCount
        let SD = S * D
        let V = c.vocabularySize
        guard streams.count == n * SD else {
            throw Qwen4Error.operatorInput(
                "Qwen4GGMLReference.mtpStep expected \(n * SD) stream values, got \(streams.count)")
        }
        let startPos = state.position
        guard n <= c.maximumPositionCount - startPos else {
            throw Qwen4Error.operatorInput(
                "MTP sequence length \(startPos + n) exceeds maximumPositionCount \(c.maximumPositionCount)")
        }

        let mtpLayer = c.numberOfLayers
        let prefix = "blk.\(mtpLayer)."
        let eps = Double(c.rmsNormEpsilon)
        let normOffset: Double = behaviour.normConvention == .offsetOne ? 1.0 : 0.0

        // 1. Embedding RMSNorm (`[D]`) & whole-vector hidden streams RMSNorm (`[S * D]`).
        let embRows = try loadEmbeddingRowsFloat64(tokens: nextTokens)
        let wEnorm = try cachedTensor(prefix + "nextn.enorm.weight")
        let wHnorm = try cachedTensor(prefix + "nextn.hnorm.weight")
        let eNorm = groupedRMSNorm(
            embRows, weight: wEnorm, tokens: n, groups: 1, groupSize: D,
            eps: eps, weightOffset: normOffset, sharedWeightAcrossGroups: true)
        let hNorm = groupedRMSNorm(
            streams, weight: wHnorm, tokens: n, groups: 1, groupSize: SD,
            eps: eps, weightOffset: normOffset, sharedWeightAcrossGroups: true)

        // 2. Pack `[e_norm[t], h_norm[t, s]]` -> `eh_in[n * S, 2 * D]` -> `eh_proj` -> `hidden[n, S * D]`.
        var ehIn = [Double](repeating: 0, count: n * S * 2 * D)
        for t in 0..<n {
            let eBase = t * D
            for s in 0..<S {
                let hBase = (t * S + s) * D
                let dst = (t * S + s) * (2 * D)
                for d in 0..<D {
                    ehIn[dst + d] = eNorm[eBase + d]
                    ehIn[dst + D + d] = hNorm[hBase + d]
                }
            }
        }
        let wEHProj = try cachedTensor(prefix + "nextn.eh_proj.weight")
        var hidden = matmul(input: ehIn, weight: wEHProj, batchSize: n * S, rows: D, cols: 2 * D)

        // 3. `blk.<L>` QSA + MoE layer.
        let attnMix = try applyHCMixer(
            hidden: hidden,
            normName: prefix + "hc_attn_norm.weight",
            downInjectName: prefix + "hc_attn_down_inject.weight",
            downName: prefix + "hc_attn_down.weight",
            injectName: prefix + "hc_attn_inject.weight",
            upName: prefix + "hc_attn_up.weight",
            tokens: n,
            hasInject: true,
            eps: eps,
            normOffset: normOffset)

        let (qsaOut, _) = try applyQSACore(
            input: attnMix.mixed,
            tokens: n,
            startPos: startPos,
            prefix: prefix,
            keyCache: &state.qsaKeyCache,
            valueCache: &state.qsaValueCache,
            rawIndexKeys: &state.qsaRawIndexKeys,
            pooledIndexKeys: &state.qsaPooledIndexKeys,
            eps: eps,
            normOffset: normOffset)

        combineHC(hidden: &hidden, branch: qsaOut, inject: attnMix.inject!, tokens: n)

        let ffnMix = try applyHCMixer(
            hidden: hidden,
            normName: prefix + "hc_ffn_norm.weight",
            downInjectName: prefix + "hc_ffn_down_inject.weight",
            downName: prefix + "hc_ffn_down.weight",
            injectName: prefix + "hc_ffn_inject.weight",
            upName: prefix + "hc_ffn_up.weight",
            tokens: n,
            hasInject: true,
            eps: eps,
            normOffset: normOffset)

        let moe = try applyMoE(
            input: ffnMix.mixed, tokens: n, unit: unit, prefix: prefix)

        combineHC(hidden: &hidden, branch: moe.output, inject: ffnMix.inject!, tokens: n)
        state.position += n

        guard drafts else {
            return MTPStepOutput(streams: hidden, logits: nil, draftTokenID: nil, draftMargin: nil)
        }

        // 4. Draft head: `nextn.hc_head_*` on last row `n - 1` -> shared `output.weight`.
        let lastRow = Array(hidden[((n - 1) * SD)..<(n * SD)])
        let headMix = try applyHCMixer(
            hidden: lastRow,
            normName: prefix + "nextn.hc_head_norm.weight",
            downInjectName: nil,
            downName: prefix + "nextn.hc_head_down.weight",
            injectName: nil,
            upName: prefix + "nextn.hc_head_up.weight",
            tokens: 1,
            hasInject: false,
            eps: eps,
            normOffset: normOffset)

        let headW = try loadHeadMatrixFloat64()
        let logits = matmul(input: headMix.mixed, weight: headW, batchSize: 1, rows: V, cols: D)
        let (draftID, margin) = Self.top1AndMargin(logits)
        return MTPStepOutput(
            streams: hidden, logits: logits, draftTokenID: draftID, draftMargin: margin)
    }

    /// Runs a single-token stateful decode step in float64.
    public func decode(
        token: Int,
        state: inout State,
        captureTrace: Bool = false
    ) throws -> ForwardOutput {
        try forward(tokens: [token], state: &state, allTokenLogits: true, captureTrace: captureTrace)
    }

    /// Runs a `T >= 1` prefill or decode step in exact float64, advancing `state`.
    public func forward(
        tokens: [Int],
        state: inout State,
        allTokenLogits: Bool = true,
        captureTrace: Bool = false
    ) throws -> ForwardOutput {
        guard !tokens.isEmpty else {
            throw Qwen4Error.operatorInput("Qwen4GGMLReference.forward requires at least one token")
        }
        let c = config
        let T = tokens.count
        let startPos = state.position
        guard T <= c.maximumPositionCount - startPos else {
            throw Qwen4Error.operatorInput(
                "sequence length \(startPos + T) exceeds maximumPositionCount \(c.maximumPositionCount)")
        }
        let D = c.hiddenSize
        let S = c.hyperConnectionCount
        let SD = S * D
        let V = c.vocabularySize
        let eps = Double(c.rmsNormEpsilon)
        let normOffset: Double = behaviour.normConvention == .offsetOne ? 1.0 : 0.0

        // 1. Token embeddings -> replicate across S streams: H[T, S, D].
        let embRows = try loadEmbeddingRowsFloat64(tokens: tokens)
        var hidden = [Double](repeating: 0, count: T * SD)
        for t in 0..<T {
            let srcBase = t * D
            for s in 0..<S {
                let dstBase = t * SD + s * D
                for d in 0..<D {
                    hidden[dstBase + d] = embRows[srcBase + d]
                }
            }
        }

        var layerOutputs: [[Double]] = []
        var routedExpertsMap: [Int: [[Int]]] = [:]
        var routedWeightsMap: [Int: [[Double]]] = [:]
        var qsaSelectedMap: [Int: [[Int]?]] = [:]
        if captureTrace {
            layerOutputs.reserveCapacity(c.numberOfLayers)
        }

        // 2. Decoder trunk layers blk.0 ..< blk.(L-1).
        for il in 0..<c.numberOfLayers {
            let prefix = "blk.\(il)."

            // 2a. PLE layer before `config.pleLayerIndex` (blk.1).
            if il == c.pleLayerIndex {
                hidden = try applyPLE(
                    hidden: hidden, tokens: tokens, prefix: prefix,
                    state: &state, eps: eps, normOffset: normOffset)
            }

            // 2b. Hyper-Connection pre-attention mixer.
            let attnMix = try applyHCMixer(
                hidden: hidden,
                normName: prefix + "hc_attn_norm.weight",
                downInjectName: prefix + "hc_attn_down_inject.weight",
                downName: prefix + "hc_attn_down.weight",
                injectName: prefix + "hc_attn_inject.weight",
                upName: prefix + "hc_attn_up.weight",
                tokens: T,
                hasInject: true,
                eps: eps,
                normOffset: normOffset)

            // 2c. Token mixer (GDN or QSA).
            let mixerOut: [Double]
            switch c.layerKinds[il] {
            case .gatedDeltaNet:
                mixerOut = try applyGDN(
                    input: attnMix.mixed, tokens: T, layer: il, prefix: prefix,
                    state: &state, eps: eps)
            case .sparseAttention:
                let (out, selected) = try applyQSA(
                    input: attnMix.mixed, tokens: T, startPos: startPos,
                    layer: il, prefix: prefix, state: &state,
                    eps: eps, normOffset: normOffset)
                mixerOut = out
                if captureTrace {
                    qsaSelectedMap[il] = selected
                }
            }

            // 2d. Hyper-Connection attention combine.
            combineHC(hidden: &hidden, branch: mixerOut, inject: attnMix.inject!, tokens: T)

            // 2e. Hyper-Connection pre-FFN mixer.
            let ffnMix = try applyHCMixer(
                hidden: hidden,
                normName: prefix + "hc_ffn_norm.weight",
                downInjectName: prefix + "hc_ffn_down_inject.weight",
                downName: prefix + "hc_ffn_down.weight",
                injectName: prefix + "hc_ffn_inject.weight",
                upName: prefix + "hc_ffn_up.weight",
                tokens: T,
                hasInject: true,
                eps: eps,
                normOffset: normOffset)

            // 2f. MoE (router + shared expert + EXPB v3 routed experts).
            let moe = try applyMoE(
                input: ffnMix.mixed, tokens: T, unit: Qwen4Manifest.layerUnit(il), prefix: prefix)
            if captureTrace {
                routedExpertsMap[il] = moe.expertIDs
                routedWeightsMap[il] = moe.expertWeights
            }

            // 2g. Hyper-Connection FFN combine.
            combineHC(hidden: &hidden, branch: moe.output, inject: ffnMix.inject!, tokens: T)

            if captureTrace {
                layerOutputs.append(hidden)
            }
        }

        // 3. Final Hyper-Connection mixer (no inject).
        let finalMix = try applyHCMixer(
            hidden: hidden,
            normName: "output_hc_norm.weight",
            downInjectName: nil,
            downName: "output_hc_down.weight",
            injectName: nil,
            upName: "output_hc_up.weight",
            tokens: T,
            hasInject: false,
            eps: eps,
            normOffset: normOffset)

        // 4. Q6_K output head projection.
        let headW = try loadHeadMatrixFloat64()
        let logits: [Double]
        let lastLogits: [Double]
        if allTokenLogits {
            logits = matmul(
                input: finalMix.mixed, weight: headW,
                batchSize: T, rows: V, cols: D)
            let lastBase = (T - 1) * V
            lastLogits = Array(logits[lastBase..<(lastBase + V)])
        } else {
            let lastInput = Array(finalMix.mixed[((T - 1) * D)..<(T * D)])
            lastLogits = matmul(
                input: lastInput, weight: headW,
                batchSize: 1, rows: V, cols: D)
            logits = lastLogits
        }

        state.position += T

        let argmax = Self.argmax(lastLogits)
        let trace: Trace? = captureTrace
            ? Trace(
                layerOutputs: layerOutputs,
                routedExperts: routedExpertsMap,
                routedWeights: routedWeightsMap,
                qsaSelectedGroups: qsaSelectedMap,
                finalHidden: finalMix.mixed)
            : nil

        return ForwardOutput(
            logits: logits,
            lastTokenLogits: lastLogits,
            lastTokenArgmax: argmax,
            trace: trace)
    }

    // MARK: - Hyper-Connection Mixer

    private func applyHCMixer(
        hidden: [Double],
        normName: String,
        downInjectName: String?,
        downName: String,
        injectName: String?,
        upName: String,
        tokens T: Int,
        hasInject: Bool,
        eps: Double,
        normOffset: Double
    ) throws -> (mixed: [Double], inject: [Double]?) {
        let c = config
        let D = c.hiddenSize
        let S = c.hyperConnectionCount
        let SD = S * D
        let L = c.hyperConnectionLowRank
        let invS = 1.0 / Double(S)

        let wNorm = try cachedTensor(normName)
        let normed = groupedRMSNorm(
            hidden, weight: wNorm, tokens: T, groups: S, groupSize: D,
            eps: eps, weightOffset: normOffset, sharedWeightAcrossGroups: false)

        let loRaw: [Double]
        let injRaw: [Double]?

        if hasInject, let mergedName = downInjectName,
            behaviour.hyperConnectionDownIncludesInject,
            container.manifest.tensors[mergedName] != nil
        {
            let wMerged = try cachedTensor(mergedName)
            let proj = matmul(input: normed, weight: wMerged, batchSize: T, rows: L + S, cols: SD)
            var lo = [Double](repeating: 0, count: T * L)
            var inj = [Double](repeating: 0, count: T * S)
            for t in 0..<T {
                let pBase = t * (L + S)
                for j in 0..<L { lo[t * L + j] = proj[pBase + j] }
                for s in 0..<S { inj[t * S + s] = proj[pBase + L + s] }
            }
            loRaw = lo
            injRaw = inj
        } else {
            let wDown = try cachedTensor(downName)
            loRaw = matmul(input: normed, weight: wDown, batchSize: T, rows: L, cols: SD)
            if hasInject, let injName = injectName {
                let wInj = try cachedTensor(injName)
                injRaw = matmul(input: normed, weight: wInj, batchSize: T, rows: S, cols: SD)
            } else {
                injRaw = nil
            }
        }

        // m = silu(lo / S)
        var activated = [Double](repeating: 0, count: T * L)
        for i in 0..<activated.count {
            activated[i] = Self.silu(loRaw[i] * invS)
        }

        let wUp = try cachedTensor(upName)
        let gate = matmul(input: activated, weight: wUp, batchSize: T, rows: SD, cols: L)

        // x[t, d] = mean_s(sigmoid(gate[t, s, d]) * normed[t, s, d])
        var mixed = [Double](repeating: 0, count: T * D)
        for t in 0..<T {
            let nBase = t * SD
            let mBase = t * D
            for d in 0..<D {
                var sum = 0.0
                for s in 0..<S {
                    let idx = nBase + s * D + d
                    sum += Self.sigmoid(gate[idx]) * normed[idx]
                }
                mixed[mBase + d] = sum * invS
            }
        }

        let inject: [Double]? = injRaw.map { raw in
            raw.map { 2.0 * Self.sigmoid($0 * invS) }
        }
        return (mixed, inject)
    }

    private func combineHC(
        hidden: inout [Double], branch: [Double], inject: [Double], tokens T: Int
    ) {
        let D = config.hiddenSize
        let S = config.hyperConnectionCount
        let SD = S * D
        for t in 0..<T {
            let hBase = t * SD
            let bBase = t * D
            let iBase = t * S
            for s in 0..<S {
                let scale = inject[iBase + s]
                let sBase = hBase + s * D
                for d in 0..<D {
                    hidden[sBase + d] += scale * branch[bBase + d]
                }
            }
        }
    }

    // MARK: - PLE Layer

    private func applyPLE(
        hidden: [Double],
        tokens: [Int],
        prefix: String,
        state: inout State,
        eps: Double,
        normOffset: Double
    ) throws -> [Double] {
        let c = config
        let T = tokens.count
        let D = c.hiddenSize
        let S = c.hyperConnectionCount
        let SD = S * D
        let pleDim = c.pleEmbedDimension
        let pleHeadDim = c.ngramRowValues
        let pleHeads = c.ngramHeadCount

        // 1. Hash n-gram rows & dequantize from MNRNENG1 v3.
        let rowsPerToken = try hasher.rows(tokens: tokens, context: &state.pleNGramContext)
        let flatRows = rowsPerToken.flatMap { $0 }
        let fetched = try container.readEngramRows(flatRows)
        let engramType = container.engramLayout.ggmlType

        var pleEmbed = [Double](repeating: 0, count: T * pleDim)
        var rowBuf = [Double](repeating: 0, count: pleHeadDim)
        for t in 0..<T {
            for h in 0..<pleHeads {
                let raw = fetched[t * pleHeads + h].bytes
                try Self.dequantizeRowFloat64(
                    type: engramType, bytes: raw, cols: pleHeadDim, into: &rowBuf)
                let dst = t * pleDim + h * pleHeadDim
                if pleScale == 1.0 {
                    for d in 0..<pleHeadDim { pleEmbed[dst + d] = rowBuf[d] }
                } else {
                    for d in 0..<pleHeadDim { pleEmbed[dst + d] = rowBuf[d] * pleScale }
                }
            }
        }

        // 2. Key & value projections.
        let wKey = try cachedTensor(prefix + "ple_key.weight")
        let wVal = try cachedTensor(prefix + "ple_value.weight")
        let rawKey = matmul(input: pleEmbed, weight: wKey, batchSize: T, rows: SD, cols: pleDim)
        let value = matmul(input: pleEmbed, weight: wVal, batchSize: T, rows: D, cols: pleDim)

        // 3. Grouped RMSNorm on key and query (H).
        let wNormKey = try cachedTensor(prefix + "ple_norm_key.weight")
        let wNormQuery = try cachedTensor(prefix + "ple_norm_query.weight")
        let key = groupedRMSNorm(
            rawKey, weight: wNormKey, tokens: T, groups: S, groupSize: D,
            eps: eps, weightOffset: normOffset, sharedWeightAcrossGroups: false)
        let query = groupedRMSNorm(
            hidden, weight: wNormQuery, tokens: T, groups: S, groupSize: D,
            eps: eps, weightOffset: normOffset, sharedWeightAcrossGroups: false)

        // 4. Signed-sqrt gated value: gv[t, s, d] = sigmoid(sgn(dot) * sqrt(max(|dot|, 1e-6))) * value[t, d].
        let invSqrtD = 1.0 / Double(D).squareRoot()
        var gv = [Double](repeating: 0, count: T * SD)
        for t in 0..<T {
            let vBase = t * D
            for s in 0..<S {
                let base = t * SD + s * D
                var dot = 0.0
                for d in 0..<D {
                    dot += key[base + d] * query[base + d]
                }
                dot *= invSqrtD
                let sgn: Double = dot > 0.0 ? 1.0 : (dot < 0.0 ? -1.0 : 0.0)
                let g = sgn * Swift.max(abs(dot), 1e-6).squareRoot()
                let sig = Self.sigmoid(g)
                for d in 0..<D {
                    gv[base + d] = sig * value[vBase + d]
                }
            }
        }

        // 5. Grouped RMSNorm before dilated depthwise conv.
        let wNormConv = try cachedTensor(prefix + "ple_norm_conv.weight")
        let convIn = groupedRMSNorm(
            gv, weight: wNormConv, tokens: T, groups: S, groupSize: D,
            eps: eps, weightOffset: normOffset, sharedWeightAcrossGroups: false)

        // 6. Dilated depthwise causal conv + SiLU + residual add.
        let K = c.pleConvolutionKernel
        let dil = c.ngramSize
        let hist = (K - 1) * dil
        let wConv = try cachedTensor(prefix + "ple_conv1d.weight")

        var padded = [Double](repeating: 0, count: (hist + T) * SD)
        for i in 0..<(hist * SD) { padded[i] = state.pleConvState[i] }
        for i in 0..<(T * SD) { padded[hist * SD + i] = convIn[i] }

        var out = hidden
        for t in 0..<T {
            let outBase = t * SD
            for ch in 0..<SD {
                var sum = 0.0
                let wBase = ch * K
                for k in 0..<K {
                    sum += wConv[wBase + k] * padded[(t + k * dil) * SD + ch]
                }
                out[outBase + ch] += gv[outBase + ch] + Self.silu(sum)
            }
        }

        state.pleConvState = Array(padded[(T * SD)..<((T + hist) * SD)])
        return out
    }

    // MARK: - Gated DeltaNet (qwen4exp.cpp GGUF tiled V-head & sigmoid output gate)

    private func applyGDN(
        input: [Double],
        tokens T: Int,
        layer il: Int,
        prefix: String,
        state: inout State,
        eps: Double
    ) throws -> [Double] {
        let c = config
        let D = c.hiddenSize
        let Hk = c.linearKeyHeadCount
        let Hv = c.linearValueHeadCount
        let Dk = c.linearKeyHeadDimension
        let Dv = c.linearValueHeadDimension
        let keyDim = Hk * Dk
        let valDim = Hv * Dv
        let convChannels = 2 * keyDim + valDim
        let K = c.linearConvolutionKernel
        let hist = K - 1

        // 1. QKV + Z projection (merged attn_qkv_gate or separate).
        let qkv: [Double]
        let z: [Double]
        let mergedQKVGateName = prefix + "attn_qkv_gate.weight"
        if behaviour.ggufBehaviour?.attnQKVGateLayout == .mergedQKVThenGate,
            container.manifest.tensors[mergedQKVGateName] != nil
        {
            let w = try cachedTensor(mergedQKVGateName)
            let proj = matmul(
                input: input, weight: w, batchSize: T,
                rows: convChannels + valDim, cols: D)
            var qkvBuf = [Double](repeating: 0, count: T * convChannels)
            var zBuf = [Double](repeating: 0, count: T * valDim)
            let stride = convChannels + valDim
            for t in 0..<T {
                let base = t * stride
                for i in 0..<convChannels { qkvBuf[t * convChannels + i] = proj[base + i] }
                for i in 0..<valDim { zBuf[t * valDim + i] = proj[base + convChannels + i] }
            }
            qkv = qkvBuf
            z = zBuf
        } else {
            let wQKV = try cachedTensor(prefix + "attn_qkv.weight")
            let wGate = try cachedTensor(prefix + "attn_gate.weight")
            qkv = matmul(input: input, weight: wQKV, batchSize: T, rows: convChannels, cols: D)
            z = matmul(input: input, weight: wGate, batchSize: T, rows: valDim, cols: D)
        }

        // 2. Beta + Alpha projection (merged ssm_beta_alpha or separate).
        let betaRaw: [Double]
        let alphaRaw: [Double]
        let mergedBAName = prefix + "ssm_beta_alpha.weight"
        if behaviour.ggufBehaviour?.ssmBetaAlphaLayout == .mergedBetaThenAlpha,
            container.manifest.tensors[mergedBAName] != nil
        {
            let w = try cachedTensor(mergedBAName)
            let ba = matmul(input: input, weight: w, batchSize: T, rows: 2 * Hv, cols: D)
            var bBuf = [Double](repeating: 0, count: T * Hv)
            var aBuf = [Double](repeating: 0, count: T * Hv)
            for t in 0..<T {
                let base = t * 2 * Hv
                for h in 0..<Hv {
                    bBuf[t * Hv + h] = ba[base + h]
                    aBuf[t * Hv + h] = ba[base + Hv + h]
                }
            }
            betaRaw = bBuf
            alphaRaw = aBuf
        } else {
            let wB = try cachedTensor(prefix + "ssm_beta.weight")
            let wA = try cachedTensor(prefix + "ssm_alpha.weight")
            betaRaw = matmul(input: input, weight: wB, batchSize: T, rows: Hv, cols: D)
            alphaRaw = matmul(input: input, weight: wA, batchSize: T, rows: Hv, cols: D)
        }

        // 3. Gates: beta = sigmoid(betaRaw), decay = exp(ssm_a * softplus(alphaRaw + dt_bias)).
        // Note: in qwen4exp GGUF, ssm_a already stores -exp(A_log).
        let ssmA = try cachedTensor(prefix + "ssm_a")
        let dtBias = try cachedTensor(prefix + "ssm_dt.bias")
        var beta = [Double](repeating: 0, count: T * Hv)
        var decay = [Double](repeating: 0, count: T * Hv)
        for t in 0..<T {
            for h in 0..<Hv {
                let idx = t * Hv + h
                beta[idx] = Self.sigmoid(betaRaw[idx])
                let sp = Self.softplus(alphaRaw[idx] + dtBias[h])
                decay[idx] = Foundation.exp(ssmA[h] * sp)
            }
        }

        // 4. Causal depthwise conv1d + SiLU on qkv.
        let wConv = try cachedTensor(prefix + "ssm_conv1d.weight")
        var convState = state.gdnConvStates[il]!
        var window = [Double](repeating: 0, count: (hist + T) * convChannels)
        for i in 0..<(hist * convChannels) { window[i] = convState[i] }
        for i in 0..<(T * convChannels) { window[hist * convChannels + i] = qkv[i] }

        var convSilu = [Double](repeating: 0, count: T * convChannels)
        for t in 0..<T {
            let outBase = t * convChannels
            for ch in 0..<convChannels {
                var sum = 0.0
                let wBase = ch * K
                for k in 0..<K {
                    sum += wConv[wBase + k] * window[(t + k) * convChannels + ch]
                }
                convSilu[outBase + ch] = Self.silu(sum)
            }
        }
        convState = Array(window[(T * convChannels)..<((T + hist) * convChannels)])
        state.gdnConvStates[il] = convState

        // 5. Split & L2-normalize q (scaled by 1/sqrt(Dk)) and k.
        let qScale = 1.0 / Double(Dk).squareRoot()
        var qNorm = [Double](repeating: 0, count: T * Hk * Dk)
        var kNorm = [Double](repeating: 0, count: T * Hk * Dk)
        for t in 0..<T {
            let cBase = t * convChannels
            for hk in 0..<Hk {
                let qSrc = cBase + hk * Dk
                let kSrc = cBase + keyDim + hk * Dk
                var qSq = 0.0
                var kSq = 0.0
                for d in 0..<Dk {
                    let qv = convSilu[qSrc + d]
                    let kv = convSilu[kSrc + d]
                    qSq += qv * qv
                    kSq += kv * kv
                }
                let qInv = qScale / (qSq + eps).squareRoot()
                let kInv = 1.0 / (kSq + eps).squareRoot()
                let dst = (t * Hk + hk) * Dk
                for d in 0..<Dk {
                    qNorm[dst + d] = convSilu[qSrc + d] * qInv
                    kNorm[dst + d] = convSilu[kSrc + d] * kInv
                }
            }
        }

        // 6. Delta-rule recurrence with GGUF tiled V-head mapping (hk = hv % Hk).
        // State layout: [Hv, Dv, Dk] so row (hv, dv) is contiguous in dk.
        var recState = state.gdnRecurrentStates[il]!
        var coreOut = [Double](repeating: 0, count: T * Hv * Dv)
        for t in 0..<T {
            let vTokBase = t * convChannels + 2 * keyDim
            for hv in 0..<Hv {
                let hk = hv % Hk
                let qBase = (t * Hk + hk) * Dk
                let kBase = (t * Hk + hk) * Dk
                let vBase = vTokBase + hv * Dv
                let dVal = decay[t * Hv + hv]
                let bVal = beta[t * Hv + hv]
                let oBase = (t * Hv + hv) * Dv
                let headStateBase = hv * Dv * Dk

                for dv in 0..<Dv {
                    let sBase = headStateBase + dv * Dk
                    var mem = 0.0
                    for dk in 0..<Dk {
                        let decayed = recState[sBase + dk] * dVal
                        recState[sBase + dk] = decayed
                        mem += decayed * kNorm[kBase + dk]
                    }
                    let delta = (convSilu[vBase + dv] - mem) * bVal
                    var oVal = 0.0
                    for dk in 0..<Dk {
                        let updated = recState[sBase + dk] + kNorm[kBase + dk] * delta
                        recState[sBase + dk] = updated
                        oVal += updated * qNorm[qBase + dk]
                    }
                    coreOut[oBase + dv] = oVal
                }
            }
        }
        state.gdnRecurrentStates[il] = recState

        // 7. Gated RMSNorm (plain ssm_norm weight, SIGMOID gate per qwen4exp.cpp:765).
        let wSSMNorm = try cachedTensor(prefix + "ssm_norm.weight")
        var normed = [Double](repeating: 0, count: T * valDim)
        for t in 0..<T {
            for hv in 0..<Hv {
                let base = (t * Hv + hv) * Dv
                var sq = 0.0
                for dv in 0..<Dv {
                    let val = coreOut[base + dv]
                    sq += val * val
                }
                let invRMS = 1.0 / (sq / Double(Dv) + eps).squareRoot()
                for dv in 0..<Dv {
                    normed[base + dv] =
                        coreOut[base + dv] * invRMS * wSSMNorm[dv] * Self.sigmoid(z[base + dv])
                }
            }
        }

        // 8. Output projection.
        let wOut = try cachedTensor(prefix + "ssm_out.weight")
        return matmul(input: normed, weight: wOut, batchSize: T, rows: D, cols: valDim)
    }

    // MARK: - Qwen Sparse Attention + Indexer

    private func applyQSA(
        input: [Double],
        tokens T: Int,
        startPos: Int,
        layer il: Int,
        prefix: String,
        state: inout State,
        eps: Double,
        normOffset: Double
    ) throws -> (output: [Double], selectedGroups: [[Int]?]) {
        var kCache = state.qsaKeyCaches[il]!
        var vCache = state.qsaValueCaches[il]!
        var rawIdx = state.qsaRawIndexKeys[il]!
        var pooledIdx = state.qsaPooledIndexKeys[il]!
        let result = try applyQSACore(
            input: input,
            tokens: T,
            startPos: startPos,
            prefix: prefix,
            keyCache: &kCache,
            valueCache: &vCache,
            rawIndexKeys: &rawIdx,
            pooledIndexKeys: &pooledIdx,
            eps: eps,
            normOffset: normOffset)
        state.qsaKeyCaches[il] = kCache
        state.qsaValueCaches[il] = vCache
        state.qsaRawIndexKeys[il] = rawIdx
        state.qsaPooledIndexKeys[il] = pooledIdx
        return result
    }

    private func applyQSACore(
        input: [Double],
        tokens T: Int,
        startPos: Int,
        prefix: String,
        keyCache: inout [Double],
        valueCache: inout [Double],
        rawIndexKeys: inout [Double],
        pooledIndexKeys: inout [Double],
        eps: Double,
        normOffset: Double
    ) throws -> (output: [Double], selectedGroups: [[Int]?]) {
        let c = config
        let D = c.hiddenSize
        let Hq = c.attentionHeadCount
        let Hkv = c.keyValueHeadCount
        let headDim = c.attentionHeadDimension
        let rotaryDim = c.rotaryDimension
        let idxHeads = c.indexerHeadCount
        let idxDim = c.indexerHeadDimension
        let compress = c.indexerCompressRatio
        let groupBudget = c.indexerBudget / compress
        let perKV = Hq / Hkv

        // 1. Q (interleaved [q|gate] per head), K, V projections.
        let wQ = try cachedTensor(prefix + "attn_q.weight")
        let wK = try cachedTensor(prefix + "attn_k.weight")
        let wV = try cachedTensor(prefix + "attn_v.weight")
        let qFull = matmul(input: input, weight: wQ, batchSize: T, rows: Hq * headDim * 2, cols: D)
        let kProj = matmul(input: input, weight: wK, batchSize: T, rows: Hkv * headDim, cols: D)
        let vProj = matmul(input: input, weight: wV, batchSize: T, rows: Hkv * headDim, cols: D)

        let wQNorm = try cachedTensor(prefix + "attn_q_norm.weight")
        let wKNorm = try cachedTensor(prefix + "attn_k_norm.weight")

        var qHeads = [Double](repeating: 0, count: T * Hq * headDim)
        var gateHeads = [Double](repeating: 0, count: T * Hq * headDim)
        for t in 0..<T {
            for hq in 0..<Hq {
                let qSrc = t * Hq * 2 * headDim + (2 * hq) * headDim
                let gSrc = qSrc + headDim
                let dst = (t * Hq + hq) * headDim
                for d in 0..<headDim {
                    qHeads[dst + d] = qFull[qSrc + d]
                    gateHeads[dst + d] = qFull[gSrc + d]
                }
                applyRMSNormInPlace(
                    &qHeads, offset: dst, width: headDim,
                    weight: wQNorm, eps: eps, weightOffset: normOffset)
                applyPartialRoPEInPlace(
                    &qHeads, offset: dst, rotaryDim: rotaryDim, position: startPos + t)
            }
        }

        var kHeads = kProj
        for t in 0..<T {
            for hkv in 0..<Hkv {
                let dst = (t * Hkv + hkv) * headDim
                applyRMSNormInPlace(
                    &kHeads, offset: dst, width: headDim,
                    weight: wKNorm, eps: eps, weightOffset: normOffset)
                applyPartialRoPEInPlace(
                    &kHeads, offset: dst, rotaryDim: rotaryDim, position: startPos + t)
            }
        }

        // 2. Append K, V to KV cache.
        keyCache.append(contentsOf: kHeads)
        valueCache.append(contentsOf: vProj)

        // 3. Indexer raw K projection + complete-group pooling (mean -> RMSNorm -> RoPE at g*c).
        let wIdxK = try cachedTensor(prefix + "indexer.k_proj.weight")
        let wIdxKNorm = try cachedTensor(prefix + "indexer.k_norm.weight")
        let idxKRaw = matmul(input: input, weight: wIdxK, batchSize: T, rows: idxDim, cols: D)
        rawIndexKeys.append(contentsOf: idxKRaw)

        let firstNewGroup = startPos / compress
        let endGroups = (startPos + T) / compress
        if endGroups > firstNewGroup {
            let invC = 1.0 / Double(compress)
            for g in firstNewGroup..<endGroups {
                var pooled = [Double](repeating: 0, count: idxDim)
                for j in 0..<compress {
                    let src = (g * compress + j) * idxDim
                    for d in 0..<idxDim {
                        pooled[d] += rawIndexKeys[src + d]
                    }
                }
                for d in 0..<idxDim { pooled[d] *= invC }
                applyRMSNormInPlace(
                    &pooled, offset: 0, width: idxDim,
                    weight: wIdxKNorm, eps: eps, weightOffset: normOffset)
                applyPartialRoPEInPlace(
                    &pooled, offset: 0, rotaryDim: rotaryDim, position: g * compress)
                pooledIndexKeys.append(contentsOf: pooled)
            }
        }

        // 4. Per-token indexer selection (when completeGroups > groupBudget) + SDPA + sigmoid gate.
        let kCache = keyCache
        let vCache = valueCache
        let pooledKCache = pooledIndexKeys

        var wIdxQ: [Double]?
        var wIdxQNorm: [Double]?
        let softmaxScale = 1.0 / Double(headDim).squareRoot()
        let idxScale = 1.0 / Double(idxDim).squareRoot()

        var gatedAttn = [Double](repeating: 0, count: T * Hq * headDim)
        var selectedPerToken: [[Int]?] = []
        selectedPerToken.reserveCapacity(T)

        for t in 0..<T {
            let pos = startPos + t
            let completeGroups = (pos + 1) / compress
            let attended: [Int]

            if completeGroups > groupBudget {
                if wIdxQ == nil {
                    wIdxQ = try cachedTensor(prefix + "indexer.q_proj.weight")
                    wIdxQNorm = try cachedTensor(prefix + "indexer.q_norm.weight")
                }
                let xTok = Array(input[(t * D)..<((t + 1) * D)])
                var qIdx = matmul(
                    input: xTok, weight: wIdxQ!, batchSize: 1,
                    rows: idxHeads * idxDim, cols: D)
                for h in 0..<idxHeads {
                    applyRMSNormInPlace(
                        &qIdx, offset: h * idxDim, width: idxDim,
                        weight: wIdxQNorm!, eps: eps, weightOffset: normOffset)
                    applyPartialRoPEInPlace(
                        &qIdx, offset: h * idxDim, rotaryDim: rotaryDim, position: pos)
                }

                var scores = [Double](repeating: 0, count: completeGroups)
                for g in 0..<completeGroups {
                    let kBase = g * idxDim
                    var total = 0.0
                    for h in 0..<idxHeads {
                        let qBase = h * idxDim
                        var dot = 0.0
                        for d in 0..<idxDim {
                            dot += qIdx[qBase + d] * pooledKCache[kBase + d]
                        }
                        if dot > 0.0 {
                            total += dot
                        }
                    }
                    scores[g] = total * idxScale
                }

                let selected = Self.selectTopGroups(
                    scores: scores, budget: groupBudget, rule: behaviour.tieRule)
                selectedPerToken.append(selected)
                attended = Qwen4SparseAttentionSelection.attendedPositions(
                    position: pos, selectedGroups: selected, compressRatio: compress)
            } else {
                selectedPerToken.append(nil)
                attended = Array(0...pos)
            }

            // SDPA over attended positions + sigmoid output gate.
            for hq in 0..<Hq {
                let hkv = hq / perKV
                let qBase = (t * Hq + hq) * headDim
                var logits = [Double](repeating: 0, count: attended.count)
                var maxVal = -Double.infinity
                for (m, kvPos) in attended.enumerated() {
                    let kBase = (kvPos * Hkv + hkv) * headDim
                    var dot = 0.0
                    for d in 0..<headDim {
                        dot += qHeads[qBase + d] * kCache[kBase + d]
                    }
                    let s = dot * softmaxScale
                    logits[m] = s
                    if s > maxVal { maxVal = s }
                }

                var expSum = 0.0
                for m in 0..<attended.count {
                    let e = Foundation.exp(logits[m] - maxVal)
                    logits[m] = e
                    expSum += e
                }
                let invSum = 1.0 / expSum

                for d in 0..<headDim {
                    var acc = 0.0
                    for (m, kvPos) in attended.enumerated() {
                        let vBase = (kvPos * Hkv + hkv) * headDim
                        acc += (logits[m] * invSum) * vCache[vBase + d]
                    }
                    gatedAttn[qBase + d] = acc * Self.sigmoid(gateHeads[qBase + d])
                }
            }
        }

        // 5. Output projection.
        let wOut = try cachedTensor(prefix + "attn_output.weight")
        let output = matmul(
            input: gatedAttn, weight: wOut, batchSize: T, rows: D, cols: Hq * headDim)
        return (output, selectedPerToken)
    }

    // MARK: - MoE (Router + Shared Expert + EXPB v3 Routed Experts)

    private func applyMoE(
        input: [Double],
        tokens T: Int,
        unit: String,
        prefix: String
    ) throws -> (output: [Double], expertIDs: [[Int]], expertWeights: [[Double]]) {
        let c = config
        let D = c.hiddenSize
        let E = c.routedExpertCount
        let K = c.expertsPerToken
        let sharedInter = c.sharedExpertIntermediateSize
        let expertInter = c.expertIntermediateSize

        // 1. Router selection.
        let wRouter = try cachedTensor(prefix + "ffn_gate_inp.weight")
        let routerLogits = matmul(input: input, weight: wRouter, batchSize: T, rows: E, cols: D)

        var selectedIDs: [[Int]] = []
        var selectedWeights: [[Double]] = []
        selectedIDs.reserveCapacity(T)
        selectedWeights.reserveCapacity(T)

        for t in 0..<T {
            let row = Array(routerLogits[(t * E)..<((t + 1) * E)])
            let (ids, weights) = Self.routeToken(
                logits: row, topK: K, arithmetic: behaviour.routerArithmetic)
            selectedIDs.append(ids)
            selectedWeights.append(weights)
        }

        // 2. Shared expert: sigmoid(ffn_gate_inp_shexp . x) * down(silu(gate(x)) * up(x)).
        let wShGate = try cachedTensor(prefix + "ffn_gate_shexp.weight")
        let wShUp = try cachedTensor(prefix + "ffn_up_shexp.weight")
        let wShDown = try cachedTensor(prefix + "ffn_down_shexp.weight")
        let wShGateInp = try cachedTensor(prefix + "ffn_gate_inp_shexp.weight")

        let shGate = matmul(input: input, weight: wShGate, batchSize: T, rows: sharedInter, cols: D)
        let shUp = matmul(input: input, weight: wShUp, batchSize: T, rows: sharedInter, cols: D)
        var shMid = [Double](repeating: 0, count: T * sharedInter)
        for i in 0..<shMid.count {
            shMid[i] = Self.silu(shGate[i]) * shUp[i]
        }
        let shDown = matmul(input: shMid, weight: wShDown, batchSize: T, rows: D, cols: sharedInter)
        let shScalar = matmul(input: input, weight: wShGateInp, batchSize: T, rows: 1, cols: D)

        var output = [Double](repeating: 0, count: T * D)
        for t in 0..<T {
            let scale = Self.sigmoid(shScalar[t])
            let base = t * D
            for d in 0..<D {
                output[base + d] = scale * shDown[base + d]
            }
        }

        // 3. Routed experts from EXPB v3.
        guard let bundleLayout = container.expertBundles[unit],
            let bundleFile = container.manifest.ggmlBundleFile(unit: unit)
        else {
            throw Qwen4Error.artifact("\(unit) is missing EXPB v3 bundle")
        }

        // Cache dequantized experts touched during this layer call.
        var expertCache: [Int: (gate: [Double], up: [Double], down: [Double])] = [:]
        for t in 0..<T {
            let xTok = Array(input[(t * D)..<((t + 1) * D)])
            let outBase = t * D
            for k in 0..<K {
                let expert = selectedIDs[t][k]
                let weight = selectedWeights[t][k]
                let weights: (gate: [Double], up: [Double], down: [Double])
                if let cached = expertCache[expert] {
                    weights = cached
                } else {
                    let loaded = try loadExpertFloat64(
                        filePath: bundleFile.path, layout: bundleLayout, expert: expert)
                    expertCache[expert] = loaded
                    weights = loaded
                }
                let eGate = matmul(
                    input: xTok, weight: weights.gate, batchSize: 1, rows: expertInter, cols: D)
                let eUp = matmul(
                    input: xTok, weight: weights.up, batchSize: 1, rows: expertInter, cols: D)
                var eMid = [Double](repeating: 0, count: expertInter)
                for i in 0..<expertInter {
                    eMid[i] = Self.silu(eGate[i]) * eUp[i]
                }
                let eDown = matmul(
                    input: eMid, weight: weights.down, batchSize: 1, rows: D, cols: expertInter)
                for d in 0..<D {
                    output[outBase + d] += weight * eDown[d]
                }
            }
        }

        return (output, selectedIDs, selectedWeights)
    }

    // MARK: - Math Helpers

    @inline(__always)
    private static func sigmoid(_ x: Double) -> Double {
        if x >= 0 {
            return 1.0 / (1.0 + Foundation.exp(-x))
        } else {
            let e = Foundation.exp(x)
            return e / (1.0 + e)
        }
    }

    @inline(__always)
    private static func silu(_ x: Double) -> Double {
        x * sigmoid(x)
    }

    @inline(__always)
    private static func softplus(_ x: Double) -> Double {
        let m = Swift.max(x, 0.0)
        return m + Foundation.log1p(Foundation.exp(-abs(x)))
    }

    private func groupedRMSNorm(
        _ input: [Double],
        weight: [Double],
        tokens T: Int,
        groups G: Int,
        groupSize D: Int,
        eps: Double,
        weightOffset: Double,
        sharedWeightAcrossGroups: Bool
    ) -> [Double] {
        var out = [Double](repeating: 0, count: T * G * D)
        for t in 0..<T {
            for g in 0..<G {
                let base = (t * G + g) * D
                let wBase = sharedWeightAcrossGroups ? 0 : g * D
                var sq = 0.0
                for d in 0..<D {
                    let v = input[base + d]
                    sq += v * v
                }
                let invRMS = 1.0 / (sq / Double(D) + eps).squareRoot()
                for d in 0..<D {
                    out[base + d] = input[base + d] * invRMS * (weight[wBase + d] + weightOffset)
                }
            }
        }
        return out
    }

    private func applyRMSNormInPlace(
        _ data: inout [Double],
        offset: Int,
        width: Int,
        weight: [Double],
        eps: Double,
        weightOffset: Double
    ) {
        var sq = 0.0
        for d in 0..<width {
            let v = data[offset + d]
            sq += v * v
        }
        let invRMS = 1.0 / (sq / Double(width) + eps).squareRoot()
        for d in 0..<width {
            data[offset + d] = data[offset + d] * invRMS * (weight[d] + weightOffset)
        }
    }

    private func applyPartialRoPEInPlace(
        _ data: inout [Double],
        offset: Int,
        rotaryDim: Int,
        position: Int
    ) {
        let half = rotaryDim / 2
        let p = Double(position)
        for i in 0..<half {
            let angle = p * rotaryInvFreq[i]
            let cosA = Foundation.cos(angle)
            let sinA = Foundation.sin(angle)
            let x0 = data[offset + i]
            let x1 = data[offset + i + half]
            data[offset + i] = x0 * cosA - x1 * sinA
            data[offset + i + half] = x1 * cosA + x0 * sinA
        }
    }

    /// `Y[M, N] = X[M, K] @ W[N, K]^T` in exact float64.
    private func matmul(
        input: [Double],
        weight: [Double],
        batchSize M: Int,
        rows N: Int,
        cols K: Int
    ) -> [Double] {
        var out = [Double](repeating: 0, count: M * N)
        for m in 0..<M {
            let xBase = m * K
            let yBase = m * N
            for n in 0..<N {
                let wBase = n * K
                var acc = 0.0
                for k in 0..<K {
                    acc += input[xBase + k] * weight[wBase + k]
                }
                out[yBase + n] = acc
            }
        }
        return out
    }

    private static func routeToken(
        logits: [Double],
        topK: Int,
        arithmetic: Qwen4RouterArithmetic
    ) -> (ids: [Int], weights: [Double]) {
        let E = logits.count
        let scores: [Double]
        switch arithmetic {
        case .softmaxThenTopK:
            let maxL = logits.max() ?? 0
            var exps = [Double](repeating: 0, count: E)
            var sum = 0.0
            for i in 0..<E {
                let e = Foundation.exp(logits[i] - maxL)
                exps[i] = e
                sum += e
            }
            scores = exps.map { $0 / sum }
        case .topKThenSoftmax:
            scores = logits
        }

        let ordered = (0..<E).sorted { a, b in
            if scores[a] == scores[b] { return a < b }
            return scores[a] > scores[b]
        }
        let ids = Array(ordered.prefix(topK))
        let weights: [Double]
        switch arithmetic {
        case .softmaxThenTopK:
            let chosen = ids.map { scores[$0] }
            let sum = chosen.reduce(0.0, +)
            weights = chosen.map { $0 / sum }
        case .topKThenSoftmax:
            let chosen = ids.map { scores[$0] }
            let maxC = chosen.max() ?? 0
            let exps = chosen.map { Foundation.exp($0 - maxC) }
            let sum = exps.reduce(0.0, +)
            weights = exps.map { $0 / sum }
        }
        return (ids, weights)
    }

    private static func selectTopGroups(
        scores: [Double],
        budget: Int,
        rule: Qwen4SparseAttentionTieRule
    ) -> [Int] {
        guard budget < scores.count else { return Array(scores.indices) }
        let ordered = scores.indices.sorted { a, b in
            if scores[a] == scores[b] {
                return rule == .lowerGroupIndex ? a < b : a > b
            }
            return scores[a] > scores[b]
        }
        return ordered.prefix(budget).sorted()
    }

    private static func argmax(_ values: [Double]) -> Int {
        var bestIdx = 0
        var bestVal = -Double.infinity
        for (i, v) in values.enumerated() {
            if v > bestVal {
                bestVal = v
                bestIdx = i
            }
        }
        return bestIdx
    }

    private static func top1AndMargin(_ values: [Double]) -> (id: Int, margin: Double) {
        guard !values.isEmpty else { return (0, 0) }
        var bestIdx = 0
        var bestVal = -Double.infinity
        var secondVal = -Double.infinity
        for (i, raw) in values.enumerated() {
            let v = raw.isNaN ? -Double.infinity : raw
            if v > bestVal {
                secondVal = bestVal
                bestVal = v
                bestIdx = i
            } else if v > secondVal {
                secondVal = v
            }
        }
        if values.count < 2 || !bestVal.isFinite || !secondVal.isFinite {
            return (bestIdx, 0)
        }
        let diff = bestVal - secondVal
        return (bestIdx, diff.isFinite ? diff : 0)
    }

    // MARK: - Raw Container Readers -> Float64

    private func cachedTensor(_ name: String) throws -> [Double] {
        if let cached = tensorCache[name] {
            return cached
        }
        let loaded = try Self.loadStreamTensorFloat64(container: container, name: name)
        tensorCache[name] = loaded
        return loaded
    }

    private func loadHeadMatrixFloat64() throws -> [Double] {
        if let cached = headMatrixCache {
            return cached
        }
        let raw = try Self.readRawBytes(
            container: container,
            path: container.headFilePath,
            offset: container.headOffset,
            length: container.headTensor.bytes)
        let matrix = try Self.dequantizeMatrixFloat64(
            type: container.headType,
            bytes: raw,
            rows: container.headRows,
            cols: container.headCols)
        headMatrixCache = matrix
        return matrix
    }

    private func loadEmbeddingRowsFloat64(tokens: [Int]) throws -> [Double] {
        let D = container.embeddingCols
        let rowBytes = container.embeddingRowBytes
        let embType = container.embeddingType
        var out = [Double](repeating: 0, count: tokens.count * D)
        var rowBuf = [Double](repeating: 0, count: D)

        for (t, token) in tokens.enumerated() {
            guard (0..<container.embeddingRows).contains(token) else {
                throw Qwen4Error.operatorInput(
                    "token \(token) outside 0..<\(container.embeddingRows)")
            }
            let raw = try Self.readRawBytes(
                container: container,
                path: container.embeddingFilePath,
                offset: container.embeddingOffset + UInt64(token) * UInt64(rowBytes),
                length: rowBytes)
            try Self.dequantizeRowFloat64(type: embType, bytes: raw, cols: D, into: &rowBuf)
            let dst = t * D
            for d in 0..<D { out[dst + d] = rowBuf[d] }
        }
        return out
    }

    private func loadExpertFloat64(
        filePath: String,
        layout: ExpertBundleContainer.GGMLLayout,
        expert: Int
    ) throws -> (gate: [Double], up: [Double], down: [Double]) {
        let baseOffset = layout.bundleOffset(expert)
        let bundleBytes = try Self.readRawBytes(
            container: container,
            path: filePath,
            offset: baseOffset,
            length: layout.bundlePayloadBytes)

        func decodeProj(_ proj: ExpertBundleContainer.GGMLProjectionLayout) throws -> [Double] {
            let slice = bundleBytes.subdata(
                in: proj.offsetInBundle..<(proj.offsetInBundle + proj.payloadBytes))
            return try Self.dequantizeMatrixFloat64(
                type: proj.ggmlType, bytes: slice, rows: proj.rows, cols: proj.cols)
        }
        return (
            try decodeProj(layout.gate),
            try decodeProj(layout.up),
            try decodeProj(layout.down)
        )
    }

    private static func loadStreamTensorFloat64(
        container: Qwen4GGMLContainer,
        name: String
    ) throws -> [Double] {
        let tensor = try container.manifest.tensor(name)
        guard case .stream(let file, let offset) = tensor.placement,
            let ggmlType = tensor.ggmlType,
            let ggmlDims = tensor.ggmlDims,
            !ggmlDims.isEmpty
        else {
            throw Qwen4Error.artifact("\(name) is not a valid GGML stream tensor")
        }
        let cols = ggmlDims[0]
        let rows = ggmlDims.dropFirst().reduce(1, *)
        let raw = try readRawBytes(
            container: container, path: file, offset: offset, length: tensor.bytes)
        return try dequantizeMatrixFloat64(type: ggmlType, bytes: raw, rows: rows, cols: cols)
    }

    private static func readRawBytes(
        container: Qwen4GGMLContainer,
        path: String,
        offset: UInt64,
        length: Int
    ) throws -> Data {
        var data = Data(count: length)
        try container.fileAccess.withDescriptor(container.reference(path)) { descriptor in
            try data.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) throws -> Void in
                guard let base = raw.baseAddress, length > 0 else { return }
                var done = 0
                while done < length {
                    let got = pread(
                        descriptor, base.advanced(by: done), length - done,
                        off_t(offset) + off_t(done))
                    if got < 0 {
                        if errno == EINTR { continue }
                        throw StorageCoreError.posix(operation: "pread", path: path, code: errno)
                    }
                    guard got > 0 else {
                        throw StorageCoreError.shortTransfer(
                            operation: "pread", path: path, offset: offset + UInt64(done),
                            expected: length - done, actual: 0)
                    }
                    done += got
                }
            }
        }
        return data
    }

    private static func dequantizeMatrixFloat64(
        type: GGMLQuantType,
        bytes: Data,
        rows: Int,
        cols: Int
    ) throws -> [Double] {
        let rowBytes = try type.rowBytes(cols: cols)
        guard bytes.count >= rows * rowBytes else {
            throw Qwen4Error.artifact(
                "matrix \(type.name) [\(rows)x\(cols)] needs \(rows * rowBytes) B, got \(bytes.count)")
        }
        var out = [Double](repeating: 0, count: rows * cols)
        try bytes.withUnsafeBytes { (srcRaw: UnsafeRawBufferPointer) throws -> Void in
            guard let srcBase = srcRaw.baseAddress else { return }
            try out.withUnsafeMutableBufferPointer {
                (dstBuf: inout UnsafeMutableBufferPointer<Double>) throws -> Void in
                guard let dstBase = dstBuf.baseAddress else { return }
                for r in 0..<rows {
                    let rowPtr = UnsafeRawBufferPointer(
                        start: srcBase.advanced(by: r * rowBytes), count: rowBytes)
                    let dstRow = UnsafeMutableBufferPointer(
                        start: dstBase.advanced(by: r * cols), count: cols)
                    try dequantizeRowPointer(type: type, bytes: rowPtr, cols: cols, into: dstRow)
                }
            }
        }
        return out
    }

    private static func dequantizeRowFloat64<Bytes: ContiguousBytes>(
        type: GGMLQuantType,
        bytes: Bytes,
        cols: Int,
        into out: inout [Double]
    ) throws {
        try bytes.withUnsafeBytes { (srcRaw: UnsafeRawBufferPointer) throws -> Void in
            try out.withUnsafeMutableBufferPointer {
                (dstBuf: inout UnsafeMutableBufferPointer<Double>) throws -> Void in
                try dequantizeRowPointer(type: type, bytes: srcRaw, cols: cols, into: dstBuf)
            }
        }
    }

    private static func dequantizeRowPointer(
        type: GGMLQuantType,
        bytes: UnsafeRawBufferPointer,
        cols: Int,
        into out: UnsafeMutableBufferPointer<Double>
    ) throws {
        guard let base = bytes.baseAddress else { return }
        switch type {
        case .f32:
            for c in 0..<cols {
                let off = c * 4
                let b0 = UInt32(base.load(fromByteOffset: off + 0, as: UInt8.self))
                let b1 = UInt32(base.load(fromByteOffset: off + 1, as: UInt8.self))
                let b2 = UInt32(base.load(fromByteOffset: off + 2, as: UInt8.self))
                let b3 = UInt32(base.load(fromByteOffset: off + 3, as: UInt8.self))
                let bits = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                out[c] = Double(Float(bitPattern: bits))
            }
        case .bf16:
            for c in 0..<cols {
                let off = c * 2
                let b0 = UInt16(base.load(fromByteOffset: off + 0, as: UInt8.self))
                let b1 = UInt16(base.load(fromByteOffset: off + 1, as: UInt8.self))
                out[c] = Double(GGMLQuantReference.bfloat16ToFloat(b0 | (b1 << 8)))
            }
        default:
            let blockElems = type.blockElements
            let blockBytes = type.blockBytes
            let numBlocks = cols / blockElems
            guard let dstBase = out.baseAddress else { return }
            for b in 0..<numBlocks {
                let blockPtr = UnsafeRawBufferPointer(
                    start: base.advanced(by: b * blockBytes), count: blockBytes)
                let dstBlock = UnsafeMutableBufferPointer(
                    start: dstBase.advanced(by: b * blockElems), count: blockElems)
                try GGMLQuantReference.dequantizeBlock(type: type, block: blockPtr, into: dstBlock)
            }
        }
    }
}

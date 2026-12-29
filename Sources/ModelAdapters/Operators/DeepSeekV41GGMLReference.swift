import Darwin
import Foundation
import StorageCore

/// Exact float64 (`Double`) CPU reference implementation of upstream
/// `llama.cpp` `src/models/deepseek41.cpp` directly over a `format_version: 2`
/// (`layout: "gguf"`) ``DeepSeekV41GGMLContainer``.
///
/// Links only `Darwin`, `Foundation`, and `StorageCore` (zero `MLX`, zero
/// `MLXBridge`, zero `Metal`). Used as the float64 ground truth under the
/// 4-check rounding gate (`DECISIONS.md` entry 5) to verify
/// ``DeepSeekV41GGMLPass``.
public final class DeepSeekV41GGMLReference {
    /// Mutable per-sequence Engram lookback, sliding-window, compressor, and
    /// compressed KV / index-key cache state.
    public struct State: Sendable, Equatable {
        /// Total tokens processed since initialization or reset.
        public var position: Int
        /// Last `engramMaximumNGramSize - 1` tokens in chronological order.
        public var engramPrevTokens: [Int]
        /// Per layer `0..<L` sliding-window ring buffer `[windowSize * headDim]`,
        /// storing rotated window KV of token `p` at slot `p % windowSize`.
        public var windowRings: [Int: [Double]]
        /// Per KV-source layer append-only rotated compressed KV `[n_comp * headDim]`.
        public var compKVCaches: [Int: [Double]]
        /// Per KV-source layer append-only rotated index keys `[n_comp * indexHeadDim]`.
        public var indexKCaches: [Int: [Double]]
        /// Per ratio>1 KV-source layer pending unpooled KV rows `[ratio * headDim]`.
        public var compressorPendingKV: [Int: [Double]]
        /// Per ratio>1 KV-source layer pending unpooled gate scores `[ratio * headDim]`.
        public var compressorPendingScore: [Int: [Double]]

        public init(config c: DeepSeekV41Config) {
            var rings: [Int: [Double]] = [:]
            var compKVs: [Int: [Double]] = [:]
            var idxKs: [Int: [Double]] = [:]
            var pendKV: [Int: [Double]] = [:]
            var pendScore: [Int: [Double]] = [:]

            for il in 0..<c.numberOfLayers {
                rings[il] = [Double](repeating: 0, count: c.slidingWindow * c.attentionHeadDimension)
                if c.keyValueSourceLayers.contains(il) {
                    compKVs[il] = []
                    idxKs[il] = []
                    let ratio = c.compressionRatios[il]
                    if ratio > 1 {
                        pendKV[il] = [Double](repeating: 0, count: ratio * c.attentionHeadDimension)
                        pendScore[il] = [Double](repeating: 0, count: ratio * c.attentionHeadDimension)
                    }
                }
            }

            self.position = 0
            self.engramPrevTokens = []
            self.windowRings = rings
            self.compKVCaches = compKVs
            self.indexKCaches = idxKs
            self.compressorPendingKV = pendKV
            self.compressorPendingScore = pendScore
        }
    }

    /// Optional per-layer diagnostics captured when `captureTrace == true`.
    public struct Trace: Sendable {
        /// Hyper-connection residual stream `[T * hc * D]` after each layer `0..<L`.
        public let layerOutputs: [[Double]]
        /// Selected routed expert IDs `[T][K]` per layer `0..<L`.
        public let routedExperts: [Int: [[Int]]]
        /// Selected routed expert weights `[T][K]` per layer `0..<L`.
        public let routedWeights: [Int: [[Double]]]
        /// Sorted valid selected compressed row indices `[T][...]` per index-source layer.
        public let selectedCompressedIndices: [Int: [[Int]]]
        /// Experts per layer, best first, that its router ranks when applied to the last token's
        /// stream before the attention: twice as many as a token uses.
        public let guessedExperts: [[Int]]
        /// Final normalized hidden state `[T * D]` entering `output.weight`.
        public let finalHidden: [Double]
    }

    /// Output of a float64 reference forward or decode call.
    public struct ForwardOutput: Sendable {
        /// Vocabulary logits `[T * V]` when `allTokenLogits == true`, or `[V]` otherwise.
        public let logits: [Double]
        /// Vocabulary logits for the final token `[V]`.
        public let lastTokenLogits: [Double]
        /// Deterministic argmax token ID of `lastTokenLogits` (ties to lower ID).
        public let lastTokenArgmax: Int
        /// Optional per-layer trace when `captureTrace == true`.
        public let trace: Trace?
    }

    public let container: DeepSeekV41GGMLContainer
    public var config: DeepSeekV41Config { container.config }

    private let engramTokenMap: DeepSeekV41GGMLEngramTokenMap?
    private let plainRoPEFreqs: [Double]
    private let compRoPEFreqs: [Double]
    private var tensorCache: [String: [Double]] = [:]
    private var headMatrixCache: [Double]?

    public init(container: DeepSeekV41GGMLContainer) throws {
        let c = container.config
        guard c.ropeHeadDimension > 0, c.ropeHeadDimension % 2 == 0 else {
            throw DeepSeekV41Error.configuration(
                "qk_rope_head_dim \(c.ropeHeadDimension) must be positive and even")
        }
        guard c.attentionHeadDimension > c.ropeHeadDimension else {
            throw DeepSeekV41Error.configuration(
                "head_dim \(c.attentionHeadDimension) must exceed qk_rope_head_dim \(c.ropeHeadDimension)")
        }
        guard c.indexHeadDimension >= c.ropeHeadDimension else {
            throw DeepSeekV41Error.configuration(
                "index_head_dim \(c.indexHeadDimension) must be >= qk_rope_head_dim \(c.ropeHeadDimension)")
        }
        guard c.numberOfAttentionHeads % c.outputGroups == 0 else {
            throw DeepSeekV41Error.configuration(
                "num_attention_heads \(c.numberOfAttentionHeads) must be divisible by o_groups \(c.outputGroups)")
        }

        self.container = container
        if !c.engramLayerIDs.isEmpty {
            self.engramTokenMap = try container.loadEngramTokenMap()
        } else {
            self.engramTokenMap = nil
        }

        self.plainRoPEFreqs = Self.computeRoPEFrequencies(
            dimension: c.ropeHeadDimension,
            base: Double(c.ropeTheta),
            originalSequenceLength: 0,
            factor: Double(c.ropeFactor),
            betaFast: Double(c.ropeBetaFast),
            betaSlow: Double(c.ropeBetaSlow))
        self.compRoPEFreqs = Self.computeRoPEFrequencies(
            dimension: c.ropeHeadDimension,
            base: Double(c.compressionRopeTheta),
            originalSequenceLength: c.ropeOriginalLength,
            factor: Double(c.ropeFactor),
            betaFast: Double(c.ropeBetaFast),
            betaSlow: Double(c.ropeBetaSlow))
    }

    /// Creates a fresh zero state for a new sequence.
    public func makeState() -> State {
        State(config: config)
    }

    /// Runs a single-token stateful decode step (`T = 1`) in exact float64.
    public func decode(
        token: Int,
        state: inout State,
        captureTrace: Bool = false
    ) throws -> ForwardOutput {
        try forward(tokens: [token], state: &state, allTokenLogits: true, captureTrace: captureTrace)
    }

    /// Runs a `T >= 1` prefill or decode pass in exact float64, advancing `state`.
    public func forward(
        tokens: [Int],
        state: inout State,
        allTokenLogits: Bool = true,
        captureTrace: Bool = false
    ) throws -> ForwardOutput {
        guard !tokens.isEmpty else {
            throw DeepSeekV41Error.configuration("DeepSeekV41GGMLReference.forward requires at least one token")
        }
        let c = config
        let T = tokens.count
        let startPos = state.position
        guard T <= c.maximumPositionCount - startPos else {
            throw DeepSeekV41Error.configuration(
                "sequence length \(startPos + T) exceeds maximumPositionCount \(c.maximumPositionCount)")
        }
        for tok in tokens {
            guard (0..<c.vocabularySize).contains(tok) else {
                throw DeepSeekV41Error.configuration(
                    "token \(tok) is outside 0..<\(c.vocabularySize)")
            }
        }

        let D = c.hiddenSize
        let hc = c.hyperConnectionMultiplicity
        let hcD = hc * D
        let V = c.vocabularySize
        let eps = Double(c.rmsNormEpsilon)

        // 1. Token embeddings (Q5_K) -> tile across hc streams: H[T, hc, D].
        let embRows = try loadEmbeddingRowsFloat64(tokens: tokens)
        var hidden = [Double](repeating: 0, count: T * hcD)
        for t in 0..<T {
            let srcBase = t * D
            for s in 0..<hc {
                let dstBase = t * hcD + s * D
                for d in 0..<D {
                    hidden[dstBase + d] = embRows[srcBase + d]
                }
            }
        }

        // Compute Engram lookback history before mutating state.
        let prevHistory = state.engramPrevTokens

        var prePrev: [Double]? = nil
        var activeKVSourceLayer: Int? = nil
        var activeTopK: [[Int]]? = nil
        var candidateBlocks: [[Bool]]? = nil
        var candidateNComp: Int = 0

        var layerOutputs: [[Double]] = []
        var routedExpertsMap: [Int: [[Int]]] = [:]
        var routedWeightsMap: [Int: [[Double]]] = [:]
        var selectedCompMap: [Int: [[Int]]] = [:]
        var guessedExperts: [[Int]] = []
        if captureTrace {
            layerOutputs.reserveCapacity(c.numberOfLayers)
        }

        // 2. Decoder trunk layers blk.0 ..< blk.(L-1).
        for il in 0..<c.numberOfLayers {
            let prefix = "blk.\(il)."

            // 2a. Engram injection (when il is in config.engramLayerIDs).
            if c.hasEngram(block: il) {
                hidden = try applyEngram(
                    hidden: hidden,
                    tokens: tokens,
                    startPos: startPos,
                    prevTokens: prevHistory,
                    layer: il,
                    prefix: prefix,
                    eps: eps)
            }

            // 2b. Single-pass mHC attention sublayer.
            let attnResidual = hidden
            let attnMix = try applyHCMixes(
                hidden: hidden,
                fnName: prefix + "hc_attn_fn.weight",
                scaleName: prefix + "hc_attn_scale.weight",
                baseName: prefix + "hc_attn_base.weight",
                tokens: T,
                eps: eps)

            if captureTrace {
                let early = rmsNorm(
                    applyHCPre(hidden: hidden, preMix: attnMix.pre, tokens: T),
                    weight: try cachedTensor(prefix + "ffn_norm.weight"), rows: T, cols: D, eps: eps)
                let logits = matmul(
                    input: Array(early.suffix(D)), weight: try cachedTensor(prefix + "ffn_gate_inp.weight"),
                    batchSize: 1, rows: c.routedExpertCount, cols: D)
                let scores = zip(logits, try cachedTensor(prefix + "exp_probs_b.bias"))
                    .map { Self.sqrtSoftplus($0) + $1 }
                guessedExperts.append(Self.topKIndices(
                    scores, count: Swift.min(2 * c.expertsPerToken, c.routedExpertCount)))
            }

            let attnPre = applyHCPre(hidden: hidden, preMix: prePrev, tokens: T)
            let attnNormW = try cachedTensor(prefix + "attn_norm.weight")
            let attnIn = rmsNorm(attnPre, weight: attnNormW, rows: T, cols: D, eps: eps)

            let (attnOut, selectedComp) = try applyAttention41(
                input: attnIn,
                tokens: T,
                startPos: startPos,
                layer: il,
                prefix: prefix,
                state: &state,
                activeKVSourceLayer: &activeKVSourceLayer,
                activeTopK: &activeTopK,
                candidateBlocks: &candidateBlocks,
                candidateNComp: &candidateNComp,
                eps: eps)
            if captureTrace, let selectedComp {
                selectedCompMap[il] = selectedComp
            }

            hidden = applyHCPost(
                branch: attnOut,
                residual: attnResidual,
                post: attnMix.post,
                comb: attnMix.comb,
                tokens: T)

            // 2c. Single-pass mHC FFN/MoE sublayer.
            let ffnResidual = hidden
            let ffnMix = try applyHCMixes(
                hidden: hidden,
                fnName: prefix + "hc_ffn_fn.weight",
                scaleName: prefix + "hc_ffn_scale.weight",
                baseName: prefix + "hc_ffn_base.weight",
                tokens: T,
                eps: eps)
            prePrev = ffnMix.pre

            let ffnPre = applyHCPre(hidden: hidden, preMix: attnMix.pre, tokens: T)
            let ffnNormW = try cachedTensor(prefix + "ffn_norm.weight")
            let ffnIn = rmsNorm(ffnPre, weight: ffnNormW, rows: T, cols: D, eps: eps)

            let moe = try applyMoE(input: ffnIn, tokens: T, layer: il, prefix: prefix)
            if captureTrace {
                routedExpertsMap[il] = moe.expertIDs
                routedWeightsMap[il] = moe.expertWeights
            }

            hidden = applyHCPost(
                branch: moe.output,
                residual: ffnResidual,
                post: ffnMix.post,
                comb: ffnMix.comb,
                tokens: T)

            if captureTrace {
                layerOutputs.append(hidden)
            }
        }

        // 3. Final collapse with last FFN's pre-mix (no hc_head_* in V4.1) + output_norm.
        let collapsed = applyHCPre(hidden: hidden, preMix: prePrev, tokens: T)
        let outNormW = try cachedTensor("output_norm.weight")
        let finalHidden = rmsNorm(collapsed, weight: outNormW, rows: T, cols: D, eps: eps)

        // 4. Q5_K output head projection.
        let headW = try loadHeadMatrixFloat64()
        let logits: [Double]
        let lastLogits: [Double]
        if allTokenLogits {
            logits = matmul(input: finalHidden, weight: headW, batchSize: T, rows: V, cols: D)
            let lastBase = (T - 1) * V
            lastLogits = Array(logits[lastBase..<(lastBase + V)])
        } else {
            let lastInput = Array(finalHidden[((T - 1) * D)..<(T * D)])
            lastLogits = matmul(input: lastInput, weight: headW, batchSize: 1, rows: V, cols: D)
            logits = lastLogits
        }

        // Advance persistent sequence state only after full success.
        state.position += T
        if c.engramMaximumNGramSize > 1 {
            let keep = c.engramMaximumNGramSize - 1
            var combined = state.engramPrevTokens
            combined.append(contentsOf: tokens)
            if combined.count > keep {
                state.engramPrevTokens = Array(combined.suffix(keep))
            } else {
                state.engramPrevTokens = combined
            }
        }

        let argmax = Self.argmax(lastLogits)
        let trace: Trace? = captureTrace
            ? Trace(
                layerOutputs: layerOutputs,
                routedExperts: routedExpertsMap,
                routedWeights: routedWeightsMap,
                selectedCompressedIndices: selectedCompMap,
                guessedExperts: guessedExperts,
                finalHidden: finalHidden)
            : nil

        return ForwardOutput(
            logits: logits,
            lastTokenLogits: lastLogits,
            lastTokenArgmax: argmax,
            trace: trace)
    }

    // MARK: - Engram N-Gram Hash & Injection (`deepseek41.cpp`: `engram_hash`, `build_engram`)

    /// Computes layer-local Engram row indices (`[T * n_cols]`) matching
    /// `llama_model_deepseek41::engram_hash` verbatim, mapped into the split
    /// `MNRNENG1` v3 file using `slice.headOffsetsLocal`.
    public static func engramLocalRows(
        tokens: [Int],
        startPos: Int,
        prevTokens: [Int],
        slice: DeepSeekV41GGMLManifest.EngramSlice,
        tokenMap: DeepSeekV41GGMLEngramTokenMap,
        ngramSize: Int,
        headsPerNgram: Int
    ) -> [UInt64] {
        let T = tokens.count
        let nCols = (ngramSize - 1) * headsPerNgram
        let padClass = Int64(tokenMap[tokenMap.padTokenID])
        let padU64 = UInt64(bitPattern: padClass)
        let mults = slice.multipliers.map { UInt64(bitPattern: $0) }
        let primes = slice.headVocabSizes
        let localOffs = slice.headOffsetsLocal

        @inline(__always)
        func compressedID(_ tok: Int) -> Int64 {
            guard tok >= 0, tok < tokenMap.vocabSize else { return -1 }
            return Int64(tokenMap[tok])
        }

        @inline(__always)
        func tokenAt(shift: Int, index i: Int) -> Int {
            let localIdx = i - shift
            if localIdx >= 0 {
                return tokens[localIdx]
            }
            let prevIdx = prevTokens.count + localIdx
            if prevIdx >= 0 && prevIdx < prevTokens.count {
                return prevTokens[prevIdx]
            }
            return -1
        }

        var out = [UInt64]()
        out.reserveCapacity(T * nCols)
        var toks = [UInt64](repeating: 0, count: ngramSize)

        for i in 0..<T {
            let pos = startPos + i
            let c0 = compressedID(tokens[i])
            var blocked = (c0 == -1)
            toks[0] = blocked ? padU64 : UInt64(bitPattern: c0)
            for s in 1..<ngramSize {
                let cs = (pos - s < 0) ? -1 : compressedID(tokenAt(shift: s, index: i))
                blocked = blocked || (cs == -1)
                toks[s] = blocked ? padU64 : UInt64(bitPattern: cs)
            }

            var rolling = toks[0] &* mults[0]
            for o in 1..<ngramSize {
                rolling ^= toks[o] &* mults[o]
                for h in 0..<headsPerNgram {
                    let col = (o - 1) * headsPerNgram + h
                    let row = (rolling % primes[col]) + localOffs[col]
                    out.append(row)
                }
            }
        }
        return out
    }

    private func applyEngram(
        hidden: [Double],
        tokens: [Int],
        startPos: Int,
        prevTokens: [Int],
        layer il: Int,
        prefix: String,
        eps: Double
    ) throws -> [Double] {
        guard let tokenMap = engramTokenMap,
            let slice = container.engramSlices[il],
            let layout = container.engramLayouts[il]
        else {
            throw DeepSeekV41Error.engram("layer \(il) missing Engram metadata or token map")
        }
        let c = config
        let T = tokens.count
        let D = c.hiddenSize
        let hc = c.hyperConnectionMultiplicity
        let nCols = c.engramRowsPerToken
        let headDim = c.engramHeadDimension
        let rowsDim = nCols * headDim

        let localRows = Self.engramLocalRows(
            tokens: tokens,
            startPos: startPos,
            prevTokens: prevTokens,
            slice: slice,
            tokenMap: tokenMap,
            ngramSize: c.engramMaximumNGramSize,
            headsPerNgram: c.engramHeadCount)
        let fetched = try container.readEngramRows(layer: il, rows: localRows)

        // Dequantize [T * nCols] rows into [T, nCols * headDim].
        var rowFeatures = [Double](repeating: 0, count: T * rowsDim)
        for (idx, item) in fetched.enumerated() {
            let deq = try item.bytes.withUnsafeBytes { (raw: UnsafeRawBufferPointer) throws -> [Double] in
                try GGMLQuantReference.dequantizeRow(type: layout.ggmlType, bytes: raw, cols: headDim)
            }
            let dstBase = idx * headDim
            for j in 0..<headDim {
                rowFeatures[dstBase + j] = deq[j]
            }
        }

        // kv = rows @ engram_kv^T -> [T, (hc + 1) * D]
        let wKV = try cachedTensor(prefix + "engram_kv.weight")
        let kv = matmul(
            input: rowFeatures, weight: wKV,
            batchSize: T, rows: (hc + 1) * D, cols: rowsDim)
        let egate = try cachedTensor(prefix + "engram_gate.weight")  // [hc, D]

        var out = hidden
        let invSqrtD = 1.0 / Foundation.sqrt(Double(D))
        let kvStride = (hc + 1) * D

        for t in 0..<T {
            let valBase = t * kvStride + hc * D
            for s in 0..<hc {
                let hBase = t * hc * D + s * D
                let kBase = t * kvStride + s * D
                let gBase = s * D

                var sumSqH = 0.0
                var sumSqK = 0.0
                for d in 0..<D {
                    let hv = hidden[hBase + d]
                    let kvv = kv[kBase + d]
                    sumSqH += hv * hv
                    sumSqK += kvv * kvv
                }
                let invRmsH = 1.0 / Foundation.sqrt(sumSqH / Double(D) + eps)
                let invRmsK = 1.0 / Foundation.sqrt(sumSqK / Double(D) + eps)

                var dot = 0.0
                for d in 0..<D {
                    dot += (hidden[hBase + d] * invRmsH) * (kv[kBase + d] * invRmsK) * egate[gBase + d]
                }
                dot *= invSqrtD

                // sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)); sign(0) = +1
                let mag = Foundation.sqrt(Swift.max(abs(dot), 1e-6))
                let signedMag = dot < 0.0 ? -mag : mag
                let gate = Self.sigmoid(signedMag)

                for d in 0..<D {
                    out[hBase + d] = hidden[hBase + d] + gate * kv[valBase + d]
                }
            }
        }
        return out
    }

    // MARK: - Sinkhorn Hyper-Connections

    private struct HCMixes {
        let pre: [Double]   // [T * hc]
        let post: [Double]  // [T * hc]
        let comb: [Double]  // [T * hc * hc]
    }

    private func applyHCMixes(
        hidden: [Double],
        fnName: String,
        scaleName: String,
        baseName: String,
        tokens T: Int,
        eps: Double
    ) throws -> HCMixes {
        let c = config
        let D = c.hiddenSize
        let hc = c.hyperConnectionMultiplicity
        let hcD = hc * D
        let mixDim = (2 + hc) * hc
        let hcEps = Double(c.hyperConnectionEpsilon)
        let iters = c.hyperConnectionSinkhornIterations

        let wFn = try cachedTensor(fnName)
        let scale = try cachedTensor(scaleName)
        let base = try cachedTensor(baseName)
        guard scale.count == 3, base.count == mixDim else {
            throw DeepSeekV41Error.artifact("invalid hc scale/base sizes for \(fnName)")
        }

        let proj = matmul(input: hidden, weight: wFn, batchSize: T, rows: mixDim, cols: hcD)

        var pre = [Double](repeating: 0, count: T * hc)
        var post = [Double](repeating: 0, count: T * hc)
        var comb = [Double](repeating: 0, count: T * hc * hc)

        for t in 0..<T {
            let hBase = t * hcD
            var sumSq = 0.0
            for j in 0..<hcD {
                let v = hidden[hBase + j]
                sumSq += v * v
            }
            let invRms = 1.0 / Foundation.sqrt(sumSq / Double(hcD) + eps)

            let pBase = t * mixDim
            for s in 0..<hc {
                let mPre = proj[pBase + s] * invRms * scale[0] + base[s]
                pre[t * hc + s] = Self.sigmoid(mPre) + hcEps

                let mPost = proj[pBase + hc + s] * invRms * scale[1] + base[hc + s]
                post[t * hc + s] = 2.0 * Self.sigmoid(mPost)
            }

            // Sinkhorn: row softmax + hcEps, col norm, then (iters - 1) x (row norm, col norm).
            var mat = [Double](repeating: 0, count: hc * hc)
            for i in 0..<hc {
                var rowMax = -Double.infinity
                for j in 0..<hc {
                    let idx = 2 * hc + i * hc + j
                    let v = proj[pBase + idx] * invRms * scale[2] + base[idx]
                    mat[i * hc + j] = v
                    if v > rowMax { rowMax = v }
                }
                var rowSum = 0.0
                for j in 0..<hc {
                    let e = Foundation.exp(mat[i * hc + j] - rowMax)
                    mat[i * hc + j] = e
                    rowSum += e
                }
                let invRow = 1.0 / rowSum
                for j in 0..<hc {
                    mat[i * hc + j] = mat[i * hc + j] * invRow + hcEps
                }
            }

            // First column normalization.
            for j in 0..<hc {
                var colSum = 0.0
                for i in 0..<hc { colSum += mat[i * hc + j] }
                let invCol = 1.0 / (colSum + hcEps)
                for i in 0..<hc { mat[i * hc + j] *= invCol }
            }

            if iters > 1 {
                for _ in 1..<iters {
                    for i in 0..<hc {
                        var rowSum = 0.0
                        for j in 0..<hc { rowSum += mat[i * hc + j] }
                        let invRow = 1.0 / (rowSum + hcEps)
                        for j in 0..<hc { mat[i * hc + j] *= invRow }
                    }
                    for j in 0..<hc {
                        var colSum = 0.0
                        for i in 0..<hc { colSum += mat[i * hc + j] }
                        let invCol = 1.0 / (colSum + hcEps)
                        for i in 0..<hc { mat[i * hc + j] *= invCol }
                    }
                }
            }

            let cBase = t * hc * hc
            for k in 0..<(hc * hc) {
                comb[cBase + k] = mat[k]
            }
        }

        return HCMixes(pre: pre, post: post, comb: comb)
    }

    private func applyHCPre(hidden: [Double], preMix: [Double]?, tokens T: Int) -> [Double] {
        let D = config.hiddenSize
        let hc = config.hyperConnectionMultiplicity
        var out = [Double](repeating: 0, count: T * D)
        if let preMix {
            for t in 0..<T {
                let oBase = t * D
                for s in 0..<hc {
                    let w = preMix[t * hc + s]
                    let hBase = t * hc * D + s * D
                    for d in 0..<D {
                        out[oBase + d] += w * hidden[hBase + d]
                    }
                }
            }
        } else {
            // Layer 0 attention: identity pre-mix selects copy 0.
            for t in 0..<T {
                let hBase = t * hc * D
                let oBase = t * D
                for d in 0..<D {
                    out[oBase + d] = hidden[hBase + d]
                }
            }
        }
        return out
    }

    /// V4.1 `hc_post`: column contraction of `comb`:
    /// `out[t, j, d] = post[t, j] * branch[t, d] + sum_i comb[t, i, j] * residual[t, i, d]`.
    private func applyHCPost(
        branch: [Double],
        residual: [Double],
        post: [Double],
        comb: [Double],
        tokens T: Int
    ) -> [Double] {
        let D = config.hiddenSize
        let hc = config.hyperConnectionMultiplicity
        var out = [Double](repeating: 0, count: T * hc * D)
        for t in 0..<T {
            let bBase = t * D
            let cBase = t * hc * hc
            for j in 0..<hc {
                let pj = post[t * hc + j]
                let oBase = t * hc * D + j * D
                for d in 0..<D {
                    var acc = pj * branch[bBase + d]
                    for i in 0..<hc {
                        acc += comb[cBase + i * hc + j] * residual[t * hc * D + i * D + d]
                    }
                    out[oBase + d] = acc
                }
            }
        }
        return out
    }

    // MARK: - CSA2 + MLA Attention (`deepseek41.cpp`: `build_attention41`)

    private func applyAttention41(
        input cur: [Double],
        tokens T: Int,
        startPos: Int,
        layer il: Int,
        prefix: String,
        state: inout State,
        activeKVSourceLayer: inout Int?,
        activeTopK: inout [[Int]]?,
        candidateBlocks: inout [[Bool]]?,
        candidateNComp: inout Int,
        eps: Double
    ) throws -> (output: [Double], selectedComp: [[Int]]?) {
        let c = config
        let D = c.hiddenSize
        let H = c.numberOfAttentionHeads
        let Dh = c.attentionHeadDimension
        let Dr = c.ropeHeadDimension
        let qLora = c.queryLowRank
        let oGroups = c.outputGroups
        let oLora = c.outputLowRank
        let headsPerGroup = H / oGroups
        let groupInDim = headsPerGroup * Dh
        let windowSize = c.slidingWindow
        let ratio = try c.compressionRatio(block: il)
        let isKVSource = c.keyValueSourceLayers.contains(il)
        let isIndexSource = c.indexSourceLayers.contains(il)
        let isCandidateSource = (il == c.candidateSourceLayer)
        let usesCandidate = (c.candidateSourceLayer >= 0 && il > c.candidateSourceLayer && isIndexSource)
        let freqs = ratio == 0 ? plainRoPEFreqs : compRoPEFreqs
        let kqScale = 1.0 / Foundation.sqrt(Double(Dh))

        // 1. Q projection + norm + RoPE.
        let wQA = try cachedTensor(prefix + "attn_q_a.weight")
        let qANormW = try cachedTensor(prefix + "attn_q_a_norm.weight")
        let wQB = try cachedTensor(prefix + "attn_q_b.weight")
        let qrRaw = matmul(input: cur, weight: wQA, batchSize: T, rows: qLora, cols: D)
        let qr = rmsNorm(qrRaw, weight: qANormW, rows: T, cols: qLora, eps: eps)
        var q = matmul(input: qr, weight: wQB, batchSize: T, rows: H * Dh, cols: qLora)
        applyRoPETailInPlace(
            &q, tokens: T, heads: H, headDim: Dh, ropeDim: Dr,
            startPos: startPos, posStride: 1, freqs: freqs, inverse: false)

        // 2. Sliding-window KV projection + norm + RoPE.
        let wKV = try cachedTensor(prefix + "attn_kv.weight")
        let kvNormW = try cachedTensor(prefix + "attn_kv_a_norm.weight")
        let kvRaw = matmul(input: cur, weight: wKV, batchSize: T, rows: Dh, cols: D)
        var kv = rmsNorm(kvRaw, weight: kvNormW, rows: T, cols: Dh, eps: eps)
        applyRoPETailInPlace(
            &kv, tokens: T, heads: 1, headDim: Dh, ropeDim: Dr,
            startPos: startPos, posStride: 1, freqs: freqs, inverse: false)

        // Assemble chronological window view [histLen + T, Dh] covering all
        // positions needed by queries startPos ..< startPos + T without ring overwrite.
        let histLen = Swift.min(startPos, windowSize - 1)
        let basePos = startPos - histLen
        var windowKeys = [Double](repeating: 0, count: (histLen + T) * Dh)
        let prevRing = state.windowRings[il]!
        for hIdx in 0..<histLen {
            let p = basePos + hIdx
            let slot = p % windowSize
            let srcBase = slot * Dh
            let dstBase = hIdx * Dh
            for d in 0..<Dh { windowKeys[dstBase + d] = prevRing[srcBase + d] }
        }
        for t in 0..<T {
            let srcBase = t * Dh
            let dstBase = (histLen + t) * Dh
            for d in 0..<Dh { windowKeys[dstBase + d] = kv[srcBase + d] }
        }
        // Persist trailing min(T, windowSize) rows into ring buffer.
        var nextRing = prevRing
        let ringWriteStart = Swift.max(0, T - windowSize)
        for t in ringWriteStart..<T {
            let slot = (startPos + t) % windowSize
            let srcBase = t * Dh
            let dstBase = slot * Dh
            for d in 0..<Dh { nextRing[dstBase + d] = kv[srcBase + d] }
        }
        state.windowRings[il] = nextRing

        // 3. Compressor + compressed KV & index-key cache update (when ratio > 0).
        var selectedForTrace: [[Int]]? = nil
        var activeSelectedComp: [[Int]]? = nil

        if ratio > 0 {
            if isKVSource {
                try updateCompressorAndKVSource(
                    cur: cur, tokens: T, startPos: startPos,
                    layer: il, prefix: prefix, ratio: ratio,
                    freqs: freqs, eps: eps, state: &state)
                activeKVSourceLayer = il
            }

            let nComp = (startPos + T) / ratio
            if nComp > 0 {
                guard let kvSrc = activeKVSourceLayer,
                    let compKVCache = state.compKVCaches[kvSrc],
                    let indexKCache = state.indexKCaches[kvSrc],
                    compKVCache.count >= nComp * Dh,
                    indexKCache.count >= nComp * c.indexHeadDimension
                else {
                    throw DeepSeekV41Error.configuration(
                        "layer \(il) needs \(nComp) compressed rows but no KV source published them")
                }

                if isIndexSource {
                    let selected = try runIndexer(
                        cur: cur, qr: qr, indexKCache: indexKCache,
                        tokens: T, startPos: startPos, ratio: ratio, nComp: nComp,
                        prefix: prefix, freqs: freqs,
                        isCandidateSource: isCandidateSource,
                        usesCandidate: usesCandidate,
                        candidateBlocks: &candidateBlocks,
                        candidateNComp: &candidateNComp)
                    activeTopK = selected
                    activeSelectedComp = selected
                    selectedForTrace = selected
                } else {
                    guard let published = activeTopK else {
                        throw DeepSeekV41Error.configuration(
                            "layer \(il) reuses Top-K but no index source published one")
                    }
                    activeSelectedComp = published
                }
            }
        }

        // 4. Combined causal sliding-window + compressed sparse attention with attn_sinks.
        let sinks = try cachedTensor(prefix + "attn_sinks.weight")
        let compCache: [Double]? = (ratio > 0 && activeSelectedComp != nil)
            ? state.compKVCaches[activeKVSourceLayer!] : nil

        var attnOut = [Double](repeating: 0, count: T * H * Dh)
        for t in 0..<T {
            let pos = startPos + t
            let winStartPos = Swift.max(0, pos - windowSize + 1)
            let winStartIdx = winStartPos - basePos
            let winEndIdx = pos - basePos  // inclusive
            let compIdxs = activeSelectedComp?[t] ?? []

            for h in 0..<H {
                let qBase = (t * H + h) * Dh
                let sinkVal = sinks[h]
                var runMax = sinkVal
                var sumExp = 1.0
                var acc = [Double](repeating: 0, count: Dh)

                // Window keys [winStartIdx ... winEndIdx].
                for wIdx in winStartIdx...winEndIdx {
                    let kBase = wIdx * Dh
                    var dot = 0.0
                    for d in 0..<Dh { dot += q[qBase + d] * windowKeys[kBase + d] }
                    let s = dot * kqScale
                    if s > runMax {
                        let rescale = Foundation.exp(runMax - s)
                        sumExp = sumExp * rescale + 1.0
                        for d in 0..<Dh { acc[d] = acc[d] * rescale + windowKeys[kBase + d] }
                        runMax = s
                    } else {
                        let w = Foundation.exp(s - runMax)
                        sumExp += w
                        for d in 0..<Dh { acc[d] += w * windowKeys[kBase + d] }
                    }
                }

                // Selected compressed keys (in ascending index order).
                if let compCache, !compIdxs.isEmpty {
                    for g in compIdxs {
                        let kBase = g * Dh
                        var dot = 0.0
                        for d in 0..<Dh { dot += q[qBase + d] * compCache[kBase + d] }
                        let s = dot * kqScale
                        if s > runMax {
                            let rescale = Foundation.exp(runMax - s)
                            sumExp = sumExp * rescale + 1.0
                            for d in 0..<Dh { acc[d] = acc[d] * rescale + compCache[kBase + d] }
                            runMax = s
                        } else {
                            let w = Foundation.exp(s - runMax)
                            sumExp += w
                            for d in 0..<Dh { acc[d] += w * compCache[kBase + d] }
                        }
                    }
                }

                let invZ = 1.0 / sumExp
                let oBase = (t * H + h) * Dh
                for d in 0..<Dh { attnOut[oBase + d] = acc[d] * invZ }
            }
        }

        // 5. Inverse RoPE (`attn_derope`).
        applyRoPETailInPlace(
            &attnOut, tokens: T, heads: H, headDim: Dh, ropeDim: Dr,
            startPos: startPos, posStride: 1, freqs: freqs, inverse: true)

        // 6. Grouped attn_output_a `[groupInDim, oLora, oGroups]` -> attn_output_b `[oGroups * oLora, D]`.
        let wOA = try cachedTensor(prefix + "attn_output_a.weight")
        let wOB = try cachedTensor(prefix + "attn_output_b.weight")
        var oa = [Double](repeating: 0, count: T * oGroups * oLora)
        let groupWeightStride = oLora * groupInDim
        for g in 0..<oGroups {
            let wBase = g * groupWeightStride
            for t in 0..<T {
                let xBase = t * H * Dh + g * groupInDim
                let yBase = t * oGroups * oLora + g * oLora
                for r in 0..<oLora {
                    let rowBase = wBase + r * groupInDim
                    var acc = 0.0
                    for k in 0..<groupInDim {
                        acc += wOA[rowBase + k] * attnOut[xBase + k]
                    }
                    oa[yBase + r] = acc
                }
            }
        }
        let projected = matmul(input: oa, weight: wOB, batchSize: T, rows: D, cols: oGroups * oLora)
        return (projected, selectedForTrace)
    }

    private func updateCompressorAndKVSource(
        cur: [Double],
        tokens T: Int,
        startPos: Int,
        layer il: Int,
        prefix: String,
        ratio: Int,
        freqs: [Double],
        eps: Double,
        state: inout State
    ) throws {
        let c = config
        let D = c.hiddenSize
        let Dh = c.attentionHeadDimension
        let Dr = c.ropeHeadDimension
        let idxDim = c.indexHeadDimension

        let wCompKV = try cachedTensor(prefix + "attn_compressor_kv.weight")
        let compNormW = try cachedTensor(prefix + "attn_compressor_norm.weight")
        let stateKV = matmul(input: cur, weight: wCompKV, batchSize: T, rows: Dh, cols: D)

        let firstBlock = startPos / ratio
        let newLatents: [Double]
        let newBlocks: Int

        if ratio == 1 {
            newBlocks = T
            newLatents = rmsNorm(stateKV, weight: compNormW, rows: T, cols: Dh, eps: eps)
        } else {
            let wCompGate = try cachedTensor(prefix + "attn_compressor_gate.weight")
            let stateScore = matmul(input: cur, weight: wCompGate, batchSize: T, rows: Dh, cols: D)

            let pending = startPos % ratio
            let total = pending + T
            newBlocks = total / ratio
            let rem = total % ratio

            var pendKV = state.compressorPendingKV[il]!
            var pendScore = state.compressorPendingScore[il]!

            @inline(__always)
            func kvAt(_ idx: Int, _ d: Int) -> Double {
                idx < pending ? pendKV[idx * Dh + d] : stateKV[(idx - pending) * Dh + d]
            }
            @inline(__always)
            func scoreAt(_ idx: Int, _ d: Int) -> Double {
                idx < pending ? pendScore[idx * Dh + d] : stateScore[(idx - pending) * Dh + d]
            }

            var pooled = [Double](repeating: 0, count: newBlocks * Dh)
            for b in 0..<newBlocks {
                let baseIdx = b * ratio
                for d in 0..<Dh {
                    var maxS = -Double.infinity
                    for r in 0..<ratio {
                        let sv = scoreAt(baseIdx + r, d)
                        if sv > maxS { maxS = sv }
                    }
                    var sumE = 0.0
                    var weighted = 0.0
                    for r in 0..<ratio {
                        let e = Foundation.exp(scoreAt(baseIdx + r, d) - maxS)
                        sumE += e
                        weighted += e * kvAt(baseIdx + r, d)
                    }
                    pooled[b * Dh + d] = weighted / sumE
                }
            }

            // Persist trailing `rem` rows into pending buffers.
            if rem > 0 {
                let cutoff = newBlocks * ratio
                var nextKV = [Double](repeating: 0, count: ratio * Dh)
                var nextScore = [Double](repeating: 0, count: ratio * Dh)
                for r in 0..<rem {
                    for d in 0..<Dh {
                        nextKV[r * Dh + d] = kvAt(cutoff + r, d)
                        nextScore[r * Dh + d] = scoreAt(cutoff + r, d)
                    }
                }
                pendKV = nextKV
                pendScore = nextScore
            }
            state.compressorPendingKV[il] = pendKV
            state.compressorPendingScore[il] = pendScore

            newLatents = newBlocks > 0
                ? rmsNorm(pooled, weight: compNormW, rows: newBlocks, cols: Dh, eps: eps)
                : []
        }

        guard newBlocks > 0 else { return }

        // Indexer K from UNROTATED latent, then RoPE at group-start position `firstBlock * ratio`.
        let wIdxK = try cachedTensor(prefix + "indexer.attn_k.weight")
        let idxKNormW = try cachedTensor(prefix + "indexer.k_norm.weight")
        let ikRaw = matmul(input: newLatents, weight: wIdxK, batchSize: newBlocks, rows: idxDim, cols: Dh)
        var ik = rmsNorm(ikRaw, weight: idxKNormW, rows: newBlocks, cols: idxDim, eps: eps)
        applyRoPETailInPlace(
            &ik, tokens: newBlocks, heads: 1, headDim: idxDim, ropeDim: Dr,
            startPos: firstBlock * ratio, posStride: ratio, freqs: freqs, inverse: false)

        // Compressed KV rotated AFTER indexer K.
        var compRot = newLatents
        applyRoPETailInPlace(
            &compRot, tokens: newBlocks, heads: 1, headDim: Dh, ropeDim: Dr,
            startPos: firstBlock * ratio, posStride: ratio, freqs: freqs, inverse: false)

        state.indexKCaches[il]!.append(contentsOf: ik)
        state.compKVCaches[il]!.append(contentsOf: compRot)
    }

    private func runIndexer(
        cur: [Double],
        qr: [Double],
        indexKCache: [Double],
        tokens T: Int,
        startPos: Int,
        ratio: Int,
        nComp: Int,
        prefix: String,
        freqs: [Double],
        isCandidateSource: Bool,
        usesCandidate: Bool,
        candidateBlocks: inout [[Bool]]?,
        candidateNComp: inout Int
    ) throws -> [[Int]] {
        let c = config
        let D = c.hiddenSize
        let qLora = c.queryLowRank
        let idxH = c.indexHeadCount
        let idxD = c.indexHeadDimension
        let Dr = c.ropeHeadDimension

        let wIQB = try cachedTensor(prefix + "indexer.attn_q_b.weight")
        let wIProj = try cachedTensor(prefix + "indexer.proj.weight")

        var iq = matmul(input: qr, weight: wIQB, batchSize: T, rows: idxH * idxD, cols: qLora)
        applyRoPETailInPlace(
            &iq, tokens: T, heads: idxH, headDim: idxD, ropeDim: Dr,
            startPos: startPos, posStride: 1, freqs: freqs, inverse: false)

        var iw = matmul(input: cur, weight: wIProj, batchSize: T, rows: idxH, cols: D)
        let iwScale = 1.0 / Foundation.sqrt(Double(idxD * idxH))
        for i in 0..<iw.count { iw[i] *= iwScale }

        // Compute [T, nComp] scores with causal reachability mask.
        var scores = [[Double]](repeating: [Double](repeating: -.infinity, count: nComp), count: T)
        for t in 0..<T {
            let nVis = (startPos + t + 1) / ratio
            let lim = Swift.min(nVis, nComp)
            for g in 0..<lim {
                let kBase = g * idxD
                var total = 0.0
                for h in 0..<idxH {
                    let qBase = (t * idxH + h) * idxD
                    var dot = 0.0
                    for d in 0..<idxD { dot += iq[qBase + d] * indexKCache[kBase + d] }
                    if dot > 0.0 {
                        total += dot * iw[t * idxH + h]
                    }
                }
                scores[t][g] = total
            }
        }

        // Level 1 candidate block selection (candidate_source_layer) or Level 2 masking.
        let bs = c.candidateBlockSize
        let nBlk = (nComp + bs - 1) / bs
        if isCandidateSource {
            let kBlk = Swift.min(c.candidateTopKBlocks, nBlk)
            var masks = [[Bool]]()
            masks.reserveCapacity(T)
            for t in 0..<T {
                let nVis = (startPos + t + 1) / ratio
                var bmax = [Double](repeating: -.infinity, count: nBlk)
                for g in 0..<nComp {
                    let b = g / bs
                    if scores[t][g] > bmax[b] { bmax[b] = scores[t][g] }
                }
                if nVis > 0 {
                    let newestBlk = (nVis - 1) / bs
                    if newestBlk < nBlk && bmax[newestBlk].isFinite {
                        bmax[newestBlk] += 1e30
                    }
                }
                let chosenBlocks = Self.topKIndices(bmax, count: kBlk)
                var mask = [Bool](repeating: false, count: nComp)
                for b in chosenBlocks where bmax[b] > -.infinity {
                    let gStart = b * bs
                    let gEnd = Swift.min(gStart + bs, nComp)
                    for g in gStart..<gEnd { mask[g] = true }
                }
                masks.append(mask)
            }
            candidateBlocks = masks
            candidateNComp = nComp
        } else if usesCandidate {
            guard let masks = candidateBlocks, candidateNComp == nComp, masks.count == T else {
                throw DeepSeekV41Error.configuration(
                    "candidate consumer layer missing compatible candidate blocks")
            }
            for t in 0..<T {
                for g in 0..<nComp where !masks[t][g] {
                    scores[t][g] = -.infinity
                }
            }
        }

        // Top-K selection per token; discard unreachable (-inf) entries and sort ascending.
        let kSel = Swift.min(c.indexTopK, nComp)
        var result = [[Int]]()
        result.reserveCapacity(T)
        for t in 0..<T {
            let nVis = (startPos + t + 1) / ratio
            let top = Self.topKIndices(scores[t], count: kSel)
                .filter { $0 < nVis && scores[t][$0] > -.infinity }
                .sorted()
            result.append(top)
        }
        return result
    }

    // MARK: - MoE (`sqrtsoftplus` / `noaux_tc` + Shared + EXPB v3 Routed Experts)

    private struct MoEResult {
        let output: [Double]
        let expertIDs: [[Int]]
        let expertWeights: [[Double]]
    }

    private func applyMoE(
        input cur: [Double],
        tokens T: Int,
        layer il: Int,
        prefix: String
    ) throws -> MoEResult {
        let c = config
        let D = c.hiddenSize
        let E = c.routedExpertCount
        let K = c.expertsPerToken
        let inter = c.expertIntermediateSize
        let clampExp = Double(container.manifest.model.swigluClampExp)
        let clampShexp = Double(container.manifest.model.swigluClampShexp)

        // 1. Router (BF16 weight accumulated in high precision + text bias `exp_probs_b.bias`).
        let wRouter = try cachedTensor(prefix + "ffn_gate_inp.weight")
        let bias = try cachedTensor(prefix + "exp_probs_b.bias")
        let logits = matmul(input: cur, weight: wRouter, batchSize: T, rows: E, cols: D)

        var expertIDs = [[Int]]()
        var expertWeights = [[Double]]()
        expertIDs.reserveCapacity(T)
        expertWeights.reserveCapacity(T)

        for t in 0..<T {
            let base = t * E
            var scores = [Double](repeating: 0, count: E)
            var ranked = [Double](repeating: 0, count: E)
            for e in 0..<E {
                let s = Self.sqrtSoftplus(logits[base + e])
                scores[e] = s
                ranked[e] = s + bias[e]
            }
            let chosen = Self.topKIndices(ranked, count: K)
            var weights = chosen.map { scores[$0] }
            if c.normalizedTopK && K > 1 {
                let denom = weights.reduce(0.0, +) + 1e-20
                weights = weights.map { $0 / denom }
            }
            let routeScale = Double(c.routingScale)
            weights = weights.map { $0 * routeScale }
            expertIDs.append(chosen)
            expertWeights.append(weights)
        }

        // 2. Shared expert (Q5_K, swiglu_clamp_shexp).
        let wShGate = try cachedTensor(prefix + "ffn_gate_shexp.weight")
        let wShUp = try cachedTensor(prefix + "ffn_up_shexp.weight")
        let wShDown = try cachedTensor(prefix + "ffn_down_shexp.weight")
        let shGate = matmul(input: cur, weight: wShGate, batchSize: T, rows: inter, cols: D)
        let shUp = matmul(input: cur, weight: wShUp, batchSize: T, rows: inter, cols: D)
        var shMid = [Double](repeating: 0, count: T * inter)
        for i in 0..<(T * inter) {
            shMid[i] = Self.swigluClamp(gate: shGate[i], up: shUp[i], limit: clampShexp)
        }
        var output = matmul(input: shMid, weight: wShDown, batchSize: T, rows: D, cols: inter)

        // 3. Routed experts from EXPB v3 (IQ1_S / IQ1_M / IQ2_* + swiglu_clamp_exp).
        let unit = DeepSeekV41GGMLManifest.layerUnit(il)
        let expFile = try container.manifest.expertBundleFile(unit: unit)
        guard let layout = container.expertBundles[unit] else {
            throw DeepSeekV41Error.experts("missing EXPB v3 layout for \(unit)")
        }

        let uniqueExperts = Array(Set(expertIDs.flatMap { $0 })).sorted()
        var expertMatrices: [Int: (gate: [Double], up: [Double], down: [Double])] = [:]
        expertMatrices.reserveCapacity(uniqueExperts.count)

        try container.fileAccess.withDescriptor(container.reference(expFile.path)) { fd in
            for e in uniqueExperts {
                var rawBundle = [UInt8](repeating: 0, count: layout.bundlePayloadBytes)
                let offset = layout.bundleOffset(e)
                try rawBundle.withUnsafeMutableBytes { (buf: UnsafeMutableRawBufferPointer) throws -> Void in
                    guard let base = buf.baseAddress else { return }
                    try Self.readExactly(
                        descriptor: fd, path: expFile.path, offset: offset,
                        length: layout.bundlePayloadBytes, into: base)
                }
                let gateM = try Self.dequantizeBundleProjection(
                    rawBundle, proj: layout.projection(.gate))
                let upM = try Self.dequantizeBundleProjection(
                    rawBundle, proj: layout.projection(.up))
                let downM = try Self.dequantizeBundleProjection(
                    rawBundle, proj: layout.projection(.down))
                expertMatrices[e] = (gateM, upM, downM)
            }
        }

        for t in 0..<T {
            let xRow = Array(cur[(t * D)..<((t + 1) * D)])
            let oBase = t * D
            for slot in 0..<K {
                let e = expertIDs[t][slot]
                let w = expertWeights[t][slot]
                let mats = expertMatrices[e]!
                let gVec = matmul(input: xRow, weight: mats.gate, batchSize: 1, rows: inter, cols: D)
                let uVec = matmul(input: xRow, weight: mats.up, batchSize: 1, rows: inter, cols: D)
                var mid = [Double](repeating: 0, count: inter)
                for j in 0..<inter {
                    mid[j] = Self.swigluClamp(gate: gVec[j], up: uVec[j], limit: clampExp)
                }
                let downVec = matmul(input: mid, weight: mats.down, batchSize: 1, rows: D, cols: inter)
                for d in 0..<D {
                    output[oBase + d] += w * downVec[d]
                }
            }
        }

        return MoEResult(output: output, expertIDs: expertIDs, expertWeights: expertWeights)
    }

    // MARK: - Math Helpers

    @inline(__always)
    private static func sigmoid(_ x: Double) -> Double {
        1.0 / (1.0 + Foundation.exp(-x))
    }

    @inline(__always)
    private static func silu(_ x: Double) -> Double {
        x * sigmoid(x)
    }

    @inline(__always)
    private static func sqrtSoftplus(_ x: Double) -> Double {
        let sp = x > 20.0 ? x : Foundation.log1p(Foundation.exp(x))
        return Foundation.sqrt(sp)
    }

    @inline(__always)
    private static func swigluClamp(gate: Double, up: Double, limit: Double) -> Double {
        if limit > 0.0 {
            let g = Swift.min(gate, limit)
            let u = Swift.min(Swift.max(up, -limit), limit)
            return silu(g) * u
        }
        return silu(gate) * up
    }

    private func rmsNorm(
        _ input: [Double], weight: [Double], rows: Int, cols: Int, eps: Double
    ) -> [Double] {
        var out = [Double](repeating: 0, count: rows * cols)
        for r in 0..<rows {
            let base = r * cols
            var sq = 0.0
            for c in 0..<cols {
                let v = input[base + c]
                sq += v * v
            }
            let inv = 1.0 / Foundation.sqrt(sq / Double(cols) + eps)
            for c in 0..<cols {
                out[base + c] = input[base + c] * inv * weight[c]
            }
        }
        return out
    }

    private func matmul(
        input: [Double], weight: [Double], batchSize M: Int, rows N: Int, cols K: Int
    ) -> [Double] {
        var out = [Double](repeating: 0, count: M * N)
        for m in 0..<M {
            let xBase = m * K
            let yBase = m * N
            for n in 0..<N {
                let wBase = n * K
                var acc = 0.0
                for k in 0..<K {
                    acc += weight[wBase + k] * input[xBase + k]
                }
                out[yBase + n] = acc
            }
        }
        return out
    }

    /// Computes plain (`originalSequenceLength == 0`) or YaRN (`originalSequenceLength > 0`)
    /// inverse frequencies for interleaved pair RoPE, matching `deepseek41.cpp` and
    /// `DeepSeekV41RotaryTable`.
    public static func computeRoPEFrequencies(
        dimension: Int,
        base: Double,
        originalSequenceLength: Int,
        factor: Double,
        betaFast: Double,
        betaSlow: Double
    ) -> [Double] {
        let half = dimension / 2
        var freqs = (0..<half).map { pair in
            1.0 / Foundation.pow(base, Double(2 * pair) / Double(dimension))
        }
        if originalSequenceLength > 0 {
            func correctedDim(_ rotations: Double) -> Double {
                Double(dimension)
                    * Foundation.log(Double(originalSequenceLength) / (rotations * 2.0 * .pi))
                    / (2.0 * Foundation.log(base))
            }
            let low = Swift.max(Foundation.floor(correctedDim(betaFast)), 0.0)
            let high = Swift.min(Foundation.ceil(correctedDim(betaSlow)), Double(dimension - 1))
            let denom = Swift.max(high - low, 1e-3)
            for pair in 0..<half {
                let ramp = Swift.min(Swift.max((Double(pair) - low) / denom, 0.0), 1.0)
                let smooth = 1.0 - ramp
                freqs[pair] = (freqs[pair] / factor) * (1.0 - smooth) + freqs[pair] * smooth
            }
        }
        return freqs
    }

    private func applyRoPETailInPlace(
        _ data: inout [Double],
        tokens T: Int,
        heads H: Int,
        headDim Dh: Int,
        ropeDim Dr: Int,
        startPos: Int,
        posStride: Int,
        freqs: [Double],
        inverse: Bool
    ) {
        let offset = Dh - Dr
        let half = Dr / 2
        for t in 0..<T {
            let pos = Double(startPos + t * posStride)
            for h in 0..<H {
                let base = (t * H + h) * Dh + offset
                for p in 0..<half {
                    let angle = pos * freqs[p]
                    let cosA = Foundation.cos(angle)
                    let sinA = inverse ? -Foundation.sin(angle) : Foundation.sin(angle)
                    let x0 = data[base + 2 * p]
                    let x1 = data[base + 2 * p + 1]
                    data[base + 2 * p] = x0 * cosA - x1 * sinA
                    data[base + 2 * p + 1] = x0 * sinA + x1 * cosA
                }
            }
        }
    }

    private static func topKIndices(_ values: [Double], count: Int) -> [Int] {
        guard count > 0 else { return [] }
        let ordered = values.indices.sorted { a, b in
            let va = values[a]
            let vb = values[b]
            if va == vb { return a < b }
            if va.isNaN { return false }
            if vb.isNaN { return true }
            return va > vb
        }
        return Array(ordered.prefix(Swift.min(count, values.count)))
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

    // MARK: - Container Tensor Reading & Float64 Dequantization

    private func cachedTensor(_ name: String) throws -> [Double] {
        if let existing = tensorCache[name] { return existing }
        let loaded = try Self.loadStreamTensorFloat64(container: container, name: name)
        tensorCache[name] = loaded
        return loaded
    }

    private func loadHeadMatrixFloat64() throws -> [Double] {
        if let existing = headMatrixCache { return existing }
        let loaded = try Self.loadStreamTensorFloat64(container: container, name: "output.weight")
        headMatrixCache = loaded
        return loaded
    }

    private func loadEmbeddingRowsFloat64(tokens: [Int]) throws -> [Double] {
        let cols = container.embeddingCols
        let rowBytes = container.embeddingRowBytes
        let qtype = container.embeddingType
        let distinct = Array(Set(tokens)).sorted()
        var byToken = [Int: [Double]]()
        byToken.reserveCapacity(distinct.count)

        try container.fileAccess.withDescriptor(container.reference(container.embeddingFilePath)) { fd in
            var rawRow = [UInt8](repeating: 0, count: rowBytes)
            for tok in distinct {
                let offset = container.embeddingOffset + UInt64(tok) * UInt64(rowBytes)
                try rawRow.withUnsafeMutableBytes { (buf: UnsafeMutableRawBufferPointer) throws -> Void in
                    guard let base = buf.baseAddress else { return }
                    try Self.readExactly(
                        descriptor: fd, path: container.embeddingFilePath,
                        offset: offset, length: rowBytes, into: base)
                }
                byToken[tok] = try Self.dequantizeMatrixRows(
                    rawRow, type: qtype, rows: 1, cols: cols)
            }
        }

        var out = [Double]()
        out.reserveCapacity(tokens.count * cols)
        for tok in tokens {
            out.append(contentsOf: byToken[tok]!)
        }
        return out
    }

    private static func loadStreamTensorFloat64(
        container: DeepSeekV41GGMLContainer, name: String
    ) throws -> [Double] {
        let tensor = try container.manifest.tensor(name)
        guard case .stream(let filePath, let offset, _) = tensor.placement else {
            throw DeepSeekV41Error.artifact("\(name) is not in a deterministic stream")
        }
        guard let byteCount = Int(exactly: tensor.bytes), byteCount > 0 else {
            throw DeepSeekV41Error.artifact("\(name) byte size \(tensor.bytes) overflows Int")
        }
        let rows = try DeepSeekV41GGMLManifest.checkedRowCount(
            ggmlDims: tensor.ggmlDims, tensorName: name)
        let cols = tensor.ggmlDims[0]
        var bytes = [UInt8](repeating: 0, count: byteCount)
        try container.fileAccess.withDescriptor(container.reference(filePath)) { fd in
            try bytes.withUnsafeMutableBytes { (buf: UnsafeMutableRawBufferPointer) throws -> Void in
                guard let base = buf.baseAddress else { return }
                try readExactly(
                    descriptor: fd, path: filePath, offset: offset,
                    length: byteCount, into: base)
            }
        }
        return try dequantizeMatrixRows(bytes, type: tensor.ggmlType, rows: rows, cols: cols)
    }

    private static func dequantizeBundleProjection(
        _ bundle: [UInt8], proj: ExpertBundleContainer.GGMLProjectionLayout
    ) throws -> [Double] {
        let slice = Array(bundle[proj.offsetInBundle..<(proj.offsetInBundle + proj.payloadBytes)])
        return try dequantizeMatrixRows(slice, type: proj.ggmlType, rows: proj.rows, cols: proj.cols)
    }

    private static func dequantizeMatrixRows(
        _ bytes: [UInt8], type: GGMLQuantType, rows: Int, cols: Int
    ) throws -> [Double] {
        let total = rows * cols
        switch type {
        case .f32:
            var out = [Double](repeating: 0, count: total)
            bytes.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
                guard let base = raw.baseAddress else { return }
                for i in 0..<total {
                    let off = i * 4
                    let b0 = UInt32(base.load(fromByteOffset: off, as: UInt8.self))
                    let b1 = UInt32(base.load(fromByteOffset: off + 1, as: UInt8.self))
                    let b2 = UInt32(base.load(fromByteOffset: off + 2, as: UInt8.self))
                    let b3 = UInt32(base.load(fromByteOffset: off + 3, as: UInt8.self))
                    out[i] = Double(Float(bitPattern: b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)))
                }
            }
            return out

        case .bf16:
            var out = [Double](repeating: 0, count: total)
            bytes.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
                guard let base = raw.baseAddress else { return }
                for i in 0..<total {
                    let off = i * 2
                    let b0 = UInt16(base.load(fromByteOffset: off, as: UInt8.self))
                    let b1 = UInt16(base.load(fromByteOffset: off + 1, as: UInt8.self))
                    out[i] = Double(GGMLQuantReference.bfloat16ToFloat(b0 | (b1 << 8)))
                }
            }
            return out

        default:
            let rowBytes = try type.rowBytes(cols: cols)
            var out = [Double](repeating: 0, count: total)
            try bytes.withUnsafeBytes { (raw: UnsafeRawBufferPointer) throws -> Void in
                for r in 0..<rows {
                    let slice = UnsafeRawBufferPointer(
                        rebasing: raw[(r * rowBytes)..<((r + 1) * rowBytes)])
                    let row = try GGMLQuantReference.dequantizeRow(type: type, bytes: slice, cols: cols)
                    let dst = r * cols
                    for c in 0..<cols { out[dst + c] = row[c] }
                }
            }
            return out
        }
    }

    private static func readExactly(
        descriptor: Int32, path: String, offset: UInt64, length: Int,
        into destination: UnsafeMutableRawPointer
    ) throws {
        guard length >= 0, let start = off_t(exactly: offset) else {
            throw DeepSeekV41Error.artifact("\(path): unrepresentable offset \(offset)")
        }
        var done = 0
        while done < length {
            let got = pread(
                descriptor, destination.advanced(by: done), length - done, start + off_t(done))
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

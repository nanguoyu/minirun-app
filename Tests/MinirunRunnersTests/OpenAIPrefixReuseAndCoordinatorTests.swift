import Foundation
import MLX
import MLXBridge
import MinirunKit
import MinirunServer
@testable import ModelAdapters
import StorageCore
import XCTest

@testable import MinirunRunners

/// Self-contained synthetic DeepSeek V4.1 weight source for fast, public-export-safe
/// end-to-end verification of `DeepSeekV41HeldSession` (prefix reuse, prefix-miss warm-model
/// fallback, greedy 0-bit-diff parity, and seeded sampling).
private final class SyntheticV41OpenAISource: DeepSeekV41WeightSource {
    final class SyntheticEngramIndices: DeepSeekV41EngramIndexSource {
        private let columns: Int
        private let tableRows: Int
        private var lastToken: Int = 2

        init(columns: Int, tableRows: Int) {
            self.columns = columns
            self.tableRows = tableRows
        }

        func rows(forTokens tokenIDs: [Int]) throws -> [[[Int]]] {
            var out: [[[Int]]] = []
            for tok in tokenIDs {
                let cols = (0..<columns).map { c in
                    abs((tok &* 31 &+ lastToken &* 17 &+ c &* 13)) % tableRows
                }
                out.append([cols])
                lastToken = tok
            }
            return out
        }
    }

    final class SyntheticEngramRows: DeepSeekV41EngramRowProvider {
        private let headDim: Int
        private let valuesTable: MLXArray
        private let scalesTable: MLXArray

        init(rows: Int, headDim: Int) {
            self.headDim = headDim
            let palette: [UInt8] = [0x30, 0x38, 0xB0, 0xB8]
            let rawVals = (0..<(rows * headDim)).map { palette[$0 % palette.count] }
            let rawScales = [UInt8](repeating: 127, count: rows * max(1, headDim / 32))
            self.valuesTable = MLXArray(rawVals, [rows, headDim])
            self.scalesTable = MLXArray(rawScales, [rows, max(1, headDim / 32)])
            MLX.eval(valuesTable, scalesTable)
        }

        func rows(_ indices: [Int]) throws -> (values: MLXArray, scales: MLXArray) {
            let idx = MLXArray(indices.map(Int32.init))
            return (valuesTable[idx], scalesTable[idx])
        }
    }

    final class SyntheticExperts: DeepSeekV41RoutedExpertSource {
        private let w1: MXFP4Weights
        private let w2: MXFP4Weights
        private let w3: MXFP4Weights

        init(hidden: Int, inter: Int, experts: Int) throws {
            func make(_ rows: Int, _ cols: Int, seed: Int) throws -> MXFP4Weights {
                let raw = MLXArray(
                    (0..<(experts * rows * cols)).map { i in
                        Float(((i * 13 + seed * 7) % 17) - 8) * 0.02
                    }, [experts, rows, cols]
                ).asType(.bfloat16)
                let (packed, scales, _) = MLX.quantized(raw, groupSize: 32, bits: 4, mode: .mxfp4)
                MLX.eval(packed, scales)
                return try MXFP4Weights(packed: packed, scales: scales)
            }
            self.w1 = try make(inter, hidden, seed: 1)
            self.w2 = try make(hidden, inter, seed: 2)
            self.w3 = try make(inter, hidden, seed: 3)
        }

        func stack(
            _ experts: [Int], projection: DeepSeekV41ExpertProjection
        ) throws -> MXFP4Weights {
            let source: MXFP4Weights
            switch projection {
            case .gate: source = w1
            case .down: source = w2
            case .up: source = w3
            }
            let idx = MLXArray(experts.map(Int32.init))
            if experts.count == 1 {
                let p = source.packed[experts[0]]
                let s = source.scales[experts[0]]
                return try MXFP4Weights(packed: p, scales: s)
            }
            return try MXFP4Weights(packed: source.packed[idx], scales: source.scales[idx])
        }

        func prefetch(_ experts: [Int]) throws {}
    }

    let config: DeepSeekV41Config
    private let embeddings: MLXArray
    private let finalNorm: MLXArray
    private let headWeight: MLXArray
    private let blocks: [DeepSeekV41BlockWeights]
    var blockCheck: (() throws -> Void)?

    static func makeTinyConfig() throws -> DeepSeekV41Config {
        let inferenceJSON = """
        {
          "vocab_size": 64,
          "dim": 64,
          "moe_inter_dim": 64,
          "n_layers": 3,
          "n_mtp_layers": 0,
          "dspark_block_size": 5,
          "dspark_noise_token_id": 63,
          "dspark_target_layer_ids": [],
          "dspark_markov_rank": 32,
          "dspark_n_routed_experts": 4,
          "dspark_n_activated_experts": 2,
          "n_heads": 2,
          "n_routed_experts": 4,
          "n_shared_experts": 1,
          "n_activated_experts": 2,
          "score_func": "sqrtsoftplus",
          "route_scale": 1.0,
          "swiglu_limit": 10.0,
          "q_lora_rank": 32,
          "head_dim": 32,
          "rope_head_dim": 16,
          "norm_eps": 1e-6,
          "o_groups": 1,
          "o_lora_rank": 32,
          "window_size": 8,
          "kv_source_layers": [1, 2],
          "index_source_layers": [1, 2],
          "original_seq_len": 128,
          "rope_theta": 10000,
          "rope_factor": 1,
          "beta_fast": 32,
          "beta_slow": 1,
          "index_n_heads": 2,
          "index_head_dim": 32,
          "index_topk": 4,
          "candidate_source_layer": 2,
          "candidate_topk_blocks": 4,
          "candidate_block_size": 4,
          "hc_mult": 4,
          "hc_sinkhorn_iters": 4,
          "hc_eps": 1e-6,
          "engram_layer_ids": [1],
          "engram_vocab_size": 1024,
          "engram_num_embeddings": [64],
          "engram_max_ngram_size": 2,
          "engram_pad_id": 2,
          "engram_compressed_vocab_size": 32,
          "dtype": "fp8",
          "expert_dtype": "fp4",
          "compress_rope_theta": 10000,
          "compress_ratios": [0, 2, 1],
          "vision_n_layers": 1,
          "vision_dim": 32,
          "vision_n_heads": 2,
          "vision_inter_dim": 64,
          "vision_patch_size": 14,
          "vision_downsample_ratio": 2,
          "vision_max_n_token": 64,
          "vision_min_pixels": 196,
          "vision_max_wh_ratio": null,
          "image_token_id": 62,
          "engram_n_heads": 2,
          "engram_head_dim": 32,
          "vision_rope_theta": 10000
        }
        """
        let hfJSON = """
        {
          "architectures": ["DeepseekV41ForCausalLM"],
          "model_type": "deepseek_v41",
          "dtype": "bfloat16",
          "transformers_version": "5.6.0",
          "bos_token_id": 0,
          "eos_token_id": 1,
          "pad_token_id": 2,
          "image_token_id": 62,
          "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4"
          },
          "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": 64,
            "hidden_size": 64,
            "moe_intermediate_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "qk_rope_head_dim": 16,
            "q_lora_rank": 32,
            "o_lora_rank": 32,
            "o_groups": 1,
            "hidden_act": "silu",
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-6,
            "attention_bias": false,
            "attention_dropout": 0.0,
            "initializer_range": 0.02,
            "use_cache": true,
            "tie_word_embeddings": false,
            "max_position_embeddings": 128,
            "rope_theta": 10000,
            "rope_scaling": {
              "rope_type": "yarn",
              "factor": 1,
              "beta_fast": 32,
              "beta_slow": 1,
              "original_max_position_embeddings": 128
            },
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "scoring_func": "sqrtsoftplus",
            "topk_method": "noaux_tc",
            "norm_topk_prob": true,
            "routed_scaling_factor": 1.0,
            "sliding_window": 8,
            "compress_ratios": [0, 2, 1],
            "compress_rope_theta": 10000,
            "kv_source_layer_ids": [1, 2],
            "index_source_layer_ids": [1, 2],
            "index_n_heads": 2,
            "index_head_dim": 32,
            "index_topk": 4,
            "candidate_source_layer_id": 2,
            "candidate_topk_blocks": 4,
            "candidate_block_size": 4,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 4,
            "hc_eps": 1e-6,
            "engram_layer_ids": [1],
            "engram_num_embeddings": [64],
            "engram_max_ngram_size": 2,
            "engram_vocab_size": 1024,
            "engram_n_heads": 2,
            "engram_head_dim": 32,
            "engram_pad_token_id": 2,
            "engram_compressed_vocab_size": 32,
            "num_nextn_predict_layers": 0,
            "dspark_block_size": 5,
            "dspark_noise_token_id": 63,
            "dspark_target_layer_ids": [],
            "dspark_markov_rank": 32,
            "dspark_n_routed_experts": 4,
            "dspark_num_experts_per_tok": 2
          },
          "vision_config": {
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": 1,
            "hidden_size": 32,
            "num_attention_heads": 2,
            "intermediate_size": 64,
            "patch_size": 14,
            "rope_theta": 10000,
            "downsample_ratio": 2,
            "max_image_tokens": 64,
            "min_pixels": 196,
            "max_wh_ratio": null
          }
        }
        """
        return try DeepSeekV41Config(
            inferenceJSON: Data(inferenceJSON.utf8),
            huggingFaceJSON: Data(hfJSON.utf8))
    }

    init(config: DeepSeekV41Config) throws {
        self.config = config
        let d = config.hiddenSize
        let v = config.vocabularySize

        func arr(_ shape: [Int], scale: Float = 0.03, seed: Int, dtype: DType = .bfloat16) -> MLXArray {
            let count = shape.reduce(1, *)
            let data = (0..<count).map { i -> Float in
                Float(((i * 31 + seed * 17) % 23) - 11) * scale
            }
            let a = MLXArray(data, shape).asType(dtype)
            MLX.eval(a)
            return a
        }

        func fp8(_ outDim: Int, _ inDim: Int, seed: Int) throws -> BlockFP8Weights {
            // Finite E4M3FN byte values in [-1.0, 1.0]: 0x38 (+1.0), 0x30 (+0.5), 0xB0 (-0.5), 0xB8 (-1.0)
            let palette: [UInt8] = [0x30, 0x38, 0xB0, 0xB8, 0x28, 0xA8]
            let packed = (0..<(outDim * inDim)).map { i in
                palette[(i * 7 + seed * 13) % palette.count]
            }
            let blockRows = 32
            let blockCols = 32
            let scaleCount = ((outDim + blockRows - 1) / blockRows)
                * ((inDim + blockCols - 1) / blockCols)
            let scales = [UInt8](repeating: 122, count: scaleCount)
            return try packed.withUnsafeBytes { packedRaw in
                try scales.withUnsafeBytes { scaleRaw in
                    try BlockFP8Weights(
                        packedBytes: packedRaw,
                        compactScaleBytes: scaleRaw,
                        outFeatures: outDim,
                        inFeatures: inDim,
                        scaleBlockRows: blockRows,
                        scaleBlockColumns: blockCols)
                }
            }
        }

        self.embeddings = arr([v, d], scale: 0.05, seed: 101)
        self.finalNorm = MLXArray.ones([d], dtype: .float32)
        self.headWeight = arr([v, d], scale: 0.05, seed: 202, dtype: .float32)

        var built: [DeepSeekV41BlockWeights] = []
        let m = config.hyperConnectionMultiplicity
        for block in 0..<config.numberOfLayers {
            let mode = try config.attentionMode(block: block)
            let ratio = try config.compressionRatio(block: block)

            let hyper = DeepSeekV41DenseBlock.HyperWeights(
                attentionFunction: arr([m * (m + 2), m * d], scale: 0.01, seed: block * 10 + 1, dtype: .float32),
                attentionBase: arr([m * (m + 2)], scale: 0.01, seed: block * 10 + 2, dtype: .float32),
                attentionScale: MLXArray([Float](repeating: 0.1, count: 3), [3]),
                feedForwardFunction: arr([m * (m + 2), m * d], scale: 0.01, seed: block * 10 + 3, dtype: .float32),
                feedForwardBase: arr([m * (m + 2)], scale: 0.01, seed: block * 10 + 4, dtype: .float32),
                feedForwardScale: MLXArray([Float](repeating: 0.1, count: 3), [3]),
                attentionNorm: MLXArray.ones([d], dtype: .float32),
                feedForwardNorm: MLXArray.ones([d], dtype: .float32))

            let nHeads = config.numberOfAttentionHeads
            let hd = config.attentionHeadDimension
            let qRank = config.queryLowRank
            let oRank = config.outputLowRank
            let idxHeads = config.indexHeadCount
            let idxDim = config.indexHeadDimension

            let hasCompKV = (mode == .full)
            let hasCompGate = (mode == .full && ratio > 1)
            let hasIdx = (mode == .full || mode == .reindex)

            let attention = DeepSeekV41AttentionWeights(
                sink: MLXArray.zeros([nHeads], dtype: .float32),
                queryDown: try fp8(qRank, d, seed: block * 20 + 1),
                queryNorm: MLXArray.ones([qRank], dtype: .float32),
                queryUp: try fp8(nHeads * hd, qRank, seed: block * 20 + 2),
                keyValue: try fp8(hd, d, seed: block * 20 + 3),
                keyValueNorm: MLXArray.ones([hd], dtype: .float32),
                outputDown: arr([config.outputGroups * oRank, nHeads * hd / config.outputGroups], scale: 0.02, seed: block * 20 + 4, dtype: .bfloat16),
                outputUp: try fp8(d, oRank, seed: block * 20 + 5),
                compressorKeyValue: hasCompKV ? arr([hd, d], scale: 0.02, seed: block * 20 + 6, dtype: .bfloat16) : nil,
                compressorGate: hasCompGate ? arr([hd, d], scale: 0.02, seed: block * 20 + 7, dtype: .bfloat16) : nil,
                compressorNorm: hasCompKV ? MLXArray.ones([hd], dtype: .float32) : nil,
                indexerKey: hasIdx ? arr([idxDim, hd], scale: 0.02, seed: block * 20 + 8, dtype: .bfloat16) : nil,
                indexerKeyNorm: hasIdx ? MLXArray.ones([idxDim], dtype: .float32) : nil,
                indexerQueryUp: hasIdx ? try fp8(idxHeads * idxDim, qRank, seed: block * 20 + 9) : nil,
                indexerWeights: hasIdx ? arr([idxHeads, d], scale: 0.02, seed: block * 20 + 10, dtype: .float32) : nil)

            let engram: DeepSeekV41BlockWeights.Engram?
            if config.hasEngram(block: block) {
                let columns = (config.engramMaximumNGramSize - 1) * config.engramHeadCount
                let rowDim = columns * config.engramHeadDimension
                engram = DeepSeekV41BlockWeights.Engram(
                    keyValue: try fp8(d * (m + 1), rowDim, seed: block * 40 + 1),
                    queryWeight: MLXArray.ones([m, d], dtype: .float32),
                    keyWeight: MLXArray.ones([m, d], dtype: .float32),
                    rowProvider: SyntheticEngramRows(rows: 64, headDim: config.engramHeadDimension))
            } else {
                engram = nil
            }

            let blockWeights = DeepSeekV41BlockWeights(
                hyper: hyper,
                attention: attention,
                gateWeight: arr([config.routedExpertCount, d], scale: 0.05, seed: block * 30 + 1, dtype: .float32),
                gateBias: MLXArray.zeros([config.routedExpertCount], dtype: .float32),
                sharedGate: try fp8(config.expertIntermediateSize, d, seed: block * 30 + 2),
                sharedDown: try fp8(d, config.expertIntermediateSize, seed: block * 30 + 3),
                sharedUp: try fp8(config.expertIntermediateSize, d, seed: block * 30 + 4),
                experts: try SyntheticExperts(
                    hidden: d, inter: config.expertIntermediateSize, experts: config.routedExpertCount),
                engram: engram)
            built.append(blockWeights)
        }
        self.blocks = built
    }

    func embeddingRows(_ tokens: [Int]) throws -> MLXArray {
        embeddings[MLXArray(tokens.map(Int32.init))]
    }

    func finalNormWeight() throws -> MLXArray { finalNorm }

    func logits(normalized: MLXArray) throws -> MLXArray {
        MLX.matmul(normalized.asType(.float32), headWeight.transposed())
    }

    func withBlock<R>(_ index: Int, _ body: (DeepSeekV41BlockWeights) throws -> R) throws -> R {
        try blockCheck?()
        return try body(blocks[index])
    }
}

final class OpenAIPrefixReuseAndCoordinatorTests: XCTestCase {
    private let stops = [1_023, 1_022]

    private static var scratch: URL?
    private static var qwenContainerURL: URL?

    override class func setUp() {
        super.setUp()
        do {
            let root = try Qwen4ModelFixture.makeScratch("openai-prefix-reuse")
            scratch = root
            qwenContainerURL = try Qwen4ModelFixture.unpack("a", into: root)
        } catch {
            XCTFail("the fixture did not unpack: \(error)")
        }
    }

    override class func tearDown() {
        ActiveHeldModelStore.releaseAll()
        Qwen4ModelFixture.removeScratch(scratch)
        scratch = nil
        qwenContainerURL = nil
        super.tearDown()
    }

    override func tearDown() {
        ActiveHeldModelStore.releaseAll()
        super.tearDown()
    }

    private func makeQwen4Model() throws -> Qwen4Model {
        var options = Qwen4ModelOptions()
        options.activationDType = .float32
        options.rowDequantization = .float32
        return try Qwen4Model(
            container: Qwen4Container(directory: try XCTUnwrap(Self.qwenContainerURL)),
            options: options)
    }

    // MARK: - Qwen4 Prefix Reuse + 1-Slot System Checkpoint

    func testQwen4StrictTokenIDPrefixContinuationMatchesContinuedConversationBitForBit() throws {
        let model = try makeQwen4Model()
        let reference = try Qwen4ModelFixture.reference("a")

        // Reference two-turn continued conversation.
        let conv = try Qwen4Conversation(model: model, passTokens: 4, stopTokenIDs: stops)
        let refTurn1 = try conv.respond(to: reference.prompt, maxNewTokens: 3)
        let userTurn2Suffix = [19, 204, 88, 12]
        let refTurn2 = try conv.respond(to: userTurn2Suffix, maxNewTokens: 3)

        // Stateless OpenAI executor turn 1.
        var session: Qwen4ChatSession? = nil
        var checkpoint: Qwen4SystemCheckpoint? = nil
        let out1 = try Qwen4OpenAITurnExecutor.execute(
            model: model,
            artifactKey: "fixture-a",
            kvQuantMode: .bf16,
            promptIDs: reference.prompt,
            plan: .fullPrefill(systemPrefixLength: nil),
            session: &session,
            systemCheckpoint: &checkpoint,
            maxSystemCheckpointBytes: nil,
            maxNewTokens: 3,
            passTokens: 4,
            stopTokenIDs: stops)
        XCTAssertEqual(out1.cachedTokens, 0)
        XCTAssertEqual(out1.generatedTokenIDs, refTurn1.generatedTokenIDs)

        // Stateless turn 2 sends the FULL prompt IDs up through userTurn2Suffix.
        let fullTurn2Prompt =
            try XCTUnwrap(session?.consumedTokenIDs)
            + refTurn2.fedTokenIDs
        let prior = Qwen4PrefixMatcher.PriorTurnSnapshot(
            consumedTokenIDs: try XCTUnwrap(session?.consumedTokenIDs),
            isUsable: true,
            requestMessages: [.user("hi")],
            assistantContent: "reply",
            assistantReasoning: nil,
            reasoningEffort: .off)
        let plan2 = try Qwen4PrefixMatcher.resolve(
            promptIDs: fullTurn2Prompt,
            messages: [.user("hi"), .assistant("reply"), .user("next")],
            reasoningEffort: .off,
            prior: prior,
            systemCheckpointTokenIDs: nil,
            systemPrefixTokenCount: nil,
            encodeContinuationSuffix: { _, _ in [] })

        guard case .exactTokenPrefix(let cached, let delta) = plan2 else {
            return XCTFail("Expected exactTokenPrefix, got \(plan2)")
        }
        XCTAssertEqual(cached, session?.consumedTokenIDs.count)
        XCTAssertEqual(delta, refTurn2.fedTokenIDs)

        let out2 = try Qwen4OpenAITurnExecutor.execute(
            model: model,
            artifactKey: "fixture-a",
            kvQuantMode: .bf16,
            promptIDs: fullTurn2Prompt,
            plan: plan2,
            session: &session,
            systemCheckpoint: &checkpoint,
            maxSystemCheckpointBytes: nil,
            maxNewTokens: 3,
            passTokens: 4,
            stopTokenIDs: stops)
        XCTAssertGreaterThan(out2.cachedTokens, 0)
        XCTAssertEqual(out2.cachedTokens, cached)
        XCTAssertEqual(out2.generatedTokenIDs, refTurn2.generatedTokenIDs)
    }

    func testQwen4CanonicalMessageContinuationHandlesAssistantWhitespaceNormalization() throws {
        let prior = Qwen4PrefixMatcher.PriorTurnSnapshot(
            consumedTokenIDs: [1, 2, 3, 4, 5],
            isUsable: true,
            requestMessages: [.system("Be helpful."), .user("Hello")],
            assistantContent: "Hi there!\n  ",
            assistantReasoning: "  thought  \n",
            reasoningEffort: .high)

        // Stateless request #2 has stripped whitespace -> raw token IDs diverge at index 4.
        let plan = try Qwen4PrefixMatcher.resolve(
            promptIDs: [1, 2, 3, 4, 99, 100, 101],
            messages: [
                .system("Be helpful."),
                .user("Hello"),
                .assistant("Hi there!", reasoning: "thought"),
                .user("Follow up"),
            ],
            reasoningEffort: .high,
            prior: prior,
            systemCheckpointTokenIDs: nil,
            systemPrefixTokenCount: nil,
            encodeContinuationSuffix: { remaining, _ in
                XCTAssertEqual(remaining, [.user("Follow up")])
                return [77, 78, 79]
            })
        XCTAssertEqual(
            plan,
            .canonicalMessageContinuation(cachedTokens: 5, continuationTokenIDs: [77, 78, 79]))
    }

    func testQwen4OneSlotSystemPromptCheckpointReusesAcrossUnrelatedConversations() throws {
        let model = try makeQwen4Model()
        let systemPrefix = [10, 20, 30, 40]
        let convAPrompt = systemPrefix + [101, 102, 103]
        let convBPrompt = systemPrefix + [201, 202, 203, 204]

        var session: Qwen4ChatSession? = nil
        var checkpoint: Qwen4SystemCheckpoint? = nil

        // 1. Conversation A with headroom allows 1-slot system checkpoint creation.
        let planA = try Qwen4PrefixMatcher.resolve(
            promptIDs: convAPrompt,
            messages: [.system("sys"), .user("A")],
            reasoningEffort: .off,
            prior: nil,
            systemCheckpointTokenIDs: nil,
            systemPrefixTokenCount: systemPrefix.count,
            encodeContinuationSuffix: { _, _ in [] },
            systemCheckpointMinimumTokens: 4)
        XCTAssertEqual(planA, .fullPrefill(systemPrefixLength: 4))

        let outA = try Qwen4OpenAITurnExecutor.execute(
            model: model,
            artifactKey: "fixture-a",
            kvQuantMode: .bf16,
            promptIDs: convAPrompt,
            plan: planA,
            session: &session,
            systemCheckpoint: &checkpoint,
            maxSystemCheckpointBytes: 128 << 20,
            maxNewTokens: 3,
            passTokens: 4,
            stopTokenIDs: stops)
        XCTAssertEqual(outA.cachedTokens, 0)
        XCTAssertTrue(outA.createdSystemCheckpoint)
        XCTAssertEqual(checkpoint?.tokenIDs, systemPrefix)
        let actualPrefixBytes = try XCTUnwrap(checkpoint?.residentBytes)
        XCTAssertGreaterThan(actualPrefixBytes, 0)

        // 2. Unrelated Conversation B sharing the same system prefix hits the 1-slot checkpoint!
        let priorA = Qwen4PrefixMatcher.PriorTurnSnapshot(
            consumedTokenIDs: try XCTUnwrap(session?.consumedTokenIDs),
            isUsable: true,
            requestMessages: [.system("sys"), .user("A")],
            assistantContent: "replyA",
            assistantReasoning: nil,
            reasoningEffort: .off)
        let planB = try Qwen4PrefixMatcher.resolve(
            promptIDs: convBPrompt,
            messages: [.system("sys"), .user("B")],
            reasoningEffort: .off,
            prior: priorA,
            systemCheckpointTokenIDs: checkpoint?.tokenIDs,
            systemPrefixTokenCount: systemPrefix.count,
            encodeContinuationSuffix: { _, _ in [] },
            systemCheckpointMinimumTokens: 4)
        XCTAssertEqual(
            planB,
            .systemCheckpoint(cachedTokens: 4, deltaTokenIDs: [201, 202, 203, 204]))

        let outB = try Qwen4OpenAITurnExecutor.execute(
            model: model,
            artifactKey: "fixture-a",
            kvQuantMode: .bf16,
            promptIDs: convBPrompt,
            plan: planB,
            session: &session,
            systemCheckpoint: &checkpoint,
            maxSystemCheckpointBytes: 128 << 20,
            maxNewTokens: 3,
            passTokens: 4,
            stopTokenIDs: stops)
        XCTAssertEqual(outB.cachedTokens, 4)

        // Compare against a fresh session that prefilled the same systemPrefix + user B!
        let referenceFresh = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
        try referenceFresh.prefillPrefix(model: model, tokenIDs: systemPrefix, passTokens: 4)
        let refB = try referenceFresh.respondDirect(
            model: model, deltaTokenIDs: [201, 202, 203, 204], maxNewTokens: 3, passTokens: 4)
        XCTAssertEqual(outB.generatedTokenIDs, refB.generatedTokenIDs)

        // 3. A5(a): When `maxSystemCheckpointBytes` is smaller than the actual materialized
        // prefix state's `residentBytes`, no checkpoint is retained (never exceeds budget).
        var tightSession: Qwen4ChatSession? = nil
        var tightCkpt: Qwen4SystemCheckpoint? = nil
        let outTight = try Qwen4OpenAITurnExecutor.execute(
            model: model,
            artifactKey: "fixture-a",
            kvQuantMode: .bf16,
            promptIDs: convAPrompt,
            plan: .fullPrefill(systemPrefixLength: 4),
            session: &tightSession,
            systemCheckpoint: &tightCkpt,
            maxSystemCheckpointBytes: actualPrefixBytes - 1,
            maxNewTokens: 2,
            passTokens: 4,
            stopTokenIDs: stops)
        XCTAssertFalse(outTight.createdSystemCheckpoint)
        XCTAssertNil(tightCkpt)

        // 4. A5(b): On `.fullPrefill` for an unrelated System Prompt B, any stale System Prompt A
        // checkpoint is cleared BEFORE prefill executes (zero coexistence).
        let staleCkpt = try XCTUnwrap(checkpoint)
        var clearedCkpt: Qwen4SystemCheckpoint? = staleCkpt
        var freshSession: Qwen4ChatSession? = session
        let outMiss = try Qwen4OpenAITurnExecutor.execute(
            model: model,
            artifactKey: "fixture-a",
            kvQuantMode: .bf16,
            promptIDs: [99, 98, 97, 96, 95],
            plan: .fullPrefill(systemPrefixLength: nil),
            session: &freshSession,
            systemCheckpoint: &clearedCkpt,
            maxSystemCheckpointBytes: nil,
            maxNewTokens: 2,
            passTokens: 4,
            stopTokenIDs: stops)
        XCTAssertFalse(outMiss.createdSystemCheckpoint)
        XCTAssertNil(clearedCkpt, "Stale system checkpoint must be cleared on fullPrefill miss")
    }

    // MARK: - DeepSeek V4.1 Held Session Prefix Reuse & Warm-Model Prefix-Miss Fallback

    func testDeepSeekV41HeldSessionStrictPrefixReuseWarmMissAndSeededSampling() throws {
        let config = try SyntheticV41OpenAISource.makeTinyConfig()
        let source = try SyntheticV41OpenAISource(config: config)
        let makeIndices: () -> any DeepSeekV41EngramIndexSource = {
            SyntheticV41OpenAISource.SyntheticEngramIndices(
                columns: (config.engramMaximumNGramSize - 1) * config.engramHeadCount,
                tableRows: 64)
        }
        let model = try DeepSeekV41Model(
            config: config, source: source, engramIndices: makeIndices,
            positionCount: config.maximumPositionCount, diagnostics: .validating)

        let held = DeepSeekV41HeldSession(
            artifactKey: "synthetic-v41",
            declaredBudgetBytes: 4 << 30,
            model: model,
            eosTokenIDs: [1])

        // Turn 1: full prefill from position 0.
        let prompt1 = [0, 5, 12, 18, 22]
        let turn1 = try held.runTurn(promptIDs: prompt1, maxNewTokens: 3, sampling: .greedy)
        XCTAssertEqual(turn1.cachedTokens, 0)
        XCTAssertFalse(turn1.reusedWarmModel)
        XCTAssertEqual(turn1.generatedTokenIDs.count, 3)

        // Verify 0-bit-diff greedy parity against direct DeepSeekV41Model.prefill + decode.
        let refModel = try DeepSeekV41Model(
            config: config, source: source, engramIndices: makeIndices,
            positionCount: config.maximumPositionCount, diagnostics: .validating)
        let refPre1 = try refModel.prefill(tokenIDs: prompt1, decodePositionLimit: 12)
        var refState = refPre1.state
        var refIDs1 = [refPre1.step.greedyTokenID]
        for _ in 1..<3 {
            let step = try refModel.decode(tokenID: refIDs1.last!, state: &refState)
            refIDs1.append(step.greedyTokenID)
        }
        XCTAssertEqual(turn1.generatedTokenIDs, refIDs1)

        // Turn 2: strict token-ID prefix continuation -> cachedTokens == state.tokenIDs.count > 0!
        let consumedAfterTurn1 = try XCTUnwrap(held.state?.tokenIDs)
        XCTAssertEqual(consumedAfterTurn1.count, prompt1.count + 2)
        let deltaTokens = [try XCTUnwrap(held.pendingTokenID), 30, 31, 32]
        let prompt2 = consumedAfterTurn1 + deltaTokens

        let turn2 = try held.runTurn(promptIDs: prompt2, maxNewTokens: 3, sampling: .greedy)
        XCTAssertEqual(turn2.cachedTokens, consumedAfterTurn1.count)
        XCTAssertGreaterThan(turn2.cachedTokens, 0)
        XCTAssertTrue(turn2.reusedWarmModel)
        if case .continued(let reused, let added) = turn2.sessionPath {
            XCTAssertEqual(reused, consumedAfterTurn1.count)
            XCTAssertEqual(added, deltaTokens.count)
        } else {
            XCTFail("Expected .continued session path, got \(turn2.sessionPath)")
        }

        // Verify bit-for-bit parity against direct DeepSeekV41Model.prefill(continuing:).
        let refCont = try refModel.prefill(
            tokenIDs: prompt2,
            firstBlockTokens: prompt1.count,
            continuing: refState,
            decodePositionLimit: prompt2.count + 2,
            laterTurns: .block,
            laterTurnBlocks: [consumedAfterTurn1.count..<prompt2.count])
        var refState2 = refCont.state
        var refIDs2 = [refCont.step.greedyTokenID]
        for _ in 1..<3 {
            let step = try refModel.decode(tokenID: refIDs2.last!, state: &refState2)
            refIDs2.append(step.greedyTokenID)
        }
        XCTAssertEqual(turn2.generatedTokenIDs, refIDs2)

        // Turn 3: unrelated prompt (prefix miss) -> releases old state, keeps warm model, prefills fresh!
        let prompt3 = [0, 41, 42, 43]
        let turn3 = try held.runTurn(promptIDs: prompt3, maxNewTokens: 3, sampling: .greedy)
        XCTAssertEqual(turn3.cachedTokens, 0)
        XCTAssertTrue(turn3.reusedWarmModel)

        let freshRef = try refModel.prefill(tokenIDs: prompt3, decodePositionLimit: 10)
        var freshState = freshRef.state
        var freshIDs = [freshRef.step.greedyTokenID]
        for _ in 1..<3 {
            let step = try refModel.decode(tokenID: freshIDs.last!, state: &freshState)
            freshIDs.append(step.greedyTokenID)
        }
        XCTAssertEqual(turn3.generatedTokenIDs, freshIDs)

        // Turn 4: deterministic seeded sampling on DeepSeekV41HeldSession.
        let sampling = SamplingParameters(temperature: 1.0, topP: 0.9, seed: 777)
        let sampled1 = try held.runTurn(promptIDs: [0, 9, 10], maxNewTokens: 4, sampling: sampling)
        let sampled2 = try held.runTurn(promptIDs: [0, 9, 10], maxNewTokens: 4, sampling: sampling)
        XCTAssertEqual(sampled1.generatedTokenIDs, sampled2.generatedTokenIDs)
    }

    // MARK: - ActiveHeldModelStore Single-Model Exclusivity

    func testActiveHeldModelStoreEnforcesSingleHeldModelAcrossOpenAIAndApp() throws {
        ActiveHeldModelStore.releaseAll()
        XCTAssertEqual(ActiveHeldModelStore.activeKind, .none)

        // 1. Hold Qwen4 OpenAI state.
        let qwenContainer = try Qwen4Container(directory: try XCTUnwrap(Self.qwenContainerURL))
        var qwenOpts = Qwen4ModelOptions()
        qwenOpts.activationDType = .float32
        qwenOpts.rowDequantization = .float32
        let qwenModel = try Qwen4Model(container: qwenContainer, options: qwenOpts)
        let qwenSession = try Qwen4ChatSession(model: qwenModel, stopTokenIDs: stops)
        let qwenHeld = Qwen4OpenAIHeldState(
            artifactKey: "qwen-key",
            declaredBudgetBytes: 8 << 30,
            kvQuantMode: .bf16,
            container: qwenContainer,
            model: qwenModel,
            rung: .floor,
            session: qwenSession,
            entryFootprintBytes: 0)
        ActiveHeldModelStore.holdQwen4OpenAI(qwenHeld)
        XCTAssertEqual(ActiveHeldModelStore.activeKind, .qwen4OpenAI)

        // 2. Switching to DeepSeek V4.1 OpenAI releases Qwen4 OpenAI first.
        let v41Config = try SyntheticV41OpenAISource.makeTinyConfig()
        let v41Source = try SyntheticV41OpenAISource(config: v41Config)
        let v41Model = try DeepSeekV41Model(
            config: v41Config, source: v41Source,
            engramIndices: {
                SyntheticV41OpenAISource.SyntheticEngramIndices(
                    columns: (v41Config.engramMaximumNGramSize - 1) * v41Config.engramHeadCount,
                    tableRows: 64)
            },
            positionCount: v41Config.maximumPositionCount, diagnostics: .validating)
        let v41Held = DeepSeekV41HeldSession(
            artifactKey: "v41-key",
            declaredBudgetBytes: 8 << 30,
            model: v41Model,
            eosTokenIDs: [1])
        ActiveHeldModelStore.holdDeepSeekV41OpenAI(v41Held)
        XCTAssertEqual(ActiveHeldModelStore.activeKind, .deepseekV41OpenAI)
        XCTAssertFalse(v41Held.isReleased)

        // 3. App chat taking/holding a conversation releases the OpenAI V4.1 model!
        let appHeld = Qwen4HeldConversations.Held(
            conversationID: "app-conv-1",
            artifactKey: "qwen-key",
            container: qwenContainer,
            model: qwenModel,
            rung: .floor,
            session: qwenSession,
            historyKey: "h1",
            entryFootprintBytes: 0)
        Qwen4HeldConversations.hold(appHeld)
        XCTAssertTrue(v41Held.isReleased, "App chat hold must release OpenAI held V4.1 model")
        XCTAssertEqual(ActiveHeldModelStore.activeKind, .qwen4App)

        // 4. releaseAll drops everything.
        ActiveHeldModelStore.releaseAll()
        XCTAssertEqual(ActiveHeldModelStore.activeKind, .none)
        XCTAssertNil(Qwen4HeldConversations.heldConversationID)

        // 5. A7: `Qwen4HeldConversations.releaseAll()` and `release(except:)` also evict OpenAI models.
        let v41Held2 = DeepSeekV41HeldSession(
            artifactKey: "v41-key-2",
            declaredBudgetBytes: 8 << 30,
            model: v41Model,
            eosTokenIDs: [1])
        ActiveHeldModelStore.holdDeepSeekV41OpenAI(v41Held2)
        XCTAssertEqual(ActiveHeldModelStore.activeKind, .deepseekV41OpenAI)
        Qwen4HeldConversations.release(except: "some-app-conv")
        XCTAssertTrue(v41Held2.isReleased)
        XCTAssertEqual(ActiveHeldModelStore.activeKind, .none)
    }

    // MARK: - Rework Round 1 Regression Tests (A1, A2, A3, A4, A6, A7)

    func testDeepSeekV41ArtifactCheckBoxRebindsPerTurnAndNeverPoisonsTurn2() throws {
        let config = try SyntheticV41OpenAISource.makeTinyConfig()
        let source = try SyntheticV41OpenAISource(config: config)
        let checkBox = DeepSeekV41HeldSession.TurnCheckBox()
        var blockCheckInvocations = 0
        source.blockCheck = {
            blockCheckInvocations += 1
            try checkBox.check()
        }
        let makeIndices: () -> any DeepSeekV41EngramIndexSource = {
            SyntheticV41OpenAISource.SyntheticEngramIndices(
                columns: (config.engramMaximumNGramSize - 1) * config.engramHeadCount,
                tableRows: 64)
        }
        let model = try DeepSeekV41Model(
            config: config, source: source, engramIndices: makeIndices,
            positionCount: config.maximumPositionCount, diagnostics: .validating)
        let held = DeepSeekV41HeldSession(
            artifactKey: "v41-checkbox",
            declaredBudgetBytes: 4 << 30,
            model: model,
            eosTokenIDs: [1],
            artifactCheckBox: checkBox)

        // Turn 1 cancels cleanly after token 0 (simulating stop-sequence or client cancel).
        let token1 = LocalAPICancellationToken()
        XCTAssertThrowsError(
            try held.runTurn(
                promptIDs: [0, 5, 6, 7],
                maxNewTokens: 4,
                cancellationCheck: {
                    if token1.isCancelled { throw CancellationError() }
                },
                onToken: { _, _ in token1.cancel() })
        ) { err in
            XCTAssertTrue(err is CancellationError)
        }
        XCTAssertTrue(token1.isCancelled)
        XCTAssertGreaterThan(blockCheckInvocations, 0)

        // Turn 2 uses a fresh uncancelled latch -> must succeed (Turn 1 cancel NEVER poisons Turn 2).
        let token2 = LocalAPICancellationToken()
        let turn2 = try held.runTurn(
            promptIDs: [0, 8, 9, 10],
            maxNewTokens: 2,
            cancellationCheck: {
                if token2.isCancelled { throw CancellationError() }
            })
        XCTAssertEqual(turn2.generatedTokenIDs.count, 2)

        // Turn 3 cancels inside block read via its own check -> must abort promptly!
        let countBeforeTurn3 = blockCheckInvocations
        let token3 = LocalAPICancellationToken()
        token3.cancel()
        XCTAssertThrowsError(
            try held.runTurn(
                promptIDs: [0, 11, 12, 13],
                maxNewTokens: 2,
                cancellationCheck: {
                    if token3.isCancelled { throw CancellationError() }
                })
        ) { err in
            XCTAssertTrue(err is CancellationError)
        }
        XCTAssertEqual(blockCheckInvocations, countBeforeTurn3, "Cancelled before block execution")
    }

    func testMapErrorUnwrapsQwen4ChatSessionStoppedAndMapsBudgetErrorsTo503() {
        let budgetErr = RunError.budgetExceeded(peakBytes: 20 << 30, declaredBytes: 12 << 30)
        let stopped = Qwen4ChatSession.Stopped(
            underlying: budgetErr, generatedTokenIDs: [1, 2], prefillCompleted: true)
        let mapped = OpenAIRunnerCoordinator.mapError(stopped)
        guard let apiErr = mapped as? OpenAIAPIError else {
            return XCTFail("Expected OpenAIAPIError, got \(mapped)")
        }
        XCTAssertEqual(apiErr.statusCode, 503)
        XCTAssertEqual(apiErr.code, "insufficient_memory_budget")

        let stoppedCancel = Qwen4ChatSession.Stopped(
            underlying: CancellationError(), generatedTokenIDs: [], prefillCompleted: false)
        XCTAssertTrue(OpenAIRunnerCoordinator.mapError(stoppedCancel) is CancellationError)

        // A2: V41BudgetBreachBox records peak and maps to 503 insufficient_memory_budget.
        let breach = OpenAIRunnerCoordinator.V41BudgetBreachBox()
        XCTAssertNil(breach.peakBytes)
        breach.record(peakBytes: 15 << 30)
        breach.record(peakBytes: 18 << 30)
        XCTAssertEqual(breach.peakBytes, 18 << 30)
        let v41Err = OpenAIRunnerCoordinator.mapError(
            RunError.budgetExceeded(peakBytes: breach.peakBytes!, declaredBytes: 12 << 30))
        XCTAssertEqual((v41Err as? OpenAIAPIError)?.statusCode, 503)
        XCTAssertEqual((v41Err as? OpenAIAPIError)?.code, "insufficient_memory_budget")
    }

    func testV41NativeChainLendingGateAndPlanPricingTerms() throws {
        // A6: Excessive native chain bytes are refused by `canLendV41NativeChain`.
        XCTAssertFalse(
            OpenAIRunnerCoordinator.canLendV41NativeChain(
                heldBytes: 8 << 30, denseReadAheadBytes: 0, pinning: false))
        XCTAssertTrue(
            OpenAIRunnerCoordinator.canLendV41NativeChain(
                heldBytes: 1 << 20, denseReadAheadBytes: 0, pinning: false))

        let config = try SyntheticV41OpenAISource.makeTinyConfig()
        let planFull = try DeepSeekV41ProductMemoryBudget.plan(
            declaredBudgetBytes: 16 << 30,
            config: config,
            promptTokenCount: 32,
            maximumNewTokens: 16,
            expertPoolBytes: 64 << 20,
            mlxCacheBytes: 64 << 20,
            expertTileStrideBytes: 1 << 20,
            firstBlockTokenCount: 32,
            laterBlockTokenCount: 0)
        let planContinued = try DeepSeekV41ProductMemoryBudget.plan(
            declaredBudgetBytes: 16 << 30,
            config: config,
            promptTokenCount: 32,
            maximumNewTokens: 16,
            expertPoolBytes: 64 << 20,
            mlxCacheBytes: 64 << 20,
            expertTileStrideBytes: 1 << 20,
            firstBlockTokenCount: 16,
            laterBlockTokenCount: 16)
        XCTAssertGreaterThan(planFull.requiredBudgetBytes, 0)
        XCTAssertGreaterThan(planContinued.requiredBudgetBytes, 0)
    }

    // MARK: - OpenAIRunnerCoordinator Contract & Budget Refusal

    func testCoordinatorModelListingThinkingModeAndRefusals() async throws {
        let containerURL = try XCTUnwrap(Self.qwenContainerURL)
        let source = try Qwen4AuthorityFixture.source(of: containerURL)
        let index = try Qwen4AuthorityFixture.identity(of: containerURL, source: source)
        let sealed = try Qwen4AuthorityFixture.sealedDigests(of: containerURL)
        let authority = try Qwen4AuthorityFixture.authority(
            for: containerURL, beneath: try XCTUnwrap(Self.scratch), index: index, sealed: sealed)

        let qwenEntry = OpenAIRegisteredModel(
            id: "qwen4-35b-a3b",
            modelID: .qwen4_35BA3B,
            artifact: ArtifactReference(root: containerURL, runtimeAuthority: authority),
            memoryBudgetBytes: 1024, // deliberately tiny to verify budget refusal
            qwen4DefaultReasoningEffort: .off,
            qwen4Source: source,
            qwen4Publication: Qwen4AuthorityFixture.publication(of: authority))
        let v41Entry = OpenAIRegisteredModel(
            id: "deepseek-v41-flash",
            modelID: .deepseekV41Flash,
            artifact: ArtifactReference(root: containerURL),
            memoryBudgetBytes: 8 << 30)

        let coordinator = OpenAIRunnerCoordinator(models: [qwenEntry, v41Entry])

        let listed = await coordinator.listModels()
        XCTAssertEqual(listed.map(\.id), ["qwen4-35b-a3b", "deepseek-v41-flash"])

        let reqOff = ValidatedChatCompletionRequest(
            model: "qwen4-35b-a3b", messages: [.init(role: .user, content: "hi")],
            reasoningEffort: .off)
        let reqHigh = ValidatedChatCompletionRequest(
            model: "qwen4-35b-a3b", messages: [.init(role: .user, content: "hi")],
            reasoningEffort: .high)
        let reqV41 = ValidatedChatCompletionRequest(
            model: "deepseek-v41-flash", messages: [.init(role: .user, content: "hi")],
            reasoningEffort: .high)
        let startsOff = await coordinator.startsInsideThinking(for: reqOff)
        let startsHigh = await coordinator.startsInsideThinking(for: reqHigh)
        let startsV41 = await coordinator.startsInsideThinking(for: reqV41)
        XCTAssertFalse(startsOff)
        XCTAssertTrue(startsHigh)
        XCTAssertFalse(startsV41)

        // Tool-call format routing per model family.
        let qwenFormat = await coordinator.toolCallFormat(for: reqOff)
        let v41Format = await coordinator.toolCallFormat(for: reqV41)
        XCTAssertEqual(qwenFormat, .qwenXML)
        XCTAssertEqual(v41Format, .deepSeekDSML)

        // Unknown model -> 404 model_not_found.
        do {
            _ = try await coordinator.executeChatCompletion(
                ValidatedChatCompletionRequest(
                    model: "missing-model", messages: [.init(role: .user, content: "hi")]),
                cancellation: LocalAPICancellationToken(),
                onAccepted: {},
                onTextDelta: { _ in })
            XCTFail("Expected 404 model_not_found")
        } catch let err as OpenAIAPIError {
            XCTAssertEqual(err.statusCode, 404)
            XCTAssertEqual(err.code, "model_not_found")
        }
    }

    func testDeepSeekV4StreamingDecoderCompletePrefixLengthUTF8Safety() {
        // 4-byte emoji 🚀 = [0xF0, 0x9F, 0x9A, 0x80]
        XCTAssertEqual(DeepSeekV4StreamingDecoder.completePrefixLength([0x41, 0xF0]), 1)
        XCTAssertEqual(DeepSeekV4StreamingDecoder.completePrefixLength([0x41, 0xF0, 0x9F]), 1)
        XCTAssertEqual(DeepSeekV4StreamingDecoder.completePrefixLength([0x41, 0xF0, 0x9F, 0x9A]), 1)
        XCTAssertEqual(
            DeepSeekV4StreamingDecoder.completePrefixLength([0x41, 0xF0, 0x9F, 0x9A, 0x80]), 5)
        // 3-byte CJK 中 = [0xE4, 0xB8, 0xAD]
        XCTAssertEqual(DeepSeekV4StreamingDecoder.completePrefixLength([0xE4, 0xB8]), 0)
        XCTAssertEqual(DeepSeekV4StreamingDecoder.completePrefixLength([0xE4, 0xB8, 0xAD]), 3)
    }

    // MARK: - Tool-Call Prompt Conversion, Effective Schemas & Prefix Matching

    func testOpenAIConversionAndEffectiveToolSchemasRespectToolChoiceNone() {
        let tool = OpenAIToolDefinition(
            function: OpenAIFunctionDefinition(
                name: "get_weather",
                description: "Weather",
                parameters: .object([
                    "type": .string("object"),
                    "properties": .object(["city": .object(["type": .string("string")])]),
                ])))
        let messages: [OpenAIChatMessage] = [
            .init(role: .developer, content: "System rule"),
            .init(role: .user, content: "Paris?"),
            .init(
                role: .assistant,
                content: "",
                toolCalls: [
                    OpenAIToolCall(
                        id: "call_1",
                        function: .init(name: "get_weather", arguments: #"{"city":"Paris"}"#))
                ]),
            .init(role: .tool, content: "21C", toolCallId: "call_1", name: "get_weather"),
        ]

        let reqOmittedChoice = ValidatedChatCompletionRequest(
            model: "qwen4-35b-a3b", messages: messages, tools: [tool], toolChoice: nil)
        let reqAuto = ValidatedChatCompletionRequest(
            model: "qwen4-35b-a3b", messages: messages, tools: [tool], toolChoice: .auto)
        let reqNone = ValidatedChatCompletionRequest(
            model: "qwen4-35b-a3b", messages: messages, tools: [tool],
            toolChoice: OpenAIToolChoice.none)
        XCTAssertTrue(reqOmittedChoice.allowsToolCalls)
        XCTAssertTrue(reqAuto.allowsToolCalls)
        XCTAssertFalse(reqNone.allowsToolCalls)

        // Qwen4 keeps the outer `{"type":"function","function":{...}}` wrapper.
        let qwenSchemas = OpenAIRunnerCoordinator.effectiveToolSchemas(for: reqOmittedChoice)
        XCTAssertEqual(qwenSchemas.count, 1)
        XCTAssertTrue(qwenSchemas[0].hasPrefix(#"{"type":"function","function":{"name":"get_weather""#), qwenSchemas[0])
        XCTAssertEqual(OpenAIRunnerCoordinator.effectiveToolSchemas(for: reqAuto), qwenSchemas)
        XCTAssertTrue(OpenAIRunnerCoordinator.effectiveToolSchemas(for: reqNone).isEmpty)

        // DeepSeek V4.1 unwraps `tool["function"]` to `{"name":...,"description":...,"parameters":...}`.
        let v41Schemas = OpenAIRunnerCoordinator.effectiveDeepSeekV41ToolSchemas(for: reqOmittedChoice)
        XCTAssertEqual(v41Schemas.count, 1)
        XCTAssertTrue(v41Schemas[0].hasPrefix(#"{"name":"get_weather","description":"Weather","parameters":{"#), v41Schemas[0])
        XCTAssertFalse(v41Schemas[0].contains(#""type":"function""#), v41Schemas[0])
        XCTAssertEqual(OpenAIRunnerCoordinator.effectiveDeepSeekV41ToolSchemas(for: reqAuto), v41Schemas)
        XCTAssertTrue(OpenAIRunnerCoordinator.effectiveDeepSeekV41ToolSchemas(for: reqNone).isEmpty)

        let qwen = Qwen4PrefixMatcher.convertMessages(messages)
        XCTAssertEqual(qwen.count, 4)
        XCTAssertEqual(qwen[0].role, .system)
        XCTAssertEqual(qwen[2].toolCalls?.first?.name, "get_weather")
        XCTAssertEqual(qwen[3].role, .tool)
        XCTAssertEqual(qwen[3].toolCallID, "call_1")

        let v41 = OpenAIRunnerCoordinator.convertDeepSeekV41Messages(messages)
        XCTAssertEqual(v41.count, 4)
        XCTAssertEqual(v41[0].role, .system)
        XCTAssertEqual(v41[2].toolCalls?.first?.name, "get_weather")
        XCTAssertEqual(v41[3].role, .tool)
        XCTAssertEqual(v41[3].toolCallID, "call_1")
    }

    func testQwen4PrefixMatcherCanonicalContinuationRespectsToolSchemasAndToolCalls() throws {
        let schemaA = #"{"type":"function","function":{"name":"a"}}"#
        let schemaB = #"{"type":"function","function":{"name":"b"}}"#
        let prior = Qwen4PrefixMatcher.PriorTurnSnapshot(
            consumedTokenIDs: [1, 2, 3, 4, 5],
            isUsable: true,
            requestMessages: [.user("run a")],
            toolSchemas: [schemaA],
            assistantContent: "",
            assistantReasoning: nil,
            assistantToolCalls: [Qwen4ToolCall(id: "server_generated_id", name: "a", arguments: #"{"x":1}"#)],
            reasoningEffort: .off)

        // Matching tool schemas & equivalent tool_calls (even with different call ID) hits canonical continuation.
        let matching = try Qwen4PrefixMatcher.resolve(
            promptIDs: [1, 2, 3, 99, 100, 101],
            messages: [
                .user("run a"),
                .assistant("", toolCalls: [Qwen4ToolCall(id: "client_id", name: "a", arguments: #"{ "x" : 1 }"#)]),
                .tool("done", toolCallID: "client_id"),
            ],
            reasoningEffort: .off,
            toolSchemas: [schemaA],
            prior: prior,
            systemCheckpointTokenIDs: nil,
            systemPrefixTokenCount: nil,
            encodeContinuationSuffix: { remaining, _ in
                XCTAssertEqual(remaining.count, 1)
                XCTAssertEqual(remaining[0].role, .tool)
                return [88, 89]
            })
        XCTAssertEqual(matching, .canonicalMessageContinuation(cachedTokens: 5, continuationTokenIDs: [88, 89]))

        // Changed tool schemas MUST NOT falsely hit canonical continuation.
        let changedSchemas = try Qwen4PrefixMatcher.resolve(
            promptIDs: [1, 2, 3, 99, 100, 101],
            messages: [
                .user("run a"),
                .assistant("", toolCalls: [Qwen4ToolCall(id: "client_id", name: "a", arguments: #"{"x":1}"#)]),
                .tool("done", toolCallID: "client_id"),
            ],
            reasoningEffort: .off,
            toolSchemas: [schemaB],
            prior: prior,
            systemCheckpointTokenIDs: nil,
            systemPrefixTokenCount: nil,
            encodeContinuationSuffix: { _, _ in [88, 89] })
        XCTAssertEqual(changedSchemas, .fullPrefill(systemPrefixLength: nil))
    }

    func testCoordinatorMTPHeadStaysLoadedAcrossAlternatingTemperatures() throws {
        XCTAssertTrue(
            OpenAIRunnerCoordinator.shouldDraftWithMTP(
                hasMTPExpertUnits: true, sampling: .greedy))
        XCTAssertTrue(
            OpenAIRunnerCoordinator.shouldDraftWithMTP(
                hasMTPExpertUnits: true,
                sampling: SamplingParameters(temperature: 0.6, topP: 0.9, seed: 7)))
        XCTAssertFalse(
            OpenAIRunnerCoordinator.shouldDraftWithMTP(
                hasMTPExpertUnits: false,
                sampling: SamplingParameters(temperature: 0.6, topP: 0.9, seed: 7)))

        let model = try makeQwen4Model()
        try Qwen4MTPFixture.install(on: model)
        XCTAssertNotNil(model.mtpHead)
        XCTAssertFalse(try OpenAIRunnerCoordinator.reconcileMTPHead(on: model, targetDepth: 3))
        XCTAssertNotNil(model.mtpHead)
        XCTAssertTrue(try OpenAIRunnerCoordinator.reconcileMTPHead(on: model, targetDepth: 0))
        XCTAssertNil(model.mtpHead)
    }

    // MARK: - End-to-End OpenAIRunnerCoordinator Disk Prefix Cache

    /// Deterministic prompt/token codec mapping messages into fixture `"a"`'s
    /// 1024-token vocabulary so `OpenAIRunnerCoordinator.executeChatCompletion`
    /// runs end-to-end (authority, `Qwen4DialLadder`, `Qwen4PrefixMatcher`,
    /// `Qwen4Model`, `LongPrefixDiskCache`) without requiring the 4.8 MB
    /// production `tiktoken.model`.
    private static func makeFixturePromptCodec() -> OpenAIRunnerCoordinator.Qwen4PromptCodec {
        func encodeText(_ text: String, salt: Int) -> [Int] {
            // Each whitespace-separated word maps deterministically into [16, 980).
            text.split(whereSeparator: \.isWhitespace).enumerated().map { idx, word in
                var hash = salt &+ idx &* 31
                for byte in word.utf8 {
                    hash = (hash &* 131 &+ Int(byte)) & 0x7FFF_FFFF
                }
                return 16 + (hash % 960)
            }
        }
        func parseAssistantTokens(_ text: String) -> [Int]? {
            var ids: [Int] = []
            var idx = text.startIndex
            while idx < text.endIndex {
                guard text[idx] == "<" else { return nil }
                let afterOpen = text.index(after: idx)
                guard let close = text[afterOpen...].firstIndex(of: ">"),
                    let id = Int(text[afterOpen..<close])
                else { return nil }
                ids.append(id)
                idx = text.index(after: close)
            }
            return ids.isEmpty ? nil : ids
        }
        func encodeMessages(_ messages: [Qwen4ChatMessage]) -> [Int] {
            var out: [Int] = []
            for msg in messages {
                if msg.role == .assistant, let parsed = parseAssistantTokens(msg.content) {
                    // Continue directly from the prior generation prompt `[7]` so a follow-up
                    // turn carrying the exact assistant reply produces a strict token-ID prefix.
                    out.append(7)
                    out.append(contentsOf: parsed)
                    continue
                }
                let roleTag: Int
                switch msg.role {
                case .system: roleTag = 2
                case .user: roleTag = 3
                case .assistant: roleTag = 4
                case .tool: roleTag = 5
                }
                out.append(roleTag)
                out.append(contentsOf: encodeText(msg.content, salt: roleTag * 97))
                out.append(6)
            }
            return out
        }
        return OpenAIRunnerCoordinator.Qwen4PromptCodec(
            stopTokenIDs: [1002, 1000],
            encodePrompt: { messages, _, _ in
                encodeMessages(messages) + [7]
            },
            leadingSystemPrefixTokenCount: { messages, _, _ in
                let leadingSystems = Array(messages.prefix { $0.role == .system })
                guard !leadingSystems.isEmpty else { return nil }
                return encodeMessages(leadingSystems).count
            },
            encodeContinuationSuffix: { remaining, _, _ in
                encodeMessages(remaining) + [7]
            },
            decodeTokens: { ids in
                ids.map { "<\($0)>" }.joined()
            })
    }

    private func makeFixtureRegisteredModel(
        policy: Qwen4MemoryPolicy,
        budgetBytes: UInt64 = 4 << 30,
        systemCheckpointMinimumTokens: Int = Qwen4PrefixMatcher.defaultSystemCheckpointMinimumTokens
    ) throws -> OpenAIRegisteredModel {
        let containerURL = try XCTUnwrap(Self.qwenContainerURL)
        let source = try Qwen4AuthorityFixture.source(of: containerURL)
        let index = try Qwen4AuthorityFixture.identity(of: containerURL, source: source)
        let sealed = try Qwen4AuthorityFixture.sealedDigests(of: containerURL)
        let authority = try Qwen4AuthorityFixture.authority(
            for: containerURL, beneath: try XCTUnwrap(Self.scratch), index: index, sealed: sealed)
        return OpenAIRegisteredModel(
            id: "qwen4-fixture",
            modelID: .qwen4_35BA3B,
            artifact: ArtifactReference(root: containerURL, runtimeAuthority: authority),
            memoryBudgetBytes: budgetBytes,
            defaultMaxTokens: 8,
            qwen4KVQuantMode: .bf16,
            qwen4DefaultReasoningEffort: .off,
            qwen4Source: source,
            qwen4Publication: Qwen4AuthorityFixture.publication(of: authority),
            qwen4Policy: policy,
            residencyCeilingBytes: nil,
            systemCheckpointMinimumTokens: systemCheckpointMinimumTokens)
    }

    private final class RecordedTurnObservations: @unchecked Sendable {
        private let lock = NSLock()
        private var items: [OpenAIRunnerCoordinator.Qwen4TurnPlanObservation] = []

        func append(_ item: OpenAIRunnerCoordinator.Qwen4TurnPlanObservation) {
            lock.withLock { items.append(item) }
        }

        var all: [OpenAIRunnerCoordinator.Qwen4TurnPlanObservation] {
            lock.withLock { items }
        }
    }

    private final class DeltaAccumulator: @unchecked Sendable {
        private let lock = NSLock()
        private var buffer = ""
        private var acceptedCount = 0
        private var deltaCount = 0

        func accept() {
            lock.withLock { acceptedCount += 1 }
        }

        @discardableResult
        func append(_ piece: String) -> Int {
            lock.withLock {
                buffer.append(piece)
                deltaCount += 1
                return deltaCount
            }
        }

        var text: String { lock.withLock { buffer } }
        var accepted: Int { lock.withLock { acceptedCount } }
    }

    func testCoordinatorSinglePassDiskPrefixCacheSaveColdRestoreAndCrossTurnHit() async throws {
        let cacheDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-e2e-disk-cache-\(UUID().uuidString)", isDirectory: true)
        let refCacheDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-e2e-disk-cache-ref-\(UUID().uuidString)", isDirectory: true)
        defer {
            try? FileManager.default.removeItem(at: cacheDir)
            try? FileManager.default.removeItem(at: refCacheDir)
        }

        // Default-style policy (`statedPassTokens == nil`) with generous budget so
        // `ladder.mtpChoice` picks single-pass prefill (`plan.passLimit == .block`).
        var policy = Qwen4MemoryPolicy(
            name: "fixture-e2e-single-pass",
            transientExecutionBytes: 1,
            mlxCacheBytes: 64 << 20,
            maximumPositions: nil,
            statedPassTokens: nil,
            rollbackWindow: 0)
        policy.nativeDecode = false
        let entry = try makeFixtureRegisteredModel(policy: policy, budgetBytes: 4 << 30)
        let codec = Self.makeFixturePromptCodec()

        // 266 words -> 268 system prefix tokens (> 256 default alignment & threshold).
        let longSystem = (0..<266).map { "sysword\($0)" }.joined(separator: " ")
        let shortUser = (0..<20).map { "shortu\($0)" }.joined(separator: " ")
        let longUser = (0..<68).map { "longu\($0)" }.joined(separator: " ")

        let reqTurn1 = ValidatedChatCompletionRequest(
            model: entry.id,
            messages: [
                .init(role: .system, content: longSystem),
                .init(role: .user, content: shortUser),
            ],
            maxTokens: 4,
            temperature: 0.0,
            topP: 1.0)
        let reqTurn2LongerUser = ValidatedChatCompletionRequest(
            model: entry.id,
            messages: [
                .init(role: .system, content: longSystem),
                .init(role: .user, content: longUser),
            ],
            maxTokens: 7,
            temperature: 0.0,
            topP: 1.0)

        // 1. Cold Turn 1 (single-pass prefill `plan.passLimit == .block`):
        // MUST write one 256-aligned `.q4prefix` entry despite `plan.passTokens == promptIDs.count`.
        let obs1 = RecordedTurnObservations()
        let out1Acc = DeltaAccumulator()
        let coordinator1 = OpenAIRunnerCoordinator(
            models: [entry],
            prefixDiskCacheDirectory: cacheDir,
            qwen4PromptCodec: codec,
            onQwen4TurnPlanned: { obs1.append($0) })
        let res1 = try await coordinator1.executeChatCompletion(
            reqTurn1,
            cancellation: LocalAPICancellationToken(),
            onAccepted: { out1Acc.accept() },
            onTextDelta: { out1Acc.append($0) })

        XCTAssertEqual(out1Acc.accepted, 1)
        XCTAssertEqual(res1.cachedTokens, 0)
        XCTAssertEqual(res1.completionTokens, 4)
        let plan1 = try XCTUnwrap(obs1.all.first)
        XCTAssertEqual(plan1.planPassLimit, .block, "Turn 1 must exercise single-pass prefill")
        XCTAssertEqual(plan1.planPassTokens, plan1.promptTokenCount)
        XCTAssertEqual(plan1.blockTokens, plan1.promptTokenCount)
        XCTAssertEqual(plan1.diskCacheChunkWidth, LongPrefixDiskCache.defaultChunkAlignment)
        XCTAssertEqual(plan1.initialPrefixPlan, .fullPrefill(systemPrefixLength: 268))
        XCTAssertEqual(coordinator1.prefixDiskCache?.entryCount, 1)
        let writtenFiles = try FileManager.default.contentsOfDirectory(
            at: cacheDir, includingPropertiesForKeys: nil
        ).filter { $0.pathExtension == "q4prefix" }
        XCTAssertEqual(writtenFiles.count, 1)

        // 2. Cold restart #1 (empty RAM, fresh coordinator): same request MUST hit
        // `.diskPrefixCache` BEFORE `ladder.mtpChoice`, price `blockTokens == delta.count`,
        // skip the 256-token cached prefix, and emit bit-identical tokens!
        ActiveHeldModelStore.releaseAll()
        let obs2 = RecordedTurnObservations()
        let out2Acc = DeltaAccumulator()
        let coordinator2 = OpenAIRunnerCoordinator(
            models: [entry],
            prefixDiskCacheDirectory: cacheDir,
            qwen4PromptCodec: codec,
            onQwen4TurnPlanned: { obs2.append($0) })
        let res2 = try await coordinator2.executeChatCompletion(
            reqTurn1,
            cancellation: LocalAPICancellationToken(),
            onAccepted: { out2Acc.accept() },
            onTextDelta: { out2Acc.append($0) })

        let plan2 = try XCTUnwrap(obs2.all.first)
        let expectedDelta1Count = plan1.promptTokenCount - 256
        guard case .diskPrefixCache(let cached2, let delta2) = plan2.initialPrefixPlan else {
            return XCTFail("Expected .diskPrefixCache before ladder, got \(plan2.initialPrefixPlan)")
        }
        XCTAssertEqual(cached2, 256)
        XCTAssertEqual(delta2.count, expectedDelta1Count)
        XCTAssertEqual(
            plan2.blockTokens, expectedDelta1Count,
            "ladder.mtpChoice must be priced on post-hit delta.count, not full prompt length")
        XCTAssertEqual(res2.cachedTokens, 256)
        XCTAssertEqual(out2Acc.text, out1Acc.text, "Cold disk restore must match Turn 1 token-for-token")

        // 3. Cold restart #2 with DIFFERENT user suffix length AND DIFFERENT `max_tokens`:
        // MUST still hit the same 256-aligned `.q4prefix` entry and match a fresh cold run!
        ActiveHeldModelStore.releaseAll()
        let obs3 = RecordedTurnObservations()
        let out3Acc = DeltaAccumulator()
        let coordinator3 = OpenAIRunnerCoordinator(
            models: [entry],
            prefixDiskCacheDirectory: cacheDir,
            qwen4PromptCodec: codec,
            onQwen4TurnPlanned: { obs3.append($0) })
        let res3 = try await coordinator3.executeChatCompletion(
            reqTurn2LongerUser,
            cancellation: LocalAPICancellationToken(),
            onAccepted: { out3Acc.accept() },
            onTextDelta: { out3Acc.append($0) })

        let plan3 = try XCTUnwrap(obs3.all.first)
        let expectedDelta3Count = plan3.promptTokenCount - 256
        XCTAssertGreaterThan(plan3.promptTokenCount, plan1.promptTokenCount)
        guard case .diskPrefixCache(let cached3, let delta3) = plan3.initialPrefixPlan else {
            return XCTFail("Expected .diskPrefixCache across varying user length/max_tokens, got \(plan3.initialPrefixPlan)")
        }
        XCTAssertEqual(cached3, 256)
        XCTAssertEqual(delta3.count, expectedDelta3Count)
        XCTAssertEqual(plan3.blockTokens, expectedDelta3Count)
        XCTAssertEqual(res3.cachedTokens, 256)
        XCTAssertEqual(res3.completionTokens, 7)

        // Fresh cold reference run (empty cache directory) of `reqTurn2LongerUser` matches bit-for-bit!
        ActiveHeldModelStore.releaseAll()
        let outRefAcc = DeltaAccumulator()
        let coordinatorRef = OpenAIRunnerCoordinator(
            models: [entry],
            prefixDiskCacheDirectory: refCacheDir,
            qwen4PromptCodec: codec,
            onQwen4TurnPlanned: nil)
        let resRef = try await coordinatorRef.executeChatCompletion(
            reqTurn2LongerUser,
            cancellation: LocalAPICancellationToken(),
            onAccepted: { outRefAcc.accept() },
            onTextDelta: { outRefAcc.append($0) })
        XCTAssertEqual(resRef.cachedTokens, 0)
        XCTAssertEqual(out3Acc.text, outRefAcc.text, "Varying suffix/max_tokens disk hit must match fresh run")

        // 4. Corrupt `.q4prefix` on disk: `validateSnapshot` detects and unlinks it BEFORE
        // `ladder.mtpChoice`, so Turn 4 plans `.fullPrefill(promptIDs.count)`, matches Turn 1
        // token-for-token, AND immediately re-populates a healthy `.q4prefix` entry that a
        // subsequent cold restart hits!
        ActiveHeldModelStore.releaseAll()
        let snapFile = try XCTUnwrap(writtenFiles.first)
        try Data(repeating: 0xEE, count: 40).write(to: snapFile)
        let obs4 = RecordedTurnObservations()
        let outCorruptAcc = DeltaAccumulator()
        let coordinator4 = OpenAIRunnerCoordinator(
            models: [entry],
            prefixDiskCacheDirectory: cacheDir,
            qwen4PromptCodec: codec,
            onQwen4TurnPlanned: { obs4.append($0) })
        let res4 = try await coordinator4.executeChatCompletion(
            reqTurn1,
            cancellation: LocalAPICancellationToken(),
            onAccepted: { outCorruptAcc.accept() },
            onTextDelta: { outCorruptAcc.append($0) })
        let plan4 = try XCTUnwrap(obs4.all.first)
        XCTAssertEqual(plan4.initialPrefixPlan, .fullPrefill(systemPrefixLength: 268))
        XCTAssertEqual(plan4.blockTokens, plan1.promptTokenCount)
        XCTAssertEqual(plan4.planPassTokens, plan1.promptTokenCount)
        XCTAssertEqual(res4.cachedTokens, 0)
        XCTAssertEqual(res4.completionTokens, 4)
        XCTAssertEqual(
            outCorruptAcc.text, out1Acc.text,
            "Corrupt disk fallback must prefill with full-block alignment and match Turn 1")
        XCTAssertEqual(
            coordinator4.prefixDiskCache?.entryCount, 1,
            "Corrupt disk fallback must self-heal AND re-populate a valid .q4prefix entry")

        // Subsequent cold restart hits the freshly re-populated `.q4prefix` entry!
        ActiveHeldModelStore.releaseAll()
        let outHealedAcc = DeltaAccumulator()
        let coordinator5 = OpenAIRunnerCoordinator(
            models: [entry],
            prefixDiskCacheDirectory: cacheDir,
            qwen4PromptCodec: codec,
            onQwen4TurnPlanned: nil)
        let res5 = try await coordinator5.executeChatCompletion(
            reqTurn1,
            cancellation: LocalAPICancellationToken(),
            onAccepted: { outHealedAcc.accept() },
            onTextDelta: { outHealedAcc.append($0) })
        XCTAssertEqual(res5.cachedTokens, 256)
        XCTAssertEqual(outHealedAcc.text, out1Acc.text)
    }

    func testCoordinatorStatedPassAlignmentHitsAcrossVaryingSuffixAndMaxTokens() async throws {
        let cacheDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-e2e-stated-pass-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: cacheDir) }

        // Policy with explicit `statedPassTokens = 64` -> `diskCacheChunkWidth == 64`.
        var policy = Qwen4MemoryPolicy(
            name: "fixture-e2e-stated-64",
            transientExecutionBytes: 1,
            mlxCacheBytes: 64 << 20,
            maximumPositions: nil,
            statedPassTokens: 64,
            rollbackWindow: 0)
        policy.nativeDecode = false
        let entry = try makeFixtureRegisteredModel(
            policy: policy,
            budgetBytes: 4 << 30,
            systemCheckpointMinimumTokens: 64)
        let codec = Self.makeFixturePromptCodec()

        // 138 words -> 140 system prefix tokens -> aligns to 128 on 64-token grid.
        let system140 = (0..<138).map { "stsys\($0)" }.joined(separator: " ")
        let userA = (0..<18).map { "usera\($0)" }.joined(separator: " ")
        let userB = (0..<50).map { "userb\($0)" }.joined(separator: " ")

        let reqA = ValidatedChatCompletionRequest(
            model: entry.id,
            messages: [.init(role: .system, content: system140), .init(role: .user, content: userA)],
            maxTokens: 3,
            temperature: 0.0,
            topP: 1.0)
        let reqB = ValidatedChatCompletionRequest(
            model: entry.id,
            messages: [.init(role: .system, content: system140), .init(role: .user, content: userB)],
            maxTokens: 6,
            temperature: 0.0,
            topP: 1.0)

        let obsA = RecordedTurnObservations()
        let coordinatorA = OpenAIRunnerCoordinator(
            models: [entry],
            prefixDiskCacheDirectory: cacheDir,
            prefixDiskCacheMinimumTokens: 64,
            qwen4PromptCodec: codec,
            onQwen4TurnPlanned: { obsA.append($0) })
        let resA = try await coordinatorA.executeChatCompletion(
            reqA, cancellation: LocalAPICancellationToken(), onAccepted: {}, onTextDelta: { _ in })
        XCTAssertEqual(resA.cachedTokens, 0)
        let planA = try XCTUnwrap(obsA.all.first)
        XCTAssertEqual(planA.diskCacheChunkWidth, 64)
        XCTAssertEqual(planA.planPassLimit, .stated)
        XCTAssertEqual(coordinatorA.prefixDiskCache?.entryCount, 1)

        // Cold restart with different user length & `max_tokens`: hits 128-token prefix!
        ActiveHeldModelStore.releaseAll()
        let obsB = RecordedTurnObservations()
        let outB = DeltaAccumulator()
        let coordinatorB = OpenAIRunnerCoordinator(
            models: [entry],
            prefixDiskCacheDirectory: cacheDir,
            prefixDiskCacheMinimumTokens: 64,
            qwen4PromptCodec: codec,
            onQwen4TurnPlanned: { obsB.append($0) })
        let resB = try await coordinatorB.executeChatCompletion(
            reqB, cancellation: LocalAPICancellationToken(), onAccepted: {}, onTextDelta: { outB.append($0) })
        let planB = try XCTUnwrap(obsB.all.first)
        XCTAssertEqual(planB.diskCacheChunkWidth, 64)
        XCTAssertEqual(planB.blockTokens, planB.promptTokenCount - 128)
        XCTAssertEqual(resB.cachedTokens, 128)
        XCTAssertEqual(resB.completionTokens, 6)
        XCTAssertFalse(outB.text.isEmpty)
    }

    func testCoordinatorBudgetChunkedPrefillDiskCacheHitsAcrossPassTokenDrift() async throws {
        let cacheDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-e2e-budget-chunked-\(UUID().uuidString)", isDirectory: true)
        let refCacheDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-e2e-budget-chunked-ref-\(UUID().uuidString)", isDirectory: true)
        defer {
            try? FileManager.default.removeItem(at: cacheDir)
            try? FileManager.default.removeItem(at: refCacheDir)
        }

        var policy = Qwen4MemoryPolicy(
            name: "fixture-e2e-budget-chunked",
            transientExecutionBytes: 1,
            mlxCacheBytes: 64 << 20,
            maximumPositions: nil,
            statedPassTokens: nil,
            rollbackWindow: 0)
        policy.nativeDecode = false

        let container = try Qwen4Container(directory: try XCTUnwrap(Self.qwenContainerURL))
        let census = try Qwen4ByteCensus(container: container, mapsCleanFiles: true)
        let codec = Self.makeFixturePromptCodec()

        // 266 system words -> 268 system prefix tokens; Turn 1 has 400 prompt tokens,
        // Turn 2 has 460 prompt tokens + larger max_tokens so a full-prompt bisection
        // yields distinct `plan.passTokens` (`plan.passLimit == .budget`).
        let longSystem = (0..<266).map { "bcsys\($0)" }.joined(separator: " ")
        let user1 = (0..<129).map { "bcu1_\($0)" }.joined(separator: " ")
        let user2 = (0..<189).map { "bcu2_\($0)" }.joined(separator: " ")

        let req1 = ValidatedChatCompletionRequest(
            model: "qwen4-fixture",
            messages: [.init(role: .system, content: longSystem), .init(role: .user, content: user1)],
            maxTokens: 4,
            temperature: 0.0,
            topP: 1.0)
        let req2 = ValidatedChatCompletionRequest(
            model: "qwen4-fixture",
            messages: [.init(role: .system, content: longSystem), .init(role: .user, content: user2)],
            maxTokens: 64,
            temperature: 0.0,
            topP: 1.0)

        let prompt1Len = try codec.encodePrompt(
            Qwen4PrefixMatcher.convertMessages(req1.messages), .off, []).count
        let prompt2Len = try codec.encodePrompt(
            Qwen4PrefixMatcher.convertMessages(req2.messages), .off, []).count
        let positions1 = prompt1Len + 4 - 1
        let positions2 = prompt2Len + 64 - 1

        // Choose a budget at `.everything` rung that fits a ~300-token pass (>= 256)
        // but NOT the full 400-token block, forcing `plan.passLimit == .budget`!
        let planAt300 = Qwen4MemoryPlan.priced(
            rung: .everything, census: census, config: container.config,
            policy: policy.withContext(positions1), passTokens: 300,
            expertPoolSlots: nil, mtp: false, blockTokens: prompt1Len, passLimit: .budget)
        let planAtFull = Qwen4MemoryPlan.priced(
            rung: .everything, census: census, config: container.config,
            policy: policy.withContext(positions1), passTokens: prompt1Len,
            expertPoolSlots: nil, mtp: false, blockTokens: prompt1Len, passLimit: .block)
        XCTAssertLessThan(planAt300.requiredBytes, planAtFull.requiredBytes)
        let tightBudget = planAt300.requiredBytes

        // Confirm that without disk cache, Turn 1 and Turn 2 would bisect to different
        // `passTokens` under `tightBudget`.
        let ladder = Qwen4DialLadder(census: census, config: container.config, policy: policy)
        let rawPlan1 = try XCTUnwrap(
            ladder.choice(budgetBytes: tightBudget, positions: positions1, blockTokens: prompt1Len))
        let rawPlan2 = try XCTUnwrap(
            ladder.choice(budgetBytes: tightBudget, positions: positions2, blockTokens: prompt2Len))
        XCTAssertEqual(rawPlan1.passLimit, .budget)
        XCTAssertGreaterThanOrEqual(rawPlan1.passTokens, LongPrefixDiskCache.defaultChunkAlignment)
        XCTAssertLessThan(rawPlan1.passTokens, prompt1Len)
        XCTAssertNotEqual(
            rawPlan1.passTokens, rawPlan2.passTokens,
            "Without fixed alignment, varying suffix/max_tokens drifts passTokens")

        let entry = try makeFixtureRegisteredModel(policy: policy, budgetBytes: tightBudget)

        // 1. Cold Turn 1 under `.budget` bisection saves at fixed 256-token alignment.
        let obs1 = RecordedTurnObservations()
        let coordinator1 = OpenAIRunnerCoordinator(
            models: [entry],
            prefixDiskCacheDirectory: cacheDir,
            qwen4PromptCodec: codec,
            onQwen4TurnPlanned: { obs1.append($0) })
        let res1 = try await coordinator1.executeChatCompletion(
            req1, cancellation: LocalAPICancellationToken(), onAccepted: {}, onTextDelta: { _ in })
        XCTAssertEqual(res1.cachedTokens, 0)
        let plan1 = try XCTUnwrap(obs1.all.first)
        XCTAssertEqual(plan1.planPassLimit, .budget)
        XCTAssertEqual(plan1.diskCacheChunkWidth, LongPrefixDiskCache.defaultChunkAlignment)
        XCTAssertEqual(coordinator1.prefixDiskCache?.entryCount, 1)

        // 2. Cold restart Turn 2 (longer suffix + much larger max_tokens): hits 256-token
        // disk entry BEFORE `ladder.mtpChoice` and matches a fresh cold run token-for-token!
        ActiveHeldModelStore.releaseAll()
        let obs2 = RecordedTurnObservations()
        let out2 = DeltaAccumulator()
        let coordinator2 = OpenAIRunnerCoordinator(
            models: [entry],
            prefixDiskCacheDirectory: cacheDir,
            qwen4PromptCodec: codec,
            onQwen4TurnPlanned: { obs2.append($0) })
        let res2 = try await coordinator2.executeChatCompletion(
            req2,
            cancellation: LocalAPICancellationToken(),
            onAccepted: {},
            onTextDelta: { out2.append($0) })
        let plan2 = try XCTUnwrap(obs2.all.first)
        guard case .diskPrefixCache(let cached2, let delta2) = plan2.initialPrefixPlan else {
            return XCTFail("Expected .diskPrefixCache under budget-chunked drift, got \(plan2.initialPrefixPlan)")
        }
        XCTAssertEqual(cached2, 256)
        XCTAssertEqual(plan2.blockTokens, delta2.count)
        XCTAssertEqual(res2.cachedTokens, 256)

        ActiveHeldModelStore.releaseAll()
        let outRef = DeltaAccumulator()
        let coordinatorRef = OpenAIRunnerCoordinator(
            models: [entry],
            prefixDiskCacheDirectory: refCacheDir,
            qwen4PromptCodec: codec,
            onQwen4TurnPlanned: nil)
        let resRef = try await coordinatorRef.executeChatCompletion(
            req2,
            cancellation: LocalAPICancellationToken(),
            onAccepted: {},
            onTextDelta: { outRef.append($0) })
        XCTAssertEqual(resRef.cachedTokens, 0)
        XCTAssertEqual(out2.text, outRef.text, "Budget-chunked cold restore must match fresh run")
    }

    func testCoordinatorRungSwitchDowngradeReplansExpandedBlockTokensForDiskFallback() async throws {
        let cacheDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-e2e-rung-switch-\(UUID().uuidString)", isDirectory: true)
        let refCacheDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-e2e-rung-switch-ref-\(UUID().uuidString)", isDirectory: true)
        defer {
            try? FileManager.default.removeItem(at: cacheDir)
            try? FileManager.default.removeItem(at: refCacheDir)
        }

        var policy = Qwen4MemoryPolicy(
            name: "fixture-e2e-rung-switch",
            transientExecutionBytes: 1,
            mlxCacheBytes: 64 << 20,
            maximumPositions: nil,
            statedPassTokens: nil,
            rollbackWindow: 0)
        policy.nativeDecode = false

        let container = try Qwen4Container(directory: try XCTUnwrap(Self.qwenContainerURL))
        let census = try Qwen4ByteCensus(container: container, mapsCleanFiles: true)
        let ladder = Qwen4DialLadder(census: census, config: container.config, policy: policy)
        let codec = Self.makeFixturePromptCodec()

        // Turn 1: 268 system tokens + 178 user tokens -> 447 prompt tokens, maxTokens = 4.
        let longSystem = (0..<266).map { "rssys\($0)" }.joined(separator: " ")
        let user1 = (0..<176).map { "rsu1_\($0)" }.joined(separator: " ")
        let shortFollowUp = (0..<7).map { "rsu2_\($0)" }.joined(separator: " ")

        let req1 = ValidatedChatCompletionRequest(
            model: "qwen4-fixture",
            messages: [
                .init(role: .system, content: longSystem),
                .init(role: .user, content: user1),
            ],
            maxTokens: 4,
            temperature: 0.0,
            topP: 1.0)
        let prompt1Len = try codec.encodePrompt(
            Qwen4PrefixMatcher.convertMessages(req1.messages), .off, []).count
        let positions1 = prompt1Len + 4 - 1

        // Turn 2: exact follow-up (`delta == 11` tokens) with `maxTokens` pushing context
        // to `maximumPositionCount` so `.everything` exceeds budget and switches to a lower rung!
        let turn2PromptLen = prompt1Len + 4 + 9 + 1 // assistant(4) + user2(9) + gen(1)
        let largeMaxTokens = container.config.maximumPositionCount - turn2PromptLen + 1
        let positions2 = turn2PromptLen + largeMaxTokens - 1
        XCTAssertEqual(positions2, container.config.maximumPositionCount)

        // Pick a budget strictly between `.everything`'s minimum-pass price at `positions1`
        // (`passTokens == 16`) and `.everything`'s 11-token-pass price at `positions2`,
        // forcing Turn 1 onto `.everything` and Turn 2 (`delta == 11`) onto a lower rung
        // while the lower rung has ample room to re-plan the expanded `.diskPrefixCache` delta!
        let everythingAtTurn1MinPass = ladder.plan(
            .everything, positions: positions1, budgetBytes: 0, blockTokens: prompt1Len)
        let everythingAtTurn2Delta11 = Qwen4MemoryPlan.priced(
            rung: .everything, census: census, config: container.config,
            policy: policy.withContext(positions2), passTokens: 11,
            expertPoolSlots: nil, mtp: false, blockTokens: 11, passLimit: .block)
        XCTAssertLessThan(
            everythingAtTurn1MinPass.requiredBytes, everythingAtTurn2Delta11.requiredBytes,
            "Growing context positions must push .everything above Turn 1's minimum-pass requiredBytes")

        let switchBudget =
            everythingAtTurn1MinPass.requiredBytes
            + (everythingAtTurn2Delta11.requiredBytes - everythingAtTurn1MinPass.requiredBytes) / 2
        XCTAssertLessThan(switchBudget, everythingAtTurn2Delta11.requiredBytes)

        let expectedTurn1Plan = try XCTUnwrap(
            ladder.choice(budgetBytes: switchBudget, positions: positions1, blockTokens: prompt1Len))
        let expectedTurn2InitialPlan = try XCTUnwrap(
            ladder.choice(budgetBytes: switchBudget, positions: positions2, blockTokens: 11))
        XCTAssertEqual(expectedTurn1Plan.rung, .everything)
        XCTAssertNotEqual(
            expectedTurn2InitialPlan.rung, expectedTurn1Plan.rung,
            "Turn 2 must switch rungs when positions grow")
        XCTAssertEqual(expectedTurn2InitialPlan.passTokens, 11)

        // 0. Pre-populate the 256-token `.q4prefix` on disk with a generous budget, then cold-restart.
        let warmupEntry = try makeFixtureRegisteredModel(policy: policy, budgetBytes: 4 << 30)
        let warmupCoordinator = OpenAIRunnerCoordinator(
            models: [warmupEntry],
            prefixDiskCacheDirectory: cacheDir,
            qwen4PromptCodec: codec,
            onQwen4TurnPlanned: nil)
        _ = try await warmupCoordinator.executeChatCompletion(
            req1, cancellation: LocalAPICancellationToken(), onAccepted: {}, onTextDelta: { _ in })
        XCTAssertEqual(warmupCoordinator.prefixDiskCache?.entryCount, 1)
        ActiveHeldModelStore.releaseAll()

        let entry = try makeFixtureRegisteredModel(policy: policy, budgetBytes: switchBudget)

        // 1. Run Turn 1 warm on `coordinator` at `switchBudget`: holds `.everything` in RAM.
        let obs = RecordedTurnObservations()
        let out1 = DeltaAccumulator()
        let coordinator = OpenAIRunnerCoordinator(
            models: [entry],
            prefixDiskCacheDirectory: cacheDir,
            qwen4PromptCodec: codec,
            onQwen4TurnPlanned: { obs.append($0) })
        let res1 = try await coordinator.executeChatCompletion(
            req1,
            cancellation: LocalAPICancellationToken(),
            onAccepted: {},
            onTextDelta: { out1.append($0) })
        XCTAssertEqual(res1.cachedTokens, 256)
        XCTAssertEqual(res1.completionTokens, 4)
        XCTAssertEqual(coordinator.prefixDiskCache?.entryCount, 1)

        // 2. Run Turn 2 on the SAME warm `coordinator` (do NOT release `ActiveHeldModelStore`!).
        // Initial match is `.exactTokenPrefix(..., delta.count == 11)`, rung switch drops held model
        // and downgrades to `.diskPrefixCache(256, delta: ~205)`, and A2 re-plans `ladder.mtpChoice`
        // for the expanded `blockTokens` (~205) so `plan.passTokens` is NOT clamped to 11!
        let req2 = ValidatedChatCompletionRequest(
            model: entry.id,
            messages: [
                .init(role: .system, content: longSystem),
                .init(role: .user, content: user1),
                .init(role: .assistant, content: out1.text),
                .init(role: .user, content: shortFollowUp),
            ],
            maxTokens: largeMaxTokens,
            temperature: 0.0,
            topP: 1.0)
        let cancelAfter4 = LocalAPICancellationToken()
        let out2 = DeltaAccumulator()
        let res2 = try await coordinator.executeChatCompletion(
            req2,
            cancellation: cancelAfter4,
            onAccepted: {},
            onTextDelta: { piece in
                if out2.append(piece) >= 4 {
                    cancelAfter4.cancel()
                }
            })

        XCTAssertEqual(obs.all.count, 2)
        let plan2 = obs.all[1]
        guard case .exactTokenPrefix(_, let initialDelta) = plan2.initialPrefixPlan else {
            return XCTFail("Expected initial .exactTokenPrefix, got \(plan2.initialPrefixPlan)")
        }
        XCTAssertEqual(initialDelta.count, 11)
        guard case .diskPrefixCache(let cached2, let finalDelta) = plan2.finalPrefixPlan else {
            return XCTFail("Expected rung-switch downgrade to .diskPrefixCache, got \(plan2.finalPrefixPlan)")
        }
        XCTAssertEqual(cached2, 256)
        XCTAssertGreaterThan(finalDelta.count, 11)
        XCTAssertEqual(
            plan2.blockTokens, finalDelta.count,
            "Rung-switch downgrade must re-plan ladder.mtpChoice on expanded delta.count")
        XCTAssertGreaterThan(
            plan2.planPassTokens, 11,
            "plan.passTokens must NOT stay clamped to initial 11-token delta after rung switch")
        XCTAssertEqual(res2.cachedTokens, 256)

        // 3. Verify exact token parity against a fresh cold run of `req2`!
        ActiveHeldModelStore.releaseAll()
        let cancelRef = LocalAPICancellationToken()
        let outRef = DeltaAccumulator()
        let coordinatorRef = OpenAIRunnerCoordinator(
            models: [entry],
            prefixDiskCacheDirectory: refCacheDir,
            qwen4PromptCodec: codec,
            onQwen4TurnPlanned: nil)
        _ = try await coordinatorRef.executeChatCompletion(
            req2,
            cancellation: cancelRef,
            onAccepted: {},
            onTextDelta: { piece in
                if outRef.append(piece) >= 4 {
                    cancelRef.cancel()
                }
            })
        XCTAssertEqual(
            out2.text, outRef.text,
            "Rung-switch disk fallback with re-planned passTokens must match cold run token-for-token")
    }
}

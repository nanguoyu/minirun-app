import Foundation
import MLXBridge

/// Named failures at the Qwen4-35B-A3B architecture boundary (ADR 0026).
public enum Qwen4Error: Error, CustomStringConvertible, Equatable {
    case configuration(String)
    case unsupportedArchitecture(String)
    case quantization(String)
    case operatorInput(String)
    case ngram(String)
    /// A container, its manifest or a file in it that the runner cannot use.
    case artifact(String)

    public var description: String {
        switch self {
        case .configuration(let detail):
            return "invalid Qwen4 configuration: \(detail)"
        case .unsupportedArchitecture(let detail):
            return "unsupported Qwen4 architecture: \(detail)"
        case .quantization(let detail):
            return "unsupported Qwen4 quantisation: \(detail)"
        case .operatorInput(let detail):
            return "invalid Qwen4 operator input: \(detail)"
        case .ngram(let detail):
            return "invalid Qwen4 n-gram input: \(detail)"
        case .artifact(let detail):
            return "unusable Qwen4 container: \(detail)"
        }
    }
}

/// What a decoder layer's token mixer is.
///
/// The configuration names them `linear_attention` and `full_attention`;
/// transformers renames every `full_attention` of this model to
/// `indexed_attention` (`configuration_qwen4_moe.py`, `__post_init__`),
/// because every one of those layers carries a QSA indexer. Both spellings of
/// the second kind are accepted; anything else is refused by name.
public enum Qwen4LayerKind: String, Sendable, Equatable, CaseIterable {
    /// Gated DeltaNet (design section 3.4).
    case gatedDeltaNet = "linear_attention"
    /// Qwen Sparse Attention with its indexer (design section 3.5).
    case sparseAttention = "full_attention"

    public init(configurationName name: String) throws {
        switch name {
        case "linear_attention": self = .gatedDeltaNet
        case "full_attention", "indexed_attention": self = .sparseAttention
        default:
            throw Qwen4Error.unsupportedArchitecture(
                "layer type '\(name)' is neither linear_attention nor full_attention")
        }
    }
}

/// Which publisher's tensor names an artifact uses (design section 1.2).
///
/// Decided from the quantisation table's own keys, every one of which must
/// belong to the one layout: a table that mixes the two is refused. Container
/// `format_version: 3` (`quantization.mode == "gguf"`) uses upstream GGUF
/// tensor names (`blk.N.*`, `token_embd.weight`, `output.weight`).
public enum Qwen4ModuleLayout: String, Sendable, Equatable {
    /// A: `language_model.model.layers.N`, head `language_model.lm_head`, MTP
    /// under `mtp.`.
    case mlxVLM = "mlx-vlm"
    /// B: `model.layers.N`, head `lm_head`, no MTP.
    case mlxLM = "mlx-lm"
    /// C (format v3): raw GGUF superblock container (`blk.N.*`, `output.weight`).
    case gguf = "gguf"

    /// Prefix of the decoder layers, the embedding and the final mixer.
    public var textPrefix: String {
        switch self {
        case .mlxVLM: return "language_model.model."
        case .mlxLM: return "model."
        case .gguf: return ""
        }
    }

    /// Module path of the output head.
    public var headModule: String {
        switch self {
        case .mlxVLM: return "language_model.lm_head"
        case .mlxLM: return "lm_head"
        case .gguf: return "output.weight"
        }
    }

    /// Prefix of the MTP head's modules. Only A carries any.
    public static let mtpPrefix = "mtp."
}

/// Top-level `quantization` metadata of a `format_version: 3` (`mode == "gguf"`)
/// Qwen4 GSQ-RCO configuration. Per-tensor GGML types live in `manifest.json`.
public struct Qwen4GGUFQuantization: Sendable, Equatable, Hashable {
    public let sourceArchitecture: String
    public let fileType: Int?

    public init(sourceArchitecture: String, fileType: Int? = nil) {
        self.sourceArchitecture = sourceArchitecture
        self.fileType = fileType
    }
}

/// One tensor's MLX affine quantisation.
public struct Qwen4Quantization: Sendable, Equatable, Hashable, CustomStringConvertible {
    public let bits: Int
    public let groupSize: Int

    /// Validate against the widths and groups MLX's affine kernels take
    /// (``AffineWeights/supportedBits``, ``AffineWeights/supportedGroupSizes``).
    public init(bits: Int, groupSize: Int) throws {
        guard AffineWeights.supportedBits.contains(bits) else {
            throw Qwen4Error.quantization(
                "\(bits)-bit affine has no MLX kernel; the kernels take "
                    + AffineWeights.supportedBits.map(String.init).joined(separator: ", "))
        }
        guard AffineWeights.supportedGroupSizes.contains(groupSize) else {
            throw Qwen4Error.quantization(
                "affine group size \(groupSize) has no MLX kernel; the kernels take "
                    + AffineWeights.supportedGroupSizes.map(String.init).joined(separator: ", "))
        }
        self.bits = bits
        self.groupSize = groupSize
    }

    /// Internal sentinel used only by ``Qwen4QuantizationMap`` when
    /// `mode == .gguf` (per-tensor GGML quantization lives in `manifest.json`).
    fileprivate init(ggufSentinel: ()) {
        self.bits = 0
        self.groupSize = 0
    }

    /// Packed `uint32` words of one row of `inFeatures` values.
    public func packedWords(inFeatures: Int) -> Int { inFeatures * bits / 32 }

    public var description: String {
        bits == 0 && groupSize == 0 ? "gguf" : "\(bits)-bit g\(groupSize)"
    }
}

/// The configuration's per-module quantisation: a default and overrides for
/// MLX affine artifacts (`mode == .affine`), or GGUF superblock metadata for
/// `format_version: 3` containers (`mode == .gguf`, where per-tensor GGML types
/// live in `manifest.json`).
///
/// Keys are module paths (`language_model.model.layers.7.self_attn.q_proj`),
/// without the `.weight` / `.scales` / `.biases` part. A module the table
/// does not name takes the default. The table says nothing about whether a
/// module is quantised at all (the router `mlp.gate`, the norms, `A_log`,
/// `dt_bias` and the convolutions are BF16): a caller asks only for modules
/// that carry scales.
public struct Qwen4QuantizationMap: Sendable, Equatable {
    public enum Mode: String, Sendable, Equatable {
        case affine = "affine"
        case gguf = "gguf"
    }

    public let mode: Mode
    public let defaultQuantization: Qwen4Quantization
    public let overrides: [String: Qwen4Quantization]
    public let layout: Qwen4ModuleLayout
    public let gguf: Qwen4GGUFQuantization?

    public init(
        defaultQuantization: Qwen4Quantization,
        overrides: [String: Qwen4Quantization],
        layout: Qwen4ModuleLayout
    ) {
        self.mode = .affine
        self.defaultQuantization = defaultQuantization
        self.overrides = overrides
        self.layout = layout
        self.gguf = nil
    }

    public init(gguf: Qwen4GGUFQuantization) {
        self.mode = .gguf
        self.defaultQuantization = Qwen4Quantization(ggufSentinel: ())
        self.overrides = [:]
        self.layout = .gguf
        self.gguf = gguf
    }

    public var isGGUF: Bool { mode == .gguf }

    /// Whether the table names any module of the MTP head (`mtp.`). A's
    /// does; B's configuration declares an MTP layer but its table, like its
    /// weights, has none.
    public var declaresMTPModules: Bool {
        overrides.keys.contains { $0.hasPrefix(Qwen4ModuleLayout.mtpPrefix) }
    }

    public func quantization(forModule module: String) -> Qwen4Quantization {
        overrides[module] ?? defaultQuantization
    }

    /// Every distinct quantisation the table uses, the default included.
    public var distinctQuantizations: Set<Qwen4Quantization> {
        mode == .gguf ? [] : Set(overrides.values).union([defaultQuantization])
    }
}

/// One decoder layer of the plan.
public struct Qwen4LayerSpec: Sendable, Equatable {
    /// 0 ..< 40 for the main stack; 0 for the MTP layer.
    public let index: Int
    public let kind: Qwen4LayerKind
    /// Whether the PLE layer runs before this layer's attention residual.
    public let hasPLE: Bool
    public let isMTP: Bool
    /// Upstream GGUF `blk.<N>.` block index (`index` for trunk layers,
    /// `numberOfLayers + index` for MTP layers).
    public let ggufBlockIndex: Int

    public init(
        index: Int,
        kind: Qwen4LayerKind,
        hasPLE: Bool,
        isMTP: Bool,
        ggufBlockIndex: Int? = nil
    ) {
        self.index = index
        self.kind = kind
        self.hasPLE = hasPLE
        self.isMTP = isMTP
        self.ggufBlockIndex = ggufBlockIndex ?? index
    }

    /// The module path prefix of this layer's tensors, with the trailing dot.
    public func modulePrefix(_ layout: Qwen4ModuleLayout) -> String {
        switch layout {
        case .gguf:
            return "blk.\(ggufBlockIndex)."
        case .mlxVLM, .mlxLM:
            return isMTP
                ? "\(Qwen4ModuleLayout.mtpPrefix)layers.\(index)."
                : "\(layout.textPrefix)layers.\(index)."
        }
    }
}

/// The order of work of one forward pass (design section 2).
public struct Qwen4LayerPlan: Sendable, Equatable {
    public let layers: [Qwen4LayerSpec]
    /// The MTP layers, empty when the artifact carries none.
    public let mtpLayers: [Qwen4LayerSpec]

    public var gatedDeltaNetLayerCount: Int { layers.filter { $0.kind == .gatedDeltaNet }.count }
    public var sparseAttentionLayerCount: Int { layers.filter { $0.kind == .sparseAttention }.count }
    /// The index of the layer the PLE layer runs before.
    public var pleLayerIndex: Int? { layers.first { $0.hasPLE }?.index }
}

/// The Qwen4-35B-A3B architecture, decoded from a published `config.json`.
///
/// Both sources (ADR 0026) publish the Transformers `qwen4_moe` document with
/// an MLX `quantization` table beside its `quantization_config` copy. This
/// decoder reads every field the operators need, refuses every value it
/// cannot execute by name, and validates the quantisation table against the
/// widths MLX's affine kernels take. What differs between the two artifacts
/// and is not in this document (the norm-weight convention, a merged inject)
/// is manifest data, not decided here (ADR 0026 decision 1).
///
/// ## Values that are not in the document
///
/// `norm_topk_prob` and `seed` are absent from both configurations, so they
/// take the Transformers defaults, `true` and `1234`
/// (`configuration_qwen4_moe.py` at `3a6f3b3f`, `Qwen4MoeTextConfig`).
public struct Qwen4Config: Sendable, Equatable {
    // MARK: Identity

    public let modelType: String
    public let architecture: String
    public let textModelType: String

    // MARK: Trunk

    public let hiddenSize: Int
    public let vocabularySize: Int
    public let numberOfLayers: Int
    public let layerKinds: [Qwen4LayerKind]
    public let fullAttentionInterval: Int
    public let rmsNormEpsilon: Float
    public let maximumPositionCount: Int

    // MARK: Hyper-connections (design section 3.3)

    public let hyperConnectionCount: Int
    public let hyperConnectionLowRank: Int

    // MARK: Gated DeltaNet (design section 3.4)

    public let linearKeyHeadCount: Int
    public let linearValueHeadCount: Int
    public let linearKeyHeadDimension: Int
    public let linearValueHeadDimension: Int
    public let linearConvolutionKernel: Int
    public let outputGateType: String
    public let recurrentStateDType: String

    // MARK: Qwen Sparse Attention (design section 3.5)

    public let attentionHeadCount: Int
    public let keyValueHeadCount: Int
    public let attentionHeadDimension: Int
    public let partialRotaryFactor: Double
    public let ropeTheta: Double
    public let mropeSection: [Int]
    public let indexerHeadCount: Int
    public let indexerKeyValueHeadCount: Int
    public let indexerHeadDimension: Int
    public let indexerCompressRatio: Int
    public let indexerBudget: Int

    // MARK: Mixture of experts (design section 3.6)

    public let routedExpertCount: Int
    public let expertsPerToken: Int
    public let expertIntermediateSize: Int
    public let sharedExpertIntermediateSize: Int
    public let normalizedTopK: Bool

    // MARK: PLE and n-gram hashing (design section 3.7)

    /// `ple_layer_ids` as published: counted from 1 (`hf-modeling:1531`).
    public let pleLayerIDs: [Int]
    public let pleEmbedDimension: Int
    public let pleConvolutionKernel: Int
    public let ngramSize: Int
    public let headsPerNGram: Int
    public let ngramVocabularySizeBase: Int
    public let ngramVocabularyDivisor: Int
    public let splitNGramParts: Int
    public let ngramSeed: Int

    // MARK: MTP (design section 3.9)

    public let mtpLayerCount: Int
    public let mtpLayerKinds: [Qwen4LayerKind]
    public let mtpUsesDedicatedEmbeddings: Bool

    // MARK: Tokens

    /// The text configuration's EOS: the n-gram rule's EOS (`hf-modeling:803`).
    public let eosTokenID: Int
    public let bosTokenID: Int
    /// The top-level `eos_token_id` list, which generation stops on.
    public let generationEOSTokenIDs: [Int]

    // MARK: Quantisation

    public let quantization: Qwen4QuantizationMap
    public var layout: Qwen4ModuleLayout { quantization.layout }
    public var isGGUF: Bool { quantization.isGGUF }
    public var ggufQuantization: Qwen4GGUFQuantization? { quantization.gguf }

    // MARK: Derived

    /// Width of the hyper-connection stream vector, `S * D`.
    public var streamWidth: Int { hyperConnectionCount * hiddenSize }
    /// Hash heads: bigram heads, then trigram heads.
    public var ngramHeadCount: Int { (ngramSize - 1) * headsPerNGram }
    /// Values of one n-gram row, `ple_embed_dim / heads`.
    public var ngramRowValues: Int { pleEmbedDimension / ngramHeadCount }
    /// The decoder layer the PLE layer runs before, counted from 0.
    public var pleLayerIndex: Int { pleLayerIDs[0] - 1 }
    /// Rotated dimensions of a QSA head, `head_dim * partial_rotary_factor`.
    public var rotaryDimension: Int { Int((Double(attentionHeadDimension) * partialRotaryFactor).rounded()) }

    public func layerKind(_ layer: Int) throws -> Qwen4LayerKind {
        guard layerKinds.indices.contains(layer) else {
            throw Qwen4Error.configuration("layer \(layer) is outside 0..<\(numberOfLayers)")
        }
        return layerKinds[layer]
    }

    /// The plan, with the MTP layer when the quantisation table names MTP
    /// modules (or when `mtpLayerCount > 0` for a GGUF container). A container
    /// manifest's `mtp_units` is the authority when one is read;
    /// ``layerPlan(includingMTP:)`` takes that answer.
    public var layerPlan: Qwen4LayerPlan {
        layerPlan(includingMTP: isGGUF ? mtpLayerCount > 0 : quantization.declaresMTPModules)
    }

    public func layerPlan(includingMTP: Bool) -> Qwen4LayerPlan {
        let layers = layerKinds.enumerated().map { index, kind in
            Qwen4LayerSpec(
                index: index, kind: kind, hasPLE: index == pleLayerIndex, isMTP: false,
                ggufBlockIndex: index)
        }
        let mtp =
            includingMTP
            ? mtpLayerKinds.enumerated().map { index, kind in
                Qwen4LayerSpec(
                    index: index, kind: kind, hasPLE: false, isMTP: true,
                    ggufBlockIndex: numberOfLayers + index)
            } : []
        return Qwen4LayerPlan(layers: layers, mtpLayers: mtp)
    }

    /// The quantisation of one module of decoder layer `layer`, such as
    /// `self_attn.q_proj` or `mlp.switch_mlp.down_proj`.
    public func quantization(layer: Int, module: String) -> Qwen4Quantization {
        quantization.quantization(forModule: "\(layout.textPrefix)layers.\(layer).\(module)")
    }

    /// The quantisation of a module of the MTP layer, such as
    /// `self_attn.q_proj`, or of the MTP head itself (`fc_hidden`) when
    /// `layer` is nil.
    public func quantization(mtpLayer layer: Int?, module: String) -> Qwen4Quantization {
        let prefix = layer.map { "\(Qwen4ModuleLayout.mtpPrefix)layers.\($0)." } ?? Qwen4ModuleLayout.mtpPrefix
        return quantization.quantization(forModule: prefix + module)
    }

    /// `embed_tokens`, `hyper_connection_mixer.input_mix_weight_down`, ...
    public func quantization(textModule module: String) -> Qwen4Quantization {
        quantization.quantization(forModule: layout.textPrefix + module)
    }

    public var headQuantization: Qwen4Quantization {
        quantization.quantization(forModule: layout.headModule)
    }

    // MARK: - Construction

    public init(url: URL) throws {
        try self.init(json: Data(contentsOf: url))
    }

    public init(json: Data) throws {
        let root: Qwen4JSONFields
        do {
            guard let object = try JSONSerialization.jsonObject(with: json) as? [String: Any]
            else {
                throw Qwen4Error.configuration("config.json is not a JSON object")
            }
            root = Qwen4JSONFields(object, path: "")
        } catch let error as Qwen4Error {
            throw error
        } catch {
            throw Qwen4Error.configuration("config.json could not be decoded: \(error)")
        }
        let text = try root.object("text_config")

        // MARK: Identity, refused by name before anything is believed

        modelType = try root.string("model_type")
        guard modelType == "qwen4_moe" else {
            throw Qwen4Error.unsupportedArchitecture("model_type '\(modelType)' is not 'qwen4_moe'")
        }
        let architectures = try root.strings("architectures")
        guard architectures == ["Qwen4MoeForConditionalGeneration"] else {
            throw Qwen4Error.unsupportedArchitecture(
                "architectures \(architectures) do not name Qwen4MoeForConditionalGeneration")
        }
        architecture = architectures[0]
        textModelType = try text.string("model_type")
        guard textModelType == "qwen4_moe_text" else {
            throw Qwen4Error.unsupportedArchitecture(
                "text_config.model_type '\(textModelType)' is not 'qwen4_moe_text'")
        }
        let activation = try text.string("hidden_act")
        guard activation == "silu" else {
            throw Qwen4Error.unsupportedArchitecture("hidden_act '\(activation)' is not silu")
        }
        let dtype = try text.string("dtype")
        guard dtype == "bfloat16" else {
            throw Qwen4Error.unsupportedArchitecture("dtype '\(dtype)' is not bfloat16")
        }
        guard try text.bool("attention_bias") == false else {
            throw Qwen4Error.unsupportedArchitecture("attention_bias is true; QSA has no bias")
        }
        guard try text.bool("tie_word_embeddings") == false,
            try root.bool("tie_word_embeddings") == false
        else {
            throw Qwen4Error.unsupportedArchitecture(
                "tie_word_embeddings is true; both artifacts carry a distinct output head")
        }
        outputGateType = try text.string("output_gate_type")
        guard outputGateType == "sigmoid" else {
            throw Qwen4Error.unsupportedArchitecture(
                "output_gate_type '\(outputGateType)' is not sigmoid (design section 3.1)")
        }
        recurrentStateDType = try text.string("mamba_ssm_dtype")
        guard recurrentStateDType == "float32" else {
            throw Qwen4Error.unsupportedArchitecture(
                "mamba_ssm_dtype '\(recurrentStateDType)' is not float32")
        }

        // MARK: Extents

        hiddenSize = try text.positive("hidden_size")
        vocabularySize = try text.positive("vocab_size")
        numberOfLayers = try text.positive("num_hidden_layers")
        fullAttentionInterval = try text.positive("full_attention_interval")
        rmsNormEpsilon = Float(try text.double("rms_norm_eps"))
        guard rmsNormEpsilon > 0 else {
            throw Qwen4Error.configuration("rms_norm_eps must be positive")
        }
        maximumPositionCount = try text.positive("max_position_embeddings")
        hyperConnectionCount = try text.positive("hc_count")
        hyperConnectionLowRank = try text.positive("hc_lowrank")
        linearKeyHeadCount = try text.positive("linear_num_key_heads")
        linearValueHeadCount = try text.positive("linear_num_value_heads")
        linearKeyHeadDimension = try text.positive("linear_key_head_dim")
        linearValueHeadDimension = try text.positive("linear_value_head_dim")
        linearConvolutionKernel = try text.positive("linear_conv_kernel_dim")
        attentionHeadCount = try text.positive("num_attention_heads")
        keyValueHeadCount = try text.positive("num_key_value_heads")
        attentionHeadDimension = try text.positive("head_dim")
        indexerHeadCount = try text.positive("indexer_n_heads")
        indexerKeyValueHeadCount = try text.positive("indexer_kv_heads")
        indexerHeadDimension = try text.positive("indexer_head_dim")
        indexerCompressRatio = try text.positive("indexer_compress_ratio")
        indexerBudget = try text.positive("indexer_budget")
        routedExpertCount = try text.positive("num_experts")
        expertsPerToken = try text.positive("num_experts_per_tok")
        expertIntermediateSize = try text.positive("moe_intermediate_size")
        sharedExpertIntermediateSize = try text.positive("shared_expert_intermediate_size")
        normalizedTopK = try text.optionalBool("norm_topk_prob") ?? true
        pleEmbedDimension = try text.positive("ple_embed_dim")
        pleConvolutionKernel = try text.positive("ple_conv_kernel_size")
        ngramSize = try text.positive("ngram_size")
        headsPerNGram = try text.positive("heads_per_ngram")
        ngramVocabularySizeBase = try text.positive("ngram_vocab_size_base")
        ngramVocabularyDivisor = try text.positive("make_ngram_vocab_size_divisible_by")
        splitNGramParts = try text.positive("split_ngram_parts")
        ngramSeed = try text.optionalInteger("seed") ?? 1234
        eosTokenID = try text.integer("eos_token_id")
        bosTokenID = try text.integer("bos_token_id")
        generationEOSTokenIDs = try root.integersOrInteger("eos_token_id")

        // MARK: Structure this adapter executes

        guard normalizedTopK else {
            throw Qwen4Error.unsupportedArchitecture(
                "norm_topk_prob is false; the router renormalises its top k (design section 3.6)")
        }
        guard expertsPerToken <= routedExpertCount else {
            throw Qwen4Error.configuration("num_experts_per_tok exceeds num_experts")
        }
        guard attentionHeadCount % keyValueHeadCount == 0 else {
            throw Qwen4Error.configuration(
                "num_attention_heads \(attentionHeadCount) is not a multiple of "
                    + "num_key_value_heads \(keyValueHeadCount)")
        }
        guard linearValueHeadCount % linearKeyHeadCount == 0 else {
            throw Qwen4Error.configuration(
                "linear_num_value_heads is not a multiple of linear_num_key_heads")
        }
        guard ngramSize >= 2 else {
            throw Qwen4Error.unsupportedArchitecture("ngram_size \(ngramSize) has no context")
        }
        guard pleEmbedDimension % ((ngramSize - 1) * headsPerNGram) == 0 else {
            throw Qwen4Error.configuration(
                "ple_embed_dim \(pleEmbedDimension) is not a whole number of values per hash head")
        }
        guard (0..<vocabularySize).contains(eosTokenID) else {
            throw Qwen4Error.configuration("eos_token_id \(eosTokenID) is outside the vocabulary")
        }

        // Rotary embedding: plain RoPE on text (design section 3.5).
        let rope = try text.object("rope_parameters")
        let ropeType = try rope.optionalString("rope_type") ?? rope.optionalString("type")
        guard ropeType == "default" else {
            throw Qwen4Error.unsupportedArchitecture(
                "rope_parameters type '\(ropeType ?? "missing")' is not default")
        }
        ropeTheta = try rope.double("rope_theta")
        partialRotaryFactor = try rope.double("partial_rotary_factor")
        guard try text.double("partial_rotary_factor") == partialRotaryFactor else {
            throw Qwen4Error.configuration(
                "partial_rotary_factor differs between text_config and rope_parameters")
        }
        mropeSection = try rope.integers("mrope_section")
        let rotated = Int((Double(attentionHeadDimension) * partialRotaryFactor).rounded())
        guard mropeSection.reduce(0, +) * 2 == rotated else {
            throw Qwen4Error.configuration(
                "mrope_section \(mropeSection) does not cover the \(rotated) rotated dimensions")
        }

        // Layer types, held to the interval rule (layer i is QSA iff (i + 1) % interval == 0).
        let typeNames = try text.strings("layer_types")
        guard typeNames.count == numberOfLayers else {
            throw Qwen4Error.configuration(
                "layer_types names \(typeNames.count) layers, num_hidden_layers is \(numberOfLayers)")
        }
        layerKinds = try typeNames.map(Qwen4LayerKind.init(configurationName:))
        for (index, kind) in layerKinds.enumerated() {
            let expected: Qwen4LayerKind =
                (index + 1) % fullAttentionInterval == 0 ? .sparseAttention : .gatedDeltaNet
            guard kind == expected else {
                throw Qwen4Error.configuration(
                    "layer \(index) is \(kind.rawValue), full_attention_interval "
                        + "\(fullAttentionInterval) makes it \(expected.rawValue)")
            }
        }

        // One PLE layer, counted from 1.
        pleLayerIDs = try text.integers("ple_layer_ids")
        guard pleLayerIDs.count == 1 else {
            throw Qwen4Error.unsupportedArchitecture(
                "ple_layer_ids \(pleLayerIDs): this adapter runs exactly one PLE layer")
        }
        guard (1...numberOfLayers).contains(pleLayerIDs[0]) else {
            throw Qwen4Error.configuration(
                "ple_layer_ids \(pleLayerIDs) count from 1 and must name a layer of 1...\(numberOfLayers)")
        }

        // MTP: one QSA layer that shares the main embedding and head.
        mtpLayerCount = try text.optionalInteger("mtp_num_hidden_layers") ?? 0
        mtpUsesDedicatedEmbeddings = try text.optionalBool("mtp_use_dedicated_embeddings") ?? false
        if mtpLayerCount > 0 {
            let mtp = try text.object("mtp")
            guard try mtp.integer("num_hidden_layers") == mtpLayerCount else {
                throw Qwen4Error.configuration(
                    "mtp.num_hidden_layers differs from mtp_num_hidden_layers")
            }
            mtpLayerKinds = try mtp.strings("layer_types").map(Qwen4LayerKind.init(configurationName:))
            guard mtpLayerKinds.count == mtpLayerCount, mtpLayerCount == 1,
                mtpLayerKinds == [.sparseAttention]
            else {
                throw Qwen4Error.unsupportedArchitecture(
                    "the MTP head must be one QSA layer, got \(mtpLayerKinds.map(\.rawValue))")
            }
            guard !mtpUsesDedicatedEmbeddings else {
                throw Qwen4Error.unsupportedArchitecture(
                    "mtp_use_dedicated_embeddings is true; the MTP head shares the main embedding")
            }
        } else {
            mtpLayerKinds = []
        }

        quantization = try Self.decodeQuantization(root)
    }

    // MARK: - Quantisation table

    private static let scalarQuantizationKeys: Set<String> = ["bits", "group_size", "mode"]
    private static let ggufQuantizationKeys: Set<String> = [
        "mode", "source_architecture", "file_type",
    ]

    private static func decodeQuantization(_ root: Qwen4JSONFields) throws -> Qwen4QuantizationMap {
        let table = try root.object("quantization")
        if let copy = root.raw["quantization_config"] {
            guard (copy as? NSDictionary)?.isEqual(to: table.raw) == true else {
                throw Qwen4Error.quantization(
                    "quantization and quantization_config differ; neither can be trusted")
            }
        }
        let topMode = try table.optionalString("mode") ?? "affine"
        if topMode == "gguf" {
            let sourceArch = try table.optionalString("source_architecture") ?? "qwen4exp"
            guard sourceArch == "qwen4exp" else {
                throw Qwen4Error.unsupportedArchitecture(
                    "gguf source_architecture '\(sourceArch)' is not 'qwen4exp'")
            }
            let fileType = try table.optionalInteger("file_type")
            for key in table.raw.keys where !ggufQuantizationKeys.contains(key) {
                throw Qwen4Error.quantization(
                    "quantization.\(key): unexpected key in gguf quantization table")
            }
            return Qwen4QuantizationMap(
                gguf: Qwen4GGUFQuantization(
                    sourceArchitecture: sourceArch, fileType: fileType))
        }
        func entry(_ fields: Qwen4JSONFields, name: String) throws -> Qwen4Quantization {
            let mode = try fields.optionalString("mode") ?? "affine"
            guard mode == "affine" else {
                throw Qwen4Error.quantization("\(name): mode '\(mode)'; only affine is carried")
            }
            do {
                return try Qwen4Quantization(
                    bits: fields.integer("bits"), groupSize: fields.integer("group_size"))
            } catch let error as Qwen4Error {
                throw Qwen4Error.quantization("\(name): \(error)")
            }
        }
        let defaultQuantization = try entry(table, name: "the default")
        var overrides = [String: Qwen4Quantization]()
        for (key, value) in table.raw where !scalarQuantizationKeys.contains(key) {
            guard let object = value as? [String: Any] else {
                throw Qwen4Error.quantization(
                    "\(key): an override must be an object of bits and group_size")
            }
            overrides[key] = try entry(Qwen4JSONFields(object, path: "quantization.\(key)."), name: key)
        }

        let vlm = overrides.keys.contains { $0.hasPrefix(Qwen4ModuleLayout.mlxVLM.textPrefix) }
        let layout: Qwen4ModuleLayout = vlm ? .mlxVLM : .mlxLM
        for key in overrides.keys {
            let belongs =
                key.hasPrefix(layout.textPrefix) || key == layout.headModule
                || (layout == .mlxVLM && key.hasPrefix(Qwen4ModuleLayout.mtpPrefix))
            guard belongs else {
                throw Qwen4Error.quantization(
                    "\(key) is not a module of the \(layout.rawValue) layout")
            }
        }
        return Qwen4QuantizationMap(
            defaultQuantization: defaultQuantization, overrides: overrides, layout: layout)
    }
}

/// Typed reads out of a `JSONSerialization` object, with the path in every
/// error.
struct Qwen4JSONFields {
    let raw: [String: Any]
    let path: String

    init(_ raw: [String: Any], path: String) {
        self.raw = raw
        self.path = path
    }

    private func missing(_ key: String, _ kind: String) -> Qwen4Error {
        Qwen4Error.configuration("\(path)\(key) is missing or not \(kind)")
    }

    func object(_ key: String) throws -> Qwen4JSONFields {
        guard let value = raw[key] as? [String: Any] else { throw missing(key, "an object") }
        return Qwen4JSONFields(value, path: "\(path)\(key).")
    }

    func string(_ key: String) throws -> String {
        guard let value = raw[key] as? String else { throw missing(key, "a string") }
        return value
    }

    func optionalString(_ key: String) throws -> String? {
        guard let value = raw[key], !(value is NSNull) else { return nil }
        guard let string = value as? String else { throw missing(key, "a string") }
        return string
    }

    func strings(_ key: String) throws -> [String] {
        guard let value = raw[key] as? [String] else { throw missing(key, "a list of strings") }
        return value
    }

    /// JSON booleans only: `NSNumber` would also admit 0 and 1.
    func bool(_ key: String) throws -> Bool {
        guard let value = raw[key] as? NSNumber, CFGetTypeID(value) == CFBooleanGetTypeID() else {
            throw missing(key, "a boolean")
        }
        return value.boolValue
    }

    func optionalBool(_ key: String) throws -> Bool? {
        guard let value = raw[key], !(value is NSNull) else { return nil }
        return try bool(key)
    }

    private static func exactInteger(_ value: Any) -> Int? {
        guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() else {
            return nil
        }
        let double = number.doubleValue
        guard double.rounded() == double, abs(double) < 9.0e15 else { return nil }
        return number.intValue
    }

    func integer(_ key: String) throws -> Int {
        guard let value = raw[key], let integer = Self.exactInteger(value) else {
            throw missing(key, "an integer")
        }
        return integer
    }

    func optionalInteger(_ key: String) throws -> Int? {
        guard let value = raw[key], !(value is NSNull) else { return nil }
        return try integer(key)
    }

    func positive(_ key: String) throws -> Int {
        let value = try integer(key)
        guard value > 0 else {
            throw Qwen4Error.configuration("\(path)\(key) must be positive, got \(value)")
        }
        return value
    }

    func integers(_ key: String) throws -> [Int] {
        guard let list = raw[key] as? [Any] else { throw missing(key, "a list of integers") }
        return try list.map {
            guard let integer = Self.exactInteger($0) else { throw missing(key, "a list of integers") }
            return integer
        }
    }

    func integersOrInteger(_ key: String) throws -> [Int] {
        if raw[key] is [Any] { return try integers(key) }
        return [try integer(key)]
    }

    func double(_ key: String) throws -> Double {
        guard let value = raw[key] as? NSNumber, CFGetTypeID(value) != CFBooleanGetTypeID() else {
            throw missing(key, "a number")
        }
        return value.doubleValue
    }
}

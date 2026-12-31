import Foundation
import Metal
import MinirunKit
@testable import ModelAdapters
import StorageCore
import XCTest

@testable import MinirunRunners

/// End-to-end verification of ``DeepSeekV41GGMLMemoryPlan`` and ``DeepSeekV41GGMLDecodeRunner``
/// (zero-MLX native Metal runner for `format_version: 2` `layout: "gguf"` DeepSeek-V4.1 GSQ-RCO
/// containers):
///
/// 1. All four residency rungs (`fullResidency`, `residentDenseResidentHeadSLRU`,
///    `residentDenseStreamedHeadSLRU`, `streamedDenseStreamedHeadSLRU`) on the real
///    DeepSeek-V4.1 40-layer `IQ1_M` census (`3.41 GB / 7.6 GB / 8 GB / 24 GB / 36 GB / 64 GB / 192 GB`),
///    below-floor refusal (`declared < minimum`), `MTLDevice.maxBufferLength` enforcement,
///    residency ceiling, `statedPrefillPassTokens` floor pricing, indexer transient pricing,
///    `maximumPositionCount` enforcement, and overflow safety.
/// 2. Live `DeepSeekV41GGMLPass.memoryAccounting` byte-for-byte parity in BOTH
///    `residentDenseStreams: true` (Rung 1) and `residentDenseStreams: false` (Rung 4).
/// 3. Streaming ``RunnerFacade`` generation matching ``DeepSeekV41GGMLReference`` float64
///    token-for-token, plus `.text` prompt path through ``DeepSeekV4Vocabulary``.
/// 4. Tight single-layer streamed-dense + streamed-head + floor SLRU vs full-residency
///    bit-identical tokens and float32 logits (`DECISIONS.md` entry 4).
/// 5. Stop-token termination, `maximumPositionCount` enforcement, thread-safe cancellation,
///    seeded sampling + repetition penalty determinism, clean `shutdown()`, multi-turn
///    held-session reuse & KV-capacity-safe recreation, and ``ActiveHeldModelStore`` exclusivity
///    (including mutual eviction with ``Qwen4GGMLHeldSessions``).
/// 6. Single `nonWeightGPUReserveBytes` deduction + ``DeepSeekV4Vocabulary`` multi-byte UTF-8
///    safe incremental streaming decode (`中🚀`, zero U+FFFD).
/// 7. Zero `MLX` / `MLXBridge` import assertion on the new runner files.
/// 8. `traces_V41_IQ1_M.json` schema parser & verifier (unconditional synthetic test +
///    env-gated real-container parity & throughput harness).
final class DeepSeekV41GGMLRunnerTests: XCTestCase {

    override func setUp() {
        super.setUp()
        ActiveHeldModelStore.releaseAll()
    }

    override func tearDown() {
        ActiveHeldModelStore.releaseAll()
        super.tearDown()
    }

    // MARK: - Helpers

    private func repoRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()  // Tests/MinirunRunnersTests
            .deletingLastPathComponent()  // Tests
            .deletingLastPathComponent()  // repo root
    }

    private func makeTempDir(_ tag: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(
                "minirun-v41-ggml-runner-\(tag)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// Exact real DeepSeek-V4.1-Flash 40-layer `IQ1_M` GSQ-RCO v2 census:
    /// - 40 layers, `hidden_size = 5120`, `vocab_size = 129,280`, `routedExpertCount = 384`,
    ///   `expertsPerToken = 6`, `moe_intermediate_size = 2304`, `head_dim = 512`, `n_heads = 64`,
    ///   `o_groups = 8`, `o_lora_rank = 1024`, `q_lora_rank = 1536`, `sliding_window = 128`,
    ///   `kv_source_layers = [2, 8, 14, 20]` (ratios `[2, 2, 2, 1]`),
    ///   `index_source_layers = [2, 8, 14, 20, 24, 28, 32, 36]` (ratios `[2, 2, 2, 1, 1, 1, 1, 1]`),
    ///   split `engram01`/`engram14` (`ngram_size = 4`, `heads_per_ngram = 8`, `head_dim = 256`).
    /// - `layer_dense = 5,256,151,040 B` (`maxLayerDenseStreamBytes = 252,575,744 B` on `layer14`),
    ///   `global00 = 32,768 B`, `head (Q5_K) = 455,065,600 B`, `engram = 112.35 GB` streamed,
    ///   40 `EXPB` v3 layers summing `299,253,760 B/slot` (`114.91 GB` at `width == 384`).
    private func realV41_40L_IQ1M_Census() -> DeepSeekV41GGMLMemoryCensus {
        var layerStreams = Array(repeating: UInt64(122_896_384), count: 40)
        layerStreams[1] = 231_112_704
        layerStreams[2] = 144_359_424
        layerStreams[8] = 144_359_424
        layerStreams[14] = 252_575_744
        layerStreams[20] = 139_116_544
        for il in [24, 28, 32, 36] {
            layerStreams[il] = 133_709_824
        }

        var strides = Array(repeating: UInt64(6_914_048), count: 40)
        for il in [5, 23, 32, 37] { strides[il] = 7_192_576 }
        for il in [6, 7, 9, 10, 12, 13, 16, 18, 26, 27, 28, 29, 30] { strides[il] = 7_651_328 }
        strides[24] = 8_028_160
        strides[38] = 8_208_384
        for il in [8, 11, 20] { strides[il] = 8_388_608 }
        strides[25] = 9_125_888
        strides[39] = 9_863_168

        return DeepSeekV41GGMLMemoryCensus(
            numberOfLayers: 40,
            hiddenSize: 5_120,
            vocabularySize: 129_280,
            maximumPositionCount: 1_048_576,
            hyperConnectionMultiplicity: 4,
            numberOfAttentionHeads: 64,
            attentionHeadDimension: 512,
            ropeHeadDimension: 64,
            queryLowRank: 1_536,
            outputGroups: 8,
            outputLowRank: 1_024,
            slidingWindow: 128,
            kvSourceRatios: [2, 2, 2, 1],
            indexSourceRatios: [2, 2, 2, 1, 1, 1, 1, 1],
            indexHeadCount: 32,
            indexHeadDimension: 128,
            indexTopK: 512,
            routedExpertCount: 384,
            expertsPerToken: 6,
            expertIntermediateSize: 2_304,
            engramLayerCount: 2,
            engramMaximumNGramSize: 4,
            engramHeadCount: 8,
            engramHeadDimension: 256,
            layerDenseStreamBytes: layerStreams.reduce(0, +),
            maxLayerDenseStreamBytes: layerStreams.max()!,
            globalNormStreamBytes: 32_768,
            headBufferBytes: 455_065_600,
            headRowBytes: 3_520,
            embeddingRowBytes: 3_520,
            engramPageBytes: 4_096,
            engramFileBytes: 56_174_632_960 + 56_176_173_056,
            expertBundleStridesByLayer: strides)
    }

    #if os(macOS)
    /// Builds a strictly finite synthetic 6-layer `format_version: 2` (`layout: "gguf"`)
    /// DeepSeek-V4.1 container via `Tools/gsq_rco/build_v41_gsq_artifact.py` exercising all
    /// three CSA2 modes (window-only L0/L1, encoder ratio-2 L2/L3, decoder ratio-1 L4/L5
    /// with candidate source L4 & reindex L5), split `engram01`/`engram05` `MNRNENG1` v3
    /// `IQ4_NL` tables, grouped `attn_output_a` (`heads_per_group = 2`), heterogeneous
    /// `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S` routed experts, and `Q5_K` embedding/head.
    /// Skips cleanly when `Tools/gsq_rco` is excluded (e.g. public-release export).
    private func buildSyntheticV41Container(
        in workDir: URL,
        contextLength: Int = 2048,
        expertCount: Int = 4
    ) throws -> URL {
        let root = repoRoot()
        let builderURL = root.appendingPathComponent("Tools/gsq_rco/build_v41_gsq_artifact.py")
        guard FileManager.default.fileExists(atPath: builderURL.path) else {
            throw XCTSkip("Tools/gsq_rco/build_v41_gsq_artifact.py excluded in public export")
        }

        let pyScript = #"""
import struct
import sys
from pathlib import Path

repo_root = Path(sys.argv[1])
work_dir = Path(sys.argv[2])
context_length = int(sys.argv[3])
sys.path.insert(0, str(repo_root))

from Tools.gsq_rco import build_v41_gsq_artifact as builder
from Tools.gsq_rco.container import gguf_reader
from Tools.gsq_rco.container.ggml_types import GGMLQuantType
from Tools.gsq_rco.container.gguf_reader import GGUFValueType

N_LAYERS = 6
HIDDEN = 256
INTER = 256
EXPERTS = int(sys.argv[4])
TOP_K = 2
HC = 4
HC_MIX_DIM = (2 + HC) * HC
N_HEADS = 4
O_GROUPS = 2       # heads_per_group = 2
HEAD_DIM = 128
ROPE_DIM = 32
Q_LORA = 256
O_LORA = 256
IDX_HEADS = 4
IDX_DIM = 64
IDX_TOPK = 3
CAND_SRC = 4
CAND_TOPK_BLOCKS = 2
CAND_BLOCK_SIZE = 2
SLIDING_WINDOW = 6

KV_SOURCES = [2, 4]
IDX_SOURCES = [2, 4, 5]
# 6 backbone layers + 3 trailing 0 draft ratios
COMPRESS_RATIOS = [0, 0, 2, 2, 1, 1, 0, 0, 0]

ENGRAM_LAYERS = [1, 5]
NGRAM_SIZE = 3
HEADS_PER_NGRAM = 2
ENGRAM_COLS = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM  # 4
ENGRAM_DIM = 256
HEAD_VOCAB_SIZES = [13, 15, 16, 17, 14, 17, 17, 19]
HEAD_OFFSETS = []
_cur = 0
for _sz in HEAD_VOCAB_SIZES:
    HEAD_OFFSETS.append(_cur)
    _cur += _sz
TOTAL_ENGRAM_ROWS = _cur  # 128
LAYER_MULTIPLIERS = [100003, 100019, 100043, 200003, 200009, 200017]

class RNG:
    def __init__(self, seed: int) -> None:
        self.s = seed & 0xFFFFFFFFFFFFFFFF
    def u64(self) -> int:
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return self.s
    def byte(self) -> int:
        return (self.u64() >> 56) & 0xFF
    def uniform(self, lo: float, hi: float) -> float:
        u = ((self.u64() >> 11) * (1.0 / (1 << 53)))
        return lo + (hi - lo) * u

def f32_to_bf16_u16(val: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16) & 0xFFFF

def f32_to_f16_u16(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]

def make_f32(count: int, lo: float, hi: float, seed: int) -> bytes:
    r = RNG(seed)
    return struct.pack(f"<{count}f", *(r.uniform(lo, hi) for _ in range(count)))

def make_bf16(count: int, lo: float, hi: float, seed: int) -> bytes:
    r = RNG(seed)
    return struct.pack(f"<{count}H", *(f32_to_bf16_u16(r.uniform(lo, hi)) for _ in range(count)))

def make_finite_ggml(qtype: GGMLQuantType, rows: int, cols: int, seed: int, scale_mag: float) -> bytes:
    total_bytes = qtype.matrix_bytes(rows, cols)
    bb = qtype.block_bytes
    nblocks = total_bytes // bb
    r = RNG(seed)
    scale_vals = [
        scale_mag, -scale_mag,
        scale_mag * 0.5, -scale_mag * 0.5,
        scale_mag * 1.25, -scale_mag * 1.25,
    ]
    out = bytearray(total_bytes)
    for b in range(nblocks):
        base = b * bb
        for i in range(bb):
            out[base + i] = r.byte()
        d_f = scale_vals[r.byte() % len(scale_vals)]
        d = f32_to_f16_u16(d_f)
        if qtype in (
            GGMLQuantType.Q8_0, GGMLQuantType.IQ4_NL, GGMLQuantType.IQ4_XS,
            GGMLQuantType.IQ1_S, GGMLQuantType.IQ2_XXS, GGMLQuantType.IQ2_XS,
            GGMLQuantType.IQ2_S, GGMLQuantType.IQ3_XXS, GGMLQuantType.IQ3_S,
        ):
            struct.pack_into("<H", out, base, d)
        elif qtype in (GGMLQuantType.Q4_K, GGMLQuantType.Q5_K):
            dmin = f32_to_f16_u16(d_f * (15.5 if qtype == GGMLQuantType.Q5_K else 7.5))
            struct.pack_into("<HH", out, base, d, dmin)
        elif qtype == GGMLQuantType.IQ1_M:
            nibbles = [
                (d & 0x000F) << 12,
                ((d >> 4) & 0x000F) << 12,
                ((d >> 8) & 0x000F) << 12,
                ((d >> 12) & 0x000F) << 12,
            ]
            for i in range(4):
                lo12 = r.byte() | ((r.byte() & 0x0F) << 8)
                struct.pack_into("<H", out, base + 48 + 2 * i, lo12 | nibbles[i])
    return bytes(out)

# Valid DeepSeekV4Vocabulary byte-level BPE vocab (single-byte alphabet + basic merges + controls).
direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
codepoints = list(direct)
extra = 0
for b in range(256):
    if b not in direct:
        direct.append(b)
        codepoints.append(256 + extra)
        extra += 1
byte_chars = [chr(0)] * 256
for b, cp in zip(direct, codepoints):
    byte_chars[b] = chr(cp)

tokens = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>"]
ttypes = [3, 3, 3]
for b in range(256):
    tokens.append(byte_chars[b])
    ttypes.append(1)
merges = ["h e", "he l", "hel l", "hell o"]
for m in ("he", "hel", "hell", "hello"):
    tokens.append(m)
    ttypes.append(1)
VOCAB = len(tokens)  # 263
engram_token_map = [i % 191 for i in range(VOCAB)]

metadata = [
    ("general.architecture", GGUFValueType.STRING, "deepseek41"),
    ("general.type", GGUFValueType.STRING, "model"),
    ("general.name", GGUFValueType.STRING, "DeepSeek-V4.1 Runner Synthetic"),
    ("general.basename", GGUFValueType.STRING, "DeepSeek-V4.1-Runner-Synth"),
    ("general.quantized_by", GGUFValueType.STRING, "UnitTest"),
    ("general.file_type", GGUFValueType.UINT32, 31),
    ("general.quantization_version", GGUFValueType.UINT32, 2),
    ("deepseek41.block_count", GGUFValueType.UINT32, N_LAYERS),
    ("deepseek41.context_length", GGUFValueType.UINT32, context_length),
    ("deepseek41.embedding_length", GGUFValueType.UINT32, HIDDEN),
    ("deepseek41.attention.head_count", GGUFValueType.UINT32, N_HEADS),
    ("deepseek41.attention.head_count_kv", GGUFValueType.UINT32, 1),
    ("deepseek41.attention.key_length", GGUFValueType.UINT32, HEAD_DIM),
    ("deepseek41.attention.value_length", GGUFValueType.UINT32, HEAD_DIM),
    ("deepseek41.attention.q_lora_rank", GGUFValueType.UINT32, Q_LORA),
    ("deepseek41.attention.output_group_count", GGUFValueType.UINT32, O_GROUPS),
    ("deepseek41.attention.output_lora_rank", GGUFValueType.UINT32, O_LORA),
    ("deepseek41.attention.sliding_window", GGUFValueType.UINT32, SLIDING_WINDOW),
    ("deepseek41.attention.layer_norm_rms_epsilon", GGUFValueType.FLOAT32, 1e-20),
    ("deepseek41.attention.compress_ratios", GGUFValueType.ARRAY, (GGUFValueType.INT32, COMPRESS_RATIOS)),
    ("deepseek41.attention.compress_rope_freq_base", GGUFValueType.FLOAT32, 160000.0),
    ("deepseek41.attention.kv_source_layers", GGUFValueType.ARRAY, (GGUFValueType.INT32, KV_SOURCES)),
    ("deepseek41.attention.indexer.source_layers", GGUFValueType.ARRAY, (GGUFValueType.INT32, IDX_SOURCES)),
    ("deepseek41.attention.indexer.head_count", GGUFValueType.UINT32, IDX_HEADS),
    ("deepseek41.attention.indexer.key_length", GGUFValueType.UINT32, IDX_DIM),
    ("deepseek41.attention.indexer.top_k", GGUFValueType.UINT32, IDX_TOPK),
    ("deepseek41.attention.indexer.candidate_source_layer", GGUFValueType.UINT32, CAND_SRC),
    ("deepseek41.attention.indexer.candidate_top_k_blocks", GGUFValueType.UINT32, CAND_TOPK_BLOCKS),
    ("deepseek41.attention.indexer.candidate_block_size", GGUFValueType.UINT32, CAND_BLOCK_SIZE),
    ("deepseek41.rope.dimension_count", GGUFValueType.UINT32, ROPE_DIM),
    ("deepseek41.rope.freq_base", GGUFValueType.FLOAT32, 10000.0),
    ("deepseek41.rope.scaling.type", GGUFValueType.STRING, "yarn"),
    ("deepseek41.rope.scaling.factor", GGUFValueType.FLOAT32, 16.0),
    ("deepseek41.rope.scaling.original_context_length", GGUFValueType.UINT32, min(1024, context_length)),
    ("deepseek41.rope.scaling.yarn_beta_fast", GGUFValueType.FLOAT32, 32.0),
    ("deepseek41.rope.scaling.yarn_beta_slow", GGUFValueType.FLOAT32, 1.0),
    ("deepseek41.expert_count", GGUFValueType.UINT32, EXPERTS),
    ("deepseek41.expert_used_count", GGUFValueType.UINT32, TOP_K),
    ("deepseek41.expert_shared_count", GGUFValueType.UINT32, 1),
    ("deepseek41.expert_feed_forward_length", GGUFValueType.UINT32, INTER),
    ("deepseek41.expert_gating_func", GGUFValueType.UINT32, 4),
    ("deepseek41.expert_weights_norm", GGUFValueType.BOOL, True),
    ("deepseek41.expert_weights_scale", GGUFValueType.FLOAT32, 1.5),
    ("deepseek41.swiglu_clamp_exp", GGUFValueType.ARRAY, (GGUFValueType.FLOAT32, [10.0] * N_LAYERS)),
    ("deepseek41.swiglu_clamp_shexp", GGUFValueType.ARRAY, (GGUFValueType.FLOAT32, [10.0] * N_LAYERS)),
    ("deepseek41.hyper_connection.count", GGUFValueType.UINT32, HC),
    ("deepseek41.hyper_connection.sinkhorn_iterations", GGUFValueType.UINT32, 20),
    ("deepseek41.hyper_connection.epsilon", GGUFValueType.FLOAT32, 1e-6),
    ("deepseek41.ple.layers", GGUFValueType.ARRAY, (GGUFValueType.INT32, ENGRAM_LAYERS)),
    ("deepseek41.ple.ngram_size", GGUFValueType.UINT32, NGRAM_SIZE),
    ("deepseek41.ple.heads_per_ngram", GGUFValueType.UINT32, HEADS_PER_NGRAM),
    ("deepseek41.embedding_length_per_layer_input", GGUFValueType.UINT32, ENGRAM_DIM),
    ("deepseek41.ple.layer_multipliers", GGUFValueType.ARRAY, (GGUFValueType.UINT64, LAYER_MULTIPLIERS)),
    ("deepseek41.ple.head_offsets", GGUFValueType.ARRAY, (GGUFValueType.UINT64, HEAD_OFFSETS)),
    ("deepseek41.ple.head_vocab_sizes", GGUFValueType.ARRAY, (GGUFValueType.UINT64, HEAD_VOCAB_SIZES)),
    ("deepseek41.engram.pad_token_id", GGUFValueType.UINT32, 2),
    ("deepseek41.engram.token_map", GGUFValueType.ARRAY, (GGUFValueType.INT32, engram_token_map)),
    ("tokenizer.ggml.model", GGUFValueType.STRING, "gpt2"),
    ("tokenizer.ggml.pre", GGUFValueType.STRING, "joyai-llm"),
    ("tokenizer.ggml.tokens", GGUFValueType.ARRAY, (GGUFValueType.STRING, tokens)),
    ("tokenizer.ggml.token_type", GGUFValueType.ARRAY, (GGUFValueType.INT32, ttypes)),
    ("tokenizer.ggml.merges", GGUFValueType.ARRAY, (GGUFValueType.STRING, merges)),
    ("tokenizer.ggml.bos_token_id", GGUFValueType.UINT32, 0),
    ("tokenizer.ggml.eos_token_id", GGUFValueType.UINT32, 1),
    ("tokenizer.ggml.padding_token_id", GGUFValueType.UINT32, 2),
    ("tokenizer.ggml.add_bos_token", GGUFValueType.BOOL, False),
    ("tokenizer.ggml.add_eos_token", GGUFValueType.BOOL, False),
    ("tokenizer.ggml.clean_spaces", GGUFValueType.BOOL, False),
    ("split.no", GGUFValueType.UINT16, 0),
    ("split.count", GGUFValueType.UINT16, 2),
]

seed_box = [7001]
def next_seed() -> int:
    seed_box[0] += 41
    return seed_box[0]

tensors = []
def add_f32(name, dims, lo, hi):
    n = 1
    for d in dims:
        n *= d
    tensors.append((name, dims, int(GGMLQuantType.F32), make_f32(n, lo, hi, next_seed())))

def add_bf16(name, dims, lo, hi):
    n = 1
    for d in dims:
        n *= d
    tensors.append((name, dims, int(GGMLQuantType.BF16), make_bf16(n, lo, hi, next_seed())))

def add_quant(name, dims, qtype, scale_mag):
    rows = 1
    for d in dims[1:]:
        rows *= d
    tensors.append((name, dims, int(qtype), make_finite_ggml(qtype, rows, dims[0], next_seed(), scale_mag)))

add_quant("token_embd.weight", (HIDDEN, VOCAB), GGMLQuantType.Q5_K, 0.0005)
add_quant("output.weight", (HIDDEN, VOCAB), GGMLQuantType.Q5_K, 0.0005)
add_f32("output_norm.weight", (HIDDEN,), 0.85, 1.15)

expert_cycle = [
    (GGMLQuantType.IQ1_S,   GGMLQuantType.IQ1_S,   GGMLQuantType.IQ2_XXS),
    (GGMLQuantType.IQ1_M,   GGMLQuantType.IQ1_M,   GGMLQuantType.IQ2_XS),
    (GGMLQuantType.IQ2_XXS, GGMLQuantType.IQ2_XXS, GGMLQuantType.IQ2_S),
    (GGMLQuantType.IQ1_S,   GGMLQuantType.IQ1_M,   GGMLQuantType.IQ1_M),
]

group_in_dim = (N_HEADS // O_GROUPS) * HEAD_DIM

for il in range(N_LAYERS):
    p = f"blk.{il}."
    g_t, u_t, d_t = expert_cycle[il % len(expert_cycle)]
    add_quant(p + "ffn_gate_exps.weight", (HIDDEN, INTER, EXPERTS), g_t, 0.0015)
    add_quant(p + "ffn_up_exps.weight",   (HIDDEN, INTER, EXPERTS), u_t, 0.0015)
    add_quant(p + "ffn_down_exps.weight", (INTER, HIDDEN, EXPERTS), d_t, 0.0015)

    add_f32(p + "attn_norm.weight", (HIDDEN,), 0.85, 1.15)
    add_f32(p + "attn_sinks.weight", (N_HEADS,), -0.5, 0.5)
    add_quant(p + "attn_q_a.weight", (HIDDEN, Q_LORA), GGMLQuantType.Q8_0, 0.0004)
    add_f32(p + "attn_q_a_norm.weight", (Q_LORA,), 0.85, 1.15)
    add_quant(p + "attn_q_b.weight", (Q_LORA, N_HEADS * HEAD_DIM), GGMLQuantType.Q5_K, 0.0002)
    add_quant(p + "attn_kv.weight", (HIDDEN, HEAD_DIM), GGMLQuantType.Q8_0, 0.0004)
    add_f32(p + "attn_kv_a_norm.weight", (HEAD_DIM,), 0.85, 1.15)
    add_quant(p + "attn_output_a.weight", (group_in_dim, O_LORA, O_GROUPS), GGMLQuantType.Q5_K, 0.0002)
    add_quant(p + "attn_output_b.weight", (O_GROUPS * O_LORA, HIDDEN), GGMLQuantType.Q5_K, 0.00015)

    add_f32(p + "hc_attn_base.weight", (HC_MIX_DIM,), -0.25, 0.25)
    add_f32(p + "hc_attn_fn.weight", (HC * HIDDEN, HC_MIX_DIM), -0.02, 0.02)
    add_f32(p + "hc_attn_scale.weight", (3,), 0.1, 0.3)
    add_f32(p + "hc_ffn_base.weight", (HC_MIX_DIM,), -0.25, 0.25)
    add_f32(p + "hc_ffn_fn.weight", (HC * HIDDEN, HC_MIX_DIM), -0.02, 0.02)
    add_f32(p + "hc_ffn_scale.weight", (3,), 0.1, 0.3)

    add_f32(p + "ffn_norm.weight", (HIDDEN,), 0.85, 1.15)
    add_bf16(p + "ffn_gate_inp.weight", (HIDDEN, EXPERTS), -0.18, 0.18)
    add_f32(p + "exp_probs_b.bias", (EXPERTS,), -0.12, 0.12)
    add_f32(p + "exp_probs_b_vl.bias", (EXPERTS,), -0.12, 0.12)
    add_quant(p + "ffn_gate_shexp.weight", (HIDDEN, INTER), GGMLQuantType.Q5_K, 0.0002)
    add_quant(p + "ffn_up_shexp.weight",   (HIDDEN, INTER), GGMLQuantType.Q5_K, 0.0002)
    add_quant(p + "ffn_down_shexp.weight", (INTER, HIDDEN), GGMLQuantType.Q5_K, 0.0002)

    if il in KV_SOURCES:
        add_bf16(p + "attn_compressor_kv.weight", (HIDDEN, HEAD_DIM), -0.06, 0.06)
        add_f32(p + "attn_compressor_norm.weight", (HEAD_DIM,), 0.85, 1.15)
        if COMPRESS_RATIOS[il] > 1:
            add_bf16(p + "attn_compressor_gate.weight", (HIDDEN, HEAD_DIM), -0.08, 0.08)
        add_bf16(p + "indexer.attn_k.weight", (HEAD_DIM, IDX_DIM), -0.06, 0.06)
        add_f32(p + "indexer.k_norm.weight", (IDX_DIM,), 0.85, 1.15)

    if il in IDX_SOURCES:
        add_bf16(p + "indexer.attn_q_b.weight", (Q_LORA, IDX_HEADS * IDX_DIM), -0.06, 0.06)
        add_bf16(p + "indexer.proj.weight", (HIDDEN, IDX_HEADS), -0.08, 0.08)

    if il in ENGRAM_LAYERS:
        add_f32(p + "engram_gate.weight", (HIDDEN, HC), 0.7, 1.3)
        add_quant(p + "engram_kv.weight", (ENGRAM_COLS * ENGRAM_DIM, HIDDEN * (HC + 1)), GGMLQuantType.Q5_K, 0.00015)

engram_tensors = [
    (
        "per_layer_token_embd.weight",
        (ENGRAM_DIM, TOTAL_ENGRAM_ROWS),
        int(GGMLQuantType.IQ4_NL),
        make_finite_ggml(GGMLQuantType.IQ4_NL, TOTAL_ENGRAM_ROWS, ENGRAM_DIM, next_seed(), 0.015),
    )
]

src_dir = work_dir / "src"
out_dir = work_dir / "container"
src_dir.mkdir(parents=True, exist_ok=True)
shard0 = src_dir / "V41-Runner-00001-of-00002.gguf"
shard1 = src_dir / "V41-Runner-00002-of-00002.gguf"
engram_gguf = src_dir / "V41-Runner-Engram-IQ4_NL.gguf"

gguf_reader.write_gguf_v3(shard0, metadata=metadata, tensors=[], pad_empty=False)
gguf_reader.write_gguf_v3(
    shard1,
    metadata=[("split.no", GGUFValueType.UINT16, 1), ("split.count", GGUFValueType.UINT16, 2)],
    tensors=tensors,
)
gguf_reader.write_gguf_v3(
    engram_gguf,
    metadata=[
        ("general.name", GGUFValueType.STRING, "V41-Runner Engram"),
        ("split.no", GGUFValueType.UINT16, 2),
        ("split.count", GGUFValueType.UINT16, 3),
    ],
    tensors=engram_tensors,
)
builder.build_v41_gsq_container([shard0, shard1, engram_gguf], out_dir, engram_chunk_pages=1)
"""#

        let scriptFile = workDir.appendingPathComponent("emit_v41_runner_v2.py")
        try pyScript.write(to: scriptFile, atomically: true, encoding: .utf8)

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = [
            "python3", scriptFile.path, root.path, workDir.path, String(contextLength), String(expertCount),
        ]
        var env = ProcessInfo.processInfo.environment
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        process.environment = env
        let stderrPipe = Pipe()
        process.standardOutput = FileHandle.nullDevice
        process.standardError = stderrPipe
        try process.run()
        let stderrData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        XCTAssertEqual(
            process.terminationStatus, 0,
            "synthetic V4.1 v2 container builder failed: \(String(decoding: stderrData, as: UTF8.self))")
        return workDir.appendingPathComponent("container", isDirectory: true)
    }
    #endif

    private struct RunOutcome {
        var accepted: [RunAcceptance] = []
        var phases: [RunPhase] = []
        var tokens: [TokenEvent] = []
        var telemetry: [RunTelemetry] = []
        var logs: [String] = []
        var summary: RunSummary?
        var cancelled: Bool = false
        var error: Error?
    }

    private func collect(
        _ session: RunSession,
        cancelAfterTokens: Int? = nil
    ) async -> RunOutcome {
        var outcome = RunOutcome()
        do {
            for try await event in session.events {
                switch event {
                case .accepted(let acc):
                    outcome.accepted.append(acc)
                case .phase(let phase):
                    outcome.phases.append(phase)
                case .token(let tok):
                    outcome.tokens.append(tok)
                    if let cancelAfterTokens, outcome.tokens.count == cancelAfterTokens {
                        session.cancel()
                    }
                case .telemetry(let t):
                    outcome.telemetry.append(t)
                case .log(let line):
                    outcome.logs.append(line)
                case .phaseSummary:
                    break
                case .finished(let summary):
                    outcome.summary = summary
                case .cancelled(let summary):
                    outcome.summary = summary
                    outcome.cancelled = true
                }
            }
        } catch {
            outcome.error = error
        }
        return outcome
    }

    // MARK: - 1. Four-Rung Memory Plan Selection (Real V4.1 40-Layer IQ1_M Census)

    func testFourRungMemoryPlanSelectionOnRealV41_40L_IQ1M_Census() throws {
        let census = realV41_40L_IQ1M_Census()
        let policy = DeepSeekV41GGMLMemoryPolicy(
            name: "TestPolicy",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 8 * (1 << 30),
            nonWeightGPUReserveBytes: NativeGPUResidencyAccounting.nonWeightWorkingSetReserveBytes)
        let positions = 4_096

        // 1. Physical floor calculation & below-floor refusal (`declared < minimum`).
        let floorBytes = try DeepSeekV41GGMLMemoryPlan.minimumFloorBytes(
            census: census, plannedPositions: positions, policy: policy)
        XCTAssertGreaterThan(floorBytes, 2_200_000_000)
        XCTAssertLessThan(floorBytes, 2_700_000_000)

        XCTAssertThrowsError(
            try DeepSeekV41GGMLMemoryPlan.plan(
                census: census, budgetBytes: floorBytes - 1,
                plannedPositions: positions, policy: policy)
        ) { err in
            guard case RunError.budgetBelowMinimum(let declared, let minimum, let model) = err else {
                return XCTFail("expected RunError.budgetBelowMinimum, got \(err)")
            }
            XCTAssertEqual(declared, floorBytes - 1)
            XCTAssertEqual(minimum, floorBytes)
            XCTAssertLessThan(declared, minimum)
            XCTAssertEqual(model, .deepseekV41Flash)
        }

        // 2. Rung 4 — tight 3.41 GB mobile/laptop budget: ping-pong streamed dense + streamed head + SLRU.
        let plan341GB = try DeepSeekV41GGMLMemoryPlan.plan(
            census: census, budgetBytes: 3_410_000_000,
            plannedPositions: positions, policy: policy)
        XCTAssertEqual(plan341GB.rung, .streamedDenseStreamedHeadSLRU)
        XCTAssertFalse(plan341GB.residentDenseStreams)
        XCTAssertEqual(plan341GB.streamedDenseReadAheadDepth, 2)
        XCTAssertEqual(plan341GB.streamedHeadReadAheadDepth, 2)
        XCTAssertEqual(
            plan341GB.denseStreamBytes,
            census.globalNormStreamBytes + 2 * census.maxLayerDenseStreamBytes)
        if case .streamed(let rows) = plan341GB.headMode {
            XCTAssertGreaterThanOrEqual(rows, 1)
            XCTAssertEqual(
                plan341GB.headBufferBytes,
                try census.headBufferBytes(
                    headMode: .streamed(windowRows: rows),
                    streamedHeadReadAheadDepth: plan341GB.streamedHeadReadAheadDepth))
        } else {
            XCTFail("expected streamed head on 3.41 GB budget")
        }
        XCTAssertFalse(plan341GB.isFullResidency)
        XCTAssertGreaterThanOrEqual(plan341GB.expertSlabWidth, 6)
        XCTAssertLessThan(plan341GB.expertSlabWidth, 384)
        XCTAssertLessThanOrEqual(plan341GB.requiredBytes, 3_410_000_000)

        // 3. Rung 3 — tight resident-dense budget (7.6 GB, between Rung 3 ~7.46 GB and Rung 2 ~7.86 GB):
        //    resident dense streams + streamed Q5_K head + SLRU.
        let plan76GB = try DeepSeekV41GGMLMemoryPlan.plan(
            census: census, budgetBytes: 7_600_000_000,
            plannedPositions: positions, policy: policy)
        XCTAssertEqual(plan76GB.rung, .residentDenseStreamedHeadSLRU)
        XCTAssertTrue(plan76GB.residentDenseStreams)
        XCTAssertEqual(plan76GB.streamedDenseReadAheadDepth, 0)
        XCTAssertEqual(
            plan76GB.denseStreamBytes,
            census.layerDenseStreamBytes + census.globalNormStreamBytes)
        if case .streamed(let rows) = plan76GB.headMode {
            XCTAssertGreaterThanOrEqual(rows, 1)
            XCTAssertEqual(
                plan76GB.headBufferBytes,
                try census.headBufferBytes(
                    headMode: .streamed(windowRows: rows),
                    streamedHeadReadAheadDepth: plan76GB.streamedHeadReadAheadDepth))
        } else {
            XCTFail("expected streamed head on 7.6 GB budget")
        }
        XCTAssertFalse(plan76GB.isFullResidency)
        XCTAssertGreaterThanOrEqual(plan76GB.expertSlabWidth, 6)
        XCTAssertLessThan(plan76GB.expertSlabWidth, 384)
        XCTAssertLessThanOrEqual(plan76GB.requiredBytes, 7_600_000_000)

        // 4. Rung 2 — 8 GB / 24 GB / 36 GB / 64 GB budgets: resident dense + resident head + widening SLRU.
        let plan8GB = try DeepSeekV41GGMLMemoryPlan.plan(
            census: census, budgetBytes: 8_000_000_000,
            plannedPositions: positions, policy: policy)
        let plan24GB = try DeepSeekV41GGMLMemoryPlan.plan(
            census: census, budgetBytes: 24_000_000_000,
            plannedPositions: positions, policy: policy)
        let plan36GB = try DeepSeekV41GGMLMemoryPlan.plan(
            census: census, budgetBytes: 36_000_000_000,
            plannedPositions: positions, policy: policy)
        let plan64GB = try DeepSeekV41GGMLMemoryPlan.plan(
            census: census, budgetBytes: 64_000_000_000,
            plannedPositions: positions, policy: policy)

        for (budget, p) in [
            (UInt64(8_000_000_000), plan8GB),
            (UInt64(24_000_000_000), plan24GB),
            (UInt64(36_000_000_000), plan36GB),
            (UInt64(64_000_000_000), plan64GB),
        ] {
            XCTAssertEqual(p.rung, .residentDenseResidentHeadSLRU)
            XCTAssertTrue(p.residentDenseStreams)
            XCTAssertEqual(p.headMode, .resident)
            XCTAssertEqual(p.headBufferBytes, census.headBufferBytes)
            XCTAssertFalse(p.isFullResidency)
            XCTAssertGreaterThanOrEqual(p.expertSlabWidth, 6)
            XCTAssertLessThan(p.expertSlabWidth, 384)
            XCTAssertLessThanOrEqual(p.requiredBytes, budget)
        }
        XCTAssertGreaterThan(plan24GB.expertSlabWidth, plan8GB.expertSlabWidth)
        XCTAssertGreaterThan(plan36GB.expertSlabWidth, plan24GB.expertSlabWidth)
        XCTAssertGreaterThan(plan64GB.expertSlabWidth, plan36GB.expertSlabWidth)

        // 5. Rung 1 — 192 GB Mac budget: automatic full residency (`width == 384`, `preloadFullResidency == true`)!
        let plan192GB = try DeepSeekV41GGMLMemoryPlan.plan(
            census: census, budgetBytes: 192_000_000_000,
            plannedPositions: positions, policy: policy)
        XCTAssertEqual(plan192GB.rung, .fullResidency)
        XCTAssertTrue(plan192GB.residentDenseStreams)
        XCTAssertTrue(plan192GB.isFullResidency)
        XCTAssertTrue(plan192GB.preloadFullResidency)
        XCTAssertEqual(plan192GB.expertSlabWidth, 384)
        XCTAssertEqual(plan192GB.headMode, .resident)
        XCTAssertEqual(plan192GB.initialKVCapacity, positions)
        XCTAssertLessThanOrEqual(plan192GB.requiredBytes, 192_000_000_000)
    }

    func testMemoryPlanEnforcesMaxBufferLengthResidencyCeilingIndexerTransientsAndFloorInvariants() throws {
        let census = realV41_40L_IQ1M_Census()

        // 1. `maxBufferBytes` capping expert slab width below 384 (still resident dense + resident head).
        // `layer39` stride is 9,863,168 B; 1 GiB allows `107` slots (< 384), while head (455 MB) fits!
        let cap1GiBPolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "Cap1GiB",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 1 << 30,
            nonWeightGPUReserveBytes: 256 << 20)
        let cappedResident = try DeepSeekV41GGMLMemoryPlan.plan(
            census: census, budgetBytes: 192_000_000_000,
            plannedPositions: 1_024, policy: cap1GiBPolicy)
        XCTAssertEqual(cappedResident.expertSlabWidth, Int((1 << 30) / 9_863_168))
        XCTAssertFalse(cappedResident.isFullResidency)
        XCTAssertEqual(cappedResident.rung, .residentDenseResidentHeadSLRU)
        XCTAssertEqual(cappedResident.headMode, .resident)

        // 2. `maxBufferBytes < headBufferBytes` (300 MB > 252.6 MB max dense stream, < 455 MB head):
        //    automatically degrades head to `.streamed(windowRows:)` (Rung 3)!
        let cap300MBPolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "Cap300MB",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 300_000_000,
            nonWeightGPUReserveBytes: 256 << 20)
        let cappedStreamed = try DeepSeekV41GGMLMemoryPlan.plan(
            census: census, budgetBytes: 192_000_000_000,
            plannedPositions: 1_024, policy: cap300MBPolicy)
        XCTAssertEqual(cappedStreamed.rung, .residentDenseStreamedHeadSLRU)
        XCTAssertTrue(cappedStreamed.residentDenseStreams)
        if case .streamed(let rows) = cappedStreamed.headMode {
            XCTAssertLessThanOrEqual(UInt64(rows) * census.headRowBytes, 300_000_000)
            XCTAssertEqual(
                cappedStreamed.headBufferBytes,
                try census.headBufferBytes(
                    headMode: .streamed(windowRows: rows),
                    streamedHeadReadAheadDepth: cappedStreamed.streamedHeadReadAheadDepth))
            XCTAssertLessThan(cappedStreamed.headBufferBytes, census.headBufferBytes)
        } else {
            XCTFail("expected streamed head when maxBufferBytes < headBufferBytes")
        }

        // 3. Single dense stream exceeding `maxBufferBytes` refuses cleanly (`declared < minimum`).
        let belowDensePolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "BelowDense",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 100_000_000, // < 252.6 MB layer14 dense stream
            nonWeightGPUReserveBytes: 256 << 20)
        XCTAssertThrowsError(
            try DeepSeekV41GGMLMemoryPlan.plan(
                census: census, budgetBytes: 192_000_000_000,
                plannedPositions: 1_024, policy: belowDensePolicy)
        ) { err in
            guard case RunError.budgetBelowMinimum(let declared, let minimum, let model) = err else {
                return XCTFail("expected RunError.budgetBelowMinimum, got \(err)")
            }
            XCTAssertLessThan(declared, minimum)
            XCTAssertEqual(model, .deepseekV41Flash)
        }

        // 4. Single compressed KV buffer exceeding `maxBufferBytes` refuses cleanly.
        // At 1,048,576 positions, layer 20 (`ratio = 1`) compKVCache = 1,048,576 * 512 * 4 = 2 GiB.
        let belowKVPolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "BelowKV",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 1_000_000_000,
            nonWeightGPUReserveBytes: 256 << 20)
        XCTAssertThrowsError(
            try DeepSeekV41GGMLMemoryPlan.plan(
                census: census, budgetBytes: 192_000_000_000,
                plannedPositions: 1_048_576, policy: belowKVPolicy)
        ) { err in
            guard case RunError.promptNotSupported = err else {
                return XCTFail("expected RunError.promptNotSupported when KV exceeds maxBufferLength, got \(err)")
            }
        }

        // 5. Expert slab floor exceeding `maxBufferBytes` refuses cleanly (`declared < minimum`).
        var smallDenseCensus = census
        smallDenseCensus.layerDenseStreamBytes = 40 * (1 << 20)
        smallDenseCensus.maxLayerDenseStreamBytes = 1 << 20
        let belowExpertFloorPolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "BelowExpertFloor",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 3 * 9_863_168, // < 6 * 9.86 MB
            nonWeightGPUReserveBytes: 256 << 20)
        XCTAssertThrowsError(
            try DeepSeekV41GGMLMemoryPlan.plan(
                census: smallDenseCensus, budgetBytes: 192_000_000_000,
                plannedPositions: 1_024, policy: belowExpertFloorPolicy)
        ) { err in
            guard case RunError.budgetBelowMinimum(let declared, let minimum, _) = err else {
                return XCTFail("expected RunError.budgetBelowMinimum, got \(err)")
            }
            XCTAssertLessThan(declared, minimum)
        }

        // 6. GPU `residencyCeilingBytes` tighter than declared budget bounds rung & slab width strictly.
        let residencyPolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "ResidencyBounded",
            residencyCeilingBytes: 3_410_000_000,
            maximumBufferBytes: 4 * (1 << 30),
            nonWeightGPUReserveBytes: 256 << 20)
        let resPlan = try DeepSeekV41GGMLMemoryPlan.plan(
            census: census, budgetBytes: 192_000_000_000,
            plannedPositions: 2_048, policy: residencyPolicy)
        XCTAssertEqual(resPlan.effectiveBudgetBytes, 3_410_000_000)
        XCTAssertEqual(resPlan.rung, .streamedDenseStreamedHeadSLRU)
        XCTAssertLessThanOrEqual(resPlan.requiredBytes, 3_410_000_000)

        // 7. `statedPrefillPassTokens > 1` is honored in `minimumFloorBytes` so `declared < minimum`.
        let statedPassPolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "StatedPass64",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 4 * (1 << 30),
            nonWeightGPUReserveBytes: 256 << 20,
            statedPrefillPassTokens: 64)
        let floorPass1 = try DeepSeekV41GGMLMemoryPlan.minimumFloorBytes(
            census: census, plannedPositions: 4_096,
            policy: DeepSeekV41GGMLMemoryPolicy(residencyCeilingBytes: nil, maximumBufferBytes: 4 * (1 << 30)))
        let floorPass64 = try DeepSeekV41GGMLMemoryPlan.minimumFloorBytes(
            census: census, plannedPositions: 4_096, policy: statedPassPolicy)
        XCTAssertGreaterThan(floorPass64, floorPass1)
        let betweenBudget = (floorPass1 + floorPass64) / 2
        XCTAssertThrowsError(
            try DeepSeekV41GGMLMemoryPlan.plan(
                census: census, budgetBytes: betweenBudget,
                plannedPositions: 4_096, policy: statedPassPolicy)
        ) { err in
            guard case RunError.budgetBelowMinimum(let declared, let minimum, _) = err else {
                return XCTFail("expected RunError.budgetBelowMinimum, got \(err)")
            }
            XCTAssertEqual(declared, betweenBudget)
            XCTAssertEqual(minimum, floorPass64)
            XCTAssertLessThan(declared, minimum)
        }

        // 8. Indexer transient buffers (`scoresBuf` + `rawScores` + `idxs`/`offs`/`counts`) scale with `T * nComp`.
        let shortTransient = try census.transientStepBytes(
            prefillPassTokens: 64, plannedPositions: 128,
            residentDenseStreams: true, headMode: .resident)
        let longTransient = try census.transientStepBytes(
            prefillPassTokens: 64, plannedPositions: 65_536,
            residentDenseStreams: true, headMode: .resident)
        XCTAssertGreaterThan(longTransient, shortTransient)
        // Streamed-dense reusable slots price exact `depth * maxLayerDenseStreamBytes` in denseStreamBytes,
        // and streamed-head reusable slots price exact `depth * pageAligned(rows * headRowBytes)` in headBufferBytes.
        let denseDepth1 = try census.denseStreamBytes(
            residentDenseStreams: false, streamedDenseReadAheadDepth: 1)
        let denseDepth2 = try census.denseStreamBytes(
            residentDenseStreams: false, streamedDenseReadAheadDepth: 2)
        XCTAssertEqual(denseDepth1, census.globalNormStreamBytes + census.maxLayerDenseStreamBytes)
        XCTAssertEqual(denseDepth2 - denseDepth1, census.maxLayerDenseStreamBytes)
        let headDepth1 = try census.headBufferBytes(
            headMode: .streamed(windowRows: 16_384), streamedHeadReadAheadDepth: 1)
        let headDepth2 = try census.headBufferBytes(
            headMode: .streamed(windowRows: 16_384), streamedHeadReadAheadDepth: 2)
        XCTAssertEqual(headDepth2, 2 * headDepth1)
        // When windowRows >= vocabularySize there is only 1 window, so depth stays 1.
        XCTAssertEqual(
            try census.headBufferBytes(
                headMode: .streamed(windowRows: census.vocabularySize),
                streamedHeadReadAheadDepth: 2),
            try census.headBufferBytes(
                headMode: .streamed(windowRows: census.vocabularySize),
                streamedHeadReadAheadDepth: 1))

        // Depth-2 pricing and clean depth-1 fallback on tighter budgets (`<= 3.41 GB` vs near-floor).
        let floorBudget = try DeepSeekV41GGMLMemoryPlan.minimumFloorBytes(
            census: census, plannedPositions: 4_096,
            policy: DeepSeekV41GGMLMemoryPolicy(residencyCeilingBytes: nil, maximumBufferBytes: 4 * (1 << 30)))
        let floorPlan = try DeepSeekV41GGMLMemoryPlan.plan(
            census: census, budgetBytes: floorBudget, plannedPositions: 4_096,
            policy: DeepSeekV41GGMLMemoryPolicy(residencyCeilingBytes: nil, maximumBufferBytes: 4 * (1 << 30)))
        XCTAssertEqual(floorPlan.rung, .streamedDenseStreamedHeadSLRU)
        XCTAssertEqual(floorPlan.streamedDenseReadAheadDepth, 1)
        XCTAssertEqual(floorPlan.streamedHeadReadAheadDepth, 1)
        XCTAssertLessThanOrEqual(floorPlan.requiredBytes, floorBudget)

        // Budget that fits depth-1 dense (above floor, below depth-2 dense).
        let midTightBudget = floorBudget + 100_000_000
        let midTightPlan = try DeepSeekV41GGMLMemoryPlan.plan(
            census: census, budgetBytes: midTightBudget, plannedPositions: 4_096,
            policy: DeepSeekV41GGMLMemoryPolicy(residencyCeilingBytes: nil, maximumBufferBytes: 4 * (1 << 30)))
        XCTAssertEqual(midTightPlan.rung, .streamedDenseStreamedHeadSLRU)
        XCTAssertEqual(midTightPlan.streamedDenseReadAheadDepth, 1)
        XCTAssertLessThanOrEqual(midTightPlan.requiredBytes, midTightBudget)

        // 3.41 GB budget fits depth-2 dense AND depth-2 head with >= 6 expert slots.
        let plan341 = try DeepSeekV41GGMLMemoryPlan.plan(
            census: census, budgetBytes: 3_410_000_000, plannedPositions: 4_096,
            policy: DeepSeekV41GGMLMemoryPolicy(residencyCeilingBytes: nil, maximumBufferBytes: 4 * (1 << 30)))
        XCTAssertEqual(plan341.rung, .streamedDenseStreamedHeadSLRU)
        XCTAssertEqual(plan341.streamedDenseReadAheadDepth, 2)
        XCTAssertEqual(plan341.streamedHeadReadAheadDepth, 2)
        XCTAssertGreaterThanOrEqual(plan341.expertSlabWidth, 6)
        XCTAssertLessThanOrEqual(plan341.requiredBytes, 3_410_000_000)

        // 8b. Single-token (`prefillPassTokens == 1`) transient pricing covers ALL `engramLayerCount`
        //     Engram layers simultaneously preloaded by `forwardSingleTokenFullResidency`.
        var noEngramCensus = census
        noEngramCensus.engramLayerCount = 0
        var oneEngramCensus = census
        oneEngramCensus.engramLayerCount = 1
        let t1NoEngram = try noEngramCensus.transientStepBytes(
            prefillPassTokens: 1, plannedPositions: 1,
            residentDenseStreams: true, headMode: .resident)
        let t1OneEngram = try oneEngramCensus.transientStepBytes(
            prefillPassTokens: 1, plannedPositions: 1,
            residentDenseStreams: true, headMode: .resident)
        let t1AllEngram = try census.transientStepBytes(
            prefillPassTokens: 1, plannedPositions: 1,
            residentDenseStreams: true, headMode: .resident)
        let singleLayerEngramT1 = t1OneEngram - t1NoEngram
        XCTAssertGreaterThan(singleLayerEngramT1, 0)
        XCTAssertEqual(
            t1AllEngram - t1NoEngram,
            UInt64(census.engramLayerCount) * singleLayerEngramT1,
            "transientStepBytes(prefillPassTokens: 1) must price all engramLayerCount layers simultaneously")

        // 9. Planned positions exceeding `maximumPositionCount` refuses cleanly.
        XCTAssertThrowsError(
            try DeepSeekV41GGMLMemoryPlan.plan(
                census: census, budgetBytes: 192_000_000_000,
                plannedPositions: census.maximumPositionCount + 1,
                policy: DeepSeekV41GGMLMemoryPolicy(residencyCeilingBytes: nil))
        ) { err in
            guard case RunError.promptNotSupported = err else {
                return XCTFail("expected RunError.promptNotSupported, got \(err)")
            }
        }

        // 10. Overflow-safe arithmetic refuses overflowing strides cleanly.
        var overflowCensus = census
        overflowCensus.expertBundleStridesByLayer = [UInt64.max / 2, UInt64.max / 2, UInt64.max / 2]
        XCTAssertThrowsError(
            try DeepSeekV41GGMLMemoryPlan.plan(
                census: overflowCensus, budgetBytes: 192_000_000_000,
                plannedPositions: 64, policy: DeepSeekV41GGMLMemoryPolicy(residencyCeilingBytes: nil))
        ) { err in
            guard case RunError.pinPlanInvalid = err else {
                return XCTFail("expected RunError.pinPlanInvalid on UInt64 overflow, got \(err)")
            }
        }
    }

    // MARK: - 2. End-to-End Synthetic Container Tests (macOS)

    #if os(macOS)
    func testMemoryPlanMatchesLivePassAccountingByteForByteInBothResidentAndStreamedDenseModes() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("accounting-parity")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV41Container(in: workDir)
        let container = try DeepSeekV41GGMLContainer(directory: containerURL)

        // Mode A: Full residency (`residentDenseStreams == true`, `.resident` head, `width == 4`).
        let residentPolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "ExactResident",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            defaultPrefillPassTokens: 4)
        let residentPlan = try DeepSeekV41GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30,
            plannedPositions: 16, policy: residentPolicy)
        XCTAssertEqual(residentPlan.rung, .fullResidency)
        XCTAssertTrue(residentPlan.residentDenseStreams)
        XCTAssertEqual(residentPlan.expertSlabWidth, container.config.routedExpertCount)
        XCTAssertEqual(residentPlan.headMode, .resident)
        XCTAssertEqual(residentPlan.initialKVCapacity, 16)
        XCTAssertEqual(residentPlan.prefillPassTokens, 4)

        let residentPass = try DeepSeekV41GGMLPass(
            container: container, configuration: residentPlan.passConfiguration(), device: device)
        defer { residentPass.shutdown() }
        // Prefill exactly `plan.prefillPassTokens` so Workspace allocates at that exact width.
        _ = try residentPass.forward(tokens: [0, 35, 68, 101], allTokenLogits: false)
        let liveResident = residentPass.memoryAccounting

        XCTAssertEqual(UInt64(liveResident.denseStreamBytes), residentPlan.denseStreamBytes)
        XCTAssertEqual(UInt64(liveResident.expertSlabBytes), residentPlan.expertSlabBytes)
        XCTAssertEqual(UInt64(liveResident.headBufferBytes), residentPlan.headBufferBytes)
        XCTAssertEqual(UInt64(liveResident.stateBufferBytes), residentPlan.stateBufferBytes)
        XCTAssertEqual(UInt64(liveResident.workspaceBytes), residentPlan.residentWorkspaceBytes)
        XCTAssertEqual(UInt64(liveResident.quantKernelResidentBytes), residentPlan.quantKernelResidentBytes)
        XCTAssertEqual(UInt64(liveResident.totalResidentBytes), residentPlan.totalResidentMetalBytes)

        // Mode B: Streamed-dense + streamed-head + floor SLRU (`residentDenseStreams == false`,
        // `.streamed(windowRows: 64)` head, `width == expertsPerToken`).
        let streamedPolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "ExactStreamed",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            defaultPrefillPassTokens: 4,
            statedPrefillPassTokens: 4,
            streamedHeadWindowRows: 64,
            statedExpertSlabWidth: container.config.expertsPerToken,
            prefersStreamedHead: true,
            prefersStreamedDense: true)
        let streamedPlan = try DeepSeekV41GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30,
            plannedPositions: 16, policy: streamedPolicy)
        XCTAssertEqual(streamedPlan.rung, .streamedDenseStreamedHeadSLRU)
        XCTAssertFalse(streamedPlan.residentDenseStreams)
        XCTAssertEqual(streamedPlan.headMode, .streamed(windowRows: 64))
        XCTAssertEqual(streamedPlan.streamedDenseReadAheadDepth, 2)
        XCTAssertEqual(streamedPlan.streamedHeadReadAheadDepth, 2)
        XCTAssertEqual(
            streamedPlan.headBufferBytes,
            UInt64(try container.headWindowByteCount(windowRows: 64) * 2))
        XCTAssertEqual(streamedPlan.expertSlabWidth, container.config.expertsPerToken)
        XCTAssertLessThan(streamedPlan.denseStreamBytes, residentPlan.denseStreamBytes)

        let streamedPass = try DeepSeekV41GGMLPass(
            container: container, configuration: streamedPlan.passConfiguration(), device: device)
        defer { streamedPass.shutdown() }
        _ = try streamedPass.forward(tokens: [0, 35, 68, 101], allTokenLogits: false)
        let liveStreamed = streamedPass.memoryAccounting

        XCTAssertEqual(UInt64(liveStreamed.denseStreamBytes), streamedPlan.denseStreamBytes)
        XCTAssertEqual(UInt64(liveStreamed.expertSlabBytes), streamedPlan.expertSlabBytes)
        XCTAssertEqual(UInt64(liveStreamed.headBufferBytes), streamedPlan.headBufferBytes)
        XCTAssertEqual(UInt64(liveStreamed.stateBufferBytes), streamedPlan.stateBufferBytes)
        XCTAssertEqual(UInt64(liveStreamed.workspaceBytes), streamedPlan.residentWorkspaceBytes)
        XCTAssertEqual(UInt64(liveStreamed.quantKernelResidentBytes), streamedPlan.quantKernelResidentBytes)
        XCTAssertEqual(UInt64(liveStreamed.totalResidentBytes), streamedPlan.totalResidentMetalBytes)

        // Streamed experts bring the buffers of the gap filler and the default guesses, full
        // residency does not.
        let census = try DeepSeekV41GGMLMemoryCensus(container: container)
        let filler = UInt64(DeepSeekV41GGMLPass.Configuration.defaultGapFillerBytes(streamsExperts: true))
        XCTAssertGreaterThan(filler, 0)
        let c = container.config
        func guessBytes(_ guesses: Int) -> UInt64 {
            UInt64(DeepSeekV41GGMLPass.Configuration.expertGuessBytes(
                guessesPerLayer: guesses, expertsPerToken: c.expertsPerToken,
                expertCount: c.routedExpertCount))
        }
        let defaultGuesses = DeepSeekV41GGMLPass.Configuration.defaultExpertGuessesPerLayer
        XCTAssertEqual(streamedPlan.expertGuessesPerLayer, defaultGuesses)
        XCTAssertEqual(
            streamedPlan.residentWorkspaceBytes,
            try census.residentWorkspaceBytes(prefillPassTokens: 4) + filler + guessBytes(defaultGuesses))
        XCTAssertEqual(
            residentPlan.residentWorkspaceBytes, try census.residentWorkspaceBytes(prefillPassTokens: 4))

        // To the byte: a budget that just holds full residency gets it, and one byte less gives
        // the widest slab that still leaves room for those buffers.
        var policy = residentPolicy
        policy.statedPrefillPassTokens = 4
        func plan(_ budget: UInt64) throws -> DeepSeekV41GGMLMemoryPlan {
            try DeepSeekV41GGMLMemoryPlan.plan(
                container: container, budgetBytes: budget, plannedPositions: 16, policy: policy)
        }
        XCTAssertEqual(try plan(residentPlan.requiredBytes).rung, .fullResidency)

        // Guesses are priced to the byte, and only where experts are streamed.
        for guesses in 0...2 {
            var guessing = streamedPolicy
            guessing.expertGuessesPerLayer = guesses
            let guessPlan = try DeepSeekV41GGMLMemoryPlan.plan(
                container: container, budgetBytes: 1 << 30, plannedPositions: 16, policy: guessing)
            XCTAssertEqual(guessBytes(guesses) > 0, guesses > 0)
            XCTAssertEqual(
                guessPlan.requiredBytes + guessBytes(defaultGuesses),
                streamedPlan.requiredBytes + guessBytes(guesses))
            XCTAssertEqual(guessPlan.passConfiguration().expertGuessesPerLayer, guesses)
            let pass = try DeepSeekV41GGMLPass(
                container: container, configuration: guessPlan.passConfiguration(), device: device)
            defer { pass.shutdown() }
            _ = try pass.forward(tokens: [0, 35, 68, 101], allTokenLogits: false)
            _ = try pass.decode(token: 0)
            XCTAssertEqual(
                UInt64(pass.memoryAccounting.totalResidentBytes), guessPlan.totalResidentMetalBytes)
            // A budget short of them by a byte gives up a slot, never the budget.
            guessing = policy
            guessing.expertGuessesPerLayer = guesses
            let wide = try DeepSeekV41GGMLMemoryPlan.plan(
                container: container, budgetBytes: residentPlan.requiredBytes - 1,
                plannedPositions: 16, policy: guessing)
            let short = try DeepSeekV41GGMLMemoryPlan.plan(
                container: container, budgetBytes: wide.requiredBytes - 1,
                plannedPositions: 16, policy: guessing)
            XCTAssertEqual(short.expertSlabWidth, wide.expertSlabWidth - 1)
            XCTAssertEqual(
                try DeepSeekV41GGMLMemoryPlan.plan(
                    container: container, budgetBytes: 1 << 30, plannedPositions: 16, policy: guessing
                ).residentWorkspaceBytes,
                residentPlan.residentWorkspaceBytes)
        }
        let widest = try plan(residentPlan.requiredBytes - 1)
        XCTAssertEqual(widest.rung, .residentDenseResidentHeadSLRU)
        XCTAssertEqual(widest.expertSlabWidth, container.config.routedExpertCount - 1)
        XCTAssertEqual(try plan(widest.requiredBytes).expertSlabWidth, widest.expertSlabWidth)
        let narrower = try plan(widest.requiredBytes - 1)
        XCTAssertEqual(narrower.expertSlabWidth, widest.expertSlabWidth - 1)
        XCTAssertLessThan(narrower.requiredBytes, widest.requiredBytes)
    }

    /// Guesses take no slot of the expert cache in the real container's plans.
    func testGuessesLeaveTheExpertCacheAsWideOnRealV41_40L_IQ1M_Census() throws {
        let census = realV41_40L_IQ1M_Census()
        for budget: UInt64 in [3_410_000_000, 14_500_000_000] {
            let plans = try (0...2).map { guesses in
                try DeepSeekV41GGMLMemoryPlan.plan(
                    census: census, budgetBytes: budget, plannedPositions: 4_096,
                    policy: DeepSeekV41GGMLMemoryPolicy(
                        name: "Mac64", physicalMemoryBytes: 64 << 30, maximumBufferBytes: 8 << 30,
                        expertGuessesPerLayer: guesses))
            }
            XCTAssertEqual(Set(plans.map(\.expertSlabWidth)).count, 1)
            XCTAssertEqual(plans.map { $0.requiredBytes - plans[0].requiredBytes }, [0, 48, 48])
            XCTAssertTrue(plans.allSatisfy { $0.requiredBytes <= budget })
        }
    }

    func testRunnerFacadeStreamingMatchesFloat64ReferenceTokenForToken() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("facade-parity")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV41Container(in: workDir)
        let container = try DeepSeekV41GGMLContainer(directory: containerURL)

        // Prompt spans sliding_window (6) + encoder ratio-2 groups + decoder candidate blocks.
        let prompt = [0, 35, 68, 101, 134, 167, 200, 42]
        let maxNew = 5
        let ref = try DeepSeekV41GGMLReference(container: container)
        var refState = ref.makeState()
        var refTokens: [Int] = []
        var refOut = try ref.forward(tokens: prompt, state: &refState, allTokenLogits: false)
        refTokens.append(refOut.lastTokenArgmax)
        for _ in 1..<maxNew {
            refOut = try ref.decode(token: refTokens.last!, state: &refState)
            refTokens.append(refOut.lastTokenArgmax)
        }

        let policy = DeepSeekV41GGMLMemoryPolicy(
            name: "MacTest",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 128 << 20,
            defaultPrefillPassTokens: 3)
        let runner = DeepSeekV41GGMLDecodeRunner(
            policy: policy,
            sampling: .greedy,
            stopTokenIDs: [1],
            decodesTokenText: true,
            device: device)

        XCTAssertFalse(runner.capabilities.requiresMLX)
        XCTAssertTrue(runner.capabilities.acceptsTextPrompts)
        XCTAssertEqual(runner.capabilities.model, .deepseekV41Flash)

        let request = RunRequest(
            model: .deepseekV41Flash,
            artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt),
            memoryBudgetBytes: 1 << 30,
            maximumNewTokens: maxNew,
            workingDirectory: workDir)

        let session = try runner.start(request)
        let outcome = await collect(session)

        XCTAssertNil(outcome.error, "unexpected error: \(String(describing: outcome.error))")
        XCTAssertFalse(outcome.cancelled)
        XCTAssertEqual(outcome.accepted.count, 1)
        XCTAssertEqual(outcome.accepted[0].model, .deepseekV41Flash)
        XCTAssertEqual(outcome.accepted[0].residency?.plan, DeepSeekV41GGMLMemoryRung.fullResidency.rawValue)
        XCTAssertEqual(outcome.tokens.map(\.tokenID), refTokens)
        XCTAssertEqual(outcome.tokens.first?.isPrefillToken, true)
        XCTAssertTrue(outcome.tokens.dropFirst().allSatisfy { !$0.isPrefillToken })

        let summary = try XCTUnwrap(outcome.summary)
        XCTAssertEqual(summary.tokenIDs, refTokens)
        XCTAssertEqual(summary.finishReason, "length")
        XCTAssertEqual(summary.decodePass?.pass, .native)
        XCTAssertEqual(summary.finalTelemetry.mlxActiveBytes, 0)
        XCTAssertEqual(summary.finalTelemetry.mlxCacheBytes, 0)
        XCTAssertEqual(summary.finalTelemetry.mlxPeakBytes, 0)
        XCTAssertNotNil(summary.logitsDigest)
        XCTAssertTrue(summary.logitsDigest?.isValid == true)
        XCTAssertNotNil(summary.finalTelemetry.instrumentation?.expert)

        // Also verify `.text` prompt path through `DeepSeekV4Vocabulary`.
        let textRequest = RunRequest(
            model: .deepseekV41Flash,
            artifact: ArtifactReference(root: containerURL),
            prompt: .text("hello"),
            memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 2,
            workingDirectory: workDir)
        let textOutcome = await collect(try runner.start(textRequest))
        XCTAssertNil(textOutcome.error)
        XCTAssertEqual(textOutcome.tokens.count, 2)
    }

    func testTightStreamedDenseStreamedHeadFloorSLRUMatchesFullResidencyBitIdentically() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("tight-vs-full")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV41Container(in: workDir)
        let container = try DeepSeekV41GGMLContainer(directory: containerURL)

        let prompt = [0, 35, 68, 101, 134, 167, 200, 42]
        let maxNew = 5
        let positions = prompt.count + maxNew - 1

        // Arm A: Rung 1 full residency (`residentDenseStreams == true`, `.resident` head, `width == 4`).
        let fullPolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "FullResidency",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            defaultPrefillPassTokens: 8,
            statedPrefillPassTokens: 8)
        let fullPlan = try DeepSeekV41GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30,
            plannedPositions: positions, policy: fullPolicy)
        XCTAssertEqual(fullPlan.rung, .fullResidency)
        XCTAssertTrue(fullPlan.residentDenseStreams)
        XCTAssertTrue(fullPlan.isFullResidency)
        XCTAssertEqual(fullPlan.expertSlabWidth, 4)
        XCTAssertEqual(fullPlan.headMode, .resident)

        // Arm B: Exact tight budget that automatically forces Rung 4
        // (`residentDenseStreams == false`, `.streamed(windowRows: 64)` head, `width == 2 == expertsPerToken`).
        let tightPolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "TightRung4",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            defaultPrefillPassTokens: 8,
            statedPrefillPassTokens: 8,
            streamedHeadWindowRows: 64,
            mapsCleanResidentWeights: false)
        var probePolicy = tightPolicy
        probePolicy.statedExpertSlabWidth = container.config.expertsPerToken
        probePolicy.prefersStreamedDense = true
        probePolicy.prefersStreamedHead = true
        let exactRung4Plan = try DeepSeekV41GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30,
            plannedPositions: positions, policy: probePolicy)
        let tightBudget = exactRung4Plan.requiredBytes

        let tightPlan = try DeepSeekV41GGMLMemoryPlan.plan(
            container: container, budgetBytes: tightBudget,
            plannedPositions: positions, policy: tightPolicy)
        XCTAssertEqual(tightPlan.rung, .streamedDenseStreamedHeadSLRU)
        XCTAssertFalse(tightPlan.residentDenseStreams)
        XCTAssertFalse(tightPlan.isFullResidency)
        XCTAssertEqual(tightPlan.expertSlabWidth, container.config.expertsPerToken)
        XCTAssertEqual(tightPlan.streamedDenseReadAheadDepth, 2)
        XCTAssertEqual(tightPlan.streamedHeadReadAheadDepth, 2)
        XCTAssertEqual(
            tightPlan.headBufferBytes,
            UInt64(try container.headWindowByteCount(windowRows: 64) * 2))
        XCTAssertEqual(tightPlan.headMode, .streamed(windowRows: 64))
        XCTAssertEqual(tightPlan.prefillPassTokens, fullPlan.prefillPassTokens)

        // Also verify depth-1 fallback budget matches live pass accounting and full-residency bits!
        let floorBudget = try DeepSeekV41GGMLMemoryPlan.minimumFloorBytes(
            census: try DeepSeekV41GGMLMemoryCensus(container: container),
            plannedPositions: positions,
            policy: probePolicy)
        let depth1Plan = try DeepSeekV41GGMLMemoryPlan.plan(
            container: container, budgetBytes: floorBudget,
            plannedPositions: positions, policy: probePolicy)
        XCTAssertEqual(depth1Plan.rung, .streamedDenseStreamedHeadSLRU)
        XCTAssertEqual(depth1Plan.streamedDenseReadAheadDepth, 1)
        XCTAssertEqual(depth1Plan.streamedHeadReadAheadDepth, 1)
        XCTAssertLessThanOrEqual(depth1Plan.requiredBytes, floorBudget)
        let depth1Session = try DeepSeekV41GGMLSession(
            container: container, plan: depth1Plan, device: device, stopTokenIDs: [1])
        defer { depth1Session.shutdown() }
        let depth1Turn = try depth1Session.generate(
            inputTokenIDs: prompt, maxNewTokens: maxNew, sampling: .greedy)
        XCTAssertEqual(
            UInt64(depth1Session.pass.memoryAccounting.totalResidentBytes),
            depth1Plan.totalResidentMetalBytes)

        // Direct session comparison: bit-identical tokens AND bit-identical float32 logits!
        let fullSession = try DeepSeekV41GGMLSession(
            container: container, plan: fullPlan, device: device, stopTokenIDs: [1])
        defer { fullSession.shutdown() }
        let fullTurn = try fullSession.generate(
            inputTokenIDs: prompt, maxNewTokens: maxNew, sampling: .greedy)

        let tightSession = try DeepSeekV41GGMLSession(
            container: container, plan: tightPlan, device: device, stopTokenIDs: [1])
        defer { tightSession.shutdown() }
        let tightTurn = try tightSession.generate(
            inputTokenIDs: prompt, maxNewTokens: maxNew, sampling: .greedy)

        XCTAssertEqual(tightTurn.generatedTokenIDs, fullTurn.generatedTokenIDs)
        XCTAssertEqual(tightTurn.lastLogitsDigest, fullTurn.lastLogitsDigest)
        XCTAssertEqual(
            tightTurn.lastTokenLogits.map(\.bitPattern),
            fullTurn.lastTokenLogits.map(\.bitPattern),
            "DECISIONS.md #4: tight streamed-dense + streamed-head + floor SLRU must match full residency bit-for-bit")
        XCTAssertEqual(depth1Turn.generatedTokenIDs, fullTurn.generatedTokenIDs)
        XCTAssertEqual(depth1Turn.lastLogitsDigest, fullTurn.lastLogitsDigest)
        XCTAssertEqual(
            depth1Turn.lastTokenLogits.map(\.bitPattern),
            fullTurn.lastTokenLogits.map(\.bitPattern),
            "DECISIONS.md #4: depth-1 fallback streamed-dense + streamed-head must match full residency bit-for-bit")

        // Also verify through `RunnerFacade` end-to-end.
        let fullRunner = DeepSeekV41GGMLDecodeRunner(
            policy: fullPolicy, stopTokenIDs: [1], device: device)
        let tightRunner = DeepSeekV41GGMLDecodeRunner(
            policy: tightPolicy, stopTokenIDs: [1], device: device)

        let fullOutcome = await collect(try fullRunner.start(RunRequest(
            model: .deepseekV41Flash, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: maxNew, workingDirectory: workDir)))
        let tightOutcome = await collect(try tightRunner.start(RunRequest(
            model: .deepseekV41Flash, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt), memoryBudgetBytes: tightBudget,
            maximumNewTokens: maxNew, workingDirectory: workDir)))

        XCTAssertNil(fullOutcome.error)
        XCTAssertNil(tightOutcome.error)
        XCTAssertEqual(tightOutcome.summary?.tokenIDs, fullOutcome.summary?.tokenIDs)
        XCTAssertEqual(tightOutcome.summary?.logitsDigest, fullOutcome.summary?.logitsDigest)
        XCTAssertEqual(
            tightOutcome.accepted.first?.residency?.plan,
            DeepSeekV41GGMLMemoryRung.streamedDenseStreamedHeadSLRU.rawValue)
        XCTAssertEqual(
            tightOutcome.accepted.first?.residency?.streams.contains("layerDense"), true)
        XCTAssertEqual(
            fullOutcome.accepted.first?.residency?.plan,
            DeepSeekV41GGMLMemoryRung.fullResidency.rawValue)
    }

    func testStopTokensCancellationMaximumPositionCountSeededSamplingAndShutdown() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("lifecycle")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV41Container(in: workDir, contextLength: 8)
        let container = try DeepSeekV41GGMLContainer(directory: containerURL)

        let policy = DeepSeekV41GGMLMemoryPolicy(
            name: "Lifecycle",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20)
        let prompt = [0, 35, 68]

        // 1. Discover first greedy token for deterministic stop-token test.
        let probePlan = try DeepSeekV41GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30, plannedPositions: 8, policy: policy)
        let probeSession = try DeepSeekV41GGMLSession(
            container: container, plan: probePlan, device: device, stopTokenIDs: [1])
        let probeTurn = try probeSession.generate(inputTokenIDs: prompt, maxNewTokens: 4)
        XCTAssertEqual(probeTurn.generatedTokenIDs.count, 4)
        let firstGenerated = probeTurn.generatedTokenIDs[0]

        // 2. Clean `shutdown()`: idempotent, drops resident buffers to 0, rejects further calls.
        probeSession.shutdown()
        probeSession.shutdown()
        XCTAssertTrue(probeSession.isShutDown)
        XCTAssertEqual(probeSession.pass.memoryAccounting.totalResidentBytes, 0)
        XCTAssertThrowsError(try probeSession.generate(inputTokenIDs: prompt, maxNewTokens: 1)) { err in
            guard case DeepSeekV41GGMLPassError.shutDown = err else {
                return XCTFail("expected DeepSeekV41GGMLPassError.shutDown, got \(err)")
            }
        }

        // 3. Stop-token handling via `RunnerFacade`: terminates on token 0 with `eos`.
        let stopRunner = DeepSeekV41GGMLDecodeRunner(
            policy: policy, stopTokenIDs: [firstGenerated], device: device)
        let stopOutcome = await collect(try stopRunner.start(RunRequest(
            model: .deepseekV41Flash, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 5, workingDirectory: workDir)))
        XCTAssertNil(stopOutcome.error)
        XCTAssertEqual(stopOutcome.tokens.map(\.tokenID), [firstGenerated])
        XCTAssertEqual(stopOutcome.summary?.finishReason, "eos")

        // 4. `maximumPositionCount = 8` enforcement: 3 prompt + 7 new -> 9 positions > 8 refused.
        let runner = DeepSeekV41GGMLDecodeRunner(policy: policy, stopTokenIDs: [1], device: device)
        let overflowOutcome = await collect(try runner.start(RunRequest(
            model: .deepseekV41Flash, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 7, workingDirectory: workDir)))
        guard case .some(RunError.promptNotSupported) = overflowOutcome.error else {
            return XCTFail(
                "expected RunError.promptNotSupported past maximumPositionCount, got \(String(describing: overflowOutcome.error))")
        }

        // Exact boundary (3 prompt + 6 new -> 8 positions) succeeds!
        let boundaryOutcome = await collect(try runner.start(RunRequest(
            model: .deepseekV41Flash, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 6, workingDirectory: workDir)))
        XCTAssertNil(boundaryOutcome.error)
        XCTAssertEqual(boundaryOutcome.tokens.count, 6)

        // 5. Cancellation after 2 tokens emits `.cancelled(summary)` with exact prefix.
        // Use a dedicated `contextLength: 128` container with `maximumNewTokens: 100`
        // and no stop tokens so fast GPUs cannot finish the entire generation before
        // the async consumer delivers `cancel()`, and allow in-flight tokens emitted
        // before the worker observes cancellation while asserting exact prefix parity.
        let cancelWorkDir = try makeTempDir("lifecycle-cancel")
        defer { try? FileManager.default.removeItem(at: cancelWorkDir) }
        let cancelContainerURL = try buildSyntheticV41Container(in: cancelWorkDir, contextLength: 128)
        let cancelRunner = DeepSeekV41GGMLDecodeRunner(policy: policy, stopTokenIDs: [], device: device)
        let cancelOutcome = await collect(
            try cancelRunner.start(RunRequest(
                model: .deepseekV41Flash, artifact: ArtifactReference(root: cancelContainerURL),
                prompt: .tokenIDs(prompt), memoryBudgetBytes: 1 << 30,
                maximumNewTokens: 100, workingDirectory: cancelWorkDir)),
            cancelAfterTokens: 2)
        XCTAssertNil(cancelOutcome.error)
        XCTAssertTrue(cancelOutcome.cancelled)
        XCTAssertGreaterThanOrEqual(cancelOutcome.tokens.count, 2)
        XCTAssertLessThan(cancelOutcome.tokens.count, 100)
        XCTAssertEqual(cancelOutcome.summary?.tokenIDs, cancelOutcome.tokens.map(\.tokenID))
        XCTAssertNil(cancelOutcome.summary?.finishReason)
        let cancelPrefixRef = await collect(try cancelRunner.start(RunRequest(
            model: .deepseekV41Flash, artifact: ArtifactReference(root: cancelContainerURL),
            prompt: .tokenIDs(prompt), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: cancelOutcome.tokens.count, workingDirectory: cancelWorkDir)))
        XCTAssertNil(cancelPrefixRef.error)
        XCTAssertEqual(cancelOutcome.summary?.tokenIDs, cancelPrefixRef.tokens.map(\.tokenID))

        // 6. Seeded sampling & repetition penalty determinism.
        let sampling = SamplingParameters(temperature: 0.85, topP: 0.9, seed: 4242)
        let sampledRunner = DeepSeekV41GGMLDecodeRunner(
            policy: policy, sampling: sampling, repetitionPenalty: 1.25,
            stopTokenIDs: [1], device: device)
        let sampleA = await collect(try sampledRunner.start(RunRequest(
            model: .deepseekV41Flash, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 4, workingDirectory: workDir)))
        let sampleB = await collect(try sampledRunner.start(RunRequest(
            model: .deepseekV41Flash, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 4, workingDirectory: workDir)))
        XCTAssertNil(sampleA.error)
        XCTAssertNil(sampleB.error)
        XCTAssertEqual(sampleA.summary?.tokenIDs, sampleB.summary?.tokenIDs)
        XCTAssertEqual(sampleA.summary?.logitsDigest, sampleB.summary?.logitsDigest)
    }

    func testMultiTurnHeldSessionContinuationAndActiveHeldModelStoreExclusivity() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("multi-turn")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV41Container(in: workDir)
        let container = try DeepSeekV41GGMLContainer(directory: containerURL)

        let turn1Prompt = [0, 35, 68]
        let turn2Continuation = [70, 71]
        let turn3Continuation = [72, 73]

        let ref = try DeepSeekV41GGMLReference(container: container)
        var refState = ref.makeState()
        var ref1 = try ref.forward(tokens: turn1Prompt, state: &refState, allTokenLogits: false)
        var refGen1 = [ref1.lastTokenArgmax]
        for _ in 1..<6 {
            ref1 = try ref.decode(token: refGen1.last!, state: &refState)
            let tok = ref1.lastTokenArgmax
            let alreadySeen = refGen1.contains(tok)
            refGen1.append(tok)
            if refGen1.count >= 2 && !alreadySeen {
                break
            }
        }
        let closingID = try XCTUnwrap(refGen1.last)
        XCTAssertFalse(
            refGen1.dropLast().contains(closingID),
            "closingID \(closingID) must not appear earlier in Turn 1 tokens \(refGen1)")

        let key0 = DeepSeekV41GGMLChatHistory.start(template: "v41-ggml-test")
        let key1User = DeepSeekV41GGMLChatHistory.adding(role: "user", text: "u1", to: key0)
        let decodeAnswer: @Sendable ([Int]) -> String = { ids in
            ids.map(String.init).joined(separator: ",")
        }

        let policy = DeepSeekV41GGMLMemoryPolicy(
            name: "MultiTurn",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20)

        // Turn 1: `maxNewTokens = 12` -> `initialKVCapacity = 14`, stops early on `closingID` at 3 tokens!
        let chat1 = DeepSeekV41GGMLChatContext(
            conversationID: "conv-v41-ggml-1",
            historyKeyBeforeUser: key0,
            historyKeyThroughUser: key1User,
            continuationTokenIDs: [],
            decodeAnswer: decodeAnswer)
        let runner1 = DeepSeekV41GGMLDecodeRunner(
            chat: chat1, policy: policy, stopTokenIDs: [closingID], device: device)
        let out1 = await collect(try runner1.start(RunRequest(
            model: .deepseekV41Flash, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(turn1Prompt), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 12, workingDirectory: workDir)))
        XCTAssertNil(out1.error)
        let gen1 = try XCTUnwrap(out1.summary?.tokenIDs)
        XCTAssertEqual(gen1, refGen1)
        XCTAssertEqual(out1.summary?.finishReason, "eos")
        XCTAssertEqual(DeepSeekV41GGMLHeldSessions.heldConversationID, "conv-v41-ggml-1")
        XCTAssertEqual(ActiveHeldModelStore.activeKind, .deepseekV41GGML)

        // Turn 2: `plannedPositions = 5 + 3 + 3 - 1 = 10 <= 14` -> continues held session!
        let key1Assistant = DeepSeekV41GGMLChatHistory.adding(
            role: "assistant", text: decodeAnswer(gen1), to: key1User)
        let key2User = DeepSeekV41GGMLChatHistory.adding(role: "user", text: "u2", to: key1Assistant)
        let chat2 = DeepSeekV41GGMLChatContext(
            conversationID: "conv-v41-ggml-1",
            historyKeyBeforeUser: key1Assistant,
            historyKeyThroughUser: key2User,
            continuationTokenIDs: turn2Continuation,
            decodeAnswer: decodeAnswer)
        let runner2 = DeepSeekV41GGMLDecodeRunner(
            chat: chat2, policy: policy, stopTokenIDs: [1], device: device)
        let fullTranscriptTurn2 = turn1Prompt + gen1 + turn2Continuation
        let out2 = await collect(try runner2.start(RunRequest(
            model: .deepseekV41Flash, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(fullTranscriptTurn2), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 3, workingDirectory: workDir)))
        XCTAssertNil(out2.error)
        let gen2 = try XCTUnwrap(out2.summary?.tokenIDs)
        XCTAssertEqual(gen2.count, 3)
        XCTAssertTrue(
            out2.logs.contains { $0.contains("continued from held V4.1 GGML state") },
            "Turn 2 should continue the warm held V4.1 GGML session: \(out2.logs)")

        let turn2Fed = [refGen1.last!] + turn2Continuation
        var ref2 = try ref.forward(tokens: turn2Fed, state: &refState, allTokenLogits: false)
        var refGen2 = [ref2.lastTokenArgmax]
        for _ in 1..<3 {
            ref2 = try ref.decode(token: refGen2.last!, state: &refState)
            refGen2.append(ref2.lastTokenArgmax)
        }
        XCTAssertEqual(gen2, refGen2)

        // Turn 3: grow `maxNewTokens = 16` past Turn 1's `initialKVCapacity = 14`.
        // Must shut down and recreate at the new plan and report larger `plannedNativeBytes`.
        let key2Assistant = DeepSeekV41GGMLChatHistory.adding(
            role: "assistant", text: decodeAnswer(gen2), to: key2User)
        let key3User = DeepSeekV41GGMLChatHistory.adding(role: "user", text: "u3", to: key2Assistant)
        let chat3 = DeepSeekV41GGMLChatContext(
            conversationID: "conv-v41-ggml-1",
            historyKeyBeforeUser: key2Assistant,
            historyKeyThroughUser: key3User,
            continuationTokenIDs: turn3Continuation,
            decodeAnswer: decodeAnswer)
        let runner3 = DeepSeekV41GGMLDecodeRunner(
            chat: chat3, policy: policy, stopTokenIDs: [1], device: device)
        let fullTranscriptTurn3 = fullTranscriptTurn2 + gen2 + [1] + turn3Continuation
        let out3 = await collect(try runner3.start(RunRequest(
            model: .deepseekV41Flash, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(fullTranscriptTurn3), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 16, workingDirectory: workDir)))
        XCTAssertNil(out3.error)
        XCTAssertTrue(
            out3.logs.contains { $0.contains("prefilled from scratch") },
            "Turn 3 exceeding held initialKVCapacity must recreate cleanly: \(out3.logs)")
        let plannedTurn2 = try XCTUnwrap(out2.summary?.decodePass?.plannedNativeBytes)
        let plannedTurn3 = try XCTUnwrap(out3.summary?.decodePass?.plannedNativeBytes)
        XCTAssertGreaterThan(plannedTurn3, plannedTurn2)

        // Verify `ActiveHeldModelStore` exclusivity:
        // 1. Qwen4GGMLHeldSessions taking/releasing evicts V4.1 GGML without recursion.
        XCTAssertEqual(ActiveHeldModelStore.activeKind, .deepseekV41GGML)
        _ = Qwen4GGMLHeldSessions.take(conversationID: "other-qwen4", artifactKey: "none")
        XCTAssertNil(DeepSeekV41GGMLHeldSessions.heldConversationID)
        XCTAssertEqual(ActiveHeldModelStore.activeKind, .none)

        // 2. Re-hold V4.1 GGML via Turn 1 again, then verify `ActiveHeldModelStore.releaseAll()` drops it.
        let out4 = await collect(try runner1.start(RunRequest(
            model: .deepseekV41Flash, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(turn1Prompt), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 4, workingDirectory: workDir)))
        XCTAssertNil(out4.error)
        XCTAssertEqual(ActiveHeldModelStore.activeKind, .deepseekV41GGML)
        ActiveHeldModelStore.releaseAll()
        XCTAssertNil(DeepSeekV41GGMLHeldSessions.heldConversationID)
        XCTAssertEqual(ActiveHeldModelStore.activeKind, .none)
    }

    func testResidencyCeilingSingleReserveDeductionAndUTF8SafeStreamingDecode() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("residency-and-utf8")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV41Container(in: workDir)
        let container = try DeepSeekV41GGMLContainer(directory: containerURL)

        // 1. Single `nonWeightGPUReserveBytes` deduction when `residencyCeilingBytes` is set.
        let reserve: UInt64 = 128 << 20
        let basePolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "SingleReserveProbe",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: reserve)
        let basePlan = try DeepSeekV41GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30,
            plannedPositions: 4, policy: basePolicy)

        let entryFootprint = ProcessFootprint.current()?.footprintBytes ?? 0
        let entryGPU = NativeGPUResidencyAccounting.currentGPUAllocatedBytes(device: device)
        let entryBaseline = Swift.max(entryFootprint, entryGPU)
        // +32 MiB margin above single-deduction requirement (far smaller than 128 MiB double-deduction).
        var residencyPolicy = basePolicy
        residencyPolicy.residencyCeilingBytes = entryBaseline + basePlan.requiredBytes + (32 << 20)

        let runner = DeepSeekV41GGMLDecodeRunner(
            policy: residencyPolicy,
            stopTokenIDs: [1],
            decodesTokenText: true,
            device: device)
        let out = await collect(try runner.start(RunRequest(
            model: .deepseekV41Flash,
            artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs([0, 35, 68]),
            memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 2,
            workingDirectory: workDir)))
        XCTAssertNil(
            out.error,
            "residencyCeilingBytes must not double-deduct nonWeightGPUReserveBytes: \(String(describing: out.error))")
        XCTAssertEqual(
            out.accepted.first?.residency?.plan,
            DeepSeekV41GGMLMemoryRung.fullResidency.rawValue)

        // 2. Multi-byte UTF-8 safe incremental streaming decode (`中🚀`, 3-byte CJK + 4-byte emoji)
        //    across single-byte tokens with zero U+FFFD corruption.
        let vocabulary = try container.loadVocabulary()
        let utf8Sample = "中🚀"
        let tokenIDs = try vocabulary.encode(utf8Sample)
        XCTAssertEqual(tokenIDs.count, 7) // 3 UTF-8 bytes for 中 + 4 UTF-8 bytes for 🚀
        var streamDec = vocabulary.streamingDecoder()
        var pieces: [String] = []
        for id in tokenIDs {
            let delta = streamDec.append(id)
            if !delta.isEmpty { pieces.append(delta) }
        }
        let tail = streamDec.finish()
        if !tail.isEmpty { pieces.append(tail) }
        let joined = pieces.joined()
        XCTAssertEqual(joined, utf8Sample)
        XCTAssertFalse(joined.contains("\u{FFFD}"), "streaming decoder must not emit U+FFFD on split UTF-8")
    }

    func testTraceSuiteParserAndVerifierEndToEndOnSyntheticV41Container() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("trace-verifier")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV41Container(in: workDir)
        let container = try DeepSeekV41GGMLContainer(directory: containerURL)

        let prompt = [0, 35, 68, 101, 134, 167, 200, 42]
        let ref = try DeepSeekV41GGMLReference(container: container)
        var refState = ref.makeState()
        var refOut = try ref.forward(tokens: prompt, state: &refState, allTokenLogits: false)
        var expectedTokens = [refOut.lastTokenArgmax]
        for _ in 1..<4 {
            refOut = try ref.decode(token: expectedTokens.last!, state: &refState)
            expectedTokens.append(refOut.lastTokenArgmax)
        }

        // Write a trace file in the exact `traces_V41_IQ1_M.json` schema.
        let traceJSON: [String: Any] = [
            "model_family": "v41",
            "variant": "V41_IQ1_M",
            "reasoning_effort": "off",
            "temperature": -1.0,
            "n_predict": 4,
            "traces": [
                "standing": [
                    "kind": "single",
                    "turns": [
                        [
                            "turn": 0,
                            "prompt_token_count": prompt.count,
                            "prompt_token_ids": prompt,
                            "generated_token_count": expectedTokens.count,
                            "generated_token_ids": expectedTokens,
                            "stop_type": "length",
                            "steps": expectedTokens.enumerated().map { idx, tok in
                                [
                                    "step": idx,
                                    "id": tok,
                                    "logprob": -0.02,
                                    "margin_top1_top2": 3.50,
                                ]
                            },
                        ]
                    ],
                ]
            ],
        ]
        let traceURL = workDir.appendingPathComponent("traces_V41_IQ1_M.json")
        let data = try JSONSerialization.data(withJSONObject: traceJSON, options: [.prettyPrinted])
        try data.write(to: traceURL)

        let suite = try DeepSeekV41GGMLTraceSuite.load(from: traceURL)
        XCTAssertEqual(suite.model_family, "v41")
        XCTAssertEqual(suite.variant, "V41_IQ1_M")
        let standing = try XCTUnwrap(suite.traces["standing"])
        let turn0 = try XCTUnwrap(standing.turns.first)

        let policy = DeepSeekV41GGMLMemoryPolicy(
            name: "TraceTest",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20)
        let session = try DeepSeekV41GGMLSession(
            directory: containerURL,
            budgetBytes: 1 << 30,
            plannedPositions: 32,
            policy: policy,
            device: device,
            stopTokenIDs: [1])
        defer { session.shutdown() }

        let report = try DeepSeekV41GGMLTraceVerifier.verify(
            session: session, traceName: "standing", turn: turn0)
        XCTAssertTrue(report.isExactMatch, report.summaryLine)
        XCTAssertEqual(report.matchedPrefixTokens, expectedTokens.count)
        XCTAssertGreaterThan(report.residentMetalBytes, 0)
        XCTAssertEqual(report.planRung, .fullResidency)
        XCTAssertTrue(report.residentDenseStreams)
        XCTAssertEqual(report.expertHitRate, 1.0, accuracy: 1e-9)
        XCTAssertTrue(report.summaryLine.contains("EXACT 4/4"))
    }

    func testWaveB2GreedyGPUArgmaxFastPathMatchesReferenceAcrossResidentAndStreamedHeads() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("wave-b2-greedy-argmax")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV41Container(in: workDir)
        let container = try DeepSeekV41GGMLContainer(directory: containerURL)

        let prompt = [0, 35, 68, 101, 134, 167, 200, 42]
        let maxNew = 6

        // Reference via full-copy DeepSeekV41GGMLPass (decode with copyLogitsToHost: true).
        let refPass = try DeepSeekV41GGMLPass(
            container: container,
            configuration: .init(
                expertSlabWidth: nil,
                residentDenseStreams: true,
                headMode: .resident,
                initialKVCapacity: 32),
            device: device)
        defer { refPass.shutdown() }
        var refOut = try refPass.forward(tokens: prompt, allTokenLogits: false, copyLogitsToHost: true)
        var refTokens = [refOut.lastTokenArgmax]
        for _ in 1..<maxNew {
            refOut = try refPass.decode(token: refTokens.last!, copyLogitsToHost: true)
            refTokens.append(refOut.lastTokenArgmax)
        }
        let refDigest = DeepSeekV41GGMLSession.logitsDigest(refOut.lastTokenLogits)

        // Session A: resident head, multi-chunk prefill (prefillPassTokens = 3), greedy GPU argmax fast path.
        let residentPolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "WaveB2Resident",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            defaultPrefillPassTokens: 3,
            statedPrefillPassTokens: 3)
        let residentPlan = try DeepSeekV41GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30, plannedPositions: 32, policy: residentPolicy)
        let residentSession = try DeepSeekV41GGMLSession(
            container: container, plan: residentPlan, device: device, stopTokenIDs: [1])
        defer { residentSession.shutdown() }
        let residentTurn = try residentSession.generate(
            inputTokenIDs: prompt, maxNewTokens: maxNew, sampling: .greedy)
        XCTAssertEqual(residentTurn.generatedTokenIDs, refTokens)
        XCTAssertEqual(residentTurn.lastTokenLogits.count, container.config.vocabularySize)
        XCTAssertEqual(residentTurn.lastLogitsDigest, refDigest)
        XCTAssertEqual(
            residentTurn.lastTokenLogits.map(\.bitPattern),
            refOut.lastTokenLogits.map(\.bitPattern))

        // Session B: streamed head + streamed dense + floor SLRU, greedy GPU argmax fast path.
        let streamedPolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "WaveB2Streamed",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            defaultPrefillPassTokens: 3,
            statedPrefillPassTokens: 3,
            streamedHeadWindowRows: 64,
            statedExpertSlabWidth: container.config.expertsPerToken,
            prefersStreamedHead: true,
            prefersStreamedDense: true)
        let streamedPlan = try DeepSeekV41GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30, plannedPositions: 32, policy: streamedPolicy)
        let streamedSession = try DeepSeekV41GGMLSession(
            container: container, plan: streamedPlan, device: device, stopTokenIDs: [1])
        defer { streamedSession.shutdown() }
        let streamedTurn = try streamedSession.generate(
            inputTokenIDs: prompt, maxNewTokens: maxNew, sampling: .greedy)
        XCTAssertEqual(streamedTurn.generatedTokenIDs, refTokens)
        XCTAssertEqual(streamedTurn.lastLogitsDigest, refDigest)
        XCTAssertEqual(
            streamedTurn.lastTokenLogits.map(\.bitPattern),
            refOut.lastTokenLogits.map(\.bitPattern))
    }

    /// 6 layers, the last KV source at 4, a window of 6: a chunk skips layer 5 when at least
    /// 6 tokens of the prompt follow it.
    func testSessionPrefillSkipsLayersWithoutChangingABitOverTwoTurns() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("ced-prefill")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let container = try DeepSeekV41GGMLContainer(
            directory: try buildSyntheticV41Container(in: workDir))
        let policy = DeepSeekV41GGMLMemoryPolicy(
            name: "SkippedLayers",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            defaultPrefillPassTokens: 4,
            statedPrefillPassTokens: 4,
            statedExpertSlabWidth: container.config.expertsPerToken)
        let plan = try DeepSeekV41GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30, plannedPositions: 96, policy: policy)
        let session = try DeepSeekV41GGMLSession(
            container: container, plan: plan, device: device, stopTokenIDs: [1])
        defer { session.shutdown() }
        // The same chunks through a pass that is never told what follows, so runs every layer.
        let wholeSession = try DeepSeekV41GGMLSession(
            container: container, plan: plan, device: device, stopTokenIDs: [1])
        defer { wholeSession.shutdown() }
        let whole = wholeSession.pass

        for seed in [3, 8] {
            let input = (0..<23).map { (seed + $0 * 37) % container.config.vocabularySize }
            let turn = try session.generate(inputTokenIDs: input, maxNewTokens: 5)
            XCTAssertGreaterThan(turn.prefillChunkSizes.count, 5)

            let before = whole.expertPool.telemetry
            var output: DeepSeekV41GGMLPass.ForwardOutput?
            var fed = turn.fedTokenIDs[...]
            for size in turn.prefillChunkSizes {
                output = try whole.forward(tokens: Array(fed.prefix(size)), allTokenLogits: false)
                fed = fed.dropFirst(size)
            }
            var tokens = [try XCTUnwrap(output).lastTokenArgmax]
            for token in turn.generatedTokenIDs.dropLast() {
                output = try whole.decode(token: token)
                tokens.append(try XCTUnwrap(output).lastTokenArgmax)
            }
            XCTAssertEqual(turn.generatedTokenIDs, tokens)
            XCTAssertEqual(
                turn.lastTokenLogits.map(\.bitPattern),
                try XCTUnwrap(output).lastTokenLogits.map(\.bitPattern))

            let after = whole.expertPool.telemetry
            XCTAssertLessThan(
                turn.expertPoolDelta.bundleReads + turn.expertPoolDelta.expertHits,
                after.bundleReads + after.expertHits - before.bundleReads - before.expertHits,
                "the session must have skipped layer 5 on the early chunks")
        }
    }

    func testWaveC2bOverlapToggleEnvAndParityAcrossResidentAndStreamedDenseRungs() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("wave-c2b-runner-overlap")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV41Container(in: workDir)
        let container = try DeepSeekV41GGMLContainer(directory: containerURL)

        let priorEnv = ProcessInfo.processInfo.environment["MINIRUN_GGML_OVERLAP"]
        defer {
            if let priorEnv {
                setenv("MINIRUN_GGML_OVERLAP", priorEnv, 1)
            } else {
                unsetenv("MINIRUN_GGML_OVERLAP")
            }
        }

        let prompt = [0, 35, 68, 101, 134, 167, 200, 42]
        let maxNew = 6

        // Rung 2: Resident dense + resident head + SLRU width=2 (< 4 routed experts).
        let rung2Policy = DeepSeekV41GGMLMemoryPolicy(
            name: "WaveC2bRung2",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            defaultPrefillPassTokens: 4,
            statedPrefillPassTokens: 4,
            statedExpertSlabWidth: container.config.expertsPerToken)
        let rung2Plan = try DeepSeekV41GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30, plannedPositions: 32, policy: rung2Policy)
        XCTAssertEqual(rung2Plan.rung, .residentDenseResidentHeadSLRU)

        // Rung 4: Streamed dense + streamed head + SLRU width=2 (< 4 routed experts).
        let rung4Policy = DeepSeekV41GGMLMemoryPolicy(
            name: "WaveC2bRung4",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            defaultPrefillPassTokens: 4,
            statedPrefillPassTokens: 4,
            streamedHeadWindowRows: 64,
            statedExpertSlabWidth: container.config.expertsPerToken,
            prefersStreamedHead: true,
            prefersStreamedDense: true)
        let rung4Plan = try DeepSeekV41GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30, plannedPositions: 32, policy: rung4Policy)
        XCTAssertEqual(rung4Plan.rung, .streamedDenseStreamedHeadSLRU)

        // Default (unset) must enable SLRU overlap (`true`).
        unsetenv("MINIRUN_GGML_OVERLAP")
        XCTAssertTrue(rung2Plan.passConfiguration().enableSLRUOverlap)

        // Arm 0: MINIRUN_GGML_OVERLAP=0
        setenv("MINIRUN_GGML_OVERLAP", "0", 1)
        XCTAssertFalse(rung2Plan.passConfiguration().enableSLRUOverlap)
        XCTAssertFalse(rung4Plan.passConfiguration().enableSLRUOverlap)

        let rung2SessionOff = try DeepSeekV41GGMLSession(
            container: container, plan: rung2Plan, device: device, stopTokenIDs: [1])
        defer { rung2SessionOff.shutdown() }
        let rung2OffTurn = try rung2SessionOff.generate(
            inputTokenIDs: prompt, maxNewTokens: maxNew, sampling: .greedy)

        let rung4SessionOff = try DeepSeekV41GGMLSession(
            container: container, plan: rung4Plan, device: device, stopTokenIDs: [1])
        defer { rung4SessionOff.shutdown() }
        let rung4OffTurn = try rung4SessionOff.generate(
            inputTokenIDs: prompt, maxNewTokens: maxNew, sampling: .greedy)

        // Arm 1: MINIRUN_GGML_OVERLAP=1
        setenv("MINIRUN_GGML_OVERLAP", "1", 1)
        XCTAssertTrue(rung2Plan.passConfiguration().enableSLRUOverlap)
        XCTAssertTrue(rung4Plan.passConfiguration().enableSLRUOverlap)

        let rung2SessionOn = try DeepSeekV41GGMLSession(
            container: container, plan: rung2Plan, device: device, stopTokenIDs: [1])
        defer { rung2SessionOn.shutdown() }
        let rung2OnTurn = try rung2SessionOn.generate(
            inputTokenIDs: prompt, maxNewTokens: maxNew, sampling: .greedy)

        let rung4SessionOn = try DeepSeekV41GGMLSession(
            container: container, plan: rung4Plan, device: device, stopTokenIDs: [1])
        defer { rung4SessionOn.shutdown() }
        let rung4OnTurn = try rung4SessionOn.generate(
            inputTokenIDs: prompt, maxNewTokens: maxNew, sampling: .greedy)

        // 0 B extra Metal resident footprint across both rungs.
        XCTAssertEqual(rung2SessionOn.pass.memoryAccounting, rung2SessionOff.pass.memoryAccounting)
        XCTAssertEqual(rung4SessionOn.pass.memoryAccounting, rung4SessionOff.pass.memoryAccounting)

        // DECISIONS.md #4: literal 0 bit diffs between MINIRUN_GGML_OVERLAP=0 and 1 across both rungs!
        XCTAssertEqual(rung2OnTurn.generatedTokenIDs, rung2OffTurn.generatedTokenIDs)
        XCTAssertEqual(rung2OnTurn.lastLogitsDigest, rung2OffTurn.lastLogitsDigest)
        XCTAssertEqual(
            rung2OnTurn.lastTokenLogits.map(\.bitPattern),
            rung2OffTurn.lastTokenLogits.map(\.bitPattern))

        XCTAssertEqual(rung4OnTurn.generatedTokenIDs, rung4OffTurn.generatedTokenIDs)
        XCTAssertEqual(rung4OnTurn.lastLogitsDigest, rung4OffTurn.lastLogitsDigest)
        XCTAssertEqual(
            rung4OnTurn.lastTokenLogits.map(\.bitPattern),
            rung4OffTurn.lastTokenLogits.map(\.bitPattern))

        XCTAssertEqual(
            rung4OnTurn.lastTokenLogits.map(\.bitPattern),
            rung2OffTurn.lastTokenLogits.map(\.bitPattern))
    }
    #endif

    func testCleanMappingFootprintCreditOnRealV41_40L_IQ1MCensusAndGuardrails() throws {
        let externalCensus = realV41_40L_IQ1M_Census()
        let internalCensus = DeepSeekV41GGMLMemoryCensus(
            numberOfLayers: externalCensus.numberOfLayers,
            hiddenSize: externalCensus.hiddenSize,
            vocabularySize: externalCensus.vocabularySize,
            maximumPositionCount: externalCensus.maximumPositionCount,
            hyperConnectionMultiplicity: externalCensus.hyperConnectionMultiplicity,
            numberOfAttentionHeads: externalCensus.numberOfAttentionHeads,
            attentionHeadDimension: externalCensus.attentionHeadDimension,
            ropeHeadDimension: externalCensus.ropeHeadDimension,
            queryLowRank: externalCensus.queryLowRank,
            outputGroups: externalCensus.outputGroups,
            outputLowRank: externalCensus.outputLowRank,
            slidingWindow: externalCensus.slidingWindow,
            kvSourceRatios: externalCensus.kvSourceRatios,
            indexSourceRatios: externalCensus.indexSourceRatios,
            indexHeadCount: externalCensus.indexHeadCount,
            indexHeadDimension: externalCensus.indexHeadDimension,
            indexTopK: externalCensus.indexTopK,
            routedExpertCount: externalCensus.routedExpertCount,
            expertsPerToken: externalCensus.expertsPerToken,
            expertIntermediateSize: externalCensus.expertIntermediateSize,
            engramLayerCount: externalCensus.engramLayerCount,
            engramMaximumNGramSize: externalCensus.engramMaximumNGramSize,
            engramHeadCount: externalCensus.engramHeadCount,
            engramHeadDimension: externalCensus.engramHeadDimension,
            layerDenseStreamBytes: externalCensus.layerDenseStreamBytes,
            maxLayerDenseStreamBytes: externalCensus.maxLayerDenseStreamBytes,
            globalNormStreamBytes: externalCensus.globalNormStreamBytes,
            headBufferBytes: externalCensus.headBufferBytes,
            headRowBytes: externalCensus.headRowBytes,
            embeddingRowBytes: externalCensus.embeddingRowBytes,
            engramPageBytes: externalCensus.engramPageBytes,
            engramFileBytes: externalCensus.engramFileBytes,
            expertBundleStridesByLayer: externalCensus.expertBundleStridesByLayer,
            mapsCleanResidentWeights: true)

        XCTAssertFalse(externalCensus.mapsCleanResidentWeights)
        XCTAssertEqual(externalCensus.cleanMappableDenseBytes, 0)
        XCTAssertEqual(externalCensus.cleanMappableHeadBytes, 0)
        XCTAssertTrue(internalCensus.mapsCleanResidentWeights)
        XCTAssertEqual(
            internalCensus.cleanMappableDenseBytes,
            internalCensus.layerDenseStreamBytes + internalCensus.globalNormStreamBytes)
        XCTAssertEqual(internalCensus.cleanMappableHeadBytes, internalCensus.headBufferBytes)
        XCTAssertEqual(internalCensus.cleanMappableGlobalNormBytes, internalCensus.globalNormStreamBytes)

        let basePolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "Mac64",
            physicalMemoryBytes: 64 << 30,
            residencyCeilingBytes: nil,
            maximumBufferBytes: 8 << 30,
            nonWeightGPUReserveBytes: NativeGPUResidencyAccounting.nonWeightWorkingSetReserveBytes)
        let positions = 4_096

        // 1. 20 GB budget: external gets 0 clean credit (~45 slots); internal gets +5.71 GB -> >= 62 slots!
        let ext20GB = try DeepSeekV41GGMLMemoryPlan.plan(
            census: externalCensus, budgetBytes: 20_000_000_000,
            plannedPositions: positions, policy: basePolicy)
        let int20GB = try DeepSeekV41GGMLMemoryPlan.plan(
            census: internalCensus, budgetBytes: 20_000_000_000,
            plannedPositions: positions, policy: basePolicy)
        XCTAssertEqual(ext20GB.cleanMappedResidentBytes, 0)
        XCTAssertEqual(ext20GB.totalWorkingSetBytes, ext20GB.requiredBytes)
        XCTAssertLessThan(ext20GB.expertSlabWidth, 50)

        let expectedClean =
            internalCensus.layerDenseStreamBytes + internalCensus.globalNormStreamBytes
            + internalCensus.headBufferBytes
        XCTAssertEqual(int20GB.cleanMappedResidentBytes, expectedClean)
        XCTAssertGreaterThanOrEqual(int20GB.expertSlabWidth, 62)
        XCTAssertGreaterThanOrEqual(int20GB.expertSlabWidth, ext20GB.expertSlabWidth + 18)
        XCTAssertLessThanOrEqual(int20GB.requiredBytes, 20_000_000_000)
        XCTAssertEqual(
            int20GB.totalWorkingSetBytes,
            int20GB.requiredBytes + int20GB.cleanMappedResidentBytes)
        XCTAssertEqual(
            int20GB.totalResidentMetalBytes,
            int20GB.dirtyResidentMetalBytes + int20GB.cleanMappedResidentBytes)

        // 2. Policy opt-out (`mapsCleanResidentWeights: false`) matches external accounting identically;
        //    `bypassesFileCache: true` does NOT disable clean mapping.
        var noCleanPolicy = basePolicy
        noCleanPolicy.mapsCleanResidentWeights = false
        let optOut20GB = try DeepSeekV41GGMLMemoryPlan.plan(
            census: internalCensus, budgetBytes: 20_000_000_000,
            plannedPositions: positions, policy: noCleanPolicy)
        XCTAssertEqual(optOut20GB.cleanMappedResidentBytes, 0)
        XCTAssertEqual(optOut20GB.expertSlabWidth, ext20GB.expertSlabWidth)
        XCTAssertEqual(optOut20GB.requiredBytes, ext20GB.requiredBytes)

        var bypassPolicy = basePolicy
        bypassPolicy.bypassesFileCache = true
        let bypass20GB = try DeepSeekV41GGMLMemoryPlan.plan(
            census: internalCensus, budgetBytes: 20_000_000_000,
            plannedPositions: positions, policy: bypassPolicy)
        XCTAssertEqual(bypass20GB.cleanMappedResidentBytes, expectedClean)
        XCTAssertEqual(bypass20GB.expertSlabWidth, int20GB.expertSlabWidth)

        // 3. GPU `residencyCeilingBytes` strictly caps `totalResidentMetalBytes` & `totalWorkingSetBytes`,
        //    and a tight 3.41 GB residency ceiling forces Rung 4 (only global00 clean-mapped).
        var resCappedPolicy = basePolicy
        resCappedPolicy.residencyCeilingBytes = 12_000_000_000
        let resCapped = try DeepSeekV41GGMLMemoryPlan.plan(
            census: internalCensus, budgetBytes: 64_000_000_000,
            plannedPositions: positions, policy: resCappedPolicy)
        XCTAssertLessThanOrEqual(resCapped.totalResidentMetalBytes, 12_000_000_000)
        XCTAssertLessThanOrEqual(resCapped.totalWorkingSetBytes, 12_000_000_000)
        XCTAssertEqual(resCapped.cleanMappedResidentBytes, expectedClean)

        var tightResPolicy = basePolicy
        tightResPolicy.residencyCeilingBytes = 3_410_000_000
        let tightRes = try DeepSeekV41GGMLMemoryPlan.plan(
            census: internalCensus, budgetBytes: 64_000_000_000,
            plannedPositions: positions, policy: tightResPolicy)
        XCTAssertEqual(tightRes.rung, .streamedDenseStreamedHeadSLRU)
        XCTAssertFalse(tightRes.residentDenseStreams)
        XCTAssertEqual(tightRes.cleanMappedResidentBytes, internalCensus.globalNormStreamBytes)
        XCTAssertLessThanOrEqual(tightRes.totalWorkingSetBytes, 3_410_000_000)

        // 4. Physical RAM / process-limit guardrail bounds `totalWorkingSetBytes <= 15/16 * physicalMemoryBytes`
        //    on Mac and `<= 3/4 * min(processLimit, phys)` on iOS, including when `physicalMemoryBytes == nil`
        //    (`.current`, `.forMac(memoryBytes: nil, residencyCeilingBytes: nil)`).
        let mac24Policy = DeepSeekV41GGMLMemoryPolicy(
            name: "Mac24",
            physicalMemoryBytes: 24_000_000_000,
            residencyCeilingBytes: nil,
            maximumBufferBytes: 8 << 30,
            nonWeightGPUReserveBytes: NativeGPUResidencyAccounting.nonWeightWorkingSetReserveBytes)
        let mac24Plan = try DeepSeekV41GGMLMemoryPlan.plan(
            census: internalCensus, budgetBytes: 20_000_000_000,
            plannedPositions: positions, policy: mac24Policy)
        XCTAssertLessThanOrEqual(mac24Plan.requiredBytes, 20_000_000_000)
        XCTAssertLessThanOrEqual(mac24Plan.totalWorkingSetBytes, 22_500_000_000)

        let giB: UInt64 = 1 << 30
        let ios8GiBPolicy = DeepSeekV41GGMLMemoryPolicy.forIOS(
            processLimitBytes: 6_442_450_944,
            physicalMemoryBytes: 8 * giB,
            residencyCeilingBytes: nil,
            maximumBufferBytes: 4 * giB)
        let iosPlan = try DeepSeekV41GGMLMemoryPlan.plan(
            census: internalCensus, budgetBytes: 5_800_000_000,
            plannedPositions: positions, policy: ios8GiBPolicy)
        XCTAssertLessThanOrEqual(iosPlan.requiredBytes, 5_800_000_000)
        XCTAssertLessThanOrEqual(iosPlan.requiredBytes, 6_442_450_944 - (6_442_450_944 / 4))
        XCTAssertLessThanOrEqual(iosPlan.totalWorkingSetBytes, 8 * giB - (8 * giB / 4))

        let hostPhys = ProcessInfo.processInfo.physicalMemory
        let expectedHostMacCeiling = hostPhys - (hostPhys / 16)
        let macDefaultNilPolicy = DeepSeekV41GGMLMemoryPolicy.forMac(
            memoryBytes: nil, residencyCeilingBytes: nil)
        XCTAssertNil(macDefaultNilPolicy.physicalMemoryBytes)
        XCTAssertEqual(
            DeepSeekV41GGMLMemoryPlan.workingSetCeilingBytes(
                policy: macDefaultNilPolicy, cleanMappedBytes: expectedClean),
            expectedHostMacCeiling)

        let currentPolicy = DeepSeekV41GGMLMemoryPolicy.current
        XCTAssertEqual(currentPolicy.physicalMemoryBytes, hostPhys)
        let currentCeiling = try XCTUnwrap(
            DeepSeekV41GGMLMemoryPlan.workingSetCeilingBytes(
                policy: currentPolicy, cleanMappedBytes: expectedClean))
        let expectedCurrentPhysCeiling: UInt64
        if currentPolicy.processLimitBytes != nil {
            expectedCurrentPhysCeiling = hostPhys - (hostPhys / 4)
        } else {
            expectedCurrentPhysCeiling = hostPhys - (hostPhys / 16)
        }
        XCTAssertLessThanOrEqual(currentCeiling, expectedCurrentPhysCeiling)
    }

    func testIOSProcessLimitWorkingSetMarginCapsDeepSeekV41On8GBIPhone() throws {
        let externalCensus = realV41_40L_IQ1M_Census()
        let internalCensus = DeepSeekV41GGMLMemoryCensus(
            numberOfLayers: externalCensus.numberOfLayers,
            hiddenSize: externalCensus.hiddenSize,
            vocabularySize: externalCensus.vocabularySize,
            maximumPositionCount: externalCensus.maximumPositionCount,
            hyperConnectionMultiplicity: externalCensus.hyperConnectionMultiplicity,
            numberOfAttentionHeads: externalCensus.numberOfAttentionHeads,
            attentionHeadDimension: externalCensus.attentionHeadDimension,
            ropeHeadDimension: externalCensus.ropeHeadDimension,
            queryLowRank: externalCensus.queryLowRank,
            outputGroups: externalCensus.outputGroups,
            outputLowRank: externalCensus.outputLowRank,
            slidingWindow: externalCensus.slidingWindow,
            kvSourceRatios: externalCensus.kvSourceRatios,
            indexSourceRatios: externalCensus.indexSourceRatios,
            indexHeadCount: externalCensus.indexHeadCount,
            indexHeadDimension: externalCensus.indexHeadDimension,
            indexTopK: externalCensus.indexTopK,
            routedExpertCount: externalCensus.routedExpertCount,
            expertsPerToken: externalCensus.expertsPerToken,
            expertIntermediateSize: externalCensus.expertIntermediateSize,
            engramLayerCount: externalCensus.engramLayerCount,
            engramMaximumNGramSize: externalCensus.engramMaximumNGramSize,
            engramHeadCount: externalCensus.engramHeadCount,
            engramHeadDimension: externalCensus.engramHeadDimension,
            layerDenseStreamBytes: externalCensus.layerDenseStreamBytes,
            maxLayerDenseStreamBytes: externalCensus.maxLayerDenseStreamBytes,
            globalNormStreamBytes: externalCensus.globalNormStreamBytes,
            headBufferBytes: externalCensus.headBufferBytes,
            headRowBytes: externalCensus.headRowBytes,
            embeddingRowBytes: externalCensus.embeddingRowBytes,
            engramPageBytes: externalCensus.engramPageBytes,
            engramFileBytes: externalCensus.engramFileBytes,
            expertBundleStridesByLayer: externalCensus.expertBundleStridesByLayer,
            mapsCleanResidentWeights: true)

        let phys: UInt64 = 8_016_183_296
        let processLimit: UInt64 = 6_442_450_944
        let expectedDirtyCeiling = processLimit - (processLimit / 4)  // 4_831_838_208 B
        let expectedPhysCeiling = phys - (phys / 4)                   // 6_012_137_472 B

        let iphonePolicy = DeepSeekV41GGMLMemoryPolicy.forIOS(
            processLimitBytes: processLimit,
            physicalMemoryBytes: phys,
            residencyCeilingBytes: nil,
            maximumBufferBytes: 4 << 30)

        XCTAssertEqual(
            DeepSeekV41GGMLMemoryPlan.dirtyProcessLimitCeilingBytes(policy: iphonePolicy),
            expectedDirtyCeiling)
        XCTAssertEqual(
            DeepSeekV41GGMLMemoryPlan.workingSetCeilingBytes(
                policy: iphonePolicy, cleanMappedBytes: 5_000_000_000),
            expectedPhysCeiling)
        XCTAssertEqual(
            DeepSeekV41GGMLMemoryPlan.workingSetCeilingBytes(
                policy: iphonePolicy, cleanMappedBytes: 0),
            expectedPhysCeiling)

        for census in [internalCensus, externalCensus] {
            let plan = try DeepSeekV41GGMLMemoryPlan.plan(
                census: census,
                budgetBytes: 5_800_000_000,
                plannedPositions: 4_096,
                policy: iphonePolicy)
            XCTAssertEqual(plan.rung, .streamedDenseStreamedHeadSLRU)
            XCTAssertLessThanOrEqual(plan.totalWorkingSetBytes, expectedPhysCeiling)
            XCTAssertLessThanOrEqual(plan.requiredBytes, expectedDirtyCeiling)
        }

        // Entry footprint deduction and overflow saturation.
        let entryBytes: UInt64 = 90_000_000
        let iphoneWithEntry = DeepSeekV41GGMLMemoryPolicy.forIOS(
            processLimitBytes: processLimit,
            physicalMemoryBytes: phys,
            residencyCeilingBytes: nil,
            maximumBufferBytes: 4 << 30,
            entryFootprintBytes: entryBytes)
        XCTAssertEqual(
            DeepSeekV41GGMLMemoryPlan.dirtyProcessLimitCeilingBytes(policy: iphoneWithEntry),
            expectedDirtyCeiling - entryBytes)
        XCTAssertEqual(
            DeepSeekV41GGMLMemoryPlan.workingSetCeilingBytes(
                policy: iphoneWithEntry, cleanMappedBytes: 0),
            expectedPhysCeiling - entryBytes)
        let planWithEntry = try DeepSeekV41GGMLMemoryPlan.plan(
            census: internalCensus,
            budgetBytes: 5_800_000_000,
            plannedPositions: 4_096,
            policy: iphoneWithEntry)
        XCTAssertLessThanOrEqual(planWithEntry.totalWorkingSetBytes, expectedPhysCeiling - entryBytes)
        XCTAssertLessThanOrEqual(planWithEntry.requiredBytes, expectedDirtyCeiling - entryBytes)

        var saturated = iphonePolicy
        saturated.entryFootprintBytes = UInt64.max
        XCTAssertEqual(
            DeepSeekV41GGMLMemoryPlan.workingSetCeilingBytes(policy: saturated, cleanMappedBytes: 0),
            0)

        // When processLimit > phys (e.g. 12 GB iPad mini), deviceBytes = min(processLimit, phys) = phys.
        let iPadPhys: UInt64 = 12_380_192_768
        let iPadLimit: UInt64 = 12_884_901_888
        let iPadPolicy = DeepSeekV41GGMLMemoryPolicy.forIOS(
            processLimitBytes: iPadLimit,
            physicalMemoryBytes: iPadPhys,
            residencyCeilingBytes: nil,
            maximumBufferBytes: 8 << 30)
        XCTAssertEqual(
            DeepSeekV41GGMLMemoryPlan.workingSetCeilingBytes(
                policy: iPadPolicy, cleanMappedBytes: 0),
            iPadPhys - (iPadPhys / 4))

        // macOS (`processLimitBytes == nil`) remains completely unchanged.
        let macPolicy = DeepSeekV41GGMLMemoryPolicy.forMac(
            memoryBytes: 64 << 30, residencyCeilingBytes: nil, maximumBufferBytes: 8 << 30)
        XCTAssertNil(
            DeepSeekV41GGMLMemoryPlan.workingSetCeilingBytes(
                policy: macPolicy, cleanMappedBytes: 0))
        XCTAssertEqual(
            DeepSeekV41GGMLMemoryPlan.workingSetCeilingBytes(
                policy: macPolicy, cleanMappedBytes: 5_000_000_000),
            (64 << 30) - ((64 << 30) / 16))
    }

    // MARK: - 3. Zero MLX / MLXBridge Import Assertion

    func testDeepSeekV41GGMLRunnerFilesHaveZeroMLXImports() throws {
        let root = repoRoot()
        let files = [
            "Sources/MinirunRunners/DeepSeekV41GGMLMemoryPlan.swift",
            "Sources/MinirunRunners/DeepSeekV41GGMLDecodeRunner.swift",
        ]
        for rel in files {
            let url = root.appendingPathComponent(rel)
            let src = try String(contentsOf: url, encoding: .utf8)
            XCTAssertFalse(
                src.contains("import MLX"),
                "\(rel) must have zero MLX / MLXBridge imports")
        }
    }

    // MARK: - 4. Env-Gated Real-Container Trace Parity & Throughput Harness

    #if os(macOS)
    func testEnvGatedRealContainerTraceParityAndSpeed() throws {
        let env = ProcessInfo.processInfo.environment
        guard let containerPath = env["MINIRUN_V41_GGML_CONTAINER"], !containerPath.isEmpty,
            let tracesPath = env["MINIRUN_V41_GGML_TRACES"], !tracesPath.isEmpty
        else {
            throw XCTSkip(
                "set MINIRUN_V41_GGML_CONTAINER and MINIRUN_V41_GGML_TRACES to run real-container parity & speed verification")
        }
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }

        let suite = try DeepSeekV41GGMLTraceSuite.load(from: URL(fileURLWithPath: tracesPath))
        // `<trace>_first-reply` runs the arms of ``DeepSeekV41GGMLFirstReply`` on the trace's prompt
        // in place of the check: a name is all that the trace-arm workflow passes on.
        let firstReplySuffix = "_first-reply"
        let runsFirstReply = env["MINIRUN_V41_GGML_TRACE_NAME"]?.hasSuffix(firstReplySuffix) ?? false
        let requestedTrace = env["MINIRUN_V41_GGML_TRACE_NAME"]
            .map { runsFirstReply ? String($0.dropLast(firstReplySuffix.count)) : $0 }
        let selectedNames: [String]
        if let requestedTrace, !requestedTrace.isEmpty {
            guard suite.traces[requestedTrace] != nil else {
                XCTFail("trace '\(requestedTrace)' not found in \(tracesPath)")
                return
            }
            selectedNames = [requestedTrace]
        } else if suite.traces["standing"] != nil {
            selectedNames = ["standing"]
        } else {
            selectedNames = Array(suite.traces.keys.sorted().prefix(1))
        }

        let maxTokensOverride = env["MINIRUN_V41_GGML_MAX_TOKENS"].flatMap(Int.init)
        let budgetBytes = env["MINIRUN_V41_GGML_BUDGET_BYTES"].flatMap(UInt64.init)
            ?? ProcessInfo.processInfo.physicalMemory
        var policy = DeepSeekV41GGMLMemoryPolicy.forMac(
            memoryBytes: ProcessInfo.processInfo.physicalMemory,
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength))
        if let slabWidth = env["MINIRUN_V41_GGML_SLAB_WIDTH"].flatMap(Int.init) {
            policy.statedExpertSlabWidth = slabWidth
        }
        if env["MINIRUN_V41_GGML_STREAMED_DENSE"] == "1" {
            policy.prefersStreamedDense = true
        }

        let container = try DeepSeekV41GGMLContainer(directory: URL(fileURLWithPath: containerPath))
        if runsFirstReply {
            let turn = try XCTUnwrap(suite.traces[selectedNames[0]]?.turns.first)
            let prompt = turn.prompt_token_ids
            let steps = Swift.min(maxTokensOverride ?? .max, turn.generated_token_ids.count) - 1
            let loads = DeepSeekV41GGMLFirstReply.loads(
                budget: budgetBytes, smallerBudget: 14_500_000_000)
            let outcome = try DeepSeekV41GGMLFirstReply.run(
                loads: loads, prompt: prompt, steps: steps, headroom: 4 << 30,
                makeSession: { load in
                    policy.locksExpertSlabs = load.locksSlabs
                    let plan = try DeepSeekV41GGMLMemoryPlan.plan(
                        container: container, budgetBytes: load.budget,
                        plannedPositions: prompt.count + steps + 1, policy: policy)
                    return try DeepSeekV41GGMLSession(container: container, plan: plan, device: device)
                })
            XCTAssertEqual(outcome.stopped, [])
            XCTAssertTrue(outcome.idleLockedBytes.allSatisfy { $0 == 0 }, "slabs must be unwired while idle")
            for (load, lock) in outcome.locks {
                XCTAssertEqual(lock?.isComplete ?? false, load.locksSlabs, "\(load.name): \(lock?.error ?? "")")
            }
            // Every reply (wired and unwired) must produce identical tokens (`DECISIONS.md`
            // entry 4: wiring only moves OS pages, never changes outputs). Before any tiny
            // llama.cpp-vs-Metal near-tie (step 50 on `code`, margin 0.026878), every reply
            // must also match the reference trace prefix exactly.
            let baselineTokens = try XCTUnwrap(
                outcome.replies.max(by: { $0.tokens.count < $1.tokens.count })?.tokens)
            let exactRefPrefixCount = turn.steps?.first(where: {
                ($0.margin_top1_top2 ?? .infinity) < 0.05
            })?.step ?? turn.generated_token_ids.count
            for reply in outcome.replies {
                XCTAssertEqual(
                    reply.tokens, Array(baselineTokens.prefix(reply.tokens.count)),
                    "wired-vs-unwired token parity: \(reply.load.name)/\(reply.index)")
                let refCheck = Swift.min(reply.tokens.count, exactRefPrefixCount)
                XCTAssertEqual(
                    Array(reply.tokens.prefix(refCheck)),
                    Array(turn.generated_token_ids.prefix(refCheck)),
                    "reference trace prefix (\(refCheck) tok): \(reply.load.name)/\(reply.index)")
            }
            return
        }
        let maxPlannedPositions = selectedNames.compactMap { suite.traces[$0]?.turns.first }
            .map { $0.prompt_token_ids.count + (maxTokensOverride ?? $0.generated_token_ids.count) }
            .max() ?? 512

        let plan = try DeepSeekV41GGMLMemoryPlan.plan(
            container: container,
            budgetBytes: budgetBytes,
            plannedPositions: maxPlannedPositions,
            policy: policy)
        let session = try DeepSeekV41GGMLSession(
            container: container, plan: plan, device: device)
        defer { session.shutdown() }

        for name in selectedNames {
            guard let turn0 = suite.traces[name]?.turns.first else { continue }
            let report = try DeepSeekV41GGMLTraceVerifier.verify(
                session: session,
                traceName: name,
                turn: turn0,
                maxTokens: maxTokensOverride,
                resetSessionBeforeTurn: true)
            print("[DeepSeekV41GGMLTraceParity] \(report.summaryLine)")
            XCTAssertTrue(report.isExactMatch, report.summaryLine)
        }
    }

    /// The arms of ``DeepSeekV41GGMLFirstReply`` on the path of the real run: resident dense layers
    /// and head, experts streamed.
    func testFirstReplyArmFillsEveryFieldOnSyntheticContainer() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("first-reply")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let container = try DeepSeekV41GGMLContainer(
            directory: buildSyntheticV41Container(in: workDir, expertCount: 12))
        let layers = container.config.numberOfLayers
        let loads = DeepSeekV41GGMLFirstReply.loads(budget: 1 << 30, smallerBudget: 900_000_000)
        XCTAssertEqual(loads.map(\.locksSlabs), [true, false, true, false, true, false, false, true, true, false])
        XCTAssertEqual(Set(loads.map(\.name)).count, loads.count)
        func run(steps: Int, longestReply: Double) throws -> DeepSeekV41GGMLFirstReply.Outcome {
            try DeepSeekV41GGMLFirstReply.run(
                loads: steps > 0 ? loads : [], prompt: [0, 35, 68, 101, 134, 167, 200, 42], steps: steps,
                headroom: 0, longestReply: longestReply,
                makeSession: { load in
                    let plan = try DeepSeekV41GGMLMemoryPlan.plan(
                        container: container, budgetBytes: load.budget, plannedPositions: 64,
                        policy: slabLockPolicy(device, locks: load.locksSlabs))
                    XCTAssertEqual(plan.rung, .residentDenseResidentHeadSLRU)
                    return try DeepSeekV41GGMLSession(container: container, plan: plan, device: device)
                })
        }
        let outcome = try run(steps: 12, longestReply: 120)
        XCTAssertEqual(outcome.stopped, [])
        XCTAssertTrue(outcome.idleLockedBytes.allSatisfy { $0 == 0 }, "slabs must be unwired while idle")
        let count = loads.count * DeepSeekV41GGMLFirstReply.repliesPerLoad
        XCTAssertEqual(
            outcome.locks.map(\.load),
            loads.flatMap { Array(repeating: $0, count: DeepSeekV41GGMLFirstReply.repliesPerLoad) })
        for (load, lock) in outcome.locks { XCTAssertEqual(lock?.isComplete, load.locksSlabs ? true : nil) }
        XCTAssertEqual(outcome.replies.count, count)
        XCTAssertEqual(outcome.rows.count, count * 13)
        XCTAssertEqual(Set(outcome.replies.map(\.tokens)).count, 1)
        for reply in outcome.replies {
            XCTAssertEqual(reply.tokens.count, 13)
            XCTAssertFalse(reply.isCut)
            XCTAssertGreaterThan(reply.speed, 0)
            XCTAssertGreaterThan(reply.startWait, 0)
            XCTAssertGreaterThanOrEqual(reply.slowestWall, reply.medianWall)
        }
        XCTAssertGreaterThan(outcome.replies.map(\.expertsRead).max() ?? 0, 0)
        for row in outcome.rows {
            XCTAssertGreaterThan(row.gpuBusy, 0, row.line)
            XCTAssertGreaterThan(row.gpuIdle, 0, row.line)
            XCTAssertGreaterThan(row.startWait, 0, row.line)
            XCTAssertGreaterThanOrEqual(row.startWait, row.longestStartWait, row.line)
            XCTAssertLessThanOrEqual(row.startWait, row.gpuIdle + 0.01, row.line)
            XCTAssertGreaterThan(row.driver, 0, row.line)
            XCTAssertGreaterThanOrEqual(row.commandBuffers, layers, row.line)
            XCTAssertGreaterThan(row.after.footprint, 0, row.line)
            XCTAssertGreaterThan(row.after.faults, 0, row.line)
            XCTAssertGreaterThan(row.hostWired.least, 0, row.line)
            XCTAssertFalse(row.line.contains("nan"), row.line)
        }

        // A reply that takes too long is cut, and the next one starts from the prompt again.
        let cut = try run(steps: 12, longestReply: 0)
        XCTAssertEqual(cut.replies.count, count)
        for reply in cut.replies {
            XCTAssertTrue(reply.isCut)
            XCTAssertEqual(reply.tokens, Array(outcome.replies[0].tokens.prefix(reply.tokens.count)))
            XCTAssertLessThan(reply.tokens.count, 13)
        }
    }

    // MARK: - Wired expert slabs

    /// A Mac's policy whose plan streams the experts of a synthetic container of 12.
    private func slabLockPolicy(_ device: MTLDevice, locks: Bool? = nil) -> DeepSeekV41GGMLMemoryPolicy {
        var policy = DeepSeekV41GGMLMemoryPolicy.forMac(maximumBufferBytes: UInt64(device.maxBufferLength))
        policy.nonWeightGPUReserveBytes = 64 << 20
        policy.statedExpertSlabWidth = 6
        if let locks { policy.locksExpertSlabs = locks }
        return policy
    }

    /// Counts what is wired; refuses from call `refusingFrom` on.
    private final class SlabWiring: @unchecked Sendable {
        private let mutex = NSLock()
        private var calls = 0
        private var _locked = 0
        private var _peak = 0
        private let refusingFrom: Int
        init(refusingFrom: Int = .max) { self.refusingFrom = refusingFrom }
        var locked: Int { mutex.withLock { _locked } }
        var peak: Int { mutex.withLock { _peak } }
        var asked: Int { mutex.withLock { calls } }
        var memoryLockCalls: MemoryLockCalls {
            MemoryLockCalls(
                lock: { _, count in
                    self.mutex.withLock {
                        self.calls += 1
                        guard self.calls < self.refusingFrom else { return ENOMEM }
                        self._locked += count
                        self._peak = Swift.max(self._peak, self._locked)
                        return 0
                    }
                },
                unlock: { _, count in
                    self.mutex.withLock { self._locked -= count }
                    return 0
                })
        }
    }

    /// On a Mac the slabs of streamed experts are wired only during an active reply, unwired
    /// immediately at idle (after load, after each reply, and on error/cancellation), released
    /// early on macOS memory pressure, and left unwired when `mlock` refuses any slab.
    func testExpertSlabsAreWiredOnlyDuringAReplyAndReleasedAtIdleOnErrorOnPressureAndOnRefusal() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("slab-lock")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let container = try DeepSeekV41GGMLContainer(
            directory: buildSyntheticV41Container(in: workDir, expertCount: 12))
        func plan(_ policy: DeepSeekV41GGMLMemoryPolicy) throws -> DeepSeekV41GGMLMemoryPlan {
            try DeepSeekV41GGMLMemoryPlan.plan(
                container: container, budgetBytes: 1 << 30, plannedPositions: 64, policy: policy)
        }
        let shipped = try plan(slabLockPolicy(device))
        let unlocked = try plan(slabLockPolicy(device, locks: false))
        XCTAssertEqual(shipped.rung, .residentDenseResidentHeadSLRU)

        func answer(_ plan: DeepSeekV41GGMLMemoryPlan, _ wiring: SlabWiring, wired: Bool) throws -> [Int] {
            let session = try DeepSeekV41GGMLSession(
                container: container, plan: plan, device: device,
                expertSlabLockCalls: wiring.memoryLockCalls)
            defer { session.shutdown() }
            let expected = wired ? Int(plan.expertSlabBytes) : 0
            // Idle right after load: zero bytes wired.
            XCTAssertEqual(wiring.locked, 0, "idle after load")
            XCTAssertFalse(session.pass.isExpertSlabLockActive, "idle after load")
            var tokens = [Int]()
            for turnIdx in 0..<2 {
                session.reset()
                var lockedDuringReply = -1
                var activeDuringReply = false
                tokens += try session.generate(
                    inputTokenIDs: [0, 35, 68, 101, 134, 167, 200, 42], maxNewTokens: 16, stopTokenIDs: [],
                    onToken: { idx, _, _ in
                        if idx == 0 {
                            lockedDuringReply = wiring.locked
                            activeDuringReply = session.pass.isExpertSlabLockActive
                        }
                    }
                ).generatedTokenIDs
                XCTAssertEqual(lockedDuringReply, expected, "during reply \(turnIdx)")
                XCTAssertEqual(activeDuringReply, wired, "active during reply \(turnIdx)")
                // Immediately unwired once the reply returns.
                XCTAssertEqual(wiring.locked, 0, "idle after reply \(turnIdx)")
                XCTAssertFalse(session.pass.isExpertSlabLockActive, "idle after reply \(turnIdx)")
            }
            let held = session.pass.memoryAccounting
            XCTAssertEqual(UInt64(held.expertSlabBytes), plan.expertSlabBytes)
            XCTAssertLessThanOrEqual(UInt64(held.totalResidentBytes), plan.totalResidentMetalBytes)
            session.shutdown()
            XCTAssertEqual(wiring.locked, 0, "after the session")
            return tokens
        }

        let granted = SlabWiring()
        let tokens = try answer(shipped, granted, wired: true)
        XCTAssertEqual(tokens.count, 32)
        XCTAssertEqual(granted.asked, container.config.numberOfLayers * 2)

        // Cancellation mid-reply still unwinds the slab lock via `defer`.
        let cancelledWiring = SlabWiring()
        let cancelledSession = try DeepSeekV41GGMLSession(
            container: container, plan: shipped, device: device,
            expertSlabLockCalls: cancelledWiring.memoryLockCalls)
        defer { cancelledSession.shutdown() }
        let latch = RunCancellationLatch()
        var lockedBeforeCancel = 0
        XCTAssertThrowsError(
            try cancelledSession.generate(
                inputTokenIDs: [0, 35, 68, 101, 134, 167, 200, 42], maxNewTokens: 16, stopTokenIDs: [],
                cancellation: latch,
                onToken: { idx, _, _ in
                    if idx == 0 {
                        lockedBeforeCancel = cancelledWiring.locked
                        latch.cancel()
                    }
                }))
        XCTAssertEqual(lockedBeforeCancel, Int(shipped.expertSlabBytes))
        XCTAssertEqual(cancelledWiring.locked, 0, "unwired immediately on cancellation")
        XCTAssertFalse(cancelledSession.pass.isExpertSlabLockActive)

        // Memory pressure mid-reply immediately unwires every slab without changing tokens.
        let pressureWiring = SlabWiring()
        let pressureSession = try DeepSeekV41GGMLSession(
            container: container, plan: shipped, device: device,
            expertSlabLockCalls: pressureWiring.memoryLockCalls)
        defer { pressureSession.shutdown() }
        var lockedBeforePressure = 0
        var lockedAfterPressure = -1
        let pressureTokens = try pressureSession.generate(
            inputTokenIDs: [0, 35, 68, 101, 134, 167, 200, 42], maxNewTokens: 16, stopTokenIDs: [],
            onToken: { idx, _, _ in
                if idx == 0 {
                    lockedBeforePressure = pressureWiring.locked
                    pressureSession.pass.simulateMemoryPressureForTesting()
                    lockedAfterPressure = pressureWiring.locked
                }
            }
        ).generatedTokenIDs
        XCTAssertEqual(lockedBeforePressure, Int(shipped.expertSlabBytes))
        XCTAssertEqual(lockedAfterPressure, 0, "unwired immediately on memory pressure")
        XCTAssertTrue(pressureSession.pass.slabLockReleasedForMemoryPressure)
        XCTAssertFalse(pressureSession.pass.isExpertSlabLockActive)
        XCTAssertEqual(pressureWiring.locked, 0)
        XCTAssertEqual(pressureTokens, Array(tokens.prefix(16)))

        // A stale memory-pressure callback from Reply 1 must not unwire Reply 2's slabs.
        let staleWiring = SlabWiring()
        let staleSession = try DeepSeekV41GGMLSession(
            container: container, plan: shipped, device: device,
            expertSlabLockCalls: staleWiring.memoryLockCalls)
        defer { staleSession.shutdown() }
        var reply1Generation: UInt64 = 0
        _ = try staleSession.generate(
            inputTokenIDs: [0, 35, 68, 101, 134, 167, 200, 42], maxNewTokens: 2, stopTokenIDs: [],
            onToken: { idx, _, _ in
                if idx == 0 {
                    reply1Generation = staleSession.pass.slabLockGenerationForTesting
                }
            })
        XCTAssertEqual(staleWiring.locked, 0)
        staleSession.reset()
        var lockedAfterStalePressure = 0
        var activeAfterStalePressure = false
        _ = try staleSession.generate(
            inputTokenIDs: [0, 35, 68, 101, 134, 167, 200, 42], maxNewTokens: 2, stopTokenIDs: [],
            onToken: { idx, _, _ in
                if idx == 0 {
                    staleSession.pass.simulateMemoryPressureForTesting(generation: reply1Generation)
                    lockedAfterStalePressure = staleWiring.locked
                    activeAfterStalePressure = staleSession.pass.isExpertSlabLockActive
                }
            })
        XCTAssertEqual(lockedAfterStalePressure, Int(shipped.expertSlabBytes))
        XCTAssertTrue(activeAfterStalePressure)
        XCTAssertFalse(staleSession.pass.slabLockReleasedForMemoryPressure)
        XCTAssertEqual(staleWiring.locked, 0)

        // The third slab is refused: the two wired before it are given back.
        let refused = SlabWiring(refusingFrom: 3)
        XCTAssertEqual(try answer(shipped, refused, wired: false), tokens)
        XCTAssertGreaterThan(refused.peak, 0)
        let refusedSession = try DeepSeekV41GGMLSession(
            container: container, plan: shipped, device: device,
            expertSlabLockCalls: SlabWiring(refusingFrom: 1).memoryLockCalls)
        defer { refusedSession.shutdown() }
        _ = try refusedSession.generate(
            inputTokenIDs: [0, 35, 68, 101, 134, 167, 200, 42], maxNewTokens: 2, stopTokenIDs: [])
        XCTAssertEqual(refusedSession.pass.expertSlabLock?.isComplete, false)
        XCTAssertEqual(refusedSession.pass.expertSlabLock?.error?.hasPrefix("ENOMEM"), true)

        let never = SlabWiring()
        XCTAssertEqual(try answer(unlocked, never, wired: false), tokens)
        XCTAssertEqual(never.asked, 0)
    }

    /// Which plans of the real container wire their slabs, and that none costs a byte or a slot.
    func testOnlyMacPlansBelowThreeQuartersOfMemoryWireTheirSlabsOnRealV41Census() throws {
        let census = realV41_40L_IQ1M_Census()
        func plan(
            _ budget: UInt64, _ policy: DeepSeekV41GGMLMemoryPolicy, locks: Bool = true
        ) throws -> DeepSeekV41GGMLMemoryPlan {
            var policy = policy
            policy.locksExpertSlabs = locks
            return try DeepSeekV41GGMLMemoryPlan.plan(
                census: census, budgetBytes: budget, plannedPositions: 4_096, policy: policy)
        }
        let physical: UInt64 = 64 << 30
        let mac = DeepSeekV41GGMLMemoryPolicy.forMac(memoryBytes: physical, maximumBufferBytes: 32 << 30)
        for budget: UInt64 in [8_000_000_000, 14_500_000_000, 32_000_000_000, 40_000_000_000] {
            let wired = try plan(budget, mac)
            let unwired = try plan(budget, mac, locks: false)
            XCTAssertTrue(wired.locksExpertSlabs, "\(budget)")
            XCTAssertTrue(wired.passConfiguration().locksExpertSlabs)
            XCTAssertFalse(unwired.locksExpertSlabs)
            XCTAssertLessThanOrEqual(wired.requiredBytes, budget)
            XCTAssertEqual(wired.requiredBytes, unwired.requiredBytes)
            XCTAssertEqual(wired.totalWorkingSetBytes, unwired.totalWorkingSetBytes)
            XCTAssertEqual(wired.expertSlabWidth, unwired.expertSlabWidth)
        }
        // The dense weights count too, although they are not in the budget.
        let wide = try plan(58_000_000_000, mac)
        XCTAssertGreaterThan(wide.totalWorkingSetBytes, physical / 4 * 3)
        XCTAssertFalse(wide.isFullResidency)
        XCTAssertFalse(wide.locksExpertSlabs)
        for share: UInt64 in [0, 1] {
            XCTAssertEqual(
                DeepSeekV41GGMLMemoryPlan.mayLockExpertSlabs(
                    totalWorkingSetBytes: physical / 4 * 3 + share, policy: mac), share == 0)
        }
        // At full residency there is nothing to stream.
        let full = try plan(
            250_000_000_000, .forMac(memoryBytes: 512 << 30, maximumBufferBytes: 32 << 30))
        XCTAssertTrue(full.isFullResidency)
        XCTAssertFalse(full.locksExpertSlabs)
        // iPhone and iPad.
        let iPad = DeepSeekV41GGMLMemoryPolicy.forIOS(
            processLimitBytes: 12 << 30, physicalMemoryBytes: 16 << 30, maximumBufferBytes: 8 << 30)
        XCTAssertFalse(try plan(8_000_000_000, iPad).locksExpertSlabs)
    }

    func testEngramHostCacheExactPricingInMemoryPlanAndReal40LCensus() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("engram-cache-plan-pricing")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV41Container(in: workDir)

        let uncached = try DeepSeekV41GGMLContainer(
            directory: containerURL, enableEngramCache: false)
        let cached = try DeepSeekV41GGMLContainer(
            directory: containerURL, enableEngramCache: true)

        XCTAssertEqual(uncached.engramHostCacheBudgetBytes, 0)
        XCTAssertGreaterThan(cached.engramHostCacheBudgetBytes, 0)
        XCTAssertLessThanOrEqual(
            cached.engramCacheMeasuredAllocatedBytes, cached.engramHostCacheBudgetBytes)

        let policy = DeepSeekV41GGMLMemoryPolicy(
            name: "PricingTest",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 4 * (1 << 30),
            statedPrefillPassTokens: 4,
            mapsCleanResidentWeights: false)
        let uncachedPlan = try DeepSeekV41GGMLMemoryPlan.plan(
            container: uncached, budgetBytes: 1 << 30, plannedPositions: 16, policy: policy)
        let cachedPlan = try DeepSeekV41GGMLMemoryPlan.plan(
            container: cached, budgetBytes: 1 << 30, plannedPositions: 16, policy: policy)

        XCTAssertEqual(uncachedPlan.engramHostCacheBytes, 0)
        XCTAssertEqual(cachedPlan.engramHostCacheBytes, UInt64(cached.engramHostCacheBudgetBytes))
        XCTAssertLessThanOrEqual(
            UInt64(cached.engramCacheMeasuredAllocatedBytes), cachedPlan.engramHostCacheBytes)
        XCTAssertEqual(cachedPlan.totalResidentMetalBytes, uncachedPlan.totalResidentMetalBytes)
        XCTAssertEqual(
            cachedPlan.requiredBytes,
            uncachedPlan.requiredBytes + cachedPlan.engramHostCacheBytes)
        XCTAssertEqual(
            cachedPlan.totalWorkingSetBytes,
            uncachedPlan.totalWorkingSetBytes + cachedPlan.engramHostCacheBytes)

        // Live pass Metal accounting matches planned Metal bytes exactly (`worstOvershootBytes == 0`).
        let pass = try DeepSeekV41GGMLPass(
            container: cached, configuration: cachedPlan.passConfiguration(), device: device)
        defer { pass.shutdown() }
        _ = try pass.forward(tokens: [0, 35, 68, 101], allTokenLogits: false)
        _ = try pass.decode(token: 35)
        XCTAssertEqual(
            UInt64(pass.memoryAccounting.totalResidentBytes), cachedPlan.totalResidentMetalBytes)

        // Real 40-layer V4.1 IQ1_M census with ~9.0 MiB host Engram + embedding LRU cache still fits
        // the 3.41 GB Rung 4 budget cleanly and raises `minimumFloorBytes` by the exact cache size.
        var censusUncached = realV41_40L_IQ1M_Census()
        censusUncached.engramHostCacheBytes = 0
        var censusCached = censusUncached
        let realHostCacheBytes: UInt64 =
            2 * UInt64(ByteBlockLRUCache<UInt64>.allocatedBytes(capacity: 1_024, blockBytes: 4_096))
            + UInt64(ByteBlockLRUCache<Int>.allocatedBytes(capacity: 256, blockBytes: 3_520))
        censusCached.engramHostCacheBytes = realHostCacheBytes
        XCTAssertGreaterThan(realHostCacheBytes, 8 << 20)
        XCTAssertLessThan(realHostCacheBytes, 15 << 20)

        let macPolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "RealV41HostCache",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 8 * (1 << 30))
        let floorOff = try DeepSeekV41GGMLMemoryPlan.minimumFloorBytes(
            census: censusUncached, plannedPositions: 4_096, policy: macPolicy)
        let floorOn = try DeepSeekV41GGMLMemoryPlan.minimumFloorBytes(
            census: censusCached, plannedPositions: 4_096, policy: macPolicy)
        XCTAssertEqual(floorOn, floorOff + realHostCacheBytes)

        let plan341 = try DeepSeekV41GGMLMemoryPlan.plan(
            census: censusCached, budgetBytes: 3_410_000_000, plannedPositions: 4_096, policy: macPolicy)
        XCTAssertEqual(plan341.rung, .streamedDenseStreamedHeadSLRU)
        XCTAssertEqual(plan341.engramHostCacheBytes, realHostCacheBytes)
        XCTAssertGreaterThanOrEqual(plan341.expertSlabWidth, 6)
        XCTAssertEqual(plan341.streamedDenseReadAheadDepth, 2)
        XCTAssertEqual(plan341.streamedHeadReadAheadDepth, 2)
        XCTAssertLessThanOrEqual(plan341.requiredBytes, 3_410_000_000)
    }

    /// Unit test for `DeepSeekV41GGMLDecodeRunner.canReuseHeldPlan`: stepping
    /// down ping-pong `denseStreamBytes` or `headBufferBytes` (depth 2 -> 1),
    /// or changing `locksExpertSlabs`, must refuse warm held-session reuse so
    /// the runner rebuilds inside the new turn's budget.
    func testCanReuseHeldPlanChecksDenseStreamHeadBufferAndSlabLock() throws {
        let census = realV41_40L_IQ1M_Census()
        let basePolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "ReuseHelper",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 8 * (1 << 30),
            nonWeightGPUReserveBytes: NativeGPUResidencyAccounting.nonWeightWorkingSetReserveBytes,
            locksExpertSlabs: true)

        // Rung 4 ping-pong (depth 2 for both dense & head) vs floor depth 1.
        let floorBytes = try DeepSeekV41GGMLMemoryPlan.minimumFloorBytes(
            census: census, plannedPositions: 4_096, policy: basePolicy)
        let depth1Plan = try DeepSeekV41GGMLMemoryPlan.plan(
            census: census, budgetBytes: floorBytes, plannedPositions: 4_096, policy: basePolicy)
        XCTAssertEqual(depth1Plan.rung, .streamedDenseStreamedHeadSLRU)
        XCTAssertEqual(depth1Plan.streamedDenseReadAheadDepth, 1)
        XCTAssertEqual(depth1Plan.streamedHeadReadAheadDepth, 1)

        let depth2Plan = try DeepSeekV41GGMLMemoryPlan.plan(
            census: census, budgetBytes: 3_410_000_000, plannedPositions: 4_096, policy: basePolicy)
        XCTAssertEqual(depth2Plan.rung, .streamedDenseStreamedHeadSLRU)
        XCTAssertEqual(depth2Plan.streamedDenseReadAheadDepth, 2)
        XCTAssertEqual(depth2Plan.streamedHeadReadAheadDepth, 2)
        XCTAssertGreaterThan(depth2Plan.denseStreamBytes, depth1Plan.denseStreamBytes)
        XCTAssertGreaterThan(depth2Plan.headBufferBytes, depth1Plan.headBufferBytes)

        // Helper to vary one plan axis at a time while keeping slab width & head mode identical.
        func copyPlan(
            _ p: DeepSeekV41GGMLMemoryPlan,
            denseStreamBytes: UInt64? = nil,
            headBufferBytes: UInt64? = nil,
            locksExpertSlabs: Bool? = nil
        ) -> DeepSeekV41GGMLMemoryPlan {
            DeepSeekV41GGMLMemoryPlan(
                rung: p.rung, budgetBytes: p.budgetBytes,
                effectiveBudgetBytes: p.effectiveBudgetBytes,
                plannedPositions: p.plannedPositions,
                initialKVCapacity: p.initialKVCapacity,
                prefillPassTokens: p.prefillPassTokens,
                expertSlabWidth: p.expertSlabWidth,
                routedExpertCount: p.routedExpertCount,
                residentDenseStreams: p.residentDenseStreams,
                isFullResidency: p.isFullResidency,
                headMode: p.headMode,
                streamedDenseReadAheadDepth: p.streamedDenseReadAheadDepth,
                streamedHeadReadAheadDepth: p.streamedHeadReadAheadDepth,
                bypassesFileCache: p.bypassesFileCache,
                verifiesExpertDigests: p.verifiesExpertDigests,
                expertGuessesPerLayer: p.expertGuessesPerLayer,
                locksExpertSlabs: locksExpertSlabs ?? p.locksExpertSlabs,
                denseStreamBytes: denseStreamBytes ?? p.denseStreamBytes,
                expertSlabBytes: p.expertSlabBytes,
                headBufferBytes: headBufferBytes ?? p.headBufferBytes,
                stateBufferBytes: p.stateBufferBytes,
                residentWorkspaceBytes: p.residentWorkspaceBytes,
                quantKernelResidentBytes: p.quantKernelResidentBytes,
                engramHostCacheBytes: p.engramHostCacheBytes,
                transientStepBytes: p.transientStepBytes,
                nonWeightGPUReserveBytes: p.nonWeightGPUReserveBytes,
                cleanMappedResidentBytes: p.cleanMappedResidentBytes)
        }

        // Same plan -> reuse allowed.
        XCTAssertTrue(
            DeepSeekV41GGMLDecodeRunner.canReuseHeldPlan(
                depth2Plan, for: depth2Plan,
                liveWorkspaceBytes: depth2Plan.residentWorkspaceBytes,
                liveStateBufferBytes: depth2Plan.stateBufferBytes))

        // Depth 1 held -> Depth 2 candidate (same slab width & head mode, step up within budget) -> reuse allowed.
        let sameShapeDepth1Held = copyPlan(
            depth2Plan,
            denseStreamBytes: depth1Plan.denseStreamBytes,
            headBufferBytes: depth2Plan.headBufferBytes / 2)
        XCTAssertLessThan(sameShapeDepth1Held.denseStreamBytes, depth2Plan.denseStreamBytes)
        XCTAssertLessThan(sameShapeDepth1Held.headBufferBytes, depth2Plan.headBufferBytes)
        XCTAssertTrue(
            DeepSeekV41GGMLDecodeRunner.canReuseHeldPlan(
                sameShapeDepth1Held, for: depth2Plan,
                liveWorkspaceBytes: sameShapeDepth1Held.residentWorkspaceBytes,
                liveStateBufferBytes: sameShapeDepth1Held.stateBufferBytes))

        // Real Rung 4 depth-2 plan -> depth-1 floor candidate -> refused.
        XCTAssertFalse(
            DeepSeekV41GGMLDecodeRunner.canReuseHeldPlan(
                depth2Plan, for: depth1Plan,
                liveWorkspaceBytes: depth2Plan.residentWorkspaceBytes,
                liveStateBufferBytes: depth2Plan.stateBufferBytes))

        // Isolated denseStreamBytes step-down -> refused.
        let smallerDenseCandidate = copyPlan(
            depth2Plan, denseStreamBytes: depth1Plan.denseStreamBytes)
        XCTAssertLessThan(smallerDenseCandidate.denseStreamBytes, depth2Plan.denseStreamBytes)
        XCTAssertFalse(
            DeepSeekV41GGMLDecodeRunner.canReuseHeldPlan(
                depth2Plan, for: smallerDenseCandidate,
                liveWorkspaceBytes: depth2Plan.residentWorkspaceBytes,
                liveStateBufferBytes: depth2Plan.stateBufferBytes))

        // Isolated headBufferBytes step-down -> refused.
        let smallerHeadCandidate = copyPlan(
            depth2Plan, headBufferBytes: depth2Plan.headBufferBytes / 2)
        XCTAssertLessThan(smallerHeadCandidate.headBufferBytes, depth2Plan.headBufferBytes)
        XCTAssertFalse(
            DeepSeekV41GGMLDecodeRunner.canReuseHeldPlan(
                depth2Plan, for: smallerHeadCandidate,
                liveWorkspaceBytes: depth2Plan.residentWorkspaceBytes,
                liveStateBufferBytes: depth2Plan.stateBufferBytes))

        // Isolated locksExpertSlabs flip (true -> false and false -> true) -> refused.
        let unlockedCandidate = copyPlan(depth2Plan, locksExpertSlabs: !depth2Plan.locksExpertSlabs)
        XCTAssertFalse(
            DeepSeekV41GGMLDecodeRunner.canReuseHeldPlan(
                depth2Plan, for: unlockedCandidate,
                liveWorkspaceBytes: depth2Plan.residentWorkspaceBytes,
                liveStateBufferBytes: depth2Plan.stateBufferBytes))
        XCTAssertFalse(
            DeepSeekV41GGMLDecodeRunner.canReuseHeldPlan(
                unlockedCandidate, for: depth2Plan,
                liveWorkspaceBytes: depth2Plan.residentWorkspaceBytes,
                liveStateBufferBytes: depth2Plan.stateBufferBytes))
    }

    /// Warm held-session reuse must refuse when `locksExpertSlabs` changes
    /// between turns, forcing a rebuild within the new turn's candidate plan.
    func testWarmHeldSessionReuseRefusesLockChangeEndToEnd() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("reuse-lock-change")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV41Container(in: workDir, contextLength: 256, expertCount: 6)
        let container = try DeepSeekV41GGMLContainer(directory: containerURL)
        let census = try DeepSeekV41GGMLMemoryCensus(container: container)

        // Pick a budget that yields partial SLRU (`!isFullResidency`) with `locksExpertSlabs == true`
        // for up to 24 positions so Turn 2 fits comfortably inside Turn 1's `initialKVCapacity`.
        let basePolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "LockReuse",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 32 << 20,
            mapsCleanResidentWeights: false,
            locksExpertSlabs: true)
        let floor = try DeepSeekV41GGMLMemoryPlan.minimumFloorBytes(
            census: census, plannedPositions: 24, policy: basePolicy)
        let chosen = try DeepSeekV41GGMLMemoryPlan.plan(
            census: census, budgetBytes: floor, plannedPositions: 24, policy: basePolicy)
        XCTAssertFalse(chosen.isFullResidency)
        XCTAssertTrue(chosen.locksExpertSlabs)

        // Compute Turn 1's first generated token so Turn 1 stops at 2 tokens (well under kvCap=24).
        let ref = try DeepSeekV41GGMLReference(container: container)
        var refState = ref.makeState()
        let turn1Prompt = [0, 35, 68, 101]
        let ref1 = try ref.forward(tokens: turn1Prompt, state: &refState, allTokenLogits: false)
        let ref2 = try ref.decode(token: ref1.lastTokenArgmax, state: &refState)
        let closingID = ref2.lastTokenArgmax

        let key0 = DeepSeekV41GGMLChatHistory.start(template: "v41-reuse-lock")
        let key1User = DeepSeekV41GGMLChatHistory.adding(role: "user", text: "u1", to: key0)
        let decodeAnswer: @Sendable ([Int]) -> String = { $0.map(String.init).joined(separator: ",") }

        // Turn 1: `plannedPositions = 4 + 21 - 1 = 24`, stops on `closingID` after <= 2 tokens.
        let chat1 = DeepSeekV41GGMLChatContext(
            conversationID: "conv-v41-reuse-lock",
            historyKeyBeforeUser: key0,
            historyKeyThroughUser: key1User,
            continuationTokenIDs: [],
            decodeAnswer: decodeAnswer)
        let runner1 = DeepSeekV41GGMLDecodeRunner(
            chat: chat1, policy: basePolicy, stopTokenIDs: [closingID], device: device)
        let out1 = await collect(try runner1.start(RunRequest(
            model: .deepseekV41Flash, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(turn1Prompt), memoryBudgetBytes: chosen.budgetBytes,
            maximumNewTokens: 21, workingDirectory: workDir)))
        XCTAssertNil(out1.error)
        let gen1 = try XCTUnwrap(out1.summary?.tokenIDs)
        XCTAssertLessThanOrEqual(gen1.count, 2)

        // Turn 2: same budget and `plannedPositions <= 24`, but `locksExpertSlabs = false`.
        var unlockedPolicy = basePolicy
        unlockedPolicy.locksExpertSlabs = false
        let key1Assistant = DeepSeekV41GGMLChatHistory.adding(
            role: "assistant", text: decodeAnswer(gen1), to: key1User)
        let key2User = DeepSeekV41GGMLChatHistory.adding(role: "user", text: "u2", to: key1Assistant)
        let chat2 = DeepSeekV41GGMLChatContext(
            conversationID: "conv-v41-reuse-lock",
            historyKeyBeforeUser: key1Assistant,
            historyKeyThroughUser: key2User,
            continuationTokenIDs: [42, 43],
            decodeAnswer: decodeAnswer)
        let runner2 = DeepSeekV41GGMLDecodeRunner(
            chat: chat2, policy: unlockedPolicy, stopTokenIDs: [1], device: device)
        let out2 = await collect(try runner2.start(RunRequest(
            model: .deepseekV41Flash, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(turn1Prompt + gen1 + [42, 43]),
            memoryBudgetBytes: chosen.budgetBytes,
            maximumNewTokens: 2, workingDirectory: workDir)))
        XCTAssertNil(out2.error)
        XCTAssertTrue(
            out2.logs.contains { $0.contains("prefilled from scratch") },
            "Turn 2 with changed locksExpertSlabs must rebuild instead of reusing held session: \(out2.logs)")
    }
    #endif
}

import Foundation
import Metal
import MinirunKit
import StorageCore
import XCTest

@testable import MinirunRunners
@testable import ModelAdapters

/// End-to-end verification of ``Qwen4GGMLMemoryPlan`` and ``Qwen4GGMLDecodeRunner``
/// (zero-MLX native Metal runner for `format_version: 3` Qwen4 GSQ-RCO containers):
///
/// 1. Exact memory plan rung/width selection across tight floor, intermediate SLRU,
///    automatic full residency, below-floor refusal, buffer-size clamping, overflow
///    safety, and real Qwen4-35B `IQ3_XXS` census numbers.
/// 2. Live Metal accounting parity between ``Qwen4GGMLMemoryPlan`` and
///    ``Qwen4GGMLPass/memoryAccounting`` on Python-built synthetic v3 containers.
/// 3. Streaming ``RunnerFacade`` generation matching ``Qwen4GGMLReference`` float64
///    token-for-token, plus text prompt + tokenizer decode, seeded sampling, and
///    repetition penalty.
/// 4. Tight-budget streaming SLRU + streamed `Q6_K` head vs full-residency bit-exact
///    logits & token equivalence (`DECISIONS.md` entry 4).
/// 5. Stop-token termination, `maximumPositionCount` enforcement, thread-safe
///    cancellation, clean `shutdown()`, and multi-turn held-session reuse.
/// 6. Zero `MLX` / `MLXBridge` import assertion on the new runner files.
/// 7. Cluster `traces_IQ3_XXS.json` schema verification (unconditional synthetic test
///    + env-gated real-container parity & throughput harness).
final class Qwen4GGMLRunnerTests: XCTestCase {

    override func setUp() {
        super.setUp()
        Qwen4GGMLHeldSessions.releaseAll()
    }

    override func tearDown() {
        Qwen4GGMLHeldSessions.releaseAll()
        super.tearDown()
    }

    // MARK: - Helpers

    static func repoRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()  // Tests/MinirunRunnersTests
            .deletingLastPathComponent()  // Tests
            .deletingLastPathComponent()  // repo root
    }

    private func repoRoot() -> URL {
        Self.repoRoot()
    }

    private func makeTempDir(_ tag: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-qwen4-ggml-runner-\(tag)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// Representative Qwen4-35B-A3B `IQ3_XXS` GSQ-RCO v3 census from the real
    /// manifest (`layer_dense = 1.49 GB`, `final_mixer = 8.42 MB`, `head = 417 MB`,
    /// 40 trunk + 1 MTP `EXPB` v3 layers totaling ~12.56 GB at width 256,
    /// `expertsPerToken = 8`, `routedExpertCount = 256`, `engram = 21.8 GB`).
    private func realQwen4_35B_IQ3XXS_Census() -> Qwen4GGMLMemoryCensus {
        // 40 trunk layers (~12,108,955,648 B / 256 -> avg ~1,182,515 B/slot,
        // 16 KiB-aligned to 1,179,648 B per trunk layer) + 1 MTP layer (1,769,472 B).
        var strides = Array(repeating: UInt64(1_179_648), count: 40)
        strides.append(1_769_472)
        return Qwen4GGMLMemoryCensus(
            numberOfLayers: 40,
            gdnLayerCount: 30,
            qsaLayerCount: 10,
            hiddenSize: 2_048,
            vocabularySize: 248_320,
            maximumPositionCount: 1_048_576,
            hyperConnectionCount: 4,
            hyperConnectionLowRank: 256,
            linearKeyHeadCount: 16,
            linearValueHeadCount: 32,
            linearKeyHeadDimension: 128,
            linearValueHeadDimension: 128,
            linearConvolutionKernel: 4,
            attentionHeadCount: 16,
            keyValueHeadCount: 2,
            attentionHeadDimension: 256,
            rotaryDimension: 64,
            indexerHeadCount: 4,
            indexerHeadDimension: 128,
            indexerCompressRatio: 16,
            routedExpertCount: 256,
            expertsPerToken: 8,
            expertIntermediateSize: 512,
            sharedExpertIntermediateSize: 512,
            pleEmbedDimension: 2_048,
            pleConvolutionKernel: 4,
            ngramSize: 3,
            ngramHeadCount: 16,
            layerDenseStreamBytes: 1_490_000_000,
            maxDenseStreamBufferBytes: 76_218_368,
            finalMixerBytes: 8_421_376,
            headBufferBytes: 417_177_600,
            headRowBytes: 1_680,
            embeddingRowBytes: 4_096,
            engramPageBytes: 4_096,
            engramFileBytes: 21_845_839_872,
            expertBundleStridesByLayer: strides)
    }

    #if os(macOS)
    /// Builds a strictly finite synthetic `format_version: 3` container via
    /// `Tools/gsq_rco/build_qwen4_gsq_artifact.py`. Skips cleanly when `Tools/gsq_rco`
    /// is absent (e.g. in a public-release export).
    private func buildSyntheticV3Container(
        in workDir: URL,
        ngramType: String = "Q8_0",
        contextLength: Int = 4096,
        includeMTP: Bool = false,
        trunkLayers: Int = 4
    ) throws -> URL {
        try Self.buildSyntheticV3Container(
            in: workDir, ngramType: ngramType, contextLength: contextLength,
            includeMTP: includeMTP, trunkLayers: trunkLayers)
    }

    static func buildSyntheticV3Container(
        in workDir: URL,
        ngramType: String = "Q8_0",
        contextLength: Int = 4096,
        includeMTP: Bool = false,
        trunkLayers: Int = 4
    ) throws -> URL {
        let root = repoRoot()
        let builderURL = root.appendingPathComponent("Tools/gsq_rco/build_qwen4_gsq_artifact.py")
        guard FileManager.default.fileExists(atPath: builderURL.path) else {
            throw XCTSkip("Tools/gsq_rco/build_qwen4_gsq_artifact.py excluded in public export")
        }

        let pyScript = #"""
import struct
import sys
from pathlib import Path

repo_root = Path(sys.argv[1])
work_dir = Path(sys.argv[2])
ngram_type_name = sys.argv[3]
context_length = int(sys.argv[4])
include_mtp = sys.argv[5] == "1"
trunk_layers = int(sys.argv[6])
sys.path.insert(0, str(repo_root))

from Tools.gsq_rco import build_qwen4_gsq_artifact as bqa
from Tools.gsq_rco.container import gguf_reader
from Tools.gsq_rco.container.ggml_types import GGMLQuantType
from Tools.gsq_rco.container.gguf_reader import GGUFValueType

HIDDEN = 256
INTER = 256
EXPERTS = 4
TOP_K = 2
HC = 4
HC_LOWRANK = 256
VOCAB = 300
ATTN_HEADS = 4
KV_HEADS = 2
HEAD_DIM = 64
ROPE_DIM = 16
IDX_HEADS = 2
IDX_DIM = 32
IDX_COMPRESS = 2
IDX_BUDGET = 4
SSM_K_HEADS = 2
SSM_V_HEADS = 4
SSM_STATE = 32
SSM_CONV = 4
PLE_HEAD_DIM = 128
NGRAM_SIZE = 3
HEADS_PER_NGRAM = 2
PLE_HEADS = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM
PLE_VOCAB_SIZES = [29, 31, 37, 41]
PLE_TABLE_ROWS = 144
EOS_ID = 264
IM_END_ID = 266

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

def make_f32_tensor(count: int, lo: float, hi: float, seed: int) -> bytes:
    r = RNG(seed)
    vals = [r.uniform(lo, hi) for _ in range(count)]
    return struct.pack(f"<{count}f", *vals)

def make_bf16_tensor(count: int, lo: float, hi: float, seed: int) -> bytes:
    r = RNG(seed)
    vals = [f32_to_bf16_u16(r.uniform(lo, hi)) for _ in range(count)]
    return struct.pack(f"<{count}H", *vals)

def make_finite_ggml(qtype: GGMLQuantType, rows: int, cols: int, seed: int, scale_mag: float = 0.015) -> bytes:
    total_bytes = qtype.matrix_bytes(rows, cols)
    bb = qtype.block_bytes
    nblocks = total_bytes // bb
    r = RNG(seed)
    scales = [
        f32_to_f16_u16(scale_mag),
        f32_to_f16_u16(-scale_mag),
        f32_to_f16_u16(scale_mag * 0.5),
        f32_to_f16_u16(-scale_mag * 0.5),
        f32_to_f16_u16(scale_mag * 1.5),
        f32_to_f16_u16(-scale_mag * 1.5),
    ]
    out = bytearray(total_bytes)
    for b in range(nblocks):
        base = b * bb
        for i in range(bb):
            out[base + i] = r.byte()
        d = scales[r.byte() % len(scales)]
        dmin = scales[r.byte() % len(scales)]
        if qtype in (
            GGMLQuantType.Q8_0, GGMLQuantType.IQ4_NL, GGMLQuantType.IQ4_XS,
            GGMLQuantType.IQ1_S, GGMLQuantType.IQ2_XXS, GGMLQuantType.IQ2_XS,
            GGMLQuantType.IQ2_S, GGMLQuantType.IQ3_XXS, GGMLQuantType.IQ3_S,
        ):
            struct.pack_into("<H", out, base, d)
        elif qtype in (GGMLQuantType.Q4_K, GGMLQuantType.Q5_K):
            struct.pack_into("<HH", out, base, d, dmin)
        elif qtype == GGMLQuantType.Q2_K:
            struct.pack_into("<HH", out, base + 80, d, dmin)
        elif qtype == GGMLQuantType.Q3_K:
            struct.pack_into("<H", out, base + 108, d)
        elif qtype == GGMLQuantType.Q6_K:
            struct.pack_into("<H", out, base + 208, d)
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

def byte_to_gpt2():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    extra = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(bs, cs)}

b2u = byte_to_gpt2()
tokens = [b2u[b] for b in range(256)]
ttypes = [1] * 256
for pair in (b"he", b"ll", b"lo", b"wo", b"rl", b"ld", b"  ", b"\r\n"):
    tokens.append("".join(b2u[b] for b in pair))
    ttypes.append(1)
for s in ("<|endoftext|>", "<|im_start|>", "<|im_end|>"):
    tokens.append(s)
    ttypes.append(3)
while len(tokens) < VOCAB:
    tokens.append(f"[PAD{len(tokens)}]")
    ttypes.append(5)

ple_offsets = []
acc = 0
for sz in PLE_VOCAB_SIZES:
    ple_offsets.append(acc)
    acc += sz

nextn_layers = 1 if include_mtp else 0
block_count = trunk_layers + nextn_layers
recurrent = [(i + 1) % 4 != 0 for i in range(trunk_layers)] + ([False] if include_mtp else [])
compress_ratios = [0 if r else IDX_COMPRESS for r in recurrent]

metadata = [
    ("general.architecture", GGUFValueType.STRING, "qwen4exp"),
    ("general.name", GGUFValueType.STRING, "Qwen4 Runner Synthetic"),
    ("general.file_type", GGUFValueType.UINT32, 23),
    ("qwen4exp.block_count", GGUFValueType.UINT32, block_count),
    ("qwen4exp.nextn_predict_layers", GGUFValueType.UINT32, nextn_layers),
    ("qwen4exp.context_length", GGUFValueType.UINT32, context_length),
    ("qwen4exp.embedding_length", GGUFValueType.UINT32, HIDDEN),
    ("qwen4exp.embedding_length_per_layer_input", GGUFValueType.UINT32, PLE_HEAD_DIM),
    ("qwen4exp.expert_count", GGUFValueType.UINT32, EXPERTS),
    ("qwen4exp.expert_used_count", GGUFValueType.UINT32, TOP_K),
    ("qwen4exp.expert_feed_forward_length", GGUFValueType.UINT32, INTER),
    ("qwen4exp.expert_shared_feed_forward_length", GGUFValueType.UINT32, INTER),
    ("qwen4exp.full_attention_interval", GGUFValueType.UINT32, 4),
    ("qwen4exp.hyper_connection.count", GGUFValueType.UINT32, HC),
    ("qwen4exp.hyper_connection.low_rank", GGUFValueType.UINT32, HC_LOWRANK),
    ("qwen4exp.attention.head_count", GGUFValueType.UINT32, ATTN_HEADS),
    ("qwen4exp.attention.head_count_kv", GGUFValueType.UINT32, KV_HEADS),
    ("qwen4exp.attention.key_length", GGUFValueType.UINT32, HEAD_DIM),
    ("qwen4exp.attention.value_length", GGUFValueType.UINT32, HEAD_DIM),
    ("qwen4exp.attention.layer_norm_rms_epsilon", GGUFValueType.FLOAT32, 1e-6),
    ("qwen4exp.attention.recurrent_layers", GGUFValueType.ARRAY, (GGUFValueType.BOOL, recurrent)),
    ("qwen4exp.attention.compress_ratios", GGUFValueType.ARRAY, (GGUFValueType.UINT32, compress_ratios)),
    ("qwen4exp.attention.indexer.head_count", GGUFValueType.UINT32, IDX_HEADS),
    ("qwen4exp.attention.indexer.key_length", GGUFValueType.UINT32, IDX_DIM),
    ("qwen4exp.attention.indexer.top_k", GGUFValueType.UINT32, IDX_BUDGET),
    ("qwen4exp.rope.dimension_count", GGUFValueType.UINT32, ROPE_DIM),
    ("qwen4exp.rope.dimension_sections", GGUFValueType.ARRAY, (GGUFValueType.UINT32, [3, 3, 2, 0])),
    ("qwen4exp.rope.freq_base", GGUFValueType.FLOAT32, 10000000.0),
    ("qwen4exp.ssm.conv_kernel", GGUFValueType.UINT32, SSM_CONV),
    ("qwen4exp.ssm.group_count", GGUFValueType.UINT32, SSM_K_HEADS),
    ("qwen4exp.ssm.time_step_rank", GGUFValueType.UINT32, SSM_V_HEADS),
    ("qwen4exp.ssm.state_size", GGUFValueType.UINT32, SSM_STATE),
    ("qwen4exp.ssm.inner_size", GGUFValueType.UINT32, SSM_V_HEADS * SSM_STATE),
    ("qwen4exp.ple.layers", GGUFValueType.ARRAY, (GGUFValueType.UINT32, [1])),
    ("qwen4exp.ple.conv_kernel", GGUFValueType.UINT32, 4),
    ("qwen4exp.ple.ngram_size", GGUFValueType.UINT32, NGRAM_SIZE),
    ("qwen4exp.ple.heads_per_ngram", GGUFValueType.UINT32, HEADS_PER_NGRAM),
    ("qwen4exp.ple.eos_token_id", GGUFValueType.UINT32, EOS_ID),
    ("qwen4exp.ple.head_offsets", GGUFValueType.ARRAY, (GGUFValueType.UINT64, ple_offsets)),
    ("qwen4exp.ple.head_vocab_sizes", GGUFValueType.ARRAY, (GGUFValueType.UINT64, PLE_VOCAB_SIZES)),
    ("qwen4exp.ple.layer_multipliers", GGUFValueType.ARRAY, (GGUFValueType.UINT64, [1111111, 2222223, 3333335])),
    ("tokenizer.ggml.model", GGUFValueType.STRING, "gpt2"),
    ("tokenizer.ggml.pre", GGUFValueType.STRING, "qwen4"),
    ("tokenizer.ggml.tokens", GGUFValueType.ARRAY, (GGUFValueType.STRING, tokens)),
    ("tokenizer.ggml.token_type", GGUFValueType.ARRAY, (GGUFValueType.INT32, ttypes)),
    ("tokenizer.ggml.eos_token_id", GGUFValueType.UINT32, IM_END_ID),
    ("tokenizer.ggml.padding_token_id", GGUFValueType.UINT32, EOS_ID),
    ("split.no", GGUFValueType.UINT16, 0),
    ("split.count", GGUFValueType.UINT16, 2),
]

tensors = []
seed_id = [100]
def next_seed():
    seed_id[0] += 37
    return seed_id[0]

def add_f32(name, dims, lo, hi):
    count = 1
    for d in dims:
        count *= d
    tensors.append((name, dims, int(GGMLQuantType.F32), make_f32_tensor(count, lo, hi, next_seed())))

def add_bf16(name, dims, lo, hi):
    count = 1
    for d in dims:
        count *= d
    tensors.append((name, dims, int(GGMLQuantType.BF16), make_bf16_tensor(count, lo, hi, next_seed())))

def add_quant(name, dims, qtype, scale_mag=0.004):
    rows = 1
    for d in dims[1:]:
        rows *= d
    tensors.append((name, dims, int(qtype), make_finite_ggml(qtype, rows, dims[0], next_seed(), scale_mag)))

hc_dim = HC * HIDDEN
ple_embed_dim = PLE_HEAD_DIM * PLE_HEADS
key_dim = SSM_K_HEADS * SSM_STATE
val_dim = SSM_V_HEADS * SSM_STATE
conv_dim = 2 * key_dim + val_dim

add_bf16("token_embd.weight", (HIDDEN, VOCAB), -0.35, 0.35)
add_f32("output_hc_norm.weight", (hc_dim,), 0.85, 1.15)
add_bf16("output_hc_down.weight", (hc_dim, HC_LOWRANK), -0.05, 0.05)
add_bf16("output_hc_up.weight", (HC_LOWRANK, hc_dim), -0.05, 0.05)
add_quant("output.weight", (HIDDEN, VOCAB), GGMLQuantType.Q6_K, scale_mag=0.004)

layer_expert_types = [
    (GGMLQuantType.IQ2_XXS, GGMLQuantType.IQ2_XXS, GGMLQuantType.IQ3_S),
    (GGMLQuantType.IQ1_M,   GGMLQuantType.IQ1_M,   GGMLQuantType.IQ2_XXS),
    (GGMLQuantType.IQ3_XXS, GGMLQuantType.IQ3_XXS, GGMLQuantType.Q4_K),
    (GGMLQuantType.IQ2_S,   GGMLQuantType.IQ2_S,   GGMLQuantType.Q5_K),
    (GGMLQuantType.Q4_K,    GGMLQuantType.Q4_K,    GGMLQuantType.Q4_K),
]

for il in range(block_count):
    p = f"blk.{il}."
    g_t, u_t, d_t = layer_expert_types[il]
    add_quant(p + "ffn_gate_exps.weight", (HIDDEN, INTER, EXPERTS), g_t, scale_mag=0.002)
    add_quant(p + "ffn_up_exps.weight",   (HIDDEN, INTER, EXPERTS), u_t, scale_mag=0.002)
    add_quant(p + "ffn_down_exps.weight", (INTER, HIDDEN, EXPERTS), d_t, scale_mag=0.002)

    add_f32(p + "ffn_gate_inp.weight", (HIDDEN, EXPERTS), -0.15, 0.15)
    add_f32(p + "ffn_gate_inp_shexp.weight", (HIDDEN,), -0.10, 0.10)
    add_quant(p + "ffn_gate_shexp.weight", (HIDDEN, INTER), GGMLQuantType.Q8_0, scale_mag=0.001)
    add_quant(p + "ffn_up_shexp.weight",   (HIDDEN, INTER), GGMLQuantType.Q8_0, scale_mag=0.001)
    add_quant(p + "ffn_down_shexp.weight", (INTER, HIDDEN), GGMLQuantType.Q8_0, scale_mag=0.001)

    add_f32(p + "hc_attn_norm.weight", (hc_dim,), 0.85, 1.15)
    add_quant(p + "hc_attn_down_inject.weight", (hc_dim, HC_LOWRANK + HC), GGMLQuantType.Q8_0, scale_mag=0.0005)
    add_quant(p + "hc_attn_up.weight", (HC_LOWRANK, hc_dim), GGMLQuantType.Q8_0, scale_mag=0.0005)
    add_f32(p + "hc_ffn_norm.weight", (hc_dim,), 0.85, 1.15)
    add_quant(p + "hc_ffn_down_inject.weight", (hc_dim, HC_LOWRANK + HC), GGMLQuantType.Q8_0, scale_mag=0.0005)
    add_quant(p + "hc_ffn_up.weight", (HC_LOWRANK, hc_dim), GGMLQuantType.Q8_0, scale_mag=0.0005)

    if recurrent[il]:
        add_quant(p + "attn_qkv_gate.weight", (HIDDEN, conv_dim + val_dim),
                  GGMLQuantType.Q4_K if il == 0 else GGMLQuantType.Q5_K, scale_mag=0.003)
        add_f32(p + "ssm_conv1d.weight", (SSM_CONV, conv_dim), -0.25, 0.25)
        add_f32(p + "ssm_dt.bias", (SSM_V_HEADS,), -0.4, 0.4)
        add_f32(p + "ssm_a", (SSM_V_HEADS,), -0.5, -0.05)
        add_bf16(p + "ssm_beta_alpha.weight", (HIDDEN, 2 * SSM_V_HEADS), -0.08, 0.08)
        add_f32(p + "ssm_norm.weight", (SSM_STATE,), 0.85, 1.15)
        add_quant(p + "ssm_out.weight", (val_dim, HIDDEN), GGMLQuantType.Q8_0, scale_mag=0.001)
    else:
        add_quant(p + "attn_q.weight", (HIDDEN, ATTN_HEADS * HEAD_DIM * 2), GGMLQuantType.Q4_K, scale_mag=0.003)
        add_bf16(p + "attn_k.weight", (HIDDEN, KV_HEADS * HEAD_DIM), -0.08, 0.08)
        add_bf16(p + "attn_v.weight", (HIDDEN, KV_HEADS * HEAD_DIM), -0.08, 0.08)
        add_quant(p + "attn_output.weight", (ATTN_HEADS * HEAD_DIM, HIDDEN), GGMLQuantType.Q5_K, scale_mag=0.003)
        add_f32(p + "attn_q_norm.weight", (HEAD_DIM,), 0.85, 1.15)
        add_f32(p + "attn_k_norm.weight", (HEAD_DIM,), 0.85, 1.15)
        add_bf16(p + "indexer.q_proj.weight", (HIDDEN, IDX_HEADS * IDX_DIM), -0.12, 0.12)
        add_bf16(p + "indexer.k_proj.weight", (HIDDEN, IDX_DIM), -0.12, 0.12)
        add_f32(p + "indexer.q_norm.weight", (IDX_DIM,), 0.85, 1.15)
        add_f32(p + "indexer.k_norm.weight", (IDX_DIM,), 0.85, 1.15)

    if il == 1:
        add_bf16(p + "ple_key.weight", (ple_embed_dim, hc_dim), -0.05, 0.05)
        add_bf16(p + "ple_value.weight", (ple_embed_dim, HIDDEN), -0.05, 0.05)
        add_f32(p + "ple_norm_key.weight", (hc_dim,), 0.85, 1.15)
        add_f32(p + "ple_norm_query.weight", (hc_dim,), 0.85, 1.15)
        add_f32(p + "ple_norm_conv.weight", (hc_dim,), 0.85, 1.15)
        add_bf16(p + "ple_conv1d.weight", (4, hc_dim), -0.20, 0.20)

    if il >= trunk_layers:
        add_quant(p + "nextn.eh_proj.weight", (2 * HIDDEN, HIDDEN), GGMLQuantType.Q4_K, scale_mag=0.003)
        add_f32(p + "nextn.enorm.weight", (HIDDEN,), 0.85, 1.15)
        add_f32(p + "nextn.hnorm.weight", (hc_dim,), 0.85, 1.15)
        add_f32(p + "nextn.hc_head_norm.weight", (hc_dim,), 0.85, 1.15)
        add_quant(p + "nextn.hc_head_down.weight", (hc_dim, HC_LOWRANK), GGMLQuantType.Q4_K, scale_mag=0.002)
        add_quant(p + "nextn.hc_head_up.weight", (HC_LOWRANK, hc_dim), GGMLQuantType.Q4_K, scale_mag=0.002)

src_dir = work_dir / "gguf_src"
src_dir.mkdir(parents=True, exist_ok=True)
shard1 = src_dir / "Qwen4-Runner-00001-of-00002.gguf"
shard2 = src_dir / "Qwen4-Runner-00002-of-00002.gguf"
gguf_reader.write_gguf_v3(shard1, metadata=metadata, tensors=tensors)

ngram_qtype = GGMLQuantType[ngram_type_name]
ngram_bytes = make_finite_ggml(ngram_qtype, PLE_TABLE_ROWS, PLE_HEAD_DIM, seed=999, scale_mag=0.004)
gguf_reader.write_gguf_v3(
    shard2,
    metadata=[
        ("split.no", GGUFValueType.UINT16, 1),
        ("split.count", GGUFValueType.UINT16, 2),
    ],
    tensors=[("per_layer_token_embd.weight", (PLE_HEAD_DIM, PLE_TABLE_ROWS), int(ngram_qtype), ngram_bytes)],
)

out_dir = work_dir / "container"
bqa.build([shard1], out_dir, source_name=f"qwen4-runner-{ngram_type_name.lower()}", verify=True)
"""#

        let scriptFile = workDir.appendingPathComponent("emit_runner_v3.py")
        try pyScript.write(to: scriptFile, atomically: true, encoding: .utf8)

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = [
            "python3", scriptFile.path, root.path, workDir.path, ngramType, String(contextLength),
            includeMTP ? "1" : "0", String(trunkLayers),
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
            "synthetic v3 container builder failed: \(String(decoding: stderrData, as: UTF8.self))")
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

    // MARK: - 1. Memory Plan Rung & Width Selection (Real Qwen4-35B IQ3_XXS Census)

    func testMemoryPlanSelectionAcrossMobileAndMacBudgetsOnRealQwen4_35B_IQ3XXS() throws {
        let census = realQwen4_35B_IQ3XXS_Census()
        let policy = Qwen4GGMLMemoryPolicy(
            name: "TestPolicy",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 4 * (1 << 30),
            nonWeightGPUReserveBytes: NativeGPUResidencyAccounting.nonWeightWorkingSetReserveBytes)
        let positions = 4_096

        // 1. Physical floor calculation & below-floor refusal.
        let floorBytes = try Qwen4GGMLMemoryPlan.minimumFloorBytes(
            census: census, plannedPositions: positions, policy: policy)
        XCTAssertGreaterThan(floorBytes, 2_000_000_000)
        XCTAssertLessThan(floorBytes, 2_800_000_000)

        XCTAssertThrowsError(
            try Qwen4GGMLMemoryPlan.plan(
                census: census, budgetBytes: floorBytes - 1,
                plannedPositions: positions, policy: policy)
        ) { err in
            guard case RunError.budgetBelowMinimum(let declared, let minimum, let model) = err else {
                return XCTFail("expected RunError.budgetBelowMinimum, got \(err)")
            }
            XCTAssertEqual(declared, floorBytes - 1)
            XCTAssertEqual(minimum, floorBytes)
            XCTAssertEqual(model, .qwen4_35BA3B)
        }

        // 2. Ultra-tight mobile budget (floor + 32 MB): must select streamed Q6_K head + floor SLRU.
        let ultraTightBudget = floorBytes + 32_000_000
        let ultraTight = try Qwen4GGMLMemoryPlan.plan(
            census: census, budgetBytes: ultraTightBudget,
            plannedPositions: positions, policy: policy)
        XCTAssertEqual(ultraTight.rung, .streamedHeadStreamingSLRU)
        XCTAssertEqual(ultraTight.headBufferBytes, 0)
        if case .streamed(let rows) = ultraTight.headMode {
            XCTAssertGreaterThanOrEqual(rows, 1)
        } else {
            XCTFail("expected streamed head mode on ultra-tight budget")
        }
        XCTAssertFalse(ultraTight.isFullResidency)
        XCTAssertGreaterThanOrEqual(ultraTight.expertSlabWidth, 8)
        XCTAssertLessThan(ultraTight.expertSlabWidth, 256)
        XCTAssertLessThanOrEqual(ultraTight.requiredBytes, ultraTightBudget)

        // 3. Mobile 4 GB budget: resident head + intermediate SLRU slab.
        let mobile4GB = try Qwen4GGMLMemoryPlan.plan(
            census: census, budgetBytes: 4_000_000_000,
            plannedPositions: positions, policy: policy)
        XCTAssertEqual(mobile4GB.rung, .residentHeadStreamingSLRU)
        XCTAssertEqual(mobile4GB.headMode, .resident)
        XCTAssertEqual(mobile4GB.headBufferBytes, census.headBufferBytes)
        XCTAssertFalse(mobile4GB.isFullResidency)
        XCTAssertGreaterThan(mobile4GB.expertSlabWidth, 8)
        XCTAssertLessThan(mobile4GB.expertSlabWidth, 256)
        XCTAssertLessThanOrEqual(mobile4GB.requiredBytes, 4_000_000_000)

        // 4. Mobile 5.8 GB (8 GB iPhone ceiling) & 8 GB budgets: strictly wider SLRU slabs.
        let mobile58GB = try Qwen4GGMLMemoryPlan.plan(
            census: census, budgetBytes: 5_800_000_000,
            plannedPositions: positions, policy: policy)
        let mobile8GB = try Qwen4GGMLMemoryPlan.plan(
            census: census, budgetBytes: 8_000_000_000,
            plannedPositions: positions, policy: policy)
        XCTAssertEqual(mobile58GB.rung, .residentHeadStreamingSLRU)
        XCTAssertEqual(mobile8GB.rung, .residentHeadStreamingSLRU)
        XCTAssertGreaterThan(mobile58GB.expertSlabWidth, mobile4GB.expertSlabWidth)
        XCTAssertGreaterThan(mobile8GB.expertSlabWidth, mobile58GB.expertSlabWidth)
        XCTAssertLessThan(mobile8GB.expertSlabWidth, 256)
        XCTAssertLessThanOrEqual(mobile58GB.requiredBytes, 5_800_000_000)
        XCTAssertLessThanOrEqual(mobile8GB.requiredBytes, 8_000_000_000)

        // 5. Mac 16 GB & 64 GB budgets: automatic full residency fast path!
        let mac16GB = try Qwen4GGMLMemoryPlan.plan(
            census: census, budgetBytes: 16_000_000_000,
            plannedPositions: positions, policy: policy)
        XCTAssertEqual(mac16GB.rung, .fullResidency)
        XCTAssertTrue(mac16GB.isFullResidency)
        XCTAssertTrue(mac16GB.preloadFullResidency)
        XCTAssertEqual(mac16GB.expertSlabWidth, 256)
        XCTAssertEqual(mac16GB.headMode, .resident)
        XCTAssertEqual(mac16GB.initialKVCapacity, positions)
        XCTAssertLessThanOrEqual(mac16GB.requiredBytes, 16_000_000_000)

        let mac64GB = try Qwen4GGMLMemoryPlan.plan(
            census: census, budgetBytes: 64_000_000_000,
            plannedPositions: positions, policy: policy)
        XCTAssertEqual(mac64GB.rung, .fullResidency)
        XCTAssertEqual(mac64GB.expertSlabWidth, 256)
        XCTAssertTrue(mac64GB.isFullResidency)
        XCTAssertEqual(mac64GB.requiredBytes, mac16GB.requiredBytes)
    }

    func testMemoryPlanRespectsMaxBufferLengthResidencyCeilingAndPositionLimits() throws {
        let census = realQwen4_35B_IQ3XXS_Census()

        // 1. Tight `maximumBufferBytes` caps slab width even when total budget is 64 GB,
        //    AND automatically degrades head to `.streamed` when `maxBufferBytes < headBufferBytes` (A2).
        // Max layer stride is MTP 1,769,472 B -> 32 * 1,769,472 = 56,623,104 B (< 417 MB head,
        // so let's test BOTH > headBufferBytes and < headBufferBytes!).
        let cap128Policy = Qwen4GGMLMemoryPolicy(
            name: "CappedBufferResidentHead",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 420_000_000, // > 417 MB head, < 256 * 1.77 MB (~453 MB)
            nonWeightGPUReserveBytes: 256 << 20)
        let cappedResident = try Qwen4GGMLMemoryPlan.plan(
            census: census, budgetBytes: 64_000_000_000,
            plannedPositions: 1_024, policy: cap128Policy)
        XCTAssertEqual(cappedResident.expertSlabWidth, Int(420_000_000 / 1_769_472))
        XCTAssertFalse(cappedResident.isFullResidency)
        XCTAssertEqual(cappedResident.rung, .residentHeadStreamingSLRU)
        XCTAssertEqual(cappedResident.headMode, .resident)

        // When `maxBufferBytes < headBufferBytes` (e.g. 100 MB > 76.2 MB max dense stream,
        // < 417 MB head), planner must automatically degrade head to `.streamed(windowRows:)`
        // with each window <= maxBufferBytes!
        let cap100MBPolicy = Qwen4GGMLMemoryPolicy(
            name: "CappedBufferStreamedHead",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 100_000_000,
            nonWeightGPUReserveBytes: 256 << 20)
        let cappedStreamed = try Qwen4GGMLMemoryPlan.plan(
            census: census, budgetBytes: 64_000_000_000,
            plannedPositions: 1_024, policy: cap100MBPolicy)
        XCTAssertEqual(cappedStreamed.rung, .streamedHeadStreamingSLRU)
        XCTAssertEqual(cappedStreamed.headBufferBytes, 0)
        if case .streamed(let rows) = cappedStreamed.headMode {
            XCTAssertLessThanOrEqual(UInt64(rows) * census.headRowBytes, 100_000_000)
        } else {
            XCTFail("expected streamed head when maxBufferBytes < headBufferBytes")
        }

        // Dense stream exceeding `maxBufferBytes` refuses cleanly.
        let belowDensePolicy = Qwen4GGMLMemoryPolicy(
            name: "BelowDenseStream",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 32_000_000, // < 76.2 MB layer01 dense stream
            nonWeightGPUReserveBytes: 256 << 20)
        XCTAssertThrowsError(
            try Qwen4GGMLMemoryPlan.plan(
                census: census, budgetBytes: 64_000_000_000,
                plannedPositions: 1_024, policy: belowDensePolicy)
        ) { err in
            guard case RunError.budgetBelowMinimum = err else {
                return XCTFail("expected RunError.budgetBelowMinimum, got \(err)")
            }
        }

        // Single QSA KV buffer exceeding `maxBufferBytes` refuses cleanly.
        // At 1,048,576 positions, one QSA kCache is 2 * 256 * 4 * 1,048,576 = 2,147,483,648 B (2 GiB).
        let belowKVPolicy = Qwen4GGMLMemoryPolicy(
            name: "BelowQSAKV",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 1_000_000_000, // 1 GB < 2 GiB kCache
            nonWeightGPUReserveBytes: 256 << 20)
        XCTAssertThrowsError(
            try Qwen4GGMLMemoryPlan.plan(
                census: census, budgetBytes: 64_000_000_000,
                plannedPositions: 1_048_576, policy: belowKVPolicy)
        ) { err in
            guard case RunError.promptNotSupported = err else {
                return XCTFail("expected RunError.promptNotSupported when QSA KV exceeds maxBufferLength, got \(err)")
            }
        }

        // 2. Buffer limit below floor (`expertsPerToken * maxStride`) refuses cleanly.
        var zeroDenseCensus = census
        zeroDenseCensus.maxDenseStreamBufferBytes = 0
        let tinyBufPolicy = Qwen4GGMLMemoryPolicy(
            name: "TinyBuffer",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 4 * 1_769_472,
            nonWeightGPUReserveBytes: 256 << 20)
        XCTAssertThrowsError(
            try Qwen4GGMLMemoryPlan.plan(
                census: zeroDenseCensus, budgetBytes: 64_000_000_000,
                plannedPositions: 1_024, policy: tinyBufPolicy)
        ) { err in
            guard case RunError.budgetBelowMinimum = err else {
                return XCTFail("expected RunError.budgetBelowMinimum, got \(err)")
            }
        }

        // 3. GPU residency ceiling tighter than declared budget bounds width strictly.
        let residencyPolicy = Qwen4GGMLMemoryPolicy(
            name: "ResidencyBounded",
            residencyCeilingBytes: 5_000_000_000,
            maximumBufferBytes: 4 * (1 << 30),
            nonWeightGPUReserveBytes: 256 << 20)
        let resPlan = try Qwen4GGMLMemoryPlan.plan(
            census: census, budgetBytes: 64_000_000_000,
            plannedPositions: 2_048, policy: residencyPolicy)
        XCTAssertEqual(resPlan.effectiveBudgetBytes, 5_000_000_000)
        XCTAssertLessThanOrEqual(resPlan.requiredBytes, 5_000_000_000)
        XCTAssertFalse(resPlan.isFullResidency)

        // 4. `statedPrefillPassTokens > 1` is honored in `minimumFloorBytes` so
        //    `budgetBelowMinimum` never reports `declared >= minimum` (A7).
        let statedPassPolicy = Qwen4GGMLMemoryPolicy(
            name: "StatedPass64",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 4 * (1 << 30),
            nonWeightGPUReserveBytes: 256 << 20,
            statedPrefillPassTokens: 64)
        let floorPass1 = try Qwen4GGMLMemoryPlan.minimumFloorBytes(
            census: census, plannedPositions: 4_096,
            policy: Qwen4GGMLMemoryPolicy(residencyCeilingBytes: nil, maximumBufferBytes: 4 * (1 << 30)))
        let floorPass64 = try Qwen4GGMLMemoryPlan.minimumFloorBytes(
            census: census, plannedPositions: 4_096, policy: statedPassPolicy)
        XCTAssertGreaterThan(floorPass64, floorPass1)
        let betweenBudget = (floorPass1 + floorPass64) / 2
        XCTAssertThrowsError(
            try Qwen4GGMLMemoryPlan.plan(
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

        // 5. QSA sparse-selection transient buffers are priced past `firstSelectingPos` (A8).
        // For real Qwen4-35B (`indexerBudget=2048, compress=16 -> groupBudget=128, firstSelectingPos=2063`):
        let denseTransient = try census.transientStepBytes(
            prefillPassTokens: 64, plannedPositions: 1_024, headMode: .resident)
        let sparseTransient = try census.transientStepBytes(
            prefillPassTokens: 64, plannedPositions: 65_536, headMode: .resident)
        XCTAssertGreaterThan(sparseTransient, denseTransient)

        // 6. Planned positions exceeding `maximumPositionCount` refuses cleanly.
        XCTAssertThrowsError(
            try Qwen4GGMLMemoryPlan.plan(
                census: census, budgetBytes: 64_000_000_000,
                plannedPositions: census.maximumPositionCount + 1,
                policy: Qwen4GGMLMemoryPolicy(residencyCeilingBytes: nil))
        ) { err in
            guard case RunError.promptNotSupported = err else {
                return XCTFail("expected RunError.promptNotSupported, got \(err)")
            }
        }

        // 7. Overflow-safe arithmetic refuses overflowing strides cleanly instead of trapping.
        var overflowCensus = census
        overflowCensus.expertBundleStridesByLayer = [UInt64.max / 2, UInt64.max / 2, UInt64.max / 2]
        XCTAssertThrowsError(
            try Qwen4GGMLMemoryPlan.plan(
                census: overflowCensus, budgetBytes: 64_000_000_000,
                plannedPositions: 64, policy: Qwen4GGMLMemoryPolicy(residencyCeilingBytes: nil))
        ) { err in
            guard case RunError.pinPlanInvalid = err else {
                return XCTFail("expected RunError.pinPlanInvalid on UInt64 overflow, got \(err)")
            }
        }
    }

    // MARK: - 2. End-to-End Synthetic Container Tests (macOS)

    #if os(macOS)
    func testMemoryPlanMatchesLiveQwen4GGMLPassAccountingToTheByte() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("accounting-parity")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV3Container(in: workDir)
        let container = try Qwen4GGMLContainer(directory: containerURL)

        let policy = Qwen4GGMLMemoryPolicy(
            name: "ExactTest",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            defaultPrefillPassTokens: 4)
        let plan = try Qwen4GGMLMemoryPlan.plan(
            container: container,
            budgetBytes: 1 << 30,
            plannedPositions: 16,
            policy: policy)
        XCTAssertEqual(plan.rung, .fullResidency)
        XCTAssertEqual(plan.expertSlabWidth, container.config.routedExpertCount)
        XCTAssertEqual(plan.headMode, .resident)
        XCTAssertEqual(plan.initialKVCapacity, 16)
        XCTAssertEqual(plan.prefillPassTokens, 4)

        let pass = try Qwen4GGMLPass(
            container: container,
            configuration: plan.passConfiguration(),
            device: device)
        defer { pass.shutdown() }

        // Prefill exactly `plan.prefillPassTokens` so Workspace allocates at that exact width.
        _ = try pass.forward(tokens: [65, 66, 67, 68], allTokenLogits: false)
        let live = pass.memoryAccounting

        XCTAssertEqual(UInt64(live.denseStreamBytes), plan.denseStreamBytes)
        XCTAssertEqual(UInt64(live.expertSlabBytes), plan.expertSlabBytes)
        XCTAssertEqual(UInt64(live.headBufferBytes), plan.headBufferBytes)
        XCTAssertEqual(UInt64(live.stateBufferBytes), plan.stateBufferBytes)
        XCTAssertEqual(UInt64(live.workspaceBytes), plan.residentWorkspaceBytes)
        XCTAssertEqual(UInt64(live.quantKernelResidentBytes), plan.quantKernelResidentBytes)
        XCTAssertEqual(UInt64(live.mtpDenseStreamBytes), plan.mtpDenseStreamBytes)
        XCTAssertEqual(UInt64(live.mtpStateBytes), plan.mtpStateBytes)
        XCTAssertEqual(UInt64(live.mtpWorkspaceBytes), plan.mtpWorkspaceBytes)
        XCTAssertEqual(UInt64(live.rollbackBufferBytes), plan.rollbackBufferBytes)
        XCTAssertEqual(UInt64(live.totalResidentBytes), plan.totalResidentMetalBytes)
    }

    func testMemoryPlanMTPMatchesLiveQwen4GGMLPassAccountingToTheByteAndRealCensus() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("mtp-accounting-parity")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV3Container(in: workDir, includeMTP: true)
        let container = try Qwen4GGMLContainer(directory: containerURL)
        XCTAssertEqual(container.mtpExpertUnits, ["mtp00"])

        // Default MTP margin gate is `.calibrated` across policy initializers.
        XCTAssertEqual(Qwen4GGMLMemoryPolicy().mtpGate, .calibrated)
        XCTAssertEqual(Qwen4GGMLMemoryPolicy.forMac().mtpGate, .calibrated)
        XCTAssertEqual(
            Qwen4GGMLMemoryPolicy.forIOS(processLimitBytes: 4 << 30).mtpGate, .calibrated)
        XCTAssertEqual(Qwen4GGMLMemoryPolicy.current.mtpGate, .calibrated)

        for enableMTP in [false, true] {
            let policy = Qwen4GGMLMemoryPolicy(
                name: enableMTP ? "MTPOn" : "MTPOff",
                residencyCeilingBytes: nil,
                maximumBufferBytes: UInt64(device.maxBufferLength),
                nonWeightGPUReserveBytes: 64 << 20,
                defaultPrefillPassTokens: 4,
                enableMTP: enableMTP,
                maxVerifyTokens: 5,
                mtpGate: .anemll)
            let plan = try Qwen4GGMLMemoryPlan.plan(
                container: container,
                budgetBytes: 1 << 30,
                plannedPositions: 16,
                policy: policy)
            XCTAssertEqual(plan.enableMTP, enableMTP)
            if enableMTP {
                XCTAssertGreaterThan(plan.mtpDenseStreamBytes, 0)
                XCTAssertGreaterThan(plan.mtpStateBytes, 0)
                XCTAssertGreaterThan(plan.mtpWorkspaceBytes, 0)
                XCTAssertGreaterThan(plan.rollbackBufferBytes, 0)
            } else {
                XCTAssertEqual(plan.mtpDenseStreamBytes, 0)
                XCTAssertEqual(plan.mtpStateBytes, 0)
                XCTAssertEqual(plan.mtpWorkspaceBytes, 0)
                XCTAssertEqual(plan.rollbackBufferBytes, 0)
            }

            let pass = try Qwen4GGMLPass(
                container: container,
                configuration: plan.passConfiguration(),
                device: device)
            defer { pass.shutdown() }
            XCTAssertEqual(pass.hasMTP, enableMTP)

            // Prefill 4 tokens so workspace matches `plan.prefillPassTokens` (or `maxVerifyTokens`).
            _ = try pass.forward(tokens: [65, 66, 67, 68], allTokenLogits: false)
            let live = pass.memoryAccounting

            XCTAssertEqual(UInt64(live.denseStreamBytes), plan.denseStreamBytes)
            XCTAssertEqual(UInt64(live.expertSlabBytes), plan.expertSlabBytes)
            XCTAssertEqual(UInt64(live.headBufferBytes), plan.headBufferBytes)
            XCTAssertEqual(UInt64(live.stateBufferBytes), plan.stateBufferBytes)
            XCTAssertEqual(UInt64(live.workspaceBytes), plan.residentWorkspaceBytes)
            XCTAssertEqual(UInt64(live.quantKernelResidentBytes), plan.quantKernelResidentBytes)
            XCTAssertEqual(UInt64(live.mtpDenseStreamBytes), plan.mtpDenseStreamBytes)
            XCTAssertEqual(UInt64(live.mtpStateBytes), plan.mtpStateBytes)
            XCTAssertEqual(UInt64(live.mtpWorkspaceBytes), plan.mtpWorkspaceBytes)
            XCTAssertEqual(UInt64(live.rollbackBufferBytes), plan.rollbackBufferBytes)
            XCTAssertEqual(UInt64(live.totalResidentBytes), plan.totalResidentMetalBytes)
        }

        // Verify real Qwen4-35B IQ3_XXS census with `hasMTP == true` (33.9 MB mtp00 dense + ~71 MB rollback):
        var realMTPCensus = realQwen4_35B_IQ3XXS_Census()
        realMTPCensus.hasMTP = true
        realMTPCensus.mtpDenseStreamBytes = 33_947_648
        let autoPolicy = Qwen4GGMLMemoryPolicy(
            name: "RealMTPAuto",
            residencyCeilingBytes: nil,
            maximumBufferBytes: 4 * (1 << 30),
            nonWeightGPUReserveBytes: NativeGPUResidencyAccounting.nonWeightWorkingSetReserveBytes,
            enableMTP: nil,
            maxVerifyTokens: 5,
            mtpGate: .anemll)

        let plan16GB = try Qwen4GGMLMemoryPlan.plan(
            census: realMTPCensus, budgetBytes: 17_500_000_000, plannedPositions: 4_096, policy: autoPolicy)
        XCTAssertEqual(plan16GB.rung, .fullResidency)
        XCTAssertTrue(plan16GB.enableMTP)
        XCTAssertGreaterThan(plan16GB.rollbackBufferBytes, 70_000_000)
        XCTAssertLessThan(plan16GB.rollbackBufferBytes, 73_000_000)

        let plan4GB = try Qwen4GGMLMemoryPlan.plan(
            census: realMTPCensus, budgetBytes: 4_000_000_000, plannedPositions: 4_096, policy: autoPolicy)
        XCTAssertEqual(plan4GB.rung, .residentHeadStreamingSLRU)
        XCTAssertTrue(plan4GB.enableMTP)
        XCTAssertLessThanOrEqual(plan4GB.requiredBytes, 4_000_000_000)

        // Rung 3 `.streamed` with `enableMTP: true` strictly accounts for multi-row
        // `runStreamedHead` transient allocations (`winOutBuf` + host `slice` + host `assembled`).
        let streamedWindowRows = 16_384
        var streamedNonMTPPolicy = autoPolicy
        streamedNonMTPPolicy.prefersStreamedHead = true
        streamedNonMTPPolicy.streamedHeadWindowRows = streamedWindowRows
        streamedNonMTPPolicy.statedPrefillPassTokens = 8
        streamedNonMTPPolicy.enableMTP = false
        var streamedMTPPolicy = streamedNonMTPPolicy
        streamedMTPPolicy.enableMTP = true

        let planStreamedOff = try Qwen4GGMLMemoryPlan.plan(
            census: realMTPCensus, budgetBytes: 4_000_000_000, plannedPositions: 4_096,
            policy: streamedNonMTPPolicy)
        let planStreamedOn = try Qwen4GGMLMemoryPlan.plan(
            census: realMTPCensus, budgetBytes: 4_000_000_000, plannedPositions: 4_096,
            policy: streamedMTPPolicy)
        XCTAssertEqual(planStreamedOff.rung, .streamedHeadStreamingSLRU)
        XCTAssertEqual(planStreamedOn.rung, .streamedHeadStreamingSLRU)
        XCTAssertEqual(planStreamedOff.headMode, .streamed(windowRows: streamedWindowRows))
        XCTAssertEqual(planStreamedOn.headMode, .streamed(windowRows: streamedWindowRows))
        let clampedRows = UInt64(Swift.min(streamedWindowRows, realMTPCensus.vocabularySize))
        let maxVerify = UInt64(streamedMTPPolicy.maxVerifyTokens)
        let expectedStreamedMultiRowExtra =
            2 * maxVerify * clampedRows * 4 + maxVerify * UInt64(realMTPCensus.vocabularySize) * 4
        XCTAssertEqual(
            planStreamedOn.transientStepBytes,
            planStreamedOff.transientStepBytes + expectedStreamedMultiRowExtra)

        // Tight budget right above non-MTP physical floor falls back to `enableMTP == false` in auto mode,
        // while explicit `enableMTP: true` refuses cleanly with `budgetBelowMinimum`.
        let nonMTPFloor = try Qwen4GGMLMemoryPlan.minimumFloorBytes(
            census: realMTPCensus, plannedPositions: 4_096, policy: autoPolicy)
        let tightBudget = nonMTPFloor + 16_000_000
        let autoFallback = try Qwen4GGMLMemoryPlan.plan(
            census: realMTPCensus, budgetBytes: tightBudget, plannedPositions: 4_096, policy: autoPolicy)
        XCTAssertFalse(autoFallback.enableMTP)

        var forceMTPPolicy = autoPolicy
        forceMTPPolicy.enableMTP = true
        XCTAssertThrowsError(
            try Qwen4GGMLMemoryPlan.plan(
                census: realMTPCensus, budgetBytes: tightBudget, plannedPositions: 4_096, policy: forceMTPPolicy)
        ) { err in
            guard case RunError.budgetBelowMinimum(let declared, let minimum, _) = err else {
                return XCTFail("expected RunError.budgetBelowMinimum, got \(err)")
            }
            XCTAssertLessThan(declared, minimum)
        }
    }

    func testGreedyMTPSpeculativeDecodeMatchesNonMTPBitForBitWithStopMultiTurnAndCancel() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("mtp-greedy-parity")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV3Container(in: workDir, includeMTP: true)
        let container = try Qwen4GGMLContainer(directory: containerURL)

        let prompt = [65, 66, 67, 68, 69, 70]
        let maxNew = 8

        // Baseline: enableMTP == false (full residency).
        let offPolicy = Qwen4GGMLMemoryPolicy(
            name: "MTPOff",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            enableMTP: false)
        let offPlan = try Qwen4GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30, plannedPositions: 32, policy: offPolicy)
        let offSession = try Qwen4GGMLSession(
            container: container, plan: offPlan, device: device, stopTokenIDs: [266, 264])
        defer { offSession.shutdown() }
        let offTurn = try offSession.generate(
            inputTokenIDs: prompt, maxNewTokens: maxNew, sampling: .greedy)
        XCTAssertNil(offTurn.mtpStats)

        // Compare MTP ON in BOTH full-residency AND SLRU (`width = 2`, streamed head)!
        for (label, slabWidth, prefersStreamed) in [
            ("full-residency", nil as Int?, false),
            ("slru-w2-streamed", 2 as Int?, true),
        ] {
            let onPolicy = Qwen4GGMLMemoryPolicy(
                name: "MTPOn-\(label)",
                residencyCeilingBytes: nil,
                maximumBufferBytes: UInt64(device.maxBufferLength),
                nonWeightGPUReserveBytes: 64 << 20,
                streamedHeadWindowRows: 64,
                statedExpertSlabWidth: slabWidth,
                prefersStreamedHead: prefersStreamed,
                enableMTP: true,
                maxVerifyTokens: 5,
                mtpGate: nil)
            let onPlan = try Qwen4GGMLMemoryPlan.plan(
                container: container, budgetBytes: 1 << 30, plannedPositions: 32, policy: onPolicy)
            XCTAssertTrue(onPlan.enableMTP)
            let onSession = try Qwen4GGMLSession(
                container: container, plan: onPlan, device: device, stopTokenIDs: [266, 264])
            defer { onSession.shutdown() }

            let onTurn = try onSession.generate(
                inputTokenIDs: prompt, maxNewTokens: maxNew, sampling: .greedy)

            // Decision 4: 100% IDENTICAL token IDs AND bit-identical final logits!
            XCTAssertEqual(onTurn.generatedTokenIDs, offTurn.generatedTokenIDs, "\(label) token IDs")
            XCTAssertEqual(onTurn.lastLogitsDigest, offTurn.lastLogitsDigest, "\(label) logits digest")
            XCTAssertEqual(
                onTurn.lastTokenLogits.map(\.bitPattern),
                offTurn.lastTokenLogits.map(\.bitPattern),
                "\(label) bit-exact final logits")
            let stats = try XCTUnwrap(onTurn.mtpStats)
            XCTAssertTrue(stats.enabled)
            XCTAssertGreaterThan(stats.cycles.count, 0)
            XCTAssertNotNil(stats.tokensPerPass)
            XCTAssertNotNil(stats.acceptedShare)
            XCTAssertEqual(stats.totalEmitted, maxNew - 1)

            // Multi-turn continuation with MTP ON must also match MTP OFF bit-for-bit!
            if label == "full-residency" {
                let contTokens = [72, 73]
                let offTurn2 = try offSession.generate(
                    inputTokenIDs: contTokens, maxNewTokens: 5, sampling: .greedy)
                let onTurn2 = try onSession.generate(
                    inputTokenIDs: contTokens, maxNewTokens: 5, sampling: .greedy)
                XCTAssertEqual(onTurn2.generatedTokenIDs, offTurn2.generatedTokenIDs, "Turn 2 MTP parity")
                XCTAssertEqual(onTurn2.lastLogitsDigest, offTurn2.lastLogitsDigest, "Turn 2 MTP logits digest")
            }
        }

        // Stop-token termination mid-generation with MTP ON.
        let stopTok = offTurn.generatedTokenIDs[3]
        let mtpRunnerPolicy = Qwen4GGMLMemoryPolicy(
            name: "MTPRunner",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            enableMTP: true,
            maxVerifyTokens: 5,
            mtpGate: .anemll)
        let stopRunner = Qwen4GGMLDecodeRunner(
            policy: mtpRunnerPolicy, stopTokenIDs: [stopTok], device: device)
        let stopOutcome = await collect(try stopRunner.start(RunRequest(
            model: .qwen4_35BA3B, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: maxNew, workingDirectory: workDir)))
        XCTAssertNil(stopOutcome.error)
        XCTAssertEqual(stopOutcome.tokens.map(\.tokenID), Array(offTurn.generatedTokenIDs.prefix(4)))
        XCTAssertEqual(stopOutcome.summary?.finishReason, "eos")
        XCTAssertGreaterThan(stopOutcome.summary?.decodePass?.verifyPasses ?? 0, 0)

        // Cancellation with MTP ON via RunnerFacade.
        let cancelRunner = Qwen4GGMLDecodeRunner(
            policy: mtpRunnerPolicy, stopTokenIDs: [266, 264], device: device)
        let cancelOutcome = await collect(
            try cancelRunner.start(RunRequest(
                model: .qwen4_35BA3B, artifact: ArtifactReference(root: containerURL),
                prompt: .tokenIDs(prompt), memoryBudgetBytes: 1 << 30,
                maximumNewTokens: maxNew, workingDirectory: workDir)),
            cancelAfterTokens: 2)
        XCTAssertNil(cancelOutcome.error)
        XCTAssertTrue(cancelOutcome.cancelled)
        XCTAssertGreaterThanOrEqual(cancelOutcome.tokens.count, 2)
        XCTAssertEqual(
            cancelOutcome.tokens.map(\.tokenID),
            Array(offTurn.generatedTokenIDs.prefix(cancelOutcome.tokens.count)))
    }

    func testWaveB1HybridSAMPlusMTPBitExactGreedyAndReset() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("wave-b1-sam-mtp")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV3Container(in: workDir, includeMTP: true)
        let container = try Qwen4GGMLContainer(directory: containerURL)

        // 1. Run baseline (MTP off, SAM off) on a prompt that produces a known greedy sequence.
        let basePrompt = [65, 66, 67, 68, 69, 70, 71, 72]
        let offPolicy = Qwen4GGMLMemoryPolicy(
            name: "BaseOff",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            enableMTP: false)
        let offPlan = try Qwen4GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30, plannedPositions: 64, policy: offPolicy)
        let offSession = try Qwen4GGMLSession(
            container: container, plan: offPlan, device: device, stopTokenIDs: [266, 264])
        defer { offSession.shutdown() }

        let probeTurn = try offSession.generate(
            inputTokenIDs: basePrompt, maxNewTokens: 10, sampling: .greedy)
        let repeatedSuffix = [65, 66, 67, 68, 69, probeTurn.generatedTokenIDs[0]]
        let samPrompt = repeatedSuffix + [90, 91, 92, 93, 94] + Array(repeatedSuffix.prefix(5))

        offSession.reset()
        XCTAssertEqual(offSession.samDrafter.retainedTokenCount, 0)
        XCTAssertEqual(offSession.samDrafter.totalExtended, 0)
        let baseTurn = try offSession.generate(
            inputTokenIDs: samPrompt, maxNewTokens: 10, sampling: .greedy)
        XCTAssertEqual(offSession.samDrafter.totalExtended, offSession.consumedTokenIDs.count)

        // 2. Compare MTP-only (useSAM: false) AND Hybrid SAM+MTP (useSAM: true) across full-residency
        //    AND SLRU (width=2, streamed head) — all must match baseline with 0 bit diffs!
        for (label, slabWidth, prefersStreamed, useSAM) in [
            ("full-mtp-only", nil as Int?, false, false),
            ("full-hybrid-sam-mtp", nil as Int?, false, true),
            ("slru-hybrid-sam-mtp", 2 as Int?, true, true),
        ] {
            let policy = Qwen4GGMLMemoryPolicy(
                name: label,
                residencyCeilingBytes: nil,
                maximumBufferBytes: UInt64(device.maxBufferLength),
                nonWeightGPUReserveBytes: 64 << 20,
                streamedHeadWindowRows: 64,
                statedExpertSlabWidth: slabWidth,
                prefersStreamedHead: prefersStreamed,
                enableMTP: true,
                maxVerifyTokens: 5,
                mtpGate: nil)
            let plan = try Qwen4GGMLMemoryPlan.plan(
                container: container, budgetBytes: 1 << 30, plannedPositions: 64, policy: policy)
            let session = try Qwen4GGMLSession(
                container: container, plan: plan, device: device, stopTokenIDs: [266, 264])
            defer { session.shutdown() }

            let turn = try session.generate(
                inputTokenIDs: samPrompt, maxNewTokens: 10, sampling: .greedy, useSAM: useSAM)
            XCTAssertEqual(turn.generatedTokenIDs, baseTurn.generatedTokenIDs, "\(label) token IDs")
            XCTAssertEqual(turn.lastLogitsDigest, baseTurn.lastLogitsDigest, "\(label) logits digest")
            XCTAssertEqual(
                turn.lastTokenLogits.map(\.bitPattern),
                baseTurn.lastTokenLogits.map(\.bitPattern),
                "\(label) bit-exact final logits")
            XCTAssertEqual(session.samDrafter.totalExtended, session.consumedTokenIDs.count)
            let stats = try XCTUnwrap(turn.mtpStats)
            XCTAssertTrue(stats.enabled)
            if !useSAM {
                XCTAssertEqual(stats.samCycles, 0, "\(label): useSAM=false must have 0 SAM cycles")
            }

            // Multi-turn continuation with SAM + MTP must match baseline Turn 2 bit-for-bit!
            if label == "full-hybrid-sam-mtp" {
                let turn2Prompt = [80, 81, 82]
                let baseTurn2 = try offSession.generate(
                    inputTokenIDs: turn2Prompt, maxNewTokens: 6, sampling: .greedy)
                let samTurn2 = try session.generate(
                    inputTokenIDs: turn2Prompt, maxNewTokens: 6, sampling: .greedy, useSAM: true)
                XCTAssertEqual(samTurn2.generatedTokenIDs, baseTurn2.generatedTokenIDs, "Turn 2 SAM+MTP IDs")
                XCTAssertEqual(samTurn2.lastLogitsDigest, baseTurn2.lastLogitsDigest, "Turn 2 SAM+MTP digest")
                XCTAssertEqual(
                    samTurn2.lastTokenLogits.map(\.bitPattern),
                    baseTurn2.lastTokenLogits.map(\.bitPattern),
                    "Turn 2 SAM+MTP bit-exact logits")
            }

            // Verify reset() clears SAMDrafter cleanly.
            session.reset()
            XCTAssertEqual(session.samDrafter.retainedTokenCount, 0)
            XCTAssertEqual(session.samDrafter.totalExtended, 0)
        }

        // 3. Direct SAM hit verification: embed a repeated 5-token suffix ending in the actual
        //    first generated token (plus continuation) and verify SAM fires + 0 bit diffs!
        let triggerPrompt = [40, 41, 42, 43, 50, 51, 52, 53, 54, 40, 41, 42, 43]
        offSession.reset()
        let baseTrigger = try offSession.generate(
            inputTokenIDs: triggerPrompt, maxNewTokens: 6, sampling: .greedy)
        let exactFirst = baseTrigger.generatedTokenIDs[0]
        let guaranteedPrompt = [40, 41, 42, 43, exactFirst, 50, 51, 52, 53, 54, 40, 41, 42, 43]
        offSession.reset()
        let baseGuaranteed = try offSession.generate(
            inputTokenIDs: guaranteedPrompt, maxNewTokens: 6, sampling: .greedy)

        let samPolicy = Qwen4GGMLMemoryPolicy(
            name: "GuaranteedSAM",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            enableMTP: true,
            maxVerifyTokens: 5,
            mtpGate: nil)
        let samPlan = try Qwen4GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30, plannedPositions: 64, policy: samPolicy)
        let samSession = try Qwen4GGMLSession(
            container: container, plan: samPlan, device: device, stopTokenIDs: [266, 264])
        defer { samSession.shutdown() }
        let samGuaranteed = try samSession.generate(
            inputTokenIDs: guaranteedPrompt, maxNewTokens: 6, sampling: .greedy, useSAM: true)
        XCTAssertEqual(samGuaranteed.generatedTokenIDs, baseGuaranteed.generatedTokenIDs)
        XCTAssertEqual(samGuaranteed.lastLogitsDigest, baseGuaranteed.lastLogitsDigest)
        XCTAssertEqual(
            samGuaranteed.lastTokenLogits.map(\.bitPattern),
            baseGuaranteed.lastTokenLogits.map(\.bitPattern))
        if samGuaranteed.generatedTokenIDs[0] == exactFirst {
            XCTAssertGreaterThanOrEqual(
                samGuaranteed.mtpStats?.samCycles ?? 0, 1,
                "repeated 5-token suffix must trigger at least 1 hybrid SAM draft cycle")
        }
    }

    func testRunnerFacadeStreamingMatchesFloat64ReferenceTokenForToken() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("facade-parity")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV3Container(in: workDir)
        let container = try Qwen4GGMLContainer(directory: containerURL)

        // Compute float64 reference greedy tokens (prompt spans past QSA firstSelectingPosition=5).
        let prompt = [65, 66, 67, 68, 69, 70]
        let maxNew = 5
        let ref = try Qwen4GGMLReference(container: container)
        var refState = ref.makeState()
        var refTokens: [Int] = []
        var refOut = try ref.forward(tokens: prompt, state: &refState, allTokenLogits: false)
        refTokens.append(refOut.lastTokenArgmax)
        for _ in 1..<maxNew {
            refOut = try ref.decode(token: refTokens.last!, state: &refState)
            refTokens.append(refOut.lastTokenArgmax)
        }

        let policy = Qwen4GGMLMemoryPolicy(
            name: "MacTest",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 128 << 20,
            defaultPrefillPassTokens: 3)
        let runner = Qwen4GGMLDecodeRunner(
            policy: policy,
            sampling: .greedy,
            stopTokenIDs: [266, 264],
            decodesTokenText: true,
            allowTokenizerSlice: true,
            device: device)

        XCTAssertFalse(runner.capabilities.requiresMLX)
        XCTAssertTrue(runner.capabilities.acceptsTextPrompts)

        let request = RunRequest(
            model: .qwen4_35BA3B,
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
        XCTAssertEqual(outcome.accepted[0].residency?.plan, Qwen4GGMLMemoryRung.fullResidency.rawValue)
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
        XCTAssertNotNil(summary.text)
        XCTAssertNotNil(summary.finalTelemetry.instrumentation?.expert)

        // Also verify `.text` prompt path through Qwen4Tokenizer.
        let textRequest = RunRequest(
            model: .qwen4_35BA3B,
            artifact: ArtifactReference(root: containerURL),
            prompt: .text("hello"),
            memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 2,
            workingDirectory: workDir)
        let textSession = try runner.start(textRequest)
        let textOutcome = await collect(textSession)
        XCTAssertNil(textOutcome.error)
        XCTAssertEqual(textOutcome.tokens.count, 2)
    }

    func testTightBudgetStreamingMatchesFullResidencyBitIdentically() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("tight-vs-full")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV3Container(in: workDir)
        let container = try Qwen4GGMLContainer(directory: containerURL)
        let census = try Qwen4GGMLMemoryCensus(container: container)

        let prompt = [65, 66, 67, 68, 69, 70]
        let maxNew = 5
        let positions = prompt.count + maxNew - 1

        // Arm A: Automatic full residency (`width == 4`, `.resident` head, `prefillPassTokens == 6`).
        let fullPolicy = Qwen4GGMLMemoryPolicy(
            name: "FullResidency",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            defaultPrefillPassTokens: 6,
            statedPrefillPassTokens: 6)
        let fullPlan = try Qwen4GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30,
            plannedPositions: positions, policy: fullPolicy)
        XCTAssertEqual(fullPlan.rung, .fullResidency)
        XCTAssertTrue(fullPlan.isFullResidency)
        XCTAssertEqual(fullPlan.expertSlabWidth, 4)
        XCTAssertEqual(fullPlan.headMode, .resident)
        XCTAssertEqual(fullPlan.prefillPassTokens, 6)

        // Arm B: Exact tight budget with the same `prefillPassTokens == 6` that forces
        // the planner to automatically select `.streamed(windowRows: 64)` head and floor
        // SLRU slab (`width == 2 == expertsPerToken`), while keeping honest non-weight
        // GPU reserve so `Qwen4BudgetSentry` runs unconditionally (A3).
        let tightPolicy = Qwen4GGMLMemoryPolicy(
            name: "TightFloor",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            defaultPrefillPassTokens: 6,
            statedPrefillPassTokens: 6,
            streamedHeadWindowRows: 64,
            mapsCleanResidentWeights: false)
        var probeFloorPolicy = tightPolicy
        probeFloorPolicy.statedExpertSlabWidth = container.config.expertsPerToken
        probeFloorPolicy.prefersStreamedHead = true
        let exactFloorAtPass6 = try Qwen4GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30,
            plannedPositions: positions, policy: probeFloorPolicy)
        let tightBudget = exactFloorAtPass6.requiredBytes
        let tightPlan = try Qwen4GGMLMemoryPlan.plan(
            container: container, budgetBytes: tightBudget,
            plannedPositions: positions, policy: tightPolicy)
        XCTAssertEqual(tightPlan.rung, .streamedHeadStreamingSLRU)
        XCTAssertFalse(tightPlan.isFullResidency)
        XCTAssertEqual(tightPlan.expertSlabWidth, container.config.expertsPerToken)
        XCTAssertEqual(tightPlan.headBufferBytes, 0)
        XCTAssertEqual(tightPlan.headMode, .streamed(windowRows: 64))
        XCTAssertEqual(tightPlan.prefillPassTokens, fullPlan.prefillPassTokens)

        // Direct session comparison: bit-identical tokens AND bit-identical float32 logits!
        let fullSession = try Qwen4GGMLSession(
            container: container, plan: fullPlan, device: device, stopTokenIDs: [266, 264])
        defer { fullSession.shutdown() }
        let fullTurn = try fullSession.generate(
            inputTokenIDs: prompt, maxNewTokens: maxNew, sampling: .greedy)

        let tightSession = try Qwen4GGMLSession(
            container: container, plan: tightPlan, device: device, stopTokenIDs: [266, 264])
        defer { tightSession.shutdown() }
        let tightTurn = try tightSession.generate(
            inputTokenIDs: prompt, maxNewTokens: maxNew, sampling: .greedy)

        XCTAssertEqual(tightTurn.generatedTokenIDs, fullTurn.generatedTokenIDs)
        XCTAssertEqual(tightTurn.lastLogitsDigest, fullTurn.lastLogitsDigest)
        XCTAssertEqual(
            tightTurn.lastTokenLogits.map(\.bitPattern),
            fullTurn.lastTokenLogits.map(\.bitPattern),
            "DECISIONS.md #4: tight streaming SLRU + streamed head must produce bit-identical logits to full residency")

        // Also verify through `RunnerFacade` end-to-end.
        let fullRunner = Qwen4GGMLDecodeRunner(
            policy: fullPolicy, stopTokenIDs: [266, 264], device: device)
        let tightRunner = Qwen4GGMLDecodeRunner(
            policy: tightPolicy, stopTokenIDs: [266, 264], device: device)

        let fullOutcome = await collect(try fullRunner.start(RunRequest(
            model: .qwen4_35BA3B, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: maxNew, workingDirectory: workDir)))
        let tightOutcome = await collect(try tightRunner.start(RunRequest(
            model: .qwen4_35BA3B, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt), memoryBudgetBytes: tightBudget,
            maximumNewTokens: maxNew, workingDirectory: workDir)))

        XCTAssertNil(fullOutcome.error)
        XCTAssertNil(tightOutcome.error)
        XCTAssertEqual(tightOutcome.summary?.tokenIDs, fullOutcome.summary?.tokenIDs)
        XCTAssertEqual(tightOutcome.summary?.logitsDigest, fullOutcome.summary?.logitsDigest)
        XCTAssertEqual(tightOutcome.accepted.first?.residency?.plan, Qwen4GGMLMemoryRung.streamedHeadStreamingSLRU.rawValue)
        XCTAssertEqual(fullOutcome.accepted.first?.residency?.plan, Qwen4GGMLMemoryRung.fullResidency.rawValue)
    }

    func testStopTokensCancellationMaximumPositionCountSeededSamplingAndShutdown() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("lifecycle")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV3Container(in: workDir, contextLength: 8)
        let container = try Qwen4GGMLContainer(directory: containerURL)

        let policy = Qwen4GGMLMemoryPolicy(
            name: "Lifecycle",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20)
        let prompt = [65, 66, 67]

        // 1. Discover first greedy token so we can test stop-token termination deterministically.
        let probePlan = try Qwen4GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30, plannedPositions: 8, policy: policy)
        let probeSession = try Qwen4GGMLSession(
            container: container, plan: probePlan, device: device, stopTokenIDs: [266])
        let probeTurn = try probeSession.generate(inputTokenIDs: prompt, maxNewTokens: 4)
        XCTAssertEqual(probeTurn.generatedTokenIDs.count, 4)
        let firstGenerated = probeTurn.generatedTokenIDs[0]

        // 2. Clean `shutdown()`: idempotent, drops resident buffers to 0, rejects further calls.
        probeSession.shutdown()
        probeSession.shutdown()
        XCTAssertTrue(probeSession.isShutDown)
        XCTAssertEqual(probeSession.pass.memoryAccounting.denseStreamBytes, 0)
        XCTAssertEqual(probeSession.pass.memoryAccounting.expertSlabBytes, 0)
        XCTAssertEqual(probeSession.pass.memoryAccounting.headBufferBytes, 0)
        XCTAssertThrowsError(try probeSession.generate(inputTokenIDs: prompt, maxNewTokens: 1)) { err in
            guard case Qwen4GGMLPassError.shutDown = err else {
                return XCTFail("expected Qwen4GGMLPassError.shutDown, got \(err)")
            }
        }

        // 3. Stop-token handling via `RunnerFacade`: terminates on token 0 with `eos`.
        let stopRunner = Qwen4GGMLDecodeRunner(
            policy: policy, stopTokenIDs: [firstGenerated], device: device)
        let stopOutcome = await collect(try stopRunner.start(RunRequest(
            model: .qwen4_35BA3B, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 5, workingDirectory: workDir)))
        XCTAssertNil(stopOutcome.error)
        XCTAssertEqual(stopOutcome.tokens.map(\.tokenID), [firstGenerated])
        XCTAssertEqual(stopOutcome.summary?.finishReason, "eos")

        // 4. `maximumPositionCount = 8` enforcement: 3 prompt + 7 new -> 9 positions > 8 refused.
        let runner = Qwen4GGMLDecodeRunner(policy: policy, stopTokenIDs: [266], device: device)
        let overflowOutcome = await collect(try runner.start(RunRequest(
            model: .qwen4_35BA3B, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 7, workingDirectory: workDir)))
        guard case .some(RunError.promptNotSupported) = overflowOutcome.error else {
            return XCTFail("expected RunError.promptNotSupported past maximumPositionCount, got \(String(describing: overflowOutcome.error))")
        }

        // Exact boundary (3 prompt + 6 new -> 8 positions) succeeds!
        let boundaryOutcome = await collect(try runner.start(RunRequest(
            model: .qwen4_35BA3B, artifact: ArtifactReference(root: containerURL),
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
        let cancelContainerURL = try buildSyntheticV3Container(in: cancelWorkDir, contextLength: 128)
        let cancelRunner = Qwen4GGMLDecodeRunner(policy: policy, stopTokenIDs: [], device: device)
        let cancelOutcome = await collect(
            try cancelRunner.start(RunRequest(
                model: .qwen4_35BA3B, artifact: ArtifactReference(root: cancelContainerURL),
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
            model: .qwen4_35BA3B, artifact: ArtifactReference(root: cancelContainerURL),
            prompt: .tokenIDs(prompt), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: cancelOutcome.tokens.count, workingDirectory: cancelWorkDir)))
        XCTAssertNil(cancelPrefixRef.error)
        XCTAssertEqual(cancelOutcome.summary?.tokenIDs, cancelPrefixRef.tokens.map(\.tokenID))

        // 6. Seeded sampling & repetition penalty determinism.
        let sampling = SamplingParameters(temperature: 0.85, topP: 0.9, seed: 4242)
        let sampledRunner = Qwen4GGMLDecodeRunner(
            policy: policy, sampling: sampling, repetitionPenalty: 1.25,
            stopTokenIDs: [266], device: device)
        let sampleA = await collect(try sampledRunner.start(RunRequest(
            model: .qwen4_35BA3B, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 4, workingDirectory: workDir)))
        let sampleB = await collect(try sampledRunner.start(RunRequest(
            model: .qwen4_35BA3B, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 4, workingDirectory: workDir)))
        XCTAssertNil(sampleA.error)
        XCTAssertNil(sampleB.error)
        XCTAssertEqual(sampleA.summary?.tokenIDs, sampleB.summary?.tokenIDs)
        XCTAssertEqual(sampleA.summary?.logitsDigest, sampleB.summary?.logitsDigest)
    }

    func testMultiTurnHeldSessionContinuationMatchesFloat64Reference() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("multi-turn")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV3Container(in: workDir)
        let container = try Qwen4GGMLContainer(directory: containerURL)

        let turn1Prompt = [65, 66, 67]
        let turn2Continuation = [70, 71]
        let turn3Continuation = [72, 73]

        // Discover the 3rd generated token of Turn 1 so we can set it as Turn 1's stop token
        // while asking `maxNewTokens = 12` (giving `initialKVCapacity = 14`, enough to cover
        // Turn 2's continuation cleanly while Turn 3 intentionally grows past 14 to test A1).
        let ref = try Qwen4GGMLReference(container: container)
        var refState = ref.makeState()
        var ref1 = try ref.forward(tokens: turn1Prompt, state: &refState, allTokenLogits: false)
        var refGen1 = [ref1.lastTokenArgmax]
        for _ in 1..<3 {
            ref1 = try ref.decode(token: refGen1.last!, state: &refState)
            refGen1.append(ref1.lastTokenArgmax)
        }
        let closingID = refGen1[2]

        let key0 = Qwen4ChatHistory.start(template: "ggml-test")
        let key1User = Qwen4ChatHistory.adding(role: "user", text: "u1", to: key0)
        let decodeAnswer: @Sendable ([Int]) -> String = { ids in
            ids.map(String.init).joined(separator: ",")
        }

        let policy = Qwen4GGMLMemoryPolicy(
            name: "MultiTurn",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20)

        // Turn 1: `maxNewTokens = 12` -> `initialKVCapacity = 14`, stops early on `closingID` at 3 tokens!
        let chat1 = Qwen4ChatContext(
            conversationID: "conv-ggml-1",
            historyKeyBeforeUser: key0,
            historyKeyThroughUser: key1User,
            continuationTokenIDs: [],
            decodeAnswer: decodeAnswer)
        let runner1 = Qwen4GGMLDecodeRunner(
            chat: chat1, policy: policy, stopTokenIDs: [closingID], device: device)
        let out1 = await collect(try runner1.start(RunRequest(
            model: .qwen4_35BA3B, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(turn1Prompt), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 12, workingDirectory: workDir)))
        XCTAssertNil(out1.error)
        let gen1 = try XCTUnwrap(out1.summary?.tokenIDs)
        XCTAssertEqual(gen1, refGen1)
        XCTAssertEqual(out1.summary?.finishReason, "eos")
        XCTAssertEqual(Qwen4GGMLHeldSessions.heldConversationID, "conv-ggml-1")
        // Verify A6: `ActiveHeldModelStore` tracks the held GGML session.
        XCTAssertEqual(ActiveHeldModelStore.activeKind, .qwen4GGML)

        // Turn 2: `plannedPositions = 5 + 3 + 3 - 1 = 10 <= 14` -> continues held session cleanly!
        let key1Assistant = Qwen4ChatHistory.adding(
            role: "assistant", text: decodeAnswer(gen1), to: key1User)
        let key2User = Qwen4ChatHistory.adding(role: "user", text: "u2", to: key1Assistant)
        let chat2 = Qwen4ChatContext(
            conversationID: "conv-ggml-1",
            historyKeyBeforeUser: key1Assistant,
            historyKeyThroughUser: key2User,
            continuationTokenIDs: turn2Continuation,
            decodeAnswer: decodeAnswer)
        let runner2 = Qwen4GGMLDecodeRunner(
            chat: chat2, policy: policy, stopTokenIDs: [266], device: device)
        let fullTranscriptTurn2 = turn1Prompt + gen1 + turn2Continuation
        let out2 = await collect(try runner2.start(RunRequest(
            model: .qwen4_35BA3B, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(fullTranscriptTurn2), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 3, workingDirectory: workDir)))
        XCTAssertNil(out2.error)
        let gen2 = try XCTUnwrap(out2.summary?.tokenIDs)
        XCTAssertEqual(gen2.count, 3)
        XCTAssertTrue(
            out2.logs.contains { $0.contains("continued from held GGML state") },
            "Turn 2 should continue the warm held GGML session: \(out2.logs)")

        let turn2Fed = [refGen1.last!] + turn2Continuation
        var ref2 = try ref.forward(tokens: turn2Fed, state: &refState, allTokenLogits: false)
        var refGen2 = [ref2.lastTokenArgmax]
        for _ in 1..<3 {
            ref2 = try ref.decode(token: refGen2.last!, state: &refState)
            refGen2.append(ref2.lastTokenArgmax)
        }
        XCTAssertEqual(gen2, refGen2)

        // Turn 3 (F-B9 part 1): grow `maxNewTokens = 16` past Turn 1's `initialKVCapacity = 14`.
        // Because the grown QSA state fits cleanly within the `1 GiB` budget without changing
        // slab/head/MTP layout, the runner grows QSA KV in place and continues the held session
        // (zero re-prefill from token 0), reports Turn 3's larger `plannedNativeBytes`, and
        // matches the Float64 reference bit-for-bit!
        let key2Assistant = Qwen4ChatHistory.adding(
            role: "assistant", text: decodeAnswer(gen2), to: key2User)
        let key3User = Qwen4ChatHistory.adding(role: "user", text: "u3", to: key2Assistant)
        let chat3 = Qwen4ChatContext(
            conversationID: "conv-ggml-1",
            historyKeyBeforeUser: key2Assistant,
            historyKeyThroughUser: key3User,
            continuationTokenIDs: turn3Continuation,
            decodeAnswer: decodeAnswer)
        let runner3 = Qwen4GGMLDecodeRunner(
            chat: chat3, policy: policy, stopTokenIDs: [266], device: device)
        let fullTranscriptTurn3 = fullTranscriptTurn2 + gen2 + [266] + turn3Continuation
        let out3 = await collect(try runner3.start(RunRequest(
            model: .qwen4_35BA3B, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(fullTranscriptTurn3), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 16, workingDirectory: workDir)))
        XCTAssertNil(out3.error)
        let gen3 = try XCTUnwrap(out3.summary?.tokenIDs)
        XCTAssertEqual(gen3.count, 16)
        XCTAssertTrue(
            out3.logs.contains { $0.contains("continued from held GGML state") },
            "Turn 3 growing QSA KV within budget must reuse held session without re-prefill: \(out3.logs)")
        let plannedTurn2 = try XCTUnwrap(out2.summary?.decodePass?.plannedNativeBytes)
        let plannedTurn3 = try XCTUnwrap(out3.summary?.decodePass?.plannedNativeBytes)
        XCTAssertGreaterThan(plannedTurn3, plannedTurn2)

        let turn3Fed = [refGen2.last!, closingID] + turn3Continuation
        var ref3 = try ref.forward(tokens: turn3Fed, state: &refState, allTokenLogits: false)
        var refGen3 = [ref3.lastTokenArgmax]
        for _ in 1..<16 {
            ref3 = try ref.decode(token: refGen3.last!, state: &refState)
            refGen3.append(ref3.lastTokenArgmax)
        }
        XCTAssertEqual(gen3, refGen3, "grown held QSA KV continuation must match Float64 reference")

        // Turn 4 (budget ceiling guard): tighten the budget above `nonWeightGPUReserveBytes`
        // (so `validate` passes) but strictly below `plannedTurn3` -> runner must NOT silently
        // exceed budget and must refuse cleanly while preserving the held session.
        let key3Assistant = Qwen4ChatHistory.adding(
            role: "assistant", text: decodeAnswer(gen3), to: key3User)
        let key4User = Qwen4ChatHistory.adding(role: "user", text: "u4", to: key3Assistant)
        let chat4 = Qwen4ChatContext(
            conversationID: "conv-ggml-1",
            historyKeyBeforeUser: key3Assistant,
            historyKeyThroughUser: key4User,
            continuationTokenIDs: turn3Continuation,
            decodeAnswer: decodeAnswer)
        let runner4 = Qwen4GGMLDecodeRunner(
            chat: chat4, policy: policy, stopTokenIDs: [266], device: device)
        let fullTranscriptTurn4 = fullTranscriptTurn3 + gen3 + [closingID] + turn3Continuation
        let tightRefusalBudget = policy.nonWeightGPUReserveBytes + 1
        XCTAssertLessThan(tightRefusalBudget, policy.nonWeightGPUReserveBytes + plannedTurn3)
        let out4 = await collect(try runner4.start(RunRequest(
            model: .qwen4_35BA3B, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(fullTranscriptTurn4), memoryBudgetBytes: tightRefusalBudget,
            maximumNewTokens: 4, workingDirectory: workDir)))
        guard case RunError.budgetBelowMinimum? = out4.error else {
            return XCTFail("expected budget refusal when grown KV exceeds declared budget, got \(String(describing: out4.error))")
        }
        // Held session is preserved on budget refusal.
        XCTAssertEqual(Qwen4GGMLHeldSessions.heldConversationID, "conv-ggml-1")

        // Verify A6: `ActiveHeldModelStore.releaseAll()` drops `Qwen4GGMLHeldSessions` cleanly.
        XCTAssertEqual(ActiveHeldModelStore.activeKind, .qwen4GGML)
        ActiveHeldModelStore.releaseAll()
        XCTAssertNil(Qwen4GGMLHeldSessions.heldConversationID)
        XCTAssertEqual(ActiveHeldModelStore.activeKind, .none)
    }

    /// Regression test for A2: when `qsaStates.isEmpty == true` (`numberOfLayers = 2`,
    /// `fullAttentionInterval = 4`) and `mtpQSAState != nil` (`includeMTP = true`), multi-turn
    /// dynamic QSA reuse MUST price and reserve `mtpQSAState` accurately so live `mtpStateBytes`
    /// never exceeds `candidate.mtpStateBytes` or `declaredBudgetBytes` (`DECISIONS.md` entry 1).
    func testMultiTurnMTPOnlyQSAGrowthRespectsTightBudgetWithoutOverDoubling() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("mtp-only-qsa-growth")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV3Container(
            in: workDir, includeMTP: true, trunkLayers: 2)
        let container = try Qwen4GGMLContainer(directory: containerURL)
        XCTAssertEqual(container.config.numberOfLayers, 2)
        XCTAssertEqual(container.config.layerKinds.filter { $0 == .sparseAttention }.count, 0)
        XCTAssertFalse(container.mtpExpertUnits.isEmpty)

        let policy = Qwen4GGMLMemoryPolicy(
            name: "MTPOnlyQSA",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            enableMTP: true)

        // Direct pass projection check: with `qsaStates.isEmpty` and `mtpQSAState.capacity == 10`,
        // `projectedQSACapacity(forRequiredTokens: 12, exact: false)` must double `10 -> 20`
        // (matching `ensureMTPQSACapacity`), and `exact: true` must return `12`.
        let directPass = try Qwen4GGMLPass(
            container: container,
            configuration: .init(initialKVCapacity: 10, enableMTP: true),
            device: device)
        defer { directPass.shutdown() }
        XCTAssertNil(directPass.qsaKVCapacity)
        XCTAssertEqual(directPass.mtpQSAKVCapacity, 10)
        XCTAssertEqual(directPass.projectedQSACapacity(forRequiredTokens: 12, exact: false), 20)
        XCTAssertEqual(directPass.projectedQSACapacity(forRequiredTokens: 12, exact: true), 12)
        try directPass.reserveQSACapacity(requiredTokens: 12, exact: true)
        XCTAssertEqual(directPass.mtpQSAKVCapacity, 12)
        XCTAssertEqual(
            UInt64(directPass.memoryAccounting.mtpStateBytes),
            directPass.projectedMTPStateBufferBytes(forQSACapacity: 12))

        // End-to-end runner check under a tight budget that fits `exactCap` tokens
        // for `mtpQSAState`, but is strictly smaller than `doubledCap = 16` tokens!
        let decodeAnswer: @Sendable ([Int]) -> String = { ids in ids.map(String.init).joined(separator: ",") }
        let key0 = Qwen4ChatHistory.start(template: "mtp-only-qsa")
        let key1User = Qwen4ChatHistory.adding(role: "user", text: "u1", to: key0)
        // Turn 1: prompt [65, 66, 67] (3) + maxNewTokens 6 - 1 => initialKVCapacity = 8.
        let runner1 = Qwen4GGMLDecodeRunner(
            chat: Qwen4ChatContext(
                conversationID: "conv-mtp-only-qsa",
                historyKeyBeforeUser: key0,
                historyKeyThroughUser: key1User,
                continuationTokenIDs: [],
                decodeAnswer: decodeAnswer),
            policy: policy, stopTokenIDs: [266], device: device)
        let out1 = await collect(try runner1.start(RunRequest(
            model: .qwen4_35BA3B, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs([65, 66, 67]), memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 6, workingDirectory: workDir)))
        XCTAssertNil(out1.error)
        let gen1 = try XCTUnwrap(out1.summary?.tokenIDs)
        let hitStop = gen1.last == 266
        let consumedAfterTurn1 = 3 + gen1.count - 1
        let prefixOverhead = hitStop ? 1 : 2
        // Choose continuation length so Turn 2's `plannedPositions` is strictly in `9...14`
        // (`> initialKVCapacity = 8`, `< doubledCap = 16`).
        let targetTurn2Positions = Swift.max(11, consumedAfterTurn1 + prefixOverhead + 1)
        let contLen = targetTurn2Positions - consumedAfterTurn1 - prefixOverhead
        XCTAssertGreaterThan(contLen, 0)
        XCTAssertGreaterThan(targetTurn2Positions, 8)
        XCTAssertLessThan(targetTurn2Positions, 16)
        let continuation = Array(repeating: 70, count: contLen)

        let planAtExact = try Qwen4GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30,
            plannedPositions: targetTurn2Positions, policy: policy)
        let planAtDoubled = try Qwen4GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30,
            plannedPositions: 16, policy: policy)
        XCTAssertGreaterThan(planAtDoubled.mtpStateBytes, planAtExact.mtpStateBytes)
        let tightBudget = planAtExact.requiredBytes
        XCTAssertLessThan(tightBudget, planAtDoubled.requiredBytes)

        let key1Asst = Qwen4ChatHistory.adding(role: "assistant", text: decodeAnswer(gen1), to: key1User)
        let key2User = Qwen4ChatHistory.adding(role: "user", text: "u2", to: key1Asst)
        let runner2 = Qwen4GGMLDecodeRunner(
            chat: Qwen4ChatContext(
                conversationID: "conv-mtp-only-qsa",
                historyKeyBeforeUser: key1Asst,
                historyKeyThroughUser: key2User,
                continuationTokenIDs: continuation,
                decodeAnswer: decodeAnswer),
            policy: policy, stopTokenIDs: [266], device: device)
        let fullTurn2Prompt =
            [65, 66, 67] + gen1 + (hitStop ? [] : [266]) + continuation
        let out2 = await collect(try runner2.start(RunRequest(
            model: .qwen4_35BA3B, artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(fullTurn2Prompt), memoryBudgetBytes: tightBudget,
            maximumNewTokens: 1, workingDirectory: workDir)))
        XCTAssertNil(out2.error)
        XCTAssertTrue(
            out2.logs.contains { $0.contains("continued from held GGML state") },
            "Turn 2 must reuse held MTP-only-QSA session within tight budget: \(out2.logs)")
        // Live `mtpState`, dirty footprint, and total resident Metal bytes (from RunAcceptance)
        // must match the exact plan at `targetTurn2Positions` (not over-doubled 16) and stay
        // strictly within `tightBudget` (`DECISIONS.md` entry 1)!
        let accepted = try XCTUnwrap(out2.accepted.first)
        let residency = try XCTUnwrap(accepted.residency)
        let liveResidentTotal = residency.residentBytes.values.reduce(0, +)
        let liveResidentMetal = liveResidentTotal + planAtExact.quantKernelResidentBytes
        let liveDirtyMetal = liveResidentMetal >= planAtExact.cleanMappedResidentBytes
            ? liveResidentMetal - planAtExact.cleanMappedResidentBytes : 0
        XCTAssertEqual(
            residency.residentBytes["mtpState"],
            planAtExact.mtpStateBytes,
            "grown MTP QSA state must match exact plan at \(targetTurn2Positions) (not over-doubled 16)")
        XCTAssertLessThan(
            residency.residentBytes["mtpState"] ?? UInt64.max,
            planAtDoubled.mtpStateBytes,
            "grown MTP QSA state must not over-double to 16 tokens")
        XCTAssertLessThanOrEqual(
            liveResidentMetal,
            planAtExact.totalResidentMetalBytes,
            "grown MTP QSA total resident Metal bytes must not exceed exact plan at \(targetTurn2Positions)")
        XCTAssertLessThanOrEqual(
            liveDirtyMetal + planAtExact.pleHostCacheBytes + planAtExact.transientStepBytes
                + policy.nonWeightGPUReserveBytes,
            tightBudget,
            "grown MTP QSA dirty footprint must stay within tight declared budget")
        let requiredBytes = try XCTUnwrap(residency.requiredBytes)
        XCTAssertLessThanOrEqual(requiredBytes, tightBudget)
        Qwen4GGMLHeldSessions.releaseAll()
    }

    func testResidencyCeilingSingleReserveDeductionAndStreamingUTF8Decoding() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("residency-and-utf8")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV3Container(in: workDir)
        let container = try Qwen4GGMLContainer(directory: containerURL)

        // 1. Verify A4: `residencyCeilingBytes` deducts `nonWeightGPUReserveBytes` ONCE (not twice).
        // Set `reserve = 128 MiB` and `residencyCeilingBytes = entry + plan.requiredBytes + 16 MiB`.
        // If reserve were double-deducted, `effectiveBudget` would fall 112 MiB below `requiredBytes`
        // and refuse; with single deduction, it admits cleanly!
        let reserve: UInt64 = 128 << 20
        let basePolicy = Qwen4GGMLMemoryPolicy(
            name: "SingleReserveProbe",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: reserve)
        let basePlan = try Qwen4GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30,
            plannedPositions: 4, policy: basePolicy)

        let entryFootprint = ProcessFootprint.current()?.footprintBytes ?? 0
        let entryGPU = NativeGPUResidencyAccounting.currentGPUAllocatedBytes(device: device)
        let entryBaseline = Swift.max(entryFootprint, entryGPU)
        // Only +32 MiB margin above single-deduction requirement (far less than 128 MiB double-deduction).
        let tightResidencyCeiling = entryBaseline + basePlan.requiredBytes + (32 << 20)
        var residencyPolicy = basePolicy
        residencyPolicy.residencyCeilingBytes = tightResidencyCeiling

        let runner = Qwen4GGMLDecodeRunner(
            policy: residencyPolicy,
            stopTokenIDs: [266, 264],
            decodesTokenText: true,
            allowTokenizerSlice: true,
            device: device)
        let out = await collect(try runner.start(RunRequest(
            model: .qwen4_35BA3B,
            artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs([65, 66, 67]),
            memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 2,
            workingDirectory: workDir)))
        XCTAssertNil(out.error, "residencyCeilingBytes must not double-deduct nonWeightGPUReserveBytes: \(String(describing: out.error))")
        XCTAssertEqual(out.accepted.first?.residency?.plan, Qwen4GGMLMemoryRung.fullResidency.rawValue)

        // 2. Verify A5: `Qwen4Tokenizer.streamingDecoder()` handles split multi-byte UTF-8
        //    (3-byte CJK '中' = E4 B8 AD, 4-byte emoji '🚀' = F0 9F 9A 80) across single-byte
        //    tokens with zero U+FFFD corruption.
        let tokenizer = try container.loadTokenizer(allowSlice: true)
        let utf8Sample = "中🚀"
        let tokenIDs = try tokenizer.encode(utf8Sample)
        XCTAssertGreaterThanOrEqual(tokenIDs.count, 7) // single-byte tokens in synthetic slice
        var streamDec = tokenizer.streamingDecoder()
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

    func testTraceSuiteParserAndVerifierEndToEndOnSyntheticV3Container() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("trace-verifier")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV3Container(in: workDir)
        let container = try Qwen4GGMLContainer(directory: containerURL)

        let prompt = [65, 66, 67, 68, 69, 70]
        let ref = try Qwen4GGMLReference(container: container)
        var refState = ref.makeState()
        var refOut = try ref.forward(tokens: prompt, state: &refState, allTokenLogits: false)
        var expectedTokens = [refOut.lastTokenArgmax]
        for _ in 1..<4 {
            refOut = try ref.decode(token: expectedTokens.last!, state: &refState)
            expectedTokens.append(refOut.lastTokenArgmax)
        }

        // Write a trace file in the exact `traces_IQ3_XXS.json` schema.
        let traceJSON: [String: Any] = [
            "model_family": "qwen4",
            "variant": "IQ3_XXS",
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
                                    "logprob": -0.01,
                                    "margin_top1_top2": 4.25,
                                ]
                            },
                        ]
                    ],
                ]
            ],
        ]
        let traceURL = workDir.appendingPathComponent("traces_IQ3_XXS.json")
        let data = try JSONSerialization.data(withJSONObject: traceJSON, options: [.prettyPrinted])
        try data.write(to: traceURL)

        let suite = try Qwen4GGMLTraceSuite.load(from: traceURL)
        XCTAssertEqual(suite.model_family, "qwen4")
        XCTAssertEqual(suite.variant, "IQ3_XXS")
        let standing = try XCTUnwrap(suite.traces["standing"])
        let turn0 = try XCTUnwrap(standing.turns.first)

        let policy = Qwen4GGMLMemoryPolicy(
            name: "TraceTest",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20)
        let session = try Qwen4GGMLSession(
            directory: containerURL,
            budgetBytes: 1 << 30,
            plannedPositions: 32,
            policy: policy,
            device: device,
            stopTokenIDs: [266, 264])
        defer { session.shutdown() }

        let report = try Qwen4GGMLTraceVerifier.verify(
            session: session, traceName: "standing", turn: turn0)
        XCTAssertTrue(report.isExactMatch, report.summaryLine)
        XCTAssertEqual(report.matchedPrefixTokens, expectedTokens.count)
        XCTAssertGreaterThan(report.residentMetalBytes, 0)
        XCTAssertEqual(report.planRung, .fullResidency)
        XCTAssertEqual(report.expertHitRate, 1.0, accuracy: 1e-9)
        XCTAssertTrue(report.summaryLine.contains("EXACT 4/4"))
    }

    func testSLRUOverlapEnvToggleMatchesSyncBitForBitAcrossSessionMTPAndSingleTokenDecode() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("slru-overlap-env-parity")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV3Container(in: workDir, includeMTP: true)
        let container = try Qwen4GGMLContainer(directory: containerURL)

        let priorEnv = ProcessInfo.processInfo.environment["MINIRUN_GGML_OVERLAP"]
        defer {
            if let priorEnv {
                setenv("MINIRUN_GGML_OVERLAP", priorEnv, 1)
            } else {
                unsetenv("MINIRUN_GGML_OVERLAP")
            }
        }

        // Default when unset must be enabled (`true`).
        unsetenv("MINIRUN_GGML_OVERLAP")
        XCTAssertTrue(Qwen4GGMLPass.Configuration.defaultEnableSLRUOverlap)

        let prompt = [65, 66, 67, 68, 69, 70]
        let ref = try Qwen4GGMLReference(container: container)
        var refState = ref.makeState()
        var refOut = try ref.forward(tokens: prompt, state: &refState, allTokenLogits: false)
        var expectedTokens = [refOut.lastTokenArgmax]
        for _ in 1..<8 {
            refOut = try ref.decode(token: expectedTokens.last!, state: &refState)
            expectedTokens.append(refOut.lastTokenArgmax)
        }

        let turn0 = Qwen4GGMLTraceSuite.Turn(
            turn: 0,
            prompt_token_count: prompt.count,
            prompt_token_ids: prompt,
            prompt_token_ids_sha256: nil,
            generated_token_count: expectedTokens.count,
            generated_token_ids: expectedTokens,
            generated_token_ids_sha256: nil,
            generated_text: nil,
            stop_type: "length",
            elapsed_s: nil,
            timings: nil,
            steps: [])

        for (label, slabWidth, enableMTP) in [
            ("slru-w2-single-token", 2, false),
            ("slru-w2-narrow-mtp", 2, true),
            ("slru-w3-union-mtp", 3, true),
            ("full-residency-guard", 4, true),
        ] {
            var policy = Qwen4GGMLMemoryPolicy(
                name: "OverlapParity-\(label)",
                residencyCeilingBytes: nil,
                maximumBufferBytes: UInt64(device.maxBufferLength),
                nonWeightGPUReserveBytes: 64 << 20)
            policy.statedExpertSlabWidth = slabWidth
            policy.enableMTP = enableMTP
            policy.maxVerifyTokens = 4
            let plan = try Qwen4GGMLMemoryPlan.plan(
                container: container,
                budgetBytes: 1 << 30,
                plannedPositions: 32,
                policy: policy)

            setenv("MINIRUN_GGML_OVERLAP", "0", 1)
            XCTAssertFalse(Qwen4GGMLPass.Configuration.defaultEnableSLRUOverlap)
            let syncSession = try Qwen4GGMLSession(
                container: container, plan: plan, device: device, stopTokenIDs: [266, 264])
            defer { syncSession.shutdown() }
            XCTAssertFalse(syncSession.pass.configuration.enableSLRUOverlap)

            setenv("MINIRUN_GGML_OVERLAP", "1", 1)
            XCTAssertTrue(Qwen4GGMLPass.Configuration.defaultEnableSLRUOverlap)
            let overlapSession = try Qwen4GGMLSession(
                container: container, plan: plan, device: device, stopTokenIDs: [266, 264])
            defer { overlapSession.shutdown() }
            XCTAssertTrue(overlapSession.pass.configuration.enableSLRUOverlap)

            // 0 B extra Metal workspace footprint.
            XCTAssertEqual(
                overlapSession.pass.memoryAccounting,
                syncSession.pass.memoryAccounting,
                "\(label): overlap must add 0 B Metal footprint")

            let syncReport = try Qwen4GGMLTraceVerifier.verify(
                session: syncSession, traceName: label, turn: turn0)
            let overlapReport = try Qwen4GGMLTraceVerifier.verify(
                session: overlapSession, traceName: label, turn: turn0)

            XCTAssertTrue(syncReport.isExactMatch, "\(label) sync: \(syncReport.summaryLine)")
            XCTAssertTrue(overlapReport.isExactMatch, "\(label) overlap: \(overlapReport.summaryLine)")
            XCTAssertEqual(overlapReport.residentMetalBytes, syncReport.residentMetalBytes)
            XCTAssertEqual(
                overlapSession.pass.readLastLogitsRow(0).map(\.bitPattern),
                syncSession.pass.readLastLogitsRow(0).map(\.bitPattern),
                "\(label): final logits must have literal 0 bit diffs between MINIRUN_GGML_OVERLAP=0 and 1")
        }
    }

    func testConcurrentEncoderEnvToggleMatchesSerialBitForBitAcrossSessionMTPAndSingleTokenDecode() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("concurrent-encoder-env-parity")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV3Container(in: workDir, includeMTP: true)
        let container = try Qwen4GGMLContainer(directory: containerURL)

        let priorEnv = ProcessInfo.processInfo.environment["MINIRUN_GGML_CONCURRENT"]
        defer {
            if let priorEnv {
                setenv("MINIRUN_GGML_CONCURRENT", priorEnv, 1)
            } else {
                unsetenv("MINIRUN_GGML_CONCURRENT")
            }
        }

        // Default when unset must be enabled (`true`).
        unsetenv("MINIRUN_GGML_CONCURRENT")
        XCTAssertTrue(Qwen4GGMLPass.Configuration.defaultEnableConcurrentEncoder)

        let prompt = [65, 66, 67, 68, 69, 70]
        let ref = try Qwen4GGMLReference(container: container)
        var refState = ref.makeState()
        var refOut = try ref.forward(tokens: prompt, state: &refState, allTokenLogits: false)
        var expectedTokens = [refOut.lastTokenArgmax]
        for _ in 1..<8 {
            refOut = try ref.decode(token: expectedTokens.last!, state: &refState)
            expectedTokens.append(refOut.lastTokenArgmax)
        }

        let turn0 = Qwen4GGMLTraceSuite.Turn(
            turn: 0,
            prompt_token_count: prompt.count,
            prompt_token_ids: prompt,
            prompt_token_ids_sha256: nil,
            generated_token_count: expectedTokens.count,
            generated_token_ids: expectedTokens,
            generated_token_ids_sha256: nil,
            generated_text: nil,
            stop_type: "length",
            elapsed_s: nil,
            timings: nil,
            steps: [])

        for (label, slabWidth, enableMTP) in [
            ("slru-w2-single-token", 2, false),
            ("slru-w2-narrow-mtp", 2, true),
            ("slru-w3-union-mtp", 3, true),
            ("full-residency-single-token", 4, false),
            ("full-residency-mtp", 4, true),
        ] {
            var policy = Qwen4GGMLMemoryPolicy(
                name: "ConcurrentParity-\(label)",
                residencyCeilingBytes: nil,
                maximumBufferBytes: UInt64(device.maxBufferLength),
                nonWeightGPUReserveBytes: 64 << 20)
            policy.statedExpertSlabWidth = slabWidth
            policy.enableMTP = enableMTP
            policy.maxVerifyTokens = 4
            let plan = try Qwen4GGMLMemoryPlan.plan(
                container: container,
                budgetBytes: 1 << 30,
                plannedPositions: 32,
                policy: policy)

            setenv("MINIRUN_GGML_CONCURRENT", "0", 1)
            XCTAssertFalse(Qwen4GGMLPass.Configuration.defaultEnableConcurrentEncoder)
            let serialSession = try Qwen4GGMLSession(
                container: container, plan: plan, device: device, stopTokenIDs: [266, 264])
            defer { serialSession.shutdown() }
            XCTAssertFalse(serialSession.pass.configuration.enableConcurrentEncoder)

            setenv("MINIRUN_GGML_CONCURRENT", "1", 1)
            XCTAssertTrue(Qwen4GGMLPass.Configuration.defaultEnableConcurrentEncoder)
            let concSession = try Qwen4GGMLSession(
                container: container, plan: plan, device: device, stopTokenIDs: [266, 264])
            defer { concSession.shutdown() }
            XCTAssertTrue(concSession.pass.configuration.enableConcurrentEncoder)

            // 0 B extra Metal workspace footprint.
            XCTAssertEqual(
                concSession.pass.memoryAccounting,
                serialSession.pass.memoryAccounting,
                "\(label): concurrent encoder must add 0 B Metal footprint")

            let serialReport = try Qwen4GGMLTraceVerifier.verify(
                session: serialSession, traceName: label, turn: turn0)
            let concReport = try Qwen4GGMLTraceVerifier.verify(
                session: concSession, traceName: label, turn: turn0)

            XCTAssertTrue(serialReport.isExactMatch, "\(label) serial: \(serialReport.summaryLine)")
            XCTAssertTrue(concReport.isExactMatch, "\(label) concurrent: \(concReport.summaryLine)")
            XCTAssertEqual(concReport.residentMetalBytes, serialReport.residentMetalBytes)
            XCTAssertEqual(
                concSession.pass.readLastLogitsRow(0).map(\.bitPattern),
                serialSession.pass.readLastLogitsRow(0).map(\.bitPattern),
                "\(label): final logits must have literal 0 bit diffs between MINIRUN_GGML_CONCURRENT=0 and 1")
        }
    }
    #endif

    // MARK: - 3. Zero MLX / MLXBridge Import Assertion

    func testCleanMappingFootprintCreditOnRealQwen4_35B_IQ3XXSCensusAndGuardrails() throws {
        var strides = Array(repeating: UInt64(1_179_648), count: 40)
        strides.append(1_769_472)
        func makeCensus(clean: Bool) -> Qwen4GGMLMemoryCensus {
            Qwen4GGMLMemoryCensus(
                numberOfLayers: 40,
                gdnLayerCount: 30,
                qsaLayerCount: 10,
                hiddenSize: 2_048,
                vocabularySize: 248_320,
                maximumPositionCount: 1_048_576,
                hyperConnectionCount: 4,
                hyperConnectionLowRank: 256,
                linearKeyHeadCount: 16,
                linearValueHeadCount: 32,
                linearKeyHeadDimension: 128,
                linearValueHeadDimension: 128,
                linearConvolutionKernel: 4,
                attentionHeadCount: 16,
                keyValueHeadCount: 2,
                attentionHeadDimension: 256,
                rotaryDimension: 64,
                indexerHeadCount: 4,
                indexerHeadDimension: 128,
                indexerCompressRatio: 16,
                routedExpertCount: 256,
                expertsPerToken: 8,
                expertIntermediateSize: 512,
                sharedExpertIntermediateSize: 512,
                pleEmbedDimension: 2_048,
                pleConvolutionKernel: 4,
                ngramSize: 3,
                ngramHeadCount: 16,
                layerDenseStreamBytes: 1_490_000_000,
                maxDenseStreamBufferBytes: 76_218_368,
                finalMixerBytes: 8_421_376,
                headBufferBytes: 417_177_600,
                headRowBytes: 1_680,
                embeddingRowBytes: 4_096,
                engramPageBytes: 4_096,
                engramFileBytes: 21_845_839_872,
                expertBundleStridesByLayer: strides,
                hasPLE: true,
                hasMTP: true,
                mtpDenseStreamBytes: 45_088_768,
                mapsCleanResidentWeights: clean)
        }

        let externalCensus = makeCensus(clean: false)
        let internalCensus = makeCensus(clean: true)
        XCTAssertFalse(externalCensus.mapsCleanResidentWeights)
        XCTAssertEqual(externalCensus.cleanMappableDenseBytes, 0)
        XCTAssertEqual(externalCensus.cleanMappableHeadBytes, 0)
        XCTAssertEqual(externalCensus.cleanMappableMTPDenseBytes, 0)
        XCTAssertTrue(internalCensus.mapsCleanResidentWeights)
        XCTAssertEqual(
            internalCensus.cleanMappableDenseBytes,
            internalCensus.layerDenseStreamBytes + internalCensus.finalMixerBytes)
        XCTAssertEqual(internalCensus.cleanMappableHeadBytes, internalCensus.headBufferBytes)
        XCTAssertEqual(internalCensus.cleanMappableMTPDenseBytes, internalCensus.mtpDenseStreamBytes)

        let basePolicy = Qwen4GGMLMemoryPolicy(
            name: "Mac64",
            physicalMemoryBytes: 64 << 30,
            residencyCeilingBytes: nil,
            maximumBufferBytes: 4 << 30,
            nonWeightGPUReserveBytes: NativeGPUResidencyAccounting.nonWeightWorkingSetReserveBytes)
        let positions = 4_096

        // 1. 4.0 GB budget: external drive gets 0 clean credit (~33 slots); internal gets +1.96 GB -> >= 60 slots!
        let ext4GB = try Qwen4GGMLMemoryPlan.plan(
            census: externalCensus, budgetBytes: 4_000_000_000,
            plannedPositions: positions, policy: basePolicy)
        let int4GB = try Qwen4GGMLMemoryPlan.plan(
            census: internalCensus, budgetBytes: 4_000_000_000,
            plannedPositions: positions, policy: basePolicy)
        XCTAssertEqual(ext4GB.cleanMappedResidentBytes, 0)
        XCTAssertEqual(ext4GB.totalWorkingSetBytes, ext4GB.requiredBytes)
        XCTAssertLessThan(ext4GB.expertSlabWidth, 40)

        let expectedClean =
            internalCensus.layerDenseStreamBytes + internalCensus.finalMixerBytes
            + internalCensus.headBufferBytes + internalCensus.mtpDenseStreamBytes
        XCTAssertEqual(int4GB.cleanMappedResidentBytes, expectedClean)
        XCTAssertGreaterThanOrEqual(int4GB.expertSlabWidth, 60)
        XCTAssertGreaterThan(int4GB.expertSlabWidth, ext4GB.expertSlabWidth + 30)
        XCTAssertLessThanOrEqual(int4GB.requiredBytes, 4_000_000_000)
        XCTAssertEqual(
            int4GB.totalWorkingSetBytes,
            int4GB.requiredBytes + int4GB.cleanMappedResidentBytes)
        XCTAssertEqual(
            int4GB.totalResidentMetalBytes,
            int4GB.dirtyResidentMetalBytes + int4GB.cleanMappedResidentBytes)

        // 2. Policy opt-out (`mapsCleanResidentWeights: false`) matches external accounting identically;
        //    meanwhile `bypassesFileCache: true` (for streamed reads) does NOT disable clean mapping.
        var noCleanPolicy = basePolicy
        noCleanPolicy.mapsCleanResidentWeights = false
        let optOut4GB = try Qwen4GGMLMemoryPlan.plan(
            census: internalCensus, budgetBytes: 4_000_000_000,
            plannedPositions: positions, policy: noCleanPolicy)
        XCTAssertEqual(optOut4GB.cleanMappedResidentBytes, 0)
        XCTAssertEqual(optOut4GB.expertSlabWidth, ext4GB.expertSlabWidth)
        XCTAssertEqual(optOut4GB.requiredBytes, ext4GB.requiredBytes)

        var bypassStreamPolicy = basePolicy
        bypassStreamPolicy.bypassesFileCache = true
        let bypass4GB = try Qwen4GGMLMemoryPlan.plan(
            census: internalCensus, budgetBytes: 4_000_000_000,
            plannedPositions: positions, policy: bypassStreamPolicy)
        XCTAssertEqual(bypass4GB.cleanMappedResidentBytes, expectedClean)
        XCTAssertEqual(bypass4GB.expertSlabWidth, int4GB.expertSlabWidth)
        XCTAssertTrue(bypass4GB.bypassesFileCache)

        // 3. 16 GB Mac reaches full 256/256 residency on internal storage (even at 14 GB dirty budget
        //    where external storage cannot reach 256/256).
        let mac16Policy = Qwen4GGMLMemoryPolicy(
            name: "Mac16",
            physicalMemoryBytes: 16 << 30,
            residencyCeilingBytes: nil,
            maximumBufferBytes: 4 << 30,
            nonWeightGPUReserveBytes: NativeGPUResidencyAccounting.nonWeightWorkingSetReserveBytes)
        let intMac16 = try Qwen4GGMLMemoryPlan.plan(
            census: internalCensus, budgetBytes: 14_000_000_000,
            plannedPositions: positions, policy: mac16Policy)
        let extMac16 = try Qwen4GGMLMemoryPlan.plan(
            census: externalCensus, budgetBytes: 14_000_000_000,
            plannedPositions: positions, policy: mac16Policy)
        XCTAssertEqual(intMac16.rung, .fullResidency)
        XCTAssertEqual(intMac16.expertSlabWidth, 256)
        XCTAssertTrue(intMac16.isFullResidency)
        XCTAssertLessThan(extMac16.expertSlabWidth, 256)

        // 4. GPU `residencyCeilingBytes` strictly caps `totalResidentMetalBytes` and `totalWorkingSetBytes`.
        var resCappedPolicy = basePolicy
        resCappedPolicy.residencyCeilingBytes = 5_000_000_000
        let resCapped = try Qwen4GGMLMemoryPlan.plan(
            census: internalCensus, budgetBytes: 64_000_000_000,
            plannedPositions: positions, policy: resCappedPolicy)
        XCTAssertEqual(resCapped.cleanMappedResidentBytes, expectedClean)
        XCTAssertLessThanOrEqual(resCapped.totalResidentMetalBytes, 5_000_000_000)
        XCTAssertLessThanOrEqual(resCapped.totalWorkingSetBytes, 5_000_000_000)
        XCTAssertFalse(resCapped.isFullResidency)

        // 5. Physical RAM / process-limit safety margin caps total working set (dirty + clean)
        //    on 8 GiB iOS device via `forIOS(...)` (`3/4` of `min(processLimit, phys)`) AND
        //    keeps macOS (`processLimitBytes == nil`) at `15/16` of physical RAM.
        let giB: UInt64 = 1 << 30
        let ios8GiBPolicy = Qwen4GGMLMemoryPolicy.forIOS(
            processLimitBytes: 6_442_450_944,
            physicalMemoryBytes: 8 * giB,
            residencyCeilingBytes: nil,
            maximumBufferBytes: 4 * giB)
        let ios58GB = try Qwen4GGMLMemoryPlan.plan(
            census: internalCensus, budgetBytes: 5_800_000_000,
            plannedPositions: positions, policy: ios8GiBPolicy)
        XCTAssertLessThanOrEqual(ios58GB.requiredBytes, 6_442_450_944 - (6_442_450_944 / 4))
        XCTAssertLessThanOrEqual(ios58GB.totalWorkingSetBytes, 8 * giB - (8 * giB / 4))
        XCTAssertGreaterThan(ios58GB.cleanMappedResidentBytes, 0)

        let hostPhys = ProcessInfo.processInfo.physicalMemory
        let expectedHostMacCeiling = hostPhys - (hostPhys / 16)
        let macDefaultNilPolicy = Qwen4GGMLMemoryPolicy.forMac(
            memoryBytes: nil, residencyCeilingBytes: nil)
        XCTAssertNil(macDefaultNilPolicy.physicalMemoryBytes)
        XCTAssertEqual(
            Qwen4GGMLMemoryPlan.workingSetCeilingBytes(
                policy: macDefaultNilPolicy, cleanMappedBytes: expectedClean),
            expectedHostMacCeiling)

        let currentPolicy = Qwen4GGMLMemoryPolicy.current
        XCTAssertEqual(currentPolicy.physicalMemoryBytes, hostPhys)
        let currentCeiling = try XCTUnwrap(
            Qwen4GGMLMemoryPlan.workingSetCeilingBytes(
                policy: currentPolicy, cleanMappedBytes: expectedClean))
        let expectedCurrentPhysCeiling: UInt64
        if currentPolicy.processLimitBytes != nil {
            expectedCurrentPhysCeiling = hostPhys - (hostPhys / 4)
        } else {
            expectedCurrentPhysCeiling = hostPhys - (hostPhys / 16)
        }
        XCTAssertLessThanOrEqual(currentCeiling, expectedCurrentPhysCeiling)
    }

    func testIOSProcessLimitWorkingSetMarginCapsQwen4_35B_IQ3XXSOn8GBIPhone() throws {
        var strides = Array(repeating: UInt64(1_179_648), count: 40)
        strides.append(1_769_472)
        func makeCensus(clean: Bool) -> Qwen4GGMLMemoryCensus {
            Qwen4GGMLMemoryCensus(
                numberOfLayers: 40,
                gdnLayerCount: 30,
                qsaLayerCount: 10,
                hiddenSize: 2_048,
                vocabularySize: 248_320,
                maximumPositionCount: 1_048_576,
                hyperConnectionCount: 4,
                hyperConnectionLowRank: 256,
                linearKeyHeadCount: 16,
                linearValueHeadCount: 32,
                linearKeyHeadDimension: 128,
                linearValueHeadDimension: 128,
                linearConvolutionKernel: 4,
                attentionHeadCount: 16,
                keyValueHeadCount: 2,
                attentionHeadDimension: 256,
                rotaryDimension: 64,
                indexerHeadCount: 4,
                indexerHeadDimension: 128,
                indexerCompressRatio: 16,
                routedExpertCount: 256,
                expertsPerToken: 8,
                expertIntermediateSize: 512,
                sharedExpertIntermediateSize: 512,
                pleEmbedDimension: 2_048,
                pleConvolutionKernel: 4,
                ngramSize: 3,
                ngramHeadCount: 16,
                layerDenseStreamBytes: 1_490_000_000,
                maxDenseStreamBufferBytes: 76_218_368,
                finalMixerBytes: 8_421_376,
                headBufferBytes: 417_177_600,
                headRowBytes: 1_680,
                embeddingRowBytes: 4_096,
                engramPageBytes: 4_096,
                engramFileBytes: 21_845_839_872,
                expertBundleStridesByLayer: strides,
                hasPLE: true,
                hasMTP: true,
                mtpDenseStreamBytes: 45_088_768,
                mapsCleanResidentWeights: clean)
        }
        let internalCensus = makeCensus(clean: true)
        let externalCensus = makeCensus(clean: false)

        let phys: UInt64 = 8_016_183_296
        let processLimit: UInt64 = 6_442_450_944
        let residencyCeiling: UInt64 = 5_726_633_984
        let budget: UInt64 = 3_480_000_000
        let expectedDirtyCeiling = processLimit - (processLimit / 4)  // 4_831_838_208 B
        let expectedPhysCeiling = phys - (phys / 4)                   // 6_012_137_472 B
        let expectedWSCeiling = Swift.min(residencyCeiling, expectedPhysCeiling)  // 5_726_633_984 B

        let iphonePolicy = Qwen4GGMLMemoryPolicy.forIOS(
            processLimitBytes: processLimit,
            physicalMemoryBytes: phys,
            residencyCeilingBytes: residencyCeiling,
            maximumBufferBytes: 4 << 30)
        XCTAssertTrue(iphonePolicy.locksExpertSlabs)

        // Separated ceilings: physical RAM working-set ceiling vs Jetsam dirty ceiling.
        XCTAssertEqual(
            Qwen4GGMLMemoryPlan.dirtyProcessLimitCeilingBytes(policy: iphonePolicy),
            expectedDirtyCeiling)
        XCTAssertEqual(
            Qwen4GGMLMemoryPlan.physicalMemoryCeilingBytes(policy: iphonePolicy),
            expectedPhysCeiling)
        XCTAssertEqual(
            Qwen4GGMLMemoryPlan.workingSetCeilingBytes(
                policy: iphonePolicy, cleanMappedBytes: 1_960_687_744),
            expectedWSCeiling)
        XCTAssertEqual(
            Qwen4GGMLMemoryPlan.workingSetCeilingBytes(
                policy: iphonePolicy, cleanMappedBytes: 0),
            expectedWSCeiling)

        let plan = try Qwen4GGMLMemoryPlan.plan(
            census: internalCensus,
            budgetBytes: budget,
            plannedPositions: 4_096,
            policy: iphonePolicy)
        XCTAssertLessThanOrEqual(
            plan.totalWorkingSetBytes, expectedWSCeiling,
            "8 GB iPhone totalWorkingSetBytes=\(plan.totalWorkingSetBytes) width=\(plan.expertSlabWidth) must stay <= \(expectedWSCeiling)")
        XCTAssertLessThanOrEqual(plan.requiredBytes, Swift.min(budget, expectedDirtyCeiling))
        XCTAssertGreaterThan(plan.expertSlabWidth, 8)
        XCTAssertTrue(plan.locksExpertSlabs)
        XCTAssertTrue(plan.passConfiguration().locksExpertSlabs)

        // External drive (`cleanMapped == 0`) at high declared budget is still bounded to 3/4 Jetsam limit.
        let externalPlan = try Qwen4GGMLMemoryPlan.plan(
            census: externalCensus,
            budgetBytes: 5_800_000_000,
            plannedPositions: 4_096,
            policy: iphonePolicy)
        XCTAssertEqual(externalPlan.cleanMappedResidentBytes, 0)
        XCTAssertLessThanOrEqual(externalPlan.requiredBytes, expectedDirtyCeiling)
        XCTAssertLessThanOrEqual(externalPlan.totalWorkingSetBytes, expectedDirtyCeiling)
        XCTAssertTrue(externalPlan.locksExpertSlabs)

        // Live `entryFootprintBytes` (e.g. 90 MB) deducts from both dirty and physical ceilings.
        let entryBytes: UInt64 = 90_000_000
        let expectedDirtyWithEntry = expectedDirtyCeiling - entryBytes
        let expectedPhysWithEntry = expectedPhysCeiling - entryBytes
        let expectedWSWithEntry = Swift.min(residencyCeiling - entryBytes, expectedPhysWithEntry)
        let iphoneWithEntry = Qwen4GGMLMemoryPolicy.forIOS(
            processLimitBytes: processLimit,
            physicalMemoryBytes: phys,
            residencyCeilingBytes: residencyCeiling - entryBytes,
            maximumBufferBytes: 4 << 30,
            entryFootprintBytes: entryBytes)
        XCTAssertEqual(
            Qwen4GGMLMemoryPlan.dirtyProcessLimitCeilingBytes(policy: iphoneWithEntry),
            expectedDirtyWithEntry)
        XCTAssertEqual(
            Qwen4GGMLMemoryPlan.physicalMemoryCeilingBytes(policy: iphoneWithEntry),
            expectedPhysWithEntry)
        XCTAssertEqual(
            Qwen4GGMLMemoryPlan.workingSetCeilingBytes(
                policy: iphoneWithEntry, cleanMappedBytes: 1_960_687_744),
            expectedWSWithEntry)
        let planWithEntry = try Qwen4GGMLMemoryPlan.plan(
            census: internalCensus,
            budgetBytes: 5_800_000_000,
            plannedPositions: 4_096,
            policy: iphoneWithEntry)
        XCTAssertLessThanOrEqual(planWithEntry.totalWorkingSetBytes, expectedWSWithEntry)
        XCTAssertLessThanOrEqual(planWithEntry.requiredBytes, expectedDirtyWithEntry)
        XCTAssertGreaterThan(planWithEntry.expertSlabWidth, 8)
        XCTAssertTrue(planWithEntry.locksExpertSlabs)

        // Overflow / huge entry footprint saturates safely to 0 and refuses cleanly.
        var saturatedPolicy = iphonePolicy
        saturatedPolicy.entryFootprintBytes = UInt64.max
        XCTAssertEqual(
            Qwen4GGMLMemoryPlan.workingSetCeilingBytes(policy: saturatedPolicy, cleanMappedBytes: 0),
            0)
        XCTAssertThrowsError(
            try Qwen4GGMLMemoryPlan.plan(
                census: internalCensus, budgetBytes: budget,
                plannedPositions: 4_096, policy: saturatedPolicy)
        ) { err in
            guard case RunError.budgetBelowMinimum(let declared, let minimum, _) = err else {
                return XCTFail("expected RunError.budgetBelowMinimum, got \(err)")
            }
            XCTAssertEqual(declared, 0)
            XCTAssertGreaterThan(minimum, 0)
        }

        // iPad where processLimit > phys uses deviceBytes = min(processLimit, phys) = phys;
        // tighter residencyCeiling still wins via min(residencyCeiling, processCeiling).
        let iPadPhys: UInt64 = 12_380_192_768
        let iPadLimit: UInt64 = 12_884_901_888
        let iPadResidency: UInt64 = 8_590_000_000
        let iPadNoRes = Qwen4GGMLMemoryPolicy.forIOS(
            processLimitBytes: iPadLimit,
            physicalMemoryBytes: iPadPhys,
            residencyCeilingBytes: nil,
            maximumBufferBytes: 8 << 30)
        XCTAssertEqual(
            Qwen4GGMLMemoryPlan.workingSetCeilingBytes(policy: iPadNoRes, cleanMappedBytes: 0),
            iPadPhys - (iPadPhys / 4))
        let iPadWithRes = Qwen4GGMLMemoryPolicy.forIOS(
            processLimitBytes: iPadLimit,
            physicalMemoryBytes: iPadPhys,
            residencyCeilingBytes: iPadResidency,
            maximumBufferBytes: 8 << 30)
        XCTAssertEqual(
            Qwen4GGMLMemoryPlan.workingSetCeilingBytes(policy: iPadWithRes, cleanMappedBytes: 0),
            iPadResidency)

        // macOS (`processLimitBytes == nil`) is completely unchanged and never wires slabs.
        let macPolicy = Qwen4GGMLMemoryPolicy.forMac(
            memoryBytes: 64 << 30, residencyCeilingBytes: nil, maximumBufferBytes: 4 << 30)
        XCTAssertFalse(macPolicy.locksExpertSlabs)
        XCTAssertNil(
            Qwen4GGMLMemoryPlan.workingSetCeilingBytes(policy: macPolicy, cleanMappedBytes: 0))
        XCTAssertEqual(
            Qwen4GGMLMemoryPlan.workingSetCeilingBytes(
                policy: macPolicy, cleanMappedBytes: 1_960_687_744),
            (64 << 30) - ((64 << 30) / 16))
        var macForcedLock = macPolicy
        macForcedLock.locksExpertSlabs = true
        XCTAssertFalse(
            Qwen4GGMLMemoryPlan.mayLockExpertSlabs(
                totalWorkingSetBytes: 4_000_000_000, policy: macForcedLock))
        let macPlan = try Qwen4GGMLMemoryPlan.plan(
            census: internalCensus, budgetBytes: 4_000_000_000,
            plannedPositions: 4_096, policy: macForcedLock)
        XCTAssertFalse(macPlan.locksExpertSlabs)

        // Exact `mayLockExpertSlabs` boundary on iOS: checks both dirty <= dirtyCeiling and
        // totalWorkingSet <= physCeiling; +1 on either fails; opt-out fails.
        XCTAssertTrue(
            Qwen4GGMLMemoryPlan.mayLockExpertSlabs(
                requiredBytes: expectedDirtyWithEntry,
                totalWorkingSetBytes: expectedPhysWithEntry,
                policy: iphoneWithEntry))
        XCTAssertFalse(
            Qwen4GGMLMemoryPlan.mayLockExpertSlabs(
                requiredBytes: expectedDirtyWithEntry + 1,
                totalWorkingSetBytes: expectedPhysWithEntry,
                policy: iphoneWithEntry))
        XCTAssertFalse(
            Qwen4GGMLMemoryPlan.mayLockExpertSlabs(
                requiredBytes: expectedDirtyWithEntry,
                totalWorkingSetBytes: expectedPhysWithEntry + 1,
                policy: iphoneWithEntry))
        let optedOut = Qwen4GGMLMemoryPolicy.forIOS(
            processLimitBytes: processLimit,
            physicalMemoryBytes: phys,
            residencyCeilingBytes: residencyCeiling,
            maximumBufferBytes: 4 << 30,
            locksExpertSlabs: false)
        XCTAssertFalse(
            Qwen4GGMLMemoryPlan.mayLockExpertSlabs(
                requiredBytes: expectedDirtyCeiling,
                totalWorkingSetBytes: expectedPhysCeiling,
                policy: optedOut))
        let optOutPlan = try Qwen4GGMLMemoryPlan.plan(
            census: internalCensus, budgetBytes: budget,
            plannedPositions: 4_096, policy: optedOut)
        XCTAssertFalse(optOutPlan.locksExpertSlabs)
        XCTAssertEqual(optOutPlan.expertSlabWidth, plan.expertSlabWidth)
        XCTAssertEqual(optOutPlan.requiredBytes, plan.requiredBytes)
    }

    func testDecoupledCleanMmapUnlocksIQ3XXSOn8GBIPhoneWithinJetsamAndPhysicalLimits() throws {
        var strides = Array(repeating: UInt64(1_179_648), count: 40)
        strides.append(1_769_472)
        let internalCensus = Qwen4GGMLMemoryCensus(
            numberOfLayers: 40,
            gdnLayerCount: 30,
            qsaLayerCount: 10,
            hiddenSize: 2_048,
            vocabularySize: 248_320,
            maximumPositionCount: 1_048_576,
            hyperConnectionCount: 4,
            hyperConnectionLowRank: 256,
            linearKeyHeadCount: 16,
            linearValueHeadCount: 32,
            linearKeyHeadDimension: 128,
            linearValueHeadDimension: 128,
            linearConvolutionKernel: 4,
            attentionHeadCount: 16,
            keyValueHeadCount: 2,
            attentionHeadDimension: 256,
            rotaryDimension: 64,
            indexerHeadCount: 4,
            indexerHeadDimension: 128,
            indexerCompressRatio: 16,
            routedExpertCount: 256,
            expertsPerToken: 8,
            expertIntermediateSize: 512,
            sharedExpertIntermediateSize: 512,
            pleEmbedDimension: 2_048,
            pleConvolutionKernel: 4,
            ngramSize: 3,
            ngramHeadCount: 16,
            layerDenseStreamBytes: 1_490_000_000,
            maxDenseStreamBufferBytes: 76_218_368,
            finalMixerBytes: 8_421_376,
            headBufferBytes: 417_177_600,
            headRowBytes: 1_680,
            embeddingRowBytes: 4_096,
            engramPageBytes: 4_096,
            engramFileBytes: 21_845_839_872,
            expertBundleStridesByLayer: strides,
            hasPLE: true,
            hasMTP: true,
            mtpDenseStreamBytes: 45_088_768,
            mapsCleanResidentWeights: true)

        let phys: UInt64 = 8_016_183_296
        let processLimit: UInt64 = 6_442_450_944
        let entryBytes: UInt64 = 90_000_000
        let effectiveResidency: UInt64 = 5_726_633_984 - entryBytes

        let iphonePolicy = Qwen4GGMLMemoryPolicy.forIOS(
            processLimitBytes: processLimit,
            physicalMemoryBytes: phys,
            residencyCeilingBytes: effectiveResidency,
            maximumBufferBytes: 4 << 30,
            entryFootprintBytes: entryBytes)

        let maxPlan = try Qwen4GGMLMemoryPlan.plan(
            census: internalCensus,
            budgetBytes: 5_800_000_000,
            plannedPositions: 4_096,
            policy: iphonePolicy)
        // F-B2: total working set (including clean-mapped dense/head) checks against phys * 3/4
        // (6.01 GB - entry) rather than double-penalizing against processLimit * 3/4 (4.83 GB).
        XCTAssertGreaterThan(
            maxPlan.totalWorkingSetBytes, processLimit - processLimit / 4,
            "F-B2: IQ3_XXS at 5.80 GB with clean mapping should exceed old 4.83 GB double-penalty")
        XCTAssertLessThanOrEqual(
            entryBytes + maxPlan.totalWorkingSetBytes, phys - phys / 4)
        XCTAssertLessThanOrEqual(
            entryBytes + maxPlan.requiredBytes, processLimit - processLimit / 4)
        XCTAssertLessThanOrEqual(maxPlan.totalWorkingSetBytes, effectiveResidency)
        XCTAssertTrue(maxPlan.locksExpertSlabs)
    }

    func testQwen4GGMLRunnerFilesHaveZeroMLXImports() throws {
        let root = repoRoot()
        let files = [
            "Sources/MinirunRunners/Qwen4GGMLMemoryPlan.swift",
            "Sources/MinirunRunners/Qwen4GGMLDecodeRunner.swift",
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
        guard let containerPath = env["MINIRUN_QWEN4_GGML_CONTAINER"], !containerPath.isEmpty,
            let tracesPath = env["MINIRUN_QWEN4_GGML_TRACES"], !tracesPath.isEmpty
        else {
            throw XCTSkip(
                "set MINIRUN_QWEN4_GGML_CONTAINER and MINIRUN_QWEN4_GGML_TRACES to run real-container parity & speed verification")
        }
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }

        let suite = try Qwen4GGMLTraceSuite.load(from: URL(fileURLWithPath: tracesPath))
        let requestedTrace = env["MINIRUN_QWEN4_GGML_TRACE_NAME"]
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

        let maxTokensOverride = env["MINIRUN_QWEN4_GGML_MAX_TOKENS"].flatMap(Int.init)
        let budgetBytes = env["MINIRUN_QWEN4_GGML_BUDGET_BYTES"].flatMap(UInt64.init)
            ?? ProcessInfo.processInfo.physicalMemory
        var policy = Qwen4GGMLMemoryPolicy.forMac(
            memoryBytes: ProcessInfo.processInfo.physicalMemory,
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength))
        if let slabWidth = env["MINIRUN_QWEN4_GGML_SLAB_WIDTH"].flatMap(Int.init) {
            policy.statedExpertSlabWidth = slabWidth
        }
        if let mtpEnv = env["MINIRUN_GGML_MTP"]?.lowercased(), !mtpEnv.isEmpty {
            switch mtpEnv {
            case "0", "false", "off":
                policy.enableMTP = false
            case "1", "true", "on":
                policy.enableMTP = true
            case "auto":
                policy.enableMTP = nil
            default:
                XCTFail("invalid MINIRUN_GGML_MTP value '\(mtpEnv)' (expected auto/0/1)")
                return
            }
        }
        if let depthStr = env["MINIRUN_GGML_MTP_DEPTH"], let depth = Int(depthStr), depth >= 1 {
            policy.maxVerifyTokens = depth + 1
        }
        if let gateStr = env["MINIRUN_GGML_MTP_GATE"]?.lowercased(), !gateStr.isEmpty {
            if gateStr == "none" || gateStr == "off" {
                policy.mtpGate = nil
            } else if let parsed = Qwen4MTPGate(gateStr) {
                policy.mtpGate = parsed
            } else {
                XCTFail("invalid MINIRUN_GGML_MTP_GATE value '\(gateStr)'")
                return
            }
        }

        let container = try Qwen4GGMLContainer(directory: URL(fileURLWithPath: containerPath))
        let maxPlannedPositions = selectedNames.compactMap { suite.traces[$0]?.turns.first }
            .map { $0.prompt_token_ids.count + (maxTokensOverride ?? $0.generated_token_ids.count) }
            .max() ?? 512

        let plan = try Qwen4GGMLMemoryPlan.plan(
            container: container,
            budgetBytes: budgetBytes,
            plannedPositions: maxPlannedPositions,
            policy: policy)
        let session = try Qwen4GGMLSession(
            container: container, plan: plan, device: device)
        defer { session.shutdown() }

        for name in selectedNames {
            guard let turn0 = suite.traces[name]?.turns.first else { continue }
            let report = try Qwen4GGMLTraceVerifier.verify(
                session: session,
                traceName: name,
                turn: turn0,
                maxTokens: maxTokensOverride,
                resetSessionBeforeTurn: true)
            print("[Qwen4GGMLTraceParity] \(report.summaryLine)")
            var jsonPayload: [String: Any] = [
                "trace": report.traceName,
                "exact_match": report.isExactMatch,
                "matched_prefix": report.matchedPrefixTokens,
                "compared_tokens": report.comparedTokens,
                "prefill_tok_per_s": report.prefillTokensPerSecond ?? 0.0,
                "decode_tok_per_s": report.decodeTokensPerSecond ?? 0.0,
                "expert_hit_rate": report.expertHitRate,
                "resident_metal_bytes": report.residentMetalBytes,
                "rung": report.planRung.rawValue,
                "slab_width": report.expertSlabWidth,
                "mtp_enabled": report.mtpStats?.enabled ?? false,
            ]
            if let mtp = report.mtpStats, mtp.enabled {
                jsonPayload["tokens_per_pass"] = mtp.tokensPerPass ?? 0.0
                jsonPayload["accepted_share"] = mtp.acceptedShare ?? 0.0
                jsonPayload["mtp_cycles"] = mtp.cycles.count
                jsonPayload["mtp_draft_seconds"] = mtp.totalDraftSeconds
                jsonPayload["mtp_verify_seconds"] = mtp.totalVerifySeconds
                jsonPayload["mtp_rollback_seconds"] = mtp.totalRollbackSeconds
                jsonPayload["mtp_max_depth"] = mtp.maxDepth
                jsonPayload["mtp_gate"] = mtp.gate?.description ?? "none"
            }
            if let jsonData = try? JSONSerialization.data(withJSONObject: jsonPayload, options: [.sortedKeys]),
                let jsonStr = String(data: jsonData, encoding: .utf8)
            {
                print("[Qwen4GGMLTraceJSON] \(jsonStr)")
            }
            XCTAssertTrue(report.isExactMatch, report.summaryLine)
        }
    }

    // MARK: - 8. Gap Filler

    /// Ends the process when the test runs longer than this, so that a hang fails.
    private func limitTime(_ seconds: Double = 120) {
        let name = name
        let limit = DispatchWorkItem { fatalError("\(name) ran for more than \(seconds) s") }
        DispatchQueue.global(qos: .userInteractive).asyncAfter(deadline: .now() + seconds, execute: limit)
        addTeardownBlock { limit.cancel() }
    }

    /// A session at slab width `width` of the synthetic container's four experts.
    private func gapSession(
        _ container: Qwen4GGMLContainer, device: MTLDevice, width: Int, streamedHead: Bool = false,
        mtp: Bool = true
    ) throws -> Qwen4GGMLSession {
        let policy = Qwen4GGMLMemoryPolicy(
            name: "GapFiller", residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength), nonWeightGPUReserveBytes: 64 << 20,
            defaultPrefillPassTokens: 4, streamedHeadWindowRows: 64, statedExpertSlabWidth: width,
            prefersStreamedHead: streamedHead, enableMTP: mtp, maxVerifyTokens: 5, mtpGate: nil)
        let plan = try Qwen4GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30, plannedPositions: 64, policy: policy)
        XCTAssertEqual(plan.enableMTP, mtp)
        XCTAssertEqual(plan.expertSlabWidth, width)
        return try Qwen4GGMLSession(container: container, plan: plan, device: device)
    }

    /// Every command buffer that the process commits between ``start()`` and ``stop()``, on whatever
    /// queue, in the order of the commits.
    private final class CommitWatch: @unchecked Sendable {
        private let lock = NSLock()
        /// Of each one, whether it is a segment of the gap filler.
        private var entries: [Bool]?
        private let method: Method
        private let original: IMP

        init(device: MTLDevice) throws {
            let probe = try XCTUnwrap(device.makeCommandQueue()?.makeCommandBuffer())
            let selector = NSSelectorFromString("commit")
            method = try XCTUnwrap(class_getInstanceMethod(object_getClass(probe), selector))
            original = method_getImplementation(method)
            typealias Commit = @convention(c) (AnyObject, Selector) -> Void
            let call = unsafeBitCast(original, to: Commit.self)
            let block: @convention(block) (AnyObject) -> Void = { [weak self] object in
                if let cmd = object as? MTLCommandBuffer { self?.committing(cmd) }
                call(object, selector)
            }
            method_setImplementation(method, imp_implementationWithBlock(block))
        }

        deinit { method_setImplementation(method, original) }

        private func committing(_ cmd: MTLCommandBuffer) {
            lock.withLock { entries?.append(cmd.commandQueue.label == Qwen4GGMLGapFiller.label) }
        }

        func start() { lock.withLock { entries = [] } }

        func stop() -> [Bool] {
            lock.withLock {
                defer { entries = nil }
                return entries ?? []
            }
        }
    }

    func testEveryCommandBufferOfADecodeRoundHasASegmentBehindIt() throws {
        limitTime()
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let workDir = try makeTempDir("gap-every-buffer")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let container = try Qwen4GGMLContainer(
            directory: buildSyntheticV3Container(in: workDir, includeMTP: true))
        let watch = try CommitWatch(device: device)

        let priorEnv = ProcessInfo.processInfo.environment["MINIRUN_GGML_OVERLAP"]
        defer {
            if let priorEnv {
                setenv("MINIRUN_GGML_OVERLAP", priorEnv, 1)
            } else {
                unsetenv("MINIRUN_GGML_OVERLAP")
            }
        }
        let prompt = [65, 66, 67, 68, 69, 70]
        let newTokens = 24
        var reference: [Int]?
        var mostQueued = 0
        for overlap in ["1", "0"] {
            setenv("MINIRUN_GGML_OVERLAP", overlap, 1)
            // Width 2 cannot hold the experts of a verify at once, width 3 mostly can. Cover
            // both sampled speculative MTP (`mtpDepthOverride: nil`) and sampled single-token
            // decode with an active draft head (`mtpDepthOverride: 0`).
            for (width, streamedHead, mtp, samples, mtpDepthOverride) in [
                (2, false, true, false, nil as Int?),
                (3, false, true, false, nil as Int?),
                (2, true, true, false, nil as Int?),
                (2, false, false, false, nil as Int?),
                (2, true, false, false, nil as Int?),
                (2, false, true, true, nil as Int?),
                (2, false, true, true, 0 as Int?),
            ] {
                let label = "overlap \(overlap), width \(width), streamed head \(streamedHead), "
                    + "drafts \(mtp), sampled \(samples), depthOverride \(String(describing: mtpDepthOverride))"
                let session = try gapSession(
                    container, device: device, width: width, streamedHead: streamedHead, mtp: mtp)
                defer { session.shutdown() }
                XCTAssertEqual(session.pass.configuration.enableSLRUOverlap, overlap == "1", label)
                let filler = try XCTUnwrap(session.pass.gapFiller, label)
                // Without suffix matches every draft comes from the draft head.
                let result = try session.generate(
                    inputTokenIDs: prompt, maxNewTokens: newTokens,
                    sampling: samples ? SamplingParameters(temperature: 1, topP: 1, seed: 7) : .greedy,
                    stopTokenIDs: [], mtpDepth: mtpDepthOverride, useSAM: false,
                    onToken: { index, _, _ in
                        guard index == 0 else { return }
                        XCTAssertEqual(filler.segments.committed, 0, "\(label): prefill")
                        watch.start()
                    })
                XCTAssertEqual(filler.segments.queued, 0, "\(label): a segment is left after the turn")
                let entries = watch.stop()
                // One buffer of the decode, one segment, and so on.
                XCTAssertTrue(
                    entries.count % 2 == 0
                        && entries.enumerated().allSatisfy { $0.element == ($0.offset % 2 == 1) },
                    "\(label): \(entries.filter { !$0 }.count) buffers, "
                        + "\(entries.filter { $0 }.count) segments")
                XCTAssertEqual(filler.segments.committed, entries.count / 2, label)
                XCTAssertEqual(filler.starts, entries.count / 2, "\(label): starts marked")
                mostQueued = Swift.max(mostQueued, filler.segments.mostQueued)
                XCTAssertGreaterThanOrEqual(
                    entries.count / 2,
                    (result.mtpStats?.cycles.count ?? newTokens - 1) * container.config.numberOfLayers, label)
                if let cycles = result.mtpStats?.cycles {
                    XCTAssertTrue(cycles.contains { $0.drafted > 1 }, "\(label): no draft chain")
                    XCTAssertTrue(cycles.contains { $0.emitted < $0.drafted + 1 }, "\(label): no rollback")
                } else {
                    XCTAssertTrue(!mtp || mtpDepthOverride == 0, label)
                }
                XCTAssertEqual(result.generatedTokenIDs.count, newTokens, label)
                if !samples {
                    if reference == nil { reference = result.generatedTokenIDs }
                    XCTAssertEqual(result.generatedTokenIDs, reference, label)
                }
            }
        }
        print("[GapFiller] most segments not completed at once: \(mostQueued)")
        XCTAssertLessThanOrEqual(mostQueued, Qwen4GGMLGapFiller.maxQueued / 2)
    }

    /// Prefill has no segments, so the thread polls there: a prefill pass of one token takes the
    /// path of the decode. In the rounds that follow it sleeps.
    func testDecodeThreadPollsInAPrefillOfOneTokenAndSleepsInTheRounds() throws {
        limitTime()
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("gap-prefill-wait")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let container = try Qwen4GGMLContainer(
            directory: buildSyntheticV3Container(in: workDir, includeMTP: true))
        for mtp in [true, false] {
            let label = mtp ? "drafts" : "one token"
            let session = try gapSession(container, device: device, width: 2, mtp: mtp)
            defer { session.shutdown() }
            let pass = session.pass
            var prefill = pass.routerWaits
            _ = try session.generate(
                inputTokenIDs: [65, 66, 67], maxNewTokens: 8, stopTokenIDs: [], prefillChunkTokens: 1,
                useSAM: false,
                onToken: { index, _, _ in if index == 0 { prefill = pass.routerWaits } })
            XCTAssertGreaterThan(prefill.polled, 0, "\(label): prefill")
            XCTAssertEqual(prefill.asleep, 0, "\(label): prefill")
            XCTAssertEqual(pass.routerWaits.polled, prefill.polled, "\(label): rounds")
            XCTAssertGreaterThan(pass.routerWaits.asleep, 0, "\(label): rounds")
        }
    }

    func testGapFillerRunsOnlyInsideTheRoundsOfATurnAndChangesNoToken() throws {
        limitTime()
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("gap-rounds")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let container = try Qwen4GGMLContainer(
            directory: buildSyntheticV3Container(in: workDir, includeMTP: true))
        struct ReadFailure: Error {}

        for mtp in [true, false] {
            let label = mtp ? "drafts" : "one token"
            let session = try gapSession(container, device: device, width: 2, mtp: mtp)
            defer { session.shutdown() }
            let pass = session.pass
            let filler = try XCTUnwrap(pass.gapFiller, label)

            // Two turns, the second one after the first. No segment comes in a prefill or while a
            // token callback runs, some come between two callbacks, and none is left at the end.
            func twoTurns(
                _ session: Qwen4GGMLSession, _ filler: Qwen4GGMLGapFiller, fills: Bool
            ) throws -> [String] {
                session.reset()
                var out = [String]()
                for prompt in [[65, 66, 67, 68, 69, 70], [72, 73]] {
                    let before = filler.segments.committed
                    let result = try session.generate(
                        inputTokenIDs: prompt, maxNewTokens: 12, stopTokenIDs: [], useSAM: false,
                        onToken: { index, _, _ in
                            let committed = filler.segments.committed
                            if index == 0 { XCTAssertEqual(committed, before, "\(label): prefill") }
                            usleep(3_000)
                            XCTAssertEqual(
                                filler.segments.committed, committed, "\(label): callback \(index)")
                        })
                    XCTAssertEqual(filler.segments.committed > before, fills, "\(label): rounds")
                    XCTAssertEqual(filler.segments.queued, 0, "\(label): left after the turn")
                    out.append("\(result.generatedTokenIDs) \(result.lastLogitsDigest)")
                }
                return out
            }
            let filled = try twoTurns(session, filler, fills: true)

            // The same with a filler that failed at once.
            let without = try gapSession(container, device: device, width: 2, mtp: mtp)
            defer { without.shutdown() }
            let failed = try XCTUnwrap(without.pass.gapFiller, label)
            failed.makeSegmentForTesting = { _ in nil }
            XCTAssertEqual(try twoTurns(without, failed, fills: false), filled, label)

            // A read that fails in the middle of a round.
            session.reset()
            XCTAssertThrowsError(try session.generate(
                inputTokenIDs: [65, 66, 67, 68, 69, 70], maxNewTokens: 12, stopTokenIDs: [], useSAM: false,
                onToken: { index, _, _ in
                    guard index == 1 else { return }
                    pass.expertPool.readHook = { _, _ in throw ReadFailure() }
                }), label)
            XCTAssertEqual(filler.segments.queued, 0, "\(label): left after a round that threw")
            pass.expertPool.readHook = nil

            // A turn that is cancelled.
            session.reset()
            let latch = RunCancellationLatch()
            XCTAssertThrowsError(try session.generate(
                inputTokenIDs: [65, 66, 67, 68, 69, 70], maxNewTokens: 12, stopTokenIDs: [], useSAM: false,
                cancellation: latch, onToken: { index, _, _ in if index == 2 { latch.cancel() } }), label)
            XCTAssertEqual(filler.segments.queued, 0, "\(label): left after a cancelled turn")

            // Two sessions at once.
            let other = try gapSession(container, device: device, width: 2, mtp: mtp)
            defer { other.shutdown() }
            let otherFiller = try XCTUnwrap(other.pass.gapFiller, label)
            nonisolated(unsafe) var results = [[String]?](repeating: nil, count: 2)
            DispatchQueue.concurrentPerform(iterations: 2) { index in
                results[index] = try? index == 0
                    ? twoTurns(session, filler, fills: true) : twoTurns(other, otherFiller, fills: true)
            }
            XCTAssertEqual(results, [filled, filled], "\(label): two sessions at once")
        }
    }

    /// The filler's bytes are in the plan where experts are streamed, to the byte.
    func testGapFillerIsInTheMemoryPlanToTheByte() throws {
        limitTime()
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("gap-plan")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let container = try Qwen4GGMLContainer(
            directory: buildSyntheticV3Container(in: workDir, includeMTP: true))
        let census = try Qwen4GGMLMemoryCensus(container: container)
        let filler = UInt64(Qwen4GGMLPass.Configuration.defaultGapFillerBytes(streamsExperts: true))
        XCTAssertGreaterThan(filler, 0)

        for (width, streamedHead, mtp) in [
            (2, false, true), (2, false, false), (3, true, true), (2, true, false),
            (4, false, true), (4, true, false),
        ] {
            let label = "width \(width), streamed head \(streamedHead), drafts \(mtp)"
            let session = try gapSession(
                container, device: device, width: width, streamedHead: streamedHead, mtp: mtp)
            defer { session.shutdown() }
            let plan = session.plan
            _ = try session.generate(
                inputTokenIDs: [65, 66, 67, 68, 69, 70], maxNewTokens: 8, stopTokenIDs: [])
            let live = session.pass.memoryAccounting
            XCTAssertEqual(UInt64(live.workspaceBytes), plan.residentWorkspaceBytes, label)
            // Without drafts the plan still counts the draft layer's slab, which is never made.
            let unusedSlab = mtp || width == 4 ? 0 : plan.expertSlabBytes - UInt64(live.expertSlabBytes)
            XCTAssertEqual(
                UInt64(live.totalResidentBytes) + unusedSlab, plan.totalResidentMetalBytes, label)
            XCTAssertEqual(
                plan.residentWorkspaceBytes,
                try census.residentWorkspaceBytes(
                    prefillPassTokens: mtp ? 5 : 4, logitsTokenCapacity: mtp ? 5 : 1)
                    + (width < 4 ? filler : 0), label)
        }

        // The width of the expert cache at 4 GB and 8 GB is what it was without the filler, and a
        // budget is never passed: a slab just fits at its own price and not in one byte less.
        var real = realQwen4_35B_IQ3XXS_Census()
        real.hasMTP = true
        real.mtpDenseStreamBytes = 33_947_648
        var policy = Qwen4GGMLMemoryPolicy(
            name: "GapFiller", residencyCeilingBytes: nil, maximumBufferBytes: 4 * (1 << 30))
        func plan(_ budget: UInt64) throws -> Qwen4GGMLMemoryPlan {
            let plan = try Qwen4GGMLMemoryPlan.plan(
                census: real, budgetBytes: budget, plannedPositions: 4_096, policy: policy)
            XCTAssertLessThanOrEqual(plan.requiredBytes, budget)
            return plan
        }
        XCTAssertEqual(try plan(4_000_000_000).expertSlabWidth, 28)
        XCTAssertEqual(try plan(8_000_000_000).expertSlabWidth, 109)
        policy.statedPrefillPassTokens = 64
        let at4GB = try plan(4_000_000_000)
        XCTAssertEqual(try plan(at4GB.requiredBytes).expertSlabWidth, at4GB.expertSlabWidth)
        XCTAssertEqual(try plan(at4GB.requiredBytes - 1).expertSlabWidth, at4GB.expertSlabWidth - 1)
        // Full residency does not pay for the filler, and all below it does.
        let full = try plan(64_000_000_000)
        XCTAssertTrue(full.isFullResidency)
        XCTAssertTrue(try plan(full.requiredBytes).isFullResidency)
        let below = try plan(full.requiredBytes - 1)
        XCTAssertEqual(below.expertSlabWidth, 255)
        XCTAssertEqual(below.residentWorkspaceBytes, full.residentWorkspaceBytes + filler)
    }

    func testWaveD3bPLECacheEnvToggleBitIdenticalSessionAndExactAccounting() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("d3b-session-ple-cache")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV3Container(in: workDir, includeMTP: true)

        let prevEnv = ProcessInfo.processInfo.environment["MINIRUN_GGML_PLE_CACHE"]
        defer {
            if let prevEnv {
                setenv("MINIRUN_GGML_PLE_CACHE", prevEnv, 1)
            } else {
                unsetenv("MINIRUN_GGML_PLE_CACHE")
            }
        }

        func runSession(pleCacheEnv: String) throws -> (
            tokens: [Int],
            lastLogits: [Float],
            accounting: Qwen4GGMLPass.MemoryAccounting,
            plan: Qwen4GGMLMemoryPlan,
            pleHostCacheBudgetBytes: Int,
            floorBytes: UInt64,
            warmNgramReads: Int,
            warmEmbReads: Int
        ) {
            setenv("MINIRUN_GGML_PLE_CACHE", pleCacheEnv, 1)
            let container = try Qwen4GGMLContainer(directory: containerURL)
            XCTAssertEqual(container.isPLECacheEnabled, pleCacheEnv != "0")

            let policy = Qwen4GGMLMemoryPolicy(
                name: "WaveD3b-\(pleCacheEnv)",
                residencyCeilingBytes: nil,
                maximumBufferBytes: UInt64(device.maxBufferLength),
                nonWeightGPUReserveBytes: 64 << 20,
                defaultPrefillPassTokens: 4,
                enableMTP: true,
                maxVerifyTokens: 5,
                mtpGate: .anemll)
            let census = try Qwen4GGMLMemoryCensus(container: container)
            let floorBytes = try Qwen4GGMLMemoryPlan.minimumFloorBytes(
                census: census,
                plannedPositions: 32,
                policy: policy)
            let plan = try Qwen4GGMLMemoryPlan.plan(
                container: container,
                budgetBytes: 1 << 30,
                plannedPositions: 32,
                policy: policy)
            let session = try Qwen4GGMLSession(container: container, plan: plan, device: device)
            defer { session.shutdown() }

            let prompt = [65, 66, 67, 68]
            let pf = try session.pass.forward(tokens: prompt, allTokenLogits: false)
            var generated = [pf.lastTokenArgmax]
            for _ in 0..<4 {
                let step = try session.pass.decode(token: generated.last!)
                generated.append(step.lastTokenArgmax)
            }
            let accounting = session.pass.memoryAccounting

            // Reset and replay the exact same prompt to test warm cache disk-read elimination.
            session.pass.reset()
            let beforeWarm = container.reads.snapshot
            let pfWarm = try session.pass.forward(tokens: prompt, allTokenLogits: false)
            let warmDelta = container.reads.snapshot.since(beforeWarm)
            XCTAssertEqual(pfWarm.lastTokenArgmax, pf.lastTokenArgmax)
            XCTAssertEqual(pfWarm.lastTokenLogits.map(\.bitPattern), pf.lastTokenLogits.map(\.bitPattern))

            return (
                tokens: generated,
                lastLogits: pf.lastTokenLogits,
                accounting: accounting,
                plan: plan,
                pleHostCacheBudgetBytes: container.pleHostCacheBudgetBytes,
                floorBytes: floorBytes,
                warmNgramReads: warmDelta.reads(.ngram),
                warmEmbReads: warmDelta.reads(.embedding))
        }

        let off = try runSession(pleCacheEnv: "0")
        let on = try runSession(pleCacheEnv: "1")

        // Exact byte-for-byte MemoryPlan vs live Qwen4GGMLPass.memoryAccounting parity
        // (PLE host LRU cache is priced in requiredBytes/totalWorkingSetBytes/minimumFloorBytes
        // and kept outside totalResidentMetalBytes).
        XCTAssertEqual(off.pleHostCacheBudgetBytes, 0)
        XCTAssertGreaterThan(on.pleHostCacheBudgetBytes, Qwen4GGMLContainer.maxEngramCacheBytes)
        XCTAssertEqual(off.plan.pleHostCacheBytes, 0)
        XCTAssertEqual(on.plan.pleHostCacheBytes, UInt64(on.pleHostCacheBudgetBytes))
        XCTAssertEqual(on.plan.requiredBytes, off.plan.requiredBytes + on.plan.pleHostCacheBytes)
        XCTAssertEqual(
            on.plan.totalWorkingSetBytes,
            off.plan.totalWorkingSetBytes + on.plan.pleHostCacheBytes)
        XCTAssertEqual(on.floorBytes, off.floorBytes + on.plan.pleHostCacheBytes)

        // Exact floor enforcement: a tight budget equal to the uncached floor must be refused
        // when PLE host cache is enabled, while the cached floor succeeds.
        setenv("MINIRUN_GGML_PLE_CACHE", "1", 1)
        let cachedContainer = try Qwen4GGMLContainer(directory: containerURL)
        let floorPolicy = Qwen4GGMLMemoryPolicy(
            name: "WaveD3b-FloorCheck",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            defaultPrefillPassTokens: 4,
            enableMTP: true,
            maxVerifyTokens: 5,
            mtpGate: .anemll)
        XCTAssertThrowsError(
            try Qwen4GGMLMemoryPlan.plan(
                container: cachedContainer,
                budgetBytes: off.floorBytes,
                plannedPositions: 32,
                policy: floorPolicy)
        ) { err in
            guard case RunError.budgetBelowMinimum(let declared, let minimum, _) = err else {
                return XCTFail("expected RunError.budgetBelowMinimum, got \(err)")
            }
            XCTAssertEqual(declared, off.floorBytes)
            XCTAssertEqual(minimum, on.floorBytes)
        }
        let exactFloorPlan = try Qwen4GGMLMemoryPlan.plan(
            container: cachedContainer,
            budgetBytes: on.floorBytes,
            plannedPositions: 32,
            policy: floorPolicy)
        XCTAssertLessThanOrEqual(exactFloorPlan.requiredBytes, on.floorBytes)

        XCTAssertEqual(UInt64(on.accounting.workspaceBytes), on.plan.residentWorkspaceBytes)
        XCTAssertEqual(UInt64(on.accounting.totalResidentBytes), on.plan.totalResidentMetalBytes)
        XCTAssertEqual(on.plan.totalResidentMetalBytes, off.plan.totalResidentMetalBytes)
        XCTAssertEqual(on.accounting, off.accounting)

        // Literal 0 bit diffs between MINIRUN_GGML_PLE_CACHE=0 and =1.
        XCTAssertEqual(on.tokens, off.tokens)
        XCTAssertEqual(on.lastLogits.map(\.bitPattern), off.lastLogits.map(\.bitPattern))

        // Warm replay issues 0 embedding/n-gram disk reads when cache is enabled, > 0 when disabled.
        XCTAssertEqual(on.warmNgramReads, 0)
        XCTAssertEqual(on.warmEmbReads, 0)
        XCTAssertGreaterThan(off.warmNgramReads, 0)
        XCTAssertGreaterThan(off.warmEmbReads, 0)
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

    /// On process-limited (`processLimitBytes != nil`) devices, streamed Qwen4 GGML expert slabs
    /// are wired with best-effort `mlock` only during an active reply, unwired immediately when
    /// idle, on reply end, failure, cancellation, shutdown, or OS memory pressure, and fall back
    /// cleanly with zero partial locks on refusal without changing a single generated token.
    func testIOSReplyScopedExpertSlabLockLifecycleMemoryPressureCancellationRefusalAndRunner() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = try makeTempDir("qwen4-ios-slab-lock")
        defer { try? FileManager.default.removeItem(at: workDir) }
        let containerURL = try buildSyntheticV3Container(in: workDir, includeMTP: false)
        let container = try Qwen4GGMLContainer(directory: containerURL)
        let slruWidth = container.config.expertsPerToken  // < routedExpertCount -> SLRU streaming
        XCTAssertLessThan(slruWidth, container.config.routedExpertCount)

        func iosPolicy(locks: Bool? = nil) -> Qwen4GGMLMemoryPolicy {
            Qwen4GGMLMemoryPolicy(
                name: "iPhone-SLRU",
                physicalMemoryBytes: 8 << 30,
                processLimitBytes: 6 << 30,
                residencyCeilingBytes: nil,
                maximumBufferBytes: UInt64(device.maxBufferLength),
                nonWeightGPUReserveBytes: 64 << 20,
                defaultPrefillPassTokens: 4,
                statedExpertSlabWidth: slruWidth,
                enableMTP: false,
                locksExpertSlabs: locks)
        }

        let shipped = try Qwen4GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30, plannedPositions: 64, policy: iosPolicy())
        let unlocked = try Qwen4GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30, plannedPositions: 64,
            policy: iosPolicy(locks: false))
        let macPolicy = Qwen4GGMLMemoryPolicy(
            name: "Mac-SLRU",
            physicalMemoryBytes: 64 << 30,
            processLimitBytes: nil,
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            defaultPrefillPassTokens: 4,
            statedExpertSlabWidth: slruWidth,
            enableMTP: false)
        let macPlan = try Qwen4GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30, plannedPositions: 64, policy: macPolicy)
        let fullResPlan = try Qwen4GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30, plannedPositions: 64,
            policy: Qwen4GGMLMemoryPolicy(
                name: "iPhone-Full",
                physicalMemoryBytes: 8 << 30,
                processLimitBytes: 6 << 30,
                residencyCeilingBytes: nil,
                maximumBufferBytes: UInt64(device.maxBufferLength),
                nonWeightGPUReserveBytes: 64 << 20,
                defaultPrefillPassTokens: 4,
                enableMTP: false))

        XCTAssertTrue(shipped.locksExpertSlabs)
        XCTAssertTrue(shipped.passConfiguration().locksExpertSlabs)
        XCTAssertFalse(unlocked.locksExpertSlabs)
        XCTAssertFalse(macPlan.locksExpertSlabs)
        XCTAssertTrue(fullResPlan.isFullResidency)
        XCTAssertFalse(fullResPlan.locksExpertSlabs)
        XCTAssertFalse(
            Qwen4GGMLDecodeRunner.canReuseHeldPlan(
                shipped, for: unlocked, liveStateBufferBytes: shipped.stateBufferBytes))
        XCTAssertTrue(
            Qwen4GGMLDecodeRunner.canReuseHeldPlan(
                shipped, for: shipped, liveStateBufferBytes: shipped.stateBufferBytes))

        let prompt = [65, 66, 67, 68]
        let bgCenter = NotificationCenter()
        let bgNotification = Notification.Name("minirun.test.didEnterBackground")
        func answer(_ plan: Qwen4GGMLMemoryPlan, _ wiring: SlabWiring, wired: Bool) throws -> [Int] {
            let session = try Qwen4GGMLSession(
                container: container, plan: plan, device: device, stopTokenIDs: [],
                expertSlabLockCalls: wiring.memoryLockCalls,
                backgroundNotificationCenter: bgCenter,
                backgroundNotificationName: bgNotification)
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
                    inputTokenIDs: prompt, maxNewTokens: 8, stopTokenIDs: [],
                    onToken: { idx, _, _ in
                        if idx == 0 {
                            lockedDuringReply = wiring.locked
                            activeDuringReply = session.pass.isExpertSlabLockActive
                        }
                    }
                ).generatedTokenIDs
                XCTAssertEqual(lockedDuringReply, expected, "during reply \(turnIdx)")
                XCTAssertEqual(activeDuringReply, wired, "active during reply \(turnIdx)")
                // Foreground-session-scoped: stays wired across back-to-back foreground replies!
                XCTAssertEqual(wiring.locked, expected, "kept wired across foreground reply \(turnIdx)")
                XCTAssertEqual(session.pass.isExpertSlabLockActive, wired, "stays active across foreground reply \(turnIdx)")
            }
            session.shutdown()
            XCTAssertEqual(wiring.locked, 0, "after shutdown")
            XCTAssertFalse(session.pass.isExpertSlabLockActive, "after shutdown")
            return tokens
        }

        // 1. Foreground-session-scoped wiring locks all layer slabs ONCE across two back-to-back
        //    foreground replies (zero redundant mlock/munlock churn) and unwires on shutdown.
        let granted = SlabWiring()
        let tokens = try answer(shipped, granted, wired: true)
        XCTAssertEqual(tokens.count, 16)
        XCTAssertEqual(granted.asked, container.routedExpertUnits.count,
            "back-to-back foreground replies must not repeat mlock/munlock")

        // 1b. `didEnterBackground` notification immediately unwires slabs (both idle between
        //     replies and mid-reply); a subsequent foreground reply cleanly re-wires once.
        let bgWiring = SlabWiring()
        let bgSession = try Qwen4GGMLSession(
            container: container, plan: shipped, device: device, stopTokenIDs: [],
            expertSlabLockCalls: bgWiring.memoryLockCalls,
            backgroundNotificationCenter: bgCenter,
            backgroundNotificationName: bgNotification)
        defer { bgSession.shutdown() }
        _ = try bgSession.generate(inputTokenIDs: prompt, maxNewTokens: 4, stopTokenIDs: [])
        XCTAssertEqual(bgWiring.locked, Int(shipped.expertSlabBytes))
        XCTAssertTrue(bgSession.pass.isExpertSlabLockActive)
        XCTAssertEqual(bgWiring.asked, container.routedExpertUnits.count)
        let genBeforeBg = bgSession.pass.slabLockGenerationForTesting
        // Entering background immediately unwires all slabs synchronously.
        bgCenter.post(name: bgNotification, object: nil)
        XCTAssertEqual(bgWiring.locked, 0, "didEnterBackground must unwire slabs immediately")
        XCTAssertFalse(bgSession.pass.isExpertSlabLockActive)
        XCTAssertTrue(bgSession.pass.slabLockReleasedForBackground)
        // Returning to foreground and sending another reply re-wires cleanly.
        bgSession.reset()
        _ = try bgSession.generate(inputTokenIDs: prompt, maxNewTokens: 4, stopTokenIDs: [])
        XCTAssertEqual(bgWiring.locked, Int(shipped.expertSlabBytes))
        XCTAssertTrue(bgSession.pass.isExpertSlabLockActive)
        XCTAssertFalse(bgSession.pass.slabLockReleasedForBackground)
        XCTAssertEqual(bgWiring.asked, container.routedExpertUnits.count * 2)
        // Stale background callback from an earlier generation does not unwire the new lock.
        bgSession.pass.simulateDidEnterBackgroundForTesting(generation: genBeforeBg)
        XCTAssertEqual(bgWiring.locked, Int(shipped.expertSlabBytes))
        XCTAssertTrue(bgSession.pass.isExpertSlabLockActive)
        bgSession.shutdown()
        XCTAssertEqual(bgWiring.locked, 0)

        // 2. Cancellation mid-reply immediately unwires slabs via `defer`.
        let cancelledWiring = SlabWiring()
        let cancelledSession = try Qwen4GGMLSession(
            container: container, plan: shipped, device: device, stopTokenIDs: [],
            expertSlabLockCalls: cancelledWiring.memoryLockCalls)
        defer { cancelledSession.shutdown() }
        let latch = RunCancellationLatch()
        var lockedBeforeCancel = 0
        XCTAssertThrowsError(
            try cancelledSession.generate(
                inputTokenIDs: prompt, maxNewTokens: 8, stopTokenIDs: [],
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

        // 3. Failure mid-reply (throwing checkpoint) immediately unwires slabs via `defer`.
        let failedWiring = SlabWiring()
        let failedSession = try Qwen4GGMLSession(
            container: container, plan: shipped, device: device, stopTokenIDs: [],
            expertSlabLockCalls: failedWiring.memoryLockCalls)
        defer { failedSession.shutdown() }
        var checkpoints = 0
        var lockedBeforeFailure = 0
        XCTAssertThrowsError(
            try failedSession.generate(
                inputTokenIDs: prompt, maxNewTokens: 8, stopTokenIDs: [],
                checkpoint: {
                    checkpoints += 1
                    if checkpoints == 2 {
                        lockedBeforeFailure = failedWiring.locked
                        throw RunError.underlying("synthetic checkpoint failure")
                    }
                }))
        XCTAssertEqual(lockedBeforeFailure, Int(shipped.expertSlabBytes))
        XCTAssertEqual(failedWiring.locked, 0, "unwired immediately on reply failure")
        XCTAssertFalse(failedSession.pass.isExpertSlabLockActive)

        // 4. Memory pressure mid-reply immediately unwires slabs without changing generated tokens.
        let pressureWiring = SlabWiring()
        let pressureSession = try Qwen4GGMLSession(
            container: container, plan: shipped, device: device, stopTokenIDs: [],
            expertSlabLockCalls: pressureWiring.memoryLockCalls)
        defer { pressureSession.shutdown() }
        var lockedBeforePressure = 0
        var lockedAfterPressure = -1
        let pressureTokens = try pressureSession.generate(
            inputTokenIDs: prompt, maxNewTokens: 8, stopTokenIDs: [],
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
        XCTAssertEqual(pressureTokens, Array(tokens.prefix(8)))

        // 5. Stale memory-pressure callback from an earlier lock generation does not unwire a new lock.
        let staleWiring = SlabWiring()
        let staleSession = try Qwen4GGMLSession(
            container: container, plan: shipped, device: device, stopTokenIDs: [],
            expertSlabLockCalls: staleWiring.memoryLockCalls)
        defer { staleSession.shutdown() }
        var reply1Generation: UInt64 = 0
        _ = try staleSession.generate(
            inputTokenIDs: prompt, maxNewTokens: 2, stopTokenIDs: [],
            onToken: { idx, _, _ in
                if idx == 0 {
                    reply1Generation = staleSession.pass.slabLockGenerationForTesting
                }
            })
        // Explicitly release (e.g., background) before Reply 2 so Reply 2 gets a new generation.
        staleSession.pass.endReplySlabLock()
        XCTAssertEqual(staleWiring.locked, 0)
        staleSession.reset()
        var lockedAfterStalePressure = 0
        var activeAfterStalePressure = false
        _ = try staleSession.generate(
            inputTokenIDs: prompt, maxNewTokens: 2, stopTokenIDs: [],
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
        // Idle memory pressure between replies also unwires immediately.
        staleSession.pass.simulateMemoryPressureForTesting()
        XCTAssertEqual(staleWiring.locked, 0)
        XCTAssertTrue(staleSession.pass.slabLockReleasedForMemoryPressure)

        // 6. Partial refusal (on slab 2) unwinds slab 1 cleanly; full refusal falls back gracefully
        //    with bit-identical tokens.
        let partialRefused = SlabWiring(refusingFrom: 2)
        XCTAssertEqual(try answer(shipped, partialRefused, wired: false), tokens)
        XCTAssertGreaterThan(partialRefused.peak, 0)
        XCTAssertEqual(partialRefused.locked, 0)

        let fullRefusedSession = try Qwen4GGMLSession(
            container: container, plan: shipped, device: device, stopTokenIDs: [],
            expertSlabLockCalls: SlabWiring(refusingFrom: 1).memoryLockCalls)
        defer { fullRefusedSession.shutdown() }
        _ = try fullRefusedSession.generate(inputTokenIDs: prompt, maxNewTokens: 2, stopTokenIDs: [])
        XCTAssertEqual(fullRefusedSession.pass.expertSlabLock?.isComplete, false)
        XCTAssertEqual(fullRefusedSession.pass.expertSlabLock?.error?.hasPrefix("ENOMEM"), true)

        // 7. Opt-out and macOS plans never call `mlock` and produce bit-identical tokens.
        let never = SlabWiring()
        XCTAssertEqual(try answer(unlocked, never, wired: false), tokens)
        XCTAssertEqual(try answer(macPlan, never, wired: false), tokens)
        XCTAssertEqual(never.asked, 0)

        // 8. End-to-end `Qwen4GGMLDecodeRunner`:
        //    - Single-shot (`chat == nil`) wires during run and unwires on completion.
        //    - Multi-turn foreground chat keeps slabs wired across back-to-back turns (zero
        //      redundant `mlock`/`munlock`), unwires immediately on `didEnterBackground`, and
        //      unwires immediately on `Qwen4GGMLHeldSessions.releaseAll()`.
        let runnerWiring = SlabWiring()
        let runner = Qwen4GGMLDecodeRunner(
            policy: iosPolicy(),
            stopTokenIDs: [],
            device: device,
            expertSlabLockCalls: runnerWiring.memoryLockCalls,
            backgroundNotificationCenter: bgCenter,
            backgroundNotificationName: bgNotification)
        let request = RunRequest(
            model: .qwen4_35BA3B,
            artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt),
            memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 4,
            workingDirectory: workDir)
        let outcome = await collect(try runner.start(request))
        XCTAssertNil(outcome.error)
        XCTAssertEqual(outcome.tokens.map(\.tokenID), Array(tokens.prefix(4)))
        XCTAssertEqual(runnerWiring.asked, container.routedExpertUnits.count)
        XCTAssertEqual(runnerWiring.peak, Int(shipped.expertSlabBytes))
        XCTAssertEqual(runnerWiring.locked, 0, "single-shot runner must unwire slabs when reply completes")
        XCTAssertTrue(outcome.logs.contains { $0.contains("slabs wired-foreground") })

        // Multi-turn foreground chat reuse through `Qwen4GGMLDecodeRunner`: zero mlock churn.
        let chatWiring = SlabWiring()
        let decodeAnswer: @Sendable ([Int]) -> String = { ids in ids.map(String.init).joined(separator: ",") }
        let k0 = Qwen4ChatHistory.start(template: "ggml-slab-fg")
        let k1User = Qwen4ChatHistory.adding(role: "user", text: "hi", to: k0)
        let chatRunner1 = Qwen4GGMLDecodeRunner(
            chat: Qwen4ChatContext(
                conversationID: "conv-slab-fg",
                historyKeyBeforeUser: k0,
                historyKeyThroughUser: k1User,
                continuationTokenIDs: [],
                decodeAnswer: decodeAnswer),
            policy: iosPolicy(),
            stopTokenIDs: [266],
            device: device,
            expertSlabLockCalls: chatWiring.memoryLockCalls,
            backgroundNotificationCenter: bgCenter,
            backgroundNotificationName: bgNotification)
        let chatOut1 = await collect(try chatRunner1.start(RunRequest(
            model: .qwen4_35BA3B,
            artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt),
            memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 4,
            workingDirectory: workDir)))
        XCTAssertNil(chatOut1.error)
        XCTAssertEqual(chatWiring.asked, container.routedExpertUnits.count)
        XCTAssertEqual(chatWiring.locked, Int(shipped.expertSlabBytes), "held foreground session stays wired")

        let genChat1 = try XCTUnwrap(chatOut1.summary?.tokenIDs)
        let k1Asst = Qwen4ChatHistory.adding(role: "assistant", text: decodeAnswer(genChat1), to: k1User)
        let k2User = Qwen4ChatHistory.adding(role: "user", text: "again", to: k1Asst)
        let chatRunner2 = Qwen4GGMLDecodeRunner(
            chat: Qwen4ChatContext(
                conversationID: "conv-slab-fg",
                historyKeyBeforeUser: k1Asst,
                historyKeyThroughUser: k2User,
                continuationTokenIDs: [69, 70],
                decodeAnswer: decodeAnswer),
            policy: iosPolicy(),
            stopTokenIDs: [266],
            device: device,
            expertSlabLockCalls: chatWiring.memoryLockCalls,
            backgroundNotificationCenter: bgCenter,
            backgroundNotificationName: bgNotification)
        let chatOut2 = await collect(try chatRunner2.start(RunRequest(
            model: .qwen4_35BA3B,
            artifact: ArtifactReference(root: containerURL),
            prompt: .tokenIDs(prompt + genChat1 + [266, 69, 70]),
            memoryBudgetBytes: 1 << 30,
            maximumNewTokens: 4,
            workingDirectory: workDir)))
        XCTAssertNil(chatOut2.error)
        XCTAssertTrue(chatOut2.logs.contains { $0.contains("continued from held GGML state") })
        XCTAssertEqual(chatWiring.asked, container.routedExpertUnits.count,
            "Turn 2 on held foreground session must incur zero redundant mlock calls")
        XCTAssertEqual(chatWiring.locked, Int(shipped.expertSlabBytes))

        // Background notification unwires held foreground session immediately.
        bgCenter.post(name: bgNotification, object: nil)
        XCTAssertEqual(chatWiring.locked, 0, "didEnterBackground must unwire held foreground session")

        // Eviction / release drops the held session cleanly.
        Qwen4GGMLHeldSessions.releaseAll()
        XCTAssertEqual(chatWiring.locked, 0)

        // Verify runner passes live `entryFootprintBytes`: choose a processLimit whose 3/4 ceiling
        // fits the synthetic container without entry footprint, but falls below the floor once the
        // live process footprint is deducted.
        if let liveEntry = ProcessFootprint.current()?.footprintBytes, liveEntry > 1 << 20 {
            let floorRequired = try Qwen4GGMLMemoryPlan.minimumFloorBytes(
                census: try Qwen4GGMLMemoryCensus(container: container),
                plannedPositions: prompt.count + 3,
                policy: macPolicy)
            // Pick processLimit so: floorRequired < 3/4 * processLimit < floorRequired + liveEntry
            let targetThreeQuarters = floorRequired + Swift.min(liveEntry / 2, 16 << 20)
            let tightProcessLimit = (targetThreeQuarters * 4) / 3 + 4
            let tightIOSPolicy = Qwen4GGMLMemoryPolicy(
                name: "iPhone-EntryDeducted",
                physicalMemoryBytes: Swift.max(tightProcessLimit, 8 << 30),
                processLimitBytes: tightProcessLimit,
                residencyCeilingBytes: nil,
                maximumBufferBytes: UInt64(device.maxBufferLength),
                nonWeightGPUReserveBytes: 64 << 20,
                defaultPrefillPassTokens: 4,
                statedExpertSlabWidth: slruWidth,
                enableMTP: false)
            // Without live entry footprint, standalone plan succeeds.
            XCTAssertNoThrow(
                try Qwen4GGMLMemoryPlan.plan(
                    container: container,
                    budgetBytes: floorRequired + (32 << 20),
                    plannedPositions: prompt.count + 3,
                    policy: tightIOSPolicy))
            // Through Qwen4GGMLDecodeRunner, live `entryFootprintBytes` is deducted so it refuses cleanly.
            let tightRunner = Qwen4GGMLDecodeRunner(
                policy: tightIOSPolicy,
                stopTokenIDs: [],
                device: device)
            let tightReq = RunRequest(
                model: .qwen4_35BA3B,
                artifact: ArtifactReference(root: containerURL),
                prompt: .tokenIDs(prompt),
                memoryBudgetBytes: floorRequired + (32 << 20),
                maximumNewTokens: 4,
                workingDirectory: workDir)
            let tightOutcome = await collect(try tightRunner.start(tightReq))
            guard case RunError.budgetBelowMinimum? = tightOutcome.error else {
                return XCTFail(
                    "expected live entryFootprintBytes deduction to refuse tight processLimit, got \(String(describing: tightOutcome.error))")
            }
        }
    }
    #endif
}

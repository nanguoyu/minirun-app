import Foundation

/// Self-contained Metal Shading Language source for the zero-MLX native Metal
/// DeepSeek-V4.1 GSQ-RCO (`format_version: 2`, `layout: "gguf"`) forward and
/// stateful decode runtime.
///
/// All 15 quantized GGML matvec/matmul/row-gather operations are dispatched
/// through ``GGMLQuantMetalKernels``. This library provides:
/// - Verbatim `BF16` and `F32` dense linear projections (`M >= 1`, zero BF16
///   dequantization inflation)
/// - `Q5_K` and `F32`/`BF16` token embedding row-to-HC stream tiling
/// - Plain RMSNorm (`F32` / `BF16` weights)
/// - Single-pass Sinkhorn Hyper-Connections (`inv_rms`, `split_sinkhorn` with
///   20 iterations, `hc_pre`, and V4.1 column-contracting `hc_post`)
/// - Split `MNRNENG1` v3 Engram RMSNorm-dot + signed-sqrt sigmoid gate + add
/// - Unified interleaved-pair trailing-channel RoPE (forward & inverse, plain & YaRN)
/// - Sliding-window ring assembly & ring update (race-free for arbitrary `T`)
/// - Ratio>1 per-channel softmax compressor pooling + pending-state persistence
/// - Lightning Indexer rectified weighted head scoring with causal reachability mask
/// - Online-softmax CSA2 + MLA attention with `attn_sinks` (up to `head_dim <= 2048`)
/// - Grouped `attn_output_a` layout transposes (`[T, G, D]` <-> `[G, T, D]`)
/// - Clamped SwiGLU (`silu(min(gate, limit)) * clamp(up, -limit, limit)`),
///   deterministic batched `k = 0..<K` weighted reduction,
///   indexed dense linear fallback, and GPU Top-K `sqrtsoftplus` + `exp_probs_b.bias`
///   routing (`noaux_tc`, arbitrary `E`, race-free, NaN/Inf-safe)
///
/// Zero `MLX` or `MLXBridge` dependency.
enum DeepSeekV41GGMLMetalSource {
    static let source = #"""
        #include <metal_stdlib>
        #include <metal_simdgroup>
        using namespace metal;

        // =====================================================================
        // Shared Scalar & Reduction Helpers
        // =====================================================================

        inline float dsv41_sigmoid(float x) {
            return 1.0f / (1.0f + exp(-x));
        }

        inline float dsv41_silu(float x) {
            return x * dsv41_sigmoid(x);
        }

        inline float dsv41_load_scalar(device const uchar* base, uint64_t idx, bool is_bf16) {
            if (is_bf16) {
                return float(((device const bfloat*)base)[idx]);
            } else {
                return ((device const float*)base)[idx];
            }
        }

        // Reduces `val` across a 256-thread (8-simdgroup) threadgroup using `scratch[8]`.
        inline float dsv41_tg_sum256(float val, uint tid, threadgroup float* scratch) {
            uint lane  = tid & 31u;
            uint sg_id = tid >> 5;
            float s = simd_sum(val);
            if (lane == 0u) {
                scratch[sg_id] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                float v = (lane < 8u) ? scratch[lane] : 0.0f;
                float total = simd_sum(v);
                if (lane == 0u) {
                    scratch[0] = total;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float res = scratch[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return res;
        }

        // =====================================================================
        // 1. Verbatim BF16 / F32 Dense Linear Projection (M >= 1)
        // =====================================================================

        // 48 bytes
        struct DSV41DenseLinearParams {
            uint64_t weight_byte_offset;
            uint64_t input_byte_offset;
            uint64_t output_byte_offset;
            uint32_t rows;
            uint32_t cols;
            uint32_t batch;
            uint32_t flags; // bit 0: accumulate, bit 1: weight_is_bf16
            uint32_t pad0;
            uint32_t pad1;
        };

        // Grid: (ceil(rows / 4), batch, 1), TG: (32, 4, 1)
        kernel void dsv41_ggml_linear_dense(
            device const uchar* weights [[buffer(0)]],
            device const uchar* input   [[buffer(1)]],
            device uchar*       output  [[buffer(2)]],
            constant DSV41DenseLinearParams& p [[buffer(3)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint3 tpitg [[thread_position_in_threadgroup]]
        ) {
            const uint row = tgpig.x * 4u + tpitg.y;
            const uint m   = tgpig.y;
            if (row >= p.rows || m >= p.batch) return;

            const uint lane = tpitg.x;
            const bool accum   = (p.flags & 1u) != 0u;
            const bool is_bf16 = (p.flags & 2u) != 0u;

            device const float* x = (device const float*)(input + p.input_byte_offset)
                + uint64_t(m) * uint64_t(p.cols);
            device const uchar* w_base = weights + p.weight_byte_offset;
            const uint64_t w_row_off = uint64_t(row) * uint64_t(p.cols);

            float acc = 0.0f;
            if (is_bf16) {
                device const bfloat* w = ((device const bfloat*)w_base) + w_row_off;
                for (uint k = lane; k < p.cols; k += 32u) {
                    acc = fma(float(w[k]), x[k], acc);
                }
            } else {
                device const float* w = ((device const float*)w_base) + w_row_off;
                for (uint k = lane; k < p.cols; k += 32u) {
                    acc = fma(w[k], x[k], acc);
                }
            }
            float sum = simd_sum(acc);
            if (lane == 0u) {
                device float* y = (device float*)(output + p.output_byte_offset);
                uint64_t idx = uint64_t(m) * uint64_t(p.rows) + uint64_t(row);
                y[idx] = accum ? (y[idx] + sum) : sum;
            }
        }

        // SIMD group `sg` of `nsg` takes the blocks `sg, sg + nsg, ...` of 128 columns, a lane four of each.
        template <typename W, typename PackedW>
        inline float dsv41_dense_part(
            device const W* w, device const float* x, uint cols, uint sg, uint nsg, uint lane
        ) {
            float4 acc = float4(0.0f);
            uint k = sg * 128u + lane * 4u;
            for (; k + 4u <= cols; k += nsg * 128u) {
                acc = fma(
                    float4(*(device const PackedW*)(w + k)),
                    float4(*(device const packed_float4*)(x + k)), acc);
            }
            for (uint c = k; c < cols; ++c) {
                acc[c - k] = fma(float(w[c]), x[c], acc[c - k]);
            }
            return simd_sum((acc.x + acc.y) + (acc.z + acc.w));
        }

        // The projection above for few rows of many columns: one threadgroup does one
        // (row, input), and its SIMD groups share the columns. Lane 0 of SIMD group 0 adds
        // their sums in ascending order. What a row gets depends on `nsg`, never on `batch`.
        // `part`: nsg sums.
        // Grid: (rows, batch, 1), TG: (32 * nsg, 1, 1)
        kernel void dsv41_ggml_linear_dense_shared(
            device const uchar* weights [[buffer(0)]],
            device const uchar* input   [[buffer(1)]],
            device uchar*       output  [[buffer(2)]],
            constant DSV41DenseLinearParams& p [[buffer(3)]],
            threadgroup float*  part    [[threadgroup(0)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint  lane  [[thread_index_in_simdgroup]],
            uint  sg    [[simdgroup_index_in_threadgroup]],
            uint  nsg   [[simdgroups_per_threadgroup]]
        ) {
            const uint row = tgpig.x;
            const uint m   = tgpig.y;
            const bool accum   = (p.flags & 1u) != 0u;
            const bool is_bf16 = (p.flags & 2u) != 0u;

            device const float* x = (device const float*)(input + p.input_byte_offset)
                + uint64_t(m) * uint64_t(p.cols);
            device const uchar* w_base = weights + p.weight_byte_offset;
            const uint64_t w_row_off = uint64_t(row) * uint64_t(p.cols);

            const float sum = is_bf16
                ? dsv41_dense_part<bfloat, packed_bfloat4>(
                    (device const bfloat*)w_base + w_row_off, x, p.cols, sg, nsg, lane)
                : dsv41_dense_part<float, packed_float4>(
                    (device const float*)w_base + w_row_off, x, p.cols, sg, nsg, lane);
            if (lane == 0u) part[sg] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg != 0u || lane != 0u) return;

            float total = part[0];
            for (uint i = 1u; i < nsg; ++i) total += part[i];
            device float* y = (device float*)(output + p.output_byte_offset);
            const uint64_t idx = uint64_t(m) * uint64_t(p.rows) + uint64_t(row);
            y[idx] = accum ? (y[idx] + total) : total;
        }

        // 72 bytes (8-byte aligned)
        struct DSV41IndexedDenseParams {
            uint64_t weight_base_offset;
            uint64_t expert_stride_bytes;
            uint64_t input_base_offset;
            uint64_t input_expert_stride_bytes;
            uint64_t output_base_offset;
            uint64_t output_expert_stride_bytes;
            uint32_t rows;
            uint32_t cols;
            uint32_t expert_count;
            uint32_t flags; // bit 0: accumulate, bit 1: weight_is_bf16
            uint32_t pad0;
            uint32_t pad1;
        };

        // Grid: (ceil(rows / 4), expert_count, 1), TG: (32, 4, 1)
        kernel void v41_ggml_linear_dense_indexed(
            device const uchar*    weights      [[buffer(0)]],
            device const uchar*    input        [[buffer(1)]],
            device uchar*          output       [[buffer(2)]],
            constant DSV41IndexedDenseParams& p [[buffer(3)]],
            device const uint32_t* slot_indices [[buffer(4)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint3 tpitg [[thread_position_in_threadgroup]]
        ) {
            const uint row = tgpig.x * 4u + tpitg.y;
            const uint k   = tgpig.y;
            if (row >= p.rows || k >= p.expert_count) return;

            const uint lane = tpitg.x;
            const bool accum   = (p.flags & 1u) != 0u;
            const bool is_bf16 = (p.flags & 2u) != 0u;
            const uint64_t slot = uint64_t(slot_indices[k]);

            device const float* x = (device const float*)(
                input + p.input_base_offset + uint64_t(k) * p.input_expert_stride_bytes);
            device const uchar* w_base = weights + p.weight_base_offset + slot * p.expert_stride_bytes;
            const uint64_t w_row_off = uint64_t(row) * uint64_t(p.cols);

            float acc = 0.0f;
            if (is_bf16) {
                device const bfloat* w = ((device const bfloat*)w_base) + w_row_off;
                for (uint c = lane; c < p.cols; c += 32u) {
                    acc = fma(float(w[c]), x[c], acc);
                }
            } else {
                device const float* w = ((device const float*)w_base) + w_row_off;
                for (uint c = lane; c < p.cols; c += 32u) {
                    acc = fma(w[c], x[c], acc);
                }
            }
            float sum = simd_sum(acc);
            if (lane == 0u) {
                device float* y = (device float*)(
                    output + p.output_base_offset + uint64_t(k) * p.output_expert_stride_bytes);
                y[row] = accum ? (y[row] + sum) : sum;
            }
        }

        // =====================================================================
        // 2. Token Embeddings (F32 / BF16 / Q5_K) -> HC Stream H[T, hc, D]
        // =====================================================================

        // 32 bytes
        struct DSV41EmbedParams {
            uint64_t src_byte_offset;
            uint32_t tokens;
            uint32_t hidden;
            uint32_t hc_mult;
            uint32_t is_bf16;
            uint32_t row_bytes;
            uint32_t pad0;
        };

        kernel void dsv41_ggml_embed_dense_to_hc(
            device const uchar* src [[buffer(0)]],
            device float*       dst [[buffer(1)]],
            constant DSV41EmbedParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint total = p.tokens * p.hc_mult * p.hidden;
            if (gid >= total) return;
            const uint d = gid % p.hidden;
            const uint rem = gid / p.hidden;
            const uint t = rem / p.hc_mult;
            const uint64_t src_idx = uint64_t(t) * uint64_t(p.hidden) + uint64_t(d);
            dst[gid] = dsv41_load_scalar(src + p.src_byte_offset, src_idx, p.is_bf16 != 0u);
        }

        inline void dsv41_get_scale_min_k4(uint j, device const uchar* sc, thread uchar& d_out, thread uchar& m_out) {
            if (j < 4u) {
                d_out = sc[j] & 63u;
                m_out = sc[j + 4u] & 63u;
            } else {
                d_out = (sc[j + 4u] & 0x0Fu) | ((sc[j - 4u] >> 6u) << 4u);
                m_out = (sc[j + 4u] >> 4u) | ((sc[j] >> 6u) << 4u);
            }
        }

        // Grid: (tokens * (hidden / 256), 1, 1), TG: (256, 1, 1)
        // Dequantizes Q5_K embedding rows directly into H[T, hc, D] on GPU.
        kernel void dsv41_ggml_embed_q5_k_to_hc(
            device const uchar* src [[buffer(0)]],
            device float*       dst [[buffer(1)]],
            constant DSV41EmbedParams& p [[buffer(2)]],
            uint tgpig [[threadgroup_position_in_grid]],
            uint tid   [[thread_position_in_threadgroup]]
        ) {
            const uint blocks_per_row = p.hidden / 256u;
            const uint t = tgpig / blocks_per_row;
            const uint b = tgpig % blocks_per_row;
            if (t >= p.tokens) return;

            device const uchar* blk = src + p.src_byte_offset
                + uint64_t(t) * uint64_t(p.row_bytes)
                + uint64_t(b) * 176u;

            const float d    = float(*(device const half*)(blk));
            const float dmin = float(*(device const half*)(blk + 2u));
            device const uchar* scales = blk + 4u;
            device const uchar* qh     = blk + 16u;
            device const uchar* ql     = blk + 48u;

            const uint grp = tid >> 6u;          // 0..3 (each covers 64 elems)
            const uint hi_half = (tid >> 5u) & 1u; // 0: low nibble, 1: high nibble
            const uint l = tid & 31u;            // 0..31

            const uint is_idx = grp * 2u + hi_half;
            uchar sc_u = 0u, m_u = 0u;
            dsv41_get_scale_min_k4(is_idx, scales, sc_u, m_u);
            const float dl = d * float(sc_u);
            const float ml = dmin * float(m_u);

            const uchar ql_byte = ql[grp * 32u + l];
            const uchar qh_byte = qh[l];
            const uchar low4 = hi_half == 0u ? (ql_byte & 0x0Fu) : (ql_byte >> 4u);
            const uchar hbit = ((qh_byte >> (grp * 2u + hi_half)) & 1u) << 4u;
            const float val = dl * float(low4 | hbit) - ml;

            const uint col = b * 256u + tid;
            const uint64_t t_base = uint64_t(t) * uint64_t(p.hc_mult) * uint64_t(p.hidden);
            for (uint s = 0u; s < p.hc_mult; ++s) {
                dst[t_base + uint64_t(s) * uint64_t(p.hidden) + uint64_t(col)] = val;
            }
        }

        // =====================================================================
        // 3. Plain RMSNorm (`F32` / `BF16` weights)
        // =====================================================================

        // 32 bytes
        struct DSV41RMSNormParams {
            uint64_t weight_byte_offset;
            uint32_t num_rows;
            uint32_t cols;
            uint32_t weight_is_bf16;
            float    eps;
            uint32_t pad0;
            uint32_t pad1;
        };

        // Grid: (num_rows, 1, 1), TG: (256, 1, 1)
        kernel void dsv41_ggml_rms_norm(
            device const float* input  [[buffer(0)]],
            device const uchar* weight [[buffer(1)]],
            device float*       output [[buffer(2)]],
            constant DSV41RMSNormParams& p [[buffer(3)]],
            uint tgpig [[threadgroup_position_in_grid]],
            uint tid   [[thread_position_in_threadgroup]]
        ) {
            if (tgpig >= p.num_rows) return;
            threadgroup float scratch[8];

            const uint64_t row_off = uint64_t(tgpig) * uint64_t(p.cols);
            device const float* x = input + row_off;
            device float*       y = output + row_off;

            float sq = 0.0f;
            for (uint d = tid; d < p.cols; d += 256u) {
                float v = x[d];
                sq = fma(v, v, sq);
            }
            float total_sq = dsv41_tg_sum256(sq, tid, scratch);
            float inv_rms = rsqrt(total_sq / float(p.cols) + p.eps);

            device const uchar* w_base = weight + p.weight_byte_offset;
            const bool is_bf16 = p.weight_is_bf16 != 0u;
            for (uint d = tid; d < p.cols; d += 256u) {
                float w = dsv41_load_scalar(w_base, d, is_bf16);
                y[d] = x[d] * inv_rms * w;
            }
        }

        // =====================================================================
        // 4. Single-Pass Sinkhorn Hyper-Connections
        // =====================================================================

        // 48 bytes
        struct DSV41HCParams {
            uint64_t scale_byte_offset;
            uint64_t base_byte_offset;
            uint32_t tokens;
            uint32_t hidden;
            uint32_t hc_mult;
            uint32_t sinkhorn_iters;
            float    rms_eps;
            float    hc_eps;
            uint32_t flags; // bit 0: scale_is_bf16, bit 1: base_is_bf16, bit 2: use_copy0
            uint32_t pad0;
        };

        // Grid: (tokens, 1, 1), TG: (256, 1, 1)
        kernel void dsv41_ggml_hc_inv_rms(
            device const float* hidden  [[buffer(0)]],
            device float*       inv_rms [[buffer(1)]],
            constant DSV41HCParams& p [[buffer(2)]],
            uint tgpig [[threadgroup_position_in_grid]],
            uint tid   [[thread_position_in_threadgroup]]
        ) {
            if (tgpig >= p.tokens) return;
            threadgroup float scratch[8];

            const uint width = p.hc_mult * p.hidden;
            device const float* x = hidden + uint64_t(tgpig) * uint64_t(width);
            float sq = 0.0f;
            for (uint i = tid; i < width; i += 256u) {
                float v = x[i];
                sq = fma(v, v, sq);
            }
            float total_sq = dsv41_tg_sum256(sq, tid, scratch);
            if (tid == 0u) {
                inv_rms[tgpig] = rsqrt(total_sq / float(width) + p.rms_eps);
            }
        }

        // 1 thread per token (supports hc_mult <= 8).
        kernel void dsv41_ggml_hc_split_sinkhorn(
            device const float* proj      [[buffer(0)]],
            device const float* inv_rms   [[buffer(1)]],
            device const uchar* scale_buf [[buffer(2)]],
            device const uchar* base_buf  [[buffer(3)]],
            device float*       pre_out   [[buffer(4)]],
            device float*       post_out  [[buffer(5)]],
            device float*       comb_out  [[buffer(6)]],
            constant DSV41HCParams& p [[buffer(7)]],
            uint t [[thread_position_in_grid]]
        ) {
            if (t >= p.tokens) return;
            const uint hc = p.hc_mult;
            const uint mix_dim = (2u + hc) * hc;
            const bool sc_bf16 = (p.flags & 1u) != 0u;
            const bool bs_bf16 = (p.flags & 2u) != 0u;

            device const uchar* sc_ptr = scale_buf + p.scale_byte_offset;
            device const uchar* bs_ptr = base_buf + p.base_byte_offset;
            const float s0 = dsv41_load_scalar(sc_ptr, 0u, sc_bf16);
            const float s1 = dsv41_load_scalar(sc_ptr, 1u, sc_bf16);
            const float s2 = dsv41_load_scalar(sc_ptr, 2u, sc_bf16);
            const float ir = inv_rms[t];
            const float heps = p.hc_eps;

            device const float* pr = proj + uint64_t(t) * uint64_t(mix_dim);

            for (uint s = 0u; s < hc; ++s) {
                float b0 = dsv41_load_scalar(bs_ptr, s, bs_bf16);
                float b1 = dsv41_load_scalar(bs_ptr, hc + s, bs_bf16);
                pre_out[uint64_t(t) * uint64_t(hc) + s]  = dsv41_sigmoid(pr[s] * ir * s0 + b0) + heps;
                post_out[uint64_t(t) * uint64_t(hc) + s] = 2.0f * dsv41_sigmoid(pr[hc + s] * ir * s1 + b1);
            }

            float mat[64];
            for (uint i = 0u; i < hc; ++i) {
                float row_max = -INFINITY;
                for (uint j = 0u; j < hc; ++j) {
                    uint idx = 2u * hc + i * hc + j;
                    float b2 = dsv41_load_scalar(bs_ptr, idx, bs_bf16);
                    float v = pr[idx] * ir * s2 + b2;
                    mat[i * hc + j] = v;
                    row_max = max(row_max, v);
                }
                float row_sum = 0.0f;
                for (uint j = 0u; j < hc; ++j) {
                    float e = exp(mat[i * hc + j] - row_max);
                    mat[i * hc + j] = e;
                    row_sum += e;
                }
                float inv_row = 1.0f / row_sum;
                for (uint j = 0u; j < hc; ++j) {
                    mat[i * hc + j] = mat[i * hc + j] * inv_row + heps;
                }
            }

            // First column normalization.
            for (uint j = 0u; j < hc; ++j) {
                float col_sum = 0.0f;
                for (uint i = 0u; i < hc; ++i) col_sum += mat[i * hc + j];
                float inv_col = 1.0f / (col_sum + heps);
                for (uint i = 0u; i < hc; ++i) mat[i * hc + j] *= inv_col;
            }

            for (uint it = 1u; it < p.sinkhorn_iters; ++it) {
                for (uint i = 0u; i < hc; ++i) {
                    float row_sum = 0.0f;
                    for (uint j = 0u; j < hc; ++j) row_sum += mat[i * hc + j];
                    float inv_row = 1.0f / (row_sum + heps);
                    for (uint j = 0u; j < hc; ++j) mat[i * hc + j] *= inv_row;
                }
                for (uint j = 0u; j < hc; ++j) {
                    float col_sum = 0.0f;
                    for (uint i = 0u; i < hc; ++i) col_sum += mat[i * hc + j];
                    float inv_col = 1.0f / (col_sum + heps);
                    for (uint i = 0u; i < hc; ++i) mat[i * hc + j] *= inv_col;
                }
            }

            const uint64_t c_base = uint64_t(t) * uint64_t(hc * hc);
            for (uint k = 0u; k < hc * hc; ++k) {
                comb_out[c_base + k] = mat[k];
            }
        }

        kernel void dsv41_ggml_hc_pre(
            device const float* hidden  [[buffer(0)]],
            device const float* pre_mix [[buffer(1)]],
            device float*       output  [[buffer(2)]],
            constant DSV41HCParams& p [[buffer(3)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint total = p.tokens * p.hidden;
            if (gid >= total) return;
            const uint t = gid / p.hidden;
            const uint d = gid % p.hidden;
            const uint64_t t_base = uint64_t(t) * uint64_t(p.hc_mult) * uint64_t(p.hidden);
            if ((p.flags & 4u) != 0u) {
                output[gid] = hidden[t_base + d];
                return;
            }
            float acc = 0.0f;
            for (uint s = 0u; s < p.hc_mult; ++s) {
                float w = pre_mix[uint64_t(t) * uint64_t(p.hc_mult) + s];
                acc = fma(w, hidden[t_base + uint64_t(s) * uint64_t(p.hidden) + d], acc);
            }
            output[gid] = acc;
        }

        // V4.1 hc_post: out[t, j, d] = post[t, j] * branch[t, d] + sum_i comb[t, i, j] * residual[t, i, d].
        // Note: writes to `hidden_out` separate from `residual` (or double-buffered).
        kernel void dsv41_ggml_hc_post(
            device const float* branch     [[buffer(0)]],
            device const float* residual   [[buffer(1)]],
            device const float* post_mix   [[buffer(2)]],
            device const float* comb_mix   [[buffer(3)]],
            device float*       hidden_out [[buffer(4)]],
            constant DSV41HCParams& p [[buffer(5)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint total = p.tokens * p.hc_mult * p.hidden;
            if (gid >= total) return;
            const uint d = gid % p.hidden;
            const uint rem = gid / p.hidden;
            const uint j = rem % p.hc_mult;
            const uint t = rem / p.hc_mult;
            const uint hc = p.hc_mult;

            float acc = post_mix[uint64_t(t) * uint64_t(hc) + j]
                * branch[uint64_t(t) * uint64_t(p.hidden) + d];
            const uint64_t r_base = uint64_t(t) * uint64_t(hc) * uint64_t(p.hidden);
            const uint64_t c_base = uint64_t(t) * uint64_t(hc * hc);
            for (uint i = 0u; i < hc; ++i) {
                float c_ij = comb_mix[c_base + i * hc + j];
                acc = fma(c_ij, residual[r_base + uint64_t(i) * uint64_t(p.hidden) + d], acc);
            }
            hidden_out[gid] = acc;
        }

        // =====================================================================
        // 5. Engram Gate + Residual Add (`build_engram`)
        // =====================================================================

        // 32 bytes
        struct DSV41EngramParams {
            uint64_t egate_byte_offset;
            uint32_t tokens;
            uint32_t hidden;
            uint32_t hc_mult;
            uint32_t egate_is_bf16;
            float    rms_eps;
            uint32_t pad0;
        };

        // Grid: (tokens * hc_mult, 1, 1), TG: (256, 1, 1)
        kernel void dsv41_ggml_engram_gate_add(
            device float*       hidden [[buffer(0)]],
            device const float* kv     [[buffer(1)]], // [T, (hc + 1) * D]
            device const uchar* egate  [[buffer(2)]], // [hc, D]
            constant DSV41EngramParams& p [[buffer(3)]],
            uint tgpig [[threadgroup_position_in_grid]],
            uint tid   [[thread_position_in_threadgroup]]
        ) {
            const uint total_groups = p.tokens * p.hc_mult;
            if (tgpig >= total_groups) return;
            threadgroup float scratch[8];

            const uint t = tgpig / p.hc_mult;
            const uint s = tgpig % p.hc_mult;
            const uint D = p.hidden;
            const uint hc = p.hc_mult;

            const uint64_t h_off = uint64_t(tgpig) * uint64_t(D);
            const uint64_t kv_t_off = uint64_t(t) * uint64_t((hc + 1u) * D);
            const uint64_t k_off = kv_t_off + uint64_t(s) * uint64_t(D);
            const uint64_t v_off = kv_t_off + uint64_t(hc) * uint64_t(D);
            const uint64_t g_off = uint64_t(s) * uint64_t(D);

            float sq_h = 0.0f;
            float sq_k = 0.0f;
            for (uint d = tid; d < D; d += 256u) {
                float hv = hidden[h_off + d];
                float kvv = kv[k_off + d];
                sq_h = fma(hv, hv, sq_h);
                sq_k = fma(kvv, kvv, sq_k);
            }
            float inv_rms_h = rsqrt(dsv41_tg_sum256(sq_h, tid, scratch) / float(D) + p.rms_eps);
            float inv_rms_k = rsqrt(dsv41_tg_sum256(sq_k, tid, scratch) / float(D) + p.rms_eps);

            device const uchar* g_base = egate + p.egate_byte_offset;
            const bool is_bf16 = p.egate_is_bf16 != 0u;
            float dot = 0.0f;
            for (uint d = tid; d < D; d += 256u) {
                float gw = dsv41_load_scalar(g_base, g_off + d, is_bf16);
                float prod = (hidden[h_off + d] * inv_rms_h) * (kv[k_off + d] * inv_rms_k) * gw;
                dot += prod;
            }
            float total_dot = dsv41_tg_sum256(dot, tid, scratch) * rsqrt(float(D));
            float mag = sqrt(max(fabs(total_dot), 1e-6f));
            float signed_mag = (total_dot < 0.0f) ? -mag : mag;
            float gate = dsv41_sigmoid(signed_mag);

            for (uint d = tid; d < D; d += 256u) {
                hidden[h_off + d] += gate * kv[v_off + d];
            }
        }

        // =====================================================================
        // 6. Unified Trailing-Channel Interleaved-Pair RoPE (Forward & Inverse)
        // =====================================================================

        // 32 bytes
        struct DSV41RoPEParams {
            uint32_t tokens;
            uint32_t heads;
            uint32_t vec_dim;
            uint32_t rope_dim;
            uint32_t start_pos;
            uint32_t pos_stride;
            uint32_t inverse;
            uint32_t pad0;
        };

        kernel void dsv41_ggml_rope_tail(
            device float*       data  [[buffer(0)]],
            device const float* freqs [[buffer(1)]],
            constant DSV41RoPEParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint half_rope = p.rope_dim >> 1u;
            const uint total = p.tokens * p.heads * half_rope;
            if (gid >= total) return;

            const uint pair = gid % half_rope;
            const uint rem  = gid / half_rope;
            const uint h    = rem % p.heads;
            const uint t    = rem / p.heads;

            const uint pos = p.start_pos + t * p.pos_stride;
            const float angle = float(pos) * freqs[pair];
            const float c = cos(angle);
            const float s = (p.inverse != 0u) ? -sin(angle) : sin(angle);

            const uint offset = p.vec_dim - p.rope_dim;
            const uint64_t idx = uint64_t(t * p.heads + h) * uint64_t(p.vec_dim)
                + uint64_t(offset + 2u * pair);
            const float x0 = data[idx];
            const float x1 = data[idx + 1u];
            data[idx]      = fma(x0, c, -x1 * s);
            data[idx + 1u] = fma(x0, s,  x1 * c);
        }

        // =====================================================================
        // 7. Sliding-Window Ring Assembly & Update
        // =====================================================================

        // 32 bytes
        struct DSV41WindowParams {
            uint32_t tokens;
            uint32_t start_pos;
            uint32_t hist_len;
            uint32_t window_size;
            uint32_t head_dim;
            uint32_t pad0;
            uint32_t pad1;
            uint32_t pad2;
        };

        kernel void dsv41_ggml_window_assemble(
            device const float* ring   [[buffer(0)]],
            device const float* new_kv [[buffer(1)]],
            device float*       dst    [[buffer(2)]],
            constant DSV41WindowParams& p [[buffer(3)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint total_rows = p.hist_len + p.tokens;
            const uint total = total_rows * p.head_dim;
            if (gid >= total) return;
            const uint row = gid / p.head_dim;
            const uint d   = gid % p.head_dim;
            if (row < p.hist_len) {
                const uint abs_pos = (p.start_pos - p.hist_len) + row;
                const uint slot = abs_pos % p.window_size;
                dst[gid] = ring[uint64_t(slot) * uint64_t(p.head_dim) + d];
            } else {
                const uint t = row - p.hist_len;
                dst[gid] = new_kv[uint64_t(t) * uint64_t(p.head_dim) + d];
            }
        }

        kernel void dsv41_ggml_window_update_ring(
            device const float* new_kv [[buffer(0)]],
            device float*       ring   [[buffer(1)]],
            constant DSV41WindowParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint write_count = min(p.tokens, p.window_size);
            const uint total = write_count * p.head_dim;
            if (gid >= total) return;
            const uint i = gid / p.head_dim;
            const uint d = gid % p.head_dim;
            const uint t = (p.tokens - write_count) + i;
            const uint slot = (p.start_pos + t) % p.window_size;
            ring[uint64_t(slot) * uint64_t(p.head_dim) + d] =
                new_kv[uint64_t(t) * uint64_t(p.head_dim) + d];
        }

        // =====================================================================
        // 8. Ratio>1 Per-Channel Softmax Compressor Pooling + Pending Persist
        // =====================================================================

        // 32 bytes
        struct DSV41CompPoolParams {
            uint32_t tokens;
            uint32_t pending;
            uint32_t ratio;
            uint32_t new_blocks;
            uint32_t rem;
            uint32_t head_dim;
            uint32_t pad0;
            uint32_t pad1;
        };

        // 1 thread per channel `d in 0..<head_dim`: pools `new_blocks` and updates
        // double-buffered pending_out from pending_in + state_kv/score.
        kernel void dsv41_ggml_compressor_pool(
            device const float* state_kv      [[buffer(0)]],
            device const float* state_score   [[buffer(1)]],
            device const float* pending_kv_in [[buffer(2)]],
            device const float* pending_sc_in [[buffer(3)]],
            device float*       pooled_out    [[buffer(4)]],
            device float*       pending_kv_out [[buffer(5)]],
            device float*       pending_sc_out [[buffer(6)]],
            constant DSV41CompPoolParams& p [[buffer(7)]],
            uint d [[thread_position_in_grid]]
        ) {
            if (d >= p.head_dim) return;
            const uint Dh = p.head_dim;

            for (uint b = 0u; b < p.new_blocks; ++b) {
                const uint base_idx = b * p.ratio;
                float max_s = -INFINITY;
                for (uint r = 0u; r < p.ratio; ++r) {
                    uint idx = base_idx + r;
                    float sv = (idx < p.pending)
                        ? pending_sc_in[uint64_t(idx) * uint64_t(Dh) + d]
                        : state_score[uint64_t(idx - p.pending) * uint64_t(Dh) + d];
                    max_s = max(max_s, sv);
                }
                float sum_e = 0.0f;
                float weighted = 0.0f;
                for (uint r = 0u; r < p.ratio; ++r) {
                    uint idx = base_idx + r;
                    float sv = (idx < p.pending)
                        ? pending_sc_in[uint64_t(idx) * uint64_t(Dh) + d]
                        : state_score[uint64_t(idx - p.pending) * uint64_t(Dh) + d];
                    float vv = (idx < p.pending)
                        ? pending_kv_in[uint64_t(idx) * uint64_t(Dh) + d]
                        : state_kv[uint64_t(idx - p.pending) * uint64_t(Dh) + d];
                    float e = exp(sv - max_s);
                    sum_e += e;
                    weighted = fma(e, vv, weighted);
                }
                pooled_out[uint64_t(b) * uint64_t(Dh) + d] = weighted / sum_e;
            }

            if (p.rem > 0u) {
                const uint cutoff = p.new_blocks * p.ratio;
                for (uint r = 0u; r < p.rem; ++r) {
                    uint idx = cutoff + r;
                    float vv = (idx < p.pending)
                        ? pending_kv_in[uint64_t(idx) * uint64_t(Dh) + d]
                        : state_kv[uint64_t(idx - p.pending) * uint64_t(Dh) + d];
                    float sv = (idx < p.pending)
                        ? pending_sc_in[uint64_t(idx) * uint64_t(Dh) + d]
                        : state_score[uint64_t(idx - p.pending) * uint64_t(Dh) + d];
                    pending_kv_out[uint64_t(r) * uint64_t(Dh) + d] = vv;
                    pending_sc_out[uint64_t(r) * uint64_t(Dh) + d] = sv;
                }
            }
        }

        // =====================================================================
        // 9. Lightning Indexer Scoring (`sum_h relu(iq . ik) * iw`)
        // =====================================================================

        // 32 bytes
        struct DSV41IndexerParams {
            uint32_t tokens;
            uint32_t start_pos;
            uint32_t ratio;
            uint32_t n_comp;
            uint32_t idx_heads;
            uint32_t idx_dim;
            float    scale;
            uint32_t count;
        };

        kernel void dsv41_ggml_scale_inplace(
            device float* data [[buffer(0)]],
            constant DSV41IndexerParams& p [[buffer(1)]],
            uint gid [[thread_position_in_grid]]
        ) {
            if (gid >= p.count) return;
            data[gid] *= p.scale;
        }

        // Grid: (ceil(n_comp / 4), tokens, 1), TG: (32, 4, 1)
        kernel void dsv41_ggml_indexer_score(
            device const float* iq     [[buffer(0)]], // [T, idx_heads, idx_dim]
            device const float* ik     [[buffer(1)]], // [n_comp, idx_dim]
            device const float* iw     [[buffer(2)]], // [T, idx_heads]
            device float*       scores [[buffer(3)]], // [T, n_comp]
            constant DSV41IndexerParams& p [[buffer(4)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint3 tpitg [[thread_position_in_threadgroup]]
        ) {
            const uint g = tgpig.x * 4u + tpitg.y;
            const uint t = tgpig.y;
            if (g >= p.n_comp || t >= p.tokens) return;

            const uint lane = tpitg.x;
            const uint n_vis = (p.start_pos + t + 1u) / p.ratio;
            if (g >= n_vis) {
                if (lane == 0u) {
                    scores[uint64_t(t) * uint64_t(p.n_comp) + g] = -INFINITY;
                }
                return;
            }

            device const float* k_row = ik + uint64_t(g) * uint64_t(p.idx_dim);
            float total = 0.0f;
            for (uint h = 0u; h < p.idx_heads; ++h) {
                device const float* q_row = iq
                    + uint64_t(t * p.idx_heads + h) * uint64_t(p.idx_dim);
                float dot = 0.0f;
                for (uint d = lane; d < p.idx_dim; d += 32u) {
                    dot = fma(q_row[d], k_row[d], dot);
                }
                float sum = simd_sum(dot);
                if (lane == 0u && sum > 0.0f) {
                    total = fma(sum, iw[uint64_t(t) * uint64_t(p.idx_heads) + h], total);
                }
            }
            if (lane == 0u) {
                scores[uint64_t(t) * uint64_t(p.n_comp) + g] = total;
            }
        }

        // =====================================================================
        // 10. CSA2 + MLA Online-Softmax Attention with `attn_sinks`
        // =====================================================================

        // 48 bytes
        struct DSV41AttnParams {
            uint64_t sinks_byte_offset;
            uint32_t tokens;
            uint32_t heads;
            uint32_t head_dim;
            uint32_t start_pos;
            uint32_t base_pos;
            uint32_t window_size;
            uint32_t has_comp;
            uint32_t sinks_is_bf16;
            float    kq_scale;
            uint32_t pad0;
        };

        // One threadgroup does one (head, token). Its entries are one list: the
        // causal sliding window [max(0, pos - window_size + 1) ... pos] in order, then the
        // selected compressed keys. SIMD group `sg` of `nsg` takes entries
        // `sg, sg + nsg, ...` with an online softmax of its own that starts at the sink's
        // score with no weight, so a SIMD group without entries adds nothing. SIMD group 0
        // merges them in ascending order and gives the sink its weight there, once.
        // What a row gets depends on its own list and on `nsg`, never on how many rows the
        // pass has or where the window buffer starts.
        // `V` is the unit a lane works on (float4 or float), `N` the most units a lane has.
        // `acc`: nsg * (head_dim / width of V) units, `part`: nsg pairs (largest score, sum).
        inline float dsv41_dot(float4 a, float4 b) { return dot(a, b); }
        inline float dsv41_dot(float a, float b) { return a * b; }

        // Grid: (heads, tokens, 1), TG: (32 * nsg, 1, 1).
        template <typename V, typename PackedV, uint N>
        [[kernel]] void dsv41_csa2_attention(
            device const float*    q           [[buffer(0)]], // [T, H, Dh]
            device const float*    window_keys [[buffer(1)]], // [histLen + T, Dh]
            device const float*    comp_keys   [[buffer(2)]], // [n_comp, Dh] (unused if has_comp == 0)
            device const uchar*    sinks       [[buffer(3)]], // [H]
            device const uint32_t* comp_idxs   [[buffer(4)]], // flattened valid comp indices
            device const uint32_t* comp_offs   [[buffer(5)]], // [T]
            device const uint32_t* comp_counts [[buffer(6)]], // [T]
            device float*          output      [[buffer(7)]], // [T, H, Dh]
            constant DSV41AttnParams& p [[buffer(8)]],
            threadgroup V*         acc         [[threadgroup(0)]],
            threadgroup float2*    part        [[threadgroup(1)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint  lane  [[thread_index_in_simdgroup]],
            uint  sg    [[simdgroup_index_in_threadgroup]],
            uint  nsg   [[simdgroups_per_threadgroup]]
        ) {
            const uint h = tgpig.x;
            const uint t = tgpig.y;
            const uint Dh = p.head_dim;
            const uint units = Dh / (sizeof(V) / sizeof(float));
            const uint64_t q_base = uint64_t(t * p.heads + h) * uint64_t(Dh);
            device const PackedV* q_row = (device const PackedV*)(q + q_base);

            const uint pos = p.start_pos + t;
            const uint win_count = min(pos + 1u, p.window_size);
            const uint win_first = pos + 1u - win_count - p.base_pos;
            device const uint32_t* comp_list = comp_idxs;
            uint count = win_count;
            if (p.has_comp != 0u) {
                comp_list += comp_offs[t];
                count += comp_counts[t];
            }

            V q_reg[N];
            V sum[N];
            for (uint j = 0u; j < N; ++j) {
                const uint d = lane + j * 32u;
                q_reg[j] = (d < units) ? V(q_row[d]) : V(0.0f);
                sum[j] = V(0.0f);
            }

            const float sink = dsv41_load_scalar(
                sinks + p.sinks_byte_offset, h, p.sinks_is_bf16 != 0u);
            float top = sink;
            float total = 0.0f;
            for (uint i = sg; i < count; i += nsg) {
                device const PackedV* k_row = (device const PackedV*)((i < win_count)
                    ? window_keys + uint64_t(win_first + i) * uint64_t(Dh)
                    : comp_keys + uint64_t(comp_list[i - win_count]) * uint64_t(Dh));
                float dot_part = 0.0f;
                for (uint j = 0u; j < N; ++j) {
                    const uint d = lane + j * 32u;
                    if (d < units) dot_part += dsv41_dot(q_reg[j], V(k_row[d]));
                }
                const float score = simd_sum(dot_part) * p.kq_scale;
                const float new_top = max(top, score);
                const float keep = exp(top - new_top);
                const float weight = exp(score - new_top);
                total = total * keep + weight;
                for (uint j = 0u; j < N; ++j) {
                    const uint d = lane + j * 32u;
                    if (d < units) sum[j] = fma(V(weight), V(k_row[d]), sum[j] * keep);
                }
                top = new_top;
            }

            for (uint j = 0u; j < N; ++j) {
                const uint d = lane + j * 32u;
                if (d < units) acc[sg * units + d] = sum[j];
            }
            if (lane == 0u) part[sg] = float2(top, total);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg != 0u) return;

            top = part[0].x;
            for (uint i = 1u; i < nsg; ++i) top = max(top, part[i].x);
            total = exp(sink - top);
            for (uint j = 0u; j < N; ++j) sum[j] = V(0.0f);
            for (uint i = 0u; i < nsg; ++i) {
                const float weight = exp(part[i].x - top);
                total = fma(weight, part[i].y, total);
                for (uint j = 0u; j < N; ++j) {
                    const uint d = lane + j * 32u;
                    if (d < units) sum[j] = fma(V(weight), acc[i * units + d], sum[j]);
                }
            }
            const float inv_total = 1.0f / total;
            device PackedV* o_row = (device PackedV*)(output + q_base);
            for (uint j = 0u; j < N; ++j) {
                const uint d = lane + j * 32u;
                if (d < units) o_row[d] = PackedV(sum[j] * inv_total);
            }
        }

        // head_dim a multiple of 4, up to 512 (the model's).
        template [[host_name("dsv41_ggml_csa2_attention")]] [[kernel]]
        decltype(dsv41_csa2_attention<float4, packed_float4, 4u>)
        dsv41_csa2_attention<float4, packed_float4, 4u>;
        // Any head_dim up to 2048.
        template [[host_name("dsv41_ggml_csa2_attention_any")]] [[kernel]]
        decltype(dsv41_csa2_attention<float, float, 64u>)
        dsv41_csa2_attention<float, float, 64u>;

        // =====================================================================
        // 11. Grouped Output Projection Layout Transposes ([T,G,D] <-> [G,T,D])
        // =====================================================================

        // 16 bytes
        struct DSV41TransposeParams {
            uint32_t tokens;
            uint32_t groups;
            uint32_t dim;
            uint32_t pad0;
        };

        kernel void dsv41_ggml_transpose_tgd_to_gtd(
            device const float* src [[buffer(0)]],
            device float*       dst [[buffer(1)]],
            constant DSV41TransposeParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint total = p.tokens * p.groups * p.dim;
            if (gid >= total) return;
            const uint d = gid % p.dim;
            const uint rem = gid / p.dim;
            const uint g = rem % p.groups;
            const uint t = rem / p.groups;
            const uint64_t dst_idx = (uint64_t(g) * uint64_t(p.tokens) + uint64_t(t))
                * uint64_t(p.dim) + uint64_t(d);
            dst[dst_idx] = src[gid];
        }

        kernel void dsv41_ggml_transpose_gtd_to_tgd(
            device const float* src [[buffer(0)]],
            device float*       dst [[buffer(1)]],
            constant DSV41TransposeParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint total = p.tokens * p.groups * p.dim;
            if (gid >= total) return;
            const uint d = gid % p.dim;
            const uint rem = gid / p.dim;
            const uint t = rem % p.tokens;
            const uint g = rem / p.tokens;
            const uint64_t dst_idx = (uint64_t(t) * uint64_t(p.groups) + uint64_t(g))
                * uint64_t(p.dim) + uint64_t(d);
            dst[dst_idx] = src[gid];
        }

        // =====================================================================
        // 12. Clamped SwiGLU & Batched Weighted Reduction
        // =====================================================================

        // 24 bytes
        struct DSV41MoEParams {
            uint32_t count;
            uint32_t dst_elem_offset;
            float    limit;
            float    scale;
            uint32_t top_k;
            uint32_t pad1;
        };

        kernel void dsv41_ggml_swiglu_clamp(
            device const float* gate [[buffer(0)]],
            device const float* up   [[buffer(1)]],
            device float*       out  [[buffer(2)]],
            constant DSV41MoEParams& p [[buffer(3)]],
            uint gid [[thread_position_in_grid]]
        ) {
            if (gid >= p.count) return;
            float g = gate[gid];
            float u = up[gid];
            if (p.limit > 0.0f) {
                g = min(g, p.limit);
                u = clamp(u, -p.limit, p.limit);
            }
            out[gid] = dsv41_silu(g) * u;
        }

        // Deterministic k = 0 ..< K weighted accumulation onto dst[dst_elem_offset + d].
        // Uses DSV41MoEParams: count = D, dst_elem_offset = token * D, top_k = K.
        kernel void v41_ggml_weighted_reduce_add(
            device const float* routed_down [[buffer(0)]],
            device const float* weights     [[buffer(1)]],
            device float*       dst         [[buffer(2)]],
            constant DSV41MoEParams& p [[buffer(3)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint D = p.count;
            if (gid >= D) return;
            const uint K = p.top_k;
            const uint64_t dst_idx = uint64_t(p.dst_elem_offset) + uint64_t(gid);
            float acc = dst[dst_idx];
            for (uint k = 0u; k < K; ++k) {
                acc = fma(weights[k], routed_down[uint64_t(k) * uint64_t(D) + uint64_t(gid)], acc);
            }
            dst[dst_idx] = acc;
        }

        // =====================================================================
        // 13. GPU Top-K MoE Router (V4.1 sqrtsoftplus + exp_probs_b.bias noaux_tc)
        // =====================================================================

        // 40 bytes (8-byte aligned)
        struct DSV41RouteTopKParams {
            uint64_t logits_byte_offset;
            uint64_t bias_byte_offset;
            uint32_t expert_count;   // E
            uint32_t top_k;          // K
            uint32_t bias_is_bf16;   // 1 if exp_probs_b.bias is BF16, 0 if F32
            uint32_t normalize_topk; // 1 if normalizedTopK, 0 otherwise
            float    routing_scale;
            uint32_t pad0;
        };

        inline float dsv41_sqrtsoftplus(float x) {
            if (x > 20.0f) return sqrt(x);
            float u = exp(x);
            float w = 1.0f + u;
            float sp = (w == 1.0f) ? u : (log(w) * (u / (w - 1.0f)));
            return sqrt(sp);
        }

        inline float dsv41_route_sanitize(float v) {
            return isnan(v) ? -INFINITY : v;
        }

        inline bool v41_route_beats(float cand_v, uint cand_i, float best_v, uint best_i) {
            if (cand_i == 0xFFFFFFFFu) return false;
            if (best_i == 0xFFFFFFFFu) return true;
            return (cand_v > best_v) || (cand_v == best_v && cand_i < best_i);
        }

        // Grid: (1, 1, 1), TG: (256, 1, 1). Supports arbitrary E (e.g. E = 384).
        kernel void v41_ggml_route_topk(
            device const uchar* logits_buf  [[buffer(0)]],
            device const uchar* bias_buf    [[buffer(1)]],
            device uint32_t*    out_slots   [[buffer(2)]],
            device float*       out_weights [[buffer(3)]],
            constant DSV41RouteTopKParams& p [[buffer(4)]],
            uint tid [[thread_position_in_threadgroup]]
        ) {
            const uint E = p.expert_count;
            const uint K = min(p.top_k, E);
            if (E == 0u || K == 0u) return;

            threadgroup float sg_val[8];
            threadgroup uint  sg_idx[8];
            threadgroup uint  picked_idx;

            device const float* logits = (device const float*)(logits_buf + p.logits_byte_offset);
            device const uchar* bias_base = bias_buf + p.bias_byte_offset;
            const bool bias_bf16 = (p.bias_is_bf16 != 0u);
            const uint lane  = tid & 31u;
            const uint sg_id = tid >> 5;

            if (E <= 256u) {
                bool active = (tid < E);
                float my_score = -INFINITY;
                if (active) {
                    float s = dsv41_sqrtsoftplus(logits[tid]);
                    float b = dsv41_load_scalar(bias_base, tid, bias_bf16);
                    my_score = dsv41_route_sanitize(s + b);
                }

                for (uint k = 0u; k < K; ++k) {
                    float best_v = active ? my_score : -INFINITY;
                    uint  best_i = active ? tid : 0xFFFFFFFFu;

                    for (uint off = 16u; off > 0u; off >>= 1u) {
                        float ov = simd_shuffle_down(best_v, off);
                        uint  oi = simd_shuffle_down(best_i, off);
                        if (v41_route_beats(ov, oi, best_v, best_i)) {
                            best_v = ov;
                            best_i = oi;
                        }
                    }
                    if (lane == 0u) {
                        sg_val[sg_id] = best_v;
                        sg_idx[sg_id] = best_i;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (sg_id == 0u) {
                        float bv = (lane < 8u) ? sg_val[lane] : -INFINITY;
                        uint  bi = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
                        for (uint off = 4u; off > 0u; off >>= 1u) {
                            float ov = simd_shuffle_down(bv, off);
                            uint  oi = simd_shuffle_down(bi, off);
                            if (v41_route_beats(ov, oi, bv, bi)) {
                                bv = ov;
                                bi = oi;
                            }
                        }
                        if (lane == 0u) {
                            out_slots[k] = bi;
                            picked_idx = bi;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == picked_idx) {
                        active = false;
                    }
                }
            } else {
                for (uint k = 0u; k < K; ++k) {
                    float best_v = -INFINITY;
                    uint  best_i = 0xFFFFFFFFu;

                    for (uint e = tid; e < E; e += 256u) {
                        bool already = false;
                        for (uint prev = 0u; prev < k; ++prev) {
                            if (out_slots[prev] == e) {
                                already = true;
                                break;
                            }
                        }
                        if (already) continue;
                        float s = dsv41_sqrtsoftplus(logits[e]);
                        float b = dsv41_load_scalar(bias_base, e, bias_bf16);
                        float sc = dsv41_route_sanitize(s + b);
                        if (v41_route_beats(sc, e, best_v, best_i)) {
                            best_v = sc;
                            best_i = e;
                        }
                    }

                    for (uint off = 16u; off > 0u; off >>= 1u) {
                        float ov = simd_shuffle_down(best_v, off);
                        uint  oi = simd_shuffle_down(best_i, off);
                        if (v41_route_beats(ov, oi, best_v, best_i)) {
                            best_v = ov;
                            best_i = oi;
                        }
                    }
                    if (lane == 0u) {
                        sg_val[sg_id] = best_v;
                        sg_idx[sg_id] = best_i;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (sg_id == 0u) {
                        float bv = (lane < 8u) ? sg_val[lane] : -INFINITY;
                        uint  bi = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
                        for (uint off = 4u; off > 0u; off >>= 1u) {
                            float ov = simd_shuffle_down(bv, off);
                            uint  oi = simd_shuffle_down(bi, off);
                            if (v41_route_beats(ov, oi, bv, bi)) {
                                bv = ov;
                                bi = oi;
                            }
                        }
                        if (lane == 0u) {
                            out_slots[k] = bi;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                }
            }

            // Gather un-biased sqrtsoftplus scores for selected top-K, optionally normalize, scale.
            if (tid == 0u) {
                float denom = 0.0f;
                for (uint k = 0u; k < K; ++k) {
                    uint slot = out_slots[k];
                    float s = dsv41_sqrtsoftplus(logits[slot]);
                    out_weights[k] = s;
                    denom += s;
                }
                if (p.normalize_topk != 0u && K > 1u) {
                    float inv = 1.0f / (denom + 1e-20f);
                    for (uint k = 0u; k < K; ++k) {
                        out_weights[k] = out_weights[k] * inv;
                    }
                }
                for (uint k = 0u; k < K; ++k) {
                    out_weights[k] = out_weights[k] * p.routing_scale;
                }
            }
        }
        """#
}

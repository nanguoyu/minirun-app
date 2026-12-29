import Foundation

/// Self-contained Metal Shading Language source for the zero-MLX native Metal
/// Qwen4 GSQ-RCO (`format_version: 3`, `layout: "gguf"`) forward/decode runtime.
///
/// All 15 quantized GGML matvec/matmul/row-gather operations are dispatched
/// through ``GGMLQuantMetalKernels``. This library provides:
/// - Verbatim `BF16` and `F32` dense linear projections (`M >= 1`, zero BF16
///   dequantization inflation)
/// - Token embedding `BF16`/`F32` row-to-HC stream tiling
/// - Grouped and ungrouped RMSNorm (`F32` / `BF16` weights, folded or offset-one)
/// - Hyper-Connection mixer & combine kernels
/// - PLE signed-sqrt gating and dilated causal depthwise conv1d + residual add
/// - Gated DeltaNet causal depthwise conv1d + SiLU, L2 norm, `ssm_a` gates,
///   register-resident tiled-head (`hk = hv % Hk`) delta-rule recurrence, and
///   sigmoid-gated RMSNorm (`qwen4exp.cpp` parity)
/// - QSA interleaved `[q|gate]` split + RMSNorm + half-split partial RoPE,
///   KV/indexer cache write, group key pooling, indexer scoring, and online-softmax
///   dense & sparse gated SDPA
/// - MoE SwiGLU (`silu(gate) * up`), shared-expert sigmoid gating, and routed
///   expert weighted accumulation
///
/// Zero `MLX` or `MLXBridge` dependency.
enum Qwen4GGMLMetalSource {
    static let source = #"""
        #include <metal_stdlib>
        #include <metal_simdgroup>
        using namespace metal;

        // =====================================================================
        // Shared Scalar & Reduction Helpers
        // =====================================================================

        inline float q4_sigmoid(float x) {
            return 1.0f / (1.0f + exp(-x));
        }

        inline float q4_silu(float x) {
            return x * q4_sigmoid(x);
        }

        inline float q4_softplus(float x) {
            float m = max(x, 0.0f);
            return m + log(1.0f + exp(-fabs(x)));
        }

        inline float q4_load_weight(device const uchar* base, uint64_t idx, bool is_bf16) {
            if (is_bf16) {
                return float(((device const bfloat*)base)[idx]);
            } else {
                return ((device const float*)base)[idx];
            }
        }

        // Reduces `val` across a 256-thread (8-simdgroup) threadgroup using `scratch[8]`.
        inline float q4_tg_sum256(float val, uint tid, threadgroup float* scratch) {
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
            return scratch[0];
        }

        // Reduces `val` across a 128-thread (4-simdgroup) threadgroup using `scratch[4]`.
        // Bit-identical to `q4_tg_sum256` whenever `dim <= 128` (where sg 4..7 sum 0.0f).
        inline float q4_tg_sum128(float val, uint tid, threadgroup float* scratch) {
            uint lane  = tid & 31u;
            uint sg_id = tid >> 5;
            float s = simd_sum(val);
            if (lane == 0u) {
                scratch[sg_id] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                float v = (lane < 4u) ? scratch[lane] : 0.0f;
                float total = simd_sum(v);
                if (lane == 0u) {
                    scratch[0] = total;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return scratch[0];
        }

        // =====================================================================
        // 1. Verbatim BF16 / F32 Dense Linear Projection (M >= 1)
        // =====================================================================

        // 48 bytes
        struct Qwen4DenseLinearParams {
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

        inline float4 q4_bf16x4_to_f32x4(ushort4 raw) {
            return as_type<float4>(uint4(raw) << 16u);
        }

        // Grid: (batch, ceil(rows / 4), 1), TG: (32, 4, 1) (NR0 = 1, NSG = 4).
        // Uses 64-bit/128-bit aligned `ushort4`/`float4` loads + `dot(w4, x4)` when
        // `cols % 4 == 0` (with `packed_*` unaligned fallback and scalar tail fallback).
        kernel void qwen4_ggml_linear_dense(
            device const uchar* weights [[buffer(0)]],
            device const uchar* input   [[buffer(1)]],
            device uchar*       output  [[buffer(2)]],
            constant Qwen4DenseLinearParams& p [[buffer(3)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint3 tpitg [[thread_position_in_threadgroup]]
        ) {
            const uint m   = tgpig.x;
            const uint row = tgpig.y * 4u + tpitg.y;
            if (row >= p.rows || m >= p.batch) return;

            const uint lane = tpitg.x;
            const bool accum   = (p.flags & 1u) != 0u;
            const bool is_bf16 = (p.flags & 2u) != 0u;

            device const float* x = (device const float*)(input + p.input_byte_offset)
                + uint64_t(m) * uint64_t(p.cols);
            device const uchar* w_base = weights + p.weight_byte_offset;
            const uint64_t w_row_off = uint64_t(row) * uint64_t(p.cols);

            float acc = 0.0f;
            if ((p.cols & 3u) == 0u) {
                const uint cols4 = p.cols >> 2;
                const bool x_aligned = (p.input_byte_offset & 15ull) == 0ull;
                const bool w_aligned = is_bf16
                    ? ((p.weight_byte_offset & 7ull) == 0ull)
                    : ((p.weight_byte_offset & 15ull) == 0ull);
                if (x_aligned && w_aligned) {
                    device const float4* x4p = (device const float4*)x;
                    if (is_bf16) {
                        device const ushort4* w4p =
                            (device const ushort4*)(((device const uint16_t*)w_base) + w_row_off);
                        for (uint k4 = lane; k4 < cols4; k4 += 32u) {
                            const float4 w4 = q4_bf16x4_to_f32x4(w4p[k4]);
                            acc += dot(w4, x4p[k4]);
                        }
                    } else {
                        device const float4* w4p =
                            (device const float4*)(((device const float*)w_base) + w_row_off);
                        for (uint k4 = lane; k4 < cols4; k4 += 32u) {
                            acc += dot(w4p[k4], x4p[k4]);
                        }
                    }
                } else {
                    device const packed_float4* x4p = (device const packed_float4*)x;
                    if (is_bf16) {
                        device const packed_ushort4* w4p =
                            (device const packed_ushort4*)(((device const uint16_t*)w_base) + w_row_off);
                        for (uint k4 = lane; k4 < cols4; k4 += 32u) {
                            const float4 w4 = q4_bf16x4_to_f32x4(ushort4(w4p[k4]));
                            acc += dot(w4, float4(x4p[k4]));
                        }
                    } else {
                        device const packed_float4* w4p =
                            (device const packed_float4*)(((device const float*)w_base) + w_row_off);
                        for (uint k4 = lane; k4 < cols4; k4 += 32u) {
                            acc += dot(float4(w4p[k4]), float4(x4p[k4]));
                        }
                    }
                }
            } else if (is_bf16) {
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

        // Multi-row vectorized dense linear (M in 2..5, `cols % 4 == 0`), loading each
        // weight vector once and reusing across all M rows with identical `dot(w4, x4)` order
        // to `qwen4_ggml_linear_dense` (`M == 1`), guaranteeing 0 bit diffs between verify
        // and sequential decode with low register pressure (`M` scalar accumulators).
        // Grid: (1, ceil(rows / 4), 1), TG: (32, 4, 1).
        template <uint M>
        inline void qwen4_ggml_linear_dense_mr_impl(
            device const uchar* weights,
            device const uchar* input,
            device uchar*       output,
            constant Qwen4DenseLinearParams& p,
            uint3 tgpig,
            uint3 tpitg
        ) {
            const uint row = tgpig.y * 4u + tpitg.y;
            if (row >= p.rows) return;

            const uint lane = tpitg.x;
            const bool accum   = (p.flags & 1u) != 0u;
            const bool is_bf16 = (p.flags & 2u) != 0u;
            const uint cols4   = p.cols >> 2;
            const bool x_aligned = (p.input_byte_offset & 15ull) == 0ull;
            const bool w_aligned = is_bf16
                ? ((p.weight_byte_offset & 7ull) == 0ull)
                : ((p.weight_byte_offset & 15ull) == 0ull);

            device const uchar* x_raw = input + p.input_byte_offset;
            device const uchar* w_base = weights + p.weight_byte_offset;
            const uint64_t w_row_off = uint64_t(row) * uint64_t(p.cols);
            const uint64_t x_stride4 = uint64_t(cols4);

            float acc[M];
            #pragma unroll
            for (uint m = 0u; m < M; ++m) {
                acc[m] = 0.0f;
            }

            if (x_aligned && w_aligned) {
                device const float4* x4p = (device const float4*)x_raw;
                if (is_bf16) {
                    device const ushort4* w4p =
                        (device const ushort4*)(((device const uint16_t*)w_base) + w_row_off);
                    for (uint k4 = lane; k4 < cols4; k4 += 32u) {
                        const float4 w4 = q4_bf16x4_to_f32x4(w4p[k4]);
                        #pragma unroll
                        for (uint m = 0u; m < M; ++m) {
                            acc[m] += dot(w4, x4p[uint64_t(m) * x_stride4 + uint64_t(k4)]);
                        }
                    }
                } else {
                    device const float4* w4p =
                        (device const float4*)(((device const float*)w_base) + w_row_off);
                    for (uint k4 = lane; k4 < cols4; k4 += 32u) {
                        const float4 w4 = w4p[k4];
                        #pragma unroll
                        for (uint m = 0u; m < M; ++m) {
                            acc[m] += dot(w4, x4p[uint64_t(m) * x_stride4 + uint64_t(k4)]);
                        }
                    }
                }
            } else {
                device const packed_float4* x4p = (device const packed_float4*)x_raw;
                if (is_bf16) {
                    device const packed_ushort4* w4p =
                        (device const packed_ushort4*)(((device const uint16_t*)w_base) + w_row_off);
                    for (uint k4 = lane; k4 < cols4; k4 += 32u) {
                        const float4 w4 = q4_bf16x4_to_f32x4(ushort4(w4p[k4]));
                        #pragma unroll
                        for (uint m = 0u; m < M; ++m) {
                            acc[m] += dot(w4, float4(x4p[uint64_t(m) * x_stride4 + uint64_t(k4)]));
                        }
                    }
                } else {
                    device const packed_float4* w4p =
                        (device const packed_float4*)(((device const float*)w_base) + w_row_off);
                    for (uint k4 = lane; k4 < cols4; k4 += 32u) {
                        const float4 w4 = float4(w4p[k4]);
                        #pragma unroll
                        for (uint m = 0u; m < M; ++m) {
                            acc[m] += dot(w4, float4(x4p[uint64_t(m) * x_stride4 + uint64_t(k4)]));
                        }
                    }
                }
            }

            device float* y = (device float*)(output + p.output_byte_offset);
            #pragma unroll
            for (uint m = 0u; m < M; ++m) {
                const float sum = simd_sum(acc[m]);
                if (lane == 0u) {
                    const uint64_t idx = uint64_t(m) * uint64_t(p.rows) + uint64_t(row);
                    y[idx] = accum ? (y[idx] + sum) : sum;
                }
            }
        }

        kernel void qwen4_ggml_linear_dense_m2(
            device const uchar* weights [[buffer(0)]],
            device const uchar* input   [[buffer(1)]],
            device uchar*       output  [[buffer(2)]],
            constant Qwen4DenseLinearParams& p [[buffer(3)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint3 tpitg [[thread_position_in_threadgroup]]
        ) {
            qwen4_ggml_linear_dense_mr_impl<2u>(weights, input, output, p, tgpig, tpitg);
        }

        kernel void qwen4_ggml_linear_dense_m3(
            device const uchar* weights [[buffer(0)]],
            device const uchar* input   [[buffer(1)]],
            device uchar*       output  [[buffer(2)]],
            constant Qwen4DenseLinearParams& p [[buffer(3)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint3 tpitg [[thread_position_in_threadgroup]]
        ) {
            qwen4_ggml_linear_dense_mr_impl<3u>(weights, input, output, p, tgpig, tpitg);
        }

        kernel void qwen4_ggml_linear_dense_m4(
            device const uchar* weights [[buffer(0)]],
            device const uchar* input   [[buffer(1)]],
            device uchar*       output  [[buffer(2)]],
            constant Qwen4DenseLinearParams& p [[buffer(3)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint3 tpitg [[thread_position_in_threadgroup]]
        ) {
            qwen4_ggml_linear_dense_mr_impl<4u>(weights, input, output, p, tgpig, tpitg);
        }

        kernel void qwen4_ggml_linear_dense_m5(
            device const uchar* weights [[buffer(0)]],
            device const uchar* input   [[buffer(1)]],
            device uchar*       output  [[buffer(2)]],
            constant Qwen4DenseLinearParams& p [[buffer(3)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint3 tpitg [[thread_position_in_threadgroup]]
        ) {
            qwen4_ggml_linear_dense_mr_impl<5u>(weights, input, output, p, tgpig, tpitg);
        }

        // 72 bytes (8-byte aligned)
        struct Qwen4IndexedDenseParams {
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
        kernel void qwen4_ggml_linear_dense_indexed(
            device const uchar*    weights      [[buffer(0)]],
            device const uchar*    input        [[buffer(1)]],
            device uchar*          output       [[buffer(2)]],
            constant Qwen4IndexedDenseParams& p [[buffer(3)]],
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

            device const float* x = (device const float*)(input + p.input_base_offset + uint64_t(k) * p.input_expert_stride_bytes);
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
                device float* y = (device float*)(output + p.output_base_offset + uint64_t(k) * p.output_expert_stride_bytes);
                y[row] = accum ? (y[row] + sum) : sum;
            }
        }

        // =====================================================================
        // 2. Embedding Rows -> Hyper-Connection Streams H[T, S * D]
        // =====================================================================

        // 32 bytes
        struct Qwen4EmbedToHCParams {
            uint64_t src_byte_offset;
            uint32_t tokens;
            uint32_t hidden;
            uint32_t streams;
            uint32_t is_bf16;
            uint32_t pad0;
            uint32_t pad1;
        };

        kernel void qwen4_ggml_embed_to_hc(
            device const uchar* src [[buffer(0)]],
            device float*       dst [[buffer(1)]],
            constant Qwen4EmbedToHCParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint total = p.tokens * p.streams * p.hidden;
            if (gid >= total) return;
            const uint d = gid % p.hidden;
            const uint rem = gid / p.hidden;
            const uint t = rem / p.streams;
            const uint64_t src_idx = uint64_t(t) * uint64_t(p.hidden) + uint64_t(d);
            dst[gid] = q4_load_weight(src + p.src_byte_offset, src_idx, p.is_bf16 != 0u);
        }

        // =====================================================================
        // 3. Grouped / Ungrouped RMSNorm
        // =====================================================================

        // 40 bytes
        struct Qwen4RMSNormParams {
            uint64_t weight_byte_offset;
            uint32_t num_rows;      // tokens * num_groups
            uint32_t num_groups;    // S for grouped, 1 for ungrouped
            uint32_t group_size;    // D or head_dim
            uint32_t weight_is_bf16;
            uint32_t shared_weight; // 1 -> weight[d], 0 -> weight[(row % num_groups) * group_size + d]
            float    eps;
            float    weight_offset; // 0.0f for folded, 1.0f for offset_one
            uint32_t pad0;
        };

        // Grid: (num_rows, 1, 1), TG: (256, 1, 1)
        kernel void qwen4_ggml_rms_norm(
            device const float* input   [[buffer(0)]],
            device const uchar* weight  [[buffer(1)]],
            device float*       output  [[buffer(2)]],
            constant Qwen4RMSNormParams& p [[buffer(3)]],
            uint tgpig [[threadgroup_position_in_grid]],
            uint tid   [[thread_position_in_threadgroup]]
        ) {
            if (tgpig >= p.num_rows) return;
            threadgroup float scratch[8];

            const uint64_t row_off = uint64_t(tgpig) * uint64_t(p.group_size);
            device const float* x = input + row_off;
            device float*       y = output + row_off;

            float sq = 0.0f;
            for (uint d = tid; d < p.group_size; d += 256u) {
                float v = x[d];
                sq = fma(v, v, sq);
            }
            float total_sq = q4_tg_sum256(sq, tid, scratch);
            float inv_rms = rsqrt(total_sq / float(p.group_size) + p.eps);

            const uint group_id = (p.shared_weight != 0u) ? 0u : (tgpig % p.num_groups);
            const uint64_t w_off = uint64_t(group_id) * uint64_t(p.group_size);
            device const uchar* w_base = weight + p.weight_byte_offset;
            const bool is_bf16 = p.weight_is_bf16 != 0u;

            for (uint d = tid; d < p.group_size; d += 256u) {
                float w = q4_load_weight(w_base, w_off + d, is_bf16) + p.weight_offset;
                y[d] = x[d] * inv_rms * w;
            }
        }

        // =====================================================================
        // 4. Hyper-Connection Mixer & Combine Kernels
        // =====================================================================

        // 32 bytes
        struct Qwen4HCParams {
            uint32_t tokens;
            uint32_t hidden;
            uint32_t streams;
            uint32_t low_rank;
            uint32_t in_stride;
            uint32_t col_offset;
            uint32_t pad0;
            uint32_t pad1;
        };

        kernel void qwen4_ggml_hc_scale_silu(
            device const float* src [[buffer(0)]],
            device float*       dst [[buffer(1)]],
            constant Qwen4HCParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint total = p.tokens * p.low_rank;
            if (gid >= total) return;
            const uint t = gid / p.low_rank;
            const uint j = gid % p.low_rank;
            float v = src[uint64_t(t) * uint64_t(p.in_stride) + uint64_t(p.col_offset + j)];
            dst[gid] = q4_silu(v / float(p.streams));
        }

        kernel void qwen4_ggml_hc_extract_inject(
            device const float* src [[buffer(0)]],
            device float*       dst [[buffer(1)]],
            constant Qwen4HCParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint total = p.tokens * p.streams;
            if (gid >= total) return;
            const uint t = gid / p.streams;
            const uint s = gid % p.streams;
            float v = src[uint64_t(t) * uint64_t(p.in_stride) + uint64_t(p.col_offset + s)];
            dst[gid] = 2.0f * q4_sigmoid(v / float(p.streams));
        }

        // Fused `hc_scale_silu` + `hc_extract_inject` for merged `downInject` (`in_stride = L + S`).
        // Exact same reads, ops, and writes as the two separate kernels (0 bit diffs).
        kernel void qwen4_ggml_hc_scale_silu_inject(
            device const float* src      [[buffer(0)]],
            device float*       dst_silu [[buffer(1)]],
            device float*       dst_inj  [[buffer(2)]],
            constant Qwen4HCParams& p [[buffer(3)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint stride = p.low_rank + p.streams;
            const uint total  = p.tokens * stride;
            if (gid >= total) return;
            const uint t = gid / stride;
            const uint j = gid % stride;
            const float v = src[uint64_t(t) * uint64_t(p.in_stride) + uint64_t(p.col_offset + j)];
            if (j < p.low_rank) {
                dst_silu[uint64_t(t) * uint64_t(p.low_rank) + uint64_t(j)] = q4_silu(v / float(p.streams));
            } else {
                const uint s = j - p.low_rank;
                dst_inj[uint64_t(t) * uint64_t(p.streams) + uint64_t(s)] = 2.0f * q4_sigmoid(v / float(p.streams));
            }
        }

        kernel void qwen4_ggml_hc_mix_mean(
            device const float* normed [[buffer(0)]],
            device const float* gate   [[buffer(1)]],
            device float*       mixed  [[buffer(2)]],
            constant Qwen4HCParams& p [[buffer(3)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint total = p.tokens * p.hidden;
            if (gid >= total) return;
            const uint t = gid / p.hidden;
            const uint d = gid % p.hidden;
            const uint64_t base = uint64_t(t) * uint64_t(p.streams * p.hidden);
            float sum = 0.0f;
            for (uint s = 0u; s < p.streams; ++s) {
                uint64_t idx = base + uint64_t(s) * uint64_t(p.hidden) + uint64_t(d);
                sum += q4_sigmoid(gate[idx]) * normed[idx];
            }
            mixed[gid] = sum / float(p.streams);
        }

        kernel void qwen4_ggml_hc_combine(
            device float*       hidden [[buffer(0)]],
            device const float* branch [[buffer(1)]],
            device const float* inject [[buffer(2)]],
            constant Qwen4HCParams& p [[buffer(3)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint total = p.tokens * p.streams * p.hidden;
            if (gid >= total) return;
            const uint d = gid % p.hidden;
            const uint rem = gid / p.hidden;
            const uint s = rem % p.streams;
            const uint t = rem / p.streams;
            float inj = inject[uint64_t(t) * uint64_t(p.streams) + uint64_t(s)];
            float br  = branch[uint64_t(t) * uint64_t(p.hidden) + uint64_t(d)];
            hidden[gid] += inj * br;
        }

        // =====================================================================
        // 5. PLE Kernels
        // =====================================================================

        // 40 bytes
        struct Qwen4PLEParams {
            uint64_t weight_byte_offset;
            uint32_t tokens;
            uint32_t hidden;
            uint32_t streams;
            uint32_t conv_kernel;
            uint32_t dilation;
            uint32_t weight_is_bf16;
            float    scale;
            uint32_t count;
        };

        kernel void qwen4_ggml_scale_inplace(
            device float* data [[buffer(0)]],
            constant Qwen4PLEParams& p [[buffer(1)]],
            uint gid [[thread_position_in_grid]]
        ) {
            if (gid >= p.count) return;
            data[gid] *= p.scale;
        }

        // Grid: (tokens * streams, 1, 1), TG: (256, 1, 1)
        kernel void qwen4_ggml_ple_gate_value(
            device const float* key   [[buffer(0)]],
            device const float* query [[buffer(1)]],
            device const float* value [[buffer(2)]],
            device float*       gv    [[buffer(3)]],
            constant Qwen4PLEParams& p [[buffer(4)]],
            uint tgpig [[threadgroup_position_in_grid]],
            uint tid   [[thread_position_in_threadgroup]]
        ) {
            const uint total_groups = p.tokens * p.streams;
            if (tgpig >= total_groups) return;
            threadgroup float scratch[8];

            const uint t = tgpig / p.streams;
            const uint64_t kq_off = uint64_t(tgpig) * uint64_t(p.hidden);
            const uint64_t v_off  = uint64_t(t) * uint64_t(p.hidden);

            float dot = 0.0f;
            for (uint d = tid; d < p.hidden; d += 256u) {
                dot = fma(key[kq_off + d], query[kq_off + d], dot);
            }
            float total_dot = q4_tg_sum256(dot, tid, scratch) * rsqrt(float(p.hidden));
            float sgn = (total_dot > 0.0f) ? 1.0f : ((total_dot < 0.0f) ? -1.0f : 0.0f);
            float g = sgn * sqrt(max(fabs(total_dot), 1e-6f));
            float sig = q4_sigmoid(g);

            for (uint d = tid; d < p.hidden; d += 256u) {
                gv[kq_off + d] = sig * value[v_off + d];
            }
        }

        // 1 thread per channel ch in 0 ..< streams * hidden.
        // Double-buffered conv_state_in -> conv_state_out so arbitrary T is race-free.
        kernel void qwen4_ggml_ple_dilated_conv_add(
            device float*       hidden         [[buffer(0)]],
            device const float* gv             [[buffer(1)]],
            device const float* conv_in        [[buffer(2)]],
            device const float* conv_state_in  [[buffer(3)]],
            device float*       conv_state_out [[buffer(4)]],
            device const uchar* conv_weight    [[buffer(5)]],
            constant Qwen4PLEParams& p [[buffer(6)]],
            uint ch [[thread_position_in_grid]]
        ) {
            const uint channels = p.streams * p.hidden;
            if (ch >= channels) return;

            const uint K = p.conv_kernel;
            const uint dil = p.dilation;
            const uint hist = (K - 1u) * dil;
            const uint T = p.tokens;
            const bool is_bf16 = p.weight_is_bf16 != 0u;
            device const uchar* w_base = conv_weight + p.weight_byte_offset;
            const uint64_t w_ch_off = uint64_t(ch) * uint64_t(K);

            for (uint t = 0u; t < T; ++t) {
                float sum = 0.0f;
                for (uint k = 0u; k < K; ++k) {
                    uint pos = t + k * dil;
                    float x_val = (pos < hist)
                        ? conv_state_in[uint64_t(pos) * uint64_t(channels) + uint64_t(ch)]
                        : conv_in[uint64_t(pos - hist) * uint64_t(channels) + uint64_t(ch)];
                    float w_val = q4_load_weight(w_base, w_ch_off + k, is_bf16);
                    sum = fma(w_val, x_val, sum);
                }
                uint64_t idx = uint64_t(t) * uint64_t(channels) + uint64_t(ch);
                hidden[idx] += gv[idx] + q4_silu(sum);
            }

            // Write updated trailing `hist` rows to conv_state_out.
            for (uint h = 0u; h < hist; ++h) {
                uint pos = T + h;
                float val = (pos < hist)
                    ? conv_state_in[uint64_t(pos) * uint64_t(channels) + uint64_t(ch)]
                    : conv_in[uint64_t(pos - hist) * uint64_t(channels) + uint64_t(ch)];
                conv_state_out[uint64_t(h) * uint64_t(channels) + uint64_t(ch)] = val;
            }
        }

        // =====================================================================
        // 6. Gated DeltaNet Kernels (GGUF Tiled V-Heads, Sigmoid Output Gate)
        // =====================================================================

        // 56 bytes
        struct Qwen4GDNParams {
            uint64_t weight_byte_offset;
            uint64_t extra_byte_offset;
            uint32_t tokens;
            uint32_t key_heads;    // Hk
            uint32_t val_heads;    // Hv
            uint32_t key_dim;      // Dk
            uint32_t val_dim;      // Dv
            uint32_t conv_kernel;  // K
            uint32_t in_stride;    // stride of qkv_gate or beta_alpha
            uint32_t z_offset;     // col offset of z or alpha
            uint32_t weight_flags; // bit 0: primary bf16, bit 1: extra bf16
            float    eps;
        };

        // 1 thread per channel ch in 0 ..< conv_channels (2*Hk*Dk + Hv*Dv).
        // When `(p.weight_flags & 2u) != 0u`, fuses rollback `saved_qkv` capture directly
        // from the already-loaded `qkv_in` values (eliminating a separate strided copy).
        kernel void qwen4_ggml_gdn_conv_silu(
            device const float* qkv_in         [[buffer(0)]],
            device const float* conv_state_in  [[buffer(1)]],
            device float*       conv_state_out [[buffer(2)]],
            device const uchar* conv_weight    [[buffer(3)]],
            device float*       conv_out       [[buffer(4)]],
            constant Qwen4GDNParams& p [[buffer(5)]],
            device float*       saved_qkv      [[buffer(6)]],
            uint ch [[thread_position_in_grid]]
        ) {
            const uint channels = 2u * p.key_heads * p.key_dim + p.val_heads * p.val_dim;
            if (ch >= channels) return;

            const uint K = p.conv_kernel;
            const uint hist = K - 1u;
            const uint T = p.tokens;
            const bool is_bf16 = (p.weight_flags & 1u) != 0u;
            const bool save_qkv = (p.weight_flags & 2u) != 0u;
            device const uchar* w_base = conv_weight + p.weight_byte_offset;
            const uint64_t w_ch_off = uint64_t(ch) * uint64_t(K);

            for (uint t = 0u; t < T; ++t) {
                float sum = 0.0f;
                for (uint k = 0u; k < K; ++k) {
                    uint pos = t + k;
                    float x_val = (pos < hist)
                        ? conv_state_in[uint64_t(pos) * uint64_t(channels) + uint64_t(ch)]
                        : qkv_in[uint64_t(pos - hist) * uint64_t(p.in_stride) + uint64_t(ch)];
                    if (save_qkv && k == hist) {
                        saved_qkv[uint64_t(t) * uint64_t(channels) + uint64_t(ch)] = x_val;
                    }
                    float w_val = q4_load_weight(w_base, w_ch_off + k, is_bf16);
                    sum = fma(w_val, x_val, sum);
                }
                conv_out[uint64_t(t) * uint64_t(channels) + uint64_t(ch)] = q4_silu(sum);
            }

            for (uint h = 0u; h < hist; ++h) {
                uint pos = T + h;
                float val = (pos < hist)
                    ? conv_state_in[uint64_t(pos) * uint64_t(channels) + uint64_t(ch)]
                    : qkv_in[uint64_t(pos - hist) * uint64_t(p.in_stride) + uint64_t(ch)];
                conv_state_out[uint64_t(h) * uint64_t(channels) + uint64_t(ch)] = val;
            }
        }

        // Grid: (tokens * key_heads, 1, 1), TG: (256, 1, 1)
        kernel void qwen4_ggml_gdn_l2norm_qk(
            device const float* conv_out [[buffer(0)]],
            device float*       q_norm   [[buffer(1)]],
            device float*       k_norm   [[buffer(2)]],
            constant Qwen4GDNParams& p [[buffer(3)]],
            uint tgpig [[threadgroup_position_in_grid]],
            uint tid   [[thread_position_in_threadgroup]]
        ) {
            const uint total_heads = p.tokens * p.key_heads;
            if (tgpig >= total_heads) return;
            threadgroup float scratch_q[8];
            threadgroup float scratch_k[8];

            const uint t  = tgpig / p.key_heads;
            const uint hk = tgpig % p.key_heads;
            const uint key_total = p.key_heads * p.key_dim;
            const uint channels  = 2u * key_total + p.val_heads * p.val_dim;

            const uint64_t q_src = uint64_t(t) * uint64_t(channels) + uint64_t(hk * p.key_dim);
            const uint64_t k_src = q_src + uint64_t(key_total);
            const uint64_t dst   = uint64_t(tgpig) * uint64_t(p.key_dim);

            float q_sq = 0.0f;
            for (uint d = tid; d < p.key_dim; d += 256u) {
                float v = conv_out[q_src + d];
                q_sq = fma(v, v, q_sq);
            }
            float q_inv = rsqrt(q4_tg_sum256(q_sq, tid, scratch_q) + p.eps) * rsqrt(float(p.key_dim));
            for (uint d = tid; d < p.key_dim; d += 256u) {
                q_norm[dst + d] = conv_out[q_src + d] * q_inv;
            }

            float k_sq = 0.0f;
            for (uint d = tid; d < p.key_dim; d += 256u) {
                float v = conv_out[k_src + d];
                k_sq = fma(v, v, k_sq);
            }
            float k_inv = rsqrt(q4_tg_sum256(k_sq, tid, scratch_k) + p.eps);
            for (uint d = tid; d < p.key_dim; d += 256u) {
                k_norm[dst + d] = conv_out[k_src + d] * k_inv;
            }
        }

        // 128-thread zero-idle-thread fast path for `Dk <= 128` (literal 0 bit diffs vs 256-thread).
        // Grid: (tokens * key_heads, 1, 1), TG: (128, 1, 1)
        kernel void qwen4_ggml_gdn_l2norm_qk_128(
            device const float* conv_out [[buffer(0)]],
            device float*       q_norm   [[buffer(1)]],
            device float*       k_norm   [[buffer(2)]],
            constant Qwen4GDNParams& p [[buffer(3)]],
            uint tgpig [[threadgroup_position_in_grid]],
            uint tid   [[thread_position_in_threadgroup]]
        ) {
            const uint total_heads = p.tokens * p.key_heads;
            if (tgpig >= total_heads) return;
            threadgroup float scratch_q[4];
            threadgroup float scratch_k[4];

            const uint t  = tgpig / p.key_heads;
            const uint hk = tgpig % p.key_heads;
            const uint Dk = p.key_dim;
            const uint key_total = p.key_heads * Dk;
            const uint channels  = 2u * key_total + p.val_heads * p.val_dim;

            const uint64_t q_src = uint64_t(t) * uint64_t(channels) + uint64_t(hk * Dk);
            const uint64_t k_src = q_src + uint64_t(key_total);
            const uint64_t dst   = uint64_t(tgpig) * uint64_t(Dk);

            const bool active = (tid < Dk);
            const float qv = active ? conv_out[q_src + tid] : 0.0f;
            const float q_sq = active ? fma(qv, qv, 0.0f) : 0.0f;
            const float q_inv = rsqrt(q4_tg_sum128(q_sq, tid, scratch_q) + p.eps) * rsqrt(float(Dk));
            if (active) {
                q_norm[dst + tid] = qv * q_inv;
            }

            const float kv = active ? conv_out[k_src + tid] : 0.0f;
            const float k_sq = active ? fma(kv, kv, 0.0f) : 0.0f;
            const float k_inv = rsqrt(q4_tg_sum128(k_sq, tid, scratch_k) + p.eps);
            if (active) {
                k_norm[dst + tid] = kv * k_inv;
            }
        }

        // 1 thread per (t, hv). Supports merged beta_alpha (beta_buf == alpha_buf, z_offset == Hv)
        // or separate beta_buf / alpha_buf (z_offset == 0).
        // When `(p.weight_flags & 4u) != 0u`, fuses rollback `saved_beta`/`saved_decay` writes.
        kernel void qwen4_ggml_gdn_gates(
            device const float* beta_buf    [[buffer(0)]],
            device const float* alpha_buf   [[buffer(1)]],
            device const uchar* ssm_a       [[buffer(2)]],
            device const uchar* dt_bias     [[buffer(3)]],
            device float*       beta_out    [[buffer(4)]],
            device float*       decay_out   [[buffer(5)]],
            constant Qwen4GDNParams& p [[buffer(6)]],
            device float*       saved_beta  [[buffer(7)]],
            device float*       saved_decay [[buffer(8)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint total = p.tokens * p.val_heads;
            if (gid >= total) return;
            const uint t  = gid / p.val_heads;
            const uint hv = gid % p.val_heads;

            const bool a_bf16  = (p.weight_flags & 1u) != 0u;
            const bool dt_bf16 = (p.weight_flags & 2u) != 0u;
            const bool save_gates = (p.weight_flags & 4u) != 0u;

            float b_raw = beta_buf[uint64_t(t) * uint64_t(p.in_stride) + uint64_t(hv)];
            float a_raw = alpha_buf[uint64_t(t) * uint64_t(p.in_stride) + uint64_t(p.z_offset + hv)];
            float a_val = q4_load_weight(ssm_a + p.weight_byte_offset, hv, a_bf16);
            float dt    = q4_load_weight(dt_bias + p.extra_byte_offset, hv, dt_bf16);

            const float b_out = q4_sigmoid(b_raw);
            const float d_out = exp(a_val * q4_softplus(a_raw + dt));
            beta_out[gid]  = b_out;
            decay_out[gid] = d_out;
            if (save_gates) {
                saved_beta[gid]  = b_out;
                saved_decay[gid] = d_out;
            }
        }

        // Register-resident delta-rule recurrence over t = 0 ..< T.
        // State layout: [Hv, Dv, Dk] float32 (row (hv, dv) contiguous along dk).
        // Uses GGUF tiled V-head mapping: hk = hv % Hk (qwen4exp.cpp / ops.cpp:11417).
        // Grid: (ceil(Dv / 4), Hv, 1), TG: (32, 4, 1). Supports Dk <= 256.
        kernel void qwen4_ggml_gdn_recurrence(
            device const float* q_norm   [[buffer(0)]],
            device const float* k_norm   [[buffer(1)]],
            device const float* conv_out [[buffer(2)]],
            device const float* beta     [[buffer(3)]],
            device const float* decay    [[buffer(4)]],
            device float*       state    [[buffer(5)]],
            device float*       core_out [[buffer(6)]],
            constant Qwen4GDNParams& p [[buffer(7)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint3 tpitg [[thread_position_in_threadgroup]]
        ) {
            const uint dv = tgpig.x * 4u + tpitg.y;
            const uint hv = tgpig.y;
            if (dv >= p.val_dim || hv >= p.val_heads) return;

            const uint lane = tpitg.x;
            const uint hk = hv % p.key_heads;
            const uint Dk = p.key_dim;
            const uint Dv = p.val_dim;
            const uint Hk = p.key_heads;
            const uint Hv = p.val_heads;
            const uint key_total = Hk * Dk;
            const uint conv_channels = 2u * key_total + Hv * Dv;
            const uint iters = (Dk + 31u) / 32u;

            device float* s_row = state + (uint64_t(hv) * uint64_t(Dv) + uint64_t(dv)) * uint64_t(Dk);
            float s_reg[8];
            for (uint j = 0u; j < iters; ++j) {
                uint dk = lane + j * 32u;
                s_reg[j] = (dk < Dk) ? s_row[dk] : 0.0f;
            }

            for (uint t = 0u; t < p.tokens; ++t) {
                const float d_val = decay[uint64_t(t) * uint64_t(Hv) + uint64_t(hv)];
                const float b_val = beta[uint64_t(t) * uint64_t(Hv) + uint64_t(hv)];
                const float v_val = conv_out[
                    uint64_t(t) * uint64_t(conv_channels)
                    + uint64_t(2u * key_total + hv * Dv + dv)];

                device const float* q_t = q_norm + (uint64_t(t) * uint64_t(Hk) + uint64_t(hk)) * uint64_t(Dk);
                device const float* k_t = k_norm + (uint64_t(t) * uint64_t(Hk) + uint64_t(hk)) * uint64_t(Dk);

                float partial_mem = 0.0f;
                for (uint j = 0u; j < iters; ++j) {
                    uint dk = lane + j * 32u;
                    if (dk < Dk) {
                        s_reg[j] *= d_val;
                        partial_mem = fma(s_reg[j], k_t[dk], partial_mem);
                    }
                }
                float mem = simd_sum(partial_mem);
                float delta = (v_val - mem) * b_val;

                float partial_o = 0.0f;
                for (uint j = 0u; j < iters; ++j) {
                    uint dk = lane + j * 32u;
                    if (dk < Dk) {
                        s_reg[j] = fma(k_t[dk], delta, s_reg[j]);
                        partial_o = fma(s_reg[j], q_t[dk], partial_o);
                    }
                }
                float o_val = simd_sum(partial_o);
                if (lane == 0u) {
                    core_out[(uint64_t(t) * uint64_t(Hv) + uint64_t(hv)) * uint64_t(Dv) + uint64_t(dv)] = o_val;
                }
            }

            for (uint j = 0u; j < iters; ++j) {
                uint dk = lane + j * 32u;
                if (dk < Dk) {
                    s_row[dk] = s_reg[j];
                }
            }
        }

        // Dedicated register-only delta-rule recurrence for `Dk == 128` (zero stack spill!).
        // Holds the 4 state elements per lane in scalar registers `s0, s1, s2, s3` (no `s_reg[]`
        // stack frame), executing the exact same FMA order as `qwen4_ggml_gdn_recurrence`
        // (literal 0 bit diffs). Grid: (ceil(Dv / 4), Hv, 1), TG: (32, 4, 1).
        kernel void qwen4_ggml_gdn_recurrence_dk128(
            device const float* q_norm   [[buffer(0)]],
            device const float* k_norm   [[buffer(1)]],
            device const float* conv_out [[buffer(2)]],
            device const float* beta     [[buffer(3)]],
            device const float* decay    [[buffer(4)]],
            device float*       state    [[buffer(5)]],
            device float*       core_out [[buffer(6)]],
            constant Qwen4GDNParams& p [[buffer(7)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint3 tpitg [[thread_position_in_threadgroup]]
        ) {
            const uint dv = tgpig.x * 4u + tpitg.y;
            const uint hv = tgpig.y;
            if (dv >= p.val_dim || hv >= p.val_heads) return;

            const uint lane = tpitg.x;
            const uint Hk = p.key_heads;
            const uint Hv = p.val_heads;
            const uint Dv = p.val_dim;
            const uint hk = hv % Hk;
            const uint key_total = Hk * 128u;
            const uint conv_channels = 2u * key_total + Hv * Dv;

            device float* s_row = state + (uint64_t(hv) * uint64_t(Dv) + uint64_t(dv)) * 128ull;
            float s0 = s_row[lane +  0u];
            float s1 = s_row[lane + 32u];
            float s2 = s_row[lane + 64u];
            float s3 = s_row[lane + 96u];

            for (uint t = 0u; t < p.tokens; ++t) {
                const float d_val = decay[uint64_t(t) * uint64_t(Hv) + uint64_t(hv)];
                const float b_val = beta[uint64_t(t) * uint64_t(Hv) + uint64_t(hv)];
                const float v_val = conv_out[
                    uint64_t(t) * uint64_t(conv_channels)
                    + uint64_t(2u * key_total + hv * Dv + dv)];

                device const float* q_t = q_norm + (uint64_t(t) * uint64_t(Hk) + uint64_t(hk)) * 128ull;
                device const float* k_t = k_norm + (uint64_t(t) * uint64_t(Hk) + uint64_t(hk)) * 128ull;

                const float k0 = k_t[lane +  0u];
                const float k1 = k_t[lane + 32u];
                const float k2 = k_t[lane + 64u];
                const float k3 = k_t[lane + 96u];

                s0 *= d_val;
                s1 *= d_val;
                s2 *= d_val;
                s3 *= d_val;

                float partial_mem = fma(s0, k0, 0.0f);
                partial_mem = fma(s1, k1, partial_mem);
                partial_mem = fma(s2, k2, partial_mem);
                partial_mem = fma(s3, k3, partial_mem);
                const float mem = simd_sum(partial_mem);
                const float delta = (v_val - mem) * b_val;

                s0 = fma(k0, delta, s0);
                s1 = fma(k1, delta, s1);
                s2 = fma(k2, delta, s2);
                s3 = fma(k3, delta, s3);

                float partial_o = fma(s0, q_t[lane +  0u], 0.0f);
                partial_o = fma(s1, q_t[lane + 32u], partial_o);
                partial_o = fma(s2, q_t[lane + 64u], partial_o);
                partial_o = fma(s3, q_t[lane + 96u], partial_o);
                const float o_val = simd_sum(partial_o);
                if (lane == 0u) {
                    core_out[(uint64_t(t) * uint64_t(Hv) + uint64_t(hv)) * uint64_t(Dv) + uint64_t(dv)] = o_val;
                }
            }

            s_row[lane +  0u] = s0;
            s_row[lane + 32u] = s1;
            s_row[lane + 64u] = s2;
            s_row[lane + 96u] = s3;
        }

        // Gated RMSNorm with plain `ssm_norm` weight and SIGMOID output gate (qwen4exp.cpp:765).
        // Grid: (tokens * val_heads, 1, 1), TG: (256, 1, 1)
        kernel void qwen4_ggml_gdn_gated_rms_norm(
            device const float* core_out  [[buffer(0)]],
            device const float* z_buf     [[buffer(1)]],
            device const uchar* ssm_norm  [[buffer(2)]],
            device float*       norm_out  [[buffer(3)]],
            constant Qwen4GDNParams& p [[buffer(4)]],
            uint tgpig [[threadgroup_position_in_grid]],
            uint tid   [[thread_position_in_threadgroup]]
        ) {
            const uint total_heads = p.tokens * p.val_heads;
            if (tgpig >= total_heads) return;
            threadgroup float scratch[8];

            const uint t  = tgpig / p.val_heads;
            const uint hv = tgpig % p.val_heads;
            const uint Dv = p.val_dim;
            const uint64_t o_off = uint64_t(tgpig) * uint64_t(Dv);
            const uint64_t z_off = uint64_t(t) * uint64_t(p.in_stride) + uint64_t(p.z_offset + hv * Dv);
            const bool is_bf16 = (p.weight_flags & 1u) != 0u;
            device const uchar* w_base = ssm_norm + p.weight_byte_offset;

            float sq = 0.0f;
            for (uint d = tid; d < Dv; d += 256u) {
                float v = core_out[o_off + d];
                sq = fma(v, v, sq);
            }
            float inv_rms = rsqrt(q4_tg_sum256(sq, tid, scratch) / float(Dv) + p.eps);

            for (uint d = tid; d < Dv; d += 256u) {
                float w = q4_load_weight(w_base, d, is_bf16);
                float g = q4_sigmoid(z_buf[z_off + d]);
                norm_out[o_off + d] = core_out[o_off + d] * inv_rms * w * g;
            }
        }

        // 128-thread zero-idle-thread fast path for `Dv <= 128` (literal 0 bit diffs vs 256-thread).
        // Grid: (tokens * val_heads, 1, 1), TG: (128, 1, 1)
        kernel void qwen4_ggml_gdn_gated_rms_norm_128(
            device const float* core_out  [[buffer(0)]],
            device const float* z_buf     [[buffer(1)]],
            device const uchar* ssm_norm  [[buffer(2)]],
            device float*       norm_out  [[buffer(3)]],
            constant Qwen4GDNParams& p [[buffer(4)]],
            uint tgpig [[threadgroup_position_in_grid]],
            uint tid   [[thread_position_in_threadgroup]]
        ) {
            const uint total_heads = p.tokens * p.val_heads;
            if (tgpig >= total_heads) return;
            threadgroup float scratch[4];

            const uint t  = tgpig / p.val_heads;
            const uint hv = tgpig % p.val_heads;
            const uint Dv = p.val_dim;
            const uint64_t o_off = uint64_t(tgpig) * uint64_t(Dv);
            const uint64_t z_off = uint64_t(t) * uint64_t(p.in_stride) + uint64_t(p.z_offset + hv * Dv);
            const bool is_bf16 = (p.weight_flags & 1u) != 0u;
            device const uchar* w_base = ssm_norm + p.weight_byte_offset;

            const bool active = (tid < Dv);
            const float v = active ? core_out[o_off + tid] : 0.0f;
            const float sq = active ? fma(v, v, 0.0f) : 0.0f;
            const float inv_rms = rsqrt(q4_tg_sum128(sq, tid, scratch) / float(Dv) + p.eps);

            if (active) {
                const float w = q4_load_weight(w_base, tid, is_bf16);
                const float g = q4_sigmoid(z_buf[z_off + tid]);
                norm_out[o_off + tid] = v * inv_rms * w * g;
            }
        }

        // =====================================================================
        // 7. QSA Sparse Attention + Indexer Kernels
        // =====================================================================

        // 56 bytes
        struct Qwen4QSAParams {
            uint64_t norm_byte_offset;
            uint32_t tokens;
            uint32_t start_pos;
            uint32_t q_heads;
            uint32_t kv_heads;
            uint32_t head_dim;
            uint32_t rotary_dim;
            uint32_t compress_ratio;
            uint32_t first_group; // or max_groups for indexer_score
            uint32_t weight_is_bf16;
            float    eps;
            float    weight_offset;
            float    scale;
        };

        // Splits interleaved [q | gate] per head, applies RMSNorm + half-split partial RoPE to q.
        // Grid: (tokens * q_heads, 1, 1), TG: (256, 1, 1)
        kernel void qwen4_ggml_qsa_split_norm_rope_q(
            device const float* q_full   [[buffer(0)]],
            device const uchar* q_norm   [[buffer(1)]],
            device const float* inv_freq [[buffer(2)]],
            device float*       q_out    [[buffer(3)]],
            device float*       gate_out [[buffer(4)]],
            constant Qwen4QSAParams& p [[buffer(5)]],
            uint tgpig [[threadgroup_position_in_grid]],
            uint tid   [[thread_position_in_threadgroup]]
        ) {
            const uint total_heads = p.tokens * p.q_heads;
            if (tgpig >= total_heads) return;
            threadgroup float scratch[8];

            const uint t  = tgpig / p.q_heads;
            const uint hq = tgpig % p.q_heads;
            const uint D  = p.head_dim;
            const uint half_r = p.rotary_dim >> 1;
            const float pos = float(p.start_pos + t);

            const uint64_t q_src = (uint64_t(t) * uint64_t(p.q_heads) + uint64_t(hq)) * uint64_t(2u * D);
            const uint64_t g_src = q_src + uint64_t(D);
            const uint64_t dst   = uint64_t(tgpig) * uint64_t(D);
            const bool is_bf16 = p.weight_is_bf16 != 0u;
            device const uchar* w_base = q_norm + p.norm_byte_offset;

            float sq = 0.0f;
            for (uint d = tid; d < D; d += 256u) {
                float qv = q_full[q_src + d];
                sq = fma(qv, qv, sq);
                gate_out[dst + d] = q_full[g_src + d];
            }
            float inv_rms = rsqrt(q4_tg_sum256(sq, tid, scratch) / float(D) + p.eps);

            for (uint i = tid; i < half_r; i += 256u) {
                float w0 = q4_load_weight(w_base, i, is_bf16) + p.weight_offset;
                float w1 = q4_load_weight(w_base, i + half_r, is_bf16) + p.weight_offset;
                float x0 = q_full[q_src + i] * inv_rms * w0;
                float x1 = q_full[q_src + i + half_r] * inv_rms * w1;
                float angle = pos * inv_freq[i];
                float c = cos(angle);
                float s = sin(angle);
                q_out[dst + i]          = x0 * c - x1 * s;
                q_out[dst + i + half_r] = x1 * c + x0 * s;
            }
            for (uint d = p.rotary_dim + tid; d < D; d += 256u) {
                float w = q4_load_weight(w_base, d, is_bf16) + p.weight_offset;
                q_out[dst + d] = q_full[q_src + d] * inv_rms * w;
            }
        }

        // Applies RMSNorm + partial RoPE to K, writes K & V directly into KV cache at [start_pos + t].
        // Grid: (tokens * kv_heads, 1, 1), TG: (256, 1, 1)
        kernel void qwen4_ggml_qsa_norm_rope_kv_cache(
            device const float* k_in     [[buffer(0)]],
            device const float* v_in     [[buffer(1)]],
            device const uchar* k_norm   [[buffer(2)]],
            device const float* inv_freq [[buffer(3)]],
            device float*       k_cache  [[buffer(4)]],
            device float*       v_cache  [[buffer(5)]],
            constant Qwen4QSAParams& p [[buffer(6)]],
            uint tgpig [[threadgroup_position_in_grid]],
            uint tid   [[thread_position_in_threadgroup]]
        ) {
            const uint total_heads = p.tokens * p.kv_heads;
            if (tgpig >= total_heads) return;
            threadgroup float scratch[8];

            const uint t   = tgpig / p.kv_heads;
            const uint hkv = tgpig % p.kv_heads;
            const uint D   = p.head_dim;
            const uint half_r = p.rotary_dim >> 1;
            const float pos = float(p.start_pos + t);

            const uint64_t src = uint64_t(tgpig) * uint64_t(D);
            const uint64_t dst = (uint64_t(p.start_pos + t) * uint64_t(p.kv_heads) + uint64_t(hkv)) * uint64_t(D);
            const bool is_bf16 = p.weight_is_bf16 != 0u;
            device const uchar* w_base = k_norm + p.norm_byte_offset;

            float sq = 0.0f;
            for (uint d = tid; d < D; d += 256u) {
                float kv = k_in[src + d];
                sq = fma(kv, kv, sq);
                v_cache[dst + d] = v_in[src + d];
            }
            float inv_rms = rsqrt(q4_tg_sum256(sq, tid, scratch) / float(D) + p.eps);

            for (uint i = tid; i < half_r; i += 256u) {
                float w0 = q4_load_weight(w_base, i, is_bf16) + p.weight_offset;
                float w1 = q4_load_weight(w_base, i + half_r, is_bf16) + p.weight_offset;
                float x0 = k_in[src + i] * inv_rms * w0;
                float x1 = k_in[src + i + half_r] * inv_rms * w1;
                float angle = pos * inv_freq[i];
                float c = cos(angle);
                float s = sin(angle);
                k_cache[dst + i]          = x0 * c - x1 * s;
                k_cache[dst + i + half_r] = x1 * c + x0 * s;
            }
            for (uint d = p.rotary_dim + tid; d < D; d += 256u) {
                float w = q4_load_weight(w_base, d, is_bf16) + p.weight_offset;
                k_cache[dst + d] = k_in[src + d] * inv_rms * w;
            }
        }

        // Pools `tokens` newly completed groups starting at `first_group`:
        // mean over compress_ratio raw keys -> RMSNorm -> partial RoPE at position `g * compress_ratio`.
        // Grid: (new_group_count, 1, 1), TG: (256, 1, 1)
        kernel void qwen4_ggml_qsa_pool_index_keys(
            device const float* raw_k_cache    [[buffer(0)]],
            device const uchar* idx_k_norm     [[buffer(1)]],
            device const float* inv_freq       [[buffer(2)]],
            device float*       pooled_k_cache [[buffer(3)]],
            constant Qwen4QSAParams& p [[buffer(4)]],
            uint tgpig [[threadgroup_position_in_grid]],
            uint tid   [[thread_position_in_threadgroup]]
        ) {
            if (tgpig >= p.tokens) return;
            threadgroup float scratch[8];

            const uint g = p.first_group + tgpig;
            const uint D = p.head_dim;
            const uint c = p.compress_ratio;
            const uint half_r = p.rotary_dim >> 1;
            const float inv_c = 1.0f / float(c);
            const float pos = float(g * c);
            const bool is_bf16 = p.weight_is_bf16 != 0u;
            device const uchar* w_base = idx_k_norm + p.norm_byte_offset;
            device float* dst = pooled_k_cache + uint64_t(g) * uint64_t(D);

            // Compute mean into dst temporarily so we can reduce sq and rotate cleanly.
            float sq = 0.0f;
            for (uint d = tid; d < D; d += 256u) {
                float sum = 0.0f;
                for (uint j = 0u; j < c; ++j) {
                    sum += raw_k_cache[uint64_t(g * c + j) * uint64_t(D) + uint64_t(d)];
                }
                float mean_val = sum * inv_c;
                dst[d] = mean_val;
                sq = fma(mean_val, mean_val, sq);
            }
            float inv_rms = rsqrt(q4_tg_sum256(sq, tid, scratch) / float(D) + p.eps);
            // Synchronize device-memory writes to `dst` across threads before paired RoPE reads.
            threadgroup_barrier(mem_flags::mem_device);

            for (uint i = tid; i < half_r; i += 256u) {
                float w0 = q4_load_weight(w_base, i, is_bf16) + p.weight_offset;
                float w1 = q4_load_weight(w_base, i + half_r, is_bf16) + p.weight_offset;
                float x0 = dst[i] * inv_rms * w0;
                float x1 = dst[i + half_r] * inv_rms * w1;
                float angle = pos * inv_freq[i];
                float cs = cos(angle);
                float sn = sin(angle);
                dst[i]          = x0 * cs - x1 * sn;
                dst[i + half_r] = x1 * cs + x0 * sn;
            }
            for (uint d = p.rotary_dim + tid; d < D; d += 256u) {
                float w = q4_load_weight(w_base, d, is_bf16) + p.weight_offset;
                dst[d] = dst[d] * inv_rms * w;
            }
        }

        // Indexer Q RMSNorm + partial RoPE for selecting tokens [0 ..< p.tokens] starting at p.start_pos.
        // Grid: (tokens * idx_heads, 1, 1), TG: (256, 1, 1)
        kernel void qwen4_ggml_qsa_index_q_norm_rope(
            device const float* q_in     [[buffer(0)]],
            device const uchar* q_norm   [[buffer(1)]],
            device const float* inv_freq [[buffer(2)]],
            device float*       q_out    [[buffer(3)]],
            constant Qwen4QSAParams& p [[buffer(4)]],
            uint tgpig [[threadgroup_position_in_grid]],
            uint tid   [[thread_position_in_threadgroup]]
        ) {
            const uint total_heads = p.tokens * p.q_heads;
            if (tgpig >= total_heads) return;
            threadgroup float scratch[8];

            const uint t = tgpig / p.q_heads;
            const uint D = p.head_dim;
            const uint half_r = p.rotary_dim >> 1;
            const float pos = float(p.start_pos + t);
            const uint64_t off = uint64_t(tgpig) * uint64_t(D);
            const bool is_bf16 = p.weight_is_bf16 != 0u;
            device const uchar* w_base = q_norm + p.norm_byte_offset;

            float sq = 0.0f;
            for (uint d = tid; d < D; d += 256u) {
                float v = q_in[off + d];
                sq = fma(v, v, sq);
            }
            float inv_rms = rsqrt(q4_tg_sum256(sq, tid, scratch) / float(D) + p.eps);

            for (uint i = tid; i < half_r; i += 256u) {
                float w0 = q4_load_weight(w_base, i, is_bf16) + p.weight_offset;
                float w1 = q4_load_weight(w_base, i + half_r, is_bf16) + p.weight_offset;
                float x0 = q_in[off + i] * inv_rms * w0;
                float x1 = q_in[off + i + half_r] * inv_rms * w1;
                float angle = pos * inv_freq[i];
                float cs = cos(angle);
                float sn = sin(angle);
                q_out[off + i]          = x0 * cs - x1 * sn;
                q_out[off + i + half_r] = x1 * cs + x0 * sn;
            }
            for (uint d = p.rotary_dim + tid; d < D; d += 256u) {
                float w = q4_load_weight(w_base, d, is_bf16) + p.weight_offset;
                q_out[off + d] = q_in[off + d] * inv_rms * w;
            }
        }

        // Indexer score: score[t, g] = scale * sum_{h=0}^{H_idx-1} max(0, dot(q[t, h], pooled_k[g])).
        // Grid: (ceil(max_groups / 4), tokens, 1), TG: (32, 4, 1).
        // `p.first_group` holds `max_groups`.
        kernel void qwen4_ggml_qsa_index_score(
            device const float* q_idx    [[buffer(0)]],
            device const float* pooled_k [[buffer(1)]],
            device float*       scores   [[buffer(2)]],
            constant Qwen4QSAParams& p [[buffer(3)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint3 tpitg [[thread_position_in_threadgroup]]
        ) {
            const uint max_groups = p.first_group;
            const uint g = tgpig.x * 4u + tpitg.y;
            const uint t = tgpig.y;
            if (g >= max_groups || t >= p.tokens) return;

            const uint lane = tpitg.x;
            const uint D = p.head_dim;
            device const float* k_row = pooled_k + uint64_t(g) * uint64_t(D);

            float total = 0.0f;
            for (uint h = 0u; h < p.q_heads; ++h) {
                device const float* q_row = q_idx + (uint64_t(t) * uint64_t(p.q_heads) + uint64_t(h)) * uint64_t(D);
                float acc = 0.0f;
                for (uint d = lane; d < D; d += 32u) {
                    acc = fma(q_row[d], k_row[d], acc);
                }
                float dot = simd_sum(acc);
                if (dot > 0.0f) {
                    total += dot;
                }
            }
            if (lane == 0u) {
                scores[uint64_t(t) * uint64_t(max_groups) + uint64_t(g)] = total * p.scale;
            }
        }

        // Softmax SDPA + sigmoid output gate for one (head, token), shared by the
        // dense and the sparse kernel. SIMD group `sg` of `nsg` takes list entries
        // `sg, sg + nsg, ...` with an online softmax of its own; SIMD group 0 then
        // merges them in ascending order. What a row gets depends on its own list and
        // on `nsg`, never on how many rows the pass has.
        // `head_dim` is a multiple of 4 and at most 256.
        // `acc`: nsg * head_dim floats, `part`: nsg pairs (largest score, sum).
        constant uint Q4_SDPA_MAX_F4_PER_LANE = 2u;

        struct Qwen4DensePositions {
            inline uint operator()(uint i) const { return i; }
        };
        struct Qwen4ListedPositions {
            device const uint32_t* list;
            inline uint operator()(uint i) const { return list[i]; }
        };

        template <typename Positions>
        inline void q4_qsa_sdpa_gated(
            device const float* q_row,
            device const float* k_head,
            device const float* v_head,
            device const float* g_row,
            device float*       o_row,
            uint                count,
            uint                kv_stride,
            uint                D,
            float               scale,
            Positions           position,
            threadgroup float4* acc,
            threadgroup float2* part,
            uint                lane,
            uint                sg,
            uint                nsg)
        {
            const uint d4 = D / 4u;
            float4 q_reg[Q4_SDPA_MAX_F4_PER_LANE];
            float4 sum[Q4_SDPA_MAX_F4_PER_LANE];
            #pragma unroll
            for (uint j = 0u; j < Q4_SDPA_MAX_F4_PER_LANE; ++j) {
                const uint d = lane + j * 32u;
                q_reg[j] = (d < d4) ? float4(((device const packed_float4*)q_row)[d]) : float4(0.0f);
                sum[j] = float4(0.0f);
            }

            float m_val = -INFINITY;
            float l_val = 0.0f;
            for (uint i = sg; i < count; i += nsg) {
                const uint64_t off = uint64_t(position(i)) * uint64_t(kv_stride);
                device const packed_float4* k_row = (device const packed_float4*)(k_head + off);
                device const packed_float4* v_row = (device const packed_float4*)(v_head + off);

                float dot_part = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < Q4_SDPA_MAX_F4_PER_LANE; ++j) {
                    const uint d = lane + j * 32u;
                    if (d < d4) dot_part += dot(q_reg[j], float4(k_row[d]));
                }
                const float score = simd_sum(dot_part) * scale;
                const bool first  = (i == sg);
                const float m_new = first ? score : max(m_val, score);
                const float alpha = first ? 0.0f : exp(m_val - m_new);
                const float prob  = exp(score - m_new);
                l_val = l_val * alpha + prob;
                #pragma unroll
                for (uint j = 0u; j < Q4_SDPA_MAX_F4_PER_LANE; ++j) {
                    const uint d = lane + j * 32u;
                    if (d < d4) sum[j] = fma(float4(prob), float4(v_row[d]), sum[j] * alpha);
                }
                m_val = m_new;
            }

            #pragma unroll
            for (uint j = 0u; j < Q4_SDPA_MAX_F4_PER_LANE; ++j) {
                const uint d = lane + j * 32u;
                if (d < d4) acc[sg * d4 + d] = sum[j];
            }
            if (lane == 0u) part[sg] = float2(m_val, l_val);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg != 0u) return;

            const uint used = min(nsg, count);
            float top = part[0].x;
            for (uint i = 1u; i < used; ++i) top = max(top, part[i].x);
            float total = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < Q4_SDPA_MAX_F4_PER_LANE; ++j) sum[j] = float4(0.0f);
            for (uint i = 0u; i < used; ++i) {
                const float w = exp(part[i].x - top);
                total = fma(w, part[i].y, total);
                #pragma unroll
                for (uint j = 0u; j < Q4_SDPA_MAX_F4_PER_LANE; ++j) {
                    const uint d = lane + j * 32u;
                    if (d < d4) sum[j] = fma(float4(w), acc[i * d4 + d], sum[j]);
                }
            }
            const float inv_total = 1.0f / total;
            #pragma unroll
            for (uint j = 0u; j < Q4_SDPA_MAX_F4_PER_LANE; ++j) {
                const uint d = lane + j * 32u;
                if (d < d4) {
                    const float4 g = float4(((device const packed_float4*)g_row)[d]);
                    const float4 gate = float4(q4_sigmoid(g.x), q4_sigmoid(g.y), q4_sigmoid(g.z), q4_sigmoid(g.w));
                    ((device packed_float4*)o_row)[d] = packed_float4((sum[j] * inv_total) * gate);
                }
            }
        }

        // Dense causal SDPA. Grid: (q_heads, tokens, 1), TG: (32 * nsg, 1, 1).
        kernel void qwen4_ggml_qsa_sdpa_dense_gated(
            device const float* q       [[buffer(0)]],
            device const float* k_cache [[buffer(1)]],
            device const float* v_cache [[buffer(2)]],
            device const float* gate    [[buffer(3)]],
            device float*       output  [[buffer(4)]],
            constant Qwen4QSAParams& p [[buffer(5)]],
            threadgroup float4* acc     [[threadgroup(0)]],
            threadgroup float2* part    [[threadgroup(1)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint lane   [[thread_index_in_simdgroup]],
            uint sg     [[simdgroup_index_in_threadgroup]],
            uint nsg    [[simdgroups_per_threadgroup]]
        ) {
            const uint hq = tgpig.x;
            const uint t  = tgpig.y;
            const uint D = p.head_dim;
            const uint hkv = hq / (p.q_heads / p.kv_heads);
            const uint64_t q_off = (uint64_t(t) * uint64_t(p.q_heads) + uint64_t(hq)) * uint64_t(D);
            q4_qsa_sdpa_gated(
                q + q_off, k_cache + hkv * D, v_cache + hkv * D, gate + q_off, output + q_off,
                p.start_pos + t + 1u, p.kv_heads * D, D, p.scale, Qwen4DensePositions{},
                acc, part, lane, sg, nsg);
        }

        // Sparse SDPA over explicit attended position lists.
        // `p.first_group` holds `token_offset` (index of first selecting token inside q/gate/output).
        // Grid: (q_heads, selecting_tokens, 1), TG: (32 * nsg, 1, 1).
        kernel void qwen4_ggml_qsa_sdpa_sparse_gated(
            device const float*    q          [[buffer(0)]],
            device const float*    k_cache    [[buffer(1)]],
            device const float*    v_cache    [[buffer(2)]],
            device const float*    gate       [[buffer(3)]],
            device const uint32_t* attended   [[buffer(4)]],
            device const uint32_t* offsets    [[buffer(5)]],
            device const uint32_t* counts     [[buffer(6)]],
            device float*          output     [[buffer(7)]],
            constant Qwen4QSAParams& p [[buffer(8)]],
            threadgroup float4* acc     [[threadgroup(0)]],
            threadgroup float2* part    [[threadgroup(1)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint lane   [[thread_index_in_simdgroup]],
            uint sg     [[simdgroup_index_in_threadgroup]],
            uint nsg    [[simdgroups_per_threadgroup]]
        ) {
            const uint hq = tgpig.x;
            const uint t_sel = tgpig.y;
            const uint D = p.head_dim;
            const uint hkv = hq / (p.q_heads / p.kv_heads);
            const uint64_t q_off =
                (uint64_t(p.first_group + t_sel) * uint64_t(p.q_heads) + uint64_t(hq)) * uint64_t(D);
            q4_qsa_sdpa_gated(
                q + q_off, k_cache + hkv * D, v_cache + hkv * D, gate + q_off, output + q_off,
                counts[t_sel], p.kv_heads * D, D, p.scale,
                Qwen4ListedPositions{ attended + offsets[t_sel] },
                acc, part, lane, sg, nsg);
        }

        // =====================================================================
        // 8. MoE Elementwise Kernels
        // =====================================================================

        // 24 bytes
        struct Qwen4MoEParams {
            uint32_t count;
            uint32_t hidden;
            uint32_t dst_offset;
            float    scale;
            uint32_t pad0;
            uint32_t pad1;
        };

        kernel void qwen4_ggml_silu_mul(
            device const float* gate [[buffer(0)]],
            device const float* up   [[buffer(1)]],
            device float*       out  [[buffer(2)]],
            constant Qwen4MoEParams& p [[buffer(3)]],
            uint gid [[thread_position_in_grid]]
        ) {
            if (gid >= p.count) return;
            out[gid] = q4_silu(gate[gid]) * up[gid];
        }

        kernel void qwen4_ggml_shared_gate_scale(
            device const float* shared_down [[buffer(0)]],
            device const float* scalar_gate [[buffer(1)]],
            device float*       out         [[buffer(2)]],
            constant Qwen4MoEParams& p [[buffer(3)]],
            uint gid [[thread_position_in_grid]]
        ) {
            if (gid >= p.count) return;
            const uint t = gid / p.hidden;
            out[gid] = q4_sigmoid(scalar_gate[t]) * shared_down[gid];
        }

        // Deterministic k = 0 ..< K weighted accumulation onto dst[dst_offset + d].
        // Uses Qwen4MoEParams: count = D, hidden = K, dst_offset = token * D.
        kernel void qwen4_ggml_weighted_reduce_add(
            device const float* routed_down [[buffer(0)]],
            device const float* weights     [[buffer(1)]],
            device float*       dst         [[buffer(2)]],
            constant Qwen4MoEParams& p [[buffer(3)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint D = p.count;
            if (gid >= D) return;
            const uint K = p.hidden;
            const uint64_t dst_idx = uint64_t(p.dst_offset) + uint64_t(gid);
            float acc = dst[dst_idx];
            for (uint k = 0u; k < K; ++k) {
                acc = fma(weights[k], routed_down[uint64_t(k) * uint64_t(D) + uint64_t(gid)], acc);
            }
            dst[dst_idx] = acc;
        }

        // Canonical k = 0 ..< K weighted accumulation reading `routed_down[slot_map[k] * D + d]`
        // so batched SLRU hit/miss chunks written into contiguous slices reduce in the exact
        // canonical `k = 0 ..< K` fma order (literal 0 bit diffs vs `qwen4_ggml_weighted_reduce_add`).
        // Uses Qwen4MoEParams: count = D, hidden = K, dst_offset = token * D.
        kernel void qwen4_ggml_weighted_reduce_add_mapped(
            device const float*    routed_down [[buffer(0)]],
            device const float*    weights     [[buffer(1)]],
            device float*          dst         [[buffer(2)]],
            constant Qwen4MoEParams& p         [[buffer(3)]],
            device const uint32_t* slot_map    [[buffer(4)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint D = p.count;
            if (gid >= D) return;
            const uint K = p.hidden;
            const uint64_t dst_idx = uint64_t(p.dst_offset) + uint64_t(gid);
            float acc = dst[dst_idx];
            for (uint k = 0u; k < K; ++k) {
                const uint64_t src = uint64_t(slot_map[k]);
                acc = fma(weights[k], routed_down[src * uint64_t(D) + uint64_t(gid)], acc);
            }
            dst[dst_idx] = acc;
        }

        // Batched canonical k = 0 ..< K weighted accumulation across all T verify rows,
        // reading `routed_down[slot_map[t * K + k] * D + d]` (literal 0 bit diffs vs
        // `qwen4_ggml_weighted_reduce_add_batched`).
        // Uses Qwen4MoEParams: count = T * D, hidden = D, dst_offset = K.
        kernel void qwen4_ggml_weighted_reduce_add_batched_mapped(
            device const float*    routed_down [[buffer(0)]],
            device const float*    weights     [[buffer(1)]],
            device float*          dst         [[buffer(2)]],
            constant Qwen4MoEParams& p         [[buffer(3)]],
            device const uint32_t* slot_map    [[buffer(4)]],
            uint gid [[thread_position_in_grid]]
        ) {
            if (gid >= p.count) return;
            const uint D = p.hidden;
            const uint K = p.dst_offset;
            const uint t = gid / D;
            const uint d = gid % D;
            const uint64_t w_base = uint64_t(t) * uint64_t(K);
            float acc = dst[gid];
            for (uint k = 0u; k < K; ++k) {
                const uint64_t src = uint64_t(slot_map[w_base + k]);
                acc = fma(weights[w_base + k], routed_down[src * uint64_t(D) + uint64_t(d)], acc);
            }
            dst[gid] = acc;
        }

        // 24 bytes
        struct Qwen4MoECombineHCParams {
            uint32_t tokens;  // T
            uint32_t hidden;  // D
            uint32_t streams; // S
            uint32_t top_k;   // K
            uint32_t pad0;
            uint32_t pad1;
        };

        // Fused `shared_gate_scale` + canonical `k = 0 ..< K` `weighted_reduce_add` + `hc_combine`.
        // Preserves exact FP32 operation & rounding order (0 bit diffs) while eliminating
        // `branchOut` DRAM traffic, 2 dispatches, and internal barriers per MoE layer.
        // Grid: ceil(T * D / 256) TGs of 256 threads.
        kernel void qwen4_ggml_moe_combine_hc(
            device const float* shared_down [[buffer(0)]],
            device const float* scalar_gate [[buffer(1)]],
            device const float* routed_down [[buffer(2)]],
            device const float* weights     [[buffer(3)]],
            device const float* inject      [[buffer(4)]],
            device float*       hidden      [[buffer(5)]],
            constant Qwen4MoECombineHCParams& p [[buffer(6)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint D = p.hidden;
            const uint total = p.tokens * D;
            if (gid >= total) return;
            const uint K = p.top_k;
            const uint S = p.streams;
            const uint t = gid / D;
            const uint d = gid % D;

            float acc = q4_sigmoid(scalar_gate[t]) * shared_down[gid];

            const uint64_t w_base = uint64_t(t) * uint64_t(K);
            const uint64_t down_base = w_base * uint64_t(D) + uint64_t(d);
            for (uint k = 0u; k < K; ++k) {
                acc = fma(weights[w_base + k], routed_down[down_base + uint64_t(k) * uint64_t(D)], acc);
            }

            const uint64_t inj_base = uint64_t(t) * uint64_t(S);
            const uint64_t h_base = uint64_t(t) * uint64_t(S) * uint64_t(D) + uint64_t(d);
            for (uint s = 0u; s < S; ++s) {
                const float inj = inject[inj_base + uint64_t(s)];
                hidden[h_base + uint64_t(s) * uint64_t(D)] += inj * acc;
            }
        }

        // Mapped SLRU variant: reads `routed_down[slot_map[t * K + k] * D + d]` in canonical
        // `k = 0 ..< K` fma order (literal 0 bit diffs vs `qwen4_ggml_moe_combine_hc`).
        kernel void qwen4_ggml_moe_combine_hc_mapped(
            device const float*    shared_down [[buffer(0)]],
            device const float*    scalar_gate [[buffer(1)]],
            device const float*    routed_down [[buffer(2)]],
            device const float*    weights     [[buffer(3)]],
            device const float*    inject      [[buffer(4)]],
            device float*          hidden      [[buffer(5)]],
            constant Qwen4MoECombineHCParams& p [[buffer(6)]],
            device const uint32_t* slot_map    [[buffer(7)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint D = p.hidden;
            const uint total = p.tokens * D;
            if (gid >= total) return;
            const uint K = p.top_k;
            const uint S = p.streams;
            const uint t = gid / D;
            const uint d = gid % D;

            float acc = q4_sigmoid(scalar_gate[t]) * shared_down[gid];

            const uint64_t w_base = uint64_t(t) * uint64_t(K);
            for (uint k = 0u; k < K; ++k) {
                const uint64_t src = uint64_t(slot_map[w_base + k]);
                acc = fma(weights[w_base + k], routed_down[src * uint64_t(D) + uint64_t(d)], acc);
            }

            const uint64_t inj_base = uint64_t(t) * uint64_t(S);
            const uint64_t h_base = uint64_t(t) * uint64_t(S) * uint64_t(D) + uint64_t(d);
            for (uint s = 0u; s < S; ++s) {
                const float inj = inject[inj_base + uint64_t(s)];
                hidden[h_base + uint64_t(s) * uint64_t(D)] += inj * acc;
            }
        }

        // =====================================================================
        // 9. GPU Top-K MoE Router (Arbitrary E, Batched over T Rows, Exact Ties)
        // =====================================================================

        // 32 bytes (8-byte aligned)
        struct Qwen4RouteTopKParams {
            uint64_t logits_byte_offset;
            uint32_t expert_count; // E
            uint32_t top_k;        // K
            uint32_t mode;         // 0: softmaxThenTopK, 1: topKThenSoftmax
            uint32_t rows;         // T (0 treated as 1 for backwards compatibility)
            uint32_t pad1;
            uint32_t pad2;
        };

        inline float q4_route_sanitize(float v) {
            return isnan(v) ? -INFINITY : v;
        }

        inline bool q4_route_beats(float cand_v, uint cand_i, float best_v, uint best_i) {
            if (cand_i == 0xFFFFFFFFu) return false;
            if (best_i == 0xFFFFFFFFu) return true;
            return (cand_v > best_v) || (cand_v == best_v && cand_i < best_i);
        }

        // Grid: (1, rows, 1), TG: (256, 1, 1).
        kernel void qwen4_ggml_route_topk(
            device const uchar* logits_buf  [[buffer(0)]],
            device uint32_t*    out_slots   [[buffer(1)]],
            device float*       out_weights [[buffer(2)]],
            constant Qwen4RouteTopKParams& p [[buffer(3)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint  tid   [[thread_index_in_threadgroup]]
        ) {
            const uint row = tgpig.y;
            const uint num_rows = (p.rows > 0u) ? p.rows : 1u;
            const uint E = p.expert_count;
            const uint K = min(p.top_k, E);
            if (row >= num_rows || E == 0u || K == 0u) return;

            threadgroup float sg_val[8];
            threadgroup uint  sg_idx[8];
            threadgroup float shared_scalar[8];
            threadgroup float shared_max;
            threadgroup uint  picked_idx;

            device const float* logits = (device const float*)(logits_buf + p.logits_byte_offset)
                + uint64_t(row) * uint64_t(E);
            device uint32_t* row_slots   = out_slots   + uint64_t(row) * uint64_t(p.top_k);
            device float*    row_weights = out_weights + uint64_t(row) * uint64_t(p.top_k);
            const uint lane  = tid & 31u;
            const uint sg_id = tid >> 5;

            float max_l = 0.0f;
            float inv_sum = 1.0f;
            if (p.mode == 0u) {
                // softmaxThenTopK: max + exp sum across all E experts (NaN-safe, race-free).
                float lmax = -INFINITY;
                for (uint e = tid; e < E; e += 256u) {
                    float lv = logits[e];
                    if (!isnan(lv)) {
                        lmax = max(lmax, lv);
                    }
                }
                float sm = simd_max(lmax);
                if (lane == 0u) {
                    shared_scalar[sg_id] = sm;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_id == 0u) {
                    float v = (lane < 8u) ? shared_scalar[lane] : -INFINITY;
                    float total_max = simd_max(v);
                    if (lane == 0u) {
                        shared_max = total_max;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                max_l = shared_max;

                float lsum = 0.0f;
                for (uint e = tid; e < E; e += 256u) {
                    float lv = logits[e];
                    lsum += isnan(lv) ? 0.0f : exp(lv - max_l);
                }
                float total_sum = q4_tg_sum256(lsum, tid, shared_scalar);
                inv_sum = 1.0f / total_sum;
            }

            if (E <= 256u) {
                bool active = (tid < E);
                float my_score = -INFINITY;
                if (active) {
                    float raw = logits[tid];
                    float sc = (p.mode == 0u) ? (exp(raw - max_l) * inv_sum) : raw;
                    my_score = q4_route_sanitize(sc);
                }

                for (uint k = 0u; k < K; ++k) {
                    float best_v = active ? my_score : -INFINITY;
                    uint  best_i = active ? tid : 0xFFFFFFFFu;

                    for (uint off = 16u; off > 0u; off >>= 1u) {
                        float ov = simd_shuffle_down(best_v, off);
                        uint  oi = simd_shuffle_down(best_i, off);
                        if (q4_route_beats(ov, oi, best_v, best_i)) {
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
                            if (q4_route_beats(ov, oi, bv, bi)) {
                                bv = ov;
                                bi = oi;
                            }
                        }
                        if (lane == 0u) {
                            row_slots[k] = bi;
                            row_weights[k] = bv;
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
                            if (row_slots[prev] == e) {
                                already = true;
                                break;
                            }
                        }
                        if (already) continue;
                        float raw = logits[e];
                        float sc = q4_route_sanitize((p.mode == 0u) ? (exp(raw - max_l) * inv_sum) : raw);
                        if (q4_route_beats(sc, e, best_v, best_i)) {
                            best_v = sc;
                            best_i = e;
                        }
                    }

                    for (uint off = 16u; off > 0u; off >>= 1u) {
                        float ov = simd_shuffle_down(best_v, off);
                        uint  oi = simd_shuffle_down(best_i, off);
                        if (q4_route_beats(ov, oi, best_v, best_i)) {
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
                            if (q4_route_beats(ov, oi, bv, bi)) {
                                bv = ov;
                                bi = oi;
                            }
                        }
                        if (lane == 0u) {
                            row_slots[k] = bi;
                            row_weights[k] = bv;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                }
            }

            if (tid == 0u) {
                if (p.mode == 0u) {
                    float w_sum = 0.0f;
                    for (uint k = 0u; k < K; ++k) {
                        w_sum += row_weights[k];
                    }
                    for (uint k = 0u; k < K; ++k) {
                        row_weights[k] = row_weights[k] / w_sum;
                    }
                } else {
                    float max_c = row_weights[0];
                    float w_sum = 0.0f;
                    for (uint k = 0u; k < K; ++k) {
                        float ev = exp(row_weights[k] - max_c);
                        row_weights[k] = ev;
                        w_sum += ev;
                    }
                    for (uint k = 0u; k < K; ++k) {
                        row_weights[k] = row_weights[k] / w_sum;
                    }
                }
            }
        }

        // =====================================================================
        // 9b. 1-TG GPU Expert Deduplication (Wave E-3 ABI for Deduplicated Matvec)
        // =====================================================================

        // 16 bytes
        struct Qwen4DedupExpertsParams {
            uint32_t tokens;      // T
            uint32_t top_k;       // K
            uint32_t max_members; // M_max (5)
            uint32_t pad0;
        };

        // Groups `T * K` routed expert slots by expert ID in deterministic first-seen order.
        // Each unique group holds at most `max_members` (5) members; overflow splits into
        // another group so every input slot `0 ..< T * K` is covered exactly once.
        // Grid: (1, 1, 1), TG: (32, 1, 1).
        kernel void qwen4_ggml_dedup_experts(
            device const uint32_t* slots                [[buffer(0)]],
            device uint32_t*       unique_count         [[buffer(1)]],
            device uint32_t*       unique_experts       [[buffer(2)]],
            device uint32_t*       unique_member_counts [[buffer(3)]],
            device uint32_t*       unique_token_indices [[buffer(4)]],
            device uint32_t*       unique_slot_indices  [[buffer(5)]],
            constant Qwen4DedupExpertsParams& p         [[buffer(6)]],
            uint tid [[thread_index_in_threadgroup]]
        ) {
            threadgroup uint32_t tg_experts[64];
            threadgroup uint32_t tg_counts[64];
            if (tid != 0u) return;

            const uint K = p.top_k;
            const uint total_slots = p.tokens * K;
            const uint max_m = max(1u, p.max_members);

            uint u_count = 0u;
            for (uint s = 0u; s < total_slots; ++s) {
                const uint eid = slots[s];
                const uint tok = (K > 0u) ? (s / K) : 0u;

                uint found = 0xFFFFFFFFu;
                for (uint u = 0u; u < u_count; ++u) {
                    const uint cur_e = (u < 64u) ? tg_experts[u] : unique_experts[u];
                    const uint cur_c = (u < 64u) ? tg_counts[u]  : unique_member_counts[u];
                    if (cur_e == eid && cur_c < max_m) {
                        found = u;
                        break;
                    }
                }

                uint m = 0u;
                if (found == 0xFFFFFFFFu) {
                    found = u_count;
                    u_count += 1u;
                    unique_experts[found] = eid;
                    if (found < 64u) {
                        tg_experts[found] = eid;
                        tg_counts[found] = 1u;
                    }
                    unique_member_counts[found] = 1u;
                    m = 0u;
                } else {
                    m = (found < 64u) ? tg_counts[found] : unique_member_counts[found];
                    if (found < 64u) {
                        tg_counts[found] = m + 1u;
                    }
                    unique_member_counts[found] = m + 1u;
                }

                const uint idx = found * max_m + m;
                unique_token_indices[idx] = tok;
                unique_slot_indices[idx]  = s;
            }
            unique_count[0] = u_count;
        }

        // =====================================================================
        // 10. MTP Input Fusion & Inline Strided Copy Kernels
        // =====================================================================

        // 16 bytes
        struct Qwen4MTPFuseParams {
            uint32_t tokens;
            uint32_t hidden;
            uint32_t streams;
            uint32_t pad0;
        };

        // Packs `[enorm(embed[t]), hnorm(hidden[t, s])]` into `eh_in[t * S + s, 2 * D]`,
        // matching `convert_hf_to_gguf.py` `eh_proj = cat([fc_embedding, fc_hidden], dim=1)`.
        kernel void qwen4_ggml_mtp_fuse_eh(
            device const float* e_norm [[buffer(0)]],
            device const float* h_norm [[buffer(1)]],
            device float*       eh_in  [[buffer(2)]],
            constant Qwen4MTPFuseParams& p [[buffer(3)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint two_d = p.hidden * 2u;
            const uint total = p.tokens * p.streams * two_d;
            if (gid >= total) return;
            const uint col = gid % two_d;
            const uint row = gid / two_d; // t * S + s
            if (col < p.hidden) {
                const uint t = row / p.streams;
                eh_in[gid] = e_norm[uint64_t(t) * uint64_t(p.hidden) + uint64_t(col)];
            } else {
                eh_in[gid] = h_norm[uint64_t(row) * uint64_t(p.hidden) + uint64_t(col - p.hidden)];
            }
        }

        // 24 bytes
        struct Qwen4CopyStridedParams {
            uint32_t rows;
            uint32_t cols;
            uint32_t src_stride;
            uint32_t dst_stride;
            uint32_t src_offset; // float elements
            uint32_t dst_offset; // float elements
        };

        // Copies `rows` contiguous/strided float32 rows inside an active compute
        // encoder (used for inline verify rollback input saves and pre-mixer capture).
        kernel void qwen4_ggml_copy_strided_f32(
            device const float* src [[buffer(0)]],
            device float*       dst [[buffer(1)]],
            constant Qwen4CopyStridedParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]]
        ) {
            const uint total = p.rows * p.cols;
            if (gid >= total) return;
            const uint r = gid / p.cols;
            const uint c = gid % p.cols;
            dst[uint64_t(p.dst_offset) + uint64_t(r) * uint64_t(p.dst_stride) + uint64_t(c)] =
                src[uint64_t(p.src_offset) + uint64_t(r) * uint64_t(p.src_stride) + uint64_t(c)];
        }
        """#
}

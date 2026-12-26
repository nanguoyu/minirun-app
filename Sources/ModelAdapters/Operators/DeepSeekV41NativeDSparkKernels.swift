import Foundation

/// Metal compute kernels specific to `DeepSeekV41NativeDSpark` (`DSparkBlock`
/// `hc_pre`, sequential GPU-resident `markov_head` bias + argmax, and
/// `confidence_head`), compiled lazily ONLY when `DeepSeekV41NativeDSpark` is
/// instantiated (`0` parse/compile cost on streamed or non-DSpark runs).
enum DeepSeekV41NativeDSparkKernels {
    static let hcPreName = "v41d_hc_pre_bf16"
    static let copyBF16Name = "v41d_copy_bf16"
    static let markovEmbedGatherName = "v41d_markov_embed_gather"
    static let markovBiasAddName = "v41d_markov_bias_add"
    static let argmaxStepStage1Name = "v41d_argmax_step_stage1"
    static let argmaxStepStage2Name = "v41d_argmax_step_stage2"
    static let confidenceProjName = "v41d_confidence_proj"

    static let source: String = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        using namespace metal;

        // `DSparkBlock.hc_pre(x, pre_mix)` without RMSNorm: collapses `[B, M, D]`
        // bfloat16 residual copies into `[B, D]` bfloat16 (needed pre-norm by
        // `confidence_head` and post-norm by `lm_head`).
        [[kernel]] void v41d_hc_pre_bf16(
            const device bfloat* stream [[buffer(0)]],
            const device float* pre_mix [[buffer(1)]],
            device bfloat* out [[buffer(2)]],
            constant uint& dim [[buffer(3)]],
            constant uint& multiplicity [[buffer(4)]],
            uint2 gid [[thread_position_in_grid]])
        {
            const uint d = gid.x;
            const uint row = gid.y;
            if (d >= dim) return;
            const device bfloat* base = stream + ulong(row) * ulong(multiplicity * dim);
            const device float* mix = pre_mix + ulong(row) * ulong(multiplicity);
            float sum = 0.0f;
            for (uint m = 0u; m < multiplicity; ++m) {
                sum += mix[m] * float(base[m * dim + d]);
            }
            out[ulong(row) * ulong(dim) + d] = bfloat(sum);
        }

        // Copies `count` bfloat16 elements from `src` to `dst`.
        [[kernel]] void v41d_copy_bf16(
            const device bfloat* src [[buffer(0)]],
            device bfloat* dst [[buffer(1)]],
            constant uint& count [[buffer(2)]],
            uint i [[thread_position_in_grid]])
        {
            if (i < count) dst[i] = src[i];
        }

        // Gathers `markov_embed[output_ids[step_idx]]` into `markov_embeds[step_idx]`
        // (`[rank]` bfloat16) directly on GPU so sequential Markov steps require zero
        // host waits.
        [[kernel]] void v41d_markov_embed_gather(
            const device uint* output_ids [[buffer(0)]],
            const device bfloat* markov_embed [[buffer(1)]],
            device bfloat* markov_embeds_out [[buffer(2)]],
            device uint* status [[buffer(3)]],
            constant uint& step_idx [[buffer(4)]],
            constant uint& rank [[buffer(5)]],
            constant uint& vocab [[buffer(6)]],
            uint k [[thread_position_in_grid]])
        {
            if (k >= rank) return;
            const uint tok = output_ids[step_idx];
            if (tok >= vocab) {
                if (k == 0u) status[0] |= 4u;
                markov_embeds_out[ulong(step_idx) * ulong(rank) + k] = bfloat(0.0f);
                return;
            }
            markov_embeds_out[ulong(step_idx) * ulong(rank) + k] =
                markov_embed[ulong(tok) * ulong(rank) + k];
        }

        // Adds `markov_head @ markov_embeds[step_idx]` in float32 in-place to
        // `logits[step_idx]` (`[vocab]` float32). Same 2-rows-per-simdgroup `metal::fma`
        // + `simd_sum` pattern as `v41v_matvec_f32_m`.
        [[kernel]] void v41d_markov_bias_add(
            const device bfloat* markov_embeds [[buffer(0)]],
            const device bfloat* markov_head [[buffer(1)]],
            device float* logits [[buffer(2)]],
            constant uint& step_idx [[buffer(3)]],
            constant uint& vocab [[buffer(4)]],
            constant uint& rank [[buffer(5)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint r_base = (tgpig.y * 4u + sg) * 2u;
            if (r_base >= vocab) return;

            const bool has_r1 = (r_base + 1u < vocab);
            const device bfloat* x = markov_embeds + ulong(step_idx) * ulong(rank);
            const ulong w0_base = ulong(r_base) * ulong(rank);
            const ulong w1_base = ulong(r_base + 1u) * ulong(rank);

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            const uint k_vec = rank & ~3u;

            if (has_r1) {
                for (uint k = lane * 4u; k < k_vec; k += 128u) {
                    const float xv0 = float(x[k]);
                    const float xv1 = float(x[k + 1u]);
                    const float xv2 = float(x[k + 2u]);
                    const float xv3 = float(x[k + 3u]);
                    acc0 = metal::fma(xv0, float(markov_head[w0_base + k]), acc0);
                    acc0 = metal::fma(xv1, float(markov_head[w0_base + k + 1u]), acc0);
                    acc0 = metal::fma(xv2, float(markov_head[w0_base + k + 2u]), acc0);
                    acc0 = metal::fma(xv3, float(markov_head[w0_base + k + 3u]), acc0);
                    acc1 = metal::fma(xv0, float(markov_head[w1_base + k]), acc1);
                    acc1 = metal::fma(xv1, float(markov_head[w1_base + k + 1u]), acc1);
                    acc1 = metal::fma(xv2, float(markov_head[w1_base + k + 2u]), acc1);
                    acc1 = metal::fma(xv3, float(markov_head[w1_base + k + 3u]), acc1);
                }
                for (uint k = k_vec + lane; k < rank; k += 32u) {
                    const float xv = float(x[k]);
                    acc0 = metal::fma(xv, float(markov_head[w0_base + k]), acc0);
                    acc1 = metal::fma(xv, float(markov_head[w1_base + k]), acc1);
                }
            } else {
                for (uint k = lane * 4u; k < k_vec; k += 128u) {
                    const float xv0 = float(x[k]);
                    const float xv1 = float(x[k + 1u]);
                    const float xv2 = float(x[k + 2u]);
                    const float xv3 = float(x[k + 3u]);
                    acc0 = metal::fma(xv0, float(markov_head[w0_base + k]), acc0);
                    acc0 = metal::fma(xv1, float(markov_head[w0_base + k + 1u]), acc0);
                    acc0 = metal::fma(xv2, float(markov_head[w0_base + k + 2u]), acc0);
                    acc0 = metal::fma(xv3, float(markov_head[w0_base + k + 3u]), acc0);
                }
                for (uint k = k_vec + lane; k < rank; k += 32u) {
                    acc0 = metal::fma(float(x[k]), float(markov_head[w0_base + k]), acc0);
                }
            }

            const float s0 = simd_sum(acc0);
            const float s1 = simd_sum(acc1);
            if (lane == 0u) {
                device float* row_out = logits + ulong(step_idx) * ulong(vocab);
                row_out[r_base] += s0;
                if (has_r1) {
                    row_out[r_base + 1u] += s1;
                }
            }
        }

        // Stage 1 argmax over `logits[step_idx]` (`[vocab]` float32) with exact
        // lower-index tie-breaking and non-finite detection.
        [[kernel]] void v41d_argmax_step_stage1(
            const device float* logits [[buffer(0)]],
            device float* partial_val [[buffer(1)]],
            device uint* partial_idx [[buffer(2)]],
            device uint* partial_nf [[buffer(3)]],
            constant uint& step_idx [[buffer(4)]],
            constant uint& vocab [[buffer(5)]],
            constant uint& num_tgs [[buffer(6)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]])
        {
            const device float* row = logits + ulong(step_idx) * ulong(vocab);
            float best_v = -INFINITY;
            uint best_i = 0xFFFFFFFFu;
            uint nf = 0u;
            const uint stride = num_tgs * 256u;
            for (uint idx = tg * 256u + tid; idx < vocab; idx += stride) {
                const float v = row[idx];
                if (!isfinite(v)) {
                    nf = 1u;
                } else if (v > best_v || (v == best_v && idx < best_i)) {
                    best_v = v;
                    best_i = idx;
                }
            }
            for (uint offset = 16u; offset > 0u; offset >>= 1) {
                const float ov = simd_shuffle_down(best_v, offset);
                const uint oi = simd_shuffle_down(best_i, offset);
                const uint onf = simd_shuffle_down(nf, offset);
                nf |= onf;
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            threadgroup float tg_v[8];
            threadgroup uint tg_i[8];
            threadgroup uint tg_nf[8];
            if (lane == 0u) {
                tg_v[sg] = best_v;
                tg_i[sg] = best_i;
                tg_nf[sg] = nf;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float fv = tg_v[0];
                uint fi = tg_i[0];
                uint fnf = tg_nf[0];
                for (uint s = 1u; s < 8u; ++s) {
                    fnf |= tg_nf[s];
                    const float sv = tg_v[s];
                    const uint si = tg_i[s];
                    if (sv > fv || (sv == fv && si < fi)) {
                        fv = sv;
                        fi = si;
                    }
                }
                partial_val[tg] = fv;
                partial_idx[tg] = fi;
                partial_nf[tg] = fnf;
            }
        }

        // Stage 2 argmax: writes greedy token ID into `output_ids[step_idx + 1]`
        // and ORs any non-finite flag into `status[0]` (bit 3 = 8u).
        [[kernel]] void v41d_argmax_step_stage2(
            const device float* partial_val [[buffer(0)]],
            const device uint* partial_idx [[buffer(1)]],
            const device uint* partial_nf [[buffer(2)]],
            device uint* output_ids [[buffer(3)]],
            device uint* status [[buffer(4)]],
            constant uint& step_idx [[buffer(5)]],
            constant uint& num_tgs [[buffer(6)]],
            uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]])
        {
            float best_v = (tid < num_tgs) ? partial_val[tid] : -INFINITY;
            uint best_i = (tid < num_tgs) ? partial_idx[tid] : 0xFFFFFFFFu;
            uint nf = (tid < num_tgs) ? partial_nf[tid] : 0u;
            for (uint offset = 16u; offset > 0u; offset >>= 1) {
                const float ov = simd_shuffle_down(best_v, offset);
                const uint oi = simd_shuffle_down(best_i, offset);
                const uint onf = simd_shuffle_down(nf, offset);
                nf |= onf;
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            threadgroup float tg_v[8];
            threadgroup uint tg_i[8];
            threadgroup uint tg_nf[8];
            if (lane == 0u) {
                tg_v[sg] = best_v;
                tg_i[sg] = best_i;
                tg_nf[sg] = nf;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float fv = tg_v[0];
                uint fi = tg_i[0];
                uint fnf = tg_nf[0];
                for (uint s = 1u; s < 8u; ++s) {
                    fnf |= tg_nf[s];
                    const float sv = tg_v[s];
                    const uint si = tg_i[s];
                    if (sv > fv || (sv == fv && si < fi)) {
                        fv = sv;
                        fi = si;
                    }
                }
                output_ids[step_idx + 1u] = fi;
                if (fnf != 0u) status[0] |= 8u;
            }
        }

        // `DSparkConfidenceHead.forward(x, markov_embed)`:
        // `dot(float(cat(collapsed[row], markov_embeds[row])), float(proj))` -> `confidence[row]`.
        [[kernel]] void v41d_confidence_proj(
            const device bfloat* collapsed [[buffer(0)]],
            const device bfloat* markov_embeds [[buffer(1)]],
            const device bfloat* proj [[buffer(2)]],
            device float* out [[buffer(3)]],
            constant uint& dim [[buffer(4)]],
            constant uint& rank [[buffer(5)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]])
        {
            const uint row = tgpig.y;
            const device bfloat* h = collapsed + ulong(row) * ulong(dim);
            const device bfloat* m = markov_embeds + ulong(row) * ulong(rank);
            float acc = 0.0f;
            for (uint d = tid; d < dim; d += 256u) {
                acc = metal::fma(float(h[d]), float(proj[d]), acc);
            }
            for (uint r = tid; r < rank; r += 256u) {
                acc = metal::fma(float(m[r]), float(proj[dim + r]), acc);
            }
            acc = simd_sum(acc);
            threadgroup float tg_sum[8];
            if (lane == 0u) tg_sum[sg] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float total = 0.0f;
                for (uint s = 0u; s < 8u; ++s) total += tg_sum[s];
                out[row] = total;
            }
        }
        """
}

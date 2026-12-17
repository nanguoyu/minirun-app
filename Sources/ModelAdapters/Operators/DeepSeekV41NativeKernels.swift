import Foundation

/// The Metal source of DeepSeek V4.1's native decode kernels.
///
/// Every kernel here is a port of the kernel the MLX path runs for the same
/// step, kept because it is the fastest form at hand: splitting K and fewer
/// row groups both lost for Qwen4's expert products
/// (`tasks/done/2026-12/2026-12-13-qwen4-native-expert-split-k.md`).
/// MLX's bits are not the goal (`DECISIONS.md`, entry 5). Having the same
/// arithmetic in the same order, compiled with MLX's own options
/// (``NativeMetalRuntime``), they happen to write the same bits, and the tests
/// hold that while it is so:
///
/// - `v41n_fp8_act_quant_32`: `DeepSeekV41MetalKernels`'
///   `v41_fp8_act_quant_dequant_32`, the block-32 E4M3 round trip of the
///   activation before the routed experts' first GEMM.
/// - `v41n_mxfp4_qmv_fast` and `v41n_mxfp4_qmv`: MLX 0.31.4's
///   `fp_qmv_fast_impl` and `fp_qmv_impl` (`fp_quantized.h`) for MXFP4 with
///   group 32, which `gather_qmv` runs for one token's expert products: the
///   fast form when the output rows are a multiple of 8 and the input a
///   multiple of 512, the general form otherwise. Same lanes, same 16 or 8
///   values a lane, same per-group `scale * accum`, same `simd_sum`.
/// - `v41n_moe_swiglu_fp8_quant_32`: `DeepSeekV41MetalKernels`'
///   `v41_moe_swiglu_fp8_quant_32` with a routing weight and the FP8 round
///   trip, which is how the product path runs it.
/// - `v41n_sum_slots`: MLX's `col_reduce_small` for a sum over at most 31
///   slots: each slot's value plus zero, then folded in slot order.
///
/// Products of an E2M1 value and a bfloat16 activation are exact in float32,
/// and every scale is a power of two, so whether the compiler contracts a
/// multiply into an add cannot move a bit either; the additions, whose order
/// is fixed above, are the only rounding points.
enum DeepSeekV41NativeKernels {
    static let source = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        using namespace metal;

        inline float v41_round_e4m3_rne_nonneg(float mag) {
            uint b = as_type<uint>(mag);
            if (b >= 0x7F800000u) {
                return mag;
            }
            if (b >= 0x3C800000u) {
                uint kept_lsb = (b >> 20) & 1u;
                uint rounded = ((b + kept_lsb) + 0x0007FFFFu) & 0xFFF00000u;
                return as_type<float>(rounded);
            }
            if (b <= 0x3A800000u) {
                return 0.0f;
            }
            uint exp_bits = b >> 23;
            uint sig = (b & 0x007FFFFFu) | 0x00800000u;
            uint shift = 141u - exp_bits;
            uint q = sig >> shift;
            uint rem = sig & ((1u << shift) - 1u);
            uint half_step = 1u << (shift - 1u);
            if (rem > half_step || (rem == half_step && (q & 1u) != 0u)) {
                q += 1u;
            }
            return float(q) * 0x1p-9f;
        }

        // The block-32 E4M3FN / UE8M0 round trip of one value, `xf` being this
        // lane's value of the simdgroup's block.
        inline float v41n_fp8_round_block32(float xf) {
            const float amax = simd_max(metal::abs(xf));
            const float floored = (amax > 1e-4f) ? amax : 1e-4f;
            const uint fbits = as_type<uint>(floored);
            const uint fexp = (fbits >> 23) & 0xFFu;
            const uint fmant = fbits & 0x007FFFFFu;
            const uint scale_exp = fexp - ((fmant > 0x00600000u) ? 7u : 8u);
            const float scale = as_type<float>(scale_exp << 23);
            const float inv_scale = as_type<float>((254u - scale_exp) << 23);
            const float norm = xf * inv_scale;
            const float mag = metal::min(metal::abs(norm), 448.0f);
            float q_mag = v41_round_e4m3_rne_nonneg(mag);
            q_mag = metal::min(q_mag, 448.0f);
            const float sgn = (xf > 0.0f) ? 1.0f : ((xf < 0.0f) ? -1.0f : 0.0f);
            return sgn * q_mag * scale;
        }

        // x: [num_blocks * 32]; one simdgroup a block, four a threadgroup.
        kernel void v41n_fp8_act_quant_32(
            device const bfloat* x [[buffer(0)]],
            device bfloat* out [[buffer(1)]],
            constant uint& num_blocks [[buffer(2)]],
            uint3 tg [[threadgroup_position_in_grid]],
            uint simd_gid [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint block = tg.y * 4u + simd_gid;
            if (block >= num_blocks) return;
            const uint idx = block * 32u + lane;
            const float xf = float(x[idx]);
            if (simd_any(isnan(xf) || isinf(xf))) {
                out[idx] = bfloat(NAN);
                return;
            }
            out[idx] = bfloat(v41n_fp8_round_block32(xf));
        }

        // MLX's fp8_e8m0 -> float.
        inline float v41n_e8m0(uchar bits) {
            uint out = (bits == 0 ? 0x400000u : (uint(ushort(bits)) << 23));
            return as_type<float>(out);
        }

        // MLX's fp4_e2m1 -> float, reading the low nibble of `x`.
        inline float v41n_fp4(ushort x) {
            const uchar bits = uchar(x);
            half converted = as_type<half>(ushort((bits & 7) << 9));
            converted *= 16384.0;
            return static_cast<float>(bits & 8 ? -converted : converted);
        }

        template <int values_per_thread>
        inline float v41n_qdot(const device uchar* w, const thread float* x_thread, float scale) {
            float accum = 0;
            const device ushort* ws = (const device ushort*)w;
            for (int i = 0; i < (values_per_thread / 4); i++) {
                accum +=
                    (x_thread[4 * i] * v41n_fp4(ws[i]) +
                     x_thread[4 * i + 1] * v41n_fp4(ws[i] >> 4) +
                     x_thread[4 * i + 2] * v41n_fp4(ws[i] >> 8) +
                     x_thread[4 * i + 3] * v41n_fp4(ws[i] >> 12));
            }
            return scale * accum;
        }

        template <int values_per_thread>
        inline float v41n_qdot_safe(
            const device uchar* w, const thread float* x_thread, float scale, int n)
        {
            float accum = 0;
            const device ushort* ws = (const device ushort*)w;
            for (int i = 0; i < (n / 4); i++) {
                accum +=
                    (x_thread[4 * i] * v41n_fp4(ws[i]) +
                     x_thread[4 * i + 1] * v41n_fp4(ws[i] >> 4) +
                     x_thread[4 * i + 2] * v41n_fp4(ws[i] >> 8) +
                     x_thread[4 * i + 3] * v41n_fp4(ws[i] >> 12));
            }
            return scale * accum;
        }

        // y[out_vec_size] = W[out_vec_size, in_vec_size] x, W MXFP4 (group 32)
        // as `packed` rows of in_vec_size / 2 bytes and `scales` rows of
        // in_vec_size / 32. Needs out_vec_size % 8 == 0 and in_vec_size % 512
        // == 0. Threadgroups (1, out_vec_size / 8), threads (32, 2).
        template <typename T>
        METAL_FUNC void v41n_mxfp4_qmv_fast_impl(
            const device uchar* w,
            const device uchar* scales,
            const device bfloat* x,
            device T* y,
            const int in_vec_size,
            const int out_vec_size,
            uint3 tid,
            uint simd_gid,
            uint simd_lid)
        {
            constexpr int packs_per_thread = 2;
            constexpr int num_simdgroups = 2;
            constexpr int results_per_simdgroup = 4;
            constexpr int pack_factor = 8;
            constexpr int bytes_per_pack = 4;
            constexpr int values_per_thread = pack_factor * packs_per_thread;
            constexpr int block_size = values_per_thread * 32;
            constexpr int scale_step_per_thread = 32 / values_per_thread;

            const device uchar* ws = w;
            thread float x_thread[values_per_thread];
            thread float result[results_per_simdgroup] = {0};

            const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
            const int in_vec_size_g = in_vec_size / 32;
            const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
                simd_gid * results_per_simdgroup;

            ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
            scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
            x += tid.x * in_vec_size + simd_lid * values_per_thread;
            y += tid.x * out_vec_size + out_row;

            for (int k = 0; k < in_vec_size; k += block_size) {
                for (int i = 0; i < values_per_thread; i++) {
                    x_thread[i] = x[i];
                }
                for (int row = 0; row < results_per_simdgroup; row++) {
                    auto wl = (const device uchar*)(ws + row * in_vec_size_w);
                    const device uchar* sl = scales + row * in_vec_size_g;
                    float s = v41n_e8m0(sl[0]);
                    result[row] += v41n_qdot<values_per_thread>(wl, x_thread, s);
                }
                ws += block_size * bytes_per_pack / pack_factor;
                scales += block_size / 32;
                x += block_size;
            }

            for (int row = 0; row < results_per_simdgroup; row++) {
                result[row] = simd_sum(result[row]);
                if (simd_lid == 0) {
                    y[row] = static_cast<T>(result[row]);
                }
            }
        }

        // The general form: out_vec_size >= 8, in_vec_size % 32 == 0.
        // Threadgroups (1, ceil(out_vec_size / 8)), threads (32, 2).
        template <typename T>
        METAL_FUNC void v41n_mxfp4_qmv_impl(
            const device uchar* w,
            const device uchar* scales,
            const device bfloat* x,
            device T* y,
            const int in_vec_size,
            const int out_vec_size,
            uint3 tid,
            uint simd_gid,
            uint simd_lid)
        {
            constexpr int num_simdgroups = 2;
            constexpr int results_per_simdgroup = 4;
            constexpr int packs_per_thread = 1;
            constexpr int pack_factor = 8;
            constexpr int bytes_per_pack = 4;
            constexpr int values_per_thread = pack_factor * packs_per_thread;
            constexpr int block_size = values_per_thread * 32;
            constexpr int scale_step_per_thread = 32 / values_per_thread;

            const device uchar* ws = w;
            thread float x_thread[values_per_thread];
            thread float result[results_per_simdgroup] = {0};

            const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
            const int in_vec_size_g = in_vec_size / 32;
            const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
                simd_gid * results_per_simdgroup;
            const int used_out_row = min(out_vec_size - results_per_simdgroup, out_row);

            if (out_row >= out_vec_size) {
                return;
            }

            ws += used_out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
            scales += used_out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
            x += tid.x * in_vec_size + simd_lid * values_per_thread;
            y += tid.x * out_vec_size + used_out_row;

            int k = 0;
            for (; k < in_vec_size - block_size; k += block_size) {
                for (int i = 0; i < values_per_thread; i++) {
                    x_thread[i] = x[i];
                }
                for (int row = 0; row < results_per_simdgroup; row++) {
                    auto wl = (const device uchar*)(ws + row * in_vec_size_w);
                    const device uchar* sl = scales + row * in_vec_size_g;
                    float s = v41n_e8m0(sl[0]);
                    result[row] += v41n_qdot<values_per_thread>(wl, x_thread, s);
                }
                ws += block_size * bytes_per_pack / pack_factor;
                scales += block_size / 32;
                x += block_size;
            }
            const int remaining = clamp(
                static_cast<int>(in_vec_size - k - simd_lid * values_per_thread),
                0,
                values_per_thread);
            if (remaining > 0) {
                for (int i = 0; i < remaining; i++) {
                    x_thread[i] = x[i];
                }
                for (int i = remaining; i < values_per_thread; i++) {
                    x_thread[i] = 0;
                }
                for (int row = 0; row < results_per_simdgroup; row++) {
                    auto wl = (const device uchar*)(ws + row * in_vec_size_w);
                    const device uchar* sl = scales + row * in_vec_size_g;
                    float s = v41n_e8m0(sl[0]);
                    result[row] += v41n_qdot_safe<values_per_thread>(wl, x_thread, s, remaining);
                }
            }
            for (int row = 0; row < results_per_simdgroup; row++) {
                result[row] = simd_sum(result[row]);
                if (simd_lid == 0) {
                    y[row] = static_cast<T>(result[row]);
                }
            }
        }

        // The decode path's forms write bfloat16, as MLX's do for a bfloat16
        // activation. The `_f32` forms are the same kernels writing the
        // float32 sum unrounded: the check-1 form, never on the decode path.
        #define V41N_QMV_KERNEL(name, impl, T)                                  \\
            kernel void name(                                                   \\
                device const uchar* w [[buffer(0)]],                            \\
                device const uchar* scales [[buffer(1)]],                       \\
                device const bfloat* x [[buffer(2)]],                           \\
                device T* y [[buffer(3)]],                                      \\
                constant int& in_vec_size [[buffer(4)]],                        \\
                constant int& out_vec_size [[buffer(5)]],                       \\
                uint3 tid [[threadgroup_position_in_grid]],                     \\
                uint simd_gid [[simdgroup_index_in_threadgroup]],               \\
                uint simd_lid [[thread_index_in_simdgroup]])                    \\
            {                                                                   \\
                impl<T>(w, scales, x, y, in_vec_size, out_vec_size, tid,        \\
                        simd_gid, simd_lid);                                    \\
            }

        V41N_QMV_KERNEL(v41n_mxfp4_qmv_fast, v41n_mxfp4_qmv_fast_impl, bfloat)
        V41N_QMV_KERNEL(v41n_mxfp4_qmv_fast_f32, v41n_mxfp4_qmv_fast_impl, float)
        V41N_QMV_KERNEL(v41n_mxfp4_qmv, v41n_mxfp4_qmv_impl, bfloat)
        V41N_QMV_KERNEL(v41n_mxfp4_qmv_f32, v41n_mxfp4_qmv_impl, float)

        // One routed slot: gate and up of `rows` x `width` (bfloat16 products),
        // clamped, SwiGLU, times the routing weight, rounded to bfloat16 and
        // round-tripped through block-32 E4M3. One simdgroup a block of 32.
        kernel void v41n_moe_swiglu_fp8_quant_32(
            device const bfloat* gate [[buffer(0)]],
            device const bfloat* up [[buffer(1)]],
            device bfloat* out [[buffer(2)]],
            constant float& routing_weight [[buffer(3)]],
            constant float& swiglu_limit [[buffer(4)]],
            constant uint& num_blocks [[buffer(5)]],
            uint3 tg [[threadgroup_position_in_grid]],
            uint simd_gid [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint block = tg.y * 4u + simd_gid;
            if (block >= num_blocks) return;
            const uint idx = block * 32u + lane;

            float g = float(gate[idx]);
            float u = float(up[idx]);
            if (swiglu_limit > 0.0f) {
                g = (g > swiglu_limit) ? swiglu_limit : g;
                u = metal::clamp(u, -swiglu_limit, swiglu_limit);
            }
            const float sy = metal::precise::divide(
                1.0f, 1.0f + metal::precise::exp(-metal::abs(g)));
            const float sig = (g < 0.0f) ? (1.0f - sy) : sy;
            float h = (g * sig) * u;
            h *= routing_weight;

            const float xf = float(bfloat(h));
            if (simd_any(isnan(xf) || isinf(xf))) {
                out[idx] = bfloat(NAN);
                return;
            }
            out[idx] = bfloat(v41n_fp8_round_block32(xf));
        }

        // out[c] = sum over slots of float(y[s][c]), as MLX's col_reduce_small
        // folds a column of fewer than 32: each value plus zero, then slot 0
        // first and every later slot added to the running total.
        kernel void v41n_sum_slots(
            device const bfloat* y [[buffer(0)]],
            device float* out [[buffer(1)]],
            constant uint& width [[buffer(2)]],
            constant uint& slots [[buffer(3)]],
            uint c [[thread_position_in_grid]])
        {
            if (c >= width) return;
            float total = static_cast<float>(y[c]) + 0.0f;
            for (uint s = 1; s < slots; s++) {
                total = (static_cast<float>(y[s * width + c]) + 0.0f) + total;
            }
            out[c] = total;
        }
        """
}

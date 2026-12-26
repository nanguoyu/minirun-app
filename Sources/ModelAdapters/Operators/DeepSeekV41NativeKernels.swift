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

        // Vectorized 8-nibble MXFP4 (E2M1) decode via packed `half2` bitwise
        // unpack (`uint` 32-bit load): pairs `(n0, n4)`, `(n1, n5)`, `(n2, n6)`,
        // `(n3, n7)` share identical bit-shift offsets into `half2`, yielding
        // bit-identical float32 values for all 16 codes (including `-0.0` at
        // code `8`) and preserving the exact left-to-right 4-term summation AST.
        template <int values_per_thread>
        inline float v41n_qdot(const device uchar* w, const thread float* x_thread, float scale) {
            float accum = 0;
            const device uint* wu = (const device uint*)w;
            for (int i = 0; i < (values_per_thread / 8); i++) {
                const uint p = wu[i];
                const uint h04 = ((p & 0x00070007u) << 9) | ((p & 0x00080008u) << 12);
                const uint h15 = ((p & 0x00700070u) << 5) | ((p & 0x00800080u) << 8);
                const uint h26 = ((p & 0x07000700u) << 1) | ((p & 0x08000800u) << 4);
                const uint h37 = ((p & 0x70007000u) >> 3) | (p & 0x80008000u);
                const float2 f04 = float2(as_type<half2>(h04) * half2(16384.0h));
                const float2 f15 = float2(as_type<half2>(h15) * half2(16384.0h));
                const float2 f26 = float2(as_type<half2>(h26) * half2(16384.0h));
                const float2 f37 = float2(as_type<half2>(h37) * half2(16384.0h));
                accum +=
                    (x_thread[8 * i + 0] * f04.x +
                     x_thread[8 * i + 1] * f15.x +
                     x_thread[8 * i + 2] * f26.x +
                     x_thread[8 * i + 3] * f37.x);
                accum +=
                    (x_thread[8 * i + 4] * f04.y +
                     x_thread[8 * i + 5] * f15.y +
                     x_thread[8 * i + 6] * f26.y +
                     x_thread[8 * i + 7] * f37.y);
            }
            return scale * accum;
        }

        template <int values_per_thread>
        inline float v41n_qdot_safe(
            const device uchar* w, const thread float* x_thread, float scale, int n)
        {
            float accum = 0;
            const int full = n / 8;
            const device uint* wu = (const device uint*)w;
            for (int i = 0; i < full; i++) {
                const uint p = wu[i];
                const uint h04 = ((p & 0x00070007u) << 9) | ((p & 0x00080008u) << 12);
                const uint h15 = ((p & 0x00700070u) << 5) | ((p & 0x00800080u) << 8);
                const uint h26 = ((p & 0x07000700u) << 1) | ((p & 0x08000800u) << 4);
                const uint h37 = ((p & 0x70007000u) >> 3) | (p & 0x80008000u);
                const float2 f04 = float2(as_type<half2>(h04) * half2(16384.0h));
                const float2 f15 = float2(as_type<half2>(h15) * half2(16384.0h));
                const float2 f26 = float2(as_type<half2>(h26) * half2(16384.0h));
                const float2 f37 = float2(as_type<half2>(h37) * half2(16384.0h));
                accum +=
                    (x_thread[8 * i + 0] * f04.x +
                     x_thread[8 * i + 1] * f15.x +
                     x_thread[8 * i + 2] * f26.x +
                     x_thread[8 * i + 3] * f37.x);
                accum +=
                    (x_thread[8 * i + 4] * f04.y +
                     x_thread[8 * i + 5] * f15.y +
                     x_thread[8 * i + 6] * f26.y +
                     x_thread[8 * i + 7] * f37.y);
            }
            if ((n - full * 8) >= 4) {
                const uint p = uint(((const device ushort*)w)[2 * full]);
                const uint h02 = ((p & 0x0007u) << 9) | ((p & 0x0008u) << 12) |
                    ((p & 0x0700u) << 17) | ((p & 0x0800u) << 20);
                const uint h13 = ((p & 0x0070u) << 5) | ((p & 0x0080u) << 8) |
                    ((p & 0x7000u) << 13) | ((p & 0x8000u) << 16);
                const float2 f02 = float2(as_type<half2>(h02) * half2(16384.0h));
                const float2 f13 = float2(as_type<half2>(h13) * half2(16384.0h));
                const int base = 8 * full;
                accum +=
                    (x_thread[base + 0] * f02.x +
                     x_thread[base + 1] * f13.x +
                     x_thread[base + 2] * f02.y +
                     x_thread[base + 3] * f13.y);
            }
            return scale * accum;
        }

        // Vectorized 16-byte `bfloat` activation load (8 values per `uint4`,
        // exact bit-for-bit widening to float32).
        template <int values_per_thread>
        inline void v41n_load_x(const device bfloat* x, thread float* x_thread) {
            const device uint4* xv = (const device uint4*)x;
            for (int i = 0; i < (values_per_thread / 8); i++) {
                const uint4 q = xv[i];
                x_thread[8 * i + 0] = as_type<float>(q.x << 16);
                x_thread[8 * i + 1] = as_type<float>(q.x & 0xFFFF0000u);
                x_thread[8 * i + 2] = as_type<float>(q.y << 16);
                x_thread[8 * i + 3] = as_type<float>(q.y & 0xFFFF0000u);
                x_thread[8 * i + 4] = as_type<float>(q.z << 16);
                x_thread[8 * i + 5] = as_type<float>(q.z & 0xFFFF0000u);
                x_thread[8 * i + 6] = as_type<float>(q.w << 16);
                x_thread[8 * i + 7] = as_type<float>(q.w & 0xFFFF0000u);
            }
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
                v41n_load_x<values_per_thread>(x, x_thread);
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
                v41n_load_x<values_per_thread>(x, x_thread);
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

        struct v41n_qmv_unit {
            ulong packed_offset;
            ulong scale_offset;
            uint slot;
            uint pad;
        };

        struct v41n_swiglu_unit {
            uint slot;
            float weight;
        };

        // Batched MXFP4 product over shared slab buffers: `grid.z` selects the
        // unit descriptor, which gives 64-bit byte offsets into `w_base` and
        // `scales_base` and the destination `slot`. Arithmetic and reduction
        // order are identical to `v41n_mxfp4_qmv[_fast]_impl` (0 bit diffs).
        #define V41N_QMV_BATCHED_KERNEL(name, impl, T)                          \\
            kernel void name(                                                   \\
                device const uchar* w_base [[buffer(0)]],                       \\
                device const uchar* scales_base [[buffer(1)]],                  \\
                device const bfloat* x_base [[buffer(2)]],                      \\
                device T* y_base [[buffer(3)]],                                 \\
                constant v41n_qmv_unit* units [[buffer(4)]],                    \\
                constant int& in_vec_size [[buffer(5)]],                        \\
                constant int& out_vec_size [[buffer(6)]],                       \\
                constant uint& x_slot_stride [[buffer(7)]],                     \\
                uint3 tid [[threadgroup_position_in_grid]],                     \\
                uint simd_gid [[simdgroup_index_in_threadgroup]],               \\
                uint simd_lid [[thread_index_in_simdgroup]])                    \\
            {                                                                   \\
                const v41n_qmv_unit u = units[tid.z];                           \\
                const device uchar* w = w_base + u.packed_offset;               \\
                const device uchar* scales = scales_base + u.scale_offset;      \\
                const device bfloat* x = x_base + (x_slot_stride != 0u          \\
                    ? ulong(u.slot) * ulong(x_slot_stride) : 0ul);              \\
                device T* y = y_base + ulong(u.slot) * ulong(out_vec_size);     \\
                impl<T>(w, scales, x, y, in_vec_size, out_vec_size,             \\
                        uint3(0u, tid.y, 0u), simd_gid, simd_lid);              \\
            }

        V41N_QMV_BATCHED_KERNEL(v41n_mxfp4_qmv_fast_batched, v41n_mxfp4_qmv_fast_impl, bfloat)
        V41N_QMV_BATCHED_KERNEL(v41n_mxfp4_qmv_batched, v41n_mxfp4_qmv_impl, bfloat)

        struct v41n_indirect_qmv_params {
            ulong packed_base_offset;
            ulong packed_slot_stride;
            ulong scale_base_offset;
            ulong scale_slot_stride;
            int in_vec_size;
            int out_vec_size;
            uint x_slot_stride;
            uint expert_count;
        };

        // GPU-indirect MXFP4 product over a full-bank direct-mapped layer slab
        // (`slot == expert`). `grid.z` selects the routed slot `0..<k`, reads
        // `selected_experts[slot]` written by `v41c_router_topk_select`, indexes
        // into `w_base`/`scales_base` using 64-bit byte offsets, and runs the
        // identical `v41n_mxfp4_qmv[_fast]_impl` arithmetic (0 bit diffs).
        #define V41N_QMV_INDIRECT_KERNEL(name, impl, T)                         \\
            kernel void name(                                                   \\
                device const uchar* w_base [[buffer(0)]],                       \\
                device const uchar* scales_base [[buffer(1)]],                  \\
                device const bfloat* x_base [[buffer(2)]],                      \\
                device T* y_base [[buffer(3)]],                                 \\
                device const uint* selected_experts [[buffer(4)]],              \\
                constant v41n_indirect_qmv_params& p [[buffer(5)]],             \\
                uint3 tid [[threadgroup_position_in_grid]],                     \\
                uint simd_gid [[simdgroup_index_in_threadgroup]],               \\
                uint simd_lid [[thread_index_in_simdgroup]])                    \\
            {                                                                   \\
                const uint slot = tid.z;                                        \\
                const uint raw_id = selected_experts[slot];                     \\
                const uint expert_id = (raw_id < p.expert_count) ? raw_id : 0u; \\
                const device uchar* w = w_base + p.packed_base_offset           \\
                    + ulong(expert_id) * p.packed_slot_stride;                  \\
                const device uchar* scales = scales_base + p.scale_base_offset  \\
                    + ulong(expert_id) * p.scale_slot_stride;                   \\
                const device bfloat* x = x_base + (p.x_slot_stride != 0u        \\
                    ? ulong(slot) * ulong(p.x_slot_stride) : 0ul);              \\
                device T* y = y_base + ulong(slot) * ulong(p.out_vec_size);     \\
                impl<T>(w, scales, x, y, p.in_vec_size, p.out_vec_size,         \\
                        uint3(0u, tid.y, 0u), simd_gid, simd_lid);              \\
            }

        V41N_QMV_INDIRECT_KERNEL(v41n_mxfp4_qmv_fast_indirect, v41n_mxfp4_qmv_fast_impl, bfloat)
        V41N_QMV_INDIRECT_KERNEL(v41n_mxfp4_qmv_indirect, v41n_mxfp4_qmv_impl, bfloat)

        // GPU-indirect SwiGLU + block-32 E4M3 round trip over `grid.z` slots,
        // reading routing weights directly from `selected_weights[slot]` written
        // by `v41c_router_topk_select` (0 bit diffs vs per-slot kernel).
        kernel void v41n_moe_swiglu_fp8_quant_32_indirect(
            device const bfloat* gate [[buffer(0)]],
            device const bfloat* up [[buffer(1)]],
            device bfloat* out [[buffer(2)]],
            device const float* selected_weights [[buffer(3)]],
            constant float& swiglu_limit [[buffer(4)]],
            constant uint& num_blocks [[buffer(5)]],
            uint3 tg [[threadgroup_position_in_grid]],
            uint simd_gid [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint block = tg.y * 4u + simd_gid;
            if (block >= num_blocks) return;
            const uint slot = tg.z;
            const uint idx = slot * (num_blocks * 32u) + block * 32u + lane;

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
            h *= selected_weights[slot];

            const float xf = float(bfloat(h));
            if (simd_any(isnan(xf) || isinf(xf))) {
                out[idx] = bfloat(NAN);
                return;
            }
            out[idx] = bfloat(v41n_fp8_round_block32(xf));
        }

        // Batched SwiGLU + block-32 E4M3 round trip over `grid.z` slots.
        kernel void v41n_moe_swiglu_fp8_quant_32_batched(
            device const bfloat* gate [[buffer(0)]],
            device const bfloat* up [[buffer(1)]],
            device bfloat* out [[buffer(2)]],
            constant v41n_swiglu_unit* units [[buffer(3)]],
            constant float& swiglu_limit [[buffer(4)]],
            constant uint& num_blocks [[buffer(5)]],
            uint3 tg [[threadgroup_position_in_grid]],
            uint simd_gid [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint block = tg.y * 4u + simd_gid;
            if (block >= num_blocks) return;
            const v41n_swiglu_unit u_desc = units[tg.z];
            const uint idx = u_desc.slot * (num_blocks * 32u) + block * 32u + lane;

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
            h *= u_desc.weight;

            const float xf = float(bfloat(h));
            if (simd_any(isnan(xf) || isinf(xf))) {
                out[idx] = bfloat(NAN);
                return;
            }
            out[idx] = bfloat(v41n_fp8_round_block32(xf));
        }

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

    /// Multi-row (`K in 2...4`) GPU-indirect routed-expert verify kernels,
    /// compiled lazily ONLY when full-residency verify activates (`0` compile
    /// overhead on streamed `width < expertCount` runs).
    static let verifySource = source + """

        struct v41n_indirect_qmv_rows_params {
            ulong packed_base_offset;
            ulong packed_slot_stride;
            ulong scale_base_offset;
            ulong scale_slot_stride;
            int in_vec_size;
            int out_vec_size;
            uint x_slot_stride;
            uint x_row_stride;
            uint slots_per_row;
            uint expert_count;
        };

        // Multi-row GPU-indirect MXFP4 product across `K * slots_per_row` slots
        // in one dispatch (`grid.z = total_slots`). For `gate`/`up`,
        // `x_slot_stride == 0` and each slot reads its token row
        // `slot / slots_per_row` at stride `x_row_stride`; for `down`,
        // `x_slot_stride == intermediate` reads per-slot SwiGLU output.
        // Identical arithmetic to `v41n_mxfp4_qmv[_fast]_impl` (0 bit diffs).
        #define V41N_QMV_INDIRECT_ROWS_KERNEL(name, impl, T)                    \\
            kernel void name(                                                   \\
                device const uchar* w_base [[buffer(0)]],                       \\
                device const uchar* scales_base [[buffer(1)]],                  \\
                device const bfloat* x_base [[buffer(2)]],                      \\
                device T* y_base [[buffer(3)]],                                 \\
                device const uint* selected_experts [[buffer(4)]],              \\
                constant v41n_indirect_qmv_rows_params& p [[buffer(5)]],        \\
                uint3 tid [[threadgroup_position_in_grid]],                     \\
                uint simd_gid [[simdgroup_index_in_threadgroup]],               \\
                uint simd_lid [[thread_index_in_simdgroup]])                    \\
            {                                                                   \\
                const uint slot = tid.z;                                        \\
                const uint raw_id = selected_experts[slot];                     \\
                const uint expert_id = (raw_id < p.expert_count) ? raw_id : 0u; \\
                const device uchar* w = w_base + p.packed_base_offset           \\
                    + ulong(expert_id) * p.packed_slot_stride;                  \\
                const device uchar* scales = scales_base + p.scale_base_offset  \\
                    + ulong(expert_id) * p.scale_slot_stride;                   \\
                const ulong x_off = (p.x_slot_stride != 0u)                     \\
                    ? ulong(slot) * ulong(p.x_slot_stride)                      \\
                    : ulong(slot / p.slots_per_row) * ulong(p.x_row_stride);    \\
                const device bfloat* x = x_base + x_off;                        \\
                device T* y = y_base + ulong(slot) * ulong(p.out_vec_size);     \\
                impl<T>(w, scales, x, y, p.in_vec_size, p.out_vec_size,         \\
                        uint3(0u, tid.y, 0u), simd_gid, simd_lid);              \\
            }

        V41N_QMV_INDIRECT_ROWS_KERNEL(v41n_mxfp4_qmv_fast_indirect_rows, v41n_mxfp4_qmv_fast_impl, bfloat)
        V41N_QMV_INDIRECT_ROWS_KERNEL(v41n_mxfp4_qmv_indirect_rows, v41n_mxfp4_qmv_impl, bfloat)

        // Multi-row slot sum: for each token row `gid.y`, folds slots
        // `0..<slots_per_row` in exact `v41n_sum_slots` order (0 bit diffs).
        kernel void v41n_sum_slots_rows(
            device const bfloat* y [[buffer(0)]],
            device float* out [[buffer(1)]],
            constant uint& width [[buffer(2)]],
            constant uint& slots_per_row [[buffer(3)]],
            uint2 gid [[thread_position_in_grid]])
        {
            const uint c = gid.x;
            const uint row = gid.y;
            if (c >= width) return;
            const ulong base = ulong(row) * ulong(slots_per_row) * ulong(width) + ulong(c);
            float total = static_cast<float>(y[base]) + 0.0f;
            for (uint s = 1; s < slots_per_row; s++) {
                total = (static_cast<float>(y[base + ulong(s) * ulong(width)]) + 0.0f) + total;
            }
            out[ulong(row) * ulong(width) + ulong(c)] = total;
        }
        """
}

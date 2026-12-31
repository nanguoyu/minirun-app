import Foundation

/// The Metal source of ``Qwen4NativeLayer``: one Qwen4 decoder layer for one
/// decode token in one compute encoder, thirteen dispatches for a Gated
/// DeltaNet layer and fifteen for a sparse-attention one.
///
/// | dispatch | what it computes |
/// | --- | --- |
/// | `q4n_stream_norms` | a stream a threadgroup: the stream's inverse root mean square and the stream normalised, the mixer's grouped RMSNorm |
/// | `q4n_mixer_down` | the attention mixer's down and inject rows of the normed streams, each matrix read where the loader put it; `silu(down / S)` of the down rows |
/// | `q4n_mixer_up` | the up rows of every stream, their sigmoid times the normed streams, the mean over streams |
/// | `q4n_gdn_in` | the `[qkv, z, b, a]` projection (one merged matrix or four), with the causal convolution and SiLU, `z`, `beta` and the decay in its epilogue, and the next convolution state |
/// | `q4n_gdn_recurrence` | the q and k l2 norms, one step of the gated delta rule for a value head, the next recurrent state, the gated RMSNorm |
/// | `q4n_out_update` | the out projection, then every stream plus its inject weight times the branch |
/// | `q4n_qsa_in` | a sparse-attention layer instead of the two Gated DeltaNet kernels: the `[q_proj, k_proj, v_proj, index_qk_proj]` projection (one merged matrix or four) |
/// | `q4n_qsa_prep` | `q_norm` and RoPE of every query head; `k_norm` and RoPE of every key head, the position's key and value; its raw indexer key, and the group key when the position completes a group |
/// | `q4n_qsa_attend` | float32 attention of a key-value head's query heads over one of at most 64 chunks of the positions, read from the cache's own arrays, MLX's `sdpa_vector` update |
/// | `q4n_qsa_combine` | the chunks combined, the output rounded to BF16 and times the sigmoid of its gate; then `q4n_out_update` with `o_proj` |
/// | `q4n_stream_norms`, `q4n_mixer_down`, `q4n_mixer_up` | the MLP mixer, as above |
/// | `q4n_router_shared` | the router's logits (BF16, not quantised), the shared expert's gate and up with `silu(gate) * up`, the shared expert's scalar gate |
/// | `q4n_route_top_k` | the softmax over the logits, the top `k` (ties to the lower id) and their weights, in one simdgroup |
/// | `q4n_experts_gate_up` | the routed experts' gate and up with `silu(gate) * up`, each expert's rows found by the id the routing wrote |
/// | `q4n_experts_down_update` | every routed expert's down and the shared expert's down, their weighted sum, and the residual update |
/// | `q4n_experts_down_part`, `q4n_experts_down_finish` | over a held pool, `q4n_experts_down_update` in two dispatches: the down rows of the experts that hit and the shared expert's while the missed experts are read, then the missed ones', the sum and the update (``Qwen4NativeLayer/encodeHeldHits(_:routed:partials:)``) |
///
/// The sparse-attention kernels cover a position below the first selecting
/// one, where every key is attended and the indexer is not evaluated.
///
/// No value crosses to the host inside the layer: the routing writes the
/// expert ids to a buffer the expert kernels index the resident stacks by.
///
/// Every rounding to BF16 is where MLX's operators round (`Qwen4GatedResidual`,
/// `Qwen4GatedDeltaNet`, `Qwen4Router`, `Qwen4MoE` and the kernels of
/// `Qwen4MetalKernels`), so the layer computes the same expression as the
/// decode pass; the order of some sums differs (a product's split over `K`,
/// the RMSNorm's partial sums, the router's dense product).
///
/// `q4n_load_vector`, `q4n_qdot`, the pack helpers and the block walk of
/// `q4n_rows` are MLX's `load_vector`, `qdot`, `get_pack_factor`,
/// `get_bytes_per_pack` and `qmv_fast_impl` (`mlx/backend/metal/kernels/quantized.h`
/// at mlx-swift 0.31.4, MLX 0.31.1), with the input pointer's address space
/// made a template parameter and the branches for widths other than 4 and 8
/// left out; `q4n_log1p` is MLX's `log1p` (`utils.h`). The softmax follows
/// MLX's `softmax_single_row` (`softmax.h`) and the sigmoid MLX's `Sigmoid`
/// (`unary_ops.h`), and the attention's running update MLX's `sdpa_vector`
/// (`sdpa_vector.h`). Those parts are MLX's, under its licence:
///
/// MIT License
///
/// Copyright © 2023 Apple Inc.
///
/// Permission is hereby granted, free of charge, to any person obtaining a
/// copy of this software and associated documentation files (the
/// "Software"), to deal in the Software without restriction, including
/// without limitation the rights to use, copy, modify, merge, publish,
/// distribute, sublicense, and/or sell copies of the Software, and to
/// permit persons to whom the Software is furnished to do so, subject to
/// the following conditions:
///
/// The above copyright notice and this permission notice shall be included
/// in all copies or substantial portions of the Software.
///
/// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
/// OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
/// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
/// IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
/// CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
/// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
/// SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
enum Qwen4NativeLayerKernels {
    /// The kernels' names, in dispatch order of one layer (the two mixers
    /// share theirs).
    static let names = [
        "q4n_stream_norms", "q4n_mixer_down", "q4n_mixer_up", "q4n_gdn_in", "q4n_gdn_recurrence", "q4n_out_update",
        "q4n_router_shared", "q4n_route_top_k", "q4n_experts_gate_up", "q4n_experts_down_update",
        "q4n_qsa_in", "q4n_qsa_prep", "q4n_qsa_attend", "q4n_qsa_combine",
        "q4n_qsa_idx_prep", "q4n_qsa_idx_score", "q4n_qsa_idx_select", "q4n_qsa_attend_sparse",
        "q4n_resolve_expert_slots", "q4n_resolve_expert_slots_rows",
    ]

    /// The parameter block every kernel reads; ``Qwen4NativeLayer/Parameters``
    /// is its Swift twin, field for field.
    static let source = """
        #include <metal_stdlib>
        using namespace metal;

        // The activations' type: BF16 as shipped; float32 under Q4N_F32, a
        // test-only build of the same code that rounds no activation.
        #if defined(Q4N_F32) && Q4N_F32
        typedef float q4n_act;
        typedef float q4n_exp_h;
        typedef float2 q4n_exp_h2;
        typedef float4 q4n_exp_h4;
        #else
        typedef bfloat q4n_act;
        typedef half q4n_exp_h;
        typedef half2 q4n_exp_h2;
        typedef half4 q4n_exp_h4;
        #endif

        // 3-bit and 4-bit expert unpack path:
        //   0 = pure FP32 (default on Apple7/8, bit-identical)
        //   1 = heterogeneous FP32 + FP16 half2 dual-issue (Apple9)
        //   2 = pure FP16 half2 (Apple10)
        #ifndef Q4N_EXPERT_FP16
        #define Q4N_EXPERT_FP16 0
        #endif

        struct Q4NParams {
          int D; int S; int L; int mixRows; int mixBits; int mixGS; int upBits; int upGS;
          int normMode; float eps;
          int convC; int vDim; int Hk; int Hv; int Dk; int Dv; int ck; int inRows;
          int inBits; int inGS; int outBits; int outGS;
          float l2eps; float sqrtDk; float gdnEps;
          int E; int topK; int I; int Is;
          int gateBits; int gateGS; int downBits; int downGS;
          int sharedBits; int sharedGS; int sharedDownBits; int sharedDownGS; int segBits; int segGS;
          int routerTGs; int sharedTGs; int downQuads;
          int qHeads; int kvHeads; int headDim; int idxHeads; int idxDim; int ratio; int position;
          int chunkLen; int chunks; int qsaNormMode; int groupComplete; int ropeHalf;
          float qsaEps; float scale;
          int mixSplit; int inSplit1; int inSplit2; int inSplit3; int segA;
          int entries;
          int groupBudget; int tieRule; int kvBlockRows; int groupBlockRows;
          int cachedGroups; int totalGroups; int scoreStride; float sqrtIdxDim;
        };

        // The widths and groups of a kernel's matrix parts (up to four), fixed
        // when its pipeline is made, so q4n_rows_any folds to one product per part.
        constant int FC_A_BITS [[function_constant(0)]];
        constant int FC_A_GS [[function_constant(1)]];
        constant int FC_B_BITS [[function_constant(2)]];
        constant int FC_B_GS [[function_constant(3)]];
        constant int FC_C_BITS [[function_constant(5)]];
        constant int FC_C_GS [[function_constant(6)]];
        constant int FC_D_BITS [[function_constant(7)]];
        constant int FC_D_GS [[function_constant(8)]];
        // 1 when the host verified every bound packed weight buffer offset and
        // row byte stride is 2-byte aligned (removing inner-loop uintptr_t
        // pointer-to-int checks); 0 (or unset) enables runtime pointer
        // alignment checks with an exact byte-wise fallback (`F-A3`).
        constant int FC_ALIGNED [[function_constant(9)]];
        constant bool Q4N_W_ALIGNED = is_function_constant_defined(FC_ALIGNED) && (FC_ALIGNED != 0);

        // ---- MLX (quantized.h), MIT licence, Copyright 2023 Apple Inc. ----

        template <int bits, int wsize = 8>
        inline constexpr short q4n_pack_factor() {
          return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : wsize / bits);
        }

        template <int bits, int wsize = 8>
        inline constexpr short q4n_bytes_per_pack() {
          constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
          return power_of_2_bits ? (wsize / 8) : (bits == 5 ? 5 : 3);
        }

        template <int bits>
        inline constexpr short q4n_packs_per_thread() {
          return (bits == 3 || bits == 5) ? 1 : 2;
        }

        // Wide 2-pack (16 weights = 6 bytes = 3 uint16_t) 3-bit loader & dot
        // product with exact power-of-two pre-scaling (1..4096, matching MLX's
        // 4-bit trick) so 13 of 16 weights unpack directly from uint16_t masks
        // with zero shifts. `w` is 2-byte aligned whenever K % 16 == 0 and
        // k0 % 16 == 0 (all block_size = 512 blocks satisfy K % 512 == 0 and
        // lane * 6 is always even).
        template <typename XP, typename U>
        inline U q4n_load_vector_3bit_16(XP x, thread U* x_thread) {
          const U x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
          const U x4 = x[4], x5 = x[5], x6 = x[6], x7 = x[7];
          const U x8 = x[8], x9 = x[9], x10 = x[10], x11 = x[11];
          const U x12 = x[12], x13 = x[13], x14 = x[14], x15 = x[15];
          const U sum = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7)
              + (x8 + x9 + x10 + x11) + (x12 + x13 + x14 + x15);
          x_thread[0] = x0;
          x_thread[1] = x1 * (1.0f / 8.0f);
          x_thread[2] = x2 * (1.0f / 64.0f);
          x_thread[3] = x3 * (1.0f / 512.0f);
          x_thread[4] = x4 * (1.0f / 4096.0f);
          x_thread[5] = x5;
          x_thread[6] = x6 * (1.0f / 4.0f);
          x_thread[7] = x7 * (1.0f / 32.0f);
          x_thread[8] = x8 * (1.0f / 256.0f);
          x_thread[9] = x9 * (1.0f / 2048.0f);
          x_thread[10] = x10;
          x_thread[11] = x11 * (1.0f / 2.0f);
          x_thread[12] = x12 * (1.0f / 16.0f);
          x_thread[13] = x13 * (1.0f / 128.0f);
          x_thread[14] = x14 * (1.0f / 1024.0f);
          x_thread[15] = x15;
          return sum;
        }

        // Alignment-guarded 6-byte (3 x uint16_t) load: uses wide uint16_t
        // loads when 2-byte aligned (zero inner-loop overhead when the host
        // verified `FC_ALIGNED == 1`), with an exact byte-wise fallback for
        // odd-byte-aligned buffer slices (`F-A3`).
        inline void q4n_load_u16x3(
            const device uint8_t* w, thread uint16_t& u0, thread uint16_t& u1, thread uint16_t& u2) {
          if (Q4N_W_ALIGNED || (uintptr_t(w) & 1u) == 0u) {
            const device uint16_t* w16 = (const device uint16_t*)w;
            u0 = w16[0];
            u1 = w16[1];
            u2 = w16[2];
          } else {
            u0 = uint16_t(w[0]) | (uint16_t(w[1]) << 8);
            u1 = uint16_t(w[2]) | (uint16_t(w[3]) << 8);
            u2 = uint16_t(w[4]) | (uint16_t(w[5]) << 8);
          }
        }

        // Alignment-guarded 5-byte (8 x 5-bit) pack load: pure 32-bit ALU with
        // uint16_t wide loads when 2-byte aligned, exact byte-wise fallback
        // when odd-aligned, never reading outside [0..4] (`F-A3` + `F-B11`).
        inline void q4n_load_5bit_pack(
            const device uint8_t* wi, thread uint32_t& lo, thread uint32_t& hi) {
          if ((uintptr_t(wi) & 1u) == 0u) {
            const device uint16_t* w16 = (const device uint16_t*)wi;
            lo = uint32_t(w16[0]) | (uint32_t(w16[1]) << 16);
            hi = uint32_t(wi[4]);
          } else {
            lo = uint32_t(wi[0]) | (uint32_t(wi[1]) << 8)
                | (uint32_t(wi[2]) << 16) | (uint32_t(wi[3]) << 24);
            hi = uint32_t(wi[4]);
          }
        }

        // Uniform block-level pure 32-bit 5-bit lane loader (`w_block` =
        // 32*5 = 160 B or 4*5 = 20 B block start): branchless 2 x uint16_t +
        // 1 x uint8_t when 2-byte aligned (zero SIMD divergence across
        // even/odd lanes, zero inner-loop uintptr_t when `FC_ALIGNED == 1`,
        // never reading outside [0..4]), with exact byte-wise fallback when
        // odd-aligned (`F-A3` + `F-B11`).
        inline void q4n_load_5bit_u16_lane(
            const device uint8_t* w_block, uint lane, thread uint32_t& lo, thread uint32_t& hi) {
          const device uint8_t* wi = w_block + lane * 5u;
          if (Q4N_W_ALIGNED || (uintptr_t(w_block) & 1u) == 0u) {
            const uint odd = lane & 1u;
            const device uint16_t* w16 = (const device uint16_t*)(wi + odd);
            const uint32_t u0 = uint32_t(w16[0]);
            const uint32_t u1 = uint32_t(w16[1]);
            const uint32_t bx = uint32_t(wi[odd ? 0u : 4u]);
            lo = odd ? (bx | (u0 << 8) | (u1 << 24)) : (u0 | (u1 << 16));
            hi = odd ? (u1 >> 8) : bx;
          } else {
            lo = uint32_t(wi[0]) | (uint32_t(wi[1]) << 8)
                | (uint32_t(wi[2]) << 16) | (uint32_t(wi[3]) << 24);
            hi = uint32_t(wi[4]);
          }
        }

        // Pure 32-bit 6-bit lane loader (`w_block` = 32*6 = 192 B or 4*6 = 24 B
        // block start): 3 x uint16_t when 2-byte aligned (uniform across all
        // lanes since lane*6 is even), byte-wise fallback when odd (`F-A3` +
        // `F-B11`).
        inline void q4n_load_6bit_u16_lane(
            const device uint8_t* w_block, uint lane, thread uint32_t& p0, thread uint32_t& p1) {
          uint16_t u0, u1, u2;
          q4n_load_u16x3(w_block + lane * 6u, u0, u1, u2);
          p0 = uint32_t(u0) | ((uint32_t(u1) & 0xffu) << 16);
          p1 = (uint32_t(u1) >> 8) | (uint32_t(u2) << 8);
        }

        template <typename U>
        inline U q4n_qdot_3bit_u16(
            const device uint8_t* w, const thread U* x_thread, U scale, U bias, U sum) {
          uint16_t u0, u1, u2;
          q4n_load_u16x3(w, u0, u1, u2);
          U accum = 0;
          accum += (x_thread[0] * U(u0 & 0x0007u)
                  + x_thread[1] * U(u0 & 0x0038u)
                  + x_thread[2] * U(u0 & 0x01c0u)
                  + x_thread[3] * U(u0 & 0x0e00u));
          accum += (x_thread[4] * U(u0 & 0x7000u)
                  + x_thread[5] * U((u0 >> 15) | ((u1 & 0x0003u) << 1))
                  + x_thread[6] * U(u1 & 0x001cu)
                  + x_thread[7] * U(u1 & 0x00e0u));
          accum += (x_thread[8] * U(u1 & 0x0700u)
                  + x_thread[9] * U(u1 & 0x3800u)
                  + x_thread[10] * U((u1 >> 14) | ((u2 & 0x0001u) << 2))
                  + x_thread[11] * U(u2 & 0x000eu));
          accum += (x_thread[12] * U(u2 & 0x0070u)
                  + x_thread[13] * U(u2 & 0x0380u)
                  + x_thread[14] * U(u2 & 0x1c00u)
                  + x_thread[15] * U(u2 >> 13));
          return scale * accum + sum * bias;
        }

        template <typename XP, typename U, int values_per_thread, int bits>
        inline U q4n_load_vector(XP x, thread U* x_thread) {
          static_assert(bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8,
              "q4n: 3, 4, 5, 6 or 8 bits");
          U sum = 0;
          if (bits == 4) {
            for (int i = 0; i < values_per_thread; i += 4) {
              sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
              x_thread[i] = x[i];
              x_thread[i + 1] = x[i + 1] / 16.0f;
              x_thread[i + 2] = x[i + 2] / 256.0f;
              x_thread[i + 3] = x[i + 3] / 4096.0f;
            }
          } else if (bits == 8) {
            for (int i = 0; i < values_per_thread; i++) {
              sum += x[i];
              x_thread[i] = x[i];
            }
          } else if (bits == 3 && values_per_thread == 16) {
            return q4n_load_vector_3bit_16<XP, U>(x, x_thread);
          } else if (bits == 3 || bits == 5 || bits == 6) {
            for (int i = 0; i < values_per_thread; i++) {
              sum += x[i];
              x_thread[i] = x[i];
            }
          }
          return sum;
        }

        template <typename U, int values_per_thread, int bits>
        inline U q4n_qdot(
            const device uint8_t* w, const thread U* x_thread, U scale, U bias, U sum, uint lane = 0) {
          static_assert(bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8,
              "q4n: 3, 4, 5, 6 or 8 bits");
          U accum = 0;
          if (bits == 4) {
            const device ushort2* ws = (const device ushort2*)w;
            if (values_per_thread == 16) {
              const ushort2 d0 = ws[0];
              const ushort2 d1 = ws[1];
              accum +=
                  (x_thread[0] * U(d0.x & 0x000f) +
                   x_thread[1] * U(d0.x & 0x00f0) +
                   x_thread[2] * U(d0.x & 0x0f00) +
                   x_thread[3] * U(d0.x & 0xf000));
              accum +=
                  (x_thread[4] * U(d0.y & 0x000f) +
                   x_thread[5] * U(d0.y & 0x00f0) +
                   x_thread[6] * U(d0.y & 0x0f00) +
                   x_thread[7] * U(d0.y & 0xf000));
              accum +=
                  (x_thread[8] * U(d1.x & 0x000f) +
                   x_thread[9] * U(d1.x & 0x00f0) +
                   x_thread[10] * U(d1.x & 0x0f00) +
                   x_thread[11] * U(d1.x & 0xf000));
              accum +=
                  (x_thread[12] * U(d1.y & 0x000f) +
                   x_thread[13] * U(d1.y & 0x00f0) +
                   x_thread[14] * U(d1.y & 0x0f00) +
                   x_thread[15] * U(d1.y & 0xf000));
            } else {
              for (int i = 0; i < (values_per_thread / 8); i++) {
                const ushort2 d = ws[i];
                accum +=
                    (x_thread[8 * i] * U(d.x & 0x000f) +
                     x_thread[8 * i + 1] * U(d.x & 0x00f0) +
                     x_thread[8 * i + 2] * U(d.x & 0x0f00) +
                     x_thread[8 * i + 3] * U(d.x & 0xf000));
                accum +=
                    (x_thread[8 * i + 4] * U(d.y & 0x000f) +
                     x_thread[8 * i + 5] * U(d.y & 0x00f0) +
                     x_thread[8 * i + 6] * U(d.y & 0x0f00) +
                     x_thread[8 * i + 7] * U(d.y & 0xf000));
              }
            }
          } else if (bits == 8) {
            const device uchar4* ws = (const device uchar4*)w;
            if (values_per_thread == 8) {
              const uchar4 d0 = ws[0];
              const uchar4 d1 = ws[1];
              accum += x_thread[0] * U(d0.x);
              accum += x_thread[1] * U(d0.y);
              accum += x_thread[2] * U(d0.z);
              accum += x_thread[3] * U(d0.w);
              accum += x_thread[4] * U(d1.x);
              accum += x_thread[5] * U(d1.y);
              accum += x_thread[6] * U(d1.z);
              accum += x_thread[7] * U(d1.w);
            } else {
              for (int i = 0; i < (values_per_thread / 4); i++) {
                const uchar4 d = ws[i];
                accum += x_thread[4 * i] * U(d.x);
                accum += x_thread[4 * i + 1] * U(d.y);
                accum += x_thread[4 * i + 2] * U(d.z);
                accum += x_thread[4 * i + 3] * U(d.w);
              }
            }
          } else if (bits == 6) {
            if (values_per_thread == 8) {
              uint32_t p0, p1;
              q4n_load_6bit_u16_lane(w - lane * 6u, lane, p0, p1);
              accum += x_thread[0] * U(p0 & 0x3fu);
              accum += x_thread[1] * U((p0 >> 6) & 0x3fu);
              accum += x_thread[2] * U((p0 >> 12) & 0x3fu);
              accum += x_thread[3] * U((p0 >> 18) & 0x3fu);
              accum += x_thread[4] * U(p1 & 0x3fu);
              accum += x_thread[5] * U((p1 >> 6) & 0x3fu);
              accum += x_thread[6] * U((p1 >> 12) & 0x3fu);
              accum += x_thread[7] * U((p1 >> 18) & 0x3fu);
            } else {
              for (int i = 0; i < (values_per_thread / 4); i++) {
                const device uint8_t* wi = w + 3 * i;
                const uint32_t p = uint32_t(wi[0]) | (uint32_t(wi[1]) << 8) | (uint32_t(wi[2]) << 16);
                accum += x_thread[4 * i + 0] * U(p & 0x3fu);
                accum += x_thread[4 * i + 1] * U((p >> 6) & 0x3fu);
                accum += x_thread[4 * i + 2] * U((p >> 12) & 0x3fu);
                accum += x_thread[4 * i + 3] * U((p >> 18) & 0x3fu);
              }
            }
          } else if (bits == 5) {
            if (values_per_thread == 8) {
              uint32_t lo, hi;
              q4n_load_5bit_u16_lane(w - lane * 5u, lane, lo, hi);
              accum += x_thread[0] * U(lo & 0x1fu);
              accum += x_thread[1] * U((lo >> 5) & 0x1fu);
              accum += x_thread[2] * U((lo >> 10) & 0x1fu);
              accum += x_thread[3] * U((lo >> 15) & 0x1fu);
              accum += x_thread[4] * U((lo >> 20) & 0x1fu);
              accum += x_thread[5] * U((lo >> 25) & 0x1fu);
              accum += x_thread[6] * U(((lo >> 30) | (hi << 2)) & 0x1fu);
              accum += x_thread[7] * U((hi >> 3) & 0x1fu);
            } else {
              for (int i = 0; i < (values_per_thread / 8); i++) {
                uint32_t lo, hi;
                q4n_load_5bit_pack(w + 5 * i, lo, hi);
                accum += x_thread[8 * i + 0] * U(lo & 0x1fu);
                accum += x_thread[8 * i + 1] * U((lo >> 5) & 0x1fu);
                accum += x_thread[8 * i + 2] * U((lo >> 10) & 0x1fu);
                accum += x_thread[8 * i + 3] * U((lo >> 15) & 0x1fu);
                accum += x_thread[8 * i + 4] * U((lo >> 20) & 0x1fu);
                accum += x_thread[8 * i + 5] * U((lo >> 25) & 0x1fu);
                accum += x_thread[8 * i + 6] * U(((lo >> 30) | (hi << 2)) & 0x1fu);
                accum += x_thread[8 * i + 7] * U((hi >> 3) & 0x1fu);
              }
            }
          } else if (bits == 3) {
            if (values_per_thread == 16) {
              return q4n_qdot_3bit_u16<U>(w, x_thread, scale, bias, sum);
            }
            for (int i = 0; i < (values_per_thread / 8); i++) {
              const device uint8_t* wi = w + 3 * i;
              const uint32_t u = uint32_t(wi[0]) | (uint32_t(wi[1]) << 8) | (uint32_t(wi[2]) << 16);
              accum += x_thread[8 * i + 0] * U(u & 0x7u);
              accum += x_thread[8 * i + 1] * U((u >> 3) & 0x7u);
              accum += x_thread[8 * i + 2] * U((u >> 6) & 0x7u);
              accum += x_thread[8 * i + 3] * U((u >> 9) & 0x7u);
              accum += x_thread[8 * i + 4] * U((u >> 12) & 0x7u);
              accum += x_thread[8 * i + 5] * U((u >> 15) & 0x7u);
              accum += x_thread[8 * i + 6] * U((u >> 18) & 0x7u);
              accum += x_thread[8 * i + 7] * U((u >> 21) & 0x7u);
            }
          }
          return scale * accum + sum * bias;
        }

        // Branchless aligned uint32_t 3-bit loader for 32-weight (12-byte) MMA
        // tiles, with exact byte-wise fallback when `w_block` is not 4-byte aligned.
        inline uint32_t q4n_load_3bit_u32(const device uint8_t* w_block, uint lane) {
          const uint byte_off = lane * 3u;
          if ((uintptr_t(w_block) & 3u) == 0u) {
            const uint idx = byte_off >> 2;
            const uint rem = byte_off & 3u;
            const device uint32_t* w32 = (const device uint32_t*)w_block;
            const uint32_t lo = w32[idx];
            const uint32_t hi = w32[idx + (rem >> 1)];
            return uint32_t((ulong(lo) | (ulong(hi) << 32)) >> (rem * 8u));
          } else {
            const device uint8_t* wi = w_block + byte_off;
            return uint32_t(wi[0]) | (uint32_t(wi[1]) << 8) | (uint32_t(wi[2]) << 16);
          }
        }

        // One simdgroup's four consecutive rows of an affine matrix over the
        // input range [k0, k1), MLX's qmv_fast block walk. Rows at or past
        // `rows` repeat the last row and are not stored by the caller. `x` is
        // a pointer to the activations.
        template <int BITS, int GS, int PACKS = q4n_packs_per_thread<BITS>(), typename XP>
        inline void q4n_rows(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, XP x, int k0, int k1, uint lane, thread float* result) {
          typedef float U;
          constexpr int packs_per_thread = PACKS;
          constexpr int pack_factor = q4n_pack_factor<BITS, 32>();
          constexpr int bytes_per_pack = q4n_bytes_per_pack<BITS, 32>();
          constexpr int values_per_thread = pack_factor * packs_per_thread;
          constexpr int block_size = values_per_thread * 32;
          constexpr int scale_step_per_thread = GS / values_per_thread;
          const int in_vec_size_w = K * bytes_per_pack / pack_factor;
          const int in_vec_size_g = K / GS;
          int off_w[4];
          int off_g[4];
          for (int r = 0; r < 4; ++r) {
            const int row = min(row0 + r, rows - 1);
            off_w[r] = row * in_vec_size_w;
            off_g[r] = row * in_vec_size_g;
          }
          const device uint8_t* ws = w + (k0 / pack_factor) * bytes_per_pack
              + lane * packs_per_thread * bytes_per_pack;
          const device bfloat* sc = scales + k0 / GS + lane / scale_step_per_thread;
          const device bfloat* bi = biases + k0 / GS + lane / scale_step_per_thread;
          XP xs = x + k0 + lane * values_per_thread;
          thread U x_thread[values_per_thread];
          for (int k = k0; k < k1; k += block_size) {
            U sum = q4n_load_vector<XP, U, values_per_thread, BITS>(xs, x_thread);
            for (int r = 0; r < 4; ++r) {
              U s = sc[off_g[r]];
              U b = bi[off_g[r]];
              result[r] += q4n_qdot<U, values_per_thread, BITS>(ws + off_w[r], x_thread, s, b, sum, lane);
            }
            ws += block_size * bytes_per_pack / pack_factor;
            sc += block_size / GS;
            bi += block_size / GS;
            xs = xs + block_size;
          }
        }

        // MLX's log1p (utils.h), which the custom GDN gates kernel calls.
        inline float q4n_log1p(float x) {
          float xp1 = 1.0f + x;
          if (xp1 == FLT_MAX) {
            return FLT_MAX;
          }
          if (xp1 == 1.0f) {
            return x;
          }
          return x * (metal::log(xp1) / (xp1 - 1.0f));
        }

        // ---- end of the MLX-derived part ----

        template <typename XP>
        inline void q4n_rows_any(
            int bits, int gs, const device uint8_t* w, const device bfloat* scales,
            const device bfloat* biases, int K, int row0, int rows, XP x, int k0, int k1,
            uint lane, thread float* result) {
          if (bits == 8 && gs == 64) {
            q4n_rows<8, 64>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          } else if (bits == 8 && gs == 128) {
            q4n_rows<8, 128>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          } else if (bits == 8 && gs == 32) {
            q4n_rows<8, 32>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          } else if (bits == 6 && gs == 64) {
            q4n_rows<6, 64>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          } else if (bits == 6 && gs == 128) {
            q4n_rows<6, 128>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          } else if (bits == 6 && gs == 32) {
            q4n_rows<6, 32>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          } else if (bits == 5 && gs == 64) {
            q4n_rows<5, 64>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          } else if (bits == 5 && gs == 128) {
            q4n_rows<5, 128>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          } else if (bits == 5 && gs == 32) {
            q4n_rows<5, 32>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          } else if (bits == 4 && gs == 64) {
            if (((k1 - k0) & 511) == 0) {
              q4n_rows<4, 64, 2>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
            } else {
              q4n_rows<4, 64, 1>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
            }
          } else if (bits == 4 && gs == 128) {
            if (((k1 - k0) & 511) == 0) {
              q4n_rows<4, 128, 2>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
            } else {
              q4n_rows<4, 128, 1>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
            }
          } else if (bits == 4 && gs == 32) {
            if (((k1 - k0) & 511) == 0) {
              q4n_rows<4, 32, 2>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
            } else {
              q4n_rows<4, 32, 1>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
            }
          } else if (bits == 3 && gs == 64) {
            if (((k1 - k0) & 511) == 0) {
              q4n_rows<3, 64, 2>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
            } else {
              q4n_rows<3, 64, 1>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
            }
          } else if (bits == 3 && gs == 128) {
            if (((k1 - k0) & 511) == 0) {
              q4n_rows<3, 128, 2>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
            } else {
              q4n_rows<3, 128, 1>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
            }
          } else if (bits == 3 && gs == 32) {
            if (((k1 - k0) & 511) == 0) {
              q4n_rows<3, 32, 2>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
            } else {
              q4n_rows<3, 32, 1>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
            }
          }
        }

        // MLX's Sigmoid (unary_ops.h), in float, rounded once by the caller.
        inline float q4n_sigmoid(float x) {
          float y = 1.0f / (1.0f + metal::exp(metal::abs(x)));
          return (x < 0.0f) ? y : 1.0f - y;
        }

        // The sigmoid the custom GDN kernels use (Qwen4MetalKernels).
        inline float q4n_sigmoid_gdn(float x) {
          float y = 1.0f / (1.0f + metal::exp(-metal::abs(x)));
          return (x < 0.0f) ? (1.0f - y) : y;
        }

        // `2 * sigmoid(logit / S)` with MLX's roundings.
        inline float q4n_inject(q4n_act logit, int S) {
          q4n_act a = q4n_act(float(logit) / float(S));
          q4n_act s = q4n_act(q4n_sigmoid(float(a)));
          return float(q4n_act(float(s) * 2.0f));
        }

        // `silu(g) * u`, MLX's qwen4SiLU then the product, each rounded.
        inline q4n_act q4n_silu_mul(q4n_act g, q4n_act u) {
          q4n_act s = q4n_act(q4n_sigmoid(float(g)));
          q4n_act a = q4n_act(float(g) * float(s));
          return q4n_act(float(a) * float(u));
        }

        // H'[s] = H[s] + inject[s] * branch, for every stream of row d.
        inline void q4n_update(
            device const q4n_act* H, device const q4n_act* injectLogits, device q4n_act* Hout,
            int d, q4n_act branch, int S, int D) {
          for (int s = 0; s < S; ++s) {
            q4n_act injection = q4n_act(float(branch) * q4n_inject(injectLogits[s], S));
            Hout[s * D + d] = q4n_act(float(H[s * D + d]) + float(injection));
          }
        }

        // A stream's normalised values (the grouped RMSNorm of
        // Qwen4MetalKernels, modes offset-one and folded-rounded).
        struct q4n_normed {
          const device q4n_act* h;
          const device bfloat* w;
          float inv;
          int mode;
          q4n_act operator[](int i) const {
            const float v = float(h[i]);
            const float wf = float(w[i]);
            return mode == 0 ? q4n_act(v * inv * (wf + 1.0f))
                             : q4n_act(float(q4n_act(v * inv)) * float(q4n_act(wf)));
          }
        };

        // 0. Stream s = threadgroup s: the grouped RMSNorm's inverse root of
        //    the stream, then the stream normalised (q4n_normed), which the
        //    mixer's down and up kernels read.
        kernel void q4n_stream_norms(
            device const q4n_act* H [[buffer(0)]],
            device const bfloat* normW [[buffer(1)]],
            device q4n_act* nOut [[buffer(2)]],
            constant Q4NParams& p [[buffer(3)]],
            uint stream [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint tgSize [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float part[32];
          threadgroup float invShared;
          const int D = p.D;
          const int s = int(stream);
          const int nsg = int(tgSize) / 32;
          float a = 0.0f;
          for (int i = int(tid); i < D; i += int(tgSize)) {
            float v = float(H[s * D + i]);
            a += v * v;
          }
          a = simd_sum(a);
          if (lane == 0) part[sg] = a;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (tid == 0) {
            float t = 0.0f;
            for (int g = 0; g < nsg; ++g) t += part[g];
            invShared = metal::rsqrt(t / float(D) + p.eps);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const q4n_normed n = {H, normW, invShared, p.normMode};
          for (int i = s * D + int(tid); i < (s + 1) * D; i += int(tgSize)) nOut[i] = n[i];
        }

        // 1. The mixer's down and inject rows of the normed streams
        //    (mixRows rows: rows below mixSplit from the first matrix, the
        //    rest from the second, each read where the loader put it): eight
        //    simdgroups split K for four rows, a threadgroup of 256 * G
        //    threads takes 4 * G rows. A down row r < L is left as
        //    silu(down / S), the value q4n_mixer_up multiplies; the inject
        //    rows as their logits.
        kernel void q4n_mixer_down(
            device const q4n_act* x [[buffer(0)]],
            device const uint8_t* w [[buffer(1)]],
            device const bfloat* sc [[buffer(2)]],
            device const bfloat* bi [[buffer(3)]],
            device q4n_act* low [[buffer(4)]],
            constant Q4NParams& p [[buffer(5)]],
            device const uint8_t* w2 [[buffer(6)]],
            device const bfloat* sc2 [[buffer(7)]],
            device const bfloat* bi2 [[buffer(8)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint tgSize [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float red[32][4];
          const int nsg = int(tgSize) / 32;
          const int K = p.S * p.D;
          // Simdgroup sg takes K slice sg % 8 (inside one stream) of row
          // group sg / 8.
          const int kper = K / 8;
          const int ks = int(sg) % 8;
          const int groups = nsg / 8;
          const int row0 = (int(tg) * groups + int(sg) / 8) * 4;
          float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          if (row0 < p.mixSplit) {
            q4n_rows_any(FC_A_BITS, FC_A_GS, w, sc, bi, K, row0, p.mixSplit, x, ks * kper,
                (ks + 1) * kper, lane, res);
          } else {
            q4n_rows_any(FC_B_BITS, FC_B_GS, w2, sc2, bi2, K, row0 - p.mixSplit, p.mixRows - p.mixSplit, x,
                ks * kper, (ks + 1) * kper, lane, res);
          }
          for (int r = 0; r < 4; ++r) {
            float v = simd_sum(res[r]);
            if (lane == 0) red[sg][r] = v;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (int(tid) < groups * 4) {
            const int rg = int(tid) / 4;
            const int r = int(tid) % 4;
            float v = 0.0f;
            for (int k = 0; k < 8; ++k) v += red[rg * 8 + k][r];
            const int row = (int(tg) * groups + rg) * 4 + r;
            if (row < p.L) {
              const q4n_act a = q4n_act(float(q4n_act(v)) / float(p.S));
              const q4n_act sgm = q4n_act(q4n_sigmoid(float(a)));
              low[row] = q4n_act(float(a) * float(sgm));
            } else if (row < p.mixRows) {
              low[row] = q4n_act(v);
            }
          }
        }

        // 2. The up rows of four columns d in every stream (simdgroup s is
        //    stream s) from silu(down / S), sigmoid, times the normed stream,
        //    the mean over the streams: the branch input x[d].
        kernel void q4n_mixer_up(
            device const q4n_act* low [[buffer(0)]],
            device const q4n_act* n [[buffer(1)]],
            device const uint8_t* w [[buffer(2)]],
            device const bfloat* sc [[buffer(3)]],
            device const bfloat* bi [[buffer(4)]],
            device q4n_act* xOut [[buffer(5)]],
            constant Q4NParams& p [[buffer(6)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float prod[8][4];
          const int L = p.L, D = p.D, S = p.S;
          const int d0 = int(tg) * 4;
          const int s = int(sg);
          float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          q4n_rows_any(FC_A_BITS, FC_A_GS, w, sc, bi, L, s * D + d0, S * D, low, 0, L, lane, res);
          for (int r = 0; r < 4; ++r) {
            float v = simd_sum(res[r]);
            if (lane == 0) {
              q4n_act mix = q4n_act(q4n_sigmoid(float(q4n_act(v))));
              prod[s][r] = float(q4n_act(float(mix) * float(n[s * D + d0 + r])));
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (tid < 4) {
            // MLX's mean: a BF16 sum (its reduction accumulates in the
            // output type), times 1 / S in BF16.
            q4n_act t = q4n_act(0.0f);
            for (int k = 0; k < S; ++k) t = q4n_act(float(t) + prod[k][tid]);
            xOut[d0 + int(tid)] = q4n_act(float(t) * float(q4n_act(1.0f / float(S))));
          }
        }

        // Four consecutive rows of an input projection held in up to four
        // matrices: rows [0, inSplit1) in the first, [inSplit1, inSplit2) in
        // the second and so on, each read where the loader put it. A split
        // is a multiple of four, so the four rows lie in one matrix.
        template <typename XP>
        inline void q4n_in_rows(
            constant Q4NParams& p, const device uint8_t* w0, const device bfloat* s0,
            const device bfloat* b0, const device uint8_t* w1, const device bfloat* s1,
            const device bfloat* b1, const device uint8_t* w2, const device bfloat* s2,
            const device bfloat* b2, const device uint8_t* w3, const device bfloat* s3,
            const device bfloat* b3, int row0, XP x, uint lane, thread float* res) {
          if (row0 < p.inSplit1) {
            q4n_rows_any(FC_A_BITS, FC_A_GS, w0, s0, b0, p.D, row0, p.inSplit1, x, 0, p.D, lane, res);
          } else if (row0 < p.inSplit2) {
            q4n_rows_any(FC_B_BITS, FC_B_GS, w1, s1, b1, p.D, row0 - p.inSplit1, p.inSplit2 - p.inSplit1, x,
                0, p.D, lane, res);
          } else if (row0 < p.inSplit3) {
            q4n_rows_any(FC_C_BITS, FC_C_GS, w2, s2, b2, p.D, row0 - p.inSplit2, p.inSplit3 - p.inSplit2, x,
                0, p.D, lane, res);
          } else {
            q4n_rows_any(FC_D_BITS, FC_D_GS, w3, s3, b3, p.D, row0 - p.inSplit3, p.inRows - p.inSplit3, x,
                0, p.D, lane, res);
          }
        }

        // 3. The [qkv | z | b | a] projection and its epilogue.
        kernel void q4n_gdn_in(
            device const q4n_act* x [[buffer(0)]],
            device const uint8_t* w [[buffer(1)]],
            device const bfloat* sc [[buffer(2)]],
            device const bfloat* bi [[buffer(3)]],
            device const bfloat* convW [[buffer(4)]],
            device const q4n_act* convIn [[buffer(5)]],
            device const bfloat* aLog [[buffer(6)]],
            device const bfloat* dtBias [[buffer(7)]],
            device q4n_act* convOut [[buffer(8)]],
            device q4n_act* convStateOut [[buffer(9)]],
            device q4n_act* zOut [[buffer(10)]],
            device float* betaOut [[buffer(11)]],
            device float* decayOut [[buffer(12)]],
            constant Q4NParams& p [[buffer(13)]],
            device const uint8_t* w1 [[buffer(14)]],
            device const bfloat* sc1 [[buffer(15)]],
            device const bfloat* bi1 [[buffer(16)]],
            device const uint8_t* w2 [[buffer(17)]],
            device const bfloat* sc2 [[buffer(18)]],
            device const bfloat* bi2 [[buffer(19)]],
            device const uint8_t* w3 [[buffer(20)]],
            device const bfloat* sc3 [[buffer(21)]],
            device const bfloat* bi3 [[buffer(22)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tgSize [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int row0 = (int(tg) * (int(tgSize) / 32) + int(sg)) * 4;
          if (row0 >= p.inRows) return;
          float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          q4n_in_rows(p, w, sc, bi, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3, row0, x, lane, res);
          const int C = p.convC;
          for (int r = 0; r < 4; ++r) {
            const float total = simd_sum(res[r]);
            const int row = row0 + r;
            if (lane != 0 || row >= p.inRows) continue;
            const q4n_act v = q4n_act(total);
            if (row < C) {
              const int c = row;
              float acc = 0.0f;
              for (int tap = 0; tap < p.ck; ++tap) {
                float xv = tap < p.ck - 1 ? float(convIn[tap * C + c]) : float(v);
                float wv = float(convW[c * p.ck + tap]);
                acc = (tap == 0) ? (xv * wv) : (acc + xv * wv);
              }
              float rounded = float(q4n_act(acc));
              convOut[c] = q4n_act(rounded * q4n_sigmoid_gdn(rounded));
              // Channel c's rows are read above and shifted here by this
              // thread alone, in rising order: convStateOut may be convIn.
              for (int j = 0; j + 1 < p.ck - 1; ++j) {
                convStateOut[j * C + c] = convIn[(j + 1) * C + c];
              }
              convStateOut[(p.ck - 2) * C + c] = v;
            } else if (row < C + p.vDim) {
              zOut[row - C] = v;
            } else if (row < C + p.vDim + p.Hv) {
              const int h = row - C - p.vDim;
              betaOut[h] = float(q4n_act(q4n_sigmoid_gdn(float(v))));
            } else {
              const int h = row - C - p.vDim - p.Hv;
              float biased = float(v) + float(dtBias[h]);
              float sp = metal::max(biased, 0.0f) + q4n_log1p(metal::exp(-metal::abs(biased)));
              decayOut[h] = metal::exp(-metal::exp(float(aLog[h])) * sp);
            }
          }
        }

        // 4. One value head: q and k l2 norms, one step of the gated delta
        //    rule (Qwen4MetalKernels' recurrence with TY = 4), the gated RMSNorm.
        kernel void q4n_gdn_recurrence(
            device const q4n_act* conv [[buffer(0)]],
            device const float* beta [[buffer(1)]],
            device const float* decay [[buffer(2)]],
            device const float* stateIn [[buffer(3)]],
            device float* stateOut [[buffer(4)]],
            device const q4n_act* z [[buffer(5)]],
            device const bfloat* normW [[buffer(6)]],
            device q4n_act* out [[buffer(7)]],
            constant Q4NParams& p [[buffer(8)]],
            uint3 tgp [[threadgroup_position_in_grid]],
            uint3 tp [[thread_position_in_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          constexpr int DK = 128;
          constexpr int TY = 4;
          constexpr int CH = DK / TY;
          threadgroup float q_tg[DK];
          threadgroup float k_tg[DK];
          threadgroup float tg_mem[TY * 256];
          threadgroup float tg_out[TY * 256];
          threadgroup float o_tg[256];
          const uint h = tgp.x;
          const int DV = p.Dv;
          const int tx = int(tp.x);
          const int ty = int(tp.y);
          const int keyDim = p.Hk * DK;
          const int kh = int(h) / (p.Hv / p.Hk);
          if (sg < 2) {
            const bool isQ = sg == 0;
            const int base = (isQ ? 0 : keyDim) + kh * DK;
            float vals[4];
            float lsq = 0.0f;
            int slot = 0;
            for (int i = int(lane); i < DK; i += 32) {
              float v = float(conv[base + i]);
              vals[slot++] = v;
              lsq += v * v;
            }
            const float inv = metal::rsqrt(simd_sum(lsq) + p.l2eps);
            slot = 0;
            for (int i = int(lane); i < DK; i += 32) {
              float o = vals[slot++] * inv;
              if (isQ) {
                q_tg[i] = o / p.sqrtDk;
              } else {
                k_tg[i] = o;
              }
            }
          }
          const int dk0 = ty * CH;
          const long sbase = long(h) * DK * DV;
          float s[CH];
          for (int i = 0; i < CH; ++i) s[i] = stateIn[sbase + (dk0 + i) * DV + tx];
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const float dval = decay[h];
          const float bval = beta[h];
          float pmem = 0.0f;
          for (int i = 0; i < CH; ++i) {
            s[i] *= dval;
            pmem = metal::fma(k_tg[dk0 + i], s[i], pmem);
          }
          tg_mem[ty * DV + tx] = pmem;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          float mem = 0.0f;
          for (int r = 0; r < TY; ++r) mem += tg_mem[r * DV + tx];
          const float vval = float(conv[2 * keyDim + int(h) * DV + tx]);
          const float delta = (vval - mem) * bval;
          float pout = 0.0f;
          for (int i = 0; i < CH; ++i) {
            s[i] = metal::fma(k_tg[dk0 + i], delta, s[i]);
            pout = metal::fma(q_tg[dk0 + i], s[i], pout);
          }
          tg_out[ty * DV + tx] = pout;
          // The thread writes only the elements it read: stateOut may be
          // stateIn.
          for (int i = 0; i < CH; ++i) stateOut[sbase + (dk0 + i) * DV + tx] = s[i];
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (ty == 0) {
            float o = 0.0f;
            for (int r = 0; r < TY; ++r) o += tg_out[r * DV + tx];
            o_tg[tx] = o;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (sg == 0) {
            float vals[8];
            float lsq = 0.0f;
            int slot = 0;
            for (int i = int(lane); i < DV; i += 32) {
              float xf = float(q4n_act(o_tg[i]));
              vals[slot++] = xf;
              lsq += xf * xf;
            }
            const float invr = metal::rsqrt(simd_sum(lsq) / float(DV) + p.gdnEps);
            slot = 0;
            for (int i = int(lane); i < DV; i += 32) {
              q4n_act nt = q4n_act(vals[slot++] * invr);
              q4n_act wt = q4n_act(normW[i]);
              q4n_act st = q4n_act(float(wt) * float(nt));
              float gf = float(z[int(h) * DV + i]);
              out[int(h) * DV + i] = q4n_act(float(st) * q4n_sigmoid_gdn(gf));
            }
          }
        }

        // 5. The out projection (two row groups, K in two halves), then the
        //    residual update of every stream.
        kernel void q4n_out_update(
            device const q4n_act* x [[buffer(0)]],
            device const uint8_t* w [[buffer(1)]],
            device const bfloat* sc [[buffer(2)]],
            device const bfloat* bi [[buffer(3)]],
            device const q4n_act* H [[buffer(4)]],
            device const q4n_act* low [[buffer(5)]],
            device q4n_act* Hout [[buffer(6)]],
            constant Q4NParams& p [[buffer(7)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float red[2][8];
          const int rg = int(sg) % 2;
          const int ks = int(sg) / 2;
          const int K = p.vDim;
          const int kper = K / 2;
          const int row0 = int(tg) * 8 + rg * 4;
          float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          q4n_rows_any(FC_A_BITS, FC_A_GS, w, sc, bi, K, row0, p.D, x, ks * kper,
              (ks + 1) * kper, lane, res);
          for (int r = 0; r < 4; ++r) {
            float v = simd_sum(res[r]);
            if (lane == 0) red[ks][rg * 4 + r] = v;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (tid < 8) {
            const int d = int(tg) * 8 + int(tid);
            if (d < p.D) {
              const q4n_act branch = q4n_act(red[0][tid] + red[1][tid]);
              q4n_update(H, low + p.L, Hout, d, branch, p.S, p.D);
            }
          }
        }

        // The softmax over the router's logits (MLX's softmax_single_row with
        // four reads a thread and two simdgroups, folded into one), the top k
        // by descending probability with ties to the lower id, and the
        // renormalised weights; simdgroup 0 of the threadgroup computes them.
        // G and TK, when not 0, are the groups of 128 logits and the k fixed
        // when the kernel is compiled, so every loop unrolls and the arrays
        // stay in registers; 0 reads them from the parameters.
        template <int G, int TK>
        inline void q4n_route(
            device const q4n_act* logits, constant Q4NParams& p, uint lane,
            threadgroup int* ids, threadgroup q4n_act* weights) {
          constexpr int READS = 4;
          const int groups = G > 0 ? G : p.E / (32 * READS);
          const int topK = TK > 0 ? TK : p.topK;
          float v[8][READS];
          float m = -INFINITY;
          for (int g = 0; g < groups; ++g) {
            for (int i = 0; i < READS; ++i) {
              v[g][i] = float(logits[g * 32 * READS + int(lane) * READS + i]);
              m = metal::max(m, v[g][i]);
            }
          }
          m = simd_max(m);
          float normalizer = 0.0f;
          for (int g = 0; g < groups; ++g) {
            float part = 0.0f;
            for (int i = 0; i < READS; ++i) {
              v[g][i] = fast::exp(v[g][i] - m);
              part += v[g][i];
            }
            normalizer += simd_sum(part);
          }
          normalizer = 1.0f / normalizer;
          // Bit g * READS + i: the lane's value v[g][i] is chosen.
          uint taken = 0;
          float chosen[8];
        #if defined(Q4N_F32) && Q4N_F32
          // Float32 probabilities do not fit the packed key: the largest
          // first, then the lowest id among the lanes that hold it.
          for (int k = 0; k < topK; ++k) {
            float best = -1.0f;
            int bestID = 0x7FFFFFFF;
            int slot = -1;
            for (int g = 0; g < groups; ++g) {
              for (int i = 0; i < READS; ++i) {
                const float prob = v[g][i] * normalizer;
                if (((taken >> (g * READS + i)) & 1u) == 0u && prob > best) {
                  best = prob;
                  bestID = g * 32 * READS + int(lane) * READS + i;
                  slot = g * READS + i;
                }
              }
            }
            const float top = simd_max(best);
            const int topID = simd_min(best == top ? bestID : 0x7FFFFFFF);
            if (slot >= 0 && best == top && bestID == topID) taken |= (1u << slot);
            chosen[k] = top;
            if (lane == 0) ids[k] = topID;
          }
        #else
          uint key[8][READS];
          for (int g = 0; g < groups; ++g) {
            for (int i = 0; i < READS; ++i) {
              q4n_act prob = q4n_act(v[g][i] * normalizer);
              const uint id = uint(g * 32 * READS + int(lane) * READS + i);
              key[g][i] = (uint(as_type<ushort>(prob)) << 16) | (0xFFFFu - id);
            }
          }
          for (int k = 0; k < topK; ++k) {
            uint best = 0;
            int slot = -1;
            for (int g = 0; g < groups; ++g) {
              for (int i = 0; i < READS; ++i) {
                if (((taken >> (g * READS + i)) & 1u) == 0u && key[g][i] > best) {
                  best = key[g][i];
                  slot = g * READS + i;
                }
              }
            }
            const uint top = simd_max(best);
            if (slot >= 0 && best == top) taken |= (1u << slot);
            chosen[k] = float(as_type<q4n_act>(ushort(top >> 16)));
            if (lane == 0) ids[k] = int(0xFFFFu - (top & 0xFFFFu));
          }
        #endif
          if (lane == 0) {
            q4n_act total = q4n_act(0.0f);
            for (int k = 0; k < topK; ++k) total = q4n_act(float(total) + chosen[k]);
            const float sum = float(total);
            for (int k = 0; k < topK; ++k) weights[k] = q4n_act(chosen[k] / sum);
          }
        }

        // 7. The routing, one simdgroup; the released model's 256 experts
        //    and top 8 compiled as constants.
        kernel void q4n_route_top_k(
            device const q4n_act* logits [[buffer(0)]],
            device int* idsOut [[buffer(1)]],
            device q4n_act* weightsOut [[buffer(2)]],
            constant Q4NParams& p [[buffer(3)]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup int ids_tg[8];
          threadgroup q4n_act w_tg[8];
          if (p.E == 256 && p.topK == 8) {
            q4n_route<2, 8>(logits, p, lane, ids_tg, w_tg);
          } else {
            q4n_route<0, 0>(logits, p, lane, ids_tg, w_tg);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (int(lane) < p.topK) {
            idsOut[lane] = ids_tg[lane];
            weightsOut[lane] = w_tg[lane];
          }
        }

        // Unrolled 4-bit and 8-bit loaders and uint32_t dot helpers for the
        // single-row routed and shared expert kernels, preserving q4n_load_vector
        // and q4n_qdot's exact arithmetic and summation order.
        template <typename XP, typename U>
        inline U q4n_load_vector_4bit(XP x, thread U* x_thread) {
          U sum = 0;
          #pragma clang loop unroll(full)
          for (int i = 0; i < 16; i += 4) {
            const q4n_act x0 = x[i];
            const q4n_act x1 = x[i + 1];
            const q4n_act x2 = x[i + 2];
            const q4n_act x3 = x[i + 3];
            sum += x0 + x1 + x2 + x3;
            x_thread[i] = x0;
            x_thread[i + 1] = x1 / 16.0f;
            x_thread[i + 2] = x2 / 256.0f;
            x_thread[i + 3] = x3 / 4096.0f;
          }
          return sum;
        }

        template <typename XP, typename U>
        inline U q4n_load_vector_8bit(XP x, thread U* x_thread) {
          U sum = 0;
          #pragma clang loop unroll(full)
          for (int i = 0; i < 8; ++i) {
            const q4n_act xv = x[i];
            sum += xv;
            x_thread[i] = xv;
          }
          return sum;
        }

        template <typename U>
        inline U q4n_qdot_4bit_u32(
            const device uint8_t* w, const thread U* x_thread, U scale, U bias, U sum) {
          U accum = 0;
          const device uint32_t* ws = (const device uint32_t*)w;
          #pragma clang loop unroll(full)
          for (int i = 0; i < 2; i++) {
            const uint32_t d = ws[i];
            const uint16_t lo = uint16_t(d);
            const uint16_t hi = uint16_t(d >> 16);
            accum +=
                (x_thread[8 * i] * U(lo & 0x000f) +
                 x_thread[8 * i + 1] * U(lo & 0x00f0) +
                 x_thread[8 * i + 2] * U(lo & 0x0f00) +
                 x_thread[8 * i + 3] * U(lo & 0xf000));
            accum +=
                (x_thread[8 * i + 4] * U(hi & 0x000f) +
                 x_thread[8 * i + 5] * U(hi & 0x00f0) +
                 x_thread[8 * i + 6] * U(hi & 0x0f00) +
                 x_thread[8 * i + 7] * U(hi & 0xf000));
          }
          return scale * accum + sum * bias;
        }

        template <typename U>
        inline U q4n_qdot_8bit_u32(
            const device uint8_t* w, const thread U* x_thread, U scale, U bias, U sum) {
          U accum = 0;
          uint32_t d0, d1;
          if ((uintptr_t(w) & 7u) == 0u) {
            const uint2 d = *(const device uint2*)w;
            d0 = d.x;
            d1 = d.y;
          } else {
            const device uint32_t* ws = (const device uint32_t*)w;
            d0 = ws[0];
            d1 = ws[1];
          }
          accum += x_thread[0] * U(d0 & 0xffu);
          accum += x_thread[1] * U((d0 >> 8) & 0xffu);
          accum += x_thread[2] * U((d0 >> 16) & 0xffu);
          accum += x_thread[3] * U(d0 >> 24);
          accum += x_thread[4] * U(d1 & 0xffu);
          accum += x_thread[5] * U((d1 >> 8) & 0xffu);
          accum += x_thread[6] * U((d1 >> 16) & 0xffu);
          accum += x_thread[7] * U(d1 >> 24);
          return scale * accum + sum * bias;
        }

        #if Q4N_EXPERT_FP16 != 0
        // Exact power-of-two scale normalizing a thread's activations into
        // (-2, 2) (or (-4, 4) near FLT_MAX) so FP16 products of 4-bit nibbles
        // (0..15) never overflow or suffer subnormal flush across the full
        // BF16 dynamic range. Power-of-two scaling is mantissa-exact.
        inline void q4n_pow2_scale(float maxAbs, thread float& x_scale, thread float& inv_x_scale) {
          const uint exp_bits = as_type<uint>(maxAbs) & 0x7f800000u;
          if (exp_bits >= 0x00800000u && exp_bits < 0x7f800000u) {
            const uint clamped = min(exp_bits, 0x7e800000u);
            x_scale = as_type<float>(clamped);
            inv_x_scale = as_type<float>(0x7f000000u - clamped);
          } else {
            x_scale = 1.0f;
            inv_x_scale = 1.0f;
          }
        }

        #if Q4N_EXPERT_FP16 == 1
        // Apple9 dual-issue FP32 + FP16 half2 4-bit routed expert unpack:
        // word 0 (elements 0..7) accumulates on the FP32 pipe; word 1 (elements
        // 8..15) extracts integer nibbles 0..15 into half2 (never dividing x by
        // 4096 in FP16) and widens to float before scale/bias.
        struct Q4NExpVec4 {
          float xf[8];
          q4n_exp_h4 xh_even;
          q4n_exp_h4 xh_odd;
          float xh_scale;
          float sum;
        };

        template <typename XP>
        inline Q4NExpVec4 q4n_load_exp_4bit(XP x) {
          Q4NExpVec4 v;
          float sum = 0.0f;
          #pragma clang loop unroll(full)
          for (int i = 0; i < 8; i += 4) {
            const float x0 = float(x[i]);
            const float x1 = float(x[i + 1]);
            const float x2 = float(x[i + 2]);
            const float x3 = float(x[i + 3]);
            sum += x0 + x1 + x2 + x3;
            v.xf[i] = x0;
            v.xf[i + 1] = x1 / 16.0f;
            v.xf[i + 2] = x2 / 256.0f;
            v.xf[i + 3] = x3 / 4096.0f;
          }
          const float x8 = float(x[8]), x9 = float(x[9]), x10 = float(x[10]), x11 = float(x[11]);
          const float x12 = float(x[12]), x13 = float(x[13]), x14 = float(x[14]), x15 = float(x[15]);
          sum += (x8 + x9 + x10 + x11) + (x12 + x13 + x14 + x15);
          const float maxAbs = max(
              max(max(abs(x8), abs(x9)), max(abs(x10), abs(x11))),
              max(max(abs(x12), abs(x13)), max(abs(x14), abs(x15))));
          float x_scale, inv_scale;
          q4n_pow2_scale(maxAbs, x_scale, inv_scale);
          v.xh_even = q4n_exp_h4(
              q4n_exp_h(x8 * inv_scale), q4n_exp_h(x10 * inv_scale),
              q4n_exp_h(x12 * inv_scale), q4n_exp_h(x14 * inv_scale));
          v.xh_odd = q4n_exp_h4(
              q4n_exp_h(x9 * inv_scale), q4n_exp_h(x11 * inv_scale),
              q4n_exp_h(x13 * inv_scale), q4n_exp_h(x15 * inv_scale));
          v.xh_scale = x_scale;
          v.sum = sum;
          return v;
        }

        inline float q4n_qdot_exp_4bit(
            const device uint8_t* w, const thread Q4NExpVec4& v, float scale, float bias) {
          const device uint32_t* ws = (const device uint32_t*)w;
          const uint32_t d0 = ws[0];
          const uchar4 d1 = as_type<uchar4>(ws[1]);
          const uint16_t lo0 = uint16_t(d0);
          const uint16_t hi0 = uint16_t(d0 >> 16);
          const q4n_exp_h4 w1_even = q4n_exp_h4(d1 & uchar4(0x0fu));
          const q4n_exp_h4 w1_odd = q4n_exp_h4(d1 >> uchar4(4));

          float acc_f0 = v.xf[0] * float(lo0 & 0x000fu);
          q4n_exp_h2 acc_h0 = v.xh_even.xy * w1_even.xy;
          acc_f0 = fma(v.xf[1], float(lo0 & 0x00f0u), acc_f0);
          q4n_exp_h2 acc_h1 = v.xh_odd.xy * w1_odd.xy;
          acc_f0 = fma(v.xf[2], float(lo0 & 0x0f00u), acc_f0);
          acc_h0 = fma(v.xh_even.zw, w1_even.zw, acc_h0);
          acc_f0 = fma(v.xf[3], float(lo0 & 0xf000u), acc_f0);
          acc_h1 = fma(v.xh_odd.zw, w1_odd.zw, acc_h1);

          float acc_f1 = v.xf[4] * float(hi0 & 0x000fu);
          acc_f1 = fma(v.xf[5], float(hi0 & 0x00f0u), acc_f1);
          acc_f1 = fma(v.xf[6], float(hi0 & 0x0f00u), acc_f1);
          acc_f1 = fma(v.xf[7], float(hi0 & 0xf000u), acc_f1);

          const q4n_exp_h2 acc_h = acc_h0 + acc_h1;
          const float acc = (acc_f0 + acc_f1) + (float(acc_h.x) + float(acc_h.y)) * v.xh_scale;
          return scale * acc + v.sum * bias;
        }

        // Apple9 dual-issue FP32 + FP16 half2 3-bit expert unpack:
        // elements 0..7 accumulate on the FP32 pipe with exact power-of-two
        // pre-scaling (zero shifts on 7 of 8 weights); elements 8..15 unpack
        // exact 3-bit integers (0..7) into half2 via bit-level IEEE-754 bias
        // construction with zero int->half conversions and widen to float
        // before power-of-two rescaling and scale/bias.
        struct Q4NExpVec3 {
          float xf[8];
          q4n_exp_h4 xh_a;
          q4n_exp_h4 xh_b;
          float xh_scale;
          float sum;
        };

        template <typename XP>
        inline Q4NExpVec3 q4n_load_exp_3bit(XP x) {
          Q4NExpVec3 v;
          const float x0 = float(x[0]), x1 = float(x[1]), x2 = float(x[2]), x3 = float(x[3]);
          const float x4 = float(x[4]), x5 = float(x[5]), x6 = float(x[6]), x7 = float(x[7]);
          const float x8 = float(x[8]), x9 = float(x[9]), x10 = float(x[10]), x11 = float(x[11]);
          const float x12 = float(x[12]), x13 = float(x[13]), x14 = float(x[14]), x15 = float(x[15]);
          v.sum = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7)
              + (x8 + x9 + x10 + x11) + (x12 + x13 + x14 + x15);
          v.xf[0] = x0;
          v.xf[1] = x1 * (1.0f / 8.0f);
          v.xf[2] = x2 * (1.0f / 64.0f);
          v.xf[3] = x3 * (1.0f / 512.0f);
          v.xf[4] = x4 * (1.0f / 4096.0f);
          v.xf[5] = x5;
          v.xf[6] = x6 * (1.0f / 4.0f);
          v.xf[7] = x7 * (1.0f / 32.0f);
          const float maxAbs = max(
              max(max(abs(x8), abs(x9)), max(abs(x10), abs(x11))),
              max(max(abs(x12), abs(x13)), max(abs(x14), abs(x15))));
          float x_scale, inv_scale;
          q4n_pow2_scale(maxAbs, x_scale, inv_scale);
          v.xh_a = q4n_exp_h4(
              q4n_exp_h(x8 * inv_scale), q4n_exp_h(x9 * inv_scale),
              q4n_exp_h(x10 * inv_scale), q4n_exp_h(x11 * inv_scale));
          v.xh_b = q4n_exp_h4(
              q4n_exp_h(x12 * inv_scale), q4n_exp_h(x13 * inv_scale),
              q4n_exp_h(x14 * inv_scale), q4n_exp_h(x15 * inv_scale));
          v.xh_scale = x_scale;
          return v;
        }

        inline float q4n_qdot_exp_3bit(
            const device uint8_t* w, const thread Q4NExpVec3& v, float scale, float bias) {
          uint16_t u0, u1, u2;
          q4n_load_u16x3(w, u0, u1, u2);
          const ushort u1s = u1 >> 8;
          const ushort u2s = u2 >> 10;
        #if defined(Q4N_F32) && Q4N_F32
          const q4n_exp_h2 w4 = q4n_exp_h2(float(u1s & 0x0007u), float((u1s >> 3) & 0x0007u));
          const q4n_exp_h2 w5 = q4n_exp_h2(float((u1 >> 14) | ((u2 & 0x0001u) << 2)), float((u2 >> 1) & 0x0007u));
          const q4n_exp_h2 w6 = q4n_exp_h2(float((u2 >> 4) & 0x0007u), float((u2 >> 7) & 0x0007u));
          const q4n_exp_h2 w7 = q4n_exp_h2(float(u2s & 0x0007u), float(u2 >> 13));
        #else
          const q4n_exp_h2 w4 = as_type<half2>(ushort2((u1s & 0x0007u) | 0x6400u, (u1s & 0x0038u) | 0x5800u))
              - half2(1024.0h, 128.0h);
          const q4n_exp_h2 w5 = as_type<half2>(ushort2(((u1 >> 14) | ((u2 & 0x0001u) << 2)) | 0x6400u, (u2 & 0x000eu) | 0x6000u))
              - half2(1024.0h, 512.0h);
          const q4n_exp_h2 w6 = as_type<half2>(ushort2((u2 & 0x0070u) | 0x5400u, (u2 & 0x0380u) | 0x4800u))
              - half2(64.0h, 8.0h);
          const q4n_exp_h2 w7 = as_type<half2>(ushort2((u2s & 0x0007u) | 0x6400u, (u2s & 0x0038u) | 0x5800u))
              - half2(1024.0h, 128.0h);
        #endif

          float acc_f0 = v.xf[0] * float(u0 & 0x0007u);
          q4n_exp_h2 acc_h0 = v.xh_a.xy * w4;
          acc_f0 = fma(v.xf[1], float(u0 & 0x0038u), acc_f0);
          q4n_exp_h2 acc_h1 = v.xh_a.zw * w5;
          acc_f0 = fma(v.xf[2], float(u0 & 0x01c0u), acc_f0);
          acc_h0 = fma(v.xh_b.xy, w6, acc_h0);
          acc_f0 = fma(v.xf[3], float(u0 & 0x0e00u), acc_f0);
          acc_h1 = fma(v.xh_b.zw, w7, acc_h1);

          float acc_f1 = v.xf[4] * float(u0 & 0x7000u);
          acc_f1 = fma(v.xf[5], float((u0 >> 15) | ((u1 & 0x0003u) << 1)), acc_f1);
          acc_f1 = fma(v.xf[6], float(u1 & 0x001cu), acc_f1);
          acc_f1 = fma(v.xf[7], float(u1 & 0x00e0u), acc_f1);

          const q4n_exp_h2 acc_h = acc_h0 + acc_h1;
          const float acc = (acc_f0 + acc_f1) + (float(acc_h.x) + float(acc_h.y)) * v.xh_scale;
          return scale * acc + v.sum * bias;
        }

        // Apple9 dual-issue FP32 + FP16 half2 8-bit shared expert unpack (`F-B5`):
        // elements 0..3 accumulate on FP32; elements 4..7 unpack exact 8-bit
        // integers (0..255, exact in IEEE-754 binary16) into half2 and widen
        // to float before power-of-two rescaling and scale/bias.
        struct Q4NExpVec8 {
          float xf[4];
          q4n_exp_h4 xh;
          float xh_scale;
          float sum;
        };

        template <typename XP>
        inline Q4NExpVec8 q4n_load_exp_8bit(XP x) {
          Q4NExpVec8 v;
          const float x0 = float(x[0]), x1 = float(x[1]), x2 = float(x[2]), x3 = float(x[3]);
          const float x4 = float(x[4]), x5 = float(x[5]), x6 = float(x[6]), x7 = float(x[7]);
          v.sum = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
          v.xf[0] = x0;
          v.xf[1] = x1;
          v.xf[2] = x2;
          v.xf[3] = x3;
          const float maxAbs = max(max(abs(x4), abs(x5)), max(abs(x6), abs(x7)));
          float x_scale, inv_scale;
          q4n_pow2_scale(maxAbs, x_scale, inv_scale);
          v.xh = q4n_exp_h4(
              q4n_exp_h(x4 * inv_scale), q4n_exp_h(x5 * inv_scale),
              q4n_exp_h(x6 * inv_scale), q4n_exp_h(x7 * inv_scale));
          v.xh_scale = x_scale;
          return v;
        }

        inline float q4n_qdot_exp_8bit(
            const device uint8_t* w, const thread Q4NExpVec8& v, float scale, float bias) {
          uint32_t d0, d1;
          if ((uintptr_t(w) & 7u) == 0u) {
            const uint2 d = *(const device uint2*)w;
            d0 = d.x;
            d1 = d.y;
          } else {
            const device uint32_t* ws = (const device uint32_t*)w;
            d0 = ws[0];
            d1 = ws[1];
          }
          const q4n_exp_h4 w1 = q4n_exp_h4(as_type<uchar4>(d1));
          float acc_f = v.xf[0] * float(d0 & 0xffu);
          q4n_exp_h2 acc_h = v.xh.xy * w1.xy;
          acc_f = fma(v.xf[1], float((d0 >> 8) & 0xffu), acc_f);
          acc_h = fma(v.xh.zw, w1.zw, acc_h);
          acc_f = fma(v.xf[2], float((d0 >> 16) & 0xffu), acc_f);
          acc_f = fma(v.xf[3], float(d0 >> 24), acc_f);
          const float acc = acc_f + (float(acc_h.x) + float(acc_h.y)) * v.xh_scale;
          return scale * acc + v.sum * bias;
        }
        #else
        // Apple10 pure FP16 half2 4-bit routed expert unpack: extracts all 16
        // integer nibbles (0..15) into half2/half4 vectors and widens to float
        // before power-of-two rescaling and scale/bias application.
        struct Q4NExpVec4 {
          q4n_exp_h4 xh_even0;
          q4n_exp_h4 xh_odd0;
          q4n_exp_h4 xh_even1;
          q4n_exp_h4 xh_odd1;
          float xh_scale;
          float sum;
        };

        template <typename XP>
        inline Q4NExpVec4 q4n_load_exp_4bit(XP x) {
          Q4NExpVec4 v;
          float xf[16];
          float sum = 0.0f;
          float maxAbs = 0.0f;
          #pragma clang loop unroll(full)
          for (int i = 0; i < 16; i += 4) {
            const float x0 = float(x[i]);
            const float x1 = float(x[i + 1]);
            const float x2 = float(x[i + 2]);
            const float x3 = float(x[i + 3]);
            xf[i] = x0;
            xf[i + 1] = x1;
            xf[i + 2] = x2;
            xf[i + 3] = x3;
            sum += x0 + x1 + x2 + x3;
            maxAbs = max(maxAbs, max(max(abs(x0), abs(x1)), max(abs(x2), abs(x3))));
          }
          float x_scale, inv_scale;
          q4n_pow2_scale(maxAbs, x_scale, inv_scale);
          v.xh_even0 = q4n_exp_h4(
              q4n_exp_h(xf[0] * inv_scale), q4n_exp_h(xf[2] * inv_scale),
              q4n_exp_h(xf[4] * inv_scale), q4n_exp_h(xf[6] * inv_scale));
          v.xh_odd0 = q4n_exp_h4(
              q4n_exp_h(xf[1] * inv_scale), q4n_exp_h(xf[3] * inv_scale),
              q4n_exp_h(xf[5] * inv_scale), q4n_exp_h(xf[7] * inv_scale));
          v.xh_even1 = q4n_exp_h4(
              q4n_exp_h(xf[8] * inv_scale), q4n_exp_h(xf[10] * inv_scale),
              q4n_exp_h(xf[12] * inv_scale), q4n_exp_h(xf[14] * inv_scale));
          v.xh_odd1 = q4n_exp_h4(
              q4n_exp_h(xf[9] * inv_scale), q4n_exp_h(xf[11] * inv_scale),
              q4n_exp_h(xf[13] * inv_scale), q4n_exp_h(xf[15] * inv_scale));
          v.xh_scale = x_scale;
          v.sum = sum;
          return v;
        }

        inline float q4n_qdot_exp_4bit(
            const device uint8_t* w, const thread Q4NExpVec4& v, float scale, float bias) {
          const device uint32_t* ws = (const device uint32_t*)w;
          const uchar4 d0 = as_type<uchar4>(ws[0]);
          const uchar4 d1 = as_type<uchar4>(ws[1]);
          const q4n_exp_h4 w0_even = q4n_exp_h4(d0 & uchar4(0x0fu));
          const q4n_exp_h4 w0_odd = q4n_exp_h4(d0 >> uchar4(4));
          const q4n_exp_h4 w1_even = q4n_exp_h4(d1 & uchar4(0x0fu));
          const q4n_exp_h4 w1_odd = q4n_exp_h4(d1 >> uchar4(4));

          q4n_exp_h2 acc0 = v.xh_even0.xy * w0_even.xy;
          q4n_exp_h2 acc1 = v.xh_odd0.xy * w0_odd.xy;
          acc0 = fma(v.xh_even0.zw, w0_even.zw, acc0);
          acc1 = fma(v.xh_odd0.zw, w0_odd.zw, acc1);
          acc0 = fma(v.xh_even1.xy, w1_even.xy, acc0);
          acc1 = fma(v.xh_odd1.xy, w1_odd.xy, acc1);
          acc0 = fma(v.xh_even1.zw, w1_even.zw, acc0);
          acc1 = fma(v.xh_odd1.zw, w1_odd.zw, acc1);

          const q4n_exp_h2 acc_h = acc0 + acc1;
          const float acc = (float(acc_h.x) + float(acc_h.y)) * v.xh_scale;
          return scale * acc + v.sum * bias;
        }

        // Apple10 pure FP16 half2 3-bit expert unpack: extracts all 16 exact
        // 3-bit integers (0..7) into half2 via bit-level IEEE-754 exponent
        // construction + bias subtraction (3 shifts across 16 weights, zero
        // int->half conversions) and widens to float before power-of-two
        // rescaling and scale/bias application.
        struct Q4NExpVec3 {
          q4n_exp_h4 xh0;
          q4n_exp_h4 xh1;
          q4n_exp_h4 xh2;
          q4n_exp_h4 xh3;
          float xh_scale;
          float sum;
        };

        template <typename XP>
        inline Q4NExpVec3 q4n_load_exp_3bit(XP x) {
          Q4NExpVec3 v;
          float xf[16];
          float sum = 0.0f;
          float maxAbs = 0.0f;
          #pragma clang loop unroll(full)
          for (int i = 0; i < 16; i += 4) {
            const float x0 = float(x[i]);
            const float x1 = float(x[i + 1]);
            const float x2 = float(x[i + 2]);
            const float x3 = float(x[i + 3]);
            xf[i] = x0;
            xf[i + 1] = x1;
            xf[i + 2] = x2;
            xf[i + 3] = x3;
            sum += x0 + x1 + x2 + x3;
            maxAbs = max(maxAbs, max(max(abs(x0), abs(x1)), max(abs(x2), abs(x3))));
          }
          float x_scale, inv_scale;
          q4n_pow2_scale(maxAbs, x_scale, inv_scale);
          v.xh0 = q4n_exp_h4(
              q4n_exp_h(xf[0] * inv_scale), q4n_exp_h(xf[1] * inv_scale),
              q4n_exp_h(xf[2] * inv_scale), q4n_exp_h(xf[3] * inv_scale));
          v.xh1 = q4n_exp_h4(
              q4n_exp_h(xf[4] * inv_scale), q4n_exp_h(xf[5] * inv_scale),
              q4n_exp_h(xf[6] * inv_scale), q4n_exp_h(xf[7] * inv_scale));
          v.xh2 = q4n_exp_h4(
              q4n_exp_h(xf[8] * inv_scale), q4n_exp_h(xf[9] * inv_scale),
              q4n_exp_h(xf[10] * inv_scale), q4n_exp_h(xf[11] * inv_scale));
          v.xh3 = q4n_exp_h4(
              q4n_exp_h(xf[12] * inv_scale), q4n_exp_h(xf[13] * inv_scale),
              q4n_exp_h(xf[14] * inv_scale), q4n_exp_h(xf[15] * inv_scale));
          v.xh_scale = x_scale;
          v.sum = sum;
          return v;
        }

        inline float q4n_qdot_exp_3bit(
            const device uint8_t* w, const thread Q4NExpVec3& v, float scale, float bias) {
          uint16_t u0, u1, u2;
          q4n_load_u16x3(w, u0, u1, u2);
          const ushort u0s = u0 >> 9;
          const ushort u1s = u1 >> 8;
          const ushort u2s = u2 >> 10;
        #if defined(Q4N_F32) && Q4N_F32
          const q4n_exp_h2 w0 = q4n_exp_h2(float(u0 & 0x0007u), float((u0 >> 3) & 0x0007u));
          const q4n_exp_h2 w1 = q4n_exp_h2(float((u0 >> 6) & 0x0007u), float(u0s & 0x0007u));
          const q4n_exp_h2 w2 = q4n_exp_h2(float((u0s >> 3) & 0x0007u), float((u0 >> 15) | ((u1 & 0x0003u) << 1)));
          const q4n_exp_h2 w3 = q4n_exp_h2(float((u1 >> 2) & 0x0007u), float((u1 >> 5) & 0x0007u));
          const q4n_exp_h2 w4 = q4n_exp_h2(float(u1s & 0x0007u), float((u1s >> 3) & 0x0007u));
          const q4n_exp_h2 w5 = q4n_exp_h2(float((u1 >> 14) | ((u2 & 0x0001u) << 2)), float((u2 >> 1) & 0x0007u));
          const q4n_exp_h2 w6 = q4n_exp_h2(float((u2 >> 4) & 0x0007u), float((u2 >> 7) & 0x0007u));
          const q4n_exp_h2 w7 = q4n_exp_h2(float(u2s & 0x0007u), float(u2 >> 13));
        #else
          const q4n_exp_h2 w0 = as_type<half2>(ushort2((u0 & 0x0007u) | 0x6400u, (u0 & 0x0038u) | 0x5800u))
              - half2(1024.0h, 128.0h);
          const q4n_exp_h2 w1 = as_type<half2>(ushort2((u0 & 0x01c0u) | 0x4c00u, (u0s & 0x0007u) | 0x6400u))
              - half2(16.0h, 1024.0h);
          const q4n_exp_h2 w2 = as_type<half2>(ushort2((u0s & 0x0038u) | 0x5800u, ((u0 >> 15) | ((u1 & 0x0003u) << 1)) | 0x6400u))
              - half2(128.0h, 1024.0h);
          const q4n_exp_h2 w3 = as_type<half2>(ushort2((u1 & 0x001cu) | 0x5c00u, (u1 & 0x00e0u) | 0x5000u))
              - half2(256.0h, 32.0h);
          const q4n_exp_h2 w4 = as_type<half2>(ushort2((u1s & 0x0007u) | 0x6400u, (u1s & 0x0038u) | 0x5800u))
              - half2(1024.0h, 128.0h);
          const q4n_exp_h2 w5 = as_type<half2>(ushort2(((u1 >> 14) | ((u2 & 0x0001u) << 2)) | 0x6400u, (u2 & 0x000eu) | 0x6000u))
              - half2(1024.0h, 512.0h);
          const q4n_exp_h2 w6 = as_type<half2>(ushort2((u2 & 0x0070u) | 0x5400u, (u2 & 0x0380u) | 0x4800u))
              - half2(64.0h, 8.0h);
          const q4n_exp_h2 w7 = as_type<half2>(ushort2((u2s & 0x0007u) | 0x6400u, (u2s & 0x0038u) | 0x5800u))
              - half2(1024.0h, 128.0h);
        #endif

          q4n_exp_h2 acc0 = v.xh0.xy * w0;
          q4n_exp_h2 acc1 = v.xh0.zw * w1;
          acc0 = fma(v.xh1.xy, w2, acc0);
          acc1 = fma(v.xh1.zw, w3, acc1);
          acc0 = fma(v.xh2.xy, w4, acc0);
          acc1 = fma(v.xh2.zw, w5, acc1);
          acc0 = fma(v.xh3.xy, w6, acc0);
          acc1 = fma(v.xh3.zw, w7, acc1);

          const q4n_exp_h2 acc_h = acc0 + acc1;
          const float acc = (float(acc_h.x) + float(acc_h.y)) * v.xh_scale;
          return scale * acc + v.sum * bias;
        }

        // Apple10 pure FP16 half2 8-bit shared expert unpack (`F-B5`):
        // all 8 exact 8-bit integers (0..255) convert losslessly to binary16
        // and accumulate in half2 with power-of-two activation scaling.
        struct Q4NExpVec8 {
          q4n_exp_h4 xh0;
          q4n_exp_h4 xh1;
          float xh_scale;
          float sum;
        };

        template <typename XP>
        inline Q4NExpVec8 q4n_load_exp_8bit(XP x) {
          Q4NExpVec8 v;
          const float x0 = float(x[0]), x1 = float(x[1]), x2 = float(x[2]), x3 = float(x[3]);
          const float x4 = float(x[4]), x5 = float(x[5]), x6 = float(x[6]), x7 = float(x[7]);
          v.sum = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
          const float maxAbs = max(
              max(max(abs(x0), abs(x1)), max(abs(x2), abs(x3))),
              max(max(abs(x4), abs(x5)), max(abs(x6), abs(x7))));
          float x_scale, inv_scale;
          q4n_pow2_scale(maxAbs, x_scale, inv_scale);
          v.xh0 = q4n_exp_h4(
              q4n_exp_h(x0 * inv_scale), q4n_exp_h(x1 * inv_scale),
              q4n_exp_h(x2 * inv_scale), q4n_exp_h(x3 * inv_scale));
          v.xh1 = q4n_exp_h4(
              q4n_exp_h(x4 * inv_scale), q4n_exp_h(x5 * inv_scale),
              q4n_exp_h(x6 * inv_scale), q4n_exp_h(x7 * inv_scale));
          v.xh_scale = x_scale;
          return v;
        }

        inline float q4n_qdot_exp_8bit(
            const device uint8_t* w, const thread Q4NExpVec8& v, float scale, float bias) {
          uint32_t d0, d1;
          if ((uintptr_t(w) & 7u) == 0u) {
            const uint2 d = *(const device uint2*)w;
            d0 = d.x;
            d1 = d.y;
          } else {
            const device uint32_t* ws = (const device uint32_t*)w;
            d0 = ws[0];
            d1 = ws[1];
          }
          const q4n_exp_h4 w0 = q4n_exp_h4(as_type<uchar4>(d0));
          const q4n_exp_h4 w1 = q4n_exp_h4(as_type<uchar4>(d1));
          q4n_exp_h2 acc0 = v.xh0.xy * w0.xy;
          q4n_exp_h2 acc1 = v.xh0.zw * w0.zw;
          acc0 = fma(v.xh1.xy, w1.xy, acc0);
          acc1 = fma(v.xh1.zw, w1.zw, acc1);
          const q4n_exp_h2 acc_h = acc0 + acc1;
          const float acc = (float(acc_h.x) + float(acc_h.y)) * v.xh_scale;
          return scale * acc + v.sum * bias;
        }
        #endif

        template <int GS, typename XP>
        inline void q4n_rows_exp_4bit(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, XP x, int k0, int k1, uint lane, thread float* result) {
          constexpr int scale_step = GS / 16;
          const int in_vec_size_w = K / 2;
          const int in_vec_size_g = K / GS;
          int off_w[4];
          int off_g[4];
          for (int r = 0; r < 4; ++r) {
            const int row = min(row0 + r, rows - 1);
            off_w[r] = row * in_vec_size_w;
            off_g[r] = row * in_vec_size_g;
          }
          const device uint8_t* ws = w + (k0 / 2) + lane * 8;
          const device bfloat* sc = scales + k0 / GS + lane / scale_step;
          const device bfloat* bi = biases + k0 / GS + lane / scale_step;
          XP xs = x + k0 + int(lane) * 16;
          for (int k = k0; k < k1; k += 512) {
            const Q4NExpVec4 v = q4n_load_exp_4bit(xs);
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
              result[r] += q4n_qdot_exp_4bit(
                  ws + off_w[r], v, float(sc[off_g[r]]), float(bi[off_g[r]]));
            }
            ws += 256;
            sc += 512 / GS;
            bi += 512 / GS;
            xs = xs + 512;
          }
        }

        template <typename XP>
        inline void q4n_rows_exp_4bit_any(
            int gs, const device uint8_t* w, const device bfloat* scales,
            const device bfloat* biases, int K, int row0, int rows, XP x, int k0, int k1,
            uint lane, thread float* result) {
          if (gs == 64) {
            q4n_rows_exp_4bit<64>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          } else if (gs == 128) {
            q4n_rows_exp_4bit<128>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          } else if (gs == 32) {
            q4n_rows_exp_4bit<32>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          }
        }

        template <int GS, typename XP>
        inline void q4n_rows_exp_3bit(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, XP x, int k0, int k1, uint lane, thread float* result) {
          constexpr int scale_step = GS / 16;
          const int in_vec_size_w = (K / 8) * 3;
          const int in_vec_size_g = K / GS;
          int off_w[4];
          int off_g[4];
          for (int r = 0; r < 4; ++r) {
            const int row = min(row0 + r, rows - 1);
            off_w[r] = row * in_vec_size_w;
            off_g[r] = row * in_vec_size_g;
          }
          const device uint8_t* ws = w + (k0 / 8) * 3 + lane * 6;
          const device bfloat* sc = scales + k0 / GS + lane / scale_step;
          const device bfloat* bi = biases + k0 / GS + lane / scale_step;
          XP xs = x + k0 + int(lane) * 16;
          for (int k = k0; k < k1; k += 512) {
            const Q4NExpVec3 v = q4n_load_exp_3bit(xs);
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
              result[r] += q4n_qdot_exp_3bit(
                  ws + off_w[r], v, float(sc[off_g[r]]), float(bi[off_g[r]]));
            }
            ws += 192;
            sc += 512 / GS;
            bi += 512 / GS;
            xs = xs + 512;
          }
        }

        template <typename XP>
        inline void q4n_rows_exp_3bit_any(
            int gs, const device uint8_t* w, const device bfloat* scales,
            const device bfloat* biases, int K, int row0, int rows, XP x, int k0, int k1,
            uint lane, thread float* result) {
          if (gs == 64) {
            q4n_rows_exp_3bit<64>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          } else if (gs == 128) {
            q4n_rows_exp_3bit<128>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          } else if (gs == 32) {
            q4n_rows_exp_3bit<32>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          }
        }

        template <int GS, typename XP>
        inline void q4n_rows_exp_8bit(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, XP x, int k0, int k1, uint lane, thread float* result) {
          constexpr int scale_step = GS / 8;
          const int in_vec_size_w = K;
          const int in_vec_size_g = K / GS;
          int off_w[4];
          int off_g[4];
          for (int r = 0; r < 4; ++r) {
            const int row = min(row0 + r, rows - 1);
            off_w[r] = row * in_vec_size_w;
            off_g[r] = row * in_vec_size_g;
          }
          const device uint8_t* ws = w + k0 + lane * 8;
          const device bfloat* sc = scales + k0 / GS + lane / scale_step;
          const device bfloat* bi = biases + k0 / GS + lane / scale_step;
          XP xs = x + k0 + int(lane) * 8;
          for (int k = k0; k < k1; k += 256) {
            const Q4NExpVec8 v = q4n_load_exp_8bit(xs);
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
              result[r] += q4n_qdot_exp_8bit(
                  ws + off_w[r], v, float(sc[off_g[r]]), float(bi[off_g[r]]));
            }
            ws += 256;
            sc += 256 / GS;
            bi += 256 / GS;
            xs = xs + 256;
          }
        }

        template <typename XP>
        inline void q4n_rows_exp_8bit_any(
            int gs, const device uint8_t* w, const device bfloat* scales,
            const device bfloat* biases, int K, int row0, int rows, XP x, int k0, int k1,
            uint lane, thread float* result) {
          if (gs == 128) {
            q4n_rows_exp_8bit<128>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          } else if (gs == 64) {
            q4n_rows_exp_8bit<64>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          } else if (gs == 32) {
            q4n_rows_exp_8bit<32>(w, scales, biases, K, row0, rows, x, k0, k1, lane, result);
          }
        }
        #endif

        // 6. The router's logits, the shared expert's silu(gate) * up and its
        //    scalar gate's logit, by threadgroup range.
        kernel void q4n_router_shared(
            device const q4n_act* x [[buffer(0)]],
            device const bfloat* router [[buffer(1)]],
            device const uint8_t* gw [[buffer(2)]],
            device const bfloat* gs [[buffer(3)]],
            device const bfloat* gb [[buffer(4)]],
            device const uint8_t* uw [[buffer(5)]],
            device const bfloat* us [[buffer(6)]],
            device const bfloat* ub [[buffer(7)]],
            device const uint8_t* ew [[buffer(8)]],
            device const bfloat* es [[buffer(9)]],
            device const bfloat* eb [[buffer(10)]],
            device q4n_act* logits [[buffer(11)]],
            device q4n_act* sharedAct [[buffer(12)]],
            device q4n_act* seg [[buffer(13)]],
            constant Q4NParams& p [[buffer(14)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float gu[2][4];
          const int D = p.D;
          if (int(tg) < p.routerTGs) {
            const int row0 = int(tg) * 8 + int(sg) * 4;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = int(lane) * 8; k < D; k += 256) {
              for (int i = 0; i < 8; ++i) {
                const float xv = float(x[k + i]);
                for (int r = 0; r < 4; ++r) {
                  const int row = min(row0 + r, p.E - 1);
                  acc[r] += xv * float(router[long(row) * D + k + i]);
                }
              }
            }
            for (int r = 0; r < 4; ++r) {
              float v = simd_sum(acc[r]);
              if (lane == 0 && row0 + r < p.E) logits[row0 + r] = q4n_act(v);
            }
          } else if (int(tg) < p.routerTGs + p.sharedTGs) {
            const int row0 = (int(tg) - p.routerTGs) * 4;
            float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (sg == 0) {
              #if Q4N_EXPERT_FP16 != 0
              if (FC_A_BITS == 8 && ((D & 255) == 0)) {
                q4n_rows_exp_8bit_any(FC_A_GS, gw, gs, gb, D, row0, p.Is, x, 0, D, lane, res);
              } else if (FC_A_BITS == 4 && ((D & 511) == 0)) {
                q4n_rows_exp_4bit_any(FC_A_GS, gw, gs, gb, D, row0, p.Is, x, 0, D, lane, res);
              } else if (FC_A_BITS == 3 && ((D & 511) == 0)) {
                q4n_rows_exp_3bit_any(FC_A_GS, gw, gs, gb, D, row0, p.Is, x, 0, D, lane, res);
              } else
              #endif
              {
                q4n_rows_any(FC_A_BITS, FC_A_GS, gw, gs, gb, D, row0, p.Is, x, 0, D, lane, res);
              }
            } else {
              #if Q4N_EXPERT_FP16 != 0
              if (FC_C_BITS == 8 && ((D & 255) == 0)) {
                q4n_rows_exp_8bit_any(FC_C_GS, uw, us, ub, D, row0, p.Is, x, 0, D, lane, res);
              } else if (FC_C_BITS == 4 && ((D & 511) == 0)) {
                q4n_rows_exp_4bit_any(FC_C_GS, uw, us, ub, D, row0, p.Is, x, 0, D, lane, res);
              } else if (FC_C_BITS == 3 && ((D & 511) == 0)) {
                q4n_rows_exp_3bit_any(FC_C_GS, uw, us, ub, D, row0, p.Is, x, 0, D, lane, res);
              } else
              #endif
              {
                q4n_rows_any(FC_C_BITS, FC_C_GS, uw, us, ub, D, row0, p.Is, x, 0, D, lane, res);
              }
            }
            for (int r = 0; r < 4; ++r) {
              float v = simd_sum(res[r]);
              if (lane == 0) gu[sg][r] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 4 && row0 + int(tid) < p.Is) {
              sharedAct[row0 + int(tid)] = q4n_silu_mul(q4n_act(gu[0][tid]), q4n_act(gu[1][tid]));
            }
          } else if (sg == 0) {
            float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            q4n_rows_any(FC_B_BITS, FC_B_GS, ew, es, eb, D, 0, 1, x, 0, D, lane, res);
            float v = simd_sum(res[0]);
            if (lane == 0) seg[0] = q4n_act(v);
          }
        }

        // 8. The gate and up rows of routed expert j = threadgroup y,
        //    indexed by its id.
        kernel void q4n_experts_gate_up(
            device const q4n_act* x [[buffer(0)]],
            device const int* ids [[buffer(1)]],
            device const uint8_t* gw [[buffer(2)]],
            device const bfloat* gs [[buffer(3)]],
            device const bfloat* gb [[buffer(4)]],
            device const uint8_t* uw [[buffer(5)]],
            device const bfloat* us [[buffer(6)]],
            device const bfloat* ub [[buffer(7)]],
            device q4n_act* act [[buffer(8)]],
            constant Q4NParams& p [[buffer(9)]],
            uint3 tgp [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint3 tgDims [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float gu[2][32];
          const int j = int(tgp.y);
          const long e = long(ids[j]);
          const int RG = int(tgDims.x) / 64;
          const int rg = int(sg) / 2;
          const int which = int(sg) % 2;
          const int row0 = int(tgp.x) * RG * 4 + rg * 4;
          if (FC_A_BITS == 4 && FC_B_BITS == 4 && FC_A_GS == FC_B_GS) {
            const int D = p.D;
            const int in_vec_size_w = D / 2;
            const int in_vec_size_g = D / FC_A_GS;
            const long wstride = long(p.I) * long(in_vec_size_w);
            const long gstride = long(p.I) * long(in_vec_size_g);
            const int scale_step = FC_A_GS / 16;
            const int r0 = min(row0, p.I - 1);
            const int r1 = min(row0 + 1, p.I - 1);
            const int r2 = min(row0 + 2, p.I - 1);
            const int r3 = min(row0 + 3, p.I - 1);
            const device uint8_t* W = (which == 0 ? gw : uw) + e * wstride + lane * 8;
            const device bfloat* SC = (which == 0 ? gs : us) + e * gstride + lane / scale_step;
            const device bfloat* BI = (which == 0 ? gb : ub) + e * gstride + lane / scale_step;
            float res0 = 0.0f, res1 = 0.0f, res2 = 0.0f, res3 = 0.0f;
            #if Q4N_EXPERT_FP16 != 0
            for (int k = 0; k < D; k += 512) {
              const Q4NExpVec4 v = q4n_load_exp_4bit(x + k + int(lane) * 16);
              const int kw = k / 2;
              const int kg = k / FC_A_GS;
              res0 += q4n_qdot_exp_4bit(
                  W + r0 * in_vec_size_w + kw, v, float(SC[r0 * in_vec_size_g + kg]),
                  float(BI[r0 * in_vec_size_g + kg]));
              res1 += q4n_qdot_exp_4bit(
                  W + r1 * in_vec_size_w + kw, v, float(SC[r1 * in_vec_size_g + kg]),
                  float(BI[r1 * in_vec_size_g + kg]));
              res2 += q4n_qdot_exp_4bit(
                  W + r2 * in_vec_size_w + kw, v, float(SC[r2 * in_vec_size_g + kg]),
                  float(BI[r2 * in_vec_size_g + kg]));
              res3 += q4n_qdot_exp_4bit(
                  W + r3 * in_vec_size_w + kw, v, float(SC[r3 * in_vec_size_g + kg]),
                  float(BI[r3 * in_vec_size_g + kg]));
            }
            #else
            thread float x_thread[16];
            for (int k = 0; k < D; k += 512) {
              const float sum = q4n_load_vector_4bit<device const q4n_act*, float>(
                  x + k + int(lane) * 16, x_thread);
              const int kw = k / 2;
              const int kg = k / FC_A_GS;
              res0 += q4n_qdot_4bit_u32<float>(
                  W + r0 * in_vec_size_w + kw, x_thread, float(SC[r0 * in_vec_size_g + kg]),
                  float(BI[r0 * in_vec_size_g + kg]), sum);
              res1 += q4n_qdot_4bit_u32<float>(
                  W + r1 * in_vec_size_w + kw, x_thread, float(SC[r1 * in_vec_size_g + kg]),
                  float(BI[r1 * in_vec_size_g + kg]), sum);
              res2 += q4n_qdot_4bit_u32<float>(
                  W + r2 * in_vec_size_w + kw, x_thread, float(SC[r2 * in_vec_size_g + kg]),
                  float(BI[r2 * in_vec_size_g + kg]), sum);
              res3 += q4n_qdot_4bit_u32<float>(
                  W + r3 * in_vec_size_w + kw, x_thread, float(SC[r3 * in_vec_size_g + kg]),
                  float(BI[r3 * in_vec_size_g + kg]), sum);
            }
            #endif
            res0 = simd_sum(res0);
            res1 = simd_sum(res1);
            res2 = simd_sum(res2);
            res3 = simd_sum(res3);
            if (lane == 0) {
              gu[which][rg * 4 + 0] = res0;
              gu[which][rg * 4 + 1] = res1;
              gu[which][rg * 4 + 2] = res2;
              gu[which][rg * 4 + 3] = res3;
            }
          } else if (FC_A_BITS == 3 && FC_B_BITS == 3 && FC_A_GS == FC_B_GS && ((p.D & 511) == 0)) {
            const int D = p.D;
            const int in_vec_size_w = (D / 8) * 3;
            const int in_vec_size_g = D / FC_A_GS;
            const long wstride = long(p.I) * long(in_vec_size_w);
            const long gstride = long(p.I) * long(in_vec_size_g);
            const int scale_step = FC_A_GS / 16;
            const int r0 = min(row0, p.I - 1);
            const int r1 = min(row0 + 1, p.I - 1);
            const int r2 = min(row0 + 2, p.I - 1);
            const int r3 = min(row0 + 3, p.I - 1);
            const device uint8_t* W = (which == 0 ? gw : uw) + e * wstride + lane * 6;
            const device bfloat* SC = (which == 0 ? gs : us) + e * gstride + lane / scale_step;
            const device bfloat* BI = (which == 0 ? gb : ub) + e * gstride + lane / scale_step;
            float res0 = 0.0f, res1 = 0.0f, res2 = 0.0f, res3 = 0.0f;
            #if Q4N_EXPERT_FP16 != 0
            for (int k = 0; k < D; k += 512) {
              const Q4NExpVec3 v = q4n_load_exp_3bit(x + k + int(lane) * 16);
              const int kw = (k / 8) * 3;
              const int kg = k / FC_A_GS;
              res0 += q4n_qdot_exp_3bit(
                  W + r0 * in_vec_size_w + kw, v,
                  float(SC[r0 * in_vec_size_g + kg]), float(BI[r0 * in_vec_size_g + kg]));
              res1 += q4n_qdot_exp_3bit(
                  W + r1 * in_vec_size_w + kw, v,
                  float(SC[r1 * in_vec_size_g + kg]), float(BI[r1 * in_vec_size_g + kg]));
              res2 += q4n_qdot_exp_3bit(
                  W + r2 * in_vec_size_w + kw, v,
                  float(SC[r2 * in_vec_size_g + kg]), float(BI[r2 * in_vec_size_g + kg]));
              res3 += q4n_qdot_exp_3bit(
                  W + r3 * in_vec_size_w + kw, v,
                  float(SC[r3 * in_vec_size_g + kg]), float(BI[r3 * in_vec_size_g + kg]));
            }
            #else
            thread float x_thread[16];
            for (int k = 0; k < D; k += 512) {
              const float sum = q4n_load_vector_3bit_16<device const q4n_act*, float>(
                  x + k + int(lane) * 16, x_thread);
              const int kw = (k / 8) * 3;
              const int kg = k / FC_A_GS;
              res0 += q4n_qdot_3bit_u16<float>(
                  W + r0 * in_vec_size_w + kw, x_thread,
                  float(SC[r0 * in_vec_size_g + kg]), float(BI[r0 * in_vec_size_g + kg]), sum);
              res1 += q4n_qdot_3bit_u16<float>(
                  W + r1 * in_vec_size_w + kw, x_thread,
                  float(SC[r1 * in_vec_size_g + kg]), float(BI[r1 * in_vec_size_g + kg]), sum);
              res2 += q4n_qdot_3bit_u16<float>(
                  W + r2 * in_vec_size_w + kw, x_thread,
                  float(SC[r2 * in_vec_size_g + kg]), float(BI[r2 * in_vec_size_g + kg]), sum);
              res3 += q4n_qdot_3bit_u16<float>(
                  W + r3 * in_vec_size_w + kw, x_thread,
                  float(SC[r3 * in_vec_size_g + kg]), float(BI[r3 * in_vec_size_g + kg]), sum);
            }
            #endif
            res0 = simd_sum(res0);
            res1 = simd_sum(res1);
            res2 = simd_sum(res2);
            res3 = simd_sum(res3);
            if (lane == 0) {
              gu[which][rg * 4 + 0] = res0;
              gu[which][rg * 4 + 1] = res1;
              gu[which][rg * 4 + 2] = res2;
              gu[which][rg * 4 + 3] = res3;
            }
          } else {
            const int partBits = (which == 0) ? FC_A_BITS : FC_B_BITS;
            const int partGS = (which == 0) ? FC_A_GS : FC_B_GS;
            const long wstride = long(p.I) * long(p.D) * long(partBits) / 8;
            const long gstride = long(p.I) * long(p.D / partGS);
            const device uint8_t* W = (which == 0 ? gw : uw) + e * wstride;
            const device bfloat* SC = (which == 0 ? gs : us) + e * gstride;
            const device bfloat* BI = (which == 0 ? gb : ub) + e * gstride;
            float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #if Q4N_EXPERT_FP16 != 0
            if (partBits == 4 && ((p.D & 511) == 0)) {
              q4n_rows_exp_4bit_any(partGS, W, SC, BI, p.D, row0, p.I, x, 0, p.D, lane, res);
            } else if (partBits == 3 && ((p.D & 511) == 0)) {
              q4n_rows_exp_3bit_any(partGS, W, SC, BI, p.D, row0, p.I, x, 0, p.D, lane, res);
            } else
            #endif
            {
              q4n_rows_any(partBits, partGS, W, SC, BI, p.D, row0, p.I, x, 0, p.D, lane, res);
            }
            for (int r = 0; r < 4; ++r) {
              float v = simd_sum(res[r]);
              if (lane == 0) gu[which][rg * 4 + r] = v;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (int(tid) < RG * 4) {
            const int row = int(tgp.x) * RG * 4 + int(tid);
            if (row < p.I) {
              act[j * p.I + row] = q4n_silu_mul(q4n_act(gu[0][tid]), q4n_act(gu[1][tid]));
            }
          }
        }

        // Hoisted I == 512 (3-bit or 4-bit routed) / Is == 512 (3/4/5/6/8-bit
        // shared) down rows for one simdgroup across p.downQuads quads,
        // matching q4n_rows_any's arithmetic bit for bit. When toPart is false,
        // writes into threadgroup red[sg * 16 + 4 * q + r]; when toPart is true,
        // writes into device part[sg * p.D + row0 + r].
        template <bool toPart>
        inline void q4n_down_512_sg(
            int sg, int rowBase, constant Q4NParams& p, device const q4n_act* act,
            device const q4n_act* sharedAct, device const int* ids, device const uint8_t* dw,
            device const bfloat* ds, device const bfloat* db, device const uint8_t* sw,
            device const bfloat* ss, device const bfloat* sb, uint lane,
            threadgroup float* red, device float* part) {
          if (sg < p.topK) {
            const long e = long(ids[sg]);
            if (FC_A_BITS == 4) {
              const long wstride = long(p.D) * 256;
              const long gstride = long(p.D) * (512 / FC_A_GS);
              const int in_vec_size_g = 512 / FC_A_GS;
              const device uint8_t* ws = dw + e * wstride + lane * 8;
              const device bfloat* sc = ds + e * gstride + lane / (FC_A_GS / 16);
              const device bfloat* bi = db + e * gstride + lane / (FC_A_GS / 16);
              #if Q4N_EXPERT_FP16 != 0
              const Q4NExpVec4 v_exp = q4n_load_exp_4bit(act + sg * 512 + int(lane) * 16);
              #else
              thread float x_thread[16];
              const float sum = q4n_load_vector_4bit<device const q4n_act*, float>(
                  act + sg * 512 + int(lane) * 16, x_thread);
              #endif
              for (int q = 0; q < p.downQuads; ++q) {
                const int row0 = rowBase + 4 * q;
                if (row0 >= p.D) break;
                #pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                  const int row = min(row0 + r, p.D - 1);
                  float acc = 0.0f;
                  #if Q4N_EXPERT_FP16 != 0
                  acc += q4n_qdot_exp_4bit(
                      ws + row * 256, v_exp, float(sc[row * in_vec_size_g]),
                      float(bi[row * in_vec_size_g]));
                  #else
                  acc += q4n_qdot_4bit_u32<float>(
                      ws + row * 256, x_thread, float(sc[row * in_vec_size_g]),
                      float(bi[row * in_vec_size_g]), sum);
                  #endif
                  float v = simd_sum(acc);
                  if (lane == 0) {
                    if (toPart) {
                      if (row0 + r < p.D) part[sg * p.D + row0 + r] = v;
                    } else {
                      red[sg * 16 + 4 * q + r] = v;
                    }
                  }
                }
              }
            } else {
              // 3-bit routed down (I == 512): PACKS = 2 (16 weights = 6 bytes = 3 uint16_t),
              // single scale/bias load and hoisted activations, matching q4n_rows<3, FC_A_GS, 2>
              // (or q4n_rows_exp_3bit under Q4N_EXPERT_FP16).
              const long wstride = long(p.D) * 192;
              const long gstride = long(p.D) * (512 / FC_A_GS);
              const int in_vec_size_g = 512 / FC_A_GS;
              const device uint8_t* ws = dw + e * wstride + lane * 6;
              const device bfloat* sc = ds + e * gstride + lane / (FC_A_GS / 16);
              const device bfloat* bi = db + e * gstride + lane / (FC_A_GS / 16);
              #if Q4N_EXPERT_FP16 != 0
              const Q4NExpVec3 v_exp = q4n_load_exp_3bit(act + sg * 512 + int(lane) * 16);
              #else
              thread float x_thread[16];
              const float sum = q4n_load_vector_3bit_16<device const q4n_act*, float>(
                  act + sg * 512 + int(lane) * 16, x_thread);
              #endif
              for (int q = 0; q < p.downQuads; ++q) {
                const int row0 = rowBase + 4 * q;
                if (row0 >= p.D) break;
                #pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                  const int row = min(row0 + r, p.D - 1);
                  float acc = 0.0f;
                  #if Q4N_EXPERT_FP16 != 0
                  acc += q4n_qdot_exp_3bit(
                      ws + row * 192, v_exp,
                      float(sc[row * in_vec_size_g]), float(bi[row * in_vec_size_g]));
                  #else
                  acc += q4n_qdot_3bit_u16<float>(
                      ws + row * 192, x_thread,
                      float(sc[row * in_vec_size_g]), float(bi[row * in_vec_size_g]), sum);
                  #endif
                  float v = simd_sum(acc);
                  if (lane == 0) {
                    if (toPart) {
                      if (row0 + r < p.D) part[sg * p.D + row0 + r] = v;
                    } else {
                      red[sg * 16 + 4 * q + r] = v;
                    }
                  }
                }
              }
            }
          } else if (FC_B_BITS == 8) {
            const int in_vec_size_g = 512 / FC_B_GS;
            const int gstep = 256 / FC_B_GS;
            const device uint8_t* ws0 = sw + lane * 8;
            const device bfloat* sc0 = ss + lane / (FC_B_GS / 8);
            const device bfloat* bi0 = sb + lane / (FC_B_GS / 8);
            #if Q4N_EXPERT_FP16 != 0
            const Q4NExpVec8 v0 = q4n_load_exp_8bit(sharedAct + int(lane) * 8);
            const Q4NExpVec8 v1 = q4n_load_exp_8bit(sharedAct + 256 + int(lane) * 8);
            #else
            thread float x_thread[16];
            const float sum0 = q4n_load_vector_8bit<device const q4n_act*, float>(
                sharedAct + int(lane) * 8, x_thread);
            const float sum1 = q4n_load_vector_8bit<device const q4n_act*, float>(
                sharedAct + 256 + int(lane) * 8, x_thread + 8);
            #endif
            for (int q = 0; q < p.downQuads; ++q) {
              const int row0 = rowBase + 4 * q;
              if (row0 >= p.D) break;
              #pragma clang loop unroll(full)
              for (int r = 0; r < 4; ++r) {
                const int row = min(row0 + r, p.D - 1);
                float acc = 0.0f;
                #if Q4N_EXPERT_FP16 != 0
                acc += q4n_qdot_exp_8bit(
                    ws0 + row * 512, v0, float(sc0[row * in_vec_size_g]),
                    float(bi0[row * in_vec_size_g]));
                acc += q4n_qdot_exp_8bit(
                    ws0 + row * 512 + 256, v1, float(sc0[row * in_vec_size_g + gstep]),
                    float(bi0[row * in_vec_size_g + gstep]));
                #else
                acc += q4n_qdot_8bit_u32<float>(
                    ws0 + row * 512, x_thread, float(sc0[row * in_vec_size_g]),
                    float(bi0[row * in_vec_size_g]), sum0);
                acc += q4n_qdot_8bit_u32<float>(
                    ws0 + row * 512 + 256, x_thread + 8, float(sc0[row * in_vec_size_g + gstep]),
                    float(bi0[row * in_vec_size_g + gstep]), sum1);
                #endif
                float v = simd_sum(acc);
                if (lane == 0) {
                  if (toPart) {
                    if (row0 + r < p.D) part[sg * p.D + row0 + r] = v;
                  } else {
                    red[sg * 16 + 4 * q + r] = v;
                  }
                }
              }
            }
          } else if (FC_B_BITS == 4) {
            const int in_vec_size_g = 512 / FC_B_GS;
            const device uint8_t* ws = sw + lane * 8;
            const device bfloat* sc = ss + lane / (FC_B_GS / 16);
            const device bfloat* bi = sb + lane / (FC_B_GS / 16);
            #if Q4N_EXPERT_FP16 != 0
            const Q4NExpVec4 v_exp = q4n_load_exp_4bit(sharedAct + int(lane) * 16);
            #else
            thread float x_thread[16];
            const float sum = q4n_load_vector_4bit<device const q4n_act*, float>(
                sharedAct + int(lane) * 16, x_thread);
            #endif
            for (int q = 0; q < p.downQuads; ++q) {
              const int row0 = rowBase + 4 * q;
              if (row0 >= p.D) break;
              #pragma clang loop unroll(full)
              for (int r = 0; r < 4; ++r) {
                const int row = min(row0 + r, p.D - 1);
                float acc = 0.0f;
                #if Q4N_EXPERT_FP16 != 0
                acc += q4n_qdot_exp_4bit(
                    ws + row * 256, v_exp, float(sc[row * in_vec_size_g]),
                    float(bi[row * in_vec_size_g]));
                #else
                acc += q4n_qdot_4bit_u32<float>(
                    ws + row * 256, x_thread, float(sc[row * in_vec_size_g]),
                    float(bi[row * in_vec_size_g]), sum);
                #endif
                float v = simd_sum(acc);
                if (lane == 0) {
                  if (toPart) {
                    if (row0 + r < p.D) part[sg * p.D + row0 + r] = v;
                  } else {
                    red[sg * 16 + 4 * q + r] = v;
                  }
                }
              }
            }
          } else if (FC_B_BITS == 3) {
            const int in_vec_size_g = 512 / FC_B_GS;
            const device uint8_t* ws = sw + lane * 6;
            const device bfloat* sc = ss + lane / (FC_B_GS / 16);
            const device bfloat* bi = sb + lane / (FC_B_GS / 16);
            #if Q4N_EXPERT_FP16 != 0
            const Q4NExpVec3 v_exp = q4n_load_exp_3bit(sharedAct + int(lane) * 16);
            #else
            thread float x_thread[16];
            const float sum = q4n_load_vector_3bit_16<device const q4n_act*, float>(
                sharedAct + int(lane) * 16, x_thread);
            #endif
            for (int q = 0; q < p.downQuads; ++q) {
              const int row0 = rowBase + 4 * q;
              if (row0 >= p.D) break;
              #pragma clang loop unroll(full)
              for (int r = 0; r < 4; ++r) {
                const int row = min(row0 + r, p.D - 1);
                float acc = 0.0f;
                #if Q4N_EXPERT_FP16 != 0
                acc += q4n_qdot_exp_3bit(
                    ws + row * 192, v_exp, float(sc[row * in_vec_size_g]),
                    float(bi[row * in_vec_size_g]));
                #else
                acc += q4n_qdot_3bit_u16<float>(
                    ws + row * 192, x_thread, float(sc[row * in_vec_size_g]),
                    float(bi[row * in_vec_size_g]), sum);
                #endif
                float v = simd_sum(acc);
                if (lane == 0) {
                  if (toPart) {
                    if (row0 + r < p.D) part[sg * p.D + row0 + r] = v;
                  } else {
                    red[sg * 16 + 4 * q + r] = v;
                  }
                }
              }
            }
          } else {
            // 5-, or 6-bit shared down (Is == 512): hoist two 256-element blocks.
            thread float x_thread[16];
            const int in_vec_size_w = 512 * FC_B_BITS / 8;
            const int block_w = 256 * FC_B_BITS / 8;
            const int in_vec_size_g = 512 / FC_B_GS;
            const int gstep = 256 / FC_B_GS;
            const device uint8_t* ws0 = sw + lane * FC_B_BITS;
            const device bfloat* sc0 = ss + lane / (FC_B_GS / 8);
            const device bfloat* bi0 = sb + lane / (FC_B_GS / 8);
            const float sum0 = q4n_load_vector_8bit<device const q4n_act*, float>(
                sharedAct + int(lane) * 8, x_thread);
            const float sum1 = q4n_load_vector_8bit<device const q4n_act*, float>(
                sharedAct + 256 + int(lane) * 8, x_thread + 8);
            for (int q = 0; q < p.downQuads; ++q) {
              const int row0 = rowBase + 4 * q;
              if (row0 >= p.D) break;
              #pragma clang loop unroll(full)
              for (int r = 0; r < 4; ++r) {
                const int row = min(row0 + r, p.D - 1);
                const device uint8_t* w0 = ws0 + row * in_vec_size_w;
                const device uint8_t* w1 = w0 + block_w;
                const float s0 = float(sc0[row * in_vec_size_g]);
                const float b0 = float(bi0[row * in_vec_size_g]);
                const float s1 = float(sc0[row * in_vec_size_g + gstep]);
                const float b1 = float(bi0[row * in_vec_size_g + gstep]);
                float acc = 0.0f;
                if (FC_B_BITS == 6) {
                  acc += q4n_qdot<float, 8, 6>(w0, x_thread, s0, b0, sum0, lane);
                  acc += q4n_qdot<float, 8, 6>(w1, x_thread + 8, s1, b1, sum1, lane);
                } else {
                  acc += q4n_qdot<float, 8, 5>(w0, x_thread, s0, b0, sum0, lane);
                  acc += q4n_qdot<float, 8, 5>(w1, x_thread + 8, s1, b1, sum1, lane);
                }
                float v = simd_sum(acc);
                if (lane == 0) {
                  if (toPart) {
                    if (row0 + r < p.D) part[sg * p.D + row0 + r] = v;
                  } else {
                    red[sg * 16 + 4 * q + r] = v;
                  }
                }
              }
            }
          }
        }

        // 9 (512-dim specialisation). Same as q4n_experts_down_update for
        // 4-bit routed experts with I == 512 and shared expert with Is == 512,
        // hoisting x_thread once across p.downQuads to keep occupancy at 1024
        // threads.
        kernel void q4n_experts_down_update_512(
            device const q4n_act* act [[buffer(0)]],
            device const q4n_act* sharedAct [[buffer(1)]],
            device const q4n_act* seg [[buffer(2)]],
            device const int* ids [[buffer(3)]],
            device const q4n_act* weights [[buffer(4)]],
            device const uint8_t* dw [[buffer(5)]],
            device const bfloat* ds [[buffer(6)]],
            device const bfloat* db [[buffer(7)]],
            device const uint8_t* sw [[buffer(8)]],
            device const bfloat* ss [[buffer(9)]],
            device const bfloat* sb [[buffer(10)]],
            device const q4n_act* H [[buffer(11)]],
            device const q4n_act* low [[buffer(12)]],
            device q4n_act* Hout [[buffer(13)]],
            constant Q4NParams& p [[buffer(14)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float red[9 * 16];
          const int rowBase = int(tg) * 4 * p.downQuads;
          q4n_down_512_sg<false>(
              int(sg), rowBase, p, act, sharedAct, ids, dw, ds, db, sw, ss, sb, lane, red, nullptr);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (int(tid) < 4 * p.downQuads) {
            const int d = rowBase + int(tid);
            if (d < p.D) {
              q4n_act routed = q4n_act(0.0f);
              for (int j = 0; j < p.topK; ++j) {
                const q4n_act term = q4n_act(float(q4n_act(red[j * 16 + int(tid)])) * float(weights[j]));
                routed = q4n_act(float(routed) + float(term));
              }
              const q4n_act gate = q4n_act(q4n_sigmoid(float(seg[0])));
              const q4n_act shared = q4n_act(float(gate) * float(q4n_act(red[p.topK * 16 + int(tid)])));
              const q4n_act y = q4n_act(float(routed) + float(shared));
              q4n_update(H, low + p.L, Hout, d, y, p.S, p.D);
            }
          }
        }

        // 9a, 9b (512-dim specialisation). Same as q4n_experts_down_part and
        // q4n_experts_down_finish with hoisted x_thread across p.downQuads.
        kernel void q4n_experts_down_part_512(
            device const q4n_act* act [[buffer(0)]],
            device const q4n_act* sharedAct [[buffer(1)]],
            device const int* ids [[buffer(2)]],
            device const uint8_t* dw [[buffer(3)]],
            device const bfloat* ds [[buffer(4)]],
            device const bfloat* db [[buffer(5)]],
            device const uint8_t* sw [[buffer(6)]],
            device const bfloat* ss [[buffer(7)]],
            device const bfloat* sb [[buffer(8)]],
            device float* part [[buffer(9)]],
            constant Q4NParams& p [[buffer(10)]],
            constant uint& mask [[buffer(11)]],
            uint tg [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          if (((mask >> sg) & 1u) == 0u) return;
          const int rowBase = int(tg) * 4 * p.downQuads;
          q4n_down_512_sg<true>(
              int(sg), rowBase, p, act, sharedAct, ids, dw, ds, db, sw, ss, sb, lane, nullptr, part);
        }

        kernel void q4n_experts_down_finish_512(
            device const q4n_act* act [[buffer(0)]],
            device const q4n_act* sharedAct [[buffer(1)]],
            device const q4n_act* seg [[buffer(2)]],
            device const int* ids [[buffer(3)]],
            device const q4n_act* weights [[buffer(4)]],
            device const uint8_t* dw [[buffer(5)]],
            device const bfloat* ds [[buffer(6)]],
            device const bfloat* db [[buffer(7)]],
            device const uint8_t* sw [[buffer(8)]],
            device const bfloat* ss [[buffer(9)]],
            device const bfloat* sb [[buffer(10)]],
            device const q4n_act* H [[buffer(11)]],
            device const q4n_act* low [[buffer(12)]],
            device q4n_act* Hout [[buffer(13)]],
            constant Q4NParams& p [[buffer(14)]],
            device const float* part [[buffer(15)]],
            constant uint& mask [[buffer(16)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float red[9 * 16];
          const int rowBase = int(tg) * 4 * p.downQuads;
          if (((mask >> sg) & 1u) != 0u) {
            q4n_down_512_sg<false>(
                int(sg), rowBase, p, act, sharedAct, ids, dw, ds, db, sw, ss, sb, lane, red, nullptr);
          } else if (lane == 0) {
            for (int q = 0; q < p.downQuads; ++q) {
              const int row0 = rowBase + 4 * q;
              for (int r = 0; r < 4; ++r) {
                red[int(sg) * 16 + 4 * q + r] = row0 + r < p.D ? part[int(sg) * p.D + row0 + r] : 0.0f;
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (int(tid) < 4 * p.downQuads) {
            const int d = rowBase + int(tid);
            if (d < p.D) {
              q4n_act routed = q4n_act(0.0f);
              for (int j = 0; j < p.topK; ++j) {
                const q4n_act term = q4n_act(float(q4n_act(red[j * 16 + int(tid)])) * float(weights[j]));
                routed = q4n_act(float(routed) + float(term));
              }
              const q4n_act gate = q4n_act(q4n_sigmoid(float(seg[0])));
              const q4n_act shared = q4n_act(float(gate) * float(q4n_act(red[p.topK * 16 + int(tid)])));
              const q4n_act y = q4n_act(float(routed) + float(shared));
              q4n_update(H, low + p.L, Hout, d, y, p.S, p.D);
            }
          }
        }

        // 9. Simdgroup j < k: routed expert j's down rows; simdgroup k: the
        //    shared expert's; then the weighted sum, the gated shared term and
        //    the residual update, for 4 * downQuads columns.
        kernel void q4n_experts_down_update(
            device const q4n_act* act [[buffer(0)]],
            device const q4n_act* sharedAct [[buffer(1)]],
            device const q4n_act* seg [[buffer(2)]],
            device const int* ids [[buffer(3)]],
            device const q4n_act* weights [[buffer(4)]],
            device const uint8_t* dw [[buffer(5)]],
            device const bfloat* ds [[buffer(6)]],
            device const bfloat* db [[buffer(7)]],
            device const uint8_t* sw [[buffer(8)]],
            device const bfloat* ss [[buffer(9)]],
            device const bfloat* sb [[buffer(10)]],
            device const q4n_act* H [[buffer(11)]],
            device const q4n_act* low [[buffer(12)]],
            device q4n_act* Hout [[buffer(13)]],
            constant Q4NParams& p [[buffer(14)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float red[9][16];
          const int rowBase = int(tg) * 4 * p.downQuads;
          for (int q = 0; q < p.downQuads; ++q) {
            const int row0 = rowBase + 4 * q;
            float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (int(sg) < p.topK) {
              const long e = long(ids[sg]);
              const long wstride = long(p.D) * long(p.I) * long(p.downBits) / 8;
              const long gstride = long(p.D) * long(p.I / p.downGS);
              #if Q4N_EXPERT_FP16 != 0
              if (FC_A_BITS == 4) {
                q4n_rows_exp_4bit_any(FC_A_GS, dw + e * wstride, ds + e * gstride,
                    db + e * gstride, p.I, row0, p.D, act + int(sg) * p.I, 0, p.I, lane, res);
              } else if (FC_A_BITS == 3 && ((p.I & 511) == 0)) {
                q4n_rows_exp_3bit_any(FC_A_GS, dw + e * wstride, ds + e * gstride,
                    db + e * gstride, p.I, row0, p.D, act + int(sg) * p.I, 0, p.I, lane, res);
              } else
              #endif
              {
                q4n_rows_any(FC_A_BITS, FC_A_GS, dw + e * wstride, ds + e * gstride,
                    db + e * gstride, p.I, row0, p.D, act + int(sg) * p.I, 0, p.I, lane, res);
              }
            } else {
              #if Q4N_EXPERT_FP16 != 0
              if (FC_B_BITS == 8 && ((p.Is & 255) == 0)) {
                q4n_rows_exp_8bit_any(FC_B_GS, sw, ss, sb, p.Is, row0, p.D,
                    sharedAct, 0, p.Is, lane, res);
              } else if (FC_B_BITS == 4 && ((p.Is & 511) == 0)) {
                q4n_rows_exp_4bit_any(FC_B_GS, sw, ss, sb, p.Is, row0, p.D,
                    sharedAct, 0, p.Is, lane, res);
              } else if (FC_B_BITS == 3 && ((p.Is & 511) == 0)) {
                q4n_rows_exp_3bit_any(FC_B_GS, sw, ss, sb, p.Is, row0, p.D,
                    sharedAct, 0, p.Is, lane, res);
              } else
              #endif
              {
                q4n_rows_any(FC_B_BITS, FC_B_GS, sw, ss, sb, p.Is, row0, p.D,
                    sharedAct, 0, p.Is, lane, res);
              }
            }
            for (int r = 0; r < 4; ++r) {
              float v = simd_sum(res[r]);
              if (lane == 0) red[sg][4 * q + r] = v;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (int(tid) < 4 * p.downQuads) {
            const int d = rowBase + int(tid);
            if (d < p.D) {
              q4n_act routed = q4n_act(0.0f);
              for (int j = 0; j < p.topK; ++j) {
                const q4n_act term = q4n_act(float(q4n_act(red[j][tid])) * float(weights[j]));
                routed = q4n_act(float(routed) + float(term));
              }
              const q4n_act gate = q4n_act(q4n_sigmoid(float(seg[0])));
              const q4n_act shared = q4n_act(float(gate) * float(q4n_act(red[p.topK][tid])));
              const q4n_act y = q4n_act(float(routed) + float(shared));
              q4n_update(H, low + p.L, Hout, d, y, p.S, p.D);
            }
          }
        }

        // 9a, 9b. Kernel 9 split in two, for a held layer whose routed
        //     experts did not all hit (the native pass's overlap): 9a, while
        //     the misses are read, computes the down rows of the simdgroups
        //     whose bit is set in `mask` (bit j < k: routed expert j; bit k:
        //     the shared expert) and stores each float kernel 9 keeps in
        //     threadgroup memory; 9b computes the rest as kernel 9 does, reads
        //     back the stored ones and finishes as kernel 9 does. Each
        //     simdgroup's rows are kernel 9's product, and the sum is in
        //     kernel 9's order.
        inline void q4n_down_rows(
            int sg, int row0, constant Q4NParams& p, device const q4n_act* act,
            device const q4n_act* sharedAct, device const int* ids, device const uint8_t* dw,
            device const bfloat* ds, device const bfloat* db, device const uint8_t* sw,
            device const bfloat* ss, device const bfloat* sb, uint lane, thread float* res) {
          if (sg < p.topK) {
            const long e = long(ids[sg]);
            const long wstride = long(p.D) * long(p.I) * long(p.downBits) / 8;
            const long gstride = long(p.D) * long(p.I / p.downGS);
            #if Q4N_EXPERT_FP16 != 0
            if (FC_A_BITS == 4) {
              q4n_rows_exp_4bit_any(FC_A_GS, dw + e * wstride, ds + e * gstride,
                  db + e * gstride, p.I, row0, p.D, act + sg * p.I, 0, p.I, lane, res);
            } else if (FC_A_BITS == 3 && ((p.I & 511) == 0)) {
              q4n_rows_exp_3bit_any(FC_A_GS, dw + e * wstride, ds + e * gstride,
                  db + e * gstride, p.I, row0, p.D, act + sg * p.I, 0, p.I, lane, res);
            } else
            #endif
            {
              q4n_rows_any(FC_A_BITS, FC_A_GS, dw + e * wstride, ds + e * gstride,
                  db + e * gstride, p.I, row0, p.D, act + sg * p.I, 0, p.I, lane, res);
            }
          } else {
            #if Q4N_EXPERT_FP16 != 0
            if (FC_B_BITS == 8 && ((p.Is & 255) == 0)) {
              q4n_rows_exp_8bit_any(FC_B_GS, sw, ss, sb, p.Is, row0, p.D,
                  sharedAct, 0, p.Is, lane, res);
            } else if (FC_B_BITS == 4 && ((p.Is & 511) == 0)) {
              q4n_rows_exp_4bit_any(FC_B_GS, sw, ss, sb, p.Is, row0, p.D,
                  sharedAct, 0, p.Is, lane, res);
            } else if (FC_B_BITS == 3 && ((p.Is & 511) == 0)) {
              q4n_rows_exp_3bit_any(FC_B_GS, sw, ss, sb, p.Is, row0, p.D,
                  sharedAct, 0, p.Is, lane, res);
            } else
            #endif
            {
              q4n_rows_any(FC_B_BITS, FC_B_GS, sw, ss, sb, p.Is, row0, p.D,
                  sharedAct, 0, p.Is, lane, res);
            }
          }
        }

        kernel void q4n_experts_down_part(
            device const q4n_act* act [[buffer(0)]],
            device const q4n_act* sharedAct [[buffer(1)]],
            device const int* ids [[buffer(2)]],
            device const uint8_t* dw [[buffer(3)]],
            device const bfloat* ds [[buffer(4)]],
            device const bfloat* db [[buffer(5)]],
            device const uint8_t* sw [[buffer(6)]],
            device const bfloat* ss [[buffer(7)]],
            device const bfloat* sb [[buffer(8)]],
            device float* part [[buffer(9)]],
            constant Q4NParams& p [[buffer(10)]],
            constant uint& mask [[buffer(11)]],
            uint tg [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          if (((mask >> sg) & 1u) == 0u) return;
          const int rowBase = int(tg) * 4 * p.downQuads;
          for (int q = 0; q < p.downQuads; ++q) {
            const int row0 = rowBase + 4 * q;
            float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            q4n_down_rows(int(sg), row0, p, act, sharedAct, ids, dw, ds, db, sw, ss, sb, lane, res);
            for (int r = 0; r < 4; ++r) {
              float v = simd_sum(res[r]);
              if (lane == 0 && row0 + r < p.D) part[int(sg) * p.D + row0 + r] = v;
            }
          }
        }

        kernel void q4n_experts_down_finish(
            device const q4n_act* act [[buffer(0)]],
            device const q4n_act* sharedAct [[buffer(1)]],
            device const q4n_act* seg [[buffer(2)]],
            device const int* ids [[buffer(3)]],
            device const q4n_act* weights [[buffer(4)]],
            device const uint8_t* dw [[buffer(5)]],
            device const bfloat* ds [[buffer(6)]],
            device const bfloat* db [[buffer(7)]],
            device const uint8_t* sw [[buffer(8)]],
            device const bfloat* ss [[buffer(9)]],
            device const bfloat* sb [[buffer(10)]],
            device const q4n_act* H [[buffer(11)]],
            device const q4n_act* low [[buffer(12)]],
            device q4n_act* Hout [[buffer(13)]],
            constant Q4NParams& p [[buffer(14)]],
            device const float* part [[buffer(15)]],
            constant uint& mask [[buffer(16)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float red[9][16];
          const int rowBase = int(tg) * 4 * p.downQuads;
          for (int q = 0; q < p.downQuads; ++q) {
            const int row0 = rowBase + 4 * q;
            if (((mask >> sg) & 1u) != 0u) {
              float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
              q4n_down_rows(int(sg), row0, p, act, sharedAct, ids, dw, ds, db, sw, ss, sb, lane, res);
              for (int r = 0; r < 4; ++r) {
                float v = simd_sum(res[r]);
                if (lane == 0) red[sg][4 * q + r] = v;
              }
            } else if (lane == 0) {
              for (int r = 0; r < 4; ++r) {
                red[sg][4 * q + r] = row0 + r < p.D ? part[int(sg) * p.D + row0 + r] : 0.0f;
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (int(tid) < 4 * p.downQuads) {
            const int d = rowBase + int(tid);
            if (d < p.D) {
              q4n_act routed = q4n_act(0.0f);
              for (int j = 0; j < p.topK; ++j) {
                const q4n_act term = q4n_act(float(q4n_act(red[j][tid])) * float(weights[j]));
                routed = q4n_act(float(routed) + float(term));
              }
              const q4n_act gate = q4n_act(q4n_sigmoid(float(seg[0])));
              const q4n_act shared = q4n_act(float(gate) * float(q4n_act(red[p.topK][tid])));
              const q4n_act y = q4n_act(float(routed) + float(shared));
              q4n_update(H, low + p.L, Hout, d, y, p.S, p.D);
            }
          }
        }


        // ---- Qwen Sparse Attention, one decode position below the first
        //      selecting one: every key 0 ... position is attended. ----

        // 10. The [q_proj | k_proj | v_proj | index_qk_proj] rows, as MLX's
        //     qmv_fast stores them (BF16 of the float sum).
        kernel void q4n_qsa_in(
            device const q4n_act* x [[buffer(0)]],
            device const uint8_t* w [[buffer(1)]],
            device const bfloat* sc [[buffer(2)]],
            device const bfloat* bi [[buffer(3)]],
            device q4n_act* y [[buffer(4)]],
            constant Q4NParams& p [[buffer(5)]],
            device const uint8_t* w1 [[buffer(6)]],
            device const bfloat* sc1 [[buffer(7)]],
            device const bfloat* bi1 [[buffer(8)]],
            device const uint8_t* w2 [[buffer(9)]],
            device const bfloat* sc2 [[buffer(10)]],
            device const bfloat* bi2 [[buffer(11)]],
            device const uint8_t* w3 [[buffer(12)]],
            device const bfloat* sc3 [[buffer(13)]],
            device const bfloat* bi3 [[buffer(14)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tgSize [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int row0 = (int(tg) * (int(tgSize) / 32) + int(sg)) * 4;
          if (row0 >= p.inRows) return;
          float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          q4n_in_rows(p, w, sc, bi, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3, row0, x, lane, res);
          for (int r = 0; r < 4; ++r) {
            const float total = simd_sum(res[r]);
            if (lane == 0 && row0 + r < p.inRows) y[row0 + r] = q4n_act(total);
          }
        }

        // The grouped RMSNorm of Qwen4MetalKernels at a width of at most 256
        // (32 threads, CACHED): lane i holds channels i, i + 32, ..., then
        // the partial half-split RoPE of qwen4_qsa_partial_rope on the first
        // 2 * 32 channels, whose pairs are a lane's slots 0 and 1.
        inline void q4n_qsa_norm_rope(
            thread float* v, int width, device const bfloat* w, int mode, float eps,
            device const float* cosines, device const float* sines, uint lane,
            device q4n_act* out) {
          const int slots = width / 32;
          float lsq = 0.0f;
          for (int j = 0; j < slots; ++j) lsq += v[j] * v[j];
          const float inv = metal::rsqrt(simd_sum(lsq) / float(width) + eps);
          float n[8];
          for (int j = 0; j < slots; ++j) {
            const float wf = float(w[int(lane) + 32 * j]);
            n[j] = mode == 0 ? float(q4n_act(v[j] * inv * (wf + 1.0f))) : float(q4n_act(v[j] * inv * wf));
          }
          const float c = cosines[lane];
          const float s = sines[lane];
          const float x0 = n[0];
          const float x1 = n[1];
          out[lane] = q4n_act(x0 * c - x1 * s);
          out[lane + 32] = q4n_act(x1 * c + x0 * s);
          for (int j = 2; j < slots; ++j) out[int(lane) + 32 * j] = q4n_act(n[j]);
        }

        // 11. Threadgroup h < heads: query head h, q_norm and RoPE. Next, one
        //     a key-value head: k_norm, RoPE, and the position's key and value
        //     written to their rows. Last: the raw indexer key into the open
        //     group's rows (row r is position first + r; the host writes the
        //     rows before the position's) and, when the position completes
        //     the group, its key (float32 mean of the group's raw keys,
        //     k_layernorm, RoPE at the group's first position). 32 threads
        //     each.
        kernel void q4n_qsa_prep(
            device const q4n_act* qkvi [[buffer(0)]],
            device const bfloat* qNorm [[buffer(1)]],
            device const bfloat* kNorm [[buffer(2)]],
            device const bfloat* idxKNorm [[buffer(3)]],
            device const float* rope [[buffer(4)]],
            device q4n_act* qOut [[buffer(5)]],
            device q4n_act* newKey [[buffer(6)]],
            device q4n_act* newValue [[buffer(7)]],
            device q4n_act* rawKeys [[buffer(8)]],
            device q4n_act* groupKey [[buffer(9)]],
            constant Q4NParams& p [[buffer(10)]],
            uint tg [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int HD = p.headDim;
          const int rh = p.ropeHalf;
          device const float* cosP = rope;
          device const float* sinP = rope + rh;
          const int qgWidth = p.qHeads * 2 * HD;
          float v[8];
          if (int(tg) < p.qHeads) {
            const int h = int(tg);
            for (int j = 0; j < HD / 32; ++j) v[j] = float(qkvi[h * 2 * HD + int(lane) + 32 * j]);
            q4n_qsa_norm_rope(v, HD, qNorm, p.qsaNormMode, p.qsaEps, cosP, sinP, lane, qOut + h * HD);
          } else if (int(tg) < p.qHeads + p.kvHeads) {
            const int kh = int(tg) - p.qHeads;
            const int kBase = qgWidth + kh * HD;
            const int vBase = qgWidth + p.kvHeads * HD + kh * HD;
            const int row = kh * HD;
            for (int j = 0; j < HD / 32; ++j) {
              v[j] = float(qkvi[kBase + int(lane) + 32 * j]);
              newValue[row + int(lane) + 32 * j] = qkvi[vBase + int(lane) + 32 * j];
            }
            q4n_qsa_norm_rope(v, HD, kNorm, p.qsaNormMode, p.qsaEps, cosP, sinP, lane, newKey + row);
          } else {
            const int ID = p.idxDim;
            const int base = qgWidth + 2 * p.kvHeads * HD + p.idxHeads * ID;
            const int first = p.position / p.ratio * p.ratio;
            for (int j = 0; j < ID / 32; ++j) {
              const q4n_act raw = qkvi[base + int(lane) + 32 * j];
              v[j] = float(raw);
              rawKeys[(p.position - first) * ID + int(lane) + 32 * j] = raw;
            }
            if (p.groupComplete != 0) {
              float m[8];
              for (int j = 0; j < ID / 32; ++j) {
                float acc = 0.0f;
                for (int r = first; r < p.position; ++r) {
                  acc += float(rawKeys[(r - first) * ID + int(lane) + 32 * j]);
                }
                acc += v[j];
                m[j] = float(q4n_act(acc / float(p.ratio)));
              }
              q4n_qsa_norm_rope(m, ID, idxKNorm, p.qsaNormMode, p.qsaEps, rope + 2 * rh,
                  rope + 3 * rh, lane, groupKey);
            }
          }
        }

        // 12. Attention of the query heads of key-value head y over a chunk
        //     x of chunkLen positions (simdgroup = query head), float32, with
        //     MLX's sdpa_vector update; partial maximum, sum and output. The
        //     keys and values are read where the cache holds them: positions
        //     below segA in its first array, the rest below the position in
        //     its second, and the position's own from its rows.
        kernel void q4n_qsa_attend(
            device const q4n_act* q [[buffer(0)]],
            device const q4n_act* keysA [[buffer(1)]],
            device const q4n_act* valuesA [[buffer(2)]],
            device float* partM [[buffer(3)]],
            device float* partL [[buffer(4)]],
            device float* partO [[buffer(5)]],
            constant Q4NParams& p [[buffer(6)]],
            device const q4n_act* keysB [[buffer(7)]],
            device const q4n_act* valuesB [[buffer(8)]],
            device const q4n_act* newKey [[buffer(9)]],
            device const q4n_act* newValue [[buffer(10)]],
            uint3 tgp [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int HD = p.headDim;
          const int per = HD / 32;
          const int chunk = int(tgp.x);
          const int kh = int(tgp.y);
          const int h = kh * (p.qHeads / p.kvHeads) + int(sg);
          float qv[8];
          float o[8];
          for (int i = 0; i < per; ++i) {
            qv[i] = p.scale * float(q[h * HD + int(lane) * per + i]);
            o[i] = 0.0f;
          }
          float maxScore = -FLT_MAX;
          float sumExp = 0.0f;
          const int length = p.position + 1;
          const int begin = chunk * p.chunkLen;
          const int end = min(length, begin + p.chunkLen);
          for (int j = begin; j < end; ++j) {
            device const q4n_act* keys;
            device const q4n_act* values;
            long row;
            if (j < p.segA) {
              keys = keysA;
              values = valuesA;
              row = (long(j) * p.kvHeads + kh) * HD + int(lane) * per;
            } else if (j < p.position) {
              keys = keysB;
              values = valuesB;
              row = (long(j - p.segA) * p.kvHeads + kh) * HD + int(lane) * per;
            } else {
              keys = newKey;
              values = newValue;
              row = long(kh) * HD + int(lane) * per;
            }
            float score = 0.0f;
            for (int i = 0; i < per; ++i) score += qv[i] * float(keys[row + i]);
            score = simd_sum(score);
            const float newMax = metal::max(maxScore, score);
            const float factor = metal::exp(maxScore - newMax);
            const float e = metal::exp(score - newMax);
            maxScore = newMax;
            sumExp = sumExp * factor + e;
            for (int i = 0; i < per; ++i) o[i] = o[i] * factor + e * float(values[row + i]);
          }
          const int slot = h * p.chunks + chunk;
          if (lane == 0) {
            partM[slot] = maxScore;
            partL[slot] = sumExp;
          }
          for (int i = 0; i < per; ++i) partO[long(slot) * HD + int(lane) * per + i] = o[i];
        }

        // 13. Query head = threadgroup, channel = thread: the chunks
        //     combined, the output rounded to BF16 (MLX's cast of the float32
        //     attention), times the BF16 sigmoid of its gate.
        kernel void q4n_qsa_combine(
            device const q4n_act* qkvi [[buffer(0)]],
            device const float* partM [[buffer(1)]],
            device const float* partL [[buffer(2)]],
            device const float* partO [[buffer(3)]],
            device q4n_act* gated [[buffer(4)]],
            constant Q4NParams& p [[buffer(5)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint tgSize [[threads_per_threadgroup]]) {
          const int HD = p.headDim;
          const int h = int(tg);
          float m = -FLT_MAX;
          for (int c = 0; c < p.chunks; ++c) m = metal::max(m, partM[h * p.chunks + c]);
          float l = 0.0f;
          for (int c = 0; c < p.chunks; ++c) {
            l += partL[h * p.chunks + c] * metal::exp(partM[h * p.chunks + c] - m);
          }
          for (int d = int(tid); d < HD; d += int(tgSize)) {
            float o = 0.0f;
            for (int c = 0; c < p.chunks; ++c) {
              const int slot = h * p.chunks + c;
              o += partO[long(slot) * HD + d] * metal::exp(partM[slot] - m);
            }
            const q4n_act attention = q4n_act(o / l);
            const q4n_act gate = q4n_act(q4n_sigmoid(float(qkvi[h * 2 * HD + HD + d])));
            gated[h * HD + d] = q4n_act(float(attention) * float(gate));
          }
        }

        // ---- Qwen Sparse Attention indexer and sparse/multi-block attention ----

        struct Q4NBlockPtr {
          const device q4n_act* ptr;
        };

        // Order-preserving IEEE-754 float32 -> uint32 mapping:
        // NaN maps to 0 (strictly below -inf = 0x007FFFFF), -0.0 and +0.0 both
        // map to 0x80000000, and finite a > b iff key(a) > key(b).
        inline uint q4n_float_to_ordered(float x) {
          if (metal::isnan(x)) return 0u;
          if (x == 0.0f) x = 0.0f;
          const uint bits = as_type<uint>(x);
          const uint mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
          return bits ^ mask;
        }

        // Exact top-K selection over N float32 scores into selectedOut[0..<K]
        // in strictly ascending group-index order, breaking ties by tieRule
        // (0 = lower group index wins, 1 = higher group index wins).
        // 4 passes of 8-bit MSB radix histogram find the exact K-th key and
        // boundary tie count; 1 ascending prefix-sum pass emits the exact K
        // indices without sorting.
        inline void q4n_qsa_select_impl(
            device const float* scores, device int* selectedOut, int N, int K, int tieRule,
            uint tid, uint sg, uint lane,
            threadgroup atomic_uint* hist,
            threadgroup int* sgTotals,
            threadgroup uint* sharedState) {
          if (N <= K) {
            for (int g = int(tid); g < N; g += 256) selectedOut[g] = g;
            return;
          }
          if (tid == 0) {
            sharedState[0] = 0u;
            sharedState[1] = 0u;
            sharedState[2] = uint(K);
            sharedState[3] = 0u;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          const int numChunks = (N + 255) / 256;
          for (int pass = 0; pass < 4; ++pass) {
            const uint shift = uint(24 - pass * 8);
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint prefix = sharedState[0];
            const uint prefixMask = sharedState[1];
            for (int chunk = 0; chunk < numChunks; ++chunk) {
              const int g = chunk * 256 + int(tid);
              const bool inRange = g < N;
              const uint key = inRange ? q4n_float_to_ordered(scores[g]) : 0u;
              const bool match = inRange && ((key & prefixMask) == prefix);
              const uint bucket = (key >> shift) & 0xFFu;
              if (simd_all(match)) {
                const uint b0 = simd_broadcast_first(bucket);
                if (simd_all(bucket == b0)) {
                  if (lane == 0) atomic_fetch_add_explicit(&hist[b0], 32u, memory_order_relaxed);
                } else {
                  atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
                }
              } else if (match) {
                atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0) {
              uint rem = sharedState[2];
              uint acc = 0u;
              uint chosen = 0u;
              uint chosenCount = 0u;
              for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= rem) {
                  chosen = uint(b);
                  chosenCount = c;
                  rem -= acc;
                  break;
                }
                acc += c;
              }
              sharedState[0] = prefix | (chosen << shift);
              sharedState[1] = prefixMask | (0xFFu << shift);
              sharedState[2] = rem;
              sharedState[3] = chosenCount;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }

          const uint threshold = sharedState[0];
          const int tiesNeeded = int(sharedState[2]);
          const int tieTotal = int(sharedState[3]);
          const int tieLowerBound = (tieRule == 0) ? 0 : (tieTotal - tiesNeeded);
          const int tieUpperBound = (tieRule == 0) ? tiesNeeded : tieTotal;

          int tieSoFar = 0;
          int outSoFar = 0;
          for (int chunk = 0; chunk < numChunks; ++chunk) {
            const int g = chunk * 256 + int(tid);
            const bool inRange = g < N;
            const uint key = inRange ? q4n_float_to_ordered(scores[g]) : 0u;
            const bool isStrict = inRange && (key > threshold);
            const bool isTie = inRange && (key == threshold);

            const int tieBit = isTie ? 1 : 0;
            const int tieLanePrefix = simd_prefix_exclusive_sum(tieBit);
            const int tieSgSum = simd_sum(tieBit);
            if (lane == 0) sgTotals[sg] = tieSgSum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int tieSgOffset = 0;
            for (uint s = 0; s < sg; ++s) tieSgOffset += sgTotals[s];
            int chunkTies = 0;
            for (uint s = 0; s < 8; ++s) chunkTies += sgTotals[s];
            const int tieRank = tieSoFar + tieSgOffset + tieLanePrefix;
            const bool takeTie = isTie && (tieRank >= tieLowerBound) && (tieRank < tieUpperBound);
            const bool selected = isStrict || takeTie;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int selBit = selected ? 1 : 0;
            const int selLanePrefix = simd_prefix_exclusive_sum(selBit);
            const int selSgSum = simd_sum(selBit);
            if (lane == 0) sgTotals[sg] = selSgSum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int selSgOffset = 0;
            for (uint s = 0; s < sg; ++s) selSgOffset += sgTotals[s];
            int chunkSel = 0;
            for (uint s = 0; s < 8; ++s) chunkSel += sgTotals[s];
            if (selected) {
              selectedOut[outSoFar + selSgOffset + selLanePrefix] = g;
            }
            tieSoFar += chunkTies;
            outSoFar += chunkSel;
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }

        // 14. Indexer query heads: q_layernorm and partial RoPE into idxQ.
        //     Threadgroup ih < idxHeads, 32 threads each.
        kernel void q4n_qsa_idx_prep(
            device const q4n_act* qkvi [[buffer(0)]],
            device const bfloat* idxQNorm [[buffer(1)]],
            device const float* rope [[buffer(2)]],
            device q4n_act* idxQ [[buffer(3)]],
            constant Q4NParams& p [[buffer(4)]],
            uint tg [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int ih = int(tg);
          const int ID = p.idxDim;
          const int qgWidth = p.qHeads * 2 * p.headDim;
          const int base = qgWidth + 2 * p.kvHeads * p.headDim + ih * ID;
          float v[8];
          for (int j = 0; j < ID / 32; ++j) v[j] = float(qkvi[base + int(lane) + 32 * j]);
          q4n_qsa_norm_rope(
              v, ID, idxQNorm, p.qsaNormMode, p.qsaEps, rope, rope + p.ropeHalf, lane, idxQ + ih * ID);
        }

        // 15. Indexer group scoring: sum_h relu(q_h . K_g) / sqrt(d_i) in float32.
        //     4 simdgroups (128 threads) per threadgroup, 1 group per simdgroup.
        kernel void q4n_qsa_idx_score(
            device const q4n_act* idxQ [[buffer(0)]],
            device const Q4NBlockPtr* groupKeyBlocks [[buffer(1)]],
            device const q4n_act* newGroupKey [[buffer(2)]],
            device float* scores [[buffer(3)]],
            constant Q4NParams& p [[buffer(4)]],
            uint tg [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int g = int(tg) * 4 + int(sg);
          if (g >= p.totalGroups) return;
          const int ID = p.idxDim;
          const int slots = ID / 32;
          device const q4n_act* kg;
          if (g < p.cachedGroups) {
            const int blk = g / p.groupBlockRows;
            const int loc = g % p.groupBlockRows;
            kg = groupKeyBlocks[blk].ptr + long(loc) * ID;
          } else {
            kg = newGroupKey;
          }
          float kv[8];
          for (int j = 0; j < slots; ++j) kv[j] = float(kg[int(lane) + 32 * j]);
          float total = 0.0f;
          for (int ih = 0; ih < p.idxHeads; ++ih) {
            device const q4n_act* qi = idxQ + ih * ID;
            float dot = 0.0f;
            for (int j = 0; j < slots; ++j) dot += float(qi[int(lane) + 32 * j]) * kv[j];
            dot = simd_sum(dot);
            if (lane == 0) total += metal::max(dot, 0.0f);
          }
          if (lane == 0) scores[g] = total / p.sqrtIdxDim;
        }

        // 16. Exact top-groupBudget selection from scores[0..<totalGroups].
        //     1 threadgroup of 256 threads.
        kernel void q4n_qsa_idx_select(
            device const float* scores [[buffer(0)]],
            device int* selectedOut [[buffer(1)]],
            constant Q4NParams& p [[buffer(2)]],
            uint tid [[thread_index_in_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup atomic_uint hist[256];
          threadgroup int sgTotals[8];
          threadgroup uint sharedState[4];
          q4n_qsa_select_impl(
              scores, selectedOut, p.totalGroups, p.groupBudget, p.tieRule,
              tid, sg, lane, hist, sgTotals, sharedState);
        }

        // 17. Sparse selected-group (+ ungrouped tail) or multi-block dense
        //     attention over arbitrary cache blocks via block pointer tables.
        kernel void q4n_qsa_attend_sparse(
            device const q4n_act* q [[buffer(0)]],
            device const Q4NBlockPtr* keyBlocks [[buffer(1)]],
            device const Q4NBlockPtr* valueBlocks [[buffer(2)]],
            device float* partM [[buffer(3)]],
            device float* partL [[buffer(4)]],
            device float* partO [[buffer(5)]],
            constant Q4NParams& p [[buffer(6)]],
            device const int* selectedGroups [[buffer(7)]],
            device const q4n_act* newKey [[buffer(8)]],
            device const q4n_act* newValue [[buffer(9)]],
            uint3 tgp [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int HD = p.headDim;
          const int per = HD / 32;
          const int chunk = int(tgp.x);
          const int kh = int(tgp.y);
          const int h = kh * (p.qHeads / p.kvHeads) + int(sg);
          float qv[8];
          float o[8];
          for (int i = 0; i < per; ++i) {
            qv[i] = p.scale * float(q[h * HD + int(lane) * per + i]);
            o[i] = 0.0f;
          }
          float maxScore = -FLT_MAX;
          float sumExp = 0.0f;
          const bool selecting = p.totalGroups > p.groupBudget;
          const int c = p.ratio;
          const int selectedPosCount = p.groupBudget * c;
          const int tailStart = p.totalGroups * c;
          const int attendedLen = selecting ? (selectedPosCount + (p.position + 1 - tailStart)) : (p.position + 1);
          const int begin = chunk * p.chunkLen;
          const int end = min(attendedLen, begin + p.chunkLen);
          for (int idx = begin; idx < end; ++idx) {
            int j;
            if (!selecting) {
              j = idx;
            } else if (idx < selectedPosCount) {
              j = selectedGroups[idx / c] * c + (idx % c);
            } else {
              j = tailStart + (idx - selectedPosCount);
            }
            device const q4n_act* keys;
            device const q4n_act* values;
            long row;
            if (j < p.position) {
              const int blk = j / p.kvBlockRows;
              const int loc = j % p.kvBlockRows;
              keys = keyBlocks[blk].ptr;
              values = valueBlocks[blk].ptr;
              row = (long(loc) * p.kvHeads + kh) * HD + int(lane) * per;
            } else {
              keys = newKey;
              values = newValue;
              row = long(kh) * HD + int(lane) * per;
            }
            float score = 0.0f;
            for (int i = 0; i < per; ++i) score += qv[i] * float(keys[row + i]);
            score = simd_sum(score);
            const float newMax = metal::max(maxScore, score);
            const float factor = metal::exp(maxScore - newMax);
            const float e = metal::exp(score - newMax);
            maxScore = newMax;
            sumExp = sumExp * factor + e;
            for (int i = 0; i < per; ++i) o[i] = o[i] * factor + e * float(values[row + i]);
          }
          const int slot = h * p.chunks + chunk;
          if (lane == 0) {
            partM[slot] = maxScore;
            partL[slot] = sumExp;
          }
          for (int i = 0; i < per; ++i) partO[long(slot) * HD + int(lane) * per + i] = o[i];
        }

        // ---- Quantized QSA KV cache kernels (Q8 / Q4, affine FP16 scale+bias) ----
        //
        // Layout per [headDim] head vector (bytes):
        //   [0 ..< numGroups * 4):            half2(scale, bias) per group of FC_A_GS channels
        //   [numGroups * 4 ..< packedBytes):  uint8 codes (FC_A_BITS == 8) or packed nibbles
        //                                     (FC_A_BITS == 4: low nibble = 2*k, high = 2*k+1)

        struct Q4NByteBlockPtr {
          const device uint8_t* ptr;
        };

        inline int q4n_kv_packed_head_bytes(int HD) {
          const int numGroups = HD / FC_A_GS;
          return numGroups * 4 + (FC_A_BITS == 8 ? HD : (HD / 2));
        }

        // Quantizes one head held across 32 lanes (vals[j] = channel 32 * j + lane)
        // directly into packed uint8 bytes using affine FP16 (scale, bias) per group.
        inline void q4n_kv_quantize_head(
            const thread float* vals, int HD, uint lane, device uint8_t* outHead) {
          const int numGroups = HD / FC_A_GS;
          device half2* meta = (device half2*)outHead;
          device uint8_t* codes = outHead + numGroups * 4;
          const float qMax = (FC_A_BITS == 8) ? 255.0f : 15.0f;
          if (FC_A_GS == 64) {
            for (int g = 0; g < numGroups; ++g) {
              const float x0 = vals[2 * g];
              const float x1 = vals[2 * g + 1];
              const float mn = simd_min(metal::min(x0, x1));
              const float mx = simd_max(metal::max(x0, x1));
              const half biasH = half(metal::clamp(mn, -65504.0f, 65504.0f));
              const float biasF = float(biasH);
              const float span = metal::max(0.0f, mx - biasF);
              const half scaleH = half(metal::clamp(span / qMax, 0.0f, 65504.0f));
              const float scaleF = float(scaleH);
              if (lane == 0) meta[g] = half2(scaleH, biasH);
              const uint8_t q0 = (scaleF > 0.0f)
                  ? uint8_t(metal::clamp(metal::rint((x0 - biasF) / scaleF), 0.0f, qMax)) : 0u;
              const uint8_t q1 = (scaleF > 0.0f)
                  ? uint8_t(metal::clamp(metal::rint((x1 - biasF) / scaleF), 0.0f, qMax)) : 0u;
              if (FC_A_BITS == 8) {
                codes[64 * g + int(lane)] = q0;
                codes[64 * g + 32 + int(lane)] = q1;
              } else {
                const uint8_t q0Hi = uint8_t(simd_shuffle_xor(uint(q0), 1u));
                const uint8_t q1Hi = uint8_t(simd_shuffle_xor(uint(q1), 1u));
                if ((lane & 1u) == 0u) {
                  codes[32 * g + int(lane >> 1)] = uint8_t(q0 | (q0Hi << 4));
                  codes[32 * g + 16 + int(lane >> 1)] = uint8_t(q1 | (q1Hi << 4));
                }
              }
            }
          } else {
            for (int g = 0; g < numGroups; ++g) {
              const float x0 = vals[g];
              const float mn = simd_min(x0);
              const float mx = simd_max(x0);
              const half biasH = half(metal::clamp(mn, -65504.0f, 65504.0f));
              const float biasF = float(biasH);
              const float span = metal::max(0.0f, mx - biasF);
              const half scaleH = half(metal::clamp(span / qMax, 0.0f, 65504.0f));
              const float scaleF = float(scaleH);
              if (lane == 0) meta[g] = half2(scaleH, biasH);
              const uint8_t q0 = (scaleF > 0.0f)
                  ? uint8_t(metal::clamp(metal::rint((x0 - biasF) / scaleF), 0.0f, qMax)) : 0u;
              if (FC_A_BITS == 8) {
                codes[32 * g + int(lane)] = q0;
              } else {
                const uint8_t q0Hi = uint8_t(simd_shuffle_xor(uint(q0), 1u));
                if ((lane & 1u) == 0u) {
                  codes[16 * g + int(lane >> 1)] = uint8_t(q0 | (q0Hi << 4));
                }
              }
            }
          }
        }

        // Direct-read dequantization dot product over lane's `per` contiguous channels
        // [lane * per ..< (lane + 1) * per] of one packed K head.
        inline float q4n_kv_dequant_dot(
            const device uint8_t* head, const thread float* qv, int HD, int per, uint lane) {
          const int numGroups = HD / FC_A_GS;
          const device half2* meta = (const device half2*)head;
          const device uint8_t* codes = head + numGroups * 4;
          float score = 0.0f;
          if (HD == 256 && FC_A_GS == 64) {
            const half2 sb = meta[lane >> 3];
            const float sc = float(sb.x);
            const float bi = float(sb.y);
            if (FC_A_BITS == 4) {
              const uchar4 b = ((const device uchar4*)codes)[lane];
              score += qv[0] * (bi + sc * float(b.x & 0x0Fu));
              score += qv[1] * (bi + sc * float(b.x >> 4));
              score += qv[2] * (bi + sc * float(b.y & 0x0Fu));
              score += qv[3] * (bi + sc * float(b.y >> 4));
              score += qv[4] * (bi + sc * float(b.z & 0x0Fu));
              score += qv[5] * (bi + sc * float(b.z >> 4));
              score += qv[6] * (bi + sc * float(b.w & 0x0Fu));
              score += qv[7] * (bi + sc * float(b.w >> 4));
            } else {
              const uchar4 b0 = ((const device uchar4*)codes)[lane * 2];
              const uchar4 b1 = ((const device uchar4*)codes)[lane * 2 + 1];
              score += qv[0] * (bi + sc * float(b0.x));
              score += qv[1] * (bi + sc * float(b0.y));
              score += qv[2] * (bi + sc * float(b0.z));
              score += qv[3] * (bi + sc * float(b0.w));
              score += qv[4] * (bi + sc * float(b1.x));
              score += qv[5] * (bi + sc * float(b1.y));
              score += qv[6] * (bi + sc * float(b1.z));
              score += qv[7] * (bi + sc * float(b1.w));
            }
          } else if (HD == 128 && FC_A_GS == 64) {
            const half2 sb = meta[lane >> 4];
            const float sc = float(sb.x);
            const float bi = float(sb.y);
            if (FC_A_BITS == 4) {
              const uchar2 b = ((const device uchar2*)codes)[lane];
              score += qv[0] * (bi + sc * float(b.x & 0x0Fu));
              score += qv[1] * (bi + sc * float(b.x >> 4));
              score += qv[2] * (bi + sc * float(b.y & 0x0Fu));
              score += qv[3] * (bi + sc * float(b.y >> 4));
            } else {
              const uchar4 b = ((const device uchar4*)codes)[lane];
              score += qv[0] * (bi + sc * float(b.x));
              score += qv[1] * (bi + sc * float(b.y));
              score += qv[2] * (bi + sc * float(b.z));
              score += qv[3] * (bi + sc * float(b.w));
            }
          } else {
            const int d0 = int(lane) * per;
            for (int i = 0; i < per; ++i) {
              const int d = d0 + i;
              const half2 sb = meta[d / FC_A_GS];
              const float sc = float(sb.x);
              const float bi = float(sb.y);
              uint8_t code;
              if (FC_A_BITS == 8) {
                code = codes[d];
              } else {
                const uint8_t packed = codes[d >> 1];
                code = (d & 1) ? (packed >> 4) : (packed & 0x0Fu);
              }
              score += qv[i] * (bi + sc * float(code));
            }
          }
          return score;
        }

        // Direct-read dequantization value accumulation: o[i] = o[i] * factor + e * V[d0 + i].
        inline void q4n_kv_dequant_accum(
            const device uint8_t* head, float factor, float e, thread float* o,
            int HD, int per, uint lane) {
          const int numGroups = HD / FC_A_GS;
          const device half2* meta = (const device half2*)head;
          const device uint8_t* codes = head + numGroups * 4;
          if (HD == 256 && FC_A_GS == 64) {
            const half2 sb = meta[lane >> 3];
            const float sc = float(sb.x);
            const float bi = float(sb.y);
            if (FC_A_BITS == 4) {
              const uchar4 b = ((const device uchar4*)codes)[lane];
              o[0] = o[0] * factor + e * (bi + sc * float(b.x & 0x0Fu));
              o[1] = o[1] * factor + e * (bi + sc * float(b.x >> 4));
              o[2] = o[2] * factor + e * (bi + sc * float(b.y & 0x0Fu));
              o[3] = o[3] * factor + e * (bi + sc * float(b.y >> 4));
              o[4] = o[4] * factor + e * (bi + sc * float(b.z & 0x0Fu));
              o[5] = o[5] * factor + e * (bi + sc * float(b.z >> 4));
              o[6] = o[6] * factor + e * (bi + sc * float(b.w & 0x0Fu));
              o[7] = o[7] * factor + e * (bi + sc * float(b.w >> 4));
            } else {
              const uchar4 b0 = ((const device uchar4*)codes)[lane * 2];
              const uchar4 b1 = ((const device uchar4*)codes)[lane * 2 + 1];
              o[0] = o[0] * factor + e * (bi + sc * float(b0.x));
              o[1] = o[1] * factor + e * (bi + sc * float(b0.y));
              o[2] = o[2] * factor + e * (bi + sc * float(b0.z));
              o[3] = o[3] * factor + e * (bi + sc * float(b0.w));
              o[4] = o[4] * factor + e * (bi + sc * float(b1.x));
              o[5] = o[5] * factor + e * (bi + sc * float(b1.y));
              o[6] = o[6] * factor + e * (bi + sc * float(b1.z));
              o[7] = o[7] * factor + e * (bi + sc * float(b1.w));
            }
          } else if (HD == 128 && FC_A_GS == 64) {
            const half2 sb = meta[lane >> 4];
            const float sc = float(sb.x);
            const float bi = float(sb.y);
            if (FC_A_BITS == 4) {
              const uchar2 b = ((const device uchar2*)codes)[lane];
              o[0] = o[0] * factor + e * (bi + sc * float(b.x & 0x0Fu));
              o[1] = o[1] * factor + e * (bi + sc * float(b.x >> 4));
              o[2] = o[2] * factor + e * (bi + sc * float(b.y & 0x0Fu));
              o[3] = o[3] * factor + e * (bi + sc * float(b.y >> 4));
            } else {
              const uchar4 b = ((const device uchar4*)codes)[lane];
              o[0] = o[0] * factor + e * (bi + sc * float(b.x));
              o[1] = o[1] * factor + e * (bi + sc * float(b.y));
              o[2] = o[2] * factor + e * (bi + sc * float(b.z));
              o[3] = o[3] * factor + e * (bi + sc * float(b.w));
            }
          } else {
            const int d0 = int(lane) * per;
            for (int i = 0; i < per; ++i) {
              const int d = d0 + i;
              const half2 sb = meta[d / FC_A_GS];
              const float sc = float(sb.x);
              const float bi = float(sb.y);
              uint8_t code;
              if (FC_A_BITS == 8) {
                code = codes[d];
              } else {
                const uint8_t packed = codes[d >> 1];
                code = (d & 1) ? (packed >> 4) : (packed & 0x0Fu);
              }
              o[i] = o[i] * factor + e * (bi + sc * float(code));
            }
          }
        }

        // Quantized twin of q4n_qsa_prep: norms & RoPE of Q, K, and indexer group key,
        // packing newKey and newValue directly into Q8/Q4 uint8 bytes on the GPU.
        kernel void q4n_qsa_prep_q(
            device const q4n_act* qkvi [[buffer(0)]],
            device const bfloat* qNorm [[buffer(1)]],
            device const bfloat* kNorm [[buffer(2)]],
            device const bfloat* idxKNorm [[buffer(3)]],
            device const float* rope [[buffer(4)]],
            device q4n_act* qOut [[buffer(5)]],
            device uint8_t* newKey [[buffer(6)]],
            device uint8_t* newValue [[buffer(7)]],
            device q4n_act* rawKeys [[buffer(8)]],
            device q4n_act* groupKey [[buffer(9)]],
            constant Q4NParams& p [[buffer(10)]],
            uint tg [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int HD = p.headDim;
          const int rh = p.ropeHalf;
          device const float* cosP = rope;
          device const float* sinP = rope + rh;
          const int qgWidth = p.qHeads * 2 * HD;
          float v[8];
          if (int(tg) < p.qHeads) {
            const int h = int(tg);
            for (int j = 0; j < HD / 32; ++j) v[j] = float(qkvi[h * 2 * HD + int(lane) + 32 * j]);
            q4n_qsa_norm_rope(v, HD, qNorm, p.qsaNormMode, p.qsaEps, cosP, sinP, lane, qOut + h * HD);
          } else if (int(tg) < p.qHeads + p.kvHeads) {
            const int kh = int(tg) - p.qHeads;
            const int kBase = qgWidth + kh * HD;
            const int vBase = qgWidth + p.kvHeads * HD + kh * HD;
            const int slots = HD / 32;
            const int packedBytes = q4n_kv_packed_head_bytes(HD);
            float vVals[8];
            for (int j = 0; j < slots; ++j) {
              v[j] = float(qkvi[kBase + int(lane) + 32 * j]);
              vVals[j] = float(qkvi[vBase + int(lane) + 32 * j]);
            }
            float lsq = 0.0f;
            for (int j = 0; j < slots; ++j) lsq += v[j] * v[j];
            const float inv = metal::rsqrt(simd_sum(lsq) / float(HD) + p.qsaEps);
            float n[8];
            for (int j = 0; j < slots; ++j) {
              const float wf = float(kNorm[int(lane) + 32 * j]);
              n[j] = p.qsaNormMode == 0 ? float(q4n_act(v[j] * inv * (wf + 1.0f)))
                                        : float(q4n_act(v[j] * inv * wf));
            }
            const float c = cosP[lane];
            const float s = sinP[lane];
            const float x0 = n[0];
            const float x1 = n[1];
            float kVals[8];
            kVals[0] = float(q4n_act(x0 * c - x1 * s));
            kVals[1] = float(q4n_act(x1 * c + x0 * s));
            for (int j = 2; j < slots; ++j) kVals[j] = float(q4n_act(n[j]));
            q4n_kv_quantize_head(kVals, HD, lane, newKey + long(kh) * packedBytes);
            q4n_kv_quantize_head(vVals, HD, lane, newValue + long(kh) * packedBytes);
          } else {
            const int ID = p.idxDim;
            const int base = qgWidth + 2 * p.kvHeads * HD + p.idxHeads * ID;
            const int first = p.position / p.ratio * p.ratio;
            for (int j = 0; j < ID / 32; ++j) {
              const q4n_act raw = qkvi[base + int(lane) + 32 * j];
              v[j] = float(raw);
              rawKeys[(p.position - first) * ID + int(lane) + 32 * j] = raw;
            }
            if (p.groupComplete != 0) {
              float m[8];
              for (int j = 0; j < ID / 32; ++j) {
                float acc = 0.0f;
                for (int r = first; r < p.position; ++r) {
                  acc += float(rawKeys[(r - first) * ID + int(lane) + 32 * j]);
                }
                acc += v[j];
                m[j] = float(q4n_act(acc / float(p.ratio)));
              }
              q4n_qsa_norm_rope(m, ID, idxKNorm, p.qsaNormMode, p.qsaEps, rope + 2 * rh,
                  rope + 3 * rh, lane, groupKey);
            }
          }
        }

        // Quantized twin of q4n_qsa_attend: direct-read dequantization over 1-2 dense blocks.
        kernel void q4n_qsa_attend_q(
            device const q4n_act* q [[buffer(0)]],
            device const uint8_t* keysA [[buffer(1)]],
            device const uint8_t* valuesA [[buffer(2)]],
            device float* partM [[buffer(3)]],
            device float* partL [[buffer(4)]],
            device float* partO [[buffer(5)]],
            constant Q4NParams& p [[buffer(6)]],
            device const uint8_t* keysB [[buffer(7)]],
            device const uint8_t* valuesB [[buffer(8)]],
            device const uint8_t* newKey [[buffer(9)]],
            device const uint8_t* newValue [[buffer(10)]],
            uint3 tgp [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int HD = p.headDim;
          const int per = HD / 32;
          const int packedBytes = q4n_kv_packed_head_bytes(HD);
          const int chunk = int(tgp.x);
          const int kh = int(tgp.y);
          const int h = kh * (p.qHeads / p.kvHeads) + int(sg);
          float qv[8];
          float o[8];
          for (int i = 0; i < per; ++i) {
            qv[i] = p.scale * float(q[h * HD + int(lane) * per + i]);
            o[i] = 0.0f;
          }
          float maxScore = -FLT_MAX;
          float sumExp = 0.0f;
          const int length = p.position + 1;
          const int begin = chunk * p.chunkLen;
          const int end = min(length, begin + p.chunkLen);
          for (int j = begin; j < end; ++j) {
            const device uint8_t* kHead;
            const device uint8_t* vHead;
            if (j < p.segA) {
              const long byteOff = (long(j) * p.kvHeads + kh) * packedBytes;
              kHead = keysA + byteOff;
              vHead = valuesA + byteOff;
            } else if (j < p.position) {
              const long byteOff = (long(j - p.segA) * p.kvHeads + kh) * packedBytes;
              kHead = keysB + byteOff;
              vHead = valuesB + byteOff;
            } else {
              const long byteOff = long(kh) * packedBytes;
              kHead = newKey + byteOff;
              vHead = newValue + byteOff;
            }
            float score = simd_sum(q4n_kv_dequant_dot(kHead, qv, HD, per, lane));
            const float newMax = metal::max(maxScore, score);
            const float factor = metal::exp(maxScore - newMax);
            const float e = metal::exp(score - newMax);
            maxScore = newMax;
            sumExp = sumExp * factor + e;
            q4n_kv_dequant_accum(vHead, factor, e, o, HD, per, lane);
          }
          const int slot = h * p.chunks + chunk;
          if (lane == 0) {
            partM[slot] = maxScore;
            partL[slot] = sumExp;
          }
          for (int i = 0; i < per; ++i) partO[long(slot) * HD + int(lane) * per + i] = o[i];
        }

        // Quantized twin of q4n_qsa_attend_sparse: direct-read dequantization over
        // arbitrary quantized K/V cache blocks via block pointer tables.
        kernel void q4n_qsa_attend_sparse_q(
            device const q4n_act* q [[buffer(0)]],
            device const Q4NByteBlockPtr* keyBlocks [[buffer(1)]],
            device const Q4NByteBlockPtr* valueBlocks [[buffer(2)]],
            device float* partM [[buffer(3)]],
            device float* partL [[buffer(4)]],
            device float* partO [[buffer(5)]],
            constant Q4NParams& p [[buffer(6)]],
            device const int* selectedGroups [[buffer(7)]],
            device const uint8_t* newKey [[buffer(8)]],
            device const uint8_t* newValue [[buffer(9)]],
            uint3 tgp [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int HD = p.headDim;
          const int per = HD / 32;
          const int packedBytes = q4n_kv_packed_head_bytes(HD);
          const int chunk = int(tgp.x);
          const int kh = int(tgp.y);
          const int h = kh * (p.qHeads / p.kvHeads) + int(sg);
          float qv[8];
          float o[8];
          for (int i = 0; i < per; ++i) {
            qv[i] = p.scale * float(q[h * HD + int(lane) * per + i]);
            o[i] = 0.0f;
          }
          float maxScore = -FLT_MAX;
          float sumExp = 0.0f;
          const bool selecting = p.totalGroups > p.groupBudget;
          const int c = p.ratio;
          const int selectedPosCount = p.groupBudget * c;
          const int tailStart = p.totalGroups * c;
          const int attendedLen = selecting ? (selectedPosCount + (p.position + 1 - tailStart)) : (p.position + 1);
          const int begin = chunk * p.chunkLen;
          const int end = min(attendedLen, begin + p.chunkLen);
          for (int idx = begin; idx < end; ++idx) {
            int j;
            if (!selecting) {
              j = idx;
            } else if (idx < selectedPosCount) {
              j = selectedGroups[idx / c] * c + (idx % c);
            } else {
              j = tailStart + (idx - selectedPosCount);
            }
            const device uint8_t* kHead;
            const device uint8_t* vHead;
            if (j < p.position) {
              const int blk = j / p.kvBlockRows;
              const int loc = j % p.kvBlockRows;
              const long byteOff = (long(loc) * p.kvHeads + kh) * packedBytes;
              kHead = keyBlocks[blk].ptr + byteOff;
              vHead = valueBlocks[blk].ptr + byteOff;
            } else {
              const long byteOff = long(kh) * packedBytes;
              kHead = newKey + byteOff;
              vHead = newValue + byteOff;
            }
            float score = simd_sum(q4n_kv_dequant_dot(kHead, qv, HD, per, lane));
            const float newMax = metal::max(maxScore, score);
            const float factor = metal::exp(maxScore - newMax);
            const float e = metal::exp(score - newMax);
            maxScore = newMax;
            sumExp = sumExp * factor + e;
            q4n_kv_dequant_accum(vHead, factor, e, o, HD, per, lane);
          }
          const int slot = h * p.chunks + chunk;
          if (lane == 0) {
            partM[slot] = maxScore;
            partL[slot] = sumExp;
          }
          for (int i = 0; i < per; ++i) partO[long(slot) * HD + int(lane) * per + i] = o[i];
        }

        // ---- GPU-side SLRU slot lookup and single-CB hit-chain gating ----

        struct Q4NHitChainControl {
          int stopped;
          int stoppedLayer;
          int completedLayers;
          int pad;
        };

        struct Q4NIndirectDispatchArgs {
          uint x;
          uint y;
          uint z;
          uint pad;
        };

        struct Q4NResolveParams {
          int layerIndex;
          int expertStride;
          int rows;
          int topK;
          int enableStart;
          int enableCount;
          int pad0;
          int pad1;
        };

        // Single-row (1-simdgroup) GPU slot lookup: inspects `ids[0..<topK]` in
        // `slotTable[layerIndex * expertStride + eid]`. If all `topK` experts hit
        // (`slot >= 0`), writes `slotsOut`, copies `templateArgs[enableStart ..< enableStart + enableCount]`
        // into `activeArgs`, and increments `ctrl->completedLayers`. If any misses
        // (`slot < 0`), sets `ctrl->stopped = 1` and `ctrl->stoppedLayer = layerIndex`,
        // leaving downstream `activeArgs` at `{0, 0, 0}`.
        kernel void q4n_resolve_expert_slots(
            device const int* ids [[buffer(0)]],
            device const short* slotTable [[buffer(1)]],
            device int* slotsOut [[buffer(2)]],
            device Q4NHitChainControl* ctrl [[buffer(3)]],
            device const Q4NIndirectDispatchArgs* templateArgs [[buffer(4)]],
            device Q4NIndirectDispatchArgs* activeArgs [[buffer(5)]],
            constant Q4NResolveParams& p [[buffer(6)]],
            uint lane [[thread_index_in_simdgroup]]) {
          if (ctrl->stopped != 0) return;

          int resolved = 0;
          bool missed = false;
          if (int(lane) < p.topK) {
            const int eid = ids[lane];
            resolved = (eid >= 0 && eid < p.expertStride)
                ? int(slotTable[p.layerIndex * p.expertStride + eid])
                : -1;
            missed = (resolved < 0);
          }
          if (simd_any(missed)) {
            if (lane == 0) {
              ctrl->stopped = 1;
              ctrl->stoppedLayer = p.layerIndex;
            }
            return;
          }
          if (int(lane) < p.topK) {
            slotsOut[lane] = resolved;
          }
          for (int i = int(lane); i < p.enableCount; i += 32) {
            const int idx = p.enableStart + i;
            activeArgs[idx] = templateArgs[idx];
          }
          if (lane == 0) {
            ctrl->completedLayers += 1;
          }
        }

        // Multi-row verify (1-simdgroup, `rows * topK <= 64`) GPU slot lookup:
        // inspects every `(row, slot)` pair in `slotTable[layerIndex]`. On all-hit,
        // bitonic-sorts the pairs by `(stackRow, rowIdx, slotIdx)` ascending
        // (matching CPU `setEntries`), writes flattened triples into `entriesOut`,
        // activates `activeArgs[enableStart ..< enableStart + enableCount]`, and
        // increments `ctrl->completedLayers`. On any miss, sets `ctrl->stopped = 1`
        // and `ctrl->stoppedLayer = layerIndex`, leaving downstream args `{0, 0, 0}`.
        kernel void q4n_resolve_expert_slots_rows(
            device const int* ids [[buffer(0)]],
            device const short* slotTable [[buffer(1)]],
            device int* entriesOut [[buffer(2)]],
            device Q4NHitChainControl* ctrl [[buffer(3)]],
            device const Q4NIndirectDispatchArgs* templateArgs [[buffer(4)]],
            device Q4NIndirectDispatchArgs* activeArgs [[buffer(5)]],
            constant Q4NResolveParams& p [[buffer(6)]],
            uint lane [[thread_index_in_simdgroup]]) {
          if (ctrl->stopped != 0) return;

          const int total = p.rows * p.topK;
          threadgroup uint sortKeys[64];
          bool missed = false;
          for (int idx = int(lane); idx < 64; idx += 32) {
            if (idx < total) {
              const int eid = ids[idx];
              const int slot = (eid >= 0 && eid < p.expertStride)
                  ? int(slotTable[p.layerIndex * p.expertStride + eid])
                  : -1;
              if (slot < 0) {
                missed = true;
                sortKeys[idx] = 0xFFFFFFFFu;
              } else {
                const uint rowIdx = uint(idx / p.topK);
                const uint slotIdx = uint(idx % p.topK);
                sortKeys[idx] = (uint(slot) << 8) | (rowIdx << 4) | slotIdx;
              }
            } else {
              sortKeys[idx] = 0xFFFFFFFFu;
            }
          }
          if (simd_any(missed)) {
            if (lane == 0) {
              ctrl->stopped = 1;
              ctrl->stoppedLayer = p.layerIndex;
            }
            return;
          }
          const int sortN = (total <= 32) ? 32 : 64;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (int k = 2; k <= sortN; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
              for (int i = int(lane); i < sortN; i += 32) {
                const int ixj = i ^ j;
                if (ixj > i) {
                  const uint a = sortKeys[i];
                  const uint b = sortKeys[ixj];
                  const bool asc = ((i & k) == 0);
                  if ((asc && a > b) || (!asc && a < b)) {
                    sortKeys[i] = b;
                    sortKeys[ixj] = a;
                  }
                }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
            }
          }
          for (int idx = int(lane); idx < total; idx += 32) {
            const uint key = sortKeys[idx];
            entriesOut[idx * 3 + 0] = int(key >> 8);
            entriesOut[idx * 3 + 1] = int((key >> 4) & 0xFu);
            entriesOut[idx * 3 + 2] = int(key & 0xFu);
          }
          for (int i = int(lane); i < p.enableCount; i += 32) {
            const int idx = p.enableStart + i;
            activeArgs[idx] = templateArgs[idx];
          }
          if (lane == 0) {
            ctrl->completedLayers += 1;
          }
        }
        """
}

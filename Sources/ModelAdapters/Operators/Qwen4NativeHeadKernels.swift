import Foundation

/// The Metal source of ``Qwen4NativeHead``: the final hyper-connection mixer,
/// the pinned quantized `lm_head`, and the fused greedy argmax with finite
/// check for `1 ..< 5` rows in one command buffer on the native pass's queue.
///
/// | kernel | what it computes |
/// | --- | --- |
/// | `q4nh_stream_norms` | grouped RMSNorm of each stream and row, matching ``Qwen4MetalKernels/groupedRMSNorm`` |
/// | `q4nh_mixer_down` | final mixer down projection and `silu(down / S)` for `T` rows |
/// | `q4nh_mixer_up` | final mixer up projection, `sigmoid(up) * normed`, and BF16 mean over streams for `T` rows |
/// | `q4nh_lm_head` | affine 3/4/5/6/8-bit `lm_head` over `T` rows sharing weight loads, writing BF16/FP32 logits and per-threadgroup argmax and finite partials |
/// | `q4nh_argmax_final` | final reduction over threadgroup partials to each row's greedy token id (ties to lower index) and non-finite flag |
/// | `q4nh_lm_head_margin` | single-row affine 3/4/5/6/8-bit `lm_head` writing no logits buffer, emitting per-threadgroup top-1, top-2 and finite partials for MTP drafting |
/// | `q4nh_argmax_margin_final` | final reduction over threadgroup top-1/top-2 partials to greedy token id, float32 top-1 minus top-2 margin (0 at ties), and non-finite flag |
///
/// The quantized load, dot and block-walk helpers follow MLX's
/// `mlx/backend/metal/kernels/quantized.h` (MIT licence, Copyright 2023 Apple
/// Inc.), matching `qmv_fast_impl` (when `N % 8 == 0 && K % 512 == 0`) and
/// `qmv_impl` (otherwise) for 3-, 4-, 5-, 6- and 8-bit affine weights.
enum Qwen4NativeHeadKernels {
    static let maximumRows = Qwen4NativeLayerRowsKernels.maximumRows

    static let source = """
        #include <metal_stdlib>
        using namespace metal;

        #if defined(Q4N_F32) && Q4N_F32
        typedef float q4n_act;
        #else
        typedef bfloat q4n_act;
        #endif

        #define Q4NH_UNROLL _Pragma("clang loop unroll(full)")

        struct Q4NHParams {
          int D;
          int S;
          int L;
          int V;
          int activeV;
          int normMode;
          float eps;
          int numTGs;
        };

        constant int FC_BITS [[function_constant(0)]];
        constant int FC_GS [[function_constant(1)]];
        constant int FC_ROWS [[function_constant(2)]];
        constant bool FC_FAST [[function_constant(3)]];
        constant int FC_MAX_G [[function_constant(4)]];
        constant bool FC_WRITE_LOGITS [[function_constant(5)]];
        constant bool FC_INDEXED [[function_constant(6)]];

        // ---- MLX (quantized.h / unary_ops.h), MIT licence, Copyright 2023 Apple Inc. ----

        template <int bits, int wsize = 32>
        inline constexpr short q4nh_pack_factor() {
          return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : wsize / bits);
        }

        template <int bits, int wsize = 32>
        inline constexpr short q4nh_bytes_per_pack() {
          constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
          return power_of_2_bits ? (wsize / 8) : (bits == 5 ? 5 : 3);
        }

        inline q4n_act q4nh_sigmoid(q4n_act x) {
          q4n_act ex = q4n_act(metal::exp(metal::abs(float(x))));
          q4n_act y = q4n_act(1.0f) / (q4n_act(1.0f) + ex);
          return (x < q4n_act(0.0f)) ? y : (q4n_act(1.0f) - y);
        }

        template <typename U, int values_per_thread, int bits>
        inline U q4nh_load_vector(const device q4n_act* x, thread U* x_thread) {
          static_assert(
              bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8,
              "q4nh: 3, 4, 5, 6 or 8 bits");
          U sum = 0;
          if (bits == 4) {
            Q4NH_UNROLL for (int i = 0; i < values_per_thread; i += 4) {
              sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
              x_thread[i] = x[i];
              x_thread[i + 1] = x[i + 1] / 16.0f;
              x_thread[i + 2] = x[i + 2] / 256.0f;
              x_thread[i + 3] = x[i + 3] / 4096.0f;
            }
          } else if (bits == 6) {
            Q4NH_UNROLL for (int i = 0; i < values_per_thread; i += 4) {
              sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
              x_thread[i] = x[i];
              x_thread[i + 1] = x[i + 1] / 64.0f;
              x_thread[i + 2] = x[i + 2] / 16.0f;
              x_thread[i + 3] = x[i + 3] / 4.0f;
            }
          } else if (bits == 3 || bits == 5 || bits == 8) {
            Q4NH_UNROLL for (int i = 0; i < values_per_thread; i++) {
              sum += x[i];
              x_thread[i] = x[i];
            }
          }
          return sum;
        }

        template <typename U, int values_per_thread, int bits>
        inline U q4nh_load_vector_safe(const device q4n_act* x, thread U* x_thread, int N) {
          static_assert(
              bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8,
              "q4nh: 3, 4, 5, 6 or 8 bits");
          U sum = 0;
          if (bits == 4) {
            for (int i = 0; i < N; i += 4) {
              sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
              x_thread[i] = x[i];
              x_thread[i + 1] = x[i + 1] / 16.0f;
              x_thread[i + 2] = x[i + 2] / 256.0f;
              x_thread[i + 3] = x[i + 3] / 4096.0f;
            }
          } else if (bits == 6) {
            for (int i = 0; i < N; i += 4) {
              sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
              x_thread[i] = x[i];
              x_thread[i + 1] = x[i + 1] / 64.0f;
              x_thread[i + 2] = x[i + 2] / 16.0f;
              x_thread[i + 3] = x[i + 3] / 4.0f;
            }
          } else if (bits == 3 || bits == 5 || bits == 8) {
            for (int i = 0; i < N; i++) {
              sum += x[i];
              x_thread[i] = x[i];
            }
          }
          for (int i = N; i < values_per_thread; i++) {
            x_thread[i] = 0;
          }
          return sum;
        }

        template <typename U, int values_per_thread, int bits, int G, bool aligned16>
        inline void q4nh_qdot_rows(
            const device uint8_t* w, const thread U* x_thread, U scale, U bias,
            const thread U* sum, int r, thread float* result) {
          static_assert(
              bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8,
              "q4nh: 3, 4, 5, 6 or 8 bits");
          U accum[G];
          Q4NH_UNROLL for (int t = 0; t < G; ++t) accum[t] = 0;
          if (bits == 3) {
            if (aligned16 && values_per_thread == 16) {
              const device uint16_t* w16 = (const device uint16_t*)w;
              const uint16_t u0 = w16[0];
              const uint16_t u1 = w16[1];
              const uint16_t u2 = w16[2];
              const uint32_t p0 = uint32_t(u0) | (uint32_t(u1 & 0xffu) << 16);
              const uint32_t p1 = uint32_t(u1 >> 8) | (uint32_t(u2) << 8);
              const U a0 = U(p0 & 7u), a1 = U((p0 >> 3) & 7u), a2 = U((p0 >> 6) & 7u), a3 = U((p0 >> 9) & 7u);
              const U a4 = U((p0 >> 12) & 7u), a5 = U((p0 >> 15) & 7u), a6 = U((p0 >> 18) & 7u), a7 = U((p0 >> 21) & 7u);
              const U b0 = U(p1 & 7u), b1 = U((p1 >> 3) & 7u), b2 = U((p1 >> 6) & 7u), b3 = U((p1 >> 9) & 7u);
              const U b4 = U((p1 >> 12) & 7u), b5 = U((p1 >> 15) & 7u), b6 = U((p1 >> 18) & 7u), b7 = U((p1 >> 21) & 7u);
              Q4NH_UNROLL for (int t = 0; t < G; ++t) {
                const thread U* xt = x_thread + t * 16;
                U a = 0;
                a = metal::fma(xt[0], a0, a); a = metal::fma(xt[1], a1, a);
                a = metal::fma(xt[2], a2, a); a = metal::fma(xt[3], a3, a);
                a = metal::fma(xt[4], a4, a); a = metal::fma(xt[5], a5, a);
                a = metal::fma(xt[6], a6, a); a = metal::fma(xt[7], a7, a);
                a = metal::fma(xt[8], b0, a); a = metal::fma(xt[9], b1, a);
                a = metal::fma(xt[10], b2, a); a = metal::fma(xt[11], b3, a);
                a = metal::fma(xt[12], b4, a); a = metal::fma(xt[13], b5, a);
                a = metal::fma(xt[14], b6, a); a = metal::fma(xt[15], b7, a);
                accum[t] = a;
              }
            } else {
              Q4NH_UNROLL for (int i = 0; i < (values_per_thread / 8); ++i) {
                const device uint8_t* wi = w + 3 * i;
                const uint32_t u = uint32_t(wi[0]) | (uint32_t(wi[1]) << 8) | (uint32_t(wi[2]) << 16);
                const U w0 = U(u & 7u), w1 = U((u >> 3) & 7u), w2 = U((u >> 6) & 7u), w3 = U((u >> 9) & 7u);
                const U w4 = U((u >> 12) & 7u), w5 = U((u >> 15) & 7u), w6 = U((u >> 18) & 7u), w7 = U((u >> 21) & 7u);
                Q4NH_UNROLL for (int t = 0; t < G; ++t) {
                  const thread U* xt = x_thread + t * values_per_thread + 8 * i;
                  accum[t] = metal::fma(xt[0], w0, accum[t]);
                  accum[t] = metal::fma(xt[1], w1, accum[t]);
                  accum[t] = metal::fma(xt[2], w2, accum[t]);
                  accum[t] = metal::fma(xt[3], w3, accum[t]);
                  accum[t] = metal::fma(xt[4], w4, accum[t]);
                  accum[t] = metal::fma(xt[5], w5, accum[t]);
                  accum[t] = metal::fma(xt[6], w6, accum[t]);
                  accum[t] = metal::fma(xt[7], w7, accum[t]);
                }
              }
            }
          } else if (bits == 4) {
            const device uint16_t* ws = (const device uint16_t*)w;
            Q4NH_UNROLL for (int i = 0; i < (values_per_thread / 4); ++i) {
              const uint16_t d = ws[i];
              const U w0 = U(d & 0x000f);
              const U w1 = U(d & 0x00f0);
              const U w2 = U(d & 0x0f00);
              const U w3 = U(d & 0xf000);
              Q4NH_UNROLL for (int t = 0; t < G; ++t) {
                const thread U* xt = x_thread + t * values_per_thread + 4 * i;
                accum[t] += (xt[0] * w0 + xt[1] * w1 + xt[2] * w2 + xt[3] * w3);
              }
            }
          } else if (bits == 5) {
            if (aligned16 && values_per_thread == 16) {
              const device uint16_t* w16 = (const device uint16_t*)w;
              const uint16_t u0 = w16[0];
              const uint16_t u1 = w16[1];
              const uint16_t u2 = w16[2];
              const uint16_t u3 = w16[3];
              const uint16_t u4 = w16[4];
              const uint32_t lo0 = uint32_t(u0) | (uint32_t(u1) << 16);
              const uint32_t hi0 = uint32_t(u2 & 0xffu);
              const uint32_t lo1 = uint32_t(u2 >> 8) | (uint32_t(u3) << 8) | (uint32_t(u4 & 0xffu) << 24);
              const uint32_t hi1 = uint32_t(u4 >> 8);
              const U a0 = U(lo0 & 0x1fu), a1 = U((lo0 >> 5) & 0x1fu);
              const U a2 = U((lo0 >> 10) & 0x1fu), a3 = U((lo0 >> 15) & 0x1fu);
              const U a4 = U((lo0 >> 20) & 0x1fu), a5 = U((lo0 >> 25) & 0x1fu);
              const U a6 = U(((lo0 >> 30) | (hi0 << 2)) & 0x1fu), a7 = U((hi0 >> 3) & 0x1fu);
              const U b0 = U(lo1 & 0x1fu), b1 = U((lo1 >> 5) & 0x1fu);
              const U b2 = U((lo1 >> 10) & 0x1fu), b3 = U((lo1 >> 15) & 0x1fu);
              const U b4 = U((lo1 >> 20) & 0x1fu), b5 = U((lo1 >> 25) & 0x1fu);
              const U b6 = U(((lo1 >> 30) | (hi1 << 2)) & 0x1fu), b7 = U((hi1 >> 3) & 0x1fu);
              Q4NH_UNROLL for (int t = 0; t < G; ++t) {
                const thread U* xt = x_thread + t * 16;
                U a = 0;
                a = metal::fma(xt[0], a0, a); a = metal::fma(xt[1], a1, a);
                a = metal::fma(xt[2], a2, a); a = metal::fma(xt[3], a3, a);
                a = metal::fma(xt[4], a4, a); a = metal::fma(xt[5], a5, a);
                a = metal::fma(xt[6], a6, a); a = metal::fma(xt[7], a7, a);
                a = metal::fma(xt[8], b0, a); a = metal::fma(xt[9], b1, a);
                a = metal::fma(xt[10], b2, a); a = metal::fma(xt[11], b3, a);
                a = metal::fma(xt[12], b4, a); a = metal::fma(xt[13], b5, a);
                a = metal::fma(xt[14], b6, a); a = metal::fma(xt[15], b7, a);
                accum[t] = a;
              }
            } else {
              Q4NH_UNROLL for (int i = 0; i < (values_per_thread / 8); ++i) {
                const device uint8_t* wi = w + 5 * i;
                const uint32_t lo = uint32_t(wi[0]) | (uint32_t(wi[1]) << 8)
                    | (uint32_t(wi[2]) << 16) | (uint32_t(wi[3]) << 24);
                const uint32_t hi = uint32_t(wi[4]);
                const U w0 = U(lo & 0x1fu), w1 = U((lo >> 5) & 0x1fu);
                const U w2 = U((lo >> 10) & 0x1fu), w3 = U((lo >> 15) & 0x1fu);
                const U w4 = U((lo >> 20) & 0x1fu), w5 = U((lo >> 25) & 0x1fu);
                const U w6 = U(((lo >> 30) | (hi << 2)) & 0x1fu), w7 = U((hi >> 3) & 0x1fu);
                Q4NH_UNROLL for (int t = 0; t < G; ++t) {
                  const thread U* xt = x_thread + t * values_per_thread + 8 * i;
                  accum[t] = metal::fma(xt[0], w0, accum[t]);
                  accum[t] = metal::fma(xt[1], w1, accum[t]);
                  accum[t] = metal::fma(xt[2], w2, accum[t]);
                  accum[t] = metal::fma(xt[3], w3, accum[t]);
                  accum[t] = metal::fma(xt[4], w4, accum[t]);
                  accum[t] = metal::fma(xt[5], w5, accum[t]);
                  accum[t] = metal::fma(xt[6], w6, accum[t]);
                  accum[t] = metal::fma(xt[7], w7, accum[t]);
                }
              }
            }
          } else if (bits == 6) {
            if (aligned16 && values_per_thread == 8) {
              const device uint16_t* w16 = (const device uint16_t*)w;
              const uint16_t u0 = w16[0];
              const uint16_t u1 = w16[1];
              const uint16_t u2 = w16[2];
              const uint8_t b0 = uint8_t(u0);
              const uint8_t b1 = uint8_t(u0 >> 8);
              const uint8_t b2 = uint8_t(u1);
              const uint8_t b3 = uint8_t(u1 >> 8);
              const uint8_t b4 = uint8_t(u2);
              const uint8_t b5 = uint8_t(u2 >> 8);
              const U p0_0  = U(b0 & 0x3f);
              const U p0_1a = U(b0 & 0xc0);
              const U p0_1b = U(b1 & 0x0f);
              const U p0_2a = U(b1 & 0xf0);
              const U p0_2b = U(b2 & 0x03);
              const U p0_3  = U(b2 & 0xfc);
              const U p1_0  = U(b3 & 0x3f);
              const U p1_1a = U(b3 & 0xc0);
              const U p1_1b = U(b4 & 0x0f);
              const U p1_2a = U(b4 & 0xf0);
              const U p1_2b = U(b5 & 0x03);
              const U p1_3  = U(b5 & 0xfc);
              Q4NH_UNROLL for (int t = 0; t < G; ++t) {
                const thread U* xt = x_thread + t * 8;
                U a = 0;
                a = metal::fma(p0_0,  xt[0], a);
                a = metal::fma(p0_1a, xt[1], a);
                a = metal::fma(p0_1b, xt[1] * 256.0f, a);
                a = metal::fma(p0_2a, xt[2], a);
                a = metal::fma(p0_2b, xt[2] * 256.0f, a);
                a = metal::fma(p0_3,  xt[3], a);
                a = metal::fma(p1_0,  xt[4], a);
                a = metal::fma(p1_1a, xt[5], a);
                a = metal::fma(p1_1b, xt[5] * 256.0f, a);
                a = metal::fma(p1_2a, xt[6], a);
                a = metal::fma(p1_2b, xt[6] * 256.0f, a);
                a = metal::fma(p1_3,  xt[7], a);
                accum[t] = a;
              }
            } else {
              Q4NH_UNROLL for (int i = 0; i < (values_per_thread / 4); ++i) {
                const device uint8_t* wi = w + 3 * i;
                const uint8_t b0 = wi[0];
                const uint8_t b1 = wi[1];
                const uint8_t b2 = wi[2];
                const U m0  = U(b0 & 0x3f);
                const U m1a = U(b0 & 0xc0);
                const U m1b = U(b1 & 0x0f);
                const U m2a = U(b1 & 0xf0);
                const U m2b = U(b2 & 0x03);
                const U m3  = U(b2 & 0xfc);
                Q4NH_UNROLL for (int t = 0; t < G; ++t) {
                  const thread U* xt = x_thread + t * values_per_thread + 4 * i;
                  accum[t] = metal::fma(m0,  xt[0], accum[t]);
                  accum[t] = metal::fma(m1a, xt[1], accum[t]);
                  accum[t] = metal::fma(m1b, xt[1] * 256.0f, accum[t]);
                  accum[t] = metal::fma(m2a, xt[2], accum[t]);
                  accum[t] = metal::fma(m2b, xt[2] * 256.0f, accum[t]);
                  accum[t] = metal::fma(m3,  xt[3], accum[t]);
                }
              }
            }
          } else if (bits == 8) {
            const device uchar4* ws = (const device uchar4*)w;
            if (values_per_thread == 8) {
              const uchar4 d0 = ws[0];
              const uchar4 d1 = ws[1];
              const U w0 = U(d0.x);
              const U w1 = U(d0.y);
              const U w2 = U(d0.z);
              const U w3 = U(d0.w);
              const U w4 = U(d1.x);
              const U w5 = U(d1.y);
              const U w6 = U(d1.z);
              const U w7 = U(d1.w);
              Q4NH_UNROLL for (int t = 0; t < G; ++t) {
                const thread U* xt = x_thread + t * 8;
                accum[t] = metal::fma(xt[0], w0, accum[t]);
                accum[t] = metal::fma(xt[1], w1, accum[t]);
                accum[t] = metal::fma(xt[2], w2, accum[t]);
                accum[t] = metal::fma(xt[3], w3, accum[t]);
                accum[t] = metal::fma(xt[4], w4, accum[t]);
                accum[t] = metal::fma(xt[5], w5, accum[t]);
                accum[t] = metal::fma(xt[6], w6, accum[t]);
                accum[t] = metal::fma(xt[7], w7, accum[t]);
              }
            } else {
              Q4NH_UNROLL for (int i = 0; i < (values_per_thread / 4); ++i) {
                const uchar4 d = ws[i];
                const U w0 = U(d.x);
                const U w1 = U(d.y);
                const U w2 = U(d.z);
                const U w3 = U(d.w);
                Q4NH_UNROLL for (int t = 0; t < G; ++t) {
                  const thread U* xt = x_thread + t * values_per_thread + 4 * i;
                  accum[t] = metal::fma(xt[0], w0, accum[t]);
                  accum[t] = metal::fma(xt[1], w1, accum[t]);
                  accum[t] = metal::fma(xt[2], w2, accum[t]);
                  accum[t] = metal::fma(xt[3], w3, accum[t]);
                }
              }
            }
          }
          Q4NH_UNROLL for (int t = 0; t < G; ++t) {
            result[t * 4 + r] += metal::fma(scale, accum[t], sum[t] * bias);
          }
        }

        template <typename U, int values_per_thread, int bits, int G>
        inline void q4nh_qdot_safe_rows(
            const device uint8_t* w, const thread U* x_thread, U scale, U bias,
            const thread U* sum, int r, int N, thread float* result) {
          static_assert(
              bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8,
              "q4nh: 3, 4, 5, 6 or 8 bits");
          U accum[G];
          Q4NH_UNROLL for (int t = 0; t < G; ++t) accum[t] = 0;
          if (bits == 3) {
            for (int i = 0; i < (N / 8); ++i) {
              const device uint8_t* wi = w + 3 * i;
              const uint32_t u = uint32_t(wi[0]) | (uint32_t(wi[1]) << 8) | (uint32_t(wi[2]) << 16);
              const U w0 = U(u & 7u), w1 = U((u >> 3) & 7u), w2 = U((u >> 6) & 7u), w3 = U((u >> 9) & 7u);
              const U w4 = U((u >> 12) & 7u), w5 = U((u >> 15) & 7u), w6 = U((u >> 18) & 7u), w7 = U((u >> 21) & 7u);
              Q4NH_UNROLL for (int t = 0; t < G; ++t) {
                const thread U* xt = x_thread + t * values_per_thread + 8 * i;
                accum[t] = metal::fma(xt[0], w0, accum[t]);
                accum[t] = metal::fma(xt[1], w1, accum[t]);
                accum[t] = metal::fma(xt[2], w2, accum[t]);
                accum[t] = metal::fma(xt[3], w3, accum[t]);
                accum[t] = metal::fma(xt[4], w4, accum[t]);
                accum[t] = metal::fma(xt[5], w5, accum[t]);
                accum[t] = metal::fma(xt[6], w6, accum[t]);
                accum[t] = metal::fma(xt[7], w7, accum[t]);
              }
            }
          } else if (bits == 4) {
            const device uint16_t* ws = (const device uint16_t*)w;
            for (int i = 0; i < (N / 4); ++i) {
              const uint16_t d = ws[i];
              const U w0 = U(d & 0x000f);
              const U w1 = U(d & 0x00f0);
              const U w2 = U(d & 0x0f00);
              const U w3 = U(d & 0xf000);
              Q4NH_UNROLL for (int t = 0; t < G; ++t) {
                const thread U* xt = x_thread + t * values_per_thread + 4 * i;
                accum[t] += (xt[0] * w0 + xt[1] * w1 + xt[2] * w2 + xt[3] * w3);
              }
            }
          } else if (bits == 5) {
            for (int i = 0; i < (N / 8); ++i) {
              const device uint8_t* wi = w + 5 * i;
              const uint32_t lo = uint32_t(wi[0]) | (uint32_t(wi[1]) << 8)
                  | (uint32_t(wi[2]) << 16) | (uint32_t(wi[3]) << 24);
              const uint32_t hi = uint32_t(wi[4]);
              const U w0 = U(lo & 0x1fu), w1 = U((lo >> 5) & 0x1fu);
              const U w2 = U((lo >> 10) & 0x1fu), w3 = U((lo >> 15) & 0x1fu);
              const U w4 = U((lo >> 20) & 0x1fu), w5 = U((lo >> 25) & 0x1fu);
              const U w6 = U(((lo >> 30) | (hi << 2)) & 0x1fu), w7 = U((hi >> 3) & 0x1fu);
              Q4NH_UNROLL for (int t = 0; t < G; ++t) {
                const thread U* xt = x_thread + t * values_per_thread + 8 * i;
                accum[t] = metal::fma(xt[0], w0, accum[t]);
                accum[t] = metal::fma(xt[1], w1, accum[t]);
                accum[t] = metal::fma(xt[2], w2, accum[t]);
                accum[t] = metal::fma(xt[3], w3, accum[t]);
                accum[t] = metal::fma(xt[4], w4, accum[t]);
                accum[t] = metal::fma(xt[5], w5, accum[t]);
                accum[t] = metal::fma(xt[6], w6, accum[t]);
                accum[t] = metal::fma(xt[7], w7, accum[t]);
              }
            }
          } else if (bits == 6) {
            for (int i = 0; i < (N / 4); ++i) {
              const device uint8_t* wi = w + 3 * i;
              const uint8_t b0 = wi[0];
              const uint8_t b1 = wi[1];
              const uint8_t b2 = wi[2];
              const U m0  = U(b0 & 0x3f);
              const U m1a = U(b0 & 0xc0);
              const U m1b = U(b1 & 0x0f);
              const U m2a = U(b1 & 0xf0);
              const U m2b = U(b2 & 0x03);
              const U m3  = U(b2 & 0xfc);
              Q4NH_UNROLL for (int t = 0; t < G; ++t) {
                const thread U* xt = x_thread + t * values_per_thread + 4 * i;
                accum[t] = metal::fma(m0,  xt[0], accum[t]);
                accum[t] = metal::fma(m1a, xt[1], accum[t]);
                accum[t] = metal::fma(m1b, xt[1] * 256.0f, accum[t]);
                accum[t] = metal::fma(m2a, xt[2], accum[t]);
                accum[t] = metal::fma(m2b, xt[2] * 256.0f, accum[t]);
                accum[t] = metal::fma(m3,  xt[3], accum[t]);
              }
            }
          } else if (bits == 8) {
            for (int i = 0; i < N; ++i) {
              const U wi = U(w[i]);
              Q4NH_UNROLL for (int t = 0; t < G; ++t) {
                accum[t] = metal::fma(x_thread[t * values_per_thread + i], wi, accum[t]);
              }
            }
          }
          Q4NH_UNROLL for (int t = 0; t < G; ++t) {
            result[t * 4 + r] += metal::fma(scale, accum[t], sum[t] * bias);
          }
        }

        // Fast path (N % 8 == 0 && K % 512 == 0): packs_per_thread = 2, exact qmv_fast_impl walk.
        template <int BITS, int GS, int G, bool INDEXED = false>
        inline void q4nh_rows_fast_pass(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, const device q4n_act* x, thread const long* xoff,
            uint lane, thread float* result, const device uint* tokenIDs = nullptr) {
          typedef float U;
          constexpr int packs_per_thread = 2;
          constexpr int pack_factor = q4nh_pack_factor<BITS, 32>();
          constexpr int bytes_per_pack = q4nh_bytes_per_pack<BITS, 32>();
          constexpr int values_per_thread = pack_factor * packs_per_thread;
          constexpr int block_size = values_per_thread * 32;
          constexpr int scale_step_per_thread = GS / values_per_thread;
          const long in_vec_size_w = long(K) * bytes_per_pack / pack_factor;
          const long in_vec_size_g = long(K) / GS;
          long off_w[4];
          long off_g[4];
          Q4NH_UNROLL for (int r = 0; r < 4; ++r) {
            const int slot = min(row0 + r, rows - 1);
            const int row = INDEXED ? int(tokenIDs[slot]) : slot;
            off_w[r] = long(row) * in_vec_size_w;
            off_g[r] = long(row) * in_vec_size_g;
          }
          const device uint8_t* ws = w + long(lane) * packs_per_thread * bytes_per_pack;
          const device bfloat* sc = scales + lane / scale_step_per_thread;
          const device bfloat* bi = biases + lane / scale_step_per_thread;
          const long xs0 = long(lane) * values_per_thread;
          thread U x_thread[G * values_per_thread];
          U sum[G];
          for (int k = 0; k < K; k += block_size) {
            Q4NH_UNROLL for (int t = 0; t < G; ++t) {
              sum[t] = q4nh_load_vector<U, values_per_thread, BITS>(
                  x + xoff[t] + xs0 + k, x_thread + t * values_per_thread);
            }
            Q4NH_UNROLL for (int r = 0; r < 4; ++r) {
              U s = sc[off_g[r]];
              U b = bi[off_g[r]];
              q4nh_qdot_rows<U, values_per_thread, BITS, G, true>(
                  ws + off_w[r], x_thread, s, b, sum, r, result);
            }
            ws += block_size * bytes_per_pack / pack_factor;
            sc += block_size / GS;
            bi += block_size / GS;
          }
        }

        // Safe path (arbitrary valid K, N): packs_per_thread = 1, exact qmv_impl walk with tail guard.
        template <int BITS, int GS, int G, bool INDEXED = false>
        inline void q4nh_rows_safe_pass(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, const device q4n_act* x, thread const long* xoff,
            uint lane, thread float* result, const device uint* tokenIDs = nullptr) {
          typedef float U;
          constexpr int packs_per_thread = 1;
          constexpr int pack_factor = q4nh_pack_factor<BITS, 32>();
          constexpr int bytes_per_pack = q4nh_bytes_per_pack<BITS, 32>();
          constexpr int values_per_thread = pack_factor * packs_per_thread;
          constexpr int block_size = values_per_thread * 32;
          constexpr int scale_step_per_thread = GS / values_per_thread;
          const long in_vec_size_w = long(K) * bytes_per_pack / pack_factor;
          const long in_vec_size_g = long(K) / GS;
          long off_w[4];
          long off_g[4];
          Q4NH_UNROLL for (int r = 0; r < 4; ++r) {
            const int slot = min(row0 + r, rows - 1);
            const int row = INDEXED ? int(tokenIDs[slot]) : slot;
            off_w[r] = long(row) * in_vec_size_w;
            off_g[r] = long(row) * in_vec_size_g;
          }
          const device uint8_t* ws = w + long(lane) * packs_per_thread * bytes_per_pack;
          const device bfloat* sc = scales + lane / scale_step_per_thread;
          const device bfloat* bi = biases + lane / scale_step_per_thread;
          const long xs0 = long(lane) * values_per_thread;
          thread U x_thread[G * values_per_thread];
          U sum[G];
          int k = 0;
          for (; k < K - block_size; k += block_size) {
            Q4NH_UNROLL for (int t = 0; t < G; ++t) {
              sum[t] = q4nh_load_vector<U, values_per_thread, BITS>(
                  x + xoff[t] + xs0 + k, x_thread + t * values_per_thread);
            }
            Q4NH_UNROLL for (int r = 0; r < 4; ++r) {
              U s = sc[off_g[r]];
              U b = bi[off_g[r]];
              q4nh_qdot_rows<U, values_per_thread, BITS, G, false>(
                  ws + off_w[r], x_thread, s, b, sum, r, result);
            }
            ws += block_size * bytes_per_pack / pack_factor;
            sc += block_size / GS;
            bi += block_size / GS;
          }
          const int remaining = clamp(K - k - int(lane) * values_per_thread, 0, values_per_thread);
          if (remaining > 0) {
            Q4NH_UNROLL for (int t = 0; t < G; ++t) {
              sum[t] = q4nh_load_vector_safe<U, values_per_thread, BITS>(
                  x + xoff[t] + xs0 + k, x_thread + t * values_per_thread, remaining);
            }
            Q4NH_UNROLL for (int r = 0; r < 4; ++r) {
              U s = sc[off_g[r]];
              U b = bi[off_g[r]];
              q4nh_qdot_safe_rows<U, values_per_thread, BITS, G>(
                  ws + off_w[r], x_thread, s, b, sum, r, remaining, result);
            }
          }
        }

        // ---- end of the MLX-derived part ----

        template <int BITS, int GS, int REM, bool FAST, bool INDEXED = false>
        struct Q4NHRowsTail {
          static inline void run(
              const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
              int K, int row0, int rows, const device q4n_act* x, thread const long* xoff,
              uint lane, thread float* result, const device uint* tokenIDs = nullptr) {
            if (FAST) {
              q4nh_rows_fast_pass<BITS, GS, REM, INDEXED>(
                  w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
            } else {
              q4nh_rows_safe_pass<BITS, GS, REM, INDEXED>(
                  w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
            }
          }
        };

        template <int BITS, int GS, bool FAST, bool INDEXED>
        struct Q4NHRowsTail<BITS, GS, 0, FAST, INDEXED> {
          static inline void run(
              const device uint8_t*, const device bfloat*, const device bfloat*,
              int, int, int, const device q4n_act*, thread const long*, uint, thread float*,
              const device uint* = nullptr) {}
        };

        template <int BITS, int GS, int T, int MAX_G, bool FAST, bool INDEXED = false>
        inline void q4nh_rows_t(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, const device q4n_act* x, thread const long* xoff,
            uint lane, thread float* result, const device uint* tokenIDs = nullptr) {
          constexpr int limit = ((BITS == 3 || BITS == 4 || BITS == 5) && FAST) ? (MAX_G < 2 ? MAX_G : 2) : MAX_G;
          constexpr int G = (T <= limit) ? T : limit;
          constexpr int full = (T / G) * G;
          constexpr int rem = T - full;
          Q4NH_UNROLL for (int t0 = 0; t0 < full; t0 += G) {
            if (FAST) {
              q4nh_rows_fast_pass<BITS, GS, G, INDEXED>(
                  w, scales, biases, K, row0, rows, x, xoff + t0, lane, result + t0 * 4, tokenIDs);
            } else {
              q4nh_rows_safe_pass<BITS, GS, G, INDEXED>(
                  w, scales, biases, K, row0, rows, x, xoff + t0, lane, result + t0 * 4, tokenIDs);
            }
          }
          Q4NHRowsTail<BITS, GS, rem, FAST, INDEXED>::run(
              w, scales, biases, K, row0, rows, x, xoff + full, lane, result + full * 4, tokenIDs);
        }

        template <int T, int MAX_G, bool FAST, bool INDEXED = false>
        inline void q4nh_rows_any_fast_t(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, const device q4n_act* x, thread const long* xoff,
            uint lane, thread float* result, const device uint* tokenIDs = nullptr) {
          if (FC_BITS == 6 && FC_GS == 64) {
            q4nh_rows_t<6, 64, T, MAX_G, FAST, INDEXED>(w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
          } else if (FC_BITS == 6 && FC_GS == 128) {
            q4nh_rows_t<6, 128, T, MAX_G, FAST, INDEXED>(w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
          } else if (FC_BITS == 6 && FC_GS == 32) {
            q4nh_rows_t<6, 32, T, MAX_G, FAST, INDEXED>(w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
          } else if (FC_BITS == 8 && FC_GS == 64) {
            q4nh_rows_t<8, 64, T, MAX_G, FAST, INDEXED>(w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
          } else if (FC_BITS == 8 && FC_GS == 128) {
            q4nh_rows_t<8, 128, T, MAX_G, FAST, INDEXED>(w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
          } else if (FC_BITS == 8 && FC_GS == 32) {
            q4nh_rows_t<8, 32, T, MAX_G, FAST, INDEXED>(w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
          } else if (FC_BITS == 4 && FC_GS == 64) {
            q4nh_rows_t<4, 64, T, MAX_G, FAST, INDEXED>(w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
          } else if (FC_BITS == 4 && FC_GS == 128) {
            q4nh_rows_t<4, 128, T, MAX_G, FAST, INDEXED>(w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
          } else if (FC_BITS == 4 && FC_GS == 32) {
            q4nh_rows_t<4, 32, T, MAX_G, FAST, INDEXED>(w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
          } else if (FC_BITS == 5 && FC_GS == 64) {
            q4nh_rows_t<5, 64, T, MAX_G, FAST, INDEXED>(w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
          } else if (FC_BITS == 5 && FC_GS == 128) {
            q4nh_rows_t<5, 128, T, MAX_G, FAST, INDEXED>(w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
          } else if (FC_BITS == 5 && FC_GS == 32) {
            q4nh_rows_t<5, 32, T, MAX_G, FAST, INDEXED>(w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
          } else if (FC_BITS == 3 && FC_GS == 64) {
            q4nh_rows_t<3, 64, T, MAX_G, FAST, INDEXED>(w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
          } else if (FC_BITS == 3 && FC_GS == 128) {
            q4nh_rows_t<3, 128, T, MAX_G, FAST, INDEXED>(w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
          } else if (FC_BITS == 3 && FC_GS == 32) {
            q4nh_rows_t<3, 32, T, MAX_G, FAST, INDEXED>(w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
          }
        }

        template <int T, int MAX_G, bool INDEXED = false>
        inline void q4nh_rows_any_t(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, const device q4n_act* x, thread const long* xoff,
            uint lane, thread float* result, const device uint* tokenIDs = nullptr) {
          if (FC_FAST) {
            q4nh_rows_any_fast_t<T, MAX_G, true, INDEXED>(w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
          } else {
            q4nh_rows_any_fast_t<T, MAX_G, false, INDEXED>(w, scales, biases, K, row0, rows, x, xoff, lane, result, tokenIDs);
          }
        }

        inline bool q4nh_is_non_finite(q4n_act v) {
        #if defined(Q4N_F32) && Q4N_F32
          return (as_type<uint>(v) & 0x7f800000u) == 0x7f800000u;
        #else
          return (as_type<ushort>(v) & 0x7f80u) == 0x7f80u;
        #endif
        }

        inline bool q4nh_better(float val, int idx, float bestVal, int bestIdx) {
          return (bestIdx == INT_MAX) || (val > bestVal) || (val == bestVal && idx < bestIdx);
        }

        inline void q4nh_insert_top2(
            float val, int idx,
            thread float& top1Val, thread int& top1Idx, thread float& top2Val) {
          if (q4nh_better(val, idx, top1Val, top1Idx)) {
            if (top1Idx != INT_MAX) {
              top2Val = max(top2Val, top1Val);
            }
            top1Val = val;
            top1Idx = idx;
          } else if (val > top2Val) {
            top2Val = val;
          }
        }

        inline void q4nh_merge_top2(
            float b1, int bIdx, float b2,
            thread float& a1, thread int& aIdx, thread float& a2) {
          if (bIdx == INT_MAX) return;
          if (q4nh_better(b1, bIdx, a1, aIdx)) {
            const float prevA1 = (aIdx != INT_MAX) ? a1 : -INFINITY;
            a2 = max(prevA1, b2);
            a1 = b1;
            aIdx = bIdx;
          } else {
            a2 = max(a2, b1);
          }
        }

        // 0. Grouped RMSNorm for the final mixer, matching Qwen4MetalKernels.groupedRMSNorm.
        kernel void q4nh_stream_norms(
            device const q4n_act* H [[buffer(0)]],
            device const bfloat* normW [[buffer(1)]],
            device q4n_act* nOut [[buffer(2)]],
            constant Q4NHParams& p [[buffer(3)]],
            uint2 tgp [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint2 tgDims [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float tgSum[32];
          const uint tgSize = tgDims.x;
          const int D = p.D;
          const int s = int(tgp.x);
          const long xBase = (long(tgp.y) * p.S + s) * D;
          const long wBase = long(s) * D;
          const int nsg = int(tgSize) / 32;
          float localSq = 0.0f;
          for (int i = int(tid); i < D; i += int(tgSize)) {
            float v = float(H[xBase + i]);
            localSq = metal::fma(v, v, localSq);
          }
          float sumSq = simd_sum(localSq);
          if (nsg > 1) {
            if (lane == 0) tgSum[sg] = sumSq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sumSq = 0.0f;
            for (int g = 0; g < nsg; ++g) sumSq += tgSum[g];
          }
          const float invRms = metal::rsqrt(sumSq / float(D) + p.eps);
          for (int i = int(tid); i < D; i += int(tgSize)) {
            float v = float(H[xBase + i]);
            float wf = float(normW[wBase + i]);
            if (p.normMode == 0) {
              nOut[xBase + i] = q4n_act(v * invRms * (wf + 1.0f));
            } else {
              q4n_act nt = q4n_act(v * invRms);
              q4n_act wt = q4n_act(wf);
              nOut[xBase + i] = q4n_act(float(nt) * float(wt));
            }
          }
        }

        // 1. Final mixer down projection: silu(down(normed) / S), no inject rows.
        template <int T>
        inline void q4nh_mixer_down_t(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device q4n_act* low, constant Q4NHParams& p,
            uint tg, uint tgSize, uint sg, uint lane) {
          const int nsg = int(tgSize) / 32;
          const int row0 = (int(tg) * nsg + int(sg)) * 4;
          if (row0 >= p.L) return;
          const int K = p.S * p.D;
          long xoff[T];
          float res[T * 4];
          Q4NH_UNROLL for (int t = 0; t < T; ++t) xoff[t] = long(t) * K;
          Q4NH_UNROLL for (int i = 0; i < T * 4; ++i) res[i] = 0.0f;
          q4nh_rows_any_t<T, 4>(w, sc, bi, K, row0, p.L, x, xoff, lane, res);
          Q4NH_UNROLL for (int r = 0; r < 4; ++r) {
            const int row = row0 + r;
            Q4NH_UNROLL for (int t = 0; t < T; ++t) {
              float v = simd_sum(res[t * 4 + r]);
              if (lane == 0 && row < p.L) {
                const q4n_act a = q4n_act(v) / q4n_act(p.S);
                const q4n_act sgm = q4nh_sigmoid(a);
                low[long(t) * p.L + row] = a * sgm;
              }
            }
          }
        }

        kernel void q4nh_mixer_down(
            device const q4n_act* x [[buffer(0)]],
            device const uint8_t* w [[buffer(1)]],
            device const bfloat* sc [[buffer(2)]],
            device const bfloat* bi [[buffer(3)]],
            device q4n_act* low [[buffer(4)]],
            constant Q4NHParams& p [[buffer(5)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tgSize [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          switch (FC_ROWS) {
            case 1: q4nh_mixer_down_t<1>(x, w, sc, bi, low, p, tg, tgSize, sg, lane); break;
            case 2: q4nh_mixer_down_t<2>(x, w, sc, bi, low, p, tg, tgSize, sg, lane); break;
            case 3: q4nh_mixer_down_t<3>(x, w, sc, bi, low, p, tg, tgSize, sg, lane); break;
            case 4: q4nh_mixer_down_t<4>(x, w, sc, bi, low, p, tg, tgSize, sg, lane); break;
            case 5: q4nh_mixer_down_t<5>(x, w, sc, bi, low, p, tg, tgSize, sg, lane); break;
            case 6: q4nh_mixer_down_t<6>(x, w, sc, bi, low, p, tg, tgSize, sg, lane); break;
            case 7: q4nh_mixer_down_t<7>(x, w, sc, bi, low, p, tg, tgSize, sg, lane); break;
            default: q4nh_mixer_down_t<8>(x, w, sc, bi, low, p, tg, tgSize, sg, lane); break;
          }
        }

        // 2. Final mixer up projection, sigmoid * normed, and BF16 mean over streams.
        template <int T>
        inline void q4nh_mixer_up_t(
            device const q4n_act* low, device const q4n_act* n, device const uint8_t* w,
            device const bfloat* sc, device const bfloat* bi, device q4n_act* xOut,
            constant Q4NHParams& p, uint tg, uint tid, uint sg, uint lane,
            threadgroup float* prod) {
          const int L = p.L, D = p.D, S = p.S;
          const int d0 = int(tg) * 4;
          const int s = int(sg);
          long xoff[T];
          float res[T * 4];
          Q4NH_UNROLL for (int t = 0; t < T; ++t) xoff[t] = long(t) * L;
          Q4NH_UNROLL for (int i = 0; i < T * 4; ++i) res[i] = 0.0f;
          q4nh_rows_any_t<T, 4>(w, sc, bi, L, s * D + d0, S * D, low, xoff, lane, res);
          Q4NH_UNROLL for (int r = 0; r < 4; ++r) {
            Q4NH_UNROLL for (int t = 0; t < T; ++t) {
              float v = simd_sum(res[t * 4 + r]);
              if (lane == 0 && d0 + r < D) {
                q4n_act mix = q4nh_sigmoid(q4n_act(v));
                prod[(t * 8 + s) * 4 + r] = float(
                    mix * n[long(t) * S * D + long(s) * D + d0 + r]);
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (int(tid) < 4 * T) {
            const int t = int(tid) / 4;
            const int c = int(tid) % 4;
            if (d0 + c < D) {
              q4n_act total = q4n_act(0.0f);
              for (int k = 0; k < S; ++k) total = q4n_act(float(total) + prod[(t * 8 + k) * 4 + c]);
              xOut[long(t) * D + d0 + c] = q4n_act(float(total) * float(q4n_act(1.0f / float(S))));
            }
          }
        }

        kernel void q4nh_mixer_up(
            device const q4n_act* low [[buffer(0)]],
            device const q4n_act* n [[buffer(1)]],
            device const uint8_t* w [[buffer(2)]],
            device const bfloat* sc [[buffer(3)]],
            device const bfloat* bi [[buffer(4)]],
            device q4n_act* xOut [[buffer(5)]],
            constant Q4NHParams& p [[buffer(6)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float prod[8 * 8 * 4];
          switch (FC_ROWS) {
            case 1: q4nh_mixer_up_t<1>(low, n, w, sc, bi, xOut, p, tg, tid, sg, lane, prod); break;
            case 2: q4nh_mixer_up_t<2>(low, n, w, sc, bi, xOut, p, tg, tid, sg, lane, prod); break;
            case 3: q4nh_mixer_up_t<3>(low, n, w, sc, bi, xOut, p, tg, tid, sg, lane, prod); break;
            case 4: q4nh_mixer_up_t<4>(low, n, w, sc, bi, xOut, p, tg, tid, sg, lane, prod); break;
            case 5: q4nh_mixer_up_t<5>(low, n, w, sc, bi, xOut, p, tg, tid, sg, lane, prod); break;
            case 6: q4nh_mixer_up_t<6>(low, n, w, sc, bi, xOut, p, tg, tid, sg, lane, prod); break;
            case 7: q4nh_mixer_up_t<7>(low, n, w, sc, bi, xOut, p, tg, tid, sg, lane, prod); break;
            default: q4nh_mixer_up_t<8>(low, n, w, sc, bi, xOut, p, tg, tid, sg, lane, prod); break;
          }
        }

        // T == 1 zero-barrier 6-bit fast path (exact MLX qmv_fast_impl math,
        // uint16_t wide weight loads, 2-row interleaved ILP for latency hiding,
        // zero bit diffs vs MLX). Supports both contiguous and indirect-indexed rows.
        template <int GS, bool INDEXED = false>
        inline void q4nh_rows_6bit_fast_r1_mlx(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int activeV, const device q4n_act* x, uint lane, thread float* result,
            const device uint* tokenIDs = nullptr) {
          constexpr int block_size = 256;
          constexpr int scale_step = GS / 8;
          const int stride_w = K * 3 / 4;
          const int stride_g = K / GS;
          const int laneW = int(lane) * 6;
          const int laneG = int(lane) / scale_step;
          const device uint8_t* w0;
          const device uint8_t* w1;
          const device uint8_t* w2;
          const device uint8_t* w3;
          const device bfloat* sc0;
          const device bfloat* sc1;
          const device bfloat* sc2;
          const device bfloat* sc3;
          const device bfloat* bi0;
          const device bfloat* bi1;
          const device bfloat* bi2;
          const device bfloat* bi3;
          if (INDEXED) {
            const int r0 = int(tokenIDs[min(row0 + 0, activeV - 1)]);
            const int r1 = int(tokenIDs[min(row0 + 1, activeV - 1)]);
            const int r2 = int(tokenIDs[min(row0 + 2, activeV - 1)]);
            const int r3 = int(tokenIDs[min(row0 + 3, activeV - 1)]);
            w0 = w + long(r0) * stride_w + laneW;
            w1 = w + long(r1) * stride_w + laneW;
            w2 = w + long(r2) * stride_w + laneW;
            w3 = w + long(r3) * stride_w + laneW;
            sc0 = scales + long(r0) * stride_g + laneG;
            sc1 = scales + long(r1) * stride_g + laneG;
            sc2 = scales + long(r2) * stride_g + laneG;
            sc3 = scales + long(r3) * stride_g + laneG;
            bi0 = biases + long(r0) * stride_g + laneG;
            bi1 = biases + long(r1) * stride_g + laneG;
            bi2 = biases + long(r2) * stride_g + laneG;
            bi3 = biases + long(r3) * stride_g + laneG;
          } else {
            const device uint8_t* ws = w + long(row0) * stride_w + laneW;
            const device bfloat* sc = scales + long(row0) * stride_g + laneG;
            const device bfloat* bi = biases + long(row0) * stride_g + laneG;
            w0 = ws;
            w1 = ws + stride_w;
            w2 = ws + 2 * stride_w;
            w3 = ws + 3 * stride_w;
            sc0 = sc;
            sc1 = sc + stride_g;
            sc2 = sc + 2 * stride_g;
            sc3 = sc + 3 * stride_g;
            bi0 = bi;
            bi1 = bi + stride_g;
            bi2 = bi + 2 * stride_g;
            bi3 = bi + 3 * stride_g;
          }
          const device q4n_act* xp = x + int(lane) * 8;
          float res0 = 0.0f, res1 = 0.0f, res2 = 0.0f, res3 = 0.0f;
          for (int k = 0; k < K; k += block_size) {
            const device vec<q4n_act, 4>* xv = (const device vec<q4n_act, 4>*)xp;
            const vec<q4n_act, 4> v0 = xv[0];
            const vec<q4n_act, 4> v1 = xv[1];
            const float x0 = float(v0[0]);
            const float x1 = float(v0[1]) * (1.0f / 64.0f);
            const float x2 = float(v0[2]) * (1.0f / 16.0f);
            const float x3 = float(v0[3]) * (1.0f / 4.0f);
            const float x4 = float(v1[0]);
            const float x5 = float(v1[1]) * (1.0f / 64.0f);
            const float x6 = float(v1[2]) * (1.0f / 16.0f);
            const float x7 = float(v1[3]) * (1.0f / 4.0f);
            const float x1h = x1 * 256.0f, x2h = x2 * 256.0f;
            const float x5h = x5 * 256.0f, x6h = x6 * 256.0f;
            const q4n_act s0 = ((v0[0] + v0[1]) + v0[2]) + v0[3];
            const q4n_act s1 = ((v1[0] + v1[1]) + v1[2]) + v1[3];
            const float xsum = float(s0) + float(s1);

            // Pair (r=0, r=1) interleaved for 2-way ILP with uint16_t wide loads
            // (stride_w is a multiple of 384 and lane * 6 is even -> 2-byte aligned).
            {
              const device uint16_t* w0_16 = (const device uint16_t*)w0;
              const device uint16_t* w1_16 = (const device uint16_t*)w1;
              const uint16_t u00 = w0_16[0], u01 = w0_16[1], u02 = w0_16[2];
              const uint16_t u10 = w1_16[0], u11 = w1_16[1], u12 = w1_16[2];
              const uint8_t b00 = uint8_t(u00), b01 = uint8_t(u00 >> 8), b02 = uint8_t(u01);
              const uint8_t b10 = uint8_t(u10), b11 = uint8_t(u10 >> 8), b12 = uint8_t(u11);
              float a0 = (b00 & 0x3f) * x0;
              float a1 = (b10 & 0x3f) * x0;
              a0 += (b00 & 0xc0) * x1;      a1 += (b10 & 0xc0) * x1;
              a0 += (b01 & 0x0f) * x1h;     a1 += (b11 & 0x0f) * x1h;
              a0 += (b01 & 0xf0) * x2;      a1 += (b11 & 0xf0) * x2;
              a0 += (b02 & 0x03) * x2h;     a1 += (b12 & 0x03) * x2h;
              a0 += (b02 & 0xfc) * x3;      a1 += (b12 & 0xfc) * x3;
              const uint8_t b03 = uint8_t(u01 >> 8), b04 = uint8_t(u02), b05 = uint8_t(u02 >> 8);
              const uint8_t b13 = uint8_t(u11 >> 8), b14 = uint8_t(u12), b15 = uint8_t(u12 >> 8);
              a0 += (b03 & 0x3f) * x4;      a1 += (b13 & 0x3f) * x4;
              a0 += (b03 & 0xc0) * x5;      a1 += (b13 & 0xc0) * x5;
              a0 += (b04 & 0x0f) * x5h;     a1 += (b14 & 0x0f) * x5h;
              a0 += (b04 & 0xf0) * x6;      a1 += (b14 & 0xf0) * x6;
              a0 += (b05 & 0x03) * x6h;     a1 += (b15 & 0x03) * x6h;
              a0 += (b05 & 0xfc) * x7;      a1 += (b15 & 0xfc) * x7;
              res0 += float(sc0[0]) * a0 + xsum * float(bi0[0]);
              res1 += float(sc1[0]) * a1 + xsum * float(bi1[0]);
            }
            // Pair (r=2, r=3) interleaved.
            {
              const device uint16_t* w2_16 = (const device uint16_t*)w2;
              const device uint16_t* w3_16 = (const device uint16_t*)w3;
              const uint16_t u20 = w2_16[0], u21 = w2_16[1], u22 = w2_16[2];
              const uint16_t u30 = w3_16[0], u31 = w3_16[1], u32 = w3_16[2];
              const uint8_t b20 = uint8_t(u20), b21 = uint8_t(u20 >> 8), b22 = uint8_t(u21);
              const uint8_t b30 = uint8_t(u30), b31 = uint8_t(u30 >> 8), b32 = uint8_t(u31);
              float a2 = (b20 & 0x3f) * x0;
              float a3 = (b30 & 0x3f) * x0;
              a2 += (b20 & 0xc0) * x1;      a3 += (b30 & 0xc0) * x1;
              a2 += (b21 & 0x0f) * x1h;     a3 += (b31 & 0x0f) * x1h;
              a2 += (b21 & 0xf0) * x2;      a3 += (b31 & 0xf0) * x2;
              a2 += (b22 & 0x03) * x2h;     a3 += (b32 & 0x03) * x2h;
              a2 += (b22 & 0xfc) * x3;      a3 += (b32 & 0xfc) * x3;
              const uint8_t b23 = uint8_t(u21 >> 8), b24 = uint8_t(u22), b25 = uint8_t(u22 >> 8);
              const uint8_t b33 = uint8_t(u31 >> 8), b34 = uint8_t(u32), b35 = uint8_t(u32 >> 8);
              a2 += (b23 & 0x3f) * x4;      a3 += (b33 & 0x3f) * x4;
              a2 += (b23 & 0xc0) * x5;      a3 += (b33 & 0xc0) * x5;
              a2 += (b24 & 0x0f) * x5h;     a3 += (b34 & 0x0f) * x5h;
              a2 += (b24 & 0xf0) * x6;      a3 += (b34 & 0xf0) * x6;
              a2 += (b25 & 0x03) * x6h;     a3 += (b35 & 0x03) * x6h;
              a2 += (b25 & 0xfc) * x7;      a3 += (b35 & 0xfc) * x7;
              res2 += float(sc2[0]) * a2 + xsum * float(bi2[0]);
              res3 += float(sc3[0]) * a3 + xsum * float(bi3[0]);
            }
            w0 += 192; w1 += 192; w2 += 192; w3 += 192;
            sc0 += block_size / GS; sc1 += block_size / GS; sc2 += block_size / GS; sc3 += block_size / GS;
            bi0 += block_size / GS; bi1 += block_size / GS; bi2 += block_size / GS; bi3 += block_size / GS;
            xp += block_size;
          }
          result[0] = res0;
          result[1] = res1;
          result[2] = res2;
          result[3] = res3;
        }

        // T >= 2 fast 6-bit path: R = 4 vocab rows per simdgroup (unrolled r
        // for zero stack spills), 16-bit packed weight loads, threadgroup
        // float4-cached pre-scaled activations, hoisted sum_t, exact MLX
        // split-byte qdot (0 bit diffs vs MLX across rows = 1..4).
        template <int GS, int T>
        inline void q4nh_rows_6bit_fast_tg_mlx_r4(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int V, const device q4n_act* x,
            uint tid, uint tgSize, uint lane,
            threadgroup float* xTile, threadgroup float* sumTile,
            thread float* result) {
          constexpr int block_size = 256;
          constexpr int scale_step = GS / 8;
          const int stride_w = K * 3 / 4;
          const int stride_g = K / GS;
          const int safeRow0 = min(row0, max(0, V - 4));
          const device uint8_t* ws = w + long(safeRow0) * stride_w + int(lane) * 6;
          const device bfloat* sc = scales + long(safeRow0) * stride_g + int(lane) / scale_step;
          const device bfloat* bi = biases + long(safeRow0) * stride_g + int(lane) / scale_step;
          const bool active = (row0 < V);
          threadgroup float4* xTile4 = (threadgroup float4*)xTile;

          for (int k = 0; k < K; k += block_size) {
            for (int idx = int(tid); idx < T * 32; idx += int(tgSize)) {
              const int t = idx >> 5;
              const int l = idx & 31;
              const device vec<q4n_act, 4>* xp = (const device vec<q4n_act, 4>*)(x + long(t) * K + k + l * 8);
              const vec<q4n_act, 4> v0 = xp[0];
              const vec<q4n_act, 4> v1 = xp[1];
              xTile4[t * 64 + l * 2] = float4(
                  float(v0[0]), float(v0[1]) * (1.0f / 64.0f),
                  float(v0[2]) * (1.0f / 16.0f), float(v0[3]) * (1.0f / 4.0f));
              xTile4[t * 64 + l * 2 + 1] = float4(
                  float(v1[0]), float(v1[1]) * (1.0f / 64.0f),
                  float(v1[2]) * (1.0f / 16.0f), float(v1[3]) * (1.0f / 4.0f));
              const q4n_act s0 = ((v0[0] + v0[1]) + v0[2]) + v0[3];
              const q4n_act s1 = ((v1[0] + v1[1]) + v1[2]) + v1[3];
              sumTile[t * 32 + l] = float(s0) + float(s1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active) {
              float sum_t[T];
              Q4NH_UNROLL for (int t = 0; t < T; ++t) sum_t[t] = sumTile[t * 32 + lane];
              const int xOff4 = int(lane) * 2;
              Q4NH_UNROLL for (int r = 0; r < 4; ++r) {
                const device uint16_t* w16 = (const device uint16_t*)(ws + r * stride_w);
                const uint16_t u0 = w16[0];
                const uint16_t u1 = w16[1];
                const uint16_t u2 = w16[2];
                const float s = float(sc[r * stride_g]);
                const float b = float(bi[r * stride_g]);
                const uint8_t b0 = uint8_t(u0);
                const uint8_t b1 = uint8_t(u0 >> 8);
                const uint8_t b2 = uint8_t(u1);
                const uint8_t b3 = uint8_t(u1 >> 8);
                const uint8_t b4 = uint8_t(u2);
                const uint8_t b5 = uint8_t(u2 >> 8);
                const float p0_0  = float(b0 & 0x3f);
                const float p0_1a = float(b0 & 0xc0);
                const float p0_1b = float(b1 & 0x0f);
                const float p0_2a = float(b1 & 0xf0);
                const float p0_2b = float(b2 & 0x03);
                const float p0_3  = float(b2 & 0xfc);
                const float p1_0  = float(b3 & 0x3f);
                const float p1_1a = float(b3 & 0xc0);
                const float p1_1b = float(b4 & 0x0f);
                const float p1_2a = float(b4 & 0xf0);
                const float p1_2b = float(b5 & 0x03);
                const float p1_3  = float(b5 & 0xfc);
                Q4NH_UNROLL for (int t = 0; t < T; ++t) {
                  const float4 xa = xTile4[t * 64 + xOff4];
                  const float4 xb = xTile4[t * 64 + xOff4 + 1];
                  float a = p0_0 * xa[0];
                  a += p0_1a * xa[1];
                  a += p0_1b * (xa[1] * 256.0f);
                  a += p0_2a * xa[2];
                  a += p0_2b * (xa[2] * 256.0f);
                  a += p0_3  * xa[3];
                  a += p1_0  * xb[0];
                  a += p1_1a * xb[1];
                  a += p1_1b * (xb[1] * 256.0f);
                  a += p1_2a * xb[2];
                  a += p1_2b * (xb[2] * 256.0f);
                  a += p1_3  * xb[3];
                  result[t * 4 + r] += s * a + sum_t[t] * b;
                }
              }
              ws += 192;
              sc += block_size / GS;
              bi += block_size / GS;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }

        // 3. Pinned lm_head matvec + fused threadgroup argmax and finite check.
        template <int T, int MAX_G>
        inline void q4nh_lm_head_t(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device q4n_act* logits, device float* partialVal,
            device int* partialIdx, constant Q4NHParams& p,
            uint tg, uint tid, uint tgSize, uint sg, uint lane,
            threadgroup float tgVal[8][8], threadgroup int tgIdx[8][8],
            threadgroup float* xTile, threadgroup float* sumTile) {
          const int nsg = int(tgSize) / 32;
          const int V = p.V;
          const int row0 = (int(tg) * nsg + int(sg)) * 4;
          float res[T * 4];
          Q4NH_UNROLL for (int i = 0; i < T * 4; ++i) res[i] = 0.0f;
          if (FC_FAST && FC_BITS == 6 && FC_GS == 64 && MAX_G >= 2) {
            if (T == 1) {
              if (row0 < V) q4nh_rows_6bit_fast_r1_mlx<64, false>(w, sc, bi, p.D, row0, V, x, lane, res);
            } else {
              q4nh_rows_6bit_fast_tg_mlx_r4<64, T>(w, sc, bi, p.D, row0, V, x, tid, tgSize, lane, xTile, sumTile, res);
            }
          } else if (row0 < V) {
            long xoff[T];
            Q4NH_UNROLL for (int t = 0; t < T; ++t) xoff[t] = long(t) * p.D;
            q4nh_rows_any_t<T, MAX_G>(w, sc, bi, p.D, row0, V, x, xoff, lane, res);
          }
          if (row0 < V) {
            Q4NH_UNROLL for (int t = 0; t < T; ++t) {
              float sgVal = -INFINITY;
              int sgIdx = INT_MAX;
              bool sgBad = false;
              Q4NH_UNROLL for (int r = 0; r < 4; ++r) {
                float v = simd_sum(res[t * 4 + r]);
                const int row = row0 + r;
                if (lane == 0 && row < V) {
                  q4n_act qv = q4n_act(v);
                  if (FC_WRITE_LOGITS) {
                    logits[long(t) * V + row] = qv;
                  }
                  if (q4nh_is_non_finite(qv)) {
                    sgBad = true;
                  } else {
                    float fv = float(qv);
                    if (q4nh_better(fv, row, sgVal, sgIdx)) {
                      sgVal = fv;
                      sgIdx = row;
                    }
                  }
                }
              }
              if (lane == 0) {
                tgVal[t][sg] = sgVal;
                tgIdx[t][sg] = sgBad ? -1 : sgIdx;
              }
            }
          } else if (lane == 0) {
            Q4NH_UNROLL for (int t = 0; t < T; ++t) {
              tgVal[t][sg] = -INFINITY;
              tgIdx[t][sg] = INT_MAX;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (int(tid) < T) {
            const int t = int(tid);
            float bestVal = -INFINITY;
            int bestIdx = INT_MAX;
            bool anyBad = false;
            for (int s = 0; s < nsg; ++s) {
              const int idx = tgIdx[t][s];
              if (idx < 0) {
                anyBad = true;
              } else if (idx < V && q4nh_better(tgVal[t][s], idx, bestVal, bestIdx)) {
                bestVal = tgVal[t][s];
                bestIdx = idx;
              }
            }
            const long outOff = long(t) * p.numTGs + int(tg);
            partialVal[outOff] = bestVal;
            partialIdx[outOff] = anyBad ? -1 : bestIdx;
          }
        }

        template <int T>
        inline void q4nh_lm_head_dispatch_g(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device q4n_act* logits, device float* partialVal,
            device int* partialIdx, constant Q4NHParams& p,
            uint tg, uint tid, uint tgSize, uint sg, uint lane,
            threadgroup float tgVal[8][8], threadgroup int tgIdx[8][8],
            threadgroup float* xTile, threadgroup float* sumTile) {
          if (FC_MAX_G == 1) {
            q4nh_lm_head_t<T, 1>(x, w, sc, bi, logits, partialVal, partialIdx, p, tg, tid, tgSize, sg, lane, tgVal, tgIdx, xTile, sumTile);
          } else if (FC_MAX_G == 2) {
            q4nh_lm_head_t<T, 2>(x, w, sc, bi, logits, partialVal, partialIdx, p, tg, tid, tgSize, sg, lane, tgVal, tgIdx, xTile, sumTile);
          } else {
            q4nh_lm_head_t<T, 4>(x, w, sc, bi, logits, partialVal, partialIdx, p, tg, tid, tgSize, sg, lane, tgVal, tgIdx, xTile, sumTile);
          }
        }

        kernel void q4nh_lm_head(
            device const q4n_act* x [[buffer(0)]],
            device const uint8_t* w [[buffer(1)]],
            device const bfloat* sc [[buffer(2)]],
            device const bfloat* bi [[buffer(3)]],
            device q4n_act* logits [[buffer(4)]],
            device float* partialVal [[buffer(5)]],
            device int* partialIdx [[buffer(6)]],
            constant Q4NHParams& p [[buffer(7)]],
            threadgroup float* tgScratch [[threadgroup(0)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint tgSize [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float tgVal[8][8];
          threadgroup int tgIdx[8][8];
          threadgroup float* xTile = tgScratch;
          threadgroup float* sumTile = tgScratch + FC_ROWS * 256;
          switch (FC_ROWS) {
            case 1: q4nh_lm_head_dispatch_g<1>(x, w, sc, bi, logits, partialVal, partialIdx, p, tg, tid, tgSize, sg, lane, tgVal, tgIdx, xTile, sumTile); break;
            case 2: q4nh_lm_head_dispatch_g<2>(x, w, sc, bi, logits, partialVal, partialIdx, p, tg, tid, tgSize, sg, lane, tgVal, tgIdx, xTile, sumTile); break;
            case 3: q4nh_lm_head_dispatch_g<3>(x, w, sc, bi, logits, partialVal, partialIdx, p, tg, tid, tgSize, sg, lane, tgVal, tgIdx, xTile, sumTile); break;
            case 4: q4nh_lm_head_dispatch_g<4>(x, w, sc, bi, logits, partialVal, partialIdx, p, tg, tid, tgSize, sg, lane, tgVal, tgIdx, xTile, sumTile); break;
            case 5: q4nh_lm_head_dispatch_g<5>(x, w, sc, bi, logits, partialVal, partialIdx, p, tg, tid, tgSize, sg, lane, tgVal, tgIdx, xTile, sumTile); break;
            case 6: q4nh_lm_head_dispatch_g<6>(x, w, sc, bi, logits, partialVal, partialIdx, p, tg, tid, tgSize, sg, lane, tgVal, tgIdx, xTile, sumTile); break;
            case 7: q4nh_lm_head_dispatch_g<7>(x, w, sc, bi, logits, partialVal, partialIdx, p, tg, tid, tgSize, sg, lane, tgVal, tgIdx, xTile, sumTile); break;
            default: q4nh_lm_head_dispatch_g<8>(x, w, sc, bi, logits, partialVal, partialIdx, p, tg, tid, tgSize, sg, lane, tgVal, tgIdx, xTile, sumTile); break;
          }
        }

        // 4. Final argmax + finite reduction over threadgroup partials: 1 TG per row.
        kernel void q4nh_argmax_final(
            device const float* partialVal [[buffer(0)]],
            device const int* partialIdx [[buffer(1)]],
            device int* outTokenID [[buffer(2)]],
            device int* outNonFinite [[buffer(3)]],
            constant Q4NHParams& p [[buffer(4)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint tgSize [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float tgVal[32];
          threadgroup int tgIdx[32];
          threadgroup int tgBad[32];
          const int t = int(tg);
          const int count = p.numTGs;
          const int V = p.V;
          const long base = long(t) * count;
          float bestVal = -INFINITY;
          int bestIdx = INT_MAX;
          int bad = 0;
          for (int i = int(tid); i < count; i += int(tgSize)) {
            const int idx = partialIdx[base + i];
            const float val = partialVal[base + i];
            if (idx < 0) {
              bad = 1;
            } else if (idx < V && q4nh_better(val, idx, bestVal, bestIdx)) {
              bestVal = val;
              bestIdx = idx;
            }
          }
          for (ushort offset = 16; offset > 0; offset >>= 1) {
            const float oVal = simd_shuffle_xor(bestVal, offset);
            const int oIdx = simd_shuffle_xor(bestIdx, offset);
            const int oBad = simd_shuffle_xor(bad, offset);
            bad |= oBad;
            if (oIdx < V && q4nh_better(oVal, oIdx, bestVal, bestIdx)) {
              bestVal = oVal;
              bestIdx = oIdx;
            }
          }
          if (lane == 0) {
            tgVal[sg] = bestVal;
            tgIdx[sg] = bestIdx;
            tgBad[sg] = bad;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (tid == 0) {
            const int nsg = int(tgSize) / 32;
            float fVal = -INFINITY;
            int fIdx = INT_MAX;
            int fBad = 0;
            for (int s = 0; s < nsg; ++s) {
              fBad |= tgBad[s];
              const int idx = tgIdx[s];
              if (idx < V && q4nh_better(tgVal[s], idx, fVal, fIdx)) {
                fVal = tgVal[s];
                fIdx = idx;
              }
            }
            outTokenID[t] = fIdx;
            outNonFinite[t] = fBad;
          }
        }

        // 5. Single-row pinned lm_head + fused per-TG top-1/top-2 and finite partials
        //    without allocating or writing a logits buffer (used by MTP drafting).
        //    When FC_INDEXED is true, computes only the `p.activeV` rows listed in
        //    `tokenIDs` (sorted ascending uint32_t) directly from the existing
        //    full `lm_head` weights with zero weight copies.
        template <int MAX_G, bool INDEXED>
        inline void q4nh_lm_head_margin_impl(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device float* partialVal, device int* partialIdx,
            device float* partialTop2Val, constant Q4NHParams& p,
            device const uint* tokenIDs,
            uint tg, uint tid, uint tgSize, uint sg, uint lane,
            threadgroup float tgVal[8], threadgroup int tgIdx[8], threadgroup float tgTop2[8]) {
          const int nsg = int(tgSize) / 32;
          const int V = p.V;
          const int activeV = INDEXED ? p.activeV : V;
          const int row0 = (int(tg) * nsg + int(sg)) * 4;
          float res[4];
          Q4NH_UNROLL for (int i = 0; i < 4; ++i) res[i] = 0.0f;
          if (row0 < activeV) {
            if (FC_FAST && FC_BITS == 6 && FC_GS == 64 && MAX_G >= 2) {
              q4nh_rows_6bit_fast_r1_mlx<64, INDEXED>(w, sc, bi, p.D, row0, activeV, x, lane, res, tokenIDs);
            } else {
              long xoff[1] = {0};
              q4nh_rows_any_t<1, MAX_G, INDEXED>(w, sc, bi, p.D, row0, activeV, x, xoff, lane, res, tokenIDs);
            }
            float sgTop1Val = -INFINITY;
            int sgTop1Idx = INT_MAX;
            float sgTop2Val = -INFINITY;
            bool sgBad = false;
            Q4NH_UNROLL for (int r = 0; r < 4; ++r) {
              float v = simd_sum(res[r]);
              const int slot = row0 + r;
              if (lane == 0 && slot < activeV) {
                const int tokenID = INDEXED ? int(tokenIDs[slot]) : slot;
                q4n_act qv = q4n_act(v);
                if (q4nh_is_non_finite(qv)) {
                  sgBad = true;
                } else {
                  q4nh_insert_top2(float(qv), tokenID, sgTop1Val, sgTop1Idx, sgTop2Val);
                }
              }
            }
            if (lane == 0) {
              tgVal[sg] = sgTop1Val;
              tgIdx[sg] = sgBad ? -1 : sgTop1Idx;
              tgTop2[sg] = sgTop2Val;
            }
          } else if (lane == 0) {
            tgVal[sg] = -INFINITY;
            tgIdx[sg] = INT_MAX;
            tgTop2[sg] = -INFINITY;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (tid == 0) {
            float best1Val = -INFINITY;
            int best1Idx = INT_MAX;
            float best2Val = -INFINITY;
            bool anyBad = false;
            for (int s = 0; s < nsg; ++s) {
              const int idx = tgIdx[s];
              if (idx < 0) {
                anyBad = true;
              } else if (idx < V) {
                q4nh_merge_top2(tgVal[s], idx, tgTop2[s], best1Val, best1Idx, best2Val);
              }
            }
            partialVal[tg] = best1Val;
            partialIdx[tg] = anyBad ? -1 : best1Idx;
            partialTop2Val[tg] = best2Val;
          }
        }

        template <int MAX_G>
        inline void q4nh_lm_head_margin_dispatch_idx(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device float* partialVal, device int* partialIdx,
            device float* partialTop2Val, constant Q4NHParams& p,
            device const uint* tokenIDs,
            uint tg, uint tid, uint tgSize, uint sg, uint lane,
            threadgroup float tgVal[8], threadgroup int tgIdx[8], threadgroup float tgTop2[8]) {
          if (FC_INDEXED) {
            q4nh_lm_head_margin_impl<MAX_G, true>(x, w, sc, bi, partialVal, partialIdx, partialTop2Val, p, tokenIDs, tg, tid, tgSize, sg, lane, tgVal, tgIdx, tgTop2);
          } else {
            q4nh_lm_head_margin_impl<MAX_G, false>(x, w, sc, bi, partialVal, partialIdx, partialTop2Val, p, tokenIDs, tg, tid, tgSize, sg, lane, tgVal, tgIdx, tgTop2);
          }
        }

        kernel void q4nh_lm_head_margin(
            device const q4n_act* x [[buffer(0)]],
            device const uint8_t* w [[buffer(1)]],
            device const bfloat* sc [[buffer(2)]],
            device const bfloat* bi [[buffer(3)]],
            device float* partialVal [[buffer(4)]],
            device int* partialIdx [[buffer(5)]],
            device float* partialTop2Val [[buffer(6)]],
            constant Q4NHParams& p [[buffer(7)]],
            device const uint* tokenIDs [[buffer(8)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint tgSize [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float tgVal[8];
          threadgroup int tgIdx[8];
          threadgroup float tgTop2[8];
          if (FC_MAX_G == 1) {
            q4nh_lm_head_margin_dispatch_idx<1>(x, w, sc, bi, partialVal, partialIdx, partialTop2Val, p, tokenIDs, tg, tid, tgSize, sg, lane, tgVal, tgIdx, tgTop2);
          } else if (FC_MAX_G == 2) {
            q4nh_lm_head_margin_dispatch_idx<2>(x, w, sc, bi, partialVal, partialIdx, partialTop2Val, p, tokenIDs, tg, tid, tgSize, sg, lane, tgVal, tgIdx, tgTop2);
          } else {
            q4nh_lm_head_margin_dispatch_idx<4>(x, w, sc, bi, partialVal, partialIdx, partialTop2Val, p, tokenIDs, tg, tid, tgSize, sg, lane, tgVal, tgIdx, tgTop2);
          }
        }

        // 6. Final top-1 + top-2 margin + finite reduction over threadgroup partials (1 TG).
        kernel void q4nh_argmax_margin_final(
            device const float* partialVal [[buffer(0)]],
            device const int* partialIdx [[buffer(1)]],
            device const float* partialTop2Val [[buffer(2)]],
            device int* outTokenID [[buffer(3)]],
            device float* outMargin [[buffer(4)]],
            device int* outNonFinite [[buffer(5)]],
            constant Q4NHParams& p [[buffer(6)]],
            uint tid [[thread_index_in_threadgroup]],
            uint tgSize [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float tgVal[32];
          threadgroup int tgIdx[32];
          threadgroup float tgTop2[32];
          threadgroup int tgBad[32];
          const int count = p.numTGs;
          const int V = p.V;
          float top1Val = -INFINITY;
          int top1Idx = INT_MAX;
          float top2Val = -INFINITY;
          int bad = 0;
          for (int i = int(tid); i < count; i += int(tgSize)) {
            const int idx = partialIdx[i];
            if (idx < 0) {
              bad = 1;
            } else if (idx < V) {
              q4nh_merge_top2(partialVal[i], idx, partialTop2Val[i], top1Val, top1Idx, top2Val);
            }
          }
          for (ushort offset = 16; offset > 0; offset >>= 1) {
            const float o1 = simd_shuffle_xor(top1Val, offset);
            const int oIdx = simd_shuffle_xor(top1Idx, offset);
            const float o2 = simd_shuffle_xor(top2Val, offset);
            const int oBad = simd_shuffle_xor(bad, offset);
            bad |= oBad;
            if (oIdx >= 0 && oIdx < V) {
              q4nh_merge_top2(o1, oIdx, o2, top1Val, top1Idx, top2Val);
            }
          }
          if (lane == 0) {
            tgVal[sg] = top1Val;
            tgIdx[sg] = top1Idx;
            tgTop2[sg] = top2Val;
            tgBad[sg] = bad;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (tid == 0) {
            const int nsg = int(tgSize) / 32;
            float f1 = -INFINITY;
            int fIdx = INT_MAX;
            float f2 = -INFINITY;
            int fBad = 0;
            for (int s = 0; s < nsg; ++s) {
              fBad |= tgBad[s];
              const int idx = tgIdx[s];
              if (idx >= 0 && idx < V) {
                q4nh_merge_top2(tgVal[s], idx, tgTop2[s], f1, fIdx, f2);
              }
            }
            outTokenID[0] = fIdx;
            outMargin[0] = f1 - f2;
            outNonFinite[0] = fBad;
          }
        }
        """
}

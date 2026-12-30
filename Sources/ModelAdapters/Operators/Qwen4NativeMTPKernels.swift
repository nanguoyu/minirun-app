import Foundation

/// Metal kernels for ``Qwen4NativeMTP``'s input fusion (`pre_fc_norm_embedding`,
/// `pre_fc_norm_hidden`, `fc_embedding`, and `fc_hidden` fused with the
/// broadcast embedding addition) for `1 ..< 5` rows on
/// ``Qwen4NativeLayer/Kernels``'s command queue.
///
/// | kernel | what it computes |
/// | --- | --- |
/// | `q4nm_norm_embed` | RMSNorm over `D` of each row's token embedding (`pre_fc_norm_embedding`) |
/// | `q4nm_norm_hidden` | single RMSNorm over all `S * D` elements of each row's streams (`pre_fc_norm_hidden`) |
/// | `q4nm_fc_embed` | affine 3/4/5/6/8-bit `fc_embedding` projection for `T` rows sharing weight loads |
/// | `q4nm_fc_hidden_add` | affine 3/4/5/6/8-bit `fc_hidden` over all `S` streams of each row plus broadcast `fc_embedding` output, writing directly into the MTP layer's input buffer |
///
/// The quantized load, dot and block-walk helpers follow MLX's
/// `mlx/backend/metal/kernels/quantized.h` (MIT licence, Copyright 2023 Apple
/// Inc.), matching `qmv_fast_impl` (when `N % 8 == 0 && K % 512 == 0`) and
/// `qmv_impl` (otherwise) for 3-, 4-, 5-, 6- and 8-bit affine weights.
enum Qwen4NativeMTPKernels {
    static let maximumRows = Qwen4NativeLayerRowsKernels.maximumRows

    static let source = """
        #include <metal_stdlib>
        using namespace metal;

        #if defined(Q4N_F32) && Q4N_F32
        typedef float q4n_act;
        #else
        typedef bfloat q4n_act;
        #endif

        #define Q4NM_UNROLL _Pragma("clang loop unroll(full)")

        struct Q4NMParams {
          int D;
          int S;
          int normMode;
          float eps;
        };

        constant int FC_BITS [[function_constant(0)]];
        constant int FC_GS [[function_constant(1)]];
        constant int FC_ROWS [[function_constant(2)]];
        constant bool FC_FAST [[function_constant(3)]];

        // ---- MLX (quantized.h), MIT licence, Copyright 2023 Apple Inc. ----

        template <int bits, int wsize = 32>
        inline constexpr short q4nm_pack_factor() {
          return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : wsize / bits);
        }

        template <int bits, int wsize = 32>
        inline constexpr short q4nm_bytes_per_pack() {
          constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
          return power_of_2_bits ? (wsize / 8) : (bits == 5 ? 5 : 3);
        }

        template <typename U, int values_per_thread, int bits>
        inline U q4nm_load_vector(const device q4n_act* x, thread U* x_thread) {
          static_assert(
              bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8,
              "q4nm: 3, 4, 5, 6 or 8 bits");
          U sum = 0;
          if (bits == 4) {
            Q4NM_UNROLL for (int i = 0; i < values_per_thread; i += 4) {
              sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
              x_thread[i] = x[i];
              x_thread[i + 1] = x[i + 1] / 16.0f;
              x_thread[i + 2] = x[i + 2] / 256.0f;
              x_thread[i + 3] = x[i + 3] / 4096.0f;
            }
          } else if (bits == 6) {
            Q4NM_UNROLL for (int i = 0; i < values_per_thread; i += 4) {
              sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
              x_thread[i] = x[i];
              x_thread[i + 1] = x[i + 1] / 64.0f;
              x_thread[i + 2] = x[i + 2] / 16.0f;
              x_thread[i + 3] = x[i + 3] / 4.0f;
            }
          } else if (bits == 3 || bits == 5 || bits == 8) {
            Q4NM_UNROLL for (int i = 0; i < values_per_thread; i++) {
              sum += x[i];
              x_thread[i] = x[i];
            }
          }
          return sum;
        }

        template <typename U, int values_per_thread, int bits>
        inline U q4nm_load_vector_safe(const device q4n_act* x, thread U* x_thread, int N) {
          static_assert(
              bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8,
              "q4nm: 3, 4, 5, 6 or 8 bits");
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
        inline void q4nm_qdot_rows(
            const device uint8_t* w, const thread U* x_thread, U scale, U bias,
            const thread U* sum, int r, thread float* result) {
          static_assert(
              bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8,
              "q4nm: 3, 4, 5, 6 or 8 bits");
          U accum[G];
          Q4NM_UNROLL for (int t = 0; t < G; ++t) accum[t] = 0;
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
              Q4NM_UNROLL for (int t = 0; t < G; ++t) {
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
              Q4NM_UNROLL for (int i = 0; i < (values_per_thread / 8); ++i) {
                const device uint8_t* wi = w + 3 * i;
                const uint32_t u = uint32_t(wi[0]) | (uint32_t(wi[1]) << 8) | (uint32_t(wi[2]) << 16);
                const U w0 = U(u & 7u), w1 = U((u >> 3) & 7u), w2 = U((u >> 6) & 7u), w3 = U((u >> 9) & 7u);
                const U w4 = U((u >> 12) & 7u), w5 = U((u >> 15) & 7u), w6 = U((u >> 18) & 7u), w7 = U((u >> 21) & 7u);
                Q4NM_UNROLL for (int t = 0; t < G; ++t) {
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
            Q4NM_UNROLL for (int i = 0; i < (values_per_thread / 4); ++i) {
              const uint16_t d = ws[i];
              const U w0 = U(d & 0x000f);
              const U w1 = U(d & 0x00f0);
              const U w2 = U(d & 0x0f00);
              const U w3 = U(d & 0xf000);
              Q4NM_UNROLL for (int t = 0; t < G; ++t) {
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
              Q4NM_UNROLL for (int t = 0; t < G; ++t) {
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
              Q4NM_UNROLL for (int i = 0; i < (values_per_thread / 8); ++i) {
                const device uint8_t* wi = w + 5 * i;
                const uint32_t lo = uint32_t(wi[0]) | (uint32_t(wi[1]) << 8)
                    | (uint32_t(wi[2]) << 16) | (uint32_t(wi[3]) << 24);
                const uint32_t hi = uint32_t(wi[4]);
                const U w0 = U(lo & 0x1fu), w1 = U((lo >> 5) & 0x1fu);
                const U w2 = U((lo >> 10) & 0x1fu), w3 = U((lo >> 15) & 0x1fu);
                const U w4 = U((lo >> 20) & 0x1fu), w5 = U((lo >> 25) & 0x1fu);
                const U w6 = U(((lo >> 30) | (hi << 2)) & 0x1fu), w7 = U((hi >> 3) & 0x1fu);
                Q4NM_UNROLL for (int t = 0; t < G; ++t) {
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
              Q4NM_UNROLL for (int t = 0; t < G; ++t) {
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
              Q4NM_UNROLL for (int i = 0; i < (values_per_thread / 4); ++i) {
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
                Q4NM_UNROLL for (int t = 0; t < G; ++t) {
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
            Q4NM_UNROLL for (int i = 0; i < values_per_thread; ++i) {
              const U wi = U(w[i]);
              Q4NM_UNROLL for (int t = 0; t < G; ++t) {
                accum[t] = metal::fma(x_thread[t * values_per_thread + i], wi, accum[t]);
              }
            }
          }
          Q4NM_UNROLL for (int t = 0; t < G; ++t) {
            result[t * 4 + r] += metal::fma(scale, accum[t], sum[t] * bias);
          }
        }

        template <typename U, int values_per_thread, int bits, int G>
        inline void q4nm_qdot_safe_rows(
            const device uint8_t* w, const thread U* x_thread, U scale, U bias,
            const thread U* sum, int r, int N, thread float* result) {
          static_assert(
              bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8,
              "q4nm: 3, 4, 5, 6 or 8 bits");
          U accum[G];
          Q4NM_UNROLL for (int t = 0; t < G; ++t) accum[t] = 0;
          if (bits == 3) {
            for (int i = 0; i < (N / 8); ++i) {
              const device uint8_t* wi = w + 3 * i;
              const uint32_t u = uint32_t(wi[0]) | (uint32_t(wi[1]) << 8) | (uint32_t(wi[2]) << 16);
              const U w0 = U(u & 7u), w1 = U((u >> 3) & 7u), w2 = U((u >> 6) & 7u), w3 = U((u >> 9) & 7u);
              const U w4 = U((u >> 12) & 7u), w5 = U((u >> 15) & 7u), w6 = U((u >> 18) & 7u), w7 = U((u >> 21) & 7u);
              Q4NM_UNROLL for (int t = 0; t < G; ++t) {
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
              Q4NM_UNROLL for (int t = 0; t < G; ++t) {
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
              Q4NM_UNROLL for (int t = 0; t < G; ++t) {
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
              Q4NM_UNROLL for (int t = 0; t < G; ++t) {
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
              Q4NM_UNROLL for (int t = 0; t < G; ++t) {
                accum[t] = metal::fma(x_thread[t * values_per_thread + i], wi, accum[t]);
              }
            }
          }
          Q4NM_UNROLL for (int t = 0; t < G; ++t) {
            result[t * 4 + r] += metal::fma(scale, accum[t], sum[t] * bias);
          }
        }

        template <int BITS, int GS, int G>
        inline void q4nm_rows_fast_pass(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, const device q4n_act* x, thread const long* xoff,
            uint lane, thread float* result) {
          typedef float U;
          constexpr int packs_per_thread = 2;
          constexpr int pack_factor = q4nm_pack_factor<BITS, 32>();
          constexpr int bytes_per_pack = q4nm_bytes_per_pack<BITS, 32>();
          constexpr int values_per_thread = pack_factor * packs_per_thread;
          constexpr int block_size = values_per_thread * 32;
          constexpr int scale_step_per_thread = GS / values_per_thread;
          const long in_vec_size_w = long(K) * bytes_per_pack / pack_factor;
          const long in_vec_size_g = long(K) / GS;
          long off_w[4];
          long off_g[4];
          Q4NM_UNROLL for (int r = 0; r < 4; ++r) {
            const int row = min(row0 + r, rows - 1);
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
            Q4NM_UNROLL for (int t = 0; t < G; ++t) {
              sum[t] = q4nm_load_vector<U, values_per_thread, BITS>(
                  x + xoff[t] + xs0 + k, x_thread + t * values_per_thread);
            }
            Q4NM_UNROLL for (int r = 0; r < 4; ++r) {
              U s = sc[off_g[r]];
              U b = bi[off_g[r]];
              q4nm_qdot_rows<U, values_per_thread, BITS, G, true>(
                  ws + off_w[r], x_thread, s, b, sum, r, result);
            }
            ws += block_size * bytes_per_pack / pack_factor;
            sc += block_size / GS;
            bi += block_size / GS;
          }
        }

        template <int BITS, int GS, int G>
        inline void q4nm_rows_safe_pass(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, const device q4n_act* x, thread const long* xoff,
            uint lane, thread float* result) {
          typedef float U;
          constexpr int packs_per_thread = 1;
          constexpr int pack_factor = q4nm_pack_factor<BITS, 32>();
          constexpr int bytes_per_pack = q4nm_bytes_per_pack<BITS, 32>();
          constexpr int values_per_thread = pack_factor * packs_per_thread;
          constexpr int block_size = values_per_thread * 32;
          constexpr int scale_step_per_thread = GS / values_per_thread;
          const long in_vec_size_w = long(K) * bytes_per_pack / pack_factor;
          const long in_vec_size_g = long(K) / GS;
          long off_w[4];
          long off_g[4];
          Q4NM_UNROLL for (int r = 0; r < 4; ++r) {
            const int row = min(row0 + r, rows - 1);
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
            Q4NM_UNROLL for (int t = 0; t < G; ++t) {
              sum[t] = q4nm_load_vector<U, values_per_thread, BITS>(
                  x + xoff[t] + xs0 + k, x_thread + t * values_per_thread);
            }
            Q4NM_UNROLL for (int r = 0; r < 4; ++r) {
              U s = sc[off_g[r]];
              U b = bi[off_g[r]];
              q4nm_qdot_rows<U, values_per_thread, BITS, G, false>(
                  ws + off_w[r], x_thread, s, b, sum, r, result);
            }
            ws += block_size * bytes_per_pack / pack_factor;
            sc += block_size / GS;
            bi += block_size / GS;
          }
          const int remaining = clamp(K - k - int(lane) * values_per_thread, 0, values_per_thread);
          if (remaining > 0) {
            Q4NM_UNROLL for (int t = 0; t < G; ++t) {
              sum[t] = q4nm_load_vector_safe<U, values_per_thread, BITS>(
                  x + xoff[t] + xs0 + k, x_thread + t * values_per_thread, remaining);
            }
            Q4NM_UNROLL for (int r = 0; r < 4; ++r) {
              U s = sc[off_g[r]];
              U b = bi[off_g[r]];
              q4nm_qdot_safe_rows<U, values_per_thread, BITS, G>(
                  ws + off_w[r], x_thread, s, b, sum, r, remaining, result);
            }
          }
        }

        // ---- end of the MLX-derived part ----

        template <int BITS, int GS, int REM, bool FAST>
        struct Q4NMRowsTail {
          static inline void run(
              const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
              int K, int row0, int rows, const device q4n_act* x, thread const long* xoff,
              uint lane, thread float* result) {
            if (FAST) {
              q4nm_rows_fast_pass<BITS, GS, REM>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
            } else {
              q4nm_rows_safe_pass<BITS, GS, REM>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
            }
          }
        };

        template <int BITS, int GS, bool FAST>
        struct Q4NMRowsTail<BITS, GS, 0, FAST> {
          static inline void run(
              const device uint8_t*, const device bfloat*, const device bfloat*,
              int, int, int, const device q4n_act*, thread const long*, uint, thread float*) {}
        };

        template <int BITS, int GS, int T, int MAX_G, bool FAST>
        inline void q4nm_rows_t(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, const device q4n_act* x, thread const long* xoff,
            uint lane, thread float* result) {
          constexpr int limit = ((BITS == 3 || BITS == 4 || BITS == 5) && FAST) ? (MAX_G < 2 ? MAX_G : 2) : MAX_G;
          constexpr int G = (T <= limit) ? T : limit;
          constexpr int full = (T / G) * G;
          constexpr int rem = T - full;
          Q4NM_UNROLL for (int t0 = 0; t0 < full; t0 += G) {
            if (FAST) {
              q4nm_rows_fast_pass<BITS, GS, G>(w, scales, biases, K, row0, rows, x, xoff + t0, lane, result + t0 * 4);
            } else {
              q4nm_rows_safe_pass<BITS, GS, G>(w, scales, biases, K, row0, rows, x, xoff + t0, lane, result + t0 * 4);
            }
          }
          Q4NMRowsTail<BITS, GS, rem, FAST>::run(
              w, scales, biases, K, row0, rows, x, xoff + full, lane, result + full * 4);
        }

        template <int T, int MAX_G, bool FAST>
        inline void q4nm_rows_any_fast_t(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, const device q4n_act* x, thread const long* xoff,
            uint lane, thread float* result) {
          if (FC_BITS == 8 && FC_GS == 64) {
            q4nm_rows_t<8, 64, T, MAX_G, FAST>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
          } else if (FC_BITS == 8 && FC_GS == 128) {
            q4nm_rows_t<8, 128, T, MAX_G, FAST>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
          } else if (FC_BITS == 8 && FC_GS == 32) {
            q4nm_rows_t<8, 32, T, MAX_G, FAST>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
          } else if (FC_BITS == 6 && FC_GS == 64) {
            q4nm_rows_t<6, 64, T, MAX_G, FAST>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
          } else if (FC_BITS == 6 && FC_GS == 128) {
            q4nm_rows_t<6, 128, T, MAX_G, FAST>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
          } else if (FC_BITS == 6 && FC_GS == 32) {
            q4nm_rows_t<6, 32, T, MAX_G, FAST>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
          } else if (FC_BITS == 4 && FC_GS == 64) {
            q4nm_rows_t<4, 64, T, MAX_G, FAST>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
          } else if (FC_BITS == 4 && FC_GS == 128) {
            q4nm_rows_t<4, 128, T, MAX_G, FAST>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
          } else if (FC_BITS == 4 && FC_GS == 32) {
            q4nm_rows_t<4, 32, T, MAX_G, FAST>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
          } else if (FC_BITS == 5 && FC_GS == 64) {
            q4nm_rows_t<5, 64, T, MAX_G, FAST>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
          } else if (FC_BITS == 5 && FC_GS == 128) {
            q4nm_rows_t<5, 128, T, MAX_G, FAST>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
          } else if (FC_BITS == 5 && FC_GS == 32) {
            q4nm_rows_t<5, 32, T, MAX_G, FAST>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
          } else if (FC_BITS == 3 && FC_GS == 64) {
            q4nm_rows_t<3, 64, T, MAX_G, FAST>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
          } else if (FC_BITS == 3 && FC_GS == 128) {
            q4nm_rows_t<3, 128, T, MAX_G, FAST>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
          } else if (FC_BITS == 3 && FC_GS == 32) {
            q4nm_rows_t<3, 32, T, MAX_G, FAST>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
          }
        }

        template <int T, int MAX_G>
        inline void q4nm_rows_any_t(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, const device q4n_act* x, thread const long* xoff,
            uint lane, thread float* result) {
          if (FC_FAST) {
            q4nm_rows_any_fast_t<T, MAX_G, true>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
          } else {
            q4nm_rows_any_fast_t<T, MAX_G, false>(w, scales, biases, K, row0, rows, x, xoff, lane, result);
          }
        }

        // Shared single-group RMSNorm matching Qwen4MetalKernels.groupedRMSNorm.
        inline void q4nm_rms_norm_row(
            device const q4n_act* x,
            device const bfloat* normW,
            device q4n_act* out,
            int width, int row, int normMode, float eps,
            uint tid, uint tgSize, uint sg, uint lane,
            threadgroup float tgSum[32]) {
          const long base = long(row) * width;
          const int nsg = int(tgSize) / 32;
          float localSq = 0.0f;
          for (int i = int(tid); i < width; i += int(tgSize)) {
            float v = float(x[base + i]);
            localSq = metal::fma(v, v, localSq);
          }
          float sumSq = simd_sum(localSq);
          if (nsg > 1) {
            if (lane == 0) tgSum[sg] = sumSq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sumSq = 0.0f;
            for (int g = 0; g < nsg; ++g) sumSq += tgSum[g];
          }
          const float invRms = metal::rsqrt(sumSq / float(width) + eps);
          for (int i = int(tid); i < width; i += int(tgSize)) {
            float v = float(x[base + i]);
            float wf = float(normW[i]);
            if (normMode == 0) {
              out[base + i] = q4n_act(v * invRms * (wf + 1.0f));
            } else {
              q4n_act nt = q4n_act(v * invRms);
              q4n_act wt = q4n_act(wf);
              out[base + i] = q4n_act(float(nt) * float(wt));
            }
          }
        }

        // 0. pre_fc_norm_embedding: groupSize = D. Grid (1, n).
        kernel void q4nm_norm_embed(
            device const q4n_act* x [[buffer(0)]],
            device const bfloat* normW [[buffer(1)]],
            device q4n_act* out [[buffer(2)]],
            constant Q4NMParams& p [[buffer(3)]],
            uint2 tgp [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint2 tgDims [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float tgSum[32];
          q4nm_rms_norm_row(
              x, normW, out, p.D, int(tgp.y), p.normMode, p.eps,
              tid, tgDims.x, sg, lane, tgSum);
        }

        // 1. pre_fc_norm_hidden: ONE single RMSNorm across all S * D elements. Grid (1, n).
        kernel void q4nm_norm_hidden(
            device const q4n_act* x [[buffer(0)]],
            device const bfloat* normW [[buffer(1)]],
            device q4n_act* out [[buffer(2)]],
            constant Q4NMParams& p [[buffer(3)]],
            uint2 tgp [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint2 tgDims [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float tgSum[32];
          q4nm_rms_norm_row(
              x, normW, out, p.S * p.D, int(tgp.y), p.normMode, p.eps,
              tid, tgDims.x, sg, lane, tgSum);
        }

        // 2. fc_embedding: [T, D] -> [T, D]. Grid (ceil(D / 8), 1), TG (64).
        template <int T>
        inline void q4nm_fc_embed_t(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device q4n_act* out, constant Q4NMParams& p,
            uint tg, uint tgSize, uint sg, uint lane) {
          const int nsg = int(tgSize) / 32;
          const int row0 = (int(tg) * nsg + int(sg)) * 4;
          if (row0 >= p.D) return;
          long xoff[T];
          float res[T * 4];
          Q4NM_UNROLL for (int t = 0; t < T; ++t) xoff[t] = long(t) * p.D;
          Q4NM_UNROLL for (int i = 0; i < T * 4; ++i) res[i] = 0.0f;
          q4nm_rows_any_t<T, 4>(w, sc, bi, p.D, row0, p.D, x, xoff, lane, res);
          Q4NM_UNROLL for (int r = 0; r < 4; ++r) {
            const int row = row0 + r;
            Q4NM_UNROLL for (int t = 0; t < T; ++t) {
              float v = simd_sum(res[t * 4 + r]);
              if (lane == 0 && row < p.D) {
                out[long(t) * p.D + row] = q4n_act(v);
              }
            }
          }
        }

        kernel void q4nm_fc_embed(
            device const q4n_act* x [[buffer(0)]],
            device const uint8_t* w [[buffer(1)]],
            device const bfloat* sc [[buffer(2)]],
            device const bfloat* bi [[buffer(3)]],
            device q4n_act* out [[buffer(4)]],
            constant Q4NMParams& p [[buffer(5)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tgSize [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          switch (FC_ROWS) {
            case 1: q4nm_fc_embed_t<1>(x, w, sc, bi, out, p, tg, tgSize, sg, lane); break;
            case 2: q4nm_fc_embed_t<2>(x, w, sc, bi, out, p, tg, tgSize, sg, lane); break;
            case 3: q4nm_fc_embed_t<3>(x, w, sc, bi, out, p, tg, tgSize, sg, lane); break;
            case 4: q4nm_fc_embed_t<4>(x, w, sc, bi, out, p, tg, tgSize, sg, lane); break;
            case 5: q4nm_fc_embed_t<5>(x, w, sc, bi, out, p, tg, tgSize, sg, lane); break;
            case 6: q4nm_fc_embed_t<6>(x, w, sc, bi, out, p, tg, tgSize, sg, lane); break;
            case 7: q4nm_fc_embed_t<7>(x, w, sc, bi, out, p, tg, tgSize, sg, lane); break;
            default: q4nm_fc_embed_t<8>(x, w, sc, bi, out, p, tg, tgSize, sg, lane); break;
          }
        }

        // 3. fc_hidden + broadcast projEmbed add:
        //    normedHidden [n, S, D] * fcHidden^T + projEmbed [n, 1, D] -> hiddenOut [n, S * D].
        //    Grid (ceil(D / 8), n), TG (64).
        kernel void q4nm_fc_hidden_add(
            device const q4n_act* normedHidden [[buffer(0)]],
            device const q4n_act* projEmbed [[buffer(1)]],
            device const uint8_t* w [[buffer(2)]],
            device const bfloat* sc [[buffer(3)]],
            device const bfloat* bi [[buffer(4)]],
            device q4n_act* hiddenOut [[buffer(5)]],
            constant Q4NMParams& p [[buffer(6)]],
            uint2 tgp [[threadgroup_position_in_grid]],
            uint2 tgDims [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int nsg = int(tgDims.x) / 32;
          const int row0 = (int(tgp.x) * nsg + int(sg)) * 4;
          if (row0 >= p.D) return;
          const int t = int(tgp.y);
          const long tokenBase = long(t) * p.S * p.D;
          const long embedBase = long(t) * p.D;
          for (int s0 = 0; s0 < p.S; s0 += 4) {
            if (s0 + 4 <= p.S) {
              long xoff[4];
              float res[16];
              Q4NM_UNROLL for (int g = 0; g < 4; ++g) xoff[g] = tokenBase + long(s0 + g) * p.D;
              Q4NM_UNROLL for (int i = 0; i < 16; ++i) res[i] = 0.0f;
              q4nm_rows_any_t<4, 4>(w, sc, bi, p.D, row0, p.D, normedHidden, xoff, lane, res);
              Q4NM_UNROLL for (int r = 0; r < 4; ++r) {
                const int row = row0 + r;
                const q4n_act emb = (lane == 0 && row < p.D) ? projEmbed[embedBase + row] : q4n_act(0.0f);
                Q4NM_UNROLL for (int g = 0; g < 4; ++g) {
                  float v = simd_sum(res[g * 4 + r]);
                  if (lane == 0 && row < p.D) {
                    hiddenOut[tokenBase + long(s0 + g) * p.D + row] = q4n_act(v) + emb;
                  }
                }
              }
            } else {
              for (int s = s0; s < p.S; ++s) {
                long xoff[1] = {tokenBase + long(s) * p.D};
                float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                q4nm_rows_any_t<1, 1>(w, sc, bi, p.D, row0, p.D, normedHidden, xoff, lane, res);
                Q4NM_UNROLL for (int r = 0; r < 4; ++r) {
                  const int row = row0 + r;
                  float v = simd_sum(res[r]);
                  if (lane == 0 && row < p.D) {
                    hiddenOut[tokenBase + long(s) * p.D + row] = q4n_act(v) + projEmbed[embedBase + row];
                  }
                }
              }
            }
          }
        }
        """
}

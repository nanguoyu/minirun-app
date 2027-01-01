import Foundation

/// The Metal source of a verify pass's rows through ``Qwen4NativeLayer``:
/// `T` rows (a cycle's pending id and its drafts, at consecutive positions)
/// in one pass, each weight read and unpacked once for all of them.
///
/// Every row's arithmetic is the one-row kernel's, sum for sum: a lane
/// takes the same blocks of `K` in the same order for every row
/// (``q4n_rows_t`` is `q4n_rows` with each packed weight masked and
/// converted once, its exact value multiplied with every row's activations,
/// each row's products summed in `q4n_qdot`'s order), each row's partials
/// go through the same `simd_sum` and are added across simdgroups in the
/// same order, and every rounding is where the one-row kernel rounds. So
/// each row's values are those of the one-row pass at that row's position,
/// bit for bit (`Qwen4NativePassVerifyTests`).
///
/// A routed expert runs as flattened `(stackRow, row, slot)` pairs sorted by
/// `stackRow`, one row per threadgroup or simdgroup so occupancy stays high
/// at every row count while rows sharing an expert launch adjacent for L1/L2
/// weight reuse.
///
/// | kernel | the one-row kernel it is, for `T` rows |
/// | --- | --- |
/// | `q4n_stream_norms_rows` | `q4n_stream_norms`, a threadgroup a stream and row |
/// | `q4n_mixer_down_rows`, `q4n_mixer_up_rows` | the mixer's two products |
/// | `q4n_gdn_in_rows` | `q4n_gdn_in`, the convolution stepping the rows in order; it keeps each row's convolution output, gates and raw input for a rollback's replay |
/// | `q4n_gdn_recurrence_rows` | `q4n_gdn_recurrence`, the rows in order with the state in registers between them; a rollback replays the kept rows with it |
/// | `q4n_out_update_rows` | `q4n_out_update` |
/// | `q4n_qsa_in_rows` | `q4n_qsa_in` |
/// | `q4n_qsa_attend_rows` | `q4n_qsa_attend`, a row's attention over the cache and the rows before it, chunked as at that row's position |
/// | `q4n_router_shared_rows`, `q4n_route_top_k_rows` | the router, the shared expert's gate and up, the top `k` |
/// | `q4n_experts_gate_up_rows` | `q4n_experts_gate_up` for flattened `(stackRow, row, slot)` pairs sorted by expert |
/// | `q4n_experts_down_rows` | the routed down of `q4n_experts_down_update` for flattened pairs, hoisting `x_thread` across quads at `I == 512`, each (row, slot) product kept in float32 |
/// | `q4n_experts_combine_rows` | the rest of `q4n_experts_down_update`: the shared down, the weighted sum in slot order, the update |
///
/// The sparse-attention prep and combine run the one-row kernels once a row.
/// `FC_ROWS` (function constant 4) is `T`.
enum Qwen4NativeLayerRowsKernels {
    static let names = [
        "q4n_stream_norms_rows", "q4n_mixer_down_rows", "q4n_mixer_up_rows", "q4n_gdn_in_rows",
        "q4n_gdn_recurrence_rows", "q4n_out_update_rows", "q4n_qsa_in_rows", "q4n_qsa_attend_rows",
        "q4n_qsa_idx_score_rows", "q4n_qsa_idx_select_rows", "q4n_qsa_attend_sparse_rows",
        "q4n_router_shared_rows", "q4n_route_top_k_rows", "q4n_experts_gate_up_rows",
        "q4n_experts_gate_up_rows_pair", "q4n_experts_down_rows",
        "q4n_experts_down_rows_512", "q4n_experts_combine_rows",
    ]
    static let mmaNames = [
        "q4n_mixer_down_rows_mma", "q4n_mixer_up_rows_mma", "q4n_gdn_in_rows_mma",
        "q4n_out_update_rows_mma", "q4n_qsa_in_rows_mma", "q4n_router_shared_rows_mma",
        "q4n_experts_combine_rows_mma",
    ]

    /// Ints a flattened routed pair takes in the entries table: the expert's
    /// row in the bound stack, the verify row index, and that row's top-k slot.
    static let entryInts = 3
    /// Default rows capacity allocated for `<= 4`-row runs so `Qwen4NativeDecodeMemory.verifyBytes(config:)`
    /// stays unchanged (`9,700,432 B` on Qwen4-35B-A3B).
    static let defaultRows = 4
    /// The most rows a pass takes.
    static let maximumRows = 8

    /// Appended to ``Qwen4NativeLayerKernels/source``, whose helpers it calls.
    static let source = """

        // ---- A verify pass's rows (Qwen4NativeLayerRowsKernels) ----

        constant int FC_ROWS [[function_constant(4)]];

        #define Q4N_ROWS(CALL) \\
          switch (FC_ROWS) { \\
            case 1: CALL(1); break; \\
            case 2: CALL(2); break; \\
            case 3: CALL(3); break; \\
            case 4: CALL(4); break; \\
            case 5: CALL(5); break; \\
            case 6: CALL(6); break; \\
            case 7: CALL(7); break; \\
            default: CALL(8); break; \\
          }

        #define Q4N_ROWS_GE3(CALL) \\
          switch (FC_ROWS) { \\
            case 3: CALL(3); break; \\
            case 4: CALL(4); break; \\
            case 5: CALL(5); break; \\
            case 6: CALL(6); break; \\
            case 7: CALL(7); break; \\
            default: CALL(8); break; \\
          }

        // Every loop that indexes a row's registers is unrolled, so those
        // arrays stay registers at every row count.
        #define Q4N_UNROLL _Pragma("clang loop unroll(full)")

        // q4n_load_vector, its loops unrolled (the same loads, sums and
        // scalings, in the same order).
        template <typename XP, typename U, int values_per_thread, int bits>
        inline U q4n_load_vector_rows(XP x, thread U* x_thread) {
          static_assert(bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8,
              "q4n: 3, 4, 5, 6 or 8 bits");
          U sum = 0;
          if (bits == 4) {
            Q4N_UNROLL for (int i = 0; i < values_per_thread; i += 4) {
              sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
              x_thread[i] = x[i];
              x_thread[i + 1] = x[i + 1] / 16.0f;
              x_thread[i + 2] = x[i + 2] / 256.0f;
              x_thread[i + 3] = x[i + 3] / 4096.0f;
            }
          } else if (bits == 8) {
            Q4N_UNROLL for (int i = 0; i < values_per_thread; i++) {
              sum += x[i];
              x_thread[i] = x[i];
            }
          } else if (bits == 3 && values_per_thread == 16) {
            return q4n_load_vector_3bit_16<XP, U>(x, x_thread);
          } else if (bits == 3 || bits == 5 || bits == 6) {
            Q4N_UNROLL for (int i = 0; i < values_per_thread; i++) {
              sum += x[i];
              x_thread[i] = x[i];
            }
          }
          return sum;
        }

        // q4n_qdot for the G rows in x_thread: each packed weight loaded,
        // masked and converted once, then multiplied with every row's
        // activations, each row's products summed as q4n_qdot sums them
        // (the same values: a masked weight converts exactly);
        // result[t * 4 + r] += row t's q4n_qdot.
        template <typename U, int values_per_thread, int bits, int G>
        inline void q4n_qdot_rows(
            const device uint8_t* w, const thread U* x_thread, U scale, U bias, const thread U* sum, int r,
            thread float* result, uint lane = 0) {
          static_assert(bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8,
              "q4n: 3, 4, 5, 6 or 8 bits");
          U accum[G];
          Q4N_UNROLL for (int t = 0; t < G; ++t) accum[t] = 0;
          if (bits == 4) {
            const device ushort2* ws = (const device ushort2*)w;
            if (values_per_thread == 16) {
              const ushort2 d0 = ws[0];
              const ushort2 d1 = ws[1];
              {
                const U w0 = U(d0.x & 0x000f), w1 = U(d0.x & 0x00f0), w2 = U(d0.x & 0x0f00), w3 = U(d0.x & 0xf000);
                Q4N_UNROLL for (int t = 0; t < G; ++t) {
                  const thread U* xt = x_thread + t * 16;
                  accum[t] += (xt[0] * w0 + xt[1] * w1 + xt[2] * w2 + xt[3] * w3);
                }
              }
              {
                const U w4 = U(d0.y & 0x000f), w5 = U(d0.y & 0x00f0), w6 = U(d0.y & 0x0f00), w7 = U(d0.y & 0xf000);
                Q4N_UNROLL for (int t = 0; t < G; ++t) {
                  const thread U* xt = x_thread + t * 16;
                  accum[t] += (xt[4] * w4 + xt[5] * w5 + xt[6] * w6 + xt[7] * w7);
                }
              }
              {
                const U w8 = U(d1.x & 0x000f), w9 = U(d1.x & 0x00f0), w10 = U(d1.x & 0x0f00), w11 = U(d1.x & 0xf000);
                Q4N_UNROLL for (int t = 0; t < G; ++t) {
                  const thread U* xt = x_thread + t * 16;
                  accum[t] += (xt[8] * w8 + xt[9] * w9 + xt[10] * w10 + xt[11] * w11);
                }
              }
              {
                const U w12 = U(d1.y & 0x000f), w13 = U(d1.y & 0x00f0), w14 = U(d1.y & 0x0f00), w15 = U(d1.y & 0xf000);
                Q4N_UNROLL for (int t = 0; t < G; ++t) {
                  const thread U* xt = x_thread + t * 16;
                  accum[t] += (xt[12] * w12 + xt[13] * w13 + xt[14] * w14 + xt[15] * w15);
                }
              }
            } else {
              const device uint32_t* ws32 = (const device uint32_t*)w;
              Q4N_UNROLL for (int i = 0; i < (values_per_thread / 8); i++) {
                const uint32_t d = ws32[i];
                const uint16_t lo = uint16_t(d);
                const uint16_t hi = uint16_t(d >> 16);
                Q4N_UNROLL for (int t = 0; t < G; ++t) {
                  const thread U* xt = x_thread + t * values_per_thread + 8 * i;
                  accum[t] += (xt[0] * U(lo & 0x000f) + xt[1] * U(lo & 0x00f0)
                             + xt[2] * U(lo & 0x0f00) + xt[3] * U(lo & 0xf000));
                  accum[t] += (xt[4] * U(hi & 0x000f) + xt[5] * U(hi & 0x00f0)
                             + xt[6] * U(hi & 0x0f00) + xt[7] * U(hi & 0xf000));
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
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                const thread U* xt = x_thread + t * 8;
                accum[t] += xt[0] * w0;
                accum[t] += xt[1] * w1;
                accum[t] += xt[2] * w2;
                accum[t] += xt[3] * w3;
                accum[t] += xt[4] * w4;
                accum[t] += xt[5] * w5;
                accum[t] += xt[6] * w6;
                accum[t] += xt[7] * w7;
              }
            } else {
              Q4N_UNROLL for (int i = 0; i < (values_per_thread / 4); i++) {
                const uchar4 d = ws[i];
                const U w0 = U(d.x);
                const U w1 = U(d.y);
                const U w2 = U(d.z);
                const U w3 = U(d.w);
                Q4N_UNROLL for (int t = 0; t < G; ++t) {
                  const thread U* xt = x_thread + t * values_per_thread + 4 * i;
                  accum[t] += xt[0] * w0;
                  accum[t] += xt[1] * w1;
                  accum[t] += xt[2] * w2;
                  accum[t] += xt[3] * w3;
                }
              }
            }
          } else if (bits == 6) {
            if (values_per_thread == 8) {
              uint32_t p0, p1;
              q4n_load_6bit_u16_lane(w - lane * 6u, lane, p0, p1);
              const U w0 = U(p0 & 0x3fu);
              const U w1 = U((p0 >> 6) & 0x3fu);
              const U w2 = U((p0 >> 12) & 0x3fu);
              const U w3 = U((p0 >> 18) & 0x3fu);
              const U w4 = U(p1 & 0x3fu);
              const U w5 = U((p1 >> 6) & 0x3fu);
              const U w6 = U((p1 >> 12) & 0x3fu);
              const U w7 = U((p1 >> 18) & 0x3fu);
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                const thread U* xt = x_thread + t * 8;
                accum[t] += xt[0] * w0;
                accum[t] += xt[1] * w1;
                accum[t] += xt[2] * w2;
                accum[t] += xt[3] * w3;
                accum[t] += xt[4] * w4;
                accum[t] += xt[5] * w5;
                accum[t] += xt[6] * w6;
                accum[t] += xt[7] * w7;
              }
            } else {
              Q4N_UNROLL for (int i = 0; i < (values_per_thread / 4); i++) {
                const device uint8_t* wi = w + 3 * i;
                const uint32_t p = uint32_t(wi[0]) | (uint32_t(wi[1]) << 8) | (uint32_t(wi[2]) << 16);
                const U w0 = U(p & 0x3fu);
                const U w1 = U((p >> 6) & 0x3fu);
                const U w2 = U((p >> 12) & 0x3fu);
                const U w3 = U((p >> 18) & 0x3fu);
                Q4N_UNROLL for (int t = 0; t < G; ++t) {
                  const thread U* xt = x_thread + t * values_per_thread + 4 * i;
                  accum[t] += xt[0] * w0;
                  accum[t] += xt[1] * w1;
                  accum[t] += xt[2] * w2;
                  accum[t] += xt[3] * w3;
                }
              }
            }
          } else if (bits == 5) {
            if (values_per_thread == 8) {
              uint32_t lo, hi;
              q4n_load_5bit_u16_lane(w - lane * 5u, lane, lo, hi);
              const U w0 = U(lo & 0x1fu);
              const U w1 = U((lo >> 5) & 0x1fu);
              const U w2 = U((lo >> 10) & 0x1fu);
              const U w3 = U((lo >> 15) & 0x1fu);
              const U w4 = U((lo >> 20) & 0x1fu);
              const U w5 = U((lo >> 25) & 0x1fu);
              const U w6 = U(((lo >> 30) | (hi << 2)) & 0x1fu);
              const U w7 = U((hi >> 3) & 0x1fu);
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                const thread U* xt = x_thread + t * 8;
                accum[t] += xt[0] * w0;
                accum[t] += xt[1] * w1;
                accum[t] += xt[2] * w2;
                accum[t] += xt[3] * w3;
                accum[t] += xt[4] * w4;
                accum[t] += xt[5] * w5;
                accum[t] += xt[6] * w6;
                accum[t] += xt[7] * w7;
              }
            } else {
              Q4N_UNROLL for (int i = 0; i < (values_per_thread / 8); i++) {
                uint32_t lo, hi;
                q4n_load_5bit_pack(w + 5 * i, lo, hi);
                const U w0 = U(lo & 0x1fu);
                const U w1 = U((lo >> 5) & 0x1fu);
                const U w2 = U((lo >> 10) & 0x1fu);
                const U w3 = U((lo >> 15) & 0x1fu);
                const U w4 = U((lo >> 20) & 0x1fu);
                const U w5 = U((lo >> 25) & 0x1fu);
                const U w6 = U(((lo >> 30) | (hi << 2)) & 0x1fu);
                const U w7 = U((hi >> 3) & 0x1fu);
                Q4N_UNROLL for (int t = 0; t < G; ++t) {
                  const thread U* xt = x_thread + t * values_per_thread + 8 * i;
                  accum[t] += xt[0] * w0;
                  accum[t] += xt[1] * w1;
                  accum[t] += xt[2] * w2;
                  accum[t] += xt[3] * w3;
                  accum[t] += xt[4] * w4;
                  accum[t] += xt[5] * w5;
                  accum[t] += xt[6] * w6;
                  accum[t] += xt[7] * w7;
                }
              }
            }
          } else if (bits == 3) {
            if (values_per_thread == 16) {
              uint16_t u0, u1, u2;
              q4n_load_u16x3(w, u0, u1, u2);
              {
                const U w0 = U(u0 & 0x0007u), w1 = U(u0 & 0x0038u), w2 = U(u0 & 0x01c0u), w3 = U(u0 & 0x0e00u);
                Q4N_UNROLL for (int t = 0; t < G; ++t) {
                  const thread U* xt = x_thread + t * 16;
                  accum[t] += (xt[0] * w0 + xt[1] * w1 + xt[2] * w2 + xt[3] * w3);
                }
              }
              {
                const U w4 = U(u0 & 0x7000u), w5 = U((u0 >> 15) | ((u1 & 0x0003u) << 1)),
                        w6 = U(u1 & 0x001cu), w7 = U(u1 & 0x00e0u);
                Q4N_UNROLL for (int t = 0; t < G; ++t) {
                  const thread U* xt = x_thread + t * 16;
                  accum[t] += (xt[4] * w4 + xt[5] * w5 + xt[6] * w6 + xt[7] * w7);
                }
              }
              {
                const U w8 = U(u1 & 0x0700u), w9 = U(u1 & 0x3800u),
                        w10 = U((u1 >> 14) | ((u2 & 0x0001u) << 2)), w11 = U(u2 & 0x000eu);
                Q4N_UNROLL for (int t = 0; t < G; ++t) {
                  const thread U* xt = x_thread + t * 16;
                  accum[t] += (xt[8] * w8 + xt[9] * w9 + xt[10] * w10 + xt[11] * w11);
                }
              }
              {
                const U w12 = U(u2 & 0x0070u), w13 = U(u2 & 0x0380u),
                        w14 = U(u2 & 0x1c00u), w15 = U(u2 >> 13);
                Q4N_UNROLL for (int t = 0; t < G; ++t) {
                  const thread U* xt = x_thread + t * 16;
                  accum[t] += (xt[12] * w12 + xt[13] * w13 + xt[14] * w14 + xt[15] * w15);
                }
              }
            } else {
              Q4N_UNROLL for (int i = 0; i < (values_per_thread / 8); i++) {
                const device uint8_t* wi = w + 3 * i;
                const uint32_t u = uint32_t(wi[0]) | (uint32_t(wi[1]) << 8) | (uint32_t(wi[2]) << 16);
                const U w0 = U(u & 0x7u);
                const U w1 = U((u >> 3) & 0x7u);
                const U w2 = U((u >> 6) & 0x7u);
                const U w3 = U((u >> 9) & 0x7u);
                const U w4 = U((u >> 12) & 0x7u);
                const U w5 = U((u >> 15) & 0x7u);
                const U w6 = U((u >> 18) & 0x7u);
                const U w7 = U((u >> 21) & 0x7u);
                Q4N_UNROLL for (int t = 0; t < G; ++t) {
                  const thread U* xt = x_thread + t * values_per_thread + 8 * i;
                  accum[t] += xt[0] * w0;
                  accum[t] += xt[1] * w1;
                  accum[t] += xt[2] * w2;
                  accum[t] += xt[3] * w3;
                  accum[t] += xt[4] * w4;
                  accum[t] += xt[5] * w5;
                  accum[t] += xt[6] * w6;
                  accum[t] += xt[7] * w7;
                }
              }
            }
          }
          Q4N_UNROLL for (int t = 0; t < G; ++t) {
            const U v = scale * accum[t] + sum[t] * bias;
            result[t * 4 + r] += v;
          }
        }

        // q4n_rows for the G rows at x + xoff[t], over K from k0 to k1:
        // each block's weights read once, each row's activations loaded as
        // q4n_rows loads them, and every weight masked and converted once
        // for all G rows. result[t * 4 + r].
        template <int BITS, int GS, int G, int PACKS = q4n_packs_per_thread<BITS>(), typename XP>
        inline void q4n_rows_pass(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, XP x, thread const int* xoff, int k0, int k1, uint lane,
            thread float* result) {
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
          Q4N_UNROLL for (int r = 0; r < 4; ++r) {
            const int row = min(row0 + r, rows - 1);
            off_w[r] = row * in_vec_size_w;
            off_g[r] = row * in_vec_size_g;
          }
          const device uint8_t* ws = w + (k0 / pack_factor) * bytes_per_pack
              + lane * packs_per_thread * bytes_per_pack;
          const device bfloat* sc = scales + k0 / GS + lane / scale_step_per_thread;
          const device bfloat* bi = biases + k0 / GS + lane / scale_step_per_thread;
          const int xs0 = k0 + int(lane) * values_per_thread;
          thread U x_thread[G * values_per_thread];
          U sum[G];
          for (int k = k0; k < k1; k += block_size) {
            Q4N_UNROLL for (int t = 0; t < G; ++t) {
              sum[t] = q4n_load_vector_rows<XP, U, values_per_thread, BITS>(
                  x + (xoff[t] + xs0 + (k - k0)), x_thread + t * values_per_thread);
            }
            Q4N_UNROLL for (int r = 0; r < 4; ++r) {
              U s = sc[off_g[r]];
              U b = bi[off_g[r]];
              q4n_qdot_rows<U, values_per_thread, BITS, G>(ws + off_w[r], x_thread, s, b, sum, r, result, lane);
            }
            ws += block_size * bytes_per_pack / pack_factor;
            sc += block_size / GS;
            bi += block_size / GS;
          }
        }

        template <int BITS, int GS, int REM, int PACKS, typename XP>
        struct Q4NRowsTail {
          static inline void run(
              const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
              int K, int row0, int rows, XP x, thread const int* xoff, int k0, int k1, uint lane,
              thread float* result) {
            q4n_rows_pass<BITS, GS, REM, PACKS>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          }
        };

        template <int BITS, int GS, int PACKS, typename XP>
        struct Q4NRowsTail<BITS, GS, 0, PACKS, XP> {
          static inline void run(
              const device uint8_t*, const device bfloat*, const device bfloat*,
              int, int, int, XP, thread const int*, int, int, uint, thread float*) {}
        };

        // q4n_rows for T rows, row t's input at x + xoff[t]: passes of up to
        // MAX_G (4) rows for 8-element-per-lane widths (5-, 6-, 8-bit and
        // PACKS == 1 odd-aligned 3/4-bit slices, each keeping x_thread <= 32
        // floats in registers), so each weight pack is read and unpacked ONCE
        // from DRAM for T = 1...4; 16-element-per-lane 3/4-bit falls back to
        // passes of 2 rows here while dense callers with T >= 3 use the
        // threadgroup-staged single-read helpers below. result[t * 4 + r].
        template <int BITS, int GS, int T, int MAX_G = 4, int PACKS = q4n_packs_per_thread<BITS>(), typename XP>
        inline void q4n_rows_t(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, XP x, thread const int* xoff, int k0, int k1, uint lane,
            thread float* result) {
          constexpr int vpt = q4n_pack_factor<BITS, 32>() * PACKS;
          constexpr int limit = (vpt <= 8) ? MAX_G : 2;
          constexpr int G = (T <= limit) ? T : limit;
          constexpr int full = (T / G) * G;
          constexpr int rem = T - full;
          Q4N_UNROLL for (int t0 = 0; t0 < full; t0 += G) {
            q4n_rows_pass<BITS, GS, G, PACKS>(w, scales, biases, K, row0, rows, x, xoff + t0, k0, k1, lane,
                result + t0 * 4);
          }
          Q4NRowsTail<BITS, GS, rem, PACKS, XP>::run(
              w, scales, biases, K, row0, rows, x, xoff + full, k0, k1, lane, result + full * 4);
        }

        #if !defined(Q4N_F32) || !Q4N_F32
        // Exact IEEE-754 bfloat16 -> float32 widening via 16-bit shift.
        // Because bfloat16 has only 7 mantissa bits and float32 has 23,
        // `(float(bf) / 2^s) * float(w << s) == float(bf) * float(w)` is
        // bit-identical for all 65,536 bfloat16 bit patterns (including
        // subnormals, signed zeros, infinities and NaNs) and all 3/4-bit
        // weight values (s <= 12).
        inline float q4n_bf_f32(uint16_t u) {
          return as_type<float>(uint(u) << 16);
        }

        inline int q4n_gs_shift(int gs) {
          return (gs == 32) ? 5 : ((gs == 64) ? 6 : 7);
        }

        // Alignment-guarded 8-byte (4 x uint16_t) load for 4-bit packs:
        // coalesces to a single 64-bit load when 2-byte aligned (`FC_ALIGNED == 1`),
        // with an exact byte-wise fallback for odd-byte-aligned slices.
        inline void q4n_load_4bit_u16x4(const device uint8_t* w, thread ushort2& d0, thread ushort2& d1) {
          if (Q4N_W_ALIGNED || (uintptr_t(w) & 1u) == 0u) {
            const device uint16_t* w16 = (const device uint16_t*)w;
            d0 = ushort2(w16[0], w16[1]);
            d1 = ushort2(w16[2], w16[3]);
          } else {
            d0 = ushort2(
                uint16_t(w[0]) | (uint16_t(w[1]) << 8),
                uint16_t(w[2]) | (uint16_t(w[3]) << 8));
            d1 = ushort2(
                uint16_t(w[4]) | (uint16_t(w[5]) << 8),
                uint16_t(w[6]) | (uint16_t(w[7]) << 8));
          }
        }

        // Cooperatively stages G rows of 16 bfloat activations per lane into
        // threadgroup `x_tg[(t * 4 + c) * 32 + lane]` (<= 4096 B) and lane
        // sums into `sm_tg[t * 32 + lane]` (<= 512 B) in the exact rounding
        // order of `q4n_load_vector_rows<BITS>` (4-bit: 4-tuple bfloat sums;
        // 3-bit: float 4-tuple tree sum). Uses vectorized bfloat4 loads when
        // 8-byte aligned (all production shapes) with scalar fallback.
        template <int BITS, int G>
        inline void q4n_stage_xtg_16(
            device const q4n_act* x, thread const int* xoff, int k, uint lane,
            int sgInGroup, int nsgInGroup, threadgroup ushort4* x_tg, threadgroup float* sm_tg) {
          for (int t = sgInGroup; t < G; t += nsgInGroup) {
            const int base = xoff[t] + k + int(lane) * 16;
            bfloat4 v0, v1, v2, v3;
            if ((base & 3) == 0) {
              const device bfloat4* xp4 = (const device bfloat4*)(x + base);
              v0 = xp4[0]; v1 = xp4[1]; v2 = xp4[2]; v3 = xp4[3];
            } else {
              const device q4n_act* xp = x + base;
              v0 = bfloat4(xp[0], xp[1], xp[2], xp[3]);
              v1 = bfloat4(xp[4], xp[5], xp[6], xp[7]);
              v2 = bfloat4(xp[8], xp[9], xp[10], xp[11]);
              v3 = bfloat4(xp[12], xp[13], xp[14], xp[15]);
            }
            x_tg[(t * 4 + 0) * 32 + lane] = as_type<ushort4>(v0);
            x_tg[(t * 4 + 1) * 32 + lane] = as_type<ushort4>(v1);
            x_tg[(t * 4 + 2) * 32 + lane] = as_type<ushort4>(v2);
            x_tg[(t * 4 + 3) * 32 + lane] = as_type<ushort4>(v3);
            if (BITS == 4) {
              float s = 0.0f;
              s += v0.x + v0.y + v0.z + v0.w;
              s += v1.x + v1.y + v1.z + v1.w;
              s += v2.x + v2.y + v2.z + v2.w;
              s += v3.x + v3.y + v3.z + v3.w;
              sm_tg[t * 32 + lane] = s;
            } else {
              sm_tg[t * 32 + lane] = (float(v0.x) + float(v0.y) + float(v0.z) + float(v0.w))
                  + (float(v1.x) + float(v1.y) + float(v1.z) + float(v1.w))
                  + (float(v2.x) + float(v2.y) + float(v2.z) + float(v2.w))
                  + (float(v3.x) + float(v3.y) + float(v3.z) + float(v3.w));
            }
          }
        }

        // Single-read, single-unpack dot product for G rows (G <= 4) from
        // staged `x_tg` / `sm_tg` on 3-bit or 4-bit weights (16 values/lane).
        // `STRIDE` is 4 for 4-row-per-SG accumulators (`result[t * 4 + r]`)
        // and 1 for 1-row-per-SG accumulators (`result[t]`).
        template <int BITS, int G, int STRIDE = 4>
        inline void q4n_qdot_xtg_16(
            const device uint8_t* w, float scale, float bias, uint lane,
            const threadgroup ushort4* x_tg, const threadgroup float* sm_tg,
            int r, thread float* result) {
          float acc[G];
          Q4N_UNROLL for (int t = 0; t < G; ++t) acc[t] = 0.0f;
          if (BITS == 4) {
            ushort2 d0, d1;
            q4n_load_4bit_u16x4(w, d0, d1);
            {
              const float w0 = float(d0.x & 0xfu), w1 = float((d0.x >> 4) & 0xfu),
                          w2 = float((d0.x >> 8) & 0xfu), w3 = float(d0.x >> 12);
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                const ushort4 u = x_tg[(t * 4 + 0) * 32 + lane];
                acc[t] += (q4n_bf_f32(u.x) * w0 + q4n_bf_f32(u.y) * w1
                         + q4n_bf_f32(u.z) * w2 + q4n_bf_f32(u.w) * w3);
              }
            }
            {
              const float w4 = float(d0.y & 0xfu), w5 = float((d0.y >> 4) & 0xfu),
                          w6 = float((d0.y >> 8) & 0xfu), w7 = float(d0.y >> 12);
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                const ushort4 u = x_tg[(t * 4 + 1) * 32 + lane];
                acc[t] += (q4n_bf_f32(u.x) * w4 + q4n_bf_f32(u.y) * w5
                         + q4n_bf_f32(u.z) * w6 + q4n_bf_f32(u.w) * w7);
              }
            }
            {
              const float w8 = float(d1.x & 0xfu), w9 = float((d1.x >> 4) & 0xfu),
                          w10 = float((d1.x >> 8) & 0xfu), w11 = float(d1.x >> 12);
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                const ushort4 u = x_tg[(t * 4 + 2) * 32 + lane];
                acc[t] += (q4n_bf_f32(u.x) * w8 + q4n_bf_f32(u.y) * w9
                         + q4n_bf_f32(u.z) * w10 + q4n_bf_f32(u.w) * w11);
              }
            }
            {
              const float w12 = float(d1.y & 0xfu), w13 = float((d1.y >> 4) & 0xfu),
                          w14 = float((d1.y >> 8) & 0xfu), w15 = float(d1.y >> 12);
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                const ushort4 u = x_tg[(t * 4 + 3) * 32 + lane];
                acc[t] += (q4n_bf_f32(u.x) * w12 + q4n_bf_f32(u.y) * w13
                         + q4n_bf_f32(u.z) * w14 + q4n_bf_f32(u.w) * w15);
              }
            }
          } else {
            uint16_t u0, u1, u2;
            q4n_load_u16x3(w, u0, u1, u2);
            {
              const float w0 = float(u0 & 0x7u), w1 = float((u0 >> 3) & 0x7u),
                          w2 = float((u0 >> 6) & 0x7u), w3 = float((u0 >> 9) & 0x7u);
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                const ushort4 u = x_tg[(t * 4 + 0) * 32 + lane];
                acc[t] += (q4n_bf_f32(u.x) * w0 + q4n_bf_f32(u.y) * w1
                         + q4n_bf_f32(u.z) * w2 + q4n_bf_f32(u.w) * w3);
              }
            }
            {
              const float w4 = float((u0 >> 12) & 0x7u), w5 = float((u0 >> 15) | ((u1 & 0x3u) << 1)),
                          w6 = float((u1 >> 2) & 0x7u), w7 = float((u1 >> 5) & 0x7u);
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                const ushort4 u = x_tg[(t * 4 + 1) * 32 + lane];
                acc[t] += (q4n_bf_f32(u.x) * w4 + q4n_bf_f32(u.y) * w5
                         + q4n_bf_f32(u.z) * w6 + q4n_bf_f32(u.w) * w7);
              }
            }
            {
              const float w8 = float((u1 >> 8) & 0x7u), w9 = float((u1 >> 11) & 0x7u),
                          w10 = float((u1 >> 14) | ((u2 & 0x1u) << 2)), w11 = float((u2 >> 1) & 0x7u);
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                const ushort4 u = x_tg[(t * 4 + 2) * 32 + lane];
                acc[t] += (q4n_bf_f32(u.x) * w8 + q4n_bf_f32(u.y) * w9
                         + q4n_bf_f32(u.z) * w10 + q4n_bf_f32(u.w) * w11);
              }
            }
            {
              const float w12 = float((u2 >> 4) & 0x7u), w13 = float((u2 >> 7) & 0x7u),
                          w14 = float((u2 >> 10) & 0x7u), w15 = float(u2 >> 13);
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                const ushort4 u = x_tg[(t * 4 + 3) * 32 + lane];
                acc[t] += (q4n_bf_f32(u.x) * w12 + q4n_bf_f32(u.y) * w13
                         + q4n_bf_f32(u.z) * w14 + q4n_bf_f32(u.w) * w15);
              }
            }
          }
          Q4N_UNROLL for (int t = 0; t < G; ++t) {
            result[t * STRIDE + r] += scale * acc[t] + sm_tg[t * 32 + lane] * bias;
          }
        }

        // 1-row-per-simdgroup threadgroup-staged single-read pass (`maxTG = 1024`,
        // 8 or 16 simdgroups sharing a single 4.5 KB `x_tg`, zero inner barriers).
        template <int BITS, int G>
        inline void q4n_rows_xtg_1r_pass(
            int gs, const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row, int rows, device const q4n_act* x, thread const int* xoff, int k0, int k1,
            uint lane, int sgInGroup, int nsgInGroup, bool active,
            threadgroup ushort4* x_tg, threadgroup float* sm_tg, thread float* result) {
          constexpr int pack_factor = 8;
          constexpr int bytes_per_pack = (BITS == 4) ? 4 : 3;
          constexpr int block_w = 512 * bytes_per_pack / pack_factor;
          const int clamped = max(0, min(row, rows - 1));
          const int gsShift = q4n_gs_shift(gs);
          const int in_w = (K >> 3) * bytes_per_pack;
          const int in_g = K >> gsShift;
          const int sc_step = 512 >> gsShift;
          const device uint8_t* ws = w + clamped * in_w + (k0 >> 3) * bytes_per_pack + lane * (2 * bytes_per_pack);
          const device bfloat* sc = scales + clamped * in_g + (k0 >> gsShift) + (int(lane) >> (gsShift - 4));
          const device bfloat* bi = biases + clamped * in_g + (k0 >> gsShift) + (int(lane) >> (gsShift - 4));
          for (int k = k0; k < k1; k += 512) {
            q4n_stage_xtg_16<BITS, G>(x, xoff, k, lane, sgInGroup, nsgInGroup, x_tg, sm_tg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
              q4n_qdot_xtg_16<BITS, G, 1>(ws, float(*sc), float(*bi), lane, x_tg, sm_tg, 0, result);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ws += block_w;
            sc += sc_step;
            bi += sc_step;
          }
        }

        template <int BITS, int REM>
        struct Q4NRowsXTG1RTail {
          static inline void run(
              int gs, const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
              int K, int row, int rows, device const q4n_act* x, thread const int* xoff, int k0, int k1,
              uint lane, int sgInGroup, int nsgInGroup, bool active,
              threadgroup ushort4* x_tg, threadgroup float* sm_tg, thread float* result) {
            q4n_rows_xtg_1r_pass<BITS, REM>(gs, w, scales, biases, K, row, rows, x, xoff, k0, k1,
                lane, sgInGroup, nsgInGroup, active, x_tg, sm_tg, result);
          }
        };

        template <int BITS>
        struct Q4NRowsXTG1RTail<BITS, 0> {
          static inline void run(
              int, const device uint8_t*, const device bfloat*, const device bfloat*,
              int, int, int, device const q4n_act*, thread const int*, int, int,
              uint, int, int, bool, threadgroup ushort4*, threadgroup float*, thread float*) {}
        };

        template <int BITS, int T, int MAX_G = 4>
        inline void q4n_rows_xtg_1r_t(
            int gs, const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row, int rows, device const q4n_act* x, thread const int* xoff, int k0, int k1,
            uint lane, int sgInGroup, int nsgInGroup, bool active,
            threadgroup ushort4* x_tg, threadgroup float* sm_tg, thread float* result) {
          constexpr int G = (T <= MAX_G) ? T : MAX_G;
          constexpr int full = (T / G) * G;
          constexpr int rem = T - full;
          Q4N_UNROLL for (int t0 = 0; t0 < full; t0 += G) {
            q4n_rows_xtg_1r_pass<BITS, G>(gs, w, scales, biases, K, row, rows, x, xoff + t0, k0, k1,
                lane, sgInGroup, nsgInGroup, active, x_tg, sm_tg, result + t0);
          }
          Q4NRowsXTG1RTail<BITS, rem>::run(gs, w, scales, biases, K, row, rows, x, xoff + full, k0, k1,
              lane, sgInGroup, nsgInGroup, active, x_tg, sm_tg, result + full);
        }

        // Threadgroup-staged single-read pass for G <= 4 rows on 3/4-bit
        // weights (512-element blocks). Every simdgroup in the threadgroup
        // MUST enter this function with the same `(k1 - k0)` trip count so
        // `threadgroup_barrier` stays uniform; inactive simdgroups (`!active`)
        // still help stage `x_tg` and skip the weight dot products.
        template <int BITS, int G>
        inline void q4n_rows_xtg_pass(
            int gs, const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, device const q4n_act* x, thread const int* xoff, int k0, int k1,
            uint lane, int sgInGroup, int nsgInGroup, bool active,
            threadgroup ushort4* x_tg, threadgroup float* sm_tg, thread float* result) {
          constexpr int pack_factor = 8;
          constexpr int bytes_per_pack = (BITS == 4) ? 4 : 3;
          constexpr int block_w = 512 * bytes_per_pack / pack_factor;
          const int gsShift = q4n_gs_shift(gs);
          const int in_w = (K >> 3) * bytes_per_pack;
          const int in_g = K >> gsShift;
          const int sc_step = 512 >> gsShift;
          const device uint8_t* ws = w + (k0 >> 3) * bytes_per_pack + lane * (2 * bytes_per_pack);
          const device bfloat* sc = scales + (k0 >> gsShift) + (int(lane) >> (gsShift - 4));
          const device bfloat* bi = biases + (k0 >> gsShift) + (int(lane) >> (gsShift - 4));
          for (int k = k0; k < k1; k += 512) {
            q4n_stage_xtg_16<BITS, G>(x, xoff, k, lane, sgInGroup, nsgInGroup, x_tg, sm_tg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
              Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                const int row = min(row0 + r, rows - 1);
                q4n_qdot_xtg_16<BITS, G>(
                    ws + row * in_w, float(sc[row * in_g]), float(bi[row * in_g]), lane, x_tg, sm_tg, r, result);
                simdgroup_barrier(mem_flags::mem_threadgroup);
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ws += block_w;
            sc += sc_step;
            bi += sc_step;
          }
        }

        template <int BITS, int REM>
        struct Q4NRowsXTGTail {
          static inline void run(
              int gs, const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
              int K, int row0, int rows, device const q4n_act* x, thread const int* xoff, int k0, int k1,
              uint lane, int sgInGroup, int nsgInGroup, bool active,
              threadgroup ushort4* x_tg, threadgroup float* sm_tg, thread float* result) {
            q4n_rows_xtg_pass<BITS, REM>(gs, w, scales, biases, K, row0, rows, x, xoff, k0, k1,
                lane, sgInGroup, nsgInGroup, active, x_tg, sm_tg, result);
          }
        };

        template <int BITS>
        struct Q4NRowsXTGTail<BITS, 0> {
          static inline void run(
              int, const device uint8_t*, const device bfloat*, const device bfloat*,
              int, int, int, device const q4n_act*, thread const int*, int, int,
              uint, int, int, bool, threadgroup ushort4*, threadgroup float*, thread float*) {}
        };

        template <int BITS, int T, int MAX_G = 4>
        inline void q4n_rows_xtg_t(
            int gs, const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, device const q4n_act* x, thread const int* xoff, int k0, int k1,
            uint lane, int sgInGroup, int nsgInGroup, bool active,
            threadgroup ushort4* x_tg, threadgroup float* sm_tg, thread float* result) {
          constexpr int G = (T <= MAX_G) ? T : MAX_G;
          constexpr int full = (T / G) * G;
          constexpr int rem = T - full;
          Q4N_UNROLL for (int t0 = 0; t0 < full; t0 += G) {
            q4n_rows_xtg_pass<BITS, G>(gs, w, scales, biases, K, row0, rows, x, xoff + t0, k0, k1,
                lane, sgInGroup, nsgInGroup, active, x_tg, sm_tg, result + t0 * 4);
          }
          Q4NRowsXTGTail<BITS, rem>::run(gs, w, scales, biases, K, row0, rows, x, xoff + full, k0, k1,
              lane, sgInGroup, nsgInGroup, active, x_tg, sm_tg, result + full * 4);
        }

        // Per-simdgroup weight-staged single-read pass for G <= 4 rows on
        // 3/4-bit weights (512-element blocks). Uses ONLY `simdgroup_barrier`
        // (zero cross-simdgroup synchronization), so it is safe inside
        // divergent branches and split-K kernels like `q4n_mixer_down_rows`.
        template <int BITS, int G>
        inline void q4n_rows_wtg_pass(
            int gs, const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, device const q4n_act* x, thread const int* xoff, int k0, int k1,
            uint lane, threadgroup ushort4* w_tg, threadgroup bfloat2* sb_tg, thread float* result) {
          constexpr int pack_factor = 8;
          constexpr int bytes_per_pack = (BITS == 4) ? 4 : 3;
          constexpr int block_w = 512 * bytes_per_pack / pack_factor;
          const int gsShift = q4n_gs_shift(gs);
          const int in_w = (K >> 3) * bytes_per_pack;
          const int in_g = K >> gsShift;
          const int sc_step = 512 >> gsShift;
          const device uint8_t* ws = w + (k0 >> 3) * bytes_per_pack + lane * (2 * bytes_per_pack);
          const device bfloat* sc = scales + (k0 >> gsShift) + (int(lane) >> (gsShift - 4));
          const device bfloat* bi = biases + (k0 >> gsShift) + (int(lane) >> (gsShift - 4));
          for (int k = k0; k < k1; k += 512) {
            Q4N_UNROLL for (int r = 0; r < 4; ++r) {
              const int row = min(row0 + r, rows - 1);
              if (BITS == 4) {
                ushort2 d0, d1;
                q4n_load_4bit_u16x4(ws + row * in_w, d0, d1);
                w_tg[r * 32 + lane] = ushort4(d0.x, d0.y, d1.x, d1.y);
              } else {
                uint16_t u0, u1, u2;
                q4n_load_u16x3(ws + row * in_w, u0, u1, u2);
                w_tg[r * 32 + lane] = ushort4(u0, u1, u2, 0);
              }
              sb_tg[r * 32 + lane] = bfloat2(sc[row * in_g], bi[row * in_g]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            Q4N_UNROLL for (int t = 0; t < G; ++t) {
              const device q4n_act* xp = x + xoff[t] + k + int(lane) * 16;
              const q4n_act a0 = xp[0], a1 = xp[1], a2 = xp[2], a3 = xp[3];
              const q4n_act a4 = xp[4], a5 = xp[5], a6 = xp[6], a7 = xp[7];
              const q4n_act a8 = xp[8], a9 = xp[9], a10 = xp[10], a11 = xp[11];
              const q4n_act a12 = xp[12], a13 = xp[13], a14 = xp[14], a15 = xp[15];
              float sm;
              if (BITS == 4) {
                sm = 0.0f;
                sm += a0 + a1 + a2 + a3;
                sm += a4 + a5 + a6 + a7;
                sm += a8 + a9 + a10 + a11;
                sm += a12 + a13 + a14 + a15;
              } else {
                sm = (float(a0) + float(a1) + float(a2) + float(a3))
                    + (float(a4) + float(a5) + float(a6) + float(a7))
                    + (float(a8) + float(a9) + float(a10) + float(a11))
                    + (float(a12) + float(a13) + float(a14) + float(a15));
              }
              const ushort4 x0 = as_type<ushort4>(bfloat4(a0, a1, a2, a3));
              const ushort4 x1 = as_type<ushort4>(bfloat4(a4, a5, a6, a7));
              const ushort4 x2 = as_type<ushort4>(bfloat4(a8, a9, a10, a11));
              const ushort4 x3 = as_type<ushort4>(bfloat4(a12, a13, a14, a15));
              Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                const ushort4 d = w_tg[r * 32 + lane];
                const bfloat2 sb = sb_tg[r * 32 + lane];
                float acc = 0.0f;
                if (BITS == 4) {
                  acc += (q4n_bf_f32(x0.x) * float(d.x & 0xfu) + q4n_bf_f32(x0.y) * float((d.x >> 4) & 0xfu)
                        + q4n_bf_f32(x0.z) * float((d.x >> 8) & 0xfu) + q4n_bf_f32(x0.w) * float(d.x >> 12));
                  acc += (q4n_bf_f32(x1.x) * float(d.y & 0xfu) + q4n_bf_f32(x1.y) * float((d.y >> 4) & 0xfu)
                        + q4n_bf_f32(x1.z) * float((d.y >> 8) & 0xfu) + q4n_bf_f32(x1.w) * float(d.y >> 12));
                  acc += (q4n_bf_f32(x2.x) * float(d.z & 0xfu) + q4n_bf_f32(x2.y) * float((d.z >> 4) & 0xfu)
                        + q4n_bf_f32(x2.z) * float((d.z >> 8) & 0xfu) + q4n_bf_f32(x2.w) * float(d.z >> 12));
                  acc += (q4n_bf_f32(x3.x) * float(d.w & 0xfu) + q4n_bf_f32(x3.y) * float((d.w >> 4) & 0xfu)
                        + q4n_bf_f32(x3.z) * float((d.w >> 8) & 0xfu) + q4n_bf_f32(x3.w) * float(d.w >> 12));
                } else {
                  const uint16_t u0 = d.x, u1 = d.y, u2 = d.z;
                  acc += (q4n_bf_f32(x0.x) * float(u0 & 0x7u) + q4n_bf_f32(x0.y) * float((u0 >> 3) & 0x7u)
                        + q4n_bf_f32(x0.z) * float((u0 >> 6) & 0x7u) + q4n_bf_f32(x0.w) * float((u0 >> 9) & 0x7u));
                  acc += (q4n_bf_f32(x1.x) * float((u0 >> 12) & 0x7u)
                        + q4n_bf_f32(x1.y) * float((u0 >> 15) | ((u1 & 0x3u) << 1))
                        + q4n_bf_f32(x1.z) * float((u1 >> 2) & 0x7u) + q4n_bf_f32(x1.w) * float((u1 >> 5) & 0x7u));
                  acc += (q4n_bf_f32(x2.x) * float((u1 >> 8) & 0x7u) + q4n_bf_f32(x2.y) * float((u1 >> 11) & 0x7u)
                        + q4n_bf_f32(x2.z) * float((u1 >> 14) | ((u2 & 0x1u) << 2))
                        + q4n_bf_f32(x2.w) * float((u2 >> 1) & 0x7u));
                  acc += (q4n_bf_f32(x3.x) * float((u2 >> 4) & 0x7u) + q4n_bf_f32(x3.y) * float((u2 >> 7) & 0x7u)
                        + q4n_bf_f32(x3.z) * float((u2 >> 10) & 0x7u) + q4n_bf_f32(x3.w) * float(u2 >> 13));
                }
                result[t * 4 + r] += float(sb.x) * acc + sm * float(sb.y);
              }
              simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            ws += block_w;
            sc += sc_step;
            bi += sc_step;
          }
        }

        template <int BITS, int REM>
        struct Q4NRowsWTGTail {
          static inline void run(
              int gs, const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
              int K, int row0, int rows, device const q4n_act* x, thread const int* xoff, int k0, int k1,
              uint lane, threadgroup ushort4* w_tg, threadgroup bfloat2* sb_tg, thread float* result) {
            q4n_rows_wtg_pass<BITS, REM>(gs, w, scales, biases, K, row0, rows, x, xoff, k0, k1,
                lane, w_tg, sb_tg, result);
          }
        };

        template <int BITS>
        struct Q4NRowsWTGTail<BITS, 0> {
          static inline void run(
              int, const device uint8_t*, const device bfloat*, const device bfloat*,
              int, int, int, device const q4n_act*, thread const int*, int, int,
              uint, threadgroup ushort4*, threadgroup bfloat2*, thread float*) {}
        };

        template <int BITS, int T, int MAX_G = 4>
        inline void q4n_rows_wtg_t(
            int gs, const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, device const q4n_act* x, thread const int* xoff, int k0, int k1,
            uint lane, threadgroup ushort4* w_tg, threadgroup bfloat2* sb_tg, thread float* result) {
          constexpr int G = (T <= MAX_G) ? T : MAX_G;
          constexpr int full = (T / G) * G;
          constexpr int rem = T - full;
          Q4N_UNROLL for (int t0 = 0; t0 < full; t0 += G) {
            q4n_rows_wtg_pass<BITS, G>(gs, w, scales, biases, K, row0, rows, x, xoff + t0, k0, k1,
                lane, w_tg, sb_tg, result + t0 * 4);
          }
          Q4NRowsWTGTail<BITS, rem>::run(gs, w, scales, biases, K, row0, rows, x, xoff + full, k0, k1,
              lane, w_tg, sb_tg, result + full * 4);
        }
        #endif

        template <int T, int MAX_G = 4, typename XP>
        inline void q4n_rows_any_t(
            int bits, int gs, const device uint8_t* w, const device bfloat* scales,
            const device bfloat* biases, int K, int row0, int rows, XP x, thread const int* xoff,
            int k0, int k1, uint lane, thread float* result) {
          if (bits == 8 && gs == 64) {
            q4n_rows_t<8, 64, T, MAX_G>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          } else if (bits == 8 && gs == 128) {
            q4n_rows_t<8, 128, T, MAX_G>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          } else if (bits == 8 && gs == 32) {
            q4n_rows_t<8, 32, T, MAX_G>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          } else if (bits == 6 && gs == 64) {
            q4n_rows_t<6, 64, T, MAX_G>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          } else if (bits == 6 && gs == 128) {
            q4n_rows_t<6, 128, T, MAX_G>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          } else if (bits == 6 && gs == 32) {
            q4n_rows_t<6, 32, T, MAX_G>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          } else if (bits == 5 && gs == 64) {
            q4n_rows_t<5, 64, T, MAX_G>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          } else if (bits == 5 && gs == 128) {
            q4n_rows_t<5, 128, T, MAX_G>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          } else if (bits == 5 && gs == 32) {
            q4n_rows_t<5, 32, T, MAX_G>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          } else if (bits == 4 && gs == 64) {
            if (((k1 - k0) & 511) == 0) {
              q4n_rows_t<4, 64, T, MAX_G, 2>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
            } else {
              q4n_rows_t<4, 64, T, MAX_G, 1>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
            }
          } else if (bits == 4 && gs == 128) {
            if (((k1 - k0) & 511) == 0) {
              q4n_rows_t<4, 128, T, MAX_G, 2>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
            } else {
              q4n_rows_t<4, 128, T, MAX_G, 1>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
            }
          } else if (bits == 4 && gs == 32) {
            if (((k1 - k0) & 511) == 0) {
              q4n_rows_t<4, 32, T, MAX_G, 2>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
            } else {
              q4n_rows_t<4, 32, T, MAX_G, 1>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
            }
          } else if (bits == 3 && gs == 64) {
            if (((k1 - k0) & 511) == 0) {
              q4n_rows_t<3, 64, T, MAX_G, 2>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
            } else {
              q4n_rows_t<3, 64, T, MAX_G, 1>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
            }
          } else if (bits == 3 && gs == 128) {
            if (((k1 - k0) & 511) == 0) {
              q4n_rows_t<3, 128, T, MAX_G, 2>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
            } else {
              q4n_rows_t<3, 128, T, MAX_G, 1>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
            }
          } else if (bits == 3 && gs == 32) {
            if (((k1 - k0) & 511) == 0) {
              q4n_rows_t<3, 32, T, MAX_G, 2>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
            } else {
              q4n_rows_t<3, 32, T, MAX_G, 1>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
            }
          }
        }

        #if !defined(Q4N_F32) || !Q4N_F32
        template <int T, int MAX_G = 4>
        inline void q4n_rows_wtg_any_t(
            int bits, int gs, const device uint8_t* w, const device bfloat* scales,
            const device bfloat* biases, int K, int row0, int rows, device const q4n_act* x,
            thread const int* xoff, int k0, int k1, uint lane,
            threadgroup ushort4* w_tg, threadgroup bfloat2* sb_tg, thread float* result) {
          if (bits == 4 && ((k0 & 511) == 0) && (((k1 - k0) & 511) == 0)) {
            q4n_rows_wtg_t<4, T, MAX_G>(gs, w, scales, biases, K, row0, rows, x, xoff, k0, k1,
                lane, w_tg, sb_tg, result);
          } else if (bits == 3 && ((k0 & 511) == 0) && (((k1 - k0) & 511) == 0)) {
            q4n_rows_wtg_t<3, T, MAX_G>(gs, w, scales, biases, K, row0, rows, x, xoff, k0, k1,
                lane, w_tg, sb_tg, result);
          } else {
            q4n_rows_any_t<T, MAX_G>(bits, gs, w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          }
        }
        #endif

        #if Q4N_EXPERT_FP16 != 0
        // Multi-row Q4N_EXPERT_FP16 helpers: each packed weight word is loaded
        // and unpacked ONCE and multiplied across all G rows, preserving exact
        // bit-for-bit parity with single-row `q4n_qdot_exp_{8,4,3}bit`.
        template <int G>
        inline void q4n_qdot_exp_8bit_rows(
            const device uint8_t* w, const thread Q4NExpVec8* v, float scale, float bias,
            int r, thread float* result) {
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
          #if Q4N_EXPERT_FP16 == 1
          const float wf0 = float(d0 & 0xffu);
          const float wf1 = float((d0 >> 8) & 0xffu);
          const float wf2 = float((d0 >> 16) & 0xffu);
          const float wf3 = float(d0 >> 24);
          const q4n_exp_h4 w1 = q4n_exp_h4(as_type<uchar4>(d1));
          Q4N_UNROLL for (int t = 0; t < G; ++t) {
            float acc_f = v[t].xf[0] * wf0;
            q4n_exp_h2 acc_h = v[t].xh.xy * w1.xy;
            acc_f = fma(v[t].xf[1], wf1, acc_f);
            acc_h = fma(v[t].xh.zw, w1.zw, acc_h);
            acc_f = fma(v[t].xf[2], wf2, acc_f);
            acc_f = fma(v[t].xf[3], wf3, acc_f);
            const float acc = acc_f + (float(acc_h.x) + float(acc_h.y)) * v[t].xh_scale;
            result[t * 4 + r] += scale * acc + v[t].sum * bias;
          }
          #else
          const q4n_exp_h4 w0 = q4n_exp_h4(as_type<uchar4>(d0));
          const q4n_exp_h4 w1 = q4n_exp_h4(as_type<uchar4>(d1));
          Q4N_UNROLL for (int t = 0; t < G; ++t) {
            q4n_exp_h2 acc0 = v[t].xh0.xy * w0.xy;
            q4n_exp_h2 acc1 = v[t].xh0.zw * w0.zw;
            acc0 = fma(v[t].xh1.xy, w1.xy, acc0);
            acc1 = fma(v[t].xh1.zw, w1.zw, acc1);
            const q4n_exp_h2 acc_h = acc0 + acc1;
            const float acc = (float(acc_h.x) + float(acc_h.y)) * v[t].xh_scale;
            result[t * 4 + r] += scale * acc + v[t].sum * bias;
          }
          #endif
        }

        template <int G>
        inline void q4n_qdot_exp_4bit_rows(
            const device uint8_t* w, const thread Q4NExpVec4* v, float scale, float bias,
            int r, thread float* result) {
          const device uint32_t* ws = (const device uint32_t*)w;
          #if Q4N_EXPERT_FP16 == 1
          const uint32_t d0 = ws[0];
          const uchar4 d1 = as_type<uchar4>(ws[1]);
          const uint16_t lo0 = uint16_t(d0);
          const uint16_t hi0 = uint16_t(d0 >> 16);
          const float wf0 = float(lo0 & 0x000fu), wf1 = float(lo0 & 0x00f0u);
          const float wf2 = float(lo0 & 0x0f00u), wf3 = float(lo0 & 0xf000u);
          const float wf4 = float(hi0 & 0x000fu), wf5 = float(hi0 & 0x00f0u);
          const float wf6 = float(hi0 & 0x0f00u), wf7 = float(hi0 & 0xf000u);
          const q4n_exp_h4 w1_even = q4n_exp_h4(d1 & uchar4(0x0fu));
          const q4n_exp_h4 w1_odd = q4n_exp_h4(d1 >> uchar4(4));
          Q4N_UNROLL for (int t = 0; t < G; ++t) {
            float acc_f0 = v[t].xf[0] * wf0;
            q4n_exp_h2 acc_h0 = v[t].xh_even.xy * w1_even.xy;
            acc_f0 = fma(v[t].xf[1], wf1, acc_f0);
            q4n_exp_h2 acc_h1 = v[t].xh_odd.xy * w1_odd.xy;
            acc_f0 = fma(v[t].xf[2], wf2, acc_f0);
            acc_h0 = fma(v[t].xh_even.zw, w1_even.zw, acc_h0);
            acc_f0 = fma(v[t].xf[3], wf3, acc_f0);
            acc_h1 = fma(v[t].xh_odd.zw, w1_odd.zw, acc_h1);
            float acc_f1 = v[t].xf[4] * wf4;
            acc_f1 = fma(v[t].xf[5], wf5, acc_f1);
            acc_f1 = fma(v[t].xf[6], wf6, acc_f1);
            acc_f1 = fma(v[t].xf[7], wf7, acc_f1);
            const q4n_exp_h2 acc_h = acc_h0 + acc_h1;
            const float acc = (acc_f0 + acc_f1) + (float(acc_h.x) + float(acc_h.y)) * v[t].xh_scale;
            result[t * 4 + r] += scale * acc + v[t].sum * bias;
          }
          #else
          const uchar4 d0 = as_type<uchar4>(ws[0]);
          const uchar4 d1 = as_type<uchar4>(ws[1]);
          const q4n_exp_h4 w0_even = q4n_exp_h4(d0 & uchar4(0x0fu));
          const q4n_exp_h4 w0_odd = q4n_exp_h4(d0 >> uchar4(4));
          const q4n_exp_h4 w1_even = q4n_exp_h4(d1 & uchar4(0x0fu));
          const q4n_exp_h4 w1_odd = q4n_exp_h4(d1 >> uchar4(4));
          Q4N_UNROLL for (int t = 0; t < G; ++t) {
            q4n_exp_h2 acc0 = v[t].xh_even0.xy * w0_even.xy;
            q4n_exp_h2 acc1 = v[t].xh_odd0.xy * w0_odd.xy;
            acc0 = fma(v[t].xh_even0.zw, w0_even.zw, acc0);
            acc1 = fma(v[t].xh_odd0.zw, w0_odd.zw, acc1);
            acc0 = fma(v[t].xh_even1.xy, w1_even.xy, acc0);
            acc1 = fma(v[t].xh_odd1.xy, w1_odd.xy, acc1);
            acc0 = fma(v[t].xh_even1.zw, w1_even.zw, acc0);
            acc1 = fma(v[t].xh_odd1.zw, w1_odd.zw, acc1);
            const q4n_exp_h2 acc_h = acc0 + acc1;
            const float acc = (float(acc_h.x) + float(acc_h.y)) * v[t].xh_scale;
            result[t * 4 + r] += scale * acc + v[t].sum * bias;
          }
          #endif
        }

        template <int G>
        inline void q4n_qdot_exp_3bit_rows(
            const device uint8_t* w, const thread Q4NExpVec3* v, float scale, float bias,
            int r, thread float* result) {
          uint16_t u0, u1, u2;
          q4n_load_u16x3(w, u0, u1, u2);
          #if Q4N_EXPERT_FP16 == 1
          const ushort u1s = u1 >> 8;
          const ushort u2s = u2 >> 10;
          const float wf0 = float(u0 & 0x0007u), wf1 = float(u0 & 0x0038u);
          const float wf2 = float(u0 & 0x01c0u), wf3 = float(u0 & 0x0e00u);
          const float wf4 = float(u0 & 0x7000u), wf5 = float((u0 >> 15) | ((u1 & 0x0003u) << 1));
          const float wf6 = float(u1 & 0x001cu), wf7 = float(u1 & 0x00e0u);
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
          Q4N_UNROLL for (int t = 0; t < G; ++t) {
            float acc_f0 = v[t].xf[0] * wf0;
            q4n_exp_h2 acc_h0 = v[t].xh_a.xy * w4;
            acc_f0 = fma(v[t].xf[1], wf1, acc_f0);
            q4n_exp_h2 acc_h1 = v[t].xh_a.zw * w5;
            acc_f0 = fma(v[t].xf[2], wf2, acc_f0);
            acc_h0 = fma(v[t].xh_b.xy, w6, acc_h0);
            acc_f0 = fma(v[t].xf[3], wf3, acc_f0);
            acc_h1 = fma(v[t].xh_b.zw, w7, acc_h1);
            float acc_f1 = v[t].xf[4] * wf4;
            acc_f1 = fma(v[t].xf[5], wf5, acc_f1);
            acc_f1 = fma(v[t].xf[6], wf6, acc_f1);
            acc_f1 = fma(v[t].xf[7], wf7, acc_f1);
            const q4n_exp_h2 acc_h = acc_h0 + acc_h1;
            const float acc = (acc_f0 + acc_f1) + (float(acc_h.x) + float(acc_h.y)) * v[t].xh_scale;
            result[t * 4 + r] += scale * acc + v[t].sum * bias;
          }
          #else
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
          Q4N_UNROLL for (int t = 0; t < G; ++t) {
            q4n_exp_h2 acc0 = v[t].xh0.xy * w0;
            q4n_exp_h2 acc1 = v[t].xh0.zw * w1;
            acc0 = fma(v[t].xh1.xy, w2, acc0);
            acc1 = fma(v[t].xh1.zw, w3, acc1);
            acc0 = fma(v[t].xh2.xy, w4, acc0);
            acc1 = fma(v[t].xh2.zw, w5, acc1);
            acc0 = fma(v[t].xh3.xy, w6, acc0);
            acc1 = fma(v[t].xh3.zw, w7, acc1);
            const q4n_exp_h2 acc_h = acc0 + acc1;
            const float acc = (float(acc_h.x) + float(acc_h.y)) * v[t].xh_scale;
            result[t * 4 + r] += scale * acc + v[t].sum * bias;
          }
          #endif
        }

        template <int GS, int G, typename XP>
        inline void q4n_rows_exp_8bit_pass(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, XP x, thread const int* xoff, int k0, int k1, uint lane,
            thread float* result) {
          constexpr int scale_step = GS / 8;
          const int in_vec_size_w = K;
          const int in_vec_size_g = K / GS;
          int off_w[4];
          int off_g[4];
          Q4N_UNROLL for (int r = 0; r < 4; ++r) {
            const int row = min(row0 + r, rows - 1);
            off_w[r] = row * in_vec_size_w;
            off_g[r] = row * in_vec_size_g;
          }
          const device uint8_t* ws = w + k0 + lane * 8;
          const device bfloat* sc = scales + k0 / GS + lane / scale_step;
          const device bfloat* bi = biases + k0 / GS + lane / scale_step;
          const int xs0 = k0 + int(lane) * 8;
          for (int k = k0; k < k1; k += 256) {
            Q4NExpVec8 v[G];
            Q4N_UNROLL for (int t = 0; t < G; ++t) {
              v[t] = q4n_load_exp_8bit(x + (xoff[t] + xs0 + (k - k0)));
            }
            Q4N_UNROLL for (int r = 0; r < 4; ++r) {
              q4n_qdot_exp_8bit_rows<G>(
                  ws + off_w[r], v, float(sc[off_g[r]]), float(bi[off_g[r]]), r, result);
            }
            ws += 256;
            sc += 256 / GS;
            bi += 256 / GS;
          }
        }

        template <int GS, int G, typename XP>
        inline void q4n_rows_exp_4bit_pass(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, XP x, thread const int* xoff, int k0, int k1, uint lane,
            thread float* result) {
          constexpr int scale_step = GS / 16;
          const int in_vec_size_w = K / 2;
          const int in_vec_size_g = K / GS;
          int off_w[4];
          int off_g[4];
          Q4N_UNROLL for (int r = 0; r < 4; ++r) {
            const int row = min(row0 + r, rows - 1);
            off_w[r] = row * in_vec_size_w;
            off_g[r] = row * in_vec_size_g;
          }
          const device uint8_t* ws = w + (k0 / 2) + lane * 8;
          const device bfloat* sc = scales + k0 / GS + lane / scale_step;
          const device bfloat* bi = biases + k0 / GS + lane / scale_step;
          const int xs0 = k0 + int(lane) * 16;
          for (int k = k0; k < k1; k += 512) {
            Q4NExpVec4 v[G];
            Q4N_UNROLL for (int t = 0; t < G; ++t) {
              v[t] = q4n_load_exp_4bit(x + (xoff[t] + xs0 + (k - k0)));
            }
            Q4N_UNROLL for (int r = 0; r < 4; ++r) {
              q4n_qdot_exp_4bit_rows<G>(
                  ws + off_w[r], v, float(sc[off_g[r]]), float(bi[off_g[r]]), r, result);
            }
            ws += 256;
            sc += 512 / GS;
            bi += 512 / GS;
          }
        }

        template <int GS, int G, typename XP>
        inline void q4n_rows_exp_3bit_pass(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, XP x, thread const int* xoff, int k0, int k1, uint lane,
            thread float* result) {
          constexpr int scale_step = GS / 16;
          const int in_vec_size_w = (K / 8) * 3;
          const int in_vec_size_g = K / GS;
          int off_w[4];
          int off_g[4];
          Q4N_UNROLL for (int r = 0; r < 4; ++r) {
            const int row = min(row0 + r, rows - 1);
            off_w[r] = row * in_vec_size_w;
            off_g[r] = row * in_vec_size_g;
          }
          const device uint8_t* ws = w + (k0 / 8) * 3 + lane * 6;
          const device bfloat* sc = scales + k0 / GS + lane / scale_step;
          const device bfloat* bi = biases + k0 / GS + lane / scale_step;
          const int xs0 = k0 + int(lane) * 16;
          for (int k = k0; k < k1; k += 512) {
            Q4NExpVec3 v[G];
            Q4N_UNROLL for (int t = 0; t < G; ++t) {
              v[t] = q4n_load_exp_3bit(x + (xoff[t] + xs0 + (k - k0)));
            }
            Q4N_UNROLL for (int r = 0; r < 4; ++r) {
              q4n_qdot_exp_3bit_rows<G>(
                  ws + off_w[r], v, float(sc[off_g[r]]), float(bi[off_g[r]]), r, result);
            }
            ws += 192;
            sc += 512 / GS;
            bi += 512 / GS;
          }
        }

        template <int BITS, int GS, int G, typename XP>
        inline void q4n_rows_exp_dispatch(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, XP x, thread const int* xoff, int k0, int k1, uint lane,
            thread float* result) {
          if (BITS == 8) {
            q4n_rows_exp_8bit_pass<GS, G>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          } else if (BITS == 4) {
            q4n_rows_exp_4bit_pass<GS, G>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          } else {
            q4n_rows_exp_3bit_pass<GS, G>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          }
        }

        template <int BITS, int GS, int REM, typename XP>
        struct Q4NRowsExpTail {
          static inline void run(
              const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
              int K, int row0, int rows, XP x, thread const int* xoff, int k0, int k1, uint lane,
              thread float* result) {
            q4n_rows_exp_dispatch<BITS, GS, REM>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          }
        };

        template <int BITS, int GS, typename XP>
        struct Q4NRowsExpTail<BITS, GS, 0, XP> {
          static inline void run(
              const device uint8_t*, const device bfloat*, const device bfloat*,
              int, int, int, XP, thread const int*, int, int, uint, thread float*) {}
        };

        template <int BITS, int GS, int T, int MAX_G = 4, typename XP>
        inline void q4n_rows_exp_t(
            const device uint8_t* w, const device bfloat* scales, const device bfloat* biases,
            int K, int row0, int rows, XP x, thread const int* xoff, int k0, int k1, uint lane,
            thread float* result) {
          constexpr int limit = (BITS == 8) ? MAX_G : ((MAX_G < 2) ? MAX_G : 2);
          constexpr int G = (T <= limit) ? T : limit;
          constexpr int full = (T / G) * G;
          constexpr int rem = T - full;
          Q4N_UNROLL for (int t0 = 0; t0 < full; t0 += G) {
            q4n_rows_exp_dispatch<BITS, GS, G>(
                w, scales, biases, K, row0, rows, x, xoff + t0, k0, k1, lane, result + t0 * 4);
          }
          Q4NRowsExpTail<BITS, GS, rem, XP>::run(
              w, scales, biases, K, row0, rows, x, xoff + full, k0, k1, lane, result + full * 4);
        }

        template <int BITS, int T, int MAX_G = 4, typename XP>
        inline void q4n_rows_exp_any_t(
            int gs, const device uint8_t* w, const device bfloat* scales,
            const device bfloat* biases, int K, int row0, int rows, XP x, thread const int* xoff,
            int k0, int k1, uint lane, thread float* result) {
          if (gs == 128) {
            q4n_rows_exp_t<BITS, 128, T, MAX_G>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          } else if (gs == 64) {
            q4n_rows_exp_t<BITS, 64, T, MAX_G>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          } else if (gs == 32) {
            q4n_rows_exp_t<BITS, 32, T, MAX_G>(w, scales, biases, K, row0, rows, x, xoff, k0, k1, lane, result);
          }
        }
        #endif

        // q4n_in_rows for T rows.
        template <int T, typename XP>
        inline void q4n_in_rows_t(
            constant Q4NParams& p, const device uint8_t* w0, const device bfloat* s0,
            const device bfloat* b0, const device uint8_t* w1, const device bfloat* s1,
            const device bfloat* b1, const device uint8_t* w2, const device bfloat* s2,
            const device bfloat* b2, const device uint8_t* w3, const device bfloat* s3,
            const device bfloat* b3, int row0, XP x, thread const int* xoff, uint lane, thread float* res) {
          if (row0 < p.inSplit1) {
            q4n_rows_any_t<T>(FC_A_BITS, FC_A_GS, w0, s0, b0, p.D, row0, p.inSplit1, x, xoff, 0, p.D, lane, res);
          } else if (row0 < p.inSplit2) {
            q4n_rows_any_t<T>(FC_B_BITS, FC_B_GS, w1, s1, b1, p.D, row0 - p.inSplit1, p.inSplit2 - p.inSplit1,
                x, xoff, 0, p.D, lane, res);
          } else if (row0 < p.inSplit3) {
            q4n_rows_any_t<T>(FC_C_BITS, FC_C_GS, w2, s2, b2, p.D, row0 - p.inSplit2, p.inSplit3 - p.inSplit2,
                x, xoff, 0, p.D, lane, res);
          } else {
            q4n_rows_any_t<T>(FC_D_BITS, FC_D_GS, w3, s3, b3, p.D, row0 - p.inSplit3, p.inRows - p.inSplit3,
                x, xoff, 0, p.D, lane, res);
          }
        }

        #if !defined(Q4N_F32) || !Q4N_F32
        // Uniform 3/4-bit 1-row-per-SG threadgroup-staged q4n_in_rows for T >= 3.
        template <int BITS, int T>
        inline void q4n_in_rows_xtg_1r_t(
            constant Q4NParams& p, const device uint8_t* w0, const device bfloat* s0,
            const device bfloat* b0, const device uint8_t* w1, const device bfloat* s1,
            const device bfloat* b1, const device uint8_t* w2, const device bfloat* s2,
            const device bfloat* b2, const device uint8_t* w3, const device bfloat* s3,
            const device bfloat* b3, int row, device const q4n_act* x, thread const int* xoff,
            uint lane, int sgInGroup, int nsgInGroup,
            threadgroup ushort4* x_tg, threadgroup float* sm_tg, thread float* res) {
          const device uint8_t* wp;
          const device bfloat* sp;
          const device bfloat* bp;
          int localRow;
          int localRows;
          int gs;
          if (row < p.inSplit1) {
            wp = w0; sp = s0; bp = b0; localRow = row; localRows = p.inSplit1; gs = FC_A_GS;
          } else if (row < p.inSplit2) {
            wp = w1; sp = s1; bp = b1; localRow = row - p.inSplit1; localRows = p.inSplit2 - p.inSplit1; gs = FC_B_GS;
          } else if (row < p.inSplit3) {
            wp = w2; sp = s2; bp = b2; localRow = row - p.inSplit2; localRows = p.inSplit3 - p.inSplit2; gs = FC_C_GS;
          } else {
            wp = w3; sp = s3; bp = b3; localRow = row - p.inSplit3; localRows = p.inRows - p.inSplit3; gs = FC_D_GS;
          }
          q4n_rows_xtg_1r_t<BITS, T>(gs, wp, sp, bp, p.D, localRow, localRows, x, xoff, 0, p.D,
              lane, sgInGroup, nsgInGroup, row < p.inRows, x_tg, sm_tg, res);
        }

        // Mixed-bit fallback q4n_in_rows for T >= 3 rows (per-SG w_tg for 3/4-bit parts).
        template <int T>
        inline void q4n_in_rows_wtg_t(
            constant Q4NParams& p, const device uint8_t* w0, const device bfloat* s0,
            const device bfloat* b0, const device uint8_t* w1, const device bfloat* s1,
            const device bfloat* b1, const device uint8_t* w2, const device bfloat* s2,
            const device bfloat* b2, const device uint8_t* w3, const device bfloat* s3,
            const device bfloat* b3, int row0, device const q4n_act* x, thread const int* xoff,
            uint lane, threadgroup ushort4* w_tg, threadgroup bfloat2* sb_tg, thread float* res) {
          if (row0 < p.inSplit1) {
            q4n_rows_wtg_any_t<T>(FC_A_BITS, FC_A_GS, w0, s0, b0, p.D, row0, p.inSplit1,
                x, xoff, 0, p.D, lane, w_tg, sb_tg, res);
          } else if (row0 < p.inSplit2) {
            q4n_rows_wtg_any_t<T>(FC_B_BITS, FC_B_GS, w1, s1, b1, p.D, row0 - p.inSplit1, p.inSplit2 - p.inSplit1,
                x, xoff, 0, p.D, lane, w_tg, sb_tg, res);
          } else if (row0 < p.inSplit3) {
            q4n_rows_wtg_any_t<T>(FC_C_BITS, FC_C_GS, w2, s2, b2, p.D, row0 - p.inSplit2, p.inSplit3 - p.inSplit2,
                x, xoff, 0, p.D, lane, w_tg, sb_tg, res);
          } else {
            q4n_rows_wtg_any_t<T>(FC_D_BITS, FC_D_GS, w3, s3, b3, p.D, row0 - p.inSplit3, p.inRows - p.inSplit3,
                x, xoff, 0, p.D, lane, w_tg, sb_tg, res);
          }
        }
        #endif

        // q4n_stream_norms, threadgroup (stream, row).
        kernel void q4n_stream_norms_rows(
            device const q4n_act* H [[buffer(0)]],
            device const bfloat* normW [[buffer(1)]],
            device q4n_act* nOut [[buffer(2)]],
            constant Q4NParams& p [[buffer(3)]],
            uint2 tgp [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint2 tgDims [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float part[32];
          threadgroup float invShared;
          const uint tgSize = tgDims.x;
          const int D = p.D;
          const int s = int(tgp.x);
          H += long(tgp.y) * p.S * D;
          nOut += long(tgp.y) * p.S * D;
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

        template <int T>
        inline void q4n_mixer_down_rows_t(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device q4n_act* low, constant Q4NParams& p,
            device const uint8_t* w2, device const bfloat* sc2, device const bfloat* bi2,
            uint tg, uint tid, uint tgSize, uint sg, uint lane, threadgroup float* red,
            threadgroup ushort4* w_tg, threadgroup bfloat2* sb_tg) {
          const int nsg = int(tgSize) / 32;
          const int K = p.S * p.D;
          const int kper = K / 8;
          const int ks = int(sg) % 8;
          const int groups = nsg / 8;
          const int row0 = (int(tg) * groups + int(sg) / 8) * 4;
          int xoff[T];
          float res[T * 4];
          Q4N_UNROLL for (int t = 0; t < T; ++t) xoff[t] = t * K;
          Q4N_UNROLL for (int i = 0; i < T * 4; ++i) res[i] = 0.0f;
          #if !defined(Q4N_F32) || !Q4N_F32
          if (w_tg != nullptr && nsg <= 8) {
            threadgroup ushort4* wsg = w_tg + int(sg) * 128;
            threadgroup bfloat2* sbsg = sb_tg + int(sg) * 128;
            if (row0 < p.mixSplit) {
              q4n_rows_wtg_any_t<T>(FC_A_BITS, FC_A_GS, w, sc, bi, K, row0, p.mixSplit, x, xoff, ks * kper,
                  (ks + 1) * kper, lane, wsg, sbsg, res);
            } else {
              q4n_rows_wtg_any_t<T>(FC_B_BITS, FC_B_GS, w2, sc2, bi2, K, row0 - p.mixSplit, p.mixRows - p.mixSplit,
                  x, xoff, ks * kper, (ks + 1) * kper, lane, wsg, sbsg, res);
            }
          } else
          #endif
          if (row0 < p.mixSplit) {
            q4n_rows_any_t<T>(FC_A_BITS, FC_A_GS, w, sc, bi, K, row0, p.mixSplit, x, xoff, ks * kper,
                (ks + 1) * kper, lane, res);
          } else {
            q4n_rows_any_t<T>(FC_B_BITS, FC_B_GS, w2, sc2, bi2, K, row0 - p.mixSplit, p.mixRows - p.mixSplit,
                x, xoff, ks * kper, (ks + 1) * kper, lane, res);
          }
          Q4N_UNROLL for (int r = 0; r < 4; ++r) {
            Q4N_UNROLL for (int t = 0; t < T; ++t) {
              float v = simd_sum(res[t * 4 + r]);
              if (lane == 0) red[(t * 32 + int(sg)) * 4 + r] = v;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (int(tid) < groups * 4 * T) {
            const int t = int(tid) / (groups * 4);
            const int rg = (int(tid) % (groups * 4)) / 4;
            const int r = int(tid) % 4;
            float v = 0.0f;
            for (int k = 0; k < 8; ++k) v += red[(t * 32 + rg * 8 + k) * 4 + r];
            const int row = (int(tg) * groups + rg) * 4 + r;
            device q4n_act* lowT = low + t * p.mixRows;
            if (row < p.L) {
              const q4n_act a = q4n_act(float(q4n_act(v)) / float(p.S));
              const q4n_act sgm = q4n_act(q4n_sigmoid(float(a)));
              lowT[row] = q4n_act(float(a) * float(sgm));
            } else if (row < p.mixRows) {
              lowT[row] = q4n_act(v);
            }
          }
        }

        #if !defined(Q4N_F32) || !Q4N_F32
        // 1-row-per-SG threadgroup-staged `q4n_mixer_down_rows` for uniform
        // 3/4-bit `T >= 3` (`TG = 256`, 8 rows/TG sharing one 4.5 KB `x_tg`,
        // `maxTG = 1024`). Reduces each of the 8 `kper` splits with `simd_sum`
        // in exact left-to-right order (`0 bit diffs` vs 8-SG split-K).
        template <int BITS, int T>
        inline void q4n_mixer_down_rows_1r_t(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device q4n_act* low, constant Q4NParams& p,
            device const uint8_t* w2, device const bfloat* sc2, device const bfloat* bi2,
            uint tg, uint sg, uint lane, threadgroup ushort4* x_tg, threadgroup float* sm_tg) {
          const int K = p.S * p.D;
          const int kper = K / 8;
          const int row = int(tg) * 8 + int(sg);
          const bool active = row < p.mixRows;
          const device uint8_t* wp;
          const device bfloat* sp;
          const device bfloat* bp;
          int localRow;
          int localRows;
          int gs;
          if (row < p.mixSplit) {
            wp = w; sp = sc; bp = bi; localRow = row; localRows = p.mixSplit; gs = FC_A_GS;
          } else {
            wp = w2; sp = sc2; bp = bi2; localRow = row - p.mixSplit; localRows = p.mixRows - p.mixSplit; gs = FC_B_GS;
          }
          int xoff[T];
          float total[T];
          Q4N_UNROLL for (int t = 0; t < T; ++t) { xoff[t] = t * K; total[t] = 0.0f; }
          for (int ks = 0; ks < 8; ++ks) {
            float partial[T];
            Q4N_UNROLL for (int t = 0; t < T; ++t) partial[t] = 0.0f;
            q4n_rows_xtg_1r_t<BITS, T>(gs, wp, sp, bp, K, localRow, localRows, x, xoff,
                ks * kper, (ks + 1) * kper, lane, int(sg), 8, active, x_tg, sm_tg, partial);
            Q4N_UNROLL for (int t = 0; t < T; ++t) {
              total[t] += simd_sum(partial[t]);
            }
          }
          if (!active || lane != 0) return;
          Q4N_UNROLL for (int t = 0; t < T; ++t) {
            const float v = total[t];
            device q4n_act* lowT = low + t * p.mixRows;
            if (row < p.L) {
              const q4n_act a = q4n_act(float(q4n_act(v)) / float(p.S));
              const q4n_act sgm = q4n_act(q4n_sigmoid(float(a)));
              lowT[row] = q4n_act(float(a) * float(sgm));
            } else {
              lowT[row] = q4n_act(v);
            }
          }
        }

        // Dedicated 1-row-per-SG entrypoint for uniform 3/4-bit `T >= 3`
        // (`TG = 256`, 8 rows/TG, `staticTG = 4.5 KB`, `maxTG = 1024`).
        kernel void q4n_mixer_down_rows_1r(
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
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup ushort4 x_tg[4 * 4 * 32];
          threadgroup float sm_tg[4 * 32];
          if (FC_A_BITS == 4) {
            #define Q4N_CALL(T) q4n_mixer_down_rows_1r_t<4, T>(x, w, sc, bi, low, p, w2, sc2, bi2, tg, sg, lane, x_tg, sm_tg)
            Q4N_ROWS_GE3(Q4N_CALL)
            #undef Q4N_CALL
          } else {
            #define Q4N_CALL(T) q4n_mixer_down_rows_1r_t<3, T>(x, w, sc, bi, low, p, w2, sc2, bi2, tg, sg, lane, x_tg, sm_tg)
            Q4N_ROWS_GE3(Q4N_CALL)
            #undef Q4N_CALL
          }
        }
        #endif

        kernel void q4n_mixer_down_rows(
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
          threadgroup float red[8 * 32 * 4];
          #if !defined(Q4N_F32) || !Q4N_F32
          if (FC_ROWS >= 3 && (FC_A_BITS == 3 || FC_A_BITS == 4 || FC_B_BITS == 3 || FC_B_BITS == 4)) {
            threadgroup ushort4 w_tg[8 * 4 * 32];
            threadgroup bfloat2 sb_tg[8 * 4 * 32];
            #define Q4N_CALL(T) q4n_mixer_down_rows_t<T>(x, w, sc, bi, low, p, w2, sc2, bi2, tg, tid, tgSize, sg, lane, red, w_tg, sb_tg)
            Q4N_ROWS_GE3(Q4N_CALL)
            #undef Q4N_CALL
            return;
          }
          #endif
          #define Q4N_CALL(T) q4n_mixer_down_rows_t<T>(x, w, sc, bi, low, p, w2, sc2, bi2, tg, tid, tgSize, sg, lane, red, nullptr, nullptr)
          Q4N_ROWS(Q4N_CALL)
          #undef Q4N_CALL
        }

        #if !defined(Q4N_F32) || !Q4N_F32
        template <int BITS, int T>
        inline void q4n_mixer_up_rows_1r_t(
            device const q4n_act* low, device const q4n_act* n, device const uint8_t* w,
            device const bfloat* sc, device const bfloat* bi, device q4n_act* xOut, constant Q4NParams& p,
            uint tg, uint tid, uint sg, uint lane, threadgroup float* prod,
            threadgroup ushort4* x_tg, threadgroup float* sm_tg) {
          const int L = p.L, D = p.D, S = p.S;
          const int d0 = int(tg) * 4;
          const int s = int(sg) / 4;
          const int r = int(sg) % 4;
          int xoff[T];
          float res[T];
          Q4N_UNROLL for (int t = 0; t < T; ++t) { xoff[t] = t * p.mixRows; res[t] = 0.0f; }
          q4n_rows_xtg_1r_t<BITS, T>(FC_A_GS, w, sc, bi, L, s * D + d0 + r, S * D, low, xoff, 0, L, lane,
              int(sg), 4 * S, true, x_tg, sm_tg, res);
          Q4N_UNROLL for (int t = 0; t < T; ++t) {
            float v = simd_sum(res[t]);
            if (lane == 0) {
              q4n_act mix = q4n_act(q4n_sigmoid(float(q4n_act(v))));
              prod[(t * 8 + s) * 4 + r] = float(q4n_act(float(mix) * float(n[t * S * D + s * D + d0 + r])));
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (int(tid) < 4 * T) {
            const int t = int(tid) / 4;
            const int c = int(tid) % 4;
            q4n_act total = q4n_act(0.0f);
            for (int k = 0; k < S; ++k) total = q4n_act(float(total) + prod[(t * 8 + k) * 4 + c]);
            xOut[t * D + d0 + c] = q4n_act(float(total) * float(q4n_act(1.0f / float(S))));
          }
        }

        // Dedicated 1-row-per-SG threadgroup-staged entrypoint for 3/4-bit `T >= 3`
        // (`TG = 128 * S`, `maxTG = 1024`, zero fallback code).
        kernel void q4n_mixer_up_rows_1r(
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
          threadgroup float prod[8 * 8 * 4];
          threadgroup ushort4 x_tg[4 * 4 * 32];
          threadgroup float sm_tg[4 * 32];
          if (FC_A_BITS == 4) {
            #define Q4N_CALL(T) q4n_mixer_up_rows_1r_t<4, T>(low, n, w, sc, bi, xOut, p, tg, tid, sg, lane, prod, x_tg, sm_tg)
            Q4N_ROWS_GE3(Q4N_CALL)
            #undef Q4N_CALL
          } else {
            #define Q4N_CALL(T) q4n_mixer_up_rows_1r_t<3, T>(low, n, w, sc, bi, xOut, p, tg, tid, sg, lane, prod, x_tg, sm_tg)
            Q4N_ROWS_GE3(Q4N_CALL)
            #undef Q4N_CALL
          }
        }
        #endif

        template <int T>
        inline void q4n_mixer_up_rows_t(
            device const q4n_act* low, device const q4n_act* n, device const uint8_t* w,
            device const bfloat* sc, device const bfloat* bi, device q4n_act* xOut, constant Q4NParams& p,
            uint tg, uint tid, uint sg, uint lane, threadgroup float* prod) {
          const int L = p.L, D = p.D, S = p.S;
          const int d0 = int(tg) * 4;
          const int s = int(sg);
          int xoff[T];
          float res[T * 4];
          Q4N_UNROLL for (int t = 0; t < T; ++t) xoff[t] = t * p.mixRows;
          Q4N_UNROLL for (int i = 0; i < T * 4; ++i) res[i] = 0.0f;
          q4n_rows_any_t<T>(FC_A_BITS, FC_A_GS, w, sc, bi, L, s * D + d0, S * D, low, xoff, 0, L, lane, res);
          Q4N_UNROLL for (int r = 0; r < 4; ++r) {
            Q4N_UNROLL for (int t = 0; t < T; ++t) {
              float v = simd_sum(res[t * 4 + r]);
              if (lane == 0) {
                q4n_act mix = q4n_act(q4n_sigmoid(float(q4n_act(v))));
                prod[(t * 8 + s) * 4 + r] = float(q4n_act(float(mix) * float(n[t * S * D + s * D + d0 + r])));
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (int(tid) < 4 * T) {
            const int t = int(tid) / 4;
            const int c = int(tid) % 4;
            q4n_act total = q4n_act(0.0f);
            for (int k = 0; k < S; ++k) total = q4n_act(float(total) + prod[(t * 8 + k) * 4 + c]);
            xOut[t * D + d0 + c] = q4n_act(float(total) * float(q4n_act(1.0f / float(S))));
          }
        }

        kernel void q4n_mixer_up_rows(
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
          threadgroup float prod[8 * 8 * 4];
          #define Q4N_CALL(T) q4n_mixer_up_rows_t<T>(low, n, w, sc, bi, xOut, p, tg, tid, sg, lane, prod)
          Q4N_ROWS(Q4N_CALL)
          #undef Q4N_CALL
        }

        // Shared epilogue for one output row of `q4n_gdn_in_rows`: lane 0
        // writes convolution outputs, z, beta, or decay for all T rows.
        template <int T, int STRIDE>
        inline void q4n_gdn_in_write_row(
            int row, int r, const thread float* res,
            device const bfloat* convW, device const q4n_act* convIn,
            device const bfloat* aLog, device const bfloat* dtBias, device q4n_act* convOut,
            device q4n_act* convStateOut, device q4n_act* zOut, device float* betaOut, device float* decayOut,
            device q4n_act* rawOut, constant Q4NParams& p) {
          if (row >= p.inRows) return;
          const int C = p.convC;
          if (row < C) {
            const int c = row;
            if (p.ck == 4) {
              q4n_act h0 = convIn[0 * C + c];
              q4n_act h1 = convIn[1 * C + c];
              q4n_act h2 = convIn[2 * C + c];
              const float w0 = float(convW[c * 4 + 0]);
              const float w1c = float(convW[c * 4 + 1]);
              const float w2c = float(convW[c * 4 + 2]);
              const float w3c = float(convW[c * 4 + 3]);
              Q4N_UNROLL for (int t = 0; t < T; ++t) {
                const q4n_act h3 = q4n_act(res[t * STRIDE + r]);
                rawOut[t * C + c] = h3;
                float acc = float(h0) * w0;
                acc = acc + float(h1) * w1c;
                acc = acc + float(h2) * w2c;
                acc = acc + float(h3) * w3c;
                float rounded = float(q4n_act(acc));
                convOut[t * C + c] = q4n_act(rounded * q4n_sigmoid_gdn(rounded));
                h0 = h1;
                h1 = h2;
                h2 = h3;
              }
              convStateOut[0 * C + c] = h0;
              convStateOut[1 * C + c] = h1;
              convStateOut[2 * C + c] = h2;
            } else {
              const int km1 = p.ck - 1;
              Q4N_UNROLL for (int t = 0; t < T; ++t) rawOut[t * C + c] = q4n_act(res[t * STRIDE + r]);
              Q4N_UNROLL for (int t = 0; t < T; ++t) {
                float acc = 0.0f;
                for (int tap = 0; tap < p.ck; ++tap) {
                  const int idx = t + tap;
                  const q4n_act hv = idx < km1 ? convIn[idx * C + c] : rawOut[(idx - km1) * C + c];
                  const float wv = float(convW[c * p.ck + tap]);
                  acc = (tap == 0) ? (float(hv) * wv) : (acc + float(hv) * wv);
                }
                float rounded = float(q4n_act(acc));
                convOut[t * C + c] = q4n_act(rounded * q4n_sigmoid_gdn(rounded));
              }
              for (int j = 0; j < km1; ++j) {
                const int idx = T + j;
                convStateOut[j * C + c] = idx < km1 ? convIn[idx * C + c] : rawOut[(idx - km1) * C + c];
              }
            }
          } else if (row < C + p.vDim) {
            Q4N_UNROLL for (int t = 0; t < T; ++t) zOut[t * p.vDim + row - C] = q4n_act(res[t * STRIDE + r]);
          } else if (row < C + p.vDim + p.Hv) {
            const int h = row - C - p.vDim;
            Q4N_UNROLL for (int t = 0; t < T; ++t) {
              const q4n_act v = q4n_act(res[t * STRIDE + r]);
              betaOut[t * p.Hv + h] = float(q4n_act(q4n_sigmoid_gdn(float(v))));
            }
          } else {
            const int h = row - C - p.vDim - p.Hv;
            Q4N_UNROLL for (int t = 0; t < T; ++t) {
              const q4n_act v = q4n_act(res[t * STRIDE + r]);
              float biased = float(v) + float(dtBias[h]);
              float sp = metal::max(biased, 0.0f) + q4n_log1p(metal::exp(-metal::abs(biased)));
              decayOut[t * p.Hv + h] = metal::exp(-metal::exp(float(aLog[h])) * sp);
            }
          }
        }

        #if !defined(Q4N_F32) || !Q4N_F32
        // 1-row-per-SG threadgroup-staged q4n_gdn_in_rows (`TG = 256`,
        // `maxTG = 1024`, 8 SGs share a single 4.5 KB `x_tg`).
        template <int BITS, int T>
        inline void q4n_gdn_in_rows_1r_t(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device const bfloat* convW, device const q4n_act* convIn,
            device const bfloat* aLog, device const bfloat* dtBias, device q4n_act* convOut,
            device q4n_act* convStateOut, device q4n_act* zOut, device float* betaOut, device float* decayOut,
            constant Q4NParams& p, device const uint8_t* w1, device const bfloat* sc1,
            device const bfloat* bi1, device const uint8_t* w2, device const bfloat* sc2,
            device const bfloat* bi2, device const uint8_t* w3, device const bfloat* sc3,
            device const bfloat* bi3, device q4n_act* rawOut, uint tg, uint tgSize, uint sg, uint lane,
            threadgroup ushort4* x_tg, threadgroup float* sm_tg) {
          const int nsg = int(tgSize) / 32;
          if (int(tg) * nsg >= p.inRows) return;
          const int row = int(tg) * nsg + int(sg);
          int xoff[T];
          float res[T];
          Q4N_UNROLL for (int t = 0; t < T; ++t) { xoff[t] = t * p.D; res[t] = 0.0f; }
          q4n_in_rows_xtg_1r_t<BITS, T>(p, w, sc, bi, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3, row,
              x, xoff, lane, int(sg), nsg, x_tg, sm_tg, res);
          if (row >= p.inRows) return;
          Q4N_UNROLL for (int t = 0; t < T; ++t) res[t] = simd_sum(res[t]);
          if (lane != 0) return;
          q4n_gdn_in_write_row<T, 1>(row, 0, res, convW, convIn, aLog, dtBias, convOut,
              convStateOut, zOut, betaOut, decayOut, rawOut, p);
        }

        // Dedicated 1-row-per-SG threadgroup-staged entrypoint for uniform
        // 3/4-bit `T >= 3` (`TG = 256`, `staticTG = 4.5 KB`, `maxTG = 1024`).
        kernel void q4n_gdn_in_rows_1r(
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
            device q4n_act* rawOut [[buffer(23)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tgSize [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup ushort4 x_tg[4 * 4 * 32];
          threadgroup float sm_tg[4 * 32];
          if (FC_A_BITS == 4) {
            #define Q4N_CALL(T) q4n_gdn_in_rows_1r_t<4, T>(x, w, sc, bi, convW, convIn, aLog, dtBias, convOut, \\
                convStateOut, zOut, betaOut, decayOut, p, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3, rawOut, tg, \\
                tgSize, sg, lane, x_tg, sm_tg)
            Q4N_ROWS_GE3(Q4N_CALL)
            #undef Q4N_CALL
          } else {
            #define Q4N_CALL(T) q4n_gdn_in_rows_1r_t<3, T>(x, w, sc, bi, convW, convIn, aLog, dtBias, convOut, \\
                convStateOut, zOut, betaOut, decayOut, p, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3, rawOut, tg, \\
                tgSize, sg, lane, x_tg, sm_tg)
            Q4N_ROWS_GE3(Q4N_CALL)
            #undef Q4N_CALL
          }
        }
        #endif

        // q4n_gdn_in for T rows: the convolution of row t reads the state
        // shifted by t rows and the rows before it; the state after the
        // last row is written. Each row's convolution output, z, beta and
        // decay go to its rows of the buffers, and its raw input to rawOut.
        template <int T>
        inline void q4n_gdn_in_rows_t(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device const bfloat* convW, device const q4n_act* convIn,
            device const bfloat* aLog, device const bfloat* dtBias, device q4n_act* convOut,
            device q4n_act* convStateOut, device q4n_act* zOut, device float* betaOut, device float* decayOut,
            constant Q4NParams& p, device const uint8_t* w1, device const bfloat* sc1,
            device const bfloat* bi1, device const uint8_t* w2, device const bfloat* sc2,
            device const bfloat* bi2, device const uint8_t* w3, device const bfloat* sc3,
            device const bfloat* bi3, device q4n_act* rawOut, uint tg, uint tgSize, uint sg, uint lane,
            threadgroup ushort4* w_tg, threadgroup bfloat2* sb_tg) {
          const int nsg = int(tgSize) / 32;
          const int row0 = (int(tg) * nsg + int(sg)) * 4;
          if (row0 >= p.inRows) return;
          int xoff[T];
          float res[T * 4];
          Q4N_UNROLL for (int t = 0; t < T; ++t) xoff[t] = t * p.D;
          Q4N_UNROLL for (int i = 0; i < T * 4; ++i) res[i] = 0.0f;
          #if !defined(Q4N_F32) || !Q4N_F32
          if (w_tg != nullptr && nsg <= 2) {
            q4n_in_rows_wtg_t<T>(p, w, sc, bi, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3, row0,
                x, xoff, lane, w_tg + int(sg) * 128, sb_tg + int(sg) * 128, res);
          } else
          #endif
          {
            q4n_in_rows_t<T>(p, w, sc, bi, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3, row0, x, xoff, lane, res);
          }
          // Every row's sums in place, so `res` is only indexed where unrolled.
          Q4N_UNROLL for (int r = 0; r < 4; ++r) {
            Q4N_UNROLL for (int t = 0; t < T; ++t) res[t * 4 + r] = simd_sum(res[t * 4 + r]);
          }
          if (lane != 0) return;
          for (int r = 0; r < 4; ++r) {
            q4n_gdn_in_write_row<T, 4>(row0 + r, r, res, convW, convIn, aLog, dtBias, convOut,
                convStateOut, zOut, betaOut, decayOut, rawOut, p);
          }
        }

        kernel void q4n_gdn_in_rows(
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
            device q4n_act* rawOut [[buffer(23)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tgSize [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          #if !defined(Q4N_F32) || !Q4N_F32
          if (FC_ROWS >= 3 && (FC_A_BITS == 3 || FC_A_BITS == 4 || FC_B_BITS == 3 || FC_B_BITS == 4
              || FC_C_BITS == 3 || FC_C_BITS == 4 || FC_D_BITS == 3 || FC_D_BITS == 4)) {
            threadgroup ushort4 w_tg[2 * 4 * 32];
            threadgroup bfloat2 sb_tg[2 * 4 * 32];
            #define Q4N_CALL(T) q4n_gdn_in_rows_t<T>(x, w, sc, bi, convW, convIn, aLog, dtBias, convOut, \\
                convStateOut, zOut, betaOut, decayOut, p, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3, rawOut, tg, \\
                tgSize, sg, lane, w_tg, sb_tg)
            Q4N_ROWS_GE3(Q4N_CALL)
            #undef Q4N_CALL
            return;
          }
          #endif
          #define Q4N_CALL(T) q4n_gdn_in_rows_t<T>(x, w, sc, bi, convW, convIn, aLog, dtBias, convOut, \\
              convStateOut, zOut, betaOut, decayOut, p, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3, rawOut, tg, \\
              tgSize, sg, lane, nullptr, nullptr)
          Q4N_ROWS(Q4N_CALL)
          #undef Q4N_CALL
        }

        // q4n_gdn_recurrence for T rows in order: first every row's q and k
        // norms, then the rule row after row with the state in registers,
        // each row's output kept in threadgroup memory, then the state after
        // the last row written and the rows' gated RMSNorms. A rollback
        // replays the rows it keeps with this kernel.
        template <int T>
        inline void q4n_gdn_recurrence_rows_t(
            device const q4n_act* conv, device const float* beta, device const float* decay,
            device const float* stateIn, device float* stateOut, device const q4n_act* z,
            device const bfloat* normW, device q4n_act* out, constant Q4NParams& p, uint3 tgp, uint3 tp,
            uint sg, uint lane, threadgroup float* q_tg, threadgroup float* k_tg, threadgroup float* tg_mem,
            threadgroup float* tg_out, threadgroup float* o_tg) {
          constexpr int DK = 128;
          constexpr int TY = 4;
          constexpr int CH = DK / TY;
          const uint h = tgp.x;
          const int DV = p.Dv;
          const int tx = int(tp.x);
          const int ty = int(tp.y);
          const int keyDim = p.Hk * DK;
          const int kh = int(h) / (p.Hv / p.Hk);
          if (sg < 2) {
            const bool isQ = sg == 0;
            const int base = (isQ ? 0 : keyDim) + kh * DK;
            for (int t = 0; t < T; ++t) {
              device const q4n_act* convT = conv + t * p.convC;
              float vals[4];
              float lsq = 0.0f;
              int slot = 0;
              for (int i = int(lane); i < DK; i += 32) {
                float v = float(convT[base + i]);
                vals[slot++] = v;
                lsq += v * v;
              }
              const float inv = metal::rsqrt(simd_sum(lsq) + p.l2eps);
              slot = 0;
              for (int i = int(lane); i < DK; i += 32) {
                float o = vals[slot++] * inv;
                if (isQ) {
                  q_tg[t * DK + i] = o / p.sqrtDk;
                } else {
                  k_tg[t * DK + i] = o;
                }
              }
            }
          }
          const int dk0 = ty * CH;
          const long sbase = long(h) * DK * DV;
          float s[CH];
          for (int i = 0; i < CH; ++i) s[i] = stateIn[sbase + (dk0 + i) * DV + tx];
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (int t = 0; t < T; ++t) {
            threadgroup const float* qT = q_tg + t * DK;
            threadgroup const float* kT = k_tg + t * DK;
            const float dval = decay[t * p.Hv + int(h)];
            const float bval = beta[t * p.Hv + int(h)];
            float pmem = 0.0f;
            for (int i = 0; i < CH; ++i) {
              s[i] *= dval;
              pmem = metal::fma(kT[dk0 + i], s[i], pmem);
            }
            tg_mem[ty * DV + tx] = pmem;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float mem = 0.0f;
            for (int r = 0; r < TY; ++r) mem += tg_mem[r * DV + tx];
            const float vval = float(conv[t * p.convC + 2 * keyDim + int(h) * DV + tx]);
            const float delta = (vval - mem) * bval;
            float pout = 0.0f;
            for (int i = 0; i < CH; ++i) {
              s[i] = metal::fma(kT[dk0 + i], delta, s[i]);
              pout = metal::fma(qT[dk0 + i], s[i], pout);
            }
            tg_out[ty * DV + tx] = pout;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ty == 0) {
              float o = 0.0f;
              for (int r = 0; r < TY; ++r) o += tg_out[r * DV + tx];
              o_tg[t * DV + tx] = o;
            }
          }
          // The thread writes only the elements it read: stateOut may be
          // stateIn.
          for (int i = 0; i < CH; ++i) stateOut[sbase + (dk0 + i) * DV + tx] = s[i];
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (sg == 0) {
            for (int t = 0; t < T; ++t) {
              device const q4n_act* zT = z + t * p.vDim;
              device q4n_act* outT = out + t * p.vDim;
              float vals[8];
              float lsq = 0.0f;
              int slot = 0;
              for (int i = int(lane); i < DV; i += 32) {
                float xf = float(q4n_act(o_tg[t * DV + i]));
                vals[slot++] = xf;
                lsq += xf * xf;
              }
              const float invr = metal::rsqrt(simd_sum(lsq) / float(DV) + p.gdnEps);
              slot = 0;
              for (int i = int(lane); i < DV; i += 32) {
                q4n_act nt = q4n_act(vals[slot++] * invr);
                q4n_act wt = q4n_act(normW[i]);
                q4n_act st = q4n_act(float(wt) * float(nt));
                float gf = float(zT[int(h) * DV + i]);
                outT[int(h) * DV + i] = q4n_act(float(st) * q4n_sigmoid_gdn(gf));
              }
            }
          }
        }

        // A value head's 128 by 4 threads in one threadgroup, as the one-row
        // kernel takes them.
        [[max_total_threads_per_threadgroup(512)]]
        kernel void q4n_gdn_recurrence_rows(
            device const q4n_act* conv [[buffer(0)]],
            device const float* beta [[buffer(1)]],
            device const float* decay [[buffer(2)]],
            device const float* stateIn [[buffer(3)]],
            device float* stateOut [[buffer(4)]],
            device const q4n_act* z [[buffer(5)]],
            device const bfloat* normW [[buffer(6)]],
            device q4n_act* out [[buffer(7)]],
            constant Q4NParams& p [[buffer(8)]],
            threadgroup float* tgScratch [[threadgroup(0)]],
            uint3 tgp [[threadgroup_position_in_grid]],
            uint3 tp [[thread_position_in_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int DV = p.Dv;
          threadgroup float* q_tg = tgScratch;
          threadgroup float* k_tg = q_tg + FC_ROWS * 128;
          threadgroup float* tg_mem = k_tg + FC_ROWS * 128;
          threadgroup float* tg_out = tg_mem + 4 * DV;
          threadgroup float* o_tg = tg_out + 4 * DV;
          #define Q4N_CALL(T) q4n_gdn_recurrence_rows_t<T>(conv, beta, decay, stateIn, stateOut, z, normW, out, \\
              p, tgp, tp, sg, lane, q_tg, k_tg, tg_mem, tg_out, o_tg)
          Q4N_ROWS(Q4N_CALL)
          #undef Q4N_CALL
        }

        #if !defined(Q4N_F32) || !Q4N_F32
        // 1-row-per-SG threadgroup-staged `q4n_out_update_rows` (`TG = 256`,
        // 8 rows/TG sharing one 4.5 KB `x_tg`, `maxTG = 1024`). Reduces both
        // `K/2` halves via `simd_sum` before summing (`0 bit diffs` vs 2-SG split-K).
        template <int BITS, int T>
        inline void q4n_out_update_rows_1r_t(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device const q4n_act* H, device const q4n_act* low,
            device q4n_act* Hout, constant Q4NParams& p, uint tg, uint sg, uint lane,
            threadgroup ushort4* x_tg, threadgroup float* sm_tg) {
          const int K = p.vDim;
          const int kper = K / 2;
          const int row = int(tg) * 8 + int(sg);
          const bool active = row < p.D;
          int xoff[T];
          float res[T];
          Q4N_UNROLL for (int t = 0; t < T; ++t) { xoff[t] = t * K; res[t] = 0.0f; }
          q4n_rows_xtg_1r_t<BITS, T>(FC_A_GS, w, sc, bi, K, row, p.D, x, xoff, 0, kper,
              lane, int(sg), 8, active, x_tg, sm_tg, res);
          float v0[T];
          Q4N_UNROLL for (int t = 0; t < T; ++t) { v0[t] = simd_sum(res[t]); res[t] = 0.0f; }
          q4n_rows_xtg_1r_t<BITS, T>(FC_A_GS, w, sc, bi, K, row, p.D, x, xoff, kper, K,
              lane, int(sg), 8, active, x_tg, sm_tg, res);
          if (!active) return;
          Q4N_UNROLL for (int t = 0; t < T; ++t) {
            const float v = v0[t] + simd_sum(res[t]);
            if (lane == 0) {
              const q4n_act branch = q4n_act(v);
              const long stride = long(p.S) * p.D;
              q4n_update(H + t * stride, low + t * p.mixRows + p.L, Hout + t * stride, row, branch, p.S, p.D);
            }
          }
        }

        // Dedicated 1-row-per-SG threadgroup-staged entrypoint for 3/4-bit `T >= 3`
        // (`TG = 256`, 8 rows/TG, `staticTG = 4.5 KB`, `maxTG = 1024`).
        kernel void q4n_out_update_rows_1r(
            device const q4n_act* x [[buffer(0)]],
            device const uint8_t* w [[buffer(1)]],
            device const bfloat* sc [[buffer(2)]],
            device const bfloat* bi [[buffer(3)]],
            device const q4n_act* H [[buffer(4)]],
            device const q4n_act* low [[buffer(5)]],
            device q4n_act* Hout [[buffer(6)]],
            constant Q4NParams& p [[buffer(7)]],
            uint tg [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup ushort4 x_tg[4 * 4 * 32];
          threadgroup float sm_tg[4 * 32];
          if (FC_A_BITS == 4) {
            #define Q4N_CALL(T) q4n_out_update_rows_1r_t<4, T>(x, w, sc, bi, H, low, Hout, p, tg, sg, lane, x_tg, sm_tg)
            Q4N_ROWS_GE3(Q4N_CALL)
            #undef Q4N_CALL
          } else {
            #define Q4N_CALL(T) q4n_out_update_rows_1r_t<3, T>(x, w, sc, bi, H, low, Hout, p, tg, sg, lane, x_tg, sm_tg)
            Q4N_ROWS_GE3(Q4N_CALL)
            #undef Q4N_CALL
          }
        }
        #endif

        template <int T>
        inline void q4n_out_update_rows_t(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device const q4n_act* H, device const q4n_act* low,
            device q4n_act* Hout, constant Q4NParams& p, uint tg, uint tid, uint sg, uint lane,
            threadgroup float* red) {
          const int rg = int(sg) % 2;
          const int ks = int(sg) / 2;
          const int K = p.vDim;
          const int kper = K / 2;
          const int row0 = int(tg) * 8 + rg * 4;
          int xoff[T];
          float res[T * 4];
          Q4N_UNROLL for (int t = 0; t < T; ++t) xoff[t] = t * K;
          Q4N_UNROLL for (int i = 0; i < T * 4; ++i) res[i] = 0.0f;
          q4n_rows_any_t<T>(FC_A_BITS, FC_A_GS, w, sc, bi, K, row0, p.D, x, xoff, ks * kper, (ks + 1) * kper,
              lane, res);
          Q4N_UNROLL for (int r = 0; r < 4; ++r) {
            Q4N_UNROLL for (int t = 0; t < T; ++t) {
              float v = simd_sum(res[t * 4 + r]);
              if (lane == 0) red[(t * 2 + ks) * 8 + rg * 4 + r] = v;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (int(tid) < 8 * T) {
            const int t = int(tid) / 8;
            const int c = int(tid) % 8;
            const int d = int(tg) * 8 + c;
            if (d < p.D) {
              const q4n_act branch = q4n_act(red[(t * 2) * 8 + c] + red[(t * 2 + 1) * 8 + c]);
              const long stride = long(p.S) * p.D;
              q4n_update(H + t * stride, low + t * p.mixRows + p.L, Hout + t * stride, d, branch, p.S, p.D);
            }
          }
        }

        kernel void q4n_out_update_rows(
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
          threadgroup float red[8 * 2 * 8];
          #define Q4N_CALL(T) q4n_out_update_rows_t<T>(x, w, sc, bi, H, low, Hout, p, tg, tid, sg, lane, red)
          Q4N_ROWS(Q4N_CALL)
          #undef Q4N_CALL
        }

        #if !defined(Q4N_F32) || !Q4N_F32
        template <int BITS, int T>
        inline void q4n_qsa_in_rows_1r_t(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device q4n_act* y, constant Q4NParams& p, device const uint8_t* w1,
            device const bfloat* sc1, device const bfloat* bi1, device const uint8_t* w2,
            device const bfloat* sc2, device const bfloat* bi2, device const uint8_t* w3,
            device const bfloat* sc3, device const bfloat* bi3, uint tg, uint tgSize, uint sg, uint lane,
            threadgroup ushort4* x_tg, threadgroup float* sm_tg) {
          const int nsg = int(tgSize) / 32;
          if (int(tg) * nsg >= p.inRows) return;
          const int row = int(tg) * nsg + int(sg);
          int xoff[T];
          float res[T];
          Q4N_UNROLL for (int t = 0; t < T; ++t) { xoff[t] = t * p.D; res[t] = 0.0f; }
          q4n_in_rows_xtg_1r_t<BITS, T>(p, w, sc, bi, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3, row,
              x, xoff, lane, int(sg), nsg, x_tg, sm_tg, res);
          if (row >= p.inRows) return;
          Q4N_UNROLL for (int t = 0; t < T; ++t) {
            const float total = simd_sum(res[t]);
            if (lane == 0) y[t * p.inRows + row] = q4n_act(total);
          }
        }

        // Dedicated 1-row-per-SG threadgroup-staged entrypoint for uniform
        // 3/4-bit `T >= 3` (`TG = 256`, `staticTG = 4.5 KB`, `maxTG = 1024`).
        kernel void q4n_qsa_in_rows_1r(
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
          threadgroup ushort4 x_tg[4 * 4 * 32];
          threadgroup float sm_tg[4 * 32];
          if (FC_A_BITS == 4) {
            #define Q4N_CALL(T) q4n_qsa_in_rows_1r_t<4, T>(x, w, sc, bi, y, p, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3, \\
                tg, tgSize, sg, lane, x_tg, sm_tg)
            Q4N_ROWS_GE3(Q4N_CALL)
            #undef Q4N_CALL
          } else {
            #define Q4N_CALL(T) q4n_qsa_in_rows_1r_t<3, T>(x, w, sc, bi, y, p, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3, \\
                tg, tgSize, sg, lane, x_tg, sm_tg)
            Q4N_ROWS_GE3(Q4N_CALL)
            #undef Q4N_CALL
          }
        }
        #endif

        template <int T>
        inline void q4n_qsa_in_rows_t(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device q4n_act* y, constant Q4NParams& p, device const uint8_t* w1,
            device const bfloat* sc1, device const bfloat* bi1, device const uint8_t* w2,
            device const bfloat* sc2, device const bfloat* bi2, device const uint8_t* w3,
            device const bfloat* sc3, device const bfloat* bi3, uint tg, uint tgSize, uint sg, uint lane,
            threadgroup ushort4* w_tg, threadgroup bfloat2* sb_tg) {
          const int nsg = int(tgSize) / 32;
          const int row0 = (int(tg) * nsg + int(sg)) * 4;
          if (row0 >= p.inRows) return;
          int xoff[T];
          float res[T * 4];
          Q4N_UNROLL for (int t = 0; t < T; ++t) xoff[t] = t * p.D;
          Q4N_UNROLL for (int i = 0; i < T * 4; ++i) res[i] = 0.0f;
          #if !defined(Q4N_F32) || !Q4N_F32
          if (w_tg != nullptr && nsg <= 2) {
            q4n_in_rows_wtg_t<T>(p, w, sc, bi, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3, row0,
                x, xoff, lane, w_tg + int(sg) * 128, sb_tg + int(sg) * 128, res);
          } else
          #endif
          {
            q4n_in_rows_t<T>(p, w, sc, bi, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3, row0, x, xoff, lane, res);
          }
          Q4N_UNROLL for (int r = 0; r < 4; ++r) {
            Q4N_UNROLL for (int t = 0; t < T; ++t) {
              const float total = simd_sum(res[t * 4 + r]);
              if (lane == 0 && row0 + r < p.inRows) y[t * p.inRows + row0 + r] = q4n_act(total);
            }
          }
        }

        kernel void q4n_qsa_in_rows(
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
          #if !defined(Q4N_F32) || !Q4N_F32
          if (FC_ROWS >= 3 && (FC_A_BITS == 3 || FC_A_BITS == 4 || FC_B_BITS == 3 || FC_B_BITS == 4
              || FC_C_BITS == 3 || FC_C_BITS == 4 || FC_D_BITS == 3 || FC_D_BITS == 4)) {
            threadgroup ushort4 w_tg[2 * 4 * 32];
            threadgroup bfloat2 sb_tg[2 * 4 * 32];
            #define Q4N_CALL(T) q4n_qsa_in_rows_t<T>(x, w, sc, bi, y, p, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3, \\
                tg, tgSize, sg, lane, w_tg, sb_tg)
            Q4N_ROWS_GE3(Q4N_CALL)
            #undef Q4N_CALL
            return;
          }
          #endif
          #define Q4N_CALL(T) q4n_qsa_in_rows_t<T>(x, w, sc, bi, y, p, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3, \\
              tg, tgSize, sg, lane, nullptr, nullptr)
          Q4N_ROWS(Q4N_CALL)
          #undef Q4N_CALL
        }

        // q4n_qsa_attend for row z at position p.position + z: the cache's
        // positions below p.position where the cache holds them, the rows'
        // own keys and values after them, chunked as the one-row pass
        // chunks that position (Qwen4NativeLayer.attentionChunks and
        // attentionChunkFloor). Row z's partials are at z * qHeads * 64.
        kernel void q4n_qsa_attend_rows(
            device const q4n_act* q [[buffer(0)]],
            device const q4n_act* keysA [[buffer(1)]],
            device const q4n_act* valuesA [[buffer(2)]],
            device float* partM [[buffer(3)]],
            device float* partL [[buffer(4)]],
            device float* partO [[buffer(5)]],
            constant Q4NParams& p [[buffer(6)]],
            device const q4n_act* keysB [[buffer(7)]],
            device const q4n_act* valuesB [[buffer(8)]],
            device const q4n_act* newKeys [[buffer(9)]],
            device const q4n_act* newValues [[buffer(10)]],
            uint3 tgp [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int HD = p.headDim;
          const int per = HD / 32;
          const int row = int(tgp.z);
          const int position = p.position + row;
          const int length = position + 1;
          const int chunkLen = max(4, (length + 64 - 1) / 64);
          const int chunks = (length + chunkLen - 1) / chunkLen;
          const int chunk = int(tgp.x);
          if (chunk >= chunks) return;
          const int kh = int(tgp.y);
          const int h = kh * (p.qHeads / p.kvHeads) + int(sg);
          const long region = long(row) * p.qHeads * 64;
          float qv[8];
          float o[8];
          for (int i = 0; i < per; ++i) {
            qv[i] = p.scale * float(q[row * p.qHeads * HD + h * HD + int(lane) * per + i]);
            o[i] = 0.0f;
          }
          float maxScore = -FLT_MAX;
          float sumExp = 0.0f;
          const int begin = chunk * chunkLen;
          const int end = min(length, begin + chunkLen);
          for (int j = begin; j < end; ++j) {
            device const q4n_act* keys;
            device const q4n_act* values;
            long at;
            if (j < p.segA) {
              keys = keysA;
              values = valuesA;
              at = (long(j) * p.kvHeads + kh) * HD + int(lane) * per;
            } else if (j < p.position) {
              keys = keysB;
              values = valuesB;
              at = (long(j - p.segA) * p.kvHeads + kh) * HD + int(lane) * per;
            } else {
              keys = newKeys;
              values = newValues;
              at = (long(j - p.position) * p.kvHeads + kh) * HD + int(lane) * per;
            }
            float score = 0.0f;
            for (int i = 0; i < per; ++i) score += qv[i] * float(keys[at + i]);
            score = simd_sum(score);
            const float newMax = metal::max(maxScore, score);
            const float factor = metal::exp(maxScore - newMax);
            const float e = metal::exp(score - newMax);
            maxScore = newMax;
            sumExp = sumExp * factor + e;
            for (int i = 0; i < per; ++i) o[i] = o[i] * factor + e * float(values[at + i]);
          }
          const long slot = region + h * chunks + chunk;
          if (lane == 0) {
            partM[slot] = maxScore;
            partL[slot] = sumExp;
          }
          for (int i = 0; i < per; ++i) partO[slot * HD + int(lane) * per + i] = o[i];
        }

        // Indexer group scoring for T rows: grid (ceil(maxGroups / 4), T), TG (128).
        // Non-selecting rows (e.g. crossing firstSelectingPosition) return immediately.
        // Supports multiple completed groups in a single batch (e.g. n = 5...8 with
        // compressRatio = 4): group g >= p.cachedGroups was completed by verify row
        // `(g + 1) * p.ratio - 1 - p.position`, which wrote its key into `newGroupKeys[compRow * ID]`.
        kernel void q4n_qsa_idx_score_rows(
            device const q4n_act* idxQ [[buffer(0)]],
            device const Q4NBlockPtr* groupKeyBlocks [[buffer(1)]],
            device const q4n_act* newGroupKeys [[buffer(2)]],
            device float* scores [[buffer(3)]],
            constant Q4NParams& p [[buffer(4)]],
            uint2 tgp [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int row = int(tgp.y);
          const int rowPos = p.position + row;
          const int rowGroups = (rowPos + 1) / p.ratio;
          if (rowGroups <= p.groupBudget) return;
          const int g = int(tgp.x) * 4 + int(sg);
          if (g >= rowGroups) return;
          const int ID = p.idxDim;
          const int slots = ID / 32;
          device const q4n_act* kg;
          if (g < p.cachedGroups) {
            const int blk = g / p.groupBlockRows;
            const int loc = g % p.groupBlockRows;
            kg = groupKeyBlocks[blk].ptr + long(loc) * ID;
          } else {
            const int compRow = (g + 1) * p.ratio - 1 - p.position;
            kg = newGroupKeys + long(compRow) * ID;
          }
          float kv[8];
          for (int j = 0; j < slots; ++j) kv[j] = float(kg[int(lane) + 32 * j]);
          device const q4n_act* rowIdxQ = idxQ + long(row) * p.idxHeads * ID;
          float total = 0.0f;
          for (int ih = 0; ih < p.idxHeads; ++ih) {
            device const q4n_act* qi = rowIdxQ + ih * ID;
            float dot = 0.0f;
            for (int j = 0; j < slots; ++j) dot += float(qi[int(lane) + 32 * j]) * kv[j];
            dot = simd_sum(dot);
            if (lane == 0) total += metal::max(dot, 0.0f);
          }
          if (lane == 0) scores[long(row) * p.scoreStride + g] = total / p.sqrtIdxDim;
        }

        // Exact top-groupBudget selection for T rows: grid (1, T), TG (256).
        kernel void q4n_qsa_idx_select_rows(
            device const float* scores [[buffer(0)]],
            device int* selectedOut [[buffer(1)]],
            constant Q4NParams& p [[buffer(2)]],
            uint2 tgp [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int row = int(tgp.y);
          const int rowPos = p.position + row;
          const int rowGroups = (rowPos + 1) / p.ratio;
          if (rowGroups <= p.groupBudget) return;
          threadgroup atomic_uint hist[256];
          threadgroup int sgTotals[8];
          threadgroup uint sharedState[4];
          q4n_qsa_select_impl(
              scores + long(row) * p.scoreStride,
              selectedOut + long(row) * p.groupBudget,
              rowGroups, p.groupBudget, p.tieRule,
              tid, sg, lane, hist, sgTotals, sharedState);
        }

        // Sparse selected-group (+ ungrouped tail) or multi-block dense attention
        // for T rows: grid (maxChunks, kvHeads, T), TG (32 * perKV).
        // Each row independently decides dense vs selecting by its own position,
        // matching single-row q4n_qsa_attend_sparse bit for bit.
        kernel void q4n_qsa_attend_sparse_rows(
            device const q4n_act* q [[buffer(0)]],
            device const Q4NBlockPtr* keyBlocks [[buffer(1)]],
            device const Q4NBlockPtr* valueBlocks [[buffer(2)]],
            device float* partM [[buffer(3)]],
            device float* partL [[buffer(4)]],
            device float* partO [[buffer(5)]],
            constant Q4NParams& p [[buffer(6)]],
            device const int* selectedGroups [[buffer(7)]],
            device const q4n_act* newKeys [[buffer(8)]],
            device const q4n_act* newValues [[buffer(9)]],
            uint3 tgp [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int HD = p.headDim;
          const int per = HD / 32;
          const int row = int(tgp.z);
          const int rowPos = p.position + row;
          const int rowGroups = (rowPos + 1) / p.ratio;
          const bool selecting = rowGroups > p.groupBudget;
          const int c = p.ratio;
          const int selectedPosCount = p.groupBudget * c;
          const int tailStart = rowGroups * c;
          const int attendedLen = selecting ? (selectedPosCount + (rowPos + 1 - tailStart)) : (rowPos + 1);
          const int chunkLen = max(4, (attendedLen + 64 - 1) / 64);
          const int chunks = (attendedLen + chunkLen - 1) / chunkLen;
          const int chunk = int(tgp.x);
          if (chunk >= chunks) return;
          const int kh = int(tgp.y);
          const int h = kh * (p.qHeads / p.kvHeads) + int(sg);
          const long region = long(row) * p.qHeads * 64;
          device const int* rowSelected = selectedGroups + long(row) * p.groupBudget;
          float qv[8];
          float o[8];
          for (int i = 0; i < per; ++i) {
            qv[i] = p.scale * float(q[long(row) * p.qHeads * HD + h * HD + int(lane) * per + i]);
            o[i] = 0.0f;
          }
          float maxScore = -FLT_MAX;
          float sumExp = 0.0f;
          const int begin = chunk * chunkLen;
          const int end = min(attendedLen, begin + chunkLen);
          for (int idx = begin; idx < end; ++idx) {
            int j;
            if (!selecting) {
              j = idx;
            } else if (idx < selectedPosCount) {
              j = rowSelected[idx / c] * c + (idx % c);
            } else {
              j = tailStart + (idx - selectedPosCount);
            }
            device const q4n_act* keys;
            device const q4n_act* values;
            long at;
            if (j < p.position) {
              const int blk = j / p.kvBlockRows;
              const int loc = j % p.kvBlockRows;
              keys = keyBlocks[blk].ptr;
              values = valueBlocks[blk].ptr;
              at = (long(loc) * p.kvHeads + kh) * HD + int(lane) * per;
            } else {
              keys = newKeys;
              values = newValues;
              at = (long(j - p.position) * p.kvHeads + kh) * HD + int(lane) * per;
            }
            float score = 0.0f;
            for (int i = 0; i < per; ++i) score += qv[i] * float(keys[at + i]);
            score = simd_sum(score);
            const float newMax = metal::max(maxScore, score);
            const float factor = metal::exp(maxScore - newMax);
            const float e = metal::exp(score - newMax);
            maxScore = newMax;
            sumExp = sumExp * factor + e;
            for (int i = 0; i < per; ++i) o[i] = o[i] * factor + e * float(values[at + i]);
          }
          const long slot = region + h * chunks + chunk;
          if (lane == 0) {
            partM[slot] = maxScore;
            partL[slot] = sumExp;
          }
          for (int i = 0; i < per; ++i) partO[slot * HD + int(lane) * per + i] = o[i];
        }

        // Quantized twin of q4n_qsa_attend_rows: direct-read dequantization for T verify rows,
        // matching single-row q4n_qsa_attend_q bit for bit.
        kernel void q4n_qsa_attend_rows_q(
            device const q4n_act* q [[buffer(0)]],
            device const uint8_t* keysA [[buffer(1)]],
            device const uint8_t* valuesA [[buffer(2)]],
            device float* partM [[buffer(3)]],
            device float* partL [[buffer(4)]],
            device float* partO [[buffer(5)]],
            constant Q4NParams& p [[buffer(6)]],
            device const uint8_t* keysB [[buffer(7)]],
            device const uint8_t* valuesB [[buffer(8)]],
            device const uint8_t* newKeys [[buffer(9)]],
            device const uint8_t* newValues [[buffer(10)]],
            uint3 tgp [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int HD = p.headDim;
          const int per = HD / 32;
          const int packedBytes = q4n_kv_packed_head_bytes(HD);
          const int row = int(tgp.z);
          const int position = p.position + row;
          const int length = position + 1;
          const int chunkLen = max(4, (length + 64 - 1) / 64);
          const int chunks = (length + chunkLen - 1) / chunkLen;
          const int chunk = int(tgp.x);
          if (chunk >= chunks) return;
          const int kh = int(tgp.y);
          const int h = kh * (p.qHeads / p.kvHeads) + int(sg);
          const long region = long(row) * p.qHeads * 64;
          float qv[8];
          float o[8];
          for (int i = 0; i < per; ++i) {
            qv[i] = p.scale * float(q[row * p.qHeads * HD + h * HD + int(lane) * per + i]);
            o[i] = 0.0f;
          }
          float maxScore = -FLT_MAX;
          float sumExp = 0.0f;
          const int begin = chunk * chunkLen;
          const int end = min(length, begin + chunkLen);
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
              const long byteOff = (long(j - p.position) * p.kvHeads + kh) * packedBytes;
              kHead = newKeys + byteOff;
              vHead = newValues + byteOff;
            }
            float score = simd_sum(q4n_kv_dequant_dot(kHead, qv, HD, per, lane));
            const float newMax = metal::max(maxScore, score);
            const float factor = metal::exp(maxScore - newMax);
            const float e = metal::exp(score - newMax);
            maxScore = newMax;
            sumExp = sumExp * factor + e;
            q4n_kv_dequant_accum(vHead, factor, e, o, HD, per, lane);
          }
          const long slot = region + h * chunks + chunk;
          if (lane == 0) {
            partM[slot] = maxScore;
            partL[slot] = sumExp;
          }
          for (int i = 0; i < per; ++i) partO[slot * HD + int(lane) * per + i] = o[i];
        }

        // Quantized twin of q4n_qsa_attend_sparse_rows: direct-read dequantization for T verify rows
        // over arbitrary quantized K/V cache blocks, matching single-row q4n_qsa_attend_sparse_q bit for bit.
        kernel void q4n_qsa_attend_sparse_rows_q(
            device const q4n_act* q [[buffer(0)]],
            device const Q4NByteBlockPtr* keyBlocks [[buffer(1)]],
            device const Q4NByteBlockPtr* valueBlocks [[buffer(2)]],
            device float* partM [[buffer(3)]],
            device float* partL [[buffer(4)]],
            device float* partO [[buffer(5)]],
            constant Q4NParams& p [[buffer(6)]],
            device const int* selectedGroups [[buffer(7)]],
            device const uint8_t* newKeys [[buffer(8)]],
            device const uint8_t* newValues [[buffer(9)]],
            uint3 tgp [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          const int HD = p.headDim;
          const int per = HD / 32;
          const int packedBytes = q4n_kv_packed_head_bytes(HD);
          const int row = int(tgp.z);
          const int rowPos = p.position + row;
          const int rowGroups = (rowPos + 1) / p.ratio;
          const bool selecting = rowGroups > p.groupBudget;
          const int c = p.ratio;
          const int selectedPosCount = p.groupBudget * c;
          const int tailStart = rowGroups * c;
          const int attendedLen = selecting ? (selectedPosCount + (rowPos + 1 - tailStart)) : (rowPos + 1);
          const int chunkLen = max(4, (attendedLen + 64 - 1) / 64);
          const int chunks = (attendedLen + chunkLen - 1) / chunkLen;
          const int chunk = int(tgp.x);
          if (chunk >= chunks) return;
          const int kh = int(tgp.y);
          const int h = kh * (p.qHeads / p.kvHeads) + int(sg);
          const long region = long(row) * p.qHeads * 64;
          device const int* rowSelected = selectedGroups + long(row) * p.groupBudget;
          float qv[8];
          float o[8];
          for (int i = 0; i < per; ++i) {
            qv[i] = p.scale * float(q[long(row) * p.qHeads * HD + h * HD + int(lane) * per + i]);
            o[i] = 0.0f;
          }
          float maxScore = -FLT_MAX;
          float sumExp = 0.0f;
          const int begin = chunk * chunkLen;
          const int end = min(attendedLen, begin + chunkLen);
          for (int idx = begin; idx < end; ++idx) {
            int j;
            if (!selecting) {
              j = idx;
            } else if (idx < selectedPosCount) {
              j = rowSelected[idx / c] * c + (idx % c);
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
              const long byteOff = (long(j - p.position) * p.kvHeads + kh) * packedBytes;
              kHead = newKeys + byteOff;
              vHead = newValues + byteOff;
            }
            float score = simd_sum(q4n_kv_dequant_dot(kHead, qv, HD, per, lane));
            const float newMax = metal::max(maxScore, score);
            const float factor = metal::exp(maxScore - newMax);
            const float e = metal::exp(score - newMax);
            maxScore = newMax;
            sumExp = sumExp * factor + e;
            q4n_kv_dequant_accum(vHead, factor, e, o, HD, per, lane);
          }
          const long slot = region + h * chunks + chunk;
          if (lane == 0) {
            partM[slot] = maxScore;
            partL[slot] = sumExp;
          }
          for (int i = 0; i < per; ++i) partO[slot * HD + int(lane) * per + i] = o[i];
        }

        template <int T>
        inline void q4n_router_shared_rows_t(
            device const q4n_act* x, device const bfloat* router, device const uint8_t* gw,
            device const bfloat* gs, device const bfloat* gb, device const uint8_t* uw,
            device const bfloat* us, device const bfloat* ub, device const uint8_t* ew,
            device const bfloat* es, device const bfloat* eb, device q4n_act* logits,
            device q4n_act* sharedAct, device q4n_act* seg, constant Q4NParams& p, uint tg, uint tid,
            uint sg, uint lane, threadgroup float* gu,
            threadgroup ushort4* x_tg, threadgroup float* sm_tg,
            threadgroup ushort4* w_tg, threadgroup bfloat2* sb_tg) {
          const int D = p.D;
          int xoff[T];
          Q4N_UNROLL for (int t = 0; t < T; ++t) xoff[t] = t * D;
          if (int(tg) < p.routerTGs) {
            // Each router weight read once and multiplied with every row's
            // activation, each row's sums in the one-row kernel's order.
            const int row0 = int(tg) * 8 + int(sg) * 4;
            float acc[T * 4];
            Q4N_UNROLL for (int i = 0; i < T * 4; ++i) acc[i] = 0.0f;
            for (int k = int(lane) * 8; k < D; k += 256) {
              Q4N_UNROLL for (int i = 0; i < 8; ++i) {
                float xv[T];
                Q4N_UNROLL for (int t = 0; t < T; ++t) xv[t] = float(x[t * D + k + i]);
                Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                  const int row = min(row0 + r, p.E - 1);
                  const float rw = float(router[long(row) * D + k + i]);
                  Q4N_UNROLL for (int t = 0; t < T; ++t) acc[t * 4 + r] += xv[t] * rw;
                }
              }
            }
            Q4N_UNROLL for (int r = 0; r < 4; ++r) {
              Q4N_UNROLL for (int t = 0; t < T; ++t) {
                float v = simd_sum(acc[t * 4 + r]);
                if (lane == 0 && row0 + r < p.E) logits[t * p.E + row0 + r] = q4n_act(v);
              }
            }
          } else if (int(tg) < p.routerTGs + p.sharedTGs) {
            const int row0 = (int(tg) - p.routerTGs) * 4;
            float res[T * 4];
            Q4N_UNROLL for (int i = 0; i < T * 4; ++i) res[i] = 0.0f;
            #if (!defined(Q4N_F32) || !Q4N_F32) && Q4N_EXPERT_FP16 == 0
            if (x_tg != nullptr && ((D & 511) == 0)) {
              const device uint8_t* wp = (sg == 0) ? gw : uw;
              const device bfloat* sp = (sg == 0) ? gs : us;
              const device bfloat* bp = (sg == 0) ? gb : ub;
              const int partGS = (sg == 0) ? FC_A_GS : FC_C_GS;
              if (FC_A_BITS == 4) {
                q4n_rows_xtg_t<4, T>(partGS, wp, sp, bp, D, row0, p.Is, x, xoff, 0, D, lane,
                    int(sg), 2, true, x_tg, sm_tg, res);
              } else {
                q4n_rows_xtg_t<3, T>(partGS, wp, sp, bp, D, row0, p.Is, x, xoff, 0, D, lane,
                    int(sg), 2, true, x_tg, sm_tg, res);
              }
            } else if (w_tg != nullptr) {
              threadgroup ushort4* wsg = w_tg + int(sg) * 128;
              threadgroup bfloat2* sbsg = sb_tg + int(sg) * 128;
              if (sg == 0) {
                q4n_rows_wtg_any_t<T>(FC_A_BITS, FC_A_GS, gw, gs, gb, D, row0, p.Is, x, xoff, 0, D, lane,
                    wsg, sbsg, res);
              } else {
                q4n_rows_wtg_any_t<T>(FC_C_BITS, FC_C_GS, uw, us, ub, D, row0, p.Is, x, xoff, 0, D, lane,
                    wsg, sbsg, res);
              }
            } else
            #endif
            if (sg == 0) {
              #if Q4N_EXPERT_FP16 != 0
              if (FC_A_BITS == 8 && ((D & 255) == 0)) {
                q4n_rows_exp_any_t<8, T>(FC_A_GS, gw, gs, gb, D, row0, p.Is, x, xoff, 0, D, lane, res);
              } else if (FC_A_BITS == 4 && ((D & 511) == 0)) {
                q4n_rows_exp_any_t<4, T>(FC_A_GS, gw, gs, gb, D, row0, p.Is, x, xoff, 0, D, lane, res);
              } else if (FC_A_BITS == 3 && ((D & 511) == 0)) {
                q4n_rows_exp_any_t<3, T>(FC_A_GS, gw, gs, gb, D, row0, p.Is, x, xoff, 0, D, lane, res);
              } else
              #endif
              {
                q4n_rows_any_t<T>(FC_A_BITS, FC_A_GS, gw, gs, gb, D, row0, p.Is, x, xoff, 0, D, lane, res);
              }
            } else {
              #if Q4N_EXPERT_FP16 != 0
              if (FC_C_BITS == 8 && ((D & 255) == 0)) {
                q4n_rows_exp_any_t<8, T>(FC_C_GS, uw, us, ub, D, row0, p.Is, x, xoff, 0, D, lane, res);
              } else if (FC_C_BITS == 4 && ((D & 511) == 0)) {
                q4n_rows_exp_any_t<4, T>(FC_C_GS, uw, us, ub, D, row0, p.Is, x, xoff, 0, D, lane, res);
              } else if (FC_C_BITS == 3 && ((D & 511) == 0)) {
                q4n_rows_exp_any_t<3, T>(FC_C_GS, uw, us, ub, D, row0, p.Is, x, xoff, 0, D, lane, res);
              } else
              #endif
              {
                q4n_rows_any_t<T>(FC_C_BITS, FC_C_GS, uw, us, ub, D, row0, p.Is, x, xoff, 0, D, lane, res);
              }
            }
            Q4N_UNROLL for (int r = 0; r < 4; ++r) {
              Q4N_UNROLL for (int t = 0; t < T; ++t) {
                float v = simd_sum(res[t * 4 + r]);
                if (lane == 0) gu[(t * 2 + int(sg)) * 4 + r] = v;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(tid) < 4 * T) {
              const int t = int(tid) / 4;
              const int c = int(tid) % 4;
              if (row0 + c < p.Is) {
                sharedAct[t * p.Is + row0 + c] =
                    q4n_silu_mul(q4n_act(gu[(t * 2) * 4 + c]), q4n_act(gu[(t * 2 + 1) * 4 + c]));
              }
            }
          } else if (sg == 0) {
            float res[T * 4];
            Q4N_UNROLL for (int i = 0; i < T * 4; ++i) res[i] = 0.0f;
            q4n_rows_any_t<T>(FC_B_BITS, FC_B_GS, ew, es, eb, D, 0, 1, x, xoff, 0, D, lane, res);
            Q4N_UNROLL for (int t = 0; t < T; ++t) {
              float v = simd_sum(res[t * 4]);
              if (lane == 0) seg[t] = q4n_act(v);
            }
          }
        }

        kernel void q4n_router_shared_rows(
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
          threadgroup float gu[8 * 2 * 4];
          #if (!defined(Q4N_F32) || !Q4N_F32) && Q4N_EXPERT_FP16 == 0
          if (FC_ROWS >= 3 && FC_A_BITS == FC_C_BITS && (FC_A_BITS == 3 || FC_A_BITS == 4)) {
            threadgroup ushort4 x_tg[4 * 4 * 32];
            threadgroup float sm_tg[4 * 32];
            #define Q4N_CALL(T) q4n_router_shared_rows_t<T>(x, router, gw, gs, gb, uw, us, ub, ew, es, eb, logits, \\
                sharedAct, seg, p, tg, tid, sg, lane, gu, x_tg, sm_tg, nullptr, nullptr)
            Q4N_ROWS_GE3(Q4N_CALL)
            #undef Q4N_CALL
            return;
          } else if (FC_ROWS >= 3 && (FC_A_BITS == 3 || FC_A_BITS == 4 || FC_C_BITS == 3 || FC_C_BITS == 4)) {
            threadgroup ushort4 w_tg[2 * 4 * 32];
            threadgroup bfloat2 sb_tg[2 * 4 * 32];
            #define Q4N_CALL(T) q4n_router_shared_rows_t<T>(x, router, gw, gs, gb, uw, us, ub, ew, es, eb, logits, \\
                sharedAct, seg, p, tg, tid, sg, lane, gu, nullptr, nullptr, w_tg, sb_tg)
            Q4N_ROWS_GE3(Q4N_CALL)
            #undef Q4N_CALL
            return;
          }
          #endif
          #define Q4N_CALL(T) q4n_router_shared_rows_t<T>(x, router, gw, gs, gb, uw, us, ub, ew, es, eb, logits, \\
              sharedAct, seg, p, tg, tid, sg, lane, gu, nullptr, nullptr, nullptr, nullptr)
          Q4N_ROWS(Q4N_CALL)
          #undef Q4N_CALL
        }

        // q4n_route_top_k, threadgroup = row.
        kernel void q4n_route_top_k_rows(
            device const q4n_act* logits [[buffer(0)]],
            device int* idsOut [[buffer(1)]],
            device q4n_act* weightsOut [[buffer(2)]],
            constant Q4NParams& p [[buffer(3)]],
            uint row [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup int ids_tg[8];
          threadgroup q4n_act w_tg[8];
          logits += int(row) * p.E;
          idsOut += int(row) * p.topK;
          weightsOut += int(row) * p.topK;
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

        // Finds the start index in `pairs[0 ..< entries]` (sorted ascending by
        // `stackRow`) of the `targetGroup`-th unique expert run using one
        // simdgroup scan (1 iteration for entries <= 32, 2 for <= 64).
        inline int q4n_find_expert_group(
            device const int* pairs, int entries, int targetGroup, uint lane) {
          int seen = 0;
          for (int base = 0; base < entries; base += 32) {
            const int idx = base + int(lane);
            const int sr = (idx < entries) ? pairs[idx * 3] : -1;
            int prev = simd_shuffle_up(sr, 1);
            if (lane == 0) prev = (base > 0) ? pairs[(base - 1) * 3] : -1;
            const bool isStart = (idx < entries) && (idx == 0 || sr != prev);
            const int bit = isStart ? 1 : 0;
            const int rank = seen + simd_prefix_exclusive_sum(bit);
            const int match = (isStart && rank == targetGroup) ? idx : -1;
            const int found = simd_max(match);
            if (found >= 0) return found;
            seen += simd_sum(bit);
          }
          return -1;
        }

        // Finds the start index in `pairs[0 ..< entries]` (sorted ascending by
        // `stackRow`) of the `targetChunk`-th deduplicated expert pair-chunk
        // (chunks of up to 2 tokens per unique expert, splitting runs of length
        // 3..8 across parallel chunks so `len = 3, 4` execute across 2 SGs with
        // full GPU load balance and `maxTG >= 768-1024`).
        inline int q4n_find_expert_chunk2(
            device const int* pairs, int entries, int targetChunk, uint lane) {
          int seen = 0;
          for (int base = 0; base < entries; base += 32) {
            const int idx = base + int(lane);
            bool isLeader = false;
            if (idx < entries) {
              const int sr = pairs[idx * 3];
              int pos = 0;
              while (idx - pos > 0 && pairs[(idx - pos - 1) * 3] == sr) ++pos;
              isLeader = ((pos & 1) == 0);
            }
            const int bit = isLeader ? 1 : 0;
            const int rank = seen + simd_prefix_exclusive_sum(bit);
            const int match = (isLeader && rank == targetChunk) ? idx : -1;
            const int found = simd_max(match);
            if (found >= 0) return found;
            seen += simd_sum(bit);
          }
          return -1;
        }

        // Finds the start index in `pairs[0 ..< entries]` (sorted ascending by
        // `stackRow`) of the `targetPair`-th 2-token expert pair (`(pos & 1) == 0`
        // and `pairs[(idx + 1) * 3] == pairs[idx * 3]`), compacting all pairs at
        // the front of the dispatch grid.
        inline int q4n_find_expert_pair(
            device const int* pairs, int entries, int targetPair, uint lane) {
          int seen = 0;
          for (int base = 0; base < entries; base += 32) {
            const int idx = base + int(lane);
            bool isPair = false;
            if (idx + 1 < entries) {
              const int sr = pairs[idx * 3];
              if (pairs[(idx + 1) * 3] == sr) {
                int pos = 0;
                while (idx - pos > 0 && pairs[(idx - pos - 1) * 3] == sr) ++pos;
                isPair = ((pos & 1) == 0);
              }
            }
            const int bit = isPair ? 1 : 0;
            const int rank = seen + simd_prefix_exclusive_sum(bit);
            const int match = (isPair && rank == targetPair) ? idx : -1;
            const int found = simd_max(match);
            if (found >= 0) return found;
            seen += simd_sum(bit);
          }
          return -1;
        }

        // Singleton-only half of deduplicated multi-row `q4n_experts_gate_up`
        // (`F-B4`): processes every trailing odd entry in a consecutive
        // `stackRow` run (`(posInRun & 1) == 0` and next entry differs or is
        // past `entries`). Keeping only the 1-token path preserves full
        // single-row occupancy (`maxTG = 768 / 768 / 704`); pairs run
        // concurrently with zero barrier in `q4n_experts_gate_up_rows_pair`.
        kernel void q4n_experts_gate_up_rows(
            device const q4n_act* x [[buffer(0)]],
            device const int* pairs [[buffer(1)]],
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
          const int u0 = int(tgp.x);
          if (u0 >= p.entries) return;
          const int eInt = pairs[u0 * 3];
          if (u0 + 1 < p.entries && pairs[(u0 + 1) * 3] == eInt) return;
          int posInRun = 0;
          while (u0 - posInRun > 0 && pairs[(u0 - posInRun - 1) * 3] == eInt) ++posInRun;
          if ((posInRun & 1) != 0) return;

          threadgroup float gu[2 * 16];
          const long e = long(eInt);
          const int rowIdx = pairs[u0 * 3 + 1];
          const int slotIdx = pairs[u0 * 3 + 2];
          const int RG = int(tgDims.x) / 64;
          const int rg = int(sg) / 2;
          const int which = int(sg) % 2;
          const int row0 = int(tgp.y) * RG * 4 + rg * 4;
          if (FC_A_BITS == 3 && FC_B_BITS == 3 && FC_A_GS == FC_B_GS && ((p.D & 511) == 0)) {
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
            const device q4n_act* xRow = x + rowIdx * D;
            float res0 = 0.0f, res1 = 0.0f, res2 = 0.0f, res3 = 0.0f;
            #if Q4N_EXPERT_FP16 != 0
            for (int k = 0; k < D; k += 512) {
              const Q4NExpVec3 v = q4n_load_exp_3bit(xRow + k + int(lane) * 16);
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
                  xRow + k + int(lane) * 16, x_thread);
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
              gu[which * 16 + rg * 4 + 0] = res0;
              gu[which * 16 + rg * 4 + 1] = res1;
              gu[which * 16 + rg * 4 + 2] = res2;
              gu[which * 16 + rg * 4 + 3] = res3;
            }
          } else {
            const int partBits = (which == 0) ? FC_A_BITS : FC_B_BITS;
            const int partGS = (which == 0) ? FC_A_GS : FC_B_GS;
            const long wstride = long(p.I) * long(p.D) * long(partBits) / 8;
            const long gstride = long(p.I) * long(p.D / partGS);
            const device uint8_t* W = (which == 0 ? gw : uw) + e * wstride;
            const device bfloat* SC = (which == 0 ? gs : us) + e * gstride;
            const device bfloat* BI = (which == 0 ? gb : ub) + e * gstride;
            int xoff[1] = { rowIdx * p.D };
            float res[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            #if Q4N_EXPERT_FP16 != 0
            if (partBits == 4 && ((p.D & 511) == 0)) {
              q4n_rows_exp_4bit_any(partGS, W, SC, BI, p.D, row0, p.I, x + rowIdx * p.D, 0, p.D, lane, res);
            } else if (partBits == 3 && ((p.D & 511) == 0)) {
              q4n_rows_exp_3bit_any(partGS, W, SC, BI, p.D, row0, p.I, x + rowIdx * p.D, 0, p.D, lane, res);
            } else
            #endif
            {
              q4n_rows_any_t<1>(partBits, partGS, W, SC, BI, p.D, row0, p.I, x, xoff, 0, p.D, lane, res);
            }
            Q4N_UNROLL for (int r = 0; r < 4; ++r) {
              float v = simd_sum(res[r]);
              if (lane == 0) gu[which * 16 + rg * 4 + r] = v;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (int(tid) < RG * 4) {
            const int row = int(tgp.y) * RG * 4 + int(tid);
            if (row < p.I) {
              act[(rowIdx * p.topK + slotIdx) * p.I + row] =
                  q4n_silu_mul(q4n_act(gu[int(tid)]), q4n_act(gu[16 + int(tid)]));
            }
          }
        }

        // Pair-deduplicated half of multi-row `q4n_experts_gate_up` (`F-B4`):
        // each compacted `tgp.x` takes one 2-token pair sharing expert `e` via
        // `q4n_find_expert_pair` and computes 4 output rows per simdgroup
        // (reading and unpacking each weight word ONCE across both tokens and
        // reusing each loaded activation vector across all 4 output rows).
        // Writes disjoint `(rowIdx, slotIdx)` slices of `act` from singletons,
        // so it overlaps with `q4n_experts_gate_up_rows` with zero barrier.
        kernel void q4n_experts_gate_up_rows_pair(
            device const q4n_act* x [[buffer(0)]],
            device const int* pairs [[buffer(1)]],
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
          const int u0 = q4n_find_expert_pair(pairs, p.entries, int(tgp.x), lane);
          if (u0 < 0) return;
          const long e = long(pairs[u0 * 3]);
          const int rowIdx0 = pairs[u0 * 3 + 1];
          const int slotIdx0 = pairs[u0 * 3 + 2];
          const int rowIdx1 = pairs[(u0 + 1) * 3 + 1];
          const int slotIdx1 = pairs[(u0 + 1) * 3 + 2];

          threadgroup float gu[2 * 2 * 16];
          const int RG = int(tgDims.x) / 64;
          const int rg = int(sg) / 2;
          const int which = int(sg) % 2;
          const int row0 = int(tgp.y) * RG * 4 + rg * 4;

          if (FC_A_BITS == 3 && FC_B_BITS == 3 && FC_A_GS == FC_B_GS && ((p.D & 511) == 0)) {
            const int D = p.D;
            const int in_vec_size_w = (D / 8) * 3;
            const int in_vec_size_g = D / FC_A_GS;
            const long wstride = long(p.I) * long(in_vec_size_w);
            const long gstride = long(p.I) * long(in_vec_size_g);
            const int scale_step = FC_A_GS / 16;
            const int rr[4] = {
              min(row0, p.I - 1), min(row0 + 1, p.I - 1),
              min(row0 + 2, p.I - 1), min(row0 + 3, p.I - 1)
            };
            const device uint8_t* W = (which == 0 ? gw : uw) + e * wstride + lane * 6;
            const device bfloat* SC = (which == 0 ? gs : us) + e * gstride + lane / scale_step;
            const device bfloat* BI = (which == 0 ? gb : ub) + e * gstride + lane / scale_step;
            float res[2 * 4] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            #if Q4N_EXPERT_FP16 != 0
            for (int k = 0; k < D; k += 512) {
              Q4NExpVec3 v[2];
              v[0] = q4n_load_exp_3bit(x + rowIdx0 * D + k + int(lane) * 16);
              v[1] = q4n_load_exp_3bit(x + rowIdx1 * D + k + int(lane) * 16);
              const int kw = (k / 8) * 3;
              const int kg = k / FC_A_GS;
              Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                q4n_qdot_exp_3bit_rows<2>(
                    W + rr[r] * in_vec_size_w + kw, v,
                    float(SC[rr[r] * in_vec_size_g + kg]), float(BI[rr[r] * in_vec_size_g + kg]), r, res);
              }
            }
            #else
            thread float x_thread[2 * 16];
            for (int k = 0; k < D; k += 512) {
              float sums[2];
              sums[0] = q4n_load_vector_3bit_16<device const q4n_act*, float>(
                  x + rowIdx0 * D + k + int(lane) * 16, x_thread);
              sums[1] = q4n_load_vector_3bit_16<device const q4n_act*, float>(
                  x + rowIdx1 * D + k + int(lane) * 16, x_thread + 16);
              const int kw = (k / 8) * 3;
              const int kg = k / FC_A_GS;
              Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                q4n_qdot_rows<float, 16, 3, 2>(
                    W + rr[r] * in_vec_size_w + kw, x_thread,
                    float(SC[rr[r] * in_vec_size_g + kg]), float(BI[rr[r] * in_vec_size_g + kg]),
                    sums, r, res, lane);
              }
            }
            #endif
            Q4N_UNROLL for (int t = 0; t < 2; ++t) {
              Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                float v = simd_sum(res[t * 4 + r]);
                if (lane == 0) gu[(t * 2 + which) * 16 + rg * 4 + r] = v;
              }
            }
          } else if (FC_A_BITS == 4 && FC_B_BITS == 4 && FC_A_GS == FC_B_GS && ((p.D & 511) == 0)) {
            const int D = p.D;
            const int in_vec_size_w = D / 2;
            const int in_vec_size_g = D / FC_A_GS;
            const long wstride = long(p.I) * long(in_vec_size_w);
            const long gstride = long(p.I) * long(in_vec_size_g);
            const int scale_step = FC_A_GS / 16;
            const int rr[4] = {
              min(row0, p.I - 1), min(row0 + 1, p.I - 1),
              min(row0 + 2, p.I - 1), min(row0 + 3, p.I - 1)
            };
            const device uint8_t* W = (which == 0 ? gw : uw) + e * wstride + lane * 8;
            const device bfloat* SC = (which == 0 ? gs : us) + e * gstride + lane / scale_step;
            const device bfloat* BI = (which == 0 ? gb : ub) + e * gstride + lane / scale_step;
            float res[2 * 4] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            #if Q4N_EXPERT_FP16 != 0
            for (int k = 0; k < D; k += 512) {
              Q4NExpVec4 v[2];
              v[0] = q4n_load_exp_4bit(x + rowIdx0 * D + k + int(lane) * 16);
              v[1] = q4n_load_exp_4bit(x + rowIdx1 * D + k + int(lane) * 16);
              const int kw = k / 2;
              const int kg = k / FC_A_GS;
              Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                q4n_qdot_exp_4bit_rows<2>(
                    W + rr[r] * in_vec_size_w + kw, v,
                    float(SC[rr[r] * in_vec_size_g + kg]), float(BI[rr[r] * in_vec_size_g + kg]), r, res);
              }
            }
            #else
            thread float x_thread[2 * 16];
            for (int k = 0; k < D; k += 512) {
              float sums[2];
              sums[0] = q4n_load_vector_4bit<device const q4n_act*, float>(
                  x + rowIdx0 * D + k + int(lane) * 16, x_thread);
              sums[1] = q4n_load_vector_4bit<device const q4n_act*, float>(
                  x + rowIdx1 * D + k + int(lane) * 16, x_thread + 16);
              const int kw = k / 2;
              const int kg = k / FC_A_GS;
              Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                q4n_qdot_rows<float, 16, 4, 2>(
                    W + rr[r] * in_vec_size_w + kw, x_thread,
                    float(SC[rr[r] * in_vec_size_g + kg]), float(BI[rr[r] * in_vec_size_g + kg]),
                    sums, r, res, lane);
              }
            }
            #endif
            Q4N_UNROLL for (int t = 0; t < 2; ++t) {
              Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                float v = simd_sum(res[t * 4 + r]);
                if (lane == 0) gu[(t * 2 + which) * 16 + rg * 4 + r] = v;
              }
            }
          } else {
            const int partBits = (which == 0) ? FC_A_BITS : FC_B_BITS;
            const int partGS = (which == 0) ? FC_A_GS : FC_B_GS;
            const long wstride = long(p.I) * long(p.D) * long(partBits) / 8;
            const long gstride = long(p.I) * long(p.D / partGS);
            const device uint8_t* W = (which == 0 ? gw : uw) + e * wstride;
            const device bfloat* SC = (which == 0 ? gs : us) + e * gstride;
            const device bfloat* BI = (which == 0 ? gb : ub) + e * gstride;
            int xoff[2] = { rowIdx0 * p.D, rowIdx1 * p.D };
            float res[2 * 4] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            #if Q4N_EXPERT_FP16 != 0
            if (partBits == 4 && ((p.D & 511) == 0)) {
              q4n_rows_exp_any_t<4, 2>(partGS, W, SC, BI, p.D, row0, p.I, x, xoff, 0, p.D, lane, res);
            } else if (partBits == 3 && ((p.D & 511) == 0)) {
              q4n_rows_exp_any_t<3, 2>(partGS, W, SC, BI, p.D, row0, p.I, x, xoff, 0, p.D, lane, res);
            } else
            #endif
            {
              q4n_rows_any_t<2>(partBits, partGS, W, SC, BI, p.D, row0, p.I, x, xoff, 0, p.D, lane, res);
            }
            Q4N_UNROLL for (int t = 0; t < 2; ++t) {
              Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                float v = simd_sum(res[t * 4 + r]);
                if (lane == 0) gu[(t * 2 + which) * 16 + rg * 4 + r] = v;
              }
            }
          }

          threadgroup_barrier(mem_flags::mem_threadgroup);
          const int rowsPerTG = RG * 4;
          if (int(tid) < 2 * rowsPerTG) {
            const int t = int(tid) / rowsPerTG;
            const int c = int(tid) % rowsPerTG;
            const int row = int(tgp.y) * rowsPerTG + c;
            if (row < p.I) {
              const int rIdx = (t == 0) ? rowIdx0 : rowIdx1;
              const int sIdx = (t == 0) ? slotIdx0 : slotIdx1;
              act[(rIdx * p.topK + sIdx) * p.I + row] =
                  q4n_silu_mul(q4n_act(gu[(t * 2 + 0) * 16 + c]), q4n_act(gu[(t * 2 + 1) * 16 + c]));
            }
          }
        }

        // Deduplicated + compacted routed down (`F-B4`) for 3-bit and 4-bit
        // with `I == 512`: each simdgroup takes one compacted 1-or-2-token
        // expert chunk via `q4n_find_expert_chunk2`, hoisting pre-scaled
        // `x_thread` / `Q4NExpVec` in registers across all 8 quads and reading
        // each expert's weight matrix ONCE per pair (high occupancy, zero stack
        // spills, parallel `len >= 3` execution, 0 bit diffs vs single-row).
        kernel void q4n_experts_down_rows_512(
            device const q4n_act* act [[buffer(0)]],
            device const int* pairs [[buffer(1)]],
            device const uint8_t* dw [[buffer(2)]],
            device const bfloat* ds [[buffer(3)]],
            device const bfloat* db [[buffer(4)]],
            device float* downOut [[buffer(5)]],
            constant Q4NParams& p [[buffer(6)]],
            uint2 tgp [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          constexpr int QUADS = 8;
          const int targetChunk = int(tgp.y) * 8 + int(sg);
          const int u0 = q4n_find_expert_chunk2(pairs, p.entries, targetChunk, lane);
          if (u0 < 0) return;
          const int eInt = pairs[u0 * 3];
          const bool hasSecond = (u0 + 1 < p.entries) && (pairs[(u0 + 1) * 3] == eInt);
          const long e = long(eInt);
          const int rowBase = int(tgp.x) * 4 * QUADS;
          const int pairSlot0 = pairs[u0 * 3 + 1] * p.topK + pairs[u0 * 3 + 2];
          const int pairSlot1 = hasSecond ? (pairs[(u0 + 1) * 3 + 1] * p.topK + pairs[(u0 + 1) * 3 + 2]) : pairSlot0;
          const int xbase0 = pairSlot0 * 512;
          const int xbase1 = pairSlot1 * 512;
          const long outBase0 = long(pairSlot0) * p.D;
          const long outBase1 = long(pairSlot1) * p.D;
          typedef float U;

          if (FC_A_BITS == 4) {
            const long wstride = long(p.D) * 256;
            const long gstride = long(p.D) * (512 / FC_A_GS);
            const int in_vec_size_g = 512 / FC_A_GS;
            const device uint8_t* ws = dw + e * wstride + lane * 8;
            const device bfloat* sc = ds + e * gstride + lane / (FC_A_GS / 16);
            const device bfloat* bi = db + e * gstride + lane / (FC_A_GS / 16);
            if (!hasSecond) {
              #if Q4N_EXPERT_FP16 != 0
              const Q4NExpVec4 v_exp = q4n_load_exp_4bit(act + xbase0 + int(lane) * 16);
              for (int q = 0; q < QUADS; ++q) {
                const int row0 = rowBase + 4 * q;
                if (row0 >= p.D) break;
                Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                  const int row = min(row0 + r, p.D - 1);
                  float v = simd_sum(q4n_qdot_exp_4bit(
                      ws + row * 256, v_exp, float(sc[row * in_vec_size_g]),
                      float(bi[row * in_vec_size_g])));
                  if (lane == 0 && row0 + r < p.D) downOut[outBase0 + row0 + r] = v;
                }
              }
              #else
              thread U x_thread[16];
              const U sum = q4n_load_vector_4bit<device const q4n_act*, U>(
                  act + xbase0 + int(lane) * 16, x_thread);
              for (int q = 0; q < QUADS; ++q) {
                const int row0 = rowBase + 4 * q;
                if (row0 >= p.D) break;
                Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                  const int row = min(row0 + r, p.D - 1);
                  float v = simd_sum(q4n_qdot_4bit_u32<U>(
                      ws + row * 256, x_thread, float(sc[row * in_vec_size_g]),
                      float(bi[row * in_vec_size_g]), sum));
                  if (lane == 0 && row0 + r < p.D) downOut[outBase0 + row0 + r] = v;
                }
              }
              #endif
            } else {
              #if Q4N_EXPERT_FP16 != 0
              Q4NExpVec4 v[2];
              v[0] = q4n_load_exp_4bit(act + xbase0 + int(lane) * 16);
              v[1] = q4n_load_exp_4bit(act + xbase1 + int(lane) * 16);
              for (int q = 0; q < QUADS; ++q) {
                const int row0 = rowBase + 4 * q;
                if (row0 >= p.D) break;
                Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                  const int row = min(row0 + r, p.D - 1);
                  float tmp[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                  q4n_qdot_exp_4bit_rows<2>(
                      ws + row * 256, v, float(sc[row * in_vec_size_g]),
                      float(bi[row * in_vec_size_g]), 0, tmp);
                  float v0 = simd_sum(tmp[0]);
                  float v1 = simd_sum(tmp[4]);
                  if (lane == 0 && row0 + r < p.D) {
                    downOut[outBase0 + row0 + r] = v0;
                    downOut[outBase1 + row0 + r] = v1;
                  }
                }
              }
              #else
              thread U x_thread[2 * 16];
              U sums[2];
              sums[0] = q4n_load_vector_4bit<device const q4n_act*, U>(
                  act + xbase0 + int(lane) * 16, x_thread);
              sums[1] = q4n_load_vector_4bit<device const q4n_act*, U>(
                  act + xbase1 + int(lane) * 16, x_thread + 16);
              for (int q = 0; q < QUADS; ++q) {
                const int row0 = rowBase + 4 * q;
                if (row0 >= p.D) break;
                Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                  const int row = min(row0 + r, p.D - 1);
                  float tmp[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                  q4n_qdot_rows<U, 16, 4, 2>(
                      ws + row * 256, x_thread, float(sc[row * in_vec_size_g]),
                      float(bi[row * in_vec_size_g]), sums, 0, tmp, lane);
                  float v0 = simd_sum(tmp[0]);
                  float v1 = simd_sum(tmp[4]);
                  if (lane == 0 && row0 + r < p.D) {
                    downOut[outBase0 + row0 + r] = v0;
                    downOut[outBase1 + row0 + r] = v1;
                  }
                }
              }
              #endif
            }
          } else {
            // 3-bit routed down (I == 512): PACKS = 2 (16 weights = 6 bytes).
            const long wstride = long(p.D) * 192;
            const long gstride = long(p.D) * (512 / FC_A_GS);
            const int in_vec_size_g = 512 / FC_A_GS;
            const device uint8_t* ws = dw + e * wstride + lane * 6;
            const device bfloat* sc = ds + e * gstride + lane / (FC_A_GS / 16);
            const device bfloat* bi = db + e * gstride + lane / (FC_A_GS / 16);
            if (!hasSecond) {
              #if Q4N_EXPERT_FP16 != 0
              const Q4NExpVec3 v_exp = q4n_load_exp_3bit(act + xbase0 + int(lane) * 16);
              for (int q = 0; q < QUADS; ++q) {
                const int row0 = rowBase + 4 * q;
                if (row0 >= p.D) break;
                Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                  const int row = min(row0 + r, p.D - 1);
                  float v = simd_sum(q4n_qdot_exp_3bit(
                      ws + row * 192, v_exp,
                      float(sc[row * in_vec_size_g]), float(bi[row * in_vec_size_g])));
                  if (lane == 0 && row0 + r < p.D) downOut[outBase0 + row0 + r] = v;
                }
              }
              #else
              thread U x_thread[16];
              const U sum = q4n_load_vector_3bit_16<device const q4n_act*, U>(
                  act + xbase0 + int(lane) * 16, x_thread);
              for (int q = 0; q < QUADS; ++q) {
                const int row0 = rowBase + 4 * q;
                if (row0 >= p.D) break;
                Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                  const int row = min(row0 + r, p.D - 1);
                  float v = simd_sum(q4n_qdot_3bit_u16<U>(
                      ws + row * 192, x_thread,
                      float(sc[row * in_vec_size_g]), float(bi[row * in_vec_size_g]), sum));
                  if (lane == 0 && row0 + r < p.D) downOut[outBase0 + row0 + r] = v;
                }
              }
              #endif
            } else {
              #if Q4N_EXPERT_FP16 != 0
              Q4NExpVec3 v[2];
              v[0] = q4n_load_exp_3bit(act + xbase0 + int(lane) * 16);
              v[1] = q4n_load_exp_3bit(act + xbase1 + int(lane) * 16);
              for (int q = 0; q < QUADS; ++q) {
                const int row0 = rowBase + 4 * q;
                if (row0 >= p.D) break;
                Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                  const int row = min(row0 + r, p.D - 1);
                  float tmp[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                  q4n_qdot_exp_3bit_rows<2>(
                      ws + row * 192, v,
                      float(sc[row * in_vec_size_g]), float(bi[row * in_vec_size_g]), 0, tmp);
                  float v0 = simd_sum(tmp[0]);
                  float v1 = simd_sum(tmp[4]);
                  if (lane == 0 && row0 + r < p.D) {
                    downOut[outBase0 + row0 + r] = v0;
                    downOut[outBase1 + row0 + r] = v1;
                  }
                }
              }
              #else
              thread U x_thread[2 * 16];
              U sums[2];
              sums[0] = q4n_load_vector_3bit_16<device const q4n_act*, U>(
                  act + xbase0 + int(lane) * 16, x_thread);
              sums[1] = q4n_load_vector_3bit_16<device const q4n_act*, U>(
                  act + xbase1 + int(lane) * 16, x_thread + 16);
              for (int q = 0; q < QUADS; ++q) {
                const int row0 = rowBase + 4 * q;
                if (row0 >= p.D) break;
                Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                  const int row = min(row0 + r, p.D - 1);
                  float tmp[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                  q4n_qdot_rows<U, 16, 3, 2>(
                      ws + row * 192, x_thread,
                      float(sc[row * in_vec_size_g]), float(bi[row * in_vec_size_g]),
                      sums, 0, tmp, lane);
                  float v0 = simd_sum(tmp[0]);
                  float v1 = simd_sum(tmp[4]);
                  if (lane == 0 && row0 + r < p.D) {
                    downOut[outBase0 + row0 + r] = v0;
                    downOut[outBase1 + row0 + r] = v1;
                  }
                }
              }
              #endif
            }
          }
        }

        // Deduplicated + compacted generic routed down (`F-B4`) when down is
        // not 3/4-bit or I != 512.
        kernel void q4n_experts_down_rows(
            device const q4n_act* act [[buffer(0)]],
            device const int* pairs [[buffer(1)]],
            device const uint8_t* dw [[buffer(2)]],
            device const bfloat* ds [[buffer(3)]],
            device const bfloat* db [[buffer(4)]],
            device float* downOut [[buffer(5)]],
            constant Q4NParams& p [[buffer(6)]],
            uint2 tgp [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          constexpr int QUADS = 8;
          const int targetGroup = int(tgp.y) * 8 + int(sg);
          const int u0 = q4n_find_expert_group(pairs, p.entries, targetGroup, lane);
          if (u0 < 0) return;
          const int eInt = pairs[u0 * 3];
          int groupLen = 1;
          while (u0 + groupLen < p.entries && pairs[(u0 + groupLen) * 3] == eInt) ++groupLen;
          const long e = long(eInt);
          const long wstride = long(p.D) * long(p.I) * long(p.downBits) / 8;
          const long gstride = long(p.D) * long(p.I / p.downGS);
          const device uint8_t* W = dw + e * wstride;
          const device bfloat* SC = ds + e * gstride;
          const device bfloat* BI = db + e * gstride;
          const int rowBase = int(tgp.x) * 4 * QUADS;

          for (int base = 0; base < groupLen; base += 4) {
            const int chunk = min(4, groupLen - base);
            int xoff[4];
            long outBases[4];
            Q4N_UNROLL for (int t = 0; t < 4; ++t) {
              if (t < chunk) {
                device const int* pr = pairs + (u0 + base + t) * 3;
                const int pairSlot = pr[1] * p.topK + pr[2];
                xoff[t] = pairSlot * p.I;
                outBases[t] = long(pairSlot) * p.D;
              } else {
                xoff[t] = 0;
                outBases[t] = 0;
              }
            }
            for (int q = 0; q < QUADS; ++q) {
              const int row0 = rowBase + 4 * q;
              if (row0 >= p.D) break;
              float res[4 * 4];
              Q4N_UNROLL for (int i = 0; i < 16; ++i) res[i] = 0.0f;
              #if Q4N_EXPERT_FP16 != 0
              #define Q4N_DN_GEN(G) do { \\
                if (FC_A_BITS == 4 && ((p.I & 511) == 0)) { \\
                  q4n_rows_exp_any_t<4, G>(FC_A_GS, W, SC, BI, p.I, row0, p.D, act, xoff, 0, p.I, lane, res); \\
                } else if (FC_A_BITS == 3 && ((p.I & 511) == 0)) { \\
                  q4n_rows_exp_any_t<3, G>(FC_A_GS, W, SC, BI, p.I, row0, p.D, act, xoff, 0, p.I, lane, res); \\
                } else { \\
                  q4n_rows_any_t<G>(FC_A_BITS, FC_A_GS, W, SC, BI, p.I, row0, p.D, act, xoff, 0, p.I, lane, res); \\
                } \\
              } while (0)
              switch (chunk) {
                case 1: Q4N_DN_GEN(1); break;
                case 2: Q4N_DN_GEN(2); break;
                case 3: Q4N_DN_GEN(3); break;
                default: Q4N_DN_GEN(4); break;
              }
              #undef Q4N_DN_GEN
              #else
              switch (chunk) {
                case 1: q4n_rows_any_t<1>(FC_A_BITS, FC_A_GS, W, SC, BI, p.I, row0, p.D, act, xoff, 0, p.I, lane, res); break;
                case 2: q4n_rows_any_t<2>(FC_A_BITS, FC_A_GS, W, SC, BI, p.I, row0, p.D, act, xoff, 0, p.I, lane, res); break;
                case 3: q4n_rows_any_t<3>(FC_A_BITS, FC_A_GS, W, SC, BI, p.I, row0, p.D, act, xoff, 0, p.I, lane, res); break;
                default: q4n_rows_any_t<4>(FC_A_BITS, FC_A_GS, W, SC, BI, p.I, row0, p.D, act, xoff, 0, p.I, lane, res); break;
              }
              #endif
              Q4N_UNROLL for (int t = 0; t < 4; ++t) {
                if (t < chunk) {
                  Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                    float v = simd_sum(res[t * 4 + r]);
                    if (lane == 0 && row0 + r < p.D) downOut[outBases[t] + row0 + r] = v;
                  }
                }
              }
            }
          }
        }

        // Hoisted Is == 512, downQuads == 2 shared expert down across `G <= 2`
        // rows (`F-B5` + `F-B6`): hoists both 256-element halves of `sharedAct`
        // ONCE across all 8 output columns and reduces each column immediately
        // (avoiding a 32-float live accumulator array), keeping high occupancy
        // while matching single-row `q4n_down_512_sg` bit-for-bit.
        template <int G>
        inline void q4n_combine_shared_512_pass(
            device const q4n_act* sharedAct, device const uint8_t* sw, device const bfloat* ss,
            device const bfloat* sb, int rowBase, int D, int t0, uint lane, threadgroup float* red) {
          if (FC_B_BITS == 8) {
            const int in_vec_size_g = 512 / FC_B_GS;
            const int gstep = 256 / FC_B_GS;
            const device uint8_t* ws0 = sw + lane * 8;
            const device bfloat* sc0 = ss + lane / (FC_B_GS / 8);
            const device bfloat* bi0 = sb + lane / (FC_B_GS / 8);
            #if Q4N_EXPERT_FP16 != 0
            Q4NExpVec8 v0[G], v1[G];
            Q4N_UNROLL for (int t = 0; t < G; ++t) {
              v0[t] = q4n_load_exp_8bit(sharedAct + (t0 + t) * 512 + int(lane) * 8);
              v1[t] = q4n_load_exp_8bit(sharedAct + (t0 + t) * 512 + 256 + int(lane) * 8);
            }
            for (int c = 0; c < 8; ++c) {
              const int row = min(rowBase + c, D - 1);
              const int goff = row * in_vec_size_g;
              float tmp[G * 4];
              Q4N_UNROLL for (int t = 0; t < G; ++t) tmp[t * 4] = 0.0f;
              q4n_qdot_exp_8bit_rows<G>(
                  ws0 + row * 512, v0, float(sc0[goff]), float(bi0[goff]), 0, tmp);
              q4n_qdot_exp_8bit_rows<G>(
                  ws0 + row * 512 + 256, v1, float(sc0[goff + gstep]), float(bi0[goff + gstep]), 0, tmp);
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                float v = simd_sum(tmp[t * 4]);
                if (lane == 0) red[(t0 + t) * 16 + c] = v;
              }
            }
            #else
            thread float x0[G * 8], x1[G * 8];
            float sum0[G], sum1[G];
            Q4N_UNROLL for (int t = 0; t < G; ++t) {
              sum0[t] = q4n_load_vector_8bit<device const q4n_act*, float>(
                  sharedAct + (t0 + t) * 512 + int(lane) * 8, x0 + t * 8);
              sum1[t] = q4n_load_vector_8bit<device const q4n_act*, float>(
                  sharedAct + (t0 + t) * 512 + 256 + int(lane) * 8, x1 + t * 8);
            }
            for (int c = 0; c < 8; ++c) {
              const int row = min(rowBase + c, D - 1);
              const int goff = row * in_vec_size_g;
              float tmp[G * 4];
              Q4N_UNROLL for (int t = 0; t < G; ++t) tmp[t * 4] = 0.0f;
              q4n_qdot_rows<float, 8, 8, G>(
                  ws0 + row * 512, x0, float(sc0[goff]), float(bi0[goff]), sum0, 0, tmp, lane);
              q4n_qdot_rows<float, 8, 8, G>(
                  ws0 + row * 512 + 256, x1, float(sc0[goff + gstep]), float(bi0[goff + gstep]), sum1, 0, tmp, lane);
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                float v = simd_sum(tmp[t * 4]);
                if (lane == 0) red[(t0 + t) * 16 + c] = v;
              }
            }
            #endif
          } else if (FC_B_BITS == 4) {
            const int in_vec_size_g = 512 / FC_B_GS;
            const device uint8_t* ws = sw + lane * 8;
            const device bfloat* sc = ss + lane / (FC_B_GS / 16);
            const device bfloat* bi = sb + lane / (FC_B_GS / 16);
            #if Q4N_EXPERT_FP16 != 0
            Q4NExpVec4 v[G];
            Q4N_UNROLL for (int t = 0; t < G; ++t) {
              v[t] = q4n_load_exp_4bit(sharedAct + (t0 + t) * 512 + int(lane) * 16);
            }
            for (int c = 0; c < 8; ++c) {
              const int row = min(rowBase + c, D - 1);
              float tmp[G * 4];
              Q4N_UNROLL for (int t = 0; t < G; ++t) tmp[t * 4] = 0.0f;
              q4n_qdot_exp_4bit_rows<G>(
                  ws + row * 256, v, float(sc[row * in_vec_size_g]), float(bi[row * in_vec_size_g]), 0, tmp);
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                float vv = simd_sum(tmp[t * 4]);
                if (lane == 0) red[(t0 + t) * 16 + c] = vv;
              }
            }
            #else
            thread float x_thread[G * 16];
            float sums[G];
            Q4N_UNROLL for (int t = 0; t < G; ++t) {
              sums[t] = q4n_load_vector_4bit<device const q4n_act*, float>(
                  sharedAct + (t0 + t) * 512 + int(lane) * 16, x_thread + t * 16);
            }
            for (int c = 0; c < 8; ++c) {
              const int row = min(rowBase + c, D - 1);
              float tmp[G * 4];
              Q4N_UNROLL for (int t = 0; t < G; ++t) tmp[t * 4] = 0.0f;
              q4n_qdot_rows<float, 16, 4, G>(
                  ws + row * 256, x_thread, float(sc[row * in_vec_size_g]), float(bi[row * in_vec_size_g]),
                  sums, 0, tmp, lane);
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                float vv = simd_sum(tmp[t * 4]);
                if (lane == 0) red[(t0 + t) * 16 + c] = vv;
              }
            }
            #endif
          } else if (FC_B_BITS == 3) {
            const int in_vec_size_g = 512 / FC_B_GS;
            const device uint8_t* ws = sw + lane * 6;
            const device bfloat* sc = ss + lane / (FC_B_GS / 16);
            const device bfloat* bi = sb + lane / (FC_B_GS / 16);
            #if Q4N_EXPERT_FP16 != 0
            Q4NExpVec3 v[G];
            Q4N_UNROLL for (int t = 0; t < G; ++t) {
              v[t] = q4n_load_exp_3bit(sharedAct + (t0 + t) * 512 + int(lane) * 16);
            }
            for (int c = 0; c < 8; ++c) {
              const int row = min(rowBase + c, D - 1);
              float tmp[G * 4];
              Q4N_UNROLL for (int t = 0; t < G; ++t) tmp[t * 4] = 0.0f;
              q4n_qdot_exp_3bit_rows<G>(
                  ws + row * 192, v, float(sc[row * in_vec_size_g]), float(bi[row * in_vec_size_g]), 0, tmp);
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                float vv = simd_sum(tmp[t * 4]);
                if (lane == 0) red[(t0 + t) * 16 + c] = vv;
              }
            }
            #else
            thread float x_thread[G * 16];
            float sums[G];
            Q4N_UNROLL for (int t = 0; t < G; ++t) {
              sums[t] = q4n_load_vector_3bit_16<device const q4n_act*, float>(
                  sharedAct + (t0 + t) * 512 + int(lane) * 16, x_thread + t * 16);
            }
            for (int c = 0; c < 8; ++c) {
              const int row = min(rowBase + c, D - 1);
              float tmp[G * 4];
              Q4N_UNROLL for (int t = 0; t < G; ++t) tmp[t * 4] = 0.0f;
              q4n_qdot_rows<float, 16, 3, G>(
                  ws + row * 192, x_thread, float(sc[row * in_vec_size_g]), float(bi[row * in_vec_size_g]),
                  sums, 0, tmp, lane);
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                float vv = simd_sum(tmp[t * 4]);
                if (lane == 0) red[(t0 + t) * 16 + c] = vv;
              }
            }
            #endif
          } else {
            const int in_vec_size_w = 512 * FC_B_BITS / 8;
            const int block_w = 256 * FC_B_BITS / 8;
            const int in_vec_size_g = 512 / FC_B_GS;
            const int gstep = 256 / FC_B_GS;
            const device uint8_t* ws0 = sw + lane * FC_B_BITS;
            const device bfloat* sc0 = ss + lane / (FC_B_GS / 8);
            const device bfloat* bi0 = sb + lane / (FC_B_GS / 8);
            thread float x0[G * 8], x1[G * 8];
            float sum0[G], sum1[G];
            Q4N_UNROLL for (int t = 0; t < G; ++t) {
              sum0[t] = q4n_load_vector_8bit<device const q4n_act*, float>(
                  sharedAct + (t0 + t) * 512 + int(lane) * 8, x0 + t * 8);
              sum1[t] = q4n_load_vector_8bit<device const q4n_act*, float>(
                  sharedAct + (t0 + t) * 512 + 256 + int(lane) * 8, x1 + t * 8);
            }
            for (int c = 0; c < 8; ++c) {
              const int row = min(rowBase + c, D - 1);
              const int goff = row * in_vec_size_g;
              float tmp[G * 4];
              Q4N_UNROLL for (int t = 0; t < G; ++t) tmp[t * 4] = 0.0f;
              if (FC_B_BITS == 6) {
                q4n_qdot_rows<float, 8, 6, G>(
                    ws0 + row * in_vec_size_w, x0, float(sc0[goff]), float(bi0[goff]), sum0, 0, tmp, lane);
                q4n_qdot_rows<float, 8, 6, G>(
                    ws0 + row * in_vec_size_w + block_w, x1, float(sc0[goff + gstep]), float(bi0[goff + gstep]),
                    sum1, 0, tmp, lane);
              } else {
                q4n_qdot_rows<float, 8, 5, G>(
                    ws0 + row * in_vec_size_w, x0, float(sc0[goff]), float(bi0[goff]), sum0, 0, tmp, lane);
                q4n_qdot_rows<float, 8, 5, G>(
                    ws0 + row * in_vec_size_w + block_w, x1, float(sc0[goff + gstep]), float(bi0[goff + gstep]),
                    sum1, 0, tmp, lane);
              }
              Q4N_UNROLL for (int t = 0; t < G; ++t) {
                float vv = simd_sum(tmp[t * 4]);
                if (lane == 0) red[(t0 + t) * 16 + c] = vv;
              }
            }
          }
        }

        #if (!defined(Q4N_F32) || !Q4N_F32) && Q4N_EXPERT_FP16 == 0
        template <int BITS, int G>
        inline void q4n_combine_shared_512_xtg_pass(
            device const q4n_act* sharedAct, device const uint8_t* sw, device const bfloat* ss,
            device const bfloat* sb, int rowBase, int D, int t0, uint lane,
            threadgroup float* red, threadgroup ushort4* x_tg, threadgroup float* sm_tg) {
          int xoff[G];
          Q4N_UNROLL for (int t = 0; t < G; ++t) xoff[t] = (t0 + t) * 512;
          q4n_stage_xtg_16<BITS, G>(sharedAct, xoff, 0, lane, 0, 1, x_tg, sm_tg);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          constexpr int rowBytes = (BITS == 4) ? 256 : 192;
          constexpr int laneBytes = (BITS == 4) ? 8 : 6;
          const int in_vec_size_g = 512 / FC_B_GS;
          const device uint8_t* ws = sw + lane * laneBytes;
          const device bfloat* sc = ss + int(lane) / (FC_B_GS / 16);
          const device bfloat* bi = sb + int(lane) / (FC_B_GS / 16);
          for (int c = 0; c < 8; ++c) {
            const int row = min(rowBase + c, D - 1);
            float tmp[G * 4];
            Q4N_UNROLL for (int t = 0; t < G; ++t) tmp[t * 4] = 0.0f;
            q4n_qdot_xtg_16<BITS, G>(
                ws + row * rowBytes, float(sc[row * in_vec_size_g]), float(bi[row * in_vec_size_g]),
                lane, x_tg, sm_tg, 0, tmp);
            Q4N_UNROLL for (int t = 0; t < G; ++t) {
              float vv = simd_sum(tmp[t * 4]);
              if (lane == 0) red[(t0 + t) * 16 + c] = vv;
            }
          }
        }
        #endif

        // The rest of q4n_experts_down_update for every row: the shared
        // expert's down (hoisted across all 8 columns and read once per group
        // of rows at Is == 512), then each row's weighted sum of its routed
        // downs in slot order, the gated shared term and the residual update,
        // for 4 * downQuads columns.
        template <int T>
        inline void q4n_experts_combine_rows_t(
            device const float* downOut, device const q4n_act* sharedAct, device const q4n_act* seg,
            device const q4n_act* weights, device const uint8_t* sw, device const bfloat* ss,
            device const bfloat* sb, device const q4n_act* H, device const q4n_act* low, device q4n_act* Hout,
            constant Q4NParams& p, uint tg, uint tid, uint lane, threadgroup float* red,
            threadgroup ushort4* x_tg, threadgroup float* sm_tg) {
          const int rowBase = int(tg) * 4 * p.downQuads;
          if (p.Is == 512 && p.downQuads == 2) {
            #if (!defined(Q4N_F32) || !Q4N_F32) && Q4N_EXPERT_FP16 == 0
            if (x_tg != nullptr) {
              constexpr int G = (T <= 4) ? T : 4;
              constexpr int full = (T / G) * G;
              constexpr int rem = T - full;
              if (FC_B_BITS == 4) {
                Q4N_UNROLL for (int t0 = 0; t0 < full; t0 += G) {
                  q4n_combine_shared_512_xtg_pass<4, G>(sharedAct, sw, ss, sb, rowBase, p.D, t0, lane, red, x_tg, sm_tg);
                }
                if (rem == 1) {
                  q4n_combine_shared_512_xtg_pass<4, 1>(sharedAct, sw, ss, sb, rowBase, p.D, full, lane, red, x_tg, sm_tg);
                } else if (rem == 2) {
                  q4n_combine_shared_512_xtg_pass<4, 2>(sharedAct, sw, ss, sb, rowBase, p.D, full, lane, red, x_tg, sm_tg);
                } else if (rem == 3) {
                  q4n_combine_shared_512_xtg_pass<4, 3>(sharedAct, sw, ss, sb, rowBase, p.D, full, lane, red, x_tg, sm_tg);
                }
              } else {
                Q4N_UNROLL for (int t0 = 0; t0 < full; t0 += G) {
                  q4n_combine_shared_512_xtg_pass<3, G>(sharedAct, sw, ss, sb, rowBase, p.D, t0, lane, red, x_tg, sm_tg);
                }
                if (rem == 1) {
                  q4n_combine_shared_512_xtg_pass<3, 1>(sharedAct, sw, ss, sb, rowBase, p.D, full, lane, red, x_tg, sm_tg);
                } else if (rem == 2) {
                  q4n_combine_shared_512_xtg_pass<3, 2>(sharedAct, sw, ss, sb, rowBase, p.D, full, lane, red, x_tg, sm_tg);
                } else if (rem == 3) {
                  q4n_combine_shared_512_xtg_pass<3, 3>(sharedAct, sw, ss, sb, rowBase, p.D, full, lane, red, x_tg, sm_tg);
                }
              }
            } else
            #endif
            {
              constexpr int G = (T <= 2) ? T : 2;
              constexpr int full = (T / G) * G;
              constexpr int rem = T - full;
              Q4N_UNROLL for (int t0 = 0; t0 < full; t0 += G) {
                q4n_combine_shared_512_pass<G>(sharedAct, sw, ss, sb, rowBase, p.D, t0, lane, red);
              }
              if (rem == 1) {
                q4n_combine_shared_512_pass<1>(sharedAct, sw, ss, sb, rowBase, p.D, full, lane, red);
              }
            }
          } else {
            int xoff[T];
            Q4N_UNROLL for (int t = 0; t < T; ++t) xoff[t] = t * p.Is;
            for (int q = 0; q < p.downQuads; ++q) {
              const int row0 = rowBase + 4 * q;
              float res[T * 4];
              Q4N_UNROLL for (int i = 0; i < T * 4; ++i) res[i] = 0.0f;
              #if Q4N_EXPERT_FP16 != 0
              if (FC_B_BITS == 8 && ((p.Is & 255) == 0)) {
                q4n_rows_exp_any_t<8, T, 4>(FC_B_GS, sw, ss, sb, p.Is, row0, p.D, sharedAct, xoff, 0, p.Is, lane, res);
              } else if (FC_B_BITS == 4 && ((p.Is & 511) == 0)) {
                q4n_rows_exp_any_t<4, T, 2>(FC_B_GS, sw, ss, sb, p.Is, row0, p.D, sharedAct, xoff, 0, p.Is, lane, res);
              } else if (FC_B_BITS == 3 && ((p.Is & 511) == 0)) {
                q4n_rows_exp_any_t<3, T, 2>(FC_B_GS, sw, ss, sb, p.Is, row0, p.D, sharedAct, xoff, 0, p.Is, lane, res);
              } else
              #endif
              {
                q4n_rows_any_t<T>(FC_B_BITS, FC_B_GS, sw, ss, sb, p.Is, row0, p.D, sharedAct, xoff, 0, p.Is, lane, res);
              }
              Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                Q4N_UNROLL for (int t = 0; t < T; ++t) {
                  float v = simd_sum(res[t * 4 + r]);
                  if (lane == 0) red[t * 16 + 4 * q + r] = v;
                }
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const int columns = 4 * p.downQuads;
          for (int idx = int(tid); idx < columns * T; idx += 32) {
            const int t = idx / columns;
            const int c = idx % columns;
            const int d = rowBase + c;
            if (d < p.D) {
              q4n_act routed = q4n_act(0.0f);
              for (int j = 0; j < p.topK; ++j) {
                const float down = downOut[long(t * p.topK + j) * p.D + d];
                const q4n_act term = q4n_act(float(q4n_act(down)) * float(weights[t * p.topK + j]));
                routed = q4n_act(float(routed) + float(term));
              }
              const q4n_act gate = q4n_act(q4n_sigmoid(float(seg[t])));
              const q4n_act shared = q4n_act(float(gate) * float(q4n_act(red[t * 16 + c])));
              const q4n_act y = q4n_act(float(routed) + float(shared));
              const long stride = long(p.S) * p.D;
              q4n_update(H + t * stride, low + t * p.mixRows + p.L, Hout + t * stride, d, y, p.S, p.D);
            }
          }
        }

        kernel void q4n_experts_combine_rows(
            device const float* downOut [[buffer(0)]],
            device const q4n_act* sharedAct [[buffer(1)]],
            device const q4n_act* seg [[buffer(2)]],
            device const q4n_act* weights [[buffer(3)]],
            device const uint8_t* sw [[buffer(4)]],
            device const bfloat* ss [[buffer(5)]],
            device const bfloat* sb [[buffer(6)]],
            device const q4n_act* H [[buffer(7)]],
            device const q4n_act* low [[buffer(8)]],
            device q4n_act* Hout [[buffer(9)]],
            constant Q4NParams& p [[buffer(10)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup float red[8 * 16];
          #if (!defined(Q4N_F32) || !Q4N_F32) && Q4N_EXPERT_FP16 == 0
          if (FC_ROWS >= 3 && (FC_B_BITS == 3 || FC_B_BITS == 4)) {
            threadgroup ushort4 x_tg[4 * 4 * 32];
            threadgroup float sm_tg[4 * 32];
            #define Q4N_CALL(T) q4n_experts_combine_rows_t<T>(downOut, sharedAct, seg, weights, sw, ss, sb, H, low, \\
                Hout, p, tg, tid, lane, red, x_tg, sm_tg)
            Q4N_ROWS_GE3(Q4N_CALL)
            #undef Q4N_CALL
            return;
          }
          #endif
          #define Q4N_CALL(T) q4n_experts_combine_rows_t<T>(downOut, sharedAct, seg, weights, sw, ss, sb, H, low, \\
              Hout, p, tg, tid, lane, red, nullptr, nullptr)
          Q4N_ROWS(Q4N_CALL)
          #undef Q4N_CALL
        }

        // ---- M = 5...8 simdgroup_matrix (qmv_mma) and Apple10 NAX fast paths ----

        #if defined(Q4N_USE_NAX) && Q4N_USE_NAX
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace mpp::tensor_ops;
        typedef q4n_act q4n_mma_a;
        #define Q4N_MMA_M 16
        #else
        #include <metal_simdgroup_matrix>
        typedef float q4n_mma_a;
        #define Q4N_MMA_M 8
        #endif
        #define Q4N_MMA_A_STRIDE (Q4N_MMA_M * 32)

        #define Q4N_ROWS_MMA(CALL) \\
          switch (FC_ROWS) { \\
            case 5: CALL(5); break; \\
            case 6: CALL(6); break; \\
            case 7: CALL(7); break; \\
            default: CALL(8); break; \\
          }

        #if defined(Q4N_USE_NAX) && Q4N_USE_NAX
        static constexpr constant matmul2d_descriptor q4n_nax_desc = matmul2d_descriptor(
            16, 8, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        using q4n_nax_op = matmul2d<q4n_nax_desc, metal::execution_simdgroup>;
        using q4n_nax_a_t = metal::tensor<threadgroup q4n_mma_a, metal::extents<int32_t, 32, 16>, metal::tensor_inline>;
        using q4n_nax_b_t = metal::tensor<threadgroup float, metal::extents<int32_t, 32, 8>, metal::tensor_inline>;
        using q4n_nax_c_t = metal::tensor<threadgroup float, metal::extents<int32_t, 8, 16>, metal::tensor_inline>;
        #define Q4N_MMA_INIT(acc) \\
          q4n_nax_op q4n_op_; \\
          auto acc = q4n_op_.get_destination_cooperative_tensor<q4n_nax_a_t, q4n_nax_b_t, float>(); \\
          Q4N_UNROLL for (uint16_t q4n_i_ = 0; q4n_i_ < acc.get_capacity(); ++q4n_i_) { \\
            if (acc.is_valid_element(q4n_i_)) acc[q4n_i_] = 0.0f; \\
          }
        #define Q4N_MMA_ACCUM(acc, aTile, bTile) \\
          do { \\
            q4n_nax_a_t q4n_tA_((aTile), metal::extents<int32_t, 32, 16>()); \\
            q4n_nax_b_t q4n_tB_((bTile), metal::extents<int32_t, 32, 8>()); \\
            q4n_op_.run(q4n_tA_, q4n_tB_, (acc)); \\
          } while (0)
        #define Q4N_MMA_STORE(acc, cTile) \\
          do { \\
            q4n_nax_c_t q4n_tC_((cTile), metal::extents<int32_t, 8, 16>()); \\
            (acc).store(q4n_tC_); \\
          } while (0)
        #else
        #define Q4N_MMA_INIT(acc) \\
          simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f)
        #define Q4N_MMA_ACCUM(acc, aTile, bTile) \\
          do { \\
            simdgroup_float8x8 q4n_mA_, q4n_mB_; \\
            Q4N_UNROLL for (int q4n_ks_ = 0; q4n_ks_ < 32; q4n_ks_ += 8) { \\
              simdgroup_load(q4n_mA_, (aTile) + q4n_ks_, 32, ulong2(0, 0), false); \\
              simdgroup_load(q4n_mB_, (bTile) + q4n_ks_, 32, ulong2(0, 0), true); \\
              simdgroup_multiply_accumulate((acc), q4n_mA_, q4n_mB_, (acc)); \\
            } \\
          } while (0)
        #define Q4N_MMA_STORE(acc, cTile) \\
          simdgroup_store((acc), (cTile), 8, ulong2(0, 0), false)
        #endif

        // Dequantizes 8 contiguous K-elements for one lane (r = lane >> 2, c = (lane & 3) << 3)
        // of an 8 x 32 weight tile into threadgroup `bTile[r * 32 + c + 0..7]`.
        template <int BITS, int GS>
        inline void q4n_dequant_b8_lane(
            const device uint8_t* wRow, const device bfloat* sRow, const device bfloat* bRow,
            int k, uint lane, threadgroup float* bTile) {
          const int r = int(lane) >> 2;
          const int c = (int(lane) & 3) << 3;
          const int kc = k + c;
          const int gIdx = kc / GS;
          const float s = float(sRow[gIdx]);
          const float b = float(bRow[gIdx]);
          threadgroup float* dst = bTile + r * 32 + c;
          if (BITS == 8) {
            const device uchar4* ws = (const device uchar4*)(wRow + kc);
            const uchar4 d0 = ws[0];
            const uchar4 d1 = ws[1];
            dst[0] = metal::fma(s, float(d0.x), b);
            dst[1] = metal::fma(s, float(d0.y), b);
            dst[2] = metal::fma(s, float(d0.z), b);
            dst[3] = metal::fma(s, float(d0.w), b);
            dst[4] = metal::fma(s, float(d1.x), b);
            dst[5] = metal::fma(s, float(d1.y), b);
            dst[6] = metal::fma(s, float(d1.z), b);
            dst[7] = metal::fma(s, float(d1.w), b);
          } else if (BITS == 6) {
            uint32_t p0, p1;
            q4n_load_6bit_u16_lane(wRow + (k >> 2) * 3, lane & 3u, p0, p1);
            dst[0] = metal::fma(s, float(p0 & 0x3fu), b);
            dst[1] = metal::fma(s, float((p0 >> 6) & 0x3fu), b);
            dst[2] = metal::fma(s, float((p0 >> 12) & 0x3fu), b);
            dst[3] = metal::fma(s, float((p0 >> 18) & 0x3fu), b);
            dst[4] = metal::fma(s, float(p1 & 0x3fu), b);
            dst[5] = metal::fma(s, float((p1 >> 6) & 0x3fu), b);
            dst[6] = metal::fma(s, float((p1 >> 12) & 0x3fu), b);
            dst[7] = metal::fma(s, float((p1 >> 18) & 0x3fu), b);
          } else if (BITS == 5) {
            uint32_t lo, hi;
            q4n_load_5bit_u16_lane(wRow + (k >> 3) * 5, lane & 3u, lo, hi);
            dst[0] = metal::fma(s, float(lo & 0x1fu), b);
            dst[1] = metal::fma(s, float((lo >> 5) & 0x1fu), b);
            dst[2] = metal::fma(s, float((lo >> 10) & 0x1fu), b);
            dst[3] = metal::fma(s, float((lo >> 15) & 0x1fu), b);
            dst[4] = metal::fma(s, float((lo >> 20) & 0x1fu), b);
            dst[5] = metal::fma(s, float((lo >> 25) & 0x1fu), b);
            dst[6] = metal::fma(s, float(((lo >> 30) | (hi << 2)) & 0x1fu), b);
            dst[7] = metal::fma(s, float((hi >> 3) & 0x1fu), b);
          } else if (BITS == 4) {
            const uint32_t d = *((const device uint32_t*)(wRow + (kc >> 1)));
            dst[0] = metal::fma(s, float(d & 0x0000000fu), b);
            dst[1] = metal::fma(s, float((d >> 4) & 0x0000000fu), b);
            dst[2] = metal::fma(s, float((d >> 8) & 0x0000000fu), b);
            dst[3] = metal::fma(s, float((d >> 12) & 0x0000000fu), b);
            dst[4] = metal::fma(s, float((d >> 16) & 0x0000000fu), b);
            dst[5] = metal::fma(s, float((d >> 20) & 0x0000000fu), b);
            dst[6] = metal::fma(s, float((d >> 24) & 0x0000000fu), b);
            dst[7] = metal::fma(s, float((d >> 28) & 0x0000000fu), b);
          } else if (BITS == 3) {
            const uint32_t u = q4n_load_3bit_u32(wRow + (k >> 3) * 3, lane & 3u);
            dst[0] = metal::fma(s, float(u & 0x7u), b);
            dst[1] = metal::fma(s, float((u >> 3) & 0x7u), b);
            dst[2] = metal::fma(s, float((u >> 6) & 0x7u), b);
            dst[3] = metal::fma(s, float((u >> 9) & 0x7u), b);
            dst[4] = metal::fma(s, float((u >> 12) & 0x7u), b);
            dst[5] = metal::fma(s, float((u >> 15) & 0x7u), b);
            dst[6] = metal::fma(s, float((u >> 18) & 0x7u), b);
            dst[7] = metal::fma(s, float((u >> 21) & 0x7u), b);
          }
        }

        inline void q4n_dequant_b8_any(
            int bits, int gs, const device uint8_t* wRow, const device bfloat* sRow,
            const device bfloat* bRow, int k, uint lane, threadgroup float* bTile) {
          if (bits == 8 && gs == 64) {
            q4n_dequant_b8_lane<8, 64>(wRow, sRow, bRow, k, lane, bTile);
          } else if (bits == 8 && gs == 128) {
            q4n_dequant_b8_lane<8, 128>(wRow, sRow, bRow, k, lane, bTile);
          } else if (bits == 8 && gs == 32) {
            q4n_dequant_b8_lane<8, 32>(wRow, sRow, bRow, k, lane, bTile);
          } else if (bits == 6 && gs == 64) {
            q4n_dequant_b8_lane<6, 64>(wRow, sRow, bRow, k, lane, bTile);
          } else if (bits == 6 && gs == 128) {
            q4n_dequant_b8_lane<6, 128>(wRow, sRow, bRow, k, lane, bTile);
          } else if (bits == 6 && gs == 32) {
            q4n_dequant_b8_lane<6, 32>(wRow, sRow, bRow, k, lane, bTile);
          } else if (bits == 5 && gs == 64) {
            q4n_dequant_b8_lane<5, 64>(wRow, sRow, bRow, k, lane, bTile);
          } else if (bits == 5 && gs == 128) {
            q4n_dequant_b8_lane<5, 128>(wRow, sRow, bRow, k, lane, bTile);
          } else if (bits == 5 && gs == 32) {
            q4n_dequant_b8_lane<5, 32>(wRow, sRow, bRow, k, lane, bTile);
          } else if (bits == 4 && gs == 64) {
            q4n_dequant_b8_lane<4, 64>(wRow, sRow, bRow, k, lane, bTile);
          } else if (bits == 4 && gs == 128) {
            q4n_dequant_b8_lane<4, 128>(wRow, sRow, bRow, k, lane, bTile);
          } else if (bits == 4 && gs == 32) {
            q4n_dequant_b8_lane<4, 32>(wRow, sRow, bRow, k, lane, bTile);
          } else if (bits == 3 && gs == 64) {
            q4n_dequant_b8_lane<3, 64>(wRow, sRow, bRow, k, lane, bTile);
          } else if (bits == 3 && gs == 128) {
            q4n_dequant_b8_lane<3, 128>(wRow, sRow, bRow, k, lane, bTile);
          } else if (bits == 3 && gs == 32) {
            q4n_dequant_b8_lane<3, 32>(wRow, sRow, bRow, k, lane, bTile);
          }
        }

        // Resolves a single lane's output row pointers and per-part quantization
        // across up to 4 matrix parts.
        inline void q4n_in_row_ptrs(
            constant Q4NParams& p, int myRow,
            const device uint8_t* w0, const device bfloat* s0, const device bfloat* b0,
            const device uint8_t* w1, const device bfloat* s1, const device bfloat* b1,
            const device uint8_t* w2, const device bfloat* s2, const device bfloat* b2,
            const device uint8_t* w3, const device bfloat* s3, const device bfloat* b3,
            thread const device uint8_t*& wRow, thread const device bfloat*& sRow,
            thread const device bfloat*& bRow, thread int& partBits, thread int& partGS) {
          const int clamped = min(myRow, p.inRows - 1);
          if (clamped < p.inSplit1) {
            partBits = FC_A_BITS;
            partGS = FC_A_GS;
            const long strideW = long(p.D) * partBits / 8;
            const long strideG = long(p.D) / partGS;
            wRow = w0 + long(clamped) * strideW;
            sRow = s0 + long(clamped) * strideG;
            bRow = b0 + long(clamped) * strideG;
          } else if (clamped < p.inSplit2) {
            partBits = FC_B_BITS;
            partGS = FC_B_GS;
            const long strideW = long(p.D) * partBits / 8;
            const long strideG = long(p.D) / partGS;
            const int loc = clamped - p.inSplit1;
            wRow = w1 + long(loc) * strideW;
            sRow = s1 + long(loc) * strideG;
            bRow = b1 + long(loc) * strideG;
          } else if (clamped < p.inSplit3) {
            partBits = FC_C_BITS;
            partGS = FC_C_GS;
            const long strideW = long(p.D) * partBits / 8;
            const long strideG = long(p.D) / partGS;
            const int loc = clamped - p.inSplit2;
            wRow = w2 + long(loc) * strideW;
            sRow = s2 + long(loc) * strideG;
            bRow = b2 + long(loc) * strideG;
          } else {
            partBits = FC_D_BITS;
            partGS = FC_D_GS;
            const long strideW = long(p.D) * partBits / 8;
            const long strideG = long(p.D) / partGS;
            const int loc = clamped - p.inSplit3;
            wRow = w3 + long(loc) * strideW;
            sRow = s3 + long(loc) * strideG;
            bRow = b3 + long(loc) * strideG;
          }
        }

        // 1. q4n_mixer_down_rows_mma: grid (ceil(mixRows / 8), 1), TG (256 = 8 K-split SGs).
        template <int T>
        inline void q4n_mixer_down_rows_mma_t(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device q4n_act* low, constant Q4NParams& p,
            device const uint8_t* w2, device const bfloat* sc2, device const bfloat* bi2,
            uint tg, uint tid, uint sg, uint lane,
            threadgroup q4n_mma_a* aTiles, threadgroup float* bTiles) {
          const int K = p.S * p.D;
          const int kper = K / 8;
          const int ks = int(sg);
          const int row0 = int(tg) * 8;
          const int myRow = min(row0 + (int(lane) >> 2), p.mixRows - 1);
          const bool inFirst = myRow < p.mixSplit;
          const int partBits = inFirst ? FC_A_BITS : FC_B_BITS;
          const int partGS = inFirst ? FC_A_GS : FC_B_GS;
          const long strideW = long(K) * partBits / 8;
          const long strideG = long(K) / partGS;
          const device uint8_t* wRow = inFirst
              ? (w + long(myRow) * strideW) : (w2 + long(myRow - p.mixSplit) * strideW);
          const device bfloat* sRow = inFirst
              ? (sc + long(myRow) * strideG) : (sc2 + long(myRow - p.mixSplit) * strideG);
          const device bfloat* bRow = inFirst
              ? (bi + long(myRow) * strideG) : (bi2 + long(myRow - p.mixSplit) * strideG);

          threadgroup q4n_mma_a* aTile = aTiles + ks * Q4N_MMA_A_STRIDE;
          threadgroup float* bTile = bTiles + ks * 256;
          for (int t = T; t < Q4N_MMA_M; ++t) aTile[t * 32 + int(lane)] = q4n_mma_a(0.0f);

          Q4N_MMA_INIT(tile);
          const int k0 = ks * kper;
          const int k1 = k0 + kper;
          for (int k = k0; k < k1; k += 32) {
            Q4N_UNROLL for (int t = 0; t < T; ++t) {
              aTile[t * 32 + int(lane)] = q4n_mma_a(x[long(t) * K + k + int(lane)]);
            }
            q4n_dequant_b8_any(partBits, partGS, wRow, sRow, bRow, k, lane, bTile);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            Q4N_MMA_ACCUM(tile, aTile, bTile);
            simdgroup_barrier(mem_flags::mem_threadgroup);
          }
          Q4N_MMA_STORE(tile, bTile);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (int(tid) < 8 * T) {
            const int t = int(tid) / 8;
            const int r = int(tid) % 8;
            const int row = row0 + r;
            if (row < p.mixRows) {
              float v = 0.0f;
              for (int k = 0; k < 8; ++k) v += bTiles[k * 256 + t * 8 + r];
              device q4n_act* lowT = low + long(t) * p.mixRows;
              if (row < p.L) {
                const q4n_act a = q4n_act(float(q4n_act(v)) / float(p.S));
                const q4n_act sgm = q4n_act(q4n_sigmoid(float(a)));
                lowT[row] = q4n_act(float(a) * float(sgm));
              } else {
                lowT[row] = q4n_act(v);
              }
            }
          }
        }

        kernel void q4n_mixer_down_rows_mma(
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
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup q4n_mma_a aTiles[8 * Q4N_MMA_A_STRIDE];
          threadgroup float bTiles[8 * 256];
          #define Q4N_CALL(T) q4n_mixer_down_rows_mma_t<T>(x, w, sc, bi, low, p, w2, sc2, bi2, tg, tid, sg, lane, aTiles, bTiles)
          Q4N_ROWS_MMA(Q4N_CALL)
          #undef Q4N_CALL
        }

        // 2. q4n_mixer_up_rows_mma: grid (ceil(D / 8), 1), TG (32 * S).
        template <int T>
        inline void q4n_mixer_up_rows_mma_t(
            device const q4n_act* low, device const q4n_act* n, device const uint8_t* w,
            device const bfloat* sc, device const bfloat* bi, device q4n_act* xOut,
            constant Q4NParams& p, uint tg, uint tid, uint tgSize, uint sg, uint lane,
            threadgroup q4n_mma_a* aTile, threadgroup float* bTiles) {
          const int L = p.L, D = p.D, S = p.S;
          const int d0 = int(tg) * 8;
          const int s = int(sg);
          const int myCol = min(d0 + (int(lane) >> 2), D - 1);
          const int myRow = s * D + myCol;
          const long strideW = long(L) * FC_A_BITS / 8;
          const long strideG = long(L) / FC_A_GS;
          const device uint8_t* wRow = w + long(myRow) * strideW;
          const device bfloat* sRow = sc + long(myRow) * strideG;
          const device bfloat* bRow = bi + long(myRow) * strideG;
          threadgroup float* bTile = bTiles + s * 256;

          for (int idx = int(tid); idx < Q4N_MMA_A_STRIDE; idx += int(tgSize)) {
            if ((idx >> 5) >= T) aTile[idx] = q4n_mma_a(0.0f);
          }

          Q4N_MMA_INIT(tile);
          for (int k = 0; k < L; k += 32) {
            for (int idx = int(tid); idx < T * 32; idx += int(tgSize)) {
              const int t = idx >> 5;
              const int col = idx & 31;
              aTile[idx] = q4n_mma_a(low[long(t) * p.mixRows + k + col]);
            }
            q4n_dequant_b8_any(FC_A_BITS, FC_A_GS, wRow, sRow, bRow, k, lane, bTile);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            Q4N_MMA_ACCUM(tile, aTile, bTile);
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          Q4N_MMA_STORE(tile, bTile);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          // Replace bTile[t * 8 + r] with sigmoid(v) * n[t, s, d0 + r].
          for (int idx = int(lane); idx < T * 8; idx += 32) {
            const int t = idx >> 3;
            const int r = idx & 7;
            if (d0 + r < D) {
              const q4n_act mix = q4n_act(q4n_sigmoid(float(q4n_act(bTile[idx]))));
              bTile[idx] = float(q4n_act(float(mix) * float(n[long(t) * S * D + long(s) * D + d0 + r])));
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (int idx = int(tid); idx < 8 * T; idx += int(tgSize)) {
            const int t = idx >> 3;
            const int c = idx & 7;
            if (d0 + c < D) {
              q4n_act total = q4n_act(0.0f);
              for (int k = 0; k < S; ++k) total = q4n_act(float(total) + bTiles[k * 256 + idx]);
              xOut[long(t) * D + d0 + c] = q4n_act(float(total) * float(q4n_act(1.0f / float(S))));
            }
          }
        }

        kernel void q4n_mixer_up_rows_mma(
            device const q4n_act* low [[buffer(0)]],
            device const q4n_act* n [[buffer(1)]],
            device const uint8_t* w [[buffer(2)]],
            device const bfloat* sc [[buffer(3)]],
            device const bfloat* bi [[buffer(4)]],
            device q4n_act* xOut [[buffer(5)]],
            constant Q4NParams& p [[buffer(6)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint tgSize [[threads_per_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup q4n_mma_a aTile[Q4N_MMA_A_STRIDE];
          threadgroup float bTiles[8 * 256];
          #define Q4N_CALL(T) q4n_mixer_up_rows_mma_t<T>(low, n, w, sc, bi, xOut, p, tg, tid, tgSize, sg, lane, aTile, bTiles)
          Q4N_ROWS_MMA(Q4N_CALL)
          #undef Q4N_CALL
        }

        // 3. q4n_gdn_in_rows_mma: grid (ceil(inRows / 32), 1), TG (128 = 4 SGs x 8 rows).
        template <int T>
        inline void q4n_gdn_in_rows_mma_t(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device const bfloat* convW, device const q4n_act* convIn,
            device const bfloat* aLog, device const bfloat* dtBias, device q4n_act* convOut,
            device q4n_act* convStateOut, device q4n_act* zOut, device float* betaOut, device float* decayOut,
            constant Q4NParams& p, device const uint8_t* w1, device const bfloat* sc1,
            device const bfloat* bi1, device const uint8_t* w2, device const bfloat* sc2,
            device const bfloat* bi2, device const uint8_t* w3, device const bfloat* sc3,
            device const bfloat* bi3, device q4n_act* rawOut,
            uint tg, uint tid, uint sg, uint lane,
            threadgroup q4n_mma_a* aTile, threadgroup float* bTiles) {
          const int row0 = (int(tg) * 4 + int(sg)) * 8;
          const int myRow = row0 + (int(lane) >> 2);
          const device uint8_t* wRow;
          const device bfloat* sRow;
          const device bfloat* bRow;
          int partBits, partGS;
          q4n_in_row_ptrs(p, myRow, w, sc, bi, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3,
              wRow, sRow, bRow, partBits, partGS);
          threadgroup float* bTile = bTiles + int(sg) * 256;

          for (int idx = int(tid); idx < Q4N_MMA_A_STRIDE; idx += 128) {
            if ((idx >> 5) >= T) aTile[idx] = q4n_mma_a(0.0f);
          }

          Q4N_MMA_INIT(tile);
          const bool activeSG = (row0 < p.inRows);
          for (int k = 0; k < p.D; k += 32) {
            for (int idx = int(tid); idx < T * 32; idx += 128) {
              const int t = idx >> 5;
              const int col = idx & 31;
              aTile[idx] = q4n_mma_a(x[long(t) * p.D + k + col]);
            }
            if (activeSG) q4n_dequant_b8_any(partBits, partGS, wRow, sRow, bRow, k, lane, bTile);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (activeSG) Q4N_MMA_ACCUM(tile, aTile, bTile);
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          if (!activeSG) return;
          Q4N_MMA_STORE(tile, bTile);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          if (lane >= 8) return;
          const int r = int(lane);
          const int row = row0 + r;
          if (row >= p.inRows) return;
          const int C = p.convC;
          if (row < C) {
            const int c = row;
            if (p.ck == 4) {
              q4n_act h0 = convIn[0 * C + c];
              q4n_act h1 = convIn[1 * C + c];
              q4n_act h2 = convIn[2 * C + c];
              const float w0c = float(convW[c * 4 + 0]);
              const float w1c = float(convW[c * 4 + 1]);
              const float w2c = float(convW[c * 4 + 2]);
              const float w3c = float(convW[c * 4 + 3]);
              Q4N_UNROLL for (int t = 0; t < T; ++t) {
                const q4n_act h3 = q4n_act(bTile[t * 8 + r]);
                rawOut[t * C + c] = h3;
                float acc = float(h0) * w0c;
                acc = acc + float(h1) * w1c;
                acc = acc + float(h2) * w2c;
                acc = acc + float(h3) * w3c;
                float rounded = float(q4n_act(acc));
                convOut[t * C + c] = q4n_act(rounded * q4n_sigmoid_gdn(rounded));
                h0 = h1;
                h1 = h2;
                h2 = h3;
              }
              convStateOut[0 * C + c] = h0;
              convStateOut[1 * C + c] = h1;
              convStateOut[2 * C + c] = h2;
            } else {
              const int km1 = p.ck - 1;
              Q4N_UNROLL for (int t = 0; t < T; ++t) rawOut[t * C + c] = q4n_act(bTile[t * 8 + r]);
              Q4N_UNROLL for (int t = 0; t < T; ++t) {
                float acc = 0.0f;
                for (int tap = 0; tap < p.ck; ++tap) {
                  const int idx = t + tap;
                  const q4n_act hv = idx < km1 ? convIn[idx * C + c] : rawOut[(idx - km1) * C + c];
                  const float wv = float(convW[c * p.ck + tap]);
                  acc = (tap == 0) ? (float(hv) * wv) : (acc + float(hv) * wv);
                }
                float rounded = float(q4n_act(acc));
                convOut[t * C + c] = q4n_act(rounded * q4n_sigmoid_gdn(rounded));
              }
              for (int j = 0; j < km1; ++j) {
                const int idx = T + j;
                convStateOut[j * C + c] = idx < km1 ? convIn[idx * C + c] : rawOut[(idx - km1) * C + c];
              }
            }
          } else if (row < C + p.vDim) {
            Q4N_UNROLL for (int t = 0; t < T; ++t) zOut[t * p.vDim + row - C] = q4n_act(bTile[t * 8 + r]);
          } else if (row < C + p.vDim + p.Hv) {
            const int h = row - C - p.vDim;
            Q4N_UNROLL for (int t = 0; t < T; ++t) {
              const q4n_act v = q4n_act(bTile[t * 8 + r]);
              betaOut[t * p.Hv + h] = float(q4n_act(q4n_sigmoid_gdn(float(v))));
            }
          } else {
            const int h = row - C - p.vDim - p.Hv;
            Q4N_UNROLL for (int t = 0; t < T; ++t) {
              const q4n_act v = q4n_act(bTile[t * 8 + r]);
              float biased = float(v) + float(dtBias[h]);
              float sp = metal::max(biased, 0.0f) + q4n_log1p(metal::exp(-metal::abs(biased)));
              decayOut[t * p.Hv + h] = metal::exp(-metal::exp(float(aLog[h])) * sp);
            }
          }
        }

        kernel void q4n_gdn_in_rows_mma(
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
            device q4n_act* rawOut [[buffer(23)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup q4n_mma_a aTile[Q4N_MMA_A_STRIDE];
          threadgroup float bTiles[4 * 256];
          #define Q4N_CALL(T) q4n_gdn_in_rows_mma_t<T>(x, w, sc, bi, convW, convIn, aLog, dtBias, convOut, \\
              convStateOut, zOut, betaOut, decayOut, p, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3, rawOut, \\
              tg, tid, sg, lane, aTile, bTiles)
          Q4N_ROWS_MMA(Q4N_CALL)
          #undef Q4N_CALL
        }

        // 4. q4n_qsa_in_rows_mma: grid (ceil(inRows / 32), 1), TG (128 = 4 SGs x 8 rows).
        template <int T>
        inline void q4n_qsa_in_rows_mma_t(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device q4n_act* y, constant Q4NParams& p,
            device const uint8_t* w1, device const bfloat* sc1, device const bfloat* bi1,
            device const uint8_t* w2, device const bfloat* sc2, device const bfloat* bi2,
            device const uint8_t* w3, device const bfloat* sc3, device const bfloat* bi3,
            uint tg, uint tid, uint sg, uint lane,
            threadgroup q4n_mma_a* aTile, threadgroup float* bTiles) {
          const int row0 = (int(tg) * 4 + int(sg)) * 8;
          const int myRow = row0 + (int(lane) >> 2);
          const device uint8_t* wRow;
          const device bfloat* sRow;
          const device bfloat* bRow;
          int partBits, partGS;
          q4n_in_row_ptrs(p, myRow, w, sc, bi, w1, sc1, bi1, w2, sc2, bi2, w3, sc3, bi3,
              wRow, sRow, bRow, partBits, partGS);
          threadgroup float* bTile = bTiles + int(sg) * 256;

          for (int idx = int(tid); idx < Q4N_MMA_A_STRIDE; idx += 128) {
            if ((idx >> 5) >= T) aTile[idx] = q4n_mma_a(0.0f);
          }

          Q4N_MMA_INIT(tile);
          const bool activeSG = (row0 < p.inRows);
          for (int k = 0; k < p.D; k += 32) {
            for (int idx = int(tid); idx < T * 32; idx += 128) {
              const int t = idx >> 5;
              const int col = idx & 31;
              aTile[idx] = q4n_mma_a(x[long(t) * p.D + k + col]);
            }
            if (activeSG) q4n_dequant_b8_any(partBits, partGS, wRow, sRow, bRow, k, lane, bTile);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (activeSG) Q4N_MMA_ACCUM(tile, aTile, bTile);
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          if (!activeSG) return;
          Q4N_MMA_STORE(tile, bTile);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          for (int idx = int(lane); idx < T * 8; idx += 32) {
            const int t = idx >> 3;
            const int r = idx & 7;
            if (row0 + r < p.inRows) y[long(t) * p.inRows + row0 + r] = q4n_act(bTile[idx]);
          }
        }

        kernel void q4n_qsa_in_rows_mma(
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
            uint tid [[thread_index_in_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup q4n_mma_a aTile[Q4N_MMA_A_STRIDE];
          threadgroup float bTiles[4 * 256];
          #define Q4N_CALL(T) q4n_qsa_in_rows_mma_t<T>(x, w, sc, bi, y, p, w1, sc1, bi1, w2, sc2, bi2, \\
              w3, sc3, bi3, tg, tid, sg, lane, aTile, bTiles)
          Q4N_ROWS_MMA(Q4N_CALL)
          #undef Q4N_CALL
        }

        // 5. q4n_out_update_rows_mma: grid (ceil(D / 16), 1), TG (128 = 2 row-groups x 2 K-splits).
        template <int T>
        inline void q4n_out_update_rows_mma_t(
            device const q4n_act* x, device const uint8_t* w, device const bfloat* sc,
            device const bfloat* bi, device const q4n_act* H, device const q4n_act* low,
            device q4n_act* Hout, constant Q4NParams& p,
            uint tg, uint tid, uint sg, uint lane,
            threadgroup q4n_mma_a* aTiles, threadgroup float* bTiles) {
          const int rg = int(sg) % 2;
          const int ks = int(sg) / 2;
          const int K = p.vDim;
          const int kper = K / 2;
          const int row0 = int(tg) * 16 + rg * 8;
          const int myRow = min(row0 + (int(lane) >> 2), p.D - 1);
          const long strideW = long(K) * FC_A_BITS / 8;
          const long strideG = long(K) / FC_A_GS;
          const device uint8_t* wRow = w + long(myRow) * strideW;
          const device bfloat* sRow = sc + long(myRow) * strideG;
          const device bfloat* bRow = bi + long(myRow) * strideG;
          threadgroup q4n_mma_a* aTile = aTiles + ks * Q4N_MMA_A_STRIDE;
          threadgroup float* bTile = bTiles + int(sg) * 256;

          const int halfTid = int(tid) % 64;
          for (int idx = halfTid; idx < Q4N_MMA_A_STRIDE; idx += 64) {
            if ((idx >> 5) >= T) aTile[idx] = q4n_mma_a(0.0f);
          }

          Q4N_MMA_INIT(tile);
          const int k0 = ks * kper;
          const int k1 = k0 + kper;
          for (int k = k0; k < k1; k += 32) {
            for (int idx = halfTid; idx < T * 32; idx += 64) {
              const int t = idx >> 5;
              const int col = idx & 31;
              aTile[idx] = q4n_mma_a(x[long(t) * K + k + col]);
            }
            q4n_dequant_b8_any(FC_A_BITS, FC_A_GS, wRow, sRow, bRow, k, lane, bTile);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            Q4N_MMA_ACCUM(tile, aTile, bTile);
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          Q4N_MMA_STORE(tile, bTile);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (int idx = int(tid); idx < 16 * T; idx += 128) {
            const int t = idx >> 4;
            const int c = idx & 15;
            const int d = int(tg) * 16 + c;
            if (d < p.D) {
              const int rgrp = c >> 3;
              const int r = c & 7;
              const float v0 = bTiles[rgrp * 256 + t * 8 + r];
              const float v1 = bTiles[(2 + rgrp) * 256 + t * 8 + r];
              const q4n_act branch = q4n_act(v0 + v1);
              const long stride = long(p.S) * p.D;
              q4n_update(H + long(t) * stride, low + long(t) * p.mixRows + p.L, Hout + long(t) * stride, d,
                  branch, p.S, p.D);
            }
          }
        }

        kernel void q4n_out_update_rows_mma(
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
          threadgroup q4n_mma_a aTiles[2 * Q4N_MMA_A_STRIDE];
          threadgroup float bTiles[4 * 256];
          #define Q4N_CALL(T) q4n_out_update_rows_mma_t<T>(x, w, sc, bi, H, low, Hout, p, tg, tid, sg, lane, aTiles, bTiles)
          Q4N_ROWS_MMA(Q4N_CALL)
          #undef Q4N_CALL
        }

        // 6. q4n_router_shared_rows_mma: router (read-once BF16, 8 rows/TG), shared gate/up (MMA, 8 rows/TG),
        //    shared_expert_gate (1 row qmv). Grid: (routerTGs + ceil(Is / 8) + 1, 1), TG (64).
        template <int T>
        inline void q4n_router_shared_rows_mma_t(
            device const q4n_act* x, device const bfloat* router, device const uint8_t* gw,
            device const bfloat* gs, device const bfloat* gb, device const uint8_t* uw,
            device const bfloat* us, device const bfloat* ub, device const uint8_t* ew,
            device const bfloat* es, device const bfloat* eb, device q4n_act* logits,
            device q4n_act* sharedAct, device q4n_act* seg, constant Q4NParams& p,
            uint tg, uint tid, uint sg, uint lane,
            threadgroup q4n_mma_a* aTile, threadgroup float* bTiles) {
          const int D = p.D;
          if (int(tg) < p.routerTGs) {
            const int row0 = int(tg) * 8 + int(sg) * 4;
            float acc[T * 4];
            Q4N_UNROLL for (int i = 0; i < T * 4; ++i) acc[i] = 0.0f;
            for (int k = int(lane) * 8; k < D; k += 256) {
              Q4N_UNROLL for (int i = 0; i < 8; ++i) {
                float xv[T];
                Q4N_UNROLL for (int t = 0; t < T; ++t) xv[t] = float(x[long(t) * D + k + i]);
                Q4N_UNROLL for (int r = 0; r < 4; ++r) {
                  const int row = min(row0 + r, p.E - 1);
                  const float rw = float(router[long(row) * D + k + i]);
                  Q4N_UNROLL for (int t = 0; t < T; ++t) acc[t * 4 + r] += xv[t] * rw;
                }
              }
            }
            Q4N_UNROLL for (int r = 0; r < 4; ++r) {
              Q4N_UNROLL for (int t = 0; t < T; ++t) {
                float v = simd_sum(acc[t * 4 + r]);
                if (lane == 0 && row0 + r < p.E) logits[long(t) * p.E + row0 + r] = q4n_act(v);
              }
            }
          } else if (int(tg) < p.routerTGs + p.sharedTGs) {
            const int row0 = (int(tg) - p.routerTGs) * 8;
            const int myRow = min(row0 + (int(lane) >> 2), p.Is - 1);
            const int partBits = (sg == 0) ? FC_A_BITS : FC_C_BITS;
            const int partGS = (sg == 0) ? FC_A_GS : FC_C_GS;
            const long strideW = long(D) * partBits / 8;
            const long strideG = long(D) / partGS;
            const device uint8_t* wRow = (sg == 0 ? gw : uw) + long(myRow) * strideW;
            const device bfloat* sRow = (sg == 0 ? gs : us) + long(myRow) * strideG;
            const device bfloat* bRow = (sg == 0 ? gb : ub) + long(myRow) * strideG;
            threadgroup float* bTile = bTiles + int(sg) * 256;

            for (int idx = int(tid); idx < Q4N_MMA_A_STRIDE; idx += 64) {
              if ((idx >> 5) >= T) aTile[idx] = q4n_mma_a(0.0f);
            }

            Q4N_MMA_INIT(tile);
            for (int k = 0; k < D; k += 32) {
              for (int idx = int(tid); idx < T * 32; idx += 64) {
                const int t = idx >> 5;
                const int col = idx & 31;
                aTile[idx] = q4n_mma_a(x[long(t) * D + k + col]);
              }
              q4n_dequant_b8_any(partBits, partGS, wRow, sRow, bRow, k, lane, bTile);
              threadgroup_barrier(mem_flags::mem_threadgroup);
              Q4N_MMA_ACCUM(tile, aTile, bTile);
              threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            Q4N_MMA_STORE(tile, bTile);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(tid) < 8 * T) {
              const int t = int(tid) >> 3;
              const int c = int(tid) & 7;
              if (row0 + c < p.Is) {
                sharedAct[long(t) * p.Is + row0 + c] =
                    q4n_silu_mul(q4n_act(bTiles[int(tid)]), q4n_act(bTiles[256 + int(tid)]));
              }
            }
          } else if (sg == 0) {
            int xoff[T];
            float res[T * 4];
            Q4N_UNROLL for (int t = 0; t < T; ++t) xoff[t] = t * D;
            Q4N_UNROLL for (int i = 0; i < T * 4; ++i) res[i] = 0.0f;
            q4n_rows_any_t<T>(FC_B_BITS, FC_B_GS, ew, es, eb, D, 0, 1, x, xoff, 0, D, lane, res);
            Q4N_UNROLL for (int t = 0; t < T; ++t) {
              float v = simd_sum(res[t * 4]);
              if (lane == 0) seg[t] = q4n_act(v);
            }
          }
        }

        kernel void q4n_router_shared_rows_mma(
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
          threadgroup q4n_mma_a aTile[Q4N_MMA_A_STRIDE];
          threadgroup float bTiles[2 * 256];
          #define Q4N_CALL(T) q4n_router_shared_rows_mma_t<T>(x, router, gw, gs, gb, uw, us, ub, ew, es, eb, \\
              logits, sharedAct, seg, p, tg, tid, sg, lane, aTile, bTiles)
          Q4N_ROWS_MMA(Q4N_CALL)
          #undef Q4N_CALL
        }

        // 7. q4n_experts_combine_rows_mma: shared down (8 cols/TG = 4 * downQuads) + routed sum + update.
        //    Grid: (ceil(D / 8), 1), TG (32 = 1 SG).
        template <int T>
        inline void q4n_experts_combine_rows_mma_t(
            device const float* downOut, device const q4n_act* sharedAct, device const q4n_act* seg,
            device const q4n_act* weights, device const uint8_t* sw, device const bfloat* ss,
            device const bfloat* sb, device const q4n_act* H, device const q4n_act* low, device q4n_act* Hout,
            constant Q4NParams& p, uint tg, uint lane,
            threadgroup q4n_mma_a* aTile, threadgroup float* bTile) {
          const int rowBase = int(tg) * 8;
          const int myRow = min(rowBase + (int(lane) >> 2), p.D - 1);
          const long strideW = long(p.Is) * FC_B_BITS / 8;
          const long strideG = long(p.Is) / FC_B_GS;
          const device uint8_t* wRow = sw + long(myRow) * strideW;
          const device bfloat* sRow = ss + long(myRow) * strideG;
          const device bfloat* bRow = sb + long(myRow) * strideG;

          for (int t = T; t < Q4N_MMA_M; ++t) aTile[t * 32 + int(lane)] = q4n_mma_a(0.0f);

          Q4N_MMA_INIT(tile);
          for (int k = 0; k < p.Is; k += 32) {
            Q4N_UNROLL for (int t = 0; t < T; ++t) {
              aTile[t * 32 + int(lane)] = q4n_mma_a(sharedAct[long(t) * p.Is + k + int(lane)]);
            }
            q4n_dequant_b8_any(FC_B_BITS, FC_B_GS, wRow, sRow, bRow, k, lane, bTile);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            Q4N_MMA_ACCUM(tile, aTile, bTile);
            simdgroup_barrier(mem_flags::mem_threadgroup);
          }
          Q4N_MMA_STORE(tile, bTile);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          for (int idx = int(lane); idx < 8 * T; idx += 32) {
            const int t = idx >> 3;
            const int c = idx & 7;
            const int d = rowBase + c;
            if (d < p.D) {
              q4n_act routed = q4n_act(0.0f);
              for (int j = 0; j < p.topK; ++j) {
                const float down = downOut[long(t * p.topK + j) * p.D + d];
                const q4n_act term = q4n_act(float(q4n_act(down)) * float(weights[t * p.topK + j]));
                routed = q4n_act(float(routed) + float(term));
              }
              const q4n_act gate = q4n_act(q4n_sigmoid(float(seg[t])));
              const q4n_act shared = q4n_act(float(gate) * float(q4n_act(bTile[idx])));
              const q4n_act y = q4n_act(float(routed) + float(shared));
              const long stride = long(p.S) * p.D;
              q4n_update(H + long(t) * stride, low + long(t) * p.mixRows + p.L, Hout + long(t) * stride, d,
                  y, p.S, p.D);
            }
          }
        }

        kernel void q4n_experts_combine_rows_mma(
            device const float* downOut [[buffer(0)]],
            device const q4n_act* sharedAct [[buffer(1)]],
            device const q4n_act* seg [[buffer(2)]],
            device const q4n_act* weights [[buffer(3)]],
            device const uint8_t* sw [[buffer(4)]],
            device const bfloat* ss [[buffer(5)]],
            device const bfloat* sb [[buffer(6)]],
            device const q4n_act* H [[buffer(7)]],
            device const q4n_act* low [[buffer(8)]],
            device q4n_act* Hout [[buffer(9)]],
            constant Q4NParams& p [[buffer(10)]],
            uint tg [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]]) {
          threadgroup q4n_mma_a aTile[Q4N_MMA_A_STRIDE];
          threadgroup float bTile[8 * 32];
          #define Q4N_CALL(T) q4n_experts_combine_rows_mma_t<T>(downOut, sharedAct, seg, weights, sw, ss, sb, \\
              H, low, Hout, p, tg, lane, aTile, bTile)
          Q4N_ROWS_MMA(Q4N_CALL)
          #undef Q4N_CALL
        }
        """
}

import Foundation

/// Self-contained Metal Shading Language source for all 15 quantized GGML
/// formats (`Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`,
/// `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`).
///
/// Kernels provided (111 total; 109 compiled per instance):
/// - 15 `M = 1` matvec kernels (`ggml_matvec_<type>`)
/// - 15 GPU-indexed batched MoE matvec kernels (`ggml_matvec_indexed_<type>`, `grid.y = K`)
/// - 11 of them again for `BF16` inputs (`ggml_matvec_indexed_<type>_bf16`)
/// - 22 GPU-indexed deduplicated multi-row MoE matvec kernels (`ggml_matvec_dedup_<type>_{f32,bf16}`, `m in 1..5`)
/// - 15 `simdgroup_float8x8` multi-row `M >= 1` matmul kernels (`ggml_matmul_<type>`)
/// - 2 `Q5_K` matvec kernels (direct and indexed) for callers without the multi-row kernels (`_q5_k_single`)
/// - 24 multi-row dense and `lm_head` matvec kernels (`ggml_matvec_mr_<type>_m<2..5>`)
/// - 5 `Q8_0` matvec kernels for few long rows (`ggml_matvec_wide_q8_0_m<1..5>`)
/// - 2 row-gather dequantization kernels (`ggml_gather_rows_iq4_nl`, `ggml_gather_rows_q8_0`)
///
/// The lookup grids live in a single resident `MTLBuffer` (`GGMLGridTables`,
/// ~25.2 KiB) bound at `buffer(4)`. The matvec kernels of the grid formats
/// copy the one they need into threadgroup memory first.
/// All weight loads are 2-byte-aligned safe for arbitrary even
/// `weight_byte_offset` values (e.g. `EXPB` v3 slabs).
///
/// Quantization block layouts and grid decode formulas follow MIT-licensed
/// upstream `ggml` (`ggml-org/llama.cpp`). Zero MLX dependency.
enum GGMLQuantMetalSource {
    static let source = #"""
        #include <metal_stdlib>
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>
        using namespace metal;

        // Must match GGMLQuantMetalKernels.gridTablesByteCount (25,808 bytes) byte-for-byte.
        struct GGMLGridTables {
            uint64_t iq2xxs_grid[256];
            uint64_t iq2xs_grid[512];
            uint64_t iq2s_grid[1024];
            uint32_t iq1s_grid_gpu[2048];
            uint32_t iq3xxs_grid[256];
            uint32_t iq3s_grid[512];
            float    kvalues_iq4nl[16];
            uint8_t  ksigns_iq2xs[128];
            uint8_t  kmask_iq2xs[8];
            uint8_t  pad[8];
        };

        enum GGMLKernelFlags : uint32_t {
            GGML_FLAG_INPUT_BF16  = 1u << 0,
            GGML_FLAG_OUTPUT_BF16 = 1u << 1,
            GGML_FLAG_ACCUMULATE  = 1u << 2,
        };

        // Must match GGMLQuantMetalKernels.MatParamsTuple (48 bytes) byte-for-byte.
        struct GGMLMatParams {
            uint64_t weight_byte_offset;
            uint64_t input_byte_offset;
            uint64_t output_byte_offset;
            uint32_t rows;      // N
            uint32_t cols;      // K
            uint32_t batch;     // M (1 for matvec, >=1 for matmul)
            uint32_t row_bytes; // byte stride between consecutive weight rows
            uint32_t flags;     // GGMLKernelFlags
            uint32_t reserved;
        };

        // Must match GGMLQuantMetalKernels.IndexedMatParamsTuple (80 bytes, 8-byte aligned) byte-for-byte.
        struct GGMLIndexedMatParams {
            uint64_t weight_base_offset;
            uint64_t expert_stride_bytes;
            uint64_t input_base_offset;
            uint64_t input_expert_stride_bytes;
            uint64_t output_base_offset;
            uint64_t output_expert_stride_bytes;
            uint64_t slot_indices_byte_offset;
            uint32_t rows;             // N
            uint32_t cols;             // K
            uint32_t row_bytes;        // byte stride between consecutive weight rows
            uint32_t expert_count;     // number of routed experts (grid.y)
            uint32_t flags;            // GGMLKernelFlags
            uint32_t input_group_size; // <=1: input slot = k; >1: input slot = k / input_group_size
        };

        // Must match GGMLQuantMetalKernels.DedupIndexedMatParamsTuple (112 bytes, 8-byte aligned) byte-for-byte.
        struct GGMLDedupIndexedMatParams {
            uint64_t weight_base_offset;
            uint64_t expert_stride_bytes;
            uint64_t input_base_offset;
            uint64_t input_row_stride_bytes;
            uint64_t output_base_offset;
            uint64_t output_row_stride_bytes;
            uint64_t unique_count_byte_offset;
            uint64_t unique_experts_byte_offset;
            uint64_t unique_member_counts_byte_offset;
            uint64_t unique_input_indices_byte_offset;
            uint64_t unique_output_indices_byte_offset;
            uint32_t rows;                    // N
            uint32_t cols;                    // K
            uint32_t row_bytes;               // byte stride between consecutive weight rows
            uint32_t max_unique_experts;      // grid.y upper bound
            uint32_t max_members_per_expert;  // row stride in unique_input_indices / unique_output_indices
            uint32_t flags;                   // GGMLKernelFlags
        };

        // Must match GGMLQuantMetalKernels.GatherParamsTuple (48 bytes) byte-for-byte.
        struct GGMLGatherRowsParams {
            uint64_t table_byte_offset;
            uint64_t indices_byte_offset;
            uint64_t output_byte_offset;
            uint32_t num_rows;
            uint32_t cols;
            uint32_t row_bytes;
            uint32_t page_bytes;
            uint32_t rows_per_page;
            uint32_t flags;
        };

        constexpr constant float kvalues_iq4nl_f[16] = {
            -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
               1.f,   13.f,  25.f,  38.f,  53.f,  69.f,  89.f, 113.f
        };

        constexpr constant uint8_t kmask_iq2xs_c[8] = {
            1, 2, 4, 8, 16, 32, 64, 128
        };

        constexpr constant float IQ1S_DELTA = 0.125f;
        constexpr constant float IQ1M_DELTA = 0.125f;

        // 2-byte aligned raw loads (every GGML block size is even; host validates
        // weight_byte_offset % 2 == 0).
        inline uint16_t ggml_ld16(device const uchar* p) {
            return *(device const uint16_t*)p;
        }

        inline uint32_t ggml_ld32_a2(device const uchar* p) {
            device const uint16_t* p16 = (device const uint16_t*)p;
            return uint32_t(p16[0]) | (uint32_t(p16[1]) << 16);
        }

        inline float ggml_ldhalf(device const uchar* p) {
            return float(*(device const half*)p);
        }

        inline void ggml_store_y(device uchar* y_base, uint64_t idx, float val, uint32_t flags) {
            const bool out_bf16 = (flags & GGML_FLAG_OUTPUT_BF16) != 0u;
            const bool accum    = (flags & GGML_FLAG_ACCUMULATE) != 0u;
            if (out_bf16) {
                device bfloat* yb = (device bfloat*)y_base;
                yb[idx] = accum ? bfloat(float(yb[idx]) + val) : bfloat(val);
            } else {
                device float* yf = (device float*)y_base;
                yf[idx] = accum ? (yf[idx] + val) : val;
            }
        }

        inline float4 ggml_load_x4(device const uchar* x_base, uint64_t offset_elems, bool input_bf16) {
            if (input_bf16) {
                device const uint16_t* xb = ((device const uint16_t*)x_base) + offset_elems;
                const ushort4 raw = ushort4(*(device const packed_ushort4*)xb);
                return float4(as_type<bfloat4>(raw));
            } else {
                device const float* xf = ((device const float*)x_base) + offset_elems;
                return float4(*(device const packed_float4*)xf);
            }
        }

        template <bool INPUT_BF16>
        inline float4 ggml_load_x4_t(device const uchar* x_base, uint64_t offset_elems) {
            if (INPUT_BF16) {
                device const uint16_t* xb = ((device const uint16_t*)x_base) + offset_elems;
                const ushort4 raw = ushort4(*(device const packed_ushort4*)xb);
                return float4(as_type<bfloat4>(raw));
            } else {
                device const float* xf = ((device const float*)x_base) + offset_elems;
                return float4(*(device const packed_float4*)xf);
            }
        }

        // Element by element: loading by float4 made IQ1_S 1.2x slower on the M1 Max.
        template <int N>
        inline void ggml_load_x(device const uchar* x_base, uint64_t offset_elems, bool input_bf16, thread float* dst) {
            if (input_bf16) {
                device const bfloat* xb = ((device const bfloat*)x_base) + offset_elems;
                for (int i = 0; i < N; ++i) {
                    dst[i] = float(xb[i]);
                }
            } else {
                device const float* xf = ((device const float*)x_base) + offset_elems;
                for (int i = 0; i < N; ++i) {
                    dst[i] = xf[i];
                }
            }
        }

        inline float4 ggml_unpack_u8x4_signed(uint32_t g, uint s4) {
            const float4 v = float4(as_type<uchar4>(g));
            const uint4 sign_bits = (uint4(s4) & uint4(1u, 2u, 4u, 8u)) << uint4(31u, 30u, 29u, 28u);
            return as_type<float4>(as_type<uint4>(v) ^ sign_bits);
        }

        inline ushort2 ggml_k4_scale_min_pair(device const uchar* blk_scales, uint ig) {
            constexpr uint16_t kmask1 = 0x3F3Fu;
            constexpr uint16_t kmask2 = 0x0F0Fu;
            constexpr uint16_t kmask3 = 0xC0C0u;
            const uint ig2 = ig & 1u;
            const uint16_t s_lo = ggml_ld16(blk_scales + 2u * ig2);
            const uint16_t m_lo = ggml_ld16(blk_scales + 4u + 2u * ig2);
            const uint16_t s_hi = ggml_ld16(blk_scales + 8u + 2u * ig2);
            const uint16_t sc_low  = s_lo & kmask1;
            const uint16_t m_low   = m_lo & kmask1;
            const uint16_t sc_high = (s_hi & kmask2) | ((s_lo & kmask3) >> 2);
            const uint16_t m_high  = ((s_hi >> 4) & kmask2) | ((m_lo & kmask3) >> 2);
            const bool hi = (ig >= 2u);
            return ushort2(select(sc_low, sc_high, hi), select(m_low, m_high, hi));
        }

        inline uchar2 ggml_get_scale_min_k4(int j, device const uchar* q) {
            if (j < 4) {
                return uchar2(q[j] & 63u, q[j + 4] & 63u);
            } else {
                return uchar2(
                    (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4),
                    (q[j + 4] >> 4)    | ((q[j]     >> 6) << 4)
                );
            }
        }

        // =====================================================================
        // PART 1: 16-element Block Dequantizers for Multi-Row Matmul (float4x4)
        // =====================================================================

        inline void deq16_q8_0(
            device const uchar* blk, short il, device const GGMLGridTables* grids, thread float4x4& reg)
        {
            (void)grids;
            const float d = ggml_ldhalf(blk);
            device const packed_char4* qs = (device const packed_char4*)(blk + 2) + 4 * il;
            for (short i = 0; i < 4; ++i) {
                reg[i] = float4(qs[i]) * d;
            }
        }

        inline void deq16_q2_k(
            device const uchar* blk, short il, device const GGMLGridTables* grids, thread float4x4& reg)
        {
            (void)grids;
            const float d    = ggml_ldhalf(blk + 80);
            const float dmin = ggml_ldhalf(blk + 82);
            const uint8_t sc = blk[il];
            const float dl = d * float(sc & 0x0Fu);
            const float ml = dmin * float(sc >> 4);
            device const uchar* q = blk + 16 + 32 * (il / 8) + 16 * (il & 1);
            const short shift = 2 * ((il / 2) & 3);
            for (short i = 0; i < 16; ++i) {
                reg[i / 4][i % 4] = dl * float((q[i] >> shift) & 3u) - ml;
            }
        }

        inline void deq16_q3_k(
            device const uchar* blk, short il, device const GGMLGridTables* grids, thread float4x4& reg)
        {
            (void)grids;
            const float d_all = ggml_ldhalf(blk + 108);
            device const uchar* hm = blk + 16 * (il & 1);
            device const uchar* q  = blk + 32 + 32 * (il / 8) + 16 * (il & 1);
            device const uchar* sc = blk + 96;
            const uint8_t m = uint8_t(1u << (il / 2));
            const int low4 = (il < 8) ? int(sc[il] & 0x0Fu) : int(sc[il - 8] >> 4);
            const int hi2  = int((sc[8 + (il & 3)] >> (2 * (il / 4))) & 3u);
            const float dl = d_all * float((low4 | (hi2 << 4)) - 32);
            const short shift = 2 * ((il / 2) & 3);
            for (short i = 0; i < 16; ++i) {
                const int q3 = int((q[i] >> shift) & 3u) - ((hm[i] & m) ? 0 : 4);
                reg[i / 4][i % 4] = dl * float(q3);
            }
        }

        inline void deq16_q4_k(
            device const uchar* blk, short il, device const GGMLGridTables* grids, thread float4x4& reg)
        {
            (void)grids;
            const float d    = ggml_ldhalf(blk + 0);
            const float dmin = ggml_ldhalf(blk + 2);
            const short ig = il / 4;
            const short is = il / 2;
            const uchar2 sc = ggml_get_scale_min_k4(is, blk + 4);
            const float dl = d * float(sc.x);
            const float ml = dmin * float(sc.y);
            device const uchar* q = blk + 16 + 32 * ig + 16 * (il & 1);
            const bool hi = (il & 2) != 0;
            for (short i = 0; i < 16; ++i) {
                const uint q4 = hi ? (uint(q[i]) >> 4) : (uint(q[i]) & 0x0Fu);
                reg[i / 4][i % 4] = dl * float(q4) - ml;
            }
        }

        inline void deq16_q5_k(
            device const uchar* blk, short il, device const GGMLGridTables* grids, thread float4x4& reg)
        {
            (void)grids;
            const float d    = ggml_ldhalf(blk + 0);
            const float dmin = ggml_ldhalf(blk + 2);
            const short ig = il / 4;
            const short is = il / 2;
            const uchar2 sc = ggml_get_scale_min_k4(is, blk + 4);
            const float dl = d * float(sc.x);
            const float ml = dmin * float(sc.y);
            device const uchar* qh = blk + 16 + 16 * (il & 1);
            device const uchar* ql = blk + 48 + 32 * ig + 16 * (il & 1);
            const uint8_t u = uint8_t(1u << is);
            const bool hi = (il & 2) != 0;
            for (short i = 0; i < 16; ++i) {
                const uint q4 = hi ? (uint(ql[i]) >> 4) : (uint(ql[i]) & 0x0Fu);
                const uint q5 = q4 + ((qh[i] & u) ? 16u : 0u);
                reg[i / 4][i % 4] = dl * float(q5) - ml;
            }
        }

        inline void deq16_q6_k(
            device const uchar* blk, short il, device const GGMLGridTables* grids, thread float4x4& reg)
        {
            (void)grids;
            const float d = ggml_ldhalf(blk + 208);
            const float sc = float(int8_t(blk[192 + il]));
            const float dl = d * sc;
            const short half_idx = il / 8;
            const short quarter  = (il / 2) & 3;
            const short sub16    = il & 1;
            device const uchar* ql = blk + 64 * half_idx + 32 * (quarter & 1) + 16 * sub16;
            device const uchar* qh = blk + 128 + 32 * half_idx + 16 * sub16;
            const bool hi_nib = (quarter >= 2);
            const short h_shift = 2 * quarter;
            for (short i = 0; i < 16; ++i) {
                const uint low4  = hi_nib ? (uint(ql[i]) >> 4) : (uint(ql[i]) & 0x0Fu);
                const uint high2 = (uint(qh[i]) >> h_shift) & 3u;
                const int q6 = int(low4 | (high2 << 4)) - 32;
                reg[i / 4][i % 4] = dl * float(q6);
            }
        }

        inline void deq16_iq4_nl(
            device const uchar* blk, short il, device const GGMLGridTables* grids, thread float4x4& reg)
        {
            (void)grids;
            const float d = ggml_ldhalf(blk);
            device const uchar* qs = blk + 2;
            const short shr = 4 * il;
            for (short i = 0; i < 16; ++i) {
                reg[i / 4][i % 4] = d * kvalues_iq4nl_f[(qs[i] >> shr) & 0x0Fu];
            }
        }

        inline void deq16_iq4_xs(
            device const uchar* blk, short il, device const GGMLGridTables* grids, thread float4x4& reg)
        {
            (void)grids;
            const float d_all = ggml_ldhalf(blk + 0);
            const uint16_t scales_h = ggml_ld16(blk + 2);
            const short ib = il / 2;
            const short sub = il & 1;
            const uchar sl = blk[4 + ib / 2];
            const int ls = int((sl >> (4 * (ib & 1))) & 0x0Fu) | (int((scales_h >> (2 * ib)) & 3u) << 4);
            const float dl = d_all * float(ls - 32);
            device const uchar* qs = blk + 8 + 16 * ib;
            const short shr = 4 * sub;
            for (short i = 0; i < 16; ++i) {
                reg[i / 4][i % 4] = dl * kvalues_iq4nl_f[(qs[i] >> shr) & 0x0Fu];
            }
        }

        inline void deq16_iq1_s(
            device const uchar* blk, short il, device const GGMLGridTables* grids, thread float4x4& reg)
        {
            const short ib32 = il / 2;
            const short sub  = il & 1;
            const float d = ggml_ldhalf(blk + 0);
            device const uchar* qs = blk + 2 + 4 * ib32 + 2 * sub;
            const uint16_t qh = ggml_ld16(blk + 34 + 2 * ib32);
            const float dl = d * float(2 * int((qh >> 12) & 7u) + 1);
            const float ml = dl * ((qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA));
            const uint16_t h = qh >> (6 * sub);
            const uint32_t g1 = grids->iq1s_grid_gpu[uint(qs[0]) | ((uint(h) << 8) & 0x700u)];
            const uint32_t g2 = grids->iq1s_grid_gpu[uint(qs[1]) | ((uint(h) << 5) & 0x700u)];
            for (short i = 0; i < 4; ++i) {
                const uint b1 = (g1 >> (8 * i)) & 0xFFu;
                const uint b2 = (g2 >> (8 * i)) & 0xFFu;
                reg[0][i] = dl * float(b1 & 0x0Fu) + ml;
                reg[1][i] = dl * float(b1 >> 4)    + ml;
                reg[2][i] = dl * float(b2 & 0x0Fu) + ml;
                reg[3][i] = dl * float(b2 >> 4)    + ml;
            }
        }

        inline void deq16_iq1_m(
            device const uchar* blk, short il, device const GGMLGridTables* grids, thread float4x4& reg)
        {
            const short ib32 = il / 2;
            const short sub  = il & 1;
            const uint16_t sc0 = ggml_ld16(blk + 48);
            const uint16_t sc1 = ggml_ld16(blk + 50);
            const uint16_t sc2 = ggml_ld16(blk + 52);
            const uint16_t sc3 = ggml_ld16(blk + 54);
            const uint16_t d_bits = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
            const float d = float(as_type<half>(d_bits));
            const uint16_t scw = ggml_ld16(blk + 48 + 2 * (ib32 / 2));
            const float dl = d * float(2 * int((scw >> (6 * (ib32 & 1) + 3 * sub)) & 7u) + 1);
            device const uchar* qs = blk + 4 * ib32 + 2 * sub;
            const uint8_t qh = blk[32 + 2 * ib32 + sub];
            const float ml1 = dl * ((qh & 0x08u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA));
            const float ml2 = dl * ((qh & 0x80u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA));
            const uint32_t g1 = grids->iq1s_grid_gpu[uint(qs[0]) | ((uint(qh) << 8) & 0x700u)];
            const uint32_t g2 = grids->iq1s_grid_gpu[uint(qs[1]) | ((uint(qh) << 4) & 0x700u)];
            for (short i = 0; i < 4; ++i) {
                const uint b1 = (g1 >> (8 * i)) & 0xFFu;
                const uint b2 = (g2 >> (8 * i)) & 0xFFu;
                reg[0][i] = dl * float(b1 & 0x0Fu) + ml1;
                reg[1][i] = dl * float(b1 >> 4)    + ml1;
                reg[2][i] = dl * float(b2 & 0x0Fu) + ml2;
                reg[3][i] = dl * float(b2 >> 4)    + ml2;
            }
        }

        inline void deq16_iq2_xxs(
            device const uchar* blk, short il, device const GGMLGridTables* grids, thread float4x4& reg)
        {
            const float d = ggml_ldhalf(blk + 0);
            const short ib32 = il / 2;
            const short sub  = il & 1;
            device const uchar* qsub = blk + 2 + 8 * ib32;
            const uint32_t aux32_s = ggml_ld32_a2(qsub + 4);
            const float dl = d * (0.5f + float(aux32_s >> 28)) * 0.25f;
            const uint64_t g0 = grids->iq2xxs_grid[qsub[2 * sub + 0]];
            const uint64_t g1 = grids->iq2xxs_grid[qsub[2 * sub + 1]];
            const uint8_t s0 = grids->ksigns_iq2xs[(aux32_s >> (14 * sub)) & 127u];
            const uint8_t s1 = grids->ksigns_iq2xs[(aux32_s >> (14 * sub + 7)) & 127u];
            for (short i = 0; i < 8; ++i) {
                const float v0 = float((g0 >> (8 * i)) & 0xFFu);
                const float v1 = float((g1 >> (8 * i)) & 0xFFu);
                reg[i / 4][i % 4]     = dl * v0 * ((s0 & kmask_iq2xs_c[i]) ? -1.0f : 1.0f);
                reg[2 + i / 4][i % 4] = dl * v1 * ((s1 & kmask_iq2xs_c[i]) ? -1.0f : 1.0f);
            }
        }

        inline void deq16_iq2_xs(
            device const uchar* blk, short il, device const GGMLGridTables* grids, thread float4x4& reg)
        {
            const float d = ggml_ldhalf(blk + 0);
            const short ib32 = il / 2;
            const short sub  = il & 1;
            const float dl = d * (0.5f + float((blk[66 + ib32] >> (4 * sub)) & 0x0Fu)) * 0.25f;
            const uint16_t q0 = ggml_ld16(blk + 2 + 8 * ib32 + 4 * sub + 0);
            const uint16_t q1 = ggml_ld16(blk + 2 + 8 * ib32 + 4 * sub + 2);
            const uint64_t g0 = grids->iq2xs_grid[q0 & 511u];
            const uint64_t g1 = grids->iq2xs_grid[q1 & 511u];
            const uint8_t s0 = grids->ksigns_iq2xs[q0 >> 9];
            const uint8_t s1 = grids->ksigns_iq2xs[q1 >> 9];
            for (short i = 0; i < 8; ++i) {
                const float v0 = float((g0 >> (8 * i)) & 0xFFu);
                const float v1 = float((g1 >> (8 * i)) & 0xFFu);
                reg[i / 4][i % 4]     = dl * v0 * ((s0 & kmask_iq2xs_c[i]) ? -1.0f : 1.0f);
                reg[2 + i / 4][i % 4] = dl * v1 * ((s1 & kmask_iq2xs_c[i]) ? -1.0f : 1.0f);
            }
        }

        inline void deq16_iq2_s(
            device const uchar* blk, short il, device const GGMLGridTables* grids, thread float4x4& reg)
        {
            const float d = ggml_ldhalf(blk + 0);
            const short ib32 = il / 2;
            const short sub  = il & 1;
            device const uchar* qs    = blk + 2 + 4 * ib32 + 2 * sub;
            device const uchar* signs = qs + 32;
            const uint8_t qh = blk[66 + ib32] >> (4 * sub);
            const float dl = d * (0.5f + float((blk[74 + ib32] >> (4 * sub)) & 0x0Fu)) * 0.25f;
            const uint64_t g0 = grids->iq2s_grid[uint(qs[0]) | ((uint(qh) << 8) & 0x300u)];
            const uint64_t g1 = grids->iq2s_grid[uint(qs[1]) | ((uint(qh) << 6) & 0x300u)];
            for (short i = 0; i < 8; ++i) {
                const float v0 = float((g0 >> (8 * i)) & 0xFFu);
                const float v1 = float((g1 >> (8 * i)) & 0xFFu);
                reg[i / 4][i % 4]     = dl * v0 * ((signs[0] & kmask_iq2xs_c[i]) ? -1.0f : 1.0f);
                reg[2 + i / 4][i % 4] = dl * v1 * ((signs[1] & kmask_iq2xs_c[i]) ? -1.0f : 1.0f);
            }
        }

        inline void deq16_iq3_xxs(
            device const uchar* blk, short il, device const GGMLGridTables* grids, thread float4x4& reg)
        {
            const float d = ggml_ldhalf(blk + 0);
            const short ib32 = il / 2;
            const short sub  = il & 1;
            device const uchar* q3 = blk + 2 + 8 * ib32 + 4 * sub;
            const uint32_t aux32 = ggml_ld32_a2(blk + 2 + 64 + 4 * ib32);
            const float dl = d * (0.5f + float(aux32 >> 28)) * 0.5f;
            const uint32_t g0 = grids->iq3xxs_grid[q3[0]];
            const uint32_t g1 = grids->iq3xxs_grid[q3[1]];
            const uint32_t g2 = grids->iq3xxs_grid[q3[2]];
            const uint32_t g3 = grids->iq3xxs_grid[q3[3]];
            const uint8_t s0 = grids->ksigns_iq2xs[(aux32 >> (14 * sub)) & 127u];
            const uint8_t s1 = grids->ksigns_iq2xs[(aux32 >> (14 * sub + 7)) & 127u];
            for (short i = 0; i < 4; ++i) {
                reg[0][i] = dl * float((g0 >> (8 * i)) & 0xFFu) * ((s0 & kmask_iq2xs_c[i + 0]) ? -1.0f : 1.0f);
                reg[1][i] = dl * float((g1 >> (8 * i)) & 0xFFu) * ((s0 & kmask_iq2xs_c[i + 4]) ? -1.0f : 1.0f);
                reg[2][i] = dl * float((g2 >> (8 * i)) & 0xFFu) * ((s1 & kmask_iq2xs_c[i + 0]) ? -1.0f : 1.0f);
                reg[3][i] = dl * float((g3 >> (8 * i)) & 0xFFu) * ((s1 & kmask_iq2xs_c[i + 4]) ? -1.0f : 1.0f);
            }
        }

        inline void deq16_iq3_s(
            device const uchar* blk, short il, device const GGMLGridTables* grids, thread float4x4& reg)
        {
            const float d = ggml_ldhalf(blk + 0);
            const short ib32 = il / 2;
            const short sub  = il & 1;
            device const uchar* qs    = blk + 2 + 8 * ib32 + 4 * sub;
            device const uchar* signs = blk + 74 + 4 * ib32 + 2 * sub;
            const uint8_t qh = blk[66 + ib32] >> (4 * sub);
            const float dl = d * float(1 + 2 * int((blk[106 + ib32 / 2] >> (4 * (ib32 & 1))) & 0x0Fu));
            const uint32_t g0 = grids->iq3s_grid[uint(qs[0]) | ((uint(qh) << 8) & 256u)];
            const uint32_t g1 = grids->iq3s_grid[uint(qs[1]) | ((uint(qh) << 7) & 256u)];
            const uint32_t g2 = grids->iq3s_grid[uint(qs[2]) | ((uint(qh) << 6) & 256u)];
            const uint32_t g3 = grids->iq3s_grid[uint(qs[3]) | ((uint(qh) << 5) & 256u)];
            for (short i = 0; i < 4; ++i) {
                reg[0][i] = dl * float((g0 >> (8 * i)) & 0xFFu) * ((signs[0] & kmask_iq2xs_c[i + 0]) ? -1.0f : 1.0f);
                reg[1][i] = dl * float((g1 >> (8 * i)) & 0xFFu) * ((signs[0] & kmask_iq2xs_c[i + 4]) ? -1.0f : 1.0f);
                reg[2][i] = dl * float((g2 >> (8 * i)) & 0xFFu) * ((signs[1] & kmask_iq2xs_c[i + 0]) ? -1.0f : 1.0f);
                reg[3][i] = dl * float((g3 >> (8 * i)) & 0xFFu) * ((signs[1] & kmask_iq2xs_c[i + 4]) ? -1.0f : 1.0f);
            }
        }

        // =====================================================================
        // PART 2: Multi-Row Matmul Kernel Template (simdgroup_float8x8, M >= 1)
        // =====================================================================
        // Tile: NR0 = 64 (along N / weight rows), NR1 = 32 (along M / batch),
        // NK = 32. 128 threads (4 SIMD groups) per threadgroup, 12 KiB shmem.
        // All staging and MACs stay in float32 so F32 inputs achieve float32
        // rounding order and BF16 inputs achieve BF16 rounding order.

        template <uint BLOCK_BYTES, short NL,
                  void (*DEQ16)(device const uchar*, short, device const GGMLGridTables*, thread float4x4&)>
        inline void ggml_matmul_impl(
            device const uchar* weights_buf,
            device const uchar* input_buf,
            device uchar* output_buf,
            constant GGMLMatParams& params,
            device const GGMLGridTables* grids,
            threadgroup char* shmem,
            uint3 tgpig,
            ushort tiitg,
            ushort sgitg)
        {
            constexpr int NR0 = 64;
            constexpr int NR1 = 32;
            constexpr int NK  = 32;
            constexpr int NL0 = NK / 16; // 2
            constexpr int NL1 = NK / 8;  // 4

            const int N = int(params.rows);
            const int K = int(params.cols);
            const int M = int(params.batch);
            const uint64_t row_bytes = uint64_t(params.row_bytes);
            const bool input_bf16 = (params.flags & GGML_FLAG_INPUT_BF16) != 0u;

            const int r0 = int(tgpig.y) * NR0;
            const int r1 = int(tgpig.x) * NR1;
            if (r0 >= N || r1 >= M) {
                return;
            }

            const short nr0 = short(min(N - r0, NR0));
            const short nr1 = short(min(M - r1, NR1));

            const short lr0 = min(short(tiitg / NL0), short(nr0 - 1));
            const short lr1 = min(short(tiitg / NL1), short(nr1 - 1));
            const short il0 = short(tiitg % NL0);
            short il = il0;

            device const uchar* w_base = weights_buf + params.weight_byte_offset;
            device const uchar* x_base = input_buf + params.input_byte_offset;
            device uchar* y_base       = output_buf + params.output_byte_offset;

            device const uchar* w_ptr = w_base + uint64_t(r0 + int(lr0)) * row_bytes;
            const short iy = 8 * short(tiitg % NL1);
            const uint64_t x_row_elems = uint64_t(r1 + int(lr1)) * uint64_t(K);

            threadgroup float* sa = (threadgroup float*)shmem;
            threadgroup float* sb = sa + NR0 * NK;

            simdgroup_float8x8 ma[4];
            simdgroup_float8x8 mb[2];
            simdgroup_float8x8 mc[8];
            for (short i = 0; i < 8; ++i) {
                mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }

            const bool sg_active = (nr1 > 16) || (sgitg < 2);

            for (int loop_k = 0; loop_k < K; loop_k += NK) {
                float4x4 temp_a;
                DEQ16(w_ptr, il, grids, temp_a);

                threadgroup_barrier(mem_flags::mem_threadgroup);

                const short sy_a = short(tiitg / NL0) / 8;
                const short lx_a = short(tiitg / NL0) % 8;
                for (short i = 0; i < 16; ++i) {
                    const short sx_a = 2 * il0 + i / 8;
                    const short ly_a = i % 8;
                    const short ib_a = 8 * sx_a + sy_a;
                    sa[64 * ib_a + 8 * ly_a + lx_a] = temp_a[i / 4][i % 4];
                }

                const short sx_b = short(tiitg % NL1);
                const short sy_b = short(tiitg / NL1) / 8;
                const short ly_b = short(tiitg / NL1) % 8;
                const short ib_b = 4 * sx_b + sy_b;
                threadgroup float* sb_dst = sb + 64 * ib_b + 8 * ly_b;
                const uint64_t x_off = x_row_elems + uint64_t(loop_k + int(iy));
                if (input_bf16) {
                    device const bfloat* xb = ((device const bfloat*)x_base) + x_off;
                    for (short i = 0; i < 8; ++i) {
                        sb_dst[i] = float(xb[i]);
                    }
                } else {
                    device const float* xf = ((device const float*)x_base) + x_off;
                    for (short i = 0; i < 8; ++i) {
                        sb_dst[i] = xf[i];
                    }
                }

                il = (il + 2 < NL) ? (il + 2) : (il & 1);
                if (il < 2) {
                    w_ptr += BLOCK_BYTES;
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg_active) {
                    threadgroup const float* lsma = sa + 4 * 64 * (sgitg & 1);
                    threadgroup const float* lsmb = sb + 2 * 64 * (sgitg >> 1);
                    for (short ik = 0; ik < NK / 8; ++ik) {
                        simdgroup_barrier(mem_flags::mem_none);
                        for (short i = 0; i < 4; ++i) {
                            simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
                        }
                        simdgroup_barrier(mem_flags::mem_none);
                        for (short i = 0; i < 2; ++i) {
                            simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
                        }
                        simdgroup_barrier(mem_flags::mem_none);
                        for (short i = 0; i < 8; ++i) {
                            simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
                        }
                        lsma += 8 * 64;
                        lsmb += 4 * 64;
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                threadgroup float* temp_str =
                    ((threadgroup float*)shmem) + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
                for (short i = 0; i < 8; ++i) {
                    simdgroup_store(mc[i], temp_str + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const float* out_tile = (threadgroup const float*)shmem;
            const uint total_out = uint(nr1) * uint(nr0);
            for (uint idx = uint(tiitg); idx < total_out; idx += 128u) {
                const uint dm = idx / uint(nr0);
                const uint dn = idx % uint(nr0);
                const uint64_t out_idx = uint64_t(r1 + int(dm)) * uint64_t(N) + uint64_t(r0 + int(dn));
                ggml_store_y(y_base, out_idx, out_tile[dm * uint(NR0) + dn], params.flags);
            }
        }

        #define GGML_MATMUL_KERNEL(name, bbytes, nl, deqfn)                             \
            kernel void name(                                                           \
                device const uchar* weights [[buffer(0)]],                              \
                device const uchar* input [[buffer(1)]],                                \
                device uchar* output [[buffer(2)]],                                     \
                constant GGMLMatParams& params [[buffer(3)]],                           \
                device const GGMLGridTables* grids [[buffer(4)]],                       \
                threadgroup char* shmem [[threadgroup(0)]],                             \
                uint3 tgpig [[threadgroup_position_in_grid]],                           \
                ushort tiitg [[thread_index_in_threadgroup]],                           \
                ushort sgitg [[simdgroup_index_in_threadgroup]])                        \
            {                                                                           \
                ggml_matmul_impl<bbytes, nl, deqfn>(                                    \
                    weights, input, output, params, grids, shmem, tgpig, tiitg, sgitg); \
            }

        GGML_MATMUL_KERNEL(ggml_matmul_q8_0,     34,  2, deq16_q8_0)
        GGML_MATMUL_KERNEL(ggml_matmul_q2_k,     84, 16, deq16_q2_k)
        GGML_MATMUL_KERNEL(ggml_matmul_q3_k,    110, 16, deq16_q3_k)
        GGML_MATMUL_KERNEL(ggml_matmul_q4_k,    144, 16, deq16_q4_k)
        GGML_MATMUL_KERNEL(ggml_matmul_q5_k,    176, 16, deq16_q5_k)
        GGML_MATMUL_KERNEL(ggml_matmul_q6_k,    210, 16, deq16_q6_k)
        GGML_MATMUL_KERNEL(ggml_matmul_iq4_nl,   18,  2, deq16_iq4_nl)
        GGML_MATMUL_KERNEL(ggml_matmul_iq4_xs,  136, 16, deq16_iq4_xs)
        GGML_MATMUL_KERNEL(ggml_matmul_iq1_s,    50, 16, deq16_iq1_s)
        GGML_MATMUL_KERNEL(ggml_matmul_iq1_m,    56, 16, deq16_iq1_m)
        GGML_MATMUL_KERNEL(ggml_matmul_iq2_xxs,  66, 16, deq16_iq2_xxs)
        GGML_MATMUL_KERNEL(ggml_matmul_iq2_xs,   74, 16, deq16_iq2_xs)
        GGML_MATMUL_KERNEL(ggml_matmul_iq2_s,    82, 16, deq16_iq2_s)
        GGML_MATMUL_KERNEL(ggml_matmul_iq3_xxs,  98, 16, deq16_iq3_xxs)
        GGML_MATMUL_KERNEL(ggml_matmul_iq3_s,   110, 16, deq16_iq3_s)

        // =====================================================================
        // PART 3: SIMD-Group-Parallel M = 1 Matvec Kernels (All 15 Formats)
        //         + GPU-Indexed Batched MoE Entry Points (grid.y = K)
        // =====================================================================

        struct GGMLDenseRowMap {
            uint64_t in_stride;
            uint64_t out_stride;
            inline uint64_t in_row_elems(uint m) const { return uint64_t(m) * in_stride; }
            inline uint64_t out_row_elems(uint m) const { return uint64_t(m) * out_stride; }
        };

        template <uint M>
        struct GGMLDedupRowMap {
            uint32_t in_idx[M];
            uint64_t in_stride_elems;
            device const uint32_t* out_idx_ptr;
            uint64_t out_stride_elems;
            inline uint64_t in_row_elems(uint m) const { return uint64_t(in_idx[m]) * in_stride_elems; }
            inline uint64_t out_row_elems(uint m) const { return uint64_t(out_idx_ptr[m]) * out_stride_elems; }
        };

        template <uint M>
        inline GGMLDedupRowMap<M> ggml_make_dedup_map(
            device const uint32_t* in_idx_ptr,
            uint64_t in_stride_elems,
            device const uint32_t* out_idx_ptr,
            uint64_t out_stride_elems)
        {
            GGMLDedupRowMap<M> map;
            #pragma unroll
            for (uint j = 0; j < M; ++j) {
                map.in_idx[j] = in_idx_ptr[j];
            }
            map.in_stride_elems = in_stride_elems;
            map.out_idx_ptr = out_idx_ptr;
            map.out_stride_elems = out_stride_elems;
            return map;
        }

        // Q2_K, Q3_K, IQ4_NL, IQ1_S and the single-row Q5_K have a body of their own each, for one input row, NSG = 2 and
        // tables read from device memory. The other formats follow in PART 3b. A direct kernel and its indexed one share
        // the body, so they give the same bits.

        #define GGML_MATVEC_ENTRY_PAIR(fmt)                                             \
            kernel void ggml_matvec_##fmt(                                              \
                device const uchar* weights [[buffer(0)]],                              \
                device const uchar* input [[buffer(1)]],                                \
                device uchar* output [[buffer(2)]],                                     \
                constant GGMLMatParams& params [[buffer(3)]],                           \
                device const GGMLGridTables* grids [[buffer(4)]],                           \
                uint3 tgpig [[threadgroup_position_in_grid]],                           \
                ushort tiisg [[thread_index_in_simdgroup]],                             \
                ushort sgitg [[simdgroup_index_in_threadgroup]])                        \
            {                                                                           \
                const uint64_t m = uint64_t(tgpig.x);                                   \
                if (m >= uint64_t(params.batch)) return;                                \
                const uint64_t in_elem = (params.flags & GGML_FLAG_INPUT_BF16) ? 2ull : 4ull;  \
                const uint64_t out_elem = (params.flags & GGML_FLAG_OUTPUT_BF16) ? 2ull : 4ull; \
                ggml_matvec_##fmt##_impl(                                               \
                    weights + params.weight_byte_offset,                                \
                    input + params.input_byte_offset + m * uint64_t(params.cols) * in_elem,   \
                    output + params.output_byte_offset + m * uint64_t(params.rows) * out_elem, \
                    params.rows, params.cols, params.row_bytes, params.flags,           \
                    grids, tgpig.y, tiisg, sgitg);                                      \
            }                                                                           \
            kernel void ggml_matvec_indexed_##fmt(                                      \
                device const uchar* weights [[buffer(0)]],                              \
                device const uchar* input [[buffer(1)]],                                \
                device uchar* output [[buffer(2)]],                                     \
                constant GGMLIndexedMatParams& params [[buffer(3)]],                    \
                device const GGMLGridTables* grids [[buffer(4)]],                           \
                device const uchar* slot_indices_buf [[buffer(5)]],                     \
                uint3 tgpig [[threadgroup_position_in_grid]],                           \
                ushort tiisg [[thread_index_in_simdgroup]],                             \
                ushort sgitg [[simdgroup_index_in_threadgroup]])                        \
            {                                                                           \
                if (tgpig.y >= params.expert_count) return;                             \
                device const uint32_t* slots =                                          \
                    (device const uint32_t*)(slot_indices_buf + params.slot_indices_byte_offset); \
                const uint64_t k = uint64_t(tgpig.y);                                   \
                const uint64_t in_slot = (params.input_group_size > 1u)                 \
                    ? (k / uint64_t(params.input_group_size))                           \
                    : k;                                                                \
                const uint64_t slot = uint64_t(slots[k]);                               \
                ggml_matvec_##fmt##_impl(                                               \
                    weights + params.weight_base_offset + slot * params.expert_stride_bytes, \
                    input + params.input_base_offset + in_slot * params.input_expert_stride_bytes, \
                    output + params.output_base_offset + k * params.output_expert_stride_bytes, \
                    params.rows, params.cols, params.row_bytes, params.flags,           \
                    grids, tgpig.x, tiisg, sgitg);                                      \
            }

        // ---- 2. Q2_K (256 elems, 84 B) ----
        inline void ggml_matvec_q2_k_impl(
            device const uchar* w_base,
            device const uchar* x_base,
            device uchar* y_base,
            uint32_t rows,
            uint32_t cols,
            uint32_t row_bytes_u32,
            uint32_t flags,
            device const GGMLGridTables* grids,
            uint tgpig_x,
            ushort tiisg,
            ushort sgitg)
        {
            (void)grids;
            constexpr uint NR0 = 4u;
            constexpr uint NSG = 2u;
            const uint N = rows;
            const uint first_row = (tgpig_x * NSG + uint(sgitg)) * NR0;
            if (first_row >= N) return;

            const uint nb = cols / 256u;
            const uint64_t row_bytes = uint64_t(row_bytes_u32);
            const bool input_bf16 = (flags & GGML_FLAG_INPUT_BF16) != 0u;

            device const uchar* row_ptr[NR0];
            for (uint r = 0; r < NR0; ++r) {
                row_ptr[r] = w_base + uint64_t(min(first_row + r, N - 1u)) * row_bytes;
            }

            const uint ix = uint(tiisg) / 8u; // 0..3
            const uint it = uint(tiisg) % 8u; // 0..7
            const uint iq = it / 4u;          // 0..1
            const uint ir = it % 4u;          // 0..3
            const uint is = (8u * ir) / 16u;  // 0..1

            float yl[32];
            float sumf[NR0] = { 0.0f, 0.0f, 0.0f, 0.0f };

            for (uint ib = ix; ib < nb; ib += 4u) {
                const uint64_t x0 = uint64_t(ib) * 256u + uint64_t(128u * iq + 8u * ir);
                ggml_load_x<8>(x_base, x0 +  0u, input_bf16, yl +  0);
                ggml_load_x<8>(x_base, x0 + 32u, input_bf16, yl +  8);
                ggml_load_x<8>(x_base, x0 + 64u, input_bf16, yl + 16);
                ggml_load_x<8>(x_base, x0 + 96u, input_bf16, yl + 24);

                float4 sumy = float4(0.0f);
                for (short i = 0; i < 8; ++i) {
                    sumy[0] += yl[i +  0];
                    sumy[1] += yl[i +  8];
                    sumy[2] += yl[i + 16];
                    sumy[3] += yl[i + 24];
                }

                const uint64_t boff = uint64_t(ib) * 84u;
                for (uint r = 0; r < NR0; ++r) {
                    device const uchar* blk = row_ptr[r] + boff;
                    device const uchar* sc = blk + 8u * iq + is;
                    device const uint16_t* qs = (device const uint16_t*)(blk + 16u) + 16u * iq + 4u * ir;
                    const float dall = ggml_ldhalf(blk + 80u);
                    const float dmin = ggml_ldhalf(blk + 82u) * (1.0f / 16.0f);

                    float4 acc1 = float4(0.0f);
                    float4 acc2 = float4(0.0f);
                    #pragma unroll
                    for (short i = 0; i < 4; ++i) {
                        const uint16_t q = qs[i];
                        acc1[0] += yl[2 * i +  0] * float(q & 0x0003u);
                        acc2[0] += yl[2 * i +  1] * float(q & 0x0300u);
                        acc1[1] += yl[2 * i +  8] * float(q & 0x000Cu);
                        acc2[1] += yl[2 * i +  9] * float(q & 0x0C00u);
                        acc1[2] += yl[2 * i + 16] * float(q & 0x0030u);
                        acc2[2] += yl[2 * i + 17] * float(q & 0x3000u);
                        acc1[3] += yl[2 * i + 24] * float(q & 0x00C0u);
                        acc2[3] += yl[2 * i + 25] * float(q & 0xC000u);
                    }
                    sumf[r] += dall * (
                        (acc1[0] + (1.0f / 256.0f) * acc2[0]) * float(sc[0] & 0x0Fu) +
                        (acc1[1] + (1.0f / 256.0f) * acc2[1]) * float(sc[2] & 0x0Fu) * (1.0f / 4.0f) +
                        (acc1[2] + (1.0f / 256.0f) * acc2[2]) * float(sc[4] & 0x0Fu) * (1.0f / 16.0f) +
                        (acc1[3] + (1.0f / 256.0f) * acc2[3]) * float(sc[6] & 0x0Fu) * (1.0f / 64.0f)
                    ) - dmin * (
                        sumy[0] * float(sc[0] & 0xF0u) +
                        sumy[1] * float(sc[2] & 0xF0u) +
                        sumy[2] * float(sc[4] & 0xF0u) +
                        sumy[3] * float(sc[6] & 0xF0u)
                    );
                }
            }

            for (uint r = 0; r < NR0; ++r) {
                const float tot = simd_sum(sumf[r]);
                if (tiisg == 0 && first_row + r < N) {
                    ggml_store_y(y_base, uint64_t(first_row + r), tot, flags);
                }
            }
        }
        GGML_MATVEC_ENTRY_PAIR(q2_k)

        // ---- 3. Q3_K (256 elems, 110 B) ----
        inline void ggml_matvec_q3_k_impl(
            device const uchar* w_base,
            device const uchar* x_base,
            device uchar* y_base,
            uint32_t rows,
            uint32_t cols,
            uint32_t row_bytes_u32,
            uint32_t flags,
            device const GGMLGridTables* grids,
            uint tgpig_x,
            ushort tiisg,
            ushort sgitg)
        {
            (void)grids;
            constexpr uint NR0 = 2u;
            constexpr uint NSG = 2u;
            const uint N = rows;
            const uint first_row = (tgpig_x * NSG + uint(sgitg)) * NR0;
            if (first_row >= N) return;

            const uint nb = cols / 256u;
            const uint64_t row_bytes = uint64_t(row_bytes_u32);
            const bool input_bf16 = (flags & GGML_FLAG_INPUT_BF16) != 0u;

            device const uchar* row_ptr[NR0];
            for (uint r = 0; r < NR0; ++r) {
                row_ptr[r] = w_base + uint64_t(min(first_row + r, N - 1u)) * row_bytes;
            }

            const short tid = short(tiisg) / 4;
            const uint  ix  = uint(tiisg) % 4u;
            const short ip  = tid / 4;
            const short il  = 2 * ((tid % 4) / 2);
            const short ir  = tid % 2;
            const short l0  = 8 * ir;

            const ushort4 mm[4] = {
                { 0x0001u, 0x0100u, 0x0002u, 0x0200u },
                { 0x0004u, 0x0400u, 0x0008u, 0x0800u },
                { 0x0010u, 0x1000u, 0x0020u, 0x2000u },
                { 0x0040u, 0x4000u, 0x0080u, 0x8000u },
            };
            const uint4 qm[2] = {
                { 0x0003u, 0x0300u, 0x000Cu, 0x0C00u },
                { 0x0030u, 0x3000u, 0x00C0u, 0xC000u },
            };
            const ushort4 hm = mm[2 * ip + il / 2];
            const uint4   qm_sel = qm[il / 2];
            const short shift = 2 * il;
            const float v1 = (il == 0) ? 4.0f : 64.0f;
            const float v2 = 4.0f * v1;
            const uint16_t s_shift1 = uint16_t(4 * ip);
            const uint16_t s_shift2 = uint16_t(s_shift1 + il);
            const uint q_offset = uint(32 * ip + l0);
            const uint y_offset = uint(128 * ip + 32 * il + l0);

            float yl[32];
            float sumf1[NR0] = { 0.0f, 0.0f };
            float sumf2[NR0] = { 0.0f, 0.0f };

            for (uint ib = ix; ib < nb; ib += 4u) {
                const uint64_t x0 = uint64_t(ib) * 256u + uint64_t(y_offset);
                ggml_load_x<8>(x_base, x0 +  0u, input_bf16, yl +  0);
                ggml_load_x<8>(x_base, x0 + 16u, input_bf16, yl +  8);
                ggml_load_x<8>(x_base, x0 + 32u, input_bf16, yl + 16);
                ggml_load_x<8>(x_base, x0 + 48u, input_bf16, yl + 24);

                const uint64_t boff = uint64_t(ib) * 110u;
                for (uint r = 0; r < NR0; ++r) {
                    device const uchar* blk = row_ptr[r] + boff;
                    device const uint16_t* h = (device const uint16_t*)(blk + uint(l0));
                    device const uint16_t* q = (device const uint16_t*)(blk + 32u + q_offset);
                    device const uint16_t* a = (device const uint16_t*)(blk + 96u);
                    const float d_all = ggml_ldhalf(blk + 108u);

                    uint32_t hi_word = uint32_t(a[4]) | (uint32_t(a[5]) << 16);
                    uint32_t aux32   = ((hi_word >> s_shift2) << 4) & 0x30303030u;
                    uint32_t lo_word = uint32_t(a[il + 0]) | (uint32_t(a[il + 1]) << 16);
                    uint32_t sc32    = ((lo_word >> s_shift1) & 0x0F0F0F0Fu) | aux32;
                    const int sc0 = int((sc32 >>  0) & 0xFFu) - 32;
                    const int sc1 = int((sc32 >>  8) & 0xFFu) - 32;
                    const int sc2 = int((sc32 >> 16) & 0xFFu) - 32;
                    const int sc3 = int((sc32 >> 24) & 0xFFu) - 32;

                    float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f;
                    #pragma unroll
                    for (short l = 0; l < 4; ++l) {
                        const uint32_t qs = uint32_t(q[l]);
                        const uint16_t hv = h[l];
                        s1 += yl[2 * l +  0] * float(qs & qm_sel[0]);
                        s2 += yl[2 * l +  1] * float(qs & qm_sel[1]);
                        s3 += ((hv & hm[0]) ? 0.0f : yl[2 * l +  0]) + ((hv & hm[1]) ? 0.0f : yl[2 * l +  1]);
                        s4 += yl[2 * l + 16] * float(qs & qm_sel[2]);
                        s5 += yl[2 * l + 17] * float(qs & qm_sel[3]);
                        s6 += ((hv & hm[2]) ? 0.0f : yl[2 * l + 16]) + ((hv & hm[3]) ? 0.0f : yl[2 * l + 17]);
                    }
                    float d1 = d_all * (s1 + (1.0f / 256.0f) * s2 - s3 * v1);
                    float d2 = d_all * (s4 + (1.0f / 256.0f) * s5 - s6 * v2);
                    sumf1[r] += d1 * float(sc0);
                    sumf2[r] += d2 * float(sc2);

                    s1 = 0.0f; s2 = 0.0f; s3 = 0.0f; s4 = 0.0f; s5 = 0.0f; s6 = 0.0f;
                    #pragma unroll
                    for (short l = 0; l < 4; ++l) {
                        const uint32_t qs = uint32_t(q[l + 8]);
                        const uint16_t hv = h[l + 8];
                        s1 += yl[2 * l +  8] * float(qs & qm_sel[0]);
                        s2 += yl[2 * l +  9] * float(qs & qm_sel[1]);
                        s3 += ((hv & hm[0]) ? 0.0f : yl[2 * l +  8]) + ((hv & hm[1]) ? 0.0f : yl[2 * l +  9]);
                        s4 += yl[2 * l + 24] * float(qs & qm_sel[2]);
                        s5 += yl[2 * l + 25] * float(qs & qm_sel[3]);
                        s6 += ((hv & hm[2]) ? 0.0f : yl[2 * l + 24]) + ((hv & hm[3]) ? 0.0f : yl[2 * l + 25]);
                    }
                    d1 = d_all * (s1 + (1.0f / 256.0f) * s2 - s3 * v1);
                    d2 = d_all * (s4 + (1.0f / 256.0f) * s5 - s6 * v2);
                    sumf1[r] += d1 * float(sc1);
                    sumf2[r] += d2 * float(sc3);
                }
            }

            const float inv_shift = 1.0f / float(1 << shift);
            for (uint r = 0; r < NR0; ++r) {
                const float tot = simd_sum((sumf1[r] + 0.25f * sumf2[r]) * inv_shift);
                if (tiisg == 0 && first_row + r < N) {
                    ggml_store_y(y_base, uint64_t(first_row + r), tot, flags);
                }
            }
        }
        GGML_MATVEC_ENTRY_PAIR(q3_k)

        // Q5_K for a caller without the multi-row kernels, so with no other body
        // to match bit for bit: 8 elems of 4 sub-blocks a lane, NR0 = 4, NSG = 2.
        // On the M1 Max 1.5x faster than the split8 body at [129280, 5120].
        inline void ggml_matvec_q5_k_single_impl(
            device const uchar* w_base,
            device const uchar* x_base,
            device uchar* y_base,
            uint32_t rows,
            uint32_t cols,
            uint32_t row_bytes_u32,
            uint32_t flags,
            device const GGMLGridTables* grids,
            uint tgpig_x,
            ushort tiisg,
            ushort sgitg)
        {
            (void)grids;
            constexpr uint NR0 = 4u;
            constexpr uint NSG = 2u;
            const uint N = rows;
            const uint first_row = (tgpig_x * NSG + uint(sgitg)) * NR0;
            if (first_row >= N) return;

            constexpr uint16_t kmask1 = 0x3F3Fu;
            constexpr uint16_t kmask2 = 0x0F0Fu;
            constexpr uint16_t kmask3 = 0xC0C0u;

            const uint nb = cols / 256u;
            const uint64_t row_bytes = uint64_t(row_bytes_u32);
            const bool input_bf16 = (flags & GGML_FLAG_INPUT_BF16) != 0u;

            device const uchar* row_ptr[NR0];
            for (uint r = 0; r < NR0; ++r) {
                row_ptr[r] = w_base + uint64_t(min(first_row + r, N - 1u)) * row_bytes;
            }

            const uint tid = uint(tiisg) / 4u;
            const uint ix  = uint(tiisg) % 4u;
            const uint iq  = tid / 4u;
            const uint ir  = tid % 4u;
            const uint l0  = 8u * ir;
            const uint q_offset = 32u * iq + l0;
            const uint y_offset = 64u * iq + l0;

            const uint8_t hm1 = uint8_t(1u << (2u * iq));
            const uint8_t hm2 = uint8_t(hm1 << 1);
            const uint8_t hm3 = uint8_t(hm1 << 4);
            const uint8_t hm4 = uint8_t(hm2 << 4);

            float yl[16], yh[16];
            float sumf[NR0] = { 0.0f, 0.0f, 0.0f, 0.0f };

            for (uint ib = ix; ib < nb; ib += 4u) {
                const uint64_t x0 = uint64_t(ib) * 256u + uint64_t(y_offset);
                ggml_load_x<8>(x_base, x0 +   0u, input_bf16, yl + 0);
                ggml_load_x<8>(x_base, x0 +  32u, input_bf16, yl + 8);
                ggml_load_x<8>(x_base, x0 + 128u, input_bf16, yh + 0);
                ggml_load_x<8>(x_base, x0 + 160u, input_bf16, yh + 8);

                float4 sumy = float4(0.0f);
                for (short i = 0; i < 8; ++i) {
                    sumy[0] += yl[i + 0];
                    sumy[1] += yl[i + 8];
                    sumy[2] += yh[i + 0];
                    sumy[3] += yh[i + 8];
                }

                const uint64_t boff = uint64_t(ib) * 176u;
                for (uint r = 0; r < NR0; ++r) {
                    device const uchar* blk = row_ptr[r] + boff;
                    const float d    = ggml_ldhalf(blk + 0u);
                    const float dmin = ggml_ldhalf(blk + 2u);
                    device const uint16_t* a = (device const uint16_t*)(blk + 4u) + iq;
                    device const uchar* qh   = blk + 16u + l0;
                    device const uchar* q1   = blk + 48u + q_offset;
                    device const uchar* q2   = q1 + 64u;

                    const uint16_t sc0w = a[0] & kmask1;
                    const uint16_t sc1w = a[2] & kmask1;
                    const uint16_t sc2w = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
                    const uint16_t sc3w = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);

                    float4 acc1 = float4(0.0f);
                    float4 acc2 = float4(0.0f);
                    for (short l = 0; l < 8; ++l) {
                        const uint8_t h = qh[l];
                        const uint8_t b1 = q1[l];
                        const uint8_t b2 = q2[l];
                        acc1[0] += yl[l + 0] * float(b1 & 0x0Fu);
                        acc1[1] += yl[l + 8] * float(b1 & 0xF0u);
                        acc1[2] += yh[l + 0] * float(b2 & 0x0Fu);
                        acc1[3] += yh[l + 8] * float(b2 & 0xF0u);
                        acc2[0] += (h & hm1) ? yl[l + 0] : 0.0f;
                        acc2[1] += (h & hm2) ? yl[l + 8] : 0.0f;
                        acc2[2] += (h & hm3) ? yh[l + 0] : 0.0f;
                        acc2[3] += (h & hm4) ? yh[l + 8] : 0.0f;
                    }

                    sumf[r] += d * (
                        float(sc0w & 0xFFu) * (acc1[0] + 16.0f * acc2[0]) +
                        float(sc0w >> 8)    * (acc1[1] * (1.0f / 16.0f) + 16.0f * acc2[1]) +
                        float(sc2w & 0xFFu) * (acc1[2] + 16.0f * acc2[2]) +
                        float(sc2w >> 8)    * (acc1[3] * (1.0f / 16.0f) + 16.0f * acc2[3])
                    ) - dmin * (
                        sumy[0] * float(sc1w & 0xFFu) +
                        sumy[1] * float(sc1w >> 8) +
                        sumy[2] * float(sc3w & 0xFFu) +
                        sumy[3] * float(sc3w >> 8)
                    );
                }
            }

            for (uint r = 0; r < NR0; ++r) {
                const float tot = simd_sum(sumf[r]);
                if (tiisg == 0 && first_row + r < N) {
                    ggml_store_y(y_base, uint64_t(first_row + r), tot, flags);
                }
            }
        }
        GGML_MATVEC_ENTRY_PAIR(q5_k_single)

        // ---- 7. IQ4_NL (32 elems, 18 B) ----
        inline void ggml_matvec_iq4_nl_impl(
            device const uchar* w_base,
            device const uchar* x_base,
            device uchar* y_base,
            uint32_t rows,
            uint32_t cols,
            uint32_t row_bytes_u32,
            uint32_t flags,
            device const GGMLGridTables* grids,
            uint tgpig_x,
            ushort tiisg,
            ushort sgitg)
        {
            (void)grids;
            constexpr uint NR0 = 4u;
            constexpr uint NSG = 2u;
            const uint N = rows;
            const uint first_row = (tgpig_x * NSG + uint(sgitg)) * NR0;
            if (first_row >= N) return;

            const uint nb = cols / 32u;
            const uint64_t row_bytes = uint64_t(row_bytes_u32);
            const bool input_bf16 = (flags & GGML_FLAG_INPUT_BF16) != 0u;

            device const uchar* row_ptr[NR0];
            for (uint r = 0; r < NR0; ++r) {
                row_ptr[r] = w_base + uint64_t(min(first_row + r, N - 1u)) * row_bytes;
            }

            const uint ix = uint(tiisg) / 2u; // 0..15 blocks
            const uint it = uint(tiisg) % 2u; // 0..1 -> 8 low + 8 high nibbles

            float yl[16];
            float sumf[NR0] = { 0.0f, 0.0f, 0.0f, 0.0f };

            for (uint ib = ix; ib < nb; ib += 16u) {
                const uint64_t x0 = uint64_t(ib) * 32u + uint64_t(it) * 8u;
                ggml_load_x<8>(x_base, x0 +  0u, input_bf16, yl + 0);
                ggml_load_x<8>(x_base, x0 + 16u, input_bf16, yl + 8);

                const uint64_t boff = uint64_t(ib) * 18u;
                for (uint r = 0; r < NR0; ++r) {
                    device const uchar* blk = row_ptr[r] + boff;
                    const float d = ggml_ldhalf(blk);
                    device const uchar* qs = blk + 2u + 8u * it;
                    float acc = 0.0f;
                    for (short i = 0; i < 8; ++i) {
                        const uint8_t q = qs[i];
                        acc += yl[i + 0] * kvalues_iq4nl_f[q & 0x0Fu]
                             + yl[i + 8] * kvalues_iq4nl_f[q >> 4];
                    }
                    sumf[r] += d * acc;
                }
            }

            for (uint r = 0; r < NR0; ++r) {
                const float tot = simd_sum(sumf[r]);
                if (tiisg == 0 && first_row + r < N) {
                    ggml_store_y(y_base, uint64_t(first_row + r), tot, flags);
                }
            }
        }
        GGML_MATVEC_ENTRY_PAIR(iq4_nl)

        // ---- 9. IQ1_S (256 elems, 50 B) ----
        inline void ggml_matvec_iq1_s_impl(
            device const uchar* w_base,
            device const uchar* x_base,
            device uchar* y_base,
            uint32_t rows,
            uint32_t cols,
            uint32_t row_bytes_u32,
            uint32_t flags,
            device const GGMLGridTables* grids,
            uint tgpig_x,
            ushort tiisg,
            ushort sgitg)
        {
            constexpr uint NR0 = 4u;
            constexpr uint NSG = 2u;
            const uint N = rows;
            const uint first_row = (tgpig_x * NSG + uint(sgitg)) * NR0;
            if (first_row >= N) return;

            const uint nb32 = (cols / 256u) * 8u;
            const uint64_t row_bytes = uint64_t(row_bytes_u32);
            const bool input_bf16 = (flags & GGML_FLAG_INPUT_BF16) != 0u;

            device const uchar* row_ptr[NR0];
            for (uint r = 0; r < NR0; ++r) {
                row_ptr[r] = w_base + uint64_t(min(first_row + r, N - 1u)) * row_bytes;
            }

            float yl[32];
            float sumf[NR0] = { 0.0f, 0.0f, 0.0f, 0.0f };

            for (uint ib32 = uint(tiisg); ib32 < nb32; ib32 += 32u) {
                ggml_load_x<32>(x_base, uint64_t(ib32) * 32u, input_bf16, yl);
                float sumy = 0.0f;
                for (short i = 0; i < 32; ++i) {
                    sumy += yl[i];
                }

                const uint ibl = ib32 / 8u;
                const uint ib  = ib32 % 8u;
                const uint64_t boff = uint64_t(ibl) * 50u;

                for (uint r = 0; r < NR0; ++r) {
                    device const uchar* blk = row_ptr[r] + boff;
                    const float d = ggml_ldhalf(blk + 0u);
                    device const uchar* qs = blk + 2u + 4u * ib;
                    const uint16_t qh = ggml_ld16(blk + 34u + 2u * ib);

                    const uint32_t g1 = grids->iq1s_grid_gpu[uint(qs[0]) | ((uint(qh) << 8) & 0x700u)];
                    const uint32_t g2 = grids->iq1s_grid_gpu[uint(qs[1]) | ((uint(qh) << 5) & 0x700u)];
                    const uint32_t g3 = grids->iq1s_grid_gpu[uint(qs[2]) | ((uint(qh) << 2) & 0x700u)];
                    const uint32_t g4 = grids->iq1s_grid_gpu[uint(qs[3]) | ((uint(qh) >> 1) & 0x700u)];

                    float sum = 0.0f;
                    for (short j = 0; j < 4; ++j) {
                        const uint b1 = (g1 >> (8 * j)) & 0xFFu;
                        const uint b2 = (g2 >> (8 * j)) & 0xFFu;
                        const uint b3 = (g3 >> (8 * j)) & 0xFFu;
                        const uint b4 = (g4 >> (8 * j)) & 0xFFu;
                        sum += yl[j +  0] * float(b1 & 0x0Fu) + yl[j +  4] * float(b1 >> 4)
                             + yl[j +  8] * float(b2 & 0x0Fu) + yl[j + 12] * float(b2 >> 4)
                             + yl[j + 16] * float(b3 & 0x0Fu) + yl[j + 20] * float(b3 >> 4)
                             + yl[j + 24] * float(b4 & 0x0Fu) + yl[j + 28] * float(b4 >> 4);
                    }
                    const float shift_term = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
                    sumf[r] += d * (sum + sumy * shift_term) * float(2 * int((qh >> 12) & 7u) + 1);
                }
            }

            for (uint r = 0; r < NR0; ++r) {
                const float tot = simd_sum(sumf[r]);
                if (tiisg == 0 && first_row + r < N) {
                    ggml_store_y(y_base, uint64_t(first_row + r), tot, flags);
                }
            }
        }
        GGML_MATVEC_ENTRY_PAIR(iq1_s)

        #undef GGML_MATVEC_ENTRY_PAIR

        // =====================================================================
        // PART 3b: The 11 Formats of the Hot Path
        // =====================================================================
        // Two bodies and a decoder a format. A SIMD group takes 4 weight rows and up to 5 input rows, and every entry
        // point (matvec, indexed, multi-row, deduplicated) runs the same body, so a row gets the same bits from each.
        //
        // What decides the time on Apple7 (docs/experiments/2026-12-28-ggml-weight-kernel-throughput.md):
        // - An int-to-float conversion and a shift take four times an add. A small integer becomes a half by putting its
        //   bits into the mantissa of a power of two and subtracting that power, which is exact.
        // - Sums are named scalars or vectors: an array of 16 or more lives in thread memory and halves the speed.
        // - Grids are read from threadgroup memory as halves; from device memory they fall out of the 8 KB L1 cache.
        // - Tiles are short (4 to 16 steps a lane), so offsets are computed once and four rows are stored at once.

        struct GGMLRowSums { float4 m0, m1, m2, m3, m4; };                       // one input row each, over 4 weight rows
        struct GGMLInputSums { float m0, m1, m2, m3, m4; };                      // one weight row, over the input rows

        template <bool INPUT_BF16> struct GGMLInput {
            typedef float Elem;
            static inline float4 x4(device const float* p, uint at) { return float4(*(device const packed_float4*)(p + at)); }
        };
        template <> struct GGMLInput<true> {
            typedef ushort Elem;
            static inline float4 x4(device const ushort* p, uint at) {
                return float4(as_type<bfloat4>(ushort4(*(device const packed_ushort4*)(p + at))));
            }
        };
        template <typename T> struct GGMLInputRows {
            device const T* m0; device const T* m1; device const T* m2; device const T* m3; device const T* m4;
        };
        template <uint M, typename T, typename RowMap>
        inline GGMLInputRows<T> ggml_input_rows(device const uchar* x_base, RowMap map) {
            device const T* x = (device const T*)x_base;
            GGMLInputRows<T> in;
            in.m0 = x + map.in_row_elems(0u);
            in.m1 = M > 1u ? x + map.in_row_elems(M > 1u ? 1u : 0u) : x;
            in.m2 = M > 2u ? x + map.in_row_elems(M > 2u ? 2u : 0u) : x;
            in.m3 = M > 3u ? x + map.in_row_elems(M > 3u ? 3u : 0u) : x;
            in.m4 = M > 4u ? x + map.in_row_elems(M > 4u ? 4u : 0u) : x;
            return in;
        }

        // Rows at..<at + 4 of an output row; `last` is the index of the last of them that exists.
        inline void ggml_store_rows4(device uchar* y, uint64_t at, float4 t, uint last, uint32_t flags) {
            if (last >= 3u && (flags & (GGML_FLAG_OUTPUT_BF16 | GGML_FLAG_ACCUMULATE)) == 0u) {
                *(device packed_float4*)((device float*)y + at) = t;
                return;
            }
            #pragma unroll
            for (uint r = 0; r < 4u; ++r) {
                if (r <= last) ggml_store_y(y, at + r, t[r], flags);
            }
        }

        // A decoder F says how one SIMD lane reads a block:
        //   first, step   its first block and the blocks a SIMD group takes at once
        //   col, at(p)    its first column in a block, and from there that of its p-th four weights
        //   load(w, b)    what it needs of the block at byte b of a row
        //   w4(row, p)    the p-th four weights
        struct GGMLScaledWeights {};   // w4 is complete
        struct GGMLGridWeights {};     // w4 is a grid entry with its signs; Row::d scales the lane's 16

        // One lane's part of the sums over blocks from..<to of a SIMD group.
        template <uint M, typename X, typename F>
        inline GGMLRowSums ggml_row_sums(
            thread const F& f, device const uchar* w, uint3 o, thread const GGMLInputRows<typename X::Elem>& in, uint from, uint to)
        {
            GGMLRowSums s = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            const uint start = from + f.first;
            uint b = start * F::block_bytes, x0 = start * F::block_cols + f.col;
            for (uint ib = start; ib < to; ib += F::step, b += F::step * F::block_bytes, x0 += F::step * F::block_cols) {
                const typename F::Row r0 = f.load(w, b), r1 = f.load(w, b + o.x), r2 = f.load(w, b + o.y), r3 = f.load(w, b + o.z);
                #pragma unroll
                for (uint p = 0; p < F::parts; ++p) {
                    const uint at = x0 + F::at(p);
                    const float4 y0 = X::x4(in.m0, at);
                    const float4 y1 = M > 1u ? X::x4(in.m1, at) : float4(0.0f);
                    const float4 y2 = M > 2u ? X::x4(in.m2, at) : float4(0.0f);
                    const float4 y3 = M > 3u ? X::x4(in.m3, at) : float4(0.0f);
                    const float4 y4 = M > 4u ? X::x4(in.m4, at) : float4(0.0f);
                    const float4 w0 = f.w4(r0, p), w1 = f.w4(r1, p), w2 = f.w4(r2, p), w3 = f.w4(r3, p);
                    #pragma unroll
                    for (uint c = 0; c < 4u; ++c) {
                        const float4 v = float4(w0[c], w1[c], w2[c], w3[c]);
                        s.m0 = fma(float4(y0[c]), v, s.m0);
                        if (M > 1u) s.m1 = fma(float4(y1[c]), v, s.m1);
                        if (M > 2u) s.m2 = fma(float4(y2[c]), v, s.m2);
                        if (M > 3u) s.m3 = fma(float4(y3[c]), v, s.m3);
                        if (M > 4u) s.m4 = fma(float4(y4[c]), v, s.m4);
                    }
                }
            }
            return s;
        }
        inline float4 ggml_input_row(thread const GGMLRowSums& s, uint m) {
            return m == 0u ? s.m0 : m == 1u ? s.m1 : m == 2u ? s.m2 : m == 3u ? s.m3 : s.m4;
        }

        template <typename F, uint M, bool INPUT_BF16, typename RowMap>
        inline void ggml_matvec_body(
            thread const F& f, device const uchar* w, uint3 o, device const uchar* x_base, device uchar* y_base,
            uint cols, uint first_row, uint last, uint32_t flags, ushort tiisg, RowMap map, GGMLScaledWeights)
        {
            typedef GGMLInput<INPUT_BF16> X;
            const GGMLInputRows<typename X::Elem> in = ggml_input_rows<M, typename X::Elem>(x_base, map);
            const GGMLRowSums s = ggml_row_sums<M, X>(f, w, o, in, 0u, cols / F::block_cols);
            #pragma unroll
            for (uint m = 0; m < M; ++m) {
                const float4 t = simd_sum(ggml_input_row(s, m));
                if (tiisg == 0) ggml_store_rows4(y_base, map.out_row_elems(m) + uint64_t(first_row), t, last, flags);
            }
        }

        template <uint M, typename F, typename X>
        inline void ggml_grid_row(
            thread const F& f, device const uchar* w, uint b, thread const GGMLInputRows<typename X::Elem>& in, uint x0,
            float4 y0, float4 y1, float4 y2, float4 y3, thread GGMLInputSums& s)
        {
            const typename F::Row row = f.load(w, b);
            const half4 w0 = f.w4(row, 0u), w1 = f.w4(row, 1u), w2 = f.w4(row, 2u), w3 = f.w4(row, 3u);
            #pragma unroll
            for (uint m = 0; m < M; ++m) {
                if (M > 1u) {
                    device const typename X::Elem* x = m == 0u ? in.m0 : m == 1u ? in.m1 : m == 2u ? in.m2 : m == 3u ? in.m3 : in.m4;
                    y0 = X::x4(x, x0); y1 = X::x4(x, x0 + 4u); y2 = X::x4(x, x0 + 8u); y3 = X::x4(x, x0 + 12u);
                }
                float4 a = y0 * float4(w0);
                a = fma(y1, float4(w1), a);
                a = fma(y2, float4(w2), a);
                a = fma(y3, float4(w3), a);
                const float t = (a.x + a.y) + (a.z + a.w);
                if (m == 0u) s.m0 = fma(t, row.d, s.m0);
                if (m == 1u) s.m1 = fma(t, row.d, s.m1);
                if (m == 2u) s.m2 = fma(t, row.d, s.m2);
                if (m == 3u) s.m3 = fma(t, row.d, s.m3);
                if (m == 4u) s.m4 = fma(t, row.d, s.m4);
            }
        }

        // One weight row after the other: four at once hold too many registers here.
        template <typename F, uint M, bool INPUT_BF16, typename RowMap>
        inline void ggml_matvec_body(
            thread const F& f, device const uchar* w, uint3 o, device const uchar* x_base, device uchar* y_base,
            uint cols, uint first_row, uint last, uint32_t flags, ushort tiisg, RowMap map, GGMLGridWeights)
        {
            typedef GGMLInput<INPUT_BF16> X;
            const GGMLInputRows<typename X::Elem> in = ggml_input_rows<M, typename X::Elem>(x_base, map);
            const uint nb = cols / F::block_cols;
            GGMLInputSums s0 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }, s1 = s0, s2 = s0, s3 = s0;
            uint b = f.first * F::block_bytes, x0 = f.first * F::block_cols + f.col;
            for (uint ib = f.first; ib < nb; ib += F::step, b += F::step * F::block_bytes, x0 += F::step * F::block_cols) {
                float4 y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
                if (M == 1u) {
                    y0 = X::x4(in.m0, x0); y1 = X::x4(in.m0, x0 + 4u); y2 = X::x4(in.m0, x0 + 8u); y3 = X::x4(in.m0, x0 + 12u);
                }
                ggml_grid_row<M, F, X>(f, w, b, in, x0, y0, y1, y2, y3, s0);
                ggml_grid_row<M, F, X>(f, w, b + o.x, in, x0, y0, y1, y2, y3, s1);
                ggml_grid_row<M, F, X>(f, w, b + o.y, in, x0, y0, y1, y2, y3, s2);
                ggml_grid_row<M, F, X>(f, w, b + o.z, in, x0, y0, y1, y2, y3, s3);
            }
            #pragma unroll
            for (uint m = 0; m < M; ++m) {
                const float4 t = simd_sum(m == 0u ? float4(s0.m0, s1.m0, s2.m0, s3.m0) : m == 1u ? float4(s0.m1, s1.m1, s2.m1, s3.m1)
                    : m == 2u ? float4(s0.m2, s1.m2, s2.m2, s3.m2) : m == 3u ? float4(s0.m3, s1.m3, s2.m3, s3.m3)
                    : float4(s0.m4, s1.m4, s2.m4, s3.m4)) * F::grid_unit;
                if (tiisg == 0) ggml_store_rows4(y_base, map.out_row_elems(m) + uint64_t(first_row), t, last, flags);
            }
        }

        // SIMD group `tile` of the matrix: rows 4 tile ..< 4 tile + 4, those past the end read as the last row and not stored.
        template <uint M, bool INPUT_BF16, typename F, typename RowMap>
        inline void ggml_matvec_tile(
            thread const F& f, device const uchar* w_base, device const uchar* x_base, device uchar* y_base,
            uint rows, uint cols, uint row_bytes, uint32_t flags, uint tile, ushort tiisg, RowMap map)
        {
            const uint first_row = tile * 4u;
            if (first_row >= rows) return;
            const uint last = rows - 1u - first_row;
            const uint3 o = min(uint3(1u, 2u, 3u), uint3(last)) * row_bytes;
            ggml_matvec_body<F, M, INPUT_BF16>(
                f, w_base + uint64_t(first_row) * uint64_t(row_bytes), o, x_base, y_base, cols, first_row, last, flags, tiisg, map,
                typename F::Weights());
        }

        // q < 1024 as a half: the bits of 1024 + q, less 1024.
        inline half2 ggml_h2(ushort2 q) { return as_type<half2>(q | ushort2(0x6400u)) - 1024.0h; }
        inline half4 ggml_h4(ushort4 q) { return as_type<half4>(q | ushort4(0x6400u)) - 1024.0h; }
        inline ushort2 ggml_b2(device const uchar* p) { return ushort2(uchar2(*(device const packed_uchar2*)p)); }
        inline ushort4 ggml_b4(device const uchar* p) { return ushort4(uchar4(*(device const packed_uchar4*)p)); }

        #define GGML_LANE_SCALED(BLOCK_COLS, BLOCK_BYTES, STEP, PARTS)                      \
            typedef GGMLScaledWeights Weights;                                              \
            static constant constexpr uint block_cols = BLOCK_COLS, block_bytes = BLOCK_BYTES, step = STEP, parts = PARTS;

        // ---- 1. Q8_0 (32 elems, 34 B): 8 lanes a block ----
        struct GGMLLaneQ8_0 {
            GGML_LANE_SCALED(32u, 34u, 4u, 1u)
            struct Row { float d; ushort4 q; };
            uint first, col;
            explicit GGMLLaneQ8_0(uint lane) { first = lane >> 3; col = 4u * (lane & 7u); }
            static inline uint at(uint) { return 0u; }
            inline Row load(device const uchar* w, uint b) const {
                return Row{ float(*(device const half*)(w + b)), ggml_b4(w + (b + (2u + col))) };
            }
            // q ^ 0x80 is q + 128 for a signed byte.
            inline float4 w4(thread const Row& r, uint) const { return float4(as_type<half4>(r.q ^ ushort4(0x6480u)) - 1152.0h) * r.d; }
        };

        // Scales and negated minimums of sub-blocks 2 ig and 2 ig + 1 of Q4_K and Q5_K: 6 bits each, the upper 2 of
        // sub-blocks 4 to 7 in the top bits of the first 8 bytes.
        struct GGMLScalesK4 {
            uint at; ushort2 m_low, m_scale, m_min; half f_low;
            inline void init(uint ig) {
                const bool hi = ig >= 2u;
                at = 4u + 2u * (ig & 1u);
                m_low = hi ? ushort2(0xC0u) : ushort2(0x3Fu); f_low = hi ? 0.25h : 1.0h;
                m_scale = hi ? ushort2(0x0Fu) : ushort2(0u); m_min = hi ? ushort2(0xF0u) : ushort2(0u);
            }
            inline void load(device const uchar* w, uint b, thread float2& scale, thread float2& minus) const {
                const ushort2 a = ggml_b2(w + (b + at)), c = ggml_b2(w + (b + (at + 4u))), h = ggml_b2(w + (b + (at + 8u)));
                const half2 d = half2(*(device const packed_half2*)(w + b));
                scale = float(d.x) * float2(fma(ggml_h2(a & m_low), half2(f_low), ggml_h2(h & m_scale)));
                minus = -(float(d.y) * float2(fma(ggml_h2(c & m_low), half2(f_low), ggml_h2(h & m_min) * 0.0625h)));
            }
        };

        // ---- 2. Q4_K (256 elems, 144 B): 32 lanes a block, 4 bytes a lane ----
        // T = 1024 + byte, H = 1024 + byte without its low nibble.
        struct GGMLLaneQ4K {
            GGML_LANE_SCALED(256u, 144u, 1u, 2u)
            struct Row { float2 scale, minus; ushort4 q; };
            uint first, col, q; GGMLScalesK4 scales;
            explicit GGMLLaneQ4K(uint lane) {
                const uint ig = lane >> 3, ir = lane & 7u;
                first = 0u; col = 64u * ig + 4u * ir; q = 16u + 32u * ig + 4u * ir; scales.init(ig);
            }
            static inline uint at(uint p) { return 32u * p; }
            inline Row load(device const uchar* w, uint b) const {
                Row r; scales.load(w, b, r.scale, r.minus);
                r.scale.y *= 0.0625f;
                r.q = ggml_b4(w + (b + q)) | ushort4(0x6400u);
                return r;
            }
            inline float4 w4(thread const Row& r, uint p) const {
                const half4 T = as_type<half4>(r.q), H = as_type<half4>(r.q & ushort4(0xFFF0u));
                return p == 0u ? fma(float4(T - H), float4(r.scale.x), float4(r.minus.x))
                               : fma(float4(H - 1024.0h), float4(r.scale.y), float4(r.minus.y));
            }
        };

        // ---- 3. Q5_K (256 elems, 176 B): 32 lanes a block, 4 bytes a lane ----
        // T = 64 + byte / 16, H = 64 + high nibble; the fifth bits are in their own 32 bytes.
        struct GGMLLaneQ5K {
            GGML_LANE_SCALED(256u, 176u, 1u, 2u)
            struct Row { float2 scale, minus; ushort4 q, h; };
            uint first, col, q, h; ushort4 bit_low, bit_high; GGMLScalesK4 scales;
            explicit GGMLLaneQ5K(uint lane) {
                const uint ig = lane >> 3, ir = lane & 7u;
                first = 0u; col = 64u * ig + 4u * ir; q = 48u + 32u * ig + 4u * ir; h = 16u + 4u * ir;
                bit_low = ushort4(ushort(1u << (2u * ig))); bit_high = ushort4(ushort(2u << (2u * ig)));
                scales.init(ig);
            }
            static inline uint at(uint p) { return 32u * p; }
            inline Row load(device const uchar* w, uint b) const {
                Row r; scales.load(w, b, r.scale, r.minus);
                r.q = ggml_b4(w + (b + q)) | ushort4(0x5400u);
                r.h = ggml_b4(w + (b + h));
                return r;
            }
            inline float4 w4(thread const Row& r, uint p) const {
                const half4 T = as_type<half4>(r.q), H = as_type<half4>(r.q & ushort4(0xFFF0u));
                if (p == 0u) {
                    const half4 v = fma(T - H, half4(16.0h), select(half4(0.0h), half4(16.0h), (r.h & bit_low) != ushort4(0u)));
                    return fma(float4(v), float4(r.scale.x), float4(r.minus.x));
                }
                const half4 v = H + select(half4(-64.0h), half4(-48.0h), (r.h & bit_high) != ushort4(0u));
                return fma(float4(v), float4(r.scale.y), float4(r.minus.y));
            }
        };

        // ---- 4. Q6_K (256 elems, 210 B): 32 lanes a block, 4 bytes a lane ----
        // T and H as in Q5_K. The two high bits stay at their place s in their byte: under the exponent of 2^(14 - s) they
        // count 16 each.
        struct GGMLLaneQ6K {
            GGML_LANE_SCALED(256u, 210u, 1u, 2u)
            struct Row { float2 scale; ushort4 q, h; };
            uint first, col, q, h, s; ushort4 m_low, m_high, e_low, e_high; half4 b_low, b_high;
            explicit GGMLLaneQ6K(uint lane) {
                const uint ip = lane >> 4, side = (lane >> 3) & 1u, l0 = 4u * (lane & 7u);
                first = 0u; col = 128u * ip + 32u * side + l0;
                q = 64u * ip + 32u * side + l0; h = 128u + 32u * ip + l0; s = 192u + 8u * ip + (l0 >> 4) + 2u * side;
                const uint s_low = 2u * side, s_high = 4u + 2u * side;
                m_low = ushort4(ushort(3u << s_low)); m_high = ushort4(ushort(3u << s_high));
                e_low = ushort4(ushort((29u - s_low) << 10)); e_high = ushort4(ushort((29u - s_high) << 10));
                b_low = as_type<half4>(e_low) + 32.0h; b_high = as_type<half4>(e_high) + 96.0h;
            }
            static inline uint at(uint p) { return 64u * p; }
            inline Row load(device const uchar* w, uint b) const {
                Row r;
                const ushort2 sc = ushort2(w[b + s], w[b + (s + 4u)]);
                r.scale = float(*(device const half*)(w + (b + 208u))) * float2(as_type<half2>(sc ^ ushort2(0x6480u)) - 1152.0h);
                r.q = ggml_b4(w + (b + q)) | ushort4(0x5400u);
                r.h = ggml_b4(w + (b + h));
                return r;
            }
            inline float4 w4(thread const Row& r, uint p) const {
                const half4 T = as_type<half4>(r.q), H = as_type<half4>(r.q & ushort4(0xFFF0u));
                return p == 0u
                    ? float4(fma(T - H, half4(16.0h), as_type<half4>((r.h & m_low) | e_low) - b_low)) * r.scale.x
                    : float4(H + (as_type<half4>((r.h & m_high) | e_high) - b_high)) * r.scale.y;
            }
        };

        // ---- Tables of the grid formats and of IQ4_XS ----
        // The deduplicated kernels read them where they are resident; all others copy their format's table into
        // threadgroup memory first, already as halves. Both give the same values.
        struct GGMLDeviceTable {
            device const uint32_t* grid; device const uint8_t* signs;
            inline half4 at(uint i) const { return ggml_h4(ushort4(as_type<uchar4>(grid[i]))); }
            inline ushort4 bytes(uint i) const { return ushort4(as_type<uchar4>(grid[i])); }
            inline half2 pair(uint i) const { return half2(kvalues_iq4nl_f[i & 15u], kvalues_iq4nl_f[i >> 4]); }
            inline ushort sign(uint i) const { return signs[i]; }
        };
        struct GGMLGroupTable {
            threadgroup const half4* grid; threadgroup const uchar* signs;
            inline half4 at(uint i) const { return grid[i]; }
            inline ushort4 bytes(uint i) const { return ushort4(((threadgroup const uchar4*)grid)[i]); }
            inline half2 pair(uint i) const { return ((threadgroup const half2*)grid)[i]; }
            inline ushort sign(uint i) const { return signs[i]; }
        };
        enum GGMLTableKind { GGML_TABLE_HALVES, GGML_TABLE_BYTES, GGML_TABLE_PAIRS };

        inline half4 ggml_signed(half4 g, ushort bits, ushort4 mask) { return select(g, -g, (ushort4(bits) & mask) != ushort4(0u)); }

        // ---- 5. IQ4_XS (256 elems, 136 B): 32 lanes a block, 4 bytes a lane ----
        // pair(byte): the values of its low and its high nibble.
        template <typename Table> struct GGMLLaneIQ4XS {
            GGML_LANE_SCALED(256u, 136u, 1u, 2u)
            static constant constexpr GGMLTableKind table_kind = GGML_TABLE_PAIRS;
            static constant constexpr uint table_entries = 256u, sign_entries = 0u;
            static inline device const uint32_t* grid(device const GGMLGridTables*) { return nullptr; }
            struct Row { float d; half4 low, high; };
            uint first, col, q, ib; Table t;
            GGMLLaneIQ4XS(uint lane, Table table) {
                ib = lane >> 2; first = 0u; col = 32u * ib + 4u * (lane & 3u); q = 8u + 16u * ib + 4u * (lane & 3u); t = table;
            }
            static inline uint at(uint p) { return 16u * p; }
            inline Row load(device const uchar* w, uint b) const {
                Row r;
                const uint high = *(device const ushort*)(w + (b + 2u)), low = w[b + (4u + (ib >> 1))];
                const uint s = ((low >> (4u * (ib & 1u))) & 15u) | (((high >> (2u * ib)) & 3u) << 4);
                r.d = float(*(device const half*)(w + b)) * float(as_type<half>(ushort(s | 0x6400u)) - 1056.0h);
                const ushort4 a = ggml_b4(w + (b + q));
                const half2 x0 = t.pair(a.x), x1 = t.pair(a.y), x2 = t.pair(a.z), x3 = t.pair(a.w);
                r.low = half4(x0.x, x1.x, x2.x, x3.x);
                r.high = half4(x0.y, x1.y, x2.y, x3.y);
                return r;
            }
            inline float4 w4(thread const Row& r, uint p) const { return float4(p == 0u ? r.low : r.high) * r.d; }
        };

        // The other six: half a sub-block, 16 weights, a lane; two blocks a SIMD group.
        // UNIT: what one step of the format's integer grid is worth.
        #define GGML_LANE_GRID(NAME, BLOCK_BYTES, UNIT, KIND, ENTRIES, SIGNS, TABLE)        \
            typedef GGMLGridWeights Weights;                                                \
            static constant constexpr uint block_cols = 256u, block_bytes = BLOCK_BYTES, step = 2u; \
            static constant constexpr float grid_unit = UNIT;                               \
            static constant constexpr GGMLTableKind table_kind = KIND;                      \
            static constant constexpr uint table_entries = ENTRIES, sign_entries = SIGNS;   \
            static inline device const uint32_t* grid(device const GGMLGridTables* g) { return (device const uint32_t*)g->TABLE; } \
            uint first, col; Table t;                                                       \
            NAME(uint lane, Table table) { first = lane >> 4; col = 16u * (lane & 15u); t = table; init((lane >> 1) & 7u, lane & 1u); }

        // 0.5 + s for a low or high nibble s in place: 1024 + s less 1023.5, or 64 + s less 63.5.
        inline half ggml_scale_low(uint byte) { return as_type<half>(ushort((byte & 0x0Fu) | 0x6400u)) - 1023.5h; }
        inline half ggml_scale_high(uint byte) { return as_type<half>(ushort((byte & 0xF0u) | 0x5400u)) - 63.5h; }

        // Signs p-th four of 16 in the order of the bits.
        inline half4 ggml_signed16(half4 g, ushort bits, uint p) {
            return ggml_signed(g, bits, ushort4(ushort(1u << (4u * p)), ushort(2u << (4u * p)), ushort(4u << (4u * p)), ushort(8u << (4u * p))));
        }
        // Signs of four of the eight weights a 7-bit code stands for.
        template <typename Table> inline half4 ggml_signed7(half4 g, Table t, uint code, uint odd) {
            return ggml_signed(g, t.sign(code), odd != 0u ? ushort4(16u, 32u, 64u, 128u) : ushort4(1u, 2u, 4u, 8u));
        }

        // ---- 6. IQ1_M (56 B) ----
        // A byte of the grid holds two weights plus 1; T = 64 + byte / 16, H = 64 + high nibble.
        template <typename Table> struct GGMLLaneIQ1M {
            GGML_LANE_GRID(GGMLLaneIQ1M, 56u, 1.0f, GGML_TABLE_BYTES, 2048u, 0u, iq1s_grid_gpu)
            struct Row { float d; ushort4 a, b; half2 s; };
            uint q, h, s, sh;
            inline void init(uint ib, uint hs) { q = 4u * ib + 2u * hs; h = 32u + 2u * ib + hs; s = 48u + 2u * (ib >> 1); sh = 6u * (ib & 1u) + 3u * hs; }
            inline Row load(device const uchar* w, uint b) const {
                Row r;
                const ushort4 sc = ushort4(*(device const packed_ushort4*)(w + (b + 48u)));
                const ushort bits = (sc.x >> 12) | ((sc.y >> 8) & 0x00F0u) | ((sc.z >> 4) & 0x0F00u) | (sc.w & 0xF000u);
                const uint scale = uint(*(device const ushort*)(w + (b + s))) >> sh;
                r.d = float(as_type<half>(bits)) * float(as_type<half>(ushort((scale & 7u) | 0x6800u)) - 2047.0h);
                const ushort2 ix = ggml_b2(w + (b + q));
                const uint high = w[b + h];
                r.a = t.bytes(ix.x | ((high << 8) & 0x700u)) | ushort4(0x5400u);
                r.b = t.bytes(ix.y | ((high << 4) & 0x700u)) | ushort4(0x5400u);
                r.s = select(half2(-0.875h), half2(-1.125h), (ushort2(ushort(high)) & ushort2(0x08u, 0x80u)) != ushort2(0u));
                return r;
            }
            inline half4 w4(thread const Row& r, uint p) const {
                const ushort4 u = p < 2u ? r.a : r.b;
                const half shift = p < 2u ? r.s.x : r.s.y;
                const half4 T = as_type<half4>(u), H = as_type<half4>(u & ushort4(0xFFF0u));
                return (p & 1u) == 0u ? fma(T - H, half4(16.0h), half4(shift)) : H - (64.0h - shift);
            }
        };

        // ---- 7. IQ2_XXS (66 B) ----
        template <typename Table> struct GGMLLaneIQ2XXS {
            GGML_LANE_GRID(GGMLLaneIQ2XXS, 66u, 0.25f, GGML_TABLE_HALVES, 512u, 128u, iq2xxs_grid)
            struct Row { float d; ushort2 ix, code; };
            uint q, s, sh;
            inline void init(uint ib, uint hs) { q = 2u + 8u * ib + 2u * hs; s = 6u + 8u * ib; sh = 14u * hs; }
            inline Row load(device const uchar* w, uint b) const {
                Row r;
                r.d = float(*(device const half*)(w + b)) * float(ggml_scale_high(w[b + (s + 3u)]));
                r.ix = ggml_b2(w + (b + q));
                const uint code = ggml_ld32_a2(w + (b + s)) >> sh;
                r.code = ushort2(code & 127u, (code >> 7) & 127u);
                return r;
            }
            inline half4 w4(thread const Row& r, uint p) const {
                return ggml_signed7(t.at(2u * uint(r.ix[p >> 1]) + (p & 1u)), t, r.code[p >> 1], p & 1u);
            }
        };

        // ---- 8. IQ2_XS (74 B) ----
        template <typename Table> struct GGMLLaneIQ2XS {
            GGML_LANE_GRID(GGMLLaneIQ2XS, 74u, 0.25f, GGML_TABLE_HALVES, 1024u, 128u, iq2xs_grid)
            struct Row { float d; ushort2 q; };
            uint q, s; bool high;
            inline void init(uint ib, uint hs) { q = 2u + 8u * ib + 4u * hs; s = 66u + ib; high = hs != 0u; }
            inline Row load(device const uchar* w, uint b) const {
                const uint sc = w[b + s];
                return Row{ float(*(device const half*)(w + b)) * float(high ? ggml_scale_high(sc) : ggml_scale_low(sc)),
                            ushort2(*(device const packed_ushort2*)(w + (b + q))) };
            }
            inline half4 w4(thread const Row& r, uint p) const {
                const uint v = r.q[p >> 1];
                return ggml_signed7(t.at(2u * (v & 511u) + (p & 1u)), t, v >> 9, p & 1u);
            }
        };

        // ---- 9. IQ2_S (82 B) ----
        template <typename Table> struct GGMLLaneIQ2S {
            GGML_LANE_GRID(GGMLLaneIQ2S, 82u, 0.25f, GGML_TABLE_HALVES, 2048u, 0u, iq2s_grid)
            struct Row { float d; ushort2 ix; ushort signs; };
            uint q, g, h, s; ushort sh;
            inline void init(uint ib, uint hs) { q = 2u + 4u * ib + 2u * hs; g = 34u + 4u * ib + 2u * hs; h = 66u + ib; s = 74u + ib; sh = 4u * hs; }
            inline Row load(device const uchar* w, uint b) const {
                Row r;
                const uint sc = w[b + s];
                r.d = float(*(device const half*)(w + b)) * float(sh != 0u ? ggml_scale_high(sc) : ggml_scale_low(sc));
                const ushort high = ushort(w[b + h]) >> sh;
                r.ix = ggml_b2(w + (b + q)) | (ushort2(high << 8, high << 6) & ushort2(0x300u));
                r.signs = *(device const ushort*)(w + (b + g));
                return r;
            }
            inline half4 w4(thread const Row& r, uint p) const {
                return ggml_signed16(t.at(2u * uint(r.ix[p >> 1]) + (p & 1u)), r.signs, p);
            }
        };

        // ---- 10. IQ3_XXS (98 B) ----
        template <typename Table> struct GGMLLaneIQ3XXS {
            GGML_LANE_GRID(GGMLLaneIQ3XXS, 98u, 0.5f, GGML_TABLE_HALVES, 256u, 128u, iq3xxs_grid)
            struct Row { float d; ushort4 ix; ushort2 code; };
            uint q, s, sh;
            inline void init(uint ib, uint hs) { q = 2u + 8u * ib + 4u * hs; s = 66u + 4u * ib; sh = 14u * hs; }
            inline Row load(device const uchar* w, uint b) const {
                Row r;
                r.d = float(*(device const half*)(w + b)) * float(ggml_scale_high(w[b + (s + 3u)]));
                r.ix = ggml_b4(w + (b + q));
                const uint code = ggml_ld32_a2(w + (b + s)) >> sh;
                r.code = ushort2(code & 127u, (code >> 7) & 127u);
                return r;
            }
            inline half4 w4(thread const Row& r, uint p) const { return ggml_signed7(t.at(r.ix[p]), t, r.code[p >> 1], p & 1u); }
        };

        // ---- 11. IQ3_S (110 B) ----
        template <typename Table> struct GGMLLaneIQ3S {
            GGML_LANE_GRID(GGMLLaneIQ3S, 110u, 1.0f, GGML_TABLE_HALVES, 512u, 0u, iq3s_grid)
            struct Row { float d; ushort4 ix; ushort signs; };
            uint q, g, h, s; ushort4 m_high; ushort m_scale, e_scale; half b_scale;
            inline void init(uint ib, uint hs) {
                q = 2u + 8u * ib + 4u * hs; g = 74u + 4u * ib + 2u * hs; h = 66u + ib; s = 106u + (ib >> 1);
                m_high = hs != 0u ? ushort4(16u, 32u, 64u, 128u) : ushort4(1u, 2u, 4u, 8u);
                const bool high = (ib & 1u) != 0u;       // 1 + 2 s from 2048 + 2 s or 128 + 2 s
                m_scale = high ? 0xF0u : 0x0Fu; e_scale = high ? 0x5800u : 0x6800u; b_scale = high ? 127.0h : 2047.0h;
            }
            inline Row load(device const uchar* w, uint b) const {
                Row r;
                r.d = float(*(device const half*)(w + b)) * float(as_type<half>(ushort((w[b + s] & m_scale) | e_scale)) - b_scale);
                r.ix = ggml_b4(w + (b + q)) | select(ushort4(0u), ushort4(256u), (ushort4(w[b + h]) & m_high) != ushort4(0u));
                r.signs = *(device const ushort*)(w + (b + g));
                return r;
            }
            inline half4 w4(thread const Row& r, uint p) const { return ggml_signed16(t.at(r.ix[p]), r.signs, p); }
        };

        #undef GGML_LANE_GRID
        #undef GGML_LANE_SCALED

        // Copies the table of F into threadgroup memory; every thread of the group calls it.
        template <typename F>
        inline GGMLGroupTable ggml_group_table(threadgroup uchar* group, device const GGMLGridTables* grids, uint tid, uint threads) {
            threadgroup half4* halves = (threadgroup half4*)group;
            threadgroup uchar* signs = group + (F::table_kind == GGML_TABLE_HALVES ? 8u : 4u) * F::table_entries;
            device const uint32_t* grid = F::grid(grids);
            for (uint i = tid; i < F::table_entries; i += threads) {
                if (F::table_kind == GGML_TABLE_HALVES) halves[i] = ggml_h4(ushort4(as_type<uchar4>(grid[i])));
                else if (F::table_kind == GGML_TABLE_BYTES) ((threadgroup uint32_t*)group)[i] = grid[i];
                else ((threadgroup half2*)group)[i] = half2(kvalues_iq4nl_f[i & 15u], kvalues_iq4nl_f[i >> 4]);
            }
            for (uint i = tid; i < F::sign_entries; i += threads) signs[i] = grids->ksigns_iq2xs[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return GGMLGroupTable{ halves, signs };
        }

        // How a kernel sets up its decoder `f`: from the lane alone (PLAIN), with a table in threadgroup memory (TABLE), or with
        // the resident one.
        #define GGML_LANE(F) const F f(tiisg);
        #define GGML_LANE_GROUP(F)                                                      \
            const F<GGMLGroupTable> f(tiisg, ggml_group_table<F<GGMLGroupTable>>(       \
                group, grids, uint(sgitg) * 32u + uint(tiisg), uint(nsg) * 32u));
        #define GGML_LANE_DEVICE(F)                                                     \
            const F<GGMLDeviceTable> f(tiisg, GGMLDeviceTable{ F<GGMLDeviceTable>::grid(grids), grids->ksigns_iq2xs });
        #define GGML_ARGUMENT_PLAIN
        #define GGML_ARGUMENT_TABLE threadgroup uchar* group [[threadgroup(0)]],

        // M input rows, or one per tgpig.x when M is 1. ROUNDS tiles a SIMD group, so that a table is copied less often.
        #define GGML_MATVEC_DIRECT(name, M, KIND, SETUP, ROUNDS)                        \
            kernel void ggml_matvec_##name(                                             \
                device const uchar* weights [[buffer(0)]],                              \
                device const uchar* input [[buffer(1)]],                                \
                device uchar* output [[buffer(2)]],                                     \
                constant GGMLMatParams& params [[buffer(3)]],                           \
                device const GGMLGridTables* grids [[buffer(4)]],                       \
                GGML_ARGUMENT_##KIND                                                    \
                uint3 tgpig [[threadgroup_position_in_grid]],                           \
                ushort tiisg [[thread_index_in_simdgroup]],                             \
                ushort sgitg [[simdgroup_index_in_threadgroup]],                        \
                ushort nsg [[simdgroups_per_threadgroup]])                              \
            {                                                                           \
                const uint64_t m = uint64_t(tgpig.x);                                   \
                if (m >= uint64_t(params.batch)) return;                                \
                SETUP                                                                   \
                const bool bf16 = (params.flags & GGML_FLAG_INPUT_BF16) != 0u;          \
                const uint64_t out_elem = (params.flags & GGML_FLAG_OUTPUT_BF16) ? 2ull : 4ull; \
                device const uchar* w = weights + params.weight_byte_offset;            \
                device const uchar* x = input + params.input_byte_offset + m * uint64_t(params.cols) * (bf16 ? 2ull : 4ull); \
                device uchar* y = output + params.output_byte_offset + m * uint64_t(params.rows) * out_elem; \
                const GGMLDenseRowMap map = { uint64_t(params.cols), uint64_t(params.rows) }; \
                for (uint q = 0; q < ROUNDS; ++q) {                                     \
                    const uint tile = (tgpig.y * ROUNDS + q) * uint(nsg) + uint(sgitg); \
                    if (bf16) ggml_matvec_tile<M, true>(f, w, x, y, params.rows, params.cols, params.row_bytes, params.flags, tile, tiisg, map); \
                    else ggml_matvec_tile<M, false>(f, w, x, y, params.rows, params.cols, params.row_bytes, params.flags, tile, tiisg, map); \
                }                                                                       \
            }

        // One kernel for each input type: with both in one, the experts take 3 to 8% longer.
        #define GGML_MATVEC_INDEXED(name, BF16, KIND, SETUP, ROUNDS)                    \
            kernel void ggml_matvec_indexed_##name(                                     \
                device const uchar* weights [[buffer(0)]],                              \
                device const uchar* input [[buffer(1)]],                                \
                device uchar* output [[buffer(2)]],                                     \
                constant GGMLIndexedMatParams& params [[buffer(3)]],                    \
                device const GGMLGridTables* grids [[buffer(4)]],                       \
                device const uchar* slot_indices_buf [[buffer(5)]],                     \
                GGML_ARGUMENT_##KIND                                                    \
                uint3 tgpig [[threadgroup_position_in_grid]],                           \
                ushort tiisg [[thread_index_in_simdgroup]],                             \
                ushort sgitg [[simdgroup_index_in_threadgroup]],                        \
                ushort nsg [[simdgroups_per_threadgroup]])                              \
            {                                                                           \
                const uint k = tgpig.y;                                                 \
                if (k >= params.expert_count) return;                                   \
                SETUP                                                                   \
                device const uint32_t* slots = (device const uint32_t*)(slot_indices_buf + params.slot_indices_byte_offset); \
                device const uchar* w = weights + params.weight_base_offset + uint64_t(slots[k]) * params.expert_stride_bytes; \
                device const uchar* x = input + params.input_base_offset                \
                    + uint64_t(k / max(1u, params.input_group_size)) * params.input_expert_stride_bytes; \
                device uchar* y = output + params.output_base_offset + uint64_t(k) * params.output_expert_stride_bytes; \
                const GGMLDenseRowMap map = { uint64_t(params.cols), uint64_t(params.rows) }; \
                for (uint q = 0; q < ROUNDS; ++q) {                                     \
                    const uint tile = (tgpig.x * ROUNDS + q) * uint(nsg) + uint(sgitg); \
                    ggml_matvec_tile<1u, BF16>(f, w, x, y, params.rows, params.cols, params.row_bytes, params.flags, tile, tiisg, map); \
                }                                                                       \
            }

        // One row, `M = 1`: a row of a batch each (tgpig.x), or an expert each (tgpig.y).
        #define GGML_MATVEC_PAIR(name, KIND, SETUP, ROUNDS)                             \
            GGML_MATVEC_DIRECT(name, 1u, KIND, SETUP, ROUNDS)                           \
            GGML_MATVEC_INDEXED(name, false, KIND, SETUP, ROUNDS)                       \
            GGML_MATVEC_INDEXED(name##_bf16, true, KIND, SETUP, ROUNDS)
        // Two to five rows of a dense matrix (rows >= 256), its weights read once for all of them.
        #define GGML_MATVEC_MULTI_ROW(name, KIND, SETUP, ROUNDS)                        \
            GGML_MATVEC_DIRECT(mr_##name##_m2, 2u, KIND, SETUP, ROUNDS)                 \
            GGML_MATVEC_DIRECT(mr_##name##_m3, 3u, KIND, SETUP, ROUNDS)                 \
            GGML_MATVEC_DIRECT(mr_##name##_m4, 4u, KIND, SETUP, ROUNDS)                 \
            GGML_MATVEC_DIRECT(mr_##name##_m5, 5u, KIND, SETUP, ROUNDS)

        // A matrix of few long rows, Q8_0 [260, 8192] in Qwen4's mixers, has too few tiles to fill a GPU. Here a threadgroup
        // of four SIMD groups takes one tile and each a quarter of its columns. The partial sums add up in another order
        // than in the kernels above, so the host picks this one by shape, for one row as for five.
        template <uint M, bool INPUT_BF16, typename F, typename RowMap>
        inline void ggml_matvec_wide_tile(
            thread const F& f, device const uchar* w_base, device const uchar* x_base, device uchar* y_base, uint rows, uint cols,
            uint row_bytes, uint32_t flags, uint tile, threadgroup float4* partial, ushort tiisg, ushort sgitg, ushort nsg, RowMap map)
        {
            const uint first_row = tile * 4u;
            if (first_row >= rows) return;
            const uint last = rows - 1u - first_row;
            const uint3 o = min(uint3(1u, 2u, 3u), uint3(last)) * row_bytes;
            typedef GGMLInput<INPUT_BF16> X;
            const GGMLInputRows<typename X::Elem> in = ggml_input_rows<M, typename X::Elem>(x_base, map);
            const uint blocks = cols / F::block_cols, share = (blocks + uint(nsg) - 1u) / uint(nsg);
            const GGMLRowSums s = ggml_row_sums<M, X>(
                f, w_base + uint64_t(first_row) * uint64_t(row_bytes), o, in,
                uint(sgitg) * share, min((uint(sgitg) + 1u) * share, blocks));
            #pragma unroll
            for (uint m = 0; m < M; ++m) {
                const float4 t = simd_sum(ggml_input_row(s, m));
                if (tiisg == 0) partial[m * uint(nsg) + uint(sgitg)] = t;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgitg != 0 || tiisg >= M) return;
            float4 t = partial[uint(tiisg) * uint(nsg)];
            for (uint i = 1; i < uint(nsg); ++i) t += partial[uint(tiisg) * uint(nsg) + i];
            ggml_store_rows4(y_base, map.out_row_elems(tiisg) + uint64_t(first_row), t, last, flags);
        }

        #define GGML_MATVEC_WIDE(name, F, M)                                            \
            kernel void ggml_matvec_wide_##name##_m##M(                                 \
                device const uchar* weights [[buffer(0)]],                              \
                device const uchar* input [[buffer(1)]],                                \
                device uchar* output [[buffer(2)]],                                     \
                constant GGMLMatParams& params [[buffer(3)]],                           \
                threadgroup float4* partial [[threadgroup(0)]],                         \
                uint3 tgpig [[threadgroup_position_in_grid]],                           \
                ushort tiisg [[thread_index_in_simdgroup]],                             \
                ushort sgitg [[simdgroup_index_in_threadgroup]],                        \
                ushort nsg [[simdgroups_per_threadgroup]])                              \
            {                                                                           \
                const F f(tiisg);                                                       \
                device const uchar* w = weights + params.weight_byte_offset;            \
                const bool bf16 = (params.flags & GGML_FLAG_INPUT_BF16) != 0u;          \
                const uint64_t out_elem = (params.flags & GGML_FLAG_OUTPUT_BF16) ? 2ull : 4ull; \
                device const uchar* x = input + params.input_byte_offset + uint64_t(tgpig.x) * uint64_t(params.cols) * (bf16 ? 2ull : 4ull); \
                device uchar* y = output + params.output_byte_offset + uint64_t(tgpig.x) * uint64_t(params.rows) * out_elem; \
                const GGMLDenseRowMap map = { uint64_t(params.cols), uint64_t(params.rows) }; \
                if (bf16)                                                               \
                    ggml_matvec_wide_tile<M, true>(f, w, x, y, params.rows, params.cols, params.row_bytes, params.flags, tgpig.y, partial, tiisg, sgitg, nsg, map); \
                else                                                                    \
                    ggml_matvec_wide_tile<M, false>(f, w, x, y, params.rows, params.cols, params.row_bytes, params.flags, tgpig.y, partial, tiisg, sgitg, nsg, map); \
            }
        GGML_MATVEC_WIDE(q8_0, GGMLLaneQ8_0, 1)
        GGML_MATVEC_WIDE(q8_0, GGMLLaneQ8_0, 2)
        GGML_MATVEC_WIDE(q8_0, GGMLLaneQ8_0, 3)
        GGML_MATVEC_WIDE(q8_0, GGMLLaneQ8_0, 4)
        GGML_MATVEC_WIDE(q8_0, GGMLLaneQ8_0, 5)
        #undef GGML_MATVEC_WIDE

        // The last argument, tiles a SIMD group, times 4 is KernelSpec.rowsPerSimdgroup in GGMLQuantMetalKernels.
        GGML_MATVEC_PAIR(q8_0, PLAIN, GGML_LANE(GGMLLaneQ8_0), 1u)
        GGML_MATVEC_PAIR(q4_k, PLAIN, GGML_LANE(GGMLLaneQ4K), 1u)
        GGML_MATVEC_PAIR(q5_k, PLAIN, GGML_LANE(GGMLLaneQ5K), 1u)
        GGML_MATVEC_PAIR(q6_k, PLAIN, GGML_LANE(GGMLLaneQ6K), 1u)
        GGML_MATVEC_PAIR(iq4_xs,  TABLE, GGML_LANE_GROUP(GGMLLaneIQ4XS), 4u)
        GGML_MATVEC_PAIR(iq1_m,   TABLE, GGML_LANE_GROUP(GGMLLaneIQ1M), 4u)
        GGML_MATVEC_PAIR(iq2_xxs, TABLE, GGML_LANE_GROUP(GGMLLaneIQ2XXS), 4u)
        GGML_MATVEC_PAIR(iq2_xs,  TABLE, GGML_LANE_GROUP(GGMLLaneIQ2XS), 4u)
        GGML_MATVEC_PAIR(iq2_s,   TABLE, GGML_LANE_GROUP(GGMLLaneIQ2S), 4u)
        GGML_MATVEC_PAIR(iq3_xxs, TABLE, GGML_LANE_GROUP(GGMLLaneIQ3XXS), 4u)
        GGML_MATVEC_PAIR(iq3_s,   TABLE, GGML_LANE_GROUP(GGMLLaneIQ3S), 4u)

        GGML_MATVEC_MULTI_ROW(q8_0, PLAIN, GGML_LANE(GGMLLaneQ8_0), 1u)
        GGML_MATVEC_MULTI_ROW(q4_k, PLAIN, GGML_LANE(GGMLLaneQ4K), 1u)
        GGML_MATVEC_MULTI_ROW(q5_k, PLAIN, GGML_LANE(GGMLLaneQ5K), 1u)
        GGML_MATVEC_MULTI_ROW(q6_k, PLAIN, GGML_LANE(GGMLLaneQ6K), 1u)
        GGML_MATVEC_MULTI_ROW(iq4_xs,  TABLE, GGML_LANE_GROUP(GGMLLaneIQ4XS), 4u)
        GGML_MATVEC_MULTI_ROW(iq3_xxs, TABLE, GGML_LANE_GROUP(GGMLLaneIQ3XXS), 4u)

        #undef GGML_MATVEC_MULTI_ROW
        #undef GGML_MATVEC_PAIR
        #undef GGML_MATVEC_INDEXED
        #undef GGML_MATVEC_DIRECT

        // =====================================================================
        // PART 3c: GPU-Indexed Deduplicated Multi-Row MoE Matvec (11 Hot Formats)
        // =====================================================================
        // Reads each unique expert's quantized weights ONCE for all `m in 1..5`
        // tokens sharing it, with GPU-side `unique_count[0]` early exit (zero
        // host readback) the tiles of PART 3b, so the same bits
        // as `ggml_matvec_indexed_<fmt>`.

        // Cap per-pass specialization at M = 3 (splitting rare m = 4 -> 2+2 and
        // m = 5 -> 3+2) so peak register count stays bounded for the dominant
        // m = 1..3 verify distribution while preserving exact bit-identical sums.
        #define GGML_MATVEC_DEDUP_SWITCH(BF16)                                          \
            switch (m) {                                                                \
                case 1u:                                                                \
                    ggml_matvec_tile<1u, BF16>(                                         \
                        f, w_ptr, x_base, y_base, params.rows, params.cols,             \
                        params.row_bytes, params.flags, tile, tiisg,                    \
                        ggml_make_dedup_map<1u>(in_idx_ptr, in_stride_elems, out_idx_ptr, out_stride_elems)); \
                    break;                                                              \
                case 2u:                                                                \
                    ggml_matvec_tile<2u, BF16>(                                         \
                        f, w_ptr, x_base, y_base, params.rows, params.cols,             \
                        params.row_bytes, params.flags, tile, tiisg,                    \
                        ggml_make_dedup_map<2u>(in_idx_ptr, in_stride_elems, out_idx_ptr, out_stride_elems)); \
                    break;                                                              \
                case 3u:                                                                \
                    ggml_matvec_tile<3u, BF16>(                                         \
                        f, w_ptr, x_base, y_base, params.rows, params.cols,             \
                        params.row_bytes, params.flags, tile, tiisg,                    \
                        ggml_make_dedup_map<3u>(in_idx_ptr, in_stride_elems, out_idx_ptr, out_stride_elems)); \
                    break;                                                              \
                case 4u:                                                                \
                    ggml_matvec_tile<2u, BF16>(                                         \
                        f, w_ptr, x_base, y_base, params.rows, params.cols,             \
                        params.row_bytes, params.flags, tile, tiisg,                    \
                        ggml_make_dedup_map<2u>(in_idx_ptr, in_stride_elems, out_idx_ptr, out_stride_elems)); \
                    ggml_matvec_tile<2u, BF16>(                                         \
                        f, w_ptr, x_base, y_base, params.rows, params.cols,             \
                        params.row_bytes, params.flags, tile, tiisg,                    \
                        ggml_make_dedup_map<2u>(in_idx_ptr + 2, in_stride_elems, out_idx_ptr + 2, out_stride_elems)); \
                    break;                                                              \
                case 5u:                                                                \
                    ggml_matvec_tile<3u, BF16>(                                         \
                        f, w_ptr, x_base, y_base, params.rows, params.cols,             \
                        params.row_bytes, params.flags, tile, tiisg,                    \
                        ggml_make_dedup_map<3u>(in_idx_ptr, in_stride_elems, out_idx_ptr, out_stride_elems)); \
                    ggml_matvec_tile<2u, BF16>(                                         \
                        f, w_ptr, x_base, y_base, params.rows, params.cols,             \
                        params.row_bytes, params.flags, tile, tiisg,                    \
                        ggml_make_dedup_map<2u>(in_idx_ptr + 3, in_stride_elems, out_idx_ptr + 3, out_stride_elems)); \
                    break;                                                              \
                default:                                                                \
                    break;                                                              \
            }

        #define GGML_MATVEC_DEDUP_ONE(fmt, KIND, SETUP, ROUNDS, SUFFIX, BF16, IN_SHIFT) \
            kernel void ggml_matvec_dedup_##fmt##_##SUFFIX(                             \
                device const uchar* weights [[buffer(0)]],                              \
                device const uchar* input [[buffer(1)]],                                \
                device uchar* output [[buffer(2)]],                                     \
                constant GGMLDedupIndexedMatParams& params [[buffer(3)]],               \
                device const GGMLGridTables* grids [[buffer(4)]],                       \
                device const uchar* unique_count_buf [[buffer(5)]],                     \
                device const uchar* unique_experts_buf [[buffer(6)]],                   \
                device const uchar* unique_member_counts_buf [[buffer(7)]],             \
                device const uchar* unique_input_indices_buf [[buffer(8)]],             \
                device const uchar* unique_output_indices_buf [[buffer(9)]],            \
                GGML_ARGUMENT_##KIND                                                    \
                uint3 tgpig [[threadgroup_position_in_grid]],                           \
                ushort tiisg [[thread_index_in_simdgroup]],                             \
                ushort sgitg [[simdgroup_index_in_threadgroup]],                        \
                ushort nsg [[simdgroups_per_threadgroup]])                              \
            {                                                                           \
                const uint u = tgpig.y;                                                 \
                device const uint32_t* u_count =                                        \
                    (device const uint32_t*)(unique_count_buf + params.unique_count_byte_offset); \
                const uint num_u = u_count[0];                                          \
                if (u >= num_u || u >= params.max_unique_experts) return;               \
                device const uint32_t* u_counts =                                       \
                    (device const uint32_t*)(unique_member_counts_buf + params.unique_member_counts_byte_offset); \
                const uint m = u_counts[u];                                             \
                if (m == 0u || m > 5u || m > params.max_members_per_expert) return;     \
                device const uint32_t* u_experts =                                      \
                    (device const uint32_t*)(unique_experts_buf + params.unique_experts_byte_offset); \
                const uint64_t expert_slot = uint64_t(u_experts[u]);                    \
                device const uchar* w_ptr =                                             \
                    weights + params.weight_base_offset + expert_slot * params.expert_stride_bytes; \
                device const uchar* x_base = input + params.input_base_offset;          \
                device uchar* y_base = output + params.output_base_offset;              \
                const uint64_t member_base = uint64_t(u) * uint64_t(params.max_members_per_expert); \
                device const uint32_t* in_idx_ptr =                                     \
                    ((device const uint32_t*)(unique_input_indices_buf + params.unique_input_indices_byte_offset)) + member_base; \
                device const uint32_t* out_idx_ptr =                                    \
                    ((device const uint32_t*)(unique_output_indices_buf + params.unique_output_indices_byte_offset)) + member_base; \
                const bool out_bf16 = (params.flags & GGML_FLAG_OUTPUT_BF16) != 0u;     \
                const uint64_t in_stride_elems = params.input_row_stride_bytes >> IN_SHIFT; \
                const uint64_t out_stride_elems = params.output_row_stride_bytes >> (out_bf16 ? 1u : 2u); \
                SETUP                                                                   \
                for (uint q = 0; q < ROUNDS; ++q) {                                     \
                    const uint tile = (tgpig.x * ROUNDS + q) * uint(nsg) + uint(sgitg); \
                    GGML_MATVEC_DEDUP_SWITCH(BF16)                                      \
                }                                                                       \
            }

        #define GGML_MATVEC_DEDUP_KERNEL(fmt, KIND, SETUP, ROUNDS)                      \
            GGML_MATVEC_DEDUP_ONE(fmt, KIND, SETUP, ROUNDS, f32, false, 2u)             \
            GGML_MATVEC_DEDUP_ONE(fmt, KIND, SETUP, ROUNDS, bf16, true, 1u)

        GGML_MATVEC_DEDUP_KERNEL(q8_0,    PLAIN, GGML_LANE(GGMLLaneQ8_0), 1u)
        GGML_MATVEC_DEDUP_KERNEL(q4_k,    PLAIN, GGML_LANE(GGMLLaneQ4K), 1u)
        GGML_MATVEC_DEDUP_KERNEL(q5_k,    PLAIN, GGML_LANE(GGMLLaneQ5K), 1u)
        GGML_MATVEC_DEDUP_KERNEL(q6_k,    PLAIN, GGML_LANE(GGMLLaneQ6K), 1u)
        GGML_MATVEC_DEDUP_KERNEL(iq4_xs,  PLAIN, GGML_LANE_DEVICE(GGMLLaneIQ4XS), 1u)
        GGML_MATVEC_DEDUP_KERNEL(iq1_m,   PLAIN, GGML_LANE_DEVICE(GGMLLaneIQ1M), 1u)
        GGML_MATVEC_DEDUP_KERNEL(iq2_xxs, PLAIN, GGML_LANE_DEVICE(GGMLLaneIQ2XXS), 1u)
        GGML_MATVEC_DEDUP_KERNEL(iq2_xs,  PLAIN, GGML_LANE_DEVICE(GGMLLaneIQ2XS), 1u)
        GGML_MATVEC_DEDUP_KERNEL(iq2_s,   PLAIN, GGML_LANE_DEVICE(GGMLLaneIQ2S), 1u)
        GGML_MATVEC_DEDUP_KERNEL(iq3_xxs, TABLE, GGML_LANE_GROUP(GGMLLaneIQ3XXS), 4u)
        GGML_MATVEC_DEDUP_KERNEL(iq3_s,   PLAIN, GGML_LANE_DEVICE(GGMLLaneIQ3S), 1u)

        #undef GGML_MATVEC_DEDUP_KERNEL
        #undef GGML_MATVEC_DEDUP_ONE
        #undef GGML_MATVEC_DEDUP_SWITCH
        #undef GGML_LANE
        #undef GGML_LANE_GROUP
        #undef GGML_LANE_DEVICE
        #undef GGML_ARGUMENT_PLAIN
        #undef GGML_ARGUMENT_TABLE

        // =====================================================================
        // PART 4: Row-Gather Dequantization Kernels (IQ4_NL & Q8_0)
        // =====================================================================
        // Supports both contiguous tables (page_bytes == 0) and raw paged
        // EngramRowPage v3 buffers (page_bytes > 0, rows_per_page > 0).

        inline uint64_t ggml_gather_row_offset(uint32_t row_idx, constant GGMLGatherRowsParams& params) {
            if (params.page_bytes > 0u) {
                const uint64_t page   = uint64_t(row_idx / params.rows_per_page);
                const uint64_t within = uint64_t(row_idx % params.rows_per_page);
                return params.table_byte_offset
                    + page * uint64_t(params.page_bytes)
                    + within * uint64_t(params.row_bytes);
            } else {
                return params.table_byte_offset + uint64_t(row_idx) * uint64_t(params.row_bytes);
            }
        }

        kernel void ggml_gather_rows_iq4_nl(
            device const uchar* table [[buffer(0)]],
            device const uchar* indices_buf [[buffer(1)]],
            device uchar* output [[buffer(2)]],
            constant GGMLGatherRowsParams& params [[buffer(3)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint3 ntg [[threads_per_threadgroup]])
        {
            const uint out_row = tgpig.x;
            if (out_row >= params.num_rows) return;

            device const uint32_t* indices = (device const uint32_t*)(indices_buf + params.indices_byte_offset);
            const uint32_t row_idx = indices[out_row];
            device const uchar* row_ptr = table + ggml_gather_row_offset(row_idx, params);
            device uchar* y_base = output + params.output_byte_offset;
            const uint64_t out_row_base = uint64_t(out_row) * uint64_t(params.cols);
            const bool out_bf16 = (params.flags & GGML_FLAG_OUTPUT_BF16) != 0u;

            for (uint col = tid; col < params.cols; col += ntg.x) {
                const uint blk_idx = col / 32u;
                const uint elem    = col % 32u;
                device const uchar* blk = row_ptr + uint64_t(blk_idx) * 18u;
                const float d = ggml_ldhalf(blk);
                const uint8_t qbyte = blk[2u + (elem & 15u)];
                const uint nib = (elem < 16u) ? (uint(qbyte) & 0x0Fu) : (uint(qbyte) >> 4);
                const float val = d * kvalues_iq4nl_f[nib];
                if (out_bf16) {
                    ((device bfloat*)y_base)[out_row_base + uint64_t(col)] = bfloat(val);
                } else {
                    ((device float*)y_base)[out_row_base + uint64_t(col)] = val;
                }
            }
        }

        kernel void ggml_gather_rows_q8_0(
            device const uchar* table [[buffer(0)]],
            device const uchar* indices_buf [[buffer(1)]],
            device uchar* output [[buffer(2)]],
            constant GGMLGatherRowsParams& params [[buffer(3)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint3 ntg [[threads_per_threadgroup]])
        {
            const uint out_row = tgpig.x;
            if (out_row >= params.num_rows) return;

            device const uint32_t* indices = (device const uint32_t*)(indices_buf + params.indices_byte_offset);
            const uint32_t row_idx = indices[out_row];
            device const uchar* row_ptr = table + ggml_gather_row_offset(row_idx, params);
            device uchar* y_base = output + params.output_byte_offset;
            const uint64_t out_row_base = uint64_t(out_row) * uint64_t(params.cols);
            const bool out_bf16 = (params.flags & GGML_FLAG_OUTPUT_BF16) != 0u;

            for (uint col = tid; col < params.cols; col += ntg.x) {
                const uint blk_idx = col / 32u;
                const uint elem    = col % 32u;
                device const uchar* blk = row_ptr + uint64_t(blk_idx) * 34u;
                const float d = ggml_ldhalf(blk);
                const int8_t q = int8_t(blk[2u + elem]);
                const float val = d * float(q);
                if (out_bf16) {
                    ((device bfloat*)y_base)[out_row_base + uint64_t(col)] = bfloat(val);
                } else {
                    ((device float*)y_base)[out_row_base + uint64_t(col)] = val;
                }
            }
        }
        """#
}

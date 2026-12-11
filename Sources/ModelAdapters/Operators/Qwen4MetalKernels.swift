import Foundation
import MLX

/// Custom Metal kernels via `MLXFast.metalKernel` for Qwen4's non-matmul
/// operators (Route 1C).
///
/// Every entry point guards on ``usesMetal(_:)`` and supported tensor
/// geometries, returning `nil` on CPU streams or unsupported shapes so callers
/// fall back to their pure-MLX reference path without changing behavior.
enum Qwen4MetalKernels {

    /// True when `stream` targets the Metal GPU backend.
    @inline(__always)
    static func usesMetal(_ stream: StreamOrDevice = .default) -> Bool {
        if stream.stream == .gpu { return true }
        if stream.stream == .cpu { return false }
        return stream.description.contains("gpu")
    }

    /// RMSNorm rounding and weight convention modes matching
    /// ``Qwen4RMSNorm`` and ``Qwen4SparseAttentionNorm``.
    enum RMSNormMode: Int {
        /// `T(float(x) * rsqrt(mean(float(x)^2) + eps) * (float(w) + 1.0f))`.
        case offsetOne = 0
        /// `T(float(x) * rsqrt(mean(float(x)^2) + eps) * float(w))`.
        case foldedFloat32 = 1
        /// `T(float(T(float(x) * rsqrt(mean(float(x)^2) + eps))) * float(T(w)))`.
        case foldedRounded = 2
    }

    // MARK: - 1. Fused multi-step Gated DeltaNet recurrence

    /// Register-resident multi-step Gated DeltaNet recurrence.
    ///
    /// Loads `state[Hv, Dk, Dv]` once into thread registers, runs all `T`
    /// positions in-register with coalesced `Dv` access and deterministic
    /// ascending `ty` reductions, and stores `nextState[Hv, Dk, Dv]` once.
    ///
    /// Because every step executes identical instructions in identical order
    /// regardless of `T`, a `T = K` pass (verify, replay, prefill) is bit for
    /// bit identical to `K` sequential `T = 1` (decode) calls.
    private static let gdnRecurrenceKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_recurrence",
        inputNames: ["state", "queries", "keys", "values", "decay", "beta"],
        outputNames: ["next_state", "out"],
        source: """
            constexpr int DK_CHUNK = DK / TY;
            const uint tx = thread_position_in_threadgroup.x;
            const uint ty = thread_position_in_threadgroup.y;
            const uint dv = threadgroup_position_in_grid.x * uint(TX) + tx;
            const uint h = threadgroup_position_in_grid.z;

            const int T = queries_shape[0];
            const int Hv = state_shape[0];
            const int DV = state_shape[2];
            const bool valid_dv = (int(dv) < DV);

            const uint dk_start = ty * uint(DK_CHUNK);
            const uint state_head_base = h * uint(DK) * uint(DV);

            float s[DK_CHUNK];
            if (valid_dv) {
                for (int i = 0; i < DK_CHUNK; ++i) {
                    s[i] = state[state_head_base + (dk_start + uint(i)) * uint(DV) + dv];
                }
            } else {
                for (int i = 0; i < DK_CHUNK; ++i) {
                    s[i] = 0.0f;
                }
            }

            threadgroup float tg_mem[TY * TX];
            threadgroup float tg_out[TY * TX];

            for (int t = 0; t < T; ++t) {
                const uint th = uint(t) * uint(Hv) + h;
                const float d_val = decay[th];
                const float b_val = beta[th];
                const uint qk_base = th * uint(DK) + dk_start;

                float p_mem = 0.0f;
                for (int i = 0; i < DK_CHUNK; ++i) {
                    s[i] *= d_val;
                    p_mem = metal::fma(keys[qk_base + uint(i)], s[i], p_mem);
                }

                float mem = p_mem;
                if (TY > 1) {
                    tg_mem[ty * uint(TX) + tx] = p_mem;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    mem = 0.0f;
                    for (int r = 0; r < TY; ++r) {
                        mem += tg_mem[uint(r) * uint(TX) + tx];
                    }
                }

                const float v_val = valid_dv ? values[th * uint(DV) + dv] : 0.0f;
                const float delta = (v_val - mem) * b_val;
                float p_out = 0.0f;
                for (int i = 0; i < DK_CHUNK; ++i) {
                    s[i] = metal::fma(keys[qk_base + uint(i)], delta, s[i]);
                    p_out = metal::fma(queries[qk_base + uint(i)], s[i], p_out);
                }

                if (TY > 1) {
                    tg_out[ty * uint(TX) + tx] = p_out;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (ty == 0 && valid_dv) {
                        float o_val = 0.0f;
                        for (int r = 0; r < TY; ++r) {
                            o_val += tg_out[uint(r) * uint(TX) + tx];
                        }
                        out[th * uint(DV) + dv] = o_val;
                    }
                } else if (valid_dv) {
                    out[th * uint(DV) + dv] = p_out;
                }
            }

            if (valid_dv) {
                for (int i = 0; i < DK_CHUNK; ++i) {
                    next_state[state_head_base + (dk_start + uint(i)) * uint(DV) + dv] = s[i];
                }
            }
            """,
        ensureRowContiguous: true
    )

    /// Selects `(tx, ty)` for `gdnRecurrenceKernel`, or `nil` if unsupported.
    private static func gdnRecurrenceTile(dk: Int, dv: Int) -> (tx: Int, ty: Int)? {
        guard dk > 0, dv > 0, dk <= 256 else { return nil }
        let tx = Swift.min(32, dv)
        if dk <= 32 {
            return (tx, 1)
        }
        for ty in [4, 2, 8] {
            if dk.isMultiple(of: ty), dk / ty <= 32, tx * ty <= 256 {
                return (tx, ty)
            }
        }
        return nil
    }

    /// Runs the fused GDN recurrence over `T` tokens.
    ///
    /// - Parameters:
    ///   - state: `[Hv, Dk, Dv]` float32.
    ///   - queries, keys: `[T, Hv, Dk]` float32.
    ///   - values: `[T, Hv, Dv]` float32.
    ///   - decay, beta: `[T, Hv]` float32.
    static func gdnRecurrence(
        state: MLXArray,
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        decay: MLXArray,
        beta: MLXArray,
        stream: StreamOrDevice = .default
    ) -> (state: MLXArray, outputs: MLXArray)? {
        guard usesMetal(stream),
            state.dtype == .float32,
            queries.dtype == .float32,
            keys.dtype == .float32,
            values.dtype == .float32,
            decay.dtype == .float32,
            beta.dtype == .float32,
            state.ndim == 3,
            queries.ndim == 3,
            keys.ndim == 3,
            values.ndim == 3,
            decay.ndim == 2,
            beta.ndim == 2
        else { return nil }

        let t = queries.shape[0]
        let hv = state.shape[0]
        let dk = state.shape[1]
        let dv = state.shape[2]
        guard t >= 1, hv >= 1,
            queries.shape == [t, hv, dk],
            keys.shape == [t, hv, dk],
            values.shape == [t, hv, dv],
            decay.shape == [t, hv],
            beta.shape == [t, hv],
            let tile = gdnRecurrenceTile(dk: dk, dv: dv)
        else { return nil }

        let dvBlocks = (dv + tile.tx - 1) / tile.tx
        let results = gdnRecurrenceKernel(
            [state, queries, keys, values, decay, beta],
            template: [("DK", dk), ("TY", tile.ty), ("TX", tile.tx)],
            grid: (dvBlocks * tile.tx, tile.ty, hv),
            threadGroup: (tile.tx, tile.ty, 1),
            outputShapes: [[hv, dk, dv], [t, hv, dv]],
            outputDTypes: [.float32, .float32],
            stream: stream)
        return (results[0], results[1])
    }

    // MARK: - 2. Fused grouped / offset-one RMSNorm

    private static let rmsNormKernel = MLXFast.metalKernel(
        name: "qwen4_rms_norm",
        inputNames: ["x", "w", "eps", "group_size", "groups_per_row"],
        outputNames: ["out"],
        source: """
            constexpr int NUM_SIMDS = TG / 32;
            const uint tid = thread_position_in_threadgroup.x;
            const uint row = threadgroup_position_in_grid.y;
            const int G = group_size;
            const int gpr = groups_per_row;
            const uint x_base = row * uint(G);
            const uint w_base = (row % uint(gpr)) * uint(G);

            threadgroup float tg_sum[NUM_SIMDS];

            float local_sq = 0.0f;
            float vals[8];
            if (CACHED) {
                int slot = 0;
                for (int i = int(tid); i < G; i += TG) {
                    float v = float(x[x_base + uint(i)]);
                    vals[slot++] = v;
                    local_sq += v * v;
                }
            } else {
                for (int i = int(tid); i < G; i += TG) {
                    float v = float(x[x_base + uint(i)]);
                    local_sq += v * v;
                }
            }

            float sum_sq = simd_sum(local_sq);
            if (NUM_SIMDS > 1) {
                if (thread_index_in_simdgroup == 0) {
                    tg_sum[simdgroup_index_in_threadgroup] = sum_sq;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                sum_sq = 0.0f;
                for (int s = 0; s < NUM_SIMDS; ++s) {
                    sum_sq += tg_sum[s];
                }
            }

            const float inv_rms = metal::rsqrt(sum_sq / float(G) + eps);

            if (CACHED) {
                int slot = 0;
                for (int i = int(tid); i < G; i += TG) {
                    float v = vals[slot++];
                    float wf = float(w[w_base + uint(i)]);
                    if (MODE == 0) {
                        out[x_base + uint(i)] = T(v * inv_rms * (wf + 1.0f));
                    } else if (MODE == 1) {
                        out[x_base + uint(i)] = T(v * inv_rms * wf);
                    } else {
                        T n_t = T(v * inv_rms);
                        T w_t = T(wf);
                        out[x_base + uint(i)] = T(float(n_t) * float(w_t));
                    }
                }
            } else {
                for (int i = int(tid); i < G; i += TG) {
                    float v = float(x[x_base + uint(i)]);
                    float wf = float(w[w_base + uint(i)]);
                    if (MODE == 0) {
                        out[x_base + uint(i)] = T(v * inv_rms * (wf + 1.0f));
                    } else if (MODE == 1) {
                        out[x_base + uint(i)] = T(v * inv_rms * wf);
                    } else {
                        T n_t = T(v * inv_rms);
                        T w_t = T(wf);
                        out[x_base + uint(i)] = T(float(n_t) * float(w_t));
                    }
                }
            }
            """,
        ensureRowContiguous: true
    )

    static func groupedRMSNorm(
        _ x: MLXArray,
        weight: MLXArray,
        groupSize: Int?,
        eps: Float,
        mode: RMSNormMode,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        guard usesMetal(stream),
            x.ndim >= 1,
            let width = x.shape.last, width > 0,
            x.size > 0,
            x.dtype.isFloatingPoint,
            weight.dtype.isFloatingPoint,
            weight.ndim == 1,
            weight.shape[0] == width
        else { return nil }

        if mode == .foldedRounded && weight.dtype != x.dtype {
            return nil
        }

        let g = groupSize ?? width
        guard g > 0, width.isMultiple(of: g) else { return nil }
        let groupsPerRow = width / g
        let totalGroups = x.size / g
        guard totalGroups > 0 else { return nil }

        let tg: Int
        if g <= 256 {
            tg = 32
        } else if g <= 1024 {
            tg = 128
        } else {
            tg = 256
        }
        let cached = g <= tg * 8

        let flatX = x.reshaped([totalGroups, g], stream: stream)
        let out = rmsNormKernel(
            [
                flatX, weight, MLXArray(eps), MLXArray(Int32(g)),
                MLXArray(Int32(groupsPerRow)),
            ],
            template: [
                ("T", x.dtype), ("W", weight.dtype), ("MODE", mode.rawValue),
                ("TG", tg), ("CACHED", cached),
            ],
            grid: (tg, totalGroups, 1),
            threadGroup: (tg, 1, 1),
            outputShapes: [[totalGroups, g]],
            outputDTypes: [x.dtype],
            stream: stream
        )[0]
        return out.reshaped(x.shape, stream: stream)
    }

    // MARK: - 3. Fused GDN causal conv1d + activation round + SiLU

    private static let gdnConvSiLUKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_conv_silu",
        inputNames: ["window", "weight"],
        outputNames: ["out"],
        source: """
            const uint c = thread_position_in_grid.x;
            const uint t = thread_position_in_grid.y;
            const int C = weight_shape[0];
            const int K = weight_shape[1];
            if (int(c) >= C) return;

            float acc = 0.0f;
            const uint w_base = c * uint(K);
            for (int tap = 0; tap < K; ++tap) {
                float x_val = float(window[(t + uint(tap)) * uint(C) + c]);
                float w_val = float(weight[w_base + uint(tap)]);
                acc = (tap == 0) ? (x_val * w_val) : (acc + x_val * w_val);
            }
            float rounded = float(T(acc));
            float y = 1.0f / (1.0f + metal::exp(-metal::abs(rounded)));
            float sig = (rounded < 0.0f) ? (1.0f - y) : y;
            out[t * uint(C) + c] = T(rounded * sig);
            """,
        ensureRowContiguous: true
    )

    static func gdnCausalConvSiLU(
        window: MLXArray,
        weight: MLXArray,
        tokens: Int,
        dtype: DType,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        guard usesMetal(stream),
            window.ndim == 2,
            weight.ndim == 2,
            tokens >= 1,
            window.dtype == dtype,
            dtype.isFloatingPoint,
            weight.dtype.isFloatingPoint
        else { return nil }

        let channels = weight.shape[0]
        let kernel = weight.shape[1]
        guard channels > 0, kernel >= 1,
            window.shape[1] == channels,
            window.shape[0] >= tokens + kernel - 1
        else { return nil }

        let tg = Swift.min(256, channels)
        return gdnConvSiLUKernel(
            [window, weight],
            template: [("T", dtype), ("W", weight.dtype)],
            grid: (channels, tokens, 1),
            threadGroup: (tg, 1, 1),
            outputShapes: [[tokens, channels]],
            outputDTypes: [dtype],
            stream: stream
        )[0]
    }

    // MARK: - 4. Fused GDN gates (beta + logDecay or decay)

    private static let gdnGatesKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_gates",
        inputNames: ["b", "a", "a_log", "dt_bias"],
        outputNames: ["beta_out", "decay_out"],
        source: """
            const uint idx = thread_position_in_grid.x;
            const int T = b_shape[0];
            const int H = b_shape[1];
            if (int(idx) >= T * H) return;
            const uint h = idx % uint(H);

            float bf = float(b[idx]);
            float sy = 1.0f / (1.0f + metal::exp(-metal::abs(bf)));
            float sig_b = (bf < 0.0f) ? (1.0f - sy) : sy;
            beta_out[idx] = float(T_ACT(sig_b));

            float biased = float(a[idx]) + float(dt_bias[h]);
            float sp = metal::max(biased, 0.0f) + log1p(metal::exp(-metal::abs(biased)));
            float log_d = -metal::exp(float(a_log[h])) * sp;
            decay_out[idx] = EXP_DECAY ? metal::exp(log_d) : log_d;
            """,
        ensureRowContiguous: true
    )

    static func gdnGates(
        b: MLXArray,
        a: MLXArray,
        aLog: MLXArray,
        dtBias: MLXArray,
        dtype: DType,
        expDecay: Bool,
        stream: StreamOrDevice = .default
    ) -> (beta: MLXArray, decayOrLogDecay: MLXArray)? {
        guard usesMetal(stream),
            b.ndim == 2, a.ndim == 2, b.shape == a.shape,
            b.dtype == a.dtype,
            aLog.dtype == dtBias.dtype,
            dtype.isFloatingPoint, b.dtype.isFloatingPoint, aLog.dtype.isFloatingPoint,
            aLog.ndim == 1, dtBias.ndim == 1,
            aLog.shape[0] == b.shape[1], dtBias.shape[0] == b.shape[1]
        else { return nil }

        let total = b.shape[0] * b.shape[1]
        guard total > 0 else { return nil }
        let tg = Swift.min(256, total)
        let results = gdnGatesKernel(
            [b, a, aLog, dtBias],
            template: [
                ("T_ACT", dtype), ("T_BA", b.dtype), ("T_W", aLog.dtype),
                ("EXP_DECAY", expDecay),
            ],
            grid: (total, 1, 1),
            threadGroup: (tg, 1, 1),
            outputShapes: [b.shape, b.shape],
            outputDTypes: [.float32, .float32],
            stream: stream)
        return (results[0], results[1])
    }

    // MARK: - 5. Fused GDN Q/K L2-norm + query scale + repeat_interleave (+ V widen)

    private static let gdnPrepareQKVKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_prepare_qkv",
        inputNames: [
            "convolved", "eps", "sqrt_dk", "key_heads", "value_heads",
            "key_head_dim", "value_head_dim",
        ],
        outputNames: ["queries", "keys", "values"],
        source: """
            const uint lane = thread_position_in_threadgroup.x;
            const uint block_y = threadgroup_position_in_grid.y;
            const uint t = threadgroup_position_in_grid.z;

            const int Hk = key_heads;
            const int Hv = value_heads;
            const int Dk = key_head_dim;
            const int Dv = value_head_dim;
            const int factor = Hv / Hk;
            const int key_dim = Hk * Dk;
            const int conv_c = convolved_shape[1];
            const uint row_base = t * uint(conv_c);

            if (int(block_y) < 2 * Hk) {
                const bool is_q = (int(block_y) < Hk);
                const uint kh = is_q ? block_y : (block_y - uint(Hk));
                const uint src_base = row_base + (is_q ? 0u : uint(key_dim)) + kh * uint(Dk);

                float local_sq = 0.0f;
                float vals[8];
                const bool cached = (Dk <= 256);
                if (cached) {
                    int slot = 0;
                    for (int i = int(lane); i < Dk; i += 32) {
                        float v = float(convolved[src_base + uint(i)]);
                        vals[slot++] = v;
                        local_sq += v * v;
                    }
                } else {
                    for (int i = int(lane); i < Dk; i += 32) {
                        float v = float(convolved[src_base + uint(i)]);
                        local_sq += v * v;
                    }
                }

                const float sum_sq = simd_sum(local_sq);
                const float inv_norm = metal::rsqrt(sum_sq + eps);

                if (cached) {
                    int slot = 0;
                    for (int i = int(lane); i < Dk; i += 32) {
                        float out_v = vals[slot++] * inv_norm;
                        if (is_q) {
                            out_v = out_v / sqrt_dk;
                        }
                        for (int r = 0; r < factor; ++r) {
                            const uint vh = kh * uint(factor) + uint(r);
                            const uint dst = (t * uint(Hv) + vh) * uint(Dk) + uint(i);
                            if (is_q) {
                                queries[dst] = out_v;
                            } else {
                                keys[dst] = out_v;
                            }
                        }
                    }
                } else {
                    for (int i = int(lane); i < Dk; i += 32) {
                        float out_v = float(convolved[src_base + uint(i)]) * inv_norm;
                        if (is_q) {
                            out_v = out_v / sqrt_dk;
                        }
                        for (int r = 0; r < factor; ++r) {
                            const uint vh = kh * uint(factor) + uint(r);
                            const uint dst = (t * uint(Hv) + vh) * uint(Dk) + uint(i);
                            if (is_q) {
                                queries[dst] = out_v;
                            } else {
                                keys[dst] = out_v;
                            }
                        }
                    }
                }
            } else {
                const uint vh = block_y - uint(2 * Hk);
                const uint src_base = row_base + uint(2 * key_dim) + vh * uint(Dv);
                const uint dst_base = (t * uint(Hv) + vh) * uint(Dv);
                for (int i = int(lane); i < Dv; i += 32) {
                    values[dst_base + uint(i)] = float(convolved[src_base + uint(i)]);
                }
            }
            """,
        ensureRowContiguous: true
    )

    static func gdnPrepareQKV(
        convolved: MLXArray,
        eps: Float,
        keyHeads: Int,
        valueHeads: Int,
        keyHeadDim: Int,
        valueHeadDim: Int,
        stream: StreamOrDevice = .default
    ) -> (queries: MLXArray, keys: MLXArray, values: MLXArray)? {
        guard usesMetal(stream),
            convolved.ndim == 2,
            convolved.dtype.isFloatingPoint,
            keyHeads > 0, valueHeads > 0, valueHeads.isMultiple(of: keyHeads),
            keyHeadDim > 0, valueHeadDim > 0
        else { return nil }

        let tokens = convolved.shape[0]
        let expectedChannels = 2 * keyHeads * keyHeadDim + valueHeads * valueHeadDim
        guard tokens >= 1, convolved.shape[1] == expectedChannels else { return nil }

        let results = gdnPrepareQKVKernel(
            [
                convolved, MLXArray(eps), MLXArray(Float(keyHeadDim).squareRoot()),
                MLXArray(Int32(keyHeads)), MLXArray(Int32(valueHeads)),
                MLXArray(Int32(keyHeadDim)), MLXArray(Int32(valueHeadDim)),
            ],
            template: [("T_IN", convolved.dtype)],
            grid: (32, 2 * keyHeads + valueHeads, tokens),
            threadGroup: (32, 1, 1),
            outputShapes: [
                [tokens, valueHeads, keyHeadDim],
                [tokens, valueHeads, keyHeadDim],
                [tokens, valueHeads, valueHeadDim],
            ],
            outputDTypes: [.float32, .float32, .float32],
            stream: stream)
        return (results[0], results[1], results[2])
    }

    private static let gdnNormaliseQKKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_normalise_qk",
        inputNames: ["q_in", "k_in", "eps", "sqrt_dk", "value_heads"],
        outputNames: ["queries", "keys"],
        source: """
            const uint lane = thread_position_in_threadgroup.x;
            const uint block_y = threadgroup_position_in_grid.y;
            const uint t = threadgroup_position_in_grid.z;

            const int Hk = q_in_shape[1];
            const int Dk = q_in_shape[2];
            const int Hv = value_heads;
            const int factor = Hv / Hk;

            const bool is_q = (int(block_y) < Hk);
            const uint kh = is_q ? block_y : (block_y - uint(Hk));
            const uint src_base = (t * uint(Hk) + kh) * uint(Dk);

            float local_sq = 0.0f;
            float vals[8];
            const bool cached = (Dk <= 256);
            if (cached) {
                int slot = 0;
                for (int i = int(lane); i < Dk; i += 32) {
                    float v = is_q ? float(q_in[src_base + uint(i)]) : float(k_in[src_base + uint(i)]);
                    vals[slot++] = v;
                    local_sq += v * v;
                }
            } else {
                for (int i = int(lane); i < Dk; i += 32) {
                    float v = is_q ? float(q_in[src_base + uint(i)]) : float(k_in[src_base + uint(i)]);
                    local_sq += v * v;
                }
            }

            const float sum_sq = simd_sum(local_sq);
            const float inv_norm = metal::rsqrt(sum_sq + eps);

            if (cached) {
                int slot = 0;
                for (int i = int(lane); i < Dk; i += 32) {
                    float out_v = vals[slot++] * inv_norm;
                    if (is_q) {
                        out_v = out_v / sqrt_dk;
                    }
                    for (int r = 0; r < factor; ++r) {
                        const uint vh = kh * uint(factor) + uint(r);
                        const uint dst = (t * uint(Hv) + vh) * uint(Dk) + uint(i);
                        if (is_q) {
                            queries[dst] = out_v;
                        } else {
                            keys[dst] = out_v;
                        }
                    }
                }
            } else {
                for (int i = int(lane); i < Dk; i += 32) {
                    float v = is_q ? float(q_in[src_base + uint(i)]) : float(k_in[src_base + uint(i)]);
                    float out_v = v * inv_norm;
                    if (is_q) {
                        out_v = out_v / sqrt_dk;
                    }
                    for (int r = 0; r < factor; ++r) {
                        const uint vh = kh * uint(factor) + uint(r);
                        const uint dst = (t * uint(Hv) + vh) * uint(Dk) + uint(i);
                        if (is_q) {
                            queries[dst] = out_v;
                        } else {
                            keys[dst] = out_v;
                        }
                    }
                }
            }
            """,
        ensureRowContiguous: true
    )

    static func gdnNormaliseQK(
        q: MLXArray,
        k: MLXArray,
        eps: Float,
        valueHeads: Int,
        stream: StreamOrDevice = .default
    ) -> (queries: MLXArray, keys: MLXArray)? {
        guard usesMetal(stream),
            q.ndim == 3, k.ndim == 3, q.shape == k.shape,
            q.dtype == k.dtype, q.dtype.isFloatingPoint,
            q.shape[0] >= 1, q.shape[1] >= 1, q.shape[2] >= 1,
            valueHeads >= q.shape[1], valueHeads.isMultiple(of: q.shape[1])
        else { return nil }

        let tokens = q.shape[0]
        let keyHeads = q.shape[1]
        let keyHeadDim = q.shape[2]
        let results = gdnNormaliseQKKernel(
            [
                q, k, MLXArray(eps), MLXArray(Float(keyHeadDim).squareRoot()),
                MLXArray(Int32(valueHeads)),
            ],
            template: [("T_IN", q.dtype)],
            grid: (32, 2 * keyHeads, tokens),
            threadGroup: (32, 1, 1),
            outputShapes: [
                [tokens, valueHeads, keyHeadDim],
                [tokens, valueHeads, keyHeadDim],
            ],
            outputDTypes: [.float32, .float32],
            stream: stream)
        return (results[0], results[1])
    }

    // MARK: - 6. Fused GDN gated RMSNorm (round input + RMSNorm + weight + sigmoid(gate))

    private static let gdnGatedRMSNormKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_gated_rms_norm",
        inputNames: ["x", "gate", "weight", "eps"],
        outputNames: ["out"],
        source: """
            const uint lane = thread_position_in_threadgroup.x;
            const uint row = threadgroup_position_in_grid.y;
            const int DV = x_shape[1];
            const uint base = row * uint(DV);

            float local_sq = 0.0f;
            float vals[8];
            const bool cached = (DV <= 256);
            if (cached) {
                int slot = 0;
                for (int i = int(lane); i < DV; i += 32) {
                    float xf = float(T_ACT(x[base + uint(i)]));
                    vals[slot++] = xf;
                    local_sq += xf * xf;
                }
            } else {
                for (int i = int(lane); i < DV; i += 32) {
                    float xf = float(T_ACT(x[base + uint(i)]));
                    local_sq += xf * xf;
                }
            }

            const float sum_sq = simd_sum(local_sq);
            const float inv_rms = metal::rsqrt(sum_sq / float(DV) + eps);

            if (cached) {
                int slot = 0;
                for (int i = int(lane); i < DV; i += 32) {
                    T_ACT norm_t = T_ACT(vals[slot++] * inv_rms);
                    T_ACT w_t = T_ACT(weight[uint(i)]);
                    T_ACT scaled_t = T_ACT(float(w_t) * float(norm_t));
                    float gf = float(gate[base + uint(i)]);
                    float sy = 1.0f / (1.0f + metal::exp(-metal::abs(gf)));
                    float sig_g = (gf < 0.0f) ? (1.0f - sy) : sy;
                    out[base + uint(i)] = T_ACT(float(scaled_t) * sig_g);
                }
            } else {
                for (int i = int(lane); i < DV; i += 32) {
                    float xf = float(T_ACT(x[base + uint(i)]));
                    T_ACT norm_t = T_ACT(xf * inv_rms);
                    T_ACT w_t = T_ACT(weight[uint(i)]);
                    T_ACT scaled_t = T_ACT(float(w_t) * float(norm_t));
                    float gf = float(gate[base + uint(i)]);
                    float sy = 1.0f / (1.0f + metal::exp(-metal::abs(gf)));
                    float sig_g = (gf < 0.0f) ? (1.0f - sy) : sy;
                    out[base + uint(i)] = T_ACT(float(scaled_t) * sig_g);
                }
            }
            """,
        ensureRowContiguous: true
    )

    static func gdnGatedRMSNorm(
        x: MLXArray,
        gate: MLXArray,
        weight: MLXArray,
        eps: Float,
        dtype: DType,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        guard usesMetal(stream),
            x.ndim == 3, gate.ndim == 3, x.shape == gate.shape,
            weight.ndim == 1, weight.shape[0] == x.shape[2],
            x.dtype.isFloatingPoint, gate.dtype.isFloatingPoint,
            weight.dtype.isFloatingPoint, dtype.isFloatingPoint
        else { return nil }

        let rows = x.shape[0] * x.shape[1]
        let dv = x.shape[2]
        guard rows > 0, dv > 0 else { return nil }

        let out = gdnGatedRMSNormKernel(
            [x.reshaped([rows, dv], stream: stream), gate.reshaped([rows, dv], stream: stream),
             weight, MLXArray(eps)],
            template: [
                ("T_IN", x.dtype), ("T_GATE", gate.dtype), ("T_W", weight.dtype),
                ("T_ACT", dtype),
            ],
            grid: (32, rows, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[rows, dv]],
            outputDTypes: [dtype],
            stream: stream
        )[0]
        return out.reshaped(x.shape, stream: stream)
    }

    // MARK: - 7. Fused QSA partial half-split RoPE

    private static let qsaPartialRoPEKernel = MLXFast.metalKernel(
        name: "qwen4_qsa_partial_rope",
        inputNames: ["x", "cosines", "sines", "half_dim", "heads_per_pos"],
        outputNames: ["out"],
        source: """
            const uint d = thread_position_in_grid.x;
            const uint row = thread_position_in_grid.y;
            const int width = x_shape[1];
            if (int(d) >= width) return;

            const int half_d = half_dim;
            const int rot = 2 * half_d;
            const uint base = row * uint(width);
            if (int(d) >= rot) {
                out[base + d] = x[base + d];
                return;
            }

            const uint pos = row / uint(heads_per_pos);
            if (int(d) < half_d) {
                const float x0 = float(x[base + d]);
                const float x1 = float(x[base + d + uint(half_d)]);
                const float c = cosines[pos * uint(half_d) + d];
                const float s = sines[pos * uint(half_d) + d];
                out[base + d] = T(x0 * c - x1 * s);
            } else {
                const uint i = d - uint(half_d);
                const float x0 = float(x[base + i]);
                const float x1 = float(x[base + d]);
                const float c = cosines[pos * uint(half_d) + i];
                const float s = sines[pos * uint(half_d) + i];
                out[base + d] = T(x1 * c + x0 * s);
            }
            """,
        ensureRowContiguous: true
    )

    static func qsaPartialRoPE(
        _ x: MLXArray,
        cosines: MLXArray,
        sines: MLXArray,
        dimension: Int,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        guard usesMetal(stream),
            x.ndim >= 2,
            x.dtype.isFloatingPoint,
            cosines.dtype == .float32,
            sines.dtype == .float32,
            dimension > 0, dimension.isMultiple(of: 2)
        else { return nil }

        let positions = x.shape[0]
        let width = x.shape[x.ndim - 1]
        let half = dimension / 2
        guard positions >= 1, width >= dimension,
            cosines.size == positions * half,
            sines.size == positions * half
        else { return nil }

        let headsPerPos = x.shape[1..<(x.ndim - 1)].reduce(1, *)
        let totalRows = positions * headsPerPos
        guard totalRows > 0 else { return nil }

        let flatX = x.reshaped([totalRows, width], stream: stream)
        let flatCos = cosines.reshaped([positions, half], stream: stream)
        let flatSin = sines.reshaped([positions, half], stream: stream)
        let tg = Swift.min(256, width)

        let out = qsaPartialRoPEKernel(
            [flatX, flatCos, flatSin, MLXArray(Int32(half)), MLXArray(Int32(headsPerPos))],
            template: [("T", x.dtype)],
            grid: (width, totalRows, 1),
            threadGroup: (tg, 1, 1),
            outputShapes: [[totalRows, width]],
            outputDTypes: [x.dtype],
            stream: stream
        )[0]
        return out.reshaped(x.shape, stream: stream)
    }
}

import Foundation
import Metal

/// The Metal library of the native layer chain (``DeepSeekV41NativeChain``).
///
/// Two kinds of kernel. The fused kernels the MLX decode path already runs
/// (``DeepSeekV41MetalKernels``) are compiled here from the **same body
/// text**, wrapped in the signature MLX's `metalKernel` would generate for
/// it, so the chain and MLX run one arithmetic for each of them. The rest are
/// the chain's own: the RMS norm MLX composes from operators, the router's
/// sqrt-softplus, the compressor's pooling, the indexer's scores, Engram's
/// lookup and gate, and copies. Those compute in a different order than
/// MLX's operator graph and are judged by the four checks (`DECISIONS.md`,
/// entry 5).
enum DeepSeekV41NativeChainKernels {
    /// One argument of a ported kernel, in signature order. A `blockFP8`
    /// argument is a Block-FP8 weight the body indexes as it would its
    /// bfloat16 copy: its E4M3 codes and its expanded E8M0 scales as two
    /// buffers, read through ``blockFP8ReaderSource``.
    struct Argument {
        enum Kind { case array, scalar, blockFP8 }
        let name: String
        let type: String
        let kind: Kind
        /// Whether the body reads `<name>_shape`.
        let shaped: Bool
    }

    /// A fused kernel of ``DeepSeekV41MetalKernels`` and one instantiation
    /// of its template parameters.
    struct Port {
        let hostName: String
        let body: String
        let inputs: [Argument]
        let outputs: [Argument]
        /// `(name, value)`: a type name for a type parameter, a literal for a
        /// value parameter.
        let templates: [(String, String)]

        /// MLX's attributes, by the name a body uses, and their types.
        static let attributes: [(String, String)] = [
            ("thread_position_in_grid", "uint3"),
            ("threads_per_grid", "uint3"),
            ("threadgroup_position_in_grid", "uint3"),
            ("threadgroups_per_grid", "uint3"),
            ("thread_position_in_threadgroup", "uint3"),
            ("threads_per_threadgroup", "uint3"),
            ("thread_index_in_threadgroup", "uint"),
            ("thread_index_in_simdgroup", "uint"),
            ("simdgroup_index_in_threadgroup", "uint"),
            ("threads_per_simdgroup", "uint"),
            ("simdgroups_per_threadgroup", "uint"),
            ("thread_execution_width", "uint"),
        ]

        var source: String {
            var parameters = [String]()
            var index = 0
            for input in inputs {
                switch input.kind {
                case .array:
                    parameters.append(
                        "const device \(input.type)* \(input.name) [[buffer(\(index))]]")
                case .scalar:
                    parameters.append(
                        "const constant \(input.type)& \(input.name) [[buffer(\(index))]]")
                case .blockFP8:
                    parameters.append(
                        "const device uchar* \(input.name)_codes [[buffer(\(index))]]")
                    index += 1
                    parameters.append(
                        "const device uchar* \(input.name)_scales [[buffer(\(index))]]")
                }
                index += 1
                if input.shaped {
                    parameters.append(
                        "const constant int* \(input.name)_shape [[buffer(\(index))]]")
                    index += 1
                }
            }
            for output in outputs {
                parameters.append("device \(output.type)* \(output.name) [[buffer(\(index))]]")
                index += 1
            }
            for (name, type) in Self.attributes where body.contains(name) {
                parameters.append("\(type) \(name) [[\(name)]]")
            }
            var lines = ["[[kernel]] void \(hostName)("]
            lines.append(parameters.map { "    " + $0 }.joined(separator: ",\n") + ") {")
            for (name, value) in templates {
                if ["bfloat", "float", "half"].contains(value) {
                    lines.append("    typedef \(value) \(name);")
                } else if value == "true" || value == "false" {
                    lines.append("    constexpr bool \(name) = \(value);")
                } else {
                    lines.append("    constexpr int \(name) = \(value);")
                }
            }
            for input in inputs where input.kind == .blockFP8 {
                lines.append(
                    "    const v41c_block_fp8 \(input.name){\(input.name)_codes, "
                        + "\(input.name)_scales};")
            }
            lines.append(body)
            lines.append("}")
            return lines.joined(separator: "\n")
        }
    }

    static func array(_ name: String, _ type: String, shaped: Bool = false) -> Argument {
        Argument(name: name, type: type, kind: .array, shaped: shaped)
    }

    static func scalar(_ name: String, _ type: String) -> Argument {
        Argument(name: name, type: type, kind: .scalar, shaped: false)
    }

    static func blockFP8(_ name: String, shaped: Bool = false) -> Argument {
        Argument(name: name, type: "uchar", kind: .blockFP8, shaped: shaped)
    }

    typealias K = DeepSeekV41MetalKernels

    /// Host names, by kernel and template values.
    static func actQuantName(_ type: String) -> String { "v41p_fp8_act_quant_32_\(type)" }
    static let fp4IndexName = "v41p_fp4_e8m0_32"
    static let fp4CompressedName = "v41p_fp4_e4m3_16"
    static func sparseName(_ group: Int, _ slots: Int) -> String {
        "v41p_sparse_attn_decode_\(group)_\(slots)"
    }
    static func groupedName(_ weight: String) -> String { "v41p_grouped_matvec_\(weight)" }
    /// The grouped matvec over a Block-FP8 weight: MLX's body, reading each
    /// weight as ``blockFP8ReaderSource`` decodes it.
    static let groupedBlockFP8Name = "v41p_grouped_matvec_block_fp8"
    /// Every element of a Block-FP8 weight as the grouped product reads it,
    /// for the checks.
    static let blockFP8DecodeName = "v41c_block_fp8_decode"
    static func matvecName(_ input: String, _ weight: String) -> String {
        "v41p_matvec_f32_\(input)_\(weight)"
    }
    static func projectName(_ function: String) -> String { "v41p_mhc_project_rms_\(function)" }
    static func sinkhornName(_ scale: String, _ base: String, _ m: Int) -> String {
        "v41p_mhc_sinkhorn_\(scale)_\(base)_\(m)"
    }
    static func contractName(_ weight: String, _ m: Int, _ cached: Bool) -> String {
        "v41p_mhc_contract_\(weight)_\(m)_\(cached ? 1 : 0)"
    }
    static func expandName(_ m: Int) -> String { "v41p_mhc_expand_\(m)" }
    static let swiGLUName = "v41p_swiglu_fp8_shared"
    static let ropeName = "v41p_rope_tail"

    static let weightTypes = ["bfloat", "float"]

    /// The sparse-attention kernel's threadgroup width and slots for a head
    /// width, as ``DeepSeekV41MetalKernels/sparseAttentionToken(query:keysAndValues:sinks:tiles:scale:stream:)``
    /// picks them.
    static func sparseShape(dimension: Int) -> (group: Int, slots: Int) {
        let group = dimension <= 64 ? 64 : (dimension <= 128 ? 128 : 256)
        return (group, (dimension + group - 1) / group)
    }

    static func ports(multiplicity: Int, headDimension: Int, hidden: Int) -> [Port] {
        var ports = [Port]()
        for type in ["bfloat", "float"] {
            ports.append(
                Port(
                    hostName: actQuantName(type), body: K.fp8ActQuantDequant32Source,
                    inputs: [array("x", type, shaped: true)], outputs: [array("out", type)],
                    templates: [("T", type)]))
        }
        ports.append(
            Port(
                hostName: fp4IndexName, body: K.fp4E8M0QuantDequant32Source,
                inputs: [array("x", "bfloat", shaped: true)], outputs: [array("out", "bfloat")],
                templates: [("T", "bfloat")]))
        ports.append(
            Port(
                hostName: fp4CompressedName, body: K.fp4E4M3QuantDequant16Source,
                inputs: [array("x", "bfloat", shaped: true)], outputs: [array("out", "bfloat")],
                templates: [("T", "bfloat")]))
        let sparse = sparseShape(dimension: headDimension)
        ports.append(
            Port(
                hostName: sparseName(sparse.group, sparse.slots), body: K.sparseAttnDecodeSource,
                inputs: [
                    array("queries", "bfloat", shaped: true), array("kv", "bfloat"),
                    array("sinks", "float"), array("tile_indices", "int"),
                    array("tile_offsets", "int"), scalar("tile_count", "int"),
                    scalar("scale", "float"),
                ],
                outputs: [array("out", "float")],
                templates: [
                    ("T_Q", "bfloat"), ("T_KV", "bfloat"), ("TG", "\(sparse.group)"),
                    ("SLOTS", "\(sparse.slots)"),
                ]))
        for weight in weightTypes {
            ports.append(
                Port(
                    hostName: groupedName(weight), body: K.groupedBF16MatvecSource,
                    inputs: [
                        array("x", "bfloat", shaped: true), array("w", weight, shaped: true),
                        scalar("rank", "int"),
                    ],
                    outputs: [array("out", "bfloat")],
                    templates: [("T_X", "bfloat"), ("T_W", weight), ("T_OUT", "bfloat")]))
            if weight == "bfloat" {
                ports.append(
                    Port(
                        hostName: groupedBlockFP8Name, body: groupedBlockFP8MatvecSource,
                        inputs: [
                            array("x", "bfloat", shaped: true), blockFP8("w", shaped: true),
                            scalar("rank", "int"),
                        ],
                        outputs: [array("out", "bfloat")],
                        templates: [("T_X", "bfloat"), ("T_W", "bfloat"), ("T_OUT", "bfloat")]))
            }
            for input in ["bfloat", "float"] {
                ports.append(
                    Port(
                        hostName: matvecName(input, weight), body: K.bf16MatvecF32Source,
                        inputs: [array("x", input), array("w", weight, shaped: true)],
                        outputs: [array("out", "float")],
                        templates: [("T_X", input), ("T_W", weight)]))
            }
            ports.append(
                Port(
                    hostName: projectName(weight), body: K.mhcProjectRMSSource,
                    inputs: [
                        array("stream", "bfloat"), array("fn", weight, shaped: true),
                        scalar("norm_eps", "float"),
                    ],
                    outputs: [array("projected", "float")],
                    templates: [("T_S", "bfloat"), ("T_F", weight)]))
            for base in weightTypes {
                ports.append(
                    Port(
                        hostName: sinkhornName(weight, base, multiplicity),
                        body: K.mhcSinkhornSource,
                        inputs: [
                            array("projected", "float"), array("scale", weight),
                            array("base", base), scalar("eps", "float"),
                            scalar("iterations", "int"),
                        ],
                        outputs: [
                            array("pre_out", "float"), array("post_out", "float"),
                            array("comb_out", "float"),
                        ],
                        templates: [("T_SC", weight), ("T_B", base), ("M", "\(multiplicity)")]))
            }
            let cached = hidden <= 256 * 24
            ports.append(
                Port(
                    hostName: contractName(weight, multiplicity, cached),
                    body: K.mhcContractRMSNormSource,
                    inputs: [
                        array("stream", "bfloat", shaped: true), array("pre_mix", "float"),
                        array("weight", weight), scalar("eps", "float"),
                    ],
                    outputs: [array("out", "bfloat")],
                    templates: [
                        ("T_S", "bfloat"), ("T_P", "float"), ("T_W", weight),
                        ("M", "\(multiplicity)"), ("CACHED", cached ? "true" : "false"),
                    ]))
        }
        ports.append(
            Port(
                hostName: expandName(multiplicity), body: K.mhcExpandSource,
                inputs: [
                    array("branch", "bfloat", shaped: true), array("residual", "bfloat"),
                    array("post", "float"), array("comb", "float"),
                ],
                outputs: [array("out", "bfloat")],
                templates: [("T_B", "bfloat"), ("T_R", "bfloat"), ("M", "\(multiplicity)")]))
        ports.append(
            Port(
                hostName: swiGLUName, body: K.moeSwiGLUFP8Quant32Source,
                inputs: [
                    array("gate", "bfloat", shaped: true), array("up", "bfloat"),
                    array("routing_weights", "float"), scalar("swiglu_limit", "float"),
                ],
                outputs: [array("out", "bfloat")],
                templates: [
                    ("T_IN", "bfloat"), ("T_OUT", "bfloat"), ("HAS_WEIGHT", "false"),
                    ("DO_FP8_QUANT", "true"),
                ]))
        ports.append(
            Port(
                hostName: ropeName, body: K.ropeTailSource,
                inputs: [
                    array("x", "bfloat", shaped: true), array("cosines", "float", shaped: true),
                    array("sines", "float"), scalar("head_width", "int"),
                ],
                outputs: [array("out", "bfloat")],
                templates: [("T", "bfloat")]))
        return ports
    }

    /// A Block-FP8 weight read element by element as MLX's `fp_dequantize`
    /// (bits 8, group 32; `fp_quantized.h`, `fp8.h` of mlx-swift 0.31.4)
    /// writes its bfloat16 copy: the E4M3 code through a half, times the E8M0
    /// scale as a float, rounded to bfloat16 once. `i >> 5` is the scale of
    /// element `i` in the expanded layout (one byte a row and 32 columns) of a
    /// matrix whose rows are a multiple of 32 wide. A body that reads `w[i]`
    /// reads the copy's element `i`.
    static let blockFP8ReaderSource = """
        struct v41c_block_fp8 {
            const device uchar* codes;
            const device uchar* scales;
            bfloat operator[](uint i) const {
                const uchar bits = codes[i];
                const ushort v = ushort((bits & 127) << 7);
                half converted = as_type<half>(v);
                converted *= 256.0;
                const float value = float((bits & 128) ? -converted : converted);
                const uchar s = scales[i >> 5];
                const float scale = as_type<float>(s == 0 ? 0x400000u : (uint(s) << 23));
                return static_cast<bfloat>(scale * value);
            }
        };

        // Four consecutive E4M3FN bytes of a little-endian word decoded with
        // their shared group-32 E8M0 scale `s_b` to the exact float32 value of
        // `bfloat(scale * value)` across all 256 E4M3 codes x all 256 E8M0
        // scales (0 bit diffs vs `v41c_block_fp8::operator[]`):
        // - For `10 <= s_b <= 246`, every nonzero E4M3 magnitude (>= 2^-9)
        //   scaled by 2^(s_b - 127) is normal and finite with <= 3 mantissa
        //   bits (low 16 float32 bits are 0, so `float(bfloat(s * v)) == s * v`
        //   bit-for-bit), and `s_b + 8 <= 254` absorbs the 2^8 factor into the
        //   E8M0 power-of-two scale without an extra `half2` multiply.
        // - Outside `[10, 246]` (subnormal risk, overflow, or `s_b == 0 / 255`),
        //   falls back to exact `half2 * 256.0h` -> `float * scale` -> `bfloat`.
        inline float4 v41c_block_fp8_x4(uint w, uchar s_b) {
            const uint lo = ((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8);
            const uint hi = ((w & 0x7F007F00u) >> 1) | (w & 0x80008000u);
            if (s_b >= 10u && s_b <= 246u) {
                const float s256 = as_type<float>((uint(s_b) + 8u) << 23);
                const float2 f02 = float2(as_type<half2>(lo)) * s256;
                const float2 f13 = float2(as_type<half2>(hi)) * s256;
                return float4(f02.x, f13.x, f02.y, f13.y);
            }
            const float s = as_type<float>(s_b == 0u ? 0x400000u : (uint(s_b) << 23));
            const float2 f02 = float2(as_type<half2>(lo) * half2(256.0h));
            const float2 f13 = float2(as_type<half2>(hi) * half2(256.0h));
            return float4(
                float(bfloat(s * f02.x)),
                float(bfloat(s * f13.x)),
                float(bfloat(s * f02.y)),
                float(bfloat(s * f13.y)));
        }
        """

    /// Vectorized body of `v41p_grouped_matvec_block_fp8`: 4-byte `uint` E4M3
    /// weight loads, hoisted group-32 E8M0 scale loads (amortized 4x per lane
    /// step), 8-byte `uint2` bfloat16 activation loads, and exact
    /// `groupedBF16MatvecSource` `metal::fma` + `simd_sum` order (0 bit diffs).
    static let groupedBlockFP8MatvecSource = """
            const uint lane = thread_index_in_simdgroup;
            const uint r_base = (threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup) * 2u;
            const uint t = threadgroup_position_in_grid.z;
            const uint total_rows = uint(w_shape[0]);
            if (r_base >= total_rows) return;

            const uint D = uint(w_shape[1]);
            const uint G = uint(x_shape[1]);
            const uint R = uint(rank);
            const uint g0 = r_base / R;
            const bool has_r1 = (r_base + 1u < total_rows);
            const uint g1 = has_r1 ? ((r_base + 1u) / R) : g0;
            const bool same_group = has_r1 && (g0 == g1);

            const uint x0_base = (t * G + g0) * D;
            const uint x1_base = (t * G + g1) * D;
            const uint w0_base = r_base * D;
            const uint w1_base = (r_base + 1u) * D;

            float acc0 = 0.0f;
            float acc1 = 0.0f;

            if ((D & 31u) == 0u) {
                const uint s0_base = w0_base >> 5;
                const uint s1_base = w1_base >> 5;
                if (same_group) {
                    for (uint d = lane * 4u; d < D; d += 128u) {
                        const uint2 xq = *(const device uint2*)(x + x0_base + d);
                        const uint w0_4 = *(const device uint*)(w_codes + w0_base + d);
                        const uint w1_4 = *(const device uint*)(w_codes + w1_base + d);
                        const uint g_idx = d >> 5;
                        const uchar s0_b = w_scales[s0_base + g_idx];
                        const uchar s1_b = w_scales[s1_base + g_idx];

                        const float xv0 = as_type<float>(xq.x << 16);
                        const float xv1 = as_type<float>(xq.x & 0xFFFF0000u);
                        const float xv2 = as_type<float>(xq.y << 16);
                        const float xv3 = as_type<float>(xq.y & 0xFFFF0000u);

                        const float4 wv0 = v41c_block_fp8_x4(w0_4, s0_b);
                        acc0 = metal::fma(xv0, wv0.x, acc0);
                        acc0 = metal::fma(xv1, wv0.y, acc0);
                        acc0 = metal::fma(xv2, wv0.z, acc0);
                        acc0 = metal::fma(xv3, wv0.w, acc0);

                        const float4 wv1 = v41c_block_fp8_x4(w1_4, s1_b);
                        acc1 = metal::fma(xv0, wv1.x, acc1);
                        acc1 = metal::fma(xv1, wv1.y, acc1);
                        acc1 = metal::fma(xv2, wv1.z, acc1);
                        acc1 = metal::fma(xv3, wv1.w, acc1);
                    }
                } else {
                    for (uint d = lane * 4u; d < D; d += 128u) {
                        const uint2 xq0 = *(const device uint2*)(x + x0_base + d);
                        const uint w0_4 = *(const device uint*)(w_codes + w0_base + d);
                        const uint g_idx = d >> 5;
                        const uchar s0_b = w_scales[s0_base + g_idx];
                        const float4 wv0 = v41c_block_fp8_x4(w0_4, s0_b);
                        acc0 = metal::fma(as_type<float>(xq0.x << 16), wv0.x, acc0);
                        acc0 = metal::fma(as_type<float>(xq0.x & 0xFFFF0000u), wv0.y, acc0);
                        acc0 = metal::fma(as_type<float>(xq0.y << 16), wv0.z, acc0);
                        acc0 = metal::fma(as_type<float>(xq0.y & 0xFFFF0000u), wv0.w, acc0);
                        if (has_r1) {
                            const uint2 xq1 = *(const device uint2*)(x + x1_base + d);
                            const uint w1_4 = *(const device uint*)(w_codes + w1_base + d);
                            const uchar s1_b = w_scales[s1_base + g_idx];
                            const float4 wv1 = v41c_block_fp8_x4(w1_4, s1_b);
                            acc1 = metal::fma(as_type<float>(xq1.x << 16), wv1.x, acc1);
                            acc1 = metal::fma(as_type<float>(xq1.x & 0xFFFF0000u), wv1.y, acc1);
                            acc1 = metal::fma(as_type<float>(xq1.y << 16), wv1.z, acc1);
                            acc1 = metal::fma(as_type<float>(xq1.y & 0xFFFF0000u), wv1.w, acc1);
                        }
                    }
                }
            } else {
                const uint d_vec = D & ~3u;
                if (same_group) {
                    for (uint d = lane * 4u; d < d_vec; d += 128u) {
                        const float xv0 = float(x[x0_base + d]);
                        const float xv1 = float(x[x0_base + d + 1u]);
                        const float xv2 = float(x[x0_base + d + 2u]);
                        const float xv3 = float(x[x0_base + d + 3u]);

                        acc0 = metal::fma(xv0, float(w[w0_base + d]), acc0);
                        acc0 = metal::fma(xv1, float(w[w0_base + d + 1u]), acc0);
                        acc0 = metal::fma(xv2, float(w[w0_base + d + 2u]), acc0);
                        acc0 = metal::fma(xv3, float(w[w0_base + d + 3u]), acc0);

                        acc1 = metal::fma(xv0, float(w[w1_base + d]), acc1);
                        acc1 = metal::fma(xv1, float(w[w1_base + d + 1u]), acc1);
                        acc1 = metal::fma(xv2, float(w[w1_base + d + 2u]), acc1);
                        acc1 = metal::fma(xv3, float(w[w1_base + d + 3u]), acc1);
                    }
                    for (uint d = d_vec + lane; d < D; d += 32u) {
                        const float xv = float(x[x0_base + d]);
                        acc0 = metal::fma(xv, float(w[w0_base + d]), acc0);
                        acc1 = metal::fma(xv, float(w[w1_base + d]), acc1);
                    }
                } else {
                    for (uint d = lane * 4u; d < d_vec; d += 128u) {
                        acc0 = metal::fma(float(x[x0_base + d]), float(w[w0_base + d]), acc0);
                        acc0 = metal::fma(float(x[x0_base + d + 1u]), float(w[w0_base + d + 1u]), acc0);
                        acc0 = metal::fma(float(x[x0_base + d + 2u]), float(w[w0_base + d + 2u]), acc0);
                        acc0 = metal::fma(float(x[x0_base + d + 3u]), float(w[w0_base + d + 3u]), acc0);
                        if (has_r1) {
                            acc1 = metal::fma(float(x[x1_base + d]), float(w[w1_base + d]), acc1);
                            acc1 = metal::fma(float(x[x1_base + d + 1u]), float(w[w1_base + d + 1u]), acc1);
                            acc1 = metal::fma(float(x[x1_base + d + 2u]), float(w[w1_base + d + 2u]), acc1);
                            acc1 = metal::fma(float(x[x1_base + d + 3u]), float(w[w1_base + d + 3u]), acc1);
                        }
                    }
                    for (uint d = d_vec + lane; d < D; d += 32u) {
                        acc0 = metal::fma(float(x[x0_base + d]), float(w[w0_base + d]), acc0);
                        if (has_r1) {
                            acc1 = metal::fma(float(x[x1_base + d]), float(w[w1_base + d]), acc1);
                        }
                    }
                }
            }

            const float s0 = simd_sum(acc0);
            const float s1 = simd_sum(acc1);
            if (lane == 0u) {
                out[t * total_rows + r_base] = T_OUT(s0);
                if (has_r1) {
                    out[t * total_rows + r_base + 1u] = T_OUT(s1);
                }
            }
            """

    // MARK: - The chain's own kernels

    static func rmsNormName(_ input: String, _ weight: String, output: String = "bfloat")
        -> String
    {
        "v41c_rms_norm_\(input)_\(weight)" + (output == "bfloat" ? "" : "_\(output)")
    }
    static func routerName(_ bias: String) -> String { "v41c_router_scores_\(bias)" }
    static func indexScoresName(rounding: Bool = true) -> String {
        rounding ? "v41c_index_scores" : "v41c_index_scores_float"
    }
    static func engramGateName(_ weight: String, output: String = "bfloat") -> String {
        "v41c_engram_gate_\(weight)" + (output == "bfloat" ? "" : "_\(output)")
    }
    static func engramMulWeightsName(_ query: String, _ key: String) -> String {
        "v41c_engram_mul_weights_\(query)_\(key)"
    }
    static func compressorName(output: String = "bfloat") -> String {
        "v41c_compressor_step" + (output == "bfloat" ? "" : "_\(output)")
    }

    /// Simdgroups per threadgroup for the head-tiled `simdgroup_matrix<float, 8, 8>`
    /// decode MLA kernel at `headDimension`, or nil when `headDimension` is outside
    /// the supported range (`32...512`, multiple of 32).
    static func matrixMLASimdgroups(headDimension: Int) -> Int? {
        guard (32...512).contains(headDimension), headDimension.isMultiple(of: 32) else {
            return nil
        }
        return (headDimension >= 256 && headDimension.isMultiple(of: 64)) ? 8 : 4
    }

    static func matrixMLAName(
        input: String = "bfloat", headBlocks: Int = 1, headDimension: Int, simdgroups: Int
    ) -> String {
        "v41c_mla_matrix_decode_\(input)_hb\(headBlocks)_d\(headDimension)_sg\(simdgroups)"
    }

    static let matrixMLASplitReduceName = "v41c_mla_splitk_reduce"

    /// Every one-row reduction of the chain's own kernels uses this many
    /// threads.
    static let reductionThreads = 256

    static let ownSource = """
        // Elements `0..<n` of a Block-FP8 weight as `v41c_block_fp8` reads them.
        [[kernel]] void v41c_block_fp8_decode(
            const device uchar* codes [[buffer(0)]], const device uchar* scales [[buffer(1)]],
            device bfloat* out [[buffer(2)]], constant uint& n [[buffer(3)]],
            uint i [[thread_position_in_grid]]) {
            if (i >= n) return;
            const v41c_block_fp8 w{codes, scales};
            out[i] = w[i];
        }

        // One row of `n` a threadgroup: out = bf16(float(w) * (x * rsqrt(sum(x^2) * inv_n + eps))),
        // x rounded to bfloat16 first when ROUND (the operator's input is the
        // bfloat16 cast of a float32 product). MLX's `mean` multiplies the sum
        // by the reciprocal of the count, as `inv_n` does here.
        template <typename TI, typename TW, typename TO>
        [[kernel]] void v41c_rms_norm(
            const device TI* x [[buffer(0)]], const device TW* w [[buffer(1)]],
            device TO* out [[buffer(2)]], constant uint& n [[buffer(3)]],
            constant float& inv_n [[buffer(4)]], constant float& eps [[buffer(5)]],
            uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
            uint threads [[threads_per_threadgroup]]) {
            threadgroup float partial[32];
            x += row * n;
            out += row * n;
            float acc = 0.0f;
            for (uint i = tid; i < n; i += threads) {
                const float v = float(bfloat(x[i]));
                acc = metal::fma(v, v, acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) partial[sg] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = 0.0f;
            for (uint i = 0; i < (threads + 31u) / 32u; ++i) total += partial[i];
            const float inv = metal::precise::rsqrt(total * inv_n + eps);
            for (uint i = tid; i < n; i += threads) {
                const float v = float(bfloat(x[i]));
                out[i] = TO(float(w[i]) * (v * inv));
            }
        }

        // MLX's `log1p` (`mlx/backend/metal/kernels/utils.h`).
        inline float v41c_log1p(float x) {
            const float xp1 = 1.0f + x;
            if (xp1 == FLT_MAX) return FLT_MAX;
            if (xp1 == 1.0f) return x;
            return x * (metal::log(xp1) / (xp1 - 1.0f));
        }

        // `DeepSeekV41Router.sqrtSoftplus` and the biased ranking score.
        template <typename TB>
        [[kernel]] void v41c_router_scores(
            const device float* logits [[buffer(0)]], const device TB* bias [[buffer(1)]],
            device float* scores [[buffer(2)]], device float* ranked [[buffer(3)]],
            constant uint& n [[buffer(4)]], constant float& threshold [[buffer(5)]],
            uint i [[thread_position_in_grid]]) {
            if (i >= n) return;
            const float v = logits[i];
            const float below = v41c_log1p(metal::exp(metal::min(v, threshold)));
            const float s = metal::sqrt(v > threshold ? v : below);
            scores[i] = s;
            ranked[i] = s + float(bias[i]);
        }

        // Bit-exact GPU port of `DeepSeekV41Router.selectToken`:
        // 1 simdgroup (32 threads) selects the top-`k` (`1 <= k <= 16`) experts
        // from `ranked[0..<expert_count]` in descending value order with
        // ascending expert-ID tie-breaking, sums `scores[chosen[0..<k]]` in
        // exact sequential float32 order, divides by `denominator + norm_eps`
        // when `normalize != 0 && k > 1`, and multiplies by `route_scale`.
        // Sets sticky `out_status[0]` bits on non-finite input (`1u`) or
        // invalid normalization divisor (`2u`) and writes safe zeroed outputs.
        [[kernel]] void v41c_router_topk_select(
            const device float* scores [[buffer(0)]],
            const device float* ranked [[buffer(1)]],
            device uint* out_ids [[buffer(2)]],
            device float* out_weights [[buffer(3)]],
            device uint* out_status [[buffer(4)]],
            constant uint& expert_count [[buffer(5)]],
            constant uint& k [[buffer(6)]],
            constant uint& normalize [[buffer(7)]],
            constant float& route_scale [[buffer(8)]],
            constant float& norm_eps [[buffer(9)]],
            uint lane [[thread_index_in_simdgroup]]) {
            if (k == 0u || k > 16u || k > expert_count) {
                if (lane == 0u) out_status[0] |= 2u;
                return;
            }
            uint nf = 0u;
            for (uint e = lane; e < expert_count; e += 32u) {
                if (!isfinite(scores[e]) || !isfinite(ranked[e])) {
                    nf = 1u;
                }
            }
            if (simd_any(nf != 0u)) {
                if (lane == 0u) {
                    out_status[0] |= 1u;
                    for (uint s = 0u; s < k; ++s) {
                        out_ids[s] = 0u;
                        out_weights[s] = 0.0f;
                    }
                }
                return;
            }

            uint chosen[16];
            for (uint s = 0u; s < k; ++s) {
                float best_v = -INFINITY;
                uint best_id = 0xFFFFFFFFu;
                for (uint e = lane; e < expert_count; e += 32u) {
                    bool already = false;
                    for (uint prev = 0u; prev < s; ++prev) {
                        if (chosen[prev] == e) {
                            already = true;
                            break;
                        }
                    }
                    if (already) continue;
                    const float v = ranked[e];
                    if (v > best_v || (v == best_v && e < best_id)) {
                        best_v = v;
                        best_id = e;
                    }
                }
                for (uint offset = 16u; offset > 0u; offset >>= 1) {
                    const float ov = simd_shuffle_down(best_v, offset);
                    const uint oi = simd_shuffle_down(best_id, offset);
                    if (ov > best_v || (ov == best_v && oi < best_id)) {
                        best_v = ov;
                        best_id = oi;
                    }
                }
                chosen[s] = simd_broadcast_first(best_id);
            }

            if (lane == 0u) {
                float denominator = 0.0f;
                for (uint s = 0u; s < k; ++s) {
                    denominator += scores[chosen[s]];
                }
                float divisor = 1.0f;
                const bool do_norm = (normalize != 0u && k > 1u);
                if (do_norm) {
                    divisor = denominator + norm_eps;
                    if (!isfinite(divisor) || !(divisor > 0.0f)) {
                        out_status[0] |= 2u;
                        for (uint s = 0u; s < k; ++s) {
                            out_ids[s] = 0u;
                            out_weights[s] = 0.0f;
                        }
                        return;
                    }
                }
                for (uint s = 0u; s < k; ++s) {
                    const uint id = chosen[s];
                    out_ids[s] = id;
                    float w = scores[id];
                    if (do_norm) {
                        const uint wb = as_type<uint>(w);
                        const uint wexp = wb & 0x7F800000u;
                        const uint wmant = wb & 0x007FFFFFu;
                        if (wexp == 0u && wmant != 0u) {
                            // Avoid Apple GPU FTZ on subnormal numerator:
                            // scale both numerator and divisor by exact 2^24.
                            if (divisor < 0x1p+100f) {
                                float w_scaled = float(wmant) * 0x1p-125f;
                                if ((wb & 0x80000000u) != 0u) w_scaled = -w_scaled;
                                w = metal::precise::divide(w_scaled, divisor * 0x1p+24f);
                            } else {
                                w = 0.0f;
                            }
                        } else {
                            w = metal::precise::divide(w, divisor);
                        }
                    }
                    out_weights[s] = w * route_scale;
                }
            }
        }

        // Copies `count` 16-bit values.
        // Packs one `[dim]` bfloat16 window row into `dst + dst_row * (dim + dim / 32)`
        // using bit-exact FP8 E4M3FN + E8M0 block-32 quantization (`528 B/row` for 512).
        [[kernel]] void v41c_pack_window_row(
            const device bfloat* x [[buffer(0)]], device uchar* dst [[buffer(1)]],
            constant uint& dst_row [[buffer(2)]], constant uint& dim [[buffer(3)]],
            uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint3 tgpig [[threadgroup_position_in_grid]]) {
            const uint blocks_per_row = dim >> 5;
            const uint b = tgpig.y * 4u + sg;
            if (b >= blocks_per_row) return;
            const uint idx = b * 32u + lane;
            const ulong row_bytes = ulong(dim + blocks_per_row);
            device uchar* row_ptr = dst + ulong(dst_row) * row_bytes;

            const float xf = float(x[idx]);
            if (simd_any(isnan(xf) || isinf(xf))) {
                row_ptr[idx] = 0x7Fu;
                if (lane == 0u) row_ptr[dim + b] = 0xFFu;
                return;
            }
            const float amax = simd_max(metal::abs(xf));
            const float floored = (amax > 1e-4f) ? amax : 1e-4f;
            const uint fbits = as_type<uint>(floored);
            const uint fexp = (fbits >> 23) & 0xFFu;
            const uint fmant = fbits & 0x007FFFFFu;
            const uint scale_exp = fexp - ((fmant > 0x00600000u) ? 7u : 8u);
            const float inv_scale = as_type<float>((254u - scale_exp) << 23);

            const float norm = xf * inv_scale;
            const float mag = metal::min(metal::abs(norm), 448.0f);
            float q_mag = v41_round_e4m3_rne_nonneg(mag);
            q_mag = metal::min(q_mag, 448.0f);
            row_ptr[idx] = v41_encode_e4m3_nonneg(q_mag) | ((xf < 0.0f) ? 0x80u : 0u);
            if (lane == 0u) row_ptr[dim + b] = uchar(scale_exp);
        }

        // Unpacks `rows` packed FP8 E4M3FN + E8M0 block-32 window rows into
        // `[rows, dim]` bfloat16.
        [[kernel]] void v41c_unpack_window_fp8_32(
            const device uchar* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
            constant uint& dim [[buffer(2)]], constant uint& rows [[buffer(3)]],
            uint2 gid [[thread_position_in_grid]]) {
            if (gid.x >= dim || gid.y >= rows) return;
            const uint b = gid.x >> 5;
            const ulong row_bytes = ulong(dim + (dim >> 5));
            const device uchar* row_ptr = src + ulong(gid.y) * row_bytes;
            const uchar s = row_ptr[dim + b];
            const uchar code = row_ptr[gid.x];
            if (s == 0xFFu || (code & 0x7Fu) == 0x7Fu) {
                dst[gid.y * dim + gid.x] = bfloat(NAN);
                return;
            }
            const float scale = as_type<float>(uint(s) << 23);
            const float q_mag = v41_decode_e4m3_nonneg(code & 0x7Fu);
            const float sgn = (code & 0x80u) ? -1.0f : 1.0f;
            dst[gid.y * dim + gid.x] = bfloat(sgn * q_mag * scale);
        }

        // Packs one `[dim]` bfloat16 compressed-KV row into `dst + dst_row * (dim/2 + dim/16)`
        // using bit-exact FP4 E2M1 + E4M3FN block-16 quantization (`288 B/row` for 512).
        [[kernel]] void v41c_pack_compressed_row(
            const device bfloat* x [[buffer(0)]], device uchar* dst [[buffer(1)]],
            constant uint& dst_row [[buffer(2)]], constant uint& dim [[buffer(3)]],
            uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint3 tgpig [[threadgroup_position_in_grid]]) {
            const uint half_idx = lane >> 4;
            const uint sublane = lane & 15u;
            const uint blocks_per_row = dim >> 4;
            const uint b = (tgpig.y * 4u + sg) * 2u + half_idx;
            const bool valid = (b < blocks_per_row);
            const uint idx = valid ? (b * 16u + sublane) : 0u;

            const float xf = valid ? float(x[idx]) : 0.0f;
            int nf = (valid && (isnan(xf) || isinf(xf))) ? 1 : 0;
            nf |= simd_shuffle_xor(nf, 8u);
            nf |= simd_shuffle_xor(nf, 4u);
            nf |= simd_shuffle_xor(nf, 2u);
            nf |= simd_shuffle_xor(nf, 1u);

            float amax = metal::abs(xf);
            amax = metal::max(amax, simd_shuffle_xor(amax, 8u));
            amax = metal::max(amax, simd_shuffle_xor(amax, 4u));
            amax = metal::max(amax, simd_shuffle_xor(amax, 2u));
            amax = metal::max(amax, simd_shuffle_xor(amax, 1u));

            const float floored = (amax > 0.01171875f) ? amax : 0.01171875f;
            const float ratio = metal::precise::divide(floored, 6.0f);
            const float scale = metal::min(v41_round_e4m3_rne_nonneg(ratio), 448.0f);
            const float norm = metal::precise::divide(xf, scale);
            const float mag = metal::min(metal::abs(norm), 6.0f);
            const uint nib = v41_encode_e2m1_mag(mag) | ((xf < 0.0f) ? 8u : 0u);
            const uint partner = simd_shuffle_xor(nib, 1u);

            if (!valid) return;
            const ulong row_bytes = ulong((dim >> 1) + blocks_per_row);
            device uchar* row_ptr = dst + ulong(dst_row) * row_bytes;
            if (nf != 0) {
                if ((sublane & 1u) == 0u) row_ptr[b * 8u + (sublane >> 1)] = 0u;
                if (sublane == 0u) row_ptr[(dim >> 1) + b] = 0x7Fu;
                return;
            }
            if ((sublane & 1u) == 0u) {
                row_ptr[b * 8u + (sublane >> 1)] = uchar((nib & 0xFu) | ((partner & 0xFu) << 4));
            }
            if (sublane == 0u) {
                row_ptr[(dim >> 1) + b] = v41_encode_e4m3_nonneg(scale);
            }
        }

        // Packs one `[dim]` bfloat16 index-key row into `dst + dst_row * (dim/2 + dim/32)`
        // using bit-exact FP4 E2M1 + E8M0 block-32 quantization (`68 B/row` for 128).
        [[kernel]] void v41c_pack_index_key_row(
            const device bfloat* x [[buffer(0)]], device uchar* dst [[buffer(1)]],
            constant uint& dst_row [[buffer(2)]], constant uint& dim [[buffer(3)]],
            uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint3 tgpig [[threadgroup_position_in_grid]]) {
            const uint blocks_per_row = dim >> 5;
            const uint b = tgpig.y * 4u + sg;
            if (b >= blocks_per_row) return;
            const uint idx = b * 32u + lane;
            const ulong row_bytes = ulong((dim >> 1) + blocks_per_row);
            device uchar* row_ptr = dst + ulong(dst_row) * row_bytes;

            const float xf = float(x[idx]);
            if (simd_any(isnan(xf) || isinf(xf))) {
                if ((lane & 1u) == 0u) row_ptr[b * 16u + (lane >> 1)] = 0u;
                if (lane == 0u) row_ptr[(dim >> 1) + b] = 0xFFu;
                return;
            }
            const float amax = simd_max(metal::abs(xf));
            const float min_amax = as_type<float>(0x01C00000u);
            const float floored = (amax > min_amax) ? amax : min_amax;
            const uint fbits = as_type<uint>(floored);
            const uint fexp = (fbits >> 23) & 0xFFu;
            const uint fmant = fbits & 0x007FFFFFu;
            const uint scale_exp = fexp - ((fmant > 0x00400000u) ? 1u : 2u);
            const float inv_scale = as_type<float>((254u - scale_exp) << 23);

            const float norm = xf * inv_scale;
            const float mag = metal::min(metal::abs(norm), 6.0f);
            const uint nib = v41_encode_e2m1_mag(mag) | ((xf < 0.0f) ? 8u : 0u);
            const uint partner = simd_shuffle_xor(nib, 1u);
            if ((lane & 1u) == 0u) {
                row_ptr[b * 16u + (lane >> 1)] = uchar((nib & 0xFu) | ((partner & 0xFu) << 4));
            }
            if (lane == 0u) {
                row_ptr[(dim >> 1) + b] = uchar(scale_exp);
            }
        }

        // Gathers packed FP4 E2M1 + E4M3FN block-16 rows `rows[j]` from `src`
        // (`width/2 + width/16` B/row) and unpacks on the fly to row `j` of
        // `dst` (`width` bfloat16 values a row).
        [[kernel]] void v41c_gather_fp4_e4m3_16(
            const device uchar* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
            const device int* rows [[buffer(2)]], constant uint& width [[buffer(3)]],
            constant uint& count [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
            if (gid.x >= width || gid.y >= count) return;
            const ulong row_bytes = ulong((width >> 1) + (width >> 4));
            const device uchar* row_ptr = src + ulong(uint(rows[gid.y])) * row_bytes;
            const uchar sb = row_ptr[(width >> 1) + (gid.x >> 4)];
            if (sb == 0x7Fu) {
                dst[gid.y * width + gid.x] = bfloat(NAN);
                return;
            }
            const float scale = v41_decode_e4m3_nonneg(sb & 0x7Fu);
            const uchar byte_val = row_ptr[gid.x >> 1];
            const uint nib = (gid.x & 1u) ? (uint(byte_val) >> 4) : (uint(byte_val) & 0xFu);
            const float q_mag = v41_decode_e2m1_mag(nib);
            const float sgn = (nib & 8u) ? -1.0f : 1.0f;
            dst[gid.y * width + gid.x] = bfloat(sgn * q_mag * scale);
        }

        [[kernel]] void v41c_cast_f32_bf16(
            const device float* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
            constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
            if (i < count) dst[i] = bfloat(src[i]);
        }

        // `(routed + shared).asType(bfloat16)`: the routed sum in float32 and
        // the shared expert's bfloat16 output widened, as the MLX path adds them.
        [[kernel]] void v41c_moe_combine(
            const device float* routed [[buffer(0)]], const device bfloat* shared [[buffer(1)]],
            device bfloat* out [[buffer(2)]], constant uint& count [[buffer(3)]],
            uint i [[thread_position_in_grid]]) {
            if (i < count) out[i] = bfloat(routed[i] + float(shared[i]));
        }

        // A ratio-r compressor's decode step: the token's values and scores go
        // into slot `slot` of the carried state; when `pool` is set, the
        // group's softmax over the slots, per channel, weights the values and
        // the pooled row is rounded to bfloat16 (the RMS norm follows).
        template <typename TO>
        [[kernel]] void v41c_compressor_step(
            const device float* values [[buffer(0)]], const device float* scores [[buffer(1)]],
            device float* state_values [[buffer(2)]], device float* state_scores [[buffer(3)]],
            device TO* pooled [[buffer(4)]], constant uint& width [[buffer(5)]],
            constant uint& ratio [[buffer(6)]], constant uint& slot [[buffer(7)]],
            constant uint& pool [[buffer(8)]], uint c [[thread_position_in_grid]]) {
            if (c >= width) return;
            state_values[slot * width + c] = values[c];
            state_scores[slot * width + c] = scores[c];
            if (pool == 0u) return;
            float m = -INFINITY;
            for (uint r = 0; r < ratio; ++r) m = metal::max(m, state_scores[r * width + c]);
            float denominator = 0.0f;
            for (uint r = 0; r < ratio; ++r) {
                denominator += metal::precise::exp(state_scores[r * width + c] - m);
            }
            float sum = 0.0f;
            for (uint r = 0; r < ratio; ++r) {
                const float weight = metal::precise::exp(state_scores[r * width + c] - m)
                    / denominator;
                sum += state_values[r * width + c] * weight;
            }
            pooled[c] = TO(sum);
        }

        // The indexer's scores for one query against packed `FP4 E2M1 + E8M0`
        // block-32 `keys` rows (`dim/2 + dim/32` B/row, `68 B/row` for 128),
        // decoding each key element to its exact bfloat16 value in registers
        // once per key before accumulating across heads with the reference's
        // roundings. One simdgroup a key.
        inline float v41c_round(float x, bool round) { return round ? float(bfloat(x)) : x; }

        template <bool ROUND>
        [[kernel]] void v41c_index_scores(
            const device bfloat* queries [[buffer(0)]], const device uchar* keys [[buffer(1)]],
            const device float* head_logits [[buffer(2)]], device float* scores [[buffer(3)]],
            constant uint& heads [[buffer(4)]], constant uint& dim [[buffer(5)]],
            constant uint& count [[buffer(6)]], constant float& scale [[buffer(7)]],
            uint key [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
            if (key >= count) return;
            const ulong row_bytes = ulong((dim >> 1) + (dim >> 5));
            const device uchar* row_ptr = keys + ulong(key) * row_bytes;
            const device uchar* scale_ptr = row_ptr + (dim >> 1);
            float k_reg[16];
            const bool cached = (dim <= 512u);
            if (cached) {
                uint slot = 0u;
                for (uint d = lane; d < dim; d += 32u) {
                    const uchar s = scale_ptr[d >> 5];
                    if (s == 0xFFu) {
                        k_reg[slot++] = NAN;
                    } else {
                        const float sc = as_type<float>(uint(s) << 23);
                        const uchar byte_val = row_ptr[d >> 1];
                        const uint nib = (d & 1u) ? (uint(byte_val) >> 4) : (uint(byte_val) & 0xFu);
                        const float q_mag = v41_decode_e2m1_mag(nib);
                        const float sgn = (nib & 8u) ? -1.0f : 1.0f;
                        k_reg[slot++] = float(bfloat(sgn * q_mag * sc));
                    }
                }
            }
            float total = 0.0f;
            for (uint h = 0; h < heads; ++h) {
                float acc = 0.0f;
                if (cached) {
                    uint slot = 0u;
                    for (uint d = lane; d < dim; d += 32u) {
                        acc = metal::fma(float(queries[h * dim + d]), k_reg[slot++], acc);
                    }
                } else {
                    for (uint d = lane; d < dim; d += 32u) {
                        const uchar s = scale_ptr[d >> 5];
                        float kv;
                        if (s == 0xFFu) {
                            kv = NAN;
                        } else {
                            const float sc = as_type<float>(uint(s) << 23);
                            const uchar byte_val = row_ptr[d >> 1];
                            const uint nib = (d & 1u) ? (uint(byte_val) >> 4) : (uint(byte_val) & 0xFu);
                            const float q_mag = v41_decode_e2m1_mag(nib);
                            const float sgn = (nib & 8u) ? -1.0f : 1.0f;
                            kv = float(bfloat(sgn * q_mag * sc));
                        }
                        acc = metal::fma(float(queries[h * dim + d]), kv, acc);
                    }
                }
                acc = simd_sum(acc);
                const float raw = v41c_round(acc, ROUND);
                const float rectified = metal::max(raw, 0.0f);
                const float scaled =
                    v41c_round(v41c_round(head_logits[h], ROUND) * scale, ROUND);
                total += v41c_round(rectified * scaled, ROUND);
            }
            if (lane == 0u) scores[key] = v41c_round(total, ROUND);
        }

        // An E4M3 code and an E8M0 scale per 32 values to bfloat16, as MLX's
        // `.mxfp8` dequantization gives them (exact).
        [[kernel]] void v41c_engram_dequant(
            const device uchar* codes [[buffer(0)]], const device uchar* exponents [[buffer(1)]],
            device float* out [[buffer(2)]], constant uint& count [[buffer(3)]],
            uint i [[thread_position_in_grid]]) {
            if (i >= count) return;
            const uchar code = codes[i];
            const uint e = (code >> 3) & 0xFu;
            const uint m = code & 0x7u;
            float magnitude = e == 0u ? float(m) * 0.001953125f
                : metal::ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
            const float value = (code & 0x80u) ? -magnitude : magnitude;
            const int scale = int(exponents[i / 32u]) - 127;
            out[i] = float(bfloat(metal::ldexp(value, scale)));
        }

        // Engram's gate for stream `m` (one threadgroup a stream): the two RMS
        // terms, the dot against the key, the signed square root's sigmoid,
        // and h + gate * value rounded to bfloat16.
        template <typename TW, typename TO>
        [[kernel]] void v41c_engram_gate(
            const device bfloat* h [[buffer(0)]], const device bfloat* kv [[buffer(1)]],
            const device TW* weight [[buffer(2)]], device TO* out [[buffer(3)]],
            constant uint& dim [[buffer(4)]], constant uint& weight_stride [[buffer(5)]],
            constant float& eps [[buffer(6)]], constant float& inv_dim [[buffer(7)]],
            constant float& inv_sqrt_dim [[buffer(8)]], constant uint& value_offset [[buffer(9)]],
            uint m [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
            uint threads [[threads_per_threadgroup]]) {
            threadgroup float partial[3][32];
            threadgroup float gate_shared;
            const device bfloat* hm = h + m * dim;
            const device bfloat* key = kv + m * dim;
            const device TW* w = weight + m * weight_stride;
            float hh = 0.0f, kk = 0.0f, dot = 0.0f;
            for (uint i = tid; i < dim; i += threads) {
                const float hv = float(hm[i]);
                const float kv_ = float(key[i]);
                hh = metal::fma(hv, hv, hh);
                kk = metal::fma(kv_, kv_, kk);
                dot += (hv * float(w[i])) * kv_;
            }
            hh = simd_sum(hh); kk = simd_sum(kk); dot = simd_sum(dot);
            if (lane == 0u) { partial[0][sg] = hh; partial[1][sg] = kk; partial[2][sg] = dot; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float a = 0.0f, b = 0.0f, d = 0.0f;
                for (uint i = 0; i < (threads + 31u) / 32u; ++i) {
                    a += partial[0][i]; b += partial[1][i]; d += partial[2][i];
                }
                const float inverse = metal::precise::rsqrt(a * inv_dim + eps)
                    * metal::precise::rsqrt(b * inv_dim + eps);
                const float x = (d * inverse) * inv_sqrt_dim;
                const float magnitude = metal::sqrt(metal::max(metal::abs(x), 1e-6f));
                const float signed_ = (as_type<uint>(x) & 0x80000000u) ? -magnitude : magnitude;
                gate_shared = 1.0f / (1.0f + metal::precise::exp(-signed_));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float gate = gate_shared;
            for (uint i = tid; i < dim; i += threads) {
                out[m * dim + i] = TO(float(hm[i]) + gate * float(kv[value_offset + i]));
            }
        }

        // Exact elementwise float32 product of Engram's `q_weight` and `k_weight`.
        template <typename TQ, typename TK>
        [[kernel]] void v41c_engram_mul_weights(
            const device TQ* q [[buffer(0)]], const device TK* k [[buffer(1)]],
            device float* out [[buffer(2)]], constant uint& count [[buffer(3)]],
            uint i [[thread_position_in_grid]]) {
            if (i < count) out[i] = float(q[i]) * float(k[i]);
        }

        // Two-stage deterministic GPU argmax over `[count]` float32 logits:
        // lower index wins on ties, and any non-finite logit sets `out[1] = 1`
        // so the host rejects non-finite logits identically to `greedyToken(in:)`.
        [[kernel]] void v41c_argmax_stage1(
            const device float* logits [[buffer(0)]],
            device float* partial_val [[buffer(1)]],
            device uint* partial_idx [[buffer(2)]],
            device uint* partial_nf [[buffer(3)]],
            constant uint& count [[buffer(4)]],
            constant uint& num_tgs [[buffer(5)]],
            uint tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]]) {
            float best_v = -INFINITY;
            uint best_i = 0xFFFFFFFFu;
            uint nf = 0u;
            const uint stride = num_tgs * 256u;
            for (uint i = tg * 256u + tid; i < count; i += stride) {
                const float v = logits[i];
                if (!isfinite(v)) {
                    nf = 1u;
                } else if (v > best_v || (v == best_v && i < best_i)) {
                    best_v = v;
                    best_i = i;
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

        [[kernel]] void v41c_argmax_stage2(
            const device float* partial_val [[buffer(0)]],
            const device uint* partial_idx [[buffer(1)]],
            const device uint* partial_nf [[buffer(2)]],
            device uint* out [[buffer(3)]],
            constant uint& num_tgs [[buffer(4)]],
            uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]]) {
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
                out[0] = fi;
                out[1] = fnf;
            }
        }

        // Fills `out[0..<count]` with `0, 1, ..., count - 1`.
        [[kernel]] void v41c_iota(
            device int* out [[buffer(0)]], constant uint& count [[buffer(1)]],
            uint i [[thread_position_in_grid]]) {
            if (i < count) out[i] = int(i);
        }

        [[kernel]] void v41c_zero_bytes(
            device uchar* out [[buffer(0)]], constant uint& count [[buffer(1)]],
            uint i [[thread_position_in_grid]]) {
            if (i < count) out[i] = 0u;
        }

        // Order-preserving float32 -> uint32 key matching `DeepSeekV41Indexer.topBlocks`:
        // NaN maps to 0 (below -inf), -0.0 canonicalizes to +0.0, larger key = higher score.
        inline uint v41c_score_key(float v) {
            if (isnan(v)) return 0u;
            uint b = as_type<uint>(v);
            if (b == 0x80000000u) b = 0u;
            return (b & 0x80000000u) ? (~b) : (b | 0x80000000u);
        }

        // 256-thread exclusive prefix sum across 8 simdgroups.
        inline uint v41c_tg_prefix_exclusive_sum(
            uint val, uint lane, uint sg,
            threadgroup uint* sg_totals, thread uint& out_total) {
            const uint local_prefix = simd_prefix_exclusive_sum(val);
            const uint sg_sum = simd_sum(val);
            if (lane == 0u) sg_totals[sg] = sg_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint sg_offset = 0u;
            uint total = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                const uint v = sg_totals[s];
                if (s < sg) sg_offset += v;
                total += v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            out_total = total;
            return sg_offset + local_prefix;
        }

        // Candidate block scores: max over each `block_size` window, pinning `newest_block` to +inf.
        [[kernel]] void v41c_candidate_block_scores(
            const device float* scores [[buffer(0)]],
            device float* block_scores [[buffer(1)]],
            constant uint& n [[buffer(2)]],
            constant uint& block_size [[buffer(3)]],
            constant uint& blocks [[buffer(4)]],
            constant uint& newest_block [[buffer(5)]],
            uint b [[thread_position_in_grid]]) {
            if (b >= blocks) return;
            if (b == newest_block) {
                block_scores[b] = INFINITY;
                return;
            }
            const uint start = b * block_size;
            const uint end = metal::min(start + block_size, n);
            float best = -INFINITY;
            for (uint p = start; p < end; ++p) {
                best = metal::max(best, scores[p]);
            }
            block_scores[b] = best;
        }

        // When `blocks <= candidateTopKBlocks`, every block with `score > -inf` is admitted.
        [[kernel]] void v41c_candidate_mask_from_all(
            const device float* block_scores [[buffer(0)]],
            device uchar* mask [[buffer(1)]],
            constant uint& n [[buffer(2)]],
            constant uint& block_size [[buffer(3)]],
            uint i [[thread_position_in_grid]]) {
            if (i >= n) return;
            const uint b = i / block_size;
            mask[i] = (block_scores[b] > -INFINITY) ? 1u : 0u;
        }

        // Scatters selected candidate blocks with `block_scores[b] > -inf` into byte mask.
        [[kernel]] void v41c_candidate_mask_scatter(
            const device int* selected_blocks [[buffer(0)]],
            const device float* block_scores [[buffer(1)]],
            device uchar* mask [[buffer(2)]],
            constant uint& keep_count [[buffer(3)]],
            constant uint& block_size [[buffer(4)]],
            constant uint& n [[buffer(5)]],
            uint i [[thread_position_in_grid]]) {
            if (i >= keep_count) return;
            const uint b = uint(selected_blocks[i]);
            if (!(block_scores[b] > -INFINITY)) return;
            const uint start = b * block_size;
            const uint end = metal::min(start + block_size, n);
            for (uint p = start; p < end; ++p) {
                mask[p] = 1u;
            }
        }

        // Clears the 65,536-bin uint32 histogram.
        [[kernel]] void v41c_radix_clear(
            device uint* hist [[buffer(0)]],
            uint i [[thread_position_in_grid]]) {
            if (i < 65536u) hist[i] = 0u;
        }

        // Pass 1: high 16-bit histogram over `scores[0..<n]` (dispatched as full 256-thread TGs).
        [[kernel]] void v41c_radix_hist_hi(
            const device float* scores [[buffer(0)]],
            const device uchar* mask [[buffer(1)]],
            device atomic_uint* hist [[buffer(2)]],
            constant uint& n [[buffer(3)]],
            constant uint& use_mask [[buffer(4)]],
            uint i [[thread_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]]) {
            const bool active = (i < n);
            uint bin = 0u;
            if (active) {
                const float v = (use_mask != 0u && mask[i] == 0u) ? -INFINITY : scores[i];
                bin = v41c_score_key(v) >> 16;
            }
            const uint first_bin = simd_broadcast_first(bin);
            if (simd_all(active) && simd_all(bin == first_bin)) {
                if (lane == 0u) {
                    atomic_fetch_add_explicit(&hist[first_bin], 32u, memory_order_relaxed);
                }
            } else if (active) {
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }

        // Pass 1 descending scan (1 TG of 256 threads): writes `pivotHi`, `gtHiCount`, `need`.
        [[kernel]] void v41c_radix_find_hi(
            const device uint* hist [[buffer(0)]],
            device uint* state [[buffer(1)]],
            constant uint& k [[buffer(2)]],
            uint tid [[thread_index_in_threadgroup]]) {
            threadgroup uint tg_sums[256];
            threadgroup uint tg_chosen;
            threadgroup uint tg_prefix;
            uint sum = 0u;
            const uint u_base = tid * 256u;
            for (uint j = 0u; j < 256u; ++j) {
                sum += hist[65535u - (u_base + j)];
            }
            tg_sums[tid] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint prefix = 0u;
                uint chosen = 255u;
                for (uint c = 0u; c < 256u; ++c) {
                    const uint sc = tg_sums[c];
                    if (prefix + sc >= k) {
                        chosen = c;
                        break;
                    }
                    prefix += sc;
                }
                tg_chosen = chosen;
                tg_prefix = prefix;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint chosen_base = tg_chosen * 256u;
            tg_sums[tid] = hist[65535u - (chosen_base + tid)];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint running = tg_prefix;
                uint pivot_u = chosen_base + 255u;
                for (uint j = 0u; j < 256u; ++j) {
                    const uint c = tg_sums[j];
                    if (running + c >= k) {
                        pivot_u = chosen_base + j;
                        break;
                    }
                    running += c;
                }
                const uint pivot_hi = 65535u - pivot_u;
                state[0] = pivot_hi;
                state[1] = running;
                state[2] = k - running;
            }
        }

        // Pass 2: low 16-bit histogram for elements whose high 16 bits equal `state[0]`.
        [[kernel]] void v41c_radix_hist_lo(
            const device float* scores [[buffer(0)]],
            const device uchar* mask [[buffer(1)]],
            const device uint* state [[buffer(2)]],
            device atomic_uint* hist [[buffer(3)]],
            constant uint& n [[buffer(4)]],
            constant uint& use_mask [[buffer(5)]],
            uint i [[thread_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]]) {
            const uint pivot_hi = state[0];
            const bool active = (i < n);
            bool match = false;
            uint lo = 0u;
            if (active) {
                const float v = (use_mask != 0u && mask[i] == 0u) ? -INFINITY : scores[i];
                const uint key = v41c_score_key(v);
                match = ((key >> 16) == pivot_hi);
                lo = key & 0xFFFFu;
            }
            const uint first_lo = simd_broadcast_first(lo);
            if (simd_all(match) && simd_all(lo == first_lo)) {
                if (lane == 0u) {
                    atomic_fetch_add_explicit(&hist[first_lo], 32u, memory_order_relaxed);
                }
            } else if (match) {
                atomic_fetch_add_explicit(&hist[lo], 1u, memory_order_relaxed);
            }
        }

        // Pass 2 descending scan (1 TG of 256 threads): writes `pivotKey = state[3]`, `eqQuota = state[4]`.
        [[kernel]] void v41c_radix_find_lo(
            const device uint* hist [[buffer(0)]],
            device uint* state [[buffer(1)]],
            uint tid [[thread_index_in_threadgroup]]) {
            threadgroup uint tg_sums[256];
            threadgroup uint tg_chosen;
            threadgroup uint tg_prefix;
            const uint need = state[2];
            uint sum = 0u;
            const uint u_base = tid * 256u;
            for (uint j = 0u; j < 256u; ++j) {
                sum += hist[65535u - (u_base + j)];
            }
            tg_sums[tid] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint prefix = 0u;
                uint chosen = 255u;
                for (uint c = 0u; c < 256u; ++c) {
                    const uint sc = tg_sums[c];
                    if (prefix + sc >= need) {
                        chosen = c;
                        break;
                    }
                    prefix += sc;
                }
                tg_chosen = chosen;
                tg_prefix = prefix;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint chosen_base = tg_chosen * 256u;
            tg_sums[tid] = hist[65535u - (chosen_base + tid)];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint running = tg_prefix;
                uint pivot_u = chosen_base + 255u;
                for (uint j = 0u; j < 256u; ++j) {
                    const uint c = tg_sums[j];
                    if (running + c >= need) {
                        pivot_u = chosen_base + j;
                        break;
                    }
                    running += c;
                }
                const uint pivot_lo = 65535u - pivot_u;
                state[3] = (state[0] << 16) | pivot_lo;
                state[4] = need - running;
            }
        }

        // Compaction step A: per-1024-chunk GT and EQ counts stored into unused `hist`.
        [[kernel]] void v41c_radix_count_chunks(
            const device float* scores [[buffer(0)]],
            const device uchar* mask [[buffer(1)]],
            const device uint* state [[buffer(2)]],
            device uint* hist [[buffer(3)]],
            constant uint& n [[buffer(4)]],
            constant uint& use_mask [[buffer(5)]],
            uint chunk [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]]) {
            const uint pivot_key = state[3];
            uint gt = 0u;
            uint eq = 0u;
            const uint base = chunk * 1024u;
            for (uint sub = 0u; sub < 4u; ++sub) {
                const uint idx = base + sub * 256u + tid;
                if (idx < n) {
                    const float v = (use_mask != 0u && mask[idx] == 0u) ? -INFINITY : scores[idx];
                    const uint key = v41c_score_key(v);
                    if (key > pivot_key) gt += 1u;
                    else if (key == pivot_key) eq += 1u;
                }
            }
            gt = simd_sum(gt);
            eq = simd_sum(eq);
            threadgroup uint tg_gt[8];
            threadgroup uint tg_eq[8];
            if (lane == 0u) {
                tg_gt[sg] = gt;
                tg_eq[sg] = eq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint total_gt = 0u;
                uint total_eq = 0u;
                for (uint s = 0u; s < 8u; ++s) {
                    total_gt += tg_gt[s];
                    total_eq += tg_eq[s];
                }
                hist[chunk] = total_gt;
                hist[32768u + chunk] = total_eq;
            }
        }

        // Compaction step B: tiled exclusive prefix sum over `num_chunks` (<= 32,768).
        [[kernel]] void v41c_radix_scan_chunks(
            device uint* hist [[buffer(0)]],
            constant uint& num_chunks [[buffer(1)]],
            uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]]) {
            threadgroup uint sg_totals[8];
            uint running_gt = 0u;
            uint running_eq = 0u;
            for (uint base = 0u; base < num_chunks; base += 256u) {
                const uint c = base + tid;
                const uint g_val = (c < num_chunks) ? hist[c] : 0u;
                const uint e_val = (c < num_chunks) ? hist[32768u + c] : 0u;
                uint tile_gt = 0u;
                uint tile_eq = 0u;
                const uint g_pref = v41c_tg_prefix_exclusive_sum(g_val, lane, sg, sg_totals, tile_gt);
                const uint e_pref = v41c_tg_prefix_exclusive_sum(e_val, lane, sg, sg_totals, tile_eq);
                if (c < num_chunks) {
                    hist[c] = running_gt + g_pref;
                    hist[32768u + c] = running_eq + e_pref;
                }
                running_gt += tile_gt;
                running_eq += tile_eq;
            }
        }

        // Compaction step C: order-preserving emit of exact K indices in ascending order
        // with deterministic lower-index tie-breaking on `pivot_key`.
        [[kernel]] void v41c_radix_emit_chunks(
            const device float* scores [[buffer(0)]],
            const device uchar* mask [[buffer(1)]],
            const device uint* state [[buffer(2)]],
            const device uint* hist [[buffer(3)]],
            device int* out_indices [[buffer(4)]],
            constant uint& n [[buffer(5)]],
            constant uint& use_mask [[buffer(6)]],
            uint chunk [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]]) {
            const uint pivot_key = state[3];
            const uint eq_quota = state[4];
            const uint prefix_gt = hist[chunk];
            const uint prefix_eq = hist[32768u + chunk];
            uint eq_seen = prefix_eq;
            uint out_pos = prefix_gt + metal::min(prefix_eq, eq_quota);
            threadgroup uint sg_totals[8];
            const uint base = chunk * 1024u;
            for (uint sub = 0u; sub < 4u; ++sub) {
                const uint idx = base + sub * 256u + tid;
                uint is_gt = 0u;
                uint is_eq = 0u;
                if (idx < n) {
                    const float v = (use_mask != 0u && mask[idx] == 0u) ? -INFINITY : scores[idx];
                    const uint key = v41c_score_key(v);
                    is_gt = (key > pivot_key) ? 1u : 0u;
                    is_eq = (key == pivot_key) ? 1u : 0u;
                }
                uint sub_eq_total = 0u;
                const uint local_eq_rank = v41c_tg_prefix_exclusive_sum(
                    is_eq, lane, sg, sg_totals, sub_eq_total);
                const uint keep = (is_gt != 0u || (is_eq != 0u && (eq_seen + local_eq_rank < eq_quota)))
                    ? 1u : 0u;
                uint sub_out_total = 0u;
                const uint local_out_rank = v41c_tg_prefix_exclusive_sum(
                    keep, lane, sg, sg_totals, sub_out_total);
                if (keep != 0u) {
                    out_indices[out_pos + local_out_rank] = int(idx);
                }
                eq_seen += sub_eq_total;
                out_pos += sub_out_total;
            }
        }

        // Head-tiled shared-latent decode MLA using `simdgroup_matrix<float, 8, 8>`.
        // Each threadgroup processes `H_TILE = H_BLOCKS * 8` query heads over a
        // KV slice `[split_start, split_end)`, loading each 8-row KV block ONCE
        // from device memory into threadgroup SRAM and reusing it across all
        // `H_TILE` heads for both `Q @ K^T` and `P @ V`.
        // When `ROUND_P_BF16` is true (matching DeepSeek V4.1's BF16 FlashMLA
        // specification and `v41p_sparse_attn_decode`), softmax numerator weights
        // are rounded to `bfloat` while `sum_exp` stays float32; when false
        // (Check 1 float32 verification), weights stay pure float32.
        template <typename T_IN, int H_BLOCKS, int D, int NSG, bool ROUND_P_BF16>
        [[kernel]] void v41c_mla_matrix_decode(
            const device T_IN* queries [[buffer(0)]],
            const device T_IN* kv [[buffer(1)]],
            const device float* sinks [[buffer(2)]],
            const device int* tile_indices [[buffer(3)]],
            device float* out [[buffer(4)]],
            device float* split_ml [[buffer(5)]],
            constant uint& num_heads [[buffer(6)]],
            constant uint& kv_count [[buffer(7)]],
            constant uint& num_splits [[buffer(8)]],
            constant float& scale [[buffer(9)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]])
        {
            constexpr int H_TILE = H_BLOCKS * 8;
            constexpr int D_PER_SG = D / NSG;
            constexpr int D_TILES = D_PER_SG / 8;
            constexpr int KV_STRIDE = D + 8;
            constexpr int TOTAL_THREADS = NSG * 32;

            const uint split_id = tgpig.x;
            const uint h_base = tgpig.y * uint(H_TILE);
            const uint d_base = sg * uint(D_PER_SG);

            const uint total_chunks = (kv_count + 7u) >> 3;
            const uint split_chunk_start = (split_id * total_chunks) / num_splits;
            const uint split_chunk_end = ((split_id + 1u) * total_chunks) / num_splits;
            const uint split_start = metal::min(kv_count, split_chunk_start * 8u);
            const uint split_end = metal::min(kv_count, split_chunk_end * 8u);

            if (split_start >= split_end) {
                if (num_splits > 1u && tid < uint(H_TILE)) {
                    const uint h_global = h_base + tid;
                    if (h_global < num_heads) {
                        split_ml[(split_id * num_heads + h_global) * 2u + 0u] = -INFINITY;
                        split_ml[(split_id * num_heads + h_global) * 2u + 1u] = 0.0f;
                    }
                }
                return;
            }

            threadgroup float kv_sram[8 * KV_STRIDE];
            threadgroup float tg_scores_part[NSG * H_TILE * 8];
            threadgroup float tg_P[H_TILE * 8];
            threadgroup float tg_diag[H_BLOCKS * 64];
            threadgroup float tg_running_max[H_TILE];
            threadgroup float tg_sum_exp[H_TILE];
            threadgroup float tg_denom[H_TILE];
            threadgroup uint tg_rescale_flag[H_TILE];

            for (uint i = tid; i < uint(H_BLOCKS * 64); i += uint(TOTAL_THREADS)) {
                tg_diag[i] = 0.0f;
            }
            if (tid < uint(H_TILE)) {
                tg_running_max[tid] = -INFINITY;
                tg_sum_exp[tid] = 0.0f;
                tg_rescale_flag[tid] = 0u;
            }

            simdgroup_float8x8 q_mat[H_BLOCKS][D_TILES];
            simdgroup_float8x8 o_mat[H_BLOCKS][D_TILES];
            for (int hb = 0; hb < H_BLOCKS; ++hb) {
                for (uint idx = tid * 4u; idx < uint(8 * D); idx += uint(TOTAL_THREADS * 4)) {
                    const uint r = idx / uint(D);
                    const uint d = idx % uint(D);
                    const uint h_global = h_base + uint(hb * 8) + r;
                    const uint dst = r * uint(KV_STRIDE) + d;
                    if (h_global < num_heads) {
                        const vec<T_IN, 4> qv =
                            *(const device vec<T_IN, 4>*)(queries + ulong(h_global) * ulong(D) + d);
                        kv_sram[dst + 0u] = float(qv.x);
                        kv_sram[dst + 1u] = float(qv.y);
                        kv_sram[dst + 2u] = float(qv.z);
                        kv_sram[dst + 3u] = float(qv.w);
                    } else {
                        kv_sram[dst + 0u] = 0.0f;
                        kv_sram[dst + 1u] = 0.0f;
                        kv_sram[dst + 2u] = 0.0f;
                        kv_sram[dst + 3u] = 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int j = 0; j < D_TILES; ++j) {
                    simdgroup_load(
                        q_mat[hb][j], &kv_sram[d_base + uint(j * 8)], KV_STRIDE, ulong2(0, 0),
                        false);
                    o_mat[hb][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint k_start = split_start; k_start < split_end; k_start += 8u) {
                const uint valid_k = metal::min(8u, split_end - k_start);

                // 1. Cooperative load of 8 KV rows into threadgroup SRAM (once for all H_TILE heads).
                for (uint idx = tid * 4u; idx < uint(8 * D); idx += uint(TOTAL_THREADS * 4)) {
                    const uint r = idx / uint(D);
                    const uint d = idx % uint(D);
                    const uint dst = r * uint(KV_STRIDE) + d;
                    if (r < valid_k) {
                        const uint kv_row = uint(tile_indices[k_start + r]);
                        const vec<T_IN, 4> kv4 =
                            *(const device vec<T_IN, 4>*)(kv + ulong(kv_row) * ulong(D) + d);
                        kv_sram[dst + 0u] = float(kv4.x);
                        kv_sram[dst + 1u] = float(kv4.y);
                        kv_sram[dst + 2u] = float(kv4.z);
                        kv_sram[dst + 3u] = float(kv4.w);
                    } else {
                        kv_sram[dst + 0u] = 0.0f;
                        kv_sram[dst + 1u] = 0.0f;
                        kv_sram[dst + 2u] = 0.0f;
                        kv_sram[dst + 3u] = 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // 2. GEMM 1: partial Q @ K^T over each simdgroup's D_PER_SG columns.
                simdgroup_float8x8 s_part[H_BLOCKS];
                for (int hb = 0; hb < H_BLOCKS; ++hb) {
                    s_part[hb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
                for (int j = 0; j < D_TILES; ++j) {
                    simdgroup_float8x8 k_mat;
                    simdgroup_load(
                        k_mat, &kv_sram[d_base + uint(j * 8)], KV_STRIDE, ulong2(0, 0), true);
                    for (int hb = 0; hb < H_BLOCKS; ++hb) {
                        simdgroup_multiply_accumulate(s_part[hb], q_mat[hb][j], k_mat, s_part[hb]);
                    }
                }
                for (int hb = 0; hb < H_BLOCKS; ++hb) {
                    simdgroup_store(
                        s_part[hb], &tg_scores_part[(sg * uint(H_TILE) + uint(hb * 8)) * 8u], 8);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // 3. Reduce across NSG simdgroups + online softmax across all H_TILE heads.
                if (tid < uint(H_TILE * 8)) {
                    const uint h = tid >> 3;
                    const uint k = tid & 7u;
                    float total = 0.0f;
                    for (uint r = 0u; r < uint(NSG); ++r) {
                        total += tg_scores_part[(r * uint(H_TILE) + h) * 8u + k];
                    }
                    const float s = (k < valid_k) ? (total * scale) : -INFINITY;
                    uint has_nan = (k < valid_k && isnan(s)) ? 1u : 0u;
                    has_nan |= simd_shuffle_xor(has_nan, 4u);
                    has_nan |= simd_shuffle_xor(has_nan, 2u);
                    has_nan |= simd_shuffle_xor(has_nan, 1u);
                    float tmax = s;
                    tmax = metal::max(tmax, simd_shuffle_xor(tmax, 4u));
                    tmax = metal::max(tmax, simd_shuffle_xor(tmax, 2u));
                    tmax = metal::max(tmax, simd_shuffle_xor(tmax, 1u));
                    const float old_max = tg_running_max[h];
                    const bool nan_head = (has_nan != 0u) || isnan(old_max);
                    const float new_max = nan_head ? NAN : metal::max(old_max, tmax);
                    const float rescale = nan_head
                        ? 1.0f
                        : ((old_max == -INFINITY) ? 0.0f : metal::precise::exp(old_max - new_max));
                    const float e = nan_head
                        ? 0.0f
                        : ((k < valid_k && new_max > -INFINITY)
                            ? metal::precise::exp(s - new_max) : 0.0f);
                    float lsum = e;
                    lsum += simd_shuffle_xor(lsum, 4u);
                    lsum += simd_shuffle_xor(lsum, 2u);
                    lsum += simd_shuffle_xor(lsum, 1u);
                    tg_P[h * 8u + k] = ROUND_P_BF16 ? float(bfloat(e)) : e;
                    if (k == 0u) {
                        tg_running_max[h] = new_max;
                        tg_sum_exp[h] = nan_head ? NAN : (tg_sum_exp[h] * rescale + lsum);
                        const uint hb = h >> 3;
                        const uint hr = h & 7u;
                        tg_diag[hb * 64u + hr * 8u + hr] = rescale;
                        tg_rescale_flag[h] = (rescale != 1.0f) ? 1u : 0u;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // 4. GEMM 2: O = diag(rescale) * O + P @ V, reusing `kv_sram` in place.
                simdgroup_float8x8 p_mat[H_BLOCKS];
                for (int hb = 0; hb < H_BLOCKS; ++hb) {
                    simdgroup_load(p_mat[hb], &tg_P[hb * 64], 8, ulong2(0, 0), false);
                    if (k_start > split_start) {
                        uint any_r = 0u;
                        for (uint hr = 0u; hr < 8u; ++hr) {
                            any_r |= tg_rescale_flag[uint(hb * 8) + hr];
                        }
                        if (any_r != 0u) {
                            simdgroup_float8x8 r_mat;
                            simdgroup_load(r_mat, &tg_diag[hb * 64], 8, ulong2(0, 0), false);
                            for (int j = 0; j < D_TILES; ++j) {
                                simdgroup_multiply(o_mat[hb][j], r_mat, o_mat[hb][j]);
                            }
                        }
                    }
                }
                for (int j = 0; j < D_TILES; ++j) {
                    simdgroup_float8x8 v_mat;
                    simdgroup_load(
                        v_mat, &kv_sram[d_base + uint(j * 8)], KV_STRIDE, ulong2(0, 0), false);
                    for (int hb = 0; hb < H_BLOCKS; ++hb) {
                        simdgroup_multiply_accumulate(o_mat[hb][j], p_mat[hb], v_mat, o_mat[hb][j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (num_splits == 1u) {
                if (tid < uint(H_TILE)) {
                    const uint h_global = h_base + tid;
                    if (h_global < num_heads) {
                        tg_denom[tid] = tg_sum_exp[tid]
                            + metal::precise::exp(sinks[h_global] - tg_running_max[tid]);
                    } else {
                        tg_denom[tid] = 1.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int hb = 0; hb < H_BLOCKS; ++hb) {
                    for (int j = 0; j < D_TILES; ++j) {
                        simdgroup_store(
                            o_mat[hb][j], &kv_sram[d_base + uint(j * 8)], KV_STRIDE);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint idx = tid * 4u; idx < uint(8 * D); idx += uint(TOTAL_THREADS * 4)) {
                        const uint r = idx / uint(D);
                        const uint d = idx % uint(D);
                        const uint h_local = uint(hb * 8) + r;
                        const uint h_global = h_base + h_local;
                        if (h_global < num_heads) {
                            const float denom = tg_denom[h_local];
                            const uint src = r * uint(KV_STRIDE) + d;
                            device float* dst = out + ulong(h_global) * ulong(D) + d;
                            dst[0] = metal::precise::divide(kv_sram[src + 0u], denom);
                            dst[1] = metal::precise::divide(kv_sram[src + 1u], denom);
                            dst[2] = metal::precise::divide(kv_sram[src + 2u], denom);
                            dst[3] = metal::precise::divide(kv_sram[src + 3u], denom);
                        }
                    }
                    if (hb + 1 < H_BLOCKS) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            } else {
                if (tid < uint(H_TILE)) {
                    const uint h_global = h_base + tid;
                    if (h_global < num_heads) {
                        split_ml[(split_id * num_heads + h_global) * 2u + 0u] = tg_running_max[tid];
                        split_ml[(split_id * num_heads + h_global) * 2u + 1u] = tg_sum_exp[tid];
                    }
                }
                for (int hb = 0; hb < H_BLOCKS; ++hb) {
                    for (int j = 0; j < D_TILES; ++j) {
                        simdgroup_store(
                            o_mat[hb][j], &kv_sram[d_base + uint(j * 8)], KV_STRIDE);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint idx = tid * 4u; idx < uint(8 * D); idx += uint(TOTAL_THREADS * 4)) {
                        const uint r = idx / uint(D);
                        const uint d = idx % uint(D);
                        const uint h_global = h_base + uint(hb * 8) + r;
                        if (h_global < num_heads) {
                            const uint src = r * uint(KV_STRIDE) + d;
                            device float* dst =
                                out + ulong(split_id * num_heads + h_global) * ulong(D) + d;
                            dst[0] = kv_sram[src + 0u];
                            dst[1] = kv_sram[src + 1u];
                            dst[2] = kv_sram[src + 2u];
                            dst[3] = kv_sram[src + 3u];
                        }
                    }
                    if (hb + 1 < H_BLOCKS) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }

        // FlashDecoding Split-K combine over `num_splits` partial `(O_s, m_s, l_s)`
        // results and attention sink `sinks[h]`.
        [[kernel]] void v41c_mla_splitk_reduce(
            const device float* split_o [[buffer(0)]],
            const device float* split_ml [[buffer(1)]],
            const device float* sinks [[buffer(2)]],
            device float* out [[buffer(3)]],
            constant uint& num_heads [[buffer(4)]],
            constant uint& dim [[buffer(5)]],
            constant uint& num_splits [[buffer(6)]],
            uint2 gid [[thread_position_in_grid]])
        {
            const uint d = gid.x;
            const uint h = gid.y;
            if (d >= dim || h >= num_heads) return;

            bool has_nan = false;
            float m_global = -INFINITY;
            for (uint s = 0u; s < num_splits; ++s) {
                const float m_s = split_ml[(s * num_heads + h) * 2u + 0u];
                const float l_s = split_ml[(s * num_heads + h) * 2u + 1u];
                if (isnan(m_s) || isnan(l_s)) {
                    has_nan = true;
                } else {
                    m_global = metal::max(m_global, m_s);
                }
            }
            if (has_nan) {
                out[ulong(h) * ulong(dim) + d] = NAN;
                return;
            }
            float sum_l = 0.0f;
            float sum_o = 0.0f;
            for (uint s = 0u; s < num_splits; ++s) {
                const float m_s = split_ml[(s * num_heads + h) * 2u + 0u];
                const float l_s = split_ml[(s * num_heads + h) * 2u + 1u];
                if (m_s > -INFINITY) {
                    const float o_s = split_o[ulong(s * num_heads + h) * ulong(dim) + d];
                    if (isnan(o_s)) {
                        out[ulong(h) * ulong(dim) + d] = NAN;
                        return;
                    }
                    const float alpha = metal::precise::exp(m_s - m_global);
                    sum_l += l_s * alpha;
                    sum_o = metal::fma(o_s, alpha, sum_o);
                }
            }
            const float denom = sum_l + metal::precise::exp(sinks[h] - m_global);
            out[ulong(h) * ulong(dim) + d] = metal::precise::divide(sum_o, denom);
        }

        // Mean across `hc_mult` residual streams (`h.mean(dim=2)` -> bfloat16 `[dim]`),
        // used ONLY when opt-in `MINIRUN_V41_DSPARK_TRACE` is active on single-CB decode.
        [[kernel]] void v41c_stream_mean_bf16(
            const device bfloat* stream [[buffer(0)]],
            device bfloat* out [[buffer(1)]],
            constant uint& dim [[buffer(2)]],
            constant uint& multiplicity [[buffer(3)]],
            uint d [[thread_position_in_grid]]) {
            if (d >= dim) return;
            float sum = 0.0f;
            for (uint m = 0u; m < multiplicity; ++m) {
                sum += float(stream[m * dim + d]);
            }
            out[d] = bfloat(sum / float(multiplicity));
        }

        // Copies `count` uint32 values (used ONLY when `MINIRUN_V41_DSPARK_TRACE`
        // records per-layer selected expert IDs inside single-CB decode).
        [[kernel]] void v41c_copy_u32(
            const device uint* src [[buffer(0)]],
            device uint* dst [[buffer(1)]],
            constant uint& count [[buffer(2)]],
            uint i [[thread_position_in_grid]]) {
            if (i < count) dst[i] = src[i];
        }
        """

    static func ownInstantiations(headDimension: Int) -> String {
        var lines = [String]()
        func instantiate(_ name: String, _ kernel: String, _ arguments: [String]) {
            let list = arguments.joined(separator: ", ")
            lines.append(
                "template [[host_name(\"\(name)\")]] [[kernel]] decltype(\(kernel)<\(list)>) "
                    + "\(kernel)<\(list)>;")
        }
        // The bfloat16 forms run in the chain; the float32 ones are the same
        // kernels with the last rounding left out, for the operator checks.
        for output in ["bfloat", "float"] {
            for input in ["bfloat", "float"] {
                for weight in weightTypes {
                    instantiate(
                        rmsNormName(input, weight, output: output), "v41c_rms_norm",
                        [input, weight, output])
                }
            }
            for type in weightTypes {
                instantiate(
                    engramGateName(type, output: output), "v41c_engram_gate", [type, output])
            }
            instantiate(
                compressorName(output: output), "v41c_compressor_step", [output])
        }
        for type in weightTypes {
            instantiate(routerName(type), "v41c_router_scores", [type])
        }
        for qType in weightTypes {
            for kType in weightTypes {
                instantiate(
                    engramMulWeightsName(qType, kType), "v41c_engram_mul_weights", [qType, kType])
            }
        }
        instantiate(indexScoresName(rounding: true), "v41c_index_scores", ["true"])
        instantiate(indexScoresName(rounding: false), "v41c_index_scores", ["false"])
        if let nsg = matrixMLASimdgroups(headDimension: headDimension) {
            for input in ["bfloat", "float"] {
                let roundP = (input == "bfloat") ? "true" : "false"
                instantiate(
                    matrixMLAName(
                        input: input, headBlocks: 1, headDimension: headDimension,
                        simdgroups: nsg),
                    "v41c_mla_matrix_decode",
                    [input, "1", "\(headDimension)", "\(nsg)", roundP])
            }
        }
        return lines.joined(separator: "\n")
    }

    /// The library's whole source for a geometry.
    static func source(multiplicity: Int, headDimension: Int, hidden: Int) -> String {
        var parts = [
            "#include <metal_stdlib>",
            "#include <metal_simdgroup>",
            "#include <metal_simdgroup_matrix>",
            "using namespace metal;",
            "typedef bfloat bfloat16_t;",
            K.activationQuantHeader,
            blockFP8ReaderSource,
        ]
        parts.append(
            contentsOf: ports(
                multiplicity: multiplicity, headDimension: headDimension, hidden: hidden
            ).map(\.source))
        parts.append(ownSource)
        parts.append(ownInstantiations(headDimension: headDimension))
        return parts.joined(separator: "\n\n")
    }

    // MARK: - Multi-row verify kernels (lazily compiled on full residency only)

    static let verifyBatchSizes = [2, 3, 4, 5, 6]

    static func verifyMatvecName(_ input: String, _ weight: String, rows: Int) -> String {
        "v41v_matvec_f32_\(input)_\(weight)_m\(rows)"
    }

    static func verifyGroupedBlockFP8Name(rows: Int) -> String {
        "v41v_grouped_matvec_block_fp8_m\(rows)"
    }

    static func verifyRouterScoresName(_ bias: String) -> String {
        "v41v_router_scores_\(bias)_rows"
    }

    static let verifyRouterTopKName = "v41v_router_topk_select_rows"
    static let verifyArgmaxStage1Name = "v41v_argmax_stage1_rows"
    static let verifyArgmaxStage2Name = "v41v_argmax_stage2_rows"
    static let verifyEngramGateName = "v41v_engram_gate_float_rows"
    static let verifyCopyF32Name = "v41v_copy_f32"
    static let verifyStreamMeanBF16Name = "v41v_stream_mean_bf16_rows"

    /// Standalone Metal library for multi-row (`K = 2..4`) single-CB verify.
    /// Compiled lazily inside `SingleCBVerifyScratch` ONLY when full-residency
    /// verify activates (`0` parse/compile cost on streamed runs).
    static let verifySource: String = {
        var lines = [
            "#include <metal_stdlib>",
            "#include <metal_simdgroup>",
            "using namespace metal;",
            blockFP8ReaderSource,
            verifyKernelTemplates,
        ]
        func instantiate(_ name: String, _ kernel: String, _ args: [String]) {
            let list = args.joined(separator: ", ")
            lines.append(
                "template [[host_name(\"\(name)\")]] [[kernel]] decltype(\(kernel)<\(list)>) "
                    + "\(kernel)<\(list)>;")
        }
        for m in verifyBatchSizes {
            for weight in weightTypes {
                for input in ["bfloat", "float"] {
                    instantiate(
                        verifyMatvecName(input, weight, rows: m), "v41v_matvec_f32_m",
                        [input, weight, "\(m)"])
                }
            }
            instantiate(
                verifyGroupedBlockFP8Name(rows: m), "v41v_grouped_matvec_block_fp8_m", ["\(m)"])
        }
        for bias in weightTypes {
            instantiate(verifyRouterScoresName(bias), "v41v_router_scores_rows", [bias])
        }
        return lines.joined(separator: "\n\n")
    }()

    private static let verifyKernelTemplates = """
        // Multi-row BF16/F32 matvec (`lm_head`, `gateWeight`, compressor/indexer):
        // loads each weight quad ONCE across all `M` rows and executes the EXACT
        // `bf16MatvecF32Source` `metal::fma` + `simd_sum` accumulation order (`0` bit diffs).
        template <typename T_X, typename T_W, int M>
        [[kernel]] void v41v_matvec_f32_m(
            const device T_X* x [[buffer(0)]],
            const device T_W* w [[buffer(1)]],
            const constant int* w_shape [[buffer(2)]],
            device float* out [[buffer(3)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint r_base = (tgpig.y * 4u + sg) * 2u;
            const uint N = uint(w_shape[0]);
            if (r_base >= N) return;

            const uint K = uint(w_shape[1]);
            const bool has_r1 = (r_base + 1u < N);
            const ulong w0_base = ulong(r_base) * ulong(K);
            const ulong w1_base = ulong(r_base + 1u) * ulong(K);

            float acc0[M];
            float acc1[M];
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {
                acc0[m] = 0.0f;
                acc1[m] = 0.0f;
            }
            const uint k_vec = K & ~3u;

            if (has_r1) {
                for (uint k = lane * 4u; k < k_vec; k += 128u) {
                    const float w0_0 = float(w[w0_base + k]);
                    const float w0_1 = float(w[w0_base + k + 1u]);
                    const float w0_2 = float(w[w0_base + k + 2u]);
                    const float w0_3 = float(w[w0_base + k + 3u]);
                    const float w1_0 = float(w[w1_base + k]);
                    const float w1_1 = float(w[w1_base + k + 1u]);
                    const float w1_2 = float(w[w1_base + k + 2u]);
                    const float w1_3 = float(w[w1_base + k + 3u]);
                    #pragma clang loop unroll(full)
                    for (int m = 0; m < M; ++m) {
                        const ulong xb = ulong(m) * ulong(K) + k;
                        const float xv0 = float(x[xb]);
                        const float xv1 = float(x[xb + 1u]);
                        const float xv2 = float(x[xb + 2u]);
                        const float xv3 = float(x[xb + 3u]);
                        acc0[m] = metal::fma(xv0, w0_0, acc0[m]);
                        acc0[m] = metal::fma(xv1, w0_1, acc0[m]);
                        acc0[m] = metal::fma(xv2, w0_2, acc0[m]);
                        acc0[m] = metal::fma(xv3, w0_3, acc0[m]);
                        acc1[m] = metal::fma(xv0, w1_0, acc1[m]);
                        acc1[m] = metal::fma(xv1, w1_1, acc1[m]);
                        acc1[m] = metal::fma(xv2, w1_2, acc1[m]);
                        acc1[m] = metal::fma(xv3, w1_3, acc1[m]);
                    }
                }
                for (uint k = k_vec + lane; k < K; k += 32u) {
                    const float w0v = float(w[w0_base + k]);
                    const float w1v = float(w[w1_base + k]);
                    #pragma clang loop unroll(full)
                    for (int m = 0; m < M; ++m) {
                        const float xv = float(x[ulong(m) * ulong(K) + k]);
                        acc0[m] = metal::fma(xv, w0v, acc0[m]);
                        acc1[m] = metal::fma(xv, w1v, acc1[m]);
                    }
                }
            } else {
                for (uint k = lane * 4u; k < k_vec; k += 128u) {
                    const float w0_0 = float(w[w0_base + k]);
                    const float w0_1 = float(w[w0_base + k + 1u]);
                    const float w0_2 = float(w[w0_base + k + 2u]);
                    const float w0_3 = float(w[w0_base + k + 3u]);
                    #pragma clang loop unroll(full)
                    for (int m = 0; m < M; ++m) {
                        const ulong xb = ulong(m) * ulong(K) + k;
                        acc0[m] = metal::fma(float(x[xb]), w0_0, acc0[m]);
                        acc0[m] = metal::fma(float(x[xb + 1u]), w0_1, acc0[m]);
                        acc0[m] = metal::fma(float(x[xb + 2u]), w0_2, acc0[m]);
                        acc0[m] = metal::fma(float(x[xb + 3u]), w0_3, acc0[m]);
                    }
                }
                for (uint k = k_vec + lane; k < K; k += 32u) {
                    const float w0v = float(w[w0_base + k]);
                    #pragma clang loop unroll(full)
                    for (int m = 0; m < M; ++m) {
                        acc0[m] = metal::fma(float(x[ulong(m) * ulong(K) + k]), w0v, acc0[m]);
                    }
                }
            }

            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {
                const float s0 = simd_sum(acc0[m]);
                const float s1 = simd_sum(acc1[m]);
                if (lane == 0u) {
                    out[ulong(m) * ulong(N) + r_base] = s0;
                    if (has_r1) {
                        out[ulong(m) * ulong(N) + r_base + 1u] = s1;
                    }
                }
            }
        }

        // Multi-row grouped Block-FP8 `wo_a` matvec: decodes each E4M3 quad +
        // E8M0 scale ONCE across all `M` rows in exact `groupedBlockFP8MatvecSource`
        // `metal::fma` + `simd_sum` order (`0` bit diffs).
        template <int M>
        [[kernel]] void v41v_grouped_matvec_block_fp8_m(
            const device bfloat* x [[buffer(0)]],
            const constant int* x_shape [[buffer(1)]],
            const device uchar* w_codes [[buffer(2)]],
            const device uchar* w_scales [[buffer(3)]],
            const constant int* w_shape [[buffer(4)]],
            const constant int& rank [[buffer(5)]],
            device bfloat* out [[buffer(6)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const uint r_base = (tgpig.y * 4u + sg) * 2u;
            const uint total_rows = uint(w_shape[0]);
            if (r_base >= total_rows) return;

            const uint D = uint(w_shape[1]);
            const uint G = uint(x_shape[1]);
            const uint R = uint(rank);
            const uint g0 = r_base / R;
            const bool has_r1 = (r_base + 1u < total_rows);
            const uint g1 = has_r1 ? ((r_base + 1u) / R) : g0;
            const bool same_group = has_r1 && (g0 == g1);

            const uint w0_base = r_base * D;
            const uint w1_base = (r_base + 1u) * D;
            const v41c_block_fp8 w{w_codes, w_scales};

            float acc0[M];
            float acc1[M];
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {
                acc0[m] = 0.0f;
                acc1[m] = 0.0f;
            }

            if ((D & 31u) == 0u) {
                const uint s0_base = w0_base >> 5;
                const uint s1_base = w1_base >> 5;
                if (same_group) {
                    for (uint d = lane * 4u; d < D; d += 128u) {
                        const uint w0_4 = *(const device uint*)(w_codes + w0_base + d);
                        const uint w1_4 = *(const device uint*)(w_codes + w1_base + d);
                        const uint g_idx = d >> 5;
                        const float4 wv0 = v41c_block_fp8_x4(w0_4, w_scales[s0_base + g_idx]);
                        const float4 wv1 = v41c_block_fp8_x4(w1_4, w_scales[s1_base + g_idx]);
                        #pragma clang loop unroll(full)
                        for (int m = 0; m < M; ++m) {
                            const uint x0_base = (uint(m) * G + g0) * D;
                            const uint2 xq = *(const device uint2*)(x + x0_base + d);
                            const float xv0 = as_type<float>(xq.x << 16);
                            const float xv1 = as_type<float>(xq.x & 0xFFFF0000u);
                            const float xv2 = as_type<float>(xq.y << 16);
                            const float xv3 = as_type<float>(xq.y & 0xFFFF0000u);
                            acc0[m] = metal::fma(xv0, wv0.x, acc0[m]);
                            acc0[m] = metal::fma(xv1, wv0.y, acc0[m]);
                            acc0[m] = metal::fma(xv2, wv0.z, acc0[m]);
                            acc0[m] = metal::fma(xv3, wv0.w, acc0[m]);
                            acc1[m] = metal::fma(xv0, wv1.x, acc1[m]);
                            acc1[m] = metal::fma(xv1, wv1.y, acc1[m]);
                            acc1[m] = metal::fma(xv2, wv1.z, acc1[m]);
                            acc1[m] = metal::fma(xv3, wv1.w, acc1[m]);
                        }
                    }
                } else {
                    for (uint d = lane * 4u; d < D; d += 128u) {
                        const uint w0_4 = *(const device uint*)(w_codes + w0_base + d);
                        const uint g_idx = d >> 5;
                        const float4 wv0 = v41c_block_fp8_x4(w0_4, w_scales[s0_base + g_idx]);
                        float4 wv1 = float4(0.0f);
                        if (has_r1) {
                            const uint w1_4 = *(const device uint*)(w_codes + w1_base + d);
                            wv1 = v41c_block_fp8_x4(w1_4, w_scales[s1_base + g_idx]);
                        }
                        #pragma clang loop unroll(full)
                        for (int m = 0; m < M; ++m) {
                            const uint x0_base = (uint(m) * G + g0) * D;
                            const uint2 xq0 = *(const device uint2*)(x + x0_base + d);
                            acc0[m] = metal::fma(as_type<float>(xq0.x << 16), wv0.x, acc0[m]);
                            acc0[m] = metal::fma(as_type<float>(xq0.x & 0xFFFF0000u), wv0.y, acc0[m]);
                            acc0[m] = metal::fma(as_type<float>(xq0.y << 16), wv0.z, acc0[m]);
                            acc0[m] = metal::fma(as_type<float>(xq0.y & 0xFFFF0000u), wv0.w, acc0[m]);
                            if (has_r1) {
                                const uint x1_base = (uint(m) * G + g1) * D;
                                const uint2 xq1 = *(const device uint2*)(x + x1_base + d);
                                acc1[m] = metal::fma(as_type<float>(xq1.x << 16), wv1.x, acc1[m]);
                                acc1[m] = metal::fma(as_type<float>(xq1.x & 0xFFFF0000u), wv1.y, acc1[m]);
                                acc1[m] = metal::fma(as_type<float>(xq1.y << 16), wv1.z, acc1[m]);
                                acc1[m] = metal::fma(as_type<float>(xq1.y & 0xFFFF0000u), wv1.w, acc1[m]);
                            }
                        }
                    }
                }
            } else {
                const uint d_vec = D & ~3u;
                for (uint d = lane * 4u; d < d_vec; d += 128u) {
                    const float w0_0 = float(w[w0_base + d]);
                    const float w0_1 = float(w[w0_base + d + 1u]);
                    const float w0_2 = float(w[w0_base + d + 2u]);
                    const float w0_3 = float(w[w0_base + d + 3u]);
                    float w1_0 = 0.0f, w1_1 = 0.0f, w1_2 = 0.0f, w1_3 = 0.0f;
                    if (has_r1) {
                        w1_0 = float(w[w1_base + d]);
                        w1_1 = float(w[w1_base + d + 1u]);
                        w1_2 = float(w[w1_base + d + 2u]);
                        w1_3 = float(w[w1_base + d + 3u]);
                    }
                    #pragma clang loop unroll(full)
                    for (int m = 0; m < M; ++m) {
                        const uint x0_base = (uint(m) * G + g0) * D;
                        const float xv0 = float(x[x0_base + d]);
                        const float xv1 = float(x[x0_base + d + 1u]);
                        const float xv2 = float(x[x0_base + d + 2u]);
                        const float xv3 = float(x[x0_base + d + 3u]);
                        acc0[m] = metal::fma(xv0, w0_0, acc0[m]);
                        acc0[m] = metal::fma(xv1, w0_1, acc0[m]);
                        acc0[m] = metal::fma(xv2, w0_2, acc0[m]);
                        acc0[m] = metal::fma(xv3, w0_3, acc0[m]);
                        if (has_r1) {
                            const uint x1_base = same_group ? x0_base : ((uint(m) * G + g1) * D);
                            acc1[m] = metal::fma(float(x[x1_base + d]), w1_0, acc1[m]);
                            acc1[m] = metal::fma(float(x[x1_base + d + 1u]), w1_1, acc1[m]);
                            acc1[m] = metal::fma(float(x[x1_base + d + 2u]), w1_2, acc1[m]);
                            acc1[m] = metal::fma(float(x[x1_base + d + 3u]), w1_3, acc1[m]);
                        }
                    }
                }
                for (uint d = d_vec + lane; d < D; d += 32u) {
                    const float w0v = float(w[w0_base + d]);
                    const float w1v = has_r1 ? float(w[w1_base + d]) : 0.0f;
                    #pragma clang loop unroll(full)
                    for (int m = 0; m < M; ++m) {
                        const uint x0_base = (uint(m) * G + g0) * D;
                        acc0[m] = metal::fma(float(x[x0_base + d]), w0v, acc0[m]);
                        if (has_r1) {
                            const uint x1_base = same_group ? x0_base : ((uint(m) * G + g1) * D);
                            acc1[m] = metal::fma(float(x[x1_base + d]), w1v, acc1[m]);
                        }
                    }
                }
            }

            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {
                const float s0 = simd_sum(acc0[m]);
                const float s1 = simd_sum(acc1[m]);
                if (lane == 0u) {
                    out[uint(m) * total_rows + r_base] = bfloat(s0);
                    if (has_r1) {
                        out[uint(m) * total_rows + r_base + 1u] = bfloat(s1);
                    }
                }
            }
        }

        inline float v41v_log1p(float x) {
            const float xp1 = 1.0f + x;
            if (xp1 == FLT_MAX) return FLT_MAX;
            if (xp1 == 1.0f) return x;
            return x * (metal::log(xp1) / (xp1 - 1.0f));
        }

        // Multi-row router sqrt-softplus + bias (`grid = (n, K, 1)`).
        template <typename TB>
        [[kernel]] void v41v_router_scores_rows(
            const device float* logits [[buffer(0)]],
            const device TB* bias [[buffer(1)]],
            device float* scores [[buffer(2)]],
            device float* ranked [[buffer(3)]],
            constant uint& n [[buffer(4)]],
            constant float& threshold [[buffer(5)]],
            uint2 gid [[thread_position_in_grid]])
        {
            const uint i = gid.x;
            const uint row = gid.y;
            if (i >= n) return;
            const uint idx = row * n + i;
            const float v = logits[idx];
            const float below = v41v_log1p(metal::exp(metal::min(v, threshold)));
            const float s = metal::sqrt(v > threshold ? v : below);
            scores[idx] = s;
            ranked[idx] = s + float(bias[i]);
        }

        // Multi-row bit-exact GPU Top-K router (`grid = (K, 1, 1)` TGs of 32 threads).
        // Each row `t` writes `out_ids[t*k ..< (t+1)*k]`, `out_weights[t*k ..< (t+1)*k]`,
        // and sticky status `out_status[t]` (no cross-TG races).
        [[kernel]] void v41v_router_topk_select_rows(
            const device float* scores_base [[buffer(0)]],
            const device float* ranked_base [[buffer(1)]],
            device uint* out_ids_base [[buffer(2)]],
            device float* out_weights_base [[buffer(3)]],
            device uint* out_status [[buffer(4)]],
            constant uint& expert_count [[buffer(5)]],
            constant uint& k [[buffer(6)]],
            constant uint& normalize [[buffer(7)]],
            constant float& route_scale [[buffer(8)]],
            constant float& norm_eps [[buffer(9)]],
            uint row [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]])
        {
            const device float* scores = scores_base + ulong(row) * ulong(expert_count);
            const device float* ranked = ranked_base + ulong(row) * ulong(expert_count);
            device uint* out_ids = out_ids_base + ulong(row) * ulong(k);
            device float* out_weights = out_weights_base + ulong(row) * ulong(k);

            if (k == 0u || k > 16u || k > expert_count) {
                if (lane == 0u) out_status[row] |= 2u;
                return;
            }
            uint nf = 0u;
            for (uint e = lane; e < expert_count; e += 32u) {
                if (!isfinite(scores[e]) || !isfinite(ranked[e])) {
                    nf = 1u;
                }
            }
            if (simd_any(nf != 0u)) {
                if (lane == 0u) {
                    out_status[row] |= 1u;
                    for (uint s = 0u; s < k; ++s) {
                        out_ids[s] = 0u;
                        out_weights[s] = 0.0f;
                    }
                }
                return;
            }

            uint chosen[16];
            for (uint s = 0u; s < k; ++s) {
                float best_v = -INFINITY;
                uint best_id = 0xFFFFFFFFu;
                for (uint e = lane; e < expert_count; e += 32u) {
                    bool already = false;
                    for (uint prev = 0u; prev < s; ++prev) {
                        if (chosen[prev] == e) {
                            already = true;
                            break;
                        }
                    }
                    if (already) continue;
                    const float v = ranked[e];
                    if (v > best_v || (v == best_v && e < best_id)) {
                        best_v = v;
                        best_id = e;
                    }
                }
                for (uint offset = 16u; offset > 0u; offset >>= 1) {
                    const float ov = simd_shuffle_down(best_v, offset);
                    const uint oi = simd_shuffle_down(best_id, offset);
                    if (ov > best_v || (ov == best_v && oi < best_id)) {
                        best_v = ov;
                        best_id = oi;
                    }
                }
                chosen[s] = simd_broadcast_first(best_id);
            }

            if (lane == 0u) {
                float denominator = 0.0f;
                for (uint s = 0u; s < k; ++s) {
                    denominator += scores[chosen[s]];
                }
                float divisor = 1.0f;
                const bool do_norm = (normalize != 0u && k > 1u);
                if (do_norm) {
                    divisor = denominator + norm_eps;
                    if (!isfinite(divisor) || !(divisor > 0.0f)) {
                        out_status[row] |= 2u;
                        for (uint s = 0u; s < k; ++s) {
                            out_ids[s] = 0u;
                            out_weights[s] = 0.0f;
                        }
                        return;
                    }
                }
                for (uint s = 0u; s < k; ++s) {
                    const uint id = chosen[s];
                    out_ids[s] = id;
                    float w = scores[id];
                    if (do_norm) {
                        const uint wb = as_type<uint>(w);
                        const uint wexp = wb & 0x7F800000u;
                        const uint wmant = wb & 0x007FFFFFu;
                        if (wexp == 0u && wmant != 0u) {
                            if (divisor < 0x1p+100f) {
                                float w_scaled = float(wmant) * 0x1p-125f;
                                if ((wb & 0x80000000u) != 0u) w_scaled = -w_scaled;
                                w = metal::precise::divide(w_scaled, divisor * 0x1p+24f);
                            } else {
                                w = 0.0f;
                            }
                        } else {
                            w = metal::precise::divide(w, divisor);
                        }
                    }
                    out_weights[s] = w * route_scale;
                }
            }
        }

        // Multi-row deterministic GPU argmax (`grid = (num_tgs, K, 1)` stage 1,
        // `grid = (1, K, 1)` stage 2), exact bit-for-bit match to `v41c_argmax_stage{1,2}`.
        [[kernel]] void v41v_argmax_stage1_rows(
            const device float* logits_base [[buffer(0)]],
            device float* partial_val_base [[buffer(1)]],
            device uint* partial_idx_base [[buffer(2)]],
            device uint* partial_nf_base [[buffer(3)]],
            constant uint& count [[buffer(4)]],
            constant uint& num_tgs [[buffer(5)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]])
        {
            const uint tg = tgpig.x;
            const uint row = tgpig.y;
            const device float* logits = logits_base + ulong(row) * ulong(count);
            float best_v = -INFINITY;
            uint best_i = 0xFFFFFFFFu;
            uint nf = 0u;
            const uint stride = num_tgs * 256u;
            for (uint i = tg * 256u + tid; i < count; i += stride) {
                const float v = logits[i];
                if (!isfinite(v)) {
                    nf = 1u;
                } else if (v > best_v || (v == best_v && i < best_i)) {
                    best_v = v;
                    best_i = i;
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
                const uint out_idx = row * num_tgs + tg;
                partial_val_base[out_idx] = fv;
                partial_idx_base[out_idx] = fi;
                partial_nf_base[out_idx] = fnf;
            }
        }

        [[kernel]] void v41v_argmax_stage2_rows(
            const device float* partial_val_base [[buffer(0)]],
            const device uint* partial_idx_base [[buffer(1)]],
            const device uint* partial_nf_base [[buffer(2)]],
            device uint* out_base [[buffer(3)]],
            constant uint& num_tgs [[buffer(4)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]])
        {
            const uint row = tgpig.y;
            const uint base = row * num_tgs;
            float best_v = (tid < num_tgs) ? partial_val_base[base + tid] : -INFINITY;
            uint best_i = (tid < num_tgs) ? partial_idx_base[base + tid] : 0xFFFFFFFFu;
            uint nf = (tid < num_tgs) ? partial_nf_base[base + tid] : 0u;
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
                out_base[row * 2u + 0u] = fi;
                out_base[row * 2u + 1u] = fnf;
            }
        }

        // Multi-row Engram gate (`grid = (multiplicity, K, 1)` TGs):
        // exact arithmetic of `v41c_engram_gate<float, bfloat>` per `(row, stream)`.
        [[kernel]] void v41v_engram_gate_float_rows(
            const device bfloat* h_base [[buffer(0)]],
            const device bfloat* kv_base [[buffer(1)]],
            const device float* weight [[buffer(2)]],
            device bfloat* out_base [[buffer(3)]],
            constant uint& dim [[buffer(4)]],
            constant uint& weight_stride [[buffer(5)]],
            constant float& eps [[buffer(6)]],
            constant float& inv_dim [[buffer(7)]],
            constant float& inv_sqrt_dim [[buffer(8)]],
            constant uint& value_offset [[buffer(9)]],
            constant uint& multiplicity [[buffer(10)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint3 threads_tg [[threads_per_threadgroup]])
        {
            const uint threads = threads_tg.x;
            const uint m = tgpig.x;
            const uint row = tgpig.y;
            const device bfloat* h = h_base + ulong(row) * ulong(multiplicity * dim);
            const device bfloat* kv = kv_base + ulong(row) * ulong((multiplicity + 1u) * dim);
            device bfloat* out = out_base + ulong(row) * ulong(multiplicity * dim);

            threadgroup float partial[3][32];
            threadgroup float gate_shared;
            const device bfloat* hm = h + m * dim;
            const device bfloat* key = kv + m * dim;
            const device float* w = weight + m * weight_stride;
            float hh = 0.0f, kk = 0.0f, dot = 0.0f;
            for (uint i = tid; i < dim; i += threads) {
                const float hv = float(hm[i]);
                const float kv_ = float(key[i]);
                hh = metal::fma(hv, hv, hh);
                kk = metal::fma(kv_, kv_, kk);
                dot += (hv * w[i]) * kv_;
            }
            hh = simd_sum(hh); kk = simd_sum(kk); dot = simd_sum(dot);
            if (lane == 0u) { partial[0][sg] = hh; partial[1][sg] = kk; partial[2][sg] = dot; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float a = 0.0f, b = 0.0f, d = 0.0f;
                for (uint i = 0; i < (threads + 31u) / 32u; ++i) {
                    a += partial[0][i]; b += partial[1][i]; d += partial[2][i];
                }
                const float inverse = metal::precise::rsqrt(a * inv_dim + eps)
                    * metal::precise::rsqrt(b * inv_dim + eps);
                const float x = (d * inverse) * inv_sqrt_dim;
                const float magnitude = metal::sqrt(metal::max(metal::abs(x), 1e-6f));
                const float signed_ = (as_type<uint>(x) & 0x80000000u) ? -magnitude : magnitude;
                gate_shared = 1.0f / (1.0f + metal::precise::exp(-signed_));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float gate = gate_shared;
            for (uint i = tid; i < dim; i += threads) {
                out[m * dim + i] = bfloat(float(hm[i]) + gate * float(kv[value_offset + i]));
            }
        }

        // Copies `count` float32 elements (used to snapshot `Caches.compressorState[block]`
        // after each verify row `r in 0..<K` inside the single command buffer).
        [[kernel]] void v41v_copy_f32(
            const device float* src [[buffer(0)]],
            device float* dst [[buffer(1)]],
            constant uint& count [[buffer(2)]],
            uint i [[thread_position_in_grid]])
        {
            if (i < count) dst[i] = src[i];
        }

        // Multi-row stream mean across `multiplicity` copies (`h.mean(dim=2)` -> bfloat16)
        // writing row `r` into `out[r * row_stride + target_offset + d]`.
        [[kernel]] void v41v_stream_mean_bf16_rows(
            const device bfloat* stream [[buffer(0)]],
            device bfloat* out [[buffer(1)]],
            constant uint& dim [[buffer(2)]],
            constant uint& multiplicity [[buffer(3)]],
            constant uint& row_stride [[buffer(4)]],
            constant uint& target_offset [[buffer(5)]],
            uint2 gid [[thread_position_in_grid]])
        {
            const uint d = gid.x;
            const uint row = gid.y;
            if (d >= dim) return;
            const device bfloat* base = stream + ulong(row) * ulong(multiplicity * dim);
            float sum = 0.0f;
            for (uint m = 0u; m < multiplicity; ++m) {
                sum += float(base[m * dim + d]);
            }
            out[ulong(row) * ulong(row_stride) + ulong(target_offset) + d] =
                bfloat(sum / float(multiplicity));
        }
        """
}

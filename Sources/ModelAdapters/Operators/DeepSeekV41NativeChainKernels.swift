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
                        hostName: groupedBlockFP8Name, body: K.groupedBF16MatvecSource,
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
    static func compressorName(output: String = "bfloat") -> String {
        "v41c_compressor_step" + (output == "bfloat" ? "" : "_\(output)")
    }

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
        """

    static func ownInstantiations() -> String {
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
        instantiate(indexScoresName(rounding: true), "v41c_index_scores", ["true"])
        instantiate(indexScoresName(rounding: false), "v41c_index_scores", ["false"])
        return lines.joined(separator: "\n")
    }

    /// The library's whole source for a geometry.
    static func source(multiplicity: Int, headDimension: Int, hidden: Int) -> String {
        var parts = [
            "#include <metal_stdlib>",
            "#include <metal_simdgroup>",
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
        parts.append(ownInstantiations())
        return parts.joined(separator: "\n\n")
    }
}

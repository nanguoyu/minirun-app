import Darwin
import Foundation
import MLX
import MLXBridge
import Metal
import StorageCore

/// Raw quantized affine rows read directly from storage without creating
/// intermediate `MLXArray` wrappers.
struct Qwen4RawAffineRows {
    let packed: [UInt8]
    let scales: [UInt8]
    let biases: [UInt8]
    let rows: Int
    let values: Int
    let bits: Int
    let groupSize: Int
}

extension Qwen4Container {
    /// Reads the raw packed, scale, and bias bytes of `ids` from `embed_tokens`
    /// without wrapping them in `MLXArray`s. Charges ``reads`` identically to
    /// ``embeddingRows(_:)``.
    func readRawEmbeddingRows(_ ids: [Int]) throws -> Qwen4RawAffineRows {
        let parts = try manifest.module(config.layout.textPrefix + "embed_tokens")
        guard let quantization = parts.weight.quantization else {
            throw Qwen4Error.artifact("the embedding is not quantised")
        }
        guard parts.scales.dtype == "BF16", parts.biases.dtype == "BF16" else {
            throw Qwen4Error.unsupportedArchitecture(
                "native embedding: requires BF16 scales/biases, got \(parts.scales.dtype)/\(parts.biases.dtype)")
        }
        let vocabulary = parts.weight.shape[0]
        let rowBytes = [
            parts.weight.bytes / vocabulary,
            parts.scales.bytes / vocabulary,
            parts.biases.bytes / vocabulary,
        ]
        for id in ids {
            guard (0..<vocabulary).contains(id) else {
                throw Qwen4Error.operatorInput("token \(id) is outside the \(vocabulary)-row embedding")
            }
        }
        var cache = [Int: [[UInt8]]]()
        let unique = Set(ids).sorted()
        for (part, tensor) in [parts.weight, parts.scales, parts.biases].enumerated() {
            guard case .stream(let file, let offset) = tensor.placement else {
                throw Qwen4Error.artifact("\(tensor.name) is not in a deterministic stream")
            }
            let count = rowBytes[part]
            try fileAccess.withDescriptor(reference(file)) { descriptor in
                for id in unique {
                    var bytes = [UInt8](repeating: 0, count: count)
                    let started = MonotonicClock.now()
                    try bytes.withUnsafeMutableBytes { raw in
                        guard let base = raw.baseAddress else { return }
                        var done = 0
                        let fileOffset = offset + UInt64(id * count)
                        while done < count {
                            let rc = pread(descriptor, base + done, count - done, off_t(fileOffset) + off_t(done))
                            if rc < 0 {
                                if errno == EINTR { continue }
                                throw StorageCoreError.posix(operation: "pread", path: file, code: errno)
                            }
                            guard rc > 0 else {
                                throw StorageCoreError.shortTransfer(
                                    operation: "pread", path: file, offset: fileOffset + UInt64(done),
                                    expected: count - done, actual: 0)
                            }
                            done += rc
                        }
                    }
                    reads.record(.embedding, bytes: count, seconds: MonotonicClock.seconds(since: started))
                    cache[id, default: [[], [], []]][part] = bytes
                }
            }
        }
        var packed = [UInt8]()
        var scales = [UInt8]()
        var biases = [UInt8]()
        packed.reserveCapacity(ids.count * rowBytes[0])
        scales.reserveCapacity(ids.count * rowBytes[1])
        biases.reserveCapacity(ids.count * rowBytes[2])
        for id in ids {
            let entry = cache[id]!
            packed.append(contentsOf: entry[0])
            scales.append(contentsOf: entry[1])
            biases.append(contentsOf: entry[2])
        }
        return Qwen4RawAffineRows(
            packed: packed, scales: scales, biases: biases, rows: ids.count,
            values: config.hiddenSize, bits: quantization.bits, groupSize: quantization.groupSize)
    }
}

/// Metal kernels for native affine row dequantization (+ stream tiling) and
/// native PLE execution, matching MLX `Qwen4AffineRows` / `Qwen4Embedding` /
/// `Qwen4PLE` bit-for-bit.
enum Qwen4NativeEmbeddingAndPLEKernels {
    static let maximumRows = Qwen4NativeLayerRowsKernels.maximumRows

    static let source = """
        #include <metal_stdlib>
        using namespace metal;

        struct Q4NEDequantParams {
            int rows;
            int values;
            int bits;
            int groupSize;
            int packedRowBytes;
            int groupsPerRow;
            int streams;
            int float32Mode;
        };

        // Dequantizes `rows` affine rows of `values` elements into `[rows, streams * values]`
        // bfloat16, matching MLX `dequantize(..., mode=.affine)` bit-for-bit for 2, 3, 4, 5, 6, and 8 bits.
        kernel void q4ne_dequant_rows(
            const device uint8_t* packed [[buffer(0)]],
            const device bfloat* scales [[buffer(1)]],
            const device bfloat* biases [[buffer(2)]],
            device bfloat* out [[buffer(3)]],
            constant Q4NEDequantParams& p [[buffer(4)]],
            uint2 gid [[thread_position_in_grid]])
        {
            const int col = int(gid.x);
            const int row = int(gid.y);
            if (row >= p.rows || col >= p.values) return;

            const device uint8_t* rowPacked = packed + row * p.packedRowBytes;
            uint q = 0;
            if (p.bits == 8) {
                q = uint(rowPacked[col]);
            } else if (p.bits == 4) {
                const uint byteVal = uint(rowPacked[col >> 1]);
                q = ((col & 1) == 0) ? (byteVal & 0x0fu) : (byteVal >> 4);
            } else if (p.bits == 6) {
                const int bitOffset = col * 6;
                const int byteIdx = bitOffset >> 3;
                const int shift = bitOffset & 7;
                const uint lo = uint(rowPacked[byteIdx]);
                const uint hi = (shift > 2) ? uint(rowPacked[byteIdx + 1]) : 0u;
                q = ((lo | (hi << 8)) >> shift) & 0x3fu;
            } else if (p.bits == 5) {
                const int bitOffset = col * 5;
                const int byteIdx = bitOffset >> 3;
                const int shift = bitOffset & 7;
                const uint lo = uint(rowPacked[byteIdx]);
                const uint hi = (shift > 3) ? uint(rowPacked[byteIdx + 1]) : 0u;
                q = ((lo | (hi << 8)) >> shift) & 0x1fu;
            } else if (p.bits == 3) {
                const int bitOffset = col * 3;
                const int byteIdx = bitOffset >> 3;
                const int shift = bitOffset & 7;
                const uint lo = uint(rowPacked[byteIdx]);
                const uint hi = (shift > 5) ? uint(rowPacked[byteIdx + 1]) : 0u;
                q = ((lo | (hi << 8)) >> shift) & 0x07u;
            } else if (p.bits == 2) {
                const uint byteVal = uint(rowPacked[col >> 2]);
                q = (byteVal >> ((col & 3) * 2)) & 0x03u;
            }

            const int g = col / p.groupSize;
            const int gIdx = row * p.groupsPerRow + g;
            const bfloat s = scales[gIdx];
            const bfloat b = biases[gIdx];
            bfloat val;
            if (p.float32Mode != 0) {
                val = bfloat(float(s) * float(q) + float(b));
            } else {
                // MLX affine_dequantize<bfloat> (`quantized.h`) computes
                // `scale * d + bias` under default Metal math (fused float FMA
                // rounded once to bfloat).
                val = bfloat(metal::fma(float(s), float(q), float(b)));
            }

            const int outRowBase = row * p.streams * p.values;
            for (int st = 0; st < p.streams; ++st) {
                out[outRowBase + st * p.values + col] = val;
            }
        }

        // ---- Native PLE kernels ----

        constant int Q4NP_BITS [[function_constant(0)]];
        constant int Q4NP_GS [[function_constant(1)]];
        constant int Q4NP_ROWS [[function_constant(2)]];
        constant bool Q4NP_FAST [[function_constant(3)]];

        struct Q4NPParams {
            int T;
            int S;
            int D;
            int P;
            int kvOut;
            int keyOut;
            int valOut;
            int normMode;
            float eps;
            int convKernel;
            int dilation;
            int stateLength;
            int normTG;
            int normCached;
            int gateTG;
        };

        template <int bits, int wsize = 8>
        inline constexpr short q4np_pack_factor() {
            return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : wsize / bits);
        }

        template <int bits, int wsize = 8>
        inline constexpr short q4np_bytes_per_pack() {
            constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
            return power_of_2_bits ? (wsize / 8) : (bits == 5 ? 5 : 3);
        }

        template <typename U, int values_per_thread, int bits>
        inline U q4np_load_vector(const device bfloat* x, thread U* x_thread) {
            U sum = 0;
            if (bits == 4) {
                for (int i = 0; i < values_per_thread; i += 4) {
                    sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                    x_thread[i] = x[i];
                    x_thread[i + 1] = x[i + 1] / 16.0f;
                    x_thread[i + 2] = x[i + 2] / 256.0f;
                    x_thread[i + 3] = x[i + 3] / 4096.0f;
                }
            } else if (bits == 6) {
                for (int i = 0; i < values_per_thread; i += 4) {
                    sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                    x_thread[i] = x[i];
                    x_thread[i + 1] = x[i + 1] / 64.0f;
                    x_thread[i + 2] = x[i + 2] / 16.0f;
                    x_thread[i + 3] = x[i + 3] / 4.0f;
                }
            } else if (bits == 3 || bits == 5 || bits == 8) {
                for (int i = 0; i < values_per_thread; ++i) {
                    sum += x[i];
                    x_thread[i] = x[i];
                }
            }
            return sum;
        }

        template <typename U, int values_per_thread, int bits>
        inline U q4np_load_vector_safe(const device bfloat* x, thread U* x_thread, int N) {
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
                for (int i = 0; i < N; ++i) {
                    sum += x[i];
                    x_thread[i] = x[i];
                }
            }
            for (int i = N; i < values_per_thread; ++i) {
                x_thread[i] = 0;
            }
            return sum;
        }

        template <typename U, int values_per_thread, int bits>
        inline U q4np_qdot(
            const device uint8_t* w, const thread U* x_thread, U scale, U bias, U sum)
        {
            U accum = 0;
            if (bits == 3) {
                for (int i = 0; i < (values_per_thread / 8); ++i) {
                    const device uint8_t* wi = w + 3 * i;
                    const uint32_t u = uint32_t(wi[0]) | (uint32_t(wi[1]) << 8) | (uint32_t(wi[2]) << 16);
                    accum += x_thread[8 * i]     * U(u & 7u);
                    accum += x_thread[8 * i + 1] * U((u >> 3) & 7u);
                    accum += x_thread[8 * i + 2] * U((u >> 6) & 7u);
                    accum += x_thread[8 * i + 3] * U((u >> 9) & 7u);
                    accum += x_thread[8 * i + 4] * U((u >> 12) & 7u);
                    accum += x_thread[8 * i + 5] * U((u >> 15) & 7u);
                    accum += x_thread[8 * i + 6] * U((u >> 18) & 7u);
                    accum += x_thread[8 * i + 7] * U((u >> 21) & 7u);
                }
            } else if (bits == 4) {
                const device ushort2* ws = (const device ushort2*)w;
                for (int i = 0; i < (values_per_thread / 8); ++i) {
                    const ushort2 d = ws[i];
                    accum += (x_thread[8 * i]     * U(d.x & 0x000f) +
                              x_thread[8 * i + 1] * U(d.x & 0x00f0) +
                              x_thread[8 * i + 2] * U(d.x & 0x0f00) +
                              x_thread[8 * i + 3] * U(d.x & 0xf000));
                    accum += (x_thread[8 * i + 4] * U(d.y & 0x000f) +
                              x_thread[8 * i + 5] * U(d.y & 0x00f0) +
                              x_thread[8 * i + 6] * U(d.y & 0x0f00) +
                              x_thread[8 * i + 7] * U(d.y & 0xf000));
                }
            } else if (bits == 5) {
                for (int i = 0; i < (values_per_thread / 8); ++i) {
                    const device uint8_t* wi = w + 5 * i;
                    const uint32_t lo = uint32_t(wi[0]) | (uint32_t(wi[1]) << 8)
                        | (uint32_t(wi[2]) << 16) | (uint32_t(wi[3]) << 24);
                    const uint32_t hi = uint32_t(wi[4]);
                    accum += x_thread[8 * i]     * U(lo & 0x1fu);
                    accum += x_thread[8 * i + 1] * U((lo >> 5) & 0x1fu);
                    accum += x_thread[8 * i + 2] * U((lo >> 10) & 0x1fu);
                    accum += x_thread[8 * i + 3] * U((lo >> 15) & 0x1fu);
                    accum += x_thread[8 * i + 4] * U((lo >> 20) & 0x1fu);
                    accum += x_thread[8 * i + 5] * U((lo >> 25) & 0x1fu);
                    accum += x_thread[8 * i + 6] * U(((lo >> 30) | (hi << 2)) & 0x1fu);
                    accum += x_thread[8 * i + 7] * U((hi >> 3) & 0x1fu);
                }
            } else if (bits == 6) {
                for (int i = 0; i < (values_per_thread / 4); ++i) {
                    const device uint8_t* wi = w + 3 * i;
                    const uint8_t b0 = wi[0], b1 = wi[1], b2 = wi[2];
                    accum += U(b0 & 0x3f) * x_thread[4 * i];
                    accum += U(b0 & 0xc0) * x_thread[4 * i + 1];
                    accum += U(b1 & 0x0f) * x_thread[4 * i + 1] * 256.0f;
                    accum += U(b1 & 0xf0) * x_thread[4 * i + 2];
                    accum += U(b2 & 0x03) * x_thread[4 * i + 2] * 256.0f;
                    accum += U(b2 & 0xfc) * x_thread[4 * i + 3];
                }
            } else if (bits == 8) {
                const device uchar4* ws = (const device uchar4*)w;
                for (int i = 0; i < (values_per_thread / 4); ++i) {
                    const uchar4 d = ws[i];
                    accum += x_thread[4 * i]     * U(d.x);
                    accum += x_thread[4 * i + 1] * U(d.y);
                    accum += x_thread[4 * i + 2] * U(d.z);
                    accum += x_thread[4 * i + 3] * U(d.w);
                }
            }
            return scale * accum + sum * bias;
        }

        template <typename U, int values_per_thread, int bits>
        inline U q4np_qdot_safe(
            const device uint8_t* w, const thread U* x_thread, U scale, U bias, U sum, int N)
        {
            U accum = 0;
            if (bits == 3) {
                for (int i = 0; i < (N / 8); ++i) {
                    const device uint8_t* wi = w + 3 * i;
                    const uint32_t u = uint32_t(wi[0]) | (uint32_t(wi[1]) << 8) | (uint32_t(wi[2]) << 16);
                    accum += x_thread[8 * i]     * U(u & 7u);
                    accum += x_thread[8 * i + 1] * U((u >> 3) & 7u);
                    accum += x_thread[8 * i + 2] * U((u >> 6) & 7u);
                    accum += x_thread[8 * i + 3] * U((u >> 9) & 7u);
                    accum += x_thread[8 * i + 4] * U((u >> 12) & 7u);
                    accum += x_thread[8 * i + 5] * U((u >> 15) & 7u);
                    accum += x_thread[8 * i + 6] * U((u >> 18) & 7u);
                    accum += x_thread[8 * i + 7] * U((u >> 21) & 7u);
                }
            } else if (bits == 4) {
                const device uint16_t* ws = (const device uint16_t*)w;
                for (int i = 0; i < (N / 4); ++i) {
                    const uint16_t d = ws[i];
                    accum += (x_thread[4 * i]     * U(d & 0x000f) +
                              x_thread[4 * i + 1] * U(d & 0x00f0) +
                              x_thread[4 * i + 2] * U(d & 0x0f00) +
                              x_thread[4 * i + 3] * U(d & 0xf000));
                }
            } else if (bits == 5) {
                for (int i = 0; i < (N / 8); ++i) {
                    const device uint8_t* wi = w + 5 * i;
                    const uint32_t lo = uint32_t(wi[0]) | (uint32_t(wi[1]) << 8)
                        | (uint32_t(wi[2]) << 16) | (uint32_t(wi[3]) << 24);
                    const uint32_t hi = uint32_t(wi[4]);
                    accum += x_thread[8 * i]     * U(lo & 0x1fu);
                    accum += x_thread[8 * i + 1] * U((lo >> 5) & 0x1fu);
                    accum += x_thread[8 * i + 2] * U((lo >> 10) & 0x1fu);
                    accum += x_thread[8 * i + 3] * U((lo >> 15) & 0x1fu);
                    accum += x_thread[8 * i + 4] * U((lo >> 20) & 0x1fu);
                    accum += x_thread[8 * i + 5] * U((lo >> 25) & 0x1fu);
                    accum += x_thread[8 * i + 6] * U(((lo >> 30) | (hi << 2)) & 0x1fu);
                    accum += x_thread[8 * i + 7] * U((hi >> 3) & 0x1fu);
                }
            } else if (bits == 6) {
                for (int i = 0; i < (N / 4); ++i) {
                    const device uint8_t* wi = w + 3 * i;
                    const uint8_t b0 = wi[0], b1 = wi[1], b2 = wi[2];
                    accum += U(b0 & 0x3f) * x_thread[4 * i];
                    accum += U(b0 & 0xc0) * x_thread[4 * i + 1];
                    accum += U(b1 & 0x0f) * x_thread[4 * i + 1] * 256.0f;
                    accum += U(b1 & 0xf0) * x_thread[4 * i + 2];
                    accum += U(b2 & 0x03) * x_thread[4 * i + 2] * 256.0f;
                    accum += U(b2 & 0xfc) * x_thread[4 * i + 3];
                }
            } else if (bits == 8) {
                for (int i = 0; i < N; ++i) {
                    accum += x_thread[i] * U(w[i]);
                }
            }
            return scale * accum + sum * bias;
        }

        template <int BITS, bool FAST>
        inline void q4np_matvec_impl(
            const device bfloat* x,
            const device uint8_t* w,
            const device bfloat* scales,
            const device bfloat* biases,
            device bfloat* y,
            int K, int outRows, int yRowStride, int yColOffset,
            uint tgid, uint sgid, uint lane)
        {
            constexpr int pack_factor = q4np_pack_factor<BITS, 32>();
            constexpr int bytes_per_pack = q4np_bytes_per_pack<BITS, 32>();
            constexpr int packs_per_thread = FAST ? 2 : 1;
            constexpr int values_per_thread = pack_factor * packs_per_thread;
            constexpr int block_size = values_per_thread * 32;
            const int gs = Q4NP_GS;
            const int rows = Q4NP_ROWS;
            const int scale_step = gs / values_per_thread;

            const int row0 = int(tgid * 2 + sgid) * 4;
            if (row0 >= outRows) return;
            const int in_vec_size_w = K * bytes_per_pack / pack_factor;
            const int in_vec_size_g = K / gs;
            int off_w[4];
            int off_g[4];
            for (int r = 0; r < 4; ++r) {
                const int row = min(row0 + r, outRows - 1);
                off_w[r] = row * in_vec_size_w;
                off_g[r] = row * in_vec_size_g;
            }
            float result[32];
            for (int i = 0; i < rows * 4; ++i) result[i] = 0.0f;

            thread float x_thread[values_per_thread];
            if (FAST) {
                const device uint8_t* ws = w + lane * packs_per_thread * bytes_per_pack;
                const device bfloat* sc = scales + int(lane) / scale_step;
                const device bfloat* bi = biases + int(lane) / scale_step;
                for (int k = 0; k < K; k += block_size) {
                    for (int t = 0; t < rows; ++t) {
                        const device bfloat* xs = x + t * K + k + lane * values_per_thread;
                        float sum = q4np_load_vector<float, values_per_thread, BITS>(xs, x_thread);
                        for (int r = 0; r < 4; ++r) {
                            result[t * 4 + r] += q4np_qdot<float, values_per_thread, BITS>(
                                ws + off_w[r], x_thread, float(sc[off_g[r]]), float(bi[off_g[r]]), sum);
                        }
                    }
                    ws += block_size * bytes_per_pack / pack_factor;
                    sc += block_size / gs;
                    bi += block_size / gs;
                }
            } else {
                for (int k = 0; k < K; k += block_size) {
                    const int elem = k + int(lane) * values_per_thread;
                    const int rem = max(0, min(values_per_thread, K - elem));
                    if (rem > 0) {
                        const device uint8_t* ws = w + (elem / pack_factor) * bytes_per_pack;
                        const device bfloat* sc = scales + (elem / gs);
                        const device bfloat* bi = biases + (elem / gs);
                        for (int t = 0; t < rows; ++t) {
                            const device bfloat* xs = x + t * K + elem;
                            float sum = q4np_load_vector_safe<float, values_per_thread, BITS>(xs, x_thread, rem);
                            for (int r = 0; r < 4; ++r) {
                                result[t * 4 + r] += q4np_qdot_safe<float, values_per_thread, BITS>(
                                    ws + off_w[r], x_thread, float(sc[off_g[r]]), float(bi[off_g[r]]), sum, rem);
                            }
                        }
                    }
                }
            }
            for (int t = 0; t < rows; ++t) {
                for (int r = 0; r < 4; ++r) {
                    float total = simd_sum(result[t * 4 + r]);
                    if (lane == 0 && row0 + r < outRows) {
                        y[t * yRowStride + yColOffset + row0 + r] = bfloat(total);
                    }
                }
            }
        }

        // Affine projection for PLE key_proj / value_proj / mergedKeyValue.
        // Grid: (ceil(outRows / 8), 1, 1), TG: (64, 1, 1).
        kernel void q4np_affine_proj(
            const device bfloat* x [[buffer(0)]],
            const device uint8_t* w [[buffer(1)]],
            const device bfloat* scales [[buffer(2)]],
            const device bfloat* biases [[buffer(3)]],
            device bfloat* y [[buffer(4)]],
            constant Q4NPParams& p [[buffer(5)]],
            constant int& outRows [[buffer(6)]],
            constant int& yRowStride [[buffer(7)]],
            constant int& yColOffset [[buffer(8)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint sgid [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            #define Q4NP_CALL(B, F) \
                q4np_matvec_impl<B, F>(x, w, scales, biases, y, p.P, outRows, yRowStride, yColOffset, tgid, sgid, lane)
            #define Q4NP_F(B) \
                if (Q4NP_FAST) { Q4NP_CALL(B, true); } else { Q4NP_CALL(B, false); }
            if (Q4NP_BITS == 4) { Q4NP_F(4); }
            else if (Q4NP_BITS == 6) { Q4NP_F(6); }
            else if (Q4NP_BITS == 5) { Q4NP_F(5); }
            else if (Q4NP_BITS == 3) { Q4NP_F(3); }
            else { Q4NP_F(8); }
            #undef Q4NP_F
            #undef Q4NP_CALL
        }

        // Exact match to Qwen4MetalKernels.rmsNormKernel (grouped RMSNorm).
        // Grid: (1, T * S, 1), TG: (normTG, 1, 1).
        kernel void q4np_grouped_rms_norm(
            const device bfloat* x [[buffer(0)]],
            const device bfloat* w [[buffer(1)]],
            device bfloat* out [[buffer(2)]],
            constant Q4NPParams& p [[buffer(3)]],
            constant int& xRowStride [[buffer(4)]],
            uint tid [[thread_position_in_threadgroup]],
            uint row [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]],
            uint sgid [[simdgroup_index_in_threadgroup]])
        {
            // Note: row is in [0, T * S).
            const int t = int(row) / p.S;
            const int s = int(row) % p.S;
            const int G = p.D;
            const int TG = p.normTG;
            const int numSimds = TG / 32;
            const uint x_base = uint(t * xRowStride + s * G);
            const uint w_base = uint(s * G);
            const uint out_base = uint((t * p.S + s) * G);

            threadgroup float tg_sum[8];
            float local_sq = 0.0f;
            float vals[8];
            if (p.normCached != 0) {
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
            if (numSimds > 1) {
                if (lane == 0) tg_sum[sgid] = sum_sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                sum_sq = 0.0f;
                for (int k = 0; k < numSimds; ++k) sum_sq += tg_sum[k];
            }
            const float inv_rms = metal::rsqrt(sum_sq / float(G) + p.eps);

            if (p.normCached != 0) {
                int slot = 0;
                for (int i = int(tid); i < G; i += TG) {
                    float v = vals[slot++];
                    float wf = float(w[w_base + uint(i)]);
                    if (p.normMode == 0) {
                        out[out_base + uint(i)] = bfloat(v * inv_rms * (wf + 1.0f));
                    } else if (p.normMode == 1) {
                        out[out_base + uint(i)] = bfloat(v * inv_rms * wf);
                    } else {
                        bfloat n_t = bfloat(v * inv_rms);
                        bfloat w_t = bfloat(wf);
                        out[out_base + uint(i)] = bfloat(float(n_t) * float(w_t));
                    }
                }
            } else {
                for (int i = int(tid); i < G; i += TG) {
                    float v = float(x[x_base + uint(i)]);
                    float wf = float(w[w_base + uint(i)]);
                    if (p.normMode == 0) {
                        out[out_base + uint(i)] = bfloat(v * inv_rms * (wf + 1.0f));
                    } else if (p.normMode == 1) {
                        out[out_base + uint(i)] = bfloat(v * inv_rms * wf);
                    } else {
                        bfloat n_t = bfloat(v * inv_rms);
                        bfloat w_t = bfloat(wf);
                        out[out_base + uint(i)] = bfloat(float(n_t) * float(w_t));
                    }
                }
            }
        }

        // MLX's Sigmoid::operator()(bfloat) (`unary_ops.h` + `bf16_math.h`):
        // every intermediate (`abs`, `exp`, `1 + exp`, `1 / denom`, `1 - y`)
        // rounds in `bfloat`.
        inline bfloat q4np_sigmoid_bf16(bfloat x) {
            bfloat ax = bfloat(metal::fabs(float(x)));
            bfloat ex = bfloat(metal::exp(float(ax)));
            bfloat denom = bfloat(1.0f) + ex;
            bfloat y = bfloat(1.0f) / denom;
            return (float(x) < 0.0f) ? y : (bfloat(1.0f) - y);
        }

        // Computes PLE gate and gated value for one (t, s) stream, matching
        // MLX's `row_reduce_looped<bfloat, bfloat, Sum, 4>` reduction order and
        // `bfloat` accumulation bit-for-bit:
        //   g = sum_d bf16(keys[d] * queries[d]) / sqrt(D)
        //   g = sign(g) * sqrt(max(|g|, 1e-6))
        //   gated[t, s, d] = sigmoid(g) * values[t, d]
        // Grid: (S, T, 1), TG: (gateTG, 1, 1).
        kernel void q4np_gate_value(
            const device bfloat* keys [[buffer(0)]],
            const device bfloat* queries [[buffer(1)]],
            const device bfloat* kv [[buffer(2)]],
            device bfloat* gated [[buffer(3)]],
            constant Q4NPParams& p [[buffer(4)]],
            uint2 tid2 [[thread_position_in_threadgroup]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]],
            uint sgid [[simdgroup_index_in_threadgroup]])
        {
            const uint tid = tid2.x;
            const int s = int(tgid.x);
            const int t = int(tgid.y);
            const int D = p.D;
            const int TG = p.gateTG;
            const int numSimds = TG / 32;
            const uint base = uint((t * p.S + s) * D);
            const uint valBase = uint(t * p.kvOut + p.keyOut);

            threadgroup bfloat tg_sum[32];
            bfloat total = bfloat(0.0f);
            const int stride = TG * 4;
            const int blocks = D / stride;
            const int extra = D % stride;
            int offset = int(tid) * 4;
            for (int blk = 0; blk < blocks; ++blk) {
                for (int j = 0; j < 4; ++j) {
                    const uint idx = base + uint(offset + j);
                    const bfloat prod = keys[idx] * queries[idx];
                    total = prod + total;
                }
                offset += stride;
            }
            const int tailIdx = int(tid) * 4;
            if (tailIdx + 4 <= extra) {
                for (int j = 0; j < 4; ++j) {
                    const uint idx = base + uint(offset + j);
                    const bfloat prod = keys[idx] * queries[idx];
                    total = prod + total;
                }
            } else {
                for (int j = 0; tailIdx + j < extra; ++j) {
                    const uint idx = base + uint(offset + j);
                    const bfloat prod = keys[idx] * queries[idx];
                    total = prod + total;
                }
            }

            total = bfloat(simd_sum(float(total)));
            if (numSimds > 1) {
                if (lane == 0) tg_sum[sgid] = total;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                bfloat v = (int(tid) < numSimds) ? tg_sum[tid] : bfloat(0.0f);
                bfloat reduced = bfloat(simd_sum(float(v)));
                if (tid == 0) tg_sum[0] = reduced;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                total = tg_sum[0];
            } else {
                if (lane == 0) tg_sum[0] = total;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                total = tg_sum[0];
            }

            // Match MLX BF16 ops: sum -> bfloat, div by sqrt(D) -> bfloat,
            // sign * sqrt(max(|g|, 1e-6)) -> bfloat, sigmoid -> bfloat.
            bfloat sumBF = total;
            bfloat denomBF = bfloat(metal::sqrt(float(D)));
            bfloat g = sumBF / denomBF;
            float gf = float(g);
            bfloat sgn = (gf > 0.0f) ? bfloat(1.0f) : ((gf < 0.0f) ? bfloat(-1.0f) : bfloat(0.0f));
            bfloat mag = bfloat(fmax(fabs(gf), float(bfloat(1e-6f))));
            bfloat root = bfloat(metal::sqrt(float(mag)));
            bfloat g2 = sgn * root;
            bfloat sig = q4np_sigmoid_bf16(g2);

            for (int i = int(tid); i < D; i += TG) {
                gated[base + uint(i)] = sig * kv[valBase + uint(i)];
            }
        }

        // Causal dilated depthwise conv1d + SiLU + gated residual + hidden addition:
        //   out[t, c] = gated[t, c] + silu(sum_j convWeight[c, j] * window[t + j * dilation, c])
        //   after[t, c] = before[t, c] + out[t, c]
        // Grid: (S * D, T, 1)
        kernel void q4np_conv_silu_add(
            const device bfloat* window [[buffer(0)]],
            const device bfloat* convWeight [[buffer(1)]],
            const device bfloat* gated [[buffer(2)]],
            const device bfloat* before [[buffer(3)]],
            device bfloat* after [[buffer(4)]],
            constant Q4NPParams& p [[buffer(5)]],
            uint2 gid [[thread_position_in_grid]])
        {
            const int C = p.S * p.D;
            const int c = int(gid.x);
            const int t = int(gid.y);
            if (c >= C || t >= p.T) return;

            float acc = 0.0f;
            const uint wBase = uint(c * p.convKernel);
            for (int j = 0; j < p.convKernel; ++j) {
                const uint row = uint(t + j * p.dilation);
                acc += float(window[row * uint(C) + uint(c)]) * float(convWeight[wBase + uint(j)]);
            }
            const bfloat convOut = bfloat(acc);
            const bfloat sig = q4np_sigmoid_bf16(convOut);
            const bfloat silu = convOut * sig;
            const uint idx = uint(t * C + c);
            const bfloat pleOut = gated[idx] + silu;
            after[idx] = before[idx] + pleOut;
        }
        """
}

/// Native Metal affine embedding dequantization (+ optional stream tiling),
/// sharing ``Qwen4NativeLayer/Kernels``'s command queue and `MTLBinaryArchive`.
final class Qwen4NativeEmbedding {
    static let maximumRows = Qwen4NativeEmbeddingAndPLEKernels.maximumRows

    struct DequantParams {
        var rows: Int32
        var values: Int32
        var bits: Int32
        var groupSize: Int32
        var packedRowBytes: Int32
        var groupsPerRow: Int32
        var streams: Int32
        var float32Mode: Int32
    }

    let kernels: Qwen4NativeLayer.Kernels
    let pipelineCache: Qwen4NativePipelineCache
    let dequantPipeline: MTLComputePipelineState
    private var stagingBuffer: MTLBuffer
    private var stagingCapacity: Int
    private var registeredBuffer: MTLBuffer?

    var allocatedBytes: Int { stagingBuffer.length }

    init(
        kernels: Qwen4NativeLayer.Kernels,
        initialStagingBytes: Int = 16384
    ) throws {
        let device = kernels.device
        let (library, cache) = try kernels.embedPLELibraryAndCache()
        guard let fn = library.makeFunction(name: "q4ne_dequant_rows") else {
            throw Qwen4Error.unsupportedArchitecture("native embedding: missing q4ne_dequant_rows")
        }
        let pipeline = try cache.makeComputePipelineState(function: fn)

        let cap = Swift.max(16, initialStagingBytes)
        guard let staging = device.makeBuffer(length: cap, options: kernels.sharedBufferOptions) else {
            throw Qwen4Error.operatorInput("native embedding: no staging buffer of \(cap) B")
        }
        self.kernels = kernels
        self.pipelineCache = cache
        self.dequantPipeline = pipeline
        self.stagingBuffer = staging
        self.stagingCapacity = cap
        if let residency = kernels.residency {
            registeredBuffer = staging
            residency.add([staging], commit: true)
        }
    }

    deinit {
        if let buf = registeredBuffer {
            kernels.residency?.remove([buf], commit: true)
        }
    }

    struct Staged {
        let buffer: MTLBuffer
        let packedOffset: Int
        let scalesOffset: Int
        let biasesOffset: Int
        let params: DequantParams
    }

    /// Stages raw affine rows into the shared Metal staging buffer.
    func stage(
        _ raw: Qwen4RawAffineRows,
        streams: Int,
        mode: Qwen4RowDequantization
    ) throws -> Staged {
        guard [2, 3, 4, 5, 6, 8].contains(raw.bits), raw.values % raw.groupSize == 0 else {
            throw Qwen4Error.unsupportedArchitecture(
                "native embedding: unsupported \(raw.bits)-bit g\(raw.groupSize)")
        }
        func align16(_ n: Int) -> Int { (n + 15) & ~15 }
        let packedOffset = 0
        let scalesOffset = align16(raw.packed.count)
        let biasesOffset = scalesOffset + align16(raw.scales.count)
        let needed = biasesOffset + align16(raw.biases.count)
        if needed > stagingCapacity {
            guard let next = kernels.device.makeBuffer(
                length: needed, options: kernels.sharedBufferOptions)
            else {
                throw Qwen4Error.operatorInput("native embedding: no staging buffer of \(needed) B")
            }
            if let old = registeredBuffer {
                kernels.residency?.replace(removing: [old], adding: [next], commit: true)
                registeredBuffer = next
            }
            stagingBuffer = next
            stagingCapacity = needed
        }
        let dst = stagingBuffer.contents()
        raw.packed.withUnsafeBytes {
            if let base = $0.baseAddress, !$0.isEmpty {
                (dst + packedOffset).copyMemory(from: base, byteCount: $0.count)
            }
        }
        raw.scales.withUnsafeBytes {
            if let base = $0.baseAddress, !$0.isEmpty {
                (dst + scalesOffset).copyMemory(from: base, byteCount: $0.count)
            }
        }
        raw.biases.withUnsafeBytes {
            if let base = $0.baseAddress, !$0.isEmpty {
                (dst + biasesOffset).copyMemory(from: base, byteCount: $0.count)
            }
        }
        let packedRowBytes = raw.values * raw.bits / 8
        let groupsPerRow = raw.values / raw.groupSize
        let params = DequantParams(
            rows: Int32(raw.rows),
            values: Int32(raw.values),
            bits: Int32(raw.bits),
            groupSize: Int32(raw.groupSize),
            packedRowBytes: Int32(packedRowBytes),
            groupsPerRow: Int32(groupsPerRow),
            streams: Int32(streams),
            float32Mode: mode == .float32 ? 1 : 0)
        return Staged(
            buffer: stagingBuffer, packedOffset: packedOffset, scalesOffset: scalesOffset,
            biasesOffset: biasesOffset, params: params)
    }

    /// Encodes affine row dequantization (and optional `streams` tiling) into
    /// `encoder`, writing `[rows, streams * values]` BF16 to `output`.
    func encode(
        into encoder: MTLComputeCommandEncoder,
        staged: Staged,
        output: Qwen4NativeLayer.Ref
    ) {
        var params = staged.params
        encoder.setComputePipelineState(dequantPipeline)
        encoder.setBuffer(staged.buffer, offset: staged.packedOffset, index: 0)
        encoder.setBuffer(staged.buffer, offset: staged.scalesOffset, index: 1)
        encoder.setBuffer(staged.buffer, offset: staged.biasesOffset, index: 2)
        encoder.setBuffer(output.buffer, offset: output.offset, index: 3)
        encoder.setBytes(&params, length: MemoryLayout<DequantParams>.stride, index: 4)
        let values = Int(params.values)
        let rows = Int(params.rows)
        let tgW = Swift.min(256, Swift.max(32, values))
        let groupsX = (values + tgW - 1) / tgW
        encoder.dispatchThreadgroups(
            MTLSize(width: groupsX, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgW, height: 1, depth: 1))
    }

    /// Standalone run returning `[rows, streams * values]` BF16 (for unit tests).
    func dequantize(
        _ raw: Qwen4RawAffineRows,
        streams: Int = 1,
        mode: Qwen4RowDequantization = .scaleDType
    ) throws -> MLXArray {
        let staged = try stage(raw, streams: streams, mode: mode)
        let outBytes = Swift.max(16, raw.rows * streams * raw.values * 2)
        guard let outBuf = kernels.device.makeBuffer(
            length: outBytes, options: kernels.sharedBufferOptions)
        else {
            throw Qwen4Error.operatorInput("native embedding: no output buffer of \(outBytes) B")
        }
        try withExtendedLifetime((self, outBuf)) {
            _ = try Qwen4NativeLayer.run(on: kernels) { cb in
                guard let enc = kernels.makeComputeEncoder(on: cb) else {
                    throw Qwen4Error.operatorInput("native embedding: no compute encoder")
                }
                self.encode(into: enc, staged: staged, output: Qwen4NativeLayer.Ref(outBuf))
                enc.endEncoding()
            }
        }
        return Qwen4NativeLayer.array(outBuf, [raw.rows, streams * raw.values], .bfloat16)
    }
}

/// Native Metal PLE operator executing at the split layer on
/// ``Qwen4NativeLayer/Kernels``'s command queue with 0 MLX GPU syncs.
final class Qwen4NativePLE {
    static let maximumRows = Qwen4NativeEmbeddingAndPLEKernels.maximumRows

    struct Parameters {
        var T: Int32
        var S: Int32
        var D: Int32
        var P: Int32
        var kvOut: Int32
        var keyOut: Int32
        var valOut: Int32
        var normMode: Int32
        var eps: Float
        var convKernel: Int32
        var dilation: Int32
        var stateLength: Int32
        var normTG: Int32
        var normCached: Int32
        var gateTG: Int32
    }

    private struct BoundMatrix {
        let packed: Qwen4NativeLayer.Ref
        let scales: Qwen4NativeLayer.Ref
        let biases: Qwen4NativeLayer.Ref
        let outFeatures: Int
        let inFeatures: Int
        let bits: Int
        let groupSize: Int
        let fast: Bool
    }

    let kernels: Qwen4NativeLayer.Kernels
    let pipelineCache: Qwen4NativePipelineCache
    private let library: MTLLibrary
    private let binder: Qwen4NativeLayer.WeightBinder

    let streams: Int
    let hidden: Int
    let inFeatures: Int
    let convKernel: Int
    let dilation: Int
    let stateLength: Int
    let normMode: Int32
    let eps: Float
    private let normTG: Int
    private let normCached: Int
    private let gateTG: Int

    private let mergedKV: BoundMatrix?
    private let keyProj: BoundMatrix?
    private let valueProj: BoundMatrix?
    private let normKey: Qwen4NativeLayer.Ref
    private let normQuery: Qwen4NativeLayer.Ref
    private let normConv: Qwen4NativeLayer.Ref
    private let convWeight: Qwen4NativeLayer.Ref

    private let dequantPipeline: MTLComputePipelineState
    private let normPipeline: MTLComputePipelineState
    private let gateValuePipeline: MTLComputePipelineState
    private let convSiLUAddPipeline: MTLComputePipelineState
    private var projPipelines: [String: MTLComputePipelineState] = [:]

    // Reusable buffers sized for `rowCapacity` (`defaultRows = 4` initially, grown to `maximumRows = 8` on demand).
    private var rowCapacity: Int
    private var ngramRawStaging: MTLBuffer
    private var ngramEmbed: MTLBuffer
    private var kvBuf: MTLBuffer
    private var keysBuf: MTLBuffer
    private var queriesBuf: MTLBuffer
    private var gatedBuf: MTLBuffer
    /// `[stateLength + rowCapacity, S * D]` BF16 shared buffer holding the
    /// previous convolution state rows followed by the pass's newly normed rows.
    private var convWindowBuf: MTLBuffer
    private var registeredResidencyBuffers: [MTLBuffer] = []

    var copiedWeightBytes: Int { binder.copiedBytes }
    var allocatedBytes: Int {
        binder.copiedBytes
            + ngramRawStaging.length + ngramEmbed.length + kvBuf.length
            + keysBuf.length + queriesBuf.length + gatedBuf.length + convWindowBuf.length
    }

    static func supports(weights: Qwen4PLE.Weights) -> Bool {
        let S = weights.streams
        let D = weights.hidden
        guard S >= 1, S <= 8, D > 0, weights.kernel >= 1, weights.dilation >= 1 else {
            return false
        }
        guard weights.normKey.dtype == .bfloat16,
            weights.normQuery.dtype == .bfloat16,
            weights.normConv.dtype == .bfloat16
        else { return false }
        let mats: [AffineWeights] =
            weights.mergedKeyValue.map { [$0] } ?? [weights.keyProjection, weights.valueProjection]
        for m in mats {
            guard m.experts == nil,
                [3, 4, 5, 6, 8].contains(m.bits),
                [32, 64, 128].contains(m.groupSize),
                m.inFeatures % m.groupSize == 0,
                (m.inFeatures * m.bits) % 32 == 0,
                m.scales.dtype == .bfloat16,
                m.biases.dtype == .bfloat16
            else { return false }
        }
        return true
    }

    init(
        weights: Qwen4PLE.Weights,
        convention: Qwen4NormWeightConvention,
        eps: Float,
        kernels: Qwen4NativeLayer.Kernels,
        registerInResidency: Bool = true
    ) throws {
        guard Self.supports(weights: weights) else {
            throw Qwen4Error.unsupportedArchitecture("native PLE: unsupported weights/quantization")
        }
        let device = kernels.device
        let (library, cache) = try kernels.embedPLELibraryAndCache()

        let binder = Qwen4NativeLayer.WeightBinder(
            device: device, bufferOptions: kernels.sharedBufferOptions)
        func bindMatrix(_ w: AffineWeights, _ name: String) throws -> BoundMatrix {
            let packed = try binder.bind(w.packed, "\(name) packed")
            let scales = try binder.bind(w.scales, "\(name) scales")
            let biases = try binder.bind(w.biases, "\(name) biases")
            let fast = w.outFeatures % 8 == 0 && w.inFeatures % 512 == 0
            return BoundMatrix(
                packed: packed, scales: scales, biases: biases,
                outFeatures: w.outFeatures, inFeatures: w.inFeatures,
                bits: w.bits, groupSize: w.groupSize, fast: fast)
        }
        let mergedKV = try weights.mergedKeyValue.map { try bindMatrix($0, "ple merged_kv") }
        let keyProj = mergedKV == nil ? try bindMatrix(weights.keyProjection, "ple key_proj") : nil
        let valueProj = mergedKV == nil ? try bindMatrix(weights.valueProjection, "ple value_proj") : nil
        let normKey = try binder.bind(weights.normKey, "ple norm_key")
        let normQuery = try binder.bind(weights.normQuery, "ple norm_query")
        let normConv = try binder.bind(weights.normConv, "ple norm_conv")
        let convBF16 = weights.convolution.dtype == .bfloat16
            ? weights.convolution : weights.convolution.asType(.bfloat16)
        let convWeight = try binder.bind(convBF16, "ple conv")

        guard let deqFn = library.makeFunction(name: "q4ne_dequant_rows"),
            let normFn = library.makeFunction(name: "q4np_grouped_rms_norm"),
            let gateFn = library.makeFunction(name: "q4np_gate_value"),
            let convFn = library.makeFunction(name: "q4np_conv_silu_add")
        else {
            throw Qwen4Error.unsupportedArchitecture("native PLE: missing Metal functions")
        }
        let dequantPipeline = try cache.makeComputePipelineState(function: deqFn)
        let normPipeline = try cache.makeComputePipelineState(function: normFn)
        let gateValuePipeline = try cache.makeComputePipelineState(function: gateFn)
        let convSiLUAddPipeline = try cache.makeComputePipelineState(function: convFn)

        let S = weights.streams
        let D = weights.hidden
        let P = weights.keyProjection.inFeatures
        let width = S * D
        let initRows = Qwen4NativeLayerRowsKernels.defaultRows
        let stateLen = weights.stateLength

        let tg: Int
        if D <= 256 { tg = 32 } else if D <= 1024 { tg = 128 } else { tg = 256 }
        let cached = (D <= tg * 8) ? 1 : 0
        // Matches MLX `threadgroup_size_from_row_size(D)` in `reduce.cpp`.
        let gTG: Int
        if D <= 512 {
            gTG = 32
        } else if D <= 1024 {
            gTG = 128
        } else {
            let rounded = (((D + 3) / 4 + 31) / 32) * 32
            gTG = Swift.min(1024, rounded)
        }

        let shared = kernels.sharedBufferOptions
        let priv = kernels.privateBufferOptions
        func makeBuf(_ bytes: Int, options: MTLResourceOptions) throws -> MTLBuffer {
            guard let buf = device.makeBuffer(length: Swift.max(16, bytes), options: options) else {
                throw Qwen4Error.operatorInput("native PLE: no buffer of \(bytes) B")
            }
            return buf
        }

        // Conservative initial n-gram raw staging: initRows * (P bytes packed + P/16*2 scales + P/16*2 biases).
        let rawInit = Swift.max(4096, initRows * (P + (P / 16) * 4 + 64))
        self.kernels = kernels
        self.pipelineCache = cache
        self.library = library
        self.binder = binder
        self.streams = S
        self.hidden = D
        self.inFeatures = P
        self.convKernel = weights.kernel
        self.dilation = weights.dilation
        self.stateLength = stateLen
        self.normMode = convention == .offsetOne ? 0 : 2
        self.eps = eps
        self.normTG = tg
        self.normCached = cached
        self.gateTG = gTG
        self.mergedKV = mergedKV
        self.keyProj = keyProj
        self.valueProj = valueProj
        self.normKey = normKey
        self.normQuery = normQuery
        self.normConv = normConv
        self.convWeight = convWeight
        self.dequantPipeline = dequantPipeline
        self.normPipeline = normPipeline
        self.gateValuePipeline = gateValuePipeline
        self.convSiLUAddPipeline = convSiLUAddPipeline
        self.rowCapacity = initRows

        self.ngramRawStaging = try makeBuf(rawInit, options: shared)
        self.ngramEmbed = try makeBuf(initRows * P * 2, options: priv)
        self.kvBuf = try makeBuf(initRows * (width + D) * 2, options: priv)
        self.keysBuf = try makeBuf(initRows * width * 2, options: priv)
        self.queriesBuf = try makeBuf(initRows * width * 2, options: priv)
        self.gatedBuf = try makeBuf(initRows * width * 2, options: priv)
        self.convWindowBuf = try makeBuf((stateLen + initRows) * width * 2, options: shared)

        // Precompile row = 1 projection pipeline(s).
        for m in [mergedKV, keyProj, valueProj].compactMap({ $0 }) {
            _ = try projPipeline(for: m, rows: 1)
        }
        cache.flush()

        if registerInResidency, let residency = kernels.residency {
            let list = residencyBuffers
            registeredResidencyBuffers = list
            residency.add(list, commit: true)
        }
    }

    deinit {
        if !registeredResidencyBuffers.isEmpty {
            kernels.residency?.remove(registeredResidencyBuffers, commit: true)
        }
    }

    var residencyBuffers: [MTLBuffer] {
        binder.buffers + [ngramRawStaging, ngramEmbed, kvBuf, keysBuf, queriesBuf, gatedBuf, convWindowBuf]
    }

    func ensureRowCapacity(_ rows: Int) throws {
        guard rows > rowCapacity else { return }
        guard rows <= Self.maximumRows else {
            throw Qwen4Error.operatorInput("native PLE: \(rows) tokens outside 1...\(Self.maximumRows)")
        }
        let target = Self.maximumRows
        let width = streams * hidden
        let shared = kernels.sharedBufferOptions
        let priv = kernels.privateBufferOptions
        func makeBuf(_ bytes: Int, options: MTLResourceOptions) throws -> MTLBuffer {
            guard let buf = kernels.device.makeBuffer(length: Swift.max(16, bytes), options: options) else {
                throw Qwen4Error.operatorInput("native PLE: no buffer of \(bytes) B")
            }
            return buf
        }
        let newNgramEmbed = try makeBuf(target * inFeatures * 2, options: priv)
        let newKvBuf = try makeBuf(target * (width + hidden) * 2, options: priv)
        let newKeysBuf = try makeBuf(target * width * 2, options: priv)
        let newQueriesBuf = try makeBuf(target * width * 2, options: priv)
        let newGatedBuf = try makeBuf(target * width * 2, options: priv)
        let newConvWindowBuf = try makeBuf((stateLength + target) * width * 2, options: shared)

        let oldBuffers = [ngramEmbed, kvBuf, keysBuf, queriesBuf, gatedBuf, convWindowBuf]
        let newBuffers = [newNgramEmbed, newKvBuf, newKeysBuf, newQueriesBuf, newGatedBuf, newConvWindowBuf]
        if !registeredResidencyBuffers.isEmpty {
            kernels.residency?.replace(removing: oldBuffers, adding: newBuffers, commit: true)
            registeredResidencyBuffers.removeAll { buf in oldBuffers.contains { $0 === buf } }
            registeredResidencyBuffers += newBuffers
        }
        ngramEmbed = newNgramEmbed
        kvBuf = newKvBuf
        keysBuf = newKeysBuf
        queriesBuf = newQueriesBuf
        gatedBuf = newGatedBuf
        convWindowBuf = newConvWindowBuf
        rowCapacity = target
    }

    func precompileMultiRow(upTo maxRows: Int = Qwen4NativeLayerRowsKernels.defaultRows) throws {
        let limit = Swift.min(Self.maximumRows, maxRows)
        guard limit >= 2 else { return }
        for rows in 2...limit {
            for m in [mergedKV, keyProj, valueProj].compactMap({ $0 }) {
                _ = try projPipeline(for: m, rows: rows)
            }
        }
        pipelineCache.flush()
    }

    private func projPipeline(for m: BoundMatrix, rows: Int) throws -> MTLComputePipelineState {
        let key = "\(m.bits)/\(m.groupSize)/r\(rows)/f\(m.fast ? 1 : 0)"
        if let existing = projPipelines[key] { return existing }
        let values = MTLFunctionConstantValues()
        var vBits = Int32(m.bits)
        var vGS = Int32(m.groupSize)
        var vRows = Int32(rows)
        var vFast = m.fast
        values.setConstantValue(&vBits, type: .int, index: 0)
        values.setConstantValue(&vGS, type: .int, index: 1)
        values.setConstantValue(&vRows, type: .int, index: 2)
        values.setConstantValue(&vFast, type: .bool, index: 3)
        let fn = try library.makeFunction(name: "q4np_affine_proj", constantValues: values)
        let pipeline = try pipelineCache.makeComputePipelineState(function: fn)
        projPipelines[key] = pipeline
        return pipeline
    }

    struct Staged {
        let rows: Int
        let contexts: [Qwen4NGramContext]
        let dequantBuffer: MTLBuffer
        let packedOffset: Int
        let scalesOffset: Int
        let biasesOffset: Int
        let dequantParams: Qwen4NativeEmbedding.DequantParams
    }

    /// Reads the tokens' n-gram rows from `table`, stages them into Metal shared
    /// memory, and prepares the convolution state prefix in `convWindowBuf`.
    /// Does not depend on layer 0's output, so it can run before or alongside
    /// layer 0!
    func stage(
        tokens: [Int],
        hasher: Qwen4NGramHasher,
        table: Qwen4NGramTable,
        reads: Qwen4ReadCounter,
        state: Qwen4PLE.State,
        mode: Qwen4RowDequantization
    ) throws -> Staged {
        let n = tokens.count
        guard n >= 1, n <= Self.maximumRows else {
            throw Qwen4Error.operatorInput("native PLE: \(n) tokens outside 1...\(Self.maximumRows)")
        }
        guard table.layout.scaleDType == .bfloat16 else {
            throw Qwen4Error.unsupportedArchitecture("native PLE: requires BF16 n-gram scales")
        }
        var context = state.ngram
        var allRows = [[UInt64]]()
        var contexts = [Qwen4NGramContext]()
        allRows.reserveCapacity(n)
        contexts.reserveCapacity(n)
        for token in tokens {
            let r = try hasher.rows(tokens: [token], context: &context)
            allRows.append(r[0])
            contexts.append(context)
        }
        let heads = allRows[0].count
        guard heads * table.layout.rowValues == inFeatures else {
            throw Qwen4Error.operatorInput(
                "native PLE: n-gram width \(heads * table.layout.rowValues) != \(inFeatures)")
        }
        let pages = Set(try allRows.flatMap { $0 }.map { try table.layout.locate(row: $0).pageOffset })
        let started = MonotonicClock.now()
        let rawRows = try table.readRawRows(rows: allRows)
        reads.record(
            .ngram, bytes: pages.count * table.layout.pageBytes, reads: pages.count,
            seconds: MonotonicClock.seconds(since: started))

        return try stageRaw(
            rawRows: rawRows,
            rows: n,
            rowValues: table.layout.rowValues,
            bits: table.layout.bits,
            groupSize: table.layout.groupSize,
            contexts: contexts,
            state: state,
            mode: mode)
    }

    func stageRaw(
        rawRows: [EngramRowPageContainer.AffineRow],
        rows n: Int,
        rowValues: Int,
        bits: Int,
        groupSize: Int,
        contexts: [Qwen4NGramContext],
        state: Qwen4PLE.State,
        mode: Qwen4RowDequantization
    ) throws -> Staged {
        try ensureRowCapacity(n)
        let totalSubRows = rawRows.count // n * heads
        let packedRowBytes = rowValues * bits / 8
        let groupsPerSubRow = rowValues / groupSize
        let packedTotal = totalSubRows * packedRowBytes
        let scalesTotal = totalSubRows * groupsPerSubRow * 2
        let biasesTotal = scalesTotal
        func align16(_ v: Int) -> Int { (v + 15) & ~15 }
        let scalesOffset = align16(packedTotal)
        let biasesOffset = scalesOffset + align16(scalesTotal)
        let needed = biasesOffset + align16(biasesTotal)
        if needed > ngramRawStaging.length {
            guard let next = kernels.device.makeBuffer(
                length: needed, options: kernels.sharedBufferOptions)
            else {
                throw Qwen4Error.operatorInput("native PLE: no n-gram staging buffer of \(needed) B")
            }
            if let idx = registeredResidencyBuffers.firstIndex(where: { $0 === ngramRawStaging }) {
                kernels.residency?.replace(removing: [ngramRawStaging], adding: [next], commit: true)
                registeredResidencyBuffers[idx] = next
            }
            ngramRawStaging = next
        }
        let dst = ngramRawStaging.contents()
        var pOff = 0
        var sOff = scalesOffset
        var bOff = biasesOffset
        for row in rawRows {
            row.packed.withUnsafeBytes {
                if let base = $0.baseAddress, !$0.isEmpty {
                    (dst + pOff).copyMemory(from: base, byteCount: $0.count)
                }
            }
            pOff += row.packed.count
            row.scales.withUnsafeBytes {
                if let base = $0.baseAddress, !$0.isEmpty {
                    (dst + sOff).copyMemory(from: base, byteCount: $0.count)
                }
            }
            sOff += row.scales.count
            row.biases.withUnsafeBytes {
                if let base = $0.baseAddress, !$0.isEmpty {
                    (dst + bOff).copyMemory(from: base, byteCount: $0.count)
                }
            }
            bOff += row.biases.count
        }

        // Copy previous convolution state (or zeros) into convWindowBuf[0..<stateLength].
        let width = streams * hidden
        if stateLength > 0 {
            let prefixBytes = stateLength * width * 2
            if let prevConv = state.convolution {
                guard prevConv.shape == [stateLength, width] else {
                    throw Qwen4Error.operatorInput(
                        "native PLE: conv state \(prevConv.shape) != [\(stateLength), \(width)]")
                }
                let typed = prevConv.dtype == .bfloat16 ? prevConv : prevConv.asType(.bfloat16)
                Qwen4NativeLayer.copy(typed, into: Qwen4NativeLayer.Ref(convWindowBuf))
            } else {
                memset(convWindowBuf.contents(), 0, prefixBytes)
            }
        }

        let dequantParams = Qwen4NativeEmbedding.DequantParams(
            rows: Int32(totalSubRows),
            values: Int32(rowValues),
            bits: Int32(bits),
            groupSize: Int32(groupSize),
            packedRowBytes: Int32(packedRowBytes),
            groupsPerRow: Int32(groupsPerSubRow),
            streams: 1,
            float32Mode: mode == .float32 ? 1 : 0)

        // Ensure projection pipelines for `n` rows are compiled before encoding.
        for m in [mergedKV, keyProj, valueProj].compactMap({ $0 }) {
            _ = try projPipeline(for: m, rows: n)
        }

        return Staged(
            rows: n, contexts: contexts, dequantBuffer: ngramRawStaging,
            packedOffset: 0, scalesOffset: scalesOffset, biasesOffset: biasesOffset,
            dequantParams: dequantParams)
    }

    /// Encodes all PLE dispatches into `encoder`, reading `before` (`[rows, S*D]`)
    /// and writing `after = before + PLE(before)` (`[rows, S*D]`).
    func encode(
        into encoder: MTLComputeCommandEncoder,
        staged: Staged,
        before: Qwen4NativeLayer.Ref,
        after: Qwen4NativeLayer.Ref
    ) {
        let n = staged.rows
        let width = streams * hidden
        var params = Parameters(
            T: Int32(n), S: Int32(streams), D: Int32(hidden), P: Int32(inFeatures),
            kvOut: Int32(width + hidden), keyOut: Int32(width), valOut: Int32(hidden),
            normMode: normMode, eps: eps,
            convKernel: Int32(convKernel), dilation: Int32(dilation),
            stateLength: Int32(stateLength), normTG: Int32(normTG), normCached: Int32(normCached),
            gateTG: Int32(gateTG))

        // 0. Dequantize n-gram rows -> ngramEmbed ([n, P]).
        var deqParams = staged.dequantParams
        encoder.setComputePipelineState(dequantPipeline)
        encoder.setBuffer(staged.dequantBuffer, offset: staged.packedOffset, index: 0)
        encoder.setBuffer(staged.dequantBuffer, offset: staged.scalesOffset, index: 1)
        encoder.setBuffer(staged.dequantBuffer, offset: staged.biasesOffset, index: 2)
        encoder.setBuffer(ngramEmbed, offset: 0, index: 3)
        encoder.setBytes(&deqParams, length: MemoryLayout<Qwen4NativeEmbedding.DequantParams>.stride, index: 4)
        let subValues = Int(deqParams.values)
        let subRows = Int(deqParams.rows)
        let deqTG = Swift.min(256, Swift.max(32, subValues))
        encoder.dispatchThreadgroups(
            MTLSize(width: (subValues + deqTG - 1) / deqTG, height: subRows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: deqTG, height: 1, depth: 1))

        // 1. Key + Value projections: ngramEmbed ([n, P]) -> kvBuf ([n, S*D + D]).
        //    In parallel, normQuery on `before` -> queriesBuf ([n, S*D]).
        kernels.barrier(encoder)
        if let mergedKV {
            let pipe = projPipelines["\(mergedKV.bits)/\(mergedKV.groupSize)/r\(n)/f\(mergedKV.fast ? 1 : 0)"]!
            var outRows = Int32(mergedKV.outFeatures)
            var rowStride = Int32(width + hidden)
            var colOffset = Int32(0)
            encoder.setComputePipelineState(pipe)
            encoder.setBuffer(ngramEmbed, offset: 0, index: 0)
            encoder.setBuffer(mergedKV.packed.buffer, offset: mergedKV.packed.offset, index: 1)
            encoder.setBuffer(mergedKV.scales.buffer, offset: mergedKV.scales.offset, index: 2)
            encoder.setBuffer(mergedKV.biases.buffer, offset: mergedKV.biases.offset, index: 3)
            encoder.setBuffer(kvBuf, offset: 0, index: 4)
            encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 5)
            encoder.setBytes(&outRows, length: 4, index: 6)
            encoder.setBytes(&rowStride, length: 4, index: 7)
            encoder.setBytes(&colOffset, length: 4, index: 8)
            encoder.dispatchThreadgroups(
                MTLSize(width: (mergedKV.outFeatures + 7) / 8, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        } else {
            let kp = keyProj!
            let vp = valueProj!
            let kPipe = projPipelines["\(kp.bits)/\(kp.groupSize)/r\(n)/f\(kp.fast ? 1 : 0)"]!
            var kOut = Int32(kp.outFeatures)
            var rowStride = Int32(width + hidden)
            var kCol = Int32(0)
            encoder.setComputePipelineState(kPipe)
            encoder.setBuffer(ngramEmbed, offset: 0, index: 0)
            encoder.setBuffer(kp.packed.buffer, offset: kp.packed.offset, index: 1)
            encoder.setBuffer(kp.scales.buffer, offset: kp.scales.offset, index: 2)
            encoder.setBuffer(kp.biases.buffer, offset: kp.biases.offset, index: 3)
            encoder.setBuffer(kvBuf, offset: 0, index: 4)
            encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 5)
            encoder.setBytes(&kOut, length: 4, index: 6)
            encoder.setBytes(&rowStride, length: 4, index: 7)
            encoder.setBytes(&kCol, length: 4, index: 8)
            encoder.dispatchThreadgroups(
                MTLSize(width: (kp.outFeatures + 7) / 8, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            let vPipe = projPipelines["\(vp.bits)/\(vp.groupSize)/r\(n)/f\(vp.fast ? 1 : 0)"]!
            var vOut = Int32(vp.outFeatures)
            var vCol = Int32(width)
            encoder.setComputePipelineState(vPipe)
            encoder.setBuffer(ngramEmbed, offset: 0, index: 0)
            encoder.setBuffer(vp.packed.buffer, offset: vp.packed.offset, index: 1)
            encoder.setBuffer(vp.scales.buffer, offset: vp.scales.offset, index: 2)
            encoder.setBuffer(vp.biases.buffer, offset: vp.biases.offset, index: 3)
            encoder.setBuffer(kvBuf, offset: 0, index: 4)
            encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 5)
            encoder.setBytes(&vOut, length: 4, index: 6)
            encoder.setBytes(&rowStride, length: 4, index: 7)
            encoder.setBytes(&vCol, length: 4, index: 8)
            encoder.dispatchThreadgroups(
                MTLSize(width: (vp.outFeatures + 7) / 8, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }

        // normQuery(before) -> queriesBuf (independent of kvBuf!).
        var queryStride = Int32(width)
        encoder.setComputePipelineState(normPipeline)
        encoder.setBuffer(before.buffer, offset: before.offset, index: 0)
        encoder.setBuffer(normQuery.buffer, offset: normQuery.offset, index: 1)
        encoder.setBuffer(queriesBuf, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 3)
        encoder.setBytes(&queryStride, length: 4, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: n * streams, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: normTG, height: 1, depth: 1))

        // 2. normKey(kvBuf[:, 0..<width]) -> keysBuf.
        kernels.barrier(encoder)
        var kvStride = Int32(width + hidden)
        encoder.setComputePipelineState(normPipeline)
        encoder.setBuffer(kvBuf, offset: 0, index: 0)
        encoder.setBuffer(normKey.buffer, offset: normKey.offset, index: 1)
        encoder.setBuffer(keysBuf, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 3)
        encoder.setBytes(&kvStride, length: 4, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: n * streams, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: normTG, height: 1, depth: 1))

        // 3. Gate + value multiplication -> gatedBuf ([n, S*D]).
        kernels.barrier(encoder)
        encoder.setComputePipelineState(gateValuePipeline)
        encoder.setBuffer(keysBuf, offset: 0, index: 0)
        encoder.setBuffer(queriesBuf, offset: 0, index: 1)
        encoder.setBuffer(kvBuf, offset: 0, index: 2)
        encoder.setBuffer(gatedBuf, offset: 0, index: 3)
        encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: streams, height: n, depth: 1),
            threadsPerThreadgroup: MTLSize(width: gateTG, height: 1, depth: 1))

        // 4. normConv(gatedBuf) -> convWindowBuf[stateLength ..< stateLength + n].
        kernels.barrier(encoder)
        let newRowsOffset = stateLength * width * 2
        var gatedStride = Int32(width)
        encoder.setComputePipelineState(normPipeline)
        encoder.setBuffer(gatedBuf, offset: 0, index: 0)
        encoder.setBuffer(normConv.buffer, offset: normConv.offset, index: 1)
        encoder.setBuffer(convWindowBuf, offset: newRowsOffset, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 3)
        encoder.setBytes(&gatedStride, length: 4, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: n * streams, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: normTG, height: 1, depth: 1))

        // 5. Dilated causal depthwise conv1d + SiLU + gated + before -> after.
        kernels.barrier(encoder)
        encoder.setComputePipelineState(convSiLUAddPipeline)
        encoder.setBuffer(convWindowBuf, offset: 0, index: 0)
        encoder.setBuffer(convWeight.buffer, offset: convWeight.offset, index: 1)
        encoder.setBuffer(gatedBuf, offset: 0, index: 2)
        encoder.setBuffer(before.buffer, offset: before.offset, index: 3)
        encoder.setBuffer(after.buffer, offset: after.offset, index: 4)
        encoder.setBytes(&params, length: MemoryLayout<Parameters>.stride, index: 5)
        let convTG = Swift.min(256, width)
        encoder.dispatchThreadgroups(
            MTLSize(width: (width + convTG - 1) / convTG, height: n, depth: 1),
            threadsPerThreadgroup: MTLSize(width: convTG, height: 1, depth: 1))
    }

    /// Reads the updated PLE state(s) from `convWindowBuf` after the command
    /// buffer containing ``encode(into:staged:before:after:)`` has completed.
    func finishStates(staged: Staged) -> (state: Qwen4PLE.State, states: [Qwen4PLE.State]) {
        let width = streams * hidden
        let rowBytes = width * 2
        let stateBytes = stateLength * rowBytes
        var states = [Qwen4PLE.State]()
        states.reserveCapacity(staged.rows)
        let base = convWindowBuf.contents()
        for j in 0..<staged.rows {
            // After row j (1-based: j + 1 rows consumed), the last `stateLength`
            // inputs start at row `j + 1` in `convWindowBuf`.
            let offset = (j + 1) * rowBytes
            let data = Data(bytes: base + offset, count: stateBytes)
            let conv = MLXArray(data, [stateLength, width], dtype: .bfloat16)
            states.append(Qwen4PLE.State(ngram: staged.contexts[j], convolution: conv))
        }
        return (states.last!, states)
    }

    /// Standalone run for unit testing against MLX `Qwen4PLE.output` + `before + out`.
    func runStandalone(
        before: MLXArray,
        tokens: [Int],
        hasher: Qwen4NGramHasher,
        table: Qwen4NGramTable,
        reads: Qwen4ReadCounter = Qwen4ReadCounter(),
        state: Qwen4PLE.State,
        mode: Qwen4RowDequantization = .scaleDType
    ) throws -> (hidden: MLXArray, state: Qwen4PLE.State, states: [Qwen4PLE.State]) {
        let staged = try stage(
            tokens: tokens, hasher: hasher, table: table, reads: reads, state: state, mode: mode)
        return try executeStandalone(before: before, staged: staged)
    }

    /// Standalone run from pre-built raw affine rows (for full-shape synthetic unit tests).
    func runStandaloneRaw(
        before: MLXArray,
        rawRows: [EngramRowPageContainer.AffineRow],
        rows: Int,
        rowValues: Int,
        bits: Int,
        groupSize: Int,
        contexts: [Qwen4NGramContext],
        state: Qwen4PLE.State,
        mode: Qwen4RowDequantization = .scaleDType
    ) throws -> (hidden: MLXArray, state: Qwen4PLE.State, states: [Qwen4PLE.State]) {
        let staged = try stageRaw(
            rawRows: rawRows, rows: rows, rowValues: rowValues, bits: bits, groupSize: groupSize,
            contexts: contexts, state: state, mode: mode)
        return try executeStandalone(before: before, staged: staged)
    }

    private func executeStandalone(
        before: MLXArray,
        staged: Staged
    ) throws -> (hidden: MLXArray, state: Qwen4PLE.State, states: [Qwen4PLE.State]) {
        let n = staged.rows
        let width = streams * hidden
        let bytes = Swift.max(16, n * width * 2)
        guard let inBuf = kernels.device.makeBuffer(length: bytes, options: kernels.sharedBufferOptions),
            let outBuf = kernels.device.makeBuffer(length: bytes, options: kernels.sharedBufferOptions)
        else {
            throw Qwen4Error.operatorInput("native PLE: no standalone buffers")
        }
        let typed = before.dtype == .bfloat16 ? before : before.asType(.bfloat16)
        Qwen4NativeLayer.copy(typed, into: Qwen4NativeLayer.Ref(inBuf))
        try withExtendedLifetime((self, inBuf, outBuf)) {
            _ = try Qwen4NativeLayer.run(on: kernels) { cb in
                guard let enc = kernels.makeComputeEncoder(on: cb) else {
                    throw Qwen4Error.operatorInput("native PLE: no compute encoder")
                }
                self.encode(
                    into: enc, staged: staged,
                    before: Qwen4NativeLayer.Ref(inBuf),
                    after: Qwen4NativeLayer.Ref(outBuf))
                enc.endEncoding()
            }
        }
        let finished = finishStates(staged: staged)
        let hiddenOut = Qwen4NativeLayer.array(outBuf, [n, width], .bfloat16)
        return (hiddenOut, finished.state, finished.states)
    }
}

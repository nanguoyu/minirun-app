import Foundation
import MLX
import MLXBridge
import Metal

/// Errors the Gated DeltaNet operator raises. Each names the tensor or value
/// involved; nothing is padded, reshaped or truncated to make it fit.
public enum Qwen4GatedDeltaNetError: Error, CustomStringConvertible, Equatable {
    case geometry(String)
    case weights(String)
    case input(String)
    case state(String)

    public var description: String {
        switch self {
        case .geometry(let detail): return "Qwen4 Gated DeltaNet geometry: \(detail)"
        case .weights(let detail): return "Qwen4 Gated DeltaNet weights: \(detail)"
        case .input(let detail): return "Qwen4 Gated DeltaNet input: \(detail)"
        case .state(let detail): return "Qwen4 Gated DeltaNet state: \(detail)"
        }
    }
}

/// Qwen4's Gated DeltaNet linear attention, the token mixer of 30 of its 40
/// layers (design `docs/design/qwen4-35b-a3b.md`, section 3.4).
///
/// ## Source
///
/// `Qwen4MoeTextGatedDeltaNet.forward` in transformers
/// `models/qwen4_moe/modeling_qwen4_moe.py` at `3a6f3b3f` (lines 509-648; the
/// sequential rule 385-449, the convolution 135-231, `l2norm` 236-239, the
/// gated norm 103-120), checked against mlx-vlm `qwen4_exp/language.py` and
/// `qwen3_5/{language,gated_delta}.py` at `d3effe6d` and mlx-lm
/// `qwen4_exp/layers.py` and `layers/recurrent.py` at `3c5fda5c`.
///
/// ```text
/// qkv = in_proj_qkv(x)                 [T, 2*Hk*Dk + Hv*Dv] = q | k | v
/// z   = in_proj_z(x)                   [T, Hv, Dv]
/// b   = in_proj_b(x);  a = in_proj_a(x)  [T, Hv]
/// qkv = silu(causal depthwise conv over the last K inputs)
/// beta = sigmoid(b);  g = -exp(A_log) * softplus(a + dt_bias)    (float32)
/// q, k repeated onto the value heads: value head h reads key head h / (Hv / Hk)
/// q = l2norm(q) / sqrt(Dk);  k = l2norm(k)                          (float32)
/// per value head, S [Dk, Dv] float32:
///     S = S * exp(g_t);  S = S + k_t (x) ((v_t - k_t S) * beta_t);  o_t = q_t S
/// o = gated_rms_norm(o, z) with a sigmoid gate;  y = out_proj(o)
/// ```
///
/// ## Three entry points, one arithmetic
///
/// ``prefill(_:weights:geometry:state:keepPositionStates:)`` projects all `T`
/// rows in one product each and runs the sequential rule position by
/// position. ``decode(_:weights:geometry:state:)`` is the same code at
/// `T = 1`. ``verify(_:weights:geometry:state:)`` is the pass MTP
/// verification submits: `K` positions, each computed by
/// ``decode(_:weights:geometry:state:)`` on its own row, so its outputs are
/// bit for bit a decode loop's (design section 7.3), and it returns the
/// state after every position for rollback (ADR 0026, "Rollback costs
/// memory"). Prefill differs from decode only in the projection kernels MLX
/// picks for `T` rows against one, and agrees with it to float32 rounding.
///
/// Prefill uses the sequential rule, not the publisher's chunked one
/// (`torch_chunk_gated_delta_rule`, lines 242-381). The fixture generator
/// checks in float64 that the two agree to 1.5e-16 relative.
///
/// ## State
///
/// ``State`` is a value: the last `K - 1` convolution inputs and the
/// recurrent matrix. Keeping a copy is keeping a snapshot; the operator never
/// writes into an array it was given, so a saved state stays valid however
/// many steps run after it (ADR 0023, design section 4).
///
/// ## Precision
///
/// The publisher computes in BF16 with float32 islands, and this follows the
/// transformers casts: the conv output is rounded to the activation dtype
/// before SiLU; `beta` is a sigmoid in the activation dtype; the gate, the
/// l2 norms and the recurrence are float32; the recurrence output is rounded
/// to the activation dtype; the gated norm normalises in float32, rounds,
/// scales by the weight in the activation dtype, then multiplies by the
/// float32 sigmoid of `z` and rounds once more (lines 111-120). With float32
/// activations every one of those casts is an identity.
public enum Qwen4GatedDeltaNet {

    // MARK: - Geometry

    /// The dimensions of one layer. Plain values so this operator compiles
    /// alone; the runner fills them from its configuration.
    public struct Geometry: Equatable, Sendable {
        public var hidden: Int
        public var keyHeads: Int
        public var valueHeads: Int
        public var keyHeadDim: Int
        public var valueHeadDim: Int
        public var convKernel: Int
        /// `rms_norm_eps`, used by the gated norm. The l2 norm's epsilon is
        /// fixed at 1e-6 by the publisher's code, not by the configuration.
        public var eps: Float

        public init(
            hidden: Int, keyHeads: Int, valueHeads: Int, keyHeadDim: Int, valueHeadDim: Int,
            convKernel: Int, eps: Float
        ) {
            self.hidden = hidden
            self.keyHeads = keyHeads
            self.valueHeads = valueHeads
            self.keyHeadDim = keyHeadDim
            self.valueHeadDim = valueHeadDim
            self.convKernel = convKernel
            self.eps = eps
        }

        /// Qwen4-35B-A3B, from the official `config.json` at `849378c8` and
        /// both MLX artifacts' copies: `hidden_size` 2048,
        /// `linear_num_key_heads` 16, `linear_num_value_heads` 32, both head
        /// dims 128, `linear_conv_kernel_dim` 4, `rms_norm_eps` 1e-6.
        public static let qwen4_35B_A3B = Geometry(
            hidden: 2048, keyHeads: 16, valueHeads: 32, keyHeadDim: 128, valueHeadDim: 128,
            convKernel: 4, eps: 1e-6)

        public var keyDim: Int { keyHeads * keyHeadDim }
        public var valueDim: Int { valueHeads * valueHeadDim }
        /// The convolution runs over `q | k | v`: `2 * keyDim + valueDim`.
        public var convChannels: Int { 2 * keyDim + valueDim }
        public var valueHeadsPerKeyHead: Int { valueHeads / keyHeads }

        public func validate() throws {
            let named = [
                ("hidden", hidden), ("keyHeads", keyHeads), ("valueHeads", valueHeads),
                ("keyHeadDim", keyHeadDim), ("valueHeadDim", valueHeadDim),
            ]
            for (name, value) in named where value <= 0 {
                throw Qwen4GatedDeltaNetError.geometry("\(name) must be positive, got \(value)")
            }
            guard valueHeads % keyHeads == 0 else {
                throw Qwen4GatedDeltaNetError.geometry(
                    "\(valueHeads) value heads are not a whole multiple of \(keyHeads) key heads")
            }
            guard convKernel >= 2 else {
                throw Qwen4GatedDeltaNetError.geometry(
                    "the convolution kernel must be at least 2 wide, got \(convKernel)")
            }
            guard eps.isFinite, eps > 0 else {
                throw Qwen4GatedDeltaNetError.geometry("eps must be finite and positive")
            }
        }
    }

    // MARK: - Weights

    /// One layer's weights. The five projections are affine tensors whose
    /// width and group size are their own (both artifacts store all five at
    /// 8 bits, group 64, but nothing here assumes it).
    public struct Weights {
        /// `[2*keyDim + valueDim, hidden]`.
        public let inProjQKV: AffineWeights
        /// `[valueDim, hidden]`.
        public let inProjZ: AffineWeights
        /// `[valueHeads, hidden]`.
        public let inProjB: AffineWeights
        /// `[valueHeads, hidden]`.
        public let inProjA: AffineWeights
        /// Optional row-concatenated `[qkv | z | b | a]` sharing the same
        /// underlying memory as the four slices above, so one `affineMM`
        /// computes all four projections.
        public let mergedInputProjection: AffineWeights?
        /// `[hidden, valueDim]`.
        public let outProj: AffineWeights
        /// `[convChannels, convKernel]`; the artifacts' `[C, K, 1]` is
        /// accepted and flattened. Tap `j` multiplies input `t - (K - 1) + j`.
        public let conv: MLXArray
        /// `[valueHeads]`.
        public let aLog: MLXArray
        /// `[valueHeads]`.
        public let dtBias: MLXArray
        /// `[valueHeadDim]`, the gated norm's plain weight. Both artifacts
        /// store it as is: mlx-lm's loader folds `1 + w` into seven other
        /// norms and not this one (`checkpoint.py` 11-21), so there is no
        /// convention to choose here.
        public let normWeight: MLXArray

        public init(
            inProjQKV: AffineWeights, inProjZ: AffineWeights, inProjB: AffineWeights,
            inProjA: AffineWeights, outProj: AffineWeights, conv: MLXArray, aLog: MLXArray,
            dtBias: MLXArray, normWeight: MLXArray, geometry: Geometry,
            mergedInputProjection: AffineWeights? = nil
        ) throws {
            try geometry.validate()
            let g = geometry
            let projections: [(String, AffineWeights, Int, Int)] = [
                ("in_proj_qkv", inProjQKV, g.convChannels, g.hidden),
                ("in_proj_z", inProjZ, g.valueDim, g.hidden),
                ("in_proj_b", inProjB, g.valueHeads, g.hidden),
                ("in_proj_a", inProjA, g.valueHeads, g.hidden),
                ("out_proj", outProj, g.hidden, g.valueDim),
            ]
            for (name, weights, rows, cols) in projections {
                guard weights.experts == nil else {
                    throw Qwen4GatedDeltaNetError.weights("\(name) is an expert stack, not a matrix")
                }
                guard weights.outFeatures == rows, weights.inFeatures == cols else {
                    throw Qwen4GatedDeltaNetError.weights(
                        "\(name) is \(weights.outFeatures) x \(weights.inFeatures), "
                            + "the geometry needs \(rows) x \(cols)")
                }
            }
            let flatConv: MLXArray
            switch conv.shape {
            case [g.convChannels, g.convKernel]:
                flatConv = conv
            case [g.convChannels, g.convKernel, 1]:
                flatConv = conv.reshaped([g.convChannels, g.convKernel])
            default:
                throw Qwen4GatedDeltaNetError.weights(
                    "conv1d.weight is \(conv.shape), the geometry needs "
                        + "[\(g.convChannels), \(g.convKernel)] or [\(g.convChannels), \(g.convKernel), 1]")
            }
            let vectors: [(String, MLXArray, Int)] = [
                ("A_log", aLog, g.valueHeads), ("dt_bias", dtBias, g.valueHeads),
                ("norm.weight", normWeight, g.valueHeadDim),
            ]
            for (name, array, count) in vectors where array.shape != [count] {
                throw Qwen4GatedDeltaNetError.weights(
                    "\(name) is \(array.shape), the geometry needs [\(count)]")
            }
            for (name, array) in [
                ("conv1d.weight", flatConv), ("A_log", aLog), ("dt_bias", dtBias),
                ("norm.weight", normWeight),
            ] where !Qwen4GatedDeltaNet.isFloatingPoint(array.dtype) {
                throw Qwen4GatedDeltaNetError.weights(
                    "\(name) must be floating point, got \(array.dtype)")
            }
            if let merged = mergedInputProjection {
                let totalOut = g.convChannels + g.valueDim + 2 * g.valueHeads
                guard merged.experts == nil, merged.outFeatures == totalOut,
                    merged.inFeatures == g.hidden
                else {
                    throw Qwen4GatedDeltaNetError.weights(
                        "merged input projection is \(merged.outFeatures) x \(merged.inFeatures), "
                            + "the geometry needs \(totalOut) x \(g.hidden)")
                }
            }
            self.inProjQKV = inProjQKV
            self.inProjZ = inProjZ
            self.inProjB = inProjB
            self.inProjA = inProjA
            self.mergedInputProjection = mergedInputProjection
            self.outProj = outProj
            self.conv = flatConv
            self.aLog = aLog
            self.dtBias = dtBias
            self.normWeight = normWeight
        }
    }

    // MARK: - State

    /// Native Metal buffer backing for one Gated DeltaNet layer's state,
    /// avoiding per-step `MLXArray(rawPointer:)` finalizer allocations across
    /// consecutive native decode, verify, and rollback passes while preserving
    /// immutable value semantics and lazy bit-exact `MLXArray` materialization
    /// on native exit or inspection.
    final class NativeStateHandle: @unchecked Sendable {
        private let lock = NSLock()
        private weak var pool: Qwen4NativePass.StatePool?
        let convBuffer: MTLBuffer
        let recurrentBuffer: MTLBuffer
        let convShape: [Int]
        let convDType: DType
        let recurrentShape: [Int]
        let convByteCount: Int
        let recurrentByteCount: Int
        private var materialized: (conv: MLXArray, recurrent: MLXArray)?
        private var ownershipTransferred = false
        private var nativeBuffersValid = true

        var byteCount: Int { convByteCount + recurrentByteCount }

        var isMaterialized: Bool {
            lock.lock()
            defer { lock.unlock() }
            return materialized != nil
        }

        init(
            pool: Qwen4NativePass.StatePool,
            convBuffer: MTLBuffer,
            recurrentBuffer: MTLBuffer,
            convShape: [Int],
            convDType: DType,
            recurrentShape: [Int]
        ) {
            self.pool = pool
            self.convBuffer = convBuffer
            self.recurrentBuffer = recurrentBuffer
            self.convShape = convShape
            self.convDType = convDType
            self.recurrentShape = recurrentShape
            self.convByteCount = convShape.reduce(convDType.size, *)
            self.recurrentByteCount = recurrentShape.reduce(DType.float32.size, *)
        }

        deinit {
            if !ownershipTransferred, let pool {
                pool.releaseLiveHandle(conv: convBuffer, recurrent: recurrentBuffer)
            }
        }

        /// Returns `(convBuffer, recurrentBuffer)` for direct Metal binding on
        /// `device` without materializing `MLXArray`s, or `nil` if the buffers
        /// are on another device or were already handed back after a copying wrap.
        func directBuffers(for device: MTLDevice) -> (conv: MTLBuffer, recurrent: MTLBuffer)? {
            lock.lock()
            defer { lock.unlock() }
            guard nativeBuffersValid,
                convBuffer.device === device,
                recurrentBuffer.device === device
            else { return nil }
            return (convBuffer, recurrentBuffer)
        }

        /// Reads raw little-endian bytes for both state tensors without
        /// materializing `MLXArray`s (avoiding MLX finalizer allocations).
        /// Falls back to the materialized arrays only when the native buffers
        /// were already returned after a copying wrap.
        func withRawBytes<Result>(
            _ body: (
                _ conv: (dtype: DType, shape: [Int], bytes: UnsafeRawBufferPointer),
                _ recurrent: (dtype: DType, shape: [Int], bytes: UnsafeRawBufferPointer)
            ) throws -> Result
        ) rethrows -> Result {
            lock.lock()
            defer { lock.unlock() }
            if nativeBuffersValid {
                let convPtr = UnsafeRawBufferPointer(
                    start: convBuffer.contents(), count: convByteCount)
                let recPtr = UnsafeRawBufferPointer(
                    start: recurrentBuffer.contents(), count: recurrentByteCount)
                return try body(
                    (convDType, convShape, convPtr),
                    (.float32, recurrentShape, recPtr))
            }
            let existing = materialized!
            let convData = existing.conv.asData(access: .copy)
            let recData = existing.recurrent.asData(access: .copy)
            return try convData.data.withUnsafeBytes { convPtr in
                try recData.data.withUnsafeBytes { recPtr in
                    try body(
                        (convData.dType, convData.shape, convPtr),
                        (recData.dType, recData.shape, recPtr))
                }
            }
        }

        /// Lazily wraps the native Metal buffers as bit-exact `MLXArray`s,
        /// transferring pool return ownership from `deinit` to the MLX array
        /// finalizers. Thread-safe and idempotent.
        func materialize() -> (conv: MLXArray, recurrent: MLXArray) {
            lock.lock()
            defer { lock.unlock() }
            if let existing = materialized { return existing }
            let convArray: MLXArray
            let recArray: MLXArray
            var convKept = true
            var recKept = true
            if let pool {
                let c = pool.wrapAlreadyLive(convBuffer, convShape, convDType)
                let r = pool.wrapAlreadyLive(recurrentBuffer, recurrentShape, .float32)
                convArray = c.array
                recArray = r.array
                convKept = c.keptLive
                recKept = r.keptLive
            } else {
                let convHold = Qwen4NativePass.StatePool.Wrapped(convBuffer)
                let recHold = Qwen4NativePass.StatePool.Wrapped(recurrentBuffer)
                convArray = MLXArray(rawPointer: convBuffer.contents(), convShape, dtype: convDType) {
                    _ = convHold.take()
                }
                recArray = MLXArray(rawPointer: recurrentBuffer.contents(), recurrentShape, dtype: .float32) {
                    _ = recHold.take()
                }
            }
            ownershipTransferred = true
            if !convKept || !recKept { nativeBuffersValid = false }
            materialized = (convArray, recArray)
            return (convArray, recArray)
        }
    }

    /// What a layer carries from one position to the next.
    ///
    /// A value: copying it is the snapshot a session save or an MTP rollback
    /// needs, and the operator only ever returns new arrays (or native Metal
    /// state handles that materialize lazily into bit-exact arrays on demand).
    public struct State {
        enum Backing {
            case mlx(convInputs: MLXArray, recurrent: MLXArray)
            case native(NativeStateHandle)
        }

        let backing: Backing
        /// Positions consumed since the zero state.
        public let positions: Int

        /// `[convKernel - 1, convChannels]` in the activation dtype: the last
        /// `K - 1` pre-convolution inputs (the `in_proj_qkv` rows), oldest
        /// first, zero before the sequence start. mlx-lm and mlx-vlm keep the
        /// same `K - 1`; transformers keeps `K`, whose oldest is never read.
        public var convInputs: MLXArray {
            switch backing {
            case .mlx(let conv, _): return conv
            case .native(let handle): return handle.materialize().conv
            }
        }

        /// `[valueHeads, keyHeadDim, valueHeadDim]` float32, K-first as in
        /// transformers (`initial_state` of `torch_recurrent_gated_delta_rule`).
        /// mlx-lm and mlx-vlm hold the transpose, `[Hv, Dv, Dk]`.
        public var recurrent: MLXArray {
            switch backing {
            case .mlx(_, let rec): return rec
            case .native(let handle): return handle.materialize().recurrent
            }
        }

        var nativeHandle: NativeStateHandle? {
            if case .native(let handle) = backing { return handle }
            return nil
        }

        public init(convInputs: MLXArray, recurrent: MLXArray, positions: Int) {
            self.backing = .mlx(convInputs: convInputs, recurrent: recurrent)
            self.positions = positions
        }

        init(nativeHandle: NativeStateHandle, positions: Int) {
            self.backing = .native(nativeHandle)
            self.positions = positions
        }

        /// The state at the start of a sequence.
        public static func zero(geometry: Geometry, dtype: DType) -> State {
            State(
                convInputs: MLXArray.zeros(
                    [geometry.convKernel - 1, geometry.convChannels], dtype: dtype),
                recurrent: MLXArray.zeros(
                    [geometry.valueHeads, geometry.keyHeadDim, geometry.valueHeadDim],
                    dtype: .float32),
                positions: 0)
        }

        /// Bytes this state holds, as stored.
        public var byteCount: Int {
            switch backing {
            case .mlx(let conv, let rec): return conv.nbytes + rec.nbytes
            case .native(let handle): return handle.byteCount
            }
        }

        /// Evaluate both arrays, so a kept state is data rather than a graph
        /// that still references the pass that produced it.
        public func evaluated() -> State {
            switch backing {
            case .mlx(let conv, let rec):
                eval(conv, rec)
                return self
            case .native:
                return self
            }
        }

        func validate(geometry: Geometry, dtype: DType) throws {
            let convShape = [geometry.convKernel - 1, geometry.convChannels]
            let recurrentShape = [geometry.valueHeads, geometry.keyHeadDim, geometry.valueHeadDim]
            switch backing {
            case .mlx(let convInputs, let recurrent):
                guard convInputs.shape == convShape else {
                    throw Qwen4GatedDeltaNetError.state(
                        "conv inputs are \(convInputs.shape), the geometry needs \(convShape)")
                }
                guard convInputs.dtype == dtype else {
                    throw Qwen4GatedDeltaNetError.state(
                        "conv inputs are \(convInputs.dtype) and the activations \(dtype); a state "
                            + "carries the activation dtype it was made with")
                }
                guard recurrent.shape == recurrentShape, recurrent.dtype == .float32 else {
                    throw Qwen4GatedDeltaNetError.state(
                        "recurrent state is \(recurrent.dtype) \(recurrent.shape), the geometry needs "
                            + "float32 \(recurrentShape)")
                }
            case .native(let handle):
                guard handle.convShape == convShape else {
                    throw Qwen4GatedDeltaNetError.state(
                        "conv inputs are \(handle.convShape), the geometry needs \(convShape)")
                }
                guard handle.convDType == dtype else {
                    throw Qwen4GatedDeltaNetError.state(
                        "conv inputs are \(handle.convDType) and the activations \(dtype); a state "
                            + "carries the activation dtype it was made with")
                }
                guard handle.recurrentShape == recurrentShape else {
                    throw Qwen4GatedDeltaNetError.state(
                        "recurrent state is float32 \(handle.recurrentShape), the geometry needs "
                            + "float32 \(recurrentShape)")
                }
            }
            guard positions >= 0 else {
                throw Qwen4GatedDeltaNetError.state("positions must not be negative")
            }
        }
    }

    // MARK: - Memory

    /// What one layer allocates and keeps, in bytes. Memory is a stated
    /// budget in this project, so these are the terms the runner adds up.
    ///
    /// At the released geometry with BF16 activations:
    ///
    /// ```text
    /// kept per layer           2,146,304 B   recurrent 2,097,152 + conv 49,152
    /// kept, 30 layers         64,389,120 B   (design section 6)
    /// rollback, K positions   K x 2,146,304 B a layer, K x 64,389,120 B over 30
    /// transient per position   5,292,160 B   at most, released as the position runs
    /// weights per layer       35,856,768 B   at 8 bits, group 64, read, not allocated
    /// ```
    ///
    /// The transient term is 4,194,304 B of two state-sized float32 arrays
    /// and 1,097,856 B of row work. A prefill of `T` positions allocates the
    /// row work for all `T` rows at once (the projections and the
    /// convolution are one product over the rows), so about `T` times the
    /// row share plus the two state-sized arrays per position as it runs;
    /// with `keepPositionStates` it also keeps `T` states.
    public struct MemoryTerms: Equatable, Sendable {
        /// `valueHeads * keyHeadDim * valueHeadDim * 4`: the float32 matrix.
        public let recurrentBytes: Int
        /// `(convKernel - 1) * convChannels * activation bytes`.
        public let convBytes: Int
        /// The largest set of arrays one position of the recurrence and its
        /// surrounding row work allocates and drops, at one token: the
        /// decayed state and the rank-one update (two recurrent-sized
        /// float32 arrays; the third, the new state, is the kept one), plus
        /// the row vectors (projections, convolution taps, normalised q and
        /// k, gates, the output row and its norm).
        public let transientBytesPerPosition: Int

        /// The state one layer keeps between positions.
        public var keptBytes: Int { recurrentBytes + convBytes }

        /// The extra a verify pass of `positions` positions keeps so it can
        /// roll back to any of them: one state per position.
        public func rollbackBytes(positions: Int) -> Int { positions * keptBytes }

        /// The terms at `activationBytes` per activation element (2 for BF16).
        ///
        /// The transient term is an upper bound: every array one decode
        /// position of ``Qwen4GatedDeltaNet/forward`` creates, summed as if
        /// none were released before the position is evaluated. MLX releases
        /// most of them as soon as their consumer has run.
        public static func of(_ geometry: Geometry, activationBytes act: Int) -> MemoryTerms {
            let g = geometry
            let c = g.convChannels
            let recurrent = g.valueHeads * g.keyHeadDim * g.valueHeadDim * 4
            let conv = (g.convKernel - 1) * c * act
            // The four projections, in the activation dtype.
            let projections = (c + g.valueDim + 2 * g.valueHeads) * act
            // The window (cached inputs and the new row) and its float32
            // copy, the weight widened, one product per tap and one running
            // sum per tap after the first, the sum rounded and widened again,
            // its sigmoid, the SiLU product, its rounding, and the float32
            // copy the heads are cut from.
            let convolution =
                g.convKernel * c * (act + 4) + c * g.convKernel * 4
                + (2 * g.convKernel - 1) * c * 4
                + c * (act + 4 + 4 + 4 + act + 4)
            // q repeated onto the value heads, squared, normalised and
            // divided by sqrt(Dk); k repeated, squared and normalised.
            let queriesAndKeys = 7 * g.valueHeads * g.keyHeadDim * 4
            // The rule: the decayed state and the rank-one update are
            // state-sized (the updated state is the kept one), then the
            // memory row, the difference, the scaled delta and the output.
            let rule = 2 * recurrent + 4 * g.valueDim * 4
            // The rule's output stacked and rounded; the gated norm's
            // widening, square, normalised value and its rounding, the
            // weighted value and its widening, the widened gate, its sigmoid,
            // the product and its rounding; the out projection's row.
            let norm =
                g.valueDim * (4 + act) + g.valueDim * (4 + 4 + 4 + act + act + 4 + 4 + 4 + 4 + act)
                + g.hidden * act
            // Per-head vectors: the gates' widenings, sums, exponentials and
            // softplus, the norms' reductions. At most 32 of them.
            let vectors = 32 * g.valueHeads * 4
            return MemoryTerms(
                recurrentBytes: recurrent, convBytes: conv,
                transientBytesPerPosition: projections + convolution + queriesAndKeys + rule
                    + norm + vectors)
        }

        /// Bytes of the layer's weights as stored, for the given projection
        /// width and group size (both artifacts: 8 and 64) with BF16 scales,
        /// biases and small tensors.
        public static func weightBytes(_ geometry: Geometry, bits: Int, groupSize: Int) -> Int {
            let g = geometry
            func affine(_ rows: Int, _ cols: Int) -> Int {
                rows * cols * bits / 8 + 2 * rows * (cols / groupSize) * 2
            }
            return affine(g.convChannels, g.hidden) + affine(g.valueDim, g.hidden)
                + 2 * affine(g.valueHeads, g.hidden) + affine(g.hidden, g.valueDim)
                + g.convChannels * g.convKernel * 2 + 2 * g.valueHeads * 2 + g.valueHeadDim * 2
        }
    }

    static func isFloatingPoint(_ dtype: DType) -> Bool {
        dtype == .float32 || dtype == .bfloat16 || dtype == .float16
    }
}

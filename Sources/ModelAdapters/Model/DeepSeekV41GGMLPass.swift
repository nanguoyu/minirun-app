import Darwin
import Foundation
import Metal
import StorageCore

/// Errors thrown by ``DeepSeekV41GGMLPass``.
public enum DeepSeekV41GGMLPassError: Error, CustomStringConvertible, LocalizedError, Equatable {
    case metalUnavailable
    case configuration(String)
    case unsupportedGeometry(String)
    case allocationFailed(label: String, bytes: Int)
    case commandBufferFailed(String)
    case shutDown

    public var description: String {
        switch self {
        case .metalUnavailable:
            return "DeepSeekV41GGMLPass: Metal device or shader compilation unavailable"
        case .configuration(let detail):
            return "DeepSeekV41GGMLPass configuration: \(detail)"
        case .unsupportedGeometry(let detail):
            return "DeepSeekV41GGMLPass geometry: \(detail)"
        case .allocationFailed(let label, let bytes):
            return "DeepSeekV41GGMLPass: failed to allocate \(bytes)-byte Metal buffer '\(label)'"
        case .commandBufferFailed(let detail):
            return "DeepSeekV41GGMLPass: Metal command buffer failed: \(detail)"
        case .shutDown:
            return "DeepSeekV41GGMLPass: runtime has been shut down"
        }
    }

    public var errorDescription: String? { description }
}

/// Complete zero-MLX native Metal forward and stateful decode engine for
/// DeepSeek-V4.1 GSQ-RCO `v41_flash_layer_streams` `format_version: 2`
/// (`layout: "gguf"`) containers.
///
/// Matches upstream `llama.cpp` `src/models/deepseek41.cpp` semantics verbatim:
/// - `Q5_K` `token_embd.weight` -> Sinkhorn Hyper-Connections (`hc_mult = 4`, 20 iters)
/// - Split `engram01`/`engram14` `MNRNENG1` v3 `IQ4_NL` zero-copy 4 KiB page gathers
///   + `Q5_K` `engram_kv` + `engram_gate`
/// - CSA2 + MLA attention across sliding-window (`ratio == 0`), compressed encoder
///   (`ratio == 2`), and decoder (`ratio == 1`) layers, YaRN RoPE, `attn_sinks`,
///   grouped `attn_output_a` (`[heads_per_group * head_dim, o_lora_rank, o_groups]`),
///   `attn_output_b`, and two-level candidate/index Top-K selection
/// - MoE (`BF16` router accumulated in `f32` + `exp_probs_b.bias` `sqrtsoftplus`/`noaux_tc`,
///   `Q5_K` shared expert with `swiglu_clamp_shexp`, `EXPB` v3 heterogeneous
///   `IQ1_S`/`IQ1_M`/`IQ2_*` routed experts with `swiglu_clamp_exp` via
///   ``GGMLExpertSlabPool``)
/// - `output_norm` + `Q5_K` `output.weight` head (resident & streamed row windows)
/// - Both resident-dense (`15/36/192 GB`) and single-layer streamed-dense (`3.41 GB`) modes
///
/// Links only `Darwin`, `Foundation`, `Metal`, and `StorageCore` (zero `MLX`,
/// zero `MLXBridge`).
public final class DeepSeekV41GGMLPass: @unchecked Sendable {
    /// How the `Q5_K` output head (`output.weight`) is read and executed.
    public enum HeadMode: Sendable, Equatable {
        /// Hold the full `output.weight` tensor in one resident page-aligned `MTLBuffer`.
        case resident
        /// Stream contiguous `windowRows`-row slices of `output.weight` via `pread`.
        case streamed(windowRows: Int)
    }

    /// Runtime configuration for ``DeepSeekV41GGMLPass``.
    public struct Configuration: Sendable, Equatable {
        /// Default concurrent reader queue depth for ``GGMLExpertSlabPool``.
        public static let defaultExpertQueueDepth = 16
        /// Default value for ``pollsRouterSignal``: on for macOS, off elsewhere, where the
        /// battery and the heat of a busy core count for more.
        public static var defaultPollsRouterSignal: Bool {
            #if os(macOS)
            return true
            #else
            return false
            #endif
        }

        /// Default value for ``fillsGPUGaps``: on for macOS, off elsewhere, where the energy it
        /// takes counts for more than the speed.
        public static var defaultFillsGPUGaps: Bool {
            #if os(macOS)
            return true
            #else
            return false
            #endif
        }

        /// Bytes a pass with default configuration holds for ``fillsGPUGaps``.
        public static func defaultGapFillerBytes(streamsExperts: Bool) -> Int {
            defaultFillsGPUGaps && streamsExperts ? DeepSeekV41GGMLGapFiller.bufferBytes : 0
        }

        /// Default value for ``expertGuessesPerLayer``: one on macOS, the fastest of 0, 1 and 2 on
        /// an M1 Max (`docs/experiments/2026-12-28-v41-preattention-reads.md`), none elsewhere,
        /// where the reads of wrong guesses count for more than the speed.
        public static var defaultExpertGuessesPerLayer: Int {
            #if os(macOS)
            return 1
            #else
            return 0
            #endif
        }

        /// Experts the router ranks for a guess. Those past the first `expertsPerToken` are never
        /// read on it, but no guess takes their place in the slab.
        static func rankedExpertGuesses(expertsPerToken: Int, expertCount: Int) -> Int {
            Swift.min(2 * expertsPerToken, expertCount)
        }

        /// Bytes a pass that streams its experts holds for ``expertGuessesPerLayer``.
        public static func expertGuessBytes(
            guessesPerLayer: Int, expertsPerToken: Int, expertCount: Int
        ) -> Int {
            guard guessesPerLayer > 0 else { return 0 }
            let ranked = rankedExpertGuesses(expertsPerToken: expertsPerToken, expertCount: expertCount)
            return Swift.max(16, ranked * MemoryLayout<UInt32>.stride)
        }

        /// Routed-expert slab width per layer (`nil` = full residency
        /// `config.routedExpertCount`; `< expertCount` = streaming SLRU).
        public var expertSlabWidth: Int?
        /// When `true` (default), all per-layer deterministic dense streams stay
        /// resident in Metal buffers (`15/36/192 GB` modes). When `false`, each
        /// layer's deterministic stream is loaded on demand and released after
        /// the layer executes (single-layer `3.41 GB` streamed-dense mode).
        public var residentDenseStreams: Bool
        /// Resident full head or streamed row windows.
        public var headMode: HeadMode
        /// Number of pre-allocated reusable dense-stream Metal buffers when
        /// `residentDenseStreams == false` (`1` = single reusable buffer,
        /// `2` = ping-pong double buffer with async background read-ahead).
        /// Ignored when `residentDenseStreams == true`.
        public var streamedDenseReadAheadDepth: Int
        /// Number of pre-allocated reusable output-head window Metal buffers when
        /// `headMode` is `.streamed` (`1` = single reusable buffer,
        /// `2` = ping-pong double buffer with async background read-ahead).
        /// Ignored when `headMode == .resident`.
        public var streamedHeadReadAheadDepth: Int
        /// Initial compressed KV / indexer cache token capacity per KV-source layer
        /// (grows dynamically, clamped to `config.maximumPositionCount`).
        public var initialKVCapacity: Int
        /// Whether ``GGMLExpertSlabPool`` verifies per-expert SHA-256 digests on load.
        public var verifiesExpertDigests: Bool
        /// Whether streamed dense/head/expert descriptors set `F_NOCACHE`.
        public var bypassesFileCache: Bool
        /// Concurrent reader queue depth passed to ``GGMLExpertSlabPool``.
        public var expertQueueDepth: Int
        /// Whether Dual-FD Selective UBC Victim Cache activates on streaming SLRU
        /// pools when `bypassesFileCache == true`.
        public var usesUBCVictimCache: Bool
        /// Optional override directory for `MTLBinaryArchive` pipeline caches.
        public var pipelineCacheDirectory: URL?
        /// When `true` (default unless `MINIRUN_GGML_OVERLAP=0`), enables mid-CB
        /// `MTLSharedEvent` router signaling (overlapping SSD reads with `sharedExpert`)
        /// and Hit-first + `acquireNextReady` streaming-miss MoE I/O-compute overlap on
        /// single-token SLRU decode paths (`forwardSingleTokenSLRUFused` and
        /// `forwardSingleTokenStreamedDense`).
        public var enableSLRUOverlap: Bool
        /// Whether the decode thread polls the router signal of a streaming SLRU layer
        /// instead of sleeping until it. Asleep, the chip lowers its clocks between the
        /// layers.
        public var pollsRouterSignal: Bool
        /// Whether a decode step that streams experts keeps the GPU's clock up with short work
        /// of no other use while it has nothing on the GPU (``DeepSeekV41GGMLGapFiller``). No
        /// effect at full residency.
        public var fillsGPUGaps: Bool
        /// Experts a layer of a decode step may read early, 0 to 2. Its router, applied to the
        /// stream as it enters the layer, guesses them, and they are read while the GPU computes
        /// the attention (``GGMLExpertSlabPool/readGuesses(layer:ranked:candidates:limit:)``). No
        /// effect at full residency, in a prefill, or without ``enableSLRUOverlap``.
        public var expertGuessesPerLayer: Int
        /// Whether the pass wires the slabs of streamed experts with `mlock` for the duration of
        /// each reply (``beginReplySlabLock()`` / ``endReplySlabLock()``) and releases them
        /// immediately when the reply ends or macOS signals `.warning`/`.critical` memory pressure.
        /// Zero bytes stay wired while a session is idle. Without it the system may compress slabs
        /// the GPU does not use at the moment; when the machine is full it then compresses one
        /// layer's slab to bring back the next one's, for whole replies
        /// (`docs/experiments/2026-12-28-v41-first-reply-at-32gb.md`). If the system refuses any
        /// slab, none is wired. No effect at full residency.
        public var locksExpertSlabs: Bool
        /// Whether later Engram layers (e.g. layer 1 and layer 14) are prefetched asynchronously
        /// from step start while earlier layers execute (`MINIRUN_V41_GGML_ASYNC_ENGRAM_PREFETCH=0|1`,
        /// default `true`). Produces bit-identical outputs (`DECISIONS.md` entry 4) and stays within
        /// `transientStepBytes`.
        public var enableAsyncEngramPrefetch: Bool

        public init(
            expertSlabWidth: Int? = nil,
            residentDenseStreams: Bool = true,
            headMode: HeadMode = .resident,
            streamedDenseReadAheadDepth: Int = 2,
            streamedHeadReadAheadDepth: Int = 2,
            initialKVCapacity: Int = 256,
            verifiesExpertDigests: Bool = false,
            bypassesFileCache: Bool = false,
            expertQueueDepth: Int = Configuration.defaultExpertQueueDepth,
            usesUBCVictimCache: Bool = true,
            pipelineCacheDirectory: URL? = nil,
            enableSLRUOverlap: Bool = ProcessInfo.processInfo.environment["MINIRUN_GGML_OVERLAP"] != "0",
            pollsRouterSignal: Bool = Configuration.defaultPollsRouterSignal,
            fillsGPUGaps: Bool = Configuration.defaultFillsGPUGaps,
            expertGuessesPerLayer: Int = Configuration.defaultExpertGuessesPerLayer,
            locksExpertSlabs: Bool = false,
            enableAsyncEngramPrefetch: Bool =
                ProcessInfo.processInfo.environment["MINIRUN_V41_GGML_ASYNC_ENGRAM_PREFETCH"] != "0"
        ) {
            self.expertSlabWidth = expertSlabWidth
            self.residentDenseStreams = residentDenseStreams
            self.headMode = headMode
            self.streamedDenseReadAheadDepth = streamedDenseReadAheadDepth
            self.streamedHeadReadAheadDepth = streamedHeadReadAheadDepth
            self.initialKVCapacity = initialKVCapacity
            self.verifiesExpertDigests = verifiesExpertDigests
            self.bypassesFileCache = bypassesFileCache
            self.expertQueueDepth = expertQueueDepth
            self.usesUBCVictimCache = usesUBCVictimCache
            self.pipelineCacheDirectory = pipelineCacheDirectory
            self.enableSLRUOverlap = enableSLRUOverlap
            self.pollsRouterSignal = pollsRouterSignal
            self.fillsGPUGaps = fillsGPUGaps
            self.expertGuessesPerLayer = expertGuessesPerLayer
            self.locksExpertSlabs = locksExpertSlabs
            self.enableAsyncEngramPrefetch = enableAsyncEngramPrefetch
        }
    }

    /// Exact resident Metal buffer byte accounting (zero BF16 dense inflation).
    /// Drops to `0` across every field upon ``shutdown()``.
    public struct MemoryAccounting: Sendable, Equatable {
        /// Verbatim GGML/BF16/F32 dense stream buffers (`layer00..L-1` when resident + `global00`).
        public let denseStreamBytes: Int
        /// Routed-expert `EXPB` v3 slab `MTLBuffer`s currently held by ``GGMLExpertSlabPool``.
        public let expertSlabBytes: Int
        /// Resident `Q5_K` output head buffer bytes (`0` when `.streamed`).
        public let headBufferBytes: Int
        /// Shared scratch activation workspace, logits, RoPE table, and gap filler buffers.
        public let workspaceBytes: Int
        /// Sliding-window ring, compressor pending, compressed KV, and index-key cache buffers.
        public let stateBufferBytes: Int
        /// Resident buffers owned by ``GGMLQuantMetalKernels`` (lookup grid tables).
        public let quantKernelResidentBytes: Int
        /// Sum of all resident Metal buffers.
        public var totalResidentBytes: Int {
            denseStreamBytes + expertSlabBytes + headBufferBytes + workspaceBytes
                + stateBufferBytes + quantKernelResidentBytes
        }
    }

    /// Optional per-layer diagnostics captured when `captureTrace == true`.
    public struct Trace: Sendable {
        /// Hyper-connection residual stream `[T * hc * D]` after each layer `0..<L`.
        public let layerOutputs: [[Float]]
        /// Selected routed expert IDs `[T][K]` per layer `0..<L`.
        public let routedExperts: [Int: [[Int]]]
        /// Selected routed expert weights `[T][K]` per layer `0..<L`.
        public let routedWeights: [Int: [[Float]]]
        /// Sorted valid selected compressed row indices `[T][...]` per index-source layer.
        public let selectedCompressedIndices: [Int: [[Int]]]
        /// Final normalized hidden state `[T * D]` entering `output.weight`.
        public let finalHidden: [Float]
    }

    /// Result of a forward/prefill or decode call.
    public struct ForwardOutput: Sendable {
        /// Vocabulary logits for all `T` input tokens (`[T * V]`), or `[V]` when
        /// `allTokenLogits == false`.
        public let logits: [Float]
        /// Vocabulary logits for the final token (`[V]`).
        public let lastTokenLogits: [Float]
        /// Deterministic argmax token ID of `lastTokenLogits` (ties to lower ID).
        public let lastTokenArgmax: Int
        /// Optional per-layer diagnostics when `captureTrace == true`.
        public let trace: Trace?

        /// What a prefill chunk with tokens still to follow returns: no logits, and an
        /// argmax no vocabulary holds.
        static let withoutLogits = ForwardOutput(
            logits: [], lastTokenLogits: [], lastTokenArgmax: -1, trace: nil)
    }

    // MARK: - ABI-Matched MSL Parameter Structs

    private typealias DenseLinearParamsTuple = (
        UInt64, UInt64, UInt64,
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    )
    private typealias IndexedDenseParamsTuple = (
        UInt64, UInt64, UInt64, UInt64, UInt64, UInt64,
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    )
    private typealias RouteTopKParamsTuple = (
        UInt64, UInt64,
        UInt32, UInt32, UInt32, UInt32,
        Float, UInt32
    )
    private typealias EmbedParamsTuple = (
        UInt64,
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    )
    private typealias RMSNormParamsTuple = (
        UInt64,
        UInt32, UInt32, UInt32, Float, UInt32, UInt32
    )
    private typealias HCParamsTuple = (
        UInt64, UInt64,
        UInt32, UInt32, UInt32, UInt32,
        Float, Float, UInt32, UInt32
    )
    private typealias EngramParamsTuple = (
        UInt64,
        UInt32, UInt32, UInt32, UInt32, Float, UInt32
    )
    private typealias RoPEParamsTuple = (
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    )
    private typealias WindowParamsTuple = (
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    )
    private typealias CompPoolParamsTuple = (
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    )
    private typealias IndexerParamsTuple = (
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, Float, UInt32
    )
    private typealias IndexerSelectParamsTuple = (
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    )
    private typealias ArgmaxParamsTuple = (
        UInt32, UInt32, UInt32, UInt32
    )
    private typealias AttnParamsTuple = (
        UInt64,
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, Float, UInt32
    )
    private typealias TransposeParamsTuple = (
        UInt32, UInt32, UInt32, UInt32
    )
    private typealias MoEParamsTuple = (
        UInt32, UInt32, Float, Float, UInt32, UInt32
    )

    // MARK: - Internal Weight & State Containers

    private struct Pipelines {
        let linearDense: MTLComputePipelineState
        let linearDenseShared: MTLComputePipelineState
        let linearDenseIndexed: MTLComputePipelineState
        let embedDenseToHC: MTLComputePipelineState
        let embedQ5KToHC: MTLComputePipelineState
        let rmsNorm: MTLComputePipelineState
        let hcInvRMS: MTLComputePipelineState
        let hcSplitSinkhorn: MTLComputePipelineState
        let hcPre: MTLComputePipelineState
        let hcPost: MTLComputePipelineState
        let engramGateAdd: MTLComputePipelineState
        let ropeTail: MTLComputePipelineState
        let windowAssemble: MTLComputePipelineState
        let windowUpdateRing: MTLComputePipelineState
        let compressorPool: MTLComputePipelineState
        let scaleInPlace: MTLComputePipelineState
        let indexerScore: MTLComputePipelineState
        let indexerCandBMax: MTLComputePipelineState
        let indexerCandSelect: MTLComputePipelineState
        let indexerTopKSelect: MTLComputePipelineState
        let argmaxStage1: MTLComputePipelineState
        let argmaxStage2: MTLComputePipelineState
        let csa2Attention: MTLComputePipelineState
        let transposeTGDToGTD: MTLComputePipelineState
        let transposeGTDToTGD: MTLComputePipelineState
        let swigluClamp: MTLComputePipelineState
        let weightedReduceAdd: MTLComputePipelineState
        let routeTopK: MTLComputePipelineState
    }

    private struct HCWeights {
        let fn: DeepSeekV41GGMLTensorBuffer
        let scale: DeepSeekV41GGMLTensorBuffer
        let base: DeepSeekV41GGMLTensorBuffer
    }

    private struct EngramWeights {
        let kv: DeepSeekV41GGMLTensorBuffer
        let gate: DeepSeekV41GGMLTensorBuffer
    }

    private struct CompressorWeights {
        let wkv: DeepSeekV41GGMLTensorBuffer
        let wgate: DeepSeekV41GGMLTensorBuffer?
        let norm: DeepSeekV41GGMLTensorBuffer
        let idxK: DeepSeekV41GGMLTensorBuffer
        let idxKNorm: DeepSeekV41GGMLTensorBuffer
    }

    private struct IndexerQueryWeights {
        let idxQB: DeepSeekV41GGMLTensorBuffer
        let idxProj: DeepSeekV41GGMLTensorBuffer
    }

    private struct AttentionWeights {
        let norm: DeepSeekV41GGMLTensorBuffer
        let sinks: DeepSeekV41GGMLTensorBuffer
        let wqa: DeepSeekV41GGMLTensorBuffer
        let qaNorm: DeepSeekV41GGMLTensorBuffer
        let wqb: DeepSeekV41GGMLTensorBuffer
        let wkv: DeepSeekV41GGMLTensorBuffer
        let kvNorm: DeepSeekV41GGMLTensorBuffer
        let woa: DeepSeekV41GGMLTensorBuffer
        let woaGroupBytes: Int
        let wob: DeepSeekV41GGMLTensorBuffer
        let compressor: CompressorWeights?
        let indexerQuery: IndexerQueryWeights?
    }

    private struct MoEWeights {
        let norm: DeepSeekV41GGMLTensorBuffer
        let router: DeepSeekV41GGMLTensorBuffer
        let routerBiasTensor: DeepSeekV41GGMLTensorBuffer
        let routerBias: [Float]
        let sharedGate: DeepSeekV41GGMLTensorBuffer
        let sharedUp: DeepSeekV41GGMLTensorBuffer
        let sharedDown: DeepSeekV41GGMLTensorBuffer
    }

    private struct LayerWeights {
        let index: Int
        let stream: DeepSeekV41GGMLUnitStreamBuffer
        let engram: EngramWeights?
        let hcAttn: HCWeights
        let attn: AttentionWeights
        let hcFfn: HCWeights
        let moe: MoEWeights
    }

    private final class KVSourceState {
        let ratio: Int
        var capacity: Int
        var compKVCache: MTLBuffer
        var indexKCache: MTLBuffer
        var pendingKVA: MTLBuffer?
        var pendingKVB: MTLBuffer?
        var pendingScoreA: MTLBuffer?
        var pendingScoreB: MTLBuffer?
        var pendingIsA: Bool = true

        var pendingKVIn: MTLBuffer? { pendingIsA ? pendingKVA : pendingKVB }
        var pendingKVOut: MTLBuffer? { pendingIsA ? pendingKVB : pendingKVA }
        var pendingScoreIn: MTLBuffer? { pendingIsA ? pendingScoreA : pendingScoreB }
        var pendingScoreOut: MTLBuffer? { pendingIsA ? pendingScoreB : pendingScoreA }

        var byteCount: Int {
            compKVCache.length + indexKCache.length
                + (pendingKVA?.length ?? 0) + (pendingKVB?.length ?? 0)
                + (pendingScoreA?.length ?? 0) + (pendingScoreB?.length ?? 0)
        }

        var allBuffers: [MTLBuffer] {
            var out: [MTLBuffer] = [compKVCache, indexKCache]
            if let b = pendingKVA { out.append(b) }
            if let b = pendingKVB { out.append(b) }
            if let b = pendingScoreA { out.append(b) }
            if let b = pendingScoreB { out.append(b) }
            return out
        }

        init(
            ratio: Int,
            capacity: Int,
            compKVCache: MTLBuffer,
            indexKCache: MTLBuffer,
            pendingKVA: MTLBuffer?,
            pendingKVB: MTLBuffer?,
            pendingScoreA: MTLBuffer?,
            pendingScoreB: MTLBuffer?
        ) {
            self.ratio = ratio
            self.capacity = capacity
            self.compKVCache = compKVCache
            self.indexKCache = indexKCache
            self.pendingKVA = pendingKVA
            self.pendingKVB = pendingKVB
            self.pendingScoreA = pendingScoreA
            self.pendingScoreB = pendingScoreB
        }

        func flipPending() { pendingIsA.toggle() }

        func zeroPending() {
            if let b = pendingKVA { memset(b.contents(), 0, b.length) }
            if let b = pendingKVB { memset(b.contents(), 0, b.length) }
            if let b = pendingScoreA { memset(b.contents(), 0, b.length) }
            if let b = pendingScoreB { memset(b.contents(), 0, b.length) }
            pendingIsA = true
        }
    }

    private final class GPUIndexerState {
        let minRatio: Int
        var capacity: Int
        var scoresBuf: MTLBuffer         // [capacity] Float32 (.storageModePrivate)
        var candBMaxBuf: MTLBuffer       // [capacity] Float32 (.storageModePrivate)
        var candBlockMaskBuf: MTLBuffer  // [capacity] UInt8   (.storageModePrivate)
        let compIdxsBuf: MTLBuffer       // [max(1, indexTopK)] UInt32 (.storageModePrivate)
        let compOffsBuf: MTLBuffer       // [1] UInt32 (16 B, .storageModePrivate)
        let compCountsBuf: MTLBuffer     // [1] UInt32 (16 B, .storageModePrivate)

        var selection: (idxs: MTLBuffer, offs: MTLBuffer, counts: MTLBuffer) {
            (idxs: compIdxsBuf, offs: compOffsBuf, counts: compCountsBuf)
        }

        var allBuffers: [MTLBuffer] {
            [scoresBuf, candBMaxBuf, candBlockMaskBuf, compIdxsBuf, compOffsBuf, compCountsBuf]
        }

        var byteCount: Int {
            scoresBuf.length + candBMaxBuf.length + candBlockMaskBuf.length
                + compIdxsBuf.length + compOffsBuf.length + compCountsBuf.length
        }

        init(
            minRatio: Int,
            capacity: Int,
            scoresBuf: MTLBuffer,
            candBMaxBuf: MTLBuffer,
            candBlockMaskBuf: MTLBuffer,
            compIdxsBuf: MTLBuffer,
            compOffsBuf: MTLBuffer,
            compCountsBuf: MTLBuffer
        ) {
            self.minRatio = minRatio
            self.capacity = capacity
            self.scoresBuf = scoresBuf
            self.candBMaxBuf = candBMaxBuf
            self.candBlockMaskBuf = candBlockMaskBuf
            self.compIdxsBuf = compIdxsBuf
            self.compOffsBuf = compOffsBuf
            self.compCountsBuf = compCountsBuf
        }
    }

    private final class Workspace {
        static let argmaxMaxGroups = 256

        let tokenCapacity: Int
        let hiddenA: MTLBuffer           // [T, hc * D] (shared: captureTrace)
        let hiddenB: MTLBuffer           // [T, hc * D] (shared: captureTrace)
        let hcInvRMS: MTLBuffer          // [T] (private)
        let hcProj: MTLBuffer            // [T, hc_mix_dim] (private)
        let prePrev: MTLBuffer           // [T, hc] (private)
        let attnPre: MTLBuffer           // [T, hc] (private)
        let hcPost: MTLBuffer            // [T, hc] (private)
        let hcComb: MTLBuffer            // [T, hc * hc] (private)
        let cur: MTLBuffer               // [T, D] (private)
        let normed: MTLBuffer            // [T, D] (shared: captureTrace)
        let branchOut: MTLBuffer         // [T, D] (private)
        let engramRows: MTLBuffer        // [T, engramRowsPerToken * engramHeadDim] (private)
        let engramKV: MTLBuffer          // [T, (hc + 1) * D] (private)
        let qrRaw: MTLBuffer             // [T, q_lora] (private)
        let qr: MTLBuffer                // [T, q_lora] (private)
        let q: MTLBuffer                 // [T, H * Dh] (private; deadScratchPool GPU-only)
        let kvRaw: MTLBuffer             // [T, Dh] (private)
        let kv: MTLBuffer                // [T, Dh] (private)
        let windowKeys: MTLBuffer        // [(windowSize - 1 + T), Dh] (private)
        let compStateKV: MTLBuffer       // [T, Dh] (private)
        let compStateScore: MTLBuffer    // [T, Dh] (private)
        let compPooled: MTLBuffer        // [T, Dh] (private)
        let compLatent: MTLBuffer        // [T, Dh] (private)
        let idxKRaw: MTLBuffer           // [T, idxDim] (private)
        let idxQ: MTLBuffer              // [T, idxH * idxDim] (private)
        let idxW: MTLBuffer              // [T, idxH] (private)
        let attnOut: MTLBuffer           // [T, H * Dh] (private; deadScratchPool GPU-only)
        let attnOutGTD: MTLBuffer        // [oGroups, T, headsPerGroup * Dh] (private; deadScratchPool)
        let oaGTD: MTLBuffer             // [oGroups, T, oLora] (private; deadScratchPool)
        let oaTGD: MTLBuffer             // [T, oGroups * oLora] (private; deadScratchPool)
        let routerLogits: MTLBuffer      // [T, E] (shared: T>1 host route + Wave A-2 waveWeightsBuf)
        let sharedGate: MTLBuffer        // [T, inter] (private; deadScratchPool)
        let sharedUp: MTLBuffer          // [T, inter] (private; deadScratchPool)
        let sharedMid: MTLBuffer         // [T, inter] (private; deadScratchPool)
        let routedGate: MTLBuffer        // [K, inter] (private)
        let routedUp: MTLBuffer          // [K, inter] (private)
        let routedMid: MTLBuffer         // [K, inter] (private)
        let routedDown: MTLBuffer        // [K, D] (private; deadScratchPool)
        let routedSlots: MTLBuffer       // [K] UInt32 (shared: SLRU host read/write + trace)
        let routedWeights: MTLBuffer     // [K] Float (shared: trace)
        let dummyU32: MTLBuffer          // 16 bytes for unused comp_idxs binding when has_comp == 0 (private)
        let argmaxPartialVals: MTLBuffer // [256] Float32 (private)
        let argmaxPartialIdxs: MTLBuffer // [256] UInt32 (private)
        let argmaxResult: MTLBuffer      // 16 bytes [bestIdx: UInt32, bestVal: Float32, ...] (shared)

        let allBuffers: [MTLBuffer]
        let privateBufferCount: Int
        let sharedBufferCount: Int
        let totalBytes: Int

        init(device: MTLDevice, config c: DeepSeekV41Config, tokenCapacity T: Int) throws {
            let f32 = MemoryLayout<Float>.stride
            func makeShared(_ elems: Int, _ label: String) throws -> MTLBuffer {
                let bytes = Swift.max(16, elems * f32)
                guard let b = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                    throw DeepSeekV41GGMLPassError.allocationFailed(label: label, bytes: bytes)
                }
                b.label = "minirun.v41ggml.ws.\(label)"
                return b
            }
            func makePrivate(_ elems: Int, _ label: String) throws -> MTLBuffer {
                let bytes = Swift.max(16, elems * f32)
                guard let b = device.makeBuffer(length: bytes, options: .storageModePrivate) else {
                    throw DeepSeekV41GGMLPassError.allocationFailed(label: label, bytes: bytes)
                }
                b.label = "minirun.v41ggml.ws.\(label)"
                return b
            }

            let D = c.hiddenSize
            let hc = c.hyperConnectionMultiplicity
            let hcD = hc * D
            let mixDim = (2 + hc) * hc
            let H = c.numberOfAttentionHeads
            let Dh = c.attentionHeadDimension
            let qLora = c.queryLowRank
            let oGroups = c.outputGroups
            let oLora = c.outputLowRank
            let idxH = c.indexHeadCount
            let idxD = c.indexHeadDimension
            let E = c.routedExpertCount
            let K = c.expertsPerToken
            let inter = c.expertIntermediateSize
            let engramFeat = c.engramLayerIDs.isEmpty ? 1 : (c.engramRowsPerToken * c.engramHeadDimension)
            let engramKVDim = c.engramLayerIDs.isEmpty ? 1 : ((hc + 1) * D)
            let maxWinRows = (c.slidingWindow - 1) + T

            self.tokenCapacity = T
            self.hiddenA = try makeShared(T * hcD, "hiddenA")
            self.hiddenB = try makeShared(T * hcD, "hiddenB")
            self.hcInvRMS = try makePrivate(T, "hcInvRMS")
            self.hcProj = try makePrivate(T * mixDim, "hcProj")
            self.prePrev = try makePrivate(T * hc, "prePrev")
            self.attnPre = try makePrivate(T * hc, "attnPre")
            self.hcPost = try makePrivate(T * hc, "hcPost")
            self.hcComb = try makePrivate(T * hc * hc, "hcComb")
            self.cur = try makePrivate(T * D, "cur")
            self.normed = try makeShared(T * D, "normed")
            self.branchOut = try makePrivate(T * D, "branchOut")
            self.engramRows = try makePrivate(T * engramFeat, "engramRows")
            self.engramKV = try makePrivate(T * engramKVDim, "engramKV")
            self.qrRaw = try makePrivate(T * qLora, "qrRaw")
            self.qr = try makePrivate(T * qLora, "qr")
            self.q = try makePrivate(T * H * Dh, "q")
            self.kvRaw = try makePrivate(T * Dh, "kvRaw")
            self.kv = try makePrivate(T * Dh, "kv")
            self.windowKeys = try makePrivate(maxWinRows * Dh, "windowKeys")
            self.compStateKV = try makePrivate(T * Dh, "compStateKV")
            self.compStateScore = try makePrivate(T * Dh, "compStateScore")
            self.compPooled = try makePrivate(T * Dh, "compPooled")
            self.compLatent = try makePrivate(T * Dh, "compLatent")
            self.idxKRaw = try makePrivate(T * idxD, "idxKRaw")
            self.idxQ = try makePrivate(T * idxH * idxD, "idxQ")
            self.idxW = try makePrivate(T * idxH, "idxW")
            self.attnOut = try makePrivate(T * H * Dh, "attnOut")
            self.attnOutGTD = try makePrivate(T * H * Dh, "attnOutGTD")
            self.oaGTD = try makePrivate(T * oGroups * oLora, "oaGTD")
            self.oaTGD = try makePrivate(T * oGroups * oLora, "oaTGD")
            self.routerLogits = try makeShared(T * E, "routerLogits")
            self.sharedGate = try makePrivate(T * inter, "sharedGate")
            self.sharedUp = try makePrivate(T * inter, "sharedUp")
            self.sharedMid = try makePrivate(T * inter, "sharedMid")
            self.routedGate = try makePrivate(K * inter, "routedGate")
            self.routedUp = try makePrivate(K * inter, "routedUp")
            self.routedMid = try makePrivate(K * inter, "routedMid")
            self.routedDown = try makePrivate(K * D, "routedDown")
            self.routedSlots = try makeShared(K, "routedSlots")
            self.routedWeights = try makeShared(K, "routedWeights")
            self.dummyU32 = try makePrivate(4, "dummyU32")
            self.argmaxPartialVals = try makePrivate(Self.argmaxMaxGroups, "argmaxPartialVals")
            self.argmaxPartialIdxs = try makePrivate(Self.argmaxMaxGroups, "argmaxPartialIdxs")
            self.argmaxResult = try makeShared(4, "argmaxResult")

            let sharedList: [MTLBuffer] = [
                hiddenA, hiddenB, normed, routerLogits, routedSlots, routedWeights, argmaxResult,
            ]
            let privateList: [MTLBuffer] = [
                hcInvRMS, hcProj, prePrev, attnPre, hcPost, hcComb,
                cur, branchOut, engramRows, engramKV, qrRaw, qr, q, kvRaw, kv,
                windowKeys, compStateKV, compStateScore, compPooled, compLatent,
                idxKRaw, idxQ, idxW, attnOut, attnOutGTD, oaGTD, oaTGD,
                sharedGate, sharedUp, sharedMid,
                routedGate, routedUp, routedMid, routedDown, dummyU32,
                argmaxPartialVals, argmaxPartialIdxs,
            ]
            let all = sharedList + privateList
            self.allBuffers = all
            self.sharedBufferCount = sharedList.count
            self.privateBufferCount = privateList.count
            self.totalBytes = all.reduce(0) { (acc: Int, b: MTLBuffer) -> Int in acc + b.length }
        }
    }

    // MARK: - Stored Properties

    public let container: DeepSeekV41GGMLContainer
    public let configuration: Configuration
    public let device: MTLDevice
    public let expertPool: GGMLExpertSlabPool
    /// Most recent outcome from ``beginReplySlabLock()``; `nil` when slab locking has not been
    /// requested. Unless it is complete, no slab is wired.
    public var expertSlabLock: MemoryLockOutcome? {
        slabLockMutex.withLock { _expertSlabLock }
    }
    /// Whether streamed expert slabs are currently wired for an active reply.
    public var isExpertSlabLockActive: Bool {
        slabLockMutex.withLock { slabLockActive }
    }
    /// Whether the active reply's slab lock was released early by macOS memory pressure.
    public var slabLockReleasedForMemoryPressure: Bool {
        slabLockMutex.withLock { _slabLockReleasedForMemoryPressure }
    }
    /// Wall seconds spent in the most recent ``beginReplySlabLock()`` call (for diagnostics).
    internal var lastReplySlabLockSeconds: Double {
        slabLockMutex.withLock { _lastReplySlabLockSeconds }
    }
    private let expertSlabLockCalls: MemoryLockCalls
    private let slabLockMutex = NSLock()
    private let slabLockPressureQueue = DispatchQueue(
        label: "minirun.v41ggml.slab_lock_pressure", qos: .utility)
    private var slabLockActive = false
    private var slabLockGeneration: UInt64 = 0
    private var slabLockPressureSource: DispatchSourceMemoryPressure?
    private var _expertSlabLock: MemoryLockOutcome?
    private var _slabLockReleasedForMemoryPressure = false
    private var _lastReplySlabLockSeconds: Double = 0
    public var config: DeepSeekV41Config { container.config }
    public var quantKernels: GGMLQuantMetalKernels? { _quantKernels }

    private var _quantKernels: GGMLQuantMetalKernels?
    private var _v41Runtime: NativeMetalRuntime?
    private var _pipelines: Pipelines?
    private var routerEvent: MTLSharedEvent?
    private var routerEventListener: MTLSharedEventListener?
    private var routerEventValue: UInt64 = 0
    /// `nil` when it is not wanted, or could not be made (visible for unit tests).
    internal private(set) var gapFiller: DeepSeekV41GGMLGapFiller?

    /// The experts a layer's guess ranks, best first. `nil` when the pass makes no guesses.
    private var guessedExperts: MTLBuffer?
    /// Early reads a layer of the step under way may start.
    private var expertGuessesInStep = 0

    private let engramTokenMap: DeepSeekV41GGMLEngramTokenMap?
    private var plainRoPEFreqsBuf: MTLBuffer?
    private var compRoPEFreqsBuf: MTLBuffer?

    private struct ReusableBufferSlot: @unchecked Sendable {
        let buffer: MTLBuffer
        let region: LockableRegion
    }

    private final class PrefetchHandle<Value>: @unchecked Sendable {
        private let group = DispatchGroup()
        private let lock = NSLock()
        private var cancelled = false
        private var result: Result<Value, Error>?

        init(
            queue: DispatchQueue,
            work: @escaping @Sendable (_ isCancelled: @escaping @Sendable () -> Bool) throws -> Value?
        ) {
            group.enter()
            queue.async { [self] in
                defer { group.leave() }
                let checkCancelled: @Sendable () -> Bool = { [self] in
                    self.lock.withLock { self.cancelled }
                }
                guard !checkCancelled() else { return }
                let outcome: Result<Value, Error>?
                do {
                    if let value = try autoreleasepool(invoking: { try work(checkCancelled) }) {
                        outcome = .success(value)
                    } else {
                        outcome = nil
                    }
                } catch {
                    outcome = .failure(error)
                }
                if let outcome {
                    lock.withLock { result = outcome }
                }
            }
        }

        func wait() throws -> Value {
            group.wait()
            let outcome = lock.withLock { result }
            guard let outcome else {
                throw DeepSeekV41GGMLPassError.commandBufferFailed(
                    "background prefetch cancelled before completion")
            }
            return try outcome.get()
        }

        func cancelAndWait() {
            lock.withLock { cancelled = true }
            group.wait()
        }
    }

    private var residentLayers: [LayerWeights]
    private var streamedDenseSlots: [ReusableBufferSlot]
    private var streamedHeadSlots: [ReusableBufferSlot]
    private let densePrefetchQueue = DispatchQueue(
        label: "minirun.v41ggml.dense_prefetch", qos: .userInteractive)
    private let headPrefetchQueue = DispatchQueue(
        label: "minirun.v41ggml.head_prefetch", qos: .userInteractive)
    private let engramPrefetchQueue = DispatchQueue(
        label: "minirun.v41ggml.engram_prefetch", qos: .userInteractive, attributes: .concurrent)
    private var globalNormStream: DeepSeekV41GGMLUnitStreamBuffer?
    private var outputNormWeight: DeepSeekV41GGMLTensorBuffer?
    private var residentHead: GGMLHeadWindowBuffer?
    private var workspace: Workspace?
    private var logitsBuf: MTLBuffer?
    private var logitsTokenCapacity: Int
    private var lastLogitsElemOffset: Int = 0
    private var hasValidLastLogits: Bool = false

    // Mutable sequence state.
    private var _position: Int = 0
    private var hasDecodedSinceReset: Bool = false
    private var prefillTokensSinceLastDecode: Int = 0
    private var engramPrevTokens: [Int] = []
    private var windowRings: [Int: MTLBuffer] = [:]
    private var kvSourceStates: [Int: KVSourceState] = [:]
    private var indexerState: GPUIndexerState?

    private var isShutDown: Bool = false

    /// Number of Metal command buffers committed during the most recent
    /// ``forward(tokens:allTokenLogits:captureTrace:)`` call (for unit tests).
    internal private(set) var lastForwardCommandBufferCount: Int = 0
    /// Number of mid-CB `MTLSharedEvent` router signals emitted during the most recent
    /// ``forward(tokens:allTokenLogits:captureTrace:)`` call (for unit tests).
    internal private(set) var lastForwardRouterEventSignalCount: Int = 0
    /// The experts each layer's guess ranked during the most recent `forward` call, one mid-CB
    /// signal a layer (for unit tests).
    internal private(set) var lastForwardGuesses: [[Int]] = []
    /// Number of layers that split routed-expert execution across multiple command buffers
    /// (hit-first / streaming-miss overlap) during the most recent `forward` call (for unit tests).
    internal private(set) var lastForwardSplitMoELayerCount: Int = 0
    /// Number of leading layers the most recent `forward` call executed (for unit tests).
    internal private(set) var lastForwardLayerCount: Int = 0
    /// Number of Engram layers served from step-start/deferred async background prefetch during
    /// the most recent `forward` call (for unit tests).
    internal private(set) var lastForwardAsyncEngramPrefetchCount: Int = 0
    /// Whether the most recent multi-token `forward` activated short follow-up `.protected` preservation.
    internal private(set) var lastPrefillUsedShortFollowUpProtection: Bool = false
    /// Makes the compute encoders in place of ``makeComputeEncoder(on:)`` (for unit tests).
    internal var makeEncoderForTesting: ((MTLCommandBuffer) -> MTLComputeCommandEncoder?)?
    /// Called with every command buffer of a pass that streams experts, just before its commit (for tests).
    internal var willCommitForTesting: ((MTLCommandBuffer) -> Void)?
    /// The queue's residency set and the dense weights' and the head's buffers (for tests).
    internal var residencyForTesting: (set: NativeResidencySet?, weights: [MTLBuffer]) {
        (_v41Runtime?.residency, residentLayers.map(\.stream.buffer) + (residentHead.map { [$0.buffer] } ?? []))
    }

    /// Current sequence position (total tokens processed since init or last ``reset()``).
    public var position: Int { _position }

    /// Current compressed KV cache capacity per KV-source layer (for diagnostics and tests).
    var compressedKVCapacities: [Int: Int] {
        kvSourceStates.mapValues(\.capacity)
    }

    /// Number of pre-allocated reusable dense-stream Metal buffers (0 when resident).
    internal var streamedDenseSlotCount: Int { streamedDenseSlots.count }
    /// Number of pre-allocated reusable streamed-head window Metal buffers (0 when resident).
    internal var streamedHeadSlotCount: Int { streamedHeadSlots.count }
    /// Backing addresses of reusable streamed dense slots (for unit tests verifying reuse).
    internal var streamedDenseBufferPointersForTesting: [UnsafeMutableRawPointer] {
        streamedDenseSlots.map(\.region.pointer)
    }
    /// Backing addresses of reusable streamed head slots (for unit tests verifying reuse).
    internal var streamedHeadBufferPointersForTesting: [UnsafeMutableRawPointer] {
        streamedHeadSlots.map(\.region.pointer)
    }

    /// Exact live resident Metal buffer accounting. Drops to `0` on ``shutdown()``.
    public var memoryAccounting: MemoryAccounting {
        let denseLayersBytes = residentLayers.reduce(0) { $0 + $1.stream.buffer.length }
        let streamedDenseBytes = streamedDenseSlots.reduce(0) { $0 + $1.buffer.length }
        let globalNormBytes = globalNormStream?.buffer.length ?? 0
        let streamedHeadBytes = streamedHeadSlots.reduce(0) { $0 + $1.buffer.length }
        let stateBytes =
            windowRings.values.reduce(0) { $0 + $1.length }
            + kvSourceStates.values.reduce(0) { $0 + $1.byteCount }
            + (indexerState?.byteCount ?? 0)
        let wsBytes =
            (workspace?.totalBytes ?? 0)
            + (logitsBuf?.length ?? 0)
            + (plainRoPEFreqsBuf?.length ?? 0)
            + (compRoPEFreqsBuf?.length ?? 0)
            + (gapFiller == nil ? 0 : DeepSeekV41GGMLGapFiller.bufferBytes)
            + (guessedExperts?.length ?? 0)
        return MemoryAccounting(
            denseStreamBytes: denseLayersBytes + globalNormBytes + streamedDenseBytes,
            expertSlabBytes: expertPool.residentBufferBytes,
            headBufferBytes: (residentHead?.buffer.length ?? 0) + streamedHeadBytes,
            workspaceBytes: wsBytes,
            stateBufferBytes: stateBytes,
            quantKernelResidentBytes: _quantKernels?.residentBufferBytes ?? 0)
    }

    /// `MTLBinaryArchive` cache diagnostics for both Metal kernel libraries.
    var pipelineCacheStats: (quant: NativePipelineCache.Stats, v41: NativePipelineCache.Stats)? {
        guard let qk = _quantKernels, let rt = _v41Runtime else { return nil }
        return (qk.pipelineCacheStats, rt.pipelineCache.stats)
    }

    /// Queue-only `NativeResidencySet` diagnostics (for unit tests).
    internal var residencyStats: (
        isActive: Bool,
        allocationCount: Int,
        trackedResidentBytes: UInt64,
        commitCount: Int,
        requestResidencyCount: Int
    )? {
        guard let res = _v41Runtime?.residency else { return nil }
        return (
            isActive: res.isActive,
            allocationCount: res.allocationCount,
            trackedResidentBytes: res.trackedResidentBytes,
            commitCount: res.commitCount,
            requestResidencyCount: res.requestResidencyCount)
    }

    /// Counts of `.storageModePrivate` vs `.storageModeShared` workspace buffers (for unit tests).
    internal var workspaceStorageModeCounts: (privateCount: Int, sharedCount: Int)? {
        guard let ws = workspace else { return nil }
        return (ws.privateBufferCount, ws.sharedBufferCount)
    }

    // MARK: - Init & Shutdown

    /// `expertSlabLockCalls` wire the slabs for ``Configuration/locksExpertSlabs``; a test states
    /// its own, to see a refusal.
    public init(
        container: DeepSeekV41GGMLContainer,
        configuration: Configuration = Configuration(),
        device: MTLDevice? = MTLCreateSystemDefaultDevice(),
        ubcVictimCacheConfiguration: UBCVictimCache.Configuration? = nil,
        expertSlabLockCalls: MemoryLockCalls = .system
    ) throws {
        let c = container.config
        guard c.attentionHeadDimension <= 2048 else {
            throw DeepSeekV41GGMLPassError.unsupportedGeometry(
                "head_dim \(c.attentionHeadDimension) exceeds Metal kernel limit 2048")
        }
        guard c.hyperConnectionMultiplicity <= 8 else {
            throw DeepSeekV41GGMLPassError.unsupportedGeometry(
                "hc_mult \(c.hyperConnectionMultiplicity) exceeds Metal kernel limit 8")
        }
        guard c.ropeHeadDimension > 0, c.ropeHeadDimension % 2 == 0,
            c.attentionHeadDimension > c.ropeHeadDimension,
            c.indexHeadDimension >= c.ropeHeadDimension
        else {
            throw DeepSeekV41GGMLPassError.unsupportedGeometry(
                "invalid RoPE / head dimensions: head_dim=\(c.attentionHeadDimension), index_head_dim=\(c.indexHeadDimension), rope_dim=\(c.ropeHeadDimension)")
        }
        guard configuration.initialKVCapacity >= 1 else {
            throw DeepSeekV41GGMLPassError.configuration("initialKVCapacity must be >= 1")
        }
        guard configuration.expertQueueDepth >= 1 else {
            throw DeepSeekV41GGMLPassError.configuration("expertQueueDepth must be >= 1")
        }
        guard (0...2).contains(configuration.expertGuessesPerLayer) else {
            throw DeepSeekV41GGMLPassError.configuration("expertGuessesPerLayer must be in 0...2")
        }
        guard (1...2).contains(configuration.streamedDenseReadAheadDepth) else {
            throw DeepSeekV41GGMLPassError.configuration(
                "streamedDenseReadAheadDepth must be in 1...2")
        }
        guard (1...2).contains(configuration.streamedHeadReadAheadDepth) else {
            throw DeepSeekV41GGMLPassError.configuration(
                "streamedHeadReadAheadDepth must be in 1...2")
        }
        if case .streamed(let winRows) = configuration.headMode {
            guard winRows >= 1 else {
                throw DeepSeekV41GGMLPassError.configuration("streamed head windowRows must be >= 1")
            }
        }
        let slabWidth = configuration.expertSlabWidth ?? c.routedExpertCount
        guard slabWidth >= c.expertsPerToken, slabWidth <= c.routedExpertCount else {
            throw DeepSeekV41GGMLPassError.configuration(
                "expertSlabWidth \(slabWidth) must be in \(c.expertsPerToken)...\(c.routedExpertCount)")
        }

        let resolvedDevice: MTLDevice
        if let device {
            resolvedDevice = device
        } else if let sys = MTLCreateSystemDefaultDevice() {
            resolvedDevice = sys
        } else {
            throw DeepSeekV41GGMLPassError.metalUnavailable
        }

        // 1. Compile / load both Metal libraries on the SAME device with MTLBinaryArchive caching.
        let quantKernels = try GGMLQuantMetalKernels(
            device: resolvedDevice,
            pipelineCacheDirectory: configuration.pipelineCacheDirectory,
            enableHeadMultiRow: false)  // Every matvec here has one row.
        guard let v41Runtime = NativeMetalRuntime(
            label: "minirun.v41-ggml",
            source: DeepSeekV41GGMLMetalSource.source + "\n" + Self.waveB2MetalSource,
            device: resolvedDevice,
            pipelineCacheDirectory: configuration.pipelineCacheDirectory)
        else {
            throw DeepSeekV41GGMLPassError.metalUnavailable
        }
        let pipelines = try Self.buildPipelines(runtime: v41Runtime, headDim: c.attentionHeadDimension)
        var gapFiller: DeepSeekV41GGMLGapFiller?
        if configuration.fillsGPUGaps, slabWidth < c.routedExpertCount,
            let pipeline = try? v41Runtime.pipeline(DeepSeekV41GGMLGapFiller.kernel)
        {
            gapFiller = DeepSeekV41GGMLGapFiller(pipeline: pipeline, device: resolvedDevice)
        }
        v41Runtime.pipelineCache.flush()

        // 2. Precompute plain & YaRN RoPE inverse frequencies -> resident Float32 buffers.
        let plainFreqs = DeepSeekV41GGMLReference.computeRoPEFrequencies(
            dimension: c.ropeHeadDimension,
            base: Double(c.ropeTheta),
            originalSequenceLength: 0,
            factor: Double(c.ropeFactor),
            betaFast: Double(c.ropeBetaFast),
            betaSlow: Double(c.ropeBetaSlow)
        ).map(Float.init)
        let compFreqs = DeepSeekV41GGMLReference.computeRoPEFrequencies(
            dimension: c.ropeHeadDimension,
            base: Double(c.compressionRopeTheta),
            originalSequenceLength: c.ropeOriginalLength,
            factor: Double(c.ropeFactor),
            betaFast: Double(c.ropeBetaFast),
            betaSlow: Double(c.ropeBetaSlow)
        ).map(Float.init)

        let plainRoPEBuf = try Self.makeFloatBuffer(
            device: resolvedDevice, values: plainFreqs, label: "minirun.v41ggml.rope_plain")
        let compRoPEBuf = try Self.makeFloatBuffer(
            device: resolvedDevice, values: compFreqs, label: "minirun.v41ggml.rope_comp")

        // 3. Load Engram token map (when Engram layers are present).
        let engramTokenMap: DeepSeekV41GGMLEngramTokenMap? =
            c.engramLayerIDs.isEmpty ? nil : try container.loadEngramTokenMap()

        // 4. Load global output_norm.weight, and either load all layer00..L-1
        //    deterministic streams (resident -> uncached: false so internal storage
        //    may clean-map them while streamed reads keep F_NOCACHE) or defer them
        //    to per-layer streaming.
        let globalNormStream = try container.loadUnitStream(
            unit: "global00", device: resolvedDevice,
            category: .globalNorm, uncached: false)
        let outputNormWeight = try Self.requireVector(
            globalNormStream, name: "output_norm.weight", expectedDims: [c.hiddenSize])

        var residentLayers: [LayerWeights] = []
        var streamedDenseSlots: [ReusableBufferSlot] = []
        if configuration.residentDenseStreams {
            residentLayers.reserveCapacity(c.numberOfLayers)
            for il in 0..<c.numberOfLayers {
                let unit = DeepSeekV41GGMLManifest.layerUnit(il)
                let stream = try container.loadUnitStream(
                    unit: unit, device: resolvedDevice,
                    category: .layerDense, uncached: false)
                residentLayers.append(try Self.bindLayerWeights(index: il, stream: stream, config: c))
            }
        } else {
            let denseDepth = c.numberOfLayers > 1 ? configuration.streamedDenseReadAheadDepth : 1
            let maxDenseBytes = try container.maxLayerDenseStreamByteCount()
            streamedDenseSlots.reserveCapacity(denseDepth)
            for slot in 0..<denseDepth {
                let allocated = try DeepSeekV41GGMLContainer.allocateReusableMetalBuffer(
                    device: resolvedDevice,
                    byteCount: maxDenseBytes,
                    kind: "v41GgmlStreamedDenseSlot",
                    label: "minirun.v41ggml.streamed_dense.\(slot)")
                streamedDenseSlots.append(
                    ReusableBufferSlot(buffer: allocated.buffer, region: allocated.region))
            }
        }

        // 5. Resident Q5_K output head (or pre-allocated reusable streamed row-window buffers).
        let residentHead: GGMLHeadWindowBuffer?
        var streamedHeadSlots: [ReusableBufferSlot] = []
        switch configuration.headMode {
        case .resident:
            residentHead = try container.loadFullHead(
                device: resolvedDevice, uncached: false)
        case .streamed(let windowRows):
            residentHead = nil
            let clampedRows = Swift.min(Swift.max(1, windowRows), c.vocabularySize)
            let headDepth = clampedRows < c.vocabularySize ? configuration.streamedHeadReadAheadDepth : 1
            let headWinBytes = try container.headWindowByteCount(windowRows: clampedRows)
            streamedHeadSlots.reserveCapacity(headDepth)
            for slot in 0..<headDepth {
                let allocated = try DeepSeekV41GGMLContainer.allocateReusableMetalBuffer(
                    device: resolvedDevice,
                    byteCount: headWinBytes,
                    kind: "v41GgmlStreamedHeadSlot",
                    label: "minirun.v41ggml.streamed_head.\(slot)")
                streamedHeadSlots.append(
                    ReusableBufferSlot(buffer: allocated.buffer, region: allocated.region))
            }
        }

        // 6. EXPB v3 routed-expert slab pool (auto-preloaded when full residency;
        //    Dual-FD Selective UBC Victim Cache active on SLRU when bypassesFileCache == true,
        //    with capability-scaled 96-slot ring for 384-expert V4.1 when headroom permits).
        let isFullResidency = (slabWidth == c.routedExpertCount)
        let enableUBC = !isFullResidency && configuration.bypassesFileCache && configuration.usesUBCVictimCache
        let resolvedUBCConfig: UBCVictimCache.Configuration?
        if enableUBC {
            if let explicitUBC = ubcVictimCacheConfiguration {
                resolvedUBCConfig = explicitUBC
            } else {
                let denseBytes = residentLayers.reduce(UInt64(globalNormStream.buffer.length)) {
                    (acc: UInt64, lw: LayerWeights) -> UInt64 in
                    acc &+ UInt64(lw.stream.buffer.length)
                }
                let headBytes = UInt64(residentHead?.buffer.length ?? 0)
                let slabBudgetBytes = try GGMLExpertSlabPool.totalBudgetBytes(
                    layers: try container.expertLayerDescriptors(), width: slabWidth)
                let estimatedBudgetBytes = denseBytes &+ headBytes &+ slabBudgetBytes
                resolvedUBCConfig = GGMLExpertSlabPool.resolveUBCVictimCacheConfiguration(
                    declaredBudgetBytes: estimatedBudgetBytes,
                    expertCount: c.routedExpertCount)
            }
        } else {
            resolvedUBCConfig = nil
        }
        let expertPool = try container.makeExpertSlabPool(
            device: resolvedDevice,
            width: slabWidth,
            queueDepth: configuration.expertQueueDepth,
            verifiesDigests: configuration.verifiesExpertDigests,
            bypassesFileCache: configuration.bypassesFileCache,
            usesUBCVictimCache: enableUBC,
            ubcVictimCacheConfiguration: resolvedUBCConfig,
            preloadFullResidency: isFullResidency)

        // 7. Allocate initial workspace, logits, sliding-window rings, and KV-source caches.
        let workspace = try Workspace(device: resolvedDevice, config: c, tokenCapacity: 1)
        let logitsBuf = try Self.makeBuffer(
            device: resolvedDevice,
            byteCount: c.vocabularySize * MemoryLayout<Float>.stride,
            label: "minirun.v41ggml.ws.logits")

        var guessedExperts: MTLBuffer?
        if configuration.expertGuessesPerLayer > 0, !isFullResidency {
            guessedExperts = try Self.makeBuffer(
                device: resolvedDevice,
                byteCount: Configuration.expertGuessBytes(
                    guessesPerLayer: configuration.expertGuessesPerLayer,
                    expertsPerToken: c.expertsPerToken, expertCount: c.routedExpertCount),
                label: "minirun.v41ggml.guessed_experts")
        }

        let ringBytes = c.slidingWindow * c.attentionHeadDimension * MemoryLayout<Float>.stride
        var windowRings: [Int: MTLBuffer] = [:]
        windowRings.reserveCapacity(c.numberOfLayers)
        var kvSourceStates: [Int: KVSourceState] = [:]

        for il in 0..<c.numberOfLayers {
            windowRings[il] = try Self.makeZeroedBuffer(
                device: resolvedDevice, byteCount: ringBytes,
                label: "minirun.v41ggml.window_ring.\(il)")
            if c.keyValueSourceLayers.contains(il) {
                let ratio = try c.compressionRatio(block: il)
                let maxComp = Swift.max(1, c.maximumPositionCount / ratio)
                let initCap = Swift.min(maxComp, Swift.max(1, configuration.initialKVCapacity / ratio))
                kvSourceStates[il] = try Self.allocateKVSourceState(
                    device: resolvedDevice, config: c, layer: il, ratio: ratio, capacity: initCap)
            }
        }

        var indexerState: GPUIndexerState? = nil
        let nonzeroIndexRatios = try c.indexSourceLayers.map { (il: Int) throws -> Int in
            try c.compressionRatio(block: il)
        }.filter { (r: Int) -> Bool in r > 0 }
        if let minIndexRatio = nonzeroIndexRatios.min() {
            let maxComp = Swift.max(1, c.maximumPositionCount / minIndexRatio)
            let initCap = Swift.min(maxComp, Swift.max(1, configuration.initialKVCapacity / minIndexRatio))
            indexerState = try Self.allocateGPUIndexerState(
                device: resolvedDevice, config: c, minRatio: minIndexRatio, capacity: initCap)
        }

        // 8. Register all permanent resident Metal buffers in the queue-only `NativeResidencySet`
        //    (`requestResidency: false`, `unretainedCommandBuffers: false`, respecting capacity).
        var permanentBuffers: [MTLBuffer] = [
            quantKernels.gridTablesBuffer,
            plainRoPEBuf,
            compRoPEBuf,
            globalNormStream.buffer,
            logitsBuf,
        ]
        permanentBuffers.reserveCapacity(
            permanentBuffers.count + residentLayers.count + workspace.allBuffers.count
                + windowRings.count + kvSourceStates.count * 6 + (isFullResidency ? c.numberOfLayers : 0) + 8)
        for layer in residentLayers {
            permanentBuffers.append(layer.stream.buffer)
        }
        for slot in streamedDenseSlots {
            permanentBuffers.append(slot.buffer)
        }
        if let head = residentHead {
            permanentBuffers.append(head.buffer)
        }
        for slot in streamedHeadSlots {
            permanentBuffers.append(slot.buffer)
        }
        permanentBuffers.append(contentsOf: workspace.allBuffers)
        if let guessedExperts {
            permanentBuffers.append(guessedExperts)
        }
        for ring in windowRings.values {
            permanentBuffers.append(ring)
        }
        for state in kvSourceStates.values {
            permanentBuffers.append(contentsOf: state.allBuffers)
        }
        if let idxState = indexerState {
            permanentBuffers.append(contentsOf: idxState.allBuffers)
        }
        if isFullResidency {
            for il in 0..<c.numberOfLayers {
                if let slab = expertPool.fullResidencySlab(layer: il) {
                    permanentBuffers.append(slab.buffer)
                }
            }
        }
        v41Runtime.residency?.add(permanentBuffers, commit: true)

        let routerEvent = resolvedDevice.makeSharedEvent()
        let routerEventListener = MTLSharedEventListener(
            dispatchQueue: DispatchQueue(
                label: "minirun.v41ggml.router_event", qos: .userInteractive))

        self.container = container
        self.configuration = configuration
        self.device = resolvedDevice
        self.expertPool = expertPool
        self.expertSlabLockCalls = expertSlabLockCalls
        self._quantKernels = quantKernels
        self._v41Runtime = v41Runtime
        self._pipelines = pipelines
        self.routerEvent = routerEvent
        self.routerEventListener = routerEventListener
        self.gapFiller = gapFiller
        self.guessedExperts = guessedExperts
        self.engramTokenMap = engramTokenMap
        self.plainRoPEFreqsBuf = plainRoPEBuf
        self.compRoPEFreqsBuf = compRoPEBuf
        self.residentLayers = residentLayers
        self.streamedDenseSlots = streamedDenseSlots
        self.streamedHeadSlots = streamedHeadSlots
        self.globalNormStream = globalNormStream
        self.outputNormWeight = outputNormWeight
        self.residentHead = residentHead
        self.workspace = workspace
        self.logitsBuf = logitsBuf
        self.logitsTokenCapacity = 1
        self.windowRings = windowRings
        self.kvSourceStates = kvSourceStates
        self.indexerState = indexerState
    }

    deinit {
        shutdown()
    }

    /// Resets sequence state (`position = 0`, cleared Engram history, zeroed
    /// sliding-window rings and compressor pending states) while keeping loaded
    /// weights, slab pool, and compiled Metal pipelines warm.
    public func reset() {
        guard !isShutDown else { return }
        autoreleasepool { () -> Void in
            _position = 0
            hasDecodedSinceReset = false
            prefillTokensSinceLastDecode = 0
            lastPrefillUsedShortFollowUpProtection = false
            lastLogitsElemOffset = 0
            hasValidLastLogits = false
            engramPrevTokens.removeAll(keepingCapacity: true)
            for ring in windowRings.values {
                memset(ring.contents(), 0, ring.length)
            }
            for state in kvSourceStates.values {
                state.zeroPending()
            }
        }
    }

    /// Wires streamed expert slabs for the duration of one reply when
    /// ``Configuration/locksExpertSlabs`` is enabled and the pass is not full residency.
    ///
    /// Arms a macOS memory-pressure listener (`.warning` / `.critical`) that immediately unwires
    /// all slabs if the system runs low on memory mid-reply. If `mlock` refuses any slab, every
    /// slab is unwired before returning so no partial lock leaks. Pair with ``endReplySlabLock()``
    /// (e.g. via `defer`) so zero bytes stay wired while idle.
    @discardableResult
    public func beginReplySlabLock() throws -> MemoryLockOutcome? {
        guard configuration.locksExpertSlabs, !expertPool.isFullResidency else { return nil }
        let startNs = DispatchTime.now().uptimeNanoseconds
        return try slabLockMutex.withLock {
            guard !isShutDown else { return nil }
            if slabLockActive { return _expertSlabLock }
            let outcome: MemoryLockOutcome?
            do {
                outcome = try expertPool.setLocksSlabs(true, calls: expertSlabLockCalls)
            } catch {
                _ = try? expertPool.setLocksSlabs(false)
                slabLockActive = false
                throw error
            }
            let endNs = DispatchTime.now().uptimeNanoseconds
            _lastReplySlabLockSeconds =
                endNs >= startNs ? Double(endNs - startNs) / 1_000_000_000.0 : 0
            if outcome?.isComplete != true {
                _ = try? expertPool.setLocksSlabs(false)
                _expertSlabLock = outcome
                _slabLockReleasedForMemoryPressure = false
                slabLockActive = false
                return outcome
            }
            slabLockGeneration &+= 1
            let generation = slabLockGeneration
            _expertSlabLock = outcome
            _slabLockReleasedForMemoryPressure = false
            slabLockActive = true
            let source = DispatchSource.makeMemoryPressureSource(
                eventMask: [.warning, .critical], queue: slabLockPressureQueue)
            source.setEventHandler { [weak self] in
                self?.releaseSlabLockForMemoryPressure(generation: generation)
            }
            slabLockPressureSource = source
            source.resume()
            return outcome
        }
    }

    /// Unwires streamed expert slabs and disarms the memory-pressure listener at the end of a
    /// reply. Safe to call repeatedly and from ``shutdown()``.
    public func endReplySlabLock() {
        slabLockMutex.withLock {
            slabLockGeneration &+= 1
            if let source = slabLockPressureSource {
                source.cancel()
                slabLockPressureSource = nil
            }
            let wasActive = slabLockActive
            slabLockActive = false
            if wasActive || expertPool.lockOutcome != nil {
                _ = try? expertPool.setLocksSlabs(false)
            }
        }
    }

    private func releaseSlabLockForMemoryPressure(generation: UInt64) {
        slabLockMutex.withLock {
            guard slabLockActive, slabLockGeneration == generation else { return }
            slabLockGeneration &+= 1
            if let source = slabLockPressureSource {
                source.cancel()
                slabLockPressureSource = nil
            }
            slabLockActive = false
            _slabLockReleasedForMemoryPressure = true
            _ = try? expertPool.setLocksSlabs(false)
        }
    }

    /// Monotonic reply-lock generation token (for unit tests verifying stale pressure events).
    internal var slabLockGenerationForTesting: UInt64 {
        slabLockMutex.withLock { slabLockGeneration }
    }

    /// Exercises the exact memory-pressure auto-release handler deterministically in unit tests.
    internal func simulateMemoryPressureForTesting(generation: UInt64? = nil) {
        let target = generation ?? slabLockMutex.withLock { slabLockGeneration }
        releaseSlabLockForMemoryPressure(generation: target)
    }

    /// Releases all GPU weight/state/slab/workspace/kernel buffers and shuts down
    /// the expert pool so ``memoryAccounting`` drops to `0`. Idempotent.
    public func shutdown() {
        let shouldShutDown: Bool = slabLockMutex.withLock {
            guard !isShutDown else { return false }
            isShutDown = true
            slabLockGeneration &+= 1
            if let source = slabLockPressureSource {
                source.cancel()
                slabLockPressureSource = nil
            }
            let wasActive = slabLockActive
            slabLockActive = false
            if wasActive || expertPool.lockOutcome != nil {
                _ = try? expertPool.setLocksSlabs(false)
            }
            return true
        }
        guard shouldShutDown else { return }
        gapFiller?.endStep()
        gapFiller = nil
        if let rt = _v41Runtime {
            rt.residency?.teardown(from: rt.queue)
        }
        expertPool.shutdown()
        residentLayers.removeAll(keepingCapacity: false)
        streamedDenseSlots.removeAll(keepingCapacity: false)
        streamedHeadSlots.removeAll(keepingCapacity: false)
        globalNormStream = nil
        outputNormWeight = nil
        residentHead = nil
        workspace = nil
        guessedExperts = nil
        logitsBuf = nil
        logitsTokenCapacity = 0
        lastLogitsElemOffset = 0
        hasValidLastLogits = false
        plainRoPEFreqsBuf = nil
        compRoPEFreqsBuf = nil
        windowRings.removeAll(keepingCapacity: false)
        kvSourceStates.removeAll(keepingCapacity: false)
        indexerState = nil
        _pipelines = nil
        _v41Runtime = nil
        _quantKernels = nil
        routerEvent = nil
        routerEventListener = nil
    }

    private var activeWorkspace: Workspace { workspace! }
    private var activeQuantKernels: GGMLQuantMetalKernels { _quantKernels! }
    private var activeRuntime: NativeMetalRuntime { _v41Runtime! }
    private var activePipelines: Pipelines { _pipelines! }

    /// Copies the final token's `[vocabularySize]` float32 logits from the
    /// resident `logitsBuf` on demand (used after greedy decode steps that
    /// ran with `copyLogitsToHost: false`).
    public func readLastTokenLogits() throws -> [Float] {
        guard !isShutDown, let buf = logitsBuf else {
            throw DeepSeekV41GGMLPassError.shutDown
        }
        guard hasValidLastLogits else {
            return []
        }
        let V = config.vocabularySize
        return autoreleasepool { () -> [Float] in
            let base = buf.contents().bindMemory(to: Float.self, capacity: lastLogitsElemOffset + V)
            return Array(UnsafeBufferPointer(start: base.advanced(by: lastLogitsElemOffset), count: V))
        }
    }

    // MARK: - Forward & Stateful Decode

    /// Runs a single-token stateful decode step (`T = 1`).
    public func decode(
        token: Int,
        captureTrace: Bool = false,
        copyLogitsToHost: Bool = true
    ) throws -> ForwardOutput {
        if guessedExperts != nil {
            expertGuessesInStep = configuration.expertGuessesPerLayer
        }
        defer {
            if expertGuessesInStep > 0 {
                expertGuessesInStep = 0
                expertPool.settleGuesses()
            }
        }
        gapFiller?.beginStep()
        defer { gapFiller?.endStep() }
        let out = try forward(
            tokens: [token],
            allTokenLogits: true,
            captureTrace: captureTrace,
            copyLogitsToHost: copyLogitsToHost)
        hasDecodedSinceReset = true
        prefillTokensSinceLastDecode = 0
        return out
    }

    /// Runs a `T >= 1` prefill or decode pass on Metal GPU, advancing sequence state by `T`.
    ///
    /// `tokensFollowing` counts the tokens of the same prompt that the caller feeds in later
    /// calls, before it decodes or reads logits. When it is above 0 the pass returns no logits,
    /// and a multi-token pass leaves out the trailing layers whose window those tokens
    /// overwrite before anything reads it (``DeepSeekV41Config/cedActiveBlockCount(remainingAfterPass:)``).
    /// A traced pass runs every layer and returns its logits.
    public func forward(
        tokens: [Int],
        allTokenLogits: Bool = true,
        captureTrace: Bool = false,
        copyLogitsToHost: Bool = true,
        tokensFollowing: Int = 0
    ) throws -> ForwardOutput {
        guard !isShutDown,
            workspace != nil,
            _quantKernels != nil,
            _pipelines != nil,
            let outputNormWeight,
            let plainRoPEFreqsBuf,
            let compRoPEFreqsBuf
        else {
            throw DeepSeekV41GGMLPassError.shutDown
        }
        guard !tokens.isEmpty else {
            throw DeepSeekV41Error.configuration("DeepSeekV41GGMLPass.forward requires at least one token")
        }

        let c = config
        let T = tokens.count
        let startPos = _position
        guard T <= c.maximumPositionCount - startPos else {
            throw DeepSeekV41Error.configuration(
                "sequence length \(startPos + T) exceeds maximumPositionCount \(c.maximumPositionCount)")
        }
        for tok in tokens {
            guard (0..<c.vocabularySize).contains(tok) else {
                throw DeepSeekV41Error.configuration(
                    "token \(tok) is outside 0..<\(c.vocabularySize)")
            }
        }

        let D = c.hiddenSize
        let hc = c.hyperConnectionMultiplicity
        let hcD = hc * D
        let V = c.vocabularySize
        let eps = c.rmsNormEpsilon
        let returnsLogits = tokensFollowing <= 0 || captureTrace
        // The single-token paths below always run every layer.
        let layerCount = T == 1 || captureTrace
            ? c.numberOfLayers
            : c.cedActiveBlockCount(remainingAfterPass: tokensFollowing)
        lastForwardLayerCount = layerCount
        defer {
            if !returnsLogits { hasValidLastLogits = false }
        }

        // Grow workspace / compressed KV caches as needed (clamped to maximumPositionCount).
        let output = try autoreleasepool { () throws -> ForwardOutput in
            lastForwardCommandBufferCount = 0
            lastForwardRouterEventSignalCount = 0
            lastForwardGuesses.removeAll(keepingCapacity: true)
            lastForwardSplitMoELayerCount = 0
            lastForwardAsyncEngramPrefetchCount = 0

            if T > activeWorkspace.tokenCapacity {
                let oldWorkspaceBuffers = activeWorkspace.allBuffers
                let nextWorkspace = try Workspace(device: device, config: c, tokenCapacity: T)
                workspace = nextWorkspace
                _v41Runtime?.residency?.replace(
                    removing: oldWorkspaceBuffers, adding: nextWorkspace.allBuffers)
            }
            try ensureCompressedCapacity(requiredTokens: startPos + T)

            // Fast paths for single-token decode without trace capture:
            // - Path A (Full Residency + Resident Dense): single CommandBuffer zero-host-wait
            //   decode (including GPU sparse-indexer top-K selection and GPU 2-stage argmax).
            // - Path B1 (Streaming SLRU + Resident Dense): cross-layer CB fusion + GPU sparse-indexer
            //   top-K + GPU Top-K routing + batched K-expert MoE + GPU 2-stage argmax (L + 1 CBs).
            // - Path B2 (Streamed Dense, e.g. 3.41 GB Rung 4): per-layer autoreleasepool
            //   keeping at most ONE layer dense stream alive at a time + GPU sparse-indexer top-K +
            //   GPU Top-K routing + batched K-expert MoE + GPU 2-stage argmax.
            if T == 1 && !captureTrace && c.numberOfLayers > 0 {
                if 1 > logitsTokenCapacity || logitsBuf == nil {
                    let oldLogits = logitsBuf
                    let nextLogits = try Self.makeBuffer(
                        device: device,
                        byteCount: V * MemoryLayout<Float>.stride,
                        label: "minirun.v41ggml.ws.logits")
                    logitsBuf = nextLogits
                    logitsTokenCapacity = 1
                    _v41Runtime?.residency?.replace(
                        removing: oldLogits.map { (b: MTLBuffer) -> [MTLBuffer] in [b] } ?? [],
                        adding: [nextLogits])
                }
                guard let outLogitsBuf = logitsBuf else { throw DeepSeekV41GGMLPassError.shutDown }

                if configuration.residentDenseStreams {
                    if expertPool.isFullResidency {
                        var fullSlabs: [(buffer: MTLBuffer, layout: ExpertBundleContainer.GGMLLayout)] = []
                        fullSlabs.reserveCapacity(c.numberOfLayers)
                        var allPreloaded = true
                        for il in 0..<c.numberOfLayers {
                            if let slab = expertPool.fullResidencySlab(layer: il) {
                                fullSlabs.append(slab)
                            } else {
                                allPreloaded = false
                                break
                            }
                        }
                        if allPreloaded {
                            return try forwardSingleTokenFullResidency(
                                token: tokens[0],
                                startPos: startPos,
                                outputNormWeight: outputNormWeight,
                                plainRoPE: plainRoPEFreqsBuf,
                                compRoPE: compRoPEFreqsBuf,
                                outLogitsBuf: outLogitsBuf,
                                fullSlabs: fullSlabs,
                                copyLogitsToHost: copyLogitsToHost)
                        }
                    } else {
                        return try forwardSingleTokenSLRUFused(
                            token: tokens[0],
                            startPos: startPos,
                            outputNormWeight: outputNormWeight,
                            plainRoPE: plainRoPEFreqsBuf,
                            compRoPE: compRoPEFreqsBuf,
                            outLogitsBuf: outLogitsBuf,
                            copyLogitsToHost: copyLogitsToHost)
                    }
                } else {
                    return try forwardSingleTokenStreamedDense(
                        token: tokens[0],
                        startPos: startPos,
                        outputNormWeight: outputNormWeight,
                        plainRoPE: plainRoPEFreqsBuf,
                        compRoPE: compRoPEFreqsBuf,
                        outLogitsBuf: outLogitsBuf,
                        copyLogitsToHost: copyLogitsToHost)
                }
            }

            let isShortFollowUp: Bool
            if T > 1 {
                let nextPrefillTokens = prefillTokensSinceLastDecode + T
                isShortFollowUp =
                    hasDecodedSinceReset && startPos > 0
                    && nextPrefillTokens <= 64 && !expertPool.isFullResidency
                lastPrefillUsedShortFollowUpProtection = isShortFollowUp
            } else {
                isShortFollowUp = false
            }

            // 1. Read Q5_K token embedding rows -> tile into H[T, hc, D] (hiddenA).
            var hiddenIsA = true
            try autoreleasepool { () throws -> Void in
                let preparedEmb = try prepareEmbedding(tokens: tokens)
                try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                    try encodeEmbeddingToHC(
                        encoder: encoder, prepared: preparedEmb, tokens: T,
                        dstHidden: activeWorkspace.hiddenA)
                }
            }

            let prevHistory = engramPrevTokens

            var activeKVSourceLayer: Int? = nil
            var activeCompIndices: (idxs: MTLBuffer, offs: MTLBuffer, counts: MTLBuffer)? = nil
            var candidateBlocks: [[Bool]]? = nil
            var candidateNComp: Int = 0

            var layerOutputs: [[Float]] = []
            var routedExpertsMap: [Int: [[Int]]] = [:]
            var routedWeightsMap: [Int: [[Float]]] = [:]
            var selectedCompMap: [Int: [[Int]]] = [:]
            if captureTrace {
                layerOutputs.reserveCapacity(c.numberOfLayers)
            }

            // 2. Execute trunk layers blk.0 ..< blk.(layerCount-1).
            var nextPrefillDensePrefetch: PrefetchHandle<LayerWeights>? = nil
            var nextPrefillEngramPrefetch: (layer: Int, handle: PrefetchHandle<PreloadedEngram>)? = nil
            defer {
                nextPrefillDensePrefetch?.cancelAndWait()
                nextPrefillEngramPrefetch?.handle.cancelAndWait()
            }
            if configuration.enableAsyncEngramPrefetch,
                !c.engramLayerIDs.contains(0),
                let firstDeferredEngram = c.engramLayerIDs.filter({ $0 > 0 && $0 < layerCount }).min()
            {
                nextPrefillEngramPrefetch = (
                    layer: firstDeferredEngram,
                    handle: startEngramPrefetch(
                        layer: firstDeferredEngram, tokens: tokens,
                        startPos: startPos, prevTokens: prevHistory))
            }
            let usePingPongPrefillDense =
                !configuration.residentDenseStreams && streamedDenseSlots.count >= 2 && layerCount > 1

            for il in 0..<layerCount {
                try autoreleasepool { () throws -> Void in
                    // Resident mode reuses preloaded stream; streamed-dense mode reuses pre-allocated
                    // ping-pong buffer(s) and prefetches layer `il + 1` in the background while
                    // layer `il` executes on GPU + expert pool.
                    let layer: LayerWeights
                    if configuration.residentDenseStreams {
                        layer = residentLayers[il]
                    } else if usePingPongPrefillDense {
                        if let pf = nextPrefillDensePrefetch {
                            nextPrefillDensePrefetch = nil
                            layer = try pf.wait()
                        } else {
                            layer = try loadStreamedDenseLayerSync(layerIndex: il, slotIndex: il % 2)
                        }
                        if il + 1 < layerCount {
                            nextPrefillDensePrefetch = startDensePrefetch(
                                layerIndex: il + 1,
                                slotIndex: (il + 1) % 2,
                                waitForCB: nil)
                        }
                    } else {
                        layer = try loadStreamedDenseLayerSync(layerIndex: il, slotIndex: 0)
                    }

                    // 2a. Split MNRNENG1 v3 IQ4_NL Engram injection (when present on this layer).
                    if let engramW = layer.engram {
                        let curHidden = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
                        try autoreleasepool { () throws -> Void in
                            let preloaded: PreloadedEngram
                            if let pf = nextPrefillEngramPrefetch, pf.layer == il {
                                nextPrefillEngramPrefetch = nil
                                preloaded = try pf.handle.wait()
                                lastForwardAsyncEngramPrefetchCount += 1
                            } else {
                                preloaded = try preloadEngram(
                                    layer: il, tokens: tokens, startPos: startPos, prevTokens: prevHistory)
                            }
                            try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodeEngram(
                                    encoder: encoder, hidden: curHidden, preloaded: preloaded,
                                    tokens: tokens.count, weights: engramW)
                            }
                        }
                        // At most one multi-token Engram buffer live at a time (bounded by `transientStepBytes`):
                        // launch the next Engram layer's async prefetch only after this layer's buffer is freed.
                        if configuration.enableAsyncEngramPrefetch,
                            nextPrefillEngramPrefetch == nil,
                            let nextEng = c.engramLayerIDs.filter({ $0 > il && $0 < layerCount }).min()
                        {
                            nextPrefillEngramPrefetch = (
                                layer: nextEng,
                                handle: startEngramPrefetch(
                                    layer: nextEng, tokens: tokens,
                                    startPos: startPos, prevTokens: prevHistory))
                        }
                    }

                    // 2b. Single-pass mHC attention sublayer + CSA2/MLA + FFN prep
                    //     (router + shared expert + GPU Top-K when T == 1 so traced decode
                    //     matches zero-sync/SLRU batched decode bit-for-bit).
                    let selected = try runAttentionAndMoEPrep(
                        layer: layer,
                        tokens: T,
                        startPos: startPos,
                        plainRoPE: plainRoPEFreqsBuf,
                        compRoPE: compRoPEFreqsBuf,
                        hiddenIsA: &hiddenIsA,
                        activeKVSourceLayer: &activeKVSourceLayer,
                        activeCompIndices: &activeCompIndices,
                        candidateBlocks: &candidateBlocks,
                        candidateNComp: &candidateNComp,
                        encodeSingleTokenRouteTopK: (T == 1))
                    if captureTrace, let selected {
                        selectedCompMap[il] = selected
                    }

                    // 2c. Router selection (`sqrtsoftplus` + `exp_probs_b.bias`, `noaux_tc`) +
                    //     EXPB v3 routed experts + FFN hc_post.
                    var tokenIDs = [[Int]]()
                    var tokenWeights = [[Float]]()
                    if T == 1 {
                        let ids = readUInt32Buffer(activeWorkspace.routedSlots, count: c.expertsPerToken)
                            .map { Int($0) }
                        let weights = readFloatBuffer(activeWorkspace.routedWeights, count: c.expertsPerToken)
                        tokenIDs = [ids]
                        tokenWeights = [weights]
                    } else {
                        let routerFlat = readFloatBuffer(activeWorkspace.routerLogits, count: T * c.routedExpertCount)
                        tokenIDs.reserveCapacity(T)
                        tokenWeights.reserveCapacity(T)
                        for t in 0..<T {
                            let start = t * c.routedExpertCount
                            let (ids, weights) = Self.routeToken(
                                logits: routerFlat,
                                start: start,
                                bias: layer.moe.routerBias,
                                topK: c.expertsPerToken,
                                normalizeTopK: c.normalizedTopK,
                                routingScale: c.routingScale)
                            tokenIDs.append(ids)
                            tokenWeights.append(weights)
                        }
                    }
                    if captureTrace {
                        routedExpertsMap[il] = tokenIDs
                        routedWeightsMap[il] = tokenWeights
                    }

                    try runRoutedExpertsAndFFNPost(
                        layer: il,
                        tokens: T,
                        isShortFollowUp: isShortFollowUp,
                        tokenIDs: tokenIDs,
                        tokenWeights: tokenWeights,
                        hiddenIsA: &hiddenIsA)

                    if captureTrace {
                        let outHidden = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
                        layerOutputs.append(readFloatBuffer(outHidden, count: T * hcD))
                    }
                }
            }

            // Release cross-layer compressed index buffers before final head projection.
            activeCompIndices = nil

            // A chunk with tokens still to follow is done: nobody reads its logits.
            guard returnsLogits else {
                advanceSequenceState(tokens: tokens)
                return .withoutLogits
            }

            // 3. Final collapse with last FFN's pre-mix (no hc_head_*) + output_norm.
            let finalStreamBuf = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
            try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                encodeHCPre(
                    encoder: encoder,
                    hidden: finalStreamBuf,
                    preMix: activeWorkspace.prePrev,
                    output: activeWorkspace.cur,
                    tokens: T,
                    useCopy0: false)
                barrier(encoder)
                encodeRMSNorm(
                    encoder: encoder,
                    input: activeWorkspace.cur,
                    weight: outputNormWeight,
                    output: activeWorkspace.normed,
                    numRows: T,
                    cols: D,
                    eps: eps)
            }
            let finalHiddenSnap: [Float] = captureTrace
                ? readFloatBuffer(activeWorkspace.normed, count: T * D) : []

            // 4. Q5_K output head projection (resident or streamed row windows).
            let headTokenCount = allTokenLogits ? T : 1
            let headInputByteOffset = allTokenLogits ? 0 : (T - 1) * D * MemoryLayout<Float>.stride
            let shouldCopyLogits = copyLogitsToHost || captureTrace || (headTokenCount > 1)
            let useGPUArgmax = !shouldCopyLogits

            if headTokenCount > logitsTokenCapacity || logitsBuf == nil {
                let oldLogits = logitsBuf
                let nextLogits = try Self.makeBuffer(
                    device: device,
                    byteCount: headTokenCount * V * MemoryLayout<Float>.stride,
                    label: "minirun.v41ggml.ws.logits")
                logitsBuf = nextLogits
                logitsTokenCapacity = headTokenCount
                _v41Runtime?.residency?.replace(
                    removing: oldLogits.map { (b: MTLBuffer) -> [MTLBuffer] in [b] } ?? [],
                    adding: [nextLogits])
            }
            guard let outLogitsBuf = logitsBuf else { throw DeepSeekV41GGMLPassError.shutDown }

            let logits: [Float]
            let lastLogits: [Float]
            let argmax: Int

            switch configuration.headMode {
            case .resident:
                let head = residentHead!
                try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                    try encodeHeadSlice(
                        encoder: encoder,
                        headWindow: head,
                        inputByteOffset: headInputByteOffset,
                        output: outLogitsBuf,
                        outputByteOffset: 0,
                        batchSize: headTokenCount)
                    if useGPUArgmax {
                        encodeArgmax(
                            encoder: encoder,
                            logits: outLogitsBuf,
                            count: V,
                            inputElemOffset: 0)
                    }
                }
                lastLogitsElemOffset = (headTokenCount - 1) * V
                hasValidLastLogits = true
                if shouldCopyLogits {
                    logits = readFloatBuffer(outLogitsBuf, count: headTokenCount * V)
                    if allTokenLogits && T > 1 {
                        let lastBase = (T - 1) * V
                        lastLogits = Array(logits[lastBase..<(lastBase + V)])
                    } else {
                        lastLogits = logits
                    }
                    argmax = Self.argmax(lastLogits)
                } else {
                    logits = []
                    lastLogits = []
                    argmax = readArgmaxResult().index
                }

            case .streamed(let windowRows):
                logits = try runStreamedHead(
                    windowRows: windowRows,
                    headTokenCount: headTokenCount,
                    headInputByteOffset: headInputByteOffset,
                    outLogitsBuf: outLogitsBuf,
                    runGPUArgmax: useGPUArgmax,
                    copyLogitsToHost: shouldCopyLogits)
                lastLogitsElemOffset = 0
                hasValidLastLogits = true
                if shouldCopyLogits {
                    if allTokenLogits && T > 1 {
                        let lastBase = (T - 1) * V
                        lastLogits = Array(logits[lastBase..<(lastBase + V)])
                        lastLogits.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
                            guard let src = raw.baseAddress, raw.count > 0 else { return }
                            memcpy(outLogitsBuf.contents(), src, raw.count)
                        }
                    } else {
                        lastLogits = logits
                    }
                    argmax = Self.argmax(lastLogits)
                } else {
                    lastLogits = []
                    argmax = readArgmaxResult().index
                }
            }

            // Advance sequence state only after complete execution.
            advanceSequenceState(tokens: tokens)

            let trace: Trace? = captureTrace
                ? Trace(
                    layerOutputs: layerOutputs,
                    routedExperts: routedExpertsMap,
                    routedWeights: routedWeightsMap,
                    selectedCompressedIndices: selectedCompMap,
                    finalHidden: finalHiddenSnap)
                : nil

            return ForwardOutput(
                logits: logits,
                lastTokenLogits: lastLogits,
                lastTokenArgmax: argmax,
                trace: trace)
        }
        return returnsLogits ? output : .withoutLogits
    }

    private func advanceSequenceState(tokens: [Int]) {
        let c = config
        let startPos = _position
        _position += tokens.count
        if tokens.count > 1 {
            prefillTokensSinceLastDecode += tokens.count
        } else if startPos > 0 {
            hasDecodedSinceReset = true
            prefillTokensSinceLastDecode = 0
        }
        if c.engramMaximumNGramSize > 1 {
            let keep = c.engramMaximumNGramSize - 1
            engramPrevTokens.append(contentsOf: tokens)
            if engramPrevTokens.count > keep {
                engramPrevTokens = Array(engramPrevTokens.suffix(keep))
            }
        }
    }

    // MARK: - Single-Token Fast Paths (Full Residency Zero-Sync, SLRU Fused, Streamed Dense)

    /// Path A — Full Residency (`expertPool.isFullResidency && configuration.residentDenseStreams`):
    /// packs ALL layers (including GPU sparse-indexer top-K selection), final collapse,
    /// `output_norm`, and resident head (+ GPU 2-stage argmax) into ONE `MTLCommandBuffer`
    /// with 0 CPU syncs and 0 transient indexer `MTLBuffer` allocations.
    private func forwardSingleTokenFullResidency(
        token: Int,
        startPos: Int,
        outputNormWeight: DeepSeekV41GGMLTensorBuffer,
        plainRoPE: MTLBuffer,
        compRoPE: MTLBuffer,
        outLogitsBuf: MTLBuffer,
        fullSlabs: [(buffer: MTLBuffer, layout: ExpertBundleContainer.GGMLLayout)],
        copyLogitsToHost: Bool
    ) throws -> ForwardOutput {
        let c = config
        let D = c.hiddenSize
        let V = c.vocabularySize
        let eps = c.rmsNormEpsilon
        let prevHistory = engramPrevTokens
        let useGPUArgmax = !copyLogitsToHost

        // Pre-read embedding row and split Engram pages BEFORE opening the command buffer
        // (Engram hashes depend solely on tokens + engramPrevTokens, not on prior layer outputs).
        var preparedEmb: PreparedEmbedding? = try prepareEmbedding(tokens: [token])
        var preloadedEngrams: [Int: PreloadedEngram] = [:]
        for il in 0..<c.numberOfLayers where residentLayers[il].engram != nil {
            preloadedEngrams[il] = try preloadEngram(
                layer: il, tokens: [token], startPos: startPos, prevTokens: prevHistory)
        }

        var currentCmd: MTLCommandBuffer?
        var currentEncoder: MTLComputeCommandEncoder?
        var pendingKVFlips: [KVSourceState] = []
        pendingKVFlips.reserveCapacity(c.keyValueSourceLayers.count)

        defer {
            currentEncoder?.endEncoding()
        }

        func activeEncoder() throws -> MTLComputeCommandEncoder {
            if let existing = currentEncoder {
                return existing
            }
            guard let cmd = activeRuntime.queue.makeCommandBuffer() else {
                throw DeepSeekV41GGMLPassError.commandBufferFailed("could not create MTLCommandBuffer")
            }
            let enc = try makeComputeEncoder(on: cmd)
            currentCmd = cmd
            currentEncoder = enc
            return enc
        }

        func commitAndWait() throws {
            guard let cmd = currentCmd, let enc = currentEncoder else { return }
            enc.endEncoding()
            currentEncoder = nil
            currentCmd = nil
            lastForwardCommandBufferCount += 1
            cmd.commit()
            cmd.waitUntilCompleted()
            if let err = cmd.error {
                throw DeepSeekV41GGMLPassError.commandBufferFailed(err.localizedDescription)
            }
            for st in pendingKVFlips {
                st.flipPending()
            }
            pendingKVFlips.removeAll(keepingCapacity: true)
        }

        var hiddenIsA = true
        var activeKVSourceLayer: Int? = nil
        var activeCompIndices: (idxs: MTLBuffer, offs: MTLBuffer, counts: MTLBuffer)? = nil
        var gpuCandidateNComp: Int = 0

        // 1. Token embedding -> HC stream (hiddenA).
        let enc = try activeEncoder()
        if let emb = preparedEmb {
            try encodeEmbeddingToHC(
                encoder: enc, prepared: emb, tokens: 1, dstHidden: activeWorkspace.hiddenA)
        }

        // 2. All trunk layers packed into ONE single command buffer (0 indexer CPU syncs!).
        for il in 0..<c.numberOfLayers {
            let layer = residentLayers[il]
            let slab = fullSlabs[il]
            let ratio = try c.compressionRatio(block: il)
            let isKVSource = c.keyValueSourceLayers.contains(il)
            let isIndexSource = c.indexSourceLayers.contains(il)
            let nComp = ratio > 0 ? ((startPos + 1) / ratio) : 0
            let needsIndexerRun = (ratio > 0 && isIndexSource && nComp > 0)

            if let engramW = layer.engram, let pre = preloadedEngrams[il] {
                let curHidden = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
                try encodeEngram(
                    encoder: enc, hidden: curHidden, preloaded: pre, tokens: 1, weights: engramW)
            }

            if !needsIndexerRun {
                let kvFlip = try encodeLayerNonIndexerFrontAndMoEPrep(
                    encoder: enc,
                    layer: layer,
                    tokens: 1,
                    startPos: startPos,
                    ratio: ratio,
                    isKVSource: isKVSource,
                    nComp: nComp,
                    plainRoPE: plainRoPE,
                    compRoPE: compRoPE,
                    hiddenIsA: hiddenIsA,
                    activeKVSourceLayer: activeKVSourceLayer,
                    activeCompIndices: activeCompIndices)
                if let kvFlip { pendingKVFlips.append(kvFlip) }
                if ratio > 0 && isKVSource { activeKVSourceLayer = il }
                encodeRouteTopK(encoder: enc, moe: layer.moe, logitsByteOffset: 0)
                hiddenIsA.toggle()
            } else {
                guard let idxState = indexerState else {
                    throw DeepSeekV41Error.configuration("missing GPUIndexerState for index source layer \(il)")
                }
                let (kvFlip, kvState) = try encodeLayerIndexerPhase1(
                    encoder: enc,
                    layer: layer,
                    scoresBuf: idxState.scoresBuf,
                    tokens: 1,
                    startPos: startPos,
                    ratio: ratio,
                    isKVSource: isKVSource,
                    nComp: nComp,
                    plainRoPE: plainRoPE,
                    compRoPE: compRoPE,
                    hiddenIsA: hiddenIsA,
                    activeKVSourceLayer: activeKVSourceLayer)
                if let kvFlip { pendingKVFlips.append(kvFlip) }
                if isKVSource { activeKVSourceLayer = il }

                try encodeGPUIndexerSelect(
                    encoder: enc,
                    layer: il,
                    state: idxState,
                    startPos: startPos,
                    ratio: ratio,
                    nComp: nComp,
                    candidateNComp: &gpuCandidateNComp)
                let compSelection = idxState.selection
                activeCompIndices = compSelection

                try encodeLayerIndexerPhase2AndMoEPrep(
                    encoder: enc,
                    layer: layer,
                    kvState: kvState,
                    compSelection: compSelection,
                    tokens: 1,
                    startPos: startPos,
                    ratio: ratio,
                    plainRoPE: plainRoPE,
                    compRoPE: compRoPE,
                    hiddenIsA: hiddenIsA)
                encodeRouteTopK(encoder: enc, moe: layer.moe, logitsByteOffset: 0)
                hiddenIsA.toggle()
            }

            let hiddenInFFN = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
            let hiddenOutFFN = hiddenIsA ? activeWorkspace.hiddenB : activeWorkspace.hiddenA
            try encodeBatchedRoutedExperts(
                encoder: enc, slabBuffer: slab.buffer, layout: slab.layout,
                inputByteOffset: 0, dstElemOffset: 0)
            encodeHCPost(
                encoder: enc, branch: activeWorkspace.branchOut,
                residual: hiddenInFFN, hiddenOut: hiddenOutFFN, tokens: 1)
            hiddenIsA.toggle()
        }

        // 3. Final collapse + output_norm + resident head (+ GPU 2-stage argmax) in the SAME CB.
        let finalStreamBuf = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
        barrier(enc)
        encodeHCPre(
            encoder: enc,
            hidden: finalStreamBuf,
            preMix: activeWorkspace.prePrev,
            output: activeWorkspace.cur,
            tokens: 1,
            useCopy0: false)
        barrier(enc)
        encodeRMSNorm(
            encoder: enc,
            input: activeWorkspace.cur,
            weight: outputNormWeight,
            output: activeWorkspace.normed,
            numRows: 1,
            cols: D,
            eps: eps)

        let logits: [Float]
        let argmax: Int
        switch configuration.headMode {
        case .resident:
            let head = residentHead!
            try encodeHeadSlice(
                encoder: enc,
                headWindow: head,
                inputByteOffset: 0,
                output: outLogitsBuf,
                outputByteOffset: 0,
                batchSize: 1)
            if useGPUArgmax {
                encodeArgmax(
                    encoder: enc,
                    logits: outLogitsBuf,
                    count: V,
                    inputElemOffset: 0)
            }
            try commitAndWait()
            preloadedEngrams.removeAll(keepingCapacity: false)
            preparedEmb = nil
            activeCompIndices = nil
            lastLogitsElemOffset = 0
            hasValidLastLogits = true
            if copyLogitsToHost {
                logits = readFloatBuffer(outLogitsBuf, count: V)
                argmax = Self.argmax(logits)
            } else {
                logits = []
                argmax = readArgmaxResult().index
            }

        case .streamed(let windowRows):
            try commitAndWait()
            preloadedEngrams.removeAll(keepingCapacity: false)
            preparedEmb = nil
            activeCompIndices = nil
            logits = try runStreamedHead(
                windowRows: windowRows,
                headTokenCount: 1,
                headInputByteOffset: 0,
                outLogitsBuf: outLogitsBuf,
                runGPUArgmax: useGPUArgmax,
                copyLogitsToHost: copyLogitsToHost)
            lastLogitsElemOffset = 0
            hasValidLastLogits = true
            argmax = copyLogitsToHost ? Self.argmax(logits) : readArgmaxResult().index
        }

        expertPool.recordFullResidencyHits(count: c.numberOfLayers * c.expertsPerToken)
        advanceSequenceState(tokens: [token])

        return ForwardOutput(
            logits: logits,
            lastTokenLogits: logits,
            lastTokenArgmax: argmax,
            trace: nil)
    }

    /// Path B1 — Streaming SLRU + Resident Dense (`!expertPool.isFullResidency && residentDenseStreams`):
    /// fuses layer `il` batched routed experts + FFN `hc_post` + layer `il + 1` Engram + attention
    /// (including native GPU sparse-indexer top-K selection with 0 CPU syncs!) + FFN prep +
    /// GPU `v41_ggml_route_topk` into ONE command buffer (`L + 1` CBs total).
    /// When `configuration.enableSLRUOverlap == true` (default unless `MINIRUN_GGML_OVERLAP=0`),
    /// uses mid-CB `MTLSharedEvent` router signaling (overlapping SSD reads with `sharedExpert`)
    /// and Hit-first + `acquireNextReady` streaming-miss dispatch with 0 bit diffs and 0 B extra workspace.
    private func forwardSingleTokenSLRUFused(
        token: Int,
        startPos: Int,
        outputNormWeight: DeepSeekV41GGMLTensorBuffer,
        plainRoPE: MTLBuffer,
        compRoPE: MTLBuffer,
        outLogitsBuf: MTLBuffer,
        copyLogitsToHost: Bool
    ) throws -> ForwardOutput {
        let c = config
        let D = c.hiddenSize
        let V = c.vocabularySize
        let K = c.expertsPerToken
        let eps = c.rmsNormEpsilon
        let prevHistory = engramPrevTokens
        let useGPUArgmax = !copyLogitsToHost

        // Step-start async Engram prefetch for all later Engram layers (e.g. layer 1 and layer 14)
        // while earlier layers execute; priced within `singleTokenAllLayers` in `transientStepBytes`.
        var engramPrefetches = startStepEngramPrefetches(
            tokens: [token], startPos: startPos, prevTokens: prevHistory, layerCount: c.numberOfLayers)
        defer {
            for pf in engramPrefetches.values { pf.cancelAndWait() }
            engramPrefetches.removeAll(keepingCapacity: false)
        }

        var hiddenIsA = true
        var activeKVSourceLayer: Int? = nil
        var activeCompIndices: (idxs: MTLBuffer, offs: MTLBuffer, counts: MTLBuffer)? = nil
        var gpuCandidateNComp: Int = 0

        struct PendingFront {
            let kvFlip: KVSourceState?
            let kvSourceLayer: Int?
            let setActiveCompIndices: Bool
        }

        /// Engram and the attention's input. ``encodeLayerFront`` follows.
        func encodeLayerInput(
            layerIndex il: Int,
            encoder: MTLComputeCommandEncoder,
            preloadedEngram: PreloadedEngram?,
            inputHiddenIsA: Bool
        ) throws {
            let layer = residentLayers[il]
            if let engramW = layer.engram, let pre = preloadedEngram {
                let curHidden = inputHiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
                try encodeEngram(
                    encoder: encoder, hidden: curHidden, preloaded: pre, tokens: 1, weights: engramW)
            }
            try encodeAttentionInput(
                encoder: encoder, layer: layer, tokens: 1, hiddenIsA: inputHiddenIsA)
        }

        func encodeLayerFront(
            layerIndex il: Int,
            encoder: MTLComputeCommandEncoder,
            inputHiddenIsA: Bool,
            includeSharedExpert: Bool = true
        ) throws -> PendingFront {
            let layer = residentLayers[il]
            let ratio = try c.compressionRatio(block: il)
            let isKVSource = c.keyValueSourceLayers.contains(il)
            let isIndexSource = c.indexSourceLayers.contains(il)
            let nComp = ratio > 0 ? ((startPos + 1) / ratio) : 0
            let needsIndexerRun = (ratio > 0 && isIndexSource && nComp > 0)

            if !needsIndexerRun {
                let kvFlip = try encodeLayerNonIndexerFrontAndMoEPrep(
                    encoder: encoder,
                    layer: layer,
                    tokens: 1,
                    startPos: startPos,
                    ratio: ratio,
                    isKVSource: isKVSource,
                    nComp: nComp,
                    plainRoPE: plainRoPE,
                    compRoPE: compRoPE,
                    hiddenIsA: inputHiddenIsA,
                    inputEncoded: true,
                    activeKVSourceLayer: activeKVSourceLayer,
                    activeCompIndices: activeCompIndices,
                    includeSharedExpert: includeSharedExpert)
                encodeRouteTopK(encoder: encoder, moe: layer.moe, logitsByteOffset: 0)
                return PendingFront(
                    kvFlip: kvFlip,
                    kvSourceLayer: (ratio > 0 && isKVSource) ? il : nil,
                    setActiveCompIndices: false)
            } else {
                guard let idxState = indexerState else {
                    throw DeepSeekV41Error.configuration("missing GPUIndexerState for index source layer \(il)")
                }
                let (kvFlip, kvState) = try encodeLayerIndexerPhase1(
                    encoder: encoder,
                    layer: layer,
                    scoresBuf: idxState.scoresBuf,
                    tokens: 1,
                    startPos: startPos,
                    ratio: ratio,
                    isKVSource: isKVSource,
                    nComp: nComp,
                    plainRoPE: plainRoPE,
                    compRoPE: compRoPE,
                    hiddenIsA: inputHiddenIsA,
                    inputEncoded: true,
                    activeKVSourceLayer: activeKVSourceLayer)
                try encodeGPUIndexerSelect(
                    encoder: encoder,
                    layer: il,
                    state: idxState,
                    startPos: startPos,
                    ratio: ratio,
                    nComp: nComp,
                    candidateNComp: &gpuCandidateNComp)
                try encodeLayerIndexerPhase2AndMoEPrep(
                    encoder: encoder,
                    layer: layer,
                    kvState: kvState,
                    compSelection: idxState.selection,
                    tokens: 1,
                    startPos: startPos,
                    ratio: ratio,
                    plainRoPE: plainRoPE,
                    compRoPE: compRoPE,
                    hiddenIsA: inputHiddenIsA,
                    includeSharedExpert: includeSharedExpert)
                encodeRouteTopK(encoder: encoder, moe: layer.moe, logitsByteOffset: 0)
                return PendingFront(
                    kvFlip: kvFlip,
                    kvSourceLayer: isKVSource ? il : nil,
                    setActiveCompIndices: true)
            }
        }

        func completeFront(_ pending: PendingFront) {
            pending.kvFlip?.flipPending()
            if let kvSrc = pending.kvSourceLayer {
                activeKVSourceLayer = kvSrc
            }
            if pending.setActiveCompIndices, let idxState = indexerState {
                activeCompIndices = idxState.selection
            }
            hiddenIsA.toggle()
        }

        if configuration.enableSLRUOverlap,
            let event = routerEvent,
            let listener = routerEventListener
        {
            struct InFlightCB {
                let cmd: MTLCommandBuffer
                let leases: [GGMLExpertSlabPool.Lease]
            }
            var inFlightCBs: [InFlightCB] = []
            inFlightCBs.reserveCapacity(8)
            var lastCommittedCB: MTLCommandBuffer? = nil

            defer {
                lastCommittedCB?.waitUntilCompleted()
                for item in inFlightCBs {
                    item.cmd.waitUntilCompleted()
                    for lease in item.leases {
                        lease.complete()
                    }
                }
                inFlightCBs.removeAll(keepingCapacity: false)
            }

            func drainCompletedPrefix(keepingTailCount: Int) throws {
                let drainCount = inFlightCBs.count - keepingTailCount
                guard drainCount > 0 else { return }
                var firstError: Error? = nil
                for i in 0..<drainCount {
                    let item = inFlightCBs[i]
                    item.cmd.waitUntilCompleted()
                    for lease in item.leases {
                        lease.complete()
                    }
                    if firstError == nil, let err = item.cmd.error {
                        firstError = DeepSeekV41GGMLPassError.commandBufferFailed(err.localizedDescription)
                    }
                }
                inFlightCBs.removeFirst(drainCount)
                if let err = firstError {
                    throw err
                }
            }

            // CB 0: Encoder 1 (embed -> layer 0 front -> routeTopK) -> signal -> Encoder 2 (layer 0 sharedExpert).
            var currentExpertIDs: [Int] = []
            try autoreleasepool { () throws -> Void in
                let preparedEmb = try prepareEmbedding(tokens: [token])
                let eng0: PreloadedEngram? = residentLayers[0].engram != nil
                    ? try preloadEngram(layer: 0, tokens: [token], startPos: startPos, prevTokens: prevHistory)
                    : nil
                var pending = PendingFront(kvFlip: nil, kvSourceLayer: nil, setActiveCompIndices: false)
                try commitWithMidCBRouterSignal(
                    routerEvent: event,
                    listener: listener,
                    layer: residentLayers[0],
                    hiddenIsA: hiddenIsA,
                    onCommit: { (cmd: MTLCommandBuffer) -> Void in
                        lastCommittedCB = cmd
                        inFlightCBs.append(InFlightCB(cmd: cmd, leases: []))
                    },
                    encodeInput: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        try encodeEmbeddingToHC(
                            encoder: encoder, prepared: preparedEmb, tokens: 1,
                            dstHidden: activeWorkspace.hiddenA)
                        try encodeLayerInput(
                            layerIndex: 0, encoder: encoder, preloadedEngram: eng0,
                            inputHiddenIsA: hiddenIsA)
                    },
                    encodeBeforeSignal: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        pending = try encodeLayerFront(
                            layerIndex: 0, encoder: encoder,
                            inputHiddenIsA: hiddenIsA, includeSharedExpert: false)
                    },
                    encodeAfterSignal: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        try encodeSharedExpert(encoder: encoder, moe: residentLayers[0].moe, tokens: 1)
                    })
                completeFront(pending)
                currentExpertIDs = readUInt32Buffer(activeWorkspace.routedSlots, count: K).map { Int($0) }
            }

            // Fused cross-layer loop with Hit-first + acquireNextReady streaming-miss overlap
            // and mid-CB router signaling into layer `il + 1`.
            for il in 0..<(c.numberOfLayers - 1) {
                try autoreleasepool { () throws -> Void in
                    let nextLayer = il + 1
                    let (hitLease, pendingExperts) = try expertPool.acquireImmediateHits(
                        layer: il,
                        experts: currentExpertIDs,
                        keepExperts: currentExpertIDs,
                        scheduleDemandMisses: true)
                    var hitTransferred = false
                    defer {
                        if !hitTransferred { hitLease?.complete() }
                    }

                    let hiddenInFFN = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
                    let hiddenAfterFFN = hiddenIsA ? activeWorkspace.hiddenB : activeWorkspace.hiddenA
                    let nextHiddenIsA = !hiddenIsA

                    if pendingExperts.isEmpty {
                        // 100%-hit fast path: 1 CB zero-split!
                        guard let hitLease else {
                            throw DeepSeekV41GGMLPassError.configuration(
                                "acquireImmediateHits returned nil lease with empty pending for layer \(il)")
                        }
                        try writeCanonicalRoutedSlots(expertIDs: currentExpertIDs, lease: hitLease)
                        let engNext: PreloadedEngram? = residentLayers[nextLayer].engram != nil
                            ? try consumeOrPreloadEngram(
                                layer: nextLayer, prefetches: &engramPrefetches,
                                tokens: [token], startPos: startPos, prevTokens: prevHistory)
                            : nil
                        var pendingFront = PendingFront(
                            kvFlip: nil, kvSourceLayer: nil, setActiveCompIndices: false)
                        try commitWithMidCBRouterSignal(
                            routerEvent: event,
                            listener: listener,
                            layer: residentLayers[nextLayer],
                            hiddenIsA: nextHiddenIsA,
                            onCommit: { (cmd: MTLCommandBuffer) -> Void in
                                hitLease.completeOnCommandBuffer(cmd)
                                hitTransferred = true
                                lastCommittedCB = cmd
                                inFlightCBs.append(InFlightCB(cmd: cmd, leases: [hitLease]))
                            },
                            encodeInput: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodeBatchedRoutedExperts(
                                    encoder: encoder, slabBuffer: hitLease.buffer, layout: hitLease.layout,
                                    inputByteOffset: 0, dstElemOffset: 0)
                                encodeHCPost(
                                    encoder: encoder, branch: activeWorkspace.branchOut,
                                    residual: hiddenInFFN, hiddenOut: hiddenAfterFFN, tokens: 1)
                                try encodeLayerInput(
                                    layerIndex: nextLayer, encoder: encoder, preloadedEngram: engNext,
                                    inputHiddenIsA: nextHiddenIsA)
                            },
                            encodeBeforeSignal: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                pendingFront = try encodeLayerFront(
                                    layerIndex: nextLayer, encoder: encoder,
                                    inputHiddenIsA: nextHiddenIsA, includeSharedExpert: false)
                            },
                            encodeAfterSignal: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodeSharedExpert(
                                    encoder: encoder, moe: residentLayers[nextLayer].moe, tokens: 1)
                            })
                        try drainCompletedPrefix(keepingTailCount: 1)
                        hiddenIsA = nextHiddenIsA
                        completeFront(pendingFront)
                        currentExpertIDs = readUInt32Buffer(activeWorkspace.routedSlots, count: K)
                            .map { Int($0) }
                    } else {
                        // Partial-hit / all-miss streaming overlap path.
                        var hasDispatchedPartial = false
                        if let hitLease {
                            try commitNonBlockingPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                                hitLease.completeOnCommandBuffer(cmd)
                                hitTransferred = true
                                lastCommittedCB = cmd
                                inFlightCBs.append(InFlightCB(cmd: cmd, leases: [hitLease]))
                            }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodePartialRoutedExperts(
                                    encoder: encoder, lease: hitLease, expertIDs: currentExpertIDs)
                            }
                            hasDispatchedPartial = true
                        }

                        // Consume step-start async Engram prefetch (or load while sharedExpert + hit experts + SSD reads run).
                        let engNext: PreloadedEngram? = residentLayers[nextLayer].engram != nil
                            ? try consumeOrPreloadEngram(
                                layer: nextLayer, prefetches: &engramPrefetches,
                                tokens: [token], startPos: startPos, prevTokens: prevHistory)
                            : nil

                        var remaining = pendingExperts
                        while !remaining.isEmpty {
                            let (batchLease, nextRemaining) = try expertPool.acquireNextReady(
                                layer: il,
                                experts: remaining,
                                keepExperts: currentExpertIDs)
                            var batchTransferred = false
                            defer {
                                if !batchTransferred { batchLease.complete() }
                            }
                            if !nextRemaining.isEmpty {
                                try commitNonBlockingPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                                    batchLease.completeOnCommandBuffer(cmd)
                                    batchTransferred = true
                                    lastCommittedCB = cmd
                                    inFlightCBs.append(InFlightCB(cmd: cmd, leases: [batchLease]))
                                }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                    try encodePartialRoutedExperts(
                                        encoder: encoder, lease: batchLease, expertIDs: currentExpertIDs)
                                }
                                hasDispatchedPartial = true
                                remaining = nextRemaining
                            } else {
                                // Closing batch for layer `il` fused with layer `nextLayer` front!
                                if !hasDispatchedPartial {
                                    try writeCanonicalRoutedSlots(
                                        expertIDs: currentExpertIDs, lease: batchLease)
                                }
                                var pendingFront = PendingFront(
                                    kvFlip: nil, kvSourceLayer: nil, setActiveCompIndices: false)
                                try commitWithMidCBRouterSignal(
                                    routerEvent: event,
                                    listener: listener,
                                    layer: residentLayers[nextLayer],
                                    hiddenIsA: nextHiddenIsA,
                                    onCommit: { (cmd: MTLCommandBuffer) -> Void in
                                        batchLease.completeOnCommandBuffer(cmd)
                                        batchTransferred = true
                                        lastCommittedCB = cmd
                                        inFlightCBs.append(InFlightCB(cmd: cmd, leases: [batchLease]))
                                    },
                                    encodeInput: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                        if !hasDispatchedPartial {
                                            try encodeBatchedRoutedExperts(
                                                encoder: encoder, slabBuffer: batchLease.buffer,
                                                layout: batchLease.layout,
                                                inputByteOffset: 0, dstElemOffset: 0)
                                        } else {
                                            try encodePartialRoutedExperts(
                                                encoder: encoder, lease: batchLease,
                                                expertIDs: currentExpertIDs)
                                            encodeWeightedReduceAdd(encoder: encoder, dstElemOffset: 0)
                                        }
                                        encodeHCPost(
                                            encoder: encoder, branch: activeWorkspace.branchOut,
                                            residual: hiddenInFFN, hiddenOut: hiddenAfterFFN, tokens: 1)
                                        try encodeLayerInput(
                                            layerIndex: nextLayer, encoder: encoder,
                                            preloadedEngram: engNext, inputHiddenIsA: nextHiddenIsA)
                                    },
                                    encodeBeforeSignal: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                        pendingFront = try encodeLayerFront(
                                            layerIndex: nextLayer, encoder: encoder,
                                            inputHiddenIsA: nextHiddenIsA, includeSharedExpert: false)
                                    },
                                    encodeAfterSignal: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                        try encodeSharedExpert(
                                            encoder: encoder, moe: residentLayers[nextLayer].moe, tokens: 1)
                                    })
                                try drainCompletedPrefix(keepingTailCount: 1)
                                hiddenIsA = nextHiddenIsA
                                completeFront(pendingFront)
                                currentExpertIDs = readUInt32Buffer(activeWorkspace.routedSlots, count: K)
                                    .map { Int($0) }
                                remaining = []
                            }
                        }

                        if hasDispatchedPartial {
                            lastForwardSplitMoELayerCount += 1
                        }
                    }
                }
            }

            // Release cross-layer compressed index reference before final collapse + head.
            activeCompIndices = nil

            // Closing layer: final MoE + FFN hc_post + final collapse + output_norm
            // (+ resident head + GPU 2-stage argmax in the closing CB).
            let lastLayer = c.numberOfLayers - 1
            let (logits, argmax): ([Float], Int) = try autoreleasepool { () throws -> ([Float], Int) in
                var headWindow0Prefetch = startFirstHeadWindowPrefetchIfStreamed()
                defer { headWindow0Prefetch?.cancelAndWait() }
                let (hitLease, pendingExperts) = try expertPool.acquireImmediateHits(
                    layer: lastLayer,
                    experts: currentExpertIDs,
                    keepExperts: currentExpertIDs,
                    scheduleDemandMisses: true)
                var hitTransferred = false
                defer {
                    if !hitTransferred { hitLease?.complete() }
                }

                let hiddenInFFN = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
                let hiddenAfterFFN = hiddenIsA ? activeWorkspace.hiddenB : activeWorkspace.hiddenA

                func encodeFinalClosing(encoder: MTLComputeCommandEncoder) throws {
                    encodeHCPost(
                        encoder: encoder, branch: activeWorkspace.branchOut,
                        residual: hiddenInFFN, hiddenOut: hiddenAfterFFN, tokens: 1)
                    barrier(encoder)
                    encodeHCPre(
                        encoder: encoder, hidden: hiddenAfterFFN, preMix: activeWorkspace.prePrev,
                        output: activeWorkspace.cur, tokens: 1, useCopy0: false)
                    barrier(encoder)
                    encodeRMSNorm(
                        encoder: encoder, input: activeWorkspace.cur, weight: outputNormWeight,
                        output: activeWorkspace.normed, numRows: 1, cols: D, eps: eps)
                    if case .resident = configuration.headMode, let head = residentHead {
                        try encodeHeadSlice(
                            encoder: encoder, headWindow: head, inputByteOffset: 0,
                            output: outLogitsBuf, outputByteOffset: 0, batchSize: 1)
                        if useGPUArgmax {
                            encodeArgmax(
                                encoder: encoder,
                                logits: outLogitsBuf,
                                count: V,
                                inputElemOffset: 0)
                        }
                    }
                }

                if pendingExperts.isEmpty {
                    guard let hitLease else {
                        throw DeepSeekV41GGMLPassError.configuration(
                            "acquireImmediateHits returned nil lease with empty pending for layer \(lastLayer)")
                    }
                    try writeCanonicalRoutedSlots(expertIDs: currentExpertIDs, lease: hitLease)
                    try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                        hitLease.completeOnCommandBuffer(cmd)
                        hitTransferred = true
                        lastCommittedCB = cmd
                        inFlightCBs.append(InFlightCB(cmd: cmd, leases: [hitLease]))
                    }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        try encodeBatchedRoutedExperts(
                            encoder: encoder, slabBuffer: hitLease.buffer, layout: hitLease.layout,
                            inputByteOffset: 0, dstElemOffset: 0)
                        try encodeFinalClosing(encoder: encoder)
                    }
                    try drainCompletedPrefix(keepingTailCount: 0)
                } else {
                    var hasDispatchedPartial = false
                    if let hitLease {
                        try commitNonBlockingPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                            hitLease.completeOnCommandBuffer(cmd)
                            hitTransferred = true
                            lastCommittedCB = cmd
                            inFlightCBs.append(InFlightCB(cmd: cmd, leases: [hitLease]))
                        }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodePartialRoutedExperts(
                                encoder: encoder, lease: hitLease, expertIDs: currentExpertIDs)
                        }
                        hasDispatchedPartial = true
                    }

                    var remaining = pendingExperts
                    while !remaining.isEmpty {
                        let (batchLease, nextRemaining) = try expertPool.acquireNextReady(
                            layer: lastLayer,
                            experts: remaining,
                            keepExperts: currentExpertIDs)
                        var batchTransferred = false
                        defer {
                            if !batchTransferred { batchLease.complete() }
                        }
                        if !nextRemaining.isEmpty {
                            try commitNonBlockingPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                                batchLease.completeOnCommandBuffer(cmd)
                                batchTransferred = true
                                lastCommittedCB = cmd
                                inFlightCBs.append(InFlightCB(cmd: cmd, leases: [batchLease]))
                            }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodePartialRoutedExperts(
                                    encoder: encoder, lease: batchLease, expertIDs: currentExpertIDs)
                            }
                            hasDispatchedPartial = true
                            remaining = nextRemaining
                        } else {
                            if !hasDispatchedPartial {
                                try writeCanonicalRoutedSlots(
                                    expertIDs: currentExpertIDs, lease: batchLease)
                            }
                            try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                                batchLease.completeOnCommandBuffer(cmd)
                                batchTransferred = true
                                lastCommittedCB = cmd
                                inFlightCBs.append(InFlightCB(cmd: cmd, leases: [batchLease]))
                            }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                if !hasDispatchedPartial {
                                    try encodeBatchedRoutedExperts(
                                        encoder: encoder, slabBuffer: batchLease.buffer,
                                        layout: batchLease.layout,
                                        inputByteOffset: 0, dstElemOffset: 0)
                                } else {
                                    try encodePartialRoutedExperts(
                                        encoder: encoder, lease: batchLease,
                                        expertIDs: currentExpertIDs)
                                    encodeWeightedReduceAdd(encoder: encoder, dstElemOffset: 0)
                                }
                                try encodeFinalClosing(encoder: encoder)
                            }
                            try drainCompletedPrefix(keepingTailCount: 0)
                            remaining = []
                        }
                    }

                    if hasDispatchedPartial {
                        lastForwardSplitMoELayerCount += 1
                    }
                }

                switch configuration.headMode {
                case .resident:
                    lastLogitsElemOffset = 0
                    hasValidLastLogits = true
                    if copyLogitsToHost {
                        let hostLogits = readFloatBuffer(outLogitsBuf, count: V)
                        return (hostLogits, Self.argmax(hostLogits))
                    } else {
                        return ([], readArgmaxResult().index)
                    }

                case .streamed(let windowRows):
                    let pf0 = headWindow0Prefetch
                    headWindow0Prefetch = nil
                    let hostLogits = try runStreamedHead(
                        windowRows: windowRows, headTokenCount: 1,
                        headInputByteOffset: 0, outLogitsBuf: outLogitsBuf,
                        runGPUArgmax: useGPUArgmax, copyLogitsToHost: copyLogitsToHost,
                        prefetchedFirstWindow: pf0)
                    lastLogitsElemOffset = 0
                    hasValidLastLogits = true
                    let best = copyLogitsToHost ? Self.argmax(hostLogits) : readArgmaxResult().index
                    return (hostLogits, best)
                }
            }

            advanceSequenceState(tokens: [token])

            return ForwardOutput(
                logits: logits,
                lastTokenLogits: logits,
                lastTokenArgmax: argmax,
                trace: nil)
        }

        // Synchronous Wave B-2 baseline (`MINIRUN_GGML_OVERLAP=0`):
        // CB 0: embedding -> layer 0 (Engram +) front-half -> GPU Top-K router.
        var currentExpertIDs: [Int] = []
        try autoreleasepool { () throws -> Void in
            let preparedEmb = try prepareEmbedding(tokens: [token])
            let eng0: PreloadedEngram? = residentLayers[0].engram != nil
                ? try preloadEngram(layer: 0, tokens: [token], startPos: startPos, prevTokens: prevHistory)
                : nil
            var pending = PendingFront(kvFlip: nil, kvSourceLayer: nil, setActiveCompIndices: false)
            try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                try encodeEmbeddingToHC(
                    encoder: encoder, prepared: preparedEmb, tokens: 1, dstHidden: activeWorkspace.hiddenA)
                try encodeLayerInput(
                    layerIndex: 0, encoder: encoder, preloadedEngram: eng0, inputHiddenIsA: hiddenIsA)
                pending = try encodeLayerFront(
                    layerIndex: 0, encoder: encoder, inputHiddenIsA: hiddenIsA)
            }
            completeFront(pending)
            currentExpertIDs = readUInt32Buffer(activeWorkspace.routedSlots, count: K).map { Int($0) }
        }

        // Fused cross-layer loop: layer `il` batched routed experts + FFN hc_post +
        // layer `il + 1` (Engram +) front-half (with GPU sparse indexer) + GPU Top-K router in ONE CB!
        for il in 0..<(c.numberOfLayers - 1) {
            try autoreleasepool { () throws -> Void in
                let nextLayer = il + 1
                let engNext: PreloadedEngram? = residentLayers[nextLayer].engram != nil
                    ? try consumeOrPreloadEngram(
                        layer: nextLayer, prefetches: &engramPrefetches,
                        tokens: [token], startPos: startPos, prevTokens: prevHistory)
                    : nil
                let lease = try expertPool.acquire(layer: il, experts: currentExpertIDs)
                defer { lease.complete() }
                writeUInt32Buffer(
                    activeWorkspace.routedSlots,
                    values: lease.slotIndices.map { UInt32($0) })

                let hiddenInFFN = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
                let hiddenAfterFFN = hiddenIsA ? activeWorkspace.hiddenB : activeWorkspace.hiddenA
                let nextHiddenIsA = !hiddenIsA
                var pending = PendingFront(kvFlip: nil, kvSourceLayer: nil, setActiveCompIndices: false)

                try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                    lease.completeOnCommandBuffer(cmd)
                }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                    try encodeBatchedRoutedExperts(
                        encoder: encoder, slabBuffer: lease.buffer, layout: lease.layout,
                        inputByteOffset: 0, dstElemOffset: 0)
                    encodeHCPost(
                        encoder: encoder, branch: activeWorkspace.branchOut,
                        residual: hiddenInFFN, hiddenOut: hiddenAfterFFN, tokens: 1)
                    try encodeLayerInput(
                        layerIndex: nextLayer, encoder: encoder, preloadedEngram: engNext,
                        inputHiddenIsA: nextHiddenIsA)
                    pending = try encodeLayerFront(
                        layerIndex: nextLayer, encoder: encoder, inputHiddenIsA: nextHiddenIsA)
                }

                hiddenIsA = nextHiddenIsA
                completeFront(pending)
                currentExpertIDs = readUInt32Buffer(activeWorkspace.routedSlots, count: K).map { Int($0) }
            }
        }

        // Release cross-layer compressed index reference before final collapse + head.
        activeCompIndices = nil

        // Closing CB: final layer batched routed experts + FFN hc_post + final collapse +
        // output_norm (+ resident head + GPU 2-stage argmax in the same CB).
        let lastLayer = c.numberOfLayers - 1
        let (logits, argmax): ([Float], Int) = try autoreleasepool { () throws -> ([Float], Int) in
            let lease = try expertPool.acquire(layer: lastLayer, experts: currentExpertIDs)
            defer { lease.complete() }
            writeUInt32Buffer(
                activeWorkspace.routedSlots,
                values: lease.slotIndices.map { UInt32($0) })

            let hiddenInFFN = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
            let hiddenAfterFFN = hiddenIsA ? activeWorkspace.hiddenB : activeWorkspace.hiddenA

            switch configuration.headMode {
            case .resident:
                let head = residentHead!
                try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                    lease.completeOnCommandBuffer(cmd)
                }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                    try encodeBatchedRoutedExperts(
                        encoder: encoder, slabBuffer: lease.buffer, layout: lease.layout,
                        inputByteOffset: 0, dstElemOffset: 0)
                    encodeHCPost(
                        encoder: encoder, branch: activeWorkspace.branchOut,
                        residual: hiddenInFFN, hiddenOut: hiddenAfterFFN, tokens: 1)
                    barrier(encoder)
                    encodeHCPre(
                        encoder: encoder, hidden: hiddenAfterFFN, preMix: activeWorkspace.prePrev,
                        output: activeWorkspace.cur, tokens: 1, useCopy0: false)
                    barrier(encoder)
                    encodeRMSNorm(
                        encoder: encoder, input: activeWorkspace.cur, weight: outputNormWeight,
                        output: activeWorkspace.normed, numRows: 1, cols: D, eps: eps)
                    try encodeHeadSlice(
                        encoder: encoder, headWindow: head, inputByteOffset: 0,
                        output: outLogitsBuf, outputByteOffset: 0, batchSize: 1)
                    if useGPUArgmax {
                        encodeArgmax(
                            encoder: encoder,
                            logits: outLogitsBuf,
                            count: V,
                            inputElemOffset: 0)
                    }
                }
                lastLogitsElemOffset = 0
                hasValidLastLogits = true
                if copyLogitsToHost {
                    let hostLogits = readFloatBuffer(outLogitsBuf, count: V)
                    return (hostLogits, Self.argmax(hostLogits))
                } else {
                    return ([], readArgmaxResult().index)
                }

            case .streamed(let windowRows):
                try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                    lease.completeOnCommandBuffer(cmd)
                }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                    try encodeBatchedRoutedExperts(
                        encoder: encoder, slabBuffer: lease.buffer, layout: lease.layout,
                        inputByteOffset: 0, dstElemOffset: 0)
                    encodeHCPost(
                        encoder: encoder, branch: activeWorkspace.branchOut,
                        residual: hiddenInFFN, hiddenOut: hiddenAfterFFN, tokens: 1)
                    barrier(encoder)
                    encodeHCPre(
                        encoder: encoder, hidden: hiddenAfterFFN, preMix: activeWorkspace.prePrev,
                        output: activeWorkspace.cur, tokens: 1, useCopy0: false)
                    barrier(encoder)
                    encodeRMSNorm(
                        encoder: encoder, input: activeWorkspace.cur, weight: outputNormWeight,
                        output: activeWorkspace.normed, numRows: 1, cols: D, eps: eps)
                }
                let hostLogits = try runStreamedHead(
                    windowRows: windowRows, headTokenCount: 1,
                    headInputByteOffset: 0, outLogitsBuf: outLogitsBuf,
                    runGPUArgmax: useGPUArgmax, copyLogitsToHost: copyLogitsToHost)
                lastLogitsElemOffset = 0
                hasValidLastLogits = true
                let best = copyLogitsToHost ? Self.argmax(hostLogits) : readArgmaxResult().index
                return (hostLogits, best)
            }
        }

        advanceSequenceState(tokens: [token])

        return ForwardOutput(
            logits: logits,
            lastTokenLogits: logits,
            lastTokenArgmax: argmax,
            trace: nil)
    }

    // MARK: - Streamed Dense & Head Prefetch Helpers

    private func loadStreamedDenseLayerSync(
        layerIndex il: Int,
        slotIndex: Int
    ) throws -> LayerWeights {
        let slot = streamedDenseSlots[slotIndex]
        let unit = DeepSeekV41GGMLManifest.layerUnit(il)
        let stream = try container.loadUnitStream(
            unit: unit, into: slot.buffer, region: slot.region,
            category: .layerDense, uncached: configuration.bypassesFileCache)
        return try Self.bindLayerWeights(index: il, stream: stream, config: config)
    }

    private func startDensePrefetch(
        layerIndex il: Int,
        slotIndex: Int,
        waitForCB: MTLCommandBuffer?
    ) -> PrefetchHandle<LayerWeights> {
        let slot = streamedDenseSlots[slotIndex]
        let container = self.container
        let c = self.config
        let uncached = self.configuration.bypassesFileCache
        return PrefetchHandle(queue: densePrefetchQueue) { isCancelled in
            waitForCB?.waitUntilCompleted()
            if isCancelled() { return nil }
            let unit = DeepSeekV41GGMLManifest.layerUnit(il)
            let stream = try container.loadUnitStream(
                unit: unit, into: slot.buffer, region: slot.region,
                category: .layerDense, uncached: uncached)
            if isCancelled() { return nil }
            return try Self.bindLayerWeights(index: il, stream: stream, config: c)
        }
    }

    private func startHeadWindowPrefetch(
        rowStart: Int,
        rowCount: Int,
        slotIndex: Int,
        waitForCB: MTLCommandBuffer?
    ) -> PrefetchHandle<GGMLHeadWindowBuffer> {
        let slot = streamedHeadSlots[slotIndex]
        let container = self.container
        let uncached = self.configuration.bypassesFileCache
        return PrefetchHandle(queue: headPrefetchQueue) { isCancelled in
            waitForCB?.waitUntilCompleted()
            if isCancelled() { return nil }
            return try container.loadHeadWindow(
                rowStart: rowStart, rowCount: rowCount,
                into: slot.buffer, region: slot.region,
                uncached: uncached)
        }
    }

    private func startFirstHeadWindowPrefetchIfStreamed() -> PrefetchHandle<GGMLHeadWindowBuffer>? {
        guard case .streamed(let windowRows) = configuration.headMode,
            !streamedHeadSlots.isEmpty
        else { return nil }
        let firstCount = Swift.min(Swift.max(1, windowRows), config.vocabularySize)
        return startHeadWindowPrefetch(
            rowStart: 0, rowCount: firstCount, slotIndex: 0, waitForCB: nil)
    }

    /// Path B2 — Streamed Dense (`!configuration.residentDenseStreams`, e.g., 3.41 GB Rung 4):
    /// reuses pre-allocated dense-stream `MTLBuffer`(s) (zero per-layer alloc/page-fault/dealloc
    /// churn). When `streamedDenseSlots.count >= 2` (ping-pong depth 2), overlaps background
    /// `pread` of layer `il + 1` with layer `il` GPU + expert I/O, fuses layer `il`'s MoE tail
    /// with layer `il + 1`'s dense front (`L + 1` CBs on 100%-hit steps), waits strictly on
    /// `slotLastCB[slot]` before overwriting any slot, and starts streamed-head window 0 prefetch
    /// during the final layer's MoE. Falls back cleanly to depth 1 reusable buffer on tight budgets.
    private func forwardSingleTokenStreamedDense(
        token: Int,
        startPos: Int,
        outputNormWeight: DeepSeekV41GGMLTensorBuffer,
        plainRoPE: MTLBuffer,
        compRoPE: MTLBuffer,
        outLogitsBuf: MTLBuffer,
        copyLogitsToHost: Bool
    ) throws -> ForwardOutput {
        let c = config
        let D = c.hiddenSize
        let V = c.vocabularySize
        let K = c.expertsPerToken
        let eps = c.rmsNormEpsilon
        let prevHistory = engramPrevTokens
        let useGPUArgmax = !copyLogitsToHost

        // Step-start async Engram prefetch for all later Engram layers (e.g. layer 1 and layer 14)
        // while earlier streamed-dense layers execute; priced in `transientStepBytes`.
        var engramPrefetches = startStepEngramPrefetches(
            tokens: [token], startPos: startPos, prevTokens: prevHistory, layerCount: c.numberOfLayers)
        defer {
            for pf in engramPrefetches.values { pf.cancelAndWait() }
            engramPrefetches.removeAll(keepingCapacity: false)
        }

        var hiddenIsA = true
        var activeKVSourceLayer: Int? = nil
        var activeCompIndices: (idxs: MTLBuffer, offs: MTLBuffer, counts: MTLBuffer)? = nil
        var gpuCandidateNComp: Int = 0

        struct PendingFront {
            let kvFlip: KVSourceState?
            let kvSourceLayer: Int?
            let setActiveCompIndices: Bool
        }

        func encodeLayerInput(
            layer: LayerWeights,
            encoder: MTLComputeCommandEncoder,
            preparedEmb: PreparedEmbedding?,
            preloadedEngram: PreloadedEngram?,
            inputHiddenIsA: Bool
        ) throws {
            if let emb = preparedEmb {
                try encodeEmbeddingToHC(
                    encoder: encoder, prepared: emb, tokens: 1,
                    dstHidden: activeWorkspace.hiddenA)
            }
            if let engramW = layer.engram, let pre = preloadedEngram {
                let curH = inputHiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
                try encodeEngram(
                    encoder: encoder, hidden: curH, preloaded: pre,
                    tokens: 1, weights: engramW)
            }
            try encodeAttentionInput(
                encoder: encoder, layer: layer, tokens: 1, hiddenIsA: inputHiddenIsA)
        }

        func encodeLayerFront(
            layer: LayerWeights,
            encoder: MTLComputeCommandEncoder,
            inputHiddenIsA: Bool,
            includeSharedExpert: Bool = true
        ) throws -> PendingFront {
            let il = layer.index
            let ratio = try c.compressionRatio(block: il)
            let isKVSource = c.keyValueSourceLayers.contains(il)
            let isIndexSource = c.indexSourceLayers.contains(il)
            let nComp = ratio > 0 ? ((startPos + 1) / ratio) : 0
            let needsIndexerRun = (ratio > 0 && isIndexSource && nComp > 0)

            if !needsIndexerRun {
                let kvFlip = try encodeLayerNonIndexerFrontAndMoEPrep(
                    encoder: encoder, layer: layer, tokens: 1, startPos: startPos,
                    ratio: ratio, isKVSource: isKVSource, nComp: nComp,
                    plainRoPE: plainRoPE, compRoPE: compRoPE,
                    hiddenIsA: inputHiddenIsA, inputEncoded: true,
                    activeKVSourceLayer: activeKVSourceLayer,
                    activeCompIndices: activeCompIndices,
                    includeSharedExpert: includeSharedExpert)
                encodeRouteTopK(encoder: encoder, moe: layer.moe, logitsByteOffset: 0)
                return PendingFront(
                    kvFlip: kvFlip,
                    kvSourceLayer: (ratio > 0 && isKVSource) ? il : nil,
                    setActiveCompIndices: false)
            } else {
                guard let idxState = indexerState else {
                    throw DeepSeekV41Error.configuration(
                        "missing GPUIndexerState for index source layer \(il)")
                }
                let (kvFlip, kvState) = try encodeLayerIndexerPhase1(
                    encoder: encoder, layer: layer, scoresBuf: idxState.scoresBuf,
                    tokens: 1, startPos: startPos, ratio: ratio,
                    isKVSource: isKVSource, nComp: nComp,
                    plainRoPE: plainRoPE, compRoPE: compRoPE,
                    hiddenIsA: inputHiddenIsA, inputEncoded: true,
                    activeKVSourceLayer: activeKVSourceLayer)
                try encodeGPUIndexerSelect(
                    encoder: encoder, layer: il, state: idxState,
                    startPos: startPos, ratio: ratio, nComp: nComp,
                    candidateNComp: &gpuCandidateNComp)
                try encodeLayerIndexerPhase2AndMoEPrep(
                    encoder: encoder, layer: layer, kvState: kvState,
                    compSelection: idxState.selection, tokens: 1, startPos: startPos,
                    ratio: ratio, plainRoPE: plainRoPE, compRoPE: compRoPE,
                    hiddenIsA: inputHiddenIsA,
                    includeSharedExpert: includeSharedExpert)
                encodeRouteTopK(encoder: encoder, moe: layer.moe, logitsByteOffset: 0)
                return PendingFront(
                    kvFlip: kvFlip,
                    kvSourceLayer: isKVSource ? il : nil,
                    setActiveCompIndices: true)
            }
        }

        func completeFront(_ pending: PendingFront) {
            pending.kvFlip?.flipPending()
            if let kvSrc = pending.kvSourceLayer {
                activeKVSourceLayer = kvSrc
            }
            if pending.setActiveCompIndices, let idxState = indexerState {
                activeCompIndices = idxState.selection
            }
            hiddenIsA.toggle()
        }

        func encodeClosingOutput(
            encoder: MTLComputeCommandEncoder, finalHidden: MTLBuffer
        ) throws {
            barrier(encoder)
            encodeHCPre(
                encoder: encoder, hidden: finalHidden, preMix: activeWorkspace.prePrev,
                output: activeWorkspace.cur, tokens: 1, useCopy0: false)
            barrier(encoder)
            encodeRMSNorm(
                encoder: encoder, input: activeWorkspace.cur, weight: outputNormWeight,
                output: activeWorkspace.normed, numRows: 1, cols: D, eps: eps)
            if case .resident = configuration.headMode, let head = residentHead {
                try encodeHeadSlice(
                    encoder: encoder, headWindow: head, inputByteOffset: 0,
                    output: outLogitsBuf, outputByteOffset: 0, batchSize: 1)
                if useGPUArgmax {
                    encodeArgmax(
                        encoder: encoder,
                        logits: outLogitsBuf,
                        count: V,
                        inputElemOffset: 0)
                }
            }
        }

        // Check if every layer has a preloaded full-residency expert slab.
        var fullSlabs: [(buffer: MTLBuffer, layout: ExpertBundleContainer.GGMLLayout)]? = nil
        if expertPool.isFullResidency {
            var collected: [(buffer: MTLBuffer, layout: ExpertBundleContainer.GGMLLayout)] = []
            collected.reserveCapacity(c.numberOfLayers)
            var allPreloaded = true
            for il in 0..<c.numberOfLayers {
                if let slab = expertPool.fullResidencySlab(layer: il) {
                    collected.append(slab)
                } else {
                    allPreloaded = false
                    break
                }
            }
            if allPreloaded { fullSlabs = collected }
        }

        // Regime 1: Full-residency experts + streamed dense.
        if let fullSlabs {
            let usePingPong = streamedDenseSlots.count >= 2 && c.numberOfLayers > 1
            var slotLastCB: [MTLCommandBuffer?] = [nil, nil]
            var inFlightCBs: [MTLCommandBuffer] = []
            inFlightCBs.reserveCapacity(c.numberOfLayers)
            var nextPrefetch: PrefetchHandle<LayerWeights>? = nil
            var headWindow0Prefetch: PrefetchHandle<GGMLHeadWindowBuffer>? = nil
            defer {
                nextPrefetch?.cancelAndWait()
                headWindow0Prefetch?.cancelAndWait()
                for cmd in inFlightCBs {
                    cmd.waitUntilCompleted()
                }
            }

            for il in 0..<c.numberOfLayers {
                try autoreleasepool { () throws -> Void in
                    let isFirst = (il == 0)
                    let isLast = (il == c.numberOfLayers - 1)
                    let curSlot = usePingPong ? (il % 2) : 0
                    let preparedEmb: PreparedEmbedding? =
                        isFirst ? try prepareEmbedding(tokens: [token]) : nil
                    let layer: LayerWeights
                    if usePingPong, let pf = nextPrefetch {
                        nextPrefetch = nil
                        layer = try pf.wait()
                    } else {
                        layer = try loadStreamedDenseLayerSync(layerIndex: il, slotIndex: curSlot)
                    }
                    let preloadedEngram: PreloadedEngram? = layer.engram != nil
                        ? try consumeOrPreloadEngram(
                            layer: il, prefetches: &engramPrefetches,
                            tokens: [token], startPos: startPos, prevTokens: prevHistory)
                        : nil

                    if usePingPong, il + 1 < c.numberOfLayers {
                        let nextSlot = (il + 1) % 2
                        nextPrefetch = startDensePrefetch(
                            layerIndex: il + 1, slotIndex: nextSlot, waitForCB: slotLastCB[nextSlot])
                    } else if isLast {
                        headWindow0Prefetch = startFirstHeadWindowPrefetchIfStreamed()
                    }

                    let slab = fullSlabs[il]
                    let inputHiddenIsA = hiddenIsA
                    let hiddenInFFN = !inputHiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
                    let hiddenOutFFN = !inputHiddenIsA ? activeWorkspace.hiddenB : activeWorkspace.hiddenA
                    var pending = PendingFront(
                        kvFlip: nil, kvSourceLayer: nil, setActiveCompIndices: false)

                    if usePingPong {
                        let cmd = try commitNonBlockingPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodeLayerInput(
                                layer: layer, encoder: encoder, preparedEmb: preparedEmb,
                                preloadedEngram: preloadedEngram, inputHiddenIsA: inputHiddenIsA)
                            pending = try encodeLayerFront(
                                layer: layer, encoder: encoder, inputHiddenIsA: inputHiddenIsA)
                            try encodeBatchedRoutedExperts(
                                encoder: encoder, slabBuffer: slab.buffer, layout: slab.layout,
                                inputByteOffset: 0, dstElemOffset: 0)
                            encodeHCPost(
                                encoder: encoder, branch: activeWorkspace.branchOut,
                                residual: hiddenInFFN, hiddenOut: hiddenOutFFN, tokens: 1)
                            if isLast {
                                try encodeClosingOutput(encoder: encoder, finalHidden: hiddenOutFFN)
                            }
                        }
                        slotLastCB[curSlot] = cmd
                        inFlightCBs.append(cmd)
                    } else {
                        try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodeLayerInput(
                                layer: layer, encoder: encoder, preparedEmb: preparedEmb,
                                preloadedEngram: preloadedEngram, inputHiddenIsA: inputHiddenIsA)
                            pending = try encodeLayerFront(
                                layer: layer, encoder: encoder, inputHiddenIsA: inputHiddenIsA)
                            try encodeBatchedRoutedExperts(
                                encoder: encoder, slabBuffer: slab.buffer, layout: slab.layout,
                                inputByteOffset: 0, dstElemOffset: 0)
                            encodeHCPost(
                                encoder: encoder, branch: activeWorkspace.branchOut,
                                residual: hiddenInFFN, hiddenOut: hiddenOutFFN, tokens: 1)
                            if isLast {
                                try encodeClosingOutput(encoder: encoder, finalHidden: hiddenOutFFN)
                            }
                        }
                    }
                    completeFront(pending)
                    hiddenIsA.toggle()
                }
            }

            if !inFlightCBs.isEmpty {
                var firstError: Error? = nil
                for cmd in inFlightCBs {
                    cmd.waitUntilCompleted()
                    if firstError == nil, let err = cmd.error {
                        firstError = DeepSeekV41GGMLPassError.commandBufferFailed(
                            err.localizedDescription)
                    }
                }
                inFlightCBs.removeAll(keepingCapacity: false)
                if let err = firstError { throw err }
            }

            activeCompIndices = nil
            let logits: [Float]
            let argmax: Int
            switch configuration.headMode {
            case .resident:
                lastLogitsElemOffset = 0
                hasValidLastLogits = true
                if copyLogitsToHost {
                    logits = readFloatBuffer(outLogitsBuf, count: V)
                    argmax = Self.argmax(logits)
                } else {
                    logits = []
                    argmax = readArgmaxResult().index
                }
            case .streamed(let windowRows):
                let pf0 = headWindow0Prefetch
                headWindow0Prefetch = nil
                logits = try runStreamedHead(
                    windowRows: windowRows, headTokenCount: 1,
                    headInputByteOffset: 0, outLogitsBuf: outLogitsBuf,
                    runGPUArgmax: useGPUArgmax, copyLogitsToHost: copyLogitsToHost,
                    prefetchedFirstWindow: pf0)
                lastLogitsElemOffset = 0
                hasValidLastLogits = true
                argmax = copyLogitsToHost ? Self.argmax(logits) : readArgmaxResult().index
            }

            expertPool.recordFullResidencyHits(count: c.numberOfLayers * K)
            advanceSequenceState(tokens: [token])
            return ForwardOutput(
                logits: logits,
                lastTokenLogits: logits,
                lastTokenArgmax: argmax,
                trace: nil)
        }

        // Regime 2: Streaming SLRU + ping-pong depth 2 dense read-ahead + cross-layer MoE-tail
        // + next-layer-front CB fusion (`L + 1` CBs on 100%-hit steps, matching resident-dense SLRU).
        if configuration.enableSLRUOverlap,
            let event = routerEvent,
            let listener = routerEventListener,
            streamedDenseSlots.count >= 2
        {
            struct InFlightCB {
                let cmd: MTLCommandBuffer
                let leases: [GGMLExpertSlabPool.Lease]
            }
            var inFlightCBs: [InFlightCB] = []
            inFlightCBs.reserveCapacity(8)
            var lastCommittedCB: MTLCommandBuffer? = nil
            var slotPrefetch: [PrefetchHandle<LayerWeights>?] = [nil, nil]
            var headWindow0Prefetch: PrefetchHandle<GGMLHeadWindowBuffer>? = nil

            defer {
                slotPrefetch[0]?.cancelAndWait()
                slotPrefetch[1]?.cancelAndWait()
                headWindow0Prefetch?.cancelAndWait()
                lastCommittedCB?.waitUntilCompleted()
                for item in inFlightCBs {
                    item.cmd.waitUntilCompleted()
                    for lease in item.leases {
                        lease.complete()
                    }
                }
                inFlightCBs.removeAll(keepingCapacity: false)
            }

            func drainCompletedPrefix(keepingTailCount: Int) throws {
                let drainCount = inFlightCBs.count - keepingTailCount
                guard drainCount > 0 else { return }
                var firstError: Error? = nil
                for i in 0..<drainCount {
                    let item = inFlightCBs[i]
                    item.cmd.waitUntilCompleted()
                    for lease in item.leases {
                        lease.complete()
                    }
                    if firstError == nil, let err = item.cmd.error {
                        firstError = DeepSeekV41GGMLPassError.commandBufferFailed(
                            err.localizedDescription)
                    }
                }
                inFlightCBs.removeFirst(drainCount)
                if let err = firstError {
                    throw err
                }
            }

            // CB 0: embedding -> layer 0 (slot 0) front -> routeTopK -> signal -> sharedExpert.
            // Starts layer 1 prefetch into slot 1 before CB 0 commits, and queues layer 2 into
            // slot 0 (waiting on cb0) immediately after CB 0 commits so the dense reader stays
            // continuously pipelined while layer 0's experts stream from SSD.
            var currentExpertIDs: [Int] = []
            try autoreleasepool { () throws -> Void in
                let preparedEmb = try prepareEmbedding(tokens: [token])
                let layer0 = try loadStreamedDenseLayerSync(layerIndex: 0, slotIndex: 0)
                let eng0: PreloadedEngram? = layer0.engram != nil
                    ? try preloadEngram(
                        layer: 0, tokens: [token], startPos: startPos, prevTokens: prevHistory)
                    : nil
                if c.numberOfLayers > 1 {
                    slotPrefetch[1] = startDensePrefetch(layerIndex: 1, slotIndex: 1, waitForCB: nil)
                }
                var pending = PendingFront(
                    kvFlip: nil, kvSourceLayer: nil, setActiveCompIndices: false)
                let cb0 = try commitWithMidCBRouterSignal(
                    routerEvent: event,
                    listener: listener,
                    layer: layer0,
                    hiddenIsA: hiddenIsA,
                    onCommit: { (cmd: MTLCommandBuffer) -> Void in
                        lastCommittedCB = cmd
                        inFlightCBs.append(InFlightCB(cmd: cmd, leases: []))
                    },
                    encodeInput: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        try encodeLayerInput(
                            layer: layer0, encoder: encoder, preparedEmb: preparedEmb,
                            preloadedEngram: eng0, inputHiddenIsA: hiddenIsA)
                    },
                    encodeBeforeSignal: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        pending = try encodeLayerFront(
                            layer: layer0, encoder: encoder,
                            inputHiddenIsA: hiddenIsA, includeSharedExpert: false)
                    },
                    encodeAfterSignal: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        try encodeSharedExpert(encoder: encoder, moe: layer0.moe, tokens: 1)
                    })
                if c.numberOfLayers > 2 {
                    slotPrefetch[0] = startDensePrefetch(layerIndex: 2, slotIndex: 0, waitForCB: cb0)
                }
                completeFront(pending)
                currentExpertIDs = readUInt32Buffer(activeWorkspace.routedSlots, count: K)
                    .map { Int($0) }
            }

            // Fused cross-layer loop: layer `il` MoE tail (uses only expertPool + workspace)
            // fused with layer `il + 1` dense front (from slot `(il + 1) % 2`), while background
            // `densePrefetchQueue` continuously pipelines layer `il + 2` (waiting on layer `il`'s
            // front CB) and layer `il + 3` (waiting on layer `il + 1`'s fused front CB).
            for il in 0..<(c.numberOfLayers - 1) {
                try autoreleasepool { () throws -> Void in
                    let nextLayer = il + 1
                    let nextSlot = nextLayer % 2

                    let (hitLease, pendingExperts) = try expertPool.acquireImmediateHits(
                        layer: il,
                        experts: currentExpertIDs,
                        keepExperts: currentExpertIDs,
                        scheduleDemandMisses: true)
                    var hitTransferred = false
                    defer {
                        if !hitTransferred { hitLease?.complete() }
                    }

                    let hiddenInFFN = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
                    let hiddenAfterFFN = hiddenIsA ? activeWorkspace.hiddenB : activeWorkspace.hiddenA
                    let nextHiddenIsA = !hiddenIsA

                    func consumeNextLayer() throws -> LayerWeights {
                        let pf = slotPrefetch[nextSlot]
                        slotPrefetch[nextSlot] = nil
                        if let pf {
                            return try pf.wait()
                        }
                        return try loadStreamedDenseLayerSync(
                            layerIndex: nextLayer, slotIndex: nextSlot)
                    }

                    func enqueueLookahead(afterFrontCB cmd: MTLCommandBuffer) {
                        if nextLayer + 2 < c.numberOfLayers {
                            slotPrefetch[nextSlot] = startDensePrefetch(
                                layerIndex: nextLayer + 2,
                                slotIndex: nextSlot,
                                waitForCB: cmd)
                        }
                    }

                    if pendingExperts.isEmpty {
                        // 100%-hit fast path: 1 fused CB zero-split!
                        guard let hitLease else {
                            throw DeepSeekV41GGMLPassError.configuration(
                                "acquireImmediateHits returned nil lease with empty pending for layer \(il)")
                        }
                        try writeCanonicalRoutedSlots(expertIDs: currentExpertIDs, lease: hitLease)
                        let engNext: PreloadedEngram? = c.hasEngram(block: nextLayer)
                            ? try consumeOrPreloadEngram(
                                layer: nextLayer, prefetches: &engramPrefetches,
                                tokens: [token], startPos: startPos, prevTokens: prevHistory)
                            : nil
                        let layerNext = try consumeNextLayer()
                        var pendingFront = PendingFront(
                            kvFlip: nil, kvSourceLayer: nil, setActiveCompIndices: false)
                        let fusedCmd = try commitWithMidCBRouterSignal(
                            routerEvent: event,
                            listener: listener,
                            layer: layerNext,
                            hiddenIsA: nextHiddenIsA,
                            onCommit: { (cmd: MTLCommandBuffer) -> Void in
                                hitLease.completeOnCommandBuffer(cmd)
                                hitTransferred = true
                                lastCommittedCB = cmd
                                inFlightCBs.append(InFlightCB(cmd: cmd, leases: [hitLease]))
                            },
                            encodeInput: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodeBatchedRoutedExperts(
                                    encoder: encoder, slabBuffer: hitLease.buffer,
                                    layout: hitLease.layout,
                                    inputByteOffset: 0, dstElemOffset: 0)
                                encodeHCPost(
                                    encoder: encoder, branch: activeWorkspace.branchOut,
                                    residual: hiddenInFFN, hiddenOut: hiddenAfterFFN, tokens: 1)
                                try encodeLayerInput(
                                    layer: layerNext, encoder: encoder, preparedEmb: nil,
                                    preloadedEngram: engNext, inputHiddenIsA: nextHiddenIsA)
                            },
                            encodeBeforeSignal: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                pendingFront = try encodeLayerFront(
                                    layer: layerNext, encoder: encoder,
                                    inputHiddenIsA: nextHiddenIsA, includeSharedExpert: false)
                            },
                            encodeAfterSignal: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodeSharedExpert(
                                    encoder: encoder, moe: layerNext.moe, tokens: 1)
                            })
                        enqueueLookahead(afterFrontCB: fusedCmd)
                        try drainCompletedPrefix(keepingTailCount: 1)
                        hiddenIsA = nextHiddenIsA
                        completeFront(pendingFront)
                        currentExpertIDs = readUInt32Buffer(activeWorkspace.routedSlots, count: K)
                            .map { Int($0) }
                    } else {
                        // Partial-hit / all-miss streaming overlap path.
                        var hasDispatchedPartial = false
                        if let hitLease {
                            try commitNonBlockingPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                                hitLease.completeOnCommandBuffer(cmd)
                                hitTransferred = true
                                lastCommittedCB = cmd
                                inFlightCBs.append(InFlightCB(cmd: cmd, leases: [hitLease]))
                            }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodePartialRoutedExperts(
                                    encoder: encoder, lease: hitLease, expertIDs: currentExpertIDs)
                            }
                            hasDispatchedPartial = true
                        }

                        // Consume step-start async Engram prefetch (or load while sharedExpert + hit experts + SSD reads run).
                        let engNext: PreloadedEngram? = c.hasEngram(block: nextLayer)
                            ? try consumeOrPreloadEngram(
                                layer: nextLayer, prefetches: &engramPrefetches,
                                tokens: [token], startPos: startPos, prevTokens: prevHistory)
                            : nil

                        var remaining = pendingExperts
                        while !remaining.isEmpty {
                            let (batchLease, nextRemaining) = try expertPool.acquireNextReady(
                                layer: il,
                                experts: remaining,
                                keepExperts: currentExpertIDs)
                            var batchTransferred = false
                            defer {
                                if !batchTransferred { batchLease.complete() }
                            }
                            if !nextRemaining.isEmpty {
                                try commitNonBlockingPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                                    batchLease.completeOnCommandBuffer(cmd)
                                    batchTransferred = true
                                    lastCommittedCB = cmd
                                    inFlightCBs.append(InFlightCB(cmd: cmd, leases: [batchLease]))
                                }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                    try encodePartialRoutedExperts(
                                        encoder: encoder, lease: batchLease, expertIDs: currentExpertIDs)
                                }
                                hasDispatchedPartial = true
                                remaining = nextRemaining
                            } else {
                                // Closing batch for layer `il` fused with layer `nextLayer` front!
                                if !hasDispatchedPartial {
                                    try writeCanonicalRoutedSlots(
                                        expertIDs: currentExpertIDs, lease: batchLease)
                                }
                                let layerNext = try consumeNextLayer()
                                var pendingFront = PendingFront(
                                    kvFlip: nil, kvSourceLayer: nil, setActiveCompIndices: false)
                                let fusedCmd = try commitWithMidCBRouterSignal(
                                    routerEvent: event,
                                    listener: listener,
                                    layer: layerNext,
                                    hiddenIsA: nextHiddenIsA,
                                    onCommit: { (cmd: MTLCommandBuffer) -> Void in
                                        batchLease.completeOnCommandBuffer(cmd)
                                        batchTransferred = true
                                        lastCommittedCB = cmd
                                        inFlightCBs.append(InFlightCB(cmd: cmd, leases: [batchLease]))
                                    },
                                    encodeInput: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                        if !hasDispatchedPartial {
                                            try encodeBatchedRoutedExperts(
                                                encoder: encoder, slabBuffer: batchLease.buffer,
                                                layout: batchLease.layout,
                                                inputByteOffset: 0, dstElemOffset: 0)
                                        } else {
                                            try encodePartialRoutedExperts(
                                                encoder: encoder, lease: batchLease,
                                                expertIDs: currentExpertIDs)
                                            encodeWeightedReduceAdd(
                                                encoder: encoder, dstElemOffset: 0)
                                        }
                                        encodeHCPost(
                                            encoder: encoder, branch: activeWorkspace.branchOut,
                                            residual: hiddenInFFN, hiddenOut: hiddenAfterFFN, tokens: 1)
                                        try encodeLayerInput(
                                            layer: layerNext, encoder: encoder, preparedEmb: nil,
                                            preloadedEngram: engNext, inputHiddenIsA: nextHiddenIsA)
                                    },
                                    encodeBeforeSignal: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                        pendingFront = try encodeLayerFront(
                                            layer: layerNext, encoder: encoder,
                                            inputHiddenIsA: nextHiddenIsA, includeSharedExpert: false)
                                    },
                                    encodeAfterSignal: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                        try encodeSharedExpert(
                                            encoder: encoder, moe: layerNext.moe, tokens: 1)
                                    })
                                enqueueLookahead(afterFrontCB: fusedCmd)
                                try drainCompletedPrefix(keepingTailCount: 1)
                                hiddenIsA = nextHiddenIsA
                                completeFront(pendingFront)
                                currentExpertIDs = readUInt32Buffer(activeWorkspace.routedSlots, count: K)
                                    .map { Int($0) }
                                remaining = []
                            }
                        }

                        if hasDispatchedPartial {
                            lastForwardSplitMoELayerCount += 1
                        }
                    }
                }
            }

            // Release cross-layer compressed index reference before final collapse + head.
            activeCompIndices = nil

            // Closing layer: start head window 0 prefetch during layer `lastLayer`'s MoE!
            let lastLayer = c.numberOfLayers - 1
            let (logits, argmax): ([Float], Int) = try autoreleasepool { () throws -> ([Float], Int) in
                headWindow0Prefetch = startFirstHeadWindowPrefetchIfStreamed()
                let (hitLease, pendingExperts) = try expertPool.acquireImmediateHits(
                    layer: lastLayer,
                    experts: currentExpertIDs,
                    keepExperts: currentExpertIDs,
                    scheduleDemandMisses: true)
                var hitTransferred = false
                defer {
                    if !hitTransferred { hitLease?.complete() }
                }

                let hiddenInFFN = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
                let hiddenAfterFFN = hiddenIsA ? activeWorkspace.hiddenB : activeWorkspace.hiddenA

                func encodeFinalClosing(encoder: MTLComputeCommandEncoder) throws {
                    encodeHCPost(
                        encoder: encoder, branch: activeWorkspace.branchOut,
                        residual: hiddenInFFN, hiddenOut: hiddenAfterFFN, tokens: 1)
                    try encodeClosingOutput(encoder: encoder, finalHidden: hiddenAfterFFN)
                }

                if pendingExperts.isEmpty {
                    guard let hitLease else {
                        throw DeepSeekV41GGMLPassError.configuration(
                            "acquireImmediateHits returned nil lease with empty pending for layer \(lastLayer)")
                    }
                    try writeCanonicalRoutedSlots(expertIDs: currentExpertIDs, lease: hitLease)
                    try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                        hitLease.completeOnCommandBuffer(cmd)
                        hitTransferred = true
                        lastCommittedCB = cmd
                        inFlightCBs.append(InFlightCB(cmd: cmd, leases: [hitLease]))
                    }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        try encodeBatchedRoutedExperts(
                            encoder: encoder, slabBuffer: hitLease.buffer, layout: hitLease.layout,
                            inputByteOffset: 0, dstElemOffset: 0)
                        try encodeFinalClosing(encoder: encoder)
                    }
                    try drainCompletedPrefix(keepingTailCount: 0)
                } else {
                    var hasDispatchedPartial = false
                    if let hitLease {
                        try commitNonBlockingPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                            hitLease.completeOnCommandBuffer(cmd)
                            hitTransferred = true
                            lastCommittedCB = cmd
                            inFlightCBs.append(InFlightCB(cmd: cmd, leases: [hitLease]))
                        }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodePartialRoutedExperts(
                                encoder: encoder, lease: hitLease, expertIDs: currentExpertIDs)
                        }
                        hasDispatchedPartial = true
                    }

                    var remaining = pendingExperts
                    while !remaining.isEmpty {
                        let (batchLease, nextRemaining) = try expertPool.acquireNextReady(
                            layer: lastLayer,
                            experts: remaining,
                            keepExperts: currentExpertIDs)
                        var batchTransferred = false
                        defer {
                            if !batchTransferred { batchLease.complete() }
                        }
                        if !nextRemaining.isEmpty {
                            try commitNonBlockingPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                                batchLease.completeOnCommandBuffer(cmd)
                                batchTransferred = true
                                lastCommittedCB = cmd
                                inFlightCBs.append(InFlightCB(cmd: cmd, leases: [batchLease]))
                            }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodePartialRoutedExperts(
                                    encoder: encoder, lease: batchLease, expertIDs: currentExpertIDs)
                            }
                            hasDispatchedPartial = true
                            remaining = nextRemaining
                        } else {
                            if !hasDispatchedPartial {
                                try writeCanonicalRoutedSlots(
                                    expertIDs: currentExpertIDs, lease: batchLease)
                            }
                            try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                                batchLease.completeOnCommandBuffer(cmd)
                                batchTransferred = true
                                lastCommittedCB = cmd
                                inFlightCBs.append(InFlightCB(cmd: cmd, leases: [batchLease]))
                            }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                if !hasDispatchedPartial {
                                    try encodeBatchedRoutedExperts(
                                        encoder: encoder, slabBuffer: batchLease.buffer,
                                        layout: batchLease.layout,
                                        inputByteOffset: 0, dstElemOffset: 0)
                                } else {
                                    try encodePartialRoutedExperts(
                                        encoder: encoder, lease: batchLease,
                                        expertIDs: currentExpertIDs)
                                    encodeWeightedReduceAdd(encoder: encoder, dstElemOffset: 0)
                                }
                                try encodeFinalClosing(encoder: encoder)
                            }
                            try drainCompletedPrefix(keepingTailCount: 0)
                            remaining = []
                        }
                    }

                    if hasDispatchedPartial {
                        lastForwardSplitMoELayerCount += 1
                    }
                }

                switch configuration.headMode {
                case .resident:
                    lastLogitsElemOffset = 0
                    hasValidLastLogits = true
                    if copyLogitsToHost {
                        let hostLogits = readFloatBuffer(outLogitsBuf, count: V)
                        return (hostLogits, Self.argmax(hostLogits))
                    } else {
                        return ([], readArgmaxResult().index)
                    }

                case .streamed(let windowRows):
                    let pf0 = headWindow0Prefetch
                    headWindow0Prefetch = nil
                    let hostLogits = try runStreamedHead(
                        windowRows: windowRows, headTokenCount: 1,
                        headInputByteOffset: 0, outLogitsBuf: outLogitsBuf,
                        runGPUArgmax: useGPUArgmax, copyLogitsToHost: copyLogitsToHost,
                        prefetchedFirstWindow: pf0)
                    lastLogitsElemOffset = 0
                    hasValidLastLogits = true
                    let best = copyLogitsToHost ? Self.argmax(hostLogits) : readArgmaxResult().index
                    return (hostLogits, best)
                }
            }

            advanceSequenceState(tokens: [token])
            return ForwardOutput(
                logits: logits,
                lastTokenLogits: logits,
                lastTokenArgmax: argmax,
                trace: nil)
        }

        // Regime 3 (depth 1 SLRU overlap fallback) & Regime 4 (synchronous `MINIRUN_GGML_OVERLAP=0`):
        // reuses pre-allocated dense slot(s) (with async read-ahead in Regime 4 when depth == 2).
        let useSyncPingPong =
            !configuration.enableSLRUOverlap && streamedDenseSlots.count >= 2 && c.numberOfLayers > 1
        var nextSyncPrefetch: PrefetchHandle<LayerWeights>? = nil
        var headWindow0Prefetch: PrefetchHandle<GGMLHeadWindowBuffer>? = nil
        defer {
            nextSyncPrefetch?.cancelAndWait()
            headWindow0Prefetch?.cancelAndWait()
        }

        for il in 0..<c.numberOfLayers {
            try autoreleasepool { () throws -> Void in
                let isFirst = (il == 0)
                let isLast = (il == c.numberOfLayers - 1)
                let preparedEmb: PreparedEmbedding? =
                    isFirst ? try prepareEmbedding(tokens: [token]) : nil

                let layer: LayerWeights
                if useSyncPingPong, let pf = nextSyncPrefetch {
                    nextSyncPrefetch = nil
                    layer = try pf.wait()
                } else {
                    layer = try loadStreamedDenseLayerSync(
                        layerIndex: il, slotIndex: useSyncPingPong ? (il % 2) : 0)
                }
                if useSyncPingPong, il + 1 < c.numberOfLayers {
                    nextSyncPrefetch = startDensePrefetch(
                        layerIndex: il + 1, slotIndex: (il + 1) % 2, waitForCB: nil)
                }
                let preloadedEngram: PreloadedEngram? = layer.engram != nil
                    ? try consumeOrPreloadEngram(
                        layer: il, prefetches: &engramPrefetches,
                        tokens: [token], startPos: startPos, prevTokens: prevHistory)
                    : nil

                if configuration.enableSLRUOverlap,
                    let event = routerEvent,
                    let listener = routerEventListener
                {
                    // Depth-1 SLRU overlap fallback: single reusable dense buffer, drained per layer.
                    var layerInFlightCBs: [(cmd: MTLCommandBuffer, leases: [GGMLExpertSlabPool.Lease])] = []
                    layerInFlightCBs.reserveCapacity(4)
                    var layerLastCB: MTLCommandBuffer? = nil
                    defer {
                        layerLastCB?.waitUntilCompleted()
                        for item in layerInFlightCBs {
                            item.cmd.waitUntilCompleted()
                            for lease in item.leases {
                                lease.complete()
                            }
                        }
                        layerInFlightCBs.removeAll(keepingCapacity: false)
                    }

                    func drainLayerCBs() throws {
                        var firstError: Error? = nil
                        for item in layerInFlightCBs {
                            item.cmd.waitUntilCompleted()
                            for lease in item.leases {
                                lease.complete()
                            }
                            if firstError == nil, let err = item.cmd.error {
                                firstError = DeepSeekV41GGMLPassError.commandBufferFailed(
                                    err.localizedDescription)
                            }
                        }
                        layerInFlightCBs.removeAll(keepingCapacity: false)
                        if let err = firstError {
                            throw err
                        }
                    }

                    var pending = PendingFront(
                        kvFlip: nil, kvSourceLayer: nil, setActiveCompIndices: false)
                    try commitWithMidCBRouterSignal(
                        routerEvent: event,
                        listener: listener,
                        layer: layer,
                        hiddenIsA: hiddenIsA,
                        onCommit: { (cmd: MTLCommandBuffer) -> Void in
                            layerLastCB = cmd
                            layerInFlightCBs.append((cmd: cmd, leases: []))
                        },
                        encodeInput: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodeLayerInput(
                                layer: layer, encoder: encoder, preparedEmb: preparedEmb,
                                preloadedEngram: preloadedEngram, inputHiddenIsA: hiddenIsA)
                        },
                        encodeBeforeSignal: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            pending = try encodeLayerFront(
                                layer: layer, encoder: encoder,
                                inputHiddenIsA: hiddenIsA, includeSharedExpert: false)
                        },
                        encodeAfterSignal: { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodeSharedExpert(encoder: encoder, moe: layer.moe, tokens: 1)
                        })
                    completeFront(pending)

                    if isLast {
                        headWindow0Prefetch = startFirstHeadWindowPrefetchIfStreamed()
                    }

                    let expertIDs = readUInt32Buffer(activeWorkspace.routedSlots, count: K)
                        .map { Int($0) }
                    let (hitLease, pendingExperts) = try expertPool.acquireImmediateHits(
                        layer: il,
                        experts: expertIDs,
                        keepExperts: expertIDs,
                        scheduleDemandMisses: true)
                    var hitTransferred = false
                    defer {
                        if !hitTransferred { hitLease?.complete() }
                    }

                    let hiddenInFFN = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
                    let hiddenOutFFN = hiddenIsA ? activeWorkspace.hiddenB : activeWorkspace.hiddenA

                    if pendingExperts.isEmpty {
                        guard let hitLease else {
                            throw DeepSeekV41GGMLPassError.configuration(
                                "acquireImmediateHits returned nil lease with empty pending for layer \(il)")
                        }
                        try writeCanonicalRoutedSlots(expertIDs: expertIDs, lease: hitLease)
                        try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                            hitLease.completeOnCommandBuffer(cmd)
                            hitTransferred = true
                            layerLastCB = cmd
                            layerInFlightCBs.append((cmd: cmd, leases: [hitLease]))
                        }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodeBatchedRoutedExperts(
                                encoder: encoder, slabBuffer: hitLease.buffer, layout: hitLease.layout,
                                inputByteOffset: 0, dstElemOffset: 0)
                            encodeHCPost(
                                encoder: encoder, branch: activeWorkspace.branchOut,
                                residual: hiddenInFFN, hiddenOut: hiddenOutFFN, tokens: 1)
                            if isLast {
                                try encodeClosingOutput(encoder: encoder, finalHidden: hiddenOutFFN)
                            }
                        }
                        try drainLayerCBs()
                    } else {
                        var hasDispatchedPartial = false
                        if let hitLease {
                            try commitNonBlockingPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                                hitLease.completeOnCommandBuffer(cmd)
                                hitTransferred = true
                                layerLastCB = cmd
                                layerInFlightCBs.append((cmd: cmd, leases: [hitLease]))
                            }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodePartialRoutedExperts(
                                    encoder: encoder, lease: hitLease, expertIDs: expertIDs)
                            }
                            hasDispatchedPartial = true
                        }

                        var remaining = pendingExperts
                        while !remaining.isEmpty {
                            let (batchLease, nextRemaining) = try expertPool.acquireNextReady(
                                layer: il,
                                experts: remaining,
                                keepExperts: expertIDs)
                            var batchTransferred = false
                            defer {
                                if !batchTransferred { batchLease.complete() }
                            }
                            if !nextRemaining.isEmpty {
                                try commitNonBlockingPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                                    batchLease.completeOnCommandBuffer(cmd)
                                    batchTransferred = true
                                    layerLastCB = cmd
                                    layerInFlightCBs.append((cmd: cmd, leases: [batchLease]))
                                }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                    try encodePartialRoutedExperts(
                                        encoder: encoder, lease: batchLease, expertIDs: expertIDs)
                                }
                                hasDispatchedPartial = true
                                remaining = nextRemaining
                            } else {
                                if !hasDispatchedPartial {
                                    try writeCanonicalRoutedSlots(
                                        expertIDs: expertIDs, lease: batchLease)
                                }
                                try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                                    batchLease.completeOnCommandBuffer(cmd)
                                    batchTransferred = true
                                    layerLastCB = cmd
                                    layerInFlightCBs.append((cmd: cmd, leases: [batchLease]))
                                }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                    if !hasDispatchedPartial {
                                        try encodeBatchedRoutedExperts(
                                            encoder: encoder, slabBuffer: batchLease.buffer,
                                            layout: batchLease.layout,
                                            inputByteOffset: 0, dstElemOffset: 0)
                                    } else {
                                        try encodePartialRoutedExperts(
                                            encoder: encoder, lease: batchLease, expertIDs: expertIDs)
                                        encodeWeightedReduceAdd(encoder: encoder, dstElemOffset: 0)
                                    }
                                    encodeHCPost(
                                        encoder: encoder, branch: activeWorkspace.branchOut,
                                        residual: hiddenInFFN, hiddenOut: hiddenOutFFN, tokens: 1)
                                    if isLast {
                                        try encodeClosingOutput(
                                            encoder: encoder, finalHidden: hiddenOutFFN)
                                    }
                                }
                                try drainLayerCBs()
                                remaining = []
                            }
                        }

                        if hasDispatchedPartial {
                            lastForwardSplitMoELayerCount += 1
                        }
                    }
                    hiddenIsA.toggle()
                } else {
                    // Synchronous Wave B-2 baseline (`MINIRUN_GGML_OVERLAP=0`):
                    // 1 front CB (with GPU sparse indexer) -> SLRU acquire -> 1 batched MoE CB.
                    var pending = PendingFront(
                        kvFlip: nil, kvSourceLayer: nil, setActiveCompIndices: false)
                    try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        try encodeLayerInput(
                            layer: layer, encoder: encoder, preparedEmb: preparedEmb,
                            preloadedEngram: preloadedEngram, inputHiddenIsA: hiddenIsA)
                        pending = try encodeLayerFront(
                            layer: layer, encoder: encoder, inputHiddenIsA: hiddenIsA)
                    }
                    completeFront(pending)

                    if isLast {
                        headWindow0Prefetch = startFirstHeadWindowPrefetchIfStreamed()
                    }

                    let expertIDs = readUInt32Buffer(activeWorkspace.routedSlots, count: K)
                        .map { Int($0) }
                    let lease = try expertPool.acquire(layer: il, experts: expertIDs)
                    defer { lease.complete() }
                    writeUInt32Buffer(
                        activeWorkspace.routedSlots,
                        values: lease.slotIndices.map { UInt32($0) })

                    let hiddenInFFN = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
                    let hiddenOutFFN = hiddenIsA ? activeWorkspace.hiddenB : activeWorkspace.hiddenA
                    try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                        lease.completeOnCommandBuffer(cmd)
                    }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        try encodeBatchedRoutedExperts(
                            encoder: encoder, slabBuffer: lease.buffer, layout: lease.layout,
                            inputByteOffset: 0, dstElemOffset: 0)
                        encodeHCPost(
                            encoder: encoder, branch: activeWorkspace.branchOut,
                            residual: hiddenInFFN, hiddenOut: hiddenOutFFN, tokens: 1)
                        if isLast {
                            try encodeClosingOutput(encoder: encoder, finalHidden: hiddenOutFFN)
                        }
                    }
                    hiddenIsA.toggle()
                }
            }
        }

        activeCompIndices = nil

        let logits: [Float]
        let argmax: Int
        switch configuration.headMode {
        case .resident:
            lastLogitsElemOffset = 0
            hasValidLastLogits = true
            if copyLogitsToHost {
                logits = readFloatBuffer(outLogitsBuf, count: V)
                argmax = Self.argmax(logits)
            } else {
                logits = []
                argmax = readArgmaxResult().index
            }
        case .streamed(let windowRows):
            let pf0 = headWindow0Prefetch
            headWindow0Prefetch = nil
            logits = try runStreamedHead(
                windowRows: windowRows, headTokenCount: 1,
                headInputByteOffset: 0, outLogitsBuf: outLogitsBuf,
                runGPUArgmax: useGPUArgmax, copyLogitsToHost: copyLogitsToHost,
                prefetchedFirstWindow: pf0)
            lastLogitsElemOffset = 0
            hasValidLastLogits = true
            argmax = copyLogitsToHost ? Self.argmax(logits) : readArgmaxResult().index
        }

        advanceSequenceState(tokens: [token])

        return ForwardOutput(
            logits: logits,
            lastTokenLogits: logits,
            lastTokenArgmax: argmax,
            trace: nil)
    }

    private func runStreamedHead(
        windowRows: Int,
        headTokenCount: Int,
        headInputByteOffset: Int,
        outLogitsBuf: MTLBuffer,
        runGPUArgmax: Bool = false,
        copyLogitsToHost: Bool = true,
        prefetchedFirstWindow: PrefetchHandle<GGMLHeadWindowBuffer>? = nil
    ) throws -> [Float] {
        let V = config.vocabularySize
        var slotPrefetch: [PrefetchHandle<GGMLHeadWindowBuffer>?] = [prefetchedFirstWindow, nil]
        var inFlightCBs: [MTLCommandBuffer] = []
        defer {
            slotPrefetch[0]?.cancelAndWait()
            slotPrefetch[1]?.cancelAndWait()
            for cmd in inFlightCBs {
                cmd.waitUntilCompleted()
            }
        }

        var windows: [(rowStart: Int, count: Int)] = []
        var cursor = 0
        while cursor < V {
            let count = Swift.min(windowRows, V - cursor)
            windows.append((rowStart: cursor, count: count))
            cursor += count
        }

        let usePingPong = streamedHeadSlots.count >= 2 && windows.count > 1
        var assembled = [Float](repeating: 0, count: headTokenCount == 1 ? 0 : headTokenCount * V)
        var winOutBuf: MTLBuffer?

        if usePingPong && windows.count > 1 {
            // Queue window 1 into slot 1 immediately (window 0 is already prefetched or loaded into slot 0).
            let win1 = windows[1]
            slotPrefetch[1] = startHeadWindowPrefetch(
                rowStart: win1.rowStart, rowCount: win1.count, slotIndex: 1, waitForCB: nil)
        }

        for (w, win) in windows.enumerated() {
            let isFinalWindow = (w == windows.count - 1)
            let slotIdx = usePingPong ? (w % 2) : 0
            try autoreleasepool { () throws -> Void in
                let headWin: GGMLHeadWindowBuffer
                if let pf = slotPrefetch[slotIdx] {
                    slotPrefetch[slotIdx] = nil
                    headWin = try pf.wait()
                } else {
                    let slot = streamedHeadSlots[slotIdx]
                    headWin = try container.loadHeadWindow(
                        rowStart: win.rowStart, rowCount: win.count,
                        into: slot.buffer, region: slot.region,
                        uncached: configuration.bypassesFileCache)
                }

                if headTokenCount == 1 {
                    if usePingPong {
                        let cmd = try commitNonBlockingPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodeHeadSlice(
                                encoder: encoder,
                                headWindow: headWin,
                                inputByteOffset: headInputByteOffset,
                                output: outLogitsBuf,
                                outputByteOffset: win.rowStart * MemoryLayout<Float>.stride,
                                batchSize: 1)
                            if isFinalWindow && runGPUArgmax {
                                encodeArgmax(
                                    encoder: encoder,
                                    logits: outLogitsBuf,
                                    count: V,
                                    inputElemOffset: 0)
                            }
                        }
                        inFlightCBs.append(cmd)
                        if w + 2 < windows.count {
                            let lookaheadWin = windows[w + 2]
                            slotPrefetch[slotIdx] = startHeadWindowPrefetch(
                                rowStart: lookaheadWin.rowStart, rowCount: lookaheadWin.count,
                                slotIndex: slotIdx, waitForCB: cmd)
                        }
                    } else {
                        try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodeHeadSlice(
                                encoder: encoder,
                                headWindow: headWin,
                                inputByteOffset: headInputByteOffset,
                                output: outLogitsBuf,
                                outputByteOffset: win.rowStart * MemoryLayout<Float>.stride,
                                batchSize: 1)
                            if isFinalWindow && runGPUArgmax {
                                encodeArgmax(
                                    encoder: encoder,
                                    logits: outLogitsBuf,
                                    count: V,
                                    inputElemOffset: 0)
                            }
                        }
                    }
                } else {
                    let needed = headTokenCount * win.count * MemoryLayout<Float>.stride
                    if winOutBuf == nil || winOutBuf!.length < needed {
                        winOutBuf = try Self.makeBuffer(
                            device: device, byteCount: needed,
                            label: "minirun.v41ggml.head_window_out")
                    }
                    let outBuf = winOutBuf!
                    try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        try encodeHeadSlice(
                            encoder: encoder,
                            headWindow: headWin,
                            inputByteOffset: headInputByteOffset,
                            output: outBuf,
                            outputByteOffset: 0,
                            batchSize: headTokenCount)
                    }
                    if usePingPong, w + 2 < windows.count {
                        let lookaheadWin = windows[w + 2]
                        slotPrefetch[slotIdx] = startHeadWindowPrefetch(
                            rowStart: lookaheadWin.rowStart, rowCount: lookaheadWin.count,
                            slotIndex: slotIdx, waitForCB: nil)
                    }
                    let slice = readFloatBuffer(outBuf, count: headTokenCount * win.count)
                    for t in 0..<headTokenCount {
                        let srcBase = t * win.count
                        let dstBase = t * V + win.rowStart
                        for r in 0..<win.count {
                            assembled[dstBase + r] = slice[srcBase + r]
                        }
                    }
                }
            }
        }

        if !inFlightCBs.isEmpty {
            var firstError: Error? = nil
            for cmd in inFlightCBs {
                cmd.waitUntilCompleted()
                if firstError == nil, let err = cmd.error {
                    firstError = DeepSeekV41GGMLPassError.commandBufferFailed(
                        err.localizedDescription)
                }
            }
            inFlightCBs.removeAll(keepingCapacity: false)
            if let err = firstError { throw err }
        }

        if headTokenCount == 1 {
            return copyLogitsToHost ? readFloatBuffer(outLogitsBuf, count: V) : []
        }
        return assembled
    }

    // MARK: - Embedding -> HC

    private struct PreparedEmbedding {
        let embRows: GGMLEmbeddingRowsBuffer
        let seqIdxBuf: MTLBuffer?
        let hostDequantBuf: MTLBuffer?
    }

    private func prepareEmbedding(tokens: [Int]) throws -> PreparedEmbedding {
        let T = tokens.count
        let D = config.hiddenSize
        let embRows = try container.loadEmbeddingRows(tokens, device: device)
        switch embRows.ggmlType {
        case .q5_k, .f32, .bf16:
            return PreparedEmbedding(embRows: embRows, seqIdxBuf: nil, hostDequantBuf: nil)
        case .q8_0, .iq4_nl:
            let seqIdx = try Self.makeUInt32Buffer(
                device: device, values: (0..<UInt32(T)).map { $0 },
                label: "minirun.v41ggml.emb_idx")
            return PreparedEmbedding(embRows: embRows, seqIdxBuf: seqIdx, hostDequantBuf: nil)
        default:
            // Generic fallback for any other quantized embedding type (e.g. Q6_K, Q4_K).
            let buf = try Self.makeBuffer(
                device: device,
                byteCount: T * D * MemoryLayout<Float>.stride,
                label: "minirun.v41ggml.emb_dequant")
            let rawPtr = embRows.buffer.contents()
            let dstPtr = buf.contents().bindMemory(to: Float.self, capacity: T * D)
            for t in 0..<T {
                let slice = UnsafeRawBufferPointer(
                    start: rawPtr.advanced(by: t * embRows.rowBytes), count: embRows.rowBytes)
                let row = try GGMLQuantReference.dequantizeRow(
                    type: embRows.ggmlType, bytes: slice, cols: D)
                for d in 0..<D { dstPtr[t * D + d] = Float(row[d]) }
            }
            return PreparedEmbedding(embRows: embRows, seqIdxBuf: nil, hostDequantBuf: buf)
        }
    }

    private func encodeEmbeddingToHC(
        encoder: MTLComputeCommandEncoder,
        prepared: PreparedEmbedding,
        tokens T: Int,
        dstHidden: MTLBuffer
    ) throws {
        let c = config
        let D = c.hiddenSize
        let hc = c.hyperConnectionMultiplicity
        let embRows = prepared.embRows

        switch embRows.ggmlType {
        case .q5_k:
            var p: EmbedParamsTuple = (
                0, UInt32(T), UInt32(D), UInt32(hc), 0, UInt32(embRows.rowBytes), 0
            )
            encoder.setComputePipelineState(activePipelines.embedQ5KToHC)
            encoder.setBuffer(embRows.buffer, offset: 0, index: 0)
            encoder.setBuffer(dstHidden, offset: 0, index: 1)
            encoder.setBytes(&p, length: MemoryLayout<EmbedParamsTuple>.stride, index: 2)
            encoder.dispatchThreadgroups(
                MTLSize(width: T * (D / 256), height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        case .f32, .bf16:
            var p: EmbedParamsTuple = (
                0, UInt32(T), UInt32(D), UInt32(hc),
                embRows.ggmlType == .bf16 ? 1 : 0, UInt32(embRows.rowBytes), 0
            )
            encoder.setComputePipelineState(activePipelines.embedDenseToHC)
            encoder.setBuffer(embRows.buffer, offset: 0, index: 0)
            encoder.setBuffer(dstHidden, offset: 0, index: 1)
            encoder.setBytes(&p, length: MemoryLayout<EmbedParamsTuple>.stride, index: 2)
            dispatch1D(encoder: encoder, count: T * hc * D)

        case .q8_0, .iq4_nl:
            let seqIdx = prepared.seqIdxBuf!
            try activeQuantKernels.encodeGatherRows(
                encoder: encoder,
                type: embRows.ggmlType,
                table: embRows.buffer,
                rowIndices: seqIdx,
                output: activeWorkspace.cur,
                numRows: T,
                cols: D,
                outputType: .f32)
            barrier(encoder)
            var p: EmbedParamsTuple = (
                0, UInt32(T), UInt32(D), UInt32(hc), 0, UInt32(D * 4), 0
            )
            encoder.setComputePipelineState(activePipelines.embedDenseToHC)
            encoder.setBuffer(activeWorkspace.cur, offset: 0, index: 0)
            encoder.setBuffer(dstHidden, offset: 0, index: 1)
            encoder.setBytes(&p, length: MemoryLayout<EmbedParamsTuple>.stride, index: 2)
            dispatch1D(encoder: encoder, count: T * hc * D)

        default:
            let hostBuf = prepared.hostDequantBuf!
            var p: EmbedParamsTuple = (
                0, UInt32(T), UInt32(D), UInt32(hc), 0, UInt32(D * 4), 0
            )
            encoder.setComputePipelineState(activePipelines.embedDenseToHC)
            encoder.setBuffer(hostBuf, offset: 0, index: 0)
            encoder.setBuffer(dstHidden, offset: 0, index: 1)
            encoder.setBytes(&p, length: MemoryLayout<EmbedParamsTuple>.stride, index: 2)
            dispatch1D(encoder: encoder, count: T * hc * D)
        }
    }

    // MARK: - Split MNRNENG1 v3 IQ4_NL Engram Injection

    private struct PreloadedEngram: @unchecked Sendable {
        let paged: GGMLEngramPagesBuffer?
        let packed: GGMLEngramRowsBuffer?
        let rowCount: Int
    }

    private static func preloadEngramSync(
        layer il: Int,
        tokens: [Int],
        startPos: Int,
        prevTokens: [Int],
        config c: DeepSeekV41Config,
        container: DeepSeekV41GGMLContainer,
        device: MTLDevice,
        engramTokenMap: DeepSeekV41GGMLEngramTokenMap?
    ) throws -> PreloadedEngram {
        guard let tokenMap = engramTokenMap,
            let slice = container.engramSlices[il],
            let layout = container.engramLayouts[il]
        else {
            throw DeepSeekV41Error.engram("layer \(il) missing split Engram layout or token map")
        }
        let localRows = DeepSeekV41GGMLReference.engramLocalRows(
            tokens: tokens,
            startPos: startPos,
            prevTokens: prevTokens,
            slice: slice,
            tokenMap: tokenMap,
            ngramSize: c.engramMaximumNGramSize,
            headsPerNgram: c.engramHeadCount)

        if layout.ggmlType == .iq4_nl || layout.ggmlType == .q8_0 {
            let pages = try container.loadEngramPagesBuffer(layer: il, forRows: localRows, device: device)
            return PreloadedEngram(paged: pages, packed: nil, rowCount: localRows.count)
        } else {
            let packed = try container.loadEngramRowsBuffer(layer: il, rows: localRows, device: device)
            return PreloadedEngram(paged: nil, packed: packed, rowCount: localRows.count)
        }
    }

    private func preloadEngram(
        layer il: Int,
        tokens: [Int],
        startPos: Int,
        prevTokens: [Int]
    ) throws -> PreloadedEngram {
        try Self.preloadEngramSync(
            layer: il,
            tokens: tokens,
            startPos: startPos,
            prevTokens: prevTokens,
            config: config,
            container: container,
            device: device,
            engramTokenMap: engramTokenMap)
    }

    private func startEngramPrefetch(
        layer il: Int,
        tokens: [Int],
        startPos: Int,
        prevTokens: [Int]
    ) -> PrefetchHandle<PreloadedEngram> {
        let c = self.config
        let container = self.container
        let device = self.device
        let tokenMap = self.engramTokenMap
        return PrefetchHandle(queue: engramPrefetchQueue) { isCancelled in
            if isCancelled() { return nil }
            let preloaded = try Self.preloadEngramSync(
                layer: il,
                tokens: tokens,
                startPos: startPos,
                prevTokens: prevTokens,
                config: c,
                container: container,
                device: device,
                engramTokenMap: tokenMap)
            if isCancelled() { return nil }
            return preloaded
        }
    }

    private func startStepEngramPrefetches(
        tokens: [Int],
        startPos: Int,
        prevTokens: [Int],
        layerCount: Int
    ) -> [Int: PrefetchHandle<PreloadedEngram>] {
        guard configuration.enableAsyncEngramPrefetch, !config.engramLayerIDs.isEmpty else {
            return [:]
        }
        var handles = [Int: PrefetchHandle<PreloadedEngram>]()
        for engLayer in config.engramLayerIDs where engLayer > 0 && engLayer < layerCount {
            handles[engLayer] = startEngramPrefetch(
                layer: engLayer, tokens: tokens, startPos: startPos, prevTokens: prevTokens)
        }
        return handles
    }

    private func consumeOrPreloadEngram(
        layer il: Int,
        prefetches: inout [Int: PrefetchHandle<PreloadedEngram>],
        tokens: [Int],
        startPos: Int,
        prevTokens: [Int]
    ) throws -> PreloadedEngram {
        if let pf = prefetches.removeValue(forKey: il) {
            let loaded = try pf.wait()
            lastForwardAsyncEngramPrefetchCount += 1
            return loaded
        }
        return try preloadEngram(
            layer: il, tokens: tokens, startPos: startPos, prevTokens: prevTokens)
    }

    /// The row gather touches nothing the step before wrote, so it runs beside it; `hidden` is
    /// first read two barriers later.
    private func encodeEngram(
        encoder: MTLComputeCommandEncoder,
        hidden: MTLBuffer,
        preloaded: PreloadedEngram,
        tokens T: Int,
        weights: EngramWeights
    ) throws {
        let c = config
        let D = c.hiddenSize
        let hc = c.hyperConnectionMultiplicity

        if let pages = preloaded.paged {
            try activeQuantKernels.encodeGatherRows(
                encoder: encoder,
                type: pages.ggmlType,
                table: pages.pagesBuffer,
                rowIndices: pages.rowIndicesBuffer,
                output: activeWorkspace.engramRows,
                numRows: preloaded.rowCount,
                cols: pages.rowValues,
                outputType: .f32,
                pageBytes: pages.pageBytes,
                rowsPerPage: pages.rowsPerPage)
        } else if let packedRows = preloaded.packed {
            var ep: EmbedParamsTuple = (
                0, UInt32(preloaded.rowCount), UInt32(packedRows.rowValues), 1,
                packedRows.ggmlType == .bf16 ? 1 : 0, UInt32(packedRows.rowBytes), 0
            )
            encoder.setComputePipelineState(activePipelines.embedDenseToHC)
            encoder.setBuffer(packedRows.buffer, offset: 0, index: 0)
            encoder.setBuffer(activeWorkspace.engramRows, offset: 0, index: 1)
            encoder.setBytes(&ep, length: MemoryLayout<EmbedParamsTuple>.stride, index: 2)
            dispatch1D(encoder: encoder, count: preloaded.rowCount * packedRows.rowValues)
        }

        barrier(encoder)
        try encodeLinear(
            encoder: encoder,
            weight: weights.kv,
            input: activeWorkspace.engramRows,
            output: activeWorkspace.engramKV,
            batchSize: T)

        barrier(encoder)
        var gp: EngramParamsTuple = (
            UInt64(weights.gate.byteOffset),
            UInt32(T), UInt32(D), UInt32(hc),
            weights.gate.ggmlType == .bf16 ? 1 : 0,
            c.rmsNormEpsilon, 0
        )
        encoder.setComputePipelineState(activePipelines.engramGateAdd)
        encoder.setBuffer(hidden, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.engramKV, offset: 0, index: 1)
        encoder.setBuffer(weights.gate.buffer, offset: 0, index: 2)
        encoder.setBytes(&gp, length: MemoryLayout<EngramParamsTuple>.stride, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: T * hc, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    // MARK: - Attention + MoE Prep (HC Attn -> CSA2/MLA -> HC Post -> HC FFN -> Router + Shared)

    /// The first dispatches of a layer: its stream collapsed for the attention and normed. Begins
    /// with a barrier.
    private func encodeAttentionInput(
        encoder: MTLComputeCommandEncoder,
        layer: LayerWeights,
        tokens T: Int,
        hiddenIsA: Bool
    ) throws {
        let hiddenIn = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
        try encodeHCMixes(
            encoder: encoder, hidden: hiddenIn, weights: layer.hcAttn,
            preOut: activeWorkspace.attnPre, tokens: T)
        encodeHCPre(
            encoder: encoder, hidden: hiddenIn, preMix: activeWorkspace.prePrev,
            output: activeWorkspace.cur, tokens: T, useCopy0: layer.index == 0)
        barrier(encoder)
        encodeRMSNorm(
            encoder: encoder, input: activeWorkspace.cur, weight: layer.attn.norm,
            output: activeWorkspace.normed, numRows: T, cols: config.hiddenSize,
            eps: config.rmsNormEpsilon)
    }

    /// The layer's router on its stream as the attention finds it, for the ranked guess in
    /// `ranked`. Follows ``encodeAttentionInput(encoder:layer:tokens:hiddenIsA:)`` in its encoder,
    /// beside its last dispatch, and leaves alone what the attention reads: its scratch is what
    /// the layer writes afresh after the attention.
    private func encodeExpertGuess(
        encoder: MTLComputeCommandEncoder,
        layer: LayerWeights,
        hiddenIsA: Bool,
        ranked: MTLBuffer
    ) throws {
        let c = config
        encodeHCPre(
            encoder: encoder, hidden: hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB,
            preMix: activeWorkspace.attnPre, output: activeWorkspace.branchOut,
            tokens: 1, useCopy0: false)
        barrier(encoder)
        encodeRMSNorm(
            encoder: encoder, input: activeWorkspace.branchOut, weight: layer.moe.norm,
            output: activeWorkspace.routedDown, numRows: 1, cols: c.hiddenSize, eps: c.rmsNormEpsilon)
        barrier(encoder)
        try encodeLinear(
            encoder: encoder, weight: layer.moe.router,
            input: activeWorkspace.routedDown, output: activeWorkspace.routerLogits, batchSize: 1)
        encodeRouteTopK(
            encoder: encoder, moe: layer.moe, logitsByteOffset: 0,
            topK: Configuration.rankedExpertGuesses(
                expertsPerToken: c.expertsPerToken, expertCount: c.routedExpertCount),
            experts: ranked, weights: activeWorkspace.routedDown)
    }

    /// `inputEncoded`: ``encodeAttentionInput(encoder:layer:tokens:hiddenIsA:)`` already ran.
    private func encodeLayerNonIndexerFrontAndMoEPrep(
        encoder: MTLComputeCommandEncoder,
        layer: LayerWeights,
        tokens T: Int,
        startPos: Int,
        ratio: Int,
        isKVSource: Bool,
        nComp: Int,
        plainRoPE: MTLBuffer,
        compRoPE: MTLBuffer,
        hiddenIsA: Bool,
        inputEncoded: Bool = false,
        activeKVSourceLayer: Int?,
        activeCompIndices: (idxs: MTLBuffer, offs: MTLBuffer, counts: MTLBuffer)?,
        includeSharedExpert: Bool = true
    ) throws -> KVSourceState? {
        let c = config
        let il = layer.index
        let D = c.hiddenSize
        let H = c.numberOfAttentionHeads
        let Dh = c.attentionHeadDimension
        let Dr = c.ropeHeadDimension
        let ropeBuf = ratio == 0 ? plainRoPE : compRoPE
        let kqScale = Float(1.0 / Double(Dh).squareRoot())
        let eps = c.rmsNormEpsilon
        let histLen = Swift.min(startPos, c.slidingWindow - 1)
        let basePos = startPos - histLen
        let ringBuf = windowRings[il]!
        let hiddenIn = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
        let hiddenAfterAttn = hiddenIsA ? activeWorkspace.hiddenB : activeWorkspace.hiddenA
        var flipPending: KVSourceState? = nil

        if !inputEncoded {
            try encodeAttentionInput(encoder: encoder, layer: layer, tokens: T, hiddenIsA: hiddenIsA)
        }

        try encodeQKVAndWindow(
            encoder: encoder, attn: layer.attn, ring: ringBuf,
            ropeBuf: ropeBuf, tokens: T, startPos: startPos,
            histLen: histLen, eps: eps)

        if ratio > 0, isKVSource, let compW = layer.attn.compressor, let kvState = kvSourceStates[il] {
            let didWritePending = try encodeCompressorAndKVUpdate(
                encoder: encoder, compW: compW, state: kvState,
                ropeBuf: ropeBuf, tokens: T, startPos: startPos,
                ratio: ratio, eps: eps)
            if didWritePending { flipPending = kvState }
        }

        let hasComp = (ratio > 0 && nComp > 0 && activeCompIndices != nil)
        let compKVBuf: MTLBuffer
        if hasComp, let kvSrc = (isKVSource ? il : activeKVSourceLayer),
            let st = kvSourceStates[kvSrc]
        {
            compKVBuf = st.compKVCache
        } else {
            compKVBuf = activeWorkspace.windowKeys
        }

        encodeCSA2Attention(
            encoder: encoder, attn: layer.attn, compKeys: compKVBuf,
            compIndices: hasComp ? activeCompIndices : nil,
            tokens: T, startPos: startPos, basePos: basePos,
            kqScale: kqScale)
        barrier(encoder)
        encodeRoPETail(
            encoder: encoder, data: activeWorkspace.attnOut, freqs: ropeBuf,
            tokens: T, heads: H, vecDim: Dh, ropeDim: Dr,
            startPos: startPos, posStride: 1, inverse: true)
        try encodeGroupedOutput(encoder: encoder, attn: layer.attn, tokens: T)

        encodeHCPost(
            encoder: encoder, branch: activeWorkspace.branchOut,
            residual: hiddenIn, hiddenOut: hiddenAfterAttn, tokens: T)

        try encodeHCMixes(
            encoder: encoder, hidden: hiddenAfterAttn, weights: layer.hcFfn,
            preOut: activeWorkspace.prePrev, tokens: T)
        encodeHCPre(
            encoder: encoder, hidden: hiddenAfterAttn, preMix: activeWorkspace.attnPre,
            output: activeWorkspace.cur, tokens: T, useCopy0: false)
        barrier(encoder)
        encodeRMSNorm(
            encoder: encoder, input: activeWorkspace.cur, weight: layer.moe.norm,
            output: activeWorkspace.normed, numRows: T, cols: D, eps: eps)

        // The router and the shared expert only share their input.
        barrier(encoder)
        try encodeLinear(
            encoder: encoder, weight: layer.moe.router,
            input: activeWorkspace.normed, output: activeWorkspace.routerLogits, batchSize: T)
        if includeSharedExpert {
            try encodeSharedExpert(encoder: encoder, moe: layer.moe, tokens: T)
        }

        return flipPending
    }

    /// `inputEncoded`: ``encodeAttentionInput(encoder:layer:tokens:hiddenIsA:)`` already ran.
    private func encodeLayerIndexerPhase1(
        encoder: MTLComputeCommandEncoder,
        layer: LayerWeights,
        scoresBuf: MTLBuffer,
        tokens T: Int,
        startPos: Int,
        ratio: Int,
        isKVSource: Bool,
        nComp: Int,
        plainRoPE: MTLBuffer,
        compRoPE: MTLBuffer,
        hiddenIsA: Bool,
        inputEncoded: Bool = false,
        activeKVSourceLayer: Int?
    ) throws -> (kvFlip: KVSourceState?, kvState: KVSourceState) {
        let c = config
        let il = layer.index
        let Dr = c.ropeHeadDimension
        let idxH = c.indexHeadCount
        let idxD = c.indexHeadDimension
        let ropeBuf = ratio == 0 ? plainRoPE : compRoPE
        let eps = c.rmsNormEpsilon
        let histLen = Swift.min(startPos, c.slidingWindow - 1)
        let ringBuf = windowRings[il]!

        guard let idxQW = layer.attn.indexerQuery else {
            throw DeepSeekV41Error.configuration("layer \(il) is an index source without indexer query weights")
        }
        let kvSrcLayer = isKVSource ? il : activeKVSourceLayer
        guard let resolvedKVSrc = kvSrcLayer, let kvState = kvSourceStates[resolvedKVSrc] else {
            throw DeepSeekV41Error.configuration("layer \(il) has no active KV source")
        }

        var flipPending: KVSourceState? = nil

        if !inputEncoded {
            try encodeAttentionInput(encoder: encoder, layer: layer, tokens: T, hiddenIsA: hiddenIsA)
        }

        try encodeQKVAndWindow(
            encoder: encoder, attn: layer.attn, ring: ringBuf,
            ropeBuf: ropeBuf, tokens: T, startPos: startPos,
            histLen: histLen, eps: eps)

        if isKVSource, let compW = layer.attn.compressor {
            let didWritePending = try encodeCompressorAndKVUpdate(
                encoder: encoder, compW: compW, state: kvState,
                ropeBuf: ropeBuf, tokens: T, startPos: startPos,
                ratio: ratio, eps: eps)
            if didWritePending { flipPending = kvState }
        }

        // Indexer Q = rope(qr @ idxQB^T), Indexer W = (normed @ idxProj^T) / sqrt(idxD * idxH).
        // Both start beside the last writes of the ring and the compressed caches.
        try encodeLinear(
            encoder: encoder, weight: idxQW.idxQB,
            input: activeWorkspace.qr, output: activeWorkspace.idxQ, batchSize: T)
        try encodeLinear(
            encoder: encoder, weight: idxQW.idxProj,
            input: activeWorkspace.normed, output: activeWorkspace.idxW, batchSize: T)

        barrier(encoder)
        encodeRoPETail(
            encoder: encoder, data: activeWorkspace.idxQ, freqs: ropeBuf,
            tokens: T, heads: idxH, vecDim: idxD, ropeDim: Dr,
            startPos: startPos, posStride: 1, inverse: false)
        let iwScale = Float(1.0 / Double(idxD * idxH).squareRoot())
        var sp: IndexerParamsTuple = (
            UInt32(T), UInt32(startPos), UInt32(ratio), UInt32(nComp),
            UInt32(idxH), UInt32(idxD), iwScale, UInt32(T * idxH)
        )
        encoder.setComputePipelineState(activePipelines.scaleInPlace)
        encoder.setBuffer(activeWorkspace.idxW, offset: 0, index: 0)
        encoder.setBytes(&sp, length: MemoryLayout<IndexerParamsTuple>.stride, index: 1)
        dispatch1D(encoder: encoder, count: T * idxH)

        barrier(encoder)
        encoder.setComputePipelineState(activePipelines.indexerScore)
        encoder.setBuffer(activeWorkspace.idxQ, offset: 0, index: 0)
        encoder.setBuffer(kvState.indexKCache, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.idxW, offset: 0, index: 2)
        encoder.setBuffer(scoresBuf, offset: 0, index: 3)
        encoder.setBytes(&sp, length: MemoryLayout<IndexerParamsTuple>.stride, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: (nComp + 3) / 4, height: T, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))

        return (flipPending, kvState)
    }

    /// Encodes native GPU sparse-indexer top-K selection (plus Level-1 candidate block
    /// selection when `il == config.candidateSourceLayer` and Level-2 candidate masking
    /// when `il > config.candidateSourceLayer`) directly on the active encoder with
    /// 0 CPU syncs and 0 transient `MTLBuffer` allocations. Begins with a barrier.
    private func encodeGPUIndexerSelect(
        encoder: MTLComputeCommandEncoder,
        layer il: Int,
        state: GPUIndexerState,
        startPos: Int,
        ratio: Int,
        nComp: Int,
        candidateNComp: inout Int
    ) throws {
        let c = config
        let isIndexSource = c.indexSourceLayers.contains(il)
        let isCandidateSource = (il == c.candidateSourceLayer)
        let usesCandidate = (c.candidateSourceLayer >= 0 && il > c.candidateSourceLayer && isIndexSource)

        if usesCandidate {
            guard candidateNComp == nComp else {
                throw DeepSeekV41Error.configuration(
                    "layer \(il) missing compatible candidate blocks from candidate source")
            }
        }

        let nVis = (startPos + 1) / ratio
        let bs = Swift.max(1, c.candidateBlockSize)
        let nBlk = (nComp + bs - 1) / bs
        var p: IndexerSelectParamsTuple = (
            UInt32(nComp),
            UInt32(nVis),
            UInt32(c.indexTopK),
            UInt32(bs),
            UInt32(nBlk),
            UInt32(c.candidateTopKBlocks),
            usesCandidate ? 1 : 0,
            0
        )

        barrier(encoder)
        if isCandidateSource {
            encoder.setComputePipelineState(activePipelines.indexerCandBMax)
            encoder.setBuffer(state.scoresBuf, offset: 0, index: 0)
            encoder.setBuffer(state.candBMaxBuf, offset: 0, index: 1)
            encoder.setBytes(&p, length: MemoryLayout<IndexerSelectParamsTuple>.stride, index: 2)
            dispatch1D(encoder: encoder, count: nBlk)

            barrier(encoder)
            encoder.setComputePipelineState(activePipelines.indexerCandSelect)
            encoder.setBuffer(state.candBMaxBuf, offset: 0, index: 0)
            encoder.setBuffer(state.candBlockMaskBuf, offset: 0, index: 1)
            encoder.setBytes(&p, length: MemoryLayout<IndexerSelectParamsTuple>.stride, index: 2)
            encoder.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            candidateNComp = nComp
            barrier(encoder)
        }

        encoder.setComputePipelineState(activePipelines.indexerTopKSelect)
        encoder.setBuffer(state.scoresBuf, offset: 0, index: 0)
        encoder.setBuffer(state.candBlockMaskBuf, offset: 0, index: 1)
        encoder.setBuffer(state.compIdxsBuf, offset: 0, index: 2)
        encoder.setBuffer(state.compOffsBuf, offset: 0, index: 3)
        encoder.setBuffer(state.compCountsBuf, offset: 0, index: 4)
        encoder.setBytes(&p, length: MemoryLayout<IndexerSelectParamsTuple>.stride, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Begins with a barrier.
    private func encodeArgmax(
        encoder: MTLComputeCommandEncoder,
        logits: MTLBuffer,
        count: Int,
        inputElemOffset: Int
    ) {
        let numGroups = Swift.max(1, Swift.min(Workspace.argmaxMaxGroups, (count + 255) / 256))
        var p: ArgmaxParamsTuple = (
            UInt32(count),
            UInt32(numGroups),
            UInt32(inputElemOffset),
            0
        )
        barrier(encoder)
        encoder.setComputePipelineState(activePipelines.argmaxStage1)
        encoder.setBuffer(logits, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.argmaxPartialVals, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.argmaxPartialIdxs, offset: 0, index: 2)
        encoder.setBytes(&p, length: MemoryLayout<ArgmaxParamsTuple>.stride, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: numGroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        barrier(encoder)
        encoder.setComputePipelineState(activePipelines.argmaxStage2)
        encoder.setBuffer(activeWorkspace.argmaxPartialVals, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.argmaxPartialIdxs, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.argmaxResult, offset: 0, index: 2)
        encoder.setBytes(&p, length: MemoryLayout<ArgmaxParamsTuple>.stride, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func readArgmaxResult() -> (index: Int, value: Float) {
        autoreleasepool { () -> (index: Int, value: Float) in
            let ptr = activeWorkspace.argmaxResult.contents().bindMemory(to: UInt32.self, capacity: 2)
            let idx = Int(ptr[0])
            let val = Float(bitPattern: ptr[1])
            return (idx, val)
        }
    }

    private func buildIndexerSelectionBuffers(
        layer il: Int,
        scoresBuf: MTLBuffer,
        tokens T: Int,
        startPos: Int,
        ratio: Int,
        nComp: Int,
        candidateBlocks: inout [[Bool]]?,
        candidateNComp: inout Int
    ) throws -> (selected: [[Int]], selection: (idxs: MTLBuffer, offs: MTLBuffer, counts: MTLBuffer)) {
        let c = config
        let isIndexSource = c.indexSourceLayers.contains(il)
        let isCandidateSource = (il == c.candidateSourceLayer)
        let usesCandidate = (c.candidateSourceLayer >= 0 && il > c.candidateSourceLayer && isIndexSource)

        let rawScores = readFloatBuffer(scoresBuf, count: T * nComp)
        let bs = c.candidateBlockSize
        let nBlk = (nComp + bs - 1) / bs
        if isCandidateSource {
            let kBlk = Swift.min(c.candidateTopKBlocks, nBlk)
            var masks = [[Bool]]()
            masks.reserveCapacity(T)
            for t in 0..<T {
                let rowBase = t * nComp
                let nVis = (startPos + t + 1) / ratio
                var bmax = [Float](repeating: -.infinity, count: nBlk)
                for g in 0..<nComp {
                    let b = g / bs
                    let s = rawScores[rowBase + g]
                    if s > bmax[b] { bmax[b] = s }
                }
                if nVis > 0 {
                    let newestBlk = (nVis - 1) / bs
                    if newestBlk < nBlk && bmax[newestBlk].isFinite {
                        bmax[newestBlk] += 1e30
                    }
                }
                let chosenBlocks = Self.topKIndicesFloat(bmax, count: kBlk)
                var mask = [Bool](repeating: false, count: nComp)
                for b in chosenBlocks where bmax[b] > -.infinity {
                    let gStart = b * bs
                    let gEnd = Swift.min(gStart + bs, nComp)
                    for g in gStart..<gEnd { mask[g] = true }
                }
                masks.append(mask)
            }
            candidateBlocks = masks
            candidateNComp = nComp
        }

        let kSel = Swift.min(c.indexTopK, nComp)
        var selectedPerToken = [[Int]]()
        selectedPerToken.reserveCapacity(T)
        var flatIdxs: [UInt32] = []
        var offs: [UInt32] = []
        var counts: [UInt32] = []
        offs.reserveCapacity(T)
        counts.reserveCapacity(T)

        for t in 0..<T {
            let rowBase = t * nComp
            let nVis = (startPos + t + 1) / ratio
            var row = Array(rawScores[rowBase..<(rowBase + nComp)])
            if usesCandidate {
                guard let masks = candidateBlocks, candidateNComp == nComp, masks.count == T else {
                    throw DeepSeekV41Error.configuration(
                        "layer \(il) missing compatible candidate blocks from candidate source")
                }
                for g in 0..<nComp where !masks[t][g] {
                    row[g] = -.infinity
                }
            }
            let top = Self.topKIndicesFloat(row, count: kSel)
                .filter { $0 < nVis && row[$0] > -.infinity }
                .sorted()
            selectedPerToken.append(top)
            offs.append(UInt32(flatIdxs.count))
            counts.append(UInt32(top.count))
            for g in top { flatIdxs.append(UInt32(g)) }
        }

        let idxsBuf = try Self.makeUInt32Buffer(
            device: device, values: flatIdxs, label: "minirun.v41ggml.comp_idxs")
        let offsBuf = try Self.makeUInt32Buffer(
            device: device, values: offs, label: "minirun.v41ggml.comp_offs")
        let countsBuf = try Self.makeUInt32Buffer(
            device: device, values: counts, label: "minirun.v41ggml.comp_counts")
        return (selectedPerToken, (idxs: idxsBuf, offs: offsBuf, counts: countsBuf))
    }

    private func encodeLayerIndexerPhase2AndMoEPrep(
        encoder: MTLComputeCommandEncoder,
        layer: LayerWeights,
        kvState: KVSourceState,
        compSelection: (idxs: MTLBuffer, offs: MTLBuffer, counts: MTLBuffer),
        tokens T: Int,
        startPos: Int,
        ratio: Int,
        plainRoPE: MTLBuffer,
        compRoPE: MTLBuffer,
        hiddenIsA: Bool,
        includeSharedExpert: Bool = true
    ) throws {
        let c = config
        let D = c.hiddenSize
        let H = c.numberOfAttentionHeads
        let Dh = c.attentionHeadDimension
        let Dr = c.ropeHeadDimension
        let ropeBuf = ratio == 0 ? plainRoPE : compRoPE
        let kqScale = Float(1.0 / Double(Dh).squareRoot())
        let eps = c.rmsNormEpsilon
        let histLen = Swift.min(startPos, c.slidingWindow - 1)
        let basePos = startPos - histLen
        let hiddenIn = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
        let hiddenAfterAttn = hiddenIsA ? activeWorkspace.hiddenB : activeWorkspace.hiddenA

        encodeCSA2Attention(
            encoder: encoder, attn: layer.attn, compKeys: kvState.compKVCache,
            compIndices: compSelection,
            tokens: T, startPos: startPos, basePos: basePos,
            kqScale: kqScale)
        barrier(encoder)
        encodeRoPETail(
            encoder: encoder, data: activeWorkspace.attnOut, freqs: ropeBuf,
            tokens: T, heads: H, vecDim: Dh, ropeDim: Dr,
            startPos: startPos, posStride: 1, inverse: true)
        try encodeGroupedOutput(encoder: encoder, attn: layer.attn, tokens: T)

        encodeHCPost(
            encoder: encoder, branch: activeWorkspace.branchOut,
            residual: hiddenIn, hiddenOut: hiddenAfterAttn, tokens: T)

        try encodeHCMixes(
            encoder: encoder, hidden: hiddenAfterAttn, weights: layer.hcFfn,
            preOut: activeWorkspace.prePrev, tokens: T)
        encodeHCPre(
            encoder: encoder, hidden: hiddenAfterAttn, preMix: activeWorkspace.attnPre,
            output: activeWorkspace.cur, tokens: T, useCopy0: false)
        barrier(encoder)
        encodeRMSNorm(
            encoder: encoder, input: activeWorkspace.cur, weight: layer.moe.norm,
            output: activeWorkspace.normed, numRows: T, cols: D, eps: eps)

        // The router and the shared expert only share their input.
        barrier(encoder)
        try encodeLinear(
            encoder: encoder, weight: layer.moe.router,
            input: activeWorkspace.normed, output: activeWorkspace.routerLogits, batchSize: T)
        if includeSharedExpert {
            try encodeSharedExpert(encoder: encoder, moe: layer.moe, tokens: T)
        }
    }

    private func runAttentionAndMoEPrep(
        layer: LayerWeights,
        tokens T: Int,
        startPos: Int,
        plainRoPE: MTLBuffer,
        compRoPE: MTLBuffer,
        hiddenIsA: inout Bool,
        activeKVSourceLayer: inout Int?,
        activeCompIndices: inout (idxs: MTLBuffer, offs: MTLBuffer, counts: MTLBuffer)?,
        candidateBlocks: inout [[Bool]]?,
        candidateNComp: inout Int,
        encodeSingleTokenRouteTopK: Bool = false
    ) throws -> [[Int]]? {
        let c = config
        let il = layer.index
        let ratio = try c.compressionRatio(block: il)
        let isKVSource = c.keyValueSourceLayers.contains(il)
        let isIndexSource = c.indexSourceLayers.contains(il)
        let nComp = ratio > 0 ? ((startPos + T) / ratio) : 0
        let needsIndexerRun = (ratio > 0 && isIndexSource && nComp > 0)

        if !needsIndexerRun {
            var flipPendingForKVSource: KVSourceState? = nil
            try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                flipPendingForKVSource = try encodeLayerNonIndexerFrontAndMoEPrep(
                    encoder: encoder,
                    layer: layer,
                    tokens: T,
                    startPos: startPos,
                    ratio: ratio,
                    isKVSource: isKVSource,
                    nComp: nComp,
                    plainRoPE: plainRoPE,
                    compRoPE: compRoPE,
                    hiddenIsA: hiddenIsA,
                    activeKVSourceLayer: activeKVSourceLayer,
                    activeCompIndices: activeCompIndices)
                if encodeSingleTokenRouteTopK {
                    encodeRouteTopK(encoder: encoder, moe: layer.moe, logitsByteOffset: 0)
                }
            }
            flipPendingForKVSource?.flipPending()
            if ratio > 0 && isKVSource { activeKVSourceLayer = il }
            hiddenIsA.toggle()
            return nil
        }

        // Indexer path (2 GPU passes with tiny [T, nComp] host readback for exact candidate + Top-K):
        let scoresBuf = try Self.makeBuffer(
            device: device,
            byteCount: Swift.max(16, T * nComp * MemoryLayout<Float>.stride),
            label: "minirun.v41ggml.idx_scores")

        var flipPendingForKVSource: KVSourceState? = nil
        var resolvedKVState: KVSourceState? = nil
        try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
            let res = try encodeLayerIndexerPhase1(
                encoder: encoder,
                layer: layer,
                scoresBuf: scoresBuf,
                tokens: T,
                startPos: startPos,
                ratio: ratio,
                isKVSource: isKVSource,
                nComp: nComp,
                plainRoPE: plainRoPE,
                compRoPE: compRoPE,
                hiddenIsA: hiddenIsA,
                activeKVSourceLayer: activeKVSourceLayer)
            flipPendingForKVSource = res.kvFlip
            resolvedKVState = res.kvState
        }

        flipPendingForKVSource?.flipPending()
        if isKVSource { activeKVSourceLayer = il }

        let (selectedPerToken, compSelection) = try buildIndexerSelectionBuffers(
            layer: il,
            scoresBuf: scoresBuf,
            tokens: T,
            startPos: startPos,
            ratio: ratio,
            nComp: nComp,
            candidateBlocks: &candidateBlocks,
            candidateNComp: &candidateNComp)
        activeCompIndices = compSelection

        try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
            try encodeLayerIndexerPhase2AndMoEPrep(
                encoder: encoder,
                layer: layer,
                kvState: resolvedKVState!,
                compSelection: compSelection,
                tokens: T,
                startPos: startPos,
                ratio: ratio,
                plainRoPE: plainRoPE,
                compRoPE: compRoPE,
                hiddenIsA: hiddenIsA)
            if encodeSingleTokenRouteTopK {
                encodeRouteTopK(encoder: encoder, moe: layer.moe, logitsByteOffset: 0)
            }
        }

        hiddenIsA.toggle()
        return selectedPerToken
    }

    // MARK: - Routed Experts + FFN HC Post

    private func runRoutedExpertsAndFFNPost(
        layer il: Int,
        tokens T: Int,
        isShortFollowUp: Bool,
        tokenIDs: [[Int]],
        tokenWeights: [[Float]],
        hiddenIsA: inout Bool
    ) throws {
        let hiddenIn = hiddenIsA ? activeWorkspace.hiddenA : activeWorkspace.hiddenB
        let hiddenOut = hiddenIsA ? activeWorkspace.hiddenB : activeWorkspace.hiddenA
        let plan = expertPool.planPrefillWaves(
            layer: il, tokenIDs: tokenIDs, preserveProtected: isShortFollowUp)
        let c = config
        let D = c.hiddenSize
        let K = c.expertsPerToken
        let f32 = MemoryLayout<Float>.stride

        // `routerLogits` holds `T * E` floats (`E >= K`), was read to the CPU and is dead until
        // the next layer: it takes the flat `[T, K]` weights.
        let weightsBuf = activeWorkspace.routerLogits
        guard weightsBuf.length >= T * K * f32 else {
            throw DeepSeekV41GGMLPassError.configuration(
                "routerLogits buffer (\(weightsBuf.length) B) smaller than T*K*4 (\(T * K * f32) B)")
        }
        var flatWeights = [Float]()
        flatWeights.reserveCapacity(T * K)
        for t in 0..<T {
            flatWeights.append(contentsOf: tokenWeights[t])
        }
        flatWeights.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
            guard let src = raw.baseAddress, raw.count > 0 else { return }
            memcpy(weightsBuf.contents(), src, raw.count)
        }

        if plan.useSingleLeaseFastPath {
            // Fast path: all experts fit in one lease without evicting warm `.protected`
            // experts -> ONE command buffer!
            let lease = try expertPool.acquire(
                layer: il,
                experts: plan.rankedExperts,
                preserveProtected: plan.preserveProtected)
            defer { lease.complete() }
            try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                lease.completeOnCommandBuffer(cmd)
            }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                func encodeReduce(_ t: Int) {
                    encodeRoutedReduce(
                        encoder: encoder, dstElemOffset: t * D, downs: activeWorkspace.routedDown,
                        downsByteOffset: 0, weights: weightsBuf, weightsByteOffset: t * K * f32)
                }
                for t in 0..<T {
                    let rows = tokenIDs[t].enumerated().map { (k, expert) in
                        RoutedExpertRow(
                            expert: expert, inputByteOffset: t * D * f32,
                            output: activeWorkspace.routedDown, outputByteOffset: k * D * f32)
                    }
                    // A token's sum waits for its `down`, and must be done before the next one's.
                    try encodeRoutedExpertRows(encoder: encoder, lease: lease, rows: rows[...]) {
                        if t > 0 { encodeReduce(t - 1) }
                    }
                }
                barrier(encoder)
                encodeReduce(T - 1)
                encodeHCPost(
                    encoder: encoder, branch: activeWorkspace.branchOut,
                    residual: hiddenIn, hiddenOut: hiddenOut, tokens: T)
            }
            if !plan.preserveProtected && T > 1 {
                expertPool.seedPrefillResidency(
                    layer: il,
                    rankedExperts: plan.rankedExperts,
                    multiHitCount: plan.seedPromoteCount)
            }
            hiddenIsA.toggle()
            return
        }

        // Expert-grouped waves for tight-SLRU prefill or protected short follow-up turns:
        // zero transient Metal allocations: reuses already-allocated dead workspace
        // scratch buffers for per-token `[K, D]` expert outputs, then fuses exact `k = 0 ..< K`
        // reduction + `encodeHCPost` in the closing wave CB for literal 0 bit diffs.
        let tokenDownBytes = K * D * f32

        // Partition dead workspace scratch buffers (none read by `encodeHCPost` or
        // wave matvecs) into contiguous `K * D * f32` per-token output slots.
        // `routedDown` alone guarantees >= 1 slot even on degenerate synthetic shapes.
        let deadScratchPool: [MTLBuffer] = [
            activeWorkspace.q,
            activeWorkspace.attnOut,
            activeWorkspace.attnOutGTD,
            activeWorkspace.sharedGate,
            activeWorkspace.sharedUp,
            activeWorkspace.sharedMid,
            activeWorkspace.oaGTD,
            activeWorkspace.oaTGD,
            activeWorkspace.routedDown,
        ]
        var tokenSlots: [(buffer: MTLBuffer, baseByteOffset: Int)] = []
        tokenSlots.reserveCapacity(T)
        for buf in deadScratchPool {
            let slotsInBuf = buf.length / tokenDownBytes
            if slotsInBuf <= 0 { continue }
            for idx in 0..<slotsInBuf {
                tokenSlots.append((buffer: buf, baseByteOffset: idx * tokenDownBytes))
                if tokenSlots.count == T { break }
            }
            if tokenSlots.count == T { break }
        }
        guard !tokenSlots.isEmpty else {
            throw DeepSeekV41GGMLPassError.configuration(
                "workspace dead scratch pool cannot hold 1 token slot of \(tokenDownBytes) B")
        }

        let batchCapacity = tokenSlots.count
        var batchStart = 0
        while batchStart < T {
            let batchEnd = Swift.min(T, batchStart + batchCapacity)
            let isFinalBatch = (batchEnd == T)
            let batchPlan: GGMLExpertSlabPool.PrefillWavePlan
            if batchStart == 0 && isFinalBatch {
                batchPlan = plan
            } else {
                batchPlan = expertPool.planPrefillWaves(
                    layer: il,
                    tokenIDs: Array(tokenIDs[batchStart..<batchEnd]),
                    preserveProtected: isShortFollowUp)
            }

            // Map each expert to its `(token, localIdx, kSlot)` pairs for L2-friendly grouped execution.
            var pairsByExpert = [Int: [(t: Int, localIdx: Int, slotIdx: Int)]]()
            pairsByExpert.reserveCapacity(batchPlan.rankedExperts.count)
            for t in batchStart..<batchEnd {
                let localIdx = t - batchStart
                for (slotIdx, expert) in tokenIDs[t].enumerated() {
                    pairsByExpert[expert, default: []].append(
                        (t: t, localIdx: localIdx, slotIdx: slotIdx))
                }
            }

            let totalSteps = batchPlan.waveSteps.count
            for (stepIdx, step) in batchPlan.waveSteps.enumerated() {
                let isLastStep = (stepIdx == totalSteps - 1)
                let lease = try expertPool.acquire(
                    layer: il,
                    experts: step.experts,
                    preserveProtected: step.preserveProtected)
                defer { lease.complete() }

                try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                    lease.completeOnCommandBuffer(cmd)
                }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                    // Rows of the same expert stay next to each other.
                    var rows = [RoutedExpertRow]()
                    for expert in step.experts {
                        for pair in pairsByExpert[expert] ?? [] {
                            let tokenSlot = tokenSlots[pair.localIdx]
                            rows.append(RoutedExpertRow(
                                expert: expert, inputByteOffset: pair.t * D * f32,
                                output: tokenSlot.buffer,
                                outputByteOffset: tokenSlot.baseByteOffset + pair.slotIdx * D * f32))
                        }
                    }
                    for start in stride(from: 0, to: rows.count, by: K) {
                        try encodeRoutedExpertRows(
                            encoder: encoder, lease: lease, rows: rows[start..<Swift.min(rows.count, start + K)])
                    }

                    if isLastStep {
                        // Exact k = 0 ..< K deterministic reduction, fused with `encodeHCPost`
                        // on the closing wave CB. The tokens' sums go to rows of their own.
                        barrier(encoder)
                        for t in batchStart..<batchEnd {
                            let tokenSlot = tokenSlots[t - batchStart]
                            encodeRoutedReduce(
                                encoder: encoder, dstElemOffset: t * D, downs: tokenSlot.buffer,
                                downsByteOffset: tokenSlot.baseByteOffset, weights: weightsBuf,
                                weightsByteOffset: t * K * f32)
                        }
                        if isFinalBatch {
                            encodeHCPost(
                                encoder: encoder, branch: activeWorkspace.branchOut,
                                residual: hiddenIn, hiddenOut: hiddenOut, tokens: T)
                        }
                    }
                }

                if let seedHot = step.seedHotAfterWave, !seedHot.isEmpty {
                    expertPool.seedPrefillResidency(
                        layer: il, rankedExperts: seedHot, multiHitCount: seedHot.count)
                }
            }

            batchStart = batchEnd
        }

        if !plan.preserveProtected {
            expertPool.seedPrefillResidency(
                layer: il,
                rankedExperts: plan.rankedExperts,
                multiHitCount: plan.seedPromoteCount)
        }
        hiddenIsA.toggle()
    }

    /// One expert of one token: where its input row is and where its output row goes.
    private struct RoutedExpertRow {
        let expert: Int
        let inputByteOffset: Int
        let output: MTLBuffer
        let outputByteOffset: Int
    }

    /// Runs up to `K` expert rows side by side, as many as `routedGate`, `routedUp` and
    /// `routedMid` hold. One expert alone does not fill the GPU.
    ///
    /// It neither begins nor ends with a barrier: `gate` and `up` may run beside the `down` of
    /// the rows before, which only reads `routedMid`, and the outputs need one before they are
    /// read. `besideSwiGLU` is encoded after the barrier that follows `gate` and `up`.
    private func encodeRoutedExpertRows(
        encoder: MTLComputeCommandEncoder,
        lease: GGMLExpertSlabPool.Lease,
        rows: ArraySlice<RoutedExpertRow>,
        besideSwiGLU: () -> Void = {}
    ) throws {
        let inter = config.expertIntermediateSize
        let interBytes = inter * MemoryLayout<Float>.stride
        func offset(_ expert: Int, _ projection: ExpertBundleContainer.ProjectionSlot) throws -> Int {
            guard let offset = lease.weightByteOffset(forExpert: expert, projection: projection) else {
                throw DeepSeekV41GGMLPassError.configuration(
                    "expert \(expert) missing from acquired lease for layer \(lease.layer)")
            }
            return offset
        }

        for (i, row) in rows.enumerated() {
            try encodeExpertMatvec(
                encoder: encoder,
                projection: lease.gate,
                buffer: lease.buffer,
                weightByteOffset: offset(row.expert, .gate),
                input: activeWorkspace.normed,
                inputByteOffset: row.inputByteOffset,
                output: activeWorkspace.routedGate,
                outputByteOffset: i * interBytes)
            try encodeExpertMatvec(
                encoder: encoder,
                projection: lease.up,
                buffer: lease.buffer,
                weightByteOffset: offset(row.expert, .up),
                input: activeWorkspace.normed,
                inputByteOffset: row.inputByteOffset,
                output: activeWorkspace.routedUp,
                outputByteOffset: i * interBytes)
        }

        barrier(encoder)
        besideSwiGLU()
        encodeRoutedSwiGLU(encoder: encoder, rows: rows.count)

        barrier(encoder)
        for (i, row) in rows.enumerated() {
            try encodeExpertMatvec(
                encoder: encoder,
                projection: lease.down,
                buffer: lease.buffer,
                weightByteOffset: offset(row.expert, .down),
                input: activeWorkspace.routedMid,
                inputByteOffset: i * interBytes,
                output: row.output,
                outputByteOffset: row.outputByteOffset)
        }
    }

    private func encodeRoutedSwiGLU(encoder: MTLComputeCommandEncoder, rows: Int) {
        let count = rows * config.expertIntermediateSize
        let clampExp = container.manifest.model.swigluClampExp
        var swigluP: MoEParamsTuple = (UInt32(count), 0, clampExp, 1.0, 0, 0)
        encoder.setComputePipelineState(activePipelines.swigluClamp)
        encoder.setBuffer(activeWorkspace.routedGate, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.routedUp, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.routedMid, offset: 0, index: 2)
        encoder.setBytes(&swigluP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: count)
    }

    /// Adds `K` weighted expert outputs, `k = 0 ..< K` in order, to a row of `branchOut`.
    private func encodeRoutedReduce(
        encoder: MTLComputeCommandEncoder,
        dstElemOffset: Int,
        downs: MTLBuffer,
        downsByteOffset: Int,
        weights: MTLBuffer,
        weightsByteOffset: Int
    ) {
        let D = config.hiddenSize
        var reduceP: MoEParamsTuple = (
            UInt32(D), UInt32(dstElemOffset), 0, 1.0, UInt32(config.expertsPerToken), 0
        )
        encoder.setComputePipelineState(activePipelines.weightedReduceAdd)
        encoder.setBuffer(downs, offset: downsByteOffset, index: 0)
        encoder.setBuffer(weights, offset: weightsByteOffset, index: 1)
        encoder.setBuffer(activeWorkspace.branchOut, offset: 0, index: 2)
        encoder.setBytes(&reduceP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: D)
    }

    /// Begins with a barrier. Without `experts` and `weights` the layer's own routing.
    private func encodeRouteTopK(
        encoder: MTLComputeCommandEncoder,
        moe: MoEWeights,
        logitsByteOffset: Int,
        topK: Int? = nil,
        experts: MTLBuffer? = nil,
        weights: MTLBuffer? = nil
    ) {
        let c = config
        var p: RouteTopKParamsTuple = (
            UInt64(logitsByteOffset),
            UInt64(moe.routerBiasTensor.byteOffset),
            UInt32(c.routedExpertCount),
            UInt32(topK ?? c.expertsPerToken),
            moe.routerBiasTensor.ggmlType == .bf16 ? 1 : 0,
            c.normalizedTopK ? 1 : 0,
            c.routingScale,
            0
        )
        barrier(encoder)
        encoder.setComputePipelineState(activePipelines.routeTopK)
        encoder.setBuffer(activeWorkspace.routerLogits, offset: 0, index: 0)
        encoder.setBuffer(moe.routerBiasTensor.buffer, offset: 0, index: 1)
        encoder.setBuffer(experts ?? activeWorkspace.routedSlots, offset: 0, index: 2)
        encoder.setBuffer(weights ?? activeWorkspace.routedWeights, offset: 0, index: 3)
        encoder.setBytes(&p, length: MemoryLayout<RouteTopKParamsTuple>.stride, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Begins with a barrier.
    private func encodeBatchedRoutedExperts(
        encoder: MTLComputeCommandEncoder,
        slabBuffer: MTLBuffer,
        layout: ExpertBundleContainer.GGMLLayout,
        inputByteOffset: Int,
        dstElemOffset: Int
    ) throws {
        let c = config
        let D = c.hiddenSize
        let K = c.expertsPerToken
        let inter = c.expertIntermediateSize
        let f32 = MemoryLayout<Float>.stride
        let interStrideBytes = inter * f32
        let downStrideBytes = D * f32

        barrier(encoder)
        try encodeExpertIndexedMatvec(
            encoder: encoder,
            projection: layout.gate,
            buffer: slabBuffer,
            expertStrideBytes: layout.bundleStride,
            slotIndices: activeWorkspace.routedSlots,
            input: activeWorkspace.normed,
            inputBaseOffset: inputByteOffset,
            inputExpertStrideBytes: 0,
            output: activeWorkspace.routedGate,
            outputExpertStrideBytes: interStrideBytes,
            expertCount: K)

        try encodeExpertIndexedMatvec(
            encoder: encoder,
            projection: layout.up,
            buffer: slabBuffer,
            expertStrideBytes: layout.bundleStride,
            slotIndices: activeWorkspace.routedSlots,
            input: activeWorkspace.normed,
            inputBaseOffset: inputByteOffset,
            inputExpertStrideBytes: 0,
            output: activeWorkspace.routedUp,
            outputExpertStrideBytes: interStrideBytes,
            expertCount: K)

        barrier(encoder)
        encodeRoutedSwiGLU(encoder: encoder, rows: K)

        barrier(encoder)
        try encodeExpertIndexedMatvec(
            encoder: encoder,
            projection: layout.down,
            buffer: slabBuffer,
            expertStrideBytes: layout.bundleStride,
            slotIndices: activeWorkspace.routedSlots,
            input: activeWorkspace.routedMid,
            inputBaseOffset: 0,
            inputExpertStrideBytes: interStrideBytes,
            output: activeWorkspace.routedDown,
            outputExpertStrideBytes: downStrideBytes,
            expertCount: K)

        encodeWeightedReduceAdd(encoder: encoder, dstElemOffset: dstElemOffset)
    }

    /// Runs the experts of `expertIDs` that `lease` holds, side by side, each into its own row
    /// of `routedDown`. The caller's encoder begins with it.
    private func encodePartialRoutedExperts(
        encoder: MTLComputeCommandEncoder,
        lease: GGMLExpertSlabPool.Lease,
        expertIDs: [Int]
    ) throws {
        let rowBytes = config.hiddenSize * MemoryLayout<Float>.stride
        let rows = expertIDs.enumerated()
            .filter { lease.slotOfExpert[$0.element] != nil }
            .map { (kSlot, expert) in
                RoutedExpertRow(
                    expert: expert, inputByteOffset: 0,
                    output: activeWorkspace.routedDown, outputByteOffset: kSlot * rowBytes)
            }
        guard !rows.isEmpty else { return }
        try encodeRoutedExpertRows(encoder: encoder, lease: lease, rows: rows[...])
    }

    /// Begins with a barrier.
    private func encodeWeightedReduceAdd(
        encoder: MTLComputeCommandEncoder,
        dstElemOffset: Int = 0
    ) {
        barrier(encoder)
        encodeRoutedReduce(
            encoder: encoder, dstElemOffset: dstElemOffset, downs: activeWorkspace.routedDown,
            downsByteOffset: 0, weights: activeWorkspace.routedWeights, weightsByteOffset: 0)
    }

    private func writeCanonicalRoutedSlots(
        expertIDs: [Int],
        lease: GGMLExpertSlabPool.Lease
    ) throws {
        var mapped = [UInt32]()
        mapped.reserveCapacity(expertIDs.count)
        for expert in expertIDs {
            guard let slot = lease.slotOfExpert[expert] else {
                throw DeepSeekV41GGMLPassError.configuration(
                    "expert \(expert) missing from acquired lease for layer \(lease.layer)")
            }
            mapped.append(UInt32(slot))
        }
        writeUInt32Buffer(activeWorkspace.routedSlots, values: mapped)
    }

    private func encodeExpertIndexedMatvec(
        encoder: MTLComputeCommandEncoder,
        projection: ExpertBundleContainer.GGMLProjectionLayout,
        buffer: MTLBuffer,
        expertStrideBytes: Int,
        slotIndices: MTLBuffer,
        input: MTLBuffer,
        inputBaseOffset: Int,
        inputExpertStrideBytes: Int,
        output: MTLBuffer,
        outputExpertStrideBytes: Int,
        expertCount: Int
    ) throws {
        if projection.ggmlType == .bf16 || projection.ggmlType == .f32 {
            let flags: UInt32 = projection.ggmlType == .bf16 ? 2 : 0
            var p: IndexedDenseParamsTuple = (
                UInt64(projection.offsetInBundle),
                UInt64(expertStrideBytes),
                UInt64(inputBaseOffset),
                UInt64(inputExpertStrideBytes),
                0,
                UInt64(outputExpertStrideBytes),
                UInt32(projection.rows),
                UInt32(projection.cols),
                UInt32(expertCount),
                flags,
                0, 0
            )
            encoder.setComputePipelineState(activePipelines.linearDenseIndexed)
            encoder.setBuffer(buffer, offset: 0, index: 0)
            encoder.setBuffer(input, offset: 0, index: 1)
            encoder.setBuffer(output, offset: 0, index: 2)
            encoder.setBytes(&p, length: MemoryLayout<IndexedDenseParamsTuple>.stride, index: 3)
            encoder.setBuffer(slotIndices, offset: 0, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: (projection.rows + 3) / 4, height: expertCount, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
        } else {
            try activeQuantKernels.encodeIndexedMatvec(
                encoder: encoder,
                type: projection.ggmlType,
                weights: buffer,
                weightBaseOffset: projection.offsetInBundle,
                expertStrideBytes: expertStrideBytes,
                slotIndices: slotIndices,
                slotIndicesByteOffset: 0,
                input: input,
                inputBaseOffset: inputBaseOffset,
                inputExpertStrideBytes: inputExpertStrideBytes,
                output: output,
                outputBaseOffset: 0,
                outputExpertStrideBytes: outputExpertStrideBytes,
                rows: projection.rows,
                cols: projection.cols,
                expertCount: expertCount,
                inputType: .f32,
                outputType: .f32,
                accumulate: false)
        }
    }

    // MARK: - Per-Operator Encode Helpers

    /// Begins with a barrier. `encodeHCPre` of the other sublayer's `preOut` may follow without one.
    private func encodeHCMixes(
        encoder: MTLComputeCommandEncoder,
        hidden: MTLBuffer,
        weights: HCWeights,
        preOut: MTLBuffer,
        tokens T: Int
    ) throws {
        let c = config
        let flags: UInt32 =
            (weights.scale.ggmlType == .bf16 ? 1 : 0)
            | (weights.base.ggmlType == .bf16 ? 2 : 0)
        var p: HCParamsTuple = (
            UInt64(weights.scale.byteOffset),
            UInt64(weights.base.byteOffset),
            UInt32(T),
            UInt32(c.hiddenSize),
            UInt32(c.hyperConnectionMultiplicity),
            UInt32(c.hyperConnectionSinkhornIterations),
            c.rmsNormEpsilon,
            c.hyperConnectionEpsilon,
            flags,
            0
        )

        barrier(encoder)
        encoder.setComputePipelineState(activePipelines.hcInvRMS)
        encoder.setBuffer(hidden, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.hcInvRMS, offset: 0, index: 1)
        encoder.setBytes(&p, length: MemoryLayout<HCParamsTuple>.stride, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: T, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        try encodeLinear(
            encoder: encoder, weight: weights.fn,
            input: hidden, output: activeWorkspace.hcProj, batchSize: T)

        barrier(encoder)
        encoder.setComputePipelineState(activePipelines.hcSplitSinkhorn)
        encoder.setBuffer(activeWorkspace.hcProj, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.hcInvRMS, offset: 0, index: 1)
        encoder.setBuffer(weights.scale.buffer, offset: 0, index: 2)
        encoder.setBuffer(weights.base.buffer, offset: 0, index: 3)
        encoder.setBuffer(preOut, offset: 0, index: 4)
        encoder.setBuffer(activeWorkspace.hcPost, offset: 0, index: 5)
        encoder.setBuffer(activeWorkspace.hcComb, offset: 0, index: 6)
        encoder.setBytes(&p, length: MemoryLayout<HCParamsTuple>.stride, index: 7)
        dispatch1D(encoder: encoder, count: T)
    }

    private func encodeHCPre(
        encoder: MTLComputeCommandEncoder,
        hidden: MTLBuffer,
        preMix: MTLBuffer,
        output: MTLBuffer,
        tokens T: Int,
        useCopy0: Bool
    ) {
        let c = config
        var p: HCParamsTuple = (
            0, 0,
            UInt32(T), UInt32(c.hiddenSize), UInt32(c.hyperConnectionMultiplicity), 0,
            0, 0, useCopy0 ? 4 : 0, 0
        )
        encoder.setComputePipelineState(activePipelines.hcPre)
        encoder.setBuffer(hidden, offset: 0, index: 0)
        encoder.setBuffer(preMix, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBytes(&p, length: MemoryLayout<HCParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: T * c.hiddenSize)
    }

    /// Begins with a barrier.
    private func encodeHCPost(
        encoder: MTLComputeCommandEncoder,
        branch: MTLBuffer,
        residual: MTLBuffer,
        hiddenOut: MTLBuffer,
        tokens T: Int
    ) {
        let c = config
        var p: HCParamsTuple = (
            0, 0,
            UInt32(T), UInt32(c.hiddenSize), UInt32(c.hyperConnectionMultiplicity), 0,
            0, 0, 0, 0
        )
        barrier(encoder)
        encoder.setComputePipelineState(activePipelines.hcPost)
        encoder.setBuffer(branch, offset: 0, index: 0)
        encoder.setBuffer(residual, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.hcPost, offset: 0, index: 2)
        encoder.setBuffer(activeWorkspace.hcComb, offset: 0, index: 3)
        encoder.setBuffer(hiddenOut, offset: 0, index: 4)
        encoder.setBytes(&p, length: MemoryLayout<HCParamsTuple>.stride, index: 5)
        dispatch1D(encoder: encoder, count: T * c.hyperConnectionMultiplicity * c.hiddenSize)
    }

    /// Q: `wq_a` -> `q_a_norm` -> `wq_b` -> rope. Window KV: `wkv` -> `kv_a_norm` -> rope ->
    /// assemble window -> update ring. The two chains run beside each other, step by step.
    ///
    /// Begins with a barrier. At the end only the ring is still being written, which nothing
    /// reads before the next pass.
    private func encodeQKVAndWindow(
        encoder: MTLComputeCommandEncoder,
        attn: AttentionWeights,
        ring: MTLBuffer,
        ropeBuf: MTLBuffer,
        tokens T: Int,
        startPos: Int,
        histLen: Int,
        eps: Float
    ) throws {
        let c = config
        let H = c.numberOfAttentionHeads
        let Dh = c.attentionHeadDimension
        let Dr = c.ropeHeadDimension
        let qLora = c.queryLowRank

        barrier(encoder)
        try encodeLinear(
            encoder: encoder, weight: attn.wqa,
            input: activeWorkspace.normed, output: activeWorkspace.qrRaw, batchSize: T)
        try encodeLinear(
            encoder: encoder, weight: attn.wkv,
            input: activeWorkspace.normed, output: activeWorkspace.kvRaw, batchSize: T)

        barrier(encoder)
        encodeRMSNorm(
            encoder: encoder, input: activeWorkspace.qrRaw, weight: attn.qaNorm,
            output: activeWorkspace.qr, numRows: T, cols: qLora, eps: eps)
        encodeRMSNorm(
            encoder: encoder, input: activeWorkspace.kvRaw, weight: attn.kvNorm,
            output: activeWorkspace.kv, numRows: T, cols: Dh, eps: eps)

        barrier(encoder)
        try encodeLinear(
            encoder: encoder, weight: attn.wqb,
            input: activeWorkspace.qr, output: activeWorkspace.q, batchSize: T)
        encodeRoPETail(
            encoder: encoder, data: activeWorkspace.kv, freqs: ropeBuf,
            tokens: T, heads: 1, vecDim: Dh, ropeDim: Dr,
            startPos: startPos, posStride: 1, inverse: false)

        barrier(encoder)
        encodeRoPETail(
            encoder: encoder, data: activeWorkspace.q, freqs: ropeBuf,
            tokens: T, heads: H, vecDim: Dh, ropeDim: Dr,
            startPos: startPos, posStride: 1, inverse: false)

        var wp: WindowParamsTuple = (
            UInt32(T), UInt32(startPos), UInt32(histLen),
            UInt32(c.slidingWindow), UInt32(Dh), 0, 0, 0
        )
        encoder.setComputePipelineState(activePipelines.windowAssemble)
        encoder.setBuffer(ring, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.kv, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.windowKeys, offset: 0, index: 2)
        encoder.setBytes(&wp, length: MemoryLayout<WindowParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: (histLen + T) * Dh)

        // The window is read from the rows the ring's update replaces.
        barrier(encoder)
        encoder.setComputePipelineState(activePipelines.windowUpdateRing)
        encoder.setBuffer(activeWorkspace.kv, offset: 0, index: 0)
        encoder.setBuffer(ring, offset: 0, index: 1)
        encoder.setBytes(&wp, length: MemoryLayout<WindowParamsTuple>.stride, index: 2)
        dispatch1D(encoder: encoder, count: Swift.min(T, c.slidingWindow) * Dh)
    }

    /// Encodes compressor pooling + index K + compressed KV append.
    /// Returns `true` when `state.flipPending()` should be called after the command buffer finishes.
    /// Its first projections run beside `encodeQKVAndWindow`'s last step.
    private func encodeCompressorAndKVUpdate(
        encoder: MTLComputeCommandEncoder,
        compW: CompressorWeights,
        state: KVSourceState,
        ropeBuf: MTLBuffer,
        tokens T: Int,
        startPos: Int,
        ratio: Int,
        eps: Float
    ) throws -> Bool {
        let c = config
        let Dh = c.attentionHeadDimension
        let Dr = c.ropeHeadDimension
        let idxD = c.indexHeadDimension
        let firstBlock = startPos / ratio
        let f32 = MemoryLayout<Float>.stride

        try encodeLinear(
            encoder: encoder, weight: compW.wkv,
            input: activeWorkspace.normed, output: activeWorkspace.compStateKV, batchSize: T)

        let newBlocks: Int
        var wrotePending = false

        if ratio == 1 {
            newBlocks = T
            barrier(encoder)
            encodeRMSNorm(
                encoder: encoder, input: activeWorkspace.compStateKV, weight: compW.norm,
                output: activeWorkspace.compLatent, numRows: T, cols: Dh, eps: eps)
        } else {
            guard let wgate = compW.wgate,
                let pendKVIn = state.pendingKVIn,
                let pendScIn = state.pendingScoreIn,
                let pendKVOut = state.pendingKVOut,
                let pendScOut = state.pendingScoreOut
            else {
                throw DeepSeekV41Error.configuration("ratio-\(ratio) compressor missing gate or pending state")
            }
            try encodeLinear(
                encoder: encoder, weight: wgate,
                input: activeWorkspace.normed, output: activeWorkspace.compStateScore, batchSize: T)

            let pending = startPos % ratio
            let total = pending + T
            newBlocks = total / ratio
            let rem = total % ratio
            wrotePending = (rem > 0)

            var cp: CompPoolParamsTuple = (
                UInt32(T), UInt32(pending), UInt32(ratio),
                UInt32(newBlocks), UInt32(rem), UInt32(Dh), 0, 0
            )
            barrier(encoder)
            encoder.setComputePipelineState(activePipelines.compressorPool)
            encoder.setBuffer(activeWorkspace.compStateKV, offset: 0, index: 0)
            encoder.setBuffer(activeWorkspace.compStateScore, offset: 0, index: 1)
            encoder.setBuffer(pendKVIn, offset: 0, index: 2)
            encoder.setBuffer(pendScIn, offset: 0, index: 3)
            encoder.setBuffer(activeWorkspace.compPooled, offset: 0, index: 4)
            encoder.setBuffer(pendKVOut, offset: 0, index: 5)
            encoder.setBuffer(pendScOut, offset: 0, index: 6)
            encoder.setBytes(&cp, length: MemoryLayout<CompPoolParamsTuple>.stride, index: 7)
            dispatch1D(encoder: encoder, count: Dh)

            if newBlocks > 0 {
                barrier(encoder)
                encodeRMSNorm(
                    encoder: encoder, input: activeWorkspace.compPooled, weight: compW.norm,
                    output: activeWorkspace.compLatent, numRows: newBlocks, cols: Dh, eps: eps)
            }
        }

        if newBlocks > 0 {
            // Index K from UNROTATED compLatent -> norm -> RoPE directly into indexKCache[firstBlock...];
            // compLatent is rotated AFTER index K has read it, then copied into compKVCache.
            barrier(encoder)
            try encodeLinear(
                encoder: encoder, weight: compW.idxK,
                input: activeWorkspace.compLatent, output: activeWorkspace.idxKRaw, batchSize: newBlocks)
            let ikByteOff = firstBlock * idxD * f32

            barrier(encoder)
            encodeRMSNorm(
                encoder: encoder, input: activeWorkspace.idxKRaw, weight: compW.idxKNorm,
                output: state.indexKCache, outputByteOffset: ikByteOff,
                numRows: newBlocks, cols: idxD, eps: eps)
            encodeRoPETail(
                encoder: encoder, data: activeWorkspace.compLatent, freqs: ropeBuf,
                tokens: newBlocks, heads: 1, vecDim: Dh, ropeDim: Dr,
                startPos: firstBlock * ratio, posStride: ratio, inverse: false)

            barrier(encoder)
            encodeRoPETail(
                encoder: encoder, data: state.indexKCache, dataByteOffset: ikByteOff,
                freqs: ropeBuf, tokens: newBlocks, heads: 1, vecDim: idxD, ropeDim: Dr,
                startPos: firstBlock * ratio, posStride: ratio, inverse: false)
            // Copy rotated compLatent into compKVCache[firstBlock ..< firstBlock + newBlocks] via embedDenseToHC(hc=1).
            var cpP: EmbedParamsTuple = (
                0, UInt32(newBlocks), UInt32(Dh), 1, 0, UInt32(Dh * f32), 0
            )
            encoder.setComputePipelineState(activePipelines.embedDenseToHC)
            encoder.setBuffer(activeWorkspace.compLatent, offset: 0, index: 0)
            encoder.setBuffer(state.compKVCache, offset: firstBlock * Dh * f32, index: 1)
            encoder.setBytes(&cpP, length: MemoryLayout<EmbedParamsTuple>.stride, index: 2)
            dispatch1D(encoder: encoder, count: newBlocks * Dh)
        }

        return wrotePending
    }

    /// Begins with a barrier.
    private func encodeCSA2Attention(
        encoder: MTLComputeCommandEncoder,
        attn: AttentionWeights,
        compKeys: MTLBuffer,
        compIndices: (idxs: MTLBuffer, offs: MTLBuffer, counts: MTLBuffer)?,
        tokens T: Int,
        startPos: Int,
        basePos: Int,
        kqScale: Float
    ) {
        let c = config
        var ap: AttnParamsTuple = (
            UInt64(attn.sinks.byteOffset),
            UInt32(T),
            UInt32(c.numberOfAttentionHeads),
            UInt32(c.attentionHeadDimension),
            UInt32(startPos),
            UInt32(basePos),
            UInt32(c.slidingWindow),
            compIndices != nil ? 1 : 0,
            attn.sinks.ggmlType == .bf16 ? 1 : 0,
            kqScale,
            0
        )
        barrier(encoder)
        encoder.setComputePipelineState(activePipelines.csa2Attention)
        encoder.setBuffer(activeWorkspace.q, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.windowKeys, offset: 0, index: 1)
        encoder.setBuffer(compKeys, offset: 0, index: 2)
        encoder.setBuffer(attn.sinks.buffer, offset: 0, index: 3)
        encoder.setBuffer(compIndices?.idxs ?? activeWorkspace.dummyU32, offset: 0, index: 4)
        encoder.setBuffer(compIndices?.offs ?? activeWorkspace.dummyU32, offset: 0, index: 5)
        encoder.setBuffer(compIndices?.counts ?? activeWorkspace.dummyU32, offset: 0, index: 6)
        encoder.setBuffer(activeWorkspace.attnOut, offset: 0, index: 7)
        encoder.setBytes(&ap, length: MemoryLayout<AttnParamsTuple>.stride, index: 8)
        Self.dispatchCSA2Attention(
            encoder, activePipelines.csa2Attention,
            heads: c.numberOfAttentionHeads, rows: T, headDim: c.attentionHeadDimension)
    }

    /// SIMD groups that share the window and compressed keys of one head and row.
    static let csa2AttentionSIMDGroups = 8

    /// The attention kernel for a head width: the model's, or the one that takes any up to 2048.
    static func csa2AttentionKernel(headDim: Int) -> String {
        headDim <= 512 && headDim.isMultiple(of: 4)
            ? "dsv41_ggml_csa2_attention" : "dsv41_ggml_csa2_attention_any"
    }

    /// Dispatches a CSA2 attention kernel, one threadgroup a head and row, with as many of the
    /// asked SIMD groups as the pipeline and the threadgroup memory hold.
    static func dispatchCSA2Attention(
        _ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState,
        heads: Int, rows: Int, headDim: Int, simdGroups: Int = csa2AttentionSIMDGroups
    ) {
        let f32 = MemoryLayout<Float>.stride
        let bytesPerGroup = (headDim + 2) * f32
        let memory = pipeline.device.maxThreadgroupMemoryLength - 2 * 16  // the two lengths' rounding
        let groups = Swift.max(
            1, Swift.min(simdGroups, pipeline.maxTotalThreadsPerThreadgroup / 32, memory / bytesPerGroup))
        encoder.setThreadgroupMemoryLength((groups * headDim * f32 + 15) & ~15, index: 0)
        encoder.setThreadgroupMemoryLength((groups * 2 * f32 + 15) & ~15, index: 1)
        encoder.dispatchThreadgroups(
            MTLSize(width: heads, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * groups, height: 1, depth: 1))
    }

    /// Begins with a barrier. The groups read and write slices of their own and run side by side.
    private func encodeGroupedOutput(
        encoder: MTLComputeCommandEncoder,
        attn: AttentionWeights,
        tokens T: Int
    ) throws {
        let c = config
        let H = c.numberOfAttentionHeads
        let Dh = c.attentionHeadDimension
        let oGroups = c.outputGroups
        let oLora = c.outputLowRank
        let groupInDim = (H / oGroups) * Dh
        let f32 = MemoryLayout<Float>.stride

        barrier(encoder)
        if T == 1 {
            // Zero-copy grouped matvec directly on contiguous slices of attnOut -> oaTGD.
            for g in 0..<oGroups {
                try encodeMatrixSlice(
                    encoder: encoder,
                    type: attn.woa.ggmlType,
                    weights: attn.woa.buffer,
                    weightByteOffset: attn.woa.byteOffset + g * attn.woaGroupBytes,
                    input: activeWorkspace.attnOut,
                    inputByteOffset: g * groupInDim * f32,
                    output: activeWorkspace.oaTGD,
                    outputByteOffset: g * oLora * f32,
                    rows: oLora,
                    cols: groupInDim,
                    batchSize: 1,
                    accumulate: false)
            }
        } else {
            // Transpose [T, oGroups, groupInDim] -> [oGroups, T, groupInDim], run batched matmul per group,
            // transpose [oGroups, T, oLora] -> [T, oGroups * oLora].
            var tp1: TransposeParamsTuple = (UInt32(T), UInt32(oGroups), UInt32(groupInDim), 0)
            encoder.setComputePipelineState(activePipelines.transposeTGDToGTD)
            encoder.setBuffer(activeWorkspace.attnOut, offset: 0, index: 0)
            encoder.setBuffer(activeWorkspace.attnOutGTD, offset: 0, index: 1)
            encoder.setBytes(&tp1, length: MemoryLayout<TransposeParamsTuple>.stride, index: 2)
            dispatch1D(encoder: encoder, count: T * oGroups * groupInDim)

            barrier(encoder)
            for g in 0..<oGroups {
                try encodeMatrixSlice(
                    encoder: encoder,
                    type: attn.woa.ggmlType,
                    weights: attn.woa.buffer,
                    weightByteOffset: attn.woa.byteOffset + g * attn.woaGroupBytes,
                    input: activeWorkspace.attnOutGTD,
                    inputByteOffset: g * T * groupInDim * f32,
                    output: activeWorkspace.oaGTD,
                    outputByteOffset: g * T * oLora * f32,
                    rows: oLora,
                    cols: groupInDim,
                    batchSize: T,
                    accumulate: false)
            }

            barrier(encoder)
            var tp2: TransposeParamsTuple = (UInt32(T), UInt32(oGroups), UInt32(oLora), 0)
            encoder.setComputePipelineState(activePipelines.transposeGTDToTGD)
            encoder.setBuffer(activeWorkspace.oaGTD, offset: 0, index: 0)
            encoder.setBuffer(activeWorkspace.oaTGD, offset: 0, index: 1)
            encoder.setBytes(&tp2, length: MemoryLayout<TransposeParamsTuple>.stride, index: 2)
            dispatch1D(encoder: encoder, count: T * oGroups * oLora)
        }

        barrier(encoder)
        try encodeLinear(
            encoder: encoder, weight: attn.wob,
            input: activeWorkspace.oaTGD, output: activeWorkspace.branchOut, batchSize: T)
    }

    private func encodeSharedExpert(
        encoder: MTLComputeCommandEncoder,
        moe: MoEWeights,
        tokens T: Int
    ) throws {
        let inter = config.expertIntermediateSize
        let clampShexp = container.manifest.model.swigluClampShexp

        try encodeLinear(
            encoder: encoder, weight: moe.sharedGate,
            input: activeWorkspace.normed, output: activeWorkspace.sharedGate, batchSize: T)
        try encodeLinear(
            encoder: encoder, weight: moe.sharedUp,
            input: activeWorkspace.normed, output: activeWorkspace.sharedUp, batchSize: T)

        barrier(encoder)
        var swigluP: MoEParamsTuple = (UInt32(T * inter), 0, clampShexp, 1.0, 0, 0)
        encoder.setComputePipelineState(activePipelines.swigluClamp)
        encoder.setBuffer(activeWorkspace.sharedGate, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.sharedUp, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.sharedMid, offset: 0, index: 2)
        encoder.setBytes(&swigluP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: T * inter)

        barrier(encoder)
        // Writes shared expert directly into activeWorkspace.branchOut (routed experts accumulate onto it).
        try encodeLinear(
            encoder: encoder, weight: moe.sharedDown,
            input: activeWorkspace.sharedMid, output: activeWorkspace.branchOut, batchSize: T)
    }

    private func encodeRMSNorm(
        encoder: MTLComputeCommandEncoder,
        input: MTLBuffer,
        weight: DeepSeekV41GGMLTensorBuffer,
        output: MTLBuffer,
        outputByteOffset: Int = 0,
        numRows: Int,
        cols: Int,
        eps: Float
    ) {
        var p: RMSNormParamsTuple = (
            UInt64(weight.byteOffset),
            UInt32(numRows),
            UInt32(cols),
            weight.ggmlType == .bf16 ? 1 : 0,
            eps,
            0, 0
        )
        encoder.setComputePipelineState(activePipelines.rmsNorm)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(weight.buffer, offset: 0, index: 1)
        encoder.setBuffer(output, offset: outputByteOffset, index: 2)
        encoder.setBytes(&p, length: MemoryLayout<RMSNormParamsTuple>.stride, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: numRows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func encodeRoPETail(
        encoder: MTLComputeCommandEncoder,
        data: MTLBuffer,
        dataByteOffset: Int = 0,
        freqs: MTLBuffer,
        tokens T: Int,
        heads H: Int,
        vecDim: Int,
        ropeDim: Int,
        startPos: Int,
        posStride: Int,
        inverse: Bool
    ) {
        var p: RoPEParamsTuple = (
            UInt32(T), UInt32(H), UInt32(vecDim), UInt32(ropeDim),
            UInt32(startPos), UInt32(posStride), inverse ? 1 : 0, 0
        )
        encoder.setComputePipelineState(activePipelines.ropeTail)
        encoder.setBuffer(data, offset: dataByteOffset, index: 0)
        encoder.setBuffer(freqs, offset: 0, index: 1)
        encoder.setBytes(&p, length: MemoryLayout<RoPEParamsTuple>.stride, index: 2)
        dispatch1D(encoder: encoder, count: T * H * (ropeDim / 2))
    }

    private func encodeLinear(
        encoder: MTLComputeCommandEncoder,
        weight: DeepSeekV41GGMLTensorBuffer,
        input: MTLBuffer,
        inputByteOffset: Int = 0,
        output: MTLBuffer,
        outputByteOffset: Int = 0,
        batchSize: Int,
        accumulate: Bool = false
    ) throws {
        try encodeMatrixSlice(
            encoder: encoder,
            type: weight.ggmlType,
            weights: weight.buffer,
            weightByteOffset: weight.byteOffset,
            input: input,
            inputByteOffset: inputByteOffset,
            output: output,
            outputByteOffset: outputByteOffset,
            rows: weight.rows,
            cols: weight.cols,
            batchSize: batchSize,
            accumulate: accumulate,
            sharedRows: Self.sharesDenseRows(rows: weight.rows, cols: weight.cols))
    }

    /// Whether several SIMD groups share each row of an F32 or BF16 matrix. With one SIMD group
    /// a row, fewer than 32 rows leave most of the GPU idle while each walks its columns. It asks
    /// for the whole matrix: a window of the head's rows gets the bits of the whole head.
    static func sharesDenseRows(rows: Int, cols: Int) -> Bool {
        rows < 32 && cols >= 1024
    }

    /// SIMD groups that share the columns of one row and input.
    static let sharedDenseSIMDGroups = 8

    /// Dispatches `dsv41_ggml_linear_dense_shared`, one threadgroup a row and input, with as many
    /// of the asked SIMD groups as the pipeline holds.
    static func dispatchSharedDense(
        _ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState,
        rows: Int, batchSize: Int, simdGroups: Int = sharedDenseSIMDGroups
    ) {
        let groups = Swift.max(1, Swift.min(simdGroups, pipeline.maxTotalThreadsPerThreadgroup / 32))
        encoder.setThreadgroupMemoryLength((groups * MemoryLayout<Float>.stride + 15) & ~15, index: 0)
        encoder.dispatchThreadgroups(
            MTLSize(width: rows, height: batchSize, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * groups, height: 1, depth: 1))
    }

    private func encodeMatrixSlice(
        encoder: MTLComputeCommandEncoder,
        type: GGMLQuantType,
        weights: MTLBuffer,
        weightByteOffset: Int,
        input: MTLBuffer,
        inputByteOffset: Int,
        output: MTLBuffer,
        outputByteOffset: Int,
        rows: Int,
        cols: Int,
        batchSize: Int,
        accumulate: Bool,
        sharedRows: Bool = false
    ) throws {
        if type == .bf16 || type == .f32 {
            let flags: UInt32 = (accumulate ? 1 : 0) | (type == .bf16 ? 2 : 0)
            var p: DenseLinearParamsTuple = (
                UInt64(weightByteOffset),
                UInt64(inputByteOffset),
                UInt64(outputByteOffset),
                UInt32(rows),
                UInt32(cols),
                UInt32(batchSize),
                flags,
                0, 0
            )
            encoder.setComputePipelineState(
                sharedRows ? activePipelines.linearDenseShared : activePipelines.linearDense)
            encoder.setBuffer(weights, offset: 0, index: 0)
            encoder.setBuffer(input, offset: 0, index: 1)
            encoder.setBuffer(output, offset: 0, index: 2)
            encoder.setBytes(&p, length: MemoryLayout<DenseLinearParamsTuple>.stride, index: 3)
            if sharedRows {
                Self.dispatchSharedDense(
                    encoder, activePipelines.linearDenseShared, rows: rows, batchSize: batchSize)
            } else {
                encoder.dispatchThreadgroups(
                    MTLSize(width: (rows + 3) / 4, height: batchSize, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
            }
        } else if batchSize == 1 {
            try activeQuantKernels.encodeMatvec(
                encoder: encoder,
                type: type,
                weights: weights,
                weightByteOffset: weightByteOffset,
                input: input,
                inputByteOffset: inputByteOffset,
                output: output,
                outputByteOffset: outputByteOffset,
                rows: rows,
                cols: cols,
                inputType: .f32,
                outputType: .f32,
                accumulate: accumulate)
        } else {
            try activeQuantKernels.encodeMatmul(
                encoder: encoder,
                type: type,
                weights: weights,
                weightByteOffset: weightByteOffset,
                input: input,
                inputByteOffset: inputByteOffset,
                output: output,
                outputByteOffset: outputByteOffset,
                batchSize: batchSize,
                rows: rows,
                cols: cols,
                inputType: .f32,
                outputType: .f32,
                accumulate: accumulate)
        }
    }

    private func encodeExpertMatvec(
        encoder: MTLComputeCommandEncoder,
        projection: ExpertBundleContainer.GGMLProjectionLayout,
        buffer: MTLBuffer,
        weightByteOffset: Int,
        input: MTLBuffer,
        inputByteOffset: Int,
        output: MTLBuffer,
        outputByteOffset: Int = 0
    ) throws {
        try encodeMatrixSlice(
            encoder: encoder,
            type: projection.ggmlType,
            weights: buffer,
            weightByteOffset: weightByteOffset,
            input: input,
            inputByteOffset: inputByteOffset,
            output: output,
            outputByteOffset: outputByteOffset,
            rows: projection.rows,
            cols: projection.cols,
            batchSize: 1,
            accumulate: false)
    }

    /// Begins with a barrier.
    private func encodeHeadSlice(
        encoder: MTLComputeCommandEncoder,
        headWindow: GGMLHeadWindowBuffer,
        inputByteOffset: Int,
        output: MTLBuffer,
        outputByteOffset: Int,
        batchSize: Int
    ) throws {
        barrier(encoder)
        try encodeMatrixSlice(
            encoder: encoder,
            type: headWindow.ggmlType,
            weights: headWindow.buffer,
            weightByteOffset: 0,
            input: activeWorkspace.normed,
            inputByteOffset: inputByteOffset,
            output: output,
            outputByteOffset: outputByteOffset,
            rows: headWindow.rowCount,
            cols: headWindow.cols,
            batchSize: batchSize,
            accumulate: false)
    }

    // MARK: - Command Buffer & Dynamic Cache Helpers

    private func dispatch1D(encoder: MTLComputeCommandEncoder, count: Int) {
        guard count > 0 else { return }
        let tg = 256
        let groups = (count + tg - 1) / tg
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }

    /// Every encoder is concurrent: its dispatches run side by side unless a ``barrier(_:)``
    /// stands between them. One stands wherever a dispatch reads what an earlier one of the same
    /// encoder wrote, or writes what an earlier one read or wrote. Between encoders Metal's
    /// hazard tracking keeps the order: every buffer the GPU writes here is tracked.
    private func makeComputeEncoder(on cmd: MTLCommandBuffer) throws -> MTLComputeCommandEncoder {
        guard
            let encoder = makeEncoderForTesting.map({ $0(cmd) })
                ?? cmd.makeComputeCommandEncoder(dispatchType: .concurrent)
        else {
            throw DeepSeekV41GGMLPassError.commandBufferFailed("could not create MTLComputeCommandEncoder")
        }
        return encoder
    }

    private func barrier(_ encoder: MTLComputeCommandEncoder) {
        encoder.memoryBarrier(scope: .buffers)
    }

    private func runPass(
        onCommit: ((MTLCommandBuffer) -> Void)? = nil,
        _ encode: (MTLComputeCommandEncoder) throws -> Void
    ) throws {
        try autoreleasepool { () throws -> Void in
            guard let cmd = activeRuntime.queue.makeCommandBuffer() else {
                throw DeepSeekV41GGMLPassError.commandBufferFailed("could not create MTLCommandBuffer")
            }
            let encoder = try makeComputeEncoder(on: cmd)
            do {
                try encode(encoder)
            } catch {
                encoder.endEncoding()
                throw error
            }
            encoder.endEncoding()
            lastForwardCommandBufferCount += 1
            onCommit?(cmd)
            gapFiller?.closeGap(for: cmd)
            willCommitForTesting?(cmd)
            cmd.commit()
            cmd.waitUntilCompleted()
            if let err = cmd.error {
                throw DeepSeekV41GGMLPassError.commandBufferFailed(err.localizedDescription)
            }
        }
    }

    @discardableResult
    private func commitNonBlockingPass(
        onCommit: ((MTLCommandBuffer) -> Void)? = nil,
        _ encode: (MTLComputeCommandEncoder) throws -> Void
    ) throws -> MTLCommandBuffer {
        try autoreleasepool { () throws -> MTLCommandBuffer in
            guard let cmd = activeRuntime.queue.makeCommandBuffer() else {
                throw DeepSeekV41GGMLPassError.commandBufferFailed("could not create MTLCommandBuffer")
            }
            let encoder = try makeComputeEncoder(on: cmd)
            do {
                try encode(encoder)
            } catch {
                encoder.endEncoding()
                throw error
            }
            encoder.endEncoding()
            lastForwardCommandBufferCount += 1
            onCommit?(cmd)
            gapFiller?.closeGap(for: cmd)
            willCommitForTesting?(cmd)
            cmd.commit()
            return cmd
        }
    }

    /// Commits a command buffer with two compute encoders separated by an
    /// `MTLSharedEvent` signal (`encodeInput` and `encodeBeforeSignal` -> `encodeSignalEvent` ->
    /// `encodeAfterSignal`) and waits until `routerEvent.signaledValue >= sigVal`
    /// while `encodeAfterSignal` (`sharedExpert`) continues executing on the GPU.
    ///
    /// In a step that guesses experts, the guess for `layer` follows `encodeInput`, with a signal
    /// of its own before `encodeBeforeSignal` (the attention), and its reads start while the
    /// attention runs.
    ///
    /// Registers BOTH `routerEvent.notify` and `cmd.addCompletedHandler` BEFORE
    /// `cmd.commit()` so if `cmd` fails before reaching `encodeSignalEvent`, the
    /// CPU wakes and throws instead of hanging.
    @discardableResult
    private func commitWithMidCBRouterSignal(
        routerEvent: MTLSharedEvent,
        listener: MTLSharedEventListener,
        layer: LayerWeights,
        hiddenIsA: Bool,
        onCommit: ((MTLCommandBuffer) -> Void)? = nil,
        encodeInput: (MTLComputeCommandEncoder) throws -> Void,
        encodeBeforeSignal: (MTLComputeCommandEncoder) throws -> Void,
        encodeAfterSignal: (MTLComputeCommandEncoder) throws -> Void
    ) throws -> MTLCommandBuffer {
        typealias Signal = (value: UInt64, semaphore: DispatchSemaphore)
        let ranked = expertGuessesInStep > 0 ? guessedExperts : nil

        func encodeAndEnd(
            on cmd: MTLCommandBuffer, _ encode: (MTLComputeCommandEncoder) throws -> Void
        ) throws {
            let encoder = try makeComputeEncoder(on: cmd)
            defer { encoder.endEncoding() }
            try encode(encoder)
        }

        func encodeSignal(on cmd: MTLCommandBuffer) -> Signal {
            routerEventValue &+= 1
            let value = routerEventValue
            cmd.encodeSignalEvent(routerEvent, value: value)
            let semaphore = DispatchSemaphore(value: 0)
            routerEvent.notify(listener, atValue: value) { (_: MTLSharedEvent, _: UInt64) -> Void in
                semaphore.signal()
            }
            cmd.addCompletedHandler { (_: MTLCommandBuffer) -> Void in
                semaphore.signal()
            }
            return (value, semaphore)
        }

        let (cmd, guessSignal, routerSignal): (MTLCommandBuffer, Signal?, Signal) = try autoreleasepool {
            () throws -> (MTLCommandBuffer, Signal?, Signal) in
            guard let cmd = activeRuntime.queue.makeCommandBuffer() else {
                throw DeepSeekV41GGMLPassError.commandBufferFailed("could not create MTLCommandBuffer")
            }
            var guessSignal: Signal?
            if let ranked {
                try encodeAndEnd(on: cmd) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                    try encodeInput(encoder)
                    try encodeExpertGuess(
                        encoder: encoder, layer: layer, hiddenIsA: hiddenIsA, ranked: ranked)
                }
                guessSignal = encodeSignal(on: cmd)
            }
            try encodeAndEnd(on: cmd) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                if ranked == nil { try encodeInput(encoder) }
                try encodeBeforeSignal(encoder)
            }
            let routerSignal = encodeSignal(on: cmd)
            try encodeAndEnd(on: cmd, encodeAfterSignal)

            lastForwardCommandBufferCount += 1
            lastForwardRouterEventSignalCount += 1
            onCommit?(cmd)
            gapFiller?.closeGap(for: cmd)
            willCommitForTesting?(cmd)
            cmd.commit()
            return (cmd, guessSignal, routerSignal)
        }

        func wait(for signal: Signal) throws {
            if configuration.pollsRouterSignal {
                // Ends with the command buffer too, so a missing signal cannot hold the thread.
                while routerEvent.signaledValue < signal.value,
                    cmd.status != .completed, cmd.status != .error {}
            }
            signal.semaphore.wait()
            if let err = cmd.error {
                cmd.waitUntilCompleted()
                throw DeepSeekV41GGMLPassError.commandBufferFailed(err.localizedDescription)
            }
            if routerEvent.signaledValue < signal.value {
                cmd.waitUntilCompleted()
                if let err = cmd.error {
                    throw DeepSeekV41GGMLPassError.commandBufferFailed(err.localizedDescription)
                }
                throw DeepSeekV41GGMLPassError.commandBufferFailed(
                    "router shared event did not reach value \(signal.value) "
                        + "(signaled=\(routerEvent.signaledValue), status=\(cmd.status.rawValue))")
            }
        }

        if let guessSignal, let ranked {
            try wait(for: guessSignal)
            let experts = readUInt32Buffer(
                ranked, count: Configuration.rankedExpertGuesses(
                    expertsPerToken: config.expertsPerToken, expertCount: config.routedExpertCount)
            ).map { Int($0) }
            lastForwardGuesses.append(experts)
            expertPool.readGuesses(
                layer: layer.index, ranked: experts,
                candidates: config.expertsPerToken, limit: expertGuessesInStep)
        }
        try wait(for: routerSignal)
        return cmd
    }

    private func ensureCompressedCapacity(requiredTokens: Int) throws {
        let c = config
        let f32 = MemoryLayout<Float>.stride
        let compRowBytes = c.attentionHeadDimension * f32
        let idxRowBytes = c.indexHeadDimension * f32
        let clampedTokens = Swift.min(requiredTokens, c.maximumPositionCount)
        var removedBuffers: [MTLBuffer] = []
        var addedBuffers: [MTLBuffer] = []

        for (il, state) in kvSourceStates {
            let ratio = state.ratio
            let maxCap = Swift.max(1, c.maximumPositionCount / ratio)
            let needed = Swift.min(maxCap, Swift.max(1, clampedTokens / ratio))
            guard needed > state.capacity else { continue }

            let doubled = state.capacity <= maxCap / 2 ? state.capacity * 2 : maxCap
            let newCap = Swift.min(maxCap, Swift.max(doubled, needed))
            let newCompBuf = try Self.makeBuffer(
                device: device, byteCount: newCap * compRowBytes,
                label: "minirun.v41ggml.comp_kv.\(il)")
            let newIdxBuf = try Self.makeBuffer(
                device: device, byteCount: newCap * idxRowBytes,
                label: "minirun.v41ggml.idx_k.\(il)")

            let existing = _position / ratio
            if existing > 0 {
                autoreleasepool { () -> Void in
                    memcpy(newCompBuf.contents(), state.compKVCache.contents(), existing * compRowBytes)
                    memcpy(newIdxBuf.contents(), state.indexKCache.contents(), existing * idxRowBytes)
                }
            }
            removedBuffers.append(state.compKVCache)
            removedBuffers.append(state.indexKCache)
            addedBuffers.append(newCompBuf)
            addedBuffers.append(newIdxBuf)
            state.compKVCache = newCompBuf
            state.indexKCache = newIdxBuf
            state.capacity = newCap
        }

        if let idxState = indexerState {
            let maxCap = Swift.max(1, c.maximumPositionCount / idxState.minRatio)
            let needed = Swift.min(maxCap, Swift.max(1, clampedTokens / idxState.minRatio))
            if needed > idxState.capacity {
                let doubled = idxState.capacity <= maxCap / 2 ? idxState.capacity * 2 : maxCap
                let newCap = Swift.min(maxCap, Swift.max(doubled, needed))
                let newScores = try Self.makePrivateBuffer(
                    device: device, byteCount: newCap * f32,
                    label: "minirun.v41ggml.idx_gpu.scores")
                let newCandBMax = try Self.makePrivateBuffer(
                    device: device, byteCount: newCap * f32,
                    label: "minirun.v41ggml.idx_gpu.cand_bmax")
                let newCandMask = try Self.makePrivateBuffer(
                    device: device, byteCount: newCap,
                    label: "minirun.v41ggml.idx_gpu.cand_mask")
                removedBuffers.append(idxState.scoresBuf)
                removedBuffers.append(idxState.candBMaxBuf)
                removedBuffers.append(idxState.candBlockMaskBuf)
                addedBuffers.append(newScores)
                addedBuffers.append(newCandBMax)
                addedBuffers.append(newCandMask)
                idxState.scoresBuf = newScores
                idxState.candBMaxBuf = newCandBMax
                idxState.candBlockMaskBuf = newCandMask
                idxState.capacity = newCap
            }
        }

        if !removedBuffers.isEmpty || !addedBuffers.isEmpty {
            _v41Runtime?.residency?.replace(removing: removedBuffers, adding: addedBuffers)
        }
    }

    private static func allocateGPUIndexerState(
        device: MTLDevice,
        config c: DeepSeekV41Config,
        minRatio: Int,
        capacity: Int
    ) throws -> GPUIndexerState {
        let f32 = MemoryLayout<Float>.stride
        let scoresBuf = try makePrivateBuffer(
            device: device, byteCount: capacity * f32,
            label: "minirun.v41ggml.idx_gpu.scores")
        let candBMaxBuf = try makePrivateBuffer(
            device: device, byteCount: capacity * f32,
            label: "minirun.v41ggml.idx_gpu.cand_bmax")
        let candBlockMaskBuf = try makePrivateBuffer(
            device: device, byteCount: capacity,
            label: "minirun.v41ggml.idx_gpu.cand_mask")
        let compIdxsBuf = try makePrivateBuffer(
            device: device, byteCount: Swift.max(1, c.indexTopK) * f32,
            label: "minirun.v41ggml.idx_gpu.comp_idxs")
        let compOffsBuf = try makePrivateBuffer(
            device: device, byteCount: 16,
            label: "minirun.v41ggml.idx_gpu.comp_offs")
        let compCountsBuf = try makePrivateBuffer(
            device: device, byteCount: 16,
            label: "minirun.v41ggml.idx_gpu.comp_counts")
        return GPUIndexerState(
            minRatio: minRatio,
            capacity: capacity,
            scoresBuf: scoresBuf,
            candBMaxBuf: candBMaxBuf,
            candBlockMaskBuf: candBlockMaskBuf,
            compIdxsBuf: compIdxsBuf,
            compOffsBuf: compOffsBuf,
            compCountsBuf: compCountsBuf)
    }

    private static func allocateKVSourceState(
        device: MTLDevice,
        config c: DeepSeekV41Config,
        layer il: Int,
        ratio: Int,
        capacity: Int
    ) throws -> KVSourceState {
        let f32 = MemoryLayout<Float>.stride
        let compBuf = try makeBuffer(
            device: device, byteCount: capacity * c.attentionHeadDimension * f32,
            label: "minirun.v41ggml.comp_kv.\(il)")
        let idxBuf = try makeBuffer(
            device: device, byteCount: capacity * c.indexHeadDimension * f32,
            label: "minirun.v41ggml.idx_k.\(il)")
        var pKVA: MTLBuffer? = nil
        var pKVB: MTLBuffer? = nil
        var pScA: MTLBuffer? = nil
        var pScB: MTLBuffer? = nil
        if ratio > 1 {
            let pBytes = ratio * c.attentionHeadDimension * f32
            pKVA = try makeZeroedBuffer(device: device, byteCount: pBytes, label: "minirun.v41ggml.comp_pkva.\(il)")
            pKVB = try makeZeroedBuffer(device: device, byteCount: pBytes, label: "minirun.v41ggml.comp_pkvb.\(il)")
            pScA = try makeZeroedBuffer(device: device, byteCount: pBytes, label: "minirun.v41ggml.comp_psca.\(il)")
            pScB = try makeZeroedBuffer(device: device, byteCount: pBytes, label: "minirun.v41ggml.comp_pscb.\(il)")
        }
        return KVSourceState(
            ratio: ratio,
            capacity: capacity,
            compKVCache: compBuf,
            indexKCache: idxBuf,
            pendingKVA: pKVA,
            pendingKVB: pKVB,
            pendingScoreA: pScA,
            pendingScoreB: pScB)
    }

    private func readFloatBuffer(_ buffer: MTLBuffer, count: Int) -> [Float] {
        autoreleasepool { () -> [Float] in
            let ptr = buffer.contents().bindMemory(to: Float.self, capacity: count)
            return Array(UnsafeBufferPointer(start: ptr, count: count))
        }
    }

    private func readUInt32Buffer(_ buffer: MTLBuffer, count: Int) -> [UInt32] {
        autoreleasepool { () -> [UInt32] in
            let ptr = buffer.contents().bindMemory(to: UInt32.self, capacity: count)
            return Array(UnsafeBufferPointer(start: ptr, count: count))
        }
    }

    private func writeUInt32Buffer(_ buffer: MTLBuffer, values: [UInt32]) {
        autoreleasepool { () -> Void in
            let ptr = buffer.contents().bindMemory(to: UInt32.self, capacity: values.count)
            for i in 0..<values.count {
                ptr[i] = values[i]
            }
        }
    }

    // MARK: - Internal Test Seam for the Sequence State

    /// The bits of everything a later pass can read, by name: every layer's window ring, and
    /// each KV source's filled compressed rows, index keys and pending group.
    internal func sequenceStateForTesting() -> [String: [UInt32]] {
        let f32 = MemoryLayout<Float>.stride
        var state: [String: [UInt32]] = [
            "position": [UInt32(_position)],
            "engram history": engramPrevTokens.map { UInt32($0) },
        ]
        for (il, ring) in windowRings {
            state["layer \(il) window ring"] = readUInt32Buffer(ring, count: ring.length / f32)
        }
        for (il, source) in kvSourceStates {
            let rows = _position / source.ratio
            state["layer \(il) compressed KV"] = readUInt32Buffer(
                source.compKVCache, count: rows * config.attentionHeadDimension)
            state["layer \(il) index keys"] = readUInt32Buffer(
                source.indexKCache, count: rows * config.indexHeadDimension)
            if let kv = source.pendingKVIn, let score = source.pendingScoreIn {
                state["layer \(il) pending KV"] = readUInt32Buffer(kv, count: kv.length / f32)
                state["layer \(il) pending score"] = readUInt32Buffer(score, count: score.length / f32)
            }
        }
        return state
    }

    // MARK: - Internal Test Seam for GPU Top-K Router Verification

    internal func runRouteTopKForTesting(
        logits: [Float],
        bias: [Float],
        topK: Int,
        normalizeTopK: Bool,
        routingScale: Float,
        biasAsBF16: Bool = false
    ) throws -> (ids: [Int], weights: [Float]) {
        guard !isShutDown, _pipelines != nil else { throw DeepSeekV41GGMLPassError.shutDown }
        precondition(logits.count == bias.count)
        let E = logits.count
        let K = Swift.min(topK, E)
        let logitsBuf = try Self.makeFloatBuffer(
            device: device, values: logits, label: "minirun.v41ggml.test_route_logits")
        let biasBuf: MTLBuffer
        if biasAsBF16 {
            let bf16Vals: [UInt16] = bias.map { (v: Float) -> UInt16 in
                let bits = v.bitPattern
                if v.isNaN { return 0x7FC0 }
                let lsb = (bits >> 16) & 1
                return UInt16(((bits &+ 0x7FFF &+ lsb) >> 16) & 0xFFFF)
            }
            let bytes = Swift.max(16, bf16Vals.count * MemoryLayout<UInt16>.stride)
            biasBuf = try Self.makeBuffer(
                device: device, byteCount: bytes, label: "minirun.v41ggml.test_route_bias_bf16")
            bf16Vals.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
                guard let src = raw.baseAddress, raw.count > 0 else { return }
                memcpy(biasBuf.contents(), src, raw.count)
            }
        } else {
            biasBuf = try Self.makeFloatBuffer(
                device: device, values: bias, label: "minirun.v41ggml.test_route_bias_f32")
        }
        let slotsBuf = try Self.makeBuffer(
            device: device,
            byteCount: Swift.max(16, K * MemoryLayout<UInt32>.stride),
            label: "minirun.v41ggml.test_route_slots")
        let weightsBuf = try Self.makeBuffer(
            device: device,
            byteCount: Swift.max(16, K * MemoryLayout<Float>.stride),
            label: "minirun.v41ggml.test_route_weights")
        var p: RouteTopKParamsTuple = (
            0, 0,
            UInt32(E), UInt32(topK),
            biasAsBF16 ? 1 : 0,
            normalizeTopK ? 1 : 0,
            routingScale,
            0
        )
        try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
            encoder.setComputePipelineState(activePipelines.routeTopK)
            encoder.setBuffer(logitsBuf, offset: 0, index: 0)
            encoder.setBuffer(biasBuf, offset: 0, index: 1)
            encoder.setBuffer(slotsBuf, offset: 0, index: 2)
            encoder.setBuffer(weightsBuf, offset: 0, index: 3)
            encoder.setBytes(&p, length: MemoryLayout<RouteTopKParamsTuple>.stride, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        let ids = readUInt32Buffer(slotsBuf, count: K).map { Int($0) }
        let weights = readFloatBuffer(weightsBuf, count: K)
        return (ids, weights)
    }

    internal static func routeTokenReference(
        logits: [Float],
        bias: [Float],
        topK: Int,
        normalizeTopK: Bool,
        routingScale: Float
    ) -> (ids: [Int], weights: [Float]) {
        routeToken(
            logits: logits,
            start: 0,
            bias: bias,
            topK: topK,
            normalizeTopK: normalizeTopK,
            routingScale: routingScale)
    }

    // MARK: - Internal Test Seams for GPU Sparse-Indexer Top-K & GPU 2-Stage Argmax

    internal func runGPUIndexerSelectForTesting(
        scores: [Float],
        nVis: Int,
        topK: Int,
        candidateBlockSize: Int,
        candidateTopKBlocks: Int,
        isCandidateSource: Bool,
        usesCandidate: Bool,
        priorCandidateBlockMask: [UInt8]? = nil
    ) throws -> (indices: [Int], candidateBlockMask: [UInt8]) {
        guard !isShutDown, _pipelines != nil else { throw DeepSeekV41GGMLPassError.shutDown }
        let nComp = scores.count
        let bs = Swift.max(1, candidateBlockSize)
        let nBlk = Swift.max(1, (nComp + bs - 1) / bs)
        let f32 = MemoryLayout<Float>.stride

        let scoresBuf = try Self.makeFloatBuffer(
            device: device, values: scores, label: "minirun.v41ggml.test_idx_scores")
        let bmaxBuf = try Self.makeBuffer(
            device: device, byteCount: nBlk * f32, label: "minirun.v41ggml.test_idx_bmax")
        let candMaskBuf = try Self.makeZeroedBuffer(
            device: device, byteCount: nBlk, label: "minirun.v41ggml.test_idx_cand_mask")
        if let prior = priorCandidateBlockMask, !prior.isEmpty {
            prior.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
                guard let src = raw.baseAddress else { return }
                memcpy(candMaskBuf.contents(), src, Swift.min(raw.count, candMaskBuf.length))
            }
        }
        let idxsBuf = try Self.makeBuffer(
            device: device, byteCount: Swift.max(1, topK) * f32,
            label: "minirun.v41ggml.test_idx_out_idxs")
        let offsBuf = try Self.makeBuffer(
            device: device, byteCount: 16, label: "minirun.v41ggml.test_idx_out_offs")
        let countsBuf = try Self.makeBuffer(
            device: device, byteCount: 16, label: "minirun.v41ggml.test_idx_out_counts")

        var p: IndexerSelectParamsTuple = (
            UInt32(nComp),
            UInt32(nVis),
            UInt32(topK),
            UInt32(bs),
            UInt32((nComp + bs - 1) / bs),
            UInt32(candidateTopKBlocks),
            usesCandidate ? 1 : 0,
            0
        )

        try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
            if isCandidateSource {
                encoder.setComputePipelineState(activePipelines.indexerCandBMax)
                encoder.setBuffer(scoresBuf, offset: 0, index: 0)
                encoder.setBuffer(bmaxBuf, offset: 0, index: 1)
                encoder.setBytes(&p, length: MemoryLayout<IndexerSelectParamsTuple>.stride, index: 2)
                dispatch1D(encoder: encoder, count: (nComp + bs - 1) / bs)

                barrier(encoder)
                encoder.setComputePipelineState(activePipelines.indexerCandSelect)
                encoder.setBuffer(bmaxBuf, offset: 0, index: 0)
                encoder.setBuffer(candMaskBuf, offset: 0, index: 1)
                encoder.setBytes(&p, length: MemoryLayout<IndexerSelectParamsTuple>.stride, index: 2)
                encoder.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                barrier(encoder)
            }
            encoder.setComputePipelineState(activePipelines.indexerTopKSelect)
            encoder.setBuffer(scoresBuf, offset: 0, index: 0)
            encoder.setBuffer(candMaskBuf, offset: 0, index: 1)
            encoder.setBuffer(idxsBuf, offset: 0, index: 2)
            encoder.setBuffer(offsBuf, offset: 0, index: 3)
            encoder.setBuffer(countsBuf, offset: 0, index: 4)
            encoder.setBytes(&p, length: MemoryLayout<IndexerSelectParamsTuple>.stride, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        let off = Int(readUInt32Buffer(offsBuf, count: 1)[0])
        let cnt = Int(readUInt32Buffer(countsBuf, count: 1)[0])
        precondition(off == 0)
        let idxs = cnt > 0 ? readUInt32Buffer(idxsBuf, count: cnt).map { Int($0) } : []
        let actualBlkCount = (nComp + bs - 1) / bs
        let maskOut: [UInt8] = autoreleasepool { () -> [UInt8] in
            let ptr = candMaskBuf.contents().bindMemory(to: UInt8.self, capacity: actualBlkCount)
            return Array(UnsafeBufferPointer(start: ptr, count: actualBlkCount))
        }
        return (idxs, maskOut)
    }

    internal static func cpuIndexerSelectReference(
        scores: [Float],
        nVis: Int,
        topK: Int,
        candidateBlockSize: Int,
        candidateTopKBlocks: Int,
        isCandidateSource: Bool,
        usesCandidate: Bool,
        priorCandidateBlockMask: [UInt8]? = nil
    ) -> (indices: [Int], candidateBlockMask: [UInt8]) {
        let nComp = scores.count
        let bs = Swift.max(1, candidateBlockSize)
        let nBlk = (nComp + bs - 1) / bs
        var candBlockMask = priorCandidateBlockMask ?? [UInt8](repeating: 0, count: nBlk)

        if isCandidateSource {
            let kBlk = Swift.min(candidateTopKBlocks, nBlk)
            var bmax = [Float](repeating: -.infinity, count: nBlk)
            for g in 0..<nComp {
                let b = g / bs
                let s = scores[g]
                if s > bmax[b] { bmax[b] = s }
            }
            if nVis > 0 {
                let newestBlk = (nVis - 1) / bs
                if newestBlk < nBlk && bmax[newestBlk].isFinite {
                    bmax[newestBlk] += 1e30
                }
            }
            let chosenBlocks = topKIndicesFloat(bmax, count: kBlk)
            candBlockMask = [UInt8](repeating: 0, count: nBlk)
            for b in chosenBlocks where bmax[b] > -.infinity {
                candBlockMask[b] = 1
            }
        }

        let kSel = Swift.min(topK, nComp)
        var row = scores
        if usesCandidate {
            for g in 0..<nComp where candBlockMask[g / bs] == 0 {
                row[g] = -.infinity
            }
        }
        let top = topKIndicesFloat(row, count: kSel)
            .filter { $0 < nVis && row[$0] > -.infinity }
            .sorted()
        return (top, candBlockMask)
    }

    internal func runGPUArgmaxForTesting(values: [Float]) throws -> (index: Int, value: Float) {
        guard !isShutDown, _pipelines != nil, workspace != nil else {
            throw DeepSeekV41GGMLPassError.shutDown
        }
        let buf = try Self.makeFloatBuffer(
            device: device, values: values, label: "minirun.v41ggml.test_argmax_in")
        try runPass { (encoder: MTLComputeCommandEncoder) -> Void in
            encodeArgmax(encoder: encoder, logits: buf, count: values.count, inputElemOffset: 0)
        }
        return readArgmaxResult()
    }

    internal static func argmaxReference(_ values: [Float]) -> Int {
        argmax(values)
    }

    // MARK: - Host Routing, Top-K & Argmax

    private static func routeToken(
        logits: [Float],
        start: Int,
        bias: [Float],
        topK K: Int,
        normalizeTopK: Bool,
        routingScale: Float
    ) -> (ids: [Int], weights: [Float]) {
        let E = bias.count
        var scores = [Float](repeating: 0, count: E)
        var ranked = [Float](repeating: 0, count: E)
        for e in 0..<E {
            let x = logits[start + e]
            let sp: Float = x > 20.0 ? x : Foundation.log1p(Foundation.exp(x))
            let s = Foundation.sqrt(sp)
            scores[e] = s
            ranked[e] = s + bias[e]
        }
        let chosen = topKIndicesFloat(ranked, count: K)
        var weights = chosen.map { scores[$0] }
        if normalizeTopK && K > 1 {
            var denom: Float = 0
            for w in weights { denom += w }
            let inv = 1.0 / (denom + 1e-20)
            weights = weights.map { $0 * inv }
        }
        weights = weights.map { $0 * routingScale }
        return (chosen, weights)
    }

    private static func topKIndicesFloat(_ values: [Float], count: Int) -> [Int] {
        guard count > 0 else { return [] }
        let ordered = values.indices.sorted { a, b in
            let va = values[a]
            let vb = values[b]
            if va == vb { return a < b }
            if va.isNaN { return false }
            if vb.isNaN { return true }
            return va > vb
        }
        return Array(ordered.prefix(Swift.min(count, values.count)))
    }

    private static func argmax(_ values: [Float]) -> Int {
        var bestIdx = 0
        var bestVal = -Float.infinity
        for (i, v) in values.enumerated() {
            if v > bestVal {
                bestVal = v
                bestIdx = i
            }
        }
        return bestIdx
    }

    // MARK: - Strict Tensor Binding & Validation

    private static func requireVector(
        _ stream: DeepSeekV41GGMLUnitStreamBuffer,
        name: String,
        expectedDims: [Int]
    ) throws -> DeepSeekV41GGMLTensorBuffer {
        let t = try stream.tensor(name)
        guard t.ggmlType == .f32 || t.ggmlType == .bf16 else {
            throw DeepSeekV41Error.artifact(
                "\(name) must be F32 or BF16 vector, got \(t.ggmlType.name)")
        }
        guard t.ggmlDims == expectedDims else {
            throw DeepSeekV41Error.artifact(
                "\(name) dims \(t.ggmlDims) != expected \(expectedDims)")
        }
        return t
    }

    private static func requireMatrix(
        _ stream: DeepSeekV41GGMLUnitStreamBuffer,
        name: String,
        expectedDims: [Int]
    ) throws -> DeepSeekV41GGMLTensorBuffer {
        let t = try stream.tensor(name)
        guard t.ggmlDims == expectedDims else {
            throw DeepSeekV41Error.artifact(
                "\(name) dims \(t.ggmlDims) != expected \(expectedDims)")
        }
        return t
    }

    private static func decodeHostFloats(_ t: DeepSeekV41GGMLTensorBuffer) throws -> [Float] {
        try autoreleasepool { () throws -> [Float] in
            let count = t.rows * t.cols
            let base = t.buffer.contents().advanced(by: t.byteOffset)
            switch t.ggmlType {
            case .f32:
                var out = [Float](repeating: 0, count: count)
                for i in 0..<count {
                    let off = i * 4
                    let b0 = UInt32(base.load(fromByteOffset: off, as: UInt8.self))
                    let b1 = UInt32(base.load(fromByteOffset: off + 1, as: UInt8.self))
                    let b2 = UInt32(base.load(fromByteOffset: off + 2, as: UInt8.self))
                    let b3 = UInt32(base.load(fromByteOffset: off + 3, as: UInt8.self))
                    out[i] = Float(bitPattern: b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
                }
                return out
            case .bf16:
                var out = [Float](repeating: 0, count: count)
                for i in 0..<count {
                    let off = i * 2
                    let b0 = UInt16(base.load(fromByteOffset: off, as: UInt8.self))
                    let b1 = UInt16(base.load(fromByteOffset: off + 1, as: UInt8.self))
                    out[i] = GGMLQuantReference.bfloat16ToFloat(b0 | (b1 << 8))
                }
                return out
            default:
                throw DeepSeekV41Error.artifact(
                    "\(t.tensor.name) must be F32 or BF16 for host scalar decoding, got \(t.ggmlType.name)")
            }
        }
    }

    private static func bindLayerWeights(
        index il: Int,
        stream: DeepSeekV41GGMLUnitStreamBuffer,
        config c: DeepSeekV41Config
    ) throws -> LayerWeights {
        let p = "blk.\(il)."
        let D = c.hiddenSize
        let H = c.numberOfAttentionHeads
        let Dh = c.attentionHeadDimension
        let qLora = c.queryLowRank
        let oGroups = c.outputGroups
        let oLora = c.outputLowRank
        let groupInDim = (H / oGroups) * Dh
        let hc = c.hyperConnectionMultiplicity
        let hcD = hc * D
        let mixDim = (2 + hc) * hc
        let E = c.routedExpertCount
        let inter = c.expertIntermediateSize
        let idxH = c.indexHeadCount
        let idxD = c.indexHeadDimension
        let ratio = try c.compressionRatio(block: il)

        func bindHC(_ kind: String) throws -> HCWeights {
            HCWeights(
                fn: try requireMatrix(stream, name: p + "hc_\(kind)_fn.weight", expectedDims: [hcD, mixDim]),
                scale: try requireVector(stream, name: p + "hc_\(kind)_scale.weight", expectedDims: [3]),
                base: try requireVector(stream, name: p + "hc_\(kind)_base.weight", expectedDims: [mixDim]))
        }

        let engram: EngramWeights?
        if c.hasEngram(block: il) {
            let engInDim = c.engramRowsPerToken * c.engramHeadDimension
            engram = EngramWeights(
                kv: try requireMatrix(
                    stream, name: p + "engram_kv.weight", expectedDims: [engInDim, (hc + 1) * D]),
                gate: try requireVector(
                    stream, name: p + "engram_gate.weight", expectedDims: [D, hc]))
        } else {
            engram = nil
        }

        let compressor: CompressorWeights?
        if c.keyValueSourceLayers.contains(il) {
            let wgate: DeepSeekV41GGMLTensorBuffer? = ratio > 1
                ? try requireMatrix(stream, name: p + "attn_compressor_gate.weight", expectedDims: [D, Dh])
                : nil
            compressor = CompressorWeights(
                wkv: try requireMatrix(stream, name: p + "attn_compressor_kv.weight", expectedDims: [D, Dh]),
                wgate: wgate,
                norm: try requireVector(stream, name: p + "attn_compressor_norm.weight", expectedDims: [Dh]),
                idxK: try requireMatrix(stream, name: p + "indexer.attn_k.weight", expectedDims: [Dh, idxD]),
                idxKNorm: try requireVector(stream, name: p + "indexer.k_norm.weight", expectedDims: [idxD]))
        } else {
            compressor = nil
        }

        let indexerQuery: IndexerQueryWeights?
        if c.indexSourceLayers.contains(il) {
            indexerQuery = IndexerQueryWeights(
                idxQB: try requireMatrix(
                    stream, name: p + "indexer.attn_q_b.weight", expectedDims: [qLora, idxH * idxD]),
                idxProj: try requireMatrix(
                    stream, name: p + "indexer.proj.weight", expectedDims: [D, idxH]))
        } else {
            indexerQuery = nil
        }

        let woa = try requireMatrix(
            stream, name: p + "attn_output_a.weight", expectedDims: [groupInDim, oLora, oGroups])
        let woaGroupBytes = try oLora * woa.ggmlType.rowBytes(cols: groupInDim)

        let attn = AttentionWeights(
            norm: try requireVector(stream, name: p + "attn_norm.weight", expectedDims: [D]),
            sinks: try requireVector(stream, name: p + "attn_sinks.weight", expectedDims: [H]),
            wqa: try requireMatrix(stream, name: p + "attn_q_a.weight", expectedDims: [D, qLora]),
            qaNorm: try requireVector(stream, name: p + "attn_q_a_norm.weight", expectedDims: [qLora]),
            wqb: try requireMatrix(stream, name: p + "attn_q_b.weight", expectedDims: [qLora, H * Dh]),
            wkv: try requireMatrix(stream, name: p + "attn_kv.weight", expectedDims: [D, Dh]),
            kvNorm: try requireVector(stream, name: p + "attn_kv_a_norm.weight", expectedDims: [Dh]),
            woa: woa,
            woaGroupBytes: woaGroupBytes,
            wob: try requireMatrix(stream, name: p + "attn_output_b.weight", expectedDims: [oGroups * oLora, D]),
            compressor: compressor,
            indexerQuery: indexerQuery)

        let biasTensor = try requireVector(stream, name: p + "exp_probs_b.bias", expectedDims: [E])
        let routerBias = try decodeHostFloats(biasTensor)

        let moe = MoEWeights(
            norm: try requireVector(stream, name: p + "ffn_norm.weight", expectedDims: [D]),
            router: try requireMatrix(stream, name: p + "ffn_gate_inp.weight", expectedDims: [D, E]),
            routerBiasTensor: biasTensor,
            routerBias: routerBias,
            sharedGate: try requireMatrix(stream, name: p + "ffn_gate_shexp.weight", expectedDims: [D, inter]),
            sharedUp: try requireMatrix(stream, name: p + "ffn_up_shexp.weight", expectedDims: [D, inter]),
            sharedDown: try requireMatrix(stream, name: p + "ffn_down_shexp.weight", expectedDims: [inter, D]))

        return LayerWeights(
            index: il,
            stream: stream,
            engram: engram,
            hcAttn: try bindHC("attn"),
            attn: attn,
            hcFfn: try bindHC("ffn"),
            moe: moe)
    }

    private static func buildPipelines(runtime: NativeMetalRuntime, headDim: Int) throws -> Pipelines {
        Pipelines(
            linearDense: try runtime.pipeline("dsv41_ggml_linear_dense"),
            linearDenseShared: try runtime.pipeline("dsv41_ggml_linear_dense_shared"),
            linearDenseIndexed: try runtime.pipeline("v41_ggml_linear_dense_indexed"),
            embedDenseToHC: try runtime.pipeline("dsv41_ggml_embed_dense_to_hc"),
            embedQ5KToHC: try runtime.pipeline("dsv41_ggml_embed_q5_k_to_hc"),
            rmsNorm: try runtime.pipeline("dsv41_ggml_rms_norm"),
            hcInvRMS: try runtime.pipeline("dsv41_ggml_hc_inv_rms"),
            hcSplitSinkhorn: try runtime.pipeline("dsv41_ggml_hc_split_sinkhorn"),
            hcPre: try runtime.pipeline("dsv41_ggml_hc_pre"),
            hcPost: try runtime.pipeline("dsv41_ggml_hc_post"),
            engramGateAdd: try runtime.pipeline("dsv41_ggml_engram_gate_add"),
            ropeTail: try runtime.pipeline("dsv41_ggml_rope_tail"),
            windowAssemble: try runtime.pipeline("dsv41_ggml_window_assemble"),
            windowUpdateRing: try runtime.pipeline("dsv41_ggml_window_update_ring"),
            compressorPool: try runtime.pipeline("dsv41_ggml_compressor_pool"),
            scaleInPlace: try runtime.pipeline("dsv41_ggml_scale_inplace"),
            indexerScore: try runtime.pipeline("dsv41_ggml_indexer_score"),
            indexerCandBMax: try runtime.pipeline("v41_ggml_indexer_cand_bmax"),
            indexerCandSelect: try runtime.pipeline("v41_ggml_indexer_cand_select"),
            indexerTopKSelect: try runtime.pipeline("v41_ggml_indexer_topk_select"),
            argmaxStage1: try runtime.pipeline("v41_ggml_argmax_stage1"),
            argmaxStage2: try runtime.pipeline("v41_ggml_argmax_stage2"),
            csa2Attention: try runtime.pipeline(csa2AttentionKernel(headDim: headDim)),
            transposeTGDToGTD: try runtime.pipeline("dsv41_ggml_transpose_tgd_to_gtd"),
            transposeGTDToTGD: try runtime.pipeline("dsv41_ggml_transpose_gtd_to_tgd"),
            swigluClamp: try runtime.pipeline("dsv41_ggml_swiglu_clamp"),
            weightedReduceAdd: try runtime.pipeline("v41_ggml_weighted_reduce_add"),
            routeTopK: try runtime.pipeline("v41_ggml_route_topk"))
    }

    private static func makeBuffer(
        device: MTLDevice, byteCount: Int, label: String
    ) throws -> MTLBuffer {
        let len = Swift.max(16, byteCount)
        guard let buf = device.makeBuffer(length: len, options: .storageModeShared) else {
            throw DeepSeekV41GGMLPassError.allocationFailed(label: label, bytes: len)
        }
        buf.label = label
        return buf
    }

    private static func makePrivateBuffer(
        device: MTLDevice, byteCount: Int, label: String
    ) throws -> MTLBuffer {
        let len = Swift.max(16, byteCount)
        guard let buf = device.makeBuffer(length: len, options: .storageModePrivate) else {
            throw DeepSeekV41GGMLPassError.allocationFailed(label: label, bytes: len)
        }
        buf.label = label
        return buf
    }

    private static func makeZeroedBuffer(
        device: MTLDevice, byteCount: Int, label: String
    ) throws -> MTLBuffer {
        let buf = try makeBuffer(device: device, byteCount: byteCount, label: label)
        autoreleasepool { () -> Void in
            memset(buf.contents(), 0, buf.length)
        }
        return buf
    }

    private static func makeFloatBuffer(
        device: MTLDevice, values: [Float], label: String
    ) throws -> MTLBuffer {
        let bytes = Swift.max(16, values.count * MemoryLayout<Float>.stride)
        let buf = try makeBuffer(device: device, byteCount: bytes, label: label)
        autoreleasepool { () -> Void in
            values.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
                guard let src = raw.baseAddress, raw.count > 0 else { return }
                memcpy(buf.contents(), src, raw.count)
            }
        }
        return buf
    }

    private static func makeUInt32Buffer(
        device: MTLDevice, values: [UInt32], label: String
    ) throws -> MTLBuffer {
        let bytes = Swift.max(16, values.count * MemoryLayout<UInt32>.stride)
        let buf = try makeBuffer(device: device, byteCount: bytes, label: label)
        autoreleasepool { () -> Void in
            values.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
                guard let src = raw.baseAddress, raw.count > 0 else { return }
                memcpy(buf.contents(), src, raw.count)
            }
        }
        return buf
    }

    // MARK: - Wave B-2 Metal Kernels (GPU Sparse-Indexer Top-K & 2-Stage Argmax)

    private static let waveB2MetalSource = #"""
        // `DeepSeekV41GGMLGapFiller`: time on the GPU, each operation needs the one before.
        kernel void v41_ggml_gap_fill(
            device float*   out        [[buffer(0)]],
            constant uint&  operations [[buffer(1)]],
            uint tid [[thread_position_in_grid]]
        ) {
            float v = out[tid];
            for (uint k = 0; k < operations; ++k) v = fma(v, 0.999f, 0.001f);
            out[tid] = v;
        }

        // =====================================================================
        // 14. Native GPU Sparse-Indexer Candidate & Top-K Selection (T = 1)
        // =====================================================================

        // 32 bytes
        struct DSV41IndexerSelectParams {
            uint32_t n_comp;
            uint32_t n_vis;
            uint32_t top_k;
            uint32_t block_size;
            uint32_t n_blk;
            uint32_t cand_top_k_blocks;
            uint32_t uses_cand;
            uint32_t pad0;
        };

        // Order-preserving bijection from IEEE-754 float32 (> -INFINITY, non-NaN)
        // to uint32_t, normalizing -0.0f to +0.0f so equal values share one key.
        inline uint32_t dsv41_float_to_ordered_u32(float v) {
            if (v == 0.0f) v = 0.0f;
            uint32_t bits = as_type<uint32_t>(v);
            uint32_t mask = ((bits & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
            return bits ^ mask;
        }

        // Exclusive prefix sum across 256 threads (8 simdgroups).
        // `sg_totals` must have length 9. Uniform across all 256 threads.
        inline uint dsv41_tg_prefix_sum256(
            uint val,
            uint tid,
            threadgroup uint* sg_totals,
            thread uint& total_out
        ) {
            const uint lane = tid & 31u;
            const uint sg_id = tid >> 5;
            uint lane_excl = simd_prefix_exclusive_sum(val);
            if (lane == 31u) {
                sg_totals[sg_id] = lane_excl + val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                uint t = (lane < 8u) ? sg_totals[lane] : 0u;
                uint sg_excl = simd_prefix_exclusive_sum(t);
                if (lane < 8u) {
                    sg_totals[lane] = sg_excl;
                }
                if (lane == 7u) {
                    sg_totals[8] = sg_excl + t;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint result = sg_totals[sg_id] + lane_excl;
            total_out = sg_totals[8];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return result;
        }

        // Level-1 candidate block max reduction (`candidate_source_layer`).
        kernel void v41_ggml_indexer_cand_bmax(
            device const float* scores [[buffer(0)]],
            device float*       bmax   [[buffer(1)]],
            constant DSV41IndexerSelectParams& p [[buffer(2)]],
            uint b [[thread_position_in_grid]]
        ) {
            if (b >= p.n_blk) return;
            const uint bs = max(p.block_size, 1u);
            const uint g_start = b * bs;
            const uint g_end = min(g_start + bs, min(p.n_comp, p.n_vis));
            float m = -INFINITY;
            for (uint g = g_start; g < g_end; ++g) {
                float s = scores[g];
                if (s > m) {
                    m = s;
                }
            }
            if (p.n_vis > 0u) {
                const uint newest_blk = (p.n_vis - 1u) / bs;
                if (b == newest_blk && isfinite(m)) {
                    m += 1e30f;
                }
            }
            bmax[b] = m;
        }

        // Level-1 candidate block top-K selection (exact deterministic lowest-block tie-break).
        // Grid: (1, 1, 1), TG: (256, 1, 1).
        kernel void v41_ggml_indexer_cand_select(
            device const float* bmax            [[buffer(0)]],
            device uchar*       cand_block_mask [[buffer(1)]],
            constant DSV41IndexerSelectParams& p [[buffer(2)]],
            uint tid [[thread_position_in_threadgroup]]
        ) {
            const uint N = p.n_blk;
            const uint K = min(p.cand_top_k_blocks, N);
            for (uint b = tid; b < N; b += 256u) {
                cand_block_mask[b] = 0u;
            }
            if (N == 0u || K == 0u) return;

            if (N <= K) {
                for (uint b = tid; b < N; b += 256u) {
                    if (bmax[b] > -INFINITY) {
                        cand_block_mask[b] = 1u;
                    }
                }
                return;
            }

            threadgroup atomic_uint hist[256];
            threadgroup uint shared_state[4]; // [0]=prefix, [1]=remaining, [2]=greater_count, [3]=mode
            threadgroup uint sg_totals[9];

            if (tid == 0u) {
                shared_state[0] = 0u;
                shared_state[1] = K;
                shared_state[2] = 0u;
                shared_state[3] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pass = 0u; pass < 4u; ++pass) {
                const uint shift = 24u - pass * 8u;
                const uint prefix_mask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (32u - pass * 8u));
                const uint prefix = shared_state[0];

                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint b = tid; b < N; b += 256u) {
                    float v = bmax[b];
                    if (v > -INFINITY) {
                        uint key = dsv41_float_to_ordered_u32(v);
                        if ((key & prefix_mask) == prefix) {
                            atomic_fetch_add_explicit(
                                &hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0u) {
                    if (pass == 0u) {
                        uint valid_total = 0u;
                        for (uint bin = 0u; bin < 256u; ++bin) {
                            valid_total += atomic_load_explicit(&hist[bin], memory_order_relaxed);
                        }
                        if (valid_total == 0u) {
                            shared_state[3] = 1u;
                        } else if (valid_total <= K) {
                            shared_state[3] = 2u;
                        }
                    }
                    if (shared_state[3] == 0u) {
                        uint rem = shared_state[1];
                        uint gcnt = shared_state[2];
                        for (int bin = 255; bin >= 0; --bin) {
                            uint cnt = atomic_load_explicit(&hist[uint(bin)], memory_order_relaxed);
                            if (cnt >= rem) {
                                shared_state[0] = prefix | (uint(bin) << shift);
                                shared_state[1] = rem;
                                shared_state[2] = gcnt;
                                break;
                            } else {
                                rem -= cnt;
                                gcnt += cnt;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (shared_state[3] != 0u) break;
            }

            const uint mode = shared_state[3];
            if (mode == 1u) return;
            if (mode == 2u) {
                for (uint b = tid; b < N; b += 256u) {
                    if (bmax[b] > -INFINITY) {
                        cand_block_mask[b] = 1u;
                    }
                }
                return;
            }

            const uint thresh_key = shared_state[0];
            const uint ties_needed = K - shared_state[2];
            uint running_ties = 0u;
            for (uint base = 0u; base < N; base += 256u) {
                uint b = base + tid;
                bool valid = false;
                uint key = 0u;
                if (b < N) {
                    float v = bmax[b];
                    if (v > -INFINITY) {
                        valid = true;
                        key = dsv41_float_to_ordered_u32(v);
                    }
                }
                bool is_greater = valid && (key > thresh_key);
                bool is_tie = valid && (key == thresh_key);
                uint tile_ties = 0u;
                uint tie_rank = dsv41_tg_prefix_sum256(
                    is_tie ? 1u : 0u, tid, sg_totals, tile_ties);
                if (is_greater || (is_tie && (running_ties + tie_rank) < ties_needed)) {
                    cand_block_mask[b] = 1u;
                }
                running_ties += tile_ties;
            }
        }

        inline bool dsv41_idx_load_valid(
            uint g,
            uint n_limit,
            uint uses_cand,
            uint bs,
            device const float* scores,
            device const uchar* cand_block_mask,
            thread uint& key_out
        ) {
            if (g >= n_limit) return false;
            if (uses_cand != 0u && cand_block_mask[g / bs] == 0u) return false;
            float v = scores[g];
            if (!(v > -INFINITY)) return false;
            key_out = dsv41_float_to_ordered_u32(v);
            return true;
        }

        // Exact deterministic top-K sparse-indexer selection (lowest index wins ties),
        // emitting selected indices in strictly ascending order into out_idxs[0 ..< count].
        // Grid: (1, 1, 1), TG: (256, 1, 1).
        kernel void v41_ggml_indexer_topk_select(
            device const float* scores          [[buffer(0)]],
            device const uchar* cand_block_mask [[buffer(1)]],
            device uint32_t*    out_idxs        [[buffer(2)]],
            device uint32_t*    out_offs        [[buffer(3)]],
            device uint32_t*    out_counts      [[buffer(4)]],
            constant DSV41IndexerSelectParams& p [[buffer(5)]],
            uint tid [[thread_position_in_threadgroup]]
        ) {
            const uint n_limit = min(p.n_comp, p.n_vis);
            const uint K = min(p.top_k, p.n_comp);
            const uint bs = max(p.block_size, 1u);

            if (n_limit == 0u || K == 0u) {
                if (tid == 0u) {
                    out_offs[0] = 0u;
                    out_counts[0] = 0u;
                }
                return;
            }

            threadgroup atomic_uint hist[256];
            threadgroup uint shared_state[4]; // [0]=prefix, [1]=remaining, [2]=greater_count, [3]=mode
            threadgroup uint sg_totals[9];

            bool select_all_valid = (n_limit <= K);
            uint thresh_key = 0u;
            uint ties_needed = 0u;

            if (!select_all_valid) {
                if (tid == 0u) {
                    shared_state[0] = 0u;
                    shared_state[1] = K;
                    shared_state[2] = 0u;
                    shared_state[3] = 0u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint pass = 0u; pass < 4u; ++pass) {
                    const uint shift = 24u - pass * 8u;
                    const uint prefix_mask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (32u - pass * 8u));
                    const uint prefix = shared_state[0];

                    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint g = tid; g < n_limit; g += 256u) {
                        uint key = 0u;
                        if (dsv41_idx_load_valid(
                                g, n_limit, p.uses_cand, bs, scores, cand_block_mask, key))
                        {
                            if ((key & prefix_mask) == prefix) {
                                atomic_fetch_add_explicit(
                                    &hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (tid == 0u) {
                        if (pass == 0u) {
                            uint valid_total = 0u;
                            for (uint bin = 0u; bin < 256u; ++bin) {
                                valid_total += atomic_load_explicit(&hist[bin], memory_order_relaxed);
                            }
                            if (valid_total == 0u) {
                                shared_state[3] = 1u;
                            } else if (valid_total <= K) {
                                shared_state[3] = 2u;
                            }
                        }
                        if (shared_state[3] == 0u) {
                            uint rem = shared_state[1];
                            uint gcnt = shared_state[2];
                            for (int bin = 255; bin >= 0; --bin) {
                                uint cnt = atomic_load_explicit(&hist[uint(bin)], memory_order_relaxed);
                                if (cnt >= rem) {
                                    shared_state[0] = prefix | (uint(bin) << shift);
                                    shared_state[1] = rem;
                                    shared_state[2] = gcnt;
                                    break;
                                } else {
                                    rem -= cnt;
                                    gcnt += cnt;
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (shared_state[3] != 0u) break;
                }

                const uint mode = shared_state[3];
                if (mode == 1u) {
                    if (tid == 0u) {
                        out_offs[0] = 0u;
                        out_counts[0] = 0u;
                    }
                    return;
                } else if (mode == 2u) {
                    select_all_valid = true;
                } else {
                    thresh_key = shared_state[0];
                    ties_needed = K - shared_state[2];
                }
            }

            uint running_ties = 0u;
            uint running_out = 0u;
            for (uint base = 0u; base < n_limit; base += 256u) {
                uint g = base + tid;
                uint key = 0u;
                bool valid = dsv41_idx_load_valid(
                    g, n_limit, p.uses_cand, bs, scores, cand_block_mask, key);
                bool is_sel = false;
                if (select_all_valid) {
                    is_sel = valid;
                } else {
                    bool is_greater = valid && (key > thresh_key);
                    bool is_tie = valid && (key == thresh_key);
                    uint tile_ties = 0u;
                    uint tie_rank = dsv41_tg_prefix_sum256(
                        is_tie ? 1u : 0u, tid, sg_totals, tile_ties);
                    is_sel = is_greater || (is_tie && (running_ties + tie_rank) < ties_needed);
                    running_ties += tile_ties;
                }
                uint tile_sel = 0u;
                uint out_rank = dsv41_tg_prefix_sum256(
                    is_sel ? 1u : 0u, tid, sg_totals, tile_sel);
                if (is_sel) {
                    out_idxs[running_out + out_rank] = g;
                }
                running_out += tile_sel;
            }
            if (tid == 0u) {
                out_offs[0] = 0u;
                out_counts[0] = running_out;
            }
        }

        // =====================================================================
        // 15. GPU 2-Stage Argmax (Deterministic Lowest-ID Tie-Break, NaN/Inf-Safe)
        // =====================================================================

        // 16 bytes
        struct DSV41ArgmaxParams {
            uint32_t count;
            uint32_t num_groups;
            uint32_t input_elem_offset;
            uint32_t pad0;
        };

        inline bool dsv41_argmax_beats(float cand_v, uint cand_i, float best_v, uint best_i) {
            if (cand_i == 0xFFFFFFFFu) return false;
            if (best_i == 0xFFFFFFFFu) return true;
            return (cand_v > best_v) || (cand_v == best_v && cand_i < best_i);
        }

        // Stage 1: Grid (num_groups, 1, 1), TG (256, 1, 1), num_groups <= 256.
        kernel void v41_ggml_argmax_stage1(
            device const float* input        [[buffer(0)]],
            device float*       partial_vals [[buffer(1)]],
            device uint32_t*    partial_idxs [[buffer(2)]],
            constant DSV41ArgmaxParams& p    [[buffer(3)]],
            uint tgpig [[threadgroup_position_in_grid]],
            uint tid   [[thread_position_in_threadgroup]]
        ) {
            if (tgpig >= p.num_groups) return;
            threadgroup float sg_val[8];
            threadgroup uint  sg_idx[8];

            device const float* x = input + uint64_t(p.input_elem_offset);
            const uint stride = p.num_groups * 256u;
            float best_v = -INFINITY;
            uint  best_i = 0xFFFFFFFFu;

            for (uint i = tgpig * 256u + tid; i < p.count; i += stride) {
                float v = x[i];
                if (v > -INFINITY) {
                    if (dsv41_argmax_beats(v, i, best_v, best_i)) {
                        best_v = v;
                        best_i = i;
                    }
                }
            }

            const uint lane = tid & 31u;
            const uint sg_id = tid >> 5;
            for (uint off = 16u; off > 0u; off >>= 1u) {
                float ov = simd_shuffle_down(best_v, off);
                uint  oi = simd_shuffle_down(best_i, off);
                if (dsv41_argmax_beats(ov, oi, best_v, best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0u) {
                sg_val[sg_id] = best_v;
                sg_idx[sg_id] = best_i;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id == 0u) {
                float bv = (lane < 8u) ? sg_val[lane] : -INFINITY;
                uint  bi = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
                for (uint off = 4u; off > 0u; off >>= 1u) {
                    float ov = simd_shuffle_down(bv, off);
                    uint  oi = simd_shuffle_down(bi, off);
                    if (dsv41_argmax_beats(ov, oi, bv, bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0u) {
                    partial_vals[tgpig] = bv;
                    partial_idxs[tgpig] = bi;
                }
            }
        }

        // Stage 2: Grid (1, 1, 1), TG (256, 1, 1).
        kernel void v41_ggml_argmax_stage2(
            device const float*    partial_vals [[buffer(0)]],
            device const uint32_t* partial_idxs [[buffer(1)]],
            device uint32_t*       out_result   [[buffer(2)]],
            constant DSV41ArgmaxParams& p       [[buffer(3)]],
            uint tid [[thread_position_in_threadgroup]]
        ) {
            threadgroup float sg_val[8];
            threadgroup uint  sg_idx[8];

            float best_v = (tid < p.num_groups) ? partial_vals[tid] : -INFINITY;
            uint  best_i = (tid < p.num_groups) ? partial_idxs[tid] : 0xFFFFFFFFu;

            const uint lane = tid & 31u;
            const uint sg_id = tid >> 5;
            for (uint off = 16u; off > 0u; off >>= 1u) {
                float ov = simd_shuffle_down(best_v, off);
                uint  oi = simd_shuffle_down(best_i, off);
                if (dsv41_argmax_beats(ov, oi, best_v, best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0u) {
                sg_val[sg_id] = best_v;
                sg_idx[sg_id] = best_i;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id == 0u) {
                float bv = (lane < 8u) ? sg_val[lane] : -INFINITY;
                uint  bi = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
                for (uint off = 4u; off > 0u; off >>= 1u) {
                    float ov = simd_shuffle_down(bv, off);
                    uint  oi = simd_shuffle_down(bi, off);
                    if (dsv41_argmax_beats(ov, oi, bv, bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0u) {
                    if (bi == 0xFFFFFFFFu) {
                        out_result[0] = 0u;
                        out_result[1] = as_type<uint32_t>(-INFINITY);
                    } else {
                        out_result[0] = bi;
                        out_result[1] = as_type<uint32_t>(bv);
                    }
                }
            }
        }
        """#
}

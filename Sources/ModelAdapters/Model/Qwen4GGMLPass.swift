import Darwin
import Foundation
import Metal
import StorageCore
#if canImport(UIKit)
    import UIKit
#endif

/// Errors thrown by ``Qwen4GGMLPass``.
public enum Qwen4GGMLPassError: Error, CustomStringConvertible, LocalizedError, Equatable {
    case metalUnavailable
    case configuration(String)
    case unsupportedGeometry(String)
    case allocationFailed(label: String, bytes: Int)
    case commandBufferFailed(String)
    case shutDown

    public var description: String {
        switch self {
        case .metalUnavailable:
            return "Qwen4GGMLPass: Metal device or shader compilation unavailable"
        case .configuration(let detail):
            return "Qwen4GGMLPass configuration: \(detail)"
        case .unsupportedGeometry(let detail):
            return "Qwen4GGMLPass geometry: \(detail)"
        case .allocationFailed(let label, let bytes):
            return "Qwen4GGMLPass: failed to allocate \(bytes)-byte Metal buffer '\(label)'"
        case .commandBufferFailed(let detail):
            return "Qwen4GGMLPass: Metal command buffer failed: \(detail)"
        case .shutDown:
            return "Qwen4GGMLPass: runtime has been shut down"
        }
    }

    public var errorDescription: String? { description }
}

/// Complete zero-MLX native Metal forward and stateful decode engine for
/// `qwen4_moe_container` `format_version: 3` (`layout: "gguf"`) GSQ-RCO
/// containers.
///
/// Executes the complete `qwen4exp.cpp` trunk pass directly from verbatim
/// 16 KiB-aligned GGML/BF16/F32 dense stream buffers (zero BF16 dense
/// dequantization inflation), `EXPB` v3 heterogeneous routed experts via
/// ``GGMLExpertSlabPool`` (both streaming SLRU and full-residency modes),
/// zero-copy `MNRNENG1` v3 4 KiB PLE n-gram pages, and resident or streamed
/// `Q6_K` `output.weight` head windows.
///
/// Links only `Darwin`, `Foundation`, `Metal`, and `StorageCore` (zero `MLX`,
/// zero `MLXBridge`).
public final class Qwen4GGMLPass: @unchecked Sendable {
    /// How the `Q6_K` output head (`output.weight`) is read and executed.
    public enum HeadMode: Sendable, Equatable {
        /// Hold the full `output.weight` tensor in one resident page-aligned `MTLBuffer`.
        case resident
        /// Stream contiguous `windowRows`-row slices of `output.weight` via
        /// `pread` without holding the full head resident.
        case streamed(windowRows: Int)
    }

    /// Runtime configuration for ``Qwen4GGMLPass``.
    public struct Configuration: Sendable, Equatable {
        /// Default maximum verify batch width (`1` pending + `4` drafts = `5` rows).
        public static let defaultMaxVerifyTokens = 5
        /// Default concurrent reader queue depth for ``GGMLExpertSlabPool``.
        public static let defaultExpertQueueDepth = 16
        /// Default value for ``enableSLRUOverlap`` (`MINIRUN_GGML_OVERLAP=0|1`, default `1`).
        public static var defaultEnableSLRUOverlap: Bool {
            ProcessInfo.processInfo.environment["MINIRUN_GGML_OVERLAP"] != "0"
        }
        /// Default value for ``enableConcurrentEncoder`` (`MINIRUN_GGML_CONCURRENT=0|1`, default `1`).
        public static var defaultEnableConcurrentEncoder: Bool {
            ProcessInfo.processInfo.environment["MINIRUN_GGML_CONCURRENT"] != "0"
        }
        /// Default value for ``pollsRouterSignal``: on for macOS, off elsewhere, where the
        /// battery and the heat of a busy core count for more.
        public static var defaultPollsRouterSignal: Bool {
            #if os(macOS)
            return true
            #else
            return false
            #endif
        }
        /// Default value for ``fillsGPUGaps``: on for macOS, off elsewhere (regressed Qwen4 3-bit
        /// streaming decode by 13.8% on iPad19,1 / A20 Pro; see
        /// `docs/experiments/2026-12-29-ipad-a20pro-qwen4-3bit-gap-filler.md`).
        public static var defaultFillsGPUGaps: Bool {
            #if os(macOS)
            return true
            #else
            return false
            #endif
        }

        /// Bytes a pass with default configuration holds for ``fillsGPUGaps``.
        public static func defaultGapFillerBytes(streamsExperts: Bool) -> Int {
            defaultFillsGPUGaps && streamsExperts ? Qwen4GGMLGapFiller.bufferBytes : 0
        }

        /// Routed-expert slab width per layer (`nil` = full residency
        /// `config.routedExpertCount`; `< expertCount` = streaming SLRU).
        public var expertSlabWidth: Int?
        /// Resident full head or streamed row windows.
        public var headMode: HeadMode
        /// Initial KV / indexer cache token capacity per QSA layer (grows dynamically).
        public var initialKVCapacity: Int
        /// Whether ``GGMLExpertSlabPool`` verifies per-expert SHA-256 digests on load.
        public var verifiesExpertDigests: Bool
        /// Whether streamed head/expert descriptors set `F_NOCACHE`.
        public var bypassesFileCache: Bool
        /// Concurrent reader queue depth passed to ``GGMLExpertSlabPool``.
        public var expertQueueDepth: Int
        /// Whether Dual-FD Selective UBC Victim Cache activates on streaming SLRU
        /// pools when `bypassesFileCache == true`.
        public var usesUBCVictimCache: Bool
        /// Optional override directory for `MTLBinaryArchive` pipeline caches.
        public var pipelineCacheDirectory: URL?
        /// Whether to load `mtp00` and allocate MTP + rollback buffers when the
        /// container carries an MTP unit (`!container.mtpExpertUnits.isEmpty`).
        public var enableMTP: Bool
        /// Maximum verify batch width `T` (pending + drafts, default `5`).
        /// Ignored when `enableMTP == false` or container carries no MTP unit.
        public var maxVerifyTokens: Int
        /// Optional margin gate controlling early stopping of MTP draft chains.
        public var mtpGate: Qwen4MTPGate?
        /// Whether streaming SLRU decode and verify overlap SSD reads with
        /// `sharedExpert` via mid-CB `MTLSharedEvent` router signaling and
        /// dispatch hit experts ahead of streaming misses
        /// (`MINIRUN_GGML_OVERLAP=0|1`, default `1`).
        public var enableSLRUOverlap: Bool
        /// Whether Metal compute command encoders use `.concurrent` dispatch with
        /// explicit minimal `memoryBarrier(scope: .buffers)` between data-dependent
        /// stages (`MINIRUN_GGML_CONCURRENT=0|1`, default `1`).
        public var enableConcurrentEncoder: Bool
        /// Whether the decode thread polls the router signal of a streaming SLRU layer
        /// instead of sleeping until it. Asleep, the chip lowers its clocks between the
        /// layers: 13 against 34 tok/s at 4 GB on an M1 Max. Behind a buffer with a segment of
        /// ``fillsGPUGaps`` the thread sleeps all the same: the segment holds the clock, and
        /// polling would gain 2% of the speed for 36 mJ a token.
        public var pollsRouterSignal: Bool
        /// Whether a decode round that streams experts keeps the GPU's clock up with short work of
        /// no other use while it has nothing on the GPU (``Qwen4GGMLGapFiller``): 59 against
        /// 47 tok/s at 8 GB and 52 against 42 at 4 GB on an M1 Max, for 23% more energy a token
        /// (`docs/experiments/2026-12-28-qwen4-streaming-clock.md`). No effect at full residency.
        public var fillsGPUGaps: Bool
        /// Whether the pass wires the slabs of streamed experts with best-effort `mlock` for the
        /// active foreground session (``beginReplySlabLock()`` / ``endReplySlabLock()``), keeping
        /// them wired across back-to-back foreground replies and releasing them immediately on
        /// `didEnterBackground`, OS `.warning`/`.critical` memory pressure, reply failure or
        /// cancellation, session eviction, or ``shutdown()``. If the system refuses any slab,
        /// every slab is unwired before returning so no partial lock leaks and generation continues
        /// unchanged (`DECISIONS.md` entry 4). No effect at full residency.
        public var locksExpertSlabs: Bool

        public init(
            expertSlabWidth: Int? = nil,
            headMode: HeadMode = .resident,
            initialKVCapacity: Int = 256,
            verifiesExpertDigests: Bool = false,
            bypassesFileCache: Bool = false,
            expertQueueDepth: Int = Configuration.defaultExpertQueueDepth,
            usesUBCVictimCache: Bool = true,
            pipelineCacheDirectory: URL? = nil,
            enableMTP: Bool = false,
            maxVerifyTokens: Int = Configuration.defaultMaxVerifyTokens,
            mtpGate: Qwen4MTPGate? = nil,
            enableSLRUOverlap: Bool = Configuration.defaultEnableSLRUOverlap,
            enableConcurrentEncoder: Bool = Configuration.defaultEnableConcurrentEncoder,
            pollsRouterSignal: Bool = Configuration.defaultPollsRouterSignal,
            fillsGPUGaps: Bool = Configuration.defaultFillsGPUGaps,
            locksExpertSlabs: Bool = false
        ) {
            self.expertSlabWidth = expertSlabWidth
            self.headMode = headMode
            self.initialKVCapacity = initialKVCapacity
            self.verifiesExpertDigests = verifiesExpertDigests
            self.bypassesFileCache = bypassesFileCache
            self.expertQueueDepth = expertQueueDepth
            self.usesUBCVictimCache = usesUBCVictimCache
            self.pipelineCacheDirectory = pipelineCacheDirectory
            self.enableMTP = enableMTP
            self.maxVerifyTokens = maxVerifyTokens
            self.mtpGate = mtpGate
            self.enableSLRUOverlap = enableSLRUOverlap
            self.enableConcurrentEncoder = enableConcurrentEncoder
            self.pollsRouterSignal = pollsRouterSignal
            self.fillsGPUGaps = fillsGPUGaps
            self.locksExpertSlabs = locksExpertSlabs
        }
    }

    /// Exact resident Metal buffer byte accounting (zero BF16 dense inflation).
    public struct MemoryAccounting: Sendable, Equatable {
        /// Verbatim GGML/BF16/F32 dense stream buffers (`layer00..L-1` + `output_hc_*`).
        public let denseStreamBytes: Int
        /// Routed-expert `EXPB` v3 slab `MTLBuffer`s currently held by ``GGMLExpertSlabPool``.
        public let expertSlabBytes: Int
        /// Resident `Q6_K` output head buffer bytes (`0` when `.streamed`).
        public let headBufferBytes: Int
        /// Shared scratch activation workspace buffers.
        public let workspaceBytes: Int
        /// Stateful GDN conv/recurrent, PLE conv, and QSA KV/indexer cache buffers.
        public let stateBufferBytes: Int
        /// Resident buffers owned by ``GGMLQuantMetalKernels`` (lookup grid tables).
        public let quantKernelResidentBytes: Int
        /// Verbatim `mtp00/mtp00-deterministic.bin` dense stream bytes (`0` when MTP disabled/absent).
        public let mtpDenseStreamBytes: Int
        /// Dedicated `mtp00` QSA KV/indexer cache buffer bytes (`0` when MTP disabled/absent).
        public let mtpStateBytes: Int
        /// Dedicated MTP fusion / verify staging workspace buffer bytes (`0` when MTP disabled/absent).
        public let mtpWorkspaceBytes: Int
        /// Pre-verify GDN/PLE snapshot + prefix-replay buffer bytes (`0` when MTP disabled/absent).
        public let rollbackBufferBytes: Int
        /// Sum of all resident Metal buffers.
        public var totalResidentBytes: Int {
            denseStreamBytes + expertSlabBytes + headBufferBytes + workspaceBytes
                + stateBufferBytes + quantKernelResidentBytes
                + mtpDenseStreamBytes + mtpStateBytes + mtpWorkspaceBytes + rollbackBufferBytes
        }
    }

    /// An MTP draft chain: drafted token IDs and each draft's top-1 minus top-2 logit margin.
    public struct MTPDraftChain: Equatable, Sendable {
        public var drafts: [Int]
        public var margins: [Float]

        public init(drafts: [Int] = [], margins: [Float] = []) {
            self.drafts = drafts
            self.margins = margins
        }
    }

    /// GPU-resident stream source for zero-CPU-copy
    /// ``mtpStepFromGPUStreams(source:nextTokens:drafts:returnLogits:readOutputStreams:)``.
    public enum MTPGPUStreamSource: Sendable, Equatable {
        /// Verified pre-final-HC rows already residing in `mtpWorkspace.verifyPreMixerStreams`
        /// starting at `rowStart` (captured by the most recent ``verify(tokens:)`` call).
        case verifyPreMixer(rowStart: Int = 0)
        /// Output streams already residing in `workspace.hidden` starting at `rowStart`
        /// (produced by the immediately preceding ``mtpStep`` / ``mtpStepFromGPUStreams`` call).
        case previousMTPOutput(rowStart: Int = 0)
    }

    /// Result of a direct ``mtpStep(streams:nextTokens:drafts:returnLogits:)`` pass.
    public struct MTPStepOutput: Sendable {
        /// Post-MTP-layer hyper-connection streams `[n * S * D]`.
        public let streams: [Float]
        /// Top-1 drafted token ID for the last row when `drafts == true`.
        public let draftTokenID: Int?
        /// Top-1 minus top-2 logit margin for the last row when `drafts == true`.
        public let draftMargin: Float?
        /// Full last-row logits `[V]` when `returnLogits == true`.
        public let logits: [Float]?
    }

    /// Result of a multi-row speculative ``verify(tokens:)`` pass (`T = 1...maxVerifyTokens`).
    public struct VerifyOutput: Sendable {
        /// Verified input tokens `[pending, draft_0, ...]`.
        public let tokens: [Int]
        /// Deterministic greedy argmax token ID for each verified row `0..<tokens.count`.
        public let greedyTokenIDs: [Int]
        /// Vocabulary logits for all verified rows `[tokens.count * vocabSize]`.
        public let logits: [Float]
        /// Distinct routed experts touched per trunk layer during this verify pass.
        public let unionExpertCounts: [Int]

        /// Returns the `[vocabSize]` logits slice for verified row `index`.
        public func rowLogits(_ index: Int, vocabSize: Int) -> [Float] {
            let base = index * vocabSize
            return Array(logits[base..<(base + vocabSize)])
        }
    }

    /// Optional per-layer diagnostics captured when `captureTrace == true`.
    public struct Trace: Sendable {
        /// Hyper-connection residual stream `[T * S * D]` after each decoder layer `0..<L`.
        public let layerOutputs: [[Float]]
        /// Selected routed expert IDs `[T][K]` per decoder layer.
        public let routedExperts: [Int: [[Int]]]
        /// Selected routed expert weights `[T][K]` per decoder layer.
        public let routedWeights: [Int: [[Float]]]
        /// Selected QSA group indices `[T][selectedGroups?]` per QSA layer (`nil` = dense).
        public let qsaSelectedGroups: [Int: [[Int]?]]
        /// Final mixed hidden state `[T * D]` entering `output.weight`.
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
        UInt64,
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    )
    private typealias EmbedToHCParamsTuple = (
        UInt64,
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    )
    private typealias RMSNormParamsTuple = (
        UInt64,
        UInt32, UInt32, UInt32, UInt32, UInt32,
        Float, Float, UInt32
    )
    private typealias HCParamsTuple = (
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    )
    private typealias PLEParamsTuple = (
        UInt64,
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
        Float, UInt32
    )
    private typealias GDNParamsTuple = (
        UInt64, UInt64,
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
        Float
    )
    private typealias QSAParamsTuple = (
        UInt64,
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
        Float, Float, Float
    )
    private typealias MoEParamsTuple = (
        UInt32, UInt32, UInt32, Float, UInt32, UInt32
    )
    private typealias MoECombineHCParamsTuple = (
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    )
    private typealias DedupExpertsParamsTuple = (
        UInt32, UInt32, UInt32, UInt32
    )
    private typealias MTPFuseParamsTuple = (
        UInt32, UInt32, UInt32, UInt32
    )
    private typealias CopyStridedParamsTuple = (
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    )
    private typealias ArgmaxParamsTuple = (
        UInt64, UInt32, UInt32, UInt32, UInt32
    )
    private typealias QSASparseSelectParamsTuple = (
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    )

    static let argmaxStage1MaxGroups = 256
    static let argmaxResultByteStride = 16

    // MARK: - Internal Weight & State Containers

    private struct Pipelines {
        let linearDense: MTLComputePipelineState
        let linearDenseM2: MTLComputePipelineState
        let linearDenseM3: MTLComputePipelineState
        let linearDenseM4: MTLComputePipelineState
        let linearDenseM5: MTLComputePipelineState
        let linearDenseIndexed: MTLComputePipelineState
        let linearDenseIndexedGrouped: MTLComputePipelineState
        let embedToHC: MTLComputePipelineState
        let rmsNorm: MTLComputePipelineState
        let hcScaleSiLU: MTLComputePipelineState
        let hcExtractInject: MTLComputePipelineState
        let hcScaleSiLUInject: MTLComputePipelineState
        let hcMixMean: MTLComputePipelineState
        let hcCombine: MTLComputePipelineState
        let scaleInPlace: MTLComputePipelineState
        let pleGateValue: MTLComputePipelineState
        let pleDilatedConvAdd: MTLComputePipelineState
        let gdnConvSiLU: MTLComputePipelineState
        let gdnL2NormQK: MTLComputePipelineState
        let gdnL2NormQK128: MTLComputePipelineState
        let gdnGates: MTLComputePipelineState
        let gdnRecurrence: MTLComputePipelineState
        let gdnRecurrenceDk128: MTLComputePipelineState
        let gdnGatedRMSNorm: MTLComputePipelineState
        let gdnGatedRMSNorm128: MTLComputePipelineState
        let qsaSplitNormRoPEQ: MTLComputePipelineState
        let qsaNormRoPEKVCache: MTLComputePipelineState
        let qsaPoolIndexKeys: MTLComputePipelineState
        let qsaIndexQNormRoPE: MTLComputePipelineState
        let qsaIndexScore: MTLComputePipelineState
        let qsaSparseSelectTopK: MTLComputePipelineState
        let qsaSDPADenseGated: MTLComputePipelineState
        let qsaSDPASparseGated: MTLComputePipelineState
        let siluMul: MTLComputePipelineState
        let sharedGateScale: MTLComputePipelineState
        let weightedReduceAdd: MTLComputePipelineState
        let moeCombineHC: MTLComputePipelineState
        let moeCombineHCMapped: MTLComputePipelineState
        let routeTopK: MTLComputePipelineState
        let dedupExperts: MTLComputePipelineState
        let mtpFuseEH: MTLComputePipelineState
        let copyStridedF32: MTLComputePipelineState
        let argmaxTop2Stage1: MTLComputePipelineState
        let argmaxTop2Stage2: MTLComputePipelineState
    }

    private struct HCMixerWeights {
        let norm: GGMLTensorBuffer
        let downInject: GGMLTensorBuffer?
        let down: GGMLTensorBuffer?
        let inject: GGMLTensorBuffer?
        let up: GGMLTensorBuffer
    }

    private struct PLEWeights {
        let key: GGMLTensorBuffer
        let value: GGMLTensorBuffer
        let normKey: GGMLTensorBuffer
        let normQuery: GGMLTensorBuffer
        let normConv: GGMLTensorBuffer
        let conv1d: GGMLTensorBuffer
    }

    private struct GDNWeights {
        let qkvGate: GGMLTensorBuffer?
        let qkv: GGMLTensorBuffer?
        let gate: GGMLTensorBuffer?
        let betaAlpha: GGMLTensorBuffer?
        let beta: GGMLTensorBuffer?
        let alpha: GGMLTensorBuffer?
        let conv1d: GGMLTensorBuffer
        let dtBias: GGMLTensorBuffer
        let ssmA: GGMLTensorBuffer
        let ssmNorm: GGMLTensorBuffer
        let ssmOut: GGMLTensorBuffer
    }

    private struct QSAWeights {
        let q: GGMLTensorBuffer
        let k: GGMLTensorBuffer
        let v: GGMLTensorBuffer
        let output: GGMLTensorBuffer
        let qNorm: GGMLTensorBuffer
        let kNorm: GGMLTensorBuffer
        let idxQProj: GGMLTensorBuffer
        let idxKProj: GGMLTensorBuffer
        let idxQNorm: GGMLTensorBuffer
        let idxKNorm: GGMLTensorBuffer
    }

    private struct MoEWeights {
        let router: GGMLTensorBuffer
        let sharedGateInp: GGMLTensorBuffer
        let sharedGate: GGMLTensorBuffer
        let sharedUp: GGMLTensorBuffer
        let sharedDown: GGMLTensorBuffer
    }

    private enum TokenMixerWeights {
        case gdn(GDNWeights)
        case qsa(QSAWeights)
    }

    private struct LayerWeights {
        let index: Int
        let stream: GGMLUnitStreamBuffer
        let ple: PLEWeights?
        let hcAttn: HCMixerWeights
        let mixer: TokenMixerWeights
        let hcFfn: HCMixerWeights
        let moe: MoEWeights
    }

    private struct MTPWeights {
        let expertLayerIndex: Int
        let stream: GGMLUnitStreamBuffer
        let enorm: GGMLTensorBuffer
        let hnorm: GGMLTensorBuffer
        let ehProj: GGMLTensorBuffer
        let layer: LayerWeights
        let hcHead: HCMixerWeights
    }

    private final class MTPWorkspace {
        static let dedupMaxMembers = 5

        let maxRows: Int
        let eRaw: MTLBuffer                  // [maxRows, D] (private)
        let eNorm: MTLBuffer                 // [maxRows, D] (private)
        let hInput: MTLBuffer                // [maxRows, S * D] (shared: CPU writes in mtpStep)
        let hNorm: MTLBuffer                 // [maxRows, S * D] (private)
        let ehIn: MTLBuffer                  // [maxRows * S, 2 * D] (private)
        let verifyPreMixerStreams: MTLBuffer // [maxRows, S * D] (shared: CPU reads in mtpRecordFromLastVerify)
        let verifyRoutedSlots: MTLBuffer     // [maxRows * K] UInt32 (shared: SLRU reads/writes)
        let verifyRoutedWeights: MTLBuffer   // [maxRows * K] Float32 (private)
        let verifyRoutedGate: MTLBuffer      // [maxRows * K * expertInter] (private)
        let verifyRoutedUp: MTLBuffer        // [maxRows * K * expertInter] (private)
        let verifyRoutedMid: MTLBuffer       // [maxRows * K * expertInter] (private)
        let verifyRoutedDown: MTLBuffer      // [maxRows * K * D] (private)
        let seqIdx: MTLBuffer                // [maxRows] UInt32 (shared, pre-initialized 0..<maxRows)
        let dedupScratch: MTLBuffer          // packed 16-byte-aligned 1-TG dedup outputs (shared, < 2 KiB)
        let dedupUniqueCountOffset: Int
        let dedupUniqueExpertsOffset: Int
        let dedupUniqueMemberCountsOffset: Int
        let dedupUniqueTokenIndicesOffset: Int
        let dedupUniqueSlotIndicesOffset: Int
        let dedupMaxUnique: Int
        let allBuffers: [MTLBuffer]
        let totalBytes: Int

        init(device: MTLDevice, config c: Qwen4Config, maxRows: Int) throws {
            let f32 = MemoryLayout<Float>.stride
            func makeShared(_ elems: Int, _ label: String) throws -> MTLBuffer {
                let bytes = Swift.max(16, elems * f32)
                guard let b = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                    throw Qwen4GGMLPassError.allocationFailed(label: label, bytes: bytes)
                }
                b.label = "minirun.qwen4ggml.mtp.\(label)"
                return b
            }
            func makePrivate(_ elems: Int, _ label: String) throws -> MTLBuffer {
                let bytes = Swift.max(16, elems * f32)
                guard let b = device.makeBuffer(length: bytes, options: .storageModePrivate) else {
                    throw Qwen4GGMLPassError.allocationFailed(label: label, bytes: bytes)
                }
                b.label = "minirun.qwen4ggml.mtp.\(label)"
                return b
            }
            func align16(_ bytes: Int) -> Int {
                (bytes + 15) & ~15
            }
            let D = c.hiddenSize
            let S = c.hyperConnectionCount
            let SD = S * D
            let K = c.expertsPerToken
            let inter = c.expertIntermediateSize
            self.maxRows = maxRows
            self.eRaw = try makePrivate(maxRows * D, "eRaw")
            self.eNorm = try makePrivate(maxRows * D, "eNorm")
            self.hInput = try makeShared(maxRows * SD, "hInput")
            self.hNorm = try makePrivate(maxRows * SD, "hNorm")
            self.ehIn = try makePrivate(maxRows * S * 2 * D, "ehIn")
            self.verifyPreMixerStreams = try makeShared(maxRows * SD, "verifyPreMixerStreams")
            self.verifyRoutedSlots = try makeShared(maxRows * K, "verifyRoutedSlots")
            self.verifyRoutedWeights = try makePrivate(maxRows * K, "verifyRoutedWeights")
            self.verifyRoutedGate = try makePrivate(maxRows * K * inter, "verifyRoutedGate")
            self.verifyRoutedUp = try makePrivate(maxRows * K * inter, "verifyRoutedUp")
            self.verifyRoutedMid = try makePrivate(maxRows * K * inter, "verifyRoutedMid")
            self.verifyRoutedDown = try makePrivate(maxRows * K * D, "verifyRoutedDown")

            let seqIdxValues = (0..<UInt32(maxRows)).map { (i: UInt32) -> UInt32 in i }
            self.seqIdx = try Qwen4GGMLPass.makeUInt32Buffer(
                device: device, values: seqIdxValues, label: "minirun.qwen4ggml.mtp.seqIdx")

            let maxUnique = maxRows * K
            let uniqueVecBytes = align16(maxUnique * MemoryLayout<UInt32>.stride)
            let memberMatBytes = align16(maxUnique * Self.dedupMaxMembers * MemoryLayout<UInt32>.stride)
            let countOff = 0
            let expertsOff = 16
            let memberCountsOff = expertsOff + uniqueVecBytes
            let tokenIndicesOff = memberCountsOff + uniqueVecBytes
            let slotIndicesOff = tokenIndicesOff + memberMatBytes
            let dedupBytes = slotIndicesOff + memberMatBytes
            guard let dedupBuf = device.makeBuffer(length: dedupBytes, options: .storageModeShared) else {
                throw Qwen4GGMLPassError.allocationFailed(label: "dedupScratch", bytes: dedupBytes)
            }
            dedupBuf.label = "minirun.qwen4ggml.mtp.dedupScratch"
            self.dedupScratch = dedupBuf
            self.dedupUniqueCountOffset = countOff
            self.dedupUniqueExpertsOffset = expertsOff
            self.dedupUniqueMemberCountsOffset = memberCountsOff
            self.dedupUniqueTokenIndicesOffset = tokenIndicesOff
            self.dedupUniqueSlotIndicesOffset = slotIndicesOff
            self.dedupMaxUnique = maxUnique

            let all: [MTLBuffer] = [
                eRaw, eNorm, hInput, hNorm, ehIn,
                verifyPreMixerStreams, verifyRoutedSlots, verifyRoutedWeights,
                verifyRoutedGate, verifyRoutedUp, verifyRoutedMid, verifyRoutedDown,
                seqIdx, dedupScratch,
            ]
            self.allBuffers = all
            self.totalBytes = all.reduce(0) { $0 + $1.length }
        }
    }

    private final class GDNLayerRollback {
        let convSnap: MTLBuffer    // [(K - 1) * convChannels]
        let recSnap: MTLBuffer     // [Hv * Dv * Dk]
        let savedQKV: MTLBuffer    // [maxRows * convChannels]
        let savedBeta: MTLBuffer   // [maxRows * Hv]
        let savedDecay: MTLBuffer  // [maxRows * Hv]
        var allBuffers: [MTLBuffer] { [convSnap, recSnap, savedQKV, savedBeta, savedDecay] }
        var byteCount: Int {
            convSnap.length + recSnap.length + savedQKV.length + savedBeta.length + savedDecay.length
        }

        init(
            convSnap: MTLBuffer, recSnap: MTLBuffer,
            savedQKV: MTLBuffer, savedBeta: MTLBuffer, savedDecay: MTLBuffer
        ) {
            self.convSnap = convSnap
            self.recSnap = recSnap
            self.savedQKV = savedQKV
            self.savedBeta = savedBeta
            self.savedDecay = savedDecay
        }
    }

    private final class RollbackBuffers {
        let maxRows: Int
        let pleConvSnap: MTLBuffer?
        let pleConvInSaved: MTLBuffer?
        let gdn: [Int: GDNLayerRollback]
        let allBuffers: [MTLBuffer]
        let totalBytes: Int

        init(
            device: MTLDevice, config c: Qwen4Config, hasPLE: Bool, maxRows: Int
        ) throws {
            let f32 = MemoryLayout<Float>.stride
            let pleConvSnap: MTLBuffer?
            let pleConvInSaved: MTLBuffer?
            if hasPLE {
                let pleHist = (c.pleConvolutionKernel - 1) * c.ngramSize
                let pleStateBytes = Swift.max(16, pleHist * c.streamWidth * f32)
                pleConvSnap = try Qwen4GGMLPass.makePrivateBuffer(
                    device: device, byteCount: pleStateBytes,
                    label: "minirun.qwen4ggml.rb.ple_conv_snap")
                pleConvInSaved = try Qwen4GGMLPass.makePrivateBuffer(
                    device: device, byteCount: Swift.max(16, maxRows * c.streamWidth * f32),
                    label: "minirun.qwen4ggml.rb.ple_conv_in")
            } else {
                pleConvSnap = nil
                pleConvInSaved = nil
            }

            let convChannels =
                2 * c.linearKeyHeadCount * c.linearKeyHeadDimension
                + c.linearValueHeadCount * c.linearValueHeadDimension
            let gdnConvBytes = Swift.max(16, (c.linearConvolutionKernel - 1) * convChannels * f32)
            let gdnRecBytes = Swift.max(
                16,
                c.linearValueHeadCount * c.linearValueHeadDimension * c.linearKeyHeadDimension * f32)
            let savedQKVBytes = Swift.max(16, maxRows * convChannels * f32)
            let savedGateBytes = Swift.max(16, maxRows * c.linearValueHeadCount * f32)

            var gdnMap: [Int: GDNLayerRollback] = [:]
            var bufs: [MTLBuffer] = []
            if let pleConvSnap { bufs.append(pleConvSnap) }
            if let pleConvInSaved { bufs.append(pleConvInSaved) }
            for (il, kind) in c.layerKinds.enumerated() where kind == .gatedDeltaNet {
                let entry = GDNLayerRollback(
                    convSnap: try Qwen4GGMLPass.makePrivateBuffer(
                        device: device, byteCount: gdnConvBytes,
                        label: "minirun.qwen4ggml.rb.gdn_conv.\(il)"),
                    recSnap: try Qwen4GGMLPass.makePrivateBuffer(
                        device: device, byteCount: gdnRecBytes,
                        label: "minirun.qwen4ggml.rb.gdn_rec.\(il)"),
                    savedQKV: try Qwen4GGMLPass.makePrivateBuffer(
                        device: device, byteCount: savedQKVBytes,
                        label: "minirun.qwen4ggml.rb.gdn_qkv.\(il)"),
                    savedBeta: try Qwen4GGMLPass.makePrivateBuffer(
                        device: device, byteCount: savedGateBytes,
                        label: "minirun.qwen4ggml.rb.gdn_beta.\(il)"),
                    savedDecay: try Qwen4GGMLPass.makePrivateBuffer(
                        device: device, byteCount: savedGateBytes,
                        label: "minirun.qwen4ggml.rb.gdn_decay.\(il)"))
                gdnMap[il] = entry
                bufs.append(contentsOf: entry.allBuffers)
            }

            self.maxRows = maxRows
            self.pleConvSnap = pleConvSnap
            self.pleConvInSaved = pleConvInSaved
            self.gdn = gdnMap
            self.allBuffers = bufs
            self.totalBytes = bufs.reduce(0) { $0 + $1.length }
        }
    }

    private final class GDNLayerState {
        var convA: MTLBuffer
        var convB: MTLBuffer
        var convIsA: Bool = true
        let recurrent: MTLBuffer

        var convIn: MTLBuffer { convIsA ? convA : convB }
        var convOut: MTLBuffer { convIsA ? convB : convA }
        var byteCount: Int { convA.length + convB.length + recurrent.length }

        init(convA: MTLBuffer, convB: MTLBuffer, recurrent: MTLBuffer) {
            self.convA = convA
            self.convB = convB
            self.recurrent = recurrent
        }

        func flipConv() { convIsA.toggle() }

        func zero() {
            memset(convA.contents(), 0, convA.length)
            memset(convB.contents(), 0, convB.length)
            memset(recurrent.contents(), 0, recurrent.length)
            convIsA = true
        }
    }

    private final class QSALayerState {
        var capacity: Int
        var groupCapacity: Int
        var kCache: MTLBuffer
        var vCache: MTLBuffer
        var rawIndexK: MTLBuffer
        var pooledIndexK: MTLBuffer

        var byteCount: Int {
            kCache.length + vCache.length + rawIndexK.length + pooledIndexK.length
        }

        init(
            capacity: Int, groupCapacity: Int,
            kCache: MTLBuffer, vCache: MTLBuffer,
            rawIndexK: MTLBuffer, pooledIndexK: MTLBuffer
        ) {
            self.capacity = capacity
            self.groupCapacity = groupCapacity
            self.kCache = kCache
            self.vCache = vCache
            self.rawIndexK = rawIndexK
            self.pooledIndexK = pooledIndexK
        }
    }

    private final class Workspace {
        let tokenCapacity: Int
        let hidden: MTLBuffer            // [T, S * D]
        let hcNormed: MTLBuffer          // [T, S * D]
        let hcProj: MTLBuffer            // [T, max(L + S, S * D)]
        let hcLowRank: MTLBuffer         // [T, L]
        let hcGate: MTLBuffer            // [T, S * D]
        let hcMixed: MTLBuffer           // [T, D]
        let hcInject: MTLBuffer          // [T, S]
        let branchOut: MTLBuffer         // [T, D]
        let pleEmbed: MTLBuffer          // [T, pleEmbedDim]
        let pleRawKey: MTLBuffer         // [T, S * D]
        let pleValue: MTLBuffer          // [T, D]
        let pleKey: MTLBuffer            // [T, S * D]
        let pleQuery: MTLBuffer          // [T, S * D]
        let pleGV: MTLBuffer             // [T, S * D]
        let pleConvIn: MTLBuffer         // [T, S * D]
        let gdnQKVGate: MTLBuffer        // [T, convChannels + valDim]
        let gdnZSeparate: MTLBuffer      // [T, valDim]
        let gdnBA: MTLBuffer             // [T, 2 * Hv]
        let gdnAlphaSeparate: MTLBuffer  // [T, Hv]
        let gdnBeta: MTLBuffer           // [T, Hv]
        let gdnDecay: MTLBuffer          // [T, Hv]
        let gdnConvOut: MTLBuffer        // [T, convChannels]
        let gdnQNorm: MTLBuffer          // [T, Hk * Dk]
        let gdnKNorm: MTLBuffer          // [T, Hk * Dk]
        let gdnCoreOut: MTLBuffer        // [T, Hv * Dv]
        let gdnNormOut: MTLBuffer        // [T, Hv * Dv]
        let qsaQFull: MTLBuffer          // [T, Hq * 2 * headDim]
        let qsaQ: MTLBuffer              // [T, Hq * headDim]
        let qsaGate: MTLBuffer           // [T, Hq * headDim]
        let qsaK: MTLBuffer              // [T, Hkv * headDim]
        let qsaV: MTLBuffer              // [T, Hkv * headDim]
        let qsaAttnOut: MTLBuffer        // [T, Hq * headDim]
        let qsaIdxQRaw: MTLBuffer        // [T, H_idx * idxDim]
        let qsaIdxQ: MTLBuffer           // [T, H_idx * idxDim]
        let routerLogits: MTLBuffer      // [T, E]
        let sharedGate: MTLBuffer        // [T, sharedInter]
        let sharedUp: MTLBuffer          // [T, sharedInter]
        let sharedMid: MTLBuffer         // [T, sharedInter]
        let sharedDown: MTLBuffer        // [T, D]
        let sharedScalarGate: MTLBuffer  // [T]
        let routedGate: MTLBuffer        // [K, expertInter]
        let routedUp: MTLBuffer          // [K, expertInter]
        let routedMid: MTLBuffer         // [K, expertInter]
        let routedDown: MTLBuffer        // [K, D]
        let routedSlots: MTLBuffer       // [K] UInt32 (min 16 B)
        let routedWeights: MTLBuffer     // [K] Float (min 16 B)
        let embStaging: MTLBuffer        // [T * embeddingRowBytes] (shared, reused per step)
        let engramPagesStaging: MTLBuffer   // [T * ngramHeadCount * engramPageBytes] (shared, reused per step)
        let engramIndicesStaging: MTLBuffer // [T * ngramHeadCount] UInt32 (shared, reused per step)

        let allBuffers: [MTLBuffer]
        let totalBytes: Int

        init(
            device: MTLDevice,
            config c: Qwen4Config,
            embeddingRowBytes: Int,
            engramPageBytes: Int,
            tokenCapacity T: Int
        ) throws {
            let f32 = MemoryLayout<Float>.stride
            func makeSharedBytes(_ rawBytes: Int, _ label: String) throws -> MTLBuffer {
                let bytes = Swift.max(16, rawBytes)
                guard let b = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                    throw Qwen4GGMLPassError.allocationFailed(label: label, bytes: bytes)
                }
                b.label = "minirun.qwen4ggml.ws.\(label)"
                return b
            }
            func makeShared(_ elems: Int, _ label: String) throws -> MTLBuffer {
                try makeSharedBytes(elems * f32, label)
            }
            func makePrivate(_ elems: Int, _ label: String) throws -> MTLBuffer {
                let bytes = Swift.max(16, elems * f32)
                guard let b = device.makeBuffer(length: bytes, options: .storageModePrivate) else {
                    throw Qwen4GGMLPassError.allocationFailed(label: label, bytes: bytes)
                }
                b.label = "minirun.qwen4ggml.ws.\(label)"
                return b
            }

            let D = c.hiddenSize
            let S = c.hyperConnectionCount
            let SD = S * D
            let L = c.hyperConnectionLowRank
            let Hk = c.linearKeyHeadCount
            let Hv = c.linearValueHeadCount
            let Dk = c.linearKeyHeadDimension
            let Dv = c.linearValueHeadDimension
            let convChannels = 2 * Hk * Dk + Hv * Dv
            let valDim = Hv * Dv
            let Hq = c.attentionHeadCount
            let Hkv = c.keyValueHeadCount
            let headDim = c.attentionHeadDimension
            let idxHeads = c.indexerHeadCount
            let idxDim = c.indexerHeadDimension

            self.tokenCapacity = T
            // Shared (CPU reads/writes via `.contents()` in trace, MTP, SLRU, or prefill waves):
            self.hidden = try makeShared(T * SD, "hidden")
            self.hcMixed = try makeShared(T * D, "hcMixed")
            self.routerLogits = try makeShared(T * c.routedExpertCount, "routerLogits")
            let K = c.expertsPerToken
            self.routedSlots = try makeShared(K, "routedSlots")
            self.routedWeights = try makeShared(K, "routedWeights")
            let totalNgramRows = T * Swift.max(1, c.ngramHeadCount)
            self.embStaging = try makeSharedBytes(T * embeddingRowBytes, "embStaging")
            self.engramPagesStaging = try makeSharedBytes(
                totalNgramRows * engramPageBytes, "engramPagesStaging")
            self.engramIndicesStaging = try makeSharedBytes(
                totalNgramRows * MemoryLayout<UInt32>.stride, "engramIndicesStaging")
            // Strictly GPU-only scratch buffers (`.storageModePrivate`, default hazard tracking):
            self.hcNormed = try makePrivate(T * SD, "hcNormed")
            self.hcProj = try makePrivate(T * Swift.max(L + S, SD), "hcProj")
            self.hcLowRank = try makePrivate(T * L, "hcLowRank")
            self.hcGate = try makePrivate(T * SD, "hcGate")
            self.hcInject = try makePrivate(T * S, "hcInject")
            self.branchOut = try makePrivate(T * D, "branchOut")
            self.pleEmbed = try makePrivate(T * c.pleEmbedDimension, "pleEmbed")
            self.pleRawKey = try makePrivate(T * SD, "pleRawKey")
            self.pleValue = try makePrivate(T * D, "pleValue")
            self.pleKey = try makePrivate(T * SD, "pleKey")
            self.pleQuery = try makePrivate(T * SD, "pleQuery")
            self.pleGV = try makePrivate(T * SD, "pleGV")
            self.pleConvIn = try makePrivate(T * SD, "pleConvIn")
            self.gdnQKVGate = try makePrivate(T * (convChannels + valDim), "gdnQKVGate")
            self.gdnZSeparate = try makePrivate(T * valDim, "gdnZSeparate")
            self.gdnBA = try makePrivate(T * 2 * Hv, "gdnBA")
            self.gdnAlphaSeparate = try makePrivate(T * Hv, "gdnAlphaSeparate")
            self.gdnBeta = try makePrivate(T * Hv, "gdnBeta")
            self.gdnDecay = try makePrivate(T * Hv, "gdnDecay")
            self.gdnConvOut = try makePrivate(T * convChannels, "gdnConvOut")
            self.gdnQNorm = try makePrivate(T * Hk * Dk, "gdnQNorm")
            self.gdnKNorm = try makePrivate(T * Hk * Dk, "gdnKNorm")
            self.gdnCoreOut = try makePrivate(T * valDim, "gdnCoreOut")
            self.gdnNormOut = try makePrivate(T * valDim, "gdnNormOut")
            self.qsaQFull = try makePrivate(T * Hq * 2 * headDim, "qsaQFull")
            self.qsaQ = try makePrivate(T * Hq * headDim, "qsaQ")
            self.qsaGate = try makePrivate(T * Hq * headDim, "qsaGate")
            self.qsaK = try makePrivate(T * Hkv * headDim, "qsaK")
            self.qsaV = try makePrivate(T * Hkv * headDim, "qsaV")
            self.qsaAttnOut = try makePrivate(T * Hq * headDim, "qsaAttnOut")
            self.qsaIdxQRaw = try makePrivate(T * idxHeads * idxDim, "qsaIdxQRaw")
            self.qsaIdxQ = try makePrivate(T * idxHeads * idxDim, "qsaIdxQ")
            self.sharedGate = try makePrivate(T * c.sharedExpertIntermediateSize, "sharedGate")
            self.sharedUp = try makePrivate(T * c.sharedExpertIntermediateSize, "sharedUp")
            self.sharedMid = try makePrivate(T * c.sharedExpertIntermediateSize, "sharedMid")
            self.sharedDown = try makePrivate(T * D, "sharedDown")
            self.sharedScalarGate = try makePrivate(T, "sharedScalarGate")
            self.routedGate = try makePrivate(K * c.expertIntermediateSize, "routedGate")
            self.routedUp = try makePrivate(K * c.expertIntermediateSize, "routedUp")
            self.routedMid = try makePrivate(K * c.expertIntermediateSize, "routedMid")
            self.routedDown = try makePrivate(K * D, "routedDown")

            let all: [MTLBuffer] = [
                hidden, hcNormed, hcProj, hcLowRank, hcGate, hcMixed, hcInject, branchOut,
                pleEmbed, pleRawKey, pleValue, pleKey, pleQuery, pleGV, pleConvIn,
                gdnQKVGate, gdnZSeparate, gdnBA, gdnAlphaSeparate, gdnBeta, gdnDecay,
                gdnConvOut, gdnQNorm, gdnKNorm, gdnCoreOut, gdnNormOut,
                qsaQFull, qsaQ, qsaGate, qsaK, qsaV, qsaAttnOut, qsaIdxQRaw, qsaIdxQ,
                routerLogits, sharedGate, sharedUp, sharedMid, sharedDown, sharedScalarGate,
                routedGate, routedUp, routedMid, routedDown, routedSlots, routedWeights,
                embStaging, engramPagesStaging, engramIndicesStaging,
            ]
            self.allBuffers = all
            self.totalBytes = all.reduce(0) { $0 + $1.length }
        }
    }

    // MARK: - Stored Properties

    public let container: Qwen4GGMLContainer
    public let configuration: Configuration
    public let device: MTLDevice
    public let quantKernels: GGMLQuantMetalKernels
    public let expertPool: GGMLExpertSlabPool
    /// Default system notification name that triggers immediate slab unwiring when entering
    /// background (`UIApplication.didEnterBackgroundNotification` on UIKit platforms; `nil` elsewhere).
    public static var defaultBackgroundNotificationName: Notification.Name? {
        #if canImport(UIKit)
            return UIApplication.didEnterBackgroundNotification
        #else
            return nil
        #endif
    }

    /// Most recent outcome from ``beginReplySlabLock()``; `nil` when slab locking has not been
    /// requested. Unless it is complete, no slab is wired.
    public var expertSlabLock: MemoryLockOutcome? {
        slabLockMutex.withLock { _expertSlabLock }
    }
    /// Whether streamed expert slabs are currently wired for the active foreground session.
    public var isExpertSlabLockActive: Bool {
        slabLockMutex.withLock { slabLockActive }
    }
    /// Whether the active slab lock was released early by OS memory pressure.
    public var slabLockReleasedForMemoryPressure: Bool {
        slabLockMutex.withLock { _slabLockReleasedForMemoryPressure }
    }
    /// Whether the active slab lock was released because the app entered background.
    public var slabLockReleasedForBackground: Bool {
        slabLockMutex.withLock { _slabLockReleasedForBackground }
    }
    /// Wall seconds spent in the most recent ``beginReplySlabLock()`` call (for diagnostics).
    internal var lastReplySlabLockSeconds: Double {
        slabLockMutex.withLock { _lastReplySlabLockSeconds }
    }
    private let expertSlabLockCalls: MemoryLockCalls
    private let slabLockNotificationCenter: NotificationCenter
    private let slabLockBackgroundNotificationName: Notification.Name?
    private let slabLockMutex = NSLock()
    private let slabLockPressureQueue = DispatchQueue(
        label: "minirun.qwen4ggml.slab_lock_pressure", qos: .utility)
    private var slabLockActive = false
    private var slabLockGeneration: UInt64 = 0
    private var slabLockPressureSource: DispatchSourceMemoryPressure?
    private var slabLockBackgroundObserver: NSObjectProtocol?
    private var _expertSlabLock: MemoryLockOutcome?
    private var _slabLockReleasedForMemoryPressure = false
    private var _slabLockReleasedForBackground = false
    private var _lastReplySlabLockSeconds: Double = 0
    public var config: Qwen4Config { container.config }
    public var behaviour: Qwen4ArtifactBehaviour { container.behaviour }

    private let qwen4Runtime: NativeMetalRuntime
    private let pipelines: Pipelines
    private let hasher: Qwen4NGramHasher
    private let pleScale: Float
    private let routerEvent: MTLSharedEvent?
    private let routerEventListener: MTLSharedEventListener
    private var routerEventValue: UInt64 = 0
    private var rotaryInvFreqBuf: MTLBuffer?

    private var layers: [LayerWeights]
    private var finalHC: HCMixerWeights?
    private var residentHead: GGMLHeadWindowBuffer?
    private var workspace: Workspace?
    private var logitsBuf: MTLBuffer?
    private var argmaxPartialBuf: MTLBuffer?
    private var argmaxResultBuf: MTLBuffer?
    private var logitsTokenCapacity: Int

    // Optional MTP (`mtp00`, `blk.<L>`) + rollback resources (allocated only when enabled & present).
    private var mtpWeights: MTPWeights?
    private var mtpQSAState: QSALayerState?
    private var mtpWorkspace: MTPWorkspace?
    private var rollbackBuffers: RollbackBuffers?

    // Mutable sequence state.
    private var _position: Int = 0
    private var hasDecodedSinceReset: Bool = false
    private var prefillTokensSinceLastDecode: Int = 0
    private var pleNGramContext: Qwen4NGramContext
    private var pleConvA: MTLBuffer?
    private var pleConvB: MTLBuffer?
    private var pleConvIsA: Bool = true
    private var gdnStates: [Int: GDNLayerState] = [:]
    private var qsaStates: [Int: QSALayerState] = [:]

    // Mutable MTP & verify/rollback tracking state.
    private struct PendingGPUVerifyStreams {
        var rowStart: Int
        var rowCount: Int
        var pairedTokens: [Int]
        var awaitingLastRow: Bool
    }
    private var _mtpPosition: Int = 0
    private var _mtpProvisionalCount: Int = 0
    private var mtpPendingStreams: [[Float]] = []
    private var mtpPendingTokens: [Int] = []
    private var mtpAwaitingStream: [Float]?
    private var mtpSeed: (draft: Int, margin: Float, stream: [Float])?
    private var pendingGPUVerify: PendingGPUVerifyStreams?
    private var gpuSeedRowInHidden: Int?
    private var lastMTPOutputRowCount: Int = 0
    private var lastVerifyStreamRowCount: Int = 0
    private var verifyStartPos: Int = 0
    private var lastVerifyTokenCount: Int = 0
    private var savedPLENGramContext: Qwen4NGramContext?

    /// Optional margin gate controlling early stopping in ``mtpDraftChain(depth:)``.
    public var mtpGate: Qwen4MTPGate?

    private var isShutDown: Bool = false

    /// `nil` when it is not wanted, or could not be made (visible for unit tests).
    internal private(set) var gapFiller: Qwen4GGMLGapFiller?

    /// Waits for a router signal so far, by what the thread did (visible for unit tests).
    internal private(set) var routerWaits = (polled: 0, boundedPolled: 0, asleep: 0)

    /// Per-bucket EMA (ns) of observed `commit -> routerSignal` GPU duration for predictive
    /// sleep-then-poll when ``Configuration/pollsRouterSignal`` is `false` and no gap-filler
    /// segment precedes the command buffer:
    /// `[0: decode CB0, 1: decode GDN, 2: decode QSA, 3: verify CB0, 4: verify GDN, 5: verify QSA]`.
    private var routerWaitEstimateNs: [UInt64] = [0, 0, 0, 0, 0, 0]

    /// Initial cold-bucket bounded poll window (`40 µs`) before the first observation seeds
    /// `routerWaitEstimateNs`.
    internal static let defaultInitialRouterPollNanoseconds: UInt64 = 40_000
    /// Upper clamp (`20 ms`) on stored predictor estimates and sleep duration so OS suspension
    /// or single slow outliers cannot poison subsequent layers.
    private static let maxRouterWaitEstimateNanoseconds: UInt64 = 20_000_000
    /// Optional test override for the bounded user-space poll window (`nil` uses the adaptive
    /// predictive sleep-then-poll schedule; `0` forces immediate `MTLSharedEventListener` sleep).
    internal var boundedRouterPollNanosecondsForTesting: UInt64? = nil

    /// Number of Metal command buffers committed during the most recent `forward`/`decode`/`verify` call.
    internal private(set) var lastForwardCommandBufferCount: Int = 0
    /// Number of Metal command buffers committed during the most recent `rollback` call.
    internal private(set) var lastRollbackCommandBufferCount: Int = 0
    /// Whether the most recent multi-token `forward` activated short follow-up `.protected` preservation.
    internal private(set) var lastPrefillUsedShortFollowUpProtection: Bool = false

    /// Current sequence position (total tokens processed since init or last ``reset()``).
    public var position: Int { _position }

    /// Whether the native Metal MTP head (`mtp00`) and rollback buffers are active.
    public var hasMTP: Bool { mtpWeights != nil }

    /// Maximum verify batch width (`1` pending + drafts) configured for this pass.
    public var maxVerifyTokens: Int { hasMTP ? configuration.maxVerifyTokens : 1 }

    /// Number of verified positions stored in the MTP head's QSA cache (excluding provisional draft entries).
    public var mtpVerifiedPosition: Int { _mtpPosition - _mtpProvisionalCount }

    /// Number of provisional draft entries currently appended in the MTP head's QSA cache.
    public var mtpProvisionalCount: Int { _mtpProvisionalCount }

    /// Number of pending `(stream, nextToken)` rows waiting for ``mtpCatchUp(seeding:)``.
    public var mtpPendingCount: Int {
        mtpPendingTokens.count + (pendingGPUVerify?.pairedTokens.count ?? 0)
    }

    /// Current QSA KV cache capacity (for multi-turn reuse planning, diagnostics, and tests).
    public var qsaKVCapacity: Int? { qsaStates.values.first?.capacity }

    /// Current MTP QSA KV cache capacity, when MTP is active.
    public var mtpQSAKVCapacity: Int? { mtpQSAState?.capacity }

    private func projectedCapacity(
        from currentCap: Int?, forRequiredTokens requiredTokens: Int, exact: Bool
    ) -> Int {
        let maxCap = config.maximumPositionCount
        let clampedRequired = Swift.min(Swift.max(1, requiredTokens), maxCap)
        guard let currentCap else {
            return clampedRequired
        }
        guard clampedRequired > currentCap else {
            return currentCap
        }
        if exact {
            return clampedRequired
        }
        let doubledCap = currentCap <= maxCap / 2 ? currentCap * 2 : maxCap
        return Swift.min(maxCap, Swift.max(doubledCap, clampedRequired))
    }

    /// Exact QSA KV capacity that ``reserveQSACapacity(requiredTokens:exact:)`` will hold
    /// for `requiredTokens`, accounting for both trunk `qsaStates` and `mtpQSAState` (including
    /// configurations where `qsaStates.isEmpty` and only `mtpQSAState` is present).
    /// (`exact == false` mirrors geometric doubling; `exact == true` requests the tight clamped
    /// token capacity.)
    public func projectedQSACapacity(forRequiredTokens requiredTokens: Int, exact: Bool = false) -> Int {
        let trunkCap = qsaStates.values.first?.capacity
        let mtpCap = mtpQSAState?.capacity
        switch (trunkCap, mtpCap) {
        case (let t?, let m?):
            return Swift.max(
                projectedCapacity(from: t, forRequiredTokens: requiredTokens, exact: exact),
                projectedCapacity(from: m, forRequiredTokens: requiredTokens, exact: exact))
        case (let t?, nil):
            return projectedCapacity(from: t, forRequiredTokens: requiredTokens, exact: exact)
        case (nil, let m?):
            return projectedCapacity(from: m, forRequiredTokens: requiredTokens, exact: exact)
        case (nil, nil):
            return projectedCapacity(from: nil, forRequiredTokens: requiredTokens, exact: exact)
        }
    }

    /// Exact `memoryAccounting.stateBufferBytes` if QSA layers are resized to `qsaCapacity`.
    public func projectedStateBufferBytes(forQSACapacity qsaCapacity: Int) -> UInt64 {
        let fixedStateBytes =
            UInt64((pleConvA?.length ?? 0) + (pleConvB?.length ?? 0))
            + UInt64(gdnStates.values.reduce(0) { $0 + $1.byteCount })
        guard !qsaStates.isEmpty else { return fixedStateBytes }
        let perLayer = Self.qsaLayerStateByteCount(config: config, capacity: qsaCapacity)
        return fixedStateBytes + perLayer * UInt64(qsaStates.count)
    }

    /// Exact `memoryAccounting.mtpStateBytes` if MTP QSA state is resized to `qsaCapacity`.
    public func projectedMTPStateBufferBytes(forQSACapacity qsaCapacity: Int) -> UInt64 {
        guard mtpQSAState != nil else { return 0 }
        return Self.qsaLayerStateByteCount(config: config, capacity: qsaCapacity)
    }

    /// Grows QSA KV / indexer state buffers (and MTP QSA state when enabled) in place
    /// to cover at least `requiredTokens` while preserving all cached sequence positions.
    public func reserveQSACapacity(requiredTokens: Int, exact: Bool = false) throws {
        guard !isShutDown else { throw Qwen4GGMLPassError.shutDown }
        try ensureQSACapacity(requiredTokens: requiredTokens, exact: exact)
        try ensureMTPQSACapacity(requiredTokens: requiredTokens, exact: exact)
    }

    private static func qsaLayerStateByteCount(config c: Qwen4Config, capacity: Int) -> UInt64 {
        let f32 = UInt64(MemoryLayout<Float>.stride)
        let maxCap = c.maximumPositionCount
        let clampedCap = Swift.min(Swift.max(1, capacity), maxCap)
        let compress = Swift.max(1, c.indexerCompressRatio)
        let maxGroups = Swift.max(1, maxCap / compress)
        let groupCap = Swift.min(maxGroups, Swift.max(1, clampedCap / compress))
        let kvBytes = Swift.max(
            UInt64(16),
            UInt64(clampedCap) * UInt64(c.keyValueHeadCount) * UInt64(c.attentionHeadDimension) * f32)
        let rawBytes = Swift.max(
            UInt64(16),
            UInt64(clampedCap) * UInt64(c.indexerHeadDimension) * f32)
        let poolBytes = Swift.max(
            UInt64(16),
            UInt64(groupCap) * UInt64(c.indexerHeadDimension) * f32)
        return kvBytes * 2 + rawBytes + poolBytes
    }

    /// Queue-only `MTLResidencySet` diagnostics (for tests).
    internal var isResidencySetActive: Bool { qwen4Runtime.residency?.isActive ?? false }
    internal var residencyAllocationCount: Int { qwen4Runtime.residency?.allocationCount ?? 0 }
    internal var residencyTrackedBytes: UInt64 { qwen4Runtime.residency?.trackedResidentBytes ?? 0 }
    internal var residencyRequestCount: Int { qwen4Runtime.residency?.requestResidencyCount ?? 0 }

    /// Exact live resident Metal buffer accounting.
    public var memoryAccounting: MemoryAccounting {
        let denseLayersBytes = layers.reduce(0) { $0 + $1.stream.buffer.length }
        let finalHCBytes: Int
        if let finalHC {
            finalHCBytes =
                finalHC.norm.buffer.length
                + (finalHC.down?.buffer.length ?? 0)
                + finalHC.up.buffer.length
        } else {
            finalHCBytes = 0
        }
        let stateBytes =
            (pleConvA?.length ?? 0) + (pleConvB?.length ?? 0)
            + gdnStates.values.reduce(0) { $0 + $1.byteCount }
            + qsaStates.values.reduce(0) { $0 + $1.byteCount }
        let wsBytes =
            (workspace?.totalBytes ?? 0)
            + (logitsBuf?.length ?? 0)
            + (argmaxPartialBuf?.length ?? 0)
            + (argmaxResultBuf?.length ?? 0)
            + (rotaryInvFreqBuf?.length ?? 0)
            + (gapFiller == nil ? 0 : Qwen4GGMLGapFiller.bufferBytes)
        return MemoryAccounting(
            denseStreamBytes: denseLayersBytes + finalHCBytes,
            expertSlabBytes: expertPool.residentBufferBytes,
            headBufferBytes: residentHead?.buffer.length ?? 0,
            workspaceBytes: wsBytes,
            stateBufferBytes: stateBytes,
            quantKernelResidentBytes: quantKernels.residentBufferBytes,
            mtpDenseStreamBytes: mtpWeights?.stream.buffer.length ?? 0,
            mtpStateBytes: mtpQSAState?.byteCount ?? 0,
            mtpWorkspaceBytes: mtpWorkspace?.totalBytes ?? 0,
            rollbackBufferBytes: rollbackBuffers?.totalBytes ?? 0)
    }

    /// `MTLBinaryArchive` cache diagnostics for both Metal kernel libraries.
    var pipelineCacheStats: (quant: NativePipelineCache.Stats, qwen4: NativePipelineCache.Stats) {
        (quantKernels.pipelineCacheStats, qwen4Runtime.pipelineCache.stats)
    }

    // MARK: - Init & Shutdown

    public init(
        container: Qwen4GGMLContainer,
        configuration: Configuration = Configuration(),
        device: MTLDevice? = MTLCreateSystemDefaultDevice(),
        ubcVictimCacheConfiguration: UBCVictimCache.Configuration? = nil,
        expertSlabLockCalls: MemoryLockCalls = .system,
        backgroundNotificationCenter: NotificationCenter = .default,
        backgroundNotificationName: Notification.Name? = Qwen4GGMLPass.defaultBackgroundNotificationName
    ) throws {
        let c = container.config
        guard c.linearKeyHeadDimension <= 256, c.attentionHeadDimension <= 256 else {
            throw Qwen4GGMLPassError.unsupportedGeometry(
                "Qwen4GGMLPass supports Dk <= 256 and headDim <= 256, got Dk=\(c.linearKeyHeadDimension) headDim=\(c.attentionHeadDimension)")
        }
        guard c.indexerKeyValueHeadCount == 1 else {
            throw Qwen4GGMLPassError.unsupportedGeometry(
                "Qwen4GGMLPass requires indexer_kv_heads == 1, got \(c.indexerKeyValueHeadCount)")
        }
        guard configuration.initialKVCapacity >= 1 else {
            throw Qwen4GGMLPassError.configuration("initialKVCapacity must be >= 1")
        }
        guard container.config.attentionHeadDimension.isMultiple(of: 4),
              container.config.attentionHeadDimension <= 256
        else {
            throw Qwen4GGMLPassError.configuration(
                "attention head dimension must be a multiple of 4 up to 256, got \(container.config.attentionHeadDimension)")
        }
        guard configuration.expertQueueDepth >= 1 else {
            throw Qwen4GGMLPassError.configuration("expertQueueDepth must be >= 1")
        }
        if case .streamed(let winRows) = configuration.headMode {
            guard winRows >= 1 else {
                throw Qwen4GGMLPassError.configuration("streamed head windowRows must be >= 1")
            }
        }
        let slabWidth = configuration.expertSlabWidth ?? c.routedExpertCount
        guard slabWidth >= c.expertsPerToken, slabWidth <= c.routedExpertCount else {
            throw Qwen4GGMLPassError.configuration(
                "expertSlabWidth \(slabWidth) must be in \(c.expertsPerToken)...\(c.routedExpertCount)")
        }
        let activateMTP = configuration.enableMTP && !container.mtpExpertUnits.isEmpty
        if activateMTP {
            guard configuration.maxVerifyTokens >= 2 else {
                throw Qwen4GGMLPassError.configuration(
                    "maxVerifyTokens must be >= 2 when enableMTP is true, got \(configuration.maxVerifyTokens)")
            }
        }

        let resolvedDevice: MTLDevice
        if let device {
            resolvedDevice = device
        } else if let sys = MTLCreateSystemDefaultDevice() {
            resolvedDevice = sys
        } else {
            throw Qwen4GGMLPassError.metalUnavailable
        }

        // 1. Compile / load both Metal libraries on the SAME device with MTLBinaryArchive caching.
        let quantKernels = try GGMLQuantMetalKernels(
            device: resolvedDevice,
            pipelineCacheDirectory: configuration.pipelineCacheDirectory)
        guard let qwen4Runtime = NativeMetalRuntime(
            label: "minirun.qwen4-ggml",
            source: Qwen4GGMLMetalSource.source + Self.waveB1ExtensionMetalSource
                + Qwen4GGMLGapFiller.source,
            device: resolvedDevice,
            pipelineCacheDirectory: configuration.pipelineCacheDirectory)
        else {
            throw Qwen4GGMLPassError.metalUnavailable
        }
        let pipelines = try Self.buildPipelines(runtime: qwen4Runtime)
        var gapFiller: Qwen4GGMLGapFiller?
        if configuration.fillsGPUGaps, slabWidth < c.routedExpertCount,
            let piece = try? qwen4Runtime.pipeline(Qwen4GGMLGapFiller.pieceKernel),
            let start = try? qwen4Runtime.pipeline(Qwen4GGMLGapFiller.startKernel)
        {
            gapFiller = Qwen4GGMLGapFiller(piece: piece, start: start, device: resolvedDevice)
        }
        qwen4Runtime.pipelineCache.flush()

        // 2. Precompute partial RoPE inverse frequencies in Double -> Float32 resident buffer.
        let halfRotary = c.rotaryDimension / 2
        let invFreqs: [Float] = (0..<halfRotary).map { pair in
            Float(1.0 / Foundation.pow(c.ropeTheta, Double(2 * pair) / Double(c.rotaryDimension)))
        }
        let rotaryInvFreqBuf = try Self.makeBuffer(
            device: resolvedDevice,
            byteCount: Swift.max(16, halfRotary * MemoryLayout<Float>.stride),
            label: "minirun.qwen4ggml.rope_inv_freq")
        autoreleasepool { () -> Void in
            invFreqs.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
                guard let src = raw.baseAddress, raw.count > 0 else { return }
                memcpy(rotaryInvFreqBuf.contents(), src, raw.count)
            }
        }

        // 3. Optional per_layer_token_embd.scale (safe scalar decoding for F32 / BF16).
        let pleScale: Float
        if container.manifest.tensors["per_layer_token_embd.scale"] != nil {
            pleScale = try autoreleasepool { () throws -> Float in
                let scaleBuf = try container.loadStreamTensor(
                    "per_layer_token_embd.scale", device: resolvedDevice,
                    uncached: configuration.bypassesFileCache)
                guard scaleBuf.rows == 1, scaleBuf.cols == 1 else {
                    throw Qwen4Error.artifact(
                        "per_layer_token_embd.scale must be scalar [1], got [\(scaleBuf.rows), \(scaleBuf.cols)]")
                }
                let rawPtr = scaleBuf.buffer.contents().advanced(by: scaleBuf.byteOffset)
                switch scaleBuf.ggmlType {
                case .f32:
                    let b0 = UInt32(rawPtr.load(fromByteOffset: 0, as: UInt8.self))
                    let b1 = UInt32(rawPtr.load(fromByteOffset: 1, as: UInt8.self))
                    let b2 = UInt32(rawPtr.load(fromByteOffset: 2, as: UInt8.self))
                    let b3 = UInt32(rawPtr.load(fromByteOffset: 3, as: UInt8.self))
                    return Float(bitPattern: b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
                case .bf16:
                    let b0 = UInt16(rawPtr.load(fromByteOffset: 0, as: UInt8.self))
                    let b1 = UInt16(rawPtr.load(fromByteOffset: 1, as: UInt8.self))
                    return GGMLQuantReference.bfloat16ToFloat(b0 | (b1 << 8))
                default:
                    throw Qwen4Error.artifact(
                        "per_layer_token_embd.scale has unsupported scalar type \(scaleBuf.ggmlType.name)")
                }
            }
        } else {
            pleScale = 1.0
        }

        // 4. Load verbatim layer00..L-1 deterministic streams (resident -> uncached: false
        //    so internal storage may clean-map them while streamed experts keep F_NOCACHE)
        //    and global output_hc_* tensors.
        var loadedLayers: [LayerWeights] = []
        loadedLayers.reserveCapacity(c.numberOfLayers)
        for il in 0..<c.numberOfLayers {
            let unit = Qwen4Manifest.layerUnit(il)
            let stream = try container.loadUnitStream(
                unit: unit, device: resolvedDevice,
                uncached: false)
            let prefix = "blk.\(il)."
            let layerWeights = try Self.bindLayerWeights(
                index: il, prefix: prefix, layerKind: c.layerKinds[il], hasPLE: il == c.pleLayerIndex,
                stream: stream, config: c, behaviour: container.behaviour)
            loadedLayers.append(layerWeights)
        }

        let finalTensors = try container.loadStreamTensors(
            ["output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"],
            device: resolvedDevice,
            category: .layerDense,
            uncached: false)
        let finalHC = HCMixerWeights(
            norm: finalTensors["output_hc_norm.weight"]!,
            downInject: nil,
            down: finalTensors["output_hc_down.weight"]!,
            inject: nil,
            up: finalTensors["output_hc_up.weight"]!)

        // 5. Resident Q6_K output head (or deferred streamed row windows).
        let residentHead: GGMLHeadWindowBuffer?
        switch configuration.headMode {
        case .resident:
            residentHead = try container.loadFullHead(
                device: resolvedDevice, uncached: false)
        case .streamed:
            residentHead = nil
        }

        // 6. EXPB v3 routed-expert slab pool (auto-preloaded when full residency;
        //    Dual-FD Selective UBC Victim Cache active on SLRU when bypassesFileCache == true).
        let isFullResidency = (slabWidth == c.routedExpertCount)
        let enableUBC = !isFullResidency && configuration.bypassesFileCache && configuration.usesUBCVictimCache
        let resolvedUBCConfig: UBCVictimCache.Configuration?
        if enableUBC {
            if let explicitUBC = ubcVictimCacheConfiguration {
                resolvedUBCConfig = explicitUBC
            } else {
                let denseBytes = loadedLayers.reduce(UInt64(0)) { (acc: UInt64, lw: LayerWeights) -> UInt64 in
                    acc &+ UInt64(lw.stream.buffer.length)
                }
                let finalHCBytes = UInt64(
                    finalHC.norm.buffer.length
                        + (finalHC.down?.buffer.length ?? 0)
                        + finalHC.up.buffer.length)
                let headBytes = UInt64(residentHead?.buffer.length ?? 0)
                let slabBudgetBytes = try GGMLExpertSlabPool.totalBudgetBytes(
                    layers: try container.expertLayerDescriptors(), width: slabWidth)
                let estimatedBudgetBytes = denseBytes &+ finalHCBytes &+ headBytes &+ slabBudgetBytes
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

        // 7. Allocate initial workspace & sequence state buffers.
        let initialWorkspaceTokens = activateMTP ? configuration.maxVerifyTokens : 1
        let initialLogitsTokens = activateMTP ? configuration.maxVerifyTokens : 1
        let workspace = try Workspace(
            device: resolvedDevice,
            config: c,
            embeddingRowBytes: container.embeddingRowBytes,
            engramPageBytes: container.engramLayout.pageBytes,
            tokenCapacity: initialWorkspaceTokens)
        let logitsBuf = try Self.makeBuffer(
            device: resolvedDevice,
            byteCount: initialLogitsTokens * c.vocabularySize * MemoryLayout<Float>.stride,
            label: "minirun.qwen4ggml.ws.logits")
        let argmaxPartialBuf = try Self.makePrivateBuffer(
            device: resolvedDevice,
            byteCount: initialLogitsTokens * Self.argmaxStage1MaxGroups * Self.argmaxResultByteStride,
            label: "minirun.qwen4ggml.ws.argmax_partial")
        let argmaxResultBuf = try Self.makeBuffer(
            device: resolvedDevice,
            byteCount: initialLogitsTokens * Self.argmaxResultByteStride,
            label: "minirun.qwen4ggml.ws.argmax_result")

        let pleHist = (c.pleConvolutionKernel - 1) * c.ngramSize
        let pleStateBytes = Swift.max(16, pleHist * c.streamWidth * MemoryLayout<Float>.stride)
        let pleConvA = try Self.makeZeroedBuffer(
            device: resolvedDevice, byteCount: pleStateBytes, label: "minirun.qwen4ggml.ple_conv_a")
        let pleConvB = try Self.makeZeroedBuffer(
            device: resolvedDevice, byteCount: pleStateBytes, label: "minirun.qwen4ggml.ple_conv_b")

        let convChannels =
            2 * c.linearKeyHeadCount * c.linearKeyHeadDimension
            + c.linearValueHeadCount * c.linearValueHeadDimension
        let gdnConvBytes = Swift.max(
            16, (c.linearConvolutionKernel - 1) * convChannels * MemoryLayout<Float>.stride)
        let gdnRecBytes = Swift.max(
            16,
            c.linearValueHeadCount * c.linearValueHeadDimension * c.linearKeyHeadDimension
                * MemoryLayout<Float>.stride)

        var gdnStates: [Int: GDNLayerState] = [:]
        var qsaStates: [Int: QSALayerState] = [:]
        let initialCap = Swift.min(configuration.initialKVCapacity, c.maximumPositionCount)
        let maxGroups = Swift.max(1, c.maximumPositionCount / c.indexerCompressRatio)
        let initialGroupCap = Swift.min(maxGroups, Swift.max(1, initialCap / c.indexerCompressRatio))
        for (il, kind) in c.layerKinds.enumerated() {
            switch kind {
            case .gatedDeltaNet:
                let cA = try Self.makeZeroedBuffer(
                    device: resolvedDevice, byteCount: gdnConvBytes,
                    label: "minirun.qwen4ggml.gdn_conv_a.\(il)")
                let cB = try Self.makeZeroedBuffer(
                    device: resolvedDevice, byteCount: gdnConvBytes,
                    label: "minirun.qwen4ggml.gdn_conv_b.\(il)")
                let rec = try Self.makeZeroedBuffer(
                    device: resolvedDevice, byteCount: gdnRecBytes,
                    label: "minirun.qwen4ggml.gdn_rec.\(il)")
                gdnStates[il] = GDNLayerState(convA: cA, convB: cB, recurrent: rec)
            case .sparseAttention:
                qsaStates[il] = try Self.allocateQSAState(
                    device: resolvedDevice, config: c, layer: il,
                    capacity: initialCap, groupCapacity: initialGroupCap)
            }
        }

        // 8. Optional MTP (`mtp00`, `blk.<L>`) stream + QSA cache + workspace + rollback buffers.
        let mtpWeights: MTPWeights?
        let mtpQSAState: QSALayerState?
        let mtpWorkspace: MTPWorkspace?
        let rollbackBuffers: RollbackBuffers?
        if activateMTP, let mtpUnit = container.mtpExpertUnits.first {
            let mtpLayerIndex = c.numberOfLayers
            let mtpPrefix = "blk.\(mtpLayerIndex)."
            let mtpStream = try container.loadUnitStream(
                unit: mtpUnit, device: resolvedDevice,
                uncached: false)
            let mtpLayer = try Self.bindLayerWeights(
                index: mtpLayerIndex, prefix: mtpPrefix, layerKind: .sparseAttention,
                hasPLE: false, stream: mtpStream, config: c, behaviour: container.behaviour)
            let hcHead = HCMixerWeights(
                norm: try mtpStream.tensor(mtpPrefix + "nextn.hc_head_norm.weight"),
                downInject: nil,
                down: try mtpStream.tensor(mtpPrefix + "nextn.hc_head_down.weight"),
                inject: nil,
                up: try mtpStream.tensor(mtpPrefix + "nextn.hc_head_up.weight"))
            mtpWeights = MTPWeights(
                expertLayerIndex: mtpLayerIndex,
                stream: mtpStream,
                enorm: try mtpStream.tensor(mtpPrefix + "nextn.enorm.weight"),
                hnorm: try mtpStream.tensor(mtpPrefix + "nextn.hnorm.weight"),
                ehProj: try mtpStream.tensor(mtpPrefix + "nextn.eh_proj.weight"),
                layer: mtpLayer,
                hcHead: hcHead)
            mtpQSAState = try Self.allocateQSAState(
                device: resolvedDevice, config: c, layer: mtpLayerIndex,
                capacity: initialCap, groupCapacity: initialGroupCap)
            mtpWorkspace = try MTPWorkspace(
                device: resolvedDevice, config: c, maxRows: configuration.maxVerifyTokens)
            let hasPLELayer = loadedLayers.contains { $0.ple != nil }
            rollbackBuffers = try RollbackBuffers(
                device: resolvedDevice, config: c, hasPLE: hasPLELayer,
                maxRows: configuration.maxVerifyTokens)
        } else {
            mtpWeights = nil
            mtpQSAState = nil
            mtpWorkspace = nil
            rollbackBuffers = nil
        }

        self.container = container
        self.configuration = configuration
        self.device = resolvedDevice
        self.quantKernels = quantKernels
        self.expertPool = expertPool
        self.expertSlabLockCalls = expertSlabLockCalls
        self.slabLockNotificationCenter = backgroundNotificationCenter
        self.slabLockBackgroundNotificationName = backgroundNotificationName
        self.qwen4Runtime = qwen4Runtime
        self.pipelines = pipelines
        self.hasher = Qwen4NGramHasher(geometry: container.ngramGeometry)
        self.pleScale = pleScale
        self.routerEvent = resolvedDevice.makeSharedEvent()
        self.routerEventListener = MTLSharedEventListener(
            dispatchQueue: DispatchQueue(
                label: "minirun.qwen4ggml.router_event", qos: .userInteractive))
        self.gapFiller = gapFiller
        self.rotaryInvFreqBuf = rotaryInvFreqBuf
        self.layers = loadedLayers
        self.finalHC = finalHC
        self.residentHead = residentHead
        self.workspace = workspace
        self.logitsBuf = logitsBuf
        self.argmaxPartialBuf = argmaxPartialBuf
        self.argmaxResultBuf = argmaxResultBuf
        self.logitsTokenCapacity = initialLogitsTokens
        self.mtpWeights = mtpWeights
        self.mtpQSAState = mtpQSAState
        self.mtpWorkspace = mtpWorkspace
        self.rollbackBuffers = rollbackBuffers
        self.mtpGate = configuration.mtpGate
        self.pleNGramContext = .start(container.ngramGeometry)
        self.pleConvA = pleConvA
        self.pleConvB = pleConvB
        self.gdnStates = gdnStates
        self.qsaStates = qsaStates

        // 9. Register all permanent resident Metal buffers into the single queue-only
        //    NativeResidencySet (requestResidency == false, bounded by residencySetCapacityBytes).
        var residentBuffers: [MTLBuffer] = [
            quantKernels.gridTablesBuffer,
            rotaryInvFreqBuf,
            pleConvA,
            pleConvB,
            logitsBuf,
            argmaxPartialBuf,
            argmaxResultBuf,
            finalHC.norm.buffer,
            finalHC.up.buffer,
        ]
        if let finalDown = finalHC.down {
            residentBuffers.append(finalDown.buffer)
        }
        for lw in loadedLayers {
            residentBuffers.append(lw.stream.buffer)
        }
        if let residentHead {
            residentBuffers.append(residentHead.buffer)
        }
        if let mtpWeights {
            residentBuffers.append(mtpWeights.stream.buffer)
        }
        for state in gdnStates.values {
            residentBuffers.append(state.convA)
            residentBuffers.append(state.convB)
            residentBuffers.append(state.recurrent)
        }
        for state in qsaStates.values {
            residentBuffers.append(state.kCache)
            residentBuffers.append(state.vCache)
            residentBuffers.append(state.rawIndexK)
            residentBuffers.append(state.pooledIndexK)
        }
        if let mtpQSAState {
            residentBuffers.append(mtpQSAState.kCache)
            residentBuffers.append(mtpQSAState.vCache)
            residentBuffers.append(mtpQSAState.rawIndexK)
            residentBuffers.append(mtpQSAState.pooledIndexK)
        }
        residentBuffers.append(contentsOf: workspace.allBuffers)
        if let mtpWorkspace {
            residentBuffers.append(contentsOf: mtpWorkspace.allBuffers)
        }
        if let rollbackBuffers {
            residentBuffers.append(contentsOf: rollbackBuffers.allBuffers)
        }
        if expertPool.isFullResidency {
            for il in 0..<c.numberOfLayers {
                if let slab = expertPool.fullResidencySlab(layer: il) {
                    residentBuffers.append(slab.buffer)
                }
            }
            if let mtp = mtpWeights,
                let mtpSlab = expertPool.fullResidencySlab(layer: mtp.expertLayerIndex)
            {
                residentBuffers.append(mtpSlab.buffer)
            }
        }
        qwen4Runtime.residency?.add(residentBuffers, commit: true)
    }

    deinit {
        shutdown()
    }

    /// Resets sequence state (position = 0, zeroed GDN/PLE/QSA/MTP caches) while
    /// keeping loaded weights, slab pool, and compiled Metal pipelines warm.
    public func reset() {
        guard !isShutDown else { return }
        endDecodeTurn()
        autoreleasepool { () -> Void in
            _position = 0
            hasDecodedSinceReset = false
            prefillTokensSinceLastDecode = 0
            lastPrefillUsedShortFollowUpProtection = false
            pleNGramContext = .start(container.ngramGeometry)
            if let pleConvA { memset(pleConvA.contents(), 0, pleConvA.length) }
            if let pleConvB { memset(pleConvB.contents(), 0, pleConvB.length) }
            pleConvIsA = true
            for state in gdnStates.values {
                state.zero()
            }
            _mtpPosition = 0
            _mtpProvisionalCount = 0
            mtpPendingStreams.removeAll(keepingCapacity: false)
            mtpPendingTokens.removeAll(keepingCapacity: false)
            mtpAwaitingStream = nil
            mtpSeed = nil
            pendingGPUVerify = nil
            gpuSeedRowInHidden = nil
            lastMTPOutputRowCount = 0
            lastVerifyStreamRowCount = 0
            verifyStartPos = 0
            lastVerifyTokenCount = 0
            savedPLENGramContext = nil
        }
    }

    /// Wires streamed expert slabs with best-effort `mlock` for the active foreground session when
    /// ``Configuration/locksExpertSlabs`` is enabled and the pass is not full residency.
    ///
    /// Idempotent while already wired: back-to-back foreground replies reuse the existing lock
    /// without redundant `mlock`/`munlock` churn. Arms both an OS memory-pressure listener
    /// (`.warning` / `.critical`) and a `didEnterBackground` observer that immediately unwire all
    /// slabs when memory runs low or the app leaves the foreground. If `mlock` refuses any slab,
    /// every slab is unwired before returning so no partial lock leaks and generation continues
    /// cleanly.
    @discardableResult
    public func beginReplySlabLock() throws -> MemoryLockOutcome? {
        guard configuration.locksExpertSlabs, !expertPool.isFullResidency else { return nil }
        let startNs = DispatchTime.now().uptimeNanoseconds
        var generationToObserve: UInt64?
        let outcome: MemoryLockOutcome? = try slabLockMutex.withLock {
            guard !isShutDown else { return nil }
            if slabLockActive { return _expertSlabLock }
            let lockResult: MemoryLockOutcome?
            do {
                lockResult = try expertPool.setLocksSlabs(true, calls: expertSlabLockCalls)
            } catch {
                _ = try? expertPool.setLocksSlabs(false)
                slabLockActive = false
                throw error
            }
            let endNs = DispatchTime.now().uptimeNanoseconds
            _lastReplySlabLockSeconds =
                endNs >= startNs ? Double(endNs - startNs) / 1_000_000_000.0 : 0
            if lockResult?.isComplete != true {
                _ = try? expertPool.setLocksSlabs(false)
                _expertSlabLock = lockResult
                _slabLockReleasedForMemoryPressure = false
                _slabLockReleasedForBackground = false
                slabLockActive = false
                return lockResult
            }
            slabLockGeneration &+= 1
            let generation = slabLockGeneration
            _expertSlabLock = lockResult
            _slabLockReleasedForMemoryPressure = false
            _slabLockReleasedForBackground = false
            slabLockActive = true
            let source = DispatchSource.makeMemoryPressureSource(
                eventMask: [.warning, .critical], queue: slabLockPressureQueue)
            source.setEventHandler { [weak self] in
                self?.releaseSlabLockForMemoryPressure(generation: generation)
            }
            slabLockPressureSource = source
            source.resume()
            generationToObserve = generation
            return lockResult
        }
        if let generation = generationToObserve, let bgName = slabLockBackgroundNotificationName {
            let token = slabLockNotificationCenter.addObserver(
                forName: bgName, object: nil, queue: nil
            ) { [weak self] _ in
                self?.releaseSlabLockForBackground(generation: generation)
            }
            var observerToRemove: NSObjectProtocol?
            slabLockMutex.withLock {
                if !isShutDown && slabLockActive && slabLockGeneration == generation {
                    observerToRemove = slabLockBackgroundObserver
                    slabLockBackgroundObserver = token
                } else {
                    observerToRemove = token
                }
            }
            if let observerToRemove {
                slabLockNotificationCenter.removeObserver(observerToRemove)
            }
        }
        return outcome
    }

    /// Unwires streamed expert slabs and disarms the memory-pressure and background listeners.
    /// Safe to call repeatedly and from ``shutdown()``.
    public func endReplySlabLock() {
        let observerToRemove: NSObjectProtocol? = slabLockMutex.withLock {
            slabLockGeneration &+= 1
            if let source = slabLockPressureSource {
                source.cancel()
                slabLockPressureSource = nil
            }
            let obs = slabLockBackgroundObserver
            slabLockBackgroundObserver = nil
            let wasActive = slabLockActive
            slabLockActive = false
            if wasActive || expertPool.lockOutcome != nil {
                _ = try? expertPool.setLocksSlabs(false)
            }
            return obs
        }
        if let observerToRemove {
            slabLockNotificationCenter.removeObserver(observerToRemove)
        }
    }

    /// Immediately unwires streamed expert slabs when the app enters background.
    public func releaseSlabLockForBackground() {
        let target = slabLockMutex.withLock { slabLockGeneration }
        releaseSlabLockForBackground(generation: target)
    }

    private func releaseSlabLockForMemoryPressure(generation: UInt64) {
        let observerToRemove: NSObjectProtocol? = slabLockMutex.withLock {
            guard slabLockActive, slabLockGeneration == generation else { return nil }
            slabLockGeneration &+= 1
            if let source = slabLockPressureSource {
                source.cancel()
                slabLockPressureSource = nil
            }
            let obs = slabLockBackgroundObserver
            slabLockBackgroundObserver = nil
            slabLockActive = false
            _slabLockReleasedForMemoryPressure = true
            _ = try? expertPool.setLocksSlabs(false)
            return obs
        }
        if let observerToRemove {
            slabLockNotificationCenter.removeObserver(observerToRemove)
        }
    }

    private func releaseSlabLockForBackground(generation: UInt64) {
        let observerToRemove: NSObjectProtocol? = slabLockMutex.withLock {
            guard slabLockActive, slabLockGeneration == generation else { return nil }
            slabLockGeneration &+= 1
            if let source = slabLockPressureSource {
                source.cancel()
                slabLockPressureSource = nil
            }
            let obs = slabLockBackgroundObserver
            slabLockBackgroundObserver = nil
            slabLockActive = false
            _slabLockReleasedForBackground = true
            _ = try? expertPool.setLocksSlabs(false)
            return obs
        }
        if let observerToRemove {
            slabLockNotificationCenter.removeObserver(observerToRemove)
        }
    }

    /// Monotonic slab-lock generation token (for unit tests verifying stale async events).
    internal var slabLockGenerationForTesting: UInt64 {
        slabLockMutex.withLock { slabLockGeneration }
    }

    /// Exercises the exact memory-pressure auto-release handler deterministically in unit tests.
    internal func simulateMemoryPressureForTesting(generation: UInt64? = nil) {
        let target = generation ?? slabLockMutex.withLock { slabLockGeneration }
        releaseSlabLockForMemoryPressure(generation: target)
    }

    /// Exercises the exact background auto-release handler deterministically in unit tests.
    internal func simulateDidEnterBackgroundForTesting(generation: UInt64? = nil) {
        let target = generation ?? slabLockMutex.withLock { slabLockGeneration }
        releaseSlabLockForBackground(generation: target)
    }

    /// Releases all GPU weight/state/slab resources and shuts down the expert pool.
    /// Idempotent. Subsequent `forward`/`decode`/`verify`/`mtpStep` calls throw ``Qwen4GGMLPassError/shutDown``.
    public func shutdown() {
        let (shouldShutDown, observerToRemove): (Bool, NSObjectProtocol?) = slabLockMutex.withLock {
            guard !isShutDown else { return (false, nil) }
            isShutDown = true
            slabLockGeneration &+= 1
            if let source = slabLockPressureSource {
                source.cancel()
                slabLockPressureSource = nil
            }
            let obs = slabLockBackgroundObserver
            slabLockBackgroundObserver = nil
            let wasActive = slabLockActive
            slabLockActive = false
            if wasActive || expertPool.lockOutcome != nil {
                _ = try? expertPool.setLocksSlabs(false)
            }
            return (true, obs)
        }
        if let observerToRemove {
            slabLockNotificationCenter.removeObserver(observerToRemove)
        }
        guard shouldShutDown else { return }
        endDecodeTurn()
        gapFiller = nil
        qwen4Runtime.residency?.teardown(from: qwen4Runtime.queue)
        expertPool.shutdown()
        layers.removeAll(keepingCapacity: false)
        finalHC = nil
        residentHead = nil
        workspace = nil
        logitsBuf = nil
        argmaxPartialBuf = nil
        argmaxResultBuf = nil
        logitsTokenCapacity = 0
        rotaryInvFreqBuf = nil
        pleConvA = nil
        pleConvB = nil
        gdnStates.removeAll(keepingCapacity: false)
        qsaStates.removeAll(keepingCapacity: false)
        mtpWeights = nil
        mtpQSAState = nil
        mtpWorkspace = nil
        rollbackBuffers = nil
        _mtpPosition = 0
        _mtpProvisionalCount = 0
        mtpPendingStreams.removeAll(keepingCapacity: false)
        mtpPendingTokens.removeAll(keepingCapacity: false)
        mtpAwaitingStream = nil
        mtpSeed = nil
        pendingGPUVerify = nil
        gpuSeedRowInHidden = nil
        lastMTPOutputRowCount = 0
        lastVerifyStreamRowCount = 0
        verifyStartPos = 0
        lastVerifyTokenCount = 0
        savedPLENGramContext = nil
    }

    /// Active workspace (only accessed while `!isShutDown`).
    private var activeWorkspace: Workspace { workspace! }
    private var activeRotaryInvFreqBuf: MTLBuffer { rotaryInvFreqBuf! }

    // MARK: - Decode Rounds

    /// Opens a round of the decode: draft, verify and rollback, or one token without drafts. Until
    /// ``endDecodeRound()`` the GPU's gaps are filled (``Configuration/fillsGPUGaps``). Nothing
    /// but the decode's own work belongs in between, so no prefill and no token callback.
    public func beginDecodeRound() {
        gapFiller?.beginRound()
    }

    /// Ends the round. Without an open one it does nothing.
    public func endDecodeRound() {
        gapFiller?.endRound()
    }

    /// Ends the turn: an open round, and what still runs of the gap filler.
    public func endDecodeTurn() {
        gapFiller?.endRound()
        gapFiller?.waitForSegments()
    }

    /// Every command buffer of this pass is committed here. Returns whether a segment of the gap
    /// filler stands behind it.
    @discardableResult
    private func commit(_ cmd: MTLCommandBuffer) -> Bool {
        if let gapFiller { return gapFiller.commit(cmd) }
        cmd.commit()
        return false
    }

    // MARK: - Forward & Stateful Decode

    /// Runs a single-token stateful decode step (`T = 1`) returning only the
    /// GPU-computed deterministic argmax token ID without copying `[Float]`
    /// logits to CPU.
    public func decodeGreedy(token: Int) throws -> Int {
        let out = try decode(token: token, includeLogits: false, captureTrace: false)
        return out.lastTokenArgmax
    }

    /// Runs a single-token stateful decode step (`T = 1`).
    public func decode(
        token: Int,
        includeLogits: Bool = true,
        captureTrace: Bool = false
    ) throws -> ForwardOutput {
        let out = try forward(
            tokens: [token],
            allTokenLogits: true,
            includeLogits: includeLogits,
            captureTrace: captureTrace)
        hasDecodedSinceReset = true
        prefillTokensSinceLastDecode = 0
        return out
    }

    /// Reads one row `[vocabSize]` from the resident GPU logits buffer left by
    /// the most recent `forward`, `decode`, `decodeGreedy`, or `verify` call.
    public func readLastLogitsRow(_ row: Int = 0) -> [Float] {
        guard !isShutDown, let buf = logitsBuf else { return [] }
        let V = config.vocabularySize
        guard row >= 0, row < logitsTokenCapacity,
            (row + 1) * V * MemoryLayout<Float>.stride <= buf.length
        else { return [] }
        return autoreleasepool { () -> [Float] in
            let ptr = buf.contents().bindMemory(to: Float.self, capacity: (row + 1) * V)
            return Array(UnsafeBufferPointer(start: ptr.advanced(by: row * V), count: V))
        }
    }

    private func ensureWorkspaceCapacity(tokens: Int) throws {
        if let existing = workspace, tokens <= existing.tokenCapacity {
            return
        }
        let oldBuffers = workspace?.allBuffers ?? []
        let next = try Workspace(
            device: device,
            config: config,
            embeddingRowBytes: container.embeddingRowBytes,
            engramPageBytes: container.engramLayout.pageBytes,
            tokenCapacity: tokens)
        workspace = next
        qwen4Runtime.residency?.replace(removing: oldBuffers, adding: next.allBuffers, commit: true)
    }

    private func ensureLogitsBuffers(tokenCapacity: Int) throws -> MTLBuffer {
        if tokenCapacity <= logitsTokenCapacity,
            let existing = logitsBuf,
            argmaxPartialBuf != nil,
            argmaxResultBuf != nil
        {
            return existing
        }
        let V = config.vocabularySize
        var oldBuffers: [MTLBuffer] = []
        if let b = logitsBuf { oldBuffers.append(b) }
        if let b = argmaxPartialBuf { oldBuffers.append(b) }
        if let b = argmaxResultBuf { oldBuffers.append(b) }

        let nextLogits = try Self.makeBuffer(
            device: device,
            byteCount: tokenCapacity * V * MemoryLayout<Float>.stride,
            label: "minirun.qwen4ggml.ws.logits")
        let nextPartial = try Self.makePrivateBuffer(
            device: device,
            byteCount: tokenCapacity * Self.argmaxStage1MaxGroups * Self.argmaxResultByteStride,
            label: "minirun.qwen4ggml.ws.argmax_partial")
        let nextResult = try Self.makeBuffer(
            device: device,
            byteCount: tokenCapacity * Self.argmaxResultByteStride,
            label: "minirun.qwen4ggml.ws.argmax_result")

        logitsBuf = nextLogits
        argmaxPartialBuf = nextPartial
        argmaxResultBuf = nextResult
        logitsTokenCapacity = tokenCapacity
        qwen4Runtime.residency?.replace(
            removing: oldBuffers,
            adding: [nextLogits, nextPartial, nextResult],
            commit: true)
        return nextLogits
    }

    /// Runs a `T >= 1` prefill or decode pass on Metal GPU, advancing sequence state by `T`.
    public func forward(
        tokens: [Int],
        allTokenLogits: Bool = true,
        includeLogits: Bool = true,
        captureTrace: Bool = false
    ) throws -> ForwardOutput {
        guard !isShutDown, workspace != nil, rotaryInvFreqBuf != nil, let finalHC else {
            throw Qwen4GGMLPassError.shutDown
        }
        guard !tokens.isEmpty else {
            throw Qwen4Error.operatorInput("Qwen4GGMLPass.forward requires at least one token")
        }

        let c = config
        let T = tokens.count
        let startPos = _position
        guard T <= c.maximumPositionCount - startPos else {
            throw Qwen4Error.operatorInput(
                "sequence length \(startPos + T) exceeds maximumPositionCount \(c.maximumPositionCount)")
        }
        let D = c.hiddenSize
        let S = c.hyperConnectionCount
        let SD = S * D
        let V = c.vocabularySize
        let copyLogits = includeLogits || captureTrace

        return try autoreleasepool { () throws -> ForwardOutput in
            lastForwardCommandBufferCount = 0
            lastMTPOutputRowCount = 0
            gpuSeedRowInHidden = nil

            // Grow workspace / QSA caches if needed.
            try ensureWorkspaceCapacity(tokens: T)
            try ensureQSACapacity(requiredTokens: startPos + T)

            // Fast paths for single-token decode without trace capture:
            // 1. Full residency: 1 single CommandBuffer (zero host waits) for dense + sparse QSA + resident head + GPU argmax.
            // 2. Streaming SLRU: cross-layer CB fusion + GPU Top-K routing + GPU sparse QSA + batched K-expert MoE (L + 1 CBs).
            if T == 1 && !captureTrace && !layers.isEmpty {
                let outLogitsBuf = try ensureLogitsBuffers(tokenCapacity: 1)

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
                            finalHC: finalHC,
                            outLogitsBuf: outLogitsBuf,
                            fullSlabs: fullSlabs,
                            includeLogits: copyLogits)
                    }
                } else {
                    return try forwardSingleTokenSLRUFused(
                        token: tokens[0],
                        startPos: startPos,
                        finalHC: finalHC,
                        outLogitsBuf: outLogitsBuf,
                        includeLogits: copyLogits)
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

            // 1. Read token embedding rows -> H[T, S * D].
            try autoreleasepool { () throws -> Void in
                try container.loadEmbeddingRows(tokens, into: activeWorkspace.embStaging)
                try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                    try encodeEmbeddingToHC(encoder: encoder, tokens: T)
                }
            }

            var layerOutputs: [[Float]] = []
            var routedExpertsMap: [Int: [[Int]]] = [:]
            var routedWeightsMap: [Int: [[Float]]] = [:]
            var qsaSelectedMap: [Int: [[Int]?]] = [:]
            if captureTrace {
                layerOutputs.reserveCapacity(c.numberOfLayers)
            }

            // 2. Execute trunk layers blk.0 ..< blk.(L-1).
            for il in 0..<c.numberOfLayers {
                try autoreleasepool { () throws -> Void in
                    let layer = layers[il]

                    // 2a. PLE layer before `config.pleLayerIndex` (blk.1).
                    if let pleWeights = layer.ple {
                        try runPLE(tokens: tokens, weights: pleWeights)
                    }

                    // 2b. Pre-attention HC mix + token mixer + HC attn combine + pre-FFN HC mix +
                    //     router logits + shared expert (+ GPU Top-K when T == 1 so traced decode
                    //     matches zero-sync decode bit-for-bit).
                    switch layer.mixer {
                    case .gdn(let gdnWeights):
                        let gdnState = gdnStates[il]!
                        try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodeHCMixer(encoder: encoder, weights: layer.hcAttn, tokens: T, hasInject: true)
                            try encodeGDN(encoder: encoder, weights: gdnWeights, state: gdnState, tokens: T)
                            encodeHCCombine(encoder: encoder, tokens: T)
                            try encodeHCMixer(encoder: encoder, weights: layer.hcFfn, tokens: T, hasInject: true)
                            try encodeRouterAndSharedExpert(
                                encoder: encoder,
                                moe: layer.moe,
                                tokens: T,
                                includeSharedExpert: true,
                                routeTopKTarget: T == 1 ? (slots: nil, weights: nil, rowCount: 1) : nil)
                        }
                        gdnState.flipConv()

                    case .qsa(let qsaWeights):
                        let selected = try runQSALayerFrontAndMoEPrep(
                            layer: layer,
                            qsaWeights: qsaWeights,
                            qsaState: qsaStates[il]!,
                            tokens: T,
                            startPos: startPos,
                            encodeSingleTokenRouteTopK: (T == 1),
                            captureTrace: captureTrace)
                        if captureTrace {
                            qsaSelectedMap[il] = selected
                        }
                    }

                    // 2c. Router selection + EXPB v3 routed experts + HC FFN combine.
                    var tokenIDs: [[Int]] = []
                    var tokenWeights: [[Float]] = []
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
                            let row = Array(
                                routerFlat[(t * c.routedExpertCount)..<((t + 1) * c.routedExpertCount)])
                            let (ids, weights) = Self.routeToken(
                                logits: row, topK: c.expertsPerToken, arithmetic: behaviour.routerArithmetic)
                            tokenIDs.append(ids)
                            tokenWeights.append(weights)
                        }
                    }
                    if captureTrace {
                        routedExpertsMap[il] = tokenIDs
                        routedWeightsMap[il] = tokenWeights
                    }

                    try runRoutedExpertsAndCombine(
                        layer: il,
                        tokens: T,
                        isShortFollowUp: isShortFollowUp,
                        tokenIDs: tokenIDs,
                        tokenWeights: tokenWeights)

                    if captureTrace {
                        layerOutputs.append(readFloatBuffer(activeWorkspace.hidden, count: T * SD))
                    }
                }
            }

            // 3. Final Hyper-Connection mixer (no inject).
            try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                try encodeHCMixer(encoder: encoder, weights: finalHC, tokens: T, hasInject: false)
            }
            let finalHiddenSnap: [Float] = captureTrace
                ? readFloatBuffer(activeWorkspace.hcMixed, count: T * D) : []

            // 4. Q6_K output head projection (resident or streamed row windows) + GPU 2-stage argmax.
            let logits: [Float]
            let lastLogits: [Float]
            let headTokenCount = allTokenLogits ? T : 1
            let headInputByteOffset = allTokenLogits ? 0 : (T - 1) * D * MemoryLayout<Float>.stride
            let lastRowIdx = headTokenCount - 1
            let lastRowByteOffset = lastRowIdx * V * MemoryLayout<Float>.stride

            let outLogitsBuf = try ensureLogitsBuffers(tokenCapacity: headTokenCount)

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
                    barrier(encoder)
                    encodeArgmaxTop2(
                        encoder: encoder,
                        logits: outLogitsBuf,
                        logitsByteOffset: lastRowByteOffset,
                        rows: 1,
                        vocabSize: V)
                }
                logits = copyLogits ? readFloatBuffer(outLogitsBuf, count: headTokenCount * V) : []

            case .streamed(let windowRows):
                logits = try runStreamedHead(
                    windowRows: windowRows,
                    headTokenCount: headTokenCount,
                    headInputByteOffset: headInputByteOffset,
                    outLogitsBuf: outLogitsBuf,
                    includeLogits: copyLogits,
                    argmaxRowStart: lastRowIdx,
                    argmaxRows: 1)
            }

            if !copyLogits {
                lastLogits = []
            } else if allTokenLogits && T > 1 {
                let lastBase = (T - 1) * V
                lastLogits = Array(logits[lastBase..<(lastBase + V)])
            } else {
                lastLogits = logits
            }

            _position += T
            if T > 1 {
                prefillTokensSinceLastDecode += T
            } else if startPos > 0 {
                hasDecodedSinceReset = true
                prefillTokensSinceLastDecode = 0
            }

            let argmax = readArgmaxResult(row: 0).id
            let trace: Trace? = captureTrace
                ? Trace(
                    layerOutputs: layerOutputs,
                    routedExperts: routedExpertsMap,
                    routedWeights: routedWeightsMap,
                    qsaSelectedGroups: qsaSelectedMap,
                    finalHidden: finalHiddenSnap)
                : nil

            return ForwardOutput(
                logits: logits,
                lastTokenLogits: lastLogits,
                lastTokenArgmax: argmax,
                trace: trace)
        }
    }

    // MARK: - Zero-Host-Wait Single-CB Full-Residency Decode Fast Path (T == 1)

    private struct PreloadedPLE {
        let isPaged: Bool
        let flatRowCount: Int
        let nextContext: Qwen4NGramContext
    }

    private func preloadPLE(tokens: [Int]) throws -> PreloadedPLE {
        var nextContext = pleNGramContext
        let rowsPerToken = try hasher.rows(tokens: tokens, context: &nextContext)
        let flatRows = rowsPerToken.flatMap { $0 }
        let engramType = container.engramLayout.ggmlType
        if engramType == .q8_0 || engramType == .iq4_nl {
            _ = try container.loadEngramPages(
                forRows: flatRows,
                intoPages: activeWorkspace.engramPagesStaging,
                intoIndices: activeWorkspace.engramIndicesStaging)
            return PreloadedPLE(
                isPaged: true, flatRowCount: flatRows.count, nextContext: nextContext)
        } else {
            _ = try container.loadEngramRows(flatRows, into: activeWorkspace.engramPagesStaging)
            return PreloadedPLE(
                isPaged: false, flatRowCount: flatRows.count, nextContext: nextContext)
        }
    }

    private struct QSASparseScratch {
        let scoresBuf: MTLBuffer
        let attendedBuf: MTLBuffer
        let offsetsBuf: MTLBuffer
        let countsBuf: MTLBuffer
        let maxAttendedPerRow: Int
    }

    private func makeQSASparseScratch(
        selectingCount: Int,
        maxCompleteGroups: Int
    ) throws -> QSASparseScratch {
        let c = config
        let compress = c.indexerCompressRatio
        let groupBudget = c.indexerBudget / compress
        let maxAttendedPerRow = (groupBudget + 1) * compress
        let scoresBuf = try Self.makePrivateBuffer(
            device: device,
            byteCount: Swift.max(16, selectingCount * maxCompleteGroups * MemoryLayout<Float>.stride),
            label: "minirun.qwen4ggml.qsa_idx_scores")
        let attendedBuf = try Self.makePrivateBuffer(
            device: device,
            byteCount: Swift.max(16, selectingCount * maxAttendedPerRow * MemoryLayout<UInt32>.stride),
            label: "minirun.qwen4ggml.qsa_attended")
        let offsetsBuf = try Self.makePrivateBuffer(
            device: device,
            byteCount: Swift.max(16, selectingCount * MemoryLayout<UInt32>.stride),
            label: "minirun.qwen4ggml.qsa_offsets")
        let countsBuf = try Self.makePrivateBuffer(
            device: device,
            byteCount: Swift.max(16, selectingCount * MemoryLayout<UInt32>.stride),
            label: "minirun.qwen4ggml.qsa_counts")
        return QSASparseScratch(
            scoresBuf: scoresBuf,
            attendedBuf: attendedBuf,
            offsetsBuf: offsetsBuf,
            countsBuf: countsBuf,
            maxAttendedPerRow: maxAttendedPerRow)
    }

    private func forwardSingleTokenFullResidency(
        token: Int,
        startPos: Int,
        finalHC: HCMixerWeights,
        outLogitsBuf: MTLBuffer,
        fullSlabs: [(buffer: MTLBuffer, layout: ExpertBundleContainer.GGMLLayout)],
        includeLogits: Bool
    ) throws -> ForwardOutput {
        let c = config
        let V = c.vocabularySize
        let compress = c.indexerCompressRatio
        let groupBudget = c.indexerBudget / compress
        let firstSelectingPos = (groupBudget + 1) * compress - 1
        let isSparseSelecting = (startPos >= firstSelectingPos)
        let firstNewGroup = startPos / compress
        let endGroups = (startPos + 1) / compress
        let newGroupCount = Swift.max(0, endGroups - firstNewGroup)
        let maxCompleteGroups = endGroups

        // Pre-read host-disk embedding row and PLE n-gram pages BEFORE opening the command buffer
        // so the entire trunk (including sparse QSA selection + resident head + GPU argmax)
        // executes in ONE single CommandBuffer with zero host-GPU waits.
        try container.loadEmbeddingRows([token], into: activeWorkspace.embStaging)
        let preloadedPLE: PreloadedPLE? = layers.contains(where: { $0.ple != nil })
            ? try preloadPLE(tokens: [token]) : nil
        let sparseScratch: QSASparseScratch? = (isSparseSelecting && !qsaStates.isEmpty)
            ? try makeQSASparseScratch(selectingCount: 1, maxCompleteGroups: maxCompleteGroups)
            : nil

        var pendingPLECommit: Qwen4NGramContext?
        var pendingGDNFlips: [Int] = []
        pendingGDNFlips.reserveCapacity(c.numberOfLayers)

        guard let cmd = qwen4Runtime.queue.makeCommandBuffer() else {
            throw Qwen4GGMLPassError.commandBufferFailed("could not create MTLCommandBuffer")
        }
        let enc = try makeComputeEncoder(on: cmd)

        do {
            // 1. Embedding -> HC stream.
            try encodeEmbeddingToHC(encoder: enc, tokens: 1)

            // 2. All trunk layers in ONE command buffer (including GPU sparse QSA top-K selection!).
            for il in 0..<c.numberOfLayers {
                let layer = layers[il]
                let slab = fullSlabs[il]

                if let pleWeights = layer.ple, let ple = preloadedPLE {
                    try encodePLE(
                        encoder: enc,
                        weights: pleWeights,
                        preloaded: ple,
                        tokens: 1)
                    pendingPLECommit = ple.nextContext
                }

                switch layer.mixer {
                case .gdn(let gdnWeights):
                    let gdnState = gdnStates[il]!
                    try encodeHCMixer(encoder: enc, weights: layer.hcAttn, tokens: 1, hasInject: true)
                    try encodeGDN(encoder: enc, weights: gdnWeights, state: gdnState, tokens: 1)
                    encodeHCCombine(encoder: enc, tokens: 1)
                    try encodeHCMixer(encoder: enc, weights: layer.hcFfn, tokens: 1, hasInject: true)
                    try encodeFullResidencySingleTokenMoE(
                        encoder: enc, moe: layer.moe, slabBuffer: slab.buffer, layout: slab.layout)
                    pendingGDNFlips.append(il)

                case .qsa(let qsaWeights):
                    let qsaState = qsaStates[il]!
                    if !isSparseSelecting {
                        try encodeQSADenseFrontAndMoEPrep(
                            encoder: enc, layer: layer, qsaWeights: qsaWeights, qsaState: qsaState,
                            tokens: 1, startPos: startPos,
                            firstNewGroup: firstNewGroup, newGroupCount: newGroupCount,
                            includeRouter: false, includeSharedExpert: false)
                    } else if let scratch = sparseScratch {
                        try encodeQSASparsePhase1(
                            encoder: enc, layer: layer, qsaWeights: qsaWeights, qsaState: qsaState,
                            scoresBuf: scratch.scoresBuf, tokens: 1, startPos: startPos,
                            denseCount: 0, selectingCount: 1,
                            firstNewGroup: firstNewGroup, newGroupCount: newGroupCount,
                            maxCompleteGroups: maxCompleteGroups)
                        encodeQSASparseSelectTopK(
                            encoder: enc,
                            scratch: scratch,
                            selectingCount: 1,
                            startPos: startPos,
                            denseCount: 0,
                            maxCompleteGroups: maxCompleteGroups)
                        try encodeQSASparsePhase2(
                            encoder: enc, layer: layer, qsaWeights: qsaWeights, qsaState: qsaState,
                            attendedBuf: scratch.attendedBuf,
                            offsetsBuf: scratch.offsetsBuf,
                            countsBuf: scratch.countsBuf,
                            tokens: 1, startPos: startPos, denseCount: 0, selectingCount: 1,
                            includeRouter: false, includeSharedExpert: false)
                    }
                    try encodeFullResidencySingleTokenMoE(
                        encoder: enc, moe: layer.moe, slabBuffer: slab.buffer, layout: slab.layout)
                }
            }

            // 3. Final HC mixer + resident head + GPU 2-stage argmax in the SAME command buffer.
            try encodeHCMixer(encoder: enc, weights: finalHC, tokens: 1, hasInject: false)
            if case .resident = configuration.headMode, let head = residentHead {
                try encodeHeadSlice(
                    encoder: enc,
                    headWindow: head,
                    inputByteOffset: 0,
                    output: outLogitsBuf,
                    outputByteOffset: 0,
                    batchSize: 1)
                barrier(enc)
                encodeArgmaxTop2(
                    encoder: enc,
                    logits: outLogitsBuf,
                    logitsByteOffset: 0,
                    rows: 1,
                    vocabSize: V)
            }
        } catch {
            enc.endEncoding()
            throw error
        }

        enc.endEncoding()
        lastForwardCommandBufferCount += 1
        commit(cmd)
        cmd.waitUntilCompleted()
        if let err = cmd.error {
            throw Qwen4GGMLPassError.commandBufferFailed(err.localizedDescription)
        }
        if let nextPLE = pendingPLECommit {
            pleConvIsA.toggle()
            pleNGramContext = nextPLE
        }
        for gdnIdx in pendingGDNFlips {
            gdnStates[gdnIdx]?.flipConv()
        }

        let logits: [Float]
        switch configuration.headMode {
        case .resident:
            logits = includeLogits ? readFloatBuffer(outLogitsBuf, count: V) : []
        case .streamed(let windowRows):
            logits = try runStreamedHead(
                windowRows: windowRows,
                headTokenCount: 1,
                headInputByteOffset: 0,
                outLogitsBuf: outLogitsBuf,
                includeLogits: includeLogits)
        }

        expertPool.recordFullResidencyHits(count: c.numberOfLayers * c.expertsPerToken)
        _position += 1
        if startPos > 0 {
            hasDecodedSinceReset = true
            prefillTokensSinceLastDecode = 0
        }

        return ForwardOutput(
            logits: logits,
            lastTokenLogits: logits,
            lastTokenArgmax: readArgmaxResult(row: 0).id,
            trace: nil)
    }

    // MARK: - SLRU Cross-Layer CB Fusion + Batched MoE Fast Path (T == 1)

    private func forwardSingleTokenSLRUFused(
        token: Int,
        startPos: Int,
        finalHC: HCMixerWeights,
        outLogitsBuf: MTLBuffer,
        includeLogits: Bool
    ) throws -> ForwardOutput {
        let c = config
        let V = c.vocabularySize
        let K = c.expertsPerToken
        let compress = c.indexerCompressRatio
        let groupBudget = c.indexerBudget / compress
        let firstSelectingPos = (groupBudget + 1) * compress - 1
        let isSparseSelecting = (startPos >= firstSelectingPos)
        let firstNewGroup = startPos / compress
        let endGroups = (startPos + 1) / compress
        let newGroupCount = Swift.max(0, endGroups - firstNewGroup)
        let maxCompleteGroups = endGroups

        let sparseScratch: QSASparseScratch? = (isSparseSelecting && !qsaStates.isEmpty)
            ? try makeQSASparseScratch(selectingCount: 1, maxCompleteGroups: maxCompleteGroups)
            : nil

        // Encodes layer `nextLayer`'s PLE (if any) + front-half (including GPU sparse QSA
        // selection!) + GPU Top-K router into an already-open `encoder`. Zero extra QSA CBs!
        func encodeLayerFront(
            layerIndex nextLayer: Int,
            encoder: MTLComputeCommandEncoder,
            preloadedPLE: PreloadedPLE?,
            includeSharedExpert: Bool = true
        ) throws -> (pleNext: Qwen4NGramContext?, gdnFlip: Int?) {
            let layer = layers[nextLayer]
            var pleNext: Qwen4NGramContext?
            if let pleWeights = layer.ple, let ple = preloadedPLE {
                try encodePLE(
                    encoder: encoder,
                    weights: pleWeights,
                    preloaded: ple,
                    tokens: 1)
                pleNext = ple.nextContext
            }

            switch layer.mixer {
            case .gdn(let gdnWeights):
                let gdnState = gdnStates[nextLayer]!
                try encodeHCMixer(encoder: encoder, weights: layer.hcAttn, tokens: 1, hasInject: true)
                try encodeGDN(encoder: encoder, weights: gdnWeights, state: gdnState, tokens: 1)
                encodeHCCombine(encoder: encoder, tokens: 1)
                try encodeHCMixer(encoder: encoder, weights: layer.hcFfn, tokens: 1, hasInject: true)
                try encodeRouterAndSharedExpert(
                    encoder: encoder,
                    moe: layer.moe,
                    tokens: 1,
                    includeSharedExpert: includeSharedExpert,
                    applySharedGateScale: false,
                    routeTopKTarget: (slots: nil, weights: nil, rowCount: 1))
                return (pleNext, nextLayer)

            case .qsa(let qsaWeights):
                let qsaState = qsaStates[nextLayer]!
                if !isSparseSelecting {
                    try encodeQSADenseFrontAndMoEPrep(
                        encoder: encoder, layer: layer, qsaWeights: qsaWeights, qsaState: qsaState,
                        tokens: 1, startPos: startPos,
                        firstNewGroup: firstNewGroup, newGroupCount: newGroupCount,
                        includeSharedExpert: includeSharedExpert,
                        applySharedGateScale: false,
                        routeTopKTarget: (slots: nil, weights: nil, rowCount: 1))
                } else if let scratch = sparseScratch {
                    try encodeQSASparsePhase1(
                        encoder: encoder, layer: layer, qsaWeights: qsaWeights, qsaState: qsaState,
                        scoresBuf: scratch.scoresBuf, tokens: 1, startPos: startPos,
                        denseCount: 0, selectingCount: 1,
                        firstNewGroup: firstNewGroup, newGroupCount: newGroupCount,
                        maxCompleteGroups: maxCompleteGroups)
                    encodeQSASparseSelectTopK(
                        encoder: encoder,
                        scratch: scratch,
                        selectingCount: 1,
                        startPos: startPos,
                        denseCount: 0,
                        maxCompleteGroups: maxCompleteGroups)
                    try encodeQSASparsePhase2(
                        encoder: encoder, layer: layer, qsaWeights: qsaWeights, qsaState: qsaState,
                        attendedBuf: scratch.attendedBuf,
                        offsetsBuf: scratch.offsetsBuf,
                        countsBuf: scratch.countsBuf,
                        tokens: 1, startPos: startPos, denseCount: 0, selectingCount: 1,
                        includeSharedExpert: includeSharedExpert,
                        applySharedGateScale: false,
                        routeTopKTarget: (slots: nil, weights: nil, rowCount: 1))
                }
                return (pleNext, nil)
            }
        }

        func commitPending(
            _ pending: (pleNext: Qwen4NGramContext?, gdnFlip: Int?)
        ) {
            if let nextPLE = pending.pleNext {
                pleConvIsA.toggle()
                pleNGramContext = nextPLE
            }
            if let gdnIdx = pending.gdnFlip {
                gdnStates[gdnIdx]?.flipConv()
            }
        }

        // Overlap mode (`MINIRUN_GGML_OVERLAP=1`, default): mid-CB `MTLSharedEvent`
        // router signaling overlaps SSD reads with `sharedExpert`, and Hit-first +
        // `acquireNextReady` streams arriving miss batches with literal 0 bit diffs.
        if configuration.enableSLRUOverlap, let routerEvent = self.routerEvent {
            var inFlightEntries: [(cb: MTLCommandBuffer, lease: GGMLExpertSlabPool.Lease?)] = []
            var lastCommittedCB: MTLCommandBuffer?
            defer {
                if let last = lastCommittedCB {
                    last.waitUntilCompleted()
                }
                for entry in inFlightEntries {
                    entry.lease?.complete()
                }
            }

            func retireCompletedEarlierWork(keeping latestCB: MTLCommandBuffer) throws {
                var kept: [(cb: MTLCommandBuffer, lease: GGMLExpertSlabPool.Lease?)] = []
                kept.reserveCapacity(inFlightEntries.count)
                for entry in inFlightEntries {
                    if entry.cb === latestCB {
                        kept.append(entry)
                    } else if entry.cb.status == .completed {
                        entry.lease?.complete()
                    } else if entry.cb.status == .error || entry.cb.error != nil {
                        entry.lease?.complete()
                        if let err = entry.cb.error {
                            throw Qwen4GGMLPassError.commandBufferFailed(err.localizedDescription)
                        }
                        throw Qwen4GGMLPassError.commandBufferFailed(
                            "earlier Metal command buffer failed")
                    } else {
                        kept.append(entry)
                    }
                }
                inFlightEntries = kept
            }

            func drainAndCheckAllInFlight() throws {
                if let last = lastCommittedCB {
                    last.waitUntilCompleted()
                }
                var firstError: Error?
                for entry in inFlightEntries {
                    if entry.cb.status != .completed && entry.cb.status != .error {
                        entry.cb.waitUntilCompleted()
                    }
                    entry.lease?.complete()
                    if firstError == nil {
                        if let err = entry.cb.error {
                            firstError = Qwen4GGMLPassError.commandBufferFailed(err.localizedDescription)
                        } else if entry.cb.status == .error {
                            firstError = Qwen4GGMLPassError.commandBufferFailed(
                                "in-flight Metal command buffer failed")
                        }
                    }
                }
                inFlightEntries.removeAll(keepingCapacity: false)
                lastCommittedCB = nil
                if let firstError {
                    throw firstError
                }
            }

            func commitNonBlockingBatch(
                lease: GGMLExpertSlabPool.Lease,
                kSlotsByExpert: [Int: [Int]],
                nextContigOut: inout Int,
                canonicalToContig: inout [UInt32]
            ) throws {
                var transferredToCB = false
                defer {
                    if !transferredToCB {
                        lease.complete()
                    }
                }
                try autoreleasepool { () throws -> Void in
                    guard let cmd = qwen4Runtime.queue.makeCommandBuffer() else {
                        throw Qwen4GGMLPassError.commandBufferFailed("could not create MTLCommandBuffer")
                    }
                    let encoder = try makeComputeEncoder(on: cmd)
                    do {
                        try encodeSingleTokenExpertBatch(
                            encoder: encoder,
                            lease: lease,
                            kSlotsByExpert: kSlotsByExpert,
                            inputByteOffset: 0,
                            nextContigOut: &nextContigOut,
                            canonicalToContig: &canonicalToContig)
                    } catch {
                        encoder.endEncoding()
                        throw error
                    }
                    encoder.endEncoding()
                    lease.completeOnCommandBuffer(cmd)
                    transferredToCB = true
                    inFlightEntries.append((cb: cmd, lease: lease))
                    lastCommittedCB = cmd
                    lastForwardCommandBufferCount += 1
                    commit(cmd)
                }
            }

            func commitNextLayerFrontWithSignal(
                nextLayer: Int,
                pleNextLayer: PreloadedPLE?,
                lease: GGMLExpertSlabPool.Lease,
                encodeLayerMoE: (MTLComputeCommandEncoder) throws -> Void
            ) throws -> [Int] {
                var transferredToCB = false
                defer {
                    if !transferredToCB {
                        lease.complete()
                    }
                }
                var pending: (pleNext: Qwen4NGramContext?, gdnFlip: Int?) = (nil, nil)
                let committedCB: MTLCommandBuffer = try autoreleasepool { () throws -> MTLCommandBuffer in
                    guard let cmd = qwen4Runtime.queue.makeCommandBuffer() else {
                        throw Qwen4GGMLPassError.commandBufferFailed("could not create MTLCommandBuffer")
                    }
                    let enc1 = try makeComputeEncoder(on: cmd)
                    do {
                        try encodeLayerMoE(enc1)
                        pending = try encodeLayerFront(
                            layerIndex: nextLayer, encoder: enc1,
                            preloadedPLE: pleNextLayer, includeSharedExpert: false)
                    } catch {
                        enc1.endEncoding()
                        throw error
                    }
                    enc1.endEncoding()

                    routerEventValue &+= 1
                    let sigVal = routerEventValue
                    cmd.encodeSignalEvent(routerEvent, value: sigVal)

                    let enc2 = try makeComputeEncoder(
                        on: cmd, label: "sharedExpert MTLComputeCommandEncoder")
                    do {
                        try encodeSharedExpert(
                            encoder: enc2, moe: layers[nextLayer].moe, tokens: 1,
                            applySharedGateScale: false)
                    } catch {
                        enc2.endEncoding()
                        throw error
                    }
                    enc2.endEncoding()

                    lease.completeOnCommandBuffer(cmd)
                    transferredToCB = true
                    inFlightEntries.append((cb: cmd, lease: lease))
                    lastCommittedCB = cmd
                    try commitAndWaitForRouterSignal(
                        commandBuffer: cmd, event: routerEvent, signalValue: sigVal,
                        predictorBucket: c.layerKinds[nextLayer] == .sparseAttention ? 2 : 1)
                    return cmd
                }
                commitPending(pending)
                try retireCompletedEarlierWork(keeping: committedCB)
                return readUInt32Buffer(activeWorkspace.routedSlots, count: K).map { Int($0) }
            }

            // CB 0: embedding -> layer 0 front (Encoder 1) -> signal routerEvent -> sharedExpert (Encoder 2).
            var currentExpertIDs: [Int] = []
            try autoreleasepool { () throws -> Void in
                try container.loadEmbeddingRows([token], into: activeWorkspace.embStaging)
                let ple0: PreloadedPLE? = layers[0].ple != nil ? try preloadPLE(tokens: [token]) : nil
                var pending: (pleNext: Qwen4NGramContext?, gdnFlip: Int?) = (nil, nil)
                guard let cmd = qwen4Runtime.queue.makeCommandBuffer() else {
                    throw Qwen4GGMLPassError.commandBufferFailed("could not create MTLCommandBuffer")
                }
                let enc1 = try makeComputeEncoder(on: cmd)
                do {
                    try encodeEmbeddingToHC(encoder: enc1, tokens: 1)
                    pending = try encodeLayerFront(
                        layerIndex: 0, encoder: enc1, preloadedPLE: ple0, includeSharedExpert: false)
                } catch {
                    enc1.endEncoding()
                    throw error
                }
                enc1.endEncoding()

                routerEventValue &+= 1
                let sigVal = routerEventValue
                cmd.encodeSignalEvent(routerEvent, value: sigVal)

                let enc2 = try makeComputeEncoder(
                    on: cmd, label: "sharedExpert MTLComputeCommandEncoder")
                do {
                    try encodeSharedExpert(
                        encoder: enc2, moe: layers[0].moe, tokens: 1, applySharedGateScale: false)
                } catch {
                    enc2.endEncoding()
                    throw error
                }
                enc2.endEncoding()

                inFlightEntries.append((cb: cmd, lease: nil))
                lastCommittedCB = cmd
                try commitAndWaitForRouterSignal(
                    commandBuffer: cmd, event: routerEvent, signalValue: sigVal,
                    predictorBucket: 0)
                commitPending(pending)
                currentExpertIDs = readUInt32Buffer(activeWorkspace.routedSlots, count: K).map { Int($0) }
            }

            // Cross-layer overlap loop: layers `0 ..< L - 1`.
            for il in 0..<(c.numberOfLayers - 1) {
                currentExpertIDs = try autoreleasepool { () throws -> [Int] in
                    let nextLayer = il + 1
                    let (hitLease, pendingMisses) = try expertPool.acquireImmediateHits(
                        layer: il,
                        experts: currentExpertIDs,
                        keepExperts: currentExpertIDs,
                        scheduleDemandMisses: true)

                    if pendingMisses.isEmpty, let lease = hitLease {
                        // 100%-hit fast path: zero split CBs!
                        var transferredToCB = false
                        defer {
                            if !transferredToCB {
                                lease.complete()
                            }
                        }
                        let pleNextLayer: PreloadedPLE? = layers[nextLayer].ple != nil
                            ? try preloadPLE(tokens: [token]) : nil
                        let mappedSlots: [UInt32] = currentExpertIDs.map { (expert: Int) -> UInt32 in
                            UInt32(lease.slotOfExpert[expert]!)
                        }
                        writeUInt32Buffer(activeWorkspace.routedSlots, values: mappedSlots)
                        transferredToCB = true
                        return try commitNextLayerFrontWithSignal(
                            nextLayer: nextLayer,
                            pleNextLayer: pleNextLayer,
                            lease: lease
                        ) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodeBatchedRoutedExperts(
                                encoder: encoder, slabBuffer: lease.buffer, layout: lease.layout,
                                inputByteOffset: 0, dstElemOffset: 0, fuseCombineHC: true, rowOffset: 0)
                        }
                    }

                    // Partial-hit or all-miss path: dispatch hits immediately, then stream
                    // arriving miss batches via `acquireNextReady`.
                    var kSlotsByExpert = [Int: [Int]](minimumCapacity: K)
                    for (kSlot, expert) in currentExpertIDs.enumerated() {
                        kSlotsByExpert[expert, default: []].append(kSlot)
                    }
                    var nextContigOut = 0
                    var canonicalToContig = [UInt32](repeating: 0, count: K)
                    if let hitLease {
                        try commitNonBlockingBatch(
                            lease: hitLease,
                            kSlotsByExpert: kSlotsByExpert,
                            nextContigOut: &nextContigOut,
                            canonicalToContig: &canonicalToContig)
                    }
                    // Preload tiny next-layer PLE rows while GPU computes hits and SSD reads misses.
                    let pleNextLayer: PreloadedPLE? = layers[nextLayer].ple != nil
                        ? try preloadPLE(tokens: [token]) : nil

                    var remaining = pendingMisses
                    while !remaining.isEmpty {
                        let (batchLease, nextRemaining) = try expertPool.acquireNextReady(
                            layer: il,
                            experts: remaining,
                            keepExperts: currentExpertIDs)
                        if !nextRemaining.isEmpty {
                            try commitNonBlockingBatch(
                                lease: batchLease,
                                kSlotsByExpert: kSlotsByExpert,
                                nextContigOut: &nextContigOut,
                                canonicalToContig: &canonicalToContig)
                            remaining = nextRemaining
                        } else {
                            return try commitNextLayerFrontWithSignal(
                                nextLayer: nextLayer,
                                pleNextLayer: pleNextLayer,
                                lease: batchLease
                            ) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodeSingleTokenExpertBatch(
                                    encoder: encoder,
                                    lease: batchLease,
                                    kSlotsByExpert: kSlotsByExpert,
                                    inputByteOffset: 0,
                                    nextContigOut: &nextContigOut,
                                    canonicalToContig: &canonicalToContig)
                                barrier(encoder)
                                try encodeMoECombineHCMapped(
                                    encoder: encoder,
                                    tokens: 1,
                                    rowOffset: 0,
                                    routedDown: activeWorkspace.routedDown,
                                    weights: activeWorkspace.routedWeights,
                                    slotMap: canonicalToContig)
                                barrier(encoder)
                            }
                        }
                    }
                    preconditionFailure("unreachable: pendingMisses was non-empty")
                }
            }

            // Closing layer `L - 1`: MoE + HC combine + final HC (+ resident head + GPU argmax).
            let lastLayer = c.numberOfLayers - 1
            let isResidentHead = (configuration.headMode == .resident)
            let logits: [Float] = try autoreleasepool { () throws -> [Float] in
                func commitFinalClosingCB(
                    lease: GGMLExpertSlabPool.Lease,
                    encodeLayerMoE: (MTLComputeCommandEncoder) throws -> Void
                ) throws {
                    var transferredToCB = false
                    defer {
                        if !transferredToCB {
                            lease.complete()
                        }
                    }
                    try autoreleasepool { () throws -> Void in
                        guard let cmd = qwen4Runtime.queue.makeCommandBuffer() else {
                            throw Qwen4GGMLPassError.commandBufferFailed("could not create MTLCommandBuffer")
                        }
                        let encoder = try makeComputeEncoder(on: cmd)
                        do {
                            try encodeLayerMoE(encoder)
                            try encodeHCMixer(encoder: encoder, weights: finalHC, tokens: 1, hasInject: false)
                            if isResidentHead, let head = residentHead {
                                try encodeHeadSlice(
                                    encoder: encoder,
                                    headWindow: head,
                                    inputByteOffset: 0,
                                    output: outLogitsBuf,
                                    outputByteOffset: 0,
                                    batchSize: 1)
                                barrier(encoder)
                                encodeArgmaxTop2(
                                    encoder: encoder,
                                    logits: outLogitsBuf,
                                    logitsByteOffset: 0,
                                    rows: 1,
                                    vocabSize: V)
                            }
                        } catch {
                            encoder.endEncoding()
                            throw error
                        }
                        encoder.endEncoding()
                        lease.completeOnCommandBuffer(cmd)
                        transferredToCB = true
                        inFlightEntries.append((cb: cmd, lease: lease))
                        lastCommittedCB = cmd
                        lastForwardCommandBufferCount += 1
                        commit(cmd)
                    }
                    try drainAndCheckAllInFlight()
                }

                let (hitLease, pendingMisses) = try expertPool.acquireImmediateHits(
                    layer: lastLayer,
                    experts: currentExpertIDs,
                    keepExperts: currentExpertIDs,
                    scheduleDemandMisses: true)

                if pendingMisses.isEmpty, let lease = hitLease {
                    let mappedSlots: [UInt32] = currentExpertIDs.map { (expert: Int) -> UInt32 in
                        UInt32(lease.slotOfExpert[expert]!)
                    }
                    writeUInt32Buffer(activeWorkspace.routedSlots, values: mappedSlots)
                    try commitFinalClosingCB(lease: lease) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        try encodeBatchedRoutedExperts(
                            encoder: encoder, slabBuffer: lease.buffer, layout: lease.layout,
                            inputByteOffset: 0, dstElemOffset: 0, fuseCombineHC: true, rowOffset: 0)
                    }
                } else {
                    var kSlotsByExpert = [Int: [Int]](minimumCapacity: K)
                    for (kSlot, expert) in currentExpertIDs.enumerated() {
                        kSlotsByExpert[expert, default: []].append(kSlot)
                    }
                    var nextContigOut = 0
                    var canonicalToContig = [UInt32](repeating: 0, count: K)
                    if let hitLease {
                        try commitNonBlockingBatch(
                            lease: hitLease,
                            kSlotsByExpert: kSlotsByExpert,
                            nextContigOut: &nextContigOut,
                            canonicalToContig: &canonicalToContig)
                    }
                    var remaining = pendingMisses
                    while !remaining.isEmpty {
                        let (batchLease, nextRemaining) = try expertPool.acquireNextReady(
                            layer: lastLayer,
                            experts: remaining,
                            keepExperts: currentExpertIDs)
                        if !nextRemaining.isEmpty {
                            try commitNonBlockingBatch(
                                lease: batchLease,
                                kSlotsByExpert: kSlotsByExpert,
                                nextContigOut: &nextContigOut,
                                canonicalToContig: &canonicalToContig)
                            remaining = nextRemaining
                        } else {
                            try commitFinalClosingCB(lease: batchLease) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodeSingleTokenExpertBatch(
                                    encoder: encoder,
                                    lease: batchLease,
                                    kSlotsByExpert: kSlotsByExpert,
                                    inputByteOffset: 0,
                                    nextContigOut: &nextContigOut,
                                    canonicalToContig: &canonicalToContig)
                                barrier(encoder)
                                try encodeMoECombineHCMapped(
                                    encoder: encoder,
                                    tokens: 1,
                                    rowOffset: 0,
                                    routedDown: activeWorkspace.routedDown,
                                    weights: activeWorkspace.routedWeights,
                                    slotMap: canonicalToContig)
                                barrier(encoder)
                            }
                            remaining = []
                        }
                    }
                }

                switch configuration.headMode {
                case .resident:
                    return includeLogits ? readFloatBuffer(outLogitsBuf, count: V) : []
                case .streamed(let windowRows):
                    return try runStreamedHead(
                        windowRows: windowRows,
                        headTokenCount: 1,
                        headInputByteOffset: 0,
                        outLogitsBuf: outLogitsBuf,
                        includeLogits: includeLogits)
                }
            }

            _position += 1
            if startPos > 0 {
                hasDecodedSinceReset = true
                prefillTokensSinceLastDecode = 0
            }

            return ForwardOutput(
                logits: logits,
                lastTokenLogits: logits,
                lastTokenArgmax: readArgmaxResult(row: 0).id,
                trace: nil)
        }

        // Synchronous Wave B-1 path (`MINIRUN_GGML_OVERLAP=0`):
        // CB 0: embedding -> layer 0 front-half -> GPU Top-K router.
        var currentExpertIDs: [Int] = []
        try autoreleasepool { () throws -> Void in
            try container.loadEmbeddingRows([token], into: activeWorkspace.embStaging)
            let ple0: PreloadedPLE? = layers[0].ple != nil ? try preloadPLE(tokens: [token]) : nil
            var pending: (pleNext: Qwen4NGramContext?, gdnFlip: Int?) = (nil, nil)
            try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                try encodeEmbeddingToHC(encoder: encoder, tokens: 1)
                pending = try encodeLayerFront(layerIndex: 0, encoder: encoder, preloadedPLE: ple0)
            }
            commitPending(pending)
            currentExpertIDs = readUInt32Buffer(activeWorkspace.routedSlots, count: K).map { Int($0) }
        }

        // Fused cross-layer loop: layer `il` batched routed experts + HC combine +
        // layer `il + 1` (PLE +) front-half + GPU Top-K router in ONE command buffer!
        for il in 0..<(c.numberOfLayers - 1) {
            try autoreleasepool { () throws -> Void in
                let nextLayer = il + 1
                let pleNextLayer: PreloadedPLE? = layers[nextLayer].ple != nil
                    ? try preloadPLE(tokens: [token]) : nil
                let lease = try expertPool.acquire(layer: il, experts: currentExpertIDs)
                defer { lease.complete() }
                writeUInt32Buffer(
                    activeWorkspace.routedSlots,
                    values: lease.slotIndices.map { UInt32($0) })

                var pending: (pleNext: Qwen4NGramContext?, gdnFlip: Int?) = (nil, nil)
                try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                    lease.completeOnCommandBuffer(cmd)
                }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                    try encodeBatchedRoutedExperts(
                        encoder: encoder, slabBuffer: lease.buffer, layout: lease.layout,
                        inputByteOffset: 0, dstElemOffset: 0, fuseCombineHC: true, rowOffset: 0)
                    pending = try encodeLayerFront(
                        layerIndex: nextLayer, encoder: encoder, preloadedPLE: pleNextLayer)
                }

                if let nextPLE = pending.pleNext {
                    pleConvIsA.toggle()
                    pleNGramContext = nextPLE
                }
                if let gdnIdx = pending.gdnFlip {
                    gdnStates[gdnIdx]?.flipConv()
                }
                currentExpertIDs = readUInt32Buffer(activeWorkspace.routedSlots, count: K).map { Int($0) }
            }
        }

        // Closing CB: final layer batched routed experts + HC combine + final HC (+ resident head + GPU argmax).
        let lastLayer = c.numberOfLayers - 1
        let logits: [Float] = try autoreleasepool { () throws -> [Float] in
            let lease = try expertPool.acquire(layer: lastLayer, experts: currentExpertIDs)
            defer { lease.complete() }
            writeUInt32Buffer(
                activeWorkspace.routedSlots,
                values: lease.slotIndices.map { UInt32($0) })

            switch configuration.headMode {
            case .resident:
                let head = residentHead!
                try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                    lease.completeOnCommandBuffer(cmd)
                }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                    try encodeBatchedRoutedExperts(
                        encoder: encoder, slabBuffer: lease.buffer, layout: lease.layout,
                        inputByteOffset: 0, dstElemOffset: 0, fuseCombineHC: true, rowOffset: 0)
                    try encodeHCMixer(encoder: encoder, weights: finalHC, tokens: 1, hasInject: false)
                    try encodeHeadSlice(
                        encoder: encoder,
                        headWindow: head,
                        inputByteOffset: 0,
                        output: outLogitsBuf,
                        outputByteOffset: 0,
                        batchSize: 1)
                    barrier(encoder)
                    encodeArgmaxTop2(
                        encoder: encoder,
                        logits: outLogitsBuf,
                        logitsByteOffset: 0,
                        rows: 1,
                        vocabSize: V)
                }
                return includeLogits ? readFloatBuffer(outLogitsBuf, count: V) : []

            case .streamed(let windowRows):
                try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                    lease.completeOnCommandBuffer(cmd)
                }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                    try encodeBatchedRoutedExperts(
                        encoder: encoder, slabBuffer: lease.buffer, layout: lease.layout,
                        inputByteOffset: 0, dstElemOffset: 0, fuseCombineHC: true, rowOffset: 0)
                    try encodeHCMixer(encoder: encoder, weights: finalHC, tokens: 1, hasInject: false)
                }
                return try runStreamedHead(
                    windowRows: windowRows,
                    headTokenCount: 1,
                    headInputByteOffset: 0,
                    outLogitsBuf: outLogitsBuf,
                    includeLogits: includeLogits)
            }
        }

        _position += 1
        if startPos > 0 {
            hasDecodedSinceReset = true
            prefillTokensSinceLastDecode = 0
        }

        return ForwardOutput(
            logits: logits,
            lastTokenLogits: logits,
            lastTokenArgmax: readArgmaxResult(row: 0).id,
            trace: nil)
    }

    private func runStreamedHead(
        windowRows: Int,
        headTokenCount: Int,
        headInputByteOffset: Int,
        outLogitsBuf: MTLBuffer,
        useExactMatvec: Bool = false,
        includeLogits: Bool = true,
        argmaxRowStart: Int = 0,
        argmaxRows: Int? = nil
    ) throws -> [Float] {
        let V = config.vocabularySize
        let resolvedArgmaxRows = argmaxRows ?? headTokenCount
        let argmaxByteOffset = argmaxRowStart * V * MemoryLayout<Float>.stride
        var winOutBuf: MTLBuffer?
        var rowStart = 0
        while rowStart < V {
            let count = Swift.min(windowRows, V - rowStart)
            let isFinalWindow = (rowStart + count == V)
            try autoreleasepool { () throws -> Void in
                let headWin = try container.loadHeadWindow(
                    rowStart: rowStart, rowCount: count, device: device,
                    uncached: configuration.bypassesFileCache)
                if headTokenCount == 1 {
                    try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        try encodeHeadSlice(
                            encoder: encoder,
                            headWindow: headWin,
                            inputByteOffset: headInputByteOffset,
                            output: outLogitsBuf,
                            outputByteOffset: rowStart * MemoryLayout<Float>.stride,
                            batchSize: 1,
                            useExactMatvec: useExactMatvec)
                        if isFinalWindow && resolvedArgmaxRows > 0 {
                            barrier(encoder)
                            encodeArgmaxTop2(
                                encoder: encoder,
                                logits: outLogitsBuf,
                                logitsByteOffset: argmaxByteOffset,
                                rows: resolvedArgmaxRows,
                                vocabSize: V)
                        }
                    }
                } else {
                    let needed = headTokenCount * count * MemoryLayout<Float>.stride
                    if winOutBuf == nil || winOutBuf!.length < needed {
                        winOutBuf = try Self.makePrivateBuffer(
                            device: device, byteCount: needed,
                            label: "minirun.qwen4ggml.head_window_out")
                    }
                    let outBuf = winOutBuf!
                    try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        try encodeHeadSlice(
                            encoder: encoder,
                            headWindow: headWin,
                            inputByteOffset: headInputByteOffset,
                            output: outBuf,
                            outputByteOffset: 0,
                            batchSize: headTokenCount,
                            useExactMatvec: useExactMatvec)
                        barrier(encoder)
                        encodeCopyStrided(
                            encoder: encoder,
                            src: outBuf,
                            dst: outLogitsBuf,
                            rows: headTokenCount,
                            cols: count,
                            srcStride: count,
                            dstStride: V,
                            srcOffset: 0,
                            dstOffset: rowStart)
                        if isFinalWindow && resolvedArgmaxRows > 0 {
                            barrier(encoder)
                            encodeArgmaxTop2(
                                encoder: encoder,
                                logits: outLogitsBuf,
                                logitsByteOffset: argmaxByteOffset,
                                rows: resolvedArgmaxRows,
                                vocabSize: V)
                        }
                    }
                }
            }
            rowStart += count
        }
        return includeLogits ? readFloatBuffer(outLogitsBuf, count: headTokenCount * V) : []
    }

    // MARK: - Multi-Row Speculative Verify (T = 1...maxVerifyTokens) & Exact 1-CB Rollback

    /// Executes a fast batched multi-row verification pass (`T = 1...maxVerifyTokens`)
    /// with 0 bit diffs vs `T` sequential `decode()` steps.
    ///
    /// - Full residency: executes all trunk layers + final HC + resident head in
    ///   **1 single CommandBuffer** (splitting only when any row in
    ///   `startPos..<(startPos+T)` is sparse-selecting).
    /// - Streaming SLRU: cross-layer CB fusion + deduplicated **union-expert**
    ///   acquire per layer (falling back cleanly to per-row acquire when
    ///   `union.count > expertPool.width`).
    ///
    /// Captures pre-verify GDN/PLE snapshots and saved prefix inputs whenever
    /// `T >= 2` so ``rollback(keeping:verifyTokens:)`` restores exact GPU state
    /// in 1 CommandBuffer (`< 1 ms`), and captures pre-final-HC streams into
    /// `mtpWorkspace.verifyPreMixerStreams` for ``mtpRecordFromLastVerify(kept:consumed:)``.
    public func verify(tokens: [Int], includeLogits: Bool = true) throws -> VerifyOutput {
        guard !isShutDown, workspace != nil, rotaryInvFreqBuf != nil, let finalHC else {
            throw Qwen4GGMLPassError.shutDown
        }
        guard let mtpWs = mtpWorkspace, let rb = rollbackBuffers else {
            throw Qwen4GGMLPassError.configuration(
                "Qwen4GGMLPass.verify requires enableMTP == true on a container carrying mtp00")
        }
        let T = tokens.count
        guard T >= 1, T <= configuration.maxVerifyTokens else {
            throw Qwen4Error.operatorInput(
                "Qwen4GGMLPass.verify token count \(T) must be in 1...\(configuration.maxVerifyTokens)")
        }
        let c = config
        let startPos = _position
        guard T <= c.maximumPositionCount - startPos else {
            throw Qwen4Error.operatorInput(
                "verify sequence length \(startPos + T) exceeds maximumPositionCount \(c.maximumPositionCount)")
        }

        return try autoreleasepool { () throws -> VerifyOutput in
            // Preserve any unconsumed GPU-resident verify streams before overwriting `verifyPreMixerStreams`.
            materializePendingGPUVerifyStreamsIfNeeded()
            lastForwardCommandBufferCount = 0
            lastMTPOutputRowCount = 0
            gpuSeedRowInHidden = nil
            lastVerifyStreamRowCount = 0

            try ensureWorkspaceCapacity(tokens: T)
            let outLogitsBuf = try ensureLogitsBuffers(tokenCapacity: T)
            try ensureQSACapacity(requiredTokens: startPos + T)

            verifyStartPos = startPos
            savedPLENGramContext = pleNGramContext
            lastVerifyTokenCount = T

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
                    return try verifyFullResidency(
                        tokens: tokens,
                        startPos: startPos,
                        finalHC: finalHC,
                        outLogitsBuf: outLogitsBuf,
                        fullSlabs: fullSlabs,
                        mtpWs: mtpWs,
                        rollback: rb,
                        includeLogits: includeLogits)
                }
            }

            return try verifySLRUFused(
                tokens: tokens,
                startPos: startPos,
                finalHC: finalHC,
                outLogitsBuf: outLogitsBuf,
                mtpWs: mtpWs,
                rollback: rb,
                includeLogits: includeLogits)
        }
    }

    private func encodePreVerifySnapshotBlits(
        commandBuffer: MTLCommandBuffer,
        rollback: RollbackBuffers
    ) throws {
        guard let blit = commandBuffer.makeBlitCommandEncoder() else {
            throw Qwen4GGMLPassError.commandBufferFailed("could not create pre-verify MTLBlitCommandEncoder")
        }
        if let pleSnap = rollback.pleConvSnap, let pleConvA, let pleConvB {
            let src = pleConvIsA ? pleConvA : pleConvB
            blit.copy(from: src, sourceOffset: 0, to: pleSnap, destinationOffset: 0, size: src.length)
        }
        for il in rollback.gdn.keys.sorted() {
            guard let state = gdnStates[il], let snap = rollback.gdn[il] else { continue }
            let convSrc = state.convIn
            blit.copy(from: convSrc, sourceOffset: 0, to: snap.convSnap, destinationOffset: 0, size: convSrc.length)
            blit.copy(
                from: state.recurrent, sourceOffset: 0,
                to: snap.recSnap, destinationOffset: 0, size: state.recurrent.length)
        }
        blit.endEncoding()
    }

    private func verifyFullResidency(
        tokens: [Int],
        startPos: Int,
        finalHC: HCMixerWeights,
        outLogitsBuf: MTLBuffer,
        fullSlabs: [(buffer: MTLBuffer, layout: ExpertBundleContainer.GGMLLayout)],
        mtpWs: MTPWorkspace,
        rollback: RollbackBuffers,
        includeLogits: Bool
    ) throws -> VerifyOutput {
        let c = config
        let T = tokens.count
        let SD = c.streamWidth
        let V = c.vocabularySize
        let capturesRollback = (T >= 2)

        let compress = c.indexerCompressRatio
        let groupBudget = c.indexerBudget / compress
        let firstSelectingPos = (groupBudget + 1) * compress - 1
        let denseCount = Swift.max(0, Swift.min(T, firstSelectingPos - startPos))
        let selectingCount = T - denseCount
        let firstNewGroup = startPos / compress
        let endGroups = (startPos + T) / compress
        let newGroupCount = Swift.max(0, endGroups - firstNewGroup)
        let maxCompleteGroups = endGroups

        try container.loadEmbeddingRows(tokens, into: activeWorkspace.embStaging)
        let preloadedPLE: PreloadedPLE? = layers.contains(where: { $0.ple != nil })
            ? try preloadPLE(tokens: tokens) : nil
        let sparseScratch: QSASparseScratch? = (selectingCount > 0 && !qsaStates.isEmpty)
            ? try makeQSASparseScratch(selectingCount: selectingCount, maxCompleteGroups: maxCompleteGroups)
            : nil

        var pendingPLECommit: Qwen4NGramContext?
        var pendingGDNFlips: [Int] = []
        pendingGDNFlips.reserveCapacity(c.numberOfLayers)

        guard let cmd = qwen4Runtime.queue.makeCommandBuffer() else {
            throw Qwen4GGMLPassError.commandBufferFailed("could not create MTLCommandBuffer")
        }
        if capturesRollback {
            try encodePreVerifySnapshotBlits(commandBuffer: cmd, rollback: rollback)
        }
        let enc = try makeComputeEncoder(on: cmd)

        do {
            try encodeEmbeddingToHC(encoder: enc, tokens: T)

            for il in 0..<c.numberOfLayers {
                let layer = layers[il]
                let slab = fullSlabs[il]

                if let pleWeights = layer.ple, let ple = preloadedPLE {
                    try encodePLE(
                        encoder: enc,
                        weights: pleWeights,
                        preloaded: ple,
                        tokens: T,
                        useExactMatvec: true,
                        saveConvInTo: capturesRollback ? rollback.pleConvInSaved : nil)
                    pendingPLECommit = ple.nextContext
                }

                switch layer.mixer {
                case .gdn(let gdnWeights):
                    let gdnState = gdnStates[il]!
                    try encodeHCMixer(
                        encoder: enc, weights: layer.hcAttn, tokens: T, hasInject: true,
                        useExactMatvec: true)
                    try encodeGDN(
                        encoder: enc, weights: gdnWeights, state: gdnState, tokens: T,
                        useExactMatvec: true,
                        saveForRollback: capturesRollback ? rollback.gdn[il] : nil)
                    encodeHCCombine(encoder: enc, tokens: T)
                    try encodeHCMixer(
                        encoder: enc, weights: layer.hcFfn, tokens: T, hasInject: true,
                        useExactMatvec: true)
                    pendingGDNFlips.append(il)

                case .qsa(let qsaWeights):
                    let qsaState = qsaStates[il]!
                    if selectingCount == 0 {
                        try encodeQSADenseFrontAndMoEPrep(
                            encoder: enc, layer: layer, qsaWeights: qsaWeights, qsaState: qsaState,
                            tokens: T, startPos: startPos,
                            firstNewGroup: firstNewGroup, newGroupCount: newGroupCount,
                            useExactMatvec: true,
                            includeRouter: false, includeSharedExpert: false)
                    } else if let scratch = sparseScratch {
                        try encodeQSASparsePhase1(
                            encoder: enc, layer: layer, qsaWeights: qsaWeights, qsaState: qsaState,
                            scoresBuf: scratch.scoresBuf, tokens: T, startPos: startPos,
                            denseCount: denseCount, selectingCount: selectingCount,
                            firstNewGroup: firstNewGroup, newGroupCount: newGroupCount,
                            maxCompleteGroups: maxCompleteGroups, useExactMatvec: true)
                        encodeQSASparseSelectTopK(
                            encoder: enc,
                            scratch: scratch,
                            selectingCount: selectingCount,
                            startPos: startPos,
                            denseCount: denseCount,
                            maxCompleteGroups: maxCompleteGroups)
                        try encodeQSASparsePhase2(
                            encoder: enc, layer: layer, qsaWeights: qsaWeights, qsaState: qsaState,
                            attendedBuf: scratch.attendedBuf,
                            offsetsBuf: scratch.offsetsBuf,
                            countsBuf: scratch.countsBuf,
                            tokens: T, startPos: startPos, denseCount: denseCount,
                            selectingCount: selectingCount, useExactMatvec: true,
                            includeRouter: false, includeSharedExpert: false)
                    }
                }

                // Parallel router + shared expert + top-K + flattened `T * K` MoE + HC combine.
                try encodeFullResidencyVerifyMoE(
                    encoder: enc, moe: layer.moe, slabBuffer: slab.buffer, layout: slab.layout,
                    tokens: T, mtpWs: mtpWs)
            }

            // Capture pre-final-HC streams `[T, SD]` in parallel with `finalHC` (both only read `hidden`).
            encodeCopyStrided(
                encoder: enc, src: activeWorkspace.hidden, dst: mtpWs.verifyPreMixerStreams,
                rows: T, cols: SD, srcStride: SD, dstStride: SD)
            try encodeHCMixer(
                encoder: enc, weights: finalHC, tokens: T, hasInject: false,
                useExactMatvec: true)

            if case .resident = configuration.headMode, let head = residentHead {
                try encodeHeadSlice(
                    encoder: enc,
                    headWindow: head,
                    inputByteOffset: 0,
                    output: outLogitsBuf,
                    outputByteOffset: 0,
                    batchSize: T,
                    useExactMatvec: true)
                barrier(enc)
                encodeArgmaxTop2(
                    encoder: enc,
                    logits: outLogitsBuf,
                    logitsByteOffset: 0,
                    rows: T,
                    vocabSize: V)
            }
        } catch {
            enc.endEncoding()
            throw error
        }

        enc.endEncoding()
        lastForwardCommandBufferCount += 1
        commit(cmd)
        cmd.waitUntilCompleted()
        if let err = cmd.error {
            throw Qwen4GGMLPassError.commandBufferFailed(err.localizedDescription)
        }
        if let nextPLE = pendingPLECommit {
            pleConvIsA.toggle()
            pleNGramContext = nextPLE
        }
        for gdnIdx in pendingGDNFlips {
            gdnStates[gdnIdx]?.flipConv()
        }

        let logits: [Float]
        switch configuration.headMode {
        case .resident:
            logits = includeLogits ? readFloatBuffer(outLogitsBuf, count: T * V) : []
        case .streamed(let windowRows):
            logits = try runStreamedHead(
                windowRows: windowRows,
                headTokenCount: T,
                headInputByteOffset: 0,
                outLogitsBuf: outLogitsBuf,
                useExactMatvec: true,
                includeLogits: includeLogits)
        }

        expertPool.recordFullResidencyHits(count: T * c.numberOfLayers * c.expertsPerToken)
        _position += T
        lastVerifyStreamRowCount = T
        hasDecodedSinceReset = true
        prefillTokensSinceLastDecode = 0

        var greedy: [Int] = []
        greedy.reserveCapacity(T)
        for t in 0..<T {
            greedy.append(readArgmaxResult(row: t).id)
        }
        return VerifyOutput(
            tokens: tokens, greedyTokenIDs: greedy, logits: logits, unionExpertCounts: [])
    }

    private func verifySLRUFused(
        tokens: [Int],
        startPos: Int,
        finalHC: HCMixerWeights,
        outLogitsBuf: MTLBuffer,
        mtpWs: MTPWorkspace,
        rollback: RollbackBuffers,
        includeLogits: Bool
    ) throws -> VerifyOutput {
        let c = config
        let T = tokens.count
        let D = c.hiddenSize
        let SD = c.streamWidth
        let K = c.expertsPerToken
        let V = c.vocabularySize
        let f32 = MemoryLayout<Float>.stride
        let capturesRollback = (T >= 2)

        let compress = c.indexerCompressRatio
        let groupBudget = c.indexerBudget / compress
        let firstSelectingPos = (groupBudget + 1) * compress - 1
        let denseCount = Swift.max(0, Swift.min(T, firstSelectingPos - startPos))
        let selectingCount = T - denseCount
        let firstNewGroup = startPos / compress
        let endGroups = (startPos + T) / compress
        let newGroupCount = Swift.max(0, endGroups - firstNewGroup)
        let maxCompleteGroups = endGroups

        let sparseScratch: QSASparseScratch? = (selectingCount > 0 && !qsaStates.isEmpty)
            ? try makeQSASparseScratch(selectingCount: selectingCount, maxCompleteGroups: maxCompleteGroups)
            : nil

        let verifyRouteTarget: (slots: MTLBuffer?, weights: MTLBuffer?, rowCount: Int) = (
            slots: mtpWs.verifyRoutedSlots,
            weights: mtpWs.verifyRoutedWeights,
            rowCount: T
        )

        func encodeVerifyLayerFront(
            layerIndex nextLayer: Int,
            encoder: MTLComputeCommandEncoder,
            preloadedPLE: PreloadedPLE?,
            includeSharedExpert: Bool = true
        ) throws -> (pleNext: Qwen4NGramContext?, gdnFlip: Int?) {
            let layer = layers[nextLayer]
            var pleNext: Qwen4NGramContext?
            if let pleWeights = layer.ple, let ple = preloadedPLE {
                try encodePLE(
                    encoder: encoder,
                    weights: pleWeights,
                    preloaded: ple,
                    tokens: T,
                    useExactMatvec: true,
                    saveConvInTo: capturesRollback ? rollback.pleConvInSaved : nil)
                pleNext = ple.nextContext
            }

            switch layer.mixer {
            case .gdn(let gdnWeights):
                let gdnState = gdnStates[nextLayer]!
                try encodeHCMixer(
                    encoder: encoder, weights: layer.hcAttn, tokens: T, hasInject: true,
                    useExactMatvec: true)
                try encodeGDN(
                    encoder: encoder, weights: gdnWeights, state: gdnState, tokens: T,
                    useExactMatvec: true,
                    saveForRollback: capturesRollback ? rollback.gdn[nextLayer] : nil)
                encodeHCCombine(encoder: encoder, tokens: T)
                try encodeHCMixer(
                    encoder: encoder, weights: layer.hcFfn, tokens: T, hasInject: true,
                    useExactMatvec: true)
                try encodeRouterAndSharedExpert(
                    encoder: encoder,
                    moe: layer.moe,
                    tokens: T,
                    useExactMatvec: true,
                    includeSharedExpert: includeSharedExpert,
                    applySharedGateScale: false,
                    routeTopKTarget: verifyRouteTarget)
                return (pleNext, nextLayer)

            case .qsa(let qsaWeights):
                let qsaState = qsaStates[nextLayer]!
                if selectingCount == 0 {
                    try encodeQSADenseFrontAndMoEPrep(
                        encoder: encoder, layer: layer, qsaWeights: qsaWeights, qsaState: qsaState,
                        tokens: T, startPos: startPos,
                        firstNewGroup: firstNewGroup, newGroupCount: newGroupCount,
                        useExactMatvec: true,
                        includeSharedExpert: includeSharedExpert,
                        applySharedGateScale: false,
                        routeTopKTarget: verifyRouteTarget)
                } else if let scratch = sparseScratch {
                    try encodeQSASparsePhase1(
                        encoder: encoder, layer: layer, qsaWeights: qsaWeights, qsaState: qsaState,
                        scoresBuf: scratch.scoresBuf, tokens: T, startPos: startPos,
                        denseCount: denseCount, selectingCount: selectingCount,
                        firstNewGroup: firstNewGroup, newGroupCount: newGroupCount,
                        maxCompleteGroups: maxCompleteGroups, useExactMatvec: true)
                    encodeQSASparseSelectTopK(
                        encoder: encoder,
                        scratch: scratch,
                        selectingCount: selectingCount,
                        startPos: startPos,
                        denseCount: denseCount,
                        maxCompleteGroups: maxCompleteGroups)
                    try encodeQSASparsePhase2(
                        encoder: encoder, layer: layer, qsaWeights: qsaWeights, qsaState: qsaState,
                        attendedBuf: scratch.attendedBuf,
                        offsetsBuf: scratch.offsetsBuf,
                        countsBuf: scratch.countsBuf,
                        tokens: T, startPos: startPos, denseCount: denseCount,
                        selectingCount: selectingCount, useExactMatvec: true,
                        includeSharedExpert: includeSharedExpert,
                        applySharedGateScale: false,
                        routeTopKTarget: verifyRouteTarget)
                }
                return (pleNext, nil)
            }
        }

        func commitPending(
            _ pending: (pleNext: Qwen4NGramContext?, gdnFlip: Int?)
        ) {
            if let nextPLE = pending.pleNext {
                pleConvIsA.toggle()
                pleNGramContext = nextPLE
            }
            if let gdnIdx = pending.gdnFlip {
                gdnStates[gdnIdx]?.flipConv()
            }
        }

        func encodeTail(encoder: MTLComputeCommandEncoder, includeResidentHead: Bool) throws {
            encodeCopyStrided(
                encoder: encoder, src: activeWorkspace.hidden, dst: mtpWs.verifyPreMixerStreams,
                rows: T, cols: SD, srcStride: SD, dstStride: SD)
            try encodeHCMixer(
                encoder: encoder, weights: finalHC, tokens: T, hasInject: false,
                useExactMatvec: true)
            if includeResidentHead, let head = residentHead {
                try encodeHeadSlice(
                    encoder: encoder,
                    headWindow: head,
                    inputByteOffset: 0,
                    output: outLogitsBuf,
                    outputByteOffset: 0,
                    batchSize: T,
                    useExactMatvec: true)
                barrier(encoder)
                encodeArgmaxTop2(
                    encoder: encoder,
                    logits: outLogitsBuf,
                    logitsByteOffset: 0,
                    rows: T,
                    vocabSize: V)
            }
        }

        var unionCounts: [Int] = []
        unionCounts.reserveCapacity(c.numberOfLayers)

        // Overlap mode (`MINIRUN_GGML_OVERLAP=1`, default): mid-CB `MTLSharedEvent`
        // router signaling overlaps SSD reads with `sharedExpert`, and Hit-first +
        // `acquireNextReady` streams arriving miss batches (including narrow-SLRU
        // per-row fallback) with literal 0 bit diffs and 0 B extra workspace bytes.
        if configuration.enableSLRUOverlap, let routerEvent = self.routerEvent {
            var inFlightEntries: [(cb: MTLCommandBuffer, lease: GGMLExpertSlabPool.Lease?)] = []
            var lastCommittedCB: MTLCommandBuffer?
            defer {
                if let last = lastCommittedCB {
                    last.waitUntilCompleted()
                }
                for entry in inFlightEntries {
                    entry.lease?.complete()
                }
            }

            func retireCompletedEarlierWork(keeping latestCB: MTLCommandBuffer) throws {
                var kept: [(cb: MTLCommandBuffer, lease: GGMLExpertSlabPool.Lease?)] = []
                kept.reserveCapacity(inFlightEntries.count)
                for entry in inFlightEntries {
                    if entry.cb === latestCB {
                        kept.append(entry)
                    } else if entry.cb.status == .completed {
                        entry.lease?.complete()
                    } else if entry.cb.status == .error || entry.cb.error != nil {
                        entry.lease?.complete()
                        if let err = entry.cb.error {
                            throw Qwen4GGMLPassError.commandBufferFailed(err.localizedDescription)
                        }
                        throw Qwen4GGMLPassError.commandBufferFailed(
                            "earlier Metal command buffer failed")
                    } else {
                        kept.append(entry)
                    }
                }
                inFlightEntries = kept
            }

            func drainAndCheckAllInFlight() throws {
                if let last = lastCommittedCB {
                    last.waitUntilCompleted()
                }
                var firstError: Error?
                for entry in inFlightEntries {
                    if entry.cb.status != .completed && entry.cb.status != .error {
                        entry.cb.waitUntilCompleted()
                    }
                    entry.lease?.complete()
                    if firstError == nil {
                        if let err = entry.cb.error {
                            firstError = Qwen4GGMLPassError.commandBufferFailed(err.localizedDescription)
                        } else if entry.cb.status == .error {
                            firstError = Qwen4GGMLPassError.commandBufferFailed(
                                "in-flight Metal command buffer failed")
                        }
                    }
                }
                inFlightEntries.removeAll(keepingCapacity: false)
                lastCommittedCB = nil
                if let firstError {
                    throw firstError
                }
            }

            func commitNonBlockingCB(
                lease: GGMLExpertSlabPool.Lease,
                _ encode: (MTLComputeCommandEncoder) throws -> Void
            ) throws {
                var transferredToCB = false
                defer {
                    if !transferredToCB {
                        lease.complete()
                    }
                }
                try autoreleasepool { () throws -> Void in
                    guard let cmd = qwen4Runtime.queue.makeCommandBuffer() else {
                        throw Qwen4GGMLPassError.commandBufferFailed("could not create MTLCommandBuffer")
                    }
                    let encoder = try makeComputeEncoder(on: cmd)
                    do {
                        try encode(encoder)
                    } catch {
                        encoder.endEncoding()
                        throw error
                    }
                    encoder.endEncoding()
                    lease.completeOnCommandBuffer(cmd)
                    transferredToCB = true
                    inFlightEntries.append((cb: cmd, lease: lease))
                    lastCommittedCB = cmd
                    lastForwardCommandBufferCount += 1
                    commit(cmd)
                }
            }

            func commitBlockingAndDrainCB(
                lease: GGMLExpertSlabPool.Lease,
                _ encode: (MTLComputeCommandEncoder) throws -> Void
            ) throws {
                try commitNonBlockingCB(lease: lease, encode)
                try drainAndCheckAllInFlight()
            }

            func commitVerifyNextLayerWithSignal(
                nextLayer: Int,
                pleNextLayer: PreloadedPLE?,
                lease: GGMLExpertSlabPool.Lease,
                encodeLayerMoE: (MTLComputeCommandEncoder) throws -> Void
            ) throws -> [Int] {
                var transferredToCB = false
                defer {
                    if !transferredToCB {
                        lease.complete()
                    }
                }
                var pending: (pleNext: Qwen4NGramContext?, gdnFlip: Int?) = (nil, nil)
                let committedCB: MTLCommandBuffer = try autoreleasepool { () throws -> MTLCommandBuffer in
                    guard let cmd = qwen4Runtime.queue.makeCommandBuffer() else {
                        throw Qwen4GGMLPassError.commandBufferFailed("could not create MTLCommandBuffer")
                    }
                    let enc1 = try makeComputeEncoder(on: cmd)
                    do {
                        try encodeLayerMoE(enc1)
                        pending = try encodeVerifyLayerFront(
                            layerIndex: nextLayer, encoder: enc1,
                            preloadedPLE: pleNextLayer, includeSharedExpert: false)
                    } catch {
                        enc1.endEncoding()
                        throw error
                    }
                    enc1.endEncoding()

                    routerEventValue &+= 1
                    let sigVal = routerEventValue
                    cmd.encodeSignalEvent(routerEvent, value: sigVal)

                    let enc2 = try makeComputeEncoder(
                        on: cmd, label: "sharedExpert MTLComputeCommandEncoder")
                    do {
                        try encodeSharedExpert(
                            encoder: enc2, moe: layers[nextLayer].moe, tokens: T,
                            useExactMatvec: true, applySharedGateScale: false)
                    } catch {
                        enc2.endEncoding()
                        throw error
                    }
                    enc2.endEncoding()

                    lease.completeOnCommandBuffer(cmd)
                    transferredToCB = true
                    inFlightEntries.append((cb: cmd, lease: lease))
                    lastCommittedCB = cmd
                    try commitAndWaitForRouterSignal(
                        commandBuffer: cmd, event: routerEvent, signalValue: sigVal,
                        predictorBucket: c.layerKinds[nextLayer] == .sparseAttention ? 5 : 4)
                    return cmd
                }
                commitPending(pending)
                try retireCompletedEarlierWork(keeping: committedCB)
                return readUInt32Buffer(mtpWs.verifyRoutedSlots, count: T * K).map { Int($0) }
            }

            // CB 0: pre-verify snapshot blits (T >= 2) + embedding + layer 0 front (Encoder 1)
            //       -> signal routerEvent -> sharedExpert (Encoder 2).
            var currentFlatIDs: [Int] = []
            try autoreleasepool { () throws -> Void in
                try container.loadEmbeddingRows(tokens, into: activeWorkspace.embStaging)
                let ple0: PreloadedPLE? = layers[0].ple != nil ? try preloadPLE(tokens: tokens) : nil
                var pending: (pleNext: Qwen4NGramContext?, gdnFlip: Int?) = (nil, nil)
                guard let cmd = qwen4Runtime.queue.makeCommandBuffer() else {
                    throw Qwen4GGMLPassError.commandBufferFailed("could not create MTLCommandBuffer")
                }
                if capturesRollback {
                    try encodePreVerifySnapshotBlits(commandBuffer: cmd, rollback: rollback)
                }
                let enc1 = try makeComputeEncoder(on: cmd)
                do {
                    try encodeEmbeddingToHC(encoder: enc1, tokens: T)
                    pending = try encodeVerifyLayerFront(
                        layerIndex: 0, encoder: enc1, preloadedPLE: ple0, includeSharedExpert: false)
                } catch {
                    enc1.endEncoding()
                    throw error
                }
                enc1.endEncoding()

                routerEventValue &+= 1
                let sigVal = routerEventValue
                cmd.encodeSignalEvent(routerEvent, value: sigVal)

                let enc2 = try makeComputeEncoder(
                    on: cmd, label: "sharedExpert MTLComputeCommandEncoder")
                do {
                    try encodeSharedExpert(
                        encoder: enc2, moe: layers[0].moe, tokens: T,
                        useExactMatvec: true, applySharedGateScale: false)
                } catch {
                    enc2.endEncoding()
                    throw error
                }
                enc2.endEncoding()

                inFlightEntries.append((cb: cmd, lease: nil))
                lastCommittedCB = cmd
                try commitAndWaitForRouterSignal(
                    commandBuffer: cmd, event: routerEvent, signalValue: sigVal,
                    predictorBucket: 3)
                commitPending(pending)
                currentFlatIDs = readUInt32Buffer(mtpWs.verifyRoutedSlots, count: T * K).map { Int($0) }
            }

            let isResidentHead = (configuration.headMode == .resident)

            // Dispatches MoE for trunk layer `il` (either fusing `nextLayer` front with mid-CB
            // router signal when `il < L - 1`, or fusing `encodeTail` + drain when `il == L - 1`).
            func executeVerifyLayerMoE(layer il: Int, flatIDs: [Int]) throws -> [Int] {
                let isLastLayer = (il == c.numberOfLayers - 1)
                let nextLayer = il + 1
                let union = Array(Set(flatIDs)).sorted()
                unionCounts.append(union.count)

                func finishLayer(
                    lease: GGMLExpertSlabPool.Lease,
                    pleNextLayer: PreloadedPLE?,
                    encodeMoE: (MTLComputeCommandEncoder) throws -> Void
                ) throws -> [Int] {
                    if !isLastLayer {
                        return try commitVerifyNextLayerWithSignal(
                            nextLayer: nextLayer,
                            pleNextLayer: pleNextLayer,
                            lease: lease,
                            encodeLayerMoE: encodeMoE)
                    } else {
                        try commitBlockingAndDrainCB(lease: lease) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodeMoE(encoder)
                            try encodeTail(encoder: encoder, includeResidentHead: isResidentHead)
                        }
                        return []
                    }
                }

                if union.count <= expertPool.width {
                    let (hitLease, pendingMisses) = try expertPool.acquireImmediateHits(
                        layer: il,
                        experts: union,
                        keepExperts: union,
                        scheduleDemandMisses: true)

                    if pendingMisses.isEmpty, let lease = hitLease {
                        // 100%-hit fast path: zero split CBs!
                        var transferredToCB = false
                        defer {
                            if !transferredToCB {
                                lease.complete()
                            }
                        }
                        let pleNextLayer: PreloadedPLE? = (!isLastLayer && layers[nextLayer].ple != nil)
                            ? try preloadPLE(tokens: tokens) : nil
                        let mappedSlots: [UInt32] = flatIDs.map { (expert: Int) -> UInt32 in
                            UInt32(lease.slotOfExpert[expert]!)
                        }
                        writeUInt32Buffer(mtpWs.verifyRoutedSlots, values: mappedSlots)
                        transferredToCB = true
                        return try finishLayer(lease: lease, pleNextLayer: pleNextLayer) {
                            (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodeFlattenedVerifyRoutedExperts(
                                encoder: encoder,
                                slabBuffer: lease.buffer,
                                layout: lease.layout,
                                tokens: T,
                                mtpWs: mtpWs)
                        }
                    }

                    // Partial-hit or all-miss path: batched indexed matvec per token row into
                    // contiguous slices of `mtpWs.verifyRouted{Gate,Up,Mid,Down}` + canonical
                    // mapped reduction on the closing CB (0 B extra workspace, 0 bit diffs).
                    var pairsByExpert = [Int: [(t: Int, kSlot: Int)]](minimumCapacity: union.count)
                    for t in 0..<T {
                        for kSlot in 0..<K {
                            let expert = flatIDs[t * K + kSlot]
                            pairsByExpert[expert, default: []].append((t: t, kSlot: kSlot))
                        }
                    }
                    var nextContigOut = 0
                    var canonicalToContig = [UInt32](repeating: 0, count: T * K)
                    if let hitLease {
                        try commitNonBlockingCB(lease: hitLease) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodeVerifyExpertBatch(
                                encoder: encoder,
                                lease: hitLease,
                                pairsByExpert: pairsByExpert,
                                tokens: T,
                                mtpWs: mtpWs,
                                nextContigOut: &nextContigOut,
                                canonicalToContig: &canonicalToContig)
                        }
                    }
                    let pleNextLayer: PreloadedPLE? = (!isLastLayer && layers[nextLayer].ple != nil)
                        ? try preloadPLE(tokens: tokens) : nil

                    var remaining = pendingMisses
                    while !remaining.isEmpty {
                        let (batchLease, nextRemaining) = try expertPool.acquireNextReady(
                            layer: il,
                            experts: remaining,
                            keepExperts: union)
                        if !nextRemaining.isEmpty {
                            try commitNonBlockingCB(lease: batchLease) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodeVerifyExpertBatch(
                                    encoder: encoder,
                                    lease: batchLease,
                                    pairsByExpert: pairsByExpert,
                                    tokens: T,
                                    mtpWs: mtpWs,
                                    nextContigOut: &nextContigOut,
                                    canonicalToContig: &canonicalToContig)
                            }
                            remaining = nextRemaining
                        } else {
                            return try finishLayer(lease: batchLease, pleNextLayer: pleNextLayer) {
                                (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodeVerifyExpertBatch(
                                    encoder: encoder,
                                    lease: batchLease,
                                    pairsByExpert: pairsByExpert,
                                    tokens: T,
                                    mtpWs: mtpWs,
                                    nextContigOut: &nextContigOut,
                                    canonicalToContig: &canonicalToContig)
                                barrier(encoder)
                                try encodeMoECombineHCMapped(
                                    encoder: encoder,
                                    tokens: T,
                                    rowOffset: 0,
                                    routedDown: mtpWs.verifyRoutedDown,
                                    weights: mtpWs.verifyRoutedWeights,
                                    slotMap: canonicalToContig)
                                barrier(encoder)
                            }
                        }
                    }
                    preconditionFailure("unreachable: pendingMisses was non-empty")
                }

                // Narrow-SLRU fallback (`union.count > expertPool.width`): overlap hits and
                // misses within each row `t` (`K <= width`), draining earlier rows before
                // row `t + 1` acquires so `width == K` never deadlocks on pinned slots, and
                // fusing `nextLayer` front (or closing tail) onto row `T - 1`'s closing CB.
                for t in 0..<T {
                    let isLastRow = (t == T - 1)
                    let rowIDs = Array(flatIDs[(t * K)..<((t + 1) * K)])
                    let xByteOffset = t * D * f32
                    let dstElemOffset = t * D
                    let wByteOffset = t * K * f32

                    let (hitLease, pendingMisses) = try expertPool.acquireImmediateHits(
                        layer: il,
                        experts: rowIDs,
                        keepExperts: rowIDs,
                        scheduleDemandMisses: true)

                    if pendingMisses.isEmpty, let lease = hitLease {
                        var transferredToCB = false
                        defer {
                            if !transferredToCB {
                                lease.complete()
                            }
                        }
                        let pleNextLayer: PreloadedPLE? =
                            (isLastRow && !isLastLayer && layers[nextLayer].ple != nil)
                            ? try preloadPLE(tokens: tokens) : nil
                        let mappedSlots: [UInt32] = rowIDs.map { (expert: Int) -> UInt32 in
                            UInt32(lease.slotOfExpert[expert]!)
                        }
                        writeUInt32Buffer(activeWorkspace.routedSlots, values: mappedSlots)
                        transferredToCB = true
                        if isLastRow {
                            return try finishLayer(lease: lease, pleNextLayer: pleNextLayer) {
                                (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodeBatchedRoutedExperts(
                                    encoder: encoder,
                                    slabBuffer: lease.buffer,
                                    layout: lease.layout,
                                    inputByteOffset: xByteOffset,
                                    dstElemOffset: dstElemOffset,
                                    slotsBuf: activeWorkspace.routedSlots,
                                    slotsByteOffset: 0,
                                    weightsBuf: mtpWs.verifyRoutedWeights,
                                    weightsByteOffset: wByteOffset,
                                    fuseCombineHC: true,
                                    rowOffset: t)
                            }
                        } else {
                            try commitBlockingAndDrainCB(lease: lease) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodeBatchedRoutedExperts(
                                    encoder: encoder,
                                    slabBuffer: lease.buffer,
                                    layout: lease.layout,
                                    inputByteOffset: xByteOffset,
                                    dstElemOffset: dstElemOffset,
                                    slotsBuf: activeWorkspace.routedSlots,
                                    slotsByteOffset: 0,
                                    weightsBuf: mtpWs.verifyRoutedWeights,
                                    weightsByteOffset: wByteOffset,
                                    fuseCombineHC: true,
                                    rowOffset: t)
                            }
                            continue
                        }
                    }

                    var kSlotsByExpert = [Int: [Int]](minimumCapacity: K)
                    for (kSlot, expert) in rowIDs.enumerated() {
                        kSlotsByExpert[expert, default: []].append(kSlot)
                    }
                    var nextContigOut = 0
                    var canonicalToContig = [UInt32](repeating: 0, count: K)
                    if let hitLease {
                        try commitNonBlockingCB(lease: hitLease) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodeSingleTokenExpertBatch(
                                encoder: encoder,
                                lease: hitLease,
                                kSlotsByExpert: kSlotsByExpert,
                                inputByteOffset: xByteOffset,
                                nextContigOut: &nextContigOut,
                                canonicalToContig: &canonicalToContig)
                        }
                    }
                    let pleNextLayer: PreloadedPLE? =
                        (isLastRow && !isLastLayer && layers[nextLayer].ple != nil)
                        ? try preloadPLE(tokens: tokens) : nil

                    var remaining = pendingMisses
                    while !remaining.isEmpty {
                        let (batchLease, nextRemaining) = try expertPool.acquireNextReady(
                            layer: il,
                            experts: remaining,
                            keepExperts: rowIDs)
                        if !nextRemaining.isEmpty {
                            try commitNonBlockingCB(lease: batchLease) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodeSingleTokenExpertBatch(
                                    encoder: encoder,
                                    lease: batchLease,
                                    kSlotsByExpert: kSlotsByExpert,
                                    inputByteOffset: xByteOffset,
                                    nextContigOut: &nextContigOut,
                                    canonicalToContig: &canonicalToContig)
                            }
                            remaining = nextRemaining
                        } else if isLastRow {
                            return try finishLayer(lease: batchLease, pleNextLayer: pleNextLayer) {
                                (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodeSingleTokenExpertBatch(
                                    encoder: encoder,
                                    lease: batchLease,
                                    kSlotsByExpert: kSlotsByExpert,
                                    inputByteOffset: xByteOffset,
                                    nextContigOut: &nextContigOut,
                                    canonicalToContig: &canonicalToContig)
                                barrier(encoder)
                                try encodeMoECombineHCMapped(
                                    encoder: encoder,
                                    tokens: 1,
                                    rowOffset: t,
                                    routedDown: activeWorkspace.routedDown,
                                    weights: mtpWs.verifyRoutedWeights,
                                    weightsByteOffset: wByteOffset,
                                    slotMap: canonicalToContig)
                                barrier(encoder)
                            }
                        } else {
                            try commitBlockingAndDrainCB(lease: batchLease) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                                try encodeSingleTokenExpertBatch(
                                    encoder: encoder,
                                    lease: batchLease,
                                    kSlotsByExpert: kSlotsByExpert,
                                    inputByteOffset: xByteOffset,
                                    nextContigOut: &nextContigOut,
                                    canonicalToContig: &canonicalToContig)
                                barrier(encoder)
                                try encodeMoECombineHCMapped(
                                    encoder: encoder,
                                    tokens: 1,
                                    rowOffset: t,
                                    routedDown: activeWorkspace.routedDown,
                                    weights: mtpWs.verifyRoutedWeights,
                                    weightsByteOffset: wByteOffset,
                                    slotMap: canonicalToContig)
                                barrier(encoder)
                            }
                            remaining = []
                        }
                    }
                }
                preconditionFailure("unreachable: T >= 1")
            }

            for il in 0..<c.numberOfLayers {
                currentFlatIDs = try autoreleasepool { () throws -> [Int] in
                    try executeVerifyLayerMoE(layer: il, flatIDs: currentFlatIDs)
                }
            }

            let logits: [Float]
            switch configuration.headMode {
            case .resident:
                logits = includeLogits ? readFloatBuffer(outLogitsBuf, count: T * V) : []
            case .streamed(let windowRows):
                logits = try runStreamedHead(
                    windowRows: windowRows,
                    headTokenCount: T,
                    headInputByteOffset: 0,
                    outLogitsBuf: outLogitsBuf,
                    useExactMatvec: true,
                    includeLogits: includeLogits)
            }

            _position += T
            lastVerifyStreamRowCount = T
            hasDecodedSinceReset = true
            prefillTokensSinceLastDecode = 0

            var greedy: [Int] = []
            greedy.reserveCapacity(T)
            for t in 0..<T {
                greedy.append(readArgmaxResult(row: t).id)
            }
            return VerifyOutput(
                tokens: tokens, greedyTokenIDs: greedy, logits: logits, unionExpertCounts: unionCounts)
        }

        // Synchronous Wave B-1 path (`MINIRUN_GGML_OVERLAP=0`):
        // CB 0: pre-verify snapshot blits (when T >= 2) + embedding + layer 0 front + GPU Top-K.
        var currentFlatIDs: [Int] = []
        try autoreleasepool { () throws -> Void in
            try container.loadEmbeddingRows(tokens, into: activeWorkspace.embStaging)
            let ple0: PreloadedPLE? = layers[0].ple != nil ? try preloadPLE(tokens: tokens) : nil
            var pending: (pleNext: Qwen4NGramContext?, gdnFlip: Int?) = (nil, nil)
            guard let cmd = qwen4Runtime.queue.makeCommandBuffer() else {
                throw Qwen4GGMLPassError.commandBufferFailed("could not create MTLCommandBuffer")
            }
            if capturesRollback {
                try encodePreVerifySnapshotBlits(commandBuffer: cmd, rollback: rollback)
            }
            let encoder = try makeComputeEncoder(on: cmd)
            do {
                try encodeEmbeddingToHC(encoder: encoder, tokens: T)
                pending = try encodeVerifyLayerFront(layerIndex: 0, encoder: encoder, preloadedPLE: ple0)
            } catch {
                encoder.endEncoding()
                throw error
            }
            encoder.endEncoding()
            lastForwardCommandBufferCount += 1
            commit(cmd)
            cmd.waitUntilCompleted()
            if let err = cmd.error {
                throw Qwen4GGMLPassError.commandBufferFailed(err.localizedDescription)
            }
            commitPending(pending)
            currentFlatIDs = readUInt32Buffer(mtpWs.verifyRoutedSlots, count: T * K).map { Int($0) }
        }

        // Cross-layer fused loop with deduplicated union-expert acquire + flattened `T * K` MoE.
        for il in 0..<(c.numberOfLayers - 1) {
            try autoreleasepool { () throws -> Void in
                let nextLayer = il + 1
                let pleNextLayer: PreloadedPLE? = layers[nextLayer].ple != nil
                    ? try preloadPLE(tokens: tokens) : nil
                let union = Array(Set(currentFlatIDs)).sorted()
                unionCounts.append(union.count)

                var pending: (pleNext: Qwen4NGramContext?, gdnFlip: Int?) = (nil, nil)
                if union.count <= expertPool.width {
                    let lease = try expertPool.acquire(layer: il, experts: union)
                    defer { lease.complete() }
                    let mappedSlots: [UInt32] = currentFlatIDs.map { (expert: Int) -> UInt32 in
                        UInt32(lease.slotOfExpert[expert]!)
                    }
                    writeUInt32Buffer(mtpWs.verifyRoutedSlots, values: mappedSlots)

                    try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                        lease.completeOnCommandBuffer(cmd)
                    }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        try encodeFlattenedVerifyRoutedExperts(
                            encoder: encoder,
                            slabBuffer: lease.buffer,
                            layout: lease.layout,
                            tokens: T,
                            mtpWs: mtpWs)
                        pending = try encodeVerifyLayerFront(
                            layerIndex: nextLayer, encoder: encoder, preloadedPLE: pleNextLayer)
                    }
                } else {
                    // Narrow SLRU slab fallback: acquire per-row K experts without overflowing slabWidth.
                    for t in 0..<T {
                        let rowIDs = Array(currentFlatIDs[(t * K)..<((t + 1) * K)])
                        let lease = try expertPool.acquire(layer: il, experts: rowIDs)
                        defer { lease.complete() }
                        writeUInt32Buffer(
                            activeWorkspace.routedSlots,
                            values: lease.slotIndices.map { (slot: Int) -> UInt32 in UInt32(slot) })
                        try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                            lease.completeOnCommandBuffer(cmd)
                        }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodeBatchedRoutedExperts(
                                encoder: encoder,
                                slabBuffer: lease.buffer,
                                layout: lease.layout,
                                inputByteOffset: t * D * f32,
                                dstElemOffset: t * D,
                                slotsBuf: activeWorkspace.routedSlots,
                                slotsByteOffset: 0,
                                weightsBuf: mtpWs.verifyRoutedWeights,
                                weightsByteOffset: t * K * f32,
                                fuseCombineHC: true,
                                rowOffset: t)
                        }
                    }
                    try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        pending = try encodeVerifyLayerFront(
                            layerIndex: nextLayer, encoder: encoder, preloadedPLE: pleNextLayer)
                    }
                }

                commitPending(pending)
                currentFlatIDs = readUInt32Buffer(mtpWs.verifyRoutedSlots, count: T * K).map { Int($0) }
            }
        }

        // Closing layer `L - 1`: flattened union-expert MoE + HC combine + pre-mixer capture + final HC + head + GPU argmax.
        let lastLayer = c.numberOfLayers - 1
        let logits: [Float] = try autoreleasepool { () throws -> [Float] in
            let union = Array(Set(currentFlatIDs)).sorted()
            unionCounts.append(union.count)

            let isResidentHead = (configuration.headMode == .resident)
            if union.count <= expertPool.width {
                let lease = try expertPool.acquire(layer: lastLayer, experts: union)
                defer { lease.complete() }
                let mappedSlots: [UInt32] = currentFlatIDs.map { (expert: Int) -> UInt32 in
                    UInt32(lease.slotOfExpert[expert]!)
                }
                writeUInt32Buffer(mtpWs.verifyRoutedSlots, values: mappedSlots)
                try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                    lease.completeOnCommandBuffer(cmd)
                }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                    try encodeFlattenedVerifyRoutedExperts(
                        encoder: encoder,
                        slabBuffer: lease.buffer,
                        layout: lease.layout,
                        tokens: T,
                        mtpWs: mtpWs)
                    try encodeTail(encoder: encoder, includeResidentHead: isResidentHead)
                }
            } else {
                for t in 0..<T {
                    let rowIDs = Array(currentFlatIDs[(t * K)..<((t + 1) * K)])
                    let lease = try expertPool.acquire(layer: lastLayer, experts: rowIDs)
                    defer { lease.complete() }
                    writeUInt32Buffer(
                        activeWorkspace.routedSlots,
                        values: lease.slotIndices.map { (slot: Int) -> UInt32 in UInt32(slot) })
                    try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                        lease.completeOnCommandBuffer(cmd)
                    }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        try encodeBatchedRoutedExperts(
                            encoder: encoder,
                            slabBuffer: lease.buffer,
                            layout: lease.layout,
                            inputByteOffset: t * D * f32,
                            dstElemOffset: t * D,
                            slotsBuf: activeWorkspace.routedSlots,
                            slotsByteOffset: 0,
                            weightsBuf: mtpWs.verifyRoutedWeights,
                            weightsByteOffset: t * K * f32,
                            fuseCombineHC: true,
                            rowOffset: t)
                    }
                }
                try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                    try encodeTail(encoder: encoder, includeResidentHead: isResidentHead)
                }
            }

            switch configuration.headMode {
            case .resident:
                return includeLogits ? readFloatBuffer(outLogitsBuf, count: T * V) : []
            case .streamed(let windowRows):
                return try runStreamedHead(
                    windowRows: windowRows,
                    headTokenCount: T,
                    headInputByteOffset: 0,
                    outLogitsBuf: outLogitsBuf,
                    useExactMatvec: true,
                    includeLogits: includeLogits)
            }
        }

        _position += T
        lastVerifyStreamRowCount = T
        hasDecodedSinceReset = true
        prefillTokensSinceLastDecode = 0

        var greedy: [Int] = []
        greedy.reserveCapacity(T)
        for t in 0..<T {
            greedy.append(readArgmaxResult(row: t).id)
        }
        return VerifyOutput(
            tokens: tokens, greedyTokenIDs: greedy, logits: logits, unionExpertCounts: unionCounts)
    }

    /// Rolls back trunk GPU state after ``verify(tokens:)`` to keep only the
    /// leading `kept` tokens (`1 <= kept <= verifyTokens.count`).
    ///
    /// - When `kept == verifyTokens.count`: O(1) no-op (state is already exact).
    /// - When `1 <= kept < verifyTokens.count`: restores GDN/PLE snapshots and
    ///   replays the `kept`-token saved prefix in **1 Metal CommandBuffer**
    ///   (`< 1 ms`), rewinds `_position = verifyStartPos + kept`, and restores
    ///   `pleNGramContext` with 0 bit diffs vs `kept` sequential `decode()` steps.
    public func rollback(keeping kept: Int, verifyTokens: [Int]) throws {
        guard !isShutDown, workspace != nil else {
            throw Qwen4GGMLPassError.shutDown
        }
        guard let rb = rollbackBuffers else {
            throw Qwen4GGMLPassError.configuration(
                "Qwen4GGMLPass.rollback requires enableMTP == true on a container carrying mtp00")
        }
        let T = verifyTokens.count
        guard T >= 1, T == lastVerifyTokenCount, verifyStartPos + T == _position else {
            throw Qwen4Error.operatorInput(
                "Qwen4GGMLPass.rollback verifyTokens (\(T)) does not match active verify state")
        }
        guard kept >= 1, kept <= T else {
            throw Qwen4Error.operatorInput(
                "Qwen4GGMLPass.rollback keeping=\(kept) must be in 1...\(T)")
        }

        if kept == T {
            lastRollbackCommandBufferCount = 0
            return
        }

        let c = config
        let D = c.hiddenSize
        let S = c.hyperConnectionCount
        let SD = S * D
        let Hk = c.linearKeyHeadCount
        let Hv = c.linearValueHeadCount
        let Dk = c.linearKeyHeadDimension
        let Dv = c.linearValueHeadDimension
        let convChannels = 2 * Hk * Dk + Hv * Dv
        let gdnK = c.linearConvolutionKernel
        let eps = c.rmsNormEpsilon
        let sortedGDNLayers = rb.gdn.keys.sorted()

        try autoreleasepool { () throws -> Void in
            guard let cmd = qwen4Runtime.queue.makeCommandBuffer() else {
                throw Qwen4GGMLPassError.commandBufferFailed("could not create rollback MTLCommandBuffer")
            }

            // 1. Restore pre-verify GDN recurrent matrices in one blit encoder.
            if !sortedGDNLayers.isEmpty {
                guard let blit = cmd.makeBlitCommandEncoder() else {
                    throw Qwen4GGMLPassError.commandBufferFailed("could not create rollback MTLBlitCommandEncoder")
                }
                for il in sortedGDNLayers {
                    guard let state = gdnStates[il], let snap = rb.gdn[il] else { continue }
                    blit.copy(
                        from: snap.recSnap, sourceOffset: 0,
                        to: state.recurrent, destinationOffset: 0, size: snap.recSnap.length)
                }
                blit.endEncoding()
            }

            // 2. Replay the kept-token prefix for PLE conv and every GDN layer in one compute encoder.
            let encoder = try makeComputeEncoder(on: cmd, label: "rollback MTLComputeCommandEncoder")
            do {
                if let pleSnap = rb.pleConvSnap,
                    let pleConvInSaved = rb.pleConvInSaved,
                    let pleConvA,
                    let pleLayer = layers.first(where: { $0.ple != nil }),
                    let pleWeights = pleLayer.ple
                {
                    var convParams: PLEParamsTuple = (
                        UInt64(pleWeights.conv1d.byteOffset),
                        UInt32(kept), UInt32(D), UInt32(S),
                        UInt32(c.pleConvolutionKernel), UInt32(c.ngramSize),
                        pleWeights.conv1d.ggmlType == .bf16 ? 1 : 0,
                        1.0, 0
                    )
                    encoder.setComputePipelineState(pipelines.pleDilatedConvAdd)
                    encoder.setBuffer(activeWorkspace.hidden, offset: 0, index: 0)
                    encoder.setBuffer(pleConvInSaved, offset: 0, index: 1)
                    encoder.setBuffer(pleConvInSaved, offset: 0, index: 2)
                    encoder.setBuffer(pleSnap, offset: 0, index: 3)
                    encoder.setBuffer(pleConvA, offset: 0, index: 4)
                    encoder.setBuffer(pleWeights.conv1d.buffer, offset: 0, index: 5)
                    encoder.setBytes(&convParams, length: MemoryLayout<PLEParamsTuple>.stride, index: 6)
                    dispatch1D(encoder: encoder, count: SD)
                }

                for il in sortedGDNLayers {
                    guard let state = gdnStates[il],
                        let snap = rb.gdn[il],
                        case .gdn(let gdnWeights) = layers[il].mixer
                    else { continue }

                    var convP: GDNParamsTuple = (
                        UInt64(gdnWeights.conv1d.byteOffset), 0,
                        UInt32(kept), UInt32(Hk), UInt32(Hv), UInt32(Dk), UInt32(Dv), UInt32(gdnK),
                        UInt32(convChannels), 0,
                        gdnWeights.conv1d.ggmlType == .bf16 ? 1 : 0, eps
                    )
                    encoder.setComputePipelineState(pipelines.gdnConvSiLU)
                    encoder.setBuffer(snap.savedQKV, offset: 0, index: 0)
                    encoder.setBuffer(snap.convSnap, offset: 0, index: 1)
                    encoder.setBuffer(state.convA, offset: 0, index: 2)
                    encoder.setBuffer(gdnWeights.conv1d.buffer, offset: 0, index: 3)
                    encoder.setBuffer(activeWorkspace.gdnConvOut, offset: 0, index: 4)
                    encoder.setBytes(&convP, length: MemoryLayout<GDNParamsTuple>.stride, index: 5)
                    encoder.setBuffer(activeWorkspace.gdnConvOut, offset: 0, index: 6)
                    dispatch1D(encoder: encoder, count: convChannels)

                    barrier(encoder)

                    encoder.setComputePipelineState(
                        Dk <= 128 ? pipelines.gdnL2NormQK128 : pipelines.gdnL2NormQK)
                    encoder.setBuffer(activeWorkspace.gdnConvOut, offset: 0, index: 0)
                    encoder.setBuffer(activeWorkspace.gdnQNorm, offset: 0, index: 1)
                    encoder.setBuffer(activeWorkspace.gdnKNorm, offset: 0, index: 2)
                    encoder.setBytes(&convP, length: MemoryLayout<GDNParamsTuple>.stride, index: 3)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: kept * Hk, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: Dk <= 128 ? 128 : 256, height: 1, depth: 1))

                    barrier(encoder)

                    encoder.setComputePipelineState(
                        Dk == 128 ? pipelines.gdnRecurrenceDk128 : pipelines.gdnRecurrence)
                    encoder.setBuffer(activeWorkspace.gdnQNorm, offset: 0, index: 0)
                    encoder.setBuffer(activeWorkspace.gdnKNorm, offset: 0, index: 1)
                    encoder.setBuffer(activeWorkspace.gdnConvOut, offset: 0, index: 2)
                    encoder.setBuffer(snap.savedBeta, offset: 0, index: 3)
                    encoder.setBuffer(snap.savedDecay, offset: 0, index: 4)
                    encoder.setBuffer(state.recurrent, offset: 0, index: 5)
                    encoder.setBuffer(activeWorkspace.gdnCoreOut, offset: 0, index: 6)
                    encoder.setBytes(&convP, length: MemoryLayout<GDNParamsTuple>.stride, index: 7)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: (Dv + 3) / 4, height: Hv, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))

                    barrier(encoder)
                }
            }
            encoder.endEncoding()
            lastRollbackCommandBufferCount = 1
            commit(cmd)
            cmd.waitUntilCompleted()
            if let err = cmd.error {
                throw Qwen4GGMLPassError.commandBufferFailed(err.localizedDescription)
            }
        }

        // 3. Commit Swift state pointers and n-gram context after GPU replay succeeds.
        if rb.pleConvSnap != nil {
            pleConvIsA = true
        }
        for il in sortedGDNLayers {
            gdnStates[il]?.convIsA = true
        }
        _position = verifyStartPos + kept
        if var restoredContext = savedPLENGramContext {
            _ = try hasher.rows(tokens: Array(verifyTokens.prefix(kept)), context: &restoredContext)
            pleNGramContext = restoredContext
        }
        lastVerifyTokenCount = kept
        lastVerifyStreamRowCount = kept
        lastMTPOutputRowCount = 0
        gpuSeedRowInHidden = nil
    }

    // MARK: - Native Metal Multi-Token Prediction (`mtp00`, `blk.<L>`)

    /// Copies any pending GPU-resident verify streams out of `mtpWorkspace.verifyPreMixerStreams`
    /// into CPU queues before `verifyPreMixerStreams` is overwritten or mixed with CPU streams.
    private func materializePendingGPUVerifyStreamsIfNeeded() {
        guard let gpu = pendingGPUVerify else { return }
        pendingGPUVerify = nil
        guard let mtpWs = mtpWorkspace, gpu.rowCount > 0 else { return }
        let SD = config.streamWidth
        let totalRows = gpu.rowStart + gpu.rowCount
        let flat = readFloatBuffer(mtpWs.verifyPreMixerStreams, count: totalRows * SD)
        for i in 0..<gpu.pairedTokens.count {
            let base = (gpu.rowStart + i) * SD
            mtpPendingStreams.append(Array(flat[base..<(base + SD)]))
            mtpPendingTokens.append(gpu.pairedTokens[i])
        }
        if gpu.awaitingLastRow {
            let lastBase = (gpu.rowStart + gpu.rowCount - 1) * SD
            mtpAwaitingStream = Array(flat[lastBase..<(lastBase + SD)])
        }
    }

    /// Records verified trunk pre-mixer streams `[consumed.count * S * D]` for
    /// `consumed` tokens into the MTP catch-up queue.
    public func mtpRecord(streams: [Float], consumed: [Int]) throws {
        guard !isShutDown else { throw Qwen4GGMLPassError.shutDown }
        guard hasMTP else {
            throw Qwen4GGMLPassError.configuration("mtpRecord requires enableMTP == true with mtp00")
        }
        let SD = config.streamWidth
        guard !consumed.isEmpty, streams.count == consumed.count * SD else {
            throw Qwen4Error.operatorInput(
                "mtpRecord expected \(consumed.count * SD) stream values for \(consumed.count) tokens, got \(streams.count)")
        }
        materializePendingGPUVerifyStreamsIfNeeded()
        if let awaiting = mtpAwaitingStream {
            mtpPendingStreams.append(awaiting)
            mtpPendingTokens.append(consumed[0])
        }
        if consumed.count > 1 {
            for row in 0..<(consumed.count - 1) {
                let base = row * SD
                mtpPendingStreams.append(Array(streams[base..<(base + SD)]))
                mtpPendingTokens.append(consumed[row + 1])
            }
        }
        let lastBase = (consumed.count - 1) * SD
        mtpAwaitingStream = Array(streams[lastBase..<(lastBase + SD)])
        mtpSeed = nil
        gpuSeedRowInHidden = nil
    }

    /// Records the pre-final-HC streams left in `activeWorkspace.hidden` by the
    /// most recent `forward(tokens:)` / `decode(token:)` call.
    public func mtpRecordFromLastForward(consumed: [Int]) throws {
        guard !isShutDown, workspace != nil else { throw Qwen4GGMLPassError.shutDown }
        guard hasMTP else {
            throw Qwen4GGMLPassError.configuration("mtpRecordFromLastForward requires enableMTP == true")
        }
        guard !consumed.isEmpty, consumed.count <= activeWorkspace.tokenCapacity else {
            throw Qwen4Error.operatorInput("mtpRecordFromLastForward token count out of workspace bounds")
        }
        let streams = readFloatBuffer(activeWorkspace.hidden, count: consumed.count * config.streamWidth)
        try mtpRecord(streams: streams, consumed: consumed)
    }

    /// Records the leading `kept` verified pre-final-HC streams captured during
    /// the most recent ``verify(tokens:)`` call.
    ///
    /// When no earlier CPU-queued streams are pending (the steady-state speculative
    /// decode hot path), keeps all `kept` rows GPU-resident in
    /// `mtpWorkspace.verifyPreMixerStreams` with zero CPU copies.
    public func mtpRecordFromLastVerify(kept: Int, consumed: [Int]) throws {
        guard !isShutDown, let mtpWs = mtpWorkspace else { throw Qwen4GGMLPassError.shutDown }
        guard hasMTP else {
            throw Qwen4GGMLPassError.configuration("mtpRecordFromLastVerify requires enableMTP == true")
        }
        guard kept >= 1, kept == consumed.count, kept <= mtpWs.maxRows else {
            throw Qwen4Error.operatorInput("mtpRecordFromLastVerify kept=\(kept) invalid")
        }
        if pendingGPUVerify == nil && mtpPendingTokens.isEmpty && mtpAwaitingStream == nil
            && kept <= lastVerifyStreamRowCount
        {
            let paired = kept > 1 ? Array(consumed[1..<kept]) : []
            pendingGPUVerify = PendingGPUVerifyStreams(
                rowStart: 0,
                rowCount: kept,
                pairedTokens: paired,
                awaitingLastRow: true)
            mtpSeed = nil
            gpuSeedRowInHidden = nil
            return
        }
        let streams = readFloatBuffer(mtpWs.verifyPreMixerStreams, count: kept * config.streamWidth)
        try mtpRecord(streams: streams, consumed: consumed)
    }

    /// Supplies the committed token `next` following the last recorded trunk position.
    public func mtpResolve(next: Int) {
        if var gpu = pendingGPUVerify, gpu.awaitingLastRow {
            gpu.pairedTokens.append(next)
            gpu.awaitingLastRow = false
            pendingGPUVerify = gpu
            mtpSeed = nil
            gpuSeedRowInHidden = nil
            return
        }
        guard let awaiting = mtpAwaitingStream else { return }
        mtpPendingStreams.append(awaiting)
        mtpPendingTokens.append(next)
        mtpAwaitingStream = nil
        mtpSeed = nil
        gpuSeedRowInHidden = nil
    }

    /// Drops provisional draft entries appended to the MTP QSA cache by the
    /// previous ``mtpDraftChain(depth:)`` call.
    public func mtpTrim() {
        guard _mtpProvisionalCount > 0 else { return }
        _mtpPosition -= _mtpProvisionalCount
        _mtpProvisionalCount = 0
    }

    /// Flushes all pending verified `(stream, nextToken)` rows through `mtp00`
    /// in bounded chunks (`<= configuration.maxVerifyTokens`). When `seeding`
    /// is true, caches the last row's draft token, margin, and output stream as
    /// the seed for ``mtpDraftChain(depth:)``.
    public func mtpCatchUp(seeding: Bool) throws {
        try mtpCatchUpInternal(seeding: seeding, keepSeedOnGPU: false)
    }

    private func mtpCatchUpInternal(seeding: Bool, keepSeedOnGPU: Bool) throws {
        guard !isShutDown else { throw Qwen4GGMLPassError.shutDown }
        guard hasMTP else {
            throw Qwen4GGMLPassError.configuration("mtpCatchUp requires enableMTP == true with mtp00")
        }
        if let gpu = pendingGPUVerify {
            guard !gpu.pairedTokens.isEmpty else { return }
            guard _mtpProvisionalCount == 0 else {
                throw Qwen4GGMLPassError.configuration("mtpCatchUp requires mtpTrim() before catching up")
            }
            let count = gpu.pairedTokens.count
            let stepOut = try mtpStepFromGPUStreams(
                source: .verifyPreMixer(rowStart: gpu.rowStart),
                nextTokens: gpu.pairedTokens,
                drafts: seeding,
                returnLogits: false,
                readOutputStreams: seeding && !keepSeedOnGPU)
            if gpu.awaitingLastRow {
                pendingGPUVerify = PendingGPUVerifyStreams(
                    rowStart: gpu.rowStart + count,
                    rowCount: gpu.rowCount - count,
                    pairedTokens: [],
                    awaitingLastRow: true)
            } else {
                pendingGPUVerify = nil
            }
            if seeding, let draft = stepOut.draftTokenID, let margin = stepOut.draftMargin {
                if keepSeedOnGPU {
                    mtpSeed = (draft, margin, [])
                    gpuSeedRowInHidden = count - 1
                } else {
                    let SD = config.streamWidth
                    let lastBase = (count - 1) * SD
                    mtpSeed = (draft, margin, Array(stepOut.streams[lastBase..<(lastBase + SD)]))
                    gpuSeedRowInHidden = nil
                }
            }
            return
        }

        guard !mtpPendingTokens.isEmpty else { return }
        guard _mtpProvisionalCount == 0 else {
            throw Qwen4GGMLPassError.configuration("mtpCatchUp requires mtpTrim() before catching up")
        }

        let SD = config.streamWidth
        let maxChunk = configuration.maxVerifyTokens
        let total = mtpPendingTokens.count
        var offset = 0
        defer {
            if offset >= total {
                mtpPendingStreams.removeAll(keepingCapacity: true)
                mtpPendingTokens.removeAll(keepingCapacity: true)
            } else if offset > 0 {
                mtpPendingStreams.removeFirst(offset)
                mtpPendingTokens.removeFirst(offset)
            }
        }
        while offset < total {
            let take = Swift.min(maxChunk, total - offset)
            let isLastChunk = (offset + take == total)
            var flatStreams: [Float] = []
            flatStreams.reserveCapacity(take * SD)
            for i in offset..<(offset + take) {
                flatStreams.append(contentsOf: mtpPendingStreams[i])
            }
            let chunkTokens = Array(mtpPendingTokens[offset..<(offset + take)])
            let wantSeed = seeding && isLastChunk
            let stepOut = try mtpStepInternal(
                streams: flatStreams,
                nextTokens: chunkTokens,
                drafts: wantSeed,
                returnLogits: false,
                readOutputStreams: wantSeed && !keepSeedOnGPU)
            if wantSeed, let draft = stepOut.draftTokenID, let margin = stepOut.draftMargin {
                if keepSeedOnGPU {
                    mtpSeed = (draft, margin, [])
                    gpuSeedRowInHidden = take - 1
                } else {
                    let lastBase = (take - 1) * SD
                    mtpSeed = (draft, margin, Array(stepOut.streams[lastBase..<(lastBase + SD)]))
                    gpuSeedRowInHidden = nil
                }
            }
            offset += take
        }
    }

    /// Generates up to `depth` speculative draft tokens (capped by
    /// `configuration.maxVerifyTokens - 1`, `maximumPositionCount`, and the
    /// optional ``mtpGate`` margin gate). Entries beyond the first seed draft
    /// are marked provisional and dropped by ``mtpTrim()``.
    public func mtpDraftChain(depth: Int) throws -> MTPDraftChain {
        guard !isShutDown else { throw Qwen4GGMLPassError.shutDown }
        guard hasMTP else {
            throw Qwen4GGMLPassError.configuration("mtpDraftChain requires enableMTP == true with mtp00")
        }
        guard depth >= 1 else { return MTPDraftChain() }
        guard mtpAwaitingStream == nil && !(pendingGPUVerify?.awaitingLastRow ?? false) else {
            throw Qwen4Error.operatorInput("MTP head awaits the token after its last recorded position")
        }
        let effectiveDepth = Swift.min(depth, configuration.maxVerifyTokens - 1)
        guard effectiveDepth >= 1 else { return MTPDraftChain() }

        if mtpSeed == nil {
            try mtpCatchUpInternal(seeding: true, keepSeedOnGPU: true)
        }
        guard let seed = mtpSeed else { return MTPDraftChain() }
        defer {
            mtpSeed = nil
            gpuSeedRowInHidden = nil
        }
        var chain = MTPDraftChain(drafts: [seed.draft], margins: [seed.margin])
        var gpuRow = gpuSeedRowInHidden
        var currentCPUStream = seed.stream

        while chain.drafts.count < effectiveDepth && _mtpPosition < config.maximumPositionCount {
            if let gate = mtpGate,
                !gate.continues(after: chain.drafts.count, margin: chain.margins.last!)
            {
                break
            }
            let stepOut: MTPStepOutput
            if let row = gpuRow {
                stepOut = try mtpStepFromGPUStreams(
                    source: .previousMTPOutput(rowStart: row),
                    nextTokens: [chain.drafts.last!],
                    drafts: true,
                    returnLogits: false,
                    readOutputStreams: false)
            } else {
                stepOut = try mtpStepInternal(
                    streams: currentCPUStream,
                    nextTokens: [chain.drafts.last!],
                    drafts: true,
                    returnLogits: false,
                    readOutputStreams: false)
                currentCPUStream = []
            }
            gpuRow = 0
            _mtpProvisionalCount += 1
            chain.drafts.append(stepOut.draftTokenID!)
            chain.margins.append(stepOut.draftMargin!)
        }
        return chain
    }

    /// Executes one native Metal MTP pass (`qwen4_ggml_mtp_fuse_eh` -> `eh_proj`
    /// -> `blk.<L>` QSA + MoE -> optional `hc_head` + shared `output.weight`)
    /// over `n = 1...maxVerifyTokens` rows at MTP positions `_mtpPosition ..< +n`.
    public func mtpStep(
        streams: [Float],
        nextTokens: [Int],
        drafts: Bool,
        returnLogits: Bool = false
    ) throws -> MTPStepOutput {
        try mtpStepInternal(
            streams: streams,
            nextTokens: nextTokens,
            drafts: drafts,
            returnLogits: returnLogits,
            readOutputStreams: true)
    }

    private func mtpStepInternal(
        streams: [Float],
        nextTokens: [Int],
        drafts: Bool,
        returnLogits: Bool,
        readOutputStreams: Bool
    ) throws -> MTPStepOutput {
        guard !isShutDown, workspace != nil, rotaryInvFreqBuf != nil else {
            throw Qwen4GGMLPassError.shutDown
        }
        guard let mtpWs = mtpWorkspace else {
            throw Qwen4GGMLPassError.configuration("mtpStep requires enableMTP == true with mtp00")
        }
        let n = nextTokens.count
        let SD = config.streamWidth
        guard n >= 1, n <= mtpWs.maxRows else {
            throw Qwen4Error.operatorInput("mtpStep row count \(n) must be in 1...\(mtpWs.maxRows)")
        }
        guard streams.count == n * SD else {
            throw Qwen4Error.operatorInput(
                "mtpStep expected \(n * SD) stream values, got \(streams.count)")
        }
        streams.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
            guard let src = raw.baseAddress, raw.count > 0 else { return }
            memcpy(mtpWs.hInput.contents(), src, raw.count)
        }
        return try runMTPStep(
            streamBuffer: mtpWs.hInput,
            streamByteOffset: 0,
            nextTokens: nextTokens,
            drafts: drafts,
            returnLogits: returnLogits,
            readOutputStreams: readOutputStreams)
    }

    /// Zero-CPU-copy variant of ``mtpStep(streams:nextTokens:drafts:returnLogits:)``
    /// reading input streams directly from GPU-resident `verifyPreMixerStreams` or
    /// the preceding MTP step's `workspace.hidden` rows (literal `0` bit diffs).
    public func mtpStepFromGPUStreams(
        source: MTPGPUStreamSource,
        nextTokens: [Int],
        drafts: Bool,
        returnLogits: Bool = false,
        readOutputStreams: Bool = false
    ) throws -> MTPStepOutput {
        guard !isShutDown, workspace != nil, rotaryInvFreqBuf != nil else {
            throw Qwen4GGMLPassError.shutDown
        }
        guard let mtpWs = mtpWorkspace else {
            throw Qwen4GGMLPassError.configuration(
                "mtpStepFromGPUStreams requires enableMTP == true with mtp00")
        }
        let n = nextTokens.count
        let SD = config.streamWidth
        let f32 = MemoryLayout<Float>.stride
        guard n >= 1, n <= mtpWs.maxRows else {
            throw Qwen4Error.operatorInput(
                "mtpStepFromGPUStreams row count \(n) must be in 1...\(mtpWs.maxRows)")
        }
        let streamBuffer: MTLBuffer
        let rowStart: Int
        switch source {
        case .verifyPreMixer(let start):
            guard start >= 0, start + n <= lastVerifyStreamRowCount else {
                throw Qwen4Error.operatorInput(
                    "mtpStepFromGPUStreams verifyPreMixer range \(start)..<\(start + n) exceeds valid rows \(lastVerifyStreamRowCount)")
            }
            streamBuffer = mtpWs.verifyPreMixerStreams
            rowStart = start
        case .previousMTPOutput(let start):
            guard start >= 0, start + n <= lastMTPOutputRowCount else {
                throw Qwen4Error.operatorInput(
                    "mtpStepFromGPUStreams previousMTPOutput range \(start)..<\(start + n) exceeds valid rows \(lastMTPOutputRowCount)")
            }
            streamBuffer = activeWorkspace.hidden
            rowStart = start
        }
        return try runMTPStep(
            streamBuffer: streamBuffer,
            streamByteOffset: rowStart * SD * f32,
            nextTokens: nextTokens,
            drafts: drafts,
            returnLogits: returnLogits,
            readOutputStreams: readOutputStreams)
    }

    private func runMTPStep(
        streamBuffer: MTLBuffer,
        streamByteOffset: Int,
        nextTokens: [Int],
        drafts: Bool,
        returnLogits: Bool,
        readOutputStreams: Bool
    ) throws -> MTPStepOutput {
        guard !isShutDown, workspace != nil, rotaryInvFreqBuf != nil else {
            throw Qwen4GGMLPassError.shutDown
        }
        guard let mtp = mtpWeights, let mtpWs = mtpWorkspace, mtpQSAState != nil else {
            throw Qwen4GGMLPassError.configuration("mtpStep requires enableMTP == true with mtp00")
        }
        guard case .qsa(let qsaWeights) = mtp.layer.mixer else {
            throw Qwen4GGMLPassError.configuration("mtp00 layer is not a QSA layer")
        }
        let c = config
        let n = nextTokens.count
        let D = c.hiddenSize
        let S = c.hyperConnectionCount
        let SD = S * D
        let K = c.expertsPerToken
        let V = c.vocabularySize
        let f32 = MemoryLayout<Float>.stride
        guard n >= 1, n <= mtpWs.maxRows else {
            throw Qwen4Error.operatorInput("mtpStep row count \(n) must be in 1...\(mtpWs.maxRows)")
        }
        let startPos = _mtpPosition
        guard n <= c.maximumPositionCount - startPos else {
            throw Qwen4Error.operatorInput(
                "MTP sequence length \(startPos + n) exceeds maximumPositionCount \(c.maximumPositionCount)")
        }

        return try autoreleasepool { () throws -> MTPStepOutput in
            try ensureWorkspaceCapacity(tokens: n)
            let outLogitsBuf = try ensureLogitsBuffers(tokenCapacity: 1)
            try ensureMTPQSACapacity(requiredTokens: startPos + n)
            guard let activeMTPQSA = mtpQSAState else { throw Qwen4GGMLPassError.shutDown }

            try container.loadEmbeddingRows(nextTokens, into: activeWorkspace.embStaging)

            let eps = c.rmsNormEpsilon
            let normOffset: Float = behaviour.normConvention == .offsetOne ? 1.0 : 0.0
            let compress = c.indexerCompressRatio
            let groupBudget = c.indexerBudget / compress
            let firstSelectingPos = (groupBudget + 1) * compress - 1
            let denseCount = Swift.max(0, Swift.min(n, firstSelectingPos - startPos))
            let selectingCount = n - denseCount
            let firstNewGroup = startPos / compress
            let endGroups = (startPos + n) / compress
            let newGroupCount = Swift.max(0, endGroups - firstNewGroup)
            let maxCompleteGroups = endGroups

            func encodeMTPFusion(encoder: MTLComputeCommandEncoder) throws {
                // Stage 1: embedding gather (`eRaw`) || `hnorm` (`streamBuffer -> hNorm`) in parallel.
                // Note: `streamBuffer` may alias `activeWorkspace.hidden` (for `.previousMTPOutput`),
                // which is strictly safe because Stage 1 completes before Stage 4 writes `hidden`.
                let embType = container.embeddingType
                if embType == .bf16 || embType == .f32 {
                    var p: EmbedToHCParamsTuple = (
                        0, UInt32(n), UInt32(D), 1,
                        embType == .bf16 ? 1 : 0, 0, 0
                    )
                    encoder.setComputePipelineState(pipelines.embedToHC)
                    encoder.setBuffer(activeWorkspace.embStaging, offset: 0, index: 0)
                    encoder.setBuffer(mtpWs.eRaw, offset: 0, index: 1)
                    encoder.setBytes(&p, length: MemoryLayout<EmbedToHCParamsTuple>.stride, index: 2)
                    dispatch1D(encoder: encoder, count: n * D)
                } else {
                    try quantKernels.encodeGatherRows(
                        encoder: encoder,
                        type: embType,
                        table: activeWorkspace.embStaging,
                        rowIndices: mtpWs.seqIdx,
                        output: mtpWs.eRaw,
                        numRows: n,
                        cols: D,
                        outputType: .f32)
                }

                encodeRMSNorm(
                    encoder: encoder,
                    input: streamBuffer,
                    inputByteOffset: streamByteOffset,
                    weight: mtp.hnorm,
                    output: mtpWs.hNorm,
                    numRows: n,
                    numGroups: 1,
                    groupSize: SD,
                    sharedWeight: true,
                    eps: eps,
                    weightOffset: normOffset)

                barrier(encoder)

                encodeRMSNorm(
                    encoder: encoder,
                    input: mtpWs.eRaw,
                    weight: mtp.enorm,
                    output: mtpWs.eNorm,
                    numRows: n,
                    numGroups: 1,
                    groupSize: D,
                    sharedWeight: true,
                    eps: eps,
                    weightOffset: normOffset)

                barrier(encoder)

                var fuseP: MTPFuseParamsTuple = (UInt32(n), UInt32(D), UInt32(S), 0)
                encoder.setComputePipelineState(pipelines.mtpFuseEH)
                encoder.setBuffer(mtpWs.eNorm, offset: 0, index: 0)
                encoder.setBuffer(mtpWs.hNorm, offset: 0, index: 1)
                encoder.setBuffer(mtpWs.ehIn, offset: 0, index: 2)
                encoder.setBytes(&fuseP, length: MemoryLayout<MTPFuseParamsTuple>.stride, index: 3)
                dispatch1D(encoder: encoder, count: n * S * 2 * D)

                barrier(encoder)

                try encodeLinear(
                    encoder: encoder,
                    weight: mtp.ehProj,
                    input: mtpWs.ehIn,
                    output: activeWorkspace.hidden,
                    batchSize: n * S,
                    useExactMatvec: true)

                barrier(encoder)
            }

            func encodeMTPDraftHeadTail(
                encoder: MTLComputeCommandEncoder, includeResidentHead: Bool
            ) throws {
                guard drafts else { return }
                let lastRowByteOffset = (n - 1) * SD * f32
                try encodeHCMixer(
                    encoder: encoder,
                    weights: mtp.hcHead,
                    tokens: 1,
                    hasInject: false,
                    inputByteOffset: lastRowByteOffset,
                    useExactMatvec: true)
                if includeResidentHead, let head = residentHead {
                    try encodeHeadSlice(
                        encoder: encoder,
                        headWindow: head,
                        inputByteOffset: 0,
                        output: outLogitsBuf,
                        outputByteOffset: 0,
                        batchSize: 1,
                        useExactMatvec: true)
                    barrier(encoder)
                    encodeArgmaxTop2(
                        encoder: encoder,
                        logits: outLogitsBuf,
                        logitsByteOffset: 0,
                        rows: 1,
                        vocabSize: V)
                }
            }

            let isResidentHead = (configuration.headMode == .resident)
            let fullSlab = expertPool.fullResidencySlab(layer: mtp.expertLayerIndex)
            let sparseScratch: QSASparseScratch? = selectingCount > 0
                ? try makeQSASparseScratch(
                    selectingCount: selectingCount, maxCompleteGroups: maxCompleteGroups)
                : nil

            func encodeMTPQSA(
                encoder: MTLComputeCommandEncoder,
                includeRouter: Bool,
                includeSharedExpert: Bool,
                applySharedGateScale: Bool = false,
                routeTopKTarget: (slots: MTLBuffer?, weights: MTLBuffer?, rowCount: Int)?
            ) throws {
                if selectingCount == 0 {
                    try encodeQSADenseFrontAndMoEPrep(
                        encoder: encoder, layer: mtp.layer, qsaWeights: qsaWeights,
                        qsaState: activeMTPQSA, tokens: n, startPos: startPos,
                        firstNewGroup: firstNewGroup, newGroupCount: newGroupCount,
                        useExactMatvec: true,
                        includeRouter: includeRouter,
                        includeSharedExpert: includeSharedExpert,
                        applySharedGateScale: applySharedGateScale,
                        routeTopKTarget: routeTopKTarget)
                } else if let scratch = sparseScratch {
                    try encodeQSASparsePhase1(
                        encoder: encoder, layer: mtp.layer, qsaWeights: qsaWeights,
                        qsaState: activeMTPQSA, scoresBuf: scratch.scoresBuf, tokens: n,
                        startPos: startPos, denseCount: denseCount,
                        selectingCount: selectingCount, firstNewGroup: firstNewGroup,
                        newGroupCount: newGroupCount, maxCompleteGroups: maxCompleteGroups,
                        useExactMatvec: true)
                    encodeQSASparseSelectTopK(
                        encoder: encoder,
                        scratch: scratch,
                        selectingCount: selectingCount,
                        startPos: startPos,
                        denseCount: denseCount,
                        maxCompleteGroups: maxCompleteGroups)
                    try encodeQSASparsePhase2(
                        encoder: encoder, layer: mtp.layer, qsaWeights: qsaWeights,
                        qsaState: activeMTPQSA, attendedBuf: scratch.attendedBuf,
                        offsetsBuf: scratch.offsetsBuf, countsBuf: scratch.countsBuf,
                        tokens: n, startPos: startPos, denseCount: denseCount,
                        selectingCount: selectingCount, useExactMatvec: true,
                        includeRouter: includeRouter,
                        includeSharedExpert: includeSharedExpert,
                        applySharedGateScale: applySharedGateScale,
                        routeTopKTarget: routeTopKTarget)
                }
            }

            if let slab = fullSlab {
                // 1-CB full-residency MTP step (fusion + dense/sparse QSA + parallel MoE + optional head + GPU argmax).
                try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                    try encodeMTPFusion(encoder: encoder)
                    try encodeMTPQSA(
                        encoder: encoder,
                        includeRouter: false,
                        includeSharedExpert: false,
                        routeTopKTarget: nil)
                    try encodeFullResidencyVerifyMoE(
                        encoder: encoder, moe: mtp.layer.moe, slabBuffer: slab.buffer,
                        layout: slab.layout, tokens: n, mtpWs: mtpWs)
                    try encodeMTPDraftHeadTail(
                        encoder: encoder, includeResidentHead: isResidentHead)
                }
                expertPool.recordFullResidencyHits(count: n * K)
            } else {
                // Streaming SLRU path for `mtp00` (`expertPool` layer `L`).
                let mtpRouteTarget: (slots: MTLBuffer?, weights: MTLBuffer?, rowCount: Int) = (
                    slots: mtpWs.verifyRoutedSlots,
                    weights: mtpWs.verifyRoutedWeights,
                    rowCount: n
                )
                try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                    try encodeMTPFusion(encoder: encoder)
                    try encodeMTPQSA(
                        encoder: encoder,
                        includeRouter: true,
                        includeSharedExpert: true,
                        applySharedGateScale: false,
                        routeTopKTarget: mtpRouteTarget)
                }

                let flatIDs = readUInt32Buffer(mtpWs.verifyRoutedSlots, count: n * K).map { Int($0) }
                let union = Array(Set(flatIDs)).sorted()
                if union.count <= expertPool.width {
                    let lease = try expertPool.acquire(layer: mtp.expertLayerIndex, experts: union)
                    defer { lease.complete() }
                    let mapped: [UInt32] = flatIDs.map { (expert: Int) -> UInt32 in
                        UInt32(lease.slotOfExpert[expert]!)
                    }
                    writeUInt32Buffer(mtpWs.verifyRoutedSlots, values: mapped)
                    try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                        lease.completeOnCommandBuffer(cmd)
                    }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                        try encodeFlattenedVerifyRoutedExperts(
                            encoder: encoder, slabBuffer: lease.buffer, layout: lease.layout,
                            tokens: n, mtpWs: mtpWs)
                        try encodeMTPDraftHeadTail(
                            encoder: encoder, includeResidentHead: isResidentHead)
                    }
                } else {
                    for t in 0..<n {
                        let rowIDs = Array(flatIDs[(t * K)..<((t + 1) * K)])
                        let lease = try expertPool.acquire(layer: mtp.expertLayerIndex, experts: rowIDs)
                        defer { lease.complete() }
                        writeUInt32Buffer(
                            activeWorkspace.routedSlots,
                            values: lease.slotIndices.map { (slot: Int) -> UInt32 in UInt32(slot) })
                        try runPass(onCommit: { (cmd: MTLCommandBuffer) -> Void in
                            lease.completeOnCommandBuffer(cmd)
                        }) { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodeBatchedRoutedExperts(
                                encoder: encoder, slabBuffer: lease.buffer, layout: lease.layout,
                                inputByteOffset: t * D * f32, dstElemOffset: t * D,
                                slotsBuf: activeWorkspace.routedSlots,
                                slotsByteOffset: 0,
                                weightsBuf: mtpWs.verifyRoutedWeights,
                                weightsByteOffset: t * K * f32,
                                fuseCombineHC: true,
                                rowOffset: t)
                        }
                    }
                    if drafts {
                        try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                            try encodeMTPDraftHeadTail(
                                encoder: encoder, includeResidentHead: isResidentHead)
                        }
                    }
                }
            }

            if drafts, case .streamed(let windowRows) = configuration.headMode {
                _ = try runStreamedHead(
                    windowRows: windowRows,
                    headTokenCount: 1,
                    headInputByteOffset: 0,
                    outLogitsBuf: outLogitsBuf,
                    useExactMatvec: true,
                    includeLogits: false)
            }

            _mtpPosition += n
            lastMTPOutputRowCount = n
            let outStreams = readOutputStreams ? readFloatBuffer(activeWorkspace.hidden, count: n * SD) : []
            if drafts {
                let (draftID, draftMargin) = readArgmaxTop1AndMargin(row: 0, count: V)
                let outLogits: [Float]? = returnLogits ? readFloatBuffer(outLogitsBuf, count: V) : nil
                return MTPStepOutput(
                    streams: outStreams,
                    draftTokenID: draftID,
                    draftMargin: draftMargin,
                    logits: outLogits)
            } else {
                return MTPStepOutput(
                    streams: outStreams, draftTokenID: nil, draftMargin: nil, logits: nil)
            }
        }
    }

    // MARK: - PLE Execution

    private func runPLE(tokens: [Int], weights: PLEWeights) throws {
        try autoreleasepool { () throws -> Void in
            let ple = try preloadPLE(tokens: tokens)
            try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                try encodePLE(
                    encoder: encoder,
                    weights: weights,
                    preloaded: ple,
                    tokens: tokens.count)
            }
            pleConvIsA.toggle()
            pleNGramContext = ple.nextContext
        }
    }

    private func encodePLE(
        encoder: MTLComputeCommandEncoder,
        weights: PLEWeights,
        preloaded: PreloadedPLE,
        tokens T: Int,
        useExactMatvec: Bool = false,
        saveConvInTo: MTLBuffer? = nil
    ) throws {
        let c = config
        let D = c.hiddenSize
        let S = c.hyperConnectionCount
        let SD = S * D
        let eps = c.rmsNormEpsilon
        let normOffset: Float = behaviour.normConvention == .offsetOne ? 1.0 : 0.0

        guard let pleConvA, let pleConvB else { throw Qwen4GGMLPassError.shutDown }
        let convInBuf = pleConvIsA ? pleConvA : pleConvB
        let convOutBuf = pleConvIsA ? pleConvB : pleConvA

        let layout = container.engramLayout
        if preloaded.isPaged {
            try quantKernels.encodeGatherRows(
                encoder: encoder,
                type: layout.ggmlType,
                table: activeWorkspace.engramPagesStaging,
                rowIndices: activeWorkspace.engramIndicesStaging,
                output: activeWorkspace.pleEmbed,
                numRows: preloaded.flatRowCount,
                cols: layout.rowValues,
                outputType: .f32,
                pageBytes: layout.pageBytes,
                rowsPerPage: layout.rowsPerPage)
        } else {
            var p: EmbedToHCParamsTuple = (
                0, UInt32(preloaded.flatRowCount), UInt32(layout.rowValues), 1,
                layout.ggmlType == .bf16 ? 1 : 0, 0, 0
            )
            encoder.setComputePipelineState(pipelines.embedToHC)
            encoder.setBuffer(activeWorkspace.engramPagesStaging, offset: 0, index: 0)
            encoder.setBuffer(activeWorkspace.pleEmbed, offset: 0, index: 1)
            encoder.setBytes(&p, length: MemoryLayout<EmbedToHCParamsTuple>.stride, index: 2)
            dispatch1D(encoder: encoder, count: preloaded.flatRowCount * layout.rowValues)
        }

        barrier(encoder)

        if pleScale != 1.0 {
            let count = T * c.pleEmbedDimension
            var sp: PLEParamsTuple = (0, UInt32(T), UInt32(D), UInt32(S), 0, 0, 0, pleScale, UInt32(count))
            encoder.setComputePipelineState(pipelines.scaleInPlace)
            encoder.setBuffer(activeWorkspace.pleEmbed, offset: 0, index: 0)
            encoder.setBytes(&sp, length: MemoryLayout<PLEParamsTuple>.stride, index: 1)
            dispatch1D(encoder: encoder, count: count)
            barrier(encoder)
        }

        // Stage 3: pleKey || pleValue || normQuery(hidden) in parallel.
        try encodeLinear(
            encoder: encoder, weight: weights.key,
            input: activeWorkspace.pleEmbed, output: activeWorkspace.pleRawKey,
            batchSize: T, useExactMatvec: useExactMatvec)
        try encodeLinear(
            encoder: encoder, weight: weights.value,
            input: activeWorkspace.pleEmbed, output: activeWorkspace.pleValue,
            batchSize: T, useExactMatvec: useExactMatvec)
        encodeRMSNorm(
            encoder: encoder, input: activeWorkspace.hidden, weight: weights.normQuery,
            output: activeWorkspace.pleQuery, numRows: T * S, numGroups: S, groupSize: D,
            sharedWeight: false, eps: eps, weightOffset: normOffset)

        barrier(encoder)

        encodeRMSNorm(
            encoder: encoder, input: activeWorkspace.pleRawKey, weight: weights.normKey,
            output: activeWorkspace.pleKey, numRows: T * S, numGroups: S, groupSize: D,
            sharedWeight: false, eps: eps, weightOffset: normOffset)

        barrier(encoder)

        var gvParams: PLEParamsTuple = (
            0, UInt32(T), UInt32(D), UInt32(S), 0, 0, 0, 1.0, 0
        )
        encoder.setComputePipelineState(pipelines.pleGateValue)
        encoder.setBuffer(activeWorkspace.pleKey, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.pleQuery, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.pleValue, offset: 0, index: 2)
        encoder.setBuffer(activeWorkspace.pleGV, offset: 0, index: 3)
        encoder.setBytes(&gvParams, length: MemoryLayout<PLEParamsTuple>.stride, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: T * S, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        barrier(encoder)

        encodeRMSNorm(
            encoder: encoder, input: activeWorkspace.pleGV, weight: weights.normConv,
            output: activeWorkspace.pleConvIn, numRows: T * S, numGroups: S, groupSize: D,
            sharedWeight: false, eps: eps, weightOffset: normOffset)

        barrier(encoder)

        // Stage 7: rollback copy (reads pleConvIn) || pleDilatedConvAdd (reads pleConvIn/pleGV, writes hidden/convOut).
        if let saveConvInTo {
            encodeCopyStrided(
                encoder: encoder,
                src: activeWorkspace.pleConvIn, dst: saveConvInTo,
                rows: T, cols: SD, srcStride: SD, dstStride: SD)
        }

        var convParams: PLEParamsTuple = (
            UInt64(weights.conv1d.byteOffset),
            UInt32(T), UInt32(D), UInt32(S),
            UInt32(c.pleConvolutionKernel), UInt32(c.ngramSize),
            weights.conv1d.ggmlType == .bf16 ? 1 : 0,
            1.0, 0
        )
        encoder.setComputePipelineState(pipelines.pleDilatedConvAdd)
        encoder.setBuffer(activeWorkspace.hidden, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.pleGV, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.pleConvIn, offset: 0, index: 2)
        encoder.setBuffer(convInBuf, offset: 0, index: 3)
        encoder.setBuffer(convOutBuf, offset: 0, index: 4)
        encoder.setBuffer(weights.conv1d.buffer, offset: 0, index: 5)
        encoder.setBytes(&convParams, length: MemoryLayout<PLEParamsTuple>.stride, index: 6)
        dispatch1D(encoder: encoder, count: SD)

        barrier(encoder)
    }

    // MARK: - QSA Layer Execution (Dense + Sparse Selecting)

    private func runQSALayerFrontAndMoEPrep(
        layer: LayerWeights,
        qsaWeights: QSAWeights,
        qsaState: QSALayerState,
        tokens T: Int,
        startPos: Int,
        encodeSingleTokenRouteTopK: Bool = false,
        captureTrace: Bool = false
    ) throws -> [[Int]?] {
        let c = config
        let compress = c.indexerCompressRatio
        let groupBudget = c.indexerBudget / compress
        let firstSelectingPos = (groupBudget + 1) * compress - 1

        // Determine dense prefix [0 ..< denseCount] and sparse selecting suffix [denseCount ..< T].
        let denseCount = Swift.max(0, Swift.min(T, firstSelectingPos - startPos))
        let selectingCount = T - denseCount
        let firstNewGroup = startPos / compress
        let endGroups = (startPos + T) / compress
        let newGroupCount = Swift.max(0, endGroups - firstNewGroup)

        let routeTarget: (slots: MTLBuffer?, weights: MTLBuffer?, rowCount: Int)? =
            encodeSingleTokenRouteTopK ? (slots: nil, weights: nil, rowCount: 1) : nil

        // Pure dense fast path: fuse the entire layer front + MoE prep into ONE command buffer!
        if selectingCount == 0 {
            try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                try encodeQSADenseFrontAndMoEPrep(
                    encoder: encoder, layer: layer, qsaWeights: qsaWeights, qsaState: qsaState,
                    tokens: T, startPos: startPos,
                    firstNewGroup: firstNewGroup, newGroupCount: newGroupCount,
                    routeTopKTarget: routeTarget)
            }
            return Array(repeating: nil, count: T)
        }

        let maxCompleteGroups = (startPos + T) / compress

        // Non-traced sparse path: stay in 1 CB using native GPU sparse-indexer top-K selection.
        if !captureTrace {
            let scratch = try makeQSASparseScratch(
                selectingCount: selectingCount, maxCompleteGroups: maxCompleteGroups)
            try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
                try encodeQSASparsePhase1(
                    encoder: encoder, layer: layer, qsaWeights: qsaWeights, qsaState: qsaState,
                    scoresBuf: scratch.scoresBuf, tokens: T, startPos: startPos,
                    denseCount: denseCount, selectingCount: selectingCount,
                    firstNewGroup: firstNewGroup, newGroupCount: newGroupCount,
                    maxCompleteGroups: maxCompleteGroups)
                encodeQSASparseSelectTopK(
                    encoder: encoder,
                    scratch: scratch,
                    selectingCount: selectingCount,
                    startPos: startPos,
                    denseCount: denseCount,
                    maxCompleteGroups: maxCompleteGroups)
                try encodeQSASparsePhase2(
                    encoder: encoder, layer: layer, qsaWeights: qsaWeights, qsaState: qsaState,
                    attendedBuf: scratch.attendedBuf,
                    offsetsBuf: scratch.offsetsBuf,
                    countsBuf: scratch.countsBuf,
                    tokens: T, startPos: startPos, denseCount: denseCount,
                    selectingCount: selectingCount,
                    routeTopKTarget: routeTarget)
            }
            return Array(repeating: nil, count: T)
        }

        // Traced sparse path: CPU selection captures `Trace.qsaSelectedGroups` and provides
        // an independent bit-exact cross-check against the GPU selection path.
        let scoresBuf = try Self.makeBuffer(
            device: device,
            byteCount: Swift.max(16, selectingCount * maxCompleteGroups * MemoryLayout<Float>.stride),
            label: "minirun.qwen4ggml.qsa_idx_scores")

        try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
            try encodeQSASparsePhase1(
                encoder: encoder, layer: layer, qsaWeights: qsaWeights, qsaState: qsaState,
                scoresBuf: scoresBuf, tokens: T, startPos: startPos,
                denseCount: denseCount, selectingCount: selectingCount,
                firstNewGroup: firstNewGroup, newGroupCount: newGroupCount,
                maxCompleteGroups: maxCompleteGroups)
        }

        let (selectedPerToken, attendedBuf, offsetsBuf, countsBuf) = try buildQSASparseSelectionBuffers(
            scoresBuf: scoresBuf, selectingCount: selectingCount, denseCount: denseCount,
            startPos: startPos, maxCompleteGroups: maxCompleteGroups)

        try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
            try encodeQSASparsePhase2(
                encoder: encoder, layer: layer, qsaWeights: qsaWeights, qsaState: qsaState,
                attendedBuf: attendedBuf, offsetsBuf: offsetsBuf, countsBuf: countsBuf,
                tokens: T, startPos: startPos, denseCount: denseCount, selectingCount: selectingCount,
                routeTopKTarget: routeTarget)
        }

        return selectedPerToken
    }

    private func encodeQSASparseSelectTopK(
        encoder: MTLComputeCommandEncoder,
        scratch: QSASparseScratch,
        selectingCount: Int,
        startPos: Int,
        denseCount: Int,
        maxCompleteGroups: Int
    ) {
        let c = config
        let compress = c.indexerCompressRatio
        let groupBudget = c.indexerBudget / compress
        let tieRuleCode: UInt32 = (behaviour.tieRule == .lowerGroupIndex) ? 0 : 1
        var p: QSASparseSelectParamsTuple = (
            UInt32(selectingCount),
            UInt32(startPos + denseCount),
            UInt32(compress),
            UInt32(groupBudget),
            UInt32(maxCompleteGroups),
            UInt32(scratch.maxAttendedPerRow),
            tieRuleCode,
            0
        )
        encoder.setComputePipelineState(pipelines.qsaSparseSelectTopK)
        encoder.setBuffer(scratch.scoresBuf, offset: 0, index: 0)
        encoder.setBuffer(scratch.attendedBuf, offset: 0, index: 1)
        encoder.setBuffer(scratch.offsetsBuf, offset: 0, index: 2)
        encoder.setBuffer(scratch.countsBuf, offset: 0, index: 3)
        encoder.setBytes(&p, length: MemoryLayout<QSASparseSelectParamsTuple>.stride, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: selectingCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        barrier(encoder)
    }

    /// SIMD groups that share the cached positions of one head and row.
    static let qsaAttentionSIMDGroups = 16

    /// Dispatches a `qwen4_ggml_qsa_sdpa_*_gated` kernel, one threadgroup a head and row.
    static func dispatchQSAAttention(
        _ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState,
        heads: Int, rows: Int, headDim: Int, simdGroups: Int = qsaAttentionSIMDGroups
    ) {
        let groups = Swift.max(1, Swift.min(simdGroups, pipeline.maxTotalThreadsPerThreadgroup / 32))
        let f32 = MemoryLayout<Float>.stride
        encoder.setThreadgroupMemoryLength((groups * headDim * f32 + 15) & ~15, index: 0)
        encoder.setThreadgroupMemoryLength((groups * 2 * f32 + 15) & ~15, index: 1)
        encoder.dispatchThreadgroups(
            MTLSize(width: heads, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * groups, height: 1, depth: 1))
    }

    private func encodeQSADenseFrontAndMoEPrep(
        encoder: MTLComputeCommandEncoder,
        layer: LayerWeights,
        qsaWeights: QSAWeights,
        qsaState: QSALayerState,
        tokens T: Int,
        startPos: Int,
        firstNewGroup: Int,
        newGroupCount: Int,
        useExactMatvec: Bool = false,
        includeRouter: Bool = true,
        includeSharedExpert: Bool = true,
        applySharedGateScale: Bool = true,
        routeTopKTarget: (slots: MTLBuffer?, weights: MTLBuffer?, rowCount: Int)? = nil
    ) throws {
        let c = config
        let Hq = c.attentionHeadCount
        let Hkv = c.keyValueHeadCount
        let headDim = c.attentionHeadDimension
        let rotaryDim = c.rotaryDimension
        let compress = c.indexerCompressRatio
        let eps = c.rmsNormEpsilon
        let normOffset: Float = behaviour.normConvention == .offsetOne ? 1.0 : 0.0
        let softmaxScale = Float(1.0 / Double(headDim).squareRoot())

        try encodeHCMixer(
            encoder: encoder, weights: layer.hcAttn, tokens: T, hasInject: true,
            useExactMatvec: useExactMatvec)
        try encodeQSAProjectionsAndKVUpdate(
            encoder: encoder, weights: qsaWeights, state: qsaState,
            tokens: T, startPos: startPos,
            firstNewGroup: firstNewGroup, newGroupCount: newGroupCount,
            eps: eps, normOffset: normOffset, useExactMatvec: useExactMatvec)

        var sdpaP: QSAParamsTuple = (
            0, UInt32(T), UInt32(startPos), UInt32(Hq), UInt32(Hkv), UInt32(headDim),
            UInt32(rotaryDim), UInt32(compress), 0, 0, eps, normOffset, softmaxScale
        )
        encoder.setComputePipelineState(pipelines.qsaSDPADenseGated)
        encoder.setBuffer(activeWorkspace.qsaQ, offset: 0, index: 0)
        encoder.setBuffer(qsaState.kCache, offset: 0, index: 1)
        encoder.setBuffer(qsaState.vCache, offset: 0, index: 2)
        encoder.setBuffer(activeWorkspace.qsaGate, offset: 0, index: 3)
        encoder.setBuffer(activeWorkspace.qsaAttnOut, offset: 0, index: 4)
        encoder.setBytes(&sdpaP, length: MemoryLayout<QSAParamsTuple>.stride, index: 5)
        Self.dispatchQSAAttention(encoder, pipelines.qsaSDPADenseGated, heads: Hq, rows: T, headDim: headDim)

        barrier(encoder)

        try encodeLinear(
            encoder: encoder, weight: qsaWeights.output,
            input: activeWorkspace.qsaAttnOut, output: activeWorkspace.branchOut,
            batchSize: T, useExactMatvec: useExactMatvec)
        barrier(encoder)
        encodeHCCombine(encoder: encoder, tokens: T)
        try encodeHCMixer(
            encoder: encoder, weights: layer.hcFfn, tokens: T, hasInject: true,
            useExactMatvec: useExactMatvec)
        if includeRouter {
            try encodeRouterAndSharedExpert(
                encoder: encoder,
                moe: layer.moe,
                tokens: T,
                useExactMatvec: useExactMatvec,
                includeSharedExpert: includeSharedExpert,
                applySharedGateScale: applySharedGateScale,
                routeTopKTarget: routeTopKTarget)
        } else if includeSharedExpert {
            try encodeSharedExpert(
                encoder: encoder, moe: layer.moe, tokens: T,
                useExactMatvec: useExactMatvec,
                applySharedGateScale: applySharedGateScale)
        }
    }

    private func encodeQSASparsePhase1(
        encoder: MTLComputeCommandEncoder,
        layer: LayerWeights,
        qsaWeights: QSAWeights,
        qsaState: QSALayerState,
        scoresBuf: MTLBuffer,
        tokens T: Int,
        startPos: Int,
        denseCount: Int,
        selectingCount: Int,
        firstNewGroup: Int,
        newGroupCount: Int,
        maxCompleteGroups: Int,
        useExactMatvec: Bool = false
    ) throws {
        let c = config
        let Hq = c.attentionHeadCount
        let Hkv = c.keyValueHeadCount
        let headDim = c.attentionHeadDimension
        let rotaryDim = c.rotaryDimension
        let idxHeads = c.indexerHeadCount
        let idxDim = c.indexerHeadDimension
        let compress = c.indexerCompressRatio
        let eps = c.rmsNormEpsilon
        let normOffset: Float = behaviour.normConvention == .offsetOne ? 1.0 : 0.0
        let softmaxScale = Float(1.0 / Double(headDim).squareRoot())
        let idxScale = Float(1.0 / Double(idxDim).squareRoot())

        try encodeHCMixer(
            encoder: encoder, weights: layer.hcAttn, tokens: T, hasInject: true,
            useExactMatvec: useExactMatvec)
        // Run Q/K/V/idxKProj/idxQProj in parallel -> barrier -> splitNormRoPEQ/normRoPEKVCache/poolIndexKeys/indexQNormRoPE in parallel -> barrier.
        try encodeQSAProjectionsAndKVUpdate(
            encoder: encoder, weights: qsaWeights, state: qsaState,
            tokens: T, startPos: startPos,
            firstNewGroup: firstNewGroup, newGroupCount: newGroupCount,
            eps: eps, normOffset: normOffset, useExactMatvec: useExactMatvec,
            sparseSelecting: (denseCount: denseCount, selectingCount: selectingCount))

        // Dense prefix SDPA (if any) || indexer group scoring in parallel.
        if denseCount > 0 {
            var denseP: QSAParamsTuple = (
                0, UInt32(denseCount), UInt32(startPos), UInt32(Hq), UInt32(Hkv),
                UInt32(headDim), UInt32(rotaryDim), UInt32(compress), 0, 0,
                eps, normOffset, softmaxScale
            )
            encoder.setComputePipelineState(pipelines.qsaSDPADenseGated)
            encoder.setBuffer(activeWorkspace.qsaQ, offset: 0, index: 0)
            encoder.setBuffer(qsaState.kCache, offset: 0, index: 1)
            encoder.setBuffer(qsaState.vCache, offset: 0, index: 2)
            encoder.setBuffer(activeWorkspace.qsaGate, offset: 0, index: 3)
            encoder.setBuffer(activeWorkspace.qsaAttnOut, offset: 0, index: 4)
            encoder.setBytes(&denseP, length: MemoryLayout<QSAParamsTuple>.stride, index: 5)
            Self.dispatchQSAAttention(encoder, pipelines.qsaSDPADenseGated, heads: Hq, rows: denseCount, headDim: headDim)
        }

        var scoreP: QSAParamsTuple = (
            0, UInt32(selectingCount), UInt32(startPos + denseCount),
            UInt32(idxHeads), 1, UInt32(idxDim), UInt32(rotaryDim),
            UInt32(compress), UInt32(maxCompleteGroups), 0,
            eps, normOffset, idxScale
        )
        encoder.setComputePipelineState(pipelines.qsaIndexScore)
        encoder.setBuffer(activeWorkspace.qsaIdxQ, offset: 0, index: 0)
        encoder.setBuffer(qsaState.pooledIndexK, offset: 0, index: 1)
        encoder.setBuffer(scoresBuf, offset: 0, index: 2)
        encoder.setBytes(&scoreP, length: MemoryLayout<QSAParamsTuple>.stride, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: (maxCompleteGroups + 3) / 4, height: selectingCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))

        barrier(encoder)
    }

    private func buildQSASparseSelectionBuffers(
        scoresBuf: MTLBuffer,
        selectingCount: Int,
        denseCount: Int,
        startPos: Int,
        maxCompleteGroups: Int
    ) throws -> (selectedPerToken: [[Int]?], attendedBuf: MTLBuffer, offsetsBuf: MTLBuffer, countsBuf: MTLBuffer) {
        let c = config
        let compress = c.indexerCompressRatio
        let groupBudget = c.indexerBudget / compress
        let scoreFloats = readFloatBuffer(scoresBuf, count: selectingCount * maxCompleteGroups)
        var selectedPerToken: [[Int]?] = Array(repeating: nil, count: denseCount)
        selectedPerToken.reserveCapacity(denseCount + selectingCount)

        var flatAttended: [UInt32] = []
        var offsets: [UInt32] = []
        var counts: [UInt32] = []
        offsets.reserveCapacity(selectingCount)
        counts.reserveCapacity(selectingCount)

        for local in 0..<selectingCount {
            let pos = startPos + denseCount + local
            let visibleGroups = (pos + 1) / compress
            let rowStart = local * maxCompleteGroups
            let rowScores = Array(scoreFloats[rowStart..<(rowStart + visibleGroups)])
            let selected = Qwen4SparseAttentionSelection.select(
                scores: rowScores, budget: groupBudget, rule: behaviour.tieRule)
            selectedPerToken.append(selected)
            let attended = Qwen4SparseAttentionSelection.attendedPositions(
                position: pos, selectedGroups: selected, compressRatio: compress)
            offsets.append(UInt32(flatAttended.count))
            counts.append(UInt32(attended.count))
            for kvPos in attended {
                flatAttended.append(UInt32(kvPos))
            }
        }

        let attendedBuf = try Self.makeUInt32Buffer(
            device: device, values: flatAttended, label: "minirun.qwen4ggml.qsa_attended")
        let offsetsBuf = try Self.makeUInt32Buffer(
            device: device, values: offsets, label: "minirun.qwen4ggml.qsa_offsets")
        let countsBuf = try Self.makeUInt32Buffer(
            device: device, values: counts, label: "minirun.qwen4ggml.qsa_counts")
        return (selectedPerToken, attendedBuf, offsetsBuf, countsBuf)
    }

    private func encodeQSASparsePhase2(
        encoder: MTLComputeCommandEncoder,
        layer: LayerWeights,
        qsaWeights: QSAWeights,
        qsaState: QSALayerState,
        attendedBuf: MTLBuffer,
        offsetsBuf: MTLBuffer,
        countsBuf: MTLBuffer,
        tokens T: Int,
        startPos: Int,
        denseCount: Int,
        selectingCount: Int,
        useExactMatvec: Bool = false,
        includeRouter: Bool = true,
        includeSharedExpert: Bool = true,
        applySharedGateScale: Bool = true,
        routeTopKTarget: (slots: MTLBuffer?, weights: MTLBuffer?, rowCount: Int)? = nil
    ) throws {
        let c = config
        let Hq = c.attentionHeadCount
        let Hkv = c.keyValueHeadCount
        let headDim = c.attentionHeadDimension
        let rotaryDim = c.rotaryDimension
        let compress = c.indexerCompressRatio
        let eps = c.rmsNormEpsilon
        let normOffset: Float = behaviour.normConvention == .offsetOne ? 1.0 : 0.0
        let softmaxScale = Float(1.0 / Double(headDim).squareRoot())

        var sparseP: QSAParamsTuple = (
            0, UInt32(selectingCount), UInt32(startPos + denseCount),
            UInt32(Hq), UInt32(Hkv), UInt32(headDim), UInt32(rotaryDim),
            UInt32(compress), UInt32(denseCount), 0,
            eps, normOffset, softmaxScale
        )
        encoder.setComputePipelineState(pipelines.qsaSDPASparseGated)
        encoder.setBuffer(activeWorkspace.qsaQ, offset: 0, index: 0)
        encoder.setBuffer(qsaState.kCache, offset: 0, index: 1)
        encoder.setBuffer(qsaState.vCache, offset: 0, index: 2)
        encoder.setBuffer(activeWorkspace.qsaGate, offset: 0, index: 3)
        encoder.setBuffer(attendedBuf, offset: 0, index: 4)
        encoder.setBuffer(offsetsBuf, offset: 0, index: 5)
        encoder.setBuffer(countsBuf, offset: 0, index: 6)
        encoder.setBuffer(activeWorkspace.qsaAttnOut, offset: 0, index: 7)
        encoder.setBytes(&sparseP, length: MemoryLayout<QSAParamsTuple>.stride, index: 8)
        Self.dispatchQSAAttention(encoder, pipelines.qsaSDPASparseGated, heads: Hq, rows: selectingCount, headDim: headDim)

        barrier(encoder)

        try encodeLinear(
            encoder: encoder, weight: qsaWeights.output,
            input: activeWorkspace.qsaAttnOut, output: activeWorkspace.branchOut,
            batchSize: T, useExactMatvec: useExactMatvec)
        barrier(encoder)
        encodeHCCombine(encoder: encoder, tokens: T)
        try encodeHCMixer(
            encoder: encoder, weights: layer.hcFfn, tokens: T, hasInject: true,
            useExactMatvec: useExactMatvec)
        if includeRouter {
            try encodeRouterAndSharedExpert(
                encoder: encoder,
                moe: layer.moe,
                tokens: T,
                useExactMatvec: useExactMatvec,
                includeSharedExpert: includeSharedExpert,
                applySharedGateScale: applySharedGateScale,
                routeTopKTarget: routeTopKTarget)
        } else if includeSharedExpert {
            try encodeSharedExpert(
                encoder: encoder, moe: layer.moe, tokens: T,
                useExactMatvec: useExactMatvec,
                applySharedGateScale: applySharedGateScale)
        }
    }

    private func encodeQSAProjectionsAndKVUpdate(
        encoder: MTLComputeCommandEncoder,
        weights: QSAWeights,
        state: QSALayerState,
        tokens T: Int,
        startPos: Int,
        firstNewGroup: Int,
        newGroupCount: Int,
        eps: Float,
        normOffset: Float,
        useExactMatvec: Bool = false,
        sparseSelecting: (denseCount: Int, selectingCount: Int)? = nil
    ) throws {
        let c = config
        let Hq = c.attentionHeadCount
        let Hkv = c.keyValueHeadCount
        let headDim = c.attentionHeadDimension
        let rotaryDim = c.rotaryDimension
        let idxHeads = c.indexerHeadCount
        let idxDim = c.indexerHeadDimension
        let compress = c.indexerCompressRatio

        // Stage 1: Q || K || V || idxKProj (|| idxQProj when sparse selecting) ALL in parallel!
        try encodeLinear(
            encoder: encoder, weight: weights.q,
            input: activeWorkspace.hcMixed, output: activeWorkspace.qsaQFull,
            batchSize: T, useExactMatvec: useExactMatvec)
        try encodeLinear(
            encoder: encoder, weight: weights.k,
            input: activeWorkspace.hcMixed, output: activeWorkspace.qsaK,
            batchSize: T, useExactMatvec: useExactMatvec)
        try encodeLinear(
            encoder: encoder, weight: weights.v,
            input: activeWorkspace.hcMixed, output: activeWorkspace.qsaV,
            batchSize: T, useExactMatvec: useExactMatvec)

        let rawKByteOffset = startPos * idxDim * MemoryLayout<Float>.stride
        try encodeLinear(
            encoder: encoder, weight: weights.idxKProj,
            input: activeWorkspace.hcMixed, output: state.rawIndexK,
            outputByteOffset: rawKByteOffset, batchSize: T, useExactMatvec: useExactMatvec)

        if let sel = sparseSelecting, sel.selectingCount > 0 {
            let selInputOff = sel.denseCount * c.hiddenSize * MemoryLayout<Float>.stride
            try encodeLinear(
                encoder: encoder, weight: weights.idxQProj,
                input: activeWorkspace.hcMixed, inputByteOffset: selInputOff,
                output: activeWorkspace.qsaIdxQRaw, batchSize: sel.selectingCount,
                useExactMatvec: useExactMatvec)
        }

        barrier(encoder)

        // Stage 2: splitNormRoPEQ || normRoPEKVCache || poolIndexKeys || indexQNormRoPE ALL in parallel!
        var qParams: QSAParamsTuple = (
            UInt64(weights.qNorm.byteOffset),
            UInt32(T), UInt32(startPos), UInt32(Hq), UInt32(Hkv), UInt32(headDim),
            UInt32(rotaryDim), UInt32(compress), 0,
            weights.qNorm.ggmlType == .bf16 ? 1 : 0,
            eps, normOffset, 1.0
        )
        encoder.setComputePipelineState(pipelines.qsaSplitNormRoPEQ)
        encoder.setBuffer(activeWorkspace.qsaQFull, offset: 0, index: 0)
        encoder.setBuffer(weights.qNorm.buffer, offset: 0, index: 1)
        encoder.setBuffer(activeRotaryInvFreqBuf, offset: 0, index: 2)
        encoder.setBuffer(activeWorkspace.qsaQ, offset: 0, index: 3)
        encoder.setBuffer(activeWorkspace.qsaGate, offset: 0, index: 4)
        encoder.setBytes(&qParams, length: MemoryLayout<QSAParamsTuple>.stride, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: T * Hq, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        var kvParams: QSAParamsTuple = (
            UInt64(weights.kNorm.byteOffset),
            UInt32(T), UInt32(startPos), UInt32(Hq), UInt32(Hkv), UInt32(headDim),
            UInt32(rotaryDim), UInt32(compress), 0,
            weights.kNorm.ggmlType == .bf16 ? 1 : 0,
            eps, normOffset, 1.0
        )
        encoder.setComputePipelineState(pipelines.qsaNormRoPEKVCache)
        encoder.setBuffer(activeWorkspace.qsaK, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.qsaV, offset: 0, index: 1)
        encoder.setBuffer(weights.kNorm.buffer, offset: 0, index: 2)
        encoder.setBuffer(activeRotaryInvFreqBuf, offset: 0, index: 3)
        encoder.setBuffer(state.kCache, offset: 0, index: 4)
        encoder.setBuffer(state.vCache, offset: 0, index: 5)
        encoder.setBytes(&kvParams, length: MemoryLayout<QSAParamsTuple>.stride, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: T * Hkv, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        if newGroupCount > 0 {
            var poolP: QSAParamsTuple = (
                UInt64(weights.idxKNorm.byteOffset),
                UInt32(newGroupCount), UInt32(startPos),
                1, 1, UInt32(idxDim), UInt32(rotaryDim),
                UInt32(compress), UInt32(firstNewGroup),
                weights.idxKNorm.ggmlType == .bf16 ? 1 : 0,
                eps, normOffset, 1.0
            )
            encoder.setComputePipelineState(pipelines.qsaPoolIndexKeys)
            encoder.setBuffer(state.rawIndexK, offset: 0, index: 0)
            encoder.setBuffer(weights.idxKNorm.buffer, offset: 0, index: 1)
            encoder.setBuffer(activeRotaryInvFreqBuf, offset: 0, index: 2)
            encoder.setBuffer(state.pooledIndexK, offset: 0, index: 3)
            encoder.setBytes(&poolP, length: MemoryLayout<QSAParamsTuple>.stride, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: newGroupCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        if let sel = sparseSelecting, sel.selectingCount > 0 {
            let idxScale = Float(1.0 / Double(idxDim).squareRoot())
            var idxQP: QSAParamsTuple = (
                UInt64(weights.idxQNorm.byteOffset),
                UInt32(sel.selectingCount), UInt32(startPos + sel.denseCount),
                UInt32(idxHeads), 1, UInt32(idxDim), UInt32(rotaryDim),
                UInt32(compress), 0,
                weights.idxQNorm.ggmlType == .bf16 ? 1 : 0,
                eps, normOffset, idxScale
            )
            encoder.setComputePipelineState(pipelines.qsaIndexQNormRoPE)
            encoder.setBuffer(activeWorkspace.qsaIdxQRaw, offset: 0, index: 0)
            encoder.setBuffer(weights.idxQNorm.buffer, offset: 0, index: 1)
            encoder.setBuffer(activeRotaryInvFreqBuf, offset: 0, index: 2)
            encoder.setBuffer(activeWorkspace.qsaIdxQ, offset: 0, index: 3)
            encoder.setBytes(&idxQP, length: MemoryLayout<QSAParamsTuple>.stride, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: sel.selectingCount * idxHeads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        barrier(encoder)
    }

    // MARK: - Routed Experts + HC FFN Combine

    private func runRoutedExpertsAndCombine(
        layer il: Int,
        tokens T: Int,
        isShortFollowUp: Bool,
        tokenIDs: [[Int]],
        tokenWeights: [[Float]]
    ) throws {
        let c = config
        let D = c.hiddenSize
        let K = c.expertsPerToken
        let f32 = MemoryLayout<Float>.stride
        let tokenDownBytes = K * D * f32

        // `routerLogits` holds `T * E` floats (`E >= K`) and is dead until the next layer;
        // its values are already on the CPU.
        let waveWeightsBuf = activeWorkspace.routerLogits
        guard waveWeightsBuf.length >= T * K * f32 else {
            throw Qwen4GGMLPassError.configuration(
                "routerLogits buffer (\(waveWeightsBuf.length) B) smaller than T*K*4 (\(T * K * f32) B)")
        }
        var flatWeights = [Float]()
        flatWeights.reserveCapacity(T * K)
        for t in 0..<T {
            flatWeights.append(contentsOf: tokenWeights[t])
        }
        flatWeights.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
            guard let src = raw.baseAddress, raw.count > 0 else { return }
            memcpy(waveWeightsBuf.contents(), src, raw.count)
        }

        let plan = expertPool.planPrefillWaves(
            layer: il, tokenIDs: tokenIDs, preserveProtected: isShortFollowUp)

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
                for t in 0..<T {
                    try encodeTokenRoutedExperts(
                        encoder: encoder, lease: lease, tokenIndex: t,
                        expertIDs: tokenIDs[t], weights: waveWeightsBuf)
                }
                encodeHCCombine(encoder: encoder, tokens: T)
            }
            if !plan.preserveProtected && T > 1 {
                expertPool.seedPrefillResidency(
                    layer: il,
                    rankedExperts: plan.rankedExperts,
                    multiHitCount: plan.seedPromoteCount)
            }
            return
        }

        // Expert-grouped waves for tight-SLRU prefill or protected short follow-up turns:
        // zero transient Metal allocations — reuses already-allocated dead workspace
        // scratch buffers for per-token `[K, D]` expert outputs and `routerLogits`
        // (already read to CPU) for flat `[T, K]` weights, then fuses exact `k = 0 ..< K`
        // reduction + `encodeHCCombine` in the closing wave CB for literal 0 bit diffs.
        // Partition dead workspace scratch buffers (none read by `encodeHCCombine` or
        // wave matvecs) into contiguous `K * D * f32` per-token output slots.
        // `routedDown` alone guarantees >= 1 slot even on degenerate synthetic shapes.
        let deadScratchPool: [MTLBuffer] = [
            activeWorkspace.gdnQKVGate,
            activeWorkspace.qsaQFull,
            activeWorkspace.qsaQ,
            activeWorkspace.qsaGate,
            activeWorkspace.qsaAttnOut,
            activeWorkspace.gdnCoreOut,
            activeWorkspace.gdnNormOut,
            activeWorkspace.sharedGate,
            activeWorkspace.sharedUp,
            activeWorkspace.sharedMid,
            activeWorkspace.sharedDown,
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
            throw Qwen4GGMLPassError.configuration(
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
                        // Exact k = 0 ..< K deterministic reduction matching `encodeTokenRoutedExperts`
                        // bit-for-bit, fused with `encodeHCCombine` on the closing wave CB.
                        for t in batchStart..<batchEnd {
                            let tokenSlot = tokenSlots[t - batchStart]
                            encodeRoutedReduce(
                                encoder: encoder, tokenIndex: t, downs: tokenSlot.buffer,
                                downsByteOffset: tokenSlot.baseByteOffset, weights: waveWeightsBuf)
                        }
                        if isFinalBatch {
                            barrier(encoder)
                            encodeHCCombine(encoder: encoder, tokens: T)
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
    }

    /// One expert of one token: where its input row is and where its output row goes.
    private struct RoutedExpertRow {
        let expert: Int
        let inputByteOffset: Int
        let output: MTLBuffer
        let outputByteOffset: Int
    }

    /// Runs up to `K` expert rows side by side, as many as `routedGate`, `routedUp` and
    /// `routedMid` hold, and ends with a barrier. One expert alone does not fill the GPU.
    private func encodeRoutedExpertRows(
        encoder: MTLComputeCommandEncoder,
        lease: GGMLExpertSlabPool.Lease,
        rows: ArraySlice<RoutedExpertRow>
    ) throws {
        let inter = config.expertIntermediateSize
        let interBytes = inter * MemoryLayout<Float>.stride
        func offset(_ expert: Int, _ projection: ExpertBundleContainer.ProjectionSlot) throws -> Int {
            guard let offset = lease.weightByteOffset(forExpert: expert, projection: projection) else {
                throw Qwen4GGMLPassError.configuration(
                    "expert \(expert) missing from acquired lease for layer \(lease.layer)")
            }
            return offset
        }

        for (i, row) in rows.enumerated() {
            for (projection, layout, output) in [
                (.gate, lease.gate, activeWorkspace.routedGate), (.up, lease.up, activeWorkspace.routedUp),
            ] as [(ExpertBundleContainer.ProjectionSlot, ExpertBundleContainer.GGMLProjectionLayout, MTLBuffer)] {
                try encodeExpertMatvec(
                    encoder: encoder,
                    projection: layout,
                    buffer: lease.buffer,
                    weightByteOffset: offset(row.expert, projection),
                    input: activeWorkspace.hcMixed,
                    inputByteOffset: row.inputByteOffset,
                    output: output,
                    outputByteOffset: i * interBytes)
            }
        }

        barrier(encoder)

        let count = rows.count * inter
        var swigluP: MoEParamsTuple = (UInt32(count), UInt32(count), 0, 1.0, 0, 0)
        encoder.setComputePipelineState(pipelines.siluMul)
        encoder.setBuffer(activeWorkspace.routedGate, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.routedUp, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.routedMid, offset: 0, index: 2)
        encoder.setBytes(&swigluP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: count)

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

        barrier(encoder)
    }

    /// Adds token `t`'s `K` weighted expert outputs, `k = 0 ..< K` in order, to its row of `branchOut`.
    private func encodeRoutedReduce(
        encoder: MTLComputeCommandEncoder,
        tokenIndex t: Int,
        downs: MTLBuffer,
        downsByteOffset: Int,
        weights: MTLBuffer
    ) {
        let D = config.hiddenSize
        let K = config.expertsPerToken
        var reduceP: MoEParamsTuple = (UInt32(D), UInt32(K), UInt32(t * D), 1.0, 0, 0)
        encoder.setComputePipelineState(pipelines.weightedReduceAdd)
        encoder.setBuffer(downs, offset: downsByteOffset, index: 0)
        encoder.setBuffer(weights, offset: t * K * MemoryLayout<Float>.stride, index: 1)
        encoder.setBuffer(activeWorkspace.branchOut, offset: 0, index: 2)
        encoder.setBytes(&reduceP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: D)
    }

    private func encodeTokenRoutedExperts(
        encoder: MTLComputeCommandEncoder,
        lease: GGMLExpertSlabPool.Lease,
        tokenIndex t: Int,
        expertIDs: [Int],
        weights: MTLBuffer
    ) throws {
        let rowBytes = config.hiddenSize * MemoryLayout<Float>.stride
        let rows = expertIDs.enumerated().map { (k, expert) in
            RoutedExpertRow(
                expert: expert, inputByteOffset: t * rowBytes,
                output: activeWorkspace.routedDown, outputByteOffset: k * rowBytes)
        }
        try encodeRoutedExpertRows(encoder: encoder, lease: lease, rows: rows[...])
        encodeRoutedReduce(
            encoder: encoder, tokenIndex: t, downs: activeWorkspace.routedDown, downsByteOffset: 0,
            weights: weights)
        barrier(encoder)
    }

    private func encodeRouteTopK(
        encoder: MTLComputeCommandEncoder,
        logitsByteOffset: Int,
        outSlots: MTLBuffer? = nil,
        outSlotsByteOffset: Int = 0,
        outWeights: MTLBuffer? = nil,
        outWeightsByteOffset: Int = 0,
        rowCount: Int = 1
    ) {
        guard rowCount > 0 else { return }
        let c = config
        let mode: UInt32 = (behaviour.routerArithmetic == .softmaxThenTopK) ? 0 : 1
        var p: RouteTopKParamsTuple = (
            UInt64(logitsByteOffset),
            UInt32(c.routedExpertCount),
            UInt32(c.expertsPerToken),
            mode,
            UInt32(rowCount),
            0, 0
        )
        encoder.setComputePipelineState(pipelines.routeTopK)
        encoder.setBuffer(activeWorkspace.routerLogits, offset: 0, index: 0)
        encoder.setBuffer(outSlots ?? activeWorkspace.routedSlots, offset: outSlotsByteOffset, index: 1)
        encoder.setBuffer(outWeights ?? activeWorkspace.routedWeights, offset: outWeightsByteOffset, index: 2)
        encoder.setBytes(&p, length: MemoryLayout<RouteTopKParamsTuple>.stride, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: rowCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func encodeDedupExperts(
        encoder: MTLComputeCommandEncoder,
        slots: MTLBuffer,
        slotsByteOffset: Int = 0,
        tokens T: Int,
        topK K: Int,
        mtpWs: MTPWorkspace
    ) {
        var p: DedupExpertsParamsTuple = (
            UInt32(T),
            UInt32(K),
            UInt32(MTPWorkspace.dedupMaxMembers),
            0
        )
        encoder.setComputePipelineState(pipelines.dedupExperts)
        encoder.setBuffer(slots, offset: slotsByteOffset, index: 0)
        encoder.setBuffer(mtpWs.dedupScratch, offset: mtpWs.dedupUniqueCountOffset, index: 1)
        encoder.setBuffer(mtpWs.dedupScratch, offset: mtpWs.dedupUniqueExpertsOffset, index: 2)
        encoder.setBuffer(mtpWs.dedupScratch, offset: mtpWs.dedupUniqueMemberCountsOffset, index: 3)
        encoder.setBuffer(mtpWs.dedupScratch, offset: mtpWs.dedupUniqueTokenIndicesOffset, index: 4)
        encoder.setBuffer(mtpWs.dedupScratch, offset: mtpWs.dedupUniqueSlotIndicesOffset, index: 5)
        encoder.setBytes(&p, length: MemoryLayout<DedupExpertsParamsTuple>.stride, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// Internal test seam executing `qwen4_ggml_dedup_experts` into `MTPWorkspace.dedupScratch`
    /// and returning decoded unique groups for exact unit testing across arbitrary slot patterns.
    internal func runDedupExpertsForTesting(
        slots: [UInt32],
        tokens T: Int,
        topK K: Int
    ) throws -> (
        uniqueCount: Int,
        uniqueExperts: [UInt32],
        uniqueMemberCounts: [UInt32],
        uniqueTokenIndices: [[UInt32]],
        uniqueSlotIndices: [[UInt32]],
        scratchBytes: Int
    ) {
        guard !isShutDown, let mtpWs = mtpWorkspace else {
            throw Qwen4GGMLPassError.configuration(
                "runDedupExpertsForTesting requires enableMTP == true with mtp00")
        }
        let totalSlots = T * K
        guard slots.count == totalSlots, totalSlots <= mtpWs.dedupMaxUnique else {
            throw Qwen4Error.operatorInput(
                "dedup slots count \(slots.count) invalid for T=\(T) K=\(K) maxUnique=\(mtpWs.dedupMaxUnique)")
        }
        let slotsBuf = try Self.makeUInt32Buffer(
            device: device, values: slots, label: "minirun.qwen4ggml.test_dedup_slots")
        try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
            encodeDedupExperts(
                encoder: encoder, slots: slotsBuf, tokens: T, topK: K, mtpWs: mtpWs)
        }
        let base = mtpWs.dedupScratch.contents()
        let uCount = Int(base.load(fromByteOffset: mtpWs.dedupUniqueCountOffset, as: UInt32.self))
        let maxM = MTPWorkspace.dedupMaxMembers
        var experts: [UInt32] = []
        var counts: [UInt32] = []
        var tokIdx: [[UInt32]] = []
        var slotIdx: [[UInt32]] = []
        experts.reserveCapacity(uCount)
        counts.reserveCapacity(uCount)
        tokIdx.reserveCapacity(uCount)
        slotIdx.reserveCapacity(uCount)
        let stride4 = MemoryLayout<UInt32>.stride
        for u in 0..<uCount {
            let e = base.load(fromByteOffset: mtpWs.dedupUniqueExpertsOffset + u * stride4, as: UInt32.self)
            let m = base.load(fromByteOffset: mtpWs.dedupUniqueMemberCountsOffset + u * stride4, as: UInt32.self)
            experts.append(e)
            counts.append(m)
            var tRow: [UInt32] = []
            var sRow: [UInt32] = []
            for j in 0..<Int(m) {
                let idx = (u * maxM + j) * stride4
                tRow.append(base.load(fromByteOffset: mtpWs.dedupUniqueTokenIndicesOffset + idx, as: UInt32.self))
                sRow.append(base.load(fromByteOffset: mtpWs.dedupUniqueSlotIndicesOffset + idx, as: UInt32.self))
            }
            tokIdx.append(tRow)
            slotIdx.append(sRow)
        }
        return (uCount, experts, counts, tokIdx, slotIdx, mtpWs.dedupScratch.length)
    }

    /// Fused `sharedGateScale` + canonical `k = 0 ..< K` `weightedReduceAdd` + `hcCombine`
    /// for `T` rows starting at `rowOffset` (0 bit diffs, zero `branchOut` traffic).
    private func encodeMoECombineHC(
        encoder: MTLComputeCommandEncoder,
        tokens T: Int,
        rowOffset: Int = 0,
        routedDown: MTLBuffer,
        routedDownByteOffset: Int = 0,
        weights: MTLBuffer,
        weightsByteOffset: Int = 0
    ) {
        let c = config
        let D = c.hiddenSize
        let S = c.hyperConnectionCount
        let K = c.expertsPerToken
        let f32 = MemoryLayout<Float>.stride
        var p: MoECombineHCParamsTuple = (
            UInt32(T), UInt32(D), UInt32(S), UInt32(K), 0, 0
        )
        encoder.setComputePipelineState(pipelines.moeCombineHC)
        encoder.setBuffer(activeWorkspace.sharedDown, offset: rowOffset * D * f32, index: 0)
        encoder.setBuffer(activeWorkspace.sharedScalarGate, offset: rowOffset * f32, index: 1)
        encoder.setBuffer(routedDown, offset: routedDownByteOffset, index: 2)
        encoder.setBuffer(weights, offset: weightsByteOffset, index: 3)
        encoder.setBuffer(activeWorkspace.hcInject, offset: rowOffset * S * f32, index: 4)
        encoder.setBuffer(activeWorkspace.hidden, offset: rowOffset * S * D * f32, index: 5)
        encoder.setBytes(&p, length: MemoryLayout<MoECombineHCParamsTuple>.stride, index: 6)
        dispatch1D(encoder: encoder, count: T * D)
    }

    /// Mapped SLRU variant of ``encodeMoECombineHC`` (canonical `k = 0 ..< K` `fma` order).
    private func encodeMoECombineHCMapped(
        encoder: MTLComputeCommandEncoder,
        tokens T: Int,
        rowOffset: Int = 0,
        routedDown: MTLBuffer,
        routedDownByteOffset: Int = 0,
        weights: MTLBuffer,
        weightsByteOffset: Int = 0,
        slotMap: [UInt32]
    ) throws {
        let c = config
        let D = c.hiddenSize
        let S = c.hyperConnectionCount
        let K = c.expertsPerToken
        precondition(slotMap.count == T * K)
        let f32 = MemoryLayout<Float>.stride
        var p: MoECombineHCParamsTuple = (
            UInt32(T), UInt32(D), UInt32(S), UInt32(K), 0, 0
        )
        encoder.setComputePipelineState(pipelines.moeCombineHCMapped)
        encoder.setBuffer(activeWorkspace.sharedDown, offset: rowOffset * D * f32, index: 0)
        encoder.setBuffer(activeWorkspace.sharedScalarGate, offset: rowOffset * f32, index: 1)
        encoder.setBuffer(routedDown, offset: routedDownByteOffset, index: 2)
        encoder.setBuffer(weights, offset: weightsByteOffset, index: 3)
        encoder.setBuffer(activeWorkspace.hcInject, offset: rowOffset * S * f32, index: 4)
        encoder.setBuffer(activeWorkspace.hidden, offset: rowOffset * S * D * f32, index: 5)
        encoder.setBytes(&p, length: MemoryLayout<MoECombineHCParamsTuple>.stride, index: 6)
        try bindSlotMap(slotMap, encoder: encoder, index: 7)
        dispatch1D(encoder: encoder, count: T * D)
    }

    /// Parallel full-residency single-token MoE block: collapses 14 serial dispatches
    /// (router + shared expert + top-K + K routed experts + reduce + HC combine) into
    /// 6 true-dependency stages inside a `.concurrent` compute encoder with 0 bit diffs.
    private func encodeFullResidencySingleTokenMoE(
        encoder: MTLComputeCommandEncoder,
        moe: MoEWeights,
        slabBuffer: MTLBuffer,
        layout: ExpertBundleContainer.GGMLLayout
    ) throws {
        let c = config
        let D = c.hiddenSize
        let K = c.expertsPerToken
        let inter = c.expertIntermediateSize
        let sharedInter = c.sharedExpertIntermediateSize
        let f32 = MemoryLayout<Float>.stride
        let interStrideBytes = inter * f32
        let downStrideBytes = D * f32

        // Phase A (4 in parallel): router || sharedGate || sharedUp || sharedGateInp
        try encodeLinear(
            encoder: encoder, weight: moe.router,
            input: activeWorkspace.hcMixed, output: activeWorkspace.routerLogits, batchSize: 1)
        try encodeLinear(
            encoder: encoder, weight: moe.sharedGate,
            input: activeWorkspace.hcMixed, output: activeWorkspace.sharedGate, batchSize: 1)
        try encodeLinear(
            encoder: encoder, weight: moe.sharedUp,
            input: activeWorkspace.hcMixed, output: activeWorkspace.sharedUp, batchSize: 1)
        try encodeLinear(
            encoder: encoder, weight: moe.sharedGateInp,
            input: activeWorkspace.hcMixed, output: activeWorkspace.sharedScalarGate, batchSize: 1)

        barrier(encoder)

        // Phase B (2 in parallel): routeTopK || shared siluMul
        encodeRouteTopK(encoder: encoder, logitsByteOffset: 0)
        var sharedSwigluP: MoEParamsTuple = (UInt32(sharedInter), UInt32(sharedInter), 0, 1.0, 0, 0)
        encoder.setComputePipelineState(pipelines.siluMul)
        encoder.setBuffer(activeWorkspace.sharedGate, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.sharedUp, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.sharedMid, offset: 0, index: 2)
        encoder.setBytes(&sharedSwigluP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: sharedInter)

        barrier(encoder)

        // Phase C (3 in parallel): routedGate || routedUp || sharedDown
        try encodeExpertIndexedMatvec(
            encoder: encoder,
            projection: layout.gate,
            buffer: slabBuffer,
            expertStrideBytes: layout.bundleStride,
            slotIndices: activeWorkspace.routedSlots,
            slotIndicesByteOffset: 0,
            input: activeWorkspace.hcMixed,
            inputBaseOffset: 0,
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
            slotIndicesByteOffset: 0,
            input: activeWorkspace.hcMixed,
            inputBaseOffset: 0,
            inputExpertStrideBytes: 0,
            output: activeWorkspace.routedUp,
            outputExpertStrideBytes: interStrideBytes,
            expertCount: K)
        try encodeLinear(
            encoder: encoder, weight: moe.sharedDown,
            input: activeWorkspace.sharedMid, output: activeWorkspace.sharedDown, batchSize: 1)

        barrier(encoder)

        // Phase D: routed siluMul (`sharedGateScale` fused into Phase F `moeCombineHC`).
        let totalInter = K * inter
        var routedSwigluP: MoEParamsTuple = (UInt32(totalInter), UInt32(inter), 0, 1.0, 0, 0)
        encoder.setComputePipelineState(pipelines.siluMul)
        encoder.setBuffer(activeWorkspace.routedGate, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.routedUp, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.routedMid, offset: 0, index: 2)
        encoder.setBytes(&routedSwigluP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: totalInter)

        barrier(encoder)

        // Phase E: routedDown
        try encodeExpertIndexedMatvec(
            encoder: encoder,
            projection: layout.down,
            buffer: slabBuffer,
            expertStrideBytes: layout.bundleStride,
            slotIndices: activeWorkspace.routedSlots,
            slotIndicesByteOffset: 0,
            input: activeWorkspace.routedMid,
            inputBaseOffset: 0,
            inputExpertStrideBytes: interStrideBytes,
            output: activeWorkspace.routedDown,
            outputExpertStrideBytes: downStrideBytes,
            expertCount: K)

        barrier(encoder)

        // Phase F: fused `sharedGateScale` + canonical `k = 0 ..< K` reduce + `hcCombine` -> `hidden`.
        encodeMoECombineHC(
            encoder: encoder,
            tokens: 1,
            rowOffset: 0,
            routedDown: activeWorkspace.routedDown,
            weights: activeWorkspace.routedWeights)

        barrier(encoder)
    }

    /// Parallel full-residency multi-row verify / MTP MoE block (flattened across
    /// `T * K` slots, batched `routeTopK` over `grid.y = T`, and fused `moeCombineHC`).
    private func encodeFullResidencyVerifyMoE(
        encoder: MTLComputeCommandEncoder,
        moe: MoEWeights,
        slabBuffer: MTLBuffer,
        layout: ExpertBundleContainer.GGMLLayout,
        tokens T: Int,
        mtpWs: MTPWorkspace
    ) throws {
        let c = config
        let D = c.hiddenSize
        let K = c.expertsPerToken
        let inter = c.expertIntermediateSize
        let sharedInter = c.sharedExpertIntermediateSize
        let f32 = MemoryLayout<Float>.stride
        let totalSlots = T * K
        let dStrideBytes = D * f32
        let interStrideBytes = inter * f32

        // Phase A (4 in parallel): router || sharedGate || sharedUp || sharedGateInp
        try encodeLinear(
            encoder: encoder, weight: moe.router,
            input: activeWorkspace.hcMixed, output: activeWorkspace.routerLogits,
            batchSize: T, useExactMatvec: true)
        try encodeLinear(
            encoder: encoder, weight: moe.sharedGate,
            input: activeWorkspace.hcMixed, output: activeWorkspace.sharedGate,
            batchSize: T, useExactMatvec: true)
        try encodeLinear(
            encoder: encoder, weight: moe.sharedUp,
            input: activeWorkspace.hcMixed, output: activeWorkspace.sharedUp,
            batchSize: T, useExactMatvec: true)
        try encodeLinear(
            encoder: encoder, weight: moe.sharedGateInp,
            input: activeWorkspace.hcMixed, output: activeWorkspace.sharedScalarGate,
            batchSize: T, useExactMatvec: true)

        barrier(encoder)

        // Phase B (2 in parallel): batched `routeTopK` over `grid.y = T` || shared siluMul
        encodeRouteTopK(
            encoder: encoder,
            logitsByteOffset: 0,
            outSlots: mtpWs.verifyRoutedSlots,
            outSlotsByteOffset: 0,
            outWeights: mtpWs.verifyRoutedWeights,
            outWeightsByteOffset: 0,
            rowCount: T)
        var sharedSwigluP: MoEParamsTuple = (UInt32(T * sharedInter), UInt32(sharedInter), 0, 1.0, 0, 0)
        encoder.setComputePipelineState(pipelines.siluMul)
        encoder.setBuffer(activeWorkspace.sharedGate, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.sharedUp, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.sharedMid, offset: 0, index: 2)
        encoder.setBytes(&sharedSwigluP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: T * sharedInter)

        barrier(encoder)

        // Phase C (3 in parallel): routedGate || routedUp || sharedDown
        try encodeExpertIndexedMatvec(
            encoder: encoder,
            projection: layout.gate,
            buffer: slabBuffer,
            expertStrideBytes: layout.bundleStride,
            slotIndices: mtpWs.verifyRoutedSlots,
            slotIndicesByteOffset: 0,
            input: activeWorkspace.hcMixed,
            inputBaseOffset: 0,
            inputExpertStrideBytes: dStrideBytes,
            output: mtpWs.verifyRoutedGate,
            outputExpertStrideBytes: interStrideBytes,
            expertCount: totalSlots,
            inputGroupSize: K)
        try encodeExpertIndexedMatvec(
            encoder: encoder,
            projection: layout.up,
            buffer: slabBuffer,
            expertStrideBytes: layout.bundleStride,
            slotIndices: mtpWs.verifyRoutedSlots,
            slotIndicesByteOffset: 0,
            input: activeWorkspace.hcMixed,
            inputBaseOffset: 0,
            inputExpertStrideBytes: dStrideBytes,
            output: mtpWs.verifyRoutedUp,
            outputExpertStrideBytes: interStrideBytes,
            expertCount: totalSlots,
            inputGroupSize: K)
        try encodeLinear(
            encoder: encoder, weight: moe.sharedDown,
            input: activeWorkspace.sharedMid, output: activeWorkspace.sharedDown,
            batchSize: T, useExactMatvec: true)

        barrier(encoder)

        // Phase D: routed siluMul (`sharedGateScale` fused into Phase F `moeCombineHC`).
        let totalInter = totalSlots * inter
        var routedSwigluP: MoEParamsTuple = (UInt32(totalInter), UInt32(inter), 0, 1.0, 0, 0)
        encoder.setComputePipelineState(pipelines.siluMul)
        encoder.setBuffer(mtpWs.verifyRoutedGate, offset: 0, index: 0)
        encoder.setBuffer(mtpWs.verifyRoutedUp, offset: 0, index: 1)
        encoder.setBuffer(mtpWs.verifyRoutedMid, offset: 0, index: 2)
        encoder.setBytes(&routedSwigluP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: totalInter)

        barrier(encoder)

        // Phase E: routedDown
        try encodeExpertIndexedMatvec(
            encoder: encoder,
            projection: layout.down,
            buffer: slabBuffer,
            expertStrideBytes: layout.bundleStride,
            slotIndices: mtpWs.verifyRoutedSlots,
            slotIndicesByteOffset: 0,
            input: mtpWs.verifyRoutedMid,
            inputBaseOffset: 0,
            inputExpertStrideBytes: interStrideBytes,
            output: mtpWs.verifyRoutedDown,
            outputExpertStrideBytes: dStrideBytes,
            expertCount: totalSlots,
            inputGroupSize: 1)

        barrier(encoder)

        // Phase F: fused `sharedGateScale` + batched canonical reduce + `hcCombine` -> `hidden`.
        encodeMoECombineHC(
            encoder: encoder,
            tokens: T,
            rowOffset: 0,
            routedDown: mtpWs.verifyRoutedDown,
            weights: mtpWs.verifyRoutedWeights)

        barrier(encoder)
    }

    private func encodeBatchedRoutedExperts(
        encoder: MTLComputeCommandEncoder,
        slabBuffer: MTLBuffer,
        layout: ExpertBundleContainer.GGMLLayout,
        inputByteOffset: Int,
        dstElemOffset: Int,
        slotsBuf: MTLBuffer? = nil,
        slotsByteOffset: Int = 0,
        weightsBuf: MTLBuffer? = nil,
        weightsByteOffset: Int = 0,
        fuseCombineHC: Bool = false,
        rowOffset: Int = 0
    ) throws {
        let c = config
        let D = c.hiddenSize
        let K = c.expertsPerToken
        let inter = c.expertIntermediateSize
        let f32 = MemoryLayout<Float>.stride
        let interStrideBytes = inter * f32
        let downStrideBytes = D * f32
        let resolvedSlots = slotsBuf ?? activeWorkspace.routedSlots
        let resolvedWeights = weightsBuf ?? activeWorkspace.routedWeights

        try encodeExpertIndexedMatvec(
            encoder: encoder,
            projection: layout.gate,
            buffer: slabBuffer,
            expertStrideBytes: layout.bundleStride,
            slotIndices: resolvedSlots,
            slotIndicesByteOffset: slotsByteOffset,
            input: activeWorkspace.hcMixed,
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
            slotIndices: resolvedSlots,
            slotIndicesByteOffset: slotsByteOffset,
            input: activeWorkspace.hcMixed,
            inputBaseOffset: inputByteOffset,
            inputExpertStrideBytes: 0,
            output: activeWorkspace.routedUp,
            outputExpertStrideBytes: interStrideBytes,
            expertCount: K)

        barrier(encoder)

        let totalInter = K * inter
        var swigluP: MoEParamsTuple = (UInt32(totalInter), UInt32(inter), 0, 1.0, 0, 0)
        encoder.setComputePipelineState(pipelines.siluMul)
        encoder.setBuffer(activeWorkspace.routedGate, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.routedUp, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.routedMid, offset: 0, index: 2)
        encoder.setBytes(&swigluP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: totalInter)

        barrier(encoder)

        try encodeExpertIndexedMatvec(
            encoder: encoder,
            projection: layout.down,
            buffer: slabBuffer,
            expertStrideBytes: layout.bundleStride,
            slotIndices: resolvedSlots,
            slotIndicesByteOffset: slotsByteOffset,
            input: activeWorkspace.routedMid,
            inputBaseOffset: 0,
            inputExpertStrideBytes: interStrideBytes,
            output: activeWorkspace.routedDown,
            outputExpertStrideBytes: downStrideBytes,
            expertCount: K)

        barrier(encoder)

        if fuseCombineHC {
            encodeMoECombineHC(
                encoder: encoder,
                tokens: 1,
                rowOffset: rowOffset,
                routedDown: activeWorkspace.routedDown,
                weights: resolvedWeights,
                weightsByteOffset: weightsByteOffset)
        } else {
            var reduceP: MoEParamsTuple = (UInt32(D), UInt32(K), UInt32(dstElemOffset), 1.0, 0, 0)
            encoder.setComputePipelineState(pipelines.weightedReduceAdd)
            encoder.setBuffer(activeWorkspace.routedDown, offset: 0, index: 0)
            encoder.setBuffer(resolvedWeights, offset: weightsByteOffset, index: 1)
            encoder.setBuffer(activeWorkspace.branchOut, offset: 0, index: 2)
            encoder.setBytes(&reduceP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
            dispatch1D(encoder: encoder, count: D)
        }

        barrier(encoder)
    }

    /// Cross-row flattened `T * K` batched MoE verify: ONE `encodeIndexedMatvec`
    /// (`inputGroupSize: K`) for `gate`, ONE for `up`, ONE `siluMul` over
    /// `T * K * inter`, ONE `encodeIndexedMatvec` (`inputGroupSize: 1`) for
    /// `down`, and ONE fused `encodeMoECombineHC` over `T * D` (exact
    /// `k = 0 ..< K` `fma` order -> literal 0 bit diffs).
    private func encodeFlattenedVerifyRoutedExperts(
        encoder: MTLComputeCommandEncoder,
        slabBuffer: MTLBuffer,
        layout: ExpertBundleContainer.GGMLLayout,
        tokens T: Int,
        mtpWs: MTPWorkspace
    ) throws {
        let c = config
        let D = c.hiddenSize
        let K = c.expertsPerToken
        let inter = c.expertIntermediateSize
        let f32 = MemoryLayout<Float>.stride
        let totalSlots = T * K
        let dStrideBytes = D * f32
        let interStrideBytes = inter * f32

        try encodeExpertIndexedMatvec(
            encoder: encoder,
            projection: layout.gate,
            buffer: slabBuffer,
            expertStrideBytes: layout.bundleStride,
            slotIndices: mtpWs.verifyRoutedSlots,
            slotIndicesByteOffset: 0,
            input: activeWorkspace.hcMixed,
            inputBaseOffset: 0,
            inputExpertStrideBytes: dStrideBytes,
            output: mtpWs.verifyRoutedGate,
            outputExpertStrideBytes: interStrideBytes,
            expertCount: totalSlots,
            inputGroupSize: K)

        try encodeExpertIndexedMatvec(
            encoder: encoder,
            projection: layout.up,
            buffer: slabBuffer,
            expertStrideBytes: layout.bundleStride,
            slotIndices: mtpWs.verifyRoutedSlots,
            slotIndicesByteOffset: 0,
            input: activeWorkspace.hcMixed,
            inputBaseOffset: 0,
            inputExpertStrideBytes: dStrideBytes,
            output: mtpWs.verifyRoutedUp,
            outputExpertStrideBytes: interStrideBytes,
            expertCount: totalSlots,
            inputGroupSize: K)

        barrier(encoder)

        let totalInter = totalSlots * inter
        var swigluP: MoEParamsTuple = (UInt32(totalInter), UInt32(inter), 0, 1.0, 0, 0)
        encoder.setComputePipelineState(pipelines.siluMul)
        encoder.setBuffer(mtpWs.verifyRoutedGate, offset: 0, index: 0)
        encoder.setBuffer(mtpWs.verifyRoutedUp, offset: 0, index: 1)
        encoder.setBuffer(mtpWs.verifyRoutedMid, offset: 0, index: 2)
        encoder.setBytes(&swigluP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: totalInter)

        barrier(encoder)

        try encodeExpertIndexedMatvec(
            encoder: encoder,
            projection: layout.down,
            buffer: slabBuffer,
            expertStrideBytes: layout.bundleStride,
            slotIndices: mtpWs.verifyRoutedSlots,
            slotIndicesByteOffset: 0,
            input: mtpWs.verifyRoutedMid,
            inputBaseOffset: 0,
            inputExpertStrideBytes: interStrideBytes,
            output: mtpWs.verifyRoutedDown,
            outputExpertStrideBytes: dStrideBytes,
            expertCount: totalSlots,
            inputGroupSize: 1)

        barrier(encoder)

        encodeMoECombineHC(
            encoder: encoder,
            tokens: T,
            rowOffset: 0,
            routedDown: mtpWs.verifyRoutedDown,
            weights: mtpWs.verifyRoutedWeights)

        barrier(encoder)
    }

    /// Encodes a streaming SLRU batch of routed experts for a single token row using
    /// batched `encodeExpertIndexedMatvec` (`gate` || `up` -> `siluMul` -> `down`) into
    /// contiguous disjoint slice `[nextContigOut ..< nextContigOut + B]` of
    /// `activeWorkspace.routed{Gate,Up,Mid,Down}` (`0 B` extra workspace, zero CB-CB
    /// races, canonical mapped reduction gives literal `0` bit diffs).
    private func encodeSingleTokenExpertBatch(
        encoder: MTLComputeCommandEncoder,
        lease: GGMLExpertSlabPool.Lease,
        kSlotsByExpert: [Int: [Int]],
        inputByteOffset: Int,
        nextContigOut: inout Int,
        canonicalToContig: inout [UInt32]
    ) throws {
        let c = config
        let D = c.hiddenSize
        let inter = c.expertIntermediateSize
        let f32 = MemoryLayout<Float>.stride
        let interStrideBytes = inter * f32
        let downStrideBytes = D * f32

        let batchStart = nextContigOut
        var slabSlots: [UInt32] = []
        slabSlots.reserveCapacity(lease.experts.count)
        for expert in lease.experts {
            guard let kSlots = kSlotsByExpert[expert], !kSlots.isEmpty else { continue }
            guard let slot = lease.slotOfExpert[expert] else {
                throw Qwen4GGMLPassError.configuration(
                    "expert \(expert) missing from acquired streaming lease for layer \(lease.layer)")
            }
            let uSlot = UInt32(slot)
            for kSlot in kSlots {
                canonicalToContig[kSlot] = UInt32(batchStart + slabSlots.count)
                slabSlots.append(uSlot)
            }
        }
        let batchCount = slabSlots.count
        guard batchCount > 0 else { return }
        nextContigOut = batchStart + batchCount

        let slotsByteOffset = batchStart * MemoryLayout<UInt32>.stride
        let interBaseOffset = batchStart * interStrideBytes
        let downBaseOffset = batchStart * downStrideBytes

        writeUInt32Buffer(activeWorkspace.routedSlots, elementOffset: batchStart, values: slabSlots)

        // Phase 1: batched gate || up indexed matvecs in parallel.
        try encodeExpertIndexedMatvec(
            encoder: encoder,
            projection: lease.gate,
            buffer: lease.buffer,
            expertStrideBytes: lease.layout.bundleStride,
            slotIndices: activeWorkspace.routedSlots,
            slotIndicesByteOffset: slotsByteOffset,
            input: activeWorkspace.hcMixed,
            inputBaseOffset: inputByteOffset,
            inputExpertStrideBytes: 0,
            output: activeWorkspace.routedGate,
            outputBaseOffset: interBaseOffset,
            outputExpertStrideBytes: interStrideBytes,
            expertCount: batchCount)

        try encodeExpertIndexedMatvec(
            encoder: encoder,
            projection: lease.up,
            buffer: lease.buffer,
            expertStrideBytes: lease.layout.bundleStride,
            slotIndices: activeWorkspace.routedSlots,
            slotIndicesByteOffset: slotsByteOffset,
            input: activeWorkspace.hcMixed,
            inputBaseOffset: inputByteOffset,
            inputExpertStrideBytes: 0,
            output: activeWorkspace.routedUp,
            outputBaseOffset: interBaseOffset,
            outputExpertStrideBytes: interStrideBytes,
            expertCount: batchCount)

        barrier(encoder)

        // Phase 2: ONE SwiGLU dispatch across `batchCount * inter`.
        let totalInter = batchCount * inter
        var swigluP: MoEParamsTuple = (UInt32(totalInter), UInt32(inter), 0, 1.0, 0, 0)
        encoder.setComputePipelineState(pipelines.siluMul)
        encoder.setBuffer(activeWorkspace.routedGate, offset: interBaseOffset, index: 0)
        encoder.setBuffer(activeWorkspace.routedUp, offset: interBaseOffset, index: 1)
        encoder.setBuffer(activeWorkspace.routedMid, offset: interBaseOffset, index: 2)
        encoder.setBytes(&swigluP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: totalInter)

        barrier(encoder)

        // Phase 3: ONE batched down indexed matvec across `batchCount` experts.
        try encodeExpertIndexedMatvec(
            encoder: encoder,
            projection: lease.down,
            buffer: lease.buffer,
            expertStrideBytes: lease.layout.bundleStride,
            slotIndices: activeWorkspace.routedSlots,
            slotIndicesByteOffset: slotsByteOffset,
            input: activeWorkspace.routedMid,
            inputBaseOffset: interBaseOffset,
            inputExpertStrideBytes: interStrideBytes,
            output: activeWorkspace.routedDown,
            outputBaseOffset: downBaseOffset,
            outputExpertStrideBytes: downStrideBytes,
            expertCount: batchCount)
    }

    /// Encodes a streaming SLRU batch of routed experts across `T` verify rows using
    /// per-row batched `encodeExpertIndexedMatvec` (`gate` || `up` across all active rows
    /// in parallel -> ONE `siluMul` -> ONE batched `down`) into contiguous disjoint slice
    /// `[nextContigOut ..< nextContigOut + B]` of `mtpWs.verifyRouted{Gate,Up,Mid,Down}`
    /// (`0 B` extra workspace, canonical mapped reduction gives literal `0` bit diffs).
    private func encodeVerifyExpertBatch(
        encoder: MTLComputeCommandEncoder,
        lease: GGMLExpertSlabPool.Lease,
        pairsByExpert: [Int: [(t: Int, kSlot: Int)]],
        tokens T: Int,
        mtpWs: MTPWorkspace,
        nextContigOut: inout Int,
        canonicalToContig: inout [UInt32]
    ) throws {
        let c = config
        let D = c.hiddenSize
        let K = c.expertsPerToken
        let inter = c.expertIntermediateSize
        let f32 = MemoryLayout<Float>.stride
        let dStrideBytes = D * f32
        let interStrideBytes = inter * f32

        var perRow: [[(kSlot: Int, slabSlot: UInt32)]] = Array(repeating: [], count: T)
        var batchCount = 0
        for expert in lease.experts {
            guard let pairs = pairsByExpert[expert], !pairs.isEmpty else { continue }
            guard let slot = lease.slotOfExpert[expert] else {
                throw Qwen4GGMLPassError.configuration(
                    "expert \(expert) missing from acquired verify streaming lease for layer \(lease.layer)")
            }
            let uSlot = UInt32(slot)
            for pair in pairs {
                perRow[pair.t].append((kSlot: pair.kSlot, slabSlot: uSlot))
                batchCount += 1
            }
        }
        guard batchCount > 0 else { return }

        let batchStart = nextContigOut
        var slabSlots: [UInt32] = []
        slabSlots.reserveCapacity(batchCount)
        var rowSlices: [(t: Int, start: Int, count: Int)] = []
        rowSlices.reserveCapacity(T)

        for t in 0..<T {
            let items = perRow[t]
            guard !items.isEmpty else { continue }
            let rowStart = batchStart + slabSlots.count
            for item in items {
                canonicalToContig[t * K + item.kSlot] = UInt32(batchStart + slabSlots.count)
                slabSlots.append(item.slabSlot)
            }
            rowSlices.append((t: t, start: rowStart, count: items.count))
        }
        nextContigOut = batchStart + batchCount

        writeUInt32Buffer(mtpWs.verifyRoutedSlots, elementOffset: batchStart, values: slabSlots)

        // Phase 1: ALL active rows' batched gate + up indexed matvecs in parallel.
        for slice in rowSlices {
            let xOff = slice.t * dStrideBytes
            let slotOff = slice.start * MemoryLayout<UInt32>.stride
            let interOff = slice.start * interStrideBytes
            try encodeExpertIndexedMatvec(
                encoder: encoder,
                projection: lease.gate,
                buffer: lease.buffer,
                expertStrideBytes: lease.layout.bundleStride,
                slotIndices: mtpWs.verifyRoutedSlots,
                slotIndicesByteOffset: slotOff,
                input: activeWorkspace.hcMixed,
                inputBaseOffset: xOff,
                inputExpertStrideBytes: 0,
                output: mtpWs.verifyRoutedGate,
                outputBaseOffset: interOff,
                outputExpertStrideBytes: interStrideBytes,
                expertCount: slice.count)

            try encodeExpertIndexedMatvec(
                encoder: encoder,
                projection: lease.up,
                buffer: lease.buffer,
                expertStrideBytes: lease.layout.bundleStride,
                slotIndices: mtpWs.verifyRoutedSlots,
                slotIndicesByteOffset: slotOff,
                input: activeWorkspace.hcMixed,
                inputBaseOffset: xOff,
                inputExpertStrideBytes: 0,
                output: mtpWs.verifyRoutedUp,
                outputBaseOffset: interOff,
                outputExpertStrideBytes: interStrideBytes,
                expertCount: slice.count)
        }

        barrier(encoder)

        // Phase 2: ONE SwiGLU dispatch across the entire batch (`batchCount * inter`).
        let batchInterOff = batchStart * interStrideBytes
        let totalInter = batchCount * inter
        var swigluP: MoEParamsTuple = (UInt32(totalInter), UInt32(inter), 0, 1.0, 0, 0)
        encoder.setComputePipelineState(pipelines.siluMul)
        encoder.setBuffer(mtpWs.verifyRoutedGate, offset: batchInterOff, index: 0)
        encoder.setBuffer(mtpWs.verifyRoutedUp, offset: batchInterOff, index: 1)
        encoder.setBuffer(mtpWs.verifyRoutedMid, offset: batchInterOff, index: 2)
        encoder.setBytes(&swigluP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: totalInter)

        barrier(encoder)

        // Phase 3: ONE batched down indexed matvec across all `batchCount` pairs.
        try encodeExpertIndexedMatvec(
            encoder: encoder,
            projection: lease.down,
            buffer: lease.buffer,
            expertStrideBytes: lease.layout.bundleStride,
            slotIndices: mtpWs.verifyRoutedSlots,
            slotIndicesByteOffset: batchStart * MemoryLayout<UInt32>.stride,
            input: mtpWs.verifyRoutedMid,
            inputBaseOffset: batchInterOff,
            inputExpertStrideBytes: interStrideBytes,
            output: mtpWs.verifyRoutedDown,
            outputBaseOffset: batchStart * dStrideBytes,
            outputExpertStrideBytes: dStrideBytes,
            expertCount: batchCount)
    }

    private func bindSlotMap(
        _ slotMap: [UInt32],
        encoder: MTLComputeCommandEncoder,
        index: Int
    ) throws {
        let byteCount = slotMap.count * MemoryLayout<UInt32>.stride
        guard byteCount > 0 else { return }
        if byteCount <= 4096 {
            slotMap.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
                if let base = raw.baseAddress, raw.count > 0 {
                    encoder.setBytes(base, length: raw.count, index: index)
                }
            }
        } else {
            let slotMapBuf = try Self.makeUInt32Buffer(
                device: device, values: slotMap, label: "minirun.qwen4ggml.slot_map")
            encoder.setBuffer(slotMapBuf, offset: 0, index: index)
        }
    }

    private func encodeExpertIndexedMatvec(
        encoder: MTLComputeCommandEncoder,
        projection: ExpertBundleContainer.GGMLProjectionLayout,
        buffer: MTLBuffer,
        expertStrideBytes: Int,
        slotIndices: MTLBuffer,
        slotIndicesByteOffset: Int = 0,
        input: MTLBuffer,
        inputBaseOffset: Int,
        inputExpertStrideBytes: Int,
        output: MTLBuffer,
        outputBaseOffset: Int = 0,
        outputExpertStrideBytes: Int,
        expertCount: Int,
        inputGroupSize: Int = 1
    ) throws {
        if projection.ggmlType == .bf16 || projection.ggmlType == .f32 {
            let flags: UInt32 = projection.ggmlType == .bf16 ? 2 : 0
            var p: IndexedDenseParamsTuple = (
                UInt64(projection.offsetInBundle),
                UInt64(expertStrideBytes),
                UInt64(inputBaseOffset),
                UInt64(inputExpertStrideBytes),
                UInt64(outputBaseOffset),
                UInt64(outputExpertStrideBytes),
                UInt32(projection.rows),
                UInt32(projection.cols),
                UInt32(expertCount),
                flags,
                UInt32(inputGroupSize),
                0
            )
            encoder.setComputePipelineState(
                inputGroupSize > 1 ? pipelines.linearDenseIndexedGrouped : pipelines.linearDenseIndexed)
            encoder.setBuffer(buffer, offset: 0, index: 0)
            encoder.setBuffer(input, offset: 0, index: 1)
            encoder.setBuffer(output, offset: 0, index: 2)
            encoder.setBytes(&p, length: MemoryLayout<IndexedDenseParamsTuple>.stride, index: 3)
            encoder.setBuffer(slotIndices, offset: slotIndicesByteOffset, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: (projection.rows + 3) / 4, height: expertCount, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
        } else {
            try quantKernels.encodeIndexedMatvec(
                encoder: encoder,
                type: projection.ggmlType,
                weights: buffer,
                weightBaseOffset: projection.offsetInBundle,
                expertStrideBytes: expertStrideBytes,
                slotIndices: slotIndices,
                slotIndicesByteOffset: slotIndicesByteOffset,
                input: input,
                inputBaseOffset: inputBaseOffset,
                inputExpertStrideBytes: inputExpertStrideBytes,
                output: output,
                outputBaseOffset: outputBaseOffset,
                outputExpertStrideBytes: outputExpertStrideBytes,
                rows: projection.rows,
                cols: projection.cols,
                expertCount: expertCount,
                inputGroupSize: inputGroupSize,
                inputType: .f32,
                outputType: .f32,
                accumulate: false)
        }
    }

    // MARK: - Per-Operator Encode Helpers

    private func encodeEmbeddingToHC(
        encoder: MTLComputeCommandEncoder,
        tokens T: Int
    ) throws {
        let c = config
        let embType = container.embeddingType
        if embType == .bf16 || embType == .f32 {
            var p: EmbedToHCParamsTuple = (
                0, UInt32(T), UInt32(c.hiddenSize), UInt32(c.hyperConnectionCount),
                embType == .bf16 ? 1 : 0, 0, 0
            )
            encoder.setComputePipelineState(pipelines.embedToHC)
            encoder.setBuffer(activeWorkspace.embStaging, offset: 0, index: 0)
            encoder.setBuffer(activeWorkspace.hidden, offset: 0, index: 1)
            encoder.setBytes(&p, length: MemoryLayout<EmbedToHCParamsTuple>.stride, index: 2)
            dispatch1D(encoder: encoder, count: T * c.streamWidth)
        } else {
            let seqIdx = try Self.makeUInt32Buffer(
                device: device, values: (0..<UInt32(T)).map { $0 },
                label: "minirun.qwen4ggml.emb_idx")
            try quantKernels.encodeGatherRows(
                encoder: encoder,
                type: embType,
                table: activeWorkspace.embStaging,
                rowIndices: seqIdx,
                output: activeWorkspace.hcMixed,
                numRows: T,
                cols: c.hiddenSize,
                outputType: .f32)
            barrier(encoder)
            var p: EmbedToHCParamsTuple = (
                0, UInt32(T), UInt32(c.hiddenSize), UInt32(c.hyperConnectionCount), 0, 0, 0
            )
            encoder.setComputePipelineState(pipelines.embedToHC)
            encoder.setBuffer(activeWorkspace.hcMixed, offset: 0, index: 0)
            encoder.setBuffer(activeWorkspace.hidden, offset: 0, index: 1)
            encoder.setBytes(&p, length: MemoryLayout<EmbedToHCParamsTuple>.stride, index: 2)
            dispatch1D(encoder: encoder, count: T * c.streamWidth)
        }
        barrier(encoder)
    }

    private func encodeHCMixer(
        encoder: MTLComputeCommandEncoder,
        weights: HCMixerWeights,
        tokens T: Int,
        hasInject: Bool,
        inputByteOffset: Int = 0,
        useExactMatvec: Bool = false
    ) throws {
        let c = config
        let D = c.hiddenSize
        let S = c.hyperConnectionCount
        let L = c.hyperConnectionLowRank
        let normOffset: Float = behaviour.normConvention == .offsetOne ? 1.0 : 0.0

        encodeRMSNorm(
            encoder: encoder,
            input: activeWorkspace.hidden,
            inputByteOffset: inputByteOffset,
            weight: weights.norm,
            output: activeWorkspace.hcNormed,
            numRows: T * S,
            numGroups: S,
            groupSize: D,
            sharedWeight: false,
            eps: c.rmsNormEpsilon,
            weightOffset: normOffset)

        barrier(encoder)

        if hasInject, let downInject = weights.downInject {
            try encodeLinear(
                encoder: encoder, weight: downInject,
                input: activeWorkspace.hcNormed, output: activeWorkspace.hcProj,
                batchSize: T, useExactMatvec: useExactMatvec)

            barrier(encoder)

            // Fused hcScaleSiLU + hcExtractInject in a single 1D dispatch (0 bit diffs).
            var fusedP: HCParamsTuple = (
                UInt32(T), UInt32(D), UInt32(S), UInt32(L), UInt32(L + S), 0, 0, 0
            )
            encoder.setComputePipelineState(pipelines.hcScaleSiLUInject)
            encoder.setBuffer(activeWorkspace.hcProj, offset: 0, index: 0)
            encoder.setBuffer(activeWorkspace.hcLowRank, offset: 0, index: 1)
            encoder.setBuffer(activeWorkspace.hcInject, offset: 0, index: 2)
            encoder.setBytes(&fusedP, length: MemoryLayout<HCParamsTuple>.stride, index: 3)
            dispatch1D(encoder: encoder, count: T * (L + S))

            barrier(encoder)

            try encodeLinear(
                encoder: encoder, weight: weights.up,
                input: activeWorkspace.hcLowRank, output: activeWorkspace.hcGate,
                batchSize: T, useExactMatvec: useExactMatvec)

            barrier(encoder)

            var mixP: HCParamsTuple = (UInt32(T), UInt32(D), UInt32(S), UInt32(L), 0, 0, 0, 0)
            encoder.setComputePipelineState(pipelines.hcMixMean)
            encoder.setBuffer(activeWorkspace.hcNormed, offset: 0, index: 0)
            encoder.setBuffer(activeWorkspace.hcGate, offset: 0, index: 1)
            encoder.setBuffer(activeWorkspace.hcMixed, offset: 0, index: 2)
            encoder.setBytes(&mixP, length: MemoryLayout<HCParamsTuple>.stride, index: 3)
            dispatch1D(encoder: encoder, count: T * D)

            barrier(encoder)
        } else {
            guard let down = weights.down else {
                throw Qwen4GGMLPassError.configuration("HC mixer missing down projection")
            }
            try encodeLinear(
                encoder: encoder, weight: down,
                input: activeWorkspace.hcNormed, output: activeWorkspace.hcProj,
                batchSize: T, useExactMatvec: useExactMatvec)

            barrier(encoder)

            var siluP: HCParamsTuple = (
                UInt32(T), UInt32(D), UInt32(S), UInt32(L), UInt32(L), 0, 0, 0
            )
            encoder.setComputePipelineState(pipelines.hcScaleSiLU)
            encoder.setBuffer(activeWorkspace.hcProj, offset: 0, index: 0)
            encoder.setBuffer(activeWorkspace.hcLowRank, offset: 0, index: 1)
            encoder.setBytes(&siluP, length: MemoryLayout<HCParamsTuple>.stride, index: 2)
            dispatch1D(encoder: encoder, count: T * L)

            // Closes RAW on hcLowRank and WAR on hcProj before optional `inject` reuses hcProj.
            barrier(encoder)

            // up (hcLowRank -> hcGate) || optional inject (hcNormed -> hcProj) in parallel.
            try encodeLinear(
                encoder: encoder, weight: weights.up,
                input: activeWorkspace.hcLowRank, output: activeWorkspace.hcGate,
                batchSize: T, useExactMatvec: useExactMatvec)
            let runSeparateInject = hasInject && weights.inject != nil
            if let injW = weights.inject, hasInject {
                try encodeLinear(
                    encoder: encoder, weight: injW,
                    input: activeWorkspace.hcNormed, output: activeWorkspace.hcProj,
                    batchSize: T, useExactMatvec: useExactMatvec)
            }

            barrier(encoder)

            // hcMixMean (hcNormed, hcGate -> hcMixed) || optional hcExtractInject (hcProj -> hcInject) in parallel.
            var mixP: HCParamsTuple = (UInt32(T), UInt32(D), UInt32(S), UInt32(L), 0, 0, 0, 0)
            encoder.setComputePipelineState(pipelines.hcMixMean)
            encoder.setBuffer(activeWorkspace.hcNormed, offset: 0, index: 0)
            encoder.setBuffer(activeWorkspace.hcGate, offset: 0, index: 1)
            encoder.setBuffer(activeWorkspace.hcMixed, offset: 0, index: 2)
            encoder.setBytes(&mixP, length: MemoryLayout<HCParamsTuple>.stride, index: 3)
            dispatch1D(encoder: encoder, count: T * D)

            if runSeparateInject {
                var injP: HCParamsTuple = (
                    UInt32(T), UInt32(D), UInt32(S), UInt32(L), UInt32(S), 0, 0, 0
                )
                encoder.setComputePipelineState(pipelines.hcExtractInject)
                encoder.setBuffer(activeWorkspace.hcProj, offset: 0, index: 0)
                encoder.setBuffer(activeWorkspace.hcInject, offset: 0, index: 1)
                encoder.setBytes(&injP, length: MemoryLayout<HCParamsTuple>.stride, index: 2)
                dispatch1D(encoder: encoder, count: T * S)
            }

            barrier(encoder)
        }
    }

    private func encodeHCCombine(encoder: MTLComputeCommandEncoder, tokens T: Int) {
        let c = config
        var p: HCParamsTuple = (
            UInt32(T), UInt32(c.hiddenSize), UInt32(c.hyperConnectionCount),
            UInt32(c.hyperConnectionLowRank), 0, 0, 0, 0
        )
        encoder.setComputePipelineState(pipelines.hcCombine)
        encoder.setBuffer(activeWorkspace.hidden, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.branchOut, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.hcInject, offset: 0, index: 2)
        encoder.setBytes(&p, length: MemoryLayout<HCParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: T * c.streamWidth)
        barrier(encoder)
    }

    private func encodeGDN(
        encoder: MTLComputeCommandEncoder,
        weights: GDNWeights,
        state: GDNLayerState,
        tokens T: Int,
        useExactMatvec: Bool = false,
        saveForRollback: GDNLayerRollback? = nil
    ) throws {
        let c = config
        let Hk = c.linearKeyHeadCount
        let Hv = c.linearValueHeadCount
        let Dk = c.linearKeyHeadDimension
        let Dv = c.linearValueHeadDimension
        let convChannels = 2 * Hk * Dk + Hv * Dv
        let valDim = Hv * Dv
        let K = c.linearConvolutionKernel
        let eps = c.rmsNormEpsilon

        // Stage 1: QKV + Z + Beta + Alpha projections ALL in parallel (all read hcMixed, write disjoint buffers).
        let zBuf: MTLBuffer
        let qkvStride: Int
        let zOffset: Int
        if let merged = weights.qkvGate {
            try encodeLinear(
                encoder: encoder, weight: merged,
                input: activeWorkspace.hcMixed, output: activeWorkspace.gdnQKVGate,
                batchSize: T, useExactMatvec: useExactMatvec)
            zBuf = activeWorkspace.gdnQKVGate
            qkvStride = convChannels + valDim
            zOffset = convChannels
        } else {
            try encodeLinear(
                encoder: encoder, weight: weights.qkv!,
                input: activeWorkspace.hcMixed, output: activeWorkspace.gdnQKVGate,
                batchSize: T, useExactMatvec: useExactMatvec)
            try encodeLinear(
                encoder: encoder, weight: weights.gate!,
                input: activeWorkspace.hcMixed, output: activeWorkspace.gdnZSeparate,
                batchSize: T, useExactMatvec: useExactMatvec)
            zBuf = activeWorkspace.gdnZSeparate
            qkvStride = convChannels
            zOffset = 0
        }

        let alphaBuf: MTLBuffer
        let baStride: Int
        let alphaOffset: Int
        if let mergedBA = weights.betaAlpha {
            try encodeLinear(
                encoder: encoder, weight: mergedBA,
                input: activeWorkspace.hcMixed, output: activeWorkspace.gdnBA,
                batchSize: T, useExactMatvec: useExactMatvec)
            alphaBuf = activeWorkspace.gdnBA
            baStride = 2 * Hv
            alphaOffset = Hv
        } else {
            try encodeLinear(
                encoder: encoder, weight: weights.beta!,
                input: activeWorkspace.hcMixed, output: activeWorkspace.gdnBA,
                batchSize: T, useExactMatvec: useExactMatvec)
            try encodeLinear(
                encoder: encoder, weight: weights.alpha!,
                input: activeWorkspace.hcMixed, output: activeWorkspace.gdnAlphaSeparate,
                batchSize: T, useExactMatvec: useExactMatvec)
            alphaBuf = activeWorkspace.gdnAlphaSeparate
            baStride = Hv
            alphaOffset = 0
        }

        barrier(encoder)

        // Stage 2: gdnGates (with fused rollback savedBeta/savedDecay) || gdnConvSiLU (with fused rollback savedQKV)!
        let gateFlags: UInt32 =
            (weights.ssmA.ggmlType == .bf16 ? 1 : 0)
            | (weights.dtBias.ggmlType == .bf16 ? 2 : 0)
            | (saveForRollback != nil ? 4 : 0)
        var gateP: GDNParamsTuple = (
            UInt64(weights.ssmA.byteOffset),
            UInt64(weights.dtBias.byteOffset),
            UInt32(T), UInt32(Hk), UInt32(Hv), UInt32(Dk), UInt32(Dv), UInt32(K),
            UInt32(baStride), UInt32(alphaOffset), gateFlags, eps
        )
        encoder.setComputePipelineState(pipelines.gdnGates)
        encoder.setBuffer(activeWorkspace.gdnBA, offset: 0, index: 0)
        encoder.setBuffer(alphaBuf, offset: 0, index: 1)
        encoder.setBuffer(weights.ssmA.buffer, offset: 0, index: 2)
        encoder.setBuffer(weights.dtBias.buffer, offset: 0, index: 3)
        encoder.setBuffer(activeWorkspace.gdnBeta, offset: 0, index: 4)
        encoder.setBuffer(activeWorkspace.gdnDecay, offset: 0, index: 5)
        encoder.setBytes(&gateP, length: MemoryLayout<GDNParamsTuple>.stride, index: 6)
        encoder.setBuffer(saveForRollback?.savedBeta ?? activeWorkspace.gdnBeta, offset: 0, index: 7)
        encoder.setBuffer(saveForRollback?.savedDecay ?? activeWorkspace.gdnDecay, offset: 0, index: 8)
        dispatch1D(encoder: encoder, count: T * Hv)

        let convFlags: UInt32 =
            (weights.conv1d.ggmlType == .bf16 ? 1 : 0)
            | (saveForRollback != nil ? 2 : 0)
        var convP: GDNParamsTuple = (
            UInt64(weights.conv1d.byteOffset), 0,
            UInt32(T), UInt32(Hk), UInt32(Hv), UInt32(Dk), UInt32(Dv), UInt32(K),
            UInt32(qkvStride), UInt32(zOffset),
            convFlags, eps
        )
        encoder.setComputePipelineState(pipelines.gdnConvSiLU)
        encoder.setBuffer(activeWorkspace.gdnQKVGate, offset: 0, index: 0)
        encoder.setBuffer(state.convIn, offset: 0, index: 1)
        encoder.setBuffer(state.convOut, offset: 0, index: 2)
        encoder.setBuffer(weights.conv1d.buffer, offset: 0, index: 3)
        encoder.setBuffer(activeWorkspace.gdnConvOut, offset: 0, index: 4)
        encoder.setBytes(&convP, length: MemoryLayout<GDNParamsTuple>.stride, index: 5)
        encoder.setBuffer(saveForRollback?.savedQKV ?? activeWorkspace.gdnConvOut, offset: 0, index: 6)
        dispatch1D(encoder: encoder, count: convChannels)

        barrier(encoder)

        // Stage 3: gdnL2NormQK
        encoder.setComputePipelineState(
            Dk <= 128 ? pipelines.gdnL2NormQK128 : pipelines.gdnL2NormQK)
        encoder.setBuffer(activeWorkspace.gdnConvOut, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.gdnQNorm, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.gdnKNorm, offset: 0, index: 2)
        encoder.setBytes(&convP, length: MemoryLayout<GDNParamsTuple>.stride, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: T * Hk, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Dk <= 128 ? 128 : 256, height: 1, depth: 1))

        barrier(encoder)

        // Stage 4: Delta-rule recurrence (GGUF tiled V-head mapping: hk = hv % Hk).
        encoder.setComputePipelineState(
            Dk == 128 ? pipelines.gdnRecurrenceDk128 : pipelines.gdnRecurrence)
        encoder.setBuffer(activeWorkspace.gdnQNorm, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.gdnKNorm, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.gdnConvOut, offset: 0, index: 2)
        encoder.setBuffer(activeWorkspace.gdnBeta, offset: 0, index: 3)
        encoder.setBuffer(activeWorkspace.gdnDecay, offset: 0, index: 4)
        encoder.setBuffer(state.recurrent, offset: 0, index: 5)
        encoder.setBuffer(activeWorkspace.gdnCoreOut, offset: 0, index: 6)
        encoder.setBytes(&convP, length: MemoryLayout<GDNParamsTuple>.stride, index: 7)
        encoder.dispatchThreadgroups(
            MTLSize(width: (Dv + 3) / 4, height: Hv, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))

        barrier(encoder)

        // Stage 5: Gated RMSNorm (plain ssm_norm, SIGMOID gate per qwen4exp.cpp:765).
        var normP: GDNParamsTuple = (
            UInt64(weights.ssmNorm.byteOffset), 0,
            UInt32(T), UInt32(Hk), UInt32(Hv), UInt32(Dk), UInt32(Dv), UInt32(K),
            UInt32(weights.qkvGate != nil ? qkvStride : valDim),
            UInt32(zOffset),
            weights.ssmNorm.ggmlType == .bf16 ? 1 : 0, eps
        )
        encoder.setComputePipelineState(
            Dv <= 128 ? pipelines.gdnGatedRMSNorm128 : pipelines.gdnGatedRMSNorm)
        encoder.setBuffer(activeWorkspace.gdnCoreOut, offset: 0, index: 0)
        encoder.setBuffer(zBuf, offset: 0, index: 1)
        encoder.setBuffer(weights.ssmNorm.buffer, offset: 0, index: 2)
        encoder.setBuffer(activeWorkspace.gdnNormOut, offset: 0, index: 3)
        encoder.setBytes(&normP, length: MemoryLayout<GDNParamsTuple>.stride, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: T * Hv, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Dv <= 128 ? 128 : 256, height: 1, depth: 1))

        barrier(encoder)

        // Stage 6: Output projection -> activeWorkspace.branchOut.
        try encodeLinear(
            encoder: encoder, weight: weights.ssmOut,
            input: activeWorkspace.gdnNormOut, output: activeWorkspace.branchOut,
            batchSize: T, useExactMatvec: useExactMatvec)

        barrier(encoder)
    }

    private func encodeSharedExpert(
        encoder: MTLComputeCommandEncoder,
        moe: MoEWeights,
        tokens T: Int,
        useExactMatvec: Bool = false,
        applySharedGateScale: Bool = true
    ) throws {
        let c = config
        let D = c.hiddenSize
        let sharedInter = c.sharedExpertIntermediateSize

        // Stage 1: sharedGate || sharedUp || sharedGateInp in parallel.
        try encodeLinear(
            encoder: encoder, weight: moe.sharedGate,
            input: activeWorkspace.hcMixed, output: activeWorkspace.sharedGate,
            batchSize: T, useExactMatvec: useExactMatvec)
        try encodeLinear(
            encoder: encoder, weight: moe.sharedUp,
            input: activeWorkspace.hcMixed, output: activeWorkspace.sharedUp,
            batchSize: T, useExactMatvec: useExactMatvec)
        try encodeLinear(
            encoder: encoder, weight: moe.sharedGateInp,
            input: activeWorkspace.hcMixed, output: activeWorkspace.sharedScalarGate,
            batchSize: T, useExactMatvec: useExactMatvec)

        barrier(encoder)

        var swigluP: MoEParamsTuple = (UInt32(T * sharedInter), UInt32(sharedInter), 0, 1.0, 0, 0)
        encoder.setComputePipelineState(pipelines.siluMul)
        encoder.setBuffer(activeWorkspace.sharedGate, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.sharedUp, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.sharedMid, offset: 0, index: 2)
        encoder.setBytes(&swigluP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: T * sharedInter)

        barrier(encoder)

        try encodeLinear(
            encoder: encoder, weight: moe.sharedDown,
            input: activeWorkspace.sharedMid, output: activeWorkspace.sharedDown,
            batchSize: T, useExactMatvec: useExactMatvec)

        if applySharedGateScale {
            barrier(encoder)

            // Writes gated shared expert output into activeWorkspace.branchOut (routed experts accumulate onto it).
            var gateP: MoEParamsTuple = (UInt32(T * D), UInt32(D), 0, 1.0, 0, 0)
            encoder.setComputePipelineState(pipelines.sharedGateScale)
            encoder.setBuffer(activeWorkspace.sharedDown, offset: 0, index: 0)
            encoder.setBuffer(activeWorkspace.sharedScalarGate, offset: 0, index: 1)
            encoder.setBuffer(activeWorkspace.branchOut, offset: 0, index: 2)
            encoder.setBytes(&gateP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
            dispatch1D(encoder: encoder, count: T * D)
        }
    }

    private func encodeRouterAndSharedExpert(
        encoder: MTLComputeCommandEncoder,
        moe: MoEWeights,
        tokens T: Int,
        useExactMatvec: Bool = false,
        includeSharedExpert: Bool = true,
        applySharedGateScale: Bool = true,
        routeTopKTarget: (slots: MTLBuffer?, weights: MTLBuffer?, rowCount: Int)? = nil
    ) throws {
        let c = config
        let D = c.hiddenSize
        let sharedInter = c.sharedExpertIntermediateSize

        if !includeSharedExpert {
            try encodeLinear(
                encoder: encoder, weight: moe.router,
                input: activeWorkspace.hcMixed, output: activeWorkspace.routerLogits,
                batchSize: T, useExactMatvec: useExactMatvec)
            if let target = routeTopKTarget {
                barrier(encoder)
                encodeRouteTopK(
                    encoder: encoder,
                    logitsByteOffset: 0,
                    outSlots: target.slots,
                    outSlotsByteOffset: 0,
                    outWeights: target.weights,
                    outWeightsByteOffset: 0,
                    rowCount: target.rowCount)
            }
            return
        }

        // Phase 1 (4 in parallel): router || sharedGate || sharedUp || sharedGateInp.
        try encodeLinear(
            encoder: encoder, weight: moe.router,
            input: activeWorkspace.hcMixed, output: activeWorkspace.routerLogits,
            batchSize: T, useExactMatvec: useExactMatvec)
        try encodeLinear(
            encoder: encoder, weight: moe.sharedGate,
            input: activeWorkspace.hcMixed, output: activeWorkspace.sharedGate,
            batchSize: T, useExactMatvec: useExactMatvec)
        try encodeLinear(
            encoder: encoder, weight: moe.sharedUp,
            input: activeWorkspace.hcMixed, output: activeWorkspace.sharedUp,
            batchSize: T, useExactMatvec: useExactMatvec)
        try encodeLinear(
            encoder: encoder, weight: moe.sharedGateInp,
            input: activeWorkspace.hcMixed, output: activeWorkspace.sharedScalarGate,
            batchSize: T, useExactMatvec: useExactMatvec)

        barrier(encoder)

        // Phase 2: batched routeTopK || shared siluMul in parallel.
        if let target = routeTopKTarget {
            encodeRouteTopK(
                encoder: encoder,
                logitsByteOffset: 0,
                outSlots: target.slots,
                outSlotsByteOffset: 0,
                outWeights: target.weights,
                outWeightsByteOffset: 0,
                rowCount: target.rowCount)
        }
        var swigluP: MoEParamsTuple = (UInt32(T * sharedInter), UInt32(sharedInter), 0, 1.0, 0, 0)
        encoder.setComputePipelineState(pipelines.siluMul)
        encoder.setBuffer(activeWorkspace.sharedGate, offset: 0, index: 0)
        encoder.setBuffer(activeWorkspace.sharedUp, offset: 0, index: 1)
        encoder.setBuffer(activeWorkspace.sharedMid, offset: 0, index: 2)
        encoder.setBytes(&swigluP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
        dispatch1D(encoder: encoder, count: T * sharedInter)

        barrier(encoder)

        try encodeLinear(
            encoder: encoder, weight: moe.sharedDown,
            input: activeWorkspace.sharedMid, output: activeWorkspace.sharedDown,
            batchSize: T, useExactMatvec: useExactMatvec)

        if applySharedGateScale {
            barrier(encoder)

            var gateP: MoEParamsTuple = (UInt32(T * D), UInt32(D), 0, 1.0, 0, 0)
            encoder.setComputePipelineState(pipelines.sharedGateScale)
            encoder.setBuffer(activeWorkspace.sharedDown, offset: 0, index: 0)
            encoder.setBuffer(activeWorkspace.sharedScalarGate, offset: 0, index: 1)
            encoder.setBuffer(activeWorkspace.branchOut, offset: 0, index: 2)
            encoder.setBytes(&gateP, length: MemoryLayout<MoEParamsTuple>.stride, index: 3)
            dispatch1D(encoder: encoder, count: T * D)
        }
    }

    private func encodeCopyStrided(
        encoder: MTLComputeCommandEncoder,
        src: MTLBuffer,
        dst: MTLBuffer,
        rows: Int,
        cols: Int,
        srcStride: Int,
        dstStride: Int,
        srcOffset: Int = 0,
        dstOffset: Int = 0
    ) {
        let total = rows * cols
        guard total > 0 else { return }
        var p: CopyStridedParamsTuple = (
            UInt32(rows), UInt32(cols),
            UInt32(srcStride), UInt32(dstStride),
            UInt32(srcOffset), UInt32(dstOffset)
        )
        encoder.setComputePipelineState(pipelines.copyStridedF32)
        encoder.setBuffer(src, offset: 0, index: 0)
        encoder.setBuffer(dst, offset: 0, index: 1)
        encoder.setBytes(&p, length: MemoryLayout<CopyStridedParamsTuple>.stride, index: 2)
        dispatch1D(encoder: encoder, count: total)
    }

    private func encodeRMSNorm(
        encoder: MTLComputeCommandEncoder,
        input: MTLBuffer,
        inputByteOffset: Int = 0,
        weight: GGMLTensorBuffer,
        output: MTLBuffer,
        numRows: Int,
        numGroups: Int,
        groupSize: Int,
        sharedWeight: Bool,
        eps: Float,
        weightOffset: Float
    ) {
        var p: RMSNormParamsTuple = (
            UInt64(weight.byteOffset),
            UInt32(numRows),
            UInt32(numGroups),
            UInt32(groupSize),
            weight.ggmlType == .bf16 ? 1 : 0,
            sharedWeight ? 1 : 0,
            eps,
            weightOffset,
            0
        )
        encoder.setComputePipelineState(pipelines.rmsNorm)
        encoder.setBuffer(input, offset: inputByteOffset, index: 0)
        encoder.setBuffer(weight.buffer, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBytes(&p, length: MemoryLayout<RMSNormParamsTuple>.stride, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: numRows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func encodeDenseLinearDispatch(
        encoder: MTLComputeCommandEncoder,
        weights: MTLBuffer,
        weightByteOffset: Int,
        input: MTLBuffer,
        inputByteOffset: Int,
        output: MTLBuffer,
        outputByteOffset: Int,
        rows: Int,
        cols: Int,
        batchSize: Int,
        isBF16: Bool,
        accumulate: Bool
    ) {
        let flags: UInt32 = (accumulate ? 1 : 0) | (isBF16 ? 2 : 0)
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
        let rowGroups = (rows + 3) / 4
        let multiRowPipeline: MTLComputePipelineState?
        if (cols & 3) == 0 {
            switch batchSize {
            case 2: multiRowPipeline = pipelines.linearDenseM2
            case 3: multiRowPipeline = pipelines.linearDenseM3
            case 4: multiRowPipeline = pipelines.linearDenseM4
            case 5: multiRowPipeline = pipelines.linearDenseM5
            default: multiRowPipeline = nil
            }
        } else {
            multiRowPipeline = nil
        }

        if let mr = multiRowPipeline {
            encoder.setComputePipelineState(mr)
            encoder.setBuffer(weights, offset: 0, index: 0)
            encoder.setBuffer(input, offset: 0, index: 1)
            encoder.setBuffer(output, offset: 0, index: 2)
            encoder.setBytes(&p, length: MemoryLayout<DenseLinearParamsTuple>.stride, index: 3)
            encoder.dispatchThreadgroups(
                MTLSize(width: 1, height: rowGroups, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
        } else {
            encoder.setComputePipelineState(pipelines.linearDense)
            encoder.setBuffer(weights, offset: 0, index: 0)
            encoder.setBuffer(input, offset: 0, index: 1)
            encoder.setBuffer(output, offset: 0, index: 2)
            encoder.setBytes(&p, length: MemoryLayout<DenseLinearParamsTuple>.stride, index: 3)
            encoder.dispatchThreadgroups(
                MTLSize(width: batchSize, height: rowGroups, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
        }
    }

    private func encodeLinear(
        encoder: MTLComputeCommandEncoder,
        weight: GGMLTensorBuffer,
        input: MTLBuffer,
        inputByteOffset: Int = 0,
        output: MTLBuffer,
        outputByteOffset: Int = 0,
        batchSize: Int,
        accumulate: Bool = false,
        useExactMatvec: Bool = false
    ) throws {
        if weight.ggmlType == .bf16 || weight.ggmlType == .f32 {
            encodeDenseLinearDispatch(
                encoder: encoder,
                weights: weight.buffer,
                weightByteOffset: weight.byteOffset,
                input: input,
                inputByteOffset: inputByteOffset,
                output: output,
                outputByteOffset: outputByteOffset,
                rows: weight.rows,
                cols: weight.cols,
                batchSize: batchSize,
                isBF16: weight.ggmlType == .bf16,
                accumulate: accumulate)
        } else if batchSize == 1 || useExactMatvec {
            try quantKernels.encodeMatvec(
                encoder: encoder,
                type: weight.ggmlType,
                weights: weight.buffer,
                weightByteOffset: weight.byteOffset,
                input: input,
                inputByteOffset: inputByteOffset,
                output: output,
                outputByteOffset: outputByteOffset,
                batchSize: batchSize,
                rows: weight.rows,
                cols: weight.cols,
                inputType: .f32,
                outputType: .f32,
                accumulate: accumulate)
        } else {
            try quantKernels.encodeMatmul(
                encoder: encoder,
                type: weight.ggmlType,
                weights: weight.buffer,
                weightByteOffset: weight.byteOffset,
                input: input,
                inputByteOffset: inputByteOffset,
                output: output,
                outputByteOffset: outputByteOffset,
                batchSize: batchSize,
                rows: weight.rows,
                cols: weight.cols,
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
        if projection.ggmlType == .bf16 || projection.ggmlType == .f32 {
            let flags: UInt32 = projection.ggmlType == .bf16 ? 2 : 0
            var p: DenseLinearParamsTuple = (
                UInt64(weightByteOffset),
                UInt64(inputByteOffset),
                UInt64(outputByteOffset),
                UInt32(projection.rows),
                UInt32(projection.cols),
                1,
                flags,
                0, 0
            )
            encoder.setComputePipelineState(pipelines.linearDense)
            encoder.setBuffer(buffer, offset: 0, index: 0)
            encoder.setBuffer(input, offset: 0, index: 1)
            encoder.setBuffer(output, offset: 0, index: 2)
            encoder.setBytes(&p, length: MemoryLayout<DenseLinearParamsTuple>.stride, index: 3)
            encoder.dispatchThreadgroups(
                MTLSize(width: 1, height: (projection.rows + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
        } else {
            try quantKernels.encodeMatvec(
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
                inputType: .f32,
                outputType: .f32,
                accumulate: false)
        }
    }

    private func encodeHeadSlice(
        encoder: MTLComputeCommandEncoder,
        headWindow: GGMLHeadWindowBuffer,
        inputByteOffset: Int,
        output: MTLBuffer,
        outputByteOffset: Int,
        batchSize: Int,
        useExactMatvec: Bool = false
    ) throws {
        if headWindow.ggmlType == .bf16 || headWindow.ggmlType == .f32 {
            encodeDenseLinearDispatch(
                encoder: encoder,
                weights: headWindow.buffer,
                weightByteOffset: 0,
                input: activeWorkspace.hcMixed,
                inputByteOffset: inputByteOffset,
                output: output,
                outputByteOffset: outputByteOffset,
                rows: headWindow.rowCount,
                cols: headWindow.cols,
                batchSize: batchSize,
                isBF16: headWindow.ggmlType == .bf16,
                accumulate: false)
        } else if batchSize == 1 || useExactMatvec {
            try quantKernels.encodeMatvec(
                encoder: encoder,
                type: headWindow.ggmlType,
                weights: headWindow.buffer,
                weightByteOffset: 0,
                input: activeWorkspace.hcMixed,
                inputByteOffset: inputByteOffset,
                output: output,
                outputByteOffset: outputByteOffset,
                batchSize: batchSize,
                rows: headWindow.rowCount,
                cols: headWindow.cols,
                inputType: .f32,
                outputType: .f32,
                accumulate: false)
        } else {
            try quantKernels.encodeMatmul(
                encoder: encoder,
                type: headWindow.ggmlType,
                weights: headWindow.buffer,
                weightByteOffset: 0,
                input: activeWorkspace.hcMixed,
                inputByteOffset: inputByteOffset,
                output: output,
                outputByteOffset: outputByteOffset,
                batchSize: batchSize,
                rows: headWindow.rowCount,
                cols: headWindow.cols,
                inputType: .f32,
                outputType: .f32,
                accumulate: false)
        }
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

    private func encodeArgmaxTop2(
        encoder: MTLComputeCommandEncoder,
        logits: MTLBuffer,
        logitsByteOffset: Int,
        rows: Int,
        vocabSize: Int
    ) {
        guard rows > 0, vocabSize > 0, let partialBuf = argmaxPartialBuf, let resultBuf = argmaxResultBuf
        else { return }
        let stage1Groups = Swift.min(Self.argmaxStage1MaxGroups, Swift.max(1, (vocabSize + 255) / 256))
        var p: ArgmaxParamsTuple = (
            UInt64(logitsByteOffset),
            UInt32(vocabSize),
            UInt32(rows),
            UInt32(stage1Groups),
            0
        )
        encoder.setComputePipelineState(pipelines.argmaxTop2Stage1)
        encoder.setBuffer(logits, offset: 0, index: 0)
        encoder.setBuffer(partialBuf, offset: 0, index: 1)
        encoder.setBytes(&p, length: MemoryLayout<ArgmaxParamsTuple>.stride, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: stage1Groups, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        barrier(encoder)

        encoder.setComputePipelineState(pipelines.argmaxTop2Stage2)
        encoder.setBuffer(partialBuf, offset: 0, index: 0)
        encoder.setBuffer(resultBuf, offset: 0, index: 1)
        encoder.setBytes(&p, length: MemoryLayout<ArgmaxParamsTuple>.stride, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func readArgmaxResult(row: Int) -> (id: Int, top1: Float, top2: Float) {
        guard let resultBuf = argmaxResultBuf else { return (0, -.infinity, -.infinity) }
        return autoreleasepool { () -> (id: Int, top1: Float, top2: Float) in
            let base = resultBuf.contents().advanced(by: row * Self.argmaxResultByteStride)
            let idx = base.load(fromByteOffset: 0, as: UInt32.self)
            let v1 = base.load(fromByteOffset: 4, as: Float.self)
            let v2 = base.load(fromByteOffset: 8, as: Float.self)
            return (Int(idx), v1, v2)
        }
    }

    private func readArgmaxTop1AndMargin(row: Int, count: Int) -> (id: Int, margin: Float) {
        guard count > 0 else { return (0, 0) }
        let res = readArgmaxResult(row: row)
        if count < 2 || !res.top1.isFinite || !res.top2.isFinite {
            return (res.id, 0)
        }
        let diff = res.top1 - res.top2
        return (res.id, diff.isFinite ? diff : 0)
    }

    private static let machTimebase: (numer: UInt64, denom: UInt64) = {
        var info = mach_timebase_info_data_t()
        mach_timebase_info(&info)
        return (UInt64(Swift.max(1, info.numer)), UInt64(Swift.max(1, info.denom)))
    }()

    @inline(__always)
    private static func machTicks(forNanoseconds ns: UInt64) -> UInt64 {
        guard ns > 0 else { return 0 }
        let (numer, denom) = machTimebase
        let q = ns / numer
        let r = ns % numer
        return q &* denom &+ (r &* denom) / numer
    }

    @inline(__always)
    private static func nanoseconds(forMachTicks ticks: UInt64) -> UInt64 {
        guard ticks > 0 else { return 0 }
        let (numer, denom) = machTimebase
        let q = ticks / denom
        let r = ticks % denom
        return q &* numer &+ (r &* numer) / denom
    }

    private static func sleepNanoseconds(_ ns: UInt64) {
        guard ns > 0 else { return }
        var req = timespec(
            tv_sec: Int(ns / 1_000_000_000),
            tv_nsec: Int(ns % 1_000_000_000))
        var rem = timespec()
        while nanosleep(&req, &rem) == -1 && errno == EINTR {
            req = rem
        }
    }

    private final class RouterWake: @unchecked Sendable {
        private let lock = NSLock()
        private var woken = false
        private var waiting = false
        private var semaphore: DispatchSemaphore?

        func wake() {
            lock.lock()
            woken = true
            let sem = waiting ? semaphore : nil
            waiting = false
            lock.unlock()
            sem?.signal()
        }

        func wait() {
            lock.lock()
            if woken {
                lock.unlock()
                return
            }
            let sem = DispatchSemaphore(value: 0)
            semaphore = sem
            waiting = true
            lock.unlock()
            sem.wait()
        }
    }

    /// Commits `commandBuffer` and waits for `event` to reach `signalValue`.
    ///
    /// - When `pollsRouterSignal == true` and no gap-filler segment precedes the CB (macOS),
    ///   spins directly on `event.signaledValue` without arming `MTLSharedEventListener`
    ///   or `DispatchSemaphore`.
    /// - When `pollsRouterSignal == false` and no gap-filler segment precedes the CB
    ///   (iOS / iPadOS default), uses adaptive predictive sleep-then-poll keyed by
    ///   `predictorBucket`: sleeps via `nanosleep` through ~80% of the predicted `enc1`
    ///   duration at 0% CPU (leaving a `200–400 µs` lead margin), then catches `routerEvent`
    ///   in a bounded user-space poll (`500–800 µs`) before lazily arming
    ///   `MTLSharedEventListener` + `DispatchSemaphore` on slow outliers.
    /// - Always registers `commandBuffer.addCompletedHandler` before `commit()` whenever
    ///   the sleep fallback is reachable so a GPU fault or missing `encodeSignalEvent`
    ///   wakes the CPU cleanly instead of deadlocking.
    private func commitAndWaitForRouterSignal(
        commandBuffer: MTLCommandBuffer,
        event: MTLSharedEvent,
        signalValue: UInt64,
        predictorBucket: Int = 0
    ) throws {
        let canSleep = !configuration.pollsRouterSignal || gapFiller != nil
        let wake: RouterWake?
        if canSleep {
            let w = RouterWake()
            commandBuffer.addCompletedHandler { (_: MTLCommandBuffer) -> Void in
                w.wake()
            }
            wake = w
        } else {
            wake = nil
        }

        lastForwardCommandBufferCount += 1
        let commitTicks: UInt64 = configuration.pollsRouterSignal ? 0 : mach_continuous_time()
        let hasSegment = commit(commandBuffer)
        let polls = configuration.pollsRouterSignal && !hasSegment
        if polls {
            routerWaits.polled += 1
            // Ends with the command buffer too, so a missing signal cannot hold the thread.
            while event.signaledValue < signalValue,
                commandBuffer.status != .completed, commandBuffer.status != .error
            {}
        } else if !hasSegment {
            let bucket = Swift.max(0, Swift.min(predictorBucket, routerWaitEstimateNs.count - 1))
            if boundedRouterPollNanosecondsForTesting == 0 {
                routerWaits.asleep += 1
                let w = wake!
                event.notify(routerEventListener, atValue: signalValue) { (_: MTLSharedEvent, _: UInt64) -> Void in
                    w.wake()
                }
                if event.signaledValue < signalValue,
                    commandBuffer.status != .completed, commandBuffer.status != .error
                {
                    w.wait()
                }
            } else {
                let estimateNs = routerWaitEstimateNs[bucket]
                let sleepNs: UInt64
                let pollBudgetNs: UInt64
                if estimateNs == 0 {
                    sleepNs = 0
                    pollBudgetNs =
                        boundedRouterPollNanosecondsForTesting ?? Self.defaultInitialRouterPollNanoseconds
                } else {
                    let leadMarginNs = Swift.min(400_000, Swift.max(200_000, estimateNs / 5))
                    sleepNs = estimateNs > leadMarginNs
                        ? Swift.min(Self.maxRouterWaitEstimateNanoseconds, estimateNs - leadMarginNs)
                        : 0
                    pollBudgetNs =
                        boundedRouterPollNanosecondsForTesting ?? Swift.max(500_000, leadMarginNs * 2)
                }

                if sleepNs > 0,
                    event.signaledValue < signalValue,
                    commandBuffer.status != .completed,
                    commandBuffer.status != .error
                {
                    Self.sleepNanoseconds(sleepNs)
                }

                let pollBudgetTicks = Self.machTicks(forNanoseconds: pollBudgetNs)
                let pollStartTicks = mach_continuous_time()
                var hitInBoundedPoll = false
                var pollsAfterSleep = 0
                while true {
                    if event.signaledValue >= signalValue
                        || commandBuffer.status == .completed
                        || commandBuffer.status == .error
                    {
                        hitInBoundedPoll = true
                        break
                    }
                    pollsAfterSleep += 1
                    if pollBudgetTicks == 0
                        || (mach_continuous_time() &- pollStartTicks) >= pollBudgetTicks
                    {
                        break
                    }
                }
                if hitInBoundedPoll {
                    routerWaits.boundedPolled += 1
                    if event.signaledValue >= signalValue {
                        let observedNs = Swift.min(
                            Self.maxRouterWaitEstimateNanoseconds,
                            Self.nanoseconds(forMachTicks: mach_continuous_time() &- commitTicks))
                        if sleepNs > 0 && pollsAfterSleep == 0 {
                            // `nanosleep` woke after the signal already landed; back off the
                            // estimate gently (<= 12.5% / 250 µs) so the next layer wakes before
                            // `routerEvent` fires without undershooting the poll window.
                            let backoff = Swift.min(estimateNs / 8, 250_000)
                            routerWaitEstimateNs[bucket] = Swift.max(1, estimateNs &- backoff)
                        } else if estimateNs == 0 {
                            routerWaitEstimateNs[bucket] = Swift.max(1, observedNs)
                        } else if observedNs < estimateNs {
                            routerWaitEstimateNs[bucket] = Swift.max(
                                1, (estimateNs * 3 + observedNs * 5) / 8)
                        } else {
                            routerWaitEstimateNs[bucket] = Swift.max(
                                1, (estimateNs * 3 + observedNs) / 4)
                        }
                    }
                } else {
                    routerWaits.asleep += 1
                    let w = wake!
                    event.notify(routerEventListener, atValue: signalValue) { (_: MTLSharedEvent, _: UInt64) -> Void in
                        w.wake()
                    }
                    if event.signaledValue < signalValue,
                        commandBuffer.status != .completed, commandBuffer.status != .error
                    {
                        w.wait()
                    }
                    if event.signaledValue >= signalValue {
                        let observedNs = Swift.min(
                            Self.maxRouterWaitEstimateNanoseconds,
                            Self.nanoseconds(forMachTicks: mach_continuous_time() &- commitTicks))
                        let adjusted = observedNs > 100_000 ? (observedNs - 100_000) : observedNs
                        if estimateNs == 0 {
                            routerWaitEstimateNs[bucket] = Swift.max(1, adjusted)
                        } else {
                            routerWaitEstimateNs[bucket] = Swift.max(
                                1, (estimateNs * 3 + adjusted) / 4)
                        }
                    }
                }
            }
        } else {
            routerWaits.asleep += 1
            let w = wake!
            event.notify(routerEventListener, atValue: signalValue) { (_: MTLSharedEvent, _: UInt64) -> Void in
                w.wake()
            }
            if event.signaledValue < signalValue,
                commandBuffer.status != .completed, commandBuffer.status != .error
            {
                w.wait()
            }
        }

        if let err = commandBuffer.error {
            commandBuffer.waitUntilCompleted()
            if event.signaledValue < signalValue {
                event.signaledValue = signalValue
            }
            throw Qwen4GGMLPassError.commandBufferFailed(err.localizedDescription)
        }
        if commandBuffer.status == .error {
            commandBuffer.waitUntilCompleted()
            if event.signaledValue < signalValue {
                event.signaledValue = signalValue
            }
            throw Qwen4GGMLPassError.commandBufferFailed(
                "Metal command buffer failed before router signal \(signalValue)")
        }
        if event.signaledValue < signalValue {
            commandBuffer.waitUntilCompleted()
            if event.signaledValue < signalValue {
                event.signaledValue = signalValue
            }
            if let err = commandBuffer.error {
                throw Qwen4GGMLPassError.commandBufferFailed(err.localizedDescription)
            }
            throw Qwen4GGMLPassError.commandBufferFailed(
                "Metal command buffer completed without signaling router event \(signalValue)")
        }
    }

    /// Internal test seam verifying mid-CB router signaling fault safety and realistic
    /// delayed `enc1` latency handling (simulating 1–10 ms GPU `enc1` work via a gated
    /// `MTLSharedEvent` before `encodeSignalEvent`).
    internal func runRouterSignalWaitForTesting(
        encodeSignal: Bool,
        delayMicroseconds: Int = 0,
        predictorBucket: Int = 1
    ) throws {
        guard !isShutDown, let event = routerEvent else {
            throw Qwen4GGMLPassError.shutDown
        }
        guard let cmd = qwen4Runtime.queue.makeCommandBuffer() else {
            throw Qwen4GGMLPassError.commandBufferFailed("could not create test MTLCommandBuffer")
        }
        var delayGate: MTLSharedEvent?
        if delayMicroseconds > 0 {
            guard let gate = device.makeSharedEvent() else {
                throw Qwen4GGMLPassError.commandBufferFailed("could not create test delay MTLSharedEvent")
            }
            cmd.encodeWaitForEvent(gate, value: 1)
            delayGate = gate
        }
        routerEventValue &+= 1
        let sigVal = routerEventValue
        if encodeSignal {
            cmd.encodeSignalEvent(event, value: sigVal)
        }
        if let gate = delayGate {
            let delayNs = UInt64(delayMicroseconds) * 1_000
            DispatchQueue.global(qos: .userInteractive).async {
                Self.sleepNanoseconds(delayNs)
                gate.signaledValue = 1
            }
        }
        try commitAndWaitForRouterSignal(
            commandBuffer: cmd, event: event, signalValue: sigVal,
            predictorBucket: predictorBucket)
        cmd.waitUntilCompleted()
    }

    private func makeComputeEncoder(
        on cmd: MTLCommandBuffer,
        label: String = "MTLComputeCommandEncoder"
    ) throws -> MTLComputeCommandEncoder {
        let encoder = configuration.enableConcurrentEncoder
            ? cmd.makeComputeCommandEncoder(dispatchType: .concurrent)
            : cmd.makeComputeCommandEncoder()
        guard let encoder else {
            throw Qwen4GGMLPassError.commandBufferFailed("could not create \(label)")
        }
        gapFiller?.markStart(in: encoder)
        return encoder
    }

    @inline(__always)
    private func barrier(_ encoder: MTLComputeCommandEncoder) {
        if configuration.enableConcurrentEncoder {
            encoder.memoryBarrier(scope: .buffers)
        }
    }

    private func runPass(
        onCommit: ((MTLCommandBuffer) -> Void)? = nil,
        _ encode: (MTLComputeCommandEncoder) throws -> Void
    ) throws {
        try autoreleasepool { () throws -> Void in
            guard let cmd = qwen4Runtime.queue.makeCommandBuffer() else {
                throw Qwen4GGMLPassError.commandBufferFailed("could not create MTLCommandBuffer")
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
            commit(cmd)
            cmd.waitUntilCompleted()
            if let err = cmd.error {
                throw Qwen4GGMLPassError.commandBufferFailed(err.localizedDescription)
            }
        }
    }

    private func ensureQSACapacity(requiredTokens: Int, exact: Bool = false) throws {
        let c = config
        let f32 = MemoryLayout<Float>.stride
        let kvRowBytes = c.keyValueHeadCount * c.attentionHeadDimension * f32
        let rawIdxRowBytes = c.indexerHeadDimension * f32
        let maxCap = c.maximumPositionCount
        let maxGroups = Swift.max(1, maxCap / c.indexerCompressRatio)
        let clampedRequired = Swift.min(requiredTokens, maxCap)
        let neededGroups = Swift.min(maxGroups, Swift.max(1, clampedRequired / c.indexerCompressRatio))

        for (il, state) in qsaStates {
            guard clampedRequired > state.capacity || neededGroups > state.groupCapacity else {
                continue
            }
            let newCap: Int
            if exact {
                newCap = Swift.max(state.capacity, clampedRequired)
            } else {
                let doubledCap = state.capacity <= maxCap / 2 ? state.capacity * 2 : maxCap
                newCap = Swift.min(maxCap, Swift.max(doubledCap, clampedRequired))
            }
            let newGroupCap = Swift.min(
                maxGroups, Swift.max(1, newCap / c.indexerCompressRatio))
            let next = try Self.allocateQSAState(
                device: device, config: c, layer: il,
                capacity: newCap, groupCapacity: newGroupCap)

            if _position > 0 {
                autoreleasepool { () -> Void in
                    memcpy(next.kCache.contents(), state.kCache.contents(), _position * kvRowBytes)
                    memcpy(next.vCache.contents(), state.vCache.contents(), _position * kvRowBytes)
                    memcpy(next.rawIndexK.contents(), state.rawIndexK.contents(), _position * rawIdxRowBytes)
                    let completedGroups = _position / c.indexerCompressRatio
                    if completedGroups > 0 {
                        memcpy(
                            next.pooledIndexK.contents(), state.pooledIndexK.contents(),
                            completedGroups * rawIdxRowBytes)
                    }
                }
            }
            qsaStates[il] = next
            qwen4Runtime.residency?.replace(
                removing: [state.kCache, state.vCache, state.rawIndexK, state.pooledIndexK],
                adding: [next.kCache, next.vCache, next.rawIndexK, next.pooledIndexK],
                commit: true)
        }
    }

    private func ensureMTPQSACapacity(requiredTokens: Int, exact: Bool = false) throws {
        guard let state = mtpQSAState else { return }
        let c = config
        let f32 = MemoryLayout<Float>.stride
        let kvRowBytes = c.keyValueHeadCount * c.attentionHeadDimension * f32
        let rawIdxRowBytes = c.indexerHeadDimension * f32
        let maxCap = c.maximumPositionCount
        let maxGroups = Swift.max(1, maxCap / c.indexerCompressRatio)
        let clampedRequired = Swift.min(requiredTokens, maxCap)
        let neededGroups = Swift.min(maxGroups, Swift.max(1, clampedRequired / c.indexerCompressRatio))
        guard clampedRequired > state.capacity || neededGroups > state.groupCapacity else { return }

        let newCap: Int
        if exact {
            newCap = Swift.max(state.capacity, clampedRequired)
        } else {
            let doubledCap = state.capacity <= maxCap / 2 ? state.capacity * 2 : maxCap
            newCap = Swift.min(maxCap, Swift.max(doubledCap, clampedRequired))
        }
        let newGroupCap = Swift.min(
            maxGroups, Swift.max(1, newCap / c.indexerCompressRatio))
        let next = try Self.allocateQSAState(
            device: device, config: c, layer: c.numberOfLayers,
            capacity: newCap, groupCapacity: newGroupCap)

        if _mtpPosition > 0 {
            autoreleasepool { () -> Void in
                memcpy(next.kCache.contents(), state.kCache.contents(), _mtpPosition * kvRowBytes)
                memcpy(next.vCache.contents(), state.vCache.contents(), _mtpPosition * kvRowBytes)
                memcpy(next.rawIndexK.contents(), state.rawIndexK.contents(), _mtpPosition * rawIdxRowBytes)
                let completedGroups = _mtpPosition / c.indexerCompressRatio
                if completedGroups > 0 {
                    memcpy(
                        next.pooledIndexK.contents(), state.pooledIndexK.contents(),
                        completedGroups * rawIdxRowBytes)
                }
            }
        }
        mtpQSAState = next
        qwen4Runtime.residency?.replace(
            removing: [state.kCache, state.vCache, state.rawIndexK, state.pooledIndexK],
            adding: [next.kCache, next.vCache, next.rawIndexK, next.pooledIndexK],
            commit: true)
    }

    private static func allocateQSAState(
        device: MTLDevice,
        config c: Qwen4Config,
        layer il: Int,
        capacity: Int,
        groupCapacity: Int
    ) throws -> QSALayerState {
        let f32 = MemoryLayout<Float>.stride
        let kvBytes = Swift.max(16, capacity * c.keyValueHeadCount * c.attentionHeadDimension * f32)
        let rawBytes = Swift.max(16, capacity * c.indexerHeadDimension * f32)
        let poolBytes = Swift.max(16, groupCapacity * c.indexerHeadDimension * f32)
        return QSALayerState(
            capacity: capacity,
            groupCapacity: groupCapacity,
            kCache: try makeBuffer(device: device, byteCount: kvBytes, label: "minirun.qwen4ggml.qsa_k.\(il)"),
            vCache: try makeBuffer(device: device, byteCount: kvBytes, label: "minirun.qwen4ggml.qsa_v.\(il)"),
            rawIndexK: try makeBuffer(device: device, byteCount: rawBytes, label: "minirun.qwen4ggml.qsa_rawk.\(il)"),
            pooledIndexK: try makeBuffer(device: device, byteCount: poolBytes, label: "minirun.qwen4ggml.qsa_poolk.\(il)"))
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

    private func writeUInt32Buffer(
        _ buffer: MTLBuffer, elementOffset: Int = 0, values: [UInt32]
    ) {
        guard !values.isEmpty else { return }
        autoreleasepool { () -> Void in
            let ptr = buffer.contents().bindMemory(to: UInt32.self, capacity: elementOffset + values.count)
            for i in 0..<values.count {
                ptr[elementOffset + i] = values[i]
            }
        }
    }

    // MARK: - Internal Test Seams for GPU Argmax+Top2 & GPU QSA Sparse Top-K

    internal func runArgmaxTop2ForTesting(
        rows: [[Float]]
    ) throws -> [(id: Int, top1: Float, top2: Float, margin: Float)] {
        guard !isShutDown else { throw Qwen4GGMLPassError.shutDown }
        guard let first = rows.first, !first.isEmpty else { return [] }
        let R = rows.count
        let V = first.count
        let inBuf = try Self.makeBuffer(
            device: device,
            byteCount: R * V * MemoryLayout<Float>.stride,
            label: "minirun.qwen4ggml.test_argmax_in")
        let ptr = inBuf.contents().bindMemory(to: Float.self, capacity: R * V)
        for (r, row) in rows.enumerated() {
            precondition(row.count == V)
            for i in 0..<V { ptr[r * V + i] = row[i] }
        }
        _ = try ensureLogitsBuffers(tokenCapacity: Swift.max(logitsTokenCapacity, R))
        try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
            encodeArgmaxTop2(
                encoder: encoder, logits: inBuf, logitsByteOffset: 0, rows: R, vocabSize: V)
        }
        var out: [(id: Int, top1: Float, top2: Float, margin: Float)] = []
        out.reserveCapacity(R)
        for r in 0..<R {
            let raw = readArgmaxResult(row: r)
            let (_, margin) = readArgmaxTop1AndMargin(row: r, count: V)
            out.append((raw.id, raw.top1, raw.top2, margin))
        }
        return out
    }

    internal func runQSASparseSelectTopKForTesting(
        scores: [Float],
        pos: Int,
        groupBudget: Int,
        compressRatio: Int,
        tieRule: Qwen4SparseAttentionTieRule
    ) throws -> [Int] {
        guard !isShutDown else { throw Qwen4GGMLPassError.shutDown }
        let maxGroups = scores.count
        let maxAttended = (groupBudget + 1) * compressRatio
        let scoresBuf = try Self.makeBuffer(
            device: device,
            byteCount: Swift.max(16, maxGroups * MemoryLayout<Float>.stride),
            label: "minirun.qwen4ggml.test_qsa_scores")
        scores.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
            guard let src = raw.baseAddress, raw.count > 0 else { return }
            memcpy(scoresBuf.contents(), src, raw.count)
        }
        let attendedBuf = try Self.makeBuffer(
            device: device,
            byteCount: Swift.max(16, maxAttended * MemoryLayout<UInt32>.stride),
            label: "minirun.qwen4ggml.test_qsa_attended")
        let offsetsBuf = try Self.makeBuffer(
            device: device, byteCount: 16, label: "minirun.qwen4ggml.test_qsa_offsets")
        let countsBuf = try Self.makeBuffer(
            device: device, byteCount: 16, label: "minirun.qwen4ggml.test_qsa_counts")
        let tieRuleCode: UInt32 = (tieRule == .lowerGroupIndex) ? 0 : 1
        var p: QSASparseSelectParamsTuple = (
            1, UInt32(pos), UInt32(compressRatio), UInt32(groupBudget),
            UInt32(maxGroups), UInt32(maxAttended), tieRuleCode, 0
        )
        try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
            encoder.setComputePipelineState(pipelines.qsaSparseSelectTopK)
            encoder.setBuffer(scoresBuf, offset: 0, index: 0)
            encoder.setBuffer(attendedBuf, offset: 0, index: 1)
            encoder.setBuffer(offsetsBuf, offset: 0, index: 2)
            encoder.setBuffer(countsBuf, offset: 0, index: 3)
            encoder.setBytes(&p, length: MemoryLayout<QSASparseSelectParamsTuple>.stride, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        let count = Int(readUInt32Buffer(countsBuf, count: 1)[0])
        return readUInt32Buffer(attendedBuf, count: count).map { Int($0) }
    }

    internal static func top1AndMarginReference(_ values: [Float]) -> (id: Int, margin: Float) {
        guard !values.isEmpty else { return (0, 0) }
        var bestIdx = 0
        var bestVal = -Float.infinity
        var secondVal = -Float.infinity
        for (i, raw) in values.enumerated() {
            let v = raw.isNaN ? -Float.infinity : raw
            if v > bestVal {
                secondVal = bestVal
                bestVal = v
                bestIdx = i
            } else if v > secondVal {
                secondVal = v
            }
        }
        if values.count < 2 || !bestVal.isFinite || !secondVal.isFinite {
            return (bestIdx, 0)
        }
        let diff = bestVal - secondVal
        return (bestIdx, diff.isFinite ? diff : 0)
    }

    // MARK: - Internal Test Seam for GPU Top-K Router Verification

    internal func runRouteTopKForTesting(
        logits: [Float],
        topK: Int,
        arithmetic: Qwen4RouterArithmetic
    ) throws -> (ids: [Int], weights: [Float]) {
        guard !isShutDown else { throw Qwen4GGMLPassError.shutDown }
        let E = logits.count
        let logitsBuf = try Self.makeBuffer(
            device: device,
            byteCount: Swift.max(16, E * MemoryLayout<Float>.stride),
            label: "minirun.qwen4ggml.test_route_logits")
        logits.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Void in
            guard let src = raw.baseAddress, raw.count > 0 else { return }
            memcpy(logitsBuf.contents(), src, raw.count)
        }
        let slotsBuf = try Self.makeBuffer(
            device: device,
            byteCount: Swift.max(16, topK * MemoryLayout<UInt32>.stride),
            label: "minirun.qwen4ggml.test_route_slots")
        let weightsBuf = try Self.makeBuffer(
            device: device,
            byteCount: Swift.max(16, topK * MemoryLayout<Float>.stride),
            label: "minirun.qwen4ggml.test_route_weights")
        let mode: UInt32 = (arithmetic == .softmaxThenTopK) ? 0 : 1
        var p: RouteTopKParamsTuple = (0, UInt32(E), UInt32(topK), mode, 0, 0, 0)
        try runPass { (encoder: MTLComputeCommandEncoder) throws -> Void in
            encoder.setComputePipelineState(pipelines.routeTopK)
            encoder.setBuffer(logitsBuf, offset: 0, index: 0)
            encoder.setBuffer(slotsBuf, offset: 0, index: 1)
            encoder.setBuffer(weightsBuf, offset: 0, index: 2)
            encoder.setBytes(&p, length: MemoryLayout<RouteTopKParamsTuple>.stride, index: 3)
            encoder.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        let ids = readUInt32Buffer(slotsBuf, count: topK).map { Int($0) }
        let weights = readFloatBuffer(weightsBuf, count: topK)
        return (ids, weights)
    }

    internal static func routeTokenReference(
        logits: [Float],
        topK: Int,
        arithmetic: Qwen4RouterArithmetic
    ) -> (ids: [Int], weights: [Float]) {
        routeToken(logits: logits, topK: topK, arithmetic: arithmetic)
    }

    // MARK: - Host Routing & Argmax

    private static func routeToken(
        logits: [Float],
        topK: Int,
        arithmetic: Qwen4RouterArithmetic
    ) -> (ids: [Int], weights: [Float]) {
        let E = logits.count
        let scores: [Float]
        switch arithmetic {
        case .softmaxThenTopK:
            let maxL = logits.max() ?? 0
            var exps = [Float](repeating: 0, count: E)
            var sum: Float = 0
            for i in 0..<E {
                let e = Foundation.exp(logits[i] - maxL)
                exps[i] = e
                sum += e
            }
            let inv = 1.0 / sum
            scores = exps.map { $0 * inv }
        case .topKThenSoftmax:
            scores = logits
        }

        let ordered = (0..<E).sorted { a, b in
            if scores[a] == scores[b] { return a < b }
            return scores[a] > scores[b]
        }
        let ids = Array(ordered.prefix(topK))
        let weights: [Float]
        switch arithmetic {
        case .softmaxThenTopK:
            let chosen = ids.map { scores[$0] }
            let sum = chosen.reduce(0, +)
            weights = chosen.map { $0 / sum }
        case .topKThenSoftmax:
            let chosen = ids.map { scores[$0] }
            let maxC = chosen.max() ?? 0
            let exps = chosen.map { Foundation.exp($0 - maxC) }
            let sum = exps.reduce(0, +)
            weights = exps.map { $0 / sum }
        }
        return (ids, weights)
    }

    // MARK: - Weight & Pipeline Binding Helpers

    private static func bindLayerWeights(
        index il: Int,
        prefix: String,
        layerKind: Qwen4LayerKind,
        hasPLE: Bool,
        stream: GGMLUnitStreamBuffer,
        config c: Qwen4Config,
        behaviour: Qwen4ArtifactBehaviour
    ) throws -> LayerWeights {
        func bindHC(_ kind: String) throws -> HCMixerWeights {
            let norm = try stream.tensor(prefix + "hc_\(kind)_norm.weight")
            let up = try stream.tensor(prefix + "hc_\(kind)_up.weight")
            let mergedName = prefix + "hc_\(kind)_down_inject.weight"
            if behaviour.hyperConnectionDownIncludesInject, let merged = stream.tensors[mergedName] {
                return HCMixerWeights(norm: norm, downInject: merged, down: nil, inject: nil, up: up)
            }
            let down = try stream.tensor(prefix + "hc_\(kind)_down.weight")
            let inj = try stream.tensor(prefix + "hc_\(kind)_inject.weight")
            return HCMixerWeights(norm: norm, downInject: nil, down: down, inject: inj, up: up)
        }

        let ple: PLEWeights?
        if hasPLE {
            ple = PLEWeights(
                key: try stream.tensor(prefix + "ple_key.weight"),
                value: try stream.tensor(prefix + "ple_value.weight"),
                normKey: try stream.tensor(prefix + "ple_norm_key.weight"),
                normQuery: try stream.tensor(prefix + "ple_norm_query.weight"),
                normConv: try stream.tensor(prefix + "ple_norm_conv.weight"),
                conv1d: try stream.tensor(prefix + "ple_conv1d.weight"))
        } else {
            ple = nil
        }

        let mixer: TokenMixerWeights
        switch layerKind {
        case .gatedDeltaNet:
            let mergedQKV = stream.tensors[prefix + "attn_qkv_gate.weight"]
            let qkv = mergedQKV == nil ? try stream.tensor(prefix + "attn_qkv.weight") : nil
            let gate = mergedQKV == nil ? try stream.tensor(prefix + "attn_gate.weight") : nil
            let mergedBA = stream.tensors[prefix + "ssm_beta_alpha.weight"]
            let beta = mergedBA == nil ? try stream.tensor(prefix + "ssm_beta.weight") : nil
            let alpha = mergedBA == nil ? try stream.tensor(prefix + "ssm_alpha.weight") : nil
            mixer = .gdn(
                GDNWeights(
                    qkvGate: mergedQKV, qkv: qkv, gate: gate,
                    betaAlpha: mergedBA, beta: beta, alpha: alpha,
                    conv1d: try stream.tensor(prefix + "ssm_conv1d.weight"),
                    dtBias: try stream.tensor(prefix + "ssm_dt.bias"),
                    ssmA: try stream.tensor(prefix + "ssm_a"),
                    ssmNorm: try stream.tensor(prefix + "ssm_norm.weight"),
                    ssmOut: try stream.tensor(prefix + "ssm_out.weight")))
        case .sparseAttention:
            mixer = .qsa(
                QSAWeights(
                    q: try stream.tensor(prefix + "attn_q.weight"),
                    k: try stream.tensor(prefix + "attn_k.weight"),
                    v: try stream.tensor(prefix + "attn_v.weight"),
                    output: try stream.tensor(prefix + "attn_output.weight"),
                    qNorm: try stream.tensor(prefix + "attn_q_norm.weight"),
                    kNorm: try stream.tensor(prefix + "attn_k_norm.weight"),
                    idxQProj: try stream.tensor(prefix + "indexer.q_proj.weight"),
                    idxKProj: try stream.tensor(prefix + "indexer.k_proj.weight"),
                    idxQNorm: try stream.tensor(prefix + "indexer.q_norm.weight"),
                    idxKNorm: try stream.tensor(prefix + "indexer.k_norm.weight")))
        }

        let moe = MoEWeights(
            router: try stream.tensor(prefix + "ffn_gate_inp.weight"),
            sharedGateInp: try stream.tensor(prefix + "ffn_gate_inp_shexp.weight"),
            sharedGate: try stream.tensor(prefix + "ffn_gate_shexp.weight"),
            sharedUp: try stream.tensor(prefix + "ffn_up_shexp.weight"),
            sharedDown: try stream.tensor(prefix + "ffn_down_shexp.weight"))

        return LayerWeights(
            index: il,
            stream: stream,
            ple: ple,
            hcAttn: try bindHC("attn"),
            mixer: mixer,
            hcFfn: try bindHC("ffn"),
            moe: moe)
    }

    private static func buildPipelines(runtime: NativeMetalRuntime) throws -> Pipelines {
        Pipelines(
            linearDense: try runtime.pipeline("qwen4_ggml_linear_dense"),
            linearDenseM2: try runtime.pipeline("qwen4_ggml_linear_dense_m2"),
            linearDenseM3: try runtime.pipeline("qwen4_ggml_linear_dense_m3"),
            linearDenseM4: try runtime.pipeline("qwen4_ggml_linear_dense_m4"),
            linearDenseM5: try runtime.pipeline("qwen4_ggml_linear_dense_m5"),
            linearDenseIndexed: try runtime.pipeline("qwen4_ggml_linear_dense_indexed"),
            linearDenseIndexedGrouped: try runtime.pipeline("qwen4_ggml_linear_dense_indexed_grouped"),
            embedToHC: try runtime.pipeline("qwen4_ggml_embed_to_hc"),
            rmsNorm: try runtime.pipeline("qwen4_ggml_rms_norm"),
            hcScaleSiLU: try runtime.pipeline("qwen4_ggml_hc_scale_silu"),
            hcExtractInject: try runtime.pipeline("qwen4_ggml_hc_extract_inject"),
            hcScaleSiLUInject: try runtime.pipeline("qwen4_ggml_hc_scale_silu_inject"),
            hcMixMean: try runtime.pipeline("qwen4_ggml_hc_mix_mean"),
            hcCombine: try runtime.pipeline("qwen4_ggml_hc_combine"),
            scaleInPlace: try runtime.pipeline("qwen4_ggml_scale_inplace"),
            pleGateValue: try runtime.pipeline("qwen4_ggml_ple_gate_value"),
            pleDilatedConvAdd: try runtime.pipeline("qwen4_ggml_ple_dilated_conv_add"),
            gdnConvSiLU: try runtime.pipeline("qwen4_ggml_gdn_conv_silu"),
            gdnL2NormQK: try runtime.pipeline("qwen4_ggml_gdn_l2norm_qk"),
            gdnL2NormQK128: try runtime.pipeline("qwen4_ggml_gdn_l2norm_qk_128"),
            gdnGates: try runtime.pipeline("qwen4_ggml_gdn_gates"),
            gdnRecurrence: try runtime.pipeline("qwen4_ggml_gdn_recurrence"),
            gdnRecurrenceDk128: try runtime.pipeline("qwen4_ggml_gdn_recurrence_dk128"),
            gdnGatedRMSNorm: try runtime.pipeline("qwen4_ggml_gdn_gated_rms_norm"),
            gdnGatedRMSNorm128: try runtime.pipeline("qwen4_ggml_gdn_gated_rms_norm_128"),
            qsaSplitNormRoPEQ: try runtime.pipeline("qwen4_ggml_qsa_split_norm_rope_q"),
            qsaNormRoPEKVCache: try runtime.pipeline("qwen4_ggml_qsa_norm_rope_kv_cache"),
            qsaPoolIndexKeys: try runtime.pipeline("qwen4_ggml_qsa_pool_index_keys"),
            qsaIndexQNormRoPE: try runtime.pipeline("qwen4_ggml_qsa_index_q_norm_rope"),
            qsaIndexScore: try runtime.pipeline("qwen4_ggml_qsa_index_score"),
            qsaSparseSelectTopK: try runtime.pipeline("qwen4_ggml_qsa_sparse_select_topk"),
            qsaSDPADenseGated: try runtime.pipeline("qwen4_ggml_qsa_sdpa_dense_gated"),
            qsaSDPASparseGated: try runtime.pipeline("qwen4_ggml_qsa_sdpa_sparse_gated"),
            siluMul: try runtime.pipeline("qwen4_ggml_silu_mul"),
            sharedGateScale: try runtime.pipeline("qwen4_ggml_shared_gate_scale"),
            weightedReduceAdd: try runtime.pipeline("qwen4_ggml_weighted_reduce_add"),
            moeCombineHC: try runtime.pipeline("qwen4_ggml_moe_combine_hc"),
            moeCombineHCMapped: try runtime.pipeline("qwen4_ggml_moe_combine_hc_mapped"),
            routeTopK: try runtime.pipeline("qwen4_ggml_route_topk"),
            dedupExperts: try runtime.pipeline("qwen4_ggml_dedup_experts"),
            mtpFuseEH: try runtime.pipeline("qwen4_ggml_mtp_fuse_eh"),
            copyStridedF32: try runtime.pipeline("qwen4_ggml_copy_strided_f32"),
            argmaxTop2Stage1: try runtime.pipeline("qwen4_ggml_argmax_top2_stage1"),
            argmaxTop2Stage2: try runtime.pipeline("qwen4_ggml_argmax_top2_stage2"))
    }

    private static func makeBuffer(
        device: MTLDevice, byteCount: Int, label: String
    ) throws -> MTLBuffer {
        let len = Swift.max(16, byteCount)
        guard let buf = device.makeBuffer(length: len, options: .storageModeShared) else {
            throw Qwen4GGMLPassError.allocationFailed(label: label, bytes: len)
        }
        buf.label = label
        return buf
    }

    private static func makePrivateBuffer(
        device: MTLDevice, byteCount: Int, label: String
    ) throws -> MTLBuffer {
        let len = Swift.max(16, byteCount)
        guard let buf = device.makeBuffer(length: len, options: .storageModePrivate) else {
            throw Qwen4GGMLPassError.allocationFailed(label: label, bytes: len)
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

    // MARK: - Wave B-1 Metal Kernel Extensions (Compiled into Same MTLLibrary)

    private static let waveB1ExtensionMetalSource = #"""

        // =====================================================================
        // 11. Grouped Dense Indexed Linear + Batched MoE Weighted Reduce Add
        // =====================================================================

        // Identical to `qwen4_ggml_linear_dense_indexed`, using `p.pad0` as
        // `input_group_size` so `in_slot = (p.pad0 > 1u) ? (k / p.pad0) : k`.
        kernel void qwen4_ggml_linear_dense_indexed_grouped(
            device const uchar*    weights      [[buffer(0)]],
            device const uchar*    input        [[buffer(1)]],
            device uchar*          output       [[buffer(2)]],
            constant Qwen4IndexedDenseParams& p [[buffer(3)]],
            device const uint32_t* slot_indices [[buffer(4)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint3 tpitg [[thread_position_in_threadgroup]]
        ) {
            const uint row = tgpig.x * 4u + tpitg.y;
            const uint k   = tgpig.y;
            if (row >= p.rows || k >= p.expert_count) return;

            const uint lane = tpitg.x;
            const bool accum   = (p.flags & 1u) != 0u;
            const bool is_bf16 = (p.flags & 2u) != 0u;
            const uint64_t in_slot = (p.pad0 > 1u)
                ? (uint64_t(k) / uint64_t(p.pad0))
                : uint64_t(k);
            const uint64_t slot = uint64_t(slot_indices[k]);

            device const float* x = (device const float*)(input + p.input_base_offset + in_slot * p.input_expert_stride_bytes);
            device const uchar* w_base = weights + p.weight_base_offset + slot * p.expert_stride_bytes;
            const uint64_t w_row_off = uint64_t(row) * uint64_t(p.cols);

            float acc = 0.0f;
            if (is_bf16) {
                device const bfloat* w = ((device const bfloat*)w_base) + w_row_off;
                for (uint c = lane; c < p.cols; c += 32u) {
                    acc = fma(float(w[c]), x[c], acc);
                }
            } else {
                device const float* w = ((device const float*)w_base) + w_row_off;
                for (uint c = lane; c < p.cols; c += 32u) {
                    acc = fma(w[c], x[c], acc);
                }
            }
            float sum = simd_sum(acc);
            if (lane == 0u) {
                device float* y = (device float*)(output + p.output_base_offset + uint64_t(k) * p.output_expert_stride_bytes);
                y[row] = accum ? (y[row] + sum) : sum;
            }
        }

        // Batched deterministic k = 0 ..< K weighted accumulation across all T rows.
        // Uses Qwen4MoEParams: count = T * D, hidden = D, dst_offset = K.
        // Exact same fma order as per-row `qwen4_ggml_weighted_reduce_add` -> 0 bit diffs.
        kernel void qwen4_ggml_weighted_reduce_add_batched(
            device const float* routed_down [[buffer(0)]],
            device const float* weights     [[buffer(1)]],
            device float*       dst         [[buffer(2)]],
            constant Qwen4MoEParams& p [[buffer(3)]],
            uint gid [[thread_position_in_grid]]
        ) {
            if (gid >= p.count) return;
            const uint D = p.hidden;
            const uint K = p.dst_offset;
            const uint t = gid / D;
            const uint d = gid % D;
            const uint64_t w_base = uint64_t(t) * uint64_t(K);
            const uint64_t down_base = w_base * uint64_t(D) + uint64_t(d);
            float acc = dst[gid];
            for (uint k = 0u; k < K; ++k) {
                acc = fma(weights[w_base + k], routed_down[down_base + uint64_t(k) * uint64_t(D)], acc);
            }
            dst[gid] = acc;
        }

        // =====================================================================
        // 12. 2-Stage GPU Argmax + Top-2 Margin (Exact Lowest-ID Tie-Breaking)
        // =====================================================================

        // 16 bytes
        struct Qwen4ArgmaxResult {
            uint32_t top1_idx;
            float    top1_val;
            float    top2_val;
            uint32_t pad;
        };

        // 24 bytes
        struct Qwen4ArgmaxParams {
            uint64_t logits_byte_offset;
            uint32_t vocab_size;
            uint32_t rows;
            uint32_t stage1_groups;
            uint32_t pad0;
        };

        inline void q4_top2_merge(
            thread uint& a_i, thread float& a_v1, thread float& a_v2,
            uint b_i, float b_v1, float b_v2
        ) {
            if (b_i == 0xFFFFFFFFu) return;
            if (a_i == 0xFFFFFFFFu) {
                a_i = b_i;
                a_v1 = b_v1;
                a_v2 = b_v2;
                return;
            }
            if (b_v1 > a_v1 || (b_v1 == a_v1 && b_i < a_i)) {
                a_v2 = max(b_v2, a_v1);
                a_v1 = b_v1;
                a_i = b_i;
            } else {
                a_v2 = max(a_v2, b_v1);
            }
        }

        // Grid: (stage1_groups, rows, 1), TG: (256, 1, 1)
        kernel void qwen4_ggml_argmax_top2_stage1(
            device const uchar*      logits_buf [[buffer(0)]],
            device Qwen4ArgmaxResult* partial   [[buffer(1)]],
            constant Qwen4ArgmaxParams& p       [[buffer(2)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint  tid   [[thread_index_in_threadgroup]]
        ) {
            const uint row = tgpig.y;
            const uint tg  = tgpig.x;
            if (row >= p.rows || tg >= p.stage1_groups) return;

            device const float* row_logits =
                (device const float*)(logits_buf + p.logits_byte_offset)
                + uint64_t(row) * uint64_t(p.vocab_size);

            uint  best_i   = 0xFFFFFFFFu;
            float best_v   = -INFINITY;
            float second_v = -INFINITY;

            const uint stride = p.stage1_groups * 256u;
            for (uint i = tg * 256u + tid; i < p.vocab_size; i += stride) {
                float raw = row_logits[i];
                float v = isnan(raw) ? -INFINITY : raw;
                if (best_i == 0xFFFFFFFFu) {
                    best_i = i;
                    best_v = v;
                } else if (v > best_v || (v == best_v && i < best_i)) {
                    second_v = best_v;
                    best_v = v;
                    best_i = i;
                } else if (v > second_v) {
                    second_v = v;
                }
            }

            const uint lane  = tid & 31u;
            const uint sg_id = tid >> 5;
            for (uint off = 16u; off > 0u; off >>= 1u) {
                uint  oi  = simd_shuffle_down(best_i, off);
                float ov1 = simd_shuffle_down(best_v, off);
                float ov2 = simd_shuffle_down(second_v, off);
                q4_top2_merge(best_i, best_v, second_v, oi, ov1, ov2);
            }

            threadgroup uint  sg_idx[8];
            threadgroup float sg_v1[8];
            threadgroup float sg_v2[8];
            if (lane == 0u) {
                sg_idx[sg_id] = best_i;
                sg_v1[sg_id]  = best_v;
                sg_v2[sg_id]  = second_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id == 0u) {
                uint  bi  = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
                float bv1 = (lane < 8u) ? sg_v1[lane]  : -INFINITY;
                float bv2 = (lane < 8u) ? sg_v2[lane]  : -INFINITY;
                for (uint off = 4u; off > 0u; off >>= 1u) {
                    uint  oi  = simd_shuffle_down(bi, off);
                    float ov1 = simd_shuffle_down(bv1, off);
                    float ov2 = simd_shuffle_down(bv2, off);
                    q4_top2_merge(bi, bv1, bv2, oi, ov1, ov2);
                }
                if (lane == 0u) {
                    partial[uint64_t(row) * uint64_t(p.stage1_groups) + uint64_t(tg)] =
                        Qwen4ArgmaxResult{ bi, bv1, bv2, 0u };
                }
            }
        }

        // Grid: (1, rows, 1), TG: (256, 1, 1)
        kernel void qwen4_ggml_argmax_top2_stage2(
            device const Qwen4ArgmaxResult* partial [[buffer(0)]],
            device Qwen4ArgmaxResult*       out     [[buffer(1)]],
            constant Qwen4ArgmaxParams& p           [[buffer(2)]],
            uint3 tgpig [[threadgroup_position_in_grid]],
            uint  tid   [[thread_index_in_threadgroup]]
        ) {
            const uint row = tgpig.y;
            if (row >= p.rows) return;

            uint  best_i   = 0xFFFFFFFFu;
            float best_v   = -INFINITY;
            float second_v = -INFINITY;
            if (tid < p.stage1_groups) {
                Qwen4ArgmaxResult r = partial[uint64_t(row) * uint64_t(p.stage1_groups) + uint64_t(tid)];
                best_i   = r.top1_idx;
                best_v   = r.top1_val;
                second_v = r.top2_val;
            }

            const uint lane  = tid & 31u;
            const uint sg_id = tid >> 5;
            for (uint off = 16u; off > 0u; off >>= 1u) {
                uint  oi  = simd_shuffle_down(best_i, off);
                float ov1 = simd_shuffle_down(best_v, off);
                float ov2 = simd_shuffle_down(second_v, off);
                q4_top2_merge(best_i, best_v, second_v, oi, ov1, ov2);
            }

            threadgroup uint  sg_idx[8];
            threadgroup float sg_v1[8];
            threadgroup float sg_v2[8];
            if (lane == 0u) {
                sg_idx[sg_id] = best_i;
                sg_v1[sg_id]  = best_v;
                sg_v2[sg_id]  = second_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id == 0u) {
                uint  bi  = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
                float bv1 = (lane < 8u) ? sg_v1[lane]  : -INFINITY;
                float bv2 = (lane < 8u) ? sg_v2[lane]  : -INFINITY;
                for (uint off = 4u; off > 0u; off >>= 1u) {
                    uint  oi  = simd_shuffle_down(bi, off);
                    float ov1 = simd_shuffle_down(bv1, off);
                    float ov2 = simd_shuffle_down(bv2, off);
                    q4_top2_merge(bi, bv1, bv2, oi, ov1, ov2);
                }
                if (lane == 0u) {
                    uint final_idx = (bi == 0xFFFFFFFFu) ? 0u : bi;
                    out[row] = Qwen4ArgmaxResult{ final_idx, bv1, bv2, 0u };
                }
            }
        }

        // =====================================================================
        // 13. Native GPU QSA Sparse-Indexer Top-K Selection (Exact Tie-Breaking)
        // =====================================================================

        // 32 bytes
        struct Qwen4QSASparseSelectParams {
            uint32_t tokens;
            uint32_t start_pos;
            uint32_t compress_ratio;
            uint32_t group_budget;
            uint32_t max_groups;
            uint32_t max_attended;
            uint32_t tie_rule; // 0: lowerGroupIndex, 1: higherGroupIndex
            uint32_t pad0;
        };

        // Strictly monotonic IEEE-754 float -> uint32 order key matching
        // Qwen4SparseAttentionSelection.select (NaN -> 0 < -INFINITY, -0.0 == +0.0).
        inline uint32_t q4_score_key(float raw) {
            if (isnan(raw)) return 0u;
            if (raw == 0.0f) raw = 0.0f;
            uint32_t bits = as_type<uint32_t>(raw);
            return (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
        }

        // 256-thread exclusive prefix sum of a 0/1 flag, returning local exclusive
        // rank and broadcasting the chunk total in `tg_total`.
        inline uint q4_tg_prefix_sum256(
            uint flag,
            uint tid,
            threadgroup uint* sg_scan,
            threadgroup uint& tg_total
        ) {
            const uint lane  = tid & 31u;
            const uint sg_id = tid >> 5;
            const uint sg_excl = simd_prefix_exclusive_sum(flag);
            if (lane == 31u) {
                sg_scan[sg_id] = sg_excl + flag;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                uint v  = (lane < 8u) ? sg_scan[lane] : 0u;
                uint pe = simd_prefix_exclusive_sum(v);
                if (lane < 8u) {
                    sg_scan[lane] = pe;
                }
                if (lane == 7u) {
                    tg_total = pe + v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint result = sg_scan[sg_id] + sg_excl;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return result;
        }

        // Selects exact top `group_budget` groups for each selecting row using 4-pass
        // 8-bit MSB radix select on `q4_score_key`, then emits attended KV positions in
        // strictly ascending order (matching CPU Qwen4SparseAttentionSelection bit-for-bit).
        // Grid: (selecting_tokens, 1, 1), TG: (256, 1, 1).
        kernel void qwen4_ggml_qsa_sparse_select_topk(
            device const float*    scores   [[buffer(0)]],
            device uint32_t*       attended [[buffer(1)]],
            device uint32_t*       offsets  [[buffer(2)]],
            device uint32_t*       counts   [[buffer(3)]],
            constant Qwen4QSASparseSelectParams& p [[buffer(4)]],
            uint t_sel [[threadgroup_position_in_grid]],
            uint tid   [[thread_index_in_threadgroup]]
        ) {
            if (t_sel >= p.tokens) return;

            const uint pos = p.start_pos + t_sel;
            const uint c = p.compress_ratio;
            const uint G = (pos + 1u) / c;
            const uint K = p.group_budget;
            const uint row_att_off = t_sel * p.max_attended;

            if (G <= K) {
                const uint total_pos = pos + 1u;
                for (uint i = tid; i < total_pos; i += 256u) {
                    attended[row_att_off + i] = i;
                }
                if (tid == 0u) {
                    offsets[t_sel] = row_att_off;
                    counts[t_sel]  = total_pos;
                }
                return;
            }

            if (K == 0u) {
                const uint tail_start = G * c;
                const uint tail_count = (pos + 1u) - tail_start;
                for (uint i = tid; i < tail_count; i += 256u) {
                    attended[row_att_off + i] = tail_start + i;
                }
                if (tid == 0u) {
                    offsets[t_sel] = row_att_off;
                    counts[t_sel]  = tail_count;
                }
                return;
            }

            device const float* row_scores = scores + uint64_t(t_sel) * uint64_t(p.max_groups);

            threadgroup atomic_uint hist[256];
            threadgroup uint sg_scan[8];
            threadgroup uint tg_prefix;
            threadgroup uint tg_mask;
            threadgroup uint tg_rem;
            threadgroup uint tg_count_eq;
            threadgroup uint tg_chunk_eq_total;
            threadgroup uint tg_chunk_sel_total;
            threadgroup uint tg_running_eq;
            threadgroup uint tg_running_sel;

            if (tid == 0u) {
                tg_prefix   = 0u;
                tg_mask     = 0u;
                tg_rem      = K;
                tg_count_eq = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 4 passes of 8-bit MSB radix select (exact K-th largest score_key).
            for (int shift = 24; shift >= 0; shift -= 8) {
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint cur_prefix = tg_prefix;
                const uint cur_mask   = tg_mask;
                for (uint g = tid; g < G; g += 256u) {
                    uint32_t sk = q4_score_key(row_scores[g]);
                    if ((sk & cur_mask) == cur_prefix) {
                        uint bucket = (sk >> uint(shift)) & 0xFFu;
                        atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0u) {
                    uint rem = tg_rem;
                    uint chosen_b = 0u;
                    uint chosen_cnt = 0u;
                    for (int b = 255; b >= 0; --b) {
                        uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
                        if (cnt >= rem) {
                            chosen_b = uint(b);
                            chosen_cnt = cnt;
                            break;
                        }
                        rem -= cnt;
                    }
                    tg_prefix  |= (chosen_b << uint(shift));
                    tg_mask    |= (0xFFu << uint(shift));
                    tg_rem      = rem;
                    tg_count_eq = chosen_cnt;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint threshold_sk = tg_prefix;
            const uint rem_eq       = tg_rem;
            const uint count_eq     = tg_count_eq;
            const uint eq_skip      = (p.tie_rule == 0u) ? 0u : (count_eq - rem_eq);
            const uint eq_end       = (p.tie_rule == 0u) ? rem_eq : count_eq;

            if (tid == 0u) {
                tg_running_eq  = 0u;
                tg_running_sel = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Emit selected groups in strictly ascending group order without sorting.
            for (uint base = 0u; base < G; base += 256u) {
                const uint g = base + tid;
                const bool in_range = (g < G);
                const uint32_t sk = in_range ? q4_score_key(row_scores[g]) : 0u;
                const uint is_eq = (in_range && sk == threshold_sk) ? 1u : 0u;

                const uint local_eq_rank = q4_tg_prefix_sum256(is_eq, tid, sg_scan, tg_chunk_eq_total);
                const uint global_eq_rank = tg_running_eq + local_eq_rank;
                const uint is_sel = (in_range && (
                    sk > threshold_sk || (is_eq != 0u && global_eq_rank >= eq_skip && global_eq_rank < eq_end)
                )) ? 1u : 0u;

                const uint local_sel_rank = q4_tg_prefix_sum256(is_sel, tid, sg_scan, tg_chunk_sel_total);
                if (is_sel != 0u) {
                    const uint out_slot = tg_running_sel + local_sel_rank;
                    const uint att_base = row_att_off + out_slot * c;
                    const uint kv_base  = g * c;
                    for (uint off = 0u; off < c; ++off) {
                        attended[att_base + off] = kv_base + off;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    tg_running_eq  += tg_chunk_eq_total;
                    tg_running_sel += tg_chunk_sel_total;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Append unfinished tail group `G * c ... pos`.
            const uint tail_start = G * c;
            const uint tail_count = (pos + 1u) - tail_start;
            for (uint i = tid; i < tail_count; i += 256u) {
                attended[row_att_off + K * c + i] = tail_start + i;
            }
            if (tid == 0u) {
                offsets[t_sel] = row_att_off;
                counts[t_sel]  = K * c + tail_count;
            }
        }
        """#
}

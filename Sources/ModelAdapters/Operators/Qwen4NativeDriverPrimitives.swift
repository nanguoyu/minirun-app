import Foundation
import Metal
import StorageCore

/// Configuration for the native Qwen4 Metal driver primitives:
///
/// 1. `unretainedCommandBuffers`: `makeCommandBufferWithUnretainedReferences()`,
///    skipping per-resource Objective-C retain/release on every dispatch. Every
///    bound buffer, pipeline, and event MUST stay strongly referenced in Swift
///    until GPU completion.
/// 2. `untrackedBuffers`: `.hazardTrackingModeUntracked` on native workspaces,
///    weight wrappers, state buffers, and scratch buffers, skipping per-buffer
///    driver hazard tables. All intra-encoder and cross-command-buffer ordering
///    is explicit (`memoryBarrier(scope: .buffers)` and `MTLEvent`).
/// 3. `concurrentEncoders`: `makeComputeCommandEncoder(dispatchType: .concurrent)`
///    with explicit `memoryBarrier(scope: .buffers)` between dependent dispatches,
///    overlapping independent dispatches (split-back gate/up runs, multi-row QSA
///    combines, MTP input norms, and rollback GDN recurrences).
/// 4. `staticResidencySet`: a single queue-level `MTLResidencySet` (macOS 15+ /
///    iOS 18+, Metal 3) holding permanent weights, workspaces, and bound slabs,
///    attached to `Kernels.queue` and committed only on load,
///    `makeRows()`/`releaseRows()`, or slab-pointer changes -- never per token.
///    Defaults to queue-only (`requestResidency == false`) so native weight
///    wrappers do not hard-wire across MLX's own prefill or `mtpCatchUp`
///    command buffers; opt-in `requestResidency == true` enables explicit
///    `requestResidency()` and lazy idle-refresh (MLX `#4609`), called outside
///    locks (MLX `#5130`).
/// Selection of dense multi-row matrix multiply kernel path for `M = 5...8`
/// verify passes (`M = 1...4` always uses the bit-identical scalar `qmv` path
/// per `DECISIONS.md` entry 4).
enum Qwen4NativeRowsMatmulMode: String, Sendable, Equatable {
    /// Read-once scalar `qmv` (`q4n_rows_t`), bit-identical to single-row decode.
    case qmv
    /// `simdgroup_float8x8` (`q4n_rows_mma`) for `M = 5...8`.
    case mma
    /// Metal 4.0 `mpp::tensor_ops::matmul2d` NAX path for `M = 5...8` on
    /// `.apple10` GPUs (cleanly falls back to `mma`/`qmv` on non-Apple10 GPUs
    /// unless forced in tests).
    case nax
    /// Runtime selection (`MINIRUN_QWEN4_NATIVE_ROWS_MATMUL=auto`): NAX on
    /// `.apple10` (macOS 26+ / iOS 26+), read-once `qmv` on earlier GPUs.
    case auto
}

/// Selection of 4-bit routed expert unpack/accumulation path
/// (`MINIRUN_QWEN4_NATIVE_EXPERT_FP16`).
///
/// - `off` (`0`, default): pure FP32 unpack (`q4n_qdot_4bit_u32`), bit-identical
///   across all Apple GPU families (`DECISIONS.md` entry 4). Kept as the
///   shipping default after `0.7.3 (2026121602)` device measurements on iPhone
///   16 Pro (A18 Pro) and iPad mini (A20 Pro) showed `0-5%` `nativeLayerGPU`
///   delta (within clock spread, DRAM/IO bandwidth bound at `K <= 4`).
/// - `dual` (`dual`): heterogeneous FP32 + FP16 (`half2`) dual-issue unpack,
///   splitting each thread's 16 nibbles across FP32 (word 0) and FP16 (word 1)
///   with power-of-two activation normalization and float32 scale/bias widening.
/// - `fp16` (`1` / `fp16`): pure FP16 (`half2`) unpack across all 16 nibbles
///   with power-of-two activation normalization and float32 scale/bias widening.
/// - `auto` (`auto`): capability-gated opt-in via Metal GPU family:
///   `.apple10` -> `fp16`, `.apple9` -> `dual`, earlier GPUs -> `off`.
enum Qwen4NativeExpertFP16Mode: String, Sendable, Equatable {
    case off
    case dual
    case fp16
    case auto
}

struct Qwen4NativeDriverConfig: Sendable, Equatable {
    var unretainedCommandBuffers: Bool
    var untrackedBuffers: Bool
    var concurrentEncoders: Bool
    var staticResidencySet: Bool
    var requestResidency: Bool
    /// Seconds of inactivity before ``Qwen4NativeResidency/refreshIfIdle(now:)``
    /// renews residency via `requestResidency()` (macOS drops residency after
    /// ~2 s of GPU idle, MLX `#4609`).
    var idleRefreshSeconds: Double
    /// Dense matmul kernel path for `M = 5...8` verify passes (`MINIRUN_QWEN4_NATIVE_ROWS_MATMUL`).
    var rowsMatmulMode: Qwen4NativeRowsMatmulMode
    /// 4-bit routed expert unpack path (`MINIRUN_QWEN4_NATIVE_EXPERT_FP16`).
    var expertFP16Mode: Qwen4NativeExpertFP16Mode
    /// Physical non-weight GPU working-set headroom kept unpinned inside
    /// `MTLDevice.recommendedMaxWorkingSetSize` by ``Qwen4NativeResidency``.
    var residencyReservedHeadroomBytes: UInt64 = Qwen4GPUResidencyAccounting.nonWeightWorkingSetReserveBytes

    /// Proven-safe default: untracked buffers + explicit `MTLEvent` ordering,
    /// concurrent compute encoders + explicit `memoryBarrier(scope: .buffers)`,
    /// and a static queue-only `MTLResidencySet` attached to `Kernels.queue`.
    ///
    /// `requestResidency` is default off (`queue-only`): attaching the
    /// residency set to `Kernels.queue` keeps buffers resident for native
    /// command buffers without hard-wiring ~8 GB of `bytesNoCopy` wrappers
    /// across MLX's own prefill and `mtpCatchUp` command buffers, preventing
    /// Metal GPU working-set starvation on memory-constrained devices (such as
    /// the 12 GB iPad mini `0C22DC76` / `CF5DCB29` crashes).
    /// `MINIRUN_QWEN4_NATIVE_RESIDENCY=1` still opts in to explicit
    /// `requestResidency()` and lazy idle-refresh for ablation.
    ///
    /// `unretainedCommandBuffers` stays default off: on M1 Max (macOS 27.2.1)
    /// under `held = 18` with hit-while-miss overlap (`ov = 1`), retained
    /// command buffers match throughput within spread without unretained
    /// lifetime risk.
    static let `default` = Qwen4NativeDriverConfig(
        unretainedCommandBuffers: false,
        untrackedBuffers: true,
        concurrentEncoders: true,
        staticResidencySet: true,
        requestResidency: false,
        idleRefreshSeconds: 1.5,
        rowsMatmulMode: .qmv,
        expertFP16Mode: .off)

    /// Pre-change driver behavior (retained CBs, tracked buffers, serial
    /// encoders, no residency set), used in differential parity tests.
    static let legacy = Qwen4NativeDriverConfig(
        unretainedCommandBuffers: false,
        untrackedBuffers: false,
        concurrentEncoders: false,
        staticResidencySet: false,
        requestResidency: false,
        idleRefreshSeconds: 1.5,
        rowsMatmulMode: .qmv,
        expertFP16Mode: .off)

    /// Resolves ``default`` with optional `MINIRUN_QWEN4_NATIVE_*` overrides
    /// for controlled ablation (`0`/`1`; `MINIRUN_QWEN4_NATIVE_RESIDENCY` also
    /// accepts `queue-only` to attach the residency set without
    /// `requestResidency()`).
    static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> Qwen4NativeDriverConfig {
        var config = Self.default
        func flag(_ key: String) -> Bool? {
            guard let raw = env[key]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
                !raw.isEmpty
            else { return nil }
            switch raw {
            case "1", "true", "yes", "on": return true
            case "0", "false", "no", "off": return false
            default: return nil
            }
        }
        if let v = flag("MINIRUN_QWEN4_NATIVE_UNRETAINED") { config.unretainedCommandBuffers = v }
        if let v = flag("MINIRUN_QWEN4_NATIVE_UNTRACKED") { config.untrackedBuffers = v }
        if let v = flag("MINIRUN_QWEN4_NATIVE_CONCURRENT") { config.concurrentEncoders = v }
        if let raw = env["MINIRUN_QWEN4_NATIVE_RESIDENCY"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        {
            if raw == "queue-only" || raw == "queue_only" {
                config.staticResidencySet = true
                config.requestResidency = false
            } else if let v = flag("MINIRUN_QWEN4_NATIVE_RESIDENCY") {
                config.staticResidencySet = v
                config.requestResidency = v
            }
        }
        if let raw = env["MINIRUN_QWEN4_NATIVE_ROWS_MATMUL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            let parsed = Qwen4NativeRowsMatmulMode(rawValue: raw)
        {
            config.rowsMatmulMode = parsed
        }
        if let raw = env["MINIRUN_QWEN4_NATIVE_EXPERT_FP16"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        {
            switch raw {
            case "0", "off", "false", "no", "fp32":
                config.expertFP16Mode = .off
            case "dual", "mixed", "apple9":
                config.expertFP16Mode = .dual
            case "1", "on", "true", "yes", "fp16", "apple10":
                config.expertFP16Mode = .fp16
            case "auto":
                config.expertFP16Mode = .auto
            default:
                break
            }
        }
        return config
    }
}

/// The driver primitives Qwen4's native layer was built with, now shared by
/// every native pass (`Sources/ModelAdapters/NativeRuntime/NativeMetalRuntime.swift`).
/// The names stay so Qwen4's code and records still read as they did.
public typealias Qwen4GPUResidencyAccounting = NativeGPUResidencyAccounting
typealias Qwen4NativeResidency = NativeResidencySet
typealias Qwen4NativePipelineCache = NativePipelineCache

import Foundation
import Metal
import MLX
import MLXBridge
import StorageCore

/// One routed-expert projection's geometry as the native kernels read it:
/// MXFP4 `packed` rows of `columns / 2` bytes and E8M0 `scales` rows of
/// `columns / 32`.
struct DeepSeekV41NativeExpertLayout: Equatable, Sendable {
    let rows: Int
    let columns: Int
    let packedBytes: Int
    let scaleBytes: Int
}

/// One projection of one routed expert, as the native pass asks a source
/// for it.
struct DeepSeekV41NativeEntry: Hashable, Sendable {
    let expert: Int
    let projection: DeepSeekV41ExpertProjection
}

/// Turns host memory into a Metal buffer without a copy: the buffer and the
/// pointer's offset in it, or nil when the memory cannot be mapped.
typealias DeepSeekV41NativeWrap = (UnsafeRawPointer, Int) -> (buffer: MTLBuffer, offset: Int)?

/// One projection's bytes where they lie, as Metal buffers the native kernels
/// read in place, pinned in their source until ``release()``.
final class DeepSeekV41NativeExpertBytes: @unchecked Sendable {
    let packed: MTLBuffer
    let packedOffset: Int
    let scales: MTLBuffer
    let scaleOffset: Int
    private let lock = NSLock()
    private var onRelease: (() -> Void)?

    init(
        packed: MTLBuffer, packedOffset: Int, scales: MTLBuffer, scaleOffset: Int,
        release: @escaping () -> Void
    ) {
        self.packed = packed
        self.packedOffset = packedOffset
        self.scales = scales
        self.scaleOffset = scaleOffset
        self.onRelease = release
    }

    /// Idempotent. The pass releases only after every command buffer that
    /// reads the bytes has completed.
    func release() {
        lock.lock()
        let pending = onRelease
        onRelease = nil
        lock.unlock()
        pending?()
    }

    deinit { release() }
}

/// A routed-expert source whose entries the native pass can read where they
/// lie, without stacking them into an MLX operand.
protocol DeepSeekV41NativeExpertSource: AnyObject {
    /// Entries the source can keep pinned at once and still serve a read:
    /// the native pass never holds more.
    var nativePinCapacity: Int { get }

    /// The projection's geometry. Reads nothing.
    func nativeLayout(
        _ expert: Int, projection: DeepSeekV41ExpertProjection
    ) throws -> DeepSeekV41NativeExpertLayout

    /// What one token's routed set does in the source before its first gather
    /// on the MLX path: the budget check, and the routed-set record when
    /// `recordsRoutedSet`.
    func willServeNatively(_ experts: [Int], recordsRoutedSet: Bool) throws

    /// `entries`' bytes in order, each pinned until it is released.
    ///
    /// `waiting`: every entry, read or waited for as the MLX path's gather
    /// would, and counted as that gather counts it. Not `waiting`: the
    /// entries that are ready now, nil for the rest, and nothing read or
    /// waited for. On a throw nothing stays pinned.
    func nativeTake(
        _ entries: [DeepSeekV41NativeEntry], waiting: Bool, wrap: DeepSeekV41NativeWrap
    ) throws -> [DeepSeekV41NativeExpertBytes?]
}

/// A Metal view of a slab array, kept with the slab it views
/// (``ExpertSlabPool/Lease/attachment(_:make:)``).
final class DeepSeekV41NativeSlabView {
    let buffer: MTLBuffer
    let offset: Int

    init(buffer: MTLBuffer, offset: Int) {
        self.buffer = buffer
        self.offset = offset
    }

    /// The bytes of `run`, through views made once a slab array.
    static func bytes(
        _ run: ExpertSlabPool.ExpertSlabRun, layout: DeepSeekV41NativeExpertLayout,
        projection: DeepSeekV41ExpertProjection,
        attachment: (String, () -> AnyObject?) -> AnyObject?, wrap: DeepSeekV41NativeWrap,
        release: @escaping () -> Void
    ) throws -> DeepSeekV41NativeExpertBytes {
        guard !run.hasBiases, run.packedBytes == layout.packedBytes,
            run.scaleBytes == layout.scaleBytes,
            run.packedOffset >= 0, run.packedOffset + run.packedBytes <= run.packedArrayBytes,
            run.scaleOffset >= 0, run.scaleOffset + run.scaleBytes <= run.scaleArrayBytes
        else {
            release()
            throw DeepSeekV41Error.experts(
                "native pass: a \(projection.rawValue) slab run is not the MXFP4 expert "
                    + "its placement describes")
        }
        let views = withoutActuallyEscaping(wrap) { wrap in
            func view(
                _ part: String, _ base: UnsafeRawPointer, _ count: Int
            ) -> DeepSeekV41NativeSlabView? {
                let made = attachment("v41-native.\(projection.rawValue).\(part)") {
                    wrap(base, count).map {
                        DeepSeekV41NativeSlabView(buffer: $0.buffer, offset: $0.offset)
                    }
                }
                return made as? DeepSeekV41NativeSlabView
            }
            return (
                view("packed", run.packedArray, run.packedArrayBytes),
                view("scales", run.scaleArray, run.scaleArrayBytes)
            )
        }
        guard let packed = views.0, let scales = views.1 else {
            release()
            throw NativeMetalRuntimeError.wrap(
                "a \(run.packedArrayBytes)-byte expert slab could not be mapped for Metal")
        }
        return DeepSeekV41NativeExpertBytes(
            packed: packed.buffer, packedOffset: packed.offset + run.packedOffset,
            scales: scales.buffer, scaleOffset: scales.offset + run.scaleOffset,
            release: release)
    }
}

/// One source lease shared by several entries' bytes: given back when the
/// last of them is released.
final class DeepSeekV41NativeSharedRelease: @unchecked Sendable {
    private let lock = NSLock()
    private var remaining: Int
    private var onLast: (() -> Void)?

    init(count: Int, onLast: @escaping () -> Void) {
        self.remaining = count
        self.onLast = onLast
        if count <= 0 { fire() }
    }

    func releaseOne() {
        lock.lock()
        remaining -= 1
        let last = remaining <= 0
        lock.unlock()
        if last { fire() }
    }

    private func fire() {
        lock.lock()
        let pending = onLast
        onLast = nil
        lock.unlock()
        pending?()
    }
}

/// DeepSeek V4.1's native Metal decode pass: the parts of a one-token decode
/// pass that run on the pass's own Metal queue instead of as MLX graph nodes.
///
/// This version runs the routed experts of every block: the activation's
/// block-32 E4M3 round trip, each routed slot's `w1` and `w3` products, the
/// clamped SwiGLU with its routing weight and E4M3 round trip, the `w2`
/// product, and the sum over the slots. The router, the shared expert,
/// attention, the hyper-connection mixes and the head stay on MLX.
///
/// ## Why it is faster
///
/// The MLX path over the copying pool copies each routed slot's bytes out of
/// the pool into a stacked operand, and MLX copies the stack again into its
/// own storage: two host passes over 113 MB a block. The native kernels read
/// the pool's entries, or the slab's rows, where they lie, through a Metal
/// buffer made once for each pool buffer or slab array and kept with it. And
/// the block's routed products go to the GPU as one command buffer.
///
/// ## Schedule
///
/// ``Schedule/afterReads`` takes every entry of the block, then commits one
/// command buffer and waits for it; the shared expert is left to the next
/// sync, so no GPU work runs while the block's reads do. On the M1 Max, GPU
/// work inside the host's read window drops the GPU to its lowest clock
/// (`tasks/done/2026-12/2026-12-12-qwen4-native-hit-while-miss.md`).
/// ``Schedule/withReads`` overlaps: the shared expert and the entries already
/// resident go to the GPU first, the rest after their reads.
///
/// ## What it computes
///
/// Every kernel is a port of the one the MLX path runs
/// (``DeepSeekV41NativeKernels``), kept because it is the fastest form at
/// hand, and the slots are summed in MLX's order; the products, the routed
/// sum and so the pass's logits are MLX's bits (`DeepSeekV41NativePassTests`).
///
/// ## Switch
///
/// On by default where the routed experts are copied out of the expert tile
/// pool, off where a slab serves them in place already
/// (``isEnabledByDefault(expertsUseSlab:)``). `MINIRUN_V41_NATIVE=1` turns it
/// on for a run that claims the environment, `0` turns it off, and
/// `MINIRUN_V41_NATIVE_OVERLAP=1` or `0` picks the schedule. A block the pass
/// cannot serve (more than one token, a source it cannot read in place, a
/// geometry its kernels do not take, the fused SwiGLU switched off, a Metal
/// failure) runs on MLX, that block alone, and is counted.
public final class DeepSeekV41NativePass: @unchecked Sendable {
    /// What the pass did, for the run's record.
    public struct Stats: Equatable, Sendable {
        /// Decode passes the model ran with the pass in place.
        public var decodePasses = 0
        /// One-token routed sublayers computed natively, and ones left to MLX.
        public var nativeBlocks = 0
        public var fallbackBlocks = 0
        /// Routed sublayers of more than one token: MLX's by design.
        public var prefillBlocks = 0
        /// Pool buffers and slab arrays wrapped as Metal buffers.
        public var wraps = 0
        public var commandBuffers = 0
        /// The most entries the pass held pinned at once.
        public var mostPinned = 0
    }

    /// When the routed products run against the block's reads.
    public enum Schedule: String, Sendable, CaseIterable {
        /// Every entry first, then one command buffer and one wait.
        case afterReads
        /// The shared expert and the resident entries while the rest are read.
        case withReads
    }

    /// Whether a run that states nothing has the pass, by where its routed
    /// experts come from.
    ///
    /// On where they come through the expert tile pool, which copies each
    /// routed slot into a stacked operand for MLX: at the 3.41 GB floor the
    /// pass took the steady pass from 1.377 to 1.063 s on the M1 Max with the
    /// same ids and logits (`49863169491` against `49866852704`). Off where a
    /// slab serves them (`expertsUseSlab`, the per-layer slab of the 15 GB
    /// default or the V4.1 slab): MLX reads the slab in place already, and the
    /// pass's own wait made the pass slower there (0.619 against 0.670 s,
    /// `49859615382` against `49859699913`).
    public static func isEnabledByDefault(expertsUseSlab: Bool) -> Bool { !expertsUseSlab }

    /// Whether a run has the pass: what it states (`MINIRUN_V41_NATIVE`, nil
    /// when it states nothing), else the default for its expert source.
    public static func isEnabled(stated: Bool?, expertsUseSlab: Bool) -> Bool {
        stated ?? isEnabledByDefault(expertsUseSlab: expertsUseSlab)
    }

    /// The schedule a run that states nothing gets.
    public static let defaultSchedule = Schedule.afterReads

    /// `MINIRUN_V41_NATIVE`: `1`, `true` or `yes` on, `0`, `false` or `no`
    /// off, nil when unset or anything else. Read by a run that claims the
    /// environment (`DeepSeekV41Instruments`), never by the App.
    public static let environmentSetting: Bool? = flag("MINIRUN_V41_NATIVE")

    /// `MINIRUN_V41_NATIVE_OVERLAP`: `1` ``Schedule/withReads``, `0`
    /// ``Schedule/afterReads``, nil when unset; read as
    /// ``environmentSetting`` is.
    public static let overlapSetting: Schedule? = flag("MINIRUN_V41_NATIVE_OVERLAP").map {
        $0 ? .withReads : .afterReads
    }

    private static func flag(_ name: String) -> Bool? {
        guard let raw = getenv(name) else { return nil }
        switch String(cString: raw).trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "1", "true", "yes": return true
        case "0", "false", "no": return false
        default: return nil
        }
    }

    /// The most routed slots a token may have: the scratch is sized for it.
    static let maximumSlots = 16

    /// How long one wait sleeps before it looks at the command buffer again.
    static let waitTimeoutMilliseconds = 100

    public var schedule: Schedule

    let runtime: NativeMetalRuntime
    let hiddenSize: Int
    let intermediateSize: Int
    let slotCapacity: Int
    private let actQuant: MTLComputePipelineState
    private let qmvFast: MTLComputePipelineState
    private let qmvGeneral: MTLComputePipelineState
    private let swiGLU: MTLComputePipelineState
    private let sumSlots: MTLComputePipelineState
    private let hiddenBuffer: MTLBuffer
    private let roundedBuffer: MTLBuffer
    private let gateBuffer: MTLBuffer
    private let upBuffer: MTLBuffer
    private let activationBuffer: MTLBuffer
    private let downBuffer: MTLBuffer
    private let outputBuffer: MTLBuffer
    private let scratchBytesHeld: UInt64
    private let statsLock = NSLock()
    private var counters = Stats()

    public var stats: Stats {
        statsLock.lock()
        defer { statsLock.unlock() }
        return counters
    }

    /// The pass's own buffers at `config`'s geometry: the activation in and
    /// rounded, each slot's three products and its SwiGLU, and the sum.
    public static func scratchBytes(config: DeepSeekV41Config) -> UInt64 {
        scratchBytes(
            hidden: config.hiddenSize, intermediate: config.expertIntermediateSize,
            slots: config.expertsPerToken)
    }

    /// What the pass's runtime holds beside its scratch: the library compiled
    /// from source, its pipelines and its queue. Making the pass grew
    /// `phys_footprint` by 1,327,128 B, scratch included, in the M1 Max run
    /// `49859699913` (``madeFootprintBytes``, printed by every run); the
    /// allowance is three times that. A run lends it from its envelope
    /// beside the dense read-ahead (`DeepSeekV41ProductMemoryBudget.lendsNativePass`);
    /// as a term of the plan it refused the 3.41 GB floor, at 32 MiB in the
    /// M1 Max run `49863169321` and at 4 MiB for the floor's own 768 + 256
    /// conversation.
    public static let runtimeAllowanceBytes: UInt64 = 4 << 20

    /// Everything a run with the pass holds for the pass, at `config`'s
    /// geometry: ``scratchBytes(config:)`` and ``runtimeAllowanceBytes``.
    public static func heldBytes(config: DeepSeekV41Config) -> UInt64 {
        scratchBytes(config: config) + runtimeAllowanceBytes
    }

    static func scratchBytes(hidden: Int, intermediate: Int, slots: Int) -> UInt64 {
        let bf16 = 2
        let bytes =
            2 * hidden * bf16  // activation in, rounded
            + 3 * slots * intermediate * bf16  // gate, up, SwiGLU
            + slots * hidden * bf16  // w2 products
            + hidden * 4  // the routed sum
        return UInt64(bytes)
    }

    /// Nil when there is no Metal device or the kernels do not compile; the
    /// model then keeps its MLX path everywhere.
    public convenience init?(
        config: DeepSeekV41Config, schedule: Schedule = DeepSeekV41NativePass.defaultSchedule,
        device: MTLDevice? = MTLCreateSystemDefaultDevice()
    ) {
        self.init(
            hidden: config.hiddenSize, intermediate: config.expertIntermediateSize,
            slots: config.expertsPerToken, schedule: schedule, device: device)
    }

    init?(
        hidden: Int, intermediate: Int, slots: Int, schedule: Schedule = .afterReads,
        device: MTLDevice?
    ) {
        let footprintBefore = ProcessFootprint.current()?.footprintBytes
        guard hidden > 0, intermediate > 0, hidden.isMultiple(of: 32),
            intermediate.isMultiple(of: 32), (1...Self.maximumSlots).contains(slots),
            let runtime = NativeMetalRuntime(
                label: "minirun.v41-native", source: DeepSeekV41NativeKernels.source,
                device: device)
        else { return nil }
        do {
            self.schedule = schedule
            self.runtime = runtime
            self.hiddenSize = hidden
            self.intermediateSize = intermediate
            self.slotCapacity = slots
            self.scratchBytesHeld = Self.scratchBytes(
                hidden: hidden, intermediate: intermediate, slots: slots)
            actQuant = try runtime.pipeline("v41n_fp8_act_quant_32")
            qmvFast = try runtime.pipeline("v41n_mxfp4_qmv_fast")
            qmvGeneral = try runtime.pipeline("v41n_mxfp4_qmv")
            swiGLU = try runtime.pipeline("v41n_moe_swiglu_fp8_quant_32")
            sumSlots = try runtime.pipeline("v41n_sum_slots")
            hiddenBuffer = try runtime.makeResidentBuffer(length: hidden * 2, label: "v41n.hidden")
            roundedBuffer = try runtime.makeResidentBuffer(
                length: hidden * 2, label: "v41n.rounded")
            gateBuffer = try runtime.makeResidentBuffer(
                length: slots * intermediate * 2, label: "v41n.gate")
            upBuffer = try runtime.makeResidentBuffer(
                length: slots * intermediate * 2, label: "v41n.up")
            activationBuffer = try runtime.makeResidentBuffer(
                length: slots * intermediate * 2, label: "v41n.swiglu")
            downBuffer = try runtime.makeResidentBuffer(
                length: slots * hidden * 2, label: "v41n.down")
            outputBuffer = try runtime.makeResidentBuffer(length: hidden * 4, label: "v41n.sum")
        } catch {
            return nil
        }
        runtime.pipelineCache.flush()
        if let footprintBefore, let after = ProcessFootprint.current()?.footprintBytes {
            madeFootprintBytes = after > footprintBefore ? after - footprintBefore : 0
        }
    }

    /// How much `phys_footprint` grew while the pass was made: its library,
    /// pipelines, queue and scratch. Checked against
    /// ``runtimeAllowanceBytes`` in the run's record.
    public private(set) var madeFootprintBytes: UInt64?

    /// One decode pass of the model ran with the pass in place.
    func recordDecodePass() { record { $0.decodePasses += 1 } }

    /// The run record's line: what ran natively, what fell back to MLX, each
    /// a decode pass, so a run that silently fell back reads as one.
    public func recordLine() -> String {
        let stats = self.stats
        func each(_ count: Int) -> String {
            stats.decodePasses > 0
                ? String(format: "%.1f", Double(count) / Double(stats.decodePasses)) : "n/a"
        }
        return "[v41-native] schedule \(schedule.rawValue); \(stats.decodePasses) decode passes; "
            + "routed blocks native \(stats.nativeBlocks) (\(each(stats.nativeBlocks)) a pass), "
            + "on MLX \(stats.fallbackBlocks) (\(each(stats.fallbackBlocks)) a pass), "
            + "prefill \(stats.prefillBlocks); command buffers \(stats.commandBuffers) "
            + "(\(each(stats.commandBuffers)) a pass); most entries pinned \(stats.mostPinned); "
            + "buffers wrapped \(stats.wraps); footprint when made "
            + "\(madeFootprintBytes.map { "+\($0) B" } ?? "n/a") against an allowance of "
            + "\(Self.runtimeAllowanceBytes + scratchBytesHeld) B"
    }

    // MARK: - The routed sublayer

    /// `DeepSeekV41MoE.evaluate(...).combined` for one token, with the routed
    /// experts computed natively; nil, before any work, when this block is
    /// one the pass does not serve.
    func evaluateMoE(
        _ input: MLXArray,
        selection: DeepSeekV41Router.Selection,
        swiGLULimit: Float,
        source: DeepSeekV41RoutedExpertSource,
        sharedGate: BlockFP8Weights,
        sharedDown: BlockFP8Weights,
        sharedUp: BlockFP8Weights,
        activation: DeepSeekV41ExpertActivation,
        diagnostics: DeepSeekV4Diagnostics,
        phaseAccounting: DeepSeekV4PhaseAccounting?
    ) throws -> MLXArray? {
        guard selection.ids.count == 1, input.ndim == 2, input.shape[0] == 1 else {
            record { $0.prefillBlocks += 1 }
            return nil
        }
        guard let native = source as? DeepSeekV41NativeExpertSource,
            let plan = try plan(
                input, selection: selection, swiGLULimit: swiGLULimit, source: native,
                activation: activation)
        else {
            record { $0.fallbackBlocks += 1 }
            return nil
        }
        let schedule = self.schedule
        return try autoreleasepool { () -> MLXArray? in
            let preRounded = try activation.applied(
                input, diagnostics: diagnostics, phaseAccounting: phaseAccounting)
            let shared = try DeepSeekV41SharedExpert.forward(
                input, gate: sharedGate, down: sharedDown, up: sharedUp,
                swiGLULimit: swiGLULimit, activation: activation,
                preRoundedInput: preRounded, diagnostics: diagnostics, stream: .default)
            // As `DeepSeekV41MoE.evaluate` when overlapping: the shared expert
            // runs while the routed experts wait on their reads. After the
            // reads it is evaluated with the next block's router.
            if schedule == .withReads { MLX.asyncEval(shared) }
            let routed: MLXArray
            do {
                routed = try measuringExpertExpression(phaseAccounting) {
                    try routedSum(
                        input, plan: plan, source: native, schedule: schedule,
                        diagnostics: diagnostics, phaseAccounting: phaseAccounting)
                }
            } catch is NativeMetalRuntimeError {
                // Metal could not run this block (no buffer, a mapping refused,
                // a command buffer that failed). Every pin is released by now,
                // so the MLX path reads the block again from its source.
                record { $0.fallbackBlocks += 1 }
                return nil
            }
            record { $0.nativeBlocks += 1 }
            // `y.type_as(x)` last, after the shared expert, as the MLX path does.
            return (routed + shared).asType(input.dtype)
        }
    }

    /// What one block's routed sublayer runs, checked before anything is read.
    struct Plan {
        let ids: [Int]
        let weights: [Float]
        let swiGLULimit: Float
        let gateUp: DeepSeekV41NativeExpertLayout
        let down: DeepSeekV41NativeExpertLayout
        /// Slots a command buffer takes at once: all of them unless the source
        /// cannot pin three entries a slot for every slot.
        let slotsAtOnce: Int
    }

    func plan(
        _ input: MLXArray, selection: DeepSeekV41Router.Selection, swiGLULimit: Float,
        source: DeepSeekV41NativeExpertSource, activation: DeepSeekV41ExpertActivation
    ) throws -> Plan? {
        // The MLX path's fused SwiGLU is what the native kernel ports; with it
        // switched off MLX composes the step from other operators.
        guard activation == .referenceFP8,
            DeepSeekV41MetalKernels.isFusedGroupEnabled(.moe),
            DeepSeekV41MetalKernels.usesMetal(.default),
            input.ndim == 2, input.shape == [1, hiddenSize], input.dtype == .bfloat16,
            selection.ids.count == 1, selection.weightValues.count == 1,
            let ids = selection.ids.first, let weights = selection.weightValues.first,
            !ids.isEmpty, ids.count <= slotCapacity, weights.count == ids.count,
            swiGLULimit.isFinite, swiGLULimit >= 0
        else { return nil }
        return try plan(ids: ids, weights: weights, swiGLULimit: swiGLULimit, source: source)
    }

    /// The plan of one token's routed sublayer from its ids and weights.
    func plan(
        ids: [Int], weights: [Float], swiGLULimit: Float, source: DeepSeekV41NativeExpertSource
    ) throws -> Plan? {
        let pins = source.nativePinCapacity
        guard pins >= 3 else { return nil }
        var gateUp: DeepSeekV41NativeExpertLayout?
        var down: DeepSeekV41NativeExpertLayout?
        for expert in ids {
            for projection in DeepSeekV41ExpertProjection.allCases {
                let layout = try source.nativeLayout(expert, projection: projection)
                let (rows, columns) =
                    projection == .down
                    ? (hiddenSize, intermediateSize) : (intermediateSize, hiddenSize)
                guard layout.rows == rows, layout.columns == columns,
                    layout.packedBytes == rows * columns / 2,
                    layout.scaleBytes == rows * columns / 32
                else { return nil }
                if projection == .down {
                    if down == nil { down = layout }
                } else if gateUp == nil {
                    gateUp = layout
                }
            }
        }
        guard let gateUp, let down, Self.kernelTakes(rows: gateUp.rows, columns: gateUp.columns),
            Self.kernelTakes(rows: down.rows, columns: down.columns)
        else { return nil }
        return Plan(
            ids: ids, weights: weights, swiGLULimit: swiGLULimit, gateUp: gateUp, down: down,
            slotsAtOnce: Swift.min(ids.count, pins / 3))
    }

    /// The product kernels take at least 8 output rows and whole groups of 32.
    static func kernelTakes(rows: Int, columns: Int) -> Bool {
        rows >= 8 && columns > 0 && columns.isMultiple(of: 32)
    }

    /// MLX's `gather_qmv` picks its fast form on the same two conditions.
    static func usesFastProduct(rows: Int, columns: Int) -> Bool {
        rows.isMultiple(of: 8) && columns.isMultiple(of: 512)
    }

    /// The three entries of `slot`, `w1`, `w3` and `w2`.
    private static func entries(_ expert: Int) -> [DeepSeekV41NativeEntry] {
        [
            DeepSeekV41NativeEntry(expert: expert, projection: .gate),
            DeepSeekV41NativeEntry(expert: expert, projection: .up),
            DeepSeekV41NativeEntry(expert: expert, projection: .down),
        ]
    }

    /// The routed sum, `[1, hidden]` float32, as `sum(perExpert, axis: 1)`.
    func routedSum(
        _ input: MLXArray, plan: Plan, source: DeepSeekV41NativeExpertSource,
        schedule: Schedule? = nil,
        diagnostics: DeepSeekV4Diagnostics, phaseAccounting: DeepSeekV4PhaseAccounting?
    ) throws -> MLXArray {
        try source.willServeNatively(plan.ids, recordsRoutedSet: true)
        let data = input.asData(access: .noCopyIfContiguous)
        guard data.data.count == hiddenSize * 2 else {
            throw DeepSeekV41Error.experts(
                "native pass: the routed input holds \(data.data.count) bytes, not "
                    + "\(hiddenSize * 2)")
        }
        data.data.withUnsafeBytes { raw in
            hiddenBuffer.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
        }

        let slots = plan.ids.count
        // The order the block's read-ahead queued them: ascending expert id.
        // Each slot writes its own rows and the sum reads them in slot order,
        // so the order work is encoded in never moves a bit.
        let order = plan.ids.indices.sorted { plan.ids[$0] < plan.ids[$1] }
        var run = Run(pass: self)
        // Whatever happens below, no pinned entry is let go while a committed
        // command buffer may still read it.
        defer { run.finish() }

        if (schedule ?? self.schedule) == .withReads, plan.slotsAtOnce == slots {
            try overlapped(order: order, plan: plan, source: source, run: &run)
        } else {
            try afterReads(order: order, plan: plan, source: source, run: &run)
        }
        try waitingForExpertGather(phaseAccounting) { try run.waitForLast() }
        record { $0.commandBuffers += run.commandBuffers }

        if diagnostics.validateFiniteness {
            // The MLX path's check on the SwiGLU it hands to w2.
            let values = activationBuffer.contents().bindMemory(
                to: UInt16.self, capacity: slots * intermediateSize)
            for index in 0..<(slots * intermediateSize) where (values[index] & 0x7F80) == 0x7F80 {
                throw DeepSeekV4Error.attention("FP8 activation input contains a non-finite value")
            }
        }
        let sum = outputBuffer.contents().bindMemory(to: Float.self, capacity: hiddenSize)
        return MLXArray(UnsafeBufferPointer(start: sum, count: hiddenSize), [1, hiddenSize])
    }

    /// Every entry first, in as few command buffers as the source's pins
    /// allow: one when it can pin the whole block.
    private func afterReads(
        order: [Int], plan: Plan, source: DeepSeekV41NativeExpertSource, run: inout Run
    ) throws {
        let slots = order.count
        var start = 0
        var rounded = false
        while start < slots {
            let chunk = Array(order[start..<Swift.min(slots, start + plan.slotsAtOnce)])
            let last = start + chunk.count == slots
            let entries = chunk.flatMap { Self.entries(plan.ids[$0]) }
            // Waiting, a source gives every entry (``Run/take``), so no
            // position moves.
            let taken = try run.take(entries, from: source, waiting: true, wrap: wrap)
                .compactMap { $0 }
            let buffer = try run.makeCommandBuffer()
            let encoder = try Self.concurrentEncoder(buffer)
            var units = [Unit]()
            for (index, slot) in chunk.enumerated() {
                units.append(
                    Unit(
                        slot: slot, gate: taken[3 * index], up: taken[3 * index + 1],
                        down: taken[3 * index + 2]))
            }
            encode(encoder, units: units, plan: plan, rounding: !rounded, summing: last ? slots : nil)
            rounded = true
            encoder.endEncoding()
            run.commit(buffer)
            if !last {
                // The next chunk's pins need these back.
                try run.waitForLast()
                run.releaseAll()
            }
            start += chunk.count
        }
    }

    /// The entries resident now go to the GPU while the rest are read; then
    /// the rest. At most two command buffers.
    private func overlapped(
        order: [Int], plan: Plan, source: DeepSeekV41NativeExpertSource, run: inout Run
    ) throws {
        let entries = order.flatMap { Self.entries(plan.ids[$0]) }
        let ready = try run.take(entries, from: source, waiting: false, wrap: wrap)
        var first = [Unit]()
        var rest = [(slot: Int, index: Int)]()
        for (index, slot) in order.enumerated() {
            if let gate = ready[3 * index], let up = ready[3 * index + 1],
                let down = ready[3 * index + 2]
            {
                first.append(Unit(slot: slot, gate: gate, up: up, down: down))
            } else {
                rest.append((slot, index))
            }
        }
        if !first.isEmpty {
            let buffer = try run.makeCommandBuffer()
            let encoder = try Self.concurrentEncoder(buffer)
            encode(
                encoder, units: first, plan: plan, rounding: true,
                summing: rest.isEmpty ? order.count : nil)
            encoder.endEncoding()
            run.commit(buffer)
            if rest.isEmpty { return }
        }
        // An entry of a slot that is partly ready is taken again below; the
        // pin taken now is not needed.
        var missing = [DeepSeekV41NativeEntry]()
        var reuse = [Int: DeepSeekV41NativeExpertBytes]()
        for (slot, index) in rest {
            for (offset, entry) in Self.entries(plan.ids[slot]).enumerated() {
                if let bytes = ready[3 * index + offset] {
                    reuse[missing.count] = bytes
                }
                missing.append(entry)
            }
        }
        let wanted = missing.indices.filter { reuse[$0] == nil }
        let read = try run.take(wanted.map { missing[$0] }, from: source, waiting: true, wrap: wrap)
        var bytes = [DeepSeekV41NativeExpertBytes?](repeating: nil, count: missing.count)
        for (position, index) in wanted.enumerated() { bytes[index] = read[position] }
        for (index, kept) in reuse { bytes[index] = kept }
        var units = [Unit]()
        for (position, item) in rest.enumerated() {
            guard let gate = bytes[3 * position], let up = bytes[3 * position + 1],
                let down = bytes[3 * position + 2]
            else {
                throw DeepSeekV41Error.experts("native pass: a source left an entry it was asked for")
            }
            units.append(Unit(slot: item.slot, gate: gate, up: up, down: down))
        }
        let buffer = try run.makeCommandBuffer()
        let encoder = try Self.concurrentEncoder(buffer)
        encode(
            encoder, units: units, plan: plan, rounding: first.isEmpty, summing: order.count)
        encoder.endEncoding()
        run.commit(buffer)
    }

    private var wrap: DeepSeekV41NativeWrap {
        { [runtime] pointer, count in
            let wrapped = runtime.wrapNoCopy(pointer, count: count)
            if wrapped != nil { self.record { $0.wraps += 1 } }
            return wrapped
        }
    }

    /// One routed slot's three entries.
    private struct Unit {
        let slot: Int
        let gate: DeepSeekV41NativeExpertBytes
        let up: DeepSeekV41NativeExpertBytes
        let down: DeepSeekV41NativeExpertBytes
    }

    /// One block's command buffers and pins.
    private struct Run {
        let pass: DeepSeekV41NativePass
        var pinned = [DeepSeekV41NativeExpertBytes]()
        var committed = [(buffer: MTLCommandBuffer, done: DispatchSemaphore)]()
        var commandBuffers = 0

        init(pass: DeepSeekV41NativePass) { self.pass = pass }

        mutating func take(
            _ entries: [DeepSeekV41NativeEntry], from source: DeepSeekV41NativeExpertSource,
            waiting: Bool, wrap: DeepSeekV41NativeWrap
        ) throws -> [DeepSeekV41NativeExpertBytes?] {
            guard !entries.isEmpty else { return [] }
            let taken = try source.nativeTake(entries, waiting: waiting, wrap: wrap)
            guard taken.count == entries.count, !waiting || !taken.contains(where: { $0 == nil })
            else {
                for bytes in taken { bytes?.release() }
                throw DeepSeekV41Error.experts(
                    "native pass: a source gave \(taken.count) entries for \(entries.count)")
            }
            pinned += taken.compactMap { $0 }
            // The products read the packed run two bytes at a time.
            if taken.contains(where: { $0.map { !$0.packedOffset.isMultiple(of: 4) } ?? false }) {
                throw NativeMetalRuntimeError.wrap("an expert's packed run is not 4-byte aligned")
            }
            let held = pinned.count
            pass.record { $0.mostPinned = Swift.max($0.mostPinned, held) }
            return taken
        }

        func makeCommandBuffer() throws -> MTLCommandBuffer {
            // Retained: unretained buffers hung Qwen4's pass 3/3 on the M1 Max
            // and gained nothing once they ran (`2026-12-15-qwen4-native-queue-
            // and-kernel-squeezes.md`).
            guard let buffer = pass.runtime.queue.makeCommandBuffer() else {
                throw NativeMetalRuntimeError.commandBuffer("the queue gave no command buffer")
            }
            return buffer
        }

        mutating func commit(_ buffer: MTLCommandBuffer) {
            let done = DispatchSemaphore(value: 0)
            buffer.addCompletedHandler { _ in done.signal() }
            buffer.commit()
            committed.append((buffer, done))
            commandBuffers += 1
        }

        /// Waits for the last committed buffer, which the queue finishes after
        /// every earlier one, looking at its status every 100 ms: a buffer that
        /// failed is reported, not waited on forever.
        func waitForLast() throws {
            guard let last = committed.last else { return }
            try Self.wait(last.buffer, last.done)
            for earlier in committed.dropLast() where earlier.buffer.status == .error {
                throw NativeMetalRuntimeError.commandBuffer(
                    "a routed experts' command buffer failed: "
                        + "\(earlier.buffer.error.map { "\($0)" } ?? "no error")")
            }
        }

        static func wait(_ buffer: MTLCommandBuffer, _ done: DispatchSemaphore) throws {
            while buffer.status != .completed, buffer.status != .error {
                _ = done.wait(
                    timeout: .now()
                        + .milliseconds(DeepSeekV41NativePass.waitTimeoutMilliseconds))
            }
            guard buffer.status == .completed else {
                throw NativeMetalRuntimeError.commandBuffer(
                    "the routed experts' command buffer ended \(buffer.status.rawValue): "
                        + "\(buffer.error.map { "\($0)" } ?? "no error")")
            }
        }

        mutating func releaseAll() {
            for bytes in pinned { bytes.release() }
            pinned.removeAll(keepingCapacity: true)
        }

        /// Every committed buffer completed or failed, then every pin back.
        mutating func finish() {
            for (buffer, done) in committed {
                try? Self.wait(buffer, done)
            }
            committed.removeAll()
            releaseAll()
        }
    }

    // MARK: - Encoding

    private static func concurrentEncoder(_ buffer: MTLCommandBuffer) throws
        -> MTLComputeCommandEncoder
    {
        guard let encoder = buffer.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw NativeMetalRuntimeError.commandBuffer("no compute encoder")
        }
        return encoder
    }

    /// The round trip if asked, every unit's `w1`, `w3`, SwiGLU and `w2`, and
    /// the sum over `summing` slots if asked: one stage at a time, the
    /// dispatches of a stage free to overlap.
    private func encode(
        _ encoder: MTLComputeCommandEncoder, units: [Unit], plan: Plan, rounding: Bool,
        summing: Int?
    ) {
        if rounding {
            encodeActivationRound(encoder)
            encoder.memoryBarrier(scope: .buffers)
        }
        let rowBytes = intermediateSize * 2
        for unit in units {
            encodeProduct(
                encoder, packed: unit.gate.packed, packedOffset: unit.gate.packedOffset,
                scales: unit.gate.scales, scaleOffset: unit.gate.scaleOffset,
                layout: plan.gateUp, input: roundedBuffer, inputOffset: 0, output: gateBuffer,
                outputOffset: unit.slot * rowBytes)
            encodeProduct(
                encoder, packed: unit.up.packed, packedOffset: unit.up.packedOffset,
                scales: unit.up.scales, scaleOffset: unit.up.scaleOffset,
                layout: plan.gateUp, input: roundedBuffer, inputOffset: 0, output: upBuffer,
                outputOffset: unit.slot * rowBytes)
        }
        encoder.memoryBarrier(scope: .buffers)
        for unit in units {
            encodeSwiGLU(
                encoder, offset: unit.slot * rowBytes, weight: plan.weights[unit.slot],
                limit: plan.swiGLULimit)
        }
        encoder.memoryBarrier(scope: .buffers)
        for unit in units {
            encodeProduct(
                encoder, packed: unit.down.packed, packedOffset: unit.down.packedOffset,
                scales: unit.down.scales, scaleOffset: unit.down.scaleOffset,
                layout: plan.down, input: activationBuffer,
                inputOffset: unit.slot * intermediateSize * 2, output: downBuffer,
                outputOffset: unit.slot * hiddenSize * 2)
        }
        if let summing {
            encoder.memoryBarrier(scope: .buffers)
            encodeSum(encoder, slots: summing)
        }
    }

    private func encodeActivationRound(_ encoder: MTLComputeCommandEncoder) {
        encoder.setComputePipelineState(actQuant)
        encoder.setBuffer(hiddenBuffer, offset: 0, index: 0)
        encoder.setBuffer(roundedBuffer, offset: 0, index: 1)
        var blocks = UInt32(hiddenSize / 32)
        encoder.setBytes(&blocks, length: 4, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: (Int(blocks) + 3) / 4, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    private func encodeProduct(
        _ encoder: MTLComputeCommandEncoder, packed: MTLBuffer, packedOffset: Int,
        scales: MTLBuffer, scaleOffset: Int, layout: DeepSeekV41NativeExpertLayout,
        input: MTLBuffer, inputOffset: Int, output: MTLBuffer, outputOffset: Int
    ) {
        Self.encodeProduct(
            encoder,
            pipeline: Self.usesFastProduct(rows: layout.rows, columns: layout.columns)
                ? qmvFast : qmvGeneral,
            packed: packed, packedOffset: packedOffset, scales: scales,
            scaleOffset: scaleOffset, rows: layout.rows, columns: layout.columns,
            input: input, inputOffset: inputOffset, output: output, outputOffset: outputOffset)
    }

    static func encodeProduct(
        _ encoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState,
        packed: MTLBuffer, packedOffset: Int, scales: MTLBuffer, scaleOffset: Int,
        rows: Int, columns: Int,
        input: MTLBuffer, inputOffset: Int, output: MTLBuffer, outputOffset: Int
    ) {
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(packed, offset: packedOffset, index: 0)
        encoder.setBuffer(scales, offset: scaleOffset, index: 1)
        encoder.setBuffer(input, offset: inputOffset, index: 2)
        encoder.setBuffer(output, offset: outputOffset, index: 3)
        var inSize = Int32(columns)
        var outSize = Int32(rows)
        encoder.setBytes(&inSize, length: 4, index: 4)
        encoder.setBytes(&outSize, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: (rows + 7) / 8, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 2, depth: 1))
    }

    private func encodeSwiGLU(
        _ encoder: MTLComputeCommandEncoder, offset: Int, weight: Float, limit: Float
    ) {
        encoder.setComputePipelineState(swiGLU)
        encoder.setBuffer(gateBuffer, offset: offset, index: 0)
        encoder.setBuffer(upBuffer, offset: offset, index: 1)
        encoder.setBuffer(activationBuffer, offset: offset, index: 2)
        var routingWeight = weight
        var swiGLULimit = limit
        var blocks = UInt32(intermediateSize / 32)
        encoder.setBytes(&routingWeight, length: 4, index: 3)
        encoder.setBytes(&swiGLULimit, length: 4, index: 4)
        encoder.setBytes(&blocks, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: (Int(blocks) + 3) / 4, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    /// `out[c] = sum over slots of down[slot, c]`, in MLX's column order.
    private func encodeSum(_ encoder: MTLComputeCommandEncoder, slots: Int) {
        encoder.setComputePipelineState(sumSlots)
        encoder.setBuffer(downBuffer, offset: 0, index: 0)
        encoder.setBuffer(outputBuffer, offset: 0, index: 1)
        var width = UInt32(hiddenSize)
        var count = UInt32(slots)
        encoder.setBytes(&width, length: 4, index: 2)
        encoder.setBytes(&count, length: 4, index: 3)
        encoder.dispatchThreads(
            MTLSize(width: hiddenSize, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// The slot sum alone, over bfloat16 bits given slot by slot.
    func sumOfSlots(_ values: [UInt16], slots: Int) throws -> [Float] {
        precondition(values.count == slots * hiddenSize && slots <= slotCapacity)
        values.withUnsafeBytes {
            downBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
        }
        var run = Run(pass: self)
        defer { run.finish() }
        let buffer = try run.makeCommandBuffer()
        let encoder = try Self.concurrentEncoder(buffer)
        encodeSum(encoder, slots: slots)
        encoder.endEncoding()
        run.commit(buffer)
        try run.waitForLast()
        let out = outputBuffer.contents().bindMemory(to: Float.self, capacity: hiddenSize)
        return Array(UnsafeBufferPointer(start: out, count: hiddenSize))
    }

    fileprivate func downBufferContents(count: Int) -> [UInt16] {
        let values = downBuffer.contents().bindMemory(to: UInt16.self, capacity: count)
        return Array(UnsafeBufferPointer(start: values, count: count))
    }

    fileprivate func record(_ change: (inout Stats) -> Void) {
        statsLock.lock()
        change(&counters)
        statsLock.unlock()
    }
}

// MARK: - For the tests

extension DeepSeekV41NativePass {
    /// Each routed slot's `w2` product from the last routed sum, as bfloat16
    /// bits, slot by slot.
    func lastSlotProducts(slots: Int) -> [[UInt16]] {
        let values = downBufferContents(count: slots * hiddenSize)
        return (0..<slots).map { Array(values[($0 * hiddenSize)..<(($0 + 1) * hiddenSize)]) }
    }

    /// One MXFP4 product `W x` on the pass's queue: `x` as bfloat16 bits,
    /// the result as float32, rounded to bfloat16 first unless `float32`.
    func product(
        packed: [UInt8], scales: [UInt8], rows: Int, columns: Int, input: [UInt16],
        float32: Bool
    ) throws -> [Float] {
        precondition(packed.count == rows * columns / 2 && scales.count == rows * columns / 32)
        precondition(input.count == columns && Self.kernelTakes(rows: rows, columns: columns))
        let fast = Self.usesFastProduct(rows: rows, columns: columns)
        let pipeline = try runtime.pipeline(
            (fast ? "v41n_mxfp4_qmv_fast" : "v41n_mxfp4_qmv") + (float32 ? "_f32" : ""))
        let device = runtime.device
        guard let weights = device.makeBuffer(length: packed.count + scales.count),
            let x = device.makeBuffer(length: columns * 2),
            let y = device.makeBuffer(length: rows * 4)
        else { throw NativeMetalRuntimeError.allocation("a test product", rows * columns) }
        packed.withUnsafeBytes {
            weights.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
        }
        scales.withUnsafeBytes {
            (weights.contents() + packed.count).copyMemory(
                from: $0.baseAddress!, byteCount: $0.count)
        }
        input.withUnsafeBytes { x.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        var run = Run(pass: self)
        defer { run.finish() }
        let buffer = try run.makeCommandBuffer()
        let encoder = try Self.concurrentEncoder(buffer)
        Self.encodeProduct(
            encoder, pipeline: pipeline, packed: weights, packedOffset: 0, scales: weights,
            scaleOffset: packed.count, rows: rows, columns: columns, input: x, inputOffset: 0,
            output: y, outputOffset: 0)
        encoder.endEncoding()
        run.commit(buffer)
        try run.waitForLast()
        if float32 {
            let out = y.contents().bindMemory(to: Float.self, capacity: rows)
            return Array(UnsafeBufferPointer(start: out, count: rows))
        }
        let out = y.contents().bindMemory(to: UInt16.self, capacity: rows)
        return (0..<rows).map { Float(bitPattern: UInt32(out[$0]) << 16) }
    }
}

// MARK: - The layer chain's routed sublayer

extension DeepSeekV41NativePass {
    /// The bfloat16 `[hidden]` input the routed products read. The layer
    /// chain (``DeepSeekV41NativeChain``) writes its FFN input here.
    var chainInput: MTLBuffer { hiddenBuffer }

    /// The routed sum, float32 `[hidden]`, once a chained buffer completes.
    var chainRoutedSum: MTLBuffer { outputBuffer }

    /// Encodes one token's routed sublayer into `buffer` for the layer chain:
    /// every entry pinned first (waiting for its read), then the products and
    /// the slot sum, exactly as ``routedSum(_:plan:source:schedule:diagnostics:phaseAccounting:)``
    /// encodes them after the reads. Returns the pins, which the caller
    /// releases once `buffer` has completed, or nil when the source cannot
    /// pin the whole token at once (nothing is then pinned).
    func encodeChainRouted(
        ids: [Int], weights: [Float], swiGLULimit: Float,
        source: DeepSeekV41NativeExpertSource, into buffer: MTLCommandBuffer
    ) throws -> [DeepSeekV41NativeExpertBytes]? {
        guard ids.count <= slotCapacity, weights.count == ids.count,
            let plan = try plan(
                ids: ids, weights: weights, swiGLULimit: swiGLULimit, source: source),
            plan.slotsAtOnce == ids.count
        else { return nil }
        try source.willServeNatively(ids, recordsRoutedSet: true)
        let order = ids.indices.sorted { ids[$0] < ids[$1] }
        var run = Run(pass: self)
        var handedOver = false
        defer { if !handedOver { run.releaseAll() } }
        let entries = order.flatMap { Self.entries(ids[$0]) }
        let taken = try run.take(entries, from: source, waiting: true, wrap: wrap)
            .compactMap { $0 }
        let encoder = try Self.concurrentEncoder(buffer)
        var units = [Unit]()
        for (index, slot) in order.enumerated() {
            units.append(
                Unit(
                    slot: slot, gate: taken[3 * index], up: taken[3 * index + 1],
                    down: taken[3 * index + 2]))
        }
        encode(encoder, units: units, plan: plan, rounding: true, summing: ids.count)
        encoder.endEncoding()
        record { $0.nativeBlocks += 1 }
        handedOver = true
        return run.pinned
    }
}

import Foundation
import MLX
import StorageCore

/// How a ``DeepSeekV41Model`` profiles its passes, in the form
/// ``Qwen4ProfileMode`` has.
///
/// - `off`: no profile; the pass takes no timestamps (the product's mode).
/// - `timed`: timestamps at the points the pass already has. MLX is lazy, so a
///   phase that only builds a graph is charged almost nothing, and the GPU
///   work of everything since the last forcing point lands on the phase that
///   forces it (the router's read-back, an operand build, a head window).
/// - `forced`: as `timed`, and each phase's outputs are evaluated before it is
///   charged, so GPU time lands on the phase that queued it. The extra forcing
///   points are counted, so their cost can be read off against `timed`.
public enum DeepSeekV41ProfileMode: String, Sendable, Codable, CaseIterable {
    case off
    case timed
    case forced

    /// `MINIRUN_V41_PROFILE`: unset or empty is `off`; anything but the three
    /// names is refused, as every other arm knob is.
    public static let environmentKey = "MINIRUN_V41_PROFILE"

    public static func fromEnvironment(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> DeepSeekV41ProfileMode {
        guard let raw = environment[environmentKey], !raw.isEmpty else { return .off }
        guard let mode = DeepSeekV41ProfileMode(rawValue: raw) else {
            throw DeepSeekV41Error.configuration(
                "\(environmentKey)=\(raw); expected off, timed or forced")
        }
        return mode
    }
}

/// Where one V4.1 pass's wall time goes (profiling only).
///
/// The pass charges contiguous spans of its own thread to phases: each
/// ``charge(_:forcing:)`` takes the time since the previous one, so the phases
/// of a pass sum to its seconds by construction. Work measured inside a span
/// (the dense `pread`s, the pool's waits and copies, the head's reads) is
/// carved out of the span that contains it with ``carve(_:nanoseconds:)``.
/// The pool's reader threads run beside the pass and are not in the sum;
/// ``DeepSeekV41ExpertReadTimings`` reports them per pass.
public final class DeepSeekV41DecodeProfile: @unchecked Sendable {

    public enum Phase: String, CaseIterable, Codable, Sendable {
        /// The Engram row addresses hashed from the token ids.
        case engramHash
        /// The Engram pages read, before block 0.
        case engramRead
        /// Embedding rows read and expanded into the residual streams.
        case embedding
        /// A streamed block's dense matrices and vectors: the `pread`s.
        case densePread
        /// Waiting for the read-ahead of this block's dense tensors to finish.
        case denseReadAheadWait
        /// Adopting the read tiles as FP8 weights: the finiteness memo and the
        /// scale expansion.
        case denseAdoption
        /// The rest of acquiring a block: opening each file under the
        /// authority, buffers, vector arrays, the budget sentry; for a pinned
        /// block, the lookup.
        case blockLoadOther
        /// Engram on the expanded stream (blocks 1 and 14).
        case engram
        /// The hyper-connection mixer and norm before attention.
        case attentionMix
        /// Attention, with its compressor, indexer (and its read-back) and
        /// sparse attention.
        case attention
        /// The attention branch folded back, and the mixer and norm before the
        /// MoE.
        case feedForwardMix
        /// Router product through the read-back of its scores.
        case router
        /// Queueing the routed experts' reads.
        case expertQueue
        /// Waiting inside the pool for a tile.
        case expertWait
        /// Copying tile bytes into the host stack (and taking its buffer).
        case expertCopy
        /// MLX arrays from the stacks.
        case expertOperands
        /// A blocking evaluation of a routed product inside the gather.
        case expertGatherWait
        /// The rest of the MoE's host work: activation rounding, the gathers'
        /// and the shared expert's graphs, the products' submission.
        case expertHost
        /// The routed and shared products (forced mode; lazy otherwise).
        case expertProducts
        /// The MoE branch folded back into the stream (forced mode).
        case feedForwardExpand
        /// A streamed block's weights released and MLX's cache reclaimed.
        case blockRelease
        /// The per-block progress callback (telemetry sample).
        case blockProgress
        /// The final collapse and norm.
        case finalNorm
        /// The head's row windows read (floor) or sliced (pinned).
        case headRead
        /// The head's products and their window evaluations.
        case head
        /// Logits to float32 on the host.
        case logitsReadback
        /// The greedy pick and its finiteness check.
        case greedy
    }

    /// One profiled pass.
    public struct Pass: Codable, Sendable, Equatable {
        /// Tokens the pass took: one at decode.
        public var tokens: Int
        public var seconds: Double
        /// Seconds per phase; they sum to ``seconds``.
        public var phaseSeconds: [String: Double]
        /// Forcing points `forced` mode added.
        public var forcedSyncs: Int
        /// The dense `pread`s on the pass's thread: calls, bytes, seconds.
        public var densePreads: Int
        public var densePreadBytes: UInt64
        public var densePreadSeconds: Double
        /// The read-ahead's own reads of the next blocks' dense tensors, on
        /// its thread beside the pass: bytes and thread seconds. Absent in a
        /// record written before the read-ahead.
        public var stagedBytes: UInt64?
        public var stagedSeconds: Double?
        /// The budget sentry's checks inside the pass, and their seconds
        /// (already inside the phases above; not carved).
        public var budgetChecks: Int
        public var budgetCheckSeconds: Double
        /// The expert pools' reader threads during the pass.
        public var reads: DeepSeekV41ExpertReadTimings.Summary?
    }

    public let mode: DeepSeekV41ProfileMode
    /// The reader threads' timings, handed to the pools.
    public let readTimings = DeepSeekV41ExpertReadTimings()
    public private(set) var passes: [Pass] = []

    private var nanoseconds = [UInt64](repeating: 0, count: Phase.allCases.count)
    private var carved: UInt64 = 0
    private var last: UInt64 = 0
    private var passStart: UInt64 = 0
    private var passTokens = 0
    private var active = false
    private var forcedSyncs = 0
    private var densePreads = 0
    private var densePreadBytes: UInt64 = 0
    private var densePreadNanoseconds: UInt64 = 0
    private var readSnapshot: DeepSeekV41ExpertReadTimings.Snapshot?
    private let checkLock = NSLock()
    private var budgetChecks = 0
    private var budgetCheckNanoseconds: UInt64 = 0
    private var stagedBytes: UInt64 = 0
    private var stagedNanoseconds: UInt64 = 0
    private static let phaseIndex: [Phase: Int] = Dictionary(
        uniqueKeysWithValues: Phase.allCases.enumerated().map { ($1, $0) })

    public init(mode: DeepSeekV41ProfileMode) {
        precondition(mode != .off, "an off profile is no profile")
        self.mode = mode
    }

    // MARK: - Spans

    /// Start a pass; every charge until ``endPass()`` belongs to it.
    func beginPass(tokens: Int) {
        active = true
        carved = 0
        passTokens = tokens
        nanoseconds = [UInt64](repeating: 0, count: Phase.allCases.count)
        forcedSyncs = 0
        densePreads = 0
        densePreadBytes = 0
        densePreadNanoseconds = 0
        checkLock.lock()
        budgetChecks = 0
        budgetCheckNanoseconds = 0
        stagedBytes = 0
        stagedNanoseconds = 0
        checkLock.unlock()
        readSnapshot = readTimings.snapshot
        passStart = MonotonicClock.now()
        last = passStart
    }

    /// Charge the time since the previous charge to `phase`. In forced mode
    /// `arrays` are evaluated first, so their GPU time is charged here.
    func charge(_ phase: Phase, forcing arrays: @autoclosure () -> [MLXArray] = []) {
        guard active else { return }
        if mode == .forced {
            let forcing = arrays()
            if !forcing.isEmpty {
                MLX.eval(forcing)
                forcedSyncs += 1
            }
        }
        let now = MonotonicClock.now()
        let span = now &- last
        let own = span > carved ? span - carved : 0
        nanoseconds[Self.phaseIndex[phase]!] &+= own
        carved = 0
        last = now
    }

    /// Time a nested measurement already took inside the open span: added to
    /// `phase`, and taken out of the span the next ``charge(_:forcing:)``
    /// closes.
    func carve(_ phase: Phase, nanoseconds value: UInt64) {
        guard active, value > 0 else { return }
        nanoseconds[Self.phaseIndex[phase]!] &+= value
        carved &+= value
    }

    /// The same, from two snapshots of the run's phase accounting: the expert
    /// pool's waits and copies, the head's reads and the dense adoptions are
    /// already bracketed there, so the profile takes their differences rather
    /// than a second clock at each site.
    func carve(
        from earlier: DeepSeekV4PhaseMetrics, to later: DeepSeekV4PhaseMetrics,
        _ terms: [(Phase, KeyPath<DeepSeekV4PhaseMetrics, Double>)]
    ) {
        for (phase, path) in terms {
            let seconds = later[keyPath: path] - earlier[keyPath: path]
            if seconds > 0 { carve(phase, nanoseconds: MonotonicClock.nanoseconds(seconds)) }
        }
    }

    /// One dense `pread` loop on the pass's thread.
    func recordDensePread(bytes: Int, nanoseconds value: UInt64) {
        guard active else { return }
        densePreads += 1
        densePreadBytes &+= UInt64(max(0, bytes))
        densePreadNanoseconds &+= value
        carve(.densePread, nanoseconds: value)
    }

    /// One block's read-ahead, from its own thread.
    public func recordStagedRead(bytes: UInt64, nanoseconds value: UInt64) {
        checkLock.lock()
        stagedBytes &+= bytes
        stagedNanoseconds &+= value
        checkLock.unlock()
    }

    /// One budget check, from whichever thread made it.
    public func recordBudgetCheck(nanoseconds value: UInt64) {
        checkLock.lock()
        budgetChecks += 1
        budgetCheckNanoseconds &+= value
        checkLock.unlock()
    }

    func endPass() {
        guard active else { return }
        let now = MonotonicClock.now()
        active = false
        var phases = [String: Double]()
        for (index, phase) in Phase.allCases.enumerated() {
            phases[phase.rawValue] = Double(nanoseconds[index]) / 1e9
        }
        checkLock.lock()
        let checks = budgetChecks
        let checkSeconds = Double(budgetCheckNanoseconds) / 1e9
        let staged = stagedBytes
        let stagedSeconds = Double(stagedNanoseconds) / 1e9
        checkLock.unlock()
        passes.append(
            Pass(
                tokens: passTokens,
                seconds: MonotonicClock.seconds(from: passStart, to: now),
                phaseSeconds: phases,
                forcedSyncs: forcedSyncs,
                densePreads: densePreads,
                densePreadBytes: densePreadBytes,
                densePreadSeconds: Double(densePreadNanoseconds) / 1e9,
                stagedBytes: staged,
                stagedSeconds: stagedSeconds,
                budgetChecks: checks,
                budgetCheckSeconds: checkSeconds,
                reads: readSnapshot.map { readTimings.summary(since: $0, tokens: 1) }))
    }

    /// Abandon a pass a refusal or a cancellation ended.
    func abandonPass() {
        active = false
    }

    // MARK: - Record

    /// The profile as the run record holds it: every pass, in order.
    public struct Record: Codable, Sendable, Equatable {
        public var mode: DeepSeekV41ProfileMode
        public var phases: [String]
        public var passes: [Pass]
    }

    public var record: Record {
        Record(mode: mode, phases: Phase.allCases.map(\.rawValue), passes: passes)
    }
}

/// The sentry's check with its seconds counted, when a profile asked for them.
public func profiledBudgetCheck(
    _ check: @escaping () throws -> Void, profile: DeepSeekV41DecodeProfile?
) -> () throws -> Void {
    guard let profile else { return check }
    return {
        let start = MonotonicClock.now()
        defer { profile.recordBudgetCheck(nanoseconds: MonotonicClock.now() &- start) }
        try check()
    }
}

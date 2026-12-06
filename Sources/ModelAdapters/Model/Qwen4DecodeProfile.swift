import Foundation
import MLX
import StorageCore

/// How a ``Qwen4Model`` profiles its one-token passes.
///
/// - `off`: no profile; the pass takes no timestamps (the product's mode).
/// - `timed`: timestamps at the points the pass already has, and the
///   forcing points it already has counted. MLX is lazy, so a phase that
///   only builds a graph is charged almost nothing, and the GPU work of
///   everything since the last forcing point lands on the phase that forces.
/// - `forced`: as `timed`, and each phase's outputs are evaluated before it
///   is charged, so GPU time lands on the phase that queued it. The extra
///   forcing points cost time of their own; the record states how many and
///   the token seconds of both modes, so the cost can be read off.
public enum Qwen4ProfileMode: String, Sendable, Codable, CaseIterable {
    case off
    case timed
    case forced
}

/// Where one decode token's wall time goes (profiling only).
///
/// The pass charges contiguous spans of its own thread to phases: each
/// ``charge(_:forcing:)`` takes the time since the previous one, so the
/// phases of a token sum to the token's seconds by construction. Work the
/// expert store does inside a phase (waiting for tiles, copying them,
/// building arrays) is carved out of the phase that contains it with
/// ``carve(_:nanoseconds:)``. The pool's reader threads run beside the pass
/// and are not in the sum; ``DeepSeekV41ExpertReadTimings`` reports them.
public final class Qwen4DecodeProfile: @unchecked Sendable {

    public enum Phase: String, CaseIterable, Codable, Sendable {
        /// Embedding rows read and dequantised, the streams tiled.
        case embedding
        /// The layer's dense weights read, or taken from the read-ahead
        /// thread (floor), or looked up (pinned).
        case layerLoad
        /// The n-gram rows read and the PLE output.
        case ple
        /// The hyper-connection mixer before the token mixer.
        case attentionMix
        case gatedDeltaNet
        case sparseAttention
        /// The residual update after the token mixer and its forcing point.
        case attentionUpdate
        /// The hyper-connection mixer before the MoE.
        case feedForwardMix
        /// Router product and softmax, through the read-back of the scores.
        case router
        /// The top-k sort and the routing weights' graph, on the host.
        case routerHost
        /// Queueing the routed experts' reads.
        case expertPrefetch
        /// Waiting inside the pool for a tile to arrive.
        case expertWait
        /// Copying tile bytes into the host stacks.
        case expertCopy
        /// Building the MLX arrays from the host stacks.
        case expertArrays
        /// The three gathered products (forced mode; lazy otherwise).
        case expertProducts
        case sharedExpert
        /// Weighting, slot sum, residual update and its forcing point.
        case feedForwardUpdate
        case finalMixer
        /// The head's windows read, or taken from the read-ahead thread.
        case headRead
        case head
        /// Logits to float32 on the host and the finiteness check.
        case logitsReadback
        case greedy
        /// The state written back at the end of the pass.
        case stateFinish
    }

    public let mode: Qwen4ProfileMode
    private var nanoseconds = [UInt64](repeating: 0, count: Phase.allCases.count)
    private var carved: UInt64 = 0
    private var last: UInt64 = 0
    private var tokenStart: UInt64 = 0
    private var active = false
    private static let phaseIndex: [Phase: Int] = Dictionary(
        uniqueKeysWithValues: Phase.allCases.enumerated().map { ($1, $0) })

    /// Tokens profiled, and their seconds.
    public private(set) var tokenSeconds: [Double] = []
    /// Forcing points the pass has of its own (evaluations and read-backs),
    /// and the ones forced mode added.
    public private(set) var syncs = 0
    public private(set) var forcedSyncs = 0
    /// Calls the expert store made to the pool and the tiles they named.
    public private(set) var tileRequests = 0
    /// `[layer][expert]` uses over the profiled tokens, and how many of a
    /// token's routed experts the previous token routed at the same layer.
    public private(set) var routedReuse = 0
    public private(set) var routedTotal = 0
    private var previousRouting: [Int: Set<Int>] = [:]
    /// Routed experts the last `window` tokens already named, for windows 1,
    /// 2, 4, 8 and 16: what a pool holding those tokens' tiles would hit.
    public static let reuseWindows = [1, 2, 4, 8, 16]
    private var reuseInWindow = [Int](repeating: 0, count: reuseWindows.count)
    private var history: [[Int: Set<Int>]] = []
    private var currentRouting: [Int: Set<Int>] = [:]

    public init(mode: Qwen4ProfileMode) {
        precondition(mode != .off, "an off profile is no profile")
        self.mode = mode
    }

    // MARK: - Spans

    /// Start a token; every charge until ``endToken()`` belongs to it.
    func beginToken() {
        active = true
        carved = 0
        tokenStart = MonotonicClock.now()
        last = tokenStart
        currentRouting = [:]
    }

    /// Charge the time since the previous charge to `phase`. In forced mode
    /// `arrays` are evaluated first, so their GPU time is charged here.
    func charge(_ phase: Phase, forcing arrays: @autoclosure () -> [MLXArray] = []) {
        guard active else { return }
        if mode == .forced {
            let forcing = arrays()
            if !forcing.isEmpty {
                eval(forcing)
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

    /// Time a nested measurement already charged to `phase`: added there,
    /// and taken out of the span the next ``charge(_:forcing:)`` closes.
    func carve(_ phase: Phase, nanoseconds value: UInt64) {
        guard active else { return }
        nanoseconds[Self.phaseIndex[phase]!] &+= value
        carved &+= value
    }

    /// A forcing point the pass has of its own.
    func countSync(_ count: Int = 1) {
        guard active else { return }
        syncs += count
    }

    func countTileRequests(_ count: Int) {
        guard active else { return }
        tileRequests += count
    }

    func recordRouting(layer: Int, experts: [Int]) {
        guard active else { return }
        currentRouting[layer] = Set(experts)
    }

    func endToken() {
        guard active else { return }
        // The token ends at its last charge, so its phases sum to it exactly
        // (a preempted thread between the two once put 5 us outside every
        // phase).
        tokenSeconds.append(MonotonicClock.seconds(from: tokenStart, to: last))
        active = false
        for (layer, experts) in currentRouting {
            routedTotal += experts.count
            if let previous = history.last?[layer] {
                routedReuse += experts.intersection(previous).count
            }
            for (index, window) in Self.reuseWindows.enumerated() {
                var union = Set<Int>()
                for earlier in history.suffix(window) { union.formUnion(earlier[layer] ?? []) }
                reuseInWindow[index] += experts.intersection(union).count
            }
        }
        history.append(currentRouting)
        if history.count > Self.reuseWindows.last! { history.removeFirst() }
    }

    // MARK: - Summary

    /// The profile as the run record holds it: means per token.
    public struct Summary: Codable, Sendable, Equatable {
        public var mode: Qwen4ProfileMode
        public var tokens: Int
        /// Mean wall seconds of one token, and each token's.
        public var meanTokenSeconds: Double
        public var tokenSeconds: [Double]
        /// Mean seconds per token by phase; they sum to the mean token.
        public var phaseSeconds: [String: Double]
        public var syncsPerToken: Double
        public var forcedSyncsPerToken: Double
        public var tileRequestsPerToken: Double
        /// Of a token's routed experts, the share the previous token routed
        /// at the same layer, and the share any of the last 1, 2, 4, 8 or 16
        /// tokens did (`reuseWindows`). Tokens without that many before them
        /// count against the share.
        public var routedReuseFromPreviousToken: Double
        public var routedReuseWindows: [Int]
        public var routedReuseInWindow: [Double]
        /// The pool's reader threads over the profiled tokens, per token.
        public var reads: DeepSeekV41ExpertReadTimings.Summary?
    }

    public func summary(reads: DeepSeekV41ExpertReadTimings.Summary? = nil) -> Summary {
        let count = Swift.max(1, tokenSeconds.count)
        var phases = [String: Double]()
        for (index, phase) in Phase.allCases.enumerated() {
            phases[phase.rawValue] = Double(nanoseconds[index]) / 1e9 / Double(count)
        }
        return Summary(
            mode: mode, tokens: tokenSeconds.count,
            meanTokenSeconds: tokenSeconds.reduce(0, +) / Double(count),
            tokenSeconds: tokenSeconds, phaseSeconds: phases,
            syncsPerToken: Double(syncs) / Double(count),
            forcedSyncsPerToken: Double(forcedSyncs) / Double(count),
            tileRequestsPerToken: Double(tileRequests) / Double(count),
            routedReuseFromPreviousToken: routedTotal == 0
                ? 0 : Double(routedReuse) / Double(routedTotal),
            routedReuseWindows: Self.reuseWindows,
            routedReuseInWindow: reuseInWindow.map {
                routedTotal == 0 ? 0 : Double($0) / Double(routedTotal)
            },
            reads: reads)
    }
}

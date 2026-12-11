import Foundation
import MinirunKit

// =============================================================================
// MARK: - Synthetic preview/test instrumentation
// =============================================================================
//
// Product runners report expert, cache and read-ahead figures in
// `RunTelemetry.instrumentation` and publish read rates through the runner's
// fixed-window stream on `RunSession`. The Debug preview runner predates
// those bindings and publishes its sample values through this second stream:
//
//   ladder     the layer bar: per-layer status, stored bytes, wall seconds
//   flow       the disk chart: layer and expert read rates
//   stalls     Waiting on disk
//   cache      the expert cache figures
//   readAhead  Read ahead and the largest read-ahead buffer
//
// The K3 product path does not depend on it. A sample that is missing stays
// missing: Instruments never shows an absent preview counter as a zero.

/// One synthetic preview/test sample outside the canonical product telemetry.
struct InstrumentSample: Sendable, Equatable {
    var at: Date
    /// Each field is optional independently. A runner can publish the evidence
    /// it has without manufacturing zeroes for instruments it cannot report.
    var ladder: [LayerCell]?
    var flow: FlowSample?
    var stalls: StallAccounting?
    var cache: CacheStrip?
    var readAhead: ReadAheadAccounting?

    init(
        at: Date, ladder: [LayerCell]? = nil, flow: FlowSample? = nil,
        stalls: StallAccounting? = nil, cache: CacheStrip? = nil,
        readAhead: ReadAheadAccounting? = nil
    ) {
        self.at = at
        self.ladder = ladder
        self.flow = flow
        self.stalls = stalls
        self.cache = cache
        self.readAhead = readAhead
    }
}

/// A synthetic runner that can also feed preview-only instrument values.
protocol InstrumentedRunner: RunnerFacade {
    /// Live for the duration of the run identified by `handle`. Finishes when
    /// the run does.
    func instrumentation(for handle: RunHandleID) -> AsyncStream<InstrumentSample>
}

import Foundation
import MinirunKit
import Observation
import StorageCore

/// Owns one run and publishes exactly one immutable `RunSnapshot`.
///
/// Three clocks, and none of them is the display's. Telemetry reports runtime
/// state, payload flow arrives in runner-owned fixed windows, and layer/token
/// progress advances on events. Nothing here polls, and no view reaches past
/// this object into the runner.
@Observable
@MainActor
final class RunController {

    private(set) var snapshot = RunSnapshot()
    /// The budget that was stated at start. Kept separately from the dial's
    /// live value because the dial is editable and this is not: a run screen
    /// shows the budget the run was accepted under, forever.
    private(set) var statedBudgetBytes: UInt64?
    private(set) var statedKnobs = RunKnobs()

    /// The previous run's digest, so `Regenerate` can say whether the new one
    /// matched rather than implying it.
    private(set) var previousDigest: String?

    /// This turn's flight recorder, or nil when none could be opened. Nothing
    /// here reads it back: it is written for a person with a pulled container
    /// and `Tools/v41_flash/read_run_trace.py`.
    private var trace: RunTraceRecorder?
    /// The block the last phase event named, carried onto the next sample so a
    /// trace line can say where in the pass the footprint was taken.
    private var traceBlock: (block: Int, count: Int)?

    private var session: RunSession?
    /// What the current run's runner has delivered and the main actor has
    /// not yet applied. Nil once the run has ended or been replaced.
    private var inbox: RunEventInbox?
    private var eventTask: Task<Void, Never>?
    private var instrumentTask: Task<Void, Never>?
    private var payloadFlowTask: Task<Void, Never>?
    private var decodeTokens: (([Int]) -> String)?
    /// Incremental mirror of `snapshot.tokens.map(\.tokenID)` so multi-token
    /// streaming avoids allocating a fresh `[Int]` copy on every drain batch.
    private var decodedTokenIDs: [Int] = []

    /// A Stop request has crossed the product boundary, but the blocking model
    /// thread has not yet reached its next safe layer boundary. Keeping this
    /// separate from `isRunning` prevents the UI from claiming the turn has
    /// stopped before the runner has released its readers and working set.
    private(set) var isStopping = false

    /// Called once, with the final snapshot, when a turn reaches a terminal
    /// state — finished, cancelled, halted or refused. A conversation records
    /// every one of those, including the ones that produced no text.
    var onTurnEnded: ((RunSnapshot) -> Void)?

    var isRunning: Bool { snapshot.state.isRunning }

    // MARK: Starting

    /// Refuses before a byte is read, and shows the refusal instead of running.
    func start(
        runner: any RunnerFacade, request: RunRequest, linkCeiling: Double?,
        layerCount: Int, storedBytesPerLayer: UInt64, widenedBytesPerLayer: UInt64,
        decodeTokens: (([Int]) -> String)? = nil,
        previousDigest: String? = nil,
        trace: RunTraceRecorder? = nil,
        traceStart: RunTraceRecorder.Start? = nil
    ) {
        teardown()
        isStopping = false
        statedBudgetBytes = nil
        statedKnobs = RunKnobs()
        self.previousDigest = previousDigest
        self.decodeTokens = decodeTokens
        self.decodedTokenIDs = []
        // Before `validate`, so a refusal is a trace with a start and an end
        // rather than a file that was never opened.
        self.trace = trace
        traceBlock = nil
        if let traceStart { trace?.record(traceStart) }
        // Before `validate`, before `start`, before the runner has allocated
        // anything: the silence this covers is preparation, and preparation is
        // where the phone died. See ``RunTraceRecorder/Heartbeat``.
        //
        // Elapsed is measured from the start line's own timestamp, so a timer
        // line and a telemetry line taken at the same moment agree about when
        // that moment was.
        trace?.beginHeartbeat(
            declaredBudgetBytes: request.memoryBudgetBytes,
            startedAt: traceStart?.at ?? Date())

        var fresh = RunSnapshot()
        fresh.state = .validating
        fresh.linkCeilingBytesPerSecond = linkCeiling
        fresh.ladder = (0..<max(0, layerCount)).map {
            LayerCell(
                index: $0, status: .pending, storedBytes: storedBytesPerLayer,
                widenedBytes: widenedBytesPerLayer, wallSeconds: nil, wasStaged: false)
        }
        snapshot = fresh

        do {
            try runner.validate(request)
        } catch let error as RunError {
            request.artifact.scope?.release()
            snapshot.state = .refused(error)
            snapshot.appendLog(error.description)
            releaseCompletedSessionResources()
            return
        } catch let error as StorageCoreError {
            request.artifact.scope?.release()
            snapshot.state = .refused(.underlying(error.description))
            snapshot.appendLog(error.description)
            releaseCompletedSessionResources()
            return
        } catch {
            request.artifact.scope?.release()
            snapshot.state = .refused(.underlying("\(error)"))
            releaseCompletedSessionResources()
            return
        }

        statedBudgetBytes = request.memoryBudgetBytes
        statedKnobs = request.knobs

        let session: RunSession
        do {
            session = try runner.start(request)
        } catch let error as RunError {
            request.artifact.scope?.release()
            snapshot.state = .refused(error)
            releaseCompletedSessionResources()
            return
        } catch let error as StorageCoreError {
            request.artifact.scope?.release()
            snapshot.state = .refused(.underlying(error.description))
            snapshot.appendLog(error.description)
            releaseCompletedSessionResources()
            return
        } catch {
            request.artifact.scope?.release()
            snapshot.state = .refused(.underlying("\(error)"))
            releaseCompletedSessionResources()
            return
        }

        self.session = session
        snapshot.state = .running
        snapshot.startedAt = Date()

        if let instrumented = runner as? any InstrumentedRunner {
            let stream = instrumented.instrumentation(for: session.handle)
            instrumentTask = Task { [weak self] in
                for await sample in stream {
                    self?.apply(sample)
                }
            }
        }

        if let payloadFlow = session.payloadFlow {
            let handle = session.handle
            payloadFlowTask = Task { [weak self] in
                for await sample in payloadFlow {
                    guard !Task.isCancelled else { break }
                    self?.apply(sample, for: handle)
                }
            }
        }

        // The stream is read off the main actor, and what has arrived is
        // applied there in one turn. Read on the main actor, each event was a
        // turn of its own and a drawing of every screen that shows the run:
        // with Instruments open on the iPhone 18 Pro Max simulator that was
        // about 25 ms an event, a token's forty layer events took 1.1 s
        // against the runner's 0.55 s, and Stop found five tokens written but
        // not yet shown, which then appeared after it.
        let inbox = RunEventInbox()
        self.inbox = inbox
        let events = session.events
        eventTask = Task.detached(priority: .userInitiated) { [weak self] in
            func deliver(_ item: RunEventInbox.Item) {
                guard inbox.deliver(item) else { return }
                Task { @MainActor [weak self] in self?.drain(inbox) }
            }
            do {
                for try await event in events {
                    deliver(.event(event))
                }
            } catch {
                deliver(.failure(error))
            }
        }
    }

    /// Applies, in order, everything the runner has delivered since the last
    /// drain. Mutations are batched into a single `snapshot` publication per
    /// drain so multi-event bursts trigger one `@Observable` update.
    private func drain(_ delivered: RunEventInbox) {
        guard inbox === delivered else { return }
        let items = delivered.take()
        guard !items.isEmpty else { return }

        var working = snapshot
        var sawToken = false

        func flushPendingText() {
            guard sawToken else { return }
            sawToken = false
            if working.state.isRunning, let decodeTokens {
                working.generatedText = autoreleasepool { decodeTokens(decodedTokenIDs) }
            }
        }

        for item in items {
            guard inbox === delivered else { return }
            switch item {
            case .event(let event):
                switch event {
                case .token:
                    sawToken = true
                case .finished, .cancelled:
                    // Terminal events populate `snapshot.generatedText` from the
                    // final summary before releasing `decodeTokens`.
                    sawToken = false
                default:
                    break
                }
                if apply(event, to: &working, deferTextDecode: true) {
                    // Terminal event already published `snapshot` and released session.
                    return
                }
            case .failure(let error as StorageCoreError):
                flushPendingText()
                snapshot = working
                halt(with: error)
                return
            case .failure(let error as RunError):
                flushPendingText()
                snapshot = working
                halt(with: error)
                return
            case .failure(let error):
                flushPendingText()
                snapshot = working
                halt(with: .underlying("\(error)"))
                return
            }
        }
        // Coalesce full-history BPE decoding to once per drain batch so multi-token
        // MTP bursts do not redundantly re-decode the entire reply per token.
        if inbox === delivered {
            flushPendingText()
            snapshot = working
        }
    }

    // MARK: Stopping

    /// Always available during a run. Cancels at the next layer boundary and
    /// reports partial telemetry — the run is not discarded.
    ///
    /// The event task is deliberately NOT cancelled here: the runner answers a
    /// cancel with a `.cancelled(RunSummary)` at its next boundary, and tearing
    /// the subscription down first would throw away exactly the partial
    /// telemetry this method promises to report.
    func stop(clearSnapshot: Bool = true) {
        guard isRunning, !isStopping else { return }
        isStopping = true
        session?.cancel()
        if clearSnapshot {
            teardown()
            snapshot = RunSnapshot()
        }
    }

    /// Drops the subscription without waiting for a last word. Used when a new
    /// run replaces this one, where a stale event applied to the fresh snapshot
    /// would be a bug rather than a record.
    private func teardown() {
        // A run whose subscription is dropped never reaches a terminal event,
        // so the trace is closed here with the outcome that is true of it: the
        // App stopped listening. Left open it would be a file whose last line
        // is a sample, which is exactly what a kill looks like.
        closeTrace(abandoned: true)
        session?.cancel()
        eventTask?.cancel()
        instrumentTask?.cancel()
        payloadFlowTask?.cancel()
        inbox = nil
        eventTask = nil
        instrumentTask = nil
        payloadFlowTask = nil
        session = nil
        decodeTokens = nil
        decodedTokenIDs = []
        isStopping = false
    }

    /// The runner has already emitted its terminal event (or closed with a
    /// named error), so no more events can belong to this session. Release the
    /// event stream, instrumentation subscription and tokenizer closure immediately;
    /// retaining the decoder until a future chat would keep its vocabulary in
    /// memory even though the turn is visibly over. The fixed-window payload
    /// stream is allowed to drain its final partial window: both production
    /// runners close it after readers quiesce and before emitting terminal.
    private func releaseCompletedSessionResources() {
        closeTrace()
        instrumentTask?.cancel()
        instrumentTask = nil
        inbox = nil
        eventTask = nil
        session = nil
        decodeTokens = nil
        decodedTokenIDs = []
        isStopping = false
    }

    func clear() {
        teardown()
        snapshot = RunSnapshot()
        statedBudgetBytes = nil
        statedKnobs = RunKnobs()
        previousDigest = nil
    }

    // MARK: Event application

    /// Applies one event to `working`. Returns `true` when the event is terminal
    /// and has already published `snapshot`, closed the trace, and notified `onTurnEnded`.
    @discardableResult
    private func apply(
        _ event: RunEvent, to working: inout RunSnapshot, deferTextDecode: Bool = false
    ) -> Bool {
        switch event {
        case .accepted(let acceptance):
            working.acceptance = acceptance
            trace?.record(
                RunTraceRecorder.Accepted(
                    elapsed: working.elapsed,
                    declaredBudgetBytes: acceptance.declaredBudgetBytes,
                    knobs: acceptance.effectiveKnobs,
                    residency: acceptance.residency))
            working.appendLog(
                "accepted, budget \(MRFormat.bytesDecimal(acceptance.declaredBudgetBytes))")
            return false

        case .phase(let phase):
            working.apply(phase)
            traceBlock = RunTraceRecorder.blockProgress(in: phase.detail)
            // A phase arrives before the telemetry that confirms it, so the
            // heartbeat learns the stage from here rather than a sample later.
            trace?.noteStage(
                phase.generationStage, phase: phase.name, block: traceBlock)
            return false

        case .token(let token):
            working.tokens.append(token)
            decodedTokenIDs.append(token.tokenID)
            if let trace {
                trace.record(
                    RunTraceRecorder.Token(
                        index: token.index,
                        id: trace.recordsTokenIDs ? token.tokenID : nil,
                        seconds: token.secondsSincePreviousToken,
                        prefill: token.isPrefillToken, reader: token.streamReader))
            }
            if !deferTextDecode, let decodeTokens {
                working.generatedText = autoreleasepool { decodeTokens(decodedTokenIDs) }
            }
            return false

        case .telemetry(let telemetry):
            working.apply(telemetry)
            working.elapsed = telemetry.elapsed
            // A breach is a permanent fact about a run: once latched, it stays.
            if !telemetry.budgetRespected { working.budgetBreached = true }
            recordTrace(telemetry, tokenCount: working.tokens.count)
            return false

        case .phaseSummary(let summary):
            // Appended, never merged: two passes of the same kind are two
            // measurements, and the panel sums them itself so the aggregate
            // can always say how many passes it covers.
            working.appendPhaseSummary(summary)
            trace?.record(RunTraceRecorder.Pass(summary))
            return false

        case .log(let line):
            working.appendLog(line)
            return false

        case .finished(let summary):
            working.summary = summary
            working.apply(summary.finalTelemetry)
            // A finished run computed every layer of its last pass, whatever
            // its runner published along the way.
            working.completeLadder()
            working.thermalTrail = summary.thermalTrail
            working.elapsed = summary.wallSeconds
            working.generatedText = summary.text
                ?? autoreleasepool { decodeTokens?(summary.tokenIDs) }
            if !summary.budgetRespected {
                working.budgetBreached = true
                working.fault = RunFault(
                    kind: .budgetExceeded(
                        peakBytes: summary.peakFootprintBytes,
                        declaredBytes: summary.finalTelemetry.declaredBudgetBytes),
                    at: Date(),
                    bytesReadSoFar: summary.finalTelemetry.reportsByteAccounting
                        ? summary.finalTelemetry.bytes.totalBytesRead : nil,
                    tokensCompleted: summary.tokenIDs.count)
            }
            applyReproducibility(from: summary, to: &working, becomesPrevious: true)
            working.state = .finished
            snapshot = working
            releaseCompletedSessionResources()
            onTurnEnded?(snapshot)
            return true

        case .cancelled(let summary):
            working.summary = summary
            working.apply(summary.finalTelemetry)
            working.elapsed = summary.wallSeconds
            working.generatedText = summary.text
                ?? autoreleasepool { decodeTokens?(summary.tokenIDs) }
            applyReproducibility(from: summary, to: &working, becomesPrevious: false)
            working.state = .cancelled
            snapshot = working
            releaseCompletedSessionResources()
            onTurnEnded?(snapshot)
            return true
        }
    }

    /// A digest belongs to the logits bytes a runner actually captured. Token
    /// events do not carry those bytes, so the footer appears only when the
    /// terminal summary supplies the digest; a preview/mock run therefore
    /// cannot accidentally inherit a keeper digest from a fixture.
    private func applyReproducibility(
        from summary: RunSummary, to working: inout RunSnapshot, becomesPrevious: Bool
    ) {
        guard let digest = summary.logitsDigest, digest.isValid,
            summary.tokenIDs.indices.contains(digest.tokenIndex)
        else {
            working.reproducibility = nil
            return
        }
        let observed = working.tokens.first { $0.index == digest.tokenIndex }
        working.reproducibility = ReproducibilityFooter(
            samplingMode: "greedy", tokenID: summary.tokenIDs[digest.tokenIndex],
            top1Top2Gap: observed?.top1Top2Gap,
            logitsDigest: digest.hex,
            matchesPreviousRun: previousDigest.map { $0 == digest.hex })
        if becomesPrevious { previousDigest = digest.hex }
    }

    private func apply(_ sample: InstrumentSample) {
        snapshot.merge(sample)
    }

    // MARK: The flight recorder

    /// One telemetry event, as a trace line.
    ///
    /// Both footprints go in — `phys_footprint`, which is what iOS's limit is
    /// enforced against, and `resident_size`, which is roughly the figure a
    /// Jetsam report prints — because the first question a kill raises is which
    /// of them grew, and a trace that carried one of them cannot answer it.
    private func recordTrace(_ telemetry: RunTelemetry, tokenCount: Int) {
        guard let trace else { return }
        trace.noteRunnerState(
            telemetry, block: traceBlock, tokens: tokenCount)
        trace.record(
            RunTraceRecorder.Sample(
                elapsed: telemetry.elapsed,
                stage: telemetry.generationStage?.rawValue ?? "unknown",
                phase: telemetry.phase,
                block: traceBlock?.block,
                blockCount: traceBlock?.count,
                footprintBytes: telemetry.footprintBytes,
                residentBytes: telemetry.residentBytes,
                budgetedFootprintBytes: telemetry.budgetedFootprintBytes,
                peakFootprintBytes: telemetry.peakFootprintBytes,
                entryFootprintBytes: telemetry.entryFootprintBytes,
                declaredBudgetBytes: telemetry.declaredBudgetBytes,
                availableBytes: telemetry.availableBytes,
                mlxActiveBytes: telemetry.mlxActiveBytes,
                mlxCacheBytes: telemetry.mlxCacheBytes,
                sentryChecks: telemetry.instrumentation?.budgetSentry?.checks,
                sentryWorstOvershootBytes: telemetry.instrumentation?.budgetSentry?
                    .worstOvershootBytes,
                tokens: tokenCount,
                thermalState: telemetry.thermalState.rawValue))
    }

    /// The last line, from whatever terminal state the snapshot is already in.
    ///
    /// Driven off the snapshot rather than passed an outcome at each of the
    /// eight call sites, because the one thing that must never happen is a
    /// terminal path that forgets to close its trace: a trace whose last line
    /// is a sample is how a kill reads.
    private func closeTrace(abandoned: Bool = false) {
        guard let trace else { return }
        self.trace = nil
        let outcome: String
        var namedError: String?
        switch snapshot.state {
        case .finished: outcome = "finished"
        case .cancelled: outcome = "cancelled"
        case .halted(let fault):
            outcome = "halted"
            namedError = fault.namedError
        case .refused(let error):
            outcome = "refused"
            namedError = error.description
        case .idle, .validating, .running:
            outcome = abandoned ? "abandoned" : "incomplete"
        }
        // A breach is a permanent fact about a run, so the latched flag decides
        // it rather than the last sample's own comparison.
        let respected = snapshot.telemetry.map { telemetry in
            !snapshot.budgetBreached && telemetry.budgetRespected
        }
        trace.record(Self.traceEnd(
            from: snapshot, outcome: outcome, budgetRespected: respected,
            namedError: namedError, recordsTokenIDs: trace.recordsTokenIDs))
    }

    /// The end line, and with it the run record's figures: the ids, the
    /// seconds, the reads, the peak against the budget, the sentry and the
    /// thermal trail, each from the run's own last telemetry and summary.
    ///
    /// The rates are the snapshot's, the same decode-only figures the panel and
    /// the reply footer show, so a record and a screen cannot disagree.
    ///
    /// The generated ids go in as a digest, and as ids only when the trace
    /// records them (``RunTraceRecorder/TokenIDsSetting``).
    static func traceEnd(
        from snapshot: RunSnapshot, outcome: String, budgetRespected: Bool?,
        namedError: String?, recordsTokenIDs: Bool, at: Date = Date()
    ) -> RunTraceRecorder.End {
        let telemetry = snapshot.telemetry
        let sentry = telemetry?.instrumentation?.budgetSentry
        let reportsBytes = telemetry?.reportsByteAccounting == true
        var end = RunTraceRecorder.End(
            at: at,
            elapsed: snapshot.elapsed,
            outcome: outcome,
            tokens: snapshot.tokens.count,
            peakFootprintBytes: telemetry?.peakFootprintBytes,
            budgetRespected: budgetRespected,
            namedError: namedError)
        let ids = snapshot.summary?.tokenIDs ?? snapshot.tokens.map(\.tokenID)
        end.tokenIDsSHA256 = RunTraceRecorder.digest(of: ids)
        end.tokenIDs = recordsTokenIDs ? ids : nil
        end.declaredBudgetBytes = telemetry?.declaredBudgetBytes
        end.entryFootprintBytes = telemetry?.entryFootprintBytes
        end.prefillSeconds = telemetry?.prefillSeconds
        end.decodeSeconds = telemetry?.decodeSeconds
        end.decodeTokens = telemetry?.decodeTokensCompleted
        end.tokensPerSecond = snapshot.tokensPerSecond
        end.bytesRead = reportsBytes ? telemetry?.bytes.totalBytesRead : nil
        end.prefillBytesRead = reportsBytes ? telemetry?.prefillBytes?.totalBytesRead : nil
        end.bytesPerToken = reportsBytes ? snapshot.bytesPerToken : nil
        end.sentryChecks = sentry?.checks
        end.sentryWorstOvershootBytes = sentry?.worstOvershootBytes
        end.sentryAllowanceBytes = sentry?.allowanceBytes
        end.thermalState = telemetry?.thermalState.rawValue
        end.thermalTrail = snapshot.thermalTrail.map {
            RunTraceRecorder.ThermalLine(
                state: $0.state.rawValue, atSeconds: $0.atSeconds, phase: $0.phase)
        }
        end.lowPowerMode = telemetry?.lowPowerMode
        end.logitsDigest = snapshot.summary?.logitsDigest.flatMap {
            $0.isValid ? $0.hex : nil
        }
        end.finishReason = snapshot.summary?.finishReason
        let residency = snapshot.acceptance?.residency
        let expert = telemetry?.instrumentation?.expert
        end.heldExpertsPerLayer = residency?.heldExpertsPerLayer
        end.heldExpertBytes = residency?.heldExpertBytes
        end.expertCachePolicy = expert?.cachePolicy
        end.expertCacheHits = expert?.cacheHits
        end.expertCacheMisses = expert?.cacheMisses
        end.decodeExpertCacheHits = expert?.decodeCacheHits
        end.decodeExpertCacheMisses = expert?.decodeCacheMisses
        if reportsBytes,
            let decodeTokens = telemetry?.decodeTokensCompleted, decodeTokens > 0,
            let prefill = telemetry?.prefillBytes,
            let decodeExpertBytes = telemetry?.bytes.subtracting(prefill)?.expertBytesRead
        {
            end.expertBytesPerToken = decodeExpertBytes / UInt64(decodeTokens)
        }
        // Drafting: the decode ids over the decode passes that produced them.
        let drafting = snapshot.phaseSummaries.filter {
            $0.passKind == .decode && $0.draftedTokens != nil
        }
        if !drafting.isEmpty, let decodeTokens = telemetry?.decodeTokensCompleted {
            let passes = snapshot.phaseSummaries.filter { $0.passKind == .decode }.count
            end.tokensPerMainPass = passes > 0 ? Double(decodeTokens) / Double(passes) : nil
            end.draftedTokens = drafting.reduce(0) { $0 + ($1.draftedTokens ?? 0) }
            end.acceptedDrafts = drafting.reduce(0) { $0 + ($1.acceptedDrafts ?? 0) }
        }
        end.decodePass = snapshot.summary?.decodePass
        end.ubcVictimCache = snapshot.summary?.ubcVictimCache
        end.walkGaps =
            snapshot.summary?.walkGaps
            ?? snapshot.decodePhaseAggregate?.walkGaps
        end.gpuCapabilities = snapshot.summary?.gpuCapabilities
        return end
    }

    private func apply(_ sample: RunPayloadFlowSample, for handle: RunHandleID) {
        guard session?.handle == handle || snapshot.acceptance?.handle == handle else {
            return
        }
        snapshot.apply(sample)
    }

    /// A run that stopped because the world intervened. The telemetry stays on
    /// screen; it is not cleared.
    private func halt(with error: StorageCoreError) {
        let layer = snapshot.ladder.lastIndex { $0.status == .done } ?? 0
        let kind: RunFault.Kind
        switch error {
        case .shortTransfer(let operation, let path, let offset, let expected, let actual):
            kind = .shortRead(
                operation: operation, path: path, offset: offset,
                expected: expected, actual: actual)
        case .posix(let operation, let path, let code):
            kind = .storagePOSIX(
                operation: operation, path: path, code: code, atLayer: layer)
        case .invalidArgument(let detail):
            kind = .storageInvalidArgument(detail)
        case .environmentUnavailable(let detail):
            kind = .storageEnvironmentUnavailable(detail)
        }
        halt(kind: kind, namedError: error.description)
    }

    private func halt(with error: RunError) {
        halt(kind: .runnerRefused(error), namedError: error.description)
    }

    private func halt(kind: RunFault.Kind, namedError: String) {
        let fault = RunFault(
            kind: kind, at: Date(),
            bytesReadSoFar: snapshot.telemetry.flatMap {
                $0.reportsByteAccounting ? $0.bytes.totalBytesRead : nil
            },
            tokensCompleted: snapshot.tokens.count)
        snapshot.fault = fault
        snapshot.appendLog(namedError)
        snapshot.state = .halted(fault)
        releaseCompletedSessionResources()
        onTurnEnded?(snapshot)
    }
}

/// The events a run's runner has delivered, held for the main actor in the
/// order they came. The reader off the main actor delivers; the main actor
/// takes everything that is there in one turn. One drain is asked for at a
/// time: a delivery asks for one only when none is waiting.
final class RunEventInbox: @unchecked Sendable {
    enum Item: Sendable {
        case event(RunEvent)
        case failure(any Error)
    }

    private let lock = NSLock()
    private var items: [Item] = []
    private var drainRequested = false

    /// Keeps `item`, and says whether the caller has to ask for a drain.
    func deliver(_ item: Item) -> Bool {
        lock.withLock {
            items.append(item)
            guard !drainRequested else { return false }
            drainRequested = true
            return true
        }
    }

    /// Everything delivered since the last take, in order.
    func take() -> [Item] {
        lock.withLock {
            drainRequested = false
            defer { items = [] }
            return items
        }
    }
}

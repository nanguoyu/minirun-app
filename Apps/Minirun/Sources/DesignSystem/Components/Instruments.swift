import Accessibility
import Charts
import MinirunKit
import SwiftUI

// The parts of Instruments (section 8 of `Apps/Minirun/DESIGN.md`, section
// 4.2 of the brief): the summary (the stage and its layer bar, the gauges,
// memory against the limit), where the time went, the disk chart, the expert
// cache, the record and the memory plan.
//
// Each part is a value computed from a `RunSnapshot` (or a saved reply) and a
// view that draws it. The values are what the tests read, so what a test
// asserts is what the panel shows. A value the engine did not report is nil
// and its row or gauge is absent once the reply has ended; while it is
// written, a gauge waiting for its first figure is drawn redacted.

// MARK: - Words

/// The words Instruments uses for values the engine reports as names.
enum InstrumentWords {
    /// Normal, Warm, Hot, Too hot. Nil for a state the device did not report.
    static func temperature(_ state: ThermalStateName) -> String? {
        switch state {
        case .nominal: return "Normal"
        case .fair: return "Warm"
        case .serious: return "Hot"
        case .critical: return "Too hot"
        case .unknown: return nil
        }
    }

    /// Orange from Hot.
    static func temperatureTone(_ state: ThermalStateName) -> InstrumentTile.Tone {
        switch state {
        case .serious, .critical: return .attention
        default: return .normal
        }
    }

    /// "while reading" for a prompt pass, "while writing" for a token, nil for
    /// anything else.
    static func phaseClause(_ phase: String) -> String? {
        let name = phase.lowercased()
        if name.hasPrefix("prefill") || name.hasPrefix("replay") { return "while reading" }
        if name.hasPrefix("decode") { return "while writing" }
        return nil
    }

    /// "52%": a share to whole percent.
    static func share(_ fraction: Double) -> String {
        guard fraction.isFinite else { return "" }
        return "\(Int((min(max(fraction, 0), 1) * 100).rounded()))%"
    }

    static func spokenShare(_ fraction: Double) -> String {
        guard fraction.isFinite else { return "" }
        return "\(Int((min(max(fraction, 0), 1) * 100).rounded())) percent"
    }

    /// Rising, falling or steady, from the first and last thirds of a trace.
    /// Nil for fewer than three samples.
    static func trend(_ samples: [Double]) -> String? {
        let values = samples.filter(\.isFinite)
        guard values.count >= 3 else { return nil }
        let third = max(1, values.count / 3)
        let early = values.prefix(third).reduce(0, +) / Double(third)
        let late = values.suffix(third).reduce(0, +) / Double(third)
        guard early > 0 else { return late > 0 ? "rising" : "steady" }
        let change = (late - early) / early
        if change > 0.1 { return "rising" }
        if change < -0.1 { return "falling" }
        return "steady"
    }

    /// The figure and its trend for VoiceOver: "1.7 tokens per second, rising".
    static func withTrend(_ spoken: String, _ samples: [Double]) -> String {
        guard let trend = trend(samples) else { return spoken }
        return "\(spoken), \(trend)"
    }
}

/// One labelled figure: "Peak" and "2.67 GB".
struct InstrumentFigure: Equatable, Identifiable {
    let label: String
    let value: String
    var spokenValue: String?
    var isFailure = false

    var id: String { label }
}

/// Labelled figures in one row of equal columns, label over value, each on
/// one line. At an accessibility text size, one row each. Each figure is one
/// VoiceOver element.
struct InstrumentFigures: View {
    let figures: [InstrumentFigure]

    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        if typeSize.isAccessibilitySize {
            VStack(alignment: .leading, spacing: MRSpace.s2) {
                ForEach(figures) {
                    InstrumentValueRow(
                        $0.label, value: $0.value, spokenValue: $0.spokenValue, isFailure: $0.isFailure)
                }
            }
        } else {
            HStack(alignment: .top, spacing: MRSpace.s2) {
                ForEach(figures) { figure($0) }
            }
        }
    }

    private func figure(_ figure: InstrumentFigure) -> some View {
        VStack(alignment: .leading, spacing: MRSpace.s0) {
            Text(figure.label)
                .mrTextStyle(.footnote)
                .lineLimit(1)
                .minimumScaleFactor(0.7)
            Text(figure.value)
                .font(MRTextStyle.body.font.monospacedDigit())
                .foregroundStyle(figure.isFailure ? AnyShapeStyle(MRColor.failure) : AnyShapeStyle(.primary))
                .lineLimit(1)
                .minimumScaleFactor(0.6)
                .contentTransition(.identity)
                .animation(nil, value: figure.value)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(figure.label)
        .accessibilityValue(figure.spokenValue ?? figure.value)
    }
}

/// A label and a value in a list row, with tabular digits.
struct InstrumentValueRow: View {
    let label: String
    let value: String
    var spokenValue: String?
    var isFailure = false

    init(_ label: String, value: String, spokenValue: String? = nil, isFailure: Bool = false) {
        self.label = label
        self.value = value
        self.spokenValue = spokenValue
        self.isFailure = isFailure
    }

    var body: some View {
        LabeledContent(label) {
            Text(value)
                .monospacedDigit()
                .foregroundStyle(isFailure ? AnyShapeStyle(MRColor.failure) : AnyShapeStyle(.secondary))
                .contentTransition(.identity)
                .animation(nil, value: value)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(label)
        .accessibilityValue(spokenValue ?? value)
    }
}

// MARK: - Stage

/// The one word for where a reply is, and what stands beside it.
struct InstrumentStatus: Equatable {
    enum Stage: Equatable {
        case preparing, reading, writing, done, stopped, failed

        var word: String {
            switch self {
            case .preparing: return "Preparing"
            case .reading: return "Reading"
            case .writing: return "Writing"
            case .done: return "Done"
            case .stopped: return "Stopped"
            case .failed: return "Failed"
            }
        }
    }

    let stage: Stage
    /// "Token 15" while writing; "About 3 minutes left", "Part 2 of 3" or
    /// "Token 12 of 37" (a chat being read again) while reading.
    let trailing: String?
    /// "Layer 17 of 40" while a layer is computed; nil otherwise.
    let layerCaption: String?
    let cells: [LayerCell]
    /// An earlier reply that finished, whose layers were not kept: every
    /// layer of its last pass was computed, so the bar is whole, as the live
    /// reply's is at its end.
    var isWhole = false

    var word: String { stage.word }

    init(snapshot: RunSnapshot) {
        cells = snapshot.ladder
        switch snapshot.state {
        case .finished:
            stage = .done
        case .cancelled:
            stage = .stopped
        case .halted, .refused:
            stage = .failed
        case .idle:
            stage = .preparing
        case .running, .validating:
            switch snapshot.generationStage {
            case .prefill: stage = .reading
            case .decode: stage = .writing
            case .terminal: stage = .done
            case .preparing: stage = .preparing
            case nil:
                let name = snapshot.phase?.name ?? ""
                if name == "prefill" {
                    stage = .reading
                } else if name.hasPrefix("decode ") {
                    stage = .writing
                } else {
                    stage = .preparing
                }
            }
        }

        switch stage {
        case .writing:
            let token = snapshot.phase?.name.split(separator: " ").last.flatMap { Int($0) }
            trailing = token.map { "Token \($0)" }
        case .reading:
            if let replay = snapshot.replayProgress {
                trailing = "Token \(MRFormat.grouped(replay.token)) of \(MRFormat.grouped(replay.of))"
            } else if let pass = snapshot.phase?.promptPass, pass.of > 1 {
                trailing = "Part \(min(pass.pass, pass.of)) of \(pass.of)"
            } else if let seconds = snapshot.prefillRemainingSecondsEstimate {
                trailing = MRFormat.timeLeft(seconds)
            } else {
                trailing = nil
            }
        default:
            trailing = nil
        }

        let running = stage == .reading || stage == .writing
        layerCaption = running ? LayerLadderAccessibility.caption(for: snapshot.ladder) : nil
    }

    /// An earlier reply's stage, from what its message kept.
    init(message: Message) {
        if message.failure == .stopped {
            stage = .stopped
        } else if message.namedError != nil || message.failure != nil {
            stage = .failed
        } else {
            stage = .done
        }
        trailing = nil
        layerCaption = nil
        cells = []
        isWhole = stage == .done
    }

    /// What VoiceOver reads for the whole status: "Writing, Token 15, 16 of
    /// 40 layers".
    var spokenValue: String {
        var parts = [word]
        if let trailing { parts.append(trailing) }
        if !cells.isEmpty {
            parts.append(LayerLadderAccessibility.spokenValue(for: cells))
        } else if isWhole {
            parts.append("all layers")
        }
        return parts.joined(separator: ", ")
    }
}

// MARK: - Layer bar

/// The bar's geometry: one row of segments filling the width it is given,
/// 1-point gaps, 2-point gaps once segments are wide enough to need them
/// (93 layers at 288 points are 2.1 points each).
enum LayerLadderGeometry {
    struct Metrics: Equatable {
        let cellWidth: CGFloat
        let spacing: CGFloat

        func occupiedWidth(cellCount: Int) -> CGFloat {
            guard cellCount > 0 else { return 0 }
            return cellWidth * CGFloat(cellCount) + spacing * CGFloat(max(0, cellCount - 1))
        }
    }

    static func metrics(availableWidth: CGFloat, cellCount: Int) -> Metrics {
        guard cellCount > 0, availableWidth > 0 else { return Metrics(cellWidth: 0, spacing: 0) }
        let gaps = CGFloat(max(0, cellCount - 1))
        func width(spacing: CGFloat) -> CGFloat {
            max(0, availableWidth - spacing * gaps) / CGFloat(cellCount)
        }
        let spacing: CGFloat = width(spacing: 2) >= 6 ? 2 : (width(spacing: 1) >= 1 ? 1 : 0)
        return Metrics(cellWidth: width(spacing: spacing), spacing: spacing)
    }
}

/// Layer counts in the bar's words. `LayerCell.index` is the engine's
/// zero-based index; every count here is one-based.
enum LayerLadderAccessibility {
    static func completedCount(in cells: [LayerCell]) -> Int {
        cells.filter { $0.status == .done }.count
    }

    /// "Layer 17 of 40" for the layer being computed; nil when none is.
    static func caption(for cells: [LayerCell]) -> String? {
        guard let current = cells.first(where: { $0.status == .computing }) else { return nil }
        return "Layer \(current.index + 1) of \(cells.count)"
    }

    /// The bar's VoiceOver value: "16 of 40 layers".
    static func spokenValue(for cells: [LayerCell]) -> String {
        "\(completedCount(in: cells)) of \(cells.count) layers"
    }

    /// The Mac's hover text for one segment: "Layer 17, 1.20 GB, 0.42 s".
    static func tooltip(for cell: LayerCell) -> String {
        var parts = ["Layer \(cell.index + 1)"]
        if cell.storedBytes > 0 { parts.append(MRFormat.size(cell.storedBytes)) }
        if let seconds = cell.wallSeconds, seconds.isFinite, seconds >= 0 {
            parts.append(String(format: "%.2f s", seconds))
        }
        return parts.joined(separator: ", ")
    }
}

/// One row of segments, one per layer: finished layers filled, the layer
/// being computed in the accent, the rest on the track. One VoiceOver
/// element, "Layers", valued "{done} of {total}".
struct LayerBar: View {
    let cells: [LayerCell]
    /// Drawn whole when there are no cells: an earlier reply that finished.
    var isWhole = false
    var height: CGFloat = 10

    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        GeometryReader { geometry in
            let metrics = LayerLadderGeometry.metrics(
                availableWidth: geometry.size.width, cellCount: cells.count)
            // Before the engine names its layers, and for an earlier reply
            // that did not finish, the bar's track holds its place; an
            // earlier reply that finished fills it.
            if cells.isEmpty {
                Capsule().fill(fill(isWhole ? .done : .pending))
                    .frame(height: height)
            }
            HStack(spacing: metrics.spacing) {
                ForEach(cells) { cell in
                    RoundedRectangle(cornerRadius: min(2, metrics.cellWidth / 2), style: .continuous)
                        .fill(fill(cell.status))
                        .frame(width: metrics.cellWidth, height: height)
                        #if os(macOS)
                            .help(LayerLadderAccessibility.tooltip(for: cell))
                        #endif
                }
            }
        }
        .frame(height: height)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Layers")
        .accessibilityValue(LayerLadderAccessibility.spokenValue(for: cells))
    }

    private func fill(_ status: LayerCell.Status) -> AnyShapeStyle {
        switch status {
        case .computing:
            return AnyShapeStyle(Color.accentColor)
        case .done:
            return AnyShapeStyle(Color.accentColor.opacity(contrast == .increased ? 0.7 : 0.45))
        case .pending, .staged:
            return contrast == .increased ? AnyShapeStyle(.tertiary) : AnyShapeStyle(MRColor.track)
        }
    }
}

// MARK: - Memory

/// Memory against the reply's limit, on the basis the engine declared.
///
/// Every figure is on the limit's basis. Most engines bound the whole app;
/// V4.1 bounds what the reply adds above what the app held when it started
/// (`RunTelemetry.entryFootprintBytes`), and then three rows show the parts:
/// This reply, Before this reply, App total.
///
/// The engine's last sample is taken after the reply let its weights go, so
/// a finished reply states its peak, never a "used" figure it no longer
/// holds.
struct InstrumentMemory: Equatable {
    /// Used, on the limit's basis (`budgetedFootprintBytes`).
    let usedBytes: UInt64
    let peakBytes: UInt64
    let limitBytes: UInt64
    /// The whole app, when the limit bounds only what the reply adds.
    var appBytes: UInt64?
    var entryBytes: UInt64?
    var latchedBreach = false
    var isTerminalSample = false
    /// The system's compressed share, while it is large.
    var compressedBytes: UInt64?
    /// The engine's own largest observation above the limit.
    var reportedOvershootBytes: UInt64?

    /// Compressed memory when it is at least a quarter of what the app uses:
    /// the share at which reading the weights back costs a pass more than its
    /// reads (the 8 GB iPhone's 2.4 of 2.7 GB). Nil below it, or unsampled.
    static func compressedShown(compressed: UInt64?, footprint: UInt64) -> UInt64? {
        guard let compressed, compressed > 0, compressed >= footprint / 4 else { return nil }
        return compressed
    }

    init(
        usedBytes: UInt64, peakBytes: UInt64, limitBytes: UInt64, appBytes: UInt64? = nil,
        entryBytes: UInt64? = nil, latchedBreach: Bool = false, isTerminalSample: Bool = false,
        compressedBytes: UInt64? = nil, reportedOvershootBytes: UInt64? = nil
    ) {
        self.usedBytes = usedBytes
        self.peakBytes = peakBytes
        self.limitBytes = limitBytes
        self.appBytes = appBytes
        self.entryBytes = entryBytes
        self.latchedBreach = latchedBreach
        self.isTerminalSample = isTerminalSample
        self.compressedBytes = compressedBytes
        self.reportedOvershootBytes = reportedOvershootBytes
    }

    init(telemetry: RunTelemetry, latchedBreach: Bool) {
        let terminal = telemetry.generationStage == .terminal
        self.init(
            usedBytes: telemetry.budgetedFootprintBytes,
            peakBytes: telemetry.peakFootprintBytes,
            limitBytes: telemetry.declaredBudgetBytes,
            appBytes: telemetry.budgetsWhatTheRunAdds ? telemetry.footprintBytes : nil,
            entryBytes: telemetry.entryFootprintBytes,
            latchedBreach: latchedBreach,
            isTerminalSample: terminal,
            compressedBytes: terminal
                ? nil
                : Self.compressedShown(
                    compressed: telemetry.compressedBytes, footprint: telemetry.footprintBytes),
            reportedOvershootBytes: telemetry.instrumentation?.budgetSentry
                .flatMap { $0.worstOvershootBytes > 0 ? $0.worstOvershootBytes : nil })
    }

    /// An earlier reply's memory: its peak against its limit.
    init(message telemetry: MessageTelemetry) {
        self.init(
            usedBytes: telemetry.peakFootprintBytes, peakBytes: telemetry.peakFootprintBytes,
            limitBytes: telemetry.declaredBudgetBytes,
            latchedBreach: !telemetry.budgetRespected, isTerminalSample: true)
    }

    var addsAboveEntry: Bool { entryBytes != nil }

    var breached: Bool { latchedBreach || peakBytes > limitBytes }

    /// How far over the limit the reply went, when it did and the engine
    /// measured by how much.
    var overBytes: UInt64? {
        guard breached else { return nil }
        let measured = peakBytes > limitBytes ? peakBytes - limitBytes : 0
        let over = max(measured, reportedOvershootBytes ?? 0)
        return over > 0 ? over : nil
    }

    /// "Over the limit by 300 MB", or without a figure when the engine
    /// latched the breach without one.
    var overText: String? {
        guard breached else { return nil }
        guard let overBytes else { return "Over the limit" }
        return "Over the limit by \(MRFormat.size(overBytes))"
    }

    /// The gauge's value: what the reply uses now, or its peak once it is done.
    var tileValue: String { MRFormat.size(isTerminalSample ? peakBytes : usedBytes) }

    var tileCaption: String {
        if let overBytes { return "over by \(MRFormat.size(overBytes))" }
        return "of \(MRFormat.size(limitBytes))"
    }

    var tileSpoken: String {
        let value = MRFormat.spokenSize(isTerminalSample ? peakBytes : usedBytes)
        if let overBytes { return "\(value), over the limit by \(MRFormat.spokenSize(overBytes))" }
        return "\(value) of \(MRFormat.spokenSize(limitBytes))"
    }

    /// The figures under the bar.
    var figures: [InstrumentFigure] {
        var figures: [InstrumentFigure] = []
        if !isTerminalSample {
            figures.append(figure("Used", usedBytes))
        }
        figures.append(figure("Peak", peakBytes, failure: breached))
        figures.append(figure("Limit", limitBytes))
        if let compressedBytes {
            figures.append(figure("Compressed", compressedBytes))
        }
        return figures
    }

    /// The parts of the app's memory, when the limit bounds what the reply
    /// adds. After the reply only the part that was there before it is
    /// still a fact about the reply.
    var rows: [InstrumentFigure] {
        guard let entryBytes else { return [] }
        if isTerminalSample {
            return [figure("Before this reply", entryBytes)]
        }
        var rows = [figure("This reply", usedBytes), figure("Before this reply", entryBytes)]
        if let appBytes { rows.append(figure("App total", appBytes)) }
        return rows
    }

    /// What the summary's Memory gauge does not say, as rows: the peak while
    /// the reply is written, the parts of the app's memory, and a large
    /// compressed share. The gauge holds what is used (the peak once the
    /// reply is done) and the limit.
    var details: [InstrumentFigure] {
        var rows: [InstrumentFigure] = []
        if !isTerminalSample {
            rows.append(figure("Peak", peakBytes, failure: breached))
        }
        rows += self.rows.filter { $0.label != "This reply" }
        if let compressedBytes {
            rows.append(figure("Compressed", compressedBytes))
        }
        return rows
    }

    /// The bar's fill: what is used now, or the peak once the reply is done,
    /// against the larger of the limit and the peak. Under 1 while the reply
    /// is inside its limit.
    var fillFraction: Double {
        let ceiling = Double(max(1, max(limitBytes, peakBytes)))
        return min(1, Double(isTerminalSample ? peakBytes : usedBytes) / ceiling)
    }

    var peakFraction: Double {
        min(1, Double(peakBytes) / Double(max(1, max(limitBytes, peakBytes))))
    }

    var limitFraction: Double {
        min(1, Double(limitBytes) / Double(max(1, max(limitBytes, peakBytes))))
    }

    private func figure(_ label: String, _ bytes: UInt64, failure: Bool = false) -> InstrumentFigure {
        InstrumentFigure(
            label: label, value: MRFormat.size(bytes), spokenValue: MRFormat.spokenSize(bytes),
            isFailure: failure)
    }
}

/// The memory bar: the fill against the limit, a peak mark that only moves
/// right, and the limit's mark when a reply went past it.
struct MemoryBar: View {
    let memory: InstrumentMemory
    var height: CGFloat = 8
    var sampleInterval: TimeInterval = MRMotion.progressCap

    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        GeometryReader { geometry in
            let width = geometry.size.width
            ZStack(alignment: .leading) {
                Capsule().fill(MRColor.track)
                if contrast == .increased {
                    Capsule().strokeBorder(MRColor.separator, lineWidth: 1)
                }
                Capsule()
                    .fill(memory.breached ? AnyShapeStyle(MRColor.failure) : AnyShapeStyle(Color.accentColor))
                    .frame(width: max(0, width * memory.fillFraction))
                    .mrAnimation(.progress, value: memory.fillFraction, sampleInterval: sampleInterval)
                Rectangle()
                    .fill(.primary)
                    .frame(width: 2)
                    .offset(x: max(0, width * memory.peakFraction - 2))
                if memory.breached {
                    Rectangle()
                        .fill(MRColor.background)
                        .frame(width: 1)
                        .offset(x: max(0, width * memory.limitFraction - 1))
                }
            }
        }
        .frame(height: height)
        .accessibilityHidden(true)
    }
}

// MARK: - Gauges

/// One gauge of the summary: a label, a value, a caption and a trace or bar.
/// A gauge that will have a value shortly is `pending` and drawn redacted.
struct InstrumentTile: Equatable, Identifiable {
    enum Kind: String, Equatable {
        case speed, memory, disk, temperature
    }

    enum Tone: Equatable, Sendable {
        case normal
        /// Orange: Hot.
        case attention
        /// Red: over the limit.
        case failure

        var color: Color? {
            switch self {
            case .normal: return nil
            case .attention: return MRColor.attention
            case .failure: return MRColor.failure
            }
        }
    }

    let kind: Kind
    var value: String = ""
    var caption: String?
    /// The last 60 seconds of samples, oldest first, drawn as a trace when
    /// there are at least two.
    var samples: [Double] = []
    /// Memory against the limit, drawn as its bar.
    var memory: InstrumentMemory?
    var tone: Tone = .normal
    var spokenValue: String?
    var isPending = false

    var id: Kind { kind }

    var label: String {
        switch kind {
        case .speed: return "Speed"
        case .memory: return "Memory"
        case .disk: return "Disk"
        case .temperature: return "Temperature"
        }
    }

    var seriesColor: Color {
        switch kind {
        case .speed: return MRColor.seriesLayers
        case .disk: return MRColor.seriesWaitingOnDisk
        case .memory, .temperature: return MRColor.seriesLayers
        }
    }

    static func pending(_ kind: Kind) -> InstrumentTile {
        // A value of the gauge's usual width, so the redacted bar has its size.
        let sample: String
        switch kind {
        case .speed: sample = "1.7 tok/s"
        case .memory: sample = "2.67 GB"
        case .disk: sample = "1.04 GB/s"
        case .temperature: sample = "Normal"
        }
        return InstrumentTile(kind: kind, value: sample, isPending: true)
    }

    /// "566 MB/token": what a token read, short enough for a gauge's caption.
    static func perToken(_ bytes: UInt64) -> String {
        "\(MRFormat.size(bytes))/token"
    }
}

extension InstrumentTile {
    /// The four gauges for a live or finished reply, in order. While a reply
    /// is written a gauge whose figure is not in yet is a placeholder; after
    /// it, a gauge whose figure the engine does not report is absent.
    static func tiles(for snapshot: RunSnapshot) -> [InstrumentTile] {
        let running = snapshot.state.isRunning
        var tiles: [InstrumentTile] = []

        // Speed: the rate, the tokens written and their trace.
        let speedSamples = speedTrace(snapshot)
        if let rate = snapshot.tokensPerSecond, rate > 0, let value = MRFormat.statusRate(rate) {
            let written =
                snapshot.decodeTokensCompleted > 0
                ? MRFormat.tokens(snapshot.decodeTokensCompleted) : nil
            tiles.append(
                InstrumentTile(
                    kind: .speed, value: value, caption: written, samples: speedSamples,
                    spokenValue: MRFormat.spokenStatusRate(rate).map {
                        running ? InstrumentWords.withTrend($0, speedSamples) : $0
                    }))
        } else if running {
            tiles.append(.pending(.speed))
        }

        // Memory: what the reply uses (its peak once it is done) of the limit.
        if let telemetry = snapshot.telemetry {
            let memory = InstrumentMemory(telemetry: telemetry, latchedBreach: snapshot.budgetBreached)
            tiles.append(
                InstrumentTile(
                    kind: .memory, value: memory.tileValue, caption: memory.tileCaption,
                    memory: memory, tone: memory.breached ? .failure : .normal,
                    spokenValue: memory.tileSpoken))
        } else if running {
            tiles.append(.pending(.memory))
        }

        // Disk: the read rate (the last window's while the reply is written),
        // what a token read and the trace. A window that read nothing is a
        // measured zero, not a missing figure.
        let reportsBytes = snapshot.telemetry?.reportsByteAccounting ?? true
        let diskSamples = diskTrace(snapshot.flow)
        let rate =
            running
            ? (snapshot.flow.last?.totalBytesPerSecond ?? snapshot.readBytesPerSecond)
            : (snapshot.readBytesPerSecond ?? snapshot.flow.last?.totalBytesPerSecond)
        let diskValue: String? = rate.flatMap { rate in
            guard rate.isFinite else { return nil }
            if rate == 0 { return running ? "0 MB/s" : nil }
            return MRFormat.bytesPerSecond(rate)
        }
        if reportsBytes, let rate, let diskValue {
            var tile = InstrumentTile(kind: .disk, value: diskValue, samples: diskSamples)
            if let bytes = snapshot.bytesPerToken, bytes > 0 {
                tile.caption = InstrumentTile.perToken(bytes)
            }
            let spoken =
                spokenRate(rate)
                + (snapshot.bytesPerToken.flatMap { $0 > 0 ? $0 : nil }.map {
                    ", \(MRFormat.spokenSize($0)) per token"
                } ?? "")
            tile.spokenValue = running ? InstrumentWords.withTrend(spoken, diskSamples) : spoken
            tiles.append(tile)
        } else if running, reportsBytes {
            tiles.append(.pending(.disk))
        }

        // Temperature.
        if let state = snapshot.telemetry?.thermalState {
            if let word = InstrumentWords.temperature(state) {
                tiles.append(
                    InstrumentTile(
                        kind: .temperature, value: word,
                        tone: InstrumentWords.temperatureTone(state)))
            }
        } else if running {
            tiles.append(.pending(.temperature))
        }
        return tiles
    }

    /// The gauges of an earlier reply, from what its message kept.
    static func tiles(for message: Message) -> [InstrumentTile] {
        guard let telemetry = message.telemetry else { return [] }
        var tiles: [InstrumentTile] = []
        if let rate = telemetry.tokensPerSecond, rate > 0, let value = MRFormat.statusRate(rate) {
            let written = max(0, message.tokenIDs.count - 1)
            tiles.append(
                InstrumentTile(
                    kind: .speed, value: value,
                    caption: written > 0 ? MRFormat.tokens(written) : nil,
                    spokenValue: MRFormat.spokenStatusRate(rate)))
        }
        let memory = InstrumentMemory(message: telemetry)
        tiles.append(
            InstrumentTile(
                kind: .memory, value: memory.tileValue, caption: memory.tileCaption,
                memory: memory, tone: memory.breached ? .failure : .normal,
                spokenValue: memory.tileSpoken))
        if let bytes = telemetry.bytesPerToken, bytes > 0 {
            tiles.append(
                InstrumentTile(
                    kind: .disk, value: InstrumentTile.perToken(bytes),
                    spokenValue: "\(MRFormat.spokenSize(bytes)) per token"))
        }
        if let name = telemetry.thermalState,
            let word = InstrumentWords.temperature(ThermalStateName(name: name))
        {
            tiles.append(
                InstrumentTile(
                    kind: .temperature, value: word,
                    tone: InstrumentWords.temperatureTone(ThermalStateName(name: name))))
        }
        return tiles
    }

    /// Four placeholders, for a reply the engine has not accepted yet.
    static let preparing: [InstrumentTile] = [
        .pending(.speed), .pending(.memory), .pending(.disk), .pending(.temperature),
    ]

    /// Tokens a second for each token finished in the last 60 seconds of
    /// writing, oldest first. A reply slower than a token every 30 seconds
    /// keeps its last two tokens, so its trace still has a direction.
    static func speedTrace(_ snapshot: RunSnapshot) -> [Double] {
        let decode = snapshot.tokens.filter {
            !$0.isPrefillToken && $0.secondsSincePreviousToken.isFinite
                && $0.secondsSincePreviousToken > 0
        }
        var trace: [Double] = []
        var seconds = 0.0
        for token in decode.reversed() {
            if seconds >= 60, trace.count >= 2 { break }
            trace.append(1 / token.secondsSincePreviousToken)
            seconds += token.secondsSincePreviousToken
        }
        return trace.reversed()
    }

    /// Read rate over the last 60 seconds of the engine's half-second
    /// windows, oldest first.
    static func diskTrace(_ flow: [FlowSample]) -> [Double] {
        DiskChart.window(flow).map(\.totalBytesPerSecond)
    }

    private static func spokenRate(_ rate: Double) -> String {
        let text = rate == 0 ? "0 MB/s" : (MRFormat.bytesPerSecond(rate) ?? "")
        return text
            .replacingOccurrences(of: " GB/s", with: " gigabytes per second")
            .replacingOccurrences(of: " MB/s", with: " megabytes per second")
    }
}

/// The gauges side by side in equal columns; two by two at an accessibility
/// text size.
struct InstrumentGauges: View {
    let tiles: [InstrumentTile]

    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        let columns = typeSize.isAccessibilitySize ? 2 : max(1, tiles.count)
        VStack(alignment: .leading, spacing: MRSpace.s3) {
            ForEach(Array(stride(from: 0, to: tiles.count, by: columns)), id: \.self) { start in
                HStack(alignment: .top, spacing: MRSpace.s3) {
                    ForEach(tiles[start..<min(start + columns, tiles.count)]) { tile in
                        InstrumentGauge(tile: tile)
                    }
                    // A short last row keeps the columns of the rows above.
                    ForEach(0..<max(0, start + columns - tiles.count), id: \.self) { _ in
                        Color.clear.frame(maxWidth: .infinity, maxHeight: 0)
                    }
                }
            }
        }
    }
}

/// One gauge: a label, a value, a caption line and a trace or bar. Each part
/// is one line of its own height whether or not it has anything to show, so
/// a gauge is as tall while a reply is written as after it.
struct InstrumentGauge: View {
    let tile: InstrumentTile

    @ScaledMetric(relativeTo: .footnote) private var graphicHeight: CGFloat = 14

    var body: some View {
        VStack(alignment: .leading, spacing: MRSpace.s0) {
            InstrumentLine(MRTextStyle.footnote.font) {
                Text(tile.label)
                    .foregroundStyle(.secondary)
                    .minimumScaleFactor(0.5)
            }
            InstrumentLine(MRTextStyle.gauge.font) {
                Text(tile.value)
                    .foregroundStyle(tile.tone.color.map { AnyShapeStyle($0) } ?? AnyShapeStyle(.primary))
                    .minimumScaleFactor(0.5)
                    .contentTransition(.identity)
                    .animation(nil, value: tile.value)
            }
            InstrumentLine(MRTextStyle.footnote.font.monospacedDigit()) {
                Text(tile.caption ?? "")
                    .foregroundStyle(tile.tone == .failure ? AnyShapeStyle(MRColor.failure) : AnyShapeStyle(.secondary))
                    .minimumScaleFactor(0.5)
                    .contentTransition(.identity)
                    .animation(nil, value: tile.caption)
            }
            graphic
                .frame(maxWidth: .infinity)
                .frame(height: graphicHeight)
                .padding(.top, MRSpace.s1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .redacted(reason: tile.isPending ? .placeholder : [])
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(tile.label)
        .accessibilityValue(
            tile.isPending
                ? "Not yet measured"
                : [tile.spokenValue ?? tile.value, tile.caption].compactMap { $0 }.joined(separator: ", "))
    }

    @ViewBuilder private var graphic: some View {
        if let memory = tile.memory {
            MemoryBar(memory: memory, height: 6)
        } else if tile.samples.count >= 2 {
            MRSparkline(samples: tile.samples, color: tile.seriesColor)
        } else {
            Color.clear
        }
    }
}

/// The block at the top of the panel: the stage in a line over the layer
/// bar, then Speed, Memory, Disk and Temperature side by side. It keeps one
/// height from the moment a reply is prepared to after it ends.
struct InstrumentSummary: View {
    let status: InstrumentStatus
    let tiles: [InstrumentTile]

    init(snapshot: RunSnapshot) {
        status = InstrumentStatus(snapshot: snapshot)
        tiles =
            snapshot.acceptance == nil && snapshot.state.isRunning
            ? InstrumentTile.preparing : InstrumentTile.tiles(for: snapshot)
    }

    init(message: Message) {
        status = InstrumentStatus(message: message)
        tiles = InstrumentTile.tiles(for: message)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: MRSpace.s3) {
            InstrumentStatusRow(status: status)
            InstrumentGauges(tiles: tiles)
        }
        .padding(.vertical, MRSpace.s1)
    }
}

/// The stage word in headline type with what stands beside it, and under it
/// the layer bar. Every part of the line is there in every state, empty
/// where there is nothing to say, so the line never changes its height.
struct InstrumentStatusRow: View {
    let status: InstrumentStatus

    var body: some View {
        VStack(alignment: .leading, spacing: MRSpace.s2) {
            HStack(alignment: .firstTextBaseline, spacing: MRSpace.s2) {
                Text(status.word)
                    .font(MRTextStyle.headline.font)
                    .lineLimit(1)
                    .fixedSize()
                InstrumentLine(MRTextStyle.secondary.font.monospacedDigit()) {
                    Text(status.trailing ?? "")
                        .foregroundStyle(.secondary)
                        .minimumScaleFactor(0.7)
                        .contentTransition(.identity)
                        .animation(nil, value: status.trailing)
                }
                Text(status.layerCaption ?? " ")
                    .font(MRTextStyle.footnote.font.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .layoutPriority(1)
                    .contentTransition(.identity)
                    .animation(nil, value: status.layerCaption)
            }
            LayerBar(cells: status.cells, isWhole: status.isWhole)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Stage")
        .accessibilityValue(status.spokenValue)
        .accessibilityIdentifier("instruments-current-stage")
    }
}

/// One line of text as tall as its font's line whatever it holds: the text
/// takes the width it is given, shrinks to fit it, and never changes the
/// line's height, so a value that shrinks moves nothing under it.
struct InstrumentLine<Content: View>: View {
    let font: Font
    @ViewBuilder var content: Content

    init(_ font: Font, @ViewBuilder content: () -> Content) {
        self.font = font
        self.content = content()
    }

    var body: some View {
        Text(" ")
            .font(font)
            .frame(maxWidth: .infinity)
            .hidden()
            .overlay(alignment: .leading) {
                content
                    .font(font)
                    .lineLimit(1)
            }
    }
}

// MARK: - Legends

/// One line of a legend under a stacked bar: the slice's colour, its name,
/// its value and its share, the figures right-aligned in their columns.
struct LegendRow: View {
    let style: AnyShapeStyle
    let name: String
    let value: String
    let share: String

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: MRSpace.s2) {
            RoundedRectangle(cornerRadius: 2, style: .continuous)
                .fill(style)
                .frame(width: 8, height: 8)
                .accessibilityHidden(true)
            Text(name)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
            Text(value)
                .monospacedDigit()
                .fixedSize()
            Text(share)
                .monospacedDigit()
                .frame(minWidth: 36, alignment: .trailing)
                .fixedSize()
        }
        .font(MRTextStyle.footnote.font)
        .foregroundStyle(.secondary)
    }
}

// MARK: - Time

/// One pass kind's wall time, split into the terms the engine measured.
///
/// What the bar draws and the table lists are the same slices in the same
/// order: the largest named terms, then "Smaller steps" for the rest when
/// there are more than the limit, then "Not measured", the time no term
/// claimed. Every slice has its row and the rows sum to the pass. Terms the
/// engine reports beside the pass (a background reader's time) are not drawn:
/// they overlap the pass, and adding them would make the parts exceed it.
struct PhaseSplitBar: View {
    let summary: RunPhaseSummary
    /// Named rows, the last of them standing for every smaller term when
    /// there are more, so a 16-term V4.1 pass is six rows.
    var namedTermLimit = 5

    /// The slice that stands for the terms past the limit.
    static let otherTerms = "otherTerms"

    static func segments(of summary: RunPhaseSummary, namedLimit: Int = 5) -> [RunPhaseTerm] {
        let ordered = summary.orderedTermsWithResidual.filter { $0.seconds > 0 }
        let named = ordered.filter { $0.name != RunPhaseTermName.unattributed }
        let residual = ordered.filter { $0.name == RunPhaseTermName.unattributed }
        let limit = max(1, namedLimit)
        guard named.count > limit else { return named + residual }
        let shown = named.prefix(limit - 1)
        let rest = named.dropFirst(limit - 1)
        let other = RunPhaseTerm(
            name: otherTerms, seconds: rest.reduce(0) { $0 + $1.seconds }, count: nil)
        return Array(shown) + [other] + residual
    }

    /// The names "Smaller steps" stands for, for its tooltip.
    static func otherTermNames(of summary: RunPhaseSummary, namedLimit: Int = 5) -> [String] {
        let named = summary.orderedTermsWithResidual.filter {
            $0.seconds > 0 && $0.name != RunPhaseTermName.unattributed
        }
        guard named.count > max(1, namedLimit) else { return [] }
        return named.dropFirst(max(1, namedLimit) - 1).map {
            RunPhaseTermName.displayName(for: $0.name)
        }
    }

    static func label(for name: String) -> String {
        if name == otherTerms { return "Smaller steps" }
        if name == RunPhaseTermName.unattributed { return "Not measured" }
        return RunPhaseTermName.displayName(for: name)
    }

    /// "Reading", "Writing, average of 12 tokens".
    static func title(for summary: RunPhaseSummary) -> String {
        switch summary.passKind {
        case .prefill: return "Reading"
        case .decode:
            return summary.passCount > 1
                ? "Writing, average of \(MRFormat.grouped(summary.passCount)) tokens" : "Writing"
        }
    }

    /// "0.29 s", "72.0 s", "2:58"; a term under 5 ms reads "Under 0.01 s"
    /// rather than a zero.
    static func seconds(_ value: Double) -> String {
        value.isFinite && value > 0 && value < 0.005 ? "Under 0.01 s" : MRFormat.phaseSeconds(value)
    }

    var slices: [RunPhaseTerm] { Self.segments(of: summary, namedLimit: namedTermLimit) }
    var rows: [RunPhaseTerm] { slices }
    var title: String { Self.title(for: summary) }

    /// An aggregate is read per pass: the average token, not a total.
    private var passDivisor: Double { summary.passCount > 1 ? Double(summary.passCount) : 1 }
    var perPassSeconds: Double { summary.secondsPerPass ?? summary.passSeconds }

    func share(of term: RunPhaseTerm) -> Double? {
        guard summary.passSeconds > 0 else { return nil }
        return term.seconds / summary.passSeconds
    }

    var body: some View {
        VStack(alignment: .leading, spacing: MRSpace.s2) {
            HStack(alignment: .firstTextBaseline) {
                Text(title)
                    .font(MRTextStyle.body.font)
                Spacer(minLength: MRSpace.s2)
                Text(MRFormat.phaseSeconds(perPassSeconds))
                    .font(MRTextStyle.body.font.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            bar
            VStack(alignment: .leading, spacing: MRSpace.s1) {
                ForEach(rows, id: \.name) { term in
                    LegendRow(
                        style: PhaseTermPalette.color(for: term.name),
                        name: Self.label(for: term.name),
                        value: Self.seconds(term.seconds / passDivisor),
                        share: share(of: term).map(InstrumentWords.share) ?? "")
                        #if os(macOS)
                            .help(term.name == Self.otherTerms
                                ? Self.otherTermNames(of: summary, namedLimit: namedTermLimit)
                                    .joined(separator: ", ")
                                : "")
                        #endif
                }
            }
        }
        .padding(.vertical, MRSpace.s1)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(title)
        .accessibilityValue(accessibilityValue)
    }

    private var bar: some View {
        GeometryReader { geometry in
            let gaps = CGFloat(max(0, slices.count - 1))
            let total = max(0.0001, slices.reduce(0) { $0 + max(0, $1.seconds) })
            let width = max(0, geometry.size.width - gaps)
            HStack(spacing: 1) {
                ForEach(slices, id: \.name) { term in
                    Rectangle()
                        .fill(PhaseTermPalette.color(for: term.name))
                        .frame(width: width * CGFloat(max(0, term.seconds) / total))
                }
            }
        }
        .frame(height: 10)
        .clipShape(Capsule())
    }

    private var accessibilityValue: String {
        let parts = rows.map { term in
            "\(Self.label(for: term.name)) "
                + MRFormat.phaseSecondsSpoken(term.seconds / passDivisor)
                + (share(of: term).map { ", \(InstrumentWords.spokenShare($0))" } ?? "")
        }
        return "\(MRFormat.phaseSecondsSpoken(perPassSeconds)) per pass: "
            + parts.joined(separator: "; ")
    }
}

/// One colour per term, from the four series and the neutral fills: blue for
/// layer reads, green for expert work, orange for waiting on disk, purple for
/// the GPU, grey for the rest. Members of one series step down in opacity, so
/// two neighbours of one kind stay two slices; the 1-point gap between
/// slices does the same at every opacity.
enum PhaseTermPalette {
    private static let assigned: [String: (Color, Double)] = [
        // Layer reads.
        RunPhaseTermName.deterministicRead: (MRColor.seriesLayers, 1),
        RunPhaseTermName.outputHeadRead: (MRColor.seriesLayers, 0.7),
        RunPhaseTermName.engramPageRead: (MRColor.seriesLayers, 0.45),
        RunPhaseTermName.ngramRowRead: (MRColor.seriesLayers, 0.45),

        // Waiting on disk.
        RunPhaseTermName.expertIOWait: (MRColor.seriesWaitingOnDisk, 1),
        RunPhaseTermName.stagerWait: (MRColor.seriesWaitingOnDisk, 0.6),
        RunPhaseTermName.stagedRead: (MRColor.seriesWaitingOnDisk, 0.35),

        // Expert work.
        RunPhaseTermName.expertGatherCompute: (MRColor.seriesExperts, 1),
        RunPhaseTermName.expertStackCopy: (MRColor.seriesExperts, 0.75),
        RunPhaseTermName.lightningIndexer: (MRColor.seriesExperts, 0.55),
        RunPhaseTermName.expertOther: (MRColor.seriesExperts, 0.4),

        // The GPU.
        RunPhaseTermName.gpuWait: (MRColor.seriesGPU, 1),
        RunPhaseTermName.routingWithScoreWait: (MRColor.seriesGPU, 0.75),
        RunPhaseTermName.gpuSubmit: (MRColor.seriesGPU, 0.55),
        RunPhaseTermName.attentionBarrier: (MRColor.seriesGPU, 0.55),
        RunPhaseTermName.sparseAttention: (MRColor.seriesGPU, 0.4),
        RunPhaseTermName.outputHeadCompute: (MRColor.seriesGPU, 0.3),
    ]

    static func color(for name: String) -> AnyShapeStyle {
        if let assigned = assigned[name] {
            return AnyShapeStyle(assigned.0.opacity(assigned.1))
        }
        if name == RunPhaseTermName.unattributed { return AnyShapeStyle(Color.gray.opacity(0.22)) }
        if name == PhaseSplitBar.otherTerms { return AnyShapeStyle(Color.gray.opacity(0.42)) }
        return AnyShapeStyle(Color.gray.opacity(0.6))
    }
}

// MARK: - Disk

/// The read rate over the last 60 seconds, as two stacked areas: Layers and
/// Experts. It extends by one sample at each half-second window.
struct DiskChart: View {
    let samples: [FlowSample]

    struct Point: Identifiable {
        let id: String
        let seconds: Double
        let series: String
        let bytesPerSecond: Double
    }

    /// The samples of the last 60 seconds, oldest first.
    static func window(_ flow: [FlowSample]) -> [FlowSample] {
        guard let last = flow.last else { return [] }
        return flow.filter { last.at.timeIntervalSince($0.at) <= 60 }
    }

    static func points(_ flow: [FlowSample]) -> [Point] {
        let window = window(flow)
        guard let last = window.last else { return [] }
        return window.flatMap { sample -> [Point] in
            let seconds = sample.at.timeIntervalSince(last.at)
            return [
                Point(
                    id: "\(sample.id)-layers", seconds: seconds, series: "Layers",
                    bytesPerSecond: sample.deterministicBytesPerSecond),
                Point(
                    id: "\(sample.id)-experts", seconds: seconds, series: "Experts",
                    bytesPerSecond: sample.expertBytesPerSecond),
            ]
        }
    }

    var body: some View {
        let points = Self.points(samples)
        Chart(points) { point in
            AreaMark(
                x: .value("Seconds", point.seconds),
                y: .value("Read rate", point.bytesPerSecond),
                stacking: .standard)
                .foregroundStyle(by: .value("Series", point.series))
                .interpolationMethod(.monotone)
        }
        .chartForegroundStyleScale([
            "Layers": MRColor.seriesLayers.opacity(0.75), "Experts": MRColor.seriesExperts.opacity(0.75),
        ])
        .chartXScale(domain: -60.0...0.0)
        .chartXAxis(.hidden)
        .chartYAxis {
            AxisMarks(position: .trailing, values: .automatic(desiredCount: 3)) { value in
                AxisGridLine()
                AxisValueLabel {
                    if let rate = value.as(Double.self) {
                        Text(MRFormat.bytesPerSecond(rate) ?? "0")
                            .monospacedDigit()
                    }
                }
            }
        }
        .chartLegend(position: .bottom, alignment: .leading)
        .frame(height: 120)
        .mrAnimation(.progress, value: samples.count, sampleInterval: 0.5)
        .accessibilityLabel("Read rate")
        .accessibilityChartDescriptor(DiskChartDescriptor(samples: Self.window(samples)))
    }
}

/// The audio graph of the disk chart: seconds against read rate, one series
/// each for Layers and Experts.
struct DiskChartDescriptor: AXChartDescriptorRepresentable {
    let samples: [FlowSample]

    func makeChartDescriptor() -> AXChartDescriptor {
        let last = samples.last?.at ?? Date()
        let maximum = max(1, samples.map(\.totalBytesPerSecond).max() ?? 1)
        let x = AXNumericDataAxisDescriptor(
            title: "Seconds", range: -60...0, gridlinePositions: []
        ) { "\(Int(-$0.rounded())) seconds ago" }
        let y = AXNumericDataAxisDescriptor(
            title: "Read rate", range: 0...maximum, gridlinePositions: []
        ) { MRFormat.bytesPerSecond($0) ?? "None" }
        func series(_ name: String, _ value: (FlowSample) -> Double) -> AXDataSeriesDescriptor {
            AXDataSeriesDescriptor(
                name: name, isContinuous: true,
                dataPoints: samples.map {
                    AXDataPoint(x: $0.at.timeIntervalSince(last), y: value($0))
                })
        }
        return AXChartDescriptor(
            title: "Read rate", summary: nil, xAxis: x, yAxis: y, additionalAxes: [],
            series: [
                series("Layers", \.deterministicBytesPerSecond),
                series("Experts", \.expertBytesPerSecond),
            ])
    }
}

/// The rows under the disk chart. Each appears when the engine reports it.
enum DiskRows {
    static func rows(stalls: StallAccounting?, readAhead: ReadAheadAccounting?) -> [InstrumentFigure] {
        var rows: [InstrumentFigure] = []
        if let stalls, let fraction = stalls.ioWaitFraction {
            rows.append(
                InstrumentFigure(
                    label: "Waiting on disk",
                    value: "\(MRFormat.clock(stalls.computeWaitedOnIOSeconds))   "
                        + InstrumentWords.share(fraction),
                    spokenValue: "\(MRFormat.phaseSecondsSpoken(stalls.computeWaitedOnIOSeconds)), "
                        + InstrumentWords.spokenShare(fraction)))
        }
        if let readAhead, let early = readAhead.overlapEfficiency {
            rows.append(
                InstrumentFigure(
                    label: "Read ahead",
                    value: "\(InstrumentWords.share(early)) of reads finished early",
                    spokenValue: "\(InstrumentWords.spokenShare(early)) of reads finished early"))
        }
        if let readAhead, readAhead.peakStagedBytes > 0 {
            rows.append(
                InstrumentFigure(
                    label: "Largest read-ahead buffer", value: MRFormat.size(readAhead.peakStagedBytes),
                    spokenValue: MRFormat.spokenSize(readAhead.peakStagedBytes)))
        }
        return rows
    }
}

// MARK: - Expert cache

enum ExpertCacheFigures {
    /// Whether the section shows: from the first expert request.
    static func shows(_ cache: CacheStrip?) -> Bool {
        guard let cache else { return false }
        return (cache.hits ?? 0) + (cache.misses ?? 0) > 0
    }

    /// Hit rate, Reused, Loaded, Evicted, then Not cached and Held when not
    /// zero. When the cache is off: Off, and Loaded.
    static func figures(_ cache: CacheStrip) -> [InstrumentFigure] {
        func count(_ label: String, _ value: Int?) -> InstrumentFigure? {
            guard let value, value >= 0 else { return nil }
            return InstrumentFigure(label: label, value: MRFormat.grouped(value))
        }
        if cache.isDisabled {
            return [InstrumentFigure(label: "Cache", value: "Off"), count("Loaded", cache.misses)]
                .compactMap { $0 }
        }
        var figures: [InstrumentFigure] = []
        if let rate = cache.hitRate {
            figures.append(
                InstrumentFigure(
                    label: "Hit rate", value: MRFormat.percent(rate),
                    spokenValue: String(format: "%.1f percent", rate * 100)))
        }
        figures += [
            count("Reused", cache.hits), count("Loaded", cache.misses),
            count("Evicted", cache.evictions),
        ].compactMap { $0 }
        if let rejected = cache.rejectedAdmissions, rejected > 0 {
            figures.append(InstrumentFigure(label: "Not cached", value: MRFormat.grouped(rejected)))
        }
        if let held = cache.pinnedExpertCount, held > 0 {
            figures.append(InstrumentFigure(label: "Held", value: MRFormat.grouped(held)))
        }
        return figures
    }
}

// MARK: - Temperature history

enum TemperatureHistory {
    /// "Warm at 2:58, while reading", one line per change after the state
    /// the reply started in. Empty when the state did not change.
    static func lines(_ trail: [ThermalTransition]) -> [String] {
        guard let first = trail.first else { return [] }
        var lines: [String] = []
        var previous = first.state
        for item in trail.dropFirst() where item.state != previous {
            previous = item.state
            guard let word = InstrumentWords.temperature(item.state) else { continue }
            var line = "\(word) at \(MRFormat.clock(item.atSeconds))"
            if let clause = InstrumentWords.phaseClause(item.phase) { line += ", \(clause)" }
            lines.append(line)
        }
        return lines
    }
}

// MARK: - Record

/// Byte accounting as a record row: Pending, Balanced with a check mark, or
/// Mismatch in red with the identity that failed under it.
struct ByteAccountingRow: View {
    let status: MetricEvidenceStatus

    static func word(_ status: MetricEvidenceStatus) -> String {
        switch status {
        case .notReported: return "Pending"
        case .valid: return "Balanced"
        case .failed: return "Mismatch"
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: MRSpace.s1) {
            LabeledContent("Byte accounting") {
                HStack(spacing: MRSpace.s1) {
                    if status == .valid {
                        Image(systemName: "checkmark.circle.fill")
                            .foregroundStyle(MRColor.success)
                            .accessibilityHidden(true)
                    }
                    if case .failed = status {
                        Image(systemName: "exclamationmark.circle.fill")
                            .foregroundStyle(MRColor.failure)
                            .accessibilityHidden(true)
                    }
                    Text(Self.word(status))
                        .foregroundStyle(isMismatch ? AnyShapeStyle(MRColor.failure) : AnyShapeStyle(.secondary))
                }
            }
            if case .failed(let identity) = status {
                Text(identity)
                    .font(MRTextStyle.monospacedFootnote.font)
                    .foregroundStyle(MRColor.failure)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Byte accounting")
        .accessibilityValue(spokenValue)
    }

    private var isMismatch: Bool {
        if case .failed = status { return true }
        return false
    }

    private var spokenValue: String {
        if case .failed(let identity) = status { return "Mismatch, \(identity)" }
        return Self.word(status)
    }
}

/// The logits digest: head and tail in monospace, and Copy for the whole.
/// Share Run Record is the panel's, in its bar.
struct DigestRow: View {
    let digest: String

    var body: some View {
        LabeledContent {
            HStack(spacing: MRSpace.s1) {
                Text(MRFormat.shortDigest(digest))
                    .font(MRTextStyle.monospacedFootnote.font)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .accessibilityLabel("Logits SHA-256")
                    .accessibilityValue(String(digest.prefix(8)))
                MRSymbolButton("Copy", systemImage: "doc.on.doc") {
                    MRPasteboard.copy(digest)
                }
            }
            #if os(iOS)
                // Copy's target reaches past the row, not its height.
                .padding(.vertical, -MRSpace.s2)
            #endif
        } label: {
            Text("Logits SHA-256")
                .lineLimit(1)
                .accessibilityHidden(true)
        }
    }
}

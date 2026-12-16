import Darwin
import Foundation
import MLXBridge
#if os(macOS)
    import notify
#endif

/// Where a Qwen4 pass's time goes, seen from the GPU's side: the command
/// buffers MLX commits during each pass, when the GPU ran them, how many
/// kernels they carry and how long the host waited for them
/// (``MetalCommandTimeline``), and, where the system lets this process be
/// traced, a Metal System Trace of the same seconds from `xctrace`.
///
/// Armed from `Qwen4StatedRunTests/testARealContainerRun` around everything
/// it runs (the stated run, then the verify or MTP arms), with the stated
/// run's variables and these:
///
/// | variable | meaning |
/// | --- | --- |
/// | `MINIRUN_QWEN4_GPU_TIMELINE` | `1` records the timeline; `0` or unset does not |
/// | `MINIRUN_QWEN4_XCTRACE` | seconds of Metal System Trace (`xcrun xctrace record --attach` this process), started before the run; unset records none. macOS only |
///
/// Everything lands in `<MINIRUN_QWEN4_OUT>/probe/`: `gpu-timeline.json`
/// (``MetalCommandTimeline/Snapshot``), `gpu-passes.json` (one
/// ``PassSummary`` a pass), `qwen4-pass.trace` and `xctrace.log`. Not at
/// the top of the directory, where the workflow takes the first JSON it
/// finds as the stated run's record.
///
/// The timeline changes nothing a pass computes and adds no forcing point:
/// it notes times in methods MLX calls anyway.
final class Qwen4PassProbe {

    /// One pass between its `pass <phase> <rows>` mark and its `end` mark.
    struct PassSummary: Codable, Equatable {
        var phase: String
        var rows: Int
        var begin: Double
        var wallSeconds: Double
        var commandBuffers: Int
        var encoders: Int
        var dispatches: Int
        /// The union of the pass's command buffers' GPU intervals, clipped
        /// to the pass.
        var gpuBusySeconds: Double
        /// Host waits on the GPU inside the pass.
        var waits: Int
        var waitSeconds: Double
        /// Of the waits, the time the GPU had none of this process's work:
        /// the host waiting on a signal the GPU had already passed, or on
        /// work not yet started.
        var waitWhileGPUIdleSeconds: Double
        /// From each command buffer's first encoder to its commit, summed:
        /// the host encoding kernels.
        var encodingSeconds: Double
        /// Layers between the pass's marks, each `layer <i>` mark to the
        /// next, as (wall, GPU busy, waits) seconds.
        var layers: [LayerSummary]

        var gpuBusyShare: Double { wallSeconds > 0 ? gpuBusySeconds / wallSeconds : 0 }
    }

    struct LayerSummary: Codable, Equatable {
        var index: Int
        var wallSeconds: Double
        var gpuBusySeconds: Double
        var waitSeconds: Double
        /// From the layer's start to the router's mark: the attention half
        /// and the router's read-back.
        var toRouterSeconds: Double?
        /// From the router's mark to the experts' mark: the routed experts'
        /// reads, waits and copies.
        var routerToExpertsSeconds: Double?
    }

    let output: URL
    let recordsTimeline: Bool
    let traceSeconds: Int?
    private var xctrace: Process?
    private var traceStatus = "not asked"

    init(output: URL, recordsTimeline: Bool, traceSeconds: Int?) {
        self.output = output
        self.recordsTimeline = recordsTimeline
        self.traceSeconds = traceSeconds
    }

    /// Nil unless the environment asks for the timeline or a trace.
    static func load(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> Qwen4PassProbe? {
        let timeline: Bool
        switch environment["MINIRUN_QWEN4_GPU_TIMELINE"] ?? "0" {
        case "0": timeline = false
        case "1": timeline = true
        case let other:
            throw ProbeError("MINIRUN_QWEN4_GPU_TIMELINE '\(other)': 0 or 1")
        }
        var seconds: Int?
        if let text = environment["MINIRUN_QWEN4_XCTRACE"], !text.isEmpty {
            guard let value = Int(text), (1...600).contains(value) else {
                throw ProbeError("MINIRUN_QWEN4_XCTRACE '\(text)': seconds from 1 to 600")
            }
            seconds = value
        }
        guard timeline || seconds != nil else { return nil }
        guard let out = environment["MINIRUN_QWEN4_OUT"], !out.isEmpty else {
            throw ProbeError("the probe writes into MINIRUN_QWEN4_OUT, which is unset")
        }
        return Qwen4PassProbe(
            output: URL(fileURLWithPath: out).appendingPathComponent("probe"),
            recordsTimeline: timeline, traceSeconds: seconds)
    }

    struct ProbeError: Error, CustomStringConvertible {
        let description: String
        init(_ description: String) { self.description = description }
    }

    /// Starts the timeline, then the trace, and returns once the trace
    /// records or has failed to.
    func begin() throws {
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        if recordsTimeline {
            try MetalCommandTimeline.shared.start()
        }
        if let traceSeconds {
            startTrace(seconds: traceSeconds)
        }
    }

    /// Stops the timeline and writes it, waits for the trace to finish, and
    /// returns lines that say what was recorded. Never throws: a probe that
    /// fails says so in its lines and leaves the run's own result alone.
    func finish() -> [String] {
        var lines = [String]()
        if recordsTimeline {
            let snapshot = MetalCommandTimeline.shared.snapshot()
            MetalCommandTimeline.shared.stop()
            let passes = Self.passes(snapshot)
            do {
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.sortedKeys]
                try encoder.encode(snapshot).write(to: output.appendingPathComponent("gpu-timeline.json"))
                try encoder.encode(passes).write(to: output.appendingPathComponent("gpu-passes.json"))
            } catch {
                lines.append("qwen4-probe: the timeline was not written: \(error)")
            }
            lines.append(
                "qwen4-probe: timeline of \(snapshot.commandBuffers.count) command buffers, "
                    + "\(snapshot.waits.count) waits, \(passes.count) passes on \(snapshot.device)")
            lines += Self.digest(passes)
        }
        if let xctrace {
            let deadline = Date().addingTimeInterval(Double(traceSeconds ?? 0) + 300)
            while xctrace.isRunning, Date() < deadline { usleep(200_000) }
            if xctrace.isRunning {
                xctrace.interrupt()
                xctrace.waitUntilExit()
                traceStatus = "interrupted after its limit and 300 s"
            } else {
                traceStatus = "ended with status \(xctrace.terminationStatus)"
            }
        }
        if traceSeconds != nil {
            lines.append("qwen4-probe: xctrace \(traceStatus); its output is in probe/xctrace.log")
        }
        return lines
    }

    // MARK: - The trace

    private func startTrace(seconds: Int) {
        #if os(macOS)
            let log = output.appendingPathComponent("xctrace.log")
            FileManager.default.createFile(atPath: log.path, contents: nil)
            guard let handle = try? FileHandle(forWritingTo: log) else {
                traceStatus = "not started: no log file"
                return
            }
            let notification = "dev.minirun.qwen4-probe.\(getpid())"
            var token: Int32 = 0
            guard notify_register_check(notification, &token) == NOTIFY_STATUS_OK else {
                traceStatus = "not started: no notification"
                return
            }
            defer { notify_cancel(token) }
            var changed: Int32 = 0
            notify_check(token, &changed)  // the first check after registering is always set
            let process = Process()
            process.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
            process.arguments = [
                "xctrace", "record", "--template", "Metal System Trace",
                "--attach", "\(getpid())", "--time-limit", "\(seconds)s",
                "--output", output.appendingPathComponent("qwen4-pass.trace").path,
                "--no-prompt", "--notify-tracing-started", notification,
            ]
            process.standardOutput = handle
            process.standardError = handle
            do {
                try process.run()
            } catch {
                traceStatus = "not started: \(error)"
                return
            }
            xctrace = process
            let started = Date()
            while Date().timeIntervalSince(started) < 120 {
                changed = 0
                notify_check(token, &changed)
                if changed != 0 {
                    traceStatus = "recording after \(Int(Date().timeIntervalSince(started))) s"
                    return
                }
                if !process.isRunning {
                    traceStatus = "exited before recording, status \(process.terminationStatus)"
                    return
                }
                usleep(50_000)
            }
            traceStatus = "no start notice within 120 s"
        #else
            traceStatus = "not started: xctrace runs on macOS only"
        #endif
    }

    // MARK: - Passes

    /// Each pass between a `pass <phase> <rows>` mark and the `end` mark
    /// after it, with the command buffers committed and the waits begun
    /// inside it.
    static func passes(_ snapshot: MetalCommandTimeline.Snapshot) -> [PassSummary] {
        var result = [PassSummary]()
        var open: (phase: String, rows: Int, begin: Double, marks: [MetalCommandTimeline.Mark])?
        for mark in snapshot.marks {
            let words = mark.label.split(separator: " ")
            if words.first == "pass", words.count == 3, let rows = Int(words[2]) {
                open = (String(words[1]), rows, mark.time, [])
            } else if mark.label == "end", let current = open {
                result.append(
                    summary(
                        phase: current.phase, rows: current.rows, begin: current.begin,
                        end: mark.time, marks: current.marks, snapshot: snapshot))
                open = nil
            } else if open != nil {
                open!.marks.append(mark)
            }
        }
        return result
    }

    static func summary(
        phase: String, rows: Int, begin: Double, end: Double,
        marks: [MetalCommandTimeline.Mark], snapshot: MetalCommandTimeline.Snapshot
    ) -> PassSummary {
        let buffers = snapshot.commandBuffers.filter { $0.commit >= begin && $0.commit <= end }
        let intervals = buffers.filter { $0.gpuEnd > 0 }.map { ($0.gpuStart, $0.gpuEnd) }
        let waits = snapshot.waits.filter { $0.begin >= begin && $0.begin <= end }
        let waitSeconds = waits.reduce(0) { $0 + ($1.end - $1.begin) }
        let waitBusy = waits.reduce(0) {
            $0 + busy(intervals, from: $1.begin, to: $1.end)
        }
        var layers = [LayerSummary]()
        var layerStart = begin
        var router: Double?
        var experts: Double?
        for mark in marks {
            if mark.label == "router" {
                router = mark.time
            } else if mark.label == "experts" {
                experts = mark.time
            } else if mark.label.hasPrefix("layer "), let index = Int(mark.label.dropFirst(6)) {
                let layerWaits = waits.filter { $0.begin >= layerStart && $0.begin < mark.time }
                layers.append(
                    LayerSummary(
                        index: index, wallSeconds: mark.time - layerStart,
                        gpuBusySeconds: busy(intervals, from: layerStart, to: mark.time),
                        waitSeconds: layerWaits.reduce(0) { $0 + ($1.end - $1.begin) },
                        toRouterSeconds: router.map { $0 - layerStart },
                        routerToExpertsSeconds: router.flatMap { r in experts.map { $0 - r } }))
                layerStart = mark.time
                router = nil
                experts = nil
            }
        }
        return PassSummary(
            phase: phase, rows: rows, begin: begin, wallSeconds: end - begin,
            commandBuffers: buffers.count, encoders: buffers.reduce(0) { $0 + $1.encoders },
            dispatches: buffers.reduce(0) { $0 + $1.dispatches },
            gpuBusySeconds: busy(intervals, from: begin, to: end), waits: waits.count,
            waitSeconds: waitSeconds, waitWhileGPUIdleSeconds: waitSeconds - waitBusy,
            encodingSeconds: buffers.reduce(0) { total, buffer in
                total + (buffer.encoderBegin.map { buffer.commit - $0 } ?? 0)
            },
            layers: layers)
    }

    /// The length of the union of `intervals` inside `from ..< to`.
    static func busy(_ intervals: [(Double, Double)], from: Double, to: Double) -> Double {
        let clipped = intervals.compactMap { interval -> (Double, Double)? in
            let start = Swift.max(interval.0, from)
            let end = Swift.min(interval.1, to)
            return end > start ? (start, end) : nil
        }.sorted { $0.0 < $1.0 }
        var total = 0.0
        var current: (Double, Double)?
        for interval in clipped {
            if let open = current, interval.0 <= open.1 {
                current = (open.0, Swift.max(open.1, interval.1))
            } else {
                if let open = current { total += open.1 - open.0 }
                current = interval
            }
        }
        if let open = current { total += open.1 - open.0 }
        return total
    }

    /// One line a pass shape (phase and rows): the medians over its passes.
    static func digest(_ passes: [PassSummary]) -> [String] {
        func median(_ values: [Double]) -> Double {
            let sorted = values.sorted()
            guard !sorted.isEmpty else { return 0 }
            let middle = sorted.count / 2
            return sorted.count % 2 == 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2
        }
        var shapes = [String: [PassSummary]]()
        for pass in passes { shapes["\(pass.phase) \(pass.rows)", default: []].append(pass) }
        return shapes.keys.sorted().map { key in
            let group = shapes[key]!
            func ms(_ path: (PassSummary) -> Double) -> String {
                String(format: "%.1f", median(group.map(path)) * 1000)
            }
            return "qwen4-probe: \(key) x\(group.count), medians: wall \(ms { $0.wallSeconds }) ms, "
                + "GPU busy \(ms { $0.gpuBusySeconds }) ms "
                + "(\(String(format: "%.0f", median(group.map(\.gpuBusyShare)) * 100)) %), "
                + "\(Int(median(group.map { Double($0.commandBuffers) }))) command buffers, "
                + "\(Int(median(group.map { Double($0.dispatches) }))) dispatches, "
                + "\(Int(median(group.map { Double($0.waits) }))) waits for \(ms { $0.waitSeconds }) ms "
                + "(\(ms { $0.waitWhileGPUIdleSeconds }) ms of it with the GPU idle), "
                + "encoding \(ms { $0.encodingSeconds }) ms"
        }
    }
}

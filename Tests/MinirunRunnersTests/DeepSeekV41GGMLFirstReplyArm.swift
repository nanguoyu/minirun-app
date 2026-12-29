#if os(macOS)
import Darwin
import Foundation
import Metal
import StorageCore

@testable import MinirunRunners
@testable import ModelAdapters

/// Whether the first reply after a load of V4.1 GSQ-RCO decodes at the speed of the third
/// (`v41-ggml-first-reply-at-32gb`), with the expert slabs wired and without. One process loads the
/// model several times, because the slow state does not come at every load.
enum DeepSeekV41GGMLFirstReply {
    struct Load: Equatable {
        var name: String
        var budget: UInt64
        var locksSlabs: Bool
    }

    /// Replies of a load, each to the same prompt from an empty sequence.
    static let repliesPerLoad = 3

    /// At `budget` in turns, wired first: the first load of a process was slow in all three runs
    /// before the slabs were wired. Then two pairs at `smallerBudget`, if it is smaller.
    static func loads(budget: UInt64, smallerBudget: UInt64) -> [Load] {
        func load(_ locks: Bool, _ pair: Int, _ budget: UInt64) -> Load {
            Load(
                name: "\(locks ? "wired" : "unwired")-\(budget / 100_000_000)-\(pair)", budget: budget,
                locksSlabs: locks)
        }
        let turns = (1...3).flatMap { [load(true, $0, budget), load(false, $0, budget)] }
        guard smallerBudget < budget else { return turns }
        return turns + [
            load(false, 1, smallerBudget), load(true, 1, smallerBudget),
            load(true, 2, smallerBudget), load(false, 2, smallerBudget),
        ]
    }

    // MARK: - Readings

    struct Pages: Equatable {
        /// In memory, in the compressor or in swap, and neither.
        var inCore = 0
        var pagedOut = 0
        var absent = 0

        static func of(_ buffers: [MTLBuffer]) -> Pages {
            let page = Int(vm_page_size)
            var out = Pages()
            for buffer in buffers {
                let count = (buffer.length + page - 1) / page
                var states = [CChar](repeating: 0, count: count)
                guard mincore(buffer.contents(), buffer.length, &states) == 0 else { continue }
                for state in states {
                    if Int32(state) & MINCORE_INCORE != 0 {
                        out.inCore += 1
                    } else if Int32(state) & MINCORE_PAGED_OUT != 0 {
                        out.pagedOut += 1
                    } else {
                        out.absent += 1
                    }
                }
            }
            return out
        }

        var text: String { "in=\(gb(inCore)) out=\(gb(pagedOut)) absent=\(gb(absent))" }
        private func gb(_ pages: Int) -> String {
            String(format: "%.2f", Double(pages) * Double(vm_page_size) / 1e9)
        }
    }

    /// Counters of the process and the host at one moment. The system may answer a process that
    /// asks for the host's more than about ten times a second with an older reading.
    struct Memory {
        var footprint: UInt64 = 0
        var compressed: UInt64 = 0
        var processWired: UInt64 = 0
        var faults = 0
        var pageins = 0
        var systemSeconds = 0.0
        var host = vm_statistics64_data_t()

        static func now() -> Memory {
            var out = Memory()
            if let process = ProcessFootprint.current() {
                out.footprint = process.footprintBytes
                out.compressed = process.compressedBytes ?? 0
            }
            var usage = rusage_info_v4()
            let status = withUnsafeMutablePointer(to: &usage) {
                $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
                    proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0)
                }
            }
            if status == 0 {
                var base = mach_timebase_info_data_t()
                mach_timebase_info(&base)
                out.processWired = usage.ri_wired_size
                out.systemSeconds =
                    Double(usage.ri_system_time) * Double(base.numer) / Double(base.denom) / 1e9
            }
            var events = task_events_info_data_t()
            var count = mach_msg_type_number_t(
                MemoryLayout<task_events_info_data_t>.size / MemoryLayout<natural_t>.size)
            let asked = withUnsafeMutablePointer(to: &events) {
                $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                    task_info(mach_task_self_, task_flavor_t(TASK_EVENTS_INFO), $0, &count)
                }
            }
            if asked == KERN_SUCCESS {
                out.faults = Int(events.faults)
                out.pageins = Int(events.pageins)
            }
            out.host = hostStatistics()
            return out
        }

        static func hostStatistics() -> vm_statistics64_data_t {
            var info = vm_statistics64_data_t()
            var count = mach_msg_type_number_t(
                MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
            _ = withUnsafeMutablePointer(to: &info) {
                $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                    host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
                }
            }
            return info
        }
    }

    /// One step, or a whole prefill. Times in milliseconds.
    struct Row {
        var load: String
        var reply: Int
        /// -1 for the prefill.
        var step: Int
        var wall = 0.0
        /// Until the GPU had finished everything committed.
        var gpuBusy = 0.0
        /// From a commit, or from the end of the buffers before it if that is later, to the start
        /// on the GPU: summed, of the first buffer, which names no expert slab, and the longest.
        var startWait = 0.0
        var firstStartWait = 0.0
        var longestStartWait = 0.0
        /// `kernelStartTime` to `kernelEndTime`, summed: the driver's work on the CPU.
        var driver = 0.0
        var commandBuffers = 0
        var expertsRead = 0
        var before: Memory
        var after: Memory
        /// The host's wired memory at the commits of a step longer than half a second.
        var hostWired: (least: UInt64, most: UInt64)

        var gpuIdle: Double { wall - gpuBusy }

        static let header =
            "load/reply step | wall idle start_wait first longest driver ms, buffers, experts read"
            + " | process: footprint compressed wired GB, faults pageins, system ms"
            + " | host: free wired(least-most) compressor files GB"
            + " | host in the step, MB: zero-filled compressed decompressed paged-in paged-out swapped-in swapped-out"

        var line: String {
            func f(_ value: Double, _ digits: Int = 1) -> String { String(format: "%.\(digits)f", value) }
            func gb(_ bytes: UInt64) -> String { f(Double(bytes) / 1e9, 2) }
            func pages(_ count: natural_t) -> String { gb(UInt64(count) * UInt64(vm_kernel_page_size)) }
            func moved(_ path: KeyPath<vm_statistics64_data_t, UInt64>) -> String {
                let count = after.host[keyPath: path] &- before.host[keyPath: path]
                return f(Double(count) * Double(vm_kernel_page_size) / 1e6, 0)
            }
            return [
                "[FIRST] \(load)/\(reply) \(step < 0 ? "prefill" : String(step)) |",
                [wall, gpuIdle, startWait, firstStartWait, longestStartWait, driver].map { f($0) }
                    .joined(separator: " "),
                "\(commandBuffers) \(expertsRead) |",
                gb(after.footprint), gb(after.compressed), gb(after.processWired),
                "\(after.faults - before.faults) \(after.pageins - before.pageins)",
                f(1e3 * (after.systemSeconds - before.systemSeconds)), "|",
                pages(after.host.free_count),
                "\(pages(after.host.wire_count))(\(gb(hostWired.least))-\(gb(hostWired.most)))",
                pages(after.host.compressor_page_count), pages(after.host.external_page_count), "|",
                moved(\.zero_fill_count), moved(\.compressions), moved(\.decompressions),
                moved(\.pageins), moved(\.pageouts), moved(\.swapins), moved(\.swapouts),
            ].joined(separator: " ")
        }
    }

    /// The command buffers of the step under way.
    private final class Recorder: @unchecked Sendable {
        private struct Times {
            var commit: Double
            var start: Double
            var end: Double
            var driver: Double
        }
        private let lock = NSLock()
        private var done = [Times]()
        private var began = 0.0
        private var sampled = 0.0
        private var wired = [UInt64]()
        /// Buffers whose completion handler has not run yet.
        private let pending = DispatchGroup()

        /// The clock of `MTLCommandBuffer.gpuStartTime`.
        static func now() -> Double { Double(MonotonicClock.now()) / 1e9 }

        func begin() {
            pending.wait()
            lock.withLock {
                done.removeAll(keepingCapacity: true)
                wired.removeAll(keepingCapacity: true)
                began = Self.now()
                sampled = began
            }
        }

        func willCommit(_ cmd: MTLCommandBuffer) {
            let sampling: Bool = lock.withLock {
                let now = Self.now()
                guard now - began > 0.5, now - sampled > 0.25 else { return false }
                sampled = now
                return true
            }
            if sampling {
                let pages = Memory.hostStatistics().wire_count
                lock.withLock { wired.append(UInt64(pages) * UInt64(vm_kernel_page_size)) }
            }
            pending.enter()
            let commit = Self.now()
            cmd.addCompletedHandler { cmd in
                let times = Times(
                    commit: commit, start: cmd.gpuStartTime, end: cmd.gpuEndTime,
                    driver: cmd.kernelEndTime - cmd.kernelStartTime)
                self.lock.withLock { self.done.append(times) }
                self.pending.leave()
            }
        }

        func end(_ row: inout Row) {
            row.wall = 1e3 * (Self.now() - began)
            pending.wait()
            row.after = Memory.now()
            lock.withLock {
                var finished = began
                for (index, times) in done.sorted(by: { $0.commit < $1.commit }).enumerated() {
                    let wait = 1e3 * max(0, times.start - max(times.commit, finished))
                    row.startWait += wait
                    if index == 0 { row.firstStartWait = wait }
                    row.longestStartWait = max(row.longestStartWait, wait)
                    row.gpuBusy += 1e3 * max(0, times.end - max(times.start, finished))
                    row.driver += 1e3 * times.driver
                    finished = max(finished, times.end)
                }
                row.commandBuffers = done.count
                let last = UInt64(row.after.host.wire_count) * UInt64(vm_kernel_page_size)
                row.hostWired = ((wired + [last]).min() ?? 0, (wired + [last]).max() ?? 0)
            }
        }
    }

    // MARK: - Run

    struct Reply {
        var load: Load
        var index: Int
        var tokens: [Int]
        /// Steps a second of the whole decode, and what its steps took and read.
        var speed: Double
        var medianWall: Double
        var slowestWall: Double
        var startWait: Double
        var expertsRead: Double
        /// Ended early because it took too long; `speed` is that of its steps.
        var isCut: Bool
    }

    final class Outcome {
        var rows = [Row]()
        var replies = [Reply]()
        var locks = [(load: Load, outcome: MemoryLockOutcome?)]()
        /// Non-zero slab lock bytes observed while idle (after load or after a reply).
        var idleLockedBytes = [Int]()
        /// Loads that did not fit or passed the budget, with the reason.
        var stopped = [String]()
    }

    private struct PassedBudget: Error, CustomStringConvertible {
        var description: String
    }
    private struct TookTooLong: Error {}

    private static func say(_ line: String) {
        print(line)
        fflush(stdout)
    }

    private static func gb(_ bytes: UInt64) -> String { String(format: "%.2f", Double(bytes) / 1e9) }

    /// Prints the table between optional summary markers (`MINIRUN_SUMMARY_MARKER_PREFIX`).
    /// `makeSession` loads the model; `headroom` is what must be free besides a load's budget.
    /// A reply that decodes for longer than `longestReply` seconds is cut.
    static func run(
        loads: [Load], prompt: [Int], steps: Int, headroom: UInt64, longestReply: Double = 120,
        makeSession: (Load) throws -> DeepSeekV41GGMLSession
    ) throws -> Outcome {
        let out = Outcome()
        let markerPrefix = ProcessInfo.processInfo.environment["MINIRUN_SUMMARY_MARKER_PREFIX"]
        if let markerPrefix, !markerPrefix.isEmpty {
            say("\(markerPrefix)-summary-begin")
        }
        defer {
            if let markerPrefix, !markerPrefix.isEmpty {
                say("\(markerPrefix)-summary-end")
            }
        }
        say("[FIRST-HOST] physical=\(gb(ProcessInfo.processInfo.physicalMemory)) "
            + "user_wire_limit=\(gb(systemValue("vm.user_wire_limit"))) "
            + "global_user_wire_limit=\(gb(systemValue("vm.global_user_wire_limit")))")
        say("[FIRST-HEADER] \(Row.header)")
        let entry = ProcessFootprint.current()?.footprintBytes ?? 0
        for load in loads {
            // A load that has just ended gives its memory back over a moment (macOS can take ~31 s
            // to reclaim unwired 32 GB Metal slabs before the next load starts).
            let deadline = Date().addingTimeInterval(60)
            var available = ProcessFootprint.hostAvailableMemory() ?? 0
            while available < load.budget + headroom, Date() < deadline {
                Thread.sleep(forTimeInterval: 1)
                available = ProcessFootprint.hostAvailableMemory() ?? 0
            }
            guard available >= load.budget + headroom else {
                out.stopped.append("\(load.name): \(available) bytes available")
                say("[FIRST-STOPPED] \(out.stopped.last!)")
                continue
            }
            do {
                try autoreleasepool {
                    try run(
                        load, entry: entry, available: available, prompt: prompt, steps: steps,
                        longestReply: longestReply, makeSession: makeSession, into: out)
                }
            } catch {
                let cause = (error as? DeepSeekV41GGMLSession.Stopped)?.underlying ?? error
                guard cause is PassedBudget else { throw cause }
                out.stopped.append("\(load.name): \(cause)")
                say("[FIRST-STOPPED] \(out.stopped.last!)")
            }
        }
        summarize(out)
        return out
    }

    private static func run(
        _ load: Load, entry: UInt64, available: UInt64, prompt: [Int], steps: Int,
        longestReply: Double, makeSession: (Load) throws -> DeepSeekV41GGMLSession, into out: Outcome
    ) throws {
        let began = MonotonicClock.now()
        let session = try makeSession(load)
        let loadSeconds = MonotonicClock.seconds(since: began)
        let pass = session.pass
        let pool = pass.expertPool
        defer {
            pass.willCommitForTesting = nil
            session.shutdown()
        }
        func check(_ memory: Memory) throws {
            let added = memory.footprint - min(entry, memory.footprint)
            guard added <= load.budget else {
                throw PassedBudget(description: "the process holds \(added) bytes, over its budget")
            }
        }
        let loaded = Memory.now()
        out.idleLockedBytes.append(pool.lockOutcome?.lockedBytes ?? 0)
        say("[FIRST-LOAD] \(load.name) budget=\(gb(load.budget)) slots=\(session.plan.expertSlabWidth) "
            + "rung=\(session.plan.rung.rawValue) load_s=\(String(format: "%.2f", loadSeconds)) "
            + "available=\(gb(available)) planned_dirty=\(gb(session.plan.requiredBytes)) "
            + "working_set=\(gb(session.plan.totalWorkingSetBytes)) footprint=\(gb(loaded.footprint)) "
            + "wire_policy=\(session.plan.locksExpertSlabs ? "reply-scoped" : "off") "
            + "idle_locked=\(gb(UInt64(pool.lockOutcome?.lockedBytes ?? 0)))")
        try check(loaded)

        /// A layer's slab is made by its first read, so nothing asks for them before the first
        /// prefill of a load that does not wire them.
        func mark(_ moment: String) throws {
            say("[FIRST-PAGES] \(moment) slabs \(Pages.of(try pool.slabBuffersForTesting()).text) "
                + "weights \(Pages.of(pass.residencyForTesting.weights).text)")
        }
        let recorder = Recorder()
        pass.willCommitForTesting = { recorder.willCommit($0) }
        for reply in 0..<repliesPerLoad {
            session.reset()
            var failure: Error?
            var reads = 0
            var rows = [Row]()
            func begin(_ step: Int) -> Row {
                let memory = Memory.now()
                reads = pool.telemetry.bundleReads
                recorder.begin()
                return Row(
                    load: load.name, reply: reply, step: step, before: memory, after: memory,
                    hostWired: (0, 0))
            }
            var row = begin(-1)
            var tokens = [Int]()
            var isCut = false
            do {
                tokens = try session.generate(
                    inputTokenIDs: prompt, maxNewTokens: steps + 1, sampling: .greedy,
                    stopTokenIDs: [],
                    checkpoint: { if let failure { throw failure } },
                    onToken: { index, _, _ in
                        recorder.end(&row)
                        row.expertsRead = pool.telemetry.bundleReads - reads
                        rows.append(row)
                        if index <= 8 || row.wall > 500 { say(row.line) }
                        do {
                            try check(row.after)
                            if index == 0 || index == steps { try mark("\(load.name)/\(reply) step \(index)") }
                        } catch {
                            failure = error
                        }
                        guard index < steps else { return }
                        if rows.dropFirst().reduce(0, { $0 + $1.wall }) > 1e3 * longestReply {
                            failure = failure ?? TookTooLong()
                        }
                        row = begin(index)
                    }
                ).generatedTokenIDs
            } catch let stop as DeepSeekV41GGMLSession.Stopped where stop.underlying is TookTooLong {
                tokens = stop.generatedTokenIDs
                failure = nil
                isCut = true
            }
            if let failure { throw failure }
            out.rows += rows
            let decode = rows.filter { $0.step >= 0 }
            let count = Double(max(1, decode.count))
            let walls = decode.map(\.wall).sorted()
            let answer = Reply(
                load: load, index: reply, tokens: tokens,
                speed: 1e3 * Double(decode.count) / max(walls.reduce(0, +), 1e-9),
                medianWall: walls.isEmpty ? 0 : walls[walls.count / 2], slowestWall: walls.last ?? 0,
                startWait: decode.reduce(0) { $0 + $1.startWait } / count,
                expertsRead: Double(decode.reduce(0) { $0 + $1.expertsRead }) / count, isCut: isCut)
            out.replies.append(answer)
            let idleAfter = pool.lockOutcome?.lockedBytes ?? 0
            out.idleLockedBytes.append(idleAfter)
            out.locks.append((load, pass.expertSlabLock))
            let replyLock = pass.expertSlabLock
            say("[FIRST-REPLY] \(load.name)/\(reply) steps=\(decode.count)\(isCut ? " (cut)" : "") "
                + String(
                    format: "tok_s=%.2f median_ms=%.1f slowest_ms=%.1f start_wait_ms=%.1f experts=%.1f prefill_ms=%.0f lock_ms=%.1f ",
                    answer.speed, answer.medianWall, answer.slowestWall, answer.startWait,
                    answer.expertsRead, rows[0].wall, 1e3 * pass.lastReplySlabLockSeconds)
                + "wire_granted=\(gb(UInt64(replyLock?.lockedBytes ?? 0)))/\(gb(session.plan.expertSlabBytes)) "
                + "idle_locked=\(gb(UInt64(idleAfter))) refusal=\(replyLock?.error ?? "none")")
        }
    }

    private static func systemValue(_ name: String) -> UInt64 {
        var value: UInt64 = 0
        var size = MemoryLayout<UInt64>.size
        return sysctlbyname(name, &value, &size, nil, 0) == 0 ? value : 0
    }

    /// The first reply against the third of each load.
    private static func summarize(_ out: Outcome) {
        var seen = Set<String>()
        for load in out.locks.map(\.load) where seen.insert(load.name).inserted {
            let replies = out.replies.filter { $0.load == load }
            guard replies.count == repliesPerLoad, let first = replies.first, let third = replies.last
            else { continue }
            say("[FIRST-RATIO] \(load.name) "
                + String(
                    format: "first=%.2f third=%.2f tok/s, first/third=%.3f %@", first.speed, third.speed,
                    first.speed / third.speed, first.speed >= 0.9 * third.speed ? "within 10%" : "NOT within 10%"))
        }
    }
}
#endif

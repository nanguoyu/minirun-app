#if os(macOS)
    import Darwin
    import Foundation
    import IOKit
    import MLXBridge

    /// The GPU's and the CPU clusters' performance-state residency, and the
    /// energy counters, between the caller's marks: one IOReport sample at
    /// each ``mark(_:)``, so each interval is what ran from one mark to the
    /// next. IOReport is the interface sudoless tools read
    /// (`libIOReport.dylib`, the groups "GPU Stats", "CPU Stats" and
    /// "Energy Model"); the frequency of each state is the `pmgr` entry's
    /// voltage-state table in the I/O Registry.
    ///
    /// Armed from `Qwen4StatedRunTests/testARealContainerRun` by
    /// `MINIRUN_QWEN4_PERF_STATES=1`, around a read and FMA probe on the
    /// run's model. Writes `<MINIRUN_QWEN4_OUT>/perf/perf-states.json` (not
    /// at the top, where the workflow takes the first JSON as the record) and
    /// prints a line an interval. A diagnostic of the test target only:
    /// nothing in the product links it. From branch `qwen4-gpu-keepalive`,
    /// where the timeline's pass marks drive it.
    ///
    /// The sampling runs on a thread of its own, woken by the mark; the
    /// marking thread only notes the label.
    final class Qwen4PerfStateSampler {
        /// One pass: from its mark to the next one (or the end).
        struct Interval: Codable {
            var pass: String
            var begin: Double
            var end: Double
            /// `group/subgroup/channel` to each state's residency over the
            /// interval, in IOReport's units.
            var states: [String: [String: Int64]]
            /// Energy channels' increments over the interval, with their unit.
            var energy: [String: Int64]
            /// Derived: the share of the interval the GPU spent in an active
            /// state, and the residency-weighted frequency of those states.
            var gpuActiveShare: Double?
            var gpuActiveMHz: Double?
            /// Each CPU cluster's residency-weighted active frequency.
            var clusterActiveMHz: [String: Double]
        }

        struct Output: Codable {
            var clock = "mach_absolute_time seconds"
            var error: String?
            var energyUnits: [String: String]
            /// The `pmgr` voltage-state tables read, in MHz, by key.
            var frequencyTables: [String: [Double]]
            var intervals: [Interval]
        }

        let output: URL
        private let library: Library?
        private var failure: String?
        private let lock = NSLock()
        private let wake = DispatchSemaphore(value: 0)
        private var marks = [(label: String, time: Double)]()
        private var stopping = false
        private var waiting = 0
        private let sampled = DispatchSemaphore(value: 0)
        private var thread: Thread?
        private let done = DispatchSemaphore(value: 0)
        private var intervals = [Interval]()
        private var energyUnits = [String: String]()
        private var tables = [String: [Double]]()
        /// The intervals closed so far; complete after ``finish()``.
        var closed: [Interval] { intervals }
        private var subscription: OpaquePointer?
        private var subscribed: CFMutableDictionary?
        private var previous: (sample: CFDictionary, time: Double, pass: String)?

        init(output: URL) {
            self.output = output
            do {
                library = try Library()
            } catch {
                library = nil
                failure = "\(error)"
            }
        }

        static func load(
            environment: [String: String] = ProcessInfo.processInfo.environment
        ) throws -> Qwen4PerfStateSampler? {
            switch environment["MINIRUN_QWEN4_PERF_STATES"] ?? "0" {
            case "0": return nil
            case "1": break
            case let other:
                throw Qwen4PassProbe.ProbeError("MINIRUN_QWEN4_PERF_STATES '\(other)': 0 or 1")
            }
            guard let out = environment["MINIRUN_QWEN4_OUT"], !out.isEmpty else {
                throw Qwen4PassProbe.ProbeError("the sampler writes into MINIRUN_QWEN4_OUT, which is unset")
            }
            return Qwen4PerfStateSampler(output: URL(fileURLWithPath: out).appendingPathComponent("perf"))
        }

        /// Subscribes, takes the first sample, which opens an interval named
        /// `label`, and starts taking the marks.
        func begin(_ label: String = "start") {
            tables = Self.frequencyTables()
            guard let library else { return }
            var channels: CFMutableDictionary?
            for (group, subgroup) in [
                ("GPU Stats", "GPU Performance States"), ("CPU Stats", "CPU Complex Performance States"),
                ("Energy Model", nil),
            ] {
                guard
                    let copied = library.copyChannelsInGroup(
                        group as CFString, subgroup.map { $0 as CFString }, 0, 0, 0)?.takeRetainedValue()
                else {
                    failure = "IOReportCopyChannelsInGroup(\(group), \(subgroup ?? "nil")) returned nothing"
                    return
                }
                if let channels {
                    library.mergeChannels(channels, copied, nil)
                } else {
                    channels = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, copied)
                }
            }
            guard let channels else { return }
            var out: Unmanaged<CFMutableDictionary>?
            guard let subscription = library.createSubscription(nil, channels, &out, 0, nil),
                let subscribed = out?.takeRetainedValue()
            else {
                failure = "IOReportCreateSubscription returned nothing"
                return
            }
            self.subscription = subscription
            self.subscribed = subscribed
            guard let first = sample() else {
                failure = "IOReportCreateSamples returned nothing"
                return
            }
            previous = (first, MetalCommandTimeline.now(), label)
            let thread = Thread { [weak self] in self?.loop() }
            thread.name = "minirun.perf-states"
            thread.qualityOfService = .userInitiated
            self.thread = thread
            thread.start()
        }

        /// Closes the interval since the last mark (or the start) and opens
        /// one named `label`, sampled on the sampler's thread, and with
        /// `waits` returns once that sample is taken; nothing before
        /// ``begin()`` or after ``finish()``.
        func mark(_ label: String, waits: Bool = false) {
            guard thread != nil else { return }
            lock.lock()
            let open = !stopping
            if open {
                marks.append((label, MetalCommandTimeline.now()))
                if waits { waiting += 1 }
            }
            lock.unlock()
            guard open else { return }
            wake.signal()
            if waits { sampled.wait() }
        }

        private func sample() -> CFDictionary? {
            guard let library, let subscription, let subscribed else { return nil }
            return library.createSamples(subscription, subscribed, nil)?.takeRetainedValue()
        }

        private func loop() {
            while true {
                wake.wait()
                lock.lock()
                let taken = marks
                marks.removeAll()
                let stop = stopping
                let waiters = waiting
                waiting = 0
                lock.unlock()
                // Marks that came together: the sample closes the earlier
                // pass, the later ones had no time of their own.
                if let last = taken.last { close(next: last.label) }
                for _ in 0..<waiters { sampled.signal() }
                if stop {
                    close(next: "end")
                    done.signal()
                    return
                }
            }
        }

        /// One sample, and the interval since the last one under the pass
        /// that ran in it.
        private func close(next: String) {
            guard let library, let previous, let now = sample() else { return }
            let time = MetalCommandTimeline.now()
            defer { self.previous = (now, time, next) }
            guard let delta = library.createSamplesDelta(previous.sample, now, nil)?.takeRetainedValue(),
                let channels = (delta as NSDictionary)["IOReportChannels"] as? [NSDictionary]
            else { return }
            var interval = Interval(
                pass: previous.pass, begin: previous.time, end: time, states: [:], energy: [:],
                clusterActiveMHz: [:])
            for channel in channels {
                let ref = channel as CFDictionary
                let group = Self.text(library.channelGetGroup, ref) ?? ""
                let subgroup = Self.text(library.channelGetSubGroup, ref) ?? ""
                let name = Self.text(library.channelGetChannelName, ref) ?? ""
                if group == "Energy Model" {
                    guard Self.keepsEnergy(name) else { continue }
                    interval.energy[name] = library.simpleGetIntegerValue(ref, 0)
                    if energyUnits[name] == nil {
                        energyUnits[name] = Self.text(library.channelGetUnitLabel, ref)
                    }
                    continue
                }
                let count = library.stateGetCount(ref)
                guard count > 0 else { continue }
                var states = [String: Int64]()
                var ordered = [(String, Int64)]()
                for index in 0..<count {
                    let state = library.stateGetNameForIndex(ref, index).map { $0.takeUnretainedValue() as String }
                        ?? "\(index)"
                    let residency = library.stateGetResidency(ref, index)
                    states[state] = residency
                    ordered.append((state, residency))
                }
                interval.states["\(group)/\(subgroup)/\(name)"] = states
                let (share, mhz) = Self.active(ordered, table: tables[Self.tableKey(group: group, channel: name)])
                if group == "GPU Stats" {
                    interval.gpuActiveShare = share
                    interval.gpuActiveMHz = mhz
                } else if let mhz {
                    interval.clusterActiveMHz[name] = mhz
                }
            }
            intervals.append(interval)
        }

        private static func text(_ function: Library.Text, _ channel: CFDictionary) -> String? {
            guard let value = function(channel) else { return nil }
            return value.takeUnretainedValue() as String
        }

        /// The energy channels kept: the GPU's, the CPU's in all, each
        /// cluster's and the DRAM's; not every core's.
        private static func keepsEnergy(_ name: String) -> Bool {
            name.contains("GPU") || name == "CPU Energy" || name.contains("DRAM") || name.contains("ANE")
                || ((name.hasPrefix("EACC") || name.hasPrefix("PACC"))
                    && (name.hasSuffix("_CPU") || name.hasSuffix("_CPM")))
        }

        private static let inactive: Set<String> = ["IDLE", "OFF", "DOWN"]

        /// The active share and the residency-weighted MHz of the active
        /// states, in IOReport's order against the table's frequencies
        /// (after a leading zero, as the GPU's table has).
        private static func active(_ states: [(String, Int64)], table: [Double]?) -> (Double?, Double?) {
            let total = states.reduce(Int64(0)) { $0 + $1.1 }
            let active = states.filter { !inactive.contains($0.0) }
            let busy = active.reduce(Int64(0)) { $0 + $1.1 }
            let share = total > 0 ? Double(busy) / Double(total) : nil
            guard var table, busy > 0 else { return (share, nil) }
            if table.first == 0 { table.removeFirst() }
            // The GPU reports more states than its table has (P1 to P15
            // against six frequencies): the first states are the table's,
            // the rest are never entered.
            guard table.count <= active.count,
                active.dropFirst(table.count).allSatisfy({ $0.1 == 0 })
            else { return (share, nil) }
            let weighted = zip(active, table).reduce(0.0) { $0 + Double($1.0.1) * $1.1 }
            return (share, weighted / Double(busy))
        }

        private static func tableKey(group: String, channel: String) -> String {
            if group == "GPU Stats" { return "voltage-states9" }
            if channel.hasPrefix("E") { return "voltage-states1-sram" }
            return "voltage-states5-sram"
        }

        /// The `pmgr` entry's voltage-state tables, each entry a frequency
        /// in Hz and a voltage, as 32-bit words; in MHz.
        private static func frequencyTables() -> [String: [Double]] {
            var tables = [String: [Double]]()
            var iterator: io_iterator_t = 0
            guard IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AppleARMIODevice"), &iterator)
                == KERN_SUCCESS
            else { return tables }
            defer { IOObjectRelease(iterator) }
            while case let entry = IOIteratorNext(iterator), entry != 0 {
                defer { IOObjectRelease(entry) }
                var name = [CChar](repeating: 0, count: 128)
                guard IORegistryEntryGetName(entry, &name) == KERN_SUCCESS,
                    String(cString: name) == "pmgr"
                else { continue }
                var properties: Unmanaged<CFMutableDictionary>?
                guard IORegistryEntryCreateCFProperties(entry, &properties, kCFAllocatorDefault, 0) == KERN_SUCCESS,
                    let dictionary = properties?.takeRetainedValue() as NSDictionary?
                else { continue }
                for key in ["voltage-states9", "voltage-states1-sram", "voltage-states5-sram"] {
                    guard let data = dictionary[key] as? Data else { continue }
                    let words = data.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
                    tables[key] = stride(from: 0, to: words.count - 1, by: 2).map { Double(words[$0]) / 1e6 }
                }
            }
            return tables
        }

        /// Takes the last sample, stops, writes the file and returns a line
        /// an interval. Never throws.
        func finish() -> [String] {
            if thread != nil {
                lock.lock()
                stopping = true
                lock.unlock()
                wake.signal()
                done.wait()
            }
            let result = Output(
                error: failure, energyUnits: energyUnits, frequencyTables: tables, intervals: intervals)
            var lines = [String]()
            do {
                try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                try encoder.encode(result).write(to: output.appendingPathComponent("perf-states.json"))
            } catch {
                lines.append("perf states: not written: \(error)")
            }
            if let failure { lines.append("perf states: IOReport unavailable: \(failure)") }
            lines.append(
                "perf states: \(intervals.count) intervals; tables "
                    + tables.map { "\($0.key) \($0.value.count)" }.sorted().joined(separator: ", "))
            for (index, interval) in intervals.enumerated() {
                let gpu = interval.energy["GPU Energy"].map { ("GPU Energy", $0) }
                let clusters = interval.clusterActiveMHz.sorted { $0.key < $1.key }
                    .map { "\($0.key) \(Int($0.value)) MHz" }.joined(separator: " ")
                let energy = gpu.map { "\($0.1) \(energyUnits[$0.0] ?? "")" } ?? "none"
                let ms = String(format: "%.1f", 1e3 * (interval.end - interval.begin))
                let share = String(format: "%.1f", 100 * (interval.gpuActiveShare ?? .nan))
                let mhz = String(format: "%.0f", interval.gpuActiveMHz ?? .nan)
                lines.append(
                    "perf states: \(index) \(interval.pass) \(ms) ms, GPU active \(share)% at \(mhz) MHz, "
                        + "\(clusters), GPU energy \(energy)")
            }
            return lines
        }

        /// `libIOReport.dylib`'s functions, looked up by name.
        private struct Library {
            typealias CopyChannels = @convention(c) (CFString?, CFString?, UInt64, UInt64, UInt64)
                -> Unmanaged<CFDictionary>?
            typealias Merge = @convention(c) (CFMutableDictionary, CFDictionary, CFTypeRef?) -> Void
            typealias Subscribe = @convention(c) (
                UnsafeMutableRawPointer?, CFMutableDictionary, UnsafeMutablePointer<Unmanaged<CFMutableDictionary>?>,
                UInt64, CFTypeRef?
            ) -> OpaquePointer?
            typealias Samples = @convention(c) (OpaquePointer, CFMutableDictionary, CFTypeRef?)
                -> Unmanaged<CFDictionary>?
            typealias Delta = @convention(c) (CFDictionary, CFDictionary, CFTypeRef?) -> Unmanaged<CFDictionary>?
            typealias Text = @convention(c) (CFDictionary) -> Unmanaged<CFString>?
            typealias Count = @convention(c) (CFDictionary) -> Int32
            typealias StateName = @convention(c) (CFDictionary, Int32) -> Unmanaged<CFString>?
            typealias Value = @convention(c) (CFDictionary, Int32) -> Int64

            let copyChannelsInGroup: CopyChannels
            let mergeChannels: Merge
            let createSubscription: Subscribe
            let createSamples: Samples
            let createSamplesDelta: Delta
            let channelGetGroup: Text
            let channelGetSubGroup: Text
            let channelGetChannelName: Text
            let channelGetUnitLabel: Text
            let stateGetCount: Count
            let stateGetNameForIndex: StateName
            let stateGetResidency: Value
            let simpleGetIntegerValue: Value

            struct Missing: Error, CustomStringConvertible {
                let description: String
            }

            init() throws {
                guard let handle = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW) else {
                    throw Missing(description: "dlopen libIOReport.dylib: \(String(cString: dlerror()))")
                }
                func symbol<T>(_ name: String, _: T.Type) throws -> T {
                    guard let pointer = dlsym(handle, name) else {
                        throw Missing(description: "dlsym \(name): \(String(cString: dlerror()))")
                    }
                    return unsafeBitCast(pointer, to: T.self)
                }
                copyChannelsInGroup = try symbol("IOReportCopyChannelsInGroup", CopyChannels.self)
                mergeChannels = try symbol("IOReportMergeChannels", Merge.self)
                createSubscription = try symbol("IOReportCreateSubscription", Subscribe.self)
                createSamples = try symbol("IOReportCreateSamples", Samples.self)
                createSamplesDelta = try symbol("IOReportCreateSamplesDelta", Delta.self)
                channelGetGroup = try symbol("IOReportChannelGetGroup", Text.self)
                channelGetSubGroup = try symbol("IOReportChannelGetSubGroup", Text.self)
                channelGetChannelName = try symbol("IOReportChannelGetChannelName", Text.self)
                channelGetUnitLabel = try symbol("IOReportChannelGetUnitLabel", Text.self)
                stateGetCount = try symbol("IOReportStateGetCount", Count.self)
                stateGetNameForIndex = try symbol("IOReportStateGetNameForIndex", StateName.self)
                stateGetResidency = try symbol("IOReportStateGetResidency", Value.self)
                simpleGetIntegerValue = try symbol("IOReportSimpleGetIntegerValue", Value.self)
            }
        }
    }
#endif

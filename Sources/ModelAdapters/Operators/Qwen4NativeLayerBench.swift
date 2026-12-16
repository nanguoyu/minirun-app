import Darwin
import Foundation
import MLX
import MLXBridge
import StorageCore

/// The harness that times ``Qwen4NativeLayer`` against MLX's same layer in
/// one process, and the error of one against the other: used by the stated
/// run's arm `MINIRUN_QWEN4_NATIVE_LAYER` on a real layer and by
/// `Qwen4NativeLayerTests` on random weights of the released shape.
public enum Qwen4NativeLayerBench {
    public struct Comparison: Codable, Sendable {
        public let maxAbs: Float
        public let rmsError: Float
        /// The standard deviation of the reference's change (output less
        /// input) or of the reference itself without an input.
        public let spread: Float
        public let relative: Float
        public let identical: Bool
    }

    public static func compare(_ a: MLXArray, _ b: MLXArray, base: MLXArray? = nil) -> Comparison {
        let x = a.asType(.float32).reshaped([-1])
        let r = b.asType(.float32).reshaped([-1])
        let diff = x - r
        let change = base.map { r - $0.asType(.float32).reshaped([-1]) } ?? r
        let centred = change - change.mean()
        let maxAbs = abs(diff).max().item(Float.self)
        let rms = sqrt((diff * diff).mean()).item(Float.self)
        let spread = sqrt((centred * centred).mean()).item(Float.self)
        let identical = a.dtype == b.dtype && a.shape == b.shape
            && a.asData(access: .copy).data == b.asData(access: .copy).data
        return Comparison(
            maxAbs: maxAbs, rmsError: rms, spread: spread, relative: spread > 0 ? rms / spread : 0,
            identical: identical)
    }

    public struct Side: Codable, Sendable {
        /// Medians, tenth and ninetieth percentiles over every repetition.
        public let wallMilliseconds: [Double]
        public let gpuMilliseconds: [Double]
        public let repetitions: Int
        /// A step's command buffers, compute encoders, dispatches and host
        /// waits by the timeline, the median over its repetitions.
        public let commandBuffers: Int
        public let encoders: Int
        public let dispatches: Int
        public let hostWaits: Int
    }

    public static func thermal() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    public static func machine() -> String {
        var size = 0
        sysctlbyname("hw.model", nil, &size, nil, 0)
        var bytes = [CChar](repeating: 0, count: Swift.max(1, size))
        sysctlbyname("hw.model", &bytes, &size, nil, 0)
        return String(cString: bytes)
    }


    /// Memory the system can hand out now without swapping: free,
    /// speculative, inactive and purgeable pages (`host_statistics64`).
    /// Swap is not counted.
    public static func availableMemoryBytes() -> UInt64 {
        var info = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
            }
        }
        guard status == KERN_SUCCESS else { return 0 }
        let pages = UInt64(info.free_count) + UInt64(info.speculative_count)
            + UInt64(info.inactive_count) + UInt64(info.purgeable_count)
        return pages * UInt64(vm_kernel_page_size)
    }

    /// Memory available by the runner workflow's measure ("Memory free enough
    /// for the plan"): all of it less the wired, compressed and anonymous
    /// pages, plus the purgeable ones. File-backed pages count as available.
    public static func availableMemoryBytesByTheWorkflow() -> UInt64 {
        var info = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
            }
        }
        guard status == KERN_SUCCESS else { return 0 }
        var total: UInt64 = 0
        var size = MemoryLayout<UInt64>.size
        guard sysctlbyname("hw.memsize", &total, &size, nil, 0) == 0 else { return 0 }
        let used = UInt64(info.wire_count) + UInt64(info.compressor_page_count)
            + UInt64(info.internal_page_count)
        let purgeable = UInt64(info.purgeable_count)
        let usedBytes = (used > purgeable ? used - purgeable : 0) * UInt64(vm_kernel_page_size)
        return total > usedBytes ? total - usedBytes : 0
    }

    /// What `memory_pressure` prints as the system-wide memory free
    /// percentage (`kern.memorystatus_level`).
    public static func memoryFreePercent() -> Int {
        var level: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname("kern.memorystatus_level", &level, &size, nil, 0) == 0 else { return -1 }
        return Int(level)
    }

    /// Swap in use, from `vm.swapusage`.
    public static func swapUsedBytes() -> UInt64 {
        var usage = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        guard sysctlbyname("vm.swapusage", &usage, &size, nil, 0) == 0 else { return 0 }
        return usage.xsu_used
    }

    public static func percentiles(_ values: [Double]) -> [Double] {
        let sorted = values.sorted()
        func at(_ q: Double) -> Double { sorted[Int((Double(sorted.count - 1) * q).rounded())] * 1_000 }
        return [at(0.5), at(0.1), at(0.9)]
    }

    public static func median(_ values: [Int]) -> Int { values.sorted()[values.count / 2] }

    /// The layer's timing: `native` and `mlx` run a step each.
    public static func time(
        repetitions: Int, native: () throws -> Qwen4NativeLayer.Timing, mlx: () throws -> Void
    ) throws -> (native: Side, mlx: Side) {
        for _ in 0..<20 {
            _ = try native()
            try mlx()
        }
        var nativeWall = [Double](), nativeGPU = [Double](), mlxWall = [Double]()
        for _ in 0..<3 {
            for _ in 0..<repetitions {
                let t = try native()
                nativeWall.append(t.wallSeconds)
                nativeGPU.append(t.gpuSeconds)
            }
            for _ in 0..<repetitions {
                let started = MonotonicClock.now()
                try mlx()
                mlxWall.append(MonotonicClock.seconds(since: started))
            }
        }
        // With the timeline: every step between two marks.
        let timeline = MetalCommandTimeline.shared
        try timeline.start()
        var timedNativeGPU = [Double]()
        for _ in 0..<3 {
            for _ in 0..<repetitions {
                MetalCommandTimeline.mark("native")
                timedNativeGPU.append(try native().gpuSeconds)
            }
            for _ in 0..<repetitions {
                MetalCommandTimeline.mark("mlx")
                try mlx()
            }
        }
        MetalCommandTimeline.mark("end")
        timeline.stop()
        let snapshot = timeline.snapshot()
        var steps = [String: [(buffers: Int, encoders: Int, dispatches: Int, waits: Int, busy: Double)]]()
        let marks = snapshot.marks
        for (mark, next) in zip(marks, marks.dropFirst()) {
            let buffers = snapshot.commandBuffers.filter { $0.commit >= mark.time && $0.commit < next.time }
            let intervals = buffers.filter { $0.gpuEnd > 0 }.map { ($0.gpuStart, $0.gpuEnd) }
            let waits = snapshot.waits.filter { $0.begin >= mark.time && $0.begin < next.time }
            steps[mark.label, default: []].append(
                (
                    buffers.count, buffers.reduce(0) { $0 + $1.encoders },
                    buffers.reduce(0) { $0 + $1.dispatches }, waits.count,
                    busy(intervals, from: mark.time, to: next.time)
                ))
        }
        func side(_ label: String, wall: [Double], gpu: [Double]) -> Side {
            let list = steps[label] ?? []
            return Side(
                wallMilliseconds: percentiles(wall), gpuMilliseconds: percentiles(gpu),
                repetitions: wall.count, commandBuffers: median(list.map(\.buffers)),
                encoders: median(list.map(\.encoders)), dispatches: median(list.map(\.dispatches)),
                hostWaits: median(list.map(\.waits)))
        }
        let mlxBusy = (steps["mlx"] ?? []).map(\.busy)
        return (
            side("native", wall: nativeWall, gpu: nativeGPU + timedNativeGPU),
            side("mlx", wall: mlxWall, gpu: mlxBusy)
        )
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
}

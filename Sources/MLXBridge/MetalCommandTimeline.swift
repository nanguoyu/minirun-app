import Darwin
import Foundation
import Metal
import ObjectiveC

/// What MLX asked of the GPU and when, from inside the process: every
/// command buffer it committed with its host and GPU times, the compute
/// encoders and dispatches it encoded into each, every host wait on a shared
/// event or a command buffer, and marks the caller sets (a pass's start, a
/// layer's end).
///
/// ## Why this exists
///
/// A Metal System Trace answers the same questions, but `xctrace` has to
/// attach from outside and record with the system's tracing, which a runner
/// user without a login session may not be allowed to do. This needs neither:
/// it replaces six Objective-C methods of the device's own classes (the
/// command buffer's `commit`, `computeCommandEncoderWithDispatchType:` and
/// `waitUntilCompleted`, the compute encoder's two dispatch methods, the
/// shared event's `waitUntilSignaledValue:timeoutMS:`) with ones that note a
/// time or a count and call the original. A method the class inherits is
/// not replaced in the superclass that implements it: the replacement is
/// added to the class itself, so the superclass's other subclasses keep
/// theirs. MLX is not changed and not forked: it calls these methods
/// through `metal-cpp` as it always does.
///
/// ## What the numbers mean
///
/// Times are host seconds on `mach_absolute_time`'s clock, the clock
/// `MTLCommandBuffer.gpuStartTime` and `gpuEndTime` are given in, so a
/// command buffer's GPU interval and the host's marks and waits sit on one
/// axis. A command buffer's GPU interval is from the GPU starting it to the
/// GPU finishing it; MLX commits them to one queue, so their union over a
/// pass is the time the GPU had this process's work, and its complement is
/// the time it had none. Dispatches are counted by one process-wide counter
/// between one commit and the next, whatever thread encodes or commits. They
/// are the committed buffer's own only while one thread encodes for one
/// queue at a time, which is how MLX runs its one GPU stream here.
///
/// ## This is an instrument, not a decode path
///
/// Nothing records until ``start()``; until then the replaced methods test
/// one flag and call the original. Once installed the replacements stay for
/// the life of the process, as a method replacement cannot be undone safely
/// while another thread may be inside it.
public final class MetalCommandTimeline: @unchecked Sendable {

    /// One committed command buffer.
    public struct CommandBuffer: Codable, Sendable, Equatable {
        /// Commit order, from 0 at ``start()``.
        public var index: Int
        /// The first compute encoder made on it; nil when none was.
        public var encoderBegin: Double?
        public var encoders: Int
        /// Dispatches encoded since the commit before it.
        public var dispatches: Int
        public var commit: Double
        /// The GPU's start and end; 0 until it completed.
        public var gpuStart: Double
        public var gpuEnd: Double
        /// `MTLCommandBufferStatus` at completion; 0 until then.
        public var status: Int
    }

    /// A host thread blocked until the GPU signalled.
    public struct Wait: Codable, Sendable, Equatable {
        /// `event` (`waitUntilSignaledValue:timeoutMS:`, MLX's `eval`) or
        /// `commandBuffer` (`waitUntilCompleted`, MLX's `synchronize`).
        public var kind: String
        public var begin: Double
        public var end: Double
    }

    /// A caller's mark.
    public struct Mark: Codable, Sendable, Equatable {
        public var time: Double
        public var label: String
    }

    /// Everything recorded between ``start()`` and ``snapshot()``.
    public struct Snapshot: Codable, Sendable, Equatable {
        public var clock = "mach_absolute_time seconds"
        public var device: String
        /// The methods replaced, as `Class -selector`.
        public var hooks: [String]
        public var commandBuffers: [CommandBuffer]
        public var waits: [Wait]
        public var marks: [Mark]
    }

    public enum Failure: Error, CustomStringConvertible {
        case noDevice
        case missingMethod(String)

        public var description: String {
            switch self {
            case .noDevice: "no Metal device"
            case .missingMethod(let name): "the device's classes have no \(name)"
            }
        }
    }

    public static let shared = MetalCommandTimeline()

    /// Whether ``shared`` records; read without the lock on every hooked call.
    nonisolated(unsafe) public private(set) static var isRecording = false

    /// A caller's mark, when recording.
    @inline(__always)
    public static func mark(_ label: @autoclosure () -> String) {
        guard isRecording else { return }
        shared.append(mark: label())
    }

    /// Host seconds now, on the timeline's clock.
    public static func now() -> Double {
        Double(mach_absolute_time()) * secondsPerTick
    }

    private static let secondsPerTick: Double = {
        var info = mach_timebase_info_data_t()
        mach_timebase_info(&info)
        return Double(info.numer) / Double(info.denom) / 1e9
    }()

    /// What a command buffer's encoders noted before its commit. It hangs on
    /// the buffer itself as an associated object, so it goes when the buffer
    /// goes, committed or not, and a later buffer at the same address cannot
    /// pick it up.
    private final class Encoding {
        let session: Int
        let begin: Double
        var encoders = 1

        init(session: Int, begin: Double) {
            self.session = session
            self.begin = begin
        }
    }

    /// Where a commit's completion writes: the session it was committed in
    /// and its index there.
    struct Ticket: Equatable {
        let session: Int
        let index: Int
    }

    nonisolated(unsafe) private static let encodingKey = UnsafeRawPointer(
        UnsafeMutableRawPointer.allocate(byteCount: 1, alignment: 1))

    private let lock = NSLock()
    private var installedHooks: [String]?
    private var deviceName = ""
    /// Counts ``start()`` calls. A completion handler or an encoding noted in
    /// an earlier session carries that session's number and is dropped.
    private var session = 0
    private var buffers = [CommandBuffer]()
    private var waits = [Wait]()
    private var marks = [Mark]()
    /// Dispatches since the last commit, across every thread in the process.
    private var dispatchesSinceCommit = 0

    private init() {}

    /// Installs the hooks once, clears what was recorded and records.
    public func start() throws {
        lock.lock()
        defer { lock.unlock() }
        if installedHooks == nil {
            installedHooks = try install()
        }
        session += 1
        buffers = []
        waits = []
        marks = []
        dispatchesSinceCommit = 0
        Self.isRecording = true
    }

    /// Stops recording; what was recorded stays for ``snapshot()``.
    public func stop() {
        lock.lock()
        Self.isRecording = false
        lock.unlock()
    }

    /// What was recorded so far. A command buffer's completion is reported
    /// on another thread a little after an `eval` that waited for it
    /// returns, so this waits up to `settle` seconds for every committed
    /// buffer to have its GPU times; one that still has none keeps zeros.
    public func snapshot(settle: Double = 2) -> Snapshot {
        let deadline = Self.now() + settle
        while true {
            lock.lock()
            let done = !buffers.contains { $0.status == 0 }
            if done || Self.now() >= deadline {
                defer { lock.unlock() }
                return Snapshot(
                    device: deviceName, hooks: installedHooks ?? [], commandBuffers: buffers,
                    waits: waits, marks: marks)
            }
            lock.unlock()
            usleep(1_000)
        }
    }

    // MARK: - Recording

    private func append(mark label: String) {
        let time = Self.now()
        lock.lock()
        marks.append(Mark(time: time, label: label))
        lock.unlock()
    }

    func encoderMade(on buffer: AnyObject) {
        let time = Self.now()
        lock.lock()
        defer { lock.unlock() }
        if let entry = objc_getAssociatedObject(buffer, Self.encodingKey) as? Encoding,
            entry.session == session
        {
            entry.encoders += 1
        } else {
            objc_setAssociatedObject(
                buffer, Self.encodingKey, Encoding(session: session, begin: time),
                .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
        }
    }

    private func dispatched() {
        lock.lock()
        dispatchesSinceCommit += 1
        lock.unlock()
    }

    /// Called before the original `commit`; returns where the completion
    /// writes.
    func committing(_ buffer: AnyObject) -> Ticket {
        let time = Self.now()
        lock.lock()
        defer { lock.unlock() }
        let entry = (objc_getAssociatedObject(buffer, Self.encodingKey) as? Encoding)
            .flatMap { $0.session == session ? $0 : nil }
        objc_setAssociatedObject(buffer, Self.encodingKey, nil, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
        let index = buffers.count
        buffers.append(
            CommandBuffer(
                index: index, encoderBegin: entry?.begin, encoders: entry?.encoders ?? 0,
                dispatches: dispatchesSinceCommit, commit: time, gpuStart: 0, gpuEnd: 0,
                status: 0))
        dispatchesSinceCommit = 0
        return Ticket(session: session, index: index)
    }

    /// A completion handler's report. One from a session before the current
    /// one is dropped: its index means nothing in this session's buffers.
    func completed(_ ticket: Ticket, start: Double, end: Double, status: Int) {
        lock.lock()
        defer { lock.unlock() }
        guard ticket.session == session, ticket.index < buffers.count else { return }
        buffers[ticket.index].gpuStart = start
        buffers[ticket.index].gpuEnd = end
        buffers[ticket.index].status = status
    }

    private func waited(_ kind: String, begin: Double) {
        let end = Self.now()
        lock.lock()
        waits.append(Wait(kind: kind, begin: begin, end: end))
        lock.unlock()
    }

    // MARK: - Hooks

    private func install() throws -> [String] {
        guard let device = MTLCreateSystemDefaultDevice(),
            let queue = device.makeCommandQueue(),
            let probe = queue.makeCommandBufferWithUnretainedReferences(),
            let encoder = probe.makeComputeCommandEncoder(dispatchType: .concurrent)
        else { throw Failure.noDevice }
        encoder.endEncoding()
        let event = device.makeSharedEvent()
        deviceName = device.name
        let bufferClass: AnyClass = object_getClass(probe)!
        let encoderClass: AnyClass = object_getClass(encoder)!
        guard let eventClass = event.flatMap({ object_getClass($0) }) else {
            throw Failure.missingMethod("a shared event")
        }
        // Every method is looked up before any is replaced, so a device
        // without one of them is refused with nothing changed.
        let names: [(AnyClass, String)] = [
            (bufferClass, "commit"),
            (bufferClass, "computeCommandEncoderWithDispatchType:"),
            (bufferClass, "waitUntilCompleted"),
            (encoderClass, "dispatchThreadgroups:threadsPerThreadgroup:"),
            (encoderClass, "dispatchThreads:threadsPerThreadgroup:"),
            (eventClass, "waitUntilSignaledValue:timeoutMS:"),
        ]
        var methods = [String: Method]()
        var hooks = [String]()
        for (cls, name) in names {
            let selector = NSSelectorFromString(name)
            guard let method = class_getInstanceMethod(cls, selector),
                let owner = Self.implementingClass(of: selector, from: cls)
            else {
                throw Failure.missingMethod("\(NSStringFromClass(cls)) -\(name)")
            }
            methods[name] = method
            hooks.append(
                owner === cls
                    ? "\(NSStringFromClass(cls)) -\(name)"
                    : "\(NSStringFromClass(cls)) -\(name), added over \(NSStringFromClass(owner))'s")
        }
        let classes = Dictionary(uniqueKeysWithValues: names.map { ($0.1, $0.0) })
        // Replaces the method in the class itself when it implements it, and
        // otherwise adds the replacement to the class, leaving the
        // superclass, and every other subclass of it, as it was.
        func replace(_ name: String, with block: Any) {
            let cls: AnyClass = classes[name]!
            let selector = NSSelectorFromString(name)
            let method = methods[name]!
            let imp = imp_implementationWithBlock(block)
            if Self.implementingClass(of: selector, from: cls) === cls {
                method_setImplementation(method, imp)
            } else {
                class_addMethod(cls, selector, imp, method_getTypeEncoding(method))
            }
        }

        // The command buffer's commit: note it, ask for its GPU times.
        do {
            let name = "commit"
            let selector = NSSelectorFromString(name)
            let m = methods[name]!
            typealias Original = @convention(c) (AnyObject, Selector) -> Void
            let original = unsafeBitCast(method_getImplementation(m), to: Original.self)
            let block: @convention(block) (AnyObject) -> Void = { buffer in
                if MetalCommandTimeline.isRecording, let commandBuffer = buffer as? MTLCommandBuffer {
                    let timeline = MetalCommandTimeline.shared
                    let ticket = timeline.committing(buffer)
                    commandBuffer.addCompletedHandler { done in
                        timeline.completed(
                            ticket, start: done.gpuStartTime, end: done.gpuEndTime,
                            status: Int(done.status.rawValue))
                    }
                }
                original(buffer, selector)
            }
            replace(name, with: block)
        }

        // A compute encoder made on a command buffer: the first one is where
        // the encoding of that buffer began.
        do {
            let name = "computeCommandEncoderWithDispatchType:"
            let selector = NSSelectorFromString(name)
            let m = methods[name]!
            typealias Original = @convention(c) (AnyObject, Selector, UInt) -> AnyObject?
            let original = unsafeBitCast(method_getImplementation(m), to: Original.self)
            let block: @convention(block) (AnyObject, UInt) -> AnyObject? = { buffer, type in
                if MetalCommandTimeline.isRecording {
                    MetalCommandTimeline.shared.encoderMade(on: buffer)
                }
                return original(buffer, selector, type)
            }
            replace(name, with: block)
        }

        // A synchronous wait on a whole command buffer (MLX's `synchronize`).
        do {
            let name = "waitUntilCompleted"
            let selector = NSSelectorFromString(name)
            let m = methods[name]!
            typealias Original = @convention(c) (AnyObject, Selector) -> Void
            let original = unsafeBitCast(method_getImplementation(m), to: Original.self)
            let block: @convention(block) (AnyObject) -> Void = { buffer in
                guard MetalCommandTimeline.isRecording else {
                    original(buffer, selector)
                    return
                }
                let begin = MetalCommandTimeline.now()
                original(buffer, selector)
                MetalCommandTimeline.shared.waited("commandBuffer", begin: begin)
            }
            replace(name, with: block)
        }

        // The two ways MLX dispatches a kernel.
        for name in ["dispatchThreadgroups:threadsPerThreadgroup:", "dispatchThreads:threadsPerThreadgroup:"] {
            let selector = NSSelectorFromString(name)
            let m = methods[name]!
            typealias Original = @convention(c) (AnyObject, Selector, MTLSize, MTLSize) -> Void
            let original = unsafeBitCast(method_getImplementation(m), to: Original.self)
            let block: @convention(block) (AnyObject, MTLSize, MTLSize) -> Void = { encoder, grid, group in
                if MetalCommandTimeline.isRecording {
                    MetalCommandTimeline.shared.dispatched()
                }
                original(encoder, selector, grid, group)
            }
            replace(name, with: block)
        }

        // The host waiting for a shared event: how MLX's `eval` waits for the
        // GPU to reach the arrays it asked for.
        do {
            let name = "waitUntilSignaledValue:timeoutMS:"
            let selector = NSSelectorFromString(name)
            let m = methods[name]!
            typealias Original = @convention(c) (AnyObject, Selector, UInt64, UInt64) -> Bool
            let original = unsafeBitCast(method_getImplementation(m), to: Original.self)
            let block: @convention(block) (AnyObject, UInt64, UInt64) -> Bool = { event, value, timeout in
                guard MetalCommandTimeline.isRecording else {
                    return original(event, selector, value, timeout)
                }
                let begin = MetalCommandTimeline.now()
                let signalled = original(event, selector, value, timeout)
                MetalCommandTimeline.shared.waited("event", begin: begin)
                return signalled
            }
            replace(name, with: block)
        }
        return hooks
    }

    /// The class, `cls` or one of its superclasses, whose own method list
    /// holds `selector`.
    static func implementingClass(of selector: Selector, from cls: AnyClass) -> AnyClass? {
        var current: AnyClass? = cls
        while let candidate = current {
            var count: UInt32 = 0
            if let list = class_copyMethodList(candidate, &count) {
                defer { free(list) }
                for i in 0..<Int(count) where method_getName(list[i]) == selector {
                    return candidate
                }
            }
            current = class_getSuperclass(candidate)
        }
        return nil
    }
}

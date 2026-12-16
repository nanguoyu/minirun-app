@testable import MLXBridge
import XCTest

/// The probe's arithmetic over a timeline it is handed: which command
/// buffers and waits belong to a pass, the GPU's busy time as a union
/// clipped to the pass, and each layer's share.
final class Qwen4PassProbeTests: XCTestCase {

    typealias Buffer = MetalCommandTimeline.CommandBuffer

    func testBusyTimeIsTheUnionClippedToTheWindow() {
        let intervals: [(Double, Double)] = [(0, 2), (1, 3), (5, 6), (9, 12)]
        XCTAssertEqual(Qwen4PassProbe.busy(intervals, from: 0, to: 10), 3 + 1 + 1, accuracy: 1e-12)
        XCTAssertEqual(Qwen4PassProbe.busy(intervals, from: 2.5, to: 5.5), 0.5 + 0.5, accuracy: 1e-12)
        XCTAssertEqual(Qwen4PassProbe.busy([], from: 0, to: 1), 0)
    }

    func testAPassTakesWhatHappenedBetweenItsMarks() {
        func buffer(_ index: Int, commit: Double, gpu: (Double, Double), dispatches: Int) -> Buffer {
            Buffer(
                index: index, encoderBegin: commit - 0.5, encoders: 1, dispatches: dispatches,
                commit: commit, gpuStart: gpu.0, gpuEnd: gpu.1, status: 4)
        }
        typealias Mark = MetalCommandTimeline.Mark
        let snapshot = MetalCommandTimeline.Snapshot(
            device: "test", hooks: [],
            commandBuffers: [
                buffer(0, commit: 5, gpu: (5, 6), dispatches: 7),  // before the pass
                buffer(1, commit: 11, gpu: (11, 13), dispatches: 10),
                buffer(2, commit: 14, gpu: (14, 15), dispatches: 20),
                buffer(3, commit: 18, gpu: (18, 22), dispatches: 30),  // runs past the end
            ],
            waits: [
                .init(kind: "event", begin: 12, end: 13.5),  // GPU busy until 13
                .init(kind: "event", begin: 18.5, end: 19),
                .init(kind: "event", begin: 25, end: 26),  // after the pass
            ],
            marks: [
                Mark(time: 10, label: "pass decode 1"),
                Mark(time: 12, label: "router"),
                Mark(time: 13, label: "experts"),
                Mark(time: 16, label: "layer 0"),
                Mark(time: 20, label: "layer 1"),
                Mark(time: 21, label: "head"),
                Mark(time: 21, label: "end"),
                Mark(time: 30, label: "pass verify 3"),
                Mark(time: 31, label: "end"),
            ])
        let passes = Qwen4PassProbe.passes(snapshot)
        XCTAssertEqual(passes.map(\.phase), ["decode", "verify"])
        XCTAssertEqual(passes.map(\.rows), [1, 3])

        let decode = passes[0]
        XCTAssertEqual(decode.wallSeconds, 11)
        XCTAssertEqual(decode.commandBuffers, 3)
        XCTAssertEqual(decode.dispatches, 60)
        XCTAssertEqual(decode.encoders, 3)
        XCTAssertEqual(decode.encodingSeconds, 1.5, accuracy: 1e-12)
        // 11..13, 14..15, 18..21 (clipped at the end mark).
        XCTAssertEqual(decode.gpuBusySeconds, 2 + 1 + 3, accuracy: 1e-12)
        XCTAssertEqual(decode.waits, 2)
        XCTAssertEqual(decode.waitSeconds, 2, accuracy: 1e-12)
        // 13..13.5 of the first wait had no GPU work; the second was all busy.
        XCTAssertEqual(decode.waitWhileGPUIdleSeconds, 0.5, accuracy: 1e-12)
        XCTAssertEqual(decode.layers.map(\.index), [0, 1])
        XCTAssertEqual(decode.layers[0].wallSeconds, 6)
        XCTAssertEqual(decode.layers[0].gpuBusySeconds, 3, accuracy: 1e-12)
        XCTAssertEqual(decode.layers[0].waitSeconds, 1.5, accuracy: 1e-12)
        XCTAssertEqual(decode.layers[0].toRouterSeconds, 2)
        XCTAssertEqual(decode.layers[0].routerToExpertsSeconds, 1)
        XCTAssertEqual(decode.layers[1].gpuBusySeconds, 2, accuracy: 1e-12)
        XCTAssertNil(decode.layers[1].toRouterSeconds)

        let verify = passes[1]
        XCTAssertEqual(verify.commandBuffers, 0)
        XCTAssertEqual(verify.waits, 0)
        XCTAssertEqual(verify.gpuBusySeconds, 0)
    }

    func testTheEnvironmentArmsTheProbeOrNothing() throws {
        XCTAssertNil(try Qwen4PassProbe.load(environment: [:]))
        XCTAssertNil(try Qwen4PassProbe.load(environment: ["MINIRUN_QWEN4_GPU_TIMELINE": "0"]))
        let probe = try XCTUnwrap(
            Qwen4PassProbe.load(environment: [
                "MINIRUN_QWEN4_GPU_TIMELINE": "1", "MINIRUN_QWEN4_XCTRACE": "30",
                "MINIRUN_QWEN4_OUT": "/tmp/out",
            ]))
        XCTAssertTrue(probe.recordsTimeline)
        XCTAssertEqual(probe.traceSeconds, 30)
        XCTAssertEqual(probe.output.path, "/tmp/out/probe")
        XCTAssertThrowsError(try Qwen4PassProbe.load(environment: ["MINIRUN_QWEN4_GPU_TIMELINE": "1"]))
        XCTAssertThrowsError(
            try Qwen4PassProbe.load(environment: [
                "MINIRUN_QWEN4_GPU_TIMELINE": "yes", "MINIRUN_QWEN4_OUT": "/tmp/out",
            ]))
        XCTAssertThrowsError(
            try Qwen4PassProbe.load(environment: [
                "MINIRUN_QWEN4_XCTRACE": "0", "MINIRUN_QWEN4_OUT": "/tmp/out",
            ]))
    }
}

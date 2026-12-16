import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// What a Qwen4 pass line says about the pass: the brackets inside it, and
/// beside it, for the native pass only, the GPU's seconds executing its
/// layers and the command buffers the host waited for.
final class Qwen4PassLineTests: XCTestCase {

    /// A decode pass's brackets as the native pass fills them (40 layers, one
    /// wait a layer) and as MLX's fills them (no GPU seconds, no waits).
    private func timings(native: Bool) -> Qwen4PassTimings {
        var timings = Qwen4PassTimings()
        timings.routerSeconds = 0.012
        timings.expertWaitSeconds = 0.031
        timings.layerEvalSeconds = 0.094
        timings.headComputeSeconds = 0.008
        timings.layers = 40
        timings.layerWallSeconds = 0.150
        if native {
            timings.layerGPUSeconds = 0.071
            timings.layerWaits = 40
        }
        return timings
    }

    /// The native pass's GPU seconds and waits sit beside the pass under
    /// `nativeLayerGPU`, counted, and out of its identity; MLX's pass has no
    /// such term. Every term the pass had before keeps its name.
    func testANativePassLineCarriesItsGPUSecondsAndWaits() throws {
        let native = try XCTUnwrap(
            Qwen4RunEngine.phaseSummary(
                prefill: false, passIndex: 3, passes: 1, seconds: 0.2,
                timings: timings(native: true)))
        let gpu = try XCTUnwrap(native.terms.first { $0.name == "nativeLayerGPU" })
        XCTAssertEqual(gpu.seconds, 0.071, accuracy: 1e-12)
        XCTAssertEqual(gpu.count, 40)
        XCTAssertFalse(gpu.isInsidePass)
        XCTAssertEqual(native.besideTerms.map(\.name), ["nativeLayerGPU"])
        XCTAssertTrue(native.isBalanced)

        let mlx = try XCTUnwrap(
            Qwen4RunEngine.phaseSummary(
                prefill: false, passIndex: 3, passes: 1, seconds: 0.2,
                timings: timings(native: false)))
        XCTAssertTrue(mlx.besideTerms.isEmpty)
        XCTAssertEqual(
            mlx.insideTerms.map(\.name),
            ["routingWithScoreWait", "expertIOWait", "gpuWait", "outputHeadCompute"])
        XCTAssertEqual(native.insideTerms.map(\.name), mlx.insideTerms.map(\.name))
        XCTAssertEqual(native.attributedSeconds, mlx.attributedSeconds, accuracy: 1e-12)
        XCTAssertNil(native.dispatchProfiles)
    }

    /// A native pass that timed its layers dispatch by dispatch carries each
    /// layer's dispatches, named, timed and priced, on its line, and through
    /// a round trip of the line's encoding; a pass that did not carries none.
    func testAProfiledPassLineCarriesItsLayersDispatches() throws {
        var timings = timings(native: true)
        timings.nativeDispatchProfiles = [
            Qwen4NativeDispatchProfile(
                layer: 20, kind: "gatedDeltaNet", names: ["top k", "routed gate, up"],
                gpuSeconds: [0.000_012, 0.000_057], readBytes: [512, 9_437_184]),
            Qwen4NativeDispatchProfile(
                layer: 23, kind: "sparseAttention", names: ["QSA attention"], gpuSeconds: [0.000_021],
                readBytes: [65_536]),
        ]
        let line = try XCTUnwrap(
            Qwen4RunEngine.phaseSummary(prefill: false, passIndex: 1, passes: 1, seconds: 0.2, timings: timings))
        let expected = [
            RunDispatchProfile(
                layer: 20, kind: "gatedDeltaNet",
                dispatches: [
                    .init(name: "top k", gpuSeconds: 0.000_012, readBytes: 512),
                    .init(name: "routed gate, up", gpuSeconds: 0.000_057, readBytes: 9_437_184),
                ]),
            RunDispatchProfile(
                layer: 23, kind: "sparseAttention",
                dispatches: [.init(name: "QSA attention", gpuSeconds: 0.000_021, readBytes: 65_536)]),
        ]
        XCTAssertEqual(line.dispatchProfiles, expected)
        XCTAssertEqual(line.dispatchProfiles?[0].gpuSeconds ?? 0, 0.000_069, accuracy: 1e-12)
        let decoded = try JSONDecoder().decode(RunPhaseSummary.self, from: JSONEncoder().encode(line))
        XCTAssertEqual(decoded, line)
        // The profile is beside the pass's accounting, not in it.
        XCTAssertEqual(line.terms, try XCTUnwrap(
            Qwen4RunEngine.phaseSummary(
                prefill: false, passIndex: 1, passes: 1, seconds: 0.2, timings: self.timings(native: true))
        ).terms)
    }

    func testANativePassLineCarriesWalkGapsAndConvertsUBCAndGPUCapabilities() throws {
        var timings = timings(native: true)
        timings.walk.buffers = 40
        timings.walk.gaps = 39
        timings.walk.gpuIdleSeconds = 0.014
        timings.walk.waits = 40
        timings.walk.wakeSeconds = 0.002
        timings.walk.operandSeconds = 0.005
        timings.walk.encodeSeconds = 0.003
        timings.walk.commitSeconds = 0.001
        timings.walk.aheadBuffers = 5
        timings.walk.aheadSeconds = 0.0012
        timings.walk.launchSeconds = 0.0018

        let line = try XCTUnwrap(
            Qwen4RunEngine.phaseSummary(
                prefill: false, passIndex: 2, passes: 1, seconds: 0.2, timings: timings))
        let walk = try XCTUnwrap(line.walkGaps)
        XCTAssertEqual(walk.buffers, 40)
        XCTAssertEqual(walk.gaps, 39)
        XCTAssertEqual(walk.gpuIdleSeconds, 0.014, accuracy: 1e-12)
        XCTAssertEqual(walk.aheadBuffers, 5)
        XCTAssertEqual(walk.launchSeconds, 0.0018, accuracy: 1e-12)

        // A pass with zero walk gaps keeps `walkGaps == nil`.
        let empty = try XCTUnwrap(
            Qwen4RunEngine.phaseSummary(
                prefill: false, passIndex: 2, passes: 1, seconds: 0.2,
                timings: self.timings(native: false)))
        XCTAssertNil(empty.walkGaps)

        // UBC victim cache stats convert faithfully.
        let rawUBC = Qwen4UBCVictimCacheStats(
            enabled: true, ghostHits: 18, cachedReads: 16, nocacheReads: 24,
            breakerTrips: 1, circuitBreakerActive: false, cachedFileOpens: 6,
            peakCompressedBytes: 96 << 20)
        let convertedUBC = Qwen4RunEngine.runUBCVictimCacheStats(rawUBC, cachedFileOpens: 8)
        XCTAssertTrue(convertedUBC.enabled)
        XCTAssertEqual(convertedUBC.ghostHits, 18)
        XCTAssertEqual(convertedUBC.cachedReads, 16)
        XCTAssertEqual(convertedUBC.nocacheReads, 24)
        XCTAssertEqual(convertedUBC.cachedFileOpens, 8)
        XCTAssertEqual(convertedUBC.peakCompressedBytes, 96 << 20)

        #if os(macOS) && arch(arm64)
            let gpu = try XCTUnwrap(MetalCapabilities.current())
            XCTAssertFalse(gpu.gpuName.isEmpty)
            XCTAssertGreaterThan(gpu.recommendedMaxWorkingSetBytes, 0)
        #endif
    }
}

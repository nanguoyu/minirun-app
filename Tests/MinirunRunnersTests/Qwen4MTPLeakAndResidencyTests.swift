import Darwin
import Foundation
import MLX
import MLXBridge
import Metal
import MinirunKit
import StorageCore
import XCTest

@testable import MinirunRunners
@testable import ModelAdapters

/// End-to-end `Qwen4ChatSession` MTP (`d = 3`) vs decode (`d = 0`) regression
/// test on a raw `Foundation.Thread` (matching `minirun.qwen4-decode`), verifying
/// 0 bit diffs (`DECISIONS.md` entry 4) and flat non-KV heap growth.
final class Qwen4MTPLeakAndResidencyTests: XCTestCase {
    private static var scratch: URL?
    private static var containerDir: URL?

    override class func setUp() {
        super.setUp()
        do {
            let root = try Qwen4ModelFixture.makeScratch("mtp-leak-profile")
            scratch = root
            containerDir = try Qwen4ModelFixture.unpack("a", into: root)
        } catch {
            XCTFail("fixture unpack failed: \(error)")
        }
    }

    override class func tearDown() {
        Qwen4ModelFixture.removeScratch(scratch)
        scratch = nil
        containerDir = nil
        super.tearDown()
    }

    private struct MemSnapshot: Sendable {
        let footprint: UInt64
        let mallocInUse: UInt64
        let mallocAllocated: UInt64
        let gpuAllocated: UInt64
        let mlxActive: UInt64
        let mlxCache: UInt64

        static func capture(device: MTLDevice?) -> MemSnapshot {
            let fp = ProcessFootprint.current()?.footprintBytes ?? 0
            var stats = malloc_statistics_t()
            malloc_zone_statistics(nil, &stats)
            let gpu = UInt64(max(0, device?.currentAllocatedSize ?? 0))
            let active = UInt64(max(0, MLX.Memory.activeMemory))
            let cache = UInt64(max(0, MLX.Memory.cacheMemory))
            return MemSnapshot(
                footprint: fp,
                mallocInUse: UInt64(stats.size_in_use),
                mallocAllocated: UInt64(stats.size_allocated),
                gpuAllocated: gpu,
                mlxActive: active,
                mlxCache: cache)
        }

        func delta(from base: MemSnapshot) -> String {
            func mb(_ a: UInt64, _ b: UInt64) -> String {
                let d = Int64(a) - Int64(b)
                return String(format: "%+.2f MB", Double(d) / 1_048_576.0)
            }
            return "fp=\(mb(footprint, base.footprint)) "
                + "mallocUse=\(mb(mallocInUse, base.mallocInUse)) "
                + "mallocAlloc=\(mb(mallocAllocated, base.mallocAllocated)) "
                + "gpu=\(mb(gpuAllocated, base.gpuAllocated)) "
                + "mlxAct=\(mb(mlxActive, base.mlxActive)) "
                + "mlxCache=\(mb(mlxCache, base.mlxCache))"
        }
    }

    private func runOnRawThread(_ body: @escaping @Sendable () throws -> Void) throws {
        let sem = DispatchSemaphore(value: 0)
        final class Box: @unchecked Sendable { var error: Error? }
        let box = Box()
        let thread = Thread {
            do {
                try body()
            } catch {
                box.error = error
            }
            sem.signal()
        }
        thread.name = "minirun.qwen4-decode-test"
        thread.qualityOfService = .userInteractive
        thread.stackSize = 8 << 20
        thread.start()
        sem.wait()
        if let err = box.error { throw err }
    }

    /// Runs 260 tokens on a raw `Foundation.Thread` with `d = 0` and `d = 3`
    /// (`PassSample` active), asserting exact token-ID parity (0 bit diffs) and
    /// bounded non-KV heap growth across hundreds of MTP cycles.
    func testChatSessionMTP260TokensOnRawThreadZeroBitDiffsAndFlatNonKVMemory() throws {
        let dir = try XCTUnwrap(Self.containerDir)
        let device = MTLCreateSystemDefaultDevice()
        let reference = try Qwen4ModelFixture.reference("a")
        let targetTokens = 260

        final class TurnBox: @unchecked Sendable {
            let model: Qwen4Model
            let session: Qwen4ChatSession
            let prompt: [Int]
            let depth: Int
            let targetTokens: Int
            let device: MTLDevice?
            var base: MemSnapshot?
            var end: MemSnapshot?
            var turn: Qwen4ChatSession.Turn?
            var kvStart = 0
            var kvEnd = 0

            init(
                model: Qwen4Model, session: Qwen4ChatSession, prompt: [Int],
                depth: Int, targetTokens: Int, device: MTLDevice?
            ) {
                self.model = model
                self.session = session
                self.prompt = prompt
                self.depth = depth
                self.targetTokens = targetTokens
                self.device = device
            }
        }

        func runSession(depth: Int) throws -> (
            ids: [Int], cycles: Int, base: MemSnapshot, end: MemSnapshot, kvDelta: Int64
        ) {
            var options = Qwen4ModelOptions()
            options.activationDType = .bfloat16
            options.rowDequantization = .scaleDType
            options.residency = .layerDenseAndHead
            options.heldExpertsPerLayer = 2
            options.verifyRows = 4
            options.nativeDecode = false
            options.verifiesTileDigests = false
            let container = try Qwen4Container(directory: dir)
            let model = try Qwen4Model(container: container, options: options)
            if depth > 0 {
                try Qwen4MTPFixture.install(on: model, mapsLayer: false)
            }
            try model.preparePassFMASample()
            let session = try Qwen4ChatSession(model: model, stopTokenIDs: [999_999])
            let box = TurnBox(
                model: model, session: session, prompt: reference.prompt,
                depth: depth, targetTokens: targetTokens, device: device)

            try runOnRawThread {
                let observer = Qwen4ChatSession.Observer(
                    token: { index, _, _ in
                        if index == 20 {
                            box.base = MemSnapshot.capture(device: box.device)
                            box.kvStart = box.session.state.residentBytes
                        }
                    })
                box.turn = try box.session.respond(
                    model: box.model, to: box.prompt, maxNewTokens: box.targetTokens,
                    passTokens: 4, mtpDepth: box.depth, observer: observer)
                box.kvEnd = box.session.state.residentBytes
                box.end = MemSnapshot.capture(device: box.device)
            }
            MLX.Memory.clearCache()
            let turn = try XCTUnwrap(box.turn)
            let base = try XCTUnwrap(box.base)
            let end = try XCTUnwrap(box.end)
            return (turn.generatedTokenIDs, turn.mtp?.cycles.count ?? 0, base, end, Int64(box.kvEnd - box.kvStart))
        }

        let d0 = try runSession(depth: 0)
        let d3 = try runSession(depth: 3)

        XCTAssertEqual(d0.ids.count, targetTokens)
        XCTAssertEqual(d3.ids, d0.ids, "MTP d=3 must produce bit-identical token IDs to d=0 decode")
        XCTAssertGreaterThanOrEqual(d3.cycles, 50, "must exercise multi-dozen MTP cycles")

        let d3MallocAllocDelta = Int64(d3.end.mallocAllocated) - Int64(d3.base.mallocAllocated)
        let d3MallocUseDelta = Int64(d3.end.mallocInUse) - Int64(d3.base.mallocInUse)
        XCTAssertLessThanOrEqual(
            d3MallocAllocDelta, 4 << 20,
            "MTP d=3 raw-thread mallocAllocated grew too much (\(d3.end.delta(from: d3.base)))")
        XCTAssertLessThanOrEqual(
            d3MallocUseDelta, 2 << 20,
            "MTP d=3 raw-thread mallocInUse grew too much (\(d3.end.delta(from: d3.base)))")
    }
}

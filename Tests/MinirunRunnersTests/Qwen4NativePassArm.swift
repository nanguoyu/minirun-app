import Darwin
import Foundation
import MLX
import Metal
import StorageCore
import XCTest

@testable import MinirunRunners
@testable import ModelAdapters

/// Qwen4's decode pass through the native layers against MLX's pass, end to
/// end, with every routed expert resident (task `qwen4-native-pass`, step 1).
///
/// A model of its own at the `everything` residency (every layer's dense
/// weights, the head and every routed expert resident; the native pass binds
/// them without a copy) answers the stated prompt in rounds: MLX's pass,
/// then the native one (``Qwen4Model/setNativeDecode(_:)``), each from a
/// fresh state. The prompt is prefilled through MLX's pass in both; every
/// decode step of a native round goes through ``Qwen4NativePass``. A round
/// takes the stated run's token count, the first from the prefill.
///
/// The record holds every round's ids and each decode step's wall seconds,
/// the ids against the expected ones (`MINIRUN_QWEN4_EXPECTED_IDS`, the
/// reference's) with the first divergence, and the native pass's bytes.
///
/// Memory: the budget is the plan at the `everything` rung with the native
/// pass priced (``Qwen4MemoryPlan/nativeDecodeBytes``). The arm refuses to
/// load when the budget plus 4 GB is more than the memory available by the
/// M1 Max workflow's measure, and stops when the process has grown past the
/// budget since the arm began or the swap in use has grown by more than
/// 512 MB, checked after the load and after every round.
///
/// | variable | meaning |
/// | --- | --- |
/// | `MINIRUN_QWEN4_NATIVE_PASS` | rounds of each pass, MLX's first, e.g. `2` |
///
/// The record lands in `<MINIRUN_QWEN4_OUT>/native-pass/`.
enum Qwen4NativePassArm {
    static let headroom: UInt64 = 4 << 30

    static func load(_ environment: [String: String] = ProcessInfo.processInfo.environment) throws -> Int? {
        guard let text = environment["MINIRUN_QWEN4_NATIVE_PASS"], !text.isEmpty else { return nil }
        guard let rounds = Int(text), rounds >= 1, rounds <= 5 else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_NATIVE_PASS '\(text)' is not 1 to 5 rounds")
        }
        return rounds
    }

    struct Round: Codable {
        let pass: String
        let ids: [Int]
        /// Each decode step's wall seconds, the step after the prefill first.
        let decodeSeconds: [Double]
        let medianDecodeMilliseconds: Double
        /// Means over the decode steps.
        let meanLayerMilliseconds: Double
        let meanHeadMilliseconds: Double
        let meanNGramMilliseconds: Double
        let prefillSeconds: Double
        /// The first step whose id differs from the expected ids; nil when
        /// every id is equal or none were given.
        let firstDivergence: Int?
        let matchesExpected: Bool?
    }

    struct Record: Codable {
        let codeRevision: String
        let machine: String
        let gpu: String
        let operatingSystem: String
        let containerPath: String
        let residency: String
        let promptTokens: Int
        let tokens: Int
        let expectedTokenIDs: [Int]?
        let thermalStateBefore: String
        let thermalStateAfter: String
        let budgetBytes: UInt64
        let planNativeDecodeBytes: UInt64
        let availableBytesBefore: UInt64
        let availableBytesAfter: UInt64
        let memoryFreePercentBefore: Int
        let memoryFreePercentAfter: Int
        let footprintAtStartBytes: UInt64
        let footprintAfterLoadBytes: UInt64
        let swapUsedBytesBefore: UInt64
        let swapUsedBytesAfter: UInt64
        let nativeAddedBytes: Int
        let nativeCopiedWeightBytes: Int
        let nativeSteps: Int
        let rounds: [Round]
        /// Every native round's ids equal to every MLX round's.
        let nativeEqualsMLX: Bool
        let peakFootprintBytes: UInt64?
        let mlxPeakBytes: Int
    }

    static func median(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        return sorted.count % 2 == 1
            ? sorted[sorted.count / 2] : (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2
    }

    static func run(rounds: Int, stated: Qwen4StatedRun.Configuration) throws -> Record {
        let thermalBefore = Qwen4NativeLayerBench.thermal()
        let swapBefore = Qwen4NativeLayerBench.swapUsedBytes()
        let container = try Qwen4Container(directory: stated.containerDirectory)
        var configuration = stated
        configuration.rung = .everything
        configuration.policy.nativeDecode = true
        configuration.budgetBytes = nil
        configuration.sizesHeldExpertsByBudget = false
        let plan = try Qwen4StatedRun.plan(for: configuration, container: container)
        let budget = plan.requiredBytes
        let available = Qwen4NativeLayerBench.availableMemoryBytesByTheWorkflow()
        let freePercentBefore = Qwen4NativeLayerBench.memoryFreePercent()
        let footprintStart = ProcessFootprint.current()?.footprintBytes ?? 0
        print(
            "Qwen4 native pass budget: \(budget) B at everything (native \(plan.nativeDecodeBytes ?? 0) B); "
                + "available \(available) B by the workflow's measure, memory free \(freePercentBefore) %, "
                + "swap used \(swapBefore) B, footprint \(footprintStart) B")
        guard budget + headroom <= available else {
            throw Qwen4ModelFixture.Failure(
                "the native pass's budget \(budget) B plus \(headroom) B is more than the \(available) B available")
        }
        func check(_ phase: String) throws {
            let footprint = ProcessFootprint.current()?.footprintBytes ?? 0
            let swap = Qwen4NativeLayerBench.swapUsedBytes()
            print("Qwen4 native pass memory \(phase): footprint \(footprint) B, swap used \(swap) B")
            guard footprint <= footprintStart + budget else {
                throw Qwen4ModelFixture.Failure(
                    "native pass stopped \(phase): the footprint \(footprint) B passed the budget \(budget) B "
                        + "over \(footprintStart) B")
            }
            guard swap <= swapBefore + (512 << 20) else {
                throw Qwen4ModelFixture.Failure(
                    "native pass stopped \(phase): swap in use grew from \(swapBefore) B to \(swap) B")
            }
        }

        var options = stated.options
        options.residency = .everything
        options.heldExpertsPerLayer = 0
        options.streamSchedule = plan.streamSchedule
        options.profile = .off
        options.nativeDecode = false
        MLX.GPU.set(cacheLimit: Int(stated.policy.mlxCacheBytes))
        MLX.Memory.clearCache()
        let model = try Qwen4Model(container: container, options: options)
        let footprintLoaded = ProcessFootprint.current()?.footprintBytes ?? 0
        try check("after the load")

        let expected = stated.expectedTokenIDs
        var results = [Round]()
        for _ in 0..<rounds {
            for native in [false, true] {
                model.setNativeDecode(native)
                var state = try model.makeState()
                let prefillStarted = MonotonicClock.now()
                let first = try model.prefill(stated.promptTokenIDs, state: &state, passTokens: plan.passTokens)
                let prefillSeconds = MonotonicClock.seconds(since: prefillStarted)
                var ids = [first.greedyTokenID]
                var seconds = [Double]()
                var layer = 0.0
                var head = 0.0
                var ngram = 0.0
                while ids.count < stated.newTokens {
                    let started = MonotonicClock.now()
                    let step = try model.decode(ids[ids.count - 1], state: &state)
                    seconds.append(MonotonicClock.seconds(since: started))
                    layer += step.timings.layerEvalSeconds
                    head += step.timings.headComputeSeconds
                    ngram += step.timings.ngramSeconds
                    ids.append(step.greedyTokenID)
                }
                let steps = Double(Swift.max(1, seconds.count))
                var divergence: Int?
                if let expected {
                    divergence = zip(ids, expected).enumerated().first { $0.element.0 != $0.element.1 }?.offset
                    if divergence == nil && expected.count < ids.count { divergence = expected.count }
                }
                let round = Round(
                    pass: native ? "native" : "mlx", ids: ids, decodeSeconds: seconds,
                    medianDecodeMilliseconds: 1000 * median(seconds),
                    meanLayerMilliseconds: 1000 * layer / steps, meanHeadMilliseconds: 1000 * head / steps,
                    meanNGramMilliseconds: 1000 * ngram / steps, prefillSeconds: prefillSeconds,
                    firstDivergence: divergence, matchesExpected: expected.map { _ in divergence == nil })
                print(
                    "Qwen4 native pass round \(round.pass): median \(round.medianDecodeMilliseconds) ms a step, "
                        + "layers \(round.meanLayerMilliseconds) ms, head \(round.meanHeadMilliseconds) ms; "
                        + "ids \(ids); first divergence \(divergence.map(String.init) ?? "none")")
                results.append(round)
                try check("after a \(round.pass) round")
            }
        }
        let mlxIDs = results.filter { $0.pass == "mlx" }.map(\.ids)
        let nativeIDs = results.filter { $0.pass == "native" }.map(\.ids)
        let record = Record(
            codeRevision: BuildInfo.gitRevision, machine: Qwen4NativeLayerBench.machine(),
            gpu: MTLCreateSystemDefaultDevice()?.name ?? "none",
            operatingSystem: ProcessInfo.processInfo.operatingSystemVersionString,
            containerPath: stated.containerDirectory.lastPathComponent, residency: "everything",
            promptTokens: stated.promptTokenIDs.count, tokens: stated.newTokens, expectedTokenIDs: expected,
            thermalStateBefore: thermalBefore, thermalStateAfter: Qwen4NativeLayerBench.thermal(),
            budgetBytes: budget, planNativeDecodeBytes: plan.nativeDecodeBytes ?? 0,
            availableBytesBefore: available,
            availableBytesAfter: Qwen4NativeLayerBench.availableMemoryBytesByTheWorkflow(),
            memoryFreePercentBefore: freePercentBefore,
            memoryFreePercentAfter: Qwen4NativeLayerBench.memoryFreePercent(),
            footprintAtStartBytes: footprintStart, footprintAfterLoadBytes: footprintLoaded,
            swapUsedBytesBefore: swapBefore, swapUsedBytesAfter: Qwen4NativeLayerBench.swapUsedBytes(),
            nativeAddedBytes: model.nativeDecodeBytes,
            nativeCopiedWeightBytes: model.nativeDecodeCopiedWeightBytes, nativeSteps: model.nativeDecodeSteps,
            rounds: results, nativeEqualsMLX: Set(mlxIDs + nativeIDs).count == 1,
            peakFootprintBytes: ProcessFootprint.current()?.peakFootprintBytes, mlxPeakBytes: MLX.GPU.peakMemory)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let json = try encoder.encode(record)
        if let directory = stated.outputDirectory?.appendingPathComponent("native-pass", isDirectory: true) {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try json.write(to: directory.appendingPathComponent("qwen4-native-pass-everything.json"))
        }
        print(String(decoding: json, as: UTF8.self))
        return record
    }
}

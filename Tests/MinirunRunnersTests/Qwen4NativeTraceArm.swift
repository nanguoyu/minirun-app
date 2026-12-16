import Darwin
import Foundation
import MLX
import Metal
import StorageCore
import XCTest

@testable import MinirunRunners
@testable import ModelAdapters

/// Where the native decode pass leaves MLX's and the reference's ids
/// (`qwen4-native-pass`, rework round 1).
///
/// A model of its own at the stated run's rung and held width, with the
/// native pass priced, decodes the stated prompt with MLX's pass, each step
/// fed the expected id (teacher forcing on the tokens). At each traced step
/// it decodes the same token from MLX's state four times, each from a copy:
///
/// - MLX's pass, every layer's input and output kept (`layerTrace`);
/// - the native pass, propagated: every layer's output against MLX's;
/// - the native pass, teacher-forced: every layer on MLX's input to it;
/// - the native pass with MLX's router on its own MoE inputs, propagated.
///
/// Each keeps every layer's routed experts with the margin between the
/// `k`-th and `(k + 1)`-th in BF16 steps, and the head's two best ids with
/// their logits. Then two native runs of the whole answer from the prompt,
/// each choosing its own ids: the native pass as it ships, and with MLX's
/// router. Each run's ids against the expected ones, with the head's two
/// best at every step.
///
/// | variable | meaning |
/// | --- | --- |
/// | `MINIRUN_QWEN4_NATIVE_TRACE` | steps to trace, `first-last` (`30-33`), each at least 1 and below the run's token count; needs `MINIRUN_QWEN4_EXPECTED_IDS` |
///
/// Memory: the budget is the stated plan with the native pass priced. The
/// arm refuses to load when the budget plus 4 GB is more than the memory
/// available by the M1 Max workflow's measure, and stops when the process
/// has grown past the budget since the arm began or the swap in use has
/// grown by more than 512 MB. The record lands in `<MINIRUN_QWEN4_OUT>/native-trace/`.
enum Qwen4NativeTraceArm {
    static let headroom: UInt64 = 4 << 30

    static func load(_ environment: [String: String] = ProcessInfo.processInfo.environment) throws
        -> ClosedRange<Int>?
    {
        guard let text = environment["MINIRUN_QWEN4_NATIVE_TRACE"], !text.isEmpty else { return nil }
        let parts = text.split(separator: "-").compactMap { Int($0) }
        guard parts.count == 2, parts[0] >= 1, parts[0] <= parts[1] else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_NATIVE_TRACE '\(text)' is not first-last, from 1")
        }
        return parts[0]...parts[1]
    }

    struct Head: Codable {
        let top1: Int
        let top2: Int
        let top1Logit: Float
        let top2Logit: Float
        /// `top1Logit - top2Logit`, the log-probability margin.
        let margin: Float
    }

    struct Side: Codable {
        let experts: [[Int]]
        let gapSteps: [Int]
        /// Each layer's output against MLX's: propagated over the spread of
        /// the step's change from the first layer's input, teacher-forced
        /// over the spread of the layer's own change. Empty for MLX.
        let errors: [Qwen4NativeLayerBench.Comparison]
        /// Layers whose expert set is not MLX's.
        let layersOffMLXSet: [Int]
        let head: Head?
    }

    struct Step: Codable {
        let step: Int
        let position: Int
        let inputTokenID: Int
        let mlx: Side
        let nativePropagated: Side
        let nativeTeacherForced: Side
        let nativeMLXRouterPropagated: Side
    }

    struct Run: Codable {
        let pass: String
        let ids: [Int]
        let firstDivergence: Int?
        let heads: [Head]
    }

    struct Record: Codable {
        let codeRevision: String
        let machine: String
        let gpu: String
        let operatingSystem: String
        let containerPath: String
        let rung: String
        let heldExpertsPerLayer: Int
        let routerArithmetic: String
        let expectedTokenIDs: [Int]
        let thermalStateBefore: String
        let thermalStateAfter: String
        let budgetBytes: UInt64
        let availableBytesBefore: UInt64
        let swapUsedBytesBefore: UInt64
        let swapUsedBytesAfter: UInt64
        let steps: [Step]
        let runs: [Run]
        let peakFootprintBytes: UInt64?
    }

    static func head(_ logits: [Float]) -> Head {
        var best = (index: 0, value: -Float.infinity)
        var second = (index: 0, value: -Float.infinity)
        for (index, value) in logits.enumerated() {
            if value > best.value {
                second = best
                best = (index, value)
            } else if value > second.value {
                second = (index, value)
            }
        }
        return Head(
            top1: best.index, top2: second.index, top1Logit: best.value, top2Logit: second.value,
            margin: best.value - second.value)
    }

    static func run(_ span: ClosedRange<Int>, stated: Qwen4StatedRun.Configuration) throws -> Record {
        guard let expected = stated.expectedTokenIDs, expected.count >= stated.newTokens else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_NATIVE_TRACE needs MINIRUN_QWEN4_EXPECTED_IDS")
        }
        guard span.upperBound < stated.newTokens else {
            throw Qwen4ModelFixture.Failure("trace steps \(span) pass the run's \(stated.newTokens) tokens")
        }
        let thermalBefore = Qwen4NativeLayerBench.thermal()
        let swapBefore = Qwen4NativeLayerBench.swapUsedBytes()
        let container = try Qwen4Container(directory: stated.containerDirectory)
        guard let residency = stated.rung.residency else {
            throw Qwen4ModelFixture.Failure("rung \(stated.rung.rawValue) is not one the runner takes")
        }
        var configuration = stated
        configuration.policy.nativeDecode = true
        let plan = try Qwen4StatedRun.plan(for: configuration, container: container)
        let budget = plan.requiredBytes
        let available = Qwen4NativeLayerBench.availableMemoryBytesByTheWorkflow()
        let footprintStart = ProcessFootprint.current()?.footprintBytes ?? 0
        print(
            "Qwen4 native trace budget: \(budget) B at \(stated.rung.rawValue), held "
                + "\(plan.heldExpertsPerLayer); available \(available) B, swap used \(swapBefore) B")
        guard budget + headroom <= available else {
            throw Qwen4ModelFixture.Failure(
                "the native trace's budget \(budget) B plus \(headroom) B is more than the \(available) B available")
        }
        func check(_ phase: String) throws {
            let footprint = ProcessFootprint.current()?.footprintBytes ?? 0
            let swap = Qwen4NativeLayerBench.swapUsedBytes()
            guard footprint <= footprintStart + budget else {
                throw Qwen4ModelFixture.Failure(
                    "native trace stopped \(phase): the footprint \(footprint) B passed the budget \(budget) B")
            }
            guard swap <= swapBefore + (512 << 20) else {
                throw Qwen4ModelFixture.Failure(
                    "native trace stopped \(phase): swap in use grew from \(swapBefore) B to \(swap) B")
            }
        }

        var options = stated.options
        options.residency = residency
        options.heldExpertsPerLayer = plan.heldExpertsPerLayer
        options.streamSchedule = plan.streamSchedule
        options.profile = .off
        options.nativeDecode = false
        let model = try Qwen4Model(container: container, options: options)
        try check("after the load")

        func side(
            experts: [[Int]], gaps: [Int], errors: [Qwen4NativeLayerBench.Comparison], mlx: [[Int]]?,
            logits: [Float]?
        ) -> Side {
            let off = mlx.map { reference in
                experts.indices.filter { Set(experts[$0]) != Set(reference[$0]) }
            } ?? []
            return Side(
                experts: experts, gapSteps: gaps, errors: errors, layersOffMLXSet: off,
                head: logits.map(head))
        }

        // MLX's pass, teacher-forced on the expected ids, to the first traced step.
        var state = try model.makeState()
        _ = try model.prefill(stated.promptTokenIDs, state: &state, passTokens: plan.passTokens)
        var steps = [Step]()
        for step in 1...span.upperBound {
            let token = expected[step - 1]
            if span.contains(step) {
                // MLX's pass, every layer kept.
                var inputs = [MLXArray]()
                var outputs = [MLXArray]()
                model.layerTrace = { _, input, output in
                    inputs.append(input)
                    outputs.append(output)
                }
                var mlxState = state
                let mlxStep = try model.decode(token, state: &mlxState)
                model.layerTrace = nil
                eval(inputs + outputs)
                let mlxExperts = mlxStep.routing.map { $0[0] }
                let mlxGaps = mlxStep.routingBoundaryGapSteps.map { $0[0] }
                let mlxSide = side(
                    experts: mlxExperts, gaps: mlxGaps, errors: [], mlx: nil, logits: mlxStep.logits)

                model.setNativeDecode(true)
                guard try model.usesNativeDecode(state: state), let native = model.nativePass else {
                    throw Qwen4ModelFixture.Failure("the native pass was not made at step \(step)")
                }
                func traced(_ trace: Qwen4NativePass.Trace, base: (Int) -> MLXArray) throws -> Side {
                    native.trace = trace
                    defer { native.trace = nil }
                    var copy = state
                    let nativeStep = try model.decode(token, state: &copy)
                    let t = native.traced
                    let errors = t.outputs.indices.map {
                        Qwen4NativeLayerBench.compare(t.outputs[$0], outputs[$0], base: base($0))
                    }
                    return side(
                        experts: t.experts, gaps: t.gaps, errors: errors, mlx: mlxExperts,
                        logits: trace.forcedInputs == nil ? nativeStep.logits : nil)
                }
                let propagated = try traced(.init(), base: { _ in inputs[0] })
                let forced = try traced(.init(forcedInputs: inputs), base: { inputs[$0] })
                let routed = try traced(.init(mlxRouter: true), base: { _ in inputs[0] })
                model.setNativeDecode(false)
                steps.append(
                    Step(
                        step: step, position: state.position, inputTokenID: token, mlx: mlxSide,
                        nativePropagated: propagated, nativeTeacherForced: forced,
                        nativeMLXRouterPropagated: routed))
                let p = propagated
                print(
                    "Qwen4 native trace step \(step): MLX head \(mlxSide.head!.top1) over \(mlxSide.head!.top2) by "
                        + "\(mlxSide.head!.margin); native \(p.head!.top1) over \(p.head!.top2) by \(p.head!.margin); "
                        + "native with MLX's router \(routed.head!.top1) over \(routed.head!.top2) by "
                        + "\(routed.head!.margin); propagated sets off MLX at \(p.layersOffMLXSet), teacher-forced at "
                        + "\(forced.layersOffMLXSet), with MLX's router at \(routed.layersOffMLXSet); last layer "
                        + "propagated \(p.errors.last!.relative), with MLX's router \(routed.errors.last!.relative)")
                for layer in 0..<mlxExperts.count {
                    print(
                        "Qwen4 native trace step \(step) layer \(layer): MLX \(mlxExperts[layer]) gap \(mlxGaps[layer]); "
                            + "propagated \(p.experts[layer]) gap \(p.gapSteps[layer]) error \(p.errors[layer].relative); "
                            + "forced \(forced.experts[layer]) gap \(forced.gapSteps[layer]) error "
                            + "\(forced.errors[layer].relative); MLX router \(routed.experts[layer]) error "
                            + "\(routed.errors[layer].relative)")
                }
                try check("at step \(step)")
            }
            _ = try model.decode(token, state: &state)
        }

        // Two native runs of the whole answer, each on its own ids.
        var runs = [Run]()
        for mlxRouter in [false, true] {
            model.setNativeDecode(true)
            var runState = try model.makeState()
            let prefill = try model.prefill(stated.promptTokenIDs, state: &runState, passTokens: plan.passTokens)
            var ids = [prefill.greedyTokenID]
            var heads = [head(prefill.logits)]
            while ids.count < stated.newTokens {
                if mlxRouter, try model.usesNativeDecode(state: runState) {
                    model.nativePass?.trace = .init(mlxRouter: true)
                }
                let step = try model.decode(ids[ids.count - 1], state: &runState)
                model.nativePass?.trace = nil
                ids.append(step.greedyTokenID)
                heads.append(head(step.logits))
            }
            model.setNativeDecode(false)
            let divergence = zip(ids, expected).enumerated().first { $0.element.0 != $0.element.1 }?.offset
            let run = Run(
                pass: mlxRouter ? "native, MLX's router" : "native", ids: ids, firstDivergence: divergence,
                heads: heads)
            runs.append(run)
            print(
                "Qwen4 native trace run \(run.pass): first divergence \(divergence.map(String.init) ?? "none"); "
                    + "heads at the traced steps "
                    + span.map { "\($0): \(heads[$0].top1)/\(heads[$0].top2) \(heads[$0].margin)" }.joined(separator: ", "))
            try check("after the \(run.pass) run")
        }

        let record = Record(
            codeRevision: BuildInfo.gitRevision, machine: Qwen4NativeLayerBench.machine(),
            gpu: MTLCreateSystemDefaultDevice()?.name ?? "none",
            operatingSystem: ProcessInfo.processInfo.operatingSystemVersionString,
            containerPath: stated.containerDirectory.lastPathComponent, rung: stated.rung.rawValue,
            heldExpertsPerLayer: plan.heldExpertsPerLayer,
            routerArithmetic: container.behaviour.routerArithmetic.rawValue,
            expectedTokenIDs: Array(expected.prefix(stated.newTokens)), thermalStateBefore: thermalBefore,
            thermalStateAfter: Qwen4NativeLayerBench.thermal(), budgetBytes: budget,
            availableBytesBefore: available, swapUsedBytesBefore: swapBefore,
            swapUsedBytesAfter: Qwen4NativeLayerBench.swapUsedBytes(), steps: steps, runs: runs,
            peakFootprintBytes: ProcessFootprint.current()?.peakFootprintBytes)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let json = try encoder.encode(record)
        if let directory = stated.outputDirectory?.appendingPathComponent("native-trace", isDirectory: true) {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try json.write(to: directory.appendingPathComponent("qwen4-native-trace.json"))
        }
        return record
    }
}

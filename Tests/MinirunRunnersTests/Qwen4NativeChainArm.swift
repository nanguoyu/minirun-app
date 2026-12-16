import Darwin
import Foundation
import MLX
import MLXBridge
import Metal
import StorageCore
import XCTest

@testable import MinirunRunners
@testable import ModelAdapters

/// A span of real Qwen4 decoder layers as ``Qwen4NativeChain`` (every layer's
/// fused Metal kernels in one command buffer, each layer reading the one
/// before) against MLX's same layers in turn, in one process, on a real
/// token's input (task `qwen4-native-metal-pass-probe`, condition 2).
///
/// A model at the stated run's rung prefills the stated prompt; every layer
/// of the span keeps the state it starts the first answer token from, and
/// ``Qwen4Model/layerTrace`` keeps the streams the first layer of the span
/// reads when that token is decoded. Then every layer of the span is loaded
/// and held (its dense weights and all its routed experts stacked), and the
/// two chains run from those streams and states:
///
/// - MLX: ``Qwen4NativeLayer/mlxReference(hidden:weights:experts:geometry:attention:state:topK:behaviour:eps:evaluate:)``
///   for each layer in turn, the router's scores read to the host at every
///   layer as the pass reads them, the outputs and states evaluated once at
///   the end;
/// - native: one command buffer, one wait.
///
/// The PLE layer's addition before layer 1 is left out of both: the span
/// runs the 40 decoder layers alone, and its output is not the pass's.
/// Correctness: the native output against MLX's after the last layer, and
/// the head's top five tokens over both (the final mixer and the head applied
/// by MLX). Timing: ``Qwen4NativeLayerBench/time(repetitions:native:mlx:)``.
///
/// Trace, after the timed region: for every layer of the span, the native
/// chain's streams after it against MLX's chain's (propagated), the native
/// layer alone on MLX's input to it against MLX's output (teacher-forced,
/// the same layer objects and weights), and the routed experts of both
/// cases against MLX's with the router's margin between the `k`-th and the
/// `(k + 1)`-th expert. It holds the span's outputs and routing only, a few
/// megabytes.
///
/// Memory: the weights are the MLX arrays the layers load, bound by the
/// native layers without a copy. The stated budget is the span's tensor
/// bytes from the manifest, 16 MB a layer of native buffers (the attention
/// cache of every position below the first selecting one is the largest,
/// 8.4 MB), and 3 GB for the model at its rung, MLX's transient and the
/// trace. The arm refuses to load when the budget plus 4 GB is more than the
/// memory available by the M1 Max workflow's measure
/// (``Qwen4NativeLayerBench/availableMemoryBytesByTheWorkflow()``), and it
/// stops when the process has grown past the budget since the arm began or
/// the swap in use has grown by more than 512 MB, checked after the load,
/// after the native layers, after the timing and after the trace.
///
/// | variable | meaning |
/// | --- | --- |
/// | `MINIRUN_QWEN4_NATIVE_CHAIN` | the span, `first-last`, e.g. `0-39` |
/// | `MINIRUN_QWEN4_NATIVE_CHAIN_REPS` | repetitions of each side a block, default 20; three blocks without and three with the timeline |
///
/// Not with `MINIRUN_QWEN4_GPU_TIMELINE`. The record lands in
/// `<MINIRUN_QWEN4_OUT>/native-chain/`.
enum Qwen4NativeChainArm {
    struct Configuration {
        var first: Int
        var last: Int
        var repetitions: Int
    }

    static let nativeBytesPerLayer: UInt64 = 16 << 20
    static let modelAllowance: UInt64 = 3 << 30
    static let headroom: UInt64 = 4 << 30

    static func load(_ environment: [String: String] = ProcessInfo.processInfo.environment) throws
        -> Configuration?
    {
        guard let text = environment["MINIRUN_QWEN4_NATIVE_CHAIN"], !text.isEmpty else { return nil }
        let parts = text.split(separator: "-").map { Int($0) }
        guard parts.count == 2, let first = parts[0], let last = parts[1], first >= 0, last >= first else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_NATIVE_CHAIN '\(text)' is not first-last")
        }
        let repetitions = Int(environment["MINIRUN_QWEN4_NATIVE_CHAIN_REPS"] ?? "20") ?? -1
        guard repetitions >= 5 else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_NATIVE_CHAIN_REPS must be at least 5")
        }
        return Configuration(first: first, last: last, repetitions: repetitions)
    }

    typealias Comparison = Qwen4NativeLayerBench.Comparison
    typealias Side = Qwen4NativeLayerBench.Side

    struct Record: Codable {
        let codeRevision: String
        let machine: String
        let gpu: String
        let operatingSystem: String
        let containerPath: String
        let rung: String
        let promptTokens: Int
        let decodedTokenID: Int
        let position: Int
        let first: Int
        let last: Int
        let gatedDeltaNetLayers: Int
        let sparseAttentionLayers: Int
        let repetitionsPerBlock: Int
        let thermalStateBefore: String
        let thermalStateAfter: String
        let budgetBytes: UInt64
        /// By the workflow's measure, which the budget is checked against.
        let availableBytesBefore: UInt64
        let availableBytesAfter: UInt64
        /// Free, speculative, inactive and purgeable pages only.
        let freeAndInactiveBytesBefore: UInt64
        /// `memory_pressure`'s free percentage.
        let memoryFreePercentBefore: Int
        let memoryFreePercentAfter: Int
        let footprintAtStartBytes: UInt64
        let swapUsedBytesBefore: UInt64
        let swapUsedBytesAfter: UInt64
        let spanTensorBytes: UInt64
        let footprintBeforeLoadBytes: UInt64
        let footprintAfterMLXLoadBytes: UInt64
        let footprintAfterNativeBytes: UInt64
        let nativeWeightBytes: Int
        let nativeWeightBytesBound: Int
        let nativeWeightBytesCopied: Int
        let nativeActivationBytes: Int
        /// Native against MLX after the span's last layer.
        let output: Comparison
        /// The head's top token over MLX's output and over the native one.
        let mlxTop1: Int
        let nativeTop1: Int
        let mlxTop5: [Int]
        let nativeTop5: [Int]
        /// MLX's traced chain gave the timed comparison's output bit for bit.
        let mlxTraceIdentical: Bool
        let trace: [LayerTrace]
        let native: Side
        let mlx: Side
        let nativeDispatchesPerStep: Int
        let peakFootprintBytes: UInt64?
        let mlxPeakBytes: Int
    }

    struct LayerTrace: Codable {
        let index: Int
        let kind: String
        /// The native chain's streams after the layer against MLX's chain's;
        /// `relative` over the spread of the span's change up to here.
        let propagated: Comparison
        /// The native layer alone on MLX's input to it against MLX's output;
        /// `relative` over the spread of the layer's own change.
        let teacherForced: Comparison
        /// `propagated.rmsError` over `teacherForced.spread`: the carried
        /// error in the unit of the layer's own change.
        let propagatedOverLayerSpread: Float
        let mlxExperts: [Int]
        let propagatedExperts: [Int]
        let teacherForcedExperts: [Int]
        let propagatedSameSet: Bool
        let propagatedSameOrder: Bool
        let teacherForcedSameSet: Bool
        let teacherForcedSameOrder: Bool
        /// The router's probability of the `k`-th expert less the
        /// `(k + 1)`-th: MLX's on its own input (BF16 scores) and in BF16
        /// steps, the native layer's in the chain and alone (float32 softmax
        /// of its BF16 logits).
        let mlxGap: Float
        let mlxGapSteps: Int
        let propagatedGap: Float
        let teacherForcedGap: Float
    }

    /// The `k`-th largest less the `(k + 1)`-th.
    static func gap(_ scores: [Float], k: Int) -> Float {
        guard scores.count > k else { return 0 }
        let sorted = scores.sorted(by: >)
        return sorted[k - 1] - sorted[k]
    }

    /// The `n` largest, in descending order, ties to the lower index.
    static func top(_ values: [Float], _ n: Int) -> [Int] {
        Array(values.indices.sorted { values[$0] > values[$1] || (values[$0] == values[$1] && $0 < $1) }.prefix(n))
    }

    static func run(_ configuration: Configuration, stated: Qwen4StatedRun.Configuration) throws -> Record {
        guard !MetalCommandTimeline.isRecording else {
            throw Qwen4ModelFixture.Failure(
                "MINIRUN_QWEN4_NATIVE_CHAIN does not run beside MINIRUN_QWEN4_GPU_TIMELINE")
        }
        let thermalBefore = Qwen4NativeLayerBench.thermal()
        let swapBefore = Qwen4NativeLayerBench.swapUsedBytes()
        let container = try Qwen4Container(directory: stated.containerDirectory)
        let span = configuration.first...configuration.last
        let units = Set(span.map { Qwen4Manifest.layerUnit($0) })
        let spanBytes = container.manifest.tensors.values.filter { units.contains($0.unit) }
            .reduce(UInt64(0)) { $0 + UInt64($1.bytes) }
        let budget = spanBytes + UInt64(span.count) * nativeBytesPerLayer + modelAllowance
        let available = Qwen4NativeLayerBench.availableMemoryBytesByTheWorkflow()
        let freeAndInactive = Qwen4NativeLayerBench.availableMemoryBytes()
        let freePercentBefore = Qwen4NativeLayerBench.memoryFreePercent()
        let footprintStart = ProcessFootprint.current()?.footprintBytes ?? 0
        print(
            "Qwen4 native chain budget: layers \(span.lowerBound)-\(span.upperBound), \(spanBytes) B of "
                + "tensors, budget \(budget) B; available \(available) B by the workflow's measure "
                + "(\(freeAndInactive) B free and inactive), memory free \(freePercentBefore) %, swap used "
                + "\(swapBefore) B, footprint \(footprintStart) B")
        guard budget + headroom <= available else {
            throw Qwen4ModelFixture.Failure(
                "the chain's budget \(budget) B plus \(headroom) B is more than the \(available) B available")
        }
        func check(_ phase: String) throws {
            let footprint = ProcessFootprint.current()?.footprintBytes ?? 0
            let swap = Qwen4NativeLayerBench.swapUsedBytes()
            print("Qwen4 native chain memory \(phase): footprint \(footprint) B, swap used \(swap) B")
            guard footprint <= footprintStart + budget else {
                throw Qwen4ModelFixture.Failure(
                    "native chain stopped \(phase): the footprint \(footprint) B passed the budget \(budget) B "
                        + "over \(footprintStart) B")
            }
            guard swap <= swapBefore + (512 << 20) else {
                throw Qwen4ModelFixture.Failure(
                    "native chain stopped \(phase): swap in use grew from \(swapBefore) B to \(swap) B")
            }
        }

        let plan = try Qwen4StatedRun.plan(for: stated, container: container)
        guard let residency = stated.rung.residency else {
            throw Qwen4ModelFixture.Failure("rung \(stated.rung.rawValue) is not one this runner takes")
        }
        var options = stated.options
        options.residency = residency
        options.streamSchedule = plan.streamSchedule
        options.heldExpertsPerLayer = plan.heldExpertsPerLayer
        options.expertPoolSlots = plan.expertPoolSlots
        options.profile = .off
        MLX.GPU.set(cacheLimit: Int(stated.policy.mlxCacheBytes))
        MLX.Memory.clearCache()
        let model = try Qwen4Model(container: container, options: options)
        guard span.upperBound < model.plan.layers.count else {
            throw Qwen4ModelFixture.Failure("layer \(span.upperBound) of \(model.plan.layers.count)")
        }

        var state = try model.makeState()
        let first = try model.prefill(stated.promptTokenIDs, state: &state, passTokens: plan.passTokens)
        var starts = [Qwen4NativeLayer.MixerState]()
        for index in span { starts.append(try Qwen4NativeLayerArm.mixerState(state.layers[index], layer: index)) }
        var spanInput: MLXArray?
        model.layerTrace = { layer, input, _ in
            guard layer == span.lowerBound else { return }
            eval(input)
            spanInput = input
        }
        let position = state.position
        _ = try model.decode(first.greedyTokenID, state: &state)
        model.layerTrace = nil
        guard let input = spanInput else { throw Qwen4ModelFixture.Failure("the span's input was not traced") }

        // Every layer of the span, held.
        let footprintBefore = ProcessFootprint.current()?.footprintBytes ?? 0
        let g = model.gatedDeltaNetGeometry
        let ag = model.attentionGeometry
        let topK = model.config.expertsPerToken
        let behaviour = container.behaviour
        let eps = model.config.rmsNormEpsilon
        var weights = [Qwen4LayerWeights]()
        var experts = [Qwen4MoE.ExpertStacks]()
        for index in span {
            try autoreleasepool {
                let loaded = try model.loadLayer(model.plan.layers[index], mergeResident: true)
                // The PLE layer's addition is not part of the span.
                weights.append(Qwen4LayerWeights(
                    attentionMixer: loaded.attentionMixer, feedForwardMixer: loaded.feedForwardMixer,
                    mixer: loaded.mixer, router: loaded.router, shared: loaded.shared, ple: nil,
                    bytes: loaded.bytes))
                experts.append(try Qwen4ExpertStore.wholeStacks(
                    container: container, unit: Qwen4Manifest.layerUnit(index)))
            }
        }
        let footprintLoaded = ProcessFootprint.current()?.footprintBytes ?? 0
        try check("after the load")
        let kernels = try Qwen4NativeLayer.Kernels()
        let layers = try weights.indices.map { i in
            try Qwen4NativeLayer(
                weights: weights[i], experts: experts[i], geometry: g, attention: ag, topK: topK,
                behaviour: behaviour, eps: eps, kernels: kernels)
        }
        let chain = try Qwen4NativeChain(layers: layers)
        let footprintNative = ProcessFootprint.current()?.footprintBytes ?? 0
        try check("after the native layers")

        func mlxChain() throws -> MLXArray {
            var x = input
            var held = [MLXArray]()
            for i in weights.indices {
                let step = try Qwen4NativeLayer.mlxReference(
                    hidden: x, weights: weights[i], experts: experts[i], geometry: g, attention: ag,
                    state: starts[i], topK: topK, behaviour: behaviour, eps: eps, evaluate: false)
                x = step.output
                held += step.mixerState.arrays
            }
            eval([x] + held)
            return x
        }
        let mlxOutput = try mlxChain()
        try chain.setInput(hidden: input)
        for (i, start) in starts.enumerated() { try chain.setState(layer: i, start) }
        try chain.run()
        let nativeOutput = chain.outputHidden
        let output = Qwen4NativeLayerBench.compare(nativeOutput, mlxOutput, base: input)

        func top5(_ streams: MLXArray) throws -> [Int] {
            let mixer = try model.pinnedFinalMixer ?? model.loadFinalMixer()
            let mixed = try Qwen4GatedResidual.mix(
                streams, weights: mixer, convention: behaviour.normConvention, eps: eps
            ).mixed
            let logits = try model.headLogits(mixed).asType(.float32).reshaped([-1]).asArray(Float.self)
            return top(logits, 5)
        }
        let mlxTop5 = try top5(mlxOutput)
        let nativeTop5 = try top5(nativeOutput)
        let mlxTop1 = mlxTop5[0]
        let nativeTop1 = nativeTop5[0]
        print(
            "Qwen4 native chain \(span.lowerBound)-\(span.upperBound): output max abs \(output.maxAbs), rms "
                + "\(output.rmsError), relative to the change's spread \(output.relative); head top-5 MLX "
                + "\(mlxTop5), native \(nativeTop5); footprint before load \(footprintBefore) B, after MLX "
                + "load \(footprintLoaded) B, after the native layers \(footprintNative) B; native weights "
                + "\(layers.reduce(0) { $0 + $1.weightBytes }) B, bound \(layers.reduce(0) { $0 + $1.boundWeightBytes }) B, "
                + "copied \(layers.reduce(0) { $0 + $1.copiedWeightBytes }) B")

        let timing = try Qwen4NativeLayerBench.time(
            repetitions: configuration.repetitions, native: { try chain.run() }, mlx: { _ = try mlxChain() })
        func ms(_ values: [Double]) -> String {
            String(format: "%.3f (p10 %.3f, p90 %.3f)", values[0], values[1], values[2])
        }
        print(
            "Qwen4 native chain timing, ms median over \(timing.native.repetitions) and "
                + "\(timing.mlx.repetitions): native GPU \(ms(timing.native.gpuMilliseconds)), wall "
                + "\(ms(timing.native.wallMilliseconds)), \(timing.native.commandBuffers) buffers, "
                + "\(timing.native.dispatches) dispatches, \(timing.native.hostWaits) waits; MLX GPU busy "
                + "\(ms(timing.mlx.gpuMilliseconds)), wall \(ms(timing.mlx.wallMilliseconds)), "
                + "\(timing.mlx.commandBuffers) buffers, \(timing.mlx.dispatches) dispatches, "
                + "\(timing.mlx.hostWaits) waits")

        try check("after the timing")

        // The trace, outside the timed region. MLX's chain once more, keeping
        // every layer's input, output and routing.
        var mlxInputs = [MLXArray]()
        var mlxOutputs = [MLXArray]()
        var mlxExperts = [[Int]]()
        var mlxGaps = [Float]()
        var mlxGapSteps = [Int]()
        do {
            var x = input
            for i in weights.indices {
                mlxInputs.append(x)
                let step = try Qwen4NativeLayer.mlxReference(
                    hidden: x, weights: weights[i], experts: experts[i], geometry: g, attention: ag,
                    state: starts[i], topK: topK, behaviour: behaviour, eps: eps, evaluate: true)
                x = step.output
                mlxOutputs.append(step.output)
                mlxExperts.append(step.experts)
                mlxGaps.append(gap(step.scores.asType(.float32).reshaped([-1]).asArray(Float.self), k: topK))
                mlxGapSteps.append(step.boundaryGapSteps)
            }
        }
        let mlxTraceIdentical = Qwen4NativeLayerBench.compare(mlxOutputs[mlxOutputs.count - 1], mlxOutput).identical
        // The native chain from the same input and states: every layer's
        // output and routing.
        try chain.setInput(hidden: input)
        for (i, start) in starts.enumerated() { try chain.setState(layer: i, start) }
        try chain.run()
        let chainOutputs = layers.map { $0.outputHidden }
        let chainExperts = layers.map { $0.routedExperts }
        let chainGaps = layers.map { gap($0.routerProbabilities, k: topK) }
        // Each native layer alone on MLX's input to it. This writes over the
        // chain's streams, which were copied above.
        var aloneOutputs = [MLXArray]()
        var aloneExperts = [[Int]]()
        var aloneGaps = [Float]()
        for (i, layer) in layers.enumerated() {
            try layer.setHidden(mlxInputs[i])
            try layer.run()
            aloneOutputs.append(layer.outputHidden)
            aloneExperts.append(layer.routedExperts)
            aloneGaps.append(gap(layer.routerProbabilities, k: topK))
        }
        var trace = [LayerTrace]()
        for i in layers.indices {
            let propagated = Qwen4NativeLayerBench.compare(chainOutputs[i], mlxOutputs[i], base: input)
            let alone = Qwen4NativeLayerBench.compare(aloneOutputs[i], mlxOutputs[i], base: mlxInputs[i])
            let entry = LayerTrace(
                index: span.lowerBound + i, kind: layers[i].kind == .gatedDeltaNet ? "gatedDeltaNet" : "sparseAttention",
                propagated: propagated, teacherForced: alone,
                propagatedOverLayerSpread: alone.spread > 0 ? propagated.rmsError / alone.spread : 0,
                mlxExperts: mlxExperts[i], propagatedExperts: chainExperts[i], teacherForcedExperts: aloneExperts[i],
                propagatedSameSet: Set(chainExperts[i]) == Set(mlxExperts[i]),
                propagatedSameOrder: chainExperts[i] == mlxExperts[i],
                teacherForcedSameSet: Set(aloneExperts[i]) == Set(mlxExperts[i]),
                teacherForcedSameOrder: aloneExperts[i] == mlxExperts[i],
                mlxGap: mlxGaps[i], mlxGapSteps: mlxGapSteps[i], propagatedGap: chainGaps[i],
                teacherForcedGap: aloneGaps[i])
            trace.append(entry)
            let flag =
                (entry.propagatedSameSet ? "" : " PROPAGATED SET DIFFERS")
                + (entry.teacherForcedSameSet ? "" : " TEACHER-FORCED SET DIFFERS")
            print(
                "Qwen4 native chain trace layer \(entry.index) \(entry.kind): propagated relative "
                    + "\(propagated.relative) (max abs \(propagated.maxAbs), \(entry.propagatedOverLayerSpread) of the "
                    + "layer's spread); alone relative \(alone.relative) (max abs \(alone.maxAbs)); experts MLX "
                    + "\(entry.mlxExperts), chain \(entry.propagatedExperts), alone \(entry.teacherForcedExperts); "
                    + "gap MLX \(entry.mlxGap) (\(entry.mlxGapSteps) steps), chain \(entry.propagatedGap), alone "
                    + "\(entry.teacherForcedGap)\(flag)")
        }
        try check("after the trace")

        let record = Record(
            codeRevision: BuildInfo.gitRevision, machine: Qwen4NativeLayerBench.machine(),
            gpu: MTLCreateSystemDefaultDevice()?.name ?? "none",
            operatingSystem: ProcessInfo.processInfo.operatingSystemVersionString,
            containerPath: stated.containerDirectory.lastPathComponent, rung: stated.rung.rawValue,
            promptTokens: stated.promptTokenIDs.count, decodedTokenID: first.greedyTokenID,
            position: position, first: span.lowerBound, last: span.upperBound,
            gatedDeltaNetLayers: layers.filter { $0.kind == .gatedDeltaNet }.count,
            sparseAttentionLayers: layers.filter { $0.kind == .sparseAttention }.count,
            repetitionsPerBlock: configuration.repetitions, thermalStateBefore: thermalBefore,
            thermalStateAfter: Qwen4NativeLayerBench.thermal(), budgetBytes: budget,
            availableBytesBefore: available,
            availableBytesAfter: Qwen4NativeLayerBench.availableMemoryBytesByTheWorkflow(),
            freeAndInactiveBytesBefore: freeAndInactive, memoryFreePercentBefore: freePercentBefore,
            memoryFreePercentAfter: Qwen4NativeLayerBench.memoryFreePercent(),
            footprintAtStartBytes: footprintStart, swapUsedBytesBefore: swapBefore,
            swapUsedBytesAfter: Qwen4NativeLayerBench.swapUsedBytes(), spanTensorBytes: spanBytes,
            footprintBeforeLoadBytes: footprintBefore, footprintAfterMLXLoadBytes: footprintLoaded,
            footprintAfterNativeBytes: footprintNative,
            nativeWeightBytes: layers.reduce(0) { $0 + $1.weightBytes },
            nativeWeightBytesBound: layers.reduce(0) { $0 + $1.boundWeightBytes },
            nativeWeightBytesCopied: layers.reduce(0) { $0 + $1.copiedWeightBytes },
            nativeActivationBytes: layers.reduce(0) { $0 + $1.activationBytes }, output: output,
            mlxTop1: mlxTop1, nativeTop1: nativeTop1, mlxTop5: mlxTop5, nativeTop5: nativeTop5,
            mlxTraceIdentical: mlxTraceIdentical, trace: trace, native: timing.native, mlx: timing.mlx,
            nativeDispatchesPerStep: chain.dispatchCount,
            peakFootprintBytes: ProcessFootprint.current()?.peakFootprintBytes,
            mlxPeakBytes: MLX.GPU.peakMemory)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let json = try encoder.encode(record)
        if let directory = stated.outputDirectory?.appendingPathComponent("native-chain", isDirectory: true) {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try json.write(to: directory.appendingPathComponent("qwen4-native-chain.json"))
        }
        print(String(decoding: json, as: UTF8.self))
        print(
            "Qwen4 native chain record: code \(record.codeRevision), \(record.machine), \(record.gpu), "
                + "\(record.operatingSystem), thermal \(record.thermalStateBefore) then "
                + "\(record.thermalStateAfter), swap \(record.swapUsedBytesBefore) then \(record.swapUsedBytesAfter) B, "
                + "peak footprint \(record.peakFootprintBytes ?? 0) B")
        return record
    }
}

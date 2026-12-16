import Darwin
import Foundation
import MLX
import MLXBridge
import Metal
import StorageCore
import XCTest

@testable import MinirunRunners
@testable import ModelAdapters

/// One real Qwen4 decoder layer as ``Qwen4NativeLayer`` (eleven or thirteen
/// dispatches of fused Metal kernels in one command buffer) against MLX's
/// same layer, on a real token's input (task `qwen4-native-metal-pass-probe`,
/// condition 2).
///
/// A model at the stated run's rung prefills the stated prompt and decodes
/// its first answer token, and ``Qwen4Model/layerTrace`` keeps each named
/// layer's input streams and output streams, with the Gated DeltaNet state
/// or the sparse-attention cache the layer started from. Then, a layer at a time: its dense weights read
/// again and every routed expert of it stacked (``Qwen4ExpertStore/wholeStacks(container:unit:)``),
/// ``Qwen4NativeLayer/mlxReference(hidden:weights:experts:geometry:attention:state:topK:behaviour:eps:evaluate:)``
/// (the pass's code for the layer, every expert resident) and the native
/// layer on the same input. Correctness: the native output against MLX's,
/// and MLX's against the pass's own. Timing, after a warm-up: blocks of the
/// native layer and of MLX's alternating, first without the command
/// timeline (wall seconds; the native command buffer's GPU interval), then
/// with it (``MetalCommandTimeline``: MLX's GPU busy time, and both sides'
/// command buffers, dispatches and host waits a step).
///
/// Armed from `Qwen4StatedRunTests/testARealContainerRun` after its stated
/// run, with the stated run's variables and these:
///
/// | variable | meaning |
/// | --- | --- |
/// | `MINIRUN_QWEN4_NATIVE_LAYER` | the layers, comma-separated, not the PLE layer |
/// | `MINIRUN_QWEN4_NATIVE_LAYER_REPS` | repetitions of each side a block, default 100; three blocks without and three with the timeline |
///
/// Not with `MINIRUN_QWEN4_GPU_TIMELINE`, whose recording this would clear.
/// The record lands in `<MINIRUN_QWEN4_OUT>/native-layer/`.
enum Qwen4NativeLayerArm {
    struct Configuration {
        var layers: [Int]
        var repetitions: Int
    }

    static func load(_ environment: [String: String] = ProcessInfo.processInfo.environment) throws
        -> Configuration?
    {
        guard let text = environment["MINIRUN_QWEN4_NATIVE_LAYER"], !text.isEmpty else { return nil }
        let layers = text.split(separator: ",").map { Int($0) }
        guard !layers.isEmpty, layers.allSatisfy({ $0 != nil }) else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_NATIVE_LAYER '\(text)'")
        }
        let repetitions = Int(environment["MINIRUN_QWEN4_NATIVE_LAYER_REPS"] ?? "100") ?? -1
        guard repetitions >= 10 else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_NATIVE_LAYER_REPS must be at least 10")
        }
        return Configuration(layers: layers.map { $0! }, repetitions: repetitions)
    }

    typealias Comparison = Qwen4NativeLayerBench.Comparison
    typealias Side = Qwen4NativeLayerBench.Side

    struct Layer: Codable {
        let index: Int
        let kind: Qwen4NativeLayer.Kind
        let nativeExperts: [Int]
        let mlxExperts: [Int]
        let expertsSameSet: Bool
        let expertsSameOrder: Bool
        let routingWeightsMaxAbs: Float
        /// Native against MLX's same layer.
        let output: Comparison
        let attentionHalf: Comparison
        /// A Gated DeltaNet layer's states after the step.
        let recurrentState: Comparison?
        let convState: Comparison?
        /// A sparse-attention layer's key and value appended at the position.
        let appendedKey: Comparison?
        let appendedValue: Comparison?
        /// MLX's same layer against the pass's own output.
        let mlxAgainstPass: Comparison
        let nativeAgainstPass: Comparison
        let native: Side
        let mlx: Side
        /// Each native dispatch alone, in a command buffer of its own, the
        /// median GPU milliseconds (``Qwen4NativeLayer/profileDispatches()``).
        let nativeDispatchProfile: [String: Double]
        /// Bytes each dispatch reads (``Qwen4NativeLayer/dispatchReadBytes()``),
        /// keyed as ``nativeDispatchProfile``.
        let nativeDispatchReadBytes: [String: Int]
        /// What each dispatch adds inside one encoder, the median GPU
        /// milliseconds (``Qwen4NativeLayer/profileDispatchesInEncoder(repeats:)``),
        /// keyed as ``nativeDispatchProfile``.
        let nativeDispatchInEncoder: [String: Double]
        let nativeWeightBytes: Int
        let nativeWeightBytesBound: Int
        let nativeWeightBytesCopied: Int
    }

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
        let repetitionsPerBlock: Int
        let thermalStateBefore: String
        let thermalStateAfter: String
        let layers: [Layer]
        let peakFootprintBytes: UInt64?
        let mlxPeakBytes: Int
    }


    /// The state a layer of `state` starts its next step from.
    static func mixerState(_ layer: Qwen4ModelState.Layer, layer index: Int) throws -> Qwen4NativeLayer.MixerState {
        switch layer {
        case .gatedDeltaNet(let s?): return .gatedDeltaNet(s)
        case .sparseAttention(let cache): return .sparseAttention(cache)
        case .gatedDeltaNet(nil):
            throw Qwen4ModelFixture.Failure("layer \(index) has no Gated DeltaNet state")
        }
    }

    static func run(_ configuration: Configuration, stated: Qwen4StatedRun.Configuration) throws -> Record {
        guard !MetalCommandTimeline.isRecording else {
            throw Qwen4ModelFixture.Failure(
                "MINIRUN_QWEN4_NATIVE_LAYER does not run beside MINIRUN_QWEN4_GPU_TIMELINE")
        }
        let thermalBefore = Qwen4NativeLayerBench.thermal()
        let container = try Qwen4Container(directory: stated.containerDirectory)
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
        let wanted = Set(configuration.layers)
        for index in configuration.layers {
            guard index >= 0, index < model.plan.layers.count else {
                throw Qwen4ModelFixture.Failure("layer \(index) of \(model.plan.layers.count)")
            }
            let spec = model.plan.layers[index]
            guard !spec.hasPLE else {
                throw Qwen4ModelFixture.Failure("layer \(index) has the PLE layer, which the native layer does not cover")
            }
        }

        // A real token: the prompt's prefill, then its first answer token
        // decoded with the trace on.
        var state = try model.makeState()
        let first = try model.prefill(stated.promptTokenIDs, state: &state, passTokens: plan.passTokens)
        var before = [Int: Qwen4NativeLayer.MixerState]()
        for index in wanted { before[index] = try mixerState(state.layers[index], layer: index) }
        var captured = [Int: (input: MLXArray, output: MLXArray)]()
        model.layerTrace = { layer, input, output in
            guard wanted.contains(layer) else { return }
            eval(input, output)
            captured[layer] = (input, output)
        }
        let position = state.position
        _ = try model.decode(first.greedyTokenID, state: &state)
        model.layerTrace = nil

        var layers = [Layer]()
        for index in configuration.layers {
            try autoreleasepool {
                guard let pass = captured[index], let start = before[index] else {
                    throw Qwen4ModelFixture.Failure("layer \(index) was not traced")
                }
                let spec = model.plan.layers[index]
                let weights = try model.loadLayer(spec, mergeResident: true)
                let experts = try Qwen4ExpertStore.wholeStacks(
                    container: container, unit: Qwen4Manifest.layerUnit(index))
                let g = model.gatedDeltaNetGeometry
                let topK = model.config.expertsPerToken
                let behaviour = container.behaviour
                let eps = model.config.rmsNormEpsilon
                func reference() throws -> Qwen4NativeLayer.ReferenceStep {
                    try Qwen4NativeLayer.mlxReference(
                        hidden: pass.input, weights: weights, experts: experts, geometry: g,
                        attention: model.attentionGeometry, state: start, topK: topK,
                        behaviour: behaviour, eps: eps)
                }
                let mlxStep = try reference()
                let native = try Qwen4NativeLayer(
                    weights: weights, experts: experts, geometry: g, attention: model.attentionGeometry,
                    topK: topK, behaviour: behaviour, eps: eps)
                try native.setHidden(pass.input)
                switch start {
                case .gatedDeltaNet(let s): try native.setState(s)
                case .sparseAttention(let cache): try native.setCache(cache)
                }
                try native.run()
                let nativeExperts = native.routedExperts
                let output = Qwen4NativeLayerBench.compare(native.outputHidden, mlxStep.output, base: pass.input)
                let attentionHalf = Qwen4NativeLayerBench.compare(
                    native.attentionHalfHidden, mlxStep.attentionHalf, base: pass.input)
                var recurrent: Comparison?
                var conv: Comparison?
                var appendedKey: Comparison?
                var appendedValue: Comparison?
                switch mlxStep.mixerState {
                case .gatedDeltaNet(let after):
                    recurrent = Qwen4NativeLayerBench.compare(native.outputState.recurrent, after.recurrent)
                    conv = Qwen4NativeLayerBench.compare(native.outputState.convInputs, after.convInputs)
                case .sparseAttention(let after):
                    appendedKey = Qwen4NativeLayerBench.compare(native.appendedKey, after.keys![native.position])
                    appendedValue = Qwen4NativeLayerBench.compare(native.appendedValue, after.values![native.position])
                }
                let routingWeights = Qwen4NativeLayerBench.compare(
                    MLXArray(native.routingWeights), mlxStep.weights.asType(.float32))
                let mlxAgainstPass = Qwen4NativeLayerBench.compare(mlxStep.output, pass.output, base: pass.input)
                let nativeAgainstPass = Qwen4NativeLayerBench.compare(native.outputHidden, pass.output, base: pass.input)

                let timing = try Qwen4NativeLayerBench.time(
                    repetitions: configuration.repetitions, native: { try native.run() },
                    mlx: { _ = try reference() })
                var profiles = [[Double]]()
                for _ in 0..<50 { profiles.append(try native.profileDispatches()) }
                var inEncoder = [[Double]]()
                for _ in 0..<5 { inEncoder.append(try native.profileDispatchesInEncoder()) }
                var profile = [String: Double]()
                var readBytes = [String: Int]()
                var within = [String: Double]()
                let bytes = native.dispatchReadBytes()
                for (slot, name) in native.dispatchNames.enumerated() {
                    profile["\(slot) \(name)"] = Qwen4NativeLayerBench.percentiles(profiles.map { $0[slot] })[0]
                    readBytes["\(slot) \(name)"] = bytes[slot]
                    within["\(slot) \(name)"] = Qwen4NativeLayerBench.percentiles(inEncoder.map { $0[slot] })[0]
                }
                let timed = Layer(
                    index: index, kind: native.kind, nativeExperts: nativeExperts, mlxExperts: mlxStep.experts,
                    expertsSameSet: Set(nativeExperts) == Set(mlxStep.experts),
                    expertsSameOrder: nativeExperts == mlxStep.experts,
                    routingWeightsMaxAbs: routingWeights.maxAbs, output: output,
                    attentionHalf: attentionHalf, recurrentState: recurrent, convState: conv,
                    appendedKey: appendedKey, appendedValue: appendedValue,
                    mlxAgainstPass: mlxAgainstPass, nativeAgainstPass: nativeAgainstPass,
                    native: timing.native, mlx: timing.mlx, nativeDispatchProfile: profile,
                    nativeDispatchReadBytes: readBytes, nativeDispatchInEncoder: within,
                    nativeWeightBytes: native.weightBytes, nativeWeightBytesBound: native.boundWeightBytes,
                    nativeWeightBytesCopied: native.copiedWeightBytes)
                func ms(_ values: [Double]) -> String {
                    String(format: "%.3f (p10 %.3f, p90 %.3f)", values[0], values[1], values[2])
                }
                print(
                    "Qwen4 native layer \(index): experts native \(nativeExperts) MLX \(mlxStep.experts) "
                        + "(same set \(timed.expertsSameSet), same order \(timed.expertsSameOrder)); output "
                        + "max abs \(timed.output.maxAbs), rms \(timed.output.rmsError), relative to the "
                        + "change's spread \(timed.output.relative); recurrent state relative "
                        + "\(timed.recurrentState.map { "\($0.relative)" } ?? "none"); appended key relative "
                        + "\(timed.appendedKey.map { "\($0.relative)" } ?? "none"), value relative "
                        + "\(timed.appendedValue.map { "\($0.relative)" } ?? "none"); routing weights max abs "
                        + "\(timed.routingWeightsMaxAbs); "
                        + "MLX against the pass identical \(timed.mlxAgainstPass.identical) (max abs "
                        + "\(timed.mlxAgainstPass.maxAbs))")
                print(
                    "Qwen4 native layer \(index) timing, ms median over \(timed.native.repetitions) and "
                        + "\(timed.mlx.repetitions): native GPU \(ms(timed.native.gpuMilliseconds)), wall "
                        + "\(ms(timed.native.wallMilliseconds)), \(timed.native.commandBuffers) buffers, "
                        + "\(timed.native.dispatches) dispatches, \(timed.native.hostWaits) waits; MLX GPU busy "
                        + "\(ms(timed.mlx.gpuMilliseconds)), wall \(ms(timed.mlx.wallMilliseconds)), "
                        + "\(timed.mlx.commandBuffers) buffers, \(timed.mlx.dispatches) dispatches, "
                        + "\(timed.mlx.hostWaits) waits")
                print(
                    "Qwen4 native layer \(index) dispatch profile, ms alone, bytes read, GB/s, ms in one encoder: "
                        + native.dispatchNames.enumerated().map { slot, name in
                            let ms = profile["\(slot) \(name)"] ?? 0
                            return "\(slot) \(name) " + String(format: "%.4f", ms) + " \(bytes[slot]) "
                                + String(format: "%.1f", Double(bytes[slot]) / (ms * 1e6)) + " "
                                + String(format: "%.4f", within["\(slot) \(name)"] ?? 0)
                        }.joined(separator: "; "))
                layers.append(timed)
            }
        }
        let record = Record(
            codeRevision: BuildInfo.gitRevision, machine: Qwen4NativeLayerBench.machine(),
            gpu: MTLCreateSystemDefaultDevice()?.name ?? "none",
            operatingSystem: ProcessInfo.processInfo.operatingSystemVersionString,
            containerPath: stated.containerDirectory.lastPathComponent, rung: stated.rung.rawValue,
            promptTokens: stated.promptTokenIDs.count, decodedTokenID: first.greedyTokenID,
            position: position, repetitionsPerBlock: configuration.repetitions,
            thermalStateBefore: thermalBefore, thermalStateAfter: Qwen4NativeLayerBench.thermal(), layers: layers,
            peakFootprintBytes: ProcessFootprint.current()?.peakFootprintBytes,
            mlxPeakBytes: MLX.GPU.peakMemory)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let json = try encoder.encode(record)
        if let directory = stated.outputDirectory?.appendingPathComponent("native-layer", isDirectory: true) {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try json.write(to: directory.appendingPathComponent("qwen4-native-layer.json"))
        }
        print(String(decoding: json, as: UTF8.self))
        print(
            "Qwen4 native layer record: code \(record.codeRevision), \(record.machine), \(record.gpu), "
                + "\(record.operatingSystem), thermal \(record.thermalStateBefore) then "
                + "\(record.thermalStateAfter), peak footprint \(record.peakFootprintBytes ?? 0) B")
        return record
    }
}

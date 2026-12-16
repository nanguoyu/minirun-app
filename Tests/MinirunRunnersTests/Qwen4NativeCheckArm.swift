import Darwin
import Foundation
import MLX
import MLXBridge
import Metal
import StorageCore
import XCTest

@testable import MinirunRunners
@testable import ModelAdapters

/// Each native operator against a float64 reference of the same operator,
/// with MLX's operator held to the same reference, over a whole stated run
/// with real weights: checks 1 and 2 of "A bug or rounding" in
/// `docs/measurement-discipline.md` (`qwen4-native-pass`, rework round 1).
///
/// A model of its own at the stated run's rung and held width decodes the
/// stated prompt with the native pass, each step fed the expected id. After
/// every decode step, for every layer, each stage is recomputed from the
/// native layer's own input to that stage, as the pass's traced walk keeps
/// them (``Qwen4NativePass/Trace/capture``: the layers share their buffers):
///
/// | stage | input | native output |
/// | --- | --- | --- |
/// | attention mixer | the layer's input streams | `mixedA` |
/// | attention half | `mixedA`, the streams, the state the step started from | `hiddenMid`, and the state the step carried |
/// | MLP mixer | `hiddenMid` | `mixedF` |
/// | router | `mixedF` | the logits and the routed set |
/// | MLP half | `mixedF`, `hiddenMid`, the native's routed ids | the layer's output |
///
/// Four computations of each stage are held to the float64 reference
/// (`Qwen4Float64Reference`, the rule written apart, weights dequantised
/// exactly): the native kernels; the same kernels built for float32
/// activations and accumulations (`Q4N_F32`, the weights dequantised as
/// before), on the same inputs, its MLP half from the native's own attention
/// half; MLX's operator, BF16 on the GPU; and MLX's operator code on the CPU
/// in float32, which also checks the float64 reference. The routed experts'
/// weights of the references and of MLX's operator come from a streaming
/// expert store of the check's own that reads the container with digests
/// verified, not from the held pool the native layers read, so a wrong slot
/// shows as an error of the MLP half. The sparse-attention reference attends
/// over the cache the step started from plus its own key, at the state's
/// position, so a wrong cache position, a wrong block of the cache or a wrong
/// RoPE angle shows too.
///
/// The pass writes the PLE layer's input over the output of the layer before
/// it, so that layer's MLP half is compared with the PLE addition (MLX's,
/// from the PLE state the step started from) added to each side; the float32
/// build runs apart from the pass and is compared without it.
///
/// Each error: the RMS of the difference over the RMS of the reference
/// (`relative`); the largest difference; and, over groups (streams of the
/// hidden, heads of the attention, value heads of the recurrent state), the
/// worst group's RMS difference over the median group's, so an error held in
/// one head, stream or slot stands out. Every step also records the native
/// and MLX heads' best two ids, the expert reads, each build's experts either
/// side of the router's cut, each pass's own routed sets and boundary gaps,
/// and MLX's pass on its own teacher-forced state beside the native's: the
/// last layer's output of the two against each other, to show how the two
/// engines' states drift.
///
/// | variable | meaning |
/// | --- | --- |
/// | `MINIRUN_QWEN4_NATIVE_CHECK` | `1`; needs `MINIRUN_QWEN4_EXPECTED_IDS` |
///
/// Memory: the stated plan with the native pass priced, plus the check's own
/// streaming store (48 tiles, sixteen experts), one layer's float32 weights, one dense float64
/// matrix and one float32 build of a layer at a time.
/// The arm refuses to load when the budget plus 4 GB is more than the memory
/// available by the workflow's measure, and stops when the process has grown
/// past the budget plus 2 GB since the arm began or the swap in use has
/// grown by more than 512 MB. The record lands in
/// `<MINIRUN_QWEN4_OUT>/native-check/`.
enum Qwen4NativeCheckArm {
    static let headroom: UInt64 = 4 << 30
    static let checkBytes: UInt64 = 2 << 30

    static func enabled(_ environment: [String: String] = ProcessInfo.processInfo.environment) -> Bool {
        environment["MINIRUN_QWEN4_NATIVE_CHECK"] == "1"
    }

    struct Error: Codable {
        /// RMS of the difference over the RMS of the reference.
        let relative: Double
        let maxAbs: Double
        let referenceRMS: Double
        let groups: Int
        let worstGroup: Int
        /// The worst group's RMS difference over the median group's.
        let worstOverMedianGroup: Double

        /// Not compared (a routed set off the reference's).
        static let none = Error(
            relative: .nan, maxAbs: .nan, referenceRMS: .nan, groups: 0, worstGroup: 0, worstOverMedianGroup: .nan)
    }

    /// One stage, each computation against the float64 reference: the
    /// native kernels (BF16), MLX's operator (BF16 on the GPU), the same
    /// native kernels built for float32 activations, and MLX's operator code
    /// on the CPU in float32.
    struct Pair: Codable {
        let native: Error
        let mlx: Error
        var nativeFloat32: Error? = nil
        var cpuFloat32: Error? = nil
    }

    /// The `k`-th and `(k + 1)`-th expert of a router's logits.
    struct Boundary: Codable {
        let eighth: Int
        let ninth: Int
        let eighthLogit: Double
        let ninthLogit: Double
    }

    struct Layer: Codable {
        let layer: Int
        let kind: String
        let attentionMixer: Pair
        let attentionHalf: Pair
        /// Gated DeltaNet: the recurrent state the step carried, per value
        /// head; the convolution inputs it carried (exact, a shift and the
        /// new row). Sparse attention: the key and value written at the
        /// position, the cache's length after the step, the positions below
        /// unchanged.
        let recurrentState: Pair?
        let convolutionInputsDiffering: Int?
        let appendedKey: Pair?
        let appendedValue: Pair?
        let appendedRawIndexKey: Pair?
        let cacheLength: Int?
        let earlierPositionsChanged: Int?
        /// Elements of the key and value the native step wrote that differ
        /// from the row the carried cache holds at the position.
        let nativeCacheRowsDiffering: Int?
        let mlpMixer: Pair
        let routerLogits: Pair
        /// The native set (and the float32 build's) against the float64
        /// reference's top `k`, and the reference's margin between its
        /// `k`-th and `(k + 1)`-th logit.
        let routedSetEqualsReference: Bool
        let float32RoutedSetEqualsReference: Bool
        let referenceRouterGap: Double
        /// The experts either side of the cut, each build's logits on the
        /// native's input to the router.
        let referenceBoundary: Boundary
        let nativeBoundary: Boundary
        let float32Boundary: Boundary
        let mlxOnNativeInputBoundary: Boundary
        /// Nil when the native set is not the reference's (the half is then
        /// not compared).
        let mlpHalf: Pair?
        /// The native's routing weights against the reference's, and the
        /// float32 build's.
        let routingWeights: Error?
        let float32RoutingWeights: Error?
        /// Held: of the native's slots, those that are not the pool's slot
        /// of their expert after the step; of the routed experts, those
        /// whose rows in the slab differ from the rows read apart; the
        /// reference half on the slab's rows at the native's slots, against
        /// the reference half; the native half against it.
        let slotsOffThePool: Int?
        let heldExpertsDiffering: Int?
        let referenceOnSlabAgainstReference: Error?
        let nativeAgainstReferenceOnSlab: Error?
    }

    struct Head: Codable {
        let top1: Int
        let top2: Int
        let margin: Float
    }

    struct Step: Codable {
        let step: Int
        let position: Int
        let inputTokenID: Int
        let layers: [Layer]
        let nativeHead: Head
        let mlxHead: Head
        /// The native pass's last layer output against MLX's pass on its own
        /// teacher-forced state, relative RMS.
        let lastLayerNativeAgainstMLX: Double
        let missedExperts: Int?
        let expertBundleReads: Int?
        /// Each pass's own routed set and its boundary gap (BF16 steps of
        /// the router's probabilities), every layer.
        let nativeRouting: [[Int]]
        let nativeGapSteps: [Int]
        let mlxRouting: [[Int]]
        let mlxGapSteps: [Int]
        /// Layers whose routed sets the two passes chose differently.
        let layersRoutedApart: [Int]
    }

    struct Summary: Codable {
        let stage: String
        let comparisons: Int
        let nativeMedianRelative: Double
        let nativeMaxRelative: Double
        let mlxMedianRelative: Double
        let mlxMaxRelative: Double
        /// Of the native's errors, the largest over MLX's on the same input.
        let worstNativeOverMLX: Double
        let worstNativeGroupOverMedian: Double
        let worstMLXGroupOverMedian: Double
        let nativeFloat32MedianRelative: Double
        let nativeFloat32MaxRelative: Double
        let cpuFloat32MedianRelative: Double
        let cpuFloat32MaxRelative: Double
    }

    /// One stage of one layer over every step: the largest relative error
    /// of each computation.
    struct LayerStage: Codable {
        let layer: Int
        let stage: String
        let comparisons: Int
        let nativeMax: Double
        let nativeFloat32Max: Double
        let mlxMax: Double
        let cpuFloat32Max: Double
    }

    struct Record: Codable {
        let codeRevision: String
        let machine: String
        let gpu: String
        let operatingSystem: String
        let containerPath: String
        let rung: String
        let heldExpertsPerLayer: Int
        let expectedTokenIDs: [Int]
        let thermalStateBefore: String
        let thermalStateAfter: String
        let budgetBytes: UInt64
        let availableBytesBefore: UInt64
        let swapUsedBytesBefore: UInt64
        let swapUsedBytesAfter: UInt64
        let summary: [Summary]
        let layerStages: [LayerStage]
        let routedSetsOffReference: Int
        let mlpHalvesNotCompared: Int
        let steps: [Step]
        let peakFootprintBytes: UInt64?
    }

    // MARK: - Errors

    /// On the CPU: the GPU has no float64.
    static func host(_ a: MLXArray) -> [Double] {
        onCPU { a.asType(.float64).reshaped([-1]).asArray(Double.self) }
    }

    static func error(_ out: MLXArray, _ reference: MLXArray, groups: Int) -> Error {
        let o = host(out)
        let r = host(reference)
        precondition(o.count == r.count && groups > 0 && o.count % groups == 0, "\(o.count) against \(r.count)")
        var sum = 0.0
        var refSum = 0.0
        var maxAbs = 0.0
        let width = o.count / groups
        var groupRMS = [Double](repeating: 0, count: groups)
        for i in o.indices {
            let d = o[i] - r[i]
            sum += d * d
            refSum += r[i] * r[i]
            maxAbs = Swift.max(maxAbs, abs(d))
            groupRMS[i / width] += d * d
        }
        groupRMS = groupRMS.map { ($0 / Double(width)).squareRoot() }
        let refRMS = (refSum / Double(r.count)).squareRoot()
        let rms = (sum / Double(o.count)).squareRoot()
        let sorted = groupRMS.sorted()
        let median = sorted[sorted.count / 2]
        let worst = groupRMS.indices.max { groupRMS[$0] < groupRMS[$1] } ?? 0
        return Error(
            relative: refRMS > 0 ? rms / refRMS : rms, maxAbs: maxAbs, referenceRMS: refRMS, groups: groups,
            worstGroup: worst,
            worstOverMedianGroup: median > 0 ? groupRMS[worst] / median : (groupRMS[worst] > 0 ? .infinity : 1))
    }

    static func head(_ logits: [Float]) -> Head {
        let h = Qwen4NativeTraceArm.head(logits)
        return Head(top1: h.top1, top2: h.top2, margin: h.margin)
    }

    /// `body` on the CPU, its arrays evaluated there.
    static func onCPU<R>(_ body: () throws -> R) rethrows -> R {
        try Device.withDefaultDevice(.cpu) {
            precondition(!Qwen4MetalKernels.usesMetal(.default), "the reference must not reach Metal")
            return try body()
        }
    }

    static func wide(_ a: MLXArray) -> MLXArray {
        let w = a.asType(.float32)
        eval(w)
        return w
    }

    // MARK: - One layer

    /// The float32 build of a layer's kernels on the native layer's own
    /// inputs, stage by stage: each mixer from the native's input to it (the
    /// layer's input, then the native's attention half), and the mixer's
    /// consumers (the attention, the router) from the native's BF16 mixer
    /// output, written over the build's own, so each stage of the two builds
    /// reads the same input and the float64 reference serves both.
    struct Float32Stages {
        let mixedA: MLXArray
        let middle: MLXArray
        let state: Qwen4GatedDeltaNet.State?
        let key: MLXArray?
        let value: MLXArray?
        let rawKey: MLXArray?
        let mixedF: MLXArray
        let logits: MLXArray
        let ids: [Int]
        let weights: [Float]
        /// Nil when its routed set is not the native's.
        let output: MLXArray?
    }

    static func float32Stages(
        _ f: Qwen4NativeLayer, native: Qwen4NativeLayer, x: MLXArray, middle: MLXArray,
        nativeMixedA: MLXArray, nativeMixedF: MLXArray,
        start: Qwen4NativeLayer.MixerState, slab: Qwen4MoE.ExpertStacks?
    ) throws -> Float32Stages {
        let s = f.shape
        let count = f.dispatchCount
        // The MLP half: its mixer's three dispatches, the router, the top k,
        // the routed gate and up, the down and update.
        let mlpStart = count - 7
        let back = count - Qwen4NativeLayer.backDispatches
        precondition(
            f.dispatchNames[mlpStart] == "MLP stream norms" && f.dispatchNames[mlpStart + 3].hasPrefix("router")
                && ["Gated DeltaNet in", "QSA in"].contains(f.dispatchNames[3]), "\(f.dispatchNames)")
        func run(_ range: Range<Int>) throws {
            try Qwen4NativeLayer.run(on: f.queue) { buffer in
                for index in range { try f.encode(into: buffer, only: index) }
            }
        }
        try f.setHidden(x)
        switch start {
        case .gatedDeltaNet(let state): try f.setState(state)
        case .sparseAttention(let cache): try f.setCache(cache)
        }
        // Each mixer is its first three dispatches.
        try run(0..<3)
        let mixedA = Qwen4NativeLayer.array(f.mixedA, [1, s.hidden], .float32) + 0
        eval(mixedA)
        Qwen4NativeLayer.copy(nativeMixedA.asType(.float32), into: Qwen4NativeLayer.Ref(f.mixedA))
        try run(3..<mlpStart)
        let half = f.attentionHalfHidden
        var state: Qwen4GatedDeltaNet.State?
        var key: MLXArray?
        var value: MLXArray?
        var raw: MLXArray?
        if f.kind == .gatedDeltaNet {
            state = f.outputState
        } else {
            key = f.appendedKey
            value = f.appendedValue
            raw = f.appendedRawKey
        }
        eval([mixedA, half] + (state.map { [$0.convInputs, $0.recurrent] } ?? []) + [key, value, raw].compactMap { $0 })
        // Copies: the buffers are written again below.
        let stage1 = (mixedA: mixedA + 0, half: half + 0)
        eval(stage1.mixedA, stage1.half)
        Qwen4NativeLayer.copy(middle.asType(.float32), into: Qwen4NativeLayer.Ref(f.hiddenMid))
        try run(mlpStart..<(mlpStart + 3))
        let mixedF = Qwen4NativeLayer.array(f.mixedF, [1, s.hidden], .float32) + 0
        eval(mixedF)
        Qwen4NativeLayer.copy(nativeMixedF.asType(.float32), into: Qwen4NativeLayer.Ref(f.mixedF))
        try run((mlpStart + 3)..<back)
        let logits = Qwen4NativeLayer.array(f.logits, [1, s.experts], .float32) + 0
        eval(logits)
        let ids = f.routedExperts
        let weights = f.routingWeights
        var output: MLXArray?
        let nativeIDs = native.routedExperts
        if Set(ids) == Set(nativeIDs) {
            if let slab {
                let pointer = native.slots.contents.bindMemory(to: Int32.self, capacity: s.topK)
                let slotOf = Dictionary(uniqueKeysWithValues: zip(nativeIDs, (0..<s.topK).map { pointer[$0] }))
                try f.bindExperts(slab)
                f.setSlots(ids.map { slotOf[$0]! })
            } else {
                try f.bindExperts(nil)
            }
            try run(back..<count)
            let out = f.outputHidden + 0
            eval(out)
            output = out
        }
        return Float32Stages(
            mixedA: stage1.mixedA, middle: stage1.half, state: state, key: key, value: value, rawKey: raw,
            mixedF: mixedF, logits: logits, ids: ids, weights: weights, output: output)
    }

    /// The `k`-th and `(k + 1)`-th of `logits` by descending value, ties to
    /// the lower id.
    static func boundary(_ logits: [Double], topK: Int) -> Boundary {
        let order = logits.indices.sorted { logits[$0] > logits[$1] || (logits[$0] == logits[$1] && $0 < $1) }
        let a = order[topK - 1]
        let b = order[topK]
        return Boundary(eighth: a, ninth: b, eighthLogit: logits[a], ninthLogit: logits[b])
    }

    /// The stages of one layer after a native step. `before` is the
    /// layer's state the step started from (copied before the step),
    /// `after` the state the step carried; `captured` the layer's input,
    /// attention half and mixed inputs the traced step kept, `output` its
    /// output as the next layer read it (the PLE addition included before
    /// the PLE layer).
    static func check(
        layer index: Int, native: Qwen4NativeLayer, captured: Qwen4NativePass.Capture, output: MLXArray,
        float32 f: Qwen4NativeLayer, weights: Qwen4LayerWeights,
        before: Qwen4ModelState.Layer, beforeWide: (conv: MLXArray, recurrent: MLXArray)?,
        after: Qwen4ModelState.Layer, position: Int, store: Qwen4ExpertStore, model: Qwen4Model,
        behaviour: Qwen4ArtifactBehaviour, eps: Float, addsPLE: ((MLXArray) throws -> MLXArray)?
    ) throws -> (Layer, setOff: Bool, halfSkipped: Bool) {
        typealias R = Qwen4Float64Reference
        let s = native.shape
        let width = s.streams * s.hidden
        let convention = behaviour.normConvention
        let offsetOne = convention == .offsetOne
        let x = captured.input.reshaped([1, width])
        let mixedA = captured.mixedA.reshaped([1, s.hidden])
        let middle = captured.middle.reshaped([1, width])
        let mixedF = captured.mixedF.reshaped([1, s.hidden])
        let output = output.reshaped([1, width])
        let logits = Qwen4NativeLayer.array(native.logits, [1, s.experts], .bfloat16)
        let ids = native.routedExperts
        eval(x, mixedA, middle, mixedF, output, logits)
        let xw = wide(x)
        let aw = wide(mixedA)
        let mw = wide(middle)
        let fw = wide(mixedF)
        let x64 = onCPU { () -> MLXArray in let a = R.f64(x); eval(a); return a }
        let a64 = onCPU { () -> MLXArray in let a = R.f64(mixedA); eval(a); return a }
        let m64 = onCPU { () -> MLXArray in let a = R.f64(middle); eval(a); return a }
        let f64 = onCPU { () -> MLXArray in let a = R.f64(mixedF); eval(a); return a }

        // The float32 build of the kernels, from the state the step started
        // from (as copied before the step).
        let start: Qwen4NativeLayer.MixerState
        switch before {
        case .gatedDeltaNet(let state):
            let g = s.gatedDeltaNet
            let startState = state ?? Qwen4GatedDeltaNet.State.zero(geometry: g, dtype: .bfloat16)
            start = .gatedDeltaNet(
                Qwen4GatedDeltaNet.State(
                    convInputs: (beforeWide?.conv ?? wide(startState.convInputs)).asType(.bfloat16),
                    recurrent: beforeWide?.recurrent ?? wide(startState.recurrent),
                    positions: startState.positions))
        case .sparseAttention(let cache):
            start = .sparseAttention(cache)
        }
        let slab = try model.experts.nativeStacks(unit: Qwen4Manifest.layerUnit(index))
        let f32 = try float32Stages(
            f, native: native, x: x, middle: middle, nativeMixedA: mixedA, nativeMixedF: mixedF, start: start,
            slab: slab.flatMap { $0.resident ? nil : $0.stacks })

        // Attention mixer.
        let mix64 = try onCPU { () -> (mixed: MLXArray, inject: MLXArray) in
            R.mix(x64, weights: weights.attentionMixer, offsetOne: offsetOne, eps: eps)
        }
        let mixRef = try onCPU { try Qwen4GatedResidual.mix(xw, weights: weights.attentionMixer, convention: convention, eps: eps) }
        let mixMLX = try Qwen4GatedResidual.mix(x, weights: weights.attentionMixer, convention: convention, eps: eps)
        eval(mixRef.mixed, mixRef.inject!, mixMLX.mixed, mixMLX.inject!)
        let attentionMixer = Pair(
            native: error(mixedA, mix64.mixed, groups: 1), mlx: error(mixMLX.mixed, mix64.mixed, groups: 1),
            nativeFloat32: error(f32.mixedA, mix64.mixed, groups: 1),
            cpuFloat32: error(mixRef.mixed, mix64.mixed, groups: 1))

        // Attention half and the state carried.
        var recurrentState: Pair?
        var convDiffering: Int?
        var appendedKey: Pair?
        var appendedValue: Pair?
        var appendedRawIndexKey: Pair?
        var cacheLength: Int?
        var earlierChanged: Int?
        var mirrorDiffering: Int?
        let halfRef: MLXArray
        let half64: MLXArray
        let halfMLX: MLXArray
        switch (weights.mixer, before, after) {
        case (.gatedDeltaNet(let gdn), .gatedDeltaNet(let start), .gatedDeltaNet(let carried?)):
            let g = s.gatedDeltaNet
            let startState = start ?? Qwen4GatedDeltaNet.State.zero(geometry: g, dtype: .bfloat16)
            let wideState = Qwen4GatedDeltaNet.State(
                convInputs: beforeWide?.conv ?? wide(startState.convInputs),
                recurrent: beforeWide?.recurrent ?? wide(startState.recurrent), positions: startState.positions)
            let step64 = onCPU { () -> (R.GatedDeltaNetStep, MLXArray) in
                let step = R.gatedDeltaNet(
                    a64, weights: gdn, geometry: g, conv: R.f64(wideState.convInputs),
                    recurrent: R.f64(wideState.recurrent))
                return (step, R.update(residual: x64, branch: step.output, inject: mix64.inject))
            }
            half64 = step64.1
            let ref = try onCPU { () -> (MLXArray, Qwen4GatedDeltaNet.State) in
                let step = try Qwen4GatedDeltaNet.decode(aw, weights: gdn, geometry: g, state: wideState)
                let half = try Qwen4GatedResidual.update(residual: xw, branch: step.output, inject: mixRef.inject!)
                eval(half, step.state.recurrent, step.state.convInputs)
                return (half, step.state)
            }
            let mlxStart = Qwen4GatedDeltaNet.State(
                convInputs: (beforeWide?.conv ?? wide(startState.convInputs)).asType(.bfloat16),
                recurrent: beforeWide?.recurrent ?? wide(startState.recurrent), positions: startState.positions)
            let mlxStep = try Qwen4GatedDeltaNet.decode(mixedA, weights: gdn, geometry: g, state: mlxStart)
            halfMLX = try Qwen4GatedResidual.update(residual: x, branch: mlxStep.output, inject: mixMLX.inject!)
            eval(halfMLX, mlxStep.state.recurrent)
            halfRef = ref.0
            let state64 = step64.0.recurrent
            recurrentState = Pair(
                native: error(carried.recurrent, state64, groups: g.valueHeads),
                mlx: error(mlxStep.state.recurrent, state64, groups: g.valueHeads),
                nativeFloat32: f32.state.map { error($0.recurrent, state64, groups: g.valueHeads) },
                cpuFloat32: error(ref.1.recurrent, state64, groups: g.valueHeads))
            // The convolution inputs are a shift of the old rows and the new
            // projection row; the reference's row is float32, so compare the
            // shifted rows exactly and the new row as an error.
            let k = g.convKernel - 1
            let carriedConv = host(carried.convInputs)
            let refConv = host(ref.1.convInputs.asType(.bfloat16))
            let shifted = (k - 1) * g.convChannels
            convDiffering = zip(carriedConv.prefix(shifted), refConv.prefix(shifted)).filter { $0 != $1 }.count
            if carried.positions != startState.positions + 1 {
                throw Qwen4ModelFixture.Failure(
                    "layer \(index) carried positions \(carried.positions) from \(startState.positions)")
            }
        case (.sparseAttention(let w), .sparseAttention(let startCache), .sparseAttention(let carried)):
            guard let ag = s.sparseAttention else { throw Qwen4ModelFixture.Failure("layer \(index) has no geometry") }
            guard startCache.length == position else {
                throw Qwen4ModelFixture.Failure("layer \(index)'s cache holds \(startCache.length) at \(position)")
            }
            let step64 = onCPU { () -> (R.SparseAttentionStep, MLXArray) in
                let earlierKeys = position > 0 ? R.f64(startCache.float32Keys(0..<position)) : nil
                let earlierValues = position > 0 ? R.f64(startCache.float32Values(0..<position)) : nil
                let step = R.sparseAttention(
                    a64, position: position, earlierKeys: earlierKeys, earlierValues: earlierValues, weights: w,
                    geometry: ag)
                return (step, R.update(residual: x64, branch: step.output, inject: mix64.inject))
            }
            half64 = step64.1
            let rotary = Qwen4SparseAttentionRotary(geometry: ag)
            let ref = try onCPU { () -> (half: MLXArray, keys: MLXArray, values: MLXArray, raw: MLXArray) in
                let p = Qwen4SparseAttention.project(aw, positions: [position], ag, w, rotary)
                let perKV = ag.heads / ag.keyValueHeads
                let keys = concatenated([startCache.float32Keys(0..<position), p.keys.asType(.float32)], axis: 0)
                let values = concatenated([startCache.float32Values(0..<position), p.values.asType(.float32)], axis: 0)
                let q = p.queries.asType(.float32).reshaped([ag.keyValueHeads, perKV, ag.headDimension])
                let scores = matmul(q, keys.transposed(1, 2, 0)) * ag.softmaxScale
                let probabilities = softmax(scores, axis: -1, precise: true)
                let o = matmul(probabilities, values.transposed(1, 0, 2)).reshaped([1, ag.heads * ag.headDimension])
                let gated = o * sigmoid(p.gate.asType(.float32))
                let branch = affineMM(gated, w.output)
                let half = try Qwen4GatedResidual.update(residual: xw, branch: branch, inject: mixRef.inject!)
                let raw = p.rawKeys.asType(.float32)
                eval(half, p.keys, p.values, raw)
                return (half, p.keys.asType(.float32), p.values.asType(.float32), raw)
            }
            var mlxCache = startCache
            let mlxResult = try Qwen4SparseAttention.decode(hidden: mixedA, geometry: ag, weights: w, cache: &mlxCache)
            halfMLX = try Qwen4GatedResidual.update(residual: x, branch: mlxResult.output, inject: mixMLX.inject!)
            eval(halfMLX)
            halfRef = ref.half
            let kv = ag.keyValueHeads
            let key64 = step64.0.key
            let value64 = step64.0.value
            appendedKey = Pair(
                native: error(carried.float32Keys(position..<(position + 1)), key64, groups: kv),
                mlx: error(mlxCache.float32Keys(position..<(position + 1)), key64, groups: kv),
                nativeFloat32: f32.key.map { error($0, key64, groups: kv) },
                cpuFloat32: error(ref.keys, key64, groups: kv))
            appendedValue = Pair(
                native: error(carried.float32Values(position..<(position + 1)), value64, groups: kv),
                mlx: error(mlxCache.float32Values(position..<(position + 1)), value64, groups: kv),
                nativeFloat32: f32.value.map { error($0, value64, groups: kv) },
                cpuFloat32: error(ref.values, value64, groups: kv))
            // The raw indexer keys of the open group only are held: none
            // once the position completes a group.
            if carried.rawIndexKeyStart <= position, mlxCache.rawIndexKeyStart <= position,
                let nativeRaw = carried.rawIndexKeys(from: position),
                let mlxRaw = mlxCache.rawIndexKeys(from: position)
            {
                let raw64 = step64.0.rawKey
                appendedRawIndexKey = Pair(
                    native: error(nativeRaw, raw64, groups: 1), mlx: error(mlxRaw, raw64, groups: 1),
                    nativeFloat32: f32.rawKey.map { error($0, raw64, groups: 1) },
                    cpuFloat32: error(ref.raw, raw64, groups: 1))
            }
            cacheLength = carried.length
            if position > 0 {
                earlierChanged = zip(host(carried.float32Keys(0..<position)), host(startCache.float32Keys(0..<position)))
                    .filter { $0 != $1 }.count
                    + zip(host(carried.float32Values(0..<position)), host(startCache.float32Values(0..<position)))
                    .filter { $0 != $1 }.count
            } else {
                earlierChanged = 0
            }
            // The native attention reads the cache's own arrays; the rows the
            // step wrote are the ones the carried cache holds at the position.
            let row = [1, kv, ag.headDimension]
            mirrorDiffering =
                zip(
                    host(native.appendedKey.reshaped(row)),
                    host(carried.float32Keys(position..<(position + 1)))
                ).filter { $0 != $1 }.count
                + zip(
                    host(native.appendedValue.reshaped(row)),
                    host(carried.float32Values(position..<(position + 1)))
                ).filter { $0 != $1 }.count
        default:
            throw Qwen4ModelFixture.Failure("layer \(index)'s weights and states disagree")
        }
        let attentionHalf = Pair(
            native: error(middle, half64, groups: s.streams), mlx: error(halfMLX, half64, groups: s.streams),
            nativeFloat32: error(f32.middle, half64, groups: s.streams),
            cpuFloat32: error(halfRef, half64, groups: s.streams))

        // MLP mixer, from the native's attention half.
        let feed64 = onCPU { R.mix(m64, weights: weights.feedForwardMixer, offsetOne: offsetOne, eps: eps) }
        let feedRef = try onCPU { try Qwen4GatedResidual.mix(mw, weights: weights.feedForwardMixer, convention: convention, eps: eps) }
        let feedMLX = try Qwen4GatedResidual.mix(middle, weights: weights.feedForwardMixer, convention: convention, eps: eps)
        eval(feedRef.mixed, feedRef.inject!, feedMLX.mixed, feedMLX.inject!)
        let mlpMixer = Pair(
            native: error(mixedF, feed64.mixed, groups: 1), mlx: error(feedMLX.mixed, feed64.mixed, groups: 1),
            nativeFloat32: error(f32.mixedF, feed64.mixed, groups: 1),
            cpuFloat32: error(feedRef.mixed, feed64.mixed, groups: 1))

        // Router, from the native's MLP mixer.
        let route64 = onCPU { R.route(f64, router: weights.router, topK: s.topK) }
        let logits64 = onCPU { () -> MLXArray in
            let a = R.vector(route64.logits).reshaped([1, s.experts])
            eval(a)
            return a
        }
        let logitsRef = try onCPU { () -> MLXArray in
            let l = matmul(fw, weights.router.asType(.float32).transposed(1, 0))
            eval(l)
            return l
        }
        let logitsMLX = matmul(mixedF, weights.router.transposed(1, 0))
        eval(logitsMLX)
        let routerLogits = Pair(
            native: error(logits, logits64, groups: 1), mlx: error(logitsMLX, logits64, groups: 1),
            nativeFloat32: error(f32.logits, logits64, groups: 1), cpuFloat32: error(logitsRef, logits64, groups: 1))
        let refSet = Set(route64.ids)
        let referenceBoundary = boundary(route64.logits, topK: s.topK)
        let gap = referenceBoundary.eighthLogit - referenceBoundary.ninthLogit
        let setEqual = refSet == Set(ids)
        let float32SetEqual = refSet == Set(f32.ids)

        // MLP half, from the native's mixer and half, on the reference's ids.
        var mlpHalf: Pair?
        var routingWeights: Error?
        var float32RoutingWeights: Error?
        var slotsOffThePool: Int?
        var heldExpertsDiffering: Int?
        var referenceOnSlabAgainstReference: Error?
        var nativeAgainstReferenceOnSlab: Error?
        if setEqual {
            let unit = Qwen4Manifest.layerUnit(index)
            let selectionRef = try onCPU {
                try Qwen4Router.select(
                    hidden: fw, routerWeight: weights.router, topK: s.topK, arithmetic: behaviour.routerArithmetic)
            }
            let selectionMLX = try Qwen4Router.select(
                hidden: mixedF, routerWeight: weights.router, topK: s.topK, arithmetic: behaviour.routerArithmetic)
            let union = Array(refSet.union(selectionRef.ids[0])).sorted()
            let (stacks, slot) = try store.stacks(unit: unit, experts: union)
            func indices(_ ids: [Int]) -> MLXArray { MLXArray(ids.map { slot[$0]! }).reshaped([1, ids.count]) }
            let out64 = onCPU {
                R.mlpHalf(
                    mixed: f64, residual: m64, inject: feed64.inject, routing: route64, stacks: stacks,
                    slots: route64.ids.map { Int(slot[$0]!) }, shared: weights.shared)
            }
            let refOut = try onCPU { () -> MLXArray in
                let outputs = try Qwen4MoE.expertOutputs(fw, experts: stacks, indices: indices(selectionRef.ids[0]))
                let routed = (outputs * expandedDimensions(selectionRef.weights.asType(.float32), axis: -1)).sum(axis: 1)
                let shared = try Qwen4MoE.shared(fw, expert: weights.shared)
                let out = try Qwen4GatedResidual.update(residual: mw, branch: routed + shared, inject: feedRef.inject!)
                eval(out)
                return out
            }
            // Before the PLE layer, the layer's output buffer is the PLE
            // layer's input: the pass wrote the PLE addition over it. Each
            // half compared there takes the same addition (MLX's, on that
            // half, from the PLE state the step started from). The float32
            // build's own output is not overwritten and is compared as is.
            func plusPLE(_ half: MLXArray) throws -> MLXArray {
                guard let addsPLE else { return half }
                return try addsPLE(half)
            }
            let out64Plus = try plusPLE(out64)
            var mlxError: Error
            if Set(selectionMLX.ids[0]) == refSet {
                let outputs = try Qwen4MoE.expertOutputs(mixedF, experts: stacks, indices: indices(selectionMLX.ids[0]))
                let routed = (outputs * expandedDimensions(selectionMLX.weights, axis: -1)).sum(axis: 1).asType(mixedF.dtype)
                let shared = try Qwen4MoE.shared(mixedF, expert: weights.shared)
                let out = try Qwen4GatedResidual.update(residual: middle, branch: routed + shared, inject: feedMLX.inject!)
                eval(out)
                mlxError = error(try plusPLE(out), out64Plus, groups: s.streams)
            } else {
                mlxError = Error.none
            }
            mlpHalf = Pair(
                native: error(output, out64Plus, groups: s.streams), mlx: mlxError,
                nativeFloat32: float32SetEqual ? f32.output.map { error($0, out64, groups: s.streams) } : nil,
                cpuFloat32: Set(selectionRef.ids[0]) == refSet ? error(refOut, out64, groups: s.streams) : nil)

            // The routing weights, in each build's id order, against the
            // reference's.
            let refByID = Dictionary(uniqueKeysWithValues: zip(route64.ids, route64.weights))
            routingWeights = error(
                MLXArray(native.routingWeights), MLXArray(ids.map { Float(refByID[$0]!) }), groups: 1)
            if float32SetEqual {
                float32RoutingWeights = error(
                    MLXArray(f32.weights), MLXArray(f32.ids.map { Float(refByID[$0]!) }), groups: 1)
            }

            // Held: the slots the native layer read, against the pool's slot
            // of each expert now; each expert's rows in the slab against the
            // rows read apart; and the float32 reference half on the slab's
            // rows at the native's slots.
            if let pool = model.experts.held, let slab, !slab.resident {
                let pointer = native.slots.contents.bindMemory(to: Int32.self, capacity: s.topK)
                let nativeSlots = (0..<s.topK).map { pointer[$0] }
                slotsOffThePool = zip(ids, nativeSlots).filter { id, slot in
                    pool.slot(layer: index, expert: id).map { Int32($0) } != slot
                }.count
                var differing = 0
                for (id, slabSlot) in zip(ids, nativeSlots) {
                    let mine = MLXArray([slot[id]!])
                    let theirs = MLXArray([slabSlot])
                    for (a, b) in [
                        (stacks.gate, slab.stacks.gate), (stacks.up, slab.stacks.up), (stacks.down, slab.stacks.down),
                    ] {
                        let same =
                            arrayEqual(take(a.packed, mine, axis: 0), take(b.packed, theirs, axis: 0)).item(Bool.self)
                            && arrayEqual(take(a.scales, mine, axis: 0), take(b.scales, theirs, axis: 0)).item(Bool.self)
                            && arrayEqual(take(a.biases, mine, axis: 0), take(b.biases, theirs, axis: 0)).item(Bool.self)
                        if !same {
                            differing += 1
                            break
                        }
                    }
                }
                heldExpertsDiffering = differing
                if Set(selectionRef.ids[0]) == refSet {
                    let slabSlotOf = Dictionary(uniqueKeysWithValues: zip(ids, nativeSlots))
                    let onSlab = try onCPU { () -> MLXArray in
                        let order = MLXArray(selectionRef.ids[0].map { slabSlotOf[$0]! }).reshaped([1, s.topK])
                        let outputs = try Qwen4MoE.expertOutputs(fw, experts: slab.stacks, indices: order)
                        let routed = (outputs * expandedDimensions(selectionRef.weights.asType(.float32), axis: -1))
                            .sum(axis: 1)
                        let shared = try Qwen4MoE.shared(fw, expert: weights.shared)
                        let out = try Qwen4GatedResidual.update(
                            residual: mw, branch: routed + shared, inject: feedRef.inject!)
                        eval(out)
                        return out
                    }
                    referenceOnSlabAgainstReference = error(onSlab, refOut, groups: s.streams)
                    nativeAgainstReferenceOnSlab = error(output, try plusPLE(onSlab), groups: s.streams)
                }
            }
        }

        let layer = Layer(
            layer: index, kind: native.kind == .gatedDeltaNet ? "gated-delta-net" : "sparse-attention",
            attentionMixer: attentionMixer, attentionHalf: attentionHalf, recurrentState: recurrentState,
            convolutionInputsDiffering: convDiffering, appendedKey: appendedKey, appendedValue: appendedValue,
            appendedRawIndexKey: appendedRawIndexKey,
            cacheLength: cacheLength, earlierPositionsChanged: earlierChanged,
            nativeCacheRowsDiffering: mirrorDiffering, mlpMixer: mlpMixer,
            routerLogits: routerLogits, routedSetEqualsReference: setEqual,
            float32RoutedSetEqualsReference: float32SetEqual, referenceRouterGap: gap,
            referenceBoundary: referenceBoundary,
            nativeBoundary: boundary(host(logits), topK: s.topK),
            float32Boundary: boundary(host(f32.logits), topK: s.topK),
            mlxOnNativeInputBoundary: boundary(host(logitsMLX), topK: s.topK),
            mlpHalf: mlpHalf, routingWeights: routingWeights, float32RoutingWeights: float32RoutingWeights,
            slotsOffThePool: slotsOffThePool,
            heldExpertsDiffering: heldExpertsDiffering,
            referenceOnSlabAgainstReference: referenceOnSlabAgainstReference,
            nativeAgainstReferenceOnSlab: nativeAgainstReferenceOnSlab)
        return (layer, !setEqual, mlpHalf == nil)
    }

    // MARK: - The run

    static func run(stated: Qwen4StatedRun.Configuration) throws -> Record {
        guard let expected = stated.expectedTokenIDs, expected.count >= stated.newTokens else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_NATIVE_CHECK needs MINIRUN_QWEN4_EXPECTED_IDS")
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
        let budget = plan.requiredBytes + checkBytes
        let available = Qwen4NativeLayerBench.availableMemoryBytesByTheWorkflow()
        let footprintStart = ProcessFootprint.current()?.footprintBytes ?? 0
        print(
            "Qwen4 native check budget: \(budget) B at \(stated.rung.rawValue), held "
                + "\(plan.heldExpertsPerLayer); available \(available) B, swap used \(swapBefore) B")
        guard budget + headroom <= available else {
            throw Qwen4ModelFixture.Failure(
                "the native check's budget \(budget) B plus \(headroom) B is more than the \(available) B available")
        }
        func guardMemory(_ phase: String) throws {
            let footprint = ProcessFootprint.current()?.footprintBytes ?? 0
            let swap = Qwen4NativeLayerBench.swapUsedBytes()
            guard footprint <= footprintStart + budget else {
                throw Qwen4ModelFixture.Failure(
                    "native check stopped \(phase): the footprint \(footprint) B passed the budget \(budget) B")
            }
            guard swap <= swapBefore + (512 << 20) else {
                throw Qwen4ModelFixture.Failure(
                    "native check stopped \(phase): swap in use grew from \(swapBefore) B to \(swap) B")
            }
        }

        var options = stated.options
        options.residency = residency
        options.heldExpertsPerLayer = plan.heldExpertsPerLayer
        options.streamSchedule = plan.streamSchedule
        options.profile = .off
        options.nativeDecode = false
        let model = try Qwen4Model(container: container, options: options)
        guard let dense = model.pinnedLayers else {
            throw Qwen4ModelFixture.Failure("the native check needs the layers' dense weights resident")
        }
        let store = try Qwen4ExpertStore(container: container, slots: 48, queueDepth: 4, verifiesTileDigests: true)
        let eps = container.config.rmsNormEpsilon
        let float32Kernels = try Qwen4NativeLayer.Kernels(device: nil, float32Activations: true)
        try guardMemory("after the load")

        var nativeState = try model.makeState()
        _ = try model.prefill(stated.promptTokenIDs, state: &nativeState, passTokens: plan.passTokens)
        var mlxState = nativeState
        _ = model.experts.takeExpertReadWindow()
        var steps = [Step]()
        var setsOff = 0
        var halvesSkipped = 0
        for step in 1..<stated.newTokens {
            let token = expected[step - 1]
            let position = nativeState.position
            // The state the step starts from, copied: the pass's buffers may
            // be taken again once the step has run.
            let before = nativeState.layers
            var beforeWide = [Int: (conv: MLXArray, recurrent: MLXArray)]()
            for (index, layer) in before.enumerated() {
                if case .gatedDeltaNet(let state?) = layer {
                    beforeWide[index] = (wide(state.convInputs), wide(state.recurrent))
                }
            }
            model.setNativeDecode(true)
            guard try model.usesNativeDecode(state: nativeState), let pass = model.nativePass else {
                throw Qwen4ModelFixture.Failure(
                    "the native pass was not made at step \(step), position \(position); the native pass "
                        + "decodes below position \(model.attentionGeometry.firstSelectingPosition)")
            }
            let pleBefore = nativeState.ple
            // One layer at a time, each layer's intermediates kept: the
            // layers share their buffers. The walk's output is the step's.
            pass.trace = .init(capture: true)
            let nativeStep = try model.decode(token, state: &nativeState)
            pass.trace = nil
            model.setNativeDecode(false)
            guard pass.captured.count == pass.layers.count else {
                throw Qwen4ModelFixture.Failure("the traced step kept \(pass.captured.count) layers")
            }
            let window = model.experts.takeExpertReadWindow()
            var layers = [Layer]()
            for (index, native) in pass.layers.enumerated() {
                try autoreleasepool {
                    // The float32 build of this layer, made for the step and
                    // dropped after it; the PLE addition is the pass's own.
                    let weights = dense[index]
                    let float32 = try Qwen4NativeLayer(
                        weights: Qwen4LayerWeights(
                            attentionMixer: weights.attentionMixer, feedForwardMixer: weights.feedForwardMixer,
                            mixer: weights.mixer, router: weights.router, shared: weights.shared, ple: nil,
                            bytes: weights.bytes),
                        experts: try XCTUnwrap(model.experts.nativeStacks(unit: Qwen4Manifest.layerUnit(index))).stacks,
                        geometry: model.gatedDeltaNetGeometry, attention: model.attentionGeometry,
                        topK: native.shape.topK, behaviour: container.behaviour, eps: eps, kernels: float32Kernels)
                    var addsPLE: ((MLXArray) throws -> MLXArray)?
                    if let pleLayer = pass.pleLayer, let pleWeights = pass.pleWeights, index == pleLayer - 1 {
                        addsPLE = { half in
                            let before = onCPU { () -> MLXArray in
                                let b = half.asType(.bfloat16)
                                eval(b)
                                return b
                            }
                            let added = before
                                + (try model.runPLE(
                                    hidden: before, tokens: [token], weights: pleWeights, state: pleBefore
                                ).output)
                            eval(added)
                            return added
                        }
                    }
                    // The layer's output as the next layer read it.
                    let output = index + 1 < pass.layers.count
                        ? pass.captured[index + 1].input : pass.traced.outputs[index]
                    let checked = try check(
                        layer: index, native: native, captured: pass.captured[index], output: output,
                        float32: float32, weights: weights, before: before[index],
                        beforeWide: beforeWide[index], after: nativeState.layers[index], position: position,
                        store: store, model: model, behaviour: container.behaviour, eps: eps, addsPLE: addsPLE)
                    layers.append(checked.0)
                    if checked.setOff { setsOff += 1 }
                    if checked.halfSkipped { halvesSkipped += 1 }
                }
            }
            let nativeLast = wide(pass.traced.outputs[pass.layers.count - 1])

            // MLX's pass on its own teacher-forced state.
            var mlxLast: MLXArray?
            model.layerTrace = { layer, _, output in
                if layer == dense.count - 1 { mlxLast = output }
            }
            let mlxStep = try model.decode(token, state: &mlxState)
            model.layerTrace = nil
            let drift = error(nativeLast.reshaped([-1]), try XCTUnwrap(mlxLast).reshaped([-1]), groups: 1).relative
            let nativeRouting = nativeStep.routing.map { $0.first ?? [] }
            let mlxRouting = mlxStep.routing.map { $0.first ?? [] }
            let record = Step(
                step: step, position: position, inputTokenID: token, layers: layers,
                nativeHead: head(nativeStep.logits), mlxHead: head(mlxStep.logits),
                lastLayerNativeAgainstMLX: drift, missedExperts: window?.missedExperts,
                expertBundleReads: window?.bundleReads, nativeRouting: nativeRouting,
                nativeGapSteps: nativeStep.routingBoundaryGapSteps.map { $0.first ?? -1 }, mlxRouting: mlxRouting,
                mlxGapSteps: mlxStep.routingBoundaryGapSteps.map { $0.first ?? -1 },
                layersRoutedApart: zip(nativeRouting, mlxRouting).enumerated().filter { Set($1.0) != Set($1.1) }
                    .map(\.offset))
            steps.append(record)
            func worst(_ pick: (Layer) -> Pair?) -> String {
                let pairs = layers.compactMap(pick)
                let n = pairs.map(\.native.relative).max() ?? 0
                let m = pairs.map(\.mlx.relative).filter { !$0.isNaN }.max() ?? 0
                return String(format: "%.4f/%.4f", n, m)
            }
            print(
                "Qwen4 native check step \(step) at \(position): native \(record.nativeHead.top1) over "
                    + "\(record.nativeHead.top2) by \(record.nativeHead.margin), MLX \(record.mlxHead.top1) over "
                    + "\(record.mlxHead.top2) by \(record.mlxHead.margin); worst relative native/MLX: mixer A "
                    + "\(worst(\.attentionMixer)), half A \(worst(\.attentionHalf)), state \(worst(\.recurrentState)), "
                    + "key \(worst(\.appendedKey)), mixer F \(worst(\.mlpMixer)), logits \(worst(\.routerLogits)), "
                    + "half F \(worst(\.mlpHalf)); sets off the reference \(layers.filter { !$0.routedSetEqualsReference }.map(\.layer)); "
                    + "last layer native against MLX \(drift); misses \(window?.missedExperts ?? -1); held: slots off "
                    + "the pool \(layers.compactMap(\.slotsOffThePool).reduce(0, +)), experts off the rows read apart "
                    + "\(layers.compactMap(\.heldExpertsDiffering).reduce(0, +)), worst native half against the "
                    + "reference on the slab \(layers.compactMap { $0.nativeAgainstReferenceOnSlab?.relative }.max() ?? -1) "
                    + "(layer \(layers.max { ($0.nativeAgainstReferenceOnSlab?.relative ?? 0) < ($1.nativeAgainstReferenceOnSlab?.relative ?? 0) }?.layer ?? -1)), "
                    + "worst routing weights \(layers.compactMap { $0.routingWeights?.relative }.max() ?? -1)")
            try guardMemory("at step \(step)")
        }

        // The table: each stage over every step and layer.
        func summary(_ stage: String, _ pick: (Layer) -> Pair?) -> Summary {
            let pairs = steps.flatMap(\.layers).compactMap(pick)
            func median(_ v: [Double]) -> Double { v.isEmpty ? .nan : v.sorted()[v.count / 2] }
            let native = pairs.map(\.native.relative)
            let mlx = pairs.map(\.mlx.relative).filter { !$0.isNaN }
            let ratio = pairs.compactMap { p -> Double? in
                p.mlx.relative.isNaN || p.mlx.relative == 0 ? nil : p.native.relative / p.mlx.relative
            }
            let float32 = pairs.compactMap { $0.nativeFloat32?.relative }
            let cpu = pairs.compactMap { $0.cpuFloat32?.relative }
            return Summary(
                stage: stage, comparisons: pairs.count, nativeMedianRelative: median(native),
                nativeMaxRelative: native.max() ?? .nan, mlxMedianRelative: median(mlx), mlxMaxRelative: mlx.max() ?? .nan,
                worstNativeOverMLX: ratio.max() ?? .nan,
                worstNativeGroupOverMedian: pairs.map(\.native.worstOverMedianGroup).max() ?? .nan,
                worstMLXGroupOverMedian: pairs.map(\.mlx.worstOverMedianGroup).filter { !$0.isNaN }.max() ?? .nan,
                nativeFloat32MedianRelative: median(float32), nativeFloat32MaxRelative: float32.max() ?? .nan,
                cpuFloat32MedianRelative: median(cpu), cpuFloat32MaxRelative: cpu.max() ?? .nan)
        }
        let stages: [(String, (Layer) -> Pair?)] = [
            ("attention mixer", { $0.attentionMixer }),
            ("attention half", { $0.attentionHalf }),
            ("recurrent state carried", { $0.recurrentState }),
            ("key written to the cache", { $0.appendedKey }),
            ("value written to the cache", { $0.appendedValue }),
            ("raw indexer key written to the cache", { $0.appendedRawIndexKey }),
            ("MLP mixer", { $0.mlpMixer }),
            ("router logits", { $0.routerLogits }),
            ("MLP half", { $0.mlpHalf }),
        ]
        var layerStages = [LayerStage]()
        for layer in steps.first?.layers.indices ?? 0..<0 {
            for (stage, pick) in stages {
                let pairs = steps.compactMap { $0.layers.indices.contains(layer) ? pick($0.layers[layer]) : nil }
                guard !pairs.isEmpty else { continue }
                func worst(_ values: [Double?]) -> Double { values.compactMap { $0 }.filter { !$0.isNaN }.max() ?? .nan }
                layerStages.append(
                    LayerStage(
                        layer: layer, stage: stage, comparisons: pairs.count,
                        nativeMax: worst(pairs.map(\.native.relative)),
                        nativeFloat32Max: worst(pairs.map { $0.nativeFloat32?.relative }),
                        mlxMax: worst(pairs.map(\.mlx.relative)), cpuFloat32Max: worst(pairs.map { $0.cpuFloat32?.relative })))
            }
        }
        let table = [
            summary("attention mixer", { $0.attentionMixer }),
            summary("attention half, Gated DeltaNet", { $0.kind == "gated-delta-net" ? $0.attentionHalf : nil }),
            summary("attention half, sparse attention", { $0.kind == "sparse-attention" ? $0.attentionHalf : nil }),
            summary("recurrent state carried", { $0.recurrentState }),
            summary("key written to the cache", { $0.appendedKey }),
            summary("value written to the cache", { $0.appendedValue }),
            summary("raw indexer key written to the cache", { $0.appendedRawIndexKey }),
            summary("MLP mixer", { $0.mlpMixer }),
            summary("router logits", { $0.routerLogits }),
            summary("MLP half", { $0.mlpHalf }),
        ]
        for row in table {
            print(
                "Qwen4 native check \(row.stage): \(row.comparisons) comparisons; relative native median "
                    + "\(row.nativeMedianRelative) max \(row.nativeMaxRelative); MLX median \(row.mlxMedianRelative) "
                    + "max \(row.mlxMaxRelative); float32 build median \(row.nativeFloat32MedianRelative) max "
                    + "\(row.nativeFloat32MaxRelative); MLX's code in float32 median \(row.cpuFloat32MedianRelative) max "
                    + "\(row.cpuFloat32MaxRelative); worst native over MLX \(row.worstNativeOverMLX); worst group over "
                    + "median native \(row.worstNativeGroupOverMedian), MLX \(row.worstMLXGroupOverMedian)")
        }
        let all = steps.flatMap(\.layers)
        print(
            "Qwen4 native check states: convolution rows off the shift \(all.compactMap(\.convolutionInputsDiffering).reduce(0, +)); "
                + "cache lengths off the position \(zip(steps, steps.map { s in s.layers.compactMap(\.cacheLength) }).filter { s, lengths in lengths.contains { $0 != s.position + 1 } }.count) steps; "
                + "earlier cache positions changed \(all.compactMap(\.earlierPositionsChanged).reduce(0, +)); "
                + "native cache buffers off the state \(all.compactMap(\.nativeCacheRowsDiffering).reduce(0, +)); "
                + "routed sets off the float64 reference \(setsOff); MLP halves not compared \(halvesSkipped)")

        let record = Record(
            codeRevision: BuildInfo.gitRevision, machine: Qwen4NativeLayerBench.machine(),
            gpu: MTLCreateSystemDefaultDevice()?.name ?? "none",
            operatingSystem: ProcessInfo.processInfo.operatingSystemVersionString,
            containerPath: stated.containerDirectory.lastPathComponent, rung: stated.rung.rawValue,
            heldExpertsPerLayer: plan.heldExpertsPerLayer, expectedTokenIDs: Array(expected.prefix(stated.newTokens)),
            thermalStateBefore: thermalBefore, thermalStateAfter: Qwen4NativeLayerBench.thermal(), budgetBytes: budget,
            availableBytesBefore: available, swapUsedBytesBefore: swapBefore,
            swapUsedBytesAfter: Qwen4NativeLayerBench.swapUsedBytes(), summary: table, layerStages: layerStages,
            routedSetsOffReference: setsOff,
            mlpHalvesNotCompared: halvesSkipped, steps: steps,
            peakFootprintBytes: ProcessFootprint.current()?.peakFootprintBytes)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        let json = try encoder.encode(record)
        if let directory = stated.outputDirectory?.appendingPathComponent("native-check", isDirectory: true) {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try json.write(to: directory.appendingPathComponent("qwen4-native-check.json"))
        }
        return record
    }
}

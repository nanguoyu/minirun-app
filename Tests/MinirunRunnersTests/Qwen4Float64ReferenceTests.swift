import Foundation
import MLX
import MLXBridge
import XCTest

@testable import MinirunRunners
@testable import ModelAdapters

/// The native check's float64 reference against MLX's operator code in
/// float32 on the CPU, stage by stage, on the fixture's own layers with
/// random inputs: the two agree to float32's order, so the reference, which
/// is written apart from MLX's operators, computes the same rule.
final class Qwen4Float64ReferenceTests: XCTestCase {
    typealias R = Qwen4Float64Reference

    static func relative(_ a: MLXArray, _ reference: MLXArray) -> Double {
        let d = R.f64(a).reshaped([-1]) - R.f64(reference).reshaped([-1])
        let r = R.f64(reference).reshaped([-1])
        let num = sqrt(mean(d * d)).item(Double.self)
        let den = sqrt(mean(r * r)).item(Double.self)
        return den > 0 ? num / den : num
    }

    func testTheReferenceAgreesWithMLXsOperatorsInFloat32() throws {
        let root = try Qwen4ModelFixture.makeScratch("float64-reference")
        defer { Qwen4ModelFixture.removeScratch(root) }
        let directory = try Qwen4ModelFixture.unpack("a", into: root)
        let container = try Qwen4Container(directory: directory)
        var options = Qwen4ModelOptions()
        options.activationDType = .float32
        options.rowDequantization = .float32
        options.residency = .layerDenseAndHead
        let model = try Qwen4Model(container: container, options: options)
        let dense = try XCTUnwrap(model.pinnedLayers)
        let store = try Qwen4ExpertStore(container: container, slots: 16, queueDepth: 2, verifiesTileDigests: true)
        let eps = container.config.rmsNormEpsilon
        let behaviour = container.behaviour
        let convention = behaviour.normConvention
        let offsetOne = convention == .offsetOne
        let topK = container.config.expertsPerToken
        var kinds = Set<String>()
        try Qwen4NativeCheckArm.onCPU {
            for (index, weights) in dense.enumerated() {
                let label = "layer \(index)"
                let streams = weights.attentionMixer.streams
                let hidden = weights.attentionMixer.hidden
                let seed = UInt64(100 * index)
                let x = MLXRandom.normal([1, streams * hidden], key: MLXRandom.key(seed)).asType(.bfloat16)
                    .asType(.float32)
                let mix32 = try Qwen4GatedResidual.mix(x, weights: weights.attentionMixer, convention: convention, eps: eps)
                let mix64 = R.mix(R.f64(x), weights: weights.attentionMixer, offsetOne: offsetOne, eps: eps)
                let mixed = Self.relative(mix32.mixed, mix64.mixed)
                let inject = Self.relative(mix32.inject!, mix64.inject)
                let a = mix32.mixed
                var branch: Double
                var state: Double
                switch weights.mixer {
                case .gatedDeltaNet(let gdn):
                    kinds.insert("gated-delta-net")
                    let g = model.gatedDeltaNetGeometry
                    let conv = MLXRandom.normal([g.convKernel - 1, g.convChannels], key: MLXRandom.key(seed + 1)) * 0.5
                    let recurrent =
                        MLXRandom.normal([g.valueHeads, g.keyHeadDim, g.valueHeadDim], key: MLXRandom.key(seed + 2))
                        * 0.05
                    let step32 = try Qwen4GatedDeltaNet.decode(
                        a, weights: gdn, geometry: g,
                        state: Qwen4GatedDeltaNet.State(convInputs: conv, recurrent: recurrent, positions: 3))
                    let step64 = R.gatedDeltaNet(
                        R.f64(a), weights: gdn, geometry: g, conv: R.f64(conv), recurrent: R.f64(recurrent))
                    branch = Self.relative(step32.output, step64.output)
                    state = Self.relative(step32.state.recurrent, step64.recurrent)
                    XCTAssertEqual(Self.relative(step32.state.convInputs, step64.convInputs), 0, accuracy: 1e-6, label)
                case .sparseAttention(let w):
                    kinds.insert("sparse-attention")
                    let ag = model.attentionGeometry
                    var cache = try Qwen4SparseAttentionCache(geometry: ag, rollbackWindow: 0)
                    let earlier = MLXRandom.normal([5, hidden], key: MLXRandom.key(seed + 3))
                    _ = try Qwen4SparseAttention.prefill(hidden: earlier, geometry: ag, weights: w, cache: &cache)
                    var after = cache
                    let result32 = try Qwen4SparseAttention.decode(hidden: a, geometry: ag, weights: w, cache: &after)
                    let step64 = R.sparseAttention(
                        R.f64(a), position: 5, earlierKeys: R.f64(cache.float32Keys(0..<5)),
                        earlierValues: R.f64(cache.float32Values(0..<5)), weights: w, geometry: ag)
                    branch = Self.relative(result32.output, step64.output)
                    state = Self.relative(after.float32Keys(5..<6), step64.key)
                    XCTAssertLessThan(Self.relative(after.float32Values(5..<6), step64.value), 1e-5, label)
                }
                // The MLP half from the mixer's output as its input.
                let f = mix32.mixed
                let selection = try Qwen4Router.select(
                    hidden: f, routerWeight: weights.router, topK: topK, arithmetic: behaviour.routerArithmetic)
                let route64 = R.route(R.f64(f), router: weights.router, topK: topK)
                XCTAssertEqual(Set(selection.ids[0]), Set(route64.ids), label)
                let byID = Dictionary(uniqueKeysWithValues: zip(route64.ids, route64.weights))
                let routingWeights = Self.relative(
                    selection.weights.reshaped([-1]),
                    R.vector(selection.ids[0].map { byID[$0]! }))
                let (stacks, slot) = try store.stacks(unit: Qwen4Manifest.layerUnit(index), experts: route64.ids)
                let indices = MLXArray(selection.ids[0].map { slot[$0]! }).reshaped([1, topK])
                let outputs = try Qwen4MoE.expertOutputs(f, experts: stacks, indices: indices)
                let routed = (outputs * expandedDimensions(selection.weights, axis: -1)).sum(axis: 1)
                let shared = try Qwen4MoE.shared(f, expert: weights.shared)
                let half32 = try Qwen4GatedResidual.update(residual: x, branch: routed + shared, inject: mix32.inject!)
                let half64 = R.mlpHalf(
                    mixed: R.f64(f), residual: R.f64(x), inject: mix64.inject, routing: route64, stacks: stacks,
                    slots: route64.ids.map { Int(slot[$0]!) }, shared: weights.shared)
                let half = Self.relative(half32, half64)
                print(
                    "Qwen4 float64 reference, \(label): mixer \(mixed), inject \(inject), branch \(branch), "
                        + "state or key \(state), routing weights \(routingWeights), MLP half \(half)")
                for (what, value) in [
                    ("mixer", mixed), ("inject", inject), ("branch", branch), ("state", state),
                    ("routing weights", routingWeights), ("MLP half", half),
                ] {
                    XCTAssertLessThan(value, 1e-5, "\(label) \(what)")
                }
            }
        }
        XCTAssertEqual(kinds, ["gated-delta-net", "sparse-attention"])
    }
}

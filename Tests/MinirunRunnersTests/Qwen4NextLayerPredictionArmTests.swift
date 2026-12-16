import Foundation
import MLX
import XCTest

@testable import MinirunRunners
@testable import ModelAdapters

/// The next-layer prediction arm (``Qwen4NextLayerPredictionArm``) on the
/// fixture, attached to the stated run as on a real container: every
/// one-token pass and layer is recorded with the run's own routes; the
/// predictor's scores are layer `T`'s router on layer `T - 1`'s recorded
/// router input, and its guesses their ranking; and the run's ids and step
/// scores are those of the same run without the arm.
///
/// Memory: the fixture, two runs at a time, well under 1 GB.
final class Qwen4NextLayerPredictionArmTests: XCTestCase {
    private static var scratch: URL?
    private static var containers: [String: URL] = [:]

    override class func setUp() {
        super.setUp()
        do {
            let root = try Qwen4ModelFixture.makeScratch("next-layer-prediction")
            scratch = root
            for layout in ["a", "b"] {
                containers[layout] = try Qwen4ModelFixture.unpack(layout, into: root)
            }
        } catch {
            XCTFail("the fixture did not unpack: \(error)")
        }
    }

    override class func tearDown() {
        Qwen4ModelFixture.removeScratch(scratch)
        scratch = nil
        containers = [:]
        super.tearDown()
    }

    private static let policy = Qwen4MemoryPolicy(
        name: "fixture", transientExecutionBytes: 1, mlxCacheBytes: 64 << 20,
        maximumPositions: 64, statedPassTokens: 16, rollbackWindow: 0)

    private func configuration(
        _ layout: String, dtype: DType, rung: Qwen4MemoryRung = .layerDenseAndHead
    ) throws -> Qwen4StatedRun.Configuration {
        let reference = try Qwen4ModelFixture.reference(layout)
        var options = Qwen4ModelOptions()
        options.activationDType = dtype
        options.rowDequantization = dtype == .float32 ? .float32 : .scaleDType
        options.heldExpertsPerLayer = rung == .layerDenseAndHead ? 3 : 0
        options.recordsRouting = true
        // The fourteen-id prompt in passes of 13: its last id is a one-token
        // pass of the prefill, which the arm records as it does the decode's.
        var policy = Self.policy
        policy.statedPassTokens = 13
        return Qwen4StatedRun.Configuration(
            containerDirectory: try XCTUnwrap(Self.containers[layout]),
            promptTokenIDs: reference.prompt, newTokens: reference.generated.count, rung: rung,
            policy: policy, options: options, stopsAtEndOfSequence: false)
    }

    /// Every layer's router, `[E * D]` float32, from a model of its own.
    private func routers(_ layout: String) throws -> [[Float]] {
        var options = Qwen4ModelOptions()
        options.residency = .layerDense
        let model = try Qwen4Model(
            container: try Qwen4Container(directory: try XCTUnwrap(Self.containers[layout])),
            options: options)
        return try XCTUnwrap(model.pinnedLayers).map { $0.router.asType(.float32).asArray(Float.self) }
    }

    /// One pass of `router-scores.bin`.
    private struct BinaryPass {
        var routed: [[Int]] = []
        /// `[variant][layer]`.
        var scores: [[[Float]]] = []
        var inputs: [[Float]] = []
    }

    private func passes(
        _ data: Data, record: Qwen4NextLayerPredictionArm.Record
    ) -> [BinaryPass] {
        let k = record.expertsPerToken
        let e = record.experts
        let d = record.hidden
        let bfloat = record.binary.routerInputDType == "bfloat16"
        var result = [BinaryPass]()
        data.withUnsafeBytes { raw in
            var offset = 0
            func int32() -> Int32 {
                defer { offset += 4 }
                return Int32(littleEndian: raw.loadUnaligned(fromByteOffset: offset, as: Int32.self))
            }
            func float() -> Float {
                defer { offset += 4 }
                return Float(
                    bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: offset, as: UInt32.self)))
            }
            func bfloat16() -> Float {
                defer { offset += 2 }
                let bits = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: offset, as: UInt16.self))
                return Float(bitPattern: UInt32(bits) << 16)
            }
            for _ in record.passes {
                var pass = BinaryPass()
                pass.scores = record.variants.map { _ in [] }
                for _ in 0..<record.layers {
                    pass.routed.append((0..<k).map { _ in Int(int32()) })
                    for variant in record.variants.indices {
                        pass.scores[variant].append((0..<e).map { _ in float() })
                    }
                    pass.inputs.append((0..<d).map { _ in bfloat ? bfloat16() : float() })
                }
                result.append(pass)
            }
        }
        return result
    }

    func testTheArmRecordsEveryStepsRoutesAndGuessesAndChangesNoId() throws {
        typealias Variant = Qwen4NextLayerPredictionArm.Variant
        for layout in ["a", "b"] {
            let reference = try Qwen4ModelFixture.reference(layout)
            let routers = try routers(layout)
            for dtype in [DType.bfloat16, .float32] {
                let label = "\(layout) \(dtype)"
                let off = try Qwen4StatedRun.run(try configuration(layout, dtype: dtype))
                let directory = try XCTUnwrap(Self.scratch)
                    .appendingPathComponent("prediction-\(layout)-\(dtype)", isDirectory: true)
                let arm = Qwen4NextLayerPredictionArm(directory: directory)
                var armed = try configuration(layout, dtype: dtype)
                armed.preparesModel = { try arm.attach(to: $0) }
                let on = try Qwen4StatedRun.run(armed)
                let record = try arm.finish(stated: on)

                // The arm changes no value of the run.
                XCTAssertEqual(on.generatedTokenIDs, off.generatedTokenIDs, label)
                XCTAssertEqual(on.steps, off.steps, label)
                XCTAssertEqual(on.routing, off.routing, label)
                if dtype == .float32 {
                    XCTAssertEqual(off.generatedTokenIDs, reference.generated, label)
                }

                // Every one-token pass, the prefill's last id included, with
                // the run's own routes.
                let oneToken = try XCTUnwrap(on.routing, label).filter { $0.tokens == 1 }
                XCTAssertEqual(oneToken.count, reference.generated.count, label)
                XCTAssertEqual(oneToken.first?.phase, "prefill", label)
                XCTAssertEqual(record.passes.map(\.phase), oneToken.map(\.phase), label)
                XCTAssertEqual(record.passes.map(\.routed), oneToken.map(\.layers), label)
                XCTAssertEqual(record.routedMatchesRecordRouting, true, label)
                XCTAssertEqual(record.decodeSteps, reference.generated.count - 1, label)
                XCTAssertEqual(record.guesses, record.experts, label)
                XCTAssertEqual(record.variants.map(\.name), Variant.allCases.map(\.rawValue), label)

                // The binary holds every pass; the predictor's scores are layer
                // T's router on layer T - 1's recorded router input, its
                // guesses their ranking.
                let data = try Data(
                    contentsOf: directory.appendingPathComponent(Qwen4NextLayerPredictionArm.binaryName))
                XCTAssertEqual(data.count, record.passes.count * record.binary.passBytes, label)
                let d = record.hidden
                func product(_ router: [Float], _ input: [Float]) -> (values: [Double], scale: [Double]) {
                    (0..<record.experts).reduce(into: ([Double](), [Double]())) { result, expert in
                        var sum = 0.0
                        var magnitude = 0.0
                        for i in 0..<d {
                            let term = Double(router[expert * d + i]) * Double(input[i])
                            sum += term
                            magnitude += abs(term)
                        }
                        result.0.append(sum)
                        result.1.append(magnitude)
                    }
                }
                func assertScores(_ recorded: [Float], _ router: [Float], _ input: [Float], _ what: String) {
                    let expected = product(router, input)
                    for expert in 0..<record.experts {
                        XCTAssertEqual(
                            Double(recorded[expert]), expected.values[expert],
                            accuracy: 1e-4 * expected.scale[expert] + 1e-6, "\(what) expert \(expert)")
                    }
                }
                let index = Dictionary(uniqueKeysWithValues: Variant.allCases.enumerated().map { ($1, $0) })
                var ownMatches = 0
                for (pass, binary) in zip(record.passes, passes(data, record: record)) {
                    XCTAssertEqual(binary.routed, pass.routed, label)
                    for target in 0..<record.layers {
                        let what = "\(label) pass \(pass.index) layer \(target)"
                        for variant in Variant.allCases {
                            let scores = binary.scores[index[variant]!][target]
                            let guesses = try XCTUnwrap(pass.guesses[variant.rawValue], what)[target]
                            if target < variant.lead {
                                XCTAssertTrue(scores.allSatisfy(\.isNaN), "\(what) \(variant)")
                                XCTAssertEqual(guesses, [], "\(what) \(variant)")
                            } else {
                                XCTAssertTrue(scores.allSatisfy(\.isFinite), "\(what) \(variant)")
                                XCTAssertEqual(
                                    guesses, Qwen4NextLayerPredictionArm.ranked(scores, count: record.guesses),
                                    "\(what) \(variant)")
                            }
                        }
                        let next = binary.scores[index[.nextRouterOnRouterInput]!][target]
                        let second = binary.scores[index[.secondNextRouterOnRouterInput]!][target]
                        let own = binary.scores[index[.ownRouter]!][target]
                        if target >= 1 {
                            assertScores(next, routers[target], binary.inputs[target - 1], "\(what) next")
                        }
                        if target >= 2 {
                            assertScores(second, routers[target], binary.inputs[target - 2], "\(what) second")
                        }
                        assertScores(own, routers[target], binary.inputs[target], "\(what) own")
                        let ownTop = Set(Qwen4NextLayerPredictionArm.ranked(own, count: record.expertsPerToken))
                        if ownTop == Set(pass.routed[target]) { ownMatches += 1 }
                    }
                }
                // In float32 the router computes the same logits; in BF16 its
                // ranking may part from them at a near tie.
                if dtype == .float32 {
                    XCTAssertEqual(ownMatches, record.passes.count * record.layers, label)
                }
                XCTAssertEqual(record.ownRouterLayerSteps, record.decodeSteps * record.layers, label)
                let recalled = Set(record.recall.map(\.variant))
                XCTAssertEqual(recalled, Set(Variant.allCases.map(\.rawValue)), label)
                print(
                    "Qwen4 fixture \(label) next-layer prediction: \(record.passes.count) passes, own "
                        + "router's top k the routed set at \(ownMatches) of "
                        + "\(record.passes.count * record.layers) layer-passes")
            }
        }
    }

    func testTheArmIsOffUnlessAskedAndRefusesWhatItCannotRead() throws {
        XCTAssertNil(try Qwen4NextLayerPredictionArm.load([:]))
        XCTAssertNil(try Qwen4NextLayerPredictionArm.load(["MINIRUN_QWEN4_NEXT_LAYER_PREDICTION": "0"]))
        XCTAssertThrowsError(try Qwen4NextLayerPredictionArm.load(["MINIRUN_QWEN4_NEXT_LAYER_PREDICTION": "1"]))
        XCTAssertThrowsError(
            try Qwen4NextLayerPredictionArm.load([
                "MINIRUN_QWEN4_NEXT_LAYER_PREDICTION": "2", "MINIRUN_QWEN4_OUT": "/tmp/out",
            ]))
        let arm = try XCTUnwrap(
            try Qwen4NextLayerPredictionArm.load([
                "MINIRUN_QWEN4_NEXT_LAYER_PREDICTION": "1", "MINIRUN_QWEN4_OUT": "/tmp/out",
            ]))
        XCTAssertEqual(arm.directory.path, "/tmp/out/next-layer-prediction")

        // A rung that streams the layers' weights has no next router in
        // memory at a layer's routing.
        let directory = try XCTUnwrap(Self.scratch).appendingPathComponent("refused", isDirectory: true)
        let refused = Qwen4NextLayerPredictionArm(directory: directory)
        var floor = try configuration("a", dtype: .bfloat16, rung: .floor)
        floor.preparesModel = { try refused.attach(to: $0) }
        XCTAssertThrowsError(try Qwen4StatedRun.run(floor)) { error in
            XCTAssertTrue("\(error)".contains("dense weights resident"), "\(error)")
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: directory.path))
    }
}

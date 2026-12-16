import Foundation
import MLX
import StorageCore

@testable import MinirunRunners
@testable import ModelAdapters

/// Whether a layer's routed experts can be named before the layer runs
/// (`qwen4-next-layer-prediction`): layer `L + 1`'s router applied to layer
/// `L`'s router input, and four other predictors scored on the same steps.
///
/// Attached to the stated run itself through
/// ``Qwen4StatedRun/Configuration/preparesModel`` and the model's seam
/// `routerTrace`, so the routes it records are the run's own. At every
/// one-token pass of MLX's (the prefill's last id, then every decode step),
/// at every layer `L`, once the layer's routing is on the host, it computes
/// on the run's device, from the arrays the pass already evaluated:
///
/// | variant | target | router | input |
/// | --- | --- | --- | --- |
/// | `next-router-on-router-input` (the predictor) | `L + 1` | `L + 1` | `L`'s router input |
/// | `second-next-router-on-router-input` | `L + 2` | `L + 2` | `L`'s router input |
/// | `router-on-attention-input` | `L` | `L` | `L`'s attention branch input |
/// | `router-on-mlp-mixed-layer-input` | `L` | `L` | `L`'s MLP mixer applied to `L`'s input streams, before `L`'s attention |
/// | `own-router` | `L` | `L` | `L`'s router input: a check of the record, not a predictor |
///
/// Each score is a float32 logit: the input and the router's BF16 weight
/// both widened to float32, one product. The guesses are the scores ranked
/// descending, ties to the lower id. Nothing feeds back into the pass, so no
/// value of the run changes (`DECISIONS.md`, entry 4); each layer adds one
/// forcing point of its own.
///
/// | variable | meaning |
/// | --- | --- |
/// | `MINIRUN_QWEN4_NEXT_LAYER_PREDICTION` | `1` records; `0` or unset does not. Needs `MINIRUN_QWEN4_OUT`, the layers' dense weights resident (`layer-dense` or above) and MLX's pass (not `MINIRUN_QWEN4_NATIVE=1`) |
///
/// In `<MINIRUN_QWEN4_OUT>/next-layer-prediction/`: `next-layer-prediction.json`
/// (``Record``: every one-token pass's routed experts and each variant's
/// ranked guesses, and the recall of every variant over the decode steps)
/// and `router-scores.bin`, the full scores and the router inputs, written a
/// pass at a time (``Binary``), so other predictors can be scored offline.
/// Memory: one pass's scores and inputs at a time, about 0.4 MB at Qwen4's
/// geometry; the record's guesses grow by about 30 kB a pass.
final class Qwen4NextLayerPredictionArm: @unchecked Sendable {

    enum Variant: String, CaseIterable, Codable {
        case nextRouterOnRouterInput = "next-router-on-router-input"
        case secondNextRouterOnRouterInput = "second-next-router-on-router-input"
        case routerOnAttentionInput = "router-on-attention-input"
        case routerOnMLPMixedLayerInput = "router-on-mlp-mixed-layer-input"
        case ownRouter = "own-router"

        /// Layers between the layer whose arrays the variant reads and the
        /// layer it predicts.
        var lead: Int {
            switch self {
            case .nextRouterOnRouterInput: return 1
            case .secondNextRouterOnRouterInput: return 2
            case .routerOnAttentionInput, .routerOnMLPMixedLayerInput, .ownRouter: return 0
            }
        }

        var describes: String {
            switch self {
            case .nextRouterOnRouterInput:
                return "layer T's router on layer T-1's router input (the MLP mixer's output): "
                    + "known once layer T-1 has routed, before its experts are read"
            case .secondNextRouterOnRouterInput:
                return "layer T's router on layer T-2's router input: known once layer T-2 has routed"
            case .routerOnAttentionInput:
                return "layer T's router on layer T's attention branch input: known once layer T-1's "
                    + "output and layer T's attention mixer are"
            case .routerOnMLPMixedLayerInput:
                return "layer T's router on layer T's MLP mixer applied to layer T's input streams "
                    + "(layer T-1's output, after the PLE addition at its layer): known once layer "
                    + "T-1's output is"
            case .ownRouter:
                return "layer T's router on its own input in float32: the routed set up to near "
                    + "ties, a check that scores, inputs and routes line up"
            }
        }
    }

    struct VariantDescription: Codable {
        let name: String
        let lead: Int
        let describes: String
    }

    /// `router-scores.bin`: for each one-token pass in ``Record/passes``'
    /// order, for each layer `T` in order: the routed ids (`k` int32, the
    /// router's order), then each variant's scores of `T` as the target in
    /// ``Record/variants``' order (`experts` float32, NaN where the variant
    /// has none), then `T`'s own router input (`hidden` values of
    /// `routerInputDType`: `bfloat16` as its 16 bits, or `float32`). All
    /// little-endian.
    struct Binary: Codable {
        let file: String
        let passBytes: Int
        let layerBytes: Int
        let routerInputDType: String
    }

    struct Pass: Codable {
        /// Among the one-token passes, from 0.
        let index: Int
        let phase: String
        /// `[layer][k]`, the router's order.
        let routed: [[Int]]
        /// Variant name: `[layer][guess]`, empty where the variant has no
        /// scores (the first layers of the ones that read an earlier layer).
        let guesses: [String: [[Int]]]
    }

    struct Recall: Codable {
        let variant: String
        let guesses: Int
        /// Of the routed experts at the decode steps' layers the variant
        /// scores, the share among its first `guesses`.
        let recall: Double
        let routed: Int
        let found: Int
        let layers: [Int]
    }

    struct Record: Codable {
        let codeRevision: String
        let containerPath: String
        let sourceRepository: String
        let sourceRevision: String
        let routerArithmetic: String
        let activationDType: String
        let heldExpertsPerLayer: Int
        let layers: Int
        let experts: Int
        let expertsPerToken: Int
        let hidden: Int
        let guesses: Int
        let scoreRule: String
        let variants: [VariantDescription]
        let binary: Binary
        let passes: [Pass]
        let decodeSteps: Int
        let recall: [Recall]
        /// Decode layer-steps whose own-router top `k` is the routed set.
        let ownRouterMatchesRouted: Int
        let ownRouterLayerSteps: Int
        /// Whether every pass's routed ids are the stated record's `routing`
        /// of the same one-token pass; nil without `MINIRUN_QWEN4_ROUTING=1`.
        let routedMatchesRecordRouting: Bool?
    }

    static let scoreRule =
        "float32 logits: the router input and the router's weight both widened to float32, one "
        + "product on the run's device; guesses ranked descending, ties to the lower id"

    let directory: URL
    private weak var model: Qwen4Model?
    private var routers: [MLXArray] = []
    private var mixers: [Qwen4GatedResidual.Weights] = []
    private var convention = Qwen4NormWeightConvention.offsetOne
    private var eps: Float = 0
    private var layers = 0
    private var experts = 0
    private var topK = 0
    private var hidden = 0
    private var guessCount = 0
    private var bfloatInput = true
    private var handle: FileHandle?
    private var passes: [Pass] = []
    // The pass being recorded: `[variant][layer]` scores, `[layer]` routes and inputs.
    private var scores: [[[Float]?]] = []
    private var routed: [[Int]?] = []
    private var inputs: [Data?] = []
    private var phase = ""
    private var failure: Error?

    init(directory: URL) {
        self.directory = directory
    }

    static func load(_ environment: [String: String] = ProcessInfo.processInfo.environment) throws
        -> Qwen4NextLayerPredictionArm?
    {
        switch environment["MINIRUN_QWEN4_NEXT_LAYER_PREDICTION"] {
        case nil, "", "0": return nil
        case "1":
            guard let out = environment["MINIRUN_QWEN4_OUT"], !out.isEmpty else {
                throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_NEXT_LAYER_PREDICTION needs MINIRUN_QWEN4_OUT")
            }
            return Qwen4NextLayerPredictionArm(
                directory: URL(fileURLWithPath: out, isDirectory: true)
                    .appendingPathComponent("next-layer-prediction", isDirectory: true))
        case let other?:
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_NEXT_LAYER_PREDICTION '\(other)': 1, 0 or unset")
        }
    }

    static let binaryName = "router-scores.bin"
    static let recordName = "next-layer-prediction.json"

    /// Hook the model's router seam; refuses a model whose next layer's
    /// router is not in memory at a layer's routing, or whose decode does
    /// not go through MLX's pass.
    func attach(to model: Qwen4Model) throws {
        guard !model.options.nativeDecode else {
            throw Qwen4ModelFixture.Failure(
                "the next-layer prediction arm reads MLX's pass; MINIRUN_QWEN4_NATIVE=1 decodes natively")
        }
        guard let pinned = model.pinnedLayers else {
            throw Qwen4ModelFixture.Failure(
                "the next-layer prediction arm needs the layers' dense weights resident (rung "
                    + "\(model.options.residency.description) streams them)")
        }
        let config = model.config
        self.model = model
        routers = pinned.map(\.router)
        mixers = pinned.map(\.feedForwardMixer)
        convention = model.container.behaviour.normConvention
        eps = config.rmsNormEpsilon
        layers = pinned.count
        experts = config.routedExpertCount
        topK = config.expertsPerToken
        hidden = config.hiddenSize
        guessCount = Swift.min(16, experts)
        bfloatInput = model.options.activationDType == .bfloat16
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent(Self.binaryName)
        FileManager.default.createFile(atPath: url.path, contents: nil)
        handle = try FileHandle(forWritingTo: url)
        beginPass()
        model.routerTrace = { [unowned self] event in
            guard self.failure == nil else { return }
            do {
                try self.observe(event)
            } catch {
                self.failure = error
            }
        }
    }

    private func beginPass() {
        scores = Variant.allCases.map { _ in [[Float]?](repeating: nil, count: layers) }
        routed = [[Int]?](repeating: nil, count: layers)
        inputs = [Data?](repeating: nil, count: layers)
        phase = ""
    }

    private func observe(_ event: Qwen4RouterTraceEvent) throws {
        // Multi-token prefill passes are not predicted.
        guard event.routerInput.shape[0] == 1 else { return }
        let layer = event.layer
        if layer == 0 { beginPass() }
        phase = event.phase
        func scored(_ input: MLXArray, _ target: Int) -> MLXArray {
            matmul(input.asType(.float32), routers[target].asType(.float32).transposed(1, 0))
        }
        let mixed = try Qwen4GatedResidual.mix(
            event.layerInput, weights: mixers[layer], convention: convention, eps: eps
        ).mixed
        var planned: [(variant: Variant, target: Int, scores: MLXArray)] = [
            (.ownRouter, layer, scored(event.routerInput, layer)),
            (.routerOnAttentionInput, layer, scored(event.attentionInput, layer)),
            (.routerOnMLPMixedLayerInput, layer, scored(mixed, layer)),
        ]
        if layer + 1 < layers {
            planned.append((.nextRouterOnRouterInput, layer + 1, scored(event.routerInput, layer + 1)))
        }
        if layer + 2 < layers {
            planned.append(
                (.secondNextRouterOnRouterInput, layer + 2, scored(event.routerInput, layer + 2)))
        }
        let input = event.routerInput.asType(.float32)
        eval(planned.map(\.scores) + [input])
        for item in planned {
            let index = Variant.allCases.firstIndex(of: item.variant)!
            scores[index][item.target] = item.scores.asArray(Float.self)
        }
        routed[layer] = event.selection.ids[0]
        let values = input.asArray(Float.self)
        var data = Data()
        if bfloatInput {
            // A BF16 value widened to float32 is its 16 bits followed by zeros.
            Self.append(values.map { UInt16(truncatingIfNeeded: $0.bitPattern >> 16) }, to: &data)
        } else {
            Self.append(values.map(\.bitPattern), to: &data)
        }
        inputs[layer] = data
        if layer == layers - 1 { try endPass() }
    }

    /// The first `count` ids by descending score, ties to the lower id.
    static func ranked(_ scores: [Float], count: Int) -> [Int] {
        Array(
            scores.indices.sorted { scores[$0] > scores[$1] || (scores[$0] == scores[$1] && $0 < $1) }
                .prefix(count))
    }

    private func endPass() throws {
        var guesses = [String: [[Int]]]()
        for (index, variant) in Variant.allCases.enumerated() {
            guesses[variant.rawValue] = scores[index].map {
                $0.map { Self.ranked($0, count: guessCount) } ?? []
            }
        }
        var data = Data()
        for layer in 0..<layers {
            guard let ids = routed[layer], let input = inputs[layer] else {
                throw Qwen4ModelFixture.Failure("pass \(passes.count): layer \(layer) was not traced")
            }
            Self.append(ids.map { Int32($0) }, to: &data)
            for variant in Variant.allCases.indices {
                let values = scores[variant][layer] ?? [Float](repeating: .nan, count: experts)
                Self.append(values.map(\.bitPattern), to: &data)
            }
            data.append(input)
        }
        try handle?.write(contentsOf: data)
        passes.append(
            Pass(
                index: passes.count, phase: phase, routed: routed.map { $0 ?? [] },
                guesses: guesses))
        beginPass()
    }

    /// Little-endian, as every Apple silicon device stores them.
    static func append<T: FixedWidthInteger>(_ values: [T], to data: inout Data) {
        values.map(\.littleEndian).withUnsafeBufferPointer { data.append($0) }
    }

    var layerBytes: Int {
        topK * 4 + Variant.allCases.count * experts * 4 + hidden * (bfloatInput ? 2 : 4)
    }

    /// The recall of every variant over the decode steps, at 8, 12 and 16
    /// guesses (no more than the experts).
    func recall() -> [Recall] {
        let decode = passes.filter { $0.phase == "decode" }
        var result = [Recall]()
        for variant in Variant.allCases {
            for count in Set([8, 12, 16].map { Swift.min($0, experts) }).sorted() {
                var routedCount = 0
                var found = 0
                var scoredLayers = Set<Int>()
                for pass in decode {
                    for (layer, guesses) in (pass.guesses[variant.rawValue] ?? []).enumerated()
                    where !guesses.isEmpty {
                        let wanted = Set(pass.routed[layer])
                        routedCount += wanted.count
                        found += wanted.intersection(guesses.prefix(count)).count
                        scoredLayers.insert(layer)
                    }
                }
                result.append(
                    Recall(
                        variant: variant.rawValue, guesses: count,
                        recall: routedCount == 0 ? 0 : Double(found) / Double(routedCount),
                        routed: routedCount, found: found, layers: scoredLayers.sorted()))
            }
        }
        return result
    }

    /// Close the binary, write the record beside it and print the recall.
    @discardableResult
    func finish(stated: Qwen4StatedRun.Record) throws -> Record {
        model?.routerTrace = nil
        model = nil
        routers = []
        mixers = []
        try handle?.close()
        handle = nil
        if let failure { throw failure }
        let decode = passes.filter { $0.phase == "decode" }
        var ownMatches = 0
        var ownSteps = 0
        for pass in decode {
            for (layer, guesses) in (pass.guesses[Variant.ownRouter.rawValue] ?? []).enumerated() {
                ownSteps += 1
                if Set(guesses.prefix(topK)) == Set(pass.routed[layer]) { ownMatches += 1 }
            }
        }
        let routedMatches = stated.routing.map { routing in
            routing.filter { $0.tokens == 1 }.map(\.layers) == passes.map(\.routed)
        }
        let record = Record(
            codeRevision: stated.codeRevision, containerPath: stated.containerPath,
            sourceRepository: stated.sourceRepository, sourceRevision: stated.sourceRevision,
            routerArithmetic: stated.routerArithmetic, activationDType: stated.activationDType,
            heldExpertsPerLayer: stated.heldExpertsPerLayer, layers: layers, experts: experts,
            expertsPerToken: topK, hidden: hidden, guesses: guessCount, scoreRule: Self.scoreRule,
            variants: Variant.allCases.map {
                VariantDescription(name: $0.rawValue, lead: $0.lead, describes: $0.describes)
            },
            binary: Binary(
                file: Self.binaryName, passBytes: layers * layerBytes, layerBytes: layerBytes,
                routerInputDType: bfloatInput ? "bfloat16" : "float32"),
            passes: passes, decodeSteps: decode.count, recall: recall(),
            ownRouterMatchesRouted: ownMatches, ownRouterLayerSteps: ownSteps,
            routedMatchesRecordRouting: routedMatches)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(record).write(to: directory.appendingPathComponent(Self.recordName))
        print(
            "Qwen4 next-layer prediction: \(passes.count) one-token passes, \(decode.count) decode; "
                + "own router's top \(topK) is the routed set at \(ownMatches) of \(ownSteps) layer-steps; "
                + "routes equal the record's: \(routedMatches.map { "\($0)" } ?? "not recorded")")
        for item in record.recall {
            print(
                "Qwen4 next-layer prediction: \(item.variant), \(item.guesses) guesses: recall "
                    + String(format: "%.4f", item.recall) + " (\(item.found) of \(item.routed))")
        }
        return record
    }
}

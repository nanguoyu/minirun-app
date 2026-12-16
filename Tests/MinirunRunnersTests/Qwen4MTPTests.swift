import Foundation
import MLX
import MLXBridge
import XCTest

@testable import MinirunKit
@testable import MinirunRunners
@testable import ModelAdapters

/// The fixture's MTP head. The fixture checkpoint carries only a few of the
/// head's tensors, so the head is assembled from the fixture's own pieces:
/// its QSA layer (layer 3, with its MoE), the final mixer as the head's
/// mixer, and seeded 8-bit fusion matrices. Its routed experts are A's
/// `mtp00` tiles, the store's unit after the decoder layers, where the
/// store streams or holds them; otherwise layer 3's. Its drafts are an
/// untrained head's: the gate is that whatever it drafts, the ids and every
/// step's scores are the decode loop's.
enum Qwen4MTPFixture {
    /// Returns the bytes of the head's layer mapped clean: some when the
    /// model maps its resident weights and `mapsLayer`, otherwise 0.
    @discardableResult
    static func install(on model: Qwen4Model, mapsLayer: Bool = false) throws -> Int {
        let config = model.config
        let D = config.hiddenSize
        let S = config.hyperConnectionCount
        guard let spec = model.plan.layers.last(where: { $0.kind == .sparseAttention }) else {
            throw Qwen4ModelFixture.Failure("the fixture has no QSA layer")
        }
        var mapped = 0
        let layer = try model.loadLayer(spec, mergeResident: mapsLayer, mappedBytes: &mapped)
        let mixer = try model.loadFinalMixer()
        func affine(_ seed: UInt64) throws -> AffineWeights {
            let w = MLXRandom.normal([D, D], key: MLXRandom.key(seed)) * 0.03
            let q = quantized(w, groupSize: 64, bits: 8)
            return try AffineWeights(
                packed: q.wq, scales: q.scales.asType(.bfloat16),
                biases: q.biases!.asType(.bfloat16), groupSize: 64, bits: 8)
        }
        let dtype: DType = .bfloat16
        let unit =
            model.container.mtpExpertUnits.first.flatMap { model.experts.isResident ? nil : $0 }
            ?? Qwen4Manifest.layerUnit(spec.index)
        // A unit scale in either convention.
        let folded = model.container.behaviour.normConvention == .folded
        func norm(_ count: Int) -> MLXArray {
            folded ? MLXArray.ones([count], dtype: dtype) : MLXArray.zeros([count], dtype: dtype)
        }
        let weights = Qwen4MTPHeadWeights(
            embeddingNorm: norm(D), hiddenNorm: norm(S * D), fcEmbedding: try affine(71),
            fcHidden: try affine(72), layer: layer, mixer: mixer, unit: unit, bytes: 0)
        model.installMTPHead(weights)
        return mapped
    }
}

/// MTP on against MTP off on the fixture: the verify pass row for row
/// against decode steps, the rollback by replay, and whole turns through
/// ``Qwen4Conversation`` and ``Qwen4ChatSession`` (`docs/design/qwen4-mtp.md`
/// section 6).
final class Qwen4MTPTests: XCTestCase {
    private let stops = [1_023, 1_022]
    private static var scratch: URL?
    private static var containers: [String: URL] = [:]

    override class func setUp() {
        super.setUp()
        do {
            let root = try Qwen4ModelFixture.makeScratch("mtp")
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

    /// One configuration of the model the gate covers.
    struct Variant: CustomStringConvertible {
        var layout: String
        var dtype: DType
        var residency: Qwen4Residency
        var readAhead: Bool
        var held: Int

        var description: String {
            "\(layout) \(dtype) \(residency)\(readAhead ? " read-ahead" : "")"
                + (held > 0 ? " held\(held)" : "")
        }
    }

    static var variants: [Variant] {
        var result = [Variant]()
        for layout in ["a", "b"] {
            for dtype in [DType.bfloat16, .float32] {
                for residency in Qwen4Residency.rungs {
                    result.append(
                        Variant(
                            layout: layout, dtype: dtype, residency: residency, readAhead: false,
                            held: 0))
                    if !residency.pinsLayerDense || !residency.pinsHead {
                        result.append(
                            Variant(
                                layout: layout, dtype: dtype, residency: residency,
                                readAhead: true, held: 0))
                    }
                    if residency == .layerDenseAndHead {
                        for held in [2, 4] {
                            result.append(
                                Variant(
                                    layout: layout, dtype: dtype, residency: residency,
                                    readAhead: false, held: held))
                        }
                    }
                }
            }
        }
        return result
    }

    private func model(
        _ variant: Variant, verifyRows: Int = 6, head: Bool = true, mapsClean: Bool = false
    ) throws -> Qwen4Model {
        var options = Qwen4ModelOptions()
        options.mapsCleanResidentTensors = mapsClean
        options.activationDType = variant.dtype
        options.rowDequantization = variant.dtype == .float32 ? .float32 : .scaleDType
        options.residency = variant.residency
        options.verifyRows = verifyRows
        options.heldExpertsPerLayer = variant.held
        // A pool wide enough for the union of the widest pass's rows.
        options.expertPoolSlots = 3 * 2 * verifyRows
        if variant.readAhead {
            options.streamSchedule = Qwen4StreamSchedule(
                readAheadBytes: 64 << 20, headWindowTiles: 2, readsInFlight: 2)
        }
        let model = try Qwen4Model(
            container: Qwen4Container(directory: try XCTUnwrap(Self.containers[variant.layout])),
            options: options)
        if head { try Qwen4MTPFixture.install(on: model, mapsLayer: mapsClean) }
        return model
    }

    private static func sameBits(_ a: [Float], _ b: [Float]) -> Bool {
        a.count == b.count && zip(a, b).allSatisfy { $0.bitPattern == $1.bitPattern }
    }

    // MARK: - The verify pass

    /// Forced drafts (every one right, every one wrong, and right to a
    /// seeded depth) at every width from 1 to 5, both verify forms, every
    /// rung, with and without read-ahead and held experts, BF16 and float32:
    /// every emitted id's logits are the decode loop's bit for bit, and so
    /// are the ids; after the walk the state decodes on as the loop's does.
    func testEveryVerifyRowIsTheDecodeStepBitForBit() throws {
        let tokens = 11
        for variant in Self.variants {
            let reference = try Qwen4ModelFixture.reference(variant.layout)
            let model = try model(variant, head: false)
            var start = try model.makeState()
            let first = try model.prefill(reference.prompt, state: &start, passTokens: 5)
            var loopState = start
            var ids = [first.greedyTokenID]
            var logits = [first.logits]
            while ids.count < tokens + 3 {
                let step = try model.decode(ids.last!, state: &loopState)
                ids.append(step.greedyTokenID)
                logits.append(step.logits)
            }
            let vocabulary = model.config.vocabularySize
            for mode in Qwen4VerifyMode.allCases {
                for width in 1...5 {
                    for pattern in ["all", "none", "mixed"] {
                        var seed: UInt64 = 0x51ED + UInt64(width)
                        var state = start
                        var cursor = 0
                        while cursor < tokens {
                            let drafts = Swift.min(width - 1, tokens - cursor)
                            var right = drafts
                            if pattern == "none" { right = 0 }
                            if pattern == "mixed" {
                                seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                                right = Int((seed >> 33) % UInt64(drafts + 1))
                            }
                            var fed = [ids[cursor]]
                            if drafts > 0 {
                                for i in 1...drafts {
                                    let truth = ids[cursor + i]
                                    fed.append(i <= right ? truth : (truth + 1) % vocabulary)
                                }
                            }
                            let step = try model.verify(fed, state: &state, mode: mode)
                            var taken = 0
                            while taken < fed.count - 1, fed[taken + 1] == step.greedy[taken] {
                                taken += 1
                            }
                            XCTAssertEqual(taken, right, "\(variant) \(mode) K=\(width) \(pattern)")
                            for j in 0...taken {
                                let index = cursor + 1 + j
                                XCTAssertEqual(step.greedy[j], ids[index], "\(variant) \(mode) K=\(width)")
                                XCTAssertTrue(
                                    Self.sameBits(step.logits[j], logits[index]),
                                    "\(variant) \(mode) K=\(width) \(pattern): row \(j) at token \(index)")
                            }
                            try model.rollback(&state, keeping: taken + 1, after: step)
                            XCTAssertEqual(state.position, start.position + cursor + taken + 1)
                            cursor += taken + 1
                        }
                        // The rolled-back state decodes on as the loop's.
                        let next = try model.decode(ids[cursor], state: &state)
                        XCTAssertTrue(
                            Self.sameBits(next.logits, logits[cursor + 1]),
                            "\(variant) \(mode) K=\(width) \(pattern): after the walk")
                    }
                }
            }
        }
    }

    /// The replayed Gated DeltaNet state and the kept PLE state are the
    /// decode loop's, array for array.
    func testARolledBackStateIsTheDecodeLoopsState() throws {
        for layout in ["a", "b"] {
            let reference = try Qwen4ModelFixture.reference(layout)
            let model = try model(
                Variant(layout: layout, dtype: .float32, residency: .floor, readAhead: false, held: 0),
                head: false)
            var state = try model.makeState()
            let first = try model.prefill(reference.prompt, state: &state)
            var loop = state
            var ids = [first.greedyTokenID]
            for _ in 0..<3 { ids.append(try model.decode(ids.last!, state: &loop).greedyTokenID) }
            // Rows: the pending id, two right drafts, one wrong.
            let step = try model.verify(
                [ids[0], ids[1], ids[2], (ids[3] + 1) % model.config.vocabularySize], state: &state)
            try model.rollback(&state, keeping: 3, after: step)
            XCTAssertEqual(state.position, loop.position)
            func same(_ a: MLXArray?, _ b: MLXArray?, _ what: String) {
                guard let a, let b else { return XCTAssertTrue(a == nil && b == nil, what) }
                XCTAssertEqual(a.shape, b.shape, what)
                XCTAssertTrue(
                    Self.sameBits(
                        a.asType(.float32).asArray(Float.self), b.asType(.float32).asArray(Float.self)),
                    what)
            }
            for (index, (mine, theirs)) in zip(state.layers, loop.layers).enumerated() {
                switch (mine, theirs) {
                case (.gatedDeltaNet(let a?), .gatedDeltaNet(let b?)):
                    same(a.recurrent, b.recurrent, "\(layout) layer \(index) recurrent")
                    same(a.convInputs, b.convInputs, "\(layout) layer \(index) convolution")
                case (.sparseAttention(let a), .sparseAttention(let b)):
                    same(a.keys, b.keys, "\(layout) layer \(index) keys")
                    same(a.values, b.values, "\(layout) layer \(index) values")
                    same(a.groupKeys, b.groupKeys, "\(layout) layer \(index) group keys")
                default:
                    XCTFail("\(layout) layer \(index): the states differ in kind")
                }
            }
            same(state.ple.convolution, loop.ple.convolution, "\(layout) PLE")
            XCTAssertEqual(state.ple.ngram.previous, loop.ple.ngram.previous, layout)
        }
    }

    // MARK: - Whole turns

    private func encoded(_ steps: [Qwen4StepScore]) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(steps)
    }

    /// Two turns of a conversation at every depth the runner drafts to against the
    /// decode loop: the same ids, step scores byte for byte, finish reasons,
    /// positions and pending id; the head's cache covers every consumed
    /// position. With the head's own drafts, and with drafts forced right to
    /// a seeded depth so that accepted runs end at every row.
    func testATurnWithMTPIsTheDecodeLoopsTurn() throws {
        let second = [17, 401, 9, 33, 250]
        for variant in Self.variants where variant.readAhead || variant.held > 0
            || variant.residency == .floor || variant.residency == .everything
        {
            let reference = try Qwen4ModelFixture.reference(variant.layout)
            let model = try model(variant)
            // Free turns that stop at a fixture id the loop generates, so a
            // stop lands inside a cycle, and at the limit.
            let off = try Qwen4Conversation(model: model, passTokens: 4, stopTokenIDs: stops)
            let offTurn1 = try off.respond(to: reference.prompt, maxNewTokens: 17)
            let stopID = offTurn1.generatedTokenIDs[9]
            let offStopped = try Qwen4Conversation(
                model: model, passTokens: 4, stopTokenIDs: [stopID, stops[1]])
            let offStop = try offStopped.respond(to: reference.prompt, maxNewTokens: 40)
            let offTurn2 = try off.respond(to: second, maxNewTokens: 13)
            for depth in 1...Qwen4MTPPlan.maximumDepth {
                for forced in [false, true] {
                    let name = "\(variant) depth \(depth)\(forced ? " forced drafts" : "")"
                    let on = try Qwen4Conversation(model: model, passTokens: 4, stopTokenIDs: stops)
                    on.mtpDepth = depth
                    if forced { on.mtpDraftOverride = Self.oracle(off, seed: UInt64(depth)) }
                    let turn1 = try on.respond(to: reference.prompt, maxNewTokens: 17)
                    XCTAssertEqual(turn1.generatedTokenIDs, offTurn1.generatedTokenIDs, name)
                    XCTAssertEqual(try encoded(turn1.steps), try encoded(offTurn1.steps), name)
                    XCTAssertEqual(turn1.finishReason, offTurn1.finishReason, name)
                    XCTAssertEqual(turn1.endPosition, offTurn1.endPosition, name)
                    XCTAssertNotNil(turn1.mtp, name)
                    let turn2 = try on.respond(to: second, maxNewTokens: 13)
                    XCTAssertEqual(turn2.generatedTokenIDs, offTurn2.generatedTokenIDs, name)
                    XCTAssertEqual(try encoded(turn2.steps), try encoded(offTurn2.steps), name)
                    XCTAssertEqual(on.consumedTokenIDs, off.consumedTokenIDs, name)
                    XCTAssertEqual(on.pendingTokenID, off.pendingTokenID, name)
                    let head = try XCTUnwrap(on.mtpState, name)
                    XCTAssertEqual(
                        head.verifiedPositions + head.pendingRows, on.state.position, name)
                    if forced {
                        let cycles = try XCTUnwrap(turn1.mtp).cycles + (turn2.mtp?.cycles ?? [])
                        XCTAssertGreaterThan(cycles.reduce(0) { $0 + $1.accepted }, 0, name)
                    }

                    let stopped = try Qwen4Conversation(
                        model: model, passTokens: 4, stopTokenIDs: [stopID, stops[1]])
                    stopped.mtpDepth = depth
                    let stop = try stopped.respond(to: reference.prompt, maxNewTokens: 40)
                    XCTAssertEqual(stop.generatedTokenIDs, offStop.generatedTokenIDs, name)
                    XCTAssertEqual(stop.finishReason, offStop.finishReason, name)
                    XCTAssertEqual(stop.endPosition, offStop.endPosition, name)
                    XCTAssertEqual(try encoded(stop.steps), try encoded(offStop.steps), name)
                }
            }
        }
    }

    /// A turn and its continuation with MTP on a model whose resident
    /// weights, the head's layer among them, are mapped clean from the
    /// container: the ids and every step's scores of the same turns on a
    /// model that reads them, at every depth, with the head's drafts and
    /// with drafts forced right.
    func testATurnWithMTPIsTheSameWithTheResidentWeightsMapped() throws {
        let second = [17, 401, 9, 33, 250]
        for layout in ["a", "b"] {
            for held in [0, 2] {
                let variant = Variant(
                    layout: layout, dtype: .bfloat16, residency: .layerDenseAndHead,
                    readAhead: false, held: held)
                let reference = try Qwen4ModelFixture.reference(layout)
                let read = try model(variant, head: false)
                try Qwen4MTPFixture.install(on: read)
                let mapped = try model(variant, head: false, mapsClean: true)
                let headLayerMapped = try Qwen4MTPFixture.install(on: mapped, mapsLayer: true)
                XCTAssertEqual(read.mappedResidentBytes, 0, "\(variant)")
                XCTAssertGreaterThan(mapped.mappedResidentBytes, 0, "\(variant)")
                XCTAssertGreaterThan(headLayerMapped, 0, "\(variant): the head's layer maps")
                for depth in 1...Qwen4MTPPlan.maximumDepth {
                    for forced in [false, true] {
                        let name = "\(variant) depth \(depth)\(forced ? " forced drafts" : "")"
                        let off = try Qwen4Conversation(
                            model: read, passTokens: 4, stopTokenIDs: stops)
                        let a = try Qwen4Conversation(model: read, passTokens: 4, stopTokenIDs: stops)
                        let b = try Qwen4Conversation(
                            model: mapped, passTokens: 4, stopTokenIDs: stops)
                        a.mtpDepth = depth
                        b.mtpDepth = depth
                        if forced {
                            _ = try off.respond(to: reference.prompt, maxNewTokens: 17)
                            _ = try off.respond(to: second, maxNewTokens: 13)
                            a.mtpDraftOverride = Self.oracle(off, seed: UInt64(depth))
                            b.mtpDraftOverride = Self.oracle(off, seed: UInt64(depth))
                        }
                        for (prompt, tokens) in [(reference.prompt, 17), (second, 13)] {
                            let x = try a.respond(to: prompt, maxNewTokens: tokens)
                            let y = try b.respond(to: prompt, maxNewTokens: tokens)
                            XCTAssertEqual(y.generatedTokenIDs, x.generatedTokenIDs, name)
                            XCTAssertEqual(try encoded(y.steps), try encoded(x.steps), name)
                            XCTAssertEqual(y.finishReason, x.finishReason, name)
                            XCTAssertNotNil(y.mtp, name)
                        }
                    }
                }
            }
        }
    }

    /// Drafts the MTP-off conversation's ids right up to a seeded depth.
    static func oracle(_ off: Qwen4Conversation, seed: UInt64) -> (_ head: [Int], _ position: Int) -> [Int] {
        var truth = off.consumedTokenIDs
        if let pending = off.pendingTokenID { truth.append(pending) }
        var state = seed
        return { head, position in
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            let right = Int((state >> 33) % UInt64(head.count + 1))
            return head.indices.map { i in
                let at = position + 1 + i
                guard i < right, at < truth.count else { return head[i] }
                return truth[at]
            }
        }
    }

    /// The chat's session with MTP: the same ids as without, a stop between
    /// two cycles leaves a state the next turn continues, and the observer
    /// sees every emitted id once, in order.
    func testTheChatSessionWithMTPStopsBetweenCyclesAndContinues() throws {
        for layout in ["a", "b"] {
            let reference = try Qwen4ModelFixture.reference(layout)
            let variant = Variant(
                layout: layout, dtype: .bfloat16, residency: .layerDenseAndHead, readAhead: false,
                held: 0)
            let model = try model(variant)
            let off = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
            let offTurn1 = try off.respond(
                model: model, to: reference.prompt, maxNewTokens: 12, passTokens: 4)
            let offTurn2 = try off.respond(model: model, to: [17, 401, 9], maxNewTokens: 9, passTokens: 4)

            struct Stop: Error {}
            let on = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
            var seen = [Int]()
            var cycles = 0
            let observer = Qwen4ChatSession.Observer(
                checkpoint: { if seen.count >= 6 { throw Stop() } },
                token: { index, token, _ in
                    XCTAssertEqual(index, seen.count)
                    seen.append(token)
                },
                cycle: { _, _, _ in cycles += 1 })
            XCTAssertThrowsError(
                try on.respond(
                    model: model, to: reference.prompt, maxNewTokens: 12, passTokens: 4, mtpDepth: 3,
                    observer: observer))
            XCTAssertTrue(on.isUsable, layout)
            XCTAssertGreaterThan(cycles, 0, layout)
            XCTAssertEqual(seen, Array(offTurn1.generatedTokenIDs.prefix(seen.count)), layout)
            XCTAssertEqual(on.pendingTokenID, seen.last, layout)

            // MTP off: the same stop at the same id.
            let offStopped = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
            var offSeen = [Int]()
            XCTAssertThrowsError(
                try offStopped.respond(
                    model: model, to: reference.prompt, maxNewTokens: 12, passTokens: 4,
                    observer: Qwen4ChatSession.Observer(
                        checkpoint: { if offSeen.count >= seen.count { throw Stop() } },
                        token: { _, token, _ in offSeen.append(token) })))
            XCTAssertEqual(offSeen, seen, layout)
            let next = try on.respond(
                model: model, to: [17, 401, 9], maxNewTokens: 9, passTokens: 4, mtpDepth: 2)
            let offNext = try offStopped.respond(
                model: model, to: [17, 401, 9], maxNewTokens: 9, passTokens: 4)
            XCTAssertEqual(next.generatedTokenIDs, offNext.generatedTokenIDs, layout)
            XCTAssertEqual(next.endPosition, offNext.endPosition, layout)
            XCTAssertEqual(on.consumedTokenIDs, offStopped.consumedTokenIDs, layout)

            // Whole turns: the same as without MTP.
            let whole = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
            let turn1 = try whole.respond(
                model: model, to: reference.prompt, maxNewTokens: 12, passTokens: 4, mtpDepth: 3)
            let turn2 = try whole.respond(
                model: model, to: [17, 401, 9], maxNewTokens: 9, passTokens: 4, mtpDepth: 1)
            XCTAssertEqual(turn1.generatedTokenIDs, offTurn1.generatedTokenIDs, layout)
            XCTAssertEqual(turn2.generatedTokenIDs, offTurn2.generatedTokenIDs, layout)
            XCTAssertEqual(turn2.endPosition, offTurn2.endPosition, layout)
            XCTAssertEqual(turn1.mtp?.depth, 3, layout)
        }
    }

    /// The chat's session, the App's path, with a margin gate and the draft
    /// head's rows: whole turns and a turn stopped between two cycles and
    /// continued emit the decode loop's ids, on a streamed head (A at the
    /// floor) and a resident one (B at dense and head), and each turn
    /// records the gate and rows it drafted with.
    func testTheChatSessionWithTheGateAndTheDraftHeadIsTheDecodeLoop() throws {
        struct Stop: Error {}
        for (layout, residency) in [("a", Qwen4Residency.floor), ("b", .layerDenseAndHead)] {
            let reference = try Qwen4ModelFixture.reference(layout)
            let model = try model(
                Variant(layout: layout, dtype: .bfloat16, residency: residency, readAhead: false, held: 0))
            let rows = model.container.headLayout.geometry.rows
            let off = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
            let offTurn1 = try off.respond(
                model: model, to: reference.prompt, maxNewTokens: 12, passTokens: 4)
            let offTurn2 = try off.respond(model: model, to: [17, 401, 9], maxNewTokens: 9, passTokens: 4)
            for gate in [Qwen4MTPGate.anemll, Qwen4MTPGate(thresholds: [0, 0]), .calibrated] {
                for draftRows in [nil, rows] {
                    let name = "\(layout) gate \(gate) rows \(draftRows.map(String.init) ?? "all")"
                    let whole = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
                    let turn1 = try whole.respond(
                        model: model, to: reference.prompt, maxNewTokens: 12, passTokens: 4,
                        mtpDepth: 3, mtpGate: gate, mtpDraftHeadRows: draftRows)
                    let turn2 = try whole.respond(
                        model: model, to: [17, 401, 9], maxNewTokens: 9, passTokens: 4, mtpDepth: 3,
                        mtpGate: gate, mtpDraftHeadRows: draftRows)
                    XCTAssertEqual(turn1.generatedTokenIDs, offTurn1.generatedTokenIDs, name)
                    XCTAssertEqual(turn2.generatedTokenIDs, offTurn2.generatedTokenIDs, name)
                    XCTAssertEqual(turn2.endPosition, offTurn2.endPosition, name)
                    XCTAssertEqual(whole.consumedTokenIDs, off.consumedTokenIDs, name)
                    let mtp = try XCTUnwrap(turn1.mtp, name)
                    XCTAssertEqual(mtp.gate, gate, name)
                    XCTAssertEqual(mtp.draftHeadRows, draftRows, name)
                    let cycles = mtp.cycles + (turn2.mtp?.cycles ?? [])
                    XCTAssertFalse(cycles.isEmpty, name)
                    XCTAssertTrue(cycles.allSatisfy { $0.margins?.count == $0.drafted }, name)
                    for cycle in cycles {
                        let margins = cycle.margins ?? []
                        for i in 0..<Swift.max(0, cycle.drafted - 1) {
                            XCTAssertGreaterThanOrEqual(margins[i], gate.thresholds[i], name)
                        }
                    }

                    // Stopped between two cycles, then continued.
                    let stopped = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
                    var seen = [Int]()
                    XCTAssertThrowsError(
                        try stopped.respond(
                            model: model, to: reference.prompt, maxNewTokens: 12, passTokens: 4,
                            mtpDepth: 3, mtpGate: gate, mtpDraftHeadRows: draftRows,
                            observer: Qwen4ChatSession.Observer(
                                checkpoint: { if seen.count >= 5 { throw Stop() } },
                                token: { _, token, _ in seen.append(token) })),
                        name)
                    XCTAssertTrue(stopped.isUsable, name)
                    XCTAssertEqual(seen, Array(offTurn1.generatedTokenIDs.prefix(seen.count)), name)
                    let offStopped = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
                    var offSeen = [Int]()
                    XCTAssertThrowsError(
                        try offStopped.respond(
                            model: model, to: reference.prompt, maxNewTokens: 12, passTokens: 4,
                            observer: Qwen4ChatSession.Observer(
                                checkpoint: { if offSeen.count >= seen.count { throw Stop() } },
                                token: { _, token, _ in offSeen.append(token) })),
                        name)
                    let next = try stopped.respond(
                        model: model, to: [17, 401, 9], maxNewTokens: 9, passTokens: 4, mtpDepth: 3,
                        mtpGate: gate, mtpDraftHeadRows: draftRows)
                    let offNext = try offStopped.respond(
                        model: model, to: [17, 401, 9], maxNewTokens: 9, passTokens: 4)
                    XCTAssertEqual(next.generatedTokenIDs, offNext.generatedTokenIDs, name)
                    XCTAssertEqual(next.endPosition, offNext.endPosition, name)
                    XCTAssertEqual(stopped.consumedTokenIDs, offStopped.consumedTokenIDs, name)
                }
            }
        }
    }

    /// The phase summary attributes output head compute, MTP draft and MTP
    /// rollback as balanced inside terms with display names and descriptions.
    func testPhaseSummaryAttributesHeadComputeDraftAndRollback() throws {
        XCTAssertEqual(RunPhaseTermName.displayName(for: RunPhaseTermName.mtpDraft), "MTP draft")
        XCTAssertEqual(RunPhaseTermName.displayName(for: RunPhaseTermName.mtpRollback), "MTP rollback")
        XCTAssertNotNil(RunPhaseTermName.description(for: RunPhaseTermName.mtpDraft))
        XCTAssertNotNil(RunPhaseTermName.description(for: RunPhaseTermName.mtpRollback))

        let reference = try Qwen4ModelFixture.reference("a")
        let variant = Variant(
            layout: "a", dtype: .bfloat16, residency: .layerDenseAndHead, readAhead: false, held: 0)
        let model = try model(variant)
        let session = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
        var summaries = [RunPhaseSummary]()
        let observer = Qwen4ChatSession.Observer(
            passCompleted: { prefill, passes, seconds, timings, _ in
                if let summary = Qwen4RunEngine.phaseSummary(
                    prefill: prefill, passIndex: summaries.count, passes: passes,
                    seconds: seconds, timings: timings)
                {
                    summaries.append(summary)
                }
            })
        let turn = try session.respond(
            model: model, to: reference.prompt, maxNewTokens: 10, passTokens: 4, mtpDepth: 2,
            observer: observer)
        XCTAssertGreaterThan(summaries.count, 1)
        let decodeSummaries = summaries.filter { $0.passKind == .decode }
        XCTAssertFalse(decodeSummaries.isEmpty)
        for split in summaries {
            XCTAssertTrue(split.isBalanced, "\(split)")
            XCTAssertGreaterThan(split.unattributedSeconds, 0, "\(split)")
            XCTAssertGreaterThan(split.seconds(of: RunPhaseTermName.outputHeadCompute) ?? 0, 0, "\(split)")
        }
        for split in decodeSummaries {
            XCTAssertGreaterThan(split.seconds(of: RunPhaseTermName.mtpDraft) ?? 0, 0, "\(split)")
        }
        let hadRejection = (turn.mtp?.cycles ?? []).contains { $0.accepted < $0.drafted }
        if hadRejection {
            XCTAssertTrue(
                decodeSummaries.contains { ($0.seconds(of: RunPhaseTermName.mtpRollback) ?? 0) > 0 },
                "rejected drafts must attribute non-zero mtpRollback seconds")
        }
    }

    // MARK: - Dynamic depth: the margin gate and the draft head's rows

    /// The gate's rule and its text form.
    func testTheGateLetsAChainOnOnlyAboveItsThresholds() throws {
        let gate = Qwen4MTPGate.anemll
        XCTAssertEqual(gate.deepest, 5)
        XCTAssertTrue(gate.continues(after: 1, margin: 0.6))
        XCTAssertFalse(gate.continues(after: 1, margin: 0.59))
        XCTAssertTrue(gate.continues(after: 2, margin: 0.6))
        XCTAssertFalse(gate.continues(after: 3, margin: 1.39))
        XCTAssertTrue(gate.continues(after: 4, margin: 1.4))
        XCTAssertFalse(gate.continues(after: 5, margin: 100), "past the deepest chain")
        XCTAssertFalse(gate.continues(after: 0, margin: 100))
        XCTAssertEqual(Qwen4MTPGate("anemll"), gate)
        XCTAssertEqual(Qwen4MTPGate("0.6/0.6/1.4/1.4"), gate)
        XCTAssertEqual(Qwen4MTPGate("0.6_0.6_1.4_1.4"), gate)
        XCTAssertEqual(Qwen4MTPGate("calibrated"), Qwen4MTPGate("5/5/5/5"))
        XCTAssertEqual(Qwen4MTPGate(gate.description), gate)
        XCTAssertEqual(Qwen4MTPGate("2")?.deepest, 2)
        XCTAssertNil(Qwen4MTPGate(""))
        XCTAssertNil(Qwen4MTPGate("0.6/x"))
        XCTAssertNil(Qwen4MTPGate("inf"))
    }

    /// A draft's margin: the arg max's logit minus the largest other one,
    /// 0 at a tie (where the arg max takes the lower id, as the greedy rule
    /// does).
    func testTheGreedyMarginIsTheTopTwoLogitsDifference() throws {
        let values: [Float] = [1, 5, 3, 5, 2, 0, 9, 1, -4, -2, -3, -8]
        for dtype in [DType.float32, .bfloat16] {
            let logits = MLXArray(values, [3, 4]).asType(dtype)
            let chosen = try Qwen4Head.greedyWithMarginGPU(logits)
            XCTAssertEqual(chosen.ids, [1, 2, 1], "\(dtype)")
            XCTAssertEqual(chosen.ids, try Qwen4Head.greedyGPU(logits), "\(dtype)")
            XCTAssertEqual(chosen.margins, [0, 7, 1], "\(dtype)")
        }
        XCTAssertThrowsError(
            try Qwen4Head.greedyWithMarginGPU(MLXArray([1, Float.nan] as [Float], [1, 2])))
    }

    /// The draft head's rows on every rung that keeps the head or streams
    /// it, with and without read-ahead windows: its logits are the whole
    /// head's first columns bit for bit, its arg max an id among them, and
    /// only whole head tiles fewer than the vocabulary are taken (the
    /// vocabulary's rows are the whole head).
    func testTheDraftHeadRowsAreTheWholeHeadsFirstColumns() throws {
        for layout in ["a", "b"] {
            for (residency, readAhead) in [
                (Qwen4Residency.floor, false), (.floor, true), (.layerDenseAndHead, false),
            ] {
                let variant = Variant(
                    layout: layout, dtype: .bfloat16, residency: residency, readAhead: readAhead,
                    held: 0)
                let model = try model(variant, head: false)
                let tileRows = model.container.headLayout.geometry.rows
                let vocabulary = model.config.vocabularySize
                XCTAssertLessThan(tileRows, vocabulary, "the fixture's head has one tile")
                let hidden = (MLXRandom.normal([1, model.config.hiddenSize], key: MLXRandom.key(7)))
                    .asType(.bfloat16)
                let whole = try model.headLogitsOutsideCycle(hidden)
                XCTAssertEqual(whole.shape, [1, vocabulary])
                // One tile of a read-ahead window of two, and the whole head.
                for rows in [tileRows, vocabulary] {
                    let name = "\(variant) \(rows) rows"
                    let subset = try model.headLogitsOutsideCycle(hidden, rows: rows)
                    XCTAssertEqual(subset.shape, [1, rows], name)
                    XCTAssertTrue(
                        Self.sameBits(
                            subset.asType(.float32).asArray(Float.self),
                            whole[0..., 0..<rows].asType(.float32).asArray(Float.self)),
                        name)
                    let chosen = try Qwen4Head.greedyWithMarginGPU(subset)
                    XCTAssertLessThan(chosen.ids[0], rows, name)
                }
                XCTAssertThrowsError(try model.validatedDraftHeadRows(tileRows + 1), "\(variant)")
                XCTAssertThrowsError(try model.validatedDraftHeadRows(tileRows / 2), "\(variant)")
                XCTAssertNil(try model.validatedDraftHeadRows(vocabulary), "\(variant)")
                XCTAssertNil(try model.validatedDraftHeadRows(nil), "\(variant)")
                XCTAssertEqual(try model.validatedDraftHeadRows(tileRows), tileRows, "\(variant)")
            }
        }
    }

    /// Depth 0 to 5, each with neither and with both of Anemll's gate and
    /// the draft head's rows, on a streamed head (A at the floor) and a
    /// resident one (B at dense and head): two turns emit the decode loop's
    /// ids and step scores byte for byte, every chain stays within its depth
    /// and its gate's deepest, and every draft of the row subset is an id
    /// among its rows.
    /// Depth 5 verifies 6 rows, where MLX's affine products leave the vector
    /// kernel (``Qwen4VerifyMode/batched``), so it runs the row-by-row form;
    /// depth 4's 5 rows are the batched form's widest
    /// (`testEveryVerifyRowIsTheDecodeStepBitForBit`).
    func testDepthsZeroToFiveWithTheGateAndTheDraftHeadEmitTheDecodeLoopsIDs() throws {
        let second = [17, 401, 9, 33, 250]
        for (layout, residency) in [("a", Qwen4Residency.floor), ("b", .layerDenseAndHead)] {
            do {
                let variant = Variant(
                    layout: layout, dtype: .bfloat16, residency: residency, readAhead: false,
                    held: 0)
                let reference = try Qwen4ModelFixture.reference(layout)
                let model = try model(variant)
                let rows = model.container.headLayout.geometry.rows
                let off = try Qwen4Conversation(model: model, passTokens: 4, stopTokenIDs: stops)
                let offTurn1 = try off.respond(to: reference.prompt, maxNewTokens: 17)
                let offTurn2 = try off.respond(to: second, maxNewTokens: 13)
                let settings: [(Qwen4MTPGate?, Int?)] = [(nil, nil), (.anemll, rows)]
                for depth in 0...5 {
                    for (gate, draftRows) in depth == 0 ? Array(settings.prefix(1)) : settings {
                        let name =
                            "\(variant) depth \(depth) gate \(gate?.description ?? "none") "
                            + "rows \(draftRows.map(String.init) ?? "all")"
                        let on = try Qwen4Conversation(model: model, passTokens: 4, stopTokenIDs: stops)
                        on.mtpDepth = depth
                        on.mtpGate = gate
                        on.mtpDraftHeadRows = draftRows
                        if depth == 5 { on.mtpVerifyMode = .rows }
                        var drafted = [Int]()
                        on.mtpDraftOverride = { drafts, _ in
                            drafted += drafts
                            return drafts
                        }
                        let turn1 = try on.respond(to: reference.prompt, maxNewTokens: 17)
                        let turn2 = try on.respond(to: second, maxNewTokens: 13)
                        XCTAssertEqual(turn1.generatedTokenIDs, offTurn1.generatedTokenIDs, name)
                        XCTAssertEqual(try encoded(turn1.steps), try encoded(offTurn1.steps), name)
                        XCTAssertEqual(turn2.generatedTokenIDs, offTurn2.generatedTokenIDs, name)
                        XCTAssertEqual(try encoded(turn2.steps), try encoded(offTurn2.steps), name)
                        XCTAssertEqual(turn2.endPosition, offTurn2.endPosition, name)
                        XCTAssertEqual(on.consumedTokenIDs, off.consumedTokenIDs, name)
                        guard depth > 0 else {
                            XCTAssertNil(turn1.mtp, name)
                            continue
                        }
                        let cycles = try XCTUnwrap(turn1.mtp, name).cycles + (turn2.mtp?.cycles ?? [])
                        XCTAssertEqual(turn1.mtp?.depth, depth, name)
                        XCTAssertEqual(turn1.mtp?.gate, gate, name)
                        XCTAssertEqual(turn1.mtp?.draftHeadRows, draftRows, name)
                        let deepest = Swift.min(depth, gate?.deepest ?? depth)
                        XCTAssertTrue(cycles.allSatisfy { $0.drafted <= deepest }, name)
                        XCTAssertTrue(cycles.allSatisfy { $0.margins?.count == $0.drafted }, name)
                        XCTAssertFalse(drafted.isEmpty, name)
                        if let draftRows {
                            XCTAssertTrue(drafted.allSatisfy { $0 < draftRows }, name)
                        }
                    }
                }
            }
        }
    }

    /// The gate stops each chain after the first draft whose margin is under
    /// its threshold, and only there: a gate no margin passes drafts one id a
    /// cycle, a gate every margin passes drafts to the depth, and a gate at
    /// the median first-draft margin does both. Every gate emits the decode
    /// loop's ids.
    func testTheMarginGateStopsEachChainWhereItsMarginFalls() throws {
        let depth = 3
        let tokens = 24
        for layout in ["a", "b"] {
            let reference = try Qwen4ModelFixture.reference(layout)
            let model = try model(
                Variant(
                    layout: layout, dtype: .bfloat16, residency: .layerDenseAndHead,
                    readAhead: false, held: 0))
            let off = try Qwen4Conversation(model: model, passTokens: 4, stopTokenIDs: stops)
            let offTurn = try off.respond(to: reference.prompt, maxNewTokens: tokens)
            func run(_ gate: Qwen4MTPGate?) throws -> [Qwen4MTPCycle] {
                let on = try Qwen4Conversation(model: model, passTokens: 4, stopTokenIDs: stops)
                on.mtpDepth = depth
                on.mtpGate = gate
                let turn = try on.respond(to: reference.prompt, maxNewTokens: tokens)
                XCTAssertEqual(turn.generatedTokenIDs, offTurn.generatedTokenIDs, "\(layout) \(gate?.description ?? "none")")
                XCTAssertEqual(try encoded(turn.steps), try encoded(offTurn.steps), layout)
                return try XCTUnwrap(turn.mtp).cycles
            }
            let free = try run(nil)
            let firsts = free.compactMap { $0.margins?.first }.sorted()
            XCTAssertFalse(firsts.isEmpty, layout)
            XCTAssertTrue(firsts.allSatisfy { $0 >= 0 }, layout)
            let median = firsts[firsts.count / 2]
            let never = Qwen4MTPGate(thresholds: [.greatestFiniteMagnitude, .greatestFiniteMagnitude])
            let always = Qwen4MTPGate(thresholds: [0, 0])
            let middle = Qwen4MTPGate(thresholds: [median, median])
            var short = [String: Int]()
            for (name, gate) in [("never", never), ("always", always), ("middle", middle)] {
                let cycles = try run(gate)
                // The prefill's id, then each cycle's: the depth a cycle may
                // reach is what the reply's limit leaves.
                var emitted = 1
                for (index, cycle) in cycles.enumerated() {
                    let reach = Swift.min(depth, tokens - emitted - 1, gate.deepest)
                    emitted += cycle.emitted
                    let margins = try XCTUnwrap(cycle.margins, "\(layout) \(name)")
                    let what = "\(layout) \(name) cycle \(index): \(margins), reach \(reach)"
                    XCTAssertEqual(margins.count, cycle.drafted, what)
                    XCTAssertLessThanOrEqual(cycle.drafted, Swift.max(reach, 0), what)
                    for i in 0..<Swift.max(0, cycle.drafted - 1) {
                        XCTAssertGreaterThanOrEqual(margins[i], gate.thresholds[i], what)
                    }
                    // A chain shorter than it may reach stopped at its last
                    // draft's margin.
                    if cycle.drafted >= 1, cycle.drafted < reach {
                        short[name, default: 0] += 1
                        XCTAssertLessThan(
                            margins[cycle.drafted - 1], gate.thresholds[cycle.drafted - 1], what)
                    }
                }
                switch name {
                case "never": XCTAssertTrue(cycles.allSatisfy { $0.drafted <= 1 }, layout)
                case "always": XCTAssertEqual(short[name, default: 0], 0, layout)
                default: break
                }
            }
            if firsts.first! < median {
                XCTAssertGreaterThan(short["middle", default: 0], 0, layout)
            }
        }
    }

    /// Native MTP fallback counters and release lifecycle: when `nativePass` is
    /// absent (or `draftHeadRows != nil`), `mtpPass` cleanly falls back to MLX
    /// and emits identical greedy IDs, and `releaseNativeVerifyRows()` /
    /// `releaseNativeDecode()` / `setLoadsMTPHead(false)` leave `nativeMTPBytes`
    /// at zero.
    func testNativeMTPFallbackAndReleaseLifecycle() throws {
        let reference = try Qwen4ModelFixture.reference("a")
        let variant = Variant(
            layout: "a", dtype: .bfloat16, residency: .layerDenseAndHead, readAhead: false, held: 2)
        let baseline = try model(variant)
        let off = try Qwen4Conversation(model: baseline, passTokens: 4, stopTokenIDs: stops)
        let offTurn = try off.respond(to: reference.prompt, maxNewTokens: 10)

        let m = try model(variant)
        // With nativeDecode off, neither nativeMTPPasses nor nativeMTPFallbackPasses increments.
        let onMLX = try Qwen4Conversation(model: m, passTokens: 4, stopTokenIDs: stops)
        onMLX.mtpDepth = 2
        let mlxTurn = try onMLX.respond(to: reference.prompt, maxNewTokens: 10)
        XCTAssertEqual(mlxTurn.generatedTokenIDs, offTurn.generatedTokenIDs)
        XCTAssertEqual(m.nativeMTPPasses, 0)
        XCTAssertEqual(m.nativeMTPFallbackPasses, 0)
        XCTAssertEqual(m.nativeMTPBytes, 0)

        // Calling mtpDraftChain with nativeDecode enabled while nativePass == nil
        // falls back cleanly to MLX and records fallback passes without failing.
        m.setNativeDecode(true)
        var mtpState = try m.makeMTPState(depth: 2)
        let streams = MLXRandom.normal(
            [1, m.config.hyperConnectionCount * m.config.hiddenSize], key: MLXRandom.key(777)
        ).asType(.bfloat16)
        eval(streams)
        m.mtpRecord(&mtpState, streams: streams, consumed: [reference.prompt[0]])
        m.mtpResolve(&mtpState, next: reference.prompt[1])
        let chain = try m.mtpDraftChain(&mtpState, depth: 2)
        XCTAssertEqual(chain.drafts.count, 2)
        XCTAssertGreaterThanOrEqual(m.nativeMTPFallbackPasses, 2)
        XCTAssertEqual(m.nativeMTPPasses, 0)

        m.releaseNativeVerifyRows()
        XCTAssertEqual(m.nativeMTPBytes, 0)
        m.releaseNativeDecode()
        XCTAssertEqual(m.nativeMTPBytes, 0)
        try m.setLoadsMTPHead(false)
        XCTAssertEqual(m.nativeMTPBytes, 0)
    }
}

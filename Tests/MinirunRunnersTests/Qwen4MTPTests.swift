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
    static func install(on model: Qwen4Model) throws {
        let config = model.config
        let D = config.hiddenSize
        let S = config.hyperConnectionCount
        guard let spec = model.plan.layers.last(where: { $0.kind == .sparseAttention }) else {
            throw Qwen4ModelFixture.Failure("the fixture has no QSA layer")
        }
        let layer = try model.loadLayer(spec)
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

    private func model(_ variant: Variant, verifyRows: Int = 6, head: Bool = true) throws
        -> Qwen4Model
    {
        var options = Qwen4ModelOptions()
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
        if head { try Qwen4MTPFixture.install(on: model) }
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
}

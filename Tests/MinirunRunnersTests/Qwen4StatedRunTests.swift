import Foundation
import MLX
import MinirunKit
import XCTest

@testable import MinirunRunners
@testable import ModelAdapters

/// The stated Qwen4 run: on the fixture always, on a real container only
/// when `MINIRUN_QWEN4_ARTIFACT` names one (run it through a built bundle
/// with `xcrun xctest`, because `xcodebuild test` does not forward the
/// environment and would skip it silently).
final class Qwen4StatedRunTests: XCTestCase {
    private static var scratch: URL?
    private static var containers: [String: URL] = [:]

    override class func setUp() {
        super.setUp()
        do {
            let root = try Qwen4ModelFixture.makeScratch("stated-run")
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

    func testTheFixtureRunGivesTheReferenceIdsAndARecord() throws {
        for layout in ["a", "b"] {
            let reference = try Qwen4ModelFixture.reference(layout)
            var options = Qwen4ModelOptions()
            options.activationDType = .float32
            options.rowDequantization = .float32
            let out = try XCTUnwrap(Self.scratch).appendingPathComponent("records-\(layout)")
            let policy = Qwen4MemoryPolicy(
                name: "fixture", transientExecutionBytes: 1, mlxCacheBytes: 64 << 20,
                maximumPositions: 64, statedPassTokens: 16, rollbackWindow: 0)
            let configuration = Qwen4StatedRun.Configuration(
                containerDirectory: try XCTUnwrap(Self.containers[layout]),
                promptTokenIDs: reference.prompt, newTokens: reference.generated.count,
                rung: .floor, policy: policy, options: options,
                expectedTokenIDs: reference.generated, outputDirectory: out)
            let record = try Qwen4StatedRun.run(configuration)
            // The plan stated before the run, from the container alone, is the
            // one the run was held to.
            XCTAssertEqual(try Qwen4StatedRun.plan(for: configuration), record.plan, layout)
            XCTAssertEqual(record.generatedTokenIDs, reference.generated, layout)
            XCTAssertEqual(record.matchesExpected, true, layout)
            XCTAssertEqual(record.decodeSeconds.count, reference.generated.count - 1)
            XCTAssertEqual(record.layout, layout == "a" ? "mlx-vlm" : "mlx-lm")
            XCTAssertEqual(record.qsaTieRule, layout == "a" ? "higher" : "lower")
            XCTAssertEqual(
                record.decodeReadsPerToken.experts, UInt64(4 * 2 * reference.expertBytes), layout)
            XCTAssertEqual(record.expertTilesRead["decode"], 3 * 4 * 2 * (reference.generated.count - 1))
            XCTAssertLessThanOrEqual(record.decodeReadsPerToken.total, record.plan.readBytesPerToken)
            XCTAssertGreaterThan(record.mlxPeakBytes, 0)
            let written = try FileManager.default.contentsOfDirectory(atPath: out.path)
            XCTAssertEqual(written.count, 1)
            let decoded = try JSONDecoder().decode(
                Qwen4StatedRun.Record.self,
                from: Data(contentsOf: out.appendingPathComponent(written[0])))
            XCTAssertEqual(decoded.generatedTokenIDs, reference.generated)
            let times = "open \(record.openSeconds) s, prefill \(record.prefillSeconds) s"
            let decode = "decode \(record.decodeSeconds) s"
            let reads = "\(record.decodeReadsPerToken.total) B a decode token"
            let experts = "experts \(record.decodeReadsPerToken.experts)"
            let peak = "peak footprint \(record.peakFootprintBytes ?? 0) B"
            print("Qwen4 fixture \(layout) stated run: \(times), \(decode), \(reads) (\(experts)), \(peak)")
        }
    }

    /// The plan's read-ahead and head windows give the serial run's record:
    /// the same ids and the same steps, byte for byte, at both streaming
    /// rungs; the reader held no more than the plan prices, and the plan's
    /// read-ahead and window are in its required bytes.
    func testThePlansReadAheadGivesTheSerialRunsSteps() throws {
        for layout in ["a", "b"] {
            let reference = try Qwen4ModelFixture.reference(layout)
            for rung in [Qwen4MemoryRung.floor, .layerDense] {
                func run(depth: Int?, window: Int?) throws -> Qwen4StatedRun.Record {
                    var policy = Self.fixturePolicy
                    policy.statedReadAheadDepth = depth
                    policy.statedHeadWindowTiles = window
                    return try Qwen4StatedRun.run(
                        Qwen4StatedRun.Configuration(
                            containerDirectory: try XCTUnwrap(Self.containers[layout]),
                            promptTokenIDs: reference.prompt, newTokens: reference.generated.count,
                            rung: rung, policy: policy, options: Qwen4ModelOptions(),
                            stopsAtEndOfSequence: false))
                }
                let label = "\(layout) \(rung.rawValue)"
                let serial = try run(depth: 0, window: 1)
                XCTAssertNil(serial.streamReadAhead, label)
                XCTAssertEqual(serial.plan.streamSchedule, .serial, label)
                for (depth, window) in [(nil, nil), (1, 1), (0, 2), (1, nil)] as [(Int?, Int?)] {
                    let streamed = try run(depth: depth, window: window)
                    let what = "\(label) depth \(depth.map(String.init) ?? "plan") window "
                        + (window.map(String.init) ?? "plan")
                    XCTAssertEqual(streamed.generatedTokenIDs, serial.generatedTokenIDs, what)
                    XCTAssertEqual(streamed.steps, serial.steps, what)
                    XCTAssertEqual(streamed.decodeReadsPerToken, serial.decodeReadsPerToken, what)
                    XCTAssertEqual(
                        streamed.plan.requiredBytes,
                        serial.plan.requiredBytes + streamed.plan.readAheadBytes
                            + UInt64(streamed.plan.headWindowTiles - 1)
                            * serial.plan.headTileBufferBytes, what)
                    if streamed.plan.readAheadBytes > 0 {
                        let ahead = try XCTUnwrap(streamed.streamReadAhead, what)
                        XCTAssertEqual(ahead.boundBytes, streamed.plan.readAheadBytes, what)
                        XCTAssertLessThanOrEqual(ahead.peakAheadBytes, ahead.boundBytes, what)
                    } else {
                        XCTAssertNil(streamed.streamReadAhead, what)
                    }
                    print(
                        "Qwen4 fixture \(what): window \(streamed.plan.headWindowTiles), depth "
                            + "\(streamed.plan.readAheadDepth), \(streamed.plan.readAheadBytes) B "
                            + "ahead, held at most \(streamed.streamReadAhead?.peakAheadBytes ?? 0) B")
                }
            }
        }
    }

    func testTheEnvironmentNamesTheRunOrNothing() throws {
        XCTAssertNil(try Qwen4StatedRun.Configuration.load(environment: [:]))
        XCTAssertThrowsError(
            try Qwen4StatedRun.Configuration.load(environment: ["MINIRUN_QWEN4_ARTIFACT": "/x"]))
        let base = ["MINIRUN_QWEN4_ARTIFACT": "/x", "MINIRUN_QWEN4_PROMPT_IDS": "1, 2,3"]
        let plain = try XCTUnwrap(try Qwen4StatedRun.Configuration.load(environment: base))
        XCTAssertEqual(plain.promptTokenIDs, [1, 2, 3])
        XCTAssertEqual(plain.rung, .floor)
        XCTAssertEqual(plain.newTokens, 16)
        // The App reads expert tiles without their digests; so does a stated
        // run unless it asks for them.
        XCTAssertFalse(plain.options.verifiesTileDigests)
        XCTAssertEqual(plain.options.activationDType, .bfloat16)
        XCTAssertEqual(plain.policy, .mac)
        let stated = try XCTUnwrap(
            try Qwen4StatedRun.Configuration.load(
                environment: base.merging([
                    "MINIRUN_QWEN4_RUNG": "layer-dense-and-head", "MINIRUN_QWEN4_POLICY": "iphone",
                    "MINIRUN_QWEN4_EXPECTED_IDS": "7,8", "MINIRUN_QWEN4_TILE_DIGESTS": "1",
                    "MINIRUN_QWEN4_NEW_TOKENS": "2", "MINIRUN_QWEN4_EXPERT_SLOTS": "48",
                ]) { $1 }))
        XCTAssertEqual(stated.rung, .layerDenseAndHead)
        XCTAssertEqual(stated.policy, .iPhone8GB)
        XCTAssertEqual(stated.expectedTokenIDs, [7, 8])
        XCTAssertTrue(stated.options.verifiesTileDigests)
        XCTAssertEqual(stated.options.expertPoolSlots, 48)
        XCTAssertNil(plain.policy.statedReadAheadDepth)
        XCTAssertNil(plain.policy.statedHeadWindowTiles)
        let streams = try XCTUnwrap(
            try Qwen4StatedRun.Configuration.load(
                environment: base.merging([
                    "MINIRUN_QWEN4_READ_AHEAD": "0", "MINIRUN_QWEN4_HEAD_WINDOW": "16",
                ]) { $1 }))
        XCTAssertEqual(streams.policy.statedReadAheadDepth, 0)
        XCTAssertEqual(streams.policy.statedHeadWindowTiles, 16)
        let reads = try XCTUnwrap(
            try Qwen4StatedRun.Configuration.load(
                environment: base.merging([
                    "MINIRUN_QWEN4_READS_IN_FLIGHT": "2", "MINIRUN_QWEN4_STREAM_NOCACHE": "1",
                    "MINIRUN_QWEN4_EVICT_FILE_CACHE": "1",
                ]) { $1 }))
        XCTAssertEqual(reads.policy.statedReadsInFlight, 2)
        XCTAssertEqual(reads.policy.streamsBypassFileCache, true)
        XCTAssertTrue(reads.evictsFileCache)
        XCTAssertFalse(plain.evictsFileCache)
        XCTAssertEqual(plain.device, .gpu)
        XCTAssertNil(plain.forcedTokenIDs)
        // Stopping at the end of a turn is the default; fixed length is asked for.
        XCTAssertTrue(plain.stopsAtEndOfSequence)
        XCTAssertEqual(plain.freeStopRule, .endOfTurn)
        XCTAssertEqual(plain.stopTokenIDs, [248046, 248044])
        XCTAssertEqual(Set(plain.stopTokenIDs), Qwen4Tokenizer.stopTokenIDs)
        XCTAssertEqual(plain.followingTurns, [])
        let fixed = try XCTUnwrap(
            try Qwen4StatedRun.Configuration.load(
                environment: base.merging(["MINIRUN_QWEN4_STOP_AT_EOS": "0"]) { $1 }))
        XCTAssertFalse(fixed.stopsAtEndOfSequence)
        XCTAssertEqual(fixed.freeStopRule, .fixedLength)
        let cpu = try XCTUnwrap(
            try Qwen4StatedRun.Configuration.load(
                environment: base.merging([
                    "MINIRUN_QWEN4_DEVICE": "cpu", "MINIRUN_QWEN4_STOP_AT_EOS": "1",
                ]) { $1 }))
        XCTAssertEqual(cpu.device, .cpu)
        XCTAssertTrue(cpu.stopsAtEndOfSequence)

        // A second turn.
        let chat = try XCTUnwrap(
            try Qwen4StatedRun.Configuration.load(
                environment: base.merging([
                    "MINIRUN_QWEN4_NEW_TOKENS": "4", "MINIRUN_QWEN4_TURN2_IDS": "9, 10",
                ]) { $1 }))
        XCTAssertEqual(
            chat.followingTurns,
            [Qwen4StatedRun.FollowingTurn(inputTokenIDs: [9, 10], newTokens: 16)])
        // 3 prompt ids and 4 generated (the last of them carried into the
        // second turn), a closing id, 2 input ids and 16 generated, less the
        // last generated, which is never fed: 25.
        XCTAssertEqual(chat.conversationPositions, 3 + 4 + 1 + 2 + 16 - 1)
        let stated2 = try XCTUnwrap(
            try Qwen4StatedRun.Configuration.load(
                environment: base.merging([
                    "MINIRUN_QWEN4_TURN2_IDS": "9", "MINIRUN_QWEN4_TURN2_NEW_TOKENS": "5",
                    "MINIRUN_QWEN4_TURN2_EXPECTED_IDS": "1,2", "MINIRUN_QWEN4_TURN2_PASS_TOKENS": "1",
                ]) { $1 }))
        XCTAssertEqual(
            stated2.followingTurns,
            [.init(inputTokenIDs: [9], newTokens: 5, expectedTokenIDs: [1, 2], passTokens: 1)])
        let forced2 = try XCTUnwrap(
            try Qwen4StatedRun.Configuration.load(
                environment: base.merging([
                    "MINIRUN_QWEN4_TURN2_IDS": "9", "MINIRUN_QWEN4_TURN2_FORCED_IDS": "4,5,6",
                ]) { $1 }))
        XCTAssertEqual(forced2.followingTurns.first?.forcedTokenIDs, [4, 5, 6])
        XCTAssertEqual(forced2.followingTurns.first?.newTokens, 3)
        // Forced first turn, free second: stopping at the end of a turn
        // stated outright applies to the second.
        XCTAssertNoThrow(
            try Qwen4StatedRun.Configuration.load(
                environment: base.merging([
                    "MINIRUN_QWEN4_FORCED_IDS": "5", "MINIRUN_QWEN4_STOP_AT_EOS": "1",
                    "MINIRUN_QWEN4_TURN2_IDS": "9",
                ]) { $1 }))
        XCTAssertThrowsError(
            try Qwen4StatedRun.Configuration.load(
                environment: base.merging([
                    "MINIRUN_QWEN4_FORCED_IDS": "5", "MINIRUN_QWEN4_STOP_AT_EOS": "1",
                    "MINIRUN_QWEN4_TURN2_IDS": "9", "MINIRUN_QWEN4_TURN2_FORCED_IDS": "4",
                ]) { $1 }))
        for (key, value) in [
            ("MINIRUN_QWEN4_TURN2_NEW_TOKENS", "3"), ("MINIRUN_QWEN4_TURN2_FORCED_IDS", "1"),
        ] {
            XCTAssertThrowsError(
                try Qwen4StatedRun.Configuration.load(environment: base.merging([key: value]) { $1 }),
                "\(key) without MINIRUN_QWEN4_TURN2_IDS")
        }
        for (key, value) in [
            ("MINIRUN_QWEN4_TURN2_IDS", "1,z"), ("MINIRUN_QWEN4_TURN2_NEW_TOKENS", "0"),
            ("MINIRUN_QWEN4_TURN2_PASS_TOKENS", "0"), ("MINIRUN_QWEN4_TURN2_FORCED_IDS", "q"),
        ] {
            var environment = base
            environment["MINIRUN_QWEN4_TURN2_IDS"] = "9"
            environment[key] = value
            XCTAssertThrowsError(try Qwen4StatedRun.Configuration.load(environment: environment), key)
        }
        let forced = try XCTUnwrap(
            try Qwen4StatedRun.Configuration.load(
                environment: base.merging(["MINIRUN_QWEN4_FORCED_IDS": "5, 6,7"]) { $1 }))
        XCTAssertEqual(forced.forcedTokenIDs, [5, 6, 7])
        XCTAssertEqual(forced.newTokens, 3)
        let capped = try XCTUnwrap(
            try Qwen4StatedRun.Configuration.load(
                environment: base.merging([
                    "MINIRUN_QWEN4_FORCED_IDS": "5,6,7", "MINIRUN_QWEN4_NEW_TOKENS": "2",
                ]) { $1 }))
        XCTAssertEqual(capped.newTokens, 2)
        XCTAssertThrowsError(
            try Qwen4StatedRun.Configuration.load(
                environment: base.merging([
                    "MINIRUN_QWEN4_FORCED_IDS": "5", "MINIRUN_QWEN4_STOP_AT_EOS": "1",
                ]) { $1 }))
        for (key, value) in [
            ("MINIRUN_QWEN4_MTP", "1"), ("MINIRUN_QWEN4_RUNG", "mtp-dense"),
            ("MINIRUN_QWEN4_PROMPT_IDS", "1,x"), ("MINIRUN_QWEN4_NEW_TOKENS", "0"),
            ("MINIRUN_QWEN4_ACTIVATION", "f16"), ("MINIRUN_QWEN4_DEVICE", "metal"),
            ("MINIRUN_QWEN4_FORCED_IDS", "1,y"), ("MINIRUN_QWEN4_STOP_AT_EOS", "yes"),
            ("MINIRUN_QWEN4_READ_AHEAD", "-1"), ("MINIRUN_QWEN4_HEAD_WINDOW", "0"),
            ("MINIRUN_QWEN4_READS_IN_FLIGHT", "0"), ("MINIRUN_QWEN4_STREAM_NOCACHE", "yes"),
            ("MINIRUN_QWEN4_EVICT_FILE_CACHE", "2"),
        ] {
            XCTAssertThrowsError(
                try Qwen4StatedRun.Configuration.load(environment: base.merging([key: value]) { $1 }),
                key)
        }
    }

    // MARK: - Per-step scores, the CPU device and teacher forcing

    private static let fixturePolicy = Qwen4MemoryPolicy(
        name: "fixture", transientExecutionBytes: 1, mlxCacheBytes: 64 << 20,
        maximumPositions: 64, statedPassTokens: 16, rollbackWindow: 0)

    private static func options(_ dtype: DType) -> Qwen4ModelOptions {
        var options = Qwen4ModelOptions()
        options.activationDType = dtype
        options.rowDequantization = dtype == .float32 ? .float32 : .scaleDType
        return options
    }

    private func run(
        _ layout: String, dtype: DType = .float32, prompt: [Int]? = nil, newTokens: Int? = nil,
        device: Qwen4RunDevice = .gpu, forced: [Int]? = nil, stopsAtEndOfSequence: Bool = true,
        stopTokenIDs: [Int] = Qwen4StatedRun.stopTokenIDs, out: URL? = nil,
        following: [Qwen4StatedRun.FollowingTurn] = []
    ) throws -> Qwen4StatedRun.Record {
        let reference = try Qwen4ModelFixture.reference(layout)
        return try Qwen4StatedRun.run(
            .init(
                containerDirectory: try XCTUnwrap(Self.containers[layout]),
                promptTokenIDs: prompt ?? reference.prompt,
                newTokens: newTokens ?? forced?.count ?? reference.generated.count, rung: .floor,
                policy: Self.fixturePolicy, options: Self.options(dtype), outputDirectory: out,
                device: device, forcedTokenIDs: forced, stopsAtEndOfSequence: stopsAtEndOfSequence,
                stopTokenIDs: stopTokenIDs, followingTurns: following))
    }

    /// The fields a step has whether it was forced or not.
    private struct Shared: Equatable {
        let index, token, greedy, top1, top2, ties: Int
        let top1LogProbability, top2LogProbability, top1Logit, top2Logit, logSumExp, margin: Double
        let logitStep, marginSteps, marginULPs: Double?
        let top1IsNotToken: Bool

        init(_ s: Qwen4StepScore) {
            index = s.index
            token = s.token
            greedy = s.greedyTokenID
            top1 = s.top1
            top2 = s.top2
            ties = s.tiesAtTop
            top1LogProbability = s.top1LogProbability
            top2LogProbability = s.top2LogProbability
            top1Logit = s.top1Logit
            top2Logit = s.top2Logit
            logSumExp = s.logSumExp
            margin = s.margin
            logitStep = s.logitStep
            marginSteps = s.marginSteps
            marginULPs = s.marginULPs
            top1IsNotToken = s.top1IsNotToken
        }
    }

    func testAFreeRunRecordsEveryStepsTopTwo() throws {
        for layout in ["a", "b"] {
            let reference = try Qwen4ModelFixture.reference(layout)
            let record = try run(layout)
            XCTAssertEqual(record.generatedTokenIDs, reference.generated, layout)
            XCTAssertEqual(record.device, "gpu")
            XCTAssertEqual(record.finishReason, "length")
            XCTAssertNil(record.forcedTokenIDs)
            XCTAssertNil(record.top1EqualsForcedSteps)
            XCTAssertEqual(record.logProbabilityDType, "float32")
            XCTAssertEqual(record.steps.count, reference.generated.count)
            for (index, step) in record.steps.enumerated() {
                XCTAssertEqual(step.index, index)
                XCTAssertEqual(step.token, reference.generated[index])
                XCTAssertEqual(step.top1, reference.generated[index], "\(layout) step \(index)")
                XCTAssertFalse(step.top1IsNotToken)
                XCTAssertNotEqual(step.top2, step.top1)
                XCTAssertGreaterThanOrEqual(step.margin, 0)
                XCTAssertLessThanOrEqual(step.top1LogProbability, 0)
                // The reference's float64 logits, to float32 rounding.
                let logits = reference.logits[index].map(Double.init)
                for (id, value) in [(step.top1, step.top1Logit), (step.top2, step.top2Logit)] {
                    XCTAssertEqual(value, logits[id], accuracy: 1e-4 * Swift.max(1, abs(logits[id])))
                }
                XCTAssertNil(step.forcedRank)
                XCTAssertNil(step.top1IsForced)
            }
        }
    }

    /// Forcing the ids a free run chose gives that free run's steps exactly,
    /// in both activation dtypes.
    func testForcingTheFreeIdsReproducesTheFreeRunsSteps() throws {
        for layout in ["a", "b"] {
            for dtype in [DType.float32, .bfloat16] {
                let free = try run(layout, dtype: dtype)
                let forced = try run(layout, dtype: dtype, forced: free.generatedTokenIDs)
                let label = "\(layout) \(dtype)"
                XCTAssertEqual(forced.generatedTokenIDs, free.generatedTokenIDs, label)
                XCTAssertEqual(forced.forcedTokenIDs, free.generatedTokenIDs, label)
                XCTAssertEqual(forced.finishReason, "forced")
                XCTAssertEqual(forced.steps.map(Shared.init), free.steps.map(Shared.init), label)
                // A free run feeds the logits' arg max. In BF16 the fixture's
                // log-probabilities (near -5, a step of 1/32) can round two
                // logits one BF16 step apart (near 1.7, 1/128) to one value;
                // the log-probabilities' arg max is then the lower id, as the
                // references' sampler would take it, and the step says so.
                let ties = free.steps.filter(\.top1IsNotToken)
                if dtype == .float32 { XCTAssertTrue(ties.isEmpty, label) }
                for step in ties {
                    XCTAssertEqual(step.top1LogProbability, step.top2LogProbability, label)
                    XCTAssertGreaterThan(step.tiesAtTop, 1, label)
                    XCTAssertLessThan(step.top1, step.token, label)
                }
                print("Qwen4 fixture \(label): \(ties.count) of \(free.steps.count) steps feed an id "
                    + "the log-probabilities tie with a lower one")
                XCTAssertEqual(forced.top1EqualsForcedSteps, free.steps.count - ties.count, label)
                for step in forced.steps {
                    XCTAssertEqual(step.forcedTokenID, step.token)
                    XCTAssertEqual(step.forcedLogProbability, step.top1LogProbability)
                    XCTAssertEqual(step.top1IsForced, !step.top1IsNotToken)
                    let rank = try XCTUnwrap(step.forcedRank)
                    if step.top1IsNotToken {
                        XCTAssertGreaterThan(rank, 1, label)
                    } else {
                        XCTAssertEqual(rank, 1, label)
                    }
                }
                XCTAssertEqual(
                    forced.logProbabilityDType, dtype == .float32 ? "float32" : "bfloat16")
                if dtype == .bfloat16 {
                    for step in free.steps {
                        // BF16 logits: both log-probabilities sit on the logits' grid.
                        let step1 = try XCTUnwrap(step.logitStep)
                        XCTAssertEqual(
                            step.margin / step1, (step.margin / step1).rounded(), accuracy: 1e-9,
                            "\(label) step \(step.index) margin \(step.margin)")
                    }
                }
            }
        }
    }

    /// A forced id that is not the arg max is fed, and recorded with its rank.
    func testAForcedIdThatIsNotTheArgMaxIsFedAndRanked() throws {
        for layout in ["a", "b"] {
            let reference = try Qwen4ModelFixture.reference(layout)
            let free = try run(layout)
            let second = free.steps[1].top2
            XCTAssertNotEqual(second, free.generatedTokenIDs[1])
            let forced = try run(
                layout, forced: [free.generatedTokenIDs[0], second, free.generatedTokenIDs[2]])
            XCTAssertEqual(forced.steps.count, 3)
            XCTAssertEqual(forced.decodeSeconds.count, 2)
            // Steps 0 and 1 share the free run's prefix.
            XCTAssertEqual(Shared(forced.steps[0]), Shared(free.steps[0]), layout)
            let one = forced.steps[1]
            XCTAssertEqual(one.token, second)
            XCTAssertEqual(one.forcedTokenID, second)
            XCTAssertEqual(one.forcedRank, 2, layout)
            XCTAssertEqual(one.top1IsForced, false)
            XCTAssertTrue(one.top1IsNotToken)
            XCTAssertEqual(one.top1, free.steps[1].top1)
            XCTAssertEqual(one.forcedLogProbability, one.top2LogProbability)
            XCTAssertEqual(forced.top1EqualsForcedSteps, forced.steps[2].top1IsForced == true ? 2 : 1)
            // Step 2 saw the forced id: a free run whose prompt ends with it
            // computes the same position in its prefill.
            let prompt = reference.prompt + [free.generatedTokenIDs[0], second]
            let direct = try run(layout, prompt: prompt, newTokens: 1)
            let two = forced.steps[2]
            XCTAssertEqual(two.top1, direct.steps[0].top1, layout)
            XCTAssertEqual(two.top1LogProbability, direct.steps[0].top1LogProbability, accuracy: 1e-4)
            XCTAssertNotEqual(two.top1Logit, free.steps[2].top1Logit, layout)
            // An id deeper in the vector: its rank among the prefill's own
            // logits, ordered as the arg max orders them.
            let logits = try passLogits(layout, dtype: .float32, device: .gpu, ids: [0])[0]
            let order = logits.indices.sorted {
                logits[$0] > logits[$1] || (logits[$0] == logits[$1] && $0 < $1)
            }
            let tenth = order[9]
            let deep = try run(layout, newTokens: 1, forced: [tenth])
            XCTAssertEqual(deep.steps[0].forcedRank, 10, layout)
            XCTAssertEqual(deep.steps[0].token, tenth)
            XCTAssertEqual(deep.generatedTokenIDs, [free.generatedTokenIDs[0]])
        }
    }

    /// The whole run on MLX's CPU device gives the GPU's ids in float32; the
    /// logits of every pass are compared directly. In BF16 the run refuses the
    /// CPU, and the model's own BF16 passes on the two devices are measured
    /// here for the record.
    func testCPUAndGPURunsOfTheFixtureAgree() throws {
        for layout in ["a", "b"] {
            let reference = try Qwen4ModelFixture.reference(layout)
            let out = try XCTUnwrap(Self.scratch).appendingPathComponent("cpu-\(layout)")
            let cpu = try run(layout, device: .cpu, out: out)
            let gpu = try run(layout)
            XCTAssertEqual(cpu.device, "cpu")
            XCTAssertEqual(gpu.device, "gpu")
            XCTAssertEqual(cpu.generatedTokenIDs, gpu.generatedTokenIDs, layout)
            XCTAssertEqual(cpu.generatedTokenIDs, reference.generated, layout)
            XCTAssertEqual(
                try FileManager.default.contentsOfDirectory(atPath: out.path),
                ["qwen4-\(cpu.layout)-floor-cpu-\(cpu.steps.count)tok.json"])
            let topGap = zip(cpu.steps, gpu.steps).map {
                abs($0.top1LogProbability - $1.top1LogProbability)
            }.max() ?? 0
            XCTAssertLessThanOrEqual(topGap, 1e-5, layout)

            let ids = gpu.generatedTokenIDs
            for dtype in [DType.float32, .bfloat16] {
                let label = "\(layout) \(dtype)"
                let difference = Self.difference(
                    try passLogits(layout, dtype: dtype, device: .cpu, ids: ids),
                    try passLogits(layout, dtype: dtype, device: .gpu, ids: ids))
                print("Qwen4 fixture \(label) CPU against GPU, the same prefix: \(difference.summary)")
                if dtype == .float32 {
                    XCTAssertLessThanOrEqual(difference.relative, 1e-5, label)
                } else {
                    // MLX 0.31.1's CPU quantized product accumulates BF16 in
                    // BF16; see testTheCPUQuantizedProductAccumulatesBF16InBF16.
                    XCTAssertGreaterThan(difference.relative, 0.01, label)
                }
            }
            XCTAssertThrowsError(try run(layout, dtype: .bfloat16, device: .cpu), layout) {
                XCTAssertTrue("\($0)".contains("accumulates"), "\($0)")
            }
        }
    }

    private struct Difference {
        var largest: Float = 0
        var scale: Float = 0
        var differing = 0
        var total = 0
        var relative: Float { largest / Swift.max(scale, 1e-30) }
        var summary: String {
            "largest logit difference \(largest) (\(relative) of the largest logit \(scale)), "
                + "\(differing) of \(total) logits differ"
        }
    }

    private static func difference(_ a: [[Float]], _ b: [[Float]]) -> Difference {
        var result = Difference()
        for (x, y) in zip(a.joined(), b.joined()) {
            result.largest = Swift.max(result.largest, abs(x - y))
            result.scale = Swift.max(result.scale, abs(y))
            result.differing += x == y ? 0 : 1
            result.total += 1
        }
        return result
    }

    /// Why the CPU refuses BF16: on MLX 0.31.1, the release mlx-swift 0.31.4
    /// links, the CPU's affine quantized product of BF16 inputs takes the
    /// scalar `_qmm_t` (`simd::max_size<bfloat16_t>` is 1), whose accumulator
    /// is `T sum`, BF16. MLX 0.32.5, which the references run, accumulates in
    /// float there. The GPU accumulates in float. If this test fails, the
    /// linked MLX has changed and the refusal can be lifted.
    func testTheCPUQuantizedProductAccumulatesBF16InBF16() throws {
        let k = 2048
        let n = 64
        var seed: UInt64 = 0x5EED
        func next() -> Float {
            seed = seed &* 6364136223846793005 &+ 1442695040888963407
            return Float(Int64(bitPattern: seed >> 11) % 2001 - 1000) / 1000
        }
        let x = MLXArray((0..<k).map { _ in next() }, [1, k]).asType(.bfloat16)
        let w = MLXArray((0..<(n * k)).map { _ in next() }, [n, k]).asType(.bfloat16)
        for bits in [4, 5] {
            let (packed, scales, biases) = quantized(w, groupSize: 64, bits: bits)
            func product(_ dtype: DType, _ stream: StreamOrDevice) -> [Float] {
                quantizedMatmul(
                    x.asType(dtype), packed, scales: scales.asType(dtype),
                    biases: biases?.asType(dtype), groupSize: 64, bits: bits, stream: stream
                ).asType(.float32).asArray(Float.self)
            }
            let exact = product(.float32, .cpu)
            func error(_ values: [Float]) -> Float {
                zip(values, exact).map { abs($0 - $1) }.max()! / exact.map(abs).max()!
            }
            let cpu = error(product(.bfloat16, .cpu))
            let gpu = error(product(.bfloat16, .gpu))
            print(
                "affine \(bits)-bit product, BF16 against float32: CPU \(cpu), GPU \(gpu) of the "
                    + "largest output")
            XCTAssertLessThan(gpu, 0.01, "\(bits) bits")
            XCTAssertGreaterThan(cpu, 4 * gpu, "\(bits) bits")
        }
    }

    /// Every pass's logits on one device, feeding `ids` after the prompt.
    private func passLogits(
        _ layout: String, dtype: DType, device: Qwen4RunDevice, ids: [Int]
    ) throws -> [[Float]] {
        let reference = try Qwen4ModelFixture.reference(layout)
        let directory = try XCTUnwrap(Self.containers[layout])
        return try Device.withDefaultDevice(device.mlxDevice) {
            let model = try Qwen4Model(
                container: try Qwen4Container(directory: directory), options: Self.options(dtype))
            var state = try model.makeState()
            var passes = [try model.prefill(reference.prompt, state: &state).logits]
            for id in ids.dropLast() {
                passes.append(try model.decode(id, state: &state).logits)
            }
            return passes
        }
    }

    func testAFreeRunStopsAtAStopIdUnlessFixedLengthIsAsked() throws {
        let reference = try Qwen4ModelFixture.reference("b")
        // 755 first appears at index 2 of B's fixture answer.
        let stop = reference.generated[2]
        XCTAssertEqual(reference.generated.firstIndex(of: stop), 2)
        // On by default.
        let stopped = try run("b", stopTokenIDs: [stop])
        XCTAssertEqual(stopped.generatedTokenIDs, Array(reference.generated.prefix(3)))
        XCTAssertEqual(stopped.finishReason, "eos")
        XCTAssertTrue(stopped.stopsAtEndOfSequence)
        XCTAssertEqual(stopped.stopRule, .endOfTurn)
        XCTAssertEqual(stopped.stopTokenIDs, [stop])
        XCTAssertEqual(stopped.decodeSeconds.count, 2)
        XCTAssertEqual(stopped.steps.count, 3)
        // The gate's fixed length, asked for: the same stop id runs to the count.
        let full = try run("b", stopsAtEndOfSequence: false, stopTokenIDs: [stop])
        XCTAssertEqual(full.generatedTokenIDs, reference.generated)
        XCTAssertEqual(full.finishReason, "length")
        XCTAssertEqual(full.stopRule, .fixedLength)
        // The stop id on the last allowed token still reads as `eos`.
        let last = try run("b", newTokens: 3, stopTokenIDs: [stop])
        XCTAssertEqual(last.finishReason, "eos")
        XCTAssertEqual(last.generatedTokenIDs.count, 3)
        // A forced run feeds its ids whatever they are.
        let forced = try run("b", forced: reference.generated, stopTokenIDs: [stop])
        XCTAssertEqual(forced.stopRule, .forced)
        XCTAssertEqual(forced.finishReason, "forced")
        XCTAssertEqual(forced.steps.count, reference.generated.count)
    }

    // MARK: - Continued chats

    private func conversation(
        _ layout: String, passTokens: Int? = 16, stopTokenIDs: [Int]
    ) throws -> Qwen4Conversation {
        let model = try Qwen4Model(
            container: try Qwen4Container(directory: try XCTUnwrap(Self.containers[layout])),
            options: Self.options(.float32))
        return try Qwen4Conversation(model: model, passTokens: passTokens, stopTokenIDs: stopTokenIDs)
    }

    /// The App's entry stops at the end-of-turn ids by default:
    /// `<|im_end|>` and `<|endoftext|>`, the tokenizer's stop ids.
    func testTheConversationStopsAtTheEndOfATurnByDefault() throws {
        XCTAssertEqual(Qwen4Conversation.endOfTurnTokenIDs, [248046, 248044])
        XCTAssertEqual(Set(Qwen4Conversation.endOfTurnTokenIDs), Qwen4Tokenizer.stopTokenIDs)
        XCTAssertEqual(Qwen4Conversation.endOfTurnTokenIDs[0], Qwen4Tokenizer.imEnd)

        let reference = try Qwen4ModelFixture.reference("b")
        let stop = reference.generated[2]
        let chat = try conversation("b", stopTokenIDs: [stop])
        XCTAssertEqual(chat.closingTokenID, stop)
        let first = try chat.respond(to: reference.prompt, maxNewTokens: 16)
        XCTAssertEqual(first.stopRule, .endOfTurn)
        XCTAssertEqual(first.finishReason, "eos")
        XCTAssertEqual(first.generatedTokenIDs, Array(reference.generated.prefix(3)))
        XCTAssertEqual(first.endPosition, reference.prompt.count + 2)
        XCTAssertEqual(chat.pendingTokenID, stop)
        // The model closed its answer: the next turn carries the stop id and
        // appends nothing.
        let second = try chat.respond(to: [5, 77], maxNewTokens: 2, stop: .fixedLength)
        XCTAssertEqual(second.carriedTokenIDs, [stop])
        XCTAssertEqual(second.closingTokenIDs, [])
        XCTAssertEqual(second.previousAnswerClosedBy, "model")
        XCTAssertEqual(second.fedTokenIDs, [stop, 5, 77])
        XCTAssertEqual(second.startPosition, first.endPosition)
        XCTAssertEqual(second.stopRule, .fixedLength)
        XCTAssertEqual(second.generatedTokenIDs.count, 2)
        XCTAssertEqual(second.finishReason, "length")
        XCTAssertEqual(second.index, 1)
        // A fixed-length answer the model did not close is closed before the
        // next turn, as the reference and the chat encoding do.
        let third = try chat.respond(to: [9], maxNewTokens: 1)
        let closedByModel = second.generatedTokenIDs.last == stop
        XCTAssertEqual(third.carriedTokenIDs, [second.generatedTokenIDs.last!])
        XCTAssertEqual(third.closingTokenIDs, closedByModel ? [] : [stop])
        XCTAssertEqual(third.previousAnswerClosedBy, closedByModel ? "model" : "appended")
        XCTAssertEqual(
            chat.consumedTokenIDs,
            reference.prompt + Array(reference.generated.prefix(2)) + second.fedTokenIDs
                + [second.generatedTokenIDs[0]] + third.fedTokenIDs)
        XCTAssertEqual(chat.state.position, chat.consumedTokenIDs.count)

        XCTAssertThrowsError(try chat.respond(to: [], maxNewTokens: 1))
        XCTAssertThrowsError(try chat.respond(to: [1], maxNewTokens: 0))
        XCTAssertThrowsError(try chat.respond(to: [1], maxNewTokens: 1, stop: .forced))
        XCTAssertThrowsError(try chat.respond(to: [1], maxNewTokens: 1, passTokens: 0))
    }

    /// A second turn continued from the first's state gives the steps of one
    /// prefill of the whole conversation, within the bound a prefill and a
    /// decode loop agree to, at every pass shape.
    func testAContinuedTurnEqualsOnePrefillOfTheWholeConversation() throws {
        let secondTurn = [5, 77, 901, 3, 640, 12, 300]
        for layout in ["a", "b"] {
            let reference = try Qwen4ModelFixture.reference(layout)
            // A stop id the fixture never generates: the first answer is
            // closed by the appended id.
            let closing = 1000
            XCTAssertFalse(reference.generated.contains(closing))
            for pass in [16, 3, 1] {
                let label = "\(layout), passes of \(pass)"
                let chat = try conversation(layout, passTokens: 16, stopTokenIDs: [closing])
                let first = try chat.respond(
                    to: reference.prompt, maxNewTokens: reference.generated.count)
                XCTAssertEqual(first.generatedTokenIDs, reference.generated, label)
                XCTAssertEqual(first.finishReason, "length", label)
                let second = try chat.respond(to: secondTurn, maxNewTokens: 4, passTokens: pass)
                XCTAssertEqual(second.closingTokenIDs, [closing], label)
                // Every fed id but the last in passes, then the last alone,
                // the publisher's `generate_step` shape.
                XCTAssertEqual(
                    second.passes, Self.passes(2 + secondTurn.count - 1, pass) + [1], label)

                // One prefill of the whole conversation, then the same ids.
                let whole = reference.prompt + reference.generated + [closing] + secondTurn
                XCTAssertEqual(chat.consumedTokenIDs.prefix(whole.count), whole[...], label)
                let model = chat.model
                var state = try model.makeState()
                var step = try model.prefill(whole, state: &state)
                for (index, continued) in second.steps.enumerated() {
                    let one = try Qwen4StepScore.score(
                        index: index, logits: step.logits, dtype: .float32,
                        greedy: step.greedyTokenID, fed: step.greedyTokenID, forced: nil)
                    XCTAssertEqual(continued.top1, one.top1, "\(label) step \(index)")
                    XCTAssertEqual(continued.top2, one.top2, "\(label) step \(index)")
                    for (x, y) in [
                        (continued.top1Logit, one.top1Logit), (continued.top2Logit, one.top2Logit),
                        (continued.top1LogProbability, one.top1LogProbability),
                    ] {
                        XCTAssertEqual(x, y, accuracy: 1e-5 * Swift.max(1, abs(y)), "\(label) step \(index)")
                    }
                    if index + 1 < second.steps.count {
                        step = try model.decode(continued.token, state: &state)
                    }
                }
                XCTAssertEqual(chat.state.position, state.position, label)
            }
        }
    }

    private static func passes(_ count: Int, _ pass: Int) -> [Int] {
        stride(from: 0, to: count, by: pass).map { Swift.min(pass, count - $0) }
    }

    /// The stated run's second turn: the record holds both turns, the plan
    /// is priced at the conversation's length, a forced second turn
    /// reproduces the free one's steps, and the name says what ran.
    func testAStatedRunContinuesASecondTurn() throws {
        let reference = try Qwen4ModelFixture.reference("a")
        let closing = 1000
        let secondTurn = [5, 77, 901, 3]
        let out = try XCTUnwrap(Self.scratch).appendingPathComponent("chat")
        let free = try run(
            "a", stopTokenIDs: [closing], out: out,
            following: [.init(inputTokenIDs: secondTurn, newTokens: 4)])
        XCTAssertEqual(free.turns.count, 2)
        XCTAssertEqual(free.generatedTokenIDs, reference.generated)
        XCTAssertEqual(free.turns[0].generatedTokenIDs, free.generatedTokenIDs)
        XCTAssertEqual(free.turns[0].steps, free.steps)
        let second = free.turns[1]
        XCTAssertEqual(second.inputTokenIDs, secondTurn)
        XCTAssertEqual(second.carriedTokenIDs, [reference.generated.last!])
        XCTAssertEqual(second.closingTokenIDs, [closing])
        XCTAssertEqual(second.steps.count, 4)
        XCTAssertEqual(second.decodeSeconds.count, 3)
        // Six fed ids: five in one block, then the last alone.
        XCTAssertEqual(second.passes, [5, 1])
        XCTAssertEqual(second.startPosition, reference.prompt.count + reference.generated.count - 1)
        XCTAssertEqual(second.endPosition, second.startPosition + 6 + 3)
        XCTAssertEqual(second.stopRule, .endOfTurn)
        XCTAssertGreaterThan(second.prefillReads.experts, 0)
        XCTAssertNil(free.allTurnsMatchExpected)
        // Priced at the fixture policy's stated 64 positions, which hold the
        // conversation's 14 + 6 + 1 + 4 + 4 - 1 = 28.
        XCTAssertEqual(free.conversationPositions, 64)
        XCTAssertGreaterThanOrEqual(64, second.endPosition + 1)

        let forced = try run(
            "a", forced: reference.generated, stopTokenIDs: [closing], out: out,
            following: [
                .init(
                    inputTokenIDs: secondTurn, newTokens: 4, expectedTokenIDs: second.generatedTokenIDs,
                    forcedTokenIDs: second.generatedTokenIDs, passTokens: 1)
            ])
        XCTAssertEqual(forced.turns[1].stopRule, .forced)
        XCTAssertEqual(forced.turns[1].passes, [1, 1, 1, 1, 1, 1])
        XCTAssertEqual(forced.turns[1].generatedTokenIDs, second.generatedTokenIDs)
        XCTAssertEqual(forced.turns[1].matchesExpected, true)
        XCTAssertEqual(forced.allTurnsMatchExpected, true)
        XCTAssertEqual(forced.turns[1].top1EqualsForcedSteps, 4)
        XCTAssertEqual(
            Set(try FileManager.default.contentsOfDirectory(atPath: out.path)),
            [
                "qwen4-\(free.layout)-floor-chat-6tok-4tok.json",
                "qwen4-\(free.layout)-floor-forced-chat-stepwise-6tok-4tok.json",
            ])
        let decoded = try JSONDecoder().decode(
            Qwen4StatedRun.Record.self,
            from: Data(
                contentsOf: out.appendingPathComponent("qwen4-\(free.layout)-floor-chat-6tok-4tok.json")))
        XCTAssertEqual(decoded.turns.map(\.generatedTokenIDs), free.turns.map(\.generatedTokenIDs))
        XCTAssertEqual(decoded.turns[1].steps, second.steps)
    }

    func testTheScoreFollowsTheReferencesRule() throws {
        // Float32: ties go to the lower id, and a rank orders ties by id.
        let flat = try Qwen4StepScore.score(
            index: 0, logits: [1, 3, 3, 2, 0], dtype: .float32, greedy: 1, fed: 3, forced: 3)
        XCTAssertEqual(flat.top1, 1)
        XCTAssertEqual(flat.top2, 2)
        XCTAssertEqual(flat.margin, 0)
        XCTAssertEqual(flat.tiesAtTop, 2)
        XCTAssertEqual(flat.forcedRank, 3)
        XCTAssertEqual(flat.top1IsForced, false)
        XCTAssertTrue(flat.top1IsNotToken)
        let tied = try Qwen4StepScore.score(
            index: 0, logits: [1, 3, 3, 2, 0], dtype: .float32, greedy: 1, fed: 2, forced: 2)
        XCTAssertEqual(tied.forcedRank, 2)
        let bottom = try Qwen4StepScore.score(
            index: 0, logits: [1, 3, 3, 2, 0], dtype: .float32, greedy: 1, fed: 4, forced: 4)
        XCTAssertEqual(bottom.forcedRank, 5)
        XCTAssertEqual(
            bottom.logSumExp, log(exp(1.0) + 2 * exp(3.0) + exp(2.0) + 1), accuracy: 1e-5)

        // BF16 logits between 16 and 32 sit on a 0.125 grid; so do their
        // log-probabilities, one step apart here.
        let bf16 = try Qwen4StepScore.score(
            index: 0, logits: [20, 20.125, 19.875], dtype: .bfloat16, greedy: 1, fed: 1, forced: nil)
        XCTAssertEqual(bf16.top1, 1)
        XCTAssertEqual(bf16.top2, 0)
        XCTAssertEqual(bf16.margin, 0.125)
        XCTAssertEqual(bf16.logitStep, 0.125)
        XCTAssertEqual(bf16.marginSteps, 1)
        // The reference's own rule counts in the log-probability's last place.
        let ownULP = try XCTUnwrap(Qwen4StepScore.ulp(abs(bf16.top2LogProbability), dtype: .bfloat16))
        XCTAssertEqual(bf16.marginULPs, 0.125 / ownULP)
        XCTAssertEqual(bf16.top1LogProbability * 8, (bf16.top1LogProbability * 8).rounded())
        XCTAssertNil(bf16.forcedRank)
        XCTAssertFalse(bf16.top1IsNotToken)
        XCTAssertEqual(Qwen4StepScore.ulp(28, dtype: .bfloat16), 0.125)
        XCTAssertEqual(Qwen4StepScore.ulp(0.75, dtype: .bfloat16), 1.0 / 256)
        XCTAssertNil(Qwen4StepScore.ulp(0, dtype: .bfloat16))

        // A value that is not BF16 is refused rather than rounded.
        XCTAssertThrowsError(
            try Qwen4StepScore.score(
                index: 0, logits: [20.01, 20], dtype: .bfloat16, greedy: 0, fed: 0, forced: nil))
        XCTAssertThrowsError(
            try Qwen4StepScore.score(
                index: 0, logits: [1, 2], dtype: .float32, greedy: 1, fed: 1, forced: 2))
    }

    func testTheRecordNamesTheDeviceAndForcing() throws {
        let out = try XCTUnwrap(Self.scratch).appendingPathComponent("names")
        let reference = try Qwen4ModelFixture.reference("a")
        let forced = try run("a", forced: Array(reference.generated.prefix(2)), out: out)
        XCTAssertEqual(
            try FileManager.default.contentsOfDirectory(atPath: out.path),
            ["qwen4-\(forced.layout)-floor-forced-2tok.json"])
    }

    /// The plan of the run the environment states, without the run: no weight
    /// is read and no model built. Its line `qwen4-plan-required-bytes <n>` is
    /// what a caller holds the available memory to before
    /// `testARealContainerRun`. Skips unless the environment names a
    /// container.
    func testThePlanOfARealContainerRun() throws {
        guard let configuration = try Qwen4StatedRun.Configuration.load() else {
            throw XCTSkip("MINIRUN_QWEN4_ARTIFACT is unset; no real container is touched")
        }
        let plan = try Qwen4StatedRun.plan(for: configuration)
        print(
            "Qwen4 plan at \(plan.rung.rawValue) under \(plan.policy.name): "
                + "\(plan.contextPositions) positions, passes of \(plan.passTokens) tokens "
                + "(\(plan.passLimit.rawValue), block \(plan.blockTokens)), "
                + "\(plan.expertPoolSlots) expert slots, \(plan.readBytesPerToken) B read a decode token, "
                + "head windows of \(plan.headWindowTiles) tiles, read-ahead depth \(plan.readAheadDepth) "
                + "(\(plan.readAheadBytes) B)")
        let container = try Qwen4Container(directory: configuration.containerDirectory)
        let census = try Qwen4ByteCensus(
            container: container,
            mapsCleanFiles: configuration.options.mapsCleanResidentTensors)
        let mapping = census.cleanMapping
        print(
            "Qwen4 clean mapping (internal storage: \(container.isOnInternalNonRemovableStorage)): "
                + "layer dense \(mapping.layerDenseBytes) of \(census.layerDenseBytes) B, "
                + "final mixer \(mapping.finalMixerBytes) of \(census.finalMixerBytes) B, "
                + "head \(mapping.headBytes) of \(census.headBytes) B, "
                + "MTP dense \(mapping.mtpDenseBytes) of \(census.mtpDenseBytes) B; the plan holds "
                + "\(plan.mappedResidentBytes) B mapped outside its \(plan.requiredBytes) B, "
                + "\(plan.heldExpertsPerLayer) experts a layer held")
        // What the machine must have: the footprint the plan states and the
        // mapped pages beside it.
        var required = plan.requiredBytes + plan.mappedResidentBytes
        if let arms = try Qwen4MTPArm.load(defaultTokens: configuration.newTokens) {
            let terms = Qwen4MTPPlan.terms(
                depth: Swift.max(1, arms.maximumDepth), plan: plan, census: census,
                config: container.config)
            print("Qwen4 plan with MTP at depth \(terms.depth): \(terms.bytes) B more")
            required += terms.bytes + census.cleanMapping.mtpDenseBytes
        }
        print("qwen4-plan-required-bytes \(required)")
    }

    /// The first real-container arm. Skips unless the environment names one.
    func testARealContainerRun() throws {
        // `MINIRUN_QWEN4_SESSION_ARM=1`: real-container `.qwen4session`
        // persistence verification across MLX and native GDN state.
        if let sessionArm = try Qwen4SessionPersistenceArm.loadPersistence() {
            try Qwen4SessionPersistenceArm.runPersistence(sessionArm)
            return
        }
        // `MINIRUN_QWEN4_THINKING_SWITCH_ARM=1`: 4-level thinking-switch
        // comparison (baseline full re-prefill vs opt-in continuation).
        if let thinkingArm = try Qwen4SessionPersistenceArm.loadThinkingSwitch() {
            try Qwen4SessionPersistenceArm.runThinkingSwitch(thinkingArm)
            return
        }
        // `MINIRUN_QWEN4_PRODUCT_CHAT=1`: a two-turn chat through the App's
        // entry over the same container instead (`Qwen4ProductChatArm`).
        if let chat = try Qwen4ProductChatArm.load() {
            try Qwen4ProductChatArm.run(chat)
            return
        }
        // `MINIRUN_QWEN4_RESIDUE=<n>`: n new chats one after another through
        // the App's entry, and what each released one leaves
        // (`Qwen4ResidueArm`).
        if let residue = try Qwen4ResidueArm.load() {
            try Qwen4ResidueArm.run(residue)
            return
        }
        guard let configuration = try Qwen4StatedRun.Configuration.load() else {
            throw XCTSkip("MINIRUN_QWEN4_ARTIFACT is unset; no real container is touched")
        }
        // `MINIRUN_QWEN4_GPU_TIMELINE`, `MINIRUN_QWEN4_XCTRACE`: what the GPU
        // did in every pass below (`Qwen4PassProbe`).
        let probe = try Qwen4PassProbe.load()
        try probe?.begin()
        defer {
            for line in probe?.finish() ?? [] { print(line) }
        }
        // `MINIRUN_QWEN4_NEXT_LAYER_PREDICTION=1`: every layer's routes and
        // the predictors of them, recorded from the stated run's own passes
        // (`Qwen4NextLayerPredictionArm`). The arms below get the
        // configuration without it.
        var armed = configuration
        let prediction = try Qwen4NextLayerPredictionArm.load()
        if let prediction {
            armed.preparesModel = { try prediction.attach(to: $0) }
        }
        // `MINIRUN_QWEN4_PERF_STATES=1`: the GPU's clock over each decode
        // pass, an interval from the FMA sample after the pass before it to
        // the one after it, then over the same probe made once more on the
        // run's model after the run (`Qwen4PerfStateSampler`).
        let kept = KeptModel()
        #if os(macOS)
            let sampler = try Qwen4PerfStateSampler.load()
            if let sampler {
                kept.sampler = sampler
                let prepares = armed.preparesModel
                armed.preparesModel = { model in
                    try prepares?(model)
                    kept.model = model
                    model.fmaSampleTrace = { _ in
                        kept.samples += 1
                        kept.sampler?.mark("pass \(kept.samples + 1)")
                    }
                }
                sampler.begin()
            }
        #endif
        defer { kept.model = nil }
        let record = try Qwen4StatedRun.run(armed)
        if let prediction {
            let predicted = try prediction.finish(stated: record)
            XCTAssertNotEqual(
                predicted.routedMatchesRecordRouting, false,
                "next-layer prediction: the routes it saw are not the record's")
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        print(String(decoding: try encoder.encode(record), as: UTF8.self))
        for turn in record.turns {
            if let matches = turn.matchesExpected {
                XCTAssertTrue(matches, "turn \(turn.index + 1) generated \(turn.generatedTokenIDs)")
            }
        }
        // The native pass allocated no more than it counts, and counts no
        // more than the plan priced.
        if let native = record.nativeDecode {
            XCTAssertLessThanOrEqual(native.allocatedBytes ?? .max, native.addedBytes)
            XCTAssertLessThanOrEqual(UInt64(native.addedBytes), native.plannedBytes)
            // A run whose steps took the native pass read memory once after
            // a turn's last decode step.
            if native.steps > 0 {
                XCTAssertTrue(record.turns.contains { $0.nativeReadProbe != nil }, "no read probe")
            }
            for turn in record.turns {
                guard let probe = turn.nativeReadProbe else { continue }
                for line in Self.probeLines(probe, label: "turn \(turn.index + 1)") { print(line) }
            }
        }
        // Each decode pass's FMA sample, MLX's pass and the native pass's:
        // its rate, and its host and GPU seconds over the pass's.
        func median(_ values: [Double]) -> Double {
            let sorted = values.sorted()
            return (sorted[(sorted.count - 1) / 2] + sorted[sorted.count / 2]) / 2
        }
        for turn in record.turns {
            let lines = (turn.decodePassLines ?? []).filter { $0.fmaSample?.gigaFMAsPerSecond != nil }
            let rates = lines.compactMap { $0.fmaSample?.gigaFMAsPerSecond }
            guard let low = rates.min(), let high = rates.max() else { continue }
            let host = lines.compactMap { line in line.fmaSample?.hostSeconds.map { $0 / line.passSeconds } }
            let gpu = lines.compactMap { line in line.fmaSample.map { $0.gpuSeconds / line.passSeconds } }
            print(
                "qwen4-fma-sample turn \(turn.index + 1): \(rates.count) of "
                    + "\(turn.decodePassLines?.count ?? 0) decode passes, 10^9 FMAs a second median "
                    + String(format: "%.0f, least %.0f, most %.0f", median(rates), low, high)
                    + String(
                        format: "; over the pass's seconds, host median %.2f%%, most %.2f%%, GPU median %.2f%%",
                        100 * (host.isEmpty ? .nan : median(host)), 100 * (host.max() ?? .nan),
                        100 * median(gpu)))
        }
        // The native held walk's passes from the fourth decode pass on:
        // where the time between its command buffers went, median a pass.
        for turn in record.turns {
            let walks = (turn.decodePassLayers ?? []).dropFirst(3).compactMap(\.walk)
            guard !walks.isEmpty else { continue }
            func ms(_ term: KeyPath<Qwen4WalkGaps, Double>) -> String {
                String(format: "%.3f", 1000 * median(walks.map { $0[keyPath: term] }))
            }
            let lines = turn.decodePassLines?.dropFirst(3) ?? []
            let seconds = lines.map(\.passSeconds)
            let waits = walks.map { Double($0.waits) }
            print(
                "qwen4-held-walk turn \(turn.index + 1): \(walks.count) decode passes from the 4th, medians a pass: "
                    + "pass \(String(format: "%.4f", seconds.isEmpty ? .nan : median(seconds))) s, "
                    + "buffers \(median(walks.map { Double($0.buffers) })), host waits \(median(waits)), "
                    + "GPU idle \(ms(\.gpuIdleSeconds)) ms over \(median(walks.map { Double($0.gaps) })) gaps; "
                    + "ms: wake \(ms(\.wakeSeconds)), settle \(ms(\.settleSeconds)), routing \(ms(\.routingSeconds)), "
                    + "prefetch \(ms(\.prefetchSeconds)), operand \(ms(\.operandSeconds)), bind \(ms(\.bindSeconds)), "
                    + "hits \(ms(\.hitsSeconds)), PLE \(ms(\.pleSeconds)), encode \(ms(\.encodeSeconds)), "
                    + "commit \(ms(\.commitSeconds)), launch \(ms(\.launchSeconds)); "
                    + "encoded ahead \(median(walks.map { Double($0.aheadBuffers) })) buffers in "
                    + "\(ms(\.aheadSeconds)) ms")
        }
        #if os(macOS)
            if let sampler {
                let model = try XCTUnwrap(kept.model, "the run's model")
                kept.model = nil
                model.fmaSampleTrace = nil
                try Self.probeAfterTheRun(model: model, sampler: sampler)
            }
        #endif
        // `MINIRUN_QWEN4_NATIVE_LAYER=<layers>`: those layers as native Metal
        // kernels against MLX's same layer, on a model of its own
        // (`Qwen4NativeLayerArm`).
        if let native = try Qwen4NativeLayerArm.load() {
            let arm = try Qwen4NativeLayerArm.run(native, stated: configuration)
            for layer in arm.layers {
                XCTAssertTrue(layer.expertsSameSet, "native layer \(layer.index): routed experts differ")
            }
        }
        // `MINIRUN_QWEN4_NATIVE_CHAIN=<first>-<last>`: that span of layers as
        // one native command buffer against MLX's same layers in turn, on a
        // model of its own (`Qwen4NativeChainArm`).
        if let chain = try Qwen4NativeChainArm.load() {
            let arm = try Qwen4NativeChainArm.run(chain, stated: configuration)
            XCTAssertEqual(arm.nativeWeightBytesCopied < 16 << 20, true, "native chain: weights copied")
        }
        // `MINIRUN_QWEN4_NATIVE_PASS=<rounds>`: the decode pass through the
        // native layers against MLX's, every expert resident, on a model of
        // its own (`Qwen4NativePassArm`).
        if let rounds = try Qwen4NativePassArm.load() {
            let arm = try Qwen4NativePassArm.run(rounds: rounds, stated: configuration)
            for round in arm.rounds where round.matchesExpected == false {
                XCTFail("native pass, \(round.pass) round: first divergence at step \(round.firstDivergence ?? -1)")
            }
        }
        // `MINIRUN_QWEN4_NATIVE_TRACE=<first>-<last>`: where the native pass
        // leaves MLX's ids, at the stated rung, on a model of its own
        // (`Qwen4NativeTraceArm`). A diagnostic: it records, it does not fail.
        if let span = try Qwen4NativeTraceArm.load() {
            _ = try Qwen4NativeTraceArm.run(span, stated: configuration)
        }
        // `MINIRUN_QWEN4_NATIVE_CHECK=1`: every native operator of every
        // decode step against a float32 reference, MLX's beside it
        // (`Qwen4NativeCheckArm`). A diagnostic: it records, it does not fail.
        if Qwen4NativeCheckArm.enabled() {
            _ = try Qwen4NativeCheckArm.run(stated: configuration)
        }
        // `MINIRUN_QWEN4_REFERENCE_CHECK=<prompt>`: MLX's pass and the native
        // one teacher-forced on a recorded reference run, each held to it
        // at every step (`Qwen4ReferenceCheckArm`). Records, does not fail.
        if let reference = try Qwen4ReferenceCheckArm.load() {
            _ = try Qwen4ReferenceCheckArm.run(reference, stated: configuration)
        }
        // `MINIRUN_QWEN4_VERIFY=1`: stage 1 of the MTP design after the
        // stated run, on a model of its own (`Qwen4VerifyArm`).
        if let verify = try Qwen4VerifyArm.load(defaultTokens: configuration.newTokens) {
            let arm = try Qwen4VerifyArm.run(
                verify, stated: configuration, statedRunTokenIDs: record.generatedTokenIDs)
            for (mode, identical) in arm.identical.sorted(by: { $0.key < $1.key }) {
                XCTAssertTrue(identical, "verify \(mode): not identical to the decode loop")
            }
        }
        // `MINIRUN_QWEN4_MTP_ARMS`: MTP off and on in alternation on one model
        // after the stated run (`Qwen4MTPArm`).
        if let arms = try Qwen4MTPArm.load(defaultTokens: configuration.newTokens) {
            // `MINIRUN_QWEN4_MTP_PROMPT_SET`: the arms on each prompt of a set
            // in turn, in place of the stated prompt.
            if let prompts = try Qwen4MTPArm.promptSet(
                containerDirectory: configuration.containerDirectory)
            {
                for prompt in prompts {
                    var stated = configuration
                    stated.promptTokenIDs = prompt.promptTokenIDs
                    let effortArms =
                        try Qwen4MTPArm.load(
                            defaultTokens: configuration.newTokens,
                            reasoningEffort: prompt.reasoningEffort) ?? arms
                    let result = try Qwen4MTPArm.run(effortArms, stated: stated, prompt: prompt)
                    XCTAssertTrue(
                        result.identical,
                        "MTP arms on \(prompt.name), reasoning \(prompt.reasoningEffort): ids or "
                            + "step scores differ from MTP off")
                }
            } else {
                let result = try Qwen4MTPArm.run(arms, stated: configuration)
                XCTAssertTrue(result.identical, "MTP arms: ids or step scores differ from MTP off")
            }
        }
    }
}

/// The run's model, held from its making to the probe after the run.
private final class KeptModel: @unchecked Sendable {
    var model: Qwen4Model?
    /// The decode passes' FMA samples so far.
    var samples = 0
    #if os(macOS)
        var sampler: Qwen4PerfStateSampler?
    #endif
}

extension Qwen4StatedRunTests {
    /// A read and FMA probe's lines: each read repeat's GPU seconds and
    /// GB/s, each FMA kernel's rates and median, each round's ratios over
    /// FP32, and the probe's GPU seconds in all.
    static func probeLines(_ probe: RunReadProbe, label: String) -> [String] {
        func format(_ values: [Double?], _ pattern: String) -> String {
            "[" + values.map { $0.map { String(format: pattern, $0) } ?? "-" }.joined(separator: ", ") + "]"
        }
        var lines = [
            "qwen4-read-probe \(label): \(probe.bytes) B a repeat, GPU seconds \(probe.repeats.map(\.gpuSeconds)), "
                + "GB/s \(format(probe.repeats.map(\.gigabytesPerSecond), "%.1f"))"
        ]
        for fma in probe.fma {
            lines.append(
                "qwen4-fma-probe \(label): \(fma.precision), \(fma.fmas) FMAs a repeat, GPU seconds "
                    + "\(fma.repeats.map(\.gpuSeconds)), 10^9 FMAs a second "
                    + "\(format(fma.repeats.map(\.gigaFMAsPerSecond), "%.0f")), median "
                    + format([fma.medianGigaFMAsPerSecond], "%.0f"))
        }
        let total =
            probe.repeats.map(\.gpuSeconds).reduce(0, +) + probe.fmaWarmUpSeconds
            + probe.fma.flatMap { $0.repeats.map(\.gpuSeconds) }.reduce(0, +)
        lines.append(
            "qwen4-fma-rounds \(label): warm-up " + String(format: "%.1f ms", 1e3 * probe.fmaWarmUpSeconds)
                + ", FP16 over FP32 \(format(probe.fmaRounds.map(\.halfOverFloat), "%.3f")), both over FP32 "
                + "\(format(probe.fmaRounds.map(\.bothOverFloat), "%.3f")); the probe's GPU in all "
                + String(format: "%.1f ms", 1e3 * total))
        return lines
    }
}

#if os(macOS)
    extension Qwen4StatedRunTests {
        /// After the run, on a sampler that took every decode pass: on a run
        /// with the native pass, the probe once more on its model, then its
        /// FMA rounds alone, each an interval of the GPU's states of its own:
        /// the active share, the states and the MHz over each, each FMA
        /// kernel's median in FMAs a clock at that MHz, and the same in
        /// `<MINIRUN_QWEN4_OUT>/perf/probe-after-run.json`. The rounds alone
        /// follow the probe without a warm-up and read 1 MiB, so their
        /// interval holds the FMA rounds and little else.
        fileprivate static func probeAfterTheRun(model: Qwen4Model, sampler: Qwen4PerfStateSampler) throws {
            guard let pass = model.nativePass, let layers = model.pinnedLayers else {
                for line in sampler.finish() { print(line) }
                return
            }
            var kernels: Qwen4NativeReadProbe.Kernels? = try Qwen4NativeReadProbe.Kernels(pass.kernels.device)
            sampler.mark("probe", waits: true)
            let probe = try model.probeNativeRead()
            sampler.mark("rounds", waits: true)
            let alone = try Qwen4NativeReadProbe.measure(
                layers: layers, pass: pass, kernels: &kernels, bytesPerRepeat: 1 << 20, repeats: 1,
                warmUpSeconds: 0
            ).probe
            for line in sampler.finish() { print(line) }

            struct Part: Encodable {
                let label: String
                let probe: RunReadProbe?
                let gpuActiveMHz: Double?
                let gpuActiveShare: Double?
                let gpuStates: [String: Int64]?
                let seconds: Double?
            }
            var parts = [Part]()
            let measured: [(String, RunReadProbe?)] = [("probe", probe), ("rounds", alone)]
            for (name, made) in measured {
                let over = sampler.closed.first { $0.pass == name }
                let mhz = over?.gpuActiveMHz
                let states = over?.states.first { $0.key.hasPrefix("GPU Stats/") }?.value.filter { $0.value > 0 }
                parts.append(
                    Part(
                        label: name, probe: made, gpuActiveMHz: mhz, gpuActiveShare: over?.gpuActiveShare,
                        gpuStates: states, seconds: over.map { $0.end - $0.begin }))
                print(
                    "qwen4-probe-clock \(name): GPU active "
                        + String(format: "%.1f%% at %.0f MHz", 100 * (over?.gpuActiveShare ?? .nan), mhz ?? .nan)
                        + ", " + String(format: "%.1f ms", 1e3 * (over.map { $0.end - $0.begin } ?? .nan))
                        + "; GPU state residency \(states?.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" } ?? [])")
                guard let made else { continue }
                for line in probeLines(made, label: "after the run, \(name)") { print(line) }
                for fma in made.fma {
                    guard let rate = fma.medianGigaFMAsPerSecond, let mhz, mhz > 0 else { continue }
                    print(
                        "qwen4-probe-clock \(name): \(fma.precision) median "
                            + String(format: "%.0f FMAs a clock at %.0f MHz", rate * 1e3 / mhz, mhz))
                }
            }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(parts).write(to: sampler.output.appendingPathComponent("probe-after-run.json"))
        }
    }
#endif

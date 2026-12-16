import Foundation
import MinirunKit
import XCTest

@testable import MinirunRunners
@testable import ModelAdapters

/// What a reply's record says of the read probe: the bytes each repeat read,
/// each repeat's GPU seconds and GB/s, and the FMA probes' rates, on the end
/// line's decode pass and on a stated run's turn; a reply none of whose steps
/// took the native pass makes none.
final class Qwen4ReadProbeRecordTests: XCTestCase {

    /// The probe as the record states it: each repeat's seconds, and its
    /// bytes or FMAs over them in 10^9 a second, none for a time that is not
    /// positive; through a round trip of the end line's decode pass, and a
    /// decode pass written before the field reads with none.
    func testTheRecordStatesTheProbesBytesSecondsAndRates() throws {
        let probe = RunReadProbe(
            bytes: 67_108_864, gpuSeconds: [0.000_2, 0.000_25, 0], fmaWarmUpSeconds: 0.021,
            fma: [
                RunReadProbe.FMA(precision: .float, fmas: 1 << 31, gpuSeconds: [0.000_5, 0, 0.001]),
                RunReadProbe.FMA(precision: .floatAndHalf, fmas: 1 << 32, gpuSeconds: [0.001, 0.001, 0.001]),
            ])
        XCTAssertEqual(probe.bytes, 67_108_864)
        XCTAssertEqual(probe.fmaWarmUpSeconds, 0.021)
        XCTAssertEqual(try XCTUnwrap(probe.fma[0].repeats[0].gigaFMAsPerSecond), 4_294.967_296, accuracy: 1e-9)
        XCTAssertNil(probe.fma[0].repeats[1].gigaFMAsPerSecond)
        XCTAssertEqual(try XCTUnwrap(probe.fma[1].repeats[0].gigaFMAsPerSecond), 4_294.967_296, accuracy: 1e-9)
        // The median of the rates there are: of two, their mean.
        XCTAssertEqual(
            try XCTUnwrap(probe.fma[0].medianGigaFMAsPerSecond), (4_294.967_296 + 2_147.483_648) / 2, accuracy: 1e-9)
        XCTAssertEqual(try XCTUnwrap(probe.fma[1].medianGigaFMAsPerSecond), 4_294.967_296, accuracy: 1e-9)
        // Each round over its own FP32 rate; none where either is missing.
        XCTAssertEqual(probe.fmaRounds.count, 3)
        XCTAssertEqual(try XCTUnwrap(probe.fmaRounds[0].bothOverFloat), 1, accuracy: 1e-12)
        XCTAssertNil(probe.fmaRounds[1].bothOverFloat)
        XCTAssertEqual(try XCTUnwrap(probe.fmaRounds[2].bothOverFloat), 2, accuracy: 1e-12)
        XCTAssertTrue(probe.fmaRounds.allSatisfy { $0.halfOverFloat == nil })
        XCTAssertEqual(probe.repeats.map(\.gpuSeconds), [0.000_2, 0.000_25, 0])
        XCTAssertEqual(try XCTUnwrap(probe.repeats[0].gigabytesPerSecond), 335.544_32, accuracy: 1e-9)
        XCTAssertEqual(try XCTUnwrap(probe.repeats[1].gigabytesPerSecond), 268.435_456, accuracy: 1e-9)
        XCTAssertNil(probe.repeats[2].gigabytesPerSecond)

        var pass = RunDecodePass(
            pass: .native, nativeSteps: 36, fallbackSteps: 0, verifyPasses: 0, nativeBytes: 81_920_000,
            plannedNativeBytes: 96_000_000)
        pass.readProbe = probe
        let encoded = try JSONEncoder().encode(pass)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        let written = try XCTUnwrap(object["readProbe"] as? [String: Any])
        XCTAssertEqual(written["bytes"] as? Int, 67_108_864)
        let repeats = try XCTUnwrap(written["repeats"] as? [[String: Any]])
        XCTAssertEqual(repeats.count, 3)
        XCTAssertEqual(try XCTUnwrap(repeats[0]["gpuSeconds"] as? Double), 0.000_2, accuracy: 1e-15)
        XCTAssertNil(repeats[2]["gigabytesPerSecond"])
        let fma = try XCTUnwrap(written["fma"] as? [[String: Any]])
        XCTAssertEqual(fma.map { $0["precision"] as? String }, ["float", "floatAndHalf"])
        XCTAssertEqual(fma.map { $0["fmas"] as? Int }, [1 << 31, 1 << 32])
        XCTAssertNotNil(fma[0]["medianGigaFMAsPerSecond"] as? Double)
        XCTAssertEqual(written["fmaWarmUpSeconds"] as? Double, 0.021)
        let rounds = try XCTUnwrap(written["fmaRounds"] as? [[String: Any]])
        XCTAssertEqual(rounds.count, 3)
        XCTAssertEqual(try XCTUnwrap(rounds[2]["bothOverFloat"] as? Double), 2, accuracy: 1e-12)
        XCTAssertEqual(try JSONDecoder().decode(RunDecodePass.self, from: encoded), pass)

        let older = """
            {"pass":"native","nativeSteps":36,"fallbackSteps":0,"verifyPasses":0,\
            "nativeBytes":81920000,"plannedNativeBytes":96000000}
            """
        let decoded = try JSONDecoder().decode(RunDecodePass.self, from: Data(older.utf8))
        XCTAssertNil(decoded.readProbe)
        XCTAssertEqual(decoded.nativeSteps, 36)
    }

    /// A reply none of whose steps took the native pass makes no probe; nor
    /// does a model that has made no native pass.
    func testAReplyWithoutANativeStepMakesNoProbe() throws {
        let scratch = try Qwen4ModelFixture.makeScratch("read-probe")
        defer { Qwen4ModelFixture.removeScratch(scratch) }
        var options = Qwen4ModelOptions()
        options.activationDType = .float32
        options.rowDequantization = .float32
        let model = try Qwen4Model(
            container: Qwen4Container(directory: try Qwen4ModelFixture.unpack("a", into: scratch)),
            options: options)
        let session = try Qwen4ChatSession(model: model, stopTokenIDs: [1_023, 1_022])
        let start = model.nativeDecodeSteps
        let turn = try session.respond(
            model: model, to: try Qwen4ModelFixture.reference("a").prompt, maxNewTokens: 3, passTokens: nil)
        XCTAssertEqual(turn.generatedTokenIDs.count, 3)
        XCTAssertNil(try Qwen4RunEngine.replyReadProbe(model: model, nativeStepsAtStart: start))
        XCTAssertNil(try model.probeNativeRead())
    }

    /// A stated run's turn carries the probe beside its decode pass lines,
    /// and a turn written before the field reads with none.
    func testAStatedTurnCarriesTheProbe() throws {
        let scratch = try Qwen4ModelFixture.makeScratch("read-probe-turn")
        defer { Qwen4ModelFixture.removeScratch(scratch) }
        var options = Qwen4ModelOptions()
        options.activationDType = .float32
        options.rowDequantization = .float32
        let model = try Qwen4Model(
            container: Qwen4Container(directory: try Qwen4ModelFixture.unpack("a", into: scratch)),
            options: options)
        let conversation = try Qwen4Conversation(model: model, stopTokenIDs: [1_023, 1_022])
        var turn = try conversation.respond(
            to: try Qwen4ModelFixture.reference("a").prompt, maxNewTokens: 3)
        XCTAssertNil(turn.nativeReadProbe)
        let plain = try JSONEncoder().encode(turn)
        XCTAssertNil(
            try XCTUnwrap(JSONSerialization.jsonObject(with: plain) as? [String: Any])["nativeReadProbe"])
        XCTAssertNil(try JSONDecoder().decode(Qwen4Conversation.Turn.self, from: plain).nativeReadProbe)

        let probe = RunReadProbe(
            bytes: 67_108_864, gpuSeconds: [0.000_2, 0.000_21, 0.000_19], fmaWarmUpSeconds: 0.02,
            fma: [RunReadProbe.FMA(precision: .half, fmas: 1 << 31, gpuSeconds: [0.000_4])])
        turn.nativeReadProbe = probe
        let decoded = try JSONDecoder().decode(Qwen4Conversation.Turn.self, from: JSONEncoder().encode(turn))
        XCTAssertEqual(decoded.nativeReadProbe, probe)
    }

    /// Once the model prepared it, every decode pass of a stated turn runs
    /// the short FP32 FMA chain after its seconds were taken and its pass
    /// line carries it: the chain's FMAs, a positive GPU time and its rate,
    /// and the host's seconds for it, which the model also sums; one sample
    /// a pass. The ids are those of a model that runs none, whose
    /// pass lines carry none; a line written before the field reads with
    /// none.
    func testEveryDecodePassLineCarriesAnFMASampleOnceTheModelPreparedIt() throws {
        let scratch = try Qwen4ModelFixture.makeScratch("fma-sample")
        defer { Qwen4ModelFixture.removeScratch(scratch) }
        let directory = try Qwen4ModelFixture.unpack("a", into: scratch)
        var options = Qwen4ModelOptions()
        options.activationDType = .float32
        options.rowDequantization = .float32
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        func turn(prepared: Bool) throws -> (Qwen4Conversation.Turn, [RunFMASample?], Double) {
            let model = try Qwen4Model(container: Qwen4Container(directory: directory), options: options)
            var traced = [RunFMASample?]()
            if prepared {
                try model.preparePassFMASample()
                model.fmaSampleTrace = { traced.append($0) }
            }
            let conversation = try Qwen4Conversation(model: model, stopTokenIDs: [1_023, 1_022])
            let turn = try conversation.respond(to: prompt, maxNewTokens: 4)
            return (turn, traced, model.fmaSampleHostSeconds)
        }
        let (plain, none, plainHost) = try turn(prepared: false)
        let (sampled, traced, sampledModelHost) = try turn(prepared: true)
        XCTAssertEqual(plainHost, 0)
        XCTAssertEqual(sampled.generatedTokenIDs, plain.generatedTokenIDs)
        XCTAssertEqual(plain.generatedTokenIDs.count, 4)
        XCTAssertTrue(none.isEmpty)
        let plainLines = try XCTUnwrap(plain.decodePassLines)
        XCTAssertEqual(plainLines.count, 3)
        XCTAssertTrue(plainLines.allSatisfy { $0.fmaSample == nil })

        let lines = try XCTUnwrap(sampled.decodePassLines)
        XCTAssertEqual(lines.count, 3)
        XCTAssertEqual(traced.count, 3, "one sample a decode pass")
        XCTAssertEqual(lines.map { $0.fmaSample?.gpuSeconds }, traced.map { $0?.gpuSeconds })
        var host = 0.0
        for line in lines {
            let sample = try XCTUnwrap(line.fmaSample, "pass \(line.passIndex ?? -1)")
            XCTAssertEqual(sample.fmas, 4096 * 256 * 8 * Qwen4NativeReadProbe.defaultChains * 5)
            XCTAssertGreaterThan(sample.gpuSeconds, 0)
            // The host's seconds, from submitting the chain to its end.
            let hostSeconds = try XCTUnwrap(sample.hostSeconds)
            XCTAssertGreaterThan(hostSeconds, 0)
            host += hostSeconds
            XCTAssertEqual(
                try XCTUnwrap(sample.gigaFMAsPerSecond), Double(sample.fmas) / sample.gpuSeconds / 1e9,
                accuracy: 1e-6)
        }
        XCTAssertEqual(sampledModelHost, host, accuracy: 1e-12)

        let encoded = try JSONEncoder().encode(lines[0])
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        let written = try XCTUnwrap(object["fmaSample"] as? [String: Any])
        XCTAssertEqual(written["fmas"] as? Int, lines[0].fmaSample?.fmas)
        XCTAssertNotNil(written["gigaFMAsPerSecond"] as? Double)
        XCTAssertEqual(try JSONDecoder().decode(RunPhaseSummary.self, from: encoded).fmaSample, lines[0].fmaSample)
        XCTAssertNil(
            try XCTUnwrap(
                JSONSerialization.jsonObject(with: JSONEncoder().encode(plainLines[0])) as? [String: Any]
            )["fmaSample"])
        let older = """
            {"passKind":"decode","passIndex":1,"passCount":1,"passSeconds":0.05,"terms":[]}
            """
        XCTAssertNil(try JSONDecoder().decode(RunPhaseSummary.self, from: Data(older.utf8)).fmaSample)
    }
}

import Foundation
import MLX
import ModelAdapters
import XCTest

@testable import MinirunRunners

final class OpenAISamplingTests: XCTestCase {
    private let stops = [1_023, 1_022]

    private static var scratch: URL?
    private static var containerURL: URL?

    override class func setUp() {
        super.setUp()
        do {
            let root = try Qwen4ModelFixture.makeScratch("openai-sampling")
            scratch = root
            containerURL = try Qwen4ModelFixture.unpack("a", into: root)
        } catch {
            XCTFail("the fixture did not unpack: \(error)")
        }
    }

    override class func tearDown() {
        Qwen4ModelFixture.removeScratch(scratch)
        scratch = nil
        containerURL = nil
        super.tearDown()
    }

    private func makeFixtureModel() throws -> Qwen4Model {
        var options = Qwen4ModelOptions()
        options.activationDType = .float32
        options.rowDequantization = .float32
        return try Qwen4Model(
            container: Qwen4Container(directory: try XCTUnwrap(Self.containerURL)),
            options: options)
    }

    func testGreedyNeverEvaluatesLazyLogitsAndReturnsExactGreedyID() {
        var sampler = HostTokenSampler(parameters: .greedy)
        var evaluated = false
        let token = sampler.sample(
            logits: {
                evaluated = true
                return [0.1, 0.9, 0.2]
            }(),
            greedyTokenID: 42)
        XCTAssertFalse(evaluated, "Greedy mode must not materialize host logits")
        XCTAssertEqual(token, 42)
    }

    func testSplitMix64IsDeterministicPerSeed() {
        var rngA = SplitMix64(seed: 0x1234_5678_9ABC_DEF0)
        var rngB = SplitMix64(seed: 0x1234_5678_9ABC_DEF0)
        var rngC = SplitMix64(seed: 0x1234_5678_9ABC_DEF1)
        let seqA = (0..<16).map { _ in rngA.next() }
        let seqB = (0..<16).map { _ in rngB.next() }
        let seqC = (0..<16).map { _ in rngC.next() }
        XCTAssertEqual(seqA, seqB)
        XCTAssertNotEqual(seqA, seqC)
    }

    func testSeededTopPSamplingIsDeterministicAndRespectsNucleusCutoff() {
        // Logits: token 2 (~0.60), token 5 (~0.30), token 1 (~0.08), others negligible.
        // With top_p = 0.65, nucleus must contain ONLY tokens {2, 5}.
        let logits: [Float] = [-10, -2.0, 0.0, -10, -10, -0.7, -10, -10]

        var s1 = HostTokenSampler(parameters: SamplingParameters(temperature: 1.0, topP: 0.65, seed: 999))
        var s2 = HostTokenSampler(parameters: SamplingParameters(temperature: 1.0, topP: 0.65, seed: 999))

        var draws1: [Int] = []
        var draws2: [Int] = []
        for _ in 0..<200 {
            draws1.append(s1.sample(logits: logits, greedyFallback: 2))
            draws2.append(s2.sample(logits: logits, greedyFallback: 2))
        }
        XCTAssertEqual(draws1, draws2, "Identical seed must produce identical draws")
        XCTAssertTrue(draws1.allSatisfy { $0 == 2 || $0 == 5 }, "top_p=0.65 must never draw outside nucleus")
        XCTAssertTrue(draws1.contains(2))
        XCTAssertTrue(draws1.contains(5))
    }

    func testSamplerHandlesNaNAndInfinitiesSafely() {
        var sampler = HostTokenSampler(
            parameters: SamplingParameters(temperature: 0.8, topP: 0.9, seed: 7))

        // NaN and -inf must never be selected; only finite index 3 is valid.
        let mixed: [Float] = [.nan, -.infinity, -.infinity, 1.5, .nan]
        for _ in 0..<20 {
            XCTAssertEqual(sampler.sample(logits: mixed, greedyFallback: 0), 3)
        }

        // +inf selects first +inf deterministically.
        let withPosInf: [Float] = [1.0, .infinity, 5.0, .infinity]
        XCTAssertEqual(sampler.sample(logits: withPosInf, greedyFallback: 0), 1)

        // All NaN / -inf falls back to greedyFallback.
        let allBad: [Float] = [.nan, -.infinity, .nan]
        XCTAssertEqual(sampler.sample(logits: allBad, greedyFallback: 77), 77)
    }

    func testQwen4ChatSessionGreedyZeroBitDiffAndSeededSamplingDeterminism() throws {
        let model = try makeFixtureModel()
        let reference = try Qwen4ModelFixture.reference("a")

        // 1. Greedy (temperature == 0) via Qwen4ChatSession matches Qwen4Conversation bit-for-bit.
        let conversation = try Qwen4Conversation(model: model, passTokens: 4, stopTokenIDs: stops)
        let expected = try conversation.respond(to: reference.prompt, maxNewTokens: 5)

        let greedySession = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
        let greedyTurn = try greedySession.respond(
            model: model, to: reference.prompt, maxNewTokens: 5, passTokens: 4,
            sampling: .greedy)
        XCTAssertEqual(greedyTurn.generatedTokenIDs, expected.generatedTokenIDs)
        XCTAssertEqual(greedyTurn.endPosition, expected.endPosition)

        // 2. Seeded sampling (temperature > 0, top_p < 1) is deterministic across identical seeds.
        let sampling = SamplingParameters(temperature: 1.2, topP: 0.9, seed: 20261225)
        let sampledA = try Qwen4ChatSession(model: model, stopTokenIDs: stops).respond(
            model: model, to: reference.prompt, maxNewTokens: 6, passTokens: 4,
            sampling: sampling)
        let sampledB = try Qwen4ChatSession(model: model, stopTokenIDs: stops).respond(
            model: model, to: reference.prompt, maxNewTokens: 6, passTokens: 4,
            sampling: sampling)
        XCTAssertEqual(sampledA.generatedTokenIDs, sampledB.generatedTokenIDs)
        XCTAssertEqual(sampledA.generatedTokenIDs.count, 6)
    }

    func testPositionKeyedSplitMixMatchesSequentialAndVerifyDrafts() {
        let baseSeed: UInt64 = 0xDEAD_BEEF_CAFE_BABE
        var seq = SplitMix64(seed: baseSeed)
        for pos in 0..<32 {
            var keyed = SplitMix64.keyed(seed: baseSeed, position: pos)
            XCTAssertEqual(keyed.next(), seq.next(), "Position \(pos) must match sequential SplitMix64")
        }

        let logits: [Float] = [0.2, 1.1, 0.7, -0.5, 0.4]
        let params = SamplingParameters(temperature: 0.8, topP: 0.9, seed: baseSeed)
        var sequential = HostTokenSampler(parameters: params)
        let positional = HostTokenSampler(parameters: params)
        for pos in 0..<16 {
            let a = sequential.sample(logits: logits, greedyFallback: 1)
            let b = positional.sample(atPosition: pos, logits: logits, greedyFallback: 1)
            XCTAssertEqual(a, b, "Position \(pos) mismatch between sequential and keyed draw")
        }

        // Nil seed resolves a single baseSeed per turn so position-keyed draws remain repeatable
        // for the same sampler instance and position.
        let randomSampler = HostTokenSampler(
            parameters: SamplingParameters(temperature: 0.8, topP: 0.9, seed: nil))
        XCTAssertEqual(
            randomSampler.sample(atPosition: 4, logits: logits, greedyFallback: 1),
            randomSampler.sample(atPosition: 4, logits: logits, greedyFallback: 1))
    }
}

import Foundation
import MLX
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// Memory plan, context capacity, held-expert rule, and stated-run environment
/// tests for opt-in runtime quantized QSA KV cache modes (`Qwen4KVQuantMode`).
final class Qwen4QuantizedKVPlanTests: XCTestCase {
    private static var scratch: URL?
    private static var containerA: URL?

    override class func setUp() {
        super.setUp()
        do {
            let root = try Qwen4ModelFixture.makeScratch("quantized-kv-plan")
            scratch = root
            containerA = try Qwen4ModelFixture.unpack("a", into: root)
        } catch {
            XCTFail("the fixture did not unpack: \(error)")
        }
    }

    override class func tearDown() {
        Qwen4ModelFixture.removeScratch(scratch)
        scratch = nil
        containerA = nil
        super.tearDown()
    }

    /// Default `.bf16` plans remain unchanged to the exact byte, while `.q8` and
    /// `.q4` hit the roadmap context-capacity targets on 8 GB iPhone and 12 GB iPad mini.
    func testQuantizedKVContextCapacityTargetsAndBF16DefaultGuard() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let census = Qwen4MemoryPlanTests.realCensus("a")

        var phoneBase = Qwen4MemoryPolicy.iPhone8GB
        phoneBase.maximumBufferBytes = .max
        var ipadBase = Qwen4MemoryPolicy.iPadMini
        ipadBase.maximumBufferBytes = .max

        // Default policy has kvQuantMode == nil -> .bf16, identical to explicit .bf16.
        XCTAssertNil(phoneBase.kvQuantMode)
        XCTAssertEqual(phoneBase.resolvedKVQuantMode, .bf16)
        let bf16PhonePlan = Qwen4MemoryPlan.plan(
            rung: .floor, census: census, config: config, policy: phoneBase)
        let explicitBF16PhonePlan = Qwen4MemoryPlan.plan(
            rung: .floor, census: census, config: config, policy: phoneBase.withKVQuantMode(.bf16))
        XCTAssertEqual(bf16PhonePlan, explicitBF16PhonePlan)

        let bf16PhoneCtx = try XCTUnwrap(
            Qwen4MemoryPlan.largestContext(
                rung: .floor, census: census, config: config, policy: phoneBase))
        let q8PhoneCtx = try XCTUnwrap(
            Qwen4MemoryPlan.largestContext(
                rung: .floor, census: census, config: config, policy: phoneBase.withKVQuantMode(.q8)))
        let q4PhoneCtx = try XCTUnwrap(
            Qwen4MemoryPlan.largestContext(
                rung: .floor, census: census, config: config, policy: phoneBase.withKVQuantMode(.q4)))
        let q4IPadCtx = try XCTUnwrap(
            Qwen4MemoryPlan.largestContext(
                rung: .floor, census: census, config: config, policy: ipadBase.withKVQuantMode(.q4)))

        print(
            "Qwen4 largestContext (.floor, layout A, pass 2048): "
                + "iPhone 8GB bf16=\(bf16PhoneCtx), q8=\(q8PhoneCtx), q4=\(q4PhoneCtx); "
                + "iPad mini 12GB q4=\(q4IPadCtx)")

        XCTAssertEqual(bf16PhoneCtx, 128_959)
        XCTAssertGreaterThanOrEqual(q8PhoneCtx, 220_000)
        XCTAssertGreaterThan(q4PhoneCtx, 262_144)
        XCTAssertGreaterThanOrEqual(q4IPadCtx, 750_000)

        // Check 256K KV cache size across all 10 QSA layers.
        let ctx256K = 262_144
        let plan256BF16 = Qwen4MemoryPlan.priced(
            rung: .floor, census: census, config: config,
            policy: phoneBase.withContext(ctx256K), passTokens: 2_048,
            expertPoolSlots: nil, mtp: false)
        let plan256Q8 = Qwen4MemoryPlan.priced(
            rung: .floor, census: census, config: config,
            policy: phoneBase.withKVQuantMode(.q8).withContext(ctx256K), passTokens: 2_048,
            expertPoolSlots: nil, mtp: false)
        let plan256Q4 = Qwen4MemoryPlan.priced(
            rung: .floor, census: census, config: config,
            policy: phoneBase.withKVQuantMode(.q4).withContext(ctx256K), passTokens: 2_048,
            expertPoolSlots: nil, mtp: false)

        print(
            "Qwen4 256K attentionCacheBytes: bf16=\(plan256BF16.attentionCacheBytes), "
                + "q8=\(plan256Q8.attentionCacheBytes), q4=\(plan256Q4.attentionCacheBytes)")
        XCTAssertEqual(plan256BF16.attentionCacheBytes, 5_536_488_960)
        XCTAssertEqual(plan256Q8.attentionCacheBytes, 3_019_906_560)
        XCTAssertEqual(plan256Q4.attentionCacheBytes, 1_677_729_280)
    }

    /// Quantized KV frees headroom for held experts at long context under `Qwen4HeldExpertRule`.
    func testHeldExpertRuleGainsWidthWithQuantizedKV() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let census = Qwen4MemoryPlanTests.realCensus("a")
        var ipad = Qwen4MemoryPolicy.iPadMini.withContext(131_072)
        ipad.maximumBufferBytes = .max
        ipad.residencyCeilingBytes = .max
        let rule = Qwen4HeldExpertRule(
            physicalMemoryBytes: 12 << 30, processLimitBytes: 12 << 30,
            entryFootprintBytes: 100_000_000)

        let bf16Plan = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: census, config: config, policy: ipad,
            budgetBytes: ipad.resolvedCeilingBytes, sizesHeldExpertsByBudget: true,
            heldExpertRule: rule)
        let q8Plan = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: census, config: config,
            policy: ipad.withKVQuantMode(.q8), budgetBytes: ipad.resolvedCeilingBytes,
            sizesHeldExpertsByBudget: true, heldExpertRule: rule)
        let q4Plan = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: census, config: config,
            policy: ipad.withKVQuantMode(.q4), budgetBytes: ipad.resolvedCeilingBytes,
            sizesHeldExpertsByBudget: true, heldExpertRule: rule)

        XCTAssertLessThan(bf16Plan.heldExpertsPerLayer, q8Plan.heldExpertsPerLayer)
        XCTAssertLessThan(q8Plan.heldExpertsPerLayer, q4Plan.heldExpertsPerLayer)
        XCTAssertLessThanOrEqual(q8Plan.requiredBytes, ipad.resolvedCeilingBytes)
        XCTAssertLessThanOrEqual(q4Plan.requiredBytes, ipad.resolvedCeilingBytes)
    }

    /// Fixture model resident state bytes match `Qwen4MemoryPlan` to the exact byte for `.q8` and `.q4`.
    func testFixtureResidentStateMatchesPlanForQuantizedKV() throws {
        let dir = try XCTUnwrap(Self.containerA)
        let container = try Qwen4Container(directory: dir)
        let reference = try Qwen4ModelFixture.reference("a")
        let census = try Qwen4ByteCensus(manifest: container.manifest, config: container.config)
        let steps = reference.generated.count - 1
        let positions = reference.prompt.count + steps

        for mode in [Qwen4KVQuantMode.q8, .q4] {
            let policy = Qwen4MemoryPolicy(
                name: "fixture-\(mode.rawValue)", transientExecutionBytes: 1, mlxCacheBytes: 0,
                maximumPositions: positions, statedPassTokens: reference.prompt.count,
                rollbackWindow: 0, activationBytes: 2
            ).withKVQuantMode(mode)
            let plan = Qwen4MemoryPlan.plan(
                rung: .everything, census: census, config: container.config, policy: policy)

            var options = Qwen4ModelOptions()
            options.residency = .everything
            options.kvQuantMode = mode
            let model = try Qwen4Model(container: container, options: options)
            var state = try model.makeState()
            var next = try model.prefill(reference.prompt, state: &state).greedyTokenID
            for _ in 0..<steps {
                next = try model.decode(next, state: &state).greedyTokenID
            }
            let stated = plan.recurrentStateBytes + plan.pleStateBytes + plan.attentionCacheBytes
            XCTAssertEqual(UInt64(state.residentBytes), stated, "\(mode) exact resident state match")
        }
    }

    /// `Qwen4StatedRun.Configuration.load` parses `MINIRUN_QWEN4_KV_QUANT` and keeps `.bf16` default.
    func testStatedRunConfigurationParsesKVQuantMode() throws {
        let base: [String: String] = [
            "MINIRUN_QWEN4_ARTIFACT": "/tmp/fake-container",
            "MINIRUN_QWEN4_PROMPT_IDS": "1,2,3",
        ]
        let def = try XCTUnwrap(try Qwen4StatedRun.Configuration.load(environment: base))
        XCTAssertEqual(def.options.kvQuantMode, .bf16)
        XCTAssertNil(def.policy.kvQuantMode)

        var q8Env = base
        q8Env["MINIRUN_QWEN4_KV_QUANT"] = "q8"
        let q8 = try XCTUnwrap(try Qwen4StatedRun.Configuration.load(environment: q8Env))
        XCTAssertEqual(q8.options.kvQuantMode, .q8)
        XCTAssertEqual(q8.policy.kvQuantMode, .q8)

        var q4Env = base
        q4Env["MINIRUN_QWEN4_KV_QUANT"] = "q4"
        let q4 = try XCTUnwrap(try Qwen4StatedRun.Configuration.load(environment: q4Env))
        XCTAssertEqual(q4.options.kvQuantMode, .q4)
        XCTAssertEqual(q4.policy.kvQuantMode, .q4)

        var badEnv = base
        badEnv["MINIRUN_QWEN4_KV_QUANT"] = "int2"
        XCTAssertThrowsError(try Qwen4StatedRun.Configuration.load(environment: badEnv))
    }
}

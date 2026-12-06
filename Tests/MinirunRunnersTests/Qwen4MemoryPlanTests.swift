import Foundation
import MLX
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// The Qwen4 memory plan (design section 6), held to the model's own arrays
/// on the fixture at every rung, and stated for the real artifacts.
final class Qwen4MemoryPlanTests: XCTestCase {
    private static var scratch: URL?
    private static var containers: [String: URL] = [:]

    override class func setUp() {
        super.setUp()
        do {
            let root = try Qwen4ModelFixture.makeScratch("memory-plan")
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

    // MARK: - The fixture, at every rung

    /// What the model pins, the pool it reserves, the state it carries and
    /// what a decode token reads are the plan's terms, byte for byte.
    func testTheModelHoldsWhatThePlanStatesAtEveryRung() throws {
        for layout in ["a", "b"] {
            let reference = try Qwen4ModelFixture.reference(layout)
            let container = try Qwen4Container(directory: try XCTUnwrap(Self.containers[layout]))
            let config = container.config
            let census = try Qwen4ByteCensus(manifest: container.manifest, config: config)
            let positions = reference.prompt.count + reference.generated.count - 1
            let policy = Qwen4MemoryPolicy(
                name: "fixture", transientExecutionBytes: 1, mlxCacheBytes: 0,
                maximumPositions: positions, statedPassTokens: reference.prompt.count,
                rollbackWindow: 0, activationBytes: 4)

            for rung in Qwen4MemoryRung.allCases {
                guard let residency = rung.residency else { continue }
                let plan = Qwen4MemoryPlan.plan(
                    rung: rung, census: census, config: config, policy: policy)
                var options = Qwen4ModelOptions()
                options.activationDType = .float32
                options.rowDequantization = .float32
                options.residency = residency
                let model = try Qwen4Model(container: container, options: options)
                let resident = model.residentBytes
                let name = "\(layout) \(rung.rawValue)"
                XCTAssertEqual(UInt64(resident.layerDense), plan.pinnedLayerDenseBytes, name)
                XCTAssertEqual(UInt64(resident.finalMixer), plan.pinnedFinalMixerBytes, name)
                XCTAssertEqual(UInt64(resident.head), plan.pinnedHeadBytes, name)
                XCTAssertEqual(UInt64(resident.experts), plan.pinnedExpertBytes, name)
                XCTAssertEqual(model.experts.pool?.slots ?? 0, plan.expertPoolSlots, name)

                var state = try model.makeState()
                _ = try model.prefill(reference.prompt, state: &state)
                let afterPrefill = container.reads.snapshot
                let expertsAfterPrefill = model.experts.readAccounting.snapshot.expertBytesRead
                let steps = reference.generated.count - 1
                var generated = [Int]()
                for token in reference.generated.prefix(steps) {
                    generated.append(try model.decode(token, state: &state).greedyTokenID)
                }
                XCTAssertEqual(generated, Array(reference.generated.dropFirst()), name)
                XCTAssertEqual(
                    UInt64(state.residentBytes),
                    plan.recurrentStateBytes + plan.pleStateBytes + plan.attentionCacheBytes, name)

                let reads = container.reads.snapshot.since(afterPrefill)
                let experts =
                    model.experts.readAccounting.snapshot.expertBytesRead - expertsAfterPrefill
                let perToken = { (bytes: UInt64) in bytes / UInt64(steps) }
                XCTAssertEqual(
                    perToken(reads.bytes(.layerDense) + reads.bytes(.finalMixer)),
                    residency.pinsLayerDense ? 0 : census.layerDenseBytes + census.finalMixerBytes,
                    name)
                XCTAssertEqual(
                    perToken(reads.bytes(.head)), residency.pinsHead ? 0 : census.headBytes, name)
                XCTAssertEqual(perToken(reads.bytes(.embedding)), census.embeddingRowBytes, name)
                XCTAssertEqual(
                    perToken(experts), residency.pinsExperts ? 0 : census.expertReadBytesPerToken,
                    name)
                // Hash heads whose rows share a page read it once.
                XCTAssertLessThanOrEqual(
                    reads.bytes(.ngram), UInt64(steps) * UInt64(census.ngramHeads) * census.ngramPageBytes)
                let total = reads.totalBytes + experts
                XCTAssertLessThanOrEqual(perToken(total), plan.readBytesPerToken, name)
                let summary = "pinned \(plan.pinnedBytes) B, pool \(plan.expertPoolBytes) B"
                let usage = "state \(state.residentBytes) B, reads \(perToken(total)) B a decode token"
                print("Qwen4 fixture \(name): \(summary), \(usage) (plan \(plan.readBytesPerToken))")
            }
        }
    }

    func testThePoolIsOneLayersTilesAndTheLiveOperandsOneRun() throws {
        let container = try Qwen4Container(directory: try XCTUnwrap(Self.containers["b"]))
        let census = try Qwen4ByteCensus(manifest: container.manifest, config: container.config)
        let plan = Qwen4MemoryPlan.plan(
            rung: .floor, census: census, config: container.config, policy: .mac)
        // B's 5-bit down tile is the widest, and the pool is priced at it.
        XCTAssertEqual(census.largestExpertTileBytes, 360_448)
        XCTAssertEqual(census.expertBytes, 2 * 294_912 + 360_448)
        XCTAssertEqual(plan.expertPoolSlots, 3 * container.config.expertsPerToken)
        XCTAssertEqual(plan.expertPoolBytes, 6 * 360_448)
        XCTAssertEqual(plan.liveGatherOperandBytes, 2 * census.expertBytes)
    }

    // MARK: - The real artifacts

    /// The figures of design section 1.1 and section 6, per artifact, for
    /// what the runner reads: every `layer_dense` tensor but A's 280 B of
    /// stored n-gram constants and its 2-byte `weight_scale`.
    static func realCensus(_ layout: String) -> Qwen4ByteCensus {
        let a = layout == "a"
        // Per layer kind (design section 1.1): Gated DeltaNet 49,166,848 B,
        // QSA 43,671,168 B, the PLE layer 71,564,056 B with its 280 B of
        // constants. B's shared expert is group 64 where A's is 128, which is
        // 98,304 B more a layer and the whole difference between the two.
        let largest: UInt64 = a ? 71_564_056 - 280 : 71_564_056 - 280 + 98_304
        return Qwen4ByteCensus(
            layers: 40, expertsPerToken: 8, routedExperts: 256,
            layerDenseBytes: a ? 1_934_114_330 - 282 : 1_938_046_208,
            largestLayerDenseBytes: largest, finalMixerBytes: 4_472_832,
            headBytes: a ? 413_204_480 : 540_344_320, headTileBytes: a ? 851_968 : 1_114_112,
            embeddingRowBytes: 2_048 + 64 + 64, ngramPageBytes: 4_096, ngramHeads: 16,
            routedExpertBytes: a ? 18_119_393_280 : 19_461_570_560,
            expertBytes: a ? 1_769_472 : 1_900_544, largestExpertTileBytes: a ? 589_824 : 720_896,
            mtpDenseBytes: a ? 57_077_376 : 0, mtpExpertBytes: a ? 452_984_832 : 0)
    }

    static func realConfig(_ layout: String) throws -> Qwen4Config {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("../Fixtures/qwen4-core/config-\(layout).json").standardizedFileURL
        return try Qwen4Config(url: url)
    }

    func testTheRealLadderIsTheDesignsSectionSix() throws {
        let a = Self.realCensus("a")
        let b = Self.realCensus("b")
        // Layer dense per kind adds up to the census.
        XCTAssertEqual(29 * 49_166_848 + 71_564_056 + 10 * 43_671_168, 1_934_114_328)
        XCTAssertEqual(a.routedExpertBytes, 40 * 256 * a.expertBytes)
        XCTAssertEqual(b.routedExpertBytes, 40 * 256 * b.expertBytes)
        XCTAssertEqual(a.headBytes, 485 * a.headTileBytes)
        XCTAssertEqual(b.headBytes, 485 * b.headTileBytes)
        XCTAssertEqual(b.layerDenseBytes - a.layerDenseBytes, 40 * 98_304)

        for (layout, census, design) in [
            ("a", a, [UInt64(2_918_090_392), 979_503_232, 566_298_752, 67_712]),
            ("b", b, [UInt64(3_091_105_152), 1_148_586_112, 608_241_792, 67_712]),
        ] {
            let config = try Self.realConfig(layout)
            let ladder = Qwen4MemoryPlan.ladder(census: census, config: config, policy: .mac)
            XCTAssertEqual(ladder.map(\.rung), [.floor, .layerDense, .layerDenseAndHead, .everything])
            // Design section 6 counts A's 280 B of constants as read at the
            // floor; the runner does not read them. From the dense rung on
            // they are pinned in the design's figures and absent from ours.
            let constants: UInt64 = layout == "a" ? 280 : 0
            XCTAssertEqual(ladder[0].readBytesPerToken, design[0] - constants, layout)
            XCTAssertEqual(ladder[1].readBytesPerToken, design[1], layout)
            XCTAssertEqual(ladder[2].readBytesPerToken, design[2], layout)
            XCTAssertEqual(ladder[3].readBytesPerToken, design[3], layout)
            XCTAssertEqual(
                census.expertReadBytesPerToken, layout == "a" ? 566_231_040 : 608_174_080)
        }
        // The pins of section 6's table.
        let configA = try Self.realConfig("a")
        let configB = try Self.realConfig("b")
        let pinsA = Qwen4MemoryPlan.ladder(census: a, config: configA, policy: .mac, mtp: true)
            .map(\.pinnedBytes)
        let designA: [UInt64] = [0, 1_938_587_160, 2_351_791_640, 2_408_869_016, 20_981_247_128]
        XCTAssertEqual(pinsA, designA.map { $0 == 0 ? 0 : $0 - 280 })
        let pinsB = Qwen4MemoryPlan.ladder(census: b, config: configB, policy: .mac).map(\.pinnedBytes)
        let designB: [UInt64] = [0, 1_942_519_040, 2_482_863_360, 21_944_433_920]
        XCTAssertEqual(pinsB, designB)

        // The state terms of section 4 and 6.
        let state = Qwen4MemoryPlan.stateTerms(
            config: configA,
            policy: Qwen4MemoryPolicy(
                name: "8,192 positions", transientExecutionBytes: 1, mlxCacheBytes: 0,
                maximumPositions: 8_192, rollbackWindow: 0))
        XCTAssertEqual(state.recurrent, 64_389_120)
        XCTAssertEqual(state.ple, 147_456)
        // 173,015,040 B of keys, values and group keys, and three raw keys a
        // layer for the unfinished group.
        let rawWindow: UInt64 = 10 * 3 * 256
        XCTAssertEqual(state.attention, 173_015_040 + rawWindow)
    }

    /// The plan's transient covers the first plans' provisional bound at the
    /// shortest pass, the capacity question's and the long prompt's: the
    /// derived pass transient replaced the stated one (`Qwen4PassTransient`),
    /// and the stated term is now an allowance.
    func testThePoliciesCoverTheirProvisionalTransient() throws {
        let config = try Self.realConfig("a")
        for policy in [Qwen4MemoryPolicy.iPhone8GB, .mac] {
            for tokens in [
                Qwen4MemoryPlan.minimumPassTokens, Qwen4MemoryPlan.referencePrefillStepTokens, 3_018,
            ] {
                let pass = Qwen4PassTransient(
                    config: config, tokens: tokens, context: tokens,
                    activationBytes: policy.activationBytes, expertsResident: false)
                XCTAssertGreaterThanOrEqual(
                    pass.totalBytes,
                    Qwen4MemoryPolicy.provisionalTransientBytes(passTokens: tokens, config: config),
                    "\(policy.name) \(tokens)")
            }
        }
    }

    /// The ladder at both policies, printed for the record.
    func testPrintTheRealLadders() throws {
        for layout in ["a", "b"] {
            let config = try Self.realConfig(layout)
            for policy in [Qwen4MemoryPolicy.iPhone8GB, .mac] {
                for plan in Qwen4MemoryPlan.ladder(
                    census: Self.realCensus(layout), config: config, policy: policy,
                    mtp: layout == "a")
                {
                    let terms: [(String, UInt64)] = [
                        ("pinned", plan.pinnedBytes), ("streamed dense", plan.streamedLayerDenseBytes),
                        ("head window", plan.headTileBufferBytes),
                        ("read-ahead", plan.readAheadBytes), ("pool", plan.expertPoolBytes),
                        ("operands", plan.liveGatherOperandBytes),
                        ("recurrent", plan.recurrentStateBytes), ("ple", plan.pleStateBytes),
                        ("attention", plan.attentionCacheBytes), ("append", plan.attentionAppendBytes),
                        ("transient", plan.transientExecutionBytes), ("MLX cache", plan.mlxCacheBytes),
                    ]
                    let listed = terms.map { "\($0.0) \($0.1)" }.joined(separator: ", ")
                    let heading = "Qwen4 \(layout.uppercased()) \(policy.name) \(plan.rung.rawValue)"
                    print("\(heading): required \(plan.requiredBytes) B (\(listed)); reads \(plan.readBytesPerToken) B a token")
                }
            }
        }
    }
}

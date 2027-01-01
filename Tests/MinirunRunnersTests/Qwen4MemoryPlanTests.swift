import Foundation
import MLX
@testable import ModelAdapters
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
            let container = try Qwen4Container(
                directory: try XCTUnwrap(Self.containers[layout]), enablePLECache: false)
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

    /// Bounded host LRU caches in ``Qwen4Container`` (4 MiB n-gram pages + 1 MiB
    /// embedding rows) match uncached reads bit for bit, stay within their
    /// stated byte budgets, and eliminate warm disk reads on repeated tokens.
    func testPLEAndEmbeddingLRUCachesMatchUncachedAndEliminateWarmReads() throws {
        for layout in ["a", "b"] {
            let dir = try XCTUnwrap(Self.containers[layout])
            let reference = try Qwen4ModelFixture.reference(layout)
            let uncached = try Qwen4Container(directory: dir, enablePLECache: false)
            let cached = try Qwen4Container(directory: dir, enablePLECache: true)
            XCTAssertFalse(uncached.isPLECacheEnabled)
            XCTAssertTrue(cached.isPLECacheEnabled)
            XCTAssertEqual(uncached.pleHostCacheBudgetBytes, 0)
            XCTAssertLessThanOrEqual(
                cached.pleHostCacheBudgetBytes,
                Qwen4Container.maxEmbeddingCacheBytes + Qwen4Container.maxEngramCacheBytes + (512 << 10))

            var options = Qwen4ModelOptions()
            options.activationDType = .float32
            options.rowDequantization = .float32
            options.residency = .layerDenseAndHead

            let mUncached = try Qwen4Model(container: uncached, options: options)
            let mCached = try Qwen4Model(container: cached, options: options)

            var sUncached = try mUncached.makeState()
            var sCached = try mCached.makeState()
            let pU = try mUncached.prefill(reference.prompt, state: &sUncached)
            let pC = try mCached.prefill(reference.prompt, state: &sCached)
            XCTAssertEqual(pU.greedyTokenID, pC.greedyTokenID, layout)
            XCTAssertEqual(pU.logits.map(\.bitPattern), pC.logits.map(\.bitPattern), layout)

            // Decode the same sequence twice (repeating tokens exercises warm cache hits).
            let tokens = Array(reference.generated.prefix(reference.generated.count - 1))
            for token in tokens {
                let dU = try mUncached.decode(token, state: &sUncached)
                let dC = try mCached.decode(token, state: &sCached)
                XCTAssertEqual(dU.greedyTokenID, dC.greedyTokenID, layout)
                XCTAssertEqual(dU.logits.map(\.bitPattern), dC.logits.map(\.bitPattern), layout)
            }

            // Re-reading already-seen tokens through cached container must incur zero embedding bytes.
            let before = cached.reads.snapshot
            _ = try cached.embeddingRows(tokens)
            let after = cached.reads.snapshot.since(before)
            XCTAssertEqual(after.bytes(.embedding), 0, "\(layout) warm embedding reads must hit LRU")
            let stats = cached.pleCacheStats
            XCTAssertGreaterThan(stats.embeddingRows, 0)
            XCTAssertLessThanOrEqual(stats.embeddingRows, Qwen4Container.maxEmbeddingCacheRows)
            XCTAssertGreaterThan(stats.engramPages, 0)
            XCTAssertLessThanOrEqual(stats.engramPages, Qwen4Container.maxEngramCachePages)
        }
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

    /// The native decode pass is priced only when the policy asks for it,
    /// and then as ``Qwen4NativeDecodeMemory`` states it, at every rung; a
    /// plan that does not ask encodes as it did before (no key).
    func testTheNativeDecodePassIsPricedOnlyWhenAsked() throws {
        let config = try Self.realConfig("a")
        let census = Self.realCensus("a")
        var native = Qwen4MemoryPolicy.mac.withContext(4_096)
        native.nativeDecode = true
        let priced = UInt64(Qwen4NativeDecodeMemory.bytes(config: config))
        for rung in [Qwen4MemoryRung.layerDenseAndHead, .everything] {
            let without = Qwen4MemoryPlan.plan(
                rung: rung, census: census, config: config, policy: .mac.withContext(4_096))
            let with = Qwen4MemoryPlan.plan(rung: rung, census: census, config: config, policy: native)
            XCTAssertNil(without.nativeDecodeBytes)
            XCTAssertEqual(with.nativeDecodeBytes, priced)
            XCTAssertEqual(with.derivedBytes, without.derivedBytes + priced, rung.rawValue)
            if rung == .everything {
                // Native decode can run at `.everything`, so MLX cache and
                // unattributed runtime allowances tighten to native ceilings.
                XCTAssertEqual(with.mlxCacheBytes, Qwen4MemoryPolicy.nativeDecodeMLXCacheBytes)
                XCTAssertEqual(
                    with.transientExecutionBytes, Qwen4MemoryPolicy.nativeDecodeUnattributedBytes)
            } else {
                // At `.layerDenseAndHead` with `held == 0`, native decode
                // cannot run (MLX fallback), so allowances stay unchanged.
                XCTAssertEqual(with.requiredBytes, without.requiredBytes + priced, rung.rawValue)
            }
            let encoded = String(decoding: try JSONEncoder().encode(without), as: UTF8.self)
            XCTAssertFalse(encoded.contains("nativeDecode"))
        }
        print("Qwen4 native decode pass, A, priced at \(priced) B")
        // Under 100 MB, so the pass fits beside held experts on an 8 GB
        // phone (task `qwen4-native-memory`): the layers share one
        // workspace, read every weight and the attention cache where they
        // are, and the pool keeps one Gated DeltaNet state a layer beside
        // the model's. It was 324,711,040 B from the configuration before.
        XCTAssertLessThan(priced, 100_000_000)
    }

    /// When the native Metal decode pass can run (`.layerDenseAndHead` with a
    /// held pool, or `.everything`), `Qwen4MemoryPlan` reclaims MLX buffer cache
    /// and unattributed runtime over-reservation without changing non-native
    /// plans, MLX-fallback rungs (`.floor`, `.layerDense`, or held = 0), or the
    /// 1/4 device margin. On the 8 GB iPhone profile (`7A2492C5`, declared
    /// budget 3.48 GB, clean-mapped, native decode active), `heldExpertsPerLayer`
    /// rises from 18 by +4 or more while keeping `requiredBytes <= budget` and
    /// preserving the 1/4 margin.
    func testNativeDecodeReclaimsOverReservationAndIncreasesMobileHeldExperts() throws {
        let config = try Self.realConfig("a")
        var census = Qwen4HeldExpertPlanTests.realCensus("a")
        census.cleanMapping = Qwen4CleanMappingPlanTests.aMapping

        // 8 GB iPhone 16 Pro profile (`7A2492C5`): process limit 6 GiB, physical
        // 8,016,297,984 B, entry 82,413,552 B, declared budget 3.48 GB.
        let positions = 30 + 4_096 - 1
        var phoneBase = Qwen4MemoryPolicy.iPhone8GB
        phoneBase.maximumBufferBytes = .max
        // GPU residency ceiling matching `7A2492C5`'s `deviceWidth = 32` without reclamation.
        let phoneGPUCeiling: UInt64 = 5_666_146_688
        phoneBase.residencyCeilingBytes = phoneGPUCeiling
        var phoneNative = phoneBase
        phoneNative.nativeDecode = true

        let rule = Qwen4HeldExpertRule(
            physicalMemoryBytes: 8_016_297_984,
            processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
            entryFootprintBytes: 82_413_552,
            mappedBytesStayResident: true)
        let budget: UInt64 = 3_480_000_000

        let mlxLadder = Qwen4DialLadder(
            census: census, config: config, policy: phoneBase,
            residencyCeilingBytes: phoneGPUCeiling, heldExpertRule: rule)
        let nativeLadder = Qwen4DialLadder(
            census: census, config: config, policy: phoneNative,
            residencyCeilingBytes: phoneGPUCeiling, heldExpertRule: rule)

        let mlxPlan = try XCTUnwrap(
            mlxLadder.choice(budgetBytes: budget, positions: positions, blockTokens: 30))
        let nativePlan = try XCTUnwrap(
            nativeLadder.choice(budgetBytes: budget, positions: positions, blockTokens: 30))

        // Non-native plan keeps its full MLX cache and unattributed allowance.
        XCTAssertEqual(mlxPlan.mlxCacheBytes, 256_000_000)
        XCTAssertEqual(mlxPlan.transientExecutionBytes, Qwen4MemoryPolicy.unattributedBytes)
        XCTAssertNil(mlxPlan.nativeDecodeBytes)

        // Native plan reclaims MLX cache + unattributed over-reservation and
        // increases held experts over the MLX baseline by at least +4.
        XCTAssertNotNil(nativePlan.nativeDecodeBytes)
        XCTAssertLessThan(nativePlan.mlxCacheBytes, mlxPlan.mlxCacheBytes)
        XCTAssertLessThan(nativePlan.transientExecutionBytes, mlxPlan.transientExecutionBytes)
        XCTAssertGreaterThanOrEqual(
            nativePlan.heldExpertsPerLayer, 22,
            "8 GB iPhone native held width should increase from 18 by +4..6 (got \(nativePlan.heldExpertsPerLayer))")
        XCTAssertGreaterThanOrEqual(
            nativePlan.heldExpertsPerLayer, mlxPlan.heldExpertsPerLayer + 4,
            "8 GB iPhone native held width should increase by >= +4 over MLX (\(mlxPlan.heldExpertsPerLayer) -> \(nativePlan.heldExpertsPerLayer))")
        XCTAssertLessThanOrEqual(nativePlan.requiredBytes, budget)
        // 1/4 device margin is strictly preserved (including clean-mapped locked bytes).
        XCTAssertEqual(rule.marginBytes, StatedDeviceCeiling.evidencedProcessLimitBytes / 4)
        XCTAssertEqual(nativePlan.heldWidthChoice?.bound, .margin)
        let shortestNative = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: census, config: config,
            policy: phoneNative.withContext(positions), budgetBytes: 0, blockTokens: 30,
            heldExpertsPerLayer: nativePlan.heldExpertsPerLayer)
        XCTAssertLessThanOrEqual(
            shortestNative.requiredBytes + shortestNative.mappedResidentBytes,
            rule.ceilingBytes)

        // Rungs where the native pass cannot run (floor, layerDense, or held == 0)
        // must NOT shrink mlxCacheBytes or transientExecutionBytes.
        for rung in [Qwen4MemoryRung.floor, .layerDense, .layerDenseAndHead] {
            let unheldNative = Qwen4MemoryPlan.plan(
                rung: rung, census: census, config: config,
                policy: phoneNative.withContext(positions), budgetBytes: 0)
            XCTAssertEqual(unheldNative.heldExpertsPerLayer, 0, rung.rawValue)
            XCTAssertEqual(unheldNative.mlxCacheBytes, phoneNative.mlxCacheBytes, rung.rawValue)
            XCTAssertEqual(
                unheldNative.transientExecutionBytes, phoneNative.transientExecutionBytes,
                rung.rawValue)
        }

        // MTP depth 3 still fits beside the wider held pool on the 8 GB iPhone.
        let mtpChosen = try XCTUnwrap(
            nativeLadder.mtpChoice(
                budgetBytes: budget, positions: positions, blockTokens: 30,
                holdsExperts: true, enabled: true,
                evidence: Qwen4MTPEvidence.forHead(
                    sourceRevision: "b2ba2a33a33b9885ec2795ad418bcf54735499d1", thinking: false)))
        XCTAssertEqual(mtpChosen.mtp.depth, 3)
        XCTAssertGreaterThanOrEqual(mtpChosen.plan.heldExpertsPerLayer, 22)
        XCTAssertLessThanOrEqual(mtpChosen.plan.requiredBytes + mtpChosen.mtp.bytes, budget)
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

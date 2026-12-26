import Foundation
import MinirunKit
import ModelAdapters
import StorageCore
import XCTest

@testable import MinirunRunners

/// The slab width a run gets when it states none, the width it gets when it
/// states one, and the run record's reads and hits by phase.
///
/// The ladder is held by arithmetic at the published geometry: a slot costs
/// 3 x 6,266,880 B, so twelve slots cost 75,202,560 B more than eight and
/// twenty cost 225,607,680 B more. A wider rung is paid for out of the headroom
/// the eight-slot plan leaves at the policy's ceilings, so each step is the
/// policy floor plus that difference, and both floors keep eight.
final class DeepSeekV41SlabWidthTests: XCTestCase {
    private typealias Budget = DeepSeekV41ProductMemoryBudget

    private static func slabBytes(_ slots: Int) -> UInt64? {
        Budget.slabExpertPoolBytes(slotsPerProjection: slots)
    }

    static func publishedConfig() throws -> DeepSeekV41Config {
        let directory = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../Fixtures/deepseek-v41")
            .standardizedFileURL
        return try DeepSeekV41Config(
            inferenceJSON: try Data(
                contentsOf: directory.appendingPathComponent("inference-config.json")),
            huggingFaceJSON: try Data(
                contentsOf: directory.appendingPathComponent("config.json")))
    }

    private func width(
        _ budget: UInt64, _ policy: Budget.Policy, cache: UInt64 = 0
    ) throws -> Int {
        try Budget.budgetExpertSlabSlotsPerProjection(
            declaredBudgetBytes: budget, config: Self.publishedConfig(), mlxCacheBytes: cache,
            slabBytes: Self.slabBytes(_:), policy: policy)
    }

    // MARK: - The ladder

    func testBothPoliciesClimbEightTwelveTwenty() {
        for policy in [Budget.macOSProductPolicy, Budget.iOSProductPolicy] {
            XCTAssertEqual(policy.expertSlabSlotLadder, [8, 12, 20], policy.name)
        }
        XCTAssertEqual(Self.slabBytes(8), 150_405_120)
        XCTAssertEqual(Self.slabBytes(12), 225_607_680)
        XCTAssertEqual(Self.slabBytes(20), 376_012_800)
    }

    /// macOS: eight at and below the 3.41 GB floor, twelve from 3,485,202,560 B,
    /// twenty from 3,635,607,680 B.
    func testTheMacLadderAtTheFloorAndEitherSideOfEachStep() throws {
        let policy = Budget.macOSProductPolicy
        XCTAssertEqual(
            policy.minimumBudgetBytes, 3_410_000_000,
            "3.41 GB since 2026-12-04, for the retained host term")
        XCTAssertEqual(3_410_000_000 + 75_202_560, 3_485_202_560)
        XCTAssertEqual(3_410_000_000 + 225_607_680, 3_635_607_680)
        let expected: [(UInt64, Int)] = [
            (3_409_999_999, 8),
            (3_410_000_000, 8),
            (3_435_591_168, 8),  // twelve's own requirement: the floor's padding is not headroom
            (3_485_202_559, 8),
            (3_485_202_560, 12),
            (3_635_607_679, 12),
            (3_635_607_680, 20),
            (15_000_000_000, 20),
        ]
        for (budget, slots) in expected {
            XCTAssertEqual(try width(budget, policy), slots, "macOS at \(budget)")
        }
    }

    /// iOS: eight at the 1.9 GB floor even though twelve's own requirement,
    /// 1,833,584,128 B, is below it; twelve from 1,975,202,560 B, twenty from
    /// 2,125,607,680 B.
    func testTheIPhoneLadderAtTheFloorAndEitherSideOfEachStep() throws {
        let policy = Budget.iOSProductPolicy
        XCTAssertEqual(policy.minimumBudgetBytes, 1_900_000_000, "the floor did not move")
        let expected: [(UInt64, Int)] = [
            (1_899_999_999, 8),
            (1_900_000_000, 8),
            (1_975_202_559, 8),
            (1_975_202_560, 12),
            (2_125_607_679, 12),
            (2_125_607_680, 20),
            (8_000_000_000, 20),
        ]
        for (budget, slots) in expected {
            XCTAssertEqual(try width(budget, policy), slots, "iOS at \(budget)")
        }
    }

    /// Whatever width the ladder picks, the plan at that width is admitted at
    /// the policy's ceilings and partitions the declared budget, and at the
    /// floors it is the eight-slot plan with its padding unchanged.
    func testTheChosenWidthsPlanIsAdmittedAndTheFloorsAreUnchanged() throws {
        let config = try Self.publishedConfig()
        let cases: [(Budget.Policy, [UInt64], UInt64)] = [
            (
                Budget.macOSProductPolicy,
                [3_410_000_000, 3_485_202_560, 3_500_000_000, 3_635_607_680, 15_000_000_000],
                54_510_278
            ),
            (
                Budget.iOSProductPolicy,
                [1_900_000_000, 1_975_202_560, 2_000_000_000, 2_125_607_680, 8_000_000_000],
                145_468_998
            ),
        ]
        for (policy, budgets, floorPadding) in cases {
            for budget in budgets {
                let slots = try width(budget, policy)
                let plan = try Budget.plan(
                    declaredBudgetBytes: budget, config: config,
                    promptTokenCount: policy.floorPromptTokens,
                    maximumNewTokens: policy.floorNewTokens,
                    expertPoolBytes: try XCTUnwrap(Self.slabBytes(slots)), mlxCacheBytes: 0,
                    policy: policy, gatherStacksOperands: false)
                XCTAssertTrue(plan.isAdmitted, "\(policy.name) \(slots) slots at \(budget)")
                XCTAssertTrue(plan.accountsForDeclaredBudget, "\(policy.name) at \(budget)")
                if budget == policy.minimumBudgetBytes {
                    XCTAssertEqual(slots, 8)
                    XCTAssertEqual(plan.requiredBudgetBytes, policy.minimumBudgetBytes)
                    XCTAssertEqual(plan.productFloorPaddingBytes, floorPadding, policy.name)
                }
            }
        }
    }

    /// The MLX cache a stated run reserves is a term of the same plan, so it
    /// moves each step by its size once it no longer fits in the padding.
    func testACacheInThePlanMovesTheSteps() throws {
        let policy = Budget.macOSProductPolicy
        // 3,355,489,722 + 100,000,000 = 3,455,489,722 required at eight slots
        // with native packed KV caches (down from 3,460,812,386 before packed KV).
        XCTAssertEqual(try width(3_530_692_281, policy, cache: 100_000_000), 8)
        XCTAssertEqual(try width(3_530_692_282, policy, cache: 100_000_000), 12)
    }

    // MARK: - Explicit against budget-derived

    private func resolve(
        _ knobs: RunKnobs, budget: UInt64 = 3_410_000_000
    ) throws -> DeepSeekV41EffectiveKnobs {
        try DeepSeekV41EffectiveKnobs.resolve(
            knobs, scale: .product, declaredBudgetBytes: budget)
    }

    func testAWidthTheRunDidNotStateIsBudgetDerivedAndTheRecordSaysSo() throws {
        var knobs = RunKnobs()
        knobs.expertSlabPool = true
        let derived = try resolve(knobs)
        XCTAssertEqual(derived.expertSlabSlotsSource, .budget)
        XCTAssertEqual(derived.asStrings["expertSlabSlotsSource"], "budget")

        knobs.expertSlabSlots = 12
        let stated = try resolve(knobs)
        XCTAssertEqual(stated.expertSlabSlotsSource, .explicit)
        XCTAssertEqual(stated.expertSlabSlotsPerProjection, 12)
        XCTAssertEqual(stated.asStrings["expertSlabSlotsSource"], "explicit")

        // A copying run records neither.
        XCTAssertNil(try resolve(RunKnobs()).asStrings["expertSlabSlotsSource"])
    }

    /// Twelve stated at the Mac floor does not fit an eleven-token chat and is
    /// refused before anything is read, by the plan's own number.
    func testAnExplicitWidthThatDoesNotFitIsRefused() async throws {
        var knobs = RunKnobs()
        knobs.expertSlabPool = true
        knobs.expertSlabSlots = 12
        let prompt = Array(1...11)
        let expected = try Budget.plan(
            declaredBudgetBytes: 3_410_000_000, config: Self.publishedConfig(),
            promptTokenCount: prompt.count, maximumNewTokens: 2,
            expertPoolBytes: 225_607_680, mlxCacheBytes: 0, gatherStacksOperands: false)
        XCTAssertFalse(expected.isAdmitted)
        do {
            _ = try await run(knobs: knobs, prompt: prompt, budget: 3_410_000_000)
            XCTFail("twelve slab slots at the Mac floor were accepted")
        } catch let error as RunError {
            XCTAssertEqual(
                error,
                .budgetBelowMinimum(
                    declared: 3_410_000_000, minimum: expected.requiredBudgetBytes,
                    model: .deepseekV41Flash))
        } catch {
            XCTFail("refused with \(error), not by the plan")
        }

        // The same width at a budget that holds it runs, and is recorded as stated.
        let record = try await run(knobs: knobs, prompt: prompt, budget: 3_475_202_560)
        XCTAssertEqual(record.configuration["expertSlabSlotsPerProjection"], "12")
        XCTAssertEqual(record.configuration["expertSlabSlotsSource"], "explicit")
    }

    /// The width the artifact was opened with is the one the record and the
    /// acceptance state, not the floor width the knobs held before it opened.
    func testTheRecordStatesTheWidthTheBudgetChose() async throws {
        var knobs = RunKnobs()
        knobs.expertSlabPool = true
        let atFloor = try await run(knobs: knobs, prompt: [1, 2, 3], budget: 3_410_000_000)
        XCTAssertEqual(atFloor.configuration["expertSlabSlotsPerProjection"], "8")
        XCTAssertEqual(atFloor.configuration["expertSlabSlotsSource"], "budget")
        XCTAssertEqual(atFloor.acceptedSlabSlots, 8)

        let wider = try await run(knobs: knobs, prompt: [1, 2, 3], budget: 3_635_607_680)
        XCTAssertEqual(wider.configuration["expertSlabSlotsPerProjection"], "20")
        XCTAssertEqual(wider.configuration["expertSlabSlotsSource"], "budget")
        XCTAssertEqual(wider.acceptedSlabSlots, 20)
        XCTAssertEqual(wider.expertPoolBytes, 376_012_800)
    }

    // MARK: - Reads and hits by phase

    /// Every pass before the first token is prefill, replayed ids included,
    /// and the record's four counts sum to its two totals. The fake counts
    /// three reads and two hits a pass against whatever phase the engine set.
    func testTheRecordSplitsReadsAndHitsAtTheFirstToken() async throws {
        // A seven-id prompt replayed as a three-id block and four passes, then
        // two decode passes: five prefill passes and two decode passes.
        let record = try await run(
            knobs: RunKnobs(), prompt: Array(1...7), budget: 3_410_000_000,
            firstBlockTokens: 3, newTokens: 3)
        XCTAssertEqual(record.prefill, DeepSeekV41ExpertTileCounts(reads: 15, hits: 10))
        XCTAssertEqual(record.decode, DeepSeekV41ExpertTileCounts(reads: 6, hits: 4))
        XCTAssertEqual(record.prefill.reads + record.decode.reads, record.totals.reads)
        XCTAssertEqual(record.prefill.hits + record.decode.hits, record.totals.hits)
        XCTAssertEqual(record.totals, DeepSeekV41ExpertTileCounts(reads: 21, hits: 14))
    }

    // MARK: - Adaptive per-layer SLRU sizing and Layer 1+2 defaults

    /// Published 1017 census with exact clean-mappable packed FP8 bytes per block
    /// (6,836,715,520 B across 40 blocks, including `attn.wo_a`'s 33,554,432 B
    /// per block) vs zero credit (removable storage).
    private static func published1017Census(cleanMappable: Bool) throws -> DeepSeekV4MemoryDial.Census {
        var read = [UInt64](repeating: 170_240_984, count: 40)
        var resident = [UInt64](repeating: 174_959_576, count: 40)
        var clean = [UInt64](repeating: 162_004_992, count: 40)
        for block in [24, 28, 32, 36] {
            read[block] = 175_844_312
            resident[block] = 180_693_976
            clean[block] += 5_242_880
        }
        for block in [2, 8] {
            read[block] = 186_462_424
            resident[block] = 191_312_088
            clean[block] += 5_242_880
        }
        read[20] = 181_219_544
        resident[20] = 186_069_208
        clean[20] += 5_242_880
        read[1] = 327_789_528
        resident[1] = 337_243_096
        clean[1] += 157_286_400
        read[14] = 344_010_968
        resident[14] = 353_595_608
        clean[14] += 5_242_880 + 157_286_400
        return try DeepSeekV4MemoryDial.Census(
            layerReadBytes: read,
            layerResidentBytes: resident,
            layerCleanMappableDenseBytes: cleanMappable ? clean : nil,
            globals: DeepSeekV4MemoryDial.Globals(
                headResidentBytes: 1_323_827_200,
                headReadBytesPerToken: 1_323_827_200,
                embeddingResidentBytes: 1_323_827_200,
                embeddingReadBytesPerToken: 10_240),
            expertBytesPerToken: 4_512_153_600)
    }

    private static func publishedPerLayerSlabBytes(_ width: Int) -> UInt64? {
        guard width > 0 else { return nil }
        let perProj = ExpertSlabPool.reservedBytes(
            width: width, packedBytes: 5_898_240, scaleBytes: 368_640, hasBiases: false,
            pageSize: 16_384)
        return perProj * 3 * 40
    }

    private static func publishedPerLayerLargestArrayBytes(_ width: Int) -> UInt64? {
        guard width > 0 else { return nil }
        return UInt64(width) * 5_898_240
    }

    func testAdaptivePerLayerSLRUSizesFromCleanMappingCreditAndNeverDisplacesDense() throws {
        let config = try Self.publishedConfig()
        let credited = try Self.published1017Census(cleanMappable: true)
        let uncredited = try Self.published1017Census(cleanMappable: false)
        XCTAssertEqual(credited.cleanMappableDenseBytes, 6_836_715_520)
        XCTAssertEqual(uncredited.cleanMappableDenseBytes, 0)

        let mac = Budget.macOSProductPolicy
        let cache = DeepSeekV41EffectiveKnobs.maximumDefaultMLXCacheBytes
        let scaleScratch: UInt64 = 4_915_200

        // 15 GB Balanced on internal storage (clean mmap credit active):
        // pins all 40 dense blocks + head (1.893 GB dirty) + 4.816 GB floor = 6.709 GB,
        // leaving 8.291 GB -> picks width = 11 (8.273 GB, activating SLRU protected segment
        // of 8 slots + 3 probationary), NOT width = 12 (9.024 GB).
        let balancedWidth = try Budget.budgetPerLayerExpertSlabWidth(
            declaredBudgetBytes: 15_000_000_000, config: config, census: credited,
            promptTokenCount: 11, maximumNewTokens: 40, mlxCacheBytes: cache,
            retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
            slabBytes: Self.publishedPerLayerSlabBytes,
            largestArrayBytes: Self.publishedPerLayerLargestArrayBytes,
            policy: mac, residencyCeilingBytes: 48_000_000_000,
            maximumBufferBytes: 32_000_000_000)
        XCTAssertEqual(balancedWidth, 11)
        XCTAssertEqual(
            ExpertSlabPool.protectedCapacity(width: 11, minimumWidth: 6, policy: .slru), 8,
            "width 11 activates an 8-slot SLRU protected segment + 3 probationary")

        // Verify the resulting pin plan at 15 GB pins ALL 40 blocks + output head
        // and stays strictly within 15.000 GB.
        let chosenPool = try XCTUnwrap(Self.publishedPerLayerSlabBytes(try XCTUnwrap(balancedWidth)))
        let priced = try Budget.plan(
            declaredBudgetBytes: .max, config: config, promptTokenCount: 11,
            maximumNewTokens: 40, expertPoolBytes: chosenPool, mlxCacheBytes: cache,
            retainedHostBytes: scaleScratch, policy: mac, gatherStacksOperands: false)
        let floor = try XCTUnwrap(DeepSeekV41MemoryDialInputs.floor(pricing: priced, policy: mac))
        let pinPlan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: 15_000_000_000, census: credited, floor: floor, maximumNewTokens: 40)
        XCTAssertEqual(pinPlan.pinnedLayers.count, 40)
        XCTAssertEqual(pinPlan.pinnedGlobals?.unit, .outputHead)
        XCTAssertLessThanOrEqual(pinPlan.projectedPeakBytes, 15_000_000_000)
        XCTAssertNil(pinPlan.runtimeValidationError)

        // 15 GB on removable storage (zero clean-mapping credit): returns nil so
        // all 40 dense blocks + output head stay pinned via copying pool.
        let removableWidth = try Budget.budgetPerLayerExpertSlabWidth(
            declaredBudgetBytes: 15_000_000_000, config: config, census: uncredited,
            promptTokenCount: 11, maximumNewTokens: 40, mlxCacheBytes: cache,
            retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
            slabBytes: Self.publishedPerLayerSlabBytes, policy: mac)
        XCTAssertNil(removableWidth)

        // 3.41 GB Mac Floor and 1.9 GB iOS Floor: returns nil.
        XCTAssertNil(
            try Budget.budgetPerLayerExpertSlabWidth(
                declaredBudgetBytes: mac.minimumBudgetBytes, config: config, census: credited,
                promptTokenCount: 11, maximumNewTokens: 40, mlxCacheBytes: 0,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                slabBytes: Self.publishedPerLayerSlabBytes, policy: mac))
        XCTAssertNil(
            try Budget.budgetPerLayerExpertSlabWidth(
                declaredBudgetBytes: Budget.iOSProductPolicy.minimumBudgetBytes, config: config,
                census: credited, promptTokenCount: 11, maximumNewTokens: 40, mlxCacheBytes: 0,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                slabBytes: Self.publishedPerLayerSlabBytes, policy: Budget.iOSProductPolicy))

        // GPU residency ceiling counts gross dense bytes (including clean-mapped),
        // capping width when GPU working set is tighter than footprint budget.
        let gpuCapped = try Budget.budgetPerLayerExpertSlabWidth(
            declaredBudgetBytes: 32_000_000_000, config: config, census: credited,
            promptTokenCount: 11, maximumNewTokens: 40, mlxCacheBytes: cache,
            retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
            slabBytes: Self.publishedPerLayerSlabBytes, policy: mac,
            residencyCeilingBytes: 20_000_000_000)
        XCTAssertEqual(
            gpuCapped, 8,
            "20 GB GPU ceiling - 13.546 GB gross dense+head+floor = 6.454 GB -> width 8")

        // maximumBufferBytes caps width so no single array exceeds the Metal limit.
        let bufCapped = try Budget.budgetPerLayerExpertSlabWidth(
            declaredBudgetBytes: 64_000_000_000, config: config, census: credited,
            promptTokenCount: 11, maximumNewTokens: 40, mlxCacheBytes: cache,
            retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
            slabBytes: Self.publishedPerLayerSlabBytes,
            largestArrayBytes: Self.publishedPerLayerLargestArrayBytes,
            policy: mac, maximumBufferBytes: 10 * 5_898_240)
        XCTAssertEqual(bufCapped, 10)
    }

    func testEffectiveResidencyAndHostAvailableMemoryCappingPreventsCompressionCliff() throws {
        let config = try Self.publishedConfig()
        let credited = try Self.published1017Census(cleanMappable: true)
        let mac = Budget.macOSProductPolicy
        let cache = DeepSeekV41EffectiveKnobs.maximumDefaultMLXCacheBytes
        let scaleScratch: UInt64 = 4_915_200
        let ram64GiB: UInt64 = 64 << 30
        let workingSet64GiB: UInt64 = 55_619_829_760  // ~51.8 GiB
        let entryFootprint: UInt64 = 130_000_000
        let reserve = NativeGPUResidencyAccounting.nonWeightWorkingSetReserveBytes

        // Live host available memory probe returns a sensible positive bound on macOS.
        if let liveAvailable = ProcessFootprint.hostAvailableMemory() {
            XCTAssertGreaterThan(liveAvailable, 0)
            XCTAssertLessThanOrEqual(liveAvailable, ProcessInfo.processInfo.physicalMemory)
        }

        // GPU-only effective ceiling deducts entry baseline + non-weight reserve.
        let gpuOnly = Budget.effectiveResidencyCeilingBytes(
            residencyCeilingBytes: workingSet64GiB,
            entryFootprintBytes: entryFootprint,
            entryGPUAllocatedBytes: 200_000_000,
            hostAvailableBytes: nil,
            physicalMemoryBytes: ram64GiB,
            hasProcessMemoryLimit: false)
        XCTAssertEqual(gpuOnly, workingSet64GiB - 200_000_000 - reserve)

        // With 43.3 GB post-verify available on a 64 GiB Mac, macOS headroom is
        // max(4 GiB, 64 GiB / 16) = 4,294,967,296 B (4 GiB), capping gross
        // residency to ~39.01 GB (tighter than the 55.2 GB GPU ceiling).
        let hostAvailable43GB: UInt64 = 43_300_000_000
        let effective43GB = try XCTUnwrap(
            Budget.effectiveResidencyCeilingBytes(
                residencyCeilingBytes: workingSet64GiB,
                entryFootprintBytes: entryFootprint,
                entryGPUAllocatedBytes: 0,
                hostAvailableBytes: hostAvailable43GB,
                physicalMemoryBytes: ram64GiB,
                hasProcessMemoryLimit: false))
        XCTAssertEqual(effective43GB, hostAvailable43GB - (4 << 30))

        // At 36 GB budget: raw GPU ceiling alone would pick W = 38 (42.12 GB gross,
        // triggering 27 GB OS compression on 43-46 GB available). With effectiveCeiling,
        // width caps safely to W = 33 (~38.4 GB gross, ~35.2 GB actual dirty+clean),
        // never exceeding declared budget.
        let uncapped36 = try Budget.budgetPerLayerExpertSlabWidth(
            declaredBudgetBytes: 36_000_000_000, config: config, census: credited,
            promptTokenCount: 11, maximumNewTokens: 40, mlxCacheBytes: cache,
            retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
            slabBytes: Self.publishedPerLayerSlabBytes,
            largestArrayBytes: Self.publishedPerLayerLargestArrayBytes,
            policy: mac, residencyCeilingBytes: workingSet64GiB,
            maximumBufferBytes: 38_000_000_000)
        XCTAssertEqual(uncapped36, 38)

        let capped36 = try Budget.budgetPerLayerExpertSlabWidth(
            declaredBudgetBytes: 36_000_000_000, config: config, census: credited,
            promptTokenCount: 11, maximumNewTokens: 40, mlxCacheBytes: cache,
            retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
            slabBytes: Self.publishedPerLayerSlabBytes,
            largestArrayBytes: Self.publishedPerLayerLargestArrayBytes,
            policy: mac, residencyCeilingBytes: effective43GB,
            maximumBufferBytes: 38_000_000_000)
        XCTAssertEqual(capped36, 33)

        // Passing the same effectiveCeiling to DeepSeekV4MemoryDial.plan ensures
        // all 40 dense blocks + output head stay pinned and 0 extra residentExperts
        // sneak into the leftover declared budget past the host/GPU ceiling.
        let pool36 = try XCTUnwrap(Self.publishedPerLayerSlabBytes(try XCTUnwrap(capped36)))
        let priced36 = try Budget.plan(
            declaredBudgetBytes: .max, config: config, promptTokenCount: 11,
            maximumNewTokens: 40, expertPoolBytes: pool36, mlxCacheBytes: cache,
            retainedHostBytes: scaleScratch, policy: mac, gatherStacksOperands: false)
        let floor36 = try XCTUnwrap(DeepSeekV41MemoryDialInputs.floor(pricing: priced36, policy: mac))
        let dial36 = try DeepSeekV4MemoryDial.plan(
            budgetBytes: 36_000_000_000, census: credited, floor: floor36, maximumNewTokens: 40,
            residencyCeilingBytes: effective43GB)
        XCTAssertEqual(dial36.pinnedLayers.count, 40)
        XCTAssertEqual(dial36.pinnedGlobals?.unit, .outputHead)
        XCTAssertEqual(dial36.residentExperts?.count ?? 0, 0)
        XCTAssertLessThanOrEqual(dial36.projectedPeakBytes, 36_000_000_000)

        // 15 GB Balanced and 24 GB stay completely unaffected at 43.3 GB available.
        let balanced15 = try Budget.budgetPerLayerExpertSlabWidth(
            declaredBudgetBytes: 15_000_000_000, config: config, census: credited,
            promptTokenCount: 11, maximumNewTokens: 40, mlxCacheBytes: cache,
            retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
            slabBytes: Self.publishedPerLayerSlabBytes, policy: mac,
            residencyCeilingBytes: effective43GB)
        XCTAssertEqual(balanced15, 11)
        let mid24 = try Budget.budgetPerLayerExpertSlabWidth(
            declaredBudgetBytes: 24_000_000_000, config: config, census: credited,
            promptTokenCount: 11, maximumNewTokens: 40, mlxCacheBytes: cache,
            retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
            slabBytes: Self.publishedPerLayerSlabBytes, policy: mac,
            residencyCeilingBytes: effective43GB)
        XCTAssertEqual(mid24, 22)

        // Tight host available memory returns nil rather than displacing dense blocks.
        let tightCeiling = try XCTUnwrap(
            Budget.effectiveResidencyCeilingBytes(
                residencyCeilingBytes: workingSet64GiB,
                entryFootprintBytes: entryFootprint,
                hostAvailableBytes: 15_000_000_000,
                physicalMemoryBytes: ram64GiB,
                hasProcessMemoryLimit: false))
        XCTAssertNil(
            try Budget.budgetPerLayerExpertSlabWidth(
                declaredBudgetBytes: 36_000_000_000, config: config, census: credited,
                promptTokenCount: 11, maximumNewTokens: 40, mlxCacheBytes: cache,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                slabBytes: Self.publishedPerLayerSlabBytes, policy: mac,
                residencyCeilingBytes: tightCeiling))

        // Process-limited devices (iOS/iPadOS) reserve 1/4 of available memory and saturate at 0.
        let iosCeiling = Budget.effectiveResidencyCeilingBytes(
            residencyCeilingBytes: 8_000_000_000,
            entryFootprintBytes: 100_000_000,
            hostAvailableBytes: 6_000_000_000,
            physicalMemoryBytes: 8 << 30,
            hasProcessMemoryLimit: true)
        XCTAssertEqual(iosCeiling, 4_500_000_000)
        XCTAssertEqual(
            Budget.effectiveResidencyCeilingBytes(
                residencyCeilingBytes: 100_000_000,
                entryFootprintBytes: 200_000_000,
                hostAvailableBytes: 1_000_000_000,
                physicalMemoryBytes: 16 << 30,
                hasProcessMemoryLimit: false),
            0)
        XCTAssertNil(
            Budget.effectiveResidencyCeilingBytes(
                residencyCeilingBytes: nil,
                entryFootprintBytes: 0,
                hostAvailableBytes: nil))
    }

    func testLayer12ConfigurationDefaultsAndOptOutsAndRemovableStorageGuard() throws {
        let defaultKnobs = try DeepSeekV41EffectiveKnobs.resolve(
            RunKnobs(),
            scale: .stated(minimumBudgetBytes: 3_410_000_000, maximumNewTokens: 64),
            declaredBudgetBytes: 15_000_000_000)

        // Default on internal storage (App path: environment == nil), scaled for 64 GiB @ 15 GB.
        let internalDefault = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: true,
            allowsAdaptivePerLayerSlab: true,
            knobs: defaultKnobs,
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 64 << 30,
            hasProcessMemoryLimit: false,
            environment: nil)
        XCTAssertTrue(internalDefault.mapsCleanDenseWeights)
        XCTAssertTrue(internalDefault.allowsAdaptivePerLayerSlab)
        XCTAssertNil(internalDefault.explicitPerLayerSlabWidth)
        XCTAssertEqual(internalDefault.expertCachePolicy, .slru)
        XCTAssertTrue(internalDefault.expertsBypassFileCache)
        XCTAssertTrue(internalDefault.expertsUseUBCVictimCache)
        XCTAssertEqual(internalDefault.ubcCompressedBytesTripThreshold, 3_750_000_000)
        XCTAssertEqual(internalDefault.ubcCompressedBytesRecoverThreshold, 2_812_500_000)
        XCTAssertEqual(
            internalDefault.ubcVictimCacheConfiguration?.compressedBytesTripThreshold,
            3_750_000_000)
        XCTAssertFalse(internalDefault.locksResidentWeights)

        // Tight/mobile budget keeps the strict 256 MiB / 192 MiB UBC watermark.
        let mobileDefault = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: true,
            allowsAdaptivePerLayerSlab: true,
            knobs: defaultKnobs,
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 24 << 30,
            hasProcessMemoryLimit: true,
            environment: nil)
        XCTAssertEqual(mobileDefault.ubcCompressedBytesTripThreshold, 256 << 20)
        XCTAssertEqual(mobileDefault.ubcCompressedBytesRecoverThreshold, 192 << 20)

        // Removable storage strictly disables clean mmap even if env asks for it.
        let removableForced = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: false,
            allowsAdaptivePerLayerSlab: true,
            knobs: defaultKnobs,
            environment: ["MINIRUN_V41_CLEAN_MMAP": "1"])
        XCTAssertFalse(removableForced.mapsCleanDenseWeights)

        // Product scale disables adaptive per-layer slab by default.
        let productDefault = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: true,
            allowsAdaptivePerLayerSlab: false,
            knobs: defaultKnobs,
            environment: nil)
        XCTAssertFalse(productDefault.allowsAdaptivePerLayerSlab)

        // Env opt-outs (`0`) cleanly disable each feature for A/B ablation.
        let optedOut = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: true,
            allowsAdaptivePerLayerSlab: true,
            knobs: defaultKnobs,
            environment: [
                "MINIRUN_V41_CLEAN_MMAP": "0",
                "MINIRUN_V41_PER_LAYER_SLAB_WIDTH": "0",
                "MINIRUN_V41_EXPERT_UBC_VICTIM_CACHE": "0",
                "MINIRUN_V41_EXPERT_NOCACHE": "0",
            ])
        XCTAssertFalse(optedOut.mapsCleanDenseWeights)
        XCTAssertFalse(optedOut.allowsAdaptivePerLayerSlab)
        XCTAssertNil(optedOut.explicitPerLayerSlabWidth)
        XCTAssertFalse(optedOut.expertsBypassFileCache)
        XCTAssertFalse(optedOut.expertsUseUBCVictimCache)
        XCTAssertNil(
            optedOut.ubcVictimCacheConfiguration,
            "disabling UBC must pass nil configuration so ExpertSlabPool does not re-enable it")

        // Explicit positive UBC trip override in MiB (only via environment instruments).
        let explicitUBC = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: true,
            allowsAdaptivePerLayerSlab: true,
            knobs: defaultKnobs,
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 64 << 30,
            hasProcessMemoryLimit: false,
            environment: ["MINIRUN_V41_UBC_TRIP_MIB": "256"])
        XCTAssertEqual(explicitUBC.ubcCompressedBytesTripThreshold, 256 << 20)
        XCTAssertEqual(explicitUBC.ubcCompressedBytesRecoverThreshold, 192 << 20)

        // Explicit positive width overrides adaptive sizing.
        let explicit = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: true,
            allowsAdaptivePerLayerSlab: true,
            knobs: defaultKnobs,
            environment: ["MINIRUN_V41_PER_LAYER_SLAB_WIDTH": "6"])
        XCTAssertFalse(explicit.allowsAdaptivePerLayerSlab)
        XCTAssertEqual(explicit.explicitPerLayerSlabWidth, 6)

        // Invalid values are refused by name.
        XCTAssertThrowsError(
            try DeepSeekV41Layer12Configuration.resolve(
                isInternalNonRemovableStorage: true,
                allowsAdaptivePerLayerSlab: true,
                knobs: defaultKnobs,
                environment: ["MINIRUN_V41_PER_LAYER_SLAB_WIDTH": "-1"]))
        XCTAssertThrowsError(
            try DeepSeekV41Layer12Configuration.resolve(
                isInternalNonRemovableStorage: true,
                allowsAdaptivePerLayerSlab: true,
                knobs: defaultKnobs,
                environment: ["MINIRUN_V41_CLEAN_MMAP": "maybe"]))
        XCTAssertThrowsError(
            try DeepSeekV41Layer12Configuration.resolve(
                isInternalNonRemovableStorage: true,
                allowsAdaptivePerLayerSlab: true,
                knobs: defaultKnobs,
                environment: ["MINIRUN_V41_UBC_TRIP_MIB": "0"]))
    }

    func testAdaptiveUBCGhostCapacityScalingAndEnvOverride() throws {
        let defaultKnobs = try DeepSeekV41EffectiveKnobs.resolve(
            RunKnobs(),
            scale: .stated(minimumBudgetBytes: 3_410_000_000, maximumNewTokens: 64),
            declaredBudgetBytes: 15_000_000_000)

        // Tight / jetsam-limited / low-headroom / small-bank configurations stay at 32.
        let ios = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: true,
            allowsAdaptivePerLayerSlab: true,
            knobs: defaultKnobs,
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 64 << 30,
            hasProcessMemoryLimit: true,
            expertCount: 384,
            environment: nil)
        XCTAssertEqual(ios.ubcGhostCapacity, 32)
        XCTAssertEqual(ios.ubcVictimCacheConfiguration?.ghostCapacity, 32)

        let lowHeadroom = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: true,
            allowsAdaptivePerLayerSlab: true,
            knobs: defaultKnobs,
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 24 << 30,
            hasProcessMemoryLimit: false,
            expertCount: 384,
            environment: nil)
        XCTAssertEqual(lowHeadroom.ubcGhostCapacity, 32)

        let smallBank = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: true,
            allowsAdaptivePerLayerSlab: true,
            knobs: defaultKnobs,
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 64 << 30,
            hasProcessMemoryLimit: false,
            expertCount: 256,
            environment: nil)
        XCTAssertEqual(smallBank.ubcGhostCapacity, 32)

        // Large-RAM host with V4.1 384-expert bank scales ghostCapacity smoothly.
        let mac64At15 = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: true,
            allowsAdaptivePerLayerSlab: true,
            knobs: defaultKnobs,
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 64 << 30,
            hasProcessMemoryLimit: false,
            expertCount: 384,
            environment: nil)
        XCTAssertEqual(
            mac64At15.ubcGhostCapacity,
            UBCVictimCache.Configuration.maximumScaledGhostCapacity)
        XCTAssertEqual(
            mac64At15.ubcVictimCacheConfiguration?.ghostCapacity,
            UBCVictimCache.Configuration.maximumScaledGhostCapacity)

        let mac64At36 = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: true,
            allowsAdaptivePerLayerSlab: true,
            knobs: defaultKnobs,
            declaredBudgetBytes: 36_000_000_000,
            physicalMemoryBytes: 64 << 30,
            hasProcessMemoryLimit: false,
            expertCount: 384,
            environment: nil)
        XCTAssertEqual(mac64At36.ubcGhostCapacity, 68)
        XCTAssertEqual(mac64At36.ubcVictimCacheConfiguration?.ghostCapacity, 68)

        // Explicit MINIRUN_V41_UBC_GHOST_CAPACITY overrides the computed value in both directions.
        let forcedBaseline = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: true,
            allowsAdaptivePerLayerSlab: true,
            knobs: defaultKnobs,
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 64 << 30,
            hasProcessMemoryLimit: false,
            expertCount: 384,
            environment: ["MINIRUN_V41_UBC_GHOST_CAPACITY": "32"])
        XCTAssertEqual(forcedBaseline.ubcGhostCapacity, 32)
        XCTAssertEqual(forcedBaseline.ubcVictimCacheConfiguration?.ghostCapacity, 32)

        let explicitGhost = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: true,
            allowsAdaptivePerLayerSlab: true,
            knobs: defaultKnobs,
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 64 << 30,
            hasProcessMemoryLimit: false,
            expertCount: 384,
            environment: ["MINIRUN_V41_UBC_GHOST_CAPACITY": "128"])
        XCTAssertEqual(explicitGhost.ubcGhostCapacity, 128)
        XCTAssertEqual(explicitGhost.ubcVictimCacheConfiguration?.ghostCapacity, 128)

        // Disabling UBC keeps ubcVictimCacheConfiguration nil even if ghost capacity is set.
        let disabledUBC = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: true,
            allowsAdaptivePerLayerSlab: true,
            knobs: defaultKnobs,
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 64 << 30,
            hasProcessMemoryLimit: false,
            expertCount: 384,
            environment: [
                "MINIRUN_V41_EXPERT_UBC_VICTIM_CACHE": "0",
                "MINIRUN_V41_UBC_GHOST_CAPACITY": "96",
            ])
        XCTAssertNil(disabledUBC.ubcVictimCacheConfiguration)

        for bad in ["0", "-1", "4097", "wide"] {
            XCTAssertThrowsError(
                try DeepSeekV41Layer12Configuration.resolve(
                    isInternalNonRemovableStorage: true,
                    allowsAdaptivePerLayerSlab: true,
                    knobs: defaultKnobs,
                    environment: ["MINIRUN_V41_UBC_GHOST_CAPACITY": bad]))
        }
    }

    func testPreAttnStagingBudgetPricingFloorGuardAndDiskIOTelemetry() throws {
        let config = try Self.publishedConfig()
        let credited = try Self.published1017Census(cleanMappable: true)
        let mac = Budget.macOSProductPolicy
        let cache = DeepSeekV41EffectiveKnobs.maximumDefaultMLXCacheBytes
        let scaleScratch: UInt64 = 4_915_200
        let defaultKnobs = try DeepSeekV41EffectiveKnobs.resolve(
            RunKnobs(),
            scale: .stated(minimumBudgetBytes: 3_410_000_000, maximumNewTokens: 64),
            declaredBudgetBytes: 15_000_000_000)

        // Default and explicit MINIRUN_V41_PREATTN_STAGE_TOP overrides (0..3).
        let def = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: true, allowsAdaptivePerLayerSlab: true,
            knobs: defaultKnobs, environment: nil)
        XCTAssertEqual(def.preAttnStageTopK, DeepSeekV41NativeChain.defaultPreAttnStageTopK)

        for value in [0, 1, 2, 3] {
            let resolved = try DeepSeekV41Layer12Configuration.resolve(
                isInternalNonRemovableStorage: true, allowsAdaptivePerLayerSlab: true,
                knobs: defaultKnobs,
                environment: ["MINIRUN_V41_PREATTN_STAGE_TOP": "\(value)"])
            XCTAssertEqual(resolved.preAttnStageTopK, value)
        }
        for bad in ["-1", "4", "abc"] {
            XCTAssertThrowsError(
                try DeepSeekV41Layer12Configuration.resolve(
                    isInternalNonRemovableStorage: true, allowsAdaptivePerLayerSlab: true,
                    knobs: defaultKnobs,
                    environment: ["MINIRUN_V41_PREATTN_STAGE_TOP": bad]))
        }

        // Floor (W=0), disabled (topK=0), and full-residency (W==maximumWidth) guard:
        // zero staging slots and zero reserved staging bytes.
        XCTAssertEqual(Budget.preAttnStagingSlotCount(stageTopK: 2, slabWidth: 0, maximumWidth: 384), 0)
        XCTAssertEqual(Budget.preAttnStagingSlotCount(stageTopK: 0, slabWidth: 11, maximumWidth: 384), 0)
        XCTAssertEqual(Budget.preAttnStagingSlotCount(stageTopK: 2, slabWidth: 384, maximumWidth: 384), 0)
        XCTAssertEqual(Budget.preAttnStagingSlotCount(stageTopK: 1, slabWidth: 11, maximumWidth: 384), 2)
        XCTAssertEqual(Budget.preAttnStagingSlotCount(stageTopK: 2, slabWidth: 11, maximumWidth: 384), 4)
        XCTAssertEqual(Budget.preAttnStagingSlotCount(stageTopK: 3, slabWidth: 11, maximumWidth: 384), 6)
        XCTAssertEqual(Budget.preAttnStagingSlotCount(stageTopK: 3, slabWidth: 2, maximumWidth: 4), 4)

        // Exact staging byte reservation at published MXFP4 geometry (18,800,640 B/slot).
        let gateGeo = TileGeometry(
            rows: 2304, cols: 5120, groupSize: 32, bits: 4,
            quantMode: .mxfp4, scaleDType: .uint8E8M0, scaleBlockRows: 1)
        let downGeo = TileGeometry(
            rows: 5120, cols: 2304, groupSize: 32, bits: 4,
            quantMode: .mxfp4, scaleDType: .uint8E8M0, scaleBlockRows: 1)
        let specs: [ExpertProjectionRole: ExpertProjectionSpec] = [
            .gate: ExpertProjectionSpec(role: .gate, geometry: gateGeo),
            .up: ExpertProjectionSpec(role: .up, geometry: gateGeo),
            .down: ExpertProjectionSpec(role: .down, geometry: downGeo),
        ]
        let layouts = (0..<40).map {
            ExpertLayerLayout(
                layer: $0, unitID: "layers\($0)", expertCount: 384, projections: specs,
                source: .custom)
        }
        XCTAssertEqual(Budget.perLayerStagingReservedBytes(layerLayouts: layouts, stagingSlots: 0), 0)
        XCTAssertEqual(
            Budget.perLayerStagingReservedBytes(layerLayouts: layouts, stagingSlots: 2),
            2 * 18_800_640)
        XCTAssertEqual(
            Budget.perLayerStagingReservedBytes(layerLayouts: layouts, stagingSlots: 4),
            4 * 18_800_640)
        XCTAssertEqual(
            Budget.perLayerStagingReservedBytes(layerLayouts: layouts, stagingSlots: 6),
            6 * 18_800_640)

        // Budget pricing with staging slots: Floor (3.41 GB) still returns nil (0 staging slots),
        // and 15 GB / 36 GB stay strictly inside declaredBudgetBytes (lowering W by 1 when
        // staging slots exceed leftover headroom).
        func slabBytesWithStaging(topK: Int) -> (Int) -> UInt64? {
            { width in
                guard let base = Self.publishedPerLayerSlabBytes(width) else { return nil }
                let slots = Budget.preAttnStagingSlotCount(
                    stageTopK: topK, slabWidth: width, maximumWidth: 384)
                let stage = Budget.perLayerStagingReservedBytes(
                    layerLayouts: layouts, stagingSlots: slots)
                return base + stage
            }
        }
        XCTAssertNil(
            try Budget.budgetPerLayerExpertSlabWidth(
                declaredBudgetBytes: mac.minimumBudgetBytes, config: config, census: credited,
                promptTokenCount: 11, maximumNewTokens: 40, mlxCacheBytes: 0,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                slabBytes: slabBytesWithStaging(topK: 2), policy: mac))

        for topK in [1, 2, 3] {
            let selected = try XCTUnwrap(
                Budget.selectPerLayerExpertSlabAndStaging(
                    declaredBudgetBytes: 15_000_000_000, config: config, census: credited,
                    layerLayouts: layouts,
                    promptTokenCount: 11, maximumNewTokens: 40, mlxCacheBytes: cache,
                    retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                    stageTopK: topK, policy: mac, residencyCeilingBytes: 48_000_000_000,
                    maximumBufferBytes: 32_000_000_000),
                "15 GB topK=\(topK)")
            if topK == 1 {
                // 15 GB has ~20.43 MB unused at W=11, so top=1 preserves W=11
                // with 1 staging slot (18.80 MB) instead of dropping to W=10!
                XCTAssertEqual(selected.width, 11)
                XCTAssertEqual(selected.stagingSlots, 1)
            } else {
                // top=2/3 need >= 37.60 MB even single-buffered, so W=10 with
                // full 2*topK double-buffered staging is chosen.
                XCTAssertEqual(selected.width, 10, "15 GB topK=\(topK)")
                XCTAssertEqual(selected.stagingSlots, 2 * topK, "15 GB topK=\(topK)")
            }
            let basePool = try XCTUnwrap(Self.publishedPerLayerSlabBytes(selected.width))
            let stageBytes = Budget.perLayerStagingReservedBytes(
                layerLayouts: layouts, stagingSlots: selected.stagingSlots)
            let priced15 = try Budget.plan(
                declaredBudgetBytes: .max, config: config, promptTokenCount: 11,
                maximumNewTokens: 40, expertPoolBytes: basePool + stageBytes, mlxCacheBytes: cache,
                retainedHostBytes: scaleScratch, policy: mac, gatherStacksOperands: false)
            let floor15 = try XCTUnwrap(DeepSeekV41MemoryDialInputs.floor(pricing: priced15, policy: mac))
            let pin15 = try DeepSeekV4MemoryDial.plan(
                budgetBytes: 15_000_000_000, census: credited, floor: floor15, maximumNewTokens: 40)
            XCTAssertEqual(pin15.pinnedLayers.count, 40)
            XCTAssertEqual(pin15.pinnedGlobals?.unit, .outputHead)
            XCTAssertLessThanOrEqual(pin15.projectedPeakBytes, 15_000_000_000)
        }
        // Floor (3.41 GB) still returns nil (0 staging slots).
        XCTAssertNil(
            try Budget.selectPerLayerExpertSlabAndStaging(
                declaredBudgetBytes: mac.minimumBudgetBytes, config: config, census: credited,
                layerLayouts: layouts,
                promptTokenCount: 11, maximumNewTokens: 40, mlxCacheBytes: 0,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                stageTopK: 1, policy: mac))

        // Physical NAND telemetry via proc_pid_rusage(RUSAGE_INFO_V4)->ri_diskio_bytesread.
        let before = ProcessDiskIO.bytesRead()
        #if os(macOS)
            XCTAssertNotNil(before)
        #endif
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("diskio-test-\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tmp) }
        try Data(repeating: 0xAB, count: 65_536).write(to: tmp)
        let fd = open(tmp.path, O_RDONLY)
        XCTAssertGreaterThanOrEqual(fd, 0)
        if fd >= 0 {
            _ = fcntl(fd, F_NOCACHE, 1)
            var buf = [UInt8](repeating: 0, count: 65_536)
            _ = pread(fd, &buf, buf.count, 0)
            close(fd)
        }
        let after = ProcessDiskIO.bytesRead()
        #if os(macOS)
            let delta = try XCTUnwrap(ProcessDiskIO.delta(from: before, to: after))
            XCTAssertGreaterThanOrEqual(delta, 0)
        #endif
        XCTAssertEqual(ProcessDiskIO.delta(from: 500, to: 400), 0)
        XCTAssertEqual(ProcessDiskIO.delta(from: 400, to: 550), 150)
        XCTAssertNil(ProcessDiskIO.delta(from: nil, to: 100))
    }

    /// Stepped KV initial sizing & on-demand per-layer SLRU slab shedding on
    /// published V4.1 geometry:
    /// - 15 GB Balanced with a 1M limit (`prompt <= 1K`) retains `W = 11` at
    ///   the `8K` initial tier (vs `W = 8` upfront on `main`), keeps all 40
    ///   dense blocks + output head pinned coherently, keeps `lendNativePass`
    ///   enabled, and monotonically sheds `11 -> 10` at `32K`, `10 -> 9` at
    ///   `512K`, `9 -> 8` at `1M` with `projectedPeakBytes <= 15 GB` at every
    ///   tier (0 overshoot).
    /// - Short runs (`<= 8K`, e.g. `prompt=11, maxNew=40`) remain byte-identical
    ///   (`W = 11, stagingSlots = 1`).
    /// - Tight budgets where even `minimumWidth` cannot fit a higher tier
    ///   return `nil` cleanly before allocation.
    func testSteppedKVLongLimitRetainsW11At15GBAndShedsMonotonicallyWithZeroOvershoot() throws {
        let config = try Self.publishedConfig()
        let credited = try Self.published1017Census(cleanMappable: true)
        let mac = Budget.macOSProductPolicy
        let cache = DeepSeekV41EffectiveKnobs.maximumDefaultMLXCacheBytes
        let scaleScratch: UInt64 = 4_915_200
        let gateGeo = TileGeometry(
            rows: 2304, cols: 5120, groupSize: 32, bits: 4,
            quantMode: .mxfp4, scaleDType: .uint8E8M0, scaleBlockRows: 1)
        let downGeo = TileGeometry(
            rows: 5120, cols: 2304, groupSize: 32, bits: 4,
            quantMode: .mxfp4, scaleDType: .uint8E8M0, scaleBlockRows: 1)
        let specs: [ExpertProjectionRole: ExpertProjectionSpec] = [
            .gate: ExpertProjectionSpec(role: .gate, geometry: gateGeo),
            .up: ExpertProjectionSpec(role: .up, geometry: gateGeo),
            .down: ExpertProjectionSpec(role: .down, geometry: downGeo),
        ]
        let layouts = (0..<40).map {
            ExpertLayerLayout(
                layer: $0, unitID: "layers\($0)", expertCount: 384, projections: specs,
                source: .custom)
        }

        let promptTokens = 11
        let longLimit = 1_048_576
        let initialTier = DeepSeekV41NativeChain.steppedCapacity(
            forNeededPositions: promptTokens + 1, positionLimit: longLimit)
        XCTAssertEqual(initialTier, 8_192)

        // Baseline upfront 1M pricing on 15 GB prematurely cut W from 11 -> 8
        // and exceeded lendNativePass's 400 MB pinning budget.
        let upfront1M = try XCTUnwrap(
            Budget.selectPerLayerExpertSlabAndStaging(
                declaredBudgetBytes: 15_000_000_000, config: config, census: credited,
                layerLayouts: layouts, promptTokenCount: promptTokens,
                maximumNewTokens: longLimit - promptTokens + 1, mlxCacheBytes: cache,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                stageTopK: 1, policy: mac, residencyCeilingBytes: 48_000_000_000,
                maximumBufferBytes: 32_000_000_000))
        XCTAssertEqual(upfront1M.width, 8)
        XCTAssertFalse(
            Budget.lendsNativePass(
                heldBytes: DeepSeekV41NativeChain.heldBytes(config: config, positions: longLimit)
                    + Budget.nativePassHeldBytes(config: config),
                denseReadAheadBytes: 0, policy: mac, pinning: true))

        // Stepped 8K initial tier keeps nativeChain ON and retains full W = 11!
        XCTAssertTrue(
            Budget.lendsNativePass(
                heldBytes: DeepSeekV41NativeChain.heldBytes(config: config, positions: initialTier)
                    + Budget.nativePassHeldBytes(config: config),
                denseReadAheadBytes: 0, policy: mac, pinning: true))

        let initial15Default = try XCTUnwrap(
            Budget.selectPerLayerExpertSlabAndStaging(
                declaredBudgetBytes: 15_000_000_000, config: config, census: credited,
                layerLayouts: layouts, promptTokenCount: promptTokens,
                maximumNewTokens: initialTier - promptTokens + 1, mlxCacheBytes: cache,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                stageTopK: 1, policy: mac, residencyCeilingBytes: 48_000_000_000,
                maximumBufferBytes: 32_000_000_000))
        // With pre-attn staging enabled (stageTopK=1), 15.00 GB at 8K keeps
        // W = 10 + 2 staging slots (vs W = 8 + 1 staging slot upfront at 1M),
        // then sheds 10 -> 9 at 512K and (9, 2) -> (8, 1) at 1M.
        XCTAssertEqual(initial15Default.width, 10)
        XCTAssertEqual(initial15Default.stagingSlots, 2)

        // Without staging (stageTopK=0), 15.00 GB at 8K retains full W = 11
        // and sheds 11 -> 10 at 32K, 10 -> 9 at 512K, 9 -> 8 at 1M.
        let initial15NoStage = try XCTUnwrap(
            Budget.selectPerLayerExpertSlabAndStaging(
                declaredBudgetBytes: 15_000_000_000, config: config, census: credited,
                layerLayouts: layouts, promptTokenCount: promptTokens,
                maximumNewTokens: initialTier - promptTokens + 1, mlxCacheBytes: cache,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                stageTopK: 0, policy: mac, residencyCeilingBytes: 48_000_000_000,
                maximumBufferBytes: 32_000_000_000))
        XCTAssertEqual(initial15NoStage.width, 11)
        XCTAssertEqual(initial15NoStage.stagingSlots, 0)

        // Short runs (<= 8K, e.g. prompt=11, maxNew=40) stay 100% invariant
        // at W = 11, stagingSlots = 1.
        let shortLimit = 50
        let shortTier = DeepSeekV41NativeChain.steppedCapacity(
            forNeededPositions: promptTokens + 1, positionLimit: shortLimit)
        XCTAssertEqual(shortTier, shortLimit)
        let short15 = try XCTUnwrap(
            Budget.selectPerLayerExpertSlabAndStaging(
                declaredBudgetBytes: 15_000_000_000, config: config, census: credited,
                layerLayouts: layouts, promptTokenCount: promptTokens,
                maximumNewTokens: shortTier - promptTokens + 1, mlxCacheBytes: cache,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                stageTopK: 1, policy: mac, residencyCeilingBytes: 48_000_000_000,
                maximumBufferBytes: 32_000_000_000))
        XCTAssertEqual(short15.width, 11)
        XCTAssertEqual(short15.stagingSlots, 1)

        // Walk every stepped tier boundary (8K -> 32K -> 128K -> 256K -> 512K -> 1M)
        // for BOTH stageTopK=1 (default) and stageTopK=0 (W=11 retention at 15.00 GB),
        // verifying monotone shedding, all 40 dense blocks + head pinned, and
        // zero budget overshoot at every tier.
        let trajectories: [(label: String, stageTopK: Int, start: (Int, Int), rows: [(tier: Int, width: Int, staging: Int)])] = [
            (
                "15GB stageTopK=1", 1, (initial15Default.width, initial15Default.stagingSlots),
                [
                    (8_192, 10, 2),
                    (32_768, 10, 2),
                    (131_072, 10, 2),
                    (262_144, 10, 2),
                    (524_288, 9, 2),
                    (1_048_576, 8, 1),
                ]
            ),
            (
                "15GB stageTopK=0", 0, (initial15NoStage.width, initial15NoStage.stagingSlots),
                [
                    (8_192, 11, 0),
                    (32_768, 10, 0),
                    (131_072, 10, 0),
                    (262_144, 10, 0),
                    (524_288, 9, 0),
                    (1_048_576, 8, 0),
                ]
            ),
        ]
        for trajectory in trajectories {
            var curW = trajectory.start.0
            var curStage = trajectory.start.1
            for row in trajectory.rows {
                let next = try XCTUnwrap(
                    Budget.perLayerSlabTargetForKVCapacity(
                        targetPositions: row.tier, currentWidth: curW, currentStagingSlots: curStage,
                        declaredBudgetBytes: 15_000_000_000, config: config, census: credited,
                        layerLayouts: layouts, promptTokenCount: promptTokens, mlxCacheBytes: cache,
                        retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                        stageTopK: trajectory.stageTopK, policy: mac,
                        residencyCeilingBytes: 48_000_000_000,
                        maximumBufferBytes: 32_000_000_000),
                    "\(trajectory.label) tier \(row.tier)")
                XCTAssertLessThanOrEqual(
                    next.width, curW, "\(trajectory.label) non-increasing W at \(row.tier)")
                XCTAssertLessThanOrEqual(
                    next.stagingSlots, curStage,
                    "\(trajectory.label) non-increasing stage at \(row.tier)")
                XCTAssertEqual(next.width, row.width, "\(trajectory.label) W at \(row.tier)")
                XCTAssertEqual(
                    next.stagingSlots, row.staging, "\(trajectory.label) staging at \(row.tier)")
                curW = next.width
                curStage = next.stagingSlots

                let poolBytes =
                    try XCTUnwrap(Self.publishedPerLayerSlabBytes(curW))
                    + Budget.perLayerStagingReservedBytes(
                        layerLayouts: layouts, stagingSlots: curStage)
                let tierNewTokens = row.tier - promptTokens + 1
                let priced = try Budget.plan(
                    declaredBudgetBytes: .max, config: config, promptTokenCount: promptTokens,
                    maximumNewTokens: tierNewTokens, expertPoolBytes: poolBytes, mlxCacheBytes: cache,
                    retainedHostBytes: scaleScratch, policy: mac, gatherStacksOperands: false)
                let floor = try XCTUnwrap(
                    DeepSeekV41MemoryDialInputs.floor(pricing: priced, policy: mac))
                let pinPlan = try DeepSeekV4MemoryDial.plan(
                    budgetBytes: 15_000_000_000, census: credited, floor: floor,
                    maximumNewTokens: longLimit - promptTokens + 1,
                    residencyCeilingBytes: 48_000_000_000)
                XCTAssertEqual(
                    pinPlan.pinnedLayers.count, 40,
                    "\(trajectory.label) all 40 dense pinned at \(row.tier)")
                XCTAssertEqual(
                    pinPlan.pinnedGlobals?.unit, .outputHead,
                    "\(trajectory.label) head pinned at \(row.tier)")
                XCTAssertLessThanOrEqual(
                    pinPlan.projectedPeakBytes, 15_000_000_000,
                    "\(trajectory.label) zero overshoot at tier \(row.tier)")
                XCTAssertNil(
                    pinPlan.runtimeValidationError,
                    "\(trajectory.label) valid pinPlan at \(row.tier)")
            }
        }

        // 15.10 GB with stageTopK=1 retains W = 11 + 2 staging slots at 8K..32K
        // and sheds 11 -> 10 at 128K, 10 -> 9 at 512K, 9 -> 8 at 1M.
        let initial151 = try XCTUnwrap(
            Budget.selectPerLayerExpertSlabAndStaging(
                declaredBudgetBytes: 15_100_000_000, config: config, census: credited,
                layerLayouts: layouts, promptTokenCount: promptTokens,
                maximumNewTokens: initialTier - promptTokens + 1, mlxCacheBytes: cache,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                stageTopK: 1, policy: mac, residencyCeilingBytes: 48_000_000_000,
                maximumBufferBytes: 32_000_000_000))
        XCTAssertEqual(initial151.width, 11)
        XCTAssertEqual(initial151.stagingSlots, 2)
        let tier128K151 = try XCTUnwrap(
            Budget.perLayerSlabTargetForKVCapacity(
                targetPositions: 131_072, currentWidth: 11, currentStagingSlots: 2,
                declaredBudgetBytes: 15_100_000_000, config: config, census: credited,
                layerLayouts: layouts, promptTokenCount: promptTokens, mlxCacheBytes: cache,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                stageTopK: 1, policy: mac, residencyCeilingBytes: 48_000_000_000,
                maximumBufferBytes: 32_000_000_000))
        XCTAssertEqual(tier128K151.width, 10)
        XCTAssertEqual(tier128K151.stagingSlots, 2)

        // 24 GB Balanced retains W = 22 + 2 staging slots across 8K..256K (vs
        // W = 19, stage = 2 upfront on main) and sheds cleanly at 512K and 1M.
        let initial24 = try XCTUnwrap(
            Budget.selectPerLayerExpertSlabAndStaging(
                declaredBudgetBytes: 24_000_000_000, config: config, census: credited,
                layerLayouts: layouts, promptTokenCount: promptTokens,
                maximumNewTokens: initialTier - promptTokens + 1, mlxCacheBytes: cache,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                stageTopK: 1, policy: mac, residencyCeilingBytes: 48_000_000_000,
                maximumBufferBytes: 32_000_000_000))
        XCTAssertEqual(initial24.width, 22)
        XCTAssertEqual(initial24.stagingSlots, 2)
        let tier512K24 = try XCTUnwrap(
            Budget.perLayerSlabTargetForKVCapacity(
                targetPositions: 524_288, currentWidth: 22, currentStagingSlots: 2,
                declaredBudgetBytes: 24_000_000_000, config: config, census: credited,
                layerLayouts: layouts, promptTokenCount: promptTokens, mlxCacheBytes: cache,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                stageTopK: 1, policy: mac, residencyCeilingBytes: 48_000_000_000,
                maximumBufferBytes: 32_000_000_000))
        XCTAssertEqual(tier512K24.width, 21)
        XCTAssertEqual(tier512K24.stagingSlots, 2)
        let tier1M24 = try XCTUnwrap(
            Budget.perLayerSlabTargetForKVCapacity(
                targetPositions: 1_048_576, currentWidth: tier512K24.width,
                currentStagingSlots: tier512K24.stagingSlots,
                declaredBudgetBytes: 24_000_000_000, config: config, census: credited,
                layerLayouts: layouts, promptTokenCount: promptTokens, mlxCacheBytes: cache,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                stageTopK: 1, policy: mac, residencyCeilingBytes: 48_000_000_000,
                maximumBufferBytes: 32_000_000_000))
        XCTAssertEqual(tier1M24.width, 19)
        XCTAssertEqual(tier1M24.stagingSlots, 2)

        // Tight budget (12 GB): starts at W = 6, stage = 2 at 8K..256K (or
        // W = 7 -> 6 with stageTopK=0), then returns nil (clean budget refusal)
        // at 512K because even minimumWidth = 6 with 0 staging slots cannot fit
        // alongside all 40 dense blocks + head.
        let initial12 = try XCTUnwrap(
            Budget.selectPerLayerExpertSlabAndStaging(
                declaredBudgetBytes: 12_000_000_000, config: config, census: credited,
                layerLayouts: layouts, promptTokenCount: promptTokens,
                maximumNewTokens: initialTier - promptTokens + 1, mlxCacheBytes: cache,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                stageTopK: 1, policy: mac, residencyCeilingBytes: 48_000_000_000,
                maximumBufferBytes: 32_000_000_000))
        XCTAssertEqual(initial12.width, 6)
        XCTAssertEqual(initial12.stagingSlots, 2)
        let tier256K12 = try XCTUnwrap(
            Budget.perLayerSlabTargetForKVCapacity(
                targetPositions: 262_144, currentWidth: initial12.width,
                currentStagingSlots: initial12.stagingSlots,
                declaredBudgetBytes: 12_000_000_000, config: config, census: credited,
                layerLayouts: layouts, promptTokenCount: promptTokens, mlxCacheBytes: cache,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                stageTopK: 1, policy: mac, residencyCeilingBytes: 48_000_000_000,
                maximumBufferBytes: 32_000_000_000))
        XCTAssertEqual(tier256K12.width, 6)
        XCTAssertEqual(tier256K12.stagingSlots, 2)
        XCTAssertNil(
            try Budget.perLayerSlabTargetForKVCapacity(
                targetPositions: 524_288, currentWidth: 6, currentStagingSlots: 2,
                declaredBudgetBytes: 12_000_000_000, config: config, census: credited,
                layerLayouts: layouts, promptTokenCount: promptTokens, mlxCacheBytes: cache,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                stageTopK: 1, policy: mac, residencyCeilingBytes: 48_000_000_000,
                maximumBufferBytes: 32_000_000_000),
            "must refuse cleanly before KV growth when even minimumWidth cannot fit")
    }

    /// Drives `DeepSeekV41RunEngine` on a `.stated` 15 GB long-limit (`1M`)
    /// request with a census-bearing workload whose `initialPlanningMaximumNewTokens`
    /// reports the stepped `8K` initial tier, verifying `planPinnedTier` keeps
    /// all 40 dense blocks + output head pinned coherently with zero overshoot
    /// (whereas pricing `1M` against `8K`'s slab width would unpin dense blocks).
    func testRunEnginePlanPinnedTierStaysCoherentWithSteppedInitialKVTier() async throws {
        let config = try Self.publishedConfig()
        let credited = try Self.published1017Census(cleanMappable: true)
        let mac = Budget.macOSProductPolicy
        let cache = DeepSeekV41EffectiveKnobs.maximumDefaultMLXCacheBytes
        let scaleScratch: UInt64 = 4_915_200
        let prompt = Array(1...11)
        let longNewTokens = 1_048_566  // positionLimit = 1,048,576
        let initialTier = DeepSeekV41NativeChain.steppedCapacity(
            forNeededPositions: prompt.count + 1, positionLimit: 1_048_576)
        XCTAssertEqual(initialTier, 8_192)
        let initialNewTokens = initialTier - prompt.count + 1

        // Pick W = 11 (stageTopK = 0) at 8K on 15 GB.
        let poolBytes11 = try XCTUnwrap(Self.publishedPerLayerSlabBytes(11))

        let root = FileManager.default.temporaryDirectory.appendingPathComponent(
            "v41-stepped-pin-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let factory = SteppedPinFakeFactory(
            config: config, census: credited, expertPoolBytes: poolBytes11,
            retainedHostBytes: scaleScratch, initialPlanningNewTokens: initialNewTokens,
            policy: mac)
        let runner = DeepSeekV41DecodeRunner(
            scale: .stated(minimumBudgetBytes: 3_410_000_000, maximumNewTokens: longNewTokens),
            factory: factory, logitsDump: nil)
        var knobs = RunKnobs()
        knobs.mlxCacheLimitBytes = Int(cache)
        let session = try runner.start(
            RunRequest(
                model: .deepseekV41Flash,
                artifact: ArtifactReference(root: root),
                prompt: .tokenIDs(prompt),
                memoryBudgetBytes: 15_000_000_000,
                maximumNewTokens: longNewTokens,
                knobs: knobs,
                workingDirectory: root))
        var acceptance: RunAcceptance?
        for try await event in session.events {
            if case .accepted(let accepted) = event { acceptance = accepted }
        }
        let pinPlan = try XCTUnwrap(acceptance?.pinPlan)
        XCTAssertEqual(pinPlan.pinnedLayers.count, 40)
        XCTAssertEqual(pinPlan.pinnedGlobals?.unit, .outputHead)
        XCTAssertEqual(pinPlan.requestedMaximumNewTokens, longNewTokens)
        XCTAssertLessThanOrEqual(pinPlan.projectedPeakBytes, 15_000_000_000)
        XCTAssertNil(pinPlan.runtimeValidationError)
    }

    /// Accounts for permanently pinned whole-projection `residentExpertBytes`
    /// (`additionalResidentBytes`) during pre-growth slab shedding and refusal:
    /// - At 298.00 GB on published V4.1 geometry, `8K` hits `W = 384` with
    ///   `2.498 GB` spare so `planPinnedTier` can pin 1 whole-projection expert
    ///   part (`2,406,481,920 B`). Growing to `1M` must shed `384 -> 381` so
    ///   total footprint including `residentExpertBytes` stays `<= 298.00 GB`
    ///   (zero overshoot).
    /// - Also enforced against `residencyCeilingBytes` and refused cleanly
    ///   (`nil` + `.budgetBelowMinimum` including `additionalResidentBytes`)
    ///   when `minimumWidth` + `additionalResidentBytes` cannot fit.
    func testSteppedKVSlabSheddingAccountsForPinnedResidentExpertBytes() throws {
        let config = try Self.publishedConfig()
        let credited = try Self.published1017Census(cleanMappable: true)
        let mac = Budget.macOSProductPolicy
        let cache = DeepSeekV41EffectiveKnobs.maximumDefaultMLXCacheBytes
        let scaleScratch: UInt64 = 4_915_200
        let gateGeo = TileGeometry(
            rows: 2304, cols: 5120, groupSize: 32, bits: 4,
            quantMode: .mxfp4, scaleDType: .uint8E8M0, scaleBlockRows: 1)
        let downGeo = TileGeometry(
            rows: 5120, cols: 2304, groupSize: 32, bits: 4,
            quantMode: .mxfp4, scaleDType: .uint8E8M0, scaleBlockRows: 1)
        let specs: [ExpertProjectionRole: ExpertProjectionSpec] = [
            .gate: ExpertProjectionSpec(role: .gate, geometry: gateGeo),
            .up: ExpertProjectionSpec(role: .up, geometry: gateGeo),
            .down: ExpertProjectionSpec(role: .down, geometry: downGeo),
        ]
        let layouts = (0..<40).map {
            ExpertLayerLayout(
                layer: $0, unitID: "layers\($0)", expertCount: 384, projections: specs,
                source: .custom)
        }
        let budget298: UInt64 = 298_000_000_000
        let oneResidentPart: UInt64 = 2_406_481_920

        // 1. 298.00 GB @ 8K reaches W = 384 (staging = 0), leaving room for 1
        // pinned whole-projection expert part (2.406 GB). Growing to 1M with
        // `additionalResidentBytes = 2.406 GB` must shed W = 384 -> 381 so
        // total footprint stays strictly inside 298.00 GB.
        let initial298 = try XCTUnwrap(
            Budget.selectPerLayerExpertSlabAndStaging(
                declaredBudgetBytes: budget298, config: config, census: credited,
                layerLayouts: layouts, promptTokenCount: 11, maximumNewTokens: 8_182,
                mlxCacheBytes: cache, retainedHostBytes: scaleScratch,
                minimumWidth: 6, maximumWidth: 384, stageTopK: 1, policy: mac,
                residencyCeilingBytes: 400_000_000_000, maximumBufferBytes: 32_000_000_000))
        XCTAssertEqual(initial298.width, 384)
        XCTAssertEqual(initial298.stagingSlots, 0)

        let target = try XCTUnwrap(
            Budget.perLayerSlabTargetForKVCapacity(
                targetPositions: 1_048_576, currentWidth: 384, currentStagingSlots: 0,
                declaredBudgetBytes: budget298, config: config, census: credited,
                layerLayouts: layouts, promptTokenCount: 11, mlxCacheBytes: cache,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                stageTopK: 1, policy: mac, residencyCeilingBytes: 400_000_000_000,
                maximumBufferBytes: 32_000_000_000,
                additionalResidentBytes: oneResidentPart))
        XCTAssertEqual(target.width, 381)
        XCTAssertEqual(target.stagingSlots, 0)

        let poolBytes = try XCTUnwrap(Self.publishedPerLayerSlabBytes(target.width))
        let priced = try Budget.plan(
            declaredBudgetBytes: .max, config: config, promptTokenCount: 11,
            maximumNewTokens: 1_048_566, expertPoolBytes: poolBytes, mlxCacheBytes: cache,
            retainedHostBytes: scaleScratch, policy: mac, gatherStacksOperands: false)
        let floor = try XCTUnwrap(DeepSeekV41MemoryDialInputs.floor(pricing: priced, policy: mac))
        let total =
            floor.totalBytes + credited.chargedDeterministicLayerResidentBytes
            + credited.globals.headResidentBytes + oneResidentPart
        XCTAssertLessThanOrEqual(
            total, budget298,
            "growing to 1M with W=\(target.width) + 2.406 GB residentExpertBytes overshoots 298 GB")

        // 2. GPU residencyCeilingBytes also charges additionalResidentBytes.
        let grossDenseBytes = credited.layerResidentBytes.reduce(0, +)
        let tightGPUCeiling =
            floor.totalBytes + grossDenseBytes
            + credited.globals.headResidentBytes + oneResidentPart - 1
        let gpuShed = try XCTUnwrap(
            Budget.perLayerSlabTargetForKVCapacity(
                targetPositions: 1_048_576, currentWidth: 384, currentStagingSlots: 0,
                declaredBudgetBytes: budget298, config: config, census: credited,
                layerLayouts: layouts, promptTokenCount: 11, mlxCacheBytes: cache,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                stageTopK: 1, policy: mac, residencyCeilingBytes: tightGPUCeiling,
                maximumBufferBytes: 32_000_000_000,
                additionalResidentBytes: oneResidentPart))
        XCTAssertEqual(gpuShed.width, 380)

        // 3. Refusal when even minimumWidth + additionalResidentBytes cannot fit
        // declaredBudgetBytes, and budgetRefusalError reports the true minimum
        // including additionalResidentBytes.
        let tightBudget: UInt64 = 16_000_000_000
        let hugePinnedExperts: UInt64 = 3 * oneResidentPart  // 7.219 GB
        XCTAssertNil(
            try Budget.perLayerSlabTargetForKVCapacity(
                targetPositions: 1_048_576, currentWidth: 6, currentStagingSlots: 0,
                declaredBudgetBytes: tightBudget, config: config, census: credited,
                layerLayouts: layouts, promptTokenCount: 11, mlxCacheBytes: cache,
                retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
                stageTopK: 1, policy: mac, residencyCeilingBytes: 400_000_000_000,
                maximumBufferBytes: 32_000_000_000,
                additionalResidentBytes: hugePinnedExperts))
        let refusalCtx = DeepSeekV41PerLayerSlabSheddingContext(
            declaredBudgetBytes: tightBudget, config: config, census: credited,
            layerLayouts: layouts, promptTokenCount: 11, mlxCacheBytes: cache,
            retainedHostBytes: scaleScratch, minimumWidth: 6, maximumWidth: 384,
            stageTopK: 1, policy: mac, residencyCeilingBytes: 400_000_000_000,
            maximumBufferBytes: 32_000_000_000, firstBlockTokenCount: 11,
            prefillPassTokens: nil, laterBlockTokenCount: 0)
        let err = DeepSeekV41ArtifactWorkload.budgetRefusalError(
            forTargetPositions: 1_048_576,
            additionalResidentBytes: hugePinnedExperts,
            context: refusalCtx)
        guard case RunError.budgetBelowMinimum(let declared, let minimum, .deepseekV41Flash) = err
        else {
            XCTFail("expected RunError.budgetBelowMinimum, got \(err)")
            return
        }
        XCTAssertEqual(declared, tightBudget)
        XCTAssertGreaterThan(minimum, tightBudget)
    }

    // MARK: - Driving the engine

    private struct Record {
        let configuration: [String: String]
        let prefill: DeepSeekV41ExpertTileCounts
        let decode: DeepSeekV41ExpertTileCounts
        let totals: DeepSeekV41ExpertTileCounts
        let acceptedSlabSlots: Int?
        let expertPoolBytes: UInt64?
    }

    private func run(
        knobs: RunKnobs, prompt: [Int], budget: UInt64,
        firstBlockTokens: Int? = nil, newTokens: Int = 2
    ) async throws -> Record {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(
            "v41-slab-width-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let runner = DeepSeekV41DecodeRunner(
            scale: .product,
            factory: SlabWidthFakeFactory(
                config: try Self.publishedConfig(), firstBlockTokens: firstBlockTokens),
            logitsDump: nil)
        let session = try runner.start(
            RunRequest(
                model: .deepseekV41Flash,
                artifact: ArtifactReference(root: root),
                prompt: .tokenIDs(prompt),
                memoryBudgetBytes: budget,
                maximumNewTokens: newTokens,
                knobs: knobs,
                workingDirectory: root))
        var accepted: RunAcceptance?
        var summary: RunSummary?
        for try await event in session.events {
            switch event {
            case .accepted(let acceptance): accepted = acceptance
            case .finished(let finished): summary = finished
            default: break
            }
        }
        let json = try XCTUnwrap(summary?.resultJSON)
        let document = try XCTUnwrap(
            JSONSerialization.jsonObject(with: json) as? [String: Any])
        func int(_ key: String) throws -> Int { try XCTUnwrap(document[key] as? Int, key) }
        let plan = document["productMemoryPlan"] as? [String: Any]
        return Record(
            configuration: try XCTUnwrap(document["configuration"] as? [String: String]),
            prefill: DeepSeekV41ExpertTileCounts(
                reads: try int("prefillExpertTileReads"), hits: try int("prefillExpertTileHits")),
            decode: DeepSeekV41ExpertTileCounts(
                reads: try int("decodeExpertTileReads"), hits: try int("decodeExpertTileHits")),
            totals: DeepSeekV41ExpertTileCounts(
                reads: try int("expertTileReads"), hits: try int("expertTileHits")),
            acceptedSlabSlots: accepted?.effectiveKnobs.expertSlabSlots,
            expertPoolBytes: (plan?["expertPoolBytes"] as? NSNumber)?.uint64Value)
    }
}

// MARK: - A workload priced like the product and counted like a pool

/// Opens no artifact. It chooses its slab width the way the artifact factory
/// does, prices its plan with the product plan over the published
/// configuration, and counts three reads and two hits a pass against the phase
/// the engine last set.
private struct SlabWidthFakeFactory: DeepSeekV41RunWorkloadFactory {
    let config: DeepSeekV41Config
    let firstBlockTokens: Int?
    let requiresRuntimeAuthority = false

    func prepare(
        request: RunRequest, knobs: DeepSeekV41EffectiveKnobs,
        cancellation: DeepSeekV4RunCancellation,
        sentry: DeepSeekV41BudgetSentry,
        preparation: @escaping DeepSeekV41PreparationReporter
    ) throws -> any DeepSeekV41RunWorkload {
        try cancellation.check()
        var slots: Int?
        if knobs.expertSlabPool, knobs.expertSlabSlotsSource == .explicit {
            slots = knobs.expertSlabSlotsPerProjection
        } else if knobs.expertSlabPool {
            slots = try DeepSeekV41ProductMemoryBudget.budgetExpertSlabSlotsPerProjection(
                declaredBudgetBytes: request.memoryBudgetBytes, config: config,
                mlxCacheBytes: 0,
                slabBytes: { DeepSeekV41ProductMemoryBudget.slabExpertPoolBytes(slotsPerProjection: $0) })
        }
        return SlabWidthFakeWorkload(
            config: config, slabSlots: slots, firstBlockTokens: firstBlockTokens)
    }
}

private final class SlabWidthFakeWorkload: DeepSeekV41RunWorkload {
    private let config: DeepSeekV41Config
    private let firstBlockTokens: Int?
    private var phase = DeepSeekV41ExpertCountingPhase.prefill
    private var counts = [DeepSeekV41ExpertTileCounts](
        repeating: DeepSeekV41ExpertTileCounts(),
        count: DeepSeekV41ExpertCountingPhase.allCases.count)
    let expertSlabSlotsPerProjection: Int?
    let expertPoolBudgetBytes: UInt64

    init(config: DeepSeekV41Config, slabSlots: Int?, firstBlockTokens: Int?) {
        self.config = config
        self.firstBlockTokens = firstBlockTokens
        self.expertSlabSlotsPerProjection = slabSlots
        self.expertPoolBudgetBytes =
            slabSlots.flatMap {
                DeepSeekV41ProductMemoryBudget.slabExpertPoolBytes(slotsPerProjection: $0)
            } ?? 125_337_600
    }

    let blockCount = 1
    let vocabularySize = 32
    let eosTokenIDs: Set<Int> = [31]
    let maximumPositionCount = 64
    let sourceRepository = "deepseek-ai/DeepSeek-V4.1-Flash"
    let sourceRevision = "df42c109f1defefcbfcedbe7d905718a12266e40"
    var readAccountingSnapshot: DeepSeekV4ReadAccountingSnapshot? { nil }

    var expertTileReads: Int { counts.reduce(0) { $0 + $1.reads } }
    var expertTileHits: Int { counts.reduce(0) { $0 + $1.hits } }
    func countExpertTiles(as phase: DeepSeekV41ExpertCountingPhase) { self.phase = phase }
    func expertTileCounts(
        _ phase: DeepSeekV41ExpertCountingPhase
    ) -> DeepSeekV41ExpertTileCounts { counts[phase.rawValue] }

    func productMemoryPlan(
        declaredBudgetBytes: UInt64,
        promptTokenCount: Int,
        maximumNewTokens: Int,
        mlxCacheBytes: UInt64,
        pinnedDeterministicBytes: UInt64,
        firstBlockTokenCount: Int,
        prefillPassTokens: Int?,
        laterBlockTokenCount: Int
    ) throws -> DeepSeekV41ProductMemoryPlan {
        try DeepSeekV41ProductMemoryBudget.plan(
            declaredBudgetBytes: declaredBudgetBytes, config: config,
            promptTokenCount: promptTokenCount, maximumNewTokens: maximumNewTokens,
            expertPoolBytes: expertPoolBudgetBytes, mlxCacheBytes: mlxCacheBytes,
            pinnedDeterministicBytes: pinnedDeterministicBytes,
            gatherStacksOperands: expertSlabSlotsPerProjection == nil,
            firstBlockTokenCount: firstBlockTokenCount,
            prefillPassTokens: prefillPassTokens,
            laterBlockTokenCount: laterBlockTokenCount)
    }

    func schedulePrompt(
        tokenIDs: [Int], decodePositionLimit: Int, passTokens: Int
    ) throws -> DeepSeekV41PromptSchedule {
        try DeepSeekV41PromptSchedule.make(
            prompt: tokenIDs, firstBlockTokens: firstBlockTokens ?? tokenIDs.count,
            restored: nil,
            unusableReason: firstBlockTokens == nil ? nil : "no session state was found")
    }

    func prefill(
        tokenIDs: [Int], decodePositionLimit: Int, passTokens: Int,
        cancellationCheck: () throws -> Void,
        onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        try pass(cancellationCheck: cancellationCheck, onBlockCompleted: onBlockCompleted)
    }

    func decode(
        tokenID: Int, cancellationCheck: () throws -> Void,
        onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        try pass(cancellationCheck: cancellationCheck, onBlockCompleted: onBlockCompleted)
    }

    private func pass(
        cancellationCheck: () throws -> Void, onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        try cancellationCheck()
        counts[phase.rawValue].reads += 3
        counts[phase.rawValue].hits += 2
        onBlockCompleted(1, 1)
        var logits = [Float](repeating: 0, count: vocabularySize)
        logits[9] = 1
        return DeepSeekV41WorkloadStep(tokenID: 9, logits: logits, completedBlocks: 1)
    }

    func validateTerminalBinding() throws {}
    func shutdown() {}
}

private struct SteppedPinFakeFactory: DeepSeekV41RunWorkloadFactory {
    let config: DeepSeekV41Config
    let census: DeepSeekV4MemoryDial.Census
    let expertPoolBytes: UInt64
    let retainedHostBytes: UInt64
    let initialPlanningNewTokens: Int
    let policy: DeepSeekV41ProductMemoryBudget.Policy
    let requiresRuntimeAuthority = false

    func prepare(
        request: RunRequest, knobs: DeepSeekV41EffectiveKnobs,
        cancellation: DeepSeekV4RunCancellation,
        sentry: DeepSeekV41BudgetSentry,
        preparation: @escaping DeepSeekV41PreparationReporter
    ) throws -> any DeepSeekV41RunWorkload {
        try cancellation.check()
        return SteppedPinFakeWorkload(
            config: config, census: census, expertPoolBytes: expertPoolBytes,
            retainedHostBytes: retainedHostBytes,
            initialPlanningNewTokens: initialPlanningNewTokens, policy: policy)
    }
}

private final class SteppedPinFakeWorkload: DeepSeekV41RunWorkload {
    let config: DeepSeekV41Config
    let deterministicCensus: DeepSeekV4MemoryDial.Census?
    let expertPoolBudgetBytes: UInt64
    let retainedHostBytes: UInt64
    let initialPlanningNewTokens: Int
    let policy: DeepSeekV41ProductMemoryBudget.Policy
    let blockCount = 40
    let vocabularySize = 32
    let eosTokenIDs: Set<Int> = [9]
    let maximumPositionCount = 1_048_576
    let sourceRepository = "deepseek-ai/DeepSeek-V4.1-Flash"
    let sourceRevision = "df42c109f1defefcbfcedbe7d905718a12266e40"
    var readAccountingSnapshot: DeepSeekV4ReadAccountingSnapshot? { nil }
    var effectiveResidencyCeilingBytes: UInt64? { 48_000_000_000 }

    init(
        config: DeepSeekV41Config, census: DeepSeekV4MemoryDial.Census,
        expertPoolBytes: UInt64, retainedHostBytes: UInt64,
        initialPlanningNewTokens: Int, policy: DeepSeekV41ProductMemoryBudget.Policy
    ) {
        self.config = config
        self.deterministicCensus = census
        self.expertPoolBudgetBytes = expertPoolBytes
        self.retainedHostBytes = retainedHostBytes
        self.initialPlanningNewTokens = initialPlanningNewTokens
        self.policy = policy
    }

    func initialPlanningMaximumNewTokens(
        promptTokenCount: Int, requestedMaximumNewTokens: Int
    ) -> Int {
        initialPlanningNewTokens
    }

    func productMemoryPlan(
        declaredBudgetBytes: UInt64, promptTokenCount: Int, maximumNewTokens: Int,
        mlxCacheBytes: UInt64, pinnedDeterministicBytes: UInt64, firstBlockTokenCount: Int,
        prefillPassTokens: Int?, laterBlockTokenCount: Int
    ) throws -> DeepSeekV41ProductMemoryPlan {
        try DeepSeekV41ProductMemoryBudget.plan(
            declaredBudgetBytes: declaredBudgetBytes, config: config,
            promptTokenCount: promptTokenCount, maximumNewTokens: maximumNewTokens,
            expertPoolBytes: expertPoolBudgetBytes, mlxCacheBytes: mlxCacheBytes,
            pinnedDeterministicBytes: pinnedDeterministicBytes,
            retainedHostBytes: retainedHostBytes, policy: policy,
            gatherStacksOperands: false, firstBlockTokenCount: firstBlockTokenCount,
            prefillPassTokens: prefillPassTokens, laterBlockTokenCount: laterBlockTokenCount)
    }

    func prefill(
        tokenIDs: [Int], decodePositionLimit: Int, passTokens: Int,
        cancellationCheck: () throws -> Void, onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        try cancellationCheck()
        onBlockCompleted(blockCount, blockCount)
        var logits = [Float](repeating: 0, count: vocabularySize)
        logits[9] = 1  // EOS token -> terminates cleanly after prefill
        return DeepSeekV41WorkloadStep(tokenID: 9, logits: logits, completedBlocks: blockCount)
    }

    func decode(
        tokenID: Int, cancellationCheck: () throws -> Void, onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        try cancellationCheck()
        onBlockCompleted(blockCount, blockCount)
        var logits = [Float](repeating: 0, count: vocabularySize)
        logits[9] = 1
        return DeepSeekV41WorkloadStep(tokenID: 9, logits: logits, completedBlocks: blockCount)
    }

    func validateTerminalBinding() throws {}
    func shutdown() {}
}

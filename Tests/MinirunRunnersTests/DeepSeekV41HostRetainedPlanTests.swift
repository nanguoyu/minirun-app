import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// The host buffers a V4.1 run keeps between reads, as a term of its memory
/// plan, at the published geometry.
///
/// One entry and one stack slot are one expert's half of a pair tile,
/// 5,898,240 packed and 368,640 scale bytes, 6,266,880 B; a routed set is six;
/// the widest dense scale grid is `engram.wkv`'s `[25600, 6144]` at one
/// exponent per 32 columns, 4,915,200 B. The copying pool keeps a stack scratch
/// of 6 x 6,266,880 = 37,601,280 B, the scale scratch, and up to
/// `queueDepth + 1` = 5 spare entries.
final class DeepSeekV41HostRetainedPlanTests: XCTestCase {
    private typealias Budget = DeepSeekV41ProductMemoryBudget

    private static let halfTile: UInt64 = 6_266_880
    private static let widestGrid = 4_915_200
    private static let pool: UInt64 = 20 * halfTile

    private static func retained(
        spares: Int, path: DeepSeekV41HostRetainedMemory.ExpertPath = .copiedStacks
    ) -> DeepSeekV41HostRetainedMemory {
        DeepSeekV41HostRetainedMemory.capped(
            path: path, spareEntryBuffers: spares, entryBytes: Int(halfTile),
            expertsPerStack: 6, expertBytes: Int(halfTile),
            operandBytes: 37_601_280, scaleGridBytes: widestGrid)
    }

    private static func plan(
        _ policy: Budget.Policy, declared: UInt64, spares: Int
    ) throws -> DeepSeekV41ProductMemoryPlan {
        try Budget.plan(
            declaredBudgetBytes: declared, config: DeepSeekV41SlabWidthTests.publishedConfig(),
            promptTokenCount: policy.floorPromptTokens,
            maximumNewTokens: policy.floorNewTokens,
            expertPoolBytes: pool, mlxCacheBytes: 0, expertTileStrideBytes: halfTile,
            retainedHostBytes: retained(spares: spares).totalBytes,
            policy: policy)
    }

    // MARK: - The terms

    func testTheRetainedTermsAtThePublishedGeometry() {
        let five = Self.retained(spares: 5)
        XCTAssertEqual(five.spareEntryBytes, 31_334_400)
        XCTAssertEqual(five.stackScratchBytes, 37_601_280)
        XCTAssertEqual(five.operandSpareBytes, 0)
        XCTAssertEqual(five.scaleScratchBytes, 4_915_200)
        XCTAssertEqual(five.totalBytes, 73_850_880)
        XCTAssertEqual(Self.retained(spares: 1).totalBytes, 48_783_360)

        // A run that adopts its operands keeps four spare operands of the
        // widest stack and no stack scratch; a slab run keeps the scale
        // scratch alone.
        let adopted = Self.retained(spares: 5, path: .adoptedStacks)
        XCTAssertEqual(adopted.stackScratchBytes, 0)
        XCTAssertEqual(adopted.operandSpareBytes, 150_405_120)
        XCTAssertEqual(adopted.totalBytes, 31_334_400 + 150_405_120 + 4_915_200)
        let slab = Self.retained(spares: 5, path: .slab)
        XCTAssertEqual(slab.totalBytes, 4_915_200)
        XCTAssertEqual(slab.spareEntryBuffers, 0)
    }

    /// The widest grid the ladder prices is read from the manifest's own
    /// geometry, at the width MLX's operator reads it in.
    func testTheCensusReadsTheWidestScaleGridFromTheManifest() throws {
        let manifest = """
            {"unit": "layers01", "files": [
              {"name": "layers01-engram_wkv_weight.fp8tile", "kind": "tile-container",
               "bytes": 162217984, "rows": 25600, "cols": 6144, "count": 1,
               "element_bits": 8, "group": 32, "block_rows": 32,
               "layout": "fp8-e4m3-block", "source_tensor": "layers.1.engram.wkv.weight"},
              {"name": "layers01-attn_wkv_weight.fp8tile", "kind": "tile-container",
               "bytes": 2654208, "rows": 512, "cols": 5120, "count": 1,
               "element_bits": 8, "group": 32, "block_rows": 32,
               "layout": "fp8-e4m3-block", "source_tensor": "layers.1.attn.wkv.weight"}
            ]}
            """
        let census = try DeepSeekV41MemoryDialInputs.blockCensus(
            manifestData: Data(manifest.utf8), unitReference: "layers01")
        XCTAssertEqual(census.widestExpandedScaleGridBytes, 4_915_200)
    }

    // MARK: - The floors

    /// **The Mac floor is 3.41 GB, and holds five spares.** With native packed
    /// KV caches, five spares need 3,404,203,518 B at the floor's conversation
    /// (down 5,392,228 B from 3,409,595,746 B before packed KV);
    /// 3,410,000,000 B holds them with 5,796,482 B of padding.
    func testTheMacFloorHoldsFiveSpares() throws {
        let policy = Budget.macOSProductPolicy
        XCTAssertEqual(policy.minimumBudgetBytes, 3_410_000_000)
        XCTAssertEqual(policy.expertSpareEntryBuffers, 5)
        XCTAssertEqual(
            policy.expertSpareEntryBuffers, DeepSeekV41EffectiveKnobs.defaultQueueDepth + 1,
            "one spare for each read that can be in flight")

        let plan = try Self.plan(policy, declared: policy.minimumBudgetBytes, spares: 5)
        XCTAssertEqual(plan.retainedHostBytes, 73_850_880)
        XCTAssertEqual(plan.requiredBudgetBytes, 3_410_000_000)
        XCTAssertEqual(plan.productFloorPaddingBytes, 5_726_918)
        XCTAssertTrue(plan.isAdmitted)
        XCTAssertTrue(plan.accountsForDeclaredBudget)

        // The old floor does not hold them.
        let old = try Self.plan(policy, declared: 3_400_000_000, spares: 5)
        XCTAssertEqual(old.requiredBudgetBytes, 3_410_000_000)
        XCTAssertFalse(old.isAdmitted)
        let exact = try Self.plan(policy, declared: .max, spares: 5)
        XCTAssertEqual(
            exact.requiredBudgetBytes - exact.productFloorPaddingBytes, 3_410_000_000 - 5_726_918)
        XCTAssertEqual(3_410_000_000 - 5_726_918, 3_404_273_082)
    }

    /// **The iPhone floor holds one spare, and stays 1.9 GB.** With native
    /// packed KV caches (including the 68 B/key packed-key join transient),
    /// padding rises from 4,745,758 B to 8,949,318 B; three spares would need
    /// 1,903,584,442 B and remain refused.
    func testTheIPhoneFloorHoldsOneSpare() throws {
        let policy = Budget.iOSProductPolicy
        XCTAssertEqual(policy.minimumBudgetBytes, 1_900_000_000)
        XCTAssertEqual(policy.expertSpareEntryBuffers, 1)
        let plan = try Self.plan(policy, declared: policy.minimumBudgetBytes, spares: 1)
        XCTAssertEqual(plan.retainedHostBytes, 48_783_360)
        XCTAssertEqual(plan.liveGatherOperandBytes, 112_803_840)
        XCTAssertEqual(plan.productFloorPaddingBytes, 8_949_318)
        XCTAssertTrue(plan.accountsForDeclaredBudget)

        let three = try Self.plan(policy, declared: policy.minimumBudgetBytes, spares: 3)
        XCTAssertEqual(three.requiredBudgetBytes, 1_903_584_442)
        XCTAssertFalse(three.isAdmitted)
    }

    /// The dial's floor carries the rung's retained term in its reserve, so
    /// every rung moves up by 73,850,880 B: 5,009,579,450 B at the Mac floor's
    /// conversation against 4,935,728,570 B without it (down 5,322,664 B from
    /// 5,014,902,114 B before packed KV).
    func testTheLadderFloorCarriesTheRetainedTerm() throws {
        let config = try DeepSeekV41SlabWidthTests.publishedConfig()
        let policy = Budget.macOSProductPolicy
        let retained = try DeepSeekV41MemoryDialInputs.ladderRetainedHostMemory(
            config: config, entryBytes: Self.halfTile,
            scaleGridBytes: UInt64(Self.widestGrid), policy: policy)
        XCTAssertEqual(retained.spareEntryBuffers, 5)
        XCTAssertEqual(retained.totalBytes, 73_850_880)
        let phone = try DeepSeekV41MemoryDialInputs.ladderRetainedHostMemory(
            config: config, entryBytes: Self.halfTile,
            scaleGridBytes: UInt64(Self.widestGrid), policy: Budget.iOSProductPolicy)
        XCTAssertEqual(phone.spareEntryBuffers, 1)
        XCTAssertEqual(phone.totalBytes, 48_783_360)
        let priced = try Budget.plan(
            declaredBudgetBytes: .max, config: config,
            promptTokenCount: policy.floorPromptTokens,
            maximumNewTokens: policy.floorNewTokens, expertPoolBytes: Self.pool,
            mlxCacheBytes: DeepSeekV41EffectiveKnobs.maximumDefaultMLXCacheBytes,
            expertTileStrideBytes: Self.halfTile, retainedHostBytes: retained.totalBytes,
            policy: policy)
        let floor = try XCTUnwrap(DeepSeekV41MemoryDialInputs.floor(pricing: priced, policy: policy))
        XCTAssertEqual(floor.totalBytes, 5_009_579_450)
        XCTAssertEqual(floor.totalBytes - 4_935_728_570, retained.totalBytes)
    }

    /// A slab run keeps only its scale scratch, which fits inside both floors'
    /// padding: the slab ladder's steps do not move.
    func testTheSlabLadderHoldsItsScaleScratch() throws {
        let config = try DeepSeekV41SlabWidthTests.publishedConfig()
        for (budget, slots) in [
            (UInt64(3_410_000_000), 8), (3_485_202_559, 8), (3_485_202_560, 12),
        ] {
            XCTAssertEqual(
                try Budget.budgetExpertSlabSlotsPerProjection(
                    declaredBudgetBytes: budget, config: config, mlxCacheBytes: 0,
                    slabBytes: { Budget.slabExpertPoolBytes(slotsPerProjection: $0) },
                    retainedHostBytes: 4_915_200, policy: Budget.macOSProductPolicy),
                slots, "at \(budget)")
        }
    }

    // MARK: - The record

    /// A plan record written before the term existed decodes with it at zero
    /// and still partitions its budget; a new one carries it.
    func testThePlanRecordCarriesTheTermAndOldRecordsDecode() throws {
        let old = Data(
            """
            {"declaredBudgetBytes":3400000000,"expertPoolBytes":125337600,
             "headroomBytes":0,"mlxCacheBytes":0,"pinnedDeterministicBytes":0,
             "productFloorPaddingBytes":69039872,"replacementBlockStateBytes":195072,
             "requiredBudgetBytes":3400000000,"retainedStateBytes":5427456,
             "transientExecutionBytes":3200000000,"liveGatherOperandBytes":0}
            """.utf8)
        let decoded = try JSONDecoder().decode(DeepSeekV41ProductMemoryPlan.self, from: old)
        XCTAssertEqual(decoded.retainedHostBytes, 0)
        XCTAssertTrue(decoded.accountsForDeclaredBudget)

        let policy = Budget.macOSProductPolicy
        let plan = try Self.plan(policy, declared: policy.minimumBudgetBytes, spares: 5)
        let json = try JSONEncoder().encode(plan)
        let text = String(decoding: json, as: UTF8.self)
        XCTAssertTrue(text.contains("\"retainedHostBytes\":73850880"), text)
        XCTAssertEqual(try JSONDecoder().decode(DeepSeekV41ProductMemoryPlan.self, from: json), plan)
    }

    /// The run record states the planned caps, the peaks and what was kept at
    /// release, and the summary line states the planned total and the peak.
    func testTheRunRecordAndSummaryLineStateTheRetainedBytes() throws {
        let planned = Self.retained(spares: 5)
        let record = DeepSeekV41HostRetainedMemoryRecord(
            planned: planned, peak: planned, atRelease: planned)
        let json = try JSONEncoder().encode(record)
        let decoded = try JSONDecoder().decode(DeepSeekV41HostRetainedMemoryRecord.self, from: json)
        XCTAssertEqual(decoded, record)
        XCTAssertEqual(decoded.planned.totalBytes, 73_850_880)
        let line = record.summaryLine
        XCTAssertTrue(line.hasPrefix("retained host buffers: planned "), line)
        XCTAssertTrue(line.contains("5 spare entries"), line)
        XCTAssertTrue(line.contains("; peak "), line)
        XCTAssertTrue(line.contains("; at release "), line)
        XCTAssertFalse(line.contains("\u{00B7}"))
    }
}

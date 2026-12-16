import Foundation
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// The dial and the run read one ladder: the rung a budget buys for a
/// conversation, the budget each rung needs, and how long a conversation a
/// budget holds, at artifact A's published geometry on several devices.
final class Qwen4DialLadderTests: XCTestCase {
    private static let gib: UInt64 = 1 << 30

    private func ladder(
        _ policy: Qwen4MemoryPolicy, residency: UInt64? = nil
    ) throws -> Qwen4DialLadder {
        Qwen4DialLadder(
            census: Qwen4MemoryPlanTests.realCensus("a"),
            config: try Qwen4MemoryPlanTests.realConfig("a"), policy: policy,
            residencyCeilingBytes: residency)
    }

    func testEachRungsBudgetIsItsPlanAtTheConversationsLength() throws {
        let ladder = try ladder(.forMac(memoryBytes: 64 * Self.gib))
        let points = ladder.snapPoints(positions: 4_096)
        XCTAssertEqual(points.map(\.rung), [.floor, .layerDense, .layerDenseAndHead, .everything])
        XCTAssertEqual(points.map(\.bytes), points.map(\.bytes).sorted())
        for (rung, bytes) in points {
            XCTAssertEqual(ladder.plan(rung, positions: 4_096).requiredBytes, bytes)
            // At exactly that budget the run takes that rung.
            XCTAssertEqual(ladder.choice(budgetBytes: bytes, positions: 4_096)?.rung, rung)
        }
        // A byte below the floor holds no rung.
        XCTAssertNil(ladder.choice(budgetBytes: points[0].bytes - 1, positions: 4_096))
        // A longer conversation moves every rung up.
        let longer = ladder.snapPoints(positions: 65_536)
        for (short, long) in zip(points, longer) { XCTAssertGreaterThan(long.bytes, short.bytes) }
    }

    func testABudgetBetweenTwoRungsBuysTheLowerOneAndALongerContext() throws {
        let ladder = try ladder(.forMac(memoryBytes: 64 * Self.gib))
        let points = ladder.snapPoints(positions: 4_096)
        let between = (points[1].bytes + points[2].bytes) / 2
        XCTAssertEqual(ladder.choice(budgetBytes: between, positions: 4_096)?.rung, .layerDense)
        // The floor at the same budget holds the longest conversation.
        let context = try XCTUnwrap(ladder.largestContext(budgetBytes: between))
        XCTAssertGreaterThan(context, 4_096)
        XCTAssertEqual(ladder.choice(budgetBytes: between, positions: context)?.rung, .floor)
        XCTAssertNil(ladder.choice(budgetBytes: between, positions: context + 1))
        XCTAssertEqual(ladder.replyCeiling(budgetBytes: between, promptTokens: 100), context - 99)
    }

    /// The native decode pass moves no rung's price, no Floor preset and no
    /// conversation length, on the 8 GB iPhone's policy and a Mac's, and is
    /// priced only on a plan it runs on. At each rung's smallest budget, and
    /// the pass's bytes above it, a run takes that rung: the floor, the
    /// dense rung and dense and head with no held pool never with the pass,
    /// by name. When native decode reclaims MLX cache and unattributed
    /// over-reservation beyond `nativeDecodeBytes`, `.everything` fits the
    /// native pass at its minimum budget and dense-and-head with a held pool
    /// holds at least as many experts; on a policy with no reclaimable
    /// over-reservation, `.everything` at its minimum and dense-and-head at the
    /// least budget holding one token's experts still fall back cleanly to MLX.
    func testTheNativePassMovesNoRungAndTakesWhatTheRungLeaves() throws {
        var phone = Qwen4MemoryPolicy.iPhone8GB
        phone.maximumBufferBytes = .max
        // A policy already at or below the native cache/unattributed ceilings
        // has no over-reservation to reclaim, exercising the tight-budget MLX
        // fallback branches directly.
        let tight = Qwen4MemoryPolicy(
            name: "tight", transientExecutionBytes: Qwen4MemoryPolicy.nativeDecodeUnattributedBytes,
            mlxCacheBytes: Qwen4MemoryPolicy.nativeDecodeMLXCacheBytes, maximumPositions: nil,
            rollbackWindow: 0, deviceCeilingBytes: 32 * Self.gib, maximumBufferBytes: .max)
        for var policy in [phone, .forMac(memoryBytes: 32 * Self.gib), tight] {
            let reclaims =
                policy.mlxCacheBytes > Qwen4MemoryPolicy.nativeDecodeMLXCacheBytes
                || policy.transientExecutionBytes > Qwen4MemoryPolicy.nativeDecodeUnattributedBytes
            policy.nativeDecode = true
            let ladder = try ladder(policy)
            let bare = ladder.withoutNativePass
            XCTAssertNil(bare.policy.nativeDecode)
            XCTAssertEqual(bare.withoutNativePass, bare)
            let pass = UInt64(Qwen4NativeDecodeMemory.bytes(config: ladder.config))
            XCTAssertGreaterThan(pass, 0)
            for positions in [4_096, 32_768, 108_000, 176_000] {
                let points = bare.snapPoints(positions: positions)
                XCTAssertEqual(
                    ladder.snapPoints(positions: positions).map(\.bytes), points.map(\.bytes))
                XCTAssertEqual(
                    ladder.floorPreset(positions: positions), bare.floorPreset(positions: positions))
                for (rung, bytes) in points {
                    let key = "\(policy.name) \(rung) at \(positions)"
                    XCTAssertEqual(
                        ladder.largestContext(rung: rung, budgetBytes: bytes),
                        bare.largestContext(rung: rung, budgetBytes: bytes), key)
                    let at = try XCTUnwrap(ladder.choice(budgetBytes: bytes, positions: positions))
                    XCTAssertEqual(at.rung, rung, key)
                    let above = try XCTUnwrap(
                        ladder.choice(budgetBytes: bytes + pass, positions: positions))
                    XCTAssertEqual(above.rung, rung, key)
                    let refusedAt = ladder.nativePassRefusal(budgetBytes: bytes, positions: positions)
                    let refusedAbove = ladder.nativePassRefusal(
                        budgetBytes: bytes + pass, positions: positions)
                    if rung == .everything {
                        if reclaims {
                            XCTAssertEqual(at.nativeDecodeBytes, pass, key)
                            XCTAssertLessThanOrEqual(at.requiredBytes, bytes, key)
                            XCTAssertNil(refusedAt, key)
                        } else {
                            XCTAssertNil(at.nativeDecodeBytes, key)
                            XCTAssertEqual(
                                refusedAt, "the plan at everything leaves \(pass) B too few for the pass",
                                key)
                        }
                        XCTAssertEqual(above.nativeDecodeBytes, pass, key)
                        XCTAssertLessThanOrEqual(above.requiredBytes, bytes + pass, key)
                        XCTAssertNil(refusedAbove, key)
                    } else {
                        XCTAssertNil(at.nativeDecodeBytes, key)
                        let cannot = "the plan at \(rung.rawValue) cannot take the pass: "
                        XCTAssertTrue(refusedAt?.hasPrefix(cannot) == true, "\(key): \(refusedAt ?? "-")")
                        XCTAssertNil(above.nativeDecodeBytes, key)
                        XCTAssertTrue(
                            refusedAbove?.hasPrefix(cannot) == true, "\(key): \(refusedAbove ?? "-")")
                    }
                }

                // Dense and head with a held pool: reclaiming MLX cache + unattributed
                // headroom widens the pool; without reclaimable headroom the pass comes
                // out of the pool.
                let head = try XCTUnwrap(points.first { $0.rung == .layerDenseAndHead }?.bytes)
                let roomy = head + 2_000_000_000
                let pooled = try XCTUnwrap(bare.choice(budgetBytes: roomy, positions: positions))
                let native = try XCTUnwrap(ladder.choice(budgetBytes: roomy, positions: positions))
                XCTAssertEqual(pooled.rung, .layerDenseAndHead)
                XCTAssertEqual(native.rung, .layerDenseAndHead)
                XCTAssertGreaterThan(pooled.heldExpertsPerLayer, 0)
                XCTAssertGreaterThan(native.heldExpertsPerLayer, 0)
                XCTAssertLessThanOrEqual(native.requiredBytes, roomy)
                if reclaims {
                    XCTAssertGreaterThanOrEqual(native.heldExpertsPerLayer, pooled.heldExpertsPerLayer)
                } else {
                    XCTAssertLessThanOrEqual(native.heldExpertsPerLayer, pooled.heldExpertsPerLayer)
                }
                XCTAssertEqual(native.nativeDecodeBytes, pass)

                // The least budget that holds one token's experts: without
                // reclaimable headroom the pass would leave none, so the run
                // keeps the pool and falls back to MLX.
                var low = head
                var high = roomy
                while high - low > 1 {
                    let middle = low + (high - low) / 2
                    let held = bare.choice(budgetBytes: middle, positions: positions)?
                        .heldExpertsPerLayer ?? 0
                    if held > 0 { high = middle } else { low = middle }
                }
                let least = try XCTUnwrap(ladder.choice(budgetBytes: high, positions: positions))
                XCTAssertEqual(least.rung, .layerDenseAndHead)
                XCTAssertGreaterThan(least.heldExpertsPerLayer, 0)
                if reclaims {
                    XCTAssertEqual(least.nativeDecodeBytes, pass)
                    XCTAssertLessThanOrEqual(least.requiredBytes, high)
                } else {
                    XCTAssertNil(least.nativeDecodeBytes)
                    XCTAssertEqual(
                        least, bare.choice(budgetBytes: high, positions: positions))
                    let refused = try XCTUnwrap(
                        ladder.nativePassRefusal(budgetBytes: high, positions: positions))
                    XCTAssertTrue(
                        refused.hasPrefix(
                            "the plan at layer-dense-and-head holds no experts a layer beside the pass"),
                        refused)
                }
            }
        }
    }

    /// The native pass's reads of guessed experts price the held pool's
    /// staging slots, `k` experts as a layer's slab of that width reserves
    /// them, only beside the pass and a held pool: the held pool is sized
    /// after them, so the plan still fits its budget; prefetch alone, or
    /// every expert resident, prices none.
    func testThePrefetchsStagingSlotsArePricedBesideThePassAndAHeldPool() throws {
        var phone = Qwen4MemoryPolicy.iPhone8GB
        phone.maximumBufferBytes = .max
        for var policy in [phone, .forMac(memoryBytes: 32 * Self.gib)] {
            policy.nativeDecode = true
            let native = try ladder(policy)
            policy.nativePrefetch = true
            let prefetching = try ladder(policy)
            var alone = policy
            alone.nativeDecode = nil
            let prefetchAlone = try ladder(alone)
            let staging = prefetching.census.heldExpertLayerBytes(width: prefetching.config.expertsPerToken)
            XCTAssertGreaterThan(staging, 0)
            for positions in [4_096, 32_768] {
                let points = native.withoutNativePass.snapPoints(positions: positions)
                let head = try XCTUnwrap(points.first { $0.rung == .layerDenseAndHead }?.bytes)
                for budget in [head + 1_200_000_000, head + 2_000_000_000] {
                    let key = "\(policy.maximumBufferBytes) at \(positions), \(budget) B"
                    let without = try XCTUnwrap(native.choice(budgetBytes: budget, positions: positions))
                    let with = try XCTUnwrap(prefetching.choice(budgetBytes: budget, positions: positions))
                    XCTAssertNotNil(without.nativeDecodeBytes, key)
                    XCTAssertNil(without.nativeExpertStagingBytes, key)
                    XCTAssertGreaterThan(with.heldExpertsPerLayer, 0, key)
                    XCTAssertNotNil(with.nativeDecodeBytes, key)
                    XCTAssertEqual(with.nativeExpertStagingBytes, staging, key)
                    XCTAssertLessThanOrEqual(with.requiredBytes, budget, key)
                    XCTAssertLessThanOrEqual(with.heldExpertsPerLayer, without.heldExpertsPerLayer, key)
                    let lone = try XCTUnwrap(prefetchAlone.choice(budgetBytes: budget, positions: positions))
                    XCTAssertNil(lone.nativeExpertStagingBytes, key)
                    XCTAssertNil(lone.nativeDecodeBytes, key)
                }
            }
            // Every expert resident: no held pool, no staging slots.
            let everything = try XCTUnwrap(
                prefetching.choice(budgetBytes: 60 * Self.gib, positions: 4_096))
            if everything.rung == .everything {
                XCTAssertEqual(everything.heldExpertsPerLayer, 0)
                XCTAssertNil(everything.nativeExpertStagingBytes)
            }
        }
    }

    /// The every-expert rung is offered only where the GPU keeps its pinned
    /// bytes resident, as V4.1's expert rungs are.
    func testTheEveryExpertRungNeedsTheGPUToKeepIt() throws {
        let open = try ladder(.forMac(memoryBytes: 64 * Self.gib))
        let pinned = open.plan(.everything, positions: 1).pinnedBytes
        XCTAssertTrue(open.offers(.everything))
        let tight = try ladder(.forMac(memoryBytes: 64 * Self.gib), residency: pinned - 1)
        XCTAssertFalse(tight.offers(.everything))
        XCTAssertEqual(tight.offeredRungs.last, .layerDenseAndHead)
        XCTAssertEqual(
            tight.choice(budgetBytes: 60 * Self.gib, positions: 4_096)?.rung, .layerDenseAndHead)
        let roomy = try ladder(.forMac(memoryBytes: 64 * Self.gib), residency: pinned)
        XCTAssertEqual(roomy.choice(budgetBytes: 60 * Self.gib, positions: 4_096)?.rung, .everything)
    }

    /// The device's own limits, never a constant: an iPhone, the iPad mini
    /// and a 512 GiB Mac at their own ceilings, and the context grows with the
    /// device.
    func testTheContextAndTheRungFollowTheDevice() throws {
        let iPhone = try ladder(.iPhone8GB)
        let iPad = try ladder(.iPadMini)
        let mac = try ladder(.forMac(memoryBytes: 512 * Self.gib))
        let phoneCeiling = Qwen4MemoryPolicy.iPhone8GB.resolvedCeilingBytes
        let padCeiling = Qwen4MemoryPolicy.iPadMini.resolvedCeilingBytes
        let phone = try XCTUnwrap(iPhone.largestContext(budgetBytes: phoneCeiling))
        let pad = try XCTUnwrap(iPad.largestContext(budgetBytes: padCeiling))
        XCTAssertGreaterThan(pad, phone)
        XCTAssertEqual(mac.largestContext(budgetBytes: 512 * Self.gib), 1_048_576)
        XCTAssertEqual(
            iPhone.choice(budgetBytes: phoneCeiling, positions: 4_096)?.rung, .layerDenseAndHead)
        XCTAssertEqual(mac.choice(budgetBytes: 512 * Self.gib, positions: 4_096)?.rung, .everything)
        // The model's own limit holds the conversation, whatever the budget.
        XCTAssertNil(mac.choice(budgetBytes: 512 * Self.gib, positions: 1_048_577))
    }

    /// Deducting the live-measured `entryFootprintBytes` from
    /// `residencyCeilingBytes` leaves at least `entryFootprintBytes` of GPU
    /// working-set headroom below `recommendedMaxWorkingSetSize` without
    /// device-model constants (`DECISIONS.md` entry 3). Reproduces the 12 GB
    /// iPad mini `0C22DC76` inputs (8 GiB working set, 117.4 MB entry
    /// footprint, 6.96 GB budget) while keeping `mtpDepth = 3` (`held ~72-73`)
    /// and leaving 8 GB iPhone and Mac plans intact.
    func testEffectiveResidencyCeilingDeductsEntryFootprintAcrossDevicesAndEdgeCases() throws {
        // 1. Pure helper edge cases: nil stays nil, zero entry preserves ceiling,
        //    normal subtraction, exact saturation, and overflow clamping at 0.
        XCTAssertNil(Qwen4DecodeRunner.effectiveResidencyCeilingBytes(nil, entryFootprintBytes: 0))
        XCTAssertNil(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(nil, entryFootprintBytes: 117_400_000))
        XCTAssertEqual(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(8 * Self.gib, entryFootprintBytes: 0),
            8 * Self.gib)
        XCTAssertEqual(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                8 * Self.gib, entryFootprintBytes: 117_400_000),
            8 * Self.gib - 117_400_000)
        XCTAssertEqual(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                117_400_000, entryFootprintBytes: 117_400_000),
            0)
        XCTAssertEqual(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                100_000_000, entryFootprintBytes: 117_400_000),
            0)
        XCTAssertEqual(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(0, entryFootprintBytes: 1),
            0)

        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let evidence = Qwen4MTPEvidence.forHead(
            sourceRevision: "b2ba2a33a33b9885ec2795ad418bcf54735499d1", thinking: false)

        // 2. 12 GB iPad mini `0C22DC76` profile: 8 GiB working set, 117.4 MB
        //    entry footprint, 6.96 GB budget, native decode + MTP enabled.
        let iPadWorkingSet = 8 * Self.gib
        let iPadEntry: UInt64 = 117_400_000
        let iPadBudget: UInt64 = 6_960_000_000
        let iPadPositions = 29 + 4_096 - 1
        let iPadEffectiveResidency = try XCTUnwrap(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                iPadWorkingSet, entryFootprintBytes: iPadEntry))
        XCTAssertEqual(iPadEffectiveResidency, iPadWorkingSet - iPadEntry)

        let iPadRule = Qwen4HeldExpertRule(
            physicalMemoryBytes: 12_380_192_768, processLimitBytes: 12_884_901_888,
            entryFootprintBytes: iPadEntry, availableAtStartBytes: 12_767_501_888,
            mappedBytesStayResident: true)

        for cleanMTPDense in [UInt64(0), Qwen4CleanMappingPlanTests.aMapping.mtpDenseBytes] {
            var mappedCensus = Qwen4HeldExpertPlanTests.realCensus("a")
            var mapping = Qwen4CleanMappingPlanTests.aMapping
            mapping.mtpDenseBytes = cleanMTPDense
            mappedCensus.cleanMapping = mapping

            var iPadPolicy = Qwen4MemoryPolicy.iPadMini
            iPadPolicy.maximumBufferBytes = .max
            iPadPolicy.nativeDecode = true

            // Baseline without entry deduction packs onGPU within < entryFootprint of 8 GiB.
            let rawLadder = Qwen4DialLadder(
                census: mappedCensus, config: config, policy: iPadPolicy,
                residencyCeilingBytes: iPadWorkingSet, heldExpertRule: iPadRule)
            let rawChosen = try XCTUnwrap(
                rawLadder.mtpChoice(
                    budgetBytes: iPadBudget, positions: iPadPositions, blockTokens: 29,
                    enabled: true, evidence: evidence))
            let rawOnGPU =
                rawChosen.plan.requiredBytes + rawChosen.mtp.bytes
                + rawChosen.plan.mappedResidentBytes + mappedCensus.cleanMapping.mtpDenseBytes
            XCTAssertLessThan(
                iPadWorkingSet - rawOnGPU, iPadEntry,
                "raw ceiling leaves less than entryFootprint headroom (cleanMTPDense=\(cleanMTPDense))")

            // Deducting entryFootprint leaves >= entryFootprint headroom below 8 GiB
            // while preserving mtpDepth = 3 and held ~72-73.
            let adjustedLadder = Qwen4DialLadder(
                census: mappedCensus, config: config, policy: iPadPolicy,
                residencyCeilingBytes: iPadEffectiveResidency, heldExpertRule: iPadRule)
            let chosen = try XCTUnwrap(
                adjustedLadder.mtpChoice(
                    budgetBytes: iPadBudget, positions: iPadPositions, blockTokens: 29,
                    enabled: true, evidence: evidence))
            XCTAssertEqual(chosen.plan.rung, .layerDenseAndHead)
            XCTAssertEqual(chosen.mtp.depth, 3, "cleanMTPDense=\(cleanMTPDense)")
            XCTAssertEqual(chosen.mtp.gate, .calibrated)
            XCTAssertNotNil(chosen.plan.nativeDecodeBytes)
            XCTAssertTrue(
                (72...73).contains(chosen.plan.heldExpertsPerLayer),
                "expected held in 72...73 for 0C22DC76 profile, got \(chosen.plan.heldExpertsPerLayer)")
            XCTAssertLessThanOrEqual(chosen.plan.requiredBytes + chosen.mtp.bytes, iPadBudget)
            let adjustedOnGPU =
                chosen.plan.requiredBytes + chosen.mtp.bytes + chosen.plan.mappedResidentBytes
                + mappedCensus.cleanMapping.mtpDenseBytes
            XCTAssertLessThanOrEqual(adjustedOnGPU, iPadWorkingSet - iPadEntry)
            XCTAssertGreaterThanOrEqual(
                iPadWorkingSet - adjustedOnGPU, iPadEntry,
                "must preserve at least entryFootprintBytes of GPU headroom below 8 GiB")
        }

        // 3. 8 GB iPhone (margin-bound): stays intact at held = 23, mtpDepth = 3.
        var phoneCensus = Qwen4HeldExpertPlanTests.realCensus("a")
        phoneCensus.cleanMapping = Qwen4CleanMappingPlanTests.aMapping
        var phonePolicy = Qwen4MemoryPolicy.iPhone8GB
        phonePolicy.maximumBufferBytes = .max
        phonePolicy.nativeDecode = true
        let phoneEntry = Qwen4HeldExpertRuleTests.entry
        let phoneRule = Qwen4HeldExpertRule(
            physicalMemoryBytes: 8_016_297_984, processLimitBytes: 6 * Self.gib,
            entryFootprintBytes: phoneEntry, mappedBytesStayResident: true)
        let phoneEffectiveResidency = Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
            phonePolicy.resolvedCeilingBytes, entryFootprintBytes: phoneEntry)
        let phoneLadder = Qwen4DialLadder(
            census: phoneCensus, config: config, policy: phonePolicy,
            residencyCeilingBytes: phoneEffectiveResidency, heldExpertRule: phoneRule)
        let phoneChosen = try XCTUnwrap(
            phoneLadder.mtpChoice(
                budgetBytes: phonePolicy.resolvedCeilingBytes, positions: 30 + 4_096 - 1,
                blockTokens: 30, enabled: true, evidence: evidence))
        XCTAssertEqual(phoneChosen.mtp.depth, 3)
        XCTAssertEqual(phoneChosen.plan.heldExpertsPerLayer, 23)
        XCTAssertNotNil(phoneChosen.plan.nativeDecodeBytes)

        // 4. Mac (24 GiB working set, 250 MB entry): plan stays intact.
        var macPolicy = Qwen4MemoryPolicy.forMac(memoryBytes: 32 * Self.gib)
        macPolicy.maximumBufferBytes = .max
        macPolicy.nativeDecode = true
        let macRawCeiling = 24 * Self.gib
        let macEntry: UInt64 = 250_000_000
        let macBudget: UInt64 = 6_050_000_000
        let macRawLadder = Qwen4DialLadder(
            census: phoneCensus, config: config, policy: macPolicy,
            residencyCeilingBytes: macRawCeiling)
        let macAdjustedLadder = Qwen4DialLadder(
            census: phoneCensus, config: config, policy: macPolicy,
            residencyCeilingBytes: Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                macRawCeiling, entryFootprintBytes: macEntry))
        let macRaw = try XCTUnwrap(
            macRawLadder.mtpChoice(
                budgetBytes: macBudget, positions: iPadPositions, blockTokens: 29,
                enabled: true, evidence: evidence))
        let macAdjusted = try XCTUnwrap(
            macAdjustedLadder.mtpChoice(
                budgetBytes: macBudget, positions: iPadPositions, blockTokens: 29,
                enabled: true, evidence: evidence))
        XCTAssertEqual(macAdjusted.mtp.depth, 3)
        XCTAssertEqual(macAdjusted.plan.heldExpertsPerLayer, macRaw.plan.heldExpertsPerLayer)
        XCTAssertEqual(macAdjusted.plan.rung, macRaw.plan.rung)
        XCTAssertNotNil(macAdjusted.plan.nativeDecodeBytes)
        XCTAssertLessThanOrEqual(macAdjusted.plan.requiredBytes + macAdjusted.mtp.bytes, macBudget)
    }
}

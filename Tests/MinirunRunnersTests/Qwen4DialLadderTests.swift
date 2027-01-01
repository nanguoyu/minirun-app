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

    /// Physical-item GPU working-set accounting deducts
    /// `max(entryFootprintBytes, entryGPUAllocatedBytes)` plus the bounded
    /// non-weight Metal/queue/compositor reserve (`256 MiB`, never a flat
    /// percentage of `recommendedMaxWorkingSetSize` and never a device-model
    /// constant, `DECISIONS.md` entry 3). Verified across 8 GB iPhone
    /// (`5.73 GB`), 12 GB iPad mini (`8.59 GB`), 16 GB Mac (`10.7 GB`), and
    /// 64 GB Mac (`48 GB`) working-set profiles.
    func testEffectiveResidencyCeilingDeductsEntryFootprintAcrossDevicesAndEdgeCases() throws {
        let reserve = Qwen4GPUResidencyAccounting.nonWeightWorkingSetReserveBytes
        XCTAssertEqual(reserve, 256 * 1_048_576)

        // 1. Pure helper edge cases: nil stays nil, live baseline uses
        //    max(entryFootprint, entryGPUAllocated), non-weight reserve is
        //    deducted, exact saturation and overflow clamp cleanly at 0.
        XCTAssertNil(Qwen4DecodeRunner.effectiveResidencyCeilingBytes(nil, entryFootprintBytes: 0))
        XCTAssertNil(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                nil, entryFootprintBytes: 117_400_000, entryGPUAllocatedBytes: 160_000_000))
        XCTAssertEqual(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(8 * Self.gib, entryFootprintBytes: 0),
            8 * Self.gib - reserve)
        XCTAssertEqual(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                8 * Self.gib, entryFootprintBytes: 117_400_000),
            8 * Self.gib - (117_400_000 + reserve))
        XCTAssertEqual(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                8 * Self.gib, entryFootprintBytes: 117_400_000, entryGPUAllocatedBytes: 180_000_000),
            8 * Self.gib - (180_000_000 + reserve))
        XCTAssertEqual(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                8 * Self.gib, entryFootprintBytes: 200_000_000, entryGPUAllocatedBytes: 120_000_000),
            8 * Self.gib - (200_000_000 + reserve))
        XCTAssertEqual(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                117_400_000 + reserve, entryFootprintBytes: 117_400_000),
            0)
        XCTAssertEqual(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                100_000_000, entryFootprintBytes: 117_400_000),
            0)
        XCTAssertEqual(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                8 * Self.gib, entryFootprintBytes: .max, entryGPUAllocatedBytes: .max),
            0)
        XCTAssertEqual(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(0, entryFootprintBytes: 1),
            0)

        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let evidence = Qwen4MTPEvidence.forHead(
            sourceRevision: "b2ba2a33a33b9885ec2795ad418bcf54735499d1", thinking: false)

        // 2. 12 GB iPad mini profile: 8.590 GB (`8 GiB`) working set, 117.4 MB
        //    entry footprint, 6.96 GB budget, native decode + MTP enabled.
        let iPadWorkingSet: UInt64 = 8_589_950_976
        let iPadEntry: UInt64 = 117_400_000
        let iPadBudget: UInt64 = 6_960_000_000
        let iPadPositions = 29 + 4_096 - 1
        let iPadRequiredHeadroom = iPadEntry + reserve
        let iPadEffectiveResidency = try XCTUnwrap(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                iPadWorkingSet, entryFootprintBytes: iPadEntry))
        XCTAssertEqual(iPadEffectiveResidency, iPadWorkingSet - iPadRequiredHeadroom)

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

            // Baseline without physical-item deduction packs GPU residency within < entry of 8.59 GB.
            let rawLadder = Qwen4DialLadder(
                census: mappedCensus, config: config, policy: iPadPolicy,
                residencyCeilingBytes: iPadWorkingSet, heldExpertRule: iPadRule)
            let rawChosen = try XCTUnwrap(
                rawLadder.mtpChoice(
                    budgetBytes: iPadBudget, positions: iPadPositions, blockTokens: 29,
                    enabled: true, evidence: evidence))
            let rawOnGPU =
                rawChosen.plan.gpuResidentBytes
                + rawChosen.mtp.gpuResidentBytes(cleanMappedDenseBytes: mappedCensus.cleanMapping.mtpDenseBytes)
            XCTAssertLessThan(
                iPadWorkingSet - rawOnGPU, iPadEntry,
                "raw ceiling leaves less than entryFootprint headroom (cleanMTPDense=\(cleanMTPDense))")

            // Physical-item accounting leaves >= entry + 256 MiB (`~386 MB`) of
            // GPU working-set headroom below 8.59 GB while keeping mtpDepth = 3
            // and calibrated native decode without double-charging CPU-only reserves.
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
                (69...73).contains(chosen.plan.heldExpertsPerLayer),
                "expected held in 69...73 for 12 GB iPad profile, got \(chosen.plan.heldExpertsPerLayer)")
            XCTAssertLessThanOrEqual(chosen.plan.requiredBytes + chosen.mtp.bytes, iPadBudget)
            let adjustedOnGPU =
                chosen.plan.gpuResidentBytes
                + chosen.mtp.gpuResidentBytes(cleanMappedDenseBytes: mappedCensus.cleanMapping.mtpDenseBytes)
            XCTAssertLessThanOrEqual(adjustedOnGPU, iPadEffectiveResidency)
            XCTAssertGreaterThanOrEqual(
                iPadWorkingSet - adjustedOnGPU, iPadRequiredHeadroom,
                "must preserve >= entry + non-weight GPU reserve headroom below 8.59 GB")
        }

        // 3. 8 GB iPhone (`5.73 GB` working set -> `5.36 GB` effective residency, clean-mapped):
        //    locked clean-mapped residency stays bounded by `phoneRule.ceilingBytes`
        //    (`deviceBytes * 3/4`), holding `held = 23` with `mtpDepth = 3`.
        var phoneCensus = Qwen4HeldExpertPlanTests.realCensus("a")
        phoneCensus.cleanMapping = Qwen4CleanMappingPlanTests.aMapping
        var phonePolicy = Qwen4MemoryPolicy.iPhone8GB
        phonePolicy.maximumBufferBytes = .max
        phonePolicy.nativeDecode = true
        let phoneWorkingSet: UInt64 = 5_727_000_000
        let phoneEntry = Qwen4HeldExpertRuleTests.entry
        let phoneRule = Qwen4HeldExpertRule(
            physicalMemoryBytes: 8_016_297_984, processLimitBytes: 6 * Self.gib,
            entryFootprintBytes: phoneEntry, mappedBytesStayResident: true)
        let phoneEffectiveResidency = try XCTUnwrap(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                phoneWorkingSet, entryFootprintBytes: phoneEntry))
        XCTAssertEqual(phoneEffectiveResidency, phoneWorkingSet - (phoneEntry + reserve))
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
        let phoneShortest = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: phoneCensus, config: config,
            policy: phonePolicy.withContext(30 + 4_096 - 1), budgetBytes: 0,
            heldExpertsPerLayer: phoneChosen.plan.heldExpertsPerLayer)
        XCTAssertLessThanOrEqual(
            phoneShortest.requiredBytes + phoneShortest.mappedResidentBytes,
            phoneRule.ceilingBytes)
        XCTAssertLessThanOrEqual(
            phoneChosen.plan.requiredBytes + phoneChosen.mtp.bytes
                + phoneChosen.plan.mappedResidentBytes + phoneCensus.cleanMapping.mtpDenseBytes,
            phoneEffectiveResidency)

        // 4. 16 GB Mac (`10.7 GB` working set) and 64 GB Mac (`48 GB` working set):
        //    both deduct the exact same bounded physical items (`entry + 256 MiB`),
        //    proving zero flat-percentage waste on large Macs, and keep plans intact.
        let macEntry: UInt64 = 250_000_000
        let macExpectedDeduction = macEntry + reserve
        for (macMemory, macWorkingSet, macBudget) in [
            (16 * Self.gib, UInt64(10_737_418_240), UInt64(6_050_000_000)),
            (64 * Self.gib, 48 * Self.gib, UInt64(10_500_000_000)),
        ] {
            var macPolicy = Qwen4MemoryPolicy.forMac(memoryBytes: macMemory)
            macPolicy.maximumBufferBytes = .max
            macPolicy.nativeDecode = true
            let macEffective = try XCTUnwrap(
                Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                    macWorkingSet, entryFootprintBytes: macEntry))
            XCTAssertEqual(
                macWorkingSet - macEffective, macExpectedDeduction,
                "deduction must stay bounded at entry + reserve regardless of total working set")
            let macRawLadder = Qwen4DialLadder(
                census: phoneCensus, config: config, policy: macPolicy,
                residencyCeilingBytes: macWorkingSet)
            let macAdjustedLadder = Qwen4DialLadder(
                census: phoneCensus, config: config, policy: macPolicy,
                residencyCeilingBytes: macEffective)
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

    /// Comparing `mtpChoice`'s `onGPU` strictly against permanent Metal GPU
    /// residency (without double-charging CPU-only `transientExecutionBytes`,
    /// native `mlxCacheBytes`, host-side float32 verify logits, or prefill-only
    /// `catchUpStreamsBytes`) recovers `held > 94` (up to `97`) on 12 GB iPad
    /// mini `oQ3e-mtp` Maximum while staying strictly under
    /// `recommendedMaxWorkingSetSize` (`8.59 GB`, keeping `>= entry + 256 MiB`
    /// headroom) and leaving 8 GB iPhone (`held = 36`, `mlock` safe) and Macs
    /// unchanged (`DECISIONS.md` #1/#3).
    func testMTPChoiceOQ3EIPadMiniRecoversHeldWidthUnderWorkingSetKeepingIPhoneAndMacsIntact() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let evidence = Qwen4MTPEvidence.forHead(
            sourceRevision: "1aec04a401ea582d5d6cd50a91e8b4acfe51516e", thinking: false)
        let reserve = Qwen4GPUResidencyAccounting.nonWeightWorkingSetReserveBytes
        let positions = 30 + 4_096 - 1

        let oq3eMapped = Qwen4CleanMappingCensus(
            layerDenseBytes: 1_570_000_000, finalMixerBytes: 2_899_968,
            headBytes: 413_204_480, mtpDenseBytes: 31_000_000)
        let oq3eCensus = Qwen4ByteCensus(
            layers: 40, expertsPerToken: 8, routedExperts: 256,
            layerDenseBytes: 1_627_389_466 - 282, largestLayerDenseBytes: 60_500_000,
            finalMixerBytes: 2_899_968, headBytes: 413_204_480, headTileBytes: 851_968,
            embeddingRowBytes: 2_048 + 64 + 64, ngramPageBytes: 4_096, ngramHeads: 16,
            routedExpertBytes: 14_092_861_440, expertBytes: 1_376_256,
            largestExpertTileBytes: 458_752, mtpDenseBytes: 32_272_000,
            mtpExpertBytes: 452_984_832,
            expertTiles: Array(
                repeating: Qwen4ExpertTileBytes(packedBytes: 393_216, scaleBytes: 32_768),
                count: 3),
            cleanMapping: oq3eMapped,
            mtpExpertTiles: Array(
                repeating: Qwen4ExpertTileBytes(packedBytes: 524_288, scaleBytes: 32_768),
                count: 3),
            mtpSingleExpertBytes: 1_769_472,
            mtpLargestExpertTileBytes: 589_824)

        // 1. 12 GB iPad mini `oQ3e-mtp` Maximum (`11.60 GB`) and Balanced (`6.96 GB`):
        //    both with short prompt (`blockTokens = 30`) and long prefill (`blockTokens = nil`,
        //    33.55 MB `catchUpStreamsBytes`).
        let iPadPhys: UInt64 = 12_380_192_768
        let iPadLimit: UInt64 = 12_884_901_888
        let iPadWorkingSet: UInt64 = 8_589_934_592
        for entry: UInt64 in [117_400_000, 166_873_504] {
            let iPadEffectiveGPU = try XCTUnwrap(
                Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                    iPadWorkingSet, entryFootprintBytes: entry))
            var iPadPolicy = Qwen4MemoryPolicy.forIOS(
                processLimitBytes: iPadLimit, name: "iPad mini 12 GB")
            iPadPolicy.maximumBufferBytes = .max
            iPadPolicy.residencyCeilingBytes = iPadEffectiveGPU
            iPadPolicy.nativeDecode = true
            let iPadRule = Qwen4HeldExpertRule(
                physicalMemoryBytes: iPadPhys, processLimitBytes: iPadLimit,
                entryFootprintBytes: entry, mappedBytesStayResident: true)
            let iPadLadder = Qwen4DialLadder(
                census: oq3eCensus, config: config, policy: iPadPolicy,
                residencyCeilingBytes: iPadEffectiveGPU, heldExpertRule: iPadRule)

            for (budgetLabel, budget) in [
                ("Maximum", iPadPolicy.resolvedCeilingBytes),
                ("Balanced", UInt64(6_960_000_000)),
            ] {
                for blockTokens in [30 as Int?, nil] {
                    let tag = "iPad entry=\(entry) \(budgetLabel) block=\(blockTokens.map(String.init) ?? "nil")"
                    let chosen = try XCTUnwrap(
                        iPadLadder.mtpChoice(
                            budgetBytes: budget, positions: positions, blockTokens: blockTokens,
                            enabled: true, evidence: evidence),
                        tag)
                    XCTAssertEqual(chosen.plan.rung, .layerDenseAndHead, tag)
                    XCTAssertEqual(chosen.mtp.depth, 3, tag)
                    XCTAssertEqual(chosen.mtp.gate, .calibrated, tag)
                    XCTAssertNotNil(chosen.plan.nativeDecodeBytes, tag)
                    XCTAssertGreaterThan(
                        chosen.plan.heldExpertsPerLayer, 94,
                        "\(tag): must recover held > 94, got \(chosen.plan.heldExpertsPerLayer)")
                    XCTAssertEqual(
                        chosen.plan.nonGPUResidencyBytes,
                        Qwen4MemoryPolicy.nativeDecodeUnattributedBytes
                            + Qwen4MemoryPolicy.nativeDecodeMLXCacheBytes,
                        tag)
                    XCTAssertEqual(
                        chosen.mtp.hostLogitsBytes,
                        UInt64(4 * config.vocabularySize * 8),
                        tag)
                    XCTAssertEqual(
                        chosen.mtp.nonGPUResidencyBytes,
                        chosen.mtp.hostLogitsBytes + chosen.mtp.catchUpStreamsBytes,
                        tag)
                    // Overall memory budget remains strictly enforced (`DECISIONS.md` #1).
                    XCTAssertLessThanOrEqual(
                        chosen.plan.requiredBytes + chosen.mtp.bytes, budget, tag)
                    // Permanent Metal GPU residency stays strictly under effective working set
                    // (`8.59 GB - entry - 256 MiB`).
                    let onGPU =
                        chosen.plan.gpuResidentBytes
                        + chosen.mtp.gpuResidentBytes(
                            cleanMappedDenseBytes: oq3eCensus.cleanMapping.mtpDenseBytes)
                    XCTAssertLessThanOrEqual(onGPU, iPadEffectiveGPU, tag)
                    XCTAssertGreaterThanOrEqual(
                        iPadWorkingSet - onGPU, entry + reserve, tag)
                }
            }
        }

        // 2. 8 GB iPhone `oQ3e-mtp` stays strictly at `held = 36` (`mlock` safe under deviceBytes * 3/4).
        let phonePhys: UInt64 = 8_016_297_984
        let phoneLimit: UInt64 = 6_442_450_944
        let phoneEntry = Qwen4HeldExpertRuleTests.entry
        let phoneEffectiveGPU = try XCTUnwrap(
            Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                5_726_633_984, entryFootprintBytes: phoneEntry))
        var phonePolicy = Qwen4MemoryPolicy.forIOS(
            processLimitBytes: phoneLimit, name: "iPhone 8 GB")
        phonePolicy.maximumBufferBytes = .max
        phonePolicy.residencyCeilingBytes = phoneEffectiveGPU
        phonePolicy.nativeDecode = true
        let phoneRule = Qwen4HeldExpertRule(
            physicalMemoryBytes: phonePhys, processLimitBytes: phoneLimit,
            entryFootprintBytes: phoneEntry, mappedBytesStayResident: true)
        let phoneLadder = Qwen4DialLadder(
            census: oq3eCensus, config: config, policy: phonePolicy,
            residencyCeilingBytes: phoneEffectiveGPU, heldExpertRule: phoneRule)
        let phoneChosen = try XCTUnwrap(
            phoneLadder.mtpChoice(
                budgetBytes: 5_800_000_000, positions: positions, blockTokens: 30,
                enabled: true, evidence: evidence))
        XCTAssertEqual(phoneChosen.mtp.depth, 3)
        XCTAssertEqual(phoneChosen.plan.heldExpertsPerLayer, 36)
        XCTAssertLessThanOrEqual(phoneChosen.plan.requiredBytes + phoneChosen.mtp.bytes, 5_800_000_000)
        let phoneShortest = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: oq3eCensus, config: config,
            policy: phonePolicy.withContext(positions), budgetBytes: 0,
            heldExpertsPerLayer: phoneChosen.plan.heldExpertsPerLayer)
        XCTAssertLessThanOrEqual(
            phoneEntry + phoneShortest.requiredBytes + phoneShortest.mappedResidentBytes,
            phoneLimit - phoneLimit / 4)

        // 3. 16 GB & 64 GB Macs stay budget-bound and unchanged.
        for (macMem, macWS, macBudget) in [
            (16 * Self.gib, UInt64(10_737_418_240), UInt64(6_050_000_000)),
            (64 * Self.gib, 48 * Self.gib, UInt64(10_500_000_000)),
        ] {
            var macPolicy = Qwen4MemoryPolicy.forMac(memoryBytes: macMem)
            macPolicy.maximumBufferBytes = .max
            macPolicy.nativeDecode = true
            let macEffective = try XCTUnwrap(
                Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                    macWS, entryFootprintBytes: 250_000_000))
            let macLadder = Qwen4DialLadder(
                census: oq3eCensus, config: config, policy: macPolicy,
                residencyCeilingBytes: macEffective)
            let macChosen = try XCTUnwrap(
                macLadder.mtpChoice(
                    budgetBytes: macBudget, positions: positions, blockTokens: 30,
                    enabled: true, evidence: evidence))
            XCTAssertEqual(macChosen.mtp.depth, 3)
            XCTAssertLessThanOrEqual(macChosen.plan.requiredBytes + macChosen.mtp.bytes, macBudget)
            XCTAssertLessThanOrEqual(
                macChosen.plan.gpuResidentBytes
                    + macChosen.mtp.gpuResidentBytes(
                        cleanMappedDenseBytes: oq3eCensus.cleanMapping.mtpDenseBytes),
                macEffective)
        }
    }
}

import Foundation
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// What drafting adds to a plan, and that it never changes the plan without
/// it: the rung, the refusals and the longest conversation a budget holds
/// (`docs/design/qwen4-mtp.md` section 5).
final class Qwen4MTPPlanTests: XCTestCase {
    private let census = Qwen4MemoryPlanTests.realCensus("a")

    private func ladder(_ policy: Qwen4MemoryPolicy) throws -> Qwen4DialLadder {
        Qwen4DialLadder(census: census, config: try Qwen4MemoryPlanTests.realConfig("a"), policy: policy)
    }

    /// The terms at each depth, on A at "dense and head" for the iPhone's
    /// Balanced budget: the head's 57 MB of dense weights, its cache, a few
    /// MB of replay inputs, and the wider pool and operands of a verify
    /// pass's union.
    func testTheTermsAtEachDepth() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let ladder = try ladder(.iPhone8GB)
        let plan = try XCTUnwrap(
            ladder.choice(budgetBytes: 3_480_000_000, positions: 2_048, holdsExperts: false))
        XCTAssertEqual(plan.rung, .layerDenseAndHead)
        var previous: UInt64 = 0
        for depth in 1...3 {
            let terms = Qwen4MTPPlan.terms(depth: depth, plan: plan, census: census, config: config)
            XCTAssertEqual(terms.headDenseBytes, 57_077_376)
            XCTAssertEqual(terms.expertPoolSlots, Swift.max(plan.expertPoolSlots, 24 * (depth + 1)))
            XCTAssertEqual(
                terms.expertBytes,
                UInt64(terms.expertPoolSlots - plan.expertPoolSlots) * census.largestExpertTileBytes
                    + UInt64(depth) * 8 * census.expertBytes)
            // 30 Gated DeltaNet layers, a row's convolution input (16 KiB in
            // BF16) and its rule inputs (48 KiB and two gates).
            XCTAssertEqual(
                terms.replayBytes, 30 * UInt64(depth + 1) * (16_384 + 3 * 32 * 128 * 4 + 2 * 32 * 4))
            XCTAssertGreaterThan(terms.bytes, previous)
            XCTAssertLessThan(terms.bytes, 400_000_000, "depth \(depth)")
            previous = terms.bytes
            print("Qwen4 MTP terms at depth \(depth), iPhone Balanced: \(terms.bytes) B \(terms)")
        }
    }

    /// A plan with the native pass verifies through it, so each depth's
    /// verify term holds the pass's rows buffers as well, made for four rows
    /// whatever the depth; nothing else moves. A Mac budget that holds the
    /// pass and a held pool drafts with them priced, within the budget.
    func testANativePlanPricesItsVerifyRows() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let plan = try XCTUnwrap(
            try ladder(.iPhone8GB).choice(budgetBytes: 3_480_000_000, positions: 2_048, holdsExperts: false))
        XCTAssertNil(plan.nativeDecodeBytes)
        var native = plan
        native.nativeDecodeBytes = UInt64(Qwen4NativeDecodeMemory.bytes(config: config))
        let rows = UInt64(Qwen4NativeDecodeMemory.verifyBytes(config: config))
        let mtp = UInt64(Qwen4NativeDecodeMemory.mtpBytes(config: config))
        // 30 Gated DeltaNet and 10 sparse-attention layers' rows buffers and
        // the shared workspace, for four rows, plus the native MTP runner's
        // single QSA layer, fusion buffers, zero-logits margin head, and the
        // 144 KiB compact draft vocabulary ID table (~1.02 MB total).
        XCTAssertEqual(rows, 9_700_432)
        XCTAssertGreaterThan(mtp, 0)
        XCTAssertLessThan(mtp, 1_200_000)
        for depth in 1...3 {
            let plain = Qwen4MTPPlan.terms(depth: depth, plan: plan, census: census, config: config)
            let terms = Qwen4MTPPlan.terms(depth: depth, plan: native, census: census, config: config)
            XCTAssertEqual(terms.verifyTransientBytes, plain.verifyTransientBytes + rows + mtp, "depth \(depth)")
            XCTAssertEqual(terms.bytes, plain.bytes + rows + mtp, "depth \(depth)")
        }

        var mac = Qwen4MemoryPolicy.forMac(memoryBytes: 32 << 30)
        mac.nativeDecode = true
        let budget: UInt64 = 6_500_000_000
        let chosen = try XCTUnwrap(
            Qwen4DialLadder(census: census, config: config, policy: mac).mtpChoice(
                budgetBytes: budget, positions: 2_048, enabled: true))
        XCTAssertEqual(chosen.plan.rung, .layerDenseAndHead)
        XCTAssertGreaterThan(chosen.plan.heldExpertsPerLayer, 0)
        XCTAssertNotNil(chosen.plan.nativeDecodeBytes)
        XCTAssertGreaterThan(chosen.mtp.depth, 0)
        var bare = chosen.plan
        bare.nativeDecodeBytes = nil
        let plain = Qwen4MTPPlan.terms(depth: chosen.mtp.depth, plan: bare, census: census, config: config)
        XCTAssertEqual(chosen.mtp.verifyTransientBytes, plain.verifyTransientBytes + rows + mtp)
        XCTAssertLessThanOrEqual(chosen.plan.requiredBytes + chosen.mtp.bytes, budget)
    }

    /// The plan a budget buys is the same with MTP enabled or not: the rung,
    /// the context, the pass. MTP takes what is left, or is off.
    func testMTPNeverChangesThePlanItPricesBeside() throws {
        for policy in [Qwen4MemoryPolicy.iPhone8GB, .mac] {
            let ladder = try ladder(policy)
            for budget: UInt64 in [
                1_500_000_000, 2_600_000_000, 3_000_000_000, 3_480_000_000, 4_400_000_000,
                6_000_000_000,
            ] {
                for positions in [64, 2_048, 8_192] {
                    let plain = ladder.choice(
                        budgetBytes: budget, positions: positions, holdsExperts: false)
                    let drafted = ladder.mtpChoice(
                        budgetBytes: budget, positions: positions, holdsExperts: false, enabled: true)
                    let name = "\(policy.name) \(budget) B \(positions)"
                    XCTAssertEqual(plain == nil, drafted == nil, name)
                    guard let plain, let drafted else { continue }
                    XCTAssertEqual(drafted.plan, plain, name)
                    if drafted.mtp.depth > 0 {
                        XCTAssertLessThanOrEqual(plain.requiredBytes + drafted.mtp.bytes, budget, name)
                    }
                    let off = ladder.mtpChoice(
                        budgetBytes: budget, positions: positions, holdsExperts: false,
                        enabled: false)
                    XCTAssertEqual(off?.mtp.depth, 0, name)
                }
            }
            // The longest conversation a budget holds is the floor's, priced
            // without MTP.
            XCTAssertEqual(
                ladder.largestContext(budgetBytes: 3_480_000_000),
                Qwen4MemoryPlan.largestContext(
                    rung: .floor, census: census, config: ladder.config, policy: policy,
                    ceilingBytes: 3_480_000_000, passTokens: Qwen4MemoryPlan.minimumPassTokens))
        }
    }

    /// A budget that holds the plan but not the head's terms runs MTP off;
    /// a container without a head never drafts.
    func testTheDepthIsWhatTheRemainderHolds() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let ladder = try ladder(.mac)
        let plan = ladder.plan(.layerDenseAndHead, positions: 2_048)
        let exact = Qwen4MTPPlan.choice(
            for: plan, census: census, config: config, budgetBytes: plan.requiredBytes,
            enabled: true)
        XCTAssertEqual(exact.depth, 0)
        let ample = Qwen4MTPPlan.choice(
            for: plan, census: census, config: config, budgetBytes: plan.requiredBytes + 1_000_000_000,
            enabled: true)
        XCTAssertEqual(
            ample.depth, Qwen4MTPEvidence.measured.gainingDepths(rung: .layerDenseAndHead).first)
        var headless = census
        headless.mtpDenseBytes = 0
        headless.mtpExpertBytes = 0
        let none = Qwen4MTPPlan.choice(
            for: plan, census: headless, config: config,
            budgetBytes: plan.requiredBytes + 1_000_000_000, enabled: true)
        XCTAssertEqual(none.depth, 0)
        // Held experts that took the remainder are sized again after the
        // head's terms, at the same rung; never for a container without a
        // head.
        let fullBudget = ladder.plan(.everything, positions: 2_048).requiredBytes - 1
        let held = try XCTUnwrap(
            ladder.choice(budgetBytes: fullBudget, positions: 2_048, holdsExperts: true))
        XCTAssertGreaterThan(held.heldExpertsPerLayer, 0)
        let shared = try XCTUnwrap(
            ladder.mtpChoice(
                budgetBytes: fullBudget, positions: 2_048, holdsExperts: true, enabled: true))
        XCTAssertEqual(shared.plan.rung, held.rung)
        XCTAssertGreaterThan(shared.mtp.depth, 0)
        XCTAssertLessThanOrEqual(shared.plan.requiredBytes + shared.mtp.bytes, fullBudget)
        let headlessLadder = Qwen4DialLadder(census: headless, config: config, policy: .mac)
        let noHead = try XCTUnwrap(
            headlessLadder.mtpChoice(
                budgetBytes: fullBudget, positions: 2_048, holdsExperts: true, enabled: true))
        XCTAssertEqual(noHead.mtp.depth, 0)
        // Evidence that gains nowhere offers nothing.
        let flat = Qwen4MTPEvidence(expectedGain: ["layer-dense-and-head": [0.9, 0.95, 1.0]])
        XCTAssertEqual(flat.gainingDepths(rung: .layerDenseAndHead), [])
    }

    /// Each head drafts at the depths its own evidence gains at, and a turn
    /// that thinks at those its thinking evidence gains at: the head of
    /// 2026-12-07 drafts to depth 3 with the `calibrated` gate at "dense and
    /// head" (and "everything") without thinking, keeps depth 2 with it, and
    /// keeps depth 1 at the floor; the first head's evidence is unchanged for
    /// the copies that still carry it.
    func testTheDepthFollowsTheHeadAndTheThinking() throws {
        let first = "1818a053e7a73515b84be7661dd628c4db7e375f"
        let second = "b2ba2a33a33b9885ec2795ad418bcf54735499d1"
        XCTAssertEqual(Qwen4MTPEvidence.forHead(sourceRevision: first), .measured)
        XCTAssertEqual(Qwen4MTPEvidence.forHead(sourceRevision: "fixture", thinking: true), .measured)
        let cases: [(String, Bool, Qwen4MemoryRung, [Int])] = [
            (first, false, .layerDenseAndHead, [1, 2]),
            (first, false, .floor, [1]),
            (first, true, .layerDenseAndHead, [2, 1, 3]),
            (first, true, .floor, [1, 2, 3]),
            (second, false, .layerDenseAndHead, [3, 1, 2]),
            (second, false, .everything, [3, 1, 2]),
            (second, false, .floor, [1, 2]),
            (second, true, .layerDenseAndHead, [2, 3, 1]),
            (second, true, .floor, [2, 3, 1]),
        ]
        for (head, thinking, rung, depths) in cases {
            XCTAssertEqual(
                Qwen4MTPEvidence.forHead(sourceRevision: head, thinking: thinking)
                    .gainingDepths(rung: rung),
                depths, "\(head.prefix(8)) thinking \(thinking) at \(rung.rawValue)")
        }
        // Only depth 3 at "dense and head" without thinking is gated.
        for rung in Qwen4MemoryRung.allCases {
            for thinking in [false, true] {
                let evidence = Qwen4MTPEvidence.forHead(sourceRevision: second, thinking: thinking)
                for depth in 1...3 {
                    let gated =
                        !thinking && depth == 3
                        && [.layerDenseAndHead, .everything].contains(rung)
                    XCTAssertEqual(
                        evidence.gate(rung: rung, depth: depth), gated ? .calibrated : nil,
                        "\(rung.rawValue) thinking \(thinking) depth \(depth)")
                }
            }
        }
        // The plan takes the best depth the remainder holds, with its gate.
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let plan = try ladder(.mac).plan(.layerDenseAndHead, positions: 2_048)
        for (thinking, depth, gate) in [(false, 3, Qwen4MTPGate.calibrated), (true, 2, nil)] {
            let chosen = Qwen4MTPPlan.choice(
                for: plan, census: census, config: config,
                budgetBytes: plan.requiredBytes + 1_000_000_000, enabled: true,
                evidence: .forHead(sourceRevision: second, thinking: thinking))
            XCTAssertEqual(chosen.depth, depth, "thinking \(thinking)")
            XCTAssertEqual(chosen.gate, gate, "thinking \(thinking)")
        }
    }

    /// A depth the evidence measured with a gate is planned with that gate,
    /// through either of the ladder's paths, and a depth measured without
    /// one is planned without; evidence written before the gates were part
    /// of it reads as ungated.
    func testThePlanDraftsWithTheGateItsEvidenceMeasured() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let evidence = Qwen4MTPEvidence(
            expectedGain: ["layer-dense-and-head": [1.2, 1.1, 1.3]],
            gates: ["layer-dense-and-head": [nil, nil, .calibrated]])
        XCTAssertEqual(evidence.gate(rung: .layerDenseAndHead, depth: 3), .calibrated)
        XCTAssertNil(evidence.gate(rung: .layerDenseAndHead, depth: 1))
        XCTAssertNil(evidence.gate(rung: .layerDenseAndHead, depth: 4))
        XCTAssertNil(evidence.gate(rung: .floor, depth: 3))
        let plan = try ladder(.mac).plan(.layerDenseAndHead, positions: 2_048)
        let room = plan.requiredBytes + 1_000_000_000
        let deep = Qwen4MTPPlan.choice(
            for: plan, census: census, config: config, budgetBytes: room, enabled: true,
            evidence: evidence)
        XCTAssertEqual(deep.depth, 3)
        XCTAssertEqual(deep.gate, .calibrated)
        XCTAssertTrue(
            Qwen4RunEngine.mtpLine(deep).hasPrefix("mtp: depth 3, gate 5.0/5.0/5.0/5.0, "),
            Qwen4RunEngine.mtpLine(deep))
        // Only depth 1 fits: no gate.
        let shallow = Qwen4MTPPlan.choice(
            for: plan, census: census, config: config,
            budgetBytes: plan.requiredBytes
                + Qwen4MTPPlan.terms(depth: 1, plan: plan, census: census, config: config).bytes,
            enabled: true, evidence: evidence)
        XCTAssertEqual(shallow.depth, 1)
        XCTAssertNil(shallow.gate)
        // The held path: held experts sized after MTP, which keeps its gate.
        let held = try XCTUnwrap(
            ladder(.mac).mtpChoice(
                budgetBytes: 6_000_000_000, positions: 2_048, holdsExperts: true, enabled: true,
                evidence: evidence))
        XCTAssertEqual(held.plan.rung, .layerDenseAndHead)
        XCTAssertGreaterThan(held.plan.heldExpertsPerLayer, 0)
        XCTAssertEqual(held.mtp.reason, "depth 3, held experts sized after it")
        XCTAssertEqual(held.mtp.gate, .calibrated)
        // Stored evidence without gates.
        let old = try JSONDecoder().decode(
            Qwen4MTPEvidence.self,
            from: Data(#"{"expectedGain":{"floor":[1.2]},"minimumGain":1.05}"#.utf8))
        XCTAssertEqual(old, Qwen4MTPEvidence(expectedGain: ["floor": [1.2]]))
        XCTAssertEqual(
            try JSONDecoder().decode(
                Qwen4MTPEvidence.self, from: JSONEncoder().encode(evidence)),
            evidence)
    }

    /// The setting's key lives with the other development settings and is on
    /// until stated otherwise.
    func testTheSettingDefaultsOnAndReadsItsKey() throws {
        let suite = "qwen4-mtp-setting-\(ProcessInfo.processInfo.processIdentifier)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        XCTAssertTrue(Qwen4MTPSetting.defaultsKey.hasPrefix("minirun.development."))
        XCTAssertEqual(Qwen4MTPSetting.isEnabled(in: defaults), Qwen4MTPSetting.defaultValue)
        defaults.set(false, forKey: Qwen4MTPSetting.defaultsKey)
        XCTAssertFalse(Qwen4MTPSetting.isEnabled(in: defaults))
    }

    /// Reproduces the 12 GB iPad mini profile (`14072736`: `budgetBytes = 6.96 GB`,
    /// `residencyCeilingBytes = 8 GiB`, `deviceWidth = 78`, `nativeDecode = true`):
    /// `mtpChoice` must bound its held-expert resize by the effective residency
    /// ceiling (`min(budgetBytes, residency - mapped - cleanMTPDense)`) so MTP
    /// depth 3 fits alongside the maximum held experts that leave room for it,
    /// without changing 8 GB iPhone or budget-bound Mac plans.
    func testResidencyBoundIPadMiniShrinksHeldExpertsSoMTPFits() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let evidence = Qwen4MTPEvidence.forHead(
            sourceRevision: "b2ba2a33a33b9885ec2795ad418bcf54735499d1", thinking: false)
        let gib: UInt64 = 1 << 30

        // 12 GB iPad mini (`14072736`): test both without and with clean-mapped MTP dense weights.
        for cleanMTPDense: UInt64 in [0, 50_000_000] {
            var mappedCensus = Qwen4HeldExpertPlanTests.realCensus("a")
            var mapping = Qwen4CleanMappingPlanTests.aMapping
            mapping.mtpDenseBytes = cleanMTPDense
            mappedCensus.cleanMapping = mapping

            var iPadPolicy = Qwen4MemoryPolicy.forIOS(
                processLimitBytes: 12_884_901_888, name: "iPad mini 12 GB")
            iPadPolicy.maximumBufferBytes = .max
            iPadPolicy.residencyCeilingBytes = 8 * gib
            iPadPolicy.nativeDecode = true
            let iPadRule = Qwen4HeldExpertRule(
                physicalMemoryBytes: 12_380_192_768, processLimitBytes: 12_884_901_888,
                entryFootprintBytes: 122_259_488, availableAtStartBytes: 12_762_642_400,
                mappedBytesStayResident: true)
            let iPadLadder = Qwen4DialLadder(
                census: mappedCensus, config: config, policy: iPadPolicy,
                residencyCeilingBytes: 8 * gib, heldExpertRule: iPadRule)

            let budget: UInt64 = 6_960_000_000
            let positions = 29 + 4_096 - 1
            let plain = try XCTUnwrap(
                iPadLadder.choice(budgetBytes: budget, positions: positions, blockTokens: 29))
            XCTAssertEqual(plain.rung, .layerDenseAndHead)
            XCTAssertEqual(plain.heldExpertsPerLayer, 78, "cleanMTPDense=\(cleanMTPDense)")
            XCTAssertEqual(plain.heldWidthChoice?.bound, .device, "cleanMTPDense=\(cleanMTPDense)")
            XCTAssertNotNil(plain.nativeDecodeBytes)

            let chosen = try XCTUnwrap(
                iPadLadder.mtpChoice(
                    budgetBytes: budget, positions: positions, blockTokens: 29, enabled: true,
                    evidence: evidence))
            XCTAssertEqual(chosen.plan.rung, .layerDenseAndHead)
            XCTAssertEqual(chosen.mtp.depth, 3, "cleanMTPDense=\(cleanMTPDense)")
            XCTAssertEqual(chosen.mtp.gate, .calibrated)
            XCTAssertNotNil(chosen.plan.nativeDecodeBytes)
            XCTAssertTrue(
                (76...78).contains(chosen.plan.heldExpertsPerLayer),
                "expected held in 76...78, got \(chosen.plan.heldExpertsPerLayer)")
            XCTAssertLessThanOrEqual(chosen.plan.requiredBytes + chosen.mtp.bytes, budget)
            let onGPU =
                chosen.plan.gpuResidentBytes
                + chosen.mtp.gpuResidentBytes(
                    cleanMappedDenseBytes: mappedCensus.cleanMapping.mtpDenseBytes)
            XCTAssertLessThanOrEqual(onGPU, 8 * gib)

            // Verify stepping down by the minimum experts required: held + 1 must exceed residency
            // (or hit the base plan's own held ceiling without MTP).
            var statedPolicy = iPadPolicy.withContext(positions)
            statedPolicy.residencyCeilingBytes = 8 * gib
            let oneWider = Qwen4MemoryPlan.plan(
                rung: .layerDenseAndHead, census: mappedCensus, config: config,
                policy: statedPolicy, budgetBytes: 0, blockTokens: 29,
                heldExpertsPerLayer: chosen.plan.heldExpertsPerLayer + 1)
            let widerTerms = Qwen4MTPPlan.terms(
                depth: 3, plan: oneWider, census: mappedCensus, config: config)
            let widerOnGPU =
                oneWider.gpuResidentBytes
                + widerTerms.gpuResidentBytes(
                    cleanMappedDenseBytes: mappedCensus.cleanMapping.mtpDenseBytes)
            XCTAssertGreaterThan(
                widerOnGPU, 8 * gib,
                "held=\(chosen.plan.heldExpertsPerLayer + 1) should not fit residency ceiling")
        }

        // 8 GB iPhone (margin-bound under locked deviceBytes 3/4 ceiling): stays at
        // held = 23 with mtpDepth = 3 while keeping total locked residency under ceilingBytes.
        var phoneCensus = Qwen4HeldExpertPlanTests.realCensus("a")
        phoneCensus.cleanMapping = Qwen4CleanMappingPlanTests.aMapping
        var phonePolicy = Qwen4MemoryPolicy.iPhone8GB
        phonePolicy.maximumBufferBytes = .max
        phonePolicy.residencyCeilingBytes = phonePolicy.resolvedCeilingBytes
        phonePolicy.nativeDecode = true
        let phoneRule = Qwen4HeldExpertRule(
            physicalMemoryBytes: 8_016_297_984, processLimitBytes: 6 * gib,
            entryFootprintBytes: Qwen4HeldExpertRuleTests.entry, mappedBytesStayResident: true)
        let phoneLadder = Qwen4DialLadder(
            census: phoneCensus, config: config, policy: phonePolicy,
            residencyCeilingBytes: phonePolicy.residencyCeilingBytes, heldExpertRule: phoneRule)
        let phoneBudget = phonePolicy.resolvedCeilingBytes
        let phoneChosen = try XCTUnwrap(
            phoneLadder.mtpChoice(
                budgetBytes: phoneBudget, positions: 30 + 4_096 - 1, blockTokens: 30,
                enabled: true, evidence: evidence))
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
            phonePolicy.resolvedResidencyCeilingBytes)

        // Mac (residency = 24 GiB, not residency-bound): keeps mtpDepth = 3 within budget.
        var macPolicy = Qwen4MemoryPolicy.forMac(memoryBytes: 32 * gib)
        macPolicy.maximumBufferBytes = .max
        macPolicy.residencyCeilingBytes = 24 * gib
        macPolicy.nativeDecode = true
        let macLadder = Qwen4DialLadder(
            census: phoneCensus, config: config, policy: macPolicy,
            residencyCeilingBytes: 24 * gib)
        let macBudget: UInt64 = 6_050_000_000
        let macChosen = try XCTUnwrap(
            macLadder.mtpChoice(
                budgetBytes: macBudget, positions: 29 + 4_096 - 1, blockTokens: 29,
                enabled: true, evidence: evidence))
        XCTAssertEqual(macChosen.mtp.depth, 3)
        XCTAssertGreaterThan(macChosen.plan.heldExpertsPerLayer, 0)
        XCTAssertNotNil(macChosen.plan.nativeDecodeBytes)
        XCTAssertLessThanOrEqual(macChosen.plan.requiredBytes + macChosen.mtp.bytes, macBudget)
    }

    /// When `nativeDecode` is active and shrinking held experts for MTP would
    /// drop `heldExpertsPerLayer` to `0` (invalidating the native pass at
    /// `layer-dense-and-head`), `mtpChoice` keeps the original native plan with
    /// `mtp.depth == 0` rather than returning a broken native plan or degrading
    /// to MLX. Conversely, when `choice` already fell back to MLX, `mtpChoice`
    /// never attaches `nativeDecodeBytes` to `reduced`.
    func testMTPChoicePreservesNativePassValidityOnTightBudgets() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let evidence = Qwen4MTPEvidence.forHead(
            sourceRevision: "b2ba2a33a33b9885ec2795ad418bcf54735499d1", thinking: false)
        let positions = 2_048

        // Tight budget on a policy without reclaimable headroom that holds
        // exactly the minimum held width (8) with nativeDecode, leaving too
        // little room for MTP + 8 held experts.
        var noReclaim = Qwen4MemoryPolicy(
            name: "tight", transientExecutionBytes: Qwen4MemoryPolicy.nativeDecodeUnattributedBytes,
            mlxCacheBytes: Qwen4MemoryPolicy.nativeDecodeMLXCacheBytes, maximumPositions: nil,
            rollbackWindow: 0, deviceCeilingBytes: 32 << 30, maximumBufferBytes: .max,
            residencyCeilingBytes: 24 << 30)
        noReclaim.nativeDecode = true
        let nativeLadder = Qwen4DialLadder(
            census: census, config: config, policy: noReclaim,
            residencyCeilingBytes: 24 << 30)
        let minHeld = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: census, config: config,
            policy: noReclaim.withContext(positions), budgetBytes: 0, blockTokens: 29,
            heldExpertsPerLayer: config.expertsPerToken)
        let tightBudget = minHeld.requiredBytes + 50_000_000
        let plain = try XCTUnwrap(
            nativeLadder.choice(budgetBytes: tightBudget, positions: positions, blockTokens: 29))
        XCTAssertEqual(plain.rung, .layerDenseAndHead)
        XCTAssertEqual(plain.heldExpertsPerLayer, config.expertsPerToken)
        XCTAssertNotNil(plain.nativeDecodeBytes)

        let chosen = try XCTUnwrap(
            nativeLadder.mtpChoice(
                budgetBytes: tightBudget, positions: positions, blockTokens: 29, enabled: true,
                evidence: evidence))
        XCTAssertEqual(chosen.mtp.depth, 0, "must not drop native decode or return held=0 native plan")
        XCTAssertEqual(chosen.plan.heldExpertsPerLayer, config.expertsPerToken)
        XCTAssertNotNil(chosen.plan.nativeDecodeBytes)
        XCTAssertNil(Qwen4DialLadder.nativePassRefusal(on: chosen.plan))

        // On the same policy where `choice` fell back to MLX at held = 8:
        // `mtpChoice` must not re-attach `nativeDecodeBytes`.
        let bareMinHeld = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: census, config: config,
            policy: nativeLadder.withoutNativePass.policy.withContext(positions),
            budgetBytes: 0, blockTokens: 29, heldExpertsPerLayer: config.expertsPerToken)
        // Budget fits bare held=8, but not native pass + held=8, so `choice` falls back to MLX.
        let mlxFallbackBudget = bareMinHeld.requiredBytes + 10_000_000
        let mlxPlain = try XCTUnwrap(
            nativeLadder.choice(
                budgetBytes: mlxFallbackBudget, positions: positions, blockTokens: 29))
        XCTAssertEqual(mlxPlain.heldExpertsPerLayer, config.expertsPerToken)
        XCTAssertNil(mlxPlain.nativeDecodeBytes)
        let mlxChosen = try XCTUnwrap(
            nativeLadder.mtpChoice(
                budgetBytes: mlxFallbackBudget, positions: positions, blockTokens: 29,
                enabled: true, evidence: evidence))
        XCTAssertNil(
            mlxChosen.plan.nativeDecodeBytes,
            "mtpChoice must not attach nativeDecodeBytes when choice fell back to MLX")
    }

    func testOQ3EHeadEvidenceSelectsDepthThreeWithCalibratedGate() {
        let direct = Qwen4MTPEvidence.forHead(
            sourceRevision: "1aec04a401ea582d5d6cd50a91e8b4acfe51516e", thinking: false)
        XCTAssertEqual(direct.gainingDepths(rung: .layerDenseAndHead).first, 3)
        XCTAssertEqual(direct.gate(rung: .layerDenseAndHead, depth: 3), .calibrated)
        XCTAssertEqual(direct.gainingDepths(rung: .everything).first, 3)
        XCTAssertEqual(direct.gate(rung: .everything, depth: 3), .calibrated)

        let thinking = Qwen4MTPEvidence.forHead(
            sourceRevision: "1aec04a401ea582d5d6cd50a91e8b4acfe51516e", thinking: true)
        XCTAssertEqual(thinking.gainingDepths(rung: .layerDenseAndHead).first, 2)
        XCTAssertNil(thinking.gate(rung: .layerDenseAndHead, depth: 2))
        XCTAssertNil(thinking.gate(rung: .layerDenseAndHead, depth: 3))
        XCTAssertEqual(thinking.gainingDepths(rung: .everything).first, 2)
        XCTAssertNil(thinking.gate(rung: .everything, depth: 2))
    }

    /// Mixed-bit `layer00..N` (3-bit) + `mtp00` (4-bit) manifests must price
    /// `mtp00`'s held slab and `largestHeldArrayBytes` at `mtp00`'s real 4-bit
    /// geometry rather than under-pricing with `layer00`'s 3-bit tiles.
    func testMixedBitManifestCensusAndMTPPlanPricesMTP00At4Bit() throws {
        let root = try Qwen4ModelFixture.makeScratch("mtp-mixed-bit-census")
        defer { Qwen4ModelFixture.removeScratch(root) }
        let dir = try Qwen4ModelFixture.unpack("a", into: root)
        let config = try Qwen4Config(
            json: try Data(contentsOf: dir.appendingPathComponent("config.json")))
        let baseData = try Data(contentsOf: dir.appendingPathComponent("manifest.json"))
        guard var manifestObj = try JSONSerialization.jsonObject(with: baseData) as? [String: Any],
            var files = manifestObj["files"] as? [String: [String: Any]]
        else {
            return XCTFail("fixture manifest unreadable")
        }

        // Convert main layers (`layer00..layer0N`) to 3-bit while leaving `mtp00` at 4-bit.
        var mtpExpectedHeldPerExpert: UInt64 = 0
        var mtpExpectedWidestPacked: UInt64 = 0
        for (path, var rec) in files where rec["kind"] as? String == "tiles" {
            guard let unit = rec["unit"] as? String,
                let rows = rec["rows"] as? Int,
                let cols = rec["cols"] as? Int,
                let groupSize = rec["group_size"] as? Int
            else { continue }
            if unit == "mtp00" {
                let bits = rec["bits"] as! Int
                let packed = UInt64(rows * cols * bits / 8)
                let scale = UInt64(rows * (cols / groupSize) * 2)
                mtpExpectedHeldPerExpert += packed + 2 * scale
                mtpExpectedWidestPacked = Swift.max(mtpExpectedWidestPacked, packed)
            } else if unit.hasPrefix("layer") {
                let packed = rows * cols * 3 / 8
                let scale = rows * (cols / groupSize) * 2
                rec["bits"] = 3
                rec["tile_stride"] = packed + 2 * scale
                files[path] = rec
            }
        }
        manifestObj["files"] = files
        // Fixture "a" omits most MTP dense tensors; populate the required MTP dense
        // keys so `Qwen4ByteCensus.carriesMTPHead` is true and reads `mtp00`'s tiles.
        if var tensors = manifestObj["tensors"] as? [String: [String: Any]],
            let template = tensors["mtp.pre_fc_norm_hidden.weight"]
        {
            for suffix in [
                "fc_embedding.weight", "fc_hidden.weight", "pre_fc_norm_embedding.weight",
                "pre_fc_norm_hidden.weight",
                "hyper_connection_mixer.input_mix_weight_down.weight",
                "layers.0.self_attn.q_proj.weight", "layers.0.self_attn.o_proj.weight",
                "layers.0.mlp.gate.weight", "layers.0.attn_hyper_connection.hc_norm.weight",
            ] {
                let name = Qwen4ModuleLayout.mtpPrefix + suffix
                if tensors[name] == nil {
                    var entry = template
                    entry["name"] = name
                    tensors[name] = entry
                }
            }
            manifestObj["tensors"] = tensors
        }
        let mixedData = try JSONSerialization.data(withJSONObject: manifestObj, options: [.sortedKeys])
        let mixedManifest = try Qwen4Manifest(json: mixedData)
        let census = try Qwen4ByteCensus(manifest: mixedManifest, config: config)

        let width = config.expertsPerToken
        let plan = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: census, config: config,
            policy: Qwen4MemoryPolicy.mac.withContext(64), budgetBytes: 0,
            heldExpertsPerLayer: width)
        let terms = Qwen4MTPPlan.terms(depth: 1, plan: plan, census: census, config: config)
        let expectedMTPHeldBytes = UInt64(3) * Qwen4ExpertSlabPool.reservedBytes(
            width: width, packedBytes: Int(mtpExpectedWidestPacked),
            scaleBytes: Int((mtpExpectedHeldPerExpert / 3 - mtpExpectedWidestPacked) / 2))
        XCTAssertEqual(census.mtpExpertTiles.count, 3)
        XCTAssertEqual(census.mtpSingleExpertBytes, mtpExpectedHeldPerExpert)
        XCTAssertEqual(census.mtpLargestExpertTileBytes, mtpExpectedHeldPerExpert / 3)
        XCTAssertGreaterThan(expectedMTPHeldBytes, census.heldExpertLayerBytes(width: width))
        XCTAssertEqual(census.heldMTPExpertLayerBytes(width: width), expectedMTPHeldBytes)
        XCTAssertEqual(terms.expertBytes, expectedMTPHeldBytes)
        XCTAssertEqual(
            census.largestHeldMTPArrayBytes(width: width), UInt64(width) * mtpExpectedWidestPacked)
        XCTAssertEqual(
            census.largestHeldArrayBytes(width: width), UInt64(width) * mtpExpectedWidestPacked)

        // Real-scale 40-layer oQ3e-mtp (3-bit main layers + 4-bit mtp00):
        // +393,216 B per held expert for mtp00, 4-bit packed array bound,
        // and 4-bit streaming pool/operand pricing.
        let realConfig = try Qwen4MemoryPlanTests.realConfig("a")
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
            mtpExpertTiles: Array(
                repeating: Qwen4ExpertTileBytes(packedBytes: 524_288, scaleBytes: 32_768),
                count: 3),
            mtpSingleExpertBytes: 1_769_472,
            mtpLargestExpertTileBytes: 589_824)
        for heldWidth in [8, 16, 103, 145] {
            let heldPlan = Qwen4MemoryPlan.plan(
                rung: .layerDenseAndHead, census: oq3eCensus, config: realConfig,
                policy: Qwen4MemoryPolicy.mac.withContext(2_048), budgetBytes: 0,
                heldExpertsPerLayer: heldWidth)
            let heldTerms = Qwen4MTPPlan.terms(
                depth: 3, plan: heldPlan, census: oq3eCensus, config: realConfig)
            XCTAssertEqual(
                heldTerms.expertBytes,
                oq3eCensus.heldExpertLayerBytes(width: heldWidth) + UInt64(heldWidth) * 393_216,
                "width \(heldWidth)")
            XCTAssertEqual(
                oq3eCensus.largestHeldArrayBytes(width: heldWidth), UInt64(heldWidth) * 524_288,
                "width \(heldWidth)")
            XCTAssertEqual(
                oq3eCensus.largestHeldMTPArrayBytes(width: heldWidth), UInt64(heldWidth) * 524_288,
                "width \(heldWidth)")
        }

        // Streaming (held == 0) prices widened pool & live gather operands at 4-bit mtp00 sizes.
        let streamPlan = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: oq3eCensus, config: realConfig,
            policy: Qwen4MemoryPolicy.mac.withContext(2_048), budgetBytes: 0)
        XCTAssertEqual(streamPlan.heldExpertsPerLayer, 0)
        let streamTerms = Qwen4MTPPlan.terms(
            depth: 1, plan: streamPlan, census: oq3eCensus, config: realConfig)
        XCTAssertEqual(
            streamPlan.expertPoolBytes + streamPlan.liveGatherOperandBytes + streamTerms.expertBytes,
            UInt64(streamTerms.expertPoolSlots) * 589_824 + UInt64(2 * 8) * 1_769_472)

        // Tight Metal buffer ceiling between 3-bit main (16 * 393,216 = 6,291,456) and
        // 4-bit mtp00 (16 * 524,288 = 8,388,608) refuses MTP on a forced width-16 plan.
        var tightBufPolicy = Qwen4MemoryPolicy.mac.withContext(2_048)
        tightBufPolicy.maximumBufferBytes = 7_000_000
        let forced16 = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: oq3eCensus, config: realConfig,
            policy: tightBufPolicy, budgetBytes: 0, heldExpertsPerLayer: 16)
        let refusedMTP = Qwen4MTPPlan.choice(
            for: forced16, census: oq3eCensus, config: realConfig,
            budgetBytes: 12_000_000_000, enabled: true,
            evidence: .forHead(
                sourceRevision: "1aec04a401ea582d5d6cd50a91e8b4acfe51516e", thinking: false))
        XCTAssertEqual(refusedMTP.depth, 0)

        // 4-bit oQ4e-mtp (where mtp00 == layer00) produces byte-for-byte identical plans.
        let oq4WithoutMTPTiles = Qwen4HeldExpertPlanTests.realCensus("a")
        var oq4WithMTPTiles = oq4WithoutMTPTiles
        oq4WithMTPTiles.mtpExpertTiles = oq4WithoutMTPTiles.expertTiles
        oq4WithMTPTiles.mtpSingleExpertBytes = oq4WithoutMTPTiles.expertBytes
        oq4WithMTPTiles.mtpLargestExpertTileBytes = oq4WithoutMTPTiles.largestExpertTileBytes
        let oq4PlanBefore = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: oq4WithoutMTPTiles, config: realConfig,
            policy: Qwen4MemoryPolicy.mac.withContext(2_048), budgetBytes: 0,
            heldExpertsPerLayer: 103)
        let oq4PlanAfter = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: oq4WithMTPTiles, config: realConfig,
            policy: Qwen4MemoryPolicy.mac.withContext(2_048), budgetBytes: 0,
            heldExpertsPerLayer: 103)
        XCTAssertEqual(oq4PlanAfter, oq4PlanBefore)
        XCTAssertEqual(
            Qwen4MTPPlan.terms(depth: 3, plan: oq4PlanAfter, census: oq4WithMTPTiles, config: realConfig),
            Qwen4MTPPlan.terms(depth: 3, plan: oq4PlanBefore, census: oq4WithoutMTPTiles, config: realConfig))
        XCTAssertEqual(
            oq4WithMTPTiles.largestHeldArrayBytes(width: 103),
            oq4WithoutMTPTiles.largestHeldArrayBytes(width: 103))

        // Legacy serialized Qwen4ByteCensus JSON without MTP tile keys decodes cleanly.
        let encoded = try JSONEncoder().encode(oq4WithoutMTPTiles)
        var legacyJSON = try XCTUnwrap(
            JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        legacyJSON.removeValue(forKey: "mtpExpertTiles")
        legacyJSON.removeValue(forKey: "mtpSingleExpertBytes")
        legacyJSON.removeValue(forKey: "mtpLargestExpertTileBytes")
        let legacyData = try JSONSerialization.data(withJSONObject: legacyJSON)
        let decodedLegacy = try JSONDecoder().decode(Qwen4ByteCensus.self, from: legacyData)
        XCTAssertEqual(decodedLegacy, oq4WithoutMTPTiles)

        // Legacy serialized Qwen4MTPPlan JSON without `hostLogitsBytes` decodes cleanly.
        let sampleMTP = Qwen4MTPPlan.terms(
            depth: 3, plan: oq4PlanAfter, census: oq4WithMTPTiles, config: realConfig)
        XCTAssertEqual(sampleMTP.hostLogitsBytes, UInt64(4 * realConfig.vocabularySize * 8))
        let mtpEncoded = try JSONEncoder().encode(sampleMTP)
        var legacyMTPJSON = try XCTUnwrap(
            JSONSerialization.jsonObject(with: mtpEncoded) as? [String: Any])
        legacyMTPJSON.removeValue(forKey: "hostLogitsBytes")
        let decodedLegacyMTP = try JSONDecoder().decode(
            Qwen4MTPPlan.self, from: try JSONSerialization.data(withJSONObject: legacyMTPJSON))
        XCTAssertEqual(decodedLegacyMTP.hostLogitsBytes, 0)
        XCTAssertEqual(decodedLegacyMTP.bytes, sampleMTP.bytes)
    }
}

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
        // single QSA layer, fusion buffers, and zero-logits margin head.
        XCTAssertEqual(rows, 9_700_432)
        XCTAssertGreaterThan(mtp, 0)
        XCTAssertLessThan(mtp, 1_000_000)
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
                (73...75).contains(chosen.plan.heldExpertsPerLayer),
                "expected held in 73...75, got \(chosen.plan.heldExpertsPerLayer)")
            XCTAssertLessThanOrEqual(chosen.plan.requiredBytes + chosen.mtp.bytes, budget)
            let onGPU =
                chosen.plan.requiredBytes + chosen.mtp.bytes + chosen.plan.mappedResidentBytes
                + mappedCensus.cleanMapping.mtpDenseBytes
            XCTAssertLessThanOrEqual(onGPU, 8 * gib)

            // Verify stepping down by the minimum experts required: held + 1 must exceed residency.
            var statedPolicy = iPadPolicy.withContext(positions)
            statedPolicy.residencyCeilingBytes = 8 * gib
            let oneWider = Qwen4MemoryPlan.plan(
                rung: .layerDenseAndHead, census: mappedCensus, config: config,
                policy: statedPolicy, budgetBytes: 0, blockTokens: 29,
                heldExpertsPerLayer: chosen.plan.heldExpertsPerLayer + 1)
            let widerTerms = Qwen4MTPPlan.terms(
                depth: 3, plan: oneWider, census: mappedCensus, config: config)
            let widerOnGPU =
                oneWider.requiredBytes + widerTerms.bytes + oneWider.mappedResidentBytes
                + mappedCensus.cleanMapping.mtpDenseBytes
            XCTAssertGreaterThan(
                widerOnGPU, 8 * gib,
                "held=\(chosen.plan.heldExpertsPerLayer + 1) should not fit residency ceiling")
        }

        // 8 GB iPhone (margin-bound): stays unchanged at held = 23, mtpDepth = 3.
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
}

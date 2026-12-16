#if os(macOS)
    import MinirunKit
    import MinirunRunners
    import ModelAdapters
    import StorageCore
    import SwiftUI
    import XCTest

    @testable import MinirunApp

    /// Qwen4's ladder at artifact A's published geometry: the census of
    /// design section 1.1 and the real configuration, as the runner's own
    /// suites state them.
    @MainActor
    enum Qwen4DialFixture {
        static func config() throws -> Qwen4Config {
            try Qwen4Config(
                url: URL(fileURLWithPath: #filePath)
                    .deletingLastPathComponent()
                    .appendingPathComponent("../../../Tests/Fixtures/qwen4-core/config-a.json")
                    .standardizedFileURL)
        }

        static let census = Qwen4ByteCensus(
            layers: 40, expertsPerToken: 8, routedExperts: 256,
            layerDenseBytes: 1_934_114_330 - 282, largestLayerDenseBytes: 71_564_056 - 280,
            finalMixerBytes: 4_472_832, headBytes: 413_204_480, headTileBytes: 851_968,
            embeddingRowBytes: 2_048 + 64 + 64, ngramPageBytes: 4_096, ngramHeads: 16,
            routedExpertBytes: 18_119_393_280, expertBytes: 1_769_472,
            largestExpertTileBytes: 589_824, mtpDenseBytes: 57_077_376,
            mtpExpertBytes: 452_984_832)

        static func ladder(
            _ policy: Qwen4MemoryPolicy, residency: UInt64? = AppModel.testHostResidencyCeilingBytes
        ) throws -> Qwen4DialLadder {
            Qwen4DialLadder(
                census: census, config: try config(), policy: policy,
                residencyCeilingBytes: residency)
        }

        /// The three devices the dial is reviewed at: the evidenced 8 GB
        /// iPhone, the owner's iPad mini, and the 32 GB reference Mac.
        static func devices() throws -> [(name: String, ceiling: UInt64, ladder: Qwen4DialLadder)] {
            [
                ("iphone", StatedDeviceCeiling.iPhone8GBBytes, try ladder(.iPhone8GB, residency: nil)),
                ("ipad-mini", StatedDeviceCeiling.iPadMiniBytes, try ladder(.iPadMini, residency: nil)),
                ("mac-32gb", 34_359_738_368,
                 try ladder(.forMac(memoryBytes: 34_359_738_368))),
            ]
        }

        static func plan(
            ladder: Qwen4DialLadder, ceiling: UInt64, budget: UInt64 = 0,
            maximumNewTokens: Int = Qwen4DecodeRunner.defaultNewTokens, promptTokens: Int = 0,
            holdsExperts: Bool = Qwen4ExpertPoolSetting.defaultValue
        ) -> BudgetPlan {
            BudgetPlan(
                model: .qwen4_35BA3B, modelName: "Qwen4 35B-A3B",
                profile: .forQwen4(
                    Qwen4DialProfile(
                        ladder: ladder, positions: promptTokens + maximumNewTokens,
                        holdsExperts: holdsExperts)),
                budgetBytes: budget, maximumNewTokens: maximumNewTokens,
                deviceCeilingBytes: ceiling, residencyCeilingBytes: ladder.residencyCeilingBytes,
                readAheadDepth: 0)
        }
    }

    /// The dial's arithmetic for Qwen4: every rung, every preset, on three
    /// devices.
    @MainActor
    final class Qwen4DialTests: XCTestCase {

        func testEveryPresetAccountsForItsBudgetOnEveryDevice() throws {
            for device in try Qwen4DialFixture.devices() {
                let base = Qwen4DialFixture.plan(ladder: device.ladder, ceiling: device.ceiling)
                XCTAssertEqual(base.strategy, .rungLadder)
                XCTAssertNotNil(base.refusal, "\(device.name): a zero budget runs nothing")
                for preset in BudgetPlan.Preset.allCases {
                    let candidate = base.with(budgetBytes: base.budget(for: preset))
                    guard base.presetDeficit(preset) == nil else { continue }
                    XCTAssertTrue(candidate.isRunnable, "\(device.name) \(preset)")
                    XCTAssertTrue(candidate.tiersAccountForBudget, "\(device.name) \(preset)")
                    XCTAssertNil(candidate.pinPlan)
                }
                XCTAssertLessThan(base.budget(for: .floor), base.budget(for: .balanced))
                XCTAssertLessThanOrEqual(base.budget(for: .balanced), base.budget(for: .generous))
            }
        }

        func testEachRungIsDrawnWhereTheRunTakesIt() throws {
            let ladder = try Qwen4DialFixture.ladder(.forMac(memoryBytes: 34_359_738_368))
            let base = Qwen4DialFixture.plan(ladder: ladder, ceiling: 34_359_738_368)
            let points = try XCTUnwrap(base.profile.qwen4?.snapPoints)
            XCTAssertEqual(points.map(\.rung), [.floor, .layerDense, .layerDenseAndHead, .everything])
            XCTAssertEqual(base.snapPoints, points.map(\.bytes))
            XCTAssertEqual(base.profile.refusalThresholdBytes, points[0].bytes)

            let floor = base.with(budgetBytes: points[0].bytes)
            XCTAssertEqual(floor.residentUnitsLabel, "Nothing")
            XCTAssertEqual(floor.pinnedBytes, 0)
            XCTAssertEqual(floor.freeBytes, 0)
            XCTAssertEqual(floor.bytesReadPerToken, ladder.census.floorReadBytesPerToken)
            XCTAssertEqual(floor.nextPinSentence?.hasSuffix("more keeps every layer"), true)

            let dense = base.with(budgetBytes: points[1].bytes)
            XCTAssertEqual(dense.residentUnitsLabel, "All 40 layers")
            XCTAssertEqual(dense.nextPinSentence?.hasSuffix("keeps the output head"), true)

            let head = base.with(budgetBytes: points[2].bytes)
            XCTAssertEqual(head.residentUnitsLabel, "All 40 layers")
            XCTAssertEqual(head.bytesReadPerToken, 566_298_752)
            XCTAssertEqual(head.nextPinSentence?.hasSuffix("more keeps every expert"), true)

            let everything = base.with(budgetBytes: points[3].bytes)
            XCTAssertEqual(everything.residentUnitsLabel, "All 40 layers and 100 percent of experts")
            XCTAssertEqual(everything.hotSetBytes, 18_119_393_280)
            XCTAssertNil(everything.nextPinSentence)
            XCTAssertTrue(everything.tiersAccountForBudget)

            // A byte under the floor is refused with the floor as its target.
            let refused = base.with(budgetBytes: points[0].bytes - 1)
            XCTAssertEqual(refused.refusal?.suggestedBudgetBytes, points[0].bytes)
        }

        /// Between two rungs the budget buys the lower one and a longer
        /// conversation, and the response limit is what that conversation
        /// leaves after the prompt.
        func testTheBudgetBetweenRungsHoldsALongerConversation() throws {
            let ladder = try Qwen4DialFixture.ladder(.forMac(memoryBytes: 34_359_738_368))
            let base = Qwen4DialFixture.plan(ladder: ladder, ceiling: 34_359_738_368)
            let points = try XCTUnwrap(base.profile.qwen4?.snapPoints)
            let low = base.with(budgetBytes: points[2].bytes)
            let high = base.with(budgetBytes: points[2].bytes + 1_000_000_000)
            XCTAssertEqual(high.qwen4Plan?.rung, .layerDenseAndHead)
            XCTAssertGreaterThan(
                try XCTUnwrap(high.conversationTokenCeiling),
                try XCTUnwrap(low.conversationTokenCeiling))
            XCTAssertGreaterThan(high.freeBytes, 0)
            XCTAssertEqual(
                ladder.replyCeiling(budgetBytes: points[2].bytes + 1_000_000_000, promptTokens: 1),
                ladder.largestContext(budgetBytes: points[2].bytes + 1_000_000_000))
        }

        /// The iPhone holds every dense weight and the head but not the
        /// experts; the 32 GB Mac's GPU keeps every expert.
        func testTheDevicesReachTheirOwnRungs() throws {
            let devices = try Qwen4DialFixture.devices()
            let phone = Qwen4DialFixture.plan(ladder: devices[0].ladder, ceiling: devices[0].ceiling)
            for preset in [BudgetPlan.Preset.balanced, .generous] {
                XCTAssertNil(phone.presetDeficit(preset), "\(preset)")
                XCTAssertEqual(
                    phone.with(budgetBytes: phone.budget(for: preset)).qwen4Plan?.rung,
                    .layerDenseAndHead, "\(preset)")
            }
            let pad = Qwen4DialFixture.plan(ladder: devices[1].ladder, ceiling: devices[1].ceiling)
            let padGenerous = pad.with(budgetBytes: pad.budget(for: .generous))
            XCTAssertGreaterThan(
                try XCTUnwrap(padGenerous.conversationTokenCeiling),
                try XCTUnwrap(phone.with(budgetBytes: phone.budget(for: .generous))
                    .conversationTokenCeiling))
            let mac = Qwen4DialFixture.plan(ladder: devices[2].ladder, ceiling: devices[2].ceiling)
            XCTAssertEqual(
                mac.with(budgetBytes: mac.budget(for: .generous)).qwen4Plan?.rung, .everything)
            XCTAssertEqual(
                mac.with(budgetBytes: mac.budget(for: .balanced)).qwen4Plan?.rung,
                .layerDenseAndHead)
            // A Mac whose three fifths hold every expert: Balanced takes them,
            // as a whole, as every model's Balanced may.
            let gib: UInt64 = 1 << 30
            let large = Qwen4DialFixture.plan(
                ladder: try Qwen4DialFixture.ladder(.forMac(memoryBytes: 512 * gib), residency: nil),
                ceiling: 512 * gib)
            let largeBalanced = large.with(budgetBytes: large.budget(for: .balanced))
            XCTAssertEqual(largeBalanced.qwen4Plan?.rung, .everything)
            XCTAssertNil(largeBalanced.refusal)
            XCTAssertEqual(
                large.with(budgetBytes: large.budget(for: .generous)).qwen4Plan?.rung, .everything)
        }

        /// The owner's decision of 2026-12-07: on the 8 GB iPhone, whose
        /// Balanced share funds no held experts, Balanced and a new chat's
        /// default are the smallest budget that funds the pool the rule's
        /// margin allows (19 a layer), and the longest chat the dial states
        /// is the budget's. The iPad mini, whose Balanced already holds a
        /// pool, the pool off, and a ladder without the rule keep the share's
        /// Balanced.
        func testBalancedFundsTheRulesPoolWhereTheShareFundsNone() throws {
            let phoneCeiling = StatedDeviceCeiling.iPhone8GBBytes
            let phoneRule = Qwen4HeldExpertRule(
                physicalMemoryBytes: 8_016_297_984,
                processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
                entryFootprintBytes: 96_290_872)
            var phoneLadder = try Qwen4DialFixture.ladder(.iPhone8GB, residency: phoneCeiling)
            let share = Qwen4DialFixture.plan(
                ladder: phoneLadder, ceiling: phoneCeiling, holdsExperts: true)
            let shareBalanced = share.budget(for: .balanced)
            XCTAssertEqual(MRFormat.bytesDecimal(shareBalanced), "3.48 GB")
            XCTAssertFalse(share.balancedFundsTheRulesPool)

            phoneLadder.heldExpertRule = phoneRule
            let ruled = Qwen4DialFixture.plan(
                ladder: phoneLadder, ceiling: phoneCeiling, holdsExperts: true)
            let funded = try XCTUnwrap(
                phoneLadder.marginFundedBudget(
                    positions: Qwen4DecodeRunner.defaultNewTokens, ceilingBytes: phoneCeiling))
            XCTAssertEqual(funded.width, 19)
            XCTAssertEqual(ruled.budget(for: .balanced), funded.bytes)
            XCTAssertGreaterThan(funded.bytes, ruled.balancedShareBytes)
            XCTAssertLessThanOrEqual(funded.bytes, phoneCeiling)
            XCTAssertTrue(ruled.balancedFundsTheRulesPool)
            XCTAssertNil(ruled.presetDeficit(.balanced))
            XCTAssertEqual(
                AppModel.newChatPreset(
                    for: .qwen4_35BA3B,
                    processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes, plan: ruled),
                .balanced)
            let balanced = ruled.with(budgetBytes: ruled.budget(for: .balanced))
            XCTAssertEqual(balanced.qwen4Plan?.rung, .layerDenseAndHead)
            XCTAssertEqual(balanced.qwen4HeldExpertsPerLayer, 19)
            // The longest chat is the budget's, pool or not.
            let noPool = Qwen4DialFixture.plan(
                ladder: phoneLadder, ceiling: phoneCeiling, budget: funded.bytes,
                holdsExperts: false)
            XCTAssertEqual(balanced.conversationTokenCeiling, noPool.conversationTokenCeiling)

            // The pool off: the share's Balanced.
            XCTAssertEqual(
                Qwen4DialFixture.plan(
                    ladder: phoneLadder, ceiling: phoneCeiling, holdsExperts: false
                ).budget(for: .balanced), shareBalanced)

            // The iPad mini: its share already holds a pool, so nothing moves.
            let iPadCeiling = StatedDeviceCeiling.iPadMiniBytes
            var iPadLadder = try Qwen4DialFixture.ladder(.iPadMini, residency: iPadCeiling)
            let iPadShare = Qwen4DialFixture.plan(
                ladder: iPadLadder, ceiling: iPadCeiling, holdsExperts: true
            ).budget(for: .balanced)
            iPadLadder.heldExpertRule = Qwen4HeldExpertRule(
                physicalMemoryBytes: 12_380_000_000,
                processLimitBytes: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes,
                entryFootprintBytes: 96_290_872)
            let iPad = Qwen4DialFixture.plan(
                ladder: iPadLadder, ceiling: iPadCeiling, holdsExperts: true)
            XCTAssertEqual(iPad.budget(for: .balanced), iPadShare)
            XCTAssertFalse(iPad.balancedFundsTheRulesPool)
            XCTAssertGreaterThan(
                iPad.with(budgetBytes: iPadShare).qwen4HeldExpertsPerLayer, 0)
        }
    }

    /// Balanced on the devices that matter, printed: the rung it lands on,
    /// priced for a conversation of 32,768 tokens (or the longest the share
    /// holds at that rung), and Generous as the whole ceiling.
    @MainActor
    final class Qwen4PresetTableTests: XCTestCase {
        func testBalancedIsTheRungPricedForTheDefaultConversation() throws {
            let gib: UInt64 = 1 << 30
            let devices: [(String, Qwen4MemoryPolicy, UInt64, Qwen4MemoryRung)] = [
                ("iPhone 8 GB", .iPhone8GB, StatedDeviceCeiling.iPhone8GBBytes, .layerDenseAndHead),
                ("iPad mini", .iPadMini, StatedDeviceCeiling.iPadMiniBytes, .layerDenseAndHead),
                ("Mac 16 GB", .forMac(memoryBytes: 16 * gib), 16 * gib, .layerDenseAndHead),
                ("Mac 32 GB", .forMac(memoryBytes: 32 * gib), 32 * gib, .layerDenseAndHead),
                ("Mac 64 GB", .forMac(memoryBytes: 64 * gib), 64 * gib, .everything),
                ("Mac 128 GB", .forMac(memoryBytes: 128 * gib), 128 * gib, .everything),
            ]
            let target = BudgetPlan.qwen4BalancedConversationTokens
            XCTAssertEqual(target, 32_768)
            var rows = ["device | ceiling | Balanced | rung | longest chat | Generous"]
            for (name, policy, ceiling, expected) in devices {
                let base = Qwen4DialFixture.plan(
                    ladder: try Qwen4DialFixture.ladder(policy, residency: nil), ceiling: ceiling,
                    holdsExperts: !name.hasPrefix("Mac"))
                let budget = base.budget(for: .balanced)
                let balanced = base.with(budgetBytes: budget)
                let rung = try XCTUnwrap(balanced.qwen4Plan?.rung, name)
                XCTAssertEqual(rung, expected, name)
                let longest = try XCTUnwrap(balanced.conversationTokenCeiling, name)
                XCTAssertLessThanOrEqual(budget, balanced.balancedShareBytes, name)
                // The default conversation, or all the share holds at the rung.
                XCTAssertTrue(
                    longest >= target || budget == balanced.balancedShareBytes,
                    "\(name): \(longest) tokens at \(budget) B")
                if longest >= target, budget < balanced.balancedShareBytes {
                    // Priced for it, not for more: a byte less holds less.
                    XCTAssertLessThan(
                        try XCTUnwrap(base.with(budgetBytes: budget - 1_000_000)
                            .conversationTokenCeiling), target, name)
                }
                XCTAssertEqual(base.budget(for: .generous), ceiling, name)
                // Floor: the floor at the conversation and the next turn.
                let dial = try XCTUnwrap(base.profile.qwen4, name)
                XCTAssertEqual(
                    base.budget(for: .floor), dial.ladder.floorPreset(positions: dial.positions), name)
                XCTAssertGreaterThan(
                    base.budget(for: .floor), try XCTUnwrap(dial.snapPoints.first?.bytes), name)
                // The floor pays for reading the next layer ahead.
                XCTAssertGreaterThanOrEqual(
                    base.budget(for: .floor),
                    dial.ladder.floorMinimum(positions: dial.positions)
                        + dial.ladder.floorStreamBytes, name)
                rows.append(
                    "\(name) | \(MRFormat.bytesDecimal(ceiling)) | \(MRFormat.bytesDecimal(budget)) | "
                        + "\(rung.rawValue) | \(longest) | "
                        + MRFormat.bytesDecimal(base.budget(for: .generous)))
            }
            print(rows.joined(separator: "\n"))
        }

        /// Sparse headroom above layerDenseAndHead puts experts into the
        /// elastic pool at Generous (5.80 GB on iPhone, 11.60 GB on iPad mini)
        /// without moving Balanced (3.48 GB on iPhone, ~4.40 GB on 32 GB Mac) or
        /// shrinking longestChat; flipping `holdsExperts: false` drops the pool
        /// to 0 at the exact same budgets.
        func testElasticPoolAtGenerousPreservesBalancedAndZeroPoolLongestChat() throws {
            let gib: UInt64 = 1 << 30
            let cases: [(String, Qwen4MemoryPolicy, UInt64)] = [
                ("iPhone 16 Pro", .iPhone8GB, StatedDeviceCeiling.iPhone8GBBytes),
                ("iPad mini", .iPadMini, StatedDeviceCeiling.iPadMiniBytes),
                ("Mac 32 GB", .forMac(memoryBytes: 32 * gib), 32 * gib),
            ]
            for (name, policy, ceiling) in cases {
                let ladder = try Qwen4DialFixture.ladder(policy, residency: ceiling)
                let onBase = Qwen4DialFixture.plan(
                    ladder: ladder, ceiling: ceiling, holdsExperts: true)
                let offBase = Qwen4DialFixture.plan(
                    ladder: ladder, ceiling: ceiling, holdsExperts: false)
                // When `holdsExperts` is active at `layerDenseAndHead`, Balanced
                // spends its full three-fifths share whenever the share exceeds
                // the 32K conversation price (iPad mini, 32 GB Mac) and stays
                // equal where the share does not (8 GB iPhone).
                if onBase.balancedShareBytes > offBase.budget(for: .balanced) {
                    XCTAssertEqual(onBase.budget(for: .balanced), onBase.balancedShareBytes, name)
                } else {
                    XCTAssertEqual(onBase.budget(for: .balanced), offBase.budget(for: .balanced), name)
                }
                XCTAssertEqual(
                    onBase.with(budgetBytes: onBase.budget(for: .balanced)).qwen4Plan?.rung,
                    .layerDenseAndHead, name)

                if name != "Mac 32 GB" {
                    let genOn = onBase.with(budgetBytes: onBase.budget(for: .generous))
                    let genOff = offBase.with(budgetBytes: offBase.budget(for: .generous))
                    XCTAssertEqual(genOn.qwen4Plan?.rung, .layerDenseAndHead, name)
                    XCTAssertGreaterThan(genOn.qwen4HeldExpertsPerLayer, 0, name)
                    XCTAssertEqual(genOn.hotSetBytes, genOn.qwen4HeldExpertBytes, name)
                    XCTAssertTrue(genOn.tiersAccountForBudget, name)
                    XCTAssertTrue(genOn.residentUnitsLabel.contains("percent of experts"), name)
                    XCTAssertEqual(genOff.qwen4HeldExpertsPerLayer, 0, name)
                    XCTAssertEqual(genOff.hotSetBytes, 0, name)
                    XCTAssertTrue(genOff.tiersAccountForBudget, name)
                    XCTAssertEqual(
                        genOn.conversationTokenCeiling, genOff.conversationTokenCeiling,
                        "\(name): elastic pool never lowers zero-pool longestChat")
                    XCTAssertFalse(genOn.residentUnitsLabel.contains("\u{00B7}"), name)
                    print(
                        "App Generous \(name): budget=\(MRFormat.bytesDecimal(genOn.budgetBytes)), "
                            + "held=\(genOn.qwen4HeldExpertsPerLayer)/\(genOn.qwen4RoutedExperts) "
                            + "(\(MRFormat.bytesDecimal(genOn.qwen4HeldExpertBytes))), "
                            + "longestChat=\(genOn.conversationTokenCeiling ?? 0) tok, "
                            + "balanced=\(MRFormat.bytesDecimal(onBase.budget(for: .balanced)))")
                }
            }
        }
    }

    /// The review fixture's Qwen4 ladder (`CatalogFixtures.qwen4PreviewLadder`)
    /// prices every rung as the ladder over the real configuration file does.
    @MainActor
    final class Qwen4PreviewLadderTests: XCTestCase {
        func testThePreviewLadderIsThePublicationsLadder() throws {
            let preview = try CatalogFixtures.qwen4PreviewLadder()
            XCTAssertEqual(preview.census, Qwen4DialFixture.census)
            let policies: [Qwen4MemoryPolicy] = [
                .iPhone8GB, .iPadMini, .forMac(memoryBytes: 34_359_738_368),
            ]
            for policy in policies {
                let real = try Qwen4DialFixture.ladder(policy, residency: nil)
                let stated = Qwen4DialLadder(
                    census: preview.census, config: preview.config, policy: policy)
                for positions in [1, 4_096, 32_768, 262_144] {
                    XCTAssertEqual(
                        stated.snapPoints(positions: positions).map(\.bytes),
                        real.snapPoints(positions: positions).map(\.bytes),
                        "\(policy.name) at \(positions)")
                }
                XCTAssertEqual(
                    stated.largestContext(budgetBytes: 6_000_000_000),
                    real.largestContext(budgetBytes: 6_000_000_000), policy.name)
            }
        }
    }

    /// A borderless window that may become key, for an offscreen render.
    final class KeyWindow: NSWindow {
        override var canBecomeKey: Bool { true }
        override var canBecomeMain: Bool { true }
        override var isKeyWindow: Bool { true }
        override var isMainWindow: Bool { true }
    }

    /// Every screen that shows Qwen4, drawn: the catalogue row, the model
    /// page, the dial on three devices, and the generation card with the
    /// response limit, at the Mac's and the phone's
    /// widths, in both appearances. Written to `minirun-qwen4` in the
    /// temporary directory and attached for review.
    @MainActor
    final class Qwen4RenderTests: XCTestCase {
        private static var outputDirectory: URL {
            URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("minirun-qwen4", isDirectory: true)
        }

        private let widths: [(String, CGFloat)] = [("macos", 372), ("ios", 390)]
        private let schemes: [(String, ColorScheme)] = [("light", .light), ("dark", .dark)]

        // MARK: The dial

        func testTheDialDrawsOnThreeDevices() throws {
            for device in try Qwen4DialFixture.devices() {
                let base = Qwen4DialFixture.plan(
                    ladder: device.ladder, ceiling: device.ceiling,
                    holdsExperts: device.name != "mac-32gb")
                let balanced = base.with(budgetBytes: base.budget(for: .balanced))
                XCTAssertTrue(balanced.isRunnable, device.name)
                if device.name == "mac-32gb" {
                    XCTAssertEqual(balanced.qwen4HeldExpertsPerLayer, 0)
                    XCTAssertEqual(balanced.residentUnitsLabel, "All 40 layers")
                    XCTAssertEqual(MemoryDialText.keptInMemory(balanced), "All 40 layers")
                }
                XCTAssertEqual(
                    MemoryDialText.outcomes(balanced).map(\.label),
                    ["Kept in memory", "Read from disk", "Longest chat"], device.name)
                for (platform, width) in widths {
                    for (appearance, scheme) in schemes {
                        let image = try hostedImage(
                            dialForm(balanced).frame(width: width), scheme: scheme)
                        XCTAssertGreaterThan(image.size.height, 100)
                        try write(image, named: "dial-\(device.name)-\(platform)-\(appearance)")
                    }
                }
            }
        }

        /// Maximum (5.80 GB on iPhone, 11.60 GB on iPad mini) holds routed
        /// experts above the head, and the dial says what share of them.
        func testTheDialDrawsHeldExpertsAtMaximum() throws {
            for device in try Qwen4DialFixture.devices() where device.name != "mac-32gb" {
                let base = Qwen4DialFixture.plan(
                    ladder: device.ladder, ceiling: device.ceiling, holdsExperts: true)
                let maximum = base.with(budgetBytes: base.budget(for: .generous))
                XCTAssertTrue(maximum.isRunnable, device.name)
                XCTAssertGreaterThan(maximum.qwen4HeldExpertsPerLayer, 0, device.name)
                let kept = try XCTUnwrap(MemoryDialText.keptInMemory(maximum))
                XCTAssertTrue(
                    kept.hasPrefix("All 40 layers and ") && kept.hasSuffix(" percent of experts"),
                    kept)
                for (platform, width) in widths {
                    for (appearance, scheme) in schemes {
                        let image = try hostedImage(
                            dialForm(maximum).frame(width: width), scheme: scheme)
                        XCTAssertGreaterThan(image.size.height, 100)
                        try write(
                            image,
                            named: "dial-maximum-\(device.name)-\(platform)-\(appearance)")
                        let planImage = try hostedImage(
                            Form { Section("Memory plan") { MemoryPlanView(plan: maximum) } }
                                .mrGroupedForm()
                                .frame(width: width, height: 260),
                            scheme: scheme)
                        try write(
                            planImage,
                            named: "memory-plan-maximum-\(device.name)-\(platform)-\(appearance)")
                    }
                }
            }
        }

        private func dialForm(_ plan: BudgetPlan) -> some View {
            Form {
                Section {
                    MemoryDialView(
                        plan: plan, entry: CatalogFixtures.qwen4, role: .conversation,
                        onChange: { _ in })
                }
            }
            .mrGroupedForm()
            .frame(height: 360)
        }

        // MARK: Reply length

        func testTheReplyLengthDraws() throws {
            let ladder = try Qwen4DialFixture.ladder(.forMac(memoryBytes: 34_359_738_368))
            let base = Qwen4DialFixture.plan(ladder: ladder, ceiling: 34_359_738_368)
            let budget = base.budget(for: .balanced)
            let ceiling = min(
                Qwen4DecodeRunner.modelPositionLimit - 1,
                ladder.replyCeiling(budgetBytes: budget, promptTokens: 1))
            XCTAssertGreaterThan(ceiling, 4_096)
            XCTAssertEqual(
                ReplyLengthOptions.options(ceiling: ceiling).last?.tokens, ceiling)
            for (platform, width) in widths {
                for (appearance, scheme) in schemes {
                    let form = Form {
                        Section {
                            ReplyLengthControl(value: .constant(4_096), ceiling: ceiling)
                        }
                    }
                    .mrGroupedForm()
                    .frame(width: width, height: 120)
                    let image = try hostedImage(form, scheme: scheme)
                    try write(image, named: "reply-\(platform)-\(appearance)")
                }
            }
        }

        // MARK: The catalogue row and the model page

        func testTheModelsListAndTheModelPageDrawQwen4() throws {
            let model = try Self.readyModel()
            for (appearance, scheme) in schemes {
                for (platform, width) in [("macos", CGFloat(900)), ("ios", CGFloat(390))] {
                    // The row itself, as the list puts it in a navigation link.
                    // Offscreen, a link with no navigation container around it
                    // draws its label as disabled, which no window shows; the
                    // list's other renders carry that greying for every row.
                    let entry = CatalogFixtures.qwen4
                    let fitness = model.effectiveProductFitness(for: entry)
                    XCTAssertEqual(fitness.verdict, .runnable)
                    let installations = model.installed.installations(of: entry.id)
                    let places = ModelCatalogPresentation.places(model.installed.report)
                    let line = ModelRowLine.resolve(
                        size: ModelCopyState.described(installations, places: places)?.bytesOnDisk,
                        phase: nil, copy: ModelCopyState.resolve(installations, places: places))
                    XCTAssertEqual(line.spoken, MRFormat.size(entry.descriptor.totalBytes))
                    let row = try renderImage(
                        ModelListRow(
                            modelID: entry.id, name: entry.descriptor.displayName,
                            repositoryID: entry.descriptor.source.repo?.repoID, line: line)
                        .padding(MRSpace.s3)
                        .environment(model).frame(width: width).background(MRColor.background),
                        scheme: scheme)
                    XCTAssertGreaterThan(row.size.height, 40)
                    try write(row, named: "models-row-\(platform)-\(appearance)")
                }
                for (platform, width) in [("macos", CGFloat(760)), ("ios", CGFloat(390))] {
                    XCTAssertEqual(ModelPagePresentation.state(of: .qwen4_35BA3B, in: model), .ready)
                    let page = try hostedImage(
                        NavigationStack {
                            ModelDetailPage(
                                modelID: .qwen4_35BA3B,
                                showingDestination: .constant(false),
                                showingFiles: .constant(false),
                                pendingCheck: .constant(nil),
                                pendingRemoval: .constant(nil))
                        }
                        .environment(model)
                        .frame(width: width, height: 640),
                        scheme: scheme)
                    XCTAssertGreaterThan(page.size.height, 300)
                    try write(page, named: "model-page-\(platform)-\(appearance)")
                }
            }
        }

        // MARK: The download's free space on an iPhone

        /// The destination's row for the 34.4 GB download on an iPhone's own
        /// storage: with 50 GB available it can take it, with 36 GB it is short
        /// of the 36.4 GB it needs with the 2 GB it keeps free.
        func testTheDestinationRowOnAnIPhone() throws {
            let need = CatalogFixtures.qwen4.descriptor.totalBytes
            for (name, free) in [("fits", Int64(50_000_000_000)), ("short", 36_000_000_000)] {
                let space = FreeSpace(
                    optimisticBytes: free, dependableBytes: free,
                    totalBytes: 128_000_000_000, volumeName: "iPhone", isReadOnly: false,
                    isRemovable: false, isInternal: true)
                let headroom = DownloadOptions().freeSpaceHeadroomBytes(for: space, platform: .iOS)
                let verdict = DestinationVerdict.resolve(
                    StorageManager.verdict(
                        bytes: need, headroomBytes: headroom, space: space,
                        path: "/private/var/mobile"),
                    folderRefusal: nil)
                for (appearance, scheme) in schemes {
                    let image = try renderImage(
                        DestinationRow(
                            name: "On My iPhone", availableBytes: free, verdict: verdict,
                            isSelected: verdict == .fits, select: {})
                            .padding(MRSpace.s3)
                            .frame(width: 390)
                            .background(MRColor.groupedBackground),
                        scheme: scheme)
                    XCTAssertGreaterThan(image.size.height, 30)
                    try write(image, named: "download-destination-\(name)-ios-\(appearance)")
                }
            }
        }

        /// A verified Qwen4 container on a plugged-in drive, beside the
        /// shipped catalogue, with its ladder read.
        static func readyModel(
            fileCount: Int? = nil, verification: ArtifactVerification = .fullyVerified
        ) throws -> AppModel {
            let now = Date(timeIntervalSince1970: 1_786_000_000)
            let entries = CatalogFixtures.all + [CatalogFixtures.qwen4]
            let snapshot = ModelCatalogSnapshot(
                generatedAt: now, origin: .bundled, models: entries.map(\.descriptor))
            let descriptor = CatalogFixtures.qwen4.descriptor
            // The identity a scan reads from the container's own manifest.
            let manifestFolder = URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("minirun-qwen4-manifest-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: manifestFolder) }
            try Qwen4ContainerFixture.write(into: manifestFolder)
            let index = try XCTUnwrap(
                ArtifactIndexIdentity.containerManifest(
                    try Data(contentsOf: manifestFolder.appendingPathComponent("manifest.json"))))
            let artifact = DiscoveredArtifact(
                rootPath: "/Volumes/K3NVME/Qwen4-35B-A3B-oQ4e-mtp-minirun",
                locationPath: "/Volumes/K3NVME", index: index, model: .qwen4_35BA3B,
                displayName: descriptor.displayName, bytesOnDisk: descriptor.totalBytes,
                fileCount: fileCount ?? descriptor.totalFileCount,
                expectedFileCount: descriptor.totalFileCount,
                expectedBytes: descriptor.totalBytes, verification: verification,
                verifiedAt: verification == .unverified ? nil : now, scannedAt: now)
            let report = DiscoveryReport(
                locations: [
                    LocationScan(
                        rootPath: "/Volumes/K3NVME", displayName: "K3NVME", isMounted: true,
                        storageKey: nil, artifacts: [artifact], unreadable: [:], scannedAt: now)
                ],
                scannedAt: now)
            let storage = StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
            let installed = InstalledModels(
                storage: storage, catalog: snapshot, ledger: InMemoryVerificationLedger(),
                initialReport: report, scanOperation: { _, _, _ in report })
            let model = AppModel(
                entries: entries, catalogSnapshot: snapshot,
                catalogService: ModelCatalog(bundled: snapshot, cache: nil),
                allowsLiveCatalogRefresh: false,
                // The product registry, so the row and the page say what a
                // verified runtime makes of it.
                runtimes: .product,
                store: .ephemeral(),
                userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
                persistsDefaults: false, storage: storage,
                downloadServices: .preview(entries: entries), installed: installed,
                assessments: VolumeAssessments(
                    storage: storage, catalog: snapshot, ledger: InMemoryAssessmentLedger()),
                seedRecordedRuns: false, startDiscovery: false)
            model.previewQwen4Ladder(
                try Qwen4DialFixture.ladder(.forMac(memoryBytes: 34_359_738_368)))
            // A registered folder, so the list is what a scan found.
            let folder = URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("minirun-qwen4-fixture-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            model.installed.addLocation(folder)
            return model
        }

        // MARK: The new chat, and the run record

        /// A person whose only verified copy is Qwen4 gets Qwen4 in a new
        /// chat, by the rule every model follows (`AppModel.newChatModel`):
        /// the stated default stays the catalogue's, and a default that cannot
        /// run gives way to a model that can.
        func testAPersonWithOnlyQwen4VerifiedGetsQwen4InANewChat() throws {
            #if arch(arm64)
                let model = try Self.readyModel()
                XCTAssertEqual(model.defaults.model, .kimiK3)
                XCTAssertFalse(model.modelAvailability(for: .kimiK3).isAvailable)
                XCTAssertEqual(model.newChatModel, .qwen4_35BA3B)
                let id = try XCTUnwrap(model.newConversation())
                XCTAssertEqual(model.conversation(id)?.settings.model, .qwen4_35BA3B)
                XCTAssertEqual(model.defaults.model, .kimiK3)
            #endif
        }

        /// A copy made before the publication, on a drive: the payload the
        /// publication carries, without the root files it added (`LICENSE`,
        /// `README.md`, `.gitattributes`). It is identified by its manifest
        /// and held to the publication's tree, as any model's copy is: files
        /// missing, never verified, no chat.
        func testAPrePublicationCopyReadsAsMissingFilesAndCannotChat() throws {
            let expected = CatalogFixtures.qwen4.descriptor.totalFileCount
            let model = try Self.readyModel(fileCount: expected - 3, verification: .unverified)
            let copy = try XCTUnwrap(model.installed.installations(of: .qwen4_35BA3B).first)
            XCTAssertEqual(copy.isComplete, false)
            XCTAssertEqual(ModelCopyState.state(of: copy), .incomplete)
            XCTAssertEqual(ModelPagePresentation.state(of: .qwen4_35BA3B, in: model), .incomplete)
            XCTAssertFalse(model.modelAvailability(for: .qwen4_35BA3B).isAvailable)
            #if arch(arm64)
                XCTAssertNotEqual(model.newChatModel, .qwen4_35BA3B)
            #endif
        }

        /// A new Qwen4 chat's response field offers what its budget holds,
        /// read off the ladder the dial draws, before any turn is prepared:
        /// not the runner's whole position limit.
        func testANewQwen4ChatsResponseLimitIsWhatItsBudgetHolds() throws {
            #if arch(arm64)
                let model = try Self.readyModel()
                let conversation = try XCTUnwrap(
                    model.newConversation().flatMap { model.conversation($0) })
                let plan = try XCTUnwrap(model.budgetPlan(for: conversation))
                let ladder = try XCTUnwrap(plan.profile.qwen4?.ladder)
                let ceiling = model.responseTokenCeiling(for: conversation)
                // What a prepared turn states: the budget's longest
                // conversation, at whatever rung that length runs.
                XCTAssertEqual(
                    ceiling,
                    ladder.replyCeiling(
                        budgetBytes: conversation.settings.memoryBudgetBytes, promptTokens: 1))
                XCTAssertGreaterThan(ceiling, 4_096)
                XCTAssertLessThan(ceiling, Qwen4DecodeRunner.modelPositionLimit - 1)
            #endif
        }

        /// A Qwen4 turn's run record starts like every other runtime's.
        func testAQwen4RunRecordStartsLikeEveryOther() {
            let request = RunRequest(
                model: .qwen4_35BA3B,
                artifact: ArtifactReference(root: URL(fileURLWithPath: "/Volumes/K3NVME/Qwen4")),
                prompt: .tokenIDs([1, 2, 3]), memoryBudgetBytes: 20_000_000_000,
                maximumNewTokens: 64, workingDirectory: URL(fileURLWithPath: NSTemporaryDirectory()))
            let start = AppModel.traceStart(
                conversationID: UUID(), startedAt: Date(), request: request,
                runner: Qwen4DecodeRunner(residencyCeilingBytes: nil), pinPlan: nil)
            XCTAssertEqual(start.model, "qwen4-35b-a3b")
            XCTAssertEqual(start.scale, "product")
            XCTAssertEqual(start.promptTokenCount, 3)
            XCTAssertNil(start.pinPlan)
        }

        // MARK: Rendering

        private func renderImage<Content: View>(
            _ content: Content, scheme: ColorScheme
        ) throws -> NSImage {
            let renderer = ImageRenderer(content: content.environment(\.colorScheme, scheme))
            renderer.scale = 2
            return try XCTUnwrap(renderer.nsImage)
        }

        /// Through an `NSHostingView`, for the AppKit text field and switch
        /// `ImageRenderer` draws as placeholders.
        private func hostedImage<Content: View>(
            _ content: Content, scheme: ColorScheme
        ) throws -> NSImage {
            let host = NSHostingView(rootView: content.environment(\.colorScheme, scheme))
            let appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)
            host.appearance = appearance
            let size = host.fittingSize
            host.frame = NSRect(origin: .zero, size: size)
            // Key, as a window a person uses is: a control in a window that is
            // not key draws its inactive state, which no switch shows in use.
            let window = KeyWindow(
                contentRect: host.frame, styleMask: [.borderless], backing: .buffered,
                defer: false)
            window.appearance = appearance
            window.contentView = host
            window.makeKey()
            host.layoutSubtreeIfNeeded()
            host.display()
            RunLoop.main.run(until: Date().addingTimeInterval(0.2))
            let rep = try XCTUnwrap(
                NSBitmapImageRep(
                    bitmapDataPlanes: nil, pixelsWide: Int(size.width * 2),
                    pixelsHigh: Int(size.height * 2), bitsPerSample: 8, samplesPerPixel: 4,
                    hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                    bytesPerRow: 0, bitsPerPixel: 0))
            rep.size = size
            host.cacheDisplay(in: host.bounds, to: rep)
            window.contentView = nil
            let image = NSImage(size: size)
            image.addRepresentation(rep)
            return image
        }

        private func write(_ image: NSImage, named name: String) throws {
            let directory = Self.outputDirectory
            try? FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            let tiff = try XCTUnwrap(image.tiffRepresentation)
            let png = try XCTUnwrap(
                NSBitmapImageRep(data: tiff)?.representation(using: .png, properties: [:]))
            try png.write(to: directory.appendingPathComponent("qwen4-\(name).png"))
            let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
            attachment.name = "qwen4-\(name).png"
            attachment.lifetime = .keepAlways
            add(attachment)
        }
    }
#endif

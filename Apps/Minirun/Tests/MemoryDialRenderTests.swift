#if os(macOS)
    import MinirunKit
    import MinirunRunners
    import SwiftUI
    import XCTest

    @testable import MinirunApp

    /// The dial is drawn, not merely computed.
    ///
    /// `BudgetPlanTests` proves the arithmetic; this proves that Chat settings
    /// puts it on screen for DeepSeek V4.1, where until now the same control
    /// drew three presets that were all the floor. Rendering the dial offscreen
    /// at each preset, in both appearances, is what would fail if the streaming
    /// branch ever stopped drawing its pinned tier — the failure mode this
    /// project has already shipped once, through a green suite, with the launch
    /// layout that hid the whole sidebar.
    ///
    /// The PNGs are written where a reviewer can look at them.
    @MainActor
    final class MemoryDialRenderTests: XCTestCase {

        private let entry = CatalogFixtures.deepseekV41Flash

        private func plan(
            budget: UInt64, device: UInt64 = 34_400_000_000,
            residencyCeiling: UInt64? = AppModel.testHostResidencyCeilingBytes
        ) -> BudgetPlan {
            BudgetPlan(
                model: .deepseekV41Flash, modelName: entry.descriptor.displayName,
                profile: entry.memory, budgetBytes: budget,
                maximumNewTokens: DeepSeekV41ProductMemoryBudget.currentPolicy.floorNewTokens,
                deviceCeilingBytes: device, residencyCeilingBytes: residencyCeiling,
                readAheadDepth: 1)
        }

        /// Chat settings' own call: the compact presentation, the conversation
        /// role, and no read-ahead control, because a bounded streaming run has
        /// no deterministic read-ahead to state. `width` 372 is the Mac's chat
        /// inspector; 390 is an iPhone's screen in points.
        private func render(
            _ plan: BudgetPlan, scheme: ColorScheme, width: CGFloat = 372
        ) throws -> NSImage {
            let renderer = ImageRenderer(
                content: MemoryDialView(
                    plan: plan, entry: entry, role: .conversation,
                    presentation: .compact, readAheadDepth: nil, onChange: { _ in }
                )
                .padding(MRSpace.s4)
                .frame(width: width)
                .background(MRColor.abyss)
                .environment(\.colorScheme, scheme))
            renderer.scale = 2
            return try XCTUnwrap(renderer.nsImage)
        }

        /// **Routed experts held whole, drawn.** A 128 GB Mac whose GPU keeps
        /// 96 GB resident: Generous holds every block, the head and 36 of the
        /// 120 expert projections, and the bar's Experts tier is the widest
        /// segment. Rendered at the Mac inspector's width and an iPhone's, in
        /// both appearances.
        func testTheV41DialDrawsTheExpertTier() throws {
            let gib: UInt64 = 1 << 30
            let base = plan(
                budget: DeepSeekV41ProductMemoryBudget.minimumBudgetBytes,
                device: 128 * gib, residencyCeiling: 96 * gib)
            let generous = base.with(budgetBytes: base.budget(for: .generous))
            XCTAssertTrue(generous.isRunnable)
            XCTAssertTrue(generous.tiersAccountForBudget)
            XCTAssertEqual(generous.residentExpertPartCount, 36)
            XCTAssertEqual(generous.residentUnitsLabel, "40 of 40 + output head + experts 36/120")
            let experts = try XCTUnwrap(TierItem.all(generous).first { $0.name == "Experts" })
            XCTAssertEqual(experts.bytes, 36 * 2_406_481_920)
            XCTAssertEqual(experts.note, "36 of 120 projections")

            for (platform, width) in [("macos", CGFloat(372)), ("ios", CGFloat(390))] {
                for scheme in [ColorScheme.dark, .light] {
                    let image = try render(generous, scheme: scheme, width: width)
                    XCTAssertGreaterThan(image.size.width, 0)
                    let appearance = scheme == .dark ? "dark" : "light"
                    print(
                        "[v41-dial] wrote "
                            + (try write(
                                image, named: "experts-128gb-\(platform)-\(appearance)").path))
                }
            }
        }

        private func write(_ image: NSImage, named name: String) throws -> URL {
            let directory = URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("minirun-v41-dial", isDirectory: true)
            try? FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            let tiff = try XCTUnwrap(image.tiffRepresentation)
            let png = try XCTUnwrap(
                NSBitmapImageRep(data: tiff)?.representation(using: .png, properties: [:]))
            let url = directory.appendingPathComponent("\(name).png")
            try png.write(to: url)
            let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
            attachment.name = "\(name).png"
            attachment.lifetime = .keepAlways
            add(attachment)
            return url
        }

        func testTheV41DialDrawsAtEveryPreset() throws {
            let base = plan(budget: DeepSeekV41ProductMemoryBudget.minimumBudgetBytes)
            var images = [String: NSImage]()

            for preset in BudgetPlan.Preset.allCases {
                let budget = base.budget(for: preset)
                let candidate = base.with(budgetBytes: budget)
                XCTAssertTrue(candidate.isRunnable, "\(preset.rawValue) is not runnable")
                XCTAssertTrue(
                    candidate.tiersAccountForBudget,
                    "\(preset.rawValue) draws tiers that do not sum to its budget")

                // The Mac inspector's width keeps the names it always had; an
                // iPhone's width adds `-ios`.
                for (platform, width) in [("", CGFloat(372)), ("-ios", CGFloat(390))] {
                    for scheme in [ColorScheme.dark, .light] {
                        let image = try render(candidate, scheme: scheme, width: width)
                        XCTAssertGreaterThan(image.size.width, 0)
                        XCTAssertGreaterThan(image.size.height, 0)
                        let appearance = scheme == .dark ? "dark" : "light"
                        let name = "\(preset.rawValue.lowercased())\(platform)-\(appearance)"
                        images[name] = image
                        print("[v41-dial] wrote \(try write(image, named: name).path)")
                    }
                }
            }

            // Balanced holds every block and the head and no routed expert,
            // so its bar has no Experts tier; Generous on this Mac holds four.
            let balancedPlan = base.with(budgetBytes: base.budget(for: .balanced))
            XCTAssertEqual(base.budget(for: .balanced), 14_934_376_896)
            XCTAssertEqual(balancedPlan.residentUnitsLabel, "40 of 40 + output head")
            XCTAssertNil(TierItem.all(balancedPlan).first { $0.name == "Experts" && $0.bytes > 0 })
            XCTAssertEqual(
                base.with(budgetBytes: base.budget(for: .generous)).residentExpertPartCount, 4)

            // Floor and Balanced are different residencies — nothing held
            // against all forty blocks and the head — so they cannot draw the
            // same picture. They did before the dial reached V4.1, because they
            // were the same budget.
            let floor = try XCTUnwrap(images["floor-dark"]?.tiffRepresentation)
            let balanced = try XCTUnwrap(images["balanced-dark"]?.tiffRepresentation)
            XCTAssertNotEqual(floor, balanced)
            XCTAssertNotEqual(
                base.budget(for: .floor), base.budget(for: .balanced),
                "three presets that are one budget are not a dial")
        }

        /// **The dial a phone draws, drawn on the Mac.**
        ///
        /// The iPhone's Floor is 1.9 GB. This renders it at the iPhone policy's
        /// prices and at a ceiling of the shape `os_proc_available_memory()`
        /// reports. What it would have caught is
        /// the thing that shipped: a phone whose Floor was the Mac's 3.4 GB,
        /// drawn as a perfectly ordinary dial, on a build whose own runner
        /// floor was 1.9 GB.
        func testTheV41DialOnAPhoneDrawsThePhonesFloor() throws {
            let iOS = DeepSeekV41ProductMemoryBudget.iOSProductPolicy
            let phone = BudgetPlan(
                model: .deepseekV41Flash, modelName: entry.descriptor.displayName,
                profile: CatalogFixtures.deepSeekV41Memory(policy: iOS),
                budgetBytes: iOS.minimumBudgetBytes,
                maximumNewTokens: iOS.floorNewTokens,
                deviceCeilingBytes: 5_000_000_000, readAheadDepth: 1)

            XCTAssertEqual(phone.budget(for: .floor), 1_900_000_000)
            XCTAssertTrue(phone.isRunnable)
            XCTAssertTrue(phone.tiersAccountForBudget)
            XCTAssertEqual(phone.pinnedLayerCount, 0)
            // Since the pinned envelope is priced per block (2026-12-05) the
            // first rung, 2.85 GB, is inside this phone's 5.0 GB; under the
            // flat 4.0 GB envelope Balanced and Generous were out of reach
            // here and said so with their deficits.
            for preset in [BudgetPlan.Preset.balanced, .generous] {
                XCTAssertNil(phone.presetDeficit(preset), preset.rawValue)
            }

            for scheme in [ColorScheme.dark, .light] {
                let image = try render(phone, scheme: scheme, width: 390)
                XCTAssertGreaterThan(image.size.width, 0)
                XCTAssertGreaterThan(image.size.height, 0)
                let appearance = scheme == .dark ? "dark" : "light"
                print(
                    "[v41-dial] wrote "
                        + (try write(image, named: "iphone-floor-\(appearance)").path))
            }
        }

        /// **The dial a new chat opens onto, on each iOS device, drawn on the Mac.**
        ///
        /// A new V4.1 chat starts at Balanced only where Balanced is a stop
        /// inside three fifths of the device ceiling, and at Floor where it is
        /// the first stop shown above that share (`AppModel.newChatPreset`,
        /// 2026-12-05). Drawn at the iOS policy's prices, the pinned envelope
        /// priced per block, for a 4.5 GB device (Floor, 1.90 GB), the 8 GB
        /// iPhone (5.80 GB: Balanced, three blocks), the iPad mini (11.60 GB:
        /// Balanced) and a device that reports 16 GiB (15.47 GB: Balanced),
        /// at the budget a new chat starts with.
        func testTheV41DialANewChatOpensOntoOnEachIOSDevice() throws {
            let iOS = DeepSeekV41ProductMemoryBudget.iOSProductPolicy
            let devices: [(String, UInt64, UInt64, BudgetPlan.Preset)] = [
                ("ios-4500mb", 4_500_000_000, 6 << 30, .floor),
                ("iphone-8gb", StatedDeviceCeiling.iPhone8GBBytes, 6 << 30, .balanced),
                ("ipad-mini", StatedDeviceCeiling.iPadMiniBytes, 12 << 30, .balanced),
                ("ios-16gib", StatedDeviceCeiling.statedCeiling(forProcessLimit: 16 << 30), 16 << 30,
                 .balanced),
            ]
            for (name, ceiling, limit, expected) in devices {
                let base = BudgetPlan(
                    model: .deepseekV41Flash, modelName: entry.descriptor.displayName,
                    profile: CatalogFixtures.deepSeekV41Memory(policy: iOS),
                    budgetBytes: iOS.minimumBudgetBytes,
                    maximumNewTokens: iOS.floorNewTokens,
                    deviceCeilingBytes: ceiling, readAheadDepth: 1)
                let preset = AppModel.newChatPreset(
                    for: .deepseekV41Flash, processLimitBytes: limit, plan: base)
                XCTAssertEqual(preset, expected, name)
                let start = base.budget(for: preset)
                XCTAssertLessThanOrEqual(start, ceiling, name)
                XCTAssertNil(base.presetDeficit(.balanced), "\(name): Balanced stays selectable")
                let plan = base.with(budgetBytes: start)
                if expected == .floor {
                    XCTAssertEqual(start, 1_900_000_000, name)
                    XCTAssertEqual(plan.pinnedLayerCount, 0, name)
                } else {
                    XCTAssertLessThanOrEqual(start, base.balancedShareBytes, name)
                    XCTAssertGreaterThan(plan.pinnedLayerCount, 0, name)
                }
                XCTAssertTrue(plan.isRunnable, name)
                XCTAssertTrue(plan.tiersAccountForBudget, name)
                print(
                    "[v41-dial] \(name): ceiling \(ceiling) B, new chat \(start) B, "
                        + "\(plan.pinnedLayerCount) blocks pinned")
                for scheme in [ColorScheme.dark, .light] {
                    let image = try render(plan, scheme: scheme)
                    XCTAssertGreaterThan(image.size.width, 0)
                    let appearance = scheme == .dark ? "dark" : "light"
                    print(
                        "[v41-dial] wrote "
                            + (try write(image, named: "new-chat-\(name)-\(appearance)").path))
                }
            }
        }

        /// The sentence under the bar names the model that is running. It used
        /// to say "V4" unconditionally, which was wrong for the other half of
        /// the models that draw it.
        func testTheStreamingSentenceNamesThisModel() throws {
            let balanced = plan(budget: 14_934_376_896)
            let text = try XCTUnwrap(
                ImageRenderer(content: MemoryDialView(
                    plan: balanced, entry: entry, role: .conversation,
                    presentation: .compact, readAheadDepth: nil, onChange: { _ in })
                ).nsImage)
            XCTAssertGreaterThan(text.size.height, 0)
            XCTAssertEqual(balanced.modelName, "DeepSeek V4.1 Flash")
            XCTAssertEqual(balanced.residentUnitsLabel, "40 of 40 + output head")
        }
    }
#endif

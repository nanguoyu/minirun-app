import MinirunKit
import MinirunRunners
import SwiftUI
import XCTest

@testable import MinirunApp

#if canImport(AppKit)
    import AppKit
#endif
#if canImport(UIKit)
    import UIKit
#endif

/// The plans the dial is checked against: DeepSeek V4.1, Qwen4 and Kimi K3,
/// each priced by the policy of the device it would run on, on an 8 GB
/// iPhone, the iPad mini and Macs of 16 to 128 GB.
enum MemoryDialFixture {
    enum Model: String, CaseIterable { case v41, qwen4, k3 }

    struct Device {
        let name: String
        let ceiling: UInt64
        /// What the device's GPU keeps resident, or nil for no limit.
        let residency: UInt64?
        let isMac: Bool
        let memoryBytes: UInt64
    }

    static let gib: UInt64 = 1 << 30

    static var devices: [Device] {
        [
            Device(
                name: "iphone-8gb", ceiling: StatedDeviceCeiling.iPhone8GBBytes, residency: nil,
                isMac: false, memoryBytes: 8 * gib),
            Device(
                name: "ipad-mini", ceiling: StatedDeviceCeiling.iPadMiniBytes, residency: nil,
                isMac: false, memoryBytes: 12 * gib),
        ]
            + [16, 32, 64, 128].map { size in
                Device(
                    name: "mac-\(size)gb", ceiling: UInt64(size) * gib,
                    residency: UInt64(size) * gib * 3 / 4, isMac: true,
                    memoryBytes: UInt64(size) * gib)
            }
    }

    /// Whether Qwen4's ladder plans on this host. It holds each array to the
    /// GPU's largest buffer, and the iOS Simulator reports one too small for
    /// any rung, so there every Qwen4 plan is empty; the macOS suite checks
    /// Qwen4.
    static var qwen4Plans: Bool {
        guard let plan = try? plan(.qwen4, on: device("mac-32gb")) else { return false }
        return plan.qwen4Plan != nil
    }

    /// The models whose plans this host can make.
    static var models: [Model] {
        Model.allCases.filter { $0 != .qwen4 || qwen4Plans }
    }

    static func device(_ name: String) -> Device {
        devices.first { $0.name == name }!
    }

    static func entry(_ model: Model) -> CatalogEntry {
        switch model {
        case .v41: return CatalogFixtures.deepseekV41Flash
        case .qwen4: return CatalogFixtures.qwen4
        case .k3: return CatalogFixtures.kimiK3
        }
    }

    /// The plan at the model's Minimum on `device`, or at `budget`.
    static func plan(_ model: Model, on device: Device, budget: UInt64? = nil) throws
        -> BudgetPlan
    {
        let base: BudgetPlan
        switch model {
        case .v41:
            let policy =
                device.isMac
                ? DeepSeekV41ProductMemoryBudget.macOSProductPolicy
                : DeepSeekV41ProductMemoryBudget.iOSProductPolicy
            base = BudgetPlan(
                model: .deepseekV41Flash,
                modelName: entry(.v41).descriptor.displayName,
                profile: CatalogFixtures.deepSeekV41Memory(policy: policy),
                budgetBytes: policy.minimumBudgetBytes,
                maximumNewTokens: policy.floorNewTokens,
                deviceCeilingBytes: device.ceiling, residencyCeilingBytes: device.residency,
                readAheadDepth: 1)
        case .qwen4:
            let policy: Qwen4MemoryPolicy =
                device.isMac
                ? .forMac(memoryBytes: device.memoryBytes)
                : (device.name == "ipad-mini" ? .iPadMini : .iPhone8GB)
            let ladder = Qwen4DialLadder(
                census: CatalogFixtures.qwen4PreviewCensus,
                config: try CatalogFixtures.qwen4PreviewConfig(), policy: policy,
                residencyCeilingBytes: device.residency)
            base = BudgetPlan(
                model: .qwen4_35BA3B, modelName: entry(.qwen4).descriptor.displayName,
                profile: .forQwen4(
                    Qwen4DialProfile(ladder: ladder, positions: Qwen4DecodeRunner.defaultNewTokens)),
                budgetBytes: 0, maximumNewTokens: Qwen4DecodeRunner.defaultNewTokens,
                deviceCeilingBytes: device.ceiling, residencyCeilingBytes: device.residency,
                readAheadDepth: 0)
        case .k3:
            let policy =
                device.isMac
                ? K3ProductMemoryBudget.macOSProductPolicy
                : K3ProductMemoryBudget.iOSExperimentalPolicy
            base = BudgetPlan(
                model: .kimiK3, modelName: entry(.k3).descriptor.displayName,
                profile: CatalogFixtures.k3Memory(policy: policy),
                budgetBytes: policy.minimumBudgetBytes,
                maximumNewTokens: policy.defaultNewTokens,
                deviceCeilingBytes: device.ceiling, readAheadDepth: 1)
        }
        return base.with(budgetBytes: budget ?? base.budget(for: .floor))
    }
}

/// The dial's rules, without a screen: the drag gate, the rubber band at the
/// minimum, steps and the preset magnet, the outcome rows of each model,
/// every device policy's presets, the keyboard's steps and the words.
@MainActor
final class MemoryDialTests: XCTestCase {

    // MARK: The drag gate

    func testTheGateDecidesOnTheFirstTenPoints() {
        XCTAssertEqual(DialDragGate.decide(CGSize(width: 6, height: 6)), .undecided)
        XCTAssertEqual(DialDragGate.decide(CGSize(width: 10, height: 0)), .horizontal)
        XCTAssertEqual(DialDragGate.decide(CGSize(width: -9, height: 4.5)), .horizontal)
        XCTAssertEqual(DialDragGate.decide(CGSize(width: 0, height: -10)), .vertical)
        XCTAssertEqual(DialDragGate.decide(CGSize(width: 7, height: 8)), .vertical)
        // A diagonal is not more horizontal than vertical.
        XCTAssertEqual(DialDragGate.decide(CGSize(width: 8, height: 8)), .vertical)
    }

    /// **A vertical scroll that starts on the track does not change the
    /// value.** The audit's fault: a swipe that started on the bar moved the
    /// default from 3.48 GB to 2.90 GB. A swipe up with a sideways wobble is
    /// fed through the tracker the recognizer runs on, and the value the dial
    /// would set is checked after every point.
    func testAVerticalSwipeThatStartsOnTheTrackLeavesTheValue() throws {
        let plan = try MemoryDialFixture.plan(.v41, on: MemoryDialFixture.device("iphone-8gb"))
        let balanced = plan.with(budgetBytes: plan.budget(for: .balanced))
        let scale = MemoryDialScale(
            minimum: plan.profile.refusalThresholdBytes, maximum: plan.deviceCeilingBytes,
            width: 362, endInset: 18)
        let start = CGPoint(x: scale.position(of: balanced.budgetBytes) - 40, y: 26)
        var tracker = DialTouchTracker(start: start)
        var value = balanced.budgetBytes
        for step in 1...40 {
            let point = CGPoint(
                x: start.x + CGFloat(step % 3) * 2 - 2, y: start.y - CGFloat(step) * 9)
            if tracker.move(to: point) == .dragging {
                value = scale.landing(at: point.x, presets: []).bytes
            }
            XCTAssertNotEqual(tracker.phase, .dragging, "a vertical swipe became a drag at \(point)")
        }
        XCTAssertEqual(tracker.phase, .failed)
        XCTAssertEqual(value, balanced.budgetBytes)

        // The same finger moving sideways is a drag, and moves the value.
        var sideways = DialTouchTracker(start: start)
        XCTAssertEqual(sideways.move(to: CGPoint(x: start.x + 5, y: start.y + 1)), .possible)
        XCTAssertEqual(sideways.move(to: CGPoint(x: start.x + 12, y: start.y + 3)), .dragging)
        XCTAssertNotEqual(
            scale.landing(at: start.x + 60, presets: []).bytes, balanced.budgetBytes)
    }

    // MARK: The minimum and the steps

    func testMinimumStopNeverAllowsDraggingLeftOfMinimumPreset() throws {
        for model in MemoryDialFixture.Model.allCases {
            for device in MemoryDialFixture.devices {
                let plan = try MemoryDialFixture.plan(model, on: device)
                let stop = MemoryDialScale.minimumStop(for: plan)
                let floorPreset = plan.budget(for: .floor)
                XCTAssertGreaterThanOrEqual(stop, plan.profile.refusalThresholdBytes)
                if floorPreset <= plan.deviceCeilingBytes {
                    XCTAssertEqual(
                        stop, floorPreset,
                        "\(model) on \(device.name): left stop must equal Minimum preset")
                    let scale = MemoryDialScale(
                        minimum: stop, maximum: plan.deviceCeilingBytes, width: 340, endInset: 18)
                    let leftLanding = scale.landing(at: 0, presets: [floorPreset])
                    XCTAssertEqual(leftLanding.bytes, floorPreset)
                    XCTAssertEqual(leftLanding.preset, floorPreset)
                }
            }
        }
    }

    func testTheMinimumIsAStopWithARubberBand() throws {
        let plan = try MemoryDialFixture.plan(.v41, on: MemoryDialFixture.device("mac-32gb"))
        let minimum = plan.profile.refusalThresholdBytes
        let scale = MemoryDialScale(
            minimum: minimum, maximum: plan.deviceCeilingBytes, width: 340, endInset: 18)
        let stop = scale.position(of: minimum)

        let atStop = scale.landing(at: stop, presets: [])
        XCTAssertEqual(atStop.bytes, minimum)
        XCTAssertEqual(atStop.stop, .minimum)
        XCTAssertEqual(atStop.rubberBand, 0)

        var previous: CGFloat = 0
        for overshoot in [1, 5, 20, 80, 400, 4_000] as [CGFloat] {
            let landing = scale.landing(at: stop - overshoot, presets: [])
            XCTAssertEqual(landing.bytes, minimum, "the value never goes under the minimum")
            XCTAssertEqual(landing.stop, .minimum)
            XCTAssertLessThan(landing.rubberBand, previous, "the band stretches further")
            XCTAssertGreaterThanOrEqual(landing.rubberBand, -MRMotion.dialRubberBand)
            previous = landing.rubberBand
        }
        XCTAssertLessThan(abs(MemoryDialScale.rubberBand(1) - 0.55), 0.05)

        let top = scale.landing(at: scale.position(of: plan.deviceCeilingBytes) + 50, presets: [])
        XCTAssertEqual(top.bytes, plan.deviceCeilingBytes)
        XCTAssertEqual(top.stop, .maximum)
        XCTAssertEqual(top.rubberBand, 0)
    }

    func testTheValueMovesInTenMegabyteStepsAndPresetsPullWithinSixPoints() throws {
        let plan = try MemoryDialFixture.plan(.v41, on: MemoryDialFixture.device("mac-32gb"))
        let minimum = plan.profile.refusalThresholdBytes
        let scale = MemoryDialScale(
            minimum: minimum, maximum: plan.deviceCeilingBytes, width: 340, endInset: 18)
        let balanced = plan.budget(for: .balanced)
        let presets = [minimum, balanced, plan.deviceCeilingBytes]

        for position in stride(from: scale.position(of: minimum) + 1, to: 320, by: 7.3) {
            let landing = scale.landing(at: position, presets: [])
            if landing.stop == nil, landing.bytes != minimum {
                XCTAssertEqual(landing.bytes % MemoryDialScale.step, 0, "\(position)")
            }
        }
        let pulled = scale.landing(at: scale.position(of: balanced) + 5.5, presets: presets)
        XCTAssertEqual(pulled.bytes, balanced)
        XCTAssertEqual(pulled.preset, balanced)
        let free = scale.landing(at: scale.position(of: balanced) + 7, presets: presets)
        XCTAssertNotEqual(free.bytes, balanced)
        XCTAssertNil(free.preset)
    }

    // MARK: Outcomes per model

    func testTheOutcomeRowsOfEachModel() throws {
        let mac = MemoryDialFixture.device("mac-32gb")

        // V4.1: nothing kept at the minimum, every block at Balanced, and
        // on a 128 GB Mac part of the experts at Maximum. No Longest chat.
        let v41 = try MemoryDialFixture.plan(.v41, on: mac)
        XCTAssertEqual(MemoryDialText.keptInMemory(v41), "Nothing")
        XCTAssertEqual(
            MemoryDialText.keptInMemory(v41.with(budgetBytes: v41.budget(for: .balanced))),
            "All 40 layers")
        let big = try MemoryDialFixture.plan(.v41, on: MemoryDialFixture.device("mac-128gb"))
        let most = big.with(budgetBytes: big.budget(for: .generous))
        let kept = try XCTUnwrap(MemoryDialText.keptInMemory(most))
        XCTAssertTrue(
            kept.hasPrefix("All 40 layers and ") && kept.hasSuffix(" percent of experts"), kept)
        XCTAssertEqual(
            MemoryDialText.outcomes(v41).map(\.label), ["Kept in memory", "Read from disk"])
        XCTAssertTrue(try XCTUnwrap(MemoryDialText.readFromDisk(v41)).hasSuffix(" per token"))

        // Qwen4 reports the longest chat its memory holds.
        if MemoryDialFixture.qwen4Plans {
            let qwen4 = try MemoryDialFixture.plan(.qwen4, on: mac)
            let balanced = qwen4.with(budgetBytes: qwen4.budget(for: .balanced))
            XCTAssertEqual(
                MemoryDialText.outcomes(balanced).map(\.label),
                ["Kept in memory", "Read from disk", "Longest chat"])
            let longest = try XCTUnwrap(MemoryDialText.longestChat(balanced))
            XCTAssertTrue(longest.hasSuffix(" tokens"), longest)
        }

        // K3 keeps whole layers of its own count.
        let k3 = try MemoryDialFixture.plan(.k3, on: mac)
        let k3Balanced = k3.with(budgetBytes: k3.budget(for: .balanced))
        let k3Kept = try XCTUnwrap(MemoryDialText.keptInMemory(k3Balanced))
        XCTAssertTrue(
            k3Kept.hasSuffix(" of \(k3.profile.layerCount) layers")
                || k3Kept == "All \(k3.profile.layerCount) layers", k3Kept)
        XCTAssertNil(MemoryDialText.longestChat(k3Balanced))

        // A value out of range has no outcomes: the notice speaks for it.
        XCTAssertTrue(
            MemoryDialText.outcomes(v41.with(budgetBytes: v41.profile.refusalThresholdBytes - 1))
                .isEmpty)
    }

    /// The forms "Kept in memory" may take, and nothing else.
    private func isKeptForm(_ text: String) -> Bool {
        text == "Nothing"
            || text.range(of: #"^\d+ of \d+ layers$"#, options: .regularExpression) != nil
            || text.range(of: #"^All \d+ layers$"#, options: .regularExpression) != nil
            || text.range(
                of: #"^All \d+ layers and \d+ percent of experts$"#, options: .regularExpression)
                != nil
    }

    // MARK: Every device policy

    /// **Every device's presets, by rule.** For each model on an 8 GB
    /// iPhone, the iPad mini and Macs of 16, 32, 64 and 128 GB: the presets
    /// are in order; a preset is disabled exactly when its value is more
    /// than the device offers; a reachable one sits between the minimum and
    /// the top; the outcome rows at each reachable preset take the
    /// glossary's forms; and more memory never keeps fewer layers.
    func testEachDevicePolicysPresets() throws {
        for model in MemoryDialFixture.models {
            for device in MemoryDialFixture.devices {
                let name = "\(model.rawValue) on \(device.name)"
                let plan = try MemoryDialFixture.plan(model, on: device)
                if plan.deviceCannotHostModel { continue }
                let minimum = plan.profile.refusalThresholdBytes
                let values = BudgetPlan.Preset.allCases.map { plan.budget(for: $0) }
                XCTAssertLessThanOrEqual(values[0], values[1], name)
                XCTAssertLessThanOrEqual(values[1], values[2], name)
                XCTAssertNil(plan.presetDeficit(.floor), "\(name): Minimum is always reachable")
                var previousLayers = -1
                for (preset, value) in zip(BudgetPlan.Preset.allCases, values) {
                    let reachable = plan.presetDeficit(preset) == nil
                    XCTAssertEqual(reachable, value <= device.ceiling, "\(name): \(preset)")
                    guard reachable else { continue }
                    XCTAssertGreaterThanOrEqual(value, minimum, "\(name): \(preset)")
                    let candidate = plan.with(budgetBytes: value)
                    XCTAssertTrue(candidate.isRunnable, "\(name): \(preset)")
                    XCTAssertFalse(MemoryDialText.outcomes(candidate).isEmpty, "\(name): \(preset)")
                    let kept = try XCTUnwrap(
                        MemoryDialText.keptInMemory(candidate), "\(name): \(preset)")
                    XCTAssertTrue(isKeptForm(kept), "\(name): \(preset): \(kept)")
                    XCTAssertGreaterThanOrEqual(
                        candidate.pinnedLayerCount, previousLayers, "\(name): \(preset)")
                    previousLayers = candidate.pinnedLayerCount
                    XCTAssertTrue(
                        MemoryDialText.spokenValue(candidate).hasPrefix(
                            MRFormat.spokenSize(value)), name)
                    if model == .qwen4 {
                        XCTAssertNotNil(MemoryDialText.longestChat(candidate), name)
                    } else {
                        XCTAssertNil(MemoryDialText.longestChat(candidate), name)
                    }
                }
            }
        }
    }

    // MARK: Keyboard and VoiceOver steps

    /// Each step keeps something more, and stepping back returns to the
    /// minimum. From the minimum to the top and back on each model.
    func testEachStepKeepsSomethingMore() throws {
        for (model, device) in [
            (MemoryDialFixture.Model.v41, "iphone-8gb"), (.qwen4, "mac-32gb"), (.k3, "mac-64gb"),
        ] where MemoryDialFixture.models.contains(model) {
            let plan = try MemoryDialFixture.plan(model, on: MemoryDialFixture.device(device))
            let minimum = plan.profile.refusalThresholdBytes
            let steps = MemoryDialSteps(
                plan: plan, minimum: minimum, maximum: plan.deviceCeilingBytes)
            var value = minimum
            var visited = [value]
            for _ in 0..<400 where value < plan.deviceCeilingBytes {
                let next = steps.next(after: value)
                XCTAssertGreaterThan(next, value, "\(model)")
                if next < plan.deviceCeilingBytes {
                    let before = plan.with(budgetBytes: value)
                    let after = plan.with(budgetBytes: next)
                    XCTAssertTrue(
                        MemoryDialText.keptInMemory(before) != MemoryDialText.keptInMemory(after)
                            || before.pinsOutputHead != after.pinsOutputHead,
                        "\(model): a step from \(value) to \(next) kept nothing more")
                }
                value = next
                visited.append(value)
            }
            XCTAssertEqual(value, plan.deviceCeilingBytes, "\(model) reaches the top")
            XCTAssertGreaterThan(visited.count, 2, "\(model) has steps between the ends")
            for _ in 0..<400 where value > minimum {
                let previous = steps.previous(before: value)
                XCTAssertLessThan(previous, value, "\(model)")
                value = previous
            }
            XCTAssertEqual(value, minimum, "\(model) returns to the minimum")
            XCTAssertEqual(steps.previous(before: visited[1]), minimum, "\(model)")
        }
    }

    // MARK: Words

    func testTheNoticesSayWhatToDo() throws {
        let plan = try MemoryDialFixture.plan(.v41, on: MemoryDialFixture.device("iphone-8gb"))
        let minimum = plan.profile.refusalThresholdBytes
        let under = plan.with(budgetBytes: minimum - 100_000_000)
        let dial = try XCTUnwrap(MemoryNotice.notice(for: under, placement: .dial, device: "iPhone"))
        XCTAssertEqual(dial.text, "This model needs at least \(MRFormat.size(minimum)).")
        XCTAssertEqual(dial.action, .useMemory(minimum))
        XCTAssertEqual(
            MemoryNotice.notice(for: under, placement: .chat, device: "iPhone")?.text,
            "This chat needs at least \(MRFormat.size(minimum)) of memory.")

        let over = plan.with(budgetBytes: plan.deviceCeilingBytes + 1)
        let high = try XCTUnwrap(MemoryNotice.notice(for: over, placement: .dial, device: "iPhone"))
        XCTAssertEqual(
            high.text, "This iPhone has \(MRFormat.size(plan.deviceCeilingBytes)) available.")
        XCTAssertEqual(high.action, .useMemory(plan.deviceCeilingBytes))
        XCTAssertEqual(MemoryDialText.use(minimum), "Use \(MRFormat.size(minimum))")
        XCTAssertNil(MemoryNotice.notice(for: plan, placement: .dial, device: "iPhone"))

        let small = MemoryDialFixture.Device(
            name: "4gb", ceiling: 4_000_000_000, residency: nil, isMac: false,
            memoryBytes: 4_000_000_000)
        let k3 = try MemoryDialFixture.plan(.k3, on: small)
        let cannot = try XCTUnwrap(MemoryNotice.notice(for: k3, placement: .dial, device: "iPhone"))
        XCTAssertEqual(
            cannot.text,
            "Kimi K3 needs \(MRFormat.size(k3.profile.refusalThresholdBytes)) of memory. "
                + "This iPhone has 4.00 GB.")
        XCTAssertNil(cannot.action)
    }

    /// The voice rules over every word the dial and Chat Settings show.
    func testTheWordsFollowTheVoice() throws {
        let plan = try MemoryDialFixture.plan(.qwen4, on: MemoryDialFixture.device("mac-32gb"))
        var words = [
            MemoryDialText.title, MemoryDialText.keptInMemory, MemoryDialText.readFromDisk,
            MemoryDialText.longestChat, MemoryDialText.readAhead, MemoryDialText.automatic,
            MemoryDialText.availableWhenReplyFinishes, MemoryDialText.of(plan.deviceCeilingBytes),
            MemoryDialText.use(3_410_000_000),
            ChatSettingsText.noChatSelected, ChatSettingsText.noModels,
            ChatSettingsText.chooseModel, ChatSettingsText.loading, ChatSettingsText.replyLength,
            ChatSettingsText.advanced,
            ChatSettingsText.expertReadAhead, ChatSettingsText.expertCacheSize,
            ReplyLengthOptions.rangeHint(ceiling: 12_584),
        ]
        words += BudgetPlan.Preset.allCases.map(MemoryDialText.presetTitle)
        words += ReplyLengthOptions.options(ceiling: 12_584).map(\.title)
        for preset in BudgetPlan.Preset.allCases {
            words += MemoryDialText.outcomes(plan.with(budgetBytes: plan.budget(for: preset)))
                .flatMap { [$0.label, $0.value] }
        }
        words += MemoryPlanText.parts(plan.with(budgetBytes: plan.budget(for: .balanced)))
            .map(\.name)
        let banned = [
            "refus", "will not", "never", "nothing was", "safely", "quietly", "honest",
            "budget", "resident", "pinned", "floor", "generous", "device limit", "ceiling",
            "runner", "runtime", "artifact", "verif",
        ]
        for word in words {
            for ban in banned {
                XCTAssertFalse(word.localizedCaseInsensitiveContains(ban), "\(word) says \(ban)")
            }
            for character in ["\u{2014}", "\u{00B7}", "\u{2022}", "\u{2219}", "\u{22C5}"] {
                XCTAssertFalse(word.contains(character), word)
            }
            XCTAssertNotEqual(word, word.uppercased(), "no capitals: \(word)")
        }
        XCTAssertEqual(
            BudgetPlan.Preset.allCases.map(MemoryDialText.presetTitle),
            ["Minimum", "Balanced", "Maximum"])
        XCTAssertEqual(
            ReplyLengthOptions.options(ceiling: 12_584).map(\.title),
            ["Short (512)", "Medium (2,048)", "Long (8,192)", "Maximum (12,584)"])
        XCTAssertEqual(ReplyLengthOptions.options(ceiling: 2).map(\.title), ["Maximum (2)"])
        XCTAssertEqual(ReplyLengthOptions.custom("4096", ceiling: 12_584), 4_096)
        XCTAssertNil(ReplyLengthOptions.custom("20000", ceiling: 12_584))
        XCTAssertNil(ReplyLengthOptions.custom("0", ceiling: 12_584))
        XCTAssertNil(ReplyLengthOptions.custom("4k", ceiling: 12_584))
        // Qwen4's default is no preset: the menu lists it where it falls.
        XCTAssertEqual(
            ReplyLengthOptions.options(ceiling: 1_048_576, current: 4_096).map(\.tokens),
            [512, 2_048, 4_096, 8_192, 1_048_576])
        XCTAssertEqual(
            ReplyLengthOptions.options(ceiling: 12_584, current: 2_048).count, 4,
            "a preset is not listed twice")
        XCTAssertEqual(ReplyLengthOptions.label(1_048_576, ceiling: 1_048_576), "Maximum")
        XCTAssertEqual(ReplyLengthOptions.label(4_096, ceiling: 1_048_576), "4,096 tokens")
    }

    func testTheModelMenuNamesWhyAModelCannotBeChosen() {
        XCTAssertNil(ChatSettingsText.reason(.available))
        XCTAssertEqual(ChatSettingsText.reason(.notFoundByScan), "Not downloaded")
        XCTAssertEqual(ChatSettingsText.reason(.unverifiedArtifact), "Needs a file check")
        XCTAssertEqual(ChatSettingsText.reason(.runtimeUnavailable), "Not supported yet")
    }

    /// The Memory plan the dial hands to Instruments accounts for the whole
    /// limit, in the names of section 4.2.
    func testTheMemoryPlanAccountsForTheLimit() throws {
        for model in MemoryDialFixture.models {
            let plan = try MemoryDialFixture.plan(model, on: MemoryDialFixture.device("mac-32gb"))
            let balanced = plan.with(budgetBytes: plan.budget(for: .balanced))
            let parts = MemoryPlanText.parts(balanced)
            XCTAssertEqual(parts.map(\.bytes).reduce(0, +), balanced.budgetBytes, "\(model)")
            XCTAssertTrue(
                Set(parts.map(\.name)).isSubset(
                    of: ["Working memory", "Read ahead", "Layers", "Experts", "Free"]))
            if let next = MemoryPlanText.nextStep(plan) {
                XCTAssertTrue(next.contains(" more keeps "), next)
            }
        }
    }
}

// MARK: - Renders

/// The dial and Chat Settings, drawn for review: Minimum, Balanced, Maximum,
/// mid-drag, a disabled preset, out of range and a device that cannot run
/// the model, for V4.1, Qwen4 and K3, in both appearances. The macOS suite
/// draws the Mac's inspector and sheet widths; the iOS suite draws an
/// iPhone, an iPad mini and the iPad's inspector column. Attached and written
/// to `minirun-dial` in the temporary directory.
@MainActor
final class MemoryDialRenderTests: XCTestCase {

    private static var outputDirectory: URL {
        URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-dial", isDirectory: true)
    }

    private func keep(_ png: Data, named name: String) throws {
        let directory = Self.outputDirectory
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("\(name).png")
        try png.write(to: url)
        print("[dial] wrote \(url.path)")
        let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
        attachment.name = "\(name).png"
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    /// The states each model is drawn in, on one device: name, plan, and
    /// the value the thumb is held at.
    private func states(_ model: MemoryDialFixture.Model, on device: MemoryDialFixture.Device)
        throws -> [(String, BudgetPlan, UInt64?)]
    {
        let plan = try MemoryDialFixture.plan(model, on: device)
        let maximum = plan.deviceCeilingBytes
        let balanced = min(plan.budget(for: .balanced), maximum)
        let middle = plan.profile.refusalThresholdBytes / 2 + maximum / 2
        return [
            ("minimum", plan, nil),
            ("balanced", plan.with(budgetBytes: balanced), nil),
            ("maximum", plan.with(budgetBytes: min(plan.budget(for: .generous), maximum)), nil),
            ("drag", plan.with(budgetBytes: balanced), middle),
            (
                "below-minimum",
                plan.with(budgetBytes: plan.profile.refusalThresholdBytes / 10 * 9), nil
            ),
            ("above-available", plan.with(budgetBytes: maximum + 2_000_000_000), nil),
            ("read-only", plan.with(budgetBytes: balanced), nil),
        ]
    }

    private func dial(
        _ plan: BudgetPlan, model: MemoryDialFixture.Model, held: UInt64?, readOnly: Bool
    ) -> some View {
        Form {
            Section {
                MemoryDialView(
                    plan: plan, entry: MemoryDialFixture.entry(model), readOnly: readOnly,
                    heldValue: held, onChange: { _ in })
            }
        }
        .mrGroupedForm()
    }

    /// A plan with a preset the device cannot reach, and one the device
    /// cannot run at all.
    private func edgeStates() throws -> [(String, MemoryDialFixture.Model, BudgetPlan)] {
        var found: [(String, MemoryDialFixture.Model, BudgetPlan)] = []
        search: for model in MemoryDialFixture.Model.allCases {
            for device in MemoryDialFixture.devices {
                let plan = try MemoryDialFixture.plan(model, on: device)
                if !plan.deviceCannotHostModel,
                    BudgetPlan.Preset.allCases.contains(where: { plan.presetDeficit($0) != nil })
                {
                    found.append(("\(model.rawValue)-\(device.name)-disabled-preset", model, plan))
                    break search
                }
            }
        }
        let small = MemoryDialFixture.Device(
            name: "4gb", ceiling: 4_000_000_000, residency: nil, isMac: false,
            memoryBytes: 4_000_000_000)
        found.append(("k3-4gb-cannot-run", .k3, try MemoryDialFixture.plan(.k3, on: small)))
        return found
    }

    #if os(macOS)
        private let widths: [(String, CGFloat)] = [("mac-inspector", 372), ("mac-sheet", 460)]

        func testTheDialDrawsInEveryStateAtMacWidths() throws {
            let device = MemoryDialFixture.device("mac-32gb")
            let edges = try edgeStates()
            for (appearance, scheme) in [("light", ColorScheme.light), ("dark", .dark)] {
                for (place, width) in widths {
                    for model in MemoryDialFixture.models {
                        for (state, plan, held) in try states(model, on: device) {
                            let png = try hosted(
                                dial(
                                    plan, model: model, held: held, readOnly: state == "read-only"),
                                width: width, scheme: scheme)
                            try keep(
                                png, named: "dial-\(model.rawValue)-\(state)-\(place)-\(appearance)")
                        }
                    }
                    for (name, model, plan) in edges {
                        let png = try hosted(
                            dial(plan, model: model, held: nil, readOnly: false),
                            width: width, scheme: scheme)
                        try keep(png, named: "dial-\(name)-\(place)-\(appearance)")
                    }
                }
            }
        }

        /// Chat Settings for a Qwen4 chat and a V4.1 chat, as the sheet and as
        /// the inspector column, and with the chat's memory under the minimum.
        func testChatSettingsDrawsAsTheSheetAndTheInspector() throws {
            let mac = DeviceProfile(
                platform: .macOS, processMemoryBudgetBytes: 34_359_738_368, hasMLXGPU: true,
                hasIncreasedMemoryLimitEntitlement: false)
            for id in [ModelID.qwen4_35BA3B, .deepseekV41Flash] {
                let model = AppModel.preview(
                    userDefaults: UserDefaults(suiteName: "minirun.dial.\(UUID().uuidString)")!,
                    model: id, device: mac, opensAChat: true)
                let conversation = try XCTUnwrap(model.conversations.first)
                for state in ["normal", "below-minimum"] {
                    if state == "below-minimum", let plan = model.budgetPlan(for: conversation) {
                        model.setBudget(
                            plan.profile.refusalThresholdBytes / 10 * 9, in: conversation.id)
                    }
                    for (appearance, scheme) in [("light", ColorScheme.light), ("dark", .dark)] {
                        let inspector = try hosted(
                            ConversationSettingsView(conversationID: conversation.id)
                                .environment(model),
                            width: 372, scheme: scheme)
                        try keep(
                            inspector,
                            named:
                                "chat-settings-\(id.rawValue)-\(state)-mac-inspector-\(appearance)")
                        let sheet = try hosted(
                            NavigationStack {
                                ConversationSettingsView(conversationID: conversation.id)
                                    .toolbar {
                                        ToolbarItem(placement: .confirmationAction) {
                                            Button("Done") {}
                                        }
                                    }
                            }
                            .environment(model),
                            width: 460, scheme: scheme)
                        try keep(
                            sheet,
                            named: "chat-settings-\(id.rawValue)-\(state)-mac-sheet-\(appearance)")
                    }
                }
            }
        }

        /// The Memory plan as Instruments will show it.
        func testTheMemoryPlanDraws() throws {
            let device = MemoryDialFixture.device("mac-128gb")
            for model in MemoryDialFixture.Model.allCases {
                let plan = try MemoryDialFixture.plan(model, on: device)
                let balanced = plan.with(budgetBytes: plan.budget(for: .balanced))
                for (appearance, scheme) in [("light", ColorScheme.light), ("dark", .dark)] {
                    let png = try hosted(
                        Form { Section("Memory plan") { MemoryPlanView(plan: balanced) } }
                            .mrGroupedForm(),
                        width: 372, scheme: scheme)
                    try keep(png, named: "memory-plan-\(model.rawValue)-mac-\(appearance)")
                }
            }
        }

        private final class KeyWindow: NSWindow {
            override var canBecomeKey: Bool { true }
            override var isKeyWindow: Bool { true }
        }

        /// Through an `NSHostingView` in a key window grown to its content,
        /// so forms, menus and switches draw as they do in use.
        private func hosted<Content: View>(
            _ content: Content, width: CGFloat, scheme: ColorScheme
        ) throws -> Data {
            let appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)
            let host = NSHostingView(rootView: content.environment(\.colorScheme, scheme))
            host.appearance = appearance
            host.frame = NSRect(x: 0, y: 0, width: width, height: 800)
            let window = KeyWindow(
                contentRect: host.frame, styleMask: [.borderless], backing: .buffered,
                defer: false)
            window.appearance = appearance
            window.contentView = host
            window.makeKey()
            host.layoutSubtreeIfNeeded()
            RunLoop.main.run(until: Date().addingTimeInterval(0.3))
            if let scroll = Self.firstScrollView(in: host) {
                for _ in 0..<3 {
                    let content = scroll.documentView?.frame.height ?? 800
                    let height = max(200, ceil(content + scroll.contentInsets.top))
                    window.setContentSize(NSSize(width: width, height: height))
                    host.frame = NSRect(x: 0, y: 0, width: width, height: height)
                    host.layoutSubtreeIfNeeded()
                    RunLoop.main.run(until: Date().addingTimeInterval(0.2))
                }
            }
            host.display()
            let size = host.bounds.size
            let rep = try XCTUnwrap(
                NSBitmapImageRep(
                    bitmapDataPlanes: nil, pixelsWide: Int(size.width * 2),
                    pixelsHigh: Int(size.height * 2), bitsPerSample: 8, samplesPerPixel: 4,
                    hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                    bytesPerRow: 0, bitsPerPixel: 0))
            rep.size = size
            host.cacheDisplay(in: host.bounds, to: rep)
            window.contentView = nil
            return try XCTUnwrap(rep.representation(using: .png, properties: [:]))
        }

        private static func firstScrollView(in view: NSView) -> NSScrollView? {
            if let scroll = view as? NSScrollView { return scroll }
            for subview in view.subviews {
                if let found = firstScrollView(in: subview) { return found }
            }
            return nil
        }
    #endif

    #if os(iOS)
        private let widths: [(String, CGFloat)] = [
            ("iphone", 402), ("ipad", 744), ("ipad-inspector", 340),
        ]

        func testTheDialDrawsInEveryStateAtPhoneAndPadWidths() async throws {
            let scene = try XCTUnwrap(
                UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }.first)
            let edges = try edgeStates()
            for (appearance, style) in [("light", UIUserInterfaceStyle.light), ("dark", .dark)] {
                for (place, width) in widths {
                    let device = MemoryDialFixture.device(
                        place == "iphone" ? "iphone-8gb" : "ipad-mini")
                    for model in MemoryDialFixture.models {
                        for (state, plan, held) in try states(model, on: device) {
                            let png = try await hosted(
                                dial(
                                    plan, model: model, held: held, readOnly: state == "read-only"),
                                width: width, style: style, scene: scene)
                            try keep(
                                png, named: "dial-\(model.rawValue)-\(state)-\(place)-\(appearance)")
                        }
                    }
                    for (name, model, plan) in edges {
                        let png = try await hosted(
                            dial(plan, model: model, held: nil, readOnly: false),
                            width: width, style: style, scene: scene)
                        try keep(png, named: "dial-\(name)-\(place)-\(appearance)")
                    }
                }
            }
        }

        /// Chat Settings as the iPhone sheet (inline title, Done) and as the
        /// iPad's inspector column, for a Qwen4 and a V4.1 chat on an 8 GB
        /// iPhone, and with the chat's memory under the minimum.
        func testChatSettingsDrawsAsTheSheetAndTheInspector() async throws {
            let scene = try XCTUnwrap(
                UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }.first)
            for id in [ModelID.qwen4_35BA3B, .deepseekV41Flash] {
                let model = AppModel.preview(
                    userDefaults: UserDefaults(suiteName: "minirun.dial.\(UUID().uuidString)")!,
                    model: id,
                    device: AppModel.reviewDevice(
                        processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes),
                    opensAChat: true)
                let conversation = try XCTUnwrap(model.conversations.first)
                for state in ["normal", "below-minimum"] {
                    if state == "below-minimum", let plan = model.budgetPlan(for: conversation) {
                        model.setBudget(
                            plan.profile.refusalThresholdBytes / 10 * 9, in: conversation.id)
                    }
                    for (appearance, style) in [
                        ("light", UIUserInterfaceStyle.light), ("dark", .dark),
                    ] {
                        let sheet = try await hosted(
                            NavigationStack {
                                ConversationSettingsView(conversationID: conversation.id)
                                    .navigationTitle(ChatSettingsText.title)
                                    .navigationBarTitleDisplayMode(.inline)
                                    .toolbar {
                                        ToolbarItem(placement: .confirmationAction) {
                                            Button("Done") {}
                                        }
                                    }
                            }
                            .environment(model),
                            width: 402, style: style, scene: scene)
                        try keep(
                            sheet,
                            named: "chat-settings-\(id.rawValue)-\(state)-iphone-sheet-\(appearance)")
                        let inspector = try await hosted(
                            ConversationSettingsView(conversationID: conversation.id)
                                .environment(model),
                            width: 340, style: style, scene: scene)
                        try keep(
                            inspector,
                            named:
                                "chat-settings-\(id.rawValue)-\(state)-ipad-inspector-\(appearance)")
                    }
                }
            }
        }

        private func hosted<Content: View>(
            _ content: Content, width: CGFloat, style: UIUserInterfaceStyle, scene: UIWindowScene
        ) async throws -> Data {
            let window = UIWindow(windowScene: scene)
            window.frame = CGRect(x: 0, y: 0, width: width, height: 874)
            window.overrideUserInterfaceStyle = style
            let host = UIHostingController(rootView: content)
            window.rootViewController = host
            window.makeKeyAndVisible()
            try await Task.sleep(for: .milliseconds(500))
            if let scroll = Self.firstScrollView(in: host.view) {
                for _ in 0..<3 {
                    let height =
                        scroll.contentSize.height + scroll.adjustedContentInset.top
                        + scroll.adjustedContentInset.bottom
                    window.frame.size.height = min(2_400, max(300, ceil(height)))
                    window.layoutIfNeeded()
                    try await Task.sleep(for: .milliseconds(250))
                }
                scroll.setContentOffset(
                    CGPoint(x: 0, y: -scroll.adjustedContentInset.top), animated: false)
                try await Task.sleep(for: .milliseconds(200))
            }
            let image = UIGraphicsImageRenderer(bounds: window.bounds).image { _ in
                window.drawHierarchy(in: window.bounds, afterScreenUpdates: true)
            }
            window.isHidden = true
            window.rootViewController = nil
            return try XCTUnwrap(image.pngData())
        }

        private static func firstScrollView(in view: UIView) -> UIScrollView? {
            if let scroll = view as? UIScrollView { return scroll }
            for subview in view.subviews {
                if let found = firstScrollView(in: subview) { return found }
            }
            return nil
        }
    #endif
}

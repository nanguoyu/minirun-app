import Foundation
import MinirunKit
import MinirunRunners
import SwiftUI
import XCTest

@testable import MinirunApp

/// The iPad adaptation's unit checks plus the measured `iPad19,1` policy
/// values: the memory policy's arithmetic, which window gets the inspector,
/// how a reply's progress is reported to the system, when leaving the app
/// stops a reply, and the project keys an iPad build needs.
///
/// The process limit (12.0 GiB) and background GPU capability (`true`) were
/// measured on `iPad19,1` (`24B8156`); `docs/design/ipad-mini.md` lists the
/// remaining decode and throughput device arms.
@MainActor
final class IPadAdaptationTests: XCTestCase {

    // MARK: - Memory policy

    func testTheCeilingIsTheIPhonesEvidencedFractionOfTheProcessLimit() {
        // The iPhone's own pair: 5.8 GB completed against 6.0 GiB reported.
        XCTAssertEqual(
            StatedDeviceCeiling.statedCeiling(forProcessLimit: 6_442_450_944), 5_800_000_000)
        // What a measured limit states: 9 GiB and 12 GiB (1.5x and 2x the
        // phone's 6.0 GiB).
        XCTAssertEqual(
            StatedDeviceCeiling.statedCeiling(forProcessLimit: 9_663_676_416), 8_700_000_000)
        XCTAssertEqual(
            StatedDeviceCeiling.statedCeiling(forProcessLimit: 12_884_901_888), 11_600_000_000)
        // Rounds down, never up, and never exceeds the limit it came from.
        XCTAssertEqual(StatedDeviceCeiling.statedCeiling(forProcessLimit: 1), 0)
        for limit: UInt64 in [1_000_000_000, 7_000_000_000, 16_000_000_000, .max] {
            XCTAssertLessThan(StatedDeviceCeiling.statedCeiling(forProcessLimit: limit), limit)
        }
    }

    /// The two devices the rule was evidenced and measured on come out where
    /// they always did; they are records, not ceilings other devices inherit.
    func testTheTwoMeasuredDevicesAreUnchanged() {
        let pad = IOSMemoryPolicy.iPadMiniA20Pro
        // Measured on iPad19,1 (iPadOS 27.2.1 24B8156):
        // os_proc_available_memory() 12,878,231,928 + phys_footprint 6,669,960.
        XCTAssertEqual(pad.processLimitBytes, 12_878_231_928 + 6_669_960)
        XCTAssertEqual(pad.statedCeilingBytes, 11_600_000_000)
        XCTAssertEqual(IOSMemoryPolicy.iPhone8GB.processLimitBytes, 6_442_450_944)
        XCTAssertEqual(IOSMemoryPolicy.iPhone8GB.statedCeilingBytes, 5_800_000_000)
        for policy in [IOSMemoryPolicy.iPhone8GB, .iPadMiniA20Pro] {
            XCTAssertEqual(policy.k3, K3ProductMemoryBudget.iOSExperimentalPolicy)
            XCTAssertEqual(policy.deepSeekV41, DeepSeekV41ProductMemoryBudget.iOSProductPolicy)
        }
    }

    /// Row 4: a device that reports more gets more, by the same rule; one that
    /// reports less gets less. No device is held to the iPad mini's figure.
    func testADeviceThatReportsMoreGetsMore() {
        var previous: UInt64 = 0
        for gib: UInt64 in [6, 8, 12, 16, 24] {
            let device = IOSMemoryPolicy.device(processLimitBytes: gib << 30)
            XCTAssertGreaterThan(device.statedCeilingBytes, previous, "\(gib) GiB")
            previous = device.statedCeilingBytes
        }
        XCTAssertEqual(
            IOSMemoryPolicy.device(processLimitBytes: 16 << 30).statedCeilingBytes,
            15_466_666_666)
        XCTAssertGreaterThan(
            IOSMemoryPolicy.device(processLimitBytes: 16 << 30).statedCeilingBytes,
            IOSMemoryPolicy.iPadMiniA20Pro.statedCeilingBytes)
    }

    /// Floors are model arithmetic, so every iOS device's are the same, and
    /// both fit under the smallest stated ceiling.
    func testTheFloorsAreTheSameOnEveryIOSDeviceAndFitUnderTheCeiling() {
        let phone = IOSMemoryPolicy.iPhone8GB
        XCTAssertLessThanOrEqual(phone.k3.minimumBudgetBytes, phone.statedCeilingBytes)
        // ADR 0011's arithmetic floor at 128 positions sits inside it too.
        XCTAssertLessThanOrEqual(UInt64(5_711_193_344), phone.statedCeilingBytes)
        XCTAssertLessThanOrEqual(
            phone.deepSeekV41.minimumBudgetBytes, phone.statedCeilingBytes)
        let large = IOSMemoryPolicy.device(processLimitBytes: 24 << 30)
        XCTAssertEqual(large.k3.minimumBudgetBytes, phone.k3.minimumBudgetBytes)
        XCTAssertEqual(large.deepSeekV41.minimumBudgetBytes, phone.deepSeekV41.minimumBudgetBytes)
    }

    /// With the measured 12.0 GiB limit (11.60 GB stated ceiling), V4.1's
    /// smallest pinning budget sits inside the ceiling, and since the iOS
    /// pinned envelope came from the device runs (2026-12-05; 1.6 GB plus
    /// 80 MB a block since it is priced per block) inside the iPhone's
    /// evidenced 5.80 GB too.
    func testTheMeasuredCeilingAdmitsV41PinningOnTheIPadAndTheIPhone() {
        let policy = IOSMemoryPolicy.iPadMiniA20Pro
        let smallestPinning = DeepSeekV41MemoryDialInputs.smallestPinningBudgetBytes(
            policy: policy.deepSeekV41)
        XCTAssertLessThanOrEqual(smallestPinning, policy.statedCeilingBytes)
        XCTAssertLessThanOrEqual(smallestPinning, IOSMemoryPolicy.iPhone8GB.statedCeilingBytes)
    }

    func testTheMacPolicyIsUntouched() {
        XCTAssertEqual(K3ProductMemoryBudget.macOSProductPolicy.minimumBudgetBytes, 8_000_000_000)
        XCTAssertEqual(K3ProductMemoryBudget.iOSExperimentalPolicy.minimumBudgetBytes, 5_800_000_000)
        XCTAssertEqual(
            DeepSeekV41ProductMemoryBudget.macOSProductPolicy.minimumBudgetBytes, 3_410_000_000)
        XCTAssertEqual(
            DeepSeekV41ProductMemoryBudget.iOSProductPolicy.minimumBudgetBytes, 1_900_000_000)
        XCTAssertEqual(
            K3ProductMemoryBudget.policy(processLimitBytes: nil),
            K3ProductMemoryBudget.macOSProductPolicy)
        XCTAssertEqual(
            DeepSeekV41ProductMemoryBudget.policy(processLimitBytes: nil),
            DeepSeekV41ProductMemoryBudget.macOSProductPolicy)
    }

    func testTheDeviceCeilingIsTheSmallerOfTheStatedAndTheReported() {
        let policy = IOSMemoryPolicy.iPadMiniA20Pro
        XCTAssertEqual(
            policy.deviceCeilingBytes(reportedAvailableBytes: 12_878_231_928), 11_600_000_000)
        XCTAssertEqual(
            policy.deviceCeilingBytes(reportedAvailableBytes: 9_000_000_000), 9_000_000_000)
        XCTAssertEqual(
            policy.deviceCeilingBytes(reportedAvailableBytes: 4_000_000_000), 4_000_000_000)
        XCTAssertEqual(policy.deviceCeilingBytes(reportedAvailableBytes: nil), 11_600_000_000)
    }

    /// Every profile with a process limit is resolved by the rule, an iPhone's
    /// as much as an iPad's; one without (a Mac) is left as it is.
    func testEveryProfileWithAProcessLimitIsResolvedByTheRule() {
        let phone = DeviceProfile(
            platform: .iOS, processMemoryBudgetBytes: 6_421_805_312,
            hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
            processLimitBytes: 6_442_450_944)
        XCTAssertEqual(MinirunDeviceProfile.resolve(base: phone).processMemoryBudgetBytes, 5_800_000_000)

        let mac = DeviceProfile(
            platform: .macOS, processMemoryBudgetBytes: 34_359_738_368,
            hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: false)
        XCTAssertEqual(MinirunDeviceProfile.resolve(base: mac), mac)

        let pad = DeviceProfile(
            platform: .iOS, processMemoryBudgetBytes: 12_878_231_928,
            hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
            processLimitBytes: 12_884_901_888)
        let resolved = MinirunDeviceProfile.resolve(base: pad)
        XCTAssertEqual(resolved.processMemoryBudgetBytes, 11_600_000_000)
        XCTAssertEqual(resolved.platform, .iOS)
        XCTAssertTrue(resolved.hasMLXGPU)
        XCTAssertTrue(resolved.hasIncreasedMemoryLimitEntitlement)
        XCTAssertEqual(resolved.processLimitBytes, 12_884_901_888)

        let pressuredPad = DeviceProfile(
            platform: .iOS, processMemoryBudgetBytes: 9_500_000_000,
            hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
            processLimitBytes: 12_884_901_888)
        XCTAssertEqual(
            MinirunDeviceProfile.resolve(base: pressuredPad).processMemoryBudgetBytes,
            9_500_000_000)

        let largePad = DeviceProfile(
            platform: .iOS, processMemoryBudgetBytes: 17_000_000_000,
            hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
            processLimitBytes: 17_179_869_184)
        XCTAssertEqual(
            MinirunDeviceProfile.resolve(base: largePad).processMemoryBudgetBytes,
            15_466_666_666)
    }

    /// Row 13: an iPhone or iPad app running on a Mac reports the pad idiom
    /// and, because the system enforces no process limit on it, no limit. It
    /// plans as the Mac it runs on: its memory, and the Mac's policies.
    func testAnIOSAppOnAMacPlansAsTheMacItRunsOn() {
        let onMac = DeviceProfile(
            platform: .iOS, processMemoryBudgetBytes: 549_755_813_888,
            hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
            processLimitBytes: nil)
        let resolved = MinirunDeviceProfile.resolve(base: onMac)
        XCTAssertEqual(resolved.processMemoryBudgetBytes, 549_755_813_888)
        XCTAssertEqual(
            K3ProductMemoryBudget.policy(processLimitBytes: resolved.processLimitBytes),
            K3ProductMemoryBudget.macOSProductPolicy)
        XCTAssertEqual(
            DeepSeekV41ProductMemoryBudget.policy(processLimitBytes: resolved.processLimitBytes),
            DeepSeekV41ProductMemoryBudget.macOSProductPolicy)
        XCTAssertEqual(Qwen4MemoryPolicy.forDevice(onMac), .forMac(memoryBytes: 549_755_813_888))
        // A large budget it states is planned, not refused as above a phone's.
        let model = AppModel.freshForTests(installedModels: [.deepseekV41Flash], device: resolved)
        let id = model.newConversation(modelID: .deepseekV41Flash)
        XCTAssertNotNil(id)
        if let id {
            model.setBudget(100_000_000_000, in: id)
            let plan = model.conversation(id).flatMap { model.budgetPlan(for: $0) }
            XCTAssertEqual(plan?.deviceCeilingBytes, 549_755_813_888)
            XCTAssertNil(plan?.refusal)
        }
    }

    /// The same profile, end to end: K3 is admitted on the iPad at its floor,
    /// and a budget above the stated ceiling is refused by name rather than
    /// run or clamped.
    func testAnIPadPlanRefusesABudgetAboveTheStatedCeiling() throws {
        let pad = MinirunDeviceProfile.resolve(
            base: DeviceProfile(
                platform: .iOS, processMemoryBudgetBytes: 12_878_231_928,
                hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
                processLimitBytes: 12_884_901_888))
        let model = AppModel.freshForTests(installedModels: [.kimiK3], device: pad)
        let id = try XCTUnwrap(model.newConversation(modelID: .kimiK3))
        model.setBudget(12_000_000_000, in: id)
        let plan = try XCTUnwrap(model.conversation(id).flatMap { model.budgetPlan(for: $0) })
        XCTAssertEqual(plan.deviceCeilingBytes, 11_600_000_000)
        guard case .aboveDeviceCeiling(let ceiling, let stated)? = plan.refusal else {
            return XCTFail("expected a refusal above the device ceiling, got \(String(describing: plan.refusal))")
        }
        XCTAssertEqual(ceiling, 11_600_000_000)
        XCTAssertEqual(stated, 12_000_000_000)
    }

    /// A larger device's own ceiling admits what the iPad mini's refuses, and
    /// still refuses by name what lies above its own.
    func testALargerDeviceAdmitsMoreAndStillRefusesAboveItsOwnCeiling() throws {
        let large = MinirunDeviceProfile.resolve(
            base: DeviceProfile(
                platform: .iOS, processMemoryBudgetBytes: 17_000_000_000,
                hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
                processLimitBytes: 17_179_869_184))
        let model = AppModel.freshForTests(installedModels: [.kimiK3], device: large)
        let id = try XCTUnwrap(model.newConversation(modelID: .kimiK3))
        model.setBudget(12_000_000_000, in: id)
        let admitted = try XCTUnwrap(model.conversation(id).flatMap { model.budgetPlan(for: $0) })
        XCTAssertEqual(admitted.deviceCeilingBytes, 15_466_666_666)
        XCTAssertNil(admitted.refusal)

        model.setBudget(16_000_000_000, in: id)
        let refused = try XCTUnwrap(model.conversation(id).flatMap { model.budgetPlan(for: $0) })
        guard case .aboveDeviceCeiling(let ceiling, let stated)? = refused.refusal else {
            return XCTFail("expected a refusal above the device ceiling, got \(String(describing: refused.refusal))")
        }
        XCTAssertEqual(ceiling, 15_466_666_666)
        XCTAssertEqual(stated, 16_000_000_000)
    }

    // MARK: - Layout

    func testTheInspectorSitsBesideTheTranscriptOnlyInAWideRegularWindow() {
        // iPad mini (A17 Pro) portrait, 744 points.
        XCTAssertEqual(
            ConversationPanelPresentation.resolve(horizontalSizeClass: .regular, windowWidth: 744),
            .sheets)
        // iPad mini (A17 Pro) landscape, 1133 points.
        XCTAssertEqual(
            ConversationPanelPresentation.resolve(horizontalSizeClass: .regular, windowWidth: 1133),
            .sideBySide)
        // A compact window is a phone layout at any width, and so is an
        // unknown size class.
        XCTAssertEqual(
            ConversationPanelPresentation.resolve(horizontalSizeClass: .compact, windowWidth: 1400),
            .sheets)
        XCTAssertEqual(
            ConversationPanelPresentation.resolve(horizontalSizeClass: nil, windowWidth: 1400),
            .sheets)
        // A regular-width window resized narrower than three columns.
        XCTAssertEqual(
            ConversationPanelPresentation.resolve(horizontalSizeClass: .regular, windowWidth: 900),
            .sheets)
    }

    func testTheInspectorStartsAtOneThousandPoints() {
        let threshold = IPadWorkspaceLayout.sideBySideMinimumWindowWidth
        XCTAssertEqual(threshold, 1_000)
        XCTAssertEqual(
            ConversationPanelPresentation.resolve(
                horizontalSizeClass: .regular, windowWidth: threshold),
            .sideBySide)
        XCTAssertEqual(
            ConversationPanelPresentation.resolve(
                horizontalSizeClass: .regular, windowWidth: threshold - 1),
            .sheets)
        XCTAssertLessThanOrEqual(
            IPadWorkspaceLayout.inspectorMinimumWidth, IPadWorkspaceLayout.inspectorIdealWidth)
        XCTAssertLessThanOrEqual(
            IPadWorkspaceLayout.inspectorIdealWidth, IPadWorkspaceLayout.inspectorMaximumWidth)
    }

    func testTheDefaultEnvironmentIsThePhonesSheets() {
        XCTAssertEqual(EnvironmentValues().conversationPanelPresentation, .sheets)
    }

    func testTheConversationAndRootWireThePresentation() throws {
        let conversation = try projectFile("Sources/Screens/ConversationView.swift")
        let root = try projectFile("Sources/Screens/RootView.swift")
        let app = try projectFile("Sources/MinirunApp.swift")

        // The inspector hangs off the regular-width detail column, never off
        // the conversation itself: that view is also the phone's pushed page,
        // where a closed inspector put its "Chat settings" title on the chat
        // and could leave the page with only a back button (0.7, iPhone 16 Pro).
        XCTAssertTrue(root.contains(".inspector(isPresented: inspectorPresented)"))
        XCTAssertFalse(conversation.contains(".inspector("))
        XCTAssertFalse(
            try projectFile("Sources/Screens/ConversationSettingsView.swift")
                .contains(".navigationTitle("),
            "the panel view fills the inspector column; only the phone's sheet names it")
        // Instruments in the bar on iOS; the inspector toggle beside it only
        // where there is an inspector to show. The Mac's window toolbar takes
        // both from `MacChatDetail` alone (ConversationInspectorLayoutTests).
        XCTAssertTrue(conversation.contains("if isSideBySide { inspectorToggle }"))
        XCTAssertTrue(conversation.contains("isSideBySide"))
        XCTAssertTrue(conversation.contains("MRLayout.chatColumnMaxWidth"))
        XCTAssertTrue(root.contains("\\.conversationPanelPresentation"))
        XCTAssertTrue(root.contains(".onGeometryChange(for: CGFloat.self)"))
        XCTAssertTrue(root.contains("guard model.persistsDefaults, model.launchRefusal == nil"))
        XCTAssertTrue(app.contains(".commands { MinirunCommands(model: model) }"))
    }

    func testDeviceCapabilityProbeCapturesMachineAndMemory() {
        let report = DeviceCapabilityProbe.capture()
        XCTAssertFalse(report.machineIdentifier.isEmpty)
        XCTAssertFalse(report.osVersion.isEmpty)
        XCTAssertGreaterThan(report.physicalMemoryBytes, 0)
        #if os(macOS)
            XCTAssertEqual(report.deviceClass, "Mac")
            XCTAssertNil(report.osProcAvailableMemoryBytes)
            XCTAssertFalse(report.supportsBackgroundGPU)
            XCTAssertNil(report.processLimitBytes)
            XCTAssertNil(report.statedDeviceCeilingBytes)
        #endif
        XCTAssertEqual(
            report.processLimitBytes == nil, StatedDeviceCeiling.runningProcessLimitBytes == nil)
        XCTAssertEqual(report.processLimitBytes == nil, report.statedDeviceCeilingBytes == nil)
    }

    #if DEBUG
        func testPreviewModelPreservesItsArtifactAcrossActiveSceneRefresh() async throws {
            let model = AppModel.preview()
            XCTAssertEqual(model.modelAvailability(for: .kimiK3), .available)

            model.transitionScene(to: .active)
            for _ in 0..<200 where model.installed.scanCount == 0 || model.installed.isScanning {
                try await Task.sleep(for: .milliseconds(5))
            }

            XCTAssertEqual(model.modelAvailability(for: .kimiK3), .available)
        }

        func testVisualReviewStartOverrideSupportsChatsModelsAndSettings() {
            let modelsLaunch = AppModel.visualReviewPreview(
                arguments: ["Minirun", "-MinirunReviewPreview", "YES", "-MinirunStart", "Models"])
            XCTAssertTrue(modelsLaunch.isSettingsPresented)
            XCTAssertEqual(modelsLaunch.settingsNavigationPath, [.models])

            let storageLaunch = AppModel.visualReviewPreview(
                arguments: ["Minirun", "-MinirunReviewPreview", "YES", "-MinirunStart", "Storage"])
            XCTAssertTrue(storageLaunch.isSettingsPresented)
            XCTAssertEqual(storageLaunch.settingsNavigationPath, [.storage])

            let chatsLaunch = AppModel.visualReviewPreview(
                arguments: ["Minirun", "-MinirunReviewPreview", "YES", "-MinirunStart", "Chats"])
            XCTAssertEqual(chatsLaunch.destination, .chats)
            XCTAssertFalse(chatsLaunch.isSettingsPresented)
        }
    #endif

    // MARK: - Background continuation

    func testReplyProgressCountsLayersSoThePromptIsNotAStall() {
        let prefill = ReplyContinuationProgress(
            maximumNewTokens: 64, tokensCompleted: 0, passLayers: (10, 61))
        XCTAssertEqual(prefill.totalUnits, 64 * 61)
        XCTAssertEqual(prefill.completedUnits, 10)
        XCTAssertEqual(prefill.subtitle, "Reading")

        let decoding = ReplyContinuationProgress(
            maximumNewTokens: 64, tokensCompleted: 3, passLayers: (5, 61))
        XCTAssertEqual(decoding.completedUnits, 3 * 61 + 5)
        XCTAssertEqual(decoding.subtitle, "Writing")

        let done = ReplyContinuationProgress(
            maximumNewTokens: 2, tokensCompleted: 2, passLayers: (61, 61))
        XCTAssertEqual(done.completedUnits, done.totalUnits)

        let unknownLadder = ReplyContinuationProgress(
            maximumNewTokens: 4, tokensCompleted: 1, passLayers: nil)
        XCTAssertEqual(unknownLadder.totalUnits, 4)
        XCTAssertEqual(unknownLadder.completedUnits, 1)

        let nonsense = ReplyContinuationProgress(
            maximumNewTokens: 0, tokensCompleted: -3, passLayers: (-1, 0))
        XCTAssertEqual(nonsense.totalUnits, 1)
        XCTAssertEqual(nonsense.completedUnits, 0)
    }

    func testLeavingTheAppStopsAReplyUnlessTheSystemContinuesIt() {
        XCTAssertTrue(
            ReplyBackgroundPolicy.stopsReplyOnLeavingForeground(
                replyIsRunning: true, continuationIsRunning: false))
        XCTAssertFalse(
            ReplyBackgroundPolicy.stopsReplyOnLeavingForeground(
                replyIsRunning: true, continuationIsRunning: true))
        XCTAssertFalse(
            ReplyBackgroundPolicy.stopsReplyOnLeavingForeground(
                replyIsRunning: false, continuationIsRunning: false))
    }

    func testAReplyTheSystemContinuesKeepsRunningAfterTheAppLeaves() async throws {
        let model = AppModel.freshForTests()
        let continuation = RecordingReplyContinuation(accepts: true)
        model.replyContinuation = continuation
        model.transitionScene(to: .active)
        let id = try XCTUnwrap(model.newConversation())

        model.send("keep going while I look at something else", in: id)
        XCTAssertTrue(model.run.isRunning)
        XCTAssertEqual(continuation.beganTitles, [model.conversation(id)?.title ?? "Chat"])

        model.transitionScene(to: .inactive)
        model.transitionScene(to: .background)
        XCTAssertFalse(model.run.isStopping, "the continuation owns the reply now")

        // The operator's own Stop still stops it, and the continuation ends.
        model.stopTurn()
        for _ in 0..<400 where model.hasActiveRun {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(model.hasActiveRun)
        // `[false]` for a stopped reply; a runner fast enough to finish first
        // would end it `[true]`. Either way it ends exactly once.
        XCTAssertEqual(continuation.endings.count, 1)
        XCTAssertFalse(continuation.isRunning)
    }

    func testExpirationAsksForTheSameSafeStop() async throws {
        let model = AppModel.freshForTests()
        let continuation = RecordingReplyContinuation(accepts: true)
        model.replyContinuation = continuation
        model.transitionScene(to: .active)
        let id = try XCTUnwrap(model.newConversation())
        model.send("expire me", in: id)
        model.transitionScene(to: .background)
        XCTAssertTrue(model.run.isRunning)

        continuation.expire()

        XCTAssertTrue(
            model.run.isStopping || !model.run.isRunning,
            "a very fast runner may already have reached its safe cancellation boundary")
        for _ in 0..<400 where model.hasActiveRun {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertEqual(model.conversation(id)?.messages.last?.failure, .stopped)
    }

    func testADeclinedContinuationLeavesTheOldStopInPlace() async throws {
        let model = AppModel.freshForTests()
        let continuation = RecordingReplyContinuation(accepts: false)
        model.replyContinuation = continuation
        model.transitionScene(to: .active)
        let id = try XCTUnwrap(model.newConversation())
        model.send("stop on leaving", in: id)
        XCTAssertEqual(continuation.beganTitles.count, 1)

        model.transitionScene(to: .background)

        XCTAssertTrue(model.run.isStopping || !model.run.isRunning)
        for _ in 0..<400 where model.hasActiveRun {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertEqual(model.conversation(id)?.messages.last?.failure, .stopped)
        XCTAssertTrue(continuation.endings.isEmpty)
    }

    // MARK: - Project

    func testTheIOSTargetIsUniversalAndRotatesFreelyOnIPad() throws {
        let project = try projectFile("project.yml")
        let plist = try projectFile("Info-iOS.plist")
        let entitlements = try projectFile("Minirun-iOS.entitlements")

        XCTAssertTrue(project.contains(#"TARGETED_DEVICE_FAMILY: "1,2""#))
        XCTAssertFalse(project.contains(#"TARGETED_DEVICE_FAMILY: "1""#))

        let ipadOrientations = try XCTUnwrap(
            plist.components(separatedBy: "<key>UISupportedInterfaceOrientations~ipad</key>")
                .dropFirst().first?.components(separatedBy: "</array>").first)
        for orientation in [
            "UIInterfaceOrientationPortrait", "UIInterfaceOrientationPortraitUpsideDown",
            "UIInterfaceOrientationLandscapeLeft", "UIInterfaceOrientationLandscapeRight",
        ] {
            XCTAssertTrue(ipadOrientations.contains("<string>\(orientation)</string>"))
        }
        XCTAssertFalse(plist.contains("UIRequiresFullScreen"))
        XCTAssertFalse(project.contains("UIRequiresFullScreen:"))
        XCTAssertTrue(plist.contains("<key>UIApplicationSupportsMultipleScenes</key>\n\t\t<false/>"))
        XCTAssertTrue(plist.contains("<string>wang.wangdongdong.minirun.reply.*</string>"))
        XCTAssertTrue(project.contains("- wang.wangdongdong.minirun.reply.*"))
        XCTAssertTrue(
            entitlements.contains(
                "<key>com.apple.developer.background-tasks.continued-processing.gpu</key>"))
        XCTAssertTrue(
            project.contains("com.apple.developer.background-tasks.continued-processing.gpu: true"))
    }

    #if os(iOS)
        func testTheReplyIdentifierSitsUnderThePermittedWildcard() throws {
            guard #available(iOS 26.0, *) else { throw XCTSkip("continued processing is iOS 26+") }
            XCTAssertEqual(
                ContinuedProcessingReplyWork.permittedIdentifier,
                "wang.wangdongdong.minirun.reply.*")
            XCTAssertTrue(
                ContinuedProcessingReplyWork.identifierPrefix.hasPrefix(
                    try XCTUnwrap(Bundle.main.bundleIdentifier)))
        }
    #endif

    private func projectFile(_ relativePath: String) throws -> String {
        let projectRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        return try String(
            contentsOf: projectRoot.appendingPathComponent(relativePath), encoding: .utf8)
    }
}

/// Stands in for the system's continued-processing scheduler.
@MainActor
private final class RecordingReplyContinuation: ReplyBackgroundContinuation {
    let accepts: Bool
    private(set) var isRunning = false
    private(set) var beganTitles: [String] = []
    private(set) var endings: [Bool] = []
    private var onExpiration: (@MainActor () -> Void)?

    init(accepts: Bool) { self.accepts = accepts }

    @discardableResult
    func begin(
        title: String, progress: ReplyContinuationProgress,
        onExpiration: @escaping @MainActor () -> Void
    ) -> Bool {
        beganTitles.append(title)
        guard accepts else { return false }
        isRunning = true
        self.onExpiration = onExpiration
        return true
    }

    func update(_ progress: ReplyContinuationProgress) {}

    func end(success: Bool) {
        guard isRunning else { return }
        endings.append(success)
        isRunning = false
        onExpiration = nil
    }

    /// What the system does when its time is up: call the handler, then end.
    func expire() {
        let handler = onExpiration
        onExpiration = nil
        isRunning = false
        handler?()
    }
}

@MainActor
private final class RecordingAppProcessLifecycle: AppProcessLifecycle {
    private(set) var workActivityTransitions: [Bool] = []
    private(set) var idleTimerTransitions: [Bool] = []
    private(set) var backgroundDrainBeginCount = 0
    private(set) var backgroundDrainEndCount = 0
    private var currentWorkActive = false
    private var currentIdleTimerDisabled = false
    private var pendingExpiration: (@MainActor () -> Void)?

    var isWorkActivityActive: Bool { currentWorkActive }
    var isIdleTimerDisabled: Bool { currentIdleTimerDisabled }

    func setWorkActivityActive(_ active: Bool) {
        guard active != currentWorkActive else { return }
        currentWorkActive = active
        workActivityTransitions.append(active)
    }

    func setIdleTimerDisabled(_ disabled: Bool) {
        guard disabled != currentIdleTimerDisabled else { return }
        currentIdleTimerDisabled = disabled
        idleTimerTransitions.append(disabled)
    }

    func beginBackgroundDrainTask(
        name: String,
        onExpiration: @escaping @MainActor () -> Void
    ) -> (@MainActor () -> Void)? {
        backgroundDrainBeginCount += 1
        pendingExpiration = onExpiration
        var ended = false
        return { [weak self] in
            guard !ended else { return }
            ended = true
            self?.pendingExpiration = nil
            self?.backgroundDrainEndCount += 1
        }
    }

    func expireBackgroundDrain() {
        let handler = pendingExpiration
        pendingExpiration = nil
        handler?()
    }
}

extension IPadAdaptationTests {
    func testAppEntitlementStampsIOSProfilesAndKeepsResolvePure() {
        let rawIOS = DeviceProfile(
            platform: .iOS, processMemoryBudgetBytes: 12_878_231_928,
            hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: false,
            processLimitBytes: 12_884_901_888)
        // `resolve(base:)` stays pure and preserves whatever entitlement flag it was given.
        XCTAssertFalse(MinirunDeviceProfile.resolve(base: rawIOS).hasIncreasedMemoryLimitEntitlement)

        let entitledIOS = MinirunDeviceProfile.resolve(
            base: MinirunDeviceProfile.withAppEntitlement(rawIOS, granted: true))
        XCTAssertTrue(entitledIOS.hasIncreasedMemoryLimitEntitlement)
        XCTAssertEqual(entitledIOS.processMemoryBudgetBytes, 11_600_000_000)

        let rawMac = DeviceProfile(
            platform: .macOS, processMemoryBudgetBytes: 34_359_738_368,
            hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: false)
        XCTAssertFalse(
            MinirunDeviceProfile.withAppEntitlement(rawMac, granted: true)
                .hasIncreasedMemoryLimitEntitlement)
    }

    func testTransitionToActiveRefreshesDeviceProfile() {
        var currentAvailable: UInt64 = 10_000_000_000
        let defaults = UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!
        let storage = StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
        let model = AppModel(
            entries: CatalogFixtures.all,
            store: .ephemeral(),
            userDefaults: defaults,
            persistsDefaults: false,
            storage: storage,
            downloadServices: .unavailable("test"),
            deviceProfileProvider: {
                MinirunDeviceProfile.resolve(
                    base: DeviceProfile(
                        platform: .iOS,
                        processMemoryBudgetBytes: currentAvailable,
                        hasMLXGPU: true,
                        hasIncreasedMemoryLimitEntitlement: true,
                        processLimitBytes: 12_884_901_888))
            },
            startDiscovery: false)
        XCTAssertEqual(model.device.processMemoryBudgetBytes, 10_000_000_000)

        currentAvailable = 8_500_000_000
        model.transitionScene(to: .active)
        XCTAssertEqual(model.device.processMemoryBudgetBytes, 8_500_000_000)
    }

    func testProcessLifecycleGuardsWorkActivityIdleTimerAndBackgroundDrain() async throws {
        let model = AppModel.freshForTests()
        let lifecycle = RecordingAppProcessLifecycle()
        model.processLifecycle = lifecycle
        model.transitionScene(to: .active)
        let id = try XCTUnwrap(model.newConversation())

        XCTAssertFalse(lifecycle.isWorkActivityActive)
        XCTAssertFalse(lifecycle.isIdleTimerDisabled)

        model.send("hold activity and idle timer during foreground turn", in: id)
        XCTAssertTrue(model.run.isRunning)
        XCTAssertTrue(lifecycle.isWorkActivityActive)
        XCTAssertTrue(lifecycle.isIdleTimerDisabled)

        // Leaving foreground without background GPU continuation restores idle timer,
        // begins a background drain task, stops the turn, and ends the drain on completion.
        model.transitionScene(to: .background)
        XCTAssertFalse(lifecycle.isIdleTimerDisabled)
        XCTAssertEqual(lifecycle.backgroundDrainBeginCount, 1)

        for _ in 0..<400 where model.hasActiveRun {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(model.hasActiveRun)
        XCTAssertFalse(lifecycle.isWorkActivityActive)
        XCTAssertFalse(lifecycle.isIdleTimerDisabled)
        XCTAssertEqual(lifecycle.backgroundDrainEndCount, 1)
    }

    func testMemoryPressureCleansIdleStateOnlyAndNeverMidTurn() async throws {
        let model = AppModel.freshForTests()
        var cleanupCalls = 0
        model.memoryPressureCleanup = { cleanupCalls += 1 }
        model.transitionScene(to: .active)

        // Idle: memory pressure triggers cleanup.
        model.handleMemoryPressure()
        XCTAssertEqual(cleanupCalls, 1)

        // Mid-turn: memory pressure must NOT drop state or clear cache.
        let id = try XCTUnwrap(model.newConversation())
        model.send("do not clean mid-turn", in: id)
        XCTAssertTrue(model.run.isRunning)
        model.handleMemoryPressure()
        XCTAssertEqual(cleanupCalls, 1)

        model.stopTurn()
        for _ in 0..<400 where model.hasActiveRun {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(model.hasActiveRun)

        // Idle again after turn finishes: cleanup runs.
        model.handleMemoryPressure()
        XCTAssertEqual(cleanupCalls, 2)
    }

    /// P1-3: While a foreground file verification pass is in flight, the idle
    /// timer stays disabled so iPadOS does not auto-lock the screen mid-check.
    func testIdleTimerStaysDisabledDuringForegroundVerification() async throws {
        let scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-idle-verify-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let artifactDir = scratch.appendingPathComponent("k3-copy", isDirectory: true)
        try FileManager.default.createDirectory(at: artifactDir, withIntermediateDirectories: true)
        try Data(
            """
            {"format":"quantized_tile_container","source_repo":"moonshotai/Kimi-K3",
             "source_revision":"9f62e4e9fffbd0a83ddd60e1c209d828994b3569",
             "files":372,"bytes":1559976181760}
            """.utf8
        ).write(to: artifactDir.appendingPathComponent("index.json"))

        let storage = StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
        var gateContinuation: CheckedContinuation<Void, Never>?
        let installed = InstalledModels(
            storage: storage, catalog: ModelCatalog.bundled,
            ledger: InMemoryVerificationLedger(),
            verificationOperation: { artifact, _, _, _, _ in
                await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                    gateContinuation = continuation
                }
                return VerificationReport(
                    job: DownloadJobID(), model: artifact.model ?? .kimiK3,
                    depth: .digestEverything, checkedAt: Date(),
                    ok: ["index.json"], missing: [], wrongSize: [], wrongDigest: [],
                    unreadable: [:], extraneous: [])
            })
        installed.addLocation(scratch)
        for _ in 0..<400 where installed.isScanning || installed.scanCount == 0 {
            try await Task.sleep(for: .milliseconds(5))
        }
        let copy = try XCTUnwrap(installed.preferredArtifact(for: .kimiK3))

        let model = AppModel(
            entries: CatalogFixtures.all,
            catalogSnapshot: CatalogFixtures.snapshot,
            store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false,
            storage: storage,
            downloadServices: .unavailable("test"),
            installed: installed,
            startDiscovery: false)
        let lifecycle = RecordingAppProcessLifecycle()
        model.processLifecycle = lifecycle
        model.transitionScene(to: .active)
        XCTAssertFalse(lifecycle.isIdleTimerDisabled)

        let task = Task { await installed.verify(copy, .full) }
        for _ in 0..<400 where gateContinuation == nil {
            try await Task.sleep(for: .milliseconds(5))
        }
        XCTAssertTrue(lifecycle.isWorkActivityActive)
        XCTAssertTrue(
            lifecycle.isIdleTimerDisabled,
            "idle timer must stay disabled while verification runs in the foreground")

        model.transitionScene(to: .inactive)
        XCTAssertFalse(lifecycle.isIdleTimerDisabled)
        model.transitionScene(to: .active)
        XCTAssertTrue(lifecycle.isIdleTimerDisabled)

        gateContinuation?.resume()
        await task.value
        XCTAssertFalse(lifecycle.isIdleTimerDisabled)
    }
}

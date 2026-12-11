#if os(macOS)
    import Darwin
    import AppKit
    import Foundation
    import MinirunKit
    import MinirunRunners
    import ModelAdapters
    import StorageCore
    import SwiftUI
    import XCTest
    import iOSBench

    @testable import MinirunApp

    /// The path a person takes with Qwen4 35B-A3B, on the App's own objects and
    /// the real publication: the live Hub, the App's `DownloadManager` into a
    /// folder, its verification and the evidence it hands the ledger, the
    /// runtime authority a run requires, a chat at the new-chat default, two
    /// turns, a relaunch and a third turn.
    ///
    /// Skipped unless `MINIRUN_QWEN4_E2E=1`. `MINIRUN_QWEN4_E2E_DIR` is the
    /// folder a person would pick: the copy lands in its
    /// `Qwen4-35B-A3B-oQ4e-mtp-minirun` subfolder, 34.4 GB. The App's state
    /// (defaults, download jobs, chats, run traces) lives in
    /// `MINIRUN_QWEN4_E2E_STATE`, by default `app-state` beside that folder, so
    /// a second run resumes the download, or finds the copy verified, instead
    /// of fetching it again. Nothing is sent to the Hub but the public
    /// repository's id; no token is used.
    ///
    /// `MINIRUN_QWEN4_E2E_BUDGET` sets the chat's budget before each turn:
    /// `balanced` (default, the new-chat default and its checks), `floor`
    /// (the dial's Floor preset for the conversation so far, raised to what
    /// a refused prompt needs, as Chat settings offers) or
    /// `floor-streams` (Floor plus what the plan's widest head window and
    /// read-ahead add, so the floor rung runs with them).
    ///
    ///     TEST_RUNNER_MINIRUN_QWEN4_E2E=1 TEST_RUNNER_MINIRUN_QWEN4_E2E_DIR=<folder> \
    ///         xcodebuild test -project Apps/Minirun/Minirun.xcodeproj -scheme Minirun-macOS \
    ///         -destination 'platform=macOS' CODE_SIGNING_ALLOWED=NO \
    ///         -only-testing:MinirunTests/Qwen4EndToEndTests
    ///
    /// Unsigned, as a machine without a signing identity builds it: a signed
    /// test host is sandboxed and may not open a folder no picker granted.
    @MainActor
    final class Qwen4EndToEndTests: XCTestCase {

        /// The defaults domain the test's App instances share: a relaunch reads
        /// what the previous instance wrote, as the App reads its own.
        static let suiteName = "minirun.e2e.qwen4"

        /// The standing prompt's reply, as the publisher's code gives it
        /// (`docs/experiments/data/2026-12-05-qwen4-continued-chat/`, A, turn
        /// 0): 37 ids, ending at `<|im_end|>`.
        static let referenceReply = [
            760, 6511, 314, 33741, 369, 2972, 34369, 14517, 332, 318, 54, 3472, 303, 5753, 553,
            1049, 369, 1048, 279, 3046, 579, 7526, 3177, 321, 264, 3478, 12387, 11, 4788, 11, 321,
            6739, 3990, 314, 4357, 13, 248046,
        ]

        private var report: [String: Any] = [:]
        private var reportURL: URL?

        func testFromTheHubToAThirdTurnAfterARelaunch() async throws {
            let environment = ProcessInfo.processInfo.environment
            try XCTSkipUnless(
                environment["MINIRUN_QWEN4_E2E"] == "1",
                "set MINIRUN_QWEN4_E2E=1 and MINIRUN_QWEN4_E2E_DIR to take Qwen4 from the Hub to a chat")
            let picked = URL(
                fileURLWithPath: try XCTUnwrap(
                    environment["MINIRUN_QWEN4_E2E_DIR"], "MINIRUN_QWEN4_E2E_DIR is not set"),
                isDirectory: true
            ).standardizedFileURL
            let state = URL(
                fileURLWithPath: environment["MINIRUN_QWEN4_E2E_STATE"]
                    ?? picked.deletingLastPathComponent().appendingPathComponent("app-state").path,
                isDirectory: true
            ).standardizedFileURL
            try FileManager.default.createDirectory(at: picked, withIntermediateDirectories: true)
            try FileManager.default.createDirectory(at: state, withIntermediateDirectories: true)
            reportURL = state.appendingPathComponent("e2e-report.json")
            defer { writeReport() }

            // MARK: Launch and the Hub

            var launchedAt = Date()
            var model: AppModel? = Self.launch(state: state)
            let first = try XCTUnwrap(model)
            let entry = try await Self.wait("the Qwen4 entry from the Hub", seconds: 120) {
                first.entry(.qwen4_35BA3B)
            }
            let repository = try XCTUnwrap(entry.descriptor.source.repo)
            XCTAssertTrue(Qwen4Publication.isPinnedPublication(repository))
            XCTAssertEqual(entry.descriptor.totalBytes, 34_390_043_669)
            XCTAssertEqual(entry.descriptor.totalFileCount, 175)
            note("hub.entrySeconds", Date().timeIntervalSince(launchedAt))
            note("hub.revision", repository.revision)
            await first.restoreDownloads()

            // MARK: The download

            if Self.verifiedCopy(in: first) == nil {
                try await download(with: first, into: picked)
            } else {
                note("download.outcome", "already verified at launch; nothing fetched")
            }

            // MARK: The verification authority

            let verifiedStarted = Date()
            let artifact = try await Self.wait("the verified copy", seconds: 600) {
                Self.verifiedCopy(in: first)
            }
            note("verification.evidenceWaitSeconds", Date().timeIntervalSince(verifiedStarted))
            note("copy.path", artifact.rootPath)
            note("copy.bytesOnDisk", artifact.bytesOnDisk)
            XCTAssertNil(first.artifactRegistrationError)
            let verifiedAt = try XCTUnwrap(artifact.verifiedAt)
            let reference = try XCTUnwrap(
                try first.installed.runnableArtifactReference(
                    for: .qwen4_35BA3B, matching: { _ in true }))
            let authority = try XCTUnwrap(reference.runtimeAuthority, "no runtime authority")
            reference.scope?.release()
            for root in ["LICENSE", "README.md", ".gitattributes", "manifest.json"] {
                XCTAssertTrue(
                    authority.verifiedRepositoryPaths.contains(root), "\(root) is not verified")
            }
            XCTAssertEqual(authority.verifiedRepositoryPaths.count, 175)
            try Qwen4ProductArtifact.validateExecutionEvidence(authority)

            // MARK: What an iPhone admits, from the real container

            try assertTheIPhoneAdmitsTheFirstTurn(authority: authority)

            // MARK: A chat at the new-chat default

            _ = try await Self.wait("the dial read off the copy", seconds: 120) {
                first.defaultBudgetPlan(for: .qwen4_35BA3B)
            }
            let id = try XCTUnwrap(first.newConversation(modelID: .qwen4_35BA3B))
            let budgetMode = environment["MINIRUN_QWEN4_E2E_BUDGET"] ?? "balanced"
            note("chat.budgetMode", budgetMode)
            if budgetMode == "balanced" {
                let conversation = try XCTUnwrap(first.conversation(id))
                let budget = conversation.settings.memoryBudgetBytes
                let plan = try XCTUnwrap(first.budgetPlan(for: conversation))
                note("chat.budgetBytes", budget)
                note("chat.rung", plan.qwen4Plan?.rung.rawValue ?? "none")
                XCTAssertEqual(MRFormat.bytesDecimal(budget), "4.40 GB")
                XCTAssertEqual(plan.qwen4Plan?.rung, .layerDenseAndHead)
                XCTAssertEqual(budget, plan.budget(for: .balanced))
            }
            var budget = try setBudget(budgetMode, in: id, of: first, name: "turn1")
            try await assertMemoryIsAvailable(for: budget)

            // MARK: Two turns

            let one = try await turn("what is the capital of austria", in: id, of: first, name: "turn1")
            XCTAssertEqual(one.tokenIDs, Self.referenceReply, "the first reply is not the reference's")
            XCTAssertTrue(one.planLine.contains("prefilled from the conversation"), one.planLine)

            budget = try setBudget(budgetMode, in: id, of: first, name: "turn2")
            let two = try await turn("and of germany?", in: id, of: first, name: "turn2")
            XCTAssertTrue(two.planLine.contains("continued from the held state"), two.planLine)
            let passes = try XCTUnwrap(two.passes, "the second turn recorded no passes")
            XCTAssertLessThanOrEqual(passes.count, 2, "the second turn was not fed as a block: \(passes)")
            XCTAssertGreaterThan(passes.first ?? 0, 1, "the second turn was fed a token a pass: \(passes)")
            XCTAssertNotEqual(one.trace, two.trace)

            // MARK: A relaunch

            let before = first.conversation(id)?.messages.count ?? 0
            // What the chat states now: a refused prompt at Floor raised it.
            budget = first.conversation(id)?.settings.memoryBudgetBytes ?? budget
            XCTAssertEqual(before, 4)
            Qwen4HeldConversations.releaseAll()
            model = nil
            launchedAt = Date()
            let second = Self.launch(state: state)
            _ = try await Self.wait("the Qwen4 entry after the relaunch", seconds: 120) {
                second.entry(.qwen4_35BA3B)
            }
            let carried = try await Self.wait("the copy verified after the relaunch", seconds: 300) {
                Self.verifiedCopy(in: second)
            }
            note("relaunch.verifiedSeconds", Date().timeIntervalSince(launchedAt))
            XCTAssertEqual(carried.verifiedAt, verifiedAt, "the copy was verified again")
            XCTAssertNil(second.installed.verificationInFlight)
            XCTAssertEqual(second.conversation(id)?.messages.count, before)
            XCTAssertEqual(second.conversation(id)?.settings.memoryBudgetBytes, budget)
            _ = try await Self.wait("the dial after the relaunch", seconds: 120) {
                second.defaultBudgetPlan(for: .qwen4_35BA3B)
            }
            budget = try setBudget(budgetMode, in: id, of: second, name: "turn3")
            try await assertMemoryIsAvailable(for: budget)
            let three = try await turn("and of italy?", in: id, of: second, name: "turn3")
            XCTAssertTrue(three.planLine.contains("prefilled from the conversation"), three.planLine)
            XCTAssertEqual(second.conversation(id)?.messages.count, before + 2)
            Qwen4HeldConversations.releaseAll()
            _ = model
        }

        // MARK: The chat's budget

        /// The budget `mode` asks for, set on the chat before a turn; the
        /// chat's own budget for `balanced`. Returns the budget.
        private func setBudget(
            _ mode: String, in id: UUID, of model: AppModel, name: String
        ) throws -> UInt64 {
            let conversation = try XCTUnwrap(model.conversation(id))
            guard mode != "balanced" else { return conversation.settings.memoryBudgetBytes }
            let plan = try XCTUnwrap(model.budgetPlan(for: conversation))
            let floor = plan.budget(for: .floor)
            var budget = floor
            switch mode {
            case "floor":
                break
            case "floor-streams":
                // What the floor's widest window and read-ahead add to its
                // shortest plan, read off a plan with room for both.
                let dial = try XCTUnwrap(plan.profile.qwen4, "not Qwen4's dial")
                let roomy = dial.ladder.plan(.floor, positions: dial.positions, budgetBytes: 1 << 40)
                budget += roomy.readAheadBytes + roomy.headTileBufferBytes
                    - dial.ladder.census.headTileBytes
            default:
                XCTFail("MINIRUN_QWEN4_E2E_BUDGET '\(mode)' is balanced, floor or floor-streams")
                throw XCTSkip("budget mode")
            }
            model.setBudget(budget, in: id)
            let replanned = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
            let rung = replanned.qwen4Plan
            note("\(name).budgetBytes", budget)
            note("\(name).floorPresetBytes", floor)
            note("\(name).rung", rung?.rung.rawValue ?? "none")
            note("\(name).planHeadWindowTiles", rung?.headWindowTiles ?? -1)
            note("\(name).planReadAheadDepth", rung?.readAheadDepth ?? -1)
            XCTAssertEqual(rung?.rung, .floor, "\(name) at \(mode) is not at the floor")
            return budget
        }

        // MARK: The download, as the destination sheet starts it

        private func download(with model: AppModel, into picked: URL) async throws {
            let free = model.storage.freeSpace(at: picked)
            note("download.freeBytesBefore", free.dependableBytes ?? -1)
            let headroom = DownloadOptions().freeSpaceHeadroomBytes(for: free)
            let need = try XCTUnwrap(model.entry(.qwen4_35BA3B)).descriptor.totalBytes
            note("download.canHold", "\(model.storage.canHold(bytes: need, at: picked, headroomBytes: headroom))")

            let started = Date()
            var controller: DownloadController
            var resumes = 0
            var interruptions: [String] = []
            if let saved = model.downloadJobs(for: .qwen4_35BA3B).first(where: {
                !$0.state.isReady
            }) {
                // A previous run's job, restored stopped: what its card offers.
                controller = saved
                note("download.restoredAs", "\(saved.state.phrase)")
                try await act(on: controller, model: model)
            } else {
                controller = try XCTUnwrap(
                    model.prepareDownload(for: .qwen4_35BA3B),
                    model.downloadStartRefusal(for: .qwen4_35BA3B) ?? "no download")
                let destination = try DownloadDestinationAuthorization.authorize(
                    picked, storage: model.storage)
                let accepted = await controller.start(
                    destination: destination.directory, scope: destination.scope,
                    options: DownloadOptions())
                XCTAssertTrue(accepted, controller.operationError ?? "")
                guard accepted else { throw XCTSkip("the download did not start") }
            }

            var lastLog = Date.distantPast
            var verifyingSince: Date?
            while true {
                let state = controller.state
                if case .verifying = state, verifyingSince == nil {
                    verifyingSince = Date()
                    note("download.transferSeconds", Date().timeIntervalSince(started))
                }
                if Date().timeIntervalSince(lastLog) >= 60, let progress = state.progress {
                    lastLog = Date()
                    print(
                        "[qwen4-e2e] download \(state.phrase): "
                            + "\(progress.verifiedBytes + progress.fetchedUnverifiedBytes) of "
                            + "\(progress.totalBytes) B, \(progress.filesDone) of "
                            + "\(progress.filesTotal) files, "
                            + String(format: "%.1f MiB/s", progress.bytesPerSecond / 1_048_576))
                }
                switch state {
                case .ready:
                    note("download.seconds", Date().timeIntervalSince(started))
                    if let verifyingSince {
                        note(
                            "download.closingVerificationSeconds",
                            Date().timeIntervalSince(verifyingSince))
                    }
                    note("download.interruptions", interruptions)
                    note("download.resumes", resumes)
                    return
                case .interrupted, .paused, .cancelled:
                    // What the card offers, a few times; then the run stops
                    // and says why.
                    interruptions.append("\(state.phrase): \(controller.operationError ?? "")")
                    print("[qwen4-e2e] stopped: \(interruptions.last!)")
                    guard resumes < 20 else {
                        XCTFail("the download stopped \(resumes) times: \(interruptions)")
                        throw XCTSkip("download interrupted")
                    }
                    resumes += 1
                    try await Task.sleep(for: .seconds(10))
                    try await act(on: controller, model: model)
                case .failed, .incomplete:
                    note("download.failure", "\(state.phrase): \(controller.operationError ?? "")")
                    XCTFail("the download stopped: \(state.phrase): \(controller.operationError ?? "")")
                    throw XCTSkip("download failed")
                default:
                    break
                }
                try await Task.sleep(for: .seconds(2))
            }
        }

        /// The card's action for a stopped transfer: Resume for a paused one,
        /// *Continue with kept files* (the destination sheet, given the job's
        /// own folder back) for an interrupted, cancelled or failed one.
        private func act(on controller: DownloadController, model: AppModel) async throws {
            switch controller.state {
            case .paused:
                await controller.resume()
            case .interrupted, .cancelled, .failed:
                let folder = URL(
                    fileURLWithPath: try XCTUnwrap(controller.destinationPath), isDirectory: true)
                let destination = try DownloadDestinationAuthorization.authorize(
                    folder, storage: model.storage)
                let accepted = await controller.start(
                    destination: destination.directory, scope: destination.scope,
                    options: DownloadOptions())
                XCTAssertTrue(accepted, controller.operationError ?? "")
            default:
                break
            }
            if let error = controller.operationError { print("[qwen4-e2e] action: \(error)") }
        }

        // MARK: A turn, as the composer sends it

        struct Turn {
            let tokenIDs: [Int]
            let planLine: String
            let passes: [Int]?
            let trace: URL
        }

        private func turn(
            _ text: String, in id: UUID, of model: AppModel, name: String
        ) async throws -> Turn {
            var sent = Date()
            model.send(text, in: id)
            if model.runPreparationError(for: id) != nil,
                ProcessInfo.processInfo.environment["MINIRUN_QWEN4_E2E_BUDGET"] == "floor",
                let target = model.runPreparationBudgetTarget(for: id)
            {
                // What Chat settings offers for a refused prompt: raise the
                // chat to what this prompt needs, and send it again.
                note("\(name).floorRaisedTo", target)
                model.setBudget(target, in: id)
                sent = Date()
                model.send(text, in: id)
            }
            if let refusal = model.runPreparationError(for: id) {
                XCTFail("\(name) was refused: \(refusal)")
                throw XCTSkip("refused")
            }
            XCTAssertTrue(model.isRunning(id), "\(name) did not start")
            var firstToken: Date?
            var readingSentences: [String] = []
            while model.isRunning(id) {
                let snapshot = model.runSnapshot(for: id)
                if firstToken == nil, !snapshot.tokens.isEmpty { firstToken = Date() }
                if let sentence = snapshot.readingSentence, readingSentences.last != sentence {
                    readingSentences.append(sentence)
                }
                try await Task.sleep(for: .milliseconds(50))
            }
            let wall = Date().timeIntervalSince(sent)
            let snapshot = model.runSnapshot(for: id)
            guard let summary = snapshot.summary else {
                XCTFail("\(name) ended without a summary: \(snapshot.state), \(snapshot.fault.map { "\($0)" } ?? "")")
                throw XCTSkip("no summary")
            }
            let ids = summary.tokenIDs
            let decodeTokens = max(0, ids.count - 1)
            let decodeSeconds = summary.finalTelemetry.decodeSeconds ?? 0
            note("\(name).text", text)
            note("\(name).tokenIDs", ids)
            note("\(name).reply", model.conversation(id)?.messages.last?.text ?? "")
            note("\(name).wallSeconds", wall)
            note("\(name).timeToFirstTokenSeconds", firstToken.map { $0.timeIntervalSince(sent) } ?? -1)
            note("\(name).prefillSeconds", summary.finalTelemetry.prefillSeconds ?? -1)
            note("\(name).secondsPerToken", decodeTokens > 0 ? decodeSeconds / Double(decodeTokens) : -1)
            note("\(name).peakAddedBytes", summary.peakFootprintBytes)
            note("\(name).budgetBytes", summary.finalTelemetry.declaredBudgetBytes)
            note("\(name).lines", summary.lines)
            note("\(name).readingSentences", readingSentences)

            XCTAssertEqual(snapshot.state, .finished, name)
            XCTAssertTrue(
                Qwen4Conversation.endOfTurnTokenIDs.contains(ids.last ?? -1),
                "\(name) did not end at a stop id: \(ids.suffix(3))")
            XCTAssertTrue(summary.budgetRespected, "\(name) did not respect its budget")
            XCTAssertLessThanOrEqual(
                summary.peakFootprintBytes, summary.finalTelemetry.declaredBudgetBytes, name)
            XCTAssertEqual(model.conversation(id)?.messages.last?.role, .assistant, name)

            let record = try XCTUnwrap(model.latestRunRecord(for: id), "\(name) left no run record")
            XCTAssertTrue(FileManager.default.fileExists(atPath: record.url.path))
            XCTAssertEqual(record.shareTitle, "Share Run Record…")
            XCTAssertEqual(RunTraceRecorder.contents(of: record.url), .noTokenIDs, name)
            let traceText = try String(contentsOf: record.url, encoding: .utf8)
            XCTAssertTrue(traceText.contains("\"kind\":\"start\""), name)
            XCTAssertTrue(traceText.contains("\"kind\":\"end\""), name)
            note("\(name).trace", record.url.path)
            if let accepted = traceText.split(separator: "\n").first(where: {
                $0.contains("\"kind\":\"accepted\"")
            }) {
                note("\(name).acceptedLine", String(accepted))
            }
            note(
                "\(name).streamsLine", summary.lines.first { $0.hasPrefix("streams:") } ?? "none")

            let planLine = summary.lines.first { $0.hasPrefix("plan:") } ?? ""
            let turnLine = summary.lines.first { $0.hasPrefix("turn ") } ?? ""
            return Turn(
                tokenIDs: ids, planLine: planLine, passes: Self.passes(in: turnLine),
                trace: record.url)
        }

        /// `[16, 1]` from "turn 2: fed 17 ids in passes [16, 1], generated ...".
        static func passes(in line: String) -> [Int]? {
            guard let open = line.range(of: "passes ["),
                let close = line.range(of: "]", range: open.upperBound..<line.endIndex)
            else { return nil }
            return line[open.upperBound..<close.lowerBound]
                .split(separator: ",")
                .compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        }

        // MARK: The iPhone's plan over the real container

        /// The 8 GB iPhone's dial over the copy just verified: Balanced is
        /// 3.48 GB of the 5.80 GB ceiling, the dense weights and the head
        /// resident, an 8,572-token longest chat, and it admits the first
        /// turn a new chat sends at its default response limit.
        private func assertTheIPhoneAdmitsTheFirstTurn(authority: ArtifactRuntimeAuthority) throws {
            let container = try Qwen4ProductArtifact.openContainer(authority)
            let ladder = try Qwen4DialLadder(
                container: container, policy: .iPhone8GB, residencyCeilingBytes: nil)
            let newTokens = Qwen4DecodeRunner.defaultNewTokens
            let base = BudgetPlan(
                model: .qwen4_35BA3B, modelName: "Qwen4 35B-A3B",
                profile: .forQwen4(Qwen4DialProfile(ladder: ladder, positions: newTokens)),
                budgetBytes: 0, maximumNewTokens: newTokens,
                deviceCeilingBytes: StatedDeviceCeiling.iPhone8GBBytes,
                residencyCeilingBytes: nil, readAheadDepth: 0)
            XCTAssertEqual(
                AppModel.newChatPreset(
                    for: .qwen4_35BA3B, processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
                    plan: base),
                .balanced)
            let balanced = base.with(budgetBytes: base.budget(for: .balanced))
            XCTAssertEqual(MRFormat.bytesDecimal(StatedDeviceCeiling.iPhone8GBBytes), "5.80 GB")
            XCTAssertEqual(MRFormat.bytesDecimal(balanced.budgetBytes), "3.48 GB")
            XCTAssertEqual(balanced.qwen4Plan?.rung, .layerDenseAndHead)
            XCTAssertEqual(balanced.conversationTokenCeiling, 8_572)
            // The first turn's prompt: the standing question at reasoning off.
            let tokenizer = try Qwen4ProductArtifact.loadTokenizer(authority)
            let prompt = try Qwen4ChatEncoding(
                messages: [.user("what is the capital of austria")], reasoningEffort: .off
            ).encode(using: tokenizer)
            let admitted = ladder.choice(
                budgetBytes: balanced.budgetBytes, positions: prompt.count + newTokens - 1,
                blockTokens: prompt.count)
            XCTAssertEqual(admitted?.rung, .layerDenseAndHead, "the iPhone refuses the first turn")
            note("iphone.balancedBytes", balanced.budgetBytes)
            note("iphone.longestChat", balanced.conversationTokenCeiling ?? -1)
            note("iphone.firstTurnRequiredBytes", admitted?.requiredBytes ?? 0)
            note("prompt.tokenIDs", prompt)
        }

        // MARK: Memory

        /// The run's budget plus 4 GB must be available, with wired and
        /// compressed memory counted as unavailable, and the budget itself
        /// must fit in free, inactive and speculative pages. Waits up to ten
        /// minutes for it, then refuses.
        private func assertMemoryIsAvailable(for budget: UInt64) async throws {
            let deadline = Date().addingTimeInterval(600)
            while true {
                let memory = try XCTUnwrap(Self.memory())
                let required = budget + 4_000_000_000
                print("[qwen4-e2e] memory: \(memory)")
                if memory.notWiredOrCompressed >= required, memory.reclaimable >= budget {
                    note("memory.atRun", "\(memory)")
                    return
                }
                guard Date() < deadline else {
                    XCTFail("memory is not available for a \(budget) B run: \(memory)")
                    throw XCTSkip("memory")
                }
                try await Task.sleep(for: .seconds(30))
            }
        }

        struct Memory: CustomStringConvertible {
            let physical: UInt64
            let wired: UInt64
            let compressed: UInt64
            let reclaimable: UInt64
            var notWiredOrCompressed: UInt64 { physical - wired - compressed }
            var description: String {
                "physical \(physical), wired \(wired), compressor \(compressed), "
                    + "not wired or compressed \(notWiredOrCompressed), "
                    + "free+inactive+speculative \(reclaimable)"
            }
        }

        static func memory() -> Memory? {
            var stats = vm_statistics64()
            var count = mach_msg_type_number_t(
                MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
            let result = withUnsafeMutablePointer(to: &stats) {
                $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                    host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
                }
            }
            guard result == KERN_SUCCESS else { return nil }
            let page = UInt64(vm_kernel_page_size)
            return Memory(
                physical: ProcessInfo.processInfo.physicalMemory,
                wired: UInt64(stats.wire_count) * page,
                compressed: UInt64(stats.compressor_page_count) * page,
                reclaimable: (UInt64(stats.free_count) + UInt64(stats.inactive_count)
                    + UInt64(stats.speculative_count)) * page)
        }

        // MARK: The App, as a launch builds it

        /// `AppModel.live`, over this test's own defaults domain and state
        /// folder instead of the operator's: the live Hub, the persistent
        /// download services, a persistent chat store and its run traces.
        static func launch(state: URL) -> AppModel {
            let defaults = UserDefaults(suiteName: suiteName)!
            let storage = StorageManager(
                store: SecurityScopedLocationStore(
                    persistence: UserDefaultsBookmarkPersistence(
                        defaults: defaults, prefix: "minirun.kit.location.")),
                bookmarkLedger: UserDefaultsBookmarkLedger(defaults: defaults))
            return AppModel.live(
                userDefaults: defaults,
                catalogCache: FileCatalogCache(url: state.appendingPathComponent("catalog.json")),
                conversationFactory: {
                    ConversationStore(
                        directory: state.appendingPathComponent("Conversations", isDirectory: true))
                },
                downloadServicesFactory: { storage in
                    try .persistent(storage: storage, applicationSupportRoot: state)
                },
                storageFactory: { storage })
        }

        static func verifiedCopy(in model: AppModel) -> DiscoveredArtifact? {
            model.installed.installations(of: .qwen4_35BA3B).first {
                $0.verification == .fullyVerified && $0.isComplete != false
            }
        }

        static func wait<T>(
            _ what: String, seconds: TimeInterval, _ probe: () -> T?
        ) async throws -> T {
            let deadline = Date().addingTimeInterval(seconds)
            while true {
                if let value = probe() { return value }
                guard Date() < deadline else {
                    XCTFail("waited \(Int(seconds)) s for \(what)")
                    throw XCTSkip(what)
                }
                try await Task.sleep(for: .milliseconds(250))
            }
        }

        // MARK: The record

        private func note(_ key: String, _ value: Any) {
            report[key] = value
            print("[qwen4-e2e] \(key) = \(value)")
            writeReport()
        }

        private func writeReport() {
            guard let reportURL,
                let data = try? JSONSerialization.data(
                    withJSONObject: report.mapValues { value -> Any in
                        JSONSerialization.isValidJSONObject([value]) ? value : "\(value)"
                    }, options: [.prettyPrinted, .sortedKeys])
            else { return }
            try? data.write(to: reportURL)
        }
    }

    // MARK: The four thinking levels, from the composer

    extension Qwen4EndToEndTests {

        /// One new chat over the verified copy, the same short question sent
        /// four times, each after the composer's control chose Off, Low, High
        /// and Extra High, each reply to its end or to 200 tokens. Writes
        /// `thinking-levels-report.json` beside the state, and asks for a
        /// light window picture of the chat after Off and after High: it
        /// writes `<state>/capture-<name>.request` with the window's number and
        /// waits for `<state>/<name>.png`.
        ///
        /// Skipped unless `MINIRUN_QWEN4_THINKING=1`; the folder and state are
        /// `MINIRUN_QWEN4_E2E_DIR` and `MINIRUN_QWEN4_E2E_STATE`, so the copy
        /// is fetched once by either test.
        func testTheFourThinkingLevelsFromTheComposer() async throws {
            let environment = ProcessInfo.processInfo.environment
            try XCTSkipUnless(
                environment["MINIRUN_QWEN4_THINKING"] == "1",
                "set MINIRUN_QWEN4_THINKING=1 and MINIRUN_QWEN4_E2E_DIR to run the four levels")
            let picked = URL(
                fileURLWithPath: try XCTUnwrap(
                    environment["MINIRUN_QWEN4_E2E_DIR"], "MINIRUN_QWEN4_E2E_DIR is not set"),
                isDirectory: true
            ).standardizedFileURL
            let state = URL(
                fileURLWithPath: environment["MINIRUN_QWEN4_E2E_STATE"]
                    ?? picked.deletingLastPathComponent().appendingPathComponent("app-state").path,
                isDirectory: true
            ).standardizedFileURL
            try FileManager.default.createDirectory(at: picked, withIntermediateDirectories: true)
            try FileManager.default.createDirectory(at: state, withIntermediateDirectories: true)
            reportURL = state.appendingPathComponent("thinking-levels-report.json")
            defer { writeReport() }

            let model = Self.launch(state: state)
            let entry = try await Self.wait("the Qwen4 entry from the Hub", seconds: 120) {
                model.entry(.qwen4_35BA3B)
            }
            note("hub.revision", entry.descriptor.source.repo?.revision ?? "none")
            await model.restoreDownloads()
            if Self.verifiedCopy(in: model) == nil {
                try await download(with: model, into: picked)
            } else {
                note("download.outcome", "already verified at launch; nothing fetched")
            }
            let artifact = try await Self.wait("the verified copy", seconds: 600) {
                Self.verifiedCopy(in: model)
            }
            note("copy.path", artifact.rootPath)
            let reference = try XCTUnwrap(
                try model.installed.runnableArtifactReference(
                    for: .qwen4_35BA3B, matching: { _ in true }))
            let authority = try XCTUnwrap(reference.runtimeAuthority, "no runtime authority")
            reference.scope?.release()
            let tokenizer = try Qwen4ProductArtifact.loadTokenizer(authority)
            let question = environment["MINIRUN_QWEN4_THINKING_QUESTION"]
                ?? "Why is the sky blue? Answer in two sentences."
            // At Off the prompt closes the think block itself: its last two
            // ids are `<think>` and `</think>`.
            let off = try Qwen4ChatEncoding(messages: [.user(question)], reasoningEffort: .off)
                .encode(using: tokenizer)
            let thinkClose = try XCTUnwrap(off.last)
            note("ids.thinkOpen", off[off.count - 2])
            note("ids.thinkClose", thinkClose)

            _ = try await Self.wait("the dial read off the copy", seconds: 120) {
                model.defaultBudgetPlan(for: .qwen4_35BA3B)
            }
            let id = try XCTUnwrap(model.newConversation(modelID: .qwen4_35BA3B))
            model.update(id) { $0.settings.maximumNewTokens = 200 }
            let conversation = try XCTUnwrap(model.conversation(id))
            note("chat.budgetBytes", conversation.settings.memoryBudgetBytes)
            note("chat.maximumNewTokens", conversation.settings.maximumNewTokens)
            note("chat.rung", model.budgetPlan(for: conversation)?.qwen4Plan?.rung.rawValue ?? "none")
            note("question", question)

            let window = Self.chatWindow(model: model, id: id)
            defer { window.close() }

            for raw in ["off", "low", "high", "xhigh"] {
                let levels = model.thinkingLevels(for: .qwen4_35BA3B)
                let level = try XCTUnwrap(levels.first { $0.rawValue == raw })
                let control = ComposerThinking(
                    levels: levels,
                    current: try XCTUnwrap(model.thinkingLevel(in: try XCTUnwrap(model.conversation(id)))),
                    isEnabled: !model.isRunning(id),
                    choose: { model.setThinkingLevel($0, in: id) })
                control.choose(level)
                let shown = try XCTUnwrap(model.thinkingLevel(in: try XCTUnwrap(model.conversation(id))))
                note("\(raw).controlShows", shown.title)
                XCTAssertEqual(shown, level)

                try await assertMemoryIsAvailable(
                    for: try XCTUnwrap(model.conversation(id)).settings.memoryBudgetBytes)
                let sent = Date()
                model.send(question, in: id)
                if let refusal = model.runPreparationError(for: id) {
                    XCTFail("\(raw) was refused: \(refusal)")
                    throw XCTSkip("refused")
                }
                while model.isRunning(id) { try await Task.sleep(for: .milliseconds(100)) }
                let wall = Date().timeIntervalSince(sent)
                let snapshot = model.runSnapshot(for: id)
                let summary = try XCTUnwrap(snapshot.summary, "\(raw) ended without a summary")
                let ids = summary.tokenIDs
                let closeAt = ids.firstIndex(of: thinkClose)
                let stopped = Qwen4Conversation.endOfTurnTokenIDs.contains(ids.last ?? -1)
                let answerIDs = closeAt.map { Array(ids[($0 + 1)...]) } ?? ids
                let decodeTokens = max(0, ids.count - 1)
                let decodeSeconds = summary.finalTelemetry.decodeSeconds ?? 0
                note("\(raw).state", "\(snapshot.state)")
                note("\(raw).generated", ids.count)
                note("\(raw).closesThinkBlock", closeAt != nil)
                note("\(raw).thinkingTokens", closeAt ?? (raw == "off" ? 0 : ids.count))
                note("\(raw).answerTokens", closeAt == nil && raw != "off" ? 0 : answerIDs.filter {
                    !Qwen4Conversation.endOfTurnTokenIDs.contains($0)
                }.count)
                note("\(raw).endedAtStopID", stopped)
                note("\(raw).tokenIDs", ids)
                note("\(raw).replyText", model.conversation(id)?.messages.last?.text ?? "")
                note("\(raw).wallSeconds", wall)
                note("\(raw).prefillSeconds", summary.finalTelemetry.prefillSeconds ?? -1)
                note("\(raw).decodeSeconds", decodeSeconds)
                note("\(raw).decodeTokensPerSecond",
                     decodeSeconds > 0 ? Double(decodeTokens) / decodeSeconds : -1)
                note("\(raw).peakAddedBytes", summary.peakFootprintBytes)
                note("\(raw).budgetBytes", summary.finalTelemetry.declaredBudgetBytes)
                note("\(raw).budgetRespected", summary.budgetRespected)
                note("\(raw).lines", summary.lines)
                XCTAssertEqual(snapshot.state, .finished, raw)
                XCTAssertTrue(summary.budgetRespected, "\(raw) did not respect its budget")

                if raw == "off" || raw == "high" {
                    try await capture(window, name: "chat-after-\(raw)", state: state)
                }
            }
            Qwen4HeldConversations.releaseAll()
        }

        /// A real reply at High and one at Extra High, each to its end or to
        /// 200 tokens, in one chat over the verified copy, and the chat page
        /// drawing each reply's answer apart from its reasoning. Asks for
        /// window pictures (as the four-levels test does): the High reply
        /// while it still thinks, then the finished chat closed and open,
        /// light and dark. Writes `thinking-apart-report.json` beside the
        /// state.
        ///
        /// Skipped unless `MINIRUN_QWEN4_APART=1`; the folder and state are
        /// `MINIRUN_QWEN4_E2E_DIR` and `MINIRUN_QWEN4_E2E_STATE`.
        func testARealReplyThatThoughtIsDrawnApart() async throws {
            let environment = ProcessInfo.processInfo.environment
            try XCTSkipUnless(
                environment["MINIRUN_QWEN4_APART"] == "1",
                "set MINIRUN_QWEN4_APART=1 and MINIRUN_QWEN4_E2E_DIR to run a real reply apart")
            let picked = URL(
                fileURLWithPath: try XCTUnwrap(
                    environment["MINIRUN_QWEN4_E2E_DIR"], "MINIRUN_QWEN4_E2E_DIR is not set"),
                isDirectory: true
            ).standardizedFileURL
            let state = URL(
                fileURLWithPath: environment["MINIRUN_QWEN4_E2E_STATE"]
                    ?? picked.deletingLastPathComponent().appendingPathComponent("app-state").path,
                isDirectory: true
            ).standardizedFileURL
            try FileManager.default.createDirectory(at: state, withIntermediateDirectories: true)
            reportURL = state.appendingPathComponent("thinking-apart-report.json")
            defer { writeReport() }

            let model = Self.launch(state: state)
            _ = try await Self.wait("the Qwen4 entry from the Hub", seconds: 120) {
                model.entry(.qwen4_35BA3B)
            }
            await model.restoreDownloads()
            let artifact = try await Self.wait("the verified copy", seconds: 600) {
                Self.verifiedCopy(in: model)
            }
            note("copy.path", artifact.rootPath)
            _ = try await Self.wait("the dial read off the copy", seconds: 120) {
                model.defaultBudgetPlan(for: .qwen4_35BA3B)
            }
            let markers = try XCTUnwrap(
                model.thinkingMarkers(for: .qwen4_35BA3B), "the runtime declares no markers")
            note("markers", "\(markers.open) \(markers.close)")
            let id = try XCTUnwrap(model.newConversation(modelID: .qwen4_35BA3B))
            model.update(id) { $0.settings.maximumNewTokens = 200 }
            note("chat.budgetBytes", try XCTUnwrap(model.conversation(id)).settings.memoryBudgetBytes)
            let question = environment["MINIRUN_QWEN4_THINKING_QUESTION"]
                ?? "Why is the sky blue? Answer in two sentences."
            note("question", question)

            let window = Self.chatWindow(model: model, id: id)
            defer { window.close() }

            for raw in ["high", "xhigh"] {
                let level = try XCTUnwrap(
                    model.thinkingLevels(for: .qwen4_35BA3B).first { $0.rawValue == raw })
                XCTAssertTrue(model.setThinkingLevel(level, in: id))
                try await assertMemoryIsAvailable(
                    for: try XCTUnwrap(model.conversation(id)).settings.memoryBudgetBytes)
                let sent = Date()
                model.send(question, in: id)
                if let refusal = model.runPreparationError(for: id) {
                    XCTFail("\(raw) was refused: \(refusal)")
                    throw XCTSkip("refused")
                }
                var capturedThinking = raw != "high"
                while model.isRunning(id) {
                    if !capturedThinking {
                        let written = model.runSnapshot(for: id).generatedText
                            ?? model.runSnapshot(for: id).tokens.compactMap(\.text).joined()
                        if written.count > 60, !written.contains(markers.close) {
                            capturedThinking = true
                            try await capture(window, name: "apart-high-thinking", state: state)
                        }
                    }
                    try await Task.sleep(for: .milliseconds(100))
                }
                note("\(raw).wallSeconds", Date().timeIntervalSince(sent))
                let reply = try XCTUnwrap(model.conversation(id)?.messages.last)
                let parts = ReplyParts(reply.text, markers: markers, thought: reply.thought)
                note("\(raw).state", "\(model.runSnapshot(for: id).state)")
                note("\(raw).generated", reply.tokenIDs.count)
                note("\(raw).thought", reply.thought == true)
                note("\(raw).storedTextKeepsCloseMarker", reply.text.contains(markers.close))
                note("\(raw).reasoningClosed", parts.reasoningClosed)
                note("\(raw).endedBeforeAnswer", parts.endedBeforeAnswer)
                note("\(raw).reasoning", parts.reasoning ?? "")
                note("\(raw).answer", parts.answer)
                note("\(raw).storedText", reply.text)
                XCTAssertEqual(reply.thought, true, raw)
                XCTAssertNotNil(parts.reasoning, "\(raw) has no reasoning")
                for text in [parts.answer, parts.reasoning ?? ""] {
                    XCTAssertFalse(text.contains(markers.open), raw)
                    XCTAssertFalse(text.contains(markers.close), raw)
                }
            }
            Qwen4HeldConversations.releaseAll()

            try await capture(window, name: "apart-closed-light", state: state)
            UserDefaults.standard.set(true, forKey: "MinirunReviewThinkingRowOpen")
            defer { UserDefaults.standard.removeObject(forKey: "MinirunReviewThinkingRowOpen") }
            let open = Self.chatWindow(model: model, id: id)
            defer { open.close() }
            try await capture(open, name: "apart-open-light", state: state)
            open.appearance = NSAppearance(named: .darkAqua)
            try await capture(open, name: "apart-open-dark", state: state)
            UserDefaults.standard.removeObject(forKey: "MinirunReviewThinkingRowOpen")
            let closed = Self.chatWindow(model: model, id: id)
            defer { closed.close() }
            closed.appearance = NSAppearance(named: .darkAqua)
            try await capture(closed, name: "apart-closed-dark", state: state)
        }

        /// The chat page in a light window of the App's default size.
        static func chatWindow(model: AppModel, id: UUID) -> NSWindow {
            let host = NSHostingView(
                rootView: ConversationView(conversationID: id)
                    .environment(model)
                    .frame(width: 1120, height: 720))
            let window = NSWindow(
                contentRect: NSRect(x: 80, y: 80, width: 1120, height: 720),
                styleMask: [.titled, .closable, .resizable], backing: .buffered, defer: false)
            window.title = "Minirun"
            window.appearance = NSAppearance(named: .aqua)
            window.contentView = host
            window.isReleasedWhenClosed = false
            window.makeKeyAndOrderFront(nil)
            return window
        }

        /// Asks the operator's shell for a capture of `window` by its number.
        private func capture(_ window: NSWindow, name: String, state: URL) async throws {
            window.orderFrontRegardless()
            try await Task.sleep(for: .seconds(2))
            let picture = state.appendingPathComponent("\(name).png")
            try? FileManager.default.removeItem(at: picture)
            try "\(window.windowNumber)\n".write(
                to: state.appendingPathComponent("capture-\(name).request"),
                atomically: true, encoding: .utf8)
            let deadline = Date().addingTimeInterval(120)
            while !FileManager.default.fileExists(atPath: picture.path), Date() < deadline {
                try await Task.sleep(for: .milliseconds(500))
            }
            note("\(name).picture", FileManager.default.fileExists(atPath: picture.path) ? picture.path : "none")
        }
    }
#endif

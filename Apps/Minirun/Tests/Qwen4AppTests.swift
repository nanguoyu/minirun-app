import Foundation
import MinirunKit
import MinirunRunners
import ModelAdapters
import Observation
import XCTest

@testable import MinirunApp

/// Qwen4-35B-A3B in the App: a shipped model with no switch in front of it,
/// its chat template's thinking switch, the history its held state stands
/// for, and the catalogue entry a container on a drive binds.
@MainActor
final class Qwen4AppTests: XCTestCase {

    // MARK: Shipped, with no switch

    /// The shipped registry has Qwen4 beside the other chat models, and only
    /// while its entry pins the promoted `main` commit.
    func testQwen4IsInTheShippedRegistryAtThePromotedCommit() {
        let shipped = ModelRuntimeRegistry.product.registeredModelIDs
        #if arch(arm64)
            XCTAssertTrue(shipped.contains(.qwen4_35BA3B))
            XCTAssertTrue(
                shipped.isSuperset(of: [.kimiK3, .deepseekV4Flash, .deepseekV41Flash]))
        #endif
        let ships = ProductRuntimeProviders.all.contains { $0.model == .qwen4_35BA3B }
        XCTAssertTrue(
            !ships || Qwen4Publication.pinsPromotedMain,
            "Qwen4 is in the shipped registry while its entry pins the candidate commit")
    }

    #if os(macOS)
        /// The Settings app's Development group exposes both switches: the
        /// opt-in token-id recording switch (default off) and Qwen4's elastic
        /// expert pool switch (default on for TestFlight A/B).
        func testTheIOSSettingsBundleExposesBothDevelopmentSwitches() throws {
            let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
                .appendingPathComponent("../Resources-iOS/Settings.bundle/Root.plist")
                .standardizedFileURL
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw XCTSkip("this tree carries no iOS Settings bundle")
            }
            let root = try XCTUnwrap(
                try PropertyListSerialization.propertyList(
                    from: Data(contentsOf: url), format: nil) as? [String: Any])
            let items = try XCTUnwrap(root["PreferenceSpecifiers"] as? [[String: Any]])
            XCTAssertEqual(
                items.compactMap { $0["Key"] as? String },
                [
                    "minirun.development.recordTokenIDsInRunRecords",
                    "minirun.development.holdQwen4Experts",
                ])
            let defaultsByKey = Dictionary(
                uniqueKeysWithValues: items.compactMap { item -> (String, Bool)? in
                    guard let key = item["Key"] as? String,
                        let defaultValue = item["DefaultValue"] as? Bool
                    else { return nil }
                    return (key, defaultValue)
                })
            XCTAssertEqual(defaultsByKey["minirun.development.recordTokenIDsInRunRecords"], false)
            XCTAssertEqual(defaultsByKey["minirun.development.holdQwen4Experts"], true)
        }
    #endif

    func testQwen4ExpertPoolSettingDefaultsPerPlatformWhenUnset() throws {
        let suite = "minirun-qwen4-expert-pool-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        XCTAssertEqual(
            Qwen4ExpertPoolSetting.defaultsKey,
            "minirun.development.holdQwen4Experts")
        #if os(macOS)
            XCTAssertFalse(Qwen4ExpertPoolSetting.defaultValue)
        #else
            XCTAssertTrue(Qwen4ExpertPoolSetting.defaultValue)
        #endif
        XCTAssertEqual(
            Qwen4ExpertPoolSetting.isEnabled(in: defaults),
            Qwen4ExpertPoolSetting.defaultValue)
        defaults.set(false, forKey: Qwen4ExpertPoolSetting.defaultsKey)
        XCTAssertFalse(Qwen4ExpertPoolSetting.isEnabled(in: defaults))
        defaults.set(true, forKey: Qwen4ExpertPoolSetting.defaultsKey)
        XCTAssertTrue(Qwen4ExpertPoolSetting.isEnabled(in: defaults))
    }

    /// Flipping `minirun.development.holdQwen4Experts` outside the app (such as
    /// in iOS Settings) updates `AppModel`'s observable state and recomputes an
    /// open chat's memory dial when Minirun becomes active again.
    func testFlippingHoldQwen4ExpertsRefreshesOpenChatsDialOnForeground() throws {
        let suite = "minirun-qwen4-foreground-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let phone = MinirunDeviceProfile.resolve(
            base: DeviceProfile(
                platform: .iOS,
                processMemoryBudgetBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
                hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
                processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes))
        let model = AppModel.preview(
            userDefaults: defaults, model: .qwen4_35BA3B, device: phone, opensAChat: true)
        let id = try XCTUnwrap(model.conversations.first?.id)
        let initialPlan = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        let generous = initialPlan.budget(for: .generous)
        model.setBudget(generous, in: id)
        model.transitionScene(to: .active)

        #if os(macOS)
            XCTAssertFalse(model.holdsQwen4RoutedExperts)
            let unsetPlan = try XCTUnwrap(
                model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
            XCTAssertEqual(unsetPlan.qwen4HeldExpertsPerLayer, 0)
        #else
            XCTAssertTrue(model.holdsQwen4RoutedExperts)
        #endif

        // Flip ON in external defaults and foreground Minirun.
        defaults.set(true, forKey: Qwen4ExpertPoolSetting.defaultsKey)
        var didObserve = false
        withObservationTracking {
            _ = model.budgetPlan(for: model.conversation(id)!)
        } onChange: {
            didObserve = true
        }
        model.transitionScene(to: .background)
        model.transitionScene(to: .active)
        XCTAssertTrue(model.holdsQwen4RoutedExperts)
        #if os(macOS)
            XCTAssertTrue(didObserve)
        #endif
        let onPlan = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        XCTAssertEqual(onPlan.qwen4HeldExpertsPerLayer, 34)
        XCTAssertGreaterThan(onPlan.qwen4HeldExpertBytes, 0)

        // Flip OFF in external defaults and foreground Minirun again: the dial
        // updates without relaunching and keeps longestChat intact.
        defaults.set(false, forKey: Qwen4ExpertPoolSetting.defaultsKey)
        var didObserveOff = false
        withObservationTracking {
            _ = model.budgetPlan(for: model.conversation(id)!)
        } onChange: {
            didObserveOff = true
        }
        model.transitionScene(to: .background)
        model.transitionScene(to: .active)
        XCTAssertFalse(model.holdsQwen4RoutedExperts)
        XCTAssertTrue(didObserveOff)
        let offPlan = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        XCTAssertEqual(offPlan.budgetBytes, onPlan.budgetBytes)
        XCTAssertEqual(offPlan.qwen4HeldExpertsPerLayer, 0)
        XCTAssertEqual(offPlan.hotSetBytes, 0)
        XCTAssertEqual(offPlan.conversationTokenCeiling, onPlan.conversationTokenCeiling)
    }

    // MARK: The download on an iPhone

    /// A 34.4 GB download on an iPhone's own storage keeps 2 GB free beside
    /// it, so it needs 36.4 GB free; on a Mac it keeps 8.59 GB and needs
    /// 43.0 GB. Each is told the figure it needs beside the figure it has.
    func testTheDownloadNamesTheFreeSpaceItNeedsWithWhatItKeepsFree() {
        let need = CatalogFixtures.qwen4.descriptor.totalBytes
        let options = DownloadOptions()
        let phone = options.freeSpaceHeadroomBytes(onDeviceStorage: true, platform: .iOS)
        let mac = options.freeSpaceHeadroomBytes(onDeviceStorage: true, platform: .macOS)
        XCTAssertEqual(MRFormat.bytesDecimal(need), "34.4 GB")
        XCTAssertEqual(MRFormat.bytesDecimal(need + phone), "36.4 GB")
        XCTAssertEqual(MRFormat.bytesDecimal(need + mac), "43.0 GB")
        XCTAssertEqual(
            VolumeRow.shortSentence(
                needBytes: need, headroomBytes: phone, availableBytes: 36_000_000_000),
            "Needs 36.4 GB free here. 36.0 GB is free.")
        XCTAssertEqual(
            VolumeRow.shortSentence(
                needBytes: need, headroomBytes: mac, availableBytes: 40_000_000_000),
            "Needs 43.0 GB free here. 40.0 GB is free.")
        XCTAssertEqual(
            VolumeRow.fitsSentence(spareBytes: 50_000_000_000 - Int64(need + phone)),
            "fits, 13.6 GB to spare")
        XCTAssertEqual(
            VolumeRow.fitsSentence(spareBytes: 50_000_000_000 - Int64(need + mac)),
            "fits, 7.02 GB to spare")
    }

    /// The refusal the owner's iPhone showed, in the words a person reads:
    /// the figures in GB to one decimal and what to do, no byte counts, no
    /// volume's internal name.
    func testTheFreeSpaceRefusalReadsAsSentences() {
        let message = FreeSpaceRefusalCopy.message(
            needBytes: 34_390_043_665, headroomBytes: 2_000_000_000,
            availableBytes: 36_000_000_000, device: "iPhone", onDevice: true)
        XCTAssertEqual(
            message,
            "Needs 36.4 GB free here. 36.0 GB is free. "
                + "Free up space on this iPhone, or choose a drive.")
        XCTAssertEqual(FreeSpaceRefusalCopy.headline, "Not enough free space here.")
        XCTAssertEqual(
            FreeSpaceRefusalCopy.message(
                needBytes: 34_390_043_665, headroomBytes: 8_589_934_592,
                availableBytes: 0, device: "Mac", onDevice: false),
            "Needs 43.0 GB free here. Nothing is free. "
                + "Free up space on this drive, or choose another one.")
        for text in [message, FreeSpaceRefusalCopy.headline] {
            XCTAssertFalse(text.contains("bytes"))
            XCTAssertFalse(text.contains("headroom"))
            XCTAssertFalse(text.contains("\u{2014}"))
        }
    }

    /// The folder the owner picked under "On My iPhone", a folder in the
    /// App's own Documents and one on a drive, each shown the way Files
    /// names it rather than by its container path.
    func testAChosenFolderIsNamedTheWayFilesNamesIt() {
        let group = "/private/var/mobile/Containers/Shared/AppGroup/"
            + "2B1C4D7E-0000-4000-8000-000000000000/File Provider Storage"
        XCTAssertEqual(
            FolderLocationPresentation.displayPath(
                for: URL(fileURLWithPath: group + "/Models/Qwen4-35B-A3B-minirun"),
                device: "iPhone", ownContainer: nil),
            "On My iPhone/Models/Qwen4-35B-A3B-minirun")
        XCTAssertEqual(
            FolderLocationPresentation.displayPath(
                for: URL(fileURLWithPath: group), device: "iPad", ownContainer: nil),
            "On My iPad")
        let container = URL(
            fileURLWithPath: "/private/var/mobile/Containers/Data/Application/"
                + "11111111-2222-4333-8444-555555555555")
        XCTAssertEqual(
            FolderLocationPresentation.displayPath(
                for: container.appendingPathComponent("Documents/Models"), device: "iPhone",
                ownContainer: container),
            "On My iPhone/Minirun/Models")
        XCTAssertEqual(
            FolderLocationPresentation.displayPath(
                for: URL(
                    fileURLWithPath: "/private/var/mobile/Library/LiveFiles/"
                        + "com.apple.filesystems.userfsd/K3NVME/Models"),
                device: "iPhone", ownContainer: nil),
            "K3NVME/Models")
        XCTAssertEqual(
            FolderLocationPresentation.displayPath(
                for: URL(fileURLWithPath: "/Volumes/K3NVME/Models"), device: "Mac",
                ownContainer: nil),
            "/Volumes/K3NVME/Models")
    }

    // MARK: Thinking

    func testTheThinkingDefaultIsOneConstantAndOlderChatsDecode() throws {
        var settings = ConversationSettings(model: .qwen4_35BA3B, memoryBudgetBytes: 1)
        XCTAssertNil(settings.reasoningEffort)
        XCTAssertEqual(settings.qwen4ReasoningEffort, Qwen4ThinkingDefault.reasoningEffort)
        XCTAssertEqual(Qwen4ThinkingDefault.reasoningEffort, .off)
        settings.reasoningEffort = Qwen4ThinkingDefault.thinkingEffort.rawValue
        XCTAssertEqual(settings.qwen4ReasoningEffort, .high)
        let encoded = try JSONEncoder().encode(settings)
        XCTAssertEqual(try JSONDecoder().decode(ConversationSettings.self, from: encoded), settings)
        // A chat written before the setting existed has no key for it.
        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        object.removeValue(forKey: "reasoningEffort")
        let older = try JSONDecoder().decode(
            ConversationSettings.self, from: JSONSerialization.data(withJSONObject: object))
        XCTAssertNil(older.reasoningEffort)
        XCTAssertEqual(older.qwen4ReasoningEffort, .off)
    }

    /// A reply that thought is recorded as its reasoning, `</think>` and its
    /// answer, and the next turn renders the two where the template puts them.
    func testAThinkingReplyRendersItsReasoningInTheThinkBlock() {
        let thought = Qwen4ProductTokenizer.message(
            for: PromptTurn(role: .assistant, text: "Paris is the capital.</think>Paris."))
        XCTAssertEqual(thought, .assistant("Paris.", reasoning: "Paris is the capital."))
        XCTAssertEqual(
            Qwen4ProductTokenizer.message(for: PromptTurn(role: .assistant, text: "Paris.")),
            .assistant("Paris."))
        XCTAssertEqual(
            Qwen4ProductTokenizer.message(for: PromptTurn(role: .user, text: "a</think>b")),
            .user("a</think>b"))
    }

    // MARK: Reading the message in

    /// Qwen4 states its prompt passes as every runner does, so its line is
    /// the App's one sentence: a first turn in one pass reads "Reading your
    /// message", and a later turn's block and its last id read it in parts.
    func testAQwen4PromptPassReadsAsTheAppsSentence() {
        func snapshot(_ pass: Int, of count: Int) -> RunSnapshot {
            var snapshot = RunSnapshot()
            snapshot.state = .running
            snapshot.apply(
                RunPhase(
                    name: "prefill", generationStage: .prefill, fraction: 0,
                    detail: "pass \(pass) of \(count)",
                    promptPass: RunPromptPassProgress(pass: pass, of: count)))
            return snapshot
        }
        XCTAssertEqual(snapshot(1, of: 1).readingSentence, "Reading your message")
        XCTAssertEqual(
            snapshot(1, of: 2).readingSentence, "Reading your message, part 1 of 2")
        XCTAssertEqual(
            InstrumentPanelView(snapshot: snapshot(2, of: 2)).stageDetail,
            "Reading your message, part 2 of 2")
    }

    // MARK: The history a held state stands for

    /// The key the runner computes after an answer is the key the App
    /// computes over the next turn's history, so the held state continues
    /// exactly when the chat is the one it consumed, and a changed setting, an
    /// edited answer or another chat prefills instead.
    func testTheRunnersKeyAfterAnAnswerIsTheNextTurnsKey() throws {
        var conversation = Conversation(
            settings: ConversationSettings(model: .qwen4_35BA3B, memoryBudgetBytes: 1))
        conversation.append(Message(role: .user, text: "What is the capital of France?"))
        let tokenizer = PreviewTokenizer()
        let first = try XCTUnwrap(
            Qwen4ProductRuntimeProvider.chatContext(for: conversation, tokenizer: tokenizer))
        XCTAssertEqual(first.conversationID, conversation.id.uuidString)
        XCTAssertEqual(
            first.historyKeyThroughUser,
            Qwen4ChatHistory.adding(
                role: "user", text: "What is the capital of France?",
                to: first.historyKeyBeforeUser))

        let answerIDs = [5, 9, 12]
        let answer = tokenizer.decode(tokenIDs: answerIDs)
        let held = Qwen4ChatHistory.adding(
            role: "assistant", text: first.decodeAnswer(answerIDs), to: first.historyKeyThroughUser)
        conversation.append(Message(role: .assistant, text: answer))
        conversation.append(Message(role: .user, text: "And of Italy?"))
        let second = try XCTUnwrap(
            Qwen4ProductRuntimeProvider.chatContext(for: conversation, tokenizer: tokenizer))
        XCTAssertEqual(second.historyKeyBeforeUser, held)

        var thinking = conversation
        thinking.settings.reasoningEffort = "high"
        XCTAssertNotEqual(
            try Qwen4ProductRuntimeProvider.chatContext(for: thinking, tokenizer: tokenizer)?
                .historyKeyBeforeUser, held)
        // A conversation that does not end with a user message answers nothing.
        conversation.append(Message(role: .assistant, text: "Rome."))
        XCTAssertNil(
            try Qwen4ProductRuntimeProvider.chatContext(for: conversation, tokenizer: tokenizer))
    }

    // MARK: The binding: the pinned publication only

    /// The shipped App binds Qwen4 only from the pinned publication on the
    /// Hub. Unreachable, nothing is bound: there is no path that builds an
    /// entry, or a table to verify against, from a container's own manifest.
    func testWithoutTheHubNothingIsBound() async throws {
        let binding = Qwen4Binding(transport: OfflineTransport())
        await XCTAssertThrowsErrorAsync(try await binding.bindPublication())
        XCTAssertNil(binding.descriptor)
        let snapshot = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: [CatalogFixtures.deepseekV41Flash.descriptor])
        XCTAssertEqual(binding.applying(to: snapshot).models.map(\.id), [.deepseekV41Flash])
    }

    /// An entry a previous launch built from the publication's tree is kept,
    /// as the catalogue keeps its last response, and replaces the live
    /// listing's row of the same repository; one that names anything but the
    /// pinned publication is ignored.
    func testARememberedEntryIsThePinnedPublicationsOnly() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(
            "qwen4-binding-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Qwen4ContainerFixture.write(into: root)
        let files = try Qwen4ContainerFixture.publishedTree(of: root)
        let published = try XCTUnwrap(Qwen4Publication.published)
        let descriptor = try PreparedCatalogEntries.qwen4A(repository: published, files: files)
        let defaults = UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!
        defaults.set(
            try JSONEncoder().encode(descriptor), forKey: Qwen4Binding.rememberedEntryKey)
        let binding = Qwen4Binding(transport: OfflineTransport(), defaults: defaults)
        XCTAssertEqual(binding.descriptor, descriptor)

        let unrecognized = ModelDescriptor(
            id: .discoveredHuggingFaceRepository(published.repoID),
            displayName: "Qwen4-35B-A3B-oQ4e", architecture: .unrecognized, layout: .unrecognized,
            source: .huggingFaceRepo(published), payloadBytes: 1, metadataBytes: 1,
            payloadFileCount: 1, metadataFileCount: 1, largestFileBytes: 1,
            minimumBudgetBytes: nil, runner: .none, licenseName: "unstated",
            licenseAcknowledgementRequired: true, notes: [])
        let snapshot = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: [CatalogFixtures.deepseekV41Flash.descriptor, unrecognized])
        XCTAssertEqual(
            binding.applying(to: snapshot).models.map(\.id), [.deepseekV41Flash, .qwen4_35BA3B])
        let entry = AppCatalogAdapter.entry(from: descriptor)
        XCTAssertEqual(entry.index.layers, 40)
        XCTAssertEqual(entry.architectureSubtitle, "Qwen4 MoE")

        // The former stand-in, or another commit, is not the publication.
        let encoded = try XCTUnwrap(String(data: JSONEncoder().encode(descriptor), encoding: .utf8))
        for (from, to) in [
            (published.repoID, "unpublished/Qwen4-35B-A3B-oQ4e-minirun"),
            (published.revision, String(repeating: "b", count: 40)),
        ] {
            let other = encoded.replacingOccurrences(
                of: from.replacingOccurrences(of: "/", with: "\\/"),
                with: to.replacingOccurrences(of: "/", with: "\\/"))
            XCTAssertNotEqual(other, encoded, to)
            defaults.set(Data(other.utf8), forKey: Qwen4Binding.rememberedEntryKey)
            XCTAssertNil(Qwen4Binding.remembered(in: defaults), to)
        }
    }

    /// A catalogue refresh leaves a model that starts at Balanced without a
    /// stored default, so its default is still derived from its ladder: a
    /// refresh that carried Qwen4 used to store its floor, and a new chat
    /// opened below what it needs.
    func testARefreshStoresNoDefaultForAModelThatStartsAtBalanced() async throws {
        let entries = CatalogFixtures.all + [CatalogFixtures.qwen4]
        let snapshot = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live, models: entries.map(\.descriptor))
        let model = AppModel(
            entries: entries, catalogSnapshot: snapshot,
            catalogService: ModelCatalog(
                live: StaticCatalogSource(snapshot: snapshot), bundled: snapshot, cache: nil),
            runtimes: .product, store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false, downloadServices: .preview(entries: entries),
            startDiscovery: false)
        await model.refreshCatalog()
        XCTAssertNil(model.catalogError)
        for id in [ModelID.qwen4_35BA3B, .deepseekV41Flash, .deepseekV4Flash] {
            XCTAssertNil(model.defaults.budget(for: id), id.rawValue)
        }
        XCTAssertNotNil(model.defaults.budget(for: .kimiK3))
    }
}

/// Refuses every request: the Hub cannot be reached.
private struct OfflineTransport: HTTPTransport {
    func data(for request: HTTPRequest) async throws -> HTTPResponse {
        throw HTTPTransportError.notHTTP(url: request.url.absoluteString)
    }

    func download(_ request: HTTPRequest, into sink: HTTPDownloadSink) async throws
        -> HTTPResponse
    {
        throw HTTPTransportError.notHTTP(url: request.url.absoluteString)
    }
}

/// A catalogue source that answers with one snapshot.
private struct StaticCatalogSource: ModelCatalogSource {
    let snapshot: ModelCatalogSnapshot
    func fetch() async throws -> ModelCatalogSnapshot { snapshot }
}

private func XCTAssertThrowsErrorAsync<T>(
    _ expression: @autoclosure () async throws -> T, file: StaticString = #filePath,
    line: UInt = #line
) async {
    do {
        _ = try await expression()
        XCTFail("no error was thrown", file: file, line: line)
    } catch {}
}

/// A container of artifact A's shape, small, as published: the manifest the
/// builder seals and the licence beside it, no `index.json`. The tokenizer is
/// a stand-in of the official file's size, recorded under the official
/// digest, which is what the identity gate reads.
enum Qwen4ContainerFixture {
    static func write(into container: URL) throws {
        let payload: [(String, Data)] = [
            ("layer00/layer00-deterministic.bin", Data(repeating: 1, count: 64)),
            ("layer00/layer00-gate.tile", Data(repeating: 2, count: 32)),
            ("global00/global00-head.tile", Data(repeating: 3, count: 48)),
            ("ple01/ple01-ngram.rowpage", Data(repeating: 4, count: 16)),
        ]
        let config = Data("{\"model_type\": \"qwen4_moe\"}\n".utf8)
        let tokenizer = Data(count: Qwen4Tokenizer.tiktokenModelBytes)
        for (path, data) in payload + [("config.json", config), ("tiktoken.model", tokenizer)] {
            let url = container.appendingPathComponent(path)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url)
        }
        func record(_ data: Data) -> [String: Any] {
            ["bytes": data.count, "sha256": FileDigestComputer.sha256(of: data)]
        }
        let manifest: [String: Any] = [
            "format": "qwen4_moe_container",
            "source": [
                "repo": Qwen4Publication.sourceRepository,
                "revision": Qwen4Publication.sourceRevision,
            ],
            "files": Dictionary(uniqueKeysWithValues: payload.map { ($0.0, record($0.1)) }),
            "metadata_files": [
                "config.json": record(config),
                "tiktoken.model": [
                    "bytes": Qwen4Tokenizer.tiktokenModelBytes,
                    "sha256": Qwen4Tokenizer.tiktokenModelSHA256,
                ],
            ],
        ]
        try JSONSerialization.data(withJSONObject: manifest).write(
            to: container.appendingPathComponent("manifest.json"))
        try Data("Apache License, Version 2.0\n".utf8).write(
            to: container.appendingPathComponent("LICENSE"))
    }

    /// The container's files as the Hub lists a published tree.
    static func publishedTree(of container: URL) throws -> [RepoFile] {
        let enumerator = try XCTUnwrap(
            FileManager.default.enumerator(
                at: container, includingPropertiesForKeys: [.isRegularFileKey],
                options: [.skipsHiddenFiles]))
        let base = container.resolvingSymlinksInPath().standardizedFileURL.path
        var files: [RepoFile] = []
        for case let url as URL in enumerator
        where try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true {
            let path = String(
                url.resolvingSymlinksInPath().standardizedFileURL.path.dropFirst(base.count + 1))
            let data = try Data(contentsOf: url)
            files.append(
                RepoFile(
                    path: path, sizeBytes: UInt64(data.count),
                    digest: .sha256(hex: FileDigestComputer.sha256(of: data)),
                    isPayload: !path.hasSuffix(".json") && !path.hasSuffix(".model")
                        && path != "LICENSE"))
        }
        return files.sorted { $0.path < $1.path }
    }
}

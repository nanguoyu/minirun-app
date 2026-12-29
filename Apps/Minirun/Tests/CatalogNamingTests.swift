import Foundation
import MinirunKit
import XCTest

@testable import MinirunApp

/// What the screens are allowed to call a model.
///
/// The review that produced these tests was blunt: the app was showing
/// `K3-flagship` where it meant Kimi K3. Internal identifiers are for code, and
/// a person reading a model list is entitled to the name the model is published
/// under. These pin that, in both the app's preview catalog and the kit's
/// bundled one, so a future edit to either cannot quietly reintroduce a
/// codename.
final class CatalogNamingTests: XCTestCase {

    /// The names the product uses, by identity.
    private static let expected: [ModelID: String] = [
        .kimiK3: "Kimi K3 (4-bit)",
        .deepseekV4Flash: "DeepSeek V4 Flash (4-bit)",
        .deepseekV41Flash: "DeepSeek V4.1 Flash (4-bit)",
        .deepseekV41Flash_GSQRCO: "DeepSeek V4.1 Flash (2-bit)",
        .minimaxH3: "MiniMax H3 (8-bit)",
        .qwen4_35BA3B_GSQRCO: "Qwen4 35B-A3B (3-bit)",
    ]

    func testEveryModelIsShownUnderItsRealName() throws {
        for (id, name) in Self.expected {
            let entry = try XCTUnwrap(CatalogFixtures.entry(id), "no fixture for \(id.rawValue)")
            XCTAssertEqual(entry.descriptor.displayName, name)
        }
        XCTAssertEqual(CatalogFixtures.all.count, Self.expected.count)
    }

    /// Two builds of one model differ by their bit width, so every name states it.
    func testEveryNameStatesItsBitWidth() {
        let names = ModelCatalog.bundled.models.map(\.displayName)
            + ModelCatalog.bundled.retained.map(\.descriptor.displayName)
            + CatalogFixtures.all.map(\.descriptor.displayName)
            + [Qwen4Publication.displayName]
        for name in names {
            XCTAssertNotNil(
                name.range(of: #"\([0-9]-bit[,)]"#, options: .regularExpression), name)
        }
    }

    /// A list saved before the names stated the bit width shows them all the same.
    func testASavedListTakesThisBuildsNames() throws {
        let listed = ModelCatalog.bundled.models + ModelCatalog.bundled.retained.map(\.descriptor)
        for descriptor in listed {
            var saved = try XCTUnwrap(
                JSONSerialization.jsonObject(with: MinirunKitJSON.encoder().encode(descriptor))
                    as? [String: Any])
            saved["displayName"] = "An earlier name"
            let snapshot = ModelCatalogSnapshot(
                generatedAt: Date(), origin: .live,
                models: [
                    try MinirunKitJSON.decoder().decode(
                        ModelDescriptor.self, from: JSONSerialization.data(withJSONObject: saved))
                ])
            XCTAssertEqual(ProductCatalogPolicy.applying(to: snapshot).models, [descriptor])
        }
    }

    /// The kit ships its own catalog and the app ships a preview one. They are
    /// two files, and a name that disagreed between them would show one thing
    /// in the model list and another on a discovered artifact's pill.
    func testTheBundledCatalogAgreesWithThePreviewCatalog() throws {
        for (id, name) in Self.expected {
            let descriptor = try XCTUnwrap(
                ModelCatalog.bundled.descriptor(id), "no bundled descriptor for \(id.rawValue)")
            XCTAssertEqual(descriptor.displayName, name)
        }
    }

    /// A codename is a codename wherever it appears. `K3-flagship` is the one
    /// that shipped; the id spellings are the ones that could next.
    func testNoDisplayNameIsAnInternalIdentifier() {
        for entry in CatalogFixtures.all {
            let name = entry.descriptor.displayName
            XCTAssertFalse(
                name.lowercased().contains("flagship"),
                "\(name) is a codename, not a model name")
            XCTAssertNotEqual(name, entry.id.rawValue)
            XCTAssertFalse(name.contains("-minirun"), "\(name) names a repack, not a model")
        }
    }

    func testCatalogPublisherMarksUseKnownModelIdentityFirst() {
        XCTAssertEqual(
            ModelPublisherIdentity.resolve(
                modelID: .kimiK3, displayName: "unrelated", repositoryID: nil),
            .kimi)
        XCTAssertEqual(
            ModelPublisherIdentity.resolve(
                modelID: .deepseekV4Flash, displayName: "unrelated", repositoryID: nil),
            .deepSeek)
        XCTAssertEqual(
            ModelPublisherIdentity.resolve(
                modelID: .deepseekV41Flash_GSQRCO, displayName: "unrelated", repositoryID: nil),
            .deepSeek)
        XCTAssertEqual(
            ModelPublisherIdentity.resolve(
                modelID: .qwen4_35BA3B_GSQRCO, displayName: "unrelated", repositoryID: nil),
            .qwen)
        XCTAssertEqual(
            ModelPublisherIdentity.resolve(
                modelID: .minimaxH3, displayName: "unrelated", repositoryID: nil),
            .miniMax)
    }

    func testNewPublishedModelsUseOnlyUnambiguousBrandTokens() {
        let discovered = ModelID.discoveredHuggingFaceRepository(
            "nanguoyu/Qwen3.8-2.4T-A95B-minirun")
        XCTAssertEqual(
            ModelPublisherIdentity.resolve(
                modelID: discovered,
                displayName: "Qwen3.8-2.4T-A95B",
                repositoryID: "nanguoyu/Qwen3.8-2.4T-A95B-minirun"),
            .qwen)
        XCTAssertEqual(
            ModelPublisherIdentity.resolve(
                modelID: ModelID("future-model"),
                displayName: "Future Model",
                repositoryID: "nanguoyu/future-model-minirun"),
            .unknown)
        XCTAssertEqual(ModelPublisherIdentity.kimi.publisherName, "Moonshot AI")
        XCTAssertNil(ModelPublisherIdentity.unknown.assetName)
    }

    /// One compact subtitle, and it says which build of the model this is —
    /// which is the fact a name alone cannot carry.
    func testTheSubtitleNamesWhereTheBytesComeFrom() throws {
        let k3 = try XCTUnwrap(CatalogFixtures.entry(.kimiK3))
        XCTAssertEqual(k3.provenanceSubtitle, "nanguoyu/Kimi-K3-minirun")

        // No published model is built locally today, but the branch still
        // exists and must name the tool rather than invent a repository line.
        let locallyBuilt = CatalogEntry(
            descriptor: locallyBuiltDescriptor(),
            index: k3.index, memory: k3.memory, terms: k3.terms,
            architectureSubtitle: k3.architectureSubtitle)
        XCTAssertEqual(
            locallyBuilt.provenanceSubtitle, "built locally by Tools/local_containers")
    }

    /// The first section is named for the device; no summary line counts
    /// models or drives above it.
    func testTheFirstSectionIsNamedForTheDevice() {
        XCTAssertEqual(ModelCatalogPresentation.localTitle(device: "iPhone"), "On This iPhone")
        XCTAssertEqual(ModelCatalogPresentation.localTitle(device: "Mac"), "On This Mac")
    }

    /// A row says the size, and when the device cannot use the model, why,
    /// in a few words.
    func testARowSaysTheSizeAndWhyADeviceCannotUseTheModel() {
        let refused = PlatformFitness(
            verdict: .refused, reason: "not enough memory", requiredFreeBytes: 1,
            headroomBytes: 1)
        let limit = ModelRowLine.limit(refused, minimumBytes: 8_000_000_000)
        XCTAssertEqual(limit, "needs \(MRFormat.size(8_000_000_000)) of memory")
        XCTAssertEqual(
            ModelRowLine.resolve(size: 1_560_000_000_000, phase: nil, copy: nil, limit: limit)
                .spoken,
            "1.56 TB, needs \(MRFormat.size(8_000_000_000)) of memory")

        let noRunner = PlatformFitness(
            verdict: .noRunner, reason: "", requiredFreeBytes: 1, headroomBytes: nil)
        XCTAssertEqual(ModelRowLine.limit(noRunner, minimumBytes: nil), "not supported yet")

        for verdict in [PlatformFitness.Verdict.runnable, .runnableWithCaveats] {
            let fitness = PlatformFitness(
                verdict: verdict, reason: "", requiredFreeBytes: 1, headroomBytes: 1)
            XCTAssertNil(ModelRowLine.limit(fitness, minimumBytes: 1))
        }
        XCTAssertEqual(
            ModelRowLine.resolve(size: 34_400_000_000, phase: nil, copy: .ready),
            ModelRowLine(text: "34.4 GB"))
    }

    /// What needs the person is one orange word group after the size.
    func testWhatNeedsThePersonIsOneOrangeWordGroupAfterTheSize() {
        let size: UInt64 = 34_400_000_000
        XCTAssertEqual(
            ModelRowLine.resolve(size: size, phase: nil, copy: .needsCheck),
            ModelRowLine(text: "34.4 GB", attention: "needs a file check"))
        XCTAssertEqual(
            ModelRowLine.resolve(size: size, phase: nil, copy: .driveAway(drive: "K3NVME")),
            ModelRowLine(text: "34.4 GB", attention: "K3NVME not connected"))
        XCTAssertEqual(
            ModelRowLine.resolve(size: size, phase: nil, copy: .incomplete),
            ModelRowLine(text: "34.4 GB", attention: "incomplete"))
        XCTAssertEqual(
            ModelRowLine.resolve(size: size, phase: .failed(bytes: nil, total: 0), copy: nil),
            ModelRowLine(text: "34.4 GB", attention: "download failed"))
        // Lower case after the size's comma, as "64.0 GB, not supported yet";
        // a drive's name keeps its own case, and a line with no size starts
        // with a capital.
        let stopped = { (cause: DownloadStopCause) in
            ModelRowLine.resolve(
                size: size, phase: .interrupted(bytes: nil, total: 0, cause: cause), copy: nil,
                device: "iPhone")
        }
        XCTAssertEqual(
            stopped(.noInternet),
            ModelRowLine(text: "34.4 GB", attention: "no internet connection"))
        XCTAssertEqual(
            stopped(.tooHot), ModelRowLine(text: "34.4 GB", attention: "this iPhone is too hot"))
        XCTAssertEqual(
            stopped(.driveDisconnected(drive: "K3NVME", isBack: false)),
            ModelRowLine(text: "34.4 GB", attention: "K3NVME not connected"))
        XCTAssertEqual(
            stopped(.driveFull(drive: "K3NVME", short: 1)),
            ModelRowLine(text: "34.4 GB", attention: "K3NVME is full"))
        XCTAssertEqual(
            ModelRowLine.resolve(size: nil, phase: nil, copy: .needsCheck),
            ModelRowLine(text: "", attention: "Needs a file check"))
    }

    /// A download replaces the line with its own words and puts a ring
    /// beside the row.
    func testADownloadReplacesTheLineAndShowsARing() {
        let downloading = ModelRowLine.resolve(
            size: 517_000_000_000,
            phase: .downloading(bytes: 47_600_000_000, total: 517_000_000_000, secondsLeft: 14_400),
            copy: nil)
        XCTAssertEqual(downloading.text, "Downloading, about 4 hours left")
        XCTAssertNil(downloading.attention)
        XCTAssertEqual(try XCTUnwrap(downloading.ring), 47.6 / 517, accuracy: 0.001)

        let paused = ModelRowLine.resolve(
            size: 64_000_000_000, phase: .paused(bytes: 32_500_000_000, total: 64_000_000_000),
            copy: nil)
        XCTAssertEqual(
            paused,
            ModelRowLine(
                text: "Paused, 32.50 GB of 64.0 GB"))

        let checking = ModelRowLine.resolve(
            size: 1, phase: .checking(checked: 1, total: 3, fraction: 0.33), copy: nil)
        XCTAssertEqual(checking.text, "Checking files…")
        XCTAssertEqual(checking.ring, 0.33)

        let updating = ModelRowLine.resolve(
            size: 1, phase: nil, copy: .ready, update: .updating(bytes: 1, total: 4))
        XCTAssertEqual(updating, ModelRowLine(text: "Updating", ring: 0.25))
    }

    /// Each state of a copy's update is one line, in the download's words:
    /// plain while it moves or waits, one orange group when it needs the
    /// person, and nothing for a copy on a drive that is away.
    func testEachUpdateStateIsOneLine() {
        let size: UInt64 = 34_400_000_000
        func line(_ update: ModelUpdateState, copy: ModelCopyState = .ready, started: Bool = false)
            -> ModelRowLine
        {
            ModelRowLine.resolve(
                size: size, phase: nil, copy: copy, update: update, updateStarted: started)
        }
        XCTAssertEqual(
            line(.available(bytes: 512_000_000, files: 3)),
            ModelRowLine(text: "34.4 GB, update available"))
        XCTAssertEqual(
            line(.available(bytes: 512_000_000, files: 3), copy: .needsCheck),
            ModelRowLine(text: "34.4 GB, update available"),
            "the page offers the update before a file check, and so does the row")
        XCTAssertEqual(
            line(.paused(bytes: 1, total: 4)), ModelRowLine(text: "Update paused"))
        XCTAssertEqual(
            line(.unfinished(bytes: 1, files: 2), copy: .needsCheck),
            ModelRowLine(text: "34.4 GB", attention: "update didn't finish"))
        XCTAssertEqual(
            line(.failed("HTTP 403", reason: .refusedByServer), started: true),
            ModelRowLine(text: "34.4 GB", attention: "update failed"))
        XCTAssertEqual(
            line(.failed("offline")), ModelRowLine(text: "34.4 GB"),
            "a failed look for an update is not a failed update")
        XCTAssertEqual(
            line(.paused(bytes: 1, total: 4), copy: .driveAway(drive: "K3NVME")),
            ModelRowLine(text: "34.4 GB", attention: "K3NVME not connected"))
    }

    /// A failed download names its reason in the notice's one sentence when
    /// the engine gave one; the row keeps its two words.
    func testAFailedDownloadSaysWhyWhenItKnows() {
        let cases: [(TransferFailureReason?, String)] = [
            (nil, "Download failed."),
            (.fileNotOnServer, "Download failed because a file is missing from the server."),
            (.refusedByServer, "Download failed because the server refused it."),
            (.notEnoughSpace(needed: nil), "Download failed because there isn't enough space."),
            (
                .notEnoughSpace(needed: 6_200_000_000),
                "Download failed because it needs \(MRFormat.size(6_200_000_000)) more space."
            ),
            (.folderGone, "Download failed because its folder was moved or deleted."),
        ]
        for (reason, sentence) in cases {
            let phase = DownloadPhase.failed(bytes: nil, total: 0, reason: reason)
            XCTAssertEqual(DownloadWords.notice(phase)?.text, sentence)
            XCTAssertEqual(DownloadWords.rowLine(phase).text, "Download failed")
        }
        XCTAssertEqual(
            TransferFailureReason(.transport(status: 404, path: "a", attempt: 1)), .fileNotOnServer)
        XCTAssertEqual(
            TransferFailureReason(.transport(status: 403, path: "a", attempt: 1)), .refusedByServer)
        XCTAssertEqual(TransferFailureReason(.scopeLost(path: "a")), .folderGone)
        XCTAssertEqual(
            TransferFailureReason(
                .destinationNotWritable(path: "a", reason: "No such file or directory")),
            .folderGone)
        XCTAssertEqual(
            TransferFailureReason(
                .insufficientFreeSpace(
                    needBytes: 10, headroomBytes: 2, availableBytes: 4, volume: nil)),
            .notEnoughSpace(needed: 8))
        XCTAssertNil(TransferFailureReason(.digestUnavailable(path: "a")))
        XCTAssertEqual(
            TransferFailureReason(error: NSError(domain: NSPOSIXErrorDomain, code: Int(ENOENT))),
            .folderGone)
    }

    /// The page's state follows the disk: a copy that is not checked asks
    /// for a check, and a checked copy this version cannot chat with says so
    /// and offers no button.
    func testThePageStateFollowsTheCopyAndWhatThisVersionCanDo() {
        typealias Facts = ModelPagePresentation.Facts
        XCTAssertEqual(ModelPagePresentation.state(Facts(copy: .needsCheck)), .needsCheck)
        XCTAssertEqual(
            ModelPagePresentation.primary(for: .needsCheck), .checkFiles)

        let cannotChat = UserNotice.cannotChatYet(model: "MiniMax H3")
        let state = ModelPagePresentation.state(Facts(copy: .ready, cannotChat: cannotChat))
        XCTAssertEqual(state, .readyCannotChat(cannotChat))
        XCTAssertNil(ModelPagePresentation.primary(for: state))
        XCTAssertEqual(
            ModelPagePresentation.notice(for: state, model: "MiniMax H3")?.text,
            "This version of Minirun can't chat with MiniMax H3 yet.")
    }

    /// Models is one list: the models on this device, then the ones available
    /// to download. There is no sheet, no summary, no Sort.
    func testModelsIsOneListWithTwoSections() throws {
        let appRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let source = try String(
            contentsOf: appRoot.appendingPathComponent("Sources/Screens/ModelCatalogView.swift"),
            encoding: .utf8)

        XCTAssertTrue(source.contains("ModelCatalogPresentation.localTitle("))
        XCTAssertTrue(source.contains("Text(\"Available\")"))
        XCTAssertTrue(source.contains("model.localEntriesForPresentation"))
        XCTAssertTrue(source.contains("model.publishedModelsForPresentation"))
        XCTAssertTrue(source.contains("refreshPublishedModelsIfNeeded"))
        XCTAssertTrue(source.contains("Button(\"Add Existing Folder…\""))
        XCTAssertTrue(source.contains("Button(\"Refresh Model List\""))
        XCTAssertFalse(source.contains("Download Models"))
        XCTAssertFalse(source.contains(".sheet("))
        XCTAssertFalse(source.contains("catalogSort"))
        XCTAssertFalse(source.contains("StatusChip("))
        XCTAssertFalse(source.contains("refreshCatalog()"))
    }

    func testSearchMatchesAModelByAnyOfItsNames() {
        let k3 = CatalogFixtures.kimiK3
        let names = [k3.descriptor.displayName, k3.id.rawValue, k3.descriptor.source.repo!.repoID]
        XCTAssertTrue(ModelCatalogPresentation.matches("kimi", names: names))
        XCTAssertTrue(ModelCatalogPresentation.matches("nanguoyu", names: names))
        XCTAssertTrue(ModelCatalogPresentation.matches("  ", names: names))
        XCTAssertFalse(ModelCatalogPresentation.matches("minimax", names: names))
    }

    func testTheModelPageCarriesNoRunHistory() throws {
        let appRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let detail = try String(
            contentsOf: appRoot.appendingPathComponent("Sources/Screens/ModelDetailView.swift"),
            encoding: .utf8)
        let dial = try String(
            contentsOf: appRoot.appendingPathComponent("Sources/Screens/MemoryDialView.swift"),
            encoding: .utf8)

        XCTAssertFalse(detail.contains("Recent runs"))
        XCTAssertFalse(detail.contains("history(for:"))
        XCTAssertFalse(detail.contains("Download another copy"))
        XCTAssertFalse(dial.contains("Projected speed"))
        XCTAssertFalse(dial.contains("ProjectionStrip("))
    }

    /// Product rows are keyed by the kit snapshot, not by the preview
    /// fixtures. K3 makes the distinction observable: the bundled descriptor
    /// carries the repository's own licence tag, while the preview fixture
    /// carries the App's shorter product wording for the same model.
    func testTheProductAdapterTakesItsSetAndDescriptorsFromTheKitSnapshot() {
        let snapshot = ModelCatalog.bundled
        let entries = AppCatalogAdapter.entries(from: snapshot)

        XCTAssertEqual(entries.map(\.descriptor), snapshot.models)
        XCTAssertEqual(
            entries.first { $0.id == .kimiK3 }?.descriptor.licenseName,
            "other (repository tag license:other; see the repository LICENSE)")
        XCTAssertNotEqual(
            entries.first { $0.id == .kimiK3 }?.descriptor.licenseName,
            CatalogFixtures.kimiK3.descriptor.licenseName)
    }

    /// A future descriptor must become a row without being added to
    /// `CatalogFixtures.all`. App-only geometry may be unknown; catalog facts
    /// must still survive field for field.
    func testTheProductAdapterAcceptsADescriptorWithNoPreviewFixture() throws {
        let id = ModelID("future-model")
        let descriptor = ModelDescriptor(
            id: id,
            displayName: "Future Model",
            architecture: .deepseekV4FlashMoE,
            layout: .v4FlashUnitBundle,
            source: .locallyBuilt(tool: "future-tool"),
            payloadBytes: 123,
            metadataBytes: 7,
            payloadFileCount: 3,
            metadataFileCount: 1,
            largestFileBytes: 100,
            minimumBudgetBytes: nil,
            runner: .none,
            licenseName: "test",
            licenseAcknowledgementRequired: false,
            notes: [])
        let snapshot = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .cached, models: [descriptor])

        let entry = try XCTUnwrap(AppCatalogAdapter.entries(from: snapshot).only)
        XCTAssertEqual(entry.descriptor, descriptor)
        XCTAssertEqual(entry.index.files, 3)
        XCTAssertEqual(entry.index.bytes, 123)
        XCTAssertNil(CatalogFixtures.entry(id))
    }

    func testProductCatalogKeepsEveryOwnedHFContainerIncludingUnsupportedH3() throws {
        let futureID = ModelID.discoveredHuggingFaceRepository(
            "nanguoyu/Future-Chat-minirun")
        let future = ModelDescriptor(
            id: futureID,
            displayName: "Future Chat",
            architecture: .unrecognized,
            layout: .unrecognized,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: "nanguoyu/Future-Chat-minirun",
                    revision: String(repeating: "f", count: 40))),
            payloadBytes: 123,
            metadataBytes: 7,
            payloadFileCount: 3,
            metadataFileCount: 1,
            largestFileBytes: 100,
            minimumBudgetBytes: nil,
            runner: .none,
            licenseName: "test",
            licenseAcknowledgementRequired: false,
            notes: [])
        let raw = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: [
                CatalogFixtures.kimiK3.descriptor,
                CatalogFixtures.deepseekV4Flash.descriptor,
                CatalogFixtures.deepseekV41Flash.descriptor,
                CatalogFixtures.minimaxH3.descriptor,
                locallyBuiltDescriptor(),
                future,
            ])

        let product = ProductCatalogPolicy.applying(to: raw)

        XCTAssertEqual(
            product.models.map(\.id),
            [.kimiK3, .deepseekV4Flash, .deepseekV41Flash, .minimaxH3, futureID])
        XCTAssertNotNil(product.descriptor(.deepseekV4Flash))
        XCTAssertNotNil(product.descriptor(.minimaxH3))
        XCTAssertNotNil(product.descriptor(futureID))
    }

    #if DEBUG
        @MainActor
        func testReviewPreviewMatchesTheCurrentChatProductScope() {
            let model = AppModel.preview()

            XCTAssertEqual(
                model.entries.map(\.id),
                [
                    .kimiK3, .deepseekV4Flash, .deepseekV41Flash, .deepseekV41Flash_GSQRCO,
                    .minimaxH3, .qwen4_35BA3B_GSQRCO, .qwen4_35BA3B,
                ])
            XCTAssertNotNil(model.entry(.minimaxH3))
            XCTAssertNil(model.capabilities(for: .minimaxH3))
        }
    #endif

    func testTheProductAdapterKeepsCompatibleGeometryAcrossRepositoryUpdates() throws {
        let known = CatalogFixtures.kimiK3.descriptor
        let moved = ModelDescriptor(
            id: known.id, displayName: known.displayName,
            architecture: known.architecture, layout: known.layout,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: try XCTUnwrap(known.source.repo).repoID,
                    revision: String(repeating: "b", count: 40))),
            payloadBytes: known.payloadBytes, metadataBytes: known.metadataBytes,
            payloadFileCount: known.payloadFileCount,
            metadataFileCount: known.metadataFileCount,
            largestFileBytes: known.largestFileBytes,
            minimumBudgetBytes: known.minimumBudgetBytes,
            runner: known.runner, licenseName: known.licenseName,
            licenseAcknowledgementRequired: known.licenseAcknowledgementRequired,
            notes: known.notes)

        let adapted = AppCatalogAdapter.entry(from: moved)

        XCTAssertEqual(adapted.descriptor, moved)
        XCTAssertEqual(adapted.memory.census, CatalogFixtures.kimiK3.memory.census)
        XCTAssertEqual(
            adapted.memory.expertPoolBytes, CatalogFixtures.kimiK3.memory.expertPoolBytes)
        XCTAssertEqual(
            adapted.memory.workingSetReserveBytes,
            CatalogFixtures.kimiK3.memory.workingSetReserveBytes)
        XCTAssertEqual(
            adapted.memory.onRecordMinimumBudgetBytes,
            CatalogFixtures.kimiK3.memory.onRecordMinimumBudgetBytes)
        XCTAssertEqual(adapted.memory.provenance, .declaredByIndex)
        XCTAssertEqual(adapted.terms, CatalogFixtures.kimiK3.terms)
        XCTAssertFalse(adapted.terms.isMeasuredHere)
    }

    @MainActor
    func testTheDefaultAppModelStartsWithNoVisiblePresetCatalog() {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunCatalogTest-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = AppModel(
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: []),
            seedRecordedRuns: false,
            startDiscovery: false)

        XCTAssertEqual(model.snapshot.origin, .bundled)
        XCTAssertTrue(model.snapshot.models.isEmpty)
        XCTAssertTrue(model.entries.isEmpty)
        XCTAssertTrue(model.catalogEntriesForPresentation.isEmpty)
        XCTAssertTrue(model.isAwaitingInitialCatalog)
        XCTAssertTrue(model.assessments.catalogModelIDs.isEmpty)
    }

    @MainActor
    func testCatalogRunnerMetadataCannotMakeAnyUnlinkedHuggingFaceRuntimeLookRunnable() {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunFitnessTest-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let entries = CatalogFixtures.all.filter { $0.descriptor.source.repo != nil }
        let snapshot = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: entries.map(\.descriptor))
        let model = AppModel(
            entries: entries, catalogSnapshot: snapshot,
            runtimes: ModelRuntimeRegistry(),
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: entries),
            seedRecordedRuns: false, startDiscovery: false)

        XCTAssertEqual(entries.count, 6)
        XCTAssertEqual(CatalogFixtures.kimiK3.descriptor.runner, .decodeRunner)
        for entry in entries {
            let fitness = model.effectiveProductFitness(for: entry)
            XCTAssertFalse(model.hasVerifiedRuntime(for: entry.id))
            XCTAssertEqual(fitness.verdict, .noRunner)
            XCTAssertTrue(fitness.reason.contains("can't chat with"), fitness.reason)
            XCTAssertEqual(fitness.requiredFreeBytes, entry.descriptor.totalBytes)
            XCTAssertNil(fitness.headroomBytes)
            // The row's few words for a model this build cannot chat with.
            XCTAssertEqual(
                ModelRowLine.limit(fitness, minimumBytes: nil), "not supported yet")
        }
    }

    @MainActor
    func testReviewCatalogCannotFetchOrWriteTheProductCache() async {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunReviewCatalog-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = CatalogFetchSpy(snapshot: CatalogFixtures.snapshot.labelled(.live))
        let cache = CatalogCacheSpy()
        let model = AppModel(
            entries: CatalogFixtures.all,
            catalogSnapshot: CatalogFixtures.snapshot,
            catalogService: ModelCatalog(
                live: source, bundled: CatalogFixtures.snapshot, cache: cache),
            catalogCache: cache,
            allowsLiveCatalogRefresh: false,
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: CatalogFixtures.all),
            seedRecordedRuns: false,
            startDiscovery: false)

        await model.refreshCatalog()

        XCTAssertEqual(source.fetchCount, 0)
        XCTAssertEqual(cache.saveCount, 0)
        XCTAssertEqual(model.snapshot, CatalogFixtures.snapshot)
    }

    @MainActor
    func testLiveLaunchFetchesCatalogOnceAndConcurrentModelsAppearanceDoesNotDuplicateIt()
        async throws
    {
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
        let gate = CatalogFetchGate()
        let source = BlockingCatalogSource(
            snapshot: CatalogFixtures.snapshot.labelled(.live), gate: gate)
        let defaults = UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!
        let model = AppModel.live(
            userDefaults: defaults,
            catalogService: ModelCatalog(live: source, bundled: empty, cache: nil),
            conversationFactory: { .ephemeral() },
            downloadServicesFactory: { _ in .unavailable("test download service") },
            storageFactory: {
                StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
            },
            startDiscovery: false)

        await gate.waitUntilEntered()
        XCTAssertEqual(source.listCount, 1)
        XCTAssertEqual(source.fetchCount, 0)
        XCTAssertTrue(model.isAwaitingInitialCatalog)
        await model.refreshPublishedModels()
        XCTAssertEqual(source.listCount, 1)

        await gate.release()
        for _ in 0..<200 {
            if !model.isAwaitingInitialCatalog { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertEqual(source.listCount, 1)
        XCTAssertEqual(source.fetchCount, 0)
        XCTAssertEqual(model.snapshot.origin, .bundled)
        XCTAssertFalse(model.isAwaitingInitialCatalog)
        // `entries` is the recognition table and is bundled until a live
        // response lands. What must stay empty is the storefront: a bundled
        // descriptor can name an artifact on the disk, and cannot claim that a
        // repository is published.
        XCTAssertTrue(model.catalogEntriesForPresentation.isEmpty)
        XCTAssertEqual(
            model.publishedModelsForPresentation.map(\.id),
            CatalogFixtures.snapshot.models.filter { $0.source.repo != nil }
                .sorted { $0.displayName < $1.displayName }.map(\.id))
    }

    @MainActor
    func testLiveLaunchUsesARecentSavedCatalogWithoutTouchingTheNetwork() async throws {
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
        let cached = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: CatalogFixtures.snapshot.models)
        let cache = StaticCatalogCache(snapshot: cached)
        let source = CatalogFetchSpy(snapshot: CatalogFixtures.snapshot.labelled(.live))
        let defaults = UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!
        let model = AppModel.live(
            userDefaults: defaults,
            catalogService: ModelCatalog(live: source, bundled: empty, cache: cache),
            catalogCache: cache,
            conversationFactory: { .ephemeral() },
            downloadServicesFactory: { _ in .unavailable("test download service") },
            storageFactory: {
                StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
            },
            startDiscovery: false)

        XCTAssertEqual(model.snapshot.origin, .cached)
        XCTAssertEqual(
            model.entries.map(\.id),
            AppCatalogAdapter.entries(from: ProductCatalogPolicy.applying(to: cached)).map(\.id))
        XCTAssertFalse(model.isAwaitingInitialCatalog)
        for _ in 0..<20 { await Task.yield() }
        XCTAssertEqual(source.fetchCount, 0)
    }

    @MainActor
    func testFindModelsRefreshesOnlyTheLightweightListOncePerLaunch() async throws {
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
        let cached = CatalogFixtures.snapshot.labelled(.live)
        let cache = StaticCatalogCache(snapshot: cached)
        let source = CatalogFetchSpy(snapshot: cached)
        let model = AppModel.live(
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            catalogService: ModelCatalog(live: source, bundled: empty, cache: cache),
            catalogCache: cache,
            conversationFactory: { .ephemeral() },
            downloadServicesFactory: { _ in .unavailable("test download service") },
            storageFactory: {
                StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
            },
            startDiscovery: false)

        await model.refreshPublishedModelsIfNeeded()
        await model.refreshPublishedModelsIfNeeded()

        XCTAssertEqual(source.listCount, 1)
        XCTAssertEqual(source.fetchCount, 0)
        XCTAssertEqual(model.publishedModelsOrigin, .live)
        XCTAssertEqual(model.publishedModelsForPresentation.count, 6)
        XCTAssertEqual(model.snapshot.origin, .cached)
    }

    @MainActor
    func testLiveLaunchKeepsAnOldSavedCatalogOfflineUntilExplicitRefresh() async throws {
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
        let cached = ModelCatalogSnapshot(
            generatedAt: Date(timeIntervalSince1970: 1),
            origin: .live,
            models: CatalogFixtures.snapshot.models)
        let cache = StaticCatalogCache(snapshot: cached)
        let source = CatalogFetchSpy(snapshot: CatalogFixtures.snapshot.labelled(.live))
        let defaults = UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!
        let model = AppModel.live(
            userDefaults: defaults,
            catalogService: ModelCatalog(live: source, bundled: empty, cache: cache),
            catalogCache: cache,
            conversationFactory: { .ephemeral() },
            downloadServicesFactory: { _ in .unavailable("test download service") },
            storageFactory: {
                StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
            },
            startDiscovery: false)

        XCTAssertEqual(model.snapshot.origin, .cached)
        XCTAssertFalse(model.entries.isEmpty)
        XCTAssertFalse(model.isAwaitingInitialCatalog)
        for _ in 0..<20 { await Task.yield() }
        XCTAssertEqual(source.fetchCount, 0)
        XCTAssertEqual(model.snapshot.origin, .cached)
    }

    @MainActor
    func testARecognizedLocalCopyThatOutgrewTheSavedTreeRequestsMetadataRefresh() throws {
        let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let cached = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .cached, models: [descriptor])
        let artifact = DiscoveredArtifact(
            rootPath: "/Volumes/Fixture/K3", locationPath: "/Volumes/Fixture",
            index: .unreadable, model: .kimiK3, displayName: "Kimi K3",
            bytesOnDisk: descriptor.totalBytes + 1,
            fileCount: descriptor.totalFileCount + 1,
            expectedFileCount: descriptor.totalFileCount,
            expectedBytes: descriptor.totalBytes,
            verification: .unverified, verifiedAt: nil, scannedAt: Date())
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: "/Volumes/Fixture", displayName: "Fixture",
                    isMounted: true, storageKey: nil, artifacts: [artifact], unreadable: [:],
                    scannedAt: Date())
            ],
            scannedAt: Date())

        XCTAssertTrue(
            AppModel.cachedCatalogNeedsRefresh(snapshot: cached, report: report))
        XCTAssertFalse(
            AppModel.cachedCatalogNeedsRefresh(
                snapshot: cached.labelled(.live), report: report),
            "a current live response must not loop merely because a folder has an extra file")

        let incomplete = DiscoveredArtifact(
            rootPath: artifact.rootPath, locationPath: artifact.locationPath,
            index: artifact.index, model: artifact.model, displayName: artifact.displayName,
            bytesOnDisk: descriptor.totalBytes - 1,
            fileCount: descriptor.totalFileCount - 1,
            expectedFileCount: descriptor.totalFileCount,
            expectedBytes: descriptor.totalBytes,
            verification: .unverified, verifiedAt: nil, scannedAt: Date())
        let incompleteReport = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: "/Volumes/Fixture", displayName: "Fixture",
                    isMounted: true, storageKey: nil, artifacts: [incomplete], unreadable: [:],
                    scannedAt: Date())
            ],
            scannedAt: Date())
        XCTAssertFalse(
            AppModel.cachedCatalogNeedsRefresh(snapshot: cached, report: incompleteReport),
            "a partial transfer is not evidence that the remote catalog changed")
    }

    @MainActor
    func testAListedNewCommitDoesNotReplaceMatchingCachedLocalAuthority() throws {
        let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let cached = ModelCatalogSnapshot(
            generatedAt: .distantPast, origin: .cached, models: [descriptor])
        let latest = PublishedModelReference(
            id: .kimiK3, displayName: descriptor.displayName,
            repository: HuggingFaceRepoRef(
                repoID: try XCTUnwrap(descriptor.source.repo?.repoID),
                revision: String(repeating: "f", count: 40)))
        XCTAssertNotEqual(latest.repository, descriptor.source.repo)
        let artifact = DiscoveredArtifact(
            rootPath: "/Volumes/Fixture/K3", locationPath: "/Volumes/Fixture",
            index: .unreadable, model: .kimiK3, displayName: descriptor.displayName,
            bytesOnDisk: descriptor.totalBytes, fileCount: descriptor.totalFileCount,
            expectedFileCount: descriptor.totalFileCount,
            expectedBytes: descriptor.totalBytes,
            verification: .fullyVerified, verifiedAt: Date(), scannedAt: Date())
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: "/Volumes/Fixture", displayName: "Fixture",
                    isMounted: true, storageKey: nil, artifacts: [artifact], unreadable: [:],
                    scannedAt: Date())
            ],
            scannedAt: Date())

        XCTAssertFalse(
            AppModel.publishedReferenceNeedsResolution(
                latest, snapshot: cached, report: report),
            "a list refresh must not turn a verified offline copy back into unverified")

        let empty = ModelCatalogSnapshot(
            generatedAt: .distantPast, origin: .bundled, models: [])
        XCTAssertTrue(
            AppModel.publishedReferenceNeedsResolution(
                latest, snapshot: empty, report: report),
            "a local artifact needs one tree resolution when no descriptor is cached")
    }

    /// 2026-08-15: a launch with no saved catalogue used an empty snapshot and
    /// scanned under it. An empty snapshot has a descriptor for nothing, so
    /// every verification lookup reached the ledger with no repository — which
    /// the ledger read as a mismatch and answered by deleting complete evidence
    /// for 1.7 TB of artifacts. The bundled catalogue is the recognition table
    /// this build was compiled with, and is what a first launch must scan under.
    @MainActor
    func testLiveLaunchWithoutASavedCatalogScansUnderTheBundledRecognitionTable() throws {
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
        let cache = EmptyCatalogCache()
        let source = CatalogFetchSpy(snapshot: CatalogFixtures.snapshot.labelled(.live))
        let model = AppModel.live(
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            catalogService: ModelCatalog(live: source, bundled: empty, cache: cache),
            catalogCache: cache,
            conversationFactory: { .ephemeral() },
            downloadServicesFactory: { _ in .unavailable("test download service") },
            storageFactory: {
                StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
            },
            startDiscovery: false)

        XCTAssertEqual(model.snapshot.origin, .bundled)
        XCTAssertFalse(
            model.snapshot.models.isEmpty,
            "a launch must never hold a catalogue that can recognize nothing")
        XCTAssertEqual(
            model.entries.map(\.id),
            AppCatalogAdapter.entries(
                from: ProductCatalogPolicy.applying(to: ModelCatalog.bundled)).map(\.id))
        XCTAssertEqual(model.assessments.catalogModelIDs, model.snapshot.models.map(\.id))

        // Recognition is not publication. Neither surface may show a row until
        // a live response has actually arrived.
        XCTAssertTrue(model.catalogEntriesForPresentation.isEmpty)
        XCTAssertTrue(model.publishedModelsForPresentation.isEmpty)
        XCTAssertEqual(model.publishedModelsOrigin, .bundled)
        XCTAssertTrue(model.isAwaitingInitialCatalog)
    }

    // MARK: A restored chat while Qwen4's entry is still being bound

    /// A first launch: the fast index has arrived, Qwen4's tree has not. Its
    /// entry is not in the list yet, so a restored Qwen4 chat is still
    /// loading, not a model this version "can't use"; a chat on a model the
    /// list already holds is not held by that wait. When the tree lands the
    /// chat has its name and its thinking control.
    @MainActor
    func testARestoredQwen4ChatLoadsUntilItsBindingLandsThenThinks() async throws {
        let gate = CatalogFetchGate()
        let launch = try FirstLaunch(qwen4Trees: GatedQwen4Hub(gate: gate))
        let model = launch.model
        XCTAssertNotNil(model.entry(launch.otherModel))

        await gate.waitUntilEntered()
        await model.refreshPublishedModels()
        XCTAssertNil(model.catalogError)
        XCTAssertFalse(model.isAwaitingInitialCatalog, "the fast index has arrived")
        XCTAssertNil(model.entry(.qwen4_35BA3B), "Qwen4's tree is still on its way")

        XCTAssertEqual(model.blockingNotice(for: launch.chat), .loadingModels)
        XCTAssertNotEqual(model.blockingNotice(for: launch.otherChat), .loadingModels)
        // What the chat screen's notice reads (`ConversationView`).
        XCTAssertTrue(model.isAwaitingCatalogEntry(for: .qwen4_35BA3B))
        XCTAssertFalse(model.isAwaitingCatalogEntry(for: launch.otherModel))

        await gate.release()
        for _ in 0..<300 where model.entry(.qwen4_35BA3B) == nil {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertNotNil(model.entry(.qwen4_35BA3B))
        XCTAssertFalse(model.isAwaitingCatalogEntry(for: .qwen4_35BA3B))
        XCTAssertEqual(
            model.blockingNotice(for: launch.chat)?.text,
            "Qwen4 35B-A3B (4-bit) isn't on this device.")
        XCTAssertFalse(model.thinkingLevels(for: .qwen4_35BA3B).isEmpty)
    }

    /// The same first launch with Qwen4's tree unreachable: once the binding
    /// has failed the list is settled without Qwen4, and the chat says so.
    @MainActor
    func testARestoredQwen4ChatSaysItCannotBeUsedOnceItsBindingFails() async throws {
        let gate = CatalogFetchGate()
        let launch = try FirstLaunch(qwen4Trees: GatedQwen4Hub(gate: gate, fails: true))
        let model = launch.model

        await gate.waitUntilEntered()
        await model.refreshPublishedModels()
        XCTAssertEqual(model.blockingNotice(for: launch.chat), .loadingModels)

        await gate.release()
        for _ in 0..<300 where model.blockingNotice(for: launch.chat) == .loadingModels {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertNil(model.entry(.qwen4_35BA3B))
        XCTAssertEqual(
            model.blockingNotice(for: launch.chat)?.text,
            UserNotice.cannotUse(model: "Qwen4 35B-A3B (4-bit)").text)
        XCTAssertTrue(model.thinkingLevels(for: .qwen4_35BA3B).isEmpty)
    }

    /// While Qwen4's entry is awaited, its chat, the chat's row and the
    /// notice name the model as it is published, and Chat Settings' Model
    /// row reads as loading, with Qwen4 listed as loading, rather than "No
    /// Models". Once the binding has failed the row says what it says of a
    /// model the list does not hold, and a name known nowhere stays the
    /// identifier everywhere.
    @MainActor
    func testWhileQwen4IsAwaitedItsChatNamesItAndChatSettingsReadsLoading() async throws {
        let gate = CatalogFetchGate()
        let launch = try FirstLaunch(qwen4Trees: GatedQwen4Hub(gate: gate, fails: true))
        let model = launch.model
        await gate.waitUntilEntered()
        await model.refreshPublishedModels()
        XCTAssertTrue(model.isAwaitingCatalogEntry(for: .qwen4_35BA3B))

        XCTAssertEqual(model.displayName(of: .qwen4_35BA3B), "Qwen4 35B-A3B (4-bit)")
        let unknown = ModelID.discoveredHuggingFaceRepository("someone/unpublished")
        XCTAssertEqual(model.displayName(of: unknown), unknown.rawValue)

        let waiting = ChatSettingsModelRow(model, current: .qwen4_35BA3B)
        XCTAssertEqual(waiting.title, ChatSettingsText.loading)
        XCTAssertEqual(
            waiting.unavailable.first { $0.id == .qwen4_35BA3B },
            .init(id: .qwen4_35BA3B, name: "Qwen4 35B-A3B (4-bit)", reason: ChatSettingsText.loading))
        XCTAssertFalse(waiting.unavailable.contains { $0.reason == "Not supported" })

        await gate.release()
        for _ in 0..<300 where model.isAwaitingCatalogEntry(for: .qwen4_35BA3B) {
            try await Task.sleep(for: .milliseconds(10))
        }
        let settled = ChatSettingsModelRow(model, current: .qwen4_35BA3B)
        XCTAssertEqual(settled.title, ChatSettingsText.noModels)
        XCTAssertFalse(settled.unavailable.contains { $0.id == .qwen4_35BA3B })
        XCTAssertFalse(settled.opens)
        XCTAssertEqual(
            model.blockingNotice(for: launch.chat),
            UserNotice.cannotUse(model: "Qwen4 35B-A3B (4-bit)").with(
                details: "Qwen4 35B-A3B (4-bit): \(ModelRunAvailability.missingFromCatalog.reason)"))
    }

    /// A later launch over a saved list. With the entry an earlier launch
    /// bound, the chat has it at once, while the tree is fetched again and
    /// offline; without one (a build that pins a new publication), the chat
    /// loads until the binding lands, as on a first launch.
    @MainActor
    func testALaterLaunchUsesTheRememberedQwen4EntryAndWaitsOnlyWithoutIt() async throws {
        let saved = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .cached,
            models: ProductCatalogPolicy.applying(to: ModelCatalog.bundled).models)

        // The first launch binds and remembers the entry.
        let defaults = UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!
        let first = try FirstLaunch(qwen4Trees: GatedQwen4Hub(gate: nil), defaults: defaults)
        for _ in 0..<300 where first.model.entry(.qwen4_35BA3B) == nil {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertNotNil(defaults.data(forKey: Qwen4Binding.rememberedEntryKey))

        // Relaunched over the saved list and offline: known at once.
        let offline = CatalogFetchGate()
        let later = try FirstLaunch(
            qwen4Trees: GatedQwen4Hub(gate: offline, fails: true), defaults: defaults,
            snapshot: saved, store: first.store)
        XCTAssertFalse(later.model.isAwaitingInitialCatalog)
        XCTAssertNotNil(later.model.entry(.qwen4_35BA3B))
        XCTAssertNotEqual(later.model.blockingNotice(for: later.chat), .loadingModels)
        XCTAssertFalse(later.model.thinkingLevels(for: .qwen4_35BA3B).isEmpty)
        await offline.release()
        for _ in 0..<50 { await Task.yield() }
        XCTAssertNotNil(later.model.entry(.qwen4_35BA3B), "a failed fetch keeps the saved entry")

        // Relaunched over the saved list with no remembered entry.
        let pending = CatalogFetchGate()
        let fresh = try FirstLaunch(qwen4Trees: GatedQwen4Hub(gate: pending), snapshot: saved)
        await pending.waitUntilEntered()
        XCTAssertFalse(fresh.model.isAwaitingInitialCatalog, "the saved list is in hand")
        XCTAssertNil(fresh.model.entry(.qwen4_35BA3B))
        XCTAssertEqual(fresh.model.blockingNotice(for: fresh.chat), .loadingModels)
        await pending.release()
        for _ in 0..<300 where fresh.model.entry(.qwen4_35BA3B) == nil {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertNotEqual(fresh.model.blockingNotice(for: fresh.chat), .loadingModels)
        XCTAssertFalse(fresh.model.thinkingLevels(for: .qwen4_35BA3B).isEmpty)
    }

    /// The invariant behind the fix above, at the seam that would have to break
    /// for it to regress: no scan may run against a snapshot with zero models.
    @MainActor
    func testDiscoveryNeverStartsUnderACatalogThatCanRecognizeNothing() async throws {
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
        let bundled = ProductCatalogPolicy.applying(to: ModelCatalog.bundled)

        let underEmpty = ScanCatalogRecorder()
        let emptyModel = makeDiscoveryLaunchModel(snapshot: empty, recorder: underEmpty)
        for _ in 0..<50 { await Task.yield() }
        XCTAssertEqual(
            underEmpty.count, 0,
            "a scan under an empty catalogue asks the ledger about every artifact "
                + "on the volume with no repository at all")
        XCTAssertEqual(emptyModel.installed.scanCount, 0)

        let underBundled = ScanCatalogRecorder()
        let bundledModel = makeDiscoveryLaunchModel(snapshot: bundled, recorder: underBundled)
        for _ in 0..<200 where underBundled.count == 0 {
            try await Task.sleep(for: .milliseconds(10))
        }
        // A mount event can legitimately add a pass; one is the floor.
        XCTAssertGreaterThanOrEqual(underBundled.count, 1)
        XCTAssertEqual(underBundled.catalogs.first?.models.map(\.id), bundled.models.map(\.id))
        XCTAssertGreaterThanOrEqual(bundledModel.installed.scanCount, 1)
    }

    @MainActor
    private func makeDiscoveryLaunchModel(
        snapshot: ModelCatalogSnapshot, recorder: ScanCatalogRecorder
    ) -> AppModel {
        let storage = StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
        let installed = InstalledModels(
            storage: storage, catalog: snapshot, ledger: InMemoryVerificationLedger(),
            scanOperation: { _, catalog, _ in
                recorder.record(catalog)
                return .empty
            })
        return AppModel(
            catalogSnapshot: snapshot,
            catalogService: ModelCatalog(bundled: snapshot, cache: nil),
            allowsLiveCatalogRefresh: false,
            store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false,
            storage: storage,
            downloadServices: .unavailable("test download service"),
            installed: installed,
            assessments: VolumeAssessments(
                storage: storage, catalog: snapshot, ledger: InMemoryAssessmentLedger()),
            seedRecordedRuns: false, startDiscovery: true)
    }

    @MainActor
    func testARefreshFailureShowsNoBundledRowsWhenNoCacheExists() async {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunCatalogFailure-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
        let failure = CatalogError.transport(status: 503, url: "https://huggingface.co/api/models")
        let model = AppModel(
            catalogSnapshot: empty,
            catalogService: ModelCatalog(
                live: FailingCatalogSource(failure: failure), bundled: empty, cache: nil),
            catalogCache: EmptyCatalogCache(),
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: []),
            seedRecordedRuns: false,
            startDiscovery: false)

        await model.refreshCatalog()

        XCTAssertEqual(model.catalogError, failure)
        XCTAssertFalse(model.isAwaitingInitialCatalog)
        XCTAssertTrue(model.entries.isEmpty)
        XCTAssertTrue(model.catalogEntriesForPresentation.isEmpty)
    }

    @MainActor
    func testARefreshFailureRejectsAnOldBundledSnapshotInTheCacheSlot() async {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunBundledCacheRefusal-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
        let failure = CatalogError.transport(status: 503, url: "https://huggingface.co/api/models")
        let model = AppModel(
            catalogSnapshot: empty,
            catalogService: ModelCatalog(
                live: FailingCatalogSource(failure: failure), bundled: empty, cache: nil),
            catalogCache: StaticCatalogCache(snapshot: ModelCatalog.bundled),
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: []),
            seedRecordedRuns: false,
            startDiscovery: false)

        await model.refreshCatalog()

        XCTAssertEqual(model.catalogError, failure)
        XCTAssertEqual(model.snapshot, empty)
        XCTAssertTrue(model.entries.isEmpty)
        XCTAssertTrue(model.catalogEntriesForPresentation.isEmpty)
    }

    @MainActor
    func testARefreshFailureUsesOnlyAPreviouslySuccessfulHuggingFaceCache() async throws {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunCatalogCache-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
        let cachedDescriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let cached = ModelCatalogSnapshot(
            generatedAt: Date(timeIntervalSince1970: 123), origin: .live,
            models: [cachedDescriptor])
        let failure = CatalogError.transport(status: 503, url: "https://huggingface.co/api/models")
        let model = AppModel(
            catalogSnapshot: empty,
            catalogService: ModelCatalog(
                live: FailingCatalogSource(failure: failure), bundled: empty, cache: nil),
            catalogCache: StaticCatalogCache(snapshot: cached),
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: []),
            seedRecordedRuns: false,
            startDiscovery: false)

        await model.refreshCatalog()

        XCTAssertEqual(model.catalogError, failure)
        XCTAssertEqual(model.snapshot.origin, .cached)
        XCTAssertEqual(model.catalogEntriesForPresentation.map(\.id), [.kimiK3])
    }

    @MainActor
    func testLiveCatalogRemainsVisibleWhenOfflineCacheSaveFails() async {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunCatalogSaveFailure-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
        let live = CatalogFixtures.snapshot.labelled(.live)
        let cache = FailingSaveCatalogCache()
        let model = AppModel(
            catalogSnapshot: empty,
            catalogService: ModelCatalog(
                live: StaticCatalogSource(snapshot: live), bundled: empty, cache: cache),
            catalogCache: cache,
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: []),
            seedRecordedRuns: false, startDiscovery: false)

        await model.refreshCatalog()

        XCTAssertEqual(model.snapshot.origin, .live)
        XCTAssertFalse(model.catalogEntriesForPresentation.isEmpty)
        XCTAssertNil(model.catalogError)
        XCTAssertTrue(model.catalogCacheWarning?.contains("offline cache refused") == true)
    }

    @MainActor
    func testSuccessfulOfflineCacheSaveClearsAnEarlierWarning() async {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent(
                "MinirunCatalogSaveRecovery-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
        let live = CatalogFixtures.snapshot.labelled(.live)
        let cache = ToggleCatalogCache(failuresRemaining: 1)
        let model = AppModel(
            catalogSnapshot: empty,
            catalogService: ModelCatalog(
                live: StaticCatalogSource(snapshot: live), bundled: empty, cache: cache),
            catalogCache: cache,
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: []),
            seedRecordedRuns: false, startDiscovery: false)

        await model.refreshCatalog()
        XCTAssertNotNil(model.catalogCacheWarning)

        await model.refreshCatalog()

        XCTAssertNil(model.catalogCacheWarning)
        XCTAssertEqual(model.snapshot.origin, .live)
        XCTAssertFalse(model.catalogEntriesForPresentation.isEmpty)
    }

    @MainActor
    func testLiveFailureClearsAStaleCacheSaveWarning() async {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent(
                "MinirunCatalogWarningThenFailure-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
        let cache = FailingSaveCatalogCache()
        let source = ToggleCatalogSource(snapshot: CatalogFixtures.snapshot.labelled(.live))
        let model = AppModel(
            catalogSnapshot: empty,
            catalogService: ModelCatalog(live: source, bundled: empty, cache: cache),
            catalogCache: cache,
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: []),
            seedRecordedRuns: false, startDiscovery: false)

        await model.refreshCatalog()
        XCTAssertNotNil(model.catalogCacheWarning)
        await source.failNextFetch()

        await model.refreshCatalog()

        XCTAssertNil(model.catalogCacheWarning)
        XCTAssertNotNil(model.catalogError)
    }

    @MainActor
    func testCachedCatalogDropsLocallyBuiltModels() async {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunCatalogHFOnly-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
        let local = locallyBuiltDescriptor()
        // A cache written by a build that still carried a locally built entry.
        let cached = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: ModelCatalog.bundled.models + [local])
        let failure = CatalogError.transport(status: 503, url: "https://huggingface.co/api/models")
        let model = AppModel(
            catalogSnapshot: empty,
            catalogService: ModelCatalog(
                live: FailingCatalogSource(failure: failure), bundled: empty, cache: nil),
            catalogCache: StaticCatalogCache(snapshot: cached),
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: []),
            seedRecordedRuns: false,
            startDiscovery: false)

        await model.refreshCatalog()

        XCTAssertFalse(model.entries.isEmpty, "the cached Hugging Face rows must survive")
        XCTAssertFalse(model.entries.contains { $0.descriptor.source.repo == nil })
        XCTAssertFalse(model.catalogEntriesForPresentation.contains { $0.id == local.id })
    }

    @MainActor
    func testCatalogRefreshPreservesAnExistingDownloadControllerAndItsState() async throws {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunRefreshTest-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let service = ModelCatalog(
            live: MockCatalogSource(latency: .zero),
            bundled: CatalogFixtures.snapshot,
            cache: nil)
        let model = AppModel(
            entries: CatalogFixtures.all,
            catalogSnapshot: CatalogFixtures.snapshot,
            catalogService: service,
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: CatalogFixtures.all),
            installed: AppModel.previewInstalledModels(
                model: .kimiK3, snapshot: CatalogFixtures.snapshot),
            seedRecordedRuns: false,
            startDiscovery: false)
        let before = try XCTUnwrap(model.download(.kimiK3))
        before.markReadyForPreview()

        await model.refreshCatalog()

        let after = try XCTUnwrap(model.download(.kimiK3))
        XCTAssertTrue(before === after)
        XCTAssertTrue(after.state.isReady)
        XCTAssertFalse(after.catalogEntryIsStale)
    }

    @MainActor
    func testARemovedCatalogRowKeepsItsPlannedControllerAndMarksItStale() async throws {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunRemovedCatalogTest-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let withoutK3 = ModelCatalogSnapshot(
            generatedAt: Date(),
            origin: .live,
            models: CatalogFixtures.snapshot.models.filter { $0.id != .kimiK3 })
        let service = ModelCatalog(
            live: StaticCatalogSource(snapshot: withoutK3),
            bundled: CatalogFixtures.snapshot,
            cache: nil)
        let model = AppModel(
            entries: CatalogFixtures.all,
            catalogSnapshot: CatalogFixtures.snapshot,
            catalogService: service,
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: CatalogFixtures.all),
            installed: AppModel.previewInstalledModels(
                model: .kimiK3, snapshot: CatalogFixtures.snapshot),
            seedRecordedRuns: false,
            startDiscovery: false)
        let before = try XCTUnwrap(model.download(.kimiK3))
        before.markReadyForPreview()

        await model.refreshCatalog()

        let after = try XCTUnwrap(model.download(.kimiK3))
        XCTAssertTrue(before === after)
        XCTAssertTrue(after.state.isReady)
        XCTAssertTrue(after.catalogEntryIsStale)
        XCTAssertNil(model.entry(.kimiK3))
    }

    @MainActor
    func testARemovedUntouchedCatalogRowDoesNotLeaveAStartableStaleController() async {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunRemovedIdleCatalogTest-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let withoutK3 = ModelCatalogSnapshot(
            generatedAt: Date(),
            origin: .live,
            models: CatalogFixtures.snapshot.models.filter { $0.id != .kimiK3 })
        let model = AppModel(
            entries: CatalogFixtures.all,
            catalogSnapshot: CatalogFixtures.snapshot,
            catalogService: ModelCatalog(
                live: StaticCatalogSource(snapshot: withoutK3),
                bundled: CatalogFixtures.snapshot,
                cache: nil),
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: CatalogFixtures.all),
            seedRecordedRuns: false,
            startDiscovery: false)
        XCTAssertNotNil(model.download(.kimiK3))

        await model.refreshCatalog()

        XCTAssertNil(model.download(.kimiK3))
    }

    /// A descriptor with no Hugging Face repository behind it. No published
    /// model is built this way today, but the storefront policy that drops one
    /// still needs something to drop.
    private func locallyBuiltDescriptor(
        id: ModelID = ModelID("locally-built-model")
    ) -> ModelDescriptor {
        ModelDescriptor(
            id: id,
            displayName: "Locally Built",
            architecture: .unrecognized,
            layout: .unrecognized,
            source: .locallyBuilt(tool: "Tools/local_containers"),
            payloadBytes: 0, metadataBytes: 0, payloadFileCount: 0,
            metadataFileCount: 0, largestFileBytes: 0, minimumBudgetBytes: nil,
            runner: .decodeRunner, licenseName: "test",
            licenseAcknowledgementRequired: false, notes: [])
    }
}

private extension Array {
    var only: Element? { count == 1 ? first : nil }
}

private struct StaticCatalogSource: ModelCatalogSource {
    let snapshot: ModelCatalogSnapshot
    func fetch() async throws -> ModelCatalogSnapshot { snapshot }
}

private struct FailingCatalogSource: ModelCatalogSource {
    let failure: CatalogError
    func fetch() async throws -> ModelCatalogSnapshot { throw failure }
}

/// Captures the catalogue each discovery scan actually ran against.
private final class ScanCatalogRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: [ModelCatalogSnapshot] = []

    func record(_ snapshot: ModelCatalogSnapshot) {
        lock.lock()
        stored.append(snapshot)
        lock.unlock()
    }

    var catalogs: [ModelCatalogSnapshot] {
        lock.lock()
        defer { lock.unlock() }
        return stored
    }

    var count: Int { catalogs.count }
}

private struct EmptyCatalogCache: CatalogCache {
    func load() throws -> ModelCatalogSnapshot? { nil }
    func save(_ snapshot: ModelCatalogSnapshot) throws {}
}

private struct StaticCatalogCache: CatalogCache {
    let snapshot: ModelCatalogSnapshot
    func load() throws -> ModelCatalogSnapshot? { snapshot }
    func save(_ snapshot: ModelCatalogSnapshot) throws {}
}

private actor ToggleCatalogSource: ModelCatalogSource {
    let snapshot: ModelCatalogSnapshot
    private var shouldFail = false

    init(snapshot: ModelCatalogSnapshot) { self.snapshot = snapshot }
    func failNextFetch() { shouldFail = true }
    func fetch() async throws -> ModelCatalogSnapshot {
        if shouldFail {
            shouldFail = false
            throw CatalogError.transport(status: 503, url: "https://catalog.invalid")
        }
        return snapshot
    }
}

private struct CatalogCacheSaveFailure: Error, CustomStringConvertible {
    var description: String { "offline cache refused" }
}

private struct FailingSaveCatalogCache: CatalogCache {
    func load() throws -> ModelCatalogSnapshot? { nil }
    func save(_ snapshot: ModelCatalogSnapshot) throws { throw CatalogCacheSaveFailure() }
}

private final class ToggleCatalogCache: CatalogCache, @unchecked Sendable {
    private let lock = NSLock()
    private var failuresRemaining: Int
    private var snapshot: ModelCatalogSnapshot?

    init(failuresRemaining: Int) { self.failuresRemaining = failuresRemaining }

    func load() throws -> ModelCatalogSnapshot? {
        lock.lock()
        defer { lock.unlock() }
        return snapshot
    }

    func save(_ snapshot: ModelCatalogSnapshot) throws {
        lock.lock()
        defer { lock.unlock() }
        if failuresRemaining > 0 {
            failuresRemaining -= 1
            throw CatalogCacheSaveFailure()
        }
        self.snapshot = snapshot
    }
}

private final class CatalogFetchSpy: PublishedModelSource, @unchecked Sendable {
    private let lock = NSLock()
    private let snapshot: ModelCatalogSnapshot
    private var count = 0
    private var lists = 0

    init(snapshot: ModelCatalogSnapshot) { self.snapshot = snapshot }

    var fetchCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return count
    }

    var listCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return lists
    }

    func fetch() async throws -> ModelCatalogSnapshot {
        incrementFetch()
        return snapshot
    }

    func listPublishedModels() async throws -> [PublishedModelReference] {
        incrementList()
        return snapshot.models.compactMap { descriptor in
            guard let repository = descriptor.source.repo else { return nil }
            return PublishedModelReference(
                id: descriptor.id, displayName: descriptor.displayName,
                repository: repository)
        }
    }

    func resolvePublishedModel(_ reference: PublishedModelReference) async throws
        -> ModelDescriptor
    {
        guard let descriptor = snapshot.models.first(where: {
            $0.id == reference.id && $0.source.repo == reference.repository
        }) else { throw CatalogError.unknownModel(reference.id) }
        return descriptor
    }

    private func incrementFetch() {
        lock.lock()
        count += 1
        lock.unlock()
    }

    private func incrementList() {
        lock.lock()
        lists += 1
        lock.unlock()
    }
}

private final class CatalogCacheSpy: CatalogCache, @unchecked Sendable {
    private let lock = NSLock()
    private var saves = 0

    var saveCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return saves
    }

    func load() throws -> ModelCatalogSnapshot? { nil }
    func save(_ snapshot: ModelCatalogSnapshot) throws {
        lock.lock()
        saves += 1
        lock.unlock()
    }
}

private actor CatalogFetchGate {
    private var entered = false
    private var released = false
    private var entryWaiters: [CheckedContinuation<Void, Never>] = []
    private var releaseWaiters: [CheckedContinuation<Void, Never>] = []

    func enterAndWait() async {
        entered = true
        let waiters = entryWaiters
        entryWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
        guard !released else { return }
        await withCheckedContinuation { releaseWaiters.append($0) }
    }

    func waitUntilEntered() async {
        guard !entered else { return }
        await withCheckedContinuation { entryWaiters.append($0) }
    }

    func release() {
        released = true
        let waiters = releaseWaiters
        releaseWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
    }
}

private final class BlockingCatalogSource: PublishedModelSource, @unchecked Sendable {
    private let lock = NSLock()
    private let snapshot: ModelCatalogSnapshot
    private let gate: CatalogFetchGate
    private var count = 0
    private var lists = 0

    init(snapshot: ModelCatalogSnapshot, gate: CatalogFetchGate) {
        self.snapshot = snapshot
        self.gate = gate
    }

    var fetchCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return count
    }

    var listCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return lists
    }

    func fetch() async throws -> ModelCatalogSnapshot {
        increment()
        return snapshot
    }

    func listPublishedModels() async throws -> [PublishedModelReference] {
        incrementList()
        await gate.enterAndWait()
        return snapshot.models.compactMap { descriptor in
            guard let repository = descriptor.source.repo else { return nil }
            return PublishedModelReference(
                id: descriptor.id, displayName: descriptor.displayName,
                repository: repository)
        }
    }

    func resolvePublishedModel(_ reference: PublishedModelReference) async throws
        -> ModelDescriptor
    {
        guard let descriptor = snapshot.models.first(where: {
            $0.id == reference.id && $0.source.repo == reference.repository
        }) else { throw CatalogError.unknownModel(reference.id) }
        return descriptor
    }

    private func increment() {
        lock.lock()
        count += 1
        lock.unlock()
    }

    private func incrementList() {
        lock.lock()
        lists += 1
        lock.unlock()
    }
}

/// An App as a launch builds one, over the recorded Hub, with two chats
/// restored from its store: one on Qwen4 and one on a model the bundled list
/// holds. Qwen4's binding starts as `AppModel.live` starts it.
@MainActor
private struct FirstLaunch {
    let model: AppModel
    let store: ConversationStore
    let chat: UUID
    let otherChat: UUID
    let otherModel: ModelID

    init(
        qwen4Trees: GatedQwen4Hub,
        defaults: UserDefaults = UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
        snapshot: ModelCatalogSnapshot = ProductCatalogPolicy.applying(to: ModelCatalog.bundled),
        store: ConversationStore? = nil
    ) throws {
        let bundled = ProductCatalogPolicy.applying(to: ModelCatalog.bundled)
        let otherModel = try XCTUnwrap(
            bundled.models.first { $0.id != .qwen4_35BA3B }?.id,
            "the bundled list names no model")
        let store = store ?? ConversationStore(
            directory: URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(
                "FirstLaunch-\(UUID().uuidString)", isDirectory: true))
        if store.load().conversations.isEmpty {
            for id in [ModelID.qwen4_35BA3B, otherModel] {
                var conversation = Conversation(
                    settings: ConversationSettings(model: id, memoryBudgetBytes: 4_000_000_000))
                conversation.append(Message(role: .user, text: "Hi"))
                conversation.append(Message(role: .assistant, text: "Hello."))
                try store.save(conversation)
            }
        }
        let model = AppModel(
            catalogSnapshot: snapshot,
            catalogService: ModelCatalog(
                live: CatalogFetchSpy(snapshot: CatalogFixtures.snapshot.labelled(.live)),
                bundled: snapshot, cache: nil),
            runtimes: .product, store: store,
            userDefaults: defaults, persistsDefaults: false,
            downloadServices: .preview(entries: []),
            startDiscovery: false,
            qwen4: Qwen4Binding(transport: qwen4Trees, defaults: defaults))
        model.bindQwen4Publication()
        self.model = model
        self.store = store
        self.otherModel = otherModel
        chat = try XCTUnwrap(
            model.conversations.first { $0.settings.model == .qwen4_35BA3B }?.id)
        otherChat = try XCTUnwrap(
            model.conversations.first { $0.settings.model == otherModel }?.id)
    }
}

/// The recorded Hub, with every request for Qwen4's publication held until
/// `gate` opens and then, when `fails`, refused as an unreachable Hub.
private struct GatedQwen4Hub: HTTPTransport {
    let gate: CatalogFetchGate?
    let fails: Bool
    private let recorded: RecordedHubTransport

    init(gate: CatalogFetchGate?, fails: Bool = false) throws {
        self.gate = gate
        self.fails = fails
        recorded = try RecordedHubTransport(
            contentsOf: URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent("UITests/RecordedHub.json"))
    }

    func data(for request: HTTPRequest) async throws -> HTTPResponse {
        if request.url.absoluteString.contains(Qwen4Publication.repository) {
            await gate?.enterAndWait()
            if fails { throw HTTPTransportError.notHTTP(url: request.url.absoluteString) }
        }
        return try await recorded.data(for: request)
    }

    func download(_ request: HTTPRequest, into sink: HTTPDownloadSink) async throws
        -> HTTPResponse
    {
        throw HTTPTransportError.notHTTP(url: request.url.absoluteString)
    }
}

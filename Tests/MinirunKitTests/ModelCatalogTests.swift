import Foundation
import XCTest

@testable import MinirunKit

final class ModelCatalogTests: XCTestCase {

    // MARK: - The copy compiled into this build

    func testBundledSnapshotDecodesAndNamesItselfBundled() {
        let snapshot = ModelCatalog.bundled
        XCTAssertEqual(snapshot.schemaVersion, ModelCatalogSnapshot.currentSchemaVersion)
        XCTAssertEqual(snapshot.origin, .bundled)
        XCTAssertEqual(snapshot.models.count, 7)
        XCTAssertNotNil(snapshot.descriptor(.kimiK3))
        XCTAssertNotNil(snapshot.descriptor(.deepseekV4Flash))
        XCTAssertNotNil(snapshot.descriptor(.deepseekV41Flash))
        XCTAssertNotNil(snapshot.descriptor(.deepseekV41Flash_GSQRCO))
        XCTAssertNotNil(snapshot.descriptor(.minimaxH3))
        XCTAssertNotNil(snapshot.descriptor(.qwen4_35BA3B_GSQRCO))
        XCTAssertNotNil(snapshot.descriptor(.qwen4_35BA3B_oQ3e))
    }

    /// Every bundled model is a published repository whose tree can be walked.
    /// A locally built entry could never be verified against anything, so the
    /// catalogue does not carry one.
    func testEveryBundledModelIsAPublishedRepository() {
        for model in ModelCatalog.bundled.models {
            XCTAssertNotNil(
                model.source.repo,
                "\(model.id) has no repository behind it")
        }
    }

    /// Every revision in the bundled catalogue is a commit. A branch name would
    /// let the bytes under a pinned plan change without a single response
    /// looking wrong.
    func testEveryBundledRevisionIsAPinnedCommit() {
        for model in ModelCatalog.bundled.models {
            guard let repo = model.source.repo else { continue }
            XCTAssertTrue(
                repo.isPinnedCommit,
                "\(model.id) points at '\(repo.revision)', which is not a 40-hex commit")
        }
    }

    /// The bundled numbers are the ones the recorded trees produce. If someone
    /// edits one without the other, this fails rather than mis-sizing a
    /// terabyte at run time.
    ///
    /// The trees recorded for DeepSeek V4 Flash (`37bfd0311d68`) and DeepSeek
    /// V4.1 (`fbf8d74eae86`) are retained earlier-commit / original trees. The
    /// shipped V4 Flash (`44467e2442de`) and V4.1 1214 numbers are checked by
    /// their own tests.
    func testBundledNumbersAgreeWithTheRecordedTrees() throws {
        let pairs: [(RecordedFixtures.Repo, ModelDescriptor?)] = [
            (RecordedFixtures.kimiK3, ModelCatalog.bundled.descriptor(.kimiK3)),
            (
                RecordedFixtures.deepseekV4Flash,
                RetainedPublications.deepseekV4FlashEarlier.descriptor
            ),
            (
                RecordedFixtures.deepseekV41Flash,
                RetainedPublications.deepseekV41FlashOriginal.descriptor
            ),
            (RecordedFixtures.minimaxH3, ModelCatalog.bundled.descriptor(.minimaxH3)),
        ]
        for (fixture, listed) in pairs {
            let descriptor = try XCTUnwrap(listed)
            XCTAssertEqual(descriptor.source.repo?.repoID, fixture.repoID)
            XCTAssertEqual(descriptor.source.repo?.revision, fixture.revision)
            XCTAssertEqual(descriptor.payloadBytes, fixture.expectedPayloadBytes)
            XCTAssertEqual(descriptor.metadataBytes, fixture.expectedMetadataBytes)
            XCTAssertEqual(descriptor.payloadFileCount, fixture.expectedPayloadFiles)
            XCTAssertEqual(descriptor.metadataFileCount, fixture.expectedMetadataFiles)
            XCTAssertEqual(descriptor.largestFileBytes, fixture.expectedLargestFileBytes)
            XCTAssertEqual(
                descriptor.totalBytes, fixture.expectedPayloadBytes + fixture.expectedMetadataBytes)
            XCTAssertEqual(
                descriptor.totalFileCount,
                fixture.expectedPayloadFiles + fixture.expectedMetadataFiles)
        }
    }

    func testSnapshotRoundTripsThroughItsOwnCoder() throws {
        let data = try MinirunKitJSON.encoder().encode(ModelCatalog.bundled)
        let decoded = try MinirunKitJSON.decoder().decode(ModelCatalogSnapshot.self, from: data)
        XCTAssertEqual(decoded, ModelCatalog.bundled)
    }

    /// Every bundled and retained publication carries clean Option A base names,
    /// uniform precision tags, and variant-aware compact names, while
    /// `HuggingFaceCatalogSource.displayName(forRepositoryID:)` stays the
    /// unrecognized-repository fallback (slug minus `"-minirun"`).
    func testEveryCatalogAndRetainedDisplayNameAndPrecisionTag() throws {
        XCTAssertEqual(
            HuggingFaceCatalogSource.displayName(
                forRepositoryID: "nanguoyu/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-minirun"),
            "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M")
        XCTAssertEqual(
            HuggingFaceCatalogSource.displayName(
                forRepositoryID: "nanguoyu/Qwen4-35B-A3B-oQ4e-mtp-minirun"),
            "Qwen4-35B-A3B-oQ4e-mtp")
        XCTAssertEqual(
            HuggingFaceCatalogSource.displayName(forRepositoryID: "nanguoyu/Kimi-K3-minirun"),
            "Kimi-K3")

        let expectedBundled: [ModelID: (base: String, precision: String?, compact: String)] = [
            .deepseekV4Flash: ("DeepSeek V4 Flash 0731", "4-bit", "DeepSeek V4 Flash 0731"),
            .deepseekV41Flash: ("DeepSeek V4.1 Flash 1214", "4-bit", "DeepSeek V4.1 Flash 1214"),
            .deepseekV41Flash_GSQRCO: (
                "DeepSeek V4.1 Flash 1214", "2-bit (GSQ-RCO IQ1_M)",
                "DeepSeek V4.1 Flash 1214 (GSQ-RCO IQ1_M)"
            ),
            .kimiK3: ("Kimi K3", "4-bit", "Kimi K3"),
            .minimaxH3: ("MiniMax H3", nil, "MiniMax H3"),
            .qwen4_35BA3B_GSQRCO: (
                "Qwen4 35B-A3B", "3-bit (GSQ-RCO IQ3_XXS)",
                "Qwen4 35B-A3B (GSQ-RCO IQ3_XXS)"
            ),
            .qwen4_35BA3B_oQ3e: (
                "Qwen4 35B-A3B", "3-bit (oQ3e-mtp)",
                "Qwen4 35B-A3B (oQ3e-mtp)"
            ),
        ]
        for (id, expected) in expectedBundled {
            let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(id), "\(id)")
            XCTAssertEqual(descriptor.baseName, expected.base, "\(id)")
            XCTAssertEqual(descriptor.displayName, expected.base, "\(id)")
            XCTAssertEqual(descriptor.precisionTag, expected.precision, "\(id)")
            XCTAssertEqual(descriptor.compactName, expected.compact, "\(id)")
            XCTAssertFalse(descriptor.displayName.hasSuffix("-minirun"), "\(id)")
            XCTAssertFalse(
                descriptor.displayName.lowercased().contains("flagship"), "\(id)")
        }

        XCTAssertEqual(Qwen4Publication.displayName, "Qwen4 35B-A3B")
        XCTAssertEqual(Qwen4Publication.precisionTag, "4-bit (oQ4e-mtp)")
        XCTAssertEqual(Qwen4Publication.compactName, "Qwen4 35B-A3B (oQ4e-mtp)")
        for retained in Qwen4Publication.retained {
            XCTAssertEqual(retained.descriptor.baseName, "Qwen4 35B-A3B")
            XCTAssertEqual(retained.descriptor.precisionTag, "4-bit (oQ4e-mtp)")
            XCTAssertEqual(retained.descriptor.compactName, "Qwen4 35B-A3B (oQ4e-mtp)")
        }
        XCTAssertEqual(
            RetainedPublications.deepseekV41FlashOriginal.descriptor.baseName,
            "DeepSeek V4.1 Flash")
        XCTAssertEqual(
            RetainedPublications.deepseekV41FlashOriginal.descriptor.precisionTag, "4-bit")
        XCTAssertEqual(
            RetainedPublications.deepseekV41Flash1017.descriptor.baseName,
            "DeepSeek V4.1 Flash 1017")
        XCTAssertEqual(
            RetainedPublications.deepseekV41Flash1017.descriptor.precisionTag, "4-bit")
    }

    /// A saved catalog from 0.8.0 or 0.8.1 (with no `precisionTag` key in JSON
    /// and legacy or hyphenated display names, including same-name `Kimi K3`)
    /// decodes cleanly and migrates both `displayName` and `precisionTag`.
    func testCarryingThisBuildsNameMigratesLegacyDisplayNamesAndMissingPrecisionTag() throws {
        let descriptors = ModelCatalog.bundled.models
            + RetainedPublications.all.map(\.descriptor)
            + Qwen4Publication.retained.map(\.descriptor)
        for descriptor in descriptors {
            // Simulate persisted 0.8.0 / 0.8.1 JSON that lacks `precisionTag`.
            var object = try XCTUnwrap(
                JSONSerialization.jsonObject(with: MinirunKitJSON.encoder().encode(descriptor))
                    as? [String: Any])
            object.removeValue(forKey: "precisionTag")
            object["displayName"] = "Legacy Name (4-bit)"
            let legacyData = try JSONSerialization.data(withJSONObject: object)
            let legacy = try MinirunKitJSON.decoder().decode(ModelDescriptor.self, from: legacyData)
            XCTAssertNil(legacy.precisionTag)
            let migrated = legacy.carryingThisBuildsName()
            XCTAssertEqual(migrated.displayName, descriptor.displayName)
            XCTAssertEqual(migrated.precisionTag, descriptor.precisionTag)
            XCTAssertEqual(migrated.compactName, descriptor.compactName)

            // Even when 0.8.0 already used the same displayName (e.g. "Kimi K3"),
            // a missing precisionTag must still be populated offline.
            object["displayName"] = descriptor.displayName
            let sameNameLegacy = try MinirunKitJSON.decoder().decode(
                ModelDescriptor.self, from: JSONSerialization.data(withJSONObject: object))
            XCTAssertEqual(sameNameLegacy.carryingThisBuildsName(), descriptor)
        }
        let qwen4MixedCase = ModelDescriptor(
            id: .qwen4_35BA3B, displayName: "Qwen4-35B-A3B-oQ4e-mtp",
            architecture: .qwen4MoE, layout: .qwen4Container,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: Qwen4Publication.repository.uppercased(),
                    revision: Qwen4Publication.revision)),
            payloadBytes: 1, metadataBytes: 1, payloadFileCount: 1, metadataFileCount: 1,
            largestFileBytes: 1, minimumBudgetBytes: nil, runner: .decodeRunner,
            licenseName: "Apache 2.0", licenseAcknowledgementRequired: true, notes: [])
        let migratedQwen4 = qwen4MixedCase.carryingThisBuildsName()
        XCTAssertEqual(migratedQwen4.displayName, Qwen4Publication.displayName)
        XCTAssertEqual(migratedQwen4.precisionTag, Qwen4Publication.precisionTag)
        XCTAssertEqual(migratedQwen4.compactName, "Qwen4 35B-A3B (oQ4e-mtp)")
    }

    func testCarryingThisBuildsRecognitionPromotesPreviouslyUnrecognizedBundledRepo() throws {
        let bundled = try XCTUnwrap(ModelCatalog.bundled.descriptor(.qwen4_35BA3B_oQ3e))
        let cachedRevision = String(repeating: "7", count: 40)
        for staleID in [
            ModelID("hf-nanguoyu-qwen4-35b-a3b-oq3e-mtp-minirun"),
            ModelID.discoveredHuggingFaceRepository(Qwen4OQ3EPublication.repository),
        ] {
            let stale = ModelDescriptor(
                id: staleID,
                displayName: "Qwen4-35B-A3B-oQ3e-mtp",
                precisionTag: nil,
                architecture: .unrecognized,
                layout: .unrecognized,
                source: .huggingFaceRepo(
                    HuggingFaceRepoRef(
                        repoID: Qwen4OQ3EPublication.repository.uppercased(),
                        revision: cachedRevision)),
                payloadBytes: 12_345,
                metadataBytes: 678,
                payloadFileCount: 10,
                metadataFileCount: 2,
                largestFileBytes: 9_000,
                minimumBudgetBytes: nil,
                runner: .none,
                licenseName: "unstated",
                licenseAcknowledgementRequired: true,
                notes: ["Discovered on Hugging Face; unrecognized."])

            let promoted = stale.carryingThisBuildsRecognition()
            XCTAssertEqual(promoted.id, bundled.id)
            XCTAssertEqual(promoted.displayName, bundled.displayName)
            XCTAssertEqual(promoted.precisionTag, bundled.precisionTag)
            XCTAssertEqual(promoted.architecture, bundled.architecture)
            XCTAssertEqual(promoted.layout, bundled.layout)
            XCTAssertEqual(promoted.runner, bundled.runner)
            XCTAssertEqual(promoted.licenseName, bundled.licenseName)
            XCTAssertEqual(promoted.notes, bundled.notes)
            XCTAssertEqual(promoted.source, stale.source)
            XCTAssertEqual(promoted.payloadBytes, 12_345)
            XCTAssertEqual(promoted.metadataBytes, 678)
            XCTAssertEqual(promoted.payloadFileCount, 10)
            XCTAssertEqual(promoted.metadataFileCount, 2)
            XCTAssertEqual(promoted.largestFileBytes, 9_000)
        }

        let genuinelyUnknown = ModelDescriptor(
            id: .discoveredHuggingFaceRepository("nanguoyu/Still-Unknown-minirun"),
            displayName: "Still-Unknown",
            precisionTag: nil,
            architecture: .unrecognized,
            layout: .unrecognized,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: "nanguoyu/Still-Unknown-minirun", revision: cachedRevision)),
            payloadBytes: 100, metadataBytes: 10, payloadFileCount: 1, metadataFileCount: 1,
            largestFileBytes: 100, minimumBudgetBytes: nil, runner: .none,
            licenseName: "unstated", licenseAcknowledgementRequired: true, notes: [])
        XCTAssertEqual(genuinelyUnknown.carryingThisBuildsRecognition(), genuinelyUnknown)
    }

    func testModelCatalogSnapshotAndResolvePublishedModelReconcileCachedUnrecognizedEntries()
        async throws
    {
        let tempDir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-reconcile-catalog-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let cache = FileCatalogCache(url: tempDir.appendingPathComponent("catalog.json"))

        let bundledK3 = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let staleID = ModelID("hf-nanguoyu-qwen4-35b-a3b-oq3e-mtp-minirun")
        let oldRevision = String(repeating: "7", count: 40)
        let staleOQ3e = ModelDescriptor(
            id: staleID,
            displayName: "Qwen4-35B-A3B-oQ3e-mtp",
            precisionTag: nil,
            architecture: .unrecognized,
            layout: .unrecognized,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: Qwen4OQ3EPublication.repository, revision: oldRevision)),
            payloadBytes: 30_000_000_000, metadataBytes: 7_000_000,
            payloadFileCount: 85, metadataFileCount: 8, largestFileBytes: 12_000_000_000,
            minimumBudgetBytes: nil, runner: .none, licenseName: "unstated",
            licenseAcknowledgementRequired: true, notes: [])
        try cache.save(
            ModelCatalogSnapshot(
                generatedAt: Date(), origin: .live, models: [bundledK3, staleOQ3e]))

        // 1. ModelCatalog.snapshot() and descriptor() immediately promote the cached entry.
        let catalog = ModelCatalog(live: ExplodingCatalogSource(), cache: cache)
        let loaded = await catalog.snapshot(.preferCachedWithin(3600))
        XCTAssertEqual(loaded.origin, .cached)
        XCTAssertNil(loaded.descriptor(staleID))
        let promoted = try await catalog.descriptor(.qwen4_35BA3B_oQ3e)
        XCTAssertEqual(promoted.architecture, .qwen4MoE)
        XCTAssertEqual(promoted.layout, .qwen4Container)
        XCTAssertEqual(promoted.runner, .decodeRunner)
        XCTAssertEqual(promoted.source.repo?.revision, oldRevision)

        // 2. Resolving a DIFFERENT model (Kimi K3) does not write back stale unrecognized oQ3e.
        let k3Repo = try XCTUnwrap(bundledK3.source.repo)
        let k3Reference = PublishedModelReference(
            id: .kimiK3, displayName: bundledK3.displayName,
            precisionTag: bundledK3.precisionTag, repository: k3Repo)
        let liveSnapshot = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live, models: [bundledK3])
        let resolvingCatalog = ModelCatalog(
            live: FixedCatalogSource(snapshot: liveSnapshot), cache: cache)
        let resolved = try await resolvingCatalog.resolvePublishedModel(k3Reference)
        XCTAssertNil(resolved.snapshot.descriptor(staleID))
        XCTAssertEqual(resolved.snapshot.descriptor(.qwen4_35BA3B_oQ3e)?.architecture, .qwen4MoE)
        let persisted = try XCTUnwrap(try cache.load())
        XCTAssertNil(persisted.descriptor(staleID))
        XCTAssertEqual(persisted.descriptor(.qwen4_35BA3B_oQ3e)?.architecture, .qwen4MoE)
        XCTAssertEqual(persisted.descriptor(.qwen4_35BA3B_oQ3e)?.runner, .decodeRunner)
    }

    /// Variant sorting orders same-release models by official native first,
    /// then bit width descending, then quantTag alphabetically, including
    /// future same-date/same-bit-width third-party quantizations.
    func testCatalogOrderSortsOfficialFirstThenBitWidthDescendingThenQuantTag() {
        func makeRef(_ id: String, base: String, precision: String?) -> PublishedModelReference {
            PublishedModelReference(
                id: ModelID(id), displayName: base, precisionTag: precision,
                repository: HuggingFaceRepoRef(
                    repoID: "nanguoyu/\(id)-minirun",
                    revision: String(repeating: "a", count: 40)))
        }
        let unsorted = [
            makeRef("v41-iq1", base: "DeepSeek V4.1 Flash 1214", precision: "2-bit (GSQ-RCO IQ1_M)"),
            makeRef("v41-mlx4", base: "DeepSeek V4.1 Flash 1214", precision: "4-bit (MLX-4bit)"),
            makeRef("v41-awq4", base: "DeepSeek V4.1 Flash 1214", precision: "4-bit (AWQ)"),
            makeRef("v41-official", base: "DeepSeek V4.1 Flash 1214", precision: "4-bit"),
            makeRef("qwen-iq3", base: "Qwen4 35B-A3B", precision: "3-bit (GSQ-RCO IQ3_XXS)"),
            makeRef("qwen-oq3", base: "Qwen4 35B-A3B", precision: "3-bit (oQ3e-mtp)"),
            makeRef("qwen-oq4", base: "Qwen4 35B-A3B", precision: "4-bit (oQ4e-mtp)"),
            makeRef("minimax", base: "MiniMax H3", precision: nil),
            makeRef("kimi", base: "Kimi K3", precision: "4-bit"),
        ]
        let sorted = unsorted.sorted(by: PublishedModelReference.areInCatalogOrder)
        XCTAssertEqual(
            sorted.map(\.id.rawValue),
            [
                "v41-official",
                "v41-awq4",
                "v41-mlx4",
                "v41-iq1",
                "kimi",
                "minimax",
                "qwen-oq4",
                "qwen-oq3",
                "qwen-iq3",
            ])
        // Future same-date/same-bit-width third-party builds stay disambiguated
        // on single-line surfaces via compactName.
        XCTAssertEqual(sorted[0].compactName, "DeepSeek V4.1 Flash 1214")
        XCTAssertEqual(sorted[1].compactName, "DeepSeek V4.1 Flash 1214 (AWQ)")
        XCTAssertEqual(sorted[2].compactName, "DeepSeek V4.1 Flash 1214 (MLX-4bit)")
        XCTAssertEqual(sorted[3].compactName, "DeepSeek V4.1 Flash 1214 (GSQ-RCO IQ1_M)")
    }

    /// Every bundled model uses its clean Option A base name (with spaces, no
    /// quantization suffix in the title).
    func testOptionACatalogBaseNames() throws {
        XCTAssertEqual(
            ModelCatalog.bundled.descriptor(.deepseekV4Flash)?.displayName,
            "DeepSeek V4 Flash 0731")
        XCTAssertEqual(
            ModelCatalog.bundled.descriptor(.deepseekV41Flash)?.displayName,
            "DeepSeek V4.1 Flash 1214")
        XCTAssertEqual(
            ModelCatalog.bundled.descriptor(.deepseekV41Flash_GSQRCO)?.displayName,
            "DeepSeek V4.1 Flash 1214")
        XCTAssertEqual(
            ModelCatalog.bundled.descriptor(.kimiK3)?.displayName,
            "Kimi K3")
        XCTAssertEqual(
            ModelCatalog.bundled.descriptor(.minimaxH3)?.displayName,
            "MiniMax H3")
        XCTAssertEqual(
            ModelCatalog.bundled.descriptor(.qwen4_35BA3B_GSQRCO)?.displayName,
            "Qwen4 35B-A3B")
        XCTAssertEqual(
            ModelCatalog.bundled.descriptor(.qwen4_35BA3B_oQ3e)?.displayName,
            "Qwen4 35B-A3B")
        XCTAssertEqual(Qwen4Publication.displayName, "Qwen4 35B-A3B")
        XCTAssertEqual(Qwen4OQ3EPublication.displayName, "Qwen4 35B-A3B")
    }

    // MARK: - Open live catalogue

    func testPublishedModelListingIsOneIndexedRequestAndWalksNoRepositoryTree() async throws {
        let knownRevision = String(repeating: "a", count: 40)
        let unknownRevision = String(repeating: "b", count: 40)
        let list = try JSONSerialization.data(withJSONObject: [
            ["id": "nanguoyu/Kimi-K3-minirun", "sha": knownRevision],
            ["id": "nanguoyu/Zeta-minirun", "sha": unknownRevision],
        ])
        let transport = CatalogScriptedTransport([
            .init(pathFragment: "/api/models", body: list)
        ])
        let source = HuggingFaceCatalogSource(
            endpoint: URL(string: "https://catalog.example")!, transport: transport)

        let published = try await source.listPublishedModels()

        XCTAssertEqual(published.map(\.displayName), ["Kimi K3", "Zeta"])
        XCTAssertEqual(published.map(\.precisionTag), ["4-bit", nil])
        XCTAssertEqual(published.map(\.id), [
            .kimiK3,
            .discoveredHuggingFaceRepository("nanguoyu/Zeta-minirun"),
        ])
        XCTAssertEqual(published.map(\.repository.revision), [knownRevision, unknownRevision])
        let requests = await transport.capturedRequests()
        XCTAssertEqual(requests.count, 1)
        XCTAssertTrue(requests[0].url.path.hasSuffix("/api/models"))
        let queryItems = URLComponents(
            url: requests[0].url, resolvingAgainstBaseURL: false)?.queryItems ?? []
        XCTAssertEqual(queryItems.filter { $0.name == "expand" }.map(\.value), ["sha"])
        XCTAssertFalse(queryItems.contains { $0.name == "full" })
    }

    /// The original V4.1 repository and 1017's are retained publications since
    /// 1214 replaced them: the listing neither lists nor resolves them, and
    /// 1214's repository is the V4.1 row. A fresh install is offered 1214 only.
    func testTheListingNeitherListsNorResolvesARetainedPublication() async throws {
        let revision = String(repeating: "a", count: 40)
        let retained = [
            "nanguoyu/DeepSeek-V4.1-Flash-minirun", "nanguoyu/DeepSeek-V4.1-Flash-1017-minirun",
        ]
        let list = try JSONSerialization.data(
            withJSONObject: (retained + ["nanguoyu/DeepSeek-V4.1-Flash-1214-minirun"]).map {
                ["id": $0, "sha": revision]
            })
        let transport = CatalogScriptedTransport([
            .init(pathFragment: "/api/models", body: list)
        ])
        let source = HuggingFaceCatalogSource(
            endpoint: URL(string: "https://catalog.example")!, transport: transport)

        let published = try await source.listPublishedModels()

        XCTAssertEqual(published.map(\.id), [.deepseekV41Flash])
        XCTAssertEqual(
            published.map(\.repository.repoID), ["nanguoyu/DeepSeek-V4.1-Flash-1214-minirun"])
        XCTAssertEqual(published.map(\.displayName), ["DeepSeek V4.1 Flash 1214"])
        XCTAssertEqual(published.map(\.precisionTag), ["4-bit"])
        for repository in retained {
            do {
                _ = try await source.resolvePublishedModel(
                    PublishedModelReference(
                        id: .discoveredHuggingFaceRepository(repository),
                        displayName: "DeepSeek-V4.1-Flash",
                        repository: HuggingFaceRepoRef(repoID: repository, revision: revision)))
                XCTFail("\(repository), a retained publication, was resolved")
            } catch {}
        }
        let requests = await transport.capturedRequests()
        XCTAssertEqual(requests.count, 1, "nothing about the retained repository was fetched")
    }

    func testResolvingOnePublishedModelWalksOnlyThatPinnedTree() async throws {
        let revision = String(repeating: "c", count: 40)
        let entries = [
            catalogGitEntry(path: "README.md", size: 3),
            catalogGitEntry(path: "unit/weights.bin", size: 17),
        ]
        let transport = CatalogScriptedTransport([
            .init(
                pathFragment: "/nanguoyu/Zeta-minirun/tree/",
                body: try catalogTreeData(entries)),
            .init(
                pathFragment: "/nanguoyu/Zeta-minirun/revision/",
                body: try catalogAuthorityData(revision: revision, entries: entries)),
        ])
        let source = HuggingFaceCatalogSource(
            endpoint: URL(string: "https://catalog.example")!, transport: transport)
        let reference = PublishedModelReference(
            id: .discoveredHuggingFaceRepository("nanguoyu/Zeta-minirun"),
            displayName: "Zeta",
            repository: HuggingFaceRepoRef(
                repoID: "nanguoyu/Zeta-minirun", revision: revision))

        let descriptor = try await source.resolvePublishedModel(reference)

        XCTAssertEqual(descriptor.id, reference.id)
        XCTAssertEqual(descriptor.source.repo, reference.repository)
        XCTAssertEqual(descriptor.payloadBytes, 17)
        XCTAssertEqual(descriptor.metadataBytes, 3)
        let requests = await transport.capturedRequests()
        XCTAssertEqual(requests.count, 2)
        XCTAssertFalse(requests.contains { $0.url.path.hasSuffix("/api/models") })
    }

    func testResolvingOnePublishedModelMergesWithTheExistingOfflineCatalog() async throws {
        let existing = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let seeded = ModelCatalogSnapshot(
            generatedAt: .distantPast, origin: .cached, models: [existing])
        let cache = MemoryCatalogCache(seeded: seeded)
        let revision = String(repeating: "d", count: 40)
        let entries = [catalogGitEntry(path: "weights.bin", size: 23)]
        let source = HuggingFaceCatalogSource(
            endpoint: URL(string: "https://catalog.example")!,
            transport: CatalogScriptedTransport([
                .init(
                    pathFragment: "/nanguoyu/Zeta-minirun/tree/",
                    body: try catalogTreeData(entries)),
                .init(
                    pathFragment: "/nanguoyu/Zeta-minirun/revision/",
                    body: try catalogAuthorityData(revision: revision, entries: entries)),
            ]))
        let catalog = ModelCatalog(
            live: source,
            bundled: ModelCatalogSnapshot(
                generatedAt: .distantPast, origin: .bundled, models: []),
            cache: cache)
        let reference = PublishedModelReference(
            id: .discoveredHuggingFaceRepository("nanguoyu/Zeta-minirun"),
            displayName: "Zeta",
            repository: HuggingFaceRepoRef(
                repoID: "nanguoyu/Zeta-minirun", revision: revision))

        let result = try await catalog.resolvePublishedModel(reference)

        XCTAssertEqual(Set(result.snapshot.models.map(\.id)), Set([.kimiK3, reference.id]))
        XCTAssertEqual(try cache.load(), result.snapshot)
    }

    func testBundledDeepSeekV4FlashPinsChatCapableRevision44467e2442de() throws {
        let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV4Flash))
        XCTAssertEqual(
            descriptor.source.repo,
            HuggingFaceRepoRef(
                repoID: "nanguoyu/DeepSeek-V4-Flash-0731-minirun",
                revision: "44467e2442de88338cc2491204573902084ef4f3"))
        XCTAssertEqual(descriptor.payloadFileCount, 577)
        XCTAssertEqual(descriptor.payloadBytes, 166_893_192_184)
        XCTAssertEqual(descriptor.metadataFileCount, 53)
        XCTAssertEqual(descriptor.metadataBytes, 6_899_052)
        XCTAssertEqual(descriptor.totalFileCount, 630)
        XCTAssertEqual(descriptor.totalBytes, 166_900_091_236)
        XCTAssertEqual(descriptor.largestFileBytes, 1_140_867_072)
    }

    func testResolvingOnePublishedModelOnFreshInstallDoesNotPersistUnresolvedBundledEntries()
        async throws
    {
        let cache = MemoryCatalogCache(seeded: nil)
        let revision = String(repeating: "d", count: 40)
        let entries = [
            catalogGitEntry(path: "README.md", size: 12),
            catalogGitEntry(path: "layer00/weights.bin", size: 23),
        ]
        let source = HuggingFaceCatalogSource(
            endpoint: URL(string: "https://catalog.example")!,
            transport: CatalogScriptedTransport([
                .init(
                    pathFragment: "/nanguoyu/Kimi-K3-minirun/tree/",
                    body: try catalogTreeData(entries)),
                .init(
                    pathFragment: "/nanguoyu/Kimi-K3-minirun/revision/",
                    body: try catalogAuthorityData(revision: revision, entries: entries)),
            ]))
        let catalog = ModelCatalog(
            live: source,
            bundled: ModelCatalog.bundled,
            cache: cache)
        let reference = PublishedModelReference(
            id: .kimiK3,
            displayName: "Kimi K3",
            precisionTag: "4-bit",
            repository: HuggingFaceRepoRef(
                repoID: "nanguoyu/Kimi-K3-minirun", revision: revision))

        let result = try await catalog.resolvePublishedModel(reference)

        XCTAssertEqual(result.snapshot.origin, .live)
        XCTAssertEqual(result.snapshot.models.map(\.id), [.kimiK3])
        XCTAssertNil(result.snapshot.descriptor(.deepseekV4Flash))
        let persisted = try XCTUnwrap(try cache.load())
        XCTAssertEqual(persisted.models.map(\.id), [.kimiK3])
        XCTAssertNil(persisted.descriptor(.deepseekV4Flash))
    }

    func testLiveCatalogueKeepsKnownIdentityAndSurfacesANewMinirunRepository() async throws {
        let bundledKnown = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let knownRevision = try XCTUnwrap(bundledKnown.source.repo?.revision)
        let unknownRevision = String(repeating: "b", count: 40)
        let list = try JSONSerialization.data(withJSONObject: [
            ["id": "nanguoyu/Kimi-K3-minirun", "sha": knownRevision],
            ["id": "nanguoyu/Zeta-minirun", "sha": unknownRevision],
            ["id": "nanguoyu/not-a-product-repository", "sha": knownRevision],
        ])
        let knownEntries = [
            catalogGitEntry(path: "README.md", size: 2),
            catalogGitEntry(path: "layer01/weights.bin", size: 11),
        ]
        let unknownEntries = [
            catalogGitEntry(path: "README.md", size: 3),
            catalogGitEntry(path: "unit/manifest.json", size: 5),
            catalogGitEntry(path: "unit/weights.bin", size: 7),
        ]
        let knownTree = try catalogTreeData(knownEntries)
        let unknownTree = try catalogTreeData(unknownEntries)
        let transport = CatalogScriptedTransport([
            .init(pathFragment: "/api/models", body: list),
            .init(pathFragment: "/nanguoyu/Kimi-K3-minirun/tree/", body: knownTree),
            .init(
                pathFragment: "/nanguoyu/Kimi-K3-minirun/revision/",
                body: try catalogAuthorityData(revision: knownRevision, entries: knownEntries)),
            .init(pathFragment: "/nanguoyu/Zeta-minirun/tree/", body: unknownTree),
            .init(
                pathFragment: "/nanguoyu/Zeta-minirun/revision/",
                body: try catalogAuthorityData(revision: unknownRevision, entries: unknownEntries)),
        ])

        let snapshot = try await HuggingFaceCatalogSource(
            endpoint: URL(string: "https://catalog.example")!, transport: transport
        ).fetch()

        let known = try XCTUnwrap(snapshot.descriptor(.kimiK3))
        XCTAssertEqual(known.id, .kimiK3)
        XCTAssertEqual(known.architecture, bundledKnown.architecture)
        XCTAssertEqual(known.layout, bundledKnown.layout)
        XCTAssertEqual(known.runner, bundledKnown.runner)
        XCTAssertEqual(known.source.repo?.revision, knownRevision)

        let discoveredID = ModelID.discoveredHuggingFaceRepository(
            "nanguoyu/Zeta-minirun")
        let discovered = try XCTUnwrap(snapshot.descriptor(discoveredID))
        XCTAssertEqual(discovered.displayName, "Zeta")
        XCTAssertEqual(discovered.architecture, .unrecognized)
        XCTAssertEqual(discovered.layout, .unrecognized)
        XCTAssertEqual(discovered.runner, .none)
        XCTAssertNil(discovered.minimumBudgetBytes)
        XCTAssertEqual(discovered.source.repo?.revision, unknownRevision)
        XCTAssertEqual(discovered.payloadBytes, 7)
        XCTAssertEqual(discovered.metadataBytes, 8)
        XCTAssertEqual(discovered.payloadFileCount, 1)
        XCTAssertEqual(discovered.metadataFileCount, 2)
        XCTAssertEqual(discovered.largestFileBytes, 7)
        XCTAssertEqual(discovered.totalBytes, 15)
        XCTAssertEqual(discovered.notes.count, 1)
        XCTAssertTrue(discovered.notes[0].contains("does not recognize"))

        let cached = try MinirunKitJSON.encoder().encode(snapshot)
        let decoded = try MinirunKitJSON.decoder().decode(ModelCatalogSnapshot.self, from: cached)
        XCTAssertEqual(
            decoded.models, snapshot.models,
            "an open-catalog entry must survive the cache boundary with its unknown capability intact")
        XCTAssertEqual(decoded.schemaVersion, snapshot.schemaVersion)
        XCTAssertEqual(decoded.origin, snapshot.origin)

        let requests = await transport.capturedRequests()
        XCTAssertEqual(requests.count, 5, "unrelated author repositories must not be walked")
        XCTAssertTrue(requests[0].url.absoluteString.contains("author=nanguoyu"))
        XCTAssertTrue(requests[0].url.absoluteString.contains("expand=sha"))
    }

    func testRecognizedRepositoriesUseStableRepositoryIdentity() throws {
        let bundled = ModelCatalog.bundled.models.compactMap { descriptor -> (HuggingFaceRepoRef, ModelID)? in
            guard let repo = descriptor.source.repo,
                descriptor.architecture != .unrecognized,
                descriptor.layout != .unrecognized
            else { return nil }
            return (repo, descriptor.id)
        }
        XCTAssertEqual(HuggingFaceCatalogSource.recognizedRepos.count, bundled.count)
        for (repo, id) in bundled {
            XCTAssertEqual(HuggingFaceCatalogSource.recognizedRepos[repo.repoID], id)
        }
        XCTAssertEqual(bundled.count, 7)
    }

    func testKnownRepositoryAtANewRevisionKeepsItsFormatIdentityButPinsTheNewTree() async throws {
        let bundled = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let revision = String(repeating: "f", count: 40)
        XCTAssertNotEqual(revision, bundled.source.repo?.revision)
        let list = try JSONSerialization.data(withJSONObject: [
            ["id": "nanguoyu/Kimi-K3-minirun", "sha": revision]
        ])
        let entries = [
            catalogGitEntry(path: "README.md", size: 2),
            catalogGitEntry(path: "layer01/weights.bin", size: 11),
        ]
        let transport = CatalogScriptedTransport([
            .init(pathFragment: "/api/models", body: list),
            .init(
                pathFragment: "/nanguoyu/Kimi-K3-minirun/tree/",
                body: try catalogTreeData(entries)),
            .init(
                pathFragment: "/nanguoyu/Kimi-K3-minirun/revision/",
                body: try catalogAuthorityData(revision: revision, entries: entries)),
        ])

        let snapshot = try await HuggingFaceCatalogSource(
            endpoint: URL(string: "https://catalog.example")!, transport: transport
        ).fetch()

        let current = try XCTUnwrap(snapshot.descriptor(.kimiK3))
        XCTAssertEqual(current.source.repo?.revision, revision)
        XCTAssertEqual(current.architecture, bundled.architecture)
        XCTAssertEqual(current.layout, bundled.layout)
        XCTAssertEqual(current.runner, bundled.runner)
        XCTAssertEqual(current.minimumBudgetBytes, bundled.minimumBudgetBytes)
        XCTAssertEqual(current.payloadBytes, 11)
        XCTAssertEqual(current.metadataBytes, 2)

        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-revision-bound-catalog-\(UUID().uuidString)")
        let cache = FileCatalogCache(url: directory.appendingPathComponent("catalog.json"))
        defer { try? FileManager.default.removeItem(at: directory) }
        try cache.save(snapshot)
        let cached = try XCTUnwrap(cache.load())
        XCTAssertEqual(cached.descriptor(.kimiK3), current)
    }

    func testLiveCatalogueRejectsAmbiguousDuplicateRepositoryEntries() async throws {
        let list = try JSONSerialization.data(withJSONObject: [
            [
                "id": "nanguoyu/Future-minirun",
                "sha": String(repeating: "a", count: 40),
            ],
            [
                "id": "nanguoyu/Future-minirun",
                "sha": String(repeating: "b", count: 40),
            ],
        ])
        let transport = CatalogScriptedTransport([
            .init(pathFragment: "/api/models", body: list)
        ])

        do {
            _ = try await HuggingFaceCatalogSource(
                endpoint: URL(string: "https://catalog.example")!, transport: transport
            ).fetch()
            XCTFail("an ambiguous repository listing must be refused")
        } catch {
            guard case CatalogError.malformedResponse(let detail)? = error as? CatalogError else {
                return XCTFail("expected malformedResponse, got \(error)")
            }
            XCTAssertTrue(detail.contains("more than once"), detail)
        }
        let requests = await transport.capturedRequests()
        XCTAssertEqual(requests.count, 1)
    }

    func testLiveCatalogueFollowsAuthorizedListPaginationAndMergesExactDuplicates() async throws {
        let revision = String(repeating: "a", count: 40)
        let pageOne = try JSONSerialization.data(withJSONObject: [
            ["id": "nanguoyu/Future-minirun", "sha": revision]
        ])
        let pageTwo = try JSONSerialization.data(withJSONObject: [
            ["id": "nanguoyu/Future-minirun", "sha": revision]
        ])
        let entries = [catalogGitEntry(path: "weights.bin", size: 7)]
        let transport = CatalogScriptedTransport([
            .init(
                pathFragment: "/hub/api/models?author=nanguoyu&expand=sha", body: pageOne,
                headers: [
                    "Link": "<https://catalog.example/hub/api/models?author=nanguoyu&expand=sha&cursor=second>; rel=\"next\""
                ]),
            .init(pathFragment: "cursor=second", body: pageTwo),
            .init(
                pathFragment: "/nanguoyu/Future-minirun/tree/",
                body: try catalogTreeData(entries)),
            .init(
                pathFragment: "/nanguoyu/Future-minirun/revision/",
                body: try catalogAuthorityData(revision: revision, entries: entries)),
        ])

        let snapshot = try await HuggingFaceCatalogSource(
            endpoint: URL(string: "https://catalog.example/hub")!, transport: transport,
            token: { "catalog-token" }
        ).fetch()

        XCTAssertEqual(snapshot.models.count, 1)
        XCTAssertEqual(snapshot.models[0].source.repo?.revision, revision)
        let requests = await transport.capturedRequests()
        XCTAssertEqual(requests.count, 4)
        XCTAssertEqual(requests[0].headers["authorization"], "Bearer catalog-token")
        XCTAssertEqual(requests[1].headers["authorization"], "Bearer catalog-token")
    }

    func testLiveCatalogueRejectsConflictingDuplicateAcrossPages() async throws {
        let firstRevision = String(repeating: "a", count: 40)
        let secondRevision = String(repeating: "b", count: 40)
        let pageOne = try JSONSerialization.data(withJSONObject: [
            ["id": "nanguoyu/Future-minirun", "sha": firstRevision]
        ])
        let pageTwo = try JSONSerialization.data(withJSONObject: [
            ["id": "nanguoyu/Future-minirun", "sha": secondRevision]
        ])
        let transport = CatalogScriptedTransport([
            .init(
                pathFragment: "/api/models", body: pageOne,
                headers: [
                    "link": "<https://catalog.example/api/models?author=nanguoyu&expand=sha&cursor=2>; rel=next"
                ]),
            .init(pathFragment: "cursor=2", body: pageTwo),
        ])

        do {
            _ = try await HuggingFaceCatalogSource(
                endpoint: URL(string: "https://catalog.example")!, transport: transport
            ).fetch()
            XCTFail("an ambiguous cross-page repository listing must be refused")
        } catch let error as CatalogError {
            guard case .malformedResponse(let detail) = error else {
                return XCTFail("unexpected error: \(error)")
            }
            XCTAssertTrue(detail.contains("more than once"), detail)
        }
        let requests = await transport.capturedRequests()
        XCTAssertEqual(requests.count, 2, "no repository tree may be read after list ambiguity")
    }

    func testListPageIdentityDoesNotAliasEncodedCursorDelimitersWithSeparateItems() async throws {
        let empty = try JSONSerialization.data(withJSONObject: [])
        let transport = CatalogScriptedTransport([
            .init(
                pathFragment: "/api/models", body: empty,
                headers: [
                    "link": "<https://catalog.example/api/models?author=nanguoyu&expand=sha&cursor=x%26limit%3D1>; rel=next"
                ]),
            .init(
                pathFragment: "cursor=x%26limit%3D1", body: empty,
                headers: [
                    "link": "<https://catalog.example/api/models?author=nanguoyu&expand=sha&cursor=x&limit=1>; rel=next"
                ]),
            .init(pathFragment: "cursor=x&limit=1", body: empty),
        ])

        let snapshot = try await HuggingFaceCatalogSource(
            endpoint: URL(string: "https://catalog.example")!, transport: transport
        ).fetch()

        XCTAssertTrue(snapshot.models.isEmpty)
        let requests = await transport.capturedRequests()
        XCTAssertEqual(requests.count, 3)
    }

    func testLiveCatalogueRejectsUnauthorizedAndRepeatedNextPages() async throws {
        let empty = try JSONSerialization.data(withJSONObject: [])
        let unauthorizedTargets = [
            "https://evil.example/api/models?author=nanguoyu&expand=sha&cursor=2",
            "http://catalog.example/api/models?author=nanguoyu&expand=sha&cursor=2",
            "https://catalog.example:444/api/models?author=nanguoyu&expand=sha&cursor=2",
            "https://catalog.example/api/models/other?author=nanguoyu&expand=sha&cursor=2",
            "https://catalog.example/api/models?author=attacker&expand=sha&cursor=2",
            "https://catalog.example/api/models?author=nanguoyu&expand=downloads&cursor=2",
            "https://catalog.example/api/models?author=nanguoyu&author=nanguoyu&expand=sha&cursor=2",
            "https://catalog.example/api/models?author=nanguoyu&expand=sha&cursor=2&cursor=3",
            "https://catalog.example/api/models?author=nanguoyu&expand=sha&access_token=secret",
            "https://catalog.example/api/models?author=nanguoyu&expand=sha&expand=downloads",
            "https://catalog.example/api/models?author=nanguoyu&expand=sha&cursor=",
            "https://catalog.example/api/models?author=nanguoyu&expand=sha&p=-1",
            "https://catalog.example/api/models?author=nanguoyu&expand=sha&limit=all",
        ]
        for target in unauthorizedTargets {
            let transport = CatalogScriptedTransport([
                .init(
                    pathFragment: "/api/models", body: empty,
                    headers: ["link": "<\(target)>; rel=\"next\""])
            ])
            do {
                _ = try await HuggingFaceCatalogSource(
                    endpoint: URL(string: "https://catalog.example")!, transport: transport
                ).fetch()
                XCTFail("unauthorized next page was accepted: \(target)")
            } catch let error as CatalogError {
                guard case .malformedResponse = error else {
                    return XCTFail("unexpected error for \(target): \(error)")
                }
            }
            let requests = await transport.capturedRequests()
            XCTAssertEqual(requests.count, 1, "an unauthorized target must not receive a request")
        }

        let loopTransport = CatalogScriptedTransport([
            .init(
                pathFragment: "/api/models", body: empty,
                headers: [
                    "link": "<https://catalog.example/api/models?expand=sha&author=nanguoyu>; rel=next"
                ])
        ])
        do {
            _ = try await HuggingFaceCatalogSource(
                endpoint: URL(string: "https://catalog.example")!, transport: loopTransport
            ).fetch()
            XCTFail("a reordered duplicate page was accepted")
        } catch let error as CatalogError {
            guard case .malformedResponse(let detail) = error else {
                return XCTFail("unexpected error: \(error)")
            }
            XCTAssertTrue(detail.contains("paginated back"), detail)
        }
        let loopRequests = await loopTransport.capturedRequests()
        XCTAssertEqual(loopRequests.count, 1)
    }

    func testNewMinirunRepositoryWithoutAPinnedCommitIsRefusedBeforeTreeAccess() async throws {
        let list = try JSONSerialization.data(withJSONObject: [
            ["id": "nanguoyu/Future-minirun", "sha": "main"]
        ])
        let transport = CatalogScriptedTransport([
            .init(pathFragment: "/api/models", body: list)
        ])

        do {
            _ = try await HuggingFaceCatalogSource(
                endpoint: URL(string: "https://catalog.example")!, transport: transport
            ).fetch()
            XCTFail("a moving repository revision must be refused")
        } catch {
            XCTAssertEqual(
                error as? CatalogError,
                .unpinnedRevision(repoID: "nanguoyu/Future-minirun", given: "main"))
        }
        let requests = await transport.capturedRequests()
        XCTAssertEqual(requests.count, 1, "the unpinned repository tree must not be requested")
    }

    func testLiveCatalogueIgnoresCrossAuthorAndNonCanonicalRepositories() async throws {
        let revision = String(repeating: "a", count: 40)
        let list = try JSONSerialization.data(withJSONObject: [
            ["id": "attacker/Injected-minirun", "sha": revision],
            ["id": "nanguoyu/../Injected-minirun", "sha": revision],
            ["id": "nanguoyu/%2e%2e-minirun", "sha": revision],
            ["id": "nanguoyu/owner\\x-minirun", "sha": revision],
            ["id": "nanguoyu/space name-minirun", "sha": revision],
            ["id": "nanguoyu/control\u{0001}-minirun", "sha": revision],
            ["id": "nanguoyu/-minirun", "sha": revision],
            ["id": "nanguoyu/Nested-minirun/extra", "sha": revision],
            ["id": "nanguoyu/Case-MINIRUN", "sha": revision],
        ])
        let transport = CatalogScriptedTransport([
            .init(pathFragment: "/api/models", body: list)
        ])

        let snapshot = try await HuggingFaceCatalogSource(
            endpoint: URL(string: "https://catalog.example")!, transport: transport
        ).fetch()

        XCTAssertTrue(snapshot.models.isEmpty)
        XCTAssertNil(
            snapshot.descriptor(.kimiK3),
            "a live fetch that found nothing must not be backfilled from the bundled catalogue")
        let requests = await transport.capturedRequests()
        XCTAssertEqual(requests.count, 1)
    }

    func testLiveCatalogueSaturatesMaliciousTreeByteTotals() async throws {
        let revision = String(repeating: "c", count: 40)
        let list = try JSONSerialization.data(withJSONObject: [
            ["id": "nanguoyu/Overflow-minirun", "sha": revision]
        ])
        let oid = String(repeating: "d", count: 64)
        let gitOID = String(repeating: "e", count: 40)
        let tree = Data(
            """
            [
              {"type":"file","path":"payload/a.bin","lfs":{"oid":"\(oid)","size":18446744073709551615}},
              {"type":"file","path":"payload/b.bin","lfs":{"oid":"\(oid)","size":1}},
              {"type":"file","path":"README.md","size":5,"oid":"\(gitOID)"}
            ]
            """.utf8)
        let transport = CatalogScriptedTransport([
            .init(pathFragment: "/api/models", body: list),
            .init(pathFragment: "/nanguoyu/Overflow-minirun/tree/", body: tree),
            .init(
                pathFragment: "/nanguoyu/Overflow-minirun/revision/",
                body: try catalogAuthorityData(
                    revision: revision,
                    paths: ["payload/a.bin", "payload/b.bin", "README.md"])),
        ])

        let snapshot = try await HuggingFaceCatalogSource(
            endpoint: URL(string: "https://catalog.example")!, transport: transport
        ).fetch()
        let model = try XCTUnwrap(
            snapshot.descriptor(
                .discoveredHuggingFaceRepository("nanguoyu/Overflow-minirun")))

        XCTAssertEqual(model.payloadBytes, UInt64.max)
        XCTAssertEqual(model.metadataBytes, 5)
        XCTAssertEqual(model.totalBytes, UInt64.max)
        XCTAssertEqual(model.largestFileBytes, UInt64.max)
    }

    func testOpenCatalogueRejectsStableTreeTruncationAgainstPinnedSiblingAuthority() async throws {
        let revision = String(repeating: "d", count: 40)
        let list = try JSONSerialization.data(withJSONObject: [
            ["id": "nanguoyu/Future-minirun", "sha": revision]
        ])
        let truncated = [catalogGitEntry(path: "README.md", size: 2)]
        let transport = CatalogScriptedTransport([
            .init(pathFragment: "/api/models", body: list),
            .init(
                pathFragment: "/nanguoyu/Future-minirun/tree/",
                body: try catalogTreeData(truncated)),
            .init(
                pathFragment: "/nanguoyu/Future-minirun/revision/",
                body: try catalogAuthorityData(
                    revision: revision,
                    paths: ["README.md", "unit/weights.bin"])),
        ])

        do {
            _ = try await HuggingFaceCatalogSource(
                endpoint: URL(string: "https://catalog.example")!, transport: transport
            ).fetch()
            XCTFail("an open repository derived a descriptor from a truncated tree")
        } catch let error as CatalogError {
            guard case .malformedResponse(let detail) = error else {
                return XCTFail("unexpected error: \(error)")
            }
            XCTAssertTrue(detail.contains("not complete"), detail)
            XCTAssertTrue(detail.contains("unit/weights.bin"), detail)
        }
    }

    // MARK: - Fitness

    func testK3IsRefusedOnADeviceThatCannotOfferItsMeasuredMinimum() throws {
        let k3 = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let small = DeviceProfile(
            platform: .iOS, processMemoryBudgetBytes: 3_000_000_000,
            hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true)
        let fitness = k3.fitness(on: small)
        XCTAssertEqual(fitness.verdict, .refused)
        XCTAssertEqual(fitness.requiredFreeBytes, k3.totalBytes)
        XCTAssertEqual(fitness.headroomBytes, 3_000_000_000 - 5_800_000_000)
    }

    func testAModelWithNoRunnerSaysSoRatherThanGuessing() throws {
        let h3 = try XCTUnwrap(ModelCatalog.bundled.descriptor(.minimaxH3))
        let big = DeviceProfile(
            platform: .macOS, processMemoryBudgetBytes: 128 << 30,
            hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: false)
        XCTAssertEqual(h3.fitness(on: big).verdict, .noRunner)
        XCTAssertNil(h3.fitness(on: big).headroomBytes)
    }

    func testAnIPhoneWithoutTheEntitlementIsRunnableWithCaveats() throws {
        let k3 = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let phone = DeviceProfile(
            platform: .iOS, processMemoryBudgetBytes: 10_000_000_000,
            hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: false)
        XCTAssertEqual(k3.fitness(on: phone).verdict, .runnableWithCaveats)

        let entitled = DeviceProfile(
            platform: .iOS, processMemoryBudgetBytes: 10_000_000_000,
            hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true)
        XCTAssertEqual(k3.fitness(on: entitled).verdict, .runnable)
    }

    func testDescriptorSummariesAndHeadroomSaturateAtPublicIntegerBounds() {
        let model = ModelDescriptor(
            id: ModelID("overflow-fixture"), displayName: "Overflow fixture",
            architecture: .kimiK3MoE, layout: .k3FlagshipLayerStreams,
            source: .locallyBuilt(tool: "test"),
            payloadBytes: .max, metadataBytes: 1,
            payloadFileCount: .max, metadataFileCount: 1, largestFileBytes: .max,
            minimumBudgetBytes: .max, runner: .decodeRunner,
            licenseName: "test", licenseAcknowledgementRequired: false, notes: [])
        XCTAssertEqual(model.totalBytes, UInt64.max)
        XCTAssertEqual(model.totalFileCount, Int.max)

        let noMemory = DeviceProfile(
            platform: .macOS, processMemoryBudgetBytes: 0,
            hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: false)
        XCTAssertEqual(model.fitness(on: noMemory).headroomBytes, Int64.min)
    }

    // MARK: - Divergence

    func testDivergenceNamesEveryFieldThatMoved() throws {
        let bundled = ModelCatalog.bundled
        let k3 = try XCTUnwrap(bundled.descriptor(.kimiK3))
        let moved = ModelDescriptor(
            id: k3.id, displayName: k3.displayName, architecture: k3.architecture,
            layout: k3.layout,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: k3.source.repo!.repoID, revision: String(repeating: "a", count: 40))),
            payloadBytes: k3.payloadBytes + 1, metadataBytes: k3.metadataBytes,
            payloadFileCount: k3.payloadFileCount, metadataFileCount: k3.metadataFileCount,
            largestFileBytes: k3.largestFileBytes, minimumBudgetBytes: k3.minimumBudgetBytes,
            runner: k3.runner, licenseName: k3.licenseName,
            licenseAcknowledgementRequired: k3.licenseAcknowledgementRequired, notes: k3.notes)
        let live = ModelCatalogSnapshot(generatedAt: Date(), origin: .live, models: [moved])

        let divergence = live.divergence(from: bundled)
        let fields = Set(divergence.filter { $0.model == .kimiK3 }.map(\.field))
        XCTAssertTrue(fields.contains("payloadBytes"))
        XCTAssertTrue(fields.contains("revision"))
        // The models the live snapshot did not mention are reported missing
        // rather than assumed unchanged.
        XCTAssertEqual(
            divergence.filter { $0.field == "presence" }.count,
            ModelCatalog.bundled.models.count - 1)
    }

    func testIdenticalSnapshotsDivergeInNothing() {
        XCTAssertTrue(ModelCatalog.bundled.divergence(from: ModelCatalog.bundled).isEmpty)
    }

    // MARK: - Policy and fallback

    func testBundledOnlyNeverConsultsTheSourceOrTheCache() async {
        let source = ExplodingCatalogSource()
        let catalog = ModelCatalog(live: source, cache: ExplodingCache())
        let snapshot = await catalog.snapshot(.bundledOnly)
        XCTAssertEqual(snapshot.origin, .bundled)
        let calls = await source.callCount
        XCTAssertEqual(calls, 0)
    }

    func testAFailedLiveFetchFallsBackToTheCacheAndSaysSo() async throws {
        let cached = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live, models: ModelCatalog.bundled.models)
        let cache = MemoryCatalogCache(seeded: cached)
        let catalog = ModelCatalog(live: ExplodingCatalogSource(), cache: cache)
        let snapshot = await catalog.snapshot(.forceLive)
        XCTAssertEqual(snapshot.origin, .cached)
        XCTAssertEqual(snapshot.models.count, ModelCatalog.bundled.models.count)
    }

    func testAFailedLiveFetchWithNoCacheFallsBackToBundled() async {
        let catalog = ModelCatalog(live: ExplodingCatalogSource(), cache: MemoryCatalogCache())
        let origin = await catalog.snapshot(.forceLive).origin
        XCTAssertEqual(origin, .bundled)
    }

    /// `snapshot` never throws; `refresh` does. An operator who pressed Refresh
    /// is owed the reason it did not happen.
    func testRefreshThrowsWhereSnapshotWouldHaveFallenBack() async {
        let catalog = ModelCatalog(live: ExplodingCatalogSource(), cache: MemoryCatalogCache())
        do {
            _ = try await catalog.refresh()
            XCTFail("refresh should have thrown")
        } catch {
            XCTAssertEqual(error as? CatalogError, .malformedResponse("exploding source"))
        }
    }

    func testRefreshResultKeepsFreshSnapshotAndSurfacesCacheSaveFailure() async throws {
        let fresh = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live, models: ModelCatalog.bundled.models)
        let catalog = ModelCatalog(
            live: FixedCatalogSource(snapshot: fresh), cache: SaveFailingCatalogCache())

        let result = try await catalog.refreshResult()

        XCTAssertEqual(result.snapshot, fresh)
        XCTAssertNotNil(result.cacheWarning)
        XCTAssertTrue(result.cacheWarning?.contains("offline cache refused") == true)
        let memoized = await catalog.snapshot(.preferCachedWithin(3600))
        XCTAssertEqual(
            memoized, fresh,
            "a durability failure must not discard the usable live snapshot")
    }

    func testRefreshResultHasNoWarningWhenTheFreshSnapshotWasSaved() async throws {
        let fresh = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live, models: ModelCatalog.bundled.models)
        let result = try await ModelCatalog(
            live: FixedCatalogSource(snapshot: fresh), cache: MemoryCatalogCache()
        ).refreshResult()

        XCTAssertEqual(result.snapshot, fresh)
        XCTAssertNil(result.cacheWarning)
    }

    func testDescriptorThrowsForAModelTheCatalogueDoesNotHave() async {
        let catalog = ModelCatalog(live: ExplodingCatalogSource(), cache: MemoryCatalogCache())
        do {
            _ = try await catalog.descriptor(ModelID("not-a-model"))
            XCTFail("expected unknownModel")
        } catch {
            XCTAssertEqual(error as? CatalogError, .unknownModel(ModelID("not-a-model")))
        }
    }

    func testFileCacheRoundTrip() throws {
        let url = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-catalog-\(UUID().uuidString)")
            .appendingPathComponent("catalog.json")
        defer { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }
        let cache = FileCatalogCache(url: url)
        XCTAssertNil(try cache.load())
        try cache.save(ModelCatalog.bundled)
        XCTAssertEqual(try cache.load(), ModelCatalog.bundled)
    }

    // MARK: - URL construction

    func testResolveAndTreeURLsCarryTheRevision() {
        let repo = HuggingFaceRepoRef(
            repoID: "nanguoyu/Kimi-K3-minirun",
            revision: "159987d3ac437e0aceaff0763d43ddeb549b1842")
        XCTAssertEqual(
            repo.resolveURL(path: "layer01/layer01-w1.mxfp4tile").absoluteString,
            "https://huggingface.co/nanguoyu/Kimi-K3-minirun/resolve/159987d3ac437e0aceaff0763d43ddeb549b1842/layer01/layer01-w1.mxfp4tile"
        )
        let tree = repo.treeURL().absoluteString
        XCTAssertTrue(tree.hasPrefix(
            "https://huggingface.co/api/models/nanguoyu/Kimi-K3-minirun/tree/159987d3ac437e0aceaff0763d43ddeb549b1842"
        ))
        XCTAssertTrue(tree.contains("recursive=1"))
        XCTAssertTrue(tree.contains("expand=1"))
    }

    func testAnUnpinnedRevisionIsRefused() {
        XCTAssertFalse(HuggingFaceRepoRef(repoID: "x/y", revision: "main").isPinnedCommit)
        XCTAssertFalse(
            HuggingFaceRepoRef(repoID: "x/y", revision: String(repeating: "A", count: 40))
                .isPinnedCommit,
            "an upper-case hex string is not the form the API returns and must not be accepted")
    }

    func testRepositoryIDCanonicalFormRejectsAmbiguousURLSpellings() {
        XCTAssertTrue(
            HuggingFaceRepoRef.isCanonicalRepositoryID("nanguoyu/Future.Model_2-minirun"))
        for invalid in [
            "nanguoyu/%2e%2e-minirun",
            "nanguoyu/owner\\x-minirun",
            "nanguoyu/space name-minirun",
            "nanguoyu/control\u{0001}-minirun",
            "nanguoyu/ümlaut-minirun",
            "/absolute-minirun",
            "nanguoyu/nested/repo-minirun",
            "nanguoyu/..",
        ] {
            XCTAssertFalse(
                HuggingFaceRepoRef.isCanonicalRepositoryID(invalid),
                "ambiguous repository id was accepted: \(invalid.debugDescription)")
        }
    }
}

// MARK: - Doubles

actor ExplodingCatalogSource: ModelCatalogSource {
    private(set) var callCount = 0
    func fetch() async throws -> ModelCatalogSnapshot {
        callCount += 1
        throw CatalogError.malformedResponse("exploding source")
    }
}

struct FixedCatalogSource: ModelCatalogSource {
    let snapshot: ModelCatalogSnapshot
    func fetch() async throws -> ModelCatalogSnapshot { snapshot }
}

final class MemoryCatalogCache: CatalogCache, @unchecked Sendable {
    private let lock = NSLock()
    private var stored: ModelCatalogSnapshot?

    init(seeded: ModelCatalogSnapshot? = nil) { stored = seeded }

    func load() throws -> ModelCatalogSnapshot? {
        lock.lock()
        defer { lock.unlock() }
        return stored
    }

    func save(_ snapshot: ModelCatalogSnapshot) throws {
        lock.lock()
        stored = snapshot
        lock.unlock()
    }
}

struct ExplodingCache: CatalogCache {
    func load() throws -> ModelCatalogSnapshot? {
        XCTFail("the cache must not be consulted under .bundledOnly")
        return nil
    }
    func save(_ snapshot: ModelCatalogSnapshot) throws {
        XCTFail("the cache must not be written under .bundledOnly")
    }
}

struct SaveFailingCatalogCache: CatalogCache {
    func load() throws -> ModelCatalogSnapshot? { nil }
    func save(_ snapshot: ModelCatalogSnapshot) throws {
        throw CatalogError.malformedResponse("offline cache refused")
    }
}

private actor CatalogScriptedTransport: HTTPTransport {
    struct Step: Sendable {
        let pathFragment: String
        let body: Data
        let headers: [String: String]

        init(pathFragment: String, body: Data, headers: [String: String] = [:]) {
            self.pathFragment = pathFragment
            self.body = body
            self.headers = headers
        }
    }

    private var steps: [Step]
    private var requests: [HTTPRequest] = []

    init(_ steps: [Step]) { self.steps = steps }

    func data(for request: HTTPRequest) async throws -> HTTPResponse {
        requests.append(request)
        guard !steps.isEmpty else { throw CatalogScriptedTransportError.unexpectedRequest }
        let step = steps.removeFirst()
        guard request.url.absoluteString.contains(step.pathFragment) else {
            throw CatalogScriptedTransportError.wrongRequest(
                expected: step.pathFragment, actual: request.url.absoluteString)
        }
        return HTTPResponse(statusCode: 200, headers: step.headers, body: step.body)
    }

    func download(_ request: HTTPRequest, into sink: HTTPDownloadSink) async throws
        -> HTTPResponse
    {
        throw CatalogScriptedTransportError.unexpectedRequest
    }

    func capturedRequests() -> [HTTPRequest] { requests }
}

private enum CatalogScriptedTransportError: Error {
    case unexpectedRequest
    case wrongRequest(expected: String, actual: String)
}

private func catalogGitEntry(path: String, size: UInt64) -> [String: Any] {
    [
        "type": "file", "path": path, "size": NSNumber(value: size),
        "oid": String(repeating: "a", count: 40),
    ]
}

private func catalogTreeData(_ entries: [[String: Any]]) throws -> Data {
    try JSONSerialization.data(withJSONObject: entries)
}

private func catalogAuthorityData(
    revision: String, entries: [[String: Any]]
) throws -> Data {
    try catalogAuthorityData(
        revision: revision,
        paths: entries.compactMap { $0["path"] as? String })
}

private func catalogAuthorityData(revision: String, paths: [String]) throws -> Data {
    try JSONSerialization.data(withJSONObject: [
        "sha": revision,
        "siblings": paths.map { ["rfilename": $0] },
    ])
}

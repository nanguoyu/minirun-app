import MinirunKit
import StorageCore
import XCTest

@testable import MinirunApp

/// The invariants the contract copy exists to preserve. When MinirunKit lands
/// these tests should pass unchanged against the real types; if they do not,
/// the seam moved and this is where it shows.
final class ContractTests: XCTestCase {

    // MARK: The payload / metadata classification rule

    /// A file is metadata iff it sits at the repo root, or its last path
    /// component is `manifest.json`. Everything else is payload. This rule
    /// reproduces every published index's own counts, so it is an invariant and
    /// not a heuristic.
    func testClassificationRule() {
        XCTAssertFalse(RepoFileClassification.isPayload(path: "index.json"))
        XCTAssertFalse(RepoFileClassification.isPayload(path: "README.md"))
        XCTAssertFalse(RepoFileClassification.isPayload(path: ".gitattributes"))
        XCTAssertFalse(RepoFileClassification.isPayload(path: "layer01/manifest.json"))
        XCTAssertFalse(RepoFileClassification.isPayload(path: "dit-block-00/manifest.json"))
        XCTAssertTrue(RepoFileClassification.isPayload(path: "layer01/layer01-w1.mxfp4tile"))
        XCTAssertTrue(RepoFileClassification.isPayload(path: "global/global-deterministic.bin"))
        XCTAssertTrue(RepoFileClassification.isPayload(path: "layer01/notes.json"))
    }

    /// The plans the app builds must add up: payload + metadata == total, and
    /// the tree's payload figures must match what the index declares.
    func testEveryPlanBalancesAndReconciles() throws {
        for entry in CatalogFixtures.all {
            let plan = try XCTUnwrap(PlanBuilder.plan(for: entry))
            XCTAssertEqual(
                plan.payloadBytes + plan.metadataBytes, plan.totalBytes,
                "\(entry.id) payload + metadata ≠ total")
            XCTAssertEqual(
                plan.payloadBytes, entry.descriptor.payloadBytes,
                "\(entry.id) synthesized payload bytes drifted from the descriptor")
            XCTAssertEqual(
                plan.metadataBytes, entry.descriptor.metadataBytes,
                "\(entry.id) synthesized metadata bytes drifted from the descriptor")
            XCTAssertTrue(
                plan.reconciliation.agrees,
                "\(entry.id) index and tree disagree: "
                    + "\(plan.reconciliation.fileCountDelta) files, "
                    + "\(plan.reconciliation.byteDelta) bytes")
            XCTAssertEqual(
                Set(plan.files.map(\.path)).count, plan.files.count,
                "\(entry.id) preview plan contains duplicate repository paths")
        }
    }

    /// H3 keeps a handful of payload files as plain git blobs. A verifier that
    /// assumed one algorithm would silently skip them.
    func testH3CarriesBothDigestAlgorithms() throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.minimaxH3))
        let payload = plan.files.filter(\.isPayload)
        let gitBlobs = payload.filter { $0.digest.algorithm == .gitBlobSHA1 }
        XCTAssertEqual(gitBlobs.count, 16)
        XCTAssertTrue(gitBlobs.allSatisfy { $0.digest.hex.count == 40 })
        XCTAssertTrue(
            payload.filter { $0.digest.algorithm == .sha256 }
                .allSatisfy { $0.digest.hex.count == 64 })
    }

    func testAnUnrecognizedCatalogEntryNeverGetsASyntheticDownloadPlan() async throws {
        let descriptor = ModelDescriptor(
            id: .discoveredHuggingFaceRepository("nanguoyu/Future-minirun"),
            displayName: "Future",
            architecture: .unrecognized,
            layout: .unrecognized,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: "nanguoyu/Future-minirun",
                    revision: String(repeating: "a", count: 40))),
            payloadBytes: 100,
            metadataBytes: 10,
            payloadFileCount: 2,
            metadataFileCount: 1,
            largestFileBytes: 50,
            minimumBudgetBytes: nil,
            runner: .none,
            licenseName: "unstated",
            licenseAcknowledgementRequired: true,
            notes: [])
        let entry = AppCatalogAdapter.entry(from: descriptor)

        XCTAssertNil(PlanBuilder.plan(for: entry))
        do {
            _ = try await MockDownloadManager(entries: [entry]).plan(for: descriptor)
            XCTFail("an unknown layout must not be turned into guessed file paths")
        } catch {
            XCTAssertEqual(
                error as? CatalogError,
                .unrecognizedLayout(repoID: "nanguoyu/Future-minirun"))
        }
    }

    // MARK: Pinned revisions

    func testEveryPublishedRepoIsPinnedToACommit() {
        for entry in CatalogFixtures.all {
            guard case .huggingFaceRepo(let repo) = entry.descriptor.source else { continue }
            XCTAssertTrue(
                repo.isPinnedCommit,
                "\(entry.id) is not pinned to a 40-hex commit: \(repo.revision)")
            XCTAssertTrue(
                repo.resolveURL(path: "index.json", endpoint: HuggingFaceEndpoint.default)
                    .absoluteString.contains(repo.revision),
                "every URL must carry the revision")
        }
    }

    // MARK: Options are refused, never clamped

    func testInvalidOptionsAreRefusedByName() {
        var options = DownloadOptions()
        options.chunkBytes = 1234
        XCTAssertThrowsError(try options.validated()) { error in
            guard case DownloadError.invalidOption(let name, let value, let allowed)? =
                error as? DownloadError
            else { return XCTFail("expected invalidOption, got \(error)") }
            XCTAssertEqual(name, "chunkBytes")
            XCTAssertEqual(value, "1234")
            XCTAssertFalse(allowed.isEmpty)
        }

        var concurrency = DownloadOptions()
        concurrency.maximumConcurrentFiles = 99
        XCTAssertThrowsError(try concurrency.validated())

        XCTAssertNoThrow(try DownloadOptions().validated())
    }

    // MARK: Byte accounting

    func testProgressAccountsForEveryByte() {
        let job = DownloadJobID()
        let progress = DownloadProgress(
            job: job, planTotalBytes: 1_000, verifiedBytes: 400,
            fetchedUnverifiedBytes: 100, inFlightBytes: 60, remainingBytes: 440,
            filesTotal: 3, filesVerified: 1, filesFailed: 0, networkBytes: 560,
            wastedBytes: 0, instantaneousBytesPerSecond: 0, smoothedBytesPerSecond: 0,
            estimatedTimeRemaining: nil, startedAt: Date(), elapsed: 1)
        XCTAssertTrue(progress.accountsForEveryByte)

        let broken = DownloadProgress(
            job: job, planTotalBytes: 1_000, verifiedBytes: 400,
            fetchedUnverifiedBytes: 100, inFlightBytes: 60, remainingBytes: 1,
            filesTotal: 3, filesVerified: 1, filesFailed: 0, networkBytes: 560,
            wastedBytes: 0, instantaneousBytesPerSecond: 0, smoothedBytesPerSecond: 0,
            estimatedTimeRemaining: nil, startedAt: Date(), elapsed: 1)
        XCTAssertFalse(
            broken.accountsForEveryByte,
            "the identity has to be able to FAIL, or asserting it proves nothing")
    }

    func testByteAccountingDetectsUnattributedBytes() {
        let balanced = ByteAccounting(
            totalBytesRead: 300, deterministicBytesRead: 200, expertBytesRead: 100)
        XCTAssertTrue(balanced.isBalanced)
        XCTAssertEqual(balanced.unattributedBytes, 0)

        let leaking = ByteAccounting(
            totalBytesRead: 320, deterministicBytesRead: 200, expertBytesRead: 100)
        XCTAssertFalse(leaking.isBalanced)
        XCTAssertEqual(leaking.unattributedBytes, 20)

        // Splits are optional while a run is in flight; absent is not unbalanced.
        let partial = ByteAccounting(
            totalBytesRead: 320, deterministicBytesRead: nil, expertBytesRead: nil)
        XCTAssertTrue(partial.isBalanced)
        XCTAssertNil(partial.unattributedBytes)
    }

    /// The reconciliation this app's local copy got wrong, now settled by the
    /// kit: when the buckets overrun the total, there is no remainder to report.
    ///
    /// The old copy answered `0` here, and `0` is exactly what a run that
    /// balanced perfectly answers — so a double-counted read displayed as a
    /// clean split. Nil means unstated, and a screen that has to say something
    /// says "not stated" rather than "balanced".
    func testOverAttributedBytesHaveNoRemainderRatherThanAZeroOne() {
        let doubleCounted = ByteAccounting(
            totalBytesRead: 300, deterministicBytesRead: 200, expertBytesRead: 150)
        XCTAssertFalse(doubleCounted.isBalanced)
        XCTAssertNil(
            doubleCounted.unattributedBytes,
            "an over-attributed run has a broken identity, not a remainder of zero")

        let exact = ByteAccounting(
            totalBytesRead: 300, deterministicBytesRead: 200, expertBytesRead: 100)
        XCTAssertEqual(exact.unattributedBytes, 0)
    }

    // MARK: The CDN ETag trap

    /// `x-linked-etag` is the SHA-256. The CDN's own `ETag` is the Xet hash — a
    /// different number for the same bytes — and there is deliberately no
    /// accessor for it.
    func testLinkedETagIsUnquotedAndTheCDNETagIsNotExposed() {
        let response = HTTPResponse(
            statusCode: 302,
            headers: [
                "X-Linked-Etag": "\"ad7cd23e5f1b09c4\"",
                "X-Linked-Size": "5240799232",
                "X-Repo-Commit": "159987d3ac437e0aceaff0763d43ddeb549b1842",
                "ETag": "4aed07421f0b3d95",
            ],
            body: nil)
        XCTAssertEqual(response.linkedSHA256, "ad7cd23e5f1b09c4")
        XCTAssertEqual(response.linkedSizeBytes, 5_240_799_232)
        XCTAssertEqual(response.repoCommit, "159987d3ac437e0aceaff0763d43ddeb549b1842")
        XCTAssertNotEqual(response.linkedSHA256, response.headers["etag"])
    }

    func testContentRangeParses() {
        let response = HTTPResponse(
            statusCode: 206,
            headers: ["content-range": "bytes 1048576-2097151/5240799232"], body: nil)
        let range = response.contentRange
        XCTAssertEqual(range?.start, 1_048_576)
        XCTAssertEqual(range?.end, 2_097_151)
        XCTAssertEqual(range?.total, 5_240_799_232)
    }

    // MARK: Divergence

    func testDivergenceIsReportedFieldByField() async throws {
        let live = try await MockCatalogSource(simulateDivergence: true, latency: .zero).fetch()
        let divergences = live.divergence(from: CatalogFixtures.snapshot)
        XCTAssertFalse(divergences.isEmpty)
        XCTAssertTrue(divergences.contains { $0.field == "revision" })
        XCTAssertTrue(divergences.contains { $0.field == "payloadBytes" })
        XCTAssertTrue(divergences.allSatisfy { $0.model == .minimaxH3 })
    }

    func testNoDivergenceWhenTheLiveCatalogAgrees() async throws {
        let live = try await MockCatalogSource(latency: .zero).fetch()
        XCTAssertTrue(live.divergence(from: CatalogFixtures.snapshot).isEmpty)
    }
}

// MARK: - Design tokens

#if canImport(AppKit)
    import AppKit
    import SwiftUI

    /// The interface's own colours must be readable on the surfaces they land
    /// on, in both appearances. Everything else is a system colour.
    ///
    /// 4.5:1 is the WCAG AA floor for body text (DESIGN.md, section 11).
    final class MRTokenContrastTests: XCTestCase {

        private static let floor = 4.5

        /// The surfaces the accent is drawn on: pages and forms.
        private var surfaces: [(String, Color)] {
            [("background", MRColor.background), ("groupedBackground", MRColor.groupedBackground)]
        }

        func testTheAccentIsReadableOnEverySurfaceInBothAppearances() throws {
            let accent = try Self.accent()
            for appearance in [NSAppearance.Name.aqua, .darkAqua] {
                for (name, surface) in surfaces {
                    let ratio = Self.contrast(accent, NSColor(surface), in: appearance)
                    XCTAssertGreaterThanOrEqual(
                        ratio, Self.floor,
                        "the accent on \(name) in \(appearance.rawValue) is "
                            + String(format: "%.2f", ratio) + ":1")
                }
            }
        }

        /// White text on the accent fill: the primary button and the
        /// sidebar's selection on iPhone and iPad. The dark accent is made
        /// for text on black, and white on it was 3.1:1.
        func testWhiteIsReadableOnTheAccentFillInBothAppearances() {
            for appearance in [NSAppearance.Name.aqua, .darkAqua] {
                let ratio = Self.contrast(.white, NSColor(MRColor.accentFill), in: appearance)
                XCTAssertGreaterThanOrEqual(
                    ratio, Self.floor,
                    "white on accentFill in \(appearance.rawValue) is "
                        + String(format: "%.2f", ratio) + ":1")
            }
        }

        func testTheAccentChangesWithTheAppearance() throws {
            let accent = try Self.accent()
            XCTAssertNotEqual(
                Self.components(accent, in: .aqua), Self.components(accent, in: .darkAqua))
        }

        // MARK: Resolution

        /// The `AccentColor` asset, read from the app that hosts the tests.
        static func accent() throws -> NSColor {
            try XCTUnwrap(NSColor(named: "AccentColor"), "the app has no AccentColor asset")
        }

        static func components(_ color: NSColor, in appearance: NSAppearance.Name) -> [Double] {
            var out = [0.0, 0.0, 0.0]
            NSAppearance(named: appearance)!.performAsCurrentDrawingAppearance {
                guard let resolved = color.usingColorSpace(.sRGB) else { return }
                out = [
                    Double(resolved.redComponent), Double(resolved.greenComponent),
                    Double(resolved.blueComponent),
                ]
            }
            return out
        }

        private static func luminance(_ rgb: [Double]) -> Double {
            func channel(_ value: Double) -> Double {
                value <= 0.03928 ? value / 12.92 : pow((value + 0.055) / 1.055, 2.4)
            }
            return 0.2126 * channel(rgb[0]) + 0.7152 * channel(rgb[1]) + 0.0722 * channel(rgb[2])
        }

        static func contrast(_ a: NSColor, _ b: NSColor, in appearance: NSAppearance.Name) -> Double {
            let la = luminance(components(a, in: appearance))
            let lb = luminance(components(b, in: appearance))
            return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)
        }
    }
#endif

#if canImport(UIKit)
    import UIKit
#endif

/// Under Increase Contrast the accent takes its high-contrast variant: darker
/// in light, lighter in dark, at least 7:1 on the page (WCAG AAA) and more
/// than the standard accent (DESIGN.md, sections 3 and 11).
///
/// A Mac draws a high-contrast appearance only while the setting is on, and
/// `NSAppearance(named:)` hands back the standard one, so the figures come
/// from the asset catalog's source. On iPhone and iPad the system's own
/// resolution is checked as well.
final class MRAccentIncreasedContrastTests: XCTestCase {

    struct Variant: Hashable {
        var dark: Bool
        var increased: Bool
    }

    /// The page behind the accent: white in light, black on iPhone and iPad
    /// in dark, the Mac's text background (#1E1E1E) in dark.
    private static let lightPage = [1.0, 1.0, 1.0]
    private static let darkPage = [0x1E / 255.0, 0x1E / 255.0, 0x1E / 255.0]

    /// The four entries of `AccentColor.colorset`, as written.
    static func catalog() throws -> [Variant: [Double]] {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Resources/Assets.xcassets/AccentColor.colorset/Contents.json")
        let json = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        let colors = try XCTUnwrap(json["colors"] as? [[String: Any]])
        var out: [Variant: [Double]] = [:]
        for entry in colors {
            let appearances = entry["appearances"] as? [[String: String]] ?? []
            let variant = Variant(
                dark: appearances.contains { $0["appearance"] == "luminosity" && $0["value"] == "dark" },
                increased: appearances.contains { $0["appearance"] == "contrast" && $0["value"] == "high" })
            let color = try XCTUnwrap(entry["color"] as? [String: Any])
            let components = try XCTUnwrap(color["components"] as? [String: String])
            out[variant] = try ["red", "green", "blue"].map { key in
                let text = try XCTUnwrap(components[key])
                return Double(try XCTUnwrap(UInt8(text.dropFirst(2), radix: 16))) / 255
            }
        }
        return out
    }

    static func luminance(_ rgb: [Double]) -> Double {
        func channel(_ value: Double) -> Double {
            value <= 0.03928 ? value / 12.92 : pow((value + 0.055) / 1.055, 2.4)
        }
        return 0.2126 * channel(rgb[0]) + 0.7152 * channel(rgb[1]) + 0.0722 * channel(rgb[2])
    }

    static func contrast(_ a: [Double], _ b: [Double]) -> Double {
        let la = luminance(a)
        let lb = luminance(b)
        return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)
    }

    func testEachAppearanceHasItsOwnHighContrastAccent() throws {
        let catalog = try Self.catalog()
        for dark in [false, true] {
            let standard = try XCTUnwrap(catalog[Variant(dark: dark, increased: false)])
            let increased = try XCTUnwrap(
                catalog[Variant(dark: dark, increased: true)],
                "no high-contrast accent for \(dark ? "dark" : "light")")
            XCTAssertNotEqual(standard, increased)
        }
    }

    func testTheHighContrastAccentIsDarkerInLightAndLighterInDark() throws {
        let catalog = try Self.catalog()
        let light = try XCTUnwrap(catalog[Variant(dark: false, increased: false)])
        let lightHigh = try XCTUnwrap(catalog[Variant(dark: false, increased: true)])
        let dark = try XCTUnwrap(catalog[Variant(dark: true, increased: false)])
        let darkHigh = try XCTUnwrap(catalog[Variant(dark: true, increased: true)])
        XCTAssertLessThan(Self.luminance(lightHigh), Self.luminance(light))
        XCTAssertGreaterThan(Self.luminance(darkHigh), Self.luminance(dark))
    }

    func testTheHighContrastAccentReachesSevenToOneOnThePage() throws {
        let catalog = try Self.catalog()
        for (dark, page) in [(false, Self.lightPage), (true, Self.darkPage)] {
            let standard = try XCTUnwrap(catalog[Variant(dark: dark, increased: false)])
            let increased = try XCTUnwrap(catalog[Variant(dark: dark, increased: true)])
            let ratio = Self.contrast(increased, page)
            XCTAssertGreaterThanOrEqual(
                ratio, 7,
                "\(dark ? "dark" : "light"): " + String(format: "%.2f", ratio) + ":1")
            XCTAssertGreaterThan(ratio, Self.contrast(standard, page))
        }
    }

    /// In light the accent is also a fill under white text (a prominent
    /// button), and the darker variant keeps that readable.
    func testWhiteStaysReadableOnTheLightHighContrastAccent() throws {
        let increased = try XCTUnwrap(try Self.catalog()[Variant(dark: false, increased: true)])
        XCTAssertGreaterThanOrEqual(Self.contrast([1, 1, 1], increased), 7)
    }

    #if canImport(UIKit)
        /// The compiled catalog gives the system the variant under Increase
        /// Contrast.
        func testTheSystemDrawsTheVariantUnderIncreaseContrast() throws {
            let catalog = try Self.catalog()
            let accent = try XCTUnwrap(UIColor(named: "AccentColor", in: .main, compatibleWith: nil))
            for dark in [false, true] {
                for increased in [false, true] {
                    let traits = UITraitCollection(mutations: {
                        $0.userInterfaceStyle = dark ? .dark : .light
                        $0.accessibilityContrast = increased ? .high : .normal
                    })
                    let color = accent.resolvedColor(with: traits)
                    var red: CGFloat = 0
                    var green: CGFloat = 0
                    var blue: CGFloat = 0
                    var alpha: CGFloat = 0
                    XCTAssertTrue(color.getRed(&red, green: &green, blue: &blue, alpha: &alpha))
                    let variant = Variant(dark: dark, increased: increased)
                    let expected = try XCTUnwrap(catalog[variant])
                    XCTAssertEqual(Double(red), expected[0], accuracy: 0.002, "\(variant)")
                    XCTAssertEqual(Double(green), expected[1], accuracy: 0.002, "\(variant)")
                    XCTAssertEqual(Double(blue), expected[2], accuracy: 0.002, "\(variant)")
                }
            }
        }
    #endif
}

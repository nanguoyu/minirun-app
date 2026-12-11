import Foundation
import MinirunKit
import XCTest

@testable import MinirunApp

/// The storage assessment a folder's speed test produces, and the per-token
/// terms the app hands it.
final class VolumeAssessmentTests: XCTestCase {

    private let k3Bytes: UInt64 = 1_559_976_181_760

    /// The app hands the assessment the budget's own answers, so the
    /// assessment and the dial describe the same run.
    @MainActor
    func testTheAppsWorkloadsCarryTheBudgetsCacheFractionAndStagedFlag() throws {
        let model = AppModel.freshForTests()
        let workloads = model.assessmentWorkloads
        let k3 = try XCTUnwrap(workloads[.kimiK3])
        let plan = try XCTUnwrap(model.defaultBudgetPlan(for: .kimiK3))

        XCTAssertEqual(
            k3.deterministicBytesPerToken, CatalogFixtures.kimiK3.terms.deterministicBytesPerToken)
        XCTAssertEqual(k3.expertBytesPerToken, CatalogFixtures.kimiK3.terms.expertBytesPerToken)
        // Zero, and not a function of the budget any more. The derived ladder
        // reaches an expert only past full deterministic residency, so no budget
        // this device can state pins one and there is no cache fraction to pass.
        XCTAssertEqual(k3.expertCacheFraction, 0, accuracy: 1e-12)
        XCTAssertEqual(plan.hotSetBytes, 0)
        XCTAssertEqual(k3.deterministicOverlapsCompute, plan.stagedTierIsFunded)

        // A model this build cannot run gets no terms, so it gets no projected
        // token time anywhere.
        XCTAssertNil(workloads[.minimaxH3])
    }

    // MARK: - A report with nothing measured

    /// A report with no spot test carries a caution, keeps its fit checks, and
    /// projects nothing at all.
    func testAReportWithoutAMeasurementProjectsNothing() {
        let report = VolumeAssessmentReport(
            locationPath: "/Volumes/EMPTY", volumeName: "EMPTY", volumeMountPath: "/Volumes/EMPTY",
            space: FreeSpace(
                optimisticBytes: nil, dependableBytes: 400_000_000_000, totalBytes: nil,
                volumeName: "EMPTY", isReadOnly: false, isRemovable: true),
            assessedAt: Date(), spot: nil,
            caution: "nothing under '/Volumes/EMPTY' is large enough to measure a link with",
            classification: LinkClassifier.classify(bytesPerSecond: nil),
            verdicts: [
                ModelVerdict(
                    fit: FitCheck.check(
                        model: .kimiK3, displayName: "Kimi K3", catalogBytes: k3Bytes,
                        bytesOnDisk: nil, availableBytes: 400_000_000_000,
                        marginBytes: FreeSpaceHeadroom.standardBytes),
                    projection: nil)
            ])
        XCTAssertNil(report.measuredBytesPerSecond)
        XCTAssertNil(report.degradedLinkSentence)
        XCTAssertEqual(report.headline, report.caution)
        XCTAssertFalse(report.verdicts[0].fit.fits)
    }

    /// A degraded link says how much faster the alternative measured, and says
    /// it with the numbers rather than an adjective.
    func testADegradedLinkQuotesTheMultiple() throws {
        let report = makeMeasuredReport(bytesPerSecond: 0.95e9)
        let sentence = try XCTUnwrap(report.degradedLinkSentence)
        XCTAssertTrue(sentence.contains("3.0×"))
        XCTAssertTrue(report.headline.contains("MB/s"))
        XCTAssertNil(makeMeasuredReport(bytesPerSecond: 2.84e9).degradedLinkSentence)
    }

    // MARK: - Helpers

    private func makeMeasuredReport(bytesPerSecond: Double) -> VolumeAssessmentReport {
        let spot = ReadSpotResult(
            locationPath: "/Volumes/K3NVME",
            targets: [SpotTestTarget(path: "/Volumes/K3NVME/k3/layer00.tile", sizeBytes: 1 << 30)],
            sequentialBytesRead: 2_000_000_000,
            sequentialSeconds: 2_000_000_000 / bytesPerSecond,
            scatteredBytesRead: 1_073_741_824, scatteredSeconds: 1.5,
            scatteredReadCount: 256, scatteredReadBytes: 4 << 20, shortReadCount: 0,
            cacheBypassed: true, startedAt: Date(), durationSeconds: 4)
        return VolumeAssessmentReport(
            locationPath: "/Volumes/K3NVME", volumeName: "K3NVME",
            volumeMountPath: "/Volumes/K3NVME",
            space: FreeSpace(
                optimisticBytes: nil, dependableBytes: 2_000_000_000_000, totalBytes: nil,
                volumeName: "K3NVME", isReadOnly: true, isRemovable: true),
            assessedAt: Date(), spot: spot, caution: nil,
            classification: LinkClassifier.classify(bytesPerSecond: bytesPerSecond),
            verdicts: [])
    }
}

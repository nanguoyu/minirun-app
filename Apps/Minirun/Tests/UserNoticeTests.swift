import Foundation
import MinirunRunners
import StorageCore
import XCTest

@testable import MinirunApp
@testable import MinirunKit

/// Every failure path's notice against the tables of sections 3.2, 3.5, 3.6
/// and 3.8 of `docs/design/ui-audit-2026-12.md`, and the voice rules every
/// notice keeps: what happened and what to do, two short sentences at most,
/// the raw detail behind Copy Details and never in the text.
@MainActor
final class UserNoticeTests: XCTestCase {

    // MARK: - Blocking notices above the composer (3.2)

    func testEveryModelAvailabilityHasItsNotice() {
        let cases: [(ModelRunAvailability, String, UserNotice.Action?)] = [
            (.notFoundByScan, "Qwen4 35B-A3B isn't on this device.", .openModels),
            (.storageUnavailable, "Connect K3NVME to continue.", nil),
            (.incompleteArtifact, "Qwen4 35B-A3B is missing files.", .openModel),
            (.unverifiedArtifact, "Qwen4 35B-A3B needs a file check.", .checkFiles),
            (
                .runtimeUnavailable,
                "This version of Minirun can't chat with Qwen4 35B-A3B yet.", nil
            ),
            (.runtimeFilesUnavailable, "Qwen4 35B-A3B needs an update.", .openModel),
            (.missingFromCatalog, "This version of Minirun can't use Qwen4 35B-A3B.", nil),
            (.unrecognizedArtifact, "This version of Minirun can't use Qwen4 35B-A3B.", nil),
        ]
        for (availability, text, action) in cases {
            let notice = availability.notice(model: "Qwen4 35B-A3B", drive: "K3NVME")
            XCTAssertEqual(notice?.text, text, "\(availability)")
            XCTAssertEqual(notice?.action, action, "\(availability)")
            XCTAssertEqual(
                notice?.details?.contains(availability.reason), true,
                "the diagnostic reason is the detail: \(availability)")
            Self.assertVoice(notice)
        }
        XCTAssertNil(ModelRunAvailability.available.notice(model: "Qwen4", drive: nil))
        XCTAssertEqual(
            ModelRunAvailability.storageUnavailable.notice(model: "Qwen4", drive: nil)?.text,
            "Connect the drive with Qwen4 to continue.")
    }

    func testTheMemoryNoticesOfferTheValueAndNeverSetIt() {
        let below = BudgetRefusal.belowRequiredMinimum(
            minimum: 3_410_000_000, stated: 2_900_000_000)
        XCTAssertEqual(
            below.chatNotice(device: "iPhone").text,
            "This chat needs at least 3.41 GB of memory.")
        XCTAssertEqual(below.chatNotice(device: "iPhone").action, .useMemory(3_410_000_000))
        XCTAssertEqual(below.chatNotice(device: "iPhone").action?.title, "Use 3.41 GB")
        XCTAssertEqual(
            below.dialNotice(device: "iPhone").text, "This model needs at least 3.41 GB.")

        let above = BudgetRefusal.aboveDeviceCeiling(
            ceiling: 5_800_000_000, stated: 8_000_000_000)
        XCTAssertEqual(above.chatNotice(device: "iPhone").text, "This iPhone has 5.80 GB available.")
        XCTAssertEqual(above.chatNotice(device: "iPhone").action, .useMemory(5_800_000_000))

        XCTAssertEqual(
            UserNotice.cannotRunHere(
                model: "Kimi K3", minimum: 8_000_000_000, available: 5_800_000_000,
                device: "iPhone"
            ).text,
            "Kimi K3 needs 8.00 GB of memory. This iPhone has 5.80 GB.")

        for notice in [
            below.chatNotice(device: "iPhone"), below.dialNotice(device: "Mac"),
            above.chatNotice(device: "iPad"),
        ] {
            Self.assertVoice(notice)
            XCTAssertNotNil(notice.details)
        }

        let readAhead = ReadAheadRefusal(requestedDepth: 3)
        XCTAssertEqual(
            readAhead.notice.text, "This chat's read-ahead setting is no longer available.")
        XCTAssertEqual(readAhead.notice.action?.title, "Use Automatic")
        XCTAssertEqual(readAhead.notice.details, readAhead.namedError)
    }

    func testTheLengthLimitOffersANewChat() {
        let refusal = ConversationLengthRefusal(
            modelName: "DeepSeek V4.1 Flash", promptTokens: 530, ceiling: 512)
        XCTAssertEqual(
            refusal.notice.text, "This chat has reached DeepSeek V4.1 Flash's length limit.")
        XCTAssertEqual(refusal.notice.action, .newChat)
        XCTAssertEqual(refusal.notice.details, refusal.description)
        Self.assertVoice(refusal.notice)
    }

    // MARK: - Notices on a reply (3.2)

    func testEveryMessageFailureHasItsNotice() {
        let cases: [(MessageFailure, String, UserNotice.Action?, UserNotice.Kind)] = [
            (.stopped, "Stopped", nil, .plain),
            (.interrupted, "This reply was interrupted.", .tryAgain, .attention),
            (
                .retryAfterStorageReturns, "K3NVME was disconnected. Reconnect it and try again.",
                .tryAgain, .attention
            ),
            (
                .verifyModelFiles, "Qwen4's files are damaged or incomplete.", .checkFiles,
                .failure
            ),
            (.reviewModel, "The reply couldn't be completed.", .tryAgain, .failure),
            (
                .adjustChatSettings, "The reply couldn't start with these settings.",
                .chatSettings, .attention
            ),
            (.informational, "The reply couldn't be completed.", .tryAgain, .failure),
            (.unknown, "Minirun couldn't read the model.", .tryAgain, .failure),
        ]
        for (failure, text, action, kind) in cases {
            let notice = failure.notice(
                modelName: "Qwen4", device: "iPhone", drive: "K3NVME", telemetry: nil)
            XCTAssertEqual(notice.text, text, "\(failure)")
            XCTAssertEqual(notice.action, action, "\(failure)")
            XCTAssertEqual(notice.kind, kind, "\(failure)")
            Self.assertVoice(notice)
            Self.assertVoice(UserNotice(failure.summary))
        }
    }

    func testAReplyOverItsLimitOrEndedByHeatSaysSo() {
        func telemetry(peak: UInt64, respected: Bool, thermal: String) -> MessageTelemetry {
            MessageTelemetry(
                wallSeconds: 14, tokensPerSecond: 1.7, bytesPerToken: 566_000_000,
                peakFootprintBytes: peak, declaredBudgetBytes: 3_480_000_000,
                budgetRespected: respected, logitsDigest: nil, thermalState: thermal)
        }
        let over = MessageFailure.informational.notice(
            modelName: "Qwen4", device: "iPhone", drive: nil,
            telemetry: telemetry(peak: 3_600_000_000, respected: false, thermal: "nominal"))
        XCTAssertEqual(over.text, "This reply used 120 MB more memory than its limit.")
        XCTAssertEqual(over.action, .showInInstruments)

        let hot = MessageFailure.informational.notice(
            modelName: "Qwen4", device: "iPhone", drive: nil,
            telemetry: telemetry(peak: 3_000_000_000, respected: true, thermal: "critical"))
        XCTAssertEqual(hot.text, "This iPhone got too hot. Let it cool, then try again.")
        XCTAssertEqual(hot.action, .tryAgain)

        // A finished reply that went over its limit is kept and marked.
        let kept = Message(
            role: .assistant, text: "Sunlight is scattered by the air.",
            telemetry: telemetry(peak: 3_600_000_000, respected: false, thermal: "nominal"))
        XCTAssertEqual(
            kept.notice(modelName: "Qwen4", device: "iPhone")?.text,
            "This reply used 120 MB more memory than its limit.")
        let fine = Message(
            role: .assistant, text: "Sunlight.",
            telemetry: telemetry(peak: 3_000_000_000, respected: true, thermal: "nominal"))
        XCTAssertNil(fine.notice(modelName: "Qwen4", device: "iPhone"))
        XCTAssertNil(Message(role: .user, text: "Why?").notice(modelName: "Q", device: "Mac"))
    }

    func testAFailedReplyKeepsItsErrorAsTheDetailAndItsDriveAcrossARelaunch() throws {
        let message = Message(
            role: .assistant, text: "", namedError: "posix(read, /Volumes/K3NVME/x, 6)",
            failure: .retryAfterStorageReturns, failureDrive: "K3NVME")
        let decoded = try JSONDecoder().decode(
            Message.self, from: JSONEncoder().encode(message))
        let notice = try XCTUnwrap(decoded.notice(modelName: "Kimi K3", device: "Mac"))
        XCTAssertEqual(notice.text, "K3NVME was disconnected. Reconnect it and try again.")
        XCTAssertEqual(notice.details, "posix(read, /Volumes/K3NVME/x, 6)")

        let interrupted = try XCTUnwrap(
            {
                var conversation = Conversation(
                    settings: ConversationSettings(model: .kimiK3, memoryBudgetBytes: 1))
                conversation.append(Message(role: .user, text: "Hello"))
                conversation.recordInterruptedReplyIfNeeded(at: Date())
                return conversation.messages.last
            }())
        XCTAssertEqual(
            interrupted.notice(modelName: "Kimi K3", device: "Mac")?.text,
            "This reply was interrupted.")
        XCTAssertFalse(interrupted.namedError?.contains("\u{2014}") ?? true)
    }

    func testEveryRunFaultHasItsNotice() {
        func fault(_ kind: RunFault.Kind) -> RunFault {
            RunFault(kind: kind, at: Date(), bytesReadSoFar: 2_300_000_000, tokensCompleted: 4)
        }
        let cases: [(RunFault.Kind, String, UserNotice.Action?)] = [
            (
                .storagePOSIX(
                    operation: "pread", path: "/Volumes/K3NVME/k3/layer17.bin", code: ENXIO,
                    atLayer: 17),
                "K3NVME was disconnected. Reconnect it and try again.", .tryAgain
            ),
            (
                .storagePOSIX(
                    operation: "pread", path: "/var/tmp/k3/layer17.bin", code: EACCES,
                    atLayer: 17),
                "Minirun couldn't read the model.", .tryAgain
            ),
            (
                .shortRead(
                    operation: "pread", path: "/Volumes/K3NVME/k3/layer17.bin", offset: 0,
                    expected: 4096, actual: 1024),
                "Kimi K3's files are damaged or incomplete.", .checkFiles
            ),
            (.storageInvalidArgument("bad"), "The reply couldn't be completed.", .tryAgain),
            (.storageEnvironmentUnavailable("gone"), "The reply couldn't be completed.", .tryAgain),
            (
                .budgetExceeded(peakBytes: 3_600_000_000, declaredBytes: 3_480_000_000),
                "This reply used 120 MB more memory than its limit.", .showInInstruments
            ),
            (.thermal(.critical), "This iPhone got too hot. Let it cool, then try again.", .tryAgain),
            (
                .runnerRefused(
                    .budgetBelowMinimum(declared: 1, minimum: 2, model: .kimiK3)),
                "The reply couldn't start with these settings.", .chatSettings
            ),
            (.runnerRefused(.cancelled), "Stopped", nil),
            (.runnerRefused(.underlying("boom")), "The reply couldn't be completed.", .tryAgain),
        ]
        for (kind, text, action) in cases {
            let notice = fault(kind).notice(modelName: "Kimi K3", device: "iPhone")
            XCTAssertEqual(notice.text, text, "\(kind)")
            XCTAssertEqual(notice.action, action, "\(kind)")
            let details = notice.details ?? ""
            XCTAssertTrue(details.contains(fault(kind).namedError), "\(kind)")
            XCTAssertTrue(details.contains("tokens completed: 4"), "\(kind)")
            Self.assertVoice(notice)
        }
        XCTAssertEqual(
            fault(
                .storagePOSIX(
                    operation: "pread", path: "/Volumes/K3NVME/x", code: EIO, atLayer: 2)
            ).disconnectedDrive, "K3NVME")
    }

    // MARK: - Downloads (3.6)

    func testEveryInterruptionReasonHasItsNotice() {
        let cases: [(InterruptionReason, String)] = [
            (.volumeDisappeared("layer17"), "K3NVME was disconnected. Reconnect it to continue."),
            (.network, "No internet connection."),
            (.spaceExhausted(deficit: 2_000_000_000), "K3NVME is full. Free up 2.00 GB to continue."),
            (.thermal, "This iPhone is too hot. Let it cool, then resume."),
            (.transfer("connection reset by peer"), "The download stopped."),
        ]
        for (reason, text) in cases {
            let notice = reason.notice(drive: "K3NVME", device: "iPhone")
            XCTAssertEqual(notice.text, text, "\(reason)")
            XCTAssertEqual(notice.action, .resume, "\(reason)")
            Self.assertVoice(notice)
        }
        XCTAssertEqual(
            InterruptionReason.transfer("connection reset by peer")
                .notice(drive: nil, device: "Mac").details,
            "connection reset by peer")
    }

    func testDownloadStateWordsAndNotices() {
        let progress = ProgressSnapshot.empty(totalBytes: 100, filesTotal: 4)
        XCTAssertEqual(DownloadState.notStarted.phrase, "Not downloaded")
        XCTAssertEqual(DownloadState.resolvingIndex.phrase, "Starting")
        XCTAssertEqual(DownloadState.paused(progress).phrase, "Paused")
        XCTAssertEqual(DownloadState.cancelled(progress).phrase, "Paused")
        XCTAssertEqual(
            DownloadState.interrupted(progress, reason: .network).phrase, "Paused")
        XCTAssertEqual(DownloadState.resolvingIndex.compactTransferStatus, "Starting…")
        XCTAssertEqual(
            DownloadState.active(progress).compactTransferStatus, "Downloading, 0 percent")
        XCTAssertEqual(
            DownloadState.verifying(.fileDigests, progress).compactTransferStatus,
            "Checking files…")
        XCTAssertNil(
            DownloadState.ready(measuredBytes: 100, fileCount: 4).compactTransferStatus)
        XCTAssertEqual(
            DownloadState.incomplete(missingFiles: 2, missingBytes: 10).compactTransferStatus,
            "Incomplete")

        let failed = DownloadState.failed(.invalidArgument("the plan moved"))
        XCTAssertEqual(failed.phrase, "Download failed")
        XCTAssertEqual(
            failed.notice(model: "Qwen4", drive: nil, device: "Mac")?.text, "Download failed.")
        XCTAssertTrue(
            failed.notice(model: "Qwen4", drive: nil, device: "Mac")?.details?
                .contains("the plan moved") ?? false)
        XCTAssertFalse(failed.phrase.contains("plan moved"), "the error is a detail")
        XCTAssertNil(DownloadState.paused(progress).notice(model: "Q", drive: nil, device: "Mac"))
    }

    func testEveryDestinationRefusalHasItsNotice() {
        let cases: [(DestinationRefusal, String)] = [
            (.noFolderName, "This model can't be downloaded yet."),
            (
                .occupied(detail: "holds index.json"),
                "This folder already has other files under the model's name. Choose another."
            ),
            (
                .insufficientSpace(neededBytes: 36_400_000_000, detail: "needs"),
                "Not enough space. This download needs 36.4 GB."
            ),
            (.readOnly(detail: "ro"), "This drive is read-only."),
            (.cannotSave(detail: "EPERM"), "Minirun can't save to this folder. Choose another."),
            (
                .freeSpaceUnknown(detail: "statfs"),
                "Minirun can't read the free space here. Choose another folder."
            ),
            (.pickFailed(detail: "bookmark"), "Minirun can't use that folder. Choose another."),
            (.modelUnavailable, "This model is no longer available."),
            (.startFailed(detail: "x"), "The download couldn't start. Try another folder."),
        ]
        for (refusal, text) in cases {
            XCTAssertEqual(refusal.notice.text, text, "\(refusal)")
            XCTAssertNil(refusal.notice.action, "the sheet's own controls are the fix")
            Self.assertVoice(refusal.notice)
        }

        // The space a download needs is one number, the space kept free included.
        let short = DestinationRefusal(
            startError: .insufficientFreeSpace(
                needBytes: 34_400_000_000, headroomBytes: 2_000_000_000,
                availableBytes: 30_000_000_000, volume: nil))
        XCTAssertEqual(short.notice.text, "Not enough space. This download needs 36.4 GB.")
        XCTAssertEqual(
            DestinationRefusal(verdict: .unknown(reason: "statfs failed"))?.notice.details,
            "statfs failed")
        XCTAssertNil(DestinationRefusal(verdict: .fits(spareBytes: 1)))
        XCTAssertNil(DestinationRefusal(folder: .empty))
        XCTAssertEqual(
            DestinationRefusal(
                startError: .destinationIsReadOnlyVolume(path: "/Volumes/RO")
            ).notice.text, "This drive is read-only.")
    }

    func testCheckAndFolderNotices() {
        XCTAssertEqual(
            InstalledArtifactAccessError.locationUnavailable(path: "/Volumes/K3NVME")
                .notice(modelName: "Kimi K3", drive: "K3NVME").text,
            "Connect K3NVME to check these files.")
        XCTAssertEqual(
            InstalledArtifactAccessError.verificationEvidenceUnavailable(path: "/x")
                .notice(modelName: "Kimi K3", drive: nil).text,
            "Kimi K3's files have changed.")
        XCTAssertEqual(
            InstalledArtifactAccessError.verificationEvidenceNotRecorded(path: "/x")
                .notice(modelName: "Kimi K3", drive: nil).text,
            "The file check couldn't finish. Try again.")
        XCTAssertEqual(
            InstalledModels.AddOutcome.alreadyRegistered(path: "/x").notice?.text,
            "That folder is already added.")
        XCTAssertEqual(
            InstalledModels.AddOutcome.failed("sandbox").notice?.text,
            "Minirun can't use that folder.")
        XCTAssertEqual(InstalledModels.AddOutcome.failed("sandbox").notice?.details, "sandbox")
        XCTAssertNil(InstalledModels.AddOutcome.added(path: "/x").notice)
    }

    // MARK: - The rules every notice keeps

    /// Section 2.1's banned list, as P1's acceptance names it.
    static let bannedFragments = [
        "refus", "will not", "nothing was", "verif", "artifact", "catalog", "\u{2014}",
        "\u{00B7}", "\u{2022}", "\u{2219}", "\u{22C5}", "\u{30FB}", "\u{8BF4}\u{6E05}",
    ]

    static func assertVoice(
        _ notice: UserNotice?, file: StaticString = #filePath, line: UInt = #line
    ) {
        guard let notice else { return }
        let text = notice.text
        for fragment in bannedFragments {
            XCTAssertFalse(
                text.localizedCaseInsensitiveContains(fragment),
                "“\(text)” contains “\(fragment)”", file: file, line: line)
        }
        let sentences = text.components(separatedBy: ". ").count
        XCTAssertLessThanOrEqual(sentences, 2, "“\(text)”", file: file, line: line)
        XCTAssertFalse(text.contains(";"), "“\(text)”", file: file, line: line)
        XCTAssertFalse(text.contains("/"), "no path in “\(text)”", file: file, line: line)
        if let title = notice.action?.title {
            XCTAssertLessThanOrEqual(
                title.split(separator: " ").count, 3, title, file: file, line: line)
        }
    }
}

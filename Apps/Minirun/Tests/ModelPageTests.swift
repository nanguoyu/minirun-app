import Foundation
import MinirunKit
import MinirunRunners
import StorageCore
import SwiftUI
import XCTest

@testable import MinirunApp

/// The model page's state, its one button, its notice and its More menu, as
/// values.
///
/// The page is composed from three sources at once: a download, the in-place
/// update and the scan. The rule that turns them into one state is a function,
/// checked here, so the page cannot show two actions or a state the files do
/// not support.
final class ModelPagePresentationTests: XCTestCase {
    typealias Facts = ModelPagePresentation.Facts

    func testEveryStateHasAtMostOneButton() {
        let cases: [(ModelPageState, ModelPagePrimaryAction?)] = [
            (.notDownloaded(notice: nil), .download(prominent: true)),
            (.notDownloaded(notice: .cannotDownloadYet), .download(prominent: false)),
            (.ready, .newChat(isEnabled: true)),
            (.readyNewerRelease, .newChat(isEnabled: true)),
            (.updateAvailable(bytes: 512_000_000), .update(bytes: 512_000_000)),
            (.readyUpdateAvailable(bytes: 512_000_000), .newChat(isEnabled: true)),
            (.updating(bytes: 1, total: 2), .pauseUpdate),
            (.updatePaused(bytes: 1, total: 2), .continueUpdate),
            (.updateUnfinished(bytes: 2), .finishUpdate),
            (.checkingUpdate, .stopChecking),
            (.checking, .stopChecking),
            (.updateFailed(details: "The connection was lost."), .tryUpdate),
            (.updateCheckFailed(canChat: true), .newChat(isEnabled: true)),
            (.updateCheckFailed(canChat: false), nil),
            (.needsCheck, .checkFiles),
            (.driveAway(drive: "K3NVME"), .newChat(isEnabled: false)),
            (.incomplete, .downloadMissing),
            (.unsupported, nil),
            (.removing, nil),
            (.readyCannotChat(.cannotChatYet(model: "MiniMax H3")), nil),
            (.notSupported(.cannotChatYet(model: "MiniMax H3")), nil),
        ]
        for (state, action) in cases {
            XCTAssertEqual(ModelPagePresentation.primary(for: state), action, "\(state)")
        }
        // A copy that chats as it is offers its update (or a newer listed
        // release) under New Chat, and no other state has a second button.
        for (state, _) in cases {
            switch state {
            case .readyUpdateAvailable(let bytes):
                XCTAssertEqual(ModelPagePresentation.secondary(for: state), .update(bytes: bytes))
            case .readyNewerRelease:
                XCTAssertEqual(ModelPagePresentation.secondary(for: state), .downloadLatest)
            default:
                XCTAssertNil(ModelPagePresentation.secondary(for: state), "\(state)")
            }
        }
    }

    func testButtonTitlesAreAtMostThreeWords() {
        let actions: [ModelPagePrimaryAction] = [
            .download(prominent: true), .downloadControl, .update(bytes: 512_000_000),
            .pauseUpdate, .continueUpdate, .finishUpdate, .tryUpdate, .stopChecking, .checkFiles,
            .newChat(isEnabled: true), .downloadMissing, .downloadLatest,
        ]
        for action in actions {
            XCTAssertLessThanOrEqual(
                action.title.split(separator: " ").count, 3, action.title)
        }
        XCTAssertEqual(
            ModelPagePrimaryAction.update(bytes: 512_000_000).title,
            "Update, \(MRFormat.size(512_000_000))")
    }

    /// An update is offered only for a copy a chat can read, and a failed
    /// look for one is not a failed update.
    func testAnUpdateSpeaksOnlyForAUsableCopy() {
        let available = ModelUpdateState.available(bytes: 512_000_000, files: 3)
        XCTAssertEqual(
            ModelPagePresentation.state(Facts(update: available, copy: .ready)),
            .readyUpdateAvailable(bytes: 512_000_000))
        XCTAssertEqual(
            ModelPagePresentation.state(
                Facts(
                    update: available, copy: .ready,
                    cannotChat: UserNotice(ModelPagePresentation.outOfDate(model: "Qwen4")))),
            .updateAvailable(bytes: 512_000_000))
        XCTAssertEqual(
            ModelPagePresentation.state(Facts(update: available, copy: .needsCheck)),
            .updateAvailable(bytes: 512_000_000))
        XCTAssertEqual(
            ModelPagePresentation.state(Facts(update: available, copy: .incomplete)),
            .incomplete)
        XCTAssertEqual(
            ModelPagePresentation.state(
                Facts(update: available, copy: .driveAway(drive: "K3NVME"))),
            .driveAway(drive: "K3NVME"))
        XCTAssertEqual(
            ModelPagePresentation.state(
                Facts(update: .updating(bytes: 1, total: 4), copy: .ready)),
            .updating(bytes: 1, total: 4))
        XCTAssertEqual(
            ModelPagePresentation.state(Facts(update: .verifying, copy: .ready)),
            .checkingUpdate)
        XCTAssertEqual(
            ModelPagePresentation.state(Facts(update: .failed("offline"), copy: .ready)),
            .ready)
        XCTAssertEqual(
            ModelPagePresentation.state(
                Facts(update: .failed("offline"), updateStarted: true, copy: .ready)),
            .updateFailed(details: "offline"))
    }

    /// A look for an update that Hugging Face did not answer speaks for a
    /// checked copy, whether or not it chats as it is; an unchecked copy
    /// keeps asking for its file check, and a copy on a drive that is away
    /// says so.
    func testAnUnansweredLookForAnUpdateSpeaksForACheckedCopy() {
        XCTAssertEqual(
            ModelPagePresentation.state(Facts(update: .checkFailed, copy: .ready)),
            .updateCheckFailed(canChat: true))
        XCTAssertEqual(
            ModelPagePresentation.state(
                Facts(
                    update: .checkFailed, copy: .ready,
                    cannotChat: UserNotice(ModelPagePresentation.outOfDate(model: "Qwen4")))),
            .updateCheckFailed(canChat: false))
        XCTAssertEqual(
            ModelPagePresentation.state(Facts(update: .checkFailed, copy: .needsCheck)),
            .needsCheck)
        XCTAssertEqual(
            ModelPagePresentation.state(
                Facts(update: .checkFailed, copy: .driveAway(drive: "K3NVME"))),
            .driveAway(drive: "K3NVME"))
        let notice = ModelPagePresentation.notice(
            for: .updateCheckFailed(canChat: false), model: "Qwen4")
        XCTAssertEqual(notice?.text, "Couldn't reach Hugging Face to check for an update.")
        XCTAssertEqual(notice?.action, .tryAgain)
        XCTAssertEqual(
            ModelPagePresentation.menuItems(
                for: .updateCheckFailed(canChat: true), offersShowFiles: false, canRemove: true),
            [.checkFiles, .showInFinder, .removeDownload])
    }

    /// A paused, unfinished or failed update speaks for any copy that is
    /// plugged in, because the copy's files are part way between versions.
    func testAStoppedUpdateSpeaksForTheCopyWhateverItsFiles() {
        for copy in [ModelCopyState.ready, .needsCheck, .incomplete] {
            XCTAssertEqual(
                ModelPagePresentation.state(
                    Facts(update: .paused(bytes: 1, total: 4), copy: copy)),
                .updatePaused(bytes: 1, total: 4), "\(copy)")
            XCTAssertEqual(
                ModelPagePresentation.state(
                    Facts(update: .unfinished(bytes: 3, files: 2), copy: copy)),
                .updateUnfinished(bytes: 3), "\(copy)")
            XCTAssertEqual(
                ModelPagePresentation.state(
                    Facts(
                        update: .failed("HTTP 403", reason: .refusedByServer),
                        updateStarted: true, copy: copy)),
                .updateFailed(details: "HTTP 403", reason: .refusedByServer), "\(copy)")
        }
        XCTAssertEqual(
            ModelPagePresentation.state(
                Facts(
                    update: .unfinished(bytes: 3, files: 2),
                    copy: .driveAway(drive: "K3NVME"))),
            .driveAway(drive: "K3NVME"))
    }

    /// A model this version of Minirun does not support offers no download
    /// (owner, 2026-12-08): the page says so and has no button, no second
    /// button and no menu. A copy that is already here, and a download
    /// already under way, keep their actions.
    func testAModelThisVersionDoesNotSupportOffersNoDownload() {
        for reason in [
            UserNotice.cannotChatYet(model: "MiniMax H3"), UserNotice.cannotUse(model: "MiniMax H3"),
        ] {
            let state = ModelPagePresentation.state(
                Facts(cannotChat: reason, versionCannotChat: true))
            XCTAssertEqual(state, .notSupported(reason))
            XCTAssertNil(ModelPagePresentation.primary(for: state), reason.text)
            XCTAssertNil(ModelPagePresentation.secondary(for: state), reason.text)
            XCTAssertEqual(
                ModelPagePresentation.menuItems(for: state, offersShowFiles: true, canRemove: true),
                [], reason.text)
            XCTAssertEqual(
                ModelPagePresentation.notice(for: state, model: "MiniMax H3"), reason)

            let paused = DownloadPhase.paused(bytes: 1, total: 4)
            let downloading = ModelPagePresentation.state(
                Facts(phase: paused, cannotChat: reason, versionCannotChat: true))
            XCTAssertEqual(ModelPagePresentation.primary(for: downloading), .downloadControl)
            XCTAssertEqual(
                ModelPagePresentation.menuItems(
                    for: downloading, offersShowFiles: true, canRemove: true),
                [.showFiles, .removeDownload])

            let copy = ModelPagePresentation.state(
                Facts(copy: .ready, cannotChat: reason, versionCannotChat: true))
            XCTAssertEqual(copy, .readyCannotChat(reason))
            XCTAssertEqual(
                ModelPagePresentation.menuItems(for: copy, offersShowFiles: false, canRemove: true),
                [.checkFiles, .showInFinder, .removeDownload])
        }
    }

    /// A model this version supports but this device has too little memory
    /// for keeps its Download, in the secondary style, under the notice
    /// that says how much it needs (owner, 2026-12-08).
    func testAModelThatNeedsMoreMemoryStillOffersDownload() {
        let reason = UserNotice.cannotRunHere(
            model: "Kimi K3", minimum: 8_000_000_000, available: 6_442_450_944, device: "iPhone")
        let state = ModelPagePresentation.state(Facts(cannotChat: reason))
        XCTAssertEqual(state, .notDownloaded(notice: reason))
        XCTAssertEqual(ModelPagePresentation.primary(for: state), .download(prominent: false))
        XCTAssertEqual(
            ModelPagePresentation.primary(
                for: ModelPagePresentation.state(Facts(cannotDownload: .cannotDownloadYet))),
            .download(prominent: false))
    }

    #if DEBUG
        /// The same two rules read from an app model: MiniMax H3, which this
        /// version does not support, offers no download.
        @MainActor
        func testTheReviewFixturesUnsupportedModelOffersNoDownload() {
            let review = ["-MinirunReviewPreview", "YES", "-MinirunReviewState", "ready"]
            let model = AppModel.visualReviewPreview(arguments: review)
            let h3 = ModelPagePresentation.state(of: .minimaxH3, in: model)
            XCTAssertNil(ModelPagePresentation.primary(for: h3), "\(h3)")
            XCTAssertEqual(
                ModelPagePresentation.notice(for: h3, model: "MiniMax H3")?.text,
                "This version of Minirun can't chat with MiniMax H3 yet.")
        }

        /// Two releases of V4.1 on one drive: the page describes the listed
        /// one, which chats, and Remove Download names the copy it deletes.
        @MainActor
        func testTheReviewFixtureWithTwoReleasesNamesEachCopy() throws {
            let id = ModelID.deepseekV41Flash
            let model = AppModel.visualReviewPreview(
                arguments: [
                    "-MinirunReviewPreview", "YES", "-MinirunReviewState", "several-releases",
                ])
            XCTAssertEqual(
                Set(model.installed.installations(of: id).map(\.displayName)),
                ["DeepSeek V4.1 Flash 1214", "DeepSeek V4.1 Flash 1017"])
            XCTAssertEqual(ModelPagePresentation.state(of: id, in: model), .ready)
            let described = try XCTUnwrap(model.installed.describedCopy(of: id))
            XCTAssertEqual(described, model.installed.runnableArtifact(for: id))
            XCTAssertEqual(
                model.installed.repository(of: described),
                model.entry(id)?.descriptor.source.repo)

            for copy in model.installed.installations(of: id) {
                XCTAssertEqual(
                    model.downloadRemovalName(.installation(copy)), copy.displayName)
            }
        }

        /// DeepSeek V4 Flash on a device whose memory is below its minimum
        /// still offers Download.
        @MainActor
        func testTheReviewFixturesModelThatNeedsMoreMemoryOffersDownload() {
            let small = AppModel.visualReviewPreview(
                arguments: [
                    "-MinirunReviewPreview", "YES", "-MinirunReviewState", "ready",
                    "-MinirunReviewProcessLimit", "1000000000",
                ])
            let v4 = ModelPagePresentation.state(of: .deepseekV4Flash, in: small)
            XCTAssertEqual(ModelPagePresentation.primary(for: v4), .download(prominent: false))
            XCTAssertTrue(
                ModelPagePresentation.notice(for: v4, model: "DeepSeek V4 Flash 0731")?.text
                    .contains("of memory") == true, "\(v4)")
        }
    #endif

    /// A download outranks the disk, and the disk outranks a finished
    /// download record while the post-download scan is still in flight. Once
    /// scanning settles without discovering the folder (or registration
    /// fails), the page never strands on a disabled New Chat.
    func testADownloadSpeaksFirstAndTheDiskLast() {
        let phase = DownloadPhase.downloading(bytes: 1, total: 4, secondsLeft: 60)
        XCTAssertEqual(
            ModelPagePresentation.state(Facts(phase: phase, copy: .incomplete)),
            .downloading(phase))
        XCTAssertEqual(
            ModelPagePresentation.state(
                Facts(copy: .needsCheck, downloadFinished: true, isScanningForCopy: true)),
            .needsCheck)
        XCTAssertEqual(
            ModelPagePresentation.state(
                Facts(downloadFinished: true, isScanningForCopy: true)),
            .ready)
        XCTAssertEqual(
            ModelPagePresentation.state(
                Facts(downloadFinished: true, isScanningForCopy: false)),
            .notDownloaded(notice: nil))
        let registrationNotice = UserNotice(
            "Qwen4 35B-A3B finished downloading, but Minirun can't open its folder.",
            action: .addFolder, details: "bookmark failed")
        XCTAssertEqual(
            ModelPagePresentation.state(
                Facts(
                    downloadFinished: true, isScanningForCopy: true,
                    registrationNotice: registrationNotice)),
            .notDownloaded(notice: registrationNotice))
        XCTAssertEqual(
            ModelPagePresentation.state(
                Facts(
                    downloadFinished: true, isScanningForCopy: false,
                    registrationNotice: registrationNotice)),
            .notDownloaded(notice: registrationNotice))
        XCTAssertEqual(
            ModelPagePresentation.state(
                Facts(
                    copy: .needsCheck, downloadFinished: true,
                    registrationNotice: registrationNotice)),
            .needsCheck)
        XCTAssertEqual(
            ModelPagePresentation.state(
                Facts(copy: .ready, downloadFinished: true)),
            .ready)
        XCTAssertEqual(
            ModelPagePresentation.state(Facts(isUnsupported: true, copy: .ready)), .unsupported)
        XCTAssertEqual(
            ModelPagePresentation.state(Facts(isCheckingCopy: true, copy: .needsCheck)),
            .checking)
    }

    func testEachNoticeIsOnePlainSentence() {
        XCTAssertEqual(
            ModelPagePresentation.notice(for: .needsCheck, model: "Qwen4")?.text,
            "Check this model's files before the first chat.")
        XCTAssertEqual(
            ModelPagePresentation.notice(for: .driveAway(drive: "K3NVME"), model: "Qwen4")?.text,
            "Connect K3NVME to use this model.")
        XCTAssertEqual(
            ModelPagePresentation.notice(for: .incomplete, model: "Qwen4")?.text,
            "Some files are missing.")
        let failed = ModelPagePresentation.notice(
            for: .updateFailed(details: "offline"), model: "Qwen4")
        XCTAssertEqual(failed?.text, "Update failed.")
        XCTAssertEqual(failed?.details, "offline")
        XCTAssertEqual(
            ModelPagePresentation.notice(
                for: .updateFailed(details: "HTTP 403", reason: .refusedByServer),
                model: "Qwen4")?.text,
            "Update failed because the server refused it.")
        XCTAssertEqual(
            ModelPagePresentation.notice(for: .updateUnfinished(bytes: 1), model: "Qwen4")?.text,
            "This model's update didn't finish.")
        for state in [
            ModelPageState.ready, .readyNewerRelease, .updateAvailable(bytes: 1),
            .readyUpdateAvailable(bytes: 1), .updatePaused(bytes: 1, total: 2), .checking,
        ] {
            XCTAssertNil(ModelPagePresentation.notice(for: state, model: "Qwen4"), "\(state)")
        }
    }

    /// The menu never repeats the page's button, and offers Remove Download
    /// only when there is something to remove.
    func testTheMoreMenuNeverRepeatsTheButton() {
        let states: [ModelPageState] = [
            .ready, .readyNewerRelease, .needsCheck, .updateAvailable(bytes: 1),
            .readyUpdateAvailable(bytes: 1), .updatePaused(bytes: 1, total: 2),
            .updateUnfinished(bytes: 1), .updateFailed(details: "x"),
            .updateCheckFailed(canChat: true), .incomplete, .driveAway(drive: "K3NVME"),
            .notDownloaded(notice: nil),
            .downloading(.downloading(bytes: 1, total: 4, secondsLeft: nil)),
        ]
        for state in states {
            let items = ModelPagePresentation.menuItems(
                for: state, offersShowFiles: true, canRemove: true)
            switch ModelPagePresentation.primary(for: state) {
            case .checkFiles?: XCTAssertFalse(items.contains(.checkFiles), "\(state)")
            case .newChat?: XCTAssertFalse(items.contains(.newChat), "\(state)")
            case .continueUpdate?, .finishUpdate?, .update?:
                XCTAssertFalse(items.contains(.newChat), "\(state)")
            default: break
            }
        }
        XCTAssertEqual(
            ModelPagePresentation.menuItems(for: .ready, offersShowFiles: false, canRemove: false),
            [.checkFiles, .showInFinder])
        XCTAssertEqual(
            ModelPagePresentation.menuItems(
                for: .updateAvailable(bytes: 1), offersShowFiles: false, canRemove: true),
            [.checkFiles, .showInFinder, .removeDownload])
    }

    /// P0-1: On `.needsCheck`, removal errors and verification check notices
    /// (with their `Copy Details` and `Download Again` action) must surface
    /// instead of being shadowed by the generic first-chat prompt, while
    /// blocking state notices on other states remain intact.
    func testResolvedNoticeSurfacesVerificationAndRemovalErrorsOverNeedsCheckPrompt() {
        // With no removal or check notice, `.needsCheck` shows the generic prompt.
        XCTAssertEqual(
            ModelPagePresentation.resolvedNotice(for: .needsCheck, model: "DeepSeek V4.1")?.text,
            "Check this model's files before the first chat.")

        // Damaged files notice keeps `.downloadAgain` and `details`.
        let damaged = UserNotice(
            "2 files didn't download correctly.", kind: .failure, action: .downloadAgain,
            details: "Checked every published file: 2 with a wrong digest.")
        let resolvedDamaged = ModelPagePresentation.resolvedNotice(
            for: .needsCheck, model: "DeepSeek V4.1", check: damaged)
        XCTAssertEqual(resolvedDamaged, damaged)

        // Generic check failure strips redundant `.checkFiles` (primary button
        // is already Check Files) while keeping `.failure` and `details`.
        let checkFailed = UserNotice(
            "The file check couldn't finish. Try again.", kind: .failure, action: .checkFiles,
            details: "ENXIO")
        let resolvedFailed = ModelPagePresentation.resolvedNotice(
            for: .needsCheck, model: "DeepSeek V4.1", check: checkFailed)
        XCTAssertEqual(resolvedFailed?.text, checkFailed.text)
        XCTAssertEqual(resolvedFailed?.kind, .failure)
        XCTAssertNil(resolvedFailed?.action)
        XCTAssertEqual(resolvedFailed?.details, "ENXIO")

        // Removal failure beats both check notice and generic `.needsCheck` prompt.
        let removal = UserNotice("That didn't work. Try again.", details: "EPERM")
        XCTAssertEqual(
            ModelPagePresentation.resolvedNotice(
                for: .needsCheck, model: "DeepSeek V4.1", removal: removal, check: damaged),
            removal)

        // While `.checking`, background refusal notice surfaces.
        let keepOpen = UserNotice.keepOpenToFinishChecking(details: "unavailable")
        XCTAssertEqual(
            ModelPagePresentation.resolvedNotice(
                for: .checking, model: "DeepSeek V4.1", check: keepOpen),
            keepOpen)

        // Blocking state notices on non-`.needsCheck` states still win.
        let outOfDate = UserNotice(ModelPagePresentation.outOfDate(model: "Qwen4"))
        XCTAssertEqual(
            ModelPagePresentation.resolvedNotice(
                for: .readyCannotChat(outOfDate), model: "Qwen4", check: damaged),
            outOfDate)
    }

    /// A3: Active transfer, update, and removal states own their own progress
    /// and error UI and must never stack stale `check` or `removal` notices.
    func testResolvedNoticeSuppressesStaleCheckAndRemovalNoticesDuringActiveTransfersAndRemovals() {
        let damaged = UserNotice(
            "3 files didn't download correctly.", kind: .failure,
            action: .downloadAgain, details: "digest mismatch")
        let removal = UserNotice("That didn't work. Try again.", details: "EPERM")
        let activeStates: [ModelPageState] = [
            .downloading(.starting),
            .downloading(.downloading(bytes: 100, total: 1000, secondsLeft: 18)),
            .downloading(.paused(bytes: 100, total: 1000)),
            .downloading(.failed(bytes: 100, total: 1000, reason: nil)),
            .updating(bytes: 100, total: 1000),
            .updatePaused(bytes: 100, total: 1000),
            .checkingUpdate,
            .removing,
        ]
        for state in activeStates {
            XCTAssertNil(
                ModelPagePresentation.resolvedNotice(
                    for: state, model: "DeepSeek V4.1", removal: removal, check: damaged),
                "stale notice leaked during \(state)")
        }

        // `.checking` surfaces keep-open notice, but suppresses unrelated removal notice.
        let keepOpen = UserNotice.keepOpenToFinishChecking(details: "unavailable")
        XCTAssertEqual(
            ModelPagePresentation.resolvedNotice(
                for: .checking, model: "DeepSeek V4.1", removal: removal, check: keepOpen),
            keepOpen)
        XCTAssertNil(
            ModelPagePresentation.resolvedNotice(
                for: .checking, model: "DeepSeek V4.1", removal: removal, check: nil))

        // `.needsCheck` still surfaces error notices and `Copy Details`.
        XCTAssertEqual(
            ModelPagePresentation.resolvedNotice(
                for: .needsCheck, model: "DeepSeek V4.1", check: damaged),
            damaged)
    }
}

/// The page's other composed strings: the line under the name, the Technical
/// Details rows, and the link that leaves the app.
final class ModelPageCopyTests: XCTestCase {

    func testTheLineUnderTheNameIsPublisherSizeAndPrecision() {
        XCTAssertEqual(
            ModelPagePresentation.subtitle(
                publisher: "DeepSeek", size: 517_269_118_806, precisionTag: "4-bit",
                architecture: .deepseekV41FlashMoE),
            "DeepSeek, \(MRFormat.size(517_269_118_806)), 4-bit")
        XCTAssertEqual(
            ModelPagePresentation.subtitle(
                publisher: "DeepSeek", size: 233_437_665_491,
                precisionTag: "2-bit (GSQ-RCO IQ1_M)",
                architecture: .deepseekV41FlashMoE),
            "DeepSeek, \(MRFormat.size(233_437_665_491)), 2-bit (GSQ-RCO IQ1_M)")
        XCTAssertEqual(
            ModelPagePresentation.subtitle(
                publisher: "Qwen", size: 34_390_043_665,
                precisionTag: "4-bit (oQ4e-mtp)",
                architecture: .qwen4MoE),
            "Qwen, \(MRFormat.size(34_390_043_665)), 4-bit (oQ4e-mtp)")
        XCTAssertEqual(
            ModelPagePresentation.subtitle(
                publisher: "MiniMax", size: 64_000_000_000, precisionTag: nil,
                architecture: .minimaxH3Video),
            "MiniMax, \(MRFormat.size(64_000_000_000)), text to video")
        XCTAssertEqual(
            ModelPagePresentation.subtitle(
                publisher: nil, size: 64_000_000_000, precisionTag: nil,
                architecture: .unrecognized),
            MRFormat.size(64_000_000_000))
    }

    /// The catalog's own licence tag for K3 is a whole sentence. The Details
    /// row takes its identifier.
    func testALicenceSentenceIsShortenedToItsIdentifier() {
        XCTAssertEqual(
            ModelLicensePresentation.shortName(
                "other (repository tag license:other; see the repository LICENSE)"),
            "Other")
        XCTAssertEqual(ModelLicensePresentation.shortName("MIT License"), "MIT License")
        XCTAssertNil(ModelLicensePresentation.shortName(""))
    }

    /// Precision is read off the declared layout, in plain bit widths, and is
    /// silent where the layout names no numeric width.
    func testPrecisionIsReadOffTheLayoutAndIsSilentWhereItCannotBe() {
        XCTAssertEqual(
            ArtifactPrecisionPresentation.sentence(for: .k3FlagshipLayerStreams),
            "4-bit experts, 16-bit layers")
        XCTAssertEqual(
            ArtifactPrecisionPresentation.sentence(for: .v41FlashUnitBundle),
            "4-bit experts, 8-bit layers, 8-bit memory tables")
        XCTAssertNil(ArtifactPrecisionPresentation.sentence(for: .h3UnitBundle))
        XCTAssertNil(ArtifactPrecisionPresentation.sentence(for: .unrecognized))
    }

    func testTheVersionIsTheTwelveCharactersPeopleCompare() {
        XCTAssertEqual(
            ModelPagePresentation.shortVersion("fbf8d74eae864a622d2773d62085b4a0bc99344e"),
            "fbf8d74eae86")
    }

    func testTheSourceLinkGoesToTheRepositoryAtTheExactRevision() {
        let repo = HuggingFaceRepoRef(
            repoID: "nanguoyu/DeepSeek-V4.1-Flash-minirun",
            revision: "fbf8d74eae864a622d2773d62085b4a0bc99344e")
        XCTAssertEqual(
            ModelSourceLink.url(for: repo).absoluteString,
            "https://huggingface.co/nanguoyu/DeepSeek-V4.1-Flash-minirun/tree/"
                + "fbf8d74eae864a622d2773d62085b4a0bc99344e")
    }
}

/// A model with copies on two drives, and one directory reached through two
/// registered folders, read from the app model.
@MainActor
final class ModelPageCopiesTests: XCTestCase {

    func testEveryStateResolvesFromTheAppModel() {
        XCTAssertEqual(
            ModelPagePresentation.state(of: .qwen4_35BA3B, in: ModelPageFixtures.readyModel()),
            .ready)
        XCTAssertEqual(
            ModelPagePresentation.state(
                of: .qwen4_35BA3B, in: ModelPageFixtures.needsCheckModel()),
            .needsCheck)
        XCTAssertEqual(
            ModelPagePresentation.state(
                of: .qwen4_35BA3B, in: ModelPageFixtures.unmountedModel()),
            .driveAway(drive: "K3NVME"))
        XCTAssertEqual(
            ModelPagePresentation.state(
                of: .qwen4_35BA3B, in: ModelPageFixtures.incompleteModel()),
            .incomplete)
        XCTAssertEqual(
            ModelPagePresentation.state(
                of: .qwen4_35BA3B, in: ModelPageFixtures.emptyModel()),
            .notDownloaded(notice: nil))
        #if DEBUG
            XCTAssertEqual(
                ModelPagePresentation.state(
                    of: .qwen4_35BA3B, in: ModelPageFixtures.updateAvailableModel()),
                .readyUpdateAvailable(bytes: 512_000_000))
            XCTAssertEqual(
                ModelPagePresentation.state(
                    of: .qwen4_35BA3B, in: ModelPageFixtures.updatePausedModel()),
                .updatePaused(bytes: 102_400_000, total: 512_000_000))
            XCTAssertEqual(
                ModelPagePresentation.state(
                    of: .qwen4_35BA3B, in: ModelPageFixtures.updateUnfinishedModel()),
                .updateUnfinished(bytes: 409_600_000))
            XCTAssertEqual(
                ModelPagePresentation.state(
                    of: .qwen4_35BA3B, in: ModelPageFixtures.updatingModel()),
                .updating(bytes: 102_400_000, total: 512_000_000))
        #endif
    }

    /// One directory covered by two registered folders is one copy: the bug
    /// the owner once saw as two identical rows, each with its own check.
    func testATreeCoveredByTwoFoldersIsOneCopy() {
        let model = ModelPageFixtures.doublyRegisteredModel()
        XCTAssertEqual(model.installed.installations(of: .qwen4_35BA3B).count, 1)
        XCTAssertEqual(
            ModelPageFixtures.twoCopiesModel().installed.installations(of: .qwen4_35BA3B)
                .count, 2)
    }

    /// A finished download whose folder was not discovered after scanning
    /// settles must not show `.ready` (which renders a disabled New Chat
    /// button); once discovered, `.ready` and `.needsCheck` work normally.
    func testFinishedDownloadWithUndiscoveredCopyDoesNotStrandInReadyState() {
        let model = ModelPageFixtures.emptyModel()
        #if DEBUG
            model.download(.qwen4_35BA3B)?.markReadyForPreview()
            XCTAssertTrue(model.state(of: .qwen4_35BA3B).isReady)
            XCTAssertFalse(model.installed.isScanning)
            let state = ModelPagePresentation.state(of: .qwen4_35BA3B, in: model)
            XCTAssertEqual(state, .notDownloaded(notice: nil))
            XCTAssertEqual(ModelPagePresentation.primary(for: state), .download(prominent: true))
        #endif

        XCTAssertEqual(
            ModelPagePresentation.state(of: .qwen4_35BA3B, in: ModelPageFixtures.readyModel()),
            .ready)
        XCTAssertEqual(
            ModelPagePresentation.state(
                of: .qwen4_35BA3B, in: ModelPageFixtures.needsCheckModel()),
            .needsCheck)
    }

    /// A mounted retained 1017 or original V4.1 copy displays its own release
    /// name across Models, ModelDetailView, chat displayName, and pickers while
    /// keeping listed 1214 visible in Available and downloadable without
    /// deleting the retained copy first.
    func testRetainedV41CopiesKeepTrueReleaseNameAndAllowDownloading1214() throws {
        let listed = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV41Flash))
        let listedRepo = try XCTUnwrap(listed.source.repo)
        let published1214 = PublishedModelReference(
            id: .deepseekV41Flash, displayName: listed.displayName,
            precisionTag: listed.precisionTag, repository: listedRepo)

        for retained in [
            RetainedPublications.deepseekV41Flash1017,
            RetainedPublications.deepseekV41FlashOriginal,
        ] {
            let expectedName = retained.descriptor.baseName
            let indexObject: [String: Any] = [
                "source_repo": retained.sourceRepository,
                "source_revision": retained.sourceRevision,
                "relationship": "byte-preserving repack",
                "units": [
                    ["unit": "layers00", "files": 1, "bytes": 4096] as [String: Any]
                ],
                "total_bytes": 4096,
                "configuration": [
                    "file": "config.json",
                    "bytes": 2,
                    "sha256": String(repeating: "2", count: 64),
                    "source_repo": retained.sourceRepository,
                    "source_revision": retained.sourceRevision,
                ] as [String: Any],
                "tokenizer": [
                    "file": "tokenizer.json",
                    "bytes": 2,
                    "sha256": String(repeating: "3", count: 64),
                    "source_repo": retained.sourceRepository,
                    "source_revision": retained.sourceRevision,
                    "license": "LICENSE",
                ] as [String: Any],
            ]
            let indexData = try JSONSerialization.data(
                withJSONObject: indexObject, options: [.sortedKeys])
            let copy = DiscoveredArtifact(
                rootPath: "/Volumes/K3NVME/\(retained.repositoryID.split(separator: "/").last ?? "v41")",
                locationPath: "/Volumes/K3NVME",
                index: .parse(indexData),
                model: .deepseekV41Flash,
                displayName: retained.descriptor.displayName,
                bytesOnDisk: retained.descriptor.totalBytes,
                fileCount: retained.descriptor.totalFileCount,
                expectedFileCount: retained.descriptor.totalFileCount,
                expectedBytes: retained.descriptor.totalBytes,
                verification: .fullyVerified,
                verifiedAt: Date(),
                scannedAt: Date())
            let report = DiscoveryReport(
                locations: [
                    LocationScan(
                        rootPath: "/Volumes/K3NVME", displayName: "K3NVME", isMounted: true,
                        storageKey: nil, artifacts: [copy], unreadable: [:], scannedAt: Date())
                ],
                scannedAt: Date())
            let snapshot = ModelCatalogSnapshot(
                generatedAt: Date(), origin: .live, models: ModelCatalog.bundled.models,
                retained: RetainedPublications.all)
            let entries = AppCatalogAdapter.entries(from: snapshot)
            let installed = InstalledModels(
                storage: StorageManager(bookmarkLedger: InMemoryBookmarkLedger()),
                catalog: snapshot,
                ledger: InMemoryVerificationLedger(),
                initialReport: report,
                scanOperation: { _, _, _ in report })
            let model = AppModel(
                entries: entries,
                catalogSnapshot: snapshot,
                catalogService: ModelCatalog(bundled: snapshot, cache: nil),
                allowsLiveCatalogRefresh: false,
                runtimes: .product,
                store: .ephemeral(),
                userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
                persistsDefaults: false,
                downloadServices: .preview(entries: entries),
                installed: installed,
                seedRecordedRuns: false,
                startDiscovery: false)

            // True release name across row, detail header, chat name, and picker.
            XCTAssertEqual(
                model.presentedDescriptor(for: .deepseekV41Flash)?.baseName, expectedName)
            XCTAssertEqual(model.displayName(of: .deepseekV41Flash), expectedName)
            let choice = try XCTUnwrap(
                model.modelPickerChoices(current: .deepseekV41Flash).first {
                    $0.modelID == .deepseekV41Flash
                })
            XCTAssertEqual(choice.displayName, expectedName)
            XCTAssertEqual(choice.baseName, expectedName)

            // Page for the retained copy chats AND offers Download Latest.
            let copyPageState = ModelPagePresentation.state(of: .deepseekV41Flash, in: model)
            XCTAssertEqual(copyPageState, .readyNewerRelease, expectedName)
            XCTAssertEqual(
                ModelPagePresentation.primary(for: copyPageState), .newChat(isEnabled: true))
            XCTAssertEqual(
                ModelPagePresentation.secondary(for: copyPageState), .downloadLatest)

            // Listed 1214 is not hidden from Available and routes to a downloadable listed view.
            XCTAssertFalse(model.hasInstalledOrTransferring(published1214), expectedName)
            XCTAssertEqual(
                ModelCatalogList.availableDestination(for: published1214, in: model).destination,
                .listedModel(.deepseekV41Flash))
            let listedPageState = ModelPagePresentation.state(
                of: .deepseekV41Flash, in: model, showingListedRelease: true)
            XCTAssertEqual(listedPageState, .notDownloaded(notice: nil), expectedName)
            XCTAssertEqual(
                ModelPagePresentation.primary(for: listedPageState), .download(prominent: true))

            let probe = DestinationProbe(
                model: model, modelID: .deepseekV41Flash, completesCopy: false)
            XCTAssertEqual(probe.displayName, listed.baseName)
            XCTAssertEqual(probe.repository, listedRepo)

            // Chat Settings closed label and New Chat menu choices use the
            // mounted retained release name rather than 1214.
            let chatRow = ChatSettingsModelRow(model, current: .deepseekV41Flash)
            XCTAssertEqual(chatRow.title, expectedName)
            let readyChoice = try XCTUnwrap(
                model.readyModelChoices.first { $0.modelID == .deepseekV41Flash })
            XCTAssertEqual(readyChoice.baseName, expectedName)
            XCTAssertEqual(readyChoice.displayName, expectedName)
        }

        // Unverified 1017 copy appears under ChatSettingsModelRow.unavailable
        // with its own retained release name, not 1214.
        let retained1017 = RetainedPublications.deepseekV41Flash1017
        let unverifiedCopy = DiscoveredArtifact(
            rootPath: "/Volumes/K3NVME/DeepSeek-V4.1-Flash-1017-minirun",
            locationPath: "/Volumes/K3NVME",
            index: .parse(
                Data(
                    #"{"source_repo":"\#(retained1017.sourceRepository)","source_revision":"\#(retained1017.sourceRevision)","units":[]}"#
                        .utf8)),
            model: .deepseekV41Flash,
            displayName: retained1017.descriptor.displayName,
            bytesOnDisk: retained1017.descriptor.totalBytes,
            fileCount: retained1017.descriptor.totalFileCount,
            expectedFileCount: retained1017.descriptor.totalFileCount,
            expectedBytes: retained1017.descriptor.totalBytes,
            verification: .unverified,
            verifiedAt: nil,
            scannedAt: Date())
        let unverifiedReport = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: "/Volumes/K3NVME", displayName: "K3NVME", isMounted: true,
                    storageKey: nil, artifacts: [unverifiedCopy], unreadable: [:], scannedAt: Date())
            ],
            scannedAt: Date())
        let snapshot = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live, models: ModelCatalog.bundled.models,
            retained: RetainedPublications.all)
        let entries = AppCatalogAdapter.entries(from: snapshot)
        let unverifiedModel = AppModel(
            entries: entries,
            catalogSnapshot: snapshot,
            catalogService: ModelCatalog(bundled: snapshot, cache: nil),
            allowsLiveCatalogRefresh: false,
            runtimes: .product,
            store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false,
            downloadServices: .preview(entries: entries),
            installed: InstalledModels(
                storage: StorageManager(bookmarkLedger: InMemoryBookmarkLedger()),
                catalog: snapshot,
                ledger: InMemoryVerificationLedger(),
                initialReport: unverifiedReport,
                scanOperation: { _, _, _ in unverifiedReport }),
            seedRecordedRuns: false,
            startDiscovery: false)
        let unavailableRow = ChatSettingsModelRow(unverifiedModel, current: .kimiK3)
        let unavailableV41 = try XCTUnwrap(
            unavailableRow.unavailable.first { $0.id == .deepseekV41Flash })
        XCTAssertEqual(unavailableV41.name, "DeepSeek V4.1 Flash 1017")
    }

    /// Case 1 (1017 transferring while opening 1214 from Available) and
    /// Case 2 (1214 transferring while 1017 is installed) must never cross-
    /// contaminate phase, Location, Source, Last checked, Technical Details, or
    /// catalog row sizing between the two releases.
    func testTransferring1017And1214DoNotCrossContaminateRetainedAndListedPages() throws {
        let listed = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV41Flash))
        let listedRepo = try XCTUnwrap(listed.source.repo)
        let retained1017 = RetainedPublications.deepseekV41Flash1017
        let repo1017 = try XCTUnwrap(retained1017.descriptor.source.repo)

        func makeV41Model(with1017Bytes bytes: UInt64) throws -> (AppModel, CatalogEntry) {
            let indexObject: [String: Any] = [
                "source_repo": retained1017.sourceRepository,
                "source_revision": retained1017.sourceRevision,
                "relationship": "byte-preserving repack",
                "units": [
                    ["unit": "layers00", "files": 1, "bytes": 4096] as [String: Any]
                ],
                "total_bytes": 4096,
                "configuration": [
                    "file": "config.json", "bytes": 2,
                    "sha256": String(repeating: "2", count: 64),
                    "source_repo": retained1017.sourceRepository,
                    "source_revision": retained1017.sourceRevision,
                ] as [String: Any],
                "tokenizer": [
                    "file": "tokenizer.json", "bytes": 2,
                    "sha256": String(repeating: "3", count: 64),
                    "source_repo": retained1017.sourceRepository,
                    "source_revision": retained1017.sourceRevision,
                    "license": "LICENSE",
                ] as [String: Any],
            ]
            let indexData = try JSONSerialization.data(
                withJSONObject: indexObject, options: [.sortedKeys])
            let copy1017 = DiscoveredArtifact(
                rootPath: "/Volumes/DriveA/DeepSeek-V4.1-Flash-1017-minirun",
                locationPath: "/Volumes/DriveA",
                index: .parse(indexData),
                model: .deepseekV41Flash,
                displayName: retained1017.descriptor.displayName,
                bytesOnDisk: bytes,
                fileCount: retained1017.descriptor.totalFileCount,
                expectedFileCount: retained1017.descriptor.totalFileCount,
                expectedBytes: retained1017.descriptor.totalBytes,
                verification: .fullyVerified,
                verifiedAt: Date(),
                scannedAt: Date())
            let report = DiscoveryReport(
                locations: [
                    LocationScan(
                        rootPath: "/Volumes/DriveA", displayName: "DriveA", isMounted: true,
                        storageKey: nil, artifacts: [copy1017], unreadable: [:], scannedAt: Date())
                ],
                scannedAt: Date())
            let snapshot = ModelCatalogSnapshot(
                generatedAt: Date(), origin: .live, models: ModelCatalog.bundled.models,
                retained: RetainedPublications.all)
            let entries = AppCatalogAdapter.entries(from: snapshot)
            let entry = try XCTUnwrap(entries.first { $0.id == .deepseekV41Flash })
            let model = AppModel(
                entries: entries,
                catalogSnapshot: snapshot,
                catalogService: ModelCatalog(bundled: snapshot, cache: nil),
                allowsLiveCatalogRefresh: false,
                runtimes: .product,
                store: .ephemeral(),
                userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
                persistsDefaults: false,
                downloadServices: .preview(entries: entries),
                installed: InstalledModels(
                    storage: StorageManager(bookmarkLedger: InMemoryBookmarkLedger()),
                    catalog: snapshot,
                    ledger: InMemoryVerificationLedger(),
                    initialReport: report,
                    scanOperation: { _, _, _ in report }),
                seedRecordedRuns: false,
                startDiscovery: false)
            return (model, entry)
        }

        #if DEBUG
            // Case 1: 1017 transferring while user opens 1214 from Available.
            let (model1, entry1) = try makeV41Model(with1017Bytes: retained1017.descriptor.totalBytes)
            let plan1017 = DownloadPlan(
                model: .deepseekV41Flash, repo: repo1017,
                files: [
                    RepoFile(
                        path: "index.json", sizeBytes: 128,
                        digest: .sha256(hex: String(repeating: "a", count: 64)),
                        isPayload: false)
                ],
                index: nil, reconciliation: IndexReconciliation.between(files: [], claim: nil))
            let controller1017 = try XCTUnwrap(
                model1.prepareDownload(for: .deepseekV41Flash, completingCopy: false))
            controller1017.markStateForPreview(
                .active(ModelPageFixtures.snapshot(verified: 47_600_000_000)),
                plan: plan1017,
                destinationPath: "/Volumes/DriveA/DeepSeek-V4.1-Flash-1017-minirun",
                volumeName: "DriveA")

            XCTAssertTrue(model1.activeDownloadIsForEarlierRelease(of: .deepseekV41Flash))
            XCTAssertNil(
                ModelPagePresentation.effectiveDownloadPhase(
                    of: .deepseekV41Flash, in: model1, showingListedRelease: true))
            let listedState = ModelPagePresentation.state(
                of: .deepseekV41Flash, in: model1, showingListedRelease: true)
            XCTAssertEqual(listedState, .notDownloaded(notice: nil))
            XCTAssertEqual(
                ModelPagePresentation.primary(for: listedState), .download(prominent: true))
            XCTAssertEqual(
                ModelPagePresentation.presentedDescriptor(
                    for: entry1, in: model1, showingListedRelease: true
                ).baseName,
                listed.baseName)
            XCTAssertNil(
                ModelPagePresentation.describedCopy(
                    of: .deepseekV41Flash, in: model1, showingListedRelease: true))
            XCTAssertFalse(
                ModelDetailPage.hasMoreMenu(
                    modelID: .deepseekV41Flash, in: model1, showingListedRelease: true))

            // Case 2: 1214 transferring onto DriveB while verified 1017 sits on DriveA.
            let (model2, entry2) = try makeV41Model(with1017Bytes: 123_456_789)
            let plan1214 = DownloadPlan(
                model: .deepseekV41Flash, repo: listedRepo,
                files: [
                    RepoFile(
                        path: "index.json", sizeBytes: 128,
                        digest: .sha256(hex: String(repeating: "b", count: 64)),
                        isPayload: false)
                ],
                index: nil, reconciliation: IndexReconciliation.between(files: [], claim: nil))
            let controller1214 = try XCTUnwrap(
                model2.prepareDownload(for: .deepseekV41Flash, completingCopy: false))
            controller1214.markStateForPreview(
                .active(ModelPageFixtures.snapshot(verified: 47_600_000_000)),
                plan: plan1214,
                destinationPath: "/Volumes/DriveB/DeepSeek-V4.1-Flash-1214-minirun",
                volumeName: "DriveB")

            XCTAssertFalse(model2.activeDownloadIsForEarlierRelease(of: .deepseekV41Flash))
            XCTAssertTrue(model2.activeDownloadDiffersFromDescribedCopy(of: .deepseekV41Flash))
            XCTAssertEqual(
                ModelPagePresentation.presentedDescriptor(for: entry2, in: model2).source.repo,
                listedRepo)
            XCTAssertNil(
                ModelPagePresentation.describedCopy(of: .deepseekV41Flash, in: model2),
                "1017 copy metadata must not leak onto 1214's active transfer page")
            XCTAssertEqual(model2.downloadDriveName(for: .deepseekV41Flash), "DriveB")

            // Catalog row uses 1214's transfer state without mixing 1017's copy state.
            let rowLine = ModelCatalogPresentation.localLine(for: entry2, in: model2)
            XCTAssertTrue(rowLine.text.contains("downloading"), rowLine.text)
            XCTAssertNil(rowLine.attention)
        #endif
    }

    /// While a download is active, paused, or checking files, the model page
    /// header subtitle shows the published total size rather than the partial
    /// bytes already written on disk; once finished and verified it uses the
    /// measured on-disk copy size.
    @MainActor
    func testHeaderSizeUsesPublishedTotalWhileTransferIsActive() throws {
        #if DEBUG
            let entry = try XCTUnwrap(CatalogFixtures.entry(.qwen4_35BA3B_oQ3e))
            let publishedTotal = entry.descriptor.totalBytes
            let partialOnDisk: UInt64 = 24_900_000_000
            XCTAssertLessThan(partialOnDisk, publishedTotal)

            let storage = StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
            let locationPath = "/Volumes/DriveA"
            let subfolder = try XCTUnwrap(
                entry.descriptor.source.repo.flatMap(ArtifactFolderPolicy.subfolderName(for:)))
            let now = Date()
            let artifact = DiscoveredArtifact(
                rootPath: "\(locationPath)/\(subfolder)",
                locationPath: locationPath,
                index: .unreadable,
                model: entry.id,
                displayName: entry.descriptor.compactName,
                bytesOnDisk: partialOnDisk,
                fileCount: max(1, entry.descriptor.totalFileCount - 1),
                expectedFileCount: entry.descriptor.totalFileCount,
                expectedBytes: publishedTotal,
                verification: .unverified,
                verifiedAt: nil,
                scannedAt: now)
            let report = DiscoveryReport(
                locations: [
                    LocationScan(
                        rootPath: locationPath, displayName: "DriveA", isMounted: true,
                        storageKey: nil, artifacts: [artifact], unreadable: [:], scannedAt: now)
                ],
                scannedAt: now)
            let installed = InstalledModels(
                storage: storage, catalog: CatalogFixtures.snapshot,
                ledger: InMemoryVerificationLedger(),
                initialReport: report,
                scanOperation: { _, _, _ in report })
            let model = AppModel(
                entries: CatalogFixtures.all, catalogSnapshot: CatalogFixtures.snapshot,
                store: .ephemeral(),
                userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
                persistsDefaults: false, storage: storage,
                downloadServices: .preview(entries: CatalogFixtures.all),
                installed: installed,
                seedRecordedRuns: false, startDiscovery: false)

            // No active transfer yet: falls back to described copy's on-disk bytes.
            XCTAssertEqual(
                ModelPagePresentation.headerSize(for: entry, in: model), partialOnDisk)

            // Active download: header shows published total matching "24.90 GB of 30.0 GB".
            let controller = try XCTUnwrap(model.prepareDownload(for: entry.id))
            var snapshot = ProgressSnapshot.empty(
                totalBytes: publishedTotal, filesTotal: entry.descriptor.totalFileCount)
            snapshot.verifiedBytes = partialOnDisk
            controller.markStateForPreview(
                .active(snapshot), destinationPath: artifact.rootPath, volumeName: "DriveA")
            XCTAssertEqual(
                ModelPagePresentation.headerSize(for: entry, in: model), publishedTotal)

            // Paused download: still shows published total.
            controller.markStateForPreview(
                .paused(snapshot), destinationPath: artifact.rootPath, volumeName: "DriveA")
            XCTAssertEqual(
                ModelPagePresentation.headerSize(for: entry, in: model), publishedTotal)

            // Checking files at end of download: still shows published total.
            controller.markStateForPreview(
                .verifying(.fileDigests, snapshot), destinationPath: artifact.rootPath,
                volumeName: "DriveA")
            XCTAssertEqual(
                ModelPagePresentation.headerSize(for: entry, in: model), publishedTotal)

            // Ready (no effective download phase): uses measured on-disk size.
            controller.markStateForPreview(
                .ready(measuredBytes: partialOnDisk, fileCount: entry.descriptor.totalFileCount),
                destinationPath: artifact.rootPath, volumeName: "DriveA")
            XCTAssertEqual(
                ModelPagePresentation.headerSize(for: entry, in: model), partialOnDisk)
        #endif
    }
}

#if os(macOS)
    import AppKit

    /// The model page in each state, and the Models list, drawn through an
    /// `NSHostingView` in a key window in both appearances and written where
    /// a reviewer can look. `ImageRenderer` draws nothing for a Mac `Form` or
    /// `List`.
    @MainActor
    final class ModelPageRenderTests: XCTestCase {

        static var outputDirectory: URL {
            URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("minirun-model-page", isDirectory: true)
        }

        /// Every state, its model, and the model the page is about.
        static var states: [(String, () -> AppModel, ModelID)] {
            var states: [(String, () -> AppModel, ModelID)] = [
                ("not-downloaded", { ModelPageFixtures.emptyModel() }, .qwen4_35BA3B),
                ("downloading", { ModelPageFixtures.downloadingModel() }, .deepseekV41Flash),
                ("paused", { ModelPageFixtures.pausedModel() }, .deepseekV41Flash),
                ("ready", { ModelPageFixtures.readyModel() }, .qwen4_35BA3B),
                ("needs-check", { ModelPageFixtures.needsCheckModel() }, .qwen4_35BA3B),
                ("drive-away", { ModelPageFixtures.unmountedModel() }, .qwen4_35BA3B),
                ("incomplete", { ModelPageFixtures.incompleteModel() }, .qwen4_35BA3B),
                ("two-copies", { ModelPageFixtures.twoCopiesModel() }, .qwen4_35BA3B),
            ]
            #if DEBUG
                states += [
                    (
                        "update-available", { ModelPageFixtures.updateAvailableModel() },
                        .qwen4_35BA3B
                    ),
                    ("updating", { ModelPageFixtures.updatingModel() }, .qwen4_35BA3B),
                    ("update-paused", { ModelPageFixtures.updatePausedModel() }, .qwen4_35BA3B),
                    (
                        "update-unfinished", { ModelPageFixtures.updateUnfinishedModel() },
                        .qwen4_35BA3B
                    ),
                ]
            #endif
            return states
        }

        func testEveryStateOfThePageDrawsInBothAppearances() throws {
            for (name, make, id) in Self.states {
                for scheme in [ColorScheme.light, ColorScheme.dark] {
                    let image = try ModelScreenRender.page(
                        id, model: make(), width: 760, scheme: scheme)
                    try ModelScreenRender.write(
                        image, named: "mac-page-\(name)-\(scheme)", to: Self.outputDirectory,
                        in: self)
                    XCTAssertGreaterThan(image.size.height, 300, "\(name) \(scheme)")
                }
            }
        }

        /// Different states, different drawings. A page that answered every
        /// state with the same pixels would have stopped reading its model.
        func testNoTwoStatesDrawTheSamePage() throws {
            var seen: [String: Data] = [:]
            for (name, make, id) in Self.states {
                let image = try ModelScreenRender.page(
                    id, model: make(), width: 760, scheme: .light)
                let data = try XCTUnwrap(image.tiffRepresentation)
                for (other, otherData) in seen {
                    XCTAssertNotEqual(data, otherData, "\(name) drew the same page as \(other)")
                }
                seen[name] = data
            }
        }

        func testTheModelsListDrawsInBothAppearances() throws {
            let lists: [(String, () -> AppModel)] = [
                ("list", { ListScreenFixtures.catalog() }),
                ("list-nothing-here", { ModelPageFixtures.emptyModel() }),
            ]
            for (name, make) in lists {
                for scheme in [ColorScheme.light, ColorScheme.dark] {
                    let image = try ModelScreenRender.hostedImage(
                        NavigationStack { ModelCatalogList() }
                            .environment(make())
                            .frame(width: 700, height: 760),
                        scheme: scheme)
                    try ModelScreenRender.write(
                        image, named: "mac-\(name)-\(scheme)", to: Self.outputDirectory,
                        in: self)
                    XCTAssertGreaterThan(image.size.height, 300)
                }
            }
        }
    }

    /// Offscreen drawing for the Models screens.
    @MainActor
    enum ModelScreenRender {

        static func page(
            _ id: ModelID, model: AppModel, width: CGFloat, scheme: ColorScheme
        ) throws -> NSImage {
            try hostedImage(
                NavigationStack {
                    ModelDetailPage(
                        modelID: id,
                        showingDestination: .constant(false),
                        showingFiles: .constant(false),
                        pendingCheck: .constant(nil),
                        pendingRemoval: .constant(nil))
                }
                .environment(model)
                .frame(width: width, height: 760),
                scheme: scheme)
        }

        /// Through an `NSHostingView` in a window that is key, as a window a
        /// person uses is.
        static func hostedImage<Content: View>(
            _ content: Content, scheme: ColorScheme
        ) throws -> NSImage {
            let host = NSHostingView(
                rootView: content
                    .environment(\.colorScheme, scheme)
                    .environment(\.controlActiveState, .key))
            let appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)
            host.appearance = appearance
            host.frame = NSRect(origin: .zero, size: host.fittingSize)
            let window = KeyWindow(
                contentRect: host.frame, styleMask: [.borderless], backing: .buffered,
                defer: false)
            window.appearance = appearance
            window.contentView = host
            window.makeKey()
            host.layoutSubtreeIfNeeded()
            RunLoop.main.run(until: Date().addingTimeInterval(0.3))
            // Measured again once the content has appeared: a view that fades
            // in reports its first frame's size.
            let size = host.fittingSize
            window.setContentSize(size)
            host.frame = NSRect(origin: .zero, size: size)
            host.layoutSubtreeIfNeeded()
            host.display()
            RunLoop.main.run(until: Date().addingTimeInterval(0.1))
            let rep = try XCTUnwrap(
                NSBitmapImageRep(
                    bitmapDataPlanes: nil, pixelsWide: Int(size.width * 2),
                    pixelsHigh: Int(size.height * 2), bitsPerSample: 8, samplesPerPixel: 4,
                    hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                    bytesPerRow: 0, bitsPerPixel: 0))
            rep.size = size
            host.cacheDisplay(in: host.bounds, to: rep)
            window.contentView = nil
            let image = NSImage(size: size)
            image.addRepresentation(rep)
            return image
        }

        static func write(
            _ image: NSImage, named name: String, to directory: URL, in test: XCTestCase
        ) throws {
            try? FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            let tiff = try XCTUnwrap(image.tiffRepresentation)
            let png = try XCTUnwrap(
                NSBitmapImageRep(data: tiff)?.representation(using: .png, properties: [:]))
            try png.write(to: directory.appendingPathComponent("\(name).png"))
            let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
            attachment.name = "\(name).png"
            attachment.lifetime = .keepAlways
            test.add(attachment)
        }
    }
#endif

/// The models a page is drawn and resolved against: Qwen4 35B-A3B on a
/// drive called K3NVME in each state a copy can be in, and DeepSeek V4.1
/// Flash downloading onto it.
@MainActor
enum ModelPageFixtures {

    static func snapshot(verified: UInt64) -> ProgressSnapshot {
        ProgressSnapshot(
            totalBytes: 517_269_118_806, verifiedBytes: verified,
            fetchedUnverifiedBytes: 0, inFlightBytes: 0,
            filesTotal: 624, filesDone: 490,
            currentFilePath: "units/unit41/unit41-w3.fp8tile",
            currentFileBytes: 8_192_016_384, currentFileOffset: 1_073_741_824,
            bytesPerSecond: 35_000_000, estimatedTimeRemaining: 3.7 * 3600,
            networkBytes: verified, wastedBytes: 0)
    }

    /// 47.6 GB of 517 GB, 624 files, onto K3NVME.
    static func downloadingModel() -> AppModel {
        let model = makeModel(report: .empty)
        model.prepareDownload(for: .deepseekV41Flash)?
            .markStateForPreview(
                .active(snapshot(verified: 47_600_000_000)),
                destinationPath: "/Volumes/K3NVME/DeepSeek-V4.1-Flash-minirun",
                volumeName: "K3NVME")
        return model
    }

    /// Paused at 264 GB of 517 GB.
    static func pausedModel() -> AppModel {
        let model = makeModel(report: .empty)
        model.prepareDownload(for: .deepseekV41Flash)?
            .markStateForPreview(
                .paused(snapshot(verified: 264_000_000_000)),
                destinationPath: "/Volumes/K3NVME/DeepSeek-V4.1-Flash-minirun",
                volumeName: "K3NVME")
        return model
    }

    static func readyModel() -> AppModel {
        makeModel(report: report(mounted: true, verification: .fullyVerified))
    }

    static func needsCheckModel() -> AppModel {
        makeModel(report: report(mounted: true, verification: .spotChecked))
    }

    static func incompleteModel() -> AppModel {
        makeModel(
            report: report(mounted: true, verification: .unverified, missingFiles: 12))
    }

    static func unmountedModel() -> AppModel {
        makeModel(report: report(mounted: false, verification: .fullyVerified))
    }

    static func twoCopiesModel() -> AppModel {
        makeModel(report: report(mounted: true, verification: .fullyVerified, drives: 2))
    }

    #if DEBUG
        static func updateAvailableModel() -> AppModel {
            holding(.available(bytes: 512_000_000, files: 3))
        }

        static func updatingModel() -> AppModel {
            holding(.updating(bytes: 102_400_000, total: 512_000_000))
        }

        static func updatePausedModel() -> AppModel {
            holding(.paused(bytes: 102_400_000, total: 512_000_000))
        }

        static func updateUnfinishedModel() -> AppModel {
            holding(.unfinished(bytes: 409_600_000, files: 2))
        }

        private static func holding(_ state: ModelUpdateState) -> AppModel {
            let model = readyModel()
            if let copy = model.installed.installations(of: .qwen4_35BA3B).first {
                model.installed.holdUpdateForReview(state, at: copy.rootPath)
            }
            return model
        }
    #endif

    /// One copy, reached through two registered folders: the drive, and the
    /// model's folder inside it.
    static func doublyRegisteredModel() -> AppModel {
        let base = report(mounted: true, verification: .fullyVerified)
        let drive = base.locations[0]
        let artifact = drive.artifacts[0]
        let nested = LocationScan(
            rootPath: artifact.rootPath, displayName: "Qwen4-35B-A3B-oQ4e-mtp-minirun",
            isMounted: true, storageKey: nil,
            artifacts: [
                DiscoveredArtifact(
                    rootPath: artifact.rootPath, locationPath: artifact.rootPath,
                    index: artifact.index, model: artifact.model,
                    displayName: artifact.displayName, bytesOnDisk: artifact.bytesOnDisk,
                    fileCount: artifact.fileCount,
                    expectedFileCount: artifact.expectedFileCount,
                    expectedBytes: artifact.expectedBytes,
                    verification: artifact.verification, verifiedAt: artifact.verifiedAt,
                    scannedAt: artifact.scannedAt)
            ],
            unreadable: [:], scannedAt: drive.scannedAt)
        return makeModel(
            report: DiscoveryReport(locations: [drive, nested], scannedAt: base.scannedAt))
    }

    static func emptyModel() -> AppModel { makeModel(report: .empty) }

    /// The identity a scan reads from a Qwen4 container's own manifest.
    private static let qwen4Index: ArtifactIndexIdentity = {
        let folder = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-page-manifest-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        guard (try? Qwen4ContainerFixture.write(into: folder)) != nil,
            let data = try? Data(contentsOf: folder.appendingPathComponent("manifest.json")),
            let index = ArtifactIndexIdentity.containerManifest(data)
        else { return .unreadable }
        return index
    }()

    private static func report(
        mounted: Bool, verification: ArtifactVerification, drives: Int = 1,
        missingFiles: Int = 0
    ) -> DiscoveryReport {
        let now = Date(timeIntervalSince1970: 1_786_000_000)
        let descriptor = CatalogFixtures.qwen4.descriptor
        let names = ["K3NVME", "ARCHIVE"]
        let locations = (0..<drives).map { index -> LocationScan in
            let volume = "/Volumes/\(names[index % names.count])"
            let artifact = DiscoveredArtifact(
                rootPath: "\(volume)/Qwen4-35B-A3B-oQ4e-mtp-minirun",
                locationPath: volume,
                index: qwen4Index,
                model: .qwen4_35BA3B,
                displayName: descriptor.displayName,
                bytesOnDisk: missingFiles > 0 ? descriptor.totalBytes / 2 : descriptor.totalBytes,
                fileCount: descriptor.totalFileCount - missingFiles,
                expectedFileCount: descriptor.totalFileCount,
                expectedBytes: descriptor.totalBytes,
                verification: verification,
                verifiedAt: verification == .unverified ? nil : now,
                scannedAt: now)
            return LocationScan(
                rootPath: volume, displayName: names[index % names.count],
                isMounted: mounted, storageKey: nil, artifacts: [artifact],
                unreadable: [:], scannedAt: now)
        }
        return DiscoveryReport(locations: locations, scannedAt: now)
    }

    /// The product registry, so the page says what this build makes of a
    /// copy, and a saved list from Hugging Face, so the Models list has an
    /// Available section.
    static func makeModel(report: DiscoveryReport) -> AppModel {
        let entries = CatalogFixtures.all + [CatalogFixtures.qwen4]
        let snapshot = ModelCatalogSnapshot(
            generatedAt: Date(timeIntervalSince1970: 1_786_000_000), origin: .cached,
            models: entries.map(\.descriptor))
        let storage = StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
        let installed = InstalledModels(
            storage: storage, catalog: snapshot,
            ledger: InMemoryVerificationLedger(),
            initialReport: report,
            scanOperation: { _, _, _ in report })
        return AppModel(
            entries: entries,
            catalogSnapshot: snapshot,
            catalogService: ModelCatalog(bundled: snapshot, cache: nil),
            allowsLiveCatalogRefresh: false,
            runtimes: .product,
            store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false,
            storage: storage,
            downloadServices: .preview(entries: entries),
            installed: installed,
            assessments: VolumeAssessments(
                storage: storage, catalog: snapshot,
                ledger: InMemoryAssessmentLedger()),
            seedRecordedRuns: false,
            startDiscovery: false)
    }
}

#if os(macOS)
    /// The device the Models list is reviewed on: two drives, four models in
    /// four different states, and one download running.
    @MainActor
    enum ListScreenFixtures {

        /// K3NVME is plugged in and holds a verified V4 Flash, a spot-checked
        /// H3 and a V4.1 Flash that is still arriving; ARCHIVE is in a drawer
        /// with a verified K3 on it.
        static func catalog(drives: Int = 2) -> AppModel {
            let model = ModelPageFixtures.makeModel(report: report(drives: drives))
            grantAFolder(to: model)
            if drives > 1 { startRunningTransfer(in: model) }
            return model
        }

        /// A registered folder, so the list is a list of what a scan found
        /// rather than the "nobody has told me where to look" state. The rows
        /// below are entitled to claim what is on a drive only once one has
        /// been granted, and the screenshot has to show the same thing.
        private static func grantAFolder(to model: AppModel) {
            let directory = URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("minirun-list-fixture-\(UUID().uuidString)")
            try? FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            model.installed.addLocation(directory)
        }

        // MARK: Transfers

        private static let runningJob = DownloadJobID(
            rawValue: UUID(uuidString: "00000000-0000-0000-0000-0000000000A1")!)

        /// 47.6 GB of 517 GB, 624 files, onto a drive called K3NVME.
        private static func startRunningTransfer(in model: AppModel) {
            guard let controller = model.prepareDownload(for: .deepseekV41Flash) else { return }
            controller.markStateForPreview(
                .active(ModelPageFixtures.snapshot(verified: 47_600_000_000)),
                destinationPath: "/Volumes/K3NVME/DeepSeek-V4.1-Flash-minirun",
                volumeName: "K3NVME",
                job: runningJob)
            model.registerDownloadJobForPreview(runningJob, controller: controller)
        }

        // MARK: The drives

        private static func report(drives: Int) -> DiscoveryReport {
            let now = Date(timeIntervalSince1970: 1_786_000_000)
            var locations: [LocationScan] = [
                LocationScan(
                    rootPath: "/Volumes/K3NVME", displayName: "K3NVME",
                    isMounted: true, storageKey: nil,
                    artifacts: [
                        artifact(
                            .deepseekV4Flash, on: "/Volumes/K3NVME",
                            verification: .fullyVerified),
                        artifact(
                            .minimaxH3, on: "/Volumes/K3NVME", verification: .spotChecked),
                        artifact(
                            .deepseekV41Flash, on: "/Volumes/K3NVME",
                            verification: .unverified, missingFiles: 134),
                    ],
                    unreadable: [:], scannedAt: now)
            ]
            if drives > 1 {
                locations.append(
                    LocationScan(
                        rootPath: "/Volumes/ARCHIVE", displayName: "ARCHIVE",
                        isMounted: false, storageKey: nil,
                        artifacts: [
                            artifact(
                                .kimiK3, on: "/Volumes/ARCHIVE",
                                verification: .fullyVerified)
                        ],
                        unreadable: [:], scannedAt: now))
            }
            return DiscoveryReport(locations: locations, scannedAt: now)
        }

        private static func artifact(
            _ id: ModelID, on volume: String, verification: ArtifactVerification,
            missingFiles: Int = 0
        ) -> DiscoveredArtifact {
            let now = Date(timeIntervalSince1970: 1_786_000_000)
            let descriptor = CatalogFixtures.all.first { $0.id == id }!.descriptor
            return DiscoveredArtifact(
                rootPath: "\(volume)/\(id.rawValue)-minirun",
                locationPath: volume,
                index: .unreadable,
                model: id,
                displayName: descriptor.displayName,
                bytesOnDisk: missingFiles > 0
                    ? descriptor.totalBytes / UInt64(max(2, missingFiles)) : descriptor.totalBytes,
                fileCount: descriptor.totalFileCount - missingFiles,
                expectedFileCount: descriptor.totalFileCount,
                expectedBytes: descriptor.totalBytes,
                verification: verification,
                verifiedAt: verification == .unverified ? nil : now,
                scannedAt: now)
        }
    }

#endif


// The Settings sections' own tests live in `DevelopmentSettingsTests.swift`
// (`SettingsSectionsTests`), with their renders.

/// The Download sheet's destination page, drawn offscreen in both
/// appearances at the Mac width and at 390 points, from the Settings fixtures
/// (two folders, one drive away), and written where a reviewer can look.
#if os(macOS)
    @MainActor
    final class SettingsPageRenderTests: XCTestCase {

        private static var outputDirectory: URL {
            URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("minirun-settings-pages", isDirectory: true)
        }

        func testTheDestinationPageRendersAtDesktopAndPhoneWidthsInBothAppearances() throws {
            let model = Self.settingsModel(includeQwen4: true, useProductRuntimes: true)

            let candidates = RegisteredDestinationCandidate.mounted(installed: model.installed)
            let preselectedKey = try XCTUnwrap(candidates.first?.key)
            let preselectedDest = try DownloadDestinationAuthorization.authorize(
                registered: preselectedKey, storage: model.storage)
            let destinationView = VStack(alignment: .leading, spacing: MRSpace.s2) {
                DestinationPickerPage(
                    modelID: CatalogFixtures.qwen4.id,
                    selectedDestination: preselectedDest,
                    selectedLocationKey: preselectedKey,
                    onSelectRegistered: { _ in },
                    onChooseFolder: {}
                )
            }
            .padding(MRSpace.s4)
            .environment(model)
            defer { preselectedDest.scope.release() }

            let targets: [(String, CGFloat, AnyView)] = [
                ("destination-picker-qwen4-mac", 520, AnyView(destinationView)),
                ("destination-picker-qwen4-ios", 390, AnyView(destinationView)),
            ]

            for (name, width, view) in targets {
                for scheme in [ColorScheme.light, ColorScheme.dark] {
                    let image = try renderView(view, width: width, scheme: scheme)
                    try write(image, named: "\(name)-\(scheme)")
                    XCTAssertGreaterThan(image.size.width, 0, "\(name) \(scheme)")
                    XCTAssertGreaterThan(image.size.height, 140, "\(name) \(scheme)")
                }
            }
        }

        /// The sheet that completes a 1017 copy on a drive that has room for
        /// the missing files and not for a whole release, beside a second drive.
        func testTheSheetForAnEarlierReleasesMissingFilesRendersInBothAppearances() throws {
            let id = ModelID.deepseekV41Flash
            let model = Self.incompleteEarlierReleaseModel()
            let probe = DestinationProbe(model: model, modelID: id)
            let place = try XCTUnwrap(probe.candidates.first)
            XCTAssertEqual(probe.candidates.map(\.url.path), ["/Volumes/Models"])
            XCTAssertEqual(probe.verdict(at: place.url)?.canTakeDownload, true)
            XCTAssertEqual(
                probe.sizeLine(selected: nil),
                "\(MRFormat.size(UInt64(21_000_000_000))) left to download, 4-bit")
            let page = DestinationPickerPage(
                modelID: id, selectedDestination: nil, selectedLocationKey: place.key,
                onSelectRegistered: { _ in }, onChooseFolder: {}
            )
            .padding(MRSpace.s4)
            .environment(model)
            for (name, width) in [("mac", CGFloat(520)), ("ios", 390)] {
                for scheme in [ColorScheme.light, .dark] {
                    let image = try renderView(page, width: width, scheme: scheme)
                    try write(image, named: "destination-picker-missing-1017-\(name)-\(scheme)")
                    XCTAssertGreaterThan(image.size.height, 100, "\(name) \(scheme)")
                }
            }
        }

        /// The same copy on a drive without room for its missing files, beside a
        /// drive with room for the listed release: the offer, and the sheet
        /// after it. The chat line names the model the header names.
        func testTheSheetForACopyWithoutRoomOffersTheListedReleaseInBothAppearances() throws {
            let id = ModelID.deepseekV41Flash
            let model = Self.incompleteEarlierReleaseModel(freeBytes: [
                "Models": 9_000_000_000, "Spare": 1_200_000_000_000,
            ])
            let listed = try XCTUnwrap(model.entry(id)?.descriptor)
            let earlier = RetainedPublications.deepseekV41Flash1017.descriptor
            let before = DestinationProbe(model: model, modelID: id)
            let after = DestinationProbe(model: model, modelID: id, completesCopy: false)
            XCTAssertEqual(before.listedAlternative?.displayName, listed.displayName)
            XCTAssertNil(after.listedAlternative)
            XCTAssertEqual(before.displayName, earlier.displayName)
            XCTAssertEqual(
                before.chatRefusal,
                "This version of Minirun can't chat with \(earlier.displayName) yet.")
            XCTAssertEqual(
                after.chatRefusal,
                "This version of Minirun can't chat with \(listed.displayName) yet.")
            let spare = try XCTUnwrap(after.candidates.first { $0.displayName == "Spare" })
            XCTAssertEqual(after.verdict(at: spare.url)?.canTakeDownload, true)
            let chosen = try DownloadDestinationAuthorization.authorize(
                registered: spare.key, storage: model.storage)
            defer { chosen.scope.release() }

            for (name, completesCopy) in [("offer", true), ("listed", false)] {
                let page = VStack(alignment: .leading, spacing: MRSpace.s2) {
                    DestinationPickerPage(
                        modelID: id, selectedDestination: completesCopy ? nil : chosen,
                        selectedLocationKey: completesCopy ? nil : spare.key,
                        completesCopy: completesCopy,
                        onSelectRegistered: { _ in }, onChooseFolder: {})
                }
                .padding(MRSpace.s4)
                .environment(model)
                for (device, width) in [("mac", CGFloat(520)), ("ios", 390)] {
                    for scheme in [ColorScheme.light, .dark] {
                        let image = try renderView(page, width: width, scheme: scheme)
                        try write(
                            image, named: "destination-picker-no-room-\(name)-\(device)-\(scheme)")
                        XCTAssertGreaterThan(image.size.height, 100, "\(name) \(scheme)")
                    }
                }
            }
        }

        // MARK: Rendering

        private func renderView<Content: View>(
            _ content: Content, width: CGFloat, scheme: ColorScheme
        ) throws -> NSImage {
            let renderer = ImageRenderer(
                content: content
                    .frame(width: width)
                    .background(MRColor.background)
                    .environment(\.colorScheme, scheme))
            renderer.scale = 2
            return try XCTUnwrap(renderer.nsImage)
        }

        private func write(_ image: NSImage, named name: String) throws {
            let directory = Self.outputDirectory
            try? FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            let tiff = try XCTUnwrap(image.tiffRepresentation)
            let png = try XCTUnwrap(
                NSBitmapImageRep(data: tiff)?.representation(using: .png, properties: [:]))
            try png.write(to: directory.appendingPathComponent("\(name).png"))
            let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
            attachment.name = "\(name).png"
            attachment.lifetime = .keepAlways
            add(attachment)
        }

        // MARK: Fixtures

        static let scannedAt = Date(timeIntervalSince1970: 1_786_000_000)
        /// Three days back from whenever the suite runs, so the shot a
        /// reviewer looks at shows the state the page is designed around — a
        /// fresh measurement — rather than the stale-measurement note a fixed
        /// date drifts into.
        static var assessedAt: Date { Date().addingTimeInterval(-3 * 86400) }

        /// Two folders: one on a plugged-in drive measured three days ago, one
        /// on a drive in a drawer.
        static func settingsModel(
            includeQwen4: Bool = false,
            useProductRuntimes: Bool = false
        ) -> AppModel {
            let storage = SettingsRenderStorage(
                locations: [
                    StorageKey("artifact-location.archive"): "/Volumes/ARCHIVE",
                    StorageKey("artifact-location.k3nvme"): "/Volumes/K3NVME",
                ],
                volumes: [
                    volume(name: "Macintosh HD", path: "/", isInternal: true),
                    volume(name: "K3NVME", path: "/Volumes/K3NVME", isInternal: false),
                ])
            let ledger = InMemoryAssessmentLedger()
            ledger.record(assessment(locationPath: "/Volumes/K3NVME"))
            let model = makeModel(
                storage: storage,
                report: DiscoveryReport(
                    locations: [
                        LocationScan(
                            rootPath: "/Volumes/ARCHIVE", displayName: "ARCHIVE",
                            isMounted: false,
                            storageKey: StorageKey("artifact-location.archive"),
                            artifacts: [], unreadable: [:], scannedAt: scannedAt),
                        LocationScan(
                            rootPath: "/Volumes/K3NVME", displayName: "K3NVME",
                            isMounted: true,
                            storageKey: StorageKey("artifact-location.k3nvme"),
                            artifacts: [], unreadable: [:], scannedAt: scannedAt),
                    ],
                    scannedAt: scannedAt),
                assessmentLedger: ledger,
                includeQwen4: includeQwen4,
                useProductRuntimes: useProductRuntimes)
            model.refreshVolumes()
            // The screen loads persisted reports in `onAppear`, which does not
            // run offscreen. Doing it here is what the screen does, not a
            // fixture shortcut around it.
            model.assessments.load(locationPaths: ["/Volumes/ARCHIVE", "/Volumes/K3NVME"])
            return model
        }

        /// A 1017 copy of V4.1 Flash that lost 21 GB, on one of two drives, with
        /// no download record.
        static func incompleteEarlierReleaseModel(freeBytes: [String: Int64] = [:]) -> AppModel {
            let earlier = RetainedPublications.deepseekV41Flash1017
            let index = Data(
                #"{"source_repo":"\#(earlier.sourceRepository)","source_revision":"\#(earlier.sourceRevision)","units":[]}"#
                    .utf8)
            let copy = DiscoveredArtifact(
                rootPath: "/Volumes/Models/DeepSeek-V4.1-Flash-1017-minirun",
                locationPath: "/Volumes/Models", index: .parse(index), model: .deepseekV41Flash,
                displayName: earlier.descriptor.displayName,
                bytesOnDisk: earlier.descriptor.totalBytes - 21_000_000_000,
                fileCount: earlier.descriptor.totalFileCount - 2,
                expectedFileCount: earlier.descriptor.totalFileCount,
                expectedBytes: earlier.descriptor.totalBytes, verification: .unverified,
                verifiedAt: nil, scannedAt: scannedAt)
            let names = ["Models", "Spare"]
            let key = { (name: String) in StorageKey("artifact-location.\(name.lowercased())") }
            let model = makeModel(
                storage: SettingsRenderStorage(
                    locations: Dictionary(
                        uniqueKeysWithValues: names.map { (key($0), "/Volumes/\($0)") }),
                    volumes: names.map {
                        volume(
                            name: $0, path: "/Volumes/\($0)", isInternal: false,
                            freeBytes: freeBytes[$0] ?? 60_000_000_000,
                            reclaimableBytes: freeBytes[$0] == nil ? 200_000_000_000 : 0)
                    }),
                report: DiscoveryReport(
                    locations: names.map {
                        LocationScan(
                            rootPath: "/Volumes/\($0)", displayName: $0, isMounted: true,
                            storageKey: key($0), artifacts: $0 == "Models" ? [copy] : [],
                            unreadable: [:], scannedAt: scannedAt)
                    }, scannedAt: scannedAt),
                assessmentLedger: InMemoryAssessmentLedger())
            model.refreshVolumes()
            return model
        }

        /// Nothing registered: the first-run guidance IS the page.
        static func emptyStorageModel(
            includeQwen4: Bool = false,
            useProductRuntimes: Bool = false
        ) -> AppModel {
            makeModel(
                storage: SettingsRenderStorage(locations: [:], volumes: []),
                report: .empty, assessmentLedger: InMemoryAssessmentLedger(),
                includeQwen4: includeQwen4,
                useProductRuntimes: useProductRuntimes)
        }

        private static func volume(
            name: String, path: String, isInternal: Bool, freeBytes: Int64 = 1_200_000_000_000,
            reclaimableBytes: Int64 = 200_000_000_000
        ) -> VolumeDescriptor {
            VolumeDescriptor(
                mountPath: path, name: name, filesystemType: "apfs",
                space: FreeSpace(
                    optimisticBytes: freeBytes + reclaimableBytes,
                    dependableBytes: freeBytes,
                    totalBytes: 2_000_000_000_000,
                    volumeName: name, isReadOnly: false, isRemovable: !isInternal),
                isInternal: isInternal, isEjectable: !isInternal, writeRefusal: nil)
        }

        /// A USB4-class drive, three days old, with both halves measured.
        private static func assessment(locationPath: String) -> VolumeAssessmentReport {
            let spot = ReadSpotResult(
                locationPath: locationPath, targets: [],
                sequentialBytesRead: 12_000_000_000, sequentialSeconds: 6.5,
                scatteredBytesRead: 512_000_000, scatteredSeconds: 1.8,
                scatteredReadCount: 4096, scatteredReadBytes: 131_072,
                shortReadCount: 0, cacheBypassed: true,
                startedAt: assessedAt,
                durationSeconds: 8.3)
            return VolumeAssessmentReport(
                locationPath: locationPath, volumeName: "K3NVME",
                volumeMountPath: locationPath,
                space: FreeSpace(
                    optimisticBytes: 1_400_000_000_000,
                    dependableBytes: 1_200_000_000_000,
                    totalBytes: 2_000_000_000_000,
                    volumeName: "K3NVME", isReadOnly: false, isRemovable: true),
                assessedAt: assessedAt,
                spot: spot, caution: nil,
                classification: LinkClassification(
                    linkClass: .usb4OrThunderbolt,
                    measuredBytesPerSecond: 12_000_000_000 / 6.5,
                    provenance: .measurement, hardware: nil,
                    fasterTierMultiple: nil, fasterTierName: nil),
                verdicts: [])
        }

        private static func makeModel(
            storage: SettingsRenderStorage, report: DiscoveryReport,
            assessmentLedger: any AssessmentLedger,
            includeQwen4: Bool = false,
            useProductRuntimes: Bool = false
        ) -> AppModel {
            let entries = includeQwen4 ? CatalogFixtures.all + [CatalogFixtures.qwen4] : CatalogFixtures.all
            let snapshot = ModelCatalogSnapshot(
                generatedAt: Date(timeIntervalSince1970: 1_786_000_000),
                origin: .bundled,
                models: entries.map(\.descriptor))
            let installed = InstalledModels(
                storage: storage, catalog: snapshot,
                ledger: InMemoryVerificationLedger(),
                initialReport: report,
                scanOperation: { _, _, _ in report })
            return AppModel(
                entries: entries,
                catalogSnapshot: snapshot,
                catalogService: ModelCatalog(bundled: snapshot, cache: nil),
                allowsLiveCatalogRefresh: false,
                runtimes: useProductRuntimes ? .product : .preview(entries: entries),
                store: .ephemeral(),
                userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
                persistsDefaults: false,
                storage: storage,
                downloadServices: .preview(entries: entries),
                installed: installed,
                assessments: VolumeAssessments(
                    storage: storage, catalog: snapshot, ledger: assessmentLedger),
                seedRecordedRuns: false,
                startDiscovery: false)
        }
    }

    /// A storage layer that owns exactly what the Settings pages read: which
    /// folders are registered, where each one was recorded, and which volumes
    /// are mounted. Nothing here touches the filesystem.
    private final class SettingsRenderStorage: StorageManaging, @unchecked Sendable {
        private let registered: [StorageKey: String]
        private let mounted: [VolumeDescriptor]

        init(locations: [StorageKey: String], volumes: [VolumeDescriptor]) {
            self.registered = locations
            self.mounted = volumes
        }

        private func descriptor(for url: URL) -> VolumeDescriptor? {
            let path = url.standardizedFileURL.path
            return mounted
                .filter { volume in
                    if volume.mountPath == "/" { return path.hasPrefix("/") }
                    return path == volume.mountPath || path.hasPrefix(volume.mountPath + "/")
                }
                .max { $0.mountPath.count < $1.mountPath.count }
        }

        func volumes() throws -> [VolumeDescriptor] { mounted }
        func describe(_ url: URL) -> StorageInfo { StorageInfo.describing(path: url.path) }
        func freeSpace(at url: URL) -> FreeSpace {
            if let space = descriptor(for: url)?.space { return space }
            return FreeSpace(describe(url))
        }
        func canHold(bytes: UInt64, at url: URL, headroomBytes: UInt64) -> SpaceVerdict {
            if let space = descriptor(for: url)?.space {
                return StorageManager.verdict(
                    bytes: bytes, headroomBytes: headroomBytes, space: space, path: url.path)
            }
            return .fits(spareBytes: 0)
        }
        func scope(for url: URL) throws -> StorageScope { StorageScope(url: url) }

        @discardableResult
        func remember(_ url: URL, as key: StorageKey) throws -> StorageBookmark {
            StorageBookmark(key: key, createdAt: Date(), recordedPath: url.path, byteCount: 0)
        }

        func resolve(_ key: StorageKey) throws -> StorageScope {
            guard let path = registered[key] else { throw StorageError.noBookmark(key) }
            return StorageScope(url: URL(fileURLWithPath: path))
        }

        func bookmark(_ key: StorageKey) -> StorageBookmark? {
            registered[key].map {
                StorageBookmark(key: key, createdAt: Date(), recordedPath: $0, byteCount: 0)
            }
        }

        func forget(_ key: StorageKey) {}

        func knownLocations() -> [StorageKey] {
            registered.keys.sorted { $0.rawValue < $1.rawValue }
        }

        func bookmarkData(for url: URL) throws -> Data { Data(url.path.utf8) }
    }
#endif


/// A resumed transfer must not read as starting from zero: the files it
/// carried in are on the drive and count as done, and the big number is what
/// is on the drive, not what this session fetched.
final class ResumedTransferPresentationTests: XCTestCase {
    @MainActor func testCarriedFilesCountAsDoneAndBytesOnDiskIncludeThem() {
        let files = (0..<4).map { index in
            RepoFile(
                path: "layer0\(index)/w.bin", sizeBytes: 1_000,
                digest: .sha256(hex: String(repeating: "a", count: 64)), isPayload: true)
        }
        let plan = DownloadPlan(
            model: .kimiK3,
            repo: HuggingFaceRepoRef(
                repoID: "nanguoyu/Kimi-K3-minirun",
                revision: "159987d3ac437e0aceaff0763d43ddeb549b1842"),
            files: files, index: nil,
            reconciliation: IndexReconciliation.between(files: files, claim: nil))
        // Two files carried in unverified, one verified this session, one in flight.
        let progress = DownloadProgress(
            job: DownloadJobID(), planTotalBytes: 4_000,
            verifiedBytes: 1_000, fetchedUnverifiedBytes: 2_000, inFlightBytes: 300,
            remainingBytes: 700,
            filesTotal: 4, filesVerified: 1, filesFetchedUnverified: 2, filesFailed: 0,
            networkBytes: 1_300, wastedBytes: 0,
            instantaneousBytesPerSecond: 10, smoothedBytesPerSecond: 10,
            estimatedTimeRemaining: 70, startedAt: Date(), elapsed: 130)
        let snapshot = DownloadController.snapshot(from: progress, plan: plan)
        XCTAssertEqual(snapshot.filesDone, 3)
        XCTAssertEqual(snapshot.bytesOnDisk, 3_300)
        XCTAssertEqual(
            DownloadPhase.resolve(.active(snapshot), remains: .checking, driveName: nil),
            .downloading(bytes: 3_300, total: 4_000, secondsLeft: 70))
    }
}

/// The closing pass says how far it is, in the same shape as a transfer.
final class VerificationPhasePresentationTests: XCTestCase {
    func testACheckingPassReportsFilesBytesAndAFraction() {
        let phase = VerificationPhase.checking(
            filesChecked: 311, filesTotal: 624, bytesChecked: 258_000_000_000,
            bytesTotal: 516_000_000_000)
        XCTAssertEqual(phase.sentence, "Checking files, 311 of 624")
        XCTAssertEqual(VerificationPhase.fileDigests.sentence, "Checking files…")
        XCTAssertEqual(phase.bytesChecked, 258_000_000_000)
        XCTAssertEqual(phase.fraction.map { ($0 * 100).rounded() }, 50)
    }

    func testAPassWithNoReportYetIsIndeterminate() {
        XCTAssertNil(VerificationPhase.fileDigests.fraction)
        XCTAssertNil(VerificationPhase.fileDigests.bytesChecked)
    }
}

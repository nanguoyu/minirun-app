import Foundation
import MinirunKit
import XCTest

@testable import MinirunApp

/// A download and the App leaving the screen, as an iPhone does it: the lock
/// button, a notification pulled down, another app. The transfer pauses, and
/// goes on when the App is back; one the person paused stays paused.
@MainActor
final class DownloadForegroundTests: XCTestCase {

    func testATransferPausedForLeavingTheScreenResumesWhenTheAppIsBack() async throws {
        let model = AppModel.freshForTests(installedModel: nil)
        model.transitionScene(to: .active)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(
            "DownloadForegroundTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let leaving = try XCTUnwrap(model.prepareDownload(for: .kimiK3))
        let accepted = await leaving.start(
            destination: root, scope: nil, options: DownloadOptions())
        XCTAssertTrue(accepted, leaving.operationError ?? "")
        let held = try XCTUnwrap(model.prepareDownload(for: .deepseekV4Flash))
        let heldAccepted = await held.start(
            destination: root, scope: nil, options: DownloadOptions())
        XCTAssertTrue(heldAccepted, held.operationError ?? "")
        try await Self.until("both transfers run") {
            Self.isActive(leaving.state) && Self.isActive(held.state)
        }
        // The person pauses one of them.
        await held.pause()
        try await Self.until("the person's pause") { Self.isPaused(held.state) }

        model.transitionScene(to: .inactive)
        model.transitionScene(to: .background)
        try await Self.until("the pause for leaving the screen") { Self.isPaused(leaving.state) }

        model.transitionScene(to: .inactive)
        model.transitionScene(to: .active)
        try await Self.until("the transfer going on") { Self.isActive(leaving.state) }
        XCTAssertTrue(Self.isPaused(held.state), "the person's pause was undone: \(held.state)")

        // The person pauses it on screen: the next return leaves it paused.
        await leaving.pause()
        try await Self.until("the person's second pause") { Self.isPaused(leaving.state) }
        model.transitionScene(to: .background)
        model.transitionScene(to: .active)
        try await Task.sleep(for: .milliseconds(300))
        XCTAssertTrue(Self.isPaused(leaving.state), "\(leaving.state)")
        await leaving.cancel()
        await held.cancel()
    }

    /// On an iPhone or iPad the copy's folder stays out of the device's iCloud
    /// and computer backups: 34.4 GB that the Hub serves again.
    func testTheCopysFolderIsKeptOutOfTheDevicesBackups() async throws {
        let model = AppModel.freshForTests(installedModel: nil)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(
            "DownloadBackupTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let controller = try XCTUnwrap(model.prepareDownload(for: .kimiK3))
        let accepted = await controller.start(
            destination: root, scope: nil, options: DownloadOptions())
        XCTAssertTrue(accepted, controller.operationError ?? "")
        let folder = URL(
            fileURLWithPath: try XCTUnwrap(controller.destinationPath), isDirectory: true)
        XCTAssertNotEqual(folder.standardizedFileURL, root.standardizedFileURL)
        #if os(iOS)
            XCTAssertEqual(
                try folder.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup,
                true)
        #endif
        await controller.cancel()
    }

    static func isActive(_ state: DownloadState) -> Bool {
        if case .active = state { return true }
        return false
    }

    static func isPaused(_ state: DownloadState) -> Bool {
        if case .paused = state { return true }
        return false
    }

    /// Wait for `condition`, looking every 25 ms. The bound only fails a
    /// condition that never comes: under a loaded machine a transfer took
    /// longer than the 5 s this once allowed, and a passing run never waits
    /// for it.
    static func until(
        _ what: String, timeout: Duration = .seconds(120), _ condition: @escaping () -> Bool
    ) async throws {
        let clock = ContinuousClock()
        let deadline = clock.now + timeout
        while clock.now < deadline {
            if condition() { return }
            try await Task.sleep(for: .milliseconds(25))
        }
        if condition() { return }
        XCTFail("waited \(timeout) for \(what)")
    }
}

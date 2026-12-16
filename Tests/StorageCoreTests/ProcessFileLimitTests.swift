import Darwin
import Foundation
import StorageCore
import XCTest

final class ProcessFileLimitTests: XCTestCase {

    func testSystemRaiseEnsuresAtLeastDefaultTargetAndIsIdempotent() throws {
        let first = try XCTUnwrap(ProcessFileLimit.raiseIfNeeded())
        XCTAssertGreaterThanOrEqual(
            first.newSoft,
            min(UInt64(ProcessFileLimit.defaultTarget), first.hardLimit))
        XCTAssertNil(first.errorCode)

        var lim = rlimit()
        XCTAssertEqual(getrlimit(RLIMIT_NOFILE, &lim), 0)
        XCTAssertEqual(UInt64(lim.rlim_cur), first.newSoft)

        let second = try XCTUnwrap(ProcessFileLimit.raiseIfNeeded())
        XCTAssertFalse(second.raised)
        XCTAssertEqual(second.previousSoft, first.newSoft)
        XCTAssertEqual(second.newSoft, first.newSoft)
    }

    func testClampsTargetToOpenMaxWhenHardLimitIsInfinite() throws {
        final class Box: @unchecked Sendable {
            var requestedSoft: [UInt64] = []
            var requestedHard: [UInt64] = []
        }
        let box = Box()
        let calls = ProcessFileLimit.Calls(
            getLimit: { (soft: 256, hard: ProcessFileLimit.unlimited) },
            setLimit: { soft, hard in
                box.requestedSoft.append(soft)
                box.requestedHard.append(hard)
                return 0
            },
            openMax: 10_240)

        let outcome = try XCTUnwrap(ProcessFileLimit.raiseIfNeeded(to: 65_536, calls: calls))
        XCTAssertTrue(outcome.raised)
        XCTAssertEqual(outcome.previousSoft, 256)
        XCTAssertEqual(outcome.newSoft, 10_240)
        XCTAssertEqual(box.requestedSoft, [10_240])
        XCTAssertEqual(box.requestedHard, [ProcessFileLimit.unlimited])
    }

    func testClampsTargetToFiniteHardLimit() throws {
        final class Box: @unchecked Sendable {
            var requestedSoft: [UInt64] = []
        }
        let box = Box()
        let calls = ProcessFileLimit.Calls(
            getLimit: { (soft: 256, hard: 1024) },
            setLimit: { soft, _ in
                box.requestedSoft.append(soft)
                return 0
            },
            openMax: 10_240)

        let outcome = try XCTUnwrap(ProcessFileLimit.raiseIfNeeded(to: 4096, calls: calls))
        XCTAssertTrue(outcome.raised)
        XCTAssertEqual(outcome.newSoft, 1024)
        XCTAssertEqual(box.requestedSoft, [1024])
    }

    func testNeverLowersAlreadySufficientSoftLimit() throws {
        final class Box: @unchecked Sendable {
            var setCalls = 0
        }
        let box = Box()
        let calls = ProcessFileLimit.Calls(
            getLimit: { (soft: 65_536, hard: ProcessFileLimit.unlimited) },
            setLimit: { _, _ in
                box.setCalls += 1
                return 0
            },
            openMax: 10_240)

        let outcome = try XCTUnwrap(ProcessFileLimit.raiseIfNeeded(to: 4096, calls: calls))
        XCTAssertFalse(outcome.raised)
        XCTAssertEqual(outcome.previousSoft, 65_536)
        XCTAssertEqual(outcome.newSoft, 65_536)
        XCTAssertEqual(box.setCalls, 0)
    }

    func testFallsBackGracefullyWhenPlatformRejectsTargetWithEINVAL() throws {
        final class Box: @unchecked Sendable {
            var attempted: [UInt64] = []
        }
        let box = Box()
        let calls = ProcessFileLimit.Calls(
            getLimit: { (soft: 256, hard: ProcessFileLimit.unlimited) },
            setLimit: { soft, _ in
                box.attempted.append(soft)
                return soft <= 2048 ? 0 : EINVAL
            },
            openMax: 10_240)

        let outcome = try XCTUnwrap(ProcessFileLimit.raiseIfNeeded(to: 4096, calls: calls))
        XCTAssertTrue(outcome.raised)
        XCTAssertEqual(outcome.newSoft, 2048)
        XCTAssertNil(outcome.errorCode)
        XCTAssertEqual(box.attempted, [4096, 2048])
    }

    func testReturnsNilWhenGetLimitFails() {
        let calls = ProcessFileLimit.Calls(
            getLimit: { nil },
            setLimit: { _, _ in 0 })
        XCTAssertNil(ProcessFileLimit.raiseIfNeeded(calls: calls))
    }
}

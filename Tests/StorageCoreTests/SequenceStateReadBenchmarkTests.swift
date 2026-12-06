import Foundation
import XCTest

@testable import StorageCore

/// Design section 11, measurement 1: 512 reads of 8 KiB against one read of
/// 4 MiB on a device's own storage.
///
/// The measurement is off by default. It runs only when
/// `MINIRUN_SEQSTATE_READ_DIR` names a directory on the storage to measure,
/// and, because `xcodebuild test` does not pass the environment on, only
/// through a built bundle (AGENTS.md, "Env-gated arms"):
///
/// ```sh
/// xcodebuild build-for-testing -scheme minirun-Package -configuration Release \
///     -destination 'platform=macOS' -enableCodeCoverage NO ENABLE_TESTABILITY=YES
/// MINIRUN_SEQSTATE_READ_DIR=/path/on/internal/storage \
/// MINIRUN_SEQSTATE_READ_OUT=/path/to/result.json \
///   xcrun xctest -XCTest \
///     StorageCoreTests.SequenceStateReadBenchmarkTests/testSmallReadsAgainstOneLargeRead \
///     "$BUNDLE"
/// ```
///
/// | variable | meaning |
/// | --- | --- |
/// | `MINIRUN_SEQSTATE_READ_DIR` | where the file is written and reused. Unset skips |
/// | `MINIRUN_SEQSTATE_READ_FILE_BYTES` | file size, default 4 GiB |
/// | `MINIRUN_SEQSTATE_READ_ROUNDS` | rounds, default 8, alternating which read goes first |
/// | `MINIRUN_SEQSTATE_READ_QUEUE_DEPTH` | threads sharing the small reads, default 1 |
/// | `MINIRUN_SEQSTATE_READ_OUT` | where the result JSON is written; it is printed either way |
///
/// The file stays in the directory for the next run; delete it by hand.
final class SequenceStateReadBenchmarkTests: XCTestCase {
    func testPlanReadsOnlyUntouchedRegions() throws {
        let configuration = SequenceStateReadBenchmark.Configuration(
            directory: "/nonexistent", fileBytes: 256 << 20, rounds: 4)
        let plans = try SequenceStateReadBenchmark.plan(configuration)
        XCTAssertEqual(plans.count, 4)
        XCTAssertEqual(plans.map(\.smallFirst), [true, false, true, false])
        var slots = Set<UInt64>()
        let largeRegions = Set(plans.map(\.largeOffset))
        XCTAssertEqual(largeRegions.count, 4)
        for plan in plans {
            XCTAssertEqual(plan.smallOffsets.count, 512)
            XCTAssertEqual(plan.largeOffset % (4 << 20), 0)
            for offset in plan.smallOffsets {
                XCTAssertEqual(offset % 8_192, 0)
                XCTAssertLessThanOrEqual(offset + 8_192, 256 << 20)
                XCTAssertTrue(slots.insert(offset / (64 << 10)).inserted, "slot reused")
                XCTAssertFalse(largeRegions.contains(offset / (4 << 20) * (4 << 20)))
            }
        }
        XCTAssertEqual(try SequenceStateReadBenchmark.plan(configuration), plans)
        XCTAssertThrowsError(
            try SequenceStateReadBenchmark.plan(
                .init(directory: "/nonexistent", fileBytes: 16 << 20, rounds: 4)))
        XCTAssertThrowsError(
            try SequenceStateReadBenchmark.plan(
                .init(directory: "/nonexistent", smallReadBytes: 12_000)))
    }

    func testSmallReadsAgainstOneLargeRead() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let directory = environment["MINIRUN_SEQSTATE_READ_DIR"], !directory.isEmpty else {
            throw XCTSkip("MINIRUN_SEQSTATE_READ_DIR is not set")
        }
        var configuration = SequenceStateReadBenchmark.Configuration(directory: directory)
        if let value = environment["MINIRUN_SEQSTATE_READ_FILE_BYTES"] {
            configuration.fileBytes = try XCTUnwrap(UInt64(value), "FILE_BYTES")
        }
        if let value = environment["MINIRUN_SEQSTATE_READ_ROUNDS"] {
            configuration.rounds = try XCTUnwrap(Int(value), "ROUNDS")
        }
        if let value = environment["MINIRUN_SEQSTATE_READ_QUEUE_DEPTH"] {
            configuration.queueDepth = try XCTUnwrap(Int(value), "QUEUE_DEPTH")
        }
        let result = try SequenceStateReadBenchmark.run(configuration)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        let json = try encoder.encode(result)
        print(String(decoding: json, as: UTF8.self))
        if let out = environment["MINIRUN_SEQSTATE_READ_OUT"], !out.isEmpty {
            try json.write(to: URL(fileURLWithPath: out))
        }
        for round in result.rounds {
            XCTAssertEqual(round.smallBytesRead, UInt64(512 * 8_192))
            XCTAssertEqual(round.largeBytesRead, UInt64(4 << 20))
        }
    }
}

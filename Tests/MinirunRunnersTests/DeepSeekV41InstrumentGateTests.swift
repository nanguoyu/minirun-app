import Foundation
import XCTest

@testable import MinirunRunners

/// The V4.1 instruments are the measurement arms' and nobody else's
/// (``DeepSeekV41Instruments``): a runner the App can build reads none of the
/// variables, whatever the process was launched with, and a run that may read
/// them claims them as before.
final class DeepSeekV41InstrumentGateTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("v41-instrument-gate-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let root { try? FileManager.default.removeItem(at: root) }
    }

    /// Every variable the gate covers, each naming a directory under `root`.
    private func everyVariable() -> [String: String] {
        [
            DeepSeekV41IndexProbe.forceKey: root.appendingPathComponent("reference").path,
            DeepSeekV41IndexProbe.probeKey: root.appendingPathComponent("probe").path,
            DeepSeekV41IndexProbe.rowsKey: "1,2",
            DeepSeekV41IndexProbe.blocksKey: "20",
            DeepSeekV41TraceDump.environmentKey: root.appendingPathComponent("trace").path,
            DeepSeekV41TraceDump.passesKey: "1",
            DeepSeekV41LogitsDump.environmentKey: root.appendingPathComponent("logits").path,
            DeepSeekV41Instruments.dsparkTraceKey: root.appendingPathComponent("dspark.bin").path,
            "MINIRUN_V41_PROFILE": "forced",
        ]
    }

    func testTheGateCoversEveryInstrumentVariable() {
        XCTAssertEqual(
            Set(DeepSeekV41Instruments.environmentKeys), Set(everyVariable().keys))
    }

    /// The runners the public initializers build, which are the App's.
    func testTheAppsRunnersAllowNoInstrument() {
        let runners = [
            DeepSeekV41DecodeRunner(scale: .product),
            DeepSeekV41DecodeRunner(
                scale: .product,
                session: DeepSeekV41SessionOptions(
                    restoreFrom: root.appendingPathComponent("state"),
                    writeTo: root.appendingPathComponent("state"), firstTurnTokenCount: 3)),
            DeepSeekV41DecodeRunner(scale: .stated(minimumBudgetBytes: 1 << 30, maximumNewTokens: 8)),
        ]
        for runner in runners {
            XCTAssertFalse(runner.claimsEnvironmentInstruments)
            XCTAssertEqual(runner.instruments, .off)
            XCTAssertNil(runner.logitsDump)
        }
    }

    /// Off, every variable is ignored and nothing is written, even with the
    /// variables in the process's own environment.
    func testOffIgnoresEveryVariableInTheProcessEnvironment() throws {
        let variables = everyVariable()
        for (key, value) in variables { setenv(key, value, 1) }
        defer { for key in variables.keys { unsetenv(key) } }
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("reference"), withIntermediateDirectories: true)

        let gate = DeepSeekV41Instruments.off
        XCTAssertNil(gate.trace(metadata: [:]))
        XCTAssertNil(try gate.indexProbe())
        XCTAssertNil(gate.logitsDump())
        XCTAssertEqual(try gate.profileMode(), .off)
        XCTAssertNil(DeepSeekV41DecodeRunner(scale: .product).logitsDump)
        for name in ["probe", "trace", "logits"] {
            XCTAssertFalse(
                FileManager.default.fileExists(atPath: root.appendingPathComponent(name).path),
                "\(name) was written by a run that allows no instrument")
        }
    }

    /// An arm that allows them takes them from the environment it is given.
    func testAnArmThatAllowsThemClaimsThem() throws {
        var environment = everyVariable()
        environment[DeepSeekV41IndexProbe.forceKey] = nil
        let gate = DeepSeekV41Instruments.fromEnvironment
        XCTAssertNotNil(gate.logitsDump(environment: environment))
        XCTAssertEqual(try gate.profileMode(environment: environment), .forced)
        let probe = try XCTUnwrap(try gate.indexProbe(environment: environment))
        XCTAssertEqual(probe.rows, [1, 2])
        XCTAssertEqual(probe.blocks, [20])
        XCTAssertNil(probe.reference)
        // The trace is claimed once a process, as it always was; whichever test
        // claims it first gets it, so this one only asks that a claim names
        // the directory it was given.
        if let trace = gate.trace(metadata: [:], environment: environment) {
            XCTAssertEqual(trace.directory.path, environment[DeepSeekV41TraceDump.environmentKey])
        }
    }

    func testARecordWithNothingClaimedIsEmpty() {
        XCTAssertTrue(DeepSeekV41InstrumentRecord().isEmpty)
        var record = DeepSeekV41InstrumentRecord()
        record.forcedSelections = "/reference/trace"
        record.forcedRows = 10
        record.forcedRowsDiffering = 3
        XCTAssertFalse(record.isEmpty)
        XCTAssertEqual(
            record.summaryLine,
            "instruments: Top-K forced from /reference/trace (3 of 10 rows differed from the "
                + "computed one)")
    }
}

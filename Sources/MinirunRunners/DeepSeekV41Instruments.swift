import Foundation
import ModelAdapters

/// Whether a V4.1 run may take its measurement instruments from the process
/// environment.
///
/// The instruments are the arms' (`Tools/v41_flash/run_*_arm.sh`), and some
/// of them change what a run computes or write what it computed to disk:
///
/// | variable | instrument | effect |
/// | --- | --- | --- |
/// | `MINIRUN_V41_FORCE_SELECTIONS` | ``DeepSeekV41IndexProbe`` | replaces every selecting block's Top-K with a reference's: changes the output |
/// | `MINIRUN_V41_INDEX_PROBE` (`_ROWS`, `_BLOCKS`) | ``DeepSeekV41IndexProbe`` | writes the indexer's inputs and scores for chosen rows |
/// | `MINIRUN_V41_DUMP_TRACE` (`_PASSES`) | ``DeepSeekV41TraceDump`` | writes every block's hidden states, routing and selections |
/// | `MINIRUN_V41_DUMP_LOGITS` | ``DeepSeekV41LogitsDump`` | writes every position's logits |
/// | `MINIRUN_V41_DSPARK_TRACE` | ``DeepSeekV41DSparkTraceWriter`` | writes per-token `(tokenID, top-k experts, h.mean(dim=2))` for Stage 2B replay |
/// | `MINIRUN_V41_PROFILE` | ``DeepSeekV41DecodeProfile`` | timestamps each phase; `forced` also evaluates each phase's outputs before charging it |
///
/// A run reads none of them unless it was built with ``fromEnvironment``, which
/// only the internal initializers of ``DeepSeekV41DecodeRunner`` accept: the
/// stated-run and arm tests (`@testable import`) pass it, and the App, which
/// sees only the public initializers, cannot. So a person who launches the App
/// with any of these variables set changes nothing and has nothing written.
/// A run that does claim one says so in its record (``DeepSeekV41InstrumentRecord``).
enum DeepSeekV41Instruments: Equatable, Sendable {
    /// Every product run: no variable is read.
    case off
    /// A measurement arm: the variables above are read from the process
    /// environment and claimed as they always were.
    case fromEnvironment

    /// Opt-in environment key for binary DSpark offline-replay trace capture.
    static let dsparkTraceKey = "MINIRUN_V41_DSPARK_TRACE"

    /// Every variable the gate covers.
    static let environmentKeys: [String] = [
        DeepSeekV41IndexProbe.forceKey, DeepSeekV41IndexProbe.probeKey,
        DeepSeekV41IndexProbe.rowsKey, DeepSeekV41IndexProbe.blocksKey,
        DeepSeekV41TraceDump.environmentKey, DeepSeekV41TraceDump.passesKey,
        DeepSeekV41LogitsDump.environmentKey, dsparkTraceKey,
        DeepSeekV41ProfileMode.environmentKey,
    ]

    var claimsEnvironment: Bool { self == .fromEnvironment }

    /// The forward trace, or nil.
    func trace(
        metadata: [String: String],
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> DeepSeekV41TraceWriter? {
        guard claimsEnvironment else { return nil }
        return DeepSeekV41TraceDump.claim(metadata: metadata, environment: environment)
    }

    /// The indexer probe and the forced selections, or nil.
    func indexProbe(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> DeepSeekV41IndexProbe? {
        guard claimsEnvironment else { return nil }
        return try DeepSeekV41IndexProbe.claim(environment: environment)
    }

    /// The per-position logits sink, or nil.
    func logitsDump(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> DeepSeekV4LogitsDump? {
        guard claimsEnvironment else { return nil }
        return environment == ProcessInfo.processInfo.environment
            ? DeepSeekV41LogitsDump.shared : DeepSeekV41LogitsDump.make(environment: environment)
    }

    /// The pass profile's mode, `off` unless the arm asks.
    func profileMode(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> DeepSeekV41ProfileMode {
        guard claimsEnvironment else { return .off }
        return try DeepSeekV41ProfileMode.fromEnvironment(environment)
    }

    /// The binary DSpark offline-replay trace writer, or nil when unset or off.
    func dsparkTrace(
        config: DeepSeekV41Config,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> DeepSeekV41DSparkTraceWriter? {
        guard claimsEnvironment,
            let raw = environment[Self.dsparkTraceKey]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
            !raw.isEmpty
        else { return nil }
        return try DeepSeekV41DSparkTraceWriter(
            fileURL: URL(fileURLWithPath: raw), config: config)
    }
}

/// The instruments a run claimed, in its record. Absent from the record of a
/// run that claimed none, which is every product run.
struct DeepSeekV41InstrumentRecord: Codable, Sendable, Equatable {
    /// The trace directory and how many passes kept tensors.
    var trace: String?
    var tracePasses: Int?
    /// The indexer probe's directory, rows and blocks.
    var indexProbe: String?
    var indexProbeRows: [Int]?
    var indexProbeBlocks: [Int]?
    /// The reference trace whose selections replaced the computed ones, and
    /// how many rows were replaced and how many of them differed.
    var forcedSelections: String?
    var forcedRows: Int?
    var forcedRowsDiffering: Int?
    /// The logits dump's directory.
    var logitsDump: String?
    /// The binary DSpark offline-replay trace path.
    var dsparkTrace: String?
    /// The pass profile's mode when it was not `off`.
    var profile: String?

    var isEmpty: Bool {
        trace == nil && indexProbe == nil && forcedSelections == nil && logitsDump == nil
            && dsparkTrace == nil && profile == nil
    }

    /// One line for the record's summary.
    var summaryLine: String {
        var parts: [String] = []
        if let forcedSelections {
            parts.append(
                "Top-K forced from \(forcedSelections) (\(forcedRowsDiffering ?? 0) of "
                    + "\(forcedRows ?? 0) rows differed from the computed one)")
        }
        if let indexProbe { parts.append("index probe to \(indexProbe)") }
        if let trace { parts.append("trace to \(trace)") }
        if let logitsDump { parts.append("logits to \(logitsDump)") }
        if let dsparkTrace { parts.append("dspark trace to \(dsparkTrace)") }
        if let profile { parts.append("profile \(profile)") }
        return "instruments: " + parts.joined(separator: "; ")
    }
}

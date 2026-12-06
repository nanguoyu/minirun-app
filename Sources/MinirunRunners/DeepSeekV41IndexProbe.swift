import Foundation
import MLX
import ModelAdapters

/// The V4.1 arm's indexer instruments, behind environment variables like
/// ``DeepSeekV41TraceDump``; nothing in the product sets them.
///
/// - `MINIRUN_V41_INDEX_PROBE=<dir>` records, for every selecting block in
///   `MINIRUN_V41_INDEX_PROBE_BLOCKS` (default all) and every absolute
///   position in `MINIRUN_V41_INDEX_PROBE_ROWS`, what the indexer read and
///   computed for that row: `x`, `qr`, the FP4 queries, the scaled head weights,
///   the per-head scores, the score row the Top-K was taken from, the
///   candidate mask, and the selection; and once per block and pass the index
///   keys it scored. Raw little-endian float32 beside `meta.json`, in
///   `<dir>/pass-<ppp>/b<bb>-p<position>/` and `<dir>/pass-<ppp>/b<bb>-keys.f32`.
///   `Tools/v41_flash/index_probe.py` writes the reference's in the same layout.
/// - `MINIRUN_V41_FORCE_SELECTIONS=<reference trace dir>` hands every
///   selecting block the reference's own Top-K for that pass (its
///   `pass-<ppp>/index.json`), offsets translated, so the run's logits differ
///   from the reference's only by what the selections do not decide. The
///   reference's pass is the one whose `start_position` is the pass's.
///
/// Only the first generation in the process is instrumented, as with the trace.
final class DeepSeekV41IndexProbe: DeepSeekV41IndexObserver {
    static let probeKey = "MINIRUN_V41_INDEX_PROBE"
    static let blocksKey = "MINIRUN_V41_INDEX_PROBE_BLOCKS"
    static let rowsKey = "MINIRUN_V41_INDEX_PROBE_ROWS"
    static let forceKey = "MINIRUN_V41_FORCE_SELECTIONS"

    private static let lock = NSLock()
    nonisolated(unsafe) private static var claimed = false

    let directory: URL?
    let blocks: Set<Int>?
    let rows: Set<Int>
    let reference: URL?
    private var passIndex = -1
    private var lastStart = -1
    private var referencePasses: [Int: String] = [:]
    private var referenceIndex: (pass: String, blocks: [String: Any])?
    /// Rows whose forced Top-K differed from the computed one, and rows forced.
    private(set) var forcedRowsDiffering = 0
    private(set) var forcedRows = 0

    static func claim(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> DeepSeekV41IndexProbe? {
        func value(_ key: String) -> String? {
            environment[key].map { $0.trimmingCharacters(in: .whitespaces) }
                .flatMap { $0.isEmpty ? nil : $0 }
        }
        let probe = value(probeKey)
        let force = value(forceKey)
        guard probe != nil || force != nil else { return nil }
        lock.lock()
        defer { lock.unlock() }
        guard !claimed else { return nil }
        claimed = true
        func integers(_ key: String) throws -> [Int]? {
            guard let raw = value(key) else { return nil }
            return try raw.split(separator: ",").map {
                guard let number = Int($0.trimmingCharacters(in: .whitespaces)) else {
                    throw DeepSeekV41Error.configuration("\(key)=\(raw) is not a list of integers")
                }
                return number
            }
        }
        return try DeepSeekV41IndexProbe(
            directory: probe.map { URL(fileURLWithPath: $0, isDirectory: true) },
            blocks: try integers(blocksKey).map(Set.init),
            rows: Set(try integers(rowsKey) ?? []),
            reference: force.map { URL(fileURLWithPath: $0, isDirectory: true) })
    }

    init(directory: URL?, blocks: Set<Int>?, rows: Set<Int>, reference: URL?) throws {
        self.directory = directory
        self.blocks = blocks
        self.rows = rows
        self.reference = reference
        if let directory {
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
        }
        if let reference {
            // Every reference pass by its start position.
            let names = try FileManager.default.contentsOfDirectory(atPath: reference.path)
                .filter { $0.hasPrefix("pass-") }
            for name in names {
                let data = try Data(
                    contentsOf: reference.appendingPathComponent(name)
                        .appendingPathComponent("pass.json"))
                guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                    let start = object["start_position"] as? Int
                else {
                    throw DeepSeekV41Error.configuration("\(name)/pass.json has no start_position")
                }
                referencePasses[start] = name
            }
        }
    }

    /// A new pass starts with a new start position; every selecting block of a
    /// pass shares one.
    private func pass(for start: Int) -> Int {
        if start != lastStart {
            passIndex += 1
            lastStart = start
        }
        return passIndex
    }

    func observe(_ o: DeepSeekV41IndexObservation) throws {
        let pass = pass(for: o.startPosition)
        guard let directory, blocks?.contains(o.block) ?? true else { return }
        let wanted = (0..<o.tokens).filter { rows.contains(o.startPosition + $0) }
        guard !wanted.isEmpty else { return }
        let passDirectory = directory.appendingPathComponent(
            DeepSeekV41TraceWriter.passName(pass), isDirectory: true)
        try FileManager.default.createDirectory(
            at: passDirectory, withIntermediateDirectories: true)
        try Self.write(
            o.keys, to: passDirectory.appendingPathComponent(
                String(format: "b%02d-keys.f32", o.block)))
        let index = MLXArray(wanted.map { Int32($0) })
        let parts = try DeepSeekV41Indexer.scoreParts(
            hidden: o.hidden.take(index, axis: 0), queries: o.queries.take(index, axis: 0),
            indexKeys: o.keys, weightsProjection: o.weightsProjection,
            headDimension: o.headDimension)
        for (slot, token) in wanted.enumerated() {
            let position = o.startPosition + token
            let rowDirectory = passDirectory.appendingPathComponent(
                String(format: "b%02d-p%d", o.block, position), isDirectory: true)
            try FileManager.default.createDirectory(
                at: rowDirectory, withIntermediateDirectories: true)
            try Self.write(o.hidden[token], to: rowDirectory.appendingPathComponent("x.f32"))
            try Self.write(
                o.queryLatent[token], to: rowDirectory.appendingPathComponent("qr.f32"))
            try Self.write(o.queries[token], to: rowDirectory.appendingPathComponent("q.f32"))
            try Self.write(
                parts.headWeights[slot], to: rowDirectory.appendingPathComponent("weights.f32"))
            try Self.write(
                parts.perHead[slot], to: rowDirectory.appendingPathComponent("per-head.f32"))
            try Self.write(
                parts.scores[slot], to: rowDirectory.appendingPathComponent("score-raw.f32"))
            try DeepSeekV41TraceWriter.rawBytes(o.scoreRows[token])
                .write(to: rowDirectory.appendingPathComponent("score.f32"))
            var meta: [String: Any] = [
                "producer": "minirun-swift-mlx", "block": o.block, "position": position,
                "pass": pass, "start_position": o.startPosition, "row": token,
                "compress_ratio": o.compressionRatio, "offset": o.offset,
                "keys": o.keys.shape[0], "heads": o.queries.shape[1],
                "head_dim": o.queries.shape[2],
                "dtypes": [
                    "x": "\(o.hidden.dtype)", "qr": "\(o.queryLatent.dtype)",
                    "q": "\(o.queries.dtype)", "keys": "\(o.keys.dtype)",
                ],
                "selection": o.selection[token],
            ]
            if let mask = o.candidateMask {
                meta["candidates"] = mask[token].indices.filter { mask[token][$0] }
            }
            let data = try JSONSerialization.data(
                withJSONObject: meta, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: rowDirectory.appendingPathComponent("meta.json"))
        }
    }

    func selection(
        block: Int, startPosition: Int, tokens: Int, offset: Int, computed: [[Int]]
    ) throws -> [[Int]]? {
        guard let reference else { return nil }
        guard let name = referencePasses[startPosition] else {
            throw DeepSeekV41Error.configuration(
                "\(Self.forceKey): the reference has no pass starting at \(startPosition)")
        }
        if referenceIndex?.pass != name {
            if referenceIndex != nil {
                print(
                    "[v41-index-probe] forced selections: \(forcedRowsDiffering) of "
                        + "\(forcedRows) rows so far differ from the computed Top-K")
            }
            let data = try Data(
                contentsOf: reference.appendingPathComponent(name)
                    .appendingPathComponent("index.json"))
            guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                let blocks = object["blocks"] as? [String: Any]
            else { throw DeepSeekV41Error.configuration("\(name)/index.json has no blocks") }
            referenceIndex = (name, blocks)
        }
        guard let record = referenceIndex?.blocks[String(block)] as? [String: Any],
            let referenceOffset = record["offset"] as? Int,
            let indices = record["indices"] as? [[Int]]
        else {
            throw DeepSeekV41Error.configuration(
                "\(Self.forceKey): \(name) has no selection of block \(block)")
        }
        guard indices.count == tokens else {
            throw DeepSeekV41Error.configuration(
                "\(Self.forceKey): \(name) block \(block) has \(indices.count) rows for a "
                    + "pass of \(tokens)")
        }
        let replaced = indices.map { row in
            row.map { $0 < 0 ? -1 : $0 - referenceOffset + offset }
        }
        for (mine, theirs) in zip(computed, replaced) {
            forcedRows += 1
            if Set(mine) != Set(theirs) { forcedRowsDiffering += 1 }
        }
        return replaced
    }

    private static func write(_ array: MLXArray, to url: URL) throws {
        try DeepSeekV41TraceWriter.rawBytes(array.asType(.float32).asArray(Float.self))
            .write(to: url)
    }
}

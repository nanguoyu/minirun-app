import Darwin
import Foundation
import MLX
import MinirunKit
import ModelAdapters
import StorageCore
import XCTest

@testable import MinirunRunners

/// Offline `~10.6 GB` M1 Max `DSpark` replay arm (`MINIRUN_V41_SESSION_ARM=dspark-replay`)
/// and direct trace replay (`MINIRUN_V41_DSPARK_REPLAY_TRACE` + `MINIRUN_V41_MODEL_DIR`
/// or `MINIRUN_V41_PRODUCT_ARTIFACT`).
///
/// Ordinary test runs skip before touching storage or memory. When armed on M1 Max:
/// 1. If `MINIRUN_V41_DSPARK_REPLAY_TRACE` is already set, directly replays that
///    trace against ONLY `global00` + `mtp00..02` (`~9.3 GB` resident).
/// 2. Otherwise, captures a `15 GB` decode trace via `MINIRUN_V41_DSPARK_TRACE`
///    into `$OUT/dspark-trace.bin`, cleanly shuts down the backbone runner and
///    reclaims caches, loads ONLY `global00` + `mtp00..02` (`~9.3 GB`, strictly
///    inside `15 GB`), and runs the offline `DeepSeekV41NativeDSpark` replay,
///    writing `$OUT/dspark-replay.json` and printing `[v41-dspark-replay]` summary
///    lines with `alpha_1..alpha_5`, `E[a]`, M1 Max `DSpark` `ms/draft`, and true
///    `E(K)` expert-union + simulated SLRU miss union at `W = 11` and `W = 36`.
final class DeepSeekV41DSparkReplayArmTests: XCTestCase {

    struct ReplaySummary: Codable, Equatable {
        let tracePath: String
        let totalRecords: Int
        let prefillSeedRecords: Int
        let draftStepsEvaluated: Int
        let blockSize: Int
        let alphas: [Double]
        let expectedAcceptedK4: Double
        let expectedAcceptedK5: Double
        let expectedAcceptedK6: Double
        let draftMsMedian: Double
        let draftMsMean: Double
        let draftMsMin: Double
        let draftMsMax: Double
        let draftMsSpread: Double
        let meanConfidenceAccepted: Double?
        let meanConfidenceRejected: Double?
        let dsparkChargedBytes: UInt64
        let dsparkGrossBytes: UInt64
        /// Mean distinct routed experts per layer across `K` consecutive decode tokens (`K = 1...6`).
        let expertUnionByK: [String: Double]
        /// Simulated SLRU misses per decode step & per token at `W = 11` and `W = 36` for `K = 1...6`.
        let slruMissesPerPassW11: [String: Double]
        let slruMissesPerPassW36: [String: Double]
        let slruMissUnionRatioW11: [String: Double]
        let slruMissUnionRatioW36: [String: Double]
    }

    func testCaptureAndOfflineDSparkReplay() async throws {
        #if !arch(arm64)
            throw XCTSkip("the V4.1 MLX runtime requires Apple silicon")
        #else
            let env = ProcessInfo.processInfo.environment
            let explicitTrace = env["MINIRUN_V41_DSPARK_REPLAY_TRACE"]?
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let explicitModelDir = env["MINIRUN_V41_MODEL_DIR"]?
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let hasExplicitReplay = (explicitTrace?.isEmpty == false)
            let isProductGate = env["MINIRUN_V41_PRODUCT_GATE"] == "1"

            guard hasExplicitReplay || isProductGate else {
                throw XCTSkip(
                    "set MINIRUN_V41_DSPARK_REPLAY_TRACE + MINIRUN_V41_MODEL_DIR "
                        + "or MINIRUN_V41_PRODUCT_GATE=1 to run the DSpark replay arm")
            }

            let outDir: URL
            if let rawOut = env["MINIRUN_V41_PRODUCT_OUT"], !rawOut.isEmpty {
                outDir = URL(fileURLWithPath: rawOut, isDirectory: true)
            } else {
                outDir = FileManager.default.temporaryDirectory
                    .appendingPathComponent("v41-dspark-replay-\(UUID().uuidString)", isDirectory: true)
            }
            try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

            let traceURL: URL
            let standaloneLoader: () throws -> DeepSeekV41ModelArtifact.StandaloneDSparkBundle

            if hasExplicitReplay, let tracePath = explicitTrace,
                let modelDir = explicitModelDir, !modelDir.isEmpty
            {
                traceURL = URL(fileURLWithPath: tracePath)
                let root = URL(fileURLWithPath: modelDir, isDirectory: true)
                let mapsClean = CleanFileMapping.isInternalNonRemovableStorage(root)
                standaloneLoader = {
                    let indexData = try Data(contentsOf: root.appendingPathComponent("index.json"))
                    let index = try DeepSeekV41ArtifactIndex(json: indexData)
                    let hfData = try Data(contentsOf: root.appendingPathComponent(index.configurationFile))
                    let infData = try Data(contentsOf: root.appendingPathComponent(index.argumentsFile))
                    let config = try DeepSeekV41Config(inferenceJSON: infData, huggingFaceJSON: hfData)
                    let access = ModelFileAccess { relPath in
                        let path = root.appendingPathComponent(relPath).path
                        let fd = Darwin.open(path, O_RDONLY)
                        guard fd >= 0 else {
                            throw DeepSeekV41Error.artifact("cannot open \(path): errno \(errno)")
                        }
                        return fd
                    }
                    return try DeepSeekV41ModelArtifact.loadStandaloneDSpark(
                        config: config, indexData: indexData, fileAccess: access,
                        verifiesTileDigests: false, mapsCleanDenseWeights: mapsClean,
                        loadManifest: { unitID in
                            try Data(
                                contentsOf: root.appendingPathComponent(unitID)
                                    .appendingPathComponent("manifest.json"))
                        })
                }
            } else {
                let configuration = try DeepSeekV41ProductGateConfiguration.load()
                let verified = try await DeepSeekV41GateArtifact.verify(
                    configuration, label: "v41-dspark-replay")
                let authority = verified.authority

                if hasExplicitReplay, let tracePath = explicitTrace {
                    traceURL = URL(fileURLWithPath: tracePath)
                } else {
                    traceURL = outDir.appendingPathComponent("dspark-trace.bin")
                    try? FileManager.default.removeItem(at: traceURL)
                    let vocabulary = verified.vocabulary
                    let promptIDs = try DeepSeekV41NoThinkingChatPrompt(
                        messages: [.init(role: .user, content: configuration.prompt)]
                    ).encode(using: vocabulary)
                    print(
                        "[v41-dspark-replay] capturing trace to \(traceURL.path) "
                            + "(prompt=\(promptIDs.count) toks, new=\(configuration.newTokenCount))")
                    setenv(DeepSeekV41Instruments.dsparkTraceKey, traceURL.path, 1)
                    defer { unsetenv(DeepSeekV41Instruments.dsparkTraceKey) }

                    let runner = DeepSeekV41DecodeRunner(
                        scale: configuration.runnerScale, session: nil,
                        prefillsFirstBlockInOnePass: false, instruments: .fromEnvironment)
                    let request = RunRequest(
                        model: .deepseekV41Flash,
                        artifact: ArtifactReference(
                            root: configuration.artifactRoot, runtimeAuthority: authority),
                        prompt: .tokenIDs(promptIDs),
                        memoryBudgetBytes: configuration.memoryBudgetBytes,
                        maximumNewTokens: configuration.newTokenCount,
                        workingDirectory: outDir)
                    let session = try runner.start(request)
                    var finished: RunSummary?
                    for try await event in session.events {
                        switch event {
                        case .finished(let summary): finished = summary
                        case .cancelled: XCTFail("DSpark trace capture run was cancelled")
                        case .log(let line): print("[v41-dspark-replay] \(line)")
                        default: break
                        }
                    }
                    let captureSummary = try XCTUnwrap(finished)
                    print(
                        "[v41-dspark-replay] capture complete: \(captureSummary.tokenIDs.count) tokens, "
                            + "peak=\(ByteSize.format(captureSummary.peakFootprintBytes))")
                    MLX.Memory.clearCache()
                    _ = malloc_zone_pressure_relief(nil, 0)
                }

                let artifactRoot = configuration.artifactRoot
                let mapsClean = CleanFileMapping.isInternalNonRemovableStorage(artifactRoot)
                standaloneLoader = {
                    let indexData = try authority.openFile("index.json").readAll(maximumBytes: 8 << 20)
                    let index = try DeepSeekV41ArtifactIndex(json: indexData)
                    let hfData = try authority.openFile(index.configurationFile).readAll(maximumBytes: 1 << 20)
                    let infData = try authority.openFile(index.argumentsFile).readAll(maximumBytes: 1 << 20)
                    let config = try DeepSeekV41Config(inferenceJSON: infData, huggingFaceJSON: hfData)
                    let access = ModelFileAccess(identityAssurance: .rootedDescriptorIdentity) { relPath in
                        try authority.openFileDescriptor(relPath)
                    }
                    return try DeepSeekV41ModelArtifact.loadStandaloneDSpark(
                        config: config, indexData: indexData, fileAccess: access,
                        verifiesTileDigests: false, mapsCleanDenseWeights: mapsClean,
                        loadManifest: { unitID in
                            try authority.openFile("\(unitID)/manifest.json").readAll(
                                maximumBytes: 8 << 20)
                        })
                }
            }

            let (header, records) = try DeepSeekV41DSparkTraceWriter.read(from: traceURL)
            XCTAssertGreaterThanOrEqual(records.count, 4, "trace must contain at least 4 records")

            let bundle = try standaloneLoader()
            defer { bundle.release() }
            let dspark = try DeepSeekV41NativeDSpark(
                config: bundle.config, weights: bundle.weights)

            let summary = try Self.evaluateOfflineReplay(
                dspark: dspark, header: header, records: records, tracePath: traceURL.path,
                chargedBytes: bundle.chargedBytes, grossBytes: bundle.grossBytes)

            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let jsonData = try encoder.encode(summary)
            let jsonURL = outDir.appendingPathComponent("dspark-replay.json")
            try jsonData.write(to: jsonURL)

            let alphaStr = summary.alphas.enumerated().map {
                String(format: "a%d=%.3f", $0.offset + 1, $0.element)
            }.joined(separator: " ")
            print(
                String(
                    format: "[v41-dspark-replay] steps=%d %@ E[a](K4/K5/K6)=%.3f/%.3f/%.3f ms/draft=%.2f (±%.2f) charged=%@ gross=%@",
                    summary.draftStepsEvaluated, alphaStr,
                    summary.expectedAcceptedK4, summary.expectedAcceptedK5, summary.expectedAcceptedK6,
                    summary.draftMsMedian, summary.draftMsSpread / 2.0,
                    ByteSize.format(summary.dsparkChargedBytes),
                    ByteSize.format(summary.dsparkGrossBytes)))
            let ekStr = (1...6).compactMap { k in
                summary.expertUnionByK["\(k)"].map { String(format: "E(%d)=%.2f", k, $0) }
            }.joined(separator: " ")
            let w11Str = (1...6).compactMap { k in
                summary.slruMissUnionRatioW11["\(k)"].map { String(format: "K%d=%.2fx", k, $0) }
            }.joined(separator: " ")
            let w36Str = (1...6).compactMap { k in
                summary.slruMissUnionRatioW36["\(k)"].map { String(format: "K%d=%.2fx", k, $0) }
            }.joined(separator: " ")
            print("[v41-dspark-replay] \(ekStr) | SLRU-W11-missRatio: \(w11Str) | SLRU-W36-missRatio: \(w36Str)")
        #endif
    }

    // MARK: - Offline Replay & Expert-Union / SLRU Analysis (also unit-tested on MacBook)

    static func evaluateOfflineReplay(
        dspark: DeepSeekV41NativeDSpark,
        header: DeepSeekV41DSparkTraceWriter.Header,
        records: [DeepSeekV41DSparkTraceWriter.Record],
        tracePath: String,
        chargedBytes: UInt64,
        grossBytes: UInt64
    ) throws -> ReplaySummary {
        dspark.resetWindowKV()
        let blockSize = dspark.blockSize

        // Partition leading prefill records (`greedyTokenID == -1`) from decode-emitting records.
        let firstEmitIdx = records.firstIndex { $0.greedyTokenID >= 0 } ?? 0
        if firstEmitIdx > 0 {
            let prefillMains = records[0..<firstEmitIdx].map { rec in
                rec.targetHiddenMeansBF16.flatMap { $0 }
            }
            try dspark.seedPrefill(
                mainHiddensBF16: prefillMains,
                startPosition: records[0].position)
        }

        // Warmup 1 draft step on snapshot and restore so lazy pipeline compilation is excluded.
        if firstEmitIdx < records.count {
            let snap = dspark.snapshotWindowKV()
            let rec = records[firstEmitIdx]
            _ = try dspark.draft(
                inputTokenID: rec.greedyTokenID,
                committedMainHiddens: [(rec.position, rec.targetHiddenMeansBF16.flatMap { $0 })])
            dspark.restoreWindowKV(snap)
        }

        var prefixAcceptCounts = [Int](repeating: 0, count: blockSize)
        var evaluatedCounts = [Int](repeating: 0, count: blockSize)
        var draftTimesMs = [Double]()
        var acceptedConfs = [Double]()
        var rejectedConfs = [Double]()
        var stepsEvaluated = 0

        for idx in firstEmitIdx..<records.count {
            let rec = records[idx]
            guard rec.greedyTokenID >= 0 else { continue }
            let flatMain = rec.targetHiddenMeansBF16.flatMap { $0 }

            let t0 = MonotonicClock.now()
            let res = try dspark.draft(
                inputTokenID: rec.greedyTokenID,
                committedMainHiddens: [(rec.position, flatMain)])
            let ms = MonotonicClock.seconds(since: t0) * 1e3
            draftTimesMs.append(ms)

            // Ground-truth future tokens predicted after `rec.greedyTokenID`:
            // `records[idx + 1]` consumed `rec.greedyTokenID` and emitted `truth_0 = records[idx + 1].greedyTokenID`, etc.
            let availableTruth = Swift.min(blockSize, Swift.max(0, records.count - 1 - idx))
            if availableTruth > 0 {
                stepsEvaluated += 1
                var prefixStillMatching = true
                for j in 0..<availableTruth {
                    evaluatedCounts[j] += 1
                    let truth = records[idx + 1 + j].greedyTokenID
                    let matches = (res.drafts[j] == truth)
                    if prefixStillMatching && matches {
                        prefixAcceptCounts[j] += 1
                        acceptedConfs.append(Double(res.confidence[j]))
                    } else {
                        if prefixStillMatching {
                            rejectedConfs.append(Double(res.confidence[j]))
                        }
                        prefixStillMatching = false
                    }
                }
            }
        }

        let alphas = (0..<blockSize).map { j -> Double in
            evaluatedCounts[j] > 0 ? Double(prefixAcceptCounts[j]) / Double(evaluatedCounts[j]) : 0.0
        }
        func expectedAccepted(maxDrafts d: Int) -> Double {
            1.0 + alphas.prefix(Swift.min(d, alphas.count)).reduce(0.0, +)
        }

        let sortedMs = draftTimesMs.sorted()
        let medMs = sortedMs.isEmpty ? 0.0 : sortedMs[sortedMs.count / 2]
        let meanMs = draftTimesMs.isEmpty
            ? 0.0 : draftTimesMs.reduce(0.0, +) / Double(draftTimesMs.count)
        let minMs = sortedMs.first ?? 0.0
        let maxMs = sortedMs.last ?? 0.0

        // Decode records for E(K) expert-union and SLRU simulation.
        let decodeRecords = Array(records[firstEmitIdx...])
        let (ekByK, w11Pass, w11Ratio, w36Pass, w36Ratio) = analyzeExpertUnionAndSLRU(
            records: decodeRecords, layerCount: header.layerCount)

        return ReplaySummary(
            tracePath: tracePath,
            totalRecords: records.count,
            prefillSeedRecords: firstEmitIdx,
            draftStepsEvaluated: stepsEvaluated,
            blockSize: blockSize,
            alphas: alphas,
            expectedAcceptedK4: expectedAccepted(maxDrafts: 3),
            expectedAcceptedK5: expectedAccepted(maxDrafts: 4),
            expectedAcceptedK6: expectedAccepted(maxDrafts: 5),
            draftMsMedian: medMs,
            draftMsMean: meanMs,
            draftMsMin: minMs,
            draftMsMax: maxMs,
            draftMsSpread: maxMs - minMs,
            meanConfidenceAccepted: acceptedConfs.isEmpty
                ? nil : acceptedConfs.reduce(0, +) / Double(acceptedConfs.count),
            meanConfidenceRejected: rejectedConfs.isEmpty
                ? nil : rejectedConfs.reduce(0, +) / Double(rejectedConfs.count),
            dsparkChargedBytes: chargedBytes,
            dsparkGrossBytes: grossBytes,
            expertUnionByK: ekByK,
            slruMissesPerPassW11: w11Pass,
            slruMissesPerPassW36: w36Pass,
            slruMissUnionRatioW11: w11Ratio,
            slruMissUnionRatioW36: w36Ratio)
    }

    /// Computes true `E(K)` distinct routed-expert union per layer and simulates
    /// per-layer 2-segment SLRU miss union at `W = 11` and `W = 36` for `K = 1...6`.
    static func analyzeExpertUnionAndSLRU(
        records: [DeepSeekV41DSparkTraceWriter.Record],
        layerCount: Int
    ) -> (
        ekByK: [String: Double],
        w11PerPass: [String: Double],
        w11Ratio: [String: Double],
        w36PerPass: [String: Double],
        w36Ratio: [String: Double]
    ) {
        var ekByK = [String: Double]()
        var w11PerPass = [String: Double]()
        var w11Ratio = [String: Double]()
        var w36PerPass = [String: Double]()
        var w36Ratio = [String: Double]()
        guard !records.isEmpty, layerCount > 0 else {
            return (ekByK, w11PerPass, w11Ratio, w36PerPass, w36Ratio)
        }

        // Faithful per-layer SLRU simulator matching `ExpertSlabPool`'s protected/probationary split.
        struct PerLayerSLRU {
            let capacity: Int
            let protectedCap: Int
            var probationary: [UInt16] = [] // MRU at end
            var protectedSeg: [UInt16] = [] // MRU at end

            init(capacity: Int) {
                self.capacity = Swift.max(1, capacity)
                self.protectedCap = Swift.max(0, (capacity * 2) / 3)
            }

            mutating func accessBatch(_ experts: [UInt16]) -> Int {
                var misses = 0
                for e in experts {
                    if let idx = protectedSeg.firstIndex(of: e) {
                        protectedSeg.remove(at: idx)
                        protectedSeg.append(e)
                    } else if let idx = probationary.firstIndex(of: e) {
                        probationary.remove(at: idx)
                        if protectedCap > 0 {
                            if protectedSeg.count >= protectedCap {
                                let demoted = protectedSeg.removeFirst()
                                probationary.append(demoted)
                            }
                            protectedSeg.append(e)
                        } else {
                            probationary.append(e)
                        }
                    } else {
                        misses += 1
                        while probationary.count + protectedSeg.count >= capacity {
                            if !probationary.isEmpty {
                                probationary.removeFirst()
                            } else if !protectedSeg.isEmpty {
                                protectedSeg.removeFirst()
                            } else {
                                break
                            }
                        }
                        probationary.append(e)
                    }
                }
                return misses
            }
        }

        var baselineW11 = 0.0
        var baselineW36 = 0.0

        for k in 1...6 {
            var unionSum = 0
            var unionSamples = 0
            var sim11 = (0..<layerCount).map { _ in PerLayerSLRU(capacity: 11) }
            var sim36 = (0..<layerCount).map { _ in PerLayerSLRU(capacity: 36) }
            var misses11 = 0
            var misses36 = 0
            var passes = 0

            var idx = 0
            while idx + k <= records.count {
                passes += 1
                for layer in 0..<layerCount {
                    var distinct = Set<UInt16>()
                    for offset in 0..<k {
                        for e in records[idx + offset].routedExperts[layer] {
                            distinct.insert(e)
                        }
                    }
                    unionSum += distinct.count
                    unionSamples += 1
                    let sorted = distinct.sorted()
                    misses11 += sim11[layer].accessBatch(sorted)
                    misses36 += sim36[layer].accessBatch(sorted)
                }
                idx += k
            }
            if unionSamples > 0 {
                ekByK["\(k)"] = Double(unionSum) / Double(unionSamples)
            }
            if passes > 0 {
                let m11 = Double(misses11) / Double(passes)
                let m36 = Double(misses36) / Double(passes)
                w11PerPass["\(k)"] = m11
                w36PerPass["\(k)"] = m36
                if k == 1 {
                    baselineW11 = m11
                    baselineW36 = m36
                }
                w11Ratio["\(k)"] = baselineW11 > 0 ? m11 / baselineW11 : 0.0
                w36Ratio["\(k)"] = baselineW36 > 0 ? m36 / baselineW36 : 0.0
            }
        }

        return (ekByK, w11PerPass, w11Ratio, w36PerPass, w36Ratio)
    }

    func testExpertUnionAndSLRUAnalyzerSanity() {
        // Synthetic 2-layer, 6-expert/tok trace where consecutive tokens share 3 of 6 experts.
        var records = [DeepSeekV41DSparkTraceWriter.Record]()
        for step in 0..<12 {
            let base = UInt16(step % 4)
            let layer0: [UInt16] = [0, 1, 2, 10 + base, 20 + base, 30 + base]
            let layer1: [UInt16] = [0, 1, 2, 10 + base, 20 + base, 30 + base]
            records.append(
                DeepSeekV41DSparkTraceWriter.Record(
                    position: step, tokenID: step, greedyTokenID: step + 1,
                    routedExperts: [layer0, layer1],
                    targetHiddenMeansBF16: []))
        }
        let result = Self.analyzeExpertUnionAndSLRU(records: records, layerCount: 2)
        XCTAssertEqual(result.ekByK["1"]!, 6.0, accuracy: 1e-6)
        XCTAssertEqual(result.ekByK["2"]!, 9.0, accuracy: 1e-6)
        XCTAssertEqual(result.ekByK["4"]!, 15.0, accuracy: 1e-6)
        XCTAssertEqual(result.w11Ratio["1"]!, 1.0, accuracy: 1e-6)
        XCTAssertEqual(result.w36Ratio["1"]!, 1.0, accuracy: 1e-6)
        XCTAssertGreaterThan(result.w11PerPass["2"]!, 0.0)
    }
}

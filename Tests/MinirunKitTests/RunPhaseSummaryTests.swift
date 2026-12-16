import XCTest

@testable import MinirunKit

/// The product-facing decomposition: its arithmetic, its aggregate, and the two
/// things it promises about records — that an older one still decodes, and that
/// a term this build has never heard of survives a round trip and still reaches
/// a screen.
final class RunPhaseSummaryTests: XCTestCase {

    private func summary(
        kind: RunPassKind = .decode, index: Int? = 1, seconds: Double = 10,
        terms: [RunPhaseTerm]
    ) -> RunPhaseSummary {
        RunPhaseSummary(
            passKind: kind, passIndex: index, passSeconds: seconds, terms: terms)
    }

    // MARK: The identity

    func testTheResidualIsThePassMinusTheTermsInsideIt() {
        let split = summary(
            terms: [
                RunPhaseTerm(name: RunPhaseTermName.expertIOWait, seconds: 6, count: 48),
                RunPhaseTerm(name: RunPhaseTermName.expertGatherCompute, seconds: 2),
            ])

        XCTAssertEqual(split.attributedSeconds, 8, accuracy: 1e-9)
        XCTAssertEqual(split.unattributedSeconds, 2, accuracy: 1e-9)
        XCTAssertTrue(split.isBalanced)
        XCTAssertEqual(split.fraction(of: 6) ?? 0, 0.6, accuracy: 1e-9)
        XCTAssertEqual(split.seconds(of: RunPhaseTermName.expertIOWait), 6)
        XCTAssertNil(split.seconds(of: "neverMeasured"))
    }

    /// A term measured beside the pass overlaps it by construction — a
    /// background stager reads while the loop computes — so summing it into the
    /// identity would make the parts exceed the whole.
    func testTermsBesideThePassAreReportedButNeverSummedIntoIt() {
        let split = summary(
            terms: [
                RunPhaseTerm(name: RunPhaseTermName.deterministicRead, seconds: 1),
                RunPhaseTerm(
                    name: RunPhaseTermName.stagedRead, seconds: 40, isInsidePass: false),
                RunPhaseTerm(
                    name: RunPhaseTermName.layerTotal, seconds: 9, count: 93,
                    isInsidePass: false),
            ])

        XCTAssertEqual(split.attributedSeconds, 1, accuracy: 1e-9)
        XCTAssertEqual(split.unattributedSeconds, 9, accuracy: 1e-9)
        XCTAssertTrue(split.isBalanced, "40 s of overlapped staging is not 40 s of the pass")
        XCTAssertEqual(split.insideTerms.map(\.name), [RunPhaseTermName.deterministicRead])
        XCTAssertEqual(
            split.besideTerms.map(\.name),
            [RunPhaseTermName.stagedRead, RunPhaseTermName.layerTotal])
    }

    func testTermsThatOverrunThePassAreNotBalanced() {
        XCTAssertFalse(
            summary(seconds: 4, terms: [RunPhaseTerm(name: "a", seconds: 5)]).isBalanced)
        XCTAssertFalse(
            summary(terms: [RunPhaseTerm(name: "a", seconds: -1)]).isBalanced)
        XCTAssertFalse(
            summary(seconds: .nan, terms: [RunPhaseTerm(name: "a", seconds: 1)]).isBalanced)
    }

    /// What a bar draws: the named terms largest first, then the residual, so
    /// the slices always sum to the pass rather than to the part that was named.
    func testTheDrawnOrderIsLargestFirstWithTheResidualLast() {
        let split = summary(
            terms: [
                RunPhaseTerm(name: "small", seconds: 1),
                RunPhaseTerm(name: "large", seconds: 5),
                RunPhaseTerm(name: "beside", seconds: 3, isInsidePass: false),
                RunPhaseTerm(name: "medium", seconds: 2),
            ])

        XCTAssertEqual(
            split.orderedTermsWithResidual.map(\.name),
            ["large", "medium", "small", RunPhaseTermName.unattributed])
        XCTAssertEqual(
            split.orderedTermsWithResidual.reduce(0) { $0 + $1.seconds }, 10, accuracy: 1e-9)
    }

    func testAFullyAttributedPassDrawsNoResidualSlice() {
        let split = summary(terms: [RunPhaseTerm(name: "all", seconds: 10)])
        XCTAssertEqual(split.orderedTermsWithResidual.map(\.name), ["all"])
    }

    // MARK: The aggregate

    func testTheDecodeAggregateSumsSecondsAndCountsAndStatesItsPassCount() throws {
        let aggregate = try XCTUnwrap(
            RunPhaseSummary.aggregate([
                summary(
                    index: 1, seconds: 10,
                    terms: [
                        RunPhaseTerm(name: "io", seconds: 6, count: 4),
                        RunPhaseTerm(name: "gather", seconds: 1),
                    ]),
                summary(
                    index: 2, seconds: 20,
                    terms: [
                        RunPhaseTerm(name: "io", seconds: 10, count: 6),
                        RunPhaseTerm(name: "gather", seconds: 3),
                    ]),
            ]))

        XCTAssertEqual(aggregate.passKind, .decode)
        XCTAssertNil(aggregate.passIndex, "an aggregate is not one pass")
        XCTAssertEqual(aggregate.passCount, 2)
        XCTAssertEqual(aggregate.passSeconds, 30, accuracy: 1e-9)
        XCTAssertEqual(aggregate.secondsPerPass ?? 0, 15, accuracy: 1e-9)
        XCTAssertEqual(aggregate.seconds(of: "io"), 16)
        XCTAssertEqual(aggregate.terms.first { $0.name == "io" }?.count, 10)
        XCTAssertEqual(aggregate.unattributedSeconds, 10, accuracy: 1e-9)
    }

    /// A partial sum of counts is not a count: if one pass counted a bracket
    /// and another did not, the aggregate reports no count rather than the
    /// count of the passes that happened to have one.
    func testACountIsAggregatedOnlyWhenEveryPassCountedIt() {
        let aggregate = RunPhaseSummary.aggregate([
            summary(terms: [RunPhaseTerm(name: "io", seconds: 1, count: 4)]),
            summary(terms: [RunPhaseTerm(name: "io", seconds: 1)]),
        ])
        XCTAssertNil(aggregate?.terms.first?.count)

        let partial = RunPhaseSummary.aggregate([
            summary(terms: [RunPhaseTerm(name: "io", seconds: 1, count: 4)]),
            summary(terms: [RunPhaseTerm(name: "other", seconds: 1, count: 2)]),
        ])
        XCTAssertNil(
            partial?.terms.first { $0.name == "io" }?.count,
            "a term missing from a pass cannot carry that pass's share of the count")
    }

    func testMixedPassKindsDoNotAggregate() {
        XCTAssertNil(
            RunPhaseSummary.aggregate([
                summary(kind: .prefill, index: 0, terms: []),
                summary(kind: .decode, index: 1, terms: []),
            ]),
            "a decode aggregate that absorbed the prefill would misattribute the turn")
        XCTAssertNil(RunPhaseSummary.aggregate([]))
    }

    // MARK: Records

    func testARoundTripKeepsEveryTermIncludingOnesThisBuildDoesNotKnow() throws {
        let original = summary(
            kind: .prefill, index: 0, seconds: 12,
            terms: [
                RunPhaseTerm(name: RunPhaseTermName.expertIOWait, seconds: 5, count: 48),
                RunPhaseTerm(name: "kvCacheRebuild", seconds: 2, count: 93),
                RunPhaseTerm(name: "someFutureStager", seconds: 30, isInsidePass: false),
            ])
        let data = try JSONEncoder().encode(original)
        let decoded = try JSONDecoder().decode(RunPhaseSummary.self, from: data)

        XCTAssertEqual(decoded, original)
        XCTAssertEqual(decoded.seconds(of: "kvCacheRebuild"), 2)
        XCTAssertFalse(
            try XCTUnwrap(decoded.terms.first { $0.name == "someFutureStager" }).isInsidePass)
        XCTAssertEqual(decoded.attributedSeconds, 7, accuracy: 1e-9)

        // The derived terms are written for a reader of the record and never
        // read back, so the two cannot disagree.
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(object["attributedSeconds"] as? Double, 7)
        XCTAssertEqual(object["unattributedSeconds"] as? Double, 5)
    }

    /// A screen must not silently drop a term it does not recognise: a dropped
    /// slice under-reports a pass that still sums to its wall time.
    func testAnUnknownTermStillGetsAReadableLabel() {
        XCTAssertEqual(
            RunPhaseTermName.displayName(for: RunPhaseTermName.expertIOWait),
            "Waiting for expert weights")
        XCTAssertEqual(RunPhaseTermName.displayName(for: "kvCacheRebuild"), "Kv cache rebuild")
        XCTAssertEqual(RunPhaseTermName.displayName(for: "reads"), "Reads")
        XCTAssertEqual(RunPhaseTermName.displayName(for: ""), "")
    }

    /// The word a screen says for the GPU boundary, and the sentence under it.
    ///
    /// The sentence is the load-bearing part. "Routing" naming 0.38 s of a
    /// 2.3 s pass was true arithmetic and a false impression, and the fix has
    /// two halves: the seconds moved to ``RunPhaseTermName/gpuWait``, and the
    /// two terms it moved out of now say so where a reader can see it.
    func testTheGPUBoundaryTermsAreNamedAndExplained() throws {
        XCTAssertEqual(
            RunPhaseTermName.displayName(for: RunPhaseTermName.gpuWait),
            "Waiting for the GPU")
        XCTAssertEqual(
            RunPhaseTermName.displayName(for: RunPhaseTermName.gpuSubmit),
            "Submitting work to the GPU")

        let wait = try XCTUnwrap(RunPhaseTermName.description(for: RunPhaseTermName.gpuWait))
        XCTAssertTrue(wait.contains("blocking eval"))
        // It must not read as one operation's arithmetic, which is the exact
        // mistake the old labels invited.
        XCTAssertTrue(wait.contains("queue draining"))

        for name in [RunPhaseTermName.routingSelect, RunPhaseTermName.lightningIndexer] {
            let text = try XCTUnwrap(RunPhaseTermName.description(for: name))
            XCTAssertTrue(
                text.contains("Waiting for the GPU"),
                "\(name) must point at the term its wait moved to, got: \(text)")
        }
        // A term this build has never heard of gets no invented sentence.
        XCTAssertNil(RunPhaseTermName.description(for: "kvCacheRebuild"))
    }

    /// The accounting identity survives the two new terms: a summary carrying
    /// them still sums to its pass with the residual, and the residual shrinks
    /// by exactly what they name.
    func testTheGPUBoundaryTermsKeepTheAccountingIdentity() throws {
        let terms = [
            RunPhaseTerm(name: RunPhaseTermName.expertIOWait, seconds: 0.48, count: 774),
            RunPhaseTerm(name: RunPhaseTermName.routingSelect, seconds: 0.004, count: 43),
            RunPhaseTerm(name: RunPhaseTermName.lightningIndexer, seconds: 0.002, count: 21),
            RunPhaseTerm(name: RunPhaseTermName.gpuWait, seconds: 0.54, count: 96),
            RunPhaseTerm(name: RunPhaseTermName.gpuSubmit, seconds: 0.31, count: 225),
        ]
        let summary = RunPhaseSummary(
            passKind: .decode, passIndex: 12, passSeconds: 2.34, terms: terms)

        XCTAssertTrue(summary.isBalanced)
        XCTAssertEqual(summary.attributedSeconds, 1.336, accuracy: 1e-9)
        XCTAssertEqual(
            summary.orderedTermsWithResidual.reduce(0) { $0 + $1.seconds },
            2.34,
            accuracy: 1e-9)
        // Largest first, so the bar and the legend agree: the wait outranks
        // the two terms it was taken out of, which is the whole point.
        let ordered = summary.orderedTermsWithResidual.map(\.name)
        XCTAssertEqual(ordered.first, RunPhaseTermName.gpuWait)
        XCTAssertEqual(ordered[1], RunPhaseTermName.expertIOWait)
        XCTAssertEqual(ordered.last, RunPhaseTermName.unattributed)
        XCTAssertLessThan(
            try XCTUnwrap(ordered.firstIndex(of: RunPhaseTermName.gpuWait)),
            try XCTUnwrap(ordered.firstIndex(of: RunPhaseTermName.routingSelect)))
    }

    /// The record written before terms could sit beside a pass, and before an
    /// aggregate could state a pass count.
    func testAnOlderRecordDecodesWithTheMeaningItWasWrittenUnder() throws {
        let json = """
            {
              "passKind": "decode",
              "passIndex": 3,
              "passSeconds": 8,
              "terms": [
                { "name": "expertIOWait", "seconds": 5 },
                { "name": "reclaim", "seconds": 1, "count": 93 }
              ]
            }
            """
        let decoded = try JSONDecoder().decode(
            RunPhaseSummary.self, from: Data(json.utf8))

        XCTAssertEqual(decoded.passCount, 1)
        XCTAssertEqual(decoded.passIndex, 3)
        XCTAssertTrue(decoded.terms.allSatisfy(\.isInsidePass))
        XCTAssertEqual(decoded.attributedSeconds, 6, accuracy: 1e-9)
        XCTAssertEqual(decoded.unattributedSeconds, 2, accuracy: 1e-9)
        // Written before a pass said how its experts were read.
        XCTAssertNil(decoded.expertReads)
    }

    private static let v2Reads = RunExpertReads(
        tileReads: 0, bundleReads: 192, missedExperts: 192, bytes: 340_000_000,
        readSeconds: 0.61, queueSeconds: 0.05, maxInFlight: 18)

    /// A pass's expert reads travel with it, under the names a record's
    /// reader looks for, and a figure not measured is absent, not zero.
    func testAPassesExpertReadsEncodeAndDecode() throws {
        let original = RunPhaseSummary(
            passKind: .decode, passIndex: 7, passSeconds: 0.51,
            terms: [RunPhaseTerm(name: RunPhaseTermName.expertIOWait, seconds: 0.23)],
            expertReads: Self.v2Reads)
        let data = try JSONEncoder().encode(original)
        XCTAssertEqual(try JSONDecoder().decode(RunPhaseSummary.self, from: data), original)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let reads = try XCTUnwrap(object["expertReads"] as? [String: Any])
        XCTAssertEqual(reads["tileReads"] as? Int, 0)
        XCTAssertEqual(reads["bundleReads"] as? Int, 192)
        XCTAssertEqual(reads["missedExperts"] as? Int, 192)
        XCTAssertEqual(reads["bytes"] as? Int, 340_000_000)
        XCTAssertEqual(reads["readSeconds"] as? Double, 0.61)
        XCTAssertEqual(reads["queueSeconds"] as? Double, 0.05)
        XCTAssertEqual(reads["maxInFlight"] as? Int, 18)

        let unmeasured = RunExpertReads(
            tileReads: 576, bundleReads: 0, missedExperts: 192, bytes: 340_000_000,
            readSeconds: 0.9, queueSeconds: 0.2, maxInFlight: nil)
        let tiles = try JSONEncoder().encode(unmeasured)
        let tileObject = try XCTUnwrap(JSONSerialization.jsonObject(with: tiles) as? [String: Any])
        XCTAssertNil(tileObject["maxInFlight"], "not measured is absent")
        XCTAssertEqual(try JSONDecoder().decode(RunExpertReads.self, from: tiles), unmeasured)
        XCTAssertEqual(unmeasured.reads, 3 * Self.v2Reads.reads)

        // A pass that did not count its reads writes no key at all.
        let none = try JSONEncoder().encode(
            RunPhaseSummary(passKind: .decode, passIndex: 1, passSeconds: 1, terms: []))
        let noneObject = try XCTUnwrap(JSONSerialization.jsonObject(with: none) as? [String: Any])
        XCTAssertNil(noneObject["expertReads"])
    }

    /// An aggregate sums the passes' reads only when every pass counted them.
    func testAnAggregateSumsExpertReadsOnlyWhenEveryPassCountedThem() throws {
        func pass(_ reads: RunExpertReads?) -> RunPhaseSummary {
            RunPhaseSummary(
                passKind: .decode, passIndex: 1, passSeconds: 1,
                terms: [RunPhaseTerm(name: RunPhaseTermName.expertIOWait, seconds: 0.2)],
                expertReads: reads)
        }
        let narrower = RunExpertReads(
            tileReads: 0, bundleReads: 8, missedExperts: 8, bytes: 14_000_000,
            readSeconds: 0.02, queueSeconds: 0, maxInFlight: 4)
        let both = try XCTUnwrap(
            RunPhaseSummary.aggregate([pass(Self.v2Reads), pass(narrower)])?.expertReads)
        XCTAssertEqual(both.bundleReads, 200)
        XCTAssertEqual(both.missedExperts, 200)
        XCTAssertEqual(both.bytes, 354_000_000)
        XCTAssertEqual(both.readSeconds, 0.63, accuracy: 1e-9)
        XCTAssertEqual(both.queueSeconds, 0.05, accuracy: 1e-9)
        XCTAssertEqual(both.maxInFlight, 18)
        XCTAssertNil(RunPhaseSummary.aggregate([pass(Self.v2Reads), pass(nil)])?.expertReads)
        let unmeasured = RunExpertReads(
            tileReads: 0, bundleReads: 1, missedExperts: 1, bytes: 1, readSeconds: 0,
            queueSeconds: 0, maxInFlight: nil)
        XCTAssertNil(
            RunPhaseSummary.aggregate([pass(Self.v2Reads), pass(unmeasured)])?.expertReads?
                .maxInFlight)
    }

    func testWalkGapsRoundTripAndAggregateEvenWhenEarlierPassOmittedThem() throws {
        let firstWalk = RunWalkGaps(
            buffers: 40, gaps: 39, gpuIdleSeconds: 0.012, waits: 40,
            wakeSeconds: 0.002, settleSeconds: 0.001, routingSeconds: 0.001,
            prefetchSeconds: 0.0005, operandSeconds: 0.003, bindSeconds: 0.0004,
            hitsSeconds: 0.001, pleSeconds: 0.0002, encodeSeconds: 0.002,
            commitSeconds: 0.0009, aheadBuffers: 4, aheadSeconds: 0.0008, launchSeconds: 0.0015)
        let secondWalk = RunWalkGaps(
            buffers: 40, gaps: 39, gpuIdleSeconds: 0.010, waits: 40,
            wakeSeconds: 0.001, settleSeconds: 0.001, routingSeconds: 0.001,
            prefetchSeconds: 0.0005, operandSeconds: 0.002, bindSeconds: 0.0006,
            hitsSeconds: 0.001, pleSeconds: 0.0003, encodeSeconds: 0.001,
            commitSeconds: 0.0006, aheadBuffers: 6, aheadSeconds: 0.0012, launchSeconds: 0.0015)

        let profiled = RunPhaseSummary(
            passKind: .decode, passIndex: 1, passSeconds: 0.25,
            terms: [RunPhaseTerm(name: RunPhaseTermName.gpuWait, seconds: 0.1)],
            walkGaps: nil)
        let walkPass1 = RunPhaseSummary(
            passKind: .decode, passIndex: 2, passSeconds: 0.20,
            terms: [RunPhaseTerm(name: RunPhaseTermName.gpuWait, seconds: 0.1)],
            walkGaps: firstWalk)
        let walkPass2 = RunPhaseSummary(
            passKind: .decode, passIndex: 3, passSeconds: 0.20,
            terms: [RunPhaseTerm(name: RunPhaseTermName.gpuWait, seconds: 0.1)],
            walkGaps: secondWalk)

        let encoded = try JSONEncoder().encode(walkPass1)
        let decoded = try JSONDecoder().decode(RunPhaseSummary.self, from: encoded)
        XCTAssertEqual(decoded.walkGaps, firstWalk)

        let aggregate = try XCTUnwrap(RunPhaseSummary.aggregate([profiled, walkPass1, walkPass2]))
        let summed = try XCTUnwrap(aggregate.walkGaps)
        XCTAssertEqual(summed.buffers, 80)
        XCTAssertEqual(summed.gaps, 78)
        XCTAssertEqual(summed.gpuIdleSeconds, 0.022, accuracy: 1e-12)
        XCTAssertEqual(summed.aheadBuffers, 10)
        XCTAssertEqual(summed.launchSeconds, 0.003, accuracy: 1e-12)
    }

    func testUBCVictimCacheStatsAndMetalCapabilitiesRoundTripAndDecodeLegacySummary() throws {
        let ubc = RunUBCVictimCacheStats(
            enabled: true, ghostHits: 12, cachedReads: 10, nocacheReads: 30,
            breakerTrips: 1, circuitBreakerActive: false, cachedFileOpens: 4,
            peakCompressedBytes: 128 << 20)
        XCTAssertEqual(ubc.totalReads, 40)
        XCTAssertEqual(ubc.ghostHitRate, 0.3, accuracy: 1e-12)
        let decodedUBC = try JSONDecoder().decode(
            RunUBCVictimCacheStats.self, from: JSONEncoder().encode(ubc))
        XCTAssertEqual(decodedUBC, ubc)

        let gpu = MetalCapabilities(
            gpuName: "Apple M3 Max", supportsApple9: true, supportsApple10: false,
            recommendedMaxWorkingSetBytes: 48 << 30, architectureName: "applegpu_g15s")
        let decodedGPU = try JSONDecoder().decode(
            MetalCapabilities.self, from: JSONEncoder().encode(gpu))
        XCTAssertEqual(decodedGPU, gpu)

        let telemetry = RunTelemetry(
            at: Date(timeIntervalSince1970: 1_700_000_000), elapsed: 1.0, phase: "finished",
            tokensPerSecond: 2.0, bytes: ByteAccounting(totalBytesRead: 100), bytesPerSecond: 100,
            bytesPerToken: 50, declaredBudgetBytes: 8 << 30, footprintBytes: 1 << 30,
            peakFootprintBytes: 1 << 30, residentBytes: 1 << 30, availableBytes: nil,
            mlxActiveBytes: 100, mlxCacheBytes: 100, mlxPeakBytes: 100,
            thermalState: .nominal, lowPowerMode: false, batteryLevel: nil)
        var summary = RunSummary(
            handle: RunHandleID(), model: .qwen4_35BA3B, tokenIDs: [1, 2], text: nil,
            wallSeconds: 1.0, tokensPerSecond: 2.0, finalTelemetry: telemetry,
            peakFootprintBytes: 1 << 30, budgetRespected: true, thermalTrail: [],
            resultJSON: nil, resultJSONFilename: nil, headline: "ok", lines: [],
            gitRevision: "test")
        summary.ubcVictimCache = ubc
        summary.gpuCapabilities = gpu
        summary.walkGaps = RunWalkGaps(buffers: 40, gaps: 39, gpuIdleSeconds: 0.01)

        let data = try JSONEncoder().encode(summary)
        let roundTripped = try JSONDecoder().decode(RunSummary.self, from: data)
        XCTAssertEqual(roundTripped.ubcVictimCache, ubc)
        XCTAssertEqual(roundTripped.gpuCapabilities, gpu)
        XCTAssertEqual(roundTripped.walkGaps?.buffers, 40)

        // Legacy RunSummary JSON without the new optional keys still decodes cleanly.
        var dict = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        dict.removeValue(forKey: "ubcVictimCache")
        dict.removeValue(forKey: "walkGaps")
        dict.removeValue(forKey: "gpuCapabilities")
        let legacyData = try JSONSerialization.data(withJSONObject: dict)
        let legacy = try JSONDecoder().decode(RunSummary.self, from: legacyData)
        XCTAssertNil(legacy.ubcVictimCache)
        XCTAssertNil(legacy.walkGaps)
        XCTAssertNil(legacy.gpuCapabilities)
    }
}

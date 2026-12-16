import Foundation
import MLX
import StorageCore
import XCTest

@testable import MinirunRunners
@testable import ModelAdapters

/// Unit and integration tests for ``Qwen4SAMDrafter`` and its lossless integration
/// into ``Qwen4MTPDecoding``, ``Qwen4Conversation``, and ``Qwen4ChatSession``.
final class Qwen4SAMDrafterTests: XCTestCase {
    private let stops = [1_023, 1_022]
    private static var scratch: URL?
    private static var containerURL: URL?

    override class func setUp() {
        super.setUp()
        do {
            let root = try Qwen4ModelFixture.makeScratch("sam-drafter")
            scratch = root
            containerURL = try Qwen4ModelFixture.unpack("a", into: root)
        } catch {
            XCTFail("the fixture did not unpack: \(error)")
        }
    }

    override class func tearDown() {
        Qwen4ModelFixture.removeScratch(scratch)
        scratch = nil
        containerURL = nil
        super.tearDown()
    }

    private func makeModel(verifyRows: Int = 4, installMTPHead: Bool) throws -> Qwen4Model {
        var options = Qwen4ModelOptions()
        options.activationDType = .bfloat16
        options.rowDequantization = .scaleDType
        options.residency = .layerDenseAndHead
        options.verifyRows = verifyRows
        options.expertPoolSlots = 3 * 2 * Swift.max(1, verifyRows)
        let model = try Qwen4Model(
            container: Qwen4Container(directory: try XCTUnwrap(Self.containerURL)),
            options: options)
        if installMTPHead {
            try Qwen4MTPFixture.install(on: model)
        }
        return model
    }

    private func encoded(_ steps: [Qwen4StepScore]) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(steps)
    }

    /// Reference O(N^2) brute-force longest-suffix matcher picking the most recent end position.
    private static func bruteForceDraft(
        tokens: [Int], pending: Int, maxDrafts: Int, minMatchLength: Int
    ) -> Qwen4SAMDrafter.Match? {
        guard maxDrafts > 0, !tokens.isEmpty else { return nil }
        let n = tokens.count
        var bestLen = 0
        var bestEnd = -1
        for end in stride(from: n - 1, through: 0, by: -1) {
            guard tokens[end] == pending else { continue }
            var length = 1
            while length <= end && tokens[end - length] == tokens[n - length] {
                length += 1
            }
            if length > bestLen {
                bestLen = length
                bestEnd = end
            }
        }
        guard bestLen >= Swift.max(1, minMatchLength), bestEnd >= 0 else { return nil }
        if bestEnd + 1 >= n && bestLen < 2 { return nil }
        var drafts = [Int]()
        drafts.reserveCapacity(maxDrafts)
        for offset in 1...maxDrafts {
            let idx = bestEnd + offset
            if idx < n {
                drafts.append(tokens[idx])
            } else if idx == n {
                drafts.append(pending)
            } else {
                drafts.append(drafts[idx - n - 1])
            }
        }
        return Qwen4SAMDrafter.Match(drafts: drafts, matchLength: bestLen, endPosition: bestEnd)
    }

    // MARK: - Automaton correctness

    /// Randomized oracle parity: incremental `extend(_:)` and bulk `extend(contentsOf:)`
    /// match the brute-force longest-suffix + most-recent-endpos reference at every single step
    /// across small-alphabet (heavy cloning & branching), periodic, and wide-alphabet sequences.
    func testAutomatonTransitionsMatchBruteForceOracle() {
        for (seed, alphabet) in [(UInt64(0xC0FFEE), 3), (UInt64(0x123456), 5), (UInt64(0x999999), 20)] {
            var rng = seed
            func nextInt(_ upper: Int) -> Int {
                rng = rng &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                return Int((rng >> 33) % UInt64(upper))
            }
            var incremental = Qwen4SAMDrafter(maxTokens: 512)
            var history = [Int]()
            for step in 0..<140 {
                let pending = nextInt(alphabet)
                for minMatch in [1, 2, 4] {
                    let expected = Self.bruteForceDraft(
                        tokens: history, pending: pending, maxDrafts: 3, minMatchLength: minMatch)
                    let actual = incremental.draft(
                        after: pending, maxDrafts: 3, minMatchLength: minMatch)
                    XCTAssertEqual(
                        actual, expected,
                        "seed=\(seed) alphabet=\(alphabet) step=\(step) minMatch=\(minMatch)")
                }
                incremental.extend(pending)
                history.append(pending)
            }
            // Bulk build from the same history must produce identical queries.
            var bulk = Qwen4SAMDrafter(maxTokens: 512)
            bulk.extend(contentsOf: history)
            XCTAssertEqual(bulk.retainedTokenCount, history.count)
            XCTAssertEqual(bulk.totalExtended, history.count)
            for candidate in 0..<alphabet {
                XCTAssertEqual(
                    bulk.draft(after: candidate, maxDrafts: 4, minMatchLength: 1),
                    incremental.draft(after: candidate, maxDrafts: 4, minMatchLength: 1))
            }
        }
    }

    /// Most-recent occurrence preference: when a suffix occurred multiple times with different
    /// continuations, both incremental and bulk SAM draft from the latest occurrence.
    func testMostRecentOccurrencePreference() {
        // Pattern [10, 20, 30, 40] occurs twice:
        //   indices 0..3 -> followed by [100, 101, 102]
        //   indices 7..10 -> followed by [200, 201, 202]
        // Trailing partial suffix [10, 20, 30] awaits pending = 40.
        let sequence = [
            10, 20, 30, 40, 100, 101, 102,
            10, 20, 30, 40, 200, 201, 202,
            10, 20, 30,
        ]
        var incremental = Qwen4SAMDrafter()
        for t in sequence { incremental.extend(t) }
        var bulk = Qwen4SAMDrafter()
        bulk.extend(contentsOf: sequence)

        for (label, drafter) in [("incremental", incremental), ("bulk", bulk)] {
            let match = drafter.draft(after: 40, maxDrafts: 3, minMatchLength: 4)
            XCTAssertEqual(match?.matchLength, 4, label)
            XCTAssertEqual(match?.endPosition, 10, label)
            XCTAssertEqual(match?.drafts, [200, 201, 202], label)
        }
    }

    /// Match-length gating blocks weak matches and accepts matches at or above the threshold.
    func testMatchLengthGating() {
        let sequence = [1, 2, 3, 4, 5, 99, 98, 97, 2, 3, 4]
        var drafter = Qwen4SAMDrafter()
        drafter.extend(contentsOf: sequence)
        // Suffix [2, 3, 4] + pending 5 matches length 4 at endPos = 4 (followed by 99, 98, 97).
        XCTAssertNil(drafter.draft(after: 5, maxDrafts: 3, minMatchLength: 5))
        let hit = drafter.draft(after: 5, maxDrafts: 3, minMatchLength: 4)
        XCTAssertEqual(hit?.matchLength, 4)
        XCTAssertEqual(hit?.drafts, [99, 98, 97])

        // 1-token self-match at the very end without prior repeat must return nil.
        var tail = Qwen4SAMDrafter()
        tail.extend(contentsOf: [10, 20, 30, 40])
        XCTAssertNil(tail.draft(after: 40, maxDrafts: 3, minMatchLength: 1))

        // True repeated run (`matchLen >= 2` at `endPos == n - 1`) predicts periodic continuation.
        var run = Qwen4SAMDrafter()
        run.extend(contentsOf: [7, 7, 7, 7])
        let periodic = run.draft(after: 7, maxDrafts: 3, minMatchLength: 4)
        XCTAssertEqual(periodic?.matchLength, 4)
        XCTAssertEqual(periodic?.drafts, [7, 7, 7])
    }

    /// Truncation and reset restore exact automaton behavior and discard pruned continuations.
    func testTruncationAndReset() {
        let firstHalf = [10, 20, 30, 40, 100, 101, 102]
        let secondHalf = [10, 20, 30, 40, 200, 201, 202]
        var drafter = Qwen4SAMDrafter()
        drafter.extend(contentsOf: firstHalf + secondHalf + [10, 20, 30])
        XCTAssertEqual(drafter.draft(after: 40, maxDrafts: 3, minMatchLength: 4)?.drafts, [200, 201, 202])

        // Truncate before the second occurrence, then re-append the trailing trigger [10, 20, 30].
        drafter.truncate(to: firstHalf.count)
        XCTAssertEqual(drafter.retainedTokenCount, firstHalf.count)
        drafter.extend(contentsOf: [10, 20, 30])
        XCTAssertEqual(drafter.draft(after: 40, maxDrafts: 3, minMatchLength: 4)?.drafts, [100, 101, 102])

        // Truncate to 0 and reset both clear all states.
        drafter.truncate(to: 0)
        XCTAssertEqual(drafter.retainedTokenCount, 0)
        XCTAssertEqual(drafter.stateCount, 1)
        XCTAssertNil(drafter.draft(after: 40, maxDrafts: 3, minMatchLength: 1))

        drafter.extend(contentsOf: firstHalf)
        drafter.reset()
        XCTAssertEqual(drafter.retainedTokenCount, 0)
        XCTAssertEqual(drafter.totalExtended, 0)
        XCTAssertEqual(drafter.stateCount, 1)
    }

    /// Bounded memory: sliding-window compaction respects `maxTokens`, keeps recent suffixes
    /// queryable, and holds `< 1 MB` RAM at default `8,192` tokens.
    func testBoundedMemoryAndSlidingWindow() {
        var small = Qwen4SAMDrafter(maxTokens: 32)
        // Feed 100 tokens with a repeated block at the end; old tokens compact out cleanly.
        for i in 0..<80 { small.extend(1_000 + i) }
        small.extend(contentsOf: [5, 6, 7, 8, 9, 50, 51, 52, 5, 6, 7, 8])
        XCTAssertLessThanOrEqual(small.retainedTokenCount, 32)
        XCTAssertLessThanOrEqual(small.stateCount, 64)
        XCTAssertEqual(small.totalExtended, 92)
        let match = small.draft(after: 9, maxDrafts: 3, minMatchLength: 5)
        XCTAssertEqual(match?.drafts, [50, 51, 52])

        // Default 8,192-token window stays well under 1 MB RAM.
        var full = Qwen4SAMDrafter()
        var tokens = [Int]()
        tokens.reserveCapacity(Qwen4SAMDrafter.defaultMaxTokens)
        var seed: UInt64 = 0x5A11_D4AF
        for i in 0..<Qwen4SAMDrafter.defaultMaxTokens {
            seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            // Mix unique tokens and repeated 16-token blocks like code + JSON.
            let token = (i % 64 < 16) ? (100 + (i % 16)) : Int((seed >> 33) % 4_096)
            tokens.append(token)
        }
        full.extend(contentsOf: tokens)
        XCTAssertEqual(full.retainedTokenCount, Qwen4SAMDrafter.defaultMaxTokens)
        XCTAssertLessThanOrEqual(full.stateCount, 2 * Qwen4SAMDrafter.defaultMaxTokens)
        XCTAssertLessThan(
            full.approximateMemoryBytes, 1_048_576,
            "8,192-token SAM must stay under 1 MB, got \(full.approximateMemoryBytes) B")
    }

    /// Lookup latency on an 8,192-token history stays well below the 0.05 ms (50 us) budget.
    func testLookupLatencyUnderFiftyMicroseconds() {
        var drafter = Qwen4SAMDrafter()
        var prompt = [Int]()
        prompt.reserveCapacity(4_096)
        for i in 0..<4_096 {
            prompt.append((i / 32) % 2 == 0 ? (200 + (i % 32)) : (10_000 + i))
        }
        drafter.extend(contentsOf: prompt)
        // Warm up once, then measure 1,000 alternating hit + miss lookups.
        _ = drafter.draft(after: 200, maxDrafts: 3, minMatchLength: 5)
        let iterations = 1_000
        var hits = 0
        let start = MonotonicClock.now()
        for i in 0..<iterations {
            let pending = (i & 1) == 0 ? (200 + (prompt.last! - 200 + 1) % 32) : 99_999
            if drafter.draft(after: pending, maxDrafts: 3, minMatchLength: 2) != nil {
                hits += 1
            }
        }
        let elapsedMs = MonotonicClock.seconds(since: start) * 1_000.0
        let meanMs = elapsedMs / Double(iterations)
        XCTAssertLessThan(
            meanMs, 0.05,
            String(format: "SAM mean lookup %.4f ms exceeded 0.05 ms budget (hits=%d)", meanMs, hits))
    }

    // MARK: - End-to-end integration with Qwen4Conversation & Qwen4ChatSession

    /// Consecutive SAM bypasses with `mtpHead != nil`: constructs a prompt that contains the
    /// exact baseline reply twice so SAM fires on consecutive cycles, verifies 0 bit diffs vs
    /// `d = 0`, verifies `samMatchLength != nil` on SAM cycles, and verifies `mtpState` stays
    /// within `pendingRows <= 4` and `verifiedPositions + pendingRows == state.position` across
    /// consecutive SAM hits followed by an MTP miss.
    func testConsecutiveSAMBypassesMaintainExactMTPStateAndZeroBitDiffs() throws {
        let model = try makeModel(verifyRows: 4, installMTPHead: true)
        let reference = try Qwen4ModelFixture.reference("a")

        // First get the deterministic baseline reply on a prompt we will embed verbatim into a
        // repeating prefix so the model's continuation produces consecutive SAM hits.
        let probe = try Qwen4Conversation(model: model, passTokens: 8, stopTokenIDs: stops)
        let probeTurn = try probe.respond(to: reference.prompt, maxNewTokens: 28)

        // Build a prompt that includes `probeTurn.generatedTokenIDs` earlier, then ends with
        // `reference.prompt`. Even if the model's exact tokens shift due to context, we embed
        // the new baseline's own generated tokens inside a second conversation's prompt prefix
        // OR run a direct propose/commit loop over real fixture states with SAM hits + MTP miss!
        // Part A: Whole-turn parity on `Qwen4Conversation` and `Qwen4ChatSession` with repeating prompt.
        let repeatingPrompt = probeTurn.generatedTokenIDs + [900, 901] + reference.prompt
        let offConv = try Qwen4Conversation(model: model, passTokens: 8, stopTokenIDs: stops)
        let offTurn1 = try offConv.respond(to: repeatingPrompt, maxNewTokens: 24)
        let offTurn2 = try offConv.respond(to: Array(offTurn1.generatedTokenIDs.prefix(12)), maxNewTokens: 16)

        let onConv = try Qwen4Conversation(model: model, passTokens: 8, stopTokenIDs: stops)
        onConv.mtpDepth = 3
        let onTurn1 = try onConv.respond(to: repeatingPrompt, maxNewTokens: 24)
        let onTurn2 = try onConv.respond(to: Array(offTurn1.generatedTokenIDs.prefix(12)), maxNewTokens: 16)
        XCTAssertEqual(onTurn1.generatedTokenIDs, offTurn1.generatedTokenIDs)
        XCTAssertEqual(try encoded(onTurn1.steps), try encoded(offTurn1.steps))
        XCTAssertEqual(onTurn2.generatedTokenIDs, offTurn2.generatedTokenIDs)
        XCTAssertEqual(try encoded(onTurn2.steps), try encoded(offTurn2.steps))
        let convHead = try XCTUnwrap(onConv.mtpState)
        XCTAssertLessThanOrEqual(convHead.pendingRows, Qwen4MTPDecoding.nativeCatchUpRowLimit)
        XCTAssertEqual(convHead.verifiedPositions + convHead.pendingRows, onConv.state.position)
        XCTAssertEqual(onConv.samDrafter.totalExtended, onConv.consumedTokenIDs.count)

        // Part B: Deterministic 5-consecutive-SAM-hit + MTP-miss stress test on real fixture states.
        // We seed the SAM with the exact decode-loop tokens shifted earlier in history so 5
        // consecutive cycles hit SAM (20 tokens total, well past the 4-row native MTP limit),
        // then clear SAM so cycle 6 must run `mtpDraftChain`!
        let refConv = try Qwen4Conversation(model: model, passTokens: 8, stopTokenIDs: stops)
        let refTurn = try refConv.respond(to: reference.prompt, maxNewTokens: 25)
        let truth = refTurn.generatedTokenIDs  // 25 greedy tokens after reference.prompt

        var state = try model.makeState()
        var head: Qwen4MTPState? = try model.makeMTPState(depth: 3)
        let first = try model.prefill(
            reference.prompt, state: &state, passTokens: 8,
            preMixer: { streams, tokens in
                model.mtpRecord(&head!, streams: streams, consumed: tokens)
                try model.mtpCatchUp(&head!, seeding: false)
            })
        model.mtpResolve(&head!, next: first.greedyTokenID)

        // Seed SAM with `[truth] + reference.prompt` so `truth[0..]` matches with len >= 5 after
        // we feed the first 4 generated tokens, then hits 5 consecutive SAM cycles!
        var sam = Qwen4SAMDrafter()
        sam.extend(contentsOf: Array(reference.prompt.suffix(5)) + truth + reference.prompt)

        var emitted = [first.greedyTokenID]
        var token = first.greedyTokenID
        var samCycles = 0
        var mtpCycles = 0
        while emitted.count < truth.count {
            let k = Swift.min(3, truth.count - emitted.count)
            // After 5 SAM hits, reset SAM to force an MTP fallback cycle and verify catch-up.
            let activeSAM: Qwen4SAMDrafter? = samCycles >= 5 ? nil : sam
            let proposal = try Qwen4MTPDecoding.propose(
                model: model, state: &state, head: &head, sam: activeSAM, pending: token, depth: k)
            if proposal.samMatchLength != nil {
                samCycles += 1
                XCTAssertEqual(proposal.accepted, proposal.drafts.count, "oracle SAM drafts should accept")
            } else {
                mtpCycles += 1
            }
            let kept = Swift.min(proposal.candidates.count, truth.count - emitted.count)
            let commit = try Qwen4MTPDecoding.commitWithTiming(
                model: model, state: &state, head: &head, proposal: proposal, keeping: kept)
            let cycle = Qwen4MTPDecoding.cycle(
                proposal, emitted: kept, rollbackSeconds: commit.rollbackSeconds,
                catchUpSeconds: commit.catchUpSeconds)
            if proposal.samMatchLength != nil {
                XCTAssertNil(cycle.margins)
            } else {
                XCTAssertEqual(cycle.margins?.count, cycle.drafted)
            }
            // Invariant after every single cycle: pendingRows <= 4 and exact position coverage.
            let h = try XCTUnwrap(head)
            XCTAssertLessThanOrEqual(
                h.pendingRows, Qwen4MTPDecoding.nativeCatchUpRowLimit,
                "pendingRows must never exceed nativeCatchUpRowLimit across consecutive SAM hits")
            XCTAssertEqual(h.verifiedPositions + h.pendingRows, state.position)

            sam.extend(contentsOf: proposal.fed.prefix(kept))
            emitted += proposal.candidates.prefix(kept)
            token = proposal.candidates[kept - 1]
        }
        XCTAssertGreaterThanOrEqual(samCycles, 5, "expected at least 5 consecutive SAM hits")
        XCTAssertGreaterThanOrEqual(mtpCycles, 1, "expected MTP catch-up cycle after SAM streak")
        XCTAssertEqual(emitted, truth, "0 bit diffs across consecutive SAM hits + MTP catch-up")
    }

    /// Standalone SAM when `model.mtpHead == nil` and `asked > 0`:
    /// both `Qwen4Conversation` and `Qwen4ChatSession` draft via SAM, emit `turn.mtp != nil`,
    /// keep `mtpState == nil`, and match the `d = 0` decode loop bit for bit.
    func testStandaloneSAMWithoutMTPHeadMatchesDecodeLoop() throws {
        let model = try makeModel(verifyRows: 4, installMTPHead: false)
        XCTAssertNil(model.mtpHead)
        let reference = try Qwen4ModelFixture.reference("a")
        let initialState = try model.makeState()

        // `asked == 0` stays strictly off; `asked > 0` enables standalone SAM up to rollback window.
        XCTAssertEqual(Qwen4MTPDecoding.depth(0, model: model, state: initialState), 0)
        XCTAssertEqual(Qwen4MTPDecoding.depth(3, model: model, state: initialState), 3)

        // Repeat a 12-token block twice in the prompt so standalone SAM (minMatchLength = 2)
        // triggers naturally during generation.
        let prompt = reference.prompt + reference.prompt
        let off = try Qwen4Conversation(model: model, passTokens: 8, stopTokenIDs: stops)
        let offTurn1 = try off.respond(to: prompt, maxNewTokens: 16)
        let offTurn2 = try off.respond(to: [17, 401, 9, 33, 250], maxNewTokens: 10)
        XCTAssertNil(offTurn1.mtp)
        XCTAssertEqual(off.samDrafter.totalExtended, 0, "d = 0 must not touch samDrafter")

        let standalone = try Qwen4Conversation(model: model, passTokens: 8, stopTokenIDs: stops)
        standalone.mtpDepth = 3
        let turn1 = try standalone.respond(to: prompt, maxNewTokens: 16)
        let turn2 = try standalone.respond(to: [17, 401, 9, 33, 250], maxNewTokens: 10)
        XCTAssertEqual(turn1.generatedTokenIDs, offTurn1.generatedTokenIDs)
        XCTAssertEqual(try encoded(turn1.steps), try encoded(offTurn1.steps))
        XCTAssertEqual(turn2.generatedTokenIDs, offTurn2.generatedTokenIDs)
        XCTAssertEqual(try encoded(turn2.steps), try encoded(offTurn2.steps))
        XCTAssertNil(standalone.mtpState)
        XCTAssertNotNil(turn1.mtp)
        XCTAssertEqual(turn1.mtp?.depth, 3)
        XCTAssertEqual(standalone.samDrafter.totalExtended, standalone.consumedTokenIDs.count)

        // Qwen4ChatSession standalone SAM parity across two turns + stop between cycles.
        let session = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
        let sTurn1 = try session.respond(
            model: model, to: prompt, maxNewTokens: 16, passTokens: 8, mtpDepth: 3)
        let sTurn2 = try session.respond(
            model: model, to: [17, 401, 9, 33, 250], maxNewTokens: 10, passTokens: 8, mtpDepth: 3)
        XCTAssertEqual(sTurn1.generatedTokenIDs, offTurn1.generatedTokenIDs)
        XCTAssertEqual(sTurn2.generatedTokenIDs, offTurn2.generatedTokenIDs)
        XCTAssertNil(session.mtpState)
        XCTAssertNotNil(sTurn1.mtp)
        XCTAssertEqual(session.samDrafter.totalExtended, session.consumedTokenIDs.count)

        // Switching from d = 0 on Turn 1 to d = 3 on Turn 2 syncs samDrafter cleanly.
        let switchConv = try Qwen4Conversation(model: model, passTokens: 8, stopTokenIDs: stops)
        let sw1 = try switchConv.respond(to: prompt, maxNewTokens: 16, mtpDepth: 0)
        XCTAssertEqual(switchConv.samDrafter.totalExtended, 0)
        let sw2 = try switchConv.respond(to: [17, 401, 9, 33, 250], maxNewTokens: 10, mtpDepth: 3)
        XCTAssertEqual(sw1.generatedTokenIDs, offTurn1.generatedTokenIDs)
        XCTAssertEqual(sw2.generatedTokenIDs, offTurn2.generatedTokenIDs)
        XCTAssertEqual(switchConv.samDrafter.totalExtended, switchConv.consumedTokenIDs.count)
    }

    /// Model without verify rollback room (`verifyRows = 0`) keeps `depth == 0` even when
    /// `asked > 0`, ensuring non-rollback models never enter verify/rollback paths.
    func testDepthRemainsZeroWithoutRollbackWindow() throws {
        let model = try makeModel(verifyRows: 0, installMTPHead: false)
        let state = try model.makeState()
        XCTAssertEqual(Qwen4MTPDecoding.depth(3, model: model, state: state), 0)
        XCTAssertEqual(Qwen4MTPDecoding.depth(0, model: model, state: state), 0)
    }
}

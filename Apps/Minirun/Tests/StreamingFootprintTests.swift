import Foundation
import MinirunKit
import StorageCore
import SwiftUI
import XCTest

#if canImport(AppKit)
    import AppKit
#endif

@testable import MinirunApp

/// Measures non-MLX memory footprint and per-chunk CPU scaling across a 1,500-token
/// streaming Markdown reply through `MRAnswerMarkdown.StreamingDocument`, `ReplyText`,
/// `ReplyFreshRange`, `RunTraceRecorder`, and `RunController`, and verifies 100%
/// behavioral equivalence against full re-parsing.
final class StreamingFootprintTests: XCTestCase {

    // MARK: - 1,500-token deterministic Markdown fixture

    /// Builds a realistic 1,500-token streaming reply (~79 Markdown blocks covering
    /// headings, paragraphs with emphasis/inline code/links, bullets, ordered lists,
    /// blockquotes, and fenced code blocks).
    static func make1500TokenStream() -> [String] {
        let sections = [
            """
            ## Memory Architecture Overview

            Streaming large Mixture-of-Experts models on an **8 GB iPhone** or *12 GB iPad* requires strict accounting of both `phys_footprint` and `resident_size`. See [the design notes](https://example.com/memory-budget) for the full breakdown.

            - Keep resident layers inside the stated limit
              - Never silently fall back to loading all experts
            - Stream routed experts on demand per layer
            - Drain Foundation autorelease pools on every token boundary

            1. Measure baseline footprint before changing code
            2. Identify superlinear allocations across the UI and flight recorder
            3. Verify bit-identical Markdown and NDJSON output after each change

            > A run that exceeds its stated memory limit is kept, marked, shown in Instruments, and recorded.

            ```swift
            struct BlockBudget {
                let heldBytes: UInt64
                let streamedBytes: UInt64
                var totalBytes: UInt64 { heldBytes + streamedBytes }
            }
            ```

            """,
            """
            ### Incremental Rendering Details

            When a reply reaches **1,000+ tokens**, re-parsing every earlier paragraph, heading, bullet, and code fence turns a linear stream into quadratic `O(N^2)` work. Calling `AttributedString(markdown:)` on all *50 blocks* for each arriving token also retains autoreleased Foundation objects until the enclosing pool drains.

            - Completed blocks never change once the next block begins
            - Only the active tail block needs inline Markdown re-parsing
            - Scoping `FreshChunkRenderer` to the tail avoids redrawing settled blocks

            1. Parse newly appended lines incrementally from the last block boundary
            2. Cache styled `AttributedString` and `spokenText` per settled block
            3. Re-compute only the tail block and compare its drawn prefix for fade

            ```python
            def footprint_slope_kb_per_token(samples):
                if len(samples) < 2:
                    return 0.0
                delta_bytes = samples[-1].footprint - samples[0].footprint
                delta_tokens = max(1, samples[-1].tokens - samples[0].tokens)
                return (delta_bytes / 1024.0) / delta_tokens
            ```

            """,
            """
            ### Flight Recorder and Event Drain

            The flight recorder writes append-only NDJSON lines with immediate durability via `fsync(2)`. Even when no arrays accumulate inside `RunTraceRecorder`, calling `JSONEncoder` and `FileHandle.write(contentsOf:)` thousands of times without an explicit `autoreleasepool` lets transient Objective-C buffers linger across async turns, and encoding outside the recorder lock races with the **200 ms** timer heartbeat.

            - Batch `RunEventInbox` mutations before publishing `RunSnapshot`
            - Maintain an incremental token-ID buffer instead of mapping every token array
            - Bound `RunSnapshot.log` so long runs cannot accumulate thousands of unused lines
            - Cache `decodePhaseAggregate` incrementally instead of re-folding every pass

            > Measurements must report the machine, OS, command line, spread across repeats, and thermal state.

            """,
        ]

        var tokens: [String] = []
        tokens.reserveCapacity(1_500)
        var sectionIndex = 0
        while tokens.count < 1_500 {
            let chunkSource = sections[sectionIndex % sections.count]
            sectionIndex += 1
            var cursor = chunkSource.startIndex
            var step = 0
            while cursor < chunkSource.endIndex && tokens.count < 1_500 {
                // Realistic 4-to-7 character BPE-like pieces, splitting across
                // emphasis delimiters, newlines, and code fences.
                let length = 4 + (step % 4)
                let next =
                    chunkSource.index(cursor, offsetBy: length, limitedBy: chunkSource.endIndex)
                    ?? chunkSource.endIndex
                tokens.append(String(chunkSource[cursor..<next]))
                cursor = next
                step += 1
            }
        }
        return tokens
    }

    private struct MemoryReading {
        let footprintBytes: UInt64
        let residentBytes: UInt64

        static func current() -> MemoryReading {
            MemoryReading(
                footprintBytes: ProcessFootprint.current()?.footprintBytes ?? 0,
                residentBytes: MemoryUsage.current()?.residentBytes ?? 0)
        }
    }

    private static func formatMB(_ bytes: Int64) -> String {
        String(format: "%.2f MB", Double(bytes) / 1_048_576.0)
    }

    private static func median(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let mid = sorted.count / 2
        if sorted.count % 2 == 0 {
            return (sorted[mid - 1] + sorted[mid]) / 2.0
        }
        return sorted[mid]
    }

    /// Reference full-reparse fresh range calculation matching pre-fix `ReplyFreshRange.between`.
    private static func referenceFreshRange(old: String, new: String) -> ReplyFreshRange? {
        guard new.count > old.count, new.hasPrefix(old) else { return nil }
        let newBlocks = MRAnswerMarkdown.blocks(in: new)
        guard let last = newBlocks.indices.last else { return nil }
        let oldBlocks = MRAnswerMarkdown.blocks(in: old)
        guard last < oldBlocks.count else { return ReplyFreshRange(block: last, offset: 0) }
        let sameKind: Bool
        switch (oldBlocks[last].kind, newBlocks[last].kind) {
        case (.code, .code): sameKind = true
        default: sameKind = oldBlocks[last].kind == newBlocks[last].kind
        }
        guard sameKind else { return ReplyFreshRange(block: last, offset: 0) }
        let before = ReplyFreshRange.drawn(oldBlocks[last])
        let after = ReplyFreshRange.drawn(newBlocks[last])
        guard after.count > before.count, after.hasPrefix(before) else { return nil }
        return ReplyFreshRange(block: last, offset: before.count)
    }

    // MARK: - Benchmark 1: Incremental Streaming Markdown Pipeline (1,500 tokens)

    /// Exercises the exact incremental Markdown pipeline used by `PendingTurnView`,
    /// `StreamingText`, and `ReplyText` across 1,500 streamed tokens, asserting O(1)
    /// per-chunk scaling and bounded non-MLX footprint growth.
    @MainActor
    func testStreamingMarkdown1500TokensScalingAndFootprint() {
        let tokens = Self.make1500TokenStream()
        XCTAssertEqual(tokens.count, 1_500)

        // Warm up Foundation Markdown / AttributedString one-time tables before measuring.
        autoreleasepool {
            _ = MRAnswerMarkdown.spokenText("Warmup **bold** `code`")
            _ = ReplyText.styled("Warmup **bold** `code`")
        }

        let startMem = MemoryReading.current()
        var peakFootprint = startMem.footprintBytes
        var peakResident = startMem.residentBytes

        var accumulated = ""
        accumulated.reserveCapacity(12_000)
        var document = MRAnswerMarkdown.StreamingDocument()

        var perTokenMs: [Double] = []
        perTokenMs.reserveCapacity(tokens.count)
        var lastBlockCount = 0
        var lastSpokenCount = 0

        let wallStart = CFAbsoluteTimeGetCurrent()
        for (index, token) in tokens.enumerated() {
            accumulated.append(token)
            let shown = ReplyText.shown(accumulated)

            let t0 = CFAbsoluteTimeGetCurrent()

            // Exercise BOTH StreamingText construction (what PendingAnswerBody calls on
            // every token) and incremental StreamingDocument update (what onChange runs).
            let view = StreamingText(text: shown, isStreaming: true, accessibilityName: "Qwen4")
            let update = document.update(to: view.text)
            let blockCount = document.blockCount
            let tailStyledCount = document.lastBlock?.styled.characters.count ?? 0
            let spokenCount = document.spokenText.count
            let freshBlock = update.freshBlock ?? -1

            let t1 = CFAbsoluteTimeGetCurrent()
            perTokenMs.append((t1 - t0) * 1_000.0)
            lastBlockCount = blockCount
            lastSpokenCount = spokenCount + tailStyledCount + max(0, freshBlock)

            if (index + 1) % 50 == 0 || index == tokens.count - 1 {
                let now = MemoryReading.current()
                if now.footprintBytes > peakFootprint { peakFootprint = now.footprintBytes }
                if now.residentBytes > peakResident { peakResident = now.residentBytes }
            }
        }
        let wallMs = (CFAbsoluteTimeGetCurrent() - wallStart) * 1_000.0
        let endMem = MemoryReading.current()

        let token50MedianMs = Self.median(Array(perTokenMs[40..<60]))
        let token1500MedianMs = Self.median(Array(perTokenMs[1_480..<1_500]))
        let ratio = token50MedianMs > 0 ? token1500MedianMs / token50MedianMs : 0
        let peakFootprintDelta = Int64(peakFootprint) - Int64(startMem.footprintBytes)
        let endFootprintDelta = Int64(endMem.footprintBytes) - Int64(startMem.footprintBytes)
        let peakRSSDelta = Int64(peakResident) - Int64(startMem.residentBytes)
        let endRSSDelta = Int64(endMem.residentBytes) - Int64(startMem.residentBytes)

        print(
            """
            [BENCH-MARKDOWN-INCREMENTAL-1500] blocks=\(lastBlockCount) chars=\(accumulated.count) check=\(lastSpokenCount)
              wall_ms=\(String(format: "%.1f", wallMs))
              tok50_med_ms=\(String(format: "%.3f", token50MedianMs)) tok1500_med_ms=\(String(format: "%.3f", token1500MedianMs)) ratio_1500_vs_50=\(String(format: "%.2fx", ratio))
              phys_footprint: start=\(Self.formatMB(Int64(startMem.footprintBytes))) peak_delta=\(Self.formatMB(peakFootprintDelta)) (\(String(format: "%.2f", Double(peakFootprintDelta) / 1024.0 / 1500.0)) KB/tok) end_delta=\(Self.formatMB(endFootprintDelta))
              resident_size:  start=\(Self.formatMB(Int64(startMem.residentBytes))) peak_delta=\(Self.formatMB(peakRSSDelta)) end_delta=\(Self.formatMB(endRSSDelta))
            """)

        // O(1) incremental target: per-chunk time at token 1,500 stays flat and
        // non-MLX footprint growth stays tightly bounded.
        XCTAssertLessThan(
            token1500MedianMs, 1.0,
            "per-token incremental Markdown time at token 1,500 (\(String(format: "%.3f", token1500MedianMs)) ms) exceeded 1.0 ms")
        XCTAssertLessThan(
            ratio, 3.0,
            "tok1500/tok50 ratio (\(String(format: "%.2fx", ratio))) indicates superlinear scaling")
        XCTAssertLessThan(
            peakFootprintDelta, 8 * 1_048_576,
            "peak phys_footprint growth (\(Self.formatMB(peakFootprintDelta))) exceeded 8 MB")
    }

    // MARK: - Correctness: 100% equivalence of incremental Markdown on all prefixes & edge cases

    @MainActor
    func testIncrementalMarkdownMatchesFullParseOnStreamedCheckpoints() {
        let tokens = Self.make1500TokenStream()
        var document = MRAnswerMarkdown.StreamingDocument()
        var accumulated = ""
        var previousShown = ""

        for (index, token) in tokens.enumerated() {
            accumulated.append(token)
            let shown = ReplyText.shown(accumulated)
            let update = document.update(to: shown)

            // Verify every single token's fresh range and blocks on the first 250 tokens
            // (covering every Markdown construct) and every 25th token thereafter plus final.
            let checkFull = index < 250 || index % 25 == 0 || index == tokens.count - 1
            if checkFull {
                let expectedBlocks = MRAnswerMarkdown.blocks(in: shown)
                let actualBlocks = document.allBlocks.map(\.block)
                XCTAssertEqual(actualBlocks, expectedBlocks, "blocks mismatch at token \(index)")

                let expectedFresh = Self.referenceFreshRange(old: previousShown, new: shown)
                let actualFresh: ReplyFreshRange? =
                    if let block = update.freshBlock, let offset = update.freshOffset {
                        ReplyFreshRange(block: block, offset: offset)
                    } else {
                        nil
                    }
                XCTAssertEqual(actualFresh, expectedFresh, "fresh range mismatch at token \(index)")

                let expectedSpoken = MRAnswerMarkdown.spokenText(shown)
                XCTAssertEqual(document.spokenText, expectedSpoken, "spokenText mismatch at token \(index)")
            }
            previousShown = shown
        }

        // Verify styled AttributedString on every final block matches ReplyText.styled.
        for rendered in document.allBlocks {
            if case .code = rendered.block.kind {
                XCTAssertEqual(rendered.styled, AttributedString(rendered.block.text))
            } else {
                XCTAssertEqual(rendered.styled, ReplyText.styled(rendered.block.text))
            }
        }
    }

    @MainActor
    func testIncrementalMarkdownEdgeCasesCharacterByCharacter() {
        let sample =
            "First line\nsecond line\n\n# Heading\n- bullet `code`\n  - nested **bold**\n1. one\n2) two\n> quote [docs](https://example.com)\n\n```swift\nlet x = 1\n```\nAfter\r\nCRLF line\n**Vien"
            + "na** done"

        var document = MRAnswerMarkdown.StreamingDocument()
        var previous = ""
        for length in 1...sample.count {
            let prefix = String(sample.prefix(length))
            let update = document.update(to: prefix)
            XCTAssertTrue(update.changed)

            let expectedBlocks = MRAnswerMarkdown.blocks(in: prefix)
            XCTAssertEqual(
                document.allBlocks.map(\.block), expectedBlocks,
                "blocks mismatch at char \(length)")
            XCTAssertEqual(
                document.spokenText, MRAnswerMarkdown.spokenText(prefix),
                "spokenText mismatch at char \(length)")

            let expectedFresh = Self.referenceFreshRange(old: previous, new: prefix)
            let actualFresh: ReplyFreshRange? =
                if let block = update.freshBlock, let offset = update.freshOffset {
                    ReplyFreshRange(block: block, offset: offset)
                } else {
                    nil
                }
            XCTAssertEqual(actualFresh, expectedFresh, "fresh mismatch at char \(length)")
            previous = prefix
        }

        // Idempotent no-op when source does not change.
        let noop = document.update(to: sample)
        XCTAssertFalse(noop.changed)
        XCTAssertNil(noop.freshBlock)

        // Non-append replacement resets cleanly.
        let replaced = document.update(to: "New **reply**")
        XCTAssertTrue(replaced.changed)
        XCTAssertNil(replaced.freshBlock)
        XCTAssertEqual(document.allBlocks.map(\.block), MRAnswerMarkdown.blocks(in: "New **reply**"))
        XCTAssertEqual(document.spokenText, "New reply")

        // Empty reset.
        let cleared = document.update(to: "")
        XCTAssertTrue(cleared.changed)
        XCTAssertEqual(document.blockCount, 0)
        XCTAssertEqual(document.spokenText, "")
    }

    /// Audit A1 + B1 regression: constructing `StreamingText(text: ...)` on every
    /// streamed token must perform O(1) work (zero Markdown parsing in `init`), not
    /// eagerly re-parse the entire growing reply on each SwiftUI body evaluation.
    @MainActor
    func testStreamingTextInitIsO1Across1500Tokens() {
        let tokens = Self.make1500TokenStream()
        var accumulated = ""
        accumulated.reserveCapacity(12_000)

        let startMem = MemoryReading.current()
        var peakFootprint = startMem.footprintBytes
        var perTokenMs: [Double] = []
        perTokenMs.reserveCapacity(tokens.count)
        var lastTextCount = 0

        let wallStart = CFAbsoluteTimeGetCurrent()
        for (index, token) in tokens.enumerated() {
            accumulated.append(token)
            let shown = ReplyText.shown(accumulated)

            let t0 = CFAbsoluteTimeGetCurrent()
            let view = StreamingText(text: shown, isStreaming: true, accessibilityName: "Qwen4")
            let t1 = CFAbsoluteTimeGetCurrent()

            lastTextCount = view.text.count
            perTokenMs.append((t1 - t0) * 1_000.0)
            if (index + 1) % 50 == 0 || index == tokens.count - 1 {
                let now = MemoryReading.current()
                if now.footprintBytes > peakFootprint { peakFootprint = now.footprintBytes }
            }
        }
        let wallMs = (CFAbsoluteTimeGetCurrent() - wallStart) * 1_000.0
        let tok50MedMs = Self.median(Array(perTokenMs[40..<60]))
        let tok1500MedMs = Self.median(Array(perTokenMs[1_480..<1_500]))
        let peakDelta = Int64(peakFootprint) - Int64(startMem.footprintBytes)

        print(
            """
            [BENCH-STREAMING-TEXT-INIT-1500] chars=\(lastTextCount) wall_ms=\(String(format: "%.2f", wallMs))
              tok50_med_ms=\(String(format: "%.4f", tok50MedMs)) tok1500_med_ms=\(String(format: "%.4f", tok1500MedMs))
              phys_footprint_peak_delta=\(Self.formatMB(peakDelta))
            """)

        XCTAssertLessThan(
            tok1500MedMs, 0.05,
            "StreamingText.init at token 1,500 took \(String(format: "%.4f", tok1500MedMs)) ms; init must be O(1)")
        XCTAssertLessThan(
            wallMs, 25.0,
            "1,500 StreamingText.init calls took \(String(format: "%.2f", wallMs)) ms; expected O(1) per call")
        XCTAssertLessThan(
            peakDelta, 4 * 1_048_576,
            "StreamingText.init peak footprint delta (\(Self.formatMB(peakDelta))) exceeded 4 MB")
    }

    /// Audit A2 regression: when a strict append causes `blockCount` to shrink
    /// (e.g. a trailing `>` quote line becoming `>x` or `---` becoming `---a`
    /// and merging into the preceding paragraph), `oldBlockAtLast` must come
    /// from the pre-update snapshot. Also verifies nested quote transition `>` -> `>>`.
    @MainActor
    func testStreamingDocumentFreshRangeWhenBlockCountShrinksOnAppend() {
        let shrinkingCases = [
            ("hello\n>", "hello\n>x"),
            ("hello\n>", "hello\n>x\n\n"),
            ("hello\n---", "hello\n---a"),
            ("hello\n---", "hello\n---a\n\n"),
        ]
        for (old, new) in shrinkingCases {
            var document = MRAnswerMarkdown.StreamingDocument(source: old)
            let update = document.update(to: new)
            XCTAssertEqual(document.blockCount, 1, "\(old) -> \(new)")
            XCTAssertEqual(update.freshBlock, 0, "\(old) -> \(new)")
            XCTAssertEqual(update.freshOffset, 5, "\(old) -> \(new)")
            XCTAssertEqual(
                ReplyFreshRange.between(old, new),
                ReplyFreshRange(block: 0, offset: 5),
                "ReplyFreshRange.between mismatch for \(old) -> \(new)")
        }

        // Nested quote `>` -> `>>` stays two blocks and updates quote depth from 1 to 2.
        var nested = MRAnswerMarkdown.StreamingDocument(source: "hello\n>")
        let nestedUpdate = nested.update(to: "hello\n>>")
        XCTAssertEqual(nested.blockCount, 2)
        XCTAssertEqual(nested.allBlocks.map(\.block), MRAnswerMarkdown.blocks(in: "hello\n>>"))
        XCTAssertEqual(nested.block(at: 1).block.kind, .quote(depth: 2))
        XCTAssertEqual(nestedUpdate.freshBlock, 1)
        XCTAssertEqual(nestedUpdate.freshOffset, 0)
        XCTAssertEqual(
            ReplyFreshRange.between("hello\n>", "hello\n>>"),
            ReplyFreshRange(block: 1, offset: 0))
    }

    /// Audit A3 regression: NFD -> NFC prefix normalization changes UTF-8 byte length
    /// despite canonical `String.hasPrefix` matching; `StreamingDocument` must require
    /// raw UTF-8 prefix alignment and rebuild safely rather than slicing mid-character.
    @MainActor
    func testStreamingDocumentHandlesNFDToNFCPrefixNormalizationWithoutSlicingMidCharacter() {
        let old = "a\u{0301}\nfoo"
        for new in ["\u{00E1}\nfoobar", "\u{00E1}\n\u{4F60}\u{597D}\u{4E16}\u{754C}"] {
            var document = MRAnswerMarkdown.StreamingDocument(source: old)
            let update = document.update(to: new)
            XCTAssertTrue(update.changed)
            XCTAssertNil(update.freshBlock)
            XCTAssertNil(update.freshOffset)
            XCTAssertEqual(
                document.allBlocks.map(\.block), MRAnswerMarkdown.blocks(in: new),
                "blocks corrupted on NFD->NFC transition to \(new)")
            XCTAssertEqual(
                document.spokenText, MRAnswerMarkdown.spokenText(new),
                "spokenText corrupted on NFD->NFC transition to \(new)")
        }
    }

    /// Audit A4 regression: leading blocks with empty spoken text (e.g. bare `>` or empty
    /// heading) must preserve the separating `\n` before subsequent blocks in `spokenText`.
    @MainActor
    func testStreamingDocumentSpokenTextPreservesNewlineAfterLeadingEmptyBlocks() {
        let leadingEmptyCases: [(String, String)] = [
            (">\nHello", "\nHello"),
            (">\nHello\n", "\nHello"),
            (">\nHello\n\n", "\nHello"),
            ("# \nHello", MRAnswerMarkdown.spokenText("# \nHello")),
        ]
        for (sample, expected) in leadingEmptyCases {
            XCTAssertEqual(
                MRAnswerMarkdown.spokenText(sample), expected,
                "reference spokenText for \(sample.debugDescription)")

            let direct = MRAnswerMarkdown.StreamingDocument(source: sample)
            XCTAssertEqual(
                direct.spokenText, expected,
                "direct StreamingDocument spokenText mismatch for \(sample.debugDescription)")

            var streamed = MRAnswerMarkdown.StreamingDocument()
            for length in 1...sample.count {
                _ = streamed.update(to: String(sample.prefix(length)))
            }
            XCTAssertEqual(
                streamed.spokenText, expected,
                "streamed StreamingDocument spokenText mismatch for \(sample.debugDescription)")
        }
    }

    /// Audit A5 regression: replacing `phaseSummaries` directly with the same element
    /// count must invalidate `DecodePhaseAccumulator` instead of returning stale data.
    func testRunSnapshotDecodePhaseAggregateInvalidatesOnSameCountDirectMutation() {
        let decodeA = RunPhaseSummary(
            passKind: .decode, passIndex: 1, passSeconds: 0.05,
            terms: [RunPhaseTerm(name: RunPhaseTermName.gpuWait, seconds: 0.03, count: 40)])
        let decodeB = RunPhaseSummary(
            passKind: .decode, passIndex: 2, passSeconds: 0.20,
            terms: [RunPhaseTerm(name: RunPhaseTermName.expertIOWait, seconds: 0.15, count: 80)])

        var snapshot = RunSnapshot()
        snapshot.appendPhaseSummary(decodeA)
        XCTAssertEqual(
            snapshot.decodePhaseAggregate, RunPhaseSummary.aggregate([decodeA]))

        // Same count (1 -> 1) direct replacement must invalidate the cached fold.
        snapshot.phaseSummaries = [decodeB]
        let expectedB = RunPhaseSummary.aggregate([decodeB])
        XCTAssertEqual(snapshot.decodePhaseAggregate, expectedB)

        var directB = RunSnapshot()
        directB.phaseSummaries = [decodeB]
        XCTAssertEqual(snapshot, directB)
        XCTAssertEqual(snapshot.decodePhaseAggregate, directB.decodePhaseAggregate)
    }

    #if os(macOS)
        @MainActor
        func testStreamingTextRendersIdenticallyToReplyText() throws {
            let answer = """
                ## Summary

                The capital of Austria is **Vienna** (German: *Wien*) with `inline` code.

                - First bullet
                - Second bullet

                ```swift
                let city = "Vienna"
                ```
                """

            func render(_ view: some View, scheme: ColorScheme) throws -> Data {
                let renderer = ImageRenderer(
                    content: view
                        .frame(width: 620, alignment: .leading)
                        .padding(16)
                        .background(MRColor.background)
                        .environment(\.colorScheme, scheme))
                renderer.scale = 2
                let image = try XCTUnwrap(renderer.nsImage)
                return try XCTUnwrap(image.tiffRepresentation)
            }

            for scheme in [ColorScheme.light, ColorScheme.dark] {
                let staticData = try render(ReplyText(source: answer), scheme: scheme)
                let streamingData = try render(
                    StreamingText(text: answer, isStreaming: false), scheme: scheme)
                XCTAssertEqual(
                    streamingData, staticData,
                    "StreamingText and ReplyText rendered differently in \(scheme)")
            }
        }
    #endif

    // MARK: - Benchmark 2: RunTraceRecorder (1,500-token run + concurrency)

    func testRunTraceRecorder1500TokenFootprintAndCompleteness() throws {
        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-trace-bench-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let conversationID = UUID()
        let startedAt = Date()
        let recorder = try XCTUnwrap(
            RunTraceRecorder(
                directory: dir, conversationID: conversationID, startedAt: startedAt,
                recordsTokenIDs: false))

        let startMem = MemoryReading.current()
        var peakFootprint = startMem.footprintBytes
        var peakResident = startMem.residentBytes

        let wallStart = CFAbsoluteTimeGetCurrent()
        recorder.record(
            RunTraceRecorder.Start(
                at: startedAt, conversation: conversationID.uuidString,
                model: ModelID.qwen4_35BA3B.rawValue, scale: "product",
                declaredBudgetBytes: 6_960_000_000, maximumNewTokens: 1_500,
                promptTokenCount: 31, policy: nil, pinPlan: nil,
                footprintBytes: startMem.footprintBytes, residentBytes: startMem.residentBytes,
                availableBytes: 7_000_000_000, gitRevision: "bench"))
        recorder.beginHeartbeat(
            declaredBudgetBytes: 6_960_000_000, startedAt: startedAt, interval: 3_600,
            memory: { (footprint: 5_000_000_000, resident: 1_200_000_000, available: 7_000_000_000) },
            compressed: { 128_000_000 },
            now: { startedAt.addingTimeInterval(1.0) })

        for i in 0..<1_500 {
            recorder.record(
                RunTraceRecorder.Token(
                    index: i, id: nil, seconds: 0.06, prefill: i == 0, reader: nil))
            if i % 2 == 0 {
                recorder.record(
                    RunTraceRecorder.Sample(
                        elapsed: Double(i) * 0.06, stage: "decode", phase: "decode \(i)",
                        block: 39, blockCount: 40,
                        footprintBytes: 5_000_000_000 + UInt64(i) * 22_000,
                        residentBytes: 1_200_000_000,
                        budgetedFootprintBytes: 5_000_000_000,
                        peakFootprintBytes: 5_000_000_000 + UInt64(i) * 22_000,
                        entryFootprintBytes: 200_000_000,
                        declaredBudgetBytes: 6_960_000_000,
                        availableBytes: 7_000_000_000,
                        mlxActiveBytes: 1_000_000_000 + UInt64(i) * 22_000,
                        mlxCacheBytes: 64_000_000,
                        sentryChecks: UInt64(i), sentryWorstOvershootBytes: 0,
                        tokens: i + 1, thermalState: "nominal"))
                recorder.record(
                    RunTraceRecorder.Pass(
                        RunPhaseSummary(
                            passKind: i == 0 ? .prefill : .decode,
                            passIndex: i, passSeconds: 0.06,
                            terms: [
                                RunPhaseTerm(name: RunPhaseTermName.gpuWait, seconds: 0.035, count: 40),
                                RunPhaseTerm(name: RunPhaseTermName.expertIOWait, seconds: 0.015),
                            ])))
            }
            if i % 3 == 0 {
                recorder.recordHeartbeatSample()
            }
            if (i + 1) % 100 == 0 {
                let now = MemoryReading.current()
                if now.footprintBytes > peakFootprint { peakFootprint = now.footprintBytes }
                if now.residentBytes > peakResident { peakResident = now.residentBytes }
            }
        }
        recorder.record(
            RunTraceRecorder.End(
                at: startedAt.addingTimeInterval(90), elapsed: 90, outcome: "finished",
                tokens: 1_500, peakFootprintBytes: 5_033_000_000, budgetRespected: true,
                namedError: nil))

        let wallMs = (CFAbsoluteTimeGetCurrent() - wallStart) * 1_000.0
        let endMem = MemoryReading.current()

        let attrs = try FileManager.default.attributesOfItem(atPath: recorder.url.path)
        let fileSize = (attrs[.size] as? NSNumber)?.int64Value ?? 0
        let contentsVerdict = RunTraceRecorder.contents(of: recorder.url)
        let postInspectMem = MemoryReading.current()

        let peakDelta = Int64(peakFootprint) - Int64(startMem.footprintBytes)
        let endDelta = Int64(endMem.footprintBytes) - Int64(startMem.footprintBytes)
        let inspectDelta = Int64(postInspectMem.footprintBytes) - Int64(endMem.footprintBytes)

        print(
            """
            [BENCH-TRACE-1500] file_bytes=\(fileSize) wall_ms=\(String(format: "%.1f", wallMs))
              phys_footprint: start=\(Self.formatMB(Int64(startMem.footprintBytes))) peak_delta=\(Self.formatMB(peakDelta)) end_delta=\(Self.formatMB(endDelta)) post_inspect_delta=\(Self.formatMB(inspectDelta))
              resident_size:  start=\(Self.formatMB(Int64(startMem.residentBytes))) peak_delta=\(Self.formatMB(Int64(peakResident) - Int64(startMem.residentBytes)))
            """)

        XCTAssertEqual(contentsVerdict, .noTokenIDs)
        XCTAssertLessThan(
            peakDelta, 16 * 1_048_576,
            "RunTraceRecorder peak footprint delta (\(Self.formatMB(peakDelta))) exceeded 16 MB")
    }

    func testRunTraceRecorderConcurrentRecordAndHeartbeatProducesValidNDJSON() throws {
        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-trace-conc-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let conversationID = UUID()
        let startedAt = Date()
        let recorder = try XCTUnwrap(
            RunTraceRecorder(
                directory: dir, conversationID: conversationID, startedAt: startedAt,
                recordsTokenIDs: false))
        recorder.record(
            RunTraceRecorder.Start(
                at: startedAt, conversation: conversationID.uuidString,
                model: ModelID.qwen4_35BA3B.rawValue, scale: "product",
                declaredBudgetBytes: 6_960_000_000, maximumNewTokens: 200,
                promptTokenCount: 10, policy: nil, pinPlan: nil,
                footprintBytes: 1_000, residentBytes: 2_000, availableBytes: nil,
                gitRevision: "bench"))
        recorder.beginHeartbeat(
            declaredBudgetBytes: 6_960_000_000, startedAt: startedAt, interval: 3_600,
            memory: { (footprint: 1_000, resident: 2_000, available: nil) },
            compressed: { 500 },
            now: { startedAt.addingTimeInterval(0.5) })

        let group = DispatchGroup()
        let queueA = DispatchQueue(label: "trace-stress-a", attributes: .concurrent)
        let queueB = DispatchQueue(label: "trace-stress-b", attributes: .concurrent)
        for i in 0..<200 {
            group.enter()
            queueA.async {
                recorder.record(
                    RunTraceRecorder.Token(index: i, id: nil, seconds: 0.01, prefill: i == 0))
                group.leave()
            }
            group.enter()
            queueB.async {
                recorder.recordHeartbeatSample()
                group.leave()
            }
        }
        group.wait()
        recorder.record(
            RunTraceRecorder.End(
                at: startedAt.addingTimeInterval(2), elapsed: 2, outcome: "finished",
                tokens: 200, peakFootprintBytes: 1_000, budgetRespected: true, namedError: nil))

        XCTAssertEqual(RunTraceRecorder.contents(of: recorder.url), .noTokenIDs)
        let text = try String(contentsOf: recorder.url, encoding: .utf8)
        let lines = text.split(separator: "\n")
        XCTAssertEqual(lines.count, 402)  // 1 start + 200 token + 200 timer + 1 end
    }

    // MARK: - Benchmark 3: Full RunController + RunTraceRecorder 1,500-token pipeline

    @MainActor
    func testRunController1500TokenEndToEndPipelineFootprint() async throws {
        let tokens = Self.make1500TokenStream()
        let fullText = tokens.joined()

        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-pipeline-bench-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let conversationID = UUID()
        let startedAt = Date()
        let recorder = try XCTUnwrap(
            RunTraceRecorder(
                directory: dir, conversationID: conversationID, startedAt: startedAt,
                recordsTokenIDs: false))

        let runner = Streaming1500TokenRunner(pieces: tokens)
        let request = RunRequest(
            model: .qwen4_35BA3B,
            artifact: ArtifactReference(root: URL(fileURLWithPath: "/tmp/qwen4-bench")),
            prompt: .tokenIDs(Array(1...30)),
            memoryBudgetBytes: 6_960_000_000,
            maximumNewTokens: tokens.count,
            workingDirectory: dir)

        let controller = RunController()
        let ended = expectation(description: "1,500-token pipeline ended")
        controller.onTurnEnded = { _ in ended.fulfill() }

        let startMem = MemoryReading.current()
        let wallStart = CFAbsoluteTimeGetCurrent()
        controller.start(
            runner: runner,
            request: request,
            linkCeiling: nil,
            layerCount: 40,
            storedBytesPerLayer: 1_000_000,
            widenedBytesPerLayer: 2_000_000,
            decodeTokens: { ids in
                ids.map { tokens[$0 % tokens.count] }.joined()
            },
            trace: recorder,
            traceStart: AppModel.traceStart(
                conversationID: conversationID, startedAt: startedAt,
                request: request, runner: runner, recordsTokenIDs: false,
                pinPlan: nil, statedBudgetBytes: 6_960_000_000,
                deviceCeilingBytes: 12_000_000_000))

        await fulfillment(of: [ended], timeout: 60)
        let wallMs = (CFAbsoluteTimeGetCurrent() - wallStart) * 1_000.0
        let endMem = MemoryReading.current()

        let snapshot = controller.snapshot
        let decodeAggStart = CFAbsoluteTimeGetCurrent()
        let agg = snapshot.decodePhaseAggregate
        let decodeAggMs = (CFAbsoluteTimeGetCurrent() - decodeAggStart) * 1_000.0

        // Verify incremental decodePhaseAggregate matches full RunPhaseSummary.aggregate.
        let referenceAgg = RunPhaseSummary.aggregate(
            snapshot.phaseSummaries.filter { $0.passKind == .decode })
        XCTAssertEqual(agg, referenceAgg)

        print(
            """
            [BENCH-PIPELINE-1500] wall_ms=\(String(format: "%.1f", wallMs)) tokens=\(snapshot.tokens.count) passes=\(snapshot.phaseSummaries.count) logs=\(snapshot.log.count) decodeAgg_ms=\(String(format: "%.4f", decodeAggMs))
              phys_footprint: start=\(Self.formatMB(Int64(startMem.footprintBytes))) end_delta=\(Self.formatMB(Int64(endMem.footprintBytes) - Int64(startMem.footprintBytes)))
              resident_size:  start=\(Self.formatMB(Int64(startMem.residentBytes))) end_delta=\(Self.formatMB(Int64(endMem.residentBytes) - Int64(startMem.residentBytes)))
            """)

        XCTAssertEqual(snapshot.state, .finished)
        XCTAssertEqual(snapshot.tokens.count, 1_500)
        XCTAssertEqual(snapshot.generatedText, fullText)
        XCTAssertNotNil(agg)
        XCTAssertLessThan(decodeAggMs, 0.2, "incremental decodePhaseAggregate should be O(1)")
        XCTAssertEqual(RunTraceRecorder.contents(of: recorder.url), .noTokenIDs)
        XCTAssertLessThanOrEqual(
            snapshot.log.count, RunSnapshot.maximumLogLines,
            "RunSnapshot.log exceeded maximumLogLines (\(RunSnapshot.maximumLogLines))")
        controller.clear()
    }

    func testIncrementalDecodePhaseAggregateMatchesFullAggregateAndFallback() {
        var snapshot = RunSnapshot()
        let prefill = RunPhaseSummary(
            passKind: .prefill, passIndex: 0, passSeconds: 1.2,
            terms: [RunPhaseTerm(name: RunPhaseTermName.gpuWait, seconds: 0.9, count: 40)])
        snapshot.appendPhaseSummary(prefill)
        XCTAssertNil(snapshot.decodePhaseAggregate)

        let reads = RunExpertReads(
            tileReads: 0, bundleReads: 120, missedExperts: 120, bytes: 100_000_000,
            readSeconds: 0.02, queueSeconds: 0.005, maxInFlight: 8)
        let gaps = RunWalkGaps(
            buffers: 40, gaps: 39, gpuIdleSeconds: 0.002, waits: 4, wakeSeconds: 0.0004)
        for i in 1...10 {
            let summary = RunPhaseSummary(
                passKind: .decode, passIndex: i, passSeconds: 0.05,
                terms: [
                    RunPhaseTerm(name: RunPhaseTermName.gpuWait, seconds: 0.03, count: 40),
                    RunPhaseTerm(
                        name: RunPhaseTermName.expertIOWait, seconds: 0.015,
                        count: i == 5 ? nil : 40),
                    RunPhaseTerm(
                        name: "nativeLayerGPU", seconds: 0.028, count: 40, isInsidePass: false),
                ],
                expertReads: i == 7 ? nil : reads,
                walkGaps: i % 2 == 0 ? gaps : nil)
            snapshot.appendPhaseSummary(summary)
        }

        let expected = RunPhaseSummary.aggregate(
            snapshot.phaseSummaries.filter { $0.passKind == .decode })
        XCTAssertEqual(snapshot.decodePhaseAggregate, expected)

        // Cache-transparent Equatable: a snapshot populated via `appendPhaseSummary`
        // equals one whose `phaseSummaries` was assigned directly.
        var direct = RunSnapshot()
        direct.phaseSummaries = snapshot.phaseSummaries
        XCTAssertEqual(snapshot, direct)

        // Direct mutation of `phaseSummaries` falls back cleanly to full aggregate.
        snapshot.phaseSummaries.append(
            RunPhaseSummary(
                passKind: .decode, passIndex: 99, passSeconds: 0.1,
                terms: [RunPhaseTerm(name: RunPhaseTermName.gpuWait, seconds: 0.08, count: 40)]))
        let fallbackExpected = RunPhaseSummary.aggregate(
            snapshot.phaseSummaries.filter { $0.passKind == .decode })
        XCTAssertEqual(snapshot.decodePhaseAggregate, fallbackExpected)
    }
}

/// Deterministic fast runner emitting 1,500 tokens + layer phases + telemetry +
/// pass summaries + per-pass logs to exercise the full App streaming pipeline.
private final class Streaming1500TokenRunner: RunnerFacade, @unchecked Sendable {
    let pieces: [String]

    init(pieces: [String]) {
        self.pieces = pieces
    }

    var capabilities: RunnerCapabilities {
        RunnerCapabilities(
            model: .qwen4_35BA3B,
            layout: .qwen4Container,
            supportedKnobs: [],
            minimumBudgetBytes: 1_000_000_000,
            maximumNewTokens: 4_096,
            acceptsTextPrompts: false,
            requiresMLX: false,
            tokenEventGranularity: .perToken)
    }

    func validate(_ request: RunRequest) throws {}

    func start(_ request: RunRequest) throws -> RunSession {
        let handle = RunHandleID()
        let pieces = self.pieces
        let (events, continuation) = AsyncThrowingStream<RunEvent, Error>.makeStream()
        let task = Task.detached(priority: .userInitiated) {
            let startedAt = Date()
            continuation.yield(
                .accepted(
                    RunAcceptance(
                        handle: handle, model: request.model,
                        declaredBudgetBytes: request.memoryBudgetBytes,
                        pinPlan: nil, effectiveKnobs: request.knobs,
                        artifactRoot: request.artifact.root.path, startedAt: startedAt)))

            var ids: [Int] = []
            ids.reserveCapacity(pieces.count)

            for (index, piece) in pieces.enumerated() {
                if Task.isCancelled { break }
                if index % 2 == 0 {
                    for layer in [0, 10, 20, 39] {
                        continuation.yield(
                            .phase(
                                RunPhase(
                                    name: index == 0 ? "prefill" : "decode \(index)",
                                    generationStage: index == 0 ? .prefill : .decode,
                                    fraction: Double(layer + 1) / 40.0,
                                    detail: "block \(layer)/40")))
                    }
                }
                ids.append(index)
                continuation.yield(
                    .token(
                        TokenEvent(
                            index: index, tokenID: index, text: piece,
                            secondsSincePreviousToken: 0.05, isPrefillToken: index == 0)))
                if index % 2 == 0 {
                    let telemetry = RunTelemetry(
                        at: startedAt.addingTimeInterval(Double(index) * 0.05),
                        elapsed: Double(index) * 0.05,
                        phase: index == 0 ? "prefill" : "decode \(index)",
                        tokensPerSecond: 15.0,
                        generationStage: index == 0 ? .prefill : .decode,
                        bytes: ByteAccounting(totalBytesRead: UInt64(index + 1) * 1_000_000),
                        bytesPerSecond: 100_000_000,
                        bytesPerToken: 1_000_000,
                        decodeTokensCompleted: max(0, index),
                        declaredBudgetBytes: request.memoryBudgetBytes,
                        footprintBytes: 5_000_000_000,
                        peakFootprintBytes: 5_000_000_000,
                        entryFootprintBytes: 200_000_000,
                        residentBytes: 1_200_000_000,
                        availableBytes: 7_000_000_000,
                        mlxActiveBytes: 1_000_000_000,
                        mlxCacheBytes: 64_000_000,
                        mlxPeakBytes: 1_064_000_000,
                        thermalState: .nominal,
                        lowPowerMode: false,
                        batteryLevel: nil)
                    continuation.yield(.telemetry(telemetry))
                    continuation.yield(
                        .phaseSummary(
                            RunPhaseSummary(
                                passKind: index == 0 ? .prefill : .decode,
                                passIndex: index, passSeconds: 0.05,
                                terms: [
                                    RunPhaseTerm(name: RunPhaseTermName.gpuWait, seconds: 0.03, count: 40),
                                    RunPhaseTerm(name: RunPhaseTermName.expertIOWait, seconds: 0.015),
                                ])))
                    continuation.yield(.log("pass \(index) completed"))
                }
                if index % 10 == 9 {
                    try? await Task.sleep(for: .milliseconds(1))
                }
            }

            let finalTelemetry = RunTelemetry(
                at: startedAt.addingTimeInterval(Double(pieces.count) * 0.05),
                elapsed: Double(pieces.count) * 0.05,
                phase: "done",
                tokensPerSecond: 15.0,
                generationStage: .terminal,
                bytes: ByteAccounting(totalBytesRead: UInt64(pieces.count) * 1_000_000),
                bytesPerSecond: 100_000_000,
                bytesPerToken: 1_000_000,
                decodeTokensCompleted: max(0, pieces.count - 1),
                declaredBudgetBytes: request.memoryBudgetBytes,
                footprintBytes: 5_000_000_000,
                peakFootprintBytes: 5_000_000_000,
                entryFootprintBytes: 200_000_000,
                residentBytes: 1_200_000_000,
                availableBytes: 7_000_000_000,
                mlxActiveBytes: 1_000_000_000,
                mlxCacheBytes: 64_000_000,
                mlxPeakBytes: 1_064_000_000,
                thermalState: .nominal,
                lowPowerMode: false,
                batteryLevel: nil)

            let summary = RunSummary(
                handle: handle, model: request.model,
                tokenIDs: ids, text: pieces.joined(),
                wallSeconds: Double(pieces.count) * 0.05,
                tokensPerSecond: 15.0,
                finalTelemetry: finalTelemetry,
                peakFootprintBytes: 5_000_000_000,
                budgetRespected: true,
                thermalTrail: [],
                logitsDigest: nil,
                resultJSON: nil,
                resultJSONFilename: nil,
                headline: "Finished",
                lines: [],
                gitRevision: "bench",
                finishReason: "eos")
            continuation.yield(.finished(summary))
            continuation.finish()
        }

        return RunSession(handle: handle, events: events, cancel: { task.cancel() })
    }
}

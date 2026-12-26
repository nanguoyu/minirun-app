import Foundation
import StorageCore
import SwiftUI
import XCTest

@testable import MinirunApp

/// Unit, parity, rendering, and 1,500-token stress tests for GFM tables and complex
/// Markdown in `MRAnswerMarkdown`, `ReplyText`, and `StreamingText`.
final class MarkdownRenderingTests: XCTestCase {

    // MARK: - GFM pipe table parsing

    func testGFMPipeTableAlignmentsEscapedPipesInlineCodeAndJaggedRows() throws {
        let source = #"""
            | Model | Active | Memory | Expression | Notes |
            | :--- | :---: | ---: | --- | ---: |
            | **Qwen4** | `3B` | 3.5 GB | `a | b` | Fast, 支持中文 |
            | *DeepSeek* | `12B` | 6.0 GB | `c \| d` and x \| y | ~~old~~ [docs](https://example.com) |
            | Short | `1B` |
            | Extra | `2B` | 1.0 GB | ok | kept | truncated |
            | | `0B` | | | |
            """#

        let blocks = MRAnswerMarkdown.blocks(in: source)
        XCTAssertEqual(blocks.count, 1)
        guard case .table(let table) = blocks[0].kind else {
            return XCTFail("Expected .table block, got \(blocks)")
        }

        XCTAssertEqual(table.headers, ["Model", "Active", "Memory", "Expression", "Notes"])
        XCTAssertEqual(table.alignments, [.leading, .center, .trailing, .leading, .trailing])
        XCTAssertEqual(table.rows.count, 5)
        XCTAssertEqual(
            table.rows[0], ["**Qwen4**", "`3B`", "3.5 GB", "`a | b`", "Fast, 支持中文"])
        XCTAssertEqual(
            table.rows[1],
            ["*DeepSeek*", "`12B`", "6.0 GB", "`c | d` and x | y", "~~old~~ [docs](https://example.com)"])
        // Short row padded to header count.
        XCTAssertEqual(table.rows[2], ["Short", "`1B`", "", "", ""])
        // Overlong row truncated to header count.
        XCTAssertEqual(table.rows[3], ["Extra", "`2B`", "1.0 GB", "ok", "kept"])
        // Empty cells preserved.
        XCTAssertEqual(table.rows[4], ["", "`0B`", "", "", ""])

        // Rendered cells have inline formatting and non-navigating links.
        let rendered = MRAnswerMarkdown.RenderedBlock(block: blocks[0])
        let renderedTable = try XCTUnwrap(rendered.table)
        XCTAssertEqual(renderedTable.rows[0][0].drawn, "Qwen4")
        XCTAssertTrue(
            renderedTable.rows[0][0].styled.runs.contains {
                $0.inlinePresentationIntent?.contains(.stronglyEmphasized) == true
            })
        XCTAssertEqual(renderedTable.rows[0][3].drawn, "a | b")
        XCTAssertTrue(
            renderedTable.rows[0][3].styled.runs.contains {
                $0.inlinePresentationIntent?.contains(.code) == true
            })
        XCTAssertEqual(renderedTable.rows[1][3].drawn, "c | d and x | y")
        XCTAssertEqual(renderedTable.rows[1][4].drawn, "old docs (https://example.com)")
        XCTAssertTrue(renderedTable.rows[1][4].styled.runs.allSatisfy { $0.link == nil })
        XCTAssertTrue(
            renderedTable.rows[1][4].styled.runs.contains {
                $0.inlinePresentationIntent?.contains(.strikethrough) == true
                    && $0.swiftUI.strikethroughStyle == .single
            })

        // VoiceOver spokenText pairs headers with non-empty cell values.
        XCTAssertTrue(rendered.spoken.contains("Model, Active, Memory, Expression, Notes"))
        XCTAssertTrue(
            rendered.spoken.contains(
                "Model: Qwen4, Active: 3B, Memory: 3.5 GB, Expression: a | b, Notes: Fast, 支持中文"))
    }

    func testTableWithoutOuterPipesSingleColumnAndNonTableDisambiguation() {
        // Optional outer pipes.
        let barePipes = """
            Name | Score
            --- | ---:
            Alpha | 99
            Beta | 87
            """
        let bareBlocks = MRAnswerMarkdown.blocks(in: barePipes)
        XCTAssertEqual(bareBlocks.count, 1)
        if case .table(let table) = bareBlocks[0].kind {
            XCTAssertEqual(table.headers, ["Name", "Score"])
            XCTAssertEqual(table.alignments, [.leading, .trailing])
            XCTAssertEqual(table.rows, [["Alpha", "99"], ["Beta", "87"]])
        } else {
            XCTFail("Expected .table for bare-pipe GFM table")
        }

        // Single-column table with pipes.
        let oneCol = """
            | Metric |
            | :---: |
            | 42 |
            """
        let oneColBlocks = MRAnswerMarkdown.blocks(in: oneCol)
        XCTAssertEqual(oneColBlocks.count, 1)
        if case .table(let table) = oneColBlocks[0].kind {
            XCTAssertEqual(table.headers, ["Metric"])
            XCTAssertEqual(table.alignments, [.center])
            XCTAssertEqual(table.rows, [["42"]])
        } else {
            XCTFail("Expected 1-column .table")
        }

        // Plain line followed by `---` is paragraph + thematicBreak, NOT a table.
        let notTable = """
            Title
            ---
            """
        XCTAssertEqual(
            MRAnswerMarkdown.blocks(in: notTable).map(\.kind),
            [.paragraph, .thematicBreak])

        // Pipe line followed by bare `---` (no pipe in delimiter) is paragraph + thematicBreak.
        let pipeThenRule = """
            | Title |
            ---
            """
        XCTAssertEqual(
            MRAnswerMarkdown.blocks(in: pipeThenRule).map(\.kind),
            [.paragraph, .thematicBreak])

        // Pipe inside inline code alone does not start a table.
        let codePipe = """
            Use `a | b` for bitwise OR
            ---
            """
        XCTAssertEqual(
            MRAnswerMarkdown.blocks(in: codePipe).map(\.kind),
            [.paragraph, .thematicBreak])

        // Paragraph immediately preceding a table without blank line splits cleanly.
        let attached = """
            Summary:
            | A | B |
            | --- | --- |
            | 1 | 2 |
            After table
            """
        let attachedBlocks = MRAnswerMarkdown.blocks(in: attached)
        XCTAssertEqual(attachedBlocks.count, 3)
        XCTAssertEqual(attachedBlocks[0], MRAnswerMarkdown.Block(kind: .paragraph, text: "Summary:"))
        if case .table(let table) = attachedBlocks[1].kind {
            XCTAssertEqual(table.headers, ["A", "B"])
            XCTAssertEqual(table.rows, [["1", "2"]])
        } else {
            XCTFail("Expected attached table")
        }
        XCTAssertEqual(
            attachedBlocks[2], MRAnswerMarkdown.Block(kind: .paragraph, text: "After table"))
    }

    func testTableEscapedBackslashBeforePipeAndCRLF() {
        let source = "| Col1 | Col2 |\r\n| --- | --- |\r\n| path\\\\ | ok |\r\n| tail \\| | end |\r\n"
        let blocks = MRAnswerMarkdown.blocks(in: source)
        XCTAssertEqual(blocks.count, 1)
        guard case .table(let table) = blocks[0].kind else {
            return XCTFail("Expected CRLF table")
        }
        XCTAssertEqual(table.headers, ["Col1", "Col2"])
        XCTAssertEqual(table.rows[0], ["path\\\\", "ok"])
        XCTAssertEqual(table.rows[1], ["tail |", "end"])

        // Unmatched double backticks must not pair with a later single backtick across `|`.
        XCTAssertEqual(
            MRAnswerMarkdown.splitTableRow("| ``a` | b |"),
            ["``a`", "b"])
        XCTAssertTrue(MRAnswerMarkdown.containsUnescapedPipe("| ``a` | b |"))
    }

    func testTableEscapedBacktickDoesNotSwallowPipeSeparator() {
        // Case 1: fenced-pipe row with escaped backticks across an unescaped `|`.
        let fencedRow = "| A | B |\n| --- | --- |\n| \\`left | right\\` |"
        let fencedBlocks = MRAnswerMarkdown.blocks(in: fencedRow)
        XCTAssertEqual(fencedBlocks.count, 1)
        if case .table(let table) = fencedBlocks[0].kind {
            XCTAssertEqual(table.rows, [["\\`left", "right\\`"]])
        } else {
            XCTFail("Expected table for case 1, got \(fencedBlocks)")
        }

        // Case 2: bare-pipe row with escaped backticks across an unescaped `|`.
        let bareRow = "A | B\n--- | ---\n\\`left | right\\`"
        XCTAssertTrue(MRAnswerMarkdown.containsUnescapedPipe("\\`left | right\\`"))
        XCTAssertEqual(
            MRAnswerMarkdown.splitTableRow("\\`left | right\\`"),
            ["\\`left", "right\\`"])
        let bareBlocks = MRAnswerMarkdown.blocks(in: bareRow)
        XCTAssertEqual(bareBlocks.count, 1)
        if case .table(let table) = bareBlocks[0].kind {
            XCTAssertEqual(table.rows, [["\\`left", "right\\`"]])
        } else {
            XCTFail("Expected table for case 2, got \(bareBlocks)")
        }

        // Case 3: bare-pipe header with escaped backticks across an unescaped `|`.
        let bareHeader = "\\`left | right\\`\n--- | ---\n1 | 2"
        let headerBlocks = MRAnswerMarkdown.blocks(in: bareHeader)
        XCTAssertEqual(headerBlocks.count, 1)
        if case .table(let table) = headerBlocks[0].kind {
            XCTAssertEqual(table.headers, ["\\`left", "right\\`"])
            XCTAssertEqual(table.rows, [["1", "2"]])
        } else {
            XCTFail("Expected table for case 3, got \(headerBlocks)")
        }
    }

    // MARK: - Complex Markdown constructs

    func testThematicBreaksVariableFencesTaskListsQuotesHeadingsAndStrikethrough() {
        let source = #"""
            # Heading One ##
            ## Heading C#
            ###### Level Six

            ---
            ***
            _ _ _

            - [ ] Pending task
            - [x] Finished task
              - [X] Nested done
            - [x]not a task
            - [link](https://example.com)
            	- Tab nested bullet

            > Line one of quote
            > Line two of quote
            >> Nested quote line
            > > Second nested line
            > > > Deep quote

            >5 is greater than five

            ````markdown
            ```swift
            let nested = true
            ```
            ````

            ~~~python
            x = "tilde fence"
            ~~~

            Inline ```code``` stays paragraph with ~~strikethrough~~ and ***bold italic***.
            """#

        let blocks = MRAnswerMarkdown.blocks(in: source)
        XCTAssertEqual(blocks[0], .init(kind: .heading(level: 1), text: "Heading One"))
        XCTAssertEqual(blocks[1], .init(kind: .heading(level: 2), text: "Heading C#"))
        XCTAssertEqual(blocks[2], .init(kind: .heading(level: 6), text: "Level Six"))
        XCTAssertEqual(blocks[3].kind, .thematicBreak)
        XCTAssertEqual(blocks[4].kind, .thematicBreak)
        XCTAssertEqual(blocks[5].kind, .thematicBreak)

        XCTAssertEqual(blocks[6], .init(kind: .task(checked: false), text: "Pending task", indent: 0))
        XCTAssertEqual(blocks[7], .init(kind: .task(checked: true), text: "Finished task", indent: 0))
        XCTAssertEqual(blocks[8], .init(kind: .task(checked: true), text: "Nested done", indent: 1))
        XCTAssertEqual(blocks[9], .init(kind: .bullet, text: "[x]not a task", indent: 0))
        XCTAssertEqual(
            blocks[10], .init(kind: .bullet, text: "[link](https://example.com)", indent: 0))
        XCTAssertEqual(blocks[11], .init(kind: .bullet, text: "Tab nested bullet", indent: 1))

        XCTAssertEqual(
            blocks[12],
            .init(kind: .quote(depth: 1), text: "Line one of quote\nLine two of quote"))
        XCTAssertEqual(
            blocks[13],
            .init(kind: .quote(depth: 2), text: "Nested quote line\nSecond nested line"))
        XCTAssertEqual(blocks[14], .init(kind: .quote(depth: 3), text: "Deep quote"))
        XCTAssertEqual(blocks[15], .init(kind: .paragraph, text: ">5 is greater than five"))

        XCTAssertEqual(
            blocks[16],
            .init(
                kind: .code(language: "markdown"),
                text: "```swift\nlet nested = true\n```"))
        XCTAssertEqual(
            blocks[17],
            .init(kind: .code(language: "python"), text: "x = \"tilde fence\""))
        XCTAssertEqual(blocks[18].kind, .paragraph)

        // Verify strikethrough and bold+italic attributes on the final paragraph.
        let renderedLast = MRAnswerMarkdown.RenderedBlock(block: blocks[18])
        XCTAssertTrue(
            renderedLast.styled.runs.contains {
                $0.inlinePresentationIntent?.contains(.strikethrough) == true
                    && $0.swiftUI.strikethroughStyle == .single
            })
        XCTAssertTrue(
            renderedLast.styled.runs.contains {
                $0.inlinePresentationIntent?.contains(.stronglyEmphasized) == true
                    && $0.inlinePresentationIntent?.contains(.emphasized) == true
            })

        // Verify VoiceOver spoken text for task items.
        XCTAssertEqual(MRAnswerMarkdown.RenderedBlock(block: blocks[6]).spoken, "Unchecked: Pending task")
        XCTAssertEqual(MRAnswerMarkdown.RenderedBlock(block: blocks[7]).spoken, "Checked: Finished task")
    }

    // MARK: - Character-by-character batch vs streaming parity

    private static func referenceFreshRange(old: String, new: String) -> ReplyFreshRange? {
        guard new.utf8.count > old.utf8.count,
            MRAnswerMarkdown.hasRawUTF8Prefix(new, prefix: old)
        else { return nil }
        let newBlocks = MRAnswerMarkdown.blocks(in: new)
        guard let last = newBlocks.indices.last else { return nil }
        let oldBlocks = MRAnswerMarkdown.blocks(in: old)
        guard last < oldBlocks.count else { return ReplyFreshRange(block: last, offset: 0) }
        let sameKind: Bool
        switch (oldBlocks[last].kind, newBlocks[last].kind) {
        case (.code, .code):
            sameKind = true
        case (.table(let ta), .table(let tb)):
            sameKind = ta.headers == tb.headers && ta.alignments == tb.alignments
        default:
            sameKind = oldBlocks[last].kind == newBlocks[last].kind
        }
        guard sameKind else { return ReplyFreshRange(block: last, offset: 0) }
        let before = ReplyFreshRange.drawn(oldBlocks[last])
        let after = ReplyFreshRange.drawn(newBlocks[last])
        guard after.count > before.count, after.hasPrefix(before) else { return nil }
        return ReplyFreshRange(block: last, offset: before.count)
    }

    @MainActor
    func testCharacterByCharacterStreamingParityOnComplexMarkdownCorpus() {
        let corpus = #"""
            # Report

            Intro with ~~old~~ **new** and `x | y`.
            | Col A | Col B | Col C |
            | :--- | :---: | ---: |
            | **One** | `a | b` | 10 |
            | Two \| 2 | 中文 |
            | Three | c | 30 | extra |

            ---

            - [ ] First task
            - [x] Second task
              - Nested bullet

            > Quote line 1
            > Quote line 2
            >> Nested quote

            ````markdown
            ```swift
            let ok = true
            ```
            ````

            ~~~
            tilde
            ~~~

            Done!
            """#

        var document = MRAnswerMarkdown.StreamingDocument()
        var previous = ""

        for length in 1...corpus.count {
            let prefix = String(corpus.prefix(length))
            let update = document.update(to: prefix)
            XCTAssertTrue(update.changed, "expected changed=true at char \(length)")

            let expectedBlocks = MRAnswerMarkdown.blocks(in: prefix)
            let expectedRendered = expectedBlocks.map(MRAnswerMarkdown.RenderedBlock.init(block:))
            XCTAssertEqual(
                document.allBlocks.map(\.block), expectedBlocks,
                "blocks mismatch at char \(length)")
            XCTAssertEqual(
                document.allBlocks, expectedRendered,
                "RenderedBlock mismatch at char \(length)")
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
            XCTAssertEqual(actualFresh, expectedFresh, "fresh range mismatch at char \(length)")
            previous = prefix
        }
    }

    @MainActor
    func testStreamingTableHeaderStaysParagraphUntilDelimiterCompletes() {
        var doc = MRAnswerMarkdown.StreamingDocument()

        _ = doc.update(to: "| Model | Speed |")
        XCTAssertEqual(doc.allBlocks.map(\.block.kind), [.paragraph])

        _ = doc.update(to: "| Model | Speed |\n| --- |")
        XCTAssertEqual(doc.allBlocks.map(\.block.kind), [.paragraph])

        _ = doc.update(to: "| Model | Speed |\n| --- | ---: |")
        XCTAssertEqual(doc.blockCount, 1)
        if case .table(let table) = doc.block(at: 0).block.kind {
            XCTAssertEqual(table.headers, ["Model", "Speed"])
            XCTAssertEqual(table.alignments, [.leading, .trailing])
            XCTAssertTrue(table.rows.isEmpty)
        } else {
            XCTFail("Expected table once delimiter completed")
        }

        // Partial row appends cleanly and fades fresh text.
        let r1 = doc.update(to: "| Model | Speed |\n| --- | ---: |\n| Qwen4")
        XCTAssertEqual(r1.freshBlock, 0)
        XCTAssertNotNil(r1.freshOffset)

        let r2 = doc.update(to: "| Model | Speed |\n| --- | ---: |\n| Qwen4 | 18.4")
        XCTAssertEqual(r2.freshBlock, 0)
        XCTAssertNotNil(r2.freshOffset)
        if case .table(let table) = doc.block(at: 0).block.kind {
            XCTAssertEqual(table.rows, [["Qwen4", "18.4"]])
        } else {
            XCTFail("Expected table with streamed row")
        }
    }

    // MARK: - 1,500-token complex Markdown stress benchmark (tables + rich Markdown)

    /// Builds a deterministic 1,500-token complex Markdown stream containing multiple GFM
    /// tables (including a wide 6-column x 20-row table), nested lists, task checkboxes,
    /// multi-line and nested quotes, thematic breaks, nested code fences, and inline styles.
    static func make1500TokenComplexMarkdownStream() -> [String] {
        var wideTableLines = [
            "## Wide Benchmark Matrix (6 Columns x 20 Rows)",
            "",
            "| Layer | Kind | Memory | Disk Read | Latency | Notes |",
            "| :--- | :---: | ---: | ---: | ---: | :--- |",
        ]
        for row in 1...20 {
            let kind = row % 3 == 0 ? "`MoE`" : "`Dense`"
            let mem = String(format: "%.1f MB", Double(row) * 14.5)
            let disk = String(format: "%.1f MB", Double(row) * 8.2)
            let lat = String(format: "%.2f ms", 0.45 + Double(row) * 0.08)
            wideTableLines.append(
                "| **L\(String(format: "%02d", row))** | \(kind) | \(mem) | \(disk) | \(lat) | Row \(row) with `a | b` and 中文 |")
        }
        wideTableLines.append("")
        let wideTableSection = wideTableLines.joined(separator: "\n")

        let compactTableSection = #"""
            ### Compact Summary & Checklist

            Here is a quick status with **bold**, *italic*, ***both***, ~~stale~~, and [notes](https://minirun.dev/docs).

            | Metric | Target | Measured |
            | :--- | :---: | ---: |
            | Per-token parse | <= 2.0 ms | **0.08 ms** |
            | Settled re-parse | `0` | `0` |
            | Escaped pipe | `a \| b` | OK \| Pass |

            ---

            - [x] GFM pipe tables with alignment and horizontal scroll
            - [x] Incremental row caching inside `StreamingDocument`
              - [ ] Check Dynamic Type at accessibility sizes
            - Nested ordered steps:
              1. Split committed lines once on newline boundaries
              2. Reuse styled cells for completed table rows

            > Streaming long Markdown replies must stay linear in token count.
            > Consecutive quote lines stay together under one vertical bar.
            >> Nested quotes remain distinct without shifting earlier blocks.

            ````markdown
            ```swift
            struct CellMetrics {
                let columns: Int
                let rows: Int
            }
            ```
            ````

            ~~~python
            def slope_ms(first, last):
                return last - first
            ~~~

            """#

        var tokens: [String] = []
        tokens.reserveCapacity(1_500)
        let sections = [wideTableSection, compactTableSection]
        var sectionIndex = 0
        while tokens.count < 1_500 {
            let chunk = sections[sectionIndex % sections.count]
            sectionIndex += 1
            var cursor = chunk.startIndex
            var step = 0
            while cursor < chunk.endIndex && tokens.count < 1_500 {
                let length = 4 + (step % 4)
                let next =
                    chunk.index(cursor, offsetBy: length, limitedBy: chunk.endIndex)
                    ?? chunk.endIndex
                tokens.append(String(chunk[cursor..<next]))
                cursor = next
                step += 1
            }
        }
        return tokens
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

    @MainActor
    func testComplexMarkdown1500TokensLinearScalingFootprintAndParity() {
        let tokens = Self.make1500TokenComplexMarkdownStream()
        XCTAssertEqual(tokens.count, 1_500)

        // Warm up Foundation Markdown tables before timing.
        autoreleasepool {
            _ = MRAnswerMarkdown.StreamingDocument(source: "| A | B |\n| --- | --- |\n| **1** | `2` |")
        }

        let startFootprint = ProcessFootprint.current()?.footprintBytes ?? 0
        var peakFootprint = startFootprint

        var accumulated = ""
        accumulated.reserveCapacity(14_000)
        var document = MRAnswerMarkdown.StreamingDocument()
        var perTokenMs: [Double] = []
        perTokenMs.reserveCapacity(tokens.count)
        var initPerTokenMs: [Double] = []
        initPerTokenMs.reserveCapacity(tokens.count)

        var firstSettledBlock: MRAnswerMarkdown.RenderedBlock?

        let wallStart = CFAbsoluteTimeGetCurrent()
        for (index, token) in tokens.enumerated() {
            accumulated.append(token)
            let shown = ReplyText.shown(accumulated)

            let initStart = CFAbsoluteTimeGetCurrent()
            let view = StreamingText(text: shown, isStreaming: true, accessibilityName: "Qwen4")
            let initEnd = CFAbsoluteTimeGetCurrent()
            initPerTokenMs.append((initEnd - initStart) * 1_000.0)

            let t0 = CFAbsoluteTimeGetCurrent()
            _ = document.update(to: view.text)
            let _ = document.blockCount
            let _ = document.spokenText.count
            let t1 = CFAbsoluteTimeGetCurrent()
            perTokenMs.append((t1 - t0) * 1_000.0)

            // Settled block 0 must remain identical across the entire stream.
            if document.settledPrefixCount > 0 {
                if let settled = firstSettledBlock {
                    XCTAssertEqual(document.block(at: 0), settled)
                } else {
                    firstSettledBlock = document.block(at: 0)
                }
            }

            // Spot-check exact batch-vs-streaming parity along the stream (including inside wide tables).
            if index % 75 == 0 || index == tokens.count - 1 {
                let expectedBlocks = MRAnswerMarkdown.blocks(in: shown)
                XCTAssertEqual(
                    document.allBlocks.map(\.block), expectedBlocks,
                    "blocks mismatch at complex token \(index)")
                XCTAssertEqual(
                    document.spokenText, MRAnswerMarkdown.spokenText(shown),
                    "spokenText mismatch at complex token \(index)")
            }

            if (index + 1) % 50 == 0 || index == tokens.count - 1 {
                let now = ProcessFootprint.current()?.footprintBytes ?? 0
                if now > peakFootprint { peakFootprint = now }
            }
        }
        let wallMs = (CFAbsoluteTimeGetCurrent() - wallStart) * 1_000.0
        let endFootprint = ProcessFootprint.current()?.footprintBytes ?? 0

        let tok50MedMs = Self.median(Array(perTokenMs[40..<60]))
        let tok1500MedMs = Self.median(Array(perTokenMs[1_480..<1_500]))
        let init1500MedMs = Self.median(Array(initPerTokenMs[1_480..<1_500]))
        let peakDeltaBytes = Int64(peakFootprint) - Int64(startFootprint)
        let endDeltaBytes = Int64(endFootprint) - Int64(startFootprint)

        let tableCount = document.allBlocks.filter {
            if case .table = $0.block.kind { return true }
            return false
        }.count

        print(
            """
            [BENCH-COMPLEX-MARKDOWN-1500] blocks=\(document.blockCount) tables=\(tableCount) chars=\(accumulated.count)
              wall_ms=\(String(format: "%.1f", wallMs))
              tok50_med_ms=\(String(format: "%.3f", tok50MedMs)) tok1500_med_ms=\(String(format: "%.3f", tok1500MedMs)) init1500_med_ms=\(String(format: "%.4f", init1500MedMs))
              phys_footprint: peak_delta=\(String(format: "%.2f MB", Double(peakDeltaBytes) / 1_048_576.0)) end_delta=\(String(format: "%.2f MB", Double(endDeltaBytes) / 1_048_576.0))
            """)

        XCTAssertGreaterThanOrEqual(tableCount, 3, "expected multiple GFM tables in 1,500-token stream")
        XCTAssertLessThanOrEqual(
            tok1500MedMs, 2.0,
            "per-token complex Markdown time at token 1,500 (\(String(format: "%.3f", tok1500MedMs)) ms) exceeded 2.0 ms")
        XCTAssertLessThan(
            init1500MedMs, 0.05,
            "StreamingText.init at token 1,500 (\(String(format: "%.4f", init1500MedMs)) ms) must remain O(1)")
        XCTAssertLessThan(
            peakDeltaBytes, 12 * 1_048_576,
            "peak phys_footprint delta (\(String(format: "%.2f MB", Double(peakDeltaBytes) / 1_048_576.0))) exceeded 12 MB")
    }

    // MARK: - SwiftUI rendering checks (macOS ImageRenderer)

    #if os(macOS)
        @MainActor
        func testRichMarkdownAndTablesRenderInLightDarkAndNarrowWidth() throws {
            let rich = PreviewReplies.richMarkdownReply

            func render(_ view: some View, width: CGFloat, scheme: ColorScheme) throws -> Data {
                let renderer = ImageRenderer(
                    content: view
                        .frame(width: width, alignment: .leading)
                        .padding(16)
                        .background(MRColor.background)
                        .environment(\.colorScheme, scheme))
                renderer.scale = 2
                let image = try XCTUnwrap(renderer.nsImage)
                return try XCTUnwrap(image.tiffRepresentation)
            }

            let lightMac = try render(ReplyText(source: rich), width: 620, scheme: .light)
            let streamingLight = try render(
                StreamingText(text: rich, isStreaming: false), width: 620, scheme: .light)
            XCTAssertEqual(streamingLight, lightMac)

            let darkMac = try render(ReplyText(source: rich), width: 620, scheme: .dark)
            let streamingDark = try render(
                StreamingText(text: rich, isStreaming: false), width: 620, scheme: .dark)
            XCTAssertEqual(streamingDark, darkMac)
            XCTAssertNotEqual(lightMac, darkMac, "dark appearance must differ from light")

            // Narrow iPhone-like column width renders cleanly with horizontal-scroll table.
            let narrowLight = try render(ReplyText(source: rich), width: 350, scheme: .light)
            let narrowDark = try render(ReplyText(source: rich), width: 350, scheme: .dark)
            XCTAssertNotEqual(narrowLight, narrowDark)

            // Table renders visually differently from raw pipe text.
            let tableOnly = """
                | Model | Speed |
                | :--- | ---: |
                | **Qwen4** | 18.4 tok/s |
                | DeepSeek | 11.2 tok/s |
                """
            let rawFlat = try render(
                Text(tableOnly).font(MRTextStyle.body.font)
                    .fixedSize(horizontal: false, vertical: true),
                width: 620, scheme: .light)
            let structuredTable = try render(ReplyText(source: tableOnly), width: 620, scheme: .light)
            XCTAssertNotEqual(structuredTable, rawFlat, "GFM table must not render as raw pipe text")

            // FreshChunk fade inside a streaming table cell renders without crashing.
            let streamingPartial = """
                | Model | Speed |
                | :--- | ---: |
                | Qwen4 | 18.4 tok/s |
                | DeepSeek | 11.2
                """
            let fresh = ReplyFreshRange.between(
                String(streamingPartial.dropLast(4)), streamingPartial)
            XCTAssertNotNil(fresh)
            let withFresh = try render(
                ReplyText(source: streamingPartial, fresh: fresh), width: 620, scheme: .light)
            XCTAssertGreaterThan(withFresh.count, 0)
        }
    #endif
}

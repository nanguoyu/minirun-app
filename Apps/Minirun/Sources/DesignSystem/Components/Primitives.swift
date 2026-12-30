import Charts
import Darwin
import SwiftUI

#if canImport(AppKit)
    import AppKit
#endif
#if canImport(UIKit)
    import UIKit
#endif

// MARK: - Layout

/// A row that wraps instead of cramming: a child that does not fit moves to
/// the next line at its natural size, and one wider than a whole line is
/// given the line's width. The component gallery's swatches and the chat's
/// status line at the largest text sizes use it.
struct FlowRow: Layout {
    var spacing: CGFloat = MRSpace.s2
    var lineSpacing: CGFloat = MRSpace.s2

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let width = proposal.width ?? .infinity
        let rows = arrange(subviews, in: width)
        let height = rows.reduce(0) { $0 + $1.height } + lineSpacing * CGFloat(max(0, rows.count - 1))
        let widest = rows.map(\.width).max() ?? 0
        return CGSize(width: min(width, max(widest, 0)), height: height)
    }

    func placeSubviews(
        in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
    ) {
        var y = bounds.minY
        for row in arrange(subviews, in: bounds.width) {
            var x = bounds.minX
            for index in row.indices {
                let size = Self.size(of: subviews[index], in: bounds.width)
                subviews[index].place(
                    at: CGPoint(x: x, y: y + (row.height - size.height) / 2),
                    proposal: ProposedViewSize(size))
                x += size.width + spacing
            }
            y += row.height + lineSpacing
        }
    }

    private struct Row {
        var indices: [Int] = []
        var width: CGFloat = 0
        var height: CGFloat = 0
    }

    private func arrange(_ subviews: Subviews, in width: CGFloat) -> [Row] {
        var rows: [Row] = []
        var row = Row()
        for index in subviews.indices {
            let size = Self.size(of: subviews[index], in: width)
            let next = row.indices.isEmpty ? size.width : row.width + spacing + size.width
            if !row.indices.isEmpty && next > width {
                rows.append(row)
                row = Row()
                row.indices = [index]
                row.width = size.width
                row.height = size.height
            } else {
                row.indices.append(index)
                row.width = next
                row.height = max(row.height, size.height)
            }
        }
        if !row.indices.isEmpty { rows.append(row) }
        return rows
    }

    /// A child's natural size, or, when that is wider than a line, its size
    /// at the line's width.
    private static func size(of subview: LayoutSubview, in width: CGFloat) -> CGSize {
        let natural = subview.sizeThatFits(.unspecified)
        guard natural.width > width, width.isFinite else { return natural }
        return subview.sizeThatFits(ProposedViewSize(width: width, height: nil))
    }
}

// MARK: - Answer text

/// The small, deliberate subset of Markdown a model answer is allowed to use,
/// split into blocks a `Text` can actually draw.
///
/// ## Why a splitter at all
///
/// `AttributedString(markdown:)` will happily parse a whole document, but
/// `Text` draws no block structure from it: a bulleted list arrives as one
/// paragraph with the bullets gone. So the block level is parsed here — fenced
/// code, list items, headings, quotes — and only the inline level is handed to
/// Foundation.
///
/// ## Why it is safe on a half-arrived answer
///
/// The transcript re-renders on every token, so this runs against every prefix
/// of the final text. Two rules keep that from flickering:
///
/// - An unmatched inline delimiter stays literal. Foundation already does
///   this — `**Vien` parses to `**Vien` — so the asterisks are visible until
///   their closer arrives and the span then turns bold once. Nothing throws,
///   and a parse that fails anyway falls back to the raw text rather than to
///   an empty bubble.
/// - An unterminated fence is a code block **being written**, not a stray
///   fence line. Treating it as open means the closing fence changes nothing
///   on screen when it lands; treating it as text would redraw the block.
enum MRAnswerMarkdown {

    enum TableAlignment: Equatable, Sendable {
        case leading
        case center
        case trailing
    }

    struct Table: Equatable, Sendable {
        var headers: [String]
        var alignments: [TableAlignment]
        var rows: [[String]]
    }

    struct Block: Equatable, Sendable {
        enum Kind: Equatable, Sendable {
            case paragraph
            case heading(level: Int)
            case bullet
            case ordered(number: Int)
            case task(checked: Bool)
            case quote(depth: Int)
            case code(language: String?)
            case thematicBreak
            case table(Table)
        }

        var kind: Kind
        var text: String
        /// Nesting depth for list items, two source spaces to a level, capped
        /// so a deep paste cannot indent an answer off the bubble.
        var indent: Int = 0
    }

    /// One pre-styled table cell. Styling happens once inside `RenderedBlock`
    /// or `StreamingDocument`, never inside SwiftUI `body`.
    struct RenderedCell: Equatable {
        let raw: String
        let styled: AttributedString
        let drawn: String

        init(raw: String) {
            self.raw = raw
            if raw.isEmpty {
                self.styled = AttributedString()
                self.drawn = ""
            } else {
                let (styled, drawn) = autoreleasepool { () -> (AttributedString, String) in
                    let styled = MRAnswerMarkdown.inline(
                        raw,
                        codeFont: MRTextStyle.monospacedFootnote.font,
                        codeBackground: MRColor.track)
                    return (styled, String(styled.characters))
                }
                self.styled = styled
                self.drawn = drawn
            }
        }
    }

    /// Pre-styled GFM table payload cached inside a `RenderedBlock`.
    struct RenderedTable: Equatable {
        let headers: [RenderedCell]
        let alignments: [TableAlignment]
        let rows: [[RenderedCell]]
    }

    /// A parsed block paired with its pre-styled reply text, drawn character text,
    /// and accessibility spoken line. Settled blocks compute these once and reuse
    /// them across all subsequent streamed tokens, with an O(1) pointer fast-path
    /// for `Equatable` diffing.
    struct RenderedBlock: Equatable {
        private final class Storage {
            let block: Block
            let styled: AttributedString
            let drawn: String
            let spoken: String
            let table: RenderedTable?

            init(
                block: Block, styled: AttributedString, drawn: String, spoken: String,
                table: RenderedTable?
            ) {
                self.block = block
                self.styled = styled
                self.drawn = drawn
                self.spoken = spoken
                self.table = table
            }
        }

        private let storage: Storage

        var block: Block { storage.block }
        var styled: AttributedString { storage.styled }
        var drawn: String { storage.drawn }
        var spoken: String { storage.spoken }
        var table: RenderedTable? { storage.table }

        static func == (lhs: RenderedBlock, rhs: RenderedBlock) -> Bool {
            if lhs.storage === rhs.storage { return true }
            return lhs.storage.block == rhs.storage.block
                && lhs.storage.styled == rhs.storage.styled
                && lhs.storage.drawn == rhs.storage.drawn
                && lhs.storage.spoken == rhs.storage.spoken
                && lhs.storage.table == rhs.storage.table
        }

        init(block: Block) {
            switch block.kind {
            case .code(let language):
                let spoken =
                    language.map { "\($0) code: \(block.text)" } ?? "code: \(block.text)"
                self.storage = Storage(
                    block: block, styled: AttributedString(block.text), drawn: block.text,
                    spoken: spoken, table: nil)
            case .thematicBreak:
                self.storage = Storage(
                    block: block, styled: AttributedString(), drawn: "", spoken: "", table: nil)
            case .table(let table):
                let renderedHeaders = table.headers.map(RenderedCell.init(raw:))
                let renderedRows = table.rows.map { $0.map(RenderedCell.init(raw:)) }
                let renderedTable = RenderedTable(
                    headers: renderedHeaders, alignments: table.alignments, rows: renderedRows)
                let drawn = MRAnswerMarkdown.drawnTable(
                    headers: renderedHeaders, rows: renderedRows)
                let spoken = MRAnswerMarkdown.spokenTable(
                    headers: renderedHeaders, rows: renderedRows)
                self.storage = Storage(
                    block: block, styled: AttributedString(), drawn: drawn, spoken: spoken,
                    table: renderedTable)
            case .paragraph, .heading, .bullet, .ordered, .task, .quote:
                let (styled, drawn) = autoreleasepool { () -> (AttributedString, String) in
                    let styled = MRAnswerMarkdown.inline(
                        block.text,
                        codeFont: MRTextStyle.monospacedBody.font,
                        codeBackground: MRColor.bubble)
                    return (styled, String(styled.characters))
                }
                let spoken: String
                switch block.kind {
                case .bullet:
                    spoken = "\u{2022} \(drawn)"
                case .ordered(let number):
                    spoken = "\(number). \(drawn)"
                case .task(let checked):
                    spoken = checked ? "Checked: \(drawn)" : "Unchecked: \(drawn)"
                case .paragraph, .heading, .quote, .code, .thematicBreak, .table:
                    spoken = drawn
                }
                self.storage = Storage(
                    block: block, styled: styled, drawn: drawn, spoken: spoken, table: nil)
            }
        }

        fileprivate init(
            block: Block, table: RenderedTable, drawn: String, spoken: String
        ) {
            self.storage = Storage(
                block: block, styled: AttributedString(), drawn: drawn, spoken: spoken,
                table: table)
        }
    }

    /// Single shared block-level Markdown line state machine used by both batch
    /// `MRAnswerMarkdown.blocks(in:)` and incremental `StreamingDocument`, guaranteeing
    /// exact batch-vs-streaming parity on every prefix.
    private struct ParserState {
        struct OpenCode {
            var language: String?
            var fenceChar: Character
            var fenceLength: Int
            var lines: [String]
        }

        struct OpenQuote {
            var depth: Int
            var lines: [String]
        }

        struct OpenTable {
            var headers: [String]
            var alignments: [TableAlignment]
            var rows: [[String]]
        }

        var paragraph: [String] = []
        var quote: OpenQuote?
        var code: OpenCode?
        var table: OpenTable?

        mutating func consumeLine(_ line: Substring, emit: (Block) -> Void) {
            let lineWithoutCR = MRAnswerMarkdown.stripTrailingCR(line)
            let trimmed = MRAnswerMarkdown.trimHorizontalWhitespace(lineWithoutCR)

            if var activeCode = code {
                if MRAnswerMarkdown.isClosingFence(
                    trimmed, char: activeCode.fenceChar, minLength: activeCode.fenceLength)
                {
                    emit(
                        Block(
                            kind: .code(language: activeCode.language),
                            text: activeCode.lines.joined(separator: "\n")))
                    code = nil
                } else {
                    activeCode.lines.append(String(lineWithoutCR))
                    code = activeCode
                }
                return
            }

            if let fence = MRAnswerMarkdown.openingFence(trimmed) {
                flushOpenBlocks(emit: emit)
                code = OpenCode(
                    language: fence.language, fenceChar: fence.char, fenceLength: fence.length,
                    lines: [])
                return
            }

            if trimmed.isEmpty {
                flushOpenBlocks(emit: emit)
                return
            }

            // A GFM table starts when the immediately preceding paragraph line is a
            // pipe-containing header row and the current line is a matching delimiter row.
            if let lastParagraphLine = paragraph.last,
                let (headers, alignments) = MRAnswerMarkdown.tableHeaderAndAlignments(
                    headerLine: lastParagraphLine, delimiterLine: trimmed)
            {
                paragraph.removeLast()
                flushParagraph(emit: emit)
                flushQuote(emit: emit)
                flushTable(emit: emit)
                table = OpenTable(headers: headers, alignments: alignments, rows: [])
                return
            }

            if var activeTable = table {
                let terminatesTable =
                    MRAnswerMarkdown.isThematicBreak(trimmed)
                    || MRAnswerMarkdown.heading(trimmed) != nil
                    || MRAnswerMarkdown.quote(trimmed) != nil
                    || MRAnswerMarkdown.listItem(lineWithoutCR) != nil
                    || !MRAnswerMarkdown.containsUnescapedPipe(trimmed)
                if !terminatesTable {
                    let row = MRAnswerMarkdown.normalizeTableRow(
                        MRAnswerMarkdown.splitTableRow(trimmed),
                        columnCount: activeTable.headers.count)
                    activeTable.rows.append(row)
                    table = activeTable
                    return
                }
                flushTable(emit: emit)
            }

            if MRAnswerMarkdown.isThematicBreak(trimmed) {
                flushParagraph(emit: emit)
                flushQuote(emit: emit)
                emit(Block(kind: .thematicBreak, text: ""))
                return
            }

            if let item = MRAnswerMarkdown.listItem(lineWithoutCR) {
                flushParagraph(emit: emit)
                flushQuote(emit: emit)
                emit(item)
                return
            }

            if let heading = MRAnswerMarkdown.heading(trimmed) {
                flushParagraph(emit: emit)
                flushQuote(emit: emit)
                emit(heading)
                return
            }

            if let parsedQuote = MRAnswerMarkdown.quote(trimmed) {
                flushParagraph(emit: emit)
                if var activeQuote = quote, activeQuote.depth == parsedQuote.depth {
                    activeQuote.lines.append(parsedQuote.text)
                    quote = activeQuote
                } else {
                    flushQuote(emit: emit)
                    quote = OpenQuote(depth: parsedQuote.depth, lines: [parsedQuote.text])
                }
                return
            }

            flushQuote(emit: emit)
            paragraph.append(String(line))
        }

        mutating func finish(emit: (Block) -> Void) {
            // An unterminated fence belongs to the code block being written.
            if let activeCode = code {
                emit(
                    Block(
                        kind: .code(language: activeCode.language),
                        text: activeCode.lines.joined(separator: "\n")))
                code = nil
            }
            flushTable(emit: emit)
            flushQuote(emit: emit)
            flushParagraph(emit: emit)
        }

        private mutating func flushOpenBlocks(emit: (Block) -> Void) {
            flushTable(emit: emit)
            flushQuote(emit: emit)
            flushParagraph(emit: emit)
        }

        private mutating func flushParagraph(emit: (Block) -> Void) {
            guard !paragraph.isEmpty else { return }
            emit(Block(kind: .paragraph, text: paragraph.joined(separator: "\n")))
            paragraph.removeAll(keepingCapacity: true)
        }

        private mutating func flushQuote(emit: (Block) -> Void) {
            guard let activeQuote = quote else { return }
            emit(
                Block(
                    kind: .quote(depth: activeQuote.depth),
                    text: activeQuote.lines.joined(separator: "\n")))
            quote = nil
        }

        private mutating func flushTable(emit: (Block) -> Void) {
            guard let activeTable = table else { return }
            emit(
                Block(
                    kind: .table(
                        Table(
                            headers: activeTable.headers,
                            alignments: activeTable.alignments,
                            rows: activeTable.rows)),
                    text: ""))
            table = nil
        }
    }

    /// Incremental Markdown parser and style cache for streaming replies.
    ///
    /// Lines terminated by `"\n"` advance the committed parser state once and
    /// cache each finalized block's styled `AttributedString`, drawn text, and
    /// spoken line. For an open GFM table, committed rows are also styled once
    /// and reused incrementally so streaming a wide multi-row table stays `O(N)`.
    struct StreamingDocument {
        /// Incremental style cache for an in-progress committed table so each
        /// completed row is styled once instead of re-styling all earlier rows.
        private struct CommittedTableCache {
            var headers: [String]
            var alignments: [TableAlignment]
            var renderedHeaders: [RenderedCell]
            var renderedRows: [[RenderedCell]]
            var drawnPrefix: String
            var spokenPrefix: String

            init(headers: [String], alignments: [TableAlignment], reuse previousTable: RenderedTable?)
            {
                self.headers = headers
                self.alignments = alignments
                if let previousTable,
                    previousTable.headers.count == headers.count,
                    zip(previousTable.headers, headers).allSatisfy({ $0.raw == $1 })
                {
                    self.renderedHeaders = previousTable.headers
                } else {
                    self.renderedHeaders = headers.map(RenderedCell.init(raw:))
                }
                self.renderedRows = []
                self.drawnPrefix = MRAnswerMarkdown.drawnRow(self.renderedHeaders)
                self.spokenPrefix = MRAnswerMarkdown.spokenTableHeader(self.renderedHeaders)
            }

            mutating func appendRow(_ rawRow: [String], reuse previousRow: [RenderedCell]?) {
                let cells = Self.renderRow(rawRow, reusing: previousRow)
                renderedRows.append(cells)
                drawnPrefix.append("\n")
                drawnPrefix.append(MRAnswerMarkdown.drawnRow(cells))
                MRAnswerMarkdown.appendSpokenLine(
                    MRAnswerMarkdown.spokenTableRow(cells, headers: renderedHeaders),
                    to: &spokenPrefix)
            }

            func renderedBlock(for table: Table, extraTailRows: [[String]], reuse previousTable: RenderedTable?)
                -> RenderedBlock
            {
                if extraTailRows.isEmpty {
                    let rendered = RenderedTable(
                        headers: renderedHeaders, alignments: alignments, rows: renderedRows)
                    return RenderedBlock(
                        block: Block(kind: .table(table), text: ""),
                        table: rendered,
                        drawn: drawnPrefix,
                        spoken: spokenPrefix)
                }

                var rows = renderedRows
                rows.reserveCapacity(renderedRows.count + extraTailRows.count)
                var drawn = drawnPrefix
                var spoken = spokenPrefix
                for (offset, rawRow) in extraTailRows.enumerated() {
                    let rowIndex = renderedRows.count + offset
                    let prevRow =
                        previousTable.flatMap { rowIndex < $0.rows.count ? $0.rows[rowIndex] : nil }
                    let renderedRow = Self.renderRow(rawRow, reusing: prevRow)
                    rows.append(renderedRow)
                    drawn.append("\n")
                    drawn.append(MRAnswerMarkdown.drawnRow(renderedRow))
                    MRAnswerMarkdown.appendSpokenLine(
                        MRAnswerMarkdown.spokenTableRow(renderedRow, headers: renderedHeaders),
                        to: &spoken)
                }
                let rendered = RenderedTable(
                    headers: renderedHeaders, alignments: alignments, rows: rows)
                return RenderedBlock(
                    block: Block(kind: .table(table), text: ""),
                    table: rendered,
                    drawn: drawn,
                    spoken: spoken)
            }

            static func renderRow(_ rawRow: [String], reusing previousRow: [RenderedCell]?)
                -> [RenderedCell]
            {
                guard let previousRow, previousRow.count == rawRow.count else {
                    return rawRow.map(RenderedCell.init(raw:))
                }
                var cells: [RenderedCell] = []
                cells.reserveCapacity(rawRow.count)
                for index in rawRow.indices {
                    if previousRow[index].raw == rawRow[index] {
                        cells.append(previousRow[index])
                    } else {
                        cells.append(RenderedCell(raw: rawRow[index]))
                    }
                }
                return cells
            }
        }

        private(set) var source: String = ""
        private var committedUTF8Count: Int = 0
        private var committedBlocks: [RenderedBlock] = []
        private var committedState = ParserState()
        private var committedTableCache: CommittedTableCache?
        private var committedSpokenText: String = ""

        private var tailBlocks: [RenderedBlock] = []
        private(set) var spokenText: String = ""

        init(source: String = "") {
            if !source.isEmpty {
                _ = update(to: source)
            }
        }

        var blockCount: Int { committedBlocks.count + tailBlocks.count }

        var allBlocks: [RenderedBlock] {
            if tailBlocks.isEmpty { return committedBlocks }
            if committedBlocks.isEmpty { return tailBlocks }
            var result: [RenderedBlock] = []
            result.reserveCapacity(committedBlocks.count + tailBlocks.count)
            result.append(contentsOf: committedBlocks)
            result.append(contentsOf: tailBlocks)
            return result
        }

        /// Every block before the final active block. Never contains a fresh-chunk
        /// fade range, so SwiftUI can render these statically outside any text renderer.
        var settledPrefixCount: Int { max(0, blockCount - 1) }

        func block(at index: Int) -> RenderedBlock {
            if index < committedBlocks.count {
                return committedBlocks[index]
            }
            return tailBlocks[index - committedBlocks.count]
        }

        var lastBlock: RenderedBlock? {
            tailBlocks.last ?? committedBlocks.last
        }

        /// Result of advancing the document to a new source string, including the
        /// exact fresh-chunk range for fade-in when `newSource` strictly appended.
        struct UpdateResult: Equatable {
            let changed: Bool
            let freshBlock: Int?
            let freshOffset: Int?
        }

        @discardableResult
        mutating func update(to newSource: String) -> UpdateResult {
            if newSource == source {
                return UpdateResult(changed: false, freshBlock: nil, freshOffset: nil)
            }

            let isStrictAppend =
                newSource.utf8.count > source.utf8.count
                && MRAnswerMarkdown.hasRawUTF8Prefix(newSource, prefix: source)
            let oldBlockCount = blockCount
            let oldCommittedCount = committedBlocks.count

            if !isStrictAppend {
                committedUTF8Count = 0
                committedBlocks.removeAll(keepingCapacity: true)
                committedState = ParserState()
                committedTableCache = nil
                committedSpokenText = ""
                tailBlocks.removeAll(keepingCapacity: true)
            }

            let previousTail = tailBlocks
            let reusableTailTable = isStrictAppend ? previousTail.last?.table : nil
            advanceCommittedLines(in: newSource, reusableTailTable: reusableTailTable)
            rebuildTailBlocks(in: newSource, reusing: isStrictAppend ? previousTail : [])
            source = newSource

            guard isStrictAppend, let newLast = lastBlock else {
                return UpdateResult(changed: true, freshBlock: nil, freshOffset: nil)
            }

            let lastIndex = blockCount - 1
            let oldBlockAtLast: RenderedBlock?
            if lastIndex < oldBlockCount {
                oldBlockAtLast =
                    lastIndex < oldCommittedCount
                    ? committedBlocks[lastIndex]
                    : previousTail[lastIndex - oldCommittedCount]
            } else {
                oldBlockAtLast = nil
            }

            guard let oldBlock = oldBlockAtLast,
                Self.sameFreshKind(oldBlock.block, newLast.block)
            else {
                return UpdateResult(changed: true, freshBlock: lastIndex, freshOffset: 0)
            }

            let before = oldBlock.drawn
            let after = newLast.drawn
            guard after.count > before.count, after.hasPrefix(before) else {
                return UpdateResult(changed: true, freshBlock: nil, freshOffset: nil)
            }
            return UpdateResult(changed: true, freshBlock: lastIndex, freshOffset: before.count)
        }

        private mutating func appendCommittedRendered(_ rendered: RenderedBlock) {
            if !committedBlocks.isEmpty {
                committedSpokenText.append("\n")
            }
            committedBlocks.append(rendered)
            committedSpokenText.append(rendered.spoken)
        }

        private mutating func appendCommitted(_ block: Block) {
            if case .table(let table) = block.kind,
                let cache = committedTableCache,
                cache.headers == table.headers,
                cache.alignments == table.alignments,
                cache.renderedRows.count == table.rows.count
            {
                let rendered = cache.renderedBlock(
                    for: table, extraTailRows: [], reuse: nil)
                committedTableCache = nil
                appendCommittedRendered(rendered)
                return
            }
            appendCommittedRendered(RenderedBlock(block: block))
        }

        private mutating func advanceCommittedLines(
            in newSource: String, reusableTailTable: RenderedTable?
        ) {
            let utf8 = newSource.utf8
            var lineStart = utf8.index(utf8.startIndex, offsetBy: committedUTF8Count)
            var cursor = lineStart

            while cursor < utf8.endIndex {
                if utf8[cursor] == UInt8(ascii: "\n") {
                    let line = newSource[lineStart..<cursor]
                    var emitted: [Block] = []
                    let hadTableRows = committedState.table?.rows.count
                    committedState.consumeLine(line) { emitted.append($0) }
                    for block in emitted {
                        appendCommitted(block)
                    }
                    syncCommittedTableCache(
                        previousRowCount: hadTableRows, reusableTailTable: reusableTailTable)
                    cursor = utf8.index(after: cursor)
                    lineStart = cursor
                    committedUTF8Count = utf8.distance(from: utf8.startIndex, to: lineStart)
                } else {
                    cursor = utf8.index(after: cursor)
                }
            }
        }

        private mutating func syncCommittedTableCache(
            previousRowCount: Int?, reusableTailTable: RenderedTable?
        ) {
            guard let activeTable = committedState.table else {
                committedTableCache = nil
                return
            }
            if committedTableCache == nil
                || committedTableCache?.headers != activeTable.headers
                || committedTableCache?.alignments != activeTable.alignments
            {
                var cache = CommittedTableCache(
                    headers: activeTable.headers, alignments: activeTable.alignments,
                    reuse: reusableTailTable)
                for (index, row) in activeTable.rows.enumerated() {
                    let prevRow =
                        reusableTailTable.flatMap {
                            index < $0.rows.count ? $0.rows[index] : nil
                        }
                    cache.appendRow(row, reuse: prevRow)
                }
                committedTableCache = cache
                return
            }
            let cachedCount = committedTableCache?.renderedRows.count ?? 0
            if activeTable.rows.count > cachedCount {
                for index in cachedCount..<activeTable.rows.count {
                    let prevRow =
                        (previousRowCount != nil && reusableTailTable != nil
                            && index < reusableTailTable!.rows.count)
                        ? reusableTailTable!.rows[index] : nil
                    committedTableCache?.appendRow(activeTable.rows[index], reuse: prevRow)
                }
            }
        }

        private mutating func rebuildTailBlocks(
            in newSource: String, reusing previousTail: [RenderedBlock]
        ) {
            let utf8 = newSource.utf8
            let tailStart = utf8.index(utf8.startIndex, offsetBy: committedUTF8Count)
            let tailLine = newSource[tailStart..<utf8.endIndex]

            var tailState = committedState
            var pending: [Block] = []
            tailState.consumeLine(tailLine) { pending.append($0) }
            tailState.finish { pending.append($0) }

            var renderedTail: [RenderedBlock] = []
            renderedTail.reserveCapacity(pending.count)
            for (index, block) in pending.enumerated() {
                let previousBlock = index < previousTail.count ? previousTail[index] : nil
                if case .table(let table) = block.kind,
                    let cache = committedTableCache,
                    cache.headers == table.headers,
                    cache.alignments == table.alignments,
                    table.rows.count >= cache.renderedRows.count
                {
                    let extraRows = Array(table.rows[cache.renderedRows.count...])
                    renderedTail.append(
                        cache.renderedBlock(
                            for: table, extraTailRows: extraRows, reuse: previousBlock?.table))
                } else if let previousBlock, previousBlock.block == block {
                    renderedTail.append(previousBlock)
                } else {
                    renderedTail.append(RenderedBlock(block: block))
                }
            }
            tailBlocks = renderedTail

            if tailBlocks.isEmpty {
                spokenText = committedSpokenText
            } else if committedBlocks.isEmpty {
                spokenText =
                    tailBlocks.count == 1
                    ? tailBlocks[0].spoken
                    : tailBlocks.map(\.spoken).joined(separator: "\n")
            } else {
                var combined = committedSpokenText
                for block in tailBlocks {
                    combined.append("\n")
                    combined.append(block.spoken)
                }
                spokenText = combined
            }
        }

        private static func sameFreshKind(_ a: Block, _ b: Block) -> Bool {
            switch (a.kind, b.kind) {
            case (.code, .code): return true
            case (.table(let ta), .table(let tb)):
                return ta.headers == tb.headers && ta.alignments == tb.alignments
            default: return a.kind == b.kind
            }
        }
    }

    static func blocks(in source: String) -> [Block] {
        var state = ParserState()
        var blocks: [Block] = []

        let utf8 = source.utf8
        var lineStart = utf8.startIndex
        var cursor = lineStart
        while cursor < utf8.endIndex {
            if utf8[cursor] == UInt8(ascii: "\n") {
                state.consumeLine(source[lineStart..<cursor]) { blocks.append($0) }
                cursor = utf8.index(after: cursor)
                lineStart = cursor
            } else {
                cursor = utf8.index(after: cursor)
            }
        }
        state.consumeLine(source[lineStart..<utf8.endIndex]) { blocks.append($0) }
        state.finish { blocks.append($0) }
        return blocks
    }

    /// Inline Markdown only, with the whitespace kept: a single newline inside
    /// a paragraph is a line break in an answer, not the joinable soft break
    /// that document Markdown makes of it.
    static func inline(
        _ source: String,
        // copy-scan: allow monospace (code in a reply, DESIGN.md section 3)
        codeFont: Font = Font.system(.subheadline, design: .monospaced),
        codeBackground: Color = MRColor.track
    ) -> AttributedString {
        autoreleasepool {
            let options = AttributedString.MarkdownParsingOptions(
                allowsExtendedAttributes: true,
                interpretedSyntax: .inlineOnlyPreservingWhitespace,
                failurePolicy: .returnPartiallyParsedIfPossible)
            guard var attributed = try? AttributedString(markdown: source, options: options) else {
                return AttributedString(source)
            }

            // Nothing in an answer navigates. Foundation turns `[text](url)` into a
            // link attribute and `Text` draws that tappable, which would let a
            // generated string open a browser from inside a transcript, and would
            // also hide the destination behind whatever the model chose to call it.
            // So the link goes and the destination is printed instead: the reader
            // sees where it points and decides for themselves. Rewritten back to
            // front, because replacing a run's characters moves every index after
            // it.
            let links = attributed.runs
                .compactMap { run -> (Range<AttributedString.Index>, URL)? in
                    run.link.map { (run.range, $0) }
                }
                .reversed()
            for (range, url) in links {
                let shown = String(attributed[range].characters)
                var replacement = AttributedString(
                    shown.contains(url.absoluteString) ? shown : "\(shown) (\(url.absoluteString))")
                replacement.inlinePresentationIntent = attributed[range].inlinePresentationIntent
                attributed.replaceSubrange(range, with: replacement)
            }

            // `Text` resolves bold and italic from the intent on its own. Inline
            // code needs a font, and a font set on a run has to stay relative to
            // the body style or it stops answering Dynamic Type. Strikethrough is
            // also set explicitly so `~~text~~` draws reliably across platforms.
            // Ranges are collected before writing attributes, so indices never shift.
            let codeRanges = attributed.runs
                .filter { $0.inlinePresentationIntent?.contains(.code) == true }
                .map(\.range)
            for range in codeRanges {
                attributed[range].swiftUI.font = codeFont
                attributed[range].swiftUI.backgroundColor = codeBackground
            }

            let strikethroughRanges = attributed.runs
                .filter { $0.inlinePresentationIntent?.contains(.strikethrough) == true }
                .map(\.range)
            for range in strikethroughRanges {
                attributed[range].swiftUI.strikethroughStyle = .single
            }
            return attributed
        }
    }

    /// The answer as the bubble shows it, for the accessibility value. The
    /// markers a sighted reader sees — the bullet, the number, the checkbox —
    /// are spoken too; the delimiters that became bold or code are not, because
    /// they are not on screen either.
    static func spokenText(_ source: String) -> String {
        blocks(in: source)
            .map { RenderedBlock(block: $0).spoken }
            .joined(separator: "\n")
    }

    /// Drawn character text of a single table row (dropping trailing empty cells
    /// so partial rows preserve strict prefix growth while streaming).
    static func drawnRow(_ cells: [RenderedCell]) -> String {
        var lastNonEmpty = cells.count - 1
        while lastNonEmpty >= 0 && cells[lastNonEmpty].drawn.isEmpty {
            lastNonEmpty -= 1
        }
        guard lastNonEmpty >= 0 else { return "" }
        if lastNonEmpty == 0 { return cells[0].drawn }
        var out = cells[0].drawn
        for index in 1...lastNonEmpty {
            out.append("\t")
            out.append(cells[index].drawn)
        }
        return out
    }

    static func drawnTable(headers: [RenderedCell], rows: [[RenderedCell]]) -> String {
        var out = drawnRow(headers)
        for row in rows {
            out.append("\n")
            out.append(drawnRow(row))
        }
        return out
    }

    static func spokenTableHeader(_ headers: [RenderedCell]) -> String {
        headers.map(\.drawn).filter { !$0.isEmpty }.joined(separator: ", ")
    }

    static func spokenTableRow(_ row: [RenderedCell], headers: [RenderedCell]) -> String {
        var parts: [String] = []
        parts.reserveCapacity(row.count)
        for (index, cell) in row.enumerated() {
            guard !cell.drawn.isEmpty else { continue }
            let header = index < headers.count ? headers[index].drawn : ""
            if !header.isEmpty {
                parts.append("\(header): \(cell.drawn)")
            } else {
                parts.append(cell.drawn)
            }
        }
        return parts.joined(separator: ", ")
    }

    static func appendSpokenLine(_ line: String, to buffer: inout String) {
        guard !line.isEmpty else { return }
        if !buffer.isEmpty { buffer.append("\n") }
        buffer.append(line)
    }

    static func spokenTable(headers: [RenderedCell], rows: [[RenderedCell]]) -> String {
        var out = spokenTableHeader(headers)
        for row in rows {
            appendSpokenLine(spokenTableRow(row, headers: headers), to: &out)
        }
        return out
    }

    /// Raw UTF-8 byte prefix check using contiguous `memcmp` when available, avoiding
    /// both Unicode canonical normalization drift (NFD vs NFC) and byte-by-byte debug loops.
    static func hasRawUTF8Prefix(_ string: String, prefix: String) -> Bool {
        let prefixCount = prefix.utf8.count
        guard string.utf8.count >= prefixCount else { return false }
        if prefixCount == 0 { return true }
        if let matched = string.utf8.withContiguousStorageIfAvailable({ lhsBuf -> Bool? in
            prefix.utf8.withContiguousStorageIfAvailable { rhsBuf -> Bool in
                guard let lBase = lhsBuf.baseAddress, let rBase = rhsBuf.baseAddress else {
                    return true
                }
                return Darwin.memcmp(lBase, rBase, prefixCount) == 0
            }
        }), let matched {
            return matched
        }
        return string.utf8.starts(with: prefix.utf8)
    }

    /// Pure-Swift equivalent of `trimmingCharacters(in: .whitespaces)` without
    /// bridging every line through `NSString`.
    static func trimHorizontalWhitespace<S: StringProtocol>(_ text: S) -> Substring {
        let slice = Substring(text)
        let scalars = slice.unicodeScalars
        var start = scalars.startIndex
        while start < scalars.endIndex, isHorizontalWhitespace(scalars[start]) {
            start = scalars.index(after: start)
        }
        var end = scalars.endIndex
        while end > start {
            let prev = scalars.index(before: end)
            if isHorizontalWhitespace(scalars[prev]) {
                end = prev
            } else {
                break
            }
        }
        return slice[start..<end]
    }

    private static func stripTrailingCR(_ slice: Substring) -> Substring {
        if slice.unicodeScalars.last == "\r" {
            return slice[slice.startIndex..<slice.unicodeScalars.index(before: slice.endIndex)]
        }
        return slice
    }

    private static func isHorizontalWhitespace(_ scalar: Unicode.Scalar) -> Bool {
        if scalar.value == 0x20 || scalar.value == 0x09 { return true }
        if scalar.value < 0x80 { return false }
        return CharacterSet.whitespaces.contains(scalar)
    }

    private static func openingFence(_ trimmed: Substring)
        -> (char: Character, length: Int, language: String?)?
    {
        guard let marker = trimmed.first, marker == "`" || marker == "~" else { return nil }
        let fence = trimmed.prefix { $0 == marker }
        guard fence.count >= 3 else { return nil }
        let rest = trimmed.dropFirst(fence.count)
        // Per CommonMark §4.5, a backtick code fence info string cannot contain backticks.
        if marker == "`", rest.contains("`") { return nil }
        let language = trimHorizontalWhitespace(rest)
        return (marker, fence.count, language.isEmpty ? nil : String(language))
    }

    private static func isClosingFence(_ trimmed: Substring, char: Character, minLength: Int)
        -> Bool
    {
        guard trimmed.count >= minLength else { return false }
        return trimmed.allSatisfy { $0 == char }
    }

    private static func isThematicBreak(_ trimmed: Substring) -> Bool {
        guard let marker = trimmed.first, marker == "-" || marker == "*" || marker == "_" else {
            return false
        }
        var count = 0
        for ch in trimmed {
            if ch == marker {
                count += 1
            } else if ch == " " || ch == "\t" {
                continue
            } else {
                return false
            }
        }
        return count >= 3
    }

    private static func heading(_ trimmed: Substring) -> Block? {
        let hashes = trimmed.prefix { $0 == "#" }
        guard !hashes.isEmpty, hashes.count <= 6 else { return nil }
        let rest = trimmed.dropFirst(hashes.count)
        guard rest.first == " " || rest.first == "\t" else { return nil }
        var content = trimHorizontalWhitespace(rest)
        if content.last == "#" {
            var end = content.endIndex
            while end > content.startIndex {
                let prev = content.index(before: end)
                if content[prev] == "#" {
                    end = prev
                } else {
                    break
                }
            }
            let prefix = content[..<end]
            if prefix.isEmpty {
                content = prefix
            } else if let lastBefore = prefix.last, lastBefore == " " || lastBefore == "\t" {
                content = trimHorizontalWhitespace(prefix)
            }
        }
        return Block(kind: .heading(level: hashes.count), text: String(content))
    }

    private static func quote(_ trimmed: Substring) -> (depth: Int, text: String)? {
        var cursor = trimmed.startIndex
        var depth = 0
        while cursor < trimmed.endIndex, trimmed[cursor] == ">" {
            depth += 1
            cursor = trimmed.index(after: cursor)
            var lookahead = cursor
            while lookahead < trimmed.endIndex,
                trimmed[lookahead] == " " || trimmed[lookahead] == "\t"
            {
                lookahead = trimmed.index(after: lookahead)
            }
            if lookahead < trimmed.endIndex, trimmed[lookahead] == ">" {
                cursor = lookahead
            } else {
                break
            }
        }
        guard depth > 0 else { return nil }
        if cursor < trimmed.endIndex,
            trimmed[cursor] != " " && trimmed[cursor] != "\t"
        {
            return nil
        }
        return (min(4, depth), String(trimHorizontalWhitespace(trimmed[cursor...])))
    }

    private static func listItem<S: StringProtocol>(_ line: S) -> Block? {
        let slice = stripTrailingCR(Substring(line))
        var leadingColumns = 0
        var cursor = slice.startIndex
        while cursor < slice.endIndex {
            if slice[cursor] == " " {
                leadingColumns += 1
                cursor = slice.index(after: cursor)
            } else if slice[cursor] == "\t" {
                leadingColumns += 2
                cursor = slice.index(after: cursor)
            } else {
                break
            }
        }
        let indent = min(3, leadingColumns / 2)
        let rest = slice[cursor...]
        guard let first = rest.first else { return nil }

        if first == "-" || first == "*" || first == "+" {
            let after = rest.dropFirst()
            guard after.first == " " || after.first == "\t" else { return nil }
            let content = trimHorizontalWhitespace(after)
            if let (checked, taskText) = taskMarker(content) {
                return Block(kind: .task(checked: checked), text: taskText, indent: indent)
            }
            return Block(kind: .bullet, text: String(content), indent: indent)
        }

        let digits = rest.prefix { $0.isNumber }
        guard !digits.isEmpty, digits.count <= 3, let number = Int(digits) else { return nil }
        var after = rest.dropFirst(digits.count)
        guard let punctuation = after.first, punctuation == "." || punctuation == ")" else {
            return nil
        }
        after = after.dropFirst()
        guard after.first == " " || after.first == "\t" else { return nil }
        return Block(
            kind: .ordered(number: number),
            text: String(trimHorizontalWhitespace(after)), indent: indent)
    }

    private static func taskMarker(_ content: Substring) -> (checked: Bool, text: String)? {
        guard content.count >= 3 else { return nil }
        let i0 = content.startIndex
        let i1 = content.index(after: i0)
        let i2 = content.index(after: i1)
        guard content[i0] == "[", content[i2] == "]" else { return nil }
        let mark = content[i1]
        let checked: Bool
        if mark == " " {
            checked = false
        } else if mark == "x" || mark == "X" {
            checked = true
        } else {
            return nil
        }
        let afterBracket = content.index(after: i2)
        if afterBracket == content.endIndex {
            return (checked, "")
        }
        guard content[afterBracket] == " " || content[afterBracket] == "\t" else {
            return nil
        }
        return (checked, String(trimHorizontalWhitespace(content[afterBracket...])))
    }

    // MARK: - GFM pipe tables

    private static func tableHeaderAndAlignments(headerLine: String, delimiterLine: Substring)
        -> (headers: [String], alignments: [TableAlignment])?
    {
        guard let alignments = parseTableDelimiter(delimiterLine) else { return nil }
        let trimmedHeader = trimHorizontalWhitespace(stripTrailingCR(Substring(headerLine)))
        guard containsUnescapedPipe(trimmedHeader) else { return nil }
        let headers = splitTableRow(trimmedHeader)
        guard !headers.isEmpty, headers.count == alignments.count else { return nil }
        return (headers, alignments)
    }

    static func parseTableDelimiter(_ trimmed: Substring) -> [TableAlignment]? {
        guard trimmed.contains("|"), trimmed.contains("-") else { return nil }
        for ch in trimmed {
            if ch != "|" && ch != "-" && ch != ":" && ch != " " && ch != "\t" {
                return nil
            }
        }
        var slice = trimmed
        if slice.first == "|" { slice = slice.dropFirst() }
        if slice.last == "|" { slice = slice.dropLast() }
        guard !slice.isEmpty else { return nil }

        let parts = slice.split(separator: "|", omittingEmptySubsequences: false)
        var alignments: [TableAlignment] = []
        alignments.reserveCapacity(parts.count)
        for part in parts {
            var cell = trimHorizontalWhitespace(part)
            guard !cell.isEmpty else { return nil }
            let leftColon = cell.first == ":"
            if leftColon { cell = cell.dropFirst() }
            let rightColon = cell.last == ":"
            if rightColon { cell = cell.dropLast() }
            guard !cell.isEmpty, cell.allSatisfy({ $0 == "-" }) else { return nil }
            if leftColon && rightColon {
                alignments.append(.center)
            } else if rightColon {
                alignments.append(.trailing)
            } else {
                alignments.append(.leading)
            }
        }
        return alignments.isEmpty ? nil : alignments
    }

    /// Returns whether `line` contains at least one unescaped `|` outside backtick code spans.
    static func containsUnescapedPipe(_ line: Substring) -> Bool {
        var cursor = line.startIndex
        while cursor < line.endIndex {
            let ch = line[cursor]
            if ch == "\\" {
                let next = line.index(after: cursor)
                if next < line.endIndex {
                    cursor = line.index(after: next)
                    continue
                }
                return false
            }
            if ch == "`" {
                if let afterCode = findClosingBackticks(in: line, from: cursor) {
                    cursor = afterCode
                    continue
                }
                // Unmatched backtick run: skip it as literal text.
                while cursor < line.endIndex && line[cursor] == "`" {
                    cursor = line.index(after: cursor)
                }
                continue
            }
            if ch == "|" {
                return true
            }
            cursor = line.index(after: cursor)
        }
        return false
    }

    /// Splits a GFM table row into trimmed raw cells, keeping pipes inside inline code
    /// spans and unescaping `\|` to `|` (both outside and inside inline code spans).
    static func splitTableRow(_ line: Substring) -> [String] {
        var slice = trimHorizontalWhitespace(line)
        guard !slice.isEmpty else { return [] }

        if slice.first == "|" {
            slice = slice.dropFirst()
        }
        if slice.last == "|", !hasTrailingEscapedPipe(slice) {
            slice = slice.dropLast()
        }
        if slice.isEmpty { return [] }

        var cells: [String] = []
        var current = ""
        var cursor = slice.startIndex

        while cursor < slice.endIndex {
            let ch = slice[cursor]
            if ch == "`" {
                if let afterCode = findClosingBackticks(in: slice, from: cursor) {
                    var codeCursor = cursor
                    while codeCursor < afterCode {
                        let codeCh = slice[codeCursor]
                        let next = slice.index(after: codeCursor)
                        if codeCh == "\\", next < afterCode, slice[next] == "|" {
                            current.append("|")
                            codeCursor = slice.index(after: next)
                        } else {
                            current.append(codeCh)
                            codeCursor = next
                        }
                    }
                    cursor = afterCode
                    continue
                }
                // Unmatched backtick run: consume the whole run literally per CommonMark §6.1.
                while cursor < slice.endIndex && slice[cursor] == "`" {
                    current.append("`")
                    cursor = slice.index(after: cursor)
                }
                continue
            }

            if ch == "\\" {
                let next = slice.index(after: cursor)
                if next < slice.endIndex {
                    let escaped = slice[next]
                    if escaped == "|" {
                        current.append("|")
                    } else {
                        current.append(ch)
                        current.append(escaped)
                    }
                    cursor = slice.index(after: next)
                    continue
                }
                current.append(ch)
                cursor = next
                continue
            }

            if ch == "|" {
                cells.append(String(trimHorizontalWhitespace(current)))
                current.removeAll(keepingCapacity: true)
                cursor = slice.index(after: cursor)
                continue
            }

            current.append(ch)
            cursor = slice.index(after: cursor)
        }
        cells.append(String(trimHorizontalWhitespace(current)))
        return cells
    }

    static func normalizeTableRow(_ row: [String], columnCount: Int) -> [String] {
        if row.count == columnCount { return row }
        if row.count > columnCount { return Array(row.prefix(columnCount)) }
        var padded = row
        padded.reserveCapacity(columnCount)
        while padded.count < columnCount {
            padded.append("")
        }
        return padded
    }

    private static func hasTrailingEscapedPipe(_ slice: Substring) -> Bool {
        guard slice.last == "|" else { return false }
        var backslashes = 0
        var idx = slice.index(before: slice.endIndex)
        while idx > slice.startIndex {
            idx = slice.index(before: idx)
            if slice[idx] == "\\" {
                backslashes += 1
            } else {
                break
            }
        }
        return backslashes % 2 == 1
    }

    /// If a backtick run starting at `start` has a matching closing run of the exact
    /// same length later in `slice`, returns the index immediately after that closing run.
    private static func findClosingBackticks(in slice: Substring, from start: Substring.Index)
        -> Substring.Index?
    {
        var openEnd = start
        var tickCount = 0
        while openEnd < slice.endIndex && slice[openEnd] == "`" {
            tickCount += 1
            openEnd = slice.index(after: openEnd)
        }
        guard tickCount > 0 else { return nil }

        var scan = openEnd
        while scan < slice.endIndex {
            if slice[scan] == "`" {
                var runEnd = scan
                var runCount = 0
                while runEnd < slice.endIndex && slice[runEnd] == "`" {
                    runCount += 1
                    runEnd = slice.index(after: runEnd)
                }
                if runCount == tickCount {
                    return runEnd
                }
                scan = runEnd
            } else {
                scan = slice.index(after: scan)
            }
        }
        return nil
    }
}

// =============================================================================
// MARK: - The interface vocabulary
// =============================================================================
//
// The components of section 2 of `docs/design/ui-audit-2026-12.md`. Each one
// is a thin layer over a system control or a system style; where the platform
// draws something itself (a list row, a button, a section header, a toggle),
// these hand the work to it. `ComponentGallery` shows every one of them.

// MARK: Pasteboard

/// Puts text on the general pasteboard. Copy Details goes through here.
enum MRPasteboard {
    static func copy(_ text: String) {
        #if os(macOS)
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(text, forType: .string)
        #else
            UIPasteboard.general.string = text
        #endif
    }
}

// MARK: Status word

/// A state said as one short word: "Ready", "Downloading", "Paused",
/// "Checking files", "Not connected".
///
/// The word is secondary text. A state that needs a colour shows it on a
/// symbol in front of the word, never on a box or a banner, so the state also
/// reads without colour.
///
/// State symbols are filled circles drawn monochrome: in hierarchical
/// rendering the circle fades to a tint and the mark inside loses contrast at
/// secondary size.
struct MRStatusWord: View {
    enum State: Equatable, Sendable, CaseIterable {
        /// Most states: no symbol, no colour.
        case neutral
        /// Finished: a green check mark.
        case success
        /// Needs the person: an orange exclamation mark.
        case attention
        /// Failed: a red cross.
        case failure

        var systemImage: String? {
            switch self {
            case .neutral: return nil
            case .success: return "checkmark.circle.fill"
            case .attention: return "exclamationmark.circle.fill"
            case .failure: return "xmark.circle.fill"
            }
        }

        var color: Color? {
            switch self {
            case .neutral: return nil
            case .success: return MRColor.success
            case .attention: return MRColor.attention
            case .failure: return MRColor.failure
            }
        }
    }

    let word: String
    var state: State = .neutral

    init(_ word: String, state: State = .neutral) {
        self.word = word
        self.state = state
    }

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: MRSpace.s1) {
            if let systemImage = state.systemImage, let color = state.color {
                Image(systemName: systemImage)
                    .symbolRenderingMode(.monochrome)
                    .foregroundStyle(color)
                    .accessibilityHidden(true)
            }
            Text(word)
                .foregroundStyle(.secondary)
        }
        .font(MRTextStyle.secondary.font)
        .accessibilityElement(children: .combine)
    }
}

// MARK: Notice

/// A notice: one line of secondary text with a leading symbol and at most one
/// button, placed where the problem is. Above the composer when it blocks
/// sending, under a reply when it concerns that reply. One at a time, the
/// most blocking first.
///
/// No coloured bar and no box. The raw detail (an error's description, a
/// path, byte counts) never appears in the text; it is behind Copy Details in
/// the context menu and in a VoiceOver action. The text says what happened
/// and what to do, in at most two short sentences.
///
/// Insert it with `.mrNoticeTransition()` inside `MRMotion.layout`: a fade
/// and an 8 pt rise, a fade under Reduce Motion. It never shakes or pulses.
struct MRNotice: View {
    enum Kind: Equatable, Sendable, CaseIterable {
        /// Needs the person: `exclamationmark.circle.fill` in orange.
        case attention
        /// Failed: `exclamationmark.circle.fill` in red.
        case failure
        /// A plain secondary footnote with no symbol, such as "Stopped".
        case plain

        var systemImage: String? {
            switch self {
            case .attention, .failure: return "exclamationmark.circle.fill"
            case .plain: return nil
            }
        }

        var color: Color? {
            switch self {
            case .attention: return MRColor.attention
            case .failure: return MRColor.failure
            case .plain: return nil
            }
        }
    }

    struct Action {
        let title: String
        var isEnabled = true
        let perform: () -> Void

        init(_ title: String, isEnabled: Bool = true, perform: @escaping () -> Void) {
            self.title = title
            self.isEnabled = isEnabled
            self.perform = perform
        }
    }

    let text: String
    var kind: Kind = .attention
    var action: Action?
    /// The text behind Copy Details. Nil hides the item.
    var details: String?

    @Environment(\.dynamicTypeSize) private var typeSize

    init(_ text: String, kind: Kind = .attention, action: Action? = nil, details: String? = nil) {
        self.text = text
        self.kind = kind
        self.action = action
        self.details = details
    }

    /// Whether tapping the notice message opens a native menu with
    /// `Copy Details`. On iOS, `.contextMenu` inside `Form` section headers is
    /// swallowed by `UICollectionView`, so a plain-styled `Menu` makes the
    /// details reachable on tap without altering layout or typography.
    var presentsTapMenuForDetails: Bool {
        #if os(iOS)
            details != nil
        #else
            false
        #endif
    }

    var body: some View {
        MRNoticeRowLayout(forceStacked: typeSize.isAccessibilitySize) {
            messageContent
            if let action {
                button(action)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .contentShape(Rectangle())
        .contextMenu {
            if let details {
                Button("Copy Details", systemImage: "doc.on.doc") {
                    MRPasteboard.copy(details)
                }
            }
        }
    }

    @ViewBuilder
    private var messageContent: some View {
        #if os(iOS)
            if let details {
                Menu {
                    Button("Copy Details", systemImage: "doc.on.doc") {
                        MRPasteboard.copy(details)
                    }
                } label: {
                    message
                }
                .buttonStyle(.plain)
            } else {
                message
            }
        #else
            message
        #endif
    }

    private var message: some View {
        HStack(alignment: .firstTextBaseline, spacing: MRSpace.s2) {
            if let systemImage = kind.systemImage, let color = kind.color {
                Image(systemName: systemImage)
                    .symbolRenderingMode(.monochrome)
                    .foregroundStyle(color)
                    .accessibilityHidden(true)
            }
            NoticeWrappingTextLayout {
                Text(text)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.leading)
            }
        }
        .font(kind == .plain ? MRTextStyle.footnote.font : MRTextStyle.secondary.font)
        .accessibilityElement(children: .combine)
        .accessibilityActions {
            if let details {
                Button("Copy Details") { MRPasteboard.copy(details) }
            }
        }
    }

    @ViewBuilder
    private func button(_ action: Action) -> some View {
        #if os(macOS)
            Button(action.title, action: action.perform)
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(!action.isEnabled)
        #else
            Button(action: action.perform) {
                Text(action.title)
                    .font(MRTextStyle.secondary.font.weight(.semibold))
                    .multilineTextAlignment(.leading)
                    .frame(minHeight: MRLayout.minimumTouchTarget)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.borderless)
            .disabled(!action.isEnabled)
            .hoverEffect(.highlight)
        #endif
    }
}

/// Places a notice's message beside its optional action button whenever at
/// least `minimumSideBySideMessageWidth` remains for the message, and stacks
/// the action beneath the message at accessibility text sizes or ultra-narrow
/// widths so the message never collapses into a single-character-wide ribbon.
struct MRNoticeRowLayout: Layout {
    let forceStacked: Bool
    private static let minimumSideBySideMessageWidth: CGFloat = 120

    func sizeThatFits(
        proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
    ) -> CGSize {
        guard let message = subviews.first else { return .zero }
        let action = subviews.count > 1 ? subviews[1] : nil
        guard let action else {
            let size = message.sizeThatFits(proposal)
            if let width = proposal.width, width.isFinite, width > 0 {
                return CGSize(width: max(width, size.width), height: size.height)
            }
            return size
        }

        let naturalActionSize = action.sizeThatFits(.unspecified)

        // Zero-width minimum-size probe (AppKit `fittingSize`): keep bounded
        // to one line instead of stacking or wrapping one character per line.
        if let width = proposal.width, width <= 1 {
            let naturalMessage = message.sizeThatFits(.unspecified)
            return CGSize(
                width: naturalActionSize.width,
                height: max(naturalMessage.height, naturalActionSize.height))
        }

        if forceStacked {
            let stackedProposal = ProposedViewSize(width: proposal.width, height: nil)
            let messageSize = message.sizeThatFits(stackedProposal)
            let stackedActionSize = action.sizeThatFits(stackedProposal)
            let width =
                if let proposed = proposal.width, proposed.isFinite {
                    max(proposed, max(messageSize.width, stackedActionSize.width))
                } else {
                    max(messageSize.width, stackedActionSize.width)
                }
            return CGSize(
                width: width,
                height: messageSize.height + MRSpace.s1 + stackedActionSize.height)
        }

        guard let proposedWidth = proposal.width, proposedWidth.isFinite else {
            let naturalMessage = message.sizeThatFits(.unspecified)
            return CGSize(
                width: naturalMessage.width + MRSpace.s3 + naturalActionSize.width,
                height: max(naturalMessage.height, naturalActionSize.height))
        }

        let sideBySideMessageWidth = proposedWidth - naturalActionSize.width - MRSpace.s3
        if sideBySideMessageWidth >= Self.minimumSideBySideMessageWidth {
            let messageSize = message.sizeThatFits(
                ProposedViewSize(width: sideBySideMessageWidth, height: nil))
            return CGSize(
                width: proposedWidth,
                height: max(messageSize.height, naturalActionSize.height))
        } else {
            let stackedProposal = ProposedViewSize(width: proposedWidth, height: nil)
            let messageSize = message.sizeThatFits(stackedProposal)
            let stackedActionSize = action.sizeThatFits(stackedProposal)
            return CGSize(
                width: max(proposedWidth, max(messageSize.width, stackedActionSize.width)),
                height: messageSize.height + MRSpace.s1 + stackedActionSize.height)
        }
    }

    func placeSubviews(
        in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
    ) {
        guard let message = subviews.first else { return }
        guard subviews.count > 1 else {
            message.place(
                at: CGPoint(x: bounds.minX, y: bounds.midY),
                anchor: .leading,
                proposal: ProposedViewSize(width: bounds.width, height: bounds.height))
            return
        }
        let action = subviews[1]
        let naturalActionSize = action.sizeThatFits(.unspecified)
        let sideBySideMessageWidth = bounds.width - naturalActionSize.width - MRSpace.s3

        if !forceStacked && sideBySideMessageWidth >= Self.minimumSideBySideMessageWidth {
            let messageSize = message.sizeThatFits(
                ProposedViewSize(width: sideBySideMessageWidth, height: nil))
            message.place(
                at: CGPoint(x: bounds.minX, y: bounds.midY),
                anchor: .leading,
                proposal: ProposedViewSize(width: sideBySideMessageWidth, height: messageSize.height))
            action.place(
                at: CGPoint(x: bounds.maxX, y: bounds.midY),
                anchor: .trailing,
                proposal: ProposedViewSize(
                    width: naturalActionSize.width, height: naturalActionSize.height))
        } else {
            let stackedProposal = ProposedViewSize(width: bounds.width, height: nil)
            let messageSize = message.sizeThatFits(stackedProposal)
            let stackedActionSize = action.sizeThatFits(stackedProposal)
            message.place(
                at: CGPoint(x: bounds.minX, y: bounds.minY),
                anchor: .topLeading,
                proposal: ProposedViewSize(width: bounds.width, height: messageSize.height))
            action.place(
                at: CGPoint(x: bounds.minX, y: bounds.minY + messageSize.height + MRSpace.s1),
                anchor: .topLeading,
                proposal: ProposedViewSize(width: bounds.width, height: stackedActionSize.height))
        }
    }
}

/// Lays out wrapping notice text at its full multi-line height for every real
/// width while keeping zero-width minimum-size probes (such as AppKit's
/// `NSSplitViewController` `fittingSize`) to a single line instead of wrapping
/// one character per line and inflating the window's minimum height.
private struct NoticeWrappingTextLayout: Layout {
    func sizeThatFits(
        proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
    ) -> CGSize {
        guard let subview = subviews.first else { return .zero }
        if let width = proposal.width, width <= 1 {
            let natural = subview.sizeThatFits(.unspecified)
            return CGSize(width: 0, height: natural.height)
        }
        return subview.sizeThatFits(ProposedViewSize(width: proposal.width, height: nil))
    }

    func placeSubviews(
        in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
    ) {
        subviews.first?.place(
            at: bounds.origin,
            anchor: .topLeading,
            proposal: ProposedViewSize(width: bounds.width, height: bounds.height))
    }

    func explicitAlignment(
        of guide: VerticalAlignment, in bounds: CGRect, proposal: ProposedViewSize,
        subviews: Subviews, cache: inout ()
    ) -> CGFloat? {
        guard let subview = subviews.first else { return nil }
        let dimensions = subview.dimensions(
            in: ProposedViewSize(width: bounds.width, height: bounds.height))
        guard let value = dimensions[explicit: guide] else { return nil }
        return bounds.minY + value
    }
}

// MARK: Buttons

/// Where an action button sits, which decides its system style.
enum MRButtonPlacement: Sendable {
    /// In a form: `.borderedProminent` and `.bordered`.
    case form
    /// In a toolbar or floating over content: `.glassProminent` and `.glass`.
    case overContent
}

/// The weight of an action button. One primary action per screen.
enum MRButtonProminence: Sendable {
    case primary
    case secondary
}

/// An action button drawn by the system.
///
/// One primary action per screen. On iPhone and iPad a page's primary action
/// is large and as wide as the column; on the Mac it keeps its natural width.
/// Destructive actions are not buttons on a screen: they live in menus and
/// swipe actions and confirm with a system dialog whose button repeats the
/// verb ("Delete Chat"). Secondary actions live in a More menu (`ellipsis`).
struct MRActionButton: View {
    let title: String
    var systemImage: String?
    var prominence: MRButtonProminence = .primary
    var placement: MRButtonPlacement = .form
    let action: () -> Void

    @Environment(\.isEnabled) private var isEnabled

    init(
        _ title: String, systemImage: String? = nil, prominence: MRButtonProminence = .primary,
        placement: MRButtonPlacement = .form, action: @escaping () -> Void
    ) {
        self.title = title
        self.systemImage = systemImage
        self.prominence = prominence
        self.placement = placement
        self.action = action
    }

    var body: some View {
        styled(
            Button(action: action) {
                label
                    #if os(iOS)
                        .frame(maxWidth: .infinity)
                    #endif
            }
            .accessibilityLabel(title)
        )
        #if os(iOS)
            .controlSize(.large)
        #endif
    }

    @ViewBuilder private var label: some View {
        if let systemImage {
            Label(title, systemImage: systemImage)
        } else {
            Text(title)
        }
    }

    @ViewBuilder
    private func styled<B: View>(_ button: B) -> some View {
        switch (prominence, placement) {
        case (.primary, .form):
            // White on the accent fill, whatever foreground the button sits
            // in: a section header's would otherwise reach the label.
            #if os(iOS)
                button.buttonStyle(.borderedProminent).tint(MRColor.accentFill)
                    .foregroundStyle(isEnabled ? AnyShapeStyle(Color.white) : AnyShapeStyle(.tertiary))
            #else
                button.buttonStyle(.borderedProminent)
            #endif
        case (.secondary, .form):
            // An enabled secondary button names its action in the accent. In
            // the label's own colour it read the same as a disabled button.
            #if os(iOS)
                button.buttonStyle(.bordered)
                    .foregroundStyle(isEnabled ? AnyShapeStyle(Color.accentColor) : AnyShapeStyle(.tertiary))
            #else
                button.buttonStyle(.bordered)
            #endif
        case (.primary, .overContent): button.buttonStyle(.glassProminent)
        case (.secondary, .overContent): button.buttonStyle(.glass)
        }
    }
}

/// A small borderless symbol button, such as Copy and Regenerate under a
/// reply. The title is its VoiceOver label and its Mac tooltip. On touch the
/// hit target is 44 points whatever the symbol's size.
struct MRSymbolButton: View {
    let title: String
    let systemImage: String
    let action: () -> Void

    init(_ title: String, systemImage: String, action: @escaping () -> Void) {
        self.title = title
        self.systemImage = systemImage
        self.action = action
    }

    var body: some View {
        Button(action: action) {
            Label(title, systemImage: systemImage)
                .labelStyle(.iconOnly)
                .symbolRenderingMode(.hierarchical)
                #if os(iOS)
                    .frame(
                        minWidth: MRLayout.minimumTouchTarget,
                        minHeight: MRLayout.minimumTouchTarget)
                    .contentShape(Rectangle())
                #endif
        }
        .buttonStyle(.borderless)
        .foregroundStyle(.secondary)
        .help(title)
        #if os(iOS)
            .hoverEffect(.highlight)
        #endif
    }
}

// MARK: Rows and sections

/// A section of a system `List` or `Form` whose header is sentence case.
///
/// iOS draws grouped headers in capitals unless told otherwise; this turns
/// that off. `prominent` gives the headline-sized header Instruments uses.
/// A footer is rare: a row label never needs a paragraph under it.
struct MRSection<Content: View, Footer: View>: View {
    let title: String?
    var prominent = false
    @ViewBuilder var content: Content
    @ViewBuilder var footer: Footer

    var body: some View {
        Section {
            content
        } header: {
            if let title {
                Text(title).textCase(nil)
            }
        } footer: {
            footer
        }
        .headerProminence(prominent ? .increased : .standard)
    }
}

extension MRSection where Footer == EmptyView {
    init(_ title: String? = nil, prominent: Bool = false, @ViewBuilder content: () -> Content) {
        self.title = title
        self.prominent = prominent
        self.content = content()
        self.footer = EmptyView()
    }
}

extension MRSection where Footer == Text {
    init(
        _ title: String? = nil, footer: String, prominent: Bool = false,
        @ViewBuilder content: () -> Content
    ) {
        self.title = title
        self.prominent = prominent
        self.content = content()
        self.footer = Text(footer)
    }
}

extension View {
    /// The grouped form of the platform: inset grouped on iPhone and iPad,
    /// grouped on the Mac. On the system grouped background.
    @ViewBuilder
    func mrGroupedForm() -> some View {
        #if os(macOS)
            self.formStyle(.grouped)
        #else
            self.listStyle(.insetGrouped)
        #endif
    }
}

/// One fact per row: a label on the leading edge and its value on the
/// trailing edge, as a system `LabeledContent`. Wrap it in a
/// `NavigationLink` and the system adds the chevron.
///
/// The value takes tabular digits so a changing number does not shift. At
/// accessibility text sizes the value moves under the label rather than
/// being truncated.
struct MRValueRow: View {
    let label: String
    /// A second line under the label, where the label alone would not tell
    /// two rows apart.
    let detail: String?
    let value: String
    /// What VoiceOver says for the value, when the visible value abbreviates
    /// ("47.6 gigabytes" for "47.6 GB").
    var spokenValue: String?

    @Environment(\.dynamicTypeSize) private var typeSize

    init(_ label: String, detail: String? = nil, value: String, spokenValue: String? = nil) {
        self.label = label
        self.detail = detail
        self.value = value
        self.spokenValue = spokenValue
    }

    var body: some View {
        Group {
            if typeSize.isAccessibilitySize {
                VStack(alignment: .leading, spacing: MRSpace.s1) {
                    Text(label)
                    if let detail {
                        Text(detail)
                            .foregroundStyle(.secondary)
                    }
                    Text(value)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityElement(children: .combine)
            } else {
                LabeledContent {
                    Text(value).monospacedDigit()
                } label: {
                    Text(label)
                    if let detail { Text(detail) }
                }
            }
        }
        .modifier(MRSpokenValue(value: spokenValue))
    }
}

private struct MRSpokenValue: ViewModifier {
    let value: String?

    func body(content: Content) -> some View {
        if let value {
            content.accessibilityValue(value)
        } else {
            content
        }
    }
}

// MARK: Progress

/// A determinate ring, the App Store's download control and, while the
/// prompt is read, the chat's Stop button (`MRReplyRing`): a track, an accent
/// arc from the top, and a symbol in the middle.
///
/// - The arc advances with `MRMotion.progress` at each sample. Under Reduce
///   Motion it steps.
/// - `isStalled` (one layer has taken longer than `MRMotion.stallThreshold`)
///   makes the arc's leading end breathe between 60 and 100 percent opacity
///   every 1.2 s. Not under Reduce Motion.
/// - A nil `fraction` is the system spinner, the last resort.
///
/// The ring sets its spoken value in percent. The control that holds it sets
/// the label ("Stop", "Download").
struct MRProgressRing<Center: View>: View {
    var fraction: Double?
    var isStalled = false
    var sampleInterval: TimeInterval = MRMotion.progressCap
    var diameter: CGFloat = MRLayout.sendButtonSize
    var lineWidth: CGFloat = 3
    @ViewBuilder var center: Center

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorSchemeContrast) private var contrast

    init(
        fraction: Double?, isStalled: Bool = false,
        sampleInterval: TimeInterval = MRMotion.progressCap,
        diameter: CGFloat = MRLayout.sendButtonSize, lineWidth: CGFloat = 3,
        @ViewBuilder center: () -> Center
    ) {
        self.fraction = fraction
        self.isStalled = isStalled
        self.sampleInterval = sampleInterval
        self.diameter = diameter
        self.lineWidth = lineWidth
        self.center = center()
    }

    /// The part of the arc that breathes when a layer stalls.
    private static var leadingEnd: Double { 0.06 }

    var body: some View {
        ZStack {
            if let fraction {
                Circle()
                    .stroke(trackStyle, lineWidth: lineWidth)
                arc(clamped(fraction))
            } else {
                ProgressView()
                    .progressViewStyle(.circular)
                    .controlSize(.small)
            }
            center
        }
        .frame(width: diameter, height: diameter)
        .accessibilityValue(spokenValue)
    }

    private var trackStyle: AnyShapeStyle {
        contrast == .increased ? AnyShapeStyle(.tertiary) : AnyShapeStyle(MRColor.track)
    }

    private var spokenValue: String {
        guard let fraction else { return "In progress" }
        return "\(Int((clamped(fraction) * 100).rounded())) percent"
    }

    private func clamped(_ value: Double) -> Double {
        value.isFinite ? min(max(value, 0), 1) : 0
    }

    @ViewBuilder
    private func arc(_ value: Double) -> some View {
        let breathes = isStalled && !reduceMotion && value > 0
        let solidEnd = breathes ? max(0, value - Self.leadingEnd) : value
        ZStack {
            segment(from: 0, to: solidEnd)
            if breathes {
                PhaseAnimator([MRMotion.breathOpacity.upperBound, MRMotion.breathOpacity.lowerBound])
                { opacity in
                    segment(from: solidEnd, to: value).opacity(opacity)
                } animation: { _ in
                    .easeInOut(duration: MRMotion.breathPeriod / 2)
                }
            }
        }
        .mrAnimation(.progress, value: value, sampleInterval: sampleInterval)
    }

    private func segment(from start: Double, to end: Double) -> some View {
        Circle()
            .trim(from: start, to: end)
            .stroke(.tint, style: StrokeStyle(lineWidth: lineWidth, lineCap: .round))
            .rotationEffect(.degrees(-90))
    }
}

extension MRProgressRing where Center == EmptyView {
    init(
        fraction: Double?, isStalled: Bool = false,
        sampleInterval: TimeInterval = MRMotion.progressCap,
        diameter: CGFloat = MRLayout.sendButtonSize, lineWidth: CGFloat = 3
    ) {
        self.init(
            fraction: fraction, isStalled: isStalled,
            sampleInterval: sampleInterval, diameter: diameter, lineWidth: lineWidth
        ) { EmptyView() }
    }
}

// MARK: The reply's ring

/// What the ring around Stop says about the reply in flight.
enum ReplyRingStage: Equatable, Sendable {
    /// The prompt is read in: the share read so far, over all its passes.
    case reading(Double)
    /// Tokens are written. There is no share to show, so the ring turns.
    case writing
    /// Stop was pressed and the engine is reaching its safe point.
    case stopping
}

/// How the ring around Stop moves, as a function of the time alone (owner,
/// 2026-12-09: "优雅的，和输出速度无关"). The ring holds one and feeds it the
/// stage and the stall flag as they change; it never sees a token.
///
/// - Reading: the share read, never less than the highest shown.
/// - Writing: an arc that turns once every `MRMotion.orbitPeriod`, at 2
///   tokens a second as at 8. A stalled layer brings it to rest over
///   `MRMotion.orbitGlide`, and it breathes there; when the layer ends it
///   picks up again from where it rests, over the same glide.
struct ReplyRingMotion: Equatable, Sendable {
    /// The share of the prompt the ring shows.
    private(set) var readShare: Double = 0
    /// The orbit, from the moment writing starts.
    private(set) var orbit: Orbit?

    struct Orbit: Equatable, Sendable {
        /// The turns made by `anchor`, and what the orbit does after it.
        private(set) var anchor: Date
        private(set) var turnsAtAnchor: Double = 0
        private(set) var isMoving: Bool
        /// Whether the motion after `anchor` starts or ends with a glide.
        private(set) var glides = false

        init(start: Date, isMoving: Bool) {
            anchor = start
            self.isMoving = isMoving
        }

        /// Whole and partial turns made by `date`.
        func turns(at date: Date) -> Double {
            let glide = MRMotion.orbitGlide
            let t = max(0, date.timeIntervalSince(anchor))
            let distance: Double
            switch (isMoving, glides) {
            case (true, false):
                distance = t
            case (true, true):
                // From rest to full pace, evenly, over the glide.
                distance = t < glide ? t * t / (2 * glide) : glide / 2 + (t - glide)
            case (false, _):
                // From full pace to rest, evenly, over the glide.
                distance = t < glide ? t - t * t / (2 * glide) : glide / 2
            }
            return turnsAtAnchor + distance / MRMotion.orbitPeriod
        }

        mutating func setMoving(_ moving: Bool, at date: Date) {
            guard moving != isMoving else { return }
            turnsAtAnchor = turns(at: date)
            anchor = date
            isMoving = moving
            glides = true
        }
    }

    mutating func update(_ stage: ReplyRingStage, isStalled: Bool, at date: Date) {
        switch stage {
        case .reading(let share):
            // A reply after one that wrote starts the ring again.
            if orbit != nil {
                orbit = nil
                readShare = 0
            }
            if share.isFinite { readShare = max(readShare, min(max(share, 0), 1)) }
        case .writing:
            if orbit == nil {
                readShare = 1
                orbit = Orbit(start: date, isMoving: !isStalled)
            } else {
                orbit?.setMoving(!isStalled, at: date)
            }
        case .stopping:
            break
        }
    }

    /// The orbit's turns at `date`; nil before writing starts.
    func turns(at date: Date) -> Double? { orbit?.turns(at: date) }
}

/// The ring around Stop while a reply is in flight, and on a chat's row while
/// it writes. Reading fills a determinate ring as the prompt is read; writing
/// is an arc with a fading tail that turns at one calm pace
/// (`ReplyRingMotion`); Stopping is the system spinner. Under Reduce Motion
/// writing is a still, whole ring, dimmed while a layer stalls.
struct MRReplyRing: View {
    let stage: ReplyRingStage
    var isStalled = false
    var diameter: CGFloat = MRLayout.sendButtonSize
    var lineWidth: CGFloat = 2.5

    @State private var motion = ReplyRingMotion()
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorSchemeContrast) private var contrast

    /// The orbit's arc, as a share of the circle.
    static let arcLength = 0.3

    init(
        stage: ReplyRingStage, isStalled: Bool = false,
        diameter: CGFloat = MRLayout.sendButtonSize, lineWidth: CGFloat = 2.5
    ) {
        self.stage = stage
        self.isStalled = isStalled
        self.diameter = diameter
        self.lineWidth = lineWidth
        // The first frame already shows the stage it is given.
        var motion = ReplyRingMotion()
        motion.update(stage, isStalled: isStalled, at: Date())
        _motion = State(initialValue: motion)
    }

    var body: some View {
        ZStack {
            switch stage {
            case .reading:
                MRProgressRing(
                    fraction: motion.readShare, isStalled: isStalled, diameter: diameter,
                    lineWidth: lineWidth
                )
                .transition(.opacity)
            case .writing:
                orbit.transition(.opacity)
            case .stopping:
                ProgressView()
                    .progressViewStyle(.circular)
                    .controlSize(.small)
                    .transition(.opacity)
            }
        }
        .frame(width: diameter, height: diameter)
        .animation(MRMotion.animation(.quick, reduceMotion: reduceMotion), value: kind)
        .onChange(of: stage) { _, new in motion.update(new, isStalled: isStalled, at: Date()) }
        .onChange(of: isStalled) { _, stalled in
            motion.update(stage, isStalled: stalled, at: Date())
        }
        .accessibilityValue(spokenValue)
    }

    /// Which of the three the ring is: a change of kind cross-fades, a new
    /// share does not.
    private var kind: Int {
        switch stage {
        case .reading: 0
        case .writing: 1
        case .stopping: 2
        }
    }

    private var spokenValue: String {
        switch stage {
        case .reading: "\(Int((motion.readShare * 100).rounded())) percent"
        case .writing: "Writing"
        case .stopping: "In progress"
        }
    }

    private var trackStyle: AnyShapeStyle {
        contrast == .increased ? AnyShapeStyle(.tertiary) : AnyShapeStyle(MRColor.track)
    }

    @ViewBuilder private var orbit: some View {
        if reduceMotion {
            Circle()
                .stroke(.tint, lineWidth: lineWidth)
                .opacity(isStalled ? MRMotion.breathOpacity.lowerBound : 1)
        } else if isStalled {
            PhaseAnimator([MRMotion.breathOpacity.upperBound, MRMotion.breathOpacity.lowerBound]) {
                opacity in
                turning(arcOpacity: opacity)
            } animation: { _ in
                .easeInOut(duration: MRMotion.breathPeriod / 2)
            }
        } else {
            turning(arcOpacity: 1)
        }
    }

    /// The track, and the arc at the angle the motion gives for each frame.
    /// The angle comes from the clock, not from an animation, so nothing
    /// else in the composer is carried along by it.
    private func turning(arcOpacity: Double) -> some View {
        TimelineView(.animation(minimumInterval: 1.0 / 60)) { context in
            let turns = motion.turns(at: context.date) ?? 0
            ZStack {
                Circle().stroke(trackStyle, lineWidth: lineWidth)
                arc
                    .opacity(arcOpacity)
                    .rotationEffect(.degrees(turns * 360 - 90))
            }
        }
    }

    /// The arc from its tail to its head, the tail fading out; solid under
    /// Increase Contrast.
    private var arc: some View {
        Circle()
            .trim(from: 0, to: Self.arcLength)
            .stroke(.tint, style: StrokeStyle(lineWidth: lineWidth, lineCap: .round))
            .mask {
                // Wider than the circle by the stroke: a mask of the
                // circle's own square cuts the stroke's outer half flat
                // where the circle touches it, a quarter turn from the
                // tail and so just behind the head.
                Group {
                    if contrast == .increased {
                        Rectangle()
                    } else {
                        AngularGradient(
                            stops: [
                                .init(color: .clear, location: 0),
                                .init(color: .black, location: Self.arcLength),
                                .init(color: .black, location: Self.arcLength + 0.06),
                                .init(color: .clear, location: 0.94),
                            ], center: .center)
                    }
                }
                .padding(-lineWidth)
            }
    }
}

// MARK: The Instruments button

/// How the bar's Instruments button moves while a reply is written (owner,
/// 2026-12-10, and his choice of 2026-12-11): the symbol and a glow of the
/// hues behind it breathe together, and the hues turn. A function of the
/// time alone, as the ring around Stop is (`ReplyRingMotion`): it never sees
/// a token.
enum InstrumentsButtonMotion {
    enum Mode: Equatable, Sendable {
        /// The plain symbol: no reply is written.
        case still
        /// Breathing and turning, with the clock.
        case breathing
        /// Coloured and not moving, under Reduce Motion.
        case held
    }

    static func mode(isWriting: Bool, reduceMotion: Bool) -> Mode {
        guard isWriting else { return .still }
        return reduceMotion ? .held : .breathing
    }

    /// One frame: how far the hues have turned (0 up to 1), the glow's
    /// opacity and size, and the symbol's size.
    struct Frame: Equatable, Sendable {
        var turn: Double
        var glow: Double
        /// The glow against its own diameter (`MRInstrumentsSymbol.glowDiameter`).
        var glowScale: Double
        /// The symbol against its own size.
        var glyphScale: Double
    }

    /// The frame `elapsed` seconds after the reply started. A breath starts
    /// at its low end, so the button comes in softly: the symbol at its own
    /// size, the glow faint and small.
    static func frame(at elapsed: TimeInterval) -> Frame {
        let t = max(0, elapsed)
        let phase = (t / MRMotion.instrumentsBreathPeriod).truncatingRemainder(dividingBy: 1)
        let turn = (t / MRMotion.instrumentsHuePeriod).truncatingRemainder(dividingBy: 1)
        return frame(turn: turn, lift: (1 - cos(2 * .pi * phase)) / 2)
    }

    /// Under Reduce Motion: the hues where they start, the glow halfway,
    /// the symbol at its own size.
    static let heldFrame = Frame(
        turn: 0, glow: blend(MRMotion.instrumentsBreathGlow, 0.5),
        glowScale: blend(MRMotion.instrumentsBreathGlowScale, 0.5), glyphScale: 1)

    /// The frame `lift` of the way through a breath (0 low, 1 full).
    private static func frame(turn: Double, lift: Double) -> Frame {
        Frame(
            turn: turn,
            glow: blend(MRMotion.instrumentsBreathGlow, lift),
            glowScale: blend(MRMotion.instrumentsBreathGlowScale, lift),
            glyphScale: blend(MRMotion.instrumentsBreathScale, lift))
    }

    private static func blend(_ range: ClosedRange<Double>, _ amount: Double) -> Double {
        range.lowerBound + (range.upperBound - range.lowerBound) * amount
    }
}

/// The symbol of the bar's Instruments button (`gauge.with.needle`). While a
/// reply is written it takes the hues of `MRColor.instrumentsBreath` and
/// breathes with a glow of them behind it.
///
/// `isWriting` is the one input that changes, once when a reply starts and
/// once when it ends. The frames come from a clock inside this view, and
/// they move it by scale and opacity alone, which take no room: the bar
/// around it and the transcript are not laid out or redrawn with them.
struct MRInstrumentsSymbol: View {
    let isWriting: Bool

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorSchemeContrast) private var contrast
    /// When the breath began: the reply's start, or this view's first frame.
    @State private var start = Date()

    /// The glow's circle, before its blur and its breath.
    static let glowDiameter: CGFloat = 24
    static let glowBlur: CGFloat = 6

    var body: some View {
        Group {
            switch InstrumentsButtonMotion.mode(isWriting: isWriting, reduceMotion: reduceMotion) {
            case .still:
                symbol
            case .held:
                coloured(InstrumentsButtonMotion.heldFrame)
            case .breathing:
                TimelineView(
                    .animation(minimumInterval: MRMotion.instrumentsBreathFrameInterval)
                ) { context in
                    coloured(
                        InstrumentsButtonMotion.frame(
                            at: context.date.timeIntervalSince(start)))
                }
            }
        }
        .onChange(of: isWriting) { _, writing in
            if writing { start = Date() }
        }
    }

    private var symbol: some View {
        Image(systemName: "gauge.with.needle")
    }

    /// The hues as a gradient around the centre, turned by `turn`.
    private func hues(_ turn: Double) -> AngularGradient {
        let colours = MRColor.instrumentsBreath
        return AngularGradient(
            colors: colours + colours.prefix(1), center: .center,
            angle: .degrees(turn * 360))
    }

    /// Under Increase Contrast the symbol keeps the label colour, and the
    /// glow alone carries the hues.
    private func coloured(_ frame: InstrumentsButtonMotion.Frame) -> some View {
        symbol
            .foregroundStyle(
                contrast == .increased ? AnyShapeStyle(.primary) : AnyShapeStyle(hues(frame.turn)))
            .scaleEffect(frame.glyphScale)
            .background {
                Circle()
                    .fill(hues(frame.turn))
                    .frame(width: Self.glowDiameter, height: Self.glowDiameter)
                    .scaleEffect(frame.glowScale)
                    .blur(radius: Self.glowBlur)
                    .opacity(frame.glow)
                    .allowsHitTesting(false)
                    .accessibilityHidden(true)
            }
    }
}

/// A determinate bar: the system linear progress view in the accent,
/// advancing with `MRMotion.progress` at each sample and stepping under
/// Reduce Motion. The system speaks its value in percent.
struct MRLinearProgress: View {
    let fraction: Double
    var sampleInterval: TimeInterval = MRMotion.progressCap
    /// What VoiceOver calls the bar ("Download").
    var label: String

    init(_ label: String, fraction: Double, sampleInterval: TimeInterval = MRMotion.progressCap) {
        self.label = label
        self.fraction = fraction
        self.sampleInterval = sampleInterval
    }

    var body: some View {
        ProgressView(value: fraction.isFinite ? min(max(fraction, 0), 1) : 0)
            .progressViewStyle(.linear)
            .mrAnimation(.progress, value: fraction, sampleInterval: sampleInterval)
            .accessibilityLabel(label)
    }
}

// MARK: Figures

/// The one large figure a screen may have: the dial's value, a download's
/// progress. Display type with tabular digits, and an optional secondary
/// detail beside it ("of 517 GB").
///
/// Between two real samples the figure rolls (`numericText`); inside
/// Instruments (`rolls: false`) and under Reduce Motion it swaps. It is one
/// VoiceOver element whose value is the figure in words.
struct MRDisplayFigure: View {
    /// What VoiceOver calls the figure ("Memory", "Downloaded").
    let label: String
    let value: String
    /// The number behind `value`, which drives the roll.
    var numericValue: Double
    var detail: String?
    var rolls = true
    /// Draws the figure in red, for a value out of range. The text that goes
    /// with it says why.
    var isOutOfRange = false
    /// The value in words for VoiceOver, when `value` abbreviates.
    var spokenValue: String?

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.dynamicTypeSize) private var typeSize

    init(
        label: String, value: String, numericValue: Double, detail: String? = nil,
        rolls: Bool = true, isOutOfRange: Bool = false, spokenValue: String? = nil
    ) {
        self.label = label
        self.value = value
        self.numericValue = numericValue
        self.detail = detail
        self.rolls = rolls
        self.isOutOfRange = isOutOfRange
        self.spokenValue = spokenValue
    }

    var body: some View {
        let layout =
            typeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: MRSpace.s0))
            : AnyLayout(HStackLayout(alignment: .firstTextBaseline, spacing: MRSpace.s2))
        layout {
            Text(value)
                .mrTextStyle(.display)
                .foregroundStyle(isOutOfRange ? AnyShapeStyle(MRColor.failure) : AnyShapeStyle(.primary))
                .lineLimit(1)
                .minimumScaleFactor(0.5)
                .contentTransition(
                    MRMotion.figureTransition(
                        value: numericValue, rolls: rolls, reduceMotion: reduceMotion))
                .animation(rolls ? MRMotion.animation(.quick, reduceMotion: reduceMotion) : nil, value: numericValue)
            if let detail {
                Text(detail)
                    .font(MRTextStyle.body.font.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .minimumScaleFactor(0.5)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(label)
        .accessibilityValue(spokenValue ?? [value, detail].compactMap { $0 }.joined(separator: " "))
    }
}

// MARK: Gauges

/// A trace without axes for an Instruments gauge, drawn with Swift Charts. It extends
/// by one sample at a time with `MRMotion.progress`.
struct MRSparkline: View {
    let samples: [Double]
    var color: Color = MRColor.seriesLayers

    var body: some View {
        Chart(Array(samples.enumerated()), id: \.offset) { item in
            LineMark(x: .value("Sample", item.offset), y: .value("Value", item.element))
                .interpolationMethod(.monotone)
                .lineStyle(StrokeStyle(lineWidth: 1.5, lineCap: .round, lineJoin: .round))
                .foregroundStyle(color)
        }
        .chartXAxis(.hidden)
        .chartYAxis(.hidden)
        .chartLegend(.hidden)
        .chartYScale(domain: .automatic(includesZero: true))
        .mrAnimation(.progress, value: samples.count)
        .accessibilityHidden(true)
    }
}


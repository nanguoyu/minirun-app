import XCTest

/// The interface's words, checked against the voice rules of the 2026-12
/// redesign brief (`docs/design/ui-audit-2026-12.md`, sections 1, 2.1 and 2.4).
///
/// It reads every Swift file of the app target (`Apps/Minirun/Sources`, less
/// the review fixtures under `Sources/Mocks`), pulls out each string literal
/// with a small Swift lexer, decides from where the literal stands whether a
/// person can read it, and checks those that can:
///
/// - **negative-assurance**: what did not happen or how careful the app is
///   ("refuse", "will not", "nothing", "never", "without", "rather than",
///   "safely", "honestly", "quietly", "unchanged", "not affected", "was not
///   changed", "no grant was taken").
/// - **engineering-term**: the code's nouns that the glossary of 2.1 replaces
///   (artifact, container, digest, verify, budget, conversation, turn,
///   runner, catalog and the rest of `engineeringTerms`). Instruments may use
///   them; its two files are exempt from this category only.
/// - **em-dash**, **middle-dot** (and its look-alikes), **semicolon** joining
///   two statements.
/// - **all-caps**: a literal in capitals, and every `.textCase(.uppercase)` and
///   `.mrLabel(` call site.
/// - **monospace**: every monospaced font outside the brief's four places
///   (`MRType.micro`, `.metric`, `.readout`, `.path`, `design: .monospaced`).
/// - **too-long**: more words than the literal's role allows: a button three
///   words, a title 40 characters, an accessibility label 40 characters, any
///   other text two sentences and 140 characters.
///
/// How a literal is judged to be interface text, and the limits of that:
/// it stands inside the arguments of a SwiftUI text-taking call (`Text`,
/// `Label`, `Button`, `.alert`, `.navigationTitle`, `.accessibilityLabel`,
/// the app's own cards and banners: `interfaceCalls`), or after an argument
/// label that names copy (`headline:`, `message:`, `actionTitle:`: see
/// `copyLabels`), or inside a declaration whose name says it returns copy
/// (`summary`, `sentence`, `productReason`: see `copyDeclarations`). Literals
/// joined with `+` are judged as one string. Literals inside logging,
/// assertions, error construction, identifiers, symbol names and paths are
/// not text, and neither is a literal given to a name containing
/// `diagnostic` or `namedError`: that is where a package puts the raw detail
/// that Copy Details carries. The scan therefore misses copy that reaches a view through a
/// variable declared under another name, and it does not read the package
/// modules (MinirunKit, StorageCore) whose error descriptions some screens
/// print. Section 3.8 of the brief lists those diagnostics; they stay out of
/// the interface rather than out of this scan.
///
/// A line can opt out of named categories with a comment on it or on the
/// line above: `// copy-scan: allow monospace` for one of the four places the
/// brief allows monospace.
///
/// `Apps/Minirun/CopyRulesBaseline.tsv` holds today's count per file and
/// category. The test fails when a file's count in a category rises above its
/// baseline or a file without a baseline has a finding, and passes while
/// counts fall. The failure message is the list of findings by file and line;
/// the proposed baseline is printed and written to a temporary file. Each
/// package of the redesign lowers its files' lines to zero.
final class CopyRulesTests: XCTestCase {

    func testInterfaceCopyFollowsTheVoiceRules() throws {
        let root = Self.repositoryRoot
        let scan = CopyScan.run(root: root)
        let baseline = try Self.readBaseline()

        var rises: [String] = []
        var falls: [String] = []
        for (key, count) in scan.counts.sorted(by: { $0.key < $1.key }) {
            let allowed = baseline[key] ?? 0
            if count > allowed {
                rises.append("\(key.path) \(key.category): \(count), baseline \(allowed)")
            } else if count < allowed {
                falls.append("\(key.path) \(key.category): \(count), baseline \(allowed)")
            }
        }
        for (key, allowed) in baseline where scan.counts[key] == nil {
            falls.append("\(key.path) \(key.category): 0, baseline \(allowed)")
        }

        let proposed = CopyScan.baselineText(scan.counts)
        let proposedURL = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("CopyRulesBaseline.tsv")
        try? proposed.write(to: proposedURL, atomically: true, encoding: .utf8)

        print(scan.report())
        print("Copy scan totals: \(scan.totalsLine())")
        if !falls.isEmpty {
            print(
                "Copy scan: \(falls.count) baseline entries can be lowered:\n  "
                    + falls.sorted().joined(separator: "\n  ")
                    + "\nProposed baseline: \(proposedURL.path)")
        }
        if !rises.isEmpty {
            XCTFail(
                "Interface copy broke the voice rules in \(rises.count) place(s) beyond the "
                    + "baseline:\n  " + rises.sorted().joined(separator: "\n  ")
                    + "\n\nFindings by file:\n" + scan.report(only: Set(rises.map {
                        String($0.prefix(while: { $0 != " " }))
                    }))
                    + "\nProposed baseline: \(proposedURL.path)")
        }
    }

    /// The scanner finds what it is meant to find, on a fixture written here.
    func testTheScannerReadsLiteralsInTheirPlace() {
        let source = #"""
            struct V: View {
                var body: some View {
                    Text("Nothing was written \u{2014} rather than guess.")
                    Button("Verify all files on the drive") {}
                    Text("Ready").accessibilityIdentifier("composer-field")
                    Image(systemName: "arrow.up.circle.fill")
                    Text("PRESETS").font(MRType.micro)
                    Text("Tap \(name) to start; it opens the chat.")
                    // copy-scan: allow monospace
                    Text("x = 1").font(MRType.path)
                }
            }
            enum E {
                var summary: String {
                    switch self {
                    case .a: return "The runner refused this "
                        + "turn."
                    }
                }
                var namedError: String { "budget refused \u{2014} diagnostic" }
            }
            func f() { print("never shown, never checked") }
            """#
        let findings = CopyScan.scan(source: source, path: "Fixture.swift")
        func has(_ category: CopyScan.Category, _ line: Int) -> Bool {
            findings.contains { $0.category == category && $0.line == line }
        }
        XCTAssertTrue(has(.negativeAssurance, 3), "\(findings)")
        XCTAssertTrue(has(.emDash, 3), "\(findings)")
        XCTAssertTrue(has(.engineeringTerm, 4), "\(findings)")
        XCTAssertTrue(has(.tooLong, 4), "a five-word button: \(findings)")
        XCTAssertTrue(has(.allCaps, 7), "\(findings)")
        XCTAssertTrue(has(.monospace, 7), "\(findings)")
        XCTAssertTrue(has(.semicolon, 8), "\(findings)")
        XCTAssertFalse(has(.monospace, 10), "an allowed line: \(findings)")
        XCTAssertTrue(has(.negativeAssurance, 16), "a joined literal: \(findings)")
        XCTAssertTrue(has(.engineeringTerm, 16), "\(findings)")
        XCTAssertFalse(findings.contains { $0.line == 5 || $0.line == 6 }, "\(findings)")
        XCTAssertFalse(findings.contains { $0.line >= 20 }, "diagnostics: \(findings)")
    }

    // MARK: Files

    static var repositoryRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()  // Tests
            .deletingLastPathComponent()  // Minirun
            .deletingLastPathComponent()  // Apps
            .deletingLastPathComponent()
            .standardizedFileURL
    }

    /// Beside `project.yml`, outside every target's sources.
    static var baselineURL: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("CopyRulesBaseline.tsv")
    }

    static func readBaseline() throws -> [CopyScan.Key: Int] {
        let text = try String(contentsOf: baselineURL, encoding: .utf8)
        var result: [CopyScan.Key: Int] = [:]
        for line in text.split(separator: "\n") where !line.hasPrefix("#") {
            let fields = line.split(separator: "\t").map(String.init)
            guard fields.count == 3, let count = Int(fields[1]) else { continue }
            result[CopyScan.Key(path: fields[2], category: fields[0])] = count
        }
        return result
    }
}

/// The scanner behind `CopyRulesTests`, kept free of XCTest.
enum CopyScan {

    enum Category: String, CaseIterable {
        case negativeAssurance = "negative-assurance"
        case engineeringTerm = "engineering-term"
        case emDash = "em-dash"
        case middleDot = "middle-dot"
        case semicolon
        case allCaps = "all-caps"
        case monospace
        case tooLong = "too-long"
    }

    struct Finding: CustomStringConvertible {
        let path: String
        let line: Int
        let category: Category
        let text: String
        var description: String { "\(path):\(line) [\(category.rawValue)] \(text)" }
    }

    struct Key: Hashable, Comparable {
        let path: String
        let category: String
        static func < (a: Key, b: Key) -> Bool {
            (a.path, a.category) < (b.path, b.category)
        }
    }

    struct Result {
        let findings: [Finding]
        let files: Int
        let literals: Int

        var counts: [Key: Int] {
            var counts: [Key: Int] = [:]
            for finding in findings {
                counts[Key(path: finding.path, category: finding.category.rawValue), default: 0] += 1
            }
            return counts
        }

        func totalsLine() -> String {
            var parts = ["\(findings.count) findings in \(Set(findings.map(\.path)).count) files"]
            for category in Category.allCases {
                parts.append("\(category.rawValue) \(findings.filter { $0.category == category }.count)")
            }
            parts.append("(\(literals) interface literals read in \(files) files)")
            return parts.joined(separator: ", ")
        }

        /// The to-do list: every finding, by file and line.
        func report(only paths: Set<String>? = nil) -> String {
            var out = ""
            let byFile = Dictionary(grouping: findings, by: \.path)
            for path in byFile.keys.sorted() where paths == nil || paths!.contains(path) {
                let items = byFile[path]!.sorted { ($0.line, $0.category.rawValue) < ($1.line, $1.category.rawValue) }
                out += "\(path) (\(items.count))\n"
                for item in items {
                    let text = item.text.count > 100 ? String(item.text.prefix(97)) + "..." : item.text
                    out += "  L\(item.line) [\(item.category.rawValue)] \(text)\n"
                }
            }
            return out
        }
    }

    static let sourceDirectory = "Apps/Minirun/Sources"
    /// Review fixtures; section 3.8 of the brief.
    static let excludedDirectories = ["Apps/Minirun/Sources/Mocks/"]
    /// Instruments is written for the reader who asked for the engine's
    /// words (brief 2.1, rule 4).
    static let engineeringExempt: Set<String> = [
        "Apps/Minirun/Sources/Screens/InstrumentPanelView.swift",
        "Apps/Minirun/Sources/DesignSystem/Components/Instruments.swift",
    ]

    static func run(root: URL) -> Result {
        let directory = root.appendingPathComponent(sourceDirectory)
        var findings: [Finding] = []
        var files = 0
        var literals = 0
        let enumerator = FileManager.default.enumerator(
            at: directory, includingPropertiesForKeys: nil)
        var urls: [URL] = []
        while let url = enumerator?.nextObject() as? URL {
            if url.pathExtension == "swift" { urls.append(url) }
        }
        let rootPath = root.standardizedFileURL.resolvingSymlinksInPath().path + "/"
        for url in urls.sorted(by: { $0.path < $1.path }) {
            let full = url.standardizedFileURL.resolvingSymlinksInPath().path
            let path = full.hasPrefix(rootPath) ? String(full.dropFirst(rootPath.count)) : full
            if excludedDirectories.contains(where: { path.hasPrefix($0) }) { continue }
            guard let source = try? String(contentsOf: url, encoding: .utf8) else { continue }
            files += 1
            var count = 0
            findings += scan(source: source, path: path, interfaceLiterals: &count)
            literals += count
        }
        return Result(findings: findings, files: files, literals: literals)
    }

    static func baselineText(_ counts: [Key: Int]) -> String {
        var text =
            "# Interface copy findings per file and category, today. CopyRulesTests fails "
            + "when a count rises.\n# category\tcount\tpath\n"
        for (key, count) in counts.sorted(by: { $0.key < $1.key }) {
            text += "\(key.category)\t\(count)\t\(key.path)\n"
        }
        return text
    }

    // MARK: Rules

    static let negativePatterns = [
        #"\brefus"#, #"\bwill not\b"#, #"\bwon['’]t\b"#,
        #"\bnothing\b"#, #"\bnever\b"#, #"\bwithout\b"#,
        #"\brather than\b"#, #"\bsafely\b"#, #"\bhonestly\b"#, #"\bquietly\b"#,
        #"\bunchanged\b"#, #"\bnot affected\b"#, #"\bno files are\b"#,
        #"\bdoes not (modify|change|delete|move|write)\b"#,
        #"\b(is|are|was|were) not (sent|changed|touched|deleted|written|moved|modified)\b"#,
        #"\bno \w+ (was|were) (taken|changed|written|deleted|moved|sent)\b"#,
    ].map { try! NSRegularExpression(pattern: $0, options: [.caseInsensitive]) }

    /// The glossary's words to remove (2.1) and the nouns of root cause 2.
    static let engineeringTerms = [
        #"\bartifacts?\b"#, #"\bcontainers?\b"#, #"\bindex\b"#, #"\btree\b"#, #"\bpayload"#,
        #"\bdigests?\b"#, #"\brepositor(y|ies)\b"#, #"\brevisions?\b"#, #"\bprefill"#,
        #"\bdecode\b"#, #"\bresident\b"#, #"\bpinned\b"#, #"\bdeterministic\b"#,
        #"\bcausal cache\b"#, #"\brouted experts?\b"#, #"\bprojections?\b"#,
        #"\bstaged pair\b"#, #"\bhot set\b"#, #"\brunners?\b"#, #"\bruntimes?\b"#,
        #"\bfootprint\b"#, #"\bgrants?\b"#, #"\bbookmarks?\b"#, #"\bconversations?\b"#,
        #"\b(this|the|a|each|every|last|next|current|running) turns?\b"#, #"\bturns\b"#,
        #"\bresponses?\b"#, #"\bgeneration\b"#, #"\bbudgets?\b"#, #"\bfloor\b"#,
        #"\bgenerous\b"#, #"\bverif"#, #"\bspot-check"#, #"\bstorage locations?\b"#,
        #"\bvolumes?\b"#, #"\btransfers?\b"#, #"\bcatalog"#, #"\blocal cop(y|ies)\b"#,
        #"\bthis copy\b"#, #"\bstreamed\b"#, #"\bdevice limit\b"#, #"\bceiling\b"#,
    ].map { try! NSRegularExpression(pattern: $0, options: [.caseInsensitive]) }

    static let middleDots: Set<UInt32> = [0x00B7, 0x2022, 0x2219, 0x22C5, 0x30FB]
    static let acronyms = [
        "GB", "MB", "TB", "KB", "GiB", "MiB", "GPU", "CPU", "USB", "NVME", "NVMe", "SSD",
        "RAM", "MLX", "SHA", "URL", "ID", "OK", "HF", "MoE", "BF16", "FP4", "FP8",
    ]

    /// Calls whose string arguments a person reads.
    static let interfaceCalls: Set<String> = [
        "Text", "Label", "Button", "Toggle", "Picker", "TextField", "SecureField", "Section",
        "Menu", "NavigationLink", "Link", "LabeledContent", "ContentUnavailableView",
        "EmptyStateView", "StatusChip", "NamedErrorCard", "banner", "alert",
        "confirmationDialog", "navigationTitle", "navigationSubtitle", "accessibilityLabel",
        "accessibilityValue", "accessibilityHint", "help", "badge", "searchable", "GroupBox",
        "DisclosureGroup", "Stepper", "HelpTip", "SectionHeader", "ProgressView", "ShareLink",
        "LocalizedStringKey", "MRNotice", "RefusalCard", "AssessmentCard", "DetailRow",
        "MetricRow", "FactRow", "EmptyChatsButton", "StatusLine", "MRTransferBlock",
    ]
    /// Argument labels that carry copy into a custom view or value.
    static let copyLabels: Set<String> = [
        "headline", "message", "title", "text", "caption", "subtitle", "detail", "actionTitle",
        "label", "hint", "prompt", "note", "footer", "header", "summary", "sentence",
        "explanation", "placeholder", "body", "recovery", "status", "notice",
    ]
    /// Declarations whose value is copy, by a word in their name.
    static let copyDeclarationWords = [
        "summary", "headline", "message", "title", "sentence", "phrase", "productreason",
        "productdetail", "label", "caption", "subtitle", "detail", "status", "notice",
        "explanation", "hint", "spoken", "figures", "copy", "body", "prompt", "footer",
        "error", "warning", "untitled",
    ]
    static let nonCopyDeclarations: Set<String> = [
        "description", "debugDescription", "namedError", "reason", "identifier", "rawValue",
        "id", "key", "path", "glyphName", "systemImage", "symbolName", "url", "diagnostic",
        "provenance", "headlineKey",
    ]
    /// A name that says its text is for a log, a record or Copy Details.
    static let diagnosticWords = ["diagnostic", "Diagnostic", "namedError", "NamedError"]
    /// Calls whose arguments are never interface text: logs, assertions,
    /// identifiers, symbols, paths, lookups.
    static let nonInterfaceCalls: Set<String> = [
        "print", "debugPrint", "NSLog", "os_log", "log", "fatalError", "precondition",
        "preconditionFailure", "assert", "assertionFailure", "accessibilityIdentifier",
        "Image", "NSImage", "UIImage", "Color", "URL", "NSPredicate", "UTType", "Bundle",
        "appendingPathComponent", "contains", "hasPrefix", "hasSuffix", "replacingOccurrences",
        "components", "split", "range", "value", "string", "object", "set", "bool", "integer",
        "removeObject", "Notification", "Name", "NSRegularExpression", "Logger", "record",
        "XCTFail", "keyboardShortcut", "font", "invalidArgument", "environmentUnavailable",
        "underlying", "refuse", "fail", "throwing", "posix", "shortTransfer",
        "knobOutOfRange", "knobNotSupported", "runnerUnavailable", "transport",
        "malformedResponse", "SceneStorage", "AppStorage", "tag", "id", "matching",
        "suiteName", "Selector", "dateFormat", "Locale", "TimeZone", "available",
    ]
    static let nonCopyLabels: Set<String> = [
        "systemImage", "systemName", "forKey", "named", "identifier", "id", "key", "path",
        "withExtension", "forResource", "format", "uniformTypeIdentifier", "suiteName",
        "prefix", "namedError", "reason", "description", "operation", "bundleIdentifier",
        "image", "symbol", "glyph", "rawValue", "filename", "pathComponent",
    ]
    static let buttonCalls: Set<String> = ["Button", "Menu", "NavigationLink", "Link", "EmptyChatsButton", "ShareLink"]
    static let titleCalls: Set<String> = [
        "navigationTitle", "alert", "confirmationDialog", "Section", "ContentUnavailableView",
        "GroupBox", "SectionHeader",
    ]
    static let accessibilityCalls: Set<String> = [
        "accessibilityLabel", "accessibilityValue", "accessibilityHint", "help",
    ]

    enum Role { case button, title, accessibility, text }

    static func scan(source: String, path: String) -> [Finding] {
        var count = 0
        return scan(source: source, path: path, interfaceLiterals: &count)
    }

    static func scan(source: String, path: String, interfaceLiterals: inout Int) -> [Finding] {
        let lexed = Lexer(source: source).run()
        var findings: [Finding] = []

        func allowed(_ category: Category, _ line: Int) -> Bool {
            for candidate in [line, line - 1] {
                if let comment = lexed.allowComments[candidate],
                    comment.contains(category.rawValue)
                {
                    return true
                }
            }
            return false
        }
        func add(_ category: Category, _ line: Int, _ text: String) {
            if category == .engineeringTerm, engineeringExempt.contains(path) { return }
            if allowed(category, line) { return }
            findings.append(Finding(path: path, line: line, category: category, text: text))
        }

        // Style call sites: capitals and monospace.
        for site in lexed.styleSites {
            add(site.category, site.line, site.text)
        }

        for literal in lexed.literals {
            guard let role = role(of: literal) else { continue }
            let text = literal.text
            guard text.unicodeScalars.contains(where: { CharacterSet.letters.contains($0) })
            else { continue }
            if text.contains("://") || text.hasPrefix("/") { continue }
            interfaceLiterals += 1
            let line = literal.line
            let range = NSRange(text.startIndex..., in: text)
            if negativePatterns.contains(where: { $0.firstMatch(in: text, range: range) != nil }) {
                add(.negativeAssurance, line, text)
            }
            if engineeringTerms.contains(where: { $0.firstMatch(in: text, range: range) != nil }) {
                add(.engineeringTerm, line, text)
            }
            if text.unicodeScalars.contains(where: { $0.value == 0x2014 }) {
                add(.emDash, line, text)
            }
            if hasJoiningDot(text) { add(.middleDot, line, text) }
            if hasJoiningSemicolon(text) { add(.semicolon, line, text) }
            if isAllCaps(text) { add(.allCaps, line, text) }
            if isTooLong(text, role: role) { add(.tooLong, line, text) }
        }
        return findings
    }

    static func role(of literal: Lexer.Literal) -> Role? {
        if let label = literal.label, nonCopyLabels.contains(label) { return nil }
        if literal.calls.contains(where: { nonInterfaceCalls.contains($0) }) { return nil }
        if let declaration = literal.declaration,
            nonCopyDeclarations.contains(declaration)
                || diagnosticWords.contains(where: { declaration.contains($0) }),
            !literal.calls.contains(where: { interfaceCalls.contains($0) })
        {
            return nil
        }
        let inner = literal.calls.last(where: { interfaceCalls.contains($0) })
        let isCopyLabel = literal.label.map { copyLabels.contains($0) } ?? false
        let lowered = literal.declaration?.lowercased() ?? ""
        let isCopyDeclaration = copyDeclarationWords.contains { lowered.contains($0) }
        guard inner != nil || isCopyLabel || isCopyDeclaration else { return nil }
        if literal.label == "actionTitle" { return .button }
        if let inner {
            if buttonCalls.contains(inner) && literal.isFirstArgument { return .button }
            if titleCalls.contains(inner) && literal.isFirstArgument { return .title }
            if accessibilityCalls.contains(inner) { return .accessibility }
        }
        if literal.label == "headline" || literal.label == "title" { return .title }
        return .text
    }

    static func hasJoiningDot(_ text: String) -> Bool {
        let scalars = Array(text.unicodeScalars)
        for (index, scalar) in scalars.enumerated() where middleDots.contains(scalar.value) {
            // A bullet that opens the text is a list marker.
            if scalar.value == 0x2022, index == 0 { continue }
            return true
        }
        return false
    }

    static func hasJoiningSemicolon(_ text: String) -> Bool {
        let scalars = Array(text.unicodeScalars)
        for index in scalars.indices where scalars[index] == ";" {
            guard index > 0, index + 2 < scalars.count else { continue }
            if CharacterSet.letters.contains(scalars[index - 1]) || scalars[index - 1] == "}",
                scalars[index + 1] == " ",
                CharacterSet.letters.contains(scalars[index + 2]) || scalars[index + 2] == "{"
            {
                return true
            }
        }
        return false
    }

    static func isAllCaps(_ text: String) -> Bool {
        var stripped = text.replacingOccurrences(of: "{x}", with: " ")
        for acronym in acronyms {
            stripped = stripped.replacingOccurrences(
                of: "\\b\(acronym)\\b", with: " ", options: .regularExpression)
        }
        let letters = stripped.unicodeScalars.filter { CharacterSet.letters.contains($0) }
        guard letters.count >= 4 else { return false }
        return letters.allSatisfy { CharacterSet.uppercaseLetters.contains($0) }
    }

    static func isTooLong(_ text: String, role: Role) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        switch role {
        case .button:
            let words = trimmed.split(whereSeparator: { $0 == " " || $0 == "\n" })
            return words.count > 3 || trimmed.count > 28
        case .title:
            return trimmed.count > 40
        case .accessibility:
            return trimmed.count > 40
        case .text:
            return trimmed.count > 140 || sentences(in: trimmed) > 2
        }
    }

    static func sentences(in text: String) -> Int {
        let scalars = Array(text.unicodeScalars)
        var count = 0
        for index in scalars.indices where ".!?".unicodeScalars.contains(scalars[index]) {
            let next = index + 1 < scalars.count ? scalars[index + 1] : " "
            let previous = index > 0 ? scalars[index - 1] : " "
            // A decimal point or an ellipsis made of dots is not an ending.
            if CharacterSet.decimalDigits.contains(previous), CharacterSet.decimalDigits.contains(next) {
                continue
            }
            if next == "." { continue }
            if next == " " || next == "\n" || index + 1 == scalars.count { count += 1 }
        }
        return max(count, text.isEmpty ? 0 : 1)
    }

    // MARK: The lexer

    /// A Swift lexer that knows exactly what the scan needs: comments, string
    /// literals (plain, multi-line, raw, with interpolations), identifiers,
    /// brackets, `:`, `+` and `=`, and line numbers.
    struct Lexer {
        struct Literal {
            var text: String
            let line: Int
            /// The calls this literal is an argument of, outermost first.
            let calls: [String]
            let label: String?
            let declaration: String?
            let isFirstArgument: Bool
        }

        struct StyleSite {
            let line: Int
            let category: Category
            let text: String
        }

        struct Output {
            var literals: [Literal] = []
            var styleSites: [StyleSite] = []
            var allowComments: [Int: String] = [:]
        }

        private enum Token: Equatable {
            case identifier(String)
            case punctuation(Character)
            case literal
        }

        let scalars: [Unicode.Scalar]
        private var index = 0
        private var line = 1
        private var output = Output()
        private var tokens: [Token] = []
        /// One entry per open parenthesis: the call it belongs to, and whether
        /// a comma has been seen inside it at its own depth.
        private var parens: [(call: String?, commas: Int)] = []
        /// One entry per open brace: the declaration whose body it is.
        private var braces: [String?] = []
        private var pending: (name: String, depth: Int)?
        private var lastLiteralWasJoinable = false

        init(source: String) { scalars = Array(source.unicodeScalars) }

        func run() -> Output {
            var lexer = self
            lexer.lex()
            return lexer.output
        }

        private func peek(_ offset: Int = 0) -> Unicode.Scalar? {
            let at = index + offset
            return at < scalars.count ? scalars[at] : nil
        }

        private var previousSignificant: Token? { tokens.last }

        private mutating func lex() {
            while let scalar = peek() {
                if scalar == "\n" {
                    line += 1
                    index += 1
                    endOfLine()
                    continue
                }
                if scalar == "/" && peek(1) == "/" {
                    lineComment()
                    continue
                }
                if scalar == "/" && peek(1) == "*" {
                    blockComment()
                    continue
                }
                if scalar == "\"" || (scalar == "#" && rawStringAhead()) {
                    let startLine = line
                    let text = stringLiteral()
                    emitLiteral(text, line: startLine)
                    continue
                }
                if CharacterSet.letters.contains(scalar) || scalar == "_" {
                    let name = identifier()
                    identifierToken(name)
                    continue
                }
                if CharacterSet.decimalDigits.contains(scalar) {
                    while let next = peek(),
                        CharacterSet.alphanumerics.contains(next) || next == "_" || next == "."
                    {
                        index += 1
                    }
                    tokens.append(.punctuation("0"))
                    continue
                }
                index += 1
                if CharacterSet.whitespaces.contains(scalar) { continue }
                punctuation(Character(scalar))
            }
        }

        private mutating func endOfLine() {
            // A declaration without a body ends with its line, unless the
            // line plainly continues.
            guard let pendingNow = pending, pendingNow.depth == parens.count else { return }
            if case .punctuation(let p) = previousSignificant, "=+(,:?&|".contains(p) { return }
            pending = nil
        }

        private mutating func lineComment() {
            var text = ""
            while let scalar = peek(), scalar != "\n" {
                text.unicodeScalars.append(scalar)
                index += 1
            }
            if let range = text.range(of: "copy-scan: allow") {
                output.allowComments[line] = String(text[range.upperBound...])
            }
        }

        private mutating func blockComment() {
            var depth = 0
            repeat {
                if peek() == "/" && peek(1) == "*" {
                    depth += 1
                    index += 2
                } else if peek() == "*" && peek(1) == "/" {
                    depth -= 1
                    index += 2
                } else {
                    if peek() == "\n" { line += 1 }
                    index += 1
                }
            } while depth > 0 && index < scalars.count
        }

        private func rawStringAhead() -> Bool {
            var offset = 0
            while peek(offset) == "#" { offset += 1 }
            return offset > 0 && peek(offset) == "\""
        }

        private mutating func identifier() -> String {
            var name = ""
            while let scalar = peek(),
                CharacterSet.alphanumerics.contains(scalar) || scalar == "_"
            {
                name.unicodeScalars.append(scalar)
                index += 1
            }
            return name
        }

        private mutating func identifierToken(_ name: String) {
            switch name {
            case "func", "var", "let", "subscript":
                let save = index
                while let scalar = peek(), CharacterSet.whitespaces.contains(scalar) {
                    index += 1
                }
                let declared = identifier()
                if !declared.isEmpty {
                    pending = (declared, parens.count)
                } else {
                    index = save
                }
                tokens.append(.identifier(name))
                return
            case "init":
                pending = ("init", parens.count)
            default:
                break
            }
            // `.textCase(.uppercase)`, `.mrLabel(`, and the monospaced fonts.
            if name == "uppercase", case .punctuation(".") = previousSignificant,
                tokens.count >= 3, tokens[tokens.count - 3] == .identifier("textCase")
            {
                output.styleSites.append(StyleSite(line: line, category: .allCaps, text: ".textCase(.uppercase)"))
            }
            if name == "mrLabel", case .punctuation(".") = previousSignificant {
                output.styleSites.append(StyleSite(line: line, category: .allCaps, text: ".mrLabel()"))
            }
            if ["micro", "metric", "readout", "path"].contains(name),
                case .punctuation(".") = previousSignificant,
                tokens.count >= 2, tokens[tokens.count - 2] == .identifier("MRType")
            {
                output.styleSites.append(StyleSite(line: line, category: .monospace, text: "MRType.\(name)"))
            }
            if name == "monospaced", case .punctuation(".") = previousSignificant,
                tokens.count >= 3, tokens[tokens.count - 3] == .identifier("design")
            {
                output.styleSites.append(StyleSite(line: line, category: .monospace, text: "design: .monospaced"))
            }
            if name == "monospaced", case .punctuation(".") = previousSignificant, peek() == "(" {
                output.styleSites.append(StyleSite(line: line, category: .monospace, text: ".monospaced()"))
            }
            tokens.append(.identifier(name))
            lastLiteralWasJoinable = false
        }

        private mutating func punctuation(_ character: Character) {
            switch character {
            case "(":
                var call: String?
                if case .identifier(let name) = previousSignificant { call = name }
                parens.append((call, 0))
            case ")":
                if !parens.isEmpty { parens.removeLast() }
            case ",":
                if !parens.isEmpty { parens[parens.count - 1].commas += 1 }
            case "{":
                braces.append(pending?.name ?? braces.last ?? nil)
                pending = nil
            case "}":
                if !braces.isEmpty { braces.removeLast() }
            default:
                break
            }
            if character != "+" { lastLiteralWasJoinable = false }
            tokens.append(.punctuation(character))
        }

        private mutating func emitLiteral(_ text: String, line startLine: Int) {
            // `"a" + "b"`: one string, judged where it starts.
            if case .punctuation("+") = previousSignificant, lastLiteralWasJoinable,
                !output.literals.isEmpty
            {
                output.literals[output.literals.count - 1].text += text
                tokens.append(.literal)
                lastLiteralWasJoinable = true
                return
            }
            var label: String?
            if case .punctuation(":") = previousSignificant, tokens.count >= 2,
                case .identifier(let name) = tokens[tokens.count - 2]
            {
                label = name
            }
            // `notice = "..."`: the assigned name says what the text is for.
            var assigned: String?
            if case .punctuation("=") = previousSignificant, tokens.count >= 2,
                case .identifier(let name) = tokens[tokens.count - 2]
            {
                assigned = name
            }
            let calls = parens.compactMap(\.call)
            let isFirst = (parens.last?.commas ?? 0) == 0
            output.literals.append(
                Literal(
                    text: text, line: startLine, calls: calls, label: label,
                    declaration: assigned ?? pending?.name ?? braces.last ?? nil,
                    isFirstArgument: isFirst))
            tokens.append(.literal)
            lastLiteralWasJoinable = true
        }

        /// Reads a literal from its opening delimiter; interpolations become
        /// `{x}`.
        private mutating func stringLiteral() -> String {
            var hashes = 0
            while peek() == "#" {
                hashes += 1
                index += 1
            }
            let multiline = peek() == "\"" && peek(1) == "\"" && peek(2) == "\""
            index += multiline ? 3 : 1
            var text = ""
            func closes(_ lexer: Lexer) -> Bool {
                if multiline {
                    guard lexer.peek() == "\"", lexer.peek(1) == "\"", lexer.peek(2) == "\"" else {
                        return false
                    }
                    for offset in 0..<hashes where lexer.peek(3 + offset) != "#" { return false }
                    return true
                }
                guard lexer.peek() == "\"" else { return false }
                for offset in 0..<hashes where lexer.peek(1 + offset) != "#" { return false }
                return true
            }
            while let scalar = peek() {
                if closes(self) {
                    index += (multiline ? 3 : 1) + hashes
                    break
                }
                if scalar == "\\" {
                    var escapeHashes = 0
                    while escapeHashes < hashes, peek(1 + escapeHashes) == "#" { escapeHashes += 1 }
                    if escapeHashes == hashes {
                        index += 1 + hashes
                        escape(into: &text, multiline: multiline)
                        continue
                    }
                }
                if scalar == "\n" {
                    line += 1
                    text.append(" ")
                    index += 1
                    while let next = peek(), next == " " || next == "\t" { index += 1 }
                    continue
                }
                text.unicodeScalars.append(scalar)
                index += 1
            }
            if multiline { text = text.trimmingCharacters(in: .whitespaces) }
            return text
        }

        private mutating func escape(into text: inout String, multiline: Bool) {
            guard let next = peek() else { return }
            switch next {
            case "(":
                index += 1
                var depth = 1
                while let scalar = peek(), depth > 0 {
                    if scalar == "\"" || (scalar == "#" && rawStringAhead()) {
                        _ = stringLiteral()
                        continue
                    }
                    if scalar == "(" { depth += 1 }
                    if scalar == ")" { depth -= 1 }
                    if scalar == "\n" { line += 1 }
                    index += 1
                }
                text += "{x}"
            case "u":
                index += 1
                if peek() == "{" {
                    index += 1
                    var hex = ""
                    while let scalar = peek(), scalar != "}" {
                        hex.unicodeScalars.append(scalar)
                        index += 1
                    }
                    index += 1
                    if let value = UInt32(hex, radix: 16), let decoded = Unicode.Scalar(value) {
                        text.unicodeScalars.append(decoded)
                    }
                }
            case "n", "t", "r":
                index += 1
                text += " "
            case "\n":
                // A multi-line literal's line continuation.
                index += 1
                line += 1
                while let scalar = peek(), scalar == " " || scalar == "\t" { index += 1 }
            default:
                index += 1
                text.unicodeScalars.append(next)
            }
        }
    }
}

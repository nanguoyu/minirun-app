import MinirunKit
import SwiftUI

/// What the transfer has said about one file since the app subscribed to it.
enum DownloadFileActivity: Equatable, Sendable {
    case downloading
    case done
    case failed
}

/// One file's state in Show Files.
enum DownloadFileState: Equatable, Sendable {
    case done
    /// On its way, with the share of it on the drive when that is known.
    case downloading(fraction: Double?)
    case waiting
    case failed

    var word: String {
        switch self {
        case .done: return "Done"
        case .downloading(let fraction?):
            return "Downloading, \(Int((fraction * 100).rounded(.down))) percent"
        case .downloading: return "Downloading"
        case .waiting: return "Waiting"
        case .failed: return "Failed"
        }
    }
}

/// Show Files: a download's files, searchable, each with its size and a state
/// glyph, and the count done. A view for people who want to see the files;
/// the plan, revision and digests are behind Copy Report, as text.
struct DownloadFilesView: View {
    let modelID: ModelID

    @Environment(AppModel.self) private var model
    @State private var query = ""

    var body: some View {
        DownloadFilesList(modelID: modelID, query: query)
            .searchable(text: $query, prompt: "Search")
            .navigationTitle("Files")
            #if os(iOS)
                .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    Button("Copy Report", systemImage: "doc.on.doc") {
                        if let report = DownloadFilesPresentation.report(for: modelID, in: model) {
                            MRPasteboard.copy(report)
                        }
                    }
                    .disabled(model.downloadPlanForPresentation(modelID) == nil)
                }
            }
    }
}

/// The list itself, without the search field and the toolbar, so a render
/// test can draw it.
struct DownloadFilesList: View {
    let modelID: ModelID
    var query: String = ""

    @Environment(AppModel.self) private var model

    private var plan: DownloadPlan? { model.downloadPlanForPresentation(modelID) }

    var body: some View {
        let states = DownloadFilesPresentation.states(for: modelID, in: model)
        let files = (plan?.files ?? []).filter {
            query.isEmpty || $0.path.localizedCaseInsensitiveContains(query)
        }
        List {
            if let plan {
                Section {
                    ForEach(files, id: \.path) { file in
                        DownloadFileRow(file: file, state: states[file.path] ?? .waiting)
                    }
                } header: {
                    header(plan: plan, states: states)
                }
            }
        }
        .overlay {
            if plan == nil {
                ContentUnavailableView("No Files Yet", systemImage: "doc")
            } else if files.isEmpty {
                ContentUnavailableView.search(text: query)
            }
        }
        .accessibilityIdentifier("download-files")
    }

    private func header(plan: DownloadPlan, states: [String: DownloadFileState]) -> some View {
        let done = plan.files.filter { states[$0.path] == .done }.count
        return HStack(alignment: .firstTextBaseline) {
            Text(DownloadFilesPresentation.count(done: done, total: plan.files.count))
            Spacer(minLength: MRSpace.s2)
            if case .active(let progress) = model.state(of: modelID),
                let rate = MRFormat.bytesPerSecond(progress.bytesPerSecond)
            {
                Text(rate)
            }
        }
        .monospacedDigit()
        .textCase(nil)
    }
}

/// One file: its path, its size, and a glyph for its state.
struct DownloadFileRow: View {
    let file: RepoFile
    let state: DownloadFileState

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: MRSpace.s3) {
            glyph
                .frame(width: 18)
            Text(file.path)
                .mrTextStyle(.monospacedFootnote)
                .foregroundStyle(.primary)
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
            Spacer(minLength: MRSpace.s2)
            Text(MRFormat.size(file.sizeBytes))
                .mrTextStyle(.secondary)
                .monospacedDigit()
                .lineLimit(1)
                .layoutPriority(1)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(file.path)
        .accessibilityValue("\(MRFormat.spokenSize(file.sizeBytes)), \(state.word)")
    }

    @ViewBuilder private var glyph: some View {
        switch state {
        case .done:
            Image(systemName: "checkmark.circle.fill")
                .symbolRenderingMode(.monochrome)
                .foregroundStyle(MRColor.success)
        case .downloading(let fraction):
            MRProgressRing(fraction: fraction ?? 0, diameter: 14, lineWidth: 2)
                .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + 4 }
        case .waiting:
            Image(systemName: "circle.dotted")
                .foregroundStyle(.tertiary)
        case .failed:
            Image(systemName: "exclamationmark.circle.fill")
                .symbolRenderingMode(.monochrome)
                .foregroundStyle(MRColor.failure)
        }
    }
}

/// Every file's state, the count, and the report behind Copy Report.
enum DownloadFilesPresentation {
    static func count(done: Int, total: Int) -> String {
        "\(MRFormat.grouped(done)) of \(MRFormat.grouped(total)) files"
    }

    @MainActor
    static func states(for id: ModelID, in model: AppModel) -> [String: DownloadFileState] {
        guard let plan = model.downloadPlanForPresentation(id) else { return [:] }
        let controller = model.download(id)
        return states(
            plan: plan,
            saved: controller?.jobID.map { model.savedFileStates(for: $0) } ?? [:],
            activity: controller?.fileActivity ?? [:],
            state: model.state(of: id),
            report: controller?.report)
    }

    /// The job's saved record, then the last check's report, then what the
    /// transfer has said since, then the file being written now. A finished
    /// download is all done.
    static func states(
        plan: DownloadPlan, saved: [String: FileState],
        activity: [String: DownloadFileActivity], state: DownloadState,
        report: VerificationReport?
    ) -> [String: DownloadFileState] {
        if case .ready = state {
            return Dictionary(uniqueKeysWithValues: plan.files.map { ($0.path, .done) })
        }
        var result: [String: DownloadFileState] = [:]
        for file in plan.files {
            switch saved[file.path] {
            case .verified?, .fetched?:
                result[file.path] = .done
            case .partial(let bytes)?:
                result[file.path] = .downloading(
                    fraction: file.sizeBytes > 0
                        ? min(1, Double(bytes) / Double(file.sizeBytes)) : nil)
            case .failed?:
                result[file.path] = .failed
            case .pending?, nil:
                result[file.path] = .waiting
            }
        }
        if let report {
            for path in report.ok { result[path] = .done }
            for path in report.pathsToRefetch { result[path] = .failed }
        }
        for (path, event) in activity where result[path] != nil {
            switch event {
            case .done: result[path] = .done
            case .failed: result[path] = .failed
            case .downloading:
                if case .downloading = result[path] {} else { result[path] = .downloading(fraction: nil) }
            }
        }
        if case .active(let progress) = state, let path = progress.currentFilePath,
            result[path] != nil, result[path] != .done
        {
            result[path] = .downloading(
                fraction: progress.currentFileBytes > 0
                    ? min(1, Double(progress.currentFileOffset) / Double(progress.currentFileBytes))
                    : nil)
        }
        return result
    }

    /// The full plan as text: repository, revision, the index against the
    /// tree, the digest kinds, and one line per file. For a bug report.
    @MainActor
    static func report(for id: ModelID, in model: AppModel) -> String? {
        guard let plan = model.downloadPlanForPresentation(id) else { return nil }
        return report(
            name: model.entry(id)?.descriptor.displayName ?? id.rawValue, plan: plan,
            states: states(for: id, in: model))
    }

    static func report(
        name: String, plan: DownloadPlan, states: [String: DownloadFileState]
    ) -> String {
        let record = plan.reconciliation
        let sha = plan.files.filter { $0.digest.algorithm == .sha256 }.count
        let git = plan.files.filter { $0.digest.algorithm == .gitBlobSHA1 }.count
        var lines = [
            name,
            "repository \(plan.repo.repoID)",
            "revision \(plan.repo.revision)",
            "index: \(plan.index?.declaredFileCount ?? 0) files, "
                + "\(plan.index?.declaredBytes ?? 0) bytes",
            "tree payload: \(record.payloadFileCount) files, \(record.payloadBytes) bytes",
            "tree total: \(record.treeFileCount) files, \(record.treeBytes) bytes",
            "index agrees with tree: \(record.agrees)",
            "digests: sha256 \(sha), git blob sha1 \(git)",
            "",
        ]
        for file in plan.files {
            lines.append(
                [
                    file.path, "\(file.sizeBytes)",
                    "\(file.digest.algorithm.rawValue):\(file.digest.hex)",
                    (states[file.path] ?? .waiting).word,
                ].joined(separator: "\t"))
        }
        return lines.joined(separator: "\n")
    }
}

import MinirunKit
import SwiftUI

/// Where one copy of a model is, as the person knows it: the drive's name and
/// whether it is plugged in now.
struct ModelCopyPlace: Equatable {
    let name: String
    let isMounted: Bool
}

/// What the files of a model on this device allow, read from the scan.
///
/// The row, the page and the Locations list all say it the same way. The
/// copy they describe is the best one that is plugged in, and otherwise the
/// best one anywhere: complete before incomplete, checked before unchecked,
/// then larger.
enum ModelCopyState: Equatable {
    case ready
    case needsCheck
    case driveAway(drive: String)
    case incomplete

    /// Nil when the model has no copy on this device.
    static func resolve(
        _ installations: [DiscoveredArtifact], places: [String: ModelCopyPlace]
    ) -> ModelCopyState? {
        guard let copy = described(installations, places: places) else { return nil }
        let place = places[copy.locationPath]
        guard place?.isMounted == true else {
            return .driveAway(
                drive: place?.name ?? URL(fileURLWithPath: copy.locationPath).lastPathComponent)
        }
        return state(of: copy)
    }

    /// The state of one copy whose drive is plugged in.
    static func state(of copy: DiscoveredArtifact) -> ModelCopyState {
        if copy.isComplete == false { return .incomplete }
        return copy.verification == .fullyVerified ? .ready : .needsCheck
    }

    /// The copy a row or the page speaks about.
    static func described(
        _ installations: [DiscoveredArtifact], places: [String: ModelCopyPlace]
    ) -> DiscoveredArtifact? {
        let mounted = installations.filter { places[$0.locationPath]?.isMounted == true }
        return (mounted.isEmpty ? installations : mounted).max { rank($0) < rank($1) }
    }

    /// The one status word a Locations row carries, or nil when the copy is
    /// ready.
    var word: String? {
        switch self {
        case .ready: return nil
        case .needsCheck: return "Needs a file check"
        case .driveAway: return "Not connected"
        case .incomplete: return "Incomplete"
        }
    }

    private static func rank(_ copy: DiscoveredArtifact) -> (Int, Int, UInt64) {
        let complete = copy.isComplete == false ? 0 : 1
        let checked: Int
        switch copy.verification {
        case .unverified: checked = 0
        case .spotChecked: checked = 1
        case .fullyVerified: checked = 2
        }
        return (complete, checked, copy.bytesOnDisk)
    }
}

/// The line under a model's name in the Models list.
///
/// Plain secondary text, then at most one orange word group when the model
/// needs the person: "34.4 GB, needs a file check". After the size's comma
/// the words start in lower case, as every other part of the line does
/// ("64.0 GB, not supported yet"); a drive's name keeps its own. A download
/// or a check in progress replaces the line with its own words and puts a
/// ring beside the row.
struct ModelRowLine: Equatable {
    var text: String
    /// The orange part after the text, when the model needs the person.
    var attention: String?
    /// The fraction the trailing ring shows, when one is shown.
    var ring: Double?

    /// The line as one string, for VoiceOver and tests.
    var spoken: String {
        [text, attention].compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: ", ")
    }

    /// The line for one model.
    ///
    /// - `size`: what the copy measured, or the published size.
    /// - `phase`: the download as the row shows it, when there is one.
    /// - `copy`: what the scan found, when there is a copy.
    /// - `update`: the copy's update, when one was looked for.
    /// - `updateStarted`: whether the person started that update, so a failed
    ///   look for one is not a failed update.
    /// - `limit`: why this device cannot use the model, in a few words.
    static func resolve(
        size: UInt64?, phase: DownloadPhase?, copy: ModelCopyState?,
        update: ModelUpdateState? = nil, updateStarted: Bool = false, limit: String? = nil,
        device: String = DownloadWords.platformDevice
    ) -> ModelRowLine {
        let sizeText = size.map { MRFormat.size($0) } ?? ""
        if let phase {
            let line = DownloadWords.rowLine(phase, device: device)
            if line.needsPerson {
                return ModelRowLine(
                    text: sizeText,
                    attention: startsWithDriveName(phase)
                        ? line.text : afterSize(line.text, size: sizeText))
            }
            return ModelRowLine(text: line.text, ring: ring(phase))
        }
        let copyIsHere: Bool
        switch copy {
        case nil, .driveAway?: copyIsHere = false
        default: copyIsHere = true
        }
        switch update {
        case .updating(let bytes, let total)? where copyIsHere:
            return ModelRowLine(
                text: "Updating", ring: total > 0 ? min(1, Double(bytes) / Double(total)) : 0)
        case .paused? where copyIsHere:
            return ModelRowLine(text: "Update paused")
        case .verifying? where copyIsHere:
            return ModelRowLine(text: "Checking files…")
        case .unfinished? where copyIsHere:
            return ModelRowLine(
                text: sizeText, attention: afterSize("Update didn't finish", size: sizeText))
        case .failed? where copyIsHere && updateStarted:
            return ModelRowLine(
                text: sizeText, attention: afterSize("Update failed", size: sizeText))
        default:
            break
        }
        switch copy {
        case .needsCheck?:
            // The page offers the update first, and updating checks the files.
            if case .available? = update { return ModelRowLine(text: "\(sizeText), update available") }
            return ModelRowLine(
                text: sizeText, attention: afterSize("Needs a file check", size: sizeText))
        case .driveAway(let drive)?:
            return ModelRowLine(text: sizeText, attention: "\(drive) not connected")
        case .incomplete?:
            return ModelRowLine(text: sizeText, attention: afterSize("Incomplete", size: sizeText))
        case .ready?:
            if case .available? = update { return ModelRowLine(text: "\(sizeText), update available") }
        case nil:
            break
        }
        if let limit, !sizeText.isEmpty { return ModelRowLine(text: "\(sizeText), \(limit)") }
        return ModelRowLine(text: limit ?? sizeText)
    }

    /// Why a device cannot use a model, as the row says it: "needs 8 GB of
    /// memory" or "not supported yet". Nil when it can.
    static func limit(_ fitness: PlatformFitness, minimumBytes: UInt64?) -> String? {
        switch fitness.verdict {
        case .noRunner: return "not supported yet"
        case .refused:
            return minimumBytes.map { "needs \(MRFormat.size($0)) of memory" } ?? "not supported yet"
        case .runnable, .runnableWithCaveats: return nil
        }
    }

    /// Words that follow the size and its comma start in lower case; with no
    /// size they start the line and keep their capital.
    private static func afterSize(_ words: String, size: String) -> String {
        guard !size.isEmpty, let first = words.first else { return words }
        return first.lowercased() + words.dropFirst()
    }

    /// Whether the download's words begin with a drive's name, which keeps
    /// its own case: "K3NVME not connected", "K3NVME is full".
    private static func startsWithDriveName(_ phase: DownloadPhase) -> Bool {
        switch phase {
        case .interrupted(_, _, .driveDisconnected), .interrupted(_, _, .driveFull): return true
        default: return false
        }
    }

    private static func ring(_ phase: DownloadPhase) -> Double? {
        switch phase {
        case .downloading: return phase.fraction ?? 0
        case .checking(_, _, let fraction): return fraction
        default: return nil
        }
    }
}

/// The visual identity a model's publisher uses in catalog surfaces.
///
/// Known product IDs are authoritative. Repository and display-name tokens
/// extend the same treatment to newly published repositories without turning
/// an unrelated future name into one of these brands. Unknown publishers keep
/// the neutral glyph until an explicit identity is added.
enum ModelPublisherIdentity: Equatable {
    case kimi
    case deepSeek
    case miniMax
    case qwen
    case unknown

    static func resolve(
        modelID: ModelID, displayName: String, repositoryID: String?
    ) -> ModelPublisherIdentity {
        if modelID == .kimiK3 { return .kimi }
        if modelID == .deepseekV4Flash { return .deepSeek }
        if modelID == .deepseekV41Flash { return .deepSeek }
        if modelID == .minimaxH3 { return .miniMax }

        let tokens = [modelID.rawValue, displayName, repositoryID ?? ""]
            .flatMap {
                $0.lowercased().split { !$0.isLetter && !$0.isNumber }
            }
            .map(String.init)
        if tokens.contains("kimi") || tokens.contains("moonshotai") { return .kimi }
        if tokens.contains("deepseek") { return .deepSeek }
        if tokens.contains("minimax") { return .miniMax }
        if tokens.contains(where: { brandToken($0, prefix: "qwen") }) { return .qwen }
        return .unknown
    }

    var assetName: String? {
        switch self {
        case .kimi: return "PublisherKimi"
        case .deepSeek: return "PublisherDeepSeek"
        case .miniMax: return "PublisherMiniMax"
        case .qwen: return "PublisherQwen"
        case .unknown: return nil
        }
    }

    var publisherName: String? {
        switch self {
        case .kimi: return "Moonshot AI"
        case .deepSeek: return "DeepSeek"
        case .miniMax: return "MiniMax"
        case .qwen: return "Qwen"
        case .unknown: return nil
        }
    }

    private static func brandToken(_ token: String, prefix: String) -> Bool {
        guard token.hasPrefix(prefix) else { return false }
        let suffix = token.dropFirst(prefix.count)
        return suffix.isEmpty || suffix.first?.isNumber == true
    }
}

/// One publisher mark, at the size a surface asks for. A logo is never
/// recoloured to say anything about the files.
struct ModelPublisherMark: View {
    let identity: ModelPublisherIdentity
    let fallbackSystemName: String
    let fallbackColor: Color
    var size: CGFloat = 28
    /// Draws the mark in the label's colour, for a selected row: on the
    /// accent fill the publishers' blues and purples disappear.
    var isMonochrome = false

    var body: some View {
        Group {
            if let assetName = identity.assetName {
                Image(assetName)
                    .resizable()
                    .renderingMode(isMonochrome ? .template : .original)
                    .scaledToFit()
                    .foregroundStyle(.primary)
                    .padding(size * 0.07)
            } else {
                Image(systemName: fallbackSystemName)
                    .font(.system(size: size * 0.6, weight: .medium))
                    .foregroundStyle(fallbackColor)
            }
        }
        .frame(width: size, height: size)
        .accessibilityHidden(true)
    }
}

/// Its one subview at its own width and at a height rounded up to a whole
/// point, so rows stacked in a list meet on a pixel.
struct WholePointHeight: Layout {
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        guard let subview = subviews.first else { return .zero }
        let size = subview.sizeThatFits(proposal)
        return CGSize(width: size.width, height: size.height.rounded(.up))
    }

    func placeSubviews(
        in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
    ) {
        subviews.first?.place(
            at: CGPoint(x: bounds.minX, y: bounds.midY), anchor: .leading,
            proposal: ProposedViewSize(width: bounds.width, height: nil))
    }
}

/// One row of the Models list: the publisher's mark, the name, one line, and
/// a ring with the percentage while the model downloads or is checked.
struct ModelListRow: View {
    let modelID: ModelID
    let name: String
    var repositoryID: String?
    let line: ModelRowLine

    static var markSize: CGFloat {
        #if os(macOS)
            28
        #else
            40
        #endif
    }

    var body: some View {
        // Whole points: rows 70.33 points tall were placed a third of a point
        // apart under Kimi K3 in the iPhone's list, and the list's background
        // showed through as a line across the row.
        WholePointHeight {
            content
        }
    }

    private var content: some View {
        HStack(spacing: MRSpace.s3) {
            ModelPublisherMark(
                identity: .resolve(modelID: modelID, displayName: name, repositoryID: repositoryID),
                fallbackSystemName: "cube", fallbackColor: .secondary, size: Self.markSize)
            VStack(alignment: .leading, spacing: 2) {
                Text(name)
                    .mrTextStyle(.headline)
                    .lineLimit(1)
                // Each part of the line sets its own colour.
                lineText
                    .font(MRTextStyle.secondary.font)
                    .monospacedDigit()
                    .lineLimit(2)
            }
            Spacer(minLength: MRSpace.s2)
            if let ring = line.ring {
                HStack(spacing: MRSpace.s1) {
                    MRProgressRing(fraction: ring, diameter: 20, lineWidth: 2.5)
                        .tint(Color.accentColor)
                    Text("\(Int((ring * 100).rounded(.down)))%")
                        .font(MRTextStyle.footnote.font.monospacedDigit())
                        .foregroundStyle(secondaryStyle)
                }
                .accessibilityHidden(true)
            }
        }
        #if os(macOS)
            .frame(minHeight: 44 - 2 * MRSpace.s1)
        #endif
        .foregroundStyle(.primary)
        .contentShape(Rectangle())
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(name)
        .accessibilityValue(spokenValue)
    }

    private var lineText: Text {
        var text = Text(line.text).foregroundStyle(secondaryStyle)
        if let attention = line.attention {
            if !line.text.isEmpty { text = text + Text(", ").foregroundStyle(secondaryStyle) }
            text = text + Text(attention).foregroundStyle(attentionStyle)
        }
        return text
    }

    private var secondaryStyle: AnyShapeStyle { AnyShapeStyle(.secondary) }

    private var attentionStyle: AnyShapeStyle { AnyShapeStyle(MRColor.attention) }

    private var spokenValue: String {
        guard let ring = line.ring else { return line.spoken }
        return "\(line.spoken), \(Int((ring * 100).rounded(.down))) percent"
    }
}

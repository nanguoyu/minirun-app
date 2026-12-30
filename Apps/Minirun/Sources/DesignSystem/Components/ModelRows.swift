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
/// The row, the page and the Locations list all say it the same way. The row
/// and the page speak about one copy, `InstalledModels.describedCopy(of:)`.
enum ModelCopyState: Equatable {
    case ready
    case needsCheck
    case driveAway(drive: String)
    case incomplete

    /// Nil when the model has no copy on this device.
    static func resolve(
        _ copy: DiscoveredArtifact?, places: [String: ModelCopyPlace]
    ) -> ModelCopyState? {
        guard let copy else { return nil }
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
}

/// The line under a model's name in the Models list.
///
/// Plain secondary text carrying size and precision ("34.4 GB, 4-bit (oQ4e-mtp)"),
/// then at most one orange word group when the model needs the person
/// ("34.4 GB, 4-bit (oQ4e-mtp), needs a file check"). After a comma the words
/// start in lower case ("64.0 GB, not supported yet"); a drive's name keeps its
/// own. A download or a check in progress replaces the size with its own words
/// while keeping the precision tag in front ("4-bit (oQ4e-mtp), downloading,
/// about 4 hours left") so variants of the same release stay distinct, and puts
/// a ring beside the row.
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
    /// - `precisionTag`: uniform precision label shown beside the size, or nil.
    /// - `phase`: the download as the row shows it, when there is one.
    /// - `copy`: what the scan found, when there is a copy.
    /// - `update`: the copy's update, when one was looked for.
    /// - `updateStarted`: whether the person started that update, so a failed
    ///   look for one is not a failed update.
    /// - `limit`: why this device cannot use the model, in a few words.
    static func resolve(
        size: UInt64?, precisionTag: String? = nil, phase: DownloadPhase?, copy: ModelCopyState?,
        update: ModelUpdateState? = nil, updateStarted: Bool = false, limit: String? = nil,
        device: String = DownloadWords.platformDevice
    ) -> ModelRowLine {
        let sizePart = size.map { MRFormat.size($0) }
        let cleanPrecision = precisionTag.flatMap {
            let trimmed = $0.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? nil : trimmed
        }
        let prefix = [sizePart, cleanPrecision].compactMap { $0 }.joined(separator: ", ")
        if let phase {
            let line = DownloadWords.rowLine(phase, device: device)
            if line.needsPerson {
                return ModelRowLine(
                    text: prefix,
                    attention: startsWithDriveName(phase)
                        ? line.text : afterPrefix(line.text, prefix: prefix))
            }
            return ModelRowLine(
                text: withPrecision(line.text, precisionTag: cleanPrecision), ring: ring(phase))
        }
        let copyIsHere: Bool
        switch copy {
        case nil, .driveAway?: copyIsHere = false
        default: copyIsHere = true
        }
        switch update {
        case .updating(let bytes, let total)? where copyIsHere:
            return ModelRowLine(
                text: withPrecision("Updating", precisionTag: cleanPrecision),
                ring: total > 0 ? min(1, Double(bytes) / Double(total)) : 0)
        case .paused? where copyIsHere:
            return ModelRowLine(text: withPrecision("Update paused", precisionTag: cleanPrecision))
        case .verifying? where copyIsHere:
            return ModelRowLine(
                text: withPrecision("Checking files…", precisionTag: cleanPrecision))
        case .unfinished? where copyIsHere:
            return ModelRowLine(
                text: prefix, attention: afterPrefix("Update didn't finish", prefix: prefix))
        case .failed? where copyIsHere && updateStarted:
            return ModelRowLine(
                text: prefix, attention: afterPrefix("Update failed", prefix: prefix))
        default:
            break
        }
        switch copy {
        case .needsCheck?:
            // The page offers the update first, and updating checks the files.
            if case .available? = update {
                return ModelRowLine(text: join(prefix, "update available"))
            }
            return ModelRowLine(
                text: prefix, attention: afterPrefix("Needs a file check", prefix: prefix))
        case .driveAway(let drive)?:
            return ModelRowLine(text: prefix, attention: "\(drive) not connected")
        case .incomplete?:
            return ModelRowLine(
                text: prefix, attention: afterPrefix("Incomplete", prefix: prefix))
        case .ready?:
            if case .available? = update {
                return ModelRowLine(text: join(prefix, "update available"))
            }
        case nil:
            break
        }
        if let limit { return ModelRowLine(text: join(prefix, limit)) }
        return ModelRowLine(text: prefix)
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

    /// Words that follow the size or precision prefix start in lower case; with
    /// no prefix they start the line and keep their capital.
    private static func afterPrefix(_ words: String, prefix: String) -> String {
        guard !prefix.isEmpty, let first = words.first else { return words }
        return first.lowercased() + words.dropFirst()
    }

    /// Keeps the precision tag in front of active transfer or checking words so
    /// two variants of the same release stay distinct while size is replaced.
    private static func withPrecision(_ status: String, precisionTag: String?) -> String {
        guard let precisionTag else { return status }
        return "\(precisionTag), \(afterPrefix(status, prefix: precisionTag))"
    }

    private static func join(_ prefix: String, _ tail: String) -> String {
        guard !prefix.isEmpty else { return tail }
        return "\(prefix), \(tail)"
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
        if modelID == .deepseekV4Flash || modelID == .deepseekV41Flash
            || modelID == .deepseekV41Flash_GSQRCO
        {
            return .deepSeek
        }
        if modelID == .qwen4_35BA3B || modelID == .qwen4_35BA3B_oQ3e
            || modelID == .qwen4_35BA3B_GSQRCO
        {
            return .qwen
        }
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
                Text(wrappableName)
                    .mrTextStyle(.headline)
                    .lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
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
                .fixedSize()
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

    /// Permits line breaks after hyphens in long unrecognized repository slugs
    /// without altering the spoken label, while keeping short uppercase/digit
    /// acronym pairs (such as `GSQ-RCO` or `35B-A3B`) intact on one line.
    private var wrappableName: String {
        Self.wrappableName(for: name)
    }

    static func wrappableName(for name: String) -> String {
        guard name.contains("-") else { return name }
        let chars = Array(name)
        var result = ""
        result.reserveCapacity(name.count + 8)
        for index in chars.indices {
            let ch = chars[index]
            result.append(ch)
            guard ch == "-" else { continue }
            let left = tokenBefore(index, in: chars)
            let right = tokenAfter(index, in: chars)
            if !left.isEmpty, !right.isEmpty,
                !(isShortAcronymToken(left) && isShortAcronymToken(right))
            {
                result.append("\u{200B}")
            }
        }
        return result
    }

    private static func tokenBefore(_ hyphenIndex: Int, in chars: [Character]) -> String {
        var start = hyphenIndex
        while start > 0, !chars[start - 1].isWhitespace, chars[start - 1] != "-" {
            start -= 1
        }
        return String(chars[start..<hyphenIndex])
    }

    private static func tokenAfter(_ hyphenIndex: Int, in chars: [Character]) -> String {
        var end = hyphenIndex + 1
        while end < chars.count, !chars[end].isWhitespace, chars[end] != "-" {
            end += 1
        }
        return String(chars[(hyphenIndex + 1)..<end])
    }

    private static func isShortAcronymToken(_ token: String) -> Bool {
        guard !token.isEmpty, token.count <= 4 else { return false }
        var hasUppercase = false
        for ch in token {
            guard ch.isASCII else { return false }
            if ch.isUppercase {
                hasUppercase = true
            } else if !ch.isNumber {
                return false
            }
        }
        return hasUppercase
    }

    private var secondaryStyle: AnyShapeStyle { AnyShapeStyle(.secondary) }

    private var attentionStyle: AnyShapeStyle { AnyShapeStyle(MRColor.attention) }

    private var spokenValue: String {
        guard let ring = line.ring else { return line.spoken }
        return "\(line.spoken), \(Int((ring * 100).rounded(.down))) percent"
    }
}

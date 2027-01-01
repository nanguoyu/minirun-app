import MinirunKit
import SwiftUI

/// Free space as people read it: "1.40 TB available", "Full", or nothing when
/// the drive did not say. Nothing is never turned into zero: "the drive did
/// not answer" is not a drive that is full.
enum StorageCapacityPresentation {
    static func available(_ bytes: Int64?) -> String? {
        guard let bytes else { return nil }
        if bytes <= 0 { return "Full" }
        return "\(MRFormat.size(UInt64(bytes))) available"
    }

    /// The same for VoiceOver: "1.4 terabytes available".
    static func spokenAvailable(_ bytes: Int64?) -> String? {
        guard let bytes else { return nil }
        if bytes <= 0 { return "Full" }
        return "\(MRFormat.spokenSize(UInt64(bytes))) available"
    }
}

/// Whether one place can take one download, decided once from the same
/// checked verdict that enables the Download button.
enum DestinationVerdict: Equatable {
    case fits
    /// Short of room. `needed` is the download and the space kept free
    /// together: one number.
    case tooSmall(neededBytes: UInt64)
    case readOnly
    /// The drive lacks persistent file identifiers (such as exFAT or FAT32).
    case requiresAPFS
    /// Something other than this model already has the model's folder name.
    case occupied
    case unknownSpace
    case unusable

    static func resolve(_ verdict: SpaceVerdict?, folderRefusal: String?) -> DestinationVerdict? {
        if case .refused(.persistentFileIDsUnavailable)? = verdict { return .requiresAPFS }
        if folderRefusal != nil { return .occupied }
        switch verdict {
        case .none:
            return nil
        case .fits?:
            return .fits
        case .refused(.insufficientFreeSpace(let need, let headroom, _, _))?:
            let (total, overflow) = need.addingReportingOverflow(headroom)
            return .tooSmall(neededBytes: overflow ? .max : total)
        case .refused(.destinationIsReadOnlyVolume)?:
            return .readOnly
        case .refused(.persistentFileIDsUnavailable)?:
            return .requiresAPFS
        case .refused(.spaceUnknown)?, .unknown?:
            return .unknownSpace
        case .refused?:
            return .unusable
        }
    }

    var canTakeDownload: Bool { self == .fits }

    /// The one orange line under a place that cannot take the download.
    var line: String? {
        switch self {
        case .fits:
            return nil
        case .tooSmall(let needed):
            return "Not enough space. This download needs \(MRFormat.size(needed))."
        case .readOnly:
            return "This drive is read-only."
        case .requiresAPFS:
            return "This drive needs APFS format to store models."
        case .occupied:
            return "This folder already has other files under the model's name. Choose another."
        case .unknownSpace:
            return "Minirun can't read the free space here. Choose another folder."
        case .unusable:
            return "Minirun can't save to this folder. Choose another."
        }
    }
}

enum StorageVolumePresentation {
    static func systemImage(isInternal: Bool?, isSelected: Bool) -> String {
        let base = isInternal == true ? "internaldrive" : "externaldrive"
        return isSelected ? "\(base).fill" : base
    }
}

/// One place in the destination sheet's Save to list: a radio row with the
/// place's name and its available space, and one orange line when it cannot
/// take the download. Such a row cannot be selected.
struct DestinationRow: View {
    let name: String
    let availableBytes: Int64?
    let verdict: DestinationVerdict?
    let isSelected: Bool
    let select: () -> Void

    private var isSelectable: Bool { verdict?.canTakeDownload ?? true }

    var body: some View {
        Group {
            if isSelectable {
                Button(action: select) { content }
                    .buttonStyle(.plain)
                    .accessibilityLabel(name)
            } else {
                content
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(name)
        .accessibilityValue(
            [StorageCapacityPresentation.spokenAvailable(availableBytes), verdict?.line]
                .compactMap { $0 }.joined(separator: ", "))
        .accessibilityAddTraits(isSelectable ? (isSelected ? [.isSelected, .isButton] : .isButton) : [])
    }

    private var content: some View {
        VStack(alignment: .leading, spacing: MRSpace.s1) {
            HStack(alignment: .firstTextBaseline, spacing: MRSpace.s3) {
                Image(systemName: isSelected ? "largecircle.fill.circle" : "circle")
                    .foregroundStyle(
                        isSelected ? AnyShapeStyle(.tint)
                            : AnyShapeStyle(isSelectable ? .tertiary : .quaternary))
                    .imageScale(.large)
                    .accessibilityHidden(true)
                Text(name)
                    .foregroundStyle(isSelectable ? .primary : .secondary)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: MRSpace.s2)
                if let available = StorageCapacityPresentation.available(availableBytes) {
                    Text(available)
                        .mrTextStyle(.secondary)
                        .monospacedDigit()
                        .lineLimit(1)
                        .layoutPriority(1)
                }
            }
            if let line = verdict?.line {
                Text(line)
                    .font(MRTextStyle.footnote.font)
                    .foregroundStyle(MRColor.attention)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.leading, MRSpace.s6)
            }
        }
        #if os(iOS)
            .frame(maxWidth: .infinity, minHeight: MRLayout.minimumTouchTarget, alignment: .leading)
        #else
            .frame(maxWidth: .infinity, minHeight: MRLayout.macRowHeight, alignment: .leading)
        #endif
        .contentShape(Rectangle())
    }
}

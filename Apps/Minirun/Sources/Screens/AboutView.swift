import SwiftUI

#if os(macOS)
    import AppKit
#endif

/// About: the app's icon, name and version, its three links, and
/// Acknowledgements.
///
/// A page in Settings on iPhone and iPad. The Mac shows the same facts in the
/// standard About panel (`AboutPanel`), with Acknowledgements opened from the
/// Help menu.
struct AboutView: View {
    var body: some View {
        Form {
            Section {
                AboutHeader()
                    .listRowBackground(Color.clear)
                    .listRowInsets(EdgeInsets())
            }

            Section {
                AboutLinkRow(title: AboutPresentation.websiteTitle, url: AboutPresentation.websiteURL)
                AboutLinkRow(title: AboutPresentation.privacyTitle, url: AboutPresentation.privacyURL)
                AboutLinkRow(title: AboutPresentation.termsTitle, url: AboutPresentation.termsURL)
                NavigationLink(AboutPresentation.acknowledgementsTitle) {
                    AcknowledgementsView()
                }
            }
        }
        .mrGroupedForm()
        .navigationTitle(AboutPresentation.title)
        #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
        #endif
    }
}

/// The icon, the name and the version, centred.
struct AboutHeader: View {
    var body: some View {
        VStack(spacing: MRSpace.lineGap) {
            Image("MinirunLogo")
                .renderingMode(.original)
                .resizable()
                .scaledToFit()
                .frame(width: MRLayout.pageMarkSize, height: MRLayout.pageMarkSize)
                .clipShape(RoundedRectangle(cornerRadius: MRRadius.tile, style: .continuous))
                .accessibilityHidden(true)
            Text(AboutPresentation.productName)
                .font(MRTextStyle.title.font)
                .accessibilityAddTraits(.isHeader)
            Text(AboutPresentation.version())
                .font(MRTextStyle.secondary.font)
                .foregroundStyle(.secondary)
                .textSelection(.enabled)
        }
        .multilineTextAlignment(.center)
        .frame(maxWidth: .infinity)
        .padding(.vertical, MRSpace.s4)
        .accessibilityElement(children: .combine)
    }
}

/// A row that opens a page in the browser: its name and an outward arrow.
struct AboutLinkRow: View {
    let title: String
    let url: URL

    var body: some View {
        Link(destination: url) {
            HStack {
                Text(title)
                    .foregroundStyle(.primary)
                Spacer(minLength: MRSpace.labelToControl)
                Image(systemName: "arrow.up.right")
                    .imageScale(.small)
                    .foregroundStyle(.tertiary)
                    .accessibilityHidden(true)
            }
            .contentShape(Rectangle())
        }
        .accessibilityLabel(title)
    }
}

/// The licence attributions for artwork the app ships.
struct AcknowledgementsView: View {
    var body: some View {
        Form {
            MRSection(AboutPresentation.lobeIconsTitle) {
                Text(AboutPresentation.iconsNotice)
                    .fixedSize(horizontal: false, vertical: true)
                AboutLinkRow(
                    title: AboutPresentation.iconsSourceLabel,
                    url: AboutPresentation.iconsSourceURL)
            }
        }
        .mrGroupedForm()
        .navigationTitle(AboutPresentation.acknowledgementsTitle)
    }
}

#if os(macOS)
    /// The standard About panel, with the three links as its credits. The
    /// app menu's About Minirun calls `show()`.
    enum AboutPanel {
        @MainActor
        static func show() {
            NSApplication.shared.orderFrontStandardAboutPanel(options: options)
            NSApplication.shared.activate()
        }

        /// The panel draws the icon, the name and "Version {version}
        /// ({build})" from the bundle itself.
        static var options: [NSApplication.AboutPanelOptionKey: Any] {
            [.credits: credits]
        }

        static var credits: NSAttributedString {
            let paragraph = NSMutableParagraphStyle()
            paragraph.alignment = .center
            let text = NSMutableAttributedString()
            let links = [
                (AboutPresentation.websiteTitle, AboutPresentation.websiteURL),
                (AboutPresentation.privacyTitle, AboutPresentation.privacyURL),
                (AboutPresentation.termsTitle, AboutPresentation.termsURL),
            ]
            for (index, link) in links.enumerated() {
                if index > 0 { text.append(NSAttributedString(string: "\n")) }
                text.append(
                    NSAttributedString(
                        string: link.0,
                        attributes: [
                            .link: link.1,
                            .font: NSFont.systemFont(ofSize: NSFont.smallSystemFontSize),
                        ]))
            }
            text.addAttribute(
                .paragraphStyle, value: paragraph, range: NSRange(location: 0, length: text.length))
            return text
        }
    }
#endif

enum AboutPresentation {
    static let title = "About"
    static let productName = "Minirun"
    static let websiteTitle = "Website"
    static let privacyTitle = "Privacy Policy"
    static let termsTitle = "Terms of Service"
    static let acknowledgementsTitle = "Acknowledgements"
    static let websiteURL = URL(string: "https://minirun.dev")!
    static let privacyURL = URL(string: "https://minirun.dev/privacy")!
    static let termsURL = URL(string: "https://minirun.dev/terms")!

    /// "Version 0.7.1 (2026120603)", from the bundle.
    static func version(bundle: Bundle = .main) -> String {
        version(
            short: bundle.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String,
            build: bundle.object(forInfoDictionaryKey: "CFBundleVersion") as? String)
    }

    static func version(short: String?, build: String?) -> String {
        switch (short, build) {
        case (let short?, let build?): return "Version \(short) (\(build))"
        case (let short?, nil): return "Version \(short)"
        case (nil, let build?): return "Build \(build)"
        case (nil, nil): return productName
        }
    }

    static let lobeIconsTitle = "Lobe Icons"
    /// Verbatim in substance with `Assets.xcassets/LobeIconsNotice.dataset` and
    /// `THIRD_PARTY_NOTICES.md`: the marks are MIT-licensed artwork from Lobe
    /// Icons, and the trademarks in them belong to the publishers they name.
    /// A licence attribution, kept as written.
    static let iconsNotice =
        "The publisher marks beside each model come from Lobe Icons, used under the MIT "
        + "licence. Publisher names and logos remain trademarks of their owners and appear "
        + "here only to identify their models."
    static let iconsSourceLabel = "github.com/lobehub/lobe-icons"
    static let iconsSourceURL = URL(string: "https://github.com/lobehub/lobe-icons")!
}

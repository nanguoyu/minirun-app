import SwiftUI

// MARK: - Identity header

/// The top of a model page and of a new chat: the publisher's mark, the
/// model's name once, and one secondary line. Centred.
///
/// On the model page the mark is 64 points and the line is "{publisher},
/// {size}"; on a new chat it is 56 points and the line is "{memory} of
/// memory". The name is the page's only title; the navigation bar shows it
/// only after the header scrolls away.
struct MRIdentityHeader<Mark: View>: View {
    let title: String
    var subtitle: String?
    var markSize: CGFloat = MRLayout.pageMarkSize
    @ViewBuilder var mark: Mark

    init(
        _ title: String, subtitle: String? = nil, markSize: CGFloat = MRLayout.pageMarkSize,
        @ViewBuilder mark: () -> Mark
    ) {
        self.title = title
        self.subtitle = subtitle
        self.markSize = markSize
        self.mark = mark()
    }

    var body: some View {
        VStack(spacing: MRSpace.s2) {
            mark
                .frame(width: markSize, height: markSize)
                .accessibilityHidden(true)
                .padding(.bottom, MRSpace.s1)
            Text(title)
                .mrTextStyle(.title)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityAddTraits(.isHeader)
            if let subtitle {
                Text(subtitle)
                    .mrTextStyle(.secondary)
                    .multilineTextAlignment(.center)
            }
        }
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .combine)
    }
}

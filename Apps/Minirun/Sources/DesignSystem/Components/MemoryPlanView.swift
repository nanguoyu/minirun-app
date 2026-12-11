import SwiftUI

// MARK: - Memory plan

/// One part of what a chat's memory is spent on.
struct MemoryPlanPart: Equatable, Identifiable {
    enum Kind: CaseIterable, Sendable {
        case workingMemory, readAhead, layers, experts, free
    }

    let kind: Kind
    let bytes: UInt64

    var id: Kind { kind }

    var name: String {
        switch kind {
        case .workingMemory: return "Working memory"
        case .readAhead: return "Read ahead"
        case .layers: return "Layers"
        case .experts: return "Experts"
        case .free: return "Free"
        }
    }

    /// Instruments' series colours: blue for layers, green for experts.
    /// Working memory is neutral, read ahead is layers on their way in, and
    /// free is the empty track.
    var color: Color {
        switch kind {
        case .workingMemory: return Color.gray
        case .readAhead: return MRColor.seriesLayers.opacity(0.45)
        case .layers: return MRColor.seriesLayers
        case .experts: return MRColor.seriesExperts
        case .free: return MRColor.track
        }
    }
}

/// The words and parts of Instruments' Memory plan, from a `BudgetPlan`.
///
/// Instruments may name the engine's units (layers, experts, the output
/// head), because its reader asked for them.
enum MemoryPlanText {
    static let title = "Memory plan"
    static let nextStep = "Next step"
    static let expertsKept = "Experts kept"
    static let limitedByGPU = "Limited by this device's GPU"

    /// The parts the model reports, in the order the limit is spent. A part
    /// of zero bytes is left out.
    static func parts(_ plan: BudgetPlan) -> [MemoryPlanPart] {
        guard plan.isRunnable else { return [] }
        return [
            MemoryPlanPart(kind: .workingMemory, bytes: plan.floorBytes),
            MemoryPlanPart(kind: .readAhead, bytes: plan.stagedBytes),
            MemoryPlanPart(kind: .layers, bytes: plan.pinnedBytes),
            MemoryPlanPart(kind: .experts, bytes: plan.hotSetBytes),
            MemoryPlanPart(kind: .free, bytes: plan.freeBytes),
        ].filter { $0.bytes > 0 }
    }

    /// "31%": a part's share of the limit.
    static func share(_ part: MemoryPlanPart, of plan: BudgetPlan) -> String {
        guard plan.budgetBytes > 0 else { return "0%" }
        return percent(Double(part.bytes) / Double(plan.budgetBytes))
    }

    /// "31%", and "< 1%" for a share that rounds to nothing, so the share
    /// column stays one short line.
    static func percent(_ share: Double) -> String {
        let percent = Int((share * 100).rounded())
        return share > 0 && percent == 0 ? "< 1%" : "\(percent)%"
    }

    /// "566 MB", and "< 1 MB" for a part under a megabyte, so the size
    /// column stays one short line.
    static func size(_ bytes: UInt64) -> String {
        bytes > 0 && bytes < 1_000_000 ? "< 1 MB" : MRFormat.size(bytes)
    }

    /// "1.25 GB more keeps layer 12": what the next increase keeps, from the
    /// plan's own next boundary. Nil when nothing more fits.
    static func nextStep(_ plan: BudgetPlan) -> String? {
        guard plan.isRunnable else { return nil }
        return plan.nextPinSentence
    }

    /// Whether the device's GPU, and not the limit, is what keeps Balanced
    /// from holding every expert.
    static func expertsLimitedByGPU(_ plan: BudgetPlan) -> Bool {
        plan.balancedFullResidencyLimit != nil
    }

    static func spoken(_ plan: BudgetPlan) -> String {
        parts(plan)
            .map {
                "\($0.name) \(MRFormat.spokenSize($0.bytes)), "
                    + share($0, of: plan).replacingOccurrences(of: "< 1%", with: "less than 1%")
            }
            .joined(separator: "; ")
    }
}

/// Instruments' Memory plan: a bar of what the limit is spent on, one line
/// per part with its size and share, and what the next increase would keep.
///
/// The bar is drawn against the chat's limit, not the device, so each part
/// is wide enough to read. Put it in a list section; it is one row.
struct MemoryPlanView: View {
    let plan: BudgetPlan

    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        let parts = MemoryPlanText.parts(plan)
        VStack(alignment: .leading, spacing: MRSpace.s2) {
            if !parts.isEmpty {
                bar(parts)
                MemoryPlanParts(plan: plan)
            }
            if let next = MemoryPlanText.nextStep(plan) {
                note(MemoryPlanText.nextStep, next)
            }
            if MemoryPlanText.expertsLimitedByGPU(plan) {
                note(MemoryPlanText.expertsKept, MemoryPlanText.limitedByGPU)
            }
        }
    }

    /// A label over a sentence, in the legend's type.
    private func note(_ label: String, _ text: String) -> some View {
        VStack(alignment: .leading, spacing: MRSpace.s0) {
            Text(label)
            Text(text)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .font(MRTextStyle.footnote.font)
        .padding(.top, MRSpace.s1)
        .accessibilityElement(children: .combine)
    }

    private func bar(_ parts: [MemoryPlanPart]) -> some View {
        GeometryReader { geometry in
            HStack(spacing: 1) {
                ForEach(parts) { part in
                    Rectangle()
                        .fill(part.color)
                        .frame(
                            width: max(
                                1,
                                geometry.size.width * CGFloat(part.bytes)
                                    / CGFloat(max(1, plan.budgetBytes))))
                }
            }
        }
        .frame(height: 12)
        .clipShape(Capsule())
        .overlay {
            if contrast == .increased {
                Capsule().strokeBorder(MRColor.separator, lineWidth: 1)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(MemoryPlanText.title)
        .accessibilityValue(MemoryPlanText.spoken(plan))
    }
}

/// The plan's legend: one line per part, its name, size and share, the two
/// figures right-aligned in their columns, as tight as Time's legend.
struct MemoryPlanParts: View {
    let plan: BudgetPlan

    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        Grid(alignment: .leading, horizontalSpacing: MRSpace.s2, verticalSpacing: MRSpace.s1) {
            ForEach(MemoryPlanText.parts(plan)) { part in
                GridRow(alignment: .firstTextBaseline) {
                    Circle()
                        .fill(part.color)
                        .overlay {
                            if part.kind == .free || contrast == .increased {
                                Circle().strokeBorder(MRColor.separator)
                            }
                        }
                        .frame(width: 8, height: 8)
                        .accessibilityHidden(true)
                    Text(part.name)
                        .foregroundStyle(.primary)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    Text(MemoryPlanText.size(part.bytes))
                        .monospacedDigit()
                        .lineLimit(1)
                        .fixedSize()
                        .gridColumnAlignment(.trailing)
                    Text(MemoryPlanText.share(part, of: plan))
                        .monospacedDigit()
                        .lineLimit(1)
                        .fixedSize()
                        .gridColumnAlignment(.trailing)
                }
            }
        }
        .font(MRTextStyle.footnote.font)
        .foregroundStyle(.secondary)
    }
}

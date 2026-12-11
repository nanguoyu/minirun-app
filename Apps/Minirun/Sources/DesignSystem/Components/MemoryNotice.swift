import SwiftUI

/// A chat's memory out of range: under the model's minimum, or over what the
/// device offers now. One line and one button, "Use {x}", which is always a
/// person's tap: the app never changes a saved value by itself. A device that
/// cannot run the model at any value gets one line and no button.
///
/// Under the dial the model is the subject ("This model needs at least
/// 3.41 GB."); above the composer the chat is ("This chat needs at least
/// 3.41 GB of memory."). The words are the plan's (`BudgetRefusal`).
struct MemoryNotice: View {
    enum Placement: Equatable, Sendable {
        /// Under the dial's presets, or in its place.
        case dial
        /// Above the composer, where it blocks sending.
        case chat
    }

    let plan: BudgetPlan
    var placement: Placement
    var onUse: ((UInt64) -> Void)?

    init(plan: BudgetPlan, placement: Placement = .chat, onUse: ((UInt64) -> Void)? = nil) {
        self.plan = plan
        self.placement = placement
        self.onUse = onUse
    }

    var body: some View {
        if let notice = Self.notice(for: plan, placement: placement, device: MemoryDialText.deviceName) {
            MRNotice(
                notice.text,
                action: action(notice.action),
                details: notice.details)
                .accessibilityIdentifier("memory-notice")
        }
    }

    private func action(_ action: UserNotice.Action?) -> MRNotice.Action? {
        guard case .useMemory(let bytes) = action, let onUse else { return nil }
        return MRNotice.Action(action?.title ?? MemoryDialText.use(bytes)) { onUse(bytes) }
    }

    /// The notice for a plan, or nil when its memory is in range.
    static func notice(for plan: BudgetPlan, placement: Placement, device: String) -> UserNotice? {
        if plan.deviceCannotHostModel {
            return .cannotRunHere(
                model: plan.modelName, minimum: plan.profile.refusalThresholdBytes,
                available: plan.deviceCeilingBytes, device: device)
        }
        guard let refusal = plan.refusal else { return nil }
        return placement == .dial
            ? refusal.dialNotice(device: device) : refusal.chatNotice(device: device)
    }
}

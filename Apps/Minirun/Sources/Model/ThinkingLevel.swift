import Foundation
import MinirunKit

/// One level of thinking a chat may choose, as its model's runtime declares
/// it (``RunnerCapabilities/thinkingLevels``). The App names no model here:
/// a model whose runtime declares no levels does not think, and its chats
/// show no control.
struct ThinkingLevel: Hashable, Sendable, Identifiable {
    /// The encoder's own name for the level ("off", "low", "high", "xhigh").
    let rawValue: String
    /// False for the runtime's first level, the one that answers at once.
    let thinks: Bool

    var id: String { rawValue }

    /// The level's name in the menu, on the control and to VoiceOver.
    var title: String {
        switch rawValue {
        case "off": "Off"
        case "low": "Low"
        case "medium": "Medium"
        case "high": "High"
        case "xhigh": "Extra High"
        default: rawValue.prefix(1).uppercased() + rawValue.dropFirst()
        }
    }

    /// The levels `names` declares, in its order, the first not thinking.
    static func levels(_ names: [String]) -> [ThinkingLevel] {
        names.enumerated().map { ThinkingLevel(rawValue: $1, thinks: $0 > 0) }
    }
}

extension AppModel {
    /// The levels a chat of `model` may choose: what its runtime declares.
    /// Empty when the model does not think.
    func thinkingLevels(for model: ModelID) -> [ThinkingLevel] {
        ThinkingLevel.levels(capabilities(for: model)?.thinkingLevels ?? [])
    }

    /// The level the chat's next reply is encoded with: the one it stored
    /// when its model offers that, else the level that answers at once. A
    /// chat stored before the control existed has none, or the switch's
    /// value, and opens at the level that value encodes. Nil when the model
    /// does not think.
    func thinkingLevel(in conversation: Conversation) -> ThinkingLevel? {
        let levels = thinkingLevels(for: conversation.settings.model)
        return levels.first { $0.rawValue == conversation.settings.reasoningEffort }
            ?? levels.first
    }

    /// Chooses the level of the chat's next reply, and of the next new chat of
    /// its model. Refused while a reply in that chat is being written, and for
    /// a level its model does not declare.
    @discardableResult
    func setThinkingLevel(_ level: ThinkingLevel, in id: UUID) -> Bool {
        guard let conversation = conversation(id), !isRunning(id),
            thinkingLevels(for: conversation.settings.model).contains(level)
        else { return false }
        update(id) { $0.settings.reasoningEffort = level.rawValue }
        var chosen = defaults.thinkingLevels ?? [:]
        chosen[conversation.settings.model.rawValue] = level.rawValue
        defaults.thinkingLevels = chosen
        return true
    }
}

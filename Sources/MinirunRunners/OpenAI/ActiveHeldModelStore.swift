import Darwin
import Foundation
import MLX
import ModelAdapters

/// Which model/surface currently holds warm weights and KV state in this process.
public enum ActiveHeldModelKind: String, Sendable, Equatable {
    case none
    case qwen4App
    case qwen4OpenAI
    case qwen4GGML
    case deepseekV41OpenAI
    case deepseekV41GGML
}

/// Process-wide coordinator enforcing strictly one held model across both interactive
/// App chats (`Qwen4HeldConversations`) and local OpenAI API sessions (Qwen4 and DeepSeek V4.1).
///
/// Switching models or switching between App chat and the OpenAI API releases the prior
/// held model and calls `MLX.Memory.clearCache()` BEFORE the next model opens or measures
/// its entry memory footprint (`DECISIONS.md` entry 1).
public enum ActiveHeldModelStore {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var qwen4OpenAI: Qwen4OpenAIHeldState?
    nonisolated(unsafe) private static var deepseekV41OpenAI: DeepSeekV41HeldSession?

    public static var activeKind: ActiveHeldModelKind {
        let openAIKind: ActiveHeldModelKind? = lock.withLock {
            if qwen4OpenAI != nil { return .qwen4OpenAI }
            if deepseekV41OpenAI != nil { return .deepseekV41OpenAI }
            return nil
        }
        if let openAIKind { return openAIKind }
        if Qwen4HeldConversations.heldConversationID != nil {
            return .qwen4App
        }
        if Qwen4GGMLHeldSessions.heldConversationID != nil {
            return .qwen4GGML
        }
        if DeepSeekV41GGMLHeldSessions.heldConversationID != nil {
            return .deepseekV41GGML
        }
        return .none
    }

    /// Drop every held model across App, GGML, and OpenAI API surfaces and clear MLX's buffer cache.
    /// Intended for clean server shutdown, model switches, and memory-pressure callbacks.
    public static func releaseAll() {
        Qwen4GGMLHeldSessions.releaseGGMLOnly()
        DeepSeekV41GGMLHeldSessions.releaseGGMLOnly()
        releaseNonGGMLHeldModels()
    }

    /// Drop every held model surface other than `kept` without recursing back into the caller's
    /// GGML held store.
    static func releaseOtherHeldModels(except kept: ActiveHeldModelKind) {
        if kept != .qwen4GGML {
            Qwen4GGMLHeldSessions.releaseGGMLOnly()
        }
        if kept != .deepseekV41GGML {
            DeepSeekV41GGMLHeldSessions.releaseGGMLOnly()
        }
        if kept != .qwen4App && kept != .qwen4OpenAI && kept != .deepseekV41OpenAI {
            releaseNonGGMLHeldModels()
        }
    }

    /// Drop every non-GGML held model (App v1/v2 Qwen4 and OpenAI Qwen4/V4.1) and clear MLX's
    /// buffer cache without recursing back into GGML held stores.
    static func releaseNonGGMLHeldModels() {
        let droppedOpenAI = releaseOpenAIHeldModelsInternal()
        Qwen4HeldConversations.releaseAppOnly()
        if droppedOpenAI {
            MLX.Memory.clearCache()
            _ = malloc_zone_pressure_relief(nil, 0)
        }
    }

    /// Called by `Qwen4HeldConversations` when an App chat takes or holds a conversation,
    /// guaranteeing no OpenAI or GGML held model remains resident alongside an App chat.
    static func releaseOpenAIHeldModels() {
        Qwen4GGMLHeldSessions.releaseGGMLOnly()
        DeepSeekV41GGMLHeldSessions.releaseGGMLOnly()
        if releaseOpenAIHeldModelsInternal() {
            MLX.Memory.clearCache()
            _ = malloc_zone_pressure_relief(nil, 0)
        }
    }

    /// Take the held Qwen4 OpenAI session if it matches `(artifactKey, declaredBudgetBytes, kvQuantMode)`.
    /// Any other held model (App Qwen4, V4.1, or mismatched Qwen4) is released + `MLX.Memory.clearCache()`
    /// before returning.
    static func takeQwen4OpenAI(
        artifactKey: String,
        declaredBudgetBytes: UInt64,
        kvQuantMode: Qwen4KVQuantMode
    ) -> Qwen4OpenAIHeldState? {
        Qwen4HeldConversations.releaseAppOnly()
        Qwen4GGMLHeldSessions.releaseGGMLOnly()
        DeepSeekV41GGMLHeldSessions.releaseGGMLOnly()
        let (candidate, droppedV41): (Qwen4OpenAIHeldState?, DeepSeekV41HeldSession?) =
            lock.withLock {
                let q = qwen4OpenAI
                qwen4OpenAI = nil
                let v = deepseekV41OpenAI
                deepseekV41OpenAI = nil
                return (q, v)
            }
        var releasedAnything = false
        if let droppedV41 {
            droppedV41.release()
            releasedAnything = true
        }
        if let candidate {
            if candidate.artifactKey == artifactKey,
                candidate.declaredBudgetBytes == declaredBudgetBytes,
                candidate.kvQuantMode == kvQuantMode
            {
                if releasedAnything {
                    MLX.Memory.clearCache()
                }
                return candidate
            }
            candidate.systemCheckpoint = nil
            _ = consume candidate
            releasedAnything = true
        }
        if releasedAnything {
            MLX.Memory.clearCache()
            _ = malloc_zone_pressure_relief(nil, 0)
        }
        return nil
    }

    /// Park the active Qwen4 OpenAI session for subsequent turns, dropping any other held model.
    static func holdQwen4OpenAI(_ state: Qwen4OpenAIHeldState) {
        Qwen4HeldConversations.releaseAppOnly()
        Qwen4GGMLHeldSessions.releaseGGMLOnly()
        DeepSeekV41GGMLHeldSessions.releaseGGMLOnly()
        let (oldQwen, oldV41): (Qwen4OpenAIHeldState?, DeepSeekV41HeldSession?) = lock.withLock {
            let q = qwen4OpenAI
            let v = deepseekV41OpenAI
            qwen4OpenAI = state
            deepseekV41OpenAI = nil
            return (q, v)
        }
        var releasedAnything = false
        if let oldV41 {
            oldV41.release()
            releasedAnything = true
        }
        if let oldQwen, oldQwen !== state {
            oldQwen.systemCheckpoint = nil
            _ = consume oldQwen
            releasedAnything = true
        }
        if releasedAnything {
            MLX.Memory.clearCache()
        }
    }

    /// Take the held DeepSeek V4.1 OpenAI session if it matches `(artifactKey, declaredBudgetBytes)`.
    /// Any other held model (App Qwen4, OpenAI Qwen4, or mismatched V4.1) is released +
    /// `MLX.Memory.clearCache()` before returning.
    static func takeDeepSeekV41OpenAI(
        artifactKey: String,
        declaredBudgetBytes: UInt64
    ) -> DeepSeekV41HeldSession? {
        Qwen4HeldConversations.releaseAppOnly()
        Qwen4GGMLHeldSessions.releaseGGMLOnly()
        DeepSeekV41GGMLHeldSessions.releaseGGMLOnly()
        let (droppedQwen, candidate): (Qwen4OpenAIHeldState?, DeepSeekV41HeldSession?) =
            lock.withLock {
                let q = qwen4OpenAI
                qwen4OpenAI = nil
                let v = deepseekV41OpenAI
                deepseekV41OpenAI = nil
                return (q, v)
            }
        var releasedAnything = false
        if let droppedQwen {
            droppedQwen.systemCheckpoint = nil
            _ = consume droppedQwen
            releasedAnything = true
        }
        if let candidate {
            if candidate.artifactKey == artifactKey,
                candidate.declaredBudgetBytes == declaredBudgetBytes
            {
                if releasedAnything {
                    MLX.Memory.clearCache()
                }
                return candidate
            }
            candidate.release()
            releasedAnything = true
        }
        if releasedAnything {
            MLX.Memory.clearCache()
            _ = malloc_zone_pressure_relief(nil, 0)
        }
        return nil
    }

    /// Park the active DeepSeek V4.1 OpenAI session for subsequent turns, dropping any other held model.
    static func holdDeepSeekV41OpenAI(_ session: DeepSeekV41HeldSession) {
        Qwen4HeldConversations.releaseAppOnly()
        Qwen4GGMLHeldSessions.releaseGGMLOnly()
        DeepSeekV41GGMLHeldSessions.releaseGGMLOnly()
        let (oldQwen, oldV41): (Qwen4OpenAIHeldState?, DeepSeekV41HeldSession?) = lock.withLock {
            let q = qwen4OpenAI
            let v = deepseekV41OpenAI
            qwen4OpenAI = nil
            deepseekV41OpenAI = session
            return (q, v)
        }
        var releasedAnything = false
        if let oldQwen {
            oldQwen.systemCheckpoint = nil
            _ = consume oldQwen
            releasedAnything = true
        }
        if let oldV41, oldV41 !== session {
            oldV41.release()
            releasedAnything = true
        }
        if releasedAnything {
            MLX.Memory.clearCache()
        }
    }

    @discardableResult
    private static func releaseOpenAIHeldModelsInternal() -> Bool {
        let (oldQwen, oldV41): (Qwen4OpenAIHeldState?, DeepSeekV41HeldSession?) = lock.withLock {
            let q = qwen4OpenAI
            let v = deepseekV41OpenAI
            qwen4OpenAI = nil
            deepseekV41OpenAI = nil
            return (q, v)
        }
        var dropped = false
        if let oldQwen {
            oldQwen.systemCheckpoint = nil
            _ = consume oldQwen
            dropped = true
        }
        if let oldV41 {
            oldV41.release()
            dropped = true
        }
        return dropped
    }
}

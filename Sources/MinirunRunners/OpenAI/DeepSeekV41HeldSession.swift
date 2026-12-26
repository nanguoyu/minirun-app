import Darwin
import Foundation
import MLX
import MinirunKit
import ModelAdapters

/// In-memory held DeepSeek V4.1 session mirroring `Qwen4HeldConversations`:
/// keeps the warm `DeepSeekV41Model`, `DeepSeekV41ModelArtifact` (pinned blocks + SLRU slabs),
/// and live `DeepSeekV41GenerationState` across stateless OpenAI requests.
///
/// - On strict token-ID prefix match (`DeepSeekV41Model.sessionPath`), extends ONLY
///   `promptIDs[L...]` in-place reusing live KV & stepped `DeepSeekV41NativeChain.Caches`,
///   reporting `cachedTokens = L`.
/// - On prefix miss: calls `state.release()` + `model.nativeChain?.releaseCaches()` +
///   `MLX.Memory.clearCache()` (zero double-KV residency), keeps the warm `model` + pinned
///   blocks + SLRU slabs alive, and prefills from position 0 (`cachedTokens = 0`).
public final class DeepSeekV41HeldSession {
    /// Turn-scoped, lock-protected check closure installed into
    /// `DeepSeekV41ModelArtifact.cancellationCheck` so every turn binds its own
    /// cancellation latch and budget sentry without Turn 1 ever poisoning Turn 2+.
    public final class TurnCheckBox: @unchecked Sendable {
        private let lock = NSLock()
        private var activeCheck: (() throws -> Void)?

        public init() {}

        public func set(_ check: (() throws -> Void)?) {
            lock.withLock { activeCheck = check }
        }

        public func check() throws {
            let current = lock.withLock { activeCheck }
            try current?()
        }
    }

    public struct TurnResult: Sendable, Equatable {
        public let generatedTokenIDs: [Int]
        public let finishReason: String
        public let promptTokens: Int
        public let cachedTokens: Int
        public let completionTokens: Int
        public let sessionPath: DeepSeekV41SessionPath
        public let reusedWarmModel: Bool

        public init(
            generatedTokenIDs: [Int],
            finishReason: String,
            promptTokens: Int,
            cachedTokens: Int,
            completionTokens: Int,
            sessionPath: DeepSeekV41SessionPath,
            reusedWarmModel: Bool
        ) {
            self.generatedTokenIDs = generatedTokenIDs
            self.finishReason = finishReason
            self.promptTokens = promptTokens
            self.cachedTokens = cachedTokens
            self.completionTokens = completionTokens
            self.sessionPath = sessionPath
            self.reusedWarmModel = reusedWarmModel
        }
    }

    public let artifactKey: String
    public let declaredBudgetBytes: UInt64
    public let model: DeepSeekV41Model
    let artifact: DeepSeekV41ModelArtifact?
    var authority: ArtifactRuntimeAuthority?
    public let vocabulary: DeepSeekV4Vocabulary?
    public let eosTokenIDs: Set<Int>
    public let entryFootprintBytes: UInt64
    public let preAttnStageTopK: Int
    public let artifactCheckBox: TurnCheckBox
    public private(set) var state: DeepSeekV41GenerationState?
    /// Last generated token ID (not yet consumed by `state`), matching ADR 0023 semantics.
    public private(set) var pendingTokenID: Int?
    public private(set) var completedTurnCount: Int = 0
    public private(set) var isReleased: Bool = false

    public init(
        artifactKey: String,
        declaredBudgetBytes: UInt64,
        model: DeepSeekV41Model,
        artifact: DeepSeekV41ModelArtifact? = nil,
        authority: ArtifactRuntimeAuthority? = nil,
        vocabulary: DeepSeekV4Vocabulary? = nil,
        eosTokenIDs: Set<Int>,
        entryFootprintBytes: UInt64 = 0,
        preAttnStageTopK: Int = DeepSeekV41NativeChain.defaultPreAttnStageTopK,
        artifactCheckBox: TurnCheckBox = TurnCheckBox()
    ) {
        self.artifactKey = artifactKey
        self.declaredBudgetBytes = declaredBudgetBytes
        self.model = model
        self.artifact = artifact
        self.authority = authority
        self.vocabulary = vocabulary
        self.eosTokenIDs = eosTokenIDs
        self.entryFootprintBytes = entryFootprintBytes
        self.preAttnStageTopK = preAttnStageTopK
        self.artifactCheckBox = artifactCheckBox
    }

    /// Execute one stateless chat turn over the warm V4.1 model.
    ///
    /// - Parameters:
    ///   - promptIDs: Full encoded prompt token IDs for this request.
    ///   - maxNewTokens: Maximum tokens to generate (`>= 1`).
    ///   - passTokens: Maximum prefill/extend pass width; `nil` runs each block in one pass.
    ///   - sampling: Greedy (`temperature == 0`, 0 bit diffs) or seeded `top_p` sampler.
    ///   - cancellationCheck: Invoked at every block/step boundary; throwing stops early.
    ///   - onToken: Invoked synchronously for each generated token ID in order.
    public func runTurn(
        promptIDs: [Int],
        maxNewTokens: Int,
        passTokens: Int? = nil,
        sampling: SamplingParameters = .greedy,
        cancellationCheck: @escaping () throws -> Void = {},
        onToken: (_ index: Int, _ tokenID: Int) -> Void = { _, _ in }
    ) throws -> TurnResult {
        guard !isReleased else {
            throw RunError.artifactNotReady("the held V4.1 session was already released")
        }
        guard !promptIDs.isEmpty else {
            throw DeepSeekV41Error.configuration("a turn needs at least one prompt token")
        }
        guard maxNewTokens >= 1 else {
            throw DeepSeekV41Error.configuration(
                "a turn generates at least one token, not \(maxNewTokens)")
        }
        let decodePositionLimit = promptIDs.count + maxNewTokens - 1
        guard decodePositionLimit <= model.positionCount else {
            throw RunError.promptNotSupported(
                reason: "this conversation would reach \(decodePositionLimit) positions; "
                    + "DeepSeek V4.1 holds \(model.positionCount)")
        }

        // Bind this turn's check closure into the artifact's per-block / per-operand
        // hook so Turn 1 cancellation never poisons Turn 2+ and every read sees this
        // turn's cancellation latch and budget sentry.
        artifactCheckBox.set(cancellationCheck)
        defer { artifactCheckBox.set(nil) }

        let reusedWarmModel = completedTurnCount > 0
        let path = DeepSeekV41Model.sessionPath(consumed: state?.tokenIDs, prompt: promptIDs)

        // Take ownership of `state` so any mid-prefill failure never leaves a corrupt state behind.
        var offeredState = state
        state = nil
        pendingTokenID = nil

        let cachedTokens: Int
        let firstBlockTokens: Int
        let laterTurnBlocks: [Range<Int>]
        switch path {
        case .continued(let reused, _):
            cachedTokens = reused
            firstBlockTokens = offeredState?.firstBlockTokens ?? reused
            laterTurnBlocks = [reused..<promptIDs.count]
        case .fullPrefill:
            cachedTokens = 0
            // Release old KV + native chain caches strictly BEFORE fresh prefill (zero double-KV).
            offeredState?.release()
            offeredState = nil
            model.nativeChain?.releaseCaches()
            MLX.Memory.clearCache()
            firstBlockTokens = promptIDs.count
            laterTurnBlocks = []
        }

        let prefillResult = try model.prefill(
            tokenIDs: promptIDs,
            firstBlockTokens: firstBlockTokens,
            continuing: offeredState,
            decodePositionLimit: decodePositionLimit,
            passTokens: passTokens,
            laterTurns: .block,
            laterTurnBlocks: laterTurnBlocks,
            cancellationCheck: cancellationCheck)

        var liveState = prefillResult.state
        var currentStep = prefillResult.step
        var sampler = HostTokenSampler(parameters: sampling)
        var generated: [Int] = []
        generated.reserveCapacity(min(maxNewTokens, 256))
        var finishReason = "length"

        do {
            while true {
                let tokenID = sampler.sample(
                    logits: currentStep.logitsProvider(),
                    greedyTokenID: currentStep.greedyTokenID)
                generated.append(tokenID)
                onToken(generated.count - 1, tokenID)

                if eosTokenIDs.contains(tokenID) {
                    finishReason = "stop"
                    break
                }
                if generated.count >= maxNewTokens {
                    finishReason = "length"
                    break
                }
                do {
                    try cancellationCheck()
                } catch {
                    // Cancelled cleanly between decode steps: preserve valid KV state
                    // at last completed position (with `tokenID` as pending).
                    state = liveState
                    pendingTokenID = tokenID
                    completedTurnCount += 1
                    throw error
                }
                currentStep = try model.decode(
                    tokenID: tokenID,
                    state: &liveState,
                    cancellationCheck: cancellationCheck)
            }
        } catch {
            if state == nil {
                // Error occurred inside `model.decode` leaving state partial: drop state, keep warm model.
                liveState.release()
                model.nativeChain?.releaseCaches()
                MLX.Memory.clearCache()
            }
            throw error
        }

        state = liveState
        pendingTokenID = generated.last
        completedTurnCount += 1

        return TurnResult(
            generatedTokenIDs: generated,
            finishReason: finishReason,
            promptTokens: promptIDs.count,
            cachedTokens: cachedTokens,
            completionTokens: generated.count,
            sessionPath: path,
            reusedWarmModel: reusedWarmModel)
    }

    /// Release all KV state, native chain buffers, artifact handles, and authority bindings.
    public func release() {
        guard !isReleased else { return }
        isReleased = true
        artifactCheckBox.set(nil)
        state?.release()
        state = nil
        pendingTokenID = nil
        model.nativeChain?.releaseCaches()
        model.nativeChain = nil
        artifact?.release()
        authority = nil
        MLX.Memory.clearCache()
        _ = malloc_zone_pressure_relief(nil, 0)
    }
}

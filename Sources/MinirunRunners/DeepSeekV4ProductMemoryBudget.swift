import Foundation
import ModelAdapters

/// Product memory policy for the DeepSeek V4 chat runtime.
///
/// The original adopting-buffer path reached 3,865,535,104 bytes at a
/// 512-token prompt. After the product switched to eager expert copies,
/// released pager leases before compute, and reclaimed evaluated transient
/// storage, the same real-artifact arm observed a 1,446,793,408-byte process
/// footprint and a 1,547,716,524-byte MLX peak. The 1.8 GB transient envelope
/// rounds above the larger observation. Exact request-derived generation
/// state, the admitted routed-expert pool and any explicit MLX cache are then
/// added again rather than being hidden inside it. This deliberate overlap
/// makes a future compatible artifact with larger state or pool geometry raise
/// the floor before acceptance.
public struct DeepSeekV4ProductMemoryPlan: Codable, Equatable, Sendable {
    public let declaredBudgetBytes: UInt64
    public let transientExecutionBytes: UInt64
    /// Transient memory that grows with the request past the one the
    /// envelope above was measured at (``DeepSeekV4LengthTransient``). Zero
    /// for a prompt of at most 512 ids and at most 575 positions.
    public let lengthTransientBytes: UInt64
    /// The unmeasured upper bound on the prefill's per-token attention
    /// products past a 512-id prompt
    /// (``DeepSeekV4LengthTransient/unmeasuredPrefillAttentionBoundBytes(config:promptTokenCount:)``):
    /// every prompt token's two `[heads, rows, headDim]` float32 products live
    /// at once. Recorded so a run states it; **not** a term of the budget
    /// identity and never a reason to refuse. The run's layer-boundary budget
    /// check stops a real overrun.
    public let unmeasuredPrefillAttentionBoundBytes: UInt64
    public let retainedStateBytes: UInt64
    public let replacementLayerStateBytes: UInt64
    public let expertPoolBytes: UInt64
    public let mlxCacheBytes: UInt64

    /// Deterministic layer weights the memory dial holds resident for the run.
    ///
    /// **Zero at the product scale**, which is what the 2 GB floor is defined
    /// against and what a chat that never touched the dial carries. Only a
    /// `.stated` run pins, and it pins from its own declared headroom: this
    /// term is exactly the residency ``DeepSeekV4MemoryDial`` planned, so a
    /// budget that cannot fund the pins is refused at acceptance by the same
    /// `isAdmitted` gate as any other term rather than being quietly trimmed.
    public let pinnedDeterministicBytes: UInt64
    public let productFloorPaddingBytes: UInt64
    public let requiredBudgetBytes: UInt64
    public let headroomBytes: UInt64

    public var isAdmitted: Bool { declaredBudgetBytes >= requiredBudgetBytes }

    /// What the declared budget lacks for this request; zero when admitted.
    public var shortfallBytes: UInt64 {
        requiredBudgetBytes > declaredBudgetBytes ? requiredBudgetBytes - declaredBudgetBytes : 0
    }

    public init(
        declaredBudgetBytes: UInt64, transientExecutionBytes: UInt64,
        lengthTransientBytes: UInt64 = 0, unmeasuredPrefillAttentionBoundBytes: UInt64 = 0,
        retainedStateBytes: UInt64,
        replacementLayerStateBytes: UInt64, expertPoolBytes: UInt64, mlxCacheBytes: UInt64,
        pinnedDeterministicBytes: UInt64, productFloorPaddingBytes: UInt64,
        requiredBudgetBytes: UInt64, headroomBytes: UInt64
    ) {
        self.declaredBudgetBytes = declaredBudgetBytes
        self.transientExecutionBytes = transientExecutionBytes
        self.lengthTransientBytes = lengthTransientBytes
        self.unmeasuredPrefillAttentionBoundBytes = unmeasuredPrefillAttentionBoundBytes
        self.retainedStateBytes = retainedStateBytes
        self.replacementLayerStateBytes = replacementLayerStateBytes
        self.expertPoolBytes = expertPoolBytes
        self.mlxCacheBytes = mlxCacheBytes
        self.pinnedDeterministicBytes = pinnedDeterministicBytes
        self.productFloorPaddingBytes = productFloorPaddingBytes
        self.requiredBudgetBytes = requiredBudgetBytes
        self.headroomBytes = headroomBytes
    }

    private enum CodingKeys: String, CodingKey {
        case declaredBudgetBytes, transientExecutionBytes, lengthTransientBytes
        case unmeasuredPrefillAttentionBoundBytes
        case retainedStateBytes, replacementLayerStateBytes, expertPoolBytes, mlxCacheBytes
        case pinnedDeterministicBytes, productFloorPaddingBytes, requiredBudgetBytes
        case headroomBytes
    }

    /// A record written before the length terms existed decodes with them at
    /// zero, which is what every plan of that time priced.
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            declaredBudgetBytes: c.decode(UInt64.self, forKey: .declaredBudgetBytes),
            transientExecutionBytes: c.decode(UInt64.self, forKey: .transientExecutionBytes),
            lengthTransientBytes: c.decodeIfPresent(UInt64.self, forKey: .lengthTransientBytes)
                ?? 0,
            unmeasuredPrefillAttentionBoundBytes: c.decodeIfPresent(
                UInt64.self, forKey: .unmeasuredPrefillAttentionBoundBytes) ?? 0,
            retainedStateBytes: c.decode(UInt64.self, forKey: .retainedStateBytes),
            replacementLayerStateBytes: c.decode(
                UInt64.self, forKey: .replacementLayerStateBytes),
            expertPoolBytes: c.decode(UInt64.self, forKey: .expertPoolBytes),
            mlxCacheBytes: c.decode(UInt64.self, forKey: .mlxCacheBytes),
            pinnedDeterministicBytes: c.decode(UInt64.self, forKey: .pinnedDeterministicBytes),
            productFloorPaddingBytes: c.decode(UInt64.self, forKey: .productFloorPaddingBytes),
            requiredBudgetBytes: c.decode(UInt64.self, forKey: .requiredBudgetBytes),
            headroomBytes: c.decode(UInt64.self, forKey: .headroomBytes))
    }

    /// Accepted plans partition the stated ceiling exactly. Refused plans do
    /// not pretend that a negative headroom exists.
    public var accountsForDeclaredBudget: Bool {
        guard isAdmitted else { return false }
        var total: UInt64 = 0
        for value in [
            transientExecutionBytes, lengthTransientBytes, retainedStateBytes,
            replacementLayerStateBytes, expertPoolBytes, mlxCacheBytes,
            pinnedDeterministicBytes,
            productFloorPaddingBytes, headroomBytes,
        ] {
            let next = total.addingReportingOverflow(value)
            guard !next.overflow else { return false }
            total = next.partialValue
        }
        return total == declaredBudgetBytes
    }
}

public enum DeepSeekV4ProductMemoryBudget {
    public static let observedMaximumPromptFootprintBytes: UInt64 = 1_446_793_408
    public static let observedMaximumPromptMLXPeakBytes: UInt64 = 1_547_716_524
    public static let observedMaximumPromptPeakBytes: UInt64 = max(
        observedMaximumPromptFootprintBytes, observedMaximumPromptMLXPeakBytes)
    /// Measured at a 512-id prompt and a 64-token reply; a longer request adds
    /// ``DeepSeekV4ProductMemoryPlan/lengthTransientBytes``.
    public static let transientExecutionBytes: UInt64 = 1_800_000_000
    public static let minimumBudgetBytes: UInt64 = 2_000_000_000

    /// The request the 2 GB floor and the memory dial's ladder are drawn for:
    /// a 512-id prompt and a 64-token reply, the arm that measured the
    /// transient envelope. A reference, not a limit: a longer request prices
    /// its own state and length transient and is admitted when the declared
    /// budget holds them.
    public static let referencePromptTokens = DeepSeekV4LengthTransient.measuredPromptTokens
    public static let referenceNewTokens = DeepSeekV4LengthTransient.measuredNewTokens

    /// What a new chat asks for until the operator changes it.
    public static let defaultNewTokens = referenceNewTokens

    /// `max_position_embeddings` of the published configuration
    /// (`deepseek-ai/DeepSeek-V4-Flash-0731`): the most new tokens a
    /// one-id prompt can ask for before the budget is consulted. The opened
    /// configuration's own value is checked again at the run.
    public static let publishedMaximumPositionCount = 1_048_576

    /// The runner's stated ceiling, the model's own. The ceiling a request
    /// meets is ``maximumNewTokens(declaredBudgetBytes:config:promptTokenCount:expertPoolBytes:mlxCacheBytes:pinnedDeterministicBytes:)``.
    public static let maximumNewTokens = publishedMaximumPositionCount

    public static func requiredBudgetBytes(
        config: DeepSeekV4Config,
        promptTokenCount: Int,
        maximumNewTokens: Int,
        expertPoolBytes: UInt64,
        mlxCacheBytes: UInt64,
        pinnedDeterministicBytes: UInt64 = 0
    ) throws -> UInt64 {
        try plan(
            declaredBudgetBytes: .max,
            config: config,
            promptTokenCount: promptTokenCount,
            maximumNewTokens: maximumNewTokens,
            expertPoolBytes: expertPoolBytes,
            mlxCacheBytes: mlxCacheBytes,
            pinnedDeterministicBytes: pinnedDeterministicBytes
        ).requiredBudgetBytes
    }

    /// Build the exact product memory contract before runner acceptance.
    ///
    /// `retainedStateBytes` is one complete causal state generation.
    /// `replacementLayerStateBytes` is the only old/new overlap permitted by
    /// the consuming session decoder. `lengthTransientBytes` is what the
    /// request's length adds to the measured envelope. `pinnedDeterministicBytes`
    /// is the memory dial's resident weight tier and is zero at the product
    /// floor. The remainder is explicit headroom; no part of a V4 plan is an
    /// unnamed allocation, and no count caps the request: a prompt or reply
    /// whose priced terms the declared budget cannot hold is refused with its
    /// shortfall. `unmeasuredPrefillAttentionBoundBytes` is recorded beside the
    /// terms and decides nothing.
    public static func plan(
        declaredBudgetBytes: UInt64,
        config: DeepSeekV4Config,
        promptTokenCount: Int,
        maximumNewTokens: Int,
        expertPoolBytes: UInt64,
        mlxCacheBytes: UInt64,
        pinnedDeterministicBytes: UInt64 = 0
    ) throws -> DeepSeekV4ProductMemoryPlan {
        let stateBytes = try DeepSeekV4GenerationMemoryBudget.logicalStateBytes(
            config: config,
            promptTokenCount: promptTokenCount,
            maximumNewTokens: maximumNewTokens)
        let replacementBytes = try DeepSeekV4GenerationMemoryBudget.maximumLayerStateBytes(
            config: config,
            promptTokenCount: promptTokenCount,
            maximumNewTokens: maximumNewTokens)
        let lengthBytes = try DeepSeekV4LengthTransient.bytes(
            config: config, promptTokenCount: promptTokenCount,
            maximumNewTokens: maximumNewTokens)
        let unmeasuredBound = try DeepSeekV4LengthTransient.unmeasuredPrefillAttentionBoundBytes(
            config: config, promptTokenCount: promptTokenCount)
        var exactTerms = transientExecutionBytes
        for (name, value) in [
            ("length transient", lengthBytes),
            ("generation state", stateBytes),
            ("one-layer state replacement", replacementBytes),
            ("routed-expert pool", expertPoolBytes),
            ("MLX cache", mlxCacheBytes),
            ("pinned deterministic weights", pinnedDeterministicBytes),
        ] {
            let next = exactTerms.addingReportingOverflow(value)
            guard !next.overflow else {
                throw DeepSeekV4Error.configuration(
                    "V4 \(name) makes the product memory requirement exceed UInt64.max")
            }
            exactTerms = next.partialValue
        }
        let required = max(minimumBudgetBytes, exactTerms)
        let padding = required - exactTerms
        let headroom = declaredBudgetBytes >= required
            ? declaredBudgetBytes - required : 0
        let result = DeepSeekV4ProductMemoryPlan(
            declaredBudgetBytes: declaredBudgetBytes,
            transientExecutionBytes: transientExecutionBytes,
            lengthTransientBytes: lengthBytes,
            unmeasuredPrefillAttentionBoundBytes: unmeasuredBound,
            retainedStateBytes: stateBytes,
            replacementLayerStateBytes: replacementBytes,
            expertPoolBytes: expertPoolBytes,
            mlxCacheBytes: mlxCacheBytes,
            pinnedDeterministicBytes: pinnedDeterministicBytes,
            productFloorPaddingBytes: padding,
            requiredBudgetBytes: required,
            headroomBytes: headroom)
        guard !result.isAdmitted || result.accountsForDeclaredBudget else {
            throw DeepSeekV4Error.configuration(
                "V4 product memory plan does not account for the declared budget")
        }
        return result
    }

    /// The largest reply the declared budget holds for this prompt, or 0 when
    /// not even one token fits. Bounded by the configuration's positions.
    public static func maximumNewTokens(
        declaredBudgetBytes: UInt64,
        config: DeepSeekV4Config,
        promptTokenCount: Int,
        expertPoolBytes: UInt64,
        mlxCacheBytes: UInt64,
        pinnedDeterministicBytes: UInt64 = 0
    ) throws -> Int {
        guard promptTokenCount > 0, promptTokenCount <= config.maximumPositionCount else {
            return 0
        }
        return try largestAdmitted(upTo: config.maximumPositionCount - promptTokenCount + 1) {
            try plan(
                declaredBudgetBytes: declaredBudgetBytes, config: config,
                promptTokenCount: promptTokenCount, maximumNewTokens: $0,
                expertPoolBytes: expertPoolBytes, mlxCacheBytes: mlxCacheBytes,
                pinnedDeterministicBytes: pinnedDeterministicBytes
            ).isAdmitted
        }
    }

    /// The longest prompt the declared budget holds with this reply, or 0
    /// when not even one id fits. Bounded by the configuration's positions.
    public static func maximumPromptTokens(
        declaredBudgetBytes: UInt64,
        config: DeepSeekV4Config,
        maximumNewTokens: Int,
        expertPoolBytes: UInt64,
        mlxCacheBytes: UInt64,
        pinnedDeterministicBytes: UInt64 = 0
    ) throws -> Int {
        guard maximumNewTokens > 0, maximumNewTokens <= config.maximumPositionCount else {
            return 0
        }
        return try largestAdmitted(upTo: config.maximumPositionCount - maximumNewTokens + 1) {
            try plan(
                declaredBudgetBytes: declaredBudgetBytes, config: config,
                promptTokenCount: $0, maximumNewTokens: maximumNewTokens,
                expertPoolBytes: expertPoolBytes, mlxCacheBytes: mlxCacheBytes,
                pinnedDeterministicBytes: pinnedDeterministicBytes
            ).isAdmitted
        }
    }

    /// The largest `n` in `1...limit` for which `admits(n)` holds, assuming
    /// it holds for every smaller `n` too (every term grows with the request);
    /// 0 when it does not hold at 1.
    static func largestAdmitted(upTo limit: Int, _ admits: (Int) throws -> Bool) rethrows
        -> Int
    {
        guard limit >= 1, try admits(1) else { return 0 }
        var low = 1
        var high = limit
        while low < high {
            let middle = low + (high - low + 1) / 2
            if try admits(middle) { low = middle } else { high = middle - 1 }
        }
        return low
    }
}

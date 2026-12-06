import Foundation
import MinirunKit
import ModelAdapters
import StorageCore

public struct K3ArtifactRuntimeProfile: Sendable, Equatable {
    public let census: ArtifactCensus
    public let generationState: K3GenerationStateMemory

    public init(census: ArtifactCensus, generationState: K3GenerationStateMemory) {
        self.census = census
        self.generationState = generationState
    }
}

/// The product-chat memory terms above the currently widened layer and routed
/// expert pool.
///
/// The Mac policy and the iOS policy deliberately differ in their terms, and
/// the choice between them follows whether the system enforces a per-process
/// limit, not which device it is (``policy(processLimitBytes:)``). The Mac
/// boundary carries the real multi-pass observations from 2026-08-12. The iOS
/// floor is the completed 5.80 GB device boundary. On both, a reply is as long
/// as the declared budget holds, and the budget is bounded by the device's own
/// ceiling. Both policies retain the exact config-derived generation state;
/// neither turns an observed process footprint into an unexplained universal
/// constant.
public enum K3ProductMemoryBudget {
    /// A platform product boundary is an explicit contract, not a device-RAM
    /// heuristic. Keeping the policies as values lets the macOS test suite
    /// verify the iPhone boundary without pretending it ran on an iPhone.
    public struct Policy: Sendable, Equatable {
        public let minimumBudgetBytes: UInt64
        /// The runtime and allocator term a reply of up to
        /// ``runtimeReserveCoversNewTokens`` tokens is priced with: the floor's.
        public let runtimeAndAllocatorReserveBytes: UInt64
        /// The longest reply ``runtimeAndAllocatorReserveBytes`` has evidence
        /// for, or nil when it covers every reply. Nil on the Mac, whose 2.1 GB
        /// is a multi-pass observation. Two on iOS: the 500 MB term completed
        /// one- and two-token device arms (ADR 0011) and nothing longer.
        public let runtimeReserveCoversNewTokens: Int?
        /// The runtime and allocator term a longer reply is priced with.
        ///
        /// On iOS this is the Mac's 2.1 GB, the only multi-pass K3 residual
        /// anyone has measured, for the reason
        /// `DeepSeekV41ProductMemoryBudget.iOSProductPolicy` prices a pinning
        /// run with the Mac's envelope: a smaller number for a phone would be
        /// a phone measurement nobody made. So a longer reply is not refused
        /// by a count; it is priced, and a device whose budget holds it gets
        /// it. An 8 GB iPhone (5.80 GB ceiling) still gets two tokens, by
        /// arithmetic; the iPad mini at 11.60 GB gets tens of thousands.
        public let longerReplyReserveBytes: UInt64
        /// The most new tokens a turn may ask for before the budget is
        /// consulted: the model's own position limit on every platform, so the
        /// reply ceiling a request meets is the one
        /// ``maximumNewTokens(budgetBytes:promptTokenCount:state:fixedBytes:policy:)``
        /// computes from its declared budget.
        public let maximumNewTokens: Int
        /// What a new chat asks for until the operator changes it. A default,
        /// not a ceiling: every new token's state is a reservation the dial
        /// would otherwise spend on pinned layers.
        public let defaultNewTokens: Int
        public let isExperimental: Bool

        public init(
            minimumBudgetBytes: UInt64,
            runtimeAndAllocatorReserveBytes: UInt64,
            runtimeReserveCoversNewTokens: Int? = nil,
            longerReplyReserveBytes: UInt64? = nil,
            maximumNewTokens: Int,
            defaultNewTokens: Int? = nil,
            isExperimental: Bool,
        ) {
            precondition(minimumBudgetBytes > 0)
            precondition(maximumNewTokens > 0)
            precondition((runtimeReserveCoversNewTokens ?? 1) >= 1)
            let defaultNewTokens = defaultNewTokens ?? maximumNewTokens
            precondition((1...maximumNewTokens).contains(defaultNewTokens))
            let longer = longerReplyReserveBytes ?? runtimeAndAllocatorReserveBytes
            precondition(
                longer >= runtimeAndAllocatorReserveBytes,
                "a longer reply is never priced below a shorter one")
            self.minimumBudgetBytes = minimumBudgetBytes
            self.runtimeAndAllocatorReserveBytes = runtimeAndAllocatorReserveBytes
            self.runtimeReserveCoversNewTokens = runtimeReserveCoversNewTokens
            self.longerReplyReserveBytes = longer
            self.maximumNewTokens = maximumNewTokens
            self.defaultNewTokens = defaultNewTokens
            self.isExperimental = isExperimental
        }

        /// The runtime and allocator term a reply of `newTokens` is priced
        /// with.
        public func runtimeReserveBytes(newTokens: Int) -> UInt64 {
            guard let covered = runtimeReserveCoversNewTokens, newTokens > covered else {
                return runtimeAndAllocatorReserveBytes
            }
            return longerReplyReserveBytes
        }
    }

    /// The supported Mac chat boundary. Its 2.1 GB residual comes from the
    /// real multi-pass product observations documented above.
    ///
    /// Replies are bounded by the declared budget and the model's position
    /// limit, not by a count. The former 64-token ceiling (ADR 0007) was the
    /// length of the synthetic lifecycle gate
    /// (`docs/experiments/2026-08-12-k3-product-runtime-release.md`); it
    /// bounded no memory term, because every MLA position is priced at
    /// 55,296 B and raises the request's floor.
    public static let macOSProductPolicy = Policy(
        minimumBudgetBytes: 8_000_000_000,
        runtimeAndAllocatorReserveBytes: 2_100_000_000,
        maximumNewTokens: flagshipMaximumPositionCount,
        defaultNewTokens: 64,
        isExperimental: false,
    )

    /// `text_config.max_position_embeddings` of the published flagship
    /// configuration (`Sources/BenchScenarios/Resources/k3-flagship-config.json`).
    /// A turn of one prompt id can therefore ask for this many new tokens;
    /// the opened configuration's own value is checked again at the run.
    public static let flagshipMaximumPositionCount = 1_048_576

    /// The policy of every device whose system enforces a per-process limit:
    /// every iPhone and iPad, whatever memory it reports.
    ///
    /// What is iOS's own here, and stays, because each one protects a process
    /// that iOS kills rather than refuses:
    ///
    /// - **the 5.80 GB floor**, the budget the real one-token device arm
    ///   completed at twice with matching logits (ADR 0011);
    /// - **the 500 MB runtime term**, stated for that arm and the two-token
    ///   reply after it. With the exact 128-position KDA/MLA state it produces
    ///   a 5,711,193,344 B arithmetic floor at the current widest layer and
    ///   expert pool, 88,806,656 B inside the 5.80 GB floor.
    ///
    /// The reply is no longer a count. Until 2026-12-05 it was two tokens on
    /// every iPhone and iPad. It is now what the budget holds: up to two
    /// tokens at the 500 MB term, and past two at the Mac's measured 2.1 GB
    /// multi-pass term (``Policy/longerReplyReserveBytes``). The device's own
    /// ceiling (``StatedDeviceCeiling``) decides how much of that it can state.
    ///
    /// Verification, the derived memory plan, and the runner's fail-closed
    /// budget gate remain mandatory. **Experimental**: no K3 reply longer than
    /// two tokens has run on an iPhone or iPad.
    public static let iOSExperimentalPolicy = Policy(
        minimumBudgetBytes: 5_800_000_000,
        runtimeAndAllocatorReserveBytes: 500_000_000,
        runtimeReserveCoversNewTokens: 2,
        longerReplyReserveBytes: macOSProductPolicy.runtimeAndAllocatorReserveBytes,
        maximumNewTokens: flagshipMaximumPositionCount,
        defaultNewTokens: 2,
        isExperimental: true,
    )

    /// The policy of a device whose system enforces `processLimitBytes` per
    /// process, or none (nil): the iOS terms where there is a limit, the Mac's
    /// where there is not. An iPhone or iPad app running on a Mac has no limit
    /// and gets the Mac's. How long a reply may be is never chosen here: it is
    /// what the declared budget holds, and the budget is bounded by the
    /// device's own ceiling (``StatedDeviceCeiling``).
    public static func policy(processLimitBytes: UInt64?) -> Policy {
        processLimitBytes == nil ? macOSProductPolicy : iOSExperimentalPolicy
    }

    public static var currentPolicy: Policy {
        policy(processLimitBytes: StatedDeviceCeiling.runningProcessLimitBytes)
    }

    /// App/process baseline, MLX allocator headroom, globals and transient
    /// output work not represented by the layer or expert-pool terms.
    ///
    /// Each platform policy states this term explicitly. The Mac uses the
    /// conservative 2.1 GB residual of its multi-pass product observations;
    /// iOS states 500 MB for a reply of up to two tokens and prices a longer
    /// one at the Mac's 2.1 GB. Neither value is a speed claim. This is the
    /// floor's term, the shorter reply's.
    public static var runtimeAndAllocatorReserveBytes: UInt64 {
        currentPolicy.runtimeAndAllocatorReserveBytes
    }

    /// The default plan protects a modest chat without reallocating its promise
    /// for every short prompt. Longer histories use the exact linear MLA term
    /// and are refused by name until the user states the larger budget.
    public static let defaultCachedPositions = 128

    /// The supported Mac boundary rounds above its 7,311,193,344 B exact
    /// 128-position floor. The bounded iPhone policy has its own explicit
    /// reserve and a 5,711,193,344 B arithmetic floor. A longer prompt still
    /// raises the request-specific floor and is refused rather than clamped.
    public static var minimumBudgetBytes: UInt64 { currentPolicy.minimumBudgetBytes }

    public static var maximumNewTokens: Int { currentPolicy.maximumNewTokens }

    public static var defaultNewTokens: Int { currentPolicy.defaultNewTokens }

    public static var isExperimental: Bool { currentPolicy.isExperimental }

    /// Current flagship config: 474,808,320 B fixed KDA state plus 55,296 B per
    /// MLA position, projected for 128 positions. The platform policy's stated
    /// runtime/allocator term is added separately.
    public static let flagshipDefaultGenerationStateBytes: UInt64 = 481_886_208

    public static var flagshipDefaultWorkingReserveBytes: UInt64 {
        defaultWorkingReserveBytes(for: currentPolicy)
    }

    public static func defaultWorkingReserveBytes(for policy: Policy) -> UInt64 {
        let sum = policy.runtimeAndAllocatorReserveBytes.addingReportingOverflow(
            flagshipDefaultGenerationStateBytes)
        precondition(!sum.overflow, "the K3 product working reserve must fit UInt64")
        return sum.partialValue
    }

    public static func cachedPositions(
        promptTokenCount: Int, maximumNewTokens: Int
    ) throws -> Int {
        guard promptTokenCount > 0 else {
            throw TinyK3Error.configuration("a product prompt has no token ids")
        }
        guard maximumNewTokens > 0 else {
            throw TinyK3Error.configuration("maximumNewTokens is not positive")
        }
        // The final generated token is not fed back into another pass. A turn
        // that may emit N tokens therefore caches prompt + N - 1 positions.
        let generated = maximumNewTokens - 1
        let sum = promptTokenCount.addingReportingOverflow(generated)
        guard !sum.overflow else {
            throw TinyK3Error.configuration("the projected cached position count overflows Int")
        }
        return max(defaultCachedPositions, sum.partialValue)
    }

    /// The working reserve for one request.
    public static func workingReserveBytes(
        state: K3GenerationStateMemory, promptTokenCount: Int,
        maximumNewTokens: Int, policy: Policy = currentPolicy,
    ) throws -> UInt64 {
        let positions = try cachedPositions(
            promptTokenCount: promptTokenCount, maximumNewTokens: maximumNewTokens)
        let generation = try state.bytes(cachedPositions: positions)
        guard let reserve = UInt64Accounting.checkedSum(
            [policy.runtimeReserveBytes(newTokens: maximumNewTokens), generation,
            ])
        else {
            throw TinyK3Error.configuration("the product working reserve exceeds UInt64.max")
        }
        return reserve
    }

    /// The floor's reserve: ``defaultCachedPositions`` cached positions at the
    /// floor's runtime term (``Policy/runtimeAndAllocatorReserveBytes``).
    public static func defaultWorkingReserveBytes(
        state: K3GenerationStateMemory, policy: Policy = currentPolicy,
    ) throws -> UInt64 {
        let generation = try state.bytes(cachedPositions: defaultCachedPositions)
        guard let reserve = UInt64Accounting.checkedSum(
            [policy.runtimeAndAllocatorReserveBytes, generation,
            ])
        else {
            throw TinyK3Error.configuration("the product working reserve exceeds UInt64.max")
        }
        return reserve
    }

    /// The largest reply the declared budget holds for this prompt, or 0 when
    /// not even a one-token reply fits.
    ///
    /// `fixedBytes` is every floor term that does not grow with the request:
    /// the widest resident layer and the routed-expert pool (and, for a run
    /// that pins, the pinned bytes and read-ahead reserve). The rest is the
    /// request's own working reserve, the same sum
    /// ``workingReserveBytes(state:promptTokenCount:maximumNewTokens:policy:)``
    /// prices: the runtime term, the KDA state, and 55,296 B per cached MLA
    /// position at the flagship geometry (never fewer than
    /// ``defaultCachedPositions``).
    /// The result is also bounded by the configuration's position limit and
    /// by the policy's stated maximum. A request at the result is admitted by
    /// the run's floor check and one token more is refused with its shortfall.
    ///
    /// Where the policy prices a longer reply with a larger runtime term
    /// (iOS), the longer price is tried first; a budget that cannot fund it
    /// holds what the floor's term holds, up to the replies that term covers.
    public static func maximumNewTokens(
        budgetBytes: UInt64, promptTokenCount: Int, state: K3GenerationStateMemory,
        fixedBytes: UInt64, policy: Policy = currentPolicy,
    ) throws -> Int {
        guard promptTokenCount > 0 else {
            throw TinyK3Error.configuration("a product prompt has no token ids")
        }
        guard state.mlaBytesPerCachedPosition > 0 else {
            throw TinyK3Error.configuration("the MLA cache has no bytes per position")
        }
        func ceiling(runtimeBytes: UInt64, most: Int) throws -> Int {
            guard
                let base = UInt64Accounting.checkedSum([
                    fixedBytes, runtimeBytes, state.kdaBytes,
                ])
            else {
                throw TinyK3Error.configuration("the K3 fixed floor exceeds UInt64.max")
            }
            guard budgetBytes > base else { return 0 }
            let heldPositions = (budgetBytes - base) / state.mlaBytesPerCachedPosition
            // Every request reserves at least the default positions.
            guard heldPositions >= UInt64(defaultCachedPositions) else { return 0 }
            // positions = prompt + reply - 1, so reply = positions - prompt + 1.
            var ceiling = UInt64(most)
            let byBudget = heldPositions + 1
            if byBudget <= UInt64(promptTokenCount) { return 0 }
            ceiling = min(ceiling, byBudget - UInt64(promptTokenCount))
            if let limit = state.maximumPositionCount {
                guard limit >= promptTokenCount else { return 0 }
                ceiling = min(ceiling, UInt64(limit - promptTokenCount) + 1)
            }
            return Int(ceiling)
        }
        guard let covered = policy.runtimeReserveCoversNewTokens,
            covered < policy.maximumNewTokens
        else {
            return try ceiling(
                runtimeBytes: policy.runtimeAndAllocatorReserveBytes,
                most: policy.maximumNewTokens)
        }
        let longer = try ceiling(
            runtimeBytes: policy.longerReplyReserveBytes, most: policy.maximumNewTokens)
        if longer > covered { return longer }
        return try ceiling(runtimeBytes: policy.runtimeAndAllocatorReserveBytes, most: covered)
    }
}

import Foundation
import MinirunKit
import ModelAdapters

/// One discrete residency threshold on the Memory Dial for a GGML container.
///
/// Every snap point is validated against the real planner
/// (``Qwen4GGMLMemoryPlan`` or ``DeepSeekV41GGMLMemoryPlan``), so choosing
/// ``bytes`` in the UI yields the exact rung and slab width shown here.
public struct GGMLDialSnapPoint: Sendable, Equatable {
    public let bytes: UInt64
    public let label: String
    public let residentWeightBytes: UInt64
    public let savedBytesPerToken: UInt64
    public let expertSlabWidth: Int
    public let totalExpertsPerLayer: Int
    public let holdsAllExperts: Bool

    public init(
        bytes: UInt64,
        label: String,
        residentWeightBytes: UInt64,
        savedBytesPerToken: UInt64,
        expertSlabWidth: Int,
        totalExpertsPerLayer: Int,
        holdsAllExperts: Bool
    ) {
        self.bytes = bytes
        self.label = label
        self.residentWeightBytes = residentWeightBytes
        self.savedBytesPerToken = savedBytesPerToken
        self.expertSlabWidth = expertSlabWidth
        self.totalExpertsPerLayer = totalExpertsPerLayer
        self.holdsAllExperts = holdsAllExperts
    }
}

/// Exact planner summary produced by ``GGMLDialLadder/planSummary(budgetBytes:plannedPositions:)``
/// directly from ``Qwen4GGMLMemoryPlan`` or ``DeepSeekV41GGMLMemoryPlan``.
public struct GGMLDialPlanSummary: Sendable, Equatable {
    public let rungName: String
    public let requiredBytes: UInt64
    public let effectiveBudgetBytes: UInt64
    public let residentWeightBytes: UInt64
    public let totalResidentMetalBytes: UInt64
    public let cleanMappedResidentBytes: UInt64
    public let savedBytesPerToken: UInt64
    public let expertSlabWidth: Int
    public let totalExpertsPerLayer: Int
    public let holdsAllExperts: Bool
    public let residentDenseStreams: Bool
    public let residentHead: Bool
    public let enableMTP: Bool
    public let initialKVCapacity: Int
    public let prefillPassTokens: Int
    public let plannedPositions: Int

    public init(
        rungName: String,
        requiredBytes: UInt64,
        effectiveBudgetBytes: UInt64,
        residentWeightBytes: UInt64,
        totalResidentMetalBytes: UInt64,
        savedBytesPerToken: UInt64,
        expertSlabWidth: Int,
        totalExpertsPerLayer: Int,
        holdsAllExperts: Bool,
        residentDenseStreams: Bool,
        residentHead: Bool,
        enableMTP: Bool,
        initialKVCapacity: Int,
        prefillPassTokens: Int,
        plannedPositions: Int,
        cleanMappedResidentBytes: UInt64 = 0
    ) {
        self.rungName = rungName
        self.requiredBytes = requiredBytes
        self.effectiveBudgetBytes = effectiveBudgetBytes
        self.residentWeightBytes = residentWeightBytes
        self.totalResidentMetalBytes = totalResidentMetalBytes
        self.cleanMappedResidentBytes = cleanMappedResidentBytes
        self.savedBytesPerToken = savedBytesPerToken
        self.expertSlabWidth = expertSlabWidth
        self.totalExpertsPerLayer = totalExpertsPerLayer
        self.holdsAllExperts = holdsAllExperts
        self.residentDenseStreams = residentDenseStreams
        self.residentHead = residentHead
        self.enableMTP = enableMTP
        self.initialKVCapacity = initialKVCapacity
        self.prefillPassTokens = prefillPassTokens
        self.plannedPositions = plannedPositions
    }
}

/// Unified zero-MLX Memory Dial ladder backed directly by
/// ``Qwen4GGMLMemoryPlan`` and ``DeepSeekV41GGMLMemoryPlan``.
///
/// Every floor budget, snap point, plan summary, and reply ceiling comes from
/// the real memory planner so the Memory Dial and the runner never disagree.
public struct GGMLDialLadder: Sendable, Equatable {
    private enum Backend: Sendable, Equatable {
        case qwen4(census: Qwen4GGMLMemoryCensus, policy: Qwen4GGMLMemoryPolicy)
        case deepseekV41(census: DeepSeekV41GGMLMemoryCensus, policy: DeepSeekV41GGMLMemoryPolicy)
    }

    private let backend: Backend

    public let numberOfLayers: Int
    public let maximumPositionCount: Int
    public let residencyCeilingBytes: UInt64?

    // MARK: - Initializers

    public init(
        container: Qwen4GGMLContainer,
        policy: Qwen4GGMLMemoryPolicy = .current,
        residencyCeilingBytes: UInt64? = nil
    ) throws {
        let census = try Qwen4GGMLMemoryCensus(container: container)
        self.init(census: census, policy: policy, residencyCeilingBytes: residencyCeilingBytes)
    }

    public init(
        census: Qwen4GGMLMemoryCensus,
        policy: Qwen4GGMLMemoryPolicy = .current,
        residencyCeilingBytes: UInt64? = nil
    ) {
        var resolved = policy
        if let ceiling = residencyCeilingBytes {
            resolved.residencyCeilingBytes = ceiling
        }
        self.backend = .qwen4(census: census, policy: resolved)
        self.numberOfLayers = census.numberOfLayers
        self.maximumPositionCount = census.maximumPositionCount
        self.residencyCeilingBytes = resolved.residencyCeilingBytes
    }

    public init(
        container: DeepSeekV41GGMLContainer,
        policy: DeepSeekV41GGMLMemoryPolicy = .current,
        residencyCeilingBytes: UInt64? = nil
    ) throws {
        let census = try DeepSeekV41GGMLMemoryCensus(container: container)
        self.init(census: census, policy: policy, residencyCeilingBytes: residencyCeilingBytes)
    }

    public init(
        census: DeepSeekV41GGMLMemoryCensus,
        policy: DeepSeekV41GGMLMemoryPolicy = .current,
        residencyCeilingBytes: UInt64? = nil
    ) {
        var resolved = policy
        if let ceiling = residencyCeilingBytes {
            resolved.residencyCeilingBytes = ceiling
        }
        self.backend = .deepseekV41(census: census, policy: resolved)
        self.numberOfLayers = census.numberOfLayers
        self.maximumPositionCount = census.maximumPositionCount
        self.residencyCeilingBytes = resolved.residencyCeilingBytes
    }

    // MARK: - Floor & Planning

    private func clampedPositions(_ plannedPositions: Int) -> Int {
        Swift.min(Swift.max(1, plannedPositions), Swift.max(1, maximumPositionCount))
    }

    /// Exact physical minimum budget admitted by the planner at `plannedPositions`.
    public func floorBytes(plannedPositions: Int) -> UInt64 {
        let positions = clampedPositions(plannedPositions)
        switch backend {
        case .qwen4(let census, let policy):
            return (try? Qwen4GGMLMemoryPlan.minimumFloorBytes(
                census: census, plannedPositions: positions, policy: policy)) ?? 0
        case .deepseekV41(let census, let policy):
            return (try? DeepSeekV41GGMLMemoryPlan.minimumFloorBytes(
                census: census, plannedPositions: positions, policy: policy)) ?? 0
        }
    }

    /// Runs the real memory planner at `(budgetBytes, plannedPositions)` and
    /// returns its summary, or `nil` when `budgetBytes` is refused.
    public func planSummary(budgetBytes: UInt64, plannedPositions: Int) -> GGMLDialPlanSummary? {
        guard plannedPositions >= 1, plannedPositions <= maximumPositionCount else { return nil }
        switch backend {
        case .qwen4(let census, let policy):
            guard
                let plan = try? Qwen4GGMLMemoryPlan.plan(
                    census: census,
                    budgetBytes: budgetBytes,
                    plannedPositions: plannedPositions,
                    policy: policy)
            else { return nil }
            return Self.summarize(plan: plan, census: census)

        case .deepseekV41(let census, let policy):
            guard
                let plan = try? DeepSeekV41GGMLMemoryPlan.plan(
                    census: census,
                    budgetBytes: budgetBytes,
                    plannedPositions: plannedPositions,
                    policy: policy)
            else { return nil }
            return Self.summarize(plan: plan, census: census)
        }
    }

    // MARK: - Snap Points

    /// Ordered, strictly increasing Memory Dial snap points at `plannedPositions`,
    /// each cross-checked against ``planSummary(budgetBytes:plannedPositions:)``.
    public func snapPoints(
        plannedPositions: Int,
        includingExpertRungs: Bool = true
    ) -> [GGMLDialSnapPoint] {
        let positions = clampedPositions(plannedPositions)
        switch backend {
        case .qwen4(let census, let policy):
            return qwen4SnapPoints(
                census: census, policy: policy, plannedPositions: positions,
                includingExpertRungs: includingExpertRungs)
        case .deepseekV41(let census, let policy):
            return v41SnapPoints(
                census: census, policy: policy, plannedPositions: positions,
                includingExpertRungs: includingExpertRungs)
        }
    }

    private func qwen4SnapPoints(
        census: Qwen4GGMLMemoryCensus,
        policy: Qwen4GGMLMemoryPolicy,
        plannedPositions: Int,
        includingExpertRungs: Bool
    ) -> [GGMLDialSnapPoint] {
        let floor = floorBytes(plannedPositions: plannedPositions)
        guard floor > 0 else { return [] }

        let maxBufferBytes = policy.resolvedMaximumBufferBytes
        let maxStride = census.maxExpertBundleStride
        let maxWidthByBuffer: Int
        if maxStride == 0 {
            maxWidthByBuffer = census.routedExpertCount
        } else {
            maxWidthByBuffer = Int(Swift.min(maxBufferBytes / maxStride, UInt64(census.routedExpertCount)))
        }
        let minWidth = policy.statedExpertSlabWidth ?? census.expertsPerToken
        let maxWidth = Swift.min(policy.statedExpertSlabWidth ?? census.routedExpertCount, maxWidthByBuffer)
        guard minWidth <= maxWidth else { return [] }

        let autoMTPActive =
            census.hasMTP
            && policy.enableMTP != false
            && policy.maxVerifyTokens >= 2
            && census.mtpDenseStreamBytes <= maxBufferBytes

        var points: [GGMLDialSnapPoint] = []
        var lastSummary: GGMLDialPlanSummary?

        func appendIfValid(
            bytes candidateBytes: UInt64,
            label: String,
            accepts: (GGMLDialPlanSummary) -> Bool
        ) {
            if let ceiling = residencyCeilingBytes, candidateBytes > ceiling { return }
            guard let summary = planSummary(budgetBytes: candidateBytes, plannedPositions: plannedPositions),
                accepts(summary)
            else { return }
            if let last = points.last, candidateBytes <= last.bytes { return }
            points.append(
                GGMLDialSnapPoint(
                    bytes: candidateBytes,
                    label: label,
                    residentWeightBytes: summary.residentWeightBytes,
                    savedBytesPerToken: summary.savedBytesPerToken,
                    expertSlabWidth: summary.expertSlabWidth,
                    totalExpertsPerLayer: summary.totalExpertsPerLayer,
                    holdsAllExperts: summary.holdsAllExperts))
            lastSummary = summary
        }

        // 1. Floor rung.
        appendIfValid(bytes: floor, label: "Floor", accepts: { (_: GGMLDialPlanSummary) -> Bool in true })

        func priceResidentHead(width: Int, enableMTP: Bool) -> UInt64? {
            guard !policy.prefersStreamedHead,
                census.headBufferBytes <= maxBufferBytes,
                width >= minWidth, width <= maxWidth
            else { return nil }
            var probe = policy
            probe.residencyCeilingBytes = nil
            probe.prefersStreamedHead = false
            probe.statedExpertSlabWidth = width
            // Entry threshold for resident head at `minWidth` uses the minimum
            // pass width (where the planner first enters resident head); wider
            // expert slabs and full residency must price at the planner's own
            // preferred pass width because `plan(...)` tries wider prefill
            // chunks before dropping pass width for extra expert slots.
            if width == minWidth {
                probe.statedPrefillPassTokens = policy.statedPrefillPassTokens ?? 1
            } else {
                probe.statedPrefillPassTokens = policy.statedPrefillPassTokens
            }
            probe.enableMTP = enableMTP
            guard
                let planned = try? Qwen4GGMLMemoryPlan.plan(
                    census: census,
                    budgetBytes: .max,
                    plannedPositions: plannedPositions,
                    policy: probe),
                planned.headMode == .resident,
                planned.expertSlabWidth == width
            else { return nil }
            return planned.requiredBytes
        }

        // 2. Resident output head at minimum slab width (skipped when Floor already holds the head).
        if !(lastSummary?.residentHead ?? false),
            let headBytes = priceResidentHead(width: minWidth, enableMTP: autoMTPActive)
        {
            appendIfValid(
                bytes: headBytes,
                label: "Resident output head",
                accepts: { (summary: GGMLDialPlanSummary) -> Bool in summary.residentHead })
        }

        // 3. Intermediate expert slab widths (25%, 50%, 75%).
        if includingExpertRungs && policy.statedExpertSlabWidth == nil {
            for width in Self.intermediateExpertWidths(
                minWidth: minWidth, routedExpertCount: census.routedExpertCount, maxWidth: maxWidth)
            {
                if let rungBytes = priceResidentHead(width: width, enableMTP: autoMTPActive) {
                    appendIfValid(
                        bytes: rungBytes,
                        label: "\(width) of \(census.routedExpertCount) experts per layer",
                        accepts: { (summary: GGMLDialPlanSummary) -> Bool in
                            summary.residentHead && summary.expertSlabWidth >= width
                        })
                }
            }
        }

        // 4. Full residency (all routed experts + resident head).
        if maxWidth == census.routedExpertCount,
            let fullBytes = priceResidentHead(width: census.routedExpertCount, enableMTP: autoMTPActive)
        {
            appendIfValid(
                bytes: fullBytes,
                label: "All weights resident",
                accepts: { (summary: GGMLDialPlanSummary) -> Bool in summary.holdsAllExperts })
        }

        return points
    }

    private func v41SnapPoints(
        census: DeepSeekV41GGMLMemoryCensus,
        policy: DeepSeekV41GGMLMemoryPolicy,
        plannedPositions: Int,
        includingExpertRungs: Bool
    ) -> [GGMLDialSnapPoint] {
        let floor = floorBytes(plannedPositions: plannedPositions)
        guard floor > 0 else { return [] }

        let maxBufferBytes = policy.resolvedMaximumBufferBytes
        let maxStride = census.maxExpertBundleStride
        let maxWidthByBuffer: Int
        if maxStride == 0 {
            maxWidthByBuffer = census.routedExpertCount
        } else {
            maxWidthByBuffer = Int(Swift.min(maxBufferBytes / maxStride, UInt64(census.routedExpertCount)))
        }
        let minWidth = policy.statedExpertSlabWidth ?? census.expertsPerToken
        let maxWidth = Swift.min(policy.statedExpertSlabWidth ?? census.routedExpertCount, maxWidthByBuffer)
        guard minWidth <= maxWidth else { return [] }

        var points: [GGMLDialSnapPoint] = []
        var lastSummary: GGMLDialPlanSummary?

        func appendIfValid(
            bytes candidateBytes: UInt64,
            label: String,
            accepts: (GGMLDialPlanSummary) -> Bool
        ) {
            if let ceiling = residencyCeilingBytes, candidateBytes > ceiling { return }
            guard let summary = planSummary(budgetBytes: candidateBytes, plannedPositions: plannedPositions),
                accepts(summary)
            else { return }
            if let last = points.last, candidateBytes <= last.bytes { return }
            points.append(
                GGMLDialSnapPoint(
                    bytes: candidateBytes,
                    label: label,
                    residentWeightBytes: summary.residentWeightBytes,
                    savedBytesPerToken: summary.savedBytesPerToken,
                    expertSlabWidth: summary.expertSlabWidth,
                    totalExpertsPerLayer: summary.totalExpertsPerLayer,
                    holdsAllExperts: summary.holdsAllExperts))
            lastSummary = summary
        }

        // 1. Floor rung (Rung 4: single-layer streamed dense + streamed head + min SLRU).
        appendIfValid(bytes: floor, label: "Floor", accepts: { (_: GGMLDialPlanSummary) -> Bool in true })

        func priceRung(
            residentDense: Bool,
            residentHead: Bool,
            width: Int
        ) -> UInt64? {
            if residentDense && policy.prefersStreamedDense { return nil }
            if residentHead && (policy.prefersStreamedHead || census.headBufferBytes > maxBufferBytes) {
                return nil
            }
            guard width >= minWidth, width <= maxWidth else { return nil }
            var probe = policy
            probe.residencyCeilingBytes = nil
            probe.prefersStreamedDense = !residentDense
            probe.prefersStreamedHead = !residentHead
            probe.statedExpertSlabWidth = width
            if width == minWidth {
                probe.statedPrefillPassTokens = policy.statedPrefillPassTokens ?? 1
            } else {
                probe.statedPrefillPassTokens = policy.statedPrefillPassTokens
            }
            if !residentHead {
                let minWindow = Swift.min(
                    Swift.min(Swift.max(1, policy.streamedHeadWindowRows), census.vocabularySize),
                    Swift.min(DeepSeekV41GGMLMemoryPolicy.minimumStreamedHeadWindowRows, census.vocabularySize))
                probe.streamedHeadWindowRows = Swift.max(1, minWindow)
            }
            guard
                let planned = try? DeepSeekV41GGMLMemoryPlan.plan(
                    census: census,
                    budgetBytes: .max,
                    plannedPositions: plannedPositions,
                    policy: probe),
                planned.residentDenseStreams == residentDense,
                (planned.headMode == .resident) == residentHead,
                planned.expertSlabWidth == width
            else { return nil }
            return planned.requiredBytes
        }

        // 2. Resident dense layers (Rung 3: skipped when Floor already holds dense layers).
        if !(lastSummary?.residentDenseStreams ?? false),
            let denseBytes = priceRung(residentDense: true, residentHead: false, width: minWidth)
        {
            appendIfValid(
                bytes: denseBytes,
                label: "Resident dense layers",
                accepts: { (summary: GGMLDialPlanSummary) -> Bool in summary.residentDenseStreams })
        }

        // 3. Resident dense layers and output head (Rung 2: skipped when already holding head).
        if !(lastSummary?.residentHead ?? false),
            let headBytes = priceRung(residentDense: true, residentHead: true, width: minWidth)
        {
            appendIfValid(
                bytes: headBytes,
                label: "Resident dense layers and output head",
                accepts: { (summary: GGMLDialPlanSummary) -> Bool in
                    summary.residentDenseStreams && summary.residentHead
                })
        }

        // 4. Intermediate expert slab widths (25%, 50%, 75%).
        if includingExpertRungs && policy.statedExpertSlabWidth == nil {
            for width in Self.intermediateExpertWidths(
                minWidth: minWidth, routedExpertCount: census.routedExpertCount, maxWidth: maxWidth)
            {
                if let rungBytes = priceRung(residentDense: true, residentHead: true, width: width) {
                    appendIfValid(
                        bytes: rungBytes,
                        label: "\(width) of \(census.routedExpertCount) experts per layer",
                        accepts: { (summary: GGMLDialPlanSummary) -> Bool in
                            summary.residentDenseStreams
                                && summary.residentHead
                                && summary.expertSlabWidth >= width
                        })
                }
            }
        }

        // 5. Full residency (Rung 1: all weights resident).
        if maxWidth == census.routedExpertCount,
            let fullBytes = priceRung(
                residentDense: true, residentHead: true, width: census.routedExpertCount)
        {
            appendIfValid(
                bytes: fullBytes,
                label: "All weights resident",
                accepts: { (summary: GGMLDialPlanSummary) -> Bool in summary.holdsAllExperts })
        }

        return points
    }

    // MARK: - Reply Ceiling

    /// Largest total sequence positions (`1...maximumPositionCount`) admitted by
    /// the real memory planner at `budgetBytes`, via exact binary search.
    public func largestContext(budgetBytes: UInt64) -> Int? {
        guard maximumPositionCount >= 1 else { return nil }
        guard planSummary(budgetBytes: budgetBytes, plannedPositions: 1) != nil else { return nil }
        if planSummary(budgetBytes: budgetBytes, plannedPositions: maximumPositionCount) != nil {
            return maximumPositionCount
        }
        var lo = 1
        var hi = maximumPositionCount
        while lo < hi {
            let mid = lo + (hi - lo + 1) / 2
            if planSummary(budgetBytes: budgetBytes, plannedPositions: mid) != nil {
                lo = mid
            } else {
                hi = mid - 1
            }
        }
        return lo
    }

    /// Largest `newTokens` admitted by the real memory planner at `budgetBytes`
    /// after `promptTokens`, matching the runner's `promptTokens + newTokens - 1`
    /// position accounting. Returns `0` when not even one token fits.
    public func replyCeiling(budgetBytes: UInt64, promptTokens: Int) -> Int {
        let prompt = Swift.max(1, promptTokens)
        guard prompt <= maximumPositionCount,
            let maxPositions = largestContext(budgetBytes: budgetBytes),
            maxPositions >= prompt
        else { return 0 }
        return maxPositions - prompt + 1
    }

    // MARK: - Private Helpers

    private static func intermediateExpertWidths(
        minWidth: Int,
        routedExpertCount: Int,
        maxWidth: Int
    ) -> [Int] {
        var widths: [Int] = []
        for numerator in [1, 2, 3] {
            let candidate = (routedExpertCount * numerator) / 4
            if candidate > minWidth && candidate < routedExpertCount && candidate <= maxWidth {
                if !widths.contains(candidate) {
                    widths.append(candidate)
                }
            }
        }
        return widths.sorted()
    }

    private static func expertSavedBytesPerToken(
        width: Int,
        expertsPerToken: Int,
        routedExpertCount: Int,
        perSlotBytes: UInt64
    ) -> UInt64 {
        guard width > expertsPerToken, routedExpertCount > expertsPerToken else { return 0 }
        let (maxPerToken, mulOverflow) = UInt64(expertsPerToken).multipliedReportingOverflow(
            by: perSlotBytes)
        let perToken = mulOverflow ? UInt64.max : maxPerToken
        if width >= routedExpertCount {
            return perToken
        }
        let extraSlots = UInt64(width - expertsPerToken)
        let totalExtra = UInt64(routedExpertCount - expertsPerToken)
        let (num, numOverflow) = perToken.multipliedReportingOverflow(by: extraSlots)
        if numOverflow {
            return UInt64((Double(perToken) * Double(extraSlots)) / Double(totalExtra))
        }
        return num / totalExtra
    }

    private static func summarize(
        plan: Qwen4GGMLMemoryPlan,
        census: Qwen4GGMLMemoryCensus
    ) -> GGMLDialPlanSummary {
        let residentWeights =
            plan.denseStreamBytes
            + plan.headBufferBytes
            + plan.expertSlabBytes
            + plan.mtpDenseStreamBytes
        let perSlot = (try? census.expertStrideSumPerSlot()) ?? 0
        let expertSaved = expertSavedBytesPerToken(
            width: plan.expertSlabWidth,
            expertsPerToken: census.expertsPerToken,
            routedExpertCount: census.routedExpertCount,
            perSlotBytes: perSlot)
        let headSaved: UInt64 = plan.headMode == .resident ? census.headBufferBytes : 0
        let (saved, overflow) = headSaved.addingReportingOverflow(expertSaved)
        return GGMLDialPlanSummary(
            rungName: plan.rung.rawValue,
            requiredBytes: plan.requiredBytes,
            effectiveBudgetBytes: plan.effectiveBudgetBytes,
            residentWeightBytes: residentWeights,
            totalResidentMetalBytes: plan.totalResidentMetalBytes,
            savedBytesPerToken: overflow ? .max : saved,
            expertSlabWidth: plan.expertSlabWidth,
            totalExpertsPerLayer: plan.routedExpertCount,
            holdsAllExperts: plan.isFullResidency,
            residentDenseStreams: true,
            residentHead: plan.headMode == .resident,
            enableMTP: plan.enableMTP,
            initialKVCapacity: plan.initialKVCapacity,
            prefillPassTokens: plan.prefillPassTokens,
            plannedPositions: plan.plannedPositions,
            cleanMappedResidentBytes: plan.cleanMappedResidentBytes)
    }

    private static func summarize(
        plan: DeepSeekV41GGMLMemoryPlan,
        census: DeepSeekV41GGMLMemoryCensus
    ) -> GGMLDialPlanSummary {
        let residentWeights =
            plan.denseStreamBytes
            + plan.headBufferBytes
            + plan.expertSlabBytes
        let perSlot = (try? census.expertStrideSumPerSlot()) ?? 0
        let expertSaved = expertSavedBytesPerToken(
            width: plan.expertSlabWidth,
            expertsPerToken: census.expertsPerToken,
            routedExpertCount: census.routedExpertCount,
            perSlotBytes: perSlot)
        let denseSaved: UInt64 = plan.residentDenseStreams ? census.layerDenseStreamBytes : 0
        let headSaved: UInt64 = plan.headMode == .resident ? census.headBufferBytes : 0
        let (s1, o1) = denseSaved.addingReportingOverflow(headSaved)
        let (s2, o2) = (o1 ? UInt64.max : s1).addingReportingOverflow(expertSaved)
        return GGMLDialPlanSummary(
            rungName: plan.rung.rawValue,
            requiredBytes: plan.requiredBytes,
            effectiveBudgetBytes: plan.effectiveBudgetBytes,
            residentWeightBytes: residentWeights,
            totalResidentMetalBytes: plan.totalResidentMetalBytes,
            savedBytesPerToken: (o1 || o2) ? .max : s2,
            expertSlabWidth: plan.expertSlabWidth,
            totalExpertsPerLayer: plan.routedExpertCount,
            holdsAllExperts: plan.isFullResidency,
            residentDenseStreams: plan.residentDenseStreams,
            residentHead: plan.headMode == .resident,
            enableMTP: false,
            initialKVCapacity: plan.initialKVCapacity,
            prefillPassTokens: plan.prefillPassTokens,
            plannedPositions: plan.plannedPositions,
            cleanMappedResidentBytes: plan.cleanMappedResidentBytes)
    }
}

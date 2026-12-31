import Foundation
import MinirunKit
import ModelAdapters
import StorageCore

/// How much of a device's memory Qwen4's held experts may take: the width is
/// chosen so that what the device leaves the process after the turn's plan
/// stays above a margin (`docs/design/qwen4-35b-a3b.md` section 19.7).
///
/// ## The terms
///
/// - **The device's memory** is the per-process limit the system enforces,
///   never more than physical memory: an iPad's limit can stand above its
///   physical memory (12.88 GB against 12.38 GB on the iPad mini), and a Mac
///   enforces none, so there it is physical memory.
/// - **The entry footprint** is what the process held before the turn's model
///   was opened: the floor the turn's budget is measured from.
/// - **The plan's bytes** are the most the turn may add above that floor (the
///   budget sentry holds it to them), so the device's memory less the entry
///   footprint and the plan is the least the process can have left.
/// - **The margin** is a quarter of the device's memory: what that least
///   must stay above.
///
/// ## Which bytes each bound counts
///
/// A width is bound three ways, and takes the least
/// (``Qwen4MemoryPlan/heldWidthChoice(after:census:config:policy:budgetBytes:rule:statedWidth:previousHeldExpertsPerLayer:)``):
///
/// - **The budget** counts the footprint: what the system's per-process
///   limit and the budget sentry see. Weights mapped clean from the
///   container (``Qwen4MemoryPlan/mappedResidentBytes``) are the file's
///   pages, not the process's, and are left out.
/// - **The margin** counts the physical memory the turn keeps: the plan's
///   bytes and, when they stay resident (``mappedBytesStayResident``), the
///   mapped ones. They stay resident when the run locks its resident weights
///   (`mlock`, ``Qwen4ModelOptions/locksResidentWeights``) or wires them
///   through a wired limit; mapped pages that are neither can be dropped and
///   read back, and are left out. The run's code path says which, not the
///   platform: the margin was set from runs whose every byte was physical,
///   and keeps meaning that.
/// - **The GPU's residency ceiling** counts every array the GPU holds,
///   mapped ones included, and its largest buffer the widest held array.
///
/// A held width is allowed by the margin when its plan satisfies both
/// separated ceilings (``marginCeilingBytes(mappedBytes:)``):
/// - **Jetsam dirty headroom**: dirty footprint (`plan.requiredBytes`) stays at
///   or under ``ceilingBytes`` (`deviceBytes - entryFootprintBytes - deviceBytes / 4`),
///   since clean read-only `mmap` pages sit outside `phys_footprint`.
/// - **Physical RAM headroom**: when mapped weights stay resident
///   (``mappedBytesStayResident``), dirty footprint plus `mappedBytes` stays at
///   or under ``physicalCeilingBytes``
///   (`physicalMemoryBytes - entryFootprintBytes - physicalMemoryBytes / 4`).
///
/// Nothing else moves: the rung, the refusal and the longest conversation are
/// the budget's.
///
/// ## Why a quarter of the device's memory
///
/// Until 2026-12-10 the margin was a quarter of physical memory, 2.00 GB on
/// the 8 GB iPhone 16 Pro, whose limit is 6.44 GB. There it held the phone at
/// 13 a layer at 5.80 GB, and the owner's runs of build 2026120804 measured
/// it (`docs/experiments/2026-12-08-iphone-held-width-and-mtp.md`, section 3:
/// 5.80 GB, MTP off, the held pool locked; seconds a token):
///
/// - 13 a layer, the old rule, pool not locked: 0.348.
/// - 20 a layer: 0.293, the fastest; the plan, 4.75 GB, leaves about 1.6 GB
///   of the limit above the entry.
/// - 24 a layer: 0.313. 33 a layer: 0.403 and 0.429, 1.4 GB available.
///
/// A quarter of the limit is 1.61 GB, that 1.6 GB: the phone holds 19 a layer
/// at 5.80 GB from the records' 96 MB entry (20 is 10.5 MB over), and fewer
/// from a larger entry. Where the limit stands at or above physical memory,
/// and on a Mac, which enforces none, the device's memory is physical memory
/// and the margin is what it was: the iPad mini keeps 3.10 GB and the 74 a
/// layer it ran with at 11.6 GB, held there by its GPU, not the margin
/// (`docs/experiments/2026-12-09-qwen4-ipad-run.md`, 0.127 s a token), and no
/// Mac's width moves. The record measured one phone with one short reply: it
/// does not say whether the margin should be bytes or a share, nor what any
/// other device or a long conversation does at this width. A share is kept
/// because the rule names no device size.
public struct Qwen4HeldExpertRule: Codable, Equatable, Sendable {
    /// The margin's share of the device's memory (``deviceBytes``): one part
    /// in this many.
    public static let marginDivisor: UInt64 = 4

    public var physicalMemoryBytes: UInt64
    /// The per-process limit the system enforces; nil where it enforces none.
    public var processLimitBytes: UInt64?
    /// What the process held before the turn's model was opened.
    public var entryFootprintBytes: UInt64
    /// `os_proc_available_memory()` when the turn started, for the record;
    /// the rule computes with the limit and the entry footprint.
    public var availableAtStartBytes: UInt64?
    /// Whether the turn keeps the weights it maps clean in physical memory:
    /// it locks its resident weights, or a wired limit wires them. The
    /// margin then counts them (``marginCeilingBytes(mappedBytes:)``).
    /// True unless the caller states its code path keeps neither.
    public var mappedBytesStayResident: Bool
    /// Optional device-measured read rate, compute time, and hit curve for
    /// adaptive held width estimation (``adaptiveWidth(after:census:)``).
    /// Nil falls back to the pure memory-margin bound.
    public var costProfile: Qwen4HeldCostProfile?

    public init(
        physicalMemoryBytes: UInt64, processLimitBytes: UInt64?, entryFootprintBytes: UInt64,
        availableAtStartBytes: UInt64? = nil, mappedBytesStayResident: Bool = true,
        costProfile: Qwen4HeldCostProfile? = nil
    ) {
        self.physicalMemoryBytes = physicalMemoryBytes
        self.processLimitBytes = processLimitBytes
        self.entryFootprintBytes = entryFootprintBytes
        self.availableAtStartBytes = availableAtStartBytes
        self.mappedBytesStayResident = mappedBytesStayResident
        self.costProfile = costProfile
    }

    /// What the rule keeps available of ``deviceBytes`` (dirty/Jetsam margin):
    /// a quarter of the device's memory.
    public var marginBytes: UInt64 { deviceBytes / Self.marginDivisor }

    /// What the rule keeps available of ``physicalMemoryBytes``: a quarter of
    /// physical RAM.
    public var physicalMarginBytes: UInt64 { physicalMemoryBytes / Self.marginDivisor }

    /// The device's memory for this process's dirty footprint: its limit, never
    /// more than physical memory.
    public var deviceBytes: UInt64 {
        Swift.min(processLimitBytes ?? physicalMemoryBytes, physicalMemoryBytes)
    }

    /// The most dirty footprint (`plan.requiredBytes`) a plan may require with
    /// the Jetsam/device margin kept: ``deviceBytes`` less the entry footprint
    /// and ``marginBytes``; 0 when that is negative.
    public var ceilingBytes: UInt64 {
        let taken = entryFootprintBytes.addingReportingOverflow(marginBytes)
        guard !taken.overflow, deviceBytes > taken.partialValue else { return 0 }
        return deviceBytes - taken.partialValue
    }

    /// The most total physical memory (dirty footprint plus resident clean-mapped
    /// weights) a plan may keep above ``entryFootprintBytes`` while leaving a
    /// quarter of ``physicalMemoryBytes`` free; 0 when that is negative.
    public var physicalCeilingBytes: UInt64 {
        let taken = entryFootprintBytes.addingReportingOverflow(physicalMarginBytes)
        guard !taken.overflow, physicalMemoryBytes > taken.partialValue else { return 0 }
        return physicalMemoryBytes - taken.partialValue
    }

    /// The most dirty footprint (`plan.requiredBytes`) a plan may require with
    /// both margins kept when `mappedBytes` are mapped clean outside its dirty
    /// footprint:
    /// - **Jetsam dirty headroom**: `entry + dirty <= deviceBytes - deviceBytes / 4`
    ///   (``ceilingBytes``), since clean read-only `mmap` pages sit outside
    ///   `phys_footprint`.
    /// - **Physical RAM headroom**: when ``mappedBytesStayResident`` is true,
    ///   `entry + dirty + mappedBytes <= physicalMemoryBytes - physicalMemoryBytes / 4`
    ///   (``physicalCeilingBytes`` less `mappedBytes`).
    ///
    /// Takes the tighter of the two; 0 when either is negative. When
    /// `mappedBytes == 0` or `mappedBytesStayResident == false`, this equals
    /// ``ceilingBytes``.
    public func marginCeilingBytes(mappedBytes: UInt64) -> UInt64 {
        guard mappedBytesStayResident, mappedBytes > 0 else { return ceilingBytes }
        let physicalDirtyCeiling =
            physicalCeilingBytes > mappedBytes ? physicalCeilingBytes - mappedBytes : 0
        return Swift.min(ceilingBytes, physicalDirtyCeiling)
    }

    /// Memory headroom remaining after `entryFootprintBytes` and the base
    /// `plan`, taking the tighter of Jetsam dirty headroom (`processLimitBytes`,
    /// excluding clean-mapped bytes) and physical RAM headroom
    /// (`physicalMemoryBytes`, including `plan.mappedResidentBytes` when
    /// ``mappedBytesStayResident`` is true); 0 when none remains.
    public func availableHeadroomBytes(after plan: Qwen4MemoryPlan) -> UInt64 {
        let dirtyTaken = entryFootprintBytes.addingReportingOverflow(plan.requiredBytes)
        guard !dirtyTaken.overflow else { return 0 }
        let dirtyCap = processLimitBytes ?? physicalMemoryBytes
        let dirtyHeadroom =
            dirtyCap > dirtyTaken.partialValue ? dirtyCap - dirtyTaken.partialValue : 0

        let mapped = mappedBytesStayResident ? plan.mappedResidentBytes : 0
        let physTaken = dirtyTaken.partialValue.addingReportingOverflow(mapped)
        guard !physTaken.overflow else { return 0 }
        let physHeadroom =
            physicalMemoryBytes > physTaken.partialValue
            ? physicalMemoryBytes - physTaken.partialValue : 0

        return Swift.min(dirtyHeadroom, physHeadroom)
    }

    /// Predicted decode pass duration in seconds at held `width`, combining
    /// base compute time, memory headroom pressure, storage read rate, and the
    /// model's hit curve. Returns `nil` when ``costProfile`` is nil or invalid.
    public func predictedPassSeconds(
        width: Int, after plan: Qwen4MemoryPlan, census: Qwen4ByteCensus
    ) -> Double? {
        guard let cost = costProfile, cost.isValid else { return nil }
        let clampedWidth =
            width > 0
            ? Swift.min(census.routedExperts, Swift.max(census.expertsPerToken, width)) : 0
        let miss = cost.hitCurve.missRate(width: clampedWidth, routedExperts: census.routedExperts)
        let ioSeconds =
            Double(census.expertReadBytesPerToken) * miss / cost.readRateBytesPerSecond
        if clampedWidth == 0 {
            return cost.computeSecondsPerPass + ioSeconds
        }
        let headroom = availableHeadroomBytes(after: plan)
        guard headroom > 0 else { return .infinity }
        let heldBytes = census.heldExpertBytes(width: clampedWidth)
        let headroomShare = Double(heldBytes) / Double(headroom)
        let computeWithPressure =
            cost.computeSecondsPerPass * (1.0 + cost.headroomPressureWeight * headroomShare)
        return computeWithPressure + ioSeconds
    }

    /// Optimal held width minimizing ``predictedPassSeconds(width:after:census:)``
    /// across `0` and `census.expertsPerToken...census.routedExperts`.
    /// Returns `nil` when ``costProfile`` is nil or invalid.
    public func adaptiveWidth(
        after plan: Qwen4MemoryPlan, census: Qwen4ByteCensus
    ) -> Int? {
        guard let cost = costProfile, cost.isValid else { return nil }
        let minWidth = census.expertsPerToken
        let maxWidth = census.routedExperts
        guard minWidth > 0, minWidth <= maxWidth else { return 0 }
        guard availableHeadroomBytes(after: plan) > 0 else { return 0 }
        guard var bestTime = predictedPassSeconds(width: 0, after: plan, census: census) else {
            return nil
        }
        var bestWidth = 0
        for width in minWidth...maxWidth {
            guard let time = predictedPassSeconds(width: width, after: plan, census: census) else {
                continue
            }
            if time < bestTime {
                bestTime = time
                bestWidth = width
            }
        }
        return bestWidth
    }

    /// The device's own terms: its physical memory and the per-process limit
    /// the system enforces.
    public struct Device: Codable, Equatable, Sendable {
        public var physicalMemoryBytes: UInt64
        public var processLimitBytes: UInt64?

        public init(physicalMemoryBytes: UInt64, processLimitBytes: UInt64?) {
            self.physicalMemoryBytes = physicalMemoryBytes
            self.processLimitBytes = processLimitBytes
        }

        /// The running device's: its memory, and the limit read at launch.
        public static var running: Device {
            Device(
                physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory,
                processLimitBytes: StatedDeviceCeiling.runningProcessLimitBytes)
        }
    }

    /// `device`'s terms at `entryFootprintBytes`.
    public init(
        device: Device, entryFootprintBytes: UInt64, availableAtStartBytes: UInt64? = nil,
        mappedBytesStayResident: Bool = true, costProfile: Qwen4HeldCostProfile? = nil
    ) {
        self.init(
            physicalMemoryBytes: device.physicalMemoryBytes,
            processLimitBytes: device.processLimitBytes, entryFootprintBytes: entryFootprintBytes,
            availableAtStartBytes: availableAtStartBytes,
            mappedBytesStayResident: mappedBytesStayResident,
            costProfile: costProfile)
    }

    /// The running device's terms, at `entryFootprintBytes`: by default the
    /// held conversation's floor when one is held, otherwise the footprint
    /// now (what the dial sees before a turn). Mapped weights stay resident
    /// as the run's lock setting keeps them (``Qwen4WeightLockSetting``):
    /// the product's runs set no wired limit
    /// (``Qwen4WiredMemory/recommendedLimitBytes(pinnedBytes:heldExpertBytes:mlxCacheBytes:holdsRoutedExperts:residencyCeilingBytes:budgetBytes:isGPU:optIn:)``
    /// without `optIn`).
    public static func running(
        entryFootprintBytes: UInt64? = nil,
        mappedBytesStayResident: Bool = Qwen4WeightLockSetting.isEnabled(),
        costProfile: Qwen4HeldCostProfile? = nil
    ) -> Qwen4HeldExpertRule {
        let footprint = ProcessFootprint.current()
        let entry =
            entryFootprintBytes ?? Qwen4HeldConversations.heldEntryFootprintBytes
            ?? footprint?.footprintBytes ?? 0
        return Qwen4HeldExpertRule(
            device: .running, entryFootprintBytes: entry,
            availableAtStartBytes: footprint?.availableBytes,
            mappedBytesStayResident: mappedBytesStayResident,
            costProfile: costProfile)
    }
}

/// Model-specific per-layer expert cache hit curve: fraction of routed experts
/// held per layer (`width / routedExperts`) mapped to steady-state hit rate.
///
/// The curve is a property of the model's routing distribution rather than any
/// device (`docs/design/speedup-100x.md` idea 7). Piecewise-linear interpolation
/// over normalized width fractions lets the same representation apply cleanly to
/// both real 256-expert models and smaller test fixtures.
public struct Qwen4ExpertHitCurve: Codable, Equatable, Sendable {
    public struct Point: Codable, Equatable, Sendable {
        public var fraction: Double
        public var hitRate: Double

        public init(fraction: Double, hitRate: Double) {
            self.fraction = fraction
            self.hitRate = hitRate
        }
    }

    public var points: [Point]

    public init(points: [Point]) {
        self.points = points.sorted { $0.fraction < $1.fraction }
    }

    /// Measured per-layer LRU/SLRU replay curve for Qwen4-35B-A3B (256 routed
    /// experts, top-8, 199 decode tokens; `docs/experiments/2026-12-05-qwen4-expert-pool.md`).
    public static let qwen4Default = Qwen4ExpertHitCurve(points: [
        Point(fraction: 0.0 / 256.0, hitRate: 0.000),
        Point(fraction: 8.0 / 256.0, hitRate: 0.440),
        Point(fraction: 12.0 / 256.0, hitRate: 0.516),
        Point(fraction: 16.0 / 256.0, hitRate: 0.589),
        Point(fraction: 24.0 / 256.0, hitRate: 0.676),
        Point(fraction: 32.0 / 256.0, hitRate: 0.731),
        Point(fraction: 48.0 / 256.0, hitRate: 0.802),
        Point(fraction: 64.0 / 256.0, hitRate: 0.847),
        Point(fraction: 96.0 / 256.0, hitRate: 0.900),
        Point(fraction: 128.0 / 256.0, hitRate: 0.931),
        Point(fraction: 160.0 / 256.0, hitRate: 0.956),
        Point(fraction: 192.0 / 256.0, hitRate: 0.971),
        Point(fraction: 224.0 / 256.0, hitRate: 0.978),
        Point(fraction: 256.0 / 256.0, hitRate: 0.980),
    ])

    /// Interpolated hit rate in `[0, 1]` for holding `width` of `routedExperts`.
    public func hitRate(width: Int, routedExperts: Int) -> Double {
        guard width > 0, routedExperts > 0, !points.isEmpty else { return 0 }
        let fraction = Swift.min(1.0, Swift.max(0.0, Double(width) / Double(routedExperts)))
        if fraction <= points[0].fraction {
            return Swift.min(1.0, Swift.max(0.0, points[0].hitRate))
        }
        for index in 1..<points.count {
            let right = points[index]
            if fraction <= right.fraction {
                let left = points[index - 1]
                let span = right.fraction - left.fraction
                let t = span > 0 ? (fraction - left.fraction) / span : 1.0
                let value = left.hitRate + t * (right.hitRate - left.hitRate)
                return Swift.min(1.0, Swift.max(0.0, value))
            }
        }
        return Swift.min(1.0, Swift.max(0.0, points.last?.hitRate ?? 0))
    }

    /// Interpolated miss rate (`1 - hitRate`) in `[0, 1]`.
    public func missRate(width: Int, routedExperts: Int) -> Double {
        Swift.max(0.0, 1.0 - hitRate(width: width, routedExperts: routedExperts))
    }
}

/// Device-measured performance terms used to choose the adaptive held-expert
/// width (`docs/design/speedup-100x.md` idea 7).
///
/// Minimizes predicted pass time
/// `T(w) = computeSecondsPerPass * (1 + headroomPressureWeight * heldBytes(w) / headroomBytes) + expertReadBytesPerToken * missRate(w) / readRateBytesPerSecond`.
/// Because `heldBytes(w)` is non-decreasing in `w`, the argmin is guaranteed
/// monotonically non-decreasing in memory headroom and I/O-to-compute ratio
/// (and monotonically non-increasing in `readRateBytesPerSecond` and
/// `computeSecondsPerPass`).
public struct Qwen4HeldCostProfile: Codable, Equatable, Sendable {
    public static let defaultHeadroomPressureWeight: Double = 0.15

    /// Measured storage or cache read bandwidth in bytes/second.
    public var readRateBytesPerSecond: Double
    /// Measured or estimated base compute duration per decode pass in seconds
    /// (excluding missed-expert I/O wait).
    public var computeSecondsPerPass: Double
    /// Dimensionless compute/residency pressure slope as held pool consumes
    /// available device memory headroom.
    public var headroomPressureWeight: Double
    /// Model routing hit curve.
    public var hitCurve: Qwen4ExpertHitCurve

    public init(
        readRateBytesPerSecond: Double,
        computeSecondsPerPass: Double,
        headroomPressureWeight: Double = defaultHeadroomPressureWeight,
        hitCurve: Qwen4ExpertHitCurve = .qwen4Default
    ) {
        self.readRateBytesPerSecond = readRateBytesPerSecond
        self.computeSecondsPerPass = computeSecondsPerPass
        self.headroomPressureWeight = headroomPressureWeight
        self.hitCurve = hitCurve
    }

    /// Whether every numeric input is finite and in its valid domain.
    public var isValid: Bool {
        readRateBytesPerSecond.isFinite && readRateBytesPerSecond > 0
            && computeSecondsPerPass.isFinite && computeSecondsPerPass > 0
            && headroomPressureWeight.isFinite && headroomPressureWeight >= 0
    }

    /// Ratio of full-miss I/O time to base compute time: larger means more
    /// storage-bandwidth-bound.
    public func ioToComputeRatio(expertReadBytesPerToken: UInt64) -> Double {
        guard isValid else { return 0 }
        return (Double(expertReadBytesPerToken) / readRateBytesPerSecond) / computeSecondsPerPass
    }
}

/// The held width a plan took and why: the width each bound allows and the
/// one that set it (``Qwen4HeldExpertRule``).
public struct Qwen4HeldWidthChoice: Codable, Equatable, Sendable {
    public enum Bound: String, Codable, Sendable {
        /// The budget funds no more.
        case budget
        /// The rule's margin allows no more (none, when it allows not even
        /// one token's experts).
        case margin
        /// The adaptive cost model (memory headroom, read rate, compute cost,
        /// and hit curve) chose a narrower optimal width.
        case adaptive
        /// The GPU's residency ceiling or its largest buffer allows no more.
        case device
        /// A width set by hand, within what the budget and the device allow.
        case stated
        /// Every routed expert is held.
        case everyExpert
        /// The budget funds not even one token's experts.
        case none
    }

    /// The widest the budget funds (under the device's ceilings too).
    public let budgetWidth: Int
    /// The widest the rule's margin allows; nil without a rule.
    public let marginWidth: Int?
    /// The widest the device's GPU ceilings allow, whatever the budget.
    public let deviceWidth: Int
    /// A width set by hand; nil for the automatic width.
    public let statedWidth: Int?
    /// The width selected by the adaptive cost model; nil without a cost profile.
    public let adaptiveWidth: Int?
    public let width: Int
    public let bound: Bound
    /// The rule the margin came from; nil without one.
    public let rule: Qwen4HeldExpertRule?

    public init(
        budgetWidth: Int, marginWidth: Int?, deviceWidth: Int, statedWidth: Int?, width: Int,
        bound: Bound, rule: Qwen4HeldExpertRule?, adaptiveWidth: Int? = nil
    ) {
        self.budgetWidth = budgetWidth
        self.marginWidth = marginWidth
        self.deviceWidth = deviceWidth
        self.statedWidth = statedWidth
        self.adaptiveWidth = adaptiveWidth
        self.width = width
        self.bound = bound
        self.rule = rule
    }

    /// The record's form.
    public var record: RunHeldExpertRule {
        RunHeldExpertRule(
            physicalMemoryBytes: rule?.physicalMemoryBytes ?? 0,
            processLimitBytes: rule?.processLimitBytes,
            entryFootprintBytes: rule?.entryFootprintBytes ?? 0,
            availableAtStartBytes: rule?.availableAtStartBytes,
            marginBytes: rule?.marginBytes ?? 0, ceilingBytes: rule?.ceilingBytes ?? 0,
            budgetWidth: budgetWidth, marginWidth: marginWidth, deviceWidth: deviceWidth,
            statedWidth: statedWidth, width: width, bound: bound.rawValue,
            deviceMemoryBytes: rule?.deviceBytes,
            marginDivisor: rule.map { _ in Qwen4HeldExpertRule.marginDivisor },
            adaptiveWidth: adaptiveWidth)
    }
}

extension Qwen4MemoryPlan {
    /// The held width a plan at ``Qwen4MemoryRung/layerDenseAndHead`` holding
    /// none (`plan`) takes: the least of the widest the budget funds, the
    /// widest `rule` allows, the adaptive cost model's optimal width (when
    /// supplied), and the widest the device's GPU ceilings allow;
    /// or `statedWidth` (one token's experts at least) where the budget and
    /// the device allow it, else the widest they do. Each width is
    /// ``largestHeldWidth(after:census:config:policy:budgetBytes:previousHeldExpertsPerLayer:)``
    /// at its own ceiling, so a resize transient is priced in all of them.
    public static func heldWidthChoice(
        after plan: Qwen4MemoryPlan, census: Qwen4ByteCensus, config: Qwen4Config,
        policy: Qwen4MemoryPolicy, budgetBytes: UInt64, rule: Qwen4HeldExpertRule?,
        statedWidth: Int? = nil, previousHeldExpertsPerLayer: Int = 0
    ) -> Qwen4HeldWidthChoice {
        func widest(_ ceiling: UInt64) -> Int {
            largestHeldWidth(
                after: plan, census: census, config: config, policy: policy,
                budgetBytes: ceiling, previousHeldExpertsPerLayer: previousHeldExpertsPerLayer) ?? 0
        }
        let budget = widest(budgetBytes)
        let device = widest(.max)
        // The margin counts the mapped bytes that stay resident; the budget
        // and the device count what they count (``Qwen4HeldExpertRule``).
        let margin = rule.map {
            widest($0.marginCeilingBytes(mappedBytes: plan.mappedResidentBytes))
        }
        let adaptive = rule?.adaptiveWidth(after: plan, census: census)
        if let statedWidth, statedWidth > 0 {
            let stated = heldWidth(statedWidth, census: census)
            let width = Swift.min(stated, budget)
            let bound: Qwen4HeldWidthChoice.Bound =
                width == 0 ? .none : width == stated ? .stated : budget < device ? .budget : .device
            return Qwen4HeldWidthChoice(
                budgetWidth: budget, marginWidth: margin, deviceWidth: device,
                statedWidth: stated, width: width, bound: bound, rule: rule,
                adaptiveWidth: adaptive)
        }
        let marginLimit = margin ?? .max
        let adaptiveLimit = adaptive ?? .max
        let width = Swift.min(budget, Swift.min(marginLimit, adaptiveLimit))
        let bound: Qwen4HeldWidthChoice.Bound
        if width == 0 {
            if let adaptive, adaptive == 0, budget > 0, marginLimit > 0 {
                bound = .adaptive
            } else if let margin, margin == 0, budget > 0 {
                bound = .margin
            } else {
                bound = .none
            }
        } else if let adaptive, adaptive < budget, adaptive <= marginLimit {
            bound = .adaptive
        } else if let margin, margin < budget {
            bound = .margin
        } else if width == census.routedExperts {
            bound = .everyExpert
        } else if budget < device {
            bound = .budget
        } else {
            bound = .device
        }
        return Qwen4HeldWidthChoice(
            budgetWidth: budget, marginWidth: margin, deviceWidth: device, statedWidth: nil,
            width: width, bound: bound, rule: rule, adaptiveWidth: adaptive)
    }
}

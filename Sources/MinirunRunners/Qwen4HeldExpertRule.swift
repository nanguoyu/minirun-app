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
/// A held width is allowed by the margin when its plan requires at most
/// ``ceilingBytes``, the device's memory less the entry footprint and the
/// margin, less what of the plan is mapped and stays resident
/// (``marginCeilingBytes(mappedBytes:)``). Nothing else moves: the rung, the
/// refusal and the longest conversation are the budget's.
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

    public init(
        physicalMemoryBytes: UInt64, processLimitBytes: UInt64?, entryFootprintBytes: UInt64,
        availableAtStartBytes: UInt64? = nil, mappedBytesStayResident: Bool = true
    ) {
        self.physicalMemoryBytes = physicalMemoryBytes
        self.processLimitBytes = processLimitBytes
        self.entryFootprintBytes = entryFootprintBytes
        self.availableAtStartBytes = availableAtStartBytes
        self.mappedBytesStayResident = mappedBytesStayResident
    }

    /// What the rule keeps available: a quarter of the device's memory.
    public var marginBytes: UInt64 { deviceBytes / Self.marginDivisor }

    /// The device's memory for this process: its limit, never more than
    /// physical memory.
    public var deviceBytes: UInt64 {
        Swift.min(processLimitBytes ?? physicalMemoryBytes, physicalMemoryBytes)
    }

    /// The most a plan may require with the margin kept: the device's memory
    /// less the entry footprint and the margin; 0 when that is negative.
    public var ceilingBytes: UInt64 {
        let taken = entryFootprintBytes.addingReportingOverflow(marginBytes)
        guard !taken.overflow, deviceBytes > taken.partialValue else { return 0 }
        return deviceBytes - taken.partialValue
    }

    /// The most a plan may require with the margin kept when `mappedBytes`
    /// of it are mapped clean outside its footprint: ``ceilingBytes`` less
    /// them when they stay resident (``mappedBytesStayResident``), else
    /// ``ceilingBytes``; 0 when that is negative.
    public func marginCeilingBytes(mappedBytes: UInt64) -> UInt64 {
        guard mappedBytesStayResident else { return ceilingBytes }
        return ceilingBytes > mappedBytes ? ceilingBytes - mappedBytes : 0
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
        mappedBytesStayResident: Bool = true
    ) {
        self.init(
            physicalMemoryBytes: device.physicalMemoryBytes,
            processLimitBytes: device.processLimitBytes, entryFootprintBytes: entryFootprintBytes,
            availableAtStartBytes: availableAtStartBytes,
            mappedBytesStayResident: mappedBytesStayResident)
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
        mappedBytesStayResident: Bool = Qwen4WeightLockSetting.isEnabled()
    ) -> Qwen4HeldExpertRule {
        let footprint = ProcessFootprint.current()
        let entry =
            entryFootprintBytes ?? Qwen4HeldConversations.heldEntryFootprintBytes
            ?? footprint?.footprintBytes ?? 0
        return Qwen4HeldExpertRule(
            device: .running, entryFootprintBytes: entry,
            availableAtStartBytes: footprint?.availableBytes,
            mappedBytesStayResident: mappedBytesStayResident)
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
    public let width: Int
    public let bound: Bound
    /// The rule the margin came from; nil without one.
    public let rule: Qwen4HeldExpertRule?

    public init(
        budgetWidth: Int, marginWidth: Int?, deviceWidth: Int, statedWidth: Int?, width: Int,
        bound: Bound, rule: Qwen4HeldExpertRule?
    ) {
        self.budgetWidth = budgetWidth
        self.marginWidth = marginWidth
        self.deviceWidth = deviceWidth
        self.statedWidth = statedWidth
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
            marginDivisor: rule.map { _ in Qwen4HeldExpertRule.marginDivisor })
    }
}

extension Qwen4MemoryPlan {
    /// The held width a plan at ``Qwen4MemoryRung/layerDenseAndHead`` holding
    /// none (`plan`) takes: the least of the widest the budget funds, the
    /// widest `rule` allows and the widest the device's GPU ceilings allow;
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
        if let statedWidth, statedWidth > 0 {
            let stated = heldWidth(statedWidth, census: census)
            let width = Swift.min(stated, budget)
            let bound: Qwen4HeldWidthChoice.Bound =
                width == 0 ? .none : width == stated ? .stated : budget < device ? .budget : .device
            return Qwen4HeldWidthChoice(
                budgetWidth: budget, marginWidth: margin, deviceWidth: device,
                statedWidth: stated, width: width, bound: bound, rule: rule)
        }
        let width = Swift.min(budget, margin ?? .max)
        let bound: Qwen4HeldWidthChoice.Bound
        if let margin, margin < budget {
            bound = .margin
        } else if width == 0 {
            bound = .none
        } else if width == census.routedExperts {
            bound = .everyExpert
        } else if budget < device {
            bound = .budget
        } else {
            bound = .device
        }
        return Qwen4HeldWidthChoice(
            budgetWidth: budget, marginWidth: margin, deviceWidth: device, statedWidth: nil,
            width: width, bound: bound, rule: rule)
    }
}

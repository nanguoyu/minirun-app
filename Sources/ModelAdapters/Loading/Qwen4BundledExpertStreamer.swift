import Foundation
import MLX
import MLXBridge
import StorageCore

/// Thin Qwen4 adapter over the parameterized Layer 2 ``BundledExpertStreamer``.
public final class Qwen4BundledExpertStreamer: @unchecked Sendable {
    private let inner: BundledExpertStreamer

    public var slots: Int { inner.slots }
    public var queueDepth: Int { inner.queueDepth }
    public var verifiesTileDigests: Bool { inner.verifiesTileDigests }
    public var bypassesFileCache: Bool { inner.bypassesFileCache }
    public var usesUBCVictimCache: Bool { inner.usesUBCVictimCache }
    public var readerQoS: DispatchQoS { inner.readerQoS }
    public var fileOpens: Int { inner.fileOpens }
    public var cachedFileOpens: Int { inner.cachedFileOpens }
    public var fileCacheBypassedDescriptors: Int { inner.fileCacheBypassedDescriptors }
    public var bundleReads: Int { inner.bundleReads }
    public var ubcVictimCacheStats: Qwen4UBCVictimCacheStats { inner.ubcVictimCacheStats }

    public var countingPhase: DeepSeekV41ExpertCountingPhase {
        get { inner.countingPhase }
        set { inner.countingPhase = newValue }
    }

    public init(
        container: Qwen4Container,
        slots: Int,
        queueDepth: Int,
        verifiesTileDigests: Bool,
        readAccounting: DeepSeekV4ReadAccounting,
        readTimings: DeepSeekV41ExpertReadTimings? = nil,
        bypassesFileCache: Bool = false,
        usesUBCVictimCache: Bool = false,
        ubcVictimCacheConfiguration: Qwen4UBCVictimCache.Configuration? = nil,
        readerQoS: DispatchQoS = Qwen4ExpertStore.defaultReaderQoS()
    ) {
        var units = [BundledExpertStreamer.BundleUnit]()
        for (layer, unit) in container.routedExpertUnits.enumerated() {
            if let layout = container.expertBundles[unit],
                let file = container.manifest.bundleFile(unit: unit)
            {
                units.append(
                    BundledExpertStreamer.BundleUnit(
                        unit: unit, layer: layer, layout: layout,
                        reference: container.reference(file.path)))
            }
        }
        self.inner = BundledExpertStreamer(
            bundles: units,
            fileAccess: container.fileAccess,
            slots: slots,
            queueDepth: queueDepth,
            verifiesTileDigests: verifiesTileDigests,
            readAccounting: readAccounting,
            readTimings: readTimings,
            bypassesFileCache: bypassesFileCache,
            usesUBCVictimCache: usesUBCVictimCache,
            ubcVictimCacheConfiguration: ubcVictimCacheConfiguration,
            readerQoS: readerQoS)
    }

    public func tileCounts(_ phase: DeepSeekV41ExpertCountingPhase) -> DeepSeekV41ExpertTileCounts {
        inner.tileCounts(phase)
    }

    public func takeReadWindow() -> Qwen4ExpertReadWindow {
        inner.takeReadWindow()
    }

    public func shutdown() {
        inner.shutdown()
    }

    func openDescriptorsSnapshot() -> (primary: [Int32], cached: [Int32]) {
        inner.openDescriptorsSnapshot()
    }

    public func prefetch(unit: String, experts: [Int]) throws {
        try inner.prefetch(unit: unit, experts: experts)
    }

    func stacks(
        unit: String, experts: [Int], profile: Qwen4DecodeProfile? = nil,
        clock: Qwen4PassClock? = nil
    ) throws -> (stacks: Qwen4MoE.ExpertStacks, slot: [Int: Int32]) {
        let timed = profile != nil || clock != nil
        let result = try inner.stacks(
            unit: unit, experts: experts,
            onWait: timed ? { waited in
                profile?.countTileRequests(Qwen4ExpertProjection.allCases.count * experts.count)
                profile?.carve(.expertWait, nanoseconds: waited)
                clock?.add(\.expertWaitSeconds, nanoseconds: waited)
            } : nil,
            onAdopt: timed ? { adoptNs in
                profile?.carve(.expertCopy, nanoseconds: adoptNs)
                clock?.add(\.expertCopySeconds, nanoseconds: adoptNs)
            } : nil)
        return (try result.stacks.asQwen4Stacks(), result.slot)
    }
}

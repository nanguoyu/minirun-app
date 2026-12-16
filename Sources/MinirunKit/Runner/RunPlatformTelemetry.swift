import Foundation

/// Metal GPU capability snapshot carried in run summaries and NDJSON run
/// records for telemetry only (`DECISIONS.md` entry 3: never used to gate or
/// cap execution by device model).
///
/// Lives in `MinirunKit` as a pure Foundation/Codable value type because
/// `MinirunKit` links neither Metal nor MLX.
public struct MetalCapabilities: Sendable, Codable, Equatable {
    public let gpuName: String
    public let supportsApple9: Bool
    public let supportsApple10: Bool
    public let recommendedMaxWorkingSetBytes: UInt64
    public let architectureName: String?

    public init(
        gpuName: String,
        supportsApple9: Bool,
        supportsApple10: Bool,
        recommendedMaxWorkingSetBytes: UInt64,
        architectureName: String?
    ) {
        self.gpuName = gpuName
        self.supportsApple9 = supportsApple9
        self.supportsApple10 = supportsApple10
        self.recommendedMaxWorkingSetBytes = recommendedMaxWorkingSetBytes
        self.architectureName = architectureName
    }
}

/// Cumulative Dual-FD Selective UBC Victim Cache telemetry for one run turn,
/// carried in ``RunSummary`` and NDJSON run records.
public struct RunUBCVictimCacheStats: Sendable, Codable, Equatable {
    public let enabled: Bool
    public let ghostHits: Int
    public let cachedReads: Int
    public let nocacheReads: Int
    public let breakerTrips: Int
    public let circuitBreakerActive: Bool
    public let cachedFileOpens: Int
    public let peakCompressedBytes: UInt64?

    public init(
        enabled: Bool,
        ghostHits: Int,
        cachedReads: Int,
        nocacheReads: Int,
        breakerTrips: Int,
        circuitBreakerActive: Bool,
        cachedFileOpens: Int,
        peakCompressedBytes: UInt64? = nil
    ) {
        self.enabled = enabled
        self.ghostHits = ghostHits
        self.cachedReads = cachedReads
        self.nocacheReads = nocacheReads
        self.breakerTrips = breakerTrips
        self.circuitBreakerActive = circuitBreakerActive
        self.cachedFileOpens = cachedFileOpens
        self.peakCompressedBytes = peakCompressedBytes
    }

    public var totalReads: Int { cachedReads + nocacheReads }

    public var ghostHitRate: Double {
        totalReads > 0 ? Double(ghostHits) / Double(totalReads) : 0
    }
}

/// Host and GPU inter-command-buffer gap breakdown for native held walks,
/// carried on ``RunPhaseSummary`` and aggregated on ``RunSummary`` and NDJSON
/// run records.
public struct RunWalkGaps: Sendable, Codable, Equatable {
    public let buffers: Int
    public let gaps: Int
    public let gpuIdleSeconds: Double
    public let waits: Int
    public let wakeSeconds: Double
    public let settleSeconds: Double
    public let routingSeconds: Double
    public let prefetchSeconds: Double
    public let operandSeconds: Double
    public let bindSeconds: Double
    public let hitsSeconds: Double
    public let pleSeconds: Double
    public let encodeSeconds: Double
    public let commitSeconds: Double
    public let aheadBuffers: Int
    public let aheadSeconds: Double
    public let launchSeconds: Double

    public init(
        buffers: Int = 0,
        gaps: Int = 0,
        gpuIdleSeconds: Double = 0,
        waits: Int = 0,
        wakeSeconds: Double = 0,
        settleSeconds: Double = 0,
        routingSeconds: Double = 0,
        prefetchSeconds: Double = 0,
        operandSeconds: Double = 0,
        bindSeconds: Double = 0,
        hitsSeconds: Double = 0,
        pleSeconds: Double = 0,
        encodeSeconds: Double = 0,
        commitSeconds: Double = 0,
        aheadBuffers: Int = 0,
        aheadSeconds: Double = 0,
        launchSeconds: Double = 0
    ) {
        self.buffers = buffers
        self.gaps = gaps
        self.gpuIdleSeconds = gpuIdleSeconds
        self.waits = waits
        self.wakeSeconds = wakeSeconds
        self.settleSeconds = settleSeconds
        self.routingSeconds = routingSeconds
        self.prefetchSeconds = prefetchSeconds
        self.operandSeconds = operandSeconds
        self.bindSeconds = bindSeconds
        self.hitsSeconds = hitsSeconds
        self.pleSeconds = pleSeconds
        self.encodeSeconds = encodeSeconds
        self.commitSeconds = commitSeconds
        self.aheadBuffers = aheadBuffers
        self.aheadSeconds = aheadSeconds
        self.launchSeconds = launchSeconds
    }

    public func adding(_ other: RunWalkGaps) -> RunWalkGaps {
        RunWalkGaps(
            buffers: buffers + other.buffers,
            gaps: gaps + other.gaps,
            gpuIdleSeconds: gpuIdleSeconds + other.gpuIdleSeconds,
            waits: waits + other.waits,
            wakeSeconds: wakeSeconds + other.wakeSeconds,
            settleSeconds: settleSeconds + other.settleSeconds,
            routingSeconds: routingSeconds + other.routingSeconds,
            prefetchSeconds: prefetchSeconds + other.prefetchSeconds,
            operandSeconds: operandSeconds + other.operandSeconds,
            bindSeconds: bindSeconds + other.bindSeconds,
            hitsSeconds: hitsSeconds + other.hitsSeconds,
            pleSeconds: pleSeconds + other.pleSeconds,
            encodeSeconds: encodeSeconds + other.encodeSeconds,
            commitSeconds: commitSeconds + other.commitSeconds,
            aheadBuffers: aheadBuffers + other.aheadBuffers,
            aheadSeconds: aheadSeconds + other.aheadSeconds,
            launchSeconds: launchSeconds + other.launchSeconds)
    }
}

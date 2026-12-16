import Foundation

/// What the device's GPU does at most, timed on the GPU so that a pass's
/// dispatches (``RunDispatchProfile``) can be read against it: a plain read
/// of memory the run already holds, and fused multiply-adds in FP32, in FP16
/// and in both interleaved. Qwen4's native pass makes it once a reply, after
/// the reply's last decode step (``RunDecodePass/readProbe``).
public struct RunReadProbe: Sendable, Codable, Equatable {
    /// Bytes each read repeat read; no repeat read a byte another one read.
    public let bytes: Int
    /// The read's repeats, in the order they ran.
    public let repeats: [Repeat]
    /// GPU seconds of the FP32 kernel run before the FMA rounds, about 20 ms,
    /// so the rounds start at the clock a busy GPU keeps.
    public let fmaWarmUpSeconds: Double
    /// The FMA kernels, FP32, FP16 and both; a kernel's repeat `r` ran in
    /// round `r`, the three kernels' order rotated each round.
    public let fma: [FMA]
    /// Each round's FP16 and interleaved rates over its FP32 rate.
    public let fmaRounds: [FMARound]

    public struct Repeat: Sendable, Codable, Equatable {
        /// `gpuEndTime - gpuStartTime` of the repeat's command buffer.
        public let gpuSeconds: Double
        /// ``RunReadProbe/bytes`` over ``gpuSeconds``, in 10^9 bytes a
        /// second; absent for a time that is not positive.
        public let gigabytesPerSecond: Double?
    }

    /// One kernel of chains of FMAs, eight chains a thread and a precision,
    /// none waiting on another, each repeat a command buffer.
    public struct FMA: Sendable, Codable, Equatable {
        public enum Precision: String, Sendable, Codable, CaseIterable {
            case float, half
            /// The FP32 and FP16 chains interleaved in one kernel.
            case floatAndHalf
        }

        public let precision: Precision
        /// FMAs each repeat made, a lane's FMA counted once; both
        /// precisions' for ``Precision/floatAndHalf``.
        public let fmas: Int
        public let repeats: [Repeat]
        /// The median of the repeats' rates.
        public let medianGigaFMAsPerSecond: Double?

        public struct Repeat: Sendable, Codable, Equatable {
            public let gpuSeconds: Double
            /// ``FMA/fmas`` over ``gpuSeconds``, in 10^9 a second; absent
            /// for a time that is not positive.
            public let gigaFMAsPerSecond: Double?
        }

        public init(precision: Precision, fmas: Int, gpuSeconds: [Double]) {
            self.precision = precision
            self.fmas = fmas
            repeats = gpuSeconds.map { Repeat(gpuSeconds: $0, gigaFMAsPerSecond: rate(fmas, $0)) }
            let rates = repeats.compactMap(\.gigaFMAsPerSecond).sorted()
            medianGigaFMAsPerSecond =
                rates.isEmpty ? nil : (rates[(rates.count - 1) / 2] + rates[rates.count / 2]) / 2
        }
    }

    /// One round's rates over its FP32 rate; absent where either is.
    public struct FMARound: Sendable, Codable, Equatable {
        public let halfOverFloat: Double?
        /// With both precisions' FMAs counted: 2 where the FP16 chains run
        /// beside the FP32 ones at no cost, less where they share the lanes.
        public let bothOverFloat: Double?
    }

    public init(bytes: Int, gpuSeconds: [Double], fmaWarmUpSeconds: Double, fma: [FMA]) {
        self.bytes = bytes
        repeats = gpuSeconds.map { Repeat(gpuSeconds: $0, gigabytesPerSecond: rate(bytes, $0)) }
        self.fmaWarmUpSeconds = fmaWarmUpSeconds
        self.fma = fma
        func rates(_ precision: FMA.Precision) -> [Double?] {
            fma.first { $0.precision == precision }?.repeats.map(\.gigaFMAsPerSecond) ?? []
        }
        let float = rates(.float)
        let (half, both) = (rates(.half), rates(.floatAndHalf))
        func over(_ rates: [Double?], _ round: Int) -> Double? {
            guard round < rates.count, let rate = rates[round], let base = float[round], base > 0 else { return nil }
            return rate / base
        }
        fmaRounds = float.indices.map { FMARound(halfOverFloat: over(half, $0), bothOverFloat: over(both, $0)) }
    }
}

/// A short FP32 FMA chain the GPU ran right after a decode pass, outside the
/// pass's seconds (``RunPhaseSummary/fmaSample``): its rate follows the
/// GPU's clock, which a device's record does not otherwise show.
public struct RunFMASample: Sendable, Codable, Equatable {
    public let fmas: Int
    /// `gpuEndTime - gpuStartTime` of its command buffer.
    public let gpuSeconds: Double
    /// ``fmas`` over ``gpuSeconds``, in 10^9 a second; absent for a time
    /// that is not positive.
    public let gigaFMAsPerSecond: Double?
    /// The host's wall seconds from submitting the chain to having waited
    /// for it, which a reply's token seconds leave out; absent in records
    /// written before it was measured.
    public let hostSeconds: Double?

    public init(fmas: Int, gpuSeconds: Double, hostSeconds: Double? = nil) {
        self.fmas = fmas
        self.gpuSeconds = gpuSeconds
        gigaFMAsPerSecond = rate(fmas, gpuSeconds)
        self.hostSeconds = hostSeconds
    }
}

/// `amount` over `seconds` in 10^9 a second, for a positive time.
private func rate(_ amount: Int, _ seconds: Double) -> Double? {
    seconds.isFinite && seconds > 0 ? Double(amount) / seconds / 1e9 : nil
}

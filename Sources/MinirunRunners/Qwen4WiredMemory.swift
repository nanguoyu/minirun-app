import Foundation
import MLX
import ModelAdapters

/// Manages MLX's Metal `MTLResidencySet` wired-memory limit for a Qwen4 run
/// through ``MLX/WiredMemoryTicket`` and ``MLX/WiredMemoryManager``.
///
/// Without a wired limit, MLX leaves `ResidencySet::capacity_` at 0 so every
/// Metal buffer stays in MLX's unwired set. When `capacity_` is non-zero, MLX's
/// `MetalAllocator::make_buffer` and `release` call `ResidencySet::insert` and
/// `erase` -> `MTLResidencySet.commit()` on every transient per-pass buffer
/// while headroom remains. Real-device runs on build `2026121101` (iPhone 16 Pro)
/// showed that this `commit()` churn regresses held-expert decode latency too
/// (`gpuWait` 109-131 ms -> 180-363 ms/pass), while `mlock` + `F_NOCACHE` +
/// clean file-backed `mmap` already hold decode compressed memory near zero
/// (`0.00-0.06 GB`). Automatic sizing therefore defaults to `0` for both
/// streaming and held-expert runs; callers can still opt in explicitly for
/// experiments (`optIn: true` or `MINIRUN_QWEN4_WIRED_LIMIT=1|<bytes>`).
public enum Qwen4WiredMemory {
    /// Policy shared across Qwen4 tickets so concurrent callers coordinate
    /// cleanly through ``WiredMemoryManager/shared``.
    public static let policy = WiredMaxPolicy()

    /// Computes the desired wired-memory limit in bytes for a Qwen4 turn:
    /// - Returns `0` by default (`optIn == false`), on non-GPU devices, when
    ///   `residencyCeilingBytes` is nil or `0` (for example, in the iOS
    ///   Simulator or without a Metal device), or when streaming routed experts
    ///   (`holdsRoutedExperts == false`).
    /// - When explicitly opted in (`optIn == true`) and holding routed experts
    ///   across tokens (`holdsRoutedExperts == true`), covers
    ///   `pinnedBytes + heldExpertBytes + mlxCacheBytes`, clamped to
    ///   `residencyCeilingBytes` (never exceeding
    ///   `MTLDevice.recommendedMaxWorkingSetSize`) and `budgetBytes` when given.
    public static func recommendedLimitBytes(
        pinnedBytes: UInt64,
        heldExpertBytes: UInt64,
        mlxCacheBytes: UInt64,
        holdsRoutedExperts: Bool,
        residencyCeilingBytes: UInt64?,
        budgetBytes: UInt64? = nil,
        isGPU: Bool = true,
        optIn: Bool = false
    ) -> UInt64 {
        guard optIn, isGPU, holdsRoutedExperts, let ceiling = residencyCeilingBytes, ceiling > 0
        else {
            return 0
        }
        let (sum1, ov1) = pinnedBytes.addingReportingOverflow(heldExpertBytes)
        let s1 = ov1 ? UInt64.max : sum1
        let (sum2, ov2) = s1.addingReportingOverflow(mlxCacheBytes)
        let target = ov2 ? UInt64.max : sum2
        guard target > 0 else { return 0 }
        var limit = Swift.min(target, ceiling)
        if let budgetBytes {
            limit = Swift.min(limit, budgetBytes)
        }
        return limit
    }

    /// Clamps an explicit byte limit against device residency limits and any
    /// stated run budget, returning `0` on non-GPU devices or when no residency
    /// ceiling is available.
    public static func clampedLimitBytes(
        requestedBytes: UInt64,
        residencyCeilingBytes: UInt64?,
        budgetBytes: UInt64? = nil,
        isGPU: Bool = true
    ) -> UInt64 {
        guard isGPU, requestedBytes > 0, let ceiling = residencyCeilingBytes, ceiling > 0 else {
            return 0
        }
        var limit = Swift.min(requestedBytes, ceiling)
        if let budgetBytes {
            limit = Swift.min(limit, budgetBytes)
        }
        return limit
    }
}

/// Active wired-memory reservation for one synchronous Qwen4 turn or stated
/// run, backed by ``MLX/WiredMemoryTicket``. Calling ``release()`` ends the
/// ticket and restores the manager's baseline; ``deinit`` ensures cleanup if
/// a caller drops the lease without releasing it.
public final class Qwen4WiredMemoryLease: @unchecked Sendable {
    public let requestedBytes: UInt64
    public let appliedBytes: UInt64

    private let ticket: WiredMemoryTicket
    private let lock = NSLock()
    private var released = false

    private init(ticket: WiredMemoryTicket, requestedBytes: UInt64, appliedBytes: UInt64) {
        self.ticket = ticket
        self.requestedBytes = requestedBytes
        self.appliedBytes = appliedBytes
    }

    /// Starts a ``WiredMemoryTicket`` for `bytes` (clamped safely to device
    /// limits when using ``WiredMemoryManager/shared``). Returns `nil` when
    /// `bytes == 0`.
    public static func acquire(
        bytes: UInt64,
        policy: any WiredMemoryPolicy = Qwen4WiredMemory.policy,
        manager: WiredMemoryManager = .shared
    ) -> Qwen4WiredMemoryLease? {
        var clamped = bytes
        if manager === WiredMemoryManager.shared {
            guard let ceiling = GPUResidencyLimits.current().residencyCeilingBytes, ceiling > 0
            else {
                return nil
            }
            clamped = Swift.min(clamped, ceiling)
        }
        guard clamped > 0 else { return nil }
        let size = Int(clamping: clamped)
        guard size > 0 else { return nil }
        let ticket = WiredMemoryTicket(size: size, policy: policy, manager: manager, kind: .active)
        let semaphore = DispatchSemaphore(value: 0)
        final class Box: @unchecked Sendable { var value = 0 }
        let box = Box()
        Task.detached(priority: .high) {
            box.value = await ticket.start()
            semaphore.signal()
        }
        semaphore.wait()
        return Qwen4WiredMemoryLease(
            ticket: ticket, requestedBytes: UInt64(size),
            appliedBytes: UInt64(Swift.max(0, box.value)))
    }

    /// Ends the ticket synchronously and restores the baseline when no other
    /// tickets remain active. Safe to call more than once.
    public func release() {
        let shouldEnd: Bool = lock.withLock {
            guard !released else { return false }
            released = true
            return true
        }
        guard shouldEnd else { return }
        let semaphore = DispatchSemaphore(value: 0)
        let ticket = self.ticket
        Task.detached(priority: .high) {
            _ = await ticket.end()
            semaphore.signal()
        }
        semaphore.wait()
    }

    deinit {
        let shouldEnd: Bool = lock.withLock {
            guard !released else { return false }
            released = true
            return true
        }
        if shouldEnd {
            let ticket = self.ticket
            Task.detached { _ = await ticket.end() }
        }
    }
}

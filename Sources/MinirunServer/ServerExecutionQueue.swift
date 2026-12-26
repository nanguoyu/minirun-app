import Foundation

/// Optional process-wide single-run exclusion hook so an embedding App can coordinate
/// interactive UI chats and local API server requests through one arbiter without
/// coupling `MinirunServer` to UI or runner code.
public protocol ExternalRunArbiter: Sendable {
    /// Acquire exclusive execution right. Returns an async release closure.
    /// Throw `OpenAIAPIError` (e.g. `429` or `503`) to refuse execution.
    func acquire(cancellation: LocalAPICancellationToken) async throws
        -> @Sendable () async -> Void
}

/// Bounded FIFO execution queue guaranteeing strictly one active inference run at a time,
/// immediate eviction when a queued client disconnects, and `429` rejection when full.
public actor ServerExecutionQueue {
    public struct Status: Sendable, Equatable {
        public let busy: Bool
        public let queued: Int

        public init(busy: Bool, queued: Int) {
            self.busy = busy
            self.queued = queued
        }
    }

    private struct Waiter {
        let id: UUID
        let continuation: CheckedContinuation<Void, Error>
        let cancelHandlerID: UUID
        let cancellation: LocalAPICancellationToken
    }

    public let maxQueuedRequests: Int
    private let externalArbiter: (any ExternalRunArbiter)?
    private var active = false
    private var waiters: [Waiter] = []

    public init(
        maxQueuedRequests: Int = 8,
        externalArbiter: (any ExternalRunArbiter)? = nil
    ) {
        self.maxQueuedRequests = max(0, maxQueuedRequests)
        self.externalArbiter = externalArbiter
    }

    public var status: Status {
        Status(busy: active, queued: waiters.count)
    }

    /// Execute `operation` with exclusive single-run ownership in FIFO order and await
    /// full slot release before returning.
    public func runExclusive<T: Sendable>(
        cancellation: LocalAPICancellationToken,
        _ operation: () async throws -> T
    ) async throws -> T {
        let externalRelease = try await acquire(cancellation: cancellation)
        return try await runAndRelease(externalRelease: externalRelease, operation: operation)
    }

    private func runAndRelease<T: Sendable>(
        externalRelease: (@Sendable () async -> Void)?,
        operation: () async throws -> T
    ) async throws -> T {
        do {
            let value = try await operation()
            if let externalRelease {
                await externalRelease()
            }
            releaseInternalSlot()
            return value
        } catch {
            if let externalRelease {
                await externalRelease()
            }
            releaseInternalSlot()
            throw error
        }
    }

    private func acquire(cancellation: LocalAPICancellationToken) async throws
        -> (@Sendable () async -> Void)?
    {
        if cancellation.isCancelled {
            throw CancellationError()
        }

        if active {
            guard waiters.count < maxQueuedRequests else {
                throw OpenAIAPIError.rateLimited(
                    "Server busy: request queue is full (max \(maxQueuedRequests) queued)")
            }
            let waiterID = UUID()
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                if cancellation.isCancelled {
                    continuation.resume(throwing: CancellationError())
                    return
                }
                let handlerID = cancellation.onCancel {
                    Task { await self.evictWaiter(id: waiterID) }
                }
                waiters.append(
                    Waiter(
                        id: waiterID,
                        continuation: continuation,
                        cancelHandlerID: handlerID,
                        cancellation: cancellation))
            }
        } else {
            active = true
        }

        // We now own the internal active slot. Acquire the external arbiter if configured.
        if let externalArbiter {
            do {
                let release = try await externalArbiter.acquire(cancellation: cancellation)
                if cancellation.isCancelled {
                    await release()
                    releaseInternalSlot()
                    throw CancellationError()
                }
                return release
            } catch {
                releaseInternalSlot()
                throw error
            }
        }

        if cancellation.isCancelled {
            releaseInternalSlot()
            throw CancellationError()
        }
        return nil
    }

    private func evictWaiter(id: UUID) {
        guard let index = waiters.firstIndex(where: { $0.id == id }) else { return }
        let waiter = waiters.remove(at: index)
        waiter.cancellation.removeCancelHandler(waiter.cancelHandlerID)
        waiter.continuation.resume(throwing: CancellationError())
    }

    private func releaseInternalSlot() {
        while !waiters.isEmpty {
            let next = waiters.removeFirst()
            next.cancellation.removeCancelHandler(next.cancelHandlerID)
            if next.cancellation.isCancelled {
                next.continuation.resume(throwing: CancellationError())
                continue
            }
            // Keep `active = true` and hand off ownership directly to the next FIFO waiter.
            next.continuation.resume(returning: ())
            return
        }
        active = false
    }
}

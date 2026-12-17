import Darwin
import Foundation
import Testing

@testable import StorageCore

@Suite("Layer 1 StorageCore Memory Primitives")
struct Layer1MemoryTests {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("layer1-memory-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    @Test("CleanFileMapping validates page alignment, stitches out-of-order pages, and refuses EOF overrun")
    func cleanFileMappingRoundTrip() throws {
        let page = CleanFileMapping.pageSize
        #expect(CleanFileMapping.stitchable([.init(offset: 0, bytes: page)], pageSize: page))
        #expect(!CleanFileMapping.stitchable([], pageSize: page))
        #expect(!CleanFileMapping.stitchable([.init(offset: 0, bytes: page / 2)], pageSize: page))
        #expect(!CleanFileMapping.stitchable([.init(offset: 4096, bytes: page)], pageSize: page))

        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fileURL = dir.appendingPathComponent("pages.bin")

        var bytes = [UInt8]()
        bytes.reserveCapacity(4 * page)
        for p in 0..<4 {
            bytes.append(contentsOf: repeatElement(UInt8(0x10 + p), count: page))
        }
        try Data(bytes).write(to: fileURL)

        let fd = Darwin.open(fileURL.path, O_RDONLY)
        #expect(fd >= 0)
        defer { if fd >= 0 { close(fd) } }

        // Single segment map
        let single = try CleanFileMapping.map(
            descriptor: fd, segments: [.init(offset: UInt64(2 * page), bytes: page)])
        let sUnwrapped = try #require(single)
        #expect(sUnwrapped.byteCount == page)
        #expect(sUnwrapped.pointer.load(fromByteOffset: 0, as: UInt8.self) == 0x12)
        CleanFileMapping.unmap(sUnwrapped.pointer, byteCount: sUnwrapped.byteCount)

        // Multi-segment stitched map in non-monotonic order
        let stitched = try CleanFileMapping.map(
            descriptor: fd,
            segments: [
                .init(offset: UInt64(3 * page), bytes: page),
                .init(offset: 0, bytes: page),
                .init(offset: UInt64(2 * page), bytes: page),
            ])
        let mUnwrapped = try #require(stitched)
        #expect(mUnwrapped.byteCount == 3 * page)
        #expect(mUnwrapped.pointer.load(fromByteOffset: 0, as: UInt8.self) == 0x13)
        #expect(mUnwrapped.pointer.load(fromByteOffset: page, as: UInt8.self) == 0x10)
        #expect(mUnwrapped.pointer.load(fromByteOffset: 2 * page, as: UInt8.self) == 0x12)
        CleanFileMapping.unmap(mUnwrapped.pointer, byteCount: mUnwrapped.byteCount)

        // Unaligned returns nil
        let unaligned = try CleanFileMapping.map(
            descriptor: fd, segments: [.init(offset: 0, bytes: page + 16)])
        #expect(unaligned == nil)

        // Past EOF throws StorageCoreError
        #expect(throws: StorageCoreError.self) {
            _ = try CleanFileMapping.map(
                descriptor: fd, segments: [.init(offset: UInt64(3 * page), bytes: 2 * page)])
        }
    }

    @Test("MemoryLock wires anonymous regions, coalesces F_RDADVISE, respects finite limits, and unwires on free")
    func memoryLockLifecycleAndLimits() throws {
        let page = CleanFileMapping.pageSize
        let r0 = try #require(LockableRegion.anonymous(byteCount: page, kind: "dense"))
        let r1 = try #require(LockableRegion.anonymous(byteCount: page, kind: "dense"))
        let r2 = try #require(LockableRegion.anonymous(byteCount: page, kind: "experts"))
        defer {
            r0.free()
            r1.free()
            r2.free()
        }

        // Coalescing ranges merges adjacent and overlapping spans and enforces maxBytes.
        let ranges: [FileAdviseRange] = [
            .init(reference: "a", offset: 8192, byteCount: 4096),
            .init(reference: "a", offset: 0, byteCount: 8192),
            .init(reference: "b", offset: 0, byteCount: 16384),
        ]
        let coalesced = MemoryLock.coalesceAdviseRanges(ranges)
        #expect(coalesced.count == 2)
        #expect(coalesced[0].reference == "a")
        #expect(coalesced[0].spans.count == 1)
        #expect(coalesced[0].spans[0].offset == 0)
        #expect(coalesced[0].spans[0].byteCount == 12288)
        let capped = MemoryLock.coalesceAdviseRanges(ranges, maxBytes: 10000)
        #expect(capped.count == 1)
        #expect(capped[0].spans[0].byteCount == 10000)

        // Finite limit allows first two regions and refuses the third deterministically.
        final class Counter: @unchecked Sendable {
            let lock = NSLock()
            var locks = 0
            var unlocks = 0
        }
        let counter = Counter()
        let limitBytes = UInt64(2 * page)
        let calls = MemoryLockCalls(
            lock: { _, _ in
                counter.lock.lock()
                defer { counter.lock.unlock() }
                if counter.locks >= 2 { return ENOMEM }
                counter.locks += 1
                return 0
            },
            unlock: { _, _ in
                counter.lock.lock()
                counter.unlocks += 1
                counter.lock.unlock()
                return 0
            },
            memlockLimit: { (limitBytes, limitBytes) },
            raiseMemlockLimit: { _ in false },
            supportsConcurrentLock: true)

        let outcome = MemoryLock.lock([r0, r1, r2], calls: calls, maxConcurrency: 2)
        #expect(outcome.requestedRegions == 3)
        #expect(outcome.lockedRegions == 2)
        #expect(outcome.lockedBytes == 2 * page)
        #expect(outcome.lockedBytesByKind["dense"] == 2 * page)
        #expect(outcome.lockedBytesByKind["experts"] == nil)
        #expect(outcome.error?.contains("ENOMEM") == true)
        #expect(!outcome.isComplete)
        #expect(r0.isLocked)
        #expect(r1.isLocked)
        #expect(!r2.isLocked)

        // Freeing a locked region unwires it once.
        r0.free()
        #expect(r0.isFreed)
        #expect(!r0.isLocked)
        r0.free()  // idempotent
        #expect(counter.unlocks == 1)

        // Merged outcomes combine kinds and locked bytes.
        let merged = MemoryLock.merged(
            outcome,
            MemoryLockOutcome(
                kinds: ["experts"], requestedBytes: page, requestedRegions: 1,
                lockedBytes: page, lockedRegions: 1, lockedBytesByKind: ["experts": page],
                error: nil, memlockLimitBytes: nil))
        #expect(merged?.lockedRegions == 3)
        #expect(merged?.lockedBytesByKind["dense"] == 2 * page)
        #expect(merged?.lockedBytesByKind["experts"] == page)
    }

    @Test("UBCVictimCache enforces per-layer ghost LRU, ARC consume, and circuit breaker hysteresis")
    func ubcVictimCacheBehavior() {
        final class Box: @unchecked Sendable {
            let lock = NSLock()
            var value: UInt64 = 0
            var samples = 0
            func set(_ v: UInt64) { lock.withLock { value = v } }
            func take() -> UInt64 {
                lock.withLock {
                    samples += 1
                    return value
                }
            }
        }
        let box = Box()
        let cache = UBCVictimCache(
            configuration: .init(
                ghostCapacity: 4,
                compressedBytesTripThreshold: 100,
                compressedBytesRecoverThreshold: 60,
                sampleInterval: 2,
                compressedBytesProvider: { box.take() }))

        #expect(cache.ghostPayloadBytesPerLayer == 8)
        for e in 0..<5 { cache.recordEviction(layer: 0, expert: e) }
        #expect(cache.ghostEntries(layer: 0) == [1, 2, 3, 4])
        #expect(cache.consumeGhostHit(layer: 0, expert: 2))
        #expect(!cache.containsGhost(layer: 0, expert: 2))
        #expect(!cache.containsGhost(layer: 1, expert: 1))

        // Below threshold -> ghost hit uses cached FD
        box.set(50)
        #expect(cache.routeRead(isGhostHit: true))
        #expect(!cache.routeRead(isGhostHit: false))
        #expect(box.samples == 1)

        // Above threshold -> breaker trips, forces nocache
        box.set(150)
        #expect(!cache.routeRead(isGhostHit: true))
        #expect(cache.stats(cachedFileOpens: 1).circuitBreakerActive)
        #expect(cache.stats(cachedFileOpens: 1).breakerTrips == 1)

        // Between recover and trip -> stays tripped (hysteresis)
        _ = cache.routeRead(isGhostHit: false)
        box.set(80)
        #expect(!cache.routeRead(isGhostHit: true))
        #expect(cache.stats(cachedFileOpens: 1).circuitBreakerActive)

        // At/below recover -> recovers
        _ = cache.routeRead(isGhostHit: false)
        box.set(60)
        #expect(cache.routeRead(isGhostHit: true))
        #expect(!cache.stats(cachedFileOpens: 1).circuitBreakerActive)
        #expect(cache.stats(cachedFileOpens: 1).peakCompressedBytes == 150)
    }

    @Test("UBCVictimCache.Configuration.forBudget preserves 256 MiB on tight/mobile budgets and scales cleanly on large systems")
    func ubcVictimCacheBudgetScaledThresholds() {
        let mib: UInt64 = 1 << 20
        let gib: UInt64 = 1 << 30
        let defaultTrip = UBCVictimCache.Configuration.defaultCompressedBytesTripThreshold
        let defaultRecover = UBCVictimCache.Configuration.defaultCompressedBytesRecoverThreshold
        #expect(defaultTrip == 256 * mib)
        #expect(defaultRecover == 192 * mib)

        // Any process-limited (iOS/iPadOS) environment keeps the strict 256 MiB watermark,
        // even with large RAM and a large declared budget.
        let iosLarge = UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 24 * gib,
            hasProcessMemoryLimit: true)
        #expect(iosLarge.compressedBytesTripThreshold == defaultTrip)
        #expect(iosLarge.compressedBytesRecoverThreshold == defaultRecover)

        // Tight physical RAM (<= 16 GiB) keeps 256 MiB.
        let mac16 = UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: 12_000_000_000,
            physicalMemoryBytes: 16 * gib,
            hasProcessMemoryLimit: false)
        #expect(mac16.compressedBytesTripThreshold == defaultTrip)
        #expect(mac16.compressedBytesRecoverThreshold == defaultRecover)

        // Tight declared budget (<= 8 GB, including 3.41 GB Floor) keeps 256 MiB even on 64 GiB RAM.
        let macFloor = UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: 3_410_000_000,
            physicalMemoryBytes: 64 * gib,
            hasProcessMemoryLimit: false)
        #expect(macFloor.compressedBytesTripThreshold == defaultTrip)
        #expect(macFloor.compressedBytesRecoverThreshold == defaultRecover)

        // 24 GiB RAM @ 15 GB budget -> min(3.75 GB, 1.5 GiB) = 1.5 GiB trip / 1.125 GiB recover.
        let mac24 = UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 24 * gib,
            hasProcessMemoryLimit: false)
        #expect(mac24.compressedBytesTripThreshold == 1536 * mib)
        #expect(mac24.compressedBytesRecoverThreshold == 1152 * mib)

        // 32 GiB RAM @ 15 GB budget -> min(3.75 GB, 2 GiB) = 2 GiB trip / 1.5 GiB recover.
        let mac32 = UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 32 * gib,
            hasProcessMemoryLimit: false)
        #expect(mac32.compressedBytesTripThreshold == 2 * gib)
        #expect(mac32.compressedBytesRecoverThreshold == 1536 * mib)

        // 64 GiB RAM @ 15 GB budget -> min(3.75 GB, 4 GiB) = 3,750,000,000 B trip.
        let mac64 = UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 64 * gib,
            hasProcessMemoryLimit: false)
        #expect(mac64.compressedBytesTripThreshold == 3_750_000_000)
        #expect(mac64.compressedBytesRecoverThreshold == 2_812_500_000)

        // 128 GiB RAM @ 32 GB budget and extreme UInt64.max inputs clamp safely to 4 GiB / 3 GiB.
        for (budget, ram) in [(UInt64(32_000_000_000), 128 * gib), (.max, .max)] {
            let capped = UBCVictimCache.Configuration.forBudget(
                declaredBudgetBytes: budget,
                physicalMemoryBytes: ram,
                hasProcessMemoryLimit: false)
            #expect(capped.compressedBytesTripThreshold == 4 * gib)
            #expect(capped.compressedBytesRecoverThreshold == 3 * gib)
        }
    }
}

import Foundation
import Testing

@testable import StorageCore

@Suite("UBCVictimCache Adaptive Ghost Ring")
struct UBCVictimCacheTests {
    @Test("forBudget keeps ghostCapacity at 32 on tight, jetsam-limited, low-headroom, and <=256-expert configs")
    func tightDeviceAndBankInvariance() {
        let gib: UInt64 = 1 << 30
        let base = UBCVictimCache.Configuration.defaultGhostCapacity
        #expect(base == 32)

        // Jetsam / per-process memory limit always stays at 32, even with large RAM and 384 experts.
        let iosLarge = UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 64 * gib,
            hasProcessMemoryLimit: true,
            expertCount: 384)
        #expect(iosLarge.ghostCapacity == base)

        // Physical RAM <= 16 GiB stays at 32.
        let mac16 = UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: 9_000_000_000,
            physicalMemoryBytes: 16 * gib,
            hasProcessMemoryLimit: false,
            expertCount: 384)
        #expect(mac16.ghostCapacity == base)

        // Declared budget <= 8 GB (including 3.41 GB Floor) stays at 32 even on 64 GiB RAM.
        for budget: UInt64 in [3_410_000_000, 8_000_000_000] {
            let tightBudget = UBCVictimCache.Configuration.forBudget(
                declaredBudgetBytes: budget,
                physicalMemoryBytes: 64 * gib,
                hasProcessMemoryLimit: false,
                expertCount: 384)
            #expect(tightBudget.ghostCapacity == base)
        }

        // Unused host RAM headroom < 12 GiB stays at 32 (including budget >= physicalMemoryBytes).
        for (ram, budget): (UInt64, UInt64) in [
            (24 * gib, 15_000_000_000),  // ~10.03 GiB headroom
            (32 * gib, 24_000_000_000),  // ~9.65 GiB headroom
            (64 * gib, 56_000_000_000),  // ~11.85 GiB headroom
            (24 * gib, 24 * gib),  // 0 headroom
            (24 * gib, 30 * gib),  // budget > RAM (underflow guard)
            (24 * gib, (12 * gib) + 1),  // 12 GiB - 1 B headroom
        ] {
            let lowHeadroom = UBCVictimCache.Configuration.forBudget(
                declaredBudgetBytes: budget,
                physicalMemoryBytes: ram,
                hasProcessMemoryLimit: false,
                expertCount: 384)
            #expect(lowHeadroom.ghostCapacity == base)
        }

        // Absent or <= 256 expert count stays at 32 even with ample headroom.
        for experts: Int? in [nil, 0, 128, 256] {
            let smallBank = UBCVictimCache.Configuration.forBudget(
                declaredBudgetBytes: 15_000_000_000,
                physicalMemoryBytes: 64 * gib,
                hasProcessMemoryLimit: false,
                expertCount: experts)
            #expect(smallBank.ghostCapacity == base)
        }
    }

    @Test("forBudget scales ghostCapacity smoothly with headroom and expertCount > 256 and respects explicit override")
    func headroomAndExpertCountScaling() {
        let gib: UInt64 = 1 << 30
        let base = UBCVictimCache.Configuration.defaultGhostCapacity
        let maxScaled = UBCVictimCache.Configuration.maximumScaledGhostCapacity

        // Exact 12 GiB headroom boundary is continuous at 32.
        let atBoundary = UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: 12 * gib,
            physicalMemoryBytes: 24 * gib,
            hasProcessMemoryLimit: false,
            expertCount: 384)
        #expect(atBoundary.ghostCapacity == base)

        // 32 GiB @ 15 GB (~18.03 GiB headroom) -> 32 + 12 = 44.
        let mac32At15 = UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 32 * gib,
            hasProcessMemoryLimit: false,
            expertCount: 384)
        #expect(mac32At15.ghostCapacity == 44)

        // 64 GiB @ 36 GB (~30.47 GiB headroom) -> 32 + 36 = 68.
        let mac64At36 = UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: 36_000_000_000,
            physicalMemoryBytes: 64 * gib,
            hasProcessMemoryLimit: false,
            expertCount: 384)
        #expect(mac64At36.ghostCapacity == 68)

        // 64 GiB @ 15 GB (~50.03 GiB headroom) -> reaches full 384-expert cap (96).
        let mac64At15 = UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 64 * gib,
            hasProcessMemoryLimit: false,
            expertCount: 384)
        #expect(mac64At15.ghostCapacity == maxScaled)
        #expect(mac32At15.ghostCapacity < mac64At36.ghostCapacity)
        #expect(mac64At36.ghostCapacity < mac64At15.ghostCapacity)

        // Bank size scaling between 256 and 384 is smooth and monotonic.
        let bank320 = UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 64 * gib,
            hasProcessMemoryLimit: false,
            expertCount: 320)
        #expect(bank320.ghostCapacity == 64)

        // Extreme inputs clamp cleanly without overflow.
        let extreme = UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: .max,
            hasProcessMemoryLimit: false,
            expertCount: .max)
        #expect(extreme.ghostCapacity == maxScaled)

        // Explicit ghostCapacity overrides computed scaling in both directions.
        let forcedNarrow = UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: 15_000_000_000,
            physicalMemoryBytes: 64 * gib,
            hasProcessMemoryLimit: false,
            expertCount: 384,
            ghostCapacity: 32)
        #expect(forcedNarrow.ghostCapacity == 32)

        let forcedWide = UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: 3_410_000_000,
            physicalMemoryBytes: 16 * gib,
            hasProcessMemoryLimit: true,
            expertCount: 384,
            ghostCapacity: 128)
        #expect(forcedWide.ghostCapacity == 128)
    }

    @Test("Wider ghost ring retains evicted experts past 32 and keeps byte footprint tiny")
    func wideGhostRingRetention() {
        let cache = UBCVictimCache(
            configuration: UBCVictimCache.Configuration.forBudget(
                declaredBudgetBytes: 15_000_000_000,
                physicalMemoryBytes: 64 << 30,
                hasProcessMemoryLimit: false,
                expertCount: 384))
        let cap = cache.configuration.ghostCapacity
        #expect(cap == UBCVictimCache.Configuration.maximumScaledGhostCapacity)
        #expect(cache.ghostPayloadBytesPerLayer == cap * MemoryLayout<UInt16>.stride)

        // Record cap + 10 evictions -> oldest 10 drop off, newest cap remain in LRU-to-MRU order.
        for expert in 0..<(cap + 10) {
            cache.recordEviction(layer: 0, expert: expert)
        }
        #expect(cache.ghostEntries(layer: 0).count == cap)
        #expect(!cache.containsGhost(layer: 0, expert: 9))
        #expect(cache.containsGhost(layer: 0, expert: 10))
        #expect(cache.consumeGhostHit(layer: 0, expert: 10))
        #expect(!cache.containsGhost(layer: 0, expert: 10))
    }
}

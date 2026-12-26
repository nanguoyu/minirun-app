import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// Configuration and flag-gating tests for DeepSeek V4.1 long-prompt prefill
/// accelerations (`MINIRUN_V41_CED_PREFILL`, `MINIRUN_V41_ENGRAM_DEDUP`):
/// both default on and are ignored when `environment == nil` (product App path).
final class DeepSeekV41LongPrefillPlanTests: XCTestCase {
    func testLongPrefillAccelEnvironmentFlagsDefaultOnAndRespectInstrumentsGate() throws {
        let defaultKnobs = try DeepSeekV41EffectiveKnobs.resolve(
            RunKnobs(),
            scale: .stated(minimumBudgetBytes: 3_410_000_000, maximumNewTokens: 64),
            declaredBudgetBytes: 15_000_000_000)

        // Product path (`environment == nil`): both default on.
        let prod = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: true,
            allowsAdaptivePerLayerSlab: true,
            knobs: defaultKnobs,
            declaredBudgetBytes: 15_000_000_000,
            environment: nil)
        XCTAssertTrue(prod.enablesCEDPrefill)
        XCTAssertTrue(prod.enablesEngramDeduplication)

        // Arm path (`environment != nil`): each flag can be toggled off for A/B.
        let off = try DeepSeekV41Layer12Configuration.resolve(
            isInternalNonRemovableStorage: true,
            allowsAdaptivePerLayerSlab: true,
            knobs: defaultKnobs,
            declaredBudgetBytes: 15_000_000_000,
            environment: [
                "MINIRUN_V41_CED_PREFILL": "0",
                "MINIRUN_V41_ENGRAM_DEDUP": "0",
            ])
        XCTAssertFalse(off.enablesCEDPrefill)
        XCTAssertFalse(off.enablesEngramDeduplication)
    }
}

import BenchScenarios
import Foundation
import MinirunKit
import StorageCore
import XCTest

@testable import MinirunRunners
@testable import ModelAdapters

/// Every iPhone and iPad takes its ceiling, and from it its reply and
/// conversation limits, from the process limit it reports, never from a test
/// device (`docs/design/ios-device-limits.md`).
///
/// The rules: the stated ceiling is the device's limit times 5.8 / 6.442; the
/// iOS terms of K3 and V4.1 apply wherever the system enforces a limit and the
/// Mac's wherever it enforces none; the reply and the conversation are what
/// the budget holds; the two measured devices come out where they always did.
final class DeviceLimitPolicyTests: XCTestCase {
    private static let gib: UInt64 = 1 << 30
    private static let processLimits: [UInt64] = [6, 8, 12, 16, 24].map { $0 * gib }

    // MARK: The ceiling

    func testTheTwoMeasuredDevicesAreUnchanged() {
        XCTAssertEqual(
            StatedDeviceCeiling.statedCeiling(
                forProcessLimit: StatedDeviceCeiling.evidencedProcessLimitBytes),
            5_800_000_000)
        XCTAssertEqual(
            StatedDeviceCeiling.statedCeiling(
                forProcessLimit: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes),
            11_600_000_000)
        XCTAssertEqual(Qwen4MemoryPolicy.iPhone8GB.deviceCeilingBytes, 5_800_000_000)
        XCTAssertEqual(Qwen4MemoryPolicy.iPadMini.deviceCeilingBytes, 11_600_000_000)
    }

    func testALargerLimitStatesALargerCeilingAndNeverReachesTheLimit() {
        var previous: UInt64 = 0
        for limit in Self.processLimits {
            let ceiling = StatedDeviceCeiling.statedCeiling(forProcessLimit: limit)
            XCTAssertGreaterThan(ceiling, previous)
            XCTAssertLessThan(ceiling, limit)
            previous = ceiling
        }
    }

    /// The dial's ceiling is the stated one, or what the system says is
    /// available when that is less; a profile without a limit keeps its own
    /// figure, which is physical memory.
    func testTheDeviceCeilingOfAProfile() {
        func profile(available: UInt64, limit: UInt64?) -> DeviceProfile {
            DeviceProfile(
                platform: .iOS, processMemoryBudgetBytes: available, hasMLXGPU: true,
                hasIncreasedMemoryLimitEntitlement: true, processLimitBytes: limit)
        }
        XCTAssertEqual(
            StatedDeviceCeiling.deviceCeiling(
                of: profile(available: 12_878_231_928, limit: 12_884_901_888)),
            11_600_000_000)
        XCTAssertEqual(
            StatedDeviceCeiling.deviceCeiling(
                of: profile(available: 9_000_000_000, limit: 12_884_901_888)),
            9_000_000_000)
        XCTAssertEqual(
            StatedDeviceCeiling.deviceCeiling(of: profile(available: 512 * Self.gib, limit: nil)),
            512 * Self.gib)
        XCTAssertEqual(
            StatedDeviceCeiling.largestBudget(processLimitBytes: 12_884_901_888), 11_600_000_000)
        XCTAssertEqual(
            StatedDeviceCeiling.largestBudget(processLimitBytes: nil),
            ProcessInfo.processInfo.physicalMemory)
    }

    func testTheProcessLimitIsTheSumOfAvailableAndFootprint() {
        XCTAssertEqual(
            DeviceProfile.processLimitBytes(
                availableBytes: 12_878_231_928, footprintBytes: 6_669_960),
            12_884_901_888)
        XCTAssertEqual(
            DeviceProfile.processLimitBytes(
                availableBytes: 6_421_805_312, footprintBytes: 20_645_632),
            6_442_450_944)
        XCTAssertNil(DeviceProfile.processLimitBytes(availableBytes: nil, footprintBytes: 1))
        XCTAssertNil(DeviceProfile.processLimitBytes(availableBytes: 1, footprintBytes: nil))
        XCTAssertNil(DeviceProfile.processLimitBytes(availableBytes: .max, footprintBytes: 1))
        #if os(macOS)
            // The Mac enforces no per-process limit, so it reports none.
            XCTAssertNil(DeviceProfile.current().processLimitBytes)
            XCTAssertNil(StatedDeviceCeiling.runningProcessLimitBytes)
        #endif
    }

    /// A profile written before the limit existed still decodes, with none.
    func testAnOlderProfileDecodesWithoutALimit() throws {
        let older = #"{"platform":"iOS","processMemoryBudgetBytes":5000000000,"hasMLXGPU":true,"hasIncreasedMemoryLimitEntitlement":true}"#
        let decoded = try JSONDecoder().decode(DeviceProfile.self, from: Data(older.utf8))
        XCTAssertNil(decoded.processLimitBytes)
        XCTAssertEqual(decoded.processMemoryBudgetBytes, 5_000_000_000)
    }

    // MARK: The policies

    /// The iOS terms on every device with a limit, whatever it reports; the
    /// Mac's on every device without one. The reply is never a count.
    func testThePolicyFollowsTheLimitNotTheDevice() {
        for limit in Self.processLimits {
            XCTAssertEqual(
                K3ProductMemoryBudget.policy(processLimitBytes: limit),
                K3ProductMemoryBudget.iOSExperimentalPolicy)
            XCTAssertEqual(
                DeepSeekV41ProductMemoryBudget.policy(processLimitBytes: limit),
                DeepSeekV41ProductMemoryBudget.iOSProductPolicy)
        }
        XCTAssertEqual(
            K3ProductMemoryBudget.policy(processLimitBytes: nil),
            K3ProductMemoryBudget.macOSProductPolicy)
        XCTAssertEqual(
            DeepSeekV41ProductMemoryBudget.policy(processLimitBytes: nil),
            DeepSeekV41ProductMemoryBudget.macOSProductPolicy)
        XCTAssertEqual(
            K3ProductMemoryBudget.iOSExperimentalPolicy.maximumNewTokens,
            K3ProductMemoryBudget.flagshipMaximumPositionCount)
    }

    /// K3 on iOS prices a reply of up to two tokens with its own 500 MB term
    /// and a longer one with the Mac's measured 2.1 GB, and refuses a reply
    /// its budget does not hold with the floor it would need.
    func testK3PricesALongerReplyWithTheMeasuredMultiPassTerm() throws {
        let (state, fixed) = try Self.k3Flagship()
        let phone = K3ProductMemoryBudget.iOSExperimentalPolicy
        XCTAssertEqual(phone.runtimeReserveBytes(newTokens: 1), 500_000_000)
        XCTAssertEqual(phone.runtimeReserveBytes(newTokens: 2), 500_000_000)
        XCTAssertEqual(phone.runtimeReserveBytes(newTokens: 3), 2_100_000_000)
        let mac = K3ProductMemoryBudget.macOSProductPolicy
        XCTAssertEqual(mac.runtimeReserveBytes(newTokens: 1), 2_100_000_000)
        XCTAssertEqual(mac.runtimeReserveBytes(newTokens: 1_000), 2_100_000_000)

        // At every budget a reply at the ceiling fits and one more does not.
        for budget: UInt64 in [5_800_000_000, 7_303_000_000, 7_400_000_000, 11_600_000_000] {
            let ceiling = try K3ProductMemoryBudget.maximumNewTokens(
                budgetBytes: budget, promptTokenCount: 1, state: state, fixedBytes: fixed,
                policy: phone)
            XCTAssertGreaterThan(ceiling, 0, "\(budget)")
            func floor(_ reply: Int) throws -> UInt64 {
                fixed
                    + (try K3ProductMemoryBudget.workingReserveBytes(
                        state: state, promptTokenCount: 1, maximumNewTokens: reply,
                        policy: phone))
            }
            XCTAssertLessThanOrEqual(try floor(ceiling), budget, "\(budget)")
            XCTAssertGreaterThan(try floor(ceiling + 1), budget, "\(budget)")
        }
        // A 64-token reply at the iPhone's ceiling is refused with a need
        // the iPhone cannot state; the iPad mini's ceiling holds it.
        let need64 = fixed
            + (try K3ProductMemoryBudget.workingReserveBytes(
                state: state, promptTokenCount: 1, maximumNewTokens: 64, policy: phone))
        XCTAssertGreaterThan(need64, StatedDeviceCeiling.iPhone8GBBytes)
        XCTAssertLessThanOrEqual(need64, StatedDeviceCeiling.iPadMiniBytes)
    }

    /// The V4.1 capability a runner offers follows the device's own largest
    /// budget, not physical memory, on a device with a limit.
    func testTheV41ReplyCapabilityFollowsTheDevicesLargestBudget() {
        XCTAssertEqual(
            DeepSeekV41ProductMemoryBudget.deviceMemoryBytes,
            StatedDeviceCeiling.runningLargestBudgetBytes)
        let tight = DeepSeekV41ProductMemoryBudget.replyCeiling(
            declaredBudgetBytes: 2_500_000_000,
            policy: DeepSeekV41ProductMemoryBudget.iOSProductPolicy)
        let phone = DeepSeekV41ProductMemoryBudget.replyCeiling(
            declaredBudgetBytes: StatedDeviceCeiling.iPhone8GBBytes,
            policy: DeepSeekV41ProductMemoryBudget.iOSProductPolicy)
        let pad = DeepSeekV41ProductMemoryBudget.replyCeiling(
            declaredBudgetBytes: StatedDeviceCeiling.iPadMiniBytes,
            policy: DeepSeekV41ProductMemoryBudget.iOSProductPolicy)
        // With native packed KV caches (2,072 B/pos), even an 8 GB iPhone's
        // 5.8 GB ceiling reaches the full 1,048,576-position checkpoint limit.
        XCTAssertEqual(phone, DeepSeekV41ProductMemoryBudget.publishedPositionCount)
        XCTAssertEqual(pad, DeepSeekV41ProductMemoryBudget.publishedPositionCount)
        XCTAssertGreaterThan(phone, tight)
        XCTAssertGreaterThan(tight, 512 + 64)
    }

    /// A budget above the device's computed ceiling is not admitted as one the
    /// device can give: the V4.1 stated scale's own gate (the budget plus its
    /// overshoot must be available) and the ceiling arithmetic agree.
    func testABudgetAboveTheComputedCeilingIsAboveIt() {
        for limit in Self.processLimits {
            let ceiling = StatedDeviceCeiling.statedCeiling(forProcessLimit: limit)
            XCTAssertEqual(
                StatedDeviceCeiling.deviceCeiling(
                    processLimitBytes: limit, reportedAvailableBytes: ceiling + 1),
                ceiling)
            XCTAssertLessThan(
                ceiling + DeepSeekV41ProductMemoryBudget.iOSProductPolicy
                    .budgetOvershootAllowanceBytes,
                limit, "the overshoot allowance fits in the jetsam margin at \(limit)")
        }
    }

    // MARK: The table

    /// The ceilings and the conversation limits for process limits of 6, 8,
    /// 12, 16 and 24 GiB, printed for `docs/design/ios-device-limits.md` and
    /// held to the numbers written there.
    ///
    /// - **K3**: the longest reply after a one-id prompt at the ceiling, raw
    ///   container, nothing pinned.
    /// - **V4.1**: the longest conversation (positions) at the ceiling, product
    ///   scale (nothing pinned, no MLX cache), and the longest reply after a
    ///   one-id prompt; and whether the ceiling reaches the first pinning rung.
    /// - **Qwen4**: the longest context the floor rung holds at the ceiling
    ///   with the capacity question's pass (2,048 tokens), for the released
    ///   layout A.
    func testTheDeviceTable() throws {
        let (state, fixed) = try Self.k3Flagship()
        let v41 = DeepSeekV41ProductMemoryBudget.iOSProductPolicy
        let v41Config = try Self.v41Config()
        let pinFloor = DeepSeekV41MemoryDialInputs.smallestPinningBudgetBytes(policy: v41)
        let qwenConfig = try Qwen4MemoryPlanTests.realConfig("a")
        let qwenCensus = Qwen4MemoryPlanTests.realCensus("a")

        var rows: [Row] = []
        for limit in Self.processLimits {
            let ceiling = StatedDeviceCeiling.statedCeiling(forProcessLimit: limit)
            let k3 = try K3ProductMemoryBudget.maximumNewTokens(
                budgetBytes: ceiling, promptTokenCount: 1, state: state, fixedBytes: fixed,
                policy: K3ProductMemoryBudget.iOSExperimentalPolicy)
            let v41Positions = try DeepSeekV41ProductMemoryBudget.maximumContextPositions(
                declaredBudgetBytes: ceiling, config: v41Config,
                expertPoolBytes: Self.v41Pool, mlxCacheBytes: 0,
                expertTileStrideBytes: Self.v41HalfTile,
                retainedHostBytes: DeepSeekV41MemoryDialInputs.publishedRetainedHostBytes(
                    policy: v41),
                policy: v41)
            let qwen = Qwen4MemoryPlan.largestContext(
                rung: .floor, census: qwenCensus, config: qwenConfig,
                policy: .forIOS(processLimitBytes: limit))
            let row = Row(
                limitGiB: Int(limit / Self.gib), ceiling: ceiling, k3Reply: k3,
                v41Positions: v41Positions, v41Pins: ceiling >= pinFloor,
                qwen4Positions: qwen ?? 0)
            rows.append(row)
            print(
                "Device limit \(row.limitGiB) GiB: ceiling \(row.ceiling) B, K3 reply \(row.k3Reply), "
                    + "V4.1 positions \(row.v41Positions) (pins: \(row.v41Pins)), "
                    + "Qwen4 floor-rung positions \(row.qwen4Positions)")
        }
        print("V4.1 first pinning rung (iOS policy): \(pinFloor) B")

        XCTAssertEqual(rows.map(\.ceiling), [
            5_800_000_000, 7_733_333_333, 11_600_000_000, 15_466_666_666, 23_200_000_000,
        ])
        XCTAssertEqual(rows.map(\.k3Reply), [2, 7_762, 77_688, 147_615, 287_468])
        // With native packed KV caches, every 6..24 GiB iOS device ceiling
        // holds the entire 1,048,576-position checkpoint (6 GiB / 8 GiB rose
        // from 701,983 / 948,644 before packed KV).
        XCTAssertEqual(
            rows.map(\.v41Positions), [1_048_576, 1_048_576, 1_048_576, 1_048_576, 1_048_576])
        // Chunked QSA prefill bounds indexer and K/V operands to O(1)
        // (58.7 MB vs up to 4.18 GB before), raising floor-rung capacity from
        // [124_583, 182_123, 297_203, 412_283, 642_441].
        XCTAssertEqual(
            rows.map(\.qwen4Positions), [128_959, 220_499, 403_580, 586_661, 952_823])
        // The pinned envelope at one block since it is priced per block
        // (1.6 GB + 80 MB, 2026-12-05), the saturated cache and the pin
        // margin; 4,805,306,368 B under the flat 4.0 GB envelope and
        // 6,005,306,368 B under the 5.2 GB one before.
        XCTAssertEqual(pinFloor, 2_485_306_368)
        // The 6 GiB row is the 8 GB iPhone: two K3 tokens, and since the
        // pinned envelope came from the device runs its ceiling reaches the
        // first pinning rung's lower bound.
        XCTAssertEqual(rows[0].k3Reply, 2)
        XCTAssertTrue(rows[0].v41Pins)
        XCTAssertTrue(rows[2].v41Pins, "the iPad mini's ceiling reaches the first rung")
        // Every column grows with the limit, V4.1's up to the checkpoint's
        // own 1,048,576 positions.
        for (smaller, larger) in zip(rows, rows.dropFirst()) {
            XCTAssertLessThan(smaller.k3Reply, larger.k3Reply)
            XCTAssertLessThanOrEqual(smaller.v41Positions, larger.v41Positions)
            if smaller.v41Positions < DeepSeekV41ProductMemoryBudget.publishedPositionCount {
                XCTAssertLessThan(smaller.v41Positions, larger.v41Positions)
            }
            XCTAssertLessThanOrEqual(smaller.qwen4Positions, larger.qwen4Positions)
        }
    }

    // MARK: Fixtures

    private struct Row {
        let limitGiB: Int
        let ceiling: UInt64
        let k3Reply: Int
        let v41Positions: Int
        let v41Pins: Bool
        let qwen4Positions: Int
    }

    private static let v41HalfTile: UInt64 = 6_266_880
    private static let v41Pool: UInt64 = 20 * v41HalfTile

    private static func k3Flagship() throws -> (state: K3GenerationStateMemory, fixed: UInt64) {
        let state = try K3GenerationStateMemory(config: K3DecodeScenario.flagshipConfig())
        let census = try ArtifactCensus.measuredFlagship()
        let floor = WorkingSetFloor.measuredFlagship(census)
        let fixed = try XCTUnwrap(
            UInt64Accounting.checkedSum([floor.widestResidentLayerBytes, floor.expertPoolBytes]))
        return (state, fixed)
    }

    private static func v41Config() throws -> DeepSeekV41Config {
        let directory = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../Fixtures/deepseek-v41")
            .standardizedFileURL
        return try DeepSeekV41Config(
            inferenceJSON: try Data(
                contentsOf: directory.appendingPathComponent("inference-config.json")),
            huggingFaceJSON: try Data(
                contentsOf: directory.appendingPathComponent("config.json")))
    }
}

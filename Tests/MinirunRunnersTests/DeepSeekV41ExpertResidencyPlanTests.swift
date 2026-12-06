import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// What holding V4.1's routed experts whole costs, priced from a manifest the
/// way the dial and the run price it, and how a plan's parts reach the
/// artifact.
final class DeepSeekV41ExpertResidencyPlanTests: XCTestCase {

    /// One published block: three expert containers of 192 pair tiles, a blob.
    private let manifest = """
        {"unit": "layers03", "files": [
          {"name": "layers03-w1.mxfp4tile", "kind": "tile-container",
           "bytes": 2406498304, "rows": 4608, "cols": 5120, "count": 192,
           "element_bits": 4, "group": 32, "layout": "mxfp4",
           "rows_per_member": 2304, "members_per_tile": 2},
          {"name": "layers03-w2.mxfp4tile", "kind": "tile-container",
           "bytes": 2406498304, "rows": 10240, "cols": 2304, "count": 192,
           "element_bits": 4, "group": 32, "layout": "mxfp4",
           "rows_per_member": 5120, "members_per_tile": 2},
          {"name": "layers03-w3.mxfp4tile", "kind": "tile-container",
           "bytes": 2406498304, "rows": 4608, "cols": 5120, "count": 192,
           "element_bits": 4, "group": 32, "layout": "mxfp4",
           "rows_per_member": 2304, "members_per_tile": 2},
          {"name": "layers03-plain.bin", "kind": "blob", "bytes": 7891928}
        ]}
        """

    /// Each projection of the block is one rung: 384 experts of 5,898,240
    /// packed and 368,640 scale bytes, held at 2,406,481,920 B with no
    /// allocator rounding, saving six experts' 37,601,280 B a decode pass.
    func testAManifestPricesEachProjectionOfABlockAsOneRung() throws {
        let census = try DeepSeekV41MemoryDialInputs.blockCensus(
            manifestData: Data(manifest.utf8), unitReference: "layers03")
        XCTAssertEqual(census.expertProjections.map(\.projection), [0, 1, 2])
        XCTAssertEqual(census.expertProjections.map(\.experts), [384, 384, 384])
        // The rungs do not touch the deterministic columns.
        XCTAssertEqual(census.readBytesPerPass, 7_891_928)
        let priced = try XCTUnwrap(
            DeepSeekV41MemoryDialInputs.routedExpertParts(
                block: 3, census: census, expertsPerToken: 6, maximumBufferBytes: nil))
        XCTAssertEqual(priced.parts.count, 3)
        for (index, part) in priced.parts.enumerated() {
            XCTAssertEqual(part.layer, 3)
            XCTAssertEqual(part.projection, index)
            XCTAssertEqual(part.residentBytes, 2_406_481_920)
            XCTAssertEqual(part.readBytesPerToken, 37_601_280)
        }
        XCTAssertEqual(priced.readBytesPerToken, 3 * 37_601_280)
        // The artifact's own pricing gives the same number.
        XCTAssertEqual(
            DeepSeekV41ResidentExperts.reservedBytes(
                routedExpertCount: 384, membersPerTile: 2, verifiesTileDigests: false,
                packedBytes: 5_898_240, scaleBytes: 368_640),
            2_406_481_920)
    }

    /// A slab array larger than the device's largest buffer is not offered:
    /// MLX would refuse to allocate it. The packed array of one projection is
    /// 2,264,924,160 B.
    func testAPartWhoseArrayExceedsTheLargestBufferIsNotOffered() throws {
        let census = try DeepSeekV41MemoryDialInputs.blockCensus(
            manifestData: Data(manifest.utf8), unitReference: "layers03")
        let narrow = try XCTUnwrap(
            DeepSeekV41MemoryDialInputs.routedExpertParts(
                block: 3, census: census, expertsPerToken: 6,
                maximumBufferBytes: 2_264_924_159))
        XCTAssertTrue(narrow.parts.isEmpty)
        // The reads are still counted: a pass reads the experts either way.
        XCTAssertEqual(narrow.readBytesPerToken, 3 * 37_601_280)
        let exact = try XCTUnwrap(
            DeepSeekV41MemoryDialInputs.routedExpertParts(
                block: 3, census: census, expertsPerToken: 6,
                maximumBufferBytes: 2_264_924_160))
        XCTAssertEqual(exact.parts.count, 3)
    }

    /// Every expert of the published artifact: 120 parts, 288.8 GB held,
    /// 4.51 GB a decode pass reads when none is.
    func testThePublishedPartsHoldEveryExpertOfTheArtifact() {
        let published = DeepSeekV41MemoryDialInputs.publishedRoutedExpertParts(
            maximumBufferBytes: nil)
        XCTAssertEqual(published.parts.count, 120)
        XCTAssertEqual(published.parts.map(\.residentBytes).reduce(0, +), 288_777_830_400)
        XCTAssertEqual(published.readBytesPerToken, 4_512_153_600)
        XCTAssertEqual(Set(published.parts.map { [$0.layer, $0.projection] }).count, 120)
    }

    /// A plan's parts reach the artifact as projections per block, and a part
    /// naming a projection V4.1 does not have is refused by name.
    func testThePlansPartsReachTheArtifactAsProjections() throws {
        let census = try DeepSeekV4MemoryDial.Census(
            layerReadBytes: [100, 100], layerResidentBytes: [100, 100],
            globals: .readOnly(bytesPerToken: 0),
            expertBytesPerToken: 6 * 10,
            routedExpertParts: (0..<2).flatMap { layer in
                (0..<3).map {
                    DeepSeekV4MemoryDial.RoutedExpertPart(
                        layer: layer, projection: $0, residentBytes: 1_000,
                        readBytesPerToken: 10)
                }
            })
        let floor = WorkingSetFloor(
            widestResidentLayerBytes: 1_000, expertPoolBytes: 0, workingReserveBytes: 0)
        let plan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: 1_000 + 200 + 4_000, census: census, floor: floor,
            maximumNewTokens: 4)
        let parts = try DeepSeekV41RunEngine.residentExperts(of: plan)
        XCTAssertEqual(parts[0], [.gate, .down, .up])
        XCTAssertEqual(parts[1], [.gate])
        XCTAssertNil(parts[2])

        let bad = try DeepSeekV4MemoryDial.Census(
            layerReadBytes: [100], layerResidentBytes: [100],
            globals: .readOnly(bytesPerToken: 0), expertBytesPerToken: 10,
            routedExpertParts: [
                .init(layer: 0, projection: 3, residentBytes: 1_000, readBytesPerToken: 10)
            ])
        let badPlan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: 2_100, census: bad, floor: floor, maximumNewTokens: 4)
        XCTAssertThrowsError(try DeepSeekV41RunEngine.residentExperts(of: badPlan))
    }

    /// The ceiling is the smaller of the two limits the device states.
    func testTheResidencyCeilingIsTheSmallerOfTheTwoLimits() {
        XCTAssertEqual(
            GPUResidencyLimits(
                recommendedWorkingSetBytes: 26_800_603_136,
                mlxMemoryLimitBytes: 40_200_904_704, maximumBufferBytes: 20_100_448_256
            ).residencyCeilingBytes,
            26_800_603_136)
        XCTAssertEqual(
            GPUResidencyLimits(
                recommendedWorkingSetBytes: 26_800_603_136,
                mlxMemoryLimitBytes: 8_000_000_000, maximumBufferBytes: nil
            ).residencyCeilingBytes,
            8_000_000_000)
        XCTAssertNil(
            GPUResidencyLimits(
                recommendedWorkingSetBytes: nil, mlxMemoryLimitBytes: nil,
                maximumBufferBytes: nil
            ).residencyCeilingBytes)
        // This device's reading, for the record.
        let here = GPUResidencyLimits.current()
        print(
            "[v41-resident] this device: recommended working set "
                + "\(here.recommendedWorkingSetBytes.map(String.init) ?? "none"), MLX limit "
                + "\(here.mlxMemoryLimitBytes.map(String.init) ?? "none"), largest buffer "
                + "\(here.maximumBufferBytes.map(String.init) ?? "none")")
    }

    /// Where there is no GPU to ask (every iOS Simulator, a process without
    /// a Metal device) the limits are ``GPUResidencyLimits/withoutResidency``
    /// rather than a read that would abort the process in MLX, and they hold
    /// no routed expert: no part fits its largest buffer and the ceiling
    /// leaves no headroom for one. A Mac reads its own.
    func testLimitsWithoutAGPUHoldNoRoutedExpert() throws {
        let none = GPUResidencyLimits.withoutResidency
        XCTAssertEqual(none.residencyCeilingBytes, 0)
        XCTAssertTrue(
            DeepSeekV41MemoryDialInputs.publishedRoutedExpertParts(
                maximumBufferBytes: none.maximumBufferBytes
            ).parts.isEmpty)
        XCTAssertEqual(
            DeepSeekV41MemoryDialInputs.publishedRoutedExpertParts(
                maximumBufferBytes: 20_100_448_256
            ).parts.count, 120)
        #if os(macOS) && !targetEnvironment(simulator)
            XCTAssertNotEqual(GPUResidencyLimits.current(), none, "a Mac reads its own GPU")
        #endif
    }
}

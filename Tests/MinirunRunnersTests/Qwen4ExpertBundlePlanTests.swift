import Foundation
import ModelAdapters
import StorageCore
import XCTest

@testable import MinirunRunners

/// Verifies that `Qwen4ByteCensus` and `Qwen4MemoryPlan` produce identical
/// stated memory pricing on a v1 container and its repacked v2 `EXPB` bundle
/// container (including Layout A's MTP head detection).
final class Qwen4ExpertBundlePlanTests: XCTestCase {
    private func makeV2Manifest(from v1Manifest: Data) throws -> Data {
        guard var manifest = try JSONSerialization.jsonObject(with: v1Manifest) as? [String: Any],
            var files = manifest["files"] as? [String: [String: Any]],
            var tensors = manifest["tensors"] as? [String: [String: Any]],
            let units = manifest["units"] as? [String]
        else {
            throw NSError(domain: "Qwen4ExpertBundlePlanTests", code: 1)
        }

        var replaced = Set<String>()
        var bundleInfo = [String: (path: String, stride: Int, first: Int, experts: Int, projs: [String: (off: Int, p: Int, s: Int, b: Int)])]()
        for unit in units {
            let paths = ["gate", "up", "down"].map { "\(unit)/\(unit)-\($0).tile" }
            guard paths.allSatisfy({ files[$0]?["kind"] as? String == "tiles" }) else { continue }
            replaced.formUnion(paths)

            var offset = 0
            var projDict = [String: Any]()
            var projMeta = [String: (off: Int, p: Int, s: Int, b: Int)]()
            var experts = 0
            for proj in ["gate", "up", "down"] {
                let rec = files["\(unit)/\(unit)-\(proj).tile"]!
                let rows = rec["rows"] as! Int
                let cols = rec["cols"] as! Int
                let bits = rec["bits"] as! Int
                let group = rec["group_size"] as! Int
                experts = rec["tiles"] as! Int
                let pBytes = rows * cols * bits / 8
                let sBytes = rows * (cols / group) * 2
                let bBytes = sBytes
                projDict[proj] = [
                    "rows": rows, "cols": cols, "bits": bits, "group_size": group,
                    "offset_in_bundle": offset,
                    "packed_bytes": pBytes, "scale_bytes": sBytes, "bias_bytes": bBytes,
                ]
                projMeta[proj] = (offset, pBytes, sBytes, bBytes)
                offset += pBytes + sBytes + bBytes
            }
            let align = ExpertBundleContainer.regionAlignment
            let stride = (offset + align - 1) / align * align
            let first = align
            let rel = "\(unit)/\(unit)-experts.bundle"
            files[rel] = [
                "kind": "expert_bundle",
                "unit": unit,
                "bytes": first + experts * stride,
                "format_version": 1,
                "experts": experts,
                "bundle_payload_bytes": offset,
                "bundle_stride": stride,
                "first_bundle_offset": first,
                "projections": projDict,
            ]
            bundleInfo[unit] = (rel, stride, first, experts, projMeta)
        }
        for old in replaced { files.removeValue(forKey: old) }

        for (name, var entry) in tensors {
            if let placement = entry["placement"] as? [String: Any],
                let srcFile = placement["file"] as? String,
                replaced.contains(srcFile),
                let unit = entry["unit"] as? String,
                let info = bundleInfo[unit],
                let part = entry["part"] as? String
            {
                let projName =
                    srcFile.hasSuffix("-gate.tile") ? "gate"
                    : (srcFile.hasSuffix("-up.tile") ? "up" : "down")
                let pm = info.projs[projName]!
                let sub = part == "weight" ? 0 : (part == "scales" ? pm.p : pm.p + pm.s)
                entry["placement"] = [
                    "kind": "expert_bundle",
                    "file": info.path,
                    "offset": info.first + pm.off + sub,
                    "stride": info.stride,
                    "count": info.experts,
                ]
                tensors[name] = entry
            }
        }
        manifest["format_version"] = 2
        manifest["files"] = files
        manifest["tensors"] = tensors
        return try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
    }

    func testMemoryPlanPricingMatchesBetweenV1AndV2Manifests() throws {
        let root = try Qwen4ModelFixture.makeScratch("bundle-plan")
        defer { Qwen4ModelFixture.removeScratch(root) }

        var checked = 0
        for layout in ["a", "b"] {
            let dir = try Qwen4ModelFixture.unpack(layout, into: root)
            let config = try Qwen4Config(
                json: try Data(contentsOf: dir.appendingPathComponent("config.json")))
            let v1Data = try Data(contentsOf: dir.appendingPathComponent("manifest.json"))
            let v2Data = try makeV2Manifest(from: v1Data)

            let m1 = try Qwen4Manifest(json: v1Data)
            let m2 = try Qwen4Manifest(json: v2Data)
            XCTAssertEqual(m1.containerFormatVersion, 1)
            XCTAssertEqual(m2.containerFormatVersion, 2)
            try m1.validate(against: config)
            try m2.validate(against: config)

            let c1 = try Qwen4ByteCensus(manifest: m1, config: config)
            let c2 = try Qwen4ByteCensus(manifest: m2, config: config)
            XCTAssertEqual(c2, c1, "layout \(layout) byte census must be identical for v1 and v2")

            let policy = Qwen4MemoryPolicy.forMac(memoryBytes: 64 * (1 << 30))
            let ladder1 = Qwen4DialLadder(census: c1, config: config, policy: policy)
            let ladder2 = Qwen4DialLadder(census: c2, config: config, policy: policy)
            XCTAssertEqual(
                ladder2.snapPoints(positions: 4_096).map(\.bytes),
                ladder1.snapPoints(positions: 4_096).map(\.bytes),
                "layout \(layout) dial snap points must match")
            checked += 1
        }
        XCTAssertEqual(checked, 2)
    }
}

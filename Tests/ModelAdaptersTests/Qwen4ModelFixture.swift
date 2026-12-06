import CryptoKit
import Foundation

/// The tiny synthetic Qwen4 checkpoint of `Tests/Fixtures/qwen4-model/`, in
/// both layouts, and the float64 reference run over it.
///
/// `Tools/qwen4/fixtures/make_qwen4_model_fixture.py` wrote it: source shards
/// of each publisher's layout, the real builder over them, and a float64
/// forward pass assembled from the operator references. The two containers
/// are committed as a chunk pack (every distinct 1 KiB chunk once, every file
/// a list of chunk ids), because the format's 16 KiB alignment makes even
/// this model's container 34 to 38 MB; ``unpack(_:into:)`` reassembles one
/// and checks every file against the SHA-256 the pack recorded and the one
/// the builder sealed into its manifest, so a container is opened only if it
/// is byte for byte what the builder wrote.
///
/// Compiled into `ModelAdaptersTests` and, through a link, into
/// `MinirunRunnersTests`; it uses only Foundation and CryptoKit.
enum Qwen4ModelFixture {
    static var directory: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../Fixtures/qwen4-model")
            .standardizedFileURL
    }

    struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ description: String) { self.description = description }
    }

    /// What the reference recorded for one layout.
    struct Reference {
        let layout: String
        let prompt: [Int]
        let generated: [Int]
        /// `[pass][vocabulary]`: the prefill's last position, then each decode.
        let logits: [[Float]]
        let tieRule: String
        /// Selected indexer groups at each selecting position of the QSA layer.
        let selections: [Int: [Int]]
        /// `[layer][position][slot]` routed experts over prompt and continuation.
        let routing: [[[Int]]]
        /// One expert's three tiles, in bytes.
        let expertBytes: Int
        let zeroTiesTheRuleDecides: Int
    }

    static func reference(_ layout: String) throws -> Reference {
        let url = directory.appendingPathComponent("reference-\(layout).json")
        guard let root = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any],
            let prompt = root["prompt"] as? [Int], let generated = root["generated"] as? [Int],
            let logits = root["logits_f32"] as? [String], let tieRule = root["tie_rule"] as? String,
            let selections = root["qsa_selections"] as? [String: [Int]],
            let routing = root["routing"] as? [[[Int]]], let expertBytes = root["expert_bytes"] as? Int,
            let margins = root["margins"] as? [String: Any]
        else { throw Failure("\(url.lastPathComponent) is not the recorded shape") }
        return Reference(
            layout: layout, prompt: prompt, generated: generated,
            logits: try logits.map(floats), tieRule: tieRule,
            selections: Dictionary(uniqueKeysWithValues: selections.map { (Int($0.key)!, $0.value) }),
            routing: routing, expertBytes: expertBytes,
            zeroTiesTheRuleDecides: margins["ties_the_rule_decides"] as? Int ?? 0)
    }

    /// Reassemble one layout's container under `root`, checking every file.
    static func unpack(_ layout: String, into root: URL) throws -> URL {
        let pack = directory.appendingPathComponent("pack.json")
        guard let index = try JSONSerialization.jsonObject(with: Data(contentsOf: pack)) as? [String: Any],
            let size = index["chunk_bytes"] as? Int,
            let containers = index["containers"] as? [String: [[String: Any]]],
            let files = containers[layout]
        else { throw Failure("pack.json is not the recorded shape") }
        let store = try Data(contentsOf: directory.appendingPathComponent("chunks.bin"))
        let container = root.appendingPathComponent("container-\(layout)", isDirectory: true)
        try? FileManager.default.removeItem(at: container)
        var digests = [String: String]()
        for entry in files {
            guard let path = entry["path"] as? String, let bytes = entry["bytes"] as? Int,
                let sha = entry["sha256"] as? String, let encoded = entry["chunks"] as? String,
                let ids = Data(base64Encoded: encoded)
            else { throw Failure("a pack entry is not the recorded shape") }
            var blob = Data(capacity: ids.count / 2 * size)
            ids.withUnsafeBytes { raw in
                for index in 0..<(raw.count / 2) {
                    let id = Int(raw.load(fromByteOffset: index * 2, as: UInt16.self).littleEndian)
                    blob.append(store[(id * size)..<((id + 1) * size)])
                }
            }
            blob = blob.prefix(bytes)
            guard hex(SHA256.hash(data: blob)) == sha else {
                throw Failure("\(layout)/\(path) does not reassemble to its recorded SHA-256")
            }
            digests[path] = sha
            let url = container.appendingPathComponent(path)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try blob.write(to: url)
        }
        // The builder sealed every container file's digest into the manifest.
        guard let manifest = try JSONSerialization.jsonObject(
            with: Data(contentsOf: container.appendingPathComponent("manifest.json"))) as? [String: Any],
            let sealed = manifest["files"] as? [String: [String: Any]]
        else { throw Failure("the unpacked manifest is not readable") }
        for (path, record) in sealed {
            guard let digest = record["sha256"] as? String, digests[path] == digest else {
                throw Failure("\(path) is not the file the builder sealed into the manifest")
            }
        }
        return container
    }

    /// A scratch folder of this process, removed by ``removeScratch(_:)``.
    static func makeScratch(_ name: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(
            "qwen4-model-\(name)-\(ProcessInfo.processInfo.processIdentifier)", isDirectory: true)
        try? FileManager.default.removeItem(at: url)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    static func removeScratch(_ url: URL?) {
        guard let url else { return }
        try? FileManager.default.removeItem(at: url)
    }

    /// The largest absolute difference over the largest reference magnitude.
    static func relative(_ produced: [Float], _ expected: [Float]) -> Double {
        precondition(produced.count == expected.count)
        var worst = 0.0
        var scale = 0.0
        for (a, b) in zip(produced, expected) {
            worst = max(worst, abs(Double(a) - Double(b)))
            scale = max(scale, abs(Double(b)))
        }
        return worst / max(scale, 1e-30)
    }

    private static func hex(_ digest: SHA256.Digest) -> String {
        digest.map { String(format: "%02x", $0) }.joined()
    }

    private static func floats(_ hex: String) throws -> [Float] {
        var bytes = [UInt8]()
        bytes.reserveCapacity(hex.count / 2)
        var index = hex.startIndex
        while index < hex.endIndex {
            let next = hex.index(index, offsetBy: 2)
            guard let byte = UInt8(hex[index..<next], radix: 16) else {
                throw Failure("a logits vector is not hex")
            }
            bytes.append(byte)
            index = next
        }
        guard bytes.count % 4 == 0 else { throw Failure("a logits vector is \(bytes.count) bytes") }
        return (0..<(bytes.count / 4)).map { i in
            var pattern: UInt32 = 0
            for b in 0..<4 { pattern |= UInt32(bytes[i * 4 + b]) << (8 * b) }
            return Float(bitPattern: pattern)
        }
    }
}

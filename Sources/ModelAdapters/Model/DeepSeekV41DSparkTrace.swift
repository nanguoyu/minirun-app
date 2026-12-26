import Foundation

/// Compact binary trace writer for opt-in `MINIRUN_V41_DSPARK_TRACE=<path>`
/// capturing per-decode-token `(tokenID, top-k routed expert IDs, h.mean(dim=2))`
/// at `config.draftTargetLayerIDs` (e.g. `[37, 38, 39]`) for offline Stage 2B
/// `E(K)` and `DSpark` replay.
///
/// Works on both streamed (`15–36 GB`) and full-residency runs. Default off
/// (`0` GPU dispatches and `0 B` allocation when unset).
///
/// ## Binary format (`version = 1`, little-endian)
/// - Header:
///   - `magic`: 8 ASCII bytes `"V41DSPK1"`
///   - `version`: `UInt32` (`1`)
///   - `layerCount`: `UInt32`
///   - `expertsPerToken`: `UInt32`
///   - `hiddenSize`: `UInt32`
///   - `multiplicity`: `UInt32`
///   - `targetLayerCount`: `UInt32`
///   - `targetLayerIDs`: `targetLayerCount * UInt32`
/// - Repeated fixed-size decode token records:
///   - `position`: `Int32`
///   - `tokenID`: `Int32`
///   - `greedyTokenID`: `Int32`
///   - `reserved`: `UInt32` (`0`)
///   - `routedExperts`: `layerCount * expertsPerToken * UInt16` (`[layer][slot]`)
///   - `targetHiddenMeans`: `targetLayerCount * hiddenSize * UInt16` (raw BF16 bits)
public final class DeepSeekV41DSparkTraceWriter: @unchecked Sendable {
    public static let magic: [UInt8] = Array("V41DSPK1".utf8)
    public static let formatVersion: UInt32 = 1

    public struct Header: Equatable, Sendable {
        public let version: UInt32
        public let layerCount: Int
        public let expertsPerToken: Int
        public let hiddenSize: Int
        public let multiplicity: Int
        public let targetLayerIDs: [Int]

        public var recordByteCount: Int {
            16
                + layerCount * expertsPerToken * MemoryLayout<UInt16>.stride
                + targetLayerIDs.count * hiddenSize * MemoryLayout<UInt16>.stride
        }
    }

    public struct Record: Equatable, Sendable {
        public let position: Int
        public let tokenID: Int
        public let greedyTokenID: Int
        /// `[layer][slot]` routed expert IDs.
        public let routedExperts: [[UInt16]]
        /// `[targetOrdinal][hidden]` raw `bfloat16` bits of `h.mean(dim=2)`.
        public let targetHiddenMeansBF16: [[UInt16]]

        public init(
            position: Int,
            tokenID: Int,
            greedyTokenID: Int,
            routedExperts: [[UInt16]],
            targetHiddenMeansBF16: [[UInt16]]
        ) {
            self.position = position
            self.tokenID = tokenID
            self.greedyTokenID = greedyTokenID
            self.routedExperts = routedExperts
            self.targetHiddenMeansBF16 = targetHiddenMeansBF16
        }
    }

    public let fileURL: URL
    public let header: Header
    /// Maps layer ID -> index in `header.targetLayerIDs`.
    public let targetLayerOrdinals: [Int: Int]

    private let lock = NSLock()
    private var handle: FileHandle?
    private var writtenCount = 0

    public var recordsWritten: Int {
        lock.lock()
        defer { lock.unlock() }
        return writtenCount
    }

    public init(fileURL: URL, config: DeepSeekV41Config) throws {
        self.fileURL = fileURL
        let targetIDs = config.draftTargetLayerIDs
        self.header = Header(
            version: Self.formatVersion,
            layerCount: config.numberOfLayers,
            expertsPerToken: config.expertsPerToken,
            hiddenSize: config.hiddenSize,
            multiplicity: config.hyperConnectionMultiplicity,
            targetLayerIDs: targetIDs)
        var ordinals = [Int: Int](minimumCapacity: targetIDs.count)
        for (idx, layerID) in targetIDs.enumerated() {
            ordinals[layerID] = idx
        }
        self.targetLayerOrdinals = ordinals

        let parent = fileURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: fileURL.path, contents: nil)
        let fh = try FileHandle(forWritingTo: fileURL)
        var headerBytes = Data()
        headerBytes.reserveCapacity(8 + (6 + targetIDs.count) * 4)
        headerBytes.append(contentsOf: Self.magic)
        Self.appendLE(&headerBytes, Self.formatVersion)
        Self.appendLE(&headerBytes, UInt32(header.layerCount))
        Self.appendLE(&headerBytes, UInt32(header.expertsPerToken))
        Self.appendLE(&headerBytes, UInt32(header.hiddenSize))
        Self.appendLE(&headerBytes, UInt32(header.multiplicity))
        Self.appendLE(&headerBytes, UInt32(targetIDs.count))
        for id in targetIDs {
            Self.appendLE(&headerBytes, UInt32(id))
        }
        try fh.write(contentsOf: headerBytes)
        self.handle = fh
    }

    deinit {
        close()
    }

    /// Computes exact `h.mean(dim=2)` across `multiplicity` streams from flat
    /// `[multiplicity, hidden]` raw bfloat16 bits, returning `[hidden]` raw bfloat16 bits.
    public static func streamMeanBF16(
        streamsBF16: UnsafePointer<UInt16>,
        multiplicity: Int,
        hiddenSize: Int
    ) -> [UInt16] {
        var result = [UInt16](repeating: 0, count: hiddenSize)
        let denom = Float(multiplicity)
        for d in 0..<hiddenSize {
            var sum: Float = 0
            for m in 0..<multiplicity {
                let bits = streamsBF16[m * hiddenSize + d]
                sum += Float(bitPattern: UInt32(bits) << 16)
            }
            result[d] = DeepSeekV41NativeBlockFP8.bfloat16Bits(sum / denom)
        }
        return result
    }

    /// Appends one decode token record to the binary trace file.
    public func append(
        position: Int,
        tokenID: Int,
        greedyTokenID: Int,
        routedExperts: [[Int]],
        targetHiddenMeansBF16: [[UInt16]]
    ) throws {
        guard routedExperts.count == header.layerCount,
            routedExperts.allSatisfy({ $0.count == header.expertsPerToken }),
            targetHiddenMeansBF16.count == header.targetLayerIDs.count,
            targetHiddenMeansBF16.allSatisfy({ $0.count == header.hiddenSize })
        else {
            throw DeepSeekV41Error.configuration("DSpark trace record shape mismatch")
        }
        var data = Data()
        data.reserveCapacity(header.recordByteCount)
        Self.appendLE(&data, Int32(position))
        Self.appendLE(&data, Int32(tokenID))
        Self.appendLE(&data, Int32(greedyTokenID))
        Self.appendLE(&data, UInt32(0))
        for layer in routedExperts {
            for expert in layer {
                Self.appendLE(&data, UInt16(clamping: expert))
            }
        }
        for meanRow in targetHiddenMeansBF16 {
            for bits in meanRow {
                Self.appendLE(&data, bits)
            }
        }
        lock.lock()
        defer { lock.unlock() }
        guard let handle else { return }
        try handle.write(contentsOf: data)
        writtenCount += 1
    }

    public func close() {
        lock.lock()
        let fh = handle
        handle = nil
        lock.unlock()
        try? fh?.close()
    }

    /// Parses a binary DSpark trace file back into `(header, records)` for tests
    /// and offline replay verification.
    public static func read(from fileURL: URL) throws -> (header: Header, records: [Record]) {
        let data = try Data(contentsOf: fileURL)
        guard data.count >= 8 + 6 * 4 else {
            throw DeepSeekV41Error.configuration("DSpark trace file truncated before header")
        }
        guard Array(data.prefix(8)) == magic else {
            throw DeepSeekV41Error.configuration("DSpark trace file has invalid magic")
        }
        var cursor = 8
        func readU32() throws -> UInt32 {
            guard cursor + 4 <= data.count else {
                throw DeepSeekV41Error.configuration("DSpark trace file truncated")
            }
            var v: UInt32 = 0
            _ = withUnsafeMutableBytes(of: &v) { dst in
                data.copyBytes(to: dst, from: cursor..<(cursor + 4))
            }
            cursor += 4
            return UInt32(littleEndian: v)
        }
        func readI32() throws -> Int32 { Int32(bitPattern: try readU32()) }
        func readU16() throws -> UInt16 {
            guard cursor + 2 <= data.count else {
                throw DeepSeekV41Error.configuration("DSpark trace file truncated")
            }
            var v: UInt16 = 0
            _ = withUnsafeMutableBytes(of: &v) { dst in
                data.copyBytes(to: dst, from: cursor..<(cursor + 2))
            }
            cursor += 2
            return UInt16(littleEndian: v)
        }

        let version = try readU32()
        guard version == formatVersion else {
            throw DeepSeekV41Error.configuration("unsupported DSpark trace version \(version)")
        }
        let layerCount = Int(try readU32())
        let expertsPerToken = Int(try readU32())
        let hiddenSize = Int(try readU32())
        let multiplicity = Int(try readU32())
        let targetLayerCount = Int(try readU32())
        var targetIDs = [Int]()
        targetIDs.reserveCapacity(targetLayerCount)
        for _ in 0..<targetLayerCount {
            targetIDs.append(Int(try readU32()))
        }
        let header = Header(
            version: version,
            layerCount: layerCount,
            expertsPerToken: expertsPerToken,
            hiddenSize: hiddenSize,
            multiplicity: multiplicity,
            targetLayerIDs: targetIDs)

        let remaining = data.count - cursor
        guard header.recordByteCount > 0, remaining % header.recordByteCount == 0 else {
            throw DeepSeekV41Error.configuration(
                "DSpark trace payload size \(remaining) is not a multiple of record size "
                    + "\(header.recordByteCount)")
        }
        let count = remaining / header.recordByteCount
        var records = [Record]()
        records.reserveCapacity(count)
        for _ in 0..<count {
            let pos = Int(try readI32())
            let tok = Int(try readI32())
            let greedy = Int(try readI32())
            _ = try readU32()
            var experts = [[UInt16]]()
            experts.reserveCapacity(layerCount)
            for _ in 0..<layerCount {
                var row = [UInt16]()
                row.reserveCapacity(expertsPerToken)
                for _ in 0..<expertsPerToken {
                    row.append(try readU16())
                }
                experts.append(row)
            }
            var means = [[UInt16]]()
            means.reserveCapacity(targetLayerCount)
            for _ in 0..<targetLayerCount {
                var row = [UInt16]()
                row.reserveCapacity(hiddenSize)
                for _ in 0..<hiddenSize {
                    row.append(try readU16())
                }
                means.append(row)
            }
            records.append(
                Record(
                    position: pos, tokenID: tok, greedyTokenID: greedy,
                    routedExperts: experts, targetHiddenMeansBF16: means))
        }
        return (header, records)
    }

    private static func appendLE(_ data: inout Data, _ value: UInt32) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func appendLE(_ data: inout Data, _ value: Int32) {
        appendLE(&data, UInt32(bitPattern: value))
    }

    private static func appendLE(_ data: inout Data, _ value: UInt16) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }
}

import Darwin
import Foundation
import MLX
import StorageCore

/// An Engram row-address source whose n-gram state can leave the process.
///
/// The addresses a token gets depend on the tokens before it, so a generation
/// that is put down and picked up again has to carry that history. It is a
/// separate protocol rather than two more requirements on
/// ``DeepSeekV41EngramIndexSource`` because a source that cannot be carried
/// should be refused by name when a snapshot is asked for, not be made to
/// pretend.
public protocol DeepSeekV41RestorableEngramIndexSource: DeepSeekV41EngramIndexSource {
    /// Everything the source would need to produce the same next rows.
    var sessionStateWords: [Int64] { get }
    /// Put back what ``sessionStateWords`` returned, on a freshly built source.
    func restoreSessionState(words: [Int64]) throws
}

extension DeepSeekV41PublishedEngramIndexSource: DeepSeekV41RestorableEngramIndexSource {
    public var sessionStateWords: [Int64] { hasher.stateWords }

    public func restoreSessionState(words: [Int64]) throws {
        try hasher.restore(stateWords: words)
    }
}

/// The two facts about the weights a snapshot is bound to that the model
/// cannot see for itself: which publication was opened, and the digest of its
/// `index.json`. The caller that opened the container supplies them.
public struct DeepSeekV41SessionBinding: Codable, Equatable, Sendable {
    public let publicationRevision: String
    public let indexSHA256: String

    public init(publicationRevision: String, indexSHA256: String) {
        self.publicationRevision = publicationRevision
        self.indexSHA256 = indexSHA256
    }
}

/// Why a snapshot was not written or not restored, naming the field.
public struct DeepSeekV41SessionRefusal: Error, CustomStringConvertible, Equatable {
    public let field: String
    public let detail: String

    public init(field: String, detail: String) {
        self.field = field
        self.detail = detail
    }

    public var description: String { "V4.1 session state refused at \(field): \(detail)" }
}

/// What a written snapshot holds and what this snapshot call wrote.
public struct DeepSeekV41SessionSnapshotSummary: Sendable, Equatable {
    /// Total size of the session file on disk after this snapshot.
    public let fileBytes: UInt64
    /// Bytes written by this snapshot call: the full file on a base write or
    /// compaction, the appended delta frame bytes on an incremental append, or
    /// `0` on a no-op same-position snapshot.
    public let writtenBytes: UInt64
    /// Payload tensor bytes written by this snapshot call (`0` on a no-op).
    public let tensorBytes: UInt64
    /// Positions held by the session file after this snapshot.
    public let positions: Int
    /// Cumulative token SHA-256 of the positions held by the session file.
    public let tokenSHA256: String
    /// Whether this call appended an incremental delta frame rather than
    /// writing a fresh v3 base frame or performing a no-op.
    public let isDelta: Bool
    /// Number of delta frames currently chained after the v3 base frame (`0`
    /// on a base-only file).
    public let deltaFrameCount: Int

    public init(
        fileBytes: UInt64,
        writtenBytes: UInt64? = nil,
        tensorBytes: UInt64,
        positions: Int,
        tokenSHA256: String,
        isDelta: Bool = false,
        deltaFrameCount: Int = 0
    ) {
        self.fileBytes = fileBytes
        self.writtenBytes = writtenBytes ?? fileBytes
        self.tensorBytes = tensorBytes
        self.positions = positions
        self.tokenSHA256 = tokenSHA256
        self.isDelta = isDelta
        self.deltaFrameCount = deltaFrameCount
    }
}

/// A complete V4.1 generation state on disk: everything a decode step reads
/// that is neither a weight nor its own input token.
///
/// ## What a step reads
///
/// | entry | where | carried as |
/// | --- | --- | --- |
/// | window ring, `[window, windowRowBytes]` uint8 (FP8 E4M3FN + E8M0 block-32) | every block | `block.<b>.window` (base), `windows.sparse` / `windows.full` (delta) |
/// | ring write cursor | every block | not stored: it is `position % window` |
/// | main KV latents, `[rows, compressedRowBytes]` uint8 (FP4 E2M1 + E4M3FN block-16) | KV sources (`mode == .full`) | `block.<b>.compressed` (base), `block.<b>.compressed.delta` (delta) |
/// | index keys, `[rows, indexKeyRowBytes]` uint8 (FP4 E2M1 + E8M0 block-32) | KV sources | `block.<b>.indexKeys` (base), `block.<b>.indexKeys.delta` (delta) |
/// | compressor partial group, `[ratio, head_dim]` float32 values and scores | ratio-2 KV sources | `block.<b>.compressor.values`, `.scores` |
/// | shared runtime: published main KV and index keys | ``DeepSeekV41SharedAttentionRuntime`` | `shared.compressedKeyValues`, `shared.indexKeys` (or source block refs in delta) |
/// | shared runtime: Top-K for Reuse blocks, candidate pool | same | `shared.topK.*`, `shared.candidateMask.*` |
/// | shared runtime: last index score rows | same (diagnostic, never read) | `shared.lastIndexScoreRows.*` (or carried forward when unchanged in delta) |
/// | Engram n-gram history | the generation's index source | header `engramIndexState` |
/// | positions consumed, token ids consumed | ``DeepSeekV41GenerationState`` | header `positions`, `tokens`, and `tokens` / `tokens.delta` |
/// | the length of the position-0 prefill block | same | header `firstBlockTokens` |
/// | the longest pass that block was prefilled in | same | header `prefillPassTokens` (absent: one pass) |
/// | every later turn's block: start, ids, longest pass | same | header `laterBlocks` (absent: every later id one pass) |
///
/// The hyper-connection carry is **not** state: every pass starts from
/// `make_identity_pre_mix` and threads `pre_mix` through its own blocks only.
///
/// The shared runtime is carried because the reference carries it (see
/// ``DeepSeekV41GenerationState``). At the configurations this runner reads,
/// the first compressing block is both a KV source and an index source, so every
/// one of its fields is overwritten before any block of the next pass reads it;
/// the snapshot holds them anyway, because "never read" is a property of a
/// configuration and the file is not allowed to depend on one.
///
/// ## The file
///
/// ```text
/// Base frame (atomic replace):
///   "MRV41SS\n"                  8 bytes
///   header length                UInt64, little-endian
///   header                       JSON, sorted keys (version 3)
///   payload                      every tensor, contiguous, little-endian
///
/// Zero or more appended delta frames (strict prefix extensions):
///   "MRV41SD\n"                  8 bytes
///   header length                UInt64, little-endian
///   delta header                 JSON, sorted keys (version 3, parent-chained)
///   payload                      sparse or full windows, appended KV/index-key
///                                tail slices, compressor states, shared delta,
///                                and newly consumed token ids
/// ```
///
/// Each delta frame chains to its parent via `parentPositions` and
/// `parentTokenSHA256` and carries its own `payloadSHA256`, `deltaTokens.sha256`,
/// and cumulative `tokens.sha256`. ``restore(from:model:binding:decodePositionLimit:firstBlockTokens:)``
/// replays base + delta frames in order, refuses any tampered, corrupted, or
/// broken-chain frame by name, refuses stray non-delta bytes after a v3 base
/// with `field: "payload"`, and recovers cleanly to the last committed frame
/// if the very last trailing delta frame was truncated mid-write.
///
/// Version 3 stores the window ring, compressed KV, and index keys in their
/// native packed `uint8` row layouts (`528 B/row`, `288 B/row`, and `68 B/row`
/// at the published geometry), shrinking snapshots by ~3.5x with zero bit
/// differences. Versions 1 and 2 are refused by version.
public enum DeepSeekV41SessionState {
    public static let format = "minirun.deepseek-v41.session-state"
    public static let version = 3
    static let magic: [UInt8] = Array("MRV41SS\n".utf8)
    static let deltaMagic: [UInt8] = Array("MRV41SD\n".utf8)
    static let prefixBytes = 16
    /// Upper bound for any single frame JSON header (16 MiB) so corrupted
    /// length prefixes are refused rather than misclassified or overflowing.
    static let maxHeaderBytes: UInt64 = 16 * 1024 * 1024

    /// Thresholds governing when incremental delta frames automatically compact
    /// to a fresh atomic v3 base frame.
    struct CompactionPolicy: Sendable, Equatable {
        let maxDeltaFrames: Int
        let maxDeltaBytesFloor: UInt64

        static let `default` = CompactionPolicy(
            maxDeltaFrames: 256,
            maxDeltaBytesFloor: 16 * 1024 * 1024)
    }

    /// The configuration numbers the stored tensors' meaning depends on.
    public struct Geometry: Codable, Equatable, Sendable {
        public let layers: Int
        public let hiddenSize: Int
        public let headDimension: Int
        public let ropeHeadDimension: Int
        public let window: Int
        public let compressionRatios: [Int]
        public let keyValueSourceLayers: [Int]
        public let indexSourceLayers: [Int]
        public let candidateSourceLayer: Int
        public let indexHeadDimension: Int
        public let indexTopK: Int
        public let hyperConnectionMultiplicity: Int
        public let vocabularySize: Int
        public let engramLayerIDs: [Int]
        public let engramMaximumNGramSize: Int
        public let maximumPositionCount: Int

        public init(config: DeepSeekV41Config) {
            layers = config.numberOfLayers
            hiddenSize = config.hiddenSize
            headDimension = config.attentionHeadDimension
            ropeHeadDimension = config.ropeHeadDimension
            window = config.slidingWindow
            compressionRatios = config.compressionRatios
            keyValueSourceLayers = config.keyValueSourceLayers
            indexSourceLayers = config.indexSourceLayers
            candidateSourceLayer = config.candidateSourceLayer
            indexHeadDimension = config.indexHeadDimension
            indexTopK = config.indexTopK
            hyperConnectionMultiplicity = config.hyperConnectionMultiplicity
            vocabularySize = config.vocabularySize
            engramLayerIDs = config.engramLayerIDs
            engramMaximumNGramSize = config.engramMaximumNGramSize
            maximumPositionCount = config.maximumPositionCount
        }
    }

    struct TokenDigest: Codable, Equatable {
        let count: Int
        let sha256: String
    }

    struct TensorEntry: Codable, Equatable {
        let name: String
        let dtype: String
        let shape: [Int]
        let offset: UInt64
        let bytes: UInt64
    }

    struct Header: Codable {
        let format: String
        let version: Int
        let binding: DeepSeekV41SessionBinding
        let inferenceRevision: String
        let geometry: Geometry
        let positions: Int
        let positionLimit: Int
        let tokens: TokenDigest
        /// Optional only so that an older file reaches the version check and
        /// is refused there by name, rather than failing to decode.
        let firstBlockTokens: Int?
        /// Absent in a file written before passes existed: one pass.
        let prefillPassTokens: Int?
        /// Absent when every later id went one pass of its own.
        let laterBlocks: [DeepSeekV41LaterBlock]?
        let engramIndexState: [Int64]?
        let tensors: [TensorEntry]
        let payloadBytes: UInt64
        let payloadSHA256: String
    }

    struct DeltaHeader: Codable {
        let format: String
        let version: Int
        let parentPositions: Int
        let parentTokenSHA256: String
        let positions: Int
        let positionLimit: Int
        let tokens: TokenDigest
        let deltaTokens: TokenDigest
        let prefillPassTokens: Int?
        let laterBlocks: [DeepSeekV41LaterBlock]?
        let engramIndexState: [Int64]?
        let windowMode: String
        let sharedCompressedSourceBlock: Int?
        let sharedIndexKeysSourceBlock: Int?
        let keepPreviousLastIndexScoreRows: Bool?
        let lastIndexScoreRowsSHA256: String?
        let tensors: [TensorEntry]
        let payloadBytes: UInt64
        let payloadSHA256: String
    }

    /// SHA-256 over the ids as little-endian `UInt32`, the digest the header
    /// carries.
    public static func tokenSHA256(_ tokenIDs: [Int]) -> String {
        var hasher = SHA256.Hasher()
        updateTokenHasher(&hasher, tokenIDs: tokenIDs[...])
        return SHA256.hexString(hasher.finalize())
    }

    /// Lightweight inspection of the latest committed position held in `url`
    /// (walking only base and delta JSON headers via `pread`, ignoring any
    /// truncated trailing delta frame).
    public static func inspectedPositions(at url: URL) throws -> Int {
        guard let chain = inspectChain(at: url) else {
            throw DeepSeekV41SessionRefusal(
                field: "file", detail: "\(url.path) is not a valid V4.1 session state file")
        }
        return chain.positions
    }

    // MARK: - Snapshot

    /// Write `state` to `url`: appends a self-verifying `MRV41SD\n` delta frame
    /// when `url` holds a compatible prefix chain under compaction thresholds,
    /// performs a no-op when `url` already holds the same position and metadata,
    /// or atomically writes a fresh v3 base frame otherwise.
    ///
    /// Evaluates every array the snapshot reads, which a decode step would do
    /// anyway; it changes no value.
    @discardableResult
    public static func snapshot(
        _ state: DeepSeekV41GenerationState,
        model: DeepSeekV41Model,
        binding: DeepSeekV41SessionBinding,
        to url: URL
    ) throws -> DeepSeekV41SessionSnapshotSummary {
        try snapshot(state, model: model, binding: binding, to: url, compaction: .default)
    }

    @discardableResult
    static func snapshot(
        _ state: DeepSeekV41GenerationState,
        model: DeepSeekV41Model,
        binding: DeepSeekV41SessionBinding,
        to url: URL,
        compaction: CompactionPolicy
    ) throws -> DeepSeekV41SessionSnapshotSummary {
        try requireLittleEndian()
        let config = model.config
        guard state.caches.count == config.numberOfLayers, state.nextPosition > 0 else {
            throw DeepSeekV41SessionRefusal(
                field: "state",
                detail: "a released or never-prefilled generation has nothing to snapshot")
        }
        guard state.consumedTokenIDs.count == state.nextPosition else {
            throw DeepSeekV41SessionRefusal(
                field: "tokens",
                detail: "\(state.consumedTokenIDs.count) ids recorded against "
                    + "\(state.nextPosition) positions consumed")
        }
        guard state.firstBlockTokenCount > 0,
            state.firstBlockTokenCount <= state.nextPosition
        else {
            throw DeepSeekV41SessionRefusal(
                field: "firstBlockTokens",
                detail: "a first block of \(state.firstBlockTokenCount) ids cannot open "
                    + "\(state.nextPosition) positions")
        }
        for id in state.consumedTokenIDs {
            guard UInt32(exactly: id) != nil else {
                throw DeepSeekV41SessionRefusal(
                    field: "tokens", detail: "token id \(id) does not fit a UInt32")
            }
        }
        var engramWords: [Int64]?
        if !config.engramLayerIDs.isEmpty {
            guard let source = state.engramIndices as? any DeepSeekV41RestorableEngramIndexSource
            else {
                throw DeepSeekV41SessionRefusal(
                    field: "engramIndexState",
                    detail: "this generation's Engram row-address source cannot be carried")
            }
            engramWords = source.sessionStateWords
        }

        let geometry = Geometry(config: config)
        if let existing = inspectChain(at: url),
            existing.baseHeader.format == format,
            existing.baseHeader.version == version,
            existing.baseHeader.binding == binding,
            existing.baseHeader.inferenceRevision == DeepSeekV41UpstreamInference.revision,
            existing.baseHeader.geometry == geometry,
            existing.firstBlockTokens == state.firstBlockTokenCount,
            existing.prefillPassTokens == state.prefillPassTokenCount
        {
            if existing.positions == state.nextPosition {
                let currentDigest = tokenSHA256(state.consumedTokenIDs)
                if currentDigest == existing.tokenSHA256,
                    existing.laterBlocks == state.laterBlockSpans,
                    existing.engramIndexState == engramWords
                {
                    if existing.hasTruncatedTail {
                        try? truncateFile(at: url, to: existing.validEnd)
                    }
                    return DeepSeekV41SessionSnapshotSummary(
                        fileBytes: existing.validEnd,
                        writtenBytes: 0,
                        tensorBytes: 0,
                        positions: state.nextPosition,
                        tokenSHA256: currentDigest,
                        isDelta: false,
                        deltaFrameCount: existing.deltaCount)
                }
            } else if existing.positions < state.nextPosition,
                laterBlocksExtend(
                    existing.laterBlocks, into: state.laterBlockSpans, from: existing.positions)
            {
                let byteBudget = Swift.max(
                    existing.baseHeader.payloadBytes, compaction.maxDeltaBytesFloor)
                if existing.deltaCount < compaction.maxDeltaFrames,
                    existing.totalDeltaBytes < byteBudget
                {
                    var cumulativeHasher = SHA256.Hasher()
                    updateTokenHasher(
                        &cumulativeHasher,
                        tokenIDs: state.consumedTokenIDs[0..<existing.positions])
                    let prefixDigest = SHA256.hexString({
                        var copy = cumulativeHasher
                        return copy.finalize()
                    }())
                    if prefixDigest == existing.tokenSHA256 {
                        if let appended = try appendDeltaFrame(
                            state: state,
                            model: model,
                            engramWords: engramWords,
                            existing: existing,
                            cumulativeHasher: &cumulativeHasher,
                            compactionByteBudget: byteBudget,
                            to: url)
                        {
                            return appended
                        }
                    }
                }
            }
        }

        return try writeFullBaseSnapshot(
            state: state,
            model: model,
            binding: binding,
            geometry: geometry,
            engramWords: engramWords,
            to: url)
    }

    private static func writeFullBaseSnapshot(
        state: DeepSeekV41GenerationState,
        model: DeepSeekV41Model,
        binding: DeepSeekV41SessionBinding,
        geometry: Geometry,
        engramWords: [Int64]?,
        to url: URL
    ) throws -> DeepSeekV41SessionSnapshotSummary {
        var writer = PayloadWriter()
        for (block, caches) in state.caches.enumerated() {
            try writer.append("block.\(block).window", caches.packedWindow)
            if let compressed = caches.compressedRows {
                try writer.append("block.\(block).compressed", compressed)
            }
            if let keys = caches.indexKeyRows {
                try writer.append("block.\(block).indexKeys", keys)
            }
            if let compressor = caches.compressorState {
                try writer.append("block.\(block).compressor.values", compressor.values)
                try writer.append("block.\(block).compressor.scores", compressor.scores)
            }
        }
        let shared = state.shared
        if let compressed = shared.publishedCompressed {
            try writer.append("shared.compressedKeyValues", compressed)
        }
        if let keys = shared.publishedIndexKeys {
            try writer.append("shared.indexKeys", keys)
        }
        if let rows = shared.topKIndices {
            writer.appendRows("shared.topK", rows, dtype: "int64") { value, bytes in
                withUnsafeBytes(of: Int64(value).littleEndian) { bytes.append(contentsOf: $0) }
            }
        }
        if let rows = shared.candidateMask {
            writer.appendRows("shared.candidateMask", rows, dtype: "uint8") { value, bytes in
                bytes.append(value ? 1 : 0)
            }
        }
        if let rows = shared.lastIndexScoreRows {
            writer.appendRows("shared.lastIndexScoreRows", rows, dtype: "float32") {
                value, bytes in
                withUnsafeBytes(of: value.bitPattern.littleEndian) {
                    bytes.append(contentsOf: $0)
                }
            }
        }
        var tokenBytes = Data()
        tokenBytes.reserveCapacity(state.consumedTokenIDs.count * 4)
        for id in state.consumedTokenIDs {
            let word = UInt32(id).littleEndian
            withUnsafeBytes(of: word) { tokenBytes.append(contentsOf: $0) }
        }
        writer.appendRaw(
            "tokens", dtype: "uint32", shape: [state.consumedTokenIDs.count], bytes: tokenBytes)

        let tokenDigest = SHA256.hexString(SHA256.hash(tokenBytes))
        let header = Header(
            format: format,
            version: version,
            binding: binding,
            inferenceRevision: DeepSeekV41UpstreamInference.revision,
            geometry: geometry,
            positions: state.nextPosition,
            positionLimit: state.positionLimit,
            tokens: TokenDigest(count: state.consumedTokenIDs.count, sha256: tokenDigest),
            firstBlockTokens: state.firstBlockTokenCount,
            prefillPassTokens: state.prefillPassTokenCount == state.firstBlockTokenCount
                ? nil : state.prefillPassTokenCount,
            laterBlocks: state.laterBlockSpans.isEmpty ? nil : state.laterBlockSpans,
            engramIndexState: engramWords,
            tensors: writer.entries,
            payloadBytes: UInt64(writer.payload.count),
            payloadSHA256: SHA256.hexString(SHA256.hash(writer.payload)))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let headerData = try encoder.encode(header)

        var prefix = Data(capacity: prefixBytes)
        prefix.append(contentsOf: magic)
        withUnsafeBytes(of: UInt64(headerData.count).littleEndian) {
            prefix.append(contentsOf: $0)
        }
        let totalBytes = UInt64(prefix.count + headerData.count + writer.payload.count)
        try writeAtomically(chunks: [prefix, headerData, writer.payload], to: url)
        return DeepSeekV41SessionSnapshotSummary(
            fileBytes: totalBytes,
            writtenBytes: totalBytes,
            tensorBytes: UInt64(writer.payload.count),
            positions: state.nextPosition,
            tokenSHA256: tokenDigest,
            isDelta: false,
            deltaFrameCount: 0)
    }

    /// Build and append a delta frame onto `existing` at `url`, or return `nil`
    /// if appending would breach the compaction byte budget or the file changed
    /// concurrently (signaling the caller to compact to a fresh v3 base).
    private static func appendDeltaFrame(
        state: DeepSeekV41GenerationState,
        model: DeepSeekV41Model,
        engramWords: [Int64]?,
        existing: InspectedChain,
        cumulativeHasher: inout SHA256.Hasher,
        compactionByteBudget: UInt64,
        to url: URL
    ) throws -> DeepSeekV41SessionSnapshotSummary? {
        let config = model.config
        let prevPositions = existing.positions
        let nextPosition = state.nextPosition
        let deltaPositions = nextPosition - prevPositions
        let windowSize = config.slidingWindow
        let layers = config.numberOfLayers
        let windowRowBytes = DeepSeekV41PackedKV.windowRowBytes(
            headDimension: config.attentionHeadDimension)

        var writer = PayloadWriter()

        // 1. Windows: sparse slots when deltaPositions < windowSize, full ring otherwise.
        let windowMode: String
        if deltaPositions < windowSize {
            windowMode = "sparse"
            let startSlot = prevPositions % windowSize
            let firstCount = Swift.min(deltaPositions, windowSize - startSlot)
            let secondCount = deltaPositions - firstCount
            var sparseBytes = Data()
            sparseBytes.reserveCapacity(layers * deltaPositions * windowRowBytes)
            for (block, caches) in state.caches.enumerated() {
                let window = caches.packedWindow
                guard window.dtype == .uint8, window.shape == [windowSize, windowRowBytes] else {
                    throw DeepSeekV41SessionRefusal(
                        field: "block.\(block).window",
                        detail: "expected uint8 [\(windowSize), \(windowRowBytes)], got "
                            + "\(window.dtype) \(window.shape)")
                }
                let firstSlice = window[startSlot..<(startSlot + firstCount), 0...]
                sparseBytes.append(firstSlice.asData(access: .copy).data)
                if secondCount > 0 {
                    let secondSlice = window[0..<secondCount, 0...]
                    sparseBytes.append(secondSlice.asData(access: .copy).data)
                }
            }
            writer.appendRaw(
                "windows.sparse", dtype: "uint8",
                shape: [layers, deltaPositions, windowRowBytes], bytes: sparseBytes)
        } else {
            windowMode = "full"
            var fullBytes = Data()
            fullBytes.reserveCapacity(layers * windowSize * windowRowBytes)
            for (block, caches) in state.caches.enumerated() {
                let window = caches.packedWindow
                guard window.dtype == .uint8, window.shape == [windowSize, windowRowBytes] else {
                    throw DeepSeekV41SessionRefusal(
                        field: "block.\(block).window",
                        detail: "expected uint8 [\(windowSize), \(windowRowBytes)], got "
                            + "\(window.dtype) \(window.shape)")
                }
                fullBytes.append(window.asData(access: .copy).data)
            }
            writer.appendRaw(
                "windows.full", dtype: "uint8",
                shape: [layers, windowSize, windowRowBytes], bytes: fullBytes)
        }

        // 2. Per-block appended compressed KV / index keys tail slices and compressor states.
        for (block, caches) in state.caches.enumerated() {
            let blockGeometry = model.geometries[block]
            let ownsKeyValues = blockGeometry.mode == .full && blockGeometry.compressionRatio > 0
            if ownsKeyValues {
                let prevRows = prevPositions / blockGeometry.compressionRatio
                let newRows = nextPosition / blockGeometry.compressionRatio
                let addedRows = newRows - prevRows
                if addedRows > 0 {
                    guard let compressed = caches.compressedRows, compressed.count == newRows else {
                        throw DeepSeekV41SessionRefusal(
                            field: "block.\(block).compressed",
                            detail: "expected \(newRows) rows, got "
                                + "\(caches.compressedRows?.count ?? 0)")
                    }
                    guard let keys = caches.indexKeyRows, keys.count == newRows else {
                        throw DeepSeekV41SessionRefusal(
                            field: "block.\(block).indexKeys",
                            detail: "expected \(newRows) rows, got "
                                + "\(caches.indexKeyRows?.count ?? 0)")
                    }
                    try writer.appendSlice(
                        "block.\(block).compressed.delta", compressed, from: prevRows)
                    try writer.appendSlice(
                        "block.\(block).indexKeys.delta", keys, from: prevRows)
                }
            }
            if let compressor = caches.compressorState {
                try writer.append("block.\(block).compressor.values", compressor.values)
                try writer.append("block.\(block).compressor.scores", compressor.scores)
            }
        }

        // 3. Shared runtime: reference owning block when identical (0 bytes), fallback otherwise.
        let shared = state.shared
        var sharedCompressedSourceBlock: Int?
        if let compressed = shared.publishedCompressed {
            if let sourceBlock = matchingCompressedSourceBlock(
                compressed, caches: state.caches, geometries: model.geometries)
            {
                sharedCompressedSourceBlock = sourceBlock
            } else {
                try writer.append("shared.compressedKeyValues", compressed)
            }
        }
        var sharedIndexKeysSourceBlock: Int?
        if let keys = shared.publishedIndexKeys {
            if let sourceBlock = matchingIndexKeysSourceBlock(
                keys, caches: state.caches, geometries: model.geometries)
            {
                sharedIndexKeysSourceBlock = sourceBlock
            } else {
                try writer.append("shared.indexKeys", keys)
            }
        }
        if let rows = shared.topKIndices {
            let fitsInt32 = rows.allSatisfy { row in
                row.allSatisfy { Int32(exactly: $0) != nil }
            }
            if fitsInt32 {
                writer.appendRows("shared.topK", rows, dtype: "int32") { value, bytes in
                    withUnsafeBytes(of: Int32(value).littleEndian) {
                        bytes.append(contentsOf: $0)
                    }
                }
            } else {
                writer.appendRows("shared.topK", rows, dtype: "int64") { value, bytes in
                    withUnsafeBytes(of: Int64(value).littleEndian) {
                        bytes.append(contentsOf: $0)
                    }
                }
            }
        }
        if let rows = shared.candidateMask {
            writer.appendBitPackedRows("shared.candidateMask", rows)
        }
        var keepPreviousLastIndexScoreRows: Bool?
        var lastIndexScoreRowsSHA256: String?
        if let rows = shared.lastIndexScoreRows {
            let digest = Self.hashFloatRows(rows)
            lastIndexScoreRowsSHA256 = digest
            let matchesPrevious: Bool
            if existing.deltaCount > 0 {
                matchesPrevious = (existing.lastIndexScoreRowsSHA256 == digest)
            } else {
                matchesPrevious = Self.baseLastIndexScoreRowsMatches(
                    at: url, existing: existing, expectedRows: rows, expectedSHA256: digest)
            }
            if matchesPrevious {
                keepPreviousLastIndexScoreRows = true
            } else {
                writer.appendRows("shared.lastIndexScoreRows", rows, dtype: "float32") {
                    value, bytes in
                    withUnsafeBytes(of: value.bitPattern.littleEndian) {
                        bytes.append(contentsOf: $0)
                    }
                }
            }
        }

        // 4. Newly consumed token IDs.
        var deltaTokenBytes = Data()
        deltaTokenBytes.reserveCapacity(deltaPositions * 4)
        for id in state.consumedTokenIDs[prevPositions..<nextPosition] {
            let word = UInt32(id).littleEndian
            withUnsafeBytes(of: word) { deltaTokenBytes.append(contentsOf: $0) }
        }
        cumulativeHasher.update(deltaTokenBytes)
        let cumulativeTokenDigest = SHA256.hexString(cumulativeHasher.finalize())
        let deltaTokenDigest = SHA256.hexString(SHA256.hash(deltaTokenBytes))
        writer.appendRaw(
            "tokens.delta", dtype: "uint32", shape: [deltaPositions], bytes: deltaTokenBytes)

        let deltaHeader = DeltaHeader(
            format: format,
            version: version,
            parentPositions: prevPositions,
            parentTokenSHA256: existing.tokenSHA256,
            positions: nextPosition,
            positionLimit: state.positionLimit,
            tokens: TokenDigest(count: nextPosition, sha256: cumulativeTokenDigest),
            deltaTokens: TokenDigest(count: deltaPositions, sha256: deltaTokenDigest),
            prefillPassTokens: state.prefillPassTokenCount == state.firstBlockTokenCount
                ? nil : state.prefillPassTokenCount,
            laterBlocks: state.laterBlockSpans.isEmpty ? nil : state.laterBlockSpans,
            engramIndexState: engramWords,
            windowMode: windowMode,
            sharedCompressedSourceBlock: sharedCompressedSourceBlock,
            sharedIndexKeysSourceBlock: sharedIndexKeysSourceBlock,
            keepPreviousLastIndexScoreRows: keepPreviousLastIndexScoreRows,
            lastIndexScoreRowsSHA256: lastIndexScoreRowsSHA256,
            tensors: writer.entries,
            payloadBytes: UInt64(writer.payload.count),
            payloadSHA256: SHA256.hexString(SHA256.hash(writer.payload)))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let headerData = try encoder.encode(deltaHeader)

        let frameBytes = UInt64(prefixBytes + headerData.count + writer.payload.count)
        let projectedDeltaBytes = existing.totalDeltaBytes.addingReportingOverflow(frameBytes)
        if existing.deltaCount > 0,
            projectedDeltaBytes.overflow || projectedDeltaBytes.partialValue > compactionByteBudget
        {
            return nil
        }

        var frame = Data(capacity: Int(frameBytes))
        frame.append(contentsOf: deltaMagic)
        withUnsafeBytes(of: UInt64(headerData.count).littleEndian) {
            frame.append(contentsOf: $0)
        }
        frame.append(headerData)
        frame.append(writer.payload)

        guard
            try appendBytes(
                frame, to: url, expectedOffset: existing.validEnd,
                truncateTail: existing.hasTruncatedTail)
        else {
            return nil
        }
        return DeepSeekV41SessionSnapshotSummary(
            fileBytes: existing.validEnd + frameBytes,
            writtenBytes: frameBytes,
            tensorBytes: UInt64(writer.payload.count),
            positions: nextPosition,
            tokenSHA256: cumulativeTokenDigest,
            isDelta: true,
            deltaFrameCount: existing.deltaCount + 1)
    }

    // MARK: - Restore

    /// Rebuild a generation state for `model` from `url`.
    ///
    /// Replays the v3 base frame followed by any chained `MRV41SD\n` delta
    /// frames in order. Recovers cleanly to the last committed frame if the
    /// very last trailing delta frame was truncated mid-write.
    ///
    /// - Parameter decodePositionLimit: the ceiling for the run that continues
    ///   it. It must cover the positions already consumed and lie inside the
    ///   positions `model` was built for.
    /// - Parameter firstBlockTokens: the first-turn block the caller's
    ///   conversation was split at. A state opened with a different block is a
    ///   different computation of the same ids, and is refused by name. Nil
    ///   accepts whatever block the file records.
    public static func restore(
        from url: URL,
        model: DeepSeekV41Model,
        binding: DeepSeekV41SessionBinding,
        decodePositionLimit: Int,
        firstBlockTokens expectedFirstBlock: Int? = nil
    ) throws -> DeepSeekV41GenerationState {
        try requireLittleEndian()
        let file: Data
        do {
            file = try Data(contentsOf: url, options: .mappedIfSafe)
        } catch {
            throw DeepSeekV41SessionRefusal(
                field: "file", detail: "\(url.path) cannot be read: \(error)")
        }
        guard file.count >= prefixBytes else {
            throw DeepSeekV41SessionRefusal(
                field: "file", detail: "truncated: \(file.count) B is shorter than the prefix")
        }
        guard Array(file.prefix(magic.count)) == magic else {
            throw DeepSeekV41SessionRefusal(
                field: "magic", detail: "this is not a V4.1 session state file")
        }
        let headerLength = file.withUnsafeBytes {
            UInt64(littleEndian: $0.loadUnaligned(fromByteOffset: magic.count, as: UInt64.self))
        }
        guard headerLength <= UInt64(file.count - prefixBytes) else {
            throw DeepSeekV41SessionRefusal(
                field: "header",
                detail: "truncated: the header declares \(headerLength) B and the file holds "
                    + "\(file.count - prefixBytes) B after the prefix")
        }
        let headerEnd = prefixBytes + Int(headerLength)
        let header: Header
        do {
            header = try JSONDecoder().decode(
                Header.self, from: file.subdata(in: prefixBytes..<headerEnd))
        } catch {
            throw DeepSeekV41SessionRefusal(
                field: "header", detail: "the header does not decode: \(error)")
        }

        func require(_ condition: Bool, _ field: String, _ detail: @autoclosure () -> String)
            throws
        {
            if !condition { throw DeepSeekV41SessionRefusal(field: field, detail: detail()) }
        }
        try require(
            header.format == format, "format", "\(header.format) is not \(format)")
        try require(
            header.version == version, "version",
            "format version \(header.version); this build reads \(version)")
        try require(
            header.binding.publicationRevision == binding.publicationRevision,
            "binding.publicationRevision",
            "written against \(header.binding.publicationRevision), opened "
                + binding.publicationRevision)
        try require(
            header.binding.indexSHA256 == binding.indexSHA256, "binding.indexSHA256",
            "written against index.json \(header.binding.indexSHA256), opened "
                + binding.indexSHA256)
        try require(
            header.inferenceRevision == DeepSeekV41UpstreamInference.revision,
            "inferenceRevision",
            "written by the arithmetic of \(header.inferenceRevision); this runner "
                + "implements \(DeepSeekV41UpstreamInference.revision)")
        let config = model.config
        let geometry = Geometry(config: config)
        if header.geometry != geometry {
            throw DeepSeekV41SessionRefusal(
                field: "geometry." + (try firstDifference(header.geometry, geometry)),
                detail: "the snapshot's configuration is not this model's")
        }

        let afterHeaderBytes = UInt64(file.count - headerEnd)
        try require(
            header.payloadBytes <= afterHeaderBytes, "payload",
            "truncated or extended: the header declares \(header.payloadBytes) B and the "
                + "file holds \(afterHeaderBytes) B")
        let baseEnd = headerEnd + Int(header.payloadBytes)
        if baseEnd < file.count {
            // Trailing bytes exist after the v3 base payload: unless they begin
            // with a valid (or truncated) `MRV41SD\n` delta magic, refuse at
            // `payload` so stray trailing bytes keep the v3 refusal contract.
            let checkLength = Swift.min(deltaMagic.count, file.count - baseEnd)
            let matchesDeltaPrefix = file[baseEnd..<(baseEnd + checkLength)]
                .elementsEqual(deltaMagic.prefix(checkLength))
            try require(
                matchesDeltaPrefix, "payload",
                "truncated or extended: the header declares \(header.payloadBytes) B and the "
                    + "file holds \(afterHeaderBytes) B")
        }

        let basePayload = file[headerEnd..<baseEnd]
        try require(
            Self.sha256Hex(basePayload) == header.payloadSHA256, "payloadSHA256",
            "the payload does not hash to the header's digest")

        let reader = try PayloadReader(entries: header.tensors, payload: basePayload)
        let tokenBytes = try reader.raw("tokens", dtype: "uint32")
        try require(
            tokenBytes.shape == [header.tokens.count], "tokens.count",
            "the header declares \(header.tokens.count) ids and the payload holds "
                + "\(tokenBytes.shape)")
        var tokens: [Int] = tokenBytes.data.withUnsafeBytes { raw in
            (0..<header.tokens.count).map {
                Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)))
            }
        }
        var runningTokenHasher = SHA256.Hasher()
        runningTokenHasher.update(tokenBytes.data)
        let baseTokenDigest = SHA256.hexString({
            var copy = runningTokenHasher
            return copy.finalize()
        }())
        try require(
            baseTokenDigest == header.tokens.sha256, "tokens.sha256",
            "the stored ids do not hash to the header's digest")
        try require(
            header.positions == tokens.count && header.positions > 0, "positions",
            "\(header.positions) positions against \(tokens.count) ids")
        try require(
            tokens.allSatisfy { $0 < config.vocabularySize }, "tokens",
            "an id lies outside the \(config.vocabularySize)-entry vocabulary")
        guard let firstBlock = header.firstBlockTokens, firstBlock > 0,
            firstBlock <= header.positions
        else {
            throw DeepSeekV41SessionRefusal(
                field: "firstBlockTokens",
                detail: "the header records a first block of "
                    + "\(header.firstBlockTokens.map(String.init) ?? "no") ids for "
                    + "\(header.positions) positions")
        }
        let passTokens = header.prefillPassTokens ?? firstBlock
        try require(
            passTokens >= 1 && passTokens <= firstBlock, "prefillPassTokens",
            "the header records passes of \(passTokens) ids for a \(firstBlock)-id first block")
        var laterBlocks = header.laterBlocks ?? []
        try validateLaterBlocks(
            laterBlocks, firstBlock: firstBlock, positions: header.positions, field: "laterBlocks")
        if let expectedFirstBlock {
            try require(
                firstBlock == expectedFirstBlock, "firstBlockTokens",
                "the state was opened with a \(firstBlock)-id first block and this "
                    + "conversation's first turn is \(expectedFirstBlock) ids")
        }
        try require(
            decodePositionLimit >= header.positions
                && decodePositionLimit <= model.positionCount,
            "decodePositionLimit",
            "\(decodePositionLimit) must cover the \(header.positions) positions consumed "
                + "and lie inside the \(model.positionCount) this model was built for")

        let layers = config.numberOfLayers
        let windowSize = config.slidingWindow
        let windowRowBytes = DeepSeekV41PackedKV.windowRowBytes(
            headDimension: config.attentionHeadDimension)
        let compressedRowBytes = DeepSeekV41PackedKV.compressedRowBytes(
            headDimension: config.attentionHeadDimension)
        let indexKeyRowBytes = DeepSeekV41PackedKV.indexKeyRowBytes(
            indexHeadDimension: config.indexHeadDimension)

        // Keep window rings in host Data during base + delta replay so replaying
        // many sparse deltas does pure byte copies with zero MLX graph buildup.
        var windowBuffers = [Data]()
        windowBuffers.reserveCapacity(layers)
        var caches = [DeepSeekV41AttentionCaches]()
        caches.reserveCapacity(layers)
        var lastKVSourceBlock: Int?
        for block in 0..<layers {
            let blockGeometry = model.geometries[block]
            var cache = try DeepSeekV41AttentionCaches(geometry: blockGeometry)
            let windowRaw = try reader.raw(
                "block.\(block).window", dtype: "uint8",
                shape: [blockGeometry.windowSize, windowRowBytes])
            windowBuffers.append(windowRaw)
            let ownsKeyValues = blockGeometry.mode == .full && blockGeometry.compressionRatio > 0
            let rows = ownsKeyValues ? header.positions / blockGeometry.compressionRatio : 0
            if rows > 0 {
                lastKVSourceBlock = block
                cache.compressedRows = DeepSeekV41CompressedRows(
                    try reader.array(
                        "block.\(block).compressed", dtype: "uint8",
                        shape: [rows, compressedRowBytes]))
                cache.indexKeyRows = DeepSeekV41CompressedRows(
                    try reader.array(
                        "block.\(block).indexKeys", dtype: "uint8",
                        shape: [rows, indexKeyRowBytes]))
            } else {
                try reader.requireAbsent("block.\(block).compressed")
                try reader.requireAbsent("block.\(block).indexKeys")
            }
            if cache.compressorState != nil {
                let shape = [blockGeometry.compressionRatio, blockGeometry.headDimension]
                cache.compressorState = DeepSeekV41Compressor.State(
                    values: try reader.array(
                        "block.\(block).compressor.values", dtype: "float32", shape: shape),
                    scores: try reader.array(
                        "block.\(block).compressor.scores", dtype: "float32", shape: shape))
            } else {
                try reader.requireAbsent("block.\(block).compressor.values")
                try reader.requireAbsent("block.\(block).compressor.scores")
            }
            caches.append(cache)
        }

        let shared = DeepSeekV41SharedAttentionRuntime()
        if let src = lastKVSourceBlock,
            try reader.consumeIfEqualBytes(
                "shared.compressedKeyValues", to: "block.\(src).compressed", dtype: "uint8")
        {
            shared.publishedCompressed = caches[src].compressedRows
        } else if let compressed = try reader.optionalArray(
            "shared.compressedKeyValues", dtype: "uint8")
        {
            try require(
                compressed.ndim == 2 && compressed.shape[1] == compressedRowBytes,
                "shared.compressedKeyValues",
                "stored shape \(compressed.shape), expected [rows, \(compressedRowBytes)]")
            shared.publishedCompressed = DeepSeekV41CompressedRows(compressed)
        }
        if let src = lastKVSourceBlock,
            try reader.consumeIfEqualBytes(
                "shared.indexKeys", to: "block.\(src).indexKeys", dtype: "uint8")
        {
            shared.publishedIndexKeys = caches[src].indexKeyRows
        } else if let keys = try reader.optionalArray("shared.indexKeys", dtype: "uint8") {
            try require(
                keys.ndim == 2 && keys.shape[1] == indexKeyRowBytes,
                "shared.indexKeys",
                "stored shape \(keys.shape), expected [rows, \(indexKeyRowBytes)]")
            shared.publishedIndexKeys = DeepSeekV41CompressedRows(keys)
        }
        shared.topKIndices = try reader.rows("shared.topK", dtype: "int64", width: 8) {
            raw, offset in
            Int(Int64(littleEndian: raw.loadUnaligned(fromByteOffset: offset, as: Int64.self)))
        }
        shared.candidateMask = try reader.rows("shared.candidateMask", dtype: "uint8", width: 1) {
            raw, offset in raw[offset] != 0
        }
        shared.lastIndexScoreRows = try reader.rows(
            "shared.lastIndexScoreRows", dtype: "float32", width: 4
        ) { raw, offset in
            Float(
                bitPattern: UInt32(
                    littleEndian: raw.loadUnaligned(fromByteOffset: offset, as: UInt32.self)))
        }
        try reader.requireAllConsumed()

        if !config.engramLayerIDs.isEmpty {
            try require(
                header.engramIndexState != nil, "engramIndexState",
                "this configuration has Engram blocks and the snapshot carries no n-gram state")
        } else {
            try require(
                header.engramIndexState == nil, "engramIndexState",
                "the snapshot carries Engram state and this configuration has no Engram block")
        }

        // Replay zero or more appended delta frames in order.
        var runningPositions = header.positions
        var runningTokenSHA256 = header.tokens.sha256
        var engramWords = header.engramIndexState
        var offset = baseEnd
        var deltaCount = 0

        while offset < file.count {
            let remaining = file.count - offset
            let magicCheck = Swift.min(deltaMagic.count, remaining)
            let matchesDeltaMagic = file[offset..<(offset + magicCheck)]
                .elementsEqual(deltaMagic.prefix(magicCheck))
            if !matchesDeltaMagic {
                if deltaCount == 0 {
                    throw DeepSeekV41SessionRefusal(
                        field: "payload",
                        detail: "truncated or extended: unexpected bytes at offset \(offset)")
                } else {
                    throw DeepSeekV41SessionRefusal(
                        field: "delta.magic",
                        detail: "unexpected trailing bytes at offset \(offset) after "
                            + "\(deltaCount) delta frame(s)")
                }
            }
            if remaining < prefixBytes {
                // Truncated inside trailing delta magic or header length prefix.
                break
            }
            let deltaHeaderLength = file.withUnsafeBytes {
                UInt64(
                    littleEndian: $0.loadUnaligned(
                        fromByteOffset: offset + deltaMagic.count, as: UInt64.self))
            }
            try require(
                deltaHeaderLength > 0 && deltaHeaderLength <= maxHeaderBytes, "delta.header",
                "delta frame \(deltaCount) declares invalid header length \(deltaHeaderLength)")
            if UInt64(remaining) < UInt64(prefixBytes) + deltaHeaderLength {
                // Truncated inside trailing delta JSON header.
                break
            }
            let deltaHeaderStart = offset + prefixBytes
            let deltaHeaderEnd = deltaHeaderStart + Int(deltaHeaderLength)
            let deltaHeader: DeltaHeader
            do {
                deltaHeader = try JSONDecoder().decode(
                    DeltaHeader.self, from: file.subdata(in: deltaHeaderStart..<deltaHeaderEnd))
            } catch {
                throw DeepSeekV41SessionRefusal(
                    field: "delta.header",
                    detail: "delta frame \(deltaCount) header does not decode: \(error)")
            }

            try require(
                deltaHeader.format == format, "delta.format",
                "\(deltaHeader.format) is not \(format)")
            try require(
                deltaHeader.version == version, "delta.version",
                "delta frame version \(deltaHeader.version); this build reads \(version)")
            try require(
                deltaHeader.parentPositions == runningPositions, "delta.parentPositions",
                "delta frame \(deltaCount) chains to position \(deltaHeader.parentPositions), "
                    + "expected \(runningPositions)")
            try require(
                deltaHeader.parentTokenSHA256 == runningTokenSHA256, "delta.parentTokenSHA256",
                "delta frame \(deltaCount) chains to token digest "
                    + "\(deltaHeader.parentTokenSHA256), expected \(runningTokenSHA256)")
            try require(
                deltaHeader.positions > deltaHeader.parentPositions, "delta.positions",
                "delta frame \(deltaCount) positions \(deltaHeader.positions) must exceed "
                    + "parent \(deltaHeader.parentPositions)")
            let deltaPositions = deltaHeader.positions - deltaHeader.parentPositions
            try require(
                deltaHeader.tokens.count == deltaHeader.positions, "delta.tokens.count",
                "delta frame \(deltaCount) declares \(deltaHeader.tokens.count) cumulative ids "
                    + "for \(deltaHeader.positions) positions")
            try require(
                deltaHeader.deltaTokens.count == deltaPositions, "delta.deltaTokens.count",
                "delta frame \(deltaCount) declares \(deltaHeader.deltaTokens.count) delta ids "
                    + "for \(deltaPositions) new positions")

            let headerPlusPrefix = UInt64(prefixBytes) + deltaHeaderLength
            let totalFrame = headerPlusPrefix.addingReportingOverflow(deltaHeader.payloadBytes)
            try require(
                !totalFrame.overflow && totalFrame.partialValue <= UInt64(Int.max),
                "delta.payload",
                "delta frame \(deltaCount) size overflows")
            if UInt64(remaining) < totalFrame.partialValue {
                // Valid delta header chaining cleanly to the last committed
                // frame, but incomplete payload at EOF (interrupted write).
                break
            }

            let deltaPayloadStart = deltaHeaderEnd
            let deltaPayloadEnd = deltaPayloadStart + Int(deltaHeader.payloadBytes)
            let deltaPayload = file[deltaPayloadStart..<deltaPayloadEnd]
            try require(
                Self.sha256Hex(deltaPayload) == deltaHeader.payloadSHA256, "delta.payloadSHA256",
                "delta frame \(deltaCount) payload does not hash to its header's digest")

            let deltaReader = try PayloadReader(entries: deltaHeader.tensors, payload: deltaPayload)

            let deltaTokenRaw = try deltaReader.raw("tokens.delta", dtype: "uint32")
            try require(
                deltaTokenRaw.shape == [deltaPositions], "delta.tokens",
                "delta frame \(deltaCount) holds \(deltaTokenRaw.shape) token ids, expected "
                    + "[\(deltaPositions)]")
            try require(
                SHA256.hexString(SHA256.hash(deltaTokenRaw.data)) == deltaHeader.deltaTokens.sha256,
                "delta.deltaTokens.sha256",
                "delta frame \(deltaCount) token ids do not hash to deltaTokens.sha256")
            let newTokens: [Int] = deltaTokenRaw.data.withUnsafeBytes { raw in
                (0..<deltaPositions).map {
                    Int(
                        UInt32(
                            littleEndian: raw.loadUnaligned(
                                fromByteOffset: $0 * 4, as: UInt32.self)))
                }
            }
            try require(
                newTokens.allSatisfy { $0 < config.vocabularySize }, "delta.tokens",
                "delta frame \(deltaCount) contains a token id outside the "
                    + "\(config.vocabularySize)-entry vocabulary")
            runningTokenHasher.update(deltaTokenRaw.data)
            let newCumulativeDigest = SHA256.hexString({
                var copy = runningTokenHasher
                return copy.finalize()
            }())
            try require(
                newCumulativeDigest == deltaHeader.tokens.sha256, "delta.tokens.sha256",
                "delta frame \(deltaCount) cumulative token ids do not hash to tokens.sha256")

            let deltaPassTokens = deltaHeader.prefillPassTokens ?? firstBlock
            try require(
                deltaPassTokens == passTokens, "delta.prefillPassTokens",
                "delta frame \(deltaCount) prefillPassTokens \(deltaPassTokens) disagrees with "
                    + "base \(passTokens)")
            let deltaLaterBlocks = deltaHeader.laterBlocks ?? []
            try validateLaterBlocks(
                deltaLaterBlocks, firstBlock: firstBlock, positions: deltaHeader.positions,
                field: "delta.laterBlocks")
            try require(
                laterBlocksExtend(
                    laterBlocks, into: deltaLaterBlocks, from: runningPositions),
                "delta.laterBlocks",
                "delta frame \(deltaCount) laterBlocks do not monotonically extend parent "
                    + "laterBlocks at position \(runningPositions)")
            if !config.engramLayerIDs.isEmpty {
                try require(
                    deltaHeader.engramIndexState != nil, "delta.engramIndexState",
                    "delta frame \(deltaCount) carries no Engram n-gram state")
            } else {
                try require(
                    deltaHeader.engramIndexState == nil, "delta.engramIndexState",
                    "delta frame \(deltaCount) carries Engram state for a model without Engram")
            }

            // Apply window updates into host windowBuffers.
            if deltaPositions < windowSize {
                try require(
                    deltaHeader.windowMode == "sparse", "delta.windowMode",
                    "delta frame \(deltaCount) with \(deltaPositions) < \(windowSize) positions "
                        + "must use sparse windowMode, got \(deltaHeader.windowMode)")
                let sparseSlice = try deltaReader.slice(
                    "windows.sparse", dtype: "uint8",
                    shape: [layers, deltaPositions, windowRowBytes])
                let startSlot = deltaHeader.parentPositions % windowSize
                let firstCount = Swift.min(deltaPositions, windowSize - startSlot)
                let secondCount = deltaPositions - firstCount
                let layerStride = deltaPositions * windowRowBytes
                let firstBytes = firstCount * windowRowBytes
                let secondBytes = secondCount * windowRowBytes
                sparseSlice.withUnsafeBytes { srcRaw in
                    guard let srcBase = srcRaw.baseAddress else { return }
                    for block in 0..<layers {
                        let layerSrc = srcBase + block * layerStride
                        windowBuffers[block].withUnsafeMutableBytes { dstRaw in
                            guard let dstBase = dstRaw.baseAddress else { return }
                            memcpy(dstBase + startSlot * windowRowBytes, layerSrc, firstBytes)
                            if secondBytes > 0 {
                                memcpy(dstBase, layerSrc + firstBytes, secondBytes)
                            }
                        }
                    }
                }
            } else {
                try require(
                    deltaHeader.windowMode == "full", "delta.windowMode",
                    "delta frame \(deltaCount) with \(deltaPositions) >= \(windowSize) positions "
                        + "must use full windowMode, got \(deltaHeader.windowMode)")
                let fullSlice = try deltaReader.slice(
                    "windows.full", dtype: "uint8",
                    shape: [layers, windowSize, windowRowBytes])
                let layerStride = windowSize * windowRowBytes
                fullSlice.withUnsafeBytes { srcRaw in
                    guard let srcBase = srcRaw.baseAddress else { return }
                    for block in 0..<layers {
                        windowBuffers[block].withUnsafeMutableBytes { dstRaw in
                            guard let dstBase = dstRaw.baseAddress else { return }
                            memcpy(dstBase, srcBase + block * layerStride, layerStride)
                        }
                    }
                }
            }

            // Apply per-block appended KV / index keys and updated compressor states.
            for block in 0..<layers {
                let blockGeometry = model.geometries[block]
                let ownsKeyValues = blockGeometry.mode == .full && blockGeometry.compressionRatio > 0
                if ownsKeyValues {
                    let prevRows = deltaHeader.parentPositions / blockGeometry.compressionRatio
                    let newRows = deltaHeader.positions / blockGeometry.compressionRatio
                    let addedRows = newRows - prevRows
                    if addedRows > 0 {
                        let newCompressed = try deltaReader.array(
                            "block.\(block).compressed.delta", dtype: "uint8",
                            shape: [addedRows, compressedRowBytes])
                        if caches[block].compressedRows == nil {
                            caches[block].compressedRows = DeepSeekV41CompressedRows(newCompressed)
                        } else {
                            caches[block].compressedRows!.append(newCompressed)
                        }
                        let newKeys = try deltaReader.array(
                            "block.\(block).indexKeys.delta", dtype: "uint8",
                            shape: [addedRows, indexKeyRowBytes])
                        if caches[block].indexKeyRows == nil {
                            caches[block].indexKeyRows = DeepSeekV41CompressedRows(newKeys)
                        } else {
                            caches[block].indexKeyRows!.append(newKeys)
                        }
                    } else {
                        try deltaReader.requireAbsent("block.\(block).compressed.delta")
                        try deltaReader.requireAbsent("block.\(block).indexKeys.delta")
                    }
                } else {
                    try deltaReader.requireAbsent("block.\(block).compressed.delta")
                    try deltaReader.requireAbsent("block.\(block).indexKeys.delta")
                }
                if caches[block].compressorState != nil {
                    let shape = [blockGeometry.compressionRatio, blockGeometry.headDimension]
                    caches[block].compressorState = DeepSeekV41Compressor.State(
                        values: try deltaReader.array(
                            "block.\(block).compressor.values", dtype: "float32", shape: shape),
                        scores: try deltaReader.array(
                            "block.\(block).compressor.scores", dtype: "float32", shape: shape))
                } else {
                    try deltaReader.requireAbsent("block.\(block).compressor.values")
                    try deltaReader.requireAbsent("block.\(block).compressor.scores")
                }
            }

            // Apply shared runtime updates.
            if let src = deltaHeader.sharedCompressedSourceBlock {
                try require(
                    src >= 0 && src < layers && model.geometries[src].mode == .full
                        && caches[src].compressedRows != nil,
                    "delta.sharedCompressedSourceBlock",
                    "delta frame \(deltaCount) references invalid compressed source block \(src)")
                try deltaReader.requireAbsent("shared.compressedKeyValues")
                shared.publishedCompressed = caches[src].compressedRows
            } else if let compressed = try deltaReader.optionalArray(
                "shared.compressedKeyValues", dtype: "uint8")
            {
                try require(
                    compressed.ndim == 2 && compressed.shape[1] == compressedRowBytes,
                    "shared.compressedKeyValues",
                    "stored shape \(compressed.shape), expected [rows, \(compressedRowBytes)]")
                shared.publishedCompressed = DeepSeekV41CompressedRows(compressed)
            } else {
                shared.publishedCompressed = nil
            }

            if let src = deltaHeader.sharedIndexKeysSourceBlock {
                try require(
                    src >= 0 && src < layers && model.geometries[src].mode == .full
                        && caches[src].indexKeyRows != nil,
                    "delta.sharedIndexKeysSourceBlock",
                    "delta frame \(deltaCount) references invalid index-key source block \(src)")
                try deltaReader.requireAbsent("shared.indexKeys")
                shared.publishedIndexKeys = caches[src].indexKeyRows
            } else if let keys = try deltaReader.optionalArray("shared.indexKeys", dtype: "uint8") {
                try require(
                    keys.ndim == 2 && keys.shape[1] == indexKeyRowBytes,
                    "shared.indexKeys",
                    "stored shape \(keys.shape), expected [rows, \(indexKeyRowBytes)]")
                shared.publishedIndexKeys = DeepSeekV41CompressedRows(keys)
            } else {
                shared.publishedIndexKeys = nil
            }

            shared.topKIndices = try deltaReader.intRows("shared.topK")
            shared.candidateMask = try deltaReader.bitPackedRows("shared.candidateMask")
            if deltaHeader.keepPreviousLastIndexScoreRows == true {
                try deltaReader.requireAbsent("shared.lastIndexScoreRows.values")
                try deltaReader.requireAbsent("shared.lastIndexScoreRows.rowLengths")
            } else {
                shared.lastIndexScoreRows = try deltaReader.rows(
                    "shared.lastIndexScoreRows", dtype: "float32", width: 4
                ) { raw, offset in
                    Float(
                        bitPattern: UInt32(
                            littleEndian: raw.loadUnaligned(
                                fromByteOffset: offset, as: UInt32.self)))
                }
            }
            try deltaReader.requireAllConsumed()

            runningPositions = deltaHeader.positions
            runningTokenSHA256 = deltaHeader.tokens.sha256
            tokens.append(contentsOf: newTokens)
            laterBlocks = deltaLaterBlocks
            engramWords = deltaHeader.engramIndexState
            offset += Int(totalFrame.partialValue)
            deltaCount += 1
        }

        // Re-check decodePositionLimit against the final replayed position.
        try require(
            decodePositionLimit >= runningPositions
                && decodePositionLimit <= model.positionCount,
            "decodePositionLimit",
            "\(decodePositionLimit) must cover the \(runningPositions) positions consumed "
                + "and lie inside the \(model.positionCount) this model was built for")

        // Materialize each layer's final packedWindow MLXArray once.
        for block in 0..<layers {
            caches[block].packedWindow = MLXArray(
                windowBuffers[block], [windowSize, windowRowBytes], dtype: .uint8)
        }

        var engramIndices: (any DeepSeekV41EngramIndexSource)?
        if !config.engramLayerIDs.isEmpty {
            guard let words = engramWords else {
                throw DeepSeekV41SessionRefusal(
                    field: "engramIndexState",
                    detail: "this configuration has Engram blocks and the snapshot carries no "
                        + "n-gram state")
            }
            guard let fresh = try model.makeEngramIndices?(),
                let restorable = fresh as? any DeepSeekV41RestorableEngramIndexSource
            else {
                throw DeepSeekV41SessionRefusal(
                    field: "engramIndexState",
                    detail: "this model's Engram row-address source cannot be restored")
            }
            do {
                try restorable.restoreSessionState(words: words)
            } catch {
                throw DeepSeekV41SessionRefusal(
                    field: "engramIndexState", detail: "\(error)")
            }
            engramIndices = restorable
        }

        return DeepSeekV41GenerationState(
            caches: caches,
            shared: shared,
            engramIndices: engramIndices,
            nextPosition: runningPositions,
            positionLimit: decodePositionLimit,
            consumedTokenIDs: tokens,
            firstBlockTokenCount: firstBlock,
            prefillPassTokenCount: passTokens,
            laterBlockSpans: laterBlocks)
    }

    // MARK: - Lightweight Chain Inspection & POSIX File I/O

    private struct InspectedChain {
        let baseHeader: Header
        let basePayloadStart: UInt64
        let firstBlockTokens: Int
        let prefillPassTokens: Int
        let positions: Int
        let tokenSHA256: String
        let laterBlocks: [DeepSeekV41LaterBlock]
        let engramIndexState: [Int64]?
        let lastIndexScoreRowsSHA256: String?
        let validEnd: UInt64
        let deltaCount: Int
        let totalDeltaBytes: UInt64
        let hasTruncatedTail: Bool
    }

    /// Walk only the JSON headers of `url` via `pread`, skipping all tensor
    /// payloads in O(1) offset arithmetic. Returns `nil` if the file does not
    /// exist or is structurally invalid (signaling `snapshot` to compact).
    private static func inspectChain(at url: URL) -> InspectedChain? {
        let fd = Darwin.open(url.path, O_RDONLY | O_CLOEXEC)
        if fd < 0 {
            if errno == ENOENT { return nil }
            return nil
        }
        defer { _ = Darwin.close(fd) }

        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, st.st_size >= Int64(prefixBytes) else { return nil }
        let fileSize = UInt64(st.st_size)

        guard let basePrefix = preadExact(fd: fd, offset: 0, count: prefixBytes),
            Array(basePrefix.prefix(magic.count)) == magic
        else { return nil }
        let baseHeaderLen = basePrefix.withUnsafeBytes {
            UInt64(littleEndian: $0.loadUnaligned(fromByteOffset: magic.count, as: UInt64.self))
        }
        guard baseHeaderLen > 0, baseHeaderLen <= maxHeaderBytes,
            UInt64(prefixBytes) + baseHeaderLen <= fileSize
        else { return nil }

        guard let baseHeaderData = preadExact(
            fd: fd, offset: UInt64(prefixBytes), count: Int(baseHeaderLen)),
            let baseHeader = try? JSONDecoder().decode(Header.self, from: baseHeaderData)
        else { return nil }
        guard baseHeader.format == format, baseHeader.version == version,
            let firstBlock = baseHeader.firstBlockTokens,
            firstBlock > 0, firstBlock <= baseHeader.positions
        else { return nil }
        let basePayloadStart = UInt64(prefixBytes) + baseHeaderLen
        let baseEndOverflow = basePayloadStart.addingReportingOverflow(baseHeader.payloadBytes)
        guard !baseEndOverflow.overflow, baseEndOverflow.partialValue <= fileSize else {
            return nil
        }

        let basePassTokens = baseHeader.prefillPassTokens ?? firstBlock
        var validEnd = baseEndOverflow.partialValue
        var runningPositions = baseHeader.positions
        var runningTokenSHA256 = baseHeader.tokens.sha256
        var runningLaterBlocks = baseHeader.laterBlocks ?? []
        var runningEngramIndexState = baseHeader.engramIndexState
        var lastIndexScoreRowsSHA256: String?
        var deltaCount = 0
        var totalDeltaBytes: UInt64 = 0
        var hasTruncatedTail = false

        var offset = validEnd
        while offset < fileSize {
            let remaining = fileSize - offset
            let peekCount = Int(Swift.min(UInt64(prefixBytes), remaining))
            guard let peek = preadExact(fd: fd, offset: offset, count: peekCount) else {
                return nil
            }
            let magicCheck = Swift.min(deltaMagic.count, peekCount)
            guard peek.prefix(magicCheck).elementsEqual(deltaMagic.prefix(magicCheck)) else {
                // Non-delta trailing bytes -> incompatible, force compaction on snapshot.
                return nil
            }
            if remaining < UInt64(prefixBytes) {
                hasTruncatedTail = true
                break
            }
            let deltaHeaderLen = peek.withUnsafeBytes {
                UInt64(
                    littleEndian: $0.loadUnaligned(
                        fromByteOffset: deltaMagic.count, as: UInt64.self))
            }
            guard deltaHeaderLen > 0, deltaHeaderLen <= maxHeaderBytes else { return nil }
            if remaining < UInt64(prefixBytes) + deltaHeaderLen {
                hasTruncatedTail = true
                break
            }
            guard
                let deltaHeaderData = preadExact(
                    fd: fd, offset: offset + UInt64(prefixBytes), count: Int(deltaHeaderLen)),
                let deltaHeader = try? JSONDecoder().decode(DeltaHeader.self, from: deltaHeaderData)
            else { return nil }
            guard deltaHeader.format == format,
                deltaHeader.version == version,
                deltaHeader.parentPositions == runningPositions,
                deltaHeader.parentTokenSHA256 == runningTokenSHA256,
                deltaHeader.positions > deltaHeader.parentPositions,
                deltaHeader.tokens.count == deltaHeader.positions,
                deltaHeader.deltaTokens.count == deltaHeader.positions - deltaHeader.parentPositions,
                (deltaHeader.prefillPassTokens ?? firstBlock) == basePassTokens
            else { return nil }

            let headerPlusPrefix = UInt64(prefixBytes) + deltaHeaderLen
            let frameOverflow = headerPlusPrefix.addingReportingOverflow(deltaHeader.payloadBytes)
            guard !frameOverflow.overflow else { return nil }
            if remaining < frameOverflow.partialValue {
                hasTruncatedTail = true
                break
            }

            offset += frameOverflow.partialValue
            validEnd = offset
            runningPositions = deltaHeader.positions
            runningTokenSHA256 = deltaHeader.tokens.sha256
            runningLaterBlocks = deltaHeader.laterBlocks ?? []
            runningEngramIndexState = deltaHeader.engramIndexState
            lastIndexScoreRowsSHA256 = deltaHeader.lastIndexScoreRowsSHA256
            deltaCount += 1
            totalDeltaBytes += frameOverflow.partialValue
        }

        return InspectedChain(
            baseHeader: baseHeader,
            basePayloadStart: basePayloadStart,
            firstBlockTokens: firstBlock,
            prefillPassTokens: basePassTokens,
            positions: runningPositions,
            tokenSHA256: runningTokenSHA256,
            laterBlocks: runningLaterBlocks,
            engramIndexState: runningEngramIndexState,
            lastIndexScoreRowsSHA256: lastIndexScoreRowsSHA256,
            validEnd: validEnd,
            deltaCount: deltaCount,
            totalDeltaBytes: totalDeltaBytes,
            hasTruncatedTail: hasTruncatedTail)
    }

    private static func preadExact(fd: Int32, offset: UInt64, count: Int) -> Data? {
        guard count >= 0, offset <= UInt64(Int64.max) else { return nil }
        if count == 0 { return Data() }
        var data = Data(count: count)
        let ok = data.withUnsafeMutableBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return false }
            var total = 0
            while total < count {
                let n = Darwin.pread(fd, base + total, count - total, off_t(offset) + off_t(total))
                if n < 0 {
                    if errno == EINTR { continue }
                    return false
                }
                if n == 0 { return false }
                total += n
            }
            return true
        }
        return ok ? data : nil
    }

    private static func writeAll(fd: Int32, data: Data, path: String) throws {
        try data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var total = 0
            while total < raw.count {
                let n = Darwin.write(fd, base + total, raw.count - total)
                if n < 0 {
                    if errno == EINTR { continue }
                    throw StorageCoreError.posix(operation: "write", path: path, code: errno)
                }
                total += n
            }
        }
    }

    private static func writeAtomically(chunks: [Data], to url: URL) throws {
        let directory = url.deletingLastPathComponent()
        let tempName = ".\(url.lastPathComponent).\(UUID().uuidString).tmp"
        let tempURL = directory.appendingPathComponent(tempName)
        let fd = Darwin.open(
            tempURL.path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, S_IRUSR | S_IWUSR)
        guard fd >= 0 else {
            throw StorageCoreError.posix(operation: "open", path: tempURL.path, code: errno)
        }
        var succeeded = false
        defer {
            _ = Darwin.close(fd)
            if !succeeded { _ = Darwin.unlink(tempURL.path) }
        }
        for chunk in chunks where !chunk.isEmpty {
            try writeAll(fd: fd, data: chunk, path: tempURL.path)
        }
        guard Darwin.rename(tempURL.path, url.path) == 0 else {
            throw StorageCoreError.posix(operation: "rename", path: url.path, code: errno)
        }
        succeeded = true
    }

    private static func truncateFile(at url: URL, to length: UInt64) throws {
        guard length <= UInt64(Int64.max) else { return }
        let fd = Darwin.open(url.path, O_RDWR | O_CLOEXEC)
        guard fd >= 0 else {
            throw StorageCoreError.posix(operation: "open", path: url.path, code: errno)
        }
        defer { _ = Darwin.close(fd) }
        guard Darwin.ftruncate(fd, off_t(length)) == 0 else {
            throw StorageCoreError.posix(operation: "ftruncate", path: url.path, code: errno)
        }
    }

    /// Append `frame` at `expectedOffset`. Returns `false` if the file size
    /// changed concurrently (caller should fall back to an atomic base write).
    private static func appendBytes(
        _ frame: Data, to url: URL, expectedOffset: UInt64, truncateTail: Bool
    ) throws -> Bool {
        guard expectedOffset <= UInt64(Int64.max) else { return false }
        let fd = Darwin.open(url.path, O_RDWR | O_CLOEXEC)
        if fd < 0 { return false }
        defer { _ = Darwin.close(fd) }

        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, st.st_size >= 0 else { return false }
        let currentSize = UInt64(st.st_size)
        if truncateTail {
            guard currentSize >= expectedOffset else { return false }
            if currentSize > expectedOffset {
                guard Darwin.ftruncate(fd, off_t(expectedOffset)) == 0 else {
                    throw StorageCoreError.posix(
                        operation: "ftruncate", path: url.path, code: errno)
                }
            }
        } else if currentSize != expectedOffset {
            return false
        }
        guard Darwin.lseek(fd, off_t(expectedOffset), SEEK_SET) == off_t(expectedOffset) else {
            return false
        }
        do {
            try writeAll(fd: fd, data: frame, path: url.path)
        } catch {
            _ = Darwin.ftruncate(fd, off_t(expectedOffset))
            throw error
        }
        return true
    }

    // MARK: - Pieces

    private static func updateTokenHasher(
        _ hasher: inout SHA256.Hasher, tokenIDs: ArraySlice<Int>
    ) {
        var chunk = [UInt8]()
        chunk.reserveCapacity(Swift.min(tokenIDs.count, 4096) * 4)
        for id in tokenIDs {
            let word = UInt32(truncatingIfNeeded: id).littleEndian
            withUnsafeBytes(of: word) { chunk.append(contentsOf: $0) }
            if chunk.count >= 16_384 {
                hasher.update(chunk)
                chunk.removeAll(keepingCapacity: true)
            }
        }
        if !chunk.isEmpty { hasher.update(chunk) }
    }

    private static func sha256Hex(_ data: Data) -> String {
        var hasher = SHA256.Hasher()
        data.withUnsafeBytes { hasher.update($0) }
        return SHA256.hexString(hasher.finalize())
    }

    private static func hashFloatRows(_ rows: [[Float]]) -> String {
        var hasher = SHA256.Hasher()
        var buffer = [UInt8]()
        buffer.reserveCapacity(4096)
        for row in rows {
            for value in row {
                withUnsafeBytes(of: value.bitPattern.littleEndian) {
                    buffer.append(contentsOf: $0)
                }
                if buffer.count >= 16_384 {
                    hasher.update(buffer)
                    buffer.removeAll(keepingCapacity: true)
                }
            }
        }
        for row in rows {
            withUnsafeBytes(of: Int64(row.count).littleEndian) {
                buffer.append(contentsOf: $0)
            }
            if buffer.count >= 16_384 {
                hasher.update(buffer)
                buffer.removeAll(keepingCapacity: true)
            }
        }
        if !buffer.isEmpty { hasher.update(buffer) }
        return SHA256.hexString(hasher.finalize())
    }

    /// Check whether the v3 base file's `shared.lastIndexScoreRows` tensors
    /// match `expectedSHA256`, reading only those two entries via `pread` when
    /// their byte lengths match.
    private static func baseLastIndexScoreRowsMatches(
        at url: URL,
        existing: InspectedChain,
        expectedRows: [[Float]],
        expectedSHA256: String
    ) -> Bool {
        guard
            let valuesEntry = existing.baseHeader.tensors.first(where: {
                $0.name == "shared.lastIndexScoreRows.values"
            }),
            let lengthsEntry = existing.baseHeader.tensors.first(where: {
                $0.name == "shared.lastIndexScoreRows.rowLengths"
            })
        else { return false }
        let totalElements = expectedRows.reduce(0) { $0 + $1.count }
        guard valuesEntry.dtype == "float32",
            lengthsEntry.dtype == "int64",
            valuesEntry.bytes == UInt64(totalElements) * 4,
            lengthsEntry.bytes == UInt64(expectedRows.count) * 8,
            existing.baseHeader.payloadBytes <= UInt64(Int.max),
            PayloadReader.fits(
                offset: valuesEntry.offset, bytes: valuesEntry.bytes,
                payloadBytes: Int(existing.baseHeader.payloadBytes)),
            PayloadReader.fits(
                offset: lengthsEntry.offset, bytes: lengthsEntry.bytes,
                payloadBytes: Int(existing.baseHeader.payloadBytes))
        else { return false }
        let valuesOffset = existing.basePayloadStart.addingReportingOverflow(valuesEntry.offset)
        let lengthsOffset = existing.basePayloadStart.addingReportingOverflow(lengthsEntry.offset)
        guard !valuesOffset.overflow, !lengthsOffset.overflow else { return false }
        let fd = Darwin.open(url.path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else { return false }
        defer { _ = Darwin.close(fd) }
        guard
            let valuesData = preadExact(
                fd: fd, offset: valuesOffset.partialValue,
                count: Int(valuesEntry.bytes)),
            let lengthsData = preadExact(
                fd: fd, offset: lengthsOffset.partialValue,
                count: Int(lengthsEntry.bytes))
        else { return false }
        var hasher = SHA256.Hasher()
        hasher.update(valuesData)
        hasher.update(lengthsData)
        return SHA256.hexString(hasher.finalize()) == expectedSHA256
    }

    private static func compressedRowsIdentical(
        _ a: DeepSeekV41CompressedRows, _ b: DeepSeekV41CompressedRows
    ) -> Bool {
        guard a.count == b.count, a.width == b.width, a.blocks.count == b.blocks.count else {
            return false
        }
        return zip(a.blocks, b.blocks).allSatisfy { $0 === $1 }
    }

    private static func matchingCompressedSourceBlock(
        _ target: DeepSeekV41CompressedRows,
        caches: [DeepSeekV41AttentionCaches],
        geometries: [DeepSeekV41AttentionGeometry]
    ) -> Int? {
        for block in stride(from: caches.count - 1, through: 0, by: -1) {
            guard geometries[block].mode == .full,
                let candidate = caches[block].compressedRows
            else { continue }
            if compressedRowsIdentical(target, candidate) { return block }
        }
        return nil
    }

    private static func matchingIndexKeysSourceBlock(
        _ target: DeepSeekV41CompressedRows,
        caches: [DeepSeekV41AttentionCaches],
        geometries: [DeepSeekV41AttentionGeometry]
    ) -> Int? {
        for block in stride(from: caches.count - 1, through: 0, by: -1) {
            guard geometries[block].mode == .full,
                let candidate = caches[block].indexKeyRows
            else { continue }
            if compressedRowsIdentical(target, candidate) { return block }
        }
        return nil
    }

    private static func laterBlocksExtend(
        _ previous: [DeepSeekV41LaterBlock],
        into current: [DeepSeekV41LaterBlock],
        from prevPositions: Int
    ) -> Bool {
        guard current.count >= previous.count else { return false }
        guard Array(current.prefix(previous.count)) == previous else { return false }
        if current.count > previous.count {
            return current[previous.count...].allSatisfy { $0.start >= prevPositions }
        }
        return true
    }

    private static func validateLaterBlocks(
        _ laterBlocks: [DeepSeekV41LaterBlock],
        firstBlock: Int,
        positions: Int,
        field: String
    ) throws {
        var laterEnd = firstBlock
        for later in laterBlocks {
            let blockEnd = later.start.addingReportingOverflow(later.tokens)
            guard later.start >= laterEnd && later.tokens > 1
                && !blockEnd.overflow && blockEnd.partialValue <= positions
                && later.passTokens >= 1 && later.passTokens <= later.tokens
            else {
                throw DeepSeekV41SessionRefusal(
                    field: field,
                    detail: "the header records a later block of \(later.tokens) ids at position "
                        + "\(later.start) in passes of \(later.passTokens), after position "
                        + "\(laterEnd), for \(positions) positions")
            }
            laterEnd = blockEnd.partialValue
        }
    }

    private static func requireLittleEndian() throws {
        guard 1.littleEndian == 1 else {
            throw DeepSeekV41SessionRefusal(
                field: "byteOrder", detail: "session state files are little-endian")
        }
    }

    private static func firstDifference(_ stored: Geometry, _ current: Geometry) throws
        -> String
    {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let left = try JSONSerialization.jsonObject(with: encoder.encode(stored))
            as? [String: Any] ?? [:]
        let right = try JSONSerialization.jsonObject(with: encoder.encode(current))
            as? [String: Any] ?? [:]
        for key in left.keys.sorted() where !(left[key] as AnyObject).isEqual(right[key]) {
            return "\(key) (stored \(left[key] ?? "none"), model \(right[key] ?? "none"))"
        }
        return "unknown"
    }

    static let dtypeNames: [String: DType] = [
        "bool": .bool, "uint8": .uint8, "uint32": .uint32, "int32": .int32,
        "int64": .int64, "float16": .float16, "bfloat16": .bfloat16, "float32": .float32,
    ]

    static func name(of dtype: DType) throws -> String {
        guard let name = dtypeNames.first(where: { $0.value == dtype })?.key else {
            throw DeepSeekV41SessionRefusal(
                field: "dtype", detail: "\(dtype) has no session-state name")
        }
        return name
    }

    struct PayloadWriter {
        var payload = Data()
        var entries: [TensorEntry] = []

        mutating func appendRaw(_ name: String, dtype: String, shape: [Int], bytes: Data) {
            entries.append(
                TensorEntry(
                    name: name, dtype: dtype, shape: shape,
                    offset: UInt64(payload.count), bytes: UInt64(bytes.count)))
            payload.append(bytes)
        }

        mutating func append(_ name: String, _ array: MLXArray) throws {
            let data = array.asData(access: .copy)
            appendRaw(
                name, dtype: try DeepSeekV41SessionState.name(of: data.dType),
                shape: data.shape, bytes: data.data)
        }

        /// Block storage as one `[rows, width]` entry, block by block: the
        /// same bytes as the joined table, without joining it on the device.
        mutating func append(_ name: String, _ rows: DeepSeekV41CompressedRows) throws {
            var bytes = Data()
            var dtype: String?
            for block in rows.blocks {
                let data = block.asData(access: .copy)
                let blockType = try DeepSeekV41SessionState.name(of: data.dType)
                guard dtype == nil || dtype == blockType else {
                    throw DeepSeekV41SessionRefusal(
                        field: name, detail: "blocks of \(dtype!) and \(blockType)")
                }
                dtype = blockType
                bytes.append(data.data)
            }
            guard let dtype else {
                // No rows: the same empty entry the joined table wrote.
                try append(name, rows.joined)
                return
            }
            appendRaw(name, dtype: dtype, shape: [rows.count, rows.width], bytes: bytes)
        }

        /// Tail slice `[startRow..<rows.count, width]` extracted block-by-block
        /// without joining the full compressed table.
        mutating func appendSlice(
            _ name: String, _ rows: DeepSeekV41CompressedRows, from startRow: Int
        ) throws {
            guard startRow >= 0, startRow < rows.count else {
                throw DeepSeekV41SessionRefusal(
                    field: name,
                    detail: "invalid slice start \(startRow) for \(rows.count) rows")
            }
            let count = rows.count - startRow
            var bytes = Data()
            var dtype: String?
            for piece in rows.rowSlices(in: startRow..<rows.count) {
                let data = piece.asData(access: .copy)
                let blockType = try DeepSeekV41SessionState.name(of: data.dType)
                guard dtype == nil || dtype == blockType else {
                    throw DeepSeekV41SessionRefusal(
                        field: name, detail: "blocks of \(dtype!) and \(blockType)")
                }
                dtype = blockType
                bytes.append(data.data)
            }
            guard let dtype else {
                throw DeepSeekV41SessionRefusal(
                    field: name, detail: "empty slice for non-empty range \(startRow)..<\(rows.count)")
            }
            appendRaw(name, dtype: dtype, shape: [count, rows.width], bytes: bytes)
        }

        /// A ragged list as two entries: `<name>.values`, every row
        /// concatenated, and `<name>.rowLengths`, int64.
        mutating func appendRows<Element>(
            _ name: String, _ rows: [[Element]], dtype: String,
            encode: (Element, inout Data) -> Void
        ) {
            var values = Data()
            var lengths = Data()
            var count = 0
            for row in rows {
                withUnsafeBytes(of: Int64(row.count).littleEndian) {
                    lengths.append(contentsOf: $0)
                }
                for value in row { encode(value, &values) }
                count += row.count
            }
            appendRaw(name + ".values", dtype: dtype, shape: [count], bytes: values)
            appendRaw(name + ".rowLengths", dtype: "int64", shape: [rows.count], bytes: lengths)
        }

        /// A ragged boolean list bit-packed LSB-first into `<name>.bits`
        /// (uint8, zero-padded) plus `<name>.rowLengths` (int64).
        mutating func appendBitPackedRows(_ name: String, _ rows: [[Bool]]) {
            var totalBits = 0
            var lengths = Data()
            lengths.reserveCapacity(rows.count * 8)
            for row in rows {
                withUnsafeBytes(of: Int64(row.count).littleEndian) {
                    lengths.append(contentsOf: $0)
                }
                totalBits += row.count
            }
            let byteCount = (totalBits + 7) / 8
            var bits = Data(count: byteCount)
            bits.withUnsafeMutableBytes { raw in
                guard let dst = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                    return
                }
                var bitIndex = 0
                for row in rows {
                    for flag in row {
                        if flag {
                            dst[bitIndex >> 3] |= (1 << (bitIndex & 7))
                        }
                        bitIndex += 1
                    }
                }
            }
            appendRaw(name + ".bits", dtype: "uint8", shape: [byteCount], bytes: bits)
            appendRaw(name + ".rowLengths", dtype: "int64", shape: [rows.count], bytes: lengths)
        }
    }

    final class PayloadReader {
        private let payload: Data
        private var entries: [String: TensorEntry]
        private var consumed = Set<String>()

        init(entries list: [TensorEntry], payload: Data) throws {
            self.payload = payload
            var entries = [String: TensorEntry]()
            for entry in list {
                guard entries[entry.name] == nil else {
                    throw DeepSeekV41SessionRefusal(
                        field: entry.name, detail: "appears twice in the tensor table")
                }
                guard let width = DeepSeekV41SessionState.width(entry.dtype) else {
                    throw DeepSeekV41SessionRefusal(
                        field: entry.name, detail: "unknown dtype \(entry.dtype)")
                }
                guard
                    Self.byteCount(shape: entry.shape, width: width) == entry.bytes,
                    Self.fits(
                        offset: entry.offset, bytes: entry.bytes, payloadBytes: payload.count)
                else {
                    throw DeepSeekV41SessionRefusal(
                        field: entry.name,
                        detail: "shape \(entry.shape) of \(entry.dtype) does not match its "
                            + "\(entry.bytes) B at offset \(entry.offset) in a "
                            + "\(payload.count) B payload")
                }
                entries[entry.name] = entry
            }
            self.entries = entries
        }

        /// The bytes `shape` elements of `width` bytes take, or nil when a
        /// dimension is negative or a product overflows. A session file is
        /// data read from disk: every size derived from its header is checked,
        /// so a malformed one is refused and never traps.
        static func byteCount(shape: [Int], width: Int) -> UInt64? {
            guard width > 0 else { return nil }
            var elements = 1
            for dimension in shape {
                guard dimension >= 0 else { return nil }
                let next = elements.multipliedReportingOverflow(by: dimension)
                guard !next.overflow else { return nil }
                elements = next.partialValue
            }
            let bytes = elements.multipliedReportingOverflow(by: width)
            guard !bytes.overflow else { return nil }
            return UInt64(bytes.partialValue)
        }

        /// Whether `bytes` at `offset` lie inside a payload of `payloadBytes`,
        /// with the end representable as an `Int` so it can index the payload.
        static func fits(offset: UInt64, bytes: UInt64, payloadBytes: Int) -> Bool {
            let end = offset.addingReportingOverflow(bytes)
            return !end.overflow && end.partialValue <= UInt64(Int64.max)
                && payloadBytes >= 0 && end.partialValue <= UInt64(payloadBytes)
        }

        /// Zero-copy slice of `payload` for `name` with expected `dtype` and `shape`.
        func slice(_ name: String, dtype: String, shape: [Int]) throws -> Data {
            guard let entry = entries[name] else {
                throw DeepSeekV41SessionRefusal(field: name, detail: "missing")
            }
            guard entry.dtype == dtype else {
                throw DeepSeekV41SessionRefusal(
                    field: name, detail: "stored as \(entry.dtype), expected \(dtype)")
            }
            guard entry.shape == shape else {
                throw DeepSeekV41SessionRefusal(
                    field: name, detail: "stored shape \(entry.shape), expected \(shape)")
            }
            consumed.insert(name)
            let start = payload.startIndex + Int(entry.offset)
            return payload[start..<(start + Int(entry.bytes))]
        }

        /// Copy raw bytes for `name` with expected `dtype` and `shape`.
        func raw(_ name: String, dtype: String, shape: [Int]) throws -> Data {
            let sliced = try slice(name, dtype: dtype, shape: shape)
            return Data(sliced)
        }

        func raw(_ name: String, dtype: String) throws -> (shape: [Int], data: Data) {
            guard let entry = entries[name] else {
                throw DeepSeekV41SessionRefusal(field: name, detail: "missing")
            }
            guard entry.dtype == dtype else {
                throw DeepSeekV41SessionRefusal(
                    field: name, detail: "stored as \(entry.dtype), expected \(dtype)")
            }
            consumed.insert(name)
            let start = payload.startIndex + Int(entry.offset)
            return (entry.shape, payload.subdata(in: start..<(start + Int(entry.bytes))))
        }

        /// If `name` and `other` both exist with `dtype`, same shape, and
        /// identical bytes in the mapped payload, mark `name` consumed without
        /// copying and return `true`.
        func consumeIfEqualBytes(_ name: String, to other: String, dtype: String) throws -> Bool {
            guard let a = entries[name], let b = entries[other] else { return false }
            guard a.dtype == dtype, b.dtype == dtype, a.shape == b.shape, a.bytes == b.bytes else {
                return false
            }
            let equal = payload.withUnsafeBytes { raw -> Bool in
                guard let base = raw.baseAddress else { return a.bytes == 0 }
                return memcmp(
                    base + Int(a.offset), base + Int(b.offset), Int(a.bytes)) == 0
            }
            if equal { consumed.insert(name) }
            return equal
        }

        func array(_ name: String, dtype: String? = nil, shape: [Int]) throws -> MLXArray {
            guard let entry = entries[name] else {
                throw DeepSeekV41SessionRefusal(field: name, detail: "missing")
            }
            guard entry.shape == shape else {
                throw DeepSeekV41SessionRefusal(
                    field: name, detail: "stored shape \(entry.shape), expected \(shape)")
            }
            return try optionalArray(name, dtype: dtype)!
        }

        func optionalArray(_ name: String, dtype: String? = nil) throws -> MLXArray? {
            guard let entry = entries[name] else { return nil }
            if let dtype, entry.dtype != dtype {
                throw DeepSeekV41SessionRefusal(
                    field: name, detail: "stored as \(entry.dtype), expected \(dtype)")
            }
            guard let type = DeepSeekV41SessionState.dtypeNames[entry.dtype],
                !entry.shape.isEmpty, entry.shape.allSatisfy({ $0 > 0 })
            else {
                throw DeepSeekV41SessionRefusal(
                    field: name, detail: "\(entry.dtype) \(entry.shape) is not an array")
            }
            let bytes = try raw(name, dtype: entry.dtype).data
            return MLXArray(bytes, entry.shape, dtype: type)
        }

        func requireAbsent(_ name: String) throws {
            guard entries[name] == nil else {
                throw DeepSeekV41SessionRefusal(
                    field: name, detail: "present where this block's mode holds none")
            }
        }

        func intRows(_ name: String) throws -> [[Int]]? {
            let valuesName = name + ".values"
            let lengthsName = name + ".rowLengths"
            switch (entries[valuesName], entries[lengthsName]) {
            case (nil, nil): return nil
            case (let valuesEntry?, _?):
                if valuesEntry.dtype == "int32" {
                    return try rows(name, dtype: "int32", width: 4) { raw, offset in
                        Int(
                            Int32(
                                littleEndian: raw.loadUnaligned(
                                    fromByteOffset: offset, as: Int32.self)))
                    }
                } else {
                    return try rows(name, dtype: "int64", width: 8) { raw, offset in
                        Int(
                            Int64(
                                littleEndian: raw.loadUnaligned(
                                    fromByteOffset: offset, as: Int64.self)))
                    }
                }
            default:
                throw DeepSeekV41SessionRefusal(
                    field: name, detail: "values and row lengths must both be present")
            }
        }

        func bitPackedRows(_ name: String) throws -> [[Bool]]? {
            let bitsName = name + ".bits"
            let lengthsName = name + ".rowLengths"
            switch (entries[bitsName] != nil, entries[lengthsName] != nil) {
            case (false, false): return nil
            case (true, true): break
            default:
                throw DeepSeekV41SessionRefusal(
                    field: name, detail: "bits and row lengths must both be present")
            }
            let bits = try raw(bitsName, dtype: "uint8")
            let lengths = try raw(lengthsName, dtype: "int64")
            guard bits.shape.count == 1, lengths.shape.count == 1,
                bits.data.count == bits.shape[0],
                lengths.data.count == lengths.shape[0] * 8
            else {
                throw DeepSeekV41SessionRefusal(
                    field: name, detail: "bits \(bits.shape) and row lengths \(lengths.shape) "
                        + "are not one-dimensional")
            }
            let counts: [Int] = lengths.data.withUnsafeBytes { raw in
                (0..<lengths.shape[0]).map {
                    Int(
                        Int64(
                            littleEndian: raw.loadUnaligned(
                                fromByteOffset: $0 * 8, as: Int64.self)))
                }
            }
            var total = 0
            for count in counts {
                let next = total.addingReportingOverflow(count)
                guard count >= 0, !next.overflow else {
                    throw DeepSeekV41SessionRefusal(
                        field: name, detail: "a row length is negative or the lengths overflow")
                }
                total = next.partialValue
            }
            let expectedBytes = (total / 8) + ((total & 7) == 0 ? 0 : 1)
            guard bits.shape[0] == expectedBytes else {
                throw DeepSeekV41SessionRefusal(
                    field: name,
                    detail: "bit-packed bytes \(bits.shape[0]) do not match \(total) bits")
            }
            let trailingBits = total & 7
            if trailingBits != 0, let lastByte = bits.data.last {
                let paddingMask = UInt8(0xFF) << trailingBits
                guard (lastByte & paddingMask) == 0 else {
                    throw DeepSeekV41SessionRefusal(
                        field: name, detail: "non-zero padding bits in bit-packed mask")
                }
            }
            return bits.data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> [[Bool]] in
                var result = [[Bool]]()
                result.reserveCapacity(counts.count)
                var bitIndex = 0
                for count in counts {
                    var row = [Bool]()
                    row.reserveCapacity(count)
                    for _ in 0..<count {
                        let byte: UInt8 = raw[bitIndex >> 3]
                        row.append(((byte >> (bitIndex & 7)) & 1) != 0)
                        bitIndex += 1
                    }
                    result.append(row)
                }
                return result
            }
        }

        func rows<Element>(
            _ name: String, dtype: String, width: Int,
            decode: (UnsafeRawBufferPointer, Int) -> Element
        ) throws -> [[Element]]? {
            let valuesName = name + ".values"
            let lengthsName = name + ".rowLengths"
            switch (entries[valuesName] != nil, entries[lengthsName] != nil) {
            case (false, false): return nil
            case (true, true): break
            default:
                throw DeepSeekV41SessionRefusal(
                    field: name, detail: "values and row lengths must both be present")
            }
            let values = try raw(valuesName, dtype: dtype)
            let lengths = try raw(lengthsName, dtype: "int64")
            guard values.shape.count == 1, lengths.shape.count == 1,
                values.data.count == values.shape[0] * width,
                lengths.data.count == lengths.shape[0] * 8
            else {
                throw DeepSeekV41SessionRefusal(
                    field: name, detail: "values \(values.shape) and row lengths "
                        + "\(lengths.shape) are not one-dimensional lists of their width")
            }
            let counts: [Int] = lengths.data.withUnsafeBytes { raw in
                (0..<lengths.shape[0]).map {
                    Int(Int64(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 8, as: Int64.self)))
                }
            }
            var total = 0
            for count in counts {
                let next = total.addingReportingOverflow(count)
                guard count >= 0, !next.overflow else {
                    throw DeepSeekV41SessionRefusal(
                        field: name, detail: "a row length is negative or the lengths overflow")
                }
                total = next.partialValue
            }
            guard total == values.shape[0] else {
                throw DeepSeekV41SessionRefusal(
                    field: name, detail: "row lengths do not add up to the stored values")
            }
            return values.data.withUnsafeBytes { raw in
                var result = [[Element]]()
                result.reserveCapacity(counts.count)
                var index = 0
                for count in counts {
                    result.append((0..<count).map { decode(raw, (index + $0) * width) })
                    index += count
                }
                return result
            }
        }

        func requireAllConsumed() throws {
            if let stray = entries.keys.sorted().first(where: { !consumed.contains($0) }) {
                throw DeepSeekV41SessionRefusal(
                    field: stray, detail: "stored and not part of any state this model holds")
            }
        }
    }

    static func width(_ dtype: String) -> Int? {
        switch dtype {
        case "bool", "uint8": return 1
        case "float16", "bfloat16": return 2
        case "uint32", "int32", "float32": return 4
        case "int64": return 8
        default: return nil
        }
    }
}

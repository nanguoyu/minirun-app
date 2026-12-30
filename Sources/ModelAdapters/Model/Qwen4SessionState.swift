import CryptoKit
import Darwin
import Foundation
import MLX
import StorageCore

/// The facts about the weights a Qwen4 session snapshot is bound to: the
/// upstream source repository and revision, the verified publication revision,
/// and the verified tree identity (or manifest digest for direct containers).
public struct Qwen4SessionBinding: Codable, Equatable, Sendable {
    public let sourceRepository: String
    public let sourceRevision: String
    public let publicationRevision: String
    public let treeIdentity: String

    public init(
        sourceRepository: String,
        sourceRevision: String,
        publicationRevision: String,
        treeIdentity: String
    ) {
        self.sourceRepository = sourceRepository
        self.sourceRevision = sourceRevision
        self.publicationRevision = publicationRevision
        self.treeIdentity = treeIdentity
    }

    /// Deterministic binding derived from an opened container's manifest when
    /// running outside a rooted publication authority (stated runs and tests).
    public static func forContainer(_ container: Qwen4Container) -> Qwen4SessionBinding {
        let manifest = container.manifest
        var hasher = CryptoKit.SHA256()
        func feed(_ text: String) {
            hasher.update(data: Data(text.utf8))
            hasher.update(data: Data([0]))
        }
        feed(manifest.sourceRepository)
        feed(manifest.sourceRevision)
        feed(manifest.layout.rawValue)
        feed(String(manifest.containerFormatVersion))
        for name in manifest.tensors.keys.sorted() {
            if let tensor = manifest.tensors[name] {
                feed("\(name):\(tensor.sha256):\(tensor.bytes)")
            }
        }
        let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        return Qwen4SessionBinding(
            sourceRepository: manifest.sourceRepository,
            sourceRevision: manifest.sourceRevision,
            publicationRevision: manifest.sourceRevision,
            treeIdentity: digest)
    }
}

/// Why a Qwen4 session snapshot was not written or not restored, naming the
/// exact field that disagreed.
public struct Qwen4SessionRefusal: Error, CustomStringConvertible, Equatable {
    public let field: String
    public let detail: String

    public init(field: String, detail: String) {
        self.field = field
        self.detail = detail
    }

    public var description: String { "Qwen4 session state refused at \(field): \(detail)" }
}

/// What a written Qwen4 session snapshot holds.
public struct Qwen4SessionSnapshotSummary: Sendable, Equatable {
    public let fileBytes: UInt64
    public let tensorBytes: UInt64
    public let positions: Int
    public let tokenSHA256: String

    public init(fileBytes: UInt64, tensorBytes: UInt64, positions: Int, tokenSHA256: String) {
        self.fileBytes = fileBytes
        self.tensorBytes = tensorBytes
        self.positions = positions
        self.tokenSHA256 = tokenSHA256
    }
}

/// A restored Qwen4 generation state and its chat-session metadata.
public struct Qwen4RestoredSession {
    public let state: Qwen4ModelState
    public let consumedTokenIDs: [Int]
    public let pendingTokenID: Int?
    public let turnCount: Int
    public let historyKey: String?
    public let transcriptHistoryKey: String?
    public let reasoningEffort: String?

    public init(
        state: Qwen4ModelState,
        consumedTokenIDs: [Int],
        pendingTokenID: Int?,
        turnCount: Int,
        historyKey: String? = nil,
        transcriptHistoryKey: String? = nil,
        reasoningEffort: String? = nil
    ) {
        self.state = state
        self.consumedTokenIDs = consumedTokenIDs
        self.pendingTokenID = pendingTokenID
        self.turnCount = turnCount
        self.historyKey = historyKey
        self.transcriptHistoryKey = transcriptHistoryKey
        self.reasoningEffort = reasoningEffort
    }
}

/// A complete Qwen4 generation state on disk: everything a decode or
/// continuation pass reads that is neither a weight nor its own input token.
///
/// ## What a step reads
///
/// | entry | where | carried as |
/// | --- | --- | --- |
/// | GDN conv inputs `[K-1, convChannels]` (activation dtype) | each GDN layer | `layer.<l>.gdn.conv` |
/// | GDN recurrent matrix `[Hv, Dk, Dv]` float32 | each GDN layer | `layer.<l>.gdn.recurrent` |
/// | QSA keys `[length, kvHeads, headDim]` | each QSA layer | `layer.<l>.qsa.keys` |
/// | QSA values `[length, kvHeads, headDim]` | each QSA layer | `layer.<l>.qsa.values` |
/// | QSA compressed group keys `[length/c, idxHeadDim]` | each QSA layer | `layer.<l>.qsa.groupKeys` |
/// | QSA raw indexer keys `[length - rawStart, idxHeadDim]` | each QSA layer | `layer.<l>.qsa.rawIndexKeys` |
/// | PLE convolution window `[(K-1)*ngramSize, S*D]` | PLE layer | `ple.convolution` |
/// | PLE n-gram lookback ids | PLE layer | header `pleNGramPrevious` |
/// | consumed token ids, pending id, turn count, history keys | session | `tokens` + header |
///
/// ## The file
///
/// ```text
/// "MRQW4SS\n"                  8 bytes
/// header length                UInt64, little-endian
/// header                       JSON, sorted keys
/// payload                      every tensor, contiguous, little-endian, in
///                              the dtype it had in memory
/// ```
///
/// Modeled on ``DeepSeekV41SessionState``: one payload-level SHA-256 in the
/// header (no per-record digests), strict revision/geometry/binding/token-SHA
/// checks on restore, direct raw-buffer reads for native GDN handles (zero MLX
/// materialization or finalizer allocations), and streaming atomic `.tmp` to
/// `rename` writes so peak RAM stays bounded.
public enum Qwen4SessionState {
    public static let format = "minirun.qwen4.session-state"
    public static let version = 1
    public static let inferenceRevision = "qwen4-35b-a3b-v1"
    static let magic: [UInt8] = Array("MRQW4SS\n".utf8)
    static let prefixBytes = 16

    /// Every configuration, behaviour and dtype number the stored tensors'
    /// bits depend on.
    public struct Geometry: Codable, Equatable, Sendable {
        public let layers: Int
        public let hiddenSize: Int
        public let vocabularySize: Int
        public let layerKinds: [String]
        public let fullAttentionInterval: Int
        public let hyperConnectionCount: Int
        public let linearKeyHeadCount: Int
        public let linearValueHeadCount: Int
        public let linearKeyHeadDimension: Int
        public let linearValueHeadDimension: Int
        public let linearConvolutionKernel: Int
        public let attentionHeadCount: Int
        public let keyValueHeadCount: Int
        public let attentionHeadDimension: Int
        public let rotaryDimension: Int
        public let ropeTheta: Double
        public let indexerHeadCount: Int
        public let indexerKeyValueHeadCount: Int
        public let indexerHeadDimension: Int
        public let indexerCompressRatio: Int
        public let indexerBudget: Int
        public let pleLayerIDs: [Int]
        public let pleEmbedDimension: Int
        public let pleConvolutionKernel: Int
        public let ngramSize: Int
        public let headsPerNGram: Int
        public let ngramVocabularySizeBase: Int
        public let ngramVocabularyDivisor: Int
        public let ngramSeed: Int
        public let eosTokenID: Int
        public let maximumPositionCount: Int
        public let normWeightConvention: String
        public let hyperConnectionDownIncludesInject: Bool
        public let routerArithmetic: String
        public let qsaTieRule: String
        public let activationDType: String
        public let rowDequantization: String
        /// Nil for `.bf16` (preserving exact compatibility with existing BF16
        /// snapshots), or `"q8"` / `"q4"` for quantized KV caches.
        public let kvQuantMode: String?

        public init(
            config: Qwen4Config,
            behaviour: Qwen4ArtifactBehaviour,
            activationDType: DType,
            rowDequantization: Qwen4RowDequantization,
            kvQuantMode: Qwen4KVQuantMode = .bf16
        ) throws {
            self.layers = config.numberOfLayers
            self.hiddenSize = config.hiddenSize
            self.vocabularySize = config.vocabularySize
            self.layerKinds = config.layerKinds.map(\.rawValue)
            self.fullAttentionInterval = config.fullAttentionInterval
            self.hyperConnectionCount = config.hyperConnectionCount
            self.linearKeyHeadCount = config.linearKeyHeadCount
            self.linearValueHeadCount = config.linearValueHeadCount
            self.linearKeyHeadDimension = config.linearKeyHeadDimension
            self.linearValueHeadDimension = config.linearValueHeadDimension
            self.linearConvolutionKernel = config.linearConvolutionKernel
            self.attentionHeadCount = config.attentionHeadCount
            self.keyValueHeadCount = config.keyValueHeadCount
            self.attentionHeadDimension = config.attentionHeadDimension
            self.rotaryDimension = config.rotaryDimension
            self.ropeTheta = config.ropeTheta
            self.indexerHeadCount = config.indexerHeadCount
            self.indexerKeyValueHeadCount = config.indexerKeyValueHeadCount
            self.indexerHeadDimension = config.indexerHeadDimension
            self.indexerCompressRatio = config.indexerCompressRatio
            self.indexerBudget = config.indexerBudget
            self.pleLayerIDs = config.pleLayerIDs
            self.pleEmbedDimension = config.pleEmbedDimension
            self.pleConvolutionKernel = config.pleConvolutionKernel
            self.ngramSize = config.ngramSize
            self.headsPerNGram = config.headsPerNGram
            self.ngramVocabularySizeBase = config.ngramVocabularySizeBase
            self.ngramVocabularyDivisor = config.ngramVocabularyDivisor
            self.ngramSeed = config.ngramSeed
            self.eosTokenID = config.eosTokenID
            self.maximumPositionCount = config.maximumPositionCount
            self.normWeightConvention = behaviour.normConvention.rawValue
            self.hyperConnectionDownIncludesInject = behaviour.hyperConnectionDownIncludesInject
            self.routerArithmetic = behaviour.routerArithmetic.rawValue
            self.qsaTieRule = behaviour.tieRule.rawValue
            self.activationDType = try Qwen4SessionState.name(of: activationDType)
            self.rowDequantization = Qwen4SessionState.rowDequantizationName(rowDequantization)
            self.kvQuantMode = kvQuantMode == .bf16 ? nil : kvQuantMode.rawValue
        }
    }

    struct TokenDigest: Codable, Equatable {
        let count: Int
        let sha256: String
    }

    struct QSALayerMeta: Codable, Equatable {
        let layer: Int
        let rawIndexKeyStart: Int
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
        let binding: Qwen4SessionBinding
        let inferenceRevision: String
        let geometry: Geometry
        let positions: Int
        let tokens: TokenDigest
        let pendingTokenID: Int?
        let turnCount: Int
        let historyKey: String?
        let transcriptHistoryKey: String?
        let reasoningEffort: String?
        let pleNGramPrevious: [Int]
        let qsaLayers: [QSALayerMeta]
        let tensors: [TensorEntry]
        let payloadBytes: UInt64
        let payloadSHA256: String
    }

    /// SHA-256 over `tokenIDs` as little-endian `UInt32` values.
    public static func tokenSHA256(_ tokenIDs: [Int]) -> String {
        var hasher = CryptoKit.SHA256()
        var chunk = [UInt8]()
        chunk.reserveCapacity(Swift.min(tokenIDs.count * 4, 4096))
        for id in tokenIDs {
            let word = UInt32(truncatingIfNeeded: id).littleEndian
            withUnsafeBytes(of: word) { chunk.append(contentsOf: $0) }
            if chunk.count >= 4096 {
                hasher.update(data: chunk)
                chunk.removeAll(keepingCapacity: true)
            }
        }
        if !chunk.isEmpty { hasher.update(data: chunk) }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    // MARK: - Snapshot

    /// Write `state` and its session metadata to `url` via a streaming `.tmp`
    /// write followed by an atomic `rename`.
    ///
    /// Native GDN state handles (`Qwen4GatedDeltaNet.State.Backing.native`) are
    /// read directly from their shared `MTLBuffer`s without materializing
    /// `MLXArray`s, avoiding MLX finalizer allocations.
    @discardableResult
    public static func snapshot(
        state: Qwen4ModelState,
        consumedTokenIDs: [Int],
        pendingTokenID: Int?,
        turnCount: Int,
        historyKey: String? = nil,
        transcriptHistoryKey: String? = nil,
        reasoningEffort: String? = nil,
        model: Qwen4Model,
        binding: Qwen4SessionBinding,
        to url: URL
    ) throws -> Qwen4SessionSnapshotSummary {
        try requireLittleEndian()
        let config = model.config
        let activationDType = model.options.activationDType
        let activationDTypeName = try name(of: activationDType)
        let kvQuantMode = model.options.kvQuantMode
        let geometry = try Geometry(
            config: config, behaviour: model.container.behaviour,
            activationDType: activationDType,
            rowDequantization: model.options.rowDequantization,
            kvQuantMode: kvQuantMode)

        guard state.layers.count == config.numberOfLayers, state.position > 0 else {
            throw Qwen4SessionRefusal(
                field: "state",
                detail: "a never-prefilled or mismatched state has nothing to snapshot")
        }
        guard state.position <= config.maximumPositionCount else {
            throw Qwen4SessionRefusal(
                field: "positions",
                detail: "\(state.position) exceeds maximumPositionCount \(config.maximumPositionCount)")
        }
        guard consumedTokenIDs.count == state.position else {
            throw Qwen4SessionRefusal(
                field: "tokens",
                detail: "\(consumedTokenIDs.count) ids recorded against \(state.position) positions")
        }
        for id in consumedTokenIDs {
            guard id >= 0, id < config.vocabularySize, UInt32(exactly: id) != nil else {
                throw Qwen4SessionRefusal(
                    field: "tokens",
                    detail: "token id \(id) is outside 0..<\(config.vocabularySize)")
            }
        }
        if let pendingTokenID {
            guard pendingTokenID >= 0, pendingTokenID < config.vocabularySize else {
                throw Qwen4SessionRefusal(
                    field: "pendingTokenID",
                    detail: "pending token id \(pendingTokenID) is outside 0..<\(config.vocabularySize)")
            }
        }
        guard turnCount >= 0 else {
            throw Qwen4SessionRefusal(
                field: "turnCount", detail: "turnCount \(turnCount) is negative")
        }
        let expectedLookback = config.ngramSize - 1
        guard state.ple.ngram.previous.count == expectedLookback else {
            throw Qwen4SessionRefusal(
                field: "pleNGramPrevious",
                detail: "holds \(state.ple.ngram.previous.count) ids, expected \(expectedLookback)")
        }
        for id in state.ple.ngram.previous {
            guard id >= 0, id < config.vocabularySize else {
                throw Qwen4SessionRefusal(
                    field: "pleNGramPrevious",
                    detail: "n-gram context id \(id) is outside 0..<\(config.vocabularySize)")
            }
        }
        let pleStateLength = (config.pleConvolutionKernel - 1) * config.ngramSize
        let expectedPLEShape = [pleStateLength, config.streamWidth]
        guard let pleConv = state.ple.convolution else {
            throw Qwen4SessionRefusal(
                field: "ple.convolution",
                detail: "PLE convolution state is missing at position \(state.position)")
        }
        guard pleConv.shape == expectedPLEShape, pleConv.dtype == activationDType else {
            throw Qwen4SessionRefusal(
                field: "ple.convolution",
                detail: "stored \(pleConv.dtype) \(pleConv.shape), expected \(activationDType) \(expectedPLEShape)")
        }

        // Validate every layer and gather non-native MLX arrays to evaluate once.
        let gdnGeom = model.gatedDeltaNetGeometry
        let expectedConvShape = [gdnGeom.convKernel - 1, gdnGeom.convChannels]
        let expectedRecShape = [gdnGeom.valueHeads, gdnGeom.keyHeadDim, gdnGeom.valueHeadDim]
        let qsaGeom = model.attentionGeometry
        var toEvaluate = [MLXArray]()
        toEvaluate.append(pleConv)
        var qsaMetas = [QSALayerMeta]()

        for (layerIndex, entry) in state.layers.enumerated() {
            let expectedKind = config.layerKinds[layerIndex]
            switch (expectedKind, entry) {
            case (.gatedDeltaNet, .gatedDeltaNet(let gdn?)):
                guard gdn.positions == state.position else {
                    throw Qwen4SessionRefusal(
                        field: "layer.\(layerIndex).gdn",
                        detail: "GDN positions \(gdn.positions) disagree with state position \(state.position)")
                }
                switch gdn.backing {
                case .mlx(let conv, let rec):
                    guard conv.shape == expectedConvShape, conv.dtype == activationDType else {
                        throw Qwen4SessionRefusal(
                            field: "layer.\(layerIndex).gdn.conv",
                            detail: "stored \(conv.dtype) \(conv.shape), expected \(activationDType) \(expectedConvShape)")
                    }
                    guard rec.shape == expectedRecShape, rec.dtype == .float32 else {
                        throw Qwen4SessionRefusal(
                            field: "layer.\(layerIndex).gdn.recurrent",
                            detail: "stored \(rec.dtype) \(rec.shape), expected float32 \(expectedRecShape)")
                    }
                    toEvaluate.append(conv)
                    toEvaluate.append(rec)
                case .native(let handle):
                    guard handle.convShape == expectedConvShape, handle.convDType == activationDType else {
                        throw Qwen4SessionRefusal(
                            field: "layer.\(layerIndex).gdn.conv",
                            detail: "native handle has \(handle.convDType) \(handle.convShape), expected \(activationDType) \(expectedConvShape)")
                    }
                    guard handle.recurrentShape == expectedRecShape else {
                        throw Qwen4SessionRefusal(
                            field: "layer.\(layerIndex).gdn.recurrent",
                            detail: "native handle has \(handle.recurrentShape), expected \(expectedRecShape)")
                    }
                }
            case (.gatedDeltaNet, .gatedDeltaNet(nil)):
                throw Qwen4SessionRefusal(
                    field: "layer.\(layerIndex).gdn",
                    detail: "GDN state is nil at position \(state.position)")
            case (.sparseAttention, .sparseAttention(let cache)):
                guard cache.quantMode == kvQuantMode else {
                    throw Qwen4SessionRefusal(
                        field: "layer.\(layerIndex).qsa.kvQuantMode",
                        detail: "cache quantMode \(cache.quantMode.rawValue) disagrees with model \(kvQuantMode.rawValue)")
                }
                guard cache.length == state.position else {
                    throw Qwen4SessionRefusal(
                        field: "layer.\(layerIndex).qsa",
                        detail: "QSA cache length \(cache.length) disagrees with state position \(state.position)")
                }
                let openGroupStart = state.position / qsaGeom.compressRatio * qsaGeom.compressRatio
                guard cache.rawIndexKeyStart >= 0, cache.rawIndexKeyStart <= openGroupStart,
                    cache.rawIndexKeyStart.isMultiple(of: qsaGeom.compressRatio)
                else {
                    throw Qwen4SessionRefusal(
                        field: "layer.\(layerIndex).qsa.rawIndexKeyStart",
                        detail: "rawIndexKeyStart \(cache.rawIndexKeyStart) is invalid for position \(state.position)")
                }
                if cache.rawIndexKeyStart < state.position {
                    let expectedRawShape = [state.position - cache.rawIndexKeyStart, qsaGeom.indexerHeadDimension]
                    guard let raw = cache.rawIndexKeys, raw.shape == expectedRawShape,
                        raw.dtype == activationDType
                    else {
                        throw Qwen4SessionRefusal(
                            field: "layer.\(layerIndex).qsa.rawIndexKeys",
                            detail: "rawIndexKeys do not match \(activationDType) \(expectedRawShape)")
                    }
                } else if cache.rawIndexKeys != nil {
                    throw Qwen4SessionRefusal(
                        field: "layer.\(layerIndex).qsa.rawIndexKeys",
                        detail: "rawIndexKeys present when rawIndexKeyStart == length")
                }
                let expectedKVDType: DType = kvQuantMode == .bf16 ? activationDType : .uint8
                let expectedKVLastDim: Int =
                    kvQuantMode == .bf16
                    ? qsaGeom.headDimension
                    : kvQuantMode.packedHeadBytes(headDimension: qsaGeom.headDimension)
                for block in cache.heldKeys {
                    guard block.dtype == expectedKVDType, block.ndim == 3,
                        block.shape[1] == qsaGeom.keyValueHeads,
                        block.shape[2] == expectedKVLastDim
                    else {
                        throw Qwen4SessionRefusal(
                            field: "layer.\(layerIndex).qsa.keys",
                            detail: "key block \(block.dtype) \(block.shape) does not match geometry")
                    }
                }
                for block in cache.heldValues {
                    guard block.dtype == expectedKVDType, block.ndim == 3,
                        block.shape[1] == qsaGeom.keyValueHeads,
                        block.shape[2] == expectedKVLastDim
                    else {
                        throw Qwen4SessionRefusal(
                            field: "layer.\(layerIndex).qsa.values",
                            detail: "value block \(block.dtype) \(block.shape) does not match geometry")
                    }
                }
                for block in cache.heldGroupKeys {
                    guard block.dtype == activationDType, block.ndim == 2,
                        block.shape[1] == qsaGeom.indexerHeadDimension
                    else {
                        throw Qwen4SessionRefusal(
                            field: "layer.\(layerIndex).qsa.groupKeys",
                            detail: "groupKey block \(block.dtype) \(block.shape) does not match geometry")
                    }
                }
                toEvaluate += cache.arrays
                qsaMetas.append(
                    QSALayerMeta(layer: layerIndex, rawIndexKeyStart: cache.rawIndexKeyStart))
            default:
                throw Qwen4SessionRefusal(
                    field: "layer.\(layerIndex)",
                    detail: "layer state kind disagrees with config kind \(expectedKind.rawValue)")
            }
        }
        // Evaluate only MLX-backed arrays; native GDN handles stay unmaterialized.
        if !toEvaluate.isEmpty { eval(toEvaluate) }

        var tokenBytes = Data()
        tokenBytes.reserveCapacity(consumedTokenIDs.count * 4)
        for id in consumedTokenIDs {
            let word = UInt32(id).littleEndian
            withUnsafeBytes(of: word) { tokenBytes.append(contentsOf: $0) }
        }

        // Helper that walks every payload chunk in canonical order so Pass 1
        // (table + SHA-256) and Pass 2 (streaming file write) visit the exact
        // same byte sequence without buffering the whole payload in RAM.
        func walkPayload(
            onEntry: (String, String, [Int], UInt64) -> Void,
            onChunk: (UnsafeRawBufferPointer) throws -> Void
        ) throws {
            var offset: UInt64 = 0

            func emitEntry(_ name: String, dtype: String, shape: [Int], bytes: UInt64) {
                onEntry(name, dtype, shape, offset)
                offset += bytes
            }

            func emitMLX(_ name: String, _ array: MLXArray) throws {
                try autoreleasepool {
                    let data = array.asData(access: .copy)
                    let dtypeName = try Qwen4SessionState.name(of: data.dType)
                    emitEntry(name, dtype: dtypeName, shape: data.shape, bytes: UInt64(data.data.count))
                    try data.data.withUnsafeBytes { try onChunk($0) }
                }
            }

            func emitBlocks(
                _ name: String, blocks: [MLXArray], totalShape: [Int], dtypeName: String
            ) throws {
                let width = Qwen4SessionState.width(dtypeName)!
                let expectedBytes = PayloadReader.byteCount(shape: totalShape, width: width)!
                emitEntry(name, dtype: dtypeName, shape: totalShape, bytes: expectedBytes)
                var emitted: UInt64 = 0
                for block in blocks {
                    try autoreleasepool {
                        let data = block.asData(access: .copy)
                        emitted += UInt64(data.data.count)
                        try data.data.withUnsafeBytes { try onChunk($0) }
                    }
                }
                guard emitted == expectedBytes else {
                    throw Qwen4SessionRefusal(
                        field: name,
                        detail: "block bytes \(emitted) do not match expected \(expectedBytes)")
                }
            }

            for (layerIndex, entry) in state.layers.enumerated() {
                switch entry {
                case .gatedDeltaNet(let gdn?):
                    switch gdn.backing {
                    case .mlx(let conv, let rec):
                        try emitMLX("layer.\(layerIndex).gdn.conv", conv)
                        try emitMLX("layer.\(layerIndex).gdn.recurrent", rec)
                    case .native(let handle):
                        try handle.withRawBytes { conv, rec in
                            let convType = try Qwen4SessionState.name(of: conv.dtype)
                            emitEntry(
                                "layer.\(layerIndex).gdn.conv", dtype: convType,
                                shape: conv.shape, bytes: UInt64(conv.bytes.count))
                            try onChunk(conv.bytes)

                            let recType = try Qwen4SessionState.name(of: rec.dtype)
                            emitEntry(
                                "layer.\(layerIndex).gdn.recurrent", dtype: recType,
                                shape: rec.shape, bytes: UInt64(rec.bytes.count))
                            try onChunk(rec.bytes)
                        }
                    }
                case .gatedDeltaNet(nil):
                    preconditionFailure("validated non-nil above")
                case .sparseAttention(let cache):
                    let kvDTypeName = kvQuantMode == .bf16 ? activationDTypeName : "uint8"
                    let kvLastDim =
                        kvQuantMode == .bf16
                        ? qsaGeom.headDimension
                        : kvQuantMode.packedHeadBytes(headDimension: qsaGeom.headDimension)
                    try emitBlocks(
                        "layer.\(layerIndex).qsa.keys",
                        blocks: cache.heldKeys,
                        totalShape: [cache.length, qsaGeom.keyValueHeads, kvLastDim],
                        dtypeName: kvDTypeName)
                    try emitBlocks(
                        "layer.\(layerIndex).qsa.values",
                        blocks: cache.heldValues,
                        totalShape: [cache.length, qsaGeom.keyValueHeads, kvLastDim],
                        dtypeName: kvDTypeName)
                    let groups = cache.completeGroups
                    if groups > 0 {
                        try emitBlocks(
                            "layer.\(layerIndex).qsa.groupKeys",
                            blocks: cache.heldGroupKeys,
                            totalShape: [groups, qsaGeom.indexerHeadDimension],
                            dtypeName: activationDTypeName)
                    }
                    if let raw = cache.rawIndexKeys {
                        try emitMLX("layer.\(layerIndex).qsa.rawIndexKeys", raw)
                    }
                }
            }
            try emitMLX("ple.convolution", pleConv)
            emitEntry(
                "tokens", dtype: "uint32", shape: [consumedTokenIDs.count],
                bytes: UInt64(tokenBytes.count))
            try tokenBytes.withUnsafeBytes { try onChunk($0) }
        }

        // Pass 1: build tensor table and compute payload SHA-256.
        var entries = [TensorEntry]()
        var payloadHasher = CryptoKit.SHA256()
        var payloadBytes: UInt64 = 0
        try walkPayload(
            onEntry: { name, dtype, shape, offset in
                let w = Self.width(dtype)!
                let bytes = PayloadReader.byteCount(shape: shape, width: w)!
                entries.append(
                    TensorEntry(name: name, dtype: dtype, shape: shape, offset: offset, bytes: bytes))
            },
            onChunk: { buffer in
                payloadBytes += UInt64(buffer.count)
                if let base = buffer.baseAddress, buffer.count > 0 {
                    payloadHasher.update(bufferPointer: UnsafeRawBufferPointer(start: base, count: buffer.count))
                }
            })

        let payloadSHA256 = payloadHasher.finalize().map { String(format: "%02x", $0) }.joined()
        let tokenDigest = tokenSHA256(consumedTokenIDs)
        let header = Header(
            format: format,
            version: version,
            binding: binding,
            inferenceRevision: inferenceRevision,
            geometry: geometry,
            positions: state.position,
            tokens: TokenDigest(count: consumedTokenIDs.count, sha256: tokenDigest),
            pendingTokenID: pendingTokenID,
            turnCount: turnCount,
            historyKey: historyKey,
            transcriptHistoryKey: transcriptHistoryKey,
            reasoningEffort: reasoningEffort,
            pleNGramPrevious: state.ple.ngram.previous,
            qsaLayers: qsaMetas,
            tensors: entries,
            payloadBytes: payloadBytes,
            payloadSHA256: payloadSHA256)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let headerData = try encoder.encode(header)

        // Pass 2: stream prefix + header + payload to a sibling `.tmp` file,
        // then atomically rename over `url`.
        let parent = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        let tmpURL = parent.appendingPathComponent(
            ".\(url.lastPathComponent).\(UUID().uuidString).tmp", isDirectory: false)
        let fd = Darwin.open(
            tmpURL.path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, S_IRUSR | S_IWUSR)
        guard fd >= 0 else {
            throw StorageCoreError.posix(operation: "open", path: tmpURL.path, code: errno)
        }
        var closed = false
        var renamed = false
        defer {
            if !closed { _ = Darwin.close(fd) }
            if !renamed { _ = Darwin.unlink(tmpURL.path) }
        }

        func writeAll(_ buffer: UnsafeRawBufferPointer) throws {
            guard let base = buffer.baseAddress, buffer.count > 0 else { return }
            var written = 0
            while written < buffer.count {
                let n = Darwin.write(fd, base + written, buffer.count - written)
                if n < 0 {
                    if errno == EINTR { continue }
                    throw StorageCoreError.posix(operation: "write", path: tmpURL.path, code: errno)
                }
                written += n
            }
        }

        try magic.withUnsafeBytes { try writeAll($0) }
        var headerLengthLE = UInt64(headerData.count).littleEndian
        try withUnsafeBytes(of: &headerLengthLE) { try writeAll($0) }
        try headerData.withUnsafeBytes { try writeAll($0) }

        var writtenPayloadBytes: UInt64 = 0
        try walkPayload(
            onEntry: { _, _, _, _ in },
            onChunk: { buffer in
                try writeAll(buffer)
                writtenPayloadBytes += UInt64(buffer.count)
            })
        guard writtenPayloadBytes == payloadBytes else {
            throw Qwen4SessionRefusal(
                field: "payload",
                detail: "wrote \(writtenPayloadBytes) B, expected \(payloadBytes) B")
        }
        if Darwin.close(fd) != 0 {
            let code = errno
            closed = true
            throw StorageCoreError.posix(operation: "close", path: tmpURL.path, code: code)
        }
        closed = true
        guard Darwin.rename(tmpURL.path, url.path) == 0 else {
            throw StorageCoreError.posix(operation: "rename", path: url.path, code: errno)
        }
        renamed = true

        let fileBytes = UInt64(prefixBytes + headerData.count) + payloadBytes
        return Qwen4SessionSnapshotSummary(
            fileBytes: fileBytes,
            tensorBytes: payloadBytes,
            positions: state.position,
            tokenSHA256: tokenDigest)
    }

    // MARK: - Validate & Restore

    /// Validate a Qwen4 session state snapshot file on disk without allocating any
    /// GPU/MLX tensors: verifies regular file, magic, header, format/version,
    /// `binding`, `inferenceRevision`, `Geometry` (including `kvQuantMode`),
    /// payload length & SHA-256, stored `tokens` digest, and every expected tensor
    /// descriptor in the manifest.
    public static func validate(
        at url: URL,
        container: Qwen4Container,
        binding: Qwen4SessionBinding,
        activationDType: DType = .bfloat16,
        rowDequantization: Qwen4RowDequantization = .scaleDType,
        kvQuantMode: Qwen4KVQuantMode = .bf16
    ) throws -> (consumedTokenIDs: [Int], pendingTokenID: Int?, fileBytes: UInt64) {
        var st = Darwin.stat()
        guard Darwin.lstat(url.path, &st) == 0,
            (st.st_mode & S_IFMT) == S_IFREG,
            st.st_size > 0
        else {
            throw Qwen4SessionRefusal(
                field: "file", detail: "\(url.path) is not a non-empty regular file")
        }
        let validated = try loadAndValidateEnvelope(
            from: url,
            container: container,
            binding: binding,
            activationDType: activationDType,
            rowDequantization: rowDequantization,
            kvQuantMode: kvQuantMode)
        let header = validated.header
        let reader = validated.reader
        let config = container.config
        let rawStartsByLayer = Dictionary(
            uniqueKeysWithValues: header.qsaLayers.map { ($0.layer, $0.rawIndexKeyStart) })

        let activationDTypeName = try name(of: activationDType)
        let gdnGeom = Qwen4GatedDeltaNet.Geometry(
            hidden: config.hiddenSize, keyHeads: config.linearKeyHeadCount,
            valueHeads: config.linearValueHeadCount, keyHeadDim: config.linearKeyHeadDimension,
            valueHeadDim: config.linearValueHeadDimension,
            convKernel: config.linearConvolutionKernel, eps: config.rmsNormEpsilon)
        let qsaGeom = try Qwen4SparseAttentionGeometry(
            hiddenSize: config.hiddenSize, heads: config.attentionHeadCount,
            keyValueHeads: config.keyValueHeadCount, headDimension: config.attentionHeadDimension,
            rotaryDimension: config.rotaryDimension, ropeTheta: config.ropeTheta,
            indexerHeads: config.indexerHeadCount, indexerHeadDimension: config.indexerHeadDimension,
            indexerBudget: config.indexerBudget, compressRatio: config.indexerCompressRatio,
            normEpsilon: config.rmsNormEpsilon,
            normConvention: container.behaviour.sparseAttentionNormConvention,
            tieRule: container.behaviour.tieRule)

        let convShape = [gdnGeom.convKernel - 1, gdnGeom.convChannels]
        let recShape = [gdnGeom.valueHeads, gdnGeom.keyHeadDim, gdnGeom.valueHeadDim]
        let completeGroups = header.positions / qsaGeom.compressRatio
        let openGroupStart = completeGroups * qsaGeom.compressRatio

        for (layerIndex, kind) in config.layerKinds.enumerated() {
            switch kind {
            case .gatedDeltaNet:
                try reader.verifyArray(
                    "layer.\(layerIndex).gdn.conv", dtype: activationDTypeName, shape: convShape)
                try reader.verifyArray(
                    "layer.\(layerIndex).gdn.recurrent", dtype: "float32", shape: recShape)
            case .sparseAttention:
                let rawStart = rawStartsByLayer[layerIndex]!
                guard rawStart >= 0 && rawStart <= openGroupStart
                    && rawStart.isMultiple(of: qsaGeom.compressRatio)
                else {
                    throw Qwen4SessionRefusal(
                        field: "layer.\(layerIndex).qsa.rawIndexKeyStart",
                        detail: "rawIndexKeyStart \(rawStart) is invalid for position \(header.positions)")
                }
                let kvDTypeName = kvQuantMode == .bf16 ? activationDTypeName : "uint8"
                let kvLastDim =
                    kvQuantMode == .bf16
                    ? qsaGeom.headDimension
                    : kvQuantMode.packedHeadBytes(headDimension: qsaGeom.headDimension)
                try reader.verifyArray(
                    "layer.\(layerIndex).qsa.keys", dtype: kvDTypeName,
                    shape: [header.positions, qsaGeom.keyValueHeads, kvLastDim])
                try reader.verifyArray(
                    "layer.\(layerIndex).qsa.values", dtype: kvDTypeName,
                    shape: [header.positions, qsaGeom.keyValueHeads, kvLastDim])
                if completeGroups > 0 {
                    try reader.verifyArray(
                        "layer.\(layerIndex).qsa.groupKeys", dtype: activationDTypeName,
                        shape: [completeGroups, qsaGeom.indexerHeadDimension])
                } else {
                    try reader.requireAbsent("layer.\(layerIndex).qsa.groupKeys")
                }
                if rawStart < header.positions {
                    try reader.verifyArray(
                        "layer.\(layerIndex).qsa.rawIndexKeys", dtype: activationDTypeName,
                        shape: [header.positions - rawStart, qsaGeom.indexerHeadDimension])
                } else {
                    try reader.requireAbsent("layer.\(layerIndex).qsa.rawIndexKeys")
                }
            }
        }

        let pleStateLength = (config.pleConvolutionKernel - 1) * config.ngramSize
        try reader.verifyArray(
            "ple.convolution", dtype: activationDTypeName,
            shape: [pleStateLength, config.streamWidth])
        try reader.requireAllConsumed()

        return (validated.tokens, header.pendingTokenID, validated.fileBytes)
    }

    private struct ValidatedEnvelope {
        let header: Header
        let reader: PayloadReader
        let tokens: [Int]
        let fileBytes: UInt64
    }

    private static func loadAndValidateEnvelope(
        from url: URL,
        container: Qwen4Container,
        binding: Qwen4SessionBinding,
        activationDType: DType,
        rowDequantization: Qwen4RowDequantization,
        kvQuantMode: Qwen4KVQuantMode
    ) throws -> ValidatedEnvelope {
        try requireLittleEndian()
        let file: Data
        do {
            file = try Data(contentsOf: url, options: .mappedIfSafe)
        } catch {
            throw Qwen4SessionRefusal(
                field: "file", detail: "\(url.path) cannot be read: \(error)")
        }
        guard file.count >= prefixBytes else {
            throw Qwen4SessionRefusal(
                field: "file", detail: "truncated: \(file.count) B is shorter than the prefix")
        }
        guard Array(file.prefix(magic.count)) == magic else {
            throw Qwen4SessionRefusal(
                field: "magic", detail: "this is not a Qwen4 session state file")
        }
        let headerLength = file.withUnsafeBytes {
            UInt64(littleEndian: $0.loadUnaligned(fromByteOffset: magic.count, as: UInt64.self))
        }
        guard headerLength <= UInt64(file.count - prefixBytes) else {
            throw Qwen4SessionRefusal(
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
            throw Qwen4SessionRefusal(
                field: "header", detail: "the header does not decode: \(error)")
        }

        func require(_ condition: Bool, _ field: String, _ detail: @autoclosure () -> String) throws {
            if !condition { throw Qwen4SessionRefusal(field: field, detail: detail()) }
        }
        try require(header.format == format, "format", "\(header.format) is not \(format)")
        try require(
            header.version == version, "version",
            "format version \(header.version); this build reads \(version)")
        try require(
            header.binding.sourceRepository == binding.sourceRepository,
            "binding.sourceRepository",
            "written against \(header.binding.sourceRepository), opened \(binding.sourceRepository)")
        try require(
            header.binding.sourceRevision == binding.sourceRevision,
            "binding.sourceRevision",
            "written against \(header.binding.sourceRevision), opened \(binding.sourceRevision)")
        try require(
            header.binding.publicationRevision == binding.publicationRevision,
            "binding.publicationRevision",
            "written against \(header.binding.publicationRevision), opened \(binding.publicationRevision)")
        try require(
            header.binding.treeIdentity == binding.treeIdentity,
            "binding.treeIdentity",
            "written against tree \(header.binding.treeIdentity), opened \(binding.treeIdentity)")
        try require(
            header.inferenceRevision == inferenceRevision,
            "inferenceRevision",
            "written by \(header.inferenceRevision); this runner implements \(inferenceRevision)")

        let config = container.config
        let expectedGeometry = try Geometry(
            config: config, behaviour: container.behaviour,
            activationDType: activationDType, rowDequantization: rowDequantization,
            kvQuantMode: kvQuantMode)
        if header.geometry != expectedGeometry {
            throw Qwen4SessionRefusal(
                field: "geometry." + (try firstDifference(header.geometry, expectedGeometry)),
                detail: "the snapshot's configuration is not this model's")
        }

        let payloadLength = UInt64(file.count - headerEnd)
        try require(
            payloadLength == header.payloadBytes, "payload",
            "truncated or extended: the header declares \(header.payloadBytes) B and the "
                + "file holds \(payloadLength) B")
        let actualPayloadSHA = file.withUnsafeBytes { raw -> String in
            var hasher = CryptoKit.SHA256()
            let count = file.count - headerEnd
            if count > 0, let base = raw.baseAddress {
                hasher.update(
                    bufferPointer: UnsafeRawBufferPointer(
                        start: base.advanced(by: headerEnd), count: count))
            }
            return hasher.finalize().map { String(format: "%02x", $0) }.joined()
        }
        try require(
            actualPayloadSHA == header.payloadSHA256, "payloadSHA256",
            "the payload does not hash to the header's digest")

        let reader = try PayloadReader(
            entries: header.tensors, file: file, payloadStart: headerEnd,
            payloadBytes: file.count - headerEnd)
        let tokenBytes = try reader.raw("tokens", dtype: "uint32")
        try require(
            tokenBytes.shape == [header.tokens.count], "tokens.count",
            "the header declares \(header.tokens.count) ids and the payload holds \(tokenBytes.shape)")
        let tokens: [Int] = tokenBytes.data.withUnsafeBytes { raw in
            (0..<header.tokens.count).map {
                Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)))
            }
        }
        try require(
            tokenSHA256(tokens) == header.tokens.sha256, "tokens.sha256",
            "the stored ids do not hash to the header's digest")
        try require(
            header.positions == tokens.count && header.positions > 0
                && header.positions <= config.maximumPositionCount,
            "positions",
            "\(header.positions) positions against \(tokens.count) ids (limit \(config.maximumPositionCount))")
        try require(
            tokens.allSatisfy { $0 >= 0 && $0 < config.vocabularySize }, "tokens",
            "an id lies outside the \(config.vocabularySize)-entry vocabulary")
        if let pending = header.pendingTokenID {
            try require(
                pending >= 0 && pending < config.vocabularySize, "pendingTokenID",
                "pending id \(pending) lies outside the \(config.vocabularySize)-entry vocabulary")
        }
        try require(
            header.turnCount >= 0, "turnCount", "turnCount \(header.turnCount) is negative")
        let expectedLookback = config.ngramSize - 1
        try require(
            header.pleNGramPrevious.count == expectedLookback
                && header.pleNGramPrevious.allSatisfy { $0 >= 0 && $0 < config.vocabularySize },
            "pleNGramPrevious",
            "expected \(expectedLookback) valid vocabulary ids")

        // Map QSA layer metadata strictly against the model's QSA layer indices.
        let expectedQSALayers = config.layerKinds.enumerated().compactMap {
            $0.element == .sparseAttention ? $0.offset : nil
        }
        let headerQSALayers = header.qsaLayers.map(\.layer)
        try require(
            headerQSALayers == expectedQSALayers, "qsaLayers",
            "stored QSA layers \(headerQSALayers) do not match model \(expectedQSALayers)")

        return ValidatedEnvelope(
            header: header, reader: reader, tokens: tokens, fileBytes: UInt64(file.count))
    }

    /// Rebuild a Qwen4 generation state and chat metadata for `model` from `url`.
    public static func restore(
        from url: URL,
        model: Qwen4Model,
        binding: Qwen4SessionBinding
    ) throws -> Qwen4RestoredSession {
        try restore(
            from: url,
            container: model.container,
            binding: binding,
            activationDType: model.options.activationDType,
            rowDequantization: model.options.rowDequantization,
            rollbackWindow: model.options.rollbackWindow,
            attentionRollbackWindow: model.attentionRollbackWindow,
            kvQuantMode: model.options.kvQuantMode)
    }

    /// Rebuild a Qwen4 generation state and chat metadata from `url` against
    /// `container` without requiring a constructed ``Qwen4Model`` first.
    public static func restore(
        from url: URL,
        container: Qwen4Container,
        binding: Qwen4SessionBinding,
        activationDType: DType = .bfloat16,
        rowDequantization: Qwen4RowDequantization = .scaleDType,
        rollbackWindow: Int = 0,
        attentionRollbackWindow: Int = 0,
        blockPositions: Int = Qwen4SparseAttentionCache.defaultBlockPositions,
        kvQuantMode: Qwen4KVQuantMode = .bf16
    ) throws -> Qwen4RestoredSession {
        let validated = try loadAndValidateEnvelope(
            from: url,
            container: container,
            binding: binding,
            activationDType: activationDType,
            rowDequantization: rowDequantization,
            kvQuantMode: kvQuantMode)
        let header = validated.header
        let reader = validated.reader
        let tokens = validated.tokens
        let config = container.config

        func require(_ condition: Bool, _ field: String, _ detail: @autoclosure () -> String) throws {
            if !condition { throw Qwen4SessionRefusal(field: field, detail: detail()) }
        }
        let rawStartsByLayer = Dictionary(
            uniqueKeysWithValues: header.qsaLayers.map { ($0.layer, $0.rawIndexKeyStart) })

        let activationDTypeName = try name(of: activationDType)
        let gdnGeom = Qwen4GatedDeltaNet.Geometry(
            hidden: config.hiddenSize, keyHeads: config.linearKeyHeadCount,
            valueHeads: config.linearValueHeadCount, keyHeadDim: config.linearKeyHeadDimension,
            valueHeadDim: config.linearValueHeadDimension,
            convKernel: config.linearConvolutionKernel, eps: config.rmsNormEpsilon)
        let qsaGeom = try Qwen4SparseAttentionGeometry(
            hiddenSize: config.hiddenSize, heads: config.attentionHeadCount,
            keyValueHeads: config.keyValueHeadCount, headDimension: config.attentionHeadDimension,
            rotaryDimension: config.rotaryDimension, ropeTheta: config.ropeTheta,
            indexerHeads: config.indexerHeadCount, indexerHeadDimension: config.indexerHeadDimension,
            indexerBudget: config.indexerBudget, compressRatio: config.indexerCompressRatio,
            normEpsilon: config.rmsNormEpsilon,
            normConvention: container.behaviour.sparseAttentionNormConvention,
            tieRule: container.behaviour.tieRule)

        let convShape = [gdnGeom.convKernel - 1, gdnGeom.convChannels]
        let recShape = [gdnGeom.valueHeads, gdnGeom.keyHeadDim, gdnGeom.valueHeadDim]
        let groupBlockRows = blockPositions / qsaGeom.compressRatio
        let completeGroups = header.positions / qsaGeom.compressRatio
        let openGroupStart = completeGroups * qsaGeom.compressRatio

        var layers = [Qwen4ModelState.Layer]()
        layers.reserveCapacity(config.numberOfLayers)
        for (layerIndex, kind) in config.layerKinds.enumerated() {
            switch kind {
            case .gatedDeltaNet:
                let conv = try reader.array(
                    "layer.\(layerIndex).gdn.conv", dtype: activationDTypeName, shape: convShape)
                let rec = try reader.array(
                    "layer.\(layerIndex).gdn.recurrent", dtype: "float32", shape: recShape)
                layers.append(
                    .gatedDeltaNet(
                        Qwen4GatedDeltaNet.State(
                            convInputs: conv, recurrent: rec, positions: header.positions)))
            case .sparseAttention:
                let rawStart = rawStartsByLayer[layerIndex]!
                try require(
                    rawStart >= 0 && rawStart <= openGroupStart
                        && rawStart.isMultiple(of: qsaGeom.compressRatio),
                    "layer.\(layerIndex).qsa.rawIndexKeyStart",
                    "rawIndexKeyStart \(rawStart) is invalid for position \(header.positions)")
                let kvDTypeName = kvQuantMode == .bf16 ? activationDTypeName : "uint8"
                let kvLastDim =
                    kvQuantMode == .bf16
                    ? qsaGeom.headDimension
                    : kvQuantMode.packedHeadBytes(headDimension: qsaGeom.headDimension)
                let keyBlocks = try reader.chunkedArrays(
                    "layer.\(layerIndex).qsa.keys", dtype: kvDTypeName,
                    shape: [header.positions, qsaGeom.keyValueHeads, kvLastDim],
                    blockRows: blockPositions)
                let valueBlocks = try reader.chunkedArrays(
                    "layer.\(layerIndex).qsa.values", dtype: kvDTypeName,
                    shape: [header.positions, qsaGeom.keyValueHeads, kvLastDim],
                    blockRows: blockPositions)
                let groupKeyBlocks: [MLXArray]
                if completeGroups > 0 {
                    groupKeyBlocks = try reader.chunkedArrays(
                        "layer.\(layerIndex).qsa.groupKeys", dtype: activationDTypeName,
                        shape: [completeGroups, qsaGeom.indexerHeadDimension],
                        blockRows: groupBlockRows)
                } else {
                    try reader.requireAbsent("layer.\(layerIndex).qsa.groupKeys")
                    groupKeyBlocks = []
                }
                let rawKeys: MLXArray?
                if rawStart < header.positions {
                    rawKeys = try reader.array(
                        "layer.\(layerIndex).qsa.rawIndexKeys", dtype: activationDTypeName,
                        shape: [header.positions - rawStart, qsaGeom.indexerHeadDimension])
                } else {
                    try reader.requireAbsent("layer.\(layerIndex).qsa.rawIndexKeys")
                    rawKeys = nil
                }
                let cache: Qwen4SparseAttentionCache
                do {
                    cache = try Qwen4SparseAttentionCache.restored(
                        geometry: qsaGeom,
                        rollbackWindow: attentionRollbackWindow,
                        blockPositions: blockPositions,
                        quantMode: kvQuantMode,
                        length: header.positions,
                        keyBlocks: keyBlocks,
                        valueBlocks: valueBlocks,
                        groupKeyBlocks: groupKeyBlocks,
                        rawIndexKeyStart: rawStart,
                        rawIndexKeys: rawKeys)
                } catch {
                    throw Qwen4SessionRefusal(
                        field: "layer.\(layerIndex).qsa", detail: "\(error)")
                }
                layers.append(.sparseAttention(cache))
            }
        }

        let pleStateLength = (config.pleConvolutionKernel - 1) * config.ngramSize
        let pleConv = try reader.array(
            "ple.convolution", dtype: activationDTypeName,
            shape: [pleStateLength, config.streamWidth])
        try reader.requireAllConsumed()

        let pleState = Qwen4PLE.State(
            ngram: Qwen4NGramContext(previous: header.pleNGramPrevious),
            convolution: pleConv)
        let modelState = Qwen4ModelState(
            position: header.positions,
            layers: layers,
            ple: pleState,
            rollbackWindow: rollbackWindow)
        return Qwen4RestoredSession(
            state: modelState,
            consumedTokenIDs: tokens,
            pendingTokenID: header.pendingTokenID,
            turnCount: header.turnCount,
            historyKey: header.historyKey,
            transcriptHistoryKey: header.transcriptHistoryKey,
            reasoningEffort: header.reasoningEffort)
    }

    // MARK: - Helpers

    private static func requireLittleEndian() throws {
        guard 1.littleEndian == 1 else {
            throw Qwen4SessionRefusal(
                field: "byteOrder", detail: "session state files are little-endian")
        }
    }

    private static func firstDifference(_ stored: Geometry, _ current: Geometry) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let left = try JSONSerialization.jsonObject(with: encoder.encode(stored))
            as? [String: Any] ?? [:]
        let right = try JSONSerialization.jsonObject(with: encoder.encode(current))
            as? [String: Any] ?? [:]
        for key in Set(left.keys).union(right.keys).sorted()
            where !(left[key] as AnyObject).isEqual(right[key])
        {
            return "\(key) (stored \(left[key] ?? "none"), model \(right[key] ?? "none"))"
        }
        return "unknown"
    }

    static func rowDequantizationName(_ mode: Qwen4RowDequantization) -> String {
        switch mode {
        case .scaleDType: return "scaleDType"
        case .float32: return "float32"
        }
    }

    static let dtypeNames: [String: DType] = [
        "bool": .bool, "uint8": .uint8, "uint32": .uint32, "int32": .int32,
        "int64": .int64, "float16": .float16, "bfloat16": .bfloat16, "float32": .float32,
    ]

    static func name(of dtype: DType) throws -> String {
        guard let name = dtypeNames.first(where: { $0.value == dtype })?.key else {
            throw Qwen4SessionRefusal(
                field: "dtype", detail: "\(dtype) has no session-state name")
        }
        return name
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

    final class PayloadReader {
        private let file: Data
        private let payloadStart: Int
        private let payloadBytes: Int
        private var entries: [String: TensorEntry]
        private var consumed = Set<String>()

        init(entries list: [TensorEntry], file: Data, payloadStart: Int, payloadBytes: Int) throws {
            self.file = file
            self.payloadStart = payloadStart
            self.payloadBytes = payloadBytes
            var entries = [String: TensorEntry]()
            for entry in list {
                guard entries[entry.name] == nil else {
                    throw Qwen4SessionRefusal(
                        field: entry.name, detail: "appears twice in the tensor table")
                }
                guard let width = Qwen4SessionState.width(entry.dtype) else {
                    throw Qwen4SessionRefusal(
                        field: entry.name, detail: "unknown dtype \(entry.dtype)")
                }
                guard
                    Self.byteCount(shape: entry.shape, width: width) == entry.bytes,
                    Self.fits(
                        offset: entry.offset, bytes: entry.bytes, payloadBytes: payloadBytes)
                else {
                    throw Qwen4SessionRefusal(
                        field: entry.name,
                        detail: "shape \(entry.shape) of \(entry.dtype) does not match its "
                            + "\(entry.bytes) B at offset \(entry.offset) in a "
                            + "\(payloadBytes) B payload")
                }
                entries[entry.name] = entry
            }
            self.entries = entries
        }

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

        static func fits(offset: UInt64, bytes: UInt64, payloadBytes: Int) -> Bool {
            let end = offset.addingReportingOverflow(bytes)
            return !end.overflow && end.partialValue <= UInt64(Int64.max)
                && payloadBytes >= 0 && end.partialValue <= UInt64(payloadBytes)
        }

        func raw(_ name: String, dtype: String) throws -> (shape: [Int], data: Data) {
            guard let entry = entries[name] else {
                throw Qwen4SessionRefusal(field: name, detail: "missing")
            }
            guard entry.dtype == dtype else {
                throw Qwen4SessionRefusal(
                    field: name, detail: "stored as \(entry.dtype), expected \(dtype)")
            }
            consumed.insert(name)
            let start = payloadStart + Int(entry.offset)
            let end = start + Int(entry.bytes)
            return (entry.shape, file.subdata(in: start..<end))
        }

        func verifyArray(_ name: String, dtype: String, shape: [Int]) throws {
            guard let entry = entries[name] else {
                throw Qwen4SessionRefusal(field: name, detail: "missing")
            }
            guard entry.shape == shape else {
                throw Qwen4SessionRefusal(
                    field: name, detail: "stored shape \(entry.shape), expected \(shape)")
            }
            guard entry.dtype == dtype else {
                throw Qwen4SessionRefusal(
                    field: name, detail: "stored as \(entry.dtype), expected \(dtype)")
            }
            guard Qwen4SessionState.dtypeNames[entry.dtype] != nil,
                !shape.isEmpty, shape.allSatisfy({ $0 > 0 })
            else {
                throw Qwen4SessionRefusal(
                    field: name, detail: "\(entry.dtype) \(shape) is not a non-empty array")
            }
            consumed.insert(name)
        }

        func array(_ name: String, dtype: String, shape: [Int]) throws -> MLXArray {
            guard let entry = entries[name] else {
                throw Qwen4SessionRefusal(field: name, detail: "missing")
            }
            guard entry.shape == shape else {
                throw Qwen4SessionRefusal(
                    field: name, detail: "stored shape \(entry.shape), expected \(shape)")
            }
            guard entry.dtype == dtype else {
                throw Qwen4SessionRefusal(
                    field: name, detail: "stored as \(entry.dtype), expected \(dtype)")
            }
            guard let type = Qwen4SessionState.dtypeNames[entry.dtype],
                !shape.isEmpty, shape.allSatisfy({ $0 > 0 })
            else {
                throw Qwen4SessionRefusal(
                    field: name, detail: "\(entry.dtype) \(shape) is not a non-empty array")
            }
            consumed.insert(name)
            let start = payloadStart + Int(entry.offset)
            let end = start + Int(entry.bytes)
            return MLXArray(file.subdata(in: start..<end), shape, dtype: type)
        }

        /// Reads a contiguous tensor directly into `blockRows`-sized chunks along
        /// axis 0 without allocating a single monolithic array for all rows.
        func chunkedArrays(
            _ name: String, dtype: String, shape: [Int], blockRows: Int
        ) throws -> [MLXArray] {
            guard let entry = entries[name] else {
                throw Qwen4SessionRefusal(field: name, detail: "missing")
            }
            guard entry.shape == shape else {
                throw Qwen4SessionRefusal(
                    field: name, detail: "stored shape \(entry.shape), expected \(shape)")
            }
            guard entry.dtype == dtype else {
                throw Qwen4SessionRefusal(
                    field: name, detail: "stored as \(entry.dtype), expected \(dtype)")
            }
            guard let type = Qwen4SessionState.dtypeNames[entry.dtype],
                let width = Qwen4SessionState.width(entry.dtype),
                !shape.isEmpty, shape.allSatisfy({ $0 > 0 }), blockRows > 0
            else {
                throw Qwen4SessionRefusal(
                    field: name, detail: "\(entry.dtype) \(shape) cannot be chunked by \(blockRows)")
            }
            consumed.insert(name)
            let totalRows = shape[0]
            let tailShape = Array(shape.dropFirst())
            let rowBytes = tailShape.reduce(width, *)
            let baseOffset = payloadStart + Int(entry.offset)
            var chunks = [MLXArray]()
            chunks.reserveCapacity((totalRows + blockRows - 1) / blockRows)
            var row = 0
            while row < totalRows {
                let count = Swift.min(blockRows, totalRows - row)
                let start = baseOffset + row * rowBytes
                let end = start + count * rowBytes
                let chunkShape = [count] + tailShape
                chunks.append(MLXArray(file.subdata(in: start..<end), chunkShape, dtype: type))
                row += count
            }
            return chunks
        }

        func requireAbsent(_ name: String) throws {
            guard entries[name] == nil else {
                throw Qwen4SessionRefusal(
                    field: name, detail: "present where this layer holds none")
            }
        }

        func requireAllConsumed() throws {
            if let stray = entries.keys.sorted().first(where: { !consumed.contains($0) }) {
                throw Qwen4SessionRefusal(
                    field: stray, detail: "stored and not part of any state this model holds")
            }
        }
    }
}

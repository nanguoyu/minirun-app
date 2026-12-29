import Foundation
import StorageCore

/// Layout and arithmetic flags verified against upstream
/// `llama.cpp/src/models/qwen4exp.cpp` and carried in `format_version: 3`
/// (`layout: "gguf"`) manifests.
public struct Qwen4GGUFBehaviour: Sendable, Equatable {
    public enum AttnQKVGateLayout: String, Sendable, Equatable {
        case mergedQKVThenGate = "merged_qkv_then_gate"
        case separate = "separate"
    }

    public enum SSMBetaAlphaLayout: String, Sendable, Equatable {
        case mergedBetaThenAlpha = "merged_beta_then_alpha"
        case separate = "separate"
    }

    public enum SSMAConvention: String, Sendable, Equatable {
        case negExpALog = "neg_exp_a_log"
    }

    public enum AttnQGateLayout: String, Sendable, Equatable {
        case interleavedPerHead = "interleaved_per_head"
    }

    public let attnQKVGateLayout: AttnQKVGateLayout
    public let ssmBetaAlphaLayout: SSMBetaAlphaLayout
    public let ssmAConvention: SSMAConvention
    public let attnQGateLayout: AttnQGateLayout

    public init(
        attnQKVGateLayout: AttnQKVGateLayout,
        ssmBetaAlphaLayout: SSMBetaAlphaLayout,
        ssmAConvention: SSMAConvention,
        attnQGateLayout: AttnQGateLayout
    ) {
        self.attnQKVGateLayout = attnQKVGateLayout
        self.ssmBetaAlphaLayout = ssmBetaAlphaLayout
        self.ssmAConvention = ssmAConvention
        self.attnQGateLayout = attnQGateLayout
    }
}

/// The behaviours that differ between the two Qwen4 artifacts and are data in
/// the manifest, never a branch on an artifact's name (ADR 0026 decision 1).
///
/// Each is the property of the reference an artifact is gated against, as the
/// operator stages found them (design sections 3.5 and 13):
///
/// | field | A (mlx-vlm) | B (mlx-lm) | C (gguf v3) |
/// | --- | --- | --- | --- |
/// | `norm_weight_convention` | `offset_one` | `folded` | `folded` |
/// | `hc_down_includes_inject` | false: a separate `block_inject_weight` | true: 260 rows, sliced | true |
/// | `router_arithmetic` | `softmax-then-top-k` | `top-k-then-softmax` | `softmax-then-top-k` |
/// | `qsa_tie_rule` | `higher` | `lower` | `lower` |
///
/// B's merged inject is never converted into A's form or back (design
/// section 13, item 11): the runner computes each artifact the way its own
/// reference does.
public struct Qwen4ArtifactBehaviour: Sendable, Equatable {
    public let normConvention: Qwen4NormWeightConvention
    public let hyperConnectionDownIncludesInject: Bool
    public let routerArithmetic: Qwen4RouterArithmetic
    public let tieRule: Qwen4SparseAttentionTieRule
    /// Additional `qwen4exp.cpp` layout flags present on `format_version: 3`
    /// (`layout: "gguf"`) manifests; `nil` for v1/v2 MLX affine manifests.
    public let ggufBehaviour: Qwen4GGUFBehaviour?

    public init(
        normConvention: Qwen4NormWeightConvention, hyperConnectionDownIncludesInject: Bool,
        routerArithmetic: Qwen4RouterArithmetic, tieRule: Qwen4SparseAttentionTieRule,
        ggufBehaviour: Qwen4GGUFBehaviour? = nil
    ) {
        self.normConvention = normConvention
        self.hyperConnectionDownIncludesInject = hyperConnectionDownIncludesInject
        self.routerArithmetic = routerArithmetic
        self.tieRule = tieRule
        self.ggufBehaviour = ggufBehaviour
    }

    /// The QSA operator's spelling of the same convention.
    public var sparseAttentionNormConvention: Qwen4SparseAttentionNormConvention {
        switch normConvention {
        case .offsetOne: return .offsetOne
        case .folded: return .folded
        }
    }
}

/// `manifest.json` of a Qwen4 container, as `Tools/qwen4/build_qwen4_artifact.py`
/// writes it (design sections 5 and 12).
///
/// The manifest is the container's tensor table: for every source tensor its
/// dtype, shape, byte count, SHA-256, quantisation and placement, which is one
/// of a stream offset, a tile run (offset, stride and count) or a row range of
/// the n-gram row pages. Nothing here reads a weight byte.
public struct Qwen4Manifest: Sendable {
    public static let format = "qwen4_moe_container"
    public static let formatVersion = 1
    public static let bundleFormatVersion = 2
    public static let ggufFormatVersion = 3
    public static let readableFormatVersions = [1, 2, 3]

    /// Where a tensor's bytes are (design section 12, item 4).
    public enum Placement: Sendable, Equatable {
        /// One run at `offset` of a deterministic stream.
        case stream(file: String, offset: UInt64)
        /// Piece `i` of the tensor is at `offset + i * stride` of a tile file.
        case tiles(file: String, offset: UInt64, stride: Int, count: Int)
        /// Piece `i` of the tensor is at `offset + i * stride` of a co-located
        /// routed-expert bundle file (`EXPB` v1/v2 or v3).
        case expertBundle(file: String, offset: UInt64, stride: Int, count: Int)
        /// Rows `firstRow ..< firstRow + rows` of affine row pages, one region.
        case rows(file: String, firstRow: UInt64, rows: Int, region: String)
        /// Rows `firstRow ..< firstRow + rows` of a v3 GGML `MNRNENG1` row-page file.
        case engramRowPage(file: String, firstRow: UInt64, rows: Int, rowBytes: Int)

        public var file: String {
            switch self {
            case .stream(let file, _), .tiles(let file, _, _, _),
                .expertBundle(let file, _, _, _), .rows(let file, _, _, _),
                .engramRowPage(let file, _, _, _):
                return file
            }
        }
    }

    public struct Tensor: Sendable {
        public let name: String
        /// `U32`, `BF16`, `F32` or `I64` for v1/v2; canonical GGML type name
        /// (`Q4_K`, `IQ2_XXS`, `BF16`, `F32`, ...) for v3.
        public let dtype: String
        /// Row-major shape (`[rows, cols]` or `[experts, rows, cols]`). For v3
        /// tensors this is `ggmlDims.reversed()`.
        public let shape: [Int]
        public let bytes: Int
        /// The census family (`layer_dense`, `routed_expert`, `ngram`, ...).
        public let family: String
        public let unit: String
        public let placement: Placement
        /// The module and part (`weight`, `scales`, `biases`) of a quantised
        /// v1/v2 affine tensor, and its own quantisation; nil for plain or v3 tensors.
        public let module: String?
        public let part: String?
        public let quantization: Qwen4Quantization?
        /// Upstream GGML quantization type on `format_version: 3` tensors; nil on v1/v2.
        public let ggmlType: GGMLQuantType?
        /// Upstream GGML dimension order `[ne0, ne1, ...]` (`ne0` = innermost/cols)
        /// on `format_version: 3` tensors; nil on v1/v2.
        public let ggmlDims: [Int]?
        /// Routed-expert projection role (`"gate"`, `"up"`, `"down"`) on v3 routed
        /// expert tensors; nil otherwise.
        public let projection: String?
        public let sha256: String
    }

    public struct TileFile: Sendable, Equatable {
        public let rows: Int
        public let cols: Int
        public let tiles: Int
        public let bits: Int
        public let groupSize: Int
        public let tileStride: Int
    }

    public struct BundleProjection: Sendable, Equatable {
        public let rows: Int
        public let cols: Int
        public let bits: Int
        public let groupSize: Int
        public let offsetInBundle: Int
        public let packedBytes: Int
        public let scaleBytes: Int
        public let biasBytes: Int

        public var payloadBytes: Int { packedBytes + scaleBytes + biasBytes }
    }

    public struct BundleFile: Sendable, Equatable {
        public let experts: Int
        public let bundlePayloadBytes: Int
        public let bundleStride: Int
        public let firstBundleOffset: UInt64
        public let projections: [String: BundleProjection]
    }

    /// One projection inside an `EXPB` v3 GGML superblock expert bundle.
    public struct GGMLBundleProjection: Sendable, Equatable {
        public let ggmlType: GGMLQuantType
        public let rows: Int
        public let cols: Int
        public let offsetInBundle: Int
        public let payloadBytes: Int

        public var blockElements: Int { ggmlType.blockElements }
        public var blockBytes: Int { ggmlType.blockBytes }
    }

    /// Manifest file record for an `EXPB` v3 (`format_version: 3`) expert bundle.
    public struct GGMLBundleFile: Sendable, Equatable {
        public let formatVersion: Int
        public let experts: Int
        public let bundlePayloadBytes: Int
        public let bundleStride: Int
        public let firstBundleOffset: UInt64
        public let projections: [String: GGMLBundleProjection]
    }

    /// Manifest file record for an `MNRNENG1` v3 (`kind == "engram_rowpage"`) file.
    public struct GGMLEngramRowPageFile: Sendable, Equatable {
        public let formatVersion: Int
        public let ggmlType: GGMLQuantType
        public let tableRows: UInt64
        public let rowBase: UInt64
        public let partRows: UInt64
        public let rowValues: Int
        public let rowBytes: Int
        public let pageBytes: Int
        public let rowsPerPage: Int
        public let pages: UInt64
        public let partIndex: Int
    }

    public struct MetadataFile: Sendable, Equatable {
        public let bytes: UInt64
        public let sha256: String
    }

    public struct File: Sendable {
        public let path: String
        /// `stream`, `tiles`, `expert_bundle`, `rowpage`, or `engram_rowpage`.
        public let kind: String
        public let unit: String
        public let bytes: UInt64
        public let sha256: String?
        public let tiles: TileFile?
        public let bundle: BundleFile?
        public let ggmlBundle: GGMLBundleFile?
        public let engramRowPage: GGMLEngramRowPageFile?
    }

    public struct NGram: Sendable, Equatable {
        public let rows: UInt64
        public let paddedRows: UInt64
        public let tableRows: UInt64
        public let rowValues: Int
        /// MLX affine bit width and group size (0 on v3 GGML manifests).
        public let bits: Int
        public let groupSize: Int
        /// GGML superblock type and page geometry on v3 manifests; nil on v1/v2.
        public let ggmlType: GGMLQuantType?
        public let rowBytes: Int?
        public let rowsPerPage: Int?
        public let pageBytes: Int?
        public let imageTokenID: Int?
        public let headVocabularySizes: [UInt64]
        public let headOffsets: [UInt64]
        /// A's or v3 GGUF's stored `layer_multipliers`; nil for B, whose runner derives them.
        public let multipliers: [Int64]?
        public let eos: Int
    }

    public let containerFormatVersion: Int
    public let sourceName: String
    public let sourceRepository: String
    public let sourceRevision: String
    public let layout: Qwen4ModuleLayout
    public let behaviour: Qwen4ArtifactBehaviour
    public let ngram: NGram
    public let mtpUnits: [String]
    public let units: [String]
    /// `family -> (tensors, bytes)`, the builder's census.
    public let census: [String: (tensors: Int, bytes: UInt64)]
    public let files: [String: File]
    public let metadataFiles: [String: MetadataFile]
    public let tensors: [String: Tensor]
    public let containerBytes: UInt64

    /// Validates that a manifest file path is a clean relative POSIX path
    /// confined to the container root (no leading or trailing `/`, no empty
    /// components, no `.` or `..`, no `\`, no NUL byte).
    public static func isSafeRelativePath(_ path: String) -> Bool {
        guard !path.isEmpty,
            !path.hasPrefix("/"),
            !path.hasSuffix("/"),
            !path.contains("\\"),
            !path.contains("\0")
        else { return false }
        let parts = path.split(separator: "/", omittingEmptySubsequences: false)
        guard !parts.isEmpty else { return false }
        return parts.allSatisfy { component in
            !component.isEmpty && component != "." && component != ".."
        }
    }

    /// Whether this manifest describes a `format_version: 3` (`layout: "gguf"`)
    /// GSQ-RCO container.
    public var isGGUF: Bool {
        containerFormatVersion == Self.ggufFormatVersion && layout == .gguf
    }

    public init(url: URL) throws {
        try self.init(json: Data(contentsOf: url))
    }

    public init(json: Data) throws {
        let root: Qwen4JSONFields
        do {
            guard let object = try JSONSerialization.jsonObject(with: json) as? [String: Any] else {
                throw Qwen4Error.artifact("manifest.json is not a JSON object")
            }
            root = Qwen4JSONFields(object, path: "manifest.")
        } catch let error as Qwen4Error {
            throw error
        } catch {
            throw Qwen4Error.artifact("manifest.json could not be decoded: \(error)")
        }
        // A field the readers refuse is named with its `manifest.` path.
        try self.init(root)
    }

    private init(_ root: Qwen4JSONFields) throws {
        let format = try root.string("format")
        let version = try root.integer("format_version")
        guard format == Self.format, Self.readableFormatVersions.contains(version) else {
            throw Qwen4Error.artifact(
                "format \(format) version \(version) is not \(Self.format) version "
                    + "\(Self.readableFormatVersions.map(String.init).joined(separator: " or "))")
        }
        containerFormatVersion = version
        let source = try root.object("source")
        sourceName = try source.string("name")
        sourceRepository = try source.string("repo")
        sourceRevision = try source.string("revision")
        let layoutName = try source.string("layout")
        guard let layout = Qwen4ModuleLayout(rawValue: layoutName) else {
            throw Qwen4Error.artifact(
                "source layout '\(layoutName)' is not mlx-vlm, mlx-lm, or gguf")
        }
        let isGGUFVersion = (version == Self.ggufFormatVersion)
        guard isGGUFVersion == (layout == .gguf) else {
            throw Qwen4Error.artifact(
                "format_version \(version) contradicts source.layout '\(layoutName)'")
        }
        self.layout = layout

        let model = try root.object("model")
        let conventionName = try model.string("norm_weight_convention")
        guard let convention = Qwen4NormWeightConvention(rawValue: conventionName) else {
            throw Qwen4Error.artifact("norm_weight_convention '\(conventionName)' is not known")
        }
        // The two behaviours the operator stages found (design sections 3.5
        // and 13, item 7). A container built before the builder wrote them
        // has to be rebuilt; the runner does not guess them from the layout.
        guard model.raw["router_arithmetic"] != nil, model.raw["qsa_tie_rule"] != nil else {
            throw Qwen4Error.artifact(
                "the manifest has no router_arithmetic or qsa_tie_rule; this container was built "
                    + "before the builder wrote them and must be rebuilt")
        }
        let routerName = try model.string("router_arithmetic")
        guard let router = Qwen4RouterArithmetic(rawValue: routerName) else {
            throw Qwen4Error.artifact("router_arithmetic '\(routerName)' is not known")
        }
        let tieName = try model.string("qsa_tie_rule")
        guard let tie = Qwen4SparseAttentionTieRule(rawValue: tieName) else {
            throw Qwen4Error.artifact("qsa_tie_rule '\(tieName)' is not known")
        }
        let ggufBehaviour: Qwen4GGUFBehaviour?
        if isGGUFVersion {
            let qkvGateName = try model.string("attn_qkv_gate_layout")
            guard let qkvGate = Qwen4GGUFBehaviour.AttnQKVGateLayout(rawValue: qkvGateName) else {
                throw Qwen4Error.artifact("attn_qkv_gate_layout '\(qkvGateName)' is not known")
            }
            let betaAlphaName = try model.string("ssm_beta_alpha_layout")
            guard let betaAlpha = Qwen4GGUFBehaviour.SSMBetaAlphaLayout(rawValue: betaAlphaName) else {
                throw Qwen4Error.artifact("ssm_beta_alpha_layout '\(betaAlphaName)' is not known")
            }
            let ssmAName = try model.string("ssm_a_convention")
            guard let ssmA = Qwen4GGUFBehaviour.SSMAConvention(rawValue: ssmAName) else {
                throw Qwen4Error.artifact("ssm_a_convention '\(ssmAName)' is not known")
            }
            let qGateName = try model.string("attn_q_gate_layout")
            guard let qGate = Qwen4GGUFBehaviour.AttnQGateLayout(rawValue: qGateName) else {
                throw Qwen4Error.artifact("attn_q_gate_layout '\(qGateName)' is not known")
            }
            ggufBehaviour = Qwen4GGUFBehaviour(
                attnQKVGateLayout: qkvGate,
                ssmBetaAlphaLayout: betaAlpha,
                ssmAConvention: ssmA,
                attnQGateLayout: qGate)
        } else {
            ggufBehaviour = nil
        }
        behaviour = Qwen4ArtifactBehaviour(
            normConvention: convention,
            hyperConnectionDownIncludesInject: try model.bool("hc_down_includes_inject"),
            routerArithmetic: router, tieRule: tie,
            ggufBehaviour: ggufBehaviour)
        mtpUnits = try model.strings("mtp_units")

        let ngram = try model.object("ngram")
        // Multipliers reach `Int64.max / vocabulary`, past what a double holds
        // exactly, so they are read as the integers JSONSerialization parsed.
        let multipliers: [Int64]?
        switch ngram.raw["multipliers"] {
        case nil, is NSNull:
            multipliers = nil
        case let numbers as [NSNumber]
        where numbers.allSatisfy({ CFGetTypeID($0) != CFBooleanGetTypeID() }):
            multipliers = numbers.map(\.int64Value)
        default:
            throw Qwen4Error.artifact("ngram.multipliers is not a list of integers")
        }
        func nonNegative(_ fields: Qwen4JSONFields, _ key: String) throws -> UInt64 {
            let value = try fields.integer(key)
            guard value >= 0 else { throw Qwen4Error.artifact("\(fields.path)\(key) is negative") }
            return UInt64(value)
        }
        func parseGGMLType(_ fields: Qwen4JSONFields) throws -> GGMLQuantType {
            let typeName = try fields.string("ggml_type")
            let typeID = try fields.integer("ggml_type_id")
            guard let byName = GGMLQuantType(name: typeName) else {
                throw Qwen4Error.artifact("\(fields.path)ggml_type '\(typeName)' is unknown")
            }
            guard let rawID = UInt32(exactly: typeID), let byID = GGMLQuantType(rawValue: rawID),
                byName == byID
            else {
                throw Qwen4Error.artifact(
                    "\(fields.path)ggml_type '\(typeName)' contradicts ggml_type_id \(typeID)")
            }
            return byName
        }

        if isGGUFVersion {
            let ngramType = try parseGGMLType(ngram)
            self.ngram = NGram(
                rows: try nonNegative(ngram, "rows"),
                paddedRows: try nonNegative(ngram, "padded_rows"),
                tableRows: try nonNegative(ngram, "table_rows"),
                rowValues: try ngram.positive("row_values"),
                bits: 0,
                groupSize: 0,
                ggmlType: ngramType,
                rowBytes: try ngram.positive("row_bytes"),
                rowsPerPage: try ngram.positive("rows_per_page"),
                pageBytes: try ngram.positive("page_bytes"),
                imageTokenID: try ngram.optionalInteger("image_token_id"),
                headVocabularySizes: try ngram.integers("head_vocab_sizes").map { UInt64($0) },
                headOffsets: try ngram.integers("head_offsets").map { UInt64($0) },
                multipliers: multipliers,
                eos: try ngram.integer("eos"))
        } else {
            self.ngram = NGram(
                rows: try nonNegative(ngram, "rows"),
                paddedRows: try nonNegative(ngram, "padded_rows"),
                tableRows: try nonNegative(ngram, "table_rows"),
                rowValues: try ngram.positive("row_values"),
                bits: try ngram.positive("bits"),
                groupSize: try ngram.positive("group_size"),
                ggmlType: nil,
                rowBytes: nil,
                rowsPerPage: nil,
                pageBytes: nil,
                imageTokenID: nil,
                headVocabularySizes: try ngram.integers("head_vocab_sizes").map { UInt64($0) },
                headOffsets: try ngram.integers("head_offsets").map { UInt64($0) },
                multipliers: multipliers,
                eos: try ngram.integer("eos"))
        }

        units = try root.strings("units")
        var census = [String: (tensors: Int, bytes: UInt64)]()
        for (family, value) in try root.object("census").raw {
            guard let entry = value as? [String: Any] else {
                throw Qwen4Error.artifact("census.\(family) is not an object")
            }
            let fields = Qwen4JSONFields(entry, path: "census.\(family).")
            let count = try fields.integer("tensors")
            guard count >= 0 else {
                throw Qwen4Error.artifact("census.\(family).tensors is negative")
            }
            census[family] = (count, try nonNegative(fields, "bytes"))
        }
        self.census = census
        containerBytes = try nonNegative(root, "container_bytes")

        var metadataFiles = [String: MetadataFile]()
        if root.raw["metadata_files"] != nil {
            for (name, value) in try root.object("metadata_files").raw {
                guard Self.isSafeRelativePath(name) else {
                    throw Qwen4Error.artifact(
                        "metadata_files.\(name): unsafe container-relative file path")
                }
                guard let entry = value as? [String: Any] else {
                    throw Qwen4Error.artifact("metadata_files.\(name) is not an object")
                }
                let fields = Qwen4JSONFields(entry, path: "metadata_files.\(name).")
                metadataFiles[name] = MetadataFile(
                    bytes: try nonNegative(fields, "bytes"),
                    sha256: try fields.string("sha256"))
            }
        }
        self.metadataFiles = metadataFiles

        var files = [String: File]()
        for (path, value) in try root.object("files").raw {
            guard Self.isSafeRelativePath(path) else {
                throw Qwen4Error.artifact("files.\(path): unsafe container-relative file path")
            }
            guard let entry = value as? [String: Any] else {
                throw Qwen4Error.artifact("files.\(path) is not an object")
            }
            let fields = Qwen4JSONFields(entry, path: "files.\(path).")
            let kind = try fields.string("kind")
            var tiles: TileFile?
            var bundle: BundleFile?
            var ggmlBundle: GGMLBundleFile?
            var engramRowPage: GGMLEngramRowPageFile?
            if kind == "tiles" {
                tiles = TileFile(
                    rows: try fields.positive("rows"), cols: try fields.positive("cols"),
                    tiles: try fields.positive("tiles"), bits: try fields.positive("bits"),
                    groupSize: try fields.positive("group_size"),
                    tileStride: try fields.positive("tile_stride"))
            } else if kind == "expert_bundle" {
                let rawProjs = try fields.object("projections")
                let firstOffset = try fields.positive("first_bundle_offset")
                if isGGUFVersion {
                    let bundleVersion = try fields.positive("format_version")
                    guard bundleVersion == Int(ExpertBundleContainer.ggmlVersion) else {
                        throw Qwen4Error.artifact(
                            "files.\(path).format_version is \(bundleVersion), expected \(ExpertBundleContainer.ggmlVersion)")
                    }
                    var projections = [String: GGMLBundleProjection]()
                    for name in ["gate", "up", "down"] {
                        let p = try rawProjs.object(name)
                        let ggmlType = try parseGGMLType(p)
                        let blockElems = try p.positive("block_elements")
                        let blockBytes = try p.positive("block_bytes")
                        guard blockElems == ggmlType.blockElements,
                            blockBytes == ggmlType.blockBytes
                        else {
                            throw Qwen4Error.artifact(
                                "files.\(path).projections.\(name): block geometry (\(blockElems), \(blockBytes)) "
                                    + "contradicts \(ggmlType.name)")
                        }
                        let offset = try p.integer("offset_in_bundle")
                        guard offset >= 0 else {
                            throw Qwen4Error.artifact(
                                "files.\(path).projections.\(name).offset_in_bundle is negative")
                        }
                        projections[name] = GGMLBundleProjection(
                            ggmlType: ggmlType,
                            rows: try p.positive("rows"),
                            cols: try p.positive("cols"),
                            offsetInBundle: offset,
                            payloadBytes: try p.positive("payload_bytes"))
                    }
                    ggmlBundle = GGMLBundleFile(
                        formatVersion: bundleVersion,
                        experts: try fields.positive("experts"),
                        bundlePayloadBytes: try fields.positive("bundle_payload_bytes"),
                        bundleStride: try fields.positive("bundle_stride"),
                        firstBundleOffset: UInt64(firstOffset),
                        projections: projections)
                } else {
                    var projections = [String: BundleProjection]()
                    for name in ["gate", "up", "down"] {
                        let p = try rawProjs.object(name)
                        let offset = try p.integer("offset_in_bundle")
                        guard offset >= 0 else {
                            throw Qwen4Error.artifact(
                                "files.\(path).projections.\(name).offset_in_bundle is negative")
                        }
                        let biasBytes = try p.integer("bias_bytes")
                        guard biasBytes >= 0 else {
                            throw Qwen4Error.artifact(
                                "files.\(path).projections.\(name).bias_bytes is negative")
                        }
                        projections[name] = BundleProjection(
                            rows: try p.positive("rows"), cols: try p.positive("cols"),
                            bits: try p.positive("bits"), groupSize: try p.positive("group_size"),
                            offsetInBundle: offset,
                            packedBytes: try p.positive("packed_bytes"),
                            scaleBytes: try p.positive("scale_bytes"),
                            biasBytes: biasBytes)
                    }
                    bundle = BundleFile(
                        experts: try fields.positive("experts"),
                        bundlePayloadBytes: try fields.positive("bundle_payload_bytes"),
                        bundleStride: try fields.positive("bundle_stride"),
                        firstBundleOffset: UInt64(firstOffset),
                        projections: projections)
                }
            } else if kind == "engram_rowpage" {
                guard isGGUFVersion else {
                    throw Qwen4Error.artifact(
                        "files.\(path): engram_rowpage is only valid in format_version 3")
                }
                let pageVersion = try fields.positive("format_version")
                guard pageVersion == Int(EngramRowPageContainer.ggmlVersion) else {
                    throw Qwen4Error.artifact(
                        "files.\(path).format_version is \(pageVersion), expected \(EngramRowPageContainer.ggmlVersion)")
                }
                let ggmlType = try parseGGMLType(fields)
                let blockElems = try fields.positive("block_elements")
                let blockBytes = try fields.positive("block_bytes")
                guard blockElems == ggmlType.blockElements, blockBytes == ggmlType.blockBytes else {
                    throw Qwen4Error.artifact(
                        "files.\(path): block geometry (\(blockElems), \(blockBytes)) contradicts \(ggmlType.name)")
                }
                let partIndex = try fields.integer("part_index")
                guard partIndex >= 0 else {
                    throw Qwen4Error.artifact("files.\(path).part_index is negative")
                }
                engramRowPage = GGMLEngramRowPageFile(
                    formatVersion: pageVersion,
                    ggmlType: ggmlType,
                    tableRows: try nonNegative(fields, "table_rows"),
                    rowBase: try nonNegative(fields, "row_base"),
                    partRows: try nonNegative(fields, "part_rows"),
                    rowValues: try fields.positive("row_values"),
                    rowBytes: try fields.positive("row_bytes"),
                    pageBytes: try fields.positive("page_bytes"),
                    rowsPerPage: try fields.positive("rows_per_page"),
                    pages: try nonNegative(fields, "pages"),
                    partIndex: partIndex)
            }
            files[path] = File(
                path: path, kind: kind, unit: try fields.string("unit"),
                bytes: UInt64(try fields.positive("bytes")),
                sha256: try fields.optionalString("sha256"), tiles: tiles, bundle: bundle,
                ggmlBundle: ggmlBundle, engramRowPage: engramRowPage)
        }
        self.files = files

        var tensors = [String: Tensor]()
        for (name, value) in try root.object("tensors").raw {
            guard let entry = value as? [String: Any] else {
                throw Qwen4Error.artifact("tensors.\(name) is not an object")
            }
            let fields = Qwen4JSONFields(entry, path: "tensors.\(name).")
            let where_ = try fields.object("placement")
            let kind = try where_.string("kind")
            let file = try where_.string("file")
            guard Self.isSafeRelativePath(file) else {
                throw Qwen4Error.artifact("\(name): unsafe placement file path '\(file)'")
            }
            guard files[file] != nil else {
                throw Qwen4Error.artifact("\(name) is placed in \(file), which the manifest does not list")
            }
            let placement: Placement
            switch kind {
            case "stream":
                let streamOffset = try nonNegative(where_, "offset")
                if isGGUFVersion, let topOffset = try fields.optionalInteger("offset") {
                    guard topOffset >= 0, UInt64(topOffset) == streamOffset else {
                        throw Qwen4Error.artifact(
                            "\(name): top-level offset \(topOffset) != placement.offset \(streamOffset)")
                    }
                }
                placement = .stream(file: file, offset: streamOffset)
            case "tiles":
                placement = .tiles(
                    file: file, offset: try nonNegative(where_, "offset"),
                    stride: try where_.positive("stride"), count: try where_.positive("count"))
            case "expert_bundle":
                placement = .expertBundle(
                    file: file, offset: try nonNegative(where_, "offset"),
                    stride: try where_.positive("stride"), count: try where_.positive("count"))
            case "rows":
                placement = .rows(
                    file: file, firstRow: try nonNegative(where_, "first_row"),
                    rows: try where_.positive("rows"), region: try where_.string("region"))
            case "engram_rowpage":
                placement = .engramRowPage(
                    file: file,
                    firstRow: try nonNegative(where_, "first_row"),
                    rows: try where_.positive("rows"),
                    rowBytes: try where_.positive("row_bytes"))
            default:
                throw Qwen4Error.artifact("\(name) has placement kind '\(kind)'")
            }

            if isGGUFVersion {
                let ggmlType = try parseGGMLType(fields)
                let ggmlDims = try fields.integers("ggml_dims")
                guard !ggmlDims.isEmpty, ggmlDims.allSatisfy({ $0 > 0 }) else {
                    throw Qwen4Error.artifact("\(name): ggml_dims \(ggmlDims) must be positive")
                }
                tensors[name] = Tensor(
                    name: name,
                    dtype: ggmlType.name,
                    shape: Array(ggmlDims.reversed()),
                    bytes: try fields.positive("bytes"),
                    family: try fields.string("family"),
                    unit: try fields.string("unit"),
                    placement: placement,
                    module: try fields.optionalString("module"),
                    part: try fields.optionalString("part"),
                    quantization: nil,
                    ggmlType: ggmlType,
                    ggmlDims: ggmlDims,
                    projection: try fields.optionalString("projection"),
                    sha256: try fields.string("sha256"))
            } else {
                var quantization: Qwen4Quantization?
                if entry["quant"] != nil {
                    let quant = try fields.object("quant")
                    let mode = try quant.optionalString("mode") ?? "affine"
                    guard mode == "affine" else {
                        throw Qwen4Error.artifact("\(name) is quantised in mode '\(mode)'")
                    }
                    quantization = try Qwen4Quantization(
                        bits: quant.integer("bits"), groupSize: quant.integer("group_size"))
                }
                tensors[name] = Tensor(
                    name: name, dtype: try fields.string("dtype"), shape: try fields.integers("shape"),
                    bytes: try fields.integer("bytes"), family: try fields.string("family"),
                    unit: try fields.string("unit"), placement: placement,
                    module: try fields.optionalString("module"), part: try fields.optionalString("part"),
                    quantization: quantization,
                    ggmlType: nil,
                    ggmlDims: nil,
                    projection: nil,
                    sha256: try fields.string("sha256"))
            }
        }
        self.tensors = tensors
    }

    // MARK: - Lookup

    public func tensor(_ name: String) throws -> Tensor {
        guard let tensor = tensors[name] else {
            throw Qwen4Error.artifact("the manifest has no tensor \(name)")
        }
        return tensor
    }

    /// The three tensors of an affine module, checked to agree.
    public func module(_ module: String) throws -> (weight: Tensor, scales: Tensor, biases: Tensor) {
        let weight = try tensor(module + ".weight")
        let scales = try tensor(module + ".scales")
        let biases = try tensor(module + ".biases")
        guard let quantization = weight.quantization, scales.quantization == quantization,
            biases.quantization == quantization, weight.dtype == "U32",
            scales.dtype == biases.dtype, scales.shape == biases.shape
        else {
            throw Qwen4Error.artifact(
                "\(module): the weight, scales and biases do not describe one affine module")
        }
        return (weight, scales, biases)
    }

    /// The first of `candidates` (module-relative names under `prefix`) the
    /// manifest holds. Names that differ between exporters are listed, not
    /// guessed: a container whose name is none of them is refused with the
    /// candidates in the message.
    public func firstTensor(prefix: String, _ candidates: [String]) throws -> Tensor {
        for candidate in candidates {
            if let tensor = tensors[prefix + candidate] { return tensor }
        }
        throw Qwen4Error.artifact(
            "the manifest has none of \(candidates.map { prefix + $0 })")
    }

    /// Every tensor of a unit placed in its deterministic stream.
    public func streamTensors(unit: String) -> [Tensor] {
        tensors.values.filter {
            if case .stream = $0.placement { return $0.unit == unit }
            return false
        }.sorted { $0.name < $1.name }
    }

    /// The tile file of one routed-expert projection (`gate`, `up`, `down`)
    /// or of the head (`head`).
    public func tileFile(unit: String, kind: String) throws -> File {
        let path = "\(unit)/\(unit)-\(kind).tile"
        guard let file = files[path], file.kind == "tiles", file.tiles != nil else {
            throw Qwen4Error.artifact("the manifest has no tile file \(path)")
        }
        return file
    }

    /// The co-located routed-expert bundle file (`EXPB` v2 affine) of `unit`,
    /// or `nil` when `unit` uses v1 tile files or v3 GGML bundles.
    public func bundleFile(unit: String) -> File? {
        let path = "\(unit)/\(unit)-experts.bundle"
        guard let file = files[path], file.kind == "expert_bundle", file.bundle != nil else {
            return nil
        }
        return file
    }

    /// The co-located `EXPB` v3 GGML routed-expert bundle file of `unit`, or
    /// `nil` when `unit` does not carry one.
    public func ggmlBundleFile(unit: String) -> File? {
        let path = "\(unit)/\(unit)-experts.expb"
        guard let file = files[path], file.kind == "expert_bundle", file.ggmlBundle != nil else {
            return nil
        }
        return file
    }

    /// Whether `unit` carries routed-expert weights in v3 GGML bundle, v2
    /// affine bundle, or v1 per-projection tile form.
    public func hasRoutedExpertFiles(unit: String) -> Bool {
        ggmlBundleFile(unit: unit) != nil || bundleFile(unit: unit) != nil
            || (try? tileFile(unit: unit, kind: "gate")) != nil
    }

    /// Projection geometry for `unit` and `kind` (`gate`, `up`, `down`) in a
    /// uniform `TileFile` shape regardless of whether the container uses v2
    /// co-located bundles or v1 separate tile files.
    public func expertProjectionTile(unit: String, kind: String) throws -> (
        path: String, tile: TileFile
    ) {
        if let file = bundleFile(unit: unit), let bundle = file.bundle,
            let projection = bundle.projections[kind]
        {
            return (
                file.path,
                TileFile(
                    rows: projection.rows,
                    cols: projection.cols,
                    tiles: bundle.experts,
                    bits: projection.bits,
                    groupSize: projection.groupSize,
                    tileStride: projection.payloadBytes)
            )
        }
        let file = try tileFile(unit: unit, kind: kind)
        return (file.path, file.tiles!)
    }

    /// The row-page file of the n-gram table (v1/v2 affine).
    public func rowPageFile() throws -> File {
        let pages = files.values.filter { $0.kind == "rowpage" }
        guard pages.count == 1, let file = pages.first else {
            throw Qwen4Error.artifact("the manifest lists \(pages.count) row-page files, not one")
        }
        return file
    }

    /// The `MNRNENG1` v3 GGML row-page file of the n-gram table.
    public func engramRowPageFile() throws -> File {
        let pages = files.values.filter { $0.kind == "engram_rowpage" && $0.engramRowPage != nil }
        guard pages.count == 1, let file = pages.first else {
            throw Qwen4Error.artifact(
                "the manifest lists \(pages.count) engram_rowpage files, not one")
        }
        return file
    }

    /// The deterministic stream file of `unit` (`<unit>/<unit>-deterministic.bin`).
    public func streamFile(unit: String) throws -> File {
        let path = "\(unit)/\(unit)-deterministic.bin"
        guard let file = files[path], file.kind == "stream" else {
            throw Qwen4Error.artifact("the manifest has no deterministic stream file \(path)")
        }
        return file
    }

    /// The v3 `Q6_K` output head stream file (`global00/global00-head.bin`).
    public func headStreamFile() throws -> File {
        let path = "global00/global00-head.bin"
        guard let file = files[path], file.kind == "stream" else {
            throw Qwen4Error.artifact("the manifest has no head stream file \(path)")
        }
        return file
    }

    // MARK: - Agreement with the configuration

    /// Refuse a manifest that does not describe the model `config` describes.
    ///
    /// The bit width and group size of every quantised tensor are read from
    /// the manifest, never derived (design section 1.1); this checks that the
    /// configuration's table names the same ones, so a container and a
    /// configuration from two different sources cannot be paired.
    public func validate(against config: Qwen4Config) throws {
        guard layout == config.layout else {
            throw Qwen4Error.artifact(
                "the manifest's layout is \(layout.rawValue), the configuration's \(config.layout.rawValue)")
        }
        for layer in 0..<config.numberOfLayers where !units.contains(Self.layerUnit(layer)) {
            throw Qwen4Error.artifact("the manifest has no unit \(Self.layerUnit(layer))")
        }
        for unit in ["global00", Self.pleUnit(config)] where !units.contains(unit) {
            throw Qwen4Error.artifact("the manifest has no unit \(unit)")
        }

        if isGGUF {
            guard behaviour.ggufBehaviour != nil else {
                throw Qwen4Error.artifact("v3 GGUF manifest is missing qwen4exp.cpp behaviour flags")
            }
            guard let storedMultipliers = ngram.multipliers else {
                throw Qwen4Error.artifact("v3 GGUF manifest is missing model.ngram.multipliers")
            }
            let geometry = try Qwen4NGramGeometry(
                config: config, explicitMultipliers: storedMultipliers)
            guard ngram.headVocabularySizes == geometry.headVocabularySizes,
                ngram.headOffsets == geometry.headOffsets, ngram.rows == geometry.rows,
                ngram.eos == config.eosTokenID, ngram.rowValues == config.ngramRowValues
            else {
                throw Qwen4Error.artifact(
                    "the manifest's n-gram geometry is not the one the configuration implies")
            }
            guard ngram.tableRows >= geometry.rows else {
                throw Qwen4Error.artifact(
                    "the n-gram table holds \(ngram.tableRows) rows; the hash addresses \(geometry.rows)")
            }
            let engramFile = try engramRowPageFile()
            guard let engramSpec = engramFile.engramRowPage,
                let ngramType = ngram.ggmlType,
                engramSpec.ggmlType == ngramType,
                engramSpec.tableRows == ngram.tableRows,
                engramSpec.rowValues == ngram.rowValues,
                engramSpec.rowBytes == ngram.rowBytes,
                engramSpec.pageBytes == ngram.pageBytes,
                engramSpec.rowsPerPage == ngram.rowsPerPage
            else {
                throw Qwen4Error.artifact(
                    "engram_rowpage file geometry disagrees with model.ngram metadata")
            }
            for layer in 0..<config.numberOfLayers {
                let unit = Self.layerUnit(layer)
                guard let bundle = ggmlBundleFile(unit: unit)?.ggmlBundle,
                    bundle.experts == config.routedExpertCount
                else {
                    throw Qwen4Error.artifact(
                        "\(unit) is missing an EXPB v3 bundle with \(config.routedExpertCount) experts")
                }
            }
            guard mtpUnits.count <= config.mtpLayerCount else {
                throw Qwen4Error.artifact(
                    "manifest declares \(mtpUnits.count) MTP units, config has \(config.mtpLayerCount)")
            }
            for unit in mtpUnits {
                guard let bundle = ggmlBundleFile(unit: unit)?.ggmlBundle,
                    bundle.experts == config.routedExpertCount
                else {
                    throw Qwen4Error.artifact(
                        "MTP unit \(unit) is missing an EXPB v3 bundle with \(config.routedExpertCount) experts")
                }
            }
        } else {
            for tensor in tensors.values {
                guard let module = tensor.module, let quantization = tensor.quantization else { continue }
                let stated = config.quantization.quantization(forModule: module)
                guard stated == quantization else {
                    throw Qwen4Error.artifact(
                        "\(tensor.name) is \(quantization) in the manifest and \(stated) in config.json")
                }
            }
            let geometry = try Qwen4NGramGeometry(config: config)
            guard ngram.headVocabularySizes == geometry.headVocabularySizes,
                ngram.headOffsets == geometry.headOffsets, ngram.rows == geometry.rows,
                ngram.eos == config.eosTokenID, ngram.rowValues == config.ngramRowValues
            else {
                throw Qwen4Error.artifact(
                    "the manifest's n-gram geometry is not the one the configuration implies")
            }
            if let stored = ngram.multipliers, stored != geometry.multipliers {
                throw Qwen4Error.artifact(
                    "the stored n-gram multipliers \(stored) are not the derived \(geometry.multipliers)")
            }
            guard ngram.tableRows >= geometry.rows else {
                throw Qwen4Error.artifact(
                    "the n-gram table holds \(ngram.tableRows) rows; the hash addresses \(geometry.rows)")
            }
        }
    }

    public static func layerUnit(_ layer: Int) -> String {
        "layer" + (layer < 10 ? "0" : "") + String(layer)
    }

    public static func pleUnit(_ config: Qwen4Config) -> String {
        "ple" + (config.pleLayerIndex < 10 ? "0" : "") + String(config.pleLayerIndex)
    }
}

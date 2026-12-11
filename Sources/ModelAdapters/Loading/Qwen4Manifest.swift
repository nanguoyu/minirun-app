import Foundation

/// The behaviours that differ between the two Qwen4 artifacts and are data in
/// the manifest, never a branch on an artifact's name (ADR 0026 decision 1).
///
/// Each is the property of the reference an artifact is gated against, as the
/// operator stages found them (design sections 3.5 and 13):
///
/// | field | A (mlx-vlm) | B (mlx-lm) |
/// | --- | --- | --- |
/// | `norm_weight_convention` | `offset_one` | `folded` |
/// | `hc_down_includes_inject` | false: a separate `block_inject_weight` | true: 260 rows, sliced |
/// | `router_arithmetic` | `softmax-then-top-k` | `top-k-then-softmax` |
/// | `qsa_tie_rule` | `higher` | `lower` |
///
/// B's merged inject is never converted into A's form or back (design
/// section 13, item 11): the runner computes each artifact the way its own
/// reference does.
public struct Qwen4ArtifactBehaviour: Sendable, Equatable {
    public let normConvention: Qwen4NormWeightConvention
    public let hyperConnectionDownIncludesInject: Bool
    public let routerArithmetic: Qwen4RouterArithmetic
    public let tieRule: Qwen4SparseAttentionTieRule

    public init(
        normConvention: Qwen4NormWeightConvention, hyperConnectionDownIncludesInject: Bool,
        routerArithmetic: Qwen4RouterArithmetic, tieRule: Qwen4SparseAttentionTieRule
    ) {
        self.normConvention = normConvention
        self.hyperConnectionDownIncludesInject = hyperConnectionDownIncludesInject
        self.routerArithmetic = routerArithmetic
        self.tieRule = tieRule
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
    public static let readableFormatVersions = [1, 2]

    /// Where a tensor's bytes are (design section 12, item 4).
    public enum Placement: Sendable, Equatable {
        /// One run at `offset` of a deterministic stream.
        case stream(file: String, offset: UInt64)
        /// Piece `i` of the tensor is at `offset + i * stride` of a tile file.
        case tiles(file: String, offset: UInt64, stride: Int, count: Int)
        /// Piece `i` of the tensor is at `offset + i * stride` of a co-located
        /// routed-expert bundle file (`EXPB`).
        case expertBundle(file: String, offset: UInt64, stride: Int, count: Int)
        /// Rows `firstRow ..< firstRow + rows` of the row pages, one region.
        case rows(file: String, firstRow: UInt64, rows: Int, region: String)

        public var file: String {
            switch self {
            case .stream(let file, _), .tiles(let file, _, _, _),
                .expertBundle(let file, _, _, _), .rows(let file, _, _, _):
                return file
            }
        }
    }

    public struct Tensor: Sendable {
        public let name: String
        /// `U32`, `BF16`, `F32` or `I64`, as the source header states it.
        public let dtype: String
        public let shape: [Int]
        public let bytes: Int
        /// The census family (`layer_dense`, `routed_expert`, `ngram`, ...).
        public let family: String
        public let unit: String
        public let placement: Placement
        /// The module and part (`weight`, `scales`, `biases`) of a quantised
        /// tensor, and its own quantisation; nil for a plain tensor.
        public let module: String?
        public let part: String?
        public let quantization: Qwen4Quantization?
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

    public struct File: Sendable {
        public let path: String
        /// `stream`, `tiles`, `expert_bundle` or `rowpage`.
        public let kind: String
        public let unit: String
        public let bytes: UInt64
        public let sha256: String?
        public let tiles: TileFile?
        public let bundle: BundleFile?
    }

    public struct NGram: Sendable, Equatable {
        public let rows: UInt64
        public let paddedRows: UInt64
        public let tableRows: UInt64
        public let rowValues: Int
        public let bits: Int
        public let groupSize: Int
        public let headVocabularySizes: [UInt64]
        public let headOffsets: [UInt64]
        /// A's stored `layer_multipliers`; nil for B, whose runner derives them.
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
    public let tensors: [String: Tensor]
    public let containerBytes: UInt64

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
            throw Qwen4Error.artifact("source layout '\(layoutName)' is neither mlx-vlm nor mlx-lm")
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
        behaviour = Qwen4ArtifactBehaviour(
            normConvention: convention,
            hyperConnectionDownIncludesInject: try model.bool("hc_down_includes_inject"),
            routerArithmetic: router, tieRule: tie)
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
            guard value >= 0 else { throw Qwen4Error.artifact("ngram.\(key) is negative") }
            return UInt64(value)
        }
        self.ngram = NGram(
            rows: try nonNegative(ngram, "rows"), paddedRows: try nonNegative(ngram, "padded_rows"),
            tableRows: try nonNegative(ngram, "table_rows"),
            rowValues: try ngram.positive("row_values"), bits: try ngram.positive("bits"),
            groupSize: try ngram.positive("group_size"),
            headVocabularySizes: try ngram.integers("head_vocab_sizes").map { UInt64($0) },
            headOffsets: try ngram.integers("head_offsets").map { UInt64($0) },
            multipliers: multipliers, eos: try ngram.integer("eos"))

        units = try root.strings("units")
        var census = [String: (tensors: Int, bytes: UInt64)]()
        for (family, value) in try root.object("census").raw {
            guard let entry = value as? [String: Any] else {
                throw Qwen4Error.artifact("census.\(family) is not an object")
            }
            let fields = Qwen4JSONFields(entry, path: "census.\(family).")
            census[family] = (try fields.integer("tensors"), UInt64(try fields.integer("bytes")))
        }
        self.census = census
        containerBytes = UInt64(try root.integer("container_bytes"))

        var files = [String: File]()
        for (path, value) in try root.object("files").raw {
            guard let entry = value as? [String: Any] else {
                throw Qwen4Error.artifact("files.\(path) is not an object")
            }
            let fields = Qwen4JSONFields(entry, path: "files.\(path).")
            let kind = try fields.string("kind")
            var tiles: TileFile?
            var bundle: BundleFile?
            if kind == "tiles" {
                tiles = TileFile(
                    rows: try fields.positive("rows"), cols: try fields.positive("cols"),
                    tiles: try fields.positive("tiles"), bits: try fields.positive("bits"),
                    groupSize: try fields.positive("group_size"),
                    tileStride: try fields.positive("tile_stride"))
            } else if kind == "expert_bundle" {
                let rawProjs = try fields.object("projections")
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
                let firstOffset = try fields.positive("first_bundle_offset")
                bundle = BundleFile(
                    experts: try fields.positive("experts"),
                    bundlePayloadBytes: try fields.positive("bundle_payload_bytes"),
                    bundleStride: try fields.positive("bundle_stride"),
                    firstBundleOffset: UInt64(firstOffset),
                    projections: projections)
            }
            files[path] = File(
                path: path, kind: kind, unit: try fields.string("unit"),
                bytes: UInt64(try fields.positive("bytes")),
                sha256: try fields.optionalString("sha256"), tiles: tiles, bundle: bundle)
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
            guard files[file] != nil else {
                throw Qwen4Error.artifact("\(name) is placed in \(file), which the manifest does not list")
            }
            let placement: Placement
            switch kind {
            case "stream":
                placement = .stream(file: file, offset: UInt64(try where_.integer("offset")))
            case "tiles":
                placement = .tiles(
                    file: file, offset: UInt64(try where_.integer("offset")),
                    stride: try where_.positive("stride"), count: try where_.positive("count"))
            case "expert_bundle":
                placement = .expertBundle(
                    file: file, offset: UInt64(try where_.integer("offset")),
                    stride: try where_.positive("stride"), count: try where_.positive("count"))
            case "rows":
                placement = .rows(
                    file: file, firstRow: UInt64(try where_.integer("first_row")),
                    rows: try where_.positive("rows"), region: try where_.string("region"))
            default:
                throw Qwen4Error.artifact("\(name) has placement kind '\(kind)'")
            }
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
                quantization: quantization, sha256: try fields.string("sha256"))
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

    /// The co-located routed-expert bundle file (`EXPB`) of `unit`, or `nil`
    /// when `unit` uses legacy v1 per-projection tile files.
    public func bundleFile(unit: String) -> File? {
        let path = "\(unit)/\(unit)-experts.bundle"
        guard let file = files[path], file.kind == "expert_bundle", file.bundle != nil else {
            return nil
        }
        return file
    }

    /// Whether `unit` carries routed-expert weights in either v2 bundle or v1
    /// per-projection tile form.
    public func hasRoutedExpertFiles(unit: String) -> Bool {
        bundleFile(unit: unit) != nil || (try? tileFile(unit: unit, kind: "gate")) != nil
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

    /// The row-page file of the n-gram table.
    public func rowPageFile() throws -> File {
        let pages = files.values.filter { $0.kind == "rowpage" }
        guard pages.count == 1, let file = pages.first else {
            throw Qwen4Error.artifact("the manifest lists \(pages.count) row-page files, not one")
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

    public static func layerUnit(_ layer: Int) -> String {
        "layer" + (layer < 10 ? "0" : "") + String(layer)
    }

    public static func pleUnit(_ config: Qwen4Config) -> String {
        "ple" + (config.pleLayerIndex < 10 ? "0" : "") + String(config.pleLayerIndex)
    }
}

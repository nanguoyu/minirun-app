import CoreFoundation
import Foundation
import StorageCore

/// `manifest.json` of a DeepSeek-V4.1 GSQ-RCO `format_version: 2`
/// (`layout: "gguf"`) container as emitted by
/// `Tools/gsq_rco/build_v41_gsq_artifact.py`.
///
/// Validates container-relative paths, 16 KiB stream alignment, overflow-safe
/// GGML dimension products, `EXPB` v3 projection tables, split `MNRNENG1` v3
/// Engram slices, census accounting, and exact agreement with
/// ``DeepSeekV41Config``. Zero MLX or Metal dependency.
public struct DeepSeekV41GGMLManifest: Sendable {
    public static let format = "v41_flash_layer_streams"
    public static let formatVersion = 2
    public static let layout = "gguf"
    public static let streamAlignment = 16_384

    // MARK: - Sub-records

    public struct SourceShard: Sendable, Equatable {
        public let path: String
        public let bytes: UInt64
        public let tensors: Int
        public let splitNo: Int?
        public let splitCount: Int?
        public let sha256: String?
    }

    public struct Source: Sendable, Equatable {
        public let repo: String?
        public let revision: String?
        public let architecture: String
        public let name: String
        public let basename: String
        public let quantizedBy: String
        public let fileType: Int
        public let quantizationVersion: Int
        public let totalShardBytes: UInt64
        public let totalTensors: Int
        public let totalTensorBytes: UInt64
        public let ggufShards: [SourceShard]
    }

    public struct CSA2Metadata: Sendable, Equatable {
        public let slidingWindow: Int
        public let compressRatios: [Int]
        public let compressRopeTheta: Float
        public let kvSourceLayers: [Int]
        public let indexSourceLayers: [Int]
        public let indexHeadCount: Int
        public let indexHeadDimension: Int
        public let indexTopK: Int
        public let candidateSourceLayer: Int
        public let candidateTopKBlocks: Int
        public let candidateBlockSize: Int
    }

    public struct EngramSlice: Sendable, Equatable {
        public let layer: Int
        public let unit: String
        public let file: String
        public let rowOffset: UInt64
        public let rowCount: UInt64
        public let byteOffset: UInt64
        public let byteLength: UInt64
        public let sha256: String
        public let multipliers: [Int64]
        public let headOffsetsLocal: [UInt64]
        public let headOffsetsGlobal: [UInt64]
        public let headVocabSizes: [UInt64]
    }

    public struct EngramMetadata: Sendable, Equatable {
        public let layers: [Int]
        public let ngramSize: Int
        public let headsPerNgram: Int
        public let headDim: Int
        public let padTokenID: Int
        public let compressedVocabSize: Int
        public let tokenMapFile: String?
        public let kvPackedLayout: String
        public let ggmlType: GGMLQuantType?
        public let rowBytes: Int?
        public let pageBytes: Int?
        public let rowsPerPage: Int?
        public let slices: [EngramSlice]
    }

    public struct ModelMetadata: Sendable, Equatable {
        public let architecture: String
        public let llamaCppModel: String
        public let llamaCppRef: String
        public let blockCount: Int
        public let hiddenSize: Int
        public let vocabSize: Int
        public let expertCount: Int
        public let expertUsedCount: Int
        public let expertSharedCount: Int
        public let expertGatingFuncID: Int
        public let expertGatingFunc: String
        public let expertWeightsNorm: Bool
        public let expertWeightsScale: Float
        public let routerAccPrecision: String
        public let expProbsBVLPresent: Bool
        public let swigluClampExp: Float
        public let swigluClampShexp: Float
        public let rmsNormEps: Float
        public let hcMult: Int
        public let hcSinkhornIters: Int
        public let hcEps: Float
        public let hcMixDim: Int
        public let outputGroups: Int
        public let outputLoraRank: Int
        public let csa2: CSA2Metadata
        public let engram: EngramMetadata
        public let mtpUnits: [String]
        public let dsparkSeparateGGUF: Bool
    }

    public struct MetadataFile: Sendable, Equatable {
        public let bytes: UInt64
        public let sha256: String
    }

    public struct CensusEntry: Sendable, Equatable {
        public let tensors: Int
        public let bytes: UInt64
    }

    public struct StreamFile: Sendable, Equatable {
        public let alignment: Int
        public let headerBytes: Int
        public let tensors: Int
        public let ggmlType: GGMLQuantType?
        public let ggmlDims: [Int]?
        public let tensorBytes: UInt64?
    }

    public struct BundleProjection: Sendable, Equatable {
        public let ggmlType: GGMLQuantType
        public let rows: Int
        public let cols: Int
        public let offsetInBundle: Int
        public let payloadBytes: Int
        public let sourceTensor: String

        public var blockElements: Int { ggmlType.blockElements }
        public var blockBytes: Int { ggmlType.blockBytes }
    }

    public struct ExpertBundleFile: Sendable, Equatable {
        public let formatVersion: Int
        public let featureFlags: UInt32
        public let headerBytes: Int
        public let firstBundleOffset: UInt64
        public let experts: Int
        public let bundlePayloadBytes: Int
        public let bundleStride: Int
        public let projections: [String: BundleProjection]
    }

    public struct EngramRowPageFile: Sendable, Equatable {
        public let layer: Int
        public let formatVersion: Int
        public let headerBytes: Int
        public let tableRows: UInt64
        public let rowBase: UInt64
        public let partRows: UInt64
        public let rowValues: Int
        public let ggmlType: GGMLQuantType
        public let rowBytes: Int
        public let pageBytes: Int
        public let rowsPerPage: Int
        public let padBytesPerPage: Int
        public let pages: UInt64
        public let partIndex: Int
        public let sourceTensor: String
        public let sourceRowOffset: UInt64
        public let sourceRowCount: UInt64
        public let sourceByteOffset: UInt64
        public let sourceByteLength: UInt64
        public let sourceSHA256: String
    }

    public struct File: Sendable, Equatable {
        public let path: String
        /// `"stream"`, `"expert_bundle"`, or `"engram_rowpage"`.
        public let kind: String
        public let unit: String
        public let bytes: UInt64
        public let sha256: String
        public let stream: StreamFile?
        public let expertBundle: ExpertBundleFile?
        public let engramRowPage: EngramRowPageFile?
    }

    public struct TensorEngramSlice: Sendable, Equatable {
        public let layer: Int
        public let unit: String
        public let file: String
        public let rowOffset: UInt64
        public let rowCount: UInt64
        public let byteOffset: UInt64
        public let byteLength: UInt64
        public let sha256: String
    }

    public enum Placement: Sendable, Equatable {
        case stream(file: String, offset: UInt64, paddedBytes: UInt64)
        case expertBundle(
            file: String, projection: String, experts: Int, perExpertBytes: Int, offsetInBundle: Int
        )
        case engramTable(slices: [TensorEngramSlice])

        public var file: String? {
            switch self {
            case .stream(let file, _, _), .expertBundle(let file, _, _, _, _):
                return file
            case .engramTable:
                return nil
            }
        }
    }

    public struct Tensor: Sendable, Equatable {
        public let name: String
        /// `"layer_dense"`, `"global_norm"`, `"embedding"`, `"head"`,
        /// `"routed_expert"`, or `"engram_table"`.
        public let kind: String
        public let unit: String?
        public let ggmlType: GGMLQuantType
        /// Upstream GGML dimensions `[ne0, ne1, ...]` (`ne0` = innermost / cols).
        public let ggmlDims: [Int]
        /// Row-major shape (`ggmlDims.reversed()`).
        public let shape: [Int]
        public let bytes: UInt64
        public let placement: Placement
        public let sha256: String
    }

    // MARK: - Stored properties

    public let containerFormatVersion: Int
    public let containerLayout: String
    public let source: Source
    public let model: ModelMetadata
    public let units: [String]
    public let census: [String: CensusEntry]
    public let files: [String: File]
    public let metadataFiles: [String: MetadataFile]
    public let tensors: [String: Tensor]
    public let containerBytes: UInt64

    // MARK: - Path & Geometry Safety Helpers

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

    /// Overflow-checked row product `product(ggmlDims[1...])` (returns `1` for 1-D tensors).
    public static func checkedRowCount(ggmlDims: [Int], tensorName: String) throws -> Int {
        guard !ggmlDims.isEmpty else {
            throw DeepSeekV41Error.artifact("\(tensorName) has empty ggml_dims")
        }
        guard ggmlDims[0] > 0 else {
            throw DeepSeekV41Error.artifact("\(tensorName) has non-positive dim0 \(ggmlDims[0])")
        }
        var rows = 1
        for dim in ggmlDims.dropFirst() {
            guard dim > 0 else {
                throw DeepSeekV41Error.artifact("\(tensorName) has non-positive dim \(dim)")
            }
            let (next, overflow) = rows.multipliedReportingOverflow(by: dim)
            guard !overflow else {
                throw DeepSeekV41Error.artifact(
                    "\(tensorName) ggml_dims \(ggmlDims) row count overflows Int")
            }
            rows = next
        }
        return rows
    }

    /// Overflow-checked total GGML payload bytes for `ggmlDims` (`[cols, ...rows...]`).
    public static func checkedMatrixBytes(
        type: GGMLQuantType, ggmlDims: [Int], tensorName: String
    ) throws -> UInt64 {
        let rows = try checkedRowCount(ggmlDims: ggmlDims, tensorName: tensorName)
        let cols = ggmlDims[0]
        let rowBytes: Int
        do {
            rowBytes = try type.rowBytes(cols: cols)
        } catch {
            throw DeepSeekV41Error.artifact(
                "\(tensorName) has invalid GGML geometry \(type.name) \(ggmlDims): \(error)")
        }
        let (total, overflow) = UInt64(rows).multipliedReportingOverflow(by: UInt64(rowBytes))
        guard !overflow else {
            throw DeepSeekV41Error.artifact(
                "\(tensorName) byte size overflows UInt64 for \(type.name) \(ggmlDims)")
        }
        return total
    }

    public static func layerUnit(_ layer: Int) -> String {
        "layer" + (layer < 10 ? "0" : "") + String(layer)
    }

    public static func engramUnit(_ layer: Int) -> String {
        "engram" + (layer < 10 ? "0" : "") + String(layer)
    }

    // MARK: - Init

    public init(url: URL) throws {
        try self.init(json: Data(contentsOf: url))
    }

    public init(json: Data) throws {
        let root: JSONFields
        do {
            guard let object = try JSONSerialization.jsonObject(with: json) as? [String: Any] else {
                throw DeepSeekV41Error.artifact("manifest.json is not a JSON object")
            }
            root = JSONFields(object, path: "manifest.")
        } catch let error as DeepSeekV41Error {
            throw error
        } catch {
            throw DeepSeekV41Error.artifact("manifest.json could not be decoded: \(error)")
        }
        try self.init(root)
    }

    private init(_ root: JSONFields) throws {
        let fmt = try root.string("format")
        let version = try root.integer("format_version")
        let layoutName = try root.string("layout")
        guard fmt == Self.format, version == Self.formatVersion, layoutName == Self.layout else {
            throw DeepSeekV41Error.artifact(
                "format \(fmt) v\(version) layout '\(layoutName)' is not \(Self.format) v\(Self.formatVersion) layout '\(Self.layout)'")
        }
        self.containerFormatVersion = version
        self.containerLayout = layoutName

        // Validate declared container format invariants.
        let formats = try root.object("formats")
        let streamAlignment = try formats.positive("stream_alignment")
        guard streamAlignment == Self.streamAlignment else {
            throw DeepSeekV41Error.artifact(
                "formats.stream_alignment is \(streamAlignment), expected \(Self.streamAlignment)")
        }
        let expbFmt = try formats.object("expert_bundle")
        guard try expbFmt.string("magic") == ExpertBundleContainer.magic,
            try expbFmt.positive("version") == Int(ExpertBundleContainer.ggmlVersion),
            try expbFmt.positive("fixed_header_bytes") == ExpertBundleContainer.fixedHeaderBytes,
            try expbFmt.positive("region_alignment") == ExpertBundleContainer.regionAlignment
        else {
            throw DeepSeekV41Error.artifact("formats.expert_bundle does not match EXPB v3 specification")
        }
        let engFmt = try formats.object("engram_rowpage")
        guard try engFmt.string("magic") == EngramRowPageContainer.magic,
            try engFmt.positive("version") == Int(EngramRowPageContainer.ggmlVersion),
            try engFmt.positive("header_bytes") == EngramRowPageContainer.headerBytes,
            try engFmt.positive("page_bytes") == EngramRowPageContainer.defaultPageBytes,
            try engFmt.positive("weight_dtype") == Int(EngramRowPageContainer.ggmlWeightDType)
        else {
            throw DeepSeekV41Error.artifact("formats.engram_rowpage does not match MNRNENG1 v3 specification")
        }

        // Source block.
        let srcObj = try root.object("source")
        let rawShards = try srcObj.objectArray("gguf_shards")
        var shards = [SourceShard]()
        shards.reserveCapacity(rawShards.count)
        for shardObj in rawShards {
            shards.append(
                SourceShard(
                    path: try shardObj.string("path"),
                    bytes: try shardObj.nonNegativeUInt64("bytes"),
                    tensors: try shardObj.nonNegativeInt("tensors"),
                    splitNo: try shardObj.optionalInteger("split_no"),
                    splitCount: try shardObj.optionalInteger("split_count"),
                    sha256: try shardObj.optionalString("sha256")))
        }
        self.source = Source(
            repo: try srcObj.optionalString("repo"),
            revision: try srcObj.optionalString("revision"),
            architecture: try srcObj.string("architecture"),
            name: try srcObj.string("name"),
            basename: try srcObj.string("basename"),
            quantizedBy: try srcObj.string("quantized_by"),
            fileType: try srcObj.nonNegativeInt("file_type"),
            quantizationVersion: try srcObj.positive("quantization_version"),
            totalShardBytes: try srcObj.nonNegativeUInt64("total_shard_bytes"),
            totalTensors: try srcObj.positive("total_tensors"),
            totalTensorBytes: try srcObj.nonNegativeUInt64("total_tensor_bytes"),
            ggufShards: shards)

        func parseGGMLType(_ fields: JSONFields) throws -> GGMLQuantType {
            let typeName = try fields.string("ggml_type")
            let typeID = try fields.integer("ggml_type_id")
            guard let byName = GGMLQuantType(name: typeName) else {
                throw DeepSeekV41Error.artifact("\(fields.path)ggml_type '\(typeName)' is unknown")
            }
            guard let rawID = UInt32(exactly: typeID), let byID = GGMLQuantType(rawValue: rawID),
                byName == byID
            else {
                throw DeepSeekV41Error.artifact(
                    "\(fields.path)ggml_type '\(typeName)' contradicts ggml_type_id \(typeID)")
            }
            return byName
        }

        // Metadata files.
        var metadataFiles = [String: MetadataFile]()
        for (name, value) in try root.object("metadata_files").raw {
            guard Self.isSafeRelativePath(name) else {
                throw DeepSeekV41Error.artifact(
                    "metadata_files.\(name): unsafe container-relative file path")
            }
            guard let entry = value as? [String: Any] else {
                throw DeepSeekV41Error.artifact("metadata_files.\(name) is not an object")
            }
            let fields = JSONFields(entry, path: "metadata_files.\(name).")
            metadataFiles[name] = MetadataFile(
                bytes: try fields.nonNegativeUInt64("bytes"),
                sha256: try fields.string("sha256"))
        }
        for requiredMeta in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
            guard metadataFiles[requiredMeta] != nil else {
                throw DeepSeekV41Error.artifact(
                    "metadata_files is missing required entry '\(requiredMeta)'")
            }
        }
        self.metadataFiles = metadataFiles

        // Units.
        let units = try root.strings("units")
        guard !units.isEmpty else {
            throw DeepSeekV41Error.artifact("manifest.units is empty")
        }
        self.units = units

        // Payload files.
        var files = [String: File]()
        for (path, value) in try root.object("files").raw {
            guard Self.isSafeRelativePath(path) else {
                throw DeepSeekV41Error.artifact("files.\(path): unsafe container-relative file path")
            }
            guard let entry = value as? [String: Any] else {
                throw DeepSeekV41Error.artifact("files.\(path) is not an object")
            }
            let fields = JSONFields(entry, path: "files.\(path).")
            let kind = try fields.string("kind")
            let unit = try fields.string("unit")
            let fileBytes = try fields.positiveUInt64("bytes")
            let sha256 = try fields.string("sha256")

            var streamFile: StreamFile?
            var expertBundle: ExpertBundleFile?
            var engramRowPage: EngramRowPageFile?

            switch kind {
            case "stream":
                let alignment = try fields.positive("alignment")
                let headerBytes = try fields.nonNegativeInt("header_bytes")
                let tensorCount = try fields.positive("tensors")
                guard alignment == Self.streamAlignment else {
                    throw DeepSeekV41Error.artifact(
                        "files.\(path).alignment is \(alignment), expected \(Self.streamAlignment)")
                }
                guard headerBytes == 0 else {
                    throw DeepSeekV41Error.artifact(
                        "files.\(path).header_bytes is \(headerBytes), expected 0")
                }
                guard fileBytes % UInt64(alignment) == 0 else {
                    throw DeepSeekV41Error.artifact(
                        "files.\(path) length \(fileBytes) B is not a multiple of \(alignment) B")
                }
                var singleType: GGMLQuantType?
                var singleDims: [Int]?
                var singleTensorBytes: UInt64?
                if fields.raw["ggml_type"] != nil {
                    let parsedType = try parseGGMLType(fields)
                    let parsedDims = try fields.integers("ggml_dims")
                    let expected = try Self.checkedMatrixBytes(
                        type: parsedType, ggmlDims: parsedDims, tensorName: path)
                    let declared = try fields.positiveUInt64("tensor_bytes")
                    guard declared == expected, declared <= fileBytes else {
                        throw DeepSeekV41Error.artifact(
                            "files.\(path).tensor_bytes \(declared) disagrees with geometry \(expected) or file bytes \(fileBytes)")
                    }
                    singleType = parsedType
                    singleDims = parsedDims
                    singleTensorBytes = declared
                }
                streamFile = StreamFile(
                    alignment: alignment,
                    headerBytes: headerBytes,
                    tensors: tensorCount,
                    ggmlType: singleType,
                    ggmlDims: singleDims,
                    tensorBytes: singleTensorBytes)

            case "expert_bundle":
                let bundleVersion = try fields.positive("format_version")
                guard bundleVersion == Int(ExpertBundleContainer.ggmlVersion) else {
                    throw DeepSeekV41Error.artifact(
                        "files.\(path).format_version is \(bundleVersion), expected \(ExpertBundleContainer.ggmlVersion)")
                }
                let rawFlags = try fields.nonNegativeUInt64("feature_flags")
                guard let flags = UInt32(exactly: rawFlags) else {
                    throw DeepSeekV41Error.artifact("files.\(path).feature_flags overflows UInt32")
                }
                let headerBytes = try fields.positive("header_bytes")
                let firstBundleOffset = try fields.positiveUInt64("first_bundle_offset")
                let experts = try fields.positive("experts")
                let bundlePayloadBytes = try fields.positive("bundle_payload_bytes")
                let bundleStride = try fields.positive("bundle_stride")
                guard UInt64(headerBytes) == firstBundleOffset,
                    firstBundleOffset % UInt64(ExpertBundleContainer.regionAlignment) == 0,
                    bundleStride % ExpertBundleContainer.regionAlignment == 0,
                    bundlePayloadBytes <= bundleStride
                else {
                    throw DeepSeekV41Error.artifact(
                        "files.\(path) EXPB v3 header/stride alignment is invalid")
                }
                let (expertsPayload, mulOverflow) = UInt64(experts).multipliedReportingOverflow(
                    by: UInt64(bundleStride))
                let (expectedTotal, addOverflow) = firstBundleOffset.addingReportingOverflow(
                    expertsPayload)
                guard !mulOverflow, !addOverflow, expectedTotal == fileBytes else {
                    throw DeepSeekV41Error.artifact(
                        "files.\(path) size \(fileBytes) B does not match EXPB v3 layout (\(expectedTotal) B)")
                }

                let rawProjs = try fields.object("projections")
                var projections = [String: BundleProjection]()
                for projName in ["gate", "up", "down"] {
                    let p = try rawProjs.object(projName)
                    let qtype = try parseGGMLType(p)
                    let blockElems = try p.positive("block_elements")
                    let blockBytes = try p.positive("block_bytes")
                    guard blockElems == qtype.blockElements, blockBytes == qtype.blockBytes else {
                        throw DeepSeekV41Error.artifact(
                            "files.\(path).projections.\(projName) block geometry disagrees with \(qtype.name)")
                    }
                    let rows = try p.positive("rows")
                    let cols = try p.positive("cols")
                    let offsetInBundle = try p.nonNegativeInt("offset_in_bundle")
                    let payloadBytes = try p.positive("payload_bytes")
                    let sourceTensor = try p.string("source_tensor")
                    let expectedProjBytes = try Self.checkedMatrixBytes(
                        type: qtype, ggmlDims: [cols, rows],
                        tensorName: "\(path).\(projName)")
                    guard UInt64(payloadBytes) == expectedProjBytes else {
                        throw DeepSeekV41Error.artifact(
                            "files.\(path).projections.\(projName).payload_bytes \(payloadBytes) != expected \(expectedProjBytes)")
                    }
                    let (projEnd, pEndOverflow) = offsetInBundle.addingReportingOverflow(payloadBytes)
                    guard !pEndOverflow, projEnd <= bundlePayloadBytes else {
                        throw DeepSeekV41Error.artifact(
                            "files.\(path).projections.\(projName) exceeds bundle_payload_bytes \(bundlePayloadBytes)")
                    }
                    projections[projName] = BundleProjection(
                        ggmlType: qtype,
                        rows: rows,
                        cols: cols,
                        offsetInBundle: offsetInBundle,
                        payloadBytes: payloadBytes,
                        sourceTensor: sourceTensor)
                }
                expertBundle = ExpertBundleFile(
                    formatVersion: bundleVersion,
                    featureFlags: flags,
                    headerBytes: headerBytes,
                    firstBundleOffset: firstBundleOffset,
                    experts: experts,
                    bundlePayloadBytes: bundlePayloadBytes,
                    bundleStride: bundleStride,
                    projections: projections)

            case "engram_rowpage":
                let layer = try fields.nonNegativeInt("layer")
                let pageVersion = try fields.positive("format_version")
                guard pageVersion == Int(EngramRowPageContainer.ggmlVersion) else {
                    throw DeepSeekV41Error.artifact(
                        "files.\(path).format_version is \(pageVersion), expected \(EngramRowPageContainer.ggmlVersion)")
                }
                let headerBytes = try fields.positive("header_bytes")
                guard headerBytes == EngramRowPageContainer.headerBytes else {
                    throw DeepSeekV41Error.artifact(
                        "files.\(path).header_bytes is \(headerBytes), expected \(EngramRowPageContainer.headerBytes)")
                }
                let qtype = try parseGGMLType(fields)
                guard EngramRowPageContainer.supportedGGMLTypes.contains(qtype) else {
                    throw DeepSeekV41Error.artifact(
                        "files.\(path) ggml_type \(qtype.name) is not supported in MNRNENG1 v3")
                }
                let blockElems = try fields.positive("block_elements")
                let blockBytes = try fields.positive("block_bytes")
                guard blockElems == qtype.blockElements, blockBytes == qtype.blockBytes else {
                    throw DeepSeekV41Error.artifact(
                        "files.\(path) block geometry disagrees with \(qtype.name)")
                }
                let tableRows = try fields.positiveUInt64("table_rows")
                let rowBase = try fields.nonNegativeUInt64("row_base")
                let partRows = try fields.positiveUInt64("part_rows")
                let (partEnd, partEndOverflow) = rowBase.addingReportingOverflow(partRows)
                guard !partEndOverflow, partEnd <= tableRows else {
                    throw DeepSeekV41Error.artifact(
                        "files.\(path) part rows [\(rowBase) ..< \(rowBase)+\(partRows)] exceed table_rows \(tableRows)")
                }
                let rowValues = try fields.positive("row_values")
                let rowBytes = try fields.positive("row_bytes")
                let expectedRowBytes: Int
                do {
                    expectedRowBytes = try qtype.rowBytes(cols: rowValues)
                } catch {
                    throw DeepSeekV41Error.artifact("files.\(path): \(error)")
                }
                guard rowBytes == expectedRowBytes else {
                    throw DeepSeekV41Error.artifact(
                        "files.\(path).row_bytes \(rowBytes) != expected \(expectedRowBytes)")
                }
                let pageBytes = try fields.positive("page_bytes")
                guard pageBytes % 4096 == 0, headerBytes % pageBytes == 0, rowBytes <= pageBytes else {
                    throw DeepSeekV41Error.artifact("files.\(path).page_bytes \(pageBytes) is invalid")
                }
                let rowsPerPage = try fields.positive("rows_per_page")
                let padBytesPerPage = try fields.nonNegativeInt("pad_bytes_per_page")
                guard rowsPerPage == pageBytes / rowBytes,
                    padBytesPerPage == pageBytes - rowsPerPage * rowBytes
                else {
                    throw DeepSeekV41Error.artifact(
                        "files.\(path) rows_per_page/pad_bytes_per_page disagree with page geometry")
                }
                let pages = try fields.positiveUInt64("pages")
                let rpp = UInt64(rowsPerPage)
                let expectedPages = (partRows / rpp) + (partRows % rpp == 0 ? 0 : 1)
                guard pages == expectedPages else {
                    throw DeepSeekV41Error.artifact(
                        "files.\(path).pages \(pages) != expected \(expectedPages)")
                }
                let (payloadBytes, pMulOverflow) = pages.multipliedReportingOverflow(
                    by: UInt64(pageBytes))
                let (expectedFileBytes, fAddOverflow) = UInt64(headerBytes).addingReportingOverflow(
                    payloadBytes)
                guard !pMulOverflow, !fAddOverflow, expectedFileBytes == fileBytes else {
                    throw DeepSeekV41Error.artifact(
                        "files.\(path) bytes \(fileBytes) != expected \(expectedFileBytes)")
                }
                let partIndex = try fields.nonNegativeInt("part_index")
                let sourceTensor = try fields.string("source_tensor")
                let sourceRowOffset = try fields.nonNegativeUInt64("source_row_offset")
                let sourceRowCount = try fields.positiveUInt64("source_row_count")
                let sourceByteOffset = try fields.nonNegativeUInt64("source_byte_offset")
                let sourceByteLength = try fields.positiveUInt64("source_byte_length")
                let sourceSHA256 = try fields.string("source_sha256")
                let (expByteOff, boOverflow) = sourceRowOffset.multipliedReportingOverflow(
                    by: UInt64(rowBytes))
                let (expByteLen, blOverflow) = sourceRowCount.multipliedReportingOverflow(
                    by: UInt64(rowBytes))
                guard sourceRowCount == partRows,
                    !boOverflow, sourceByteOffset == expByteOff,
                    !blOverflow, sourceByteLength == expByteLen
                else {
                    throw DeepSeekV41Error.artifact(
                        "files.\(path) source byte range disagrees with row geometry")
                }
                engramRowPage = EngramRowPageFile(
                    layer: layer,
                    formatVersion: pageVersion,
                    headerBytes: headerBytes,
                    tableRows: tableRows,
                    rowBase: rowBase,
                    partRows: partRows,
                    rowValues: rowValues,
                    ggmlType: qtype,
                    rowBytes: rowBytes,
                    pageBytes: pageBytes,
                    rowsPerPage: rowsPerPage,
                    padBytesPerPage: padBytesPerPage,
                    pages: pages,
                    partIndex: partIndex,
                    sourceTensor: sourceTensor,
                    sourceRowOffset: sourceRowOffset,
                    sourceRowCount: sourceRowCount,
                    sourceByteOffset: sourceByteOffset,
                    sourceByteLength: sourceByteLength,
                    sourceSHA256: sourceSHA256)

            default:
                throw DeepSeekV41Error.artifact("files.\(path) has unknown kind '\(kind)'")
            }

            files[path] = File(
                path: path,
                kind: kind,
                unit: unit,
                bytes: fileBytes,
                sha256: sha256,
                stream: streamFile,
                expertBundle: expertBundle,
                engramRowPage: engramRowPage)
        }
        self.files = files

        // Model metadata (CSA2, HC, MoE, Engram).
        let modelObj = try root.object("model")
        let attnGrouped = try modelObj.object("attn_output_a_grouped")
        let csa2Obj = try modelObj.object("csa2")
        let csa2 = CSA2Metadata(
            slidingWindow: try csa2Obj.positive("sliding_window"),
            compressRatios: try csa2Obj.integers("compress_ratios"),
            compressRopeTheta: try csa2Obj.float("compress_rope_theta"),
            kvSourceLayers: try csa2Obj.integers("kv_source_layers"),
            indexSourceLayers: try csa2Obj.integers("index_source_layers"),
            indexHeadCount: try csa2Obj.positive("index_head_count"),
            indexHeadDimension: try csa2Obj.positive("index_head_dim"),
            indexTopK: try csa2Obj.positive("index_top_k"),
            candidateSourceLayer: try csa2Obj.nonNegativeInt("candidate_source_layer"),
            candidateTopKBlocks: try csa2Obj.positive("candidate_top_k_blocks"),
            candidateBlockSize: try csa2Obj.positive("candidate_block_size"))

        let engObj = try modelObj.object("engram")
        let engLayers = try engObj.integers("layers")
        let tokenMapFile = try engObj.optionalString("token_map_file")
        if let tokenMapFile {
            guard Self.isSafeRelativePath(tokenMapFile) else {
                throw DeepSeekV41Error.artifact(
                    "model.engram.token_map_file '\(tokenMapFile)' is not a safe relative path")
            }
        }
        let rawEngSlices = try engObj.objectArray("slices")
        var engSlices = [EngramSlice]()
        engSlices.reserveCapacity(rawEngSlices.count)
        for slObj in rawEngSlices {
            let slFile = try slObj.string("file")
            guard Self.isSafeRelativePath(slFile) else {
                throw DeepSeekV41Error.artifact(
                    "model.engram.slices file '\(slFile)' is not a safe relative path")
            }
            guard files[slFile]?.engramRowPage != nil else {
                throw DeepSeekV41Error.artifact(
                    "model.engram.slices references '\(slFile)' which is not an engram_rowpage file")
            }
            engSlices.append(
                EngramSlice(
                    layer: try slObj.nonNegativeInt("layer"),
                    unit: try slObj.string("unit"),
                    file: slFile,
                    rowOffset: try slObj.nonNegativeUInt64("row_offset"),
                    rowCount: try slObj.positiveUInt64("row_count"),
                    byteOffset: try slObj.nonNegativeUInt64("byte_offset"),
                    byteLength: try slObj.positiveUInt64("byte_length"),
                    sha256: try slObj.string("sha256"),
                    multipliers: try slObj.int64Array("multipliers"),
                    headOffsetsLocal: try slObj.uint64Array("head_offsets_local"),
                    headOffsetsGlobal: try slObj.uint64Array("head_offsets_global"),
                    headVocabSizes: try slObj.uint64Array("head_vocab_sizes")))
        }
        let engType: GGMLQuantType? =
            engObj.raw["ggml_type"] != nil ? try parseGGMLType(engObj) : nil
        let engramMeta = EngramMetadata(
            layers: engLayers,
            ngramSize: try engObj.positive("ngram_size"),
            headsPerNgram: try engObj.positive("heads_per_ngram"),
            headDim: try engObj.positive("head_dim"),
            padTokenID: try engObj.nonNegativeInt("pad_token_id"),
            compressedVocabSize: try engObj.nonNegativeInt("compressed_vocab_size"),
            tokenMapFile: tokenMapFile,
            kvPackedLayout: try engObj.string("kv_packed_layout"),
            ggmlType: engType,
            rowBytes: try engObj.optionalPositive("row_bytes"),
            pageBytes: try engObj.optionalPositive("page_bytes"),
            rowsPerPage: try engObj.optionalPositive("rows_per_page"),
            slices: engSlices)

        self.model = ModelMetadata(
            architecture: try modelObj.string("architecture"),
            llamaCppModel: try modelObj.string("llama_cpp_model"),
            llamaCppRef: try modelObj.string("llama_cpp_ref"),
            blockCount: try modelObj.positive("block_count"),
            hiddenSize: try modelObj.positive("hidden_size"),
            vocabSize: try modelObj.positive("vocab_size"),
            expertCount: try modelObj.positive("expert_count"),
            expertUsedCount: try modelObj.positive("expert_used_count"),
            expertSharedCount: try modelObj.positive("expert_shared_count"),
            expertGatingFuncID: try modelObj.nonNegativeInt("expert_gating_func_id"),
            expertGatingFunc: try modelObj.string("expert_gating_func"),
            expertWeightsNorm: try modelObj.bool("expert_weights_norm"),
            expertWeightsScale: try modelObj.float("expert_weights_scale"),
            routerAccPrecision: try modelObj.string("router_acc_precision"),
            expProbsBVLPresent: try modelObj.bool("exp_probs_b_vl_present"),
            swigluClampExp: try modelObj.float("swiglu_clamp_exp"),
            swigluClampShexp: try modelObj.float("swiglu_clamp_shexp"),
            rmsNormEps: try modelObj.float("rms_norm_eps"),
            hcMult: try modelObj.positive("hc_mult"),
            hcSinkhornIters: try modelObj.positive("hc_sinkhorn_iters"),
            hcEps: try modelObj.float("hc_eps"),
            hcMixDim: try modelObj.positive("hc_mix_dim"),
            outputGroups: try attnGrouped.positive("o_groups"),
            outputLoraRank: try attnGrouped.positive("o_lora_rank"),
            csa2: csa2,
            engram: engramMeta,
            mtpUnits: try modelObj.strings("mtp_units"),
            dsparkSeparateGGUF: try modelObj.bool("dspark_separate_gguf"))

        // Tensors.
        var tensors = [String: Tensor]()
        var actualCensus = [String: (tensors: Int, bytes: UInt64)]()
        var actualTotalBytes: UInt64 = 0
        var streamRangesByFile = [String: [(name: String, start: UInt64, end: UInt64)]]()

        for (name, value) in try root.object("tensors").raw {
            guard let entry = value as? [String: Any] else {
                throw DeepSeekV41Error.artifact("tensors.\(name) is not an object")
            }
            let fields = JSONFields(entry, path: "tensors.\(name).")
            let kind = try fields.string("kind")
            let ggmlType = try parseGGMLType(fields)
            let ggmlDims = try fields.integers("ggml_dims")
            let expectedBytes = try Self.checkedMatrixBytes(
                type: ggmlType, ggmlDims: ggmlDims, tensorName: name)
            let declaredBytes = try fields.positiveUInt64("bytes")
            guard declaredBytes == expectedBytes else {
                throw DeepSeekV41Error.artifact(
                    "\(name) declares \(declaredBytes) B, expected \(expectedBytes) B for \(ggmlType.name) \(ggmlDims)")
            }
            let sha256 = try fields.string("sha256")
            let unit: String?
            let placement: Placement

            switch kind {
            case "layer_dense", "global_norm", "embedding", "head":
                let filePath = try fields.string("file")
                guard Self.isSafeRelativePath(filePath) else {
                    throw DeepSeekV41Error.artifact("\(name): unsafe file path '\(filePath)'")
                }
                guard let file = files[filePath], file.kind == "stream", let stream = file.stream else {
                    throw DeepSeekV41Error.artifact(
                        "\(name) references '\(filePath)' which is not a declared stream file")
                }
                unit = try fields.string("unit")
                let offset = try fields.nonNegativeUInt64("offset")
                let paddedBytes = try fields.positiveUInt64("padded_bytes")
                guard offset % UInt64(stream.alignment) == 0,
                    paddedBytes % UInt64(stream.alignment) == 0,
                    paddedBytes >= declaredBytes
                else {
                    throw DeepSeekV41Error.artifact(
                        "\(name) offset \(offset) / padded_bytes \(paddedBytes) violates \(stream.alignment)-byte stream alignment")
                }
                let (end, endOverflow) = offset.addingReportingOverflow(declaredBytes)
                let (padEnd, padEndOverflow) = offset.addingReportingOverflow(paddedBytes)
                guard !endOverflow, !padEndOverflow, end <= file.bytes, padEnd <= file.bytes else {
                    throw DeepSeekV41Error.artifact(
                        "\(name) [\(offset) ..< \(offset)+\(paddedBytes)] exceeds \(filePath) (\(file.bytes) B)")
                }
                streamRangesByFile[filePath, default: []].append(
                    (name: name, start: offset, end: padEnd))
                placement = .stream(file: filePath, offset: offset, paddedBytes: paddedBytes)

            case "routed_expert":
                let filePath = try fields.string("file")
                guard Self.isSafeRelativePath(filePath) else {
                    throw DeepSeekV41Error.artifact("\(name): unsafe file path '\(filePath)'")
                }
                guard let file = files[filePath], let bundle = file.expertBundle else {
                    throw DeepSeekV41Error.artifact(
                        "\(name) references '\(filePath)' which is not a declared expert_bundle file")
                }
                unit = try fields.string("unit")
                let projection = try fields.string("projection")
                guard let projSpec = bundle.projections[projection] else {
                    throw DeepSeekV41Error.artifact(
                        "\(name) names unknown projection '\(projection)' in \(filePath)")
                }
                let experts = try fields.positive("experts")
                let perExpertBytes = try fields.positive("per_expert_bytes")
                let offsetInBundle = try fields.nonNegativeInt("offset_in_bundle")
                guard ggmlDims.count == 3,
                    ggmlDims[0] == projSpec.cols,
                    ggmlDims[1] == projSpec.rows,
                    ggmlDims[2] == bundle.experts,
                    experts == bundle.experts,
                    ggmlType == projSpec.ggmlType,
                    perExpertBytes == projSpec.payloadBytes,
                    offsetInBundle == projSpec.offsetInBundle,
                    projSpec.sourceTensor == name
                else {
                    throw DeepSeekV41Error.artifact(
                        "\(name) disagrees with \(filePath) projection '\(projection)' layout")
                }
                placement = .expertBundle(
                    file: filePath,
                    projection: projection,
                    experts: experts,
                    perExpertBytes: perExpertBytes,
                    offsetInBundle: offsetInBundle)

            case "engram_table":
                guard ggmlDims.count == 2 else {
                    throw DeepSeekV41Error.artifact(
                        "\(name) engram_table must be 2-D, got \(ggmlDims)")
                }
                unit = nil
                let rawSlices = try fields.objectArray("slices")
                guard !rawSlices.isEmpty else {
                    throw DeepSeekV41Error.artifact("\(name) engram_table has no slices")
                }
                let totalRows = UInt64(ggmlDims[1])
                let rowBytes = UInt64(try ggmlType.rowBytes(cols: ggmlDims[0]))
                var parsedSlices = [TensorEngramSlice]()
                parsedSlices.reserveCapacity(rawSlices.count)
                var cursorRow: UInt64 = 0
                for slObj in rawSlices {
                    let slLayer = try slObj.nonNegativeInt("layer")
                    let slUnit = try slObj.string("unit")
                    let slFile = try slObj.string("file")
                    guard Self.isSafeRelativePath(slFile) else {
                        throw DeepSeekV41Error.artifact(
                            "\(name) slice file '\(slFile)' is not a safe relative path")
                    }
                    guard let file = files[slFile], let engSpec = file.engramRowPage else {
                        throw DeepSeekV41Error.artifact(
                            "\(name) slice references '\(slFile)' which is not an engram_rowpage file")
                    }
                    let rowOff = try slObj.nonNegativeUInt64("row_offset")
                    let rowCount = try slObj.positiveUInt64("row_count")
                    let byteOff = try slObj.nonNegativeUInt64("byte_offset")
                    let byteLen = try slObj.positiveUInt64("byte_length")
                    let slSha = try slObj.string("sha256")
                    let (nextCursor, cOverflow) = rowOff.addingReportingOverflow(rowCount)
                    let (expByteOff, boOverflow) = rowOff.multipliedReportingOverflow(by: rowBytes)
                    let (expByteLen, blOverflow) = rowCount.multipliedReportingOverflow(by: rowBytes)
                    guard rowOff == cursorRow, !cOverflow,
                        !boOverflow, byteOff == expByteOff,
                        !blOverflow, byteLen == expByteLen,
                        engSpec.layer == slLayer,
                        file.unit == slUnit,
                        engSpec.sourceRowOffset == rowOff,
                        engSpec.sourceRowCount == rowCount,
                        engSpec.sourceByteOffset == byteOff,
                        engSpec.sourceByteLength == byteLen,
                        engSpec.sourceSHA256 == slSha
                    else {
                        throw DeepSeekV41Error.artifact(
                            "\(name) slice for layer \(slLayer) disagrees with \(slFile)")
                    }
                    cursorRow = nextCursor
                    parsedSlices.append(
                        TensorEngramSlice(
                            layer: slLayer,
                            unit: slUnit,
                            file: slFile,
                            rowOffset: rowOff,
                            rowCount: rowCount,
                            byteOffset: byteOff,
                            byteLength: byteLen,
                            sha256: slSha))
                }
                guard cursorRow == totalRows else {
                    throw DeepSeekV41Error.artifact(
                        "\(name) engram slices cover \(cursorRow) rows, expected \(totalRows)")
                }
                placement = .engramTable(slices: parsedSlices)

            default:
                throw DeepSeekV41Error.artifact("\(name) has unknown tensor kind '\(kind)'")
            }

            tensors[name] = Tensor(
                name: name,
                kind: kind,
                unit: unit,
                ggmlType: ggmlType,
                ggmlDims: ggmlDims,
                shape: Array(ggmlDims.reversed()),
                bytes: declaredBytes,
                placement: placement,
                sha256: sha256)

            let prev = actualCensus[kind] ?? (0, 0)
            let (nextBytes, bOverflow) = prev.bytes.addingReportingOverflow(declaredBytes)
            let (nextTotal, tOverflow) = actualTotalBytes.addingReportingOverflow(declaredBytes)
            guard !bOverflow, !tOverflow else {
                throw DeepSeekV41Error.artifact("manifest tensor byte sum overflows UInt64")
            }
            actualCensus[kind] = (prev.tensors + 1, nextBytes)
            actualTotalBytes = nextTotal
        }
        self.tensors = tensors

        // Verify every stream file's declared tensor count matches its members
        // and no two tensors overlap in the same stream file.
        for file in files.values where file.kind == "stream" {
            let ranges = (streamRangesByFile[file.path] ?? []).sorted { $0.start < $1.start }
            guard ranges.count == file.stream?.tensors else {
                throw DeepSeekV41Error.artifact(
                    "\(file.path) declares \(file.stream?.tensors ?? -1) tensors, found \(ranges.count)")
            }
            var prevEnd: UInt64 = 0
            for range in ranges {
                guard range.start >= prevEnd else {
                    throw DeepSeekV41Error.artifact(
                        "\(file.path): tensor \(range.name) at \(range.start) overlaps previous range ending at \(prevEnd)")
                }
                prevEnd = range.end
            }
        }

        // Census & source totals agreement.
        var census = [String: CensusEntry]()
        for (kind, value) in try root.object("census").raw {
            guard let entry = value as? [String: Any] else {
                throw DeepSeekV41Error.artifact("census.\(kind) is not an object")
            }
            let fields = JSONFields(entry, path: "census.\(kind).")
            census[kind] = CensusEntry(
                tensors: try fields.nonNegativeInt("tensors"),
                bytes: try fields.nonNegativeUInt64("bytes"))
        }
        guard Set(census.keys) == Set(actualCensus.keys) else {
            throw DeepSeekV41Error.artifact("manifest census families disagree with tensors table")
        }
        for (kind, declared) in census {
            let actual = actualCensus[kind]!
            guard declared.tensors == actual.tensors, declared.bytes == actual.bytes else {
                throw DeepSeekV41Error.artifact(
                    "census.\(kind) (\(declared.tensors), \(declared.bytes) B) disagrees with tensors (\(actual.tensors), \(actual.bytes) B)")
            }
        }
        guard source.totalTensors == tensors.count, source.totalTensorBytes == actualTotalBytes else {
            throw DeepSeekV41Error.artifact(
                "source totals (\(source.totalTensors), \(source.totalTensorBytes) B) disagree with tensors (\(tensors.count), \(actualTotalBytes) B)")
        }
        self.census = census
        self.containerBytes = try root.positiveUInt64("container_bytes")
    }

    // MARK: - Lookup

    public func tensor(_ name: String) throws -> Tensor {
        guard let tensor = tensors[name] else {
            throw DeepSeekV41Error.artifact("the manifest has no tensor \(name)")
        }
        return tensor
    }

    /// Every tensor of `unit` placed in its deterministic stream, sorted by offset.
    public func streamTensors(unit: String) -> [Tensor] {
        tensors.values.filter { tensor in
            guard tensor.unit == unit, case .stream = tensor.placement else { return false }
            return true
        }.sorted { lhs, rhs in
            if case .stream(_, let lo, _) = lhs.placement,
                case .stream(_, let ro, _) = rhs.placement,
                lo != ro
            {
                return lo < ro
            }
            return lhs.name < rhs.name
        }
    }

    /// Every tensor placed in `filePath`, sorted by ascending offset.
    public func streamTensors(inFile filePath: String) -> [Tensor] {
        tensors.values.filter { tensor in
            guard case .stream(let path, _, _) = tensor.placement, path == filePath else {
                return false
            }
            return true
        }.sorted { lhs, rhs in
            if case .stream(_, let lo, _) = lhs.placement,
                case .stream(_, let ro, _) = rhs.placement,
                lo != ro
            {
                return lo < ro
            }
            return lhs.name < rhs.name
        }
    }

    /// The deterministic dense stream file of `unit` (`<unit>/<unit>-deterministic.bin`).
    public func streamFile(unit: String) throws -> File {
        let path = "\(unit)/\(unit)-deterministic.bin"
        guard let file = files[path], file.kind == "stream", file.stream != nil else {
            throw DeepSeekV41Error.artifact("the manifest has no deterministic stream file \(path)")
        }
        return file
    }

    /// The `EXPB` v3 routed-expert bundle file of `unit` (`<unit>/<unit>-experts.expb`).
    public func expertBundleFile(unit: String) throws -> File {
        let path = "\(unit)/\(unit)-experts.expb"
        guard let file = files[path], file.kind == "expert_bundle", file.expertBundle != nil else {
            throw DeepSeekV41Error.artifact("the manifest has no EXPB v3 bundle file \(path)")
        }
        return file
    }

    /// The split `MNRNENG1` v3 Engram row-page file for `layer`.
    public func engramRowPageFile(layer: Int) throws -> File {
        let matches = files.values.filter {
            $0.kind == "engram_rowpage" && $0.engramRowPage?.layer == layer
        }
        guard matches.count == 1, let file = matches.first else {
            throw DeepSeekV41Error.engram(
                "the manifest lists \(matches.count) engram_rowpage files for layer \(layer), expected 1")
        }
        return file
    }

    // MARK: - Agreement with DeepSeekV41Config

    /// Refuse a manifest that disagrees with `config` in any architectural,
    /// CSA2, MoE, Hyper-Connection, Engram, or unit-layout dimension.
    public func validate(against config: DeepSeekV41Config) throws {
        guard config.isGGUF else {
            throw DeepSeekV41Error.disagreement(
                "DeepSeekV41GGMLManifest requires a GGUF DeepSeekV41Config, got '\(config.quantizationMethod)'")
        }
        guard model.architecture == "deepseek41" else {
            throw DeepSeekV41Error.unsupportedArchitecture(
                "manifest model.architecture '\(model.architecture)' is not 'deepseek41'")
        }
        let (hcPlusTwo, hcAddOverflow) = config.hyperConnectionMultiplicity.addingReportingOverflow(2)
        let (expectedHCMixDim, hcMixOverflow) = hcPlusTwo.multipliedReportingOverflow(
            by: config.hyperConnectionMultiplicity)
        guard !hcAddOverflow, !hcMixOverflow else {
            throw DeepSeekV41Error.configuration(
                "hc_mult \(config.hyperConnectionMultiplicity) overflows hyper-connection mix dimension")
        }
        guard model.blockCount == config.numberOfLayers,
            model.hiddenSize == config.hiddenSize,
            model.vocabSize == config.vocabularySize,
            model.expertCount == config.routedExpertCount,
            model.expertUsedCount == config.expertsPerToken,
            model.expertSharedCount == config.sharedExpertCount,
            model.expertGatingFunc == config.routingScoreFunction,
            model.expertWeightsNorm == config.normalizedTopK,
            model.expertWeightsScale == config.routingScale,
            model.swigluClampExp == config.swiGLULimit,
            model.rmsNormEps == config.rmsNormEpsilon,
            model.hcMult == config.hyperConnectionMultiplicity,
            model.hcSinkhornIters == config.hyperConnectionSinkhornIterations,
            model.hcEps == config.hyperConnectionEpsilon,
            model.hcMixDim == expectedHCMixDim,
            model.outputGroups == config.outputGroups,
            model.outputLoraRank == config.outputLowRank
        else {
            throw DeepSeekV41Error.disagreement(
                "manifest model metadata disagrees with config.json")
        }

        // CSA2 schedule agreement.
        guard model.csa2.slidingWindow == config.slidingWindow,
            model.csa2.compressRatios == config.compressionRatios,
            model.csa2.compressRopeTheta == config.compressionRopeTheta,
            model.csa2.kvSourceLayers == config.keyValueSourceLayers,
            model.csa2.indexSourceLayers == config.indexSourceLayers,
            model.csa2.indexHeadCount == config.indexHeadCount,
            model.csa2.indexHeadDimension == config.indexHeadDimension,
            model.csa2.indexTopK == config.indexTopK,
            model.csa2.candidateSourceLayer == config.candidateSourceLayer,
            model.csa2.candidateTopKBlocks == config.candidateTopKBlocks,
            model.csa2.candidateBlockSize == config.candidateBlockSize
        else {
            throw DeepSeekV41Error.disagreement(
                "manifest CSA2 schedule disagrees with config.json")
        }

        // Units, layer streams, and EXPB v3 bundles.
        let unitSet = Set(units)
        guard unitSet.contains("global00") else {
            throw DeepSeekV41Error.artifact("manifest.units is missing 'global00'")
        }
        for layer in 0..<config.numberOfLayers {
            let unit = Self.layerUnit(layer)
            guard unitSet.contains(unit) else {
                throw DeepSeekV41Error.artifact("manifest.units is missing '\(unit)'")
            }
            _ = try streamFile(unit: unit)
            let expFile = try expertBundleFile(unit: unit)
            guard let bundle = expFile.expertBundle,
                bundle.experts == config.routedExpertCount,
                let gate = bundle.projections["gate"],
                let up = bundle.projections["up"],
                let down = bundle.projections["down"],
                gate.cols == config.hiddenSize, gate.rows == config.expertIntermediateSize,
                up.cols == config.hiddenSize, up.rows == config.expertIntermediateSize,
                down.cols == config.expertIntermediateSize, down.rows == config.hiddenSize
            else {
                throw DeepSeekV41Error.disagreement(
                    "\(unit) EXPB v3 projection geometry disagrees with config.json")
            }
        }

        // Global deterministic norm, embedding, and head streams.
        _ = try streamFile(unit: "global00")
        let outNorm = try tensor("output_norm.weight")
        guard case .stream(let normFile, _, _) = outNorm.placement,
            normFile == "global00/global00-deterministic.bin",
            outNorm.ggmlDims == [config.hiddenSize]
        else {
            throw DeepSeekV41Error.disagreement(
                "output_norm.weight geometry disagrees with config.hiddenSize \(config.hiddenSize)")
        }
        let emb = try tensor("token_embd.weight")
        guard case .stream = emb.placement,
            emb.ggmlDims == [config.hiddenSize, config.vocabularySize]
        else {
            throw DeepSeekV41Error.disagreement(
                "token_embd.weight must be 2-D [\(config.hiddenSize), \(config.vocabularySize)] stream tensor")
        }
        let head = try tensor("output.weight")
        guard case .stream = head.placement,
            head.ggmlDims == [config.hiddenSize, config.vocabularySize]
        else {
            throw DeepSeekV41Error.disagreement(
                "output.weight must be 2-D [\(config.hiddenSize), \(config.vocabularySize)] stream tensor")
        }

        // Split Engram slices agreement.
        guard model.engram.layers == config.engramLayerIDs,
            model.engram.slices.count == config.engramLayerIDs.count,
            model.engram.ngramSize == config.engramMaximumNGramSize,
            model.engram.headsPerNgram == config.engramHeadCount,
            model.engram.headDim == config.engramHeadDimension,
            model.engram.padTokenID == config.engramPadTokenID,
            model.engram.compressedVocabSize == config.engramCompressedVocabularySize
        else {
            throw DeepSeekV41Error.disagreement(
                "manifest model.engram metadata disagrees with config.json")
        }

        if !config.engramLayerIDs.isEmpty {
            guard let expectedType = model.engram.ggmlType,
                let expectedRowBytes = model.engram.rowBytes,
                let expectedPageBytes = model.engram.pageBytes,
                let expectedRowsPerPage = model.engram.rowsPerPage
            else {
                throw DeepSeekV41Error.engram(
                    "manifest model.engram is missing ggml_type/row_bytes/page_bytes/rows_per_page")
            }
            if let tokenMapFile = model.engram.tokenMapFile {
                guard metadataFiles[tokenMapFile] != nil else {
                    throw DeepSeekV41Error.engram(
                        "model.engram.token_map_file '\(tokenMapFile)' is absent from metadata_files")
                }
            }

            guard config.engramMaximumNGramSize >= 2, config.engramHeadCount > 0 else {
                throw DeepSeekV41Error.engram(
                    "invalid engram geometry (ngram_size=\(config.engramMaximumNGramSize), heads=\(config.engramHeadCount))")
            }
            let (expectedCols, colsOverflow) = (config.engramMaximumNGramSize - 1)
                .multipliedReportingOverflow(by: config.engramHeadCount)
            guard !colsOverflow else {
                throw DeepSeekV41Error.engram(
                    "engram rows per token overflows Int for ngram_size=\(config.engramMaximumNGramSize), heads=\(config.engramHeadCount)")
            }
            var globalCursor: UInt64 = 0
            for (idx, layerID) in config.engramLayerIDs.enumerated() {
                let slice = model.engram.slices[idx]
                let expectedRows = config.engramRowCounts[idx]
                let expectedUnit = Self.engramUnit(layerID)
                guard slice.layer == layerID,
                    slice.unit == expectedUnit,
                    unitSet.contains(expectedUnit),
                    slice.rowOffset == globalCursor,
                    slice.rowCount == expectedRows
                else {
                    throw DeepSeekV41Error.disagreement(
                        "engram slice \(idx) (layer \(slice.layer)) disagrees with config.json")
                }
                guard slice.multipliers.count == config.engramMaximumNGramSize,
                    slice.multipliers.allSatisfy({ $0 > 0 && ($0 & 1) == 1 })
                else {
                    throw DeepSeekV41Error.engram(
                        "engram layer \(layerID) multipliers must be \(config.engramMaximumNGramSize) positive odd Int64 values")
                }
                guard slice.headOffsetsLocal.count == expectedCols,
                    slice.headOffsetsGlobal.count == expectedCols,
                    slice.headVocabSizes.count == expectedCols
                else {
                    throw DeepSeekV41Error.engram(
                        "engram layer \(layerID) head tables must have \(expectedCols) entries")
                }
                var localRunning: UInt64 = 0
                for col in 0..<expectedCols {
                    let size = slice.headVocabSizes[col]
                    let (expectedGlobal, egOverflow) = globalCursor.addingReportingOverflow(
                        localRunning)
                    guard size > 0,
                        !egOverflow,
                        slice.headOffsetsLocal[col] == localRunning,
                        slice.headOffsetsGlobal[col] == expectedGlobal
                    else {
                        throw DeepSeekV41Error.engram(
                            "engram layer \(layerID) head \(col) offset/size is non-contiguous")
                    }
                    let (nextLocal, lOverflow) = localRunning.addingReportingOverflow(size)
                    guard !lOverflow else {
                        throw DeepSeekV41Error.engram("engram layer \(layerID) head sizes overflow UInt64")
                    }
                    localRunning = nextLocal
                }
                guard localRunning == expectedRows else {
                    throw DeepSeekV41Error.engram(
                        "engram layer \(layerID) head_vocab_sizes sum \(localRunning) != row_count \(expectedRows)")
                }

                let file = try engramRowPageFile(layer: layerID)
                guard file.path == slice.file,
                    let engSpec = file.engramRowPage,
                    engSpec.ggmlType == expectedType,
                    engSpec.tableRows == expectedRows,
                    engSpec.rowBase == 0,
                    engSpec.partRows == expectedRows,
                    engSpec.rowValues == config.engramHeadDimension,
                    engSpec.rowBytes == expectedRowBytes,
                    engSpec.pageBytes == expectedPageBytes,
                    engSpec.rowsPerPage == expectedRowsPerPage,
                    engSpec.sourceRowOffset == slice.rowOffset,
                    engSpec.sourceRowCount == slice.rowCount,
                    engSpec.sourceByteOffset == slice.byteOffset,
                    engSpec.sourceByteLength == slice.byteLength,
                    engSpec.sourceSHA256 == slice.sha256
                else {
                    throw DeepSeekV41Error.disagreement(
                        "engram file \(file.path) disagrees with model.engram metadata")
                }

                let (nextGlobal, gOverflow) = globalCursor.addingReportingOverflow(expectedRows)
                guard !gOverflow else {
                    throw DeepSeekV41Error.engram("total engram rows overflow UInt64")
                }
                globalCursor = nextGlobal
            }

            let pleTensor = try tensor("per_layer_token_embd.weight")
            guard case .engramTable(let tensorSlices) = pleTensor.placement,
                tensorSlices.count == config.engramLayerIDs.count,
                pleTensor.ggmlType == expectedType,
                pleTensor.ggmlDims.count == 2,
                pleTensor.ggmlDims[0] == config.engramHeadDimension,
                UInt64(pleTensor.ggmlDims[1]) == globalCursor
            else {
                throw DeepSeekV41Error.disagreement(
                    "per_layer_token_embd.weight disagrees with model.engram slices")
            }
            for (tSlice, mSlice) in zip(tensorSlices, model.engram.slices) {
                guard tSlice.layer == mSlice.layer,
                    tSlice.unit == mSlice.unit,
                    tSlice.file == mSlice.file,
                    tSlice.rowOffset == mSlice.rowOffset,
                    tSlice.rowCount == mSlice.rowCount,
                    tSlice.byteOffset == mSlice.byteOffset,
                    tSlice.byteLength == mSlice.byteLength,
                    tSlice.sha256 == mSlice.sha256
                else {
                    throw DeepSeekV41Error.disagreement(
                        "per_layer_token_embd.weight slice \(tSlice.layer) disagrees with model.engram.slices")
                }
            }
        }
    }
}

// MARK: - Typed JSON Reader (Zero MLX, Exact 64-bit Integers)

private struct JSONFields {
    let raw: [String: Any]
    let path: String

    init(_ raw: [String: Any], path: String) {
        self.raw = raw
        self.path = path
    }

    private func missing(_ key: String, _ kind: String) -> DeepSeekV41Error {
        DeepSeekV41Error.artifact("\(path)\(key) is missing or not \(kind)")
    }

    func object(_ key: String) throws -> JSONFields {
        guard let value = raw[key] as? [String: Any] else { throw missing(key, "an object") }
        return JSONFields(value, path: "\(path)\(key).")
    }

    func objectArray(_ key: String) throws -> [JSONFields] {
        guard let list = raw[key] as? [[String: Any]] else {
            throw missing(key, "a list of objects")
        }
        return list.enumerated().map { idx, item in
            JSONFields(item, path: "\(path)\(key)[\(idx)].")
        }
    }

    func string(_ key: String) throws -> String {
        guard let value = raw[key] as? String else { throw missing(key, "a string") }
        return value
    }

    func optionalString(_ key: String) throws -> String? {
        guard let value = raw[key], !(value is NSNull) else { return nil }
        guard let str = value as? String else { throw missing(key, "a string") }
        return str
    }

    func strings(_ key: String) throws -> [String] {
        guard let value = raw[key] as? [String] else { throw missing(key, "a list of strings") }
        return value
    }

    func bool(_ key: String) throws -> Bool {
        guard let value = raw[key] as? NSNumber, CFGetTypeID(value) == CFBooleanGetTypeID() else {
            throw missing(key, "a boolean")
        }
        return value.boolValue
    }

    private static func exactInt64(_ value: Any) -> Int64? {
        guard let number = value as? NSNumber,
            CFGetTypeID(number) != CFBooleanGetTypeID(),
            !CFNumberIsFloatType(number)
        else { return nil }
        let signed = number.int64Value
        let double = number.doubleValue
        if double >= 0 && signed < 0 { return nil }
        return signed
    }

    private static func exactUInt64(_ value: Any) -> UInt64? {
        guard let number = value as? NSNumber,
            CFGetTypeID(number) != CFBooleanGetTypeID(),
            !CFNumberIsFloatType(number),
            number.doubleValue >= 0
        else { return nil }
        return number.uint64Value
    }

    func integer(_ key: String) throws -> Int {
        guard let value = raw[key], let i64 = Self.exactInt64(value), let i = Int(exactly: i64)
        else { throw missing(key, "an integer") }
        return i
    }

    func optionalInteger(_ key: String) throws -> Int? {
        guard let value = raw[key], !(value is NSNull) else { return nil }
        return try integer(key)
    }

    func nonNegativeInt(_ key: String) throws -> Int {
        let value = try integer(key)
        guard value >= 0 else {
            throw DeepSeekV41Error.artifact("\(path)\(key) must be non-negative, got \(value)")
        }
        return value
    }

    func positive(_ key: String) throws -> Int {
        let value = try integer(key)
        guard value > 0 else {
            throw DeepSeekV41Error.artifact("\(path)\(key) must be positive, got \(value)")
        }
        return value
    }

    func optionalPositive(_ key: String) throws -> Int? {
        guard let value = raw[key], !(value is NSNull) else { return nil }
        return try positive(key)
    }

    func nonNegativeUInt64(_ key: String) throws -> UInt64 {
        guard let value = raw[key], let u = Self.exactUInt64(value) else {
            throw missing(key, "a non-negative integer")
        }
        return u
    }

    func positiveUInt64(_ key: String) throws -> UInt64 {
        let value = try nonNegativeUInt64(key)
        guard value > 0 else {
            throw DeepSeekV41Error.artifact("\(path)\(key) must be positive, got 0")
        }
        return value
    }

    func integers(_ key: String) throws -> [Int] {
        guard let list = raw[key] as? [Any] else { throw missing(key, "a list of integers") }
        return try list.map {
            guard let i64 = Self.exactInt64($0), let i = Int(exactly: i64) else {
                throw missing(key, "a list of integers")
            }
            return i
        }
    }

    func int64Array(_ key: String) throws -> [Int64] {
        guard let list = raw[key] as? [Any] else { throw missing(key, "a list of 64-bit integers") }
        return try list.map {
            guard let i64 = Self.exactInt64($0) else {
                throw missing(key, "a list of 64-bit integers")
            }
            return i64
        }
    }

    func uint64Array(_ key: String) throws -> [UInt64] {
        guard let list = raw[key] as? [Any] else {
            throw missing(key, "a list of non-negative 64-bit integers")
        }
        return try list.map {
            guard let u64 = Self.exactUInt64($0) else {
                throw missing(key, "a list of non-negative 64-bit integers")
            }
            return u64
        }
    }

    func float(_ key: String) throws -> Float {
        guard let number = raw[key] as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID()
        else { throw missing(key, "a number") }
        let value = number.floatValue
        guard value.isFinite else {
            throw DeepSeekV41Error.artifact("\(path)\(key) must be finite")
        }
        return value
    }
}

import Foundation
import MLX
import MLXBridge
import StorageCore

/// Errors raised by the parameterized Layer 2 expert cache (`ExpertSlabPool`,
/// `BundledExpertStreamer`, `ExpertLayerLayout`).
public enum ExpertCacheError: Error, CustomStringConvertible, LocalizedError {
    case configuration(String)
    case artifact(String)
    case operatorInput(String)

    public var description: String {
        switch self {
        case .configuration(let detail):
            return "expert cache configuration: \(detail)"
        case .artifact(let detail):
            return "expert cache artifact: \(detail)"
        case .operatorInput(let detail):
            return "expert cache input: \(detail)"
        }
    }

    public var errorDescription: String? { description }
}

/// Eviction policy for per-layer expert slabs.
public enum ExpertCachePolicy: String, Codable, Sendable, CaseIterable {
    /// Plain per-layer least-recently-used eviction.
    case lru = "per-layer-lru"
    /// Scan-resistant Segmented LRU: probationary and protected segments per
    /// layer, degrading cleanly to LRU when the slab width leaves no room for
    /// a protected segment above one token's routed experts.
    case slru = "per-layer-slru"
}

/// Logical role of each projection in a routed SwiGLU expert.
public enum ExpertProjectionRole: Int, CaseIterable, Hashable, Sendable, Codable {
    case gate = 0
    case up = 1
    case down = 2

    public var name: String {
        switch self {
        case .gate: return "gate"
        case .up: return "up"
        case .down: return "down"
        }
    }

    public var bundleSlot: ExpertBundleContainer.ProjectionSlot {
        switch self {
        case .gate: return .gate
        case .up: return .up
        case .down: return .down
        }
    }
}

/// Memory backing strategy for a layer slab's arrays.
public enum ExpertSlotBacking: Sendable, Equatable {
    /// Each projection part (`packed`, `scales`, optional `biases`) adopts its
    /// own page-aligned anonymous ``LockableRegion``. Matches the established
    /// per-array `mlock` granularity and memory pricing.
    case perArrayAnonymous
    /// All projection parts of a layer slab live at page-aligned offsets inside
    /// a single contiguous anonymous ``LockableRegion``, providing one linear
    /// backing buffer for future DMA or single-region `mlock`.
    case contiguousSlot
}

/// Validated shape and quantization metadata for one expert projection inside a
/// layer slab. Supports both biased 3-array projections (MLX affine) and
/// biasless 2-array projections (`MXFP4`, 2-D Block-FP8).
public struct ExpertProjectionSpec: Sendable, Equatable {
    public let role: ExpertProjectionRole
    public let geometry: TileGeometry

    public init(role: ExpertProjectionRole, geometry: TileGeometry) {
        self.role = role
        self.geometry = geometry
    }

    public var hasBiases: Bool { geometry.quantMode.hasBiases }
    public var arrayCount: Int { hasBiases ? 3 : 2 }
    public var packedBytes: Int { geometry.packedBytes }
    public var scaleBytes: Int { geometry.scaleBytes }
    public var biasBytes: Int { geometry.biasBytes }
    public var scaleGridRows: Int { geometry.scaleGridRows }

    public var scaleMLXType: DType {
        switch geometry.scaleDType {
        case .uint8E8M0: return .uint8
        case .float16: return .float16
        case .bfloat16: return .bfloat16
        case .float32: return .float32
        }
    }

    /// Validates that this geometry maps cleanly to `[width, rows, words]` packed
    /// `uint32` words and `[width, scaleGridRows, groups]` scales (plus optional
    /// biases).
    public func validateForSlab(layer: Int) throws {
        let g = geometry
        let packedRow = g.rows > 0 ? g.packedBytes / g.rows : 0
        let scaleElem = g.scaleDType.elementBytes
        let scaleRows = g.scaleGridRows
        let scaleRow = scaleRows > 0 ? g.scaleBytes / scaleRows : 0
        guard g.rows > 0, g.cols > 0, scaleRows > 0,
            g.packedBytes > 0, g.packedBytes % g.rows == 0, packedRow % 4 == 0, packedRow > 0,
            g.scaleBytes > 0, g.scaleBytes % scaleRows == 0, scaleRow % scaleElem == 0,
            scaleRow > 0
        else {
            throw ExpertCacheError.artifact(
                "layer \(layer) \(role.name): geometry \(g.rows)x\(g.cols) "
                    + "(\(g.packedBytes) packed, \(g.scaleBytes) scale bytes) is not a slab row")
        }
        if hasBiases {
            guard g.biasBytes == g.scaleBytes else {
                throw ExpertCacheError.artifact(
                    "layer \(layer) \(role.name): biasBytes \(g.biasBytes) != scaleBytes \(g.scaleBytes)")
            }
        } else {
            guard g.biasBytes == 0 else {
                throw ExpertCacheError.artifact(
                    "layer \(layer) \(role.name): biasless mode \(g.quantMode.name) has non-zero biasBytes \(g.biasBytes)")
            }
        }
    }

    /// Packed array shape for a slab of `width` slots.
    public func packedShape(width: Int) -> [Int] {
        [width, geometry.rows, (geometry.packedBytes / geometry.rows) / 4]
    }

    /// Scale (and optional bias) array shape for a slab of `width` slots.
    public func scaleShape(width: Int) -> [Int] {
        [
            width,
            geometry.scaleGridRows,
            (geometry.scaleBytes / geometry.scaleGridRows) / geometry.scaleDType.elementBytes,
        ]
    }
}

/// Destination byte buffers for writing one expert's single projection into a
/// slab slot (`biases` is `nil` for biasless formats such as `MXFP4` or 2-D
/// Block-FP8).
public struct ExpertProjectionDestination {
    public let packed: UnsafeMutableRawBufferPointer
    public let scales: UnsafeMutableRawBufferPointer
    public let biases: UnsafeMutableRawBufferPointer?

    public init(
        packed: UnsafeMutableRawBufferPointer,
        scales: UnsafeMutableRawBufferPointer,
        biases: UnsafeMutableRawBufferPointer? = nil
    ) {
        self.packed = packed
        self.scales = scales
        self.biases = biases
    }
}

/// Adopted MLX arrays for one projection of a layer slab or streamed stack.
public struct ExpertProjectionWeights {
    public let packed: MLXArray
    public let scales: MLXArray
    public let biases: MLXArray?
    public let geometry: TileGeometry

    public init(packed: MLXArray, scales: MLXArray, biases: MLXArray?, geometry: TileGeometry) {
        self.packed = packed
        self.scales = scales
        self.biases = biases
        self.geometry = geometry
    }

    /// Wraps this projection as ``AffineWeights`` when the underlying format is
    /// biased affine.
    public func asAffineWeights() throws -> AffineWeights {
        guard let biases, geometry.quantMode == .affine else {
            throw ExpertCacheError.artifact(
                "cannot view \(geometry.quantMode.name) projection as AffineWeights")
        }
        return try AffineWeights(
            packed: packed, scales: scales, biases: biases,
            groupSize: geometry.groupSize, bits: geometry.bits)
    }

    /// Wraps this projection as ``MXFP4Weights`` when the underlying format is
    /// biasless MXFP4.
    public func asMXFP4Weights() throws -> MXFP4Weights {
        guard biases == nil, geometry.quantMode == .mxfp4 else {
            throw ExpertCacheError.artifact(
                "cannot view \(geometry.quantMode.name) projection as MXFP4Weights")
        }
        return try MXFP4Weights(packed: packed, scales: scales)
    }
}

/// All three projections (`gate`, `up`, `down`) of one layer's expert slab or
/// streamed expert stack.
public struct ExpertLayerStacks {
    public let gate: ExpertProjectionWeights
    public let up: ExpertProjectionWeights
    public let down: ExpertProjectionWeights

    public init(
        gate: ExpertProjectionWeights, up: ExpertProjectionWeights, down: ExpertProjectionWeights
    ) {
        self.gate = gate
        self.up = up
        self.down = down
    }

    public subscript(_ role: ExpertProjectionRole) -> ExpertProjectionWeights {
        switch role {
        case .gate: return gate
        case .up: return up
        case .down: return down
        }
    }

    /// Convenience conversion for Qwen4 affine stacks.
    public func asQwen4Stacks() throws -> Qwen4MoE.ExpertStacks {
        try Qwen4MoE.ExpertStacks(
            gate: try gate.asAffineWeights(),
            up: try up.asAffineWeights(),
            down: try down.asAffineWeights())
    }
}

/// Complete parameterized description of one MoE layer's routed experts and
/// on-disk storage backing.
public struct ExpertLayerLayout: Sendable, Equatable {
    /// One projection's split `QuantizedTileContainer` file, supporting both
    /// single-expert tiles (`membersPerTile == 1`) and multi-expert tiles
    /// (`membersPerTile > 1`, e.g. DeepSeek V4.1 pair tiles with `expert_order`).
    public struct TileSource: Sendable, Equatable {
        public let layout: QuantizedTileContainer.Layout
        public let reference: String
        /// Experts packed into each container tile (1 for Qwen4 v1, 2 for V4.1).
        public let membersPerTile: Int
        /// Optional map from logical `expertID` to linear tile slot
        /// (`tile = slot / membersPerTile`, `member = slot % membersPerTile`).
        /// `nil` means identity (`slot == expertID`).
        public let expertSlotMap: [Int: Int]?

        public init(
            layout: QuantizedTileContainer.Layout,
            reference: String,
            membersPerTile: Int = 1,
            expertSlotMap: [Int: Int]? = nil
        ) {
            self.layout = layout
            self.reference = reference
            self.membersPerTile = max(1, membersPerTile)
            self.expertSlotMap = expertSlotMap
        }
    }

    /// How this layer's routed experts are backed on storage.
    public enum Source: Sendable, Equatable {
        /// Co-located `EXPB` v1 or v2 bundle containing `[gate, up, down]` for
        /// every expert.
        case bundle(layout: ExpertBundleContainer.Layout, reference: String)
        /// Separate `QuantizedTileContainer` files per projection.
        case splitTiles([ExpertProjectionRole: TileSource])
        /// Externally supplied fill closure (unit tests).
        case custom
    }

    public let layer: Int
    public let unitID: String
    public let expertCount: Int
    public let projections: [ExpertProjectionRole: ExpertProjectionSpec]
    public let source: Source

    public init(
        layer: Int,
        unitID: String,
        expertCount: Int,
        projections: [ExpertProjectionRole: ExpertProjectionSpec],
        source: Source
    ) {
        self.layer = layer
        self.unitID = unitID
        self.expertCount = expertCount
        self.projections = projections
        self.source = source
    }

    /// Whether this layer reads from a co-located `EXPB` bundle.
    public var isBundled: Bool {
        if case .bundle = source { return true }
        return false
    }

    /// Bytes reserved by one layer slab at `width` slots under
    /// ``ExpertSlotBacking/perArrayAnonymous``.
    public func reservedBytes(
        width: Int, pageSize: Int = AlignedBuffer.pageSize
    ) -> UInt64 {
        ExpertProjectionRole.allCases.reduce(UInt64(0)) { total, role in
            guard let spec = projections[role] else { return total }
            return total
                + ExpertSlabPool.reservedBytes(
                    width: width, packedBytes: spec.packedBytes, scaleBytes: spec.scaleBytes,
                    hasBiases: spec.hasBiases, pageSize: pageSize)
        }
    }

    /// Size of the largest single array allocated by one layer slab at `width`
    /// slots under ``ExpertSlotBacking/perArrayAnonymous``, used to respect the
    /// device's `maximumBufferBytes`.
    public func largestArrayBytes(
        width: Int, pageSize: Int = AlignedBuffer.pageSize
    ) -> UInt64 {
        guard width > 0 else { return 0 }
        let page = UInt64(max(1, pageSize))
        func rounded(_ raw: UInt64) -> UInt64 {
            guard raw >= page else { return raw }
            let rem = raw % page
            return rem == 0 ? raw : raw + (page - rem)
        }
        var largest: UInt64 = 0
        for role in ExpertProjectionRole.allCases {
            guard let spec = projections[role] else { continue }
            let packed = UInt64(width).multipliedReportingOverflow(by: UInt64(spec.packedBytes))
            let scales = UInt64(width).multipliedReportingOverflow(by: UInt64(spec.scaleBytes))
            if packed.overflow || scales.overflow { return .max }
            largest = max(largest, rounded(packed.partialValue), rounded(scales.partialValue))
        }
        return largest
    }
}

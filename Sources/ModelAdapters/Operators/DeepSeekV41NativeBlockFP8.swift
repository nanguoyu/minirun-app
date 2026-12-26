import Foundation
import Metal

/// The Block-FP8 projections one DeepSeek V4.1 Flash decode pass runs, with
/// their shapes and how many times a pass runs each, from the configuration.
///
/// Read from the operators that call the Block-FP8 linear for one token:
///
/// - `DeepSeekV41AttentionForward.forward`: `wq_a` and `wkv` over the block's
///   rounded hidden state, `wq_b` over the rounded query latent, every block;
/// - `DeepSeekV41GroupedOutput.project`: `wo_b` over the rounded `wo_a`
///   latent, every block (`wo_a` itself is dequantized to bfloat16 and is not
///   a Block-FP8 product);
/// - `DeepSeekV41Indexer.queries`: the indexer's `wq_b`, in the blocks whose
///   attention mode is `full` or `reindex`;
/// - `DeepSeekV41SharedExpert.forward`: `w1` and `w3` over the rounded hidden
///   state and `w2` over the rounded SwiGLU, every block;
/// - `DeepSeekV41Engram.project`: `wkv` over the rounded rows, widened to
///   float32, in the Engram blocks.
///
/// The compressor, the indexer's keys and weights, the router and the head
/// are not Block-FP8.
public enum DeepSeekV41BlockFP8Projection: String, CaseIterable, Sendable {
    case queryDown = "attn.wq_a"
    case keyValue = "attn.wkv"
    case queryUp = "attn.wq_b"
    case outputUp = "attn.wo_b"
    case indexerQueryUp = "attn.indexer.wq_b"
    case sharedGate = "ffn.shared_experts.w1"
    case sharedUp = "ffn.shared_experts.w3"
    case sharedDown = "ffn.shared_experts.w2"
    case engramKeyValue = "engram.wkv"

    /// Output rows and input columns of the weight.
    public func shape(_ config: DeepSeekV41Config) -> (rows: Int, columns: Int) {
        let hidden = config.hiddenSize
        let shared = config.expertIntermediateSize * config.sharedExpertCount
        switch self {
        case .queryDown: return (config.queryLowRank, hidden)
        case .keyValue:
            return (config.attentionHeadDimension * config.numberOfKeyValueHeads, hidden)
        case .queryUp:
            return (config.numberOfAttentionHeads * config.attentionHeadDimension,
                    config.queryLowRank)
        case .outputUp: return (hidden, config.outputGroups * config.outputLowRank)
        case .indexerQueryUp:
            return (config.indexHeadCount * config.indexHeadDimension, config.queryLowRank)
        case .sharedGate, .sharedUp: return (shared, hidden)
        case .sharedDown: return (hidden, shared)
        case .engramKeyValue:
            return (hidden * (config.hyperConnectionMultiplicity + 1),
                    config.engramRowsPerToken * config.engramHeadDimension)
        }
    }

    /// Times one decode pass of the backbone runs this projection.
    public func runsPerDecodePass(_ config: DeepSeekV41Config) throws -> Int {
        let blocks = 0..<config.numberOfLayers
        switch self {
        case .queryDown, .keyValue, .queryUp, .outputUp, .sharedGate, .sharedUp, .sharedDown:
            return config.numberOfLayers
        case .indexerQueryUp:
            return try blocks.filter {
                let mode = try config.attentionMode(block: $0)
                return mode == .full || mode == .reindex
            }.count
        case .engramKeyValue:
            return blocks.filter { config.hasEngram(block: $0) }.count
        }
    }

    /// The activation's and the product's element type on the decode path:
    /// float32 for Engram, which widens its rows before the product
    /// (`DeepSeekV41Engram.project`), bfloat16 everywhere else.
    var element: DeepSeekV41NativeBlockFP8.Element {
        self == .engramKeyValue ? .float32 : .bfloat16
    }
}

/// A native single-token Block-FP8 matrix-vector product, `y = W x`, on
/// ``NativeMetalRuntime``: E4M3FN weights, one E8M0 scale per 32 x 32 block
/// (or per row and 32 columns, as MLX's `.mxfp8` operand holds them), and an
/// input already rounded through the block-32 E4M3 round trip.
///
/// ## The input is pre-rounded
///
/// It takes the input ``DeepSeekV41FP8Linear/projectPreRounded(_:weights:stream:)``
/// takes, rounded by `act_quant` beforehand, and does not round it itself:
/// one rounding feeds two to four products (`wq_a` and `wkv`; the shared and
/// routed `w1` and `w3`; `wq_b` and the indexer's `wq_b`), so rounding once
/// costs less than rounding in every threadgroup of every product, and stage
/// 1's `v41n_fp8_act_quant_32` already does it on the native queue.
///
/// ## How it sums
///
/// Each lane of a simdgroup takes `valuesPerLane` consecutive weights of a
/// row at a time (8 or 16 in the chosen forms: one 8- or 16-byte load, within
/// one scale block), the simdgroup walks the row `32 * valuesPerLane` columns
/// a step, and `kSlices` simdgroups split the row's steps between them; a
/// simdgroup carries `rowsPerSimdgroup` rows, so the input it loads serves
/// all of them. ``variant(rows:columns:)`` picks the form by shape. The
/// E4M3 codes become half-precision values `2^-8` times theirs with integer
/// operations on whole words, which is exact; a product of such a value and a
/// bfloat16 or E4M3-rounded float32 input is exact in float32, so the
/// roundings are the float32 additions alone: the lane's partial dot over its
/// values, the scale (a power of two, applied exactly), the lane's running
/// sum, `simd_sum`, and, when the columns are split over `kSlices`
/// simdgroups, their sum in slice order. That order is not MLX's, which sums
/// eight values a lane; `DECISIONS.md` entry 5 judges it by the four checks,
/// not by MLX's bits.
final class DeepSeekV41NativeBlockFP8: @unchecked Sendable {
    enum Element: Sendable, Equatable {
        case bfloat16, float32

        var size: Int { self == .bfloat16 ? 2 : 4 }
        var code: String { self == .bfloat16 ? "b" : "f" }
        var metalName: String { self == .bfloat16 ? "bfloat" : "float" }
    }

    /// Where a block's scale lies: `expanded` is one byte a row and 32
    /// columns (``MLXBridge/BlockFP8Weights/expandedScales``); `compact` is
    /// the checkpoint's `[rows / 32, columns / 32]` grid.
    enum ScaleLayout: Sendable, Equatable {
        case expanded, compact

        var rowShift: UInt32 { self == .expanded ? 0 : 5 }
    }

    /// One compiled form of the kernel.
    struct Variant: Hashable, Sendable, CustomStringConvertible {
        /// Rows a simdgroup carries.
        let rowsPerSimdgroup: Int
        /// Simdgroups of a threadgroup along the rows.
        let simdgroupRows: Int
        /// Simdgroups of a threadgroup along the columns, summed in order.
        let kSlices: Int
        /// Consecutive weights a lane takes a step: 8, 16 or 32.
        let valuesPerLane: Int

        init(rowsPerSimdgroup: Int, simdgroupRows: Int, kSlices: Int, valuesPerLane: Int) {
            precondition([1, 2, 4, 8].contains(rowsPerSimdgroup))
            precondition(simdgroupRows >= 1 && kSlices >= 1 && simdgroupRows * kSlices <= 32)
            precondition([8, 16, 32].contains(valuesPerLane))
            self.rowsPerSimdgroup = rowsPerSimdgroup
            self.simdgroupRows = simdgroupRows
            self.kSlices = kSlices
            self.valuesPerLane = valuesPerLane
        }

        var rowsPerThreadgroup: Int { rowsPerSimdgroup * simdgroupRows }
        var threadsPerThreadgroup: Int { 32 * simdgroupRows * kSlices }

        var description: String {
            "r\(rowsPerSimdgroup)s\(simdgroupRows)k\(kSlices)v\(valuesPerLane)"
        }

        /// The single product's function, or with `paired` the one that
        /// computes two products of one input in one dispatch.
        func functionName(input: Element, output: Element, paired: Bool = false) -> String {
            "v41f8_qmv\(paired ? "2" : "")_\(input.code)\(output.code)_\(description)"
        }

        /// Multi-row (`M in 2...4`) verify product function name.
        func multiRowFunctionName(
            input: Element, output: Element, rows: Int, paired: Bool = false
        ) -> String {
            "v41f8_qmv\(paired ? "2" : "")_m\(rows)_\(input.code)\(output.code)_\(description)"
        }
    }

    /// Supported multi-row batch counts for single-CB speculative verify and
    /// `DSpark` (`dspark_block_size = 5` -> `5` drafts + `1` pending = `6` verify rows).
    static let multiRowCounts = [2, 3, 4, 5, 6]

    /// Element pairs compiled for multi-row verify (`bfloat16` dense/shared
    /// projections and `float32` Engram projections).
    static let multiRowElementPairs: [(input: Element, output: Element)] = [
        (.bfloat16, .bfloat16), (.float32, .float32),
    ]

    /// The element pairs a product is compiled for: bfloat16 in and out (the
    /// decode path), float32 in and out (Engram), and bfloat16 in with the
    /// float32 sum out unrounded (check 1's form, never on the decode path).
    static let elementPairs: [(input: Element, output: Element)] = [
        (.bfloat16, .bfloat16), (.bfloat16, .float32), (.float32, .float32),
    ]

    /// The form a product of `rows` x `columns` runs in, from the forms
    /// timed at every real shape on the M1 Max (runs `49886533882` and
    /// `49893705212`, `docs/experiments/2026-12-16-wave4-v41-native-block-fp8-matvec.md`):
    ///
    /// - 4,096 columns or more over 4,096 rows or more (`wo_b`, Engram): one
    ///   simdgroup of rows, the columns split eight ways, eight values a lane;
    /// - 4,096 columns or more over 2,048 to 4,095 rows (`w1`, `w3`): the same
    ///   with sixteen values a lane;
    /// - 2,048 to 4,095 columns over 4,096 rows or more (`w2`): the columns
    ///   split four ways, sixteen values a lane;
    /// - everything else, short rows, few rows or a great many of them
    ///   (`wq_a`, `wkv`, `wq_b`, the indexer's `wq_b`): two simdgroups of
    ///   rows, the columns split two ways, sixteen values a lane.
    static func variant(rows: Int, columns: Int) -> Variant {
        if columns >= 4096, rows >= 4096 { return longRowsNarrowLanes }
        if columns >= 4096, rows >= 2048 { return longRows }
        if columns >= 2048, columns < 4096, rows >= 4096 { return middleRows }
        return twoByTwo
    }

    static let longRowsNarrowLanes = Variant(
        rowsPerSimdgroup: 4, simdgroupRows: 1, kSlices: 8, valuesPerLane: 8)
    static let longRows = Variant(
        rowsPerSimdgroup: 4, simdgroupRows: 1, kSlices: 8, valuesPerLane: 16)
    static let middleRows = Variant(
        rowsPerSimdgroup: 4, simdgroupRows: 1, kSlices: 4, valuesPerLane: 16)
    static let twoByTwo = Variant(
        rowsPerSimdgroup: 4, simdgroupRows: 2, kSlices: 2, valuesPerLane: 16)

    /// Every form ``variant(rows:columns:)`` can choose.
    static let defaultVariants: [Variant] = [twoByTwo, longRows, middleRows, longRowsNarrowLanes]

    /// The Metal source with `variants` compiled for every element pair.
    static func source(variants: [Variant]) -> String {
        var lines = [kernelTemplate]
        var seen = Set<String>()
        for variant in variants {
            for pair in elementPairs {
                for paired in [false, true] {
                    let name = variant.functionName(
                        input: pair.input, output: pair.output, paired: paired)
                    guard seen.insert(name).inserted else { continue }
                    let kernel = paired ? "v41f8_qmv2" : "v41f8_qmv"
                    let arguments = [
                        pair.input.metalName, pair.output.metalName,
                        "\(variant.rowsPerSimdgroup)", "\(variant.simdgroupRows)",
                        "\(variant.kSlices)", "\(variant.valuesPerLane)",
                    ].joined(separator: ", ")
                    lines.append(
                        "template [[host_name(\"\(name)\")]] [[kernel]] "
                            + "decltype(\(kernel)<\(arguments)>) \(kernel)<\(arguments)>;")
                }
            }
        }
        return lines.joined(separator: "\n")
    }

    /// The source the decode path compiles.
    static let source = source(variants: defaultVariants)

    /// Separate Metal source for multi-row (`M = 2..4`) verify kernels,
    /// compiled lazily ONLY when full-residency verify activates (0 overhead
    /// and 0 verify pipelines compiled on streamed runs).
    static func multiRowSource(variants: [Variant] = defaultVariants) -> String {
        var lines = [kernelTemplate, multiRowKernelTemplate]
        var seen = Set<String>()
        for variant in variants {
            for pair in multiRowElementPairs {
                let pairedModes = pair.input == .bfloat16 ? [false, true] : [false]
                for paired in pairedModes {
                    for m in multiRowCounts {
                        let name = variant.multiRowFunctionName(
                            input: pair.input, output: pair.output, rows: m, paired: paired)
                        guard seen.insert(name).inserted else { continue }
                        let kernel = paired ? "v41f8_qmv2_m" : "v41f8_qmv_m"
                        let arguments = [
                            pair.input.metalName, pair.output.metalName,
                            "\(variant.rowsPerSimdgroup)", "\(variant.simdgroupRows)",
                            "\(variant.kSlices)", "\(variant.valuesPerLane)", "\(m)",
                        ].joined(separator: ", ")
                        lines.append(
                            "template [[host_name(\"\(name)\")]] [[kernel]] "
                                + "decltype(\(kernel)<\(arguments)>) \(kernel)<\(arguments)>;")
                    }
                }
            }
        }
        return lines.joined(separator: "\n")
    }

    static func makeMultiRowRuntime(
        label: String = "minirun.v41-block-fp8-verify",
        variants: [Variant] = defaultVariants,
        device: MTLDevice? = MTLCreateSystemDefaultDevice(),
        pipelineCacheDirectory: URL? = nil
    ) -> NativeMetalRuntime? {
        NativeMetalRuntime(
            label: label, source: multiRowSource(variants: variants), device: device,
            pipelineCacheDirectory: pipelineCacheDirectory)
    }

    let runtime: NativeMetalRuntime

    /// `runtime`'s library must hold the functions of the variants it is
    /// asked for (``source`` holds every default one).
    init(runtime: NativeMetalRuntime) {
        self.runtime = runtime
    }

    /// A runtime of its own over ``source``; nil without Metal.
    static func makeRuntime(
        label: String = "minirun.v41-block-fp8", source: String = source,
        device: MTLDevice? = MTLCreateSystemDefaultDevice(),
        pipelineCacheDirectory: URL? = nil
    ) -> NativeMetalRuntime? {
        NativeMetalRuntime(
            label: label, source: source, device: device,
            pipelineCacheDirectory: pipelineCacheDirectory)
    }

    /// The reasons a product cannot be encoded, before anything is encoded.
    static func validate(
        rows: Int, columns: Int, scaleLayout: ScaleLayout, packedOffset: Int,
        inputOffset: Int
    ) throws {
        guard rows > 0, columns >= 32, columns.isMultiple(of: 32) else {
            throw NativeMetalRuntimeError.wrap(
                "block-FP8 product of \(rows) x \(columns): the columns must be a positive "
                    + "multiple of 32")
        }
        guard scaleLayout == .expanded || rows.isMultiple(of: 32) else {
            throw NativeMetalRuntimeError.wrap(
                "block-FP8 product of \(rows) rows: a compact scale grid needs whole 32-row blocks")
        }
        let bytes = rows.multipliedReportingOverflow(by: columns)
        guard !bytes.overflow, bytes.partialValue <= Int(UInt32.max) else {
            throw NativeMetalRuntimeError.wrap(
                "block-FP8 product of \(rows) x \(columns) does not fit 32-bit offsets")
        }
        guard packedOffset.isMultiple(of: 16), inputOffset.isMultiple(of: 16) else {
            throw NativeMetalRuntimeError.wrap(
                "block-FP8 product: the weights and the input must start on 16 bytes")
        }
    }

    /// A buffer that holds, past its offset, fewer bytes than the product
    /// reads or writes there is refused before anything is encoded. Called
    /// after ``validate(rows:columns:scaleLayout:packedOffset:inputOffset:)``.
    static func validateLengths(
        rows: Int, columns: Int, scaleLayout: ScaleLayout,
        packed: Int, scales: Int, input: Int, inputElement: Element,
        output: Int, outputElement: Element
    ) throws {
        let scaleRows = scaleLayout == .expanded ? rows : rows / 32
        let needs = [
            ("weights", packed, rows * columns),
            ("scales", scales, scaleRows * (columns / 32)),
            ("input", input, columns * inputElement.size),
            ("output", output, rows * outputElement.size),
        ]
        for (name, available, needed) in needs where available < needed {
            throw NativeMetalRuntimeError.wrap(
                "block-FP8 product of \(rows) x \(columns): the \(name) buffer holds "
                    + "\(max(available, 0)) bytes past its offset, the product needs \(needed)")
        }
    }

    /// Encodes `y = W x` into `encoder`. `W` is `rows` x `columns` E4M3FN
    /// bytes at `packed` + `packedOffset`, its scales at `scales` +
    /// `scaleOffset` in `scaleLayout`; `x` is `columns` values of `input`
    /// type, `y` `rows` values of `output` type.
    func encode(
        _ encoder: MTLComputeCommandEncoder, variant: Variant? = nil,
        rows: Int, columns: Int,
        packed: MTLBuffer, packedOffset: Int,
        scales: MTLBuffer, scaleOffset: Int, scaleLayout: ScaleLayout,
        input: MTLBuffer, inputOffset: Int, inputElement: Element,
        output: MTLBuffer, outputOffset: Int, outputElement: Element
    ) throws {
        try Self.validate(
            rows: rows, columns: columns, scaleLayout: scaleLayout,
            packedOffset: packedOffset, inputOffset: inputOffset)
        try Self.validateLengths(
            rows: rows, columns: columns, scaleLayout: scaleLayout,
            packed: packed.length - packedOffset, scales: scales.length - scaleOffset,
            input: input.length - inputOffset, inputElement: inputElement,
            output: output.length - outputOffset, outputElement: outputElement)
        let chosen = variant ?? Self.variant(rows: rows, columns: columns)
        let pipeline = try runtime.pipeline(
            chosen.functionName(input: inputElement, output: outputElement))
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(packed, offset: packedOffset, index: 0)
        encoder.setBuffer(scales, offset: scaleOffset, index: 1)
        encoder.setBuffer(input, offset: inputOffset, index: 2)
        encoder.setBuffer(output, offset: outputOffset, index: 3)
        var k = UInt32(columns)
        var n = UInt32(rows)
        var shift = scaleLayout.rowShift
        encoder.setBytes(&k, length: 4, index: 4)
        encoder.setBytes(&n, length: 4, index: 5)
        encoder.setBytes(&shift, length: 4, index: 6)
        let groups = (rows + chosen.rowsPerThreadgroup - 1) / chosen.rowsPerThreadgroup
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: chosen.threadsPerThreadgroup, height: 1, depth: 1))
    }

    /// One weight of a paired product: `rows` x the shared columns of
    /// E4M3FN bytes, its scales in the pair's layout, and where its output
    /// goes.
    struct PairedWeight {
        let rows: Int
        let packed: MTLBuffer
        let packedOffset: Int
        let scales: MTLBuffer
        let scaleOffset: Int
        let output: MTLBuffer
        let outputOffset: Int
    }

    /// Encodes `y = W x` and `y2 = W2 x` as one dispatch: the two products of
    /// one input a block runs back to back (`wq_a` and `wkv`, the shared
    /// `w1` and `w3`). Each row is computed exactly as ``encode(_:variant:rows:columns:packed:packedOffset:scales:scaleOffset:scaleLayout:input:inputOffset:inputElement:output:outputOffset:outputElement:)``
    /// computes it in the same form; the form defaults to the one the larger
    /// weight would run in alone.
    func encodePair(
        _ encoder: MTLComputeCommandEncoder, variant: Variant? = nil, columns: Int,
        first: PairedWeight, second: PairedWeight, scaleLayout: ScaleLayout,
        input: MTLBuffer, inputOffset: Int, inputElement: Element, outputElement: Element
    ) throws {
        for weight in [first, second] {
            try Self.validate(
                rows: weight.rows, columns: columns, scaleLayout: scaleLayout,
                packedOffset: weight.packedOffset, inputOffset: inputOffset)
            try Self.validateLengths(
                rows: weight.rows, columns: columns, scaleLayout: scaleLayout,
                packed: weight.packed.length - weight.packedOffset,
                scales: weight.scales.length - weight.scaleOffset,
                input: input.length - inputOffset, inputElement: inputElement,
                output: weight.output.length - weight.outputOffset, outputElement: outputElement)
        }
        let chosen = variant ?? Self.variant(rows: max(first.rows, second.rows), columns: columns)
        let pipeline = try runtime.pipeline(
            chosen.functionName(input: inputElement, output: outputElement, paired: true))
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(first.packed, offset: first.packedOffset, index: 0)
        encoder.setBuffer(first.scales, offset: first.scaleOffset, index: 1)
        encoder.setBuffer(input, offset: inputOffset, index: 2)
        encoder.setBuffer(first.output, offset: first.outputOffset, index: 3)
        var k = UInt32(columns)
        var n = UInt32(first.rows)
        var shift = scaleLayout.rowShift
        var n2 = UInt32(second.rows)
        encoder.setBytes(&k, length: 4, index: 4)
        encoder.setBytes(&n, length: 4, index: 5)
        encoder.setBytes(&shift, length: 4, index: 6)
        encoder.setBuffer(second.packed, offset: second.packedOffset, index: 7)
        encoder.setBuffer(second.scales, offset: second.scaleOffset, index: 8)
        encoder.setBuffer(second.output, offset: second.outputOffset, index: 9)
        encoder.setBytes(&n2, length: 4, index: 10)
        let perGroup = chosen.rowsPerThreadgroup
        let groups = (first.rows + perGroup - 1) / perGroup + (second.rows + perGroup - 1) / perGroup
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: chosen.threadsPerThreadgroup, height: 1, depth: 1))
    }

    /// Encodes `Y[M, N] = X[M, K] @ W[N, K]^T` for `batch = M in 2...4` rows,
    /// reading each weight tile once while preserving the exact `M = 1`
    /// left-to-right K-reduction order (`0` bit diffs).
    func encodeMultiRow(
        _ encoder: MTLComputeCommandEncoder, variant: Variant? = nil,
        rows: Int, columns: Int, batch: Int,
        packed: MTLBuffer, packedOffset: Int,
        scales: MTLBuffer, scaleOffset: Int, scaleLayout: ScaleLayout,
        input: MTLBuffer, inputOffset: Int, inputElement: Element,
        output: MTLBuffer, outputOffset: Int, outputElement: Element
    ) throws {
        guard Self.multiRowCounts.contains(batch) else {
            throw NativeMetalRuntimeError.wrap(
                "block-FP8 multi-row product supports batch in \(Self.multiRowCounts), got \(batch)")
        }
        try Self.validate(
            rows: rows, columns: columns, scaleLayout: scaleLayout,
            packedOffset: packedOffset, inputOffset: inputOffset)
        try Self.validateLengths(
            rows: rows, columns: columns, scaleLayout: scaleLayout,
            packed: packed.length - packedOffset, scales: scales.length - scaleOffset,
            input: (input.length - inputOffset) / batch, inputElement: inputElement,
            output: (output.length - outputOffset) / batch, outputElement: outputElement)
        let chosen = variant ?? Self.variant(rows: rows, columns: columns)
        let pipeline = try runtime.pipeline(
            chosen.multiRowFunctionName(input: inputElement, output: outputElement, rows: batch))
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(packed, offset: packedOffset, index: 0)
        encoder.setBuffer(scales, offset: scaleOffset, index: 1)
        encoder.setBuffer(input, offset: inputOffset, index: 2)
        encoder.setBuffer(output, offset: outputOffset, index: 3)
        var k = UInt32(columns)
        var n = UInt32(rows)
        var shift = scaleLayout.rowShift
        encoder.setBytes(&k, length: 4, index: 4)
        encoder.setBytes(&n, length: 4, index: 5)
        encoder.setBytes(&shift, length: 4, index: 6)
        let groups = (rows + chosen.rowsPerThreadgroup - 1) / chosen.rowsPerThreadgroup
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: chosen.threadsPerThreadgroup, height: 1, depth: 1))
    }

    /// Encodes paired `Y1[M, N1] = X[M, K] @ W1^T` and `Y2[M, N2] = X[M, K] @ W2^T`
    /// in one dispatch for `batch = M in 2...4` (`0` bit diffs vs `encodePair`).
    func encodePairMultiRow(
        _ encoder: MTLComputeCommandEncoder, variant: Variant? = nil,
        columns: Int, batch: Int,
        first: PairedWeight, second: PairedWeight, scaleLayout: ScaleLayout,
        input: MTLBuffer, inputOffset: Int, inputElement: Element, outputElement: Element
    ) throws {
        guard Self.multiRowCounts.contains(batch) else {
            throw NativeMetalRuntimeError.wrap(
                "block-FP8 multi-row pair supports batch in \(Self.multiRowCounts), got \(batch)")
        }
        for weight in [first, second] {
            try Self.validate(
                rows: weight.rows, columns: columns, scaleLayout: scaleLayout,
                packedOffset: weight.packedOffset, inputOffset: inputOffset)
            try Self.validateLengths(
                rows: weight.rows, columns: columns, scaleLayout: scaleLayout,
                packed: weight.packed.length - weight.packedOffset,
                scales: weight.scales.length - weight.scaleOffset,
                input: (input.length - inputOffset) / batch, inputElement: inputElement,
                output: (weight.output.length - weight.outputOffset) / batch,
                outputElement: outputElement)
        }
        let chosen = variant ?? Self.variant(rows: max(first.rows, second.rows), columns: columns)
        let pipeline = try runtime.pipeline(
            chosen.multiRowFunctionName(
                input: inputElement, output: outputElement, rows: batch, paired: true))
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(first.packed, offset: first.packedOffset, index: 0)
        encoder.setBuffer(first.scales, offset: first.scaleOffset, index: 1)
        encoder.setBuffer(input, offset: inputOffset, index: 2)
        encoder.setBuffer(first.output, offset: first.outputOffset, index: 3)
        var k = UInt32(columns)
        var n = UInt32(first.rows)
        var shift = scaleLayout.rowShift
        var n2 = UInt32(second.rows)
        encoder.setBytes(&k, length: 4, index: 4)
        encoder.setBytes(&n, length: 4, index: 5)
        encoder.setBytes(&shift, length: 4, index: 6)
        encoder.setBuffer(second.packed, offset: second.packedOffset, index: 7)
        encoder.setBuffer(second.scales, offset: second.scaleOffset, index: 8)
        encoder.setBuffer(second.output, offset: second.outputOffset, index: 9)
        encoder.setBytes(&n2, length: 4, index: 10)
        let perGroup = chosen.rowsPerThreadgroup
        let groups =
            (first.rows + perGroup - 1) / perGroup + (second.rows + perGroup - 1) / perGroup
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: chosen.threadsPerThreadgroup, height: 1, depth: 1))
    }

    /// How long ``commitAndWait(_:)`` sleeps between looks at a buffer's status.
    static let waitTimeoutMilliseconds = 100

    /// A retained command buffer of the runtime's queue.
    func makeCommandBuffer() throws -> MTLCommandBuffer {
        guard let buffer = runtime.queue.makeCommandBuffer() else {
            throw NativeMetalRuntimeError.commandBuffer("the queue gave no command buffer")
        }
        return buffer
    }

    /// Commits `buffer` and waits for it, looking at its status every 100 ms,
    /// so a buffer that failed is reported rather than waited on forever.
    static func commitAndWait(_ buffer: MTLCommandBuffer) throws {
        let done = DispatchSemaphore(value: 0)
        buffer.addCompletedHandler { _ in done.signal() }
        buffer.commit()
        while buffer.status != .completed, buffer.status != .error {
            _ = done.wait(timeout: .now() + .milliseconds(waitTimeoutMilliseconds))
        }
        guard buffer.status == .completed else {
            throw NativeMetalRuntimeError.commandBuffer(
                "a block-FP8 command buffer ended \(buffer.status.rawValue): "
                    + "\(buffer.error.map { "\($0)" } ?? "no error")")
        }
    }

    /// One product on host arrays, for the tests: `packed` is `rows` x
    /// `columns` E4M3FN bytes, `scales` the grid in `scaleLayout`, `input`
    /// the values (rounded to bfloat16 first when `inputElement` is), and the
    /// result is read back as float32 (from bfloat16 when `outputElement` is).
    func product(
        packed: [UInt8], scales: [UInt8], scaleLayout: ScaleLayout, rows: Int, columns: Int,
        input: [Float], inputElement: Element, outputElement: Element, variant: Variant? = nil
    ) throws -> [Float] {
        precondition(packed.count == rows * columns && input.count == columns)
        let scaleRows = scaleLayout == .expanded ? rows : rows / 32
        precondition(scales.count == scaleRows * (columns / 32))
        return try autoreleasepool {
            let device = runtime.device
            guard let weights = device.makeBuffer(length: packed.count, options: .storageModeShared),
                let grid = device.makeBuffer(length: scales.count, options: .storageModeShared),
                let x = device.makeBuffer(
                    length: columns * inputElement.size, options: .storageModeShared),
                let y = device.makeBuffer(
                    length: rows * outputElement.size, options: .storageModeShared)
            else { throw NativeMetalRuntimeError.allocation("a test product", rows * columns) }
            packed.withUnsafeBytes {
                weights.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
            scales.withUnsafeBytes {
                grid.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
            switch inputElement {
            case .bfloat16:
                let bits = input.map(Self.bfloat16Bits)
                bits.withUnsafeBytes {
                    x.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
                }
            case .float32:
                input.withUnsafeBytes {
                    x.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
                }
            }
            let buffer = try makeCommandBuffer()
            guard let encoder = buffer.makeComputeCommandEncoder() else {
                throw NativeMetalRuntimeError.commandBuffer("no compute encoder")
            }
            do {
                try encode(
                    encoder, variant: variant, rows: rows, columns: columns,
                    packed: weights, packedOffset: 0, scales: grid, scaleOffset: 0,
                    scaleLayout: scaleLayout, input: x, inputOffset: 0,
                    inputElement: inputElement, output: y, outputOffset: 0,
                    outputElement: outputElement)
            } catch {
                encoder.endEncoding()
                throw error
            }
            encoder.endEncoding()
            try Self.commitAndWait(buffer)
            switch outputElement {
            case .bfloat16:
                let out = y.contents().bindMemory(to: UInt16.self, capacity: rows)
                return (0..<rows).map { Float(bitPattern: UInt32(out[$0]) << 16) }
            case .float32:
                let out = y.contents().bindMemory(to: Float.self, capacity: rows)
                return Array(UnsafeBufferPointer(start: out, count: rows))
            }
        }
    }

    /// ``product(packed:scales:scaleLayout:rows:columns:input:inputElement:outputElement:variant:)``
    /// for two weights in one paired dispatch, for the tests.
    func pairProduct(
        first: (packed: [UInt8], scales: [UInt8], rows: Int),
        second: (packed: [UInt8], scales: [UInt8], rows: Int),
        scaleLayout: ScaleLayout, columns: Int, input: [Float], inputElement: Element,
        outputElement: Element, variant: Variant? = nil
    ) throws -> (first: [Float], second: [Float]) {
        precondition(input.count == columns)
        return try autoreleasepool {
            let device = runtime.device
            func buffer(_ bytes: [UInt8]) throws -> MTLBuffer {
                guard let made = bytes.withUnsafeBytes({
                    device.makeBuffer(
                        bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
                }) else { throw NativeMetalRuntimeError.allocation("a test product", bytes.count) }
                return made
            }
            let x = try buffer(
                inputElement == .bfloat16
                    ? input.map(Self.bfloat16Bits).withUnsafeBytes { [UInt8]($0) }
                    : input.withUnsafeBytes { [UInt8]($0) })
            func weight(_ part: (packed: [UInt8], scales: [UInt8], rows: Int)) throws -> PairedWeight {
                guard let y = device.makeBuffer(
                    length: part.rows * outputElement.size, options: .storageModeShared)
                else { throw NativeMetalRuntimeError.allocation("a test product", part.rows) }
                return PairedWeight(
                    rows: part.rows, packed: try buffer(part.packed), packedOffset: 0,
                    scales: try buffer(part.scales), scaleOffset: 0, output: y, outputOffset: 0)
            }
            let a = try weight(first)
            let b = try weight(second)
            let buffer = try makeCommandBuffer()
            guard let encoder = buffer.makeComputeCommandEncoder() else {
                throw NativeMetalRuntimeError.commandBuffer("no compute encoder")
            }
            do {
                try encodePair(
                    encoder, variant: variant, columns: columns, first: a, second: b,
                    scaleLayout: scaleLayout, input: x, inputOffset: 0,
                    inputElement: inputElement, outputElement: outputElement)
            } catch {
                encoder.endEncoding()
                throw error
            }
            encoder.endEncoding()
            try Self.commitAndWait(buffer)
            func read(_ weight: PairedWeight) -> [Float] {
                switch outputElement {
                case .bfloat16:
                    let out = weight.output.contents().bindMemory(to: UInt16.self, capacity: weight.rows)
                    return (0..<weight.rows).map { Float(bitPattern: UInt32(out[$0]) << 16) }
                case .float32:
                    let out = weight.output.contents().bindMemory(to: Float.self, capacity: weight.rows)
                    return Array(UnsafeBufferPointer(start: out, count: weight.rows))
                }
            }
            return (read(a), read(b))
        }
    }

    /// Host-array multi-row product helper for tests (`inputs` has `M in 2...4` rows).
    func multiRowProduct(
        packed: [UInt8], scales: [UInt8], scaleLayout: ScaleLayout, rows: Int, columns: Int,
        inputs: [[Float]], inputElement: Element, outputElement: Element, variant: Variant? = nil
    ) throws -> [[Float]] {
        let batch = inputs.count
        precondition(Self.multiRowCounts.contains(batch))
        precondition(packed.count == rows * columns)
        precondition(inputs.allSatisfy { $0.count == columns })
        return try autoreleasepool {
            let device = runtime.device
            guard let weights = device.makeBuffer(length: packed.count, options: .storageModeShared),
                let grid = device.makeBuffer(length: scales.count, options: .storageModeShared),
                let x = device.makeBuffer(
                    length: batch * columns * inputElement.size, options: .storageModeShared),
                let y = device.makeBuffer(
                    length: batch * rows * outputElement.size, options: .storageModeShared)
            else { throw NativeMetalRuntimeError.allocation("a multi-row test product", rows * columns) }
            packed.withUnsafeBytes {
                weights.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
            scales.withUnsafeBytes {
                grid.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
            let flatIn = inputs.flatMap { $0 }
            switch inputElement {
            case .bfloat16:
                let bits = flatIn.map(Self.bfloat16Bits)
                bits.withUnsafeBytes {
                    x.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
                }
            case .float32:
                flatIn.withUnsafeBytes {
                    x.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
                }
            }
            let buffer = try makeCommandBuffer()
            guard let encoder = buffer.makeComputeCommandEncoder() else {
                throw NativeMetalRuntimeError.commandBuffer("no compute encoder")
            }
            do {
                try encodeMultiRow(
                    encoder, variant: variant, rows: rows, columns: columns, batch: batch,
                    packed: weights, packedOffset: 0, scales: grid, scaleOffset: 0,
                    scaleLayout: scaleLayout, input: x, inputOffset: 0,
                    inputElement: inputElement, output: y, outputOffset: 0,
                    outputElement: outputElement)
            } catch {
                encoder.endEncoding()
                throw error
            }
            encoder.endEncoding()
            try Self.commitAndWait(buffer)
            switch outputElement {
            case .bfloat16:
                let out = y.contents().bindMemory(to: UInt16.self, capacity: batch * rows)
                return (0..<batch).map { m in
                    (0..<rows).map { Float(bitPattern: UInt32(out[m * rows + $0]) << 16) }
                }
            case .float32:
                let out = y.contents().bindMemory(to: Float.self, capacity: batch * rows)
                return (0..<batch).map { m in
                    Array(UnsafeBufferPointer(start: out + m * rows, count: rows))
                }
            }
        }
    }

    /// `value` rounded to bfloat16, to nearest with ties to even.
    static func bfloat16Bits(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        if value.isNaN { return UInt16(bits >> 16) | 0x40 }
        let rounded = bits &+ 0x7FFF &+ ((bits >> 16) & 1)
        return UInt16(rounded >> 16)
    }

    static let kernelTemplate = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        using namespace metal;

        // Four E4M3FN codes of a little-endian word as 2^-8 times their
        // values, in order: the sign and the seven low bits of each byte
        // become a half's sign and its exponent-and-mantissa field, which is
        // exact for every finite code, subnormals included.
        inline float4 v41f8_e4m3x4(uint w) {
            const uint lo = ((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8);
            const uint hi = ((w & 0x7F007F00u) >> 1) | (w & 0x80008000u);
            const float2 a = float2(as_type<half2>(lo));
            const float2 b = float2(as_type<half2>(hi));
            return float4(a.x, b.x, a.y, b.y);
        }

        // MLX's fp8_e8m0 -> float.
        inline float v41f8_e8m0(uchar bits) {
            return as_type<float>(bits == 0 ? 0x400000u : (uint(bits) << 23));
        }

        template <typename TX, int VPL> struct V41F8Input;

        template <int VPL> struct V41F8Input<bfloat, VPL> {
            static inline void load(const device bfloat* x, uint k, thread float4* xv) {
                const device uint4* p = (const device uint4*)(x + k);
                for (int j = 0; j < VPL / 8; j++) {
                    const uint4 q = p[j];
                    xv[2 * j] = float4(
                        as_type<float>(q.x << 16), as_type<float>(q.x & 0xFFFF0000u),
                        as_type<float>(q.y << 16), as_type<float>(q.y & 0xFFFF0000u));
                    xv[2 * j + 1] = float4(
                        as_type<float>(q.z << 16), as_type<float>(q.z & 0xFFFF0000u),
                        as_type<float>(q.w << 16), as_type<float>(q.w & 0xFFFF0000u));
                }
            }
        };

        template <int VPL> struct V41F8Input<float, VPL> {
            static inline void load(const device float* x, uint k, thread float4* xv) {
                const device float4* p = (const device float4*)(x + k);
                for (int j = 0; j < VPL / 4; j++) {
                    xv[j] = p[j];
                }
            }
        };

        template <int VPL>
        inline void v41f8_load_w(const device uchar* p, thread uint* out) {
            if (VPL == 8) {
                const uint2 q = *(const device uint2*)p;
                out[0] = q.x;
                out[1] = q.y;
            } else {
                for (int j = 0; j < VPL / 16; j++) {
                    const uint4 q = ((const device uint4*)p)[j];
                    out[4 * j] = q.x;
                    out[4 * j + 1] = q.y;
                    out[4 * j + 2] = q.z;
                    out[4 * j + 3] = q.w;
                }
            }
        }

        // y[N] = W[N, K] x[K] for the rows of threadgroup `tg`. W: E4M3FN
        // rows of K bytes; scales: E8M0, row `row >> scale_row_shift` of
        // K / 32 bytes. K % 32 == 0; W, x 16-byte aligned. Threadgroups
        // ceil(N / (RPS * SGR)), threads 32 * SGR * KS.
        template <typename TX, typename TY, int RPS, int SGR, int KS, int VPL>
        inline void v41f8_qmv_rows(
            device const uchar* w, device const uchar* scales, device const TX* x,
            device TY* y, uint K, uint N, uint scale_row_shift,
            uint tg, uint sg, uint lane, threadgroup float* partial)
        {
            const uint rg = sg % SGR;
            const uint ks = sg / SGR;
            const uint row0 = (tg * SGR + rg) * RPS;
            const uint groups = K >> 5;

            const device uchar* wr[RPS];
            const device uchar* sr[RPS];
            for (int r = 0; r < RPS; r++) {
                const uint row = min(row0 + uint(r), N - 1u);
                wr[r] = w + row * K;
                sr[r] = scales + (row >> scale_row_shift) * groups;
            }

            float acc[RPS];
            for (int r = 0; r < RPS; r++) {
                acc[r] = 0.0f;
            }

            constexpr uint stride = 32u * VPL * KS;
            for (uint k = (ks * 32u + lane) * VPL; k < K; k += stride) {
                uint wv[RPS][VPL / 4];
                for (int r = 0; r < RPS; r++) {
                    v41f8_load_w<VPL>(wr[r] + k, wv[r]);
                }
                float4 xv[VPL / 4];
                V41F8Input<TX, VPL>::load(x, k, xv);
                const uint g = k >> 5;
                for (int r = 0; r < RPS; r++) {
                    float p = 0.0f;
                    for (int j = 0; j < VPL / 4; j++) {
                        p += dot(v41f8_e4m3x4(wv[r][j]), xv[j]);
                    }
                    acc[r] += (p * 256.0f) * v41f8_e8m0(sr[r][g]);
                }
            }

            for (int r = 0; r < RPS; r++) {
                acc[r] = simd_sum(acc[r]);
            }
            if (KS == 1) {
                if (lane == 0) {
                    for (int r = 0; r < RPS; r++) {
                        if (row0 + uint(r) < N) {
                            y[row0 + uint(r)] = static_cast<TY>(acc[r]);
                        }
                    }
                }
                return;
            }
            if (lane == 0) {
                for (int r = 0; r < RPS; r++) {
                    partial[(ks * SGR + rg) * RPS + uint(r)] = acc[r];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ks == 0 && lane < uint(RPS)) {
                float total = partial[rg * RPS + lane];
                for (uint s = 1; s < uint(KS); s++) {
                    total += partial[(s * SGR + rg) * RPS + lane];
                }
                if (row0 + lane < N) {
                    y[row0 + lane] = static_cast<TY>(total);
                }
            }
        }

        template <typename TX, typename TY, int RPS, int SGR, int KS, int VPL>
        [[kernel]] void v41f8_qmv(
            device const uchar* w [[buffer(0)]],
            device const uchar* scales [[buffer(1)]],
            device const TX* x [[buffer(2)]],
            device TY* y [[buffer(3)]],
            constant uint& K [[buffer(4)]],
            constant uint& N [[buffer(5)]],
            constant uint& scale_row_shift [[buffer(6)]],
            uint tg [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            threadgroup float partial[KS * SGR * RPS];
            v41f8_qmv_rows<TX, TY, RPS, SGR, KS, VPL>(
                w, scales, x, y, K, N, scale_row_shift, tg, sg, lane, partial);
        }

        // Two products of one input in one dispatch: the first `tg0`
        // threadgroups compute y = W x, the rest y2 = W2 x. Each row is
        // computed as the single product computes it.
        template <typename TX, typename TY, int RPS, int SGR, int KS, int VPL>
        [[kernel]] void v41f8_qmv2(
            device const uchar* w [[buffer(0)]],
            device const uchar* scales [[buffer(1)]],
            device const TX* x [[buffer(2)]],
            device TY* y [[buffer(3)]],
            constant uint& K [[buffer(4)]],
            constant uint& N [[buffer(5)]],
            constant uint& scale_row_shift [[buffer(6)]],
            device const uchar* w2 [[buffer(7)]],
            device const uchar* scales2 [[buffer(8)]],
            device TY* y2 [[buffer(9)]],
            constant uint& N2 [[buffer(10)]],
            uint tg [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            threadgroup float partial[KS * SGR * RPS];
            const uint tg0 = (N + uint(RPS * SGR) - 1u) / uint(RPS * SGR);
            if (tg < tg0) {
                v41f8_qmv_rows<TX, TY, RPS, SGR, KS, VPL>(
                    w, scales, x, y, K, N, scale_row_shift, tg, sg, lane, partial);
            } else {
                v41f8_qmv_rows<TX, TY, RPS, SGR, KS, VPL>(
                    w2, scales2, x, y2, K, N2, scale_row_shift, tg - tg0, sg, lane, partial);
            }
        }
        """

    /// Multi-row (`M in 2...4`) Block-FP8 QMV template: loads each weight tile
    /// and decodes its E4M3 codes + E8M0 scale ONCE across all `M` rows, while
    /// maintaining `M` independent float32 accumulators in the EXACT left-to-right
    /// K-reduction order of `v41f8_qmv_rows` (`0` bit diffs).
    static let multiRowKernelTemplate = """
        template <typename TX, typename TY, int RPS, int SGR, int KS, int VPL, int M>
        inline void v41f8_qmv_rows_m(
            device const uchar* w, device const uchar* scales, device const TX* x,
            device TY* y, uint K, uint N, uint scale_row_shift,
            uint tg, uint sg, uint lane, threadgroup float* partial)
        {
            const uint rg = sg % SGR;
            const uint ks = sg / SGR;
            const uint row0 = (tg * SGR + rg) * RPS;
            const uint groups = K >> 5;

            const device uchar* wr[RPS];
            const device uchar* sr[RPS];
            for (int r = 0; r < RPS; r++) {
                const uint row = min(row0 + uint(r), N - 1u);
                wr[r] = w + row * K;
                sr[r] = scales + (row >> scale_row_shift) * groups;
            }

            float acc[M][RPS];
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; m++) {
                for (int r = 0; r < RPS; r++) {
                    acc[m][r] = 0.0f;
                }
            }

            constexpr uint stride = 32u * VPL * KS;
            for (uint k = (ks * 32u + lane) * VPL; k < K; k += stride) {
                float4 xv[M][VPL / 4];
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; m++) {
                    V41F8Input<TX, VPL>::load(x + ulong(m) * ulong(K), k, xv[m]);
                }
                const uint g = k >> 5;
                for (int r = 0; r < RPS; r++) {
                    uint wv[VPL / 4];
                    v41f8_load_w<VPL>(wr[r] + k, wv);
                    float4 wf[VPL / 4];
                    for (int j = 0; j < VPL / 4; j++) {
                        wf[j] = v41f8_e4m3x4(wv[j]);
                    }
                    const float sc = v41f8_e8m0(sr[r][g]);
                    #pragma clang loop unroll(full)
                    for (int m = 0; m < M; m++) {
                        float p = 0.0f;
                        for (int j = 0; j < VPL / 4; j++) {
                            p += dot(wf[j], xv[m][j]);
                        }
                        acc[m][r] += (p * 256.0f) * sc;
                    }
                }
            }

            #pragma clang loop unroll(full)
            for (int m = 0; m < M; m++) {
                for (int r = 0; r < RPS; r++) {
                    acc[m][r] = simd_sum(acc[m][r]);
                }
            }
            if (KS == 1) {
                if (lane == 0) {
                    #pragma clang loop unroll(full)
                    for (int m = 0; m < M; m++) {
                        device TY* ym = y + ulong(m) * ulong(N);
                        for (int r = 0; r < RPS; r++) {
                            if (row0 + uint(r) < N) {
                                ym[row0 + uint(r)] = static_cast<TY>(acc[m][r]);
                            }
                        }
                    }
                }
                return;
            }
            constexpr uint slice_stride = uint(KS * SGR * RPS);
            if (lane == 0) {
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; m++) {
                    for (int r = 0; r < RPS; r++) {
                        partial[uint(m) * slice_stride + (ks * SGR + rg) * RPS + uint(r)] = acc[m][r];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ks == 0 && lane < uint(RPS)) {
                #pragma clang loop unroll(full)
                for (int m = 0; m < M; m++) {
                    const uint base = uint(m) * slice_stride;
                    float total = partial[base + rg * RPS + lane];
                    for (uint s = 1; s < uint(KS); s++) {
                        total += partial[base + (s * SGR + rg) * RPS + lane];
                    }
                    if (row0 + lane < N) {
                        y[ulong(m) * ulong(N) + row0 + lane] = static_cast<TY>(total);
                    }
                }
            }
        }

        template <typename TX, typename TY, int RPS, int SGR, int KS, int VPL, int M>
        [[kernel]] void v41f8_qmv_m(
            device const uchar* w [[buffer(0)]],
            device const uchar* scales [[buffer(1)]],
            device const TX* x [[buffer(2)]],
            device TY* y [[buffer(3)]],
            constant uint& K [[buffer(4)]],
            constant uint& N [[buffer(5)]],
            constant uint& scale_row_shift [[buffer(6)]],
            uint tg [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            threadgroup float partial[M * KS * SGR * RPS];
            v41f8_qmv_rows_m<TX, TY, RPS, SGR, KS, VPL, M>(
                w, scales, x, y, K, N, scale_row_shift, tg, sg, lane, partial);
        }

        template <typename TX, typename TY, int RPS, int SGR, int KS, int VPL, int M>
        [[kernel]] void v41f8_qmv2_m(
            device const uchar* w [[buffer(0)]],
            device const uchar* scales [[buffer(1)]],
            device const TX* x [[buffer(2)]],
            device TY* y [[buffer(3)]],
            constant uint& K [[buffer(4)]],
            constant uint& N [[buffer(5)]],
            constant uint& scale_row_shift [[buffer(6)]],
            device const uchar* w2 [[buffer(7)]],
            device const uchar* scales2 [[buffer(8)]],
            device TY* y2 [[buffer(9)]],
            constant uint& N2 [[buffer(10)]],
            uint tg [[threadgroup_position_in_grid]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            threadgroup float partial[M * KS * SGR * RPS];
            const uint tg0 = (N + uint(RPS * SGR) - 1u) / uint(RPS * SGR);
            if (tg < tg0) {
                v41f8_qmv_rows_m<TX, TY, RPS, SGR, KS, VPL, M>(
                    w, scales, x, y, K, N, scale_row_shift, tg, sg, lane, partial);
            } else {
                v41f8_qmv_rows_m<TX, TY, RPS, SGR, KS, VPL, M>(
                    w2, scales2, x, y2, K, N2, scale_row_shift, tg - tg0, sg, lane, partial);
            }
        }
        """
}

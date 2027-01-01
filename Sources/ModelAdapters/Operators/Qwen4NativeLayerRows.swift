import Foundation
import MLX
import MLXBridge
import Metal

/// A verify pass's rows through a ``Qwen4NativeLayer``: up to
/// ``Qwen4NativeLayerRowsKernels/maximumRows`` rows at consecutive positions
/// in one run of the layer, each weight read and unpacked once for all of
/// them, every row computed as the one-row pass computes it at its position
/// (``Qwen4NativeLayerRowsKernels``).
///
/// The layer runs in three parts: the front (the attention half, the MLP
/// mixer, the router and every row's top `k`), then the routed experts of
/// the rows' union, in one or more runs over the experts the pass binds
/// (``encodeRowsExperts(_:rows:first:count:)``), then the combine (the
/// shared expert's down, each row's weighted sum, the update).
extension Qwen4NativeLayer {

    /// The activations of a verify pass's rows, shared by its layers as
    /// ``Workspace`` is by a step's.
    final class RowsWorkspace {
        let rows: Int
        let hidden: [MTLBuffer]
        let hiddenMid: MTLBuffer
        let normedA: MTLBuffer
        let normedF: MTLBuffer
        let lowA: MTLBuffer
        let lowF: MTLBuffer
        let mixedA: MTLBuffer
        let mixedF: MTLBuffer
        let sharedAct: MTLBuffer
        let sharedGateLogit: MTLBuffer
        let act: MTLBuffer
        /// Float32, each (row, slot)'s routed down.
        let downOut: MTLBuffer
        let z: MTLBuffer
        let gatedNormed: MTLBuffer
        let qkvi: MTLBuffer?
        let queries: MTLBuffer?
        let idxQ: MTLBuffer?
        let selectedGroups: MTLBuffer?
        let partM: MTLBuffer?
        let partL: MTLBuffer?
        let partO: MTLBuffer?
        let gated: MTLBuffer?
        let bytes: Int

        init(
            device: MTLDevice, shape s: Shape, attention ag: Qwen4SparseAttentionGeometry?,
            rows: Int, activationBytes e: Int,
            bufferOptions: MTLResourceOptions = .storageModeShared,
            scratchOptions: MTLResourceOptions? = nil
        ) throws {
            var total = 0
            let scratch = scratchOptions ?? bufferOptions
            func shared(_ bytes: Int) throws -> MTLBuffer {
                guard let b = device.makeBuffer(length: Swift.max(16, bytes), options: bufferOptions) else {
                    throw Qwen4Error.unsupportedArchitecture("native rows: no buffer of \(bytes) B")
                }
                total += b.length
                return b
            }
            func buffer(_ bytes: Int) throws -> MTLBuffer {
                guard let b = device.makeBuffer(length: Swift.max(16, bytes), options: scratch) else {
                    throw Qwen4Error.unsupportedArchitecture("native rows: no buffer of \(bytes) B")
                }
                total += b.length
                return b
            }
            let n = rows
            let width = s.streams * s.hidden
            let g = s.gatedDeltaNet
            let mixRows = s.lowRank + s.streams
            self.rows = rows
            hidden = [try shared(n * e * width), try shared(n * e * width)]
            hiddenMid = try buffer(n * e * width)
            normedA = try buffer(n * e * width)
            normedF = try buffer(n * e * width)
            lowA = try buffer(n * e * mixRows)
            lowF = try buffer(n * e * mixRows)
            mixedA = try buffer(n * e * s.hidden)
            mixedF = try buffer(n * e * s.hidden)
            sharedAct = try buffer(n * e * s.sharedIntermediate)
            sharedGateLogit = try buffer(n * e)
            act = try buffer(n * e * s.topK * s.expertIntermediate)
            downOut = try buffer(n * 4 * s.topK * s.hidden)
            z = try buffer(n * e * g.valueDim)
            gatedNormed = try buffer(n * e * g.valueDim)
            if let ag {
                let queryWidth = ag.heads * ag.headDimension
                qkvi = try buffer(n * e * Workspace.inRows(ag))
                queries = try buffer(n * e * queryWidth)
                idxQ = try buffer(n * e * ag.indexerHeads * ag.indexerHeadDimension)
                selectedGroups = try shared(n * 4 * ag.groupBudget)
                partM = try buffer(n * 4 * ag.heads * attentionChunks)
                partL = try buffer(n * 4 * ag.heads * attentionChunks)
                partO = try buffer(n * 4 * ag.heads * attentionChunks * ag.headDimension)
                gated = try buffer(n * e * queryWidth)
            } else {
                qkvi = nil
                queries = nil
                idxQ = nil
                selectedGroups = nil
                partM = nil
                partL = nil
                partO = nil
                gated = nil
            }
            bytes = total
            guard total == Self.bytes(shape: s, attention: ag, rows: rows, activationBytes: e) else {
                throw Qwen4Error.unsupportedArchitecture(
                    "native rows: the workspace made \(total) B; bytes(shape:attention:rows:activationBytes:) "
                        + "prices \(Self.bytes(shape: s, attention: ag, rows: rows, activationBytes: e))")
            }
        }

        static func bytes(shape s: Shape, attention ag: Qwen4SparseAttentionGeometry?, rows n: Int, activationBytes e: Int = 2)
            -> Int
        {
            func b(_ bytes: Int) -> Int { Swift.max(16, bytes) }
            let width = s.streams * s.hidden
            let g = s.gatedDeltaNet
            let mixRows = s.lowRank + s.streams
            var total = 5 * b(n * e * width) + 2 * b(n * e * mixRows) + 2 * b(n * e * s.hidden)
                + b(n * e * s.sharedIntermediate) + b(n * e) + b(n * e * s.topK * s.expertIntermediate)
                + b(n * 4 * s.topK * s.hidden) + 2 * b(n * e * g.valueDim)
            if let ag {
                let queryWidth = ag.heads * ag.headDimension
                total += b(n * e * Workspace.inRows(ag)) + 2 * b(n * e * queryWidth)
                    + b(n * e * ag.indexerHeads * ag.indexerHeadDimension)
                    + b(n * 4 * ag.groupBudget)
                    + 2 * b(n * 4 * ag.heads * attentionChunks) + b(n * 4 * ag.heads * attentionChunks * ag.headDimension)
            }
            return total
        }

        /// Every Metal buffer owned by this rows workspace (for static residency registration).
        var allBuffers: [MTLBuffer] {
            var list: [MTLBuffer] = hidden + [
                hiddenMid, normedA, normedF, lowA, lowF, mixedA, mixedF, sharedAct, sharedGateLogit,
                act, downOut, z, gatedNormed,
            ]
            if let qkvi, let queries, let idxQ, let selectedGroups, let partM, let partL, let partO, let gated {
                list += [qkvi, queries, idxQ, selectedGroups, partM, partL, partO, gated]
            }
            return list
        }
    }

    /// Where each of a layer's own values for several rows lies in its rows
    /// buffer, each at a multiple of 256 bytes: every row's router logits,
    /// ids and weights, the union entries; a Gated DeltaNet layer's
    /// convolution outputs, raw inputs and gates of every row, which a
    /// rollback replays from; a sparse-attention layer's rotary tables,
    /// keys, values and group keys of every row. Whole pages.
    struct RowsLayout {
        var logits = 0, ids = 0, routeWeights = 0, entries = 0
        var convRows = 0, rawRows = 0, beta = 0, decay = 0
        var rope = 0, newKeys = 0, newValues = 0, groupKeys = 0, rawKeys = 0
        let ropeBytes: Int
        let length: Int

        init(shape s: Shape, rows n: Int, activationBytes e: Int) {
            let page = Int(getpagesize())
            var end = 0
            func take(_ bytes: Int) -> Int {
                let start = end
                end = (end + Swift.max(16, bytes) + 255) / 256 * 256
                return start
            }
            logits = take(n * e * s.experts)
            ids = take(n * 4 * s.topK)
            routeWeights = take(n * e * s.topK)
            entries = take(n * s.topK * 4 * Qwen4NativeLayerRowsKernels.entryInts)
            if let ag = s.sparseAttention {
                let kv = ag.keyValueHeads * ag.headDimension
                ropeBytes = 4 * 4 * (ag.rotaryDimension / 2)
                rope = take(n * ropeBytes)
                newKeys = take(n * e * kv)
                newValues = take(n * e * kv)
                groupKeys = take(n * e * ag.indexerHeadDimension)
                // Holds up to `compressRatio - 1` pre-existing raw keys from the
                // open group followed by all `n` verify rows' raw keys without
                // wrap-around overwrite when `n > compressRatio`.
                rawKeys = take((ag.compressRatio - 1 + n) * e * ag.indexerHeadDimension)
            } else {
                let g = s.gatedDeltaNet
                ropeBytes = 0
                convRows = take(n * e * g.convChannels)
                rawRows = take(n * e * g.convChannels)
                beta = take(n * 4 * g.valueHeads)
                decay = take(n * 4 * g.valueHeads)
            }
            length = (end + page - 1) / page * page
        }
    }

    /// A layer's rows: its buffer (``RowsLayout``), the shared workspace,
    /// the streams it reads and writes, its pipelines by name and row
    /// count, and a sparse-attention layer's parameters for each row.
    final class Rows {
        let workspace: RowsWorkspace
        let buffer: MTLBuffer
        let layout: RowsLayout
        var hiddenIn: Ref
        var hiddenOut: MTLBuffer
        /// `name/rows`.
        var pipelines = [String: MTLComputePipelineState]()
        /// Pipeline keys (`name/rows`) compiled against the dedicated
        /// 1-row-per-simdgroup (`*_1r`) single-read 3/4-bit entrypoints.
        var oneRowPipelines = Set<String>()
        /// The routed-expert row groups a gate and up threadgroup takes:
        /// what the pipeline holds, capped at 4 (256 threads/TG, 32 tiles at
        /// I = 512).
        var expertRowGroups = 1
        /// The routed-expert row groups a pair-deduplicated gate and up
        /// threadgroup takes (4 output rows per simdgroup, capped at 4).
        var expertPairRowGroups = 1
        /// A sparse-attention layer: each row's parameters (its position,
        /// chunks and group), set by ``setCacheRows(_:rows:)``.
        var rowParameters = [Parameters]()
        /// Whether any row in the current batch is at or past `firstSelectingPosition`.
        var anySelecting = false
        /// Whether `M = 5...8` dense projections use the `simdgroup_matrix` /
        /// `.apple10` NAX pipelines (`q4n_*_rows_mma`) instead of scalar `qmv`.
        var usesMMAFor5To8 = false
        /// Which `M = 5...8` matmul path was actually compiled (`qmv`, `mma`, or `nax`).
        var activeRowsMatmulMode: Qwen4NativeRowsMatmulMode = .qmv

        init(workspace: RowsWorkspace, buffer: MTLBuffer, layout: RowsLayout, hiddenIn: Ref, hiddenOut: MTLBuffer) {
            self.workspace = workspace
            self.buffer = buffer
            self.layout = layout
            self.hiddenIn = hiddenIn
            self.hiddenOut = hiddenOut
            self.rowParameters.reserveCapacity(workspace.rows)
        }

        func ref(_ offset: Int, row: Int = 0, rowBytes: Int = 0) -> Ref {
            Ref(buffer, offset: offset + row * rowBytes)
        }
    }

    /// Bytes of a layer's rows buffer.
    static func rowsBytes(shape s: Shape, rows n: Int, activationBytes e: Int = 2) -> Int {
        RowsLayout(shape: s, rows: n, activationBytes: e).length
    }

    /// The layer's rows buffer and its rows pipelines for 1 to
    /// `workspace.rows` rows (1 for a rollback's replay of one kept row).
    func makeRows(workspace: RowsWorkspace, hiddenIn: Ref, hiddenOut: MTLBuffer) throws {
        let e = kernels.activationBytes
        let layout = RowsLayout(shape: shape, rows: workspace.rows, activationBytes: e)
        guard let buffer = device.makeBuffer(length: layout.length, options: kernels.sharedBufferOptions) else {
            throw Qwen4Error.unsupportedArchitecture("native rows: no buffer of \(layout.length) B")
        }
        let made = Rows(workspace: workspace, buffer: buffer, layout: layout, hiddenIn: hiddenIn, hiddenOut: hiddenOut)
        let isBF16 = kernels.activationBytes == 2
        func is34(_ bits: Int) -> Bool { bits == 3 || bits == 4 }
        func isUniform34(_ m: Matrix) -> Bool {
            let b0 = m.partQuant(0).0
            return is34(b0) && m.partQuant(1).0 == b0 && m.partQuant(2).0 == b0 && m.partQuant(3).0 == b0
        }
        let downKAligned = ((shape.streams * shape.hidden) / 8) % 512 == 0
        let upKAligned = shape.lowRank % 512 == 0
        let inKAligned = shape.hidden % 512 == 0
        let outKAligned = (Int(attention.vDim) / 2) % 512 == 0
        func bg(_ m: Matrix) -> (Int, Int) { (m.bits, m.groupSize) }
        for n in 1...workspace.rows {
            func add(
                _ key: String, _ name: String, _ a: (Int, Int),
                _ b: (Int, Int) = (8, 64), _ c: (Int, Int) = (8, 64), _ d: (Int, Int) = (8, 64),
                aligned: Bool = true
            ) throws {
                made.pipelines["\(key)/\(n)"] = try kernels.specializedRows(
                    name, a, b, c, d, rows: n, aligned: aligned)
            }
            func addOneRowOrFallback(
                _ key: String, _ baseName: String, _ oneRowName: String, _ eligible: Bool, _ minThreads: Int,
                _ a: (Int, Int), _ b: (Int, Int) = (8, 64), _ c: (Int, Int) = (8, 64), _ d: (Int, Int) = (8, 64),
                aligned: Bool = true
            ) throws {
                if eligible {
                    let pipe = try kernels.specializedRows(oneRowName, a, b, c, d, rows: n, aligned: aligned)
                    if pipe.maxTotalThreadsPerThreadgroup >= minThreads {
                        made.pipelines["\(key)/\(n)"] = pipe
                        made.oneRowPipelines.insert("\(key)/\(n)")
                        return
                    }
                }
                try add(key, baseName, a, b, c, d, aligned: aligned)
            }
            try add("q4n_stream_norms_rows", "q4n_stream_norms_rows", (8, 64))
            try addOneRowOrFallback(
                "q4n_mixer_down_rows/attention", "q4n_mixer_down_rows", "q4n_mixer_down_rows_1r",
                isBF16 && n >= 3 && downKAligned
                    && is34(attentionDown.partQuant(0).0)
                    && attentionDown.partQuant(0).0 == attentionDown.partQuant(1).0,
                256, attentionDown.partQuant(0), attentionDown.partQuant(1),
                aligned: attentionDown.isPacked2ByteAligned)
            try addOneRowOrFallback(
                "q4n_mixer_up_rows/attention", "q4n_mixer_up_rows", "q4n_mixer_up_rows_1r",
                isBF16 && n >= 3 && upKAligned && is34(attentionUp.bits),
                128 * shape.streams, bg(attentionUp),
                aligned: attentionUp.isPacked2ByteAligned)
            try addOneRowOrFallback(
                "q4n_mixer_down_rows/feedForward", "q4n_mixer_down_rows", "q4n_mixer_down_rows_1r",
                isBF16 && n >= 3 && downKAligned
                    && is34(feedForwardDown.partQuant(0).0)
                    && feedForwardDown.partQuant(0).0 == feedForwardDown.partQuant(1).0,
                256, feedForwardDown.partQuant(0), feedForwardDown.partQuant(1),
                aligned: feedForwardDown.isPacked2ByteAligned)
            try addOneRowOrFallback(
                "q4n_mixer_up_rows/feedForward", "q4n_mixer_up_rows", "q4n_mixer_up_rows_1r",
                isBF16 && n >= 3 && upKAligned && is34(feedForwardUp.bits),
                128 * shape.streams, bg(feedForwardUp),
                aligned: feedForwardUp.isPacked2ByteAligned)
            if let part = gatedDeltaNetPart {
                try addOneRowOrFallback(
                    "q4n_gdn_in_rows", "q4n_gdn_in_rows", "q4n_gdn_in_rows_1r",
                    isBF16 && n >= 3 && inKAligned && isUniform34(part.inProjection),
                    256, part.inProjection.partQuant(0), part.inProjection.partQuant(1),
                    part.inProjection.partQuant(2), part.inProjection.partQuant(3),
                    aligned: part.inProjection.isPacked2ByteAligned)
                try add("q4n_gdn_recurrence_rows", "q4n_gdn_recurrence_rows", (8, 64))
                try addOneRowOrFallback(
                    "q4n_out_update_rows", "q4n_out_update_rows", "q4n_out_update_rows_1r",
                    isBF16 && n >= 3 && outKAligned && is34(part.outProjection.bits),
                    256, bg(part.outProjection),
                    aligned: part.outProjection.isPacked2ByteAligned)
            } else if let part = sparseAttentionPart {
                try addOneRowOrFallback(
                    "q4n_qsa_in_rows", "q4n_qsa_in_rows", "q4n_qsa_in_rows_1r",
                    isBF16 && n >= 3 && inKAligned && isUniform34(part.inProjection),
                    256, part.inProjection.partQuant(0), part.inProjection.partQuant(1),
                    part.inProjection.partQuant(2), part.inProjection.partQuant(3),
                    aligned: part.inProjection.isPacked2ByteAligned)
                try add("q4n_qsa_attend_rows", "q4n_qsa_attend_rows", (8, 64))
                try addOneRowOrFallback(
                    "q4n_out_update_rows", "q4n_out_update_rows", "q4n_out_update_rows_1r",
                    isBF16 && n >= 3 && outKAligned && is34(part.outProjection.bits),
                    256, bg(part.outProjection),
                    aligned: part.outProjection.isPacked2ByteAligned)
            }
            try add("q4n_router_shared_rows", "q4n_router_shared_rows",
                bg(sharedGate), bg(sharedExpertGate), bg(sharedUp),
                aligned: sharedGate.isPacked2ByteAligned && sharedExpertGate.isPacked2ByteAligned && sharedUp.isPacked2ByteAligned)
            try add("q4n_route_top_k_rows", "q4n_route_top_k_rows", (8, 64))
            try add("q4n_experts_combine_rows", "q4n_experts_combine_rows", bg(ownExperts.down), bg(sharedDown),
                aligned: sharedDown.isPacked2ByteAligned)
        }
        // Routed experts run as flattened pairs: singleton + pair gate/up
        // pipelines (overlapping with zero barrier) and one down pipeline.
        made.pipelines["q4n_experts_gate_up_rows"] = try kernels.specializedRows(
            "q4n_experts_gate_up_rows", bg(ownExperts.gate), bg(ownExperts.up), rows: 1,
            aligned: expertGate.isPacked2ByteAligned && expertUp.isPacked2ByteAligned)
        made.pipelines["q4n_experts_gate_up_rows_pair"] = try kernels.specializedRows(
            "q4n_experts_gate_up_rows_pair", bg(ownExperts.gate), bg(ownExperts.up), rows: 1,
            aligned: expertGate.isPacked2ByteAligned && expertUp.isPacked2ByteAligned)
        let downKernel =
            ([3, 4].contains(ownExperts.down.bits) && shape.expertIntermediate == 512)
            ? "q4n_experts_down_rows_512" : "q4n_experts_down_rows"
        made.pipelines["q4n_experts_down_rows"] = try kernels.specializedRows(
            downKernel, bg(ownExperts.down), (8, 64), rows: 1,
            aligned: expertDown.isPacked2ByteAligned)
        if sparseAttentionPart != nil {
            made.pipelines["q4n_qsa_idx_score_rows"] = try kernels.specializedRows(
                "q4n_qsa_idx_score_rows", (8, 64), (8, 64), rows: 1)
            made.pipelines["q4n_qsa_idx_select_rows"] = try kernels.specializedRows(
                "q4n_qsa_idx_select_rows", (8, 64), (8, 64), rows: 1)
            made.pipelines["q4n_qsa_attend_sparse_rows"] = try kernels.specializedRows(
                "q4n_qsa_attend_sparse_rows", (8, 64), (8, 64), rows: 1)
        }
        // The thread counts whose arithmetic the one-row kernels fix.
        let norms = Swift.min(1024, pipelines["q4n_stream_norms"]!.maxTotalThreadsPerThreadgroup)
        let n = workspace.rows
        func check(_ key: String, _ threads: Int) throws {
            guard made.pipelines[key]!.maxTotalThreadsPerThreadgroup >= threads else {
                throw Qwen4Error.unsupportedArchitecture(
                    "native rows: \(key) takes \(made.pipelines[key]!.maxTotalThreadsPerThreadgroup) threads, "
                        + "fewer than \(threads)")
            }
        }
        for rows in 1...n {
            try check("q4n_stream_norms_rows/\(rows)", norms)
            try check("q4n_mixer_down_rows/attention/\(rows)", 256 * mixerRowGroups)
            try check("q4n_mixer_down_rows/feedForward/\(rows)", 256 * mixerRowGroups)
            if kind == .gatedDeltaNet {
                try check("q4n_gdn_recurrence_rows/\(rows)", shape.gatedDeltaNet.valueHeadDim * 4)
            } else if let ag = shape.sparseAttention {
                try check("q4n_qsa_attend_rows/\(rows)", 32 * (ag.heads / ag.keyValueHeads))
            }
        }
        if let ag = shape.sparseAttention {
            try check("q4n_qsa_idx_select_rows", 256)
            try check("q4n_qsa_attend_sparse_rows", 32 * (ag.heads / ag.keyValueHeads))
        }
        try check("q4n_experts_down_rows", 256)
        made.expertRowGroups = Swift.max(
            1, Swift.min(4, made.pipelines["q4n_experts_gate_up_rows"]!.maxTotalThreadsPerThreadgroup / 64))
        try check("q4n_experts_gate_up_rows", 64 * made.expertRowGroups)
        made.expertPairRowGroups = Swift.max(
            1, Swift.min(4, made.pipelines["q4n_experts_gate_up_rows_pair"]!.maxTotalThreadsPerThreadgroup / 64))
        try check("q4n_experts_gate_up_rows_pair", 64 * made.expertPairRowGroups)
        let supportsMMAShape: Bool = {
            guard (shape.streams * shape.hidden) % 256 == 0,
                shape.lowRank % 32 == 0,
                shape.hidden % 32 == 0,
                shape.sharedIntermediate % 32 == 0,
                Self.downQuads == 2
            else { return false }
            if kind == .gatedDeltaNet {
                return shape.gatedDeltaNet.valueDim % 64 == 0
            } else if let ag = shape.sparseAttention {
                return (ag.heads * ag.headDimension) % 64 == 0
            }
            return false
        }()
        let requestedMode = kernels.resolvedRowsMatmulMode
        if n > Qwen4NativeLayerRowsKernels.defaultRows, supportsMMAShape, requestedMode != .qmv {
            func compileMMAPipelines(useNAX: Bool) throws {
                let minRow = Qwen4NativeLayerRowsKernels.defaultRows + 1
                var staged = [String: MTLComputePipelineState]()
                for rCount in minRow...n {
                    func addMMA(
                        _ key: String, _ name: String, _ a: (Int, Int),
                        _ b: (Int, Int) = (8, 64), _ c: (Int, Int) = (8, 64), _ d: (Int, Int) = (8, 64),
                        aligned: Bool = true
                    ) throws {
                        let pipe = useNAX
                            ? try kernels.specializedRowsNAX(name, a, b, c, d, rows: rCount, aligned: aligned)
                            : try kernels.specializedRows(name, a, b, c, d, rows: rCount, aligned: aligned)
                        staged["\(key)/\(rCount)"] = pipe
                    }
                    try addMMA("q4n_mixer_down_rows_mma/attention", "q4n_mixer_down_rows_mma",
                        attentionDown.partQuant(0), attentionDown.partQuant(1),
                        aligned: attentionDown.isPacked2ByteAligned)
                    try addMMA("q4n_mixer_up_rows_mma/attention", "q4n_mixer_up_rows_mma", bg(attentionUp),
                        aligned: attentionUp.isPacked2ByteAligned)
                    try addMMA("q4n_mixer_down_rows_mma/feedForward", "q4n_mixer_down_rows_mma",
                        feedForwardDown.partQuant(0), feedForwardDown.partQuant(1),
                        aligned: feedForwardDown.isPacked2ByteAligned)
                    try addMMA("q4n_mixer_up_rows_mma/feedForward", "q4n_mixer_up_rows_mma", bg(feedForwardUp),
                        aligned: feedForwardUp.isPacked2ByteAligned)
                    if let part = gatedDeltaNetPart {
                        try addMMA("q4n_gdn_in_rows_mma", "q4n_gdn_in_rows_mma",
                            part.inProjection.partQuant(0), part.inProjection.partQuant(1),
                            part.inProjection.partQuant(2), part.inProjection.partQuant(3),
                            aligned: part.inProjection.isPacked2ByteAligned)
                        try addMMA("q4n_out_update_rows_mma", "q4n_out_update_rows_mma", bg(part.outProjection),
                            aligned: part.outProjection.isPacked2ByteAligned)
                    } else if let part = sparseAttentionPart {
                        try addMMA("q4n_qsa_in_rows_mma", "q4n_qsa_in_rows_mma",
                            part.inProjection.partQuant(0), part.inProjection.partQuant(1),
                            part.inProjection.partQuant(2), part.inProjection.partQuant(3),
                            aligned: part.inProjection.isPacked2ByteAligned)
                        try addMMA("q4n_out_update_rows_mma", "q4n_out_update_rows_mma", bg(part.outProjection),
                            aligned: part.outProjection.isPacked2ByteAligned)
                    }
                    try addMMA("q4n_router_shared_rows_mma", "q4n_router_shared_rows_mma",
                        bg(sharedGate), bg(sharedExpertGate), bg(sharedUp),
                        aligned: sharedGate.isPacked2ByteAligned && sharedExpertGate.isPacked2ByteAligned && sharedUp.isPacked2ByteAligned)
                    try addMMA("q4n_experts_combine_rows_mma", "q4n_experts_combine_rows_mma",
                        bg(ownExperts.down), bg(sharedDown),
                        aligned: sharedDown.isPacked2ByteAligned)
                }
                for rCount in minRow...n {
                    let checks: [(String, Int)] = [
                        ("q4n_mixer_down_rows_mma/attention/\(rCount)", 256),
                        ("q4n_mixer_up_rows_mma/attention/\(rCount)", 32 * shape.streams),
                        ("q4n_mixer_down_rows_mma/feedForward/\(rCount)", 256),
                        ("q4n_mixer_up_rows_mma/feedForward/\(rCount)", 32 * shape.streams),
                        ("q4n_out_update_rows_mma/\(rCount)", 128),
                        ("q4n_router_shared_rows_mma/\(rCount)", 64),
                        ("q4n_experts_combine_rows_mma/\(rCount)", 32),
                        (kind == .gatedDeltaNet ? "q4n_gdn_in_rows_mma/\(rCount)" : "q4n_qsa_in_rows_mma/\(rCount)", 128),
                    ]
                    for (k, need) in checks {
                        guard staged[k]!.maxTotalThreadsPerThreadgroup >= need else {
                            throw Qwen4Error.unsupportedArchitecture(
                                "native rows mma: \(k) takes \(staged[k]!.maxTotalThreadsPerThreadgroup) threads, fewer than \(need)")
                        }
                    }
                }
                for (k, v) in staged { made.pipelines[k] = v }
            }
            if requestedMode == .nax {
                if kernels.driverConfig.rowsMatmulMode == .auto {
                    do {
                        try compileMMAPipelines(useNAX: true)
                        made.usesMMAFor5To8 = true
                        made.activeRowsMatmulMode = .nax
                    } catch {
                        // Cleanly degrade on devices/OS builds where Metal 4 NAX is unavailable.
                        made.usesMMAFor5To8 = false
                        made.activeRowsMatmulMode = .qmv
                    }
                } else {
                    try compileMMAPipelines(useNAX: true)
                    made.usesMMAFor5To8 = true
                    made.activeRowsMatmulMode = .nax
                }
            } else {
                try compileMMAPipelines(useNAX: false)
                made.usesMMAFor5To8 = true
                made.activeRowsMatmulMode = .mma
            }
        }
        if kind == .gatedDeltaNet {
            guard shape.gatedDeltaNet.convKernel <= 13 else {
                throw Qwen4Error.unsupportedArchitecture("native rows: a convolution of \(shape.gatedDeltaNet.convKernel) taps")
            }
        }
        rows = made
    }

    /// The cache a verify pass's `count` rows append to, as
    /// ``setCache(_:)`` sets it for one, and each row's rotary table and
    /// parameters.
    func setCacheRows(_ cache: Qwen4SparseAttentionCache, rows count: Int) throws {
        guard let rows, let part = sparseAttentionPart else {
            throw Qwen4Error.operatorInput("native rows: a sparse-attention cache for a layer without rows")
        }
        guard count >= 1 && count <= rows.workspace.rows else {
            throw Qwen4Error.operatorInput(
                "native rows: \(count) rows exceed rows workspace capacity \(rows.workspace.rows)")
        }
        let g = part.geometry
        let length = cache.length
        let lastPosition = length + count - 1
        let anySelecting = g.selects(at: lastPosition)
        try setCache(cache, requireGroupKeys: anySelecting)
        if let bits = cache.quantMode.quantBits {
            let gs = Qwen4KVQuantMode.groupSize(for: g.headDimension)
            let perKV = g.heads / g.keyValueHeads
            for name in ["q4n_qsa_attend_rows_q", "q4n_qsa_attend_sparse_rows_q"] {
                let key = "\(name)/\(bits)/\(gs)"
                if rows.pipelines[key] == nil {
                    let pipe = try kernels.specializedRows(name, (bits, gs), (8, 64), rows: 1)
                    guard pipe.maxTotalThreadsPerThreadgroup >= 32 * perKV else {
                        throw Qwen4Error.unsupportedArchitecture(
                            "native rows: \(key) takes \(pipe.maxTotalThreadsPerThreadgroup) threads, "
                                + "fewer than \(32 * perKV)")
                    }
                    rows.pipelines[key] = pipe
                }
            }
        }
        let maxGroups = g.completeGroups(through: lastPosition)
        if anySelecting {
            guard maxGroups <= Int(attention.scoreStride) else {
                throw Qwen4Error.unsupportedArchitecture(
                    "native rows: \(maxGroups) complete groups exceed indexer score scratch capacity "
                        + "\(attention.scoreStride)")
            }
        }
        let c = g.compressRatio
        let first0 = (length / c) * c
        if let raw = cache.rawIndexKeys(from: first0) {
            Self.copy(activation(raw), into: rows.ref(rows.layout.rawKeys))
        }
        let half = g.rotaryDimension / 2
        rows.rowParameters.removeAll(keepingCapacity: true)
        for row in 0..<count {
            let position = length + row
            let groupStart = ((position + 1) / c - 1) * c
            let target = rows.ref(rows.layout.rope, row: row, rowBytes: rows.layout.ropeBytes)
            let ropePtr = target.contents.bindMemory(to: Float.self, capacity: 4 * half)
            part.rotary.writePair(position0: position, position1: Swift.max(0, groupStart), into: ropePtr)
            var p = attention
            p.position = Int32(position)
            p.totalGroups = Int32(g.completeGroups(through: position))
            let rowSelecting = g.selects(at: position)
            let attended = rowSelecting ? (g.groupBudget * c + (position + 1) % c) : (position + 1)
            let chunkLength = Swift.max(
                Self.attentionChunkFloor, (attended + Self.attentionChunks - 1) / Self.attentionChunks)
            p.chunkLen = Int32(chunkLength)
            p.chunks = Int32((attended + chunkLength - 1) / chunkLength)
            p.groupComplete = (position + 1) % c == 0 ? 1 : 0
            rows.rowParameters.append(p)
        }
        rows.anySelecting = anySelecting
    }

    /// Each verify row's selected groups, ascending; `nil` for non-selecting rows.
    /// Reads the shared rows workspace's buffer (valid for the last QSA layer run).
    func selectedGroups(rows count: Int) -> [[Int]?] {
        guard let rows, let part = sparseAttentionPart, let selBuf = rows.workspace.selectedGroups else { return [] }
        let g = part.geometry
        let budget = g.groupBudget
        let base = selBuf.contents().bindMemory(to: Int32.self, capacity: count * budget)
        return (0..<count).map { row in
            guard g.selects(at: self.position + row) else { return nil }
            return (0..<budget).map { Int(base[row * budget + $0]) }
        }
    }

    /// Every row's routed experts, `[row][slot]`, in descending score.
    func routedExperts(rows count: Int) -> [[Int]] {
        let rows = rows!
        let pointer = rows.ref(rows.layout.ids).contents.bindMemory(to: Int32.self, capacity: count * shape.topK)
        return (0..<count).map { row in (0..<shape.topK).map { Int(pointer[row * shape.topK + $0]) } }
    }

    /// Writes flattened routed pairs `(stackRow, row, slot)` starting at pair
    /// index `first` in the entries table, sorted by `stackRow` so rows sharing
    /// an expert launch adjacent for L1/L2 weight reuse, and returns the number
    /// of pairs written. Each pair writes only its own `(row, slot)` outputs, so
    /// the order changes no value.
    @discardableResult
    func setEntries(_ entries: [(stackRow: Int32, slots: [Int32])], first: Int) -> Int {
        let rows = rows!
        let n = Qwen4NativeLayerRowsKernels.entryInts
        let totalCapacity = rows.workspace.rows * shape.topK
        precondition(first >= 0 && first <= totalCapacity, "native rows: first entry \(first) exceeds capacity \(totalCapacity)")
        let maxPairs = totalCapacity - first
        let byteStart = rows.layout.entries + first * n * 4
        let dst = rows.ref(byteStart).contents.bindMemory(to: Int32.self, capacity: maxPairs * n)
        var count = 0
        for entry in entries {
            let sr = entry.stackRow
            var matched = false
            for row in 0..<entry.slots.count {
                let slot = entry.slots[row]
                guard slot >= 0 else { continue }
                precondition(count < maxPairs, "native rows: entries overflow rows buffer")
                let r32 = Int32(row)
                // In-place insertion sort by (stackRow, row, slot) ascending directly
                // into the shared Metal buffer (zero Swift heap allocations).
                var pos = count
                while pos > 0 {
                    let prevBase = (pos - 1) * 3
                    let pSR = dst[prevBase]
                    let pR = dst[prevBase + 1]
                    let pS = dst[prevBase + 2]
                    if pSR < sr || (pSR == sr && (pR < r32 || (pR == r32 && pS <= slot))) {
                        break
                    }
                    let curBase = pos * 3
                    dst[curBase] = pSR
                    dst[curBase + 1] = pR
                    dst[curBase + 2] = pS
                    pos -= 1
                }
                let base = pos * 3
                dst[base] = sr
                dst[base + 1] = r32
                dst[base + 2] = slot
                count += 1
                matched = true
            }
            precondition(matched, "native rows: a union entry no row routed to")
        }
        return count
    }

    // MARK: - Encoding

    /// The dispatches of a layer's rows, in encoding order, for a profile:
    /// the front's are the one-row layer's (``dispatchNames``); the back
    /// is three, the routed gate and up, the routed down, and the shared
    /// expert's down with each row's weighted sum and the update. A
    /// sparse-attention layer's norms, RoPE and cache, and its combine and
    /// gate, are one dispatch a row each, counted as one.
    static let rowsBackDispatchNames = ["routed gate, up", "routed down", "shared down, sum, update"]
    var rowsDispatchNames: [String] { Array(dispatchNames.dropLast(Self.backDispatches)) + Self.rowsBackDispatchNames }
    /// The front's dispatches in ``rowsDispatchNames``.
    var rowsFrontDispatches: Int { dispatchCount - Self.backDispatches }

    /// The front of `count` rows: the attention half, the MLP mixer, the
    /// router and the shared expert's gate and up, each row's top `k`.
    /// `only`: that dispatch of ``rowsDispatchNames`` alone (its buffers
    /// bound as in the front), for a profile.
    func encodeRowsFront(
        _ encoder: MTLComputeCommandEncoder, rows count: Int, only: Int? = nil,
        gate: UnsafeMutablePointer<Qwen4IndirectDispatchGate>? = nil
    ) {
        let rows = rows!
        let w = rows.workspace
        let s = shape
        let n = count
        let e = kernels.activationBytes
        // Each pipeline set starts the next dispatch of `rowsDispatchNames`.
        var current = -1
        var emitted = false
        func pipeline(_ name: String) {
            current += 1
            encoder.setComputePipelineState(rows.pipelines["\(name)/\(n)"]!)
        }
        func one(_ name: String) {
            current += 1
            encoder.setComputePipelineState(pipelines[name]!)
        }
        func buffers(_ list: [Ref], from start: Int = 0) {
            for (index, ref) in list.enumerated() {
                encoder.setBuffer(ref.buffer, offset: ref.offset, index: start + index)
            }
        }
        func params(_ p: Parameters, at index: Int) {
            var copy = p
            encoder.setBytes(&copy, length: MemoryLayout<Parameters>.stride, index: index)
        }
        @inline(__always)
        func emit(_ groups: MTLSize, _ threads: MTLSize) {
            if let gate {
                gate.pointee.dispatch(encoder, groups: groups, threads: threads)
            } else {
                encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threads)
            }
        }
        func dispatch(_ groups: MTLSize, _ threads: MTLSize, barrierBefore: Bool = true) {
            if only == nil || only == current {
                if barrierBefore && emitted { kernels.barrier(encoder) }
                emit(groups, threads)
                emitted = true
            }
        }
        func size(_ x: Int, _ y: Int = 1, _ z: Int = 1) -> MTLSize { MTLSize(width: x, height: y, depth: z) }
        func r(_ buffer: MTLBuffer, row: Int = 0, rowBytes: Int = 0) -> Ref { Ref(buffer, offset: row * rowBytes) }
        func otherParts(_ m: Matrix, from start: Int) {
            buffers(m.arrays(ofPart: 1) + m.arrays(ofPart: 2) + m.arrays(ofPart: 3), from: start)
        }
        let mixRows = s.lowRank + s.streams
        let normThreads = Swift.min(1024, pipelines["q4n_stream_norms"]!.maxTotalThreadsPerThreadgroup)
        let useMMA = n > Qwen4NativeLayerRowsKernels.defaultRows && rows.usesMMAFor5To8

        func mixer(
            _ role: String, _ p: Parameters, input: Ref, norm: Ref, down: Matrix, up: Matrix, low: MTLBuffer,
            normed: MTLBuffer, mixed: MTLBuffer
        ) {
            pipeline("q4n_stream_norms_rows")
            buffers([input, norm, r(normed)])
            params(p, at: 3)
            dispatch(size(s.streams, n), size(normThreads))
            if useMMA {
                pipeline("q4n_mixer_down_rows_mma/" + role)
                buffers([r(normed), down.packed, down.scales, down.biases, r(low)])
                params(p, at: 5)
                buffers(down.arrays(ofPart: 1), from: 6)
                dispatch(size((mixRows + 7) / 8), size(256))
                pipeline("q4n_mixer_up_rows_mma/" + role)
                buffers([r(low), r(normed), up.packed, up.scales, up.biases, r(mixed)])
                params(p, at: 6)
                dispatch(size((s.hidden + 7) / 8), size(32 * s.streams))
            } else {
                let downPipeKey = "q4n_mixer_down_rows/" + role
                pipeline(downPipeKey)
                buffers([r(normed), down.packed, down.scales, down.biases, r(low)])
                params(p, at: 5)
                buffers(down.arrays(ofPart: 1), from: 6)
                if rows.oneRowPipelines.contains("\(downPipeKey)/\(n)") {
                    dispatch(size((mixRows + 7) / 8), size(256))
                } else {
                    let mixerRows = 4 * mixerRowGroups
                    dispatch(size((mixRows + mixerRows - 1) / mixerRows), size(256 * mixerRowGroups))
                }
                let upPipeKey = "q4n_mixer_up_rows/" + role
                pipeline(upPipeKey)
                buffers([r(low), r(normed), up.packed, up.scales, up.biases, r(mixed)])
                params(p, at: 6)
                let useUp1R = rows.oneRowPipelines.contains("\(upPipeKey)/\(n)")
                dispatch(size(s.hidden / 4), size(useUp1R ? 128 * s.streams : 32 * s.streams))
            }
        }
        func outUpdate(_ x: MTLBuffer, _ projection: Matrix) {
            if useMMA {
                pipeline("q4n_out_update_rows_mma")
                buffers([
                    r(x), projection.packed, projection.scales, projection.biases, rows.hiddenIn, r(w.lowA),
                    r(w.hiddenMid),
                ])
                params(attention, at: 7)
                dispatch(size((s.hidden + 15) / 16), size(128))
            } else {
                pipeline("q4n_out_update_rows")
                buffers([
                    r(x), projection.packed, projection.scales, projection.biases, rows.hiddenIn, r(w.lowA),
                    r(w.hiddenMid),
                ])
                params(attention, at: 7)
                if rows.oneRowPipelines.contains("q4n_out_update_rows/\(n)") {
                    dispatch(size((s.hidden + 7) / 8), size(256))
                } else {
                    dispatch(size((s.hidden + 7) / 8), size(128))
                }
            }
        }

        mixer(
            "attention", attention, input: rows.hiddenIn, norm: attentionNorm, down: attentionDown, up: attentionUp,
            low: w.lowA, normed: w.normedA, mixed: w.mixedA)
        let layout = rows.layout
        if let part = gatedDeltaNetPart {
            if useMMA {
                pipeline("q4n_gdn_in_rows_mma")
                buffers([
                    r(w.mixedA), part.inProjection.packed, part.inProjection.scales, part.inProjection.biases,
                    part.convWeight, part.convStateIn, part.aLog, part.dtBias, rows.ref(layout.convRows),
                    part.convStateOut, r(w.z), rows.ref(layout.beta), rows.ref(layout.decay),
                ])
                params(attention, at: 13)
                otherParts(part.inProjection, from: 14)
                buffers([rows.ref(layout.rawRows)], from: 23)
                dispatch(size((part.inProjection.rows + 31) / 32), size(128))
            } else {
                pipeline("q4n_gdn_in_rows")
                buffers([
                    r(w.mixedA), part.inProjection.packed, part.inProjection.scales, part.inProjection.biases,
                    part.convWeight, part.convStateIn, part.aLog, part.dtBias, rows.ref(layout.convRows),
                    part.convStateOut, r(w.z), rows.ref(layout.beta), rows.ref(layout.decay),
                ])
                params(attention, at: 13)
                otherParts(part.inProjection, from: 14)
                buffers([rows.ref(layout.rawRows)], from: 23)
                let useIn1R = rows.oneRowPipelines.contains("q4n_gdn_in_rows/\(n)")
                dispatch(size((part.inProjection.rows + 7) / 8), size(useIn1R ? 256 : 64))
            }
            current += 1
            if only == nil || only == current {
                if emitted { kernels.barrier(encoder) }
                encodeRecurrence(
                    encoder, rows: n, stateIn: part.recurrentIn, stateOut: part.recurrentOut, out: w.gatedNormed,
                    gate: gate)
                emitted = true
            }
            outUpdate(w.gatedNormed, part.outProjection)
        } else if let part = sparseAttentionPart {
            let cache = cacheBinding!
            let g = part.geometry
            let qkvi = w.qkvi!, queries = w.queries!, gated = w.gated!
            let partM = w.partM!, partL = w.partL!, partO = w.partO!
            let inRows = Workspace.inRows(g)
            let queryWidth = g.heads * g.headDimension
            let kv = g.keyValueHeads * g.headDimension
            let region = g.heads * Self.attentionChunks
            if useMMA {
                pipeline("q4n_qsa_in_rows_mma")
                buffers([
                    r(w.mixedA), part.inProjection.packed, part.inProjection.scales, part.inProjection.biases, r(qkvi),
                ])
                params(attention, at: 5)
                otherParts(part.inProjection, from: 6)
                dispatch(size((part.inProjection.rows + 31) / 32), size(128))
            } else {
                pipeline("q4n_qsa_in_rows")
                buffers([
                    r(w.mixedA), part.inProjection.packed, part.inProjection.scales, part.inProjection.biases, r(qkvi),
                ])
                params(attention, at: 5)
                otherParts(part.inProjection, from: 6)
                let useIn1R = rows.oneRowPipelines.contains("q4n_qsa_in_rows/\(n)")
                dispatch(size((part.inProjection.rows + 7) / 8), size(useIn1R ? 256 : 64))
            }
            // Each row's norms, RoPE and key at its position, in order: a
            // row's group key reads the raw keys of the rows before it.
            // Passing `layout.rawKeys` offset by `groupFirst - first0` keeps
            // every row's raw key intact across group boundaries when
            // `n > g.compressRatio`.
            let c = g.compressRatio
            let first0 = (self.position / c) * c
            let rawKeyRowBytes = e * g.indexerHeadDimension
            let kvRowBytes =
                cache.quantMode == .bf16
                ? e * kv
                : g.keyValueHeads * cache.quantMode.packedHeadBytes(headDimension: g.headDimension)
            if cache.quantMode == .bf16 {
                one("q4n_qsa_prep")
            } else {
                current += 1
                encoder.setComputePipelineState(
                    quantPipelines[quantPipelineKey("q4n_qsa_prep_q", mode: cache.quantMode, headDimension: g.headDimension)]!)
            }
            for row in 0..<n {
                let rowPos = self.position + row
                let groupFirst = (rowPos / c) * c
                buffers([
                    r(qkvi, row: row, rowBytes: e * inRows), part.queryNorm, part.keyNorm, part.indexKeyNorm,
                    rows.ref(layout.rope, row: row, rowBytes: layout.ropeBytes),
                    r(queries, row: row, rowBytes: e * queryWidth),
                    rows.ref(layout.newKeys, row: row, rowBytes: kvRowBytes),
                    rows.ref(layout.newValues, row: row, rowBytes: kvRowBytes),
                    rows.ref(layout.rawKeys, row: groupFirst - first0, rowBytes: rawKeyRowBytes),
                    rows.ref(layout.groupKeys, row: row, rowBytes: rawKeyRowBytes),
                ])
                params(rows.rowParameters[row], at: 10)
                dispatch(size(g.heads + g.keyValueHeads + 1), size(32))
            }
            if rows.anySelecting {
                encoder.setComputePipelineState(pipelines["q4n_qsa_idx_prep"]!)
                let idxQRowBytes = e * g.indexerHeads * g.indexerHeadDimension
                for row in 0..<n where rows.rowParameters[row].totalGroups > attention.groupBudget {
                    buffers([
                        r(qkvi, row: row, rowBytes: e * inRows), part.indexQueryNorm,
                        rows.ref(layout.rope, row: row, rowBytes: layout.ropeBytes),
                        r(w.idxQ!, row: row, rowBytes: idxQRowBytes),
                    ])
                    params(rows.rowParameters[row], at: 4)
                    dispatch(size(g.indexerHeads), size(32), barrierBefore: false)
                }
            }
            var chunks = 0
            for r in 0..<n {
                chunks = Swift.max(chunks, Int(rows.rowParameters[r].chunks))
            }
            if !rows.anySelecting && !cache.useBlockTable {
                if cache.quantMode == .bf16 {
                    pipeline("q4n_qsa_attend_rows")
                } else {
                    current += 1
                    encoder.setComputePipelineState(
                        rows.pipelines[quantPipelineKey("q4n_qsa_attend_rows_q", mode: cache.quantMode, headDimension: g.headDimension)]!)
                }
                buffers([r(queries), cache.keysA, cache.valuesA, r(partM), r(partL), r(partO)])
                params(attention, at: 6)
                buffers(
                    [cache.keysB, cache.valuesB, rows.ref(layout.newKeys), rows.ref(layout.newValues)], from: 7)
                // A row's chunk count falls where its chunk length grows (64
                // chunks at 256 positions, 52 at 257), so the grid is the widest
                // row's; a row's chunks past its own return at once.
                dispatch(size(chunks, g.keyValueHeads, n), size(32 * (g.heads / g.keyValueHeads)))
            } else {
                current += 1
                if only == nil || only == current {
                    if emitted { kernels.barrier(encoder) }
                    if !cache.indirectResources.isEmpty {
                        encoder.useResources(cache.indirectResources, usage: .read)
                    }
                    if rows.anySelecting {
                        let maxTotalGroups = Int(rows.rowParameters[n - 1].totalGroups)
                        encoder.setComputePipelineState(rows.pipelines["q4n_qsa_idx_score_rows"]!)
                        buffers([
                            r(w.idxQ!), cache.groupKeyBlockAddrs,
                            rows.ref(layout.groupKeys),
                            r(partO),
                        ])
                        params(attention, at: 4)
                        emit(size((maxTotalGroups + 3) / 4, n), size(128))
                        kernels.barrier(encoder)
                        encoder.setComputePipelineState(rows.pipelines["q4n_qsa_idx_select_rows"]!)
                        buffers([r(partO), r(w.selectedGroups!)])
                        params(attention, at: 2)
                        emit(size(1, n), size(256))
                        kernels.barrier(encoder)
                    }
                    if cache.quantMode == .bf16 {
                        encoder.setComputePipelineState(rows.pipelines["q4n_qsa_attend_sparse_rows"]!)
                    } else {
                        encoder.setComputePipelineState(
                            rows.pipelines[quantPipelineKey("q4n_qsa_attend_sparse_rows_q", mode: cache.quantMode, headDimension: g.headDimension)]!)
                    }
                    buffers([
                        r(queries), cache.keyBlockAddrs, cache.valueBlockAddrs, r(partM), r(partL), r(partO),
                    ])
                    params(attention, at: 6)
                    buffers(
                        [r(w.selectedGroups!), rows.ref(layout.newKeys), rows.ref(layout.newValues)],
                        from: 7)
                    emit(size(chunks, g.keyValueHeads, n), size(32 * (g.heads / g.keyValueHeads)))
                    emitted = true
                }
            }
            one("q4n_qsa_combine")
            // Each row reads its own slice of `qkvi`, `partM/L/O` and writes
            // its own slice of `gated`; all `n` rows can overlap concurrently
            // after one barrier waiting on `q4n_qsa_attend_rows`.
            for row in 0..<n {
                buffers([
                    r(qkvi, row: row, rowBytes: e * inRows), r(partM, row: row, rowBytes: 4 * region),
                    r(partL, row: row, rowBytes: 4 * region), r(partO, row: row, rowBytes: 4 * region * g.headDimension),
                    r(gated, row: row, rowBytes: e * queryWidth),
                ])
                params(rows.rowParameters[row], at: 5)
                dispatch(size(g.heads), size(Swift.min(256, g.headDimension)), barrierBefore: row == 0)
            }
            outUpdate(gated, part.outProjection)
        }

        mixer(
            "feedForward", feedForward, input: r(w.hiddenMid), norm: feedForwardNorm, down: feedForwardDown,
            up: feedForwardUp, low: w.lowF, normed: w.normedF, mixed: w.mixedF)
        if useMMA {
            var ffMMA = feedForward
            ffMMA.sharedTGs = Int32((s.sharedIntermediate + 7) / 8)
            pipeline("q4n_router_shared_rows_mma")
            buffers([
                r(w.mixedF), router, sharedGate.packed, sharedGate.scales, sharedGate.biases, sharedUp.packed,
                sharedUp.scales, sharedUp.biases, sharedExpertGate.packed, sharedExpertGate.scales,
                sharedExpertGate.biases, rows.ref(layout.logits), r(w.sharedAct), r(w.sharedGateLogit),
            ])
            params(ffMMA, at: 14)
            dispatch(size(Int(ffMMA.routerTGs + ffMMA.sharedTGs) + 1), size(64))
        } else {
            pipeline("q4n_router_shared_rows")
            buffers([
                r(w.mixedF), router, sharedGate.packed, sharedGate.scales, sharedGate.biases, sharedUp.packed,
                sharedUp.scales, sharedUp.biases, sharedExpertGate.packed, sharedExpertGate.scales,
                sharedExpertGate.biases, rows.ref(layout.logits), r(w.sharedAct), r(w.sharedGateLogit),
            ])
            params(feedForward, at: 14)
            dispatch(size(Int(feedForward.routerTGs + feedForward.sharedTGs) + 1), size(64))
        }
        pipeline("q4n_route_top_k_rows")
        buffers([rows.ref(layout.logits), rows.ref(layout.ids), rows.ref(layout.routeWeights)])
        params(feedForward, at: 3)
        dispatch(size(n), size(32))
        assert(current + 1 == rowsFrontDispatches, "the rows front's dispatches are its profile's")
    }

    /// The Gated DeltaNet recurrence of `count` rows from `stateIn` into
    /// `stateOut`, reading the rows' convolution outputs and gates the
    /// front wrote: the front's, or a rollback's replay of the rows it
    /// keeps (whose outputs nobody reads).
    func encodeRecurrence(
        _ encoder: MTLComputeCommandEncoder, rows count: Int, stateIn: Ref, stateOut: Ref, out: MTLBuffer,
        gate: UnsafeMutablePointer<Qwen4IndirectDispatchGate>? = nil
    ) {
        let rows = rows!
        let part = gatedDeltaNetPart!
        let g = shape.gatedDeltaNet
        encoder.setComputePipelineState(rows.pipelines["q4n_gdn_recurrence_rows/\(count)"]!)
        let list = [
            rows.ref(rows.layout.convRows), rows.ref(rows.layout.beta), rows.ref(rows.layout.decay), stateIn,
            stateOut, Ref(rows.workspace.z), part.gatedNormWeight, Ref(out),
        ]
        for (index, ref) in list.enumerated() { encoder.setBuffer(ref.buffer, offset: ref.offset, index: index) }
        var p = attention
        encoder.setBytes(&p, length: MemoryLayout<Parameters>.stride, index: 8)
        let tgFloats = count * 256 + (8 + count) * g.valueHeadDim
        encoder.setThreadgroupMemoryLength(tgFloats * MemoryLayout<Float>.stride, index: 0)
        let groups = MTLSize(width: g.valueHeads, height: 1, depth: 1)
        let threads = MTLSize(width: g.valueHeadDim, height: 4, depth: 1)
        if let gate {
            gate.pointee.dispatch(encoder, groups: groups, threads: threads)
        } else {
            encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threads)
        }
    }

    /// Quads of 4 output rows each `q4n_experts_down_rows` computes per
    /// threadgroup (matching `QUADS = 8` in `q4n_experts_down_rows`).
    static let rowsDownQuads = 8

    /// The routed gate, up and down of flattened pairs `first ..< first + count`
    /// (``setEntries(_:first:)``), over the experts bound now: one dispatch for
    /// gate and up, one for down. `only`: 0, the gates and ups alone, or 1, the
    /// downs alone, for a profile.
    func encodeRowsExperts(
        _ encoder: MTLComputeCommandEncoder, rows n: Int, first: Int, count: Int, only: Int? = nil,
        gate: UnsafeMutablePointer<Qwen4IndirectDispatchGate>? = nil
    ) {
        guard count > 0 else { return }
        let rows = rows!
        let w = rows.workspace
        let table = rows.ref(rows.layout.entries + first * Qwen4NativeLayerRowsKernels.entryInts * 4)
        func buffers(_ list: [Ref]) {
            for (index, ref) in list.enumerated() { encoder.setBuffer(ref.buffer, offset: ref.offset, index: index) }
        }
        @inline(__always)
        func emit(_ groups: MTLSize, _ threads: MTLSize) {
            if let gate {
                gate.pointee.dispatch(encoder, groups: groups, threads: threads)
            } else {
                encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threads)
            }
        }
        var emittedGateUp = false
        if only == nil || only == 0 {
            var p = feedForward
            p.entries = Int32(count)
            let regions = rows.expertRowGroups
            let groupRows = regions * 4
            encoder.setComputePipelineState(rows.pipelines["q4n_experts_gate_up_rows"]!)
            buffers([
                Ref(w.mixedF), table, expertGate.packed, expertGate.scales, expertGate.biases,
                expertUp.packed, expertUp.scales, expertUp.biases, Ref(w.act),
            ])
            encoder.setBytes(&p, length: MemoryLayout<Parameters>.stride, index: 9)
            emit(
                MTLSize(width: count, height: (shape.expertIntermediate + groupRows - 1) / groupRows, depth: 1),
                MTLSize(width: 64 * regions, height: 1, depth: 1))
            if count >= 2 {
                // Disjoint (row, slot) destinations in `w.act`; no barrier needed.
                let pairRegions = rows.expertPairRowGroups
                let pairRows = pairRegions * 4
                encoder.setComputePipelineState(rows.pipelines["q4n_experts_gate_up_rows_pair"]!)
                emit(
                    MTLSize(
                        width: count / 2,
                        height: (shape.expertIntermediate + pairRows - 1) / pairRows,
                        depth: 1),
                    MTLSize(width: 64 * pairRegions, height: 1, depth: 1))
            }
            emittedGateUp = true
        }
        guard only == nil || only == 1 else { return }
        if emittedGateUp { kernels.barrier(encoder) }
        var p = feedForward
        p.entries = Int32(count)
        encoder.setComputePipelineState(rows.pipelines["q4n_experts_down_rows"]!)
        buffers([Ref(w.act), table, expertDown.packed, expertDown.scales, expertDown.biases, Ref(w.downOut)])
        encoder.setBytes(&p, length: MemoryLayout<Parameters>.stride, index: 6)
        let columns = 4 * Self.rowsDownQuads
        emit(
            MTLSize(width: (shape.hidden + columns - 1) / columns, height: (count + 7) / 8, depth: 1),
            MTLSize(width: 256, height: 1, depth: 1))
    }

    /// The shared expert's down, each row's weighted sum and the update.
    func encodeRowsCombine(
        _ encoder: MTLComputeCommandEncoder, rows n: Int,
        gate: UnsafeMutablePointer<Qwen4IndirectDispatchGate>? = nil
    ) {
        let rows = rows!
        let w = rows.workspace
        let useMMA = n > Qwen4NativeLayerRowsKernels.defaultRows && rows.usesMMAFor5To8
        encoder.setComputePipelineState(
            rows.pipelines[useMMA ? "q4n_experts_combine_rows_mma/\(n)" : "q4n_experts_combine_rows/\(n)"]!)
        let list = [
            Ref(w.downOut), Ref(w.sharedAct), Ref(w.sharedGateLogit), rows.ref(rows.layout.routeWeights),
            sharedDown.packed, sharedDown.scales, sharedDown.biases, Ref(w.hiddenMid), Ref(w.lowF),
            Ref(rows.hiddenOut),
        ]
        for (index, ref) in list.enumerated() { encoder.setBuffer(ref.buffer, offset: ref.offset, index: index) }
        var p = feedForward
        encoder.setBytes(&p, length: MemoryLayout<Parameters>.stride, index: 10)
        let columns = useMMA ? 8 : (4 * Self.downQuads)
        let groups = MTLSize(width: (shape.hidden + columns - 1) / columns, height: 1, depth: 1)
        let threads = MTLSize(width: 32, height: 1, depth: 1)
        if let gate {
            gate.pointee.dispatch(encoder, groups: groups, threads: threads)
        } else {
            encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threads)
        }
    }

    // MARK: - Outputs

    /// The rows' output streams, `[count, S*D]`.
    func rowsOutputHidden(_ count: Int) -> MLXArray {
        Self.array(rows!.hiddenOut, [count, shape.streams * shape.hidden], kernels.activationDType)
    }

    /// A sparse-attention layer's keys and values of the rows, `[count,
    /// kv_heads, head_dim]`, their raw indexer keys `[count, indexer_dim]`,
    /// and the group keys any rows completed (`[k, indexer_dim]`), if any did.
    func rowsCacheEntries(_ count: Int)
        -> (keys: MLXArray, values: MLXArray, rawKeys: MLXArray, groupKeys: MLXArray?)
    {
        let rows = rows!
        let part = sparseAttentionPart!
        let g = part.geometry
        let e = kernels.activationBytes
        let dtype = kernels.activationDType
        let shape3 = [count, g.keyValueHeads, g.headDimension]
        let mode = cacheBinding?.quantMode ?? .bf16
        let keys: MLXArray
        let values: MLXArray
        if mode == .bf16 {
            keys = Self.array(rows.ref(rows.layout.newKeys), shape3, dtype)
            values = Self.array(rows.ref(rows.layout.newValues), shape3, dtype)
        } else {
            let packedWidth = mode.packedHeadBytes(headDimension: g.headDimension)
            let packedShape = [count, g.keyValueHeads, packedWidth]
            keys = Qwen4KVQuantization.unpackToFloat32(
                Self.array(rows.ref(rows.layout.newKeys), packedShape, .uint8),
                headDimension: g.headDimension, mode: mode
            ).asType(dtype)
            values = Qwen4KVQuantization.unpackToFloat32(
                Self.array(rows.ref(rows.layout.newValues), packedShape, .uint8),
                headDimension: g.headDimension, mode: mode
            ).asType(dtype)
        }
        let rowBytes = e * g.indexerHeadDimension
        let c = g.compressRatio
        let first0 = (self.position / c) * c
        let raw = Self.array(
            rows.ref(rows.layout.rawKeys, row: self.position - first0, rowBytes: rowBytes),
            [count, g.indexerHeadDimension], dtype)
        var groups = [MLXArray]()
        for row in 0..<count {
            let position = self.position + row
            if (position + 1) % c == 0 {
                groups.append(
                    Self.array(rows.ref(rows.layout.groupKeys, row: row, rowBytes: rowBytes), [1, g.indexerHeadDimension], dtype))
            }
        }
        return (
            keys, values, raw,
            groups.isEmpty ? nil : (groups.count == 1 ? groups[0] : concatenated(groups, axis: 0))
        )
    }

    /// Commits the `count` verify rows' keys, values, group keys, and raw indexer
    /// keys directly into `cache` (passing already-packed `.uint8` bytes when
    /// `cache.quantMode != .bf16`).
    func commitRows(count: Int, to cache: inout Qwen4SparseAttentionCache) {
        precondition(
            cache.quantMode == (cacheBinding?.quantMode ?? .bf16),
            "commitRows cache quantMode \(cache.quantMode) disagrees with bound \(cacheBinding?.quantMode ?? .bf16)")
        let rows = rows!
        let part = sparseAttentionPart!
        let g = part.geometry
        let e = kernels.activationBytes
        let dtype = kernels.activationDType
        let rowBytes = e * g.indexerHeadDimension
        let c = g.compressRatio
        let first0 = (self.position / c) * c
        let raw = Self.array(
            rows.ref(rows.layout.rawKeys, row: self.position - first0, rowBytes: rowBytes),
            [count, g.indexerHeadDimension], dtype)
        var groups = [MLXArray]()
        for row in 0..<count {
            let position = self.position + row
            if (position + 1) % c == 0 {
                groups.append(
                    Self.array(rows.ref(rows.layout.groupKeys, row: row, rowBytes: rowBytes), [1, g.indexerHeadDimension], dtype))
            }
        }
        let groupKeys = groups.isEmpty ? nil : (groups.count == 1 ? groups[0] : concatenated(groups, axis: 0))
        if cache.quantMode == .bf16 {
            let shape3 = [count, g.keyValueHeads, g.headDimension]
            let keys = Self.array(rows.ref(rows.layout.newKeys), shape3, dtype)
            let values = Self.array(rows.ref(rows.layout.newValues), shape3, dtype)
            cache.commit(keys: keys, values: values, groupKeys: groupKeys, rawIndexKeys: raw)
        } else {
            let packedWidth = cache.quantMode.packedHeadBytes(headDimension: g.headDimension)
            let shape3 = [count, g.keyValueHeads, packedWidth]
            let packedKeys = Self.array(rows.ref(rows.layout.newKeys), shape3, .uint8)
            let packedValues = Self.array(rows.ref(rows.layout.newValues), shape3, .uint8)
            cache.commitPacked(
                packedKeys: packedKeys, packedValues: packedValues,
                groupKeys: groupKeys, rawIndexKeys: raw)
        }
    }

    /// Copies `hidden` (`[count, S*D]` BF16) into the rows' input streams.
    func setRowsHidden(_ hidden: MLXArray) throws {
        let width = shape.streams * shape.hidden
        guard hidden.ndim == 2, hidden.dim(1) == width, hidden.dim(0) <= rows!.workspace.rows,
            hidden.dtype == .bfloat16
        else {
            throw Qwen4Error.operatorInput("native rows: input \(hidden.dtype) \(hidden.shape)")
        }
        Self.copy(hidden.dtype == kernels.activationDType ? hidden : hidden.asType(kernels.activationDType), into: rows!.hiddenIn)
    }

    /// Every row's convolution input as the front wrote it (``RowsLayout/rawRows``):
    /// `[count, conv_channels]` bytes, for a rollback's convolution state.
    func rawConvolutionRows() -> UnsafeMutableRawPointer {
        rows!.ref(rows!.layout.rawRows).contents
    }
}

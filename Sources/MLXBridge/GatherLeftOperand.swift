import MLX

/// `x`, `[tokens, inFeatures]`, as the left operand of a routed
/// `gatherQuantizedMM` over `slots` indices per token, for every mode.
///
/// Without the sorted hint, or with one slot, this is `[tokens, 1, 1, K]`, the
/// presentation every caller has always used: batch shape `(tokens, 1)`, which
/// MLX broadcasts against the indices' `(tokens, slots)` (see
/// ``mxfp4GatherMM(_:_:rhsIndices:sortedIndices:stream:)`` for why the axes
/// are inserted here and not by callers).
///
/// With the hint and more than one slot, the same row is broadcast to
/// `[tokens, slots, 1, K]`, a stride-0 view, so each index has its own row of
/// `x` in the shape MLX sees. That is required by the pinned MLX (v0.31.1 in
/// mlx-swift 0.31.4). `GatherQMM::eval_gpu` (`mlx/backend/metal/quantized.cpp`
/// 1383) sends a gather to `gather_qmm_rhs` when `x`'s matrix has one row, the
/// gather has at least 16 products, the hint is set, no `lhsIndices` are given,
/// and there are at least four products per expert of the stack. It passes that
/// kernel `M = x.size() / K` (1394). `gather_qmm_rhs` then broadcasts `x`
/// against the indices correctly (1162 to 1176), but its grid covers only `M`
/// rows. With `[tokens, 1, 1, K]`, `M` is the token count, so only the first
/// `tokens` of the `tokens * slots` products were written and the rest of the
/// output kept whatever the allocator handed out. The mode only selects the
/// kernel's name, so affine and MXFP4 fail alike, on the GPU only; the CPU
/// ignores the hint. `SortedGatherBroadcastTests` reaches that kernel and
/// shows the pattern.
///
/// With the broadcast view, `x.size() / K` is the product count, MLX's own
/// broadcast inside `gather_qmm_rhs` becomes a contiguous copy of the view, and
/// every product is computed. That copy, `tokens * slots * K` elements, exists
/// only for a gather that takes the sorted kernel and is released with the
/// command buffer; every other kernel reads the view through its strides. A
/// repeat of `x` in the graph, as mlx-lm's sorted path gathers its rows, costs
/// the same copy on every hinted gather, including the ones that never reach
/// the sorted kernel.
func gatherLeftOperand(
    _ x: MLXArray, inFeatures: Int, slots: Int, sortedIndices: Bool,
    stream: StreamOrDevice
) -> MLXArray {
    let tokens = x.shape[0]
    let rows = x.reshaped([tokens, 1, 1, inFeatures])
    guard sortedIndices && slots > 1 else { return rows }
    return broadcast(rows, to: [tokens, slots, 1, inFeatures], stream: stream)
}

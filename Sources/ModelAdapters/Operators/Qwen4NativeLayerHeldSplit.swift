import Foundation
import Metal

/// A held layer's back in two stages, for the native pass's overlap
/// (``Qwen4NativePass/overlapsMissedReads``): the routed experts that hit
/// the pool and the shared expert while the missed ones are read, then the
/// missed ones, the sum and the update.
///
/// The gate and up of an expert are its own threadgroups of
/// `q4n_experts_gate_up`, each stage dispatching the slots it has, with the
/// slot table and the activations bound at the first one's offset. The down
/// is `q4n_experts_down_update` split in two: `q4n_experts_down_part`
/// stores the first stage's down rows, `q4n_experts_down_finish` computes
/// the rest and sums every one in `q4n_experts_down_update`'s order. The
/// layer's output is the whole back's bit for bit.
extension Qwen4NativeLayer {
    /// Bytes of the floats kept between the two stages: every routed
    /// expert's and the shared expert's down rows.
    static func splitBackBytes(shape: Shape) -> Int { 4 * (shape.topK + 1) * shape.hidden }

    /// The first stage: the routed experts at `routed` (indices into
    /// ``routedExperts``, their slots written) and the shared expert's down,
    /// into `partials`.
    func encodeHeldHits(_ encoder: MTLComputeCommandEncoder, routed: [Int], partials: MTLBuffer) {
        if encodeGateUp(encoder, routed) {
            kernels.barrier(encoder)
        }
        var mask = UInt32(1) << UInt32(shape.topK)
        for j in routed { mask |= UInt32(1) << UInt32(j) }
        encoder.setComputePipelineState(pipelines["q4n_experts_down_part"]!)
        bind(encoder, [
            Ref(act), Ref(sharedAct), expertRows, expertDown.packed, expertDown.scales,
            expertDown.biases, sharedDown.packed, sharedDown.scales, sharedDown.biases, Ref(partials),
        ])
        var p = feedForward
        let downQuads = useDown512 ? Self.singleRowDownQuads : Self.downQuads
        p.downQuads = Int32(downQuads)
        encoder.setBytes(&p, length: MemoryLayout<Parameters>.stride, index: 10)
        encoder.setBytes(&mask, length: MemoryLayout<UInt32>.stride, index: 11)
        dispatchDown(encoder, downQuads: downQuads)
    }

    /// The second stage: the routed experts at `routed` (the rest, their
    /// slots now written), then every down row summed and the update, as
    /// the whole back does.
    func encodeHeldMisses(_ encoder: MTLComputeCommandEncoder, routed: [Int], partials: MTLBuffer) {
        if encodeGateUp(encoder, routed) {
            kernels.barrier(encoder)
        }
        var mask = UInt32(0)
        for j in routed { mask |= UInt32(1) << UInt32(j) }
        encoder.setComputePipelineState(pipelines["q4n_experts_down_finish"]!)
        bind(encoder, [
            Ref(act), Ref(sharedAct), Ref(sharedGateLogit), expertRows, routeWeights,
            expertDown.packed, expertDown.scales, expertDown.biases, sharedDown.packed, sharedDown.scales,
            sharedDown.biases, Ref(hiddenMid), Ref(lowF), Ref(hiddenOut),
        ])
        var p = feedForward
        let downQuads = useDown512 ? Self.singleRowDownQuads : Self.downQuads
        p.downQuads = Int32(downQuads)
        encoder.setBytes(&p, length: MemoryLayout<Parameters>.stride, index: 14)
        encoder.setBuffer(partials, offset: 0, index: 15)
        encoder.setBytes(&mask, length: MemoryLayout<UInt32>.stride, index: 16)
        dispatchDown(encoder, downQuads: downQuads)
    }

    /// Slots `routed`'s each own run of `q4n_experts_gate_up`: one dispatch
    /// a run of adjacent slots, its slot table and activations bound at the
    /// run's first. Disjoint runs write disjoint slices of `act` and overlap
    /// concurrently in a concurrent encoder.
    @discardableResult
    private func encodeGateUp(_ encoder: MTLComputeCommandEncoder, _ routed: [Int]) -> Bool {
        let sorted = routed.sorted()
        guard !sorted.isEmpty else { return false }
        encoder.setComputePipelineState(pipelines["q4n_experts_gate_up"]!)
        var p = feedForward
        let rows = expertRowGroups * 4
        let width = (shape.expertIntermediate + rows - 1) / rows
        var start = 0
        while start < sorted.count {
            var end = start + 1
            while end < sorted.count && sorted[end] == sorted[end - 1] + 1 { end += 1 }
            let first = sorted[start]
            bind(encoder, [
                Ref(mixedF), Ref(expertRows.buffer, offset: expertRows.offset + 4 * first), expertGate.packed,
                expertGate.scales, expertGate.biases, expertUp.packed, expertUp.scales, expertUp.biases,
                Ref(act, offset: kernels.activationBytes * shape.expertIntermediate * first),
            ])
            encoder.setBytes(&p, length: MemoryLayout<Parameters>.stride, index: 9)
            encoder.dispatchThreadgroups(
                MTLSize(width: width, height: end - start, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64 * expertRowGroups, height: 1, depth: 1))
            start = end
        }
        return true
    }

    private func dispatchDown(_ encoder: MTLComputeCommandEncoder, downQuads: Int) {
        let columns = 4 * downQuads
        encoder.dispatchThreadgroups(
            MTLSize(width: (shape.hidden + columns - 1) / columns, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * (shape.topK + 1), height: 1, depth: 1))
    }

    private func bind(_ encoder: MTLComputeCommandEncoder, _ list: [Ref]) {
        for (index, ref) in list.enumerated() { encoder.setBuffer(ref.buffer, offset: ref.offset, index: index) }
    }

    /// Writes the slots of the routed experts at `indices` (into
    /// ``routedExperts``) and no other: the first stage may be reading the
    /// others.
    func setSlots(_ rows: [Int32], at indices: [Int]) {
        precondition(rows.count == indices.count)
        let pointer = slots.contents.bindMemory(to: Int32.self, capacity: shape.topK)
        for (row, index) in zip(rows, indices) {
            precondition(index >= 0 && index < shape.topK)
            pointer[index] = row
        }
    }
}

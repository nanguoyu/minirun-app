import Foundation
import MLX
import MLXBridge

/// How one layer's routed experts were gathered over a held pool, as
/// ``Qwen4Model`` tells its test seam (`heldGatherTrace`).
enum Qwen4HeldGatherEvent: Equatable {
    /// Every expert was held: one gather, as without hit-while-miss.
    case allHeld(unit: String, experts: [Int])
    /// The held experts' products (none when `hits` is empty) and the shared
    /// expert were submitted to the GPU while `misses` were still being read.
    case launched(unit: String, hits: [Int], misses: [Int])
}

/// What ``Qwen4Model/heldGather(_:ids:union:unit:launching:clock:)`` gives a
/// layer: every expert held, for the caller's own single gather, or the
/// routed outputs already assembled from the two gathers.
enum Qwen4HeldGather {
    case allHeld(Qwen4ExpertOperand)
    /// `[T, k, D]`, each row's slots in the router's order, and the operand
    /// holding both leases.
    case split(outputs: MLXArray, operand: Qwen4ExpertOperand)
}

extension Qwen4Model {
    /// Whether this pass's routed experts go through ``heldGather(_:ids:union:unit:launching:clock:)``.
    var splitsHeldGathers: Bool { options.hitWhileMiss && experts.held != nil }

    /// Whether a decode step splits its layers' held gathers: the option,
    /// over a held pool, and no decode profile.
    public var decodeSplitsHeldGathers: Bool { splitsHeldGathers && profile == nil }

    /// The routed experts of one layer over the held pool, the held ones
    /// multiplied while the missing ones are read (anemll-runtime.md,
    /// section 2, "Miss inside the pass").
    ///
    /// `union`'s reads must already be queued
    /// (``Qwen4ExpertStore/prefetch(unit:experts:)``). The experts whose
    /// slots are filled are leased at once. When that is all of them, the
    /// caller gathers as it would without this, and `launching` stays lazy
    /// for the layer's own evaluation. Otherwise the held experts' products
    /// and `launching` (the shared expert) are submitted to the GPU before
    /// the pass waits for the missing experts; then those are multiplied and
    /// every (row, slot) product is put back in its place.
    ///
    /// No value changes. Each (row, slot) product is a one-row gather in
    /// either case (MLX's `gather_qmv`, whose kernel depends on the weight's
    /// shape and not on how many rows a call takes), so the `[T, k, D]` table
    /// holds the bits the single gather gives, and the slot sum the caller
    /// takes over it is the same expression in the same order.
    func heldGather(
        _ x: MLXArray, ids: [[Int]], union: [Int], unit: String, launching: [MLXArray],
        clock: Qwen4PassClock?
    ) throws -> Qwen4HeldGather {
        guard let acquired = try experts.heldOperand(unit: unit, experts: union, clock: clock)
        else {
            throw Qwen4Error.configuration("hit-while-miss needs a held expert pool")
        }
        if acquired.pending.isEmpty, let ready = acquired.ready {
            heldGatherTrace?(.allHeld(unit: unit, experts: union))
            return .allHeld(ready)
        }
        let tokens = x.shape[0]
        let topK = ids.first?.count ?? 0
        let missing = Set(acquired.pending)
        var heldPairs = [Int]()
        var missingPairs = [Int]()
        for (row, routed) in ids.enumerated() {
            for (slot, expert) in routed.enumerated() {
                if missing.contains(expert) {
                    missingPairs.append(row * topK + slot)
                } else {
                    heldPairs.append(row * topK + slot)
                }
            }
        }
        var pieces = [MLXArray]()
        var order = [Int]()
        var launched = launching
        if let ready = acquired.ready {
            let piece = try Self.pairOutputs(x, ids: ids, pairs: heldPairs, operand: ready)
            ready.fence([piece])
            pieces.append(piece)
            order += heldPairs
            launched.append(piece)
        }
        if !launched.isEmpty { asyncEval(launched) }
        // A split layer's one "experts" mark: its held products are submitted.
        MetalCommandTimeline.mark("experts")
        heldGatherTrace?(
            .launched(
                unit: unit, hits: union.filter { !missing.contains($0) }, misses: acquired.pending))
        // If this throws, the held lease is dropped with its product fenced
        // on its slots, which are evaluated before the slots are reused.
        let rest = try experts.operand(
            unit: unit, experts: acquired.pending, clock: clock, prefetched: true)
        let piece = try Self.pairOutputs(x, ids: ids, pairs: missingPairs, operand: rest)
        rest.fence([piece])
        pieces.append(piece)
        order += missingPairs
        var placement = [Int32](repeating: 0, count: tokens * topK)
        for (position, pair) in order.enumerated() { placement[pair] = Int32(position) }
        let table = pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 0)
        let outputs = take(table, MLXArray(placement), axis: 0)
            .reshaped([tokens, topK, x.shape[1]])
        var slot = acquired.ready?.slot ?? [:]
        slot.merge(rest.slot) { _, missed in missed }
        return .split(
            outputs: outputs,
            operand: Qwen4ExpertOperand(
                stacks: rest.stacks, slot: slot,
                leases: (acquired.ready?.leases ?? []) + rest.leases))
    }

    /// `[P, D]`: the products of the (row, slot) pairs `pairs`, each
    /// `row * k + slot`, every one a one-row gather of its row of `x`.
    static func pairOutputs(
        _ x: MLXArray, ids: [[Int]], pairs: [Int], operand: Qwen4ExpertOperand
    ) throws -> MLXArray {
        let topK = ids.first?.count ?? 0
        let count = pairs.count
        let slots = pairs.map { operand.slot[ids[$0 / topK][$0 % topK]]! }
        if x.shape[0] == 1 {
            return try Qwen4MoE.expertOutputs(
                x, experts: operand.stacks, indices: MLXArray(slots, [1, count])
            ).reshaped([count, x.shape[1]])
        }
        let rows = take(x, MLXArray(pairs.map { Int32($0 / topK) }), axis: 0)
        return try Qwen4MoE.expertOutputs(
            rows, experts: operand.stacks, indices: MLXArray(slots, [count, 1])
        ).reshaped([count, x.shape[1]])
    }
}

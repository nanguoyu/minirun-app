import Foundation
import MLX
import MLXBridge

/// One projection's routed experts, ready to be gathered from.
///
/// ## Why the operator no longer holds the weights itself
///
/// Until the slab pool, an operand was always a *stack*: `[experts, rows,
/// cols / 8]` with the experts the caller asked for at rows `0..<count`, so the
/// gather's `rhsIndices` were the caller's own positions. A slab-backed operand
/// is the pool's whole slab, and the rows it needs are wherever the pool put
/// them, so position `i` has to be translated to a slot before the gather is
/// built. Doing that translation here, rather than in the operator, is what
/// lets the operator stay one piece of arithmetic for both shapes.
///
/// It is also where the slab's one hard rule is enforced. A gather built on a
/// slab is a lazy read of the slots it names, and the pool may only overwrite a
/// slot after every such read has been evaluated. The operand does not expose
/// the weights, so every gather over a slab is built by ``gather(_:positions:shape:stream:)``
/// and registered with the pool as a fence on its slots before it is returned.
/// There is no way to build one the pool does not know about.
public final class DeepSeekV41GatherOperand {
    /// Output rows of one expert.
    public let outFeatures: Int
    /// Input columns of one expert.
    public let inFeatures: Int
    /// Experts this operand serves, in the order they were asked for.
    public let count: Int

    private let weights: MXFP4Weights
    /// Position `i` -> the leading index of its expert in ``weights``.
    private let leadingIndex: [Int32]
    private let lease: DeepSeekV41ExpertSlabPool.Lease?

    /// A stack a source built for these experts alone: position `i` is stack
    /// row `i`. A single expert comes back from a source as a plain matrix and
    /// is given its leading axis of one here.
    public init(stack: MXFP4Weights) throws {
        let stacked: MXFP4Weights
        if stack.experts != nil {
            stacked = stack
        } else {
            stacked = try MXFP4Weights(
                packed: expandedDimensions(stack.packed, axis: 0),
                scales: expandedDimensions(stack.scales, axis: 0))
        }
        let experts = stacked.experts ?? 1
        self.weights = stacked
        self.leadingIndex = (0..<experts).map { Int32($0) }
        self.lease = nil
        self.outFeatures = stacked.outFeatures
        self.inFeatures = stacked.inFeatures
        self.count = experts
    }

    /// A view of the pool's slab: position `i` is slab row `leadingIndex[i]`,
    /// held for as long as this operand is alive and fenced for as long as a
    /// gather built from it is unevaluated.
    init(
        slab: MXFP4Weights, leadingIndex: [Int32], lease: DeepSeekV41ExpertSlabPool.Lease
    ) {
        self.weights = slab
        self.leadingIndex = leadingIndex
        self.lease = lease
        self.outFeatures = slab.outFeatures
        self.inFeatures = slab.inFeatures
        self.count = leadingIndex.count
    }

    /// `out[t, j, :] = expert(positions[t, j]) @ x[t, :]`, through
    /// ``mxfp4GatherMM(_:_:rhsIndices:sortedIndices:stream:)``.
    ///
    /// - Parameters:
    ///   - positions: row-major `[tokens, expertsPerToken]` positions into this
    ///     operand, `0..<count`.
    ///   - shape: the shape of `positions`, `[x.shape[0], k]`.
    ///
    /// On a stack the indices handed to MLX are `positions` themselves, which
    /// is exactly the array the operator used to build, so the copying pool's
    /// graph is unchanged by this type.
    public func gather(
        _ x: MLXArray, positions: [Int32], shape: [Int], stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        guard shape.count == 2, shape[0] * shape[1] == positions.count else {
            throw DeepSeekV41Error.experts(
                "gather operand: \(positions.count) positions do not fill shape \(shape)")
        }
        var indices = [Int32]()
        indices.reserveCapacity(positions.count)
        for position in positions {
            guard position >= 0, Int(position) < count else {
                throw DeepSeekV41Error.experts(
                    "gather operand: position \(position) is outside this operand's "
                        + "\(count) experts")
            }
            indices.append(leadingIndex[Int(position)])
        }
        lease?.willGather()
        let result = mxfp4GatherMM(
            x, weights, rhsIndices: MLXArray(indices, shape), stream: stream)
        lease?.fence(result)
        return result
    }

    /// The experts as their own `[count, rows, cols / 8]` stack, evaluated.
    ///
    /// For callers of ``DeepSeekV41RoutedExpertSource/stack(_:projection:)``
    /// that want the bytes rather than a product. The copy is forced before
    /// this returns, so nothing here is left reading the slab lazily.
    func materializedStack() throws -> MXFP4Weights {
        if lease == nil, leadingIndex == (0..<count).map({ Int32($0) }),
            weights.experts == count
        {
            return weights
        }
        let rows = MLXArray(leadingIndex)
        let packed = take(weights.packed, rows, axis: 0)
        let scales = take(weights.scales, rows, axis: 0)
        MLX.eval(packed, scales)
        return try MXFP4Weights(packed: packed, scales: scales)
    }
}

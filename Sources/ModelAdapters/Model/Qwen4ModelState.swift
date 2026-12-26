import Foundation
import MLX

/// Everything a Qwen4 decode step reads that is neither a weight nor its own
/// input token: one value for every layer's Gated DeltaNet state or QSA
/// cache, the PLE layer's n-gram context and convolution state, and the
/// position (design section 4).
///
/// ## A value
///
/// Every array in it is immutable, and the operators only ever return new
/// arrays (`Qwen4GatedDeltaNet.State`, `Qwen4SparseAttentionCache`,
/// `Qwen4PLE.State`), so copying the struct is a snapshot, which shares every
/// array, the QSA caches' full blocks included: keep a copy,
/// decode on, and assigning the copy back restores the state bit for bit
/// (ADR 0023's continuation, and an MTP verify pass's rejected tail).
///
/// ## Truncation
///
/// ``truncated(to:)`` returns the state at an earlier position, exactly, for
/// any position within ``rollbackWindow`` of the end. The QSA caches truncate
/// themselves (their raw indexer keys cover the window); the Gated DeltaNet
/// recurrence cannot be undone, so the state keeps the recurrent and
/// convolution state after each of the last ``rollbackWindow`` positions, and
/// the PLE state likewise. That is a stated cost: at the released geometry
/// one position's checkpoint is 64,389,120 B of Gated DeltaNet state plus
/// 147,456 B of PLE state (design section 4), so the window is a budget term
/// and zero by default.
public struct Qwen4ModelState {
    /// One layer's state.
    public enum Layer {
        /// `nil` until the layer has run.
        case gatedDeltaNet(Qwen4GatedDeltaNet.State?)
        case sparseAttention(Qwen4SparseAttentionCache)
    }

    /// The state after some position, for the layers a truncation cannot
    /// recompute: every Gated DeltaNet layer and the PLE layer.
    public struct Checkpoint {
        public let position: Int
        public let gatedDeltaNet: [Int: Qwen4GatedDeltaNet.State]
        public let ple: Qwen4PLE.State
    }

    /// Positions consumed: the next token is at this position.
    public internal(set) var position: Int
    public internal(set) var layers: [Layer]
    public internal(set) var ple: Qwen4PLE.State
    public let rollbackWindow: Int
    /// Checkpoints after positions `position - rollbackWindow ..< position`,
    /// ascending; fewer at the start of a sequence.
    public internal(set) var checkpoints: [Checkpoint] = []

    /// Positions every QSA cache can truncate: the deepest rollback of a
    /// verify pass's rejected rows the state takes (``Qwen4Model/rollback(_:keeping:after:)``).
    public var attentionRollbackWindow: Int {
        var window = Int.max
        for layer in layers {
            if case .sparseAttention(let cache) = layer { window = Swift.min(window, cache.rollbackWindow) }
        }
        return window == Int.max ? 0 : window
    }

    /// Whether every QSA attention cache in this state stores K and V in `mode`.
    public func matchesKVQuantMode(_ mode: Qwen4KVQuantMode) -> Bool {
        for layer in layers {
            if case .sparseAttention(let cache) = layer, cache.quantMode != mode {
                return false
            }
        }
        return true
    }

    /// The earliest position ``truncated(to:)`` accepts.
    public var earliestTruncation: Int {
        checkpoints.first?.position ?? position
    }

    /// Bytes every array of the state describes: the Gated DeltaNet states,
    /// the QSA caches, the PLE state and the checkpoints.
    public var residentBytes: Int {
        var total = 0
        for layer in layers {
            switch layer {
            case .gatedDeltaNet(let state): total += state?.byteCount ?? 0
            case .sparseAttention(let cache): total += cache.residentBytes
            }
        }
        total += ple.convolution?.nbytes ?? 0
        for checkpoint in checkpoints {
            total += checkpoint.gatedDeltaNet.values.reduce(0) { $0 + $1.byteCount }
            total += checkpoint.ple.convolution?.nbytes ?? 0
        }
        return total
    }

    /// Every array held, for a caller that evaluates the state.
    public var arrays: [MLXArray] {
        var result = [MLXArray]()
        for layer in layers {
            switch layer {
            case .gatedDeltaNet(let state):
                if let state { result += [state.convInputs, state.recurrent] }
            case .sparseAttention(let cache):
                result += cache.arrays
            }
        }
        if let convolution = ple.convolution { result.append(convolution) }
        for checkpoint in checkpoints {
            for state in checkpoint.gatedDeltaNet.values {
                result += [state.convInputs, state.recurrent]
            }
            if let convolution = checkpoint.ple.convolution { result.append(convolution) }
        }
        return result
    }

    /// The state at `target`, which must be within the rollback window.
    public func truncated(to target: Int) throws -> Qwen4ModelState {
        guard target <= position else {
            throw Qwen4Error.operatorInput(
                "cannot truncate a state at position \(position) forward to \(target)")
        }
        guard target != position else { return self }
        guard let index = checkpoints.firstIndex(where: { $0.position == target }) else {
            throw Qwen4Error.operatorInput(
                "position \(target) is outside the rollback window: the state at \(position) "
                    + "keeps checkpoints from \(earliestTruncation) (window \(rollbackWindow))")
        }
        let checkpoint = checkpoints[index]
        var result = self
        for (layer, entry) in layers.enumerated() {
            switch entry {
            case .gatedDeltaNet:
                result.layers[layer] = .gatedDeltaNet(checkpoint.gatedDeltaNet[layer])
            case .sparseAttention(var cache):
                try cache.truncate(to: target)
                result.layers[layer] = .sparseAttention(cache)
            }
        }
        result.ple = checkpoint.ple
        result.position = target
        result.checkpoints = Array(checkpoints[..<index])
        return result
    }

    /// Record the checkpoints of the positions a pass passed through, and
    /// drop the ones that left the window.
    mutating func append(_ new: [Checkpoint]) {
        guard rollbackWindow > 0 else { return }
        checkpoints.append(contentsOf: new)
        if checkpoints.count > rollbackWindow {
            checkpoints.removeFirst(checkpoints.count - rollbackWindow)
        }
    }
}

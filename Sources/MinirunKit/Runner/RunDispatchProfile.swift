import Foundation

/// One layer of a pass, dispatch by dispatch: each GPU dispatch the engine
/// encoded for the layer, the GPU seconds of the command buffer it ran in
/// alone, and the bytes it read. Qwen4's native pass writes one layer of
/// each kind once a reply, on the reply's first native decode pass.
///
/// The seconds include each command buffer's start, so they add up to a
/// little more than the layer takes in one buffer. A kind is the engine's
/// name for the layer's attention (`gatedDeltaNet`, `sparseAttention`).
public struct RunDispatchProfile: Sendable, Codable, Equatable {
    public let layer: Int
    public let kind: String
    public let dispatches: [Dispatch]

    public struct Dispatch: Sendable, Codable, Equatable {
        public let name: String
        public let gpuSeconds: Double
        /// What the dispatch reads: weights, activations, state and cache,
        /// each array once.
        public let readBytes: Int

        public init(name: String, gpuSeconds: Double, readBytes: Int) {
            self.name = name
            self.gpuSeconds = gpuSeconds
            self.readBytes = readBytes
        }
    }

    public init(layer: Int, kind: String, dispatches: [Dispatch]) {
        self.layer = layer
        self.kind = kind
        self.dispatches = dispatches
    }

    /// The layer's dispatches' GPU seconds, summed.
    public var gpuSeconds: Double { dispatches.reduce(0) { $0 + $1.gpuSeconds } }
}

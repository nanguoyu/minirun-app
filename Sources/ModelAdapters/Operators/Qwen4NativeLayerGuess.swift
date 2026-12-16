import Foundation
import Metal

/// A layer's guess at the experts it will route, made before its attention
/// half runs, for the native pass's reads ahead
/// (``Qwen4NativePass/prefetchesGuesses``): the layer's MLP mixer on its
/// input streams instead of on the attention half's output, then its router
/// and top `k`, with the layer's own kernels, weights and parameters. The
/// predictor is `docs/experiments/2026-12-13-qwen4-next-layer-prediction.md`'s
/// `router-on-mlp-mixed-layer-input`.
///
/// It writes only the guess's own buffer (``GuessLayout``), which every
/// layer of a pass shares: a layer's guess is read by the host before the
/// next layer's is encoded.
extension Qwen4NativeLayer {
    /// Where a guess's values lie in its buffer, each at a multiple of 256
    /// bytes: the normed streams, the mixer's low rows, the mixed input, the
    /// router's logits, the `k` ids and their weights. The buffer is whole
    /// pages.
    struct GuessLayout: Equatable {
        let normed: Int, low: Int, mixed: Int, logits: Int, ids: Int, weights: Int
        let length: Int

        init(shape s: Shape, activationBytes e: Int) {
            var end = 0
            func take(_ bytes: Int) -> Int {
                let start = end
                end = (end + Swift.max(16, bytes) + 255) / 256 * 256
                return start
            }
            normed = take(e * s.streams * s.hidden)
            low = take(e * (s.lowRank + s.streams))
            mixed = take(e * s.hidden)
            logits = take(e * s.experts)
            ids = take(4 * s.topK)
            weights = take(e * s.topK)
            let page = Int(getpagesize())
            length = (end + page - 1) / page * page
        }
    }

    /// Encodes the guess from ``hiddenIn`` into `buffer`, laid out as
    /// `layout`: five dispatches into a serial `encoder`, after whatever
    /// wrote ``hiddenIn``.
    func encodeGuess(_ encoder: MTLComputeCommandEncoder, into buffer: MTLBuffer, layout: GuessLayout) {
        let s = shape
        let p = feedForward
        func ref(_ offset: Int) -> Ref { Ref(buffer, offset: offset) }
        func bind(_ list: [Ref], from start: Int = 0) {
            for (index, item) in list.enumerated() {
                encoder.setBuffer(item.buffer, offset: item.offset, index: start + index)
            }
        }
        func params(at index: Int) {
            var copy = p
            encoder.setBytes(&copy, length: MemoryLayout<Parameters>.stride, index: index)
        }
        func size(_ width: Int) -> MTLSize { MTLSize(width: width, height: 1, depth: 1) }

        // The MLP mixer, as the layer's own MLP half runs it, on the input.
        let norms = pipelines["q4n_stream_norms"]!
        encoder.setComputePipelineState(norms)
        bind([hiddenIn, feedForwardNorm, ref(layout.normed)])
        params(at: 3)
        encoder.dispatchThreadgroups(
            size(s.streams), threadsPerThreadgroup: size(Swift.min(1024, norms.maxTotalThreadsPerThreadgroup)))
        kernels.barrier(encoder)
        encoder.setComputePipelineState(pipelines["q4n_mixer_down/feedForward"]!)
        bind([ref(layout.normed), feedForwardDown.packed, feedForwardDown.scales, feedForwardDown.biases,
              ref(layout.low)])
        params(at: 5)
        bind(feedForwardDown.arrays(ofPart: 1), from: 6)
        let mixRows = s.lowRank + s.streams
        let mixerRows = 4 * mixerRowGroups
        encoder.dispatchThreadgroups(
            size((mixRows + mixerRows - 1) / mixerRows), threadsPerThreadgroup: size(256 * mixerRowGroups))
        kernels.barrier(encoder)
        encoder.setComputePipelineState(pipelines["q4n_mixer_up/feedForward"]!)
        bind([ref(layout.low), ref(layout.normed), feedForwardUp.packed, feedForwardUp.scales,
              feedForwardUp.biases, ref(layout.mixed)])
        params(at: 6)
        encoder.dispatchThreadgroups(size(s.hidden / 4), threadsPerThreadgroup: size(32 * s.streams))
        kernels.barrier(encoder)

        // The router's logits alone: the threadgroups past `routerTGs`, the
        // shared expert's, are not dispatched, so the shared expert's
        // buffers, bound as the layer binds them, are not written.
        encoder.setComputePipelineState(pipelines["q4n_router_shared"]!)
        bind([
            ref(layout.mixed), router, sharedGate.packed, sharedGate.scales, sharedGate.biases,
            sharedUp.packed, sharedUp.scales, sharedUp.biases, sharedExpertGate.packed,
            sharedExpertGate.scales, sharedExpertGate.biases, ref(layout.logits), Ref(sharedAct),
            Ref(sharedGateLogit),
        ])
        params(at: 14)
        encoder.dispatchThreadgroups(size(Int(p.routerTGs)), threadsPerThreadgroup: size(64))
        kernels.barrier(encoder)
        encoder.setComputePipelineState(pipelines["q4n_route_top_k"]!)
        bind([ref(layout.logits), ref(layout.ids), ref(layout.weights)])
        params(at: 3)
        encoder.dispatchThreadgroups(size(1), threadsPerThreadgroup: size(32))
    }

    /// The `k` experts a guess in `buffer` names, in the routing kernel's
    /// order (in descending score, ties to the lower id).
    func guessedExperts(in buffer: MTLBuffer, layout: GuessLayout) -> [Int] {
        let ids = (buffer.contents() + layout.ids).bindMemory(to: Int32.self, capacity: shape.topK)
        return (0..<shape.topK).map { Int(ids[$0]) }
    }
}

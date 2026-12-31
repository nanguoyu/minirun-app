import Foundation

/// What the native pass's held walk asks of the experts: the model's
/// ``Qwen4ExpertStore`` over its held pool, or a test's own.
protocol Qwen4NativeHeldExperts: AnyObject {
    /// Whether expert reads bypass the OS file cache (`F_NOCACHE`), so
    /// blocking storage reads separate GPU command buffers on `ov = 0` walks.
    var expertsBypassFileCache: Bool { get }
    /// Backing held slab pool when GPU-side slot lookup and hit-chaining are
    /// available; `nil` for mock or streaming expert stores.
    var heldSlabPool: Qwen4ExpertSlabPool? { get }
    /// Read the guesses `experts` of `unit` that are not held, before the
    /// layer's routing is known (``Qwen4NativePass/prefetchesGuesses``);
    /// returns at once.
    func stage(unit: String, experts: [Int]) throws
    /// Queue the reads of `experts`; returns at once.
    func prefetch(unit: String, experts: [Int]) throws
    /// The experts whose slots are filled, leased now, and the rest, still
    /// being read; nil without a held pool.
    func heldOperand(
        unit: String, experts: [Int], clock: Qwen4PassClock?
    ) throws -> (ready: Qwen4ExpertOperand?, pending: [Int])?
    /// `experts` leased once their reads have landed.
    func operand(
        unit: String, experts: [Int], profile: Qwen4DecodeProfile?, clock: Qwen4PassClock?,
        prefetched: Bool
    ) throws -> Qwen4ExpertOperand
}

extension Qwen4NativeHeldExperts {
    var expertsBypassFileCache: Bool { false }
    var heldSlabPool: Qwen4ExpertSlabPool? { nil }
}

extension Qwen4ExpertStore: Qwen4NativeHeldExperts {
    var heldSlabPool: Qwen4ExpertSlabPool? { held }
}

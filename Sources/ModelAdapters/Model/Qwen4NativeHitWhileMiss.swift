import Foundation

/// What the native pass's held walk asks of the experts: the model's
/// ``Qwen4ExpertStore`` over its held pool, or a test's own.
protocol Qwen4NativeHeldExperts: AnyObject {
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

extension Qwen4ExpertStore: Qwen4NativeHeldExperts {}

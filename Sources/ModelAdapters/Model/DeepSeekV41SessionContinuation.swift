import Foundation

/// How a turn's prompt reached the model: over a restored state, or from
/// position 0.
public enum DeepSeekV41SessionPath: Equatable, Sendable {
    /// The restored state's ids were a strict prefix of the prompt, and only
    /// the `newTokens` after them were run.
    case continued(reusedPositions: Int, newTokens: Int)
    /// The whole prompt was prefilled, for the reason given.
    case fullPrefill(reason: String)

    public var reason: String? {
        if case .fullPrefill(let reason) = self { return reason }
        return nil
    }
}

/// How the ids of a conversation's later turns reach the model.
///
/// Both shapes compute every row of a later turn the way the decode step at
/// its position would: one id a pass *is* that decode step, and a block at a
/// later position is computed row by row as those steps would be
/// (``DeepSeekV41Model/extend(tokenIDs:state:passTokens:cancellationCheck:onBlockCompleted:)``).
/// They differ in how many passes, and so how many reads of every block's
/// weights, a turn costs, and, at the published geometry, in the last bits
/// of the window's tile order (`docs/experiments/2026-12-05-v41-prefill-passes.md`).
public enum DeepSeekV41LaterTurnShape: String, Codable, Sendable, CaseIterable {
    /// ADR 0023's canonical shape: every id after the first block goes one
    /// pass of its own. What the gate and its tooling run by default.
    case oneIDPerPass = "one-id"
    /// The product's (ADR 0023, amendment of 2026-12-05): a later turn's ids
    /// go as one block at their offset, in the memory plan's passes; the
    /// model's own reply ids still go one pass each, as they are generated.
    case block
}

/// The passes a turn's prompt takes.
///
/// A V4.1 conversation is one generation: the first user turn's prompt is
/// prefilled as one block at position 0, and every later id follows over the
/// same state, in the conversation's ``DeepSeekV41LaterTurnShape``: one pass
/// each (ADR 0023's canonical shape), or each later turn's ids as one block at
/// its offset with the reply ids between them one pass each (the product's).
/// A turn therefore reaches its first generated token in one of three ways,
/// and each is that same shape:
///
/// - **first turn**: the prompt *is* the first block;
/// - **continued**: a restored state already holds a prefix of the prompt, and
///   the rest follows in the conversation's shape;
/// - **replayed**: no usable state, so the first block is prefilled and the
///   rest follows in the conversation's shape, which recomputes what the lost
///   state held and then continues. It is never one prefill at position 0
///   over the whole conversation, because that computes different logits (the
///   2026-11-10 session-state record) and the answer would then depend on
///   whether a file survived.
///
/// ## Where a later turn's block starts
///
/// In the block shape, `laterTurnBlocks` names each later turn's ids as a
/// range of prompt positions, from the transcript alone (the App derives
/// them from the chat encoding: from the end-of-sentence id that closes the
/// previous answer to the end of the new turn's generation prefix). Ids
/// before a block that the state does not hold yet, which are answer ids,
/// go one pass each, as they did when they were generated. So a continued
/// turn and a replayed one run the same passes over the same positions,
/// whether the previous answer was closed by the model or cut at its limit.
/// With no ranges stated, everything after the state is the turn's block.
///
/// Pure: it reads ids and lengths and nothing else.
public struct DeepSeekV41PromptSchedule: Equatable, Sendable {
    public enum Path: Equatable, Sendable {
        case firstTurn
        case continued(reusedPositions: Int)
        case replayed
    }

    public let path: Path
    /// Ids prefilled as one block at position 0. Empty when continued.
    public let block: [Int]
    /// The ids after the block or the restored state, in the groups they go
    /// in: a group of one id is one pass of its own; a longer group is a
    /// later turn's block, prefilled at its offset in the plan's passes.
    public let groups: [[Int]]
    /// The shape the groups were made in.
    public let laterTurns: DeepSeekV41LaterTurnShape
    /// Why a restored state was not used, when one was offered or looked for.
    public let fallbackReason: String?

    /// Every id after the block or the restored state, in order.
    public var passes: [Int] { groups.flatMap { $0 } }

    /// Every id the prompt has, which is what replay progress counts against.
    public var promptTokens: Int {
        let after = groups.reduce(0) { $0 + $1.count }
        if case .continued(let reused) = path { return reused + after }
        return block.count + after
    }

    /// The prompt positions the restored state or the block already holds
    /// when the groups begin.
    public var startPosition: Int { promptTokens - groups.reduce(0) { $0 + $1.count } }

    /// The longest later block among the groups; 0 when every group is one
    /// id.
    public var longestGroup: Int {
        groups.map(\.count).filter { $0 > 1 }.max() ?? 0
    }

    /// Passes up to the first generated token when blocks go in passes of
    /// at most `passTokens` ids: the first block's, then every group's.
    public func passCount(passTokens: Int) -> Int {
        let pass = Swift.max(1, passTokens)
        func count(_ ids: Int) -> Int { (ids + pass - 1) / pass }
        return count(block.count) + groups.reduce(0) { $0 + count($1.count) }
    }

    /// The groups the ids from `start` on go in, in `shape`. See the type's
    /// documentation for the rule.
    public static func grouping(
        prompt: [Int], from start: Int, laterTurns shape: DeepSeekV41LaterTurnShape,
        laterTurnBlocks: [Range<Int>]
    ) throws -> [[Int]] {
        guard start < prompt.count else { return [] }
        switch shape {
        case .oneIDPerPass:
            return prompt[start...].map { [$0] }
        case .block:
            if let bad = laterTurnBlocks.first(where: { $0.lowerBound < 0 || $0.isEmpty }) {
                throw DeepSeekV41Error.configuration(
                    "a later turn's block \(bad) names no prompt positions")
            }
            var result = [[Int]]()
            var cursor = start
            for range in laterTurnBlocks.sorted(by: { $0.lowerBound < $1.lowerBound }) {
                let upper = Swift.min(range.upperBound, prompt.count)
                guard upper > cursor else { continue }
                let lower = Swift.min(Swift.max(range.lowerBound, cursor), upper)
                // Answer ids the state does not hold yet: one pass each, as
                // they went when they were generated.
                result.append(contentsOf: prompt[cursor..<lower].map { [$0] })
                result.append(Array(prompt[lower..<upper]))
                cursor = upper
            }
            if cursor < prompt.count { result.append(Array(prompt[cursor...])) }
            return result
        }
    }

    /// The longest later block a conversation of `promptTokens` ids can run
    /// in `shape`: what the memory plan prices a later turn's pass at before
    /// it knows whether a state will be restored. A continued turn's groups
    /// lie inside a replay's, so this bounds both. 0 in the one-id shape.
    public static func longestLaterBlock(
        promptTokens: Int, firstBlockTokens: Int, laterTurns shape: DeepSeekV41LaterTurnShape,
        laterTurnBlocks: [Range<Int>]
    ) -> Int {
        guard shape == .block, promptTokens > firstBlockTokens, firstBlockTokens >= 0 else {
            return 0
        }
        let groups = (try? Self.grouping(
            prompt: Array(0..<promptTokens), from: firstBlockTokens, laterTurns: shape,
            laterTurnBlocks: laterTurnBlocks)) ?? [Array(firstBlockTokens..<promptTokens)]
        return groups.map(\.count).filter { $0 > 1 }.max() ?? 0
    }

    /// - Parameters:
    ///   - prompt: the whole conversation's ids, this turn's generation prefix
    ///     included.
    ///   - firstBlockTokens: the number of ids the chat encoding gives the
    ///     first user turn alone, with its generation prefix.
    ///   - restored: the ids a restored state consumed and the block it was
    ///     opened with, or nil when there is none.
    ///   - unusableReason: why a state that was looked for is not offered (a
    ///     refused or missing file), carried into the replay's reason.
    ///   - laterTurns: the conversation's shape; one id a pass unless stated.
    ///   - laterTurnBlocks: in the block shape, each later turn's ids as a
    ///     range of prompt positions.
    public static func make(
        prompt: [Int],
        firstBlockTokens: Int,
        restored: (tokenIDs: [Int], firstBlockTokens: Int)?,
        unusableReason: String? = nil,
        laterTurns: DeepSeekV41LaterTurnShape = .oneIDPerPass,
        laterTurnBlocks: [Range<Int>] = []
    ) throws -> DeepSeekV41PromptSchedule {
        guard !prompt.isEmpty else {
            throw DeepSeekV41Error.configuration("a turn needs at least one prompt token")
        }
        guard firstBlockTokens >= 1, firstBlockTokens <= prompt.count else {
            throw DeepSeekV41Error.configuration(
                "a first turn of \(firstBlockTokens) ids cannot open a "
                    + "\(prompt.count)-id conversation")
        }
        var reason = unusableReason
        if let restored {
            if restored.firstBlockTokens != firstBlockTokens {
                reason = "the session state was opened with a \(restored.firstBlockTokens)-id "
                    + "first block and this conversation's first turn is \(firstBlockTokens) ids"
            } else {
                switch DeepSeekV41Model.sessionPath(consumed: restored.tokenIDs, prompt: prompt) {
                case .continued(let reused, _):
                    return DeepSeekV41PromptSchedule(
                        path: .continued(reusedPositions: reused), block: [],
                        groups: try grouping(
                            prompt: prompt, from: reused, laterTurns: laterTurns,
                            laterTurnBlocks: laterTurnBlocks),
                        laterTurns: laterTurns, fallbackReason: nil)
                case .fullPrefill(let why):
                    reason = why
                }
            }
        }
        let block = Array(prompt[..<firstBlockTokens])
        let rest = try grouping(
            prompt: prompt, from: firstBlockTokens, laterTurns: laterTurns,
            laterTurnBlocks: laterTurnBlocks)
        return DeepSeekV41PromptSchedule(
            path: rest.isEmpty ? .firstTurn : .replayed, block: block, groups: rest,
            laterTurns: laterTurns, fallbackReason: reason)
    }
}

extension DeepSeekV41Model {
    /// Whether a state that consumed `consumed` can carry `prompt`, and if not,
    /// why. Pure: it reads ids and nothing else.
    public static func sessionPath(consumed: [Int]?, prompt: [Int]) -> DeepSeekV41SessionPath {
        guard let consumed else {
            return .fullPrefill(reason: "no session state was offered")
        }
        guard !consumed.isEmpty else {
            return .fullPrefill(reason: "the session state consumed no tokens")
        }
        guard prompt.count > consumed.count else {
            return .fullPrefill(
                reason: "the prompt has \(prompt.count) tokens and the session state consumed "
                    + "\(consumed.count); a continuation needs at least one new token")
        }
        if let first = zip(consumed, prompt).enumerated().first(where: { $0.element.0 != $0.element.1 }) {
            return .fullPrefill(
                reason: "the prompt departs from the session state's tokens at position "
                    + "\(first.offset) (\(first.element.1) against \(first.element.0))")
        }
        return .continued(reusedPositions: consumed.count, newTokens: prompt.count - consumed.count)
    }

    /// Run `tokenIDs` through `state`, one token a pass, and return the last
    /// pass's step.
    ///
    /// ## One token a pass
    ///
    /// DeepSeek's `inference/model.py` runs a multi-token pass only at
    /// `start_pos == 0`; at any other position every path it has (the window
    /// write, `get_window_topk_idxs`, the compressor's state, the indexer's
    /// reachable counts) takes exactly one token. This is that cached path,
    /// the one decode uses and ADR 0023's canonical shape. A later turn's ids
    /// as one block at their offset are
    /// ``extend(tokenIDs:state:passTokens:cancellationCheck:onBlockCompleted:)``,
    /// whose rows are computed as these steps would compute them.
    public func advance(
        tokenIDs: [Int],
        state: inout DeepSeekV41GenerationState,
        cancellationCheck: () throws -> Void = {},
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void = { _, _ in }
    ) throws -> DeepSeekV41Step {
        guard !tokenIDs.isEmpty else {
            throw DeepSeekV41Error.configuration("an advance needs at least one token")
        }
        var last: DeepSeekV41Step?
        for token in tokenIDs {
            last = try decode(
                tokenID: token, state: &state,
                cancellationCheck: cancellationCheck, onBlockCompleted: onBlockCompleted)
        }
        return last!
    }

    /// A turn's prompt pass: continued over `restored` when its ids are a
    /// strict prefix of `tokenIDs`, a full prefill otherwise.
    ///
    /// `restored` is consumed either way. The caller learns which path ran from
    /// the returned ``DeepSeekV41SessionPath`` and is expected to say so in its
    /// run record: the two paths need not produce the same bits (the
    /// 2026-11-10 session-state record measures by how much).
    public func prefill(
        tokenIDs: [Int],
        continuing restored: DeepSeekV41GenerationState?,
        decodePositionLimit: Int,
        cancellationCheck: () throws -> Void = {},
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void = { _, _ in }
    ) throws -> (
        step: DeepSeekV41Step, state: DeepSeekV41GenerationState, path: DeepSeekV41SessionPath
    ) {
        var path = Self.sessionPath(consumed: restored?.consumedTokenIDs, prompt: tokenIDs)
        if case .continued = path, let restored {
            if restored.caches.count != config.numberOfLayers
                || restored.nextPosition != restored.consumedTokenIDs.count
            {
                path = .fullPrefill(reason: "the session state is released or inconsistent")
            } else if decodePositionLimit < tokenIDs.count || decodePositionLimit > positionCount {
                throw DeepSeekV41Error.configuration(
                    "decode position limit \(decodePositionLimit) cannot hold a "
                        + "\(tokenIDs.count)-token prompt inside the \(positionCount) "
                        + "positions this model was built for")
            }
        }
        guard case .continued(let reused, _) = path, var state = restored else {
            let result = try prefill(
                tokenIDs: tokenIDs, decodePositionLimit: decodePositionLimit,
                cancellationCheck: cancellationCheck, onBlockCompleted: onBlockCompleted)
            return (result.step, result.state, path)
        }
        state.positionLimit = decodePositionLimit
        do {
            let step = try advance(
                tokenIDs: Array(tokenIDs[reused...]), state: &state,
                cancellationCheck: cancellationCheck, onBlockCompleted: onBlockCompleted)
            return (step, state, path)
        } catch {
            state.release()
            throw error
        }
    }

    /// A turn's prompt in the conversation's shape: continued over `restored`
    /// when it holds a prefix of `tokenIDs` opened with the same first block,
    /// otherwise the first block prefilled and the rest after it, each group of
    /// ``DeepSeekV41PromptSchedule/groups`` as one pass or, for a later turn's
    /// block, as an extension in passes of at most `passTokens`.
    ///
    /// `restored` is consumed either way. `onPass` is told, after every group,
    /// how many of the prompt's ids are now consumed and how many it has.
    public func prefill(
        tokenIDs: [Int],
        firstBlockTokens: Int,
        continuing restored: DeepSeekV41GenerationState?,
        decodePositionLimit: Int,
        passTokens: Int? = nil,
        laterTurns: DeepSeekV41LaterTurnShape = .oneIDPerPass,
        laterTurnBlocks: [Range<Int>] = [],
        cancellationCheck: () throws -> Void = {},
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void = { _, _ in },
        onPass: (_ consumed: Int, _ promptTokens: Int) -> Void = { _, _ in }
    ) throws -> (
        step: DeepSeekV41Step, state: DeepSeekV41GenerationState,
        schedule: DeepSeekV41PromptSchedule
    ) {
        var offered = restored
        if let candidate = offered,
            candidate.caches.count != config.numberOfLayers
                || candidate.nextPosition != candidate.consumedTokenIDs.count
        {
            offered?.release()
            offered = nil
        }
        let schedule = try DeepSeekV41PromptSchedule.make(
            prompt: tokenIDs, firstBlockTokens: firstBlockTokens,
            restored: offered.map { ($0.consumedTokenIDs, $0.firstBlockTokenCount) },
            unusableReason: restored != nil && offered == nil
                ? "the session state is released or inconsistent" : nil,
            laterTurns: laterTurns, laterTurnBlocks: laterTurnBlocks)
        var state: DeepSeekV41GenerationState
        var last: DeepSeekV41Step?
        if case .continued = schedule.path, var continuing = offered {
            guard decodePositionLimit >= tokenIDs.count, decodePositionLimit <= positionCount
            else {
                continuing.release()
                throw DeepSeekV41Error.configuration(
                    "decode position limit \(decodePositionLimit) cannot hold a "
                        + "\(tokenIDs.count)-token prompt inside the \(positionCount) "
                        + "positions this model was built for")
            }
            continuing.positionLimit = decodePositionLimit
            state = continuing
        } else {
            offered?.release()
            let opened = try prefill(
                tokenIDs: schedule.block, decodePositionLimit: decodePositionLimit,
                passTokens: passTokens,
                cancellationCheck: cancellationCheck, onBlockCompleted: onBlockCompleted)
            state = opened.state
            last = opened.step
            onPass(state.nextPosition, schedule.promptTokens)
        }
        do {
            for group in schedule.groups {
                if group.count == 1 {
                    last = try decode(
                        tokenID: group[0], state: &state,
                        cancellationCheck: cancellationCheck, onBlockCompleted: onBlockCompleted)
                } else {
                    last = try extend(
                        tokenIDs: group, state: &state, passTokens: passTokens,
                        cancellationCheck: cancellationCheck, onBlockCompleted: onBlockCompleted)
                }
                onPass(state.nextPosition, schedule.promptTokens)
            }
        } catch {
            state.release()
            throw error
        }
        return (last!, state, schedule)
    }
}

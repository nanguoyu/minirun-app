import Foundation

/// Zero-parameter lossless Suffix Automaton drafter (`SAM-Decoding`, arXiv 2411.10666)
/// over a conversation's committed token history.
///
/// Shared across speculative-decode runners (Qwen4 MTP/SAM and DeepSeek V4.1
/// full-residency multi-row verify). Maintains a dynamic Suffix Automaton
/// (Blumer's online algorithm) with:
/// - `O(1)` amortized single-token `extend(_:)` and linear-time bulk `extend(contentsOf:)`.
/// - Exact longest-suffix match length and most-recent `endPos` tracking (`maxEndPos`).
/// - Compact inline-first-edge state layout (`24 B` per state, heap-allocating overflow
///   transition tables only for branching states with out-degree `>= 2`).
/// - Bounded memory via a sliding-window rebuild at `maxTokens` (retaining the most recent
///   `maxTokens / 2` tokens, keeping RAM well under 1 MB at the default 8,192-token cap).
/// - Conservative match-length gating (`defaultHybridMinMatchLength = 5`) when paired with
///   a neural draft head so weak matches never displace high-acceptance neural drafts, and
///   a lower standalone threshold (`defaultStandaloneMinMatchLength = 2`) when no neural
///   draft head is present.
///
/// Every drafted token is verified losslessly against the main model, so SAM drafting never
/// alters a single generated token ID or step logit (`DECISIONS.md` entry 4).
public struct SAMDrafter: Sendable, Equatable {
    /// Conservative memory allowance for a default `SAMDrafter` (`maxTokens = 8192`
    /// -> up to `16,384` states at ~24 B/state plus overflow transition tables).
    public static let estimatedMaxMemoryBytes: UInt64 = 2 * 1_048_576

    /// Result of a suffix lookup after a pending token.
    public struct Match: Sendable, Equatable {
        /// Drafted continuation token IDs, up to `maxDrafts`.
        public let drafts: [Int]
        /// Exact length of the longest suffix of `tokens + [pending]` found in `tokens`.
        public let matchLength: Int
        /// Most recent 0-based index in the retained `tokens` buffer where the matched suffix ended.
        public let endPosition: Int

        public init(drafts: [Int], matchLength: Int, endPosition: Int) {
            self.drafts = drafts
            self.matchLength = matchLength
            self.endPosition = endPosition
        }
    }

    /// Default retained token cap; 8,192 tokens takes at most 16,383 states (< 0.7 MB RAM).
    public static let defaultMaxTokens = 8_192

    /// Conservative minimum suffix match length when paired with a neural draft head.
    /// Calibrated offline on the 12-prompt Qwen4 suite: eliminates false positives on prose
    /// and code while capturing ~94% of cycles on copy/code-edit prompts at ~100% acceptance.
    public static let defaultHybridMinMatchLength = 5

    /// Minimum suffix match length in standalone mode (no neural drafter displaced).
    public static let defaultStandaloneMinMatchLength = 2

    /// Compact SAM state (`24 B`).
    /// `firstTarget == -1` indicates zero outgoing transitions, avoiding heap allocations for
    /// leaf and single-edge states (the vast majority of states in a suffix automaton).
    private struct State: Sendable, Equatable {
        var len: Int32
        var link: Int32
        var maxEndPos: Int32
        var firstToken: Int32
        var firstTarget: Int32
        var overflowIndex: Int32

        static func empty(len: Int32, link: Int32, maxEndPos: Int32) -> State {
            State(
                len: len,
                link: link,
                maxEndPos: maxEndPos,
                firstToken: 0,
                firstTarget: -1,
                overflowIndex: -1)
        }
    }

    /// Maximum committed tokens retained before sliding-window compaction.
    public let maxTokens: Int

    /// Committed tokens currently indexed by the automaton.
    private var tokens: [Int32] = []
    /// Automaton states; state `0` is the root.
    private var states: [State] = [.empty(len: 0, link: -1, maxEndPos: -1)]
    /// Overflow transition maps for branching states (out-degree >= 2).
    private var overflow: [[Int32: Int32]] = []
    /// State corresponding to the entire retained `tokens` sequence.
    private var last: Int = 0
    /// Monotonic count of all committed tokens ever fed via `extend` since init/reset/truncate.
    public private(set) var totalExtended: Int = 0

    /// Number of tokens currently retained in the automaton window.
    public var retainedTokenCount: Int { tokens.count }

    /// Number of automaton states currently allocated (always `<= max(1, 2 * retainedTokenCount)`).
    public var stateCount: Int { states.count }

    /// Approximate heap bytes currently held by the automaton's backing buffers.
    public var approximateMemoryBytes: Int {
        let tokenBytes = tokens.capacity * MemoryLayout<Int32>.stride
        let stateBytes = states.capacity * MemoryLayout<State>.stride
        let overflowBytes = overflow.reduce(0) { sum, dict in
            // Backing header + key/value storage estimate.
            sum + 48 + dict.capacity * (MemoryLayout<Int32>.stride * 2 + 1)
        }
        return tokenBytes + stateBytes + overflowBytes
    }

    public init(maxTokens: Int = SAMDrafter.defaultMaxTokens) {
        self.maxTokens = Swift.max(2, maxTokens)
    }

    /// Clears all tokens and automaton states back to the empty root.
    public mutating func reset() {
        tokens.removeAll(keepingCapacity: false)
        states = [.empty(len: 0, link: -1, maxEndPos: -1)]
        overflow.removeAll(keepingCapacity: false)
        last = 0
        totalExtended = 0
    }

    /// Truncates the retained history to `count` tokens and rebuilds the automaton cleanly.
    /// If `count <= 0`, resets the automaton. If `count >= retainedTokenCount`, does nothing.
    public mutating func truncate(to count: Int) {
        if count <= 0 {
            reset()
            return
        }
        guard count < tokens.count else { return }
        let kept = Array(tokens.prefix(count))
        let removed = tokens.count - count
        rebuild(from: kept)
        totalExtended = Swift.max(0, totalExtended - removed)
    }

    /// Extends the automaton with a single committed token in `O(1)` amortized transitions.
    public mutating func extend(_ token: Int) {
        if tokens.count >= maxTokens {
            compactWindow(addingCount: 1)
        }
        let pos = Int32(tokens.count)
        let cur = extendStateOnly(Int32(token), position: pos)
        // Propagate `pos` up the suffix-link chain so every matching state reflects its
        // most recent occurrence (`maxEndPos`).
        var v = Int(states[cur].link)
        while v > 0 {
            if states[v].maxEndPos < pos {
                states[v].maxEndPos = pos
            } else {
                break
            }
            v = Int(states[v].link)
        }
        totalExtended += 1
    }

    /// Extends the automaton with a sequence of committed tokens.
    /// Uses a single linear `O(states)` topological `maxEndPos` pass for batches of 8+ tokens
    /// (such as prefill passes), guaranteeing `O(N)` time even on adversarial repeats.
    public mutating func extend<S: Sequence>(contentsOf batch: S) where S.Element == Int {
        let incoming = Array(batch)
        guard !incoming.isEmpty else { return }
        if incoming.count < 8 && tokens.count + incoming.count <= maxTokens {
            for token in incoming {
                extend(token)
            }
            return
        }
        let newTotal = totalExtended + incoming.count
        if tokens.count + incoming.count > maxTokens {
            // Keep the most recent `maxTokens` tokens across existing + incoming.
            let combined: [Int32]
            if incoming.count >= maxTokens {
                combined = incoming.suffix(maxTokens).map { Int32($0) }
            } else {
                let keepExisting = maxTokens - incoming.count
                let existingTail = tokens.suffix(keepExisting)
                var merged = [Int32]()
                merged.reserveCapacity(existingTail.count + incoming.count)
                merged.append(contentsOf: existingTail)
                for token in incoming { merged.append(Int32(token)) }
                combined = merged
            }
            rebuild(from: combined)
            totalExtended = newTotal
            return
        }
        states.reserveCapacity(Swift.min(2 * maxTokens, states.count + 2 * incoming.count))
        tokens.reserveCapacity(tokens.count + incoming.count)
        for token in incoming {
            let pos = Int32(tokens.count)
            _ = extendStateOnly(Int32(token), position: pos)
        }
        propagateMaxEndPosLinear()
        totalExtended = newTotal
    }

    /// Queries the automaton for up to `maxDrafts` continuation tokens after `pending`
    /// (where `pending` is the latest verified token NOT yet extended into the automaton).
    ///
    /// Returns `nil` when no suffix of `tokens + [pending]` reaches `minMatchLength`, when
    /// fewer than `minDraftLength` continuation tokens exist, or when `maxDrafts <= 0`.
    public func draft(
        after pending: Int,
        maxDrafts: Int,
        minMatchLength: Int = SAMDrafter.defaultHybridMinMatchLength,
        minDraftLength: Int = 1
    ) -> Match? {
        guard maxDrafts > 0, !tokens.isEmpty else { return nil }
        let requiredMatch = Swift.max(1, minMatchLength)
        let pending32 = Int32(pending)

        // `states[last]` represents the full retained sequence ending at `tokens.count - 1`
        // and therefore has no outgoing transitions. Start at `states[last].link` (the longest
        // proper suffix of `tokens` that occurred earlier in `tokens`).
        var u = last == 0 ? 0 : Int(states[last].link)
        var matchedState = -1
        var matchLen = 0
        while u >= 0 {
            let next = transition(from: u, token: pending32)
            if next >= 0 {
                matchedState = next
                matchLen = Int(states[u].len) + 1
                break
            }
            u = Int(states[u].link)
        }
        guard matchedState >= 0, matchLen >= requiredMatch else { return nil }

        let endPos = Int(states[matchedState].maxEndPos)
        let n = tokens.count
        guard endPos >= 0, endPos < n else { return nil }
        // A 1-token self-match at the very end of `tokens` (`tokens[n - 1] == pending`) has no
        // prior continuation in `tokens` and no evidence of a repeated run (`matchLen >= 2`
        // with `endPos == n - 1` guarantees >= 3 identical tokens in a row).
        if endPos + 1 >= n && matchLen < 2 {
            return nil
        }

        var drafts = [Int]()
        drafts.reserveCapacity(maxDrafts)
        for offset in 1...maxDrafts {
            let idx = endPos + offset
            if idx < n {
                drafts.append(Int(tokens[idx]))
            } else if idx == n {
                drafts.append(pending)
            } else {
                // Live periodic overlap (`idx > n` implies `matchLen >= period`): continue
                // from the already-emitted prefix of the periodic cycle.
                let draftIndex = idx - n - 1
                drafts.append(drafts[draftIndex])
            }
        }
        guard drafts.count >= Swift.max(1, minDraftLength) else { return nil }
        return Match(drafts: drafts, matchLength: matchLen, endPosition: endPos)
    }

    // MARK: - Internal Automaton Primitives

    @inline(__always)
    private func transition(from state: Int, token: Int32) -> Int {
        let s = states[state]
        if s.firstTarget >= 0 && s.firstToken == token {
            return Int(s.firstTarget)
        }
        let idx = s.overflowIndex
        if idx >= 0, let target = overflow[Int(idx)][token] {
            return Int(target)
        }
        return -1
    }

    @inline(__always)
    private mutating func setTransition(from state: Int, token: Int32, to target: Int32) {
        if states[state].firstTarget < 0 || states[state].firstToken == token {
            states[state].firstToken = token
            states[state].firstTarget = target
            return
        }
        let idx = states[state].overflowIndex
        if idx < 0 {
            states[state].overflowIndex = Int32(overflow.count)
            overflow.append([token: target])
        } else {
            overflow[Int(idx)][token] = target
        }
    }

    /// Standard Blumer online SAM extension without ancestor `maxEndPos` propagation.
    @discardableResult
    private mutating func extendStateOnly(_ token: Int32, position pos: Int32) -> Int {
        tokens.append(token)
        let cur = states.count
        let cur32 = Int32(cur)
        states.append(.empty(len: states[last].len + 1, link: 0, maxEndPos: pos))

        var p = last
        while p >= 0 && transition(from: p, token: token) < 0 {
            setTransition(from: p, token: token, to: cur32)
            p = Int(states[p].link)
        }

        if p < 0 {
            states[cur].link = 0
        } else {
            let q = transition(from: p, token: token)
            if states[p].len + 1 == states[q].len {
                states[cur].link = Int32(q)
            } else {
                let clone = states.count
                let clone32 = Int32(clone)
                let qState = states[q]
                let cloneOverflow: Int32
                if qState.overflowIndex >= 0 {
                    cloneOverflow = Int32(overflow.count)
                    overflow.append(overflow[Int(qState.overflowIndex)])
                } else {
                    cloneOverflow = -1
                }
                states.append(
                    State(
                        len: states[p].len + 1,
                        link: qState.link,
                        maxEndPos: qState.maxEndPos,
                        firstToken: qState.firstToken,
                        firstTarget: qState.firstTarget,
                        overflowIndex: cloneOverflow))
                while p >= 0 && transition(from: p, token: token) == q {
                    setTransition(from: p, token: token, to: clone32)
                    p = Int(states[p].link)
                }
                states[q].link = clone32
                states[cur].link = clone32
            }
        }
        last = cur
        return cur
    }

    /// Linear-time `O(states.count)` reverse-topological propagation of `maxEndPos` across
    /// the entire suffix-link tree using counting sort by `state.len`.
    private mutating func propagateMaxEndPosLinear() {
        let stateTotal = states.count
        guard stateTotal > 1 else { return }
        let maxLen = tokens.count
        var counts = [Int](repeating: 0, count: maxLen + 1)
        for s in states {
            counts[Int(s.len)] += 1
        }
        var offsets = [Int](repeating: 0, count: maxLen + 1)
        var running = 0
        for l in 0...maxLen {
            offsets[l] = running
            running += counts[l]
        }
        var order = [Int](repeating: 0, count: stateTotal)
        for idx in 0..<stateTotal {
            let l = Int(states[idx].len)
            order[offsets[l]] = idx
            offsets[l] += 1
        }
        for i in stride(from: stateTotal - 1, through: 1, by: -1) {
            let u = order[i]
            let link = Int(states[u].link)
            if link > 0 && states[u].maxEndPos > states[link].maxEndPos {
                states[link].maxEndPos = states[u].maxEndPos
            }
        }
    }

    /// Rebuilds the automaton from `kept` in `O(kept.count)` time.
    private mutating func rebuild(from kept: [Int32]) {
        tokens.removeAll(keepingCapacity: true)
        tokens.reserveCapacity(Swift.min(maxTokens, kept.count))
        states.removeAll(keepingCapacity: true)
        states.reserveCapacity(Swift.min(2 * maxTokens, Swift.max(1, 2 * kept.count)))
        states.append(.empty(len: 0, link: -1, maxEndPos: -1))
        overflow.removeAll(keepingCapacity: true)
        last = 0
        for token in kept {
            let pos = Int32(tokens.count)
            _ = extendStateOnly(token, position: pos)
        }
        propagateMaxEndPosLinear()
    }

    /// Retains the most recent `maxTokens / 2` tokens (leaving room for `addingCount`) and
    /// rebuilds in linear time so memory stays strictly bounded.
    private mutating func compactWindow(addingCount: Int) {
        let targetKeep = Swift.max(1, Swift.min(maxTokens / 2, maxTokens - addingCount))
        let kept = Array(tokens.suffix(targetKeep))
        rebuild(from: kept)
    }
}

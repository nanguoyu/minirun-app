import Foundation
import MinirunKit
import ModelAdapters
import StorageCore

/// Where a V4.1 run picks a conversation up from, where it puts it down, and
/// the shape the conversation is computed in.
///
/// Both files are of ``DeepSeekV41SessionState``'s format. A run with no
/// options is today's run, and its record carries no session entry at all.
///
/// - `firstTurnTokenCount`: the number of ids the chat encoding gives the
///   conversation's first user turn alone, with its generation prefix. ADR 0023
///   makes a conversation one generation: that block is prefilled at position
///   0 and every later id goes one pass each. With it, a run that has no usable
///   state **replays** in that shape; without it (nil) the whole prompt is the
///   block, which is right only for a first turn and is what a run without this
///   field did before replay existed.
/// - `restoreFrom`: the state an earlier turn left. Used when its ids are a
///   strict prefix of this run's prompt and it was opened with the same first
///   block. A file that is missing, refused (a different publication,
///   inference revision, geometry or split, a truncated file) or stale (the
///   conversation was edited) is replayed past, and the record says why.
/// - `writeTo`: where the state goes, at the cadence `checkpoint` names. The
///   last generated token has not been fed back; the next turn's prompt
///   continues with it.
/// - `laterTurns`: how a later turn's ids go in
///   (``DeepSeekV41LaterTurnShape``). The product's default is `block`: the
///   turn's ids as one block at their offset, in the memory plan's passes
///   (ADR 0023, amendment of 2026-12-05). The gate and its tooling state
///   `oneIDPerPass`, ADR 0023's canonical shape.
/// - `laterTurnBlocks`: in the block shape, each later turn's ids as prompt
///   positions, from the end-of-sentence id that closes the previous answer to
///   the end of the turn's generation prefix. A replay rebuilds the same
///   blocks from them. Empty: whatever follows the state is the turn's block.
public struct DeepSeekV41SessionOptions: Sendable, Equatable {
    /// When the state is written.
    public enum Checkpoint: String, Codable, Sendable {
        /// After every completed pass, prompt passes included, so a process
        /// that is killed keeps everything up to its last finished token.
        case everyPass = "every-pass"
        /// Once, when the workload is released: at the end of the turn, or
        /// when it is stopped between passes.
        case atRelease = "at-release"

        /// Capability-driven checkpoint cadence: writes after every pass when
        /// the OS enforces a per-process memory limit (Jetsam) or when memory
        /// pressure is elevated, and once at turn release otherwise.
        public static func capabilityDefault(
            processLimitBytes: UInt64? = StatedDeviceCeiling.runningProcessLimitBytes,
            underMemoryPressure: Bool = false
        ) -> Checkpoint {
            (processLimitBytes != nil || underMemoryPressure) ? .everyPass : .atRelease
        }

        /// The running device's default checkpoint cadence, derived from its
        /// per-process memory limit capability (`DECISIONS.md` entry 3).
        public static var platformDefault: Checkpoint {
            capabilityDefault()
        }
    }

    public var restoreFrom: URL?
    public var writeTo: URL?
    public var firstTurnTokenCount: Int?
    public var checkpoint: Checkpoint
    public var laterTurns: DeepSeekV41LaterTurnShape
    public var laterTurnBlocks: [Range<Int>]

    public init(
        restoreFrom: URL? = nil, writeTo: URL? = nil, firstTurnTokenCount: Int? = nil,
        checkpoint: Checkpoint = .platformDefault,
        laterTurns: DeepSeekV41LaterTurnShape = .block,
        laterTurnBlocks: [Range<Int>] = []
    ) {
        self.restoreFrom = restoreFrom
        self.writeTo = writeTo
        self.firstTurnTokenCount = firstTurnTokenCount
        self.checkpoint = checkpoint
        self.laterTurns = laterTurns
        self.laterTurnBlocks = laterTurnBlocks
    }
}

extension DeepSeekV41SessionOptions {
    /// Each later user turn's ids, as prompt positions, from the transcript
    /// alone: from the last id of the encoding of everything before the turn,
    /// which ends with the end-of-sentence id that closes the previous answer,
    /// to the end of the encoding through the turn, which ends with its
    /// generation prefix. Consecutive user messages are one turn, as the chat
    /// encoding merges them.
    ///
    /// The previous answer's last generated id is never fed while it is
    /// generated, so a continued turn's first new id is that closing id when
    /// the model closed its answer; when the answer was cut at its limit, the
    /// answer's own last id comes first and goes one pass, as it would have.
    ///
    /// - Parameters:
    ///   - isUser: one entry per message, in order: whether it is the user's.
    ///   - encodedLength: the encoded length of the first `n` messages.
    public static func laterTurnBlocks(
        isUser: [Bool], encodedLength: (_ messages: Int) throws -> Int
    ) rethrows -> [Range<Int>] {
        guard let firstUser = isUser.firstIndex(of: true) else { return [] }
        var blocks = [Range<Int>]()
        var index = firstUser + 1
        while index < isUser.count {
            guard isUser[index], !isUser[index - 1] else {
                index += 1
                continue
            }
            var last = index
            while last + 1 < isUser.count, isUser[last + 1] { last += 1 }
            let start = try encodedLength(index) - 1
            let end = try encodedLength(last + 1)
            if start >= 0, end > start { blocks.append(start..<end) }
            index = last + 1
        }
        return blocks
    }
}

/// The run record's account of the session: which path the prompt took, and
/// what was written.
public struct DeepSeekV41SessionRecord: Codable, Sendable, Equatable {
    public enum Path: String, Codable, Sendable {
        /// The prompt was the first turn's block.
        case firstTurn = "first-turn"
        /// A restored state held a prefix; the rest went one pass each.
        case continued
        /// No usable state: the first block, then every later id one pass each.
        case replayed
        /// The whole prompt in one prefill, for a run that stated no first-turn
        /// length. A conversation that states one never takes this path.
        case fullPrefill = "full-prefill"
    }

    public var restoredFrom: String?
    public var path: Path = .fullPrefill
    public var firstBlockTokens: Int?
    public var reusedPositions: Int?
    public var newTokens: Int?
    /// Passes a replay ran after its first block.
    public var replayedPasses: Int?
    /// The shape this run's later-turn ids went in: `one-id` or `block`.
    /// Absent in a record from before 2026-12-05, when every later id went
    /// one pass each.
    public var laterTurns: DeepSeekV41LaterTurnShape?
    /// The later turns this run took as one block each, by first position
    /// and length; absent when it took none.
    public var laterBlocks: [Block]?
    /// Every pass from the first prompt id this run fed to its first
    /// generated token: the first block's, one per single id, and each later
    /// block's.
    public var promptPasses: Int?

    public struct Block: Codable, Sendable, Equatable {
        public let start: Int
        public let tokens: Int
    }
    public var fallbackReason: String?
    public var restoreSeconds: Double?
    public var checkpoint: DeepSeekV41SessionOptions.Checkpoint?
    public var snapshotWrittenTo: String?
    public var snapshotBytes: UInt64?
    public var snapshotPositions: Int?
    public var snapshotTokenSHA256: String?
    /// The last write's seconds.
    public var snapshotSeconds: Double?
    public var snapshotRefusal: String?
    /// Every write this run made, and the seconds each took, in order.
    public var snapshotWrites: Int?
    public var snapshotWriteSeconds: [Double]?
    /// Bytes written by each snapshot call in order (full file bytes on a base
    /// write or compaction, appended delta frame bytes on a delta write, 0 on
    /// a no-op).
    public var snapshotWriteBytes: [UInt64]?
    /// Total bytes written across all snapshot calls in this run.
    public var snapshotTotalWrittenBytes: UInt64?
    /// Number of snapshot calls in this run that appended an incremental delta
    /// frame.
    public var snapshotDeltaWrites: Int?
    /// Number of delta frames chained after the base frame in the session file
    /// after the last write.
    public var snapshotDeltaFrames: Int?

    public init() {}

    mutating func record(
        _ schedule: DeepSeekV41PromptSchedule, statedFirstTurn: Bool, passTokens: Int
    ) {
        firstBlockTokens = schedule.block.isEmpty ? nil : schedule.block.count
        fallbackReason = schedule.fallbackReason
        laterTurns = schedule.laterTurns
        var position = schedule.startPosition
        var blocks = [Block]()
        for group in schedule.groups {
            if group.count > 1 { blocks.append(Block(start: position, tokens: group.count)) }
            position += group.count
        }
        laterBlocks = blocks.isEmpty ? nil : blocks
        let all = schedule.passCount(passTokens: passTokens)
        promptPasses = all
        switch schedule.path {
        case .continued(let reused):
            path = .continued
            reusedPositions = reused
            newTokens = schedule.passes.count
        case .replayed:
            path = .replayed
            let pass = Swift.max(1, passTokens)
            replayedPasses = all - (schedule.block.count + pass - 1) / pass
        case .firstTurn:
            path = statedFirstTurn ? .firstTurn : .fullPrefill
        }
    }
}

/// Writes a run's generation state at the cadence the session asks for, and
/// keeps the account of every write.
///
/// Its own type, and not three lines in the workload, so that the cadence is
/// testable without a container: the writer is a closure.
final class DeepSeekV41SessionCheckpointer {
    typealias Write = (_ url: URL) throws -> DeepSeekV41SessionSnapshotSummary

    let url: URL
    let cadence: DeepSeekV41SessionOptions.Checkpoint
    private(set) var writtenPositions: Int?
    private(set) var seconds: [Double] = []
    private(set) var writeBytes: [UInt64] = []
    private(set) var deltaWrites = 0
    private(set) var lastSummary: DeepSeekV41SessionSnapshotSummary?
    private(set) var lastRefusal: String?

    init(url: URL, cadence: DeepSeekV41SessionOptions.Checkpoint) {
        self.url = url
        self.cadence = cadence
    }

    /// After a pass completed. Writes only at `everyPass`.
    func passCompleted(positions: Int, write: Write) {
        guard cadence == .everyPass else { return }
        perform(positions: positions, write: write)
    }

    /// At release. Writes unless the state at these positions is already on
    /// disk, which it is after the last pass of an `everyPass` run.
    ///
    /// - Parameter positions: nil when there is no state at a pass boundary to
    ///   write: a pass threw and dropped it. Whatever an earlier pass wrote
    ///   stays, which is the point of writing every pass.
    func released(positions: Int?, write: Write) {
        guard let positions else {
            if writtenPositions == nil {
                lastRefusal = "no complete generation state to write"
            }
            return
        }
        guard writtenPositions != positions else { return }
        perform(positions: positions, write: write)
    }

    private func perform(positions: Int, write: Write) {
        let started = MonotonicClock.now()
        do {
            let summary = try write(url)
            lastSummary = summary
            writtenPositions = positions
            lastRefusal = nil
            writeBytes.append(summary.writtenBytes)
            if summary.isDelta { deltaWrites += 1 }
        } catch {
            lastRefusal = "\(error)"
            writeBytes.append(0)
        }
        seconds.append(MonotonicClock.seconds(since: started))
    }

    func fill(_ record: inout DeepSeekV41SessionRecord) {
        record.checkpoint = cadence
        if let summary = lastSummary {
            record.snapshotWrittenTo = url.path
            record.snapshotBytes = summary.fileBytes
            record.snapshotPositions = summary.positions
            record.snapshotTokenSHA256 = summary.tokenSHA256
            record.snapshotDeltaFrames = summary.deltaFrameCount
        }
        record.snapshotRefusal = lastRefusal
        record.snapshotSeconds = seconds.last
        record.snapshotWrites = seconds.count
        record.snapshotWriteSeconds = seconds
        if !writeBytes.isEmpty {
            record.snapshotWriteBytes = writeBytes
            record.snapshotTotalWrittenBytes = writeBytes.reduce(0, +)
            record.snapshotDeltaWrites = deltaWrites
        }
    }
}

/// The publication facts a session file is bound to, from what the factory
/// already opened.
extension DeepSeekV41SessionBinding {
    init(authority: ArtifactRuntimeAuthority, indexData: Data) {
        self.init(
            publicationRevision: authority.evidence.repository.revision,
            indexSHA256: SHA256.hexString(SHA256.hash(indexData)))
    }
}

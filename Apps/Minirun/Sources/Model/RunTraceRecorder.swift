import CryptoKit
import Darwin
import Foundation
import MinirunKit
import StorageCore

/// One run's flight recorder: append-only NDJSON, flushed to the disk after
/// every line, kept where the app container can be pulled off a phone.
///
/// ## Why it exists
///
/// A Jetsam kill produces no terminal event, no summary, and no log the app can
/// write afterwards — the process is simply gone. Twice now the only evidence
/// of a V4.1 kill on the owner's iPhone has been the operating system's own
/// report (`vm-pageshortage`, a resident figure) and a conversation document
/// whose settings said what the chat *intended*. Neither says what the run was
/// holding at the moment it died, which block it was in, or whether the budget
/// was being enforced at all.
///
/// So every run writes its own trace as it goes:
///
/// ```text
/// Library/Application Support/<bundle>/RunTraces/<conversationID>-<startISO>.ndjson
/// ```
///
/// one JSON object per line — `start`, then a `sample` per telemetry event,
/// then `end`. Each line is `write(2)`n and `fsync(2)`d before the call returns,
/// so what the file holds is what had happened by the last line in it. A run
/// that is killed leaves a truncated trace, and a truncated trace is the point.
///
/// ## What a sample carries, and why it carries two footprints
///
/// `footprintBytes` is `phys_footprint` — the number iOS enforces its per-process
/// limit against — and `residentBytes` is `resident_size`, which is roughly the
/// `rpages` figure a Jetsam report prints. They disagree in both directions:
/// footprint counts compressed, IOKit and purgeable pages that resident does
/// not, and resident counts clean file-backed pages that footprint does not. A
/// trace that carried one of them could not answer the first question a kill
/// raises, which is *which one grew*. `budgetedFootprintBytes` is the third
/// number and the only one the budget is compared against: on V4.1 that is
/// `footprint - entry`, because the run does not begin in an empty process.
///
/// ## It is also the run record
///
/// Since format 2 a finished trace holds what an experiment record needs
/// without the conversation: the build, the device and its OS, the model's
/// repository and publication revision, the budget and the plan, a `token`
/// line per token with its seconds, and an `end` line with the prefill and
/// decode seconds, the bytes read, the peak against the budget, the sentry and
/// the thermal trail. The Instruments panel shares a conversation's latest
/// trace as a file (**Share run record**), which is how a record leaves a
/// TestFlight build, whose container a Mac cannot read.
/// `Tools/run_record/summarize_run_record.py` prints that summary;
/// `Tools/v41_flash/read_run_trace.py` prints the samples as a table.
///
/// ## What it holds of the conversation
///
/// Token ids decode to the text, so by default a trace holds none: the prompt
/// and the reply are there as a count and a SHA-256 of each id sequence
/// (``digest(of:)``), which is enough to compare a run with a reference whose
/// ids are known. Only with the development setting ``TokenIDsSetting`` on
/// does a trace record the ids themselves, for a gate run, and its start line
/// says which kind it is (`containsTokenIDs`). A trace never holds prompt or
/// reply text. Deleting a conversation deletes its traces, and a launch
/// deletes the traces of conversations that are gone. On iPhone and iPad the
/// files are protected until the device is first unlocked after a restart
/// (``fileProtection``).
///
/// ## What it is not
///
/// It is not telemetry for a screen, and nothing reads it back into the app.
/// The newest ``Retention/keep`` traces are kept and older ones are deleted
/// when a run starts, so the directory stays a few megabytes.
final class RunTraceRecorder: @unchecked Sendable {

    /// The shape of the lines. A trace with no `format` on its start line is
    /// format 1, which had no `token` lines and none of the record fields.
    static let format = 2

    /// The development setting that records token ids in run records.
    ///
    /// Off by default: a `UserDefaults` key, read when each run starts, set by
    /// the switch **Record token ids in run records** on the App's
    /// Development page (``DevelopmentSwitches/recordTokenIDs``), so a
    /// TestFlight build can turn it on for a gate run.
    enum TokenIDsSetting {
        static let defaultsKey = "minirun.development.recordTokenIDsInRunRecords"

        static func isEnabled(in defaults: UserDefaults = .standard) -> Bool {
            defaults.bool(forKey: defaultsKey)
        }
    }

    /// SHA-256 of an id sequence, as lowercase hex: the ids in decimal,
    /// joined by commas with no spaces (`8448,1997,1924`). The empty sequence
    /// is the digest of no bytes. `Tools/run_record/summarize_run_record.py`
    /// computes the same over a reference's ids.
    static func digest(of ids: [Int]) -> String {
        let text = ids.map(String.init).joined(separator: ",")
        return SHA256.hash(data: Data(text.utf8))
            .map { String(format: "%02x", $0) }.joined()
    }

    /// iOS data protection for a trace and its directory.
    ///
    /// `.completeUntilFirstUserAuthentication` and not `.complete`: under
    /// `.complete` a file's key is discarded about ten seconds after the
    /// device locks, and a run that goes on writing then (a reply that
    /// continues in the background on an iPad, or the end line of a run the
    /// lock stopped) would fail its next `write`, close the trace and lose the
    /// end of the record, which is the part a stopped or killed run is
    /// examined for. Until first unlock after a restart the files cannot be
    /// read at all.
    #if os(iOS)
        static let fileProtection = FileProtectionType.completeUntilFirstUserAuthentication
    #endif

    enum Retention {
        /// Traces kept on disk. Twenty is about two evenings of chats and a few
        /// megabytes; the number is here so the reason is one edit away from
        /// the value.
        static let keep = 20
    }

    // MARK: The three line shapes

    /// The platform memory policy a run was admitted under. V4.1 states one;
    /// every other model leaves it absent rather than inventing terms.
    struct PolicyLine: Codable, Equatable {
        let name: String
        let floorBytes: UInt64
        let transientExecutionBytes: UInt64
        let pinnedTransientExecutionBytes: UInt64
        let budgetOvershootAllowanceBytes: UInt64
        /// The prefill pass the policy's transient envelope holds; a longer
        /// first block is prefilled in passes the run's plan prices. Neither
        /// it nor the length of a conversation is a policy limit.
        let envelopePassTokens: Int
        /// The longest prefill pass the policy runs at any budget, absent
        /// where the budget alone decides.
        let maximumPassTokens: Int?
        /// The conversation the policy's floor is priced to hold.
        let floorPromptTokens: Int
        let floorNewTokens: Int
        let expertPoolSlots: Int
        let headWindowRows: Int
        let boundsLiveOperands: Bool
        let isExperimental: Bool
        /// What each pinned block adds to `pinnedTransientExecutionBytes`;
        /// absent where the policy states none (the Mac) and in older traces.
        var pinnedTransientBytesPerBlock: UInt64? = nil
    }

    struct PinPlanLine: Codable, Equatable {
        let pinnedBytes: UInt64
        let pinnedLayerCount: Int
        let pinsOutputHead: Bool
        let workingFloorBytes: UInt64
        /// The budget the plan was made for. Format 2.
        var budgetBytes: UInt64? = nil
    }

    /// What the run ran on. Format 2.
    struct DeviceLine: Codable, Equatable {
        /// `hw.machine` on iPhone and iPad (`iPhone17,1`), `hw.model` on a Mac
        /// (`Mac15,9`): the identifier that names the hardware.
        let model: String?
        let physicalMemoryBytes: UInt64
        let osName: String
        let osVersion: String
        let osBuild: String?

        static func current() -> DeviceLine {
            let os = OSInfo.current()
            #if os(iOS)
                let model = Sysctl.string("hw.machine")
            #else
                let model = Sysctl.string("hw.model")
            #endif
            return DeviceLine(
                model: model, physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory,
                osName: os.name, osVersion: os.version, osBuild: os.build)
        }
    }

    /// The App build that wrote the trace. Format 2.
    struct BuildLine: Codable, Equatable {
        /// `CFBundleShortVersionString`, e.g. `0.7`.
        let version: String?
        /// `CFBundleVersion`, e.g. `2026120501`.
        let build: String?
        let gitRevision: String

        static func current(bundle: Bundle = .main) -> BuildLine {
            BuildLine(
                version: bundle.object(forInfoDictionaryKey: "CFBundleShortVersionString")
                    as? String,
                build: bundle.object(forInfoDictionaryKey: "CFBundleVersion") as? String,
                gitRevision: BuildInfo.gitRevision)
        }
    }

    /// The published model files the run read: the repository and the
    /// immutable commit that full verification bound. Format 2.
    struct PublicationLine: Codable, Equatable {
        let repository: String
        let revision: String
    }

    struct Start: Codable, Equatable {
        var kind = "start"
        var format: Int? = RunTraceRecorder.format
        let at: Date
        let conversation: String
        let model: String
        let scale: String
        let declaredBudgetBytes: UInt64
        let maximumNewTokens: Int
        let promptTokenCount: Int?
        let policy: PolicyLine?
        let pinPlan: PinPlanLine?
        /// What the process was already holding when the run was handed over.
        let footprintBytes: UInt64
        let residentBytes: UInt64
        /// `os_proc_available_memory()`, where the platform has it.
        let availableBytes: UInt64?
        let gitRevision: String?
        // Format 2: what an experiment record needs without the conversation.
        var build: BuildLine? = nil
        var device: DeviceLine? = nil
        var publication: PublicationLine? = nil
        /// The budget the chat states. `declaredBudgetBytes` is the one the run
        /// was admitted at, and the two differ where V4.1 admission ran the
        /// turn at a lower rung the device could fund.
        var statedBudgetBytes: UInt64? = nil
        /// What the dial priced the plan against: `os_proc_available_memory()`
        /// on iPhone and iPad, physical memory on a Mac.
        var deviceCeilingBytes: UInt64? = nil
        /// Whether this trace records token ids: the prompt's here, and a
        /// token's on its `token` line and the reply's on the `end` line.
        /// False unless ``TokenIDsSetting`` was on when the run started.
        var containsTokenIDs: Bool? = nil
        /// ``digest(of:)`` of the prompt's ids, always.
        var promptTokenIDsSHA256: String? = nil
        /// The prompt as the runner received it, only when
        /// `containsTokenIDs`.
        var promptTokenIDs: [Int]? = nil
        /// Metal GPU capability snapshot captured when the run starts.
        var gpuCapabilities: MetalCapabilities? = nil
    }

    /// One token, as the runner produced it. Format 2.
    ///
    /// Its seconds, and its id only when the trace records ids; never its
    /// text. Each line is on disk before the next pass starts, so a killed
    /// run keeps the pace of every pass it finished.
    struct Token: Codable, Equatable {
        var kind = "token"
        let index: Int
        var id: Int? = nil
        /// `secondsSincePreviousToken`: the wall seconds of the pass that
        /// produced it, which for the prefill token is the prefill pass.
        let seconds: Double
        let prefill: Bool
        /// The stream reader's share of the pass, where the run has one
        /// (Qwen4): busy seconds, bytes, the pass's wait. Written since
        /// 2026-12-06.
        var reader: RunStreamReaderPass? = nil
    }

    struct ThermalLine: Codable, Equatable {
        let state: String
        let atSeconds: Double
        let phase: String
    }

    struct Sample: Codable, Equatable {
        var kind = "sample"
        /// `"telemetry"` for a line the runner's own event produced, `"timer"`
        /// for one the ``Heartbeat`` took on its own.
        ///
        /// They are not interchangeable and a reader must not average them: a
        /// telemetry line's run-basis numbers were measured by the runner at
        /// that instant, where a timer line carries the last basis the runner
        /// published beside footprints the recorder measured itself. Only the
        /// two absolute footprints mean the same thing on both.
        var source = "telemetry"
        let elapsed: TimeInterval
        let stage: String
        let phase: String
        /// The block the run had reached, from the phase detail the runner
        /// publishes. Nil between blocks and during preparation.
        let block: Int?
        let blockCount: Int?
        let footprintBytes: UInt64
        let residentBytes: UInt64
        /// The current value **on the budget's own basis**. Compare this one
        /// against `declaredBudgetBytes`, never `footprintBytes`.
        let budgetedFootprintBytes: UInt64
        let peakFootprintBytes: UInt64
        let entryFootprintBytes: UInt64?
        let declaredBudgetBytes: UInt64
        let availableBytes: UInt64?
        let mlxActiveBytes: UInt64
        let mlxCacheBytes: UInt64
        let sentryChecks: UInt64?
        let sentryWorstOvershootBytes: UInt64?
        let tokens: Int
        /// Format 2, telemetry lines only: the timer cannot see it.
        var thermalState: String? = nil
        /// Format 2, timer lines only: the process's pages the system holds
        /// compressed (`task_vm_info.compressed`), part of `footprintBytes`.
        /// Absent in traces written before 2026-12-05.
        var compressedBytes: UInt64? = nil
    }

    /// What the runner accepted the run with: its effective knobs, among
    /// them the dense read-ahead it holds (`deterministicReadAheadLayers`,
    /// `readAheadReserveBytes`). Format 2, written since 2026-12-05.
    struct Accepted: Codable, Equatable {
        var kind = "accepted"
        let elapsed: TimeInterval
        let declaredBudgetBytes: UInt64
        let knobs: RunKnobs
        /// What the budget bought, for a runner that states it this way
        /// (Qwen4's rung, what it holds and what streams); absent otherwise.
        var residency: RunResidency? = nil
    }

    /// One pass's wall time as the runner attributed it: what the
    /// Instruments panel shows for it, so a shared record carries the split
    /// and not only the total. Format 2, written since 2026-12-05.
    struct Pass: Codable, Equatable {
        var kind = "pass"
        /// 0 for the prefill pass, then the token index each decode pass
        /// produced; absent when the runner did not number it.
        let index: Int?
        let prefill: Bool
        let seconds: Double
        /// The passes `seconds` covers, when more than one: a prompt read in
        /// several passes is attributed as one prefill.
        var passes: Int? = nil
        /// Seconds of each term inside the pass, by the runner's term name.
        let terms: [String: Double]
        /// Terms reported beside the pass (work that overlapped it), absent
        /// when there are none.
        var beside: [String: Double]? = nil
        /// How many times each term of `beside` ran, for those the runner
        /// counted: Qwen4's native pass counts its host waits under
        /// `nativeLayerGPU`, whose seconds are the GPU's. Absent when none
        /// counted. Written since 2026-12-13.
        var besideCounts: [String: Int]? = nil
        /// A speculative pass's drafts and the leading drafts it accepted
        /// (Qwen4's MTP cycle); absent for a pass that verified none.
        /// Written since 2026-12-07.
        var drafted: Int? = nil
        var accepted: Int? = nil
        /// How the pass's routed experts were read: reads of each kind
        /// (`tileReads` v1, `bundleReads` v2), `missedExperts`, `bytes`, the
        /// summed `readSeconds` and `queueSeconds`, and `maxInFlight`. Absent
        /// where the runner does not count them. Written since 2026-12-11.
        var expertReads: RunExpertReads? = nil
        /// Layers the pass timed dispatch by dispatch: each dispatch's name,
        /// the GPU seconds of the command buffer it ran in alone, and the
        /// bytes it read. Qwen4's native pass writes one layer of each kind
        /// on a reply's first native decode pass; absent on every other
        /// pass. Written since 2026-12-13.
        var dispatchProfiles: [RunDispatchProfile]? = nil
        /// A short FP32 FMA chain run right after the pass, outside its
        /// `seconds` and the token's: its FMAs, its command buffer's GPU
        /// seconds, its rate, which follows the GPU's clock, and the host's
        /// seconds for it. Qwen4's decode passes; absent on the prefill.
        /// Written since 2026-12-13.
        var fmaSample: RunFMASample? = nil
        /// Native held-walk inter-command-buffer gaps measured beside the pass;
        /// absent when no native held walk ran.
        var walkGaps: RunWalkGaps? = nil

        init(_ summary: RunPhaseSummary) {
            walkGaps = summary.walkGaps
            fmaSample = summary.fmaSample
            dispatchProfiles = summary.dispatchProfiles
            drafted = summary.draftedTokens
            accepted = summary.acceptedDrafts
            expertReads = summary.expertReads
            index = summary.passIndex
            prefill = summary.passKind == .prefill
            seconds = summary.passSeconds
            passes = summary.passCount > 1 ? summary.passCount : nil
            terms = summary.insideTerms.reduce(into: [:]) { $0[$1.name, default: 0] += $1.seconds }
            let outside = summary.besideTerms.reduce(into: [String: Double]()) {
                $0[$1.name, default: 0] += $1.seconds
            }
            beside = outside.isEmpty ? nil : outside
            let counted = summary.besideTerms.reduce(into: [String: Int]()) {
                if let count = $1.count { $0[$1.name, default: 0] += count }
            }
            besideCounts = counted.isEmpty ? nil : counted
        }
    }

    struct End: Codable, Equatable {
        var kind = "end"
        let at: Date
        let elapsed: TimeInterval
        let outcome: String
        let tokens: Int
        let peakFootprintBytes: UInt64?
        let budgetRespected: Bool?
        let namedError: String?
        // Format 2: the run's own figures, from its last telemetry and summary.
        // Absent means the run did not report it, never a measured zero.
        /// ``digest(of:)`` of the generated ids, always.
        var tokenIDsSHA256: String? = nil
        /// The generated ids, only when the start line's `containsTokenIDs`.
        var tokenIDs: [Int]? = nil
        var declaredBudgetBytes: UInt64? = nil
        /// Present where the budget bounds what the run adds above the
        /// footprint it started from; `peakFootprintBytes` is then on that basis.
        var entryFootprintBytes: UInt64? = nil
        var prefillSeconds: Double? = nil
        var decodeSeconds: Double? = nil
        var decodeTokens: Int? = nil
        /// Completed decode tokens over decode seconds, prefill excluded.
        var tokensPerSecond: Double? = nil
        var bytesRead: UInt64? = nil
        var prefillBytesRead: UInt64? = nil
        /// Decode bytes over completed decode tokens, prefill excluded.
        var bytesPerToken: UInt64? = nil
        var sentryChecks: UInt64? = nil
        var sentryWorstOvershootBytes: UInt64? = nil
        var sentryAllowanceBytes: UInt64? = nil
        var thermalState: String? = nil
        var thermalTrail: [ThermalLine]? = nil
        var lowPowerMode: Bool? = nil
        var logitsDigest: String? = nil
        /// `eos` when the last generated id is the end-of-turn id (counted in
        /// `tokens`: the prefill's id, the decode tokens, and that one is the
        /// last of them), `length` at the limit; absent when the runner did
        /// not say.
        var finishReason: String? = nil
        var heldExpertsPerLayer: Int? = nil
        var heldExpertBytes: UInt64? = nil
        var expertCachePolicy: String? = nil
        var expertCacheHits: Int? = nil
        var expertCacheMisses: Int? = nil
        var decodeExpertCacheHits: Int? = nil
        var decodeExpertCacheMisses: Int? = nil
        var expertBytesPerToken: UInt64? = nil
        /// Decode ids over the main model's decode passes, where the run
        /// drafted (Qwen4's MTP); absent for a run that decoded one id a
        /// pass. With the drafts and the accepted ones over the run.
        /// Written since 2026-12-07.
        var tokensPerMainPass: Double? = nil
        var draftedTokens: Int? = nil
        var acceptedDrafts: Int? = nil
        /// Which pass the reply's decode steps took, for a runner that has
        /// more than one (Qwen4): `native` when a step went through the native
        /// pass the Development switch asks for, else `mlx`; the one-token
        /// steps through the native pass and those it left to MLX's, the
        /// verify passes of drafting ahead (MLX's, none while the switch is
        /// on), and the bytes the native pass held against its plan's.
        /// Written since 2026-12-12. With the switch Overlap expert reads
        /// (Qwen4) on as well (on by default on iPhone and iPad, off on the
        /// Mac), `overlappedLayers`: the layers whose held experts ran while
        /// their missing ones were read, summed over the reply's native steps;
        /// absent with it off. Written since 2026-12-13. `prefetch` is absent
        /// from App replies (kept in the schema for package runs and older
        /// records). With a native step,
        /// the probe made after the reply's
        /// last decode step (`readProbe`): the bytes each read repeat read,
        /// each repeat's GPU seconds and GB/s, and the FMA rates in FP32,
        /// FP16 and both interleaved, five rounds after a warm-up. Each
        /// round's FP16 over FP32 and interleaved over FP32 are what a phone
        /// run of it is for: whether a half-precision kernel can be faster
        /// on that GPU. Written since 2026-12-13.
        var decodePass: RunDecodePass? = nil
        /// Cumulative Dual-FD Selective UBC Victim Cache stats for this turn;
        /// absent when disabled or unsupported by the runner.
        var ubcVictimCache: RunUBCVictimCacheStats? = nil
        /// Aggregate native held-walk gaps summed across this turn's native
        /// passes; absent when no pass measured walk gaps.
        var walkGaps: RunWalkGaps? = nil
        /// Metal GPU capability snapshot reported at run end.
        var gpuCapabilities: MetalCapabilities? = nil
    }

    // MARK: Location

    /// The real location, beside `Conversations/` and named the same way.
    ///
    /// `bundleIdentifier` is nil in some unit-test host configurations, so the
    /// fallback is spelled out rather than force-unwrapped into a crash nobody
    /// can reproduce — the identifier a pull off the device names:
    /// `devicectl device copy from --domain-type appDataContainer
    /// --domain-identifier wang.wangdongdong.minirun`.
    static func applicationSupportDirectory(
        fileManager: FileManager = .default
    ) throws -> URL {
        let base = try fileManager.url(
            for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil,
            create: true)
        return base
            .appendingPathComponent(
                Bundle.main.bundleIdentifier ?? "wang.wangdongdong.minirun",
                isDirectory: true)
            .appendingPathComponent("RunTraces", isDirectory: true)
    }

    /// `<conversationID>-<startISO>.ndjson`, with the timestamp in ISO 8601's
    /// basic form so the name carries no colon and sorts chronologically inside
    /// one conversation.
    static func filename(conversationID: UUID, startedAt: Date) -> String {
        let formatter = ISO8601DateFormatter()
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.formatOptions = [
            .withYear, .withMonth, .withDay, .withTime, .withTimeZone,
        ]
        return "\(conversationID.uuidString)-\(formatter.string(from: startedAt)).ndjson"
    }

    /// The trace of a conversation's latest run in `directory`, or nil when
    /// there is none.
    ///
    /// By name, not by modification date: within one conversation the names
    /// differ only in a fixed-width basic-form timestamp, so the last name is
    /// the latest start, and a trace that was still being written when an
    /// older one was touched cannot overtake it.
    static func latestTrace(
        in directory: URL, conversationID: UUID, fileManager: FileManager = .default
    ) -> URL? {
        let prefix = conversationID.uuidString + "-"
        guard let names = try? fileManager.contentsOfDirectory(atPath: directory.path) else {
            return nil
        }
        return names
            .filter { $0.hasPrefix(prefix) && $0.hasSuffix(".ndjson") }
            .max()
            .map { directory.appendingPathComponent($0, isDirectory: false) }
    }

    /// The trace of the run that wrote one reply of a conversation, or nil
    /// when it is no longer in `directory`.
    static func trace(
        forReply replyID: UUID, in messages: [Message], directory: URL, conversationID: UUID,
        fileManager: FileManager = .default
    ) -> URL? {
        guard let index = messages.firstIndex(where: { $0.id == replyID }),
            messages[index].role == .assistant,
            let names = try? fileManager.contentsOfDirectory(atPath: directory.path)
        else { return nil }
        let reply = messages[index]
        // A run starts after the message that asked for it and before its
        // reply is saved. Names keep whole seconds, hence the second of slack.
        let asked = messages[..<index].last(where: { $0.role == .user })?.createdAt
        let earliest = (asked ?? .distantPast).timeIntervalSince1970.rounded(.down) - 1
        let latest = reply.createdAt.timeIntervalSince1970 + 1
        let prefix = conversationID.uuidString + "-"
        let formatter = ISO8601DateFormatter()
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.formatOptions = [.withYear, .withMonth, .withDay, .withTime, .withTimeZone]
        // A reply written again is the newer run.
        return names
            .filter { name in
                guard name.hasPrefix(prefix), name.hasSuffix(".ndjson"),
                    let start = formatter.date(
                        from: String(name.dropFirst(prefix.count).dropLast(".ndjson".count)))
                else { return false }
                let seconds = start.timeIntervalSince1970
                return seconds >= earliest && seconds <= latest
            }
            .max()
            .map { directory.appendingPathComponent($0, isDirectory: false) }
    }

    // MARK: What a trace holds

    /// The fields that carry token ids: the prompt's on a start line, a
    /// token's on its token line, the reply's on the end line.
    static let tokenIDFields = ["promptTokenIDs", "id", "tokenIDs"]

    /// What a trace on disk holds of the conversation, read from its contents.
    enum Contents: Equatable {
        /// Every line parses and none carries a token id field.
        case noTokenIDs
        /// At least one line carries a token id field. `flagged` is true when
        /// the start line says `containsTokenIDs: true`, which only a run with
        /// ``TokenIDsSetting`` on writes.
        case tokenIDs(flagged: Bool)
        /// Unreadable, a line that does not parse (a write cut off by a kill,
        /// or anything else), no start line, or a format newer than this
        /// build's. Its contents are unknown, so it is treated as holding ids.
        case unknown
    }

    /// Decides from the file, never from the flag alone: a trace written
    /// before the flag existed, or one whose flag says false, holds ids when
    /// any line carries an id field.
    static func contents(of url: URL) -> Contents {
        guard let data = try? Data(contentsOf: url) else { return .unknown }
        var hasIDs = false
        var flagged = false
        var sawStart = false
        for line in data.split(separator: UInt8(ascii: "\n")) where !line.isEmpty {
            let lineResult: (valid: Bool, isStart: Bool, formatValid: Bool, flagged: Bool, hasIDs: Bool) =
                autoreleasepool {
                    guard
                        let object = try? JSONSerialization.jsonObject(with: Data(line))
                            as? [String: Any]
                    else { return (false, false, true, false, false) }
                    let isStart = object["kind"] as? String == "start"
                    var formatValid = true
                    var lineFlagged = false
                    if isStart {
                        if let format = object["format"] {
                            guard let number = format as? Int, number <= Self.format else {
                                formatValid = false
                                return (true, true, false, false, false)
                            }
                        }
                        lineFlagged = object["containsTokenIDs"] as? Bool == true
                    }
                    let lineHasIDs = tokenIDFields.contains(where: { object[$0] != nil })
                    return (true, isStart, formatValid, lineFlagged, lineHasIDs)
                }
            guard lineResult.valid, lineResult.formatValid else { return .unknown }
            if lineResult.isStart {
                sawStart = true
                flagged = lineResult.flagged
            }
            if lineResult.hasIDs { hasIDs = true }
        }
        guard sawStart else { return .unknown }
        return hasIDs ? .tokenIDs(flagged: flagged) : .noTokenIDs
    }

    /// Whether a trace may hold token ids. Fails closed: true unless every
    /// line of the file was read and none carries an id field.
    static func containsTokenIDs(_ url: URL) -> Bool {
        contents(of: url) != .noTokenIDs
    }

    /// The upgrade from a build that recorded ids without being asked to.
    ///
    /// A trace that holds ids its start line does not flag as asked for (the
    /// first format 2 build wrote them with no flag and no setting) is
    /// rewritten without them: the id fields are removed, the digests a
    /// current trace carries are put in their place, the flag is set to
    /// false, and the new file replaces the old one atomically. A trace that
    /// cannot be rewritten that way, because a line does not parse or the
    /// file cannot be read or written, is deleted instead. A trace whose run
    /// had the setting on keeps its ids. Run at launch, before any run can be
    /// writing.
    static func removeUnrequestedTokenIDs(
        in directory: URL, fileManager: FileManager = .default
    ) {
        guard let names = try? fileManager.contentsOfDirectory(atPath: directory.path) else {
            return
        }
        for name in names where name.hasSuffix(".ndjson") {
            let url = directory.appendingPathComponent(name, isDirectory: false)
            switch contents(of: url) {
            case .noTokenIDs, .tokenIDs(flagged: true):
                continue
            case .unknown:
                // Unknown contents stay labelled as holding ids; only a file
                // that held unrequested ids is changed.
                if heldUnrequestedIDs(url) { try? fileManager.removeItem(at: url) }
            case .tokenIDs(flagged: false):
                if !rewriteWithoutTokenIDs(url) { try? fileManager.removeItem(at: url) }
            }
        }
    }

    /// For a file that does not parse whole: whether any line that does
    /// parse carries an id field, or any line names one.
    private static func heldUnrequestedIDs(_ url: URL) -> Bool {
        guard let data = try? Data(contentsOf: url) else { return false }
        var flagged = false
        var held = false
        for line in data.split(separator: UInt8(ascii: "\n")) where !line.isEmpty {
            autoreleasepool {
                if let object = try? JSONSerialization.jsonObject(with: Data(line))
                    as? [String: Any]
                {
                    if object["kind"] as? String == "start" {
                        flagged = object["containsTokenIDs"] as? Bool == true
                    }
                    if tokenIDFields.contains(where: { object[$0] != nil }) { held = true }
                } else if let text = String(data: Data(line), encoding: .utf8),
                    tokenIDFields.contains(where: { text.contains("\"\($0)\"") })
                {
                    held = true
                }
            }
        }
        return held && !flagged
    }

    private static func rewriteWithoutTokenIDs(_ url: URL) -> Bool {
        guard let data = try? Data(contentsOf: url) else { return false }
        var output = Data()
        for line in data.split(separator: UInt8(ascii: "\n")) where !line.isEmpty {
            let encoded: Data? = autoreleasepool {
                guard
                    var object = try? JSONSerialization.jsonObject(with: Data(line))
                        as? [String: Any]
                else { return nil }
                switch object["kind"] as? String {
                case "start":
                    if let ids = object["promptTokenIDs"] as? [Int] {
                        object["promptTokenIDsSHA256"] = digest(of: ids)
                    }
                    object["containsTokenIDs"] = false
                case "end":
                    if let ids = object["tokenIDs"] as? [Int] {
                        object["tokenIDsSHA256"] = digest(of: ids)
                    }
                default:
                    break
                }
                for field in tokenIDFields { object.removeValue(forKey: field) }
                return try? JSONSerialization.data(
                    withJSONObject: object, options: [.sortedKeys, .withoutEscapingSlashes])
            }
            guard let encoded else { return false }
            output.append(encoded)
            output.append(UInt8(ascii: "\n"))
        }
        #if os(iOS)
            let options: Data.WritingOptions = [.atomic, .completeFileProtectionUntilFirstUserAuthentication]
        #else
            let options: Data.WritingOptions = [.atomic]
        #endif
        do {
            try output.write(to: url, options: options)
            return contents(of: url) == .noTokenIDs
        } catch {
            return false
        }
    }

    /// Deletes every trace of one conversation, the one being written
    /// included: a deleted chat leaves no record of its runs.
    static func deleteTraces(
        in directory: URL, conversationID: UUID, fileManager: FileManager = .default
    ) {
        removeTraces(in: directory, fileManager: fileManager) {
            $0.hasPrefix(conversationID.uuidString + "-")
        }
    }

    /// Deletes the traces of every conversation not in `kept`: the ones a
    /// deletion missed, and all of them once every chat is gone.
    static func removeOrphans(
        in directory: URL, keeping kept: Set<UUID>, fileManager: FileManager = .default
    ) {
        removeTraces(in: directory, fileManager: fileManager) { name in
            // `<UUID>-<startISO>.ndjson`; a UUID string is 36 characters.
            guard let id = UUID(uuidString: String(name.prefix(36))) else { return true }
            return !kept.contains(id)
        }
    }

    private static func removeTraces(
        in directory: URL, fileManager: FileManager, where matches: (String) -> Bool
    ) {
        guard let names = try? fileManager.contentsOfDirectory(atPath: directory.path) else {
            return
        }
        for name in names where name.hasSuffix(".ndjson") && matches(name) {
            try? fileManager.removeItem(
                at: directory.appendingPathComponent(name, isDirectory: false))
        }
    }

    // MARK: Lifetime

    private let lock = NSLock()
    private let handle: FileHandle
    private let encoder: JSONEncoder
    private var isClosed = false
    let url: URL
    /// Whether this run's lines carry token ids; see ``TokenIDsSetting``.
    let recordsTokenIDs: Bool

    /// Opens a trace, after pruning the directory to ``Retention/keep``.
    ///
    /// Failing to write a trace must never fail a run: every error here becomes
    /// `nil` and the chat proceeds with no recorder. That is the one place this
    /// type is allowed to be quiet, because the alternative is a diagnostic
    /// that can take down the thing it was added to diagnose.
    init?(
        directory: URL, conversationID: UUID, startedAt: Date,
        recordsTokenIDs: Bool = false,
        fileManager: FileManager = .default
    ) {
        let url = directory.appendingPathComponent(
            Self.filename(conversationID: conversationID, startedAt: startedAt),
            isDirectory: false)
        #if os(iOS)
            let attributes: [FileAttributeKey: Any] = [.protectionKey: Self.fileProtection]
        #else
            let attributes: [FileAttributeKey: Any]? = nil
        #endif
        do {
            try fileManager.createDirectory(
                at: directory, withIntermediateDirectories: true, attributes: attributes)
            Self.prune(
                directory: directory, keeping: Retention.keep - 1,
                fileManager: fileManager)
            guard
                fileManager.createFile(atPath: url.path, contents: nil, attributes: attributes)
            else { return nil }
            handle = try FileHandle(forWritingTo: url)
        } catch {
            return nil
        }
        self.url = url
        self.recordsTokenIDs = recordsTokenIDs
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        self.encoder = encoder
    }

    deinit {
        heartbeat?.cancel()
        try? handle.close()
    }

    /// The newest `keep` traces stay; the rest are deleted.
    ///
    /// Ordered by modification date and not by name: a name begins with a
    /// conversation id, so sorting by name would keep the most recent chats of
    /// whichever conversation sorts last rather than the most recent chats.
    static func prune(
        directory: URL, keeping keep: Int, fileManager: FileManager = .default
    ) {
        guard let names = try? fileManager.contentsOfDirectory(atPath: directory.path) else {
            return
        }
        var traces: [(url: URL, modified: Date)] = []
        for name in names where name.hasSuffix(".ndjson") {
            let url = directory.appendingPathComponent(name, isDirectory: false)
            let values = try? url.resourceValues(forKeys: [.contentModificationDateKey])
            traces.append((url, values?.contentModificationDate ?? .distantPast))
        }
        traces.sort { left, right in
            if left.modified == right.modified {
                return left.url.lastPathComponent > right.url.lastPathComponent
            }
            return left.modified > right.modified
        }
        guard traces.count > max(0, keep) else { return }
        for trace in traces.dropFirst(max(0, keep)) {
            try? fileManager.removeItem(at: trace.url)
        }
    }

    // MARK: Writing

    func record(_ line: Start) { append(line) }
    func record(_ line: Sample) { append(line) }
    func record(_ line: Token) { append(line) }
    func record(_ line: Pass) { append(line) }
    func record(_ line: Accepted) { append(line) }

    /// The last line, after which the handle is closed. A second call writes
    /// nothing: a run ends once, and a trace with two ends would be a trace a
    /// reader has to guess about.
    func record(_ line: End) {
        endHeartbeat()
        append(line)
        lock.lock()
        defer { lock.unlock() }
        guard !isClosed else { return }
        isClosed = true
        try? handle.close()
    }

    private func append<Line: Encodable>(_ line: Line) {
        lock.lock()
        defer { lock.unlock() }
        guard !isClosed else { return }
        let payload: Data? = autoreleasepool {
            guard var data = try? encoder.encode(line) else { return nil }
            data.append(UInt8(ascii: "\n"))
            return data
        }
        guard let payload else { return }
        // Direct POSIX write(2) + fsync(2) preserves immediate crash-safe durability
        // while avoiding Objective-C FileHandle/NSData autorelease churn over long runs.
        if !Self.writeAllAndSync(payload, to: handle.fileDescriptor) {
            isClosed = true
            try? handle.close()
        }
    }

    private static func writeAllAndSync(_ data: Data, to fd: Int32) -> Bool {
        let wroteAll = data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Bool in
            guard let base = raw.baseAddress else { return true }
            var written = 0
            while written < raw.count {
                let result = Darwin.write(fd, base.advanced(by: written), raw.count - written)
                if result > 0 {
                    written += result
                } else if result == -1 && errno == EINTR {
                    continue
                } else {
                    return false
                }
            }
            return true
        }
        guard wroteAll else { return false }
        while Darwin.fsync(fd) == -1 {
            if errno == EINTR { continue }
            return false
        }
        return true
    }

    // MARK: The heartbeat

    /// The timer that samples memory whether or not the runner has said
    /// anything.
    ///
    /// ## Why a timer and not events
    ///
    /// The first version of this recorder wrote a `sample` line per telemetry
    /// event, and a V4.1 runner published its first telemetry after the first
    /// block of the first pass. Everything before that — opening the artifact,
    /// reconciling forty-one manifests, building the model — was silent. On
    /// 2026-09-11 the owner's iPhone 16 Pro was killed three times inside that
    /// silence, and the traces it left were a start line and nothing else: no
    /// sample, no end. The evidence of a ~5 GB death was a start line saying
    /// 0.111 GB.
    ///
    /// So the recorder no longer waits to be told. From the moment a run is
    /// handed over — before `validate`, before `prepare` — a timer writes
    /// `phys_footprint` and `resident_size` every ``Heartbeat/interval``,
    /// tagged with whatever stage the controller last learned. A kill then
    /// falls at most one interval after a line that says how big the process
    /// had grown and what it was doing.
    ///
    /// It runs on its own serial queue rather than a run-loop timer on purpose:
    /// the main actor can be blocked, and a heartbeat that stops when the app
    /// is busy stops exactly when it is needed.
    enum Heartbeat {
        /// 200 ms. Fast enough that the last line before a kill is close to the
        /// kill — a V4.1 preparation grew about 268 MB per block, so the gap
        /// between two lines is under one block — and slow enough that a
        /// sixty-second chat writes three hundred lines rather than a log file.
        static let interval: TimeInterval = 0.2
    }

    /// What the runner last published about the run's own basis, carried onto
    /// timer lines so a reader does not have to join them to a telemetry line.
    private struct Basis {
        var stage = RunGenerationStage.preparing.rawValue
        var phase = "submitted"
        var block: (block: Int, count: Int)?
        var budgetedFootprintBytes: UInt64 = 0
        var peakFootprintBytes: UInt64 = 0
        var entryFootprintBytes: UInt64?
        var declaredBudgetBytes: UInt64 = 0
        var sentryChecks: UInt64?
        var sentryWorstOvershootBytes: UInt64?
        var tokens = 0
    }

    /// The current memory reading, as the heartbeat takes it.
    typealias MemoryReading = (footprint: UInt64, resident: UInt64, available: UInt64?)

    /// `phys_footprint` and `resident_size` for this process. The default
    /// source; tests supply their own.
    static func platformMemory() -> MemoryReading? {
        guard let footprint = ProcessFootprint.current() else { return nil }
        return (
            footprint: footprint.footprintBytes,
            resident: MemoryUsage.current()?.residentBytes ?? 0,
            available: footprint.availableBytes
        )
    }

    private let basisLock = NSLock()
    private var basis = Basis()
    private var heartbeat: DispatchSourceTimer?
    private var heartbeatStartedAt = Date()
    private var heartbeatMemory: () -> MemoryReading? = RunTraceRecorder.platformMemory
    private var heartbeatCompressed: () -> UInt64? = RunTraceRecorder.platformCompressedBytes

    /// This process's compressed pages, the default source; tests supply
    /// their own.
    static func platformCompressedBytes() -> UInt64? {
        ProcessFootprint.current()?.compressedBytes
    }
    private var heartbeatNow: () -> Date = Date.init

    /// Begin the heartbeat. Called when the run is submitted, not when it
    /// starts producing: the point is to cover the part that produces nothing.
    ///
    /// A second call is ignored — a run has one heartbeat.
    func beginHeartbeat(
        declaredBudgetBytes: UInt64,
        startedAt: Date = Date(),
        interval: TimeInterval = Heartbeat.interval,
        memory: @escaping () -> MemoryReading? = RunTraceRecorder.platformMemory,
        compressed: @escaping () -> UInt64? = RunTraceRecorder.platformCompressedBytes,
        now: @escaping () -> Date = Date.init
    ) {
        basisLock.lock()
        guard heartbeat == nil else {
            basisLock.unlock()
            return
        }
        basis.declaredBudgetBytes = declaredBudgetBytes
        heartbeatStartedAt = startedAt
        heartbeatMemory = memory
        heartbeatCompressed = compressed
        heartbeatNow = now
        let timer = DispatchSource.makeTimerSource(queue: Self.heartbeatQueue)
        heartbeat = timer
        basisLock.unlock()

        timer.schedule(
            deadline: .now() + interval, repeating: interval, leeway: .milliseconds(20))
        timer.setEventHandler { [weak self] in self?.recordHeartbeatSample() }
        timer.resume()
    }

    /// Carry forward what the runner last said, so the next timer line can
    /// repeat it. Cheap enough to call from every event.
    func noteRunnerState(_ telemetry: RunTelemetry, block: (block: Int, count: Int)?, tokens: Int) {
        basisLock.lock()
        basis.stage = telemetry.generationStage?.rawValue ?? basis.stage
        basis.phase = telemetry.phase
        basis.block = block
        basis.budgetedFootprintBytes = telemetry.budgetedFootprintBytes
        basis.peakFootprintBytes = telemetry.peakFootprintBytes
        basis.entryFootprintBytes = telemetry.entryFootprintBytes
        basis.declaredBudgetBytes = telemetry.declaredBudgetBytes
        basis.sentryChecks = telemetry.instrumentation?.budgetSentry?.checks
        basis.sentryWorstOvershootBytes =
            telemetry.instrumentation?.budgetSentry?.worstOvershootBytes
        basis.tokens = tokens
        basisLock.unlock()
    }

    /// The stage the controller knows, from a phase event, which arrives before
    /// the telemetry that confirms it.
    func noteStage(_ stage: RunGenerationStage?, phase: String, block: (block: Int, count: Int)?) {
        basisLock.lock()
        if let stage { basis.stage = stage.rawValue }
        basis.phase = phase
        basis.block = block
        basisLock.unlock()
    }

    /// Write one timer line now, on the calling thread. The heartbeat's own
    /// body, exposed so a test does not have to wait on a clock to assert what
    /// a line says.
    @discardableResult
    func recordHeartbeatSample() -> Sample? {
        autoreleasepool {
            // Everything mutable is copied out under the lock and the two closures
            // are called outside it: a `task_info` call is not something to hold a
            // lock across, and a test's clock is not something to call one under.
            basisLock.lock()
            let basis = self.basis
            let memory = heartbeatMemory
            let compressed = heartbeatCompressed
            let now = heartbeatNow
            let startedAt = heartbeatStartedAt
            basisLock.unlock()
            guard let reading = memory() else { return nil }
            let elapsed = now().timeIntervalSince(startedAt)
            let line = Sample(
                source: "timer",
                elapsed: max(0, elapsed),
                stage: basis.stage,
                phase: basis.phase,
                block: basis.block?.block,
                blockCount: basis.block?.count,
                footprintBytes: reading.footprint,
                residentBytes: reading.resident,
                budgetedFootprintBytes: basis.budgetedFootprintBytes,
                peakFootprintBytes: basis.peakFootprintBytes,
                entryFootprintBytes: basis.entryFootprintBytes,
                declaredBudgetBytes: basis.declaredBudgetBytes,
                availableBytes: reading.available,
                // The App cannot see MLX's allocator from here, and a zero that
                // looks like a measurement would be worse than a zero a reader
                // knows to skip: `source` says which lines carry these.
                mlxActiveBytes: 0, mlxCacheBytes: 0,
                sentryChecks: basis.sentryChecks,
                sentryWorstOvershootBytes: basis.sentryWorstOvershootBytes,
                tokens: basis.tokens,
                compressedBytes: compressed())
            append(line)
            return line
        }
    }

    /// Stop the heartbeat. Idempotent, and called by ``record(_:)-(End)`` so a
    /// closed trace cannot grow another line.
    func endHeartbeat() {
        basisLock.lock()
        let timer = heartbeat
        heartbeat = nil
        basisLock.unlock()
        timer?.cancel()
    }

    /// One serial queue for every recorder in the process. A run has one
    /// recorder and a chat has one run, so this is a queue with one client;
    /// it is `static` so the queue does not outlive its source by accident.
    private static let heartbeatQueue = DispatchQueue(
        label: "wang.wangdongdong.minirun.run-trace-heartbeat", qos: .utility)

    // MARK: Reading a phase detail

    /// `"block 12/40"` — the detail string the streamed runners publish — as the
    /// pair a trace line carries.
    ///
    /// Parsed rather than recomputed from `RunPhase.fraction`, because a
    /// fraction is a rounded quotient and the block index is the thing a reader
    /// of the trace lines up jumps against.
    static func blockProgress(in detail: String) -> (block: Int, count: Int)? {
        let parts = detail.split(separator: " ")
        guard parts.count == 2, parts[0] == "block" else { return nil }
        let pair = parts[1].split(separator: "/")
        guard pair.count == 2, let block = Int(pair[0]), let count = Int(pair[1]) else {
            return nil
        }
        return (block, count)
    }
}

/// A run record the Instruments panel can share: the trace file, and whether
/// it records token ids, which its action names.
struct RunRecordFile: Equatable {
    let url: URL
    let containsTokenIDs: Bool

    var shareTitle: String {
        containsTokenIDs ? "Share Run Record with Token IDs…" : "Share Run Record…"
    }
}

import Foundation
import MLX
import MinirunKit
import ModelAdapters
import StorageCore

/// A stated Qwen4 run: prompt ids in, greedy ids out, and a record of what it
/// cost (design stage 5, in the shape of V4.1's stated run).
///
/// No MTP, no tokenizer, no App: the prompt is token ids and so is the
/// answer, which is what a gate compares (ADR 0021). The run opens one
/// container, builds ``Qwen4Model`` at one rung of the memory dial, prefills
/// the prompt in passes of the length its plan chose (the longest the budget
/// holds beside the conversation's context, up to the prompt), decodes up to
/// `newTokens - 1` more tokens one at a time, and records every step's top
/// two log-probabilities and margin (``Qwen4StepScore``), the phase seconds,
/// the bytes each decode token read by kind, the expert pool's reads and
/// hits, the resident terms the model holds, the plan they are held to, and
/// the process's resident peak.
///
/// The turns go through ``Qwen4Conversation``, the entry a chat calls. A free
/// turn stops at the end-of-turn ids unless the configuration asks for the
/// gate's fixed length (`stopsAtEndOfSequence` false). A run may state
/// further turns (``FollowingTurn``): each continues the state the turn
/// before left, and the plan is priced at the whole conversation's length.
///
/// Two verification modes ride on the same run. The whole model can run on
/// MLX's CPU device instead of the GPU (``Qwen4RunDevice``), so it can be held
/// to a reference record made on the CPU backend. And the run can be teacher
/// forced: every step's logits are computed and scored as usual, then the
/// stated id is fed whatever the arg max was, so every step is scored on the
/// reference's own prefix.
public enum Qwen4StatedRun {

    /// `<|im_end|>` and `<|endoftext|>`, the ids the references stop at.
    public static let stopTokenIDs = Qwen4Conversation.endOfTurnTokenIDs

    /// Why a CPU run takes float32 activations only. On MLX 0.31.1, which
    /// mlx-swift 0.31.4 links, the CPU's affine quantized product of BF16
    /// inputs runs the scalar `_qmm_t` with a BF16 accumulator (`T sum`);
    /// MLX 0.32.5, the references' release, and the GPU accumulate in float
    /// (0.32.4, which mlx-swift 0.33.0 links, still does not).
    /// On the fixture that moves BF16 logits by about a fifth of their range
    /// and changes the first id. `Qwen4StatedRunTests` holds the kernel to
    /// this, so the refusal goes when the linked MLX changes.
    public static let cpuBFloat16Refusal =
        "a CPU run needs MINIRUN_QWEN4_ACTIVATION=f32: MLX 0.31.1's CPU quantized product "
        + "accumulates BF16 inputs in BF16, so a BF16 run on the CPU is not the references' "
        + "arithmetic"

    /// A turn after the first, continuing its state.
    public struct FollowingTurn: Sendable, Equatable {
        /// The ids after the previous answer's `<|im_end|>`.
        public var inputTokenIDs: [Int]
        public var newTokens: Int
        public var expectedTokenIDs: [Int]?
        public var forcedTokenIDs: [Int]?
        /// This turn's prefill pass; nil is the plan's: every fed id but the
        /// last in the plan's passes, then the last alone, the publisher's
        /// `generate_step` shape. One is ADR 0023's canonical shape and the
        /// reference's default.
        public var passTokens: Int?

        public init(
            inputTokenIDs: [Int], newTokens: Int, expectedTokenIDs: [Int]? = nil,
            forcedTokenIDs: [Int]? = nil, passTokens: Int? = nil
        ) {
            self.inputTokenIDs = inputTokenIDs
            self.newTokens = newTokens
            self.expectedTokenIDs = expectedTokenIDs
            self.forcedTokenIDs = forcedTokenIDs
            self.passTokens = passTokens
        }

        /// The most steps the turn takes.
        var steps: Int { Swift.min(newTokens, forcedTokenIDs?.count ?? Int.max) }
    }

    public struct Configuration: Sendable {
        public var containerDirectory: URL
        public var promptTokenIDs: [Int]
        public var newTokens: Int
        public var rung: Qwen4MemoryRung
        public var policy: Qwen4MemoryPolicy
        public var options: Qwen4ModelOptions
        /// The ids the run is held to, when stated.
        public var expectedTokenIDs: [Int]?
        /// Where the record is written as JSON, when stated.
        public var outputDirectory: URL?
        /// The MLX device every array of the run is computed on.
        public var device: Qwen4RunDevice
        /// The ids fed after each step in place of the arg max, when stated.
        /// The run then has `min(newTokens, forcedTokenIDs.count)` steps.
        public var forcedTokenIDs: [Int]?
        /// End a free turn at the first of ``stopTokenIDs`` it generates (the
        /// default); false is the gate's fixed-length mode.
        public var stopsAtEndOfSequence: Bool
        public var stopTokenIDs: [Int]
        /// Optional memory budget for a run; nil plans against the policy's
        /// context without a caller budget.
        public var budgetBytes: UInt64?
        /// When true and `budgetBytes` is set at ``Qwen4MemoryRung/layerDenseAndHead``,
        /// size held experts elastically per turn from what the turn leaves.
        public var sizesHeldExpertsByBudget: Bool
        /// Turns after the first, in order.
        public var followingTurns: [FollowingTurn]
        /// How MLX's Metal `MTLResidencySet` wired limit is set during the run.
        public enum WiredLimitSetting: Equatable, Sendable {
            case automatic
            case disabled
            case bytes(UInt64)
        }

        /// Drop the container's pages from the file cache before the run
        /// (``FileCacheEviction``).
        public var evictsFileCache = false
        /// How MLX's Metal wired limit is configured for the run.
        public var wiredLimit: WiredLimitSetting = .disabled
        /// Optional held-expert rule (margin and optional adaptive cost profile)
        /// used when `sizesHeldExpertsByBudget` is true.
        public var heldExpertRule: Qwen4HeldExpertRule? = nil
        /// Tests only: given the run's model once it is made, before its
        /// first pass, so an arm can attach a seam of the model's to the
        /// stated run itself. Nil in every other run.
        var preparesModel: (@Sendable (Qwen4Model) throws -> Void)? = nil

        public init(
            containerDirectory: URL, promptTokenIDs: [Int], newTokens: Int,
            rung: Qwen4MemoryRung = .floor, policy: Qwen4MemoryPolicy = .mac,
            options: Qwen4ModelOptions = Qwen4ModelOptions(), expectedTokenIDs: [Int]? = nil,
            outputDirectory: URL? = nil, device: Qwen4RunDevice = .gpu,
            forcedTokenIDs: [Int]? = nil, stopsAtEndOfSequence: Bool = true,
            stopTokenIDs: [Int] = Qwen4StatedRun.stopTokenIDs,
            budgetBytes: UInt64? = nil, sizesHeldExpertsByBudget: Bool = false,
            followingTurns: [FollowingTurn] = []
        ) {
            self.containerDirectory = containerDirectory
            self.promptTokenIDs = promptTokenIDs
            self.newTokens = newTokens
            self.rung = rung
            self.policy = policy
            self.options = options
            self.expectedTokenIDs = expectedTokenIDs
            self.outputDirectory = outputDirectory
            self.device = device
            self.forcedTokenIDs = forcedTokenIDs
            self.stopsAtEndOfSequence = stopsAtEndOfSequence
            self.stopTokenIDs = stopTokenIDs
            self.budgetBytes = budgetBytes
            self.sizesHeldExpertsByBudget = sizesHeldExpertsByBudget
            self.followingTurns = followingTurns
        }

        /// The rule a free turn ends by.
        var freeStopRule: Qwen4StopRule { stopsAtEndOfSequence ? .endOfTurn : .fixedLength }

        /// The longest block a turn prefills, which bounds the plan's pass:
        /// the prompt, or a later turn's fed ids but the last, which are its
        /// input and a closing `<|im_end|>` when the previous answer needs one
        /// (the carried id leads the block and the last id goes alone).
        var longestBlockTokens: Int {
            followingTurns.reduce(promptTokenIDs.count) { Swift.max($0, $1.inputTokenIDs.count + 1) }
        }

        /// The most positions the conversation reaches: every turn's input,
        /// every id it may generate, and for each later turn the previous
        /// answer's last id and a closing `<|im_end|>`, less the last id
        /// generated, which is never fed.
        var conversationPositions: Int {
            let first = promptTokenIDs.count + Swift.min(newTokens, forcedTokenIDs?.count ?? Int.max)
            return followingTurns.reduce(first) { $0 + 2 + $1.inputTokenIDs.count + $1.steps }
                - followingTurns.count - 1
        }

        /// The run the environment states, or nil when `MINIRUN_QWEN4_ARTIFACT`
        /// is unset: nothing touches a real container unless asked to.
        ///
        /// | variable | meaning |
        /// | --- | --- |
        /// | `MINIRUN_QWEN4_ARTIFACT` | container root. Unset: no run |
        /// | `MINIRUN_QWEN4_PROMPT_IDS` | prompt token ids, comma-separated. Required |
        /// | `MINIRUN_QWEN4_NEW_TOKENS` | tokens to generate, default 16; when forced, the forced count |
        /// | `MINIRUN_QWEN4_RUNG` | `floor` (default), `layer-dense`, `layer-dense-and-head`, `everything` |
        /// | `MINIRUN_QWEN4_POLICY` | `mac` (default, this Mac's memory), `iphone` or `ipad` (the evidenced iPhone's and the owner's iPad mini's limits): the limits the plan is priced at |
        /// | `MINIRUN_QWEN4_CONTEXT` | positions the plan is priced for; default the run's own length |
        /// | `MINIRUN_QWEN4_READ_AHEAD` | the deepest read-ahead of streamed weights allowed, in steps of the largest streamed item; default the deepest the plan's budget holds; `0` reads each on the pass's thread |
        /// | `MINIRUN_QWEN4_READS_IN_FLIGHT` | reads the stream reader keeps in flight; default the plan's (at most its depth) |
        /// | `MINIRUN_QWEN4_STREAM_NOCACHE` | `1` reads streamed items with the file cache off (`F_NOCACHE`), `0` with it; default the plan's |
        /// | `MINIRUN_QWEN4_EXPERT_NOCACHE` | `1` opens expert tile descriptors with `F_NOCACHE`, `0` without; default the policy's (`true` on iOS, `false` on Mac) |
        /// | `MINIRUN_QWEN4_UBC_VICTIM_CACHE` | `1` enables the Dual-FD Selective UBC Victim Cache on v2 bundles when `F_NOCACHE` is active, `0` forces pure `F_NOCACHE`; default the policy's |
        /// | `MINIRUN_QWEN4_WIRED_LIMIT` | `0` (default) leaves MLX's Metal wired limit off, `1` opts in to sizing it for held-expert runs, or a positive byte limit clamped to the device ceiling |
        /// | `MINIRUN_QWEN4_MMAP_RESIDENT` | `1` (default) uses clean read-only file-backed `mmap` for pinned whole-page stream tensors on internal non-removable storage, `0` reads them with `pread` |
        /// | `MINIRUN_QWEN4_EVICT_FILE_CACHE` | `1` drops the container's pages from the file cache before the run (`msync(MS_INVALIDATE)` over a read-only mapping of each file) and records how many were resident before and after |
        /// | `MINIRUN_QWEN4_HEAD_WINDOW` | the widest head window allowed, in tiles; default the widest the plan holds; `1` is one tile an evaluation |
        /// | `MINIRUN_QWEN4_EXPECTED_IDS` | ids the run is held to, comma-separated |
        /// | `MINIRUN_QWEN4_OUT` | directory for the record |
        /// | `MINIRUN_QWEN4_TILE_DIGESTS` | `0` (default, as the App runs) reads the two runs only; `1` checks every expert tile's SHA-256 |
        /// | `MINIRUN_QWEN4_EXPERT_SLOTS` | pool slots in tiles, default `3 x num_experts_per_tok` |
        /// | `MINIRUN_QWEN4_EXPERT_QUEUE_DEPTH` | the pool's reader threads, default capability-scaled (`8` iOS, `min(16, max(8, cores))` Mac) |
        /// | `MINIRUN_QWEN4_HELD_EXPERTS` | routed experts each layer holds across tokens (``Qwen4ExpertSlabPool``), at `layer-dense-and-head` only: `0` (default) streams them; `num_experts_per_tok` to every routed expert holds that many |
        /// | `MINIRUN_QWEN4_EXPERT_CACHE_POLICY` | held slab eviction policy: `slru` / `per-layer-slru` (default) or `lru` / `per-layer-lru` |
        /// | `MINIRUN_QWEN4_INTERLAYER_ASYNC` | `1` (default) pipelines pinned-layer passes with inter-layer `asyncEval` when experts are held or resident (`profile == nil`), `0` keeps synchronous per-layer `eval` |
        /// | `MINIRUN_QWEN4_HIT_WHILE_MISS` | `1` (default) submits a layer's held experts and its shared expert to the GPU while its missing experts are read, over a held pool (``Qwen4ModelOptions/hitWhileMiss``); `0` waits for every expert first |
        /// | `MINIRUN_QWEN4_BUDGET_BYTES` | optional byte budget; at `layer-dense-and-head` with `MINIRUN_QWEN4_HELD_EXPERTS` unset, sizes held experts elastically per turn |
        /// | `MINIRUN_QWEN4_PROFILE` | `off` (default), `timed` or `forced`: profile each decode token (``Qwen4DecodeProfile``) |
        /// | `MINIRUN_QWEN4_ROUTING` | `1` keeps every pass's routed experts in the record (`routing`); `0` or unset does not |
        /// | `MINIRUN_QWEN4_ACTIVATION` | `bf16` (default, the references') or `f32` |
        /// | `MINIRUN_QWEN4_KV_QUANT` | `bf16` (default), `q8`, or `q4`: runtime quantization for QSA K and V cache blocks |
        /// | `MINIRUN_QWEN4_MTP` | must be `0` or unset: this runner has no drafter (ADR 0026 decision 6) |
        /// | `MINIRUN_QWEN4_NATIVE` | `1` decodes through the native layers (``Qwen4ModelOptions/nativeDecode``), priced in the plan; `0` or unset through MLX's pass |
        /// | `MINIRUN_QWEN4_NATIVE_HIT_WHILE_MISS` | `1` has the native layers run a layer's held experts while its missed ones are read, over a held pool (``Qwen4ModelOptions/nativeHitWhileMiss``); `0` or unset waits for every expert first. Means nothing without `MINIRUN_QWEN4_NATIVE=1` |
        /// | `MINIRUN_QWEN4_NATIVE_PREFETCH` | `1` has the native layers guess each layer's experts once the layer before it has run and read the guesses not held while the layer's attention half runs, over a held pool, the staging slots priced in the plan (``Qwen4ModelOptions/nativePrefetch``); `0` or unset does not. Means nothing without `MINIRUN_QWEN4_NATIVE=1` |
        /// | `MINIRUN_QWEN4_DEVICE` | `gpu` (default) or `cpu`: the MLX device the whole run computes on |
        /// | `MINIRUN_QWEN4_FORCED_IDS` | ids fed after each step whatever the arg max, comma-separated |
        /// | `MINIRUN_QWEN4_STOP_AT_EOS` | `1` (default) ends a free turn at 248046 or 248044; `0` is the gate's fixed length, every turn to its count |
        /// | `MINIRUN_QWEN4_TURN2_IDS` | a second turn: the ids after the first answer's `<|im_end|>`, comma-separated |
        /// | `MINIRUN_QWEN4_TURN2_NEW_TOKENS` | the second turn's limit, default 16; when forced, the forced count |
        /// | `MINIRUN_QWEN4_TURN2_EXPECTED_IDS` | ids the second turn is held to |
        /// | `MINIRUN_QWEN4_TURN2_FORCED_IDS` | the second turn's forced ids |
        /// | `MINIRUN_QWEN4_TURN2_PASS_TOKENS` | the second turn's prefill pass; default the plan's (all but the last id in the plan's passes, then the last alone), `1` one token a pass |
        ///
        /// Internal, so only the stated-run tests (`@testable import`) can read
        /// these variables: the App's Qwen4 path (``Qwen4DecodeRunner``) reads
        /// none of them, and with this it cannot call the one place that does.
        static func load(
            environment: [String: String] = ProcessInfo.processInfo.environment
        ) throws -> Configuration? {
            guard let root = environment["MINIRUN_QWEN4_ARTIFACT"], !root.isEmpty else { return nil }
            func ids(_ key: String) throws -> [Int]? {
                guard let text = environment[key], !text.isEmpty else { return nil }
                let values = text.split(separator: ",").map {
                    Int($0.trimmingCharacters(in: .whitespaces))
                }
                guard values.allSatisfy({ $0 != nil }) else {
                    throw Qwen4Error.configuration("\(key) is not a comma-separated list of ids")
                }
                return values.map { $0! }
            }
            guard let prompt = try ids("MINIRUN_QWEN4_PROMPT_IDS"), !prompt.isEmpty else {
                throw Qwen4Error.configuration("MINIRUN_QWEN4_PROMPT_IDS is required")
            }
            if let mtp = environment["MINIRUN_QWEN4_MTP"], mtp != "0" {
                throw Qwen4Error.configuration(
                    "MINIRUN_QWEN4_MTP=\(mtp): this runner has no MTP drafter; leave it unset or 0")
            }
            let forced = try ids("MINIRUN_QWEN4_FORCED_IDS")
            func count(_ key: String, forced: [Int]?) throws -> Int {
                let value = Int(environment[key] ?? forced.map { "\($0.count)" } ?? "16") ?? -1
                guard value >= 1 else {
                    throw Qwen4Error.configuration("\(key) must be a positive integer")
                }
                return value
            }
            var following = [FollowingTurn]()
            if let turn2 = try ids("MINIRUN_QWEN4_TURN2_IDS") {
                let forced2 = try ids("MINIRUN_QWEN4_TURN2_FORCED_IDS")
                var pass: Int?
                if let text = environment["MINIRUN_QWEN4_TURN2_PASS_TOKENS"] {
                    guard let value = Int(text), value >= 1 else {
                        throw Qwen4Error.configuration("MINIRUN_QWEN4_TURN2_PASS_TOKENS '\(text)'")
                    }
                    pass = value
                }
                following.append(
                    FollowingTurn(
                        inputTokenIDs: turn2,
                        newTokens: try count("MINIRUN_QWEN4_TURN2_NEW_TOKENS", forced: forced2),
                        expectedTokenIDs: try ids("MINIRUN_QWEN4_TURN2_EXPECTED_IDS"),
                        forcedTokenIDs: forced2, passTokens: pass))
            } else if let stray = environment.keys.sorted().first(where: {
                $0.hasPrefix("MINIRUN_QWEN4_TURN2_") && environment[$0]?.isEmpty == false
            }) {
                throw Qwen4Error.configuration("\(stray) needs MINIRUN_QWEN4_TURN2_IDS")
            }
            let stops: Bool
            switch environment["MINIRUN_QWEN4_STOP_AT_EOS"] {
            case nil, "": stops = true
            case "0": stops = false
            case "1":
                stops = true
                // Stated outright, it must apply to some turn.
                if forced != nil, following.allSatisfy({ $0.forcedTokenIDs != nil }) {
                    throw Qwen4Error.configuration(
                        "MINIRUN_QWEN4_STOP_AT_EOS applies to a free turn; a forced turn feeds its "
                            + "ids to the end")
                }
            case let other?: throw Qwen4Error.configuration("MINIRUN_QWEN4_STOP_AT_EOS '\(other)'")
            }
            let device: Qwen4RunDevice
            switch environment["MINIRUN_QWEN4_DEVICE"] ?? "gpu" {
            case "gpu": device = .gpu
            case "cpu": device = .cpu
            case let other: throw Qwen4Error.configuration("MINIRUN_QWEN4_DEVICE '\(other)'")
            }
            let newTokens = try count("MINIRUN_QWEN4_NEW_TOKENS", forced: forced)
            let rungName = environment["MINIRUN_QWEN4_RUNG"] ?? "floor"
            guard let rung = Qwen4MemoryRung(rawValue: rungName), rung.residency != nil else {
                throw Qwen4Error.configuration("MINIRUN_QWEN4_RUNG '\(rungName)' is not a rung this runner takes")
            }
            var policy: Qwen4MemoryPolicy
            switch environment["MINIRUN_QWEN4_POLICY"] ?? "mac" {
            case "mac": policy = .mac
            case "mac16":
                policy = .forDevice(
                    physicalMemoryBytes: 16 << 30, processLimitBytes: nil, name: "Mac 16 GB")
            case "mac32":
                policy = .forDevice(
                    physicalMemoryBytes: 32 << 30, processLimitBytes: nil, name: "Mac 32 GB")
            case "mac64":
                policy = .forDevice(
                    physicalMemoryBytes: 64 << 30, processLimitBytes: nil, name: "Mac 64 GB")
            case "iphone": policy = .iPhone8GB
            case "ipad": policy = .iPadMini
            case let other: throw Qwen4Error.configuration("MINIRUN_QWEN4_POLICY '\(other)'")
            }
            if let context = environment["MINIRUN_QWEN4_CONTEXT"] {
                guard let positions = Int(context), positions >= 1 else {
                    throw Qwen4Error.configuration("MINIRUN_QWEN4_CONTEXT '\(context)'")
                }
                policy = policy.withContext(positions)
            }
            if let text = environment["MINIRUN_QWEN4_READ_AHEAD"] {
                guard let depth = Int(text), depth >= 0 else {
                    throw Qwen4Error.configuration("MINIRUN_QWEN4_READ_AHEAD '\(text)'")
                }
                policy.statedReadAheadDepth = depth
            }
            if let text = environment["MINIRUN_QWEN4_READS_IN_FLIGHT"] {
                guard let reads = Int(text), reads >= 1 else {
                    throw Qwen4Error.configuration("MINIRUN_QWEN4_READS_IN_FLIGHT '\(text)'")
                }
                policy.statedReadsInFlight = reads
            }
            switch environment["MINIRUN_QWEN4_STREAM_NOCACHE"] {
            case nil, "": break
            case "1": policy.streamsBypassFileCache = true
            case "0": policy.streamsBypassFileCache = false
            case let other?: throw Qwen4Error.configuration("MINIRUN_QWEN4_STREAM_NOCACHE '\(other)'")
            }
            if let text = environment["MINIRUN_QWEN4_HEAD_WINDOW"] {
                guard let tiles = Int(text), tiles >= 1 else {
                    throw Qwen4Error.configuration("MINIRUN_QWEN4_HEAD_WINDOW '\(text)'")
                }
                policy.statedHeadWindowTiles = tiles
            }
            var options = Qwen4ModelOptions()
            switch environment["MINIRUN_QWEN4_EXPERT_NOCACHE"] {
            case nil, "":
                options.expertsBypassFileCache = policy.resolvedExpertsBypassFileCache
            case "1":
                policy.expertsBypassFileCache = true
                options.expertsBypassFileCache = true
            case "0":
                policy.expertsBypassFileCache = false
                options.expertsBypassFileCache = false
            case let other?:
                throw Qwen4Error.configuration("MINIRUN_QWEN4_EXPERT_NOCACHE '\(other)'")
            }
            switch environment["MINIRUN_QWEN4_UBC_VICTIM_CACHE"] {
            case nil, "":
                options.expertsUseUBCVictimCache = policy.resolvedExpertsUseUBCVictimCache
            case "1":
                policy.expertsUseUBCVictimCache = true
                options.expertsUseUBCVictimCache = true
            case "0":
                policy.expertsUseUBCVictimCache = false
                options.expertsUseUBCVictimCache = false
            case let other?:
                throw Qwen4Error.configuration("MINIRUN_QWEN4_UBC_VICTIM_CACHE '\(other)'")
            }
            switch environment["MINIRUN_QWEN4_MMAP_RESIDENT"] {
            case nil, "", "1":
                options.mapsCleanResidentTensors = true
            case "0":
                options.mapsCleanResidentTensors = false
            case let other?:
                throw Qwen4Error.configuration("MINIRUN_QWEN4_MMAP_RESIDENT '\(other)'")
            }
            switch environment["MINIRUN_QWEN4_EXPERT_CACHE_POLICY"] {
            case nil, "", "slru", "per-layer-slru":
                options.expertCachePolicy = .slru
            case "lru", "per-layer-lru":
                options.expertCachePolicy = .lru
            case let other?:
                throw Qwen4Error.configuration("MINIRUN_QWEN4_EXPERT_CACHE_POLICY '\(other)'")
            }
            switch environment["MINIRUN_QWEN4_INTERLAYER_ASYNC"] {
            case nil, "", "1":
                options.interLayerAsyncEval = true
            case "0":
                options.interLayerAsyncEval = false
            case let other?:
                throw Qwen4Error.configuration("MINIRUN_QWEN4_INTERLAYER_ASYNC '\(other)'")
            }
            switch environment["MINIRUN_QWEN4_HIT_WHILE_MISS"] {
            case nil, "", "1":
                options.hitWhileMiss = true
            case "0":
                options.hitWhileMiss = false
            case let other?:
                throw Qwen4Error.configuration("MINIRUN_QWEN4_HIT_WHILE_MISS '\(other)'")
            }
            let wiredLimit: WiredLimitSetting
            switch environment["MINIRUN_QWEN4_WIRED_LIMIT"] {
            case nil, "", "0":
                wiredLimit = .disabled
            case "1":
                wiredLimit = .automatic
            case let other?:
                guard let bytes = UInt64(other), bytes > 0 else {
                    throw Qwen4Error.configuration("MINIRUN_QWEN4_WIRED_LIMIT '\(other)'")
                }
                wiredLimit = .bytes(bytes)
            }
            switch environment["MINIRUN_QWEN4_TILE_DIGESTS"] ?? "0" {
            case "1": options.verifiesTileDigests = true
            case "0": options.verifiesTileDigests = false
            case let other: throw Qwen4Error.configuration("MINIRUN_QWEN4_TILE_DIGESTS '\(other)'")
            }
            if let slots = environment["MINIRUN_QWEN4_EXPERT_SLOTS"] {
                guard let value = Int(slots), value >= 3 else {
                    throw Qwen4Error.configuration("MINIRUN_QWEN4_EXPERT_SLOTS '\(slots)'")
                }
                options.expertPoolSlots = value
            }
            if let held = environment["MINIRUN_QWEN4_HELD_EXPERTS"] {
                guard let value = Int(held), value >= 0 else {
                    throw Qwen4Error.configuration("MINIRUN_QWEN4_HELD_EXPERTS '\(held)'")
                }
                guard value == 0 || rung == .layerDenseAndHead else {
                    throw Qwen4Error.configuration(
                        "MINIRUN_QWEN4_HELD_EXPERTS holds experts at layer-dense-and-head only, "
                            + "not at \(rung.rawValue)")
                }
                options.heldExpertsPerLayer = value
            }
            var budgetBytes: UInt64?
            if let budget = environment["MINIRUN_QWEN4_BUDGET_BYTES"] {
                guard let value = UInt64(budget), value >= 1 else {
                    throw Qwen4Error.configuration("MINIRUN_QWEN4_BUDGET_BYTES '\(budget)'")
                }
                budgetBytes = value
            }
            let sizesHeldByBudget =
                budgetBytes != nil && environment["MINIRUN_QWEN4_HELD_EXPERTS"] == nil
                && rung == .layerDenseAndHead
            if let depth = environment["MINIRUN_QWEN4_EXPERT_QUEUE_DEPTH"] {
                guard let value = Int(depth), value >= 1 else {
                    throw Qwen4Error.configuration("MINIRUN_QWEN4_EXPERT_QUEUE_DEPTH '\(depth)'")
                }
                options.expertQueueDepth = value
            }
            let profileName = environment["MINIRUN_QWEN4_PROFILE"] ?? "off"
            guard let profile = Qwen4ProfileMode(rawValue: profileName) else {
                throw Qwen4Error.configuration("MINIRUN_QWEN4_PROFILE '\(profileName)'")
            }
            options.profile = profile
            switch environment["MINIRUN_QWEN4_ROUTING"] ?? "0" {
            case "0": options.recordsRouting = false
            case "1": options.recordsRouting = true
            case let other: throw Qwen4Error.configuration("MINIRUN_QWEN4_ROUTING '\(other)'")
            }
            switch environment["MINIRUN_QWEN4_ACTIVATION"] ?? "bf16" {
            case "bf16": options.activationDType = .bfloat16
            case "f32":
                options.activationDType = .float32
                options.rowDequantization = .float32
            case let other: throw Qwen4Error.configuration("MINIRUN_QWEN4_ACTIVATION '\(other)'")
            }
            let kvQuantMode = try Qwen4KVQuantMode.fromEnvironment(environment)
            options.kvQuantMode = kvQuantMode
            if kvQuantMode != .bf16 {
                policy.kvQuantMode = kvQuantMode
            }
            switch environment["MINIRUN_QWEN4_NATIVE"] {
            case nil, "", "0": break
            case "1":
                options.nativeDecode = true
                policy.nativeDecode = true
            case let other?:
                throw Qwen4Error.configuration("MINIRUN_QWEN4_NATIVE '\(other)'")
            }
            switch environment["MINIRUN_QWEN4_NATIVE_HIT_WHILE_MISS"] {
            case nil, "", "0": break
            case "1": options.nativeHitWhileMiss = true
            case let other?:
                throw Qwen4Error.configuration("MINIRUN_QWEN4_NATIVE_HIT_WHILE_MISS '\(other)'")
            }
            switch environment["MINIRUN_QWEN4_NATIVE_PREFETCH"] {
            case nil, "", "0": break
            case "1":
                options.nativePrefetch = true
                policy.nativePrefetch = true
            case let other?:
                throw Qwen4Error.configuration("MINIRUN_QWEN4_NATIVE_PREFETCH '\(other)'")
            }
            var evicts = false
            switch environment["MINIRUN_QWEN4_EVICT_FILE_CACHE"] {
            case nil, "", "0": break
            case "1": evicts = true
            case let other?:
                throw Qwen4Error.configuration("MINIRUN_QWEN4_EVICT_FILE_CACHE '\(other)'")
            }
            var costProfile: Qwen4HeldCostProfile? = nil
            let rateText = environment["MINIRUN_QWEN4_READ_RATE_GBS"] ?? ""
            let computeText = environment["MINIRUN_QWEN4_COMPUTE_MS"] ?? ""
            if !rateText.isEmpty || !computeText.isEmpty {
                let rateGBs: Double
                if !rateText.isEmpty {
                    guard let value = Double(rateText), value.isFinite, value > 0 else {
                        throw Qwen4Error.configuration("MINIRUN_QWEN4_READ_RATE_GBS '\(rateText)'")
                    }
                    rateGBs = value
                } else {
                    rateGBs = 3.5
                }
                let computeMs: Double
                if !computeText.isEmpty {
                    guard let value = Double(computeText), value.isFinite, value > 0 else {
                        throw Qwen4Error.configuration("MINIRUN_QWEN4_COMPUTE_MS '\(computeText)'")
                    }
                    computeMs = value
                } else {
                    computeMs = 50.0
                }
                costProfile = Qwen4HeldCostProfile(
                    readRateBytesPerSecond: rateGBs * 1e9,
                    computeSecondsPerPass: computeMs / 1e3)
            }
            var heldRule: Qwen4HeldExpertRule? = nil
            switch environment["MINIRUN_QWEN4_HELD_RULE"] {
            case nil, "":
                if costProfile != nil {
                    heldRule = Qwen4HeldExpertRule(
                        physicalMemoryBytes: policy.resolvedPhysicalMemoryBytes,
                        processLimitBytes: policy.processLimitBytes,
                        entryFootprintBytes: 0,
                        mappedBytesStayResident: false,
                        costProfile: costProfile)
                }
            case "0":
                heldRule = nil
            case "1":
                heldRule = Qwen4HeldExpertRule(
                    physicalMemoryBytes: policy.resolvedPhysicalMemoryBytes,
                    processLimitBytes: policy.processLimitBytes,
                    entryFootprintBytes: 0,
                    mappedBytesStayResident: false,
                    costProfile: costProfile)
            case let other?:
                throw Qwen4Error.configuration("MINIRUN_QWEN4_HELD_RULE '\(other)'")
            }
            var configuration = Configuration(
                containerDirectory: URL(fileURLWithPath: root, isDirectory: true),
                promptTokenIDs: prompt, newTokens: newTokens, rung: rung, policy: policy,
                options: options, expectedTokenIDs: try ids("MINIRUN_QWEN4_EXPECTED_IDS"),
                outputDirectory: environment["MINIRUN_QWEN4_OUT"].map {
                    URL(fileURLWithPath: $0, isDirectory: true)
                }, device: device, forcedTokenIDs: forced, stopsAtEndOfSequence: stops,
                budgetBytes: budgetBytes, sizesHeldExpertsByBudget: sizesHeldByBudget,
                followingTurns: following)
            configuration.evictsFileCache = evicts
            configuration.wiredLimit = wiredLimit
            configuration.heldExpertRule = heldRule
            return configuration
        }

        /// Resolves `options` against `census` so capability-driven `F_NOCACHE`
        /// and Dual-FD UBC activate when the unheld model footprint exceeds
        /// three quarters of the policy's physical memory without overriding
        /// explicit caller or environment settings.
        func resolvedModelOptions(for census: Qwen4ByteCensus) -> Qwen4ModelOptions {
            var resolved = options
            let isResident = rung == .everything
            if policy.expertsBypassFileCache == nil, !resolved.expertsBypassFileCache {
                resolved.expertsBypassFileCache = policy.resolvedExpertsBypassFileCache(
                    routedExpertBytes: census.routedExpertBytes,
                    nonExpertModelBytes: census.nonExpertModelBytes,
                    isResident: isResident)
            }
            if policy.expertsUseUBCVictimCache == nil, !resolved.expertsUseUBCVictimCache {
                resolved.expertsUseUBCVictimCache = resolved.expertsBypassFileCache
            }
            return resolved
        }
    }

    /// Bytes a phase read, by kind.
    public struct Reads: Codable, Equatable, Sendable {
        public var layerDense: UInt64
        public var finalMixer: UInt64
        public var head: UInt64
        public var embedding: UInt64
        public var ngram: UInt64
        public var experts: UInt64
        public var total: UInt64 { layerDense + finalMixer + head + embedding + ngram + experts }

        init(_ snapshot: Qwen4ReadCounter.Snapshot, experts: UInt64) {
            layerDense = snapshot.bytes(.layerDense)
            finalMixer = snapshot.bytes(.finalMixer)
            head = snapshot.bytes(.head)
            embedding = snapshot.bytes(.embedding)
            ngram = snapshot.bytes(.ngram)
            self.experts = experts
        }

        func divided(by count: Int) -> Reads {
            var result = self
            let n = UInt64(Swift.max(1, count))
            result.layerDense /= n
            result.finalMixer /= n
            result.head /= n
            result.embedding /= n
            result.ngram /= n
            result.experts /= n
            return result
        }
    }

    /// What the run did. The fields from `promptTokenIDs` to
    /// `decodeReadsPerToken` are the first turn's, as they were before a run
    /// could have more than one; ``turns`` holds every turn, the first
    /// included.
    public struct Record: Codable, Sendable {
        public let codeRevision: String
        public let containerPath: String
        public let sourceRepository: String
        public let sourceRevision: String
        public let layout: String
        public let normWeightConvention: String
        public let hyperConnectionDownIncludesInject: Bool
        public let routerArithmetic: String
        public let qsaTieRule: String
        public let rung: Qwen4MemoryRung
        /// The plan, with the pass length it chose (`plan.passTokens`).
        public let plan: Qwen4MemoryPlan
        /// The prefill's passes, in tokens.
        public let prefillPasses: [Int]
        public let activationDType: String
        public let verifiesTileDigests: Bool
        public let expertPoolSlots: Int
        /// Routed experts each layer held across tokens; 0 streamed them.
        public let heldExpertsPerLayer: Int
        /// What the held pool's slabs reserved by the end of the run.
        public let heldExpertBytes: UInt64
        /// `gpu` or `cpu`: the MLX device the run computed on.
        public let device: String
        public let promptTokenIDs: [Int]
        /// A free run's ids; a forced run's greedy id at each step, on the
        /// forced prefix.
        public let generatedTokenIDs: [Int]
        /// The ids a forced run fed, nil for a free run.
        public let forcedTokenIDs: [Int]?
        public let expectedTokenIDs: [Int]?
        /// Whether the generated ids equal the expected ones; nil when unstated.
        public let matchesExpected: Bool?
        /// Whether free turns stop at an end-of-turn id.
        public let stopsAtEndOfSequence: Bool
        /// The first turn's rule: `end-of-turn`, `fixed-length` or `forced`.
        public let stopRule: Qwen4StopRule
        public let stopTokenIDs: [Int]
        /// `length`, `eos` (a free run that stopped at a stop id) or `forced`.
        public let finishReason: String
        /// The dtype the log-probabilities were computed in, and how.
        public let logProbabilityDType: String
        public let logProbabilityRule: String
        /// One per generated token: the prefill's last position, then each decode.
        public let steps: [Qwen4StepScore]
        /// Steps whose top1 is the forced id; nil for a free run.
        public let top1EqualsForcedSteps: Int?
        public let openSeconds: Double
        public let prefillSeconds: Double
        public let decodeSeconds: [Double]
        public let prefillReads: Reads
        /// Mean bytes a decode token read, by kind.
        public let decodeReadsPerToken: Reads
        /// Every turn, in order; each later one continued the state of the
        /// one before.
        public let turns: [Qwen4Conversation.Turn]
        /// The positions the plan was priced for: the whole conversation's
        /// most, unless a context was stated.
        public let conversationPositions: Int
        /// Whether every turn that states expected ids generated them; nil
        /// when none does.
        public let allTurnsMatchExpected: Bool?
        /// Expert tiles read and hit, by phase, over every turn.
        public let expertTilesRead: [String: Int]
        public let expertTileHits: [String: Int]
        public let residentLayerDenseBytes: Int
        public let residentFinalMixerBytes: Int
        public let residentHeadBytes: Int
        public let residentExpertBytes: Int
        /// The state's arrays after the last token.
        public let stateBytes: Int
        public let peakFootprintBytes: UInt64?
        public let mlxPeakBytes: Int
        /// The plan's required bytes, which the peak is held to.
        public let planRequiredBytes: UInt64
        /// The resident peak against the plan's required bytes.
        public let peakWithinPlan: Bool?
        /// The pool's reader threads.
        public let expertQueueDepth: Int?
        /// Each turn's wall seconds, prefill, decode passes and the scoring
        /// of every step between them.
        public let turnWallSeconds: [Double]?
        /// Where each decode token's time went, when the run profiled
        /// (`MINIRUN_QWEN4_PROFILE`); nil otherwise.
        public let decodeProfile: Qwen4DecodeProfile.Summary?
        /// What the read-ahead thread held and did, over the whole run; nil
        /// when the plan holds no read-ahead.
        public let streamReadAhead: Qwen4StreamReadAhead?
        /// Every pass's routed experts, in order, when the run kept them
        /// (`MINIRUN_QWEN4_ROUTING`); nil otherwise.
        public let routing: [Qwen4PassRouting]?
        /// What `MINIRUN_QWEN4_EVICT_FILE_CACHE=1` dropped from the file
        /// cache before the run, and what was resident before and after.
        public var fileCacheEviction: FileCacheEviction? = nil
        /// Whether expert tile descriptors bypassed the OS file cache (`F_NOCACHE`).
        public var expertsBypassFileCache: Bool? = nil
        /// Dual-FD Selective UBC Victim Cache telemetry, when active on v2 bundles.
        public var ubcVictimCache: Qwen4UBCVictimCacheStats? = nil
        /// Process VM compressed bytes at run completion (`task_vm_info.compressed`).
        public var compressedBytes: UInt64? = nil
        /// Bytes of pinned resident tensors backed by clean read-only file `mmap`.
        public var mappedResidentBytes: Int? = nil
        /// MLX Metal `MTLResidencySet` wired limit applied for the run, in bytes.
        public var wiredLimitBytes: UInt64? = nil
        /// Eviction policy of the expert store (`per-layer-slru`, `per-layer-lru`,
        /// `no-cache`, or `resident`).
        public var expertCachePolicy: String? = nil
        /// Whether inter-layer `asyncEval` pipelining was enabled in model options.
        public var interLayerAsyncEval: Bool? = nil
        /// Whether the decode steps multiplied held experts while missing
        /// ones were read (``Qwen4Model/decodeSplitsHeldGathers``): false
        /// with the option off, without a held pool or under a decode
        /// profile; nil in older records.
        public var hitWhileMiss: Bool? = nil
        /// What the native decode pass did, when ``Qwen4ModelOptions/nativeDecode``
        /// asked for it; nil otherwise.
        public var nativeDecode: NativeDecode? = nil
        /// How the held width was chosen when sized by budget/rule; nil otherwise.
        public var heldWidthChoice: Qwen4HeldWidthChoice? = nil
        /// Runtime QSA KV cache quantization mode when non-default (`q8` or `q4`); nil for default `bf16`.
        public var kvQuantMode: String? = nil
    }

    /// The native decode pass in a run (``Qwen4ModelOptions/nativeDecode``).
    public struct NativeDecode: Codable, Equatable, Sendable {
        /// Decode steps through the native layers.
        public let steps: Int
        /// Decode steps at a selecting position, through MLX's pass.
        public let mlxSteps: Int
        /// Bytes the pass held beside the model's arrays, of which weights
        /// copied; and what the plan priced for it.
        public let addedBytes: Int
        public let copiedWeightBytes: Int
        public let plannedBytes: UInt64
        /// Bytes the pass had allocated at the run's end; nil in records
        /// before it was kept. Since `qwen4-native-memory` it leaves out the
        /// pass's state buffers that the model's Gated DeltaNet states wrap
        /// (``stateBytes``); before, it counted every state buffer.
        public let allocatedBytes: Int?
        /// Whether the experts were resident (else a held pool's slabs).
        public let expertsResident: Bool
        /// Bytes of the pass's state buffers that the model's states wrapped
        /// at the run's end: the model's state, which the plan prices as
        /// such. Nil in records before it was kept.
        public var stateBytes: Int? = nil
        /// With ``Qwen4ModelOptions/nativeHitWhileMiss``, the layers whose
        /// held experts ran while their missed ones were read, over the
        /// run's native steps; nil with it off and in older records.
        public var overlappedLayers: Int? = nil
        /// With ``Qwen4ModelOptions/nativePrefetch``, what the reads of
        /// guessed experts did over the run's native steps, what the held
        /// pool's staging slots reserved at the run's end, and what the plan
        /// priced for them; nil with it off and in older records.
        public var prefetch: RunExpertPrefetch? = nil
        public var stagingBytes: UInt64? = nil
        public var plannedStagingBytes: UInt64? = nil
    }

    /// Run on the configuration's device: every MLX operation of the run is
    /// issued on this thread inside `Device.withDefaultDevice`, so it takes
    /// that device's default stream (the expert pool's reader threads move
    /// bytes only, and no Qwen4 operator names a stream of its own).
    @discardableResult
    public static func run(_ configuration: Configuration) throws -> Record {
        MLX.GPU.set(cacheLimit: Int(configuration.policy.mlxCacheBytes))
        MLX.GPU.resetPeakMemory()
        let device = configuration.device.mlxDevice
        return try Device.withDefaultDevice(device) {
            guard Device.defaultDevice() == device else {
                throw Qwen4Error.configuration(
                    "MLX did not take \(configuration.device.rawValue) as its default device")
            }
            return try runOnDefaultDevice(configuration)
        }
    }

    /// The plan a run of `configuration` is held to, from the container's
    /// configuration and manifest alone: no weight is read and no model is
    /// built, so a caller can check the memory it needs before the run.
    public static func plan(for configuration: Configuration) throws -> Qwen4MemoryPlan {
        try plan(
            for: configuration,
            container: try Qwen4Container(directory: configuration.containerDirectory))
    }

    static func plan(
        for configuration: Configuration, container: Qwen4Container,
        positions overridePositions: Int? = nil, blockTokens overrideBlockTokens: Int? = nil,
        previousHeldExpertsPerLayer: Int = 0
    ) throws -> Qwen4MemoryPlan {
        let census = try Qwen4ByteCensus(
            container: container, mapsCleanFiles: configuration.options.mapsCleanResidentTensors)
        var policy = configuration.policy.withKVQuantMode(configuration.options.kvQuantMode)
        policy.activationBytes = configuration.options.activationDType == .float32 ? 4 : 2
        // The plan for this run: the whole conversation's length when no
        // context is stated, so that the record's peak is held to what this
        // run needed, and a pass as long as the rest of the budget holds, up
        // to the longest block a turn prefills.
        let positions = overridePositions ?? configuration.conversationPositions
        if policy.maximumPositions == nil { policy = policy.withContext(positions) }
        let sizesHeld =
            configuration.sizesHeldExpertsByBudget && configuration.budgetBytes != nil
            && configuration.rung == .layerDenseAndHead
        let held: Int? =
            sizesHeld
            ? nil
            : (configuration.rung == .layerDenseAndHead
                ? configuration.options.heldExpertsPerLayer : 0)
        let block = overrideBlockTokens ?? configuration.longestBlockTokens
        let plan = try Qwen4MemoryPlan.admitted(
            rung: configuration.rung, census: census, config: container.config, policy: policy,
            budgetBytes: configuration.budgetBytes,
            expertPoolSlots: configuration.options.expertPoolSlots,
            blockTokens: block, heldExpertsPerLayer: held,
            sizesHeldExpertsByBudget: sizesHeld,
            previousHeldExpertsPerLayer: previousHeldExpertsPerLayer,
            heldExpertRule: configuration.heldExpertRule)
        if !sizesHeld, let held {
            guard plan.heldExpertsPerLayer == held else {
                throw Qwen4Error.configuration(
                    "MINIRUN_QWEN4_HELD_EXPERTS=\(held): a layer holds \(container.config.expertsPerToken) "
                        + "to \(container.config.routedExpertCount) experts, or 0")
            }
        }
        guard positions <= plan.contextPositions else {
            throw Qwen4Error.configuration(
                "the run reaches \(positions) positions; its plan at \(configuration.rung.rawValue) "
                    + "under \(policy.name) holds \(plan.contextPositions)")
        }
        return plan
    }

    private static func runOnDefaultDevice(_ configuration: Configuration) throws -> Record {
        if configuration.device == .cpu, configuration.options.activationDType != .float32 {
            throw Qwen4Error.configuration(cpuBFloat16Refusal)
        }
        let forced = configuration.forcedTokenIDs
        if let forced, forced.isEmpty {
            throw Qwen4Error.configuration("a forced run needs at least one forced id")
        }
        for (index, turn) in configuration.followingTurns.enumerated() {
            if turn.inputTokenIDs.isEmpty || turn.newTokens < 1 || turn.forcedTokenIDs?.isEmpty == true
                || (turn.passTokens ?? 1) < 1
            {
                throw Qwen4Error.configuration(
                    "turn \(index + 2) needs input ids, a positive count, forced ids if any, and "
                        + "a positive pass")
            }
        }
        // Before the container is opened: capture the process's baseline
        // footprint and live Metal allocations, and drop cached container pages
        // when requested.
        let entryFootprint = ProcessFootprint.current()?.footprintBytes ?? 0
        let entryGPUAllocated = Qwen4GPUResidencyAccounting.currentGPUAllocatedBytes()
        let eviction = configuration.evictsFileCache
            ? try FileCacheEviction.evict(directory: configuration.containerDirectory) : nil
        let opened = MonotonicClock.now()
        let container = try Qwen4Container(directory: configuration.containerDirectory)
        guard let residency = configuration.rung.residency else {
            throw Qwen4Error.configuration("rung \(configuration.rung.rawValue) is not one this runner takes")
        }
        let elasticPerTurn =
            configuration.sizesHeldExpertsByBudget && configuration.budgetBytes != nil
            && configuration.rung == .layerDenseAndHead
        let firstSteps = Swift.min(
            configuration.newTokens, configuration.forcedTokenIDs?.count ?? Int.max)
        let firstPositions =
            elasticPerTurn
            ? (configuration.promptTokenIDs.count + firstSteps - 1)
            : nil
        let firstBlock = elasticPerTurn ? configuration.promptTokenIDs.count : nil
        // The plan first: it refuses a held width the model would not take.
        let plan = try Self.plan(
            for: configuration, container: container, positions: firstPositions,
            blockTokens: firstBlock)
        MLX.GPU.set(cacheLimit: Int(clamping: plan.mlxCacheBytes))
        if plan.nativeDecodeBytes != nil { MLX.Memory.clearCache() }
        var maxPlanRequiredBytes = plan.requiredBytes
        let census = try Qwen4ByteCensus(
            container: container, mapsCleanFiles: configuration.options.mapsCleanResidentTensors)
        var options = configuration.resolvedModelOptions(for: census)
        options.residency = residency
        options.heldExpertsPerLayer = plan.heldExpertsPerLayer
        options.streamSchedule = plan.streamSchedule
        options.residencyReservedHeadroomBytes =
            Qwen4GPUResidencyAccounting.totalReservedHeadroomBytes(
                entryFootprintBytes: entryFootprint,
                entryGPUAllocatedBytes: entryGPUAllocated)
        let model = try Qwen4Model(container: container, options: options)
        if options.nativeDecode, firstSteps > 1 {
            try model.prepareNativeDecode(
                withMTP: false, startPosition: configuration.promptTokenIDs.count)
        }
        let openSeconds = MonotonicClock.seconds(since: opened)
        try configuration.preparesModel?(model)
        // The plan left the census's clean mappings out of the budget; a run
        // that read any of them into memory instead is not the run planned.
        guard model.mappedResidentBytes >= plan.mappedResidentBytes else {
            throw Qwen4Error.configuration(
                "the model mapped \(model.mappedResidentBytes) B clean; its plan left "
                    + "\(plan.mappedResidentBytes) B out of the budget")
        }

        let residencyCeiling = Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
            configuration.policy.residencyCeilingBytes
                ?? GPUResidencyLimits.current().residencyCeilingBytes,
            entryFootprintBytes: entryFootprint,
            entryGPUAllocatedBytes: entryGPUAllocated)
        let isGPU = configuration.device == .gpu
        let wiredLimitTarget: UInt64
        switch configuration.wiredLimit {
        case .disabled:
            wiredLimitTarget = 0
        case .automatic:
            wiredLimitTarget = Qwen4WiredMemory.recommendedLimitBytes(
                pinnedBytes: plan.pinnedBytes,
                heldExpertBytes: plan.heldExpertBytes,
                mlxCacheBytes: plan.mlxCacheBytes,
                holdsRoutedExperts: plan.heldExpertsPerLayer > 0,
                residencyCeilingBytes: residencyCeiling,
                budgetBytes: configuration.budgetBytes,
                isGPU: isGPU,
                optIn: true)
        case .bytes(let requested):
            wiredLimitTarget = Qwen4WiredMemory.clampedLimitBytes(
                requestedBytes: requested,
                residencyCeilingBytes: residencyCeiling,
                budgetBytes: configuration.budgetBytes,
                isGPU: isGPU)
        }
        let wiredLease = Qwen4WiredMemoryLease.acquire(bytes: wiredLimitTarget)
        defer { wiredLease?.release() }

        let conversation = try Qwen4Conversation(
            model: model, passTokens: plan.passTokens, stopTokenIDs: configuration.stopTokenIDs)
        // Before the first turn's clock: the short FMA chain each decode pass
        // runs after its seconds, for the pass lines (as the App's reply).
        try model.preparePassFMASample()
        var turnStarted = MonotonicClock.now()
        var nativeStepsAtStart = model.nativeDecodeSteps
        var first = try conversation.respond(
            to: configuration.promptTokenIDs, maxNewTokens: configuration.newTokens,
            stop: configuration.freeStopRule, forcedTokenIDs: forced)
        var turnWallSeconds = [MonotonicClock.seconds(since: turnStarted)]
        // After the turn's seconds, as the App's reply does it.
        first.nativeReadProbe = try Qwen4RunEngine.replyReadProbe(
            model: model, nativeStepsAtStart: nativeStepsAtStart)
        first.hold(to: configuration.expectedTokenIDs)
        var turns = [first]
        for following in configuration.followingTurns {
            let turnPass: Int?
            let turnHeld: Int?
            if elasticPerTurn {
                let positions = conversation.positions(
                    afterTurnOf: following.inputTokenIDs, maxNewTokens: following.steps)
                let fedCount = conversation.fedTokenIDs(for: following.inputTokenIDs).count
                let turnBlock = Swift.max(1, fedCount - 1)
                let turnPlan = try Self.plan(
                    for: configuration, container: container, positions: positions,
                    blockTokens: turnBlock,
                    previousHeldExpertsPerLayer: model.experts.held?.width ?? 0)
                MLX.GPU.set(cacheLimit: Int(clamping: turnPlan.mlxCacheBytes))
                if turnPlan.nativeDecodeBytes != nil { MLX.Memory.clearCache() }
                maxPlanRequiredBytes = Swift.max(maxPlanRequiredBytes, turnPlan.requiredBytes)
                turnPass = following.passTokens ?? turnPlan.passTokens
                turnHeld = turnPlan.heldExpertsPerLayer
            } else {
                turnPass = following.passTokens
                turnHeld = nil
            }
            turnStarted = MonotonicClock.now()
            nativeStepsAtStart = model.nativeDecodeSteps
            var turn = try conversation.respond(
                to: following.inputTokenIDs, maxNewTokens: following.newTokens,
                stop: configuration.freeStopRule, forcedTokenIDs: following.forcedTokenIDs,
                passTokens: turnPass, heldExpertsPerLayer: turnHeld)
            turnWallSeconds.append(MonotonicClock.seconds(since: turnStarted))
            turn.nativeReadProbe = try Qwen4RunEngine.replyReadProbe(
                model: model, nativeStepsAtStart: nativeStepsAtStart)
            turn.hold(to: following.expectedTokenIDs)
            turns.append(turn)
        }
        let stated = turns.compactMap(\.matchesExpected)
        let dtype = options.activationDType

        let resident = model.residentBytes
        let footprint = ProcessFootprint.current()
        var reads = [String: Int]()
        var hits = [String: Int]()
        for phase in DeepSeekV41ExpertCountingPhase.allCases {
            guard let counts = model.experts.tileCounts(phase) else { continue }
            reads["\(phase)"] = counts.reads
            hits["\(phase)"] = counts.hits
        }
        let behaviour = container.behaviour
        var record = Record(
            codeRevision: BuildInfo.gitRevision,
            containerPath: configuration.containerDirectory.path,
            sourceRepository: container.manifest.sourceRepository,
            sourceRevision: container.manifest.sourceRevision,
            layout: container.manifest.layout.rawValue,
            normWeightConvention: behaviour.normConvention.rawValue,
            hyperConnectionDownIncludesInject: behaviour.hyperConnectionDownIncludesInject,
            routerArithmetic: behaviour.routerArithmetic.rawValue,
            qsaTieRule: behaviour.tieRule.rawValue, rung: configuration.rung, plan: plan,
            prefillPasses: first.passes,
            activationDType: "\(options.activationDType)",
            verifiesTileDigests: options.verifiesTileDigests,
            expertPoolSlots: plan.expertPoolSlots,
            heldExpertsPerLayer: model.experts.heldExpertsPerLayer,
            heldExpertBytes: model.experts.heldBytes, device: configuration.device.rawValue,
            promptTokenIDs: configuration.promptTokenIDs, generatedTokenIDs: first.generatedTokenIDs,
            forcedTokenIDs: first.forcedTokenIDs, expectedTokenIDs: first.expectedTokenIDs,
            matchesExpected: first.matchesExpected,
            stopsAtEndOfSequence: configuration.stopsAtEndOfSequence, stopRule: first.stopRule,
            stopTokenIDs: configuration.stopTokenIDs, finishReason: first.finishReason,
            logProbabilityDType: Qwen4StepScore.dtypeName(dtype),
            logProbabilityRule: Qwen4StepScore.rule, steps: first.steps,
            top1EqualsForcedSteps: first.top1EqualsForcedSteps,
            openSeconds: openSeconds, prefillSeconds: first.prefillSeconds,
            decodeSeconds: first.decodeSeconds, prefillReads: first.prefillReads,
            decodeReadsPerToken: first.decodeReadsPerToken, turns: turns,
            conversationPositions: plan.contextPositions,
            allTurnsMatchExpected: stated.isEmpty ? nil : !stated.contains(false),
            expertTilesRead: reads, expertTileHits: hits,
            residentLayerDenseBytes: resident.layerDense,
            residentFinalMixerBytes: resident.finalMixer, residentHeadBytes: resident.head,
            residentExpertBytes: resident.experts, stateBytes: conversation.state.residentBytes,
            peakFootprintBytes: footprint?.peakFootprintBytes, mlxPeakBytes: MLX.GPU.peakMemory,
            planRequiredBytes: maxPlanRequiredBytes,
            peakWithinPlan: footprint.map { $0.peakFootprintBytes <= maxPlanRequiredBytes },
            expertQueueDepth: model.experts.activeReaderCount,
            turnWallSeconds: turnWallSeconds,
            decodeProfile: model.profileSummary, streamReadAhead: model.streamReadAhead,
            routing: options.recordsRouting ? model.routingLog : nil,
            fileCacheEviction: eviction,
            expertsBypassFileCache: model.experts.expertsBypassFileCache,
            ubcVictimCache: model.experts.ubcVictimCacheStats,
            compressedBytes: footprint?.compressedBytes,
            mappedResidentBytes: model.mappedResidentBytes,
            wiredLimitBytes: wiredLease?.appliedBytes ?? 0,
            expertCachePolicy: model.experts.heldCachePolicy?.rawValue
                ?? (model.experts.isResident ? "resident" : "no-cache"),
            interLayerAsyncEval: options.interLayerAsyncEval,
            hitWhileMiss: model.decodeSplitsHeldGathers,
            heldWidthChoice: plan.heldWidthChoice,
            kvQuantMode: options.kvQuantMode == .bf16 ? nil : options.kvQuantMode.rawValue)
        if options.nativeDecode {
            record.nativeDecode = NativeDecode(
                steps: model.nativeDecodeSteps, mlxSteps: model.nativeDecodeFallbackSteps,
                addedBytes: model.nativeDecodeBytes,
                copiedWeightBytes: model.nativeDecodeCopiedWeightBytes,
                plannedBytes: plan.nativeDecodeBytes ?? 0,
                allocatedBytes: model.nativeDecodeAllocatedBytes,
                expertsResident: model.experts.isResident, stateBytes: model.nativeDecodeStateBytes,
                overlappedLayers: options.nativeHitWhileMiss ? model.nativeOverlappedLayers : nil)
            if options.nativePrefetch {
                record.nativeDecode?.prefetch = Qwen4RunEngine.expertPrefetch(model)
                record.nativeDecode?.stagingBytes = model.experts.stagingBytes
                record.nativeDecode?.plannedStagingBytes = plan.nativeExpertStagingBytes ?? 0
            }
        }
        if let directory = configuration.outputDirectory {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let name = recordName(record)
            try encoder.encode(record).write(to: directory.appendingPathComponent(name))
        }
        return record
    }

    /// `qwen4-<layout>-<rung>[-cpu][-forced]-<n>tok.json` for one turn: a
    /// GPU free run keeps the name it always had. A conversation adds
    /// `-chat` and each later turn's count, and `-stepwise` when a later
    /// turn fed one token a pass:
    /// `qwen4-<layout>-<rung>[-cpu][-forced]-chat[-stepwise]-<n1>tok-<n2>tok.json`.
    static func recordName(_ record: Record) -> String {
        var name = "qwen4-\(record.layout)-\(record.rung.rawValue)"
        if record.device != Qwen4RunDevice.gpu.rawValue { name += "-\(record.device)" }
        if record.turns.contains(where: { $0.forcedTokenIDs != nil }) { name += "-forced" }
        if record.turns.count > 1 {
            name += "-chat"
            if record.turns.dropFirst().contains(where: { $0.passTokens == 1 }) { name += "-stepwise" }
        }
        if record.heldExpertsPerLayer > 0 { name += "-held\(record.heldExpertsPerLayer)" }
        if let profile = record.decodeProfile { name += "-profile-\(profile.mode.rawValue)" }
        if record.nativeDecode != nil { name += "-native" }
        if let kvQuant = record.kvQuantMode { name += "-\(kvQuant)" }
        let counts = record.turns.isEmpty
            ? [record.generatedTokenIDs.count] : record.turns.map(\.generatedTokenIDs.count)
        return name + counts.map { "-\($0)tok" }.joined() + ".json"
    }
}

/// The MLX device a stated run computes on.
public enum Qwen4RunDevice: String, Codable, Sendable {
    case gpu
    case cpu

    public var mlxDevice: Device {
        switch self {
        case .gpu: return .gpu
        case .cpu: return .cpu
        }
    }
}

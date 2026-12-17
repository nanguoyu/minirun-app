import CryptoKit
import Foundation
import MLX
import StorageCore
import XCTest

@testable import MinirunRunners
@testable import ModelAdapters

/// MTP off against on over a real container, in an order the caller states
/// (A/B/B/A), on one model after the stated run (`docs/design/qwen4-mtp.md`
/// stage 4). Each arm is a fresh conversation's first turn on the stated
/// prompt through ``Qwen4Conversation``, the stated runs' entry; every arm
/// with MTP is held to the arm without it of the same length: the same ids
/// and every step's score byte for byte.
///
/// | variable | meaning |
/// | --- | --- |
/// | `MINIRUN_QWEN4_MTP_ARMS` | arms in order, comma-separated, each `<depth>-<tokens>` with an optional `-g`, `-r` or `-gr`: `0-64,3-64,3-64-gr,0-64`; depth 0 is the decode loop, `g` stops each chain by the margin gate, `r` drafts with the draft head's rows |
/// | `MINIRUN_QWEN4_MTP_MODE` | `batched` (default) or `rows`: the verify pass's form |
/// | `MINIRUN_QWEN4_MTP_GATE` | the `g` arms' gate, thresholds separated by `/` or `_`, `anemll` (`0.6/0.6/1.4/1.4`) or `calibrated` (default, `5/5/5/5`) |
/// | `MINIRUN_QWEN4_MTP_DRAFT_ROWS` | the `r` arms' draft head rows (default 73728, 144 head tiles) |
/// | `MINIRUN_QWEN4_MTP_MAPPING_BOTH` | `1`: every arm again on a model with the clean mapping the other way, held to the first model's arm |
/// | `MINIRUN_QWEN4_MTP_PROMPT_SET` | the arms on every prompt of `Tools/qwen4/reference/mtp_prompt_sets/<name>.json` in turn, each on a model of its own, in place of the stated prompt, the arms after the opening depth-0 arms in the stated and the reverse order on alternate prompts (``promptSet(_:containerDirectory:)``) |
/// | `MINIRUN_QWEN4_MTP_REASONING` | the set's reasoning efforts, comma-separated (`off`, `low`, `high`, `xhigh`; default `off`): every prompt at the first, then every prompt at the next |
/// | `MINIRUN_QWEN4_MTP_ARMS_<EFFORT>` | a prompt set's arms at that effort (`MINIRUN_QWEN4_MTP_ARMS_HIGH`), in place of `MINIRUN_QWEN4_MTP_ARMS` |
/// | `MINIRUN_QWEN4_MTP_DISPATCH_PROFILE` | `1`, with `MINIRUN_QWEN4_NATIVE=1`: every pass through the native layers, a decode step and a verify pass of any rows, profiles one layer of each kind dispatch by dispatch; each arm's record keeps them (``Arm/passProfiles``) and the log their medians by rows. A diagnostic: the profiled layers' dispatches go to the GPU one command buffer each, which slows a pass |
///
/// The record lands in `<MINIRUN_QWEN4_OUT>/mtp/`, one a prompt of a set.
enum Qwen4MTPArm {
    struct Configuration {
        var arms: [(depth: Int, tokens: Int, gated: Bool, rows: Bool)]
        var mode: Qwen4VerifyMode
        var gate = Qwen4MTPGate.calibrated
        var draftHeadRows = 73_728
        /// The arms again on a model whose resident weights are mapped the
        /// other way.
        var comparesMapping = false
        /// Every native pass profiled (`MINIRUN_QWEN4_MTP_DISPATCH_PROFILE`).
        var profilesDispatches = false
        var maximumDepth: Int { arms.map(\.depth).max() ?? 0 }
    }

    static func load(
        _ environment: [String: String] = ProcessInfo.processInfo.environment, defaultTokens: Int,
        reasoningEffort: String? = nil
    ) throws -> Configuration? {
        // A prompt set's effort may state its own arms.
        let effortArms = reasoningEffort.flatMap {
            environment["MINIRUN_QWEN4_MTP_ARMS_\($0.uppercased())"]
        }
        guard let text = effortArms ?? environment["MINIRUN_QWEN4_MTP_ARMS"], !text.isEmpty else {
            return nil
        }
        var arms = [(depth: Int, tokens: Int, gated: Bool, rows: Bool)]()
        for item in text.split(separator: ",") {
            let fields = item.split(separator: "-")
            let parts = fields.prefix(2).map { Int($0) }
            let flags = fields.count == 3 ? String(fields[2]) : ""
            guard fields.count == 2 || fields.count == 3, parts.count == 2,
                let depth = parts[0], let tokens = parts[1], depth >= 0, depth <= 8, tokens >= 1,
                ["", "g", "r", "gr"].contains(flags), fields.count == 2 || !flags.isEmpty
            else {
                throw Qwen4ModelFixture.Failure(
                    "MINIRUN_QWEN4_MTP_ARMS: '\(item)' is not <depth>-<tokens>[-g|-r|-gr]")
            }
            arms.append((depth, tokens, flags.contains("g"), flags.contains("r")))
        }
        let modeName = environment["MINIRUN_QWEN4_MTP_MODE"] ?? "batched"
        guard let mode = Qwen4VerifyMode(rawValue: modeName) else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_MTP_MODE '\(modeName)'")
        }
        var configuration = Configuration(arms: arms, mode: mode)
        if let text = environment["MINIRUN_QWEN4_MTP_GATE"], !text.isEmpty {
            guard let gate = Qwen4MTPGate(text) else {
                throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_MTP_GATE '\(text)'")
            }
            configuration.gate = gate
        }
        if let text = environment["MINIRUN_QWEN4_MTP_DRAFT_ROWS"], !text.isEmpty {
            guard let rows = Int(text), rows > 0 else {
                throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_MTP_DRAFT_ROWS '\(text)'")
            }
            configuration.draftHeadRows = rows
        }
        switch environment["MINIRUN_QWEN4_MTP_MAPPING_BOTH"] {
        case nil, "", "0": break
        case "1": configuration.comparesMapping = true
        case let other?:
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_MTP_MAPPING_BOTH '\(other)'")
        }
        switch environment["MINIRUN_QWEN4_MTP_DISPATCH_PROFILE"] {
        case nil, "", "0": break
        case "1": configuration.profilesDispatches = true
        case let other?:
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_MTP_DISPATCH_PROFILE '\(other)'")
        }
        return configuration
    }

    /// One prompt of a set at one reasoning effort, as the arms ran it.
    struct SetPrompt: Codable {
        let name: String
        let promptClass: String
        let reasoningEffort: String
        let promptTokenIDs: [Int]
        /// Whether the arms ran in the reverse of the stated order.
        let armsReversed: Bool
    }

    /// The prompts of `MINIRUN_QWEN4_MTP_PROMPT_SET`, each one user turn
    /// encoded by ``Qwen4ChatEncoding`` at every effort of
    /// `MINIRUN_QWEN4_MTP_REASONING` with the container's own tokenizer
    /// (`tiktoken.model`, held to its pinned size and SHA-256); nil when no
    /// set is named. The arms run in the stated order on every other prompt
    /// and in the reverse order on the rest, alternating again at each
    /// effort, so that every prompt runs in both orders across two efforts.
    static func promptSet(
        _ environment: [String: String] = ProcessInfo.processInfo.environment,
        containerDirectory: URL
    ) throws -> [SetPrompt]? {
        guard let name = environment["MINIRUN_QWEN4_MTP_PROMPT_SET"], !name.isEmpty else {
            return nil
        }
        guard name.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") })
        else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_MTP_PROMPT_SET '\(name)'")
        }
        var efforts = [Qwen4ReasoningEffort]()
        for item in (environment["MINIRUN_QWEN4_MTP_REASONING"] ?? "off").split(separator: ",") {
            guard let effort = Qwen4ReasoningEffort(rawValue: String(item)) else {
                throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_MTP_REASONING '\(item)'")
            }
            efforts.append(effort)
        }
        guard !efforts.isEmpty else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_MTP_REASONING names no effort")
        }
        let file = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../Tools/qwen4/reference/mtp_prompt_sets/\(name).json")
            .standardizedFileURL
        struct Set: Decodable {
            struct Prompt: Decodable {
                let name: String
                let `class`: String
                let text: String
            }
            let prompts: [Prompt]
        }
        let set = try JSONDecoder().decode(Set.self, from: Data(contentsOf: file))
        guard !set.prompts.isEmpty else {
            throw Qwen4ModelFixture.Failure("\(file.path) holds no prompt")
        }
        let tokenizerData = try Data(
            contentsOf: containerDirectory.appendingPathComponent("tiktoken.model"))
        guard tokenizerData.count == Qwen4Tokenizer.tiktokenModelBytes,
            SHA256.hash(data: tokenizerData).map({ String(format: "%02x", $0) }).joined()
                == Qwen4Tokenizer.tiktokenModelSHA256
        else {
            throw Qwen4ModelFixture.Failure("the container's tiktoken.model is not the pinned file")
        }
        let tokenizer = try Qwen4Tokenizer(data: tokenizerData)
        return try efforts.enumerated().flatMap { e, effort in
            try set.prompts.enumerated().map { p, prompt in
                SetPrompt(
                    name: prompt.name, promptClass: prompt.class, reasoningEffort: effort.rawValue,
                    promptTokenIDs: try Qwen4ChatEncoding(
                        messages: [.user(prompt.text)], reasoningEffort: effort
                    ).encode(using: tokenizer),
                    armsReversed: (p + e) % 2 == 1)
            }
        }
    }

    /// `ProcessInfo`'s thermal state by name.
    static var thermalState: String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    struct Arm: Codable {
        let order: Int
        let depth: Int
        let tokens: Int
        /// The margin gate the arm's chains stopped by; nil is none.
        let gate: Qwen4MTPGate?
        /// The draft head's rows; nil is the whole head.
        let draftHeadRows: Int?
        /// Mean drafts a cycle verified: the verify pass's rows less one.
        let meanDrafted: Double?
        let generatedTokenIDs: [Int]
        let finishReason: String
        let prefillSeconds: Double
        /// Seconds an emitted id after the prefill's: the decode loop's
        /// passes, or each cycle's seconds shared by the ids it emitted.
        let meanSecondsPerToken: Double
        let medianSecondsPerToken: Double
        let decodeSeconds: Double
        let turnWallSeconds: Double
        let cycles: Int
        let tokensPerPass: Double?
        let acceptedShare: Double?
        /// `[i - 1]`: the share of cycles reaching draft `i` that accepted it.
        let positionAcceptance: [Double]
        let meanUnionExperts: Double?
        let meanDraftSeconds: Double?
        let meanVerifySeconds: Double?
        let meanRollbackSeconds: Double?
        /// The arm's decode steps and verify passes through the native pass
        /// (`MINIRUN_QWEN4_NATIVE=1`), and those through MLX's.
        let nativeSteps: Int
        let nativeFallbackSteps: Int
        let nativeVerifyPasses: Int
        let nativeVerifyFallbackPasses: Int
        let readsPerToken: Qwen4StatedRun.Reads
        let mlxPeakBytes: Int
        /// Ids and step scores equal to the MTP-off arm of the same length.
        let identicalToOff: Bool?
        let firstDifference: String?
        let mtp: Qwen4MTPTurn?
        /// `ProcessInfo`'s thermal state when the arm ended.
        let thermalState: String
        /// Each native pass of the arm, profiled
        /// (`MINIRUN_QWEN4_MTP_DISPATCH_PROFILE`); nil when not asked.
        var passProfiles: [PassProfile]? = nil
        /// Mean and total verify-pass expert pool IO wait across cycles (seconds).
        var meanVerifyExpertWaitSeconds: Double? = nil
        var totalVerifyExpertWaitSeconds: Double? = nil
        /// Dual-FD Selective UBC Victim Cache delta for this arm, when available.
        var ubcVictimCache: Qwen4UBCVictimCacheStats? = nil
        /// Process VM compressed bytes at the end of this arm.
        var compressedBytes: UInt64? = nil
    }

    /// A native pass, profiled: its rows and seconds, its layers' host and
    /// GPU seconds and host waits, the expert pool's wait, the head's
    /// seconds, and each profiled layer's dispatches
    /// (``Qwen4NativeLayer/dispatchNames``, or
    /// ``Qwen4NativeLayer/rowsDispatchNames`` for several rows) with the
    /// union of its rows' routed experts.
    struct PassProfile: Codable {
        let rows: Int
        let seconds: Double
        let layerWallSeconds: Double
        let layerGPUSeconds: Double
        let layerWaits: Int
        let expertWaitSeconds: Double
        let headComputeSeconds: Double
        let layers: [Layer]

        struct Layer: Codable {
            let layer: Int
            let kind: String
            let unionExperts: Int
            let names: [String]
            let gpuSeconds: [Double]
        }

        init(_ pass: Qwen4Model.NativePassProfile) {
            rows = pass.rows
            seconds = pass.seconds
            layerWallSeconds = pass.timings.layerWallSeconds
            layerGPUSeconds = pass.timings.layerGPUSeconds
            layerWaits = pass.timings.layerWaits
            expertWaitSeconds = pass.timings.expertWaitSeconds
            headComputeSeconds = pass.timings.headComputeSeconds
            layers = pass.timings.nativeDispatchProfiles.map {
                Layer(
                    layer: $0.layer, kind: $0.kind, unionExperts: pass.unions[$0.layer], names: $0.names,
                    gpuSeconds: $0.gpuSeconds)
            }
        }
    }

    /// Each rows count's passes, their medians, and each profiled layer's
    /// median milliseconds a dispatch.
    static func printProfiles(_ profiles: [PassProfile], order: Int) {
        func median(_ values: [Double]) -> Double {
            let sorted = values.sorted()
            return sorted.isEmpty ? 0 : sorted[sorted.count / 2]
        }
        for rows in Set(profiles.map(\.rows)).sorted() {
            let passes = profiles.filter { $0.rows == rows }
            print(
                "Qwen4 MTP arm \(order) profile, \(rows) rows: \(passes.count) passes, "
                    + String(
                        format: "median %.4f s, layers %.4f s on the GPU and %.4f s on the host, "
                            + "expert wait %.4f s, head %.4f s, %d host waits",
                        median(passes.map(\.seconds)), median(passes.map(\.layerGPUSeconds)),
                        median(passes.map(\.layerWallSeconds)), median(passes.map(\.expertWaitSeconds)),
                        median(passes.map(\.headComputeSeconds)), passes[0].layerWaits))
            for layer in Set(passes.flatMap { $0.layers.map(\.layer) }).sorted() {
                let entries = passes.compactMap { $0.layers.first { $0.layer == layer } }
                guard let names = entries.first?.names else { continue }
                let dispatches = names.indices.map { index in
                    String(format: "%@ %.3f", names[index], 1000 * median(entries.map { $0.gpuSeconds[index] }))
                }
                print(
                    "  layer \(layer) (\(entries[0].kind)), union "
                        + String(format: "%.1f", median(entries.map { Double($0.unionExperts) }))
                        + ", ms a dispatch: " + dispatches.joined(separator: "; ")
                        + String(format: "; sum %.3f", 1000 * median(entries.map { $0.gpuSeconds.reduce(0, +) })))
            }
        }
    }

    /// Each verify row count's native walk-gap medians across `cycles`.
    static func printVerifyWalks(_ cycles: [Qwen4MTPCycle], order: Int) {
        let withWalk = cycles.filter { $0.verifyWalk != nil }
        guard !withWalk.isEmpty else { return }
        func median(_ values: [Double]) -> Double {
            let sorted = values.sorted()
            return (sorted[(sorted.count - 1) / 2] + sorted[sorted.count / 2]) / 2
        }
        for rows in Set(withWalk.map { $0.drafted + 1 }).sorted() {
            let group = withWalk.filter { $0.drafted + 1 == rows }
            let walks = group.compactMap(\.verifyWalk)
            func ms(_ term: KeyPath<Qwen4WalkGaps, Double>) -> String {
                String(format: "%.3f", 1000 * median(walks.map { $0[keyPath: term] }))
            }
            print(
                "Qwen4 MTP arm \(order) verify walk, \(rows) rows: \(walks.count) passes, medians: "
                    + String(format: "verify %.4f s, ", median(group.map(\.verifySeconds)))
                    + "buffers \(median(walks.map { Double($0.buffers) })), "
                    + "waits \(median(walks.map { Double($0.waits) })), "
                    + "GPU idle \(ms(\.gpuIdleSeconds)) ms over \(median(walks.map { Double($0.gaps) })) gaps; "
                    + "ms: wake \(ms(\.wakeSeconds)), settle \(ms(\.settleSeconds)), "
                    + "routing \(ms(\.routingSeconds)), prefetch \(ms(\.prefetchSeconds)), "
                    + "operand \(ms(\.operandSeconds)), bind \(ms(\.bindSeconds)), "
                    + "hits \(ms(\.hitsSeconds)), PLE \(ms(\.pleSeconds)), "
                    + "encode \(ms(\.encodeSeconds)), commit \(ms(\.commitSeconds)), "
                    + "launch \(ms(\.launchSeconds)); "
                    + "ahead \(median(walks.map { Double($0.aheadBuffers) })) buffers in \(ms(\.aheadSeconds)) ms")
        }
    }

    struct Record: Codable {
        let codeRevision: String
        /// The prompt of a set the arms ran; nil for the stated prompt.
        let prompt: SetPrompt?
        /// `ProcessInfo`'s thermal state before the first arm.
        let thermalStateAtStart: String
        let containerPath: String
        let rung: String
        let mode: String
        let activationDType: String
        let promptTokens: Int
        let planRequiredBytes: UInt64
        let mtpTerms: Qwen4MTPPlan
        let expertPoolSlots: Int
        let heldExpertsPerLayer: Int
        let headBytes: Int
        let streamSchedule: String
        let arms: [Arm]
        let identical: Bool
        /// Whether the first model mapped its resident weights clean, the
        /// MTP head's mapped bytes and what the census says it maps.
        let mapsCleanResidentTensors: Bool
        let mtpHeadMappedBytes: Int
        let mtpHeadCensusMappedBytes: UInt64
        /// The arms on the model mapped the other way
        /// (`MINIRUN_QWEN4_MTP_MAPPING_BOTH`), each held to the first
        /// model's arm of its order; nil when not asked.
        let otherMappingArms: [Arm]?
        let otherMappingMTPHeadMappedBytes: Int?
        let identicalAcrossMapping: Bool?
        let peakFootprintBytes: UInt64?
        let peakWithinPlan: Bool?
        var fileCacheEviction: FileCacheEviction? = nil
        var compressedBytes: UInt64? = nil
        var ubcVictimCache: Qwen4UBCVictimCacheStats? = nil
    }

    static func run(
        _ configuration: Configuration, stated: Qwen4StatedRun.Configuration, prompt: SetPrompt? = nil
    ) throws -> Record {
        let thermalStateAtStart = thermalState
        var configuration = configuration
        if let prompt {
            if prompt.armsReversed {
                // The depth-0 arms that open the run stay first: every later
                // arm is held to the first of them.
                let leading = configuration.arms.prefix { $0.depth == 0 }.count
                configuration.arms = Array(configuration.arms.prefix(leading))
                    + configuration.arms.dropFirst(leading).reversed()
            }
            print(
                "Qwen4 MTP arms on \(prompt.name) (\(prompt.promptClass)), reasoning "
                    + "\(prompt.reasoningEffort), \(prompt.promptTokenIDs.count) ids, arms "
                    + (prompt.armsReversed ? "reversed" : "in order") + ", thermal "
                    + thermalStateAtStart)
        }
        var eviction: FileCacheEviction?
        if stated.evictsFileCache {
            eviction = try FileCacheEviction.evict(directory: stated.containerDirectory)
        }
        let container = try Qwen4Container(directory: stated.containerDirectory)
        let plan = try Qwen4StatedRun.plan(for: stated, container: container)
        guard let residency = stated.rung.residency else {
            throw Qwen4ModelFixture.Failure("rung \(stated.rung.rawValue) is not one this runner takes")
        }
        let census = try Qwen4ByteCensus(manifest: container.manifest, config: container.config)
        let depth = Swift.max(1, configuration.maximumDepth)
        let terms = Qwen4MTPPlan.terms(depth: depth, plan: plan, census: census, config: container.config)
        var options = stated.resolvedModelOptions(for: census)
        options.residency = residency
        options.heldExpertsPerLayer = plan.heldExpertsPerLayer
        options.streamSchedule = plan.streamSchedule
        options.loadsMTPHead = true
        options.verifyRows = depth + 1
        options.profile = .off
        options.recordsRouting = false
        if terms.expertPoolSlots > 0 { options.expertPoolSlots = terms.expertPoolSlots }
        MLX.GPU.set(cacheLimit: Int(plan.mlxCacheBytes))
        MLX.Memory.clearCache()
        let residencyCeiling =
            stated.policy.residencyCeilingBytes
            ?? GPUResidencyLimits.current().residencyCeilingBytes
        let isGPU = stated.device == .gpu
        let wiredLimitTarget: UInt64
        switch stated.wiredLimit {
        case .disabled:
            wiredLimitTarget = 0
        case .automatic:
            wiredLimitTarget = Qwen4WiredMemory.recommendedLimitBytes(
                pinnedBytes: plan.pinnedBytes + terms.headDenseBytes,
                heldExpertBytes: plan.heldExpertBytes,
                mlxCacheBytes: plan.mlxCacheBytes,
                holdsRoutedExperts: plan.heldExpertsPerLayer > 0,
                residencyCeilingBytes: residencyCeiling,
                budgetBytes: stated.budgetBytes,
                isGPU: isGPU,
                optIn: true)
        case .bytes(let requested):
            wiredLimitTarget = Qwen4WiredMemory.clampedLimitBytes(
                requestedBytes: requested,
                residencyCeilingBytes: residencyCeiling,
                budgetBytes: stated.budgetBytes,
                isGPU: isGPU)
        }
        let wiredLease = Qwen4WiredMemoryLease.acquire(bytes: wiredLimitTarget)
        defer { wiredLease?.release() }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]

        // What the MTP head maps clean, by the census, when the model maps.
        let mtpCensusMapped =
            container.isOnInternalNonRemovableStorage
            ? try Qwen4Model.cleanMappingCensus(container: container).mtpDenseBytes : 0
        var mappings = [options.mapsCleanResidentTensors]
        if configuration.comparesMapping { mappings.append(!options.mapsCleanResidentTensors) }
        var passes = [(arms: [Arm], turns: [Qwen4Conversation.Turn], mtpMapped: Int)]()
        var model: Qwen4Model!
        for maps in mappings {
            // One model at a time: the first is released before the next is
            // read.
            model = nil
            MLX.Memory.clearCache()
            var passOptions = options
            passOptions.mapsCleanResidentTensors = maps
            model = try Qwen4Model(container: container, options: passOptions)
            if passOptions.nativeDecode {
                try model.prepareNativeDecode(
                    withMTP: configuration.maximumDepth > 0,
                    startPosition: stated.promptTokenIDs.count)
            }
            let mtpMapped = model.mtpHeadMappedBytes
            XCTAssertEqual(
                UInt64(mtpMapped), maps ? mtpCensusMapped : 0,
                "the MTP head maps what the census says it does")
            var arms = [Arm]()
            var turns = [Qwen4Conversation.Turn]()
            var offTurns = [Int: Qwen4Conversation.Turn]()
            for (order, arm) in configuration.arms.enumerated() {
                MLX.GPU.resetPeakMemory()
                let conversation = try Qwen4Conversation(
                    model: model, passTokens: plan.passTokens, stopTokenIDs: stated.stopTokenIDs)
                conversation.mtpVerifyMode = configuration.mode
                if arm.gated { conversation.mtpGate = configuration.gate }
                if arm.rows { conversation.mtpDraftHeadRows = configuration.draftHeadRows }
                let nativeAtStart = (
                    model.nativeDecodeSteps, model.nativeDecodeFallbackSteps, model.nativeVerifyPasses,
                    model.nativeVerifyFallbackPasses
                )
                let ubcAtStart = model.experts.ubcVictimCacheStats
                var passProfiles = [PassProfile]()
                if configuration.profilesDispatches {
                    model.nativePassProfileSink = { passProfiles.append(PassProfile($0)) }
                }
                let started = MonotonicClock.now()
                let turn: Qwen4Conversation.Turn
                do {
                    defer { model.nativePassProfileSink = nil }
                    turn = try conversation.respond(
                        to: stated.promptTokenIDs, maxNewTokens: arm.tokens, stop: stated.freeStopRule,
                        mtpDepth: arm.depth)
                }
                let wall = MonotonicClock.seconds(since: started)
                var identical: Bool?
                var difference: String?
                if arm.depth == 0 {
                    if offTurns[arm.tokens] == nil { offTurns[arm.tokens] = turn }
                }
                if let off = offTurns[arm.tokens] {
                    let sameIDs = off.generatedTokenIDs == turn.generatedTokenIDs
                    let sameSteps = try encoder.encode(off.steps) == encoder.encode(turn.steps)
                    identical = sameIDs && sameSteps
                    if !sameIDs {
                        let at = zip(off.generatedTokenIDs, turn.generatedTokenIDs).enumerated()
                            .first { $0.element.0 != $0.element.1 }?.offset
                        difference = "ids differ at \(at.map(String.init) ?? "the end")"
                    } else if !sameSteps {
                        let at = zip(off.steps, turn.steps).enumerated().first { $0.element.0 != $0.element.1 }?.offset
                        difference = "step scores differ at \(at.map(String.init) ?? "?")"
                    }
                }
                let decode = turn.decodeSeconds
                let sorted = decode.sorted()
                let cycles = turn.mtp?.cycles ?? []
                var acceptance = [Double]()
                if let mtp = turn.mtp {
                    for i in 1...Swift.max(1, mtp.depth) {
                        let reached = cycles.filter { $0.drafted >= i && $0.accepted >= i - 1 }
                        acceptance.append(
                            reached.isEmpty
                                ? 0 : Double(reached.filter { $0.accepted >= i }.count) / Double(reached.count))
                    }
                }
                func mean(_ values: [Double]) -> Double? {
                    values.isEmpty ? nil : values.reduce(0, +) / Double(values.count)
                }
                let verifyExpertWaits = cycles.compactMap(\.verifyExpertWaitSeconds)
                let ubcArmStats = model.experts.ubcVictimCacheStats.map { current in
                    ubcAtStart.map { current.subtracting($0) } ?? current
                }
                let armCompressed = ProcessFootprint.current()?.compressedBytes
                var record = Arm(
                    order: order, depth: arm.depth, tokens: arm.tokens,
                    gate: turn.mtp?.gate, draftHeadRows: turn.mtp?.draftHeadRows,
                    meanDrafted: mean(cycles.map { Double($0.drafted) }),
                    generatedTokenIDs: turn.generatedTokenIDs, finishReason: turn.finishReason,
                    prefillSeconds: turn.prefillSeconds,
                    meanSecondsPerToken: mean(decode) ?? 0,
                    medianSecondsPerToken: sorted.isEmpty ? 0 : sorted[sorted.count / 2],
                    decodeSeconds: decode.reduce(0, +), turnWallSeconds: wall, cycles: cycles.count,
                    tokensPerPass: turn.mtp?.tokensPerPass, acceptedShare: turn.mtp?.acceptedShare,
                    positionAcceptance: acceptance,
                    meanUnionExperts: mean(cycles.map(\.meanUnionExperts)),
                    meanDraftSeconds: mean(cycles.map(\.draftSeconds)),
                    meanVerifySeconds: mean(cycles.map(\.verifySeconds)),
                    meanRollbackSeconds: mean(cycles.map(\.rollbackSeconds)),
                    nativeSteps: model.nativeDecodeSteps - nativeAtStart.0,
                    nativeFallbackSteps: model.nativeDecodeFallbackSteps - nativeAtStart.1,
                    nativeVerifyPasses: model.nativeVerifyPasses - nativeAtStart.2,
                    nativeVerifyFallbackPasses: model.nativeVerifyFallbackPasses - nativeAtStart.3,
                    readsPerToken: turn.decodeReadsPerToken, mlxPeakBytes: MLX.GPU.peakMemory,
                    identicalToOff: identical, firstDifference: difference, mtp: turn.mtp,
                    thermalState: thermalState,
                    meanVerifyExpertWaitSeconds: mean(verifyExpertWaits),
                    totalVerifyExpertWaitSeconds: verifyExpertWaits.isEmpty
                        ? nil : verifyExpertWaits.reduce(0, +),
                    ubcVictimCache: ubcArmStats,
                    compressedBytes: armCompressed)
                if configuration.profilesDispatches { record.passProfiles = passProfiles }
                arms.append(record)
                turns.append(turn)
                let ubcSummary: String
                if let ubc = ubcArmStats, ubc.enabled {
                    ubcSummary = String(
                        format: ", ubc ghost %d/%d (%.1f%%), cached %d, nocache %d, trips %d",
                        ubc.ghostHits, ubc.totalReads, ubc.ghostHitRate * 100,
                        ubc.cachedReads, ubc.nocacheReads, ubc.breakerTrips)
                } else {
                    ubcSummary = ""
                }
                let samHits = cycles.filter { $0.samMatchLength != nil }.count
                let samSummary = samHits > 0 ? ", sam \(samHits)/\(cycles.count)" : ""
                print(
                    "Qwen4 MTP arm \(order) depth \(arm.depth)"
                        + (record.gate.map { " gate \($0)" } ?? "")
                        + (record.draftHeadRows.map { " draft rows \($0)" } ?? "")
                        + " \(arm.tokens) tokens: "
                        + "\(turn.generatedTokenIDs.count) ids (\(turn.finishReason)), "
                        + String(format: "%.4f s a token mean, %.4f median", record.meanSecondsPerToken,
                            record.medianSecondsPerToken)
                        + (record.tokensPerPass.map { String(format: ", %.2f a pass", $0) } ?? "")
                        + (record.meanDrafted.map { String(format: ", %.2f drafted", $0) } ?? "")
                        + (record.meanDraftSeconds.map { String(format: ", draft %.4f s", $0) } ?? "")
                        + (record.meanVerifySeconds.map { String(format: ", verify %.4f s", $0) } ?? "")
                        + (record.meanVerifyExpertWaitSeconds.map {
                            String(format: ", expertWait %.4f s", $0)
                        } ?? "")
                        + (record.meanRollbackSeconds.map { String(format: ", rollback %.4f s", $0) } ?? "")
                        + (record.acceptedShare.map { String(format: ", accepted %.2f", $0) } ?? "")
                        + samSummary
                        + (options.nativeDecode
                            ? ", native \(record.nativeSteps) steps and \(record.nativeVerifyPasses) verify "
                                + "passes, \(record.nativeFallbackSteps) and \(record.nativeVerifyFallbackPasses) "
                                + "through MLX" : "")
                        + ubcSummary
                        + (armCompressed.map { ", compressed \($0) B" } ?? "")
                        + ", \(record.readsPerToken.total) B a token, thermal \(record.thermalState)"
                        + (identical.map { $0 ? ", identical to MTP off" : ", DIFFERENT: \(difference ?? "")" } ?? ""))
                if configuration.profilesDispatches { printProfiles(passProfiles, order: order) }
                printVerifyWalks(cycles, order: order)
            }
            passes.append((arms, turns, mtpMapped))
        }
        let arms = passes[0].arms
        var identicalAcrossMapping: Bool?
        if passes.count > 1 {
            let a = passes[0].turns
            let b = passes[1].turns
            identicalAcrossMapping =
                try a.count == b.count
                && zip(a, b).allSatisfy {
                    try $0.generatedTokenIDs == $1.generatedTokenIDs
                        && encoder.encode($0.steps) == encoder.encode($1.steps)
                }
            print(
                "Qwen4 MTP arms with the mapping \(mappings[1] ? "on" : "off"): "
                    + (identicalAcrossMapping == true
                        ? "identical to the arms with it \(mappings[0] ? "on" : "off")"
                        : "DIFFERENT from the arms with it \(mappings[0] ? "on" : "off")"))
        }
        let footprint = ProcessFootprint.current()
        let required = plan.requiredBytes + terms.bytes
        let record = Record(
            codeRevision: BuildInfo.gitRevision, prompt: prompt,
            thermalStateAtStart: thermalStateAtStart,
            containerPath: stated.containerDirectory.lastPathComponent,
            rung: stated.rung.rawValue, mode: configuration.mode.rawValue,
            activationDType: "\(options.activationDType)", promptTokens: stated.promptTokenIDs.count,
            planRequiredBytes: required, mtpTerms: terms,
            expertPoolSlots: model.experts.pool?.slots ?? 0,
            heldExpertsPerLayer: model.experts.heldExpertsPerLayer, headBytes: model.mtpHeadBytes,
            streamSchedule: "read-ahead \(model.streamSchedule.readAheadBytes) B, head windows of "
                + "\(model.streamSchedule.headWindowTiles) tiles",
            arms: arms, identical: !arms.contains { $0.identicalToOff == false },
            mapsCleanResidentTensors: mappings[0], mtpHeadMappedBytes: passes[0].mtpMapped,
            mtpHeadCensusMappedBytes: mtpCensusMapped,
            otherMappingArms: passes.count > 1 ? passes[1].arms : nil,
            otherMappingMTPHeadMappedBytes: passes.count > 1 ? passes[1].mtpMapped : nil,
            identicalAcrossMapping: identicalAcrossMapping,
            peakFootprintBytes: footprint?.peakFootprintBytes,
            peakWithinPlan: footprint.map { $0.peakFootprintBytes <= required },
            fileCacheEviction: eviction,
            compressedBytes: footprint?.compressedBytes,
            ubcVictimCache: model.experts.ubcVictimCacheStats)
        if let directory = stated.outputDirectory?.appendingPathComponent("mtp", isDirectory: true) {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let pretty = JSONEncoder()
            pretty.outputFormatting = [.prettyPrinted, .sortedKeys]
            try pretty.encode(record).write(
                to: directory.appendingPathComponent(
                    "qwen4-mtp-\(stated.rung.rawValue)-"
                        + (prompt.map { "\($0.name)-\($0.reasoningEffort)-" } ?? "")
                        + "\(stated.promptTokenIDs.count)p-"
                        + configuration.arms.map {
                            "\($0.depth)x\($0.tokens)" + ($0.gated ? "g" : "") + ($0.rows ? "r" : "")
                        }.joined(separator: "-")
                        + ".json"))
        }
        return record
    }
}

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
/// | `MINIRUN_QWEN4_MTP_ARMS` | arms in order, comma-separated, each `<depth>-<tokens>`: `0-64,3-64,3-64,0-64`; depth 0 is the decode loop |
/// | `MINIRUN_QWEN4_MTP_MODE` | `batched` (default) or `rows`: the verify pass's form |
///
/// The record lands in `<MINIRUN_QWEN4_OUT>/mtp/`.
enum Qwen4MTPArm {
    struct Configuration {
        var arms: [(depth: Int, tokens: Int)]
        var mode: Qwen4VerifyMode
        var maximumDepth: Int { arms.map(\.depth).max() ?? 0 }
    }

    static func load(
        _ environment: [String: String] = ProcessInfo.processInfo.environment, defaultTokens: Int
    ) throws -> Configuration? {
        guard let text = environment["MINIRUN_QWEN4_MTP_ARMS"], !text.isEmpty else { return nil }
        var arms = [(depth: Int, tokens: Int)]()
        for item in text.split(separator: ",") {
            let parts = item.split(separator: "-").map { Int($0) }
            guard parts.count == 2, let depth = parts[0], let tokens = parts[1], depth >= 0,
                depth <= 8, tokens >= 1
            else {
                throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_MTP_ARMS: '\(item)' is not <depth>-<tokens>")
            }
            arms.append((depth, tokens))
        }
        let modeName = environment["MINIRUN_QWEN4_MTP_MODE"] ?? "batched"
        guard let mode = Qwen4VerifyMode(rawValue: modeName) else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_MTP_MODE '\(modeName)'")
        }
        return Configuration(arms: arms, mode: mode)
    }

    struct Arm: Codable {
        let order: Int
        let depth: Int
        let tokens: Int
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
        let readsPerToken: Qwen4StatedRun.Reads
        let mlxPeakBytes: Int
        /// Ids and step scores equal to the MTP-off arm of the same length.
        let identicalToOff: Bool?
        let firstDifference: String?
        let mtp: Qwen4MTPTurn?
    }

    struct Record: Codable {
        let codeRevision: String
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
        let peakFootprintBytes: UInt64?
        let peakWithinPlan: Bool?
    }

    static func run(_ configuration: Configuration, stated: Qwen4StatedRun.Configuration) throws
        -> Record
    {
        let container = try Qwen4Container(directory: stated.containerDirectory)
        let plan = try Qwen4StatedRun.plan(for: stated, container: container)
        guard let residency = stated.rung.residency else {
            throw Qwen4ModelFixture.Failure("rung \(stated.rung.rawValue) is not one this runner takes")
        }
        let census = try Qwen4ByteCensus(manifest: container.manifest, config: container.config)
        let depth = Swift.max(1, configuration.maximumDepth)
        let terms = Qwen4MTPPlan.terms(depth: depth, plan: plan, census: census, config: container.config)
        var options = stated.options
        options.residency = residency
        options.heldExpertsPerLayer = plan.heldExpertsPerLayer
        options.streamSchedule = plan.streamSchedule
        options.loadsMTPHead = true
        options.verifyRows = depth + 1
        options.profile = .off
        options.recordsRouting = false
        if terms.expertPoolSlots > 0 { options.expertPoolSlots = terms.expertPoolSlots }
        MLX.GPU.set(cacheLimit: Int(stated.policy.mlxCacheBytes))
        MLX.Memory.clearCache()
        let model = try Qwen4Model(container: container, options: options)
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

        var arms = [Arm]()
        var offTurns = [Int: Qwen4Conversation.Turn]()
        for (order, arm) in configuration.arms.enumerated() {
            MLX.GPU.resetPeakMemory()
            let conversation = try Qwen4Conversation(
                model: model, passTokens: plan.passTokens, stopTokenIDs: stated.stopTokenIDs)
            conversation.mtpVerifyMode = configuration.mode
            let started = MonotonicClock.now()
            let turn = try conversation.respond(
                to: stated.promptTokenIDs, maxNewTokens: arm.tokens, stop: stated.freeStopRule,
                mtpDepth: arm.depth)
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
            let record = Arm(
                order: order, depth: arm.depth, tokens: arm.tokens,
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
                readsPerToken: turn.decodeReadsPerToken, mlxPeakBytes: MLX.GPU.peakMemory,
                identicalToOff: identical, firstDifference: difference, mtp: turn.mtp)
            arms.append(record)
            print(
                "Qwen4 MTP arm \(order) depth \(arm.depth) \(arm.tokens) tokens: "
                    + "\(turn.generatedTokenIDs.count) ids (\(turn.finishReason)), "
                    + String(format: "%.4f s a token mean, %.4f median", record.meanSecondsPerToken,
                        record.medianSecondsPerToken)
                    + (record.tokensPerPass.map { String(format: ", %.2f a pass", $0) } ?? "")
                    + (record.acceptedShare.map { String(format: ", accepted %.2f", $0) } ?? "")
                    + ", \(record.readsPerToken.total) B a token"
                    + (identical.map { $0 ? ", identical to MTP off" : ", DIFFERENT: \(difference ?? "")" } ?? ""))
        }
        let footprint = ProcessFootprint.current()
        let required = plan.requiredBytes + terms.bytes
        let record = Record(
            codeRevision: BuildInfo.gitRevision, containerPath: stated.containerDirectory.lastPathComponent,
            rung: stated.rung.rawValue, mode: configuration.mode.rawValue,
            activationDType: "\(options.activationDType)", promptTokens: stated.promptTokenIDs.count,
            planRequiredBytes: required, mtpTerms: terms,
            expertPoolSlots: model.experts.pool?.slots ?? 0,
            heldExpertsPerLayer: model.experts.heldExpertsPerLayer, headBytes: model.mtpHeadBytes,
            streamSchedule: "read-ahead \(model.streamSchedule.readAheadBytes) B, head windows of "
                + "\(model.streamSchedule.headWindowTiles) tiles",
            arms: arms, identical: !arms.contains { $0.identicalToOff == false },
            peakFootprintBytes: footprint?.peakFootprintBytes,
            peakWithinPlan: footprint.map { $0.peakFootprintBytes <= required })
        if let directory = stated.outputDirectory?.appendingPathComponent("mtp", isDirectory: true) {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let pretty = JSONEncoder()
            pretty.outputFormatting = [.prettyPrinted, .sortedKeys]
            try pretty.encode(record).write(
                to: directory.appendingPathComponent(
                    "qwen4-mtp-\(stated.rung.rawValue)-\(stated.promptTokenIDs.count)p-"
                        + configuration.arms.map { "\($0.depth)x\($0.tokens)" }.joined(separator: "-")
                        + ".json"))
        }
        return record
    }
}

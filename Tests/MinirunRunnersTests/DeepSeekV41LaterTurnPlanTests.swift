import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// A later turn's block in the memory plan (ADR 0023, amendment of
/// 2026-12-05): priced as a pass at a later position over the whole prompt's
/// context, with the same pass as the first block, and split into several
/// passes when the budget or the policy does not hold it in one.
final class DeepSeekV41LaterTurnPlanTests: XCTestCase {
    private typealias Budget = DeepSeekV41ProductMemoryBudget
    private static let halfTile: UInt64 = 6_266_880
    private static let pool: UInt64 = 20 * halfTile

    private static func publishedConfig() throws -> DeepSeekV41Config {
        let directory = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../Fixtures/deepseek-v41")
            .standardizedFileURL
        return try DeepSeekV41Config(
            inferenceJSON: try Data(
                contentsOf: directory.appendingPathComponent("inference-config.json")),
            huggingFaceJSON: try Data(
                contentsOf: directory.appendingPathComponent("config.json")))
    }

    private static func retainedHost(_ policy: Budget.Policy) -> UInt64 {
        policy.expertSpareEntryBuffers == 5 ? 73_850_880 : 48_783_360
    }

    private static func plan(
        _ policy: Budget.Policy, budget: UInt64, prompt: Int, firstBlock: Int,
        laterBlock: Int, newTokens: Int = 1, pass: Int? = nil
    ) throws -> DeepSeekV41ProductMemoryPlan {
        try Budget.plan(
            declaredBudgetBytes: budget, config: publishedConfig(),
            promptTokenCount: prompt, maximumNewTokens: newTokens,
            expertPoolBytes: pool, mlxCacheBytes: 0, expertTileStrideBytes: halfTile,
            retainedHostBytes: retainedHost(policy), policy: policy,
            firstBlockTokenCount: firstBlock, prefillPassTokens: pass,
            laterBlockTokenCount: laterBlock)
    }

    private static func passes(_ tokens: Int, _ pass: Int) -> Int {
        (tokens + pass - 1) / pass
    }

    /// The owner's second message on the phone: an 11-id first turn, a
    /// 20-id answer, then "and of germany?" as a later block of a dozen ids.
    /// At both floors the plan holds it in one pass, adds nothing beyond the
    /// envelope's pass, and requires exactly the floor, as the same
    /// conversation in the one-id shape does.
    func testASecondMessageIsOnePassAtBothFloors() throws {
        for policy in [Budget.macOSProductPolicy, Budget.iOSProductPolicy] {
            let firstBlock = 11
            let laterBlock = 12
            let prompt = firstBlock + 19 + laterBlock
            let newTokens = policy.floorNewTokens
            let block = try Self.plan(
                policy, budget: policy.minimumBudgetBytes, prompt: prompt,
                firstBlock: firstBlock, laterBlock: laterBlock, newTokens: newTokens)
            let oneID = try Self.plan(
                policy, budget: policy.minimumBudgetBytes, prompt: prompt,
                firstBlock: firstBlock, laterBlock: 0, newTokens: newTokens)
            print(
                "V4.1 \(policy.name) floor, a \(laterBlock)-id second message after "
                    + "\(prompt - laterBlock) positions: pass \(block.prefillPassTokens), "
                    + "beyond the envelope \(block.prefillPassTransientBytes) B, requires "
                    + "\(block.requiredBudgetBytes) B (one id a pass: \(oneID.requiredBudgetBytes) B)")
            XCTAssertTrue(block.isAdmitted, policy.name)
            XCTAssertTrue(block.accountsForDeclaredBudget, policy.name)
            XCTAssertGreaterThanOrEqual(block.prefillPassTokens, laterBlock, policy.name)
            XCTAssertEqual(block.prefillPassTransientBytes, 0, policy.name)
            XCTAssertEqual(block.requiredBudgetBytes, policy.minimumBudgetBytes, policy.name)
            XCTAssertEqual(block.requiredBudgetBytes, oneID.requiredBudgetBytes, policy.name)
            XCTAssertEqual(
                try Budget.laterBlockPassTransientBytes(
                    config: Self.publishedConfig(), passTokens: laterBlock,
                    blockTokens: laterBlock, contextTokens: prompt, policy: policy),
                0, policy.name)
        }
    }

    /// A long later turn at each floor: admitted, in the longest pass the
    /// floor and the policy hold, and in several when that is shorter than
    /// the turn. The iPhone policy never takes a pass past 512 ids.
    func testALongLaterTurnAtTheFloorsIsAdmittedAndSplitWhenItMustBe() throws {
        for (policy, firstBlock, answer, laterBlock) in [
            (Budget.macOSProductPolicy, 300, 100, 600),
            (Budget.iOSProductPolicy, 300, 100, 900),
        ] {
            let prompt = firstBlock + answer + laterBlock
            let plan = try Self.plan(
                policy, budget: policy.minimumBudgetBytes, prompt: prompt,
                firstBlock: firstBlock, laterBlock: laterBlock)
            let count = Self.passes(laterBlock, plan.prefillPassTokens)
            print(
                "V4.1 \(policy.name) floor, a \(laterBlock)-id later turn after "
                    + "\(firstBlock + answer) positions: \(count) pass(es) of at most "
                    + "\(plan.prefillPassTokens) ids, beyond the envelope "
                    + "\(plan.prefillPassTransientBytes) B, requires \(plan.requiredBudgetBytes) B")
            XCTAssertTrue(plan.isAdmitted, policy.name)
            XCTAssertTrue(plan.accountsForDeclaredBudget, policy.name)
            XCTAssertLessThanOrEqual(plan.prefillPassTokens, laterBlock, policy.name)
            if let cap = policy.maximumPassTokens {
                XCTAssertLessThanOrEqual(plan.prefillPassTokens, cap, policy.name)
            }
            if plan.prefillPassTokens < laterBlock {
                XCTAssertGreaterThanOrEqual(count, 2, policy.name)
                if plan.prefillPassTokens < (policy.maximumPassTokens ?? .max) {
                    let longer = try Self.plan(
                        policy, budget: policy.minimumBudgetBytes, prompt: prompt,
                        firstBlock: firstBlock, laterBlock: laterBlock,
                        pass: plan.prefillPassTokens + 1)
                    XCTAssertFalse(longer.isAdmitted, "\(policy.name): one id longer does not fit")
                }
            }
        }
        let iPhone = try Self.plan(
            Budget.iOSProductPolicy, budget: Budget.iOSProductPolicy.minimumBudgetBytes,
            prompt: 1_300, firstBlock: 300, laterBlock: 900)
        XCTAssertGreaterThanOrEqual(Self.passes(900, iPhone.prefillPassTokens), 2)
    }

    /// The pass a budget takes for a later block: the whole block when the
    /// budget holds it, shorter and admitted one byte below that, and the
    /// later block's term is what decides it when it is the larger one.
    func testALaterBlockIsSplitWhenTheBudgetDoesNotHoldItInOnePass() throws {
        let policy = Budget.macOSProductPolicy
        let firstBlock = 64
        let laterBlock = 4_096
        let prompt = 8_192
        let whole = try Self.plan(
            policy, budget: .max, prompt: prompt, firstBlock: firstBlock, laterBlock: laterBlock)
        XCTAssertEqual(whole.prefillPassTokens, laterBlock)
        XCTAssertGreaterThan(
            whole.prefillPassTransientBytes, 0,
            "a 4,096-id pass at 8,192 positions holds more than the envelope's 768")
        XCTAssertEqual(
            whole.prefillPassTransientBytes,
            try Budget.laterBlockPassTransientBytes(
                config: Self.publishedConfig(), passTokens: laterBlock, blockTokens: laterBlock,
                contextTokens: prompt, policy: policy))
        let fits = try Self.plan(
            policy, budget: whole.requiredBudgetBytes, prompt: prompt, firstBlock: firstBlock,
            laterBlock: laterBlock)
        XCTAssertEqual(fits.prefillPassTokens, laterBlock)
        XCTAssertTrue(fits.isAdmitted)
        let short = try Self.plan(
            policy, budget: whole.requiredBudgetBytes - 1, prompt: prompt,
            firstBlock: firstBlock, laterBlock: laterBlock)
        print(
            "V4.1 a 4,096-id later turn at 8,192 positions: one pass requires "
                + "\(whole.requiredBudgetBytes) B; one byte less takes passes of "
                + "\(short.prefillPassTokens) (\(Self.passes(laterBlock, short.prefillPassTokens)) passes)")
        XCTAssertTrue(short.isAdmitted)
        XCTAssertTrue(short.accountsForDeclaredBudget)
        XCTAssertLessThan(short.prefillPassTokens, laterBlock)
        XCTAssertGreaterThanOrEqual(Self.passes(laterBlock, short.prefillPassTokens), 2)

        // The same conversation in the one-id shape prices no later pass: its
        // ids are decode passes, priced by the state and context terms.
        let oneID = try Self.plan(
            policy, budget: .max, prompt: prompt, firstBlock: firstBlock, laterBlock: 0)
        XCTAssertEqual(oneID.prefillPassTokens, firstBlock)
        XCTAssertLessThan(oneID.requiredBudgetBytes, whole.requiredBudgetBytes)
    }

    /// The engine's pricing input: the longest block a replay could run,
    /// from the App's blocks, which bounds what a continued turn runs.
    func testTheEnginePricesTheLongestLaterBlock() {
        XCTAssertEqual(
            DeepSeekV41PromptSchedule.longestLaterBlock(
                promptTokens: 60, firstBlockTokens: 11, laterTurns: .block,
                laterTurnBlocks: [29..<41, 50..<60]),
            12)
        XCTAssertEqual(
            DeepSeekV41PromptSchedule.longestLaterBlock(
                promptTokens: 60, firstBlockTokens: 11, laterTurns: .oneIDPerPass,
                laterTurnBlocks: [29..<41, 50..<60]),
            0)
    }

    /// The App's blocks from a transcript: each later user turn from the id
    /// that closes the answer before it to the end of its generation prefix,
    /// consecutive user messages one turn.
    func testLaterTurnBlocksComeFromTheTranscript() {
        // Lengths of the encoding of the first n messages, as a V4.1 chat
        // encoding gives them: [user 11], [+answer 20 with its closing id],
        // [+user 12], [+answer 8], [+user 5], [+user 6, merged].
        let lengths = [0, 11, 31, 43, 51, 56, 62]
        let blocks = DeepSeekV41SessionOptions.laterTurnBlocks(
            isUser: [true, false, true, false, true, true]
        ) { lengths[$0] }
        XCTAssertEqual(blocks, [30..<43, 50..<62])
        XCTAssertEqual(
            DeepSeekV41SessionOptions.laterTurnBlocks(isUser: [true]) { lengths[$0] }, [])
        XCTAssertEqual(
            DeepSeekV41SessionOptions.laterTurnBlocks(isUser: []) { lengths[$0] }, [])
    }

    /// The session record names the shape that ran, the blocks it took and
    /// its passes.
    func testTheSessionRecordNamesTheShape() throws {
        let prompt = Array(100..<160)
        let schedule = try DeepSeekV41PromptSchedule.make(
            prompt: prompt, firstBlockTokens: 11, restored: (Array(prompt[..<29]), 11),
            laterTurns: .block, laterTurnBlocks: [30..<43, 50..<60])
        var record = DeepSeekV41SessionRecord()
        record.record(schedule, statedFirstTurn: true, passTokens: 8)
        XCTAssertEqual(record.path, .continued)
        XCTAssertEqual(record.laterTurns, .block)
        XCTAssertEqual(
            record.laterBlocks,
            [.init(start: 30, tokens: 13), .init(start: 50, tokens: 10)])
        // One single (29), two passes of 13, seven singles, two passes of 10.
        XCTAssertEqual(record.promptPasses, 1 + 2 + 7 + 2)

        let replay = try DeepSeekV41PromptSchedule.make(
            prompt: Array(prompt[..<43]), firstBlockTokens: 11, restored: nil)
        var canonical = DeepSeekV41SessionRecord()
        canonical.record(replay, statedFirstTurn: true, passTokens: 768)
        XCTAssertEqual(canonical.laterTurns, .oneIDPerPass)
        XCTAssertNil(canonical.laterBlocks)
        XCTAssertEqual(canonical.replayedPasses, 32)
        XCTAssertEqual(canonical.promptPasses, 33)
        let json = try JSONEncoder().encode(canonical)
        XCTAssertTrue(String(decoding: json, as: UTF8.self).contains("\"laterTurns\":\"one-id\""))
    }
}

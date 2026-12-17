import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// The context and the pass of a Qwen4 plan, computed from the device's own
/// ceiling and the rung up to the model's limit; the iOS and Mac policies for
/// any device size; and the refusal of a context that does not fit (design
/// sections 4 and 6).
final class Qwen4ContextPlanTests: XCTestCase {
    private static let macSizes: [UInt64] = [16 << 30, 32 << 30, 64 << 30, 128 << 30, 512 << 30]

    func testEachPolicyTakesItsCeilingFromTheDeviceAndFixesNoContext() {
        XCTAssertEqual(StatedDeviceCeiling.iPadMiniBytes, 11_600_000_000)
        XCTAssertEqual(StatedDeviceCeiling.iPhone8GBBytes, 5_800_000_000)
        XCTAssertEqual(
            StatedDeviceCeiling.statedCeiling(
                forProcessLimit: StatedDeviceCeiling.evidencedProcessLimitBytes),
            StatedDeviceCeiling.evidencedBudgetBytes)

        // The named policies are instances of the device rule, nothing more.
        XCTAssertEqual(Qwen4MemoryPolicy.iPadMini.deviceCeilingBytes, StatedDeviceCeiling.iPadMiniBytes)
        XCTAssertEqual(Qwen4MemoryPolicy.iPhone8GB.deviceCeilingBytes, StatedDeviceCeiling.iPhone8GBBytes)
        XCTAssertNil(Qwen4MemoryPolicy.mac.deviceCeilingBytes)
        XCTAssertEqual(
            Qwen4MemoryPolicy.mac.resolvedCeilingBytes, ProcessInfo.processInfo.physicalMemory)
        for policy in [Qwen4MemoryPolicy.iPhone8GB, .iPadMini, .mac] {
            XCTAssertNil(policy.maximumPositions, policy.name)
        }

        // Any iOS device: its own limit under the rule. A 16 GiB iPad's.
        let large = Qwen4MemoryPolicy.forIOS(processLimitBytes: 17_179_869_184)
        XCTAssertEqual(large.deviceCeilingBytes, 15_466_666_666)
        // The profile the system reports: what is available now, and the limit.
        XCTAssertEqual(
            Qwen4MemoryPolicy.forDevice(
                DeviceProfile(
                    platform: .iOS, processMemoryBudgetBytes: 17_150_000_000, hasMLXGPU: true,
                    hasIncreasedMemoryLimitEntitlement: true,
                    processLimitBytes: 17_179_869_184)),
            large)
        // An iPhone or iPad app on a Mac reports no limit and plans as a Mac.
        XCTAssertEqual(
            Qwen4MemoryPolicy.forDevice(
                DeviceProfile(
                    platform: .iOS, processMemoryBudgetBytes: 512 << 30, hasMLXGPU: true,
                    hasIncreasedMemoryLimitEntitlement: true)),
            Qwen4MemoryPolicy.forMac(memoryBytes: 512 << 30))
        XCTAssertEqual(
            Qwen4MemoryPolicy.current,
            StatedDeviceCeiling.runningProcessLimitBytes.map {
                Qwen4MemoryPolicy.forIOS(processLimitBytes: $0)
            } ?? .mac)
        // Any Mac: its memory, and nothing else differs between sizes.
        for size in Self.macSizes {
            let mac = Qwen4MemoryPolicy.forMac(memoryBytes: size)
            XCTAssertEqual(mac.resolvedCeilingBytes, size)
            XCTAssertEqual(
                Qwen4MemoryPolicy.forDevice(
                    DeviceProfile(
                        platform: .macOS, processMemoryBudgetBytes: size, hasMLXGPU: true,
                        hasIncreasedMemoryLimitEntitlement: false)),
                mac)
            var same = mac
            same.deviceCeilingBytes = nil
            XCTAssertEqual(same, Qwen4MemoryPolicy.mac)
        }

        // Every device takes the same execution terms but MLX's cache, no
        // pass of its own, and its own Metal buffer limit, read on it.
        for policy in [Qwen4MemoryPolicy.iPhone8GB, .iPadMini, .mac] {
            XCTAssertEqual(policy.transientExecutionBytes, Qwen4MemoryPolicy.unattributedBytes)
            XCTAssertNil(policy.statedPassTokens, policy.name)
            XCTAssertNil(policy.maximumBufferBytes, policy.name)
            XCTAssertEqual(
                policy.resolvedMaximumBufferBytes,
                GPUResidencyLimits.current().maximumBufferBytes ?? .max, policy.name)
        }
        XCTAssertEqual(Qwen4MemoryPolicy.iPadMini.mlxCacheBytes, Qwen4MemoryPolicy.iPhone8GB.mlxCacheBytes)

        // Stating a context changes nothing else.
        var expected = Qwen4MemoryPolicy.mac
        expected.maximumPositions = 400_000
        XCTAssertEqual(Qwen4MemoryPolicy.mac.withContext(400_000), expected)
    }

    private static let rungs: [Qwen4MemoryRung] = [
        .floor, .layerDense, .layerDenseAndHead, .everything,
    ]

    /// The derived pass transient is never below the first plans'
    /// provisional bound at the same pass.
    func testThePassTransientCoversTheProvisionalBound() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        for tokens in [16, 256, 512, 2_048] {
            for resident in [false, true] {
                let transient = Qwen4PassTransient(
                    config: config, tokens: tokens, context: tokens, activationBytes: 2,
                    expertsResident: resident)
                XCTAssertGreaterThanOrEqual(
                    transient.totalBytes,
                    Qwen4MemoryPolicy.provisionalTransientBytes(passTokens: tokens, config: config),
                    "\(tokens)")
            }
        }
    }

    /// The pass transient term by term at the released geometry, printed for
    /// the record (design section 6.3), and linear in the pass where the
    /// context does not move it.
    func testThePassTransientByTerm() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        for (tokens, context) in [(256, 256), (512, 512), (1_024, 1_024), (2_048, 2_048),
                                  (2_048, 3_018), (970, 3_018), (2_048, 32_768), (512, 32_768)] {
            let t = Qwen4PassTransient(
                config: config, tokens: tokens, context: context, activationBytes: 2,
                expertsResident: false)
            let terms = [
                ("streams", t.streamBytes), ("embedding", t.embeddingBytes), ("mixer", t.mixerBytes),
                ("update", t.updateBytes), ("gated deltanet", t.gatedDeltaNetBytes),
                ("qsa", t.sparseAttentionBytes), ("feed-forward", t.feedForwardBytes),
                ("ple", t.pleBytes), ("total", t.totalBytes),
            ].map { "\($0.0) \($0.1)" }.joined(separator: ", ")
            print("Qwen4 pass transient, T \(tokens), N \(context): \(terms)")
        }
        // The Gated DeltaNet half grows by the same bytes for each 512 tokens:
        // its chunk of states is a constant, not one state a position.
        let halves = [512, 1_024, 1_536].map {
            Qwen4PassTransient(
                config: config, tokens: $0, context: $0, activationBytes: 2,
                expertsResident: false
            ).gatedDeltaNetHalfBytes
        }
        XCTAssertEqual(halves[2] - halves[1], halves[1] - halves[0])
        XCTAssertLessThan(halves[1] - halves[0], 512 * 2_097_152 / 1)
    }

    /// The plans the stated run takes for the long gate prompt (3,018 ids,
    /// 16 new tokens: 3,033 positions) on a 32 GiB Mac, printed for the
    /// record: the whole prompt in one pass, and what it requires.
    func testTheLongPromptsPlans() throws {
        for layout in ["a", "b"] {
            let config = try Qwen4MemoryPlanTests.realConfig(layout)
            let census = Qwen4MemoryPlanTests.realCensus(layout)
            for rung in [Qwen4MemoryRung.floor, .layerDenseAndHead] {
                let plan = try Qwen4MemoryPlan.admitted(
                    rung: rung, census: census, config: config,
                    policy: Qwen4MemoryPolicy.forMac(memoryBytes: 32 << 30).withContext(3_033),
                    blockTokens: 3_018)
                XCTAssertEqual(plan.passTokens, 3_018)
                XCTAssertEqual(plan.blockTokens, 3_018)
                XCTAssertEqual(plan.passLimit, .block)
                let t = plan.passTransient
                print(
                    "Qwen4 long prompt \(layout.uppercased()) \(rung.rawValue): pass \(plan.passTokens), "
                        + "required \(plan.requiredBytes) B, derived \(plan.derivedBytes) B, pass "
                        + "transient \(t.totalBytes) B (streams \(t.streamBytes), largest part "
                        + "\(t.totalBytes - t.streamBytes)), pinned \(plan.pinnedBytes) B")
            }
        }
    }

    /// The plan's cache terms follow the pass and the context it priced.
    func testThePlanPricesTheAppendAndTheOperandsAtItsPassAndContext() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let census = Qwen4MemoryPlanTests.realCensus("a")
        let g = Qwen4SparseAttentionGeometry.published(
            normConvention: .offsetOne, tieRule: .higherGroupIndex)
        for policy in [
            Qwen4MemoryPolicy.iPhone8GB.withContext(8_192), .iPadMini.withContext(32_768),
            .forMac(memoryBytes: 32 << 30).withContext(32_768),
        ] {
            let plan = Qwen4MemoryPlan.plan(
                rung: .floor, census: census, config: config, policy: policy)
            let n = plan.contextPositions
            XCTAssertEqual(
                plan.attentionAppendBytes,
                UInt64(
                    Qwen4SparseAttentionCache.appendTransientBytes(
                        geometry: g, positions: plan.passTokens, rollbackWindow: 0, elementBytes: 2)))
            XCTAssertEqual(
                plan.attentionOperandBytes,
                UInt64(
                    Qwen4SparseAttention.prefillOperandBytes(
                        geometry: g, length: n, tokens: plan.passTokens, elementBytes: 2)))
            XCTAssertEqual(
                plan.attentionCacheBytes,
                UInt64(10 * Qwen4SparseAttentionCache.bytes(
                    geometry: g, length: n, rollbackWindow: 0, elementBytes: 2)))
            XCTAssertEqual(
                plan.passTransient,
                Qwen4PassTransient(
                    config: config, tokens: plan.passTokens, context: n, activationBytes: 2,
                    expertsResident: false))
            XCTAssertLessThanOrEqual(plan.requiredBytes, policy.resolvedCeilingBytes)
        }
    }

    /// The devices of the record: iPhones and iPads by process limit (6 GiB
    /// is the 8 GB iPhone, 12 GiB the iPad mini) and Macs by memory. None is
    /// the running device, so none has a Metal buffer limit known here: the
    /// tables leave it unbounded and print each pass's largest array beside
    /// it (``testTheRunningDevicesBufferBoundsThePass`` holds this Mac's).
    private static var recordDevices: [(String, Qwen4MemoryPolicy)] {
        var devices = [6, 8, 12, 16].map {
            ("iOS \($0) GiB", Qwen4MemoryPolicy.forIOS(processLimitBytes: UInt64($0) << 30))
        }
        devices += macSizes.map { ("Mac \($0 >> 30) GiB", Qwen4MemoryPolicy.forMac(memoryBytes: $0)) }
        return devices.map { name, policy in
            var unbounded = policy
            unbounded.maximumBufferBytes = .max
            return (name, unbounded)
        }
    }

    /// One conversation's plan: the context it needs and the longest block
    /// it prefills (``Qwen4StatedRun/Configuration``'s figures).
    private struct Conversation {
        let name: String
        let configuration: Qwen4StatedRun.Configuration
        var positions: Int { configuration.conversationPositions }
        var block: Int { configuration.longestBlockTokens }

        /// The long gate prompt, 3,018 ids, and a reply of 16.
        static let longPrompt = Conversation(
            name: "3,018-id prompt", configuration: .init(
                containerDirectory: URL(fileURLWithPath: "/"),
                promptTokenIDs: Array(repeating: 1, count: 3_018), newTokens: 16))
        /// A later turn of 200 ids after that prompt and its 16-token answer,
        /// with a reply of 16.
        static let laterTurn = Conversation(
            name: "200-id turn", configuration: .init(
                containerDirectory: URL(fileURLWithPath: "/"),
                promptTokenIDs: Array(repeating: 1, count: 3_018), newTokens: 16,
                followingTurns: [.init(inputTokenIDs: Array(repeating: 1, count: 200), newTokens: 16)]))
    }

    /// The pass is what the context leaves, up to the block, on every device
    /// and rung; the capacity question prices its stated pass. Each answer
    /// fits and one more token does not, unless the block stops it. Printed
    /// for the record (design section 17).
    func testThePassTakesWhatTheContextLeavesUpToTheBlock() throws {
        XCTAssertEqual(Conversation.longPrompt.positions, 3_033)
        XCTAssertEqual(Conversation.longPrompt.block, 3_018)
        // The first answer's last id, a closing id, 200 ids and 16 generated,
        // less the last generated.
        XCTAssertEqual(Conversation.laterTurn.positions, 3_033 + 1 + 1 + 200 + 16 - 1)
        XCTAssertEqual(Conversation.laterTurn.block, 3_018)
        for layout in ["a", "b"] {
            let config = try Qwen4MemoryPlanTests.realConfig(layout)
            let census = Qwen4MemoryPlanTests.realCensus(layout)
            for (device, policy) in Self.recordDevices {
                let ceiling = policy.resolvedCeilingBytes
                for rung in Self.rungs {
                    let label = "\(layout.uppercased()) \(device) \(rung.rawValue)"
                    func required(_ positions: Int, _ pass: Int) -> UInt64 {
                        Qwen4MemoryPlan.priced(
                            rung: rung, census: census, config: config,
                            policy: policy.withContext(positions), passTokens: pass,
                            expertPoolSlots: nil, mtp: false
                        ).requiredBytes
                    }
                    // The capacity: no context stated.
                    let capacity = Qwen4MemoryPlan.plan(
                        rung: rung, census: census, config: config, policy: policy)
                    let statedPass = Qwen4MemoryPlan.capacityPassTokens(rung: rung)
                    let atStatedPass = Qwen4MemoryPlan.largestContext(
                        rung: rung, census: census, config: config, policy: policy)
                    if let atStatedPass {
                        XCTAssertEqual(capacity.contextPositions, atStatedPass, label)
                        XCTAssertGreaterThanOrEqual(capacity.passTokens, statedPass, label)
                        XCTAssertLessThanOrEqual(required(atStatedPass, statedPass), ceiling, label)
                        if atStatedPass < config.maximumPositionCount {
                            XCTAssertGreaterThan(required(atStatedPass + 1, statedPass), ceiling, label)
                        }
                    }
                    let fits = capacity.requiredBytes <= ceiling
                    print(
                        "Qwen4 pass, \(label), capacity: context \(capacity.contextPositions), pass "
                            + "\(capacity.passTokens) (\(capacity.passLimit.rawValue)), required "
                            + "\(capacity.requiredBytes) B, fits \(fits)")

                    // A conversation: its context, its block.
                    for conversation in [Conversation.longPrompt, .laterTurn] {
                        let plan = Qwen4MemoryPlan.plan(
                            rung: rung, census: census, config: config,
                            policy: policy.withContext(conversation.positions),
                            blockTokens: conversation.block)
                        let what = "\(label), \(conversation.name)"
                        XCTAssertEqual(plan.contextPositions, conversation.positions, what)
                        XCTAssertLessThanOrEqual(plan.passTokens, conversation.block, what)
                        if plan.requiredBytes <= ceiling {
                            switch plan.passLimit {
                            case .block: XCTAssertEqual(plan.passTokens, conversation.block, what)
                            case .budget:
                                XCTAssertGreaterThan(
                                    required(conversation.positions, plan.passTokens + 1), ceiling,
                                    what)
                            default: XCTFail("\(what): \(plan.passLimit)")
                            }
                        } else {
                            XCTAssertEqual(plan.passLimit, Qwen4PassLimit.nothingFits, what)
                            XCTAssertEqual(plan.passTokens, Qwen4MemoryPlan.minimumPassTokens, what)
                        }
                        let first = plan.passes(forBlockOf: 3_018)
                        let later = plan.passes(forBlockOf: 201) + 1
                        print(
                            "Qwen4 pass, \(what): context \(plan.contextPositions), pass "
                                + "\(plan.passTokens) (\(plan.passLimit.rawValue)), passes for "
                                + "3,018 ids \(first), for the 200-id turn \(later), largest array "
                                + "\(plan.passTransient.largestArrayBytes) B, required "
                                + "\(plan.requiredBytes) B, fits \(plan.requiredBytes <= ceiling)")
                    }
                }
            }
        }
        // No device is held to a pass of its own: a 512 GiB Mac at the
        // model's whole context takes passes far longer than 2,048 tokens
        // at every streaming rung, and the every-expert rung's capacity is
        // the model's limit.
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let census = Qwen4MemoryPlanTests.realCensus("a")
        var big = Qwen4MemoryPolicy.forMac(memoryBytes: 512 << 30)
        big.maximumBufferBytes = .max
        for rung in Self.rungs {
            let plan = Qwen4MemoryPlan.plan(rung: rung, census: census, config: config, policy: big)
            XCTAssertEqual(plan.contextPositions, 1_048_576, rung.rawValue)
            XCTAssertEqual(plan.passLimit, .budget, rung.rawValue)
            XCTAssertGreaterThan(plan.passTokens, Qwen4MemoryPlan.referencePrefillStepTokens, rung.rawValue)
        }
    }

    /// The capacity question's stated pass: the publisher's prefill step
    /// where a pass reads routed experts from storage, the shortest where
    /// every expert is resident.
    func testTheCapacityPassIsStatedPerRung() {
        XCTAssertEqual(Qwen4MemoryPlan.referencePrefillStepTokens, 2_048)
        XCTAssertEqual(Qwen4MemoryPlan.minimumPassTokens, Qwen4GatedDeltaNet.evaluationChunk)
        for rung in [Qwen4MemoryRung.floor, .layerDense, .layerDenseAndHead, .mtpDense] {
            XCTAssertEqual(Qwen4MemoryPlan.capacityPassTokens(rung: rung), 2_048, rung.rawValue)
        }
        XCTAssertEqual(Qwen4MemoryPlan.capacityPassTokens(rung: .everything), 16)
    }

    /// The largest array a pass allocates, at the released geometry: a
    /// token's routed outputs weighted in float32 (`k x D x 4` = 65,536 B a
    /// token), while QSA's chunked indexer and union-gathered K/V tiles keep
    /// every context-dependent array bounded to O(1) even at 1M positions
    /// (8.39 MB for one 16,384-group float32 key chunk at `tokens = 1`, down
    /// from 2.15 GB before chunked QSA prefill).
    func testThePassesLargestArray() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        func largest(_ tokens: Int, _ context: Int) -> UInt64 {
            Qwen4PassTransient(
                config: config, tokens: tokens, context: context, activationBytes: 2,
                expertsResident: false
            ).largestArrayBytes
        }
        // 8 x 2,048 x 4 B a token.
        XCTAssertEqual(largest(2_048, 2_048), 2_048 * 65_536)
        XCTAssertEqual(largest(3_018, 3_033), 3_018 * 65_536)
        // With chunked indexer scoring (16 MiB dot-product tile cap), routed
        // outputs stay larger than QSA's arrays at 32,768 positions.
        XCTAssertEqual(largest(2_048, 32_768), 2_048 * 65_536)
        // At 1M positions with `tokens = 1`, the largest array is one chunk of
        // float32 group keys (16,384 x 128 x 4 B = 8,388,608 B), not 1M keys.
        XCTAssertEqual(largest(1, 1_048_576), 16_384 * 128 * 4)
    }

    /// The running device's Metal buffer limit bounds the pass where the
    /// budget would allow a longer one, and a pass whose shortest form
    /// allocates more than one buffer is refused by name.
    func testTheRunningDevicesBufferBoundsThePass() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let census = Qwen4MemoryPlanTests.realCensus("a")
        var policy = Qwen4MemoryPolicy.forMac(memoryBytes: 512 << 30).withContext(1_048_576)
        let unbounded = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: census, config: config,
            policy: { var p = policy; p.maximumBufferBytes = .max; return p }())
        // A buffer of half the unbounded pass's largest array.
        let buffer = unbounded.passTransient.largestArrayBytes / 2
        policy.maximumBufferBytes = buffer
        let bounded = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: census, config: config, policy: policy)
        XCTAssertEqual(bounded.passLimit, .buffer)
        XCTAssertEqual(bounded.maximumBufferBytes, buffer)
        XCTAssertLessThanOrEqual(bounded.passTransient.largestArrayBytes, buffer)
        XCTAssertGreaterThan(
            Qwen4PassTransient(
                config: config, tokens: bounded.passTokens + 1, context: 1_048_576,
                activationBytes: 2, expertsResident: false
            ).largestArrayBytes, buffer)
        XCTAssertLessThan(bounded.passTokens, unbounded.passTokens)

        policy.maximumBufferBytes = 1 << 20
        XCTAssertThrowsError(
            try Qwen4MemoryPlan.admitted(
                rung: .layerDenseAndHead, census: census, config: config, policy: policy)
        ) { error in
            guard case .arrayExceedsBuffer(_, let positions, let pass, let array, let limit, _)? =
                error as? Qwen4MemoryPlanError
            else { return XCTFail("\(error)") }
            XCTAssertEqual(positions, 1_048_576)
            XCTAssertEqual(pass, Qwen4MemoryPlan.minimumPassTokens)
            XCTAssertEqual(limit, 1 << 20)
            XCTAssertGreaterThan(array, limit)
            XCTAssertTrue("\(error)".contains("one Metal buffer"), "\(error)")
        }

        // This Mac's own limit, as Metal reports it, printed for the record.
        let running = Qwen4MemoryPolicy.mac
        print(
            "Qwen4 pass: this device's Metal buffer limit \(running.resolvedMaximumBufferBytes) B")
        XCTAssertEqual(
            running.resolvedMaximumBufferBytes,
            GPUResidencyLimits.current().maximumBufferBytes ?? .max)
    }

    /// A budget too small for the shortest pass at a stated context is
    /// refused; at exactly that pass's plan it is admitted with that pass.
    func testABudgetTooSmallForTheShortestPassIsRefused() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let census = Qwen4MemoryPlanTests.realCensus("a")
        let policy = Qwen4MemoryPolicy.forMac(memoryBytes: 32 << 30).withContext(3_033)
        let shortest = Qwen4MemoryPlan.priced(
            rung: .layerDenseAndHead, census: census, config: config, policy: policy,
            passTokens: Qwen4MemoryPlan.minimumPassTokens, expertPoolSlots: nil, mtp: false
        ).requiredBytes
        let admitted = try Qwen4MemoryPlan.admitted(
            rung: .layerDenseAndHead, census: census, config: config, policy: policy,
            budgetBytes: shortest, blockTokens: 3_018)
        XCTAssertEqual(admitted.passTokens, Qwen4MemoryPlan.minimumPassTokens)
        XCTAssertEqual(admitted.passLimit, .budget)
        XCTAssertThrowsError(
            try Qwen4MemoryPlan.admitted(
                rung: .layerDenseAndHead, census: census, config: config, policy: policy,
                budgetBytes: shortest - 1, blockTokens: 3_018)
        ) { error in
            guard case .contextDoesNotFit(_, let positions, let required, let budget, _)? =
                error as? Qwen4MemoryPlanError
            else { return XCTFail("\(error)") }
            XCTAssertEqual(positions, 3_033)
            XCTAssertEqual(required, shortest)
            XCTAssertEqual(budget, shortest - 1)
        }
        // A block shorter than the shortest pass is priced at the block.
        let short = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: census, config: config, policy: policy,
            blockTokens: 5)
        XCTAssertEqual(short.passTokens, 5)
        XCTAssertEqual(short.passLimit, .block)
    }

    /// A context the budget cannot hold is refused, by name, with its excess
    /// and the longest context that would fit.
    func testAContextThatDoesNotFitIsRefusedWithItsExcess() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let census = Qwen4MemoryPlanTests.realCensus("a")
        // A stated context is admitted down to the shortest pass, so the
        // longest one admitted is the longest at that pass.
        let longest = try XCTUnwrap(
            Qwen4MemoryPlan.largestContext(
                rung: .layerDenseAndHead, census: census, config: config, policy: .iPhone8GB,
                passTokens: Qwen4MemoryPlan.minimumPassTokens))
        let policy = Qwen4MemoryPolicy.iPhone8GB.withContext(longest + 1)
        let required = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: census, config: config, policy: policy
        ).requiredBytes
        XCTAssertGreaterThan(required, 5_800_000_000)
        XCTAssertThrowsError(
            try Qwen4MemoryPlan.admitted(
                rung: .layerDenseAndHead, census: census, config: config, policy: policy)
        ) { error in
            guard let refusal = error as? Qwen4MemoryPlanError else {
                return XCTFail("\(error)")
            }
            XCTAssertEqual(
                refusal,
                .contextDoesNotFit(
                    rung: .layerDenseAndHead, positions: longest + 1, requiredBytes: required,
                    budgetBytes: 5_800_000_000, largestFittingPositions: longest))
            XCTAssertEqual(refusal.excessBytes, required - 5_800_000_000)
            let text = "\(refusal)"
            XCTAssertTrue(text.contains("\(required - 5_800_000_000) B more than the budget"), text)
            XCTAssertTrue(text.contains("\(longest) positions"), text)
        }

        // Every routed expert does not fit an iPhone at any context.
        XCTAssertThrowsError(
            try Qwen4MemoryPlan.admitted(
                rung: .everything, census: census, config: config, policy: .iPhone8GB)
        ) { error in
            guard let refusal = error as? Qwen4MemoryPlanError,
                case .contextDoesNotFit(_, _, _, _, let largest) = refusal
            else { return XCTFail("\(error)") }
            XCTAssertNil(largest)
        }

        // With no context stated the plan takes the longest that fits with
        // the capacity question's pass, which is shorter; a stated budget
        // replaces the ceiling; a 32 GiB Mac cannot hold the model's whole
        // context with every expert, a 64 GiB one can.
        let computed = try Qwen4MemoryPlan.admitted(
            rung: .layerDenseAndHead, census: census, config: config, policy: .iPhone8GB)
        XCTAssertEqual(
            computed.contextPositions,
            Qwen4MemoryPlan.largestContext(
                rung: .layerDenseAndHead, census: census, config: config, policy: .iPhone8GB))
        XCTAssertLessThan(computed.contextPositions, longest)
        XCTAssertGreaterThanOrEqual(computed.passTokens, Qwen4MemoryPlan.referencePrefillStepTokens)
        XCTAssertLessThanOrEqual(computed.requiredBytes, 5_800_000_000)
        XCTAssertThrowsError(
            try Qwen4MemoryPlan.admitted(
                rung: .floor, census: census, config: config, policy: .iPadMini,
                budgetBytes: 700_000_000))
        XCTAssertNoThrow(
            try Qwen4MemoryPlan.admitted(
                rung: .everything, census: census, config: config,
                policy: .forMac(memoryBytes: 64 << 30).withContext(1_048_576)))
        XCTAssertThrowsError(
            try Qwen4MemoryPlan.admitted(
                rung: .everything, census: census, config: config,
                policy: .forMac(memoryBytes: 32 << 30).withContext(1_048_576)))
    }
}

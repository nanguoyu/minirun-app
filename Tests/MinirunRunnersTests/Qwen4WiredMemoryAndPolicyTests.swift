import Foundation
import MLX
import MinirunKit
import ModelAdapters
import StorageCore
import XCTest

@testable import MinirunRunners

/// Route 2A runner policy, wired-memory limit clamping/lifecycle, and stated-run
/// configuration/recording tests.
final class Qwen4WiredMemoryAndPolicyTests: XCTestCase {
    private static var scratch: URL?
    private static var containerA: URL?

    override class func setUp() {
        super.setUp()
        do {
            let root = try Qwen4ModelFixture.makeScratch("wired-policy")
            scratch = root
            containerA = try Qwen4ModelFixture.unpack("a", into: root)
        } catch {
            XCTFail("the fixture did not unpack: \(error)")
        }
    }

    override class func tearDown() {
        Qwen4ModelFixture.removeScratch(scratch)
        scratch = nil
        containerA = nil
        super.tearDown()
    }

    func testMemoryPolicyExpertsBypassFileCacheDefaults() {
        let ios = Qwen4MemoryPolicy.forIOS(processLimitBytes: 6_442_450_944)
        XCTAssertEqual(ios.expertsBypassFileCache, true)
        XCTAssertTrue(ios.resolvedExpertsBypassFileCache)
        XCTAssertTrue(ios.resolvedExpertsUseUBCVictimCache)
        XCTAssertTrue(Qwen4MemoryPolicy.iPhone8GB.resolvedExpertsBypassFileCache)
        XCTAssertTrue(Qwen4MemoryPolicy.iPhone8GB.resolvedExpertsUseUBCVictimCache)
        XCTAssertTrue(Qwen4MemoryPolicy.iPadMini.resolvedExpertsBypassFileCache)
        XCTAssertTrue(Qwen4MemoryPolicy.iPadMini.resolvedExpertsUseUBCVictimCache)

        let mac = Qwen4MemoryPolicy.forMac(memoryBytes: 64 << 30)
        XCTAssertEqual(mac.expertsBypassFileCache, false)
        XCTAssertFalse(mac.resolvedExpertsBypassFileCache)
        XCTAssertFalse(mac.resolvedExpertsUseUBCVictimCache)
        XCTAssertFalse(Qwen4MemoryPolicy.mac.resolvedExpertsBypassFileCache)
        XCTAssertFalse(Qwen4MemoryPolicy.mac.resolvedExpertsUseUBCVictimCache)
    }

    func testWiredMemoryLimitSizingAndClamping() {
        let ceiling: UInt64 = 4_000_000_000
        let pinned: UInt64 = 1_800_000_000
        let held: UInt64 = 1_500_000_000
        let cache: UInt64 = 256_000_000

        // Default (optIn: false): returns 0 for both held-expert and streaming
        // runs so transient per-pass buffers do not trigger MTLResidencySet.commit()
        // churn on iOS or macOS while mlock + F_NOCACHE + clean mmap keep
        // decode compressed memory near zero.
        XCTAssertEqual(
            Qwen4WiredMemory.recommendedLimitBytes(
                pinnedBytes: pinned, heldExpertBytes: held, mlxCacheBytes: cache,
                holdsRoutedExperts: true, residencyCeilingBytes: ceiling, budgetBytes: nil,
                isGPU: true),
            0)

        // Streaming: returns 0 even when opted in.
        XCTAssertEqual(
            Qwen4WiredMemory.recommendedLimitBytes(
                pinnedBytes: pinned, heldExpertBytes: held, mlxCacheBytes: cache,
                holdsRoutedExperts: false, residencyCeilingBytes: ceiling, budgetBytes: nil,
                isGPU: true, optIn: true),
            0)

        // Explicit opt-in with held experts: covers pinned + held + MLX cache.
        XCTAssertEqual(
            Qwen4WiredMemory.recommendedLimitBytes(
                pinnedBytes: pinned, heldExpertBytes: held, mlxCacheBytes: cache,
                holdsRoutedExperts: true, residencyCeilingBytes: ceiling, budgetBytes: nil,
                isGPU: true, optIn: true),
            pinned + held + cache)

        // Clamped to residency ceiling.
        XCTAssertEqual(
            Qwen4WiredMemory.recommendedLimitBytes(
                pinnedBytes: pinned, heldExpertBytes: held, mlxCacheBytes: cache,
                holdsRoutedExperts: true, residencyCeilingBytes: 2_500_000_000, budgetBytes: nil,
                isGPU: true, optIn: true),
            2_500_000_000)

        // Clamped to budgetBytes when tighter than ceiling.
        XCTAssertEqual(
            Qwen4WiredMemory.recommendedLimitBytes(
                pinnedBytes: pinned, heldExpertBytes: held, mlxCacheBytes: cache,
                holdsRoutedExperts: true, residencyCeilingBytes: ceiling,
                budgetBytes: 2_000_000_000, isGPU: true, optIn: true),
            2_000_000_000)

        // Zero when non-GPU, zero ceiling, nil ceiling, or floor rung (0 pinned, streaming).
        XCTAssertEqual(
            Qwen4WiredMemory.recommendedLimitBytes(
                pinnedBytes: pinned, heldExpertBytes: held, mlxCacheBytes: cache,
                holdsRoutedExperts: true, residencyCeilingBytes: ceiling, isGPU: false,
                optIn: true),
            0)
        XCTAssertEqual(
            Qwen4WiredMemory.recommendedLimitBytes(
                pinnedBytes: pinned, heldExpertBytes: held, mlxCacheBytes: cache,
                holdsRoutedExperts: true, residencyCeilingBytes: 0, isGPU: true, optIn: true),
            0)
        XCTAssertEqual(
            Qwen4WiredMemory.recommendedLimitBytes(
                pinnedBytes: pinned, heldExpertBytes: held, mlxCacheBytes: cache,
                holdsRoutedExperts: true, residencyCeilingBytes: nil, isGPU: true, optIn: true),
            0)
        XCTAssertEqual(
            Qwen4WiredMemory.recommendedLimitBytes(
                pinnedBytes: 0, heldExpertBytes: 0, mlxCacheBytes: cache,
                holdsRoutedExperts: false, residencyCeilingBytes: ceiling, isGPU: true,
                optIn: true),
            0)

        // Overflow-safe sum clamps cleanly to ceiling.
        XCTAssertEqual(
            Qwen4WiredMemory.recommendedLimitBytes(
                pinnedBytes: UInt64.max - 10, heldExpertBytes: 1_000, mlxCacheBytes: 1_000,
                holdsRoutedExperts: true, residencyCeilingBytes: ceiling, isGPU: true,
                optIn: true),
            ceiling)

        // Explicit byte clamping.
        XCTAssertEqual(
            Qwen4WiredMemory.clampedLimitBytes(
                requestedBytes: 10_000_000_000, residencyCeilingBytes: ceiling,
                budgetBytes: 3_000_000_000, isGPU: true),
            3_000_000_000)
        XCTAssertEqual(
            Qwen4WiredMemory.clampedLimitBytes(
                requestedBytes: 1_000_000, residencyCeilingBytes: ceiling, isGPU: false),
            0)
    }

    func testWiredMemoryLeaseAcquireAndRelease() {
        XCTAssertNil(Qwen4WiredMemoryLease.acquire(bytes: 0))
        #if DEBUG
            let manager = WiredMemoryManager.makeForTesting()
            let lease = Qwen4WiredMemoryLease.acquire(bytes: 16 << 20, manager: manager)
            XCTAssertNotNil(lease)
            XCTAssertEqual(lease?.requestedBytes, 16 << 20)
            // Idempotent release.
            lease?.release()
            lease?.release()
        #endif
    }

    func testStatedRunConfigurationParsesRoute2AEnvironmentVariables() throws {
        let base: [String: String] = [
            "MINIRUN_QWEN4_ARTIFACT": "/tmp/qwen4",
            "MINIRUN_QWEN4_PROMPT_IDS": "1,2,3",
        ]

        // Mac default: expert nocache off, UBC victim cache off, mmap on, wired disabled.
        let macDefault = try XCTUnwrap(Qwen4StatedRun.Configuration.load(environment: base))
        XCTAssertFalse(macDefault.options.expertsBypassFileCache)
        XCTAssertFalse(macDefault.options.expertsUseUBCVictimCache)
        XCTAssertTrue(macDefault.options.mapsCleanResidentTensors)
        XCTAssertEqual(macDefault.wiredLimit, .disabled)

        // iPhone policy default: expert nocache on, UBC victim cache on, wired disabled.
        var iosEnv = base
        iosEnv["MINIRUN_QWEN4_POLICY"] = "iphone"
        let iosDefault = try XCTUnwrap(Qwen4StatedRun.Configuration.load(environment: iosEnv))
        XCTAssertTrue(iosDefault.options.expertsBypassFileCache)
        XCTAssertTrue(iosDefault.options.expertsUseUBCVictimCache)
        XCTAssertEqual(iosDefault.wiredLimit, .disabled)

        // Explicit opt-out of UBC victim cache while keeping F_NOCACHE on.
        var ubcOffEnv = iosEnv
        ubcOffEnv["MINIRUN_QWEN4_UBC_VICTIM_CACHE"] = "0"
        let ubcOff = try XCTUnwrap(Qwen4StatedRun.Configuration.load(environment: ubcOffEnv))
        XCTAssertTrue(ubcOff.options.expertsBypassFileCache)
        XCTAssertFalse(ubcOff.options.expertsUseUBCVictimCache)

        // Explicit opt-in with MINIRUN_QWEN4_EXPERT_NOCACHE=1 on Mac policy.
        var ubcOnEnv = base
        ubcOnEnv["MINIRUN_QWEN4_EXPERT_NOCACHE"] = "1"
        ubcOnEnv["MINIRUN_QWEN4_UBC_VICTIM_CACHE"] = "1"
        let ubcOn = try XCTUnwrap(Qwen4StatedRun.Configuration.load(environment: ubcOnEnv))
        XCTAssertTrue(ubcOn.options.expertsBypassFileCache)
        XCTAssertTrue(ubcOn.options.expertsUseUBCVictimCache)

        // Explicit opt-in to automatic wired limit.
        var optInEnv = iosEnv
        optInEnv["MINIRUN_QWEN4_WIRED_LIMIT"] = "1"
        let optIn = try XCTUnwrap(Qwen4StatedRun.Configuration.load(environment: optInEnv))
        XCTAssertEqual(optIn.wiredLimit, .automatic)

        // Explicit overrides.
        var overrideEnv = iosEnv
        overrideEnv["MINIRUN_QWEN4_EXPERT_NOCACHE"] = "0"
        overrideEnv["MINIRUN_QWEN4_MMAP_RESIDENT"] = "0"
        overrideEnv["MINIRUN_QWEN4_WIRED_LIMIT"] = "0"
        let disabled = try XCTUnwrap(Qwen4StatedRun.Configuration.load(environment: overrideEnv))
        XCTAssertFalse(disabled.options.expertsBypassFileCache)
        XCTAssertFalse(disabled.options.mapsCleanResidentTensors)
        XCTAssertEqual(disabled.wiredLimit, .disabled)

        var bytesEnv = base
        bytesEnv["MINIRUN_QWEN4_EXPERT_NOCACHE"] = "1"
        bytesEnv["MINIRUN_QWEN4_WIRED_LIMIT"] = "67108864"
        let custom = try XCTUnwrap(Qwen4StatedRun.Configuration.load(environment: bytesEnv))
        XCTAssertTrue(custom.options.expertsBypassFileCache)
        XCTAssertEqual(custom.wiredLimit, .bytes(67_108_864))

        // Invalid values rejected.
        for (key, value) in [
            ("MINIRUN_QWEN4_EXPERT_NOCACHE", "yes"),
            ("MINIRUN_QWEN4_UBC_VICTIM_CACHE", "on"),
            ("MINIRUN_QWEN4_MMAP_RESIDENT", "2"),
            ("MINIRUN_QWEN4_WIRED_LIMIT", "abc"),
        ] {
            var bad = base
            bad[key] = value
            XCTAssertThrowsError(try Qwen4StatedRun.Configuration.load(environment: bad), key)
        }
    }

    func testStatedRunRecordsStorageAndVMFieldsAndMatchesReference() throws {
        let dir = try XCTUnwrap(Self.containerA)
        let reference = try Qwen4ModelFixture.reference("a")
        var options = Qwen4ModelOptions()
        options.activationDType = .float32
        options.rowDequantization = .float32
        options.expertsBypassFileCache = true
        options.mapsCleanResidentTensors = true
        let policy = Qwen4MemoryPolicy(
            name: "fixture", transientExecutionBytes: 1, mlxCacheBytes: 64 << 20,
            maximumPositions: 64, statedPassTokens: 16, rollbackWindow: 0)

        var wiredConfig = Qwen4StatedRun.Configuration(
            containerDirectory: dir, promptTokenIDs: reference.prompt,
            newTokens: reference.generated.count, rung: .layerDenseAndHead, policy: policy,
            options: options, expectedTokenIDs: reference.generated)
        wiredConfig.wiredLimit = .automatic
        let wiredRecord = try Qwen4StatedRun.run(wiredConfig)
        XCTAssertEqual(wiredRecord.matchesExpected, true)
        XCTAssertEqual(wiredRecord.expertsBypassFileCache, true)
        XCTAssertNotNil(wiredRecord.mappedResidentBytes)
        XCTAssertNotNil(wiredRecord.wiredLimitBytes)
        // The option is on, but without a held pool no step split.
        XCTAssertTrue(options.hitWhileMiss)
        XCTAssertEqual(wiredRecord.hitWhileMiss, false)

        var unwiredConfig = wiredConfig
        unwiredConfig.wiredLimit = .disabled
        let unwiredRecord = try Qwen4StatedRun.run(unwiredConfig)
        XCTAssertEqual(unwiredRecord.wiredLimitBytes, 0)
        XCTAssertEqual(unwiredRecord.generatedTokenIDs, wiredRecord.generatedTokenIDs)
        XCTAssertEqual(unwiredRecord.steps, wiredRecord.steps)
    }

    func testStatedRunConfigurationParsesRoute3AEnvironmentVariables() throws {
        let base: [String: String] = [
            "MINIRUN_QWEN4_ARTIFACT": "/tmp/qwen4",
            "MINIRUN_QWEN4_PROMPT_IDS": "1,2,3",
        ]

        // Defaults: SLRU cache policy and inter-layer asyncEval enabled.
        let defaults = try XCTUnwrap(Qwen4StatedRun.Configuration.load(environment: base))
        XCTAssertEqual(defaults.options.expertCachePolicy, .slru)
        XCTAssertTrue(defaults.options.interLayerAsyncEval)

        // Opt-outs and canonical names.
        for (value, expected) in [
            ("lru", Qwen4ExpertCachePolicy.lru),
            ("per-layer-lru", .lru),
            ("slru", .slru),
            ("per-layer-slru", .slru),
        ] {
            var env = base
            env["MINIRUN_QWEN4_EXPERT_CACHE_POLICY"] = value
            let loaded = try XCTUnwrap(Qwen4StatedRun.Configuration.load(environment: env))
            XCTAssertEqual(loaded.options.expertCachePolicy, expected, value)
        }

        var syncEnv = base
        syncEnv["MINIRUN_QWEN4_INTERLAYER_ASYNC"] = "0"
        let syncLoaded = try XCTUnwrap(Qwen4StatedRun.Configuration.load(environment: syncEnv))
        XCTAssertFalse(syncLoaded.options.interLayerAsyncEval)

        var asyncEnv = base
        asyncEnv["MINIRUN_QWEN4_INTERLAYER_ASYNC"] = "1"
        let asyncLoaded = try XCTUnwrap(Qwen4StatedRun.Configuration.load(environment: asyncEnv))
        XCTAssertTrue(asyncLoaded.options.interLayerAsyncEval)

        XCTAssertTrue(defaults.options.hitWhileMiss)
        var serialEnv = base
        serialEnv["MINIRUN_QWEN4_HIT_WHILE_MISS"] = "0"
        let serialLoaded = try XCTUnwrap(Qwen4StatedRun.Configuration.load(environment: serialEnv))
        XCTAssertFalse(serialLoaded.options.hitWhileMiss)

        // The native pass's overlap: off unless asked for, apart from
        // native decode itself.
        XCTAssertFalse(defaults.options.nativeHitWhileMiss)
        for (value, expected) in [("", false), ("0", false), ("1", true)] {
            var env = base
            env["MINIRUN_QWEN4_NATIVE_HIT_WHILE_MISS"] = value
            let loaded = try XCTUnwrap(Qwen4StatedRun.Configuration.load(environment: env))
            XCTAssertEqual(loaded.options.nativeHitWhileMiss, expected, value)
            XCTAssertFalse(loaded.options.nativeDecode, value)
        }

        // The reads of guessed experts: off unless asked for, and priced
        // with the policy, apart from native decode itself.
        XCTAssertFalse(defaults.options.nativePrefetch)
        XCTAssertNil(defaults.policy.nativePrefetch)
        for (value, expected) in [("", false), ("0", false), ("1", true)] {
            var env = base
            env["MINIRUN_QWEN4_NATIVE_PREFETCH"] = value
            let loaded = try XCTUnwrap(Qwen4StatedRun.Configuration.load(environment: env))
            XCTAssertEqual(loaded.options.nativePrefetch, expected, value)
            XCTAssertEqual(loaded.policy.nativePrefetch == true, expected, value)
            XCTAssertFalse(loaded.options.nativeDecode, value)
        }

        for (key, value) in [
            ("MINIRUN_QWEN4_EXPERT_CACHE_POLICY", "fifo"),
            ("MINIRUN_QWEN4_INTERLAYER_ASYNC", "2"),
            ("MINIRUN_QWEN4_HIT_WHILE_MISS", "yes"),
            ("MINIRUN_QWEN4_NATIVE_HIT_WHILE_MISS", "on"),
            ("MINIRUN_QWEN4_NATIVE_PREFETCH", "on"),
        ] {
            var bad = base
            bad[key] = value
            XCTAssertThrowsError(try Qwen4StatedRun.Configuration.load(environment: bad), key)
        }
    }

    func testStatedRunRecordsSLRUAndLazyChatSessionMatchesEagerLogitsDigest() throws {
        let dir = try XCTUnwrap(Self.containerA)
        let reference = try Qwen4ModelFixture.reference("a")
        let policy = Qwen4MemoryPolicy(
            name: "fixture", transientExecutionBytes: 1, mlxCacheBytes: 64 << 20,
            maximumPositions: 64, statedPassTokens: 16, rollbackWindow: 0)

        var slruOptions = Qwen4ModelOptions()
        slruOptions.activationDType = .bfloat16
        slruOptions.rowDequantization = .scaleDType
        slruOptions.heldExpertsPerLayer = 4
        slruOptions.expertCachePolicy = .slru
        slruOptions.interLayerAsyncEval = true

        var lruOptions = slruOptions
        lruOptions.expertCachePolicy = .lru
        lruOptions.interLayerAsyncEval = false
        lruOptions.hitWhileMiss = false

        let slruRecord = try Qwen4StatedRun.run(
            Qwen4StatedRun.Configuration(
                containerDirectory: dir, promptTokenIDs: reference.prompt,
                newTokens: reference.generated.count, rung: .layerDenseAndHead, policy: policy,
                options: slruOptions))
        let lruRecord = try Qwen4StatedRun.run(
            Qwen4StatedRun.Configuration(
                containerDirectory: dir, promptTokenIDs: reference.prompt,
                newTokens: reference.generated.count, rung: .layerDenseAndHead, policy: policy,
                options: lruOptions))

        XCTAssertEqual(slruRecord.expertCachePolicy, "per-layer-slru")
        XCTAssertEqual(slruRecord.interLayerAsyncEval, true)
        XCTAssertEqual(lruRecord.expertCachePolicy, "per-layer-lru")
        XCTAssertEqual(lruRecord.interLayerAsyncEval, false)
        XCTAssertEqual(slruRecord.hitWhileMiss, true)
        XCTAssertEqual(lruRecord.hitWhileMiss, false)
        XCTAssertEqual(slruRecord.generatedTokenIDs, lruRecord.generatedTokenIDs)
        XCTAssertEqual(slruRecord.steps, lruRecord.steps)
        // Every decode pass has its line, with how its experts were read.
        for record in [slruRecord, lruRecord] {
            let lines = try XCTUnwrap(record.turns[0].decodePassLines)
            XCTAssertEqual(lines.count, record.decodeSeconds.count)
            XCTAssertTrue(lines.allSatisfy { $0.expertReads != nil })
            XCTAssertTrue(lines.allSatisfy { $0.seconds(of: RunPhaseTermName.routingWithScoreWait) != nil })
            // And its layers' wall beside it; MLX's pass has no GPU seconds.
            let layers = try XCTUnwrap(record.turns[0].decodePassLayers)
            XCTAssertEqual(layers.count, lines.count)
            XCTAssertTrue(layers.allSatisfy { $0.wallSeconds > 0 && $0.gpuSeconds == nil })
            for (line, pass) in zip(lines, layers) {
                XCTAssertLessThanOrEqual(pass.wallSeconds, line.passSeconds)
            }
        }
        // The option is on over a held pool, but a profiled decode does not split.
        var profiledOptions = slruOptions
        profiledOptions.profile = .timed
        let profiledRecord = try Qwen4StatedRun.run(
            Qwen4StatedRun.Configuration(
                containerDirectory: dir, promptTokenIDs: reference.prompt,
                newTokens: reference.generated.count, rung: .layerDenseAndHead, policy: policy,
                options: profiledOptions))
        XCTAssertTrue(profiledOptions.hitWhileMiss)
        XCTAssertEqual(profiledRecord.hitWhileMiss, false)
        XCTAssertEqual(profiledRecord.generatedTokenIDs, slruRecord.generatedTokenIDs)

        // Verify Qwen4ChatSession lazy passCompletedLazy produces identical final logits SHA-256
        // as eager passCompleted while skipping intermediate host copies.
        let container = try Qwen4Container(directory: dir)
        var modelOpts = slruOptions
        modelOpts.residency = .layerDenseAndHead
        let model = try Qwen4Model(container: container, options: modelOpts)

        let eagerSession = try Qwen4ChatSession(model: model)
        var eagerLast = [Float]()
        let eagerTurn = try eagerSession.respond(
            model: model, to: reference.prompt, maxNewTokens: reference.generated.count,
            passTokens: nil,
            observer: Qwen4ChatSession.Observer(
                passCompleted: { _, _, _, _, logits in eagerLast = logits }))

        let lazySession = try Qwen4ChatSession(model: model)
        var lazyProvider: (() -> [Float])?
        var lazyPasses = 0
        let lazyTurn = try lazySession.respond(
            model: model, to: reference.prompt, maxNewTokens: reference.generated.count,
            passTokens: nil,
            observer: Qwen4ChatSession.Observer(
                passCompleted: { _, _, _, _, _ in
                    XCTFail("passCompleted must not fire when passCompletedLazy is set")
                },
                passCompletedLazy: { _, _, _, _, provider in
                    lazyPasses += 1
                    lazyProvider = provider
                }))

        XCTAssertEqual(lazyTurn.generatedTokenIDs, eagerTurn.generatedTokenIDs)
        XCTAssertGreaterThan(lazyPasses, 1)
        let lazyLast = try XCTUnwrap(lazyProvider)()
        XCTAssertEqual(lazyLast.map(\.bitPattern), eagerLast.map(\.bitPattern))
        XCTAssertEqual(
            SHA256.hexString(SHA256.hash(DeepSeekV4LogitsDump.rawBytes(lazyLast))),
            SHA256.hexString(SHA256.hash(DeepSeekV4LogitsDump.rawBytes(eagerLast))))
    }
}

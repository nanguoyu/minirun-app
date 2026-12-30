import Foundation
import MLX
import MinirunKit
import MinirunServer
import ModelAdapters
import StorageCore
import XCTest

@testable import MinirunRunners

/// Unit tests for ``LongPrefixDiskCache`` and its integration with
/// ``Qwen4PrefixMatcher``, ``Qwen4OpenAITurnExecutor``, and ``OpenAIRunnerCoordinator``:
/// 1. `< 256`-token threshold skip and chunk-grid alignment (`alignedPrefixLength`).
/// 2. Bounded LRU eviction under both `maxEntries` and `maxTotalBytes` (and refusal when
///    a single snapshot exceeds `maxTotalBytes`), plus cold-restart index persistence.
/// 3. Composite cache key invalidation across `(artifactKey, inferenceRevision, kvQuantMode,
///    chunkWidth, prefixTokensSHA256)`.
/// 4. Corrupt/truncated file self-healing (deletes corrupt file cleanly and falls back to
///    live prefill, re-populating a valid snapshot on disk).
/// 5. Cold-restart `Qwen4OpenAISession` restore with 0 bit diffs against live prefill with
///    the same chunk split, even when RAM `systemCheckpoint` is disabled.
final class LongPrefixDiskCacheTests: XCTestCase {
    private static var qwenScratchRoot: URL?
    private static var qwenContainerURL: URL?
    private let stops = [251, 250]

    override class func setUp() {
        super.setUp()
        do {
            let root = try Qwen4ModelFixture.makeScratch("long-prefix-disk-cache")
            qwenScratchRoot = root
            qwenContainerURL = try Qwen4ModelFixture.unpack("a", into: root)
        } catch {
            qwenContainerURL = nil
        }
    }

    override class func tearDown() {
        if let root = qwenScratchRoot {
            Qwen4ModelFixture.removeScratch(root)
        }
        qwenScratchRoot = nil
        qwenContainerURL = nil
        super.tearDown()
    }

    override func tearDown() {
        ActiveHeldModelStore.releaseAll()
        super.tearDown()
    }

    private func makeTempDir(_ tag: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-long-prefix-\(tag)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func makeQwen4Model(kvQuantMode: Qwen4KVQuantMode = .bf16) throws -> Qwen4Model {
        var options = Qwen4ModelOptions()
        options.activationDType = .float32
        options.rowDequantization = .float32
        options.kvQuantMode = kvQuantMode
        return try Qwen4Model(
            container: Qwen4Container(directory: try XCTUnwrap(Self.qwenContainerURL)),
            options: options)
    }

    private func snapshotFiles(in dir: URL) throws -> [URL] {
        try FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: [.fileSizeKey]
        ).filter { $0.pathExtension == "q4prefix" }
    }

    private func prefillState(
        model: Qwen4Model,
        tokens: [Int],
        passTokens: Int?
    ) throws -> Qwen4ModelState {
        let session = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
        try session.prefillPrefix(model: model, tokenIDs: tokens, passTokens: passTokens)
        return session.state
    }

    // MARK: - 1. Chunk-Grid Alignment & < 256-Token Skip

    func testChunkGridAlignmentAndMinimumTokenThreshold() {
        // Strict < 256 threshold under default minimumPrefixTokens (256).
        XCTAssertNil(
            LongPrefixDiskCache.alignedPrefixLength(
                prefixTokenCount: 255, promptTokenCount: 300, chunkWidth: 64))
        XCTAssertNil(
            LongPrefixDiskCache.alignedPrefixLength(
                prefixTokenCount: 128, promptTokenCount: 300, chunkWidth: 64))
        XCTAssertNil(
            LongPrefixDiskCache.alignedPrefixLength(
                prefixTokenCount: 255, promptTokenCount: 300, chunkWidth: nil))

        // Exact grid alignment down to largest multiple of chunkWidth >= 256 and < promptTokenCount.
        XCTAssertEqual(
            LongPrefixDiskCache.alignedPrefixLength(
                prefixTokenCount: 256, promptTokenCount: 300, chunkWidth: 64), 256)
        XCTAssertEqual(
            LongPrefixDiskCache.alignedPrefixLength(
                prefixTokenCount: 300, promptTokenCount: 350, chunkWidth: 64), 256)
        XCTAssertEqual(
            LongPrefixDiskCache.alignedPrefixLength(
                prefixTokenCount: 320, promptTokenCount: 350, chunkWidth: 64), 320)
        XCTAssertEqual(
            LongPrefixDiskCache.alignedPrefixLength(
                prefixTokenCount: 260, promptTokenCount: 350, chunkWidth: 128), 256)
        // Chunk width larger than prefix cannot align >= 256.
        XCTAssertNil(
            LongPrefixDiskCache.alignedPrefixLength(
                prefixTokenCount: 260, promptTokenCount: 350, chunkWidth: 512))
        // Must leave at least one suffix token.
        XCTAssertEqual(
            LongPrefixDiskCache.alignedPrefixLength(
                prefixTokenCount: 350, promptTokenCount: 350, chunkWidth: 64), 320)
        XCTAssertNil(
            LongPrefixDiskCache.alignedPrefixLength(
                prefixTokenCount: 256, promptTokenCount: 256, chunkWidth: 64))
        // Unchunked (`nil`) passes through capped to `promptTokenCount - 1`.
        XCTAssertEqual(
            LongPrefixDiskCache.alignedPrefixLength(
                prefixTokenCount: 300, promptTokenCount: 350, chunkWidth: nil), 300)
        XCTAssertEqual(
            LongPrefixDiskCache.alignedPrefixLength(
                prefixTokenCount: 350, promptTokenCount: 350, chunkWidth: nil), 349)
    }

    func testDefaultCacheStrictlySkipsPrefixesBelow256Tokens() throws {
        let dir = try makeTempDir("short-skip")
        defer { try? FileManager.default.removeItem(at: dir) }

        let model = try makeQwen4Model()
        let binding = Qwen4SessionBinding.forContainer(model.container)
        let cache = try LongPrefixDiskCache(directory: dir)
        XCTAssertEqual(cache.minimumPrefixTokens, 256)
        XCTAssertEqual(cache.maxEntries, 4)
        XCTAssertEqual(cache.maxTotalBytes, 384 * 1024 * 1024)

        let shortPrefix = [10, 20, 30, 40, 50, 60, 70, 80]
        let state = try prefillState(model: model, tokens: shortPrefix, passTokens: 4)
        let saved = try cache.save(
            state: state,
            prefixTokenIDs: shortPrefix,
            artifactKey: "fixture-a",
            kvQuantMode: .bf16,
            chunkWidth: 4,
            model: model,
            binding: binding)
        XCTAssertNil(saved)
        XCTAssertEqual(cache.entryCount, 0)
        XCTAssertEqual(cache.totalBytes, 0)
        XCTAssertTrue(try snapshotFiles(in: dir).isEmpty)

        let key = LongPrefixDiskCache.makeKey(
            artifactKey: "fixture-a",
            kvQuantMode: .bf16,
            chunkWidth: 4,
            prefixTokenIDs: shortPrefix)
        XCTAssertFalse(cache.contains(key: key))
        XCTAssertNil(
            cache.restore(
                key: key, expectedPrefixTokenIDs: shortPrefix, model: model, binding: binding))
    }

    // MARK: - 2. Bounded LRU Eviction (maxEntries & maxTotalBytes) + Persistence

    func testLRUEvictionUnderMaxEntriesAndMaxTotalBytes() throws {
        let model = try makeQwen4Model()
        let binding = Qwen4SessionBinding.forContainer(model.container)

        let prefixA = [10, 11, 12, 13, 14, 15, 16, 17]
        let prefixB = [20, 21, 22, 23, 24, 25, 26, 27]
        let prefixC = [30, 31, 32, 33, 34, 35, 36, 37]
        let stateA = try prefillState(model: model, tokens: prefixA, passTokens: 4)
        let stateB = try prefillState(model: model, tokens: prefixB, passTokens: 4)
        let stateC = try prefillState(model: model, tokens: prefixC, passTokens: 4)

        let keyA = LongPrefixDiskCache.makeKey(
            artifactKey: "fixture-a", kvQuantMode: .bf16, chunkWidth: 4, prefixTokenIDs: prefixA)
        let keyB = LongPrefixDiskCache.makeKey(
            artifactKey: "fixture-a", kvQuantMode: .bf16, chunkWidth: 4, prefixTokenIDs: prefixB)
        let keyC = LongPrefixDiskCache.makeKey(
            artifactKey: "fixture-a", kvQuantMode: .bf16, chunkWidth: 4, prefixTokenIDs: prefixC)

        // (a) Eviction by `maxEntries == 2` respects LRU touch on restore.
        let entryDir = try makeTempDir("lru-entries")
        defer { try? FileManager.default.removeItem(at: entryDir) }
        let entryCache = try LongPrefixDiskCache(
            directory: entryDir, maxEntries: 2, maxTotalBytes: 384 << 20, minimumPrefixTokens: 4)

        let sumA = try XCTUnwrap(
            try entryCache.save(
                state: stateA, prefixTokenIDs: prefixA, artifactKey: "fixture-a",
                kvQuantMode: .bf16, chunkWidth: 4, model: model, binding: binding))
        let sumB = try XCTUnwrap(
            try entryCache.save(
                state: stateB, prefixTokenIDs: prefixB, artifactKey: "fixture-a",
                kvQuantMode: .bf16, chunkWidth: 4, model: model, binding: binding))
        XCTAssertEqual(entryCache.entryCount, 2)
        XCTAssertEqual(entryCache.keysInLRUOrder, [keyA, keyB])

        // Touch A via restore -> B becomes least-recently-used.
        let restoredA = entryCache.restore(
            key: keyA, expectedPrefixTokenIDs: prefixA, model: model, binding: binding)
        XCTAssertNotNil(restoredA)
        XCTAssertEqual(entryCache.keysInLRUOrder, [keyB, keyA])

        // Saving C must evict B and keep A + C.
        _ = try XCTUnwrap(
            try entryCache.save(
                state: stateC, prefixTokenIDs: prefixC, artifactKey: "fixture-a",
                kvQuantMode: .bf16, chunkWidth: 4, model: model, binding: binding))
        XCTAssertEqual(entryCache.entryCount, 2)
        XCTAssertEqual(entryCache.keysInLRUOrder, [keyA, keyC])
        XCTAssertTrue(entryCache.contains(key: keyA))
        XCTAssertFalse(entryCache.contains(key: keyB))
        XCTAssertTrue(entryCache.contains(key: keyC))
        XCTAssertEqual(try snapshotFiles(in: entryDir).count, 2)

        // Cold re-open preserves LRU ordering and entry count.
        let reopened = try LongPrefixDiskCache(
            directory: entryDir, maxEntries: 2, maxTotalBytes: 384 << 20, minimumPrefixTokens: 4)
        XCTAssertEqual(reopened.entryCount, 2)
        XCTAssertEqual(reopened.keysInLRUOrder, [keyA, keyC])

        // (b) Eviction by `maxTotalBytes` (allows at most 2 snapshots, even though maxEntries == 8).
        let byteCap = sumA.fileBytes + sumB.fileBytes + 512
        let bytesDir = try makeTempDir("lru-bytes")
        defer { try? FileManager.default.removeItem(at: bytesDir) }
        let bytesCache = try LongPrefixDiskCache(
            directory: bytesDir, maxEntries: 8, maxTotalBytes: byteCap, minimumPrefixTokens: 4)

        _ = try XCTUnwrap(
            try bytesCache.save(
                state: stateA, prefixTokenIDs: prefixA, artifactKey: "fixture-a",
                kvQuantMode: .bf16, chunkWidth: 4, model: model, binding: binding))
        _ = try XCTUnwrap(
            try bytesCache.save(
                state: stateB, prefixTokenIDs: prefixB, artifactKey: "fixture-a",
                kvQuantMode: .bf16, chunkWidth: 4, model: model, binding: binding))
        XCTAssertEqual(bytesCache.entryCount, 2)
        XCTAssertLessThanOrEqual(bytesCache.totalBytes, byteCap)

        // Saving C exceeds `byteCap` with A + B present -> evicts A first.
        _ = try XCTUnwrap(
            try bytesCache.save(
                state: stateC, prefixTokenIDs: prefixC, artifactKey: "fixture-a",
                kvQuantMode: .bf16, chunkWidth: 4, model: model, binding: binding))
        XCTAssertLessThanOrEqual(bytesCache.totalBytes, byteCap)
        XCTAssertFalse(bytesCache.contains(key: keyA))
        XCTAssertTrue(bytesCache.contains(key: keyB))
        XCTAssertTrue(bytesCache.contains(key: keyC))
        let diskTotal = try snapshotFiles(in: bytesDir).reduce(UInt64(0)) { sum, url in
            let sz = (try url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            return sum + UInt64(sz)
        }
        XCTAssertLessThanOrEqual(diskTotal, byteCap)

        // (c) Single snapshot exceeding `maxTotalBytes` is refused cleanly with 0 files left behind.
        let tinyDir = try makeTempDir("lru-too-large")
        defer { try? FileManager.default.removeItem(at: tinyDir) }
        let tinyCache = try LongPrefixDiskCache(
            directory: tinyDir, maxEntries: 4, maxTotalBytes: sumA.fileBytes - 1,
            minimumPrefixTokens: 4)
        let refused = try tinyCache.save(
            state: stateA, prefixTokenIDs: prefixA, artifactKey: "fixture-a",
            kvQuantMode: .bf16, chunkWidth: 4, model: model, binding: binding)
        XCTAssertNil(refused)
        XCTAssertEqual(tinyCache.entryCount, 0)
        XCTAssertEqual(tinyCache.totalBytes, 0)
        XCTAssertTrue(try snapshotFiles(in: tinyDir).isEmpty)
    }

    // MARK: - 3. Composite Key Invalidation

    func testCompositeKeyInvalidationAcrossAllFiveDimensions() throws {
        let dir = try makeTempDir("key-invalidation")
        defer { try? FileManager.default.removeItem(at: dir) }

        let model = try makeQwen4Model(kvQuantMode: .bf16)
        let binding = Qwen4SessionBinding.forContainer(model.container)
        let cache = try LongPrefixDiskCache(
            directory: dir, maxEntries: 4, maxTotalBytes: 384 << 20, minimumPrefixTokens: 4)

        let prefix = [12, 24, 36, 48, 60, 72, 84, 96]
        let alteredPrefix = [12, 24, 36, 48, 60, 72, 84, 97]
        let state = try prefillState(model: model, tokens: prefix, passTokens: 4)

        _ = try XCTUnwrap(
            try cache.save(
                state: state, prefixTokenIDs: prefix, artifactKey: "art-1",
                kvQuantMode: .bf16, chunkWidth: 4, model: model, binding: binding))

        let exactKey = LongPrefixDiskCache.makeKey(
            artifactKey: "art-1", inferenceRevision: Qwen4SessionState.inferenceRevision,
            kvQuantMode: .bf16, chunkWidth: 4, prefixTokenIDs: prefix)
        XCTAssertTrue(cache.contains(key: exactKey))

        // 1. Different artifactKey
        let diffArtifact = LongPrefixDiskCache.makeKey(
            artifactKey: "art-2", kvQuantMode: .bf16, chunkWidth: 4, prefixTokenIDs: prefix)
        XCTAssertFalse(cache.contains(key: diffArtifact))
        XCTAssertNil(cache.restore(key: diffArtifact, expectedPrefixTokenIDs: prefix, model: model, binding: binding))

        // 2. Different inferenceRevision
        let diffRevision = LongPrefixDiskCache.makeKey(
            artifactKey: "art-1", inferenceRevision: "qwen4-35b-a3b-v999",
            kvQuantMode: .bf16, chunkWidth: 4, prefixTokenIDs: prefix)
        XCTAssertFalse(cache.contains(key: diffRevision))
        XCTAssertNil(cache.restore(key: diffRevision, expectedPrefixTokenIDs: prefix, model: model, binding: binding))

        // 3. Different kvQuantMode
        let diffKV = LongPrefixDiskCache.makeKey(
            artifactKey: "art-1", kvQuantMode: .q8, chunkWidth: 4, prefixTokenIDs: prefix)
        XCTAssertFalse(cache.contains(key: diffKV))
        XCTAssertNil(cache.restore(key: diffKV, expectedPrefixTokenIDs: prefix, model: model, binding: binding))

        // 4. Different chunkWidth (`8` and `nil`)
        let diffChunk8 = LongPrefixDiskCache.makeKey(
            artifactKey: "art-1", kvQuantMode: .bf16, chunkWidth: 8, prefixTokenIDs: prefix)
        let diffChunkNil = LongPrefixDiskCache.makeKey(
            artifactKey: "art-1", kvQuantMode: .bf16, chunkWidth: nil, prefixTokenIDs: prefix)
        XCTAssertFalse(cache.contains(key: diffChunk8))
        XCTAssertFalse(cache.contains(key: diffChunkNil))

        // 5. Different prefix tokens
        let diffTokens = LongPrefixDiskCache.makeKey(
            artifactKey: "art-1", kvQuantMode: .bf16, chunkWidth: 4, prefixTokenIDs: alteredPrefix)
        XCTAssertFalse(cache.contains(key: diffTokens))
        XCTAssertNil(
            cache.restore(key: diffTokens, expectedPrefixTokenIDs: alteredPrefix, model: model, binding: binding))

        // Exact key still restores cleanly.
        let restored = cache.restore(
            key: exactKey, expectedPrefixTokenIDs: prefix, model: model, binding: binding)
        XCTAssertEqual(restored?.consumedTokenIDs, prefix)
    }

    // MARK: - 4. Corrupt-File Self-Healing & Live Prefill Fallback

    func testCorruptSnapshotSelfHealsAndFallsBackToLivePrefillWithZeroBitDiffs() throws {
        let dir = try makeTempDir("corrupt-self-heal")
        defer { try? FileManager.default.removeItem(at: dir) }

        let model = try makeQwen4Model()
        let binding = Qwen4SessionBinding.forContainer(model.container)
        let cache = try LongPrefixDiskCache(
            directory: dir, maxEntries: 4, maxTotalBytes: 384 << 20, minimumPrefixTokens: 4)

        let prefix = [10, 20, 30, 40, 50, 60, 70, 80]
        let promptA = prefix + [101, 102, 103]
        let promptB = prefix + [201, 202, 203, 204]
        let key = LongPrefixDiskCache.makeKey(
            artifactKey: "fixture-a", kvQuantMode: .bf16, chunkWidth: 4, prefixTokenIDs: prefix)

        // Turn 1 populates disk cache.
        var session: Qwen4ChatSession? = nil
        var checkpoint: Qwen4SystemCheckpoint? = nil
        let out1 = try Qwen4OpenAITurnExecutor.execute(
            model: model,
            artifactKey: "fixture-a",
            kvQuantMode: .bf16,
            promptIDs: promptA,
            plan: .fullPrefill(systemPrefixLength: prefix.count),
            session: &session,
            systemCheckpoint: &checkpoint,
            maxSystemCheckpointBytes: nil,
            maxNewTokens: 3,
            passTokens: 4,
            stopTokenIDs: stops,
            diskPrefixCache: cache,
            sessionBinding: binding)
        XCTAssertTrue(out1.savedToDiskCache)
        let snapURL = cache.fileURL(for: key)
        XCTAssertTrue(FileManager.default.fileExists(atPath: snapURL.path))

        // Corrupt a payload byte (triggers SHA-256 verification failure).
        var raw = try Data(contentsOf: snapURL)
        raw[raw.count - 1] ^= 0xFF
        try raw.write(to: snapURL)

        XCTAssertNil(
            cache.restore(key: key, expectedPrefixTokenIDs: prefix, model: model, binding: binding))
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: snapURL.path),
            "Corrupt snapshot must be unlinked automatically on restore failure")
        XCTAssertEqual(cache.entryCount, 0)

        // Re-populate, then truncate the file to simulate crash corruption and run via TurnExecutor.
        let state = try prefillState(model: model, tokens: prefix, passTokens: 4)
        _ = try XCTUnwrap(
            try cache.save(
                state: state, prefixTokenIDs: prefix, artifactKey: "fixture-a",
                kvQuantMode: .bf16, chunkWidth: 4, model: model, binding: binding))
        try Data(repeating: 0xAB, count: 32).write(to: snapURL)
        XCTAssertTrue(cache.contains(key: key))

        // Executor attempts `.diskPrefixCache`, self-heals corrupt file, falls back to live prefill,
        // and re-populates a valid snapshot on disk.
        var session2: Qwen4ChatSession? = nil
        var checkpoint2: Qwen4SystemCheckpoint? = nil
        let outFallback = try Qwen4OpenAITurnExecutor.execute(
            model: model,
            artifactKey: "fixture-a",
            kvQuantMode: .bf16,
            promptIDs: promptB,
            plan: .diskPrefixCache(cachedTokens: prefix.count, deltaTokenIDs: Array(promptB[prefix.count...])),
            session: &session2,
            systemCheckpoint: &checkpoint2,
            maxSystemCheckpointBytes: nil,
            maxNewTokens: 3,
            passTokens: 4,
            stopTokenIDs: stops,
            diskPrefixCache: cache,
            sessionBinding: binding)
        XCTAssertFalse(outFallback.restoredFromDiskCache)
        XCTAssertTrue(outFallback.savedToDiskCache)
        XCTAssertEqual(outFallback.cachedTokens, 0)
        XCTAssertEqual(outFallback.plan, .fullPrefill(systemPrefixLength: prefix.count))

        // Reference live prefill matches bit-for-bit.
        let refSession = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
        try refSession.prefillPrefix(model: model, tokenIDs: prefix, passTokens: 4)
        let refTurn = try refSession.respondDirect(
            model: model, deltaTokenIDs: Array(promptB[prefix.count...]), maxNewTokens: 3, passTokens: 4)
        XCTAssertEqual(outFallback.generatedTokenIDs, refTurn.generatedTokenIDs)

        // Subsequent cold turn now hits the healed snapshot on disk.
        var session3: Qwen4ChatSession? = nil
        var checkpoint3: Qwen4SystemCheckpoint? = nil
        let outHealed = try Qwen4OpenAITurnExecutor.execute(
            model: model,
            artifactKey: "fixture-a",
            kvQuantMode: .bf16,
            promptIDs: promptB,
            plan: .diskPrefixCache(cachedTokens: prefix.count, deltaTokenIDs: Array(promptB[prefix.count...])),
            session: &session3,
            systemCheckpoint: &checkpoint3,
            maxSystemCheckpointBytes: nil,
            maxNewTokens: 3,
            passTokens: 4,
            stopTokenIDs: stops,
            diskPrefixCache: cache,
            sessionBinding: binding)
        XCTAssertTrue(outHealed.restoredFromDiskCache)
        XCTAssertEqual(outHealed.cachedTokens, prefix.count)
        XCTAssertEqual(outHealed.generatedTokenIDs, refTurn.generatedTokenIDs)
    }

    // MARK: - 5. Cold-Restart 0-Bit-Diff Restore & Chunk-Grid Alignment

    func testColdRestartQwen4OpenAISessionZeroBitDiffRestoreWithChunkGridAlignment() throws {
        let dir = try makeTempDir("cold-restart-parity")
        defer { try? FileManager.default.removeItem(at: dir) }

        // System prefix has 10 tokens while chunkWidth == 4 -> aligns down to 8 tokens!
        let systemPrefix10 = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        let alignedPrefix8 = Array(systemPrefix10.prefix(8))
        let promptA = systemPrefix10 + [111, 112, 113]
        let promptB = systemPrefix10 + [211, 212, 213, 214]

        // Turn 1 on Model #1 with RAM checkpoint disabled (`maxSystemCheckpointBytes: nil`).
        do {
            let model1 = try makeQwen4Model()
            let binding1 = Qwen4SessionBinding.forContainer(model1.container)
            let cache1 = try LongPrefixDiskCache(
                directory: dir, maxEntries: 4, maxTotalBytes: 384 << 20, minimumPrefixTokens: 4)

            let planA = try Qwen4PrefixMatcher.resolve(
                promptIDs: promptA,
                messages: [.system("sys"), .user("A")],
                reasoningEffort: .off,
                prior: nil,
                systemCheckpointTokenIDs: nil,
                systemPrefixTokenCount: systemPrefix10.count,
                encodeContinuationSuffix: { _, _ in [] },
                systemCheckpointMinimumTokens: 4,
                chunkWidth: 4,
                diskPrefixCacheLookup: { prefixIDs in
                    let k = LongPrefixDiskCache.makeKey(
                        artifactKey: "fixture-a", kvQuantMode: .bf16, chunkWidth: 4,
                        prefixTokenIDs: prefixIDs)
                    return cache1.contains(key: k)
                })
            XCTAssertEqual(planA, .fullPrefill(systemPrefixLength: 10))

            var session1: Qwen4ChatSession? = nil
            var ckpt1: Qwen4SystemCheckpoint? = nil
            let outA = try Qwen4OpenAITurnExecutor.execute(
                model: model1,
                artifactKey: "fixture-a",
                kvQuantMode: .bf16,
                promptIDs: promptA,
                plan: planA,
                session: &session1,
                systemCheckpoint: &ckpt1,
                maxSystemCheckpointBytes: nil,
                maxNewTokens: 3,
                passTokens: 4,
                stopTokenIDs: stops,
                diskPrefixCache: cache1,
                sessionBinding: binding1)
            XCTAssertEqual(outA.cachedTokens, 0)
            XCTAssertFalse(outA.createdSystemCheckpoint)
            XCTAssertTrue(outA.savedToDiskCache)

            let expectedKey = LongPrefixDiskCache.makeKey(
                artifactKey: "fixture-a", kvQuantMode: .bf16, chunkWidth: 4,
                prefixTokenIDs: alignedPrefix8)
            XCTAssertTrue(
                cache1.contains(key: expectedKey),
                "Snapshot must be saved at the chunk-aligned 8-token boundary, not 10")
        }

        // Cold restart: fresh Qwen4Model AND fresh LongPrefixDiskCache instance reading from disk.
        let model2 = try makeQwen4Model()
        let binding2 = Qwen4SessionBinding.forContainer(model2.container)
        let cache2 = try LongPrefixDiskCache(
            directory: dir, maxEntries: 4, maxTotalBytes: 384 << 20, minimumPrefixTokens: 4)

        let planB = try Qwen4PrefixMatcher.resolve(
            promptIDs: promptB,
            messages: [.system("sys"), .user("B")],
            reasoningEffort: .off,
            prior: nil,
            systemCheckpointTokenIDs: nil,
            systemPrefixTokenCount: systemPrefix10.count,
            encodeContinuationSuffix: { _, _ in [] },
            systemCheckpointMinimumTokens: 4,
            chunkWidth: 4,
            diskPrefixCacheLookup: { prefixIDs in
                let k = LongPrefixDiskCache.makeKey(
                    artifactKey: "fixture-a", kvQuantMode: .bf16, chunkWidth: 4,
                    prefixTokenIDs: prefixIDs)
                return cache2.contains(key: k)
            })
        XCTAssertEqual(
            planB,
            .diskPrefixCache(cachedTokens: 8, deltaTokenIDs: Array(promptB[8...])))

        var restoredLogits: [[UInt32]] = []
        var session2: Qwen4ChatSession? = nil
        var ckpt2: Qwen4SystemCheckpoint? = nil
        let outB = try Qwen4OpenAITurnExecutor.execute(
            model: model2,
            artifactKey: "fixture-a",
            kvQuantMode: .bf16,
            promptIDs: promptB,
            plan: planB,
            session: &session2,
            systemCheckpoint: &ckpt2,
            maxSystemCheckpointBytes: nil,
            maxNewTokens: 4,
            passTokens: 4,
            stopTokenIDs: stops,
            observer: Qwen4ChatSession.Observer(passCompleted: { _, _, _, _, logits in
                restoredLogits.append(logits.map(\.bitPattern))
            }),
            diskPrefixCache: cache2,
            sessionBinding: binding2)
        XCTAssertTrue(outB.restoredFromDiskCache)
        XCTAssertEqual(outB.cachedTokens, 8)
        XCTAssertEqual(outB.plan, planB)

        // Compare against a fresh reference session with the same chunk split (`8` + rest).
        var refLogits: [[UInt32]] = []
        let refSession = try Qwen4ChatSession(model: model2, stopTokenIDs: stops)
        try refSession.prefillPrefix(model: model2, tokenIDs: alignedPrefix8, passTokens: 4)
        let refB = try refSession.respondDirect(
            model: model2,
            deltaTokenIDs: Array(promptB[8...]),
            maxNewTokens: 4,
            passTokens: 4,
            observer: Qwen4ChatSession.Observer(passCompleted: { _, _, _, _, logits in
                refLogits.append(logits.map(\.bitPattern))
            }))

        XCTAssertEqual(outB.generatedTokenIDs, refB.generatedTokenIDs)
        XCTAssertEqual(restoredLogits.count, refLogits.count)
        XCTAssertEqual(restoredLogits, refLogits, "Cold disk restore must have 0 bit diffs vs live prefill")

        // Also verify `OpenAIRunnerCoordinator` defaults disk cache to nil unless injected.
        let defaultCoordinator = OpenAIRunnerCoordinator(models: [])
        XCTAssertNil(defaultCoordinator.prefixDiskCache)
        let injectedCoordinator = OpenAIRunnerCoordinator(
            models: [],
            prefixDiskCacheDirectory: dir,
            prefixDiskCacheMaxEntries: 3,
            prefixDiskCacheMaxTotalBytes: 128 << 20)
        XCTAssertNotNil(injectedCoordinator.prefixDiskCache)
        XCTAssertEqual(injectedCoordinator.prefixDiskCache?.maxEntries, 3)
        XCTAssertEqual(injectedCoordinator.prefixDiskCache?.maxTotalBytes, 128 << 20)
    }

    func testLongPrefix256TokenThresholdColdRestoreZeroBitDiffs() throws {
        let model = try makeQwen4Model()
        guard model.config.maximumPositionCount >= 272 else {
            throw XCTSkip("Synthetic Qwen4 fixture maximumPositionCount < 272")
        }
        let dir = try makeTempDir("prefix-256")
        defer { try? FileManager.default.removeItem(at: dir) }

        let vocab = Swift.max(16, model.config.vocabularySize - 8)
        let prefix260 = (0..<260).map { ($0 * 7 + 5) % vocab }
        let aligned256 = Array(prefix260.prefix(256))
        let promptA = prefix260 + [11, 12, 13]
        let promptB = prefix260 + [21, 22, 23]

        let binding = Qwen4SessionBinding.forContainer(model.container)
        let cache = try LongPrefixDiskCache(directory: dir)
        XCTAssertEqual(cache.minimumPrefixTokens, 256)

        var sessionA: Qwen4ChatSession? = nil
        var ckptA: Qwen4SystemCheckpoint? = nil
        let outA = try Qwen4OpenAITurnExecutor.execute(
            model: model,
            artifactKey: "fixture-a-256",
            kvQuantMode: .bf16,
            promptIDs: promptA,
            plan: .fullPrefill(systemPrefixLength: prefix260.count),
            session: &sessionA,
            systemCheckpoint: &ckptA,
            maxSystemCheckpointBytes: nil,
            maxNewTokens: 2,
            passTokens: 64,
            stopTokenIDs: stops,
            diskPrefixCache: cache,
            sessionBinding: binding)
        XCTAssertTrue(outA.savedToDiskCache)
        XCTAssertEqual(cache.entryCount, 1)

        // Cold re-open + restore at aligned 256-token boundary.
        let coldModel = try makeQwen4Model()
        let coldCache = try LongPrefixDiskCache(directory: dir)
        let key256 = LongPrefixDiskCache.makeKey(
            artifactKey: "fixture-a-256", kvQuantMode: .bf16, chunkWidth: 64,
            prefixTokenIDs: aligned256)
        XCTAssertTrue(coldCache.contains(key: key256))

        var sessionB: Qwen4ChatSession? = nil
        var ckptB: Qwen4SystemCheckpoint? = nil
        let outB = try Qwen4OpenAITurnExecutor.execute(
            model: coldModel,
            artifactKey: "fixture-a-256",
            kvQuantMode: .bf16,
            promptIDs: promptB,
            plan: .diskPrefixCache(cachedTokens: 256, deltaTokenIDs: Array(promptB[256...])),
            session: &sessionB,
            systemCheckpoint: &ckptB,
            maxSystemCheckpointBytes: nil,
            maxNewTokens: 2,
            passTokens: 64,
            stopTokenIDs: stops,
            diskPrefixCache: coldCache,
            sessionBinding: binding)
        XCTAssertTrue(outB.restoredFromDiskCache)
        XCTAssertEqual(outB.cachedTokens, 256)

        let ref = try Qwen4ChatSession(model: coldModel, stopTokenIDs: stops)
        try ref.prefillPrefix(model: coldModel, tokenIDs: aligned256, passTokens: 64)
        let refTurn = try ref.respondDirect(
            model: coldModel, deltaTokenIDs: Array(promptB[256...]), maxNewTokens: 2, passTokens: 64)
        XCTAssertEqual(outB.generatedTokenIDs, refTurn.generatedTokenIDs)
    }

    // MARK: - 6. Rework Regression Tests (A1 & A3)

    func testOversizedSnapshotBetweenPayloadAndFileBytesPreservesExistingEntry() throws {
        let model = try makeQwen4Model()
        let binding = Qwen4SessionBinding.forContainer(model.container)

        let prefixA = [10, 11, 12, 13]
        let prefixB = [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
        let stateA = try prefillState(model: model, tokens: prefixA, passTokens: 4)
        let stateB = try prefillState(model: model, tokens: prefixB, passTokens: 4)

        // Measure exact file sizes for A and B in a temporary probe directory.
        let probeDir = try makeTempDir("a1-probe")
        defer { try? FileManager.default.removeItem(at: probeDir) }
        let probeCache = try LongPrefixDiskCache(
            directory: probeDir, maxEntries: 4, maxTotalBytes: 384 << 20, minimumPrefixTokens: 4)
        let sumA = try XCTUnwrap(
            try probeCache.save(
                state: stateA, prefixTokenIDs: prefixA, artifactKey: "fixture-a",
                kvQuantMode: .bf16, chunkWidth: 4, model: model, binding: binding))
        let sumB = try XCTUnwrap(
            try probeCache.save(
                state: stateB, prefixTokenIDs: prefixB, artifactKey: "fixture-a",
                kvQuantMode: .bf16, chunkWidth: 4, model: model, binding: binding))

        let minPayloadB =
            UInt64(Swift.max(0, stateB.residentBytes)) &+ UInt64(prefixB.count) &* 4
        let cap = sumB.fileBytes - 1
        // Confirm `cap` sits strictly between B's raw payload size and full file size,
        // while still accommodating A.
        XCTAssertGreaterThanOrEqual(cap, sumA.fileBytes)
        XCTAssertGreaterThanOrEqual(cap, minPayloadB)
        XCTAssertLessThan(cap, sumB.fileBytes)

        let dir = try makeTempDir("a1-preserve-existing")
        defer { try? FileManager.default.removeItem(at: dir) }
        let cache = try LongPrefixDiskCache(
            directory: dir, maxEntries: 2, maxTotalBytes: cap, minimumPrefixTokens: 4)

        let keyA = LongPrefixDiskCache.makeKey(
            artifactKey: "fixture-a", kvQuantMode: .bf16, chunkWidth: 4, prefixTokenIDs: prefixA)
        let keyB = LongPrefixDiskCache.makeKey(
            artifactKey: "fixture-a", kvQuantMode: .bf16, chunkWidth: 4, prefixTokenIDs: prefixB)

        _ = try XCTUnwrap(
            try cache.save(
                state: stateA, prefixTokenIDs: prefixA, artifactKey: "fixture-a",
                kvQuantMode: .bf16, chunkWidth: 4, model: model, binding: binding))
        XCTAssertEqual(cache.entryCount, 1)
        XCTAssertTrue(cache.contains(key: keyA))

        // Saving B passes `minPayloadBytes <= maxTotalBytes` but fails exact `summary.fileBytes <= maxTotalBytes`.
        // Must return `nil` WITHOUT evicting A.
        let savedB = try cache.save(
            state: stateB, prefixTokenIDs: prefixB, artifactKey: "fixture-a",
            kvQuantMode: .bf16, chunkWidth: 4, model: model, binding: binding)
        XCTAssertNil(savedB)
        XCTAssertEqual(cache.entryCount, 1)
        XCTAssertTrue(cache.contains(key: keyA))
        XCTAssertFalse(cache.contains(key: keyB))
        let restoredA = cache.restore(
            key: keyA, expectedPrefixTokenIDs: prefixA, model: model, binding: binding)
        XCTAssertEqual(restoredA?.consumedTokenIDs, prefixA)
    }

    func testCorruptDiskFallbackPostPrefillCancellationReportsZeroCachedTokens() throws {
        let dir = try makeTempDir("a3-cancel-cached")
        defer { try? FileManager.default.removeItem(at: dir) }

        let model = try makeQwen4Model()
        let binding = Qwen4SessionBinding.forContainer(model.container)
        let cache = try LongPrefixDiskCache(
            directory: dir, maxEntries: 4, maxTotalBytes: 384 << 20, minimumPrefixTokens: 4)

        let prefix = [10, 20, 30, 40, 50, 60, 70, 80]
        let prompt = prefix + [101, 102, 103]
        let key = LongPrefixDiskCache.makeKey(
            artifactKey: "fixture-a", kvQuantMode: .bf16, chunkWidth: 4, prefixTokenIDs: prefix)

        // Populate disk cache then corrupt the snapshot on disk.
        let state = try prefillState(model: model, tokens: prefix, passTokens: 4)
        _ = try XCTUnwrap(
            try cache.save(
                state: state, prefixTokenIDs: prefix, artifactKey: "fixture-a",
                kvQuantMode: .bf16, chunkWidth: 4, model: model, binding: binding))
        let snapURL = cache.fileURL(for: key)
        try Data(repeating: 0xCC, count: 24).write(to: snapURL)

        // Run `.diskPrefixCache` against the corrupt file and cancel on the first decode step
        // (after prefill completes). Resolved cachedTokens must be 0, not stale `prefix.count`.
        var session: Qwen4ChatSession? = nil
        var ckpt: Qwen4SystemCheckpoint? = nil
        var resolvedCached = -1
        var resolvedPlan: Qwen4PrefixPlan? = nil
        var sawFirstToken = false
        let cancelAfterPrefill = Qwen4ChatSession.Observer(
            checkpoint: {
                if sawFirstToken {
                    throw CancellationError()
                }
            },
            token: { _, _, _ in
                sawFirstToken = true
            })

        do {
            _ = try Qwen4OpenAITurnExecutor.execute(
                model: model,
                artifactKey: "fixture-a",
                kvQuantMode: .bf16,
                promptIDs: prompt,
                plan: .diskPrefixCache(
                    cachedTokens: prefix.count, deltaTokenIDs: Array(prompt[prefix.count...])),
                session: &session,
                systemCheckpoint: &ckpt,
                maxSystemCheckpointBytes: nil,
                maxNewTokens: 4,
                passTokens: 4,
                stopTokenIDs: stops,
                observer: cancelAfterPrefill,
                diskPrefixCache: cache,
                sessionBinding: binding,
                onResolvedPlan: { plan, cached in
                    resolvedPlan = plan
                    resolvedCached = cached
                })
            XCTFail("Expected CancellationError wrapped in Qwen4ChatSession.Stopped")
        } catch let stopped as Qwen4ChatSession.Stopped {
            XCTAssertTrue(stopped.underlying is CancellationError)
            XCTAssertTrue(stopped.prefillCompleted)
        }
        XCTAssertEqual(
            resolvedCached, 0,
            "Post-prefill cancellation after corrupt disk-cache fallback must report 0 cached tokens")
        XCTAssertEqual(resolvedPlan, .fullPrefill(systemPrefixLength: prefix.count))

        // Now that fallback re-populated a valid snapshot, a healthy hit + post-prefill cancel
        // reports `prefix.count` cached tokens.
        var session2: Qwen4ChatSession? = nil
        var ckpt2: Qwen4SystemCheckpoint? = nil
        var resolvedCachedHit = -1
        var sawFirstTokenHit = false
        let cancelAfterPrefillHit = Qwen4ChatSession.Observer(
            checkpoint: {
                if sawFirstTokenHit {
                    throw CancellationError()
                }
            },
            token: { _, _, _ in
                sawFirstTokenHit = true
            })
        do {
            _ = try Qwen4OpenAITurnExecutor.execute(
                model: model,
                artifactKey: "fixture-a",
                kvQuantMode: .bf16,
                promptIDs: prompt,
                plan: .diskPrefixCache(
                    cachedTokens: prefix.count, deltaTokenIDs: Array(prompt[prefix.count...])),
                session: &session2,
                systemCheckpoint: &ckpt2,
                maxSystemCheckpointBytes: nil,
                maxNewTokens: 4,
                passTokens: 4,
                stopTokenIDs: stops,
                observer: cancelAfterPrefillHit,
                diskPrefixCache: cache,
                sessionBinding: binding,
                onResolvedPlan: { _, cached in
                    resolvedCachedHit = cached
                })
            XCTFail("Expected CancellationError wrapped in Qwen4ChatSession.Stopped")
        } catch let stopped as Qwen4ChatSession.Stopped {
            XCTAssertTrue(stopped.underlying is CancellationError)
            XCTAssertTrue(stopped.prefillCompleted)
        }
        XCTAssertEqual(resolvedCachedHit, prefix.count)
    }

    // MARK: - 7. Fixed Request-Independent Alignment & Decoupled Pass Width

    func testResolvedChunkAlignmentIsFixedAndRequestIndependent() {
        XCTAssertEqual(LongPrefixDiskCache.defaultChunkAlignment, 256)
        XCTAssertEqual(LongPrefixDiskCache.resolvedChunkAlignment(statedPassTokens: nil), 256)
        XCTAssertEqual(LongPrefixDiskCache.resolvedChunkAlignment(statedPassTokens: 0), 256)
        XCTAssertEqual(LongPrefixDiskCache.resolvedChunkAlignment(statedPassTokens: -16), 256)
        XCTAssertEqual(LongPrefixDiskCache.resolvedChunkAlignment(statedPassTokens: 128), 128)
        XCTAssertEqual(LongPrefixDiskCache.resolvedChunkAlignment(statedPassTokens: 512), 512)
    }

    func testTurnExecutorDecouplesDiskChunkWidthFromSinglePassAndBudgetDrift() throws {
        let model = try makeQwen4Model()
        guard model.config.maximumPositionCount >= 360 else {
            throw XCTSkip("Synthetic Qwen4 fixture maximumPositionCount < 360")
        }
        let dir = try makeTempDir("decoupled-chunk-width")
        defer { try? FileManager.default.removeItem(at: dir) }

        let vocab = Swift.max(16, model.config.vocabularySize - 8)
        let prefix268 = (0..<268).map { ($0 * 11 + 17) % vocab }
        let aligned256 = Array(prefix268.prefix(256))
        let promptA = prefix268 + (0..<24).map { ($0 * 5 + 31) % vocab } // 292 tokens
        let promptB = prefix268 + (0..<72).map { ($0 * 13 + 47) % vocab } // 340 tokens

        let binding = Qwen4SessionBinding.forContainer(model.container)
        let cache = try LongPrefixDiskCache(directory: dir)
        let fixedWidth = LongPrefixDiskCache.defaultChunkAlignment // 256

        // 1. Tight budget (`passTokens == 128 < 256`): MUST NOT exceed passTokens or write
        // a mismatched snapshot under `chunkWidth: 256`.
        var tightSession: Qwen4ChatSession? = nil
        var tightCkpt: Qwen4SystemCheckpoint? = nil
        let outTight = try Qwen4OpenAITurnExecutor.execute(
            model: model,
            artifactKey: "fixture-a-decoupled",
            kvQuantMode: .bf16,
            promptIDs: promptA,
            plan: .fullPrefill(systemPrefixLength: prefix268.count),
            session: &tightSession,
            systemCheckpoint: &tightCkpt,
            maxSystemCheckpointBytes: nil,
            maxNewTokens: 2,
            passTokens: 128,
            stopTokenIDs: stops,
            diskPrefixCache: cache,
            diskPrefixChunkWidth: fixedWidth,
            sessionBinding: binding)
        XCTAssertFalse(outTight.savedToDiskCache)
        XCTAssertEqual(cache.entryCount, 0)

        // 2. Single-pass prefill (`passTokens == promptA.count == 292 > 256`):
        // slices 0..<256 with `passTokens = 256` and saves under `chunkWidth: 256`!
        var sessionA: Qwen4ChatSession? = nil
        var ckptA: Qwen4SystemCheckpoint? = nil
        let outA = try Qwen4OpenAITurnExecutor.execute(
            model: model,
            artifactKey: "fixture-a-decoupled",
            kvQuantMode: .bf16,
            promptIDs: promptA,
            plan: .fullPrefill(systemPrefixLength: prefix268.count),
            session: &sessionA,
            systemCheckpoint: &ckptA,
            maxSystemCheckpointBytes: nil,
            maxNewTokens: 3,
            passTokens: promptA.count,
            stopTokenIDs: stops,
            diskPrefixCache: cache,
            diskPrefixChunkWidth: fixedWidth,
            sessionBinding: binding)
        XCTAssertTrue(outA.savedToDiskCache)
        XCTAssertEqual(cache.entryCount, 1)

        let expectedKey = LongPrefixDiskCache.makeKey(
            artifactKey: "fixture-a-decoupled",
            kvQuantMode: .bf16,
            chunkWidth: fixedWidth,
            prefixTokenIDs: aligned256)
        let info = try XCTUnwrap(cache.entryInfo(for: expectedKey))
        XCTAssertEqual(info.prefixTokenCount, 256)
        XCTAssertGreaterThan(info.fileBytes, 0)

        // 3. Cold restart with different suffix length & smaller post-hit `passTokens == delta.count`
        // (`84 < 256`): restores `chunkWidth: 256` cleanly and matches live 256-split prefill bit-for-bit!
        let coldModel = try makeQwen4Model()
        let coldCache = try LongPrefixDiskCache(directory: dir)
        let deltaB = Array(promptB[256...]) // 84 tokens
        var sessionB: Qwen4ChatSession? = nil
        var ckptB: Qwen4SystemCheckpoint? = nil
        var restoredLogits: [[UInt32]] = []
        let outB = try Qwen4OpenAITurnExecutor.execute(
            model: coldModel,
            artifactKey: "fixture-a-decoupled",
            kvQuantMode: .bf16,
            promptIDs: promptB,
            plan: .diskPrefixCache(cachedTokens: 256, deltaTokenIDs: deltaB),
            session: &sessionB,
            systemCheckpoint: &ckptB,
            maxSystemCheckpointBytes: nil,
            maxNewTokens: 4,
            passTokens: deltaB.count,
            stopTokenIDs: stops,
            observer: Qwen4ChatSession.Observer(passCompleted: { _, _, _, _, logits in
                restoredLogits.append(logits.map(\.bitPattern))
            }),
            diskPrefixCache: coldCache,
            diskPrefixChunkWidth: fixedWidth,
            sessionBinding: binding)
        XCTAssertTrue(outB.restoredFromDiskCache)
        XCTAssertEqual(outB.cachedTokens, 256)

        var refLogits: [[UInt32]] = []
        let ref = try Qwen4ChatSession(model: coldModel, stopTokenIDs: stops)
        try ref.prefillPrefix(model: coldModel, tokenIDs: aligned256, passTokens: fixedWidth)
        let refTurn = try ref.respondDirect(
            model: coldModel,
            deltaTokenIDs: deltaB,
            maxNewTokens: 4,
            passTokens: deltaB.count,
            observer: Qwen4ChatSession.Observer(passCompleted: { _, _, _, _, logits in
                refLogits.append(logits.map(\.bitPattern))
            }))
        XCTAssertEqual(outB.generatedTokenIDs, refTurn.generatedTokenIDs)
        XCTAssertEqual(restoredLogits, refLogits)
    }

    func testValidateSnapshotVerifiesIntegrityAndSelfHealsCorruptOrMismatchedEntry() throws {
        let dir = try makeTempDir("validate-snapshot")
        defer { try? FileManager.default.removeItem(at: dir) }

        let model = try makeQwen4Model()
        let binding = Qwen4SessionBinding.forContainer(model.container)
        let cache = try LongPrefixDiskCache(
            directory: dir, maxEntries: 4, maxTotalBytes: 384 << 20, minimumPrefixTokens: 4)

        let prefix = [10, 20, 30, 40, 50, 60, 70, 80]
        let state = try prefillState(model: model, tokens: prefix, passTokens: 4)
        let key = LongPrefixDiskCache.makeKey(
            artifactKey: "fixture-a", kvQuantMode: .bf16, chunkWidth: 4, prefixTokenIDs: prefix)
        let summary = try XCTUnwrap(
            try cache.save(
                state: state, prefixTokenIDs: prefix, artifactKey: "fixture-a",
                kvQuantMode: .bf16, chunkWidth: 4, model: model, binding: binding))

        // 1. Healthy snapshot passes validation without allocating GPU tensors.
        let validInfo = cache.validateSnapshot(
            for: key,
            expectedPrefixTokenIDs: prefix,
            container: model.container,
            binding: binding,
            activationDType: .float32,
            rowDequantization: .float32)
        XCTAssertEqual(validInfo?.fileBytes, summary.fileBytes)
        XCTAssertEqual(validInfo?.prefixTokenCount, prefix.count)
        XCTAssertEqual(cache.entryCount, 1)

        // 2. Payload corruption is detected and self-healed immediately by `validateSnapshot`.
        let snapURL = cache.fileURL(for: key)
        var bytes = try Data(contentsOf: snapURL)
        bytes[bytes.count - 1] ^= 0xFF
        try bytes.write(to: snapURL)

        let corruptInfo = cache.validateSnapshot(
            for: key,
            expectedPrefixTokenIDs: prefix,
            container: model.container,
            binding: binding,
            activationDType: .float32,
            rowDequantization: .float32)
        XCTAssertNil(corruptInfo)
        XCTAssertFalse(FileManager.default.fileExists(atPath: snapURL.path))
        XCTAssertEqual(cache.entryCount, 0)

        // 3. Binding mismatch is also rejected and self-healed.
        _ = try XCTUnwrap(
            try cache.save(
                state: state, prefixTokenIDs: prefix, artifactKey: "fixture-a",
                kvQuantMode: .bf16, chunkWidth: 4, model: model, binding: binding))
        let wrongBinding = Qwen4SessionBinding(
            sourceRepository: binding.sourceRepository,
            sourceRevision: "0000000000000000000000000000000000000000",
            publicationRevision: binding.publicationRevision,
            treeIdentity: binding.treeIdentity)
        let mismatchInfo = cache.validateSnapshot(
            for: key,
            expectedPrefixTokenIDs: prefix,
            container: model.container,
            binding: wrongBinding,
            activationDType: .float32,
            rowDequantization: .float32)
        XCTAssertNil(mismatchInfo)
        XCTAssertFalse(FileManager.default.fileExists(atPath: snapURL.path))
        XCTAssertEqual(cache.entryCount, 0)
    }
}

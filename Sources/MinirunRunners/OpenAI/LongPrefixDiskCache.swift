import CryptoKit
import Darwin
import Foundation
import MLX
import ModelAdapters
import StorageCore

/// Strictly bounded, single-file LRU disk cache for long Qwen4 prompt prefixes
/// (`>= 256` tokens by default) built on top of ``Qwen4SessionState``.
///
/// Each cached entry is one verified single-file `Qwen4SessionState` snapshot
/// keyed by `(artifactKey, inferenceRevision, kvQuantMode, chunkWidth,
/// prefixTokensSHA256)`. Quota enforcement (`maxEntries`, `maxTotalBytes`)
/// runs before every atomic commit (`staging -> rename`), hits advance
/// LRU recency, and any corrupt, truncated, or mismatched snapshot file is
/// deleted automatically on restore so callers fall back cleanly to live prefill.
public final class LongPrefixDiskCache: @unchecked Sendable {
    /// Default maximum number of cached prefix snapshots on disk.
    public static let defaultMaxEntries = 4
    /// Default total disk cap across all cached snapshots (`384 MiB`).
    public static let defaultMaxTotalBytes: UInt64 = 384 * 1024 * 1024
    /// Default minimum prefix length before persisting a snapshot to disk.
    public static let defaultMinimumPrefixTokens = Qwen4PrefixMatcher.defaultSystemCheckpointMinimumTokens
    /// Default fixed, request-independent chunk alignment (`256` tokens) used when
    /// persisting and restoring `.q4prefix` snapshots, decoupled from single-pass
    /// `plan.passTokens == promptIDs.count` and continuous `passChoice` bisection.
    public static let defaultChunkAlignment = 256

    /// Indexed metadata for a cached `.q4prefix` snapshot.
    public struct EntryInfo: Equatable, Sendable {
        public let key: Key
        public let fileBytes: UInt64
        public let prefixTokenCount: Int

        public init(key: Key, fileBytes: UInt64, prefixTokenCount: Int) {
            self.key = key
            self.fileBytes = fileBytes
            self.prefixTokenCount = prefixTokenCount
        }
    }

    private static let snapshotFileExtension = "q4prefix"
    private static let indexFileName = "index.json"
    private static let indexVersion = 1

    /// Composite cache key uniquely identifying a chunk-aligned prefix snapshot.
    public struct Key: Codable, Hashable, Sendable {
        public let artifactKey: String
        public let inferenceRevision: String
        public let kvQuantMode: Qwen4KVQuantMode
        /// Prefill chunk width (`passTokens`), or `0` when unchunked (`passTokens == nil`).
        public let chunkWidth: Int
        public let prefixTokensSHA256: String

        public init(
            artifactKey: String,
            inferenceRevision: String = Qwen4SessionState.inferenceRevision,
            kvQuantMode: Qwen4KVQuantMode,
            chunkWidth: Int,
            prefixTokensSHA256: String
        ) {
            self.artifactKey = artifactKey
            self.inferenceRevision = inferenceRevision
            self.kvQuantMode = kvQuantMode
            self.chunkWidth = Swift.max(0, chunkWidth)
            self.prefixTokensSHA256 = prefixTokensSHA256
        }

        /// Deterministic SHA-256 hex digest over all five key fields.
        public var digest: String {
            var hasher = CryptoKit.SHA256()
            func feed(_ value: String) {
                hasher.update(data: Data(value.utf8))
                hasher.update(data: Data([0]))
            }
            feed(artifactKey)
            feed(inferenceRevision)
            feed(kvQuantMode.rawValue)
            feed(String(chunkWidth))
            feed(prefixTokensSHA256)
            return hasher.finalize().map { String(format: "%02x", $0) }.joined()
        }

        /// Single-file snapshot name inside the cache directory.
        public var fileName: String {
            "\(digest).\(LongPrefixDiskCache.snapshotFileExtension)"
        }
    }

    private struct IndexEntry: Codable, Equatable {
        let key: Key
        let fileName: String
        var fileBytes: UInt64
        let prefixTokenCount: Int
        var lastAccessSequence: UInt64
        var lastAccessTimestamp: Double
    }

    private struct IndexDocument: Codable, Equatable {
        var version: Int
        var nextAccessSequence: UInt64
        var entries: [IndexEntry]
    }

    public let directory: URL
    public let maxEntries: Int
    public let maxTotalBytes: UInt64
    public let minimumPrefixTokens: Int

    private let lock = NSLock()
    private var index: IndexDocument

    /// Default user caches subfolder for production servers (`<Caches>/minirun/long-prefix-cache`).
    public static func defaultCacheDirectory() -> URL? {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)
            .first?
            .appendingPathComponent("minirun", isDirectory: true)
            .appendingPathComponent("long-prefix-cache", isDirectory: true)
    }

    /// Returns the fixed, request-independent chunk alignment width for disk prefix
    /// snapshots: `statedPassTokens` when explicitly configured (`> 0`), otherwise
    /// ``defaultChunkAlignment`` (`256`).
    public static func resolvedChunkAlignment(statedPassTokens: Int?) -> Int {
        if let stated = statedPassTokens, stated > 0 {
            return stated
        }
        return defaultChunkAlignment
    }

    /// Build a composite cache key from raw prefix token IDs and runtime parameters.
    public static func makeKey(
        artifactKey: String,
        inferenceRevision: String = Qwen4SessionState.inferenceRevision,
        kvQuantMode: Qwen4KVQuantMode,
        chunkWidth: Int?,
        prefixTokenIDs: [Int]
    ) -> Key {
        Key(
            artifactKey: artifactKey,
            inferenceRevision: inferenceRevision,
            kvQuantMode: kvQuantMode,
            chunkWidth: chunkWidth.map { Swift.max(0, $0) } ?? 0,
            prefixTokensSHA256: Qwen4SessionState.tokenSHA256(prefixTokenIDs))
    }

    /// Aligns a candidate prefix token count down to the prefill chunk grid
    /// (`chunkWidth`) so a saved prefix snapshot matches chunked prefill cleanly
    /// (`0` bit diffs on restore). Returns `nil` when the aligned prefix is
    /// shorter than `minimumTokens` or does not leave at least one suffix token.
    public static func alignedPrefixLength(
        prefixTokenCount: Int,
        promptTokenCount: Int,
        chunkWidth: Int?,
        minimumTokens: Int = defaultMinimumPrefixTokens
    ) -> Int? {
        guard promptTokenCount > 1 else { return nil }
        let floorMin = Swift.max(1, minimumTokens)
        let capped = Swift.min(prefixTokenCount, promptTokenCount - 1)
        guard capped >= floorMin else { return nil }
        if let width = chunkWidth, width > 0 {
            let aligned = (capped / width) * width
            guard aligned >= floorMin, aligned < promptTokenCount else { return nil }
            return aligned
        }
        return capped
    }

    public init(
        directory: URL,
        maxEntries: Int = defaultMaxEntries,
        maxTotalBytes: UInt64 = defaultMaxTotalBytes,
        minimumPrefixTokens: Int = defaultMinimumPrefixTokens
    ) throws {
        self.directory = directory.standardizedFileURL
        self.maxEntries = Swift.max(0, maxEntries)
        self.maxTotalBytes = maxTotalBytes
        self.minimumPrefixTokens = Swift.max(1, minimumPrefixTokens)
        self.index = IndexDocument(version: Self.indexVersion, nextAccessSequence: 1, entries: [])

        try FileManager.default.createDirectory(
            at: self.directory, withIntermediateDirectories: true)
        reconcileOnDiskLocked()
    }

    // MARK: - Introspection

    public var entryCount: Int {
        lock.withLock { index.entries.count }
    }

    public var totalBytes: UInt64 {
        lock.withLock { Self.sumBytes(index.entries) }
    }

    /// Cached keys ordered from least-recently-used (index 0) to most-recently-used (last).
    public var keysInLRUOrder: [Key] {
        lock.withLock {
            index.entries
                .sorted { $0.lastAccessSequence < $1.lastAccessSequence }
                .map(\.key)
        }
    }

    public func fileURL(for key: Key) -> URL {
        directory.appendingPathComponent(key.fileName, isDirectory: false)
    }

    /// Returns indexed metadata for `key` when present and its backing snapshot file
    /// exists on disk (reconciling missing files automatically).
    public func entryInfo(for key: Key) -> EntryInfo? {
        lock.withLock {
            guard let idx = index.entries.firstIndex(where: { $0.key == key }) else {
                return nil
            }
            let entry = index.entries[idx]
            let url = directory.appendingPathComponent(entry.fileName, isDirectory: false)
            if FileManager.default.fileExists(atPath: url.path) {
                return EntryInfo(
                    key: entry.key,
                    fileBytes: entry.fileBytes,
                    prefixTokenCount: entry.prefixTokenCount)
            }
            index.entries.remove(at: idx)
            try? persistIndexLocked()
            return nil
        }
    }

    /// Returns `true` when `key` is indexed and its backing snapshot file exists on disk.
    public func contains(key: Key) -> Bool {
        entryInfo(for: key) != nil
    }

    /// Validates the indexed `.q4prefix` snapshot for `key` against
    /// `expectedPrefixTokenIDs`, `container`, and `binding` without allocating
    /// GPU/MLX tensors (verifying regular file, header, magic, binding, geometry,
    /// `kvQuantMode`, payload SHA-256, and stored token IDs).
    ///
    /// If the backing file is missing, non-regular, truncated, corrupt, or
    /// mismatched, self-heals by unlinking the file and removing the index entry,
    /// then returns `nil`.
    public func validateSnapshot(
        for key: Key,
        expectedPrefixTokenIDs: [Int],
        container: Qwen4Container,
        binding: Qwen4SessionBinding,
        activationDType: DType = .bfloat16,
        rowDequantization: Qwen4RowDequantization = .scaleDType
    ) -> EntryInfo? {
        guard expectedPrefixTokenIDs.count >= minimumPrefixTokens else { return nil }
        guard key.inferenceRevision == Qwen4SessionState.inferenceRevision else { return nil }
        guard key.prefixTokensSHA256 == Qwen4SessionState.tokenSHA256(expectedPrefixTokenIDs) else {
            return nil
        }
        return lock.withLock {
            guard let idx = index.entries.firstIndex(where: { $0.key == key }) else {
                return nil
            }
            let entry = index.entries[idx]
            let url = directory.appendingPathComponent(entry.fileName, isDirectory: false)
            var st = Darwin.stat()
            guard Darwin.lstat(url.path, &st) == 0,
                (st.st_mode & S_IFMT) == S_IFREG,
                st.st_size > 0
            else {
                selfHealCorruptEntryLocked(at: idx, fileURL: url)
                return nil
            }
            do {
                let validated = try Qwen4SessionState.validate(
                    at: url,
                    container: container,
                    binding: binding,
                    activationDType: activationDType,
                    rowDequantization: rowDequantization,
                    kvQuantMode: key.kvQuantMode)
                guard validated.pendingTokenID == nil,
                    validated.consumedTokenIDs == expectedPrefixTokenIDs
                else {
                    selfHealCorruptEntryLocked(at: idx, fileURL: url)
                    return nil
                }
                if index.entries[idx].fileBytes != validated.fileBytes {
                    index.entries[idx].fileBytes = validated.fileBytes
                    try? persistIndexLocked()
                }
                return EntryInfo(
                    key: entry.key,
                    fileBytes: validated.fileBytes,
                    prefixTokenCount: entry.prefixTokenCount)
            } catch {
                selfHealCorruptEntryLocked(at: idx, fileURL: url)
                return nil
            }
        }
    }

    // MARK: - Save & Restore

    /// Persist a single-file `Qwen4SessionState` snapshot for `prefixTokenIDs`.
    ///
    /// Returns `nil` without modifying existing entries if `prefixTokenIDs.count <
    /// minimumPrefixTokens`, if the cache is disabled (`maxEntries == 0` or
    /// `maxTotalBytes == 0`), or if the snapshot itself exceeds `maxTotalBytes`.
    @discardableResult
    public func save(
        state: Qwen4ModelState,
        prefixTokenIDs: [Int],
        artifactKey: String,
        kvQuantMode: Qwen4KVQuantMode,
        chunkWidth: Int?,
        model: Qwen4Model,
        binding: Qwen4SessionBinding
    ) throws -> Qwen4SessionSnapshotSummary? {
        guard maxEntries > 0, maxTotalBytes > 0 else { return nil }
        guard prefixTokenIDs.count >= minimumPrefixTokens else { return nil }
        guard state.position == prefixTokenIDs.count else { return nil }

        let key = Self.makeKey(
            artifactKey: artifactKey,
            inferenceRevision: Qwen4SessionState.inferenceRevision,
            kvQuantMode: kvQuantMode,
            chunkWidth: chunkWidth,
            prefixTokenIDs: prefixTokenIDs)

        let minPayloadBytes =
            UInt64(Swift.max(0, state.residentBytes))
            &+ UInt64(prefixTokenIDs.count) &* 4
        guard minPayloadBytes <= maxTotalBytes else { return nil }

        return try lock.withLock {
            let stagingURL = directory.appendingPathComponent(
                ".stage.\(key.digest).\(UUID().uuidString).tmp", isDirectory: false)
            var committed = false
            defer {
                if !committed {
                    _ = Darwin.unlink(stagingURL.path)
                }
            }

            let summary = try Qwen4SessionState.snapshot(
                state: state,
                consumedTokenIDs: prefixTokenIDs,
                pendingTokenID: nil,
                turnCount: 0,
                model: model,
                binding: binding,
                to: stagingURL)

            guard summary.fileBytes <= maxTotalBytes else {
                // Single entry exceeds the entire disk quota: reject cleanly.
                return nil
            }

            // Remove any prior record for `key` (its file will be atomically replaced by rename).
            index.entries.removeAll { $0.key == key }

            // Strictly enforce `maxEntries` and `maxTotalBytes` against the exact file size
            // BEFORE moving the new snapshot into place.
            evictToFitLocked(
                additionalBytes: summary.fileBytes,
                additionalCount: 1,
                excludingKey: key)

            let finalURL = directory.appendingPathComponent(key.fileName, isDirectory: false)
            guard Darwin.rename(stagingURL.path, finalURL.path) == 0 else {
                throw StorageCoreError.posix(operation: "rename", path: finalURL.path, code: errno)
            }
            committed = true

            let now = Date()
            Self.touchModificationDate(finalURL, date: now)
            let seq = index.nextAccessSequence
            index.nextAccessSequence &+= 1
            index.entries.append(
                IndexEntry(
                    key: key,
                    fileName: key.fileName,
                    fileBytes: summary.fileBytes,
                    prefixTokenCount: prefixTokenIDs.count,
                    lastAccessSequence: seq,
                    lastAccessTimestamp: now.timeIntervalSince1970))
            try persistIndexLocked()
            return summary
        }
    }

    /// Restore a verified prefix state matching `key` and `expectedPrefixTokenIDs`.
    ///
    /// On hit, updates LRU recency and file mtime. On any corruption, truncation,
    /// SHA-256 failure, binding/geometry mismatch, or token mismatch, deletes the
    /// offending snapshot file and returns `nil` so the caller falls back cleanly
    /// to live prefill.
    public func restore(
        key: Key,
        expectedPrefixTokenIDs: [Int],
        model: Qwen4Model,
        binding: Qwen4SessionBinding
    ) -> Qwen4RestoredSession? {
        guard expectedPrefixTokenIDs.count >= minimumPrefixTokens else { return nil }
        guard key.inferenceRevision == Qwen4SessionState.inferenceRevision else { return nil }
        guard key.kvQuantMode == model.options.kvQuantMode else { return nil }
        guard key.prefixTokensSHA256 == Qwen4SessionState.tokenSHA256(expectedPrefixTokenIDs) else {
            return nil
        }

        return lock.withLock {
            guard let idx = index.entries.firstIndex(where: { $0.key == key }) else {
                return nil
            }
            let entry = index.entries[idx]
            let url = directory.appendingPathComponent(entry.fileName, isDirectory: false)
            guard FileManager.default.fileExists(atPath: url.path) else {
                index.entries.remove(at: idx)
                try? persistIndexLocked()
                return nil
            }

            let restored: Qwen4RestoredSession
            do {
                restored = try Qwen4SessionState.restore(
                    from: url, model: model, binding: binding)
            } catch {
                selfHealCorruptEntryLocked(at: idx, fileURL: url)
                return nil
            }

            guard restored.pendingTokenID == nil,
                restored.state.position == expectedPrefixTokenIDs.count,
                restored.consumedTokenIDs == expectedPrefixTokenIDs
            else {
                selfHealCorruptEntryLocked(at: idx, fileURL: url)
                return nil
            }

            let now = Date()
            Self.touchModificationDate(url, date: now)
            let seq = index.nextAccessSequence
            index.nextAccessSequence &+= 1
            index.entries[idx].lastAccessSequence = seq
            index.entries[idx].lastAccessTimestamp = now.timeIntervalSince1970
            try? persistIndexLocked()
            return restored
        }
    }

    /// Remove a single cached entry and its backing file if present.
    public func remove(key: Key) {
        lock.withLock {
            guard let idx = index.entries.firstIndex(where: { $0.key == key }) else { return }
            let url = directory.appendingPathComponent(index.entries[idx].fileName, isDirectory: false)
            _ = Darwin.unlink(url.path)
            index.entries.remove(at: idx)
            try? persistIndexLocked()
        }
    }

    /// Remove all cached snapshots and reset the index.
    public func clear() {
        lock.withLock {
            for entry in index.entries {
                let url = directory.appendingPathComponent(entry.fileName, isDirectory: false)
                _ = Darwin.unlink(url.path)
            }
            index.entries.removeAll()
            try? persistIndexLocked()
        }
    }

    // MARK: - Private Maintenance

    private func selfHealCorruptEntryLocked(at idx: Int, fileURL: URL) {
        _ = Darwin.unlink(fileURL.path)
        index.entries.remove(at: idx)
        try? persistIndexLocked()
    }

    private func evictToFitLocked(
        additionalBytes: UInt64,
        additionalCount: Int,
        excludingKey: Key?
    ) {
        var changed = false
        while true {
            var currentCount = 0
            var currentBytes: UInt64 = 0
            for entry in index.entries {
                if let excludingKey, entry.key == excludingKey { continue }
                currentCount += 1
                currentBytes &+= entry.fileBytes
            }
            let fitsCount = currentCount + additionalCount <= maxEntries
            let fitsBytes =
                currentBytes <= maxTotalBytes
                && additionalBytes <= maxTotalBytes - currentBytes
            if fitsCount && fitsBytes {
                break
            }
            // Pick the least-recently-used evictable entry.
            var victimIndex: Int?
            var victimSeq: UInt64 = .max
            for (i, entry) in index.entries.enumerated() {
                if let excludingKey, entry.key == excludingKey { continue }
                if victimIndex == nil || entry.lastAccessSequence < victimSeq {
                    victimIndex = i
                    victimSeq = entry.lastAccessSequence
                }
            }
            guard let victim = victimIndex else { break }
            let removed = index.entries.remove(at: victim)
            let url = directory.appendingPathComponent(removed.fileName, isDirectory: false)
            _ = Darwin.unlink(url.path)
            changed = true
        }
        if changed {
            try? persistIndexLocked()
        }
    }

    private func reconcileOnDiskLocked() {
        let indexURL = directory.appendingPathComponent(Self.indexFileName, isDirectory: false)
        var loaded = IndexDocument(version: Self.indexVersion, nextAccessSequence: 1, entries: [])
        var dirty = false

        if FileManager.default.fileExists(atPath: indexURL.path) {
            if let data = try? Data(contentsOf: indexURL),
                let decoded = try? JSONDecoder().decode(IndexDocument.self, from: data),
                decoded.version == Self.indexVersion
            {
                loaded = decoded
            } else {
                _ = Darwin.unlink(indexURL.path)
                dirty = true
            }
        }

        var validEntries = [IndexEntry]()
        var trackedFiles = Set<String>()
        var maxSeq: UInt64 = 0
        for var entry in loaded.entries {
            guard !entry.fileName.contains("/"),
                !entry.fileName.contains(".."),
                entry.fileName.hasSuffix(".\(Self.snapshotFileExtension)"),
                entry.prefixTokenCount >= minimumPrefixTokens
            else {
                dirty = true
                continue
            }
            let url = directory.appendingPathComponent(entry.fileName, isDirectory: false)
            guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
                let size = attrs[.size] as? NSNumber
            else {
                dirty = true
                continue
            }
            let actualBytes = size.uint64Value
            if actualBytes != entry.fileBytes {
                entry.fileBytes = actualBytes
                dirty = true
            }
            if !trackedFiles.insert(entry.fileName).inserted {
                dirty = true
                continue
            }
            maxSeq = Swift.max(maxSeq, entry.lastAccessSequence)
            validEntries.append(entry)
        }

        // Clean orphan `.tmp` files and untracked `.q4prefix` files so disk usage stays bounded.
        if let contents = try? FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: nil)
        {
            for item in contents {
                let name = item.lastPathComponent
                if name == Self.indexFileName { continue }
                if name.hasSuffix(".tmp") {
                    _ = Darwin.unlink(item.path)
                    continue
                }
                if name.hasSuffix(".\(Self.snapshotFileExtension)") && !trackedFiles.contains(name) {
                    _ = Darwin.unlink(item.path)
                    dirty = true
                }
            }
        }

        loaded.entries = validEntries
        if loaded.nextAccessSequence <= maxSeq {
            loaded.nextAccessSequence = maxSeq &+ 1
            dirty = true
        }
        index = loaded

        let countBefore = index.entries.count
        evictToFitLocked(additionalBytes: 0, additionalCount: 0, excludingKey: nil)
        if dirty || index.entries.count != countBefore {
            try? persistIndexLocked()
        }
    }

    private func persistIndexLocked() throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(index)

        let indexURL = directory.appendingPathComponent(Self.indexFileName, isDirectory: false)
        let tmpURL = directory.appendingPathComponent(
            ".\(Self.indexFileName).\(UUID().uuidString).tmp", isDirectory: false)
        let fd = Darwin.open(
            tmpURL.path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, S_IRUSR | S_IWUSR)
        guard fd >= 0 else {
            throw StorageCoreError.posix(operation: "open", path: tmpURL.path, code: errno)
        }
        var closed = false
        var renamed = false
        defer {
            if !closed { _ = Darwin.close(fd) }
            if !renamed { _ = Darwin.unlink(tmpURL.path) }
        }
        try data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress, raw.count > 0 else { return }
            var written = 0
            while written < raw.count {
                let n = Darwin.write(fd, base + written, raw.count - written)
                if n < 0 {
                    if errno == EINTR { continue }
                    throw StorageCoreError.posix(operation: "write", path: tmpURL.path, code: errno)
                }
                written += n
            }
        }
        if Darwin.close(fd) != 0 {
            let code = errno
            closed = true
            throw StorageCoreError.posix(operation: "close", path: tmpURL.path, code: code)
        }
        closed = true
        guard Darwin.rename(tmpURL.path, indexURL.path) == 0 else {
            throw StorageCoreError.posix(operation: "rename", path: indexURL.path, code: errno)
        }
        renamed = true
    }

    private static func sumBytes(_ entries: [IndexEntry]) -> UInt64 {
        entries.reduce(0) { $0 &+ $1.fileBytes }
    }

    private static func touchModificationDate(_ url: URL, date: Date) {
        try? FileManager.default.setAttributes([.modificationDate: date], ofItemAtPath: url.path)
    }
}

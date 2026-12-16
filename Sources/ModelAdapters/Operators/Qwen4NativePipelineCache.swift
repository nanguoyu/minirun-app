import CryptoKit
import Darwin
import Foundation
import Metal
import StorageCore

/// Disk-backed `MTLBinaryArchive` cache for compiled native Metal compute
/// pipelines, keyed by MSL source SHA-256, compile options signature, Metal
/// device name, and OS build (`kern.osversion`).
///
/// Cache misses compile normally and add the pipeline to the archive; calling
/// ``flush()`` atomically serializes dirty archives to disk via a sibling temp
/// file and `rename(2)`. Corrupt archives are deleted and rebuilt transparently,
/// and read-only or sandboxed cache paths degrade cleanly to in-memory
/// compilation without throwing.
final class Qwen4NativePipelineCache: @unchecked Sendable {
    let device: MTLDevice
    let label: String
    let cacheKey: String
    let archiveURL: URL?

    private let lock = NSLock()
    private let archive: MTLBinaryArchive?
    private let loadedFromDiskFlag: Bool
    private let corruptRecoveredFlag: Bool
    private var dirty = false
    private var addedCount = 0
    private var hitCount = 0
    private var missCount = 0
    private var serializedFlag = false

    struct Stats: Equatable, Sendable {
        let cacheKey: String
        let loadedFromDisk: Bool
        let corruptRecovered: Bool
        let serializedToDisk: Bool
        let hits: Int
        let misses: Int
    }

    var stats: Stats {
        lock.lock()
        defer { lock.unlock() }
        return Stats(
            cacheKey: cacheKey,
            loadedFromDisk: loadedFromDiskFlag,
            corruptRecovered: corruptRecoveredFlag,
            serializedToDisk: serializedFlag,
            hits: hitCount,
            misses: missCount)
    }

    /// Default cache directory under the user's Caches directory.
    static func defaultDirectory() -> URL? {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first?
            .appendingPathComponent("minirun-metal-pipelines", isDirectory: true)
    }

    /// Current OS build identifier (`kern.osversion`), falling back to
    /// `ProcessInfo.processInfo.operatingSystemVersionString`.
    static func currentOSBuild() -> String {
        if let build = Sysctl.string("kern.osversion"), !build.isEmpty {
            return build
        }
        return ProcessInfo.processInfo.operatingSystemVersionString
    }

    /// Computes a deterministic SHA-256 key over the MSL source, compile
    /// signature, Metal device name, and OS build.
    static func computeKey(
        source: String,
        compileSignature: String,
        deviceName: String,
        osBuild: String = currentOSBuild()
    ) -> String {
        var hasher = CryptoKit.SHA256()
        func feed(_ value: String) {
            var length = UInt64(value.utf8.count).littleEndian
            withUnsafeBytes(of: &length) { hasher.update(bufferPointer: $0) }
            hasher.update(data: Data(value.utf8))
        }
        feed("qwen4-mtl-binarchive-v1")
        feed(source)
        feed(compileSignature)
        feed(deviceName)
        feed(osBuild)
        let digest = hasher.finalize()
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    init(
        device: MTLDevice,
        label: String,
        source: String,
        compileSignature: String,
        cacheDirectory: URL? = nil,
        osBuild: String = currentOSBuild()
    ) {
        self.device = device
        self.label = label
        let key = Self.computeKey(
            source: source,
            compileSignature: compileSignature,
            deviceName: device.name,
            osBuild: osBuild)
        self.cacheKey = key

        let baseDir = cacheDirectory ?? Self.defaultDirectory()
        let url = baseDir?.appendingPathComponent("\(label)-\(key.prefix(24)).binarchive")
        self.archiveURL = url

        var opened: MTLBinaryArchive?
        var fromDisk = false
        var recovered = false

        if let url, FileManager.default.fileExists(atPath: url.path) {
            let desc = MTLBinaryArchiveDescriptor()
            desc.url = url
            if let existing = try? device.makeBinaryArchive(descriptor: desc) {
                opened = existing
                fromDisk = true
            } else {
                // Corrupt, truncated, or incompatible archive: drop it and rebuild.
                try? FileManager.default.removeItem(at: url)
                recovered = true
            }
        }
        if opened == nil {
            let emptyDesc = MTLBinaryArchiveDescriptor()
            emptyDesc.url = nil
            opened = try? device.makeBinaryArchive(descriptor: emptyDesc)
        }
        self.archive = opened
        self.loadedFromDiskFlag = fromDisk
        self.corruptRecoveredFlag = recovered
    }

    deinit {
        flush()
    }

    /// Creates a compute pipeline state for `function`, hitting the binary
    /// archive when present and recording misses into the archive for the next
    /// ``flush()``.
    func makeComputePipelineState(function: MTLFunction) throws -> MTLComputePipelineState {
        lock.lock()
        let archive = self.archive
        let canHit = archive != nil && (loadedFromDiskFlag || addedCount > 0)
        lock.unlock()

        guard let archive else {
            lock.lock()
            missCount += 1
            lock.unlock()
            return try device.makeComputePipelineState(function: function)
        }

        let desc = MTLComputePipelineDescriptor()
        desc.computeFunction = function
        desc.binaryArchives = [archive]

        if canHit,
            let pipeline = try? device.makeComputePipelineState(
                descriptor: desc, options: [.failOnBinaryArchiveMiss], reflection: nil)
        {
            lock.lock()
            hitCount += 1
            lock.unlock()
            return pipeline
        }

        let pipeline = try device.makeComputePipelineState(
            descriptor: desc, options: [], reflection: nil)

        lock.lock()
        missCount += 1
        do {
            try archive.addComputePipelineFunctions(descriptor: desc)
            addedCount += 1
            dirty = true
        } catch {
            // Non-fatal: pipeline compiled cleanly even if archive rejected it.
        }
        lock.unlock()
        return pipeline
    }

    /// Atomically serializes the binary archive to disk if new pipelines were
    /// added since it was loaded. Best-effort: never throws under read-only or
    /// sandboxed paths.
    func flush() {
        lock.lock()
        guard dirty, let archive, let url = archiveURL else {
            lock.unlock()
            return
        }
        let dir = url.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let tmpURL = dir.appendingPathComponent(".\(url.lastPathComponent).tmp.\(UUID().uuidString)")
            do {
                try archive.serialize(to: tmpURL)
                if Darwin.rename(tmpURL.path, url.path) == 0 {
                    dirty = false
                    serializedFlag = true
                } else {
                    try? FileManager.default.removeItem(at: tmpURL)
                }
            } catch {
                try? FileManager.default.removeItem(at: tmpURL)
            }
        } catch {
            // Read-only or unwritable cache directory: degrade gracefully.
        }
        lock.unlock()
    }
}

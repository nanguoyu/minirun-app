import Darwin
import Foundation

/// Drops a folder's files from the file cache, for a measurement that must
/// read from storage: each regular file is mapped read-only and its pages
/// invalidated (`msync(MS_INVALIDATE)`), which needs no privilege beyond
/// reading the file and touches nothing else on the machine. The pages
/// resident before and after are counted with `mincore`, so a record says
/// whether the cache was in fact cold rather than assuming it.
public struct FileCacheEviction: Codable, Equatable, Sendable {
    public var files: Int
    public var bytes: UInt64
    /// Bytes of the files' pages resident in memory before and after.
    public var residentBytesBefore: UInt64
    public var residentBytesAfter: UInt64

    /// Evicts every regular file under `directory`, at any depth, links
    /// followed to their files.
    public static func evict(directory: URL) throws -> FileCacheEviction {
        var paths = [String]()
        if let walk = FileManager.default.enumerator(atPath: directory.path) {
            while let relative = walk.nextObject() as? String {
                paths.append(directory.appendingPathComponent(relative).path)
            }
        }
        var result = FileCacheEviction(files: 0, bytes: 0, residentBytesBefore: 0, residentBytesAfter: 0)
        for path in paths.sorted() {
            let descriptor = open(path, O_RDONLY)
            guard descriptor >= 0 else { continue }
            defer { close(descriptor) }
            var status = stat()
            guard fstat(descriptor, &status) == 0, (status.st_mode & S_IFMT) == S_IFREG,
                status.st_size > 0
            else { continue }
            let length = Int(status.st_size)
            guard let base = mmap(nil, length, PROT_READ, MAP_SHARED, descriptor, 0),
                base != MAP_FAILED
            else {
                throw CocoaError(.fileReadUnknown, userInfo: [NSFilePathErrorKey: path])
            }
            defer { munmap(base, length) }
            result.files += 1
            result.bytes += UInt64(length)
            result.residentBytesBefore += resident(base, length)
            _ = msync(base, length, MS_INVALIDATE)
            result.residentBytesAfter += resident(base, length)
        }
        return result
    }

    /// Bytes of the mapping at `base` resident in memory.
    static func resident(_ base: UnsafeMutableRawPointer, _ length: Int) -> UInt64 {
        let page = Int(vm_page_size)
        let pages = (length + page - 1) / page
        var vector = [CChar](repeating: 0, count: pages)
        guard mincore(base, length, &vector) == 0 else { return 0 }
        let count = vector.reduce(0) { $0 + (($1 & CChar(MINCORE_INCORE)) != 0 ? 1 : 0) }
        return UInt64(count) * UInt64(page)
    }
}

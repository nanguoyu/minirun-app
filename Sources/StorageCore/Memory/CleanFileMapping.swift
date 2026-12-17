import Darwin
import Foundation

/// Clean read-only file-backed mappings of resident weights (`PROT_READ`,
/// `MAP_SHARED`): their pages are the file's, not the process's, so the
/// system counts them outside the process's footprint and may drop them
/// under pressure and read them back from the file when they are touched.
///
/// One array is one contiguous range of memory. A tensor stored whole in a
/// stream file is mapped as it lies. An array assembled from several stored
/// pieces (a merged projection's packed rows, a tiled head's sub-regions) is
/// *stitched*: a range of address space is reserved, and each piece's file
/// pages are mapped at their place in it (`MAP_FIXED`), so the array reads
/// the file's bytes in the order it needs them without a copy.
///
/// A piece can be placed only in whole pages: its offset in the file and its
/// length are multiples of the page size. ``stitchable(_:pageSize:)`` is the
/// one rule that decides, used by loaders and residency censuses alike so
/// memory plans price exactly what loaders map.
public enum CleanFileMapping {
    /// One stored piece of an array: `bytes` at `offset` of one file.
    public struct Segment: Equatable, Sendable {
        public var offset: UInt64
        public var bytes: Int

        public init(offset: UInt64, bytes: Int) {
            self.offset = offset
            self.bytes = bytes
        }
    }

    /// The running system's page size (16 KiB on Apple silicon, macOS and
    /// iOS alike).
    public static var pageSize: Int { Int(vm_page_size) }

    /// Whether `directory` is confirmed to live on a local, internal,
    /// non-removable volume (ADR 0001 / Spec 4.5). Only such containers may
    /// use read-only file-backed `mmap` for pinned weights; removable or
    /// external storage always uses bounded `pread`.
    public static func isInternalNonRemovableStorage(_ directory: URL) -> Bool {
        guard directory.isFileURL else { return false }
        guard
            let values = try? directory.resourceValues(forKeys: [
                .volumeIsInternalKey, .volumeIsRemovableKey, .volumeIsLocalKey,
            ])
        else { return false }
        return values.volumeIsInternal == true
            && values.volumeIsRemovable == false
            && values.volumeIsLocal == true
    }

    /// Whether `segments`, laid back to back, can be one clean mapping: at
    /// least one, and each starting on a page of its file and whole pages
    /// long. The array's bytes are then exactly the mapping's.
    public static func stitchable(_ segments: [Segment], pageSize: Int = pageSize) -> Bool {
        guard pageSize > 0, !segments.isEmpty else { return false }
        let page = UInt64(pageSize)
        return segments.allSatisfy {
            $0.bytes >= pageSize && $0.bytes % pageSize == 0 && $0.offset % page == 0
                && off_t(exactly: $0.offset) != nil
        }
    }

    /// `segments` of the file open as `descriptor`, mapped read-only back to
    /// back into one range; nil when they are not ``stitchable(_:pageSize:)``
    /// or the system refuses a mapping (nothing is left mapped then). The
    /// caller unmaps the whole range (``unmap(_:byteCount:)``) when done.
    /// The mapping outlives the descriptor.
    ///
    /// Throws when a segment runs past the end of the file: a mapped page
    /// beyond it would stop the process (`SIGBUS`) when first read, so the
    /// manifest is refused here instead.
    public static func map(
        descriptor: Int32, segments: [Segment], pageSize: Int = pageSize
    ) throws -> (pointer: UnsafeMutableRawPointer, byteCount: Int)? {
        guard stitchable(segments, pageSize: pageSize) else { return nil }
        var status = stat()
        guard fstat(descriptor, &status) == 0 else {
            throw StorageCoreError.posix(operation: "fstat", path: "a mapped weight file", code: errno)
        }
        guard status.st_size >= 0 else {
            throw StorageCoreError.invalidArgument("mapped weight file reports negative size")
        }
        let fileBytes = UInt64(status.st_size)
        var total = 0
        for segment in segments {
            let end = segment.offset.addingReportingOverflow(UInt64(segment.bytes))
            guard !end.overflow, end.partialValue <= fileBytes else {
                throw StorageCoreError.invalidArgument(
                    "\(segment.bytes) B at offset \(segment.offset) run past the end of a "
                        + "\(fileBytes) B weight file")
            }
            let nextTotal = total.addingReportingOverflow(segment.bytes)
            guard !nextTotal.overflow else {
                throw StorageCoreError.invalidArgument("mapped segment byte total overflows Int")
            }
            total = nextTotal.partialValue
        }
        if segments.count == 1 {
            guard
                let mapped = mmap(
                    nil, total, PROT_READ, MAP_SHARED, descriptor, off_t(segments[0].offset)),
                mapped != MAP_FAILED
            else { return nil }
            return (mapped, total)
        }
        // Reserve the whole range, then put each piece's pages in place.
        guard
            let base = mmap(nil, total, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0),
            base != MAP_FAILED
        else { return nil }
        var position = 0
        for segment in segments {
            let target = base + position
            guard
                let placed = mmap(
                    target, segment.bytes, PROT_READ, MAP_SHARED | MAP_FIXED, descriptor,
                    off_t(segment.offset)),
                placed != MAP_FAILED, placed == target
            else {
                _ = munmap(base, total)
                return nil
            }
            position += segment.bytes
        }
        return (base, total)
    }

    /// Gives back a range ``map(descriptor:segments:pageSize:)`` returned.
    public static func unmap(_ pointer: UnsafeMutableRawPointer, byteCount: Int) {
        _ = munmap(pointer, byteCount)
    }
}

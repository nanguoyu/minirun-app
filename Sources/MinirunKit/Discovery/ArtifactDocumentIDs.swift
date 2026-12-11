import Darwin
import Foundation

/// Document IDs, assigned before a file's identity is recorded.
///
/// On iOS, in a Documents folder an App exposes (`UIFileSharingEnabled`,
/// `LSSupportsOpeningDocumentsInPlace`, as Minirun does), the system gives
/// every visible file a document ID a few seconds after it is written: it sets
/// `UF_TRACKED` (0x40), and that moves the file's status-change time once,
/// with the modification time unchanged. The owner's iPhone 16 Pro (iOS
/// 27.2.1) did it 5.6 s after each write, and never again in the ten minutes
/// that followed or across a trip to the background. A record taken in those
/// seconds is contradicted by the next scan, because the status-change time is
/// part of the identity a record keeps, and the copy reads *Not verified*.
///
/// A file's first bookmark assigns its document ID at once and moves the
/// status-change time then; later bookmarks, and the system's own pass, find
/// the ID there and move nothing (same device, and the simulator). So every
/// capture of an identity *for a record* asks for the ID first, and the
/// record holds the status-change time the file keeps. Validation never asks:
/// it compares, and a validation that changed what it compares would
/// contradict every record taken before this existed.
///
/// macOS assigns nothing this way (a bookmark leaves the flag and the
/// status-change time alone), so off iOS this is a no-op by construction.
/// Records of files the system never tracks are unaffected too: without the
/// Documents keys the device flagged nothing, not even on a bookmark.
/// See `docs/experiments/2026-12-08-document-ids-and-recorded-identity.md`.
enum ArtifactDocumentIDs {
    /// Give the regular file open as `descriptor` a document ID, if the
    /// platform assigns them and the file has none yet. Returns why it could
    /// not be done, for the report, or nil. Never throws: a file left without
    /// an ID is recorded exactly as it was before this existed.
    static func assign(to descriptor: Int32, path: String) -> String? {
        #if os(iOS)
            var status = stat()
            // `identity(of:)` reports a failed `fstat` itself, by name.
            guard fstat(descriptor, &status) == 0,
                status.st_mode & S_IFMT == S_IFREG,
                status.st_flags & UInt32(UF_TRACKED) == 0
            else { return nil }
            // The object this descriptor holds, by the name the kernel has for
            // it now. If the name moved to another object in between, that
            // object gets the ID and this one is recorded as before; the
            // identity read afterwards comes from the descriptor either way.
            var buffer = [CChar](repeating: 0, count: Int(MAXPATHLEN))
            guard fcntl(descriptor, F_GETPATH, &buffer) == 0 else {
                return "no document ID: the open file has no path (\(String(cString: strerror(errno))))"
            }
            let url = URL(fileURLWithPath: String(cString: buffer))
            do {
                _ = try url.bookmarkData()
            } catch {
                return "no document ID: \(error.localizedDescription)"
            }
            return nil
        #else
            return nil
        #endif
    }
}

extension ArtifactFilesystemEvidence {
    /// The identity a record keeps: the file's document ID is asked for first
    /// (``ArtifactDocumentIDs``), then the identity is read from the same
    /// descriptor. Every place that captures an identity *to record it* goes
    /// through here; comparisons against a stored identity use
    /// ``identity(of:path:expectedDirectory:)``, which changes nothing.
    static func identityForRecord(
        of descriptor: Int32, path: String, documentIDNotes: inout [String: String]
    ) throws -> ArtifactFilesystemIdentity {
        if let note = ArtifactDocumentIDs.assign(to: descriptor, path: path) {
            documentIDNotes[path] = note
        }
        return try identity(of: descriptor, path: path, expectedDirectory: false)
    }
}

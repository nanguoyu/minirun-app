import Darwin

/// Read-only process physical disk I/O telemetry via Darwin's
/// `proc_pid_rusage(RUSAGE_INFO_V4)`.
///
/// Reports cumulative physical bytes read from storage by this process
/// (`ri_diskio_bytesread`), distinguishing actual NAND reads from OS file
/// cache hits. Returns `nil` on platforms without `proc_pid_rusage` or if
/// the syscall fails.
public enum ProcessDiskIO {
    /// Cumulative physical bytes read from disk by the current process, or
    /// `nil` when unavailable on this platform.
    public static func bytesRead() -> UInt64? {
        #if os(macOS)
            var info = rusage_info_v4()
            let status = withUnsafeMutablePointer(to: &info) { ptr in
                ptr.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { rebound in
                    proc_pid_rusage(getpid(), RUSAGE_INFO_V4, rebound)
                }
            }
            guard status == 0 else { return nil }
            return info.ri_diskio_bytesread
        #else
            return nil
        #endif
    }

    /// Monotonic non-negative delta between an earlier and a later
    /// ``bytesRead()`` sample, saturating at `0` if the counter ever went
    /// backwards.
    public static func delta(from start: UInt64?, to end: UInt64?) -> UInt64? {
        guard let start, let end else { return nil }
        return end >= start ? end - start : 0
    }
}

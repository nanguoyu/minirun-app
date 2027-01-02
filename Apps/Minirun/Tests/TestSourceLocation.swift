import Foundation

private final class _MinirunTestSourceAnchor {}

/// Resolves `#filePath` to a real file URL on disk, including when prefix
/// mapping compiles cached objects with the canonical `/^wt/` worktree prefix.
func testSourceURL(_ filePath: StaticString = #filePath) -> URL {
    let raw = "\(filePath)"
    let relative: String
    if raw.hasPrefix("/^wt/") {
        relative = String(raw.dropFirst("/^wt/".count))
    } else if raw.hasPrefix("/^wtl/") {
        relative = String(raw.dropFirst("/^wtl/".count))
    } else {
        return URL(fileURLWithPath: raw)
    }
    let root = resolveMinirunRepositoryRoot(for: raw)
    return root.appendingPathComponent(relative)
}

private func resolveMinirunRepositoryRoot(for rawPath: String) -> URL {
    let fm = FileManager.default

    if let envRoot = ProcessInfo.processInfo.environment["MINIRUN_WORKTREE_ROOT"],
        !envRoot.isEmpty
    {
        return URL(fileURLWithPath: envRoot).standardizedFileURL
    }

    let bundle = Bundle(for: _MinirunTestSourceAnchor.self)
    if let plistRoot = bundle.object(forInfoDictionaryKey: "MinirunRepositoryRoot") as? String,
        !plistRoot.isEmpty,
        !plistRoot.contains("$(")
    {
        let candidate = URL(fileURLWithPath: plistRoot).standardizedFileURL
        if fm.fileExists(atPath: candidate.appendingPathComponent("Package.swift").path) {
            return candidate
        }
    }

    var current = bundle.bundleURL.standardizedFileURL
    while true {
        if fm.fileExists(atPath: current.appendingPathComponent("Package.swift").path) {
            return current
        }
        for candidateName in ["minirun", "minirun-app"] {
            let nested = current.appendingPathComponent(candidateName)
            if fm.fileExists(atPath: nested.appendingPathComponent("Package.swift").path) {
                return nested
            }
        }
        let parent = current.deletingLastPathComponent()
        if parent.path == current.path {
            break
        }
        current = parent
    }

    let thisFile = "\(#filePath)"
    if !thisFile.hasPrefix("/^wt/"), !thisFile.hasPrefix("/^wtl/") {
        var sourceDir = URL(fileURLWithPath: thisFile).standardizedFileURL.deletingLastPathComponent()
        while true {
            if fm.fileExists(atPath: sourceDir.appendingPathComponent("Package.swift").path) {
                return sourceDir
            }
            let parent = sourceDir.deletingLastPathComponent()
            if parent.path == sourceDir.path {
                break
            }
            sourceDir = parent
        }
    }

    let cwd = URL(fileURLWithPath: fm.currentDirectoryPath).standardizedFileURL
    if fm.fileExists(atPath: cwd.appendingPathComponent("Package.swift").path) {
        return cwd
    }

    preconditionFailure(
        "Could not resolve worktree root for prefix-mapped path '\(rawPath)' "
            + "(bundle='\(bundle.bundleURL.path)', cwd='\(cwd.path)'). "
            + "Set MINIRUN_WORKTREE_ROOT to the repository checkout root."
    )
}

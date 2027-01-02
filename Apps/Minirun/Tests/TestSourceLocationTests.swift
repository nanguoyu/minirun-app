import Foundation
import XCTest

final class TestSourceLocationTests: XCTestCase {

    func testResolvesPrefixMappedPackageManifest() {
        let manifest = testSourceURL("/^wt/Package.swift")
        XCTAssertTrue(
            FileManager.default.fileExists(atPath: manifest.path),
            "expected Package.swift at resolved path \(manifest.path)"
        )
        XCTAssertEqual(manifest.lastPathComponent, "Package.swift")
    }

    func testResolvesCurrentSourceFile() {
        let current = testSourceURL()
        XCTAssertTrue(
            FileManager.default.fileExists(atPath: current.path),
            "expected current test file at \(current.path)"
        )
        XCTAssertEqual(current.lastPathComponent, "TestSourceLocationTests.swift")
    }

    func testPassesThroughUnmappedPath() {
        let path: StaticString = "/tmp/minirun-app-test-source-passthrough.swift"
        XCTAssertEqual(testSourceURL(path).path, "/tmp/minirun-app-test-source-passthrough.swift")
    }
}

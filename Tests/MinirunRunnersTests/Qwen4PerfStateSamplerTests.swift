#if os(macOS)
    import Foundation
    import XCTest

    /// The sampler reads IOReport without root and closes one interval a
    /// mark, each with the GPU's states.
    final class Qwen4PerfStateSamplerTests: XCTestCase {
        func testEachMarkClosesAnIntervalWithTheGPUsStates() throws {
            let out = FileManager.default.temporaryDirectory
                .appendingPathComponent("perf-states-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: out) }
            let sampler = Qwen4PerfStateSampler(output: out)
            sampler.mark("before")
            sampler.begin()
            for index in 0..<3 {
                // The first mark returns once its sample is taken.
                sampler.mark("probe", waits: index == 0)
                if index == 0 { XCTAssertEqual(sampler.closed.map(\.pass), ["start"]) }
                Thread.sleep(forTimeInterval: 0.03)
            }
            let lines = sampler.finish()
            sampler.mark("after", waits: true)
            let data = try Data(contentsOf: out.appendingPathComponent("perf-states.json"))
            let output = try JSONDecoder().decode(Qwen4PerfStateSampler.Output.self, from: data)
            XCTAssertNil(output.error, lines.joined(separator: "\n"))
            // The start to the first mark, three marks and nothing before
            // the start or after the finish.
            XCTAssertEqual(output.intervals.map(\.pass), ["start"] + Array(repeating: "probe", count: 3))
            XCTAssertEqual(sampler.closed.map(\.pass), output.intervals.map(\.pass))
            for interval in output.intervals.dropFirst() {
                XCTAssertGreaterThan(interval.end - interval.begin, 0.02)
                XCTAssertTrue(interval.states.keys.contains { $0.hasPrefix("GPU Stats/") }, "\(interval.states.keys)")
                XCTAssertNotNil(interval.gpuActiveShare)
            }
            print(lines.joined(separator: "\n"))
            print(output.frequencyTables, output.energyUnits)
            print(output.intervals.last?.states.filter { $0.key.hasPrefix("GPU") } ?? [:])
        }
    }
#endif

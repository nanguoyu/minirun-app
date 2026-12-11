import XCTest

@testable import MinirunApp

final class IOSAccessibilitySemanticsTests: XCTestCase {
    func testLayerProgressUsesOneBasedProductIndices() {
        let cells = [
            cell(index: 0, status: .done),
            cell(index: 1, status: .computing),
            cell(index: 2, status: .staged),
        ]

        XCTAssertEqual(LayerLadderAccessibility.completedCount(in: cells), 1)
        // The caption names the layer being computed, one-based, and the bar
        // speaks how many are done, with the word "layers" in both.
        XCTAssertEqual(LayerLadderAccessibility.caption(for: cells), "Layer 2 of 3")
        XCTAssertEqual(LayerLadderAccessibility.spokenValue(for: cells), "1 of 3 layers")
        XCTAssertTrue(LayerLadderAccessibility.tooltip(for: cells[1]).hasPrefix("Layer 2, "))
        XCTAssertFalse(LayerLadderAccessibility.caption(for: cells)?.contains("Layer 1 of 3") ?? true)
    }

    func testLayerProgressNamesAStagedLayerWhenNoLayerIsComputing() {
        let cells = [
            cell(index: 0, status: .done),
            cell(index: 1, status: .staged),
            cell(index: 2, status: .pending),
        ]

        XCTAssertNil(LayerLadderAccessibility.caption(for: cells))
        XCTAssertEqual(LayerLadderAccessibility.spokenValue(for: cells), "1 of 3 layers")
    }

    func testSharedMemoryPresetsDoNotLayerASelectionOutlineOverANativeButton() throws {
        let appRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let source = try String(
            contentsOf: appRoot.appendingPathComponent("Sources/Screens/MemoryDialView.swift"),
            encoding: .utf8)

        let presetSection = try XCTUnwrap(
            source.range(
                from: "private func presetButton(",
                through: "// MARK: Notice"))
        let presetSource = String(source[presetSection])

        // Text buttons: the selection is the accent, the weight and the
        // selected trait, never a box or a check mark.
        XCTAssertTrue(presetSource.contains(".buttonStyle(.borderless)"))
        XCTAssertTrue(presetSource.contains(".accessibilityAddTraits(isSelected ? .isSelected : [])"))
        XCTAssertFalse(presetSource.contains("Image(systemName: \"checkmark\")"))
        XCTAssertFalse(presetSource.contains(".buttonStyle(.bordered)"))
        XCTAssertFalse(presetSource.contains(".background("))
    }

    private func cell(index: Int, status: LayerCell.Status) -> LayerCell {
        LayerCell(
            index: index,
            status: status,
            storedBytes: 1,
            widenedBytes: 2,
            wallSeconds: nil,
            wasStaged: status == .staged)
    }
}

private extension String {
    func range(from start: String, through end: String) -> Range<String.Index>? {
        guard let lower = range(of: start)?.lowerBound,
              let upper = range(of: end, range: lower..<endIndex)?.upperBound else {
            return nil
        }
        return lower..<upper
    }
}

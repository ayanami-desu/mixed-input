import Foundation
import XCTest
@testable import MixedCore

final class CandidateGridVirtualizationTests: XCTestCase {
    func testPoolCapacityFormula() {
        XCTAssertEqual(CandidateGridVirtualization.poolCapacity(maxVisibleGridRows: 4), 6)
        XCTAssertEqual(CandidateGridVirtualization.poolCapacity(maxVisibleGridRows: 4, overscanRows: 1), 6)
        XCTAssertEqual(CandidateGridVirtualization.poolCapacity(maxVisibleGridRows: 4, overscanRows: 0), 4)
        XCTAssertEqual(CandidateGridVirtualization.poolCapacity(maxVisibleGridRows: 0, overscanRows: 1), 3)
        XCTAssertEqual(CandidateGridVirtualization.poolCapacity(maxVisibleGridRows: 4, overscanRows: -2), 4)
    }

    func testEmptyAndInvalidInputsReturnEmptyRange() {
        XCTAssertEqual(
            CandidateGridVirtualization.visibleRowRange(
                visibleMinY: 0,
                visibleHeight: 112,
                rowHeight: 28,
                gridRowCount: 0
            ),
            0..<0
        )
        XCTAssertEqual(
            CandidateGridVirtualization.visibleRowRange(
                visibleMinY: 0,
                visibleHeight: 112,
                rowHeight: 28,
                gridRowCount: -3
            ),
            0..<0
        )
        XCTAssertEqual(
            CandidateGridVirtualization.visibleRowRange(
                visibleMinY: 0,
                visibleHeight: 112,
                rowHeight: 0,
                gridRowCount: 10
            ),
            0..<0
        )
    }

    func testShortListsClampCleanly() {
        for count in 1...4 {
            let range = CandidateGridVirtualization.visibleRowRange(
                visibleMinY: 0,
                visibleHeight: Double(count) * 28.0,
                rowHeight: 28.0,
                gridRowCount: count,
                overscanRows: 1,
                maxMaterializedRows: 6
            )
            XCTAssertEqual(range, 0..<count, "Short grid of \(count) rows should materialize exactly 0..<\(count)")
        }
    }

    func testTwoHundredTenCandidatesVisibleRowRangeAndBoundedPoolInvariant() {
        let totalCandidates = 210
        let pageSize = 7
        let maxVisibleGridRows = 4
        let rowHeight = 28.0
        let metrics = CandidateGridMetrics.computeAdaptiveColumns(
            totalCandidates: totalCandidates,
            columns: pageSize,
            firstRowCount: pageSize,
            columnNaturalWidths: Array(repeating: 44.0, count: pageSize),
            rowHeight: rowHeight,
            maxVisibleGridRows: maxVisibleGridRows
        )

        XCTAssertEqual(metrics.gridRowCount, 29)
        XCTAssertEqual(metrics.visibleGridRows, maxVisibleGridRows)
        let poolCapacity = CandidateGridVirtualization.poolCapacity(maxVisibleGridRows: maxVisibleGridRows)
        XCTAssertEqual(poolCapacity, 6)
        XCTAssertEqual(poolCapacity * pageSize, 42)

        // Top of scroll: rows 0..3 visible + 1 overscan below => 0..<5
        XCTAssertEqual(
            CandidateGridVirtualization.visibleRowRange(
                visibleMinY: 0,
                visibleHeight: metrics.viewportHeight,
                rowHeight: rowHeight,
                gridRowCount: metrics.gridRowCount,
                overscanRows: 1,
                maxMaterializedRows: poolCapacity
            ),
            0..<5
        )

        // Middle row-aligned: rows 2..5 visible + 1 overscan above & below => 1..<7 (6 rows)
        XCTAssertEqual(
            CandidateGridVirtualization.visibleRowRange(
                visibleMinY: 2.0 * rowHeight,
                visibleHeight: metrics.viewportHeight,
                rowHeight: rowHeight,
                gridRowCount: metrics.gridRowCount,
                overscanRows: 1,
                maxMaterializedRows: poolCapacity
            ),
            1..<7
        )

        // Bottom of scroll: rows 25..28 visible + 1 overscan above => 24..<29 (5 rows)
        let maxOriginY = metrics.documentHeight - metrics.viewportHeight
        XCTAssertEqual(
            CandidateGridVirtualization.visibleRowRange(
                visibleMinY: maxOriginY,
                visibleHeight: metrics.viewportHeight,
                rowHeight: rowHeight,
                gridRowCount: metrics.gridRowCount,
                overscanRows: 1,
                maxMaterializedRows: poolCapacity
            ),
            24..<29
        )

        // Sweep every 1pt across rubber-band overscroll and fractional offsets:
        // - Materialized row count must NEVER exceed maxVisibleGridRows + 2 (6 rows, 42 grid cells)
        // - Every row intersecting the clamped viewport must be present in the materialized range
        for yInt in stride(from: -56, through: Int(metrics.documentHeight) + 56, by: 1) {
            let y = Double(yInt)
            let range = CandidateGridVirtualization.visibleRowRange(
                visibleMinY: y,
                visibleHeight: metrics.viewportHeight,
                rowHeight: rowHeight,
                gridRowCount: metrics.gridRowCount,
                overscanRows: 1,
                maxMaterializedRows: poolCapacity
            )
            XCTAssertLessThanOrEqual(
                range.count,
                poolCapacity,
                "Materialized grid rows (\(range.count)) must never exceed pool capacity (\(poolCapacity)) at y=\(y)"
            )
            XCTAssertLessThanOrEqual(range.count * pageSize, 42)
            XCTAssertGreaterThanOrEqual(range.lowerBound, 0)
            XCTAssertLessThanOrEqual(range.upperBound, metrics.gridRowCount)

            let clampedY = min(max(0.0, y), maxOriginY)
            let firstIntersecting = Int(floor(clampedY / rowHeight))
            let lastIntersecting = min(
                metrics.gridRowCount - 1,
                Int(ceil((clampedY + metrics.viewportHeight) / rowHeight)) - 1
            )
            XCTAssertLessThanOrEqual(range.lowerBound, firstIntersecting, "Must cover first intersecting row at y=\(y)")
            XCTAssertGreaterThanOrEqual(range.upperBound - 1, lastIntersecting, "Must cover last intersecting row at y=\(y)")
        }
    }

    func testCandidateWindowControllerUsesBoundedVirtualizedRowPool() throws {
        let root = PropertyTestHelpers.repoRootURL().appendingPathComponent("macos/Sources/MixedInputApp")
        let src = try [
            "CandidateWindowController.swift",
            "CandidateWindowController+ExpandedGrid.swift",
        ].map { try String(contentsOf: root.appendingPathComponent($0), encoding: .utf8) }.joined(separator: "\n")

        XCTAssertTrue(
            src.contains("CandidateGridVirtualization.poolCapacity("),
            "CandidateWindowController must size the expanded grid row pool via CandidateGridVirtualization.poolCapacity"
        )
        XCTAssertTrue(
            src.contains("CandidateGridVirtualization.visibleRowRange("),
            "CandidateWindowController must compute visible grid rows via CandidateGridVirtualization.visibleRowRange"
        )
        XCTAssertTrue(
            src.contains("expandedTopCellPool"),
            "CandidateWindowController must maintain a persistent 7-slot expandedTopCellPool"
        )
        XCTAssertTrue(
            src.contains("expandedGridRowPool"),
            "CandidateWindowController must maintain a persistent bounded expandedGridRowPool"
        )
        XCTAssertTrue(
            src.contains("postsBoundsChangedNotifications = true"),
            "Expanded scroll view clip view must post bounds changed notifications for row virtualization"
        )
        XCTAssertTrue(
            src.contains("boundsDidChangeNotification"),
            "CandidateWindowController must observe NSView.boundsDidChangeNotification on the expanded clip view"
        )

        // Regression guard: fail if full O(N) row or hairline instantiation loops are restored.
        XCTAssertFalse(
            src.contains("for gridRow in 0..<metrics.gridRowCount"),
            "Expanded grid must not instantiate all O(N) grid rows eagerly"
        )
        XCTAssertFalse(
            src.contains("for gridRow in 1..<metrics.gridRowCount"),
            "Expanded grid must not instantiate all O(N) hairline views eagerly"
        )
    }
}

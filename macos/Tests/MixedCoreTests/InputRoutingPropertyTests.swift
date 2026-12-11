import Foundation
import XCTest
@testable import MixedCore

/// Property-based and invariant regression tests for key routing, mode switching, and candidate grid navigation.
final class InputRoutingPropertyTests: XCTestCase {
    // MARK: - Prop 7: Exhaustive Pagination Key Router State Machine
    // Guards against: pressing `-` on Page 1 leaking `------` into `rawBuffer`, or `=`/`+` failing on single/multi-page lists.

    func testProp07_PaginationKeyRouterExhaustiveInvariants() {
        let pageSize = 5
        let counts = [1, 2, 5, 6, 10, 11, 23, 45]
        let nextKeys: [(UInt16, String)] = [(24, "="), (69, "+"), (0, "="), (0, "+")]
        let prevKeys: [(UInt16, String)] = [(27, "-"), (78, "-"), (0, "-")]

        for count in counts {
            let totalPages = (count + pageSize - 1) / pageSize
            let lastPageStart = (totalPages - 1) * pageSize

            for sel in 0..<count {
                let currentPage = sel / pageSize

                // Every '=' / '+' press while composing MUST paginate, stay in bounds, and NEVER append a character.
                for (code, ch) in nextKeys {
                    let act = CompositionKeyRouter.route(
                        keyCode: code,
                        characters: ch,
                        hasCommandControlOption: false,
                        isComposing: true,
                        rawBufferLastChar: "e",
                        candidateCount: count,
                        selectedIndex: sel,
                        pageSize: pageSize
                    )
                    guard case .paginate(let nextIdx) = act else {
                        XCTFail("Next-page key (\(code), '\(ch)') must paginate, got \(act)")
                        continue
                    }
                    XCTAssertGreaterThanOrEqual(nextIdx, 0)
                    XCTAssertLessThan(nextIdx, count)
                    XCTAssertEqual(nextIdx % pageSize, 0, "Pagination must land on page start")
                    let expected = (currentPage + 1 < totalPages) ? (currentPage + 1) * pageSize : currentPage * pageSize
                    XCTAssertEqual(nextIdx, expected)

                    // Round-trip invariant: on any non-last page, next -> prev returns to the starting page.
                    if currentPage + 1 < totalPages {
                        let back = CompositionKeyRouter.route(
                            keyCode: 27,
                            characters: "-",
                            hasCommandControlOption: false,
                            isComposing: true,
                            rawBufferLastChar: "e",
                            candidateCount: count,
                            selectedIndex: nextIdx,
                            pageSize: pageSize
                        )
                        XCTAssertEqual(back, .paginate(newSelectedIndex: currentPage * pageSize))
                    }
                }

                // Every '-' press while composing MUST paginate (never append '-' to rawBuffer!), even on page 1!
                for (code, ch) in prevKeys {
                    let act = CompositionKeyRouter.route(
                        keyCode: code,
                        characters: ch,
                        hasCommandControlOption: false,
                        isComposing: true,
                        rawBufferLastChar: "e",
                        candidateCount: count,
                        selectedIndex: sel,
                        pageSize: pageSize
                    )
                    guard case .paginate(let prevIdx) = act else {
                        XCTFail("Prev-page key (\(code), '\(ch)') must paginate (never append '-'), got \(act)")
                        continue
                    }
                    XCTAssertGreaterThanOrEqual(prevIdx, 0)
                    XCTAssertLessThan(prevIdx, count)
                    XCTAssertEqual(prevIdx % pageSize, 0)
                    let expected = max(0, (currentPage - 1) * pageSize)
                    XCTAssertEqual(prevIdx, expected)
                }

                // Last page next-page idempotency.
                if currentPage == totalPages - 1 {
                    let stay = CompositionKeyRouter.route(
                        keyCode: 24,
                        characters: "=",
                        hasCommandControlOption: false,
                        isComposing: true,
                        rawBufferLastChar: "e",
                        candidateCount: count,
                        selectedIndex: sel,
                        pageSize: pageSize
                    )
                    XCTAssertEqual(stay, .paginate(newSelectedIndex: lastPageStart))
                }
            }
        }

        // When NOT composing, '-', '=', '+' pass through untouched so normal typing is unaffected.
        for (code, ch) in (nextKeys + prevKeys) {
            let act = CompositionKeyRouter.route(
                keyCode: code,
                characters: ch,
                hasCommandControlOption: false,
                isComposing: false,
                rawBufferLastChar: nil,
                candidateCount: 0,
                selectedIndex: 0,
                pageSize: pageSize
            )
            XCTAssertEqual(act, .passThrough)
        }

        // Even if candidateCount == 0 while composing, '-' must never append into rawBuffer.
        let zeroCandHyphen = CompositionKeyRouter.route(
            keyCode: 27,
            characters: "-",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "a",
            candidateCount: 0,
            selectedIndex: 0,
            pageSize: pageSize
        )
        XCTAssertNotEqual(zeroCandHyphen, .appendRawChar("-"))
    }

    // MARK: - Prop 10: Pure English Mode Pass-Through, Caps Lock & Shift-Tap Switcher Invariants

    func testProp10_EnglishModeSwitchAndShiftTapInvariants() {
        // 1. InputMode toggling, badge labels & uniform badge color role (prevents 中/英 color mismatch)
        XCTAssertEqual(InputMode.chineseMixed.toggled, .english)
        XCTAssertEqual(InputMode.english.toggled, .chineseMixed)
        XCTAssertEqual(InputMode.chineseMixed.shortBadgeText, "中")
        XCTAssertEqual(InputMode.english.shortBadgeText, "英")
        let badgeRoles = Set(InputMode.allCases.map(\.badgeColorRole))
        XCTAssertEqual(
            badgeRoles,
            [.primaryLabel],
            "All InputMode badges (中/英) must share a single unified color role"
        )
        let indicatorSourceURL = PropertyTestHelpers.repoRootURL()
            .appendingPathComponent("macos/Sources/MixedInputApp/ModeIndicatorWindowController.swift")
        if let src = try? String(contentsOf: indicatorSourceURL, encoding: .utf8) {
            XCTAssertTrue(
                src.contains("mode.badgeColorRole"),
                "ModeIndicatorWindowController must derive text color from mode.badgeColorRole"
            )
            XCTAssertFalse(
                src.contains("controlAccentColor"),
                "ModeIndicatorWindowController must not tint 英 differently with controlAccentColor"
            )
        }

        // 2. ShiftTapDetector: clean Left & Right Shift taps toggle; combos, holds, and resets never trigger.
        var detector = ShiftTapDetector(maxTapDuration: 0.8)

        // Clean Left Shift tap
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: true, hasOtherModifiers: false, timestamp: 10.0))
        XCTAssertTrue(detector.handleFlagsChanged(keyCode: 56, hasShift: false, hasOtherModifiers: false, timestamp: 10.15))

        // Clean Right Shift tap
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 60, hasShift: true, hasOtherModifiers: false, timestamp: 11.0))
        XCTAssertTrue(detector.handleFlagsChanged(keyCode: 60, hasShift: false, hasOtherModifiers: false, timestamp: 11.20))

        // Shift + keyDown (e.g. typing uppercase 'A' or '!') must NOT toggle
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: true, hasOtherModifiers: false, timestamp: 12.0))
        detector.recordKeyDown()
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: false, hasOtherModifiers: false, timestamp: 12.18))

        // Shift + Cmd / Ctrl / Opt / Fn must NOT toggle regardless of release order
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: true, hasOtherModifiers: false, timestamp: 13.0))
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 55, hasShift: true, hasOtherModifiers: true, timestamp: 13.05))
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 55, hasShift: true, hasOtherModifiers: false, timestamp: 13.10))
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: false, hasOtherModifiers: false, timestamp: 13.15))

        // Cmd pressed first, then Shift
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: true, hasOtherModifiers: true, timestamp: 14.0))
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: false, hasOtherModifiers: true, timestamp: 14.1))

        // Long Shift hold (> maxTapDuration, e.g. Shift-click) must NOT toggle
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: true, hasOtherModifiers: false, timestamp: 15.0))
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: false, hasOtherModifiers: false, timestamp: 16.0))

        // Caps Lock alone or Shift + Caps Lock must NOT toggle
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 57, hasShift: false, hasOtherModifiers: false, timestamp: 17.0))
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: true, hasOtherModifiers: false, timestamp: 18.0))
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 57, hasShift: true, hasOtherModifiers: false, timestamp: 18.05))
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: false, hasOtherModifiers: false, timestamp: 18.10))

        // Reset clears pending state
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: true, hasOtherModifiers: false, timestamp: 19.0))
        detector.reset()
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: false, hasOtherModifiers: false, timestamp: 19.1))

        // 3. CompositionKeyRouter in pure English mode passes ALL keys straight through.
        let englishModeSamples: [(UInt16, String)] = [
            (0, "a"), (0, "Z"), (18, "1"), (49, " "), (36, "\r"),
            (51, "\u{8}"), (53, "\u{1B}"), (27, "-"), (24, "="),
            (43, ","), (47, "."), (39, "'"), (39, "\""),
        ]
        for (code, ch) in englishModeSamples {
            let act = CompositionKeyRouter.route(
                keyCode: code,
                characters: ch,
                hasCommandControlOption: false,
                isComposing: false,
                rawBufferLastChar: nil,
                candidateCount: 0,
                selectedIndex: 0,
                inputMode: .english,
                isCapsLockOn: false
            )
            XCTAssertEqual(act, .passThrough, "English mode must pass through key '\(ch)' (\(code))")
        }

        // 4. Caps Lock ON when not composing passes letters and punctuation straight through.
        XCTAssertEqual(
            CompositionKeyRouter.route(
                keyCode: 0,
                characters: "A",
                hasCommandControlOption: false,
                isComposing: false,
                rawBufferLastChar: nil,
                candidateCount: 0,
                selectedIndex: 0,
                inputMode: .chineseMixed,
                isCapsLockOn: true
            ),
            .passThrough
        )
        XCTAssertEqual(
            CompositionKeyRouter.route(
                keyCode: 43,
                characters: ",",
                hasCommandControlOption: false,
                isComposing: false,
                rawBufferLastChar: nil,
                candidateCount: 0,
                selectedIndex: 0,
                inputMode: .chineseMixed,
                isCapsLockOn: true
            ),
            .passThrough
        )

        // 5. SettingsStore.enableShiftToggleEnglish defaults to true and toggles persistently in backing store.
        let backing = InMemorySettingsBackingStore()
        let store = SettingsStore(backingStore: backing)
        XCTAssertTrue(store.enableShiftToggleEnglish)
        store.enableShiftToggleEnglish = false
        XCTAssertFalse(store.enableShiftToggleEnglish)
        XCTAssertFalse(SettingsStore(backingStore: backing).enableShiftToggleEnglish)
    }

    // MARK: - Prop 14: Expandable macOS-Style Candidate Grid Navigation & Windowing Invariants
    // Guards against: pressing ↓ / Tab failing to expand multi-row candidate grid, ↑ on row 0 failing to collapse,
    // or `CandidateGridLayout` ever hiding the active `currentRow` outside its visible row window.

    func testProp14_ExpandableCandidateGridInvariants() {
        let pageSize = 5
        let maxRows = 5

        // 1. Exhaustive CandidateGridLayout invariants across counts, selections, and expand states.
        for count in [1, 3, 5, 6, 12, 25, 45] {
            let totalRows = (count + pageSize - 1) / pageSize
            for sel in 0..<count {
                let collapsed = CandidateGridLayout.compute(
                    candidateCount: count,
                    selectedIndex: sel,
                    pageSize: pageSize,
                    isExpanded: false,
                    maxExpandedRows: maxRows
                )
                XCTAssertFalse(collapsed.isExpanded)
                XCTAssertEqual(collapsed.firstVisibleRow, sel / pageSize)
                XCTAssertEqual(collapsed.lastVisibleRow, sel / pageSize)

                let expanded = CandidateGridLayout.compute(
                    candidateCount: count,
                    selectedIndex: sel,
                    pageSize: pageSize,
                    isExpanded: true,
                    maxExpandedRows: maxRows
                )
                XCTAssertEqual(expanded.isExpanded, totalRows > 1)
                XCTAssertTrue(
                    expanded.visibleRowRange.contains(expanded.currentRow),
                    "Expanded grid window \(expanded.visibleRowRange) must always contain active row \(expanded.currentRow)"
                )
                let visibleCount = expanded.lastVisibleRow - expanded.firstVisibleRow + 1
                XCTAssertEqual(visibleCount, min(totalRows, maxRows))
                XCTAssertGreaterThanOrEqual(expanded.firstVisibleRow, 0)
                XCTAssertLessThan(expanded.lastVisibleRow, totalRows)
            }
        }

        // 2. Down arrow (125) and Tab (48) expand collapsed multi-row candidates and land on Row 2.
        for keyCode: UInt16 in [125, 48] {
            let expand = CompositionKeyRouter.route(
                keyCode: keyCode,
                characters: "",
                hasCommandControlOption: false,
                isComposing: true,
                rawBufferLastChar: "u",
                candidateCount: 23,
                selectedIndex: 1,
                pageSize: pageSize,
                isExpanded: false
            )
            XCTAssertEqual(expand, .setExpanded(expanded: true, newSelectedIndex: 6))
        }

        // 3. In expanded mode: Down moves by +pageSize, Up from Row 2+ moves up staying expanded,
        //    Up from Row 1 -> Row 0 collapses immediately (exact symmetric inverse of Down!),
        //    Up on Row 0 collapses, and Left across Row 1 -> Row 0 boundary collapses too!
        let downInGrid = CompositionKeyRouter.route(
            keyCode: 125,
            characters: "",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "u",
            candidateCount: 23,
            selectedIndex: 6,
            pageSize: pageSize,
            isExpanded: true
        )
        XCTAssertEqual(downInGrid, .moveSelection(newSelectedIndex: 11))

        let upFromRow2 = CompositionKeyRouter.route(
            keyCode: 126,
            characters: "",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "u",
            candidateCount: 23,
            selectedIndex: 11,
            pageSize: pageSize,
            isExpanded: true
        )
        XCTAssertEqual(upFromRow2, .moveSelection(newSelectedIndex: 6))

        let collapseFromRow1 = CompositionKeyRouter.route(
            keyCode: 126,
            characters: "",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "u",
            candidateCount: 23,
            selectedIndex: 6,
            pageSize: pageSize,
            isExpanded: true
        )
        XCTAssertEqual(collapseFromRow1, .setExpanded(expanded: false, newSelectedIndex: 1))

        let collapseFromRow0 = CompositionKeyRouter.route(
            keyCode: 126,
            characters: "",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "u",
            candidateCount: 23,
            selectedIndex: 2,
            pageSize: pageSize,
            isExpanded: true
        )
        XCTAssertEqual(collapseFromRow0, .setExpanded(expanded: false, newSelectedIndex: 2))

        let collapseViaLeft = CompositionKeyRouter.route(
            keyCode: 123,
            characters: "",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "u",
            candidateCount: 23,
            selectedIndex: 5,
            pageSize: pageSize,
            isExpanded: true
        )
        XCTAssertEqual(collapseViaLeft, .setExpanded(expanded: false, newSelectedIndex: 4))

        // 4. Number key `3` while focused on Row 2 (index 6) selects item #3 on Row 2 (index 7).
        let pickOnRow2 = CompositionKeyRouter.route(
            keyCode: 20,
            characters: "3",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "u",
            candidateCount: 23,
            selectedIndex: 6,
            pageSize: pageSize,
            isExpanded: true
        )
        XCTAssertEqual(pickOnRow2, .selectCandidate(index: 7))

        // 5. Single-row candidate lists (<= pageSize) never enter expanded mode on Down arrow.
        let singleRowDown = CompositionKeyRouter.route(
            keyCode: 125,
            characters: "",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "a",
            candidateCount: 4,
            selectedIndex: 0,
            pageSize: pageSize,
            isExpanded: false
        )
        XCTAssertEqual(singleRowDown, .moveSelection(newSelectedIndex: 1))

        // 6. Uniform-column scrollable grid geometry invariants: every row has identical width & equal-width columns,
        //    and vertical scroll document height covers all remaining rows while viewport caps at `maxVisibleGridRows`.
        for count in [6, 12, 25, 45] {
            let m = CandidateGridMetrics.compute(
                totalCandidates: count,
                columns: pageSize,
                topRowNaturalWidth: 340,
                maxGridCellNaturalWidth: 58,
                horizontalPadding: 10,
                minColumnWidth: 62,
                rowHeight: 32,
                maxVisibleGridRows: 4
            )
            let expectedGridRows = (count - pageSize + pageSize - 1) / pageSize
            XCTAssertEqual(m.gridRowCount, expectedGridRows)
            XCTAssertEqual(m.visibleGridRows, min(expectedGridRows, 4))
            XCTAssertEqual(m.panelWidth, m.columnWidth * Double(pageSize) + 20, accuracy: 0.001)
            XCTAssertGreaterThanOrEqual(m.panelWidth, 340)
            XCTAssertEqual(m.documentHeight, Double(expectedGridRows) * 32, accuracy: 0.001)
            XCTAssertEqual(m.viewportHeight, Double(min(expectedGridRows, 4)) * 32, accuracy: 0.001)
            if expectedGridRows > 4 {
                XCTAssertGreaterThan(m.documentHeight, m.viewportHeight, "Overflowing grid must enable vertical scrolling")
            }
        }

        // 7. Rolling 1..pageSize numbers follow the active row exclusively (never stuck on Row 0 when Row 2 is focused).
        for sel in 0..<23 {
            let activeRow = sel / pageSize
            var numberedIndices: [Int] = []
            for idx in 0..<23 {
                let num = CandidateGridMetrics.displayNumber(forCandidateIndex: idx, selectedIndex: sel, pageSize: pageSize)
                if idx / pageSize == activeRow {
                    XCTAssertEqual(num, (idx % pageSize) + 1)
                    numberedIndices.append(idx)
                } else {
                    XCTAssertNil(num, "Non-active row item \(idx) must not display a stale number when selectedIndex=\(sel)")
                }
            }
            let expectedRowLen = min(pageSize, 23 - activeRow * pageSize)
            XCTAssertEqual(numberedIndices.count, expectedRowLen)
        }

        // 8. 7-per-row grid invariants + row indicator presence in CandidateWindowController.
        let sevenPage = 7
        let pickSevenRow2 = CompositionKeyRouter.route(
            keyCode: 26,
            characters: "7",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "u",
            candidateCount: 30,
            selectedIndex: 8, // Row 1 (indices 7...13)
            pageSize: sevenPage,
            isExpanded: true
        )
        XCTAssertEqual(pickSevenRow2, .selectCandidate(index: 13))
        XCTAssertEqual(CandidateGridMetrics.displayNumber(forCandidateIndex: 13, selectedIndex: 8, pageSize: sevenPage), 7)
        XCTAssertNil(CandidateGridMetrics.displayNumber(forCandidateIndex: 0, selectedIndex: 8, pageSize: sevenPage))

        // 9. Strict Row 0 == Rows 1..N column alignment, dedicated right accessory gutter,
        //    reserved number slot width (zero horizontal shift on row change), and vibrant-safe secondary text contrast.
        let alignedMetrics = CandidateGridMetrics.compute(
            totalCandidates: 49,
            columns: sevenPage,
            topRowNaturalWidth: 0,
            maxGridCellNaturalWidth: 66,
            horizontalPadding: 10,
            rightAccessoryWidth: 56,
            minColumnWidth: 64,
            rowHeight: 32,
            maxVisibleGridRows: 4,
            cellHorizontalInset: 8,
            numberSlotWidth: 10,
            numberTextGap: 4
        )
        XCTAssertEqual(
            alignedMetrics.panelWidth,
            alignedMetrics.columnWidth * Double(sevenPage) + 20 + 56,
            accuracy: 0.001
        )
        for col in 0..<sevenPage {
            let colX = alignedMetrics.columnX(forColumn: col)
            XCTAssertEqual(colX, 10 + Double(col) * alignedMetrics.columnWidth, accuracy: 0.001)
            XCTAssertEqual(
                alignedMetrics.candidateTextOriginX(forColumn: col),
                colX + 8 + 10 + 4,
                accuracy: 0.001,
                "Candidate text X origin must reserve leading number slot width identically on active and inactive rows"
            )
            XCTAssertLessThanOrEqual(
                colX + alignedMetrics.cellWidth(),
                alignedMetrics.rightAccessoryOriginX(),
                "Grid columns must never overlap the top-right page indicator/toggle gutter"
            )
        }

        // 9b. Per-column adaptive grid preserves vertical alignment without inflating single-char columns.
        let adaptiveMetrics = CandidateGridMetrics.computeAdaptiveColumns(
            totalCandidates: 63,
            columns: sevenPage,
            columnNaturalWidths: [72, 54, 54, 54, 38, 38, 38],
            horizontalPadding: 6,
            rightAccessoryWidth: 42,
            minColumnWidth: 40,
            rowHeight: 28,
            maxVisibleGridRows: 4,
            cellHorizontalInset: 5,
            numberSlotWidth: 8,
            numberTextGap: 2
        )
        XCTAssertEqual(adaptiveMetrics.columnWidths, [72, 54, 54, 54, 40, 40, 40])
        XCTAssertEqual(adaptiveMetrics.panelWidth, 6 * 2 + 354 + 42, accuracy: 0.001)
        XCTAssertEqual(adaptiveMetrics.columnX(forColumn: 0), 6, accuracy: 0.001)
        XCTAssertEqual(adaptiveMetrics.columnX(forColumn: 1), 78, accuracy: 0.001)
        XCTAssertEqual(adaptiveMetrics.columnX(forColumn: 4), 240, accuracy: 0.001)
        XCTAssertEqual(
            adaptiveMetrics.columnX(forColumn: 6) + adaptiveMetrics.cellWidth(forColumn: 6, interColumnGap: 2),
            adaptiveMetrics.rightAccessoryOriginX() - 2,
            accuracy: 0.001
        )

        let candCtrlURL = PropertyTestHelpers.repoRootURL().appendingPathComponent("macos/Sources/MixedInputApp/CandidateWindowController.swift")
        if let src = try? String(contentsOf: candCtrlURL, encoding: .utf8) {
            XCTAssertTrue(src.contains("static let pageSize = 7"), "CandidateWindowController must show 7 candidates per row")
            XCTAssertTrue(src.contains("makePageIndicatorLabel"), "CandidateWindowController must display row/page indicator")
            XCTAssertTrue(src.contains("effectView.material = .popover"), "CandidateWindowController must use .popover material for crisp contrast over dark windows")
            let codeLines = src.split(separator: "\n", omittingEmptySubsequences: false)
                .filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("//") }
                .joined(separator: "\n")
            XCTAssertFalse(codeLines.contains("secondaryLabelColor"), "CandidateWindowController must avoid VibrantLight opaque-gray secondaryLabelColor in UI code")
            XCTAssertTrue(src.contains("metrics.columnX(forColumn:"), "Row 0 and grid rows must share identical CandidateGridMetrics column X origins")
        }
    }

    // MARK: - Prop 19: Home-Row Quick-Select Removal & Punctuation Routing Invariant
    // Guards against: `;` or `'` hijacking candidate selection instead of routing as normal punctuation while composing.

    func testProp19_HomeRowQuickSelectRemovedAndPunctuationRoutingInvariant() throws {
        for expanded in [false, true] {
            for count in [1, 3, 7, 15] {
                for selected in [0, min(1, count - 1), min(7, count - 1)] {
                    for (keyCode, ch): (UInt16, Character) in [(41, ";"), (39, "'")] {
                        let act = CompositionKeyRouter.route(
                            keyCode: keyCode,
                            characters: String(ch),
                            hasCommandControlOption: false,
                            isComposing: true,
                            rawBufferLastChar: "a",
                            candidateCount: count,
                            selectedIndex: selected,
                            pageSize: 7,
                            inputMode: .chineseMixed,
                            isExpanded: expanded
                        )
                        XCTAssertEqual(
                            act,
                            .handlePunctuation(ch),
                            "Key '\(ch)' while composing must route as punctuation rather than quick-selecting a candidate"
                        )
                    }
                }
            }
        }

        let appSources = try PropertyTestHelpers.loadSwiftSources(inRelativeDir: "macos/Sources/MixedInputApp")
        XCTAssertFalse(appSources.contains("主行快选"))
        XCTAssertFalse(appSources.contains("toggleHomeRowQuickSelect"))

        let settingsURL = PropertyTestHelpers.repoRootURL().appendingPathComponent("macos/Sources/MixedCore/Config/SettingsStore.swift")
        let settingsSrc = try String(contentsOf: settingsURL, encoding: .utf8)
        XCTAssertFalse(settingsSrc.contains("enableHomeRowQuickSelect"))
    }

    // MARK: - Prop 20: Shift+Delete Only Forget Shortcut & Inline Revision Removal

    func testProp20_ShiftDeleteOnlyForgetAndNoInlineRevision() throws {
        // Shift+Delete while composing forgets/demotes the highlighted candidate.
        let shiftDelete = CompositionKeyRouter.route(
            keyCode: 51,
            characters: "\u{7F}",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "a",
            candidateCount: 5,
            selectedIndex: 0,
            pageSize: 7,
            hasShift: true,
            hasControl: false
        )
        XCTAssertEqual(shiftDelete, .deleteHighlightedCandidate)

        // Control+Delete must NOT forget/demote candidates (passes through when blocked or Control-modified).
        let controlDeleteBlocked = CompositionKeyRouter.route(
            keyCode: 51,
            characters: "\u{7F}",
            hasCommandControlOption: true,
            isComposing: true,
            rawBufferLastChar: "a",
            candidateCount: 5,
            selectedIndex: 0,
            pageSize: 7,
            hasShift: false,
            hasControl: true
        )
        XCTAssertEqual(controlDeleteBlocked, .passThrough)

        let controlShiftDelete = CompositionKeyRouter.route(
            keyCode: 51,
            characters: "\u{7F}",
            hasCommandControlOption: true,
            isComposing: true,
            rawBufferLastChar: "a",
            candidateCount: 5,
            selectedIndex: 0,
            pageSize: 7,
            hasShift: true,
            hasControl: true
        )
        XCTAssertEqual(controlShiftDelete, .passThrough)

        // Inline segment revision code must stay removed.
        let appSources = try PropertyTestHelpers.loadSwiftSources(inRelativeDir: "macos/Sources/MixedInputApp")
        XCTAssertFalse(appSources.contains("InlineRevision"))
        XCTAssertFalse(appSources.contains("allowControlDelete"))
    }
}

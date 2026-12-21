import Foundation

/// Pure, UI-independent keystroke router for the IMK composition & pagination state machine.
/// Keeps key-routing invariants (such as `-`/`=`/`+` pagination never leaking hyphens into `rawBuffer`,
/// and macOS-native `↓`/`Tab` candidate-grid expansion & `↑` collapse) directly testable via property tests.
public enum CompositionKeyAction: Equatable, Sendable {
    case passThrough
    case paginate(newSelectedIndex: Int)
    case selectCandidate(index: Int)
    case moveSelection(newSelectedIndex: Int)
    case setExpanded(expanded: Bool, newSelectedIndex: Int)
    case deleteHighlightedCandidate
    case backspace
    case forwardDelete
    case moveCursorLeft
    case moveCursorRight
    case clearComposition
    case commitSelected
    case commitRawBuffer
    case appendRawChar(Character)
    case handlePunctuation(Character)
    case handleOppositePunctuation(Character)
}

/// Pure layout calculator for the collapsed (1-row) vs expanded (multi-row grid) candidate window.
public struct CandidateGridLayout: Sendable, Equatable {
    public let pageSize: Int
    public let currentRow: Int
    public let totalRows: Int
    public let firstVisibleRow: Int
    public let lastVisibleRow: Int
    public let isExpanded: Bool

    public var visibleRowRange: ClosedRange<Int> {
        firstVisibleRow...lastVisibleRow
    }

    public static func compute(
        candidateCount: Int,
        selectedIndex: Int,
        pageSize: Int = 5,
        isExpanded: Bool,
        maxExpandedRows: Int = 5
    ) -> CandidateGridLayout {
        let safePageSize = max(1, pageSize)
        guard candidateCount > 0 else {
            return CandidateGridLayout(
                pageSize: safePageSize,
                currentRow: 0,
                totalRows: 0,
                firstVisibleRow: 0,
                lastVisibleRow: 0,
                isExpanded: false
            )
        }
        let clampedSelected = min(max(0, selectedIndex), candidateCount - 1)
        let totalRows = (candidateCount + safePageSize - 1) / safePageSize
        let currentRow = clampedSelected / safePageSize
        let effectiveExpanded = isExpanded && totalRows > 1

        guard effectiveExpanded else {
            return CandidateGridLayout(
                pageSize: safePageSize,
                currentRow: currentRow,
                totalRows: totalRows,
                firstVisibleRow: currentRow,
                lastVisibleRow: currentRow,
                isExpanded: false
            )
        }

        let windowRows = min(max(2, maxExpandedRows), totalRows)
        // Anchor window near top when on early rows, and slide smoothly to keep `currentRow` always visible.
        let idealStart = max(0, currentRow - (windowRows - 1))
        let maxStart = max(0, totalRows - windowRows)
        let firstRow = min(idealStart, maxStart)
        let lastRow = min(totalRows - 1, firstRow + windowRows - 1)

        return CandidateGridLayout(
            pageSize: safePageSize,
            currentRow: currentRow,
            totalRows: totalRows,
            firstVisibleRow: firstRow,
            lastVisibleRow: lastRow,
            isExpanded: true
        )
    }
}

/// Pure uniform-column geometry calculator for the vertically scrollable expanded candidate grid.
/// Guarantees every row (including Row 0 and Rows 1..N) shares identical column origins and widths,
/// reserves a dedicated right accessory gutter for the page indicator & collapse toggle, and reserves
/// a fixed leading number slot so candidate text never shifts horizontally when changing rows.
public struct CandidateGridMetrics: Sendable, Equatable {
    public let columns: Int
    public let gridRowCount: Int
    public let visibleGridRows: Int
    public let panelWidth: Double
    public let columnWidth: Double
    public let columnWidths: [Double]
    public let columnOrigins: [Double]
    public let rowHeight: Double
    public let viewportHeight: Double
    public let documentHeight: Double
    public let horizontalPadding: Double
    public let rightAccessoryWidth: Double
    public let cellHorizontalInset: Double
    public let numberSlotWidth: Double
    public let numberTextGap: Double

    /// X origin of column `col` (identical for Row 0 and all scrollable grid rows).
    public func columnX(forColumn col: Int) -> Double {
        if col >= 0 && col < columnOrigins.count {
            return columnOrigins[col]
        }
        return horizontalPadding + Double(col) * columnWidth
    }

    /// Pill width for every cell in uniform-column mode.
    public func cellWidth(interColumnGap: Double = 4) -> Double {
        max(1, columnWidth - interColumnGap)
    }

    /// Pill width for column `col` (identical for Row 0 and all scrollable grid rows).
    public func cellWidth(forColumn col: Int, interColumnGap: Double = 4) -> Double {
        let w = (col >= 0 && col < columnWidths.count) ? columnWidths[col] : columnWidth
        return max(1, w - interColumnGap)
    }

    /// X origin of the candidate text inside column `col`. Independent of whether `displayNumber` is shown
    /// or `nil`, guaranteeing zero horizontal shift when moving between rows.
    public func candidateTextOriginX(forColumn col: Int) -> Double {
        columnX(forColumn: col) + cellHorizontalInset + numberSlotWidth + numberTextGap
    }

    /// Available `NSTextField` width inside column `col` after subtracting `interColumnGap`,
    /// both horizontal cell insets, the leading number slot, and the number-to-text gap.
    public func textFieldWidth(forColumn col: Int, interColumnGap: Double = 4) -> Double {
        let pillW = cellWidth(forColumn: col, interColumnGap: interColumnGap)
        return max(0, pillW - (cellHorizontalInset * 2 + numberSlotWidth + numberTextGap))
    }

    /// Minimum total column width (including `interColumnGap`) required so an `NSTextField`
    /// — whose `NSTextFieldCell` reserves 2pt of internal line-fragment padding on each side (4pt total) —
    /// never tail-truncates a candidate whose `NSString` width is `textWidth`.
    public static func requiredColumnWidth(
        textWidth: Double,
        cellHorizontalInset: Double = 5,
        numberSlotWidth: Double = 8,
        numberTextGap: Double = 2,
        interColumnGap: Double = 2,
        labelHorizontalPadding: Double = 4,
        safetyMargin: Double = 2
    ) -> Double {
        ceil(textWidth)
            + cellHorizontalInset * 2
            + numberSlotWidth
            + numberTextGap
            + labelHorizontalPadding
            + safetyMargin
            + interColumnGap
    }

    /// X origin of the top-right accessory strip (page indicator + expand/collapse chevron).
    public func rightAccessoryOriginX() -> Double {
        horizontalPadding + columnWidths.reduce(0, +)
    }

    /// Returns the 1-based quick-select number (`1...pageSize`) iff `candidateIndex` lies on the
    /// currently focused row (`selectedIndex / pageSize`), so numbers travel with the active row
    /// in the expanded grid without leaving stale numbers on Row 0.
    public static func displayNumber(
        forCandidateIndex candidateIndex: Int,
        selectedIndex: Int,
        pageSize: Int = 5
    ) -> Int? {
        let safePageSize = max(1, pageSize)
        guard candidateIndex >= 0, selectedIndex >= 0 else { return nil }
        guard candidateIndex / safePageSize == selectedIndex / safePageSize else { return nil }
        return (candidateIndex % safePageSize) + 1
    }

    public static func compute(
        totalCandidates: Int,
        columns: Int = 5,
        topRowNaturalWidth: Double,
        maxGridCellNaturalWidth: Double,
        horizontalPadding: Double = 10,
        rightAccessoryWidth: Double = 0,
        minColumnWidth: Double = 60,
        rowHeight: Double = 32,
        maxVisibleGridRows: Int = 4,
        cellHorizontalInset: Double = 8,
        numberSlotWidth: Double = 10,
        numberTextGap: Double = 4
    ) -> CandidateGridMetrics {
        let safeCols = max(1, columns)
        let gridItemCount = max(0, totalCandidates - safeCols)
        let gridRows = (gridItemCount + safeCols - 1) / safeCols
        let safeAccessory = max(0, ceil(rightAccessoryWidth))
        let minGridWidth = Double(safeCols) * max(minColumnWidth, ceil(maxGridCellNaturalWidth))
            + horizontalPadding * 2
            + safeAccessory
        let panelWidth = max(ceil(topRowNaturalWidth), minGridWidth)
        let colWidth = (panelWidth - horizontalPadding * 2 - safeAccessory) / Double(safeCols)
        let widths = Array(repeating: colWidth, count: safeCols)
        let origins = (0..<safeCols).map { horizontalPadding + Double($0) * colWidth }
        let visibleRows = min(gridRows, max(1, maxVisibleGridRows))
        let docHeight = Double(gridRows) * rowHeight
        let vpHeight = Double(visibleRows) * rowHeight

        return CandidateGridMetrics(
            columns: safeCols,
            gridRowCount: gridRows,
            visibleGridRows: visibleRows,
            panelWidth: panelWidth,
            columnWidth: colWidth,
            columnWidths: widths,
            columnOrigins: origins,
            rowHeight: rowHeight,
            viewportHeight: vpHeight,
            documentHeight: docHeight,
            horizontalPadding: horizontalPadding,
            rightAccessoryWidth: safeAccessory,
            cellHorizontalInset: cellHorizontalInset,
            numberSlotWidth: numberSlotWidth,
            numberTextGap: numberTextGap
        )
    }

    /// Per-column adaptive grid metrics: each column sizes to its own widest candidate across Row 0
    /// and Rows 1..N (clamped to `>= minColumnWidth`), preserving pixel-exact vertical column alignment
    /// between Row 0 and all grid rows without wide multi-char columns inflating narrow single-char columns.
    /// When `minPanelWidth` exceeds the natural grid width (e.g. when Row 0 flows freely for a long sentence),
    /// the extra width is distributed evenly across all columns.
    public static func computeAdaptiveColumns(
        totalCandidates: Int,
        columns: Int = 7,
        firstRowCount: Int? = nil,
        columnNaturalWidths: [Double],
        horizontalPadding: Double = 6,
        rightAccessoryWidth: Double = 0,
        minColumnWidth: Double = 40,
        rowHeight: Double = 28,
        maxVisibleGridRows: Int = 4,
        cellHorizontalInset: Double = 5,
        numberSlotWidth: Double = 8,
        numberTextGap: Double = 2,
        minPanelWidth: Double = 0
    ) -> CandidateGridMetrics {
        let safeCols = max(1, columns)
        let safeFirstRow = min(max(1, firstRowCount ?? safeCols), safeCols)
        let gridItemCount = max(0, totalCandidates - safeFirstRow)
        let gridRows = (gridItemCount + safeCols - 1) / safeCols
        let safeAccessory = max(0, ceil(rightAccessoryWidth))

        var widths: [Double] = []
        widths.reserveCapacity(safeCols)
        for col in 0..<safeCols {
            let natural = col < columnNaturalWidths.count ? ceil(columnNaturalWidths[col]) : 0
            widths.append(max(minColumnWidth, natural))
        }

        let naturalTotalColsWidth = widths.reduce(0, +)
        let naturalPanelWidth = horizontalPadding * 2 + naturalTotalColsWidth + safeAccessory
        let targetPanelWidth = max(naturalPanelWidth, ceil(minPanelWidth))
        if targetPanelWidth > naturalPanelWidth {
            let extraPerCol = (targetPanelWidth - naturalPanelWidth) / Double(safeCols)
            for col in 0..<safeCols {
                widths[col] += extraPerCol
            }
        }

        var origins: [Double] = []
        origins.reserveCapacity(safeCols)
        var cursorX = horizontalPadding
        for col in 0..<safeCols {
            origins.append(cursorX)
            cursorX += widths[col]
        }

        let totalColsWidth = widths.reduce(0, +)
        let panelWidth = horizontalPadding * 2 + totalColsWidth + safeAccessory
        let avgColWidth = totalColsWidth / Double(safeCols)
        let visibleRows = min(gridRows, max(1, maxVisibleGridRows))
        let docHeight = Double(gridRows) * rowHeight
        let vpHeight = Double(visibleRows) * rowHeight

        return CandidateGridMetrics(
            columns: safeCols,
            gridRowCount: gridRows,
            visibleGridRows: visibleRows,
            panelWidth: panelWidth,
            columnWidth: avgColWidth,
            columnWidths: widths,
            columnOrigins: origins,
            rowHeight: rowHeight,
            viewportHeight: vpHeight,
            documentHeight: docHeight,
            horizontalPadding: horizontalPadding,
            rightAccessoryWidth: safeAccessory,
            cellHorizontalInset: cellHorizontalInset,
            numberSlotWidth: numberSlotWidth,
            numberTextGap: numberTextGap
        )
    }
}

/// Pure visible-row window and pool-capacity calculator for virtualizing the expanded candidate grid.
/// Keeps materialized grid rows bounded to `maxVisibleGridRows + 2 * overscanRows` regardless of total candidate count.
public struct CandidateGridVirtualization: Sendable, Equatable {
    /// Maximum number of grid rows materialized simultaneously for a viewport of `maxVisibleGridRows`
    /// with `overscanRows` above and below.
    public static func poolCapacity(maxVisibleGridRows: Int, overscanRows: Int = 1) -> Int {
        max(1, maxVisibleGridRows) + max(0, overscanRows) * 2
    }

    /// Computes the half-open range of 0-based scrollable grid rows (`0..<gridRowCount`) that intersect
    /// `[visibleMinY, visibleMinY + visibleHeight]` plus `overscanRows` above and below, clamped to
    /// `0..<gridRowCount`. When `maxMaterializedRows` is provided, caps the range length to that bound
    /// while guaranteeing all viewport-intersecting rows remain covered.
    public static func visibleRowRange(
        visibleMinY: Double,
        visibleHeight: Double,
        rowHeight: Double,
        gridRowCount: Int,
        overscanRows: Int = 1,
        maxMaterializedRows: Int? = nil
    ) -> Range<Int> {
        guard gridRowCount > 0, rowHeight > 0 else { return 0..<0 }
        let safeOverscan = max(0, overscanRows)
        let effectiveHeight = max(0.0, visibleHeight)
        let documentHeight = Double(gridRowCount) * rowHeight
        let maxOriginY = max(0.0, documentHeight - effectiveHeight)
        let clampedMinY = min(max(0.0, visibleMinY), maxOriginY)

        let firstVisible = min(gridRowCount - 1, max(0, Int(floor(clampedMinY / rowHeight))))
        let lastVisible: Int
        if effectiveHeight > 0 {
            let rawLast = Int(ceil((clampedMinY + effectiveHeight) / rowHeight)) - 1
            lastVisible = min(gridRowCount - 1, max(firstVisible, rawLast))
        } else {
            lastVisible = firstVisible
        }

        var start = max(0, firstVisible - safeOverscan)
        var endInclusive = min(gridRowCount - 1, lastVisible + safeOverscan)

        if let maxRows = maxMaterializedRows {
            let safeMax = max(1, maxRows)
            while (endInclusive - start + 1) > safeMax {
                let topOverscan = firstVisible - start
                let bottomOverscan = endInclusive - lastVisible
                if topOverscan > 0 && bottomOverscan > 0 {
                    let frac = (clampedMinY / rowHeight) - Double(firstVisible)
                    if frac >= 0.5 {
                        start += 1
                    } else {
                        endInclusive -= 1
                    }
                } else if bottomOverscan > 0 {
                    endInclusive -= 1
                } else if topOverscan > 0 {
                    start += 1
                } else {
                    endInclusive = start + safeMax - 1
                    break
                }
            }
        }

        guard start <= endInclusive else { return 0..<0 }
        return start..<(endInclusive + 1)
    }
}

/// Pure row-pagination geometry supporting a compact Row 0 (`1...pageSize` candidates fitted at full
/// width without truncation) followed by uniform `pageSize`-column Rows 1..N.
/// Reduces identically to uniform `pageSize` pagination when `firstRowSize == pageSize`.
public struct CandidateRowPagination: Sendable, Equatable {
    public let totalCount: Int
    public let firstRowSize: Int
    public let pageSize: Int

    public static func clampedFirstRowSize(_ firstRowSize: Int?, pageSize: Int) -> Int {
        let safePage = max(1, pageSize)
        return min(max(1, firstRowSize ?? safePage), safePage)
    }

    public init(totalCount: Int, firstRowSize: Int? = nil, pageSize: Int = 7) {
        let safePage = max(1, pageSize)
        self.totalCount = max(0, totalCount)
        self.firstRowSize = Self.clampedFirstRowSize(firstRowSize, pageSize: safePage)
        self.pageSize = safePage
    }

    public var hasMultipleRows: Bool {
        totalCount > firstRowSize
    }

    public var totalRows: Int {
        guard totalCount > 0 else { return 0 }
        guard totalCount > firstRowSize else { return 1 }
        return 1 + ((totalCount - firstRowSize) + pageSize - 1) / pageSize
    }

    public func rowIndex(for index: Int) -> Int {
        guard totalCount > 0 else { return 0 }
        let clamped = min(max(0, index), totalCount - 1)
        if clamped < firstRowSize { return 0 }
        return 1 + (clamped - firstRowSize) / pageSize
    }

    public func columnIndex(for index: Int) -> Int {
        guard totalCount > 0 else { return 0 }
        let clamped = min(max(0, index), totalCount - 1)
        if clamped < firstRowSize { return clamped }
        return (clamped - firstRowSize) % pageSize
    }

    public func rowRange(forRow row: Int) -> Range<Int> {
        guard totalCount > 0 else { return 0..<0 }
        if row <= 0 {
            return 0..<min(totalCount, firstRowSize)
        }
        let start = firstRowSize + (row - 1) * pageSize
        guard start < totalCount else { return totalCount..<totalCount }
        return start..<min(totalCount, start + pageSize)
    }

    public func nextRowTarget(from selectedIndex: Int) -> Int {
        guard totalCount > 0 else { return 0 }
        let clamped = min(max(0, selectedIndex), totalCount - 1)
        let row = rowIndex(for: clamped)
        guard row + 1 < totalRows else { return clamped }
        let nextRange = rowRange(forRow: row + 1)
        let col = columnIndex(for: clamped)
        return min(nextRange.upperBound - 1, nextRange.lowerBound + col)
    }

    public func prevRowTarget(from selectedIndex: Int) -> Int {
        guard totalCount > 0 else { return 0 }
        let clamped = min(max(0, selectedIndex), totalCount - 1)
        let row = rowIndex(for: clamped)
        guard row > 0 else { return max(0, clamped - 1) }
        let prevRange = rowRange(forRow: row - 1)
        let col = columnIndex(for: clamped)
        return min(prevRange.upperBound - 1, prevRange.lowerBound + col)
    }

    public func nextPageStart(from selectedIndex: Int) -> Int {
        guard totalCount > 0 else { return 0 }
        let row = rowIndex(for: selectedIndex)
        if row + 1 < totalRows {
            return rowRange(forRow: row + 1).lowerBound
        }
        return rowRange(forRow: row).lowerBound
    }

    public func prevPageStart(from selectedIndex: Int) -> Int {
        guard totalCount > 0 else { return 0 }
        let row = rowIndex(for: selectedIndex)
        return rowRange(forRow: max(0, row - 1)).lowerBound
    }

    public func displayNumber(forCandidateIndex candidateIndex: Int, selectedIndex: Int) -> Int? {
        guard candidateIndex >= 0, candidateIndex < totalCount, selectedIndex >= 0 else { return nil }
        let activeRange = rowRange(forRow: rowIndex(for: selectedIndex))
        guard activeRange.contains(candidateIndex) else { return nil }
        return (candidateIndex - activeRange.lowerBound) + 1
    }
}

/// Pure, UI-independent layout calculator for Row 0 candidate bars (both the collapsed bar
/// and free-flow Row 0 in expanded mode). Never middle-truncates or shrinks candidates:
/// fits as many leading candidates as fit at their full natural width within `maxBarWidth`
/// (always at least 1 so Top-1 renders in full).
public struct CollapsedBarLayout: Sendable, Equatable {
    public let cellWidths: [Double]
    public let visibleCount: Int
    public let panelWidth: Double

    public static func compute(
        cellNaturalWidths: [Double],
        maxBarWidth: Double,
        horizontalPadding: Double = 6,
        interColumnGap: Double = 2,
        accessoryWidth: Double = 0,
        minCellWidth: Double = 30,
        minPanelWidth: Double = 96
    ) -> CollapsedBarLayout {
        let count = cellNaturalWidths.count
        let safeAccessory = max(0, ceil(accessoryWidth))
        guard count > 0 else {
            let width = max(minPanelWidth, ceil(horizontalPadding * 2 + safeAccessory))
            return CollapsedBarLayout(cellWidths: [], visibleCount: 0, panelWidth: width)
        }

        let natural = cellNaturalWidths.map { max(minCellWidth, ceil($0)) }
        var fitted: [Double] = [natural[0]]
        var usedWidth = horizontalPadding * 2 + safeAccessory + natural[0]

        for idx in 1..<count {
            let nextWidth = natural[idx]
            let proposed = usedWidth + interColumnGap + nextWidth
            if maxBarWidth > 0 && proposed > maxBarWidth {
                break
            }
            fitted.append(nextWidth)
            usedWidth = proposed
        }

        let finalPanel = max(minPanelWidth, ceil(usedWidth))
        return CollapsedBarLayout(cellWidths: fitted, visibleCount: fitted.count, panelWidth: finalPanel)
    }
}

public enum CompositionKeyRouter {
    /// Extract an ASCII digit (`'0'...'9'`) from a key event's unmodified characters or hardware
    /// key code (main number row and numpad), used for `Option + 0..9` literal digit insertion
    /// because macOS translates `Option + digit` `NSEvent.characters` into symbols (`¡™£¢∞§¶•ªº`).
    public static func literalDigit(keyCode: UInt16, charactersIgnoringModifiers: String = "") -> Character? {
        if charactersIgnoringModifiers.count == 1,
           let ch = charactersIgnoringModifiers.first,
           ch.isASCII,
           ch.isNumber {
            return ch
        }
        switch keyCode {
        case 29, 82: return "0"
        case 18, 83: return "1"
        case 19, 84: return "2"
        case 20, 85: return "3"
        case 21, 86: return "4"
        case 23, 87: return "5"
        case 22, 88: return "6"
        case 26, 89: return "7"
        case 28, 91: return "8"
        case 25, 92: return "9"
        default: return nil
        }
    }

    /// Resolve an `Option + punctuation` shortcut to its base ASCII punctuation key
    /// (`MixedTextFormatter.handledPunctuationKeys`), preferring `charactersIgnoringModifiers`
    /// and falling back to US ANSI hardware `keyCode` + `hasShift`.
    public static func oppositeWidthPunctuation(
        keyCode: UInt16,
        hasShift: Bool,
        charactersIgnoringModifiers: String
    ) -> Character? {
        if charactersIgnoringModifiers.count == 1,
           let ch = charactersIgnoringModifiers.first,
           MixedTextFormatter.handledPunctuationKeys.contains(ch) {
            return ch
        }
        switch keyCode {
        case 43: return hasShift ? "<" : ","
        case 47: return hasShift ? ">" : "."
        case 44: return hasShift ? "?" : nil
        case 18: return hasShift ? "!" : nil
        case 41: return hasShift ? ":" : ";"
        case 39: return hasShift ? "\"" : "'"
        case 25: return hasShift ? "(" : nil
        case 29: return hasShift ? ")" : nil
        case 33: return hasShift ? nil : "["
        case 30: return hasShift ? nil : "]"
        case 42: return hasShift ? nil : "\\"
        case 22: return hasShift ? "^" : nil
        case 21: return hasShift ? "$" : nil
        default: return nil
        }
    }

    /// Route a keyDown event given the current composition state.
    public static func route(
        keyCode: UInt16,
        characters: String,
        hasCommandControlOption: Bool,
        isComposing: Bool,
        rawBufferLastChar: Character?,
        candidateCount: Int,
        selectedIndex: Int,
        pageSize: Int = 5,
        firstRowSize: Int? = nil,
        isCapsLockOn: Bool = false,
        isExpanded: Bool = false,
        hasShift: Bool = false,
        hasControl: Bool = false,
        hasOption: Bool = false,
        charactersIgnoringModifiers: String = "",
        allowHyphenInToken: Bool = false,
        isCursorAtEnd: Bool = true
    ) -> CompositionKeyAction {
        // Shift+Delete while composing forgets/demotes the highlighted candidate.
        if isComposing && candidateCount > 0 && keyCode == 51 && hasShift && !hasControl && !hasCommandControlOption {
            return .deleteHighlightedCandidate
        }
        // Option + 0..9 while composing explicitly appends a literal digit to `rawBuffer`
        // (e.g. `python` + Option+3 -> `Python3`, `cuda` + Option+1 + Option+2 -> `CUDA12`),
        // keeping unmodified 1..pageSize strictly dedicated to candidate selection.
        if isComposing,
           hasOption,
           !hasCommandControlOption,
           !hasControl,
           !hasShift,
           let digit = literalDigit(keyCode: keyCode, charactersIgnoringModifiers: charactersIgnoringModifiers) {
            return .appendRawChar(digit)
        }
        // Option + punctuation explicitly emits the opposite punctuation width (half <-> full)
        // without interfering with normal consecutive punctuation typing.
        if hasOption,
           !hasCommandControlOption,
           !hasControl,
           (!isCapsLockOn || isComposing),
           let punct = oppositeWidthPunctuation(
               keyCode: keyCode,
               hasShift: hasShift,
               charactersIgnoringModifiers: charactersIgnoringModifiers
           ) {
            return .handleOppositePunctuation(punct)
        }
        if hasCommandControlOption {
            return .passThrough
        }

        if isCapsLockOn && !isComposing {
            return .passThrough
        }

        // Backspace (51)
        if keyCode == 51 {
            return isComposing ? .backspace : .passThrough
        }

        // Forward Delete / Fn+Backspace (117)
        if keyCode == 117 {
            return isComposing ? .forwardDelete : .passThrough
        }

        // Escape (53)
        if keyCode == 53 {
            return isComposing ? .clearComposition : .passThrough
        }

        // Space (49)
        if keyCode == 49 {
            return isComposing ? .commitSelected : .passThrough
        }

        // Return / Enter (36)
        if keyCode == 36 {
            return isComposing ? .commitRawBuffer : .passThrough
        }

        let pagination = CandidateRowPagination(
            totalCount: candidateCount,
            firstRowSize: firstRowSize,
            pageSize: pageSize
        )
        let safeFirstRow = pagination.firstRowSize

        // Navigation, expansion & pagination while composing with candidates
        if isComposing && candidateCount > 0 {
            let clampedSelected = min(max(0, selectedIndex), candidateCount - 1)
            let currentRow = pagination.rowIndex(for: clampedSelected)
            let currentRowRange = pagination.rowRange(forRow: currentRow)
            let hasMultipleRows = pagination.hasMultipleRows

            switch keyCode {
            case 123: // Left arrow: navigate candidates left when expanded or selectedIndex > 0, else move preedit caret left
                if isExpanded {
                    let prev = max(0, clampedSelected - 1)
                    if clampedSelected >= safeFirstRow && prev < safeFirstRow {
                        return .setExpanded(expanded: false, newSelectedIndex: prev)
                    }
                    return .moveSelection(newSelectedIndex: prev)
                }
                if clampedSelected > 0 {
                    return .moveSelection(newSelectedIndex: clampedSelected - 1)
                }
                return .moveCursorLeft
            case 124: // Right arrow: navigate candidates right when at end/expanded/selectedIndex > 0, else move preedit caret right
                if isExpanded || isCursorAtEnd || clampedSelected > 0 {
                    return .moveSelection(newSelectedIndex: (clampedSelected + 1) % candidateCount)
                }
                return .moveCursorRight
            case 126: // Up arrow
                if isExpanded {
                    if clampedSelected < safeFirstRow {
                        return .setExpanded(expanded: false, newSelectedIndex: clampedSelected)
                    }
                    let prevRowTarget = pagination.prevRowTarget(from: clampedSelected)
                    if prevRowTarget < safeFirstRow {
                        return .setExpanded(expanded: false, newSelectedIndex: prevRowTarget)
                    }
                    return .moveSelection(newSelectedIndex: prevRowTarget)
                }
                return .moveSelection(newSelectedIndex: max(0, clampedSelected - 1))
            case 125: // Down arrow -> expands into multi-row grid (matching macOS native Chinese IME)
                if hasMultipleRows {
                    if !isExpanded {
                        let target = pagination.nextRowTarget(from: clampedSelected)
                        return .setExpanded(expanded: true, newSelectedIndex: target)
                    }
                    let nextRowTarget = pagination.nextRowTarget(from: clampedSelected)
                    return .moveSelection(newSelectedIndex: nextRowTarget)
                }
                return .moveSelection(newSelectedIndex: (clampedSelected + 1) % candidateCount)
            case 48: // Tab -> expands into multi-row grid or advances row
                if hasMultipleRows {
                    if !isExpanded {
                        let target = pagination.nextRowTarget(from: clampedSelected)
                        return .setExpanded(expanded: true, newSelectedIndex: target)
                    }
                    let nextPage = pagination.nextPageStart(from: clampedSelected)
                    let target = (nextPage == currentRowRange.lowerBound) ? 0 : nextPage
                    return .moveSelection(newSelectedIndex: target)
                }
                return .moveSelection(newSelectedIndex: (clampedSelected + 1) % candidateCount)
            case 116: // PageUp
                return .paginate(newSelectedIndex: pagination.prevRowTarget(from: clampedSelected))
            case 121: // PageDown
                return .paginate(newSelectedIndex: pagination.nextRowTarget(from: clampedSelected))
            case 24, 69: // '=' or numpad '+' -> next page (always consumed while composing)
                return .paginate(newSelectedIndex: pagination.nextPageStart(from: clampedSelected))
            case 27, 78: // '-' or numpad '-' -> insert hyphen inside active English/tech tokens on Page 1, else previous page
                if keyCode == 27 && allowHyphenInToken && currentRow == 0 && !isExpanded {
                    return .appendRawChar("-")
                }
                return .paginate(newSelectedIndex: pagination.prevPageStart(from: clampedSelected))
            default:
                break
            }

            // Fallback character check for '+'/'='/'-' on non-US keyboard layouts
            if characters == "=" || characters == "+" {
                return .paginate(newSelectedIndex: pagination.nextPageStart(from: clampedSelected))
            }
            if characters == "-" {
                if allowHyphenInToken && currentRow == 0 && !isExpanded {
                    return .appendRawChar("-")
                }
                return .paginate(newSelectedIndex: pagination.prevPageStart(from: clampedSelected))
            }

            // Number selection keys 1..currentRowCount on current row
            if characters.count == 1,
               let digit = Int(characters),
               (1...currentRowRange.count).contains(digit) {
                let targetIdx = currentRowRange.lowerBound + (digit - 1)
                if targetIdx < candidateCount {
                    return .selectCandidate(index: targetIdx)
                }
            }
        }

        // Printable ASCII characters
        if let ch = characters.first, ch.isASCII {
            if ch.isLetter || (isComposing && (ch.isNumber || ch == "_" || (ch == "-" && allowHyphenInToken))) {
                return .appendRawChar(ch)
            }
            if MixedTextFormatter.handledPunctuationKeys.contains(ch) {
                if (ch == "." || ch == ":"),
                   isComposing,
                   let last = rawBufferLastChar,
                   (last.isLetter || last.isNumber) {
                    return .appendRawChar(ch)
                }
                return .handlePunctuation(ch)
            }
            // Any remaining printable ASCII symbol while composing (`/`, `@`, `#`, `%`, `&`, `*`,
            // `~`, `` ` ``, `{`, `}`, `|`, or `-`/`=`/`+` when no candidates exist) must commit the
            // active composition and emit the symbol instead of passing through raw to the host app,
            // which otherwise wipes marked text while leaving `CompositionSession` & candidate UI orphaned.
            if isComposing, let ascii = ch.asciiValue, ascii >= 0x21 && ascii <= 0x7E {
                return .handlePunctuation(ch)
            }
        }

        return .passThrough
    }

    public enum PassThroughSessionBufferUpdate: Equatable, Sendable {
        case none
        case clear
        case deleteLast(Int)
        case append(String)
    }

    public struct PassThroughKeyEffect: Equatable, Sendable {
        public let clearsPendingEnglishAutoSpace: Bool
        public let triggersBackspaceUndo: Bool
        public let resetsQuoteState: Bool
        public let sessionBufferUpdate: PassThroughSessionBufferUpdate

        public init(
            clearsPendingEnglishAutoSpace: Bool,
            triggersBackspaceUndo: Bool,
            resetsQuoteState: Bool,
            sessionBufferUpdate: PassThroughSessionBufferUpdate
        ) {
            self.clearsPendingEnglishAutoSpace = clearsPendingEnglishAutoSpace
            self.triggersBackspaceUndo = triggersBackspaceUndo
            self.resetsQuoteState = resetsQuoteState
            self.sessionBufferUpdate = sessionBufferUpdate
        }
    }

    /// Pure state-sync effect for `.passThrough` keyDown events so printable pass-through symbols
    /// (`/`, `-`, `_`, `=`, `@`, `#`, `~`, `+`, `*`, `%`, `&`, `` ` ``, digits, etc.) always disarm
    /// `pendingEnglishAutoSpace` and stay synchronized with `ContextProvider.sessionBuffer`.
    public static func passThroughEffect(
        keyCode: UInt16,
        characters: String,
        hasCommand: Bool,
        hasControl: Bool,
        hasOption: Bool
    ) -> PassThroughKeyEffect {
        if keyCode == 51 {
            return PassThroughKeyEffect(
                clearsPendingEnglishAutoSpace: true,
                triggersBackspaceUndo: true,
                resetsQuoteState: hasCommand || hasOption,
                sessionBufferUpdate: (hasCommand || hasOption) ? .clear : .deleteLast(1)
            )
        }
        if keyCode == 49 && !hasCommand && !hasControl && !hasOption {
            return PassThroughKeyEffect(
                clearsPendingEnglishAutoSpace: true,
                triggersBackspaceUndo: false,
                resetsQuoteState: false,
                sessionBufferUpdate: .append(" ")
            )
        }
        if keyCode == 36
            || keyCode == 48
            || keyCode == 53
            || keyCode == 115
            || keyCode == 117
            || keyCode == 119
            || (123...126).contains(keyCode)
            || hasCommand
            || hasControl {
            return PassThroughKeyEffect(
                clearsPendingEnglishAutoSpace: true,
                triggersBackspaceUndo: false,
                resetsQuoteState: true,
                sessionBufferUpdate: .clear
            )
        }

        let isPrintablePassThrough = !characters.isEmpty && characters.unicodeScalars.allSatisfy { scalar in
            let v = scalar.value
            return v >= 0x21 && v != 0x7F && !(v >= 0xF700 && v <= 0xF8FF)
        }
        if isPrintablePassThrough {
            return PassThroughKeyEffect(
                clearsPendingEnglishAutoSpace: true,
                triggersBackspaceUndo: false,
                resetsQuoteState: false,
                sessionBufferUpdate: .append(characters)
            )
        }

        return PassThroughKeyEffect(
            clearsPendingEnglishAutoSpace: false,
            triggersBackspaceUndo: false,
            resetsQuoteState: false,
            sessionBufferUpdate: .none
        )
    }
}

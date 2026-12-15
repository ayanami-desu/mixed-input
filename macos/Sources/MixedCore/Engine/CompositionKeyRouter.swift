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
    public static func computeAdaptiveColumns(
        totalCandidates: Int,
        columns: Int = 7,
        columnNaturalWidths: [Double],
        horizontalPadding: Double = 6,
        rightAccessoryWidth: Double = 0,
        minColumnWidth: Double = 40,
        rowHeight: Double = 28,
        maxVisibleGridRows: Int = 4,
        cellHorizontalInset: Double = 5,
        numberSlotWidth: Double = 8,
        numberTextGap: Double = 2
    ) -> CandidateGridMetrics {
        let safeCols = max(1, columns)
        let gridItemCount = max(0, totalCandidates - safeCols)
        let gridRows = (gridItemCount + safeCols - 1) / safeCols
        let safeAccessory = max(0, ceil(rightAccessoryWidth))

        var widths: [Double] = []
        widths.reserveCapacity(safeCols)
        var origins: [Double] = []
        origins.reserveCapacity(safeCols)
        var cursorX = horizontalPadding
        for col in 0..<safeCols {
            let natural = col < columnNaturalWidths.count ? ceil(columnNaturalWidths[col]) : 0
            let w = max(minColumnWidth, natural)
            origins.append(cursorX)
            widths.append(w)
            cursorX += w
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

        let safePageSize = max(1, pageSize)

        // Navigation, expansion & pagination while composing with candidates
        if isComposing && candidateCount > 0 {
            let clampedSelected = min(max(0, selectedIndex), candidateCount - 1)
            let currentPage = clampedSelected / safePageSize
            let hasMultipleRows = candidateCount > safePageSize

            switch keyCode {
            case 123: // Left arrow: navigate candidates left when expanded or selectedIndex > 0, else move preedit caret left
                if isExpanded {
                    let prev = max(0, clampedSelected - 1)
                    if clampedSelected >= safePageSize && prev < safePageSize {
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
                    if clampedSelected < safePageSize {
                        return .setExpanded(expanded: false, newSelectedIndex: clampedSelected)
                    }
                    let prevRow = clampedSelected - safePageSize
                    if prevRow < safePageSize {
                        return .setExpanded(expanded: false, newSelectedIndex: prevRow)
                    }
                    return .moveSelection(newSelectedIndex: prevRow)
                }
                return .moveSelection(newSelectedIndex: max(0, clampedSelected - 1))
            case 125: // Down arrow -> expands into multi-row grid (matching macOS native Chinese IME)
                if hasMultipleRows {
                    if !isExpanded {
                        let target = min(candidateCount - 1, clampedSelected + safePageSize)
                        return .setExpanded(expanded: true, newSelectedIndex: target)
                    }
                    let nextRowTarget = clampedSelected + safePageSize
                    if nextRowTarget < candidateCount {
                        return .moveSelection(newSelectedIndex: nextRowTarget)
                    }
                    let lastRowStart = ((candidateCount - 1) / safePageSize) * safePageSize
                    if clampedSelected < lastRowStart {
                        return .moveSelection(newSelectedIndex: candidateCount - 1)
                    }
                    return .moveSelection(newSelectedIndex: clampedSelected)
                }
                return .moveSelection(newSelectedIndex: (clampedSelected + 1) % candidateCount)
            case 48: // Tab -> expands into multi-row grid or advances row
                if hasMultipleRows {
                    if !isExpanded {
                        let target = min(candidateCount - 1, clampedSelected + safePageSize)
                        return .setExpanded(expanded: true, newSelectedIndex: target)
                    }
                    let nextPageStart = (currentPage + 1) * safePageSize
                    let target = nextPageStart < candidateCount ? nextPageStart : 0
                    return .moveSelection(newSelectedIndex: target)
                }
                return .moveSelection(newSelectedIndex: (clampedSelected + 1) % candidateCount)
            case 116: // PageUp
                return .paginate(newSelectedIndex: max(0, clampedSelected - safePageSize))
            case 121: // PageDown
                return .paginate(newSelectedIndex: min(candidateCount - 1, clampedSelected + safePageSize))
            case 24, 69: // '=' or numpad '+' -> next page (always consumed while composing)
                let nextPageStart = (currentPage + 1) * safePageSize
                let target = nextPageStart < candidateCount ? nextPageStart : (currentPage * safePageSize)
                return .paginate(newSelectedIndex: target)
            case 27, 78: // '-' or numpad '-' -> insert hyphen inside active English/tech tokens on Page 1, else previous page
                if keyCode == 27 && allowHyphenInToken && currentPage == 0 && !isExpanded {
                    return .appendRawChar("-")
                }
                let prevPageStart = max(0, (currentPage - 1) * safePageSize)
                return .paginate(newSelectedIndex: prevPageStart)
            default:
                break
            }

            // Fallback character check for '+'/'='/'-' on non-US keyboard layouts
            if characters == "=" || characters == "+" {
                let nextPageStart = (currentPage + 1) * safePageSize
                let target = nextPageStart < candidateCount ? nextPageStart : (currentPage * safePageSize)
                return .paginate(newSelectedIndex: target)
            }
            if characters == "-" {
                if allowHyphenInToken && currentPage == 0 && !isExpanded {
                    return .appendRawChar("-")
                }
                let prevPageStart = max(0, (currentPage - 1) * safePageSize)
                return .paginate(newSelectedIndex: prevPageStart)
            }

            // Number selection keys 1..pageSize on current page
            if characters.count == 1,
               let digit = Int(characters),
               (1...safePageSize).contains(digit) {
                let targetIdx = currentPage * safePageSize + (digit - 1)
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
                resetsQuoteState: false,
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
                resetsQuoteState: keyCode == 36,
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

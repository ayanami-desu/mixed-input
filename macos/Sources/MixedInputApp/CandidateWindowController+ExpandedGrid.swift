import AppKit
import MixedCore

@MainActor
extension CandidateWindowController {
    func detachExpandedHierarchy() {
        expandedTopBar?.removeFromSuperview()
        expandedTopDivider?.removeFromSuperview()
        expandedScrollView?.removeFromSuperview()
        expandedTopCells.removeAll(keepingCapacity: true)
        expandedGridCells.removeAll(keepingCapacity: true)
        expandedGridRowSlotsByRow.removeAll(keepingCapacity: true)
        expandedLayoutState = nil
        for slot in expandedGridRowPool {
            slot.hideAll()
        }
    }


    private func ensureExpandedHierarchy() {
        if expandedTopBar == nil {
            let accentCGColor = resolvedCGColor(.controlAccentColor)
            let hairlineCGColor = resolvedCGColor(NSColor.separatorColor.withAlphaComponent(0.35))
            let topDividerCGColor = resolvedCGColor(NSColor.separatorColor.withAlphaComponent(0.45))

            let topBar = FlippedDocumentView()
            topBar.wantsLayer = true
            topBar.translatesAutoresizingMaskIntoConstraints = true
            topBar.autoresizingMask = [.minYMargin]

            let topPillView = SelectionPillView(cornerRadius: Self.cellPillHeight / 2, accentCGColor: accentCGColor)
            topBar.addSubview(topPillView)

            var topPool: [CandidateCellView] = []
            topPool.reserveCapacity(Self.pageSize)
            for slot in 0..<Self.pageSize {
                let cell = makeUniformGridCell(text: "", number: slot + 1, globalIndex: slot, frame: .zero, isSelected: false)
                cell.isHidden = true
                topBar.addSubview(cell)
                topPool.append(cell)
            }

            let pageLabel = makePageIndicatorLabel(currentRow: 0, totalRows: 1)
            pageLabel.translatesAutoresizingMaskIntoConstraints = true
            pageLabel.alignment = .right
            topBar.addSubview(pageLabel)

            let chevronButton = makeExpandToggleButton(isExpanded: true, useAutoLayout: false)
            topBar.addSubview(chevronButton)

            let topDivider = NSView()
            topDivider.wantsLayer = true
            topDivider.layer?.backgroundColor = topDividerCGColor
            topDivider.translatesAutoresizingMaskIntoConstraints = true
            topDivider.autoresizingMask = [.minYMargin]

            let scrollView = NSScrollView()
            scrollView.hasHorizontalScroller = false
            scrollView.autohidesScrollers = true
            scrollView.scrollerStyle = .overlay
            scrollView.drawsBackground = false
            scrollView.borderType = .noBorder
            scrollView.wantsLayer = true
            scrollView.translatesAutoresizingMaskIntoConstraints = true
            scrollView.autoresizingMask = [.minYMargin]

            let docView = FlippedDocumentView(frame: .zero)
            docView.wantsLayer = true

            let poolCapacity = CandidateGridVirtualization.poolCapacity(maxVisibleGridRows: Self.maxVisibleGridRows)
            var hairlines: [NSView] = []
            hairlines.reserveCapacity(poolCapacity)
            // Add hairlines first (z = -1), then floating pill (z = 0), then pooled cells (z = 10)
            for _ in 0..<poolCapacity {
                let hairline = NSView(frame: .zero)
                hairline.translatesAutoresizingMaskIntoConstraints = true
                hairline.wantsLayer = true
                hairline.layer?.zPosition = -1
                hairline.layer?.backgroundColor = hairlineCGColor
                hairline.isHidden = true
                docView.addSubview(hairline)
                hairlines.append(hairline)
            }

            let gridPillView = SelectionPillView(cornerRadius: Self.cellPillHeight / 2, accentCGColor: accentCGColor)
            docView.addSubview(gridPillView)

            var rowPool: [ExpandedGridRowSlot] = []
            rowPool.reserveCapacity(poolCapacity)
            for slotIndex in 0..<poolCapacity {
                var slotCells: [CandidateCellView] = []
                slotCells.reserveCapacity(Self.pageSize)
                for col in 0..<Self.pageSize {
                    let cell = makeUniformGridCell(text: "", number: nil, globalIndex: col, frame: .zero, isSelected: false)
                    cell.isHidden = true
                    docView.addSubview(cell)
                    slotCells.append(cell)
                }
                rowPool.append(ExpandedGridRowSlot(cells: slotCells, hairline: hairlines[slotIndex]))
            }

            scrollView.documentView = docView
            scrollView.contentView.postsBoundsChangedNotifications = true
            NotificationCenter.default.addObserver(
                self,
                selector: #selector(handleExpandedClipViewBoundsDidChange(_:)),
                name: NSView.boundsDidChangeNotification,
                object: scrollView.contentView
            )

            expandedTopBar = topBar
            expandedTopCellPool = topPool
            expandedTopPillView = topPillView
            expandedPageLabel = pageLabel
            expandedChevronButton = chevronButton
            expandedTopDivider = topDivider
            expandedScrollView = scrollView
            expandedDocView = docView
            expandedGridPillView = gridPillView
            expandedGridRowPool = rowPool
        }

        if let topBar = expandedTopBar, topBar.superview !== effectView {
            effectView.addSubview(topBar)
        }
        if let topDivider = expandedTopDivider, topDivider.superview !== effectView {
            effectView.addSubview(topDivider)
        }
        if let scrollView = expandedScrollView, scrollView.superview !== effectView {
            effectView.addSubview(scrollView)
        }
    }


    private func gridRowRect(forGridRow gridRow: Int, state: ExpandedLayoutState) -> NSRect {
        let rowY = CGFloat(gridRow) * state.rowHeight
        return NSRect(x: 0, y: rowY, width: state.panelWidth, height: state.rowHeight)
    }

    private func gridCellFrame(forCandidateIndex globalIndex: Int, state: ExpandedLayoutState) -> NSRect? {
        guard globalIndex >= state.topCount, globalIndex < renderedCandidates.count else { return nil }
        let gridOffset = globalIndex - state.topCount
        let gridRow = gridOffset / state.metrics.columns
        let col = gridOffset % state.metrics.columns
        let rowY = CGFloat(gridRow) * state.rowHeight
        let cellX = CGFloat(state.metrics.columnX(forColumn: col))
        let cellW = CGFloat(state.metrics.cellWidth(forColumn: col, interColumnGap: Double(Self.interColumnGap)))
        return NSRect(x: cellX, y: rowY + state.gridCellYOffset, width: cellW, height: Self.cellPillHeight)
    }

    @objc private func handleExpandedClipViewBoundsDidChange(_ notification: Notification) {
        guard !isUpdatingExpandedLayout, renderedExpanded else { return }
        syncVisibleExpandedGridRows()
    }

    private func configureGridRowSlot(
        _ slot: ExpandedGridRowSlot,
        forGridRow gridRow: Int,
        state: ExpandedLayoutState
    ) {
        slot.assignedGridRow = gridRow
        let rowY = CGFloat(gridRow) * state.rowHeight

        if gridRow == 0 {
            if !slot.hairline.isHidden { slot.hairline.isHidden = true }
        } else {
            let hairlineFrame = NSRect(
                x: Self.horizontalPadding,
                y: rowY,
                width: state.panelWidth - Self.horizontalPadding * 2,
                height: 0.5
            )
            if slot.hairline.frame != hairlineFrame {
                slot.hairline.frame = hairlineFrame
            }
            if slot.hairline.isHidden { slot.hairline.isHidden = false }
        }

        let cols = state.metrics.columns
        for col in 0..<cols {
            let cell = slot.cells[col]
            let globalIdx = state.topCount + gridRow * cols + col
            if globalIdx < renderedCandidates.count {
                let cellX = CGFloat(state.metrics.columnX(forColumn: col))
                let cellW = CGFloat(state.metrics.cellWidth(forColumn: col, interColumnGap: Double(Self.interColumnGap)))
                let cellFrame = NSRect(x: cellX, y: rowY + state.gridCellYOffset, width: cellW, height: Self.cellPillHeight)
                let cellNumber = state.pagination.displayNumber(forCandidateIndex: globalIdx, selectedIndex: renderedSelectedIndex)
                let isSelected = (globalIdx == renderedSelectedIndex)

                cell.configure(
                    text: renderedCandidates[globalIdx],
                    number: cellNumber,
                    globalIndex: globalIdx,
                    isSelected: isSelected
                )
                if cell.isHidden { cell.isHidden = false }
                if cell.frame != cellFrame {
                    cell.frame = cellFrame
                    cell.needsLayout = true
                }
                expandedGridCells[globalIdx] = cell
            } else if !cell.isHidden {
                cell.isHidden = true
            }
        }
    }

    func syncVisibleExpandedGridRows(forceReconfigure: Bool = false) {
        guard renderedExpanded,
              let state = expandedLayoutState,
              let scrollView = expandedScrollView,
              !expandedGridRowPool.isEmpty else {
            return
        }

        let visibleBounds = scrollView.contentView.bounds
        let visibleHeight = visibleBounds.height > 0 ? Double(visibleBounds.height) : state.metrics.viewportHeight
        let desiredRange = CandidateGridVirtualization.visibleRowRange(
            visibleMinY: Double(visibleBounds.minY),
            visibleHeight: visibleHeight,
            rowHeight: Double(state.rowHeight),
            gridRowCount: state.metrics.gridRowCount,
            overscanRows: 1,
            maxMaterializedRows: expandedGridRowPool.count
        )

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        defer { CATransaction.commit() }

        if forceReconfigure {
            expandedGridCells.removeAll(keepingCapacity: true)
            expandedGridRowSlotsByRow.removeAll(keepingCapacity: true)
            for (slotIdx, gridRow) in desiredRange.enumerated() {
                let slot = expandedGridRowPool[slotIdx]
                configureGridRowSlot(slot, forGridRow: gridRow, state: state)
                expandedGridRowSlotsByRow[gridRow] = slot
            }
            for slotIdx in desiredRange.count..<expandedGridRowPool.count {
                expandedGridRowPool[slotIdx].hideAll()
            }
            return
        }

        var freeSlots: [ExpandedGridRowSlot] = []
        freeSlots.reserveCapacity(expandedGridRowPool.count)
        for slot in expandedGridRowPool where slot.assignedGridRow == nil {
            freeSlots.append(slot)
        }

        let obsoleteRows = expandedGridRowSlotsByRow.keys.filter { !desiredRange.contains($0) }
        for oldRow in obsoleteRows {
            if let slot = expandedGridRowSlotsByRow.removeValue(forKey: oldRow) {
                for idx in state.pagination.rowRange(forRow: oldRow + 1) {
                    expandedGridCells.removeValue(forKey: idx)
                }
                slot.assignedGridRow = nil
                freeSlots.append(slot)
            }
        }

        for gridRow in desiredRange where expandedGridRowSlotsByRow[gridRow] == nil {
            guard let slot = freeSlots.popLast() else { break }
            configureGridRowSlot(slot, forGridRow: gridRow, state: state)
            expandedGridRowSlotsByRow[gridRow] = slot
        }

        for slot in freeSlots {
            slot.hideAll()
        }
    }


    func updateExpandedSelectionInPlace(to newSelected: Int, pagination: CandidateRowPagination) {
        let oldSelected = renderedSelectedIndex
        guard oldSelected != newSelected else { return }

        let firstRowSize = pagination.firstRowSize
        let oldRow = pagination.rowIndex(for: oldSelected)
        let newRow = pagination.rowIndex(for: newSelected)
        let shouldAnimate = !reduceMotion

        CATransaction.begin()

        // Update cell selection appearance in sync with the sliding pill
        expandedCell(at: oldSelected, firstRowSize: firstRowSize)?.setSelected(false, animated: shouldAnimate)
        expandedCell(at: newSelected, firstRowSize: firstRowSize)?.setSelected(true, animated: shouldAnimate)

        // Update displayed leading numbers in sync when active row changes
        if oldRow != newRow {
            for row in [oldRow, newRow] {
                for idx in pagination.rowRange(forRow: row) {
                    let num = pagination.displayNumber(forCandidateIndex: idx, selectedIndex: newSelected)
                    expandedCell(at: idx, firstRowSize: firstRowSize)?.setNumber(num, animated: shouldAnimate)
                }
            }
        }

        renderedSelectedIndex = newSelected
        updatePageLabel(expandedPageLabel, row: newRow, totalRows: pagination.totalRows, animated: shouldAnimate)

        let wasInTop = oldSelected < firstRowSize
        let nowInTop = newSelected < firstRowSize

        if nowInTop {
            expandedGridPillView?.isHidden = true
            if let pillView = expandedTopPillView, let cell = expandedTopCells[newSelected] {
                if !wasInTop && shouldAnimate {
                    // Entering Row 0 from Row 1: start just below the target cell for a continuous rise
                    var entryFrame = cell.frame
                    entryFrame.origin.y += 12
                    setPillFrameImmediately(pillView, to: entryFrame)
                }
                pillView.isHidden = false
                animatePill(pillView, to: cell.frame, animated: shouldAnimate)
            }
        } else {
            expandedTopPillView?.isHidden = true
            if let state = expandedLayoutState {
                if let pillView = expandedGridPillView,
                   let targetCellFrame = gridCellFrame(forCandidateIndex: newSelected, state: state) {
                    if wasInTop && shouldAnimate {
                        // Entering Row 1 from Row 0: start slightly above the target cell for a continuous drop
                        var entryFrame = targetCellFrame
                        entryFrame.origin.y -= 12
                        setPillFrameImmediately(pillView, to: entryFrame)
                    }
                    pillView.isHidden = false
                    animatePill(pillView, to: targetCellFrame, animated: shouldAnimate)
                }
                let targetRowRect = gridRowRect(forGridRow: newRow - 1, state: state)
                smoothScrollGridToVisible(targetRowRect, animated: shouldAnimate)
                syncVisibleExpandedGridRows()
            }
        }

        CATransaction.commit()
    }

    static func visibleScreenFrame(near cursorRect: NSRect) -> NSRect {
        let anchorPoint = (cursorRect != .zero) ? cursorRect.origin : NSEvent.mouseLocation
        let screen = NSScreen.screens.first(where: { $0.frame.contains(anchorPoint) })
            ?? NSScreen.main
            ?? NSScreen.screens.first
        return screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
    }

    static func maxBarWidth(near cursorRect: NSRect) -> CGFloat {
        let visibleWidth = visibleScreenFrame(near: cursorRect).width
        return min(max(440, floor(visibleWidth * 0.48)), 580)
    }


    // MARK: - Expanded Uniform-Column Vertically Scrollable Grid

    func renderExpandedScrollableGrid(
        candidates: [String],
        selectedIndex: Int,
        pagination: CandidateRowPagination,
        firstRowLayout: CollapsedBarLayout,
        near cursorRect: NSRect,
        wasVisible: Bool,
        animateFromExpand: Bool,
        previousPillRect: NSRect?
    ) {
        ensureExpandedHierarchy()
        guard let topBar = expandedTopBar,
              let topPillView = expandedTopPillView,
              let pageLabel = expandedPageLabel,
              let chevronButton = expandedChevronButton,
              let topDivider = expandedTopDivider,
              let scrollView = expandedScrollView,
              let docView = expandedDocView,
              let gridPillView = expandedGridPillView else {
            return
        }

        isUpdatingExpandedLayout = true
        defer { isUpdatingExpandedLayout = false }

        let cols = Self.pageSize
        let topCount = pagination.rowRange(forRow: 0).count
        let totalRows = pagination.totalRows
        let currentRow = pagination.rowIndex(for: selectedIndex)

        // 1. Reserve a dedicated right-side accessory gutter for `currentRow/totalRows` + collapse chevron.
        let maxIndicatorWidth = ("\(totalRows)/\(totalRows)" as NSString)
            .size(withAttributes: Self.indicatorMeasureAttrs).width
        let rightAccessoryWidth = Double(max(ceil(maxIndicatorWidth) + Self.labelHorizontalPadding + 20, 44))

        // 2. Decide between aligned short-word grid vs Apple-style free-flow Row 0 (for long sentences
        //    when Row 0 has fewer than `cols` items or any Row-0 item exceeds `maxExpandedColumnWidth`).
        let row0HasWideCandidate = (topCount < cols)
            || (0..<topCount).contains { requiredGridColumnWidth(for: candidates[$0]) > Double(Self.maxExpandedColumnWidth) }

        var columnNaturalWidths = Array(repeating: 0.0, count: cols)
        let measureStartIdx = row0HasWideCandidate ? topCount : 0
        for idx in measureStartIdx..<candidates.count {
            let col = row0HasWideCandidate ? ((idx - topCount) % cols) : (idx % cols)
            let desired = min(requiredGridColumnWidth(for: candidates[idx]), Double(Self.maxExpandedColumnWidth))
            columnNaturalWidths[col] = max(columnNaturalWidths[col], desired)
        }

        let metrics = CandidateGridMetrics.computeAdaptiveColumns(
            totalCandidates: candidates.count,
            columns: cols,
            firstRowCount: topCount,
            columnNaturalWidths: columnNaturalWidths,
            horizontalPadding: Double(Self.horizontalPadding),
            rightAccessoryWidth: rightAccessoryWidth,
            minColumnWidth: Double(Self.minExpandedColumnWidth),
            rowHeight: Double(Self.gridRowHeight),
            maxVisibleGridRows: Self.maxVisibleGridRows,
            cellHorizontalInset: Double(Self.cellHorizontalInset),
            numberSlotWidth: Double(Self.numberSlotWidth),
            numberTextGap: Double(Self.numberTextGap),
            minPanelWidth: row0HasWideCandidate ? firstRowLayout.panelWidth : 0
        )

        let panelWidth = CGFloat(metrics.panelWidth)
        let rowHeight = CGFloat(metrics.rowHeight)
        let viewportHeight = CGFloat(metrics.viewportHeight)
        let documentHeight = CGFloat(metrics.documentHeight)
        let gridCellYOffset = floor((rowHeight - Self.cellPillHeight) / 2)

        let layoutState = ExpandedLayoutState(
            metrics: metrics,
            pagination: pagination,
            topCount: topCount,
            rowHeight: rowHeight,
            gridCellYOffset: gridCellYOffset,
            panelWidth: panelWidth
        )
        expandedLayoutState = layoutState

        let totalHeight = Self.topRowHeight + 0.5 + viewportHeight + 4
        let targetFrame = Self.clampedFrame(size: NSSize(width: panelWidth, height: totalHeight), near: cursorRect)
        let shouldAnimate = !reduceMotion

        CATransaction.begin()
        CATransaction.setDisableActions(true)

        if !(animateFromExpand && shouldAnimate), panel.frame != targetFrame {
            panel.setFrame(targetFrame, display: false)
        }

        // Lay out topBar, topDivider, and scrollView using manual frames pinned to the top of effectView.
        // With `autoresizingMask = [.minYMargin]`, animated panel growth smoothly preserves top pinning.
        let containerHeight = effectView.bounds.height
        topBar.frame = NSRect(x: 0, y: containerHeight - Self.topRowHeight, width: panelWidth, height: Self.topRowHeight)
        topDivider.frame = NSRect(x: 0, y: containerHeight - Self.topRowHeight - 0.5, width: panelWidth, height: 0.5)
        scrollView.frame = NSRect(x: 0, y: containerHeight - Self.topRowHeight - 0.5 - viewportHeight, width: panelWidth, height: viewportHeight)

        // 3. Configure persistent Row 0 pool in place (free-flow at full natural widths for long sentences;
        //    column-aligned for short words).
        expandedTopCells.removeAll(keepingCapacity: true)
        let topCellY = floor((Self.topRowHeight - Self.cellPillHeight) / 2)
        var freeFlowCursorX = Self.horizontalPadding

        for col in 0..<cols {
            let cell = expandedTopCellPool[col]
            if col < topCount {
                let cellFrame: NSRect
                if row0HasWideCandidate {
                    let cellW = CGFloat(firstRowLayout.cellWidths[col])
                    cellFrame = NSRect(x: freeFlowCursorX, y: topCellY, width: cellW, height: Self.cellPillHeight)
                    freeFlowCursorX += cellW + Self.interColumnGap
                } else {
                    let cellX = CGFloat(metrics.columnX(forColumn: col))
                    let cellW = CGFloat(metrics.cellWidth(forColumn: col, interColumnGap: Double(Self.interColumnGap)))
                    cellFrame = NSRect(x: cellX, y: topCellY, width: cellW, height: Self.cellPillHeight)
                }
                let cellNumber = pagination.displayNumber(forCandidateIndex: col, selectedIndex: selectedIndex)
                cell.configure(
                    text: candidates[col],
                    number: cellNumber,
                    globalIndex: col,
                    isSelected: col == selectedIndex
                )
                if cell.isHidden { cell.isHidden = false }
                if cell.frame != cellFrame {
                    cell.frame = cellFrame
                    cell.needsLayout = true
                }
                expandedTopCells[col] = cell
            } else if !cell.isHidden {
                cell.isHidden = true
            }
        }

        // Right-aligned page indicator + collapse chevron using manual frame layout
        let btnW: CGFloat = 16
        let btnH: CGFloat = 18
        let btnX = panelWidth - Self.horizontalPadding - btnW
        chevronButton.frame = NSRect(x: btnX, y: floor((Self.topRowHeight - btnH) / 2), width: btnW, height: btnH)

        let pageText = "\(currentRow + 1)/\(totalRows)"
        if pageLabel.stringValue != pageText {
            pageLabel.stringValue = pageText
        }
        let lblW = ceil(maxIndicatorWidth) + Self.labelHorizontalPadding + Self.labelSafetyMargin
        let lblH: CGFloat = 14
        pageLabel.frame = NSRect(
            x: btnX - 2 - lblW,
            y: floor((Self.topRowHeight - lblH) / 2),
            width: lblW,
            height: lblH
        )

        // 4. Size documentView to full documentHeight for native overlay scrollers and momentum scrolling.
        scrollView.hasVerticalScroller = metrics.gridRowCount > metrics.visibleGridRows
        let docFrame = NSRect(x: 0, y: 0, width: panelWidth, height: documentHeight)
        if docView.frame != docFrame {
            docView.frame = docFrame
        }
        scrollView.tile()

        let clipView = scrollView.contentView
        let maxScrollY = max(0, documentHeight - viewportHeight)
        let targetScrollY: CGFloat
        if selectedIndex < topCount {
            targetScrollY = 0
        } else {
            let selectedRowRect = gridRowRect(forGridRow: currentRow - 1, state: layoutState)
            let currentOriginY = min(max(0, clipView.bounds.origin.y), maxScrollY)
            if selectedRowRect.minY < currentOriginY {
                targetScrollY = selectedRowRect.minY
            } else if selectedRowRect.maxY > currentOriginY + viewportHeight {
                targetScrollY = selectedRowRect.maxY - viewportHeight
            } else {
                targetScrollY = currentOriginY
            }
        }
        let clampedScrollOrigin = NSPoint(x: 0, y: min(max(0, targetScrollY), maxScrollY))
        if clipView.bounds.origin != clampedScrollOrigin {
            clipView.setBoundsOrigin(clampedScrollOrigin)
        }
        scrollView.reflectScrolledClipView(clipView)

        CATransaction.commit()

        // 5. Materialize only the visible rows (+1 overscan above & below) into the bounded 6-row pool.
        syncVisibleExpandedGridRows(forceReconfigure: true)

        if animateFromExpand && shouldAnimate {
            animatePanelFrame(to: targetFrame, duration: 0.36)
            animateGridReveal(divider: topDivider, scrollView: scrollView)
            animateChevronPop(chevronButton)
        } else {
            topDivider.layer?.removeAllAnimations()
            scrollView.layer?.removeAllAnimations()
        }

        // Position selection pill cleanly (computing grid cell frame directly from CandidateGridMetrics)
        if selectedIndex < topCount, let cell = expandedTopCells[selectedIndex] {
            gridPillView.isHidden = true
            topPillView.isHidden = false
            if animateFromExpand && shouldAnimate, let prev = previousPillRect {
                let startFrame = NSRect(x: prev.minX, y: cell.frame.minY, width: prev.width, height: Self.cellPillHeight)
                setPillFrameImmediately(topPillView, to: startFrame)
                animatePill(topPillView, to: cell.frame, animated: true)
            } else {
                setPillFrameImmediately(topPillView, to: cell.frame)
            }
        } else if let targetCellFrame = gridCellFrame(forCandidateIndex: selectedIndex, state: layoutState) {
            topPillView.isHidden = true
            gridPillView.isHidden = false
            if animateFromExpand && shouldAnimate {
                var entryFrame = targetCellFrame
                entryFrame.origin.y -= 10
                if let prev = previousPillRect {
                    entryFrame.origin.x = prev.minX
                    entryFrame.size.width = max(prev.width, 28)
                }
                setPillFrameImmediately(gridPillView, to: entryFrame)
                animatePill(gridPillView, to: targetCellFrame, animated: true)
            } else {
                setPillFrameImmediately(gridPillView, to: targetCellFrame)
            }
        } else {
            topPillView.isHidden = true
            gridPillView.isHidden = true
        }

        if !wasVisible {
            presentPanelWithPopIn(animated: shouldAnimate)
        } else if !panel.isVisible {
            panel.orderFront(nil)
        }
    }

}

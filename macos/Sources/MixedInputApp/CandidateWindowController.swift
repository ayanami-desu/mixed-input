import AppKit
import MixedCore

/// Flipped NSView so NSScrollView document coordinates start cleanly at the top-left (y = 0).
private final class FlippedDocumentView: NSView {
    override var isFlipped: Bool { true }
}

/// Native macOS-style expandable floating HUD candidate window:
/// - Collapsed state: compact single horizontal row (5 candidates + `⌄` expand button)
/// - Expanded state: top numbered bar (Row 0) + subtle separator + vertically scrollable uniform-column grid
///   (`NSScrollView` supporting trackpad/mouse-wheel scrolling & keyboard auto-scroll), where every row has
///   identical width, strictly aligned equal-width columns, and thin horizontal row hairlines.
@MainActor
final class CandidateWindowController {
    static let shared = CandidateWindowController()
    static let pageSize = 7
    static let maxVisibleGridRows = 4

    private let panel: NSPanel
    private let effectView: NSVisualEffectView
    private var onCandidateClicked: ((Int) -> Void)?
    private var onToggleExpand: (() -> Void)?

    private static let horizontalPadding: CGFloat = 10
    private static let topRowHeight: CGFloat = 36
    private static let gridRowHeight: CGFloat = 32

    private init() {
        panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 380, height: 36),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.level = .popUpMenu
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.ignoresMouseEvents = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]

        effectView = NSVisualEffectView()
        effectView.material = .hudWindow
        effectView.state = .active
        effectView.wantsLayer = true
        effectView.layer?.cornerRadius = 10
        effectView.layer?.masksToBounds = true
        effectView.layer?.borderWidth = 0.5
        effectView.layer?.borderColor = NSColor.separatorColor.withAlphaComponent(0.35).cgColor

        panel.contentView = effectView
    }

    func show(
        candidates: [Candidate],
        selectedIndex: Int,
        isExpanded: Bool = false,
        near cursorRect: NSRect,
        onSelect: @escaping (Int) -> Void,
        onToggleExpand: @escaping () -> Void = {}
    ) {
        guard !candidates.isEmpty else {
            hide()
            return
        }

        self.onCandidateClicked = onSelect
        self.onToggleExpand = onToggleExpand

        let cols = Self.pageSize
        let safeSelected = min(max(0, selectedIndex), candidates.count - 1)
        let totalRows = (candidates.count + cols - 1) / cols
        let effectiveExpanded = isExpanded && totalRows > 1

        effectView.subviews.forEach { $0.removeFromSuperview() }

        if !effectiveExpanded {
            renderCollapsedBar(
                candidates: candidates,
                selectedIndex: safeSelected,
                totalRows: totalRows,
                near: cursorRect
            )
        } else {
            renderExpandedScrollableGrid(
                candidates: candidates,
                selectedIndex: safeSelected,
                totalRows: totalRows,
                near: cursorRect
            )
        }
    }

    func hide() {
        onCandidateClicked = nil
        onToggleExpand = nil
        panel.orderOut(nil)
    }

    // MARK: - Collapsed Single-Row Bar

    private func renderCollapsedBar(
        candidates: [Candidate],
        selectedIndex: Int,
        totalRows: Int,
        near cursorRect: NSRect
    ) {
        let cols = Self.pageSize
        let currentPage = selectedIndex / cols
        let pageStart = currentPage * cols
        let pageEnd = min(pageStart + cols, candidates.count)

        let rowStack = NSStackView()
        rowStack.orientation = .horizontal
        rowStack.alignment = .centerY
        rowStack.spacing = 6
        rowStack.edgeInsets = NSEdgeInsets(top: 5, left: 8, bottom: 5, right: 8)
        rowStack.translatesAutoresizingMaskIntoConstraints = false

        for globalIdx in pageStart..<pageEnd {
            let localNumber = (globalIdx - pageStart) + 1
            let item = makeTopBarCandidateItem(
                text: candidates[globalIdx].text,
                number: localNumber,
                globalIndex: globalIdx,
                isSelected: globalIdx == selectedIndex
            )
            rowStack.addArrangedSubview(item)
        }

        if totalRows > 1 {
            rowStack.addArrangedSubview(makePageIndicatorLabel(currentRow: currentPage, totalRows: totalRows))
            rowStack.addArrangedSubview(makeExpandToggleButton(isExpanded: false))
        }

        // Measure natural single-row width BEFORE constraining to `effectView` so a previously
        // expanded panel height never inflates the collapsed bar size.
        rowStack.layoutSubtreeIfNeeded()
        let naturalWidth = max(ceil(rowStack.fittingSize.width) + 6, 120)
        let targetSize = NSSize(width: naturalWidth, height: Self.topRowHeight)

        effectView.addSubview(rowStack)
        NSLayoutConstraint.activate([
            rowStack.leadingAnchor.constraint(equalTo: effectView.leadingAnchor),
            rowStack.trailingAnchor.constraint(equalTo: effectView.trailingAnchor),
            rowStack.topAnchor.constraint(equalTo: effectView.topAnchor),
            rowStack.bottomAnchor.constraint(equalTo: effectView.bottomAnchor),
        ])

        let frame = Self.clampedFrame(size: targetSize, near: cursorRect)
        panel.setFrame(frame, display: true)
        effectView.layoutSubtreeIfNeeded()
        if !panel.isVisible {
            panel.orderFront(nil)
        }
    }

    // MARK: - Expanded Uniform-Column Vertically Scrollable Grid

    private func renderExpandedScrollableGrid(
        candidates: [Candidate],
        selectedIndex: Int,
        totalRows: Int,
        near cursorRect: NSRect
    ) {
        let cols = Self.pageSize
        let topCount = min(cols, candidates.count)

        let currentRow = selectedIndex / cols

        // 1. Build top bar (Row 0: candidates 0..<7 + row indicator + collapse chevron).
        //    Measure natural width WITH numbers + generous button padding so row indicator & `⌃` chevron are ALWAYS visible
        //    and panel width stays rock-solid whether Row 0 is active or not.
        let topBar = NSStackView()
        topBar.orientation = .horizontal
        topBar.alignment = .centerY
        topBar.spacing = 6
        topBar.edgeInsets = NSEdgeInsets(top: 5, left: Self.horizontalPadding, bottom: 5, right: Self.horizontalPadding)
        topBar.translatesAutoresizingMaskIntoConstraints = false

        var topNaturalWidthWithNumbers: CGFloat = Self.horizontalPadding * 2 + 72 // row indicator + chevron + right buffer
        let topFont = NSFont.systemFont(ofSize: 15, weight: .medium)
        let topAttrs: [NSAttributedString.Key: Any] = [.font: topFont]
        for idx in 0..<topCount {
            let num = CandidateGridMetrics.displayNumber(
                forCandidateIndex: idx,
                selectedIndex: selectedIndex,
                pageSize: cols
            )
            let item = makeTopBarCandidateItem(
                text: candidates[idx].text,
                number: num,
                globalIndex: idx,
                isSelected: idx == selectedIndex
            )
            topBar.addArrangedSubview(item)
            let w = ("\(idx + 1) \(candidates[idx].text)" as NSString).size(withAttributes: topAttrs).width + 26
            topNaturalWidthWithNumbers += ceil(w) + 6
        }

        let topSpacer = NSView()
        topSpacer.setContentHuggingPriority(.defaultLow, for: .horizontal)
        topSpacer.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        topBar.addArrangedSubview(topSpacer)
        topBar.addArrangedSubview(makePageIndicatorLabel(currentRow: currentRow, totalRows: totalRows))
        topBar.addArrangedSubview(makeExpandToggleButton(isExpanded: true))

        topBar.layoutSubtreeIfNeeded()
        let topNaturalWidth = Double(max(ceil(topBar.fittingSize.width) + 12, ceil(topNaturalWidthWithNumbers)))

        // 2. Measure widest candidate in the scrollable grid WITH room for `"7 "` prefix so EVERY column
        //    shares one uniform width and never shifts or truncates as `1..7` scrolls down the rows.
        let gridFont = NSFont.systemFont(ofSize: 15, weight: .regular)
        let gridAttrs: [NSAttributedString.Key: Any] = [.font: gridFont]
        var maxGridCellNaturalWidth: Double = 0
        for idx in topCount..<candidates.count {
            let textW = ("7 \(candidates[idx].text)" as NSString).size(withAttributes: gridAttrs).width
            maxGridCellNaturalWidth = max(maxGridCellNaturalWidth, Double(ceil(textW)) + 22.0)
        }

        let metrics = CandidateGridMetrics.compute(
            totalCandidates: candidates.count,
            columns: cols,
            topRowNaturalWidth: topNaturalWidth,
            maxGridCellNaturalWidth: maxGridCellNaturalWidth,
            horizontalPadding: Double(Self.horizontalPadding),
            minColumnWidth: 56,
            rowHeight: Double(Self.gridRowHeight),
            maxVisibleGridRows: Self.maxVisibleGridRows
        )

        let panelWidth = CGFloat(metrics.panelWidth)
        let colWidth = CGFloat(metrics.columnWidth)
        let rowHeight = CGFloat(metrics.rowHeight)
        let viewportHeight = CGFloat(metrics.viewportHeight)
        let documentHeight = CGFloat(metrics.documentHeight)

        // 3. Build vertically scrollable uniform grid document view (candidates 5..<count)
        let scrollView = NSScrollView()
        scrollView.hasVerticalScroller = metrics.gridRowCount > metrics.visibleGridRows
        scrollView.hasHorizontalScroller = false
        scrollView.autohidesScrollers = true
        scrollView.scrollerStyle = .overlay
        scrollView.drawsBackground = false
        scrollView.borderType = .noBorder
        scrollView.translatesAutoresizingMaskIntoConstraints = false

        let docView = FlippedDocumentView(frame: NSRect(x: 0, y: 0, width: panelWidth, height: documentHeight))
        var selectedRowRect: NSRect?

        for gridRow in 0..<metrics.gridRowCount {
            let rowY = CGFloat(gridRow) * rowHeight
            let rowFrame = NSRect(x: 0, y: rowY, width: panelWidth, height: rowHeight)

            // Crisp thin hairline between every grid row (matching Apple's native expanded panel)
            if gridRow > 0 {
                let hairline = NSView(frame: NSRect(x: Self.horizontalPadding, y: rowY, width: panelWidth - Self.horizontalPadding * 2, height: 0.5))
                hairline.wantsLayer = true
                hairline.layer?.backgroundColor = NSColor.separatorColor.withAlphaComponent(0.35).cgColor
                docView.addSubview(hairline)
            }

            for col in 0..<cols {
                let globalIdx = topCount + gridRow * cols + col
                guard globalIdx < candidates.count else { break }
                let isSelected = (globalIdx == selectedIndex)
                if isSelected {
                    selectedRowRect = rowFrame
                }
                let cellX = Self.horizontalPadding + CGFloat(col) * colWidth
                let cellFrame = NSRect(x: cellX, y: rowY + 3, width: colWidth - 4, height: rowHeight - 6)
                let cellNumber = CandidateGridMetrics.displayNumber(
                    forCandidateIndex: globalIdx,
                    selectedIndex: selectedIndex,
                    pageSize: cols
                )
                let cellView = makeUniformGridCell(
                    text: candidates[globalIdx].text,
                    number: cellNumber,
                    globalIndex: globalIdx,
                    frame: cellFrame,
                    isSelected: isSelected
                )
                docView.addSubview(cellView)
            }
        }

        scrollView.documentView = docView

        // 4. Divider between top bar (Row 0) and scrollable grid
        let topDivider = NSView()
        topDivider.wantsLayer = true
        topDivider.layer?.backgroundColor = NSColor.separatorColor.withAlphaComponent(0.45).cgColor
        topDivider.translatesAutoresizingMaskIntoConstraints = false

        effectView.addSubview(topBar)
        effectView.addSubview(topDivider)
        effectView.addSubview(scrollView)

        NSLayoutConstraint.activate([
            topBar.leadingAnchor.constraint(equalTo: effectView.leadingAnchor),
            topBar.trailingAnchor.constraint(equalTo: effectView.trailingAnchor),
            topBar.topAnchor.constraint(equalTo: effectView.topAnchor),
            topBar.heightAnchor.constraint(equalToConstant: Self.topRowHeight),

            topDivider.leadingAnchor.constraint(equalTo: effectView.leadingAnchor),
            topDivider.trailingAnchor.constraint(equalTo: effectView.trailingAnchor),
            topDivider.topAnchor.constraint(equalTo: topBar.bottomAnchor),
            topDivider.heightAnchor.constraint(equalToConstant: 0.5),

            scrollView.leadingAnchor.constraint(equalTo: effectView.leadingAnchor),
            scrollView.trailingAnchor.constraint(equalTo: effectView.trailingAnchor),
            scrollView.topAnchor.constraint(equalTo: topDivider.bottomAnchor),
            scrollView.heightAnchor.constraint(equalToConstant: viewportHeight),
            scrollView.bottomAnchor.constraint(equalTo: effectView.bottomAnchor, constant: -4),
        ])

        let totalHeight = Self.topRowHeight + 0.5 + viewportHeight + 4
        let frame = Self.clampedFrame(size: NSSize(width: panelWidth, height: totalHeight), near: cursorRect)
        panel.setFrame(frame, display: true)
        effectView.layoutSubtreeIfNeeded()

        // Ensure the active row inside the scrollable grid is smoothly visible
        if let targetRect = selectedRowRect {
            docView.scrollToVisible(targetRect)
        } else {
            docView.scroll(NSPoint(x: 0, y: 0))
        }

        panel.orderFront(nil)
    }

    // MARK: - Item Views

    private func makeTopBarCandidateItem(
        text: String,
        number: Int?,
        globalIndex: Int,
        isSelected: Bool
    ) -> NSView {
        let button = NSButton(title: "", target: self, action: #selector(handleCandidateButton(_:)))
        button.tag = globalIndex
        button.isBordered = false

        let attr = NSMutableAttributedString()
        if let number {
            let numColor: NSColor = isSelected ? NSColor.white.withAlphaComponent(0.85) : .secondaryLabelColor
            attr.append(
                NSAttributedString(
                    string: "\(number) ",
                    attributes: [
                        .font: NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .regular),
                        .foregroundColor: numColor,
                    ]
                )
            )
        }
        attr.append(
            NSAttributedString(
                string: text,
                attributes: [
                    .font: NSFont.systemFont(ofSize: 15, weight: isSelected ? .medium : .regular),
                    .foregroundColor: isSelected ? NSColor.white : NSColor.labelColor,
                ]
            )
        )
        button.attributedTitle = attr
        button.setContentHuggingPriority(.required, for: .horizontal)
        button.setContentCompressionResistancePriority(.required, for: .horizontal)

        let pill = NSView()
        pill.wantsLayer = true
        pill.layer?.cornerRadius = 12
        pill.layer?.backgroundColor = isSelected
            ? NSColor.controlAccentColor.cgColor
            : NSColor.clear.cgColor
        pill.translatesAutoresizingMaskIntoConstraints = false
        button.translatesAutoresizingMaskIntoConstraints = false
        pill.addSubview(button)
        NSLayoutConstraint.activate([
            button.leadingAnchor.constraint(equalTo: pill.leadingAnchor, constant: 8),
            button.trailingAnchor.constraint(equalTo: pill.trailingAnchor, constant: -8),
            button.topAnchor.constraint(equalTo: pill.topAnchor, constant: 2),
            button.bottomAnchor.constraint(equalTo: pill.bottomAnchor, constant: -2),
        ])
        return pill
    }

    private func makeUniformGridCell(
        text: String,
        number: Int?,
        globalIndex: Int,
        frame: NSRect,
        isSelected: Bool
    ) -> NSView {
        let cell = NSView(frame: frame)
        cell.wantsLayer = true
        cell.layer?.cornerRadius = 12
        cell.layer?.backgroundColor = isSelected
            ? NSColor.controlAccentColor.cgColor
            : NSColor.clear.cgColor

        let button = NSButton(frame: cell.bounds.insetBy(dx: 6, dy: 0))
        button.tag = globalIndex
        button.target = self
        button.action = #selector(handleCandidateButton(_:))
        button.isBordered = false
        button.alignment = .left
        button.lineBreakMode = .byTruncatingTail

        let attr = NSMutableAttributedString()
        if let number {
            let numColor: NSColor = isSelected ? NSColor.white.withAlphaComponent(0.85) : .secondaryLabelColor
            attr.append(
                NSAttributedString(
                    string: "\(number) ",
                    attributes: [
                        .font: NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .regular),
                        .foregroundColor: numColor,
                    ]
                )
            )
        }
        attr.append(
            NSAttributedString(
                string: text,
                attributes: [
                    .font: NSFont.systemFont(ofSize: 15, weight: isSelected ? .medium : .regular),
                    .foregroundColor: isSelected ? NSColor.white : NSColor.labelColor,
                ]
            )
        )
        button.attributedTitle = attr
        cell.addSubview(button)
        return cell
    }

    private func makePageIndicatorLabel(currentRow: Int, totalRows: Int) -> NSTextField {
        let label = NSTextField(labelWithString: "\(currentRow + 1)/\(totalRows)")
        label.font = NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        label.textColor = .secondaryLabelColor
        label.setContentHuggingPriority(.required, for: .horizontal)
        label.setContentCompressionResistancePriority(.required, for: .horizontal)
        label.sizeToFit()
        return label
    }

    private func makeExpandToggleButton(isExpanded: Bool) -> NSButton {
        let button = NSButton(title: "", target: self, action: #selector(handleExpandToggleButton(_:)))
        button.isBordered = false
        button.toolTip = isExpanded ? "收起候选框" : "展开更多候选"
        let symbolName = isExpanded ? "chevron.up" : "chevron.down"
        if let img = NSImage(systemSymbolName: symbolName, accessibilityDescription: button.toolTip) {
            let cfg = NSImage.SymbolConfiguration(pointSize: 11, weight: .semibold)
            button.image = img.withSymbolConfiguration(cfg)
            button.contentTintColor = .secondaryLabelColor
        } else {
            button.title = isExpanded ? "⌃" : "⌄"
        }
        button.setContentHuggingPriority(.required, for: .horizontal)
        button.setContentCompressionResistancePriority(.required, for: .horizontal)
        button.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            button.widthAnchor.constraint(greaterThanOrEqualToConstant: 20),
            button.heightAnchor.constraint(greaterThanOrEqualToConstant: 20),
        ])
        return button
    }

    @objc private func handleCandidateButton(_ sender: NSButton) {
        onCandidateClicked?(sender.tag)
    }

    @objc private func handleExpandToggleButton(_ sender: NSButton) {
        onToggleExpand?()
    }

    /// Position floating HUD panel below cursor, flipping above cursor if near bottom edge,
    /// and clamping horizontally inside the active screen's visible frame.
    static func clampedFrame(size: NSSize, near cursorRect: NSRect) -> NSRect {
        let hasValidCursor = cursorRect != .zero
        let anchorPoint = hasValidCursor ? cursorRect.origin : NSEvent.mouseLocation
        let screen = NSScreen.screens.first(where: { $0.frame.contains(anchorPoint) })
            ?? NSScreen.main
            ?? NSScreen.screens.first
        let visible = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let margin: CGFloat = 6

        guard hasValidCursor else {
            let originX = visible.midX - size.width / 2
            let originY = visible.minY + max(80, visible.height * 0.2)
            return NSRect(origin: NSPoint(x: originX, y: originY), size: size)
        }

        // Prefer placing directly below the typing line; flip above if insufficient space
        var originY = cursorRect.minY - size.height - margin
        if originY < visible.minY + margin {
            originY = cursorRect.maxY + margin
        }
        originY = min(max(originY, visible.minY + margin), visible.maxY - size.height - margin)

        var originX = cursorRect.minX
        if originX + size.width > visible.maxX - margin {
            originX = visible.maxX - size.width - margin
        }
        originX = max(originX, visible.minX + margin)

        return NSRect(origin: NSPoint(x: originX, y: originY), size: size)
    }
}

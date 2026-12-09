import AppKit
import MixedCore

/// Flipped NSView so NSScrollView document & top-bar coordinates start cleanly at the top-left (y = 0).
private final class FlippedDocumentView: NSView {
    override var isFlipped: Bool { true }
}

/// Candidate item pill with a fixed-width leading number slot and crisp high-contrast labels.
/// Using dedicated `NSTextField` labels with `NSColor.labelColor.withAlphaComponent(...)` avoids
/// the AppKit VibrantLight trap where `NSColor.secondaryLabelColor` resolves to opaque mid-gray
/// `(0.5, 0.5, 0.5, 1.0)` inside non-vibrant layer-backed `NSButton.attributedTitle` views and
/// disappears against dark-tinted translucent backdrops.
private final class CandidateCellView: NSView {
    private let isSelected: Bool

    override var allowsVibrancy: Bool { !isSelected }

    init(
        text: String,
        number: Int?,
        globalIndex: Int,
        isSelected: Bool,
        isFixedWidth: Bool,
        horizontalInset: CGFloat,
        numberSlotWidth: CGFloat,
        numberTextGap: CGFloat,
        pillHeight: CGFloat,
        accentCGColor: CGColor,
        target: AnyObject?,
        action: Selector
    ) {
        self.isSelected = isSelected
        super.init(frame: .zero)

        if isSelected {
            wantsLayer = true
            layer?.cornerRadius = pillHeight / 2
            layer?.backgroundColor = accentCGColor
        }

        let numberLabel = NSTextField(labelWithString: number.map(String.init) ?? "")
        numberLabel.font = NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        numberLabel.alignment = .right
        numberLabel.textColor = isSelected
            ? NSColor.white.withAlphaComponent(0.88)
            : CandidateWindowController.secondaryTextColor
        numberLabel.lineBreakMode = .byClipping
        numberLabel.maximumNumberOfLines = 1
        numberLabel.translatesAutoresizingMaskIntoConstraints = false

        let textLabel = NSTextField(labelWithString: text)
        textLabel.font = NSFont.systemFont(ofSize: 15, weight: isSelected ? .medium : .regular)
        textLabel.alignment = .left
        textLabel.textColor = isSelected ? NSColor.white : NSColor.labelColor
        textLabel.lineBreakMode = .byTruncatingTail
        textLabel.maximumNumberOfLines = 1
        textLabel.translatesAutoresizingMaskIntoConstraints = false

        if isFixedWidth {
            textLabel.setContentHuggingPriority(.defaultLow, for: .horizontal)
            textLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        } else {
            textLabel.setContentHuggingPriority(.required, for: .horizontal)
            textLabel.setContentCompressionResistancePriority(.required, for: .horizontal)
        }

        let clickButton = NSButton(title: "", target: target, action: action)
        clickButton.tag = globalIndex
        clickButton.isBordered = false
        (clickButton.cell as? NSButtonCell)?.highlightsBy = []
        clickButton.translatesAutoresizingMaskIntoConstraints = false

        addSubview(numberLabel)
        addSubview(textLabel)
        addSubview(clickButton)

        var constraints: [NSLayoutConstraint] = [
            numberLabel.leadingAnchor.constraint(equalTo: leadingAnchor, constant: horizontalInset),
            numberLabel.widthAnchor.constraint(equalToConstant: numberSlotWidth),
            numberLabel.firstBaselineAnchor.constraint(equalTo: textLabel.firstBaselineAnchor),

            textLabel.leadingAnchor.constraint(equalTo: numberLabel.trailingAnchor, constant: numberTextGap),
            textLabel.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -horizontalInset),
            textLabel.centerYAnchor.constraint(equalTo: centerYAnchor),

            clickButton.leadingAnchor.constraint(equalTo: leadingAnchor),
            clickButton.trailingAnchor.constraint(equalTo: trailingAnchor),
            clickButton.topAnchor.constraint(equalTo: topAnchor),
            clickButton.bottomAnchor.constraint(equalTo: bottomAnchor),
        ]
        if !isFixedWidth {
            constraints.append(heightAnchor.constraint(equalToConstant: pillHeight))
        }
        NSLayoutConstraint.activate(constraints)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }
}

/// Native macOS-style expandable floating popover candidate window:
/// - Collapsed state: compact single horizontal row (7 candidates + page indicator + `⌄` expand button)
/// - Expanded state: Row 0 + subtle separator + vertically scrollable uniform-column grid
///   (`NSScrollView` supporting trackpad/mouse-wheel scrolling & keyboard auto-scroll), where Row 0
///   and Rows 1..N share identical column coordinates, every cell reserves a fixed leading number slot
///   so switching rows never shifts text horizontally, and right-side controls sit in a dedicated gutter.
@MainActor
final class CandidateWindowController {
    static let shared = CandidateWindowController()
    static let pageSize = 7
    static let maxVisibleGridRows = 4

    /// Dynamic secondary text color that always stays true semi-transparent black in Light/VibrantLight
    /// and semi-transparent white in Dark/VibrantDark (unlike `NSColor.secondaryLabelColor`, which turns
    /// into opaque 50% gray inside `NSVisualEffectView` and loses contrast over dark windows).
    static var secondaryTextColor: NSColor {
        NSColor.labelColor.withAlphaComponent(0.58)
    }

    private let panel: NSPanel
    private let effectView: NSVisualEffectView
    private var onCandidateClicked: ((Int) -> Void)?
    private var onToggleExpand: (() -> Void)?

    private static let horizontalPadding: CGFloat = 6
    private static let topRowHeight: CGFloat = 32
    private static let gridRowHeight: CGFloat = 28
    private static let cellPillHeight: CGFloat = 24
    private static let cellHorizontalInset: CGFloat = 5
    private static let numberSlotWidth: CGFloat = 8
    private static let numberTextGap: CGFloat = 2
    private static let interColumnGap: CGFloat = 2
    private static let minExpandedColumnWidth: CGFloat = 40
    private static let maxExpandedColumnWidth: CGFloat = 168

    private init() {
        panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 280, height: 32),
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
        effectView.material = .popover
        effectView.blendingMode = .behindWindow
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
        effectView.layer?.borderColor = resolvedCGColor(NSColor.separatorColor.withAlphaComponent(0.35))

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

    private func resolvedCGColor(_ color: NSColor) -> CGColor {
        var result = color.cgColor
        effectView.effectiveAppearance.performAsCurrentDrawingAppearance {
            result = color.cgColor
        }
        return result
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
        let accentCGColor = resolvedCGColor(.controlAccentColor)

        let rowStack = NSStackView()
        rowStack.orientation = .horizontal
        rowStack.alignment = .centerY
        rowStack.spacing = 2
        rowStack.edgeInsets = NSEdgeInsets(top: 4, left: 6, bottom: 4, right: 6)
        rowStack.translatesAutoresizingMaskIntoConstraints = false

        for globalIdx in pageStart..<pageEnd {
            let localNumber = (globalIdx - pageStart) + 1
            let item = makeCollapsedCandidateItem(
                text: candidates[globalIdx].text,
                number: localNumber,
                globalIndex: globalIdx,
                isSelected: globalIdx == selectedIndex,
                accentCGColor: accentCGColor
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
        let naturalWidth = max(ceil(rowStack.fittingSize.width), 96)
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
        let accentCGColor = resolvedCGColor(.controlAccentColor)
        let hairlineCGColor = resolvedCGColor(NSColor.separatorColor.withAlphaComponent(0.35))
        let topDividerCGColor = resolvedCGColor(NSColor.separatorColor.withAlphaComponent(0.45))

        // 1. Reserve a dedicated right-side accessory gutter for `currentRow/totalRows` + collapse chevron.
        let indicatorFont = NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        let maxIndicatorWidth = ("\(totalRows)/\(totalRows)" as NSString)
            .size(withAttributes: [.font: indicatorFont]).width
        let rightAccessoryWidth = Double(max(ceil(maxIndicatorWidth) + 22, 42))

        // 2. Measure per-column natural widths across ALL rows (Row 0 AND Rows 1..N):
        //    each column fits its own widest candidate without inflating narrow single-char columns,
        //    keeping Row 0 and Rows 1..N pixel-aligned vertically with zero `...` truncation.
        let measureFont = NSFont.systemFont(ofSize: 15, weight: .medium)
        let measureAttrs: [NSAttributedString.Key: Any] = [.font: measureFont]
        let cellChromeWidth = Self.cellHorizontalInset * 2
            + Self.numberSlotWidth
            + Self.numberTextGap
            + Self.interColumnGap
            + 2 // rounding buffer
        var columnNaturalWidths = Array(repeating: 0.0, count: cols)
        for (idx, candidate) in candidates.enumerated() {
            let col = idx % cols
            let textW = (candidate.text as NSString).size(withAttributes: measureAttrs).width
            let desired = min(ceil(textW) + cellChromeWidth, Self.maxExpandedColumnWidth)
            columnNaturalWidths[col] = max(columnNaturalWidths[col], Double(desired))
        }

        let metrics = CandidateGridMetrics.computeAdaptiveColumns(
            totalCandidates: candidates.count,
            columns: cols,
            columnNaturalWidths: columnNaturalWidths,
            horizontalPadding: Double(Self.horizontalPadding),
            rightAccessoryWidth: rightAccessoryWidth,
            minColumnWidth: Double(Self.minExpandedColumnWidth),
            rowHeight: Double(Self.gridRowHeight),
            maxVisibleGridRows: Self.maxVisibleGridRows,
            cellHorizontalInset: Double(Self.cellHorizontalInset),
            numberSlotWidth: Double(Self.numberSlotWidth),
            numberTextGap: Double(Self.numberTextGap)
        )

        let panelWidth = CGFloat(metrics.panelWidth)
        let rowHeight = CGFloat(metrics.rowHeight)
        let viewportHeight = CGFloat(metrics.viewportHeight)
        let documentHeight = CGFloat(metrics.documentHeight)

        // 3. Build Row 0 (top bar) using the EXACT SAME per-column coordinates as Rows 1..N.
        let topBar = FlippedDocumentView()
        topBar.translatesAutoresizingMaskIntoConstraints = false
        let topCellY = floor((Self.topRowHeight - Self.cellPillHeight) / 2)

        for col in 0..<topCount {
            let cellX = CGFloat(metrics.columnX(forColumn: col))
            let cellW = CGFloat(metrics.cellWidth(forColumn: col, interColumnGap: Double(Self.interColumnGap)))
            let cellFrame = NSRect(x: cellX, y: topCellY, width: cellW, height: Self.cellPillHeight)
            let cellNumber = CandidateGridMetrics.displayNumber(
                forCandidateIndex: col,
                selectedIndex: selectedIndex,
                pageSize: cols
            )
            let cellView = makeUniformGridCell(
                text: candidates[col].text,
                number: cellNumber,
                globalIndex: col,
                frame: cellFrame,
                isSelected: col == selectedIndex,
                accentCGColor: accentCGColor
            )
            topBar.addSubview(cellView)
        }

        let accessoryStack = NSStackView()
        accessoryStack.orientation = .horizontal
        accessoryStack.alignment = .centerY
        accessoryStack.spacing = 2
        accessoryStack.translatesAutoresizingMaskIntoConstraints = false
        accessoryStack.addArrangedSubview(makePageIndicatorLabel(currentRow: currentRow, totalRows: totalRows))
        accessoryStack.addArrangedSubview(makeExpandToggleButton(isExpanded: true))
        topBar.addSubview(accessoryStack)

        NSLayoutConstraint.activate([
            accessoryStack.trailingAnchor.constraint(equalTo: topBar.trailingAnchor, constant: -Self.horizontalPadding),
            accessoryStack.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),
        ])

        // 4. Build vertically scrollable uniform grid document view (candidates 7..<count)
        let scrollView = NSScrollView()
        scrollView.hasVerticalScroller = metrics.gridRowCount > metrics.visibleGridRows
        scrollView.hasHorizontalScroller = false
        scrollView.autohidesScrollers = true
        scrollView.scrollerStyle = .overlay
        scrollView.drawsBackground = false
        scrollView.borderType = .noBorder
        scrollView.translatesAutoresizingMaskIntoConstraints = false

        let docView = FlippedDocumentView(frame: NSRect(x: 0, y: 0, width: panelWidth, height: documentHeight))
        let gridCellYOffset = floor((rowHeight - Self.cellPillHeight) / 2)
        var selectedRowRect: NSRect?

        for gridRow in 0..<metrics.gridRowCount {
            let rowY = CGFloat(gridRow) * rowHeight
            let rowFrame = NSRect(x: 0, y: rowY, width: panelWidth, height: rowHeight)

            // Crisp thin hairline between every grid row (matching Apple's native expanded panel)
            if gridRow > 0 {
                let hairline = NSView(frame: NSRect(x: Self.horizontalPadding, y: rowY, width: panelWidth - Self.horizontalPadding * 2, height: 0.5))
                hairline.wantsLayer = true
                hairline.layer?.backgroundColor = hairlineCGColor
                docView.addSubview(hairline)
            }

            for col in 0..<cols {
                let globalIdx = topCount + gridRow * cols + col
                guard globalIdx < candidates.count else { break }
                let isSelected = (globalIdx == selectedIndex)
                if isSelected {
                    selectedRowRect = rowFrame
                }
                let cellX = CGFloat(metrics.columnX(forColumn: col))
                let cellW = CGFloat(metrics.cellWidth(forColumn: col, interColumnGap: Double(Self.interColumnGap)))
                let cellFrame = NSRect(x: cellX, y: rowY + gridCellYOffset, width: cellW, height: Self.cellPillHeight)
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
                    isSelected: isSelected,
                    accentCGColor: accentCGColor
                )
                docView.addSubview(cellView)
            }
        }

        scrollView.documentView = docView

        // 5. Divider between Row 0 and scrollable grid
        let topDivider = NSView()
        topDivider.wantsLayer = true
        topDivider.layer?.backgroundColor = topDividerCGColor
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

    private func makeCollapsedCandidateItem(
        text: String,
        number: Int?,
        globalIndex: Int,
        isSelected: Bool,
        accentCGColor: CGColor
    ) -> NSView {
        let cell = CandidateCellView(
            text: text,
            number: number,
            globalIndex: globalIndex,
            isSelected: isSelected,
            isFixedWidth: false,
            horizontalInset: Self.cellHorizontalInset,
            numberSlotWidth: Self.numberSlotWidth,
            numberTextGap: Self.numberTextGap,
            pillHeight: Self.cellPillHeight,
            accentCGColor: accentCGColor,
            target: self,
            action: #selector(handleCandidateButton(_:))
        )
        cell.translatesAutoresizingMaskIntoConstraints = false
        return cell
    }

    private func makeUniformGridCell(
        text: String,
        number: Int?,
        globalIndex: Int,
        frame: NSRect,
        isSelected: Bool,
        accentCGColor: CGColor
    ) -> NSView {
        let cell = CandidateCellView(
            text: text,
            number: number,
            globalIndex: globalIndex,
            isSelected: isSelected,
            isFixedWidth: true,
            horizontalInset: Self.cellHorizontalInset,
            numberSlotWidth: Self.numberSlotWidth,
            numberTextGap: Self.numberTextGap,
            pillHeight: Self.cellPillHeight,
            accentCGColor: accentCGColor,
            target: self,
            action: #selector(handleCandidateButton(_:))
        )
        cell.translatesAutoresizingMaskIntoConstraints = true
        cell.frame = frame
        return cell
    }

    private func makePageIndicatorLabel(currentRow: Int, totalRows: Int) -> NSTextField {
        let label = NSTextField(labelWithString: "\(currentRow + 1)/\(totalRows)")
        label.font = NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        label.textColor = Self.secondaryTextColor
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
            button.contentTintColor = Self.secondaryTextColor
        } else {
            button.title = isExpanded ? "⌃" : "⌄"
        }
        button.setContentHuggingPriority(.required, for: .horizontal)
        button.setContentCompressionResistancePriority(.required, for: .horizontal)
        button.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            button.widthAnchor.constraint(greaterThanOrEqualToConstant: 16),
            button.heightAnchor.constraint(greaterThanOrEqualToConstant: 18),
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

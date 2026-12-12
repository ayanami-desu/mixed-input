import AppKit
import QuartzCore
import MixedCore

/// Flipped NSView so NSScrollView document & top-bar coordinates start cleanly at the top-left (y = 0).
/// Disabling vibrancy keeps the frosted `NSVisualEffectView` backdrop intact while ensuring all
/// child layers (floating selection pill + candidate text cells) composite in a single deterministic
/// CoreAnimation z-order pass rather than letting vibrancy reorder the pill above the text.
private final class FlippedDocumentView: NSView {
    override var isFlipped: Bool { true }
    override var allowsVibrancy: Bool { false }
}

/// Real NSView backing the floating blue selection pill so AppKit always guarantees it stays strictly
/// behind candidate text cells while its `CALayer` drives 120Hz `CASpringAnimation` motion.
private final class SelectionPillView: NSView {
    override var allowsVibrancy: Bool { false }

    init(cornerRadius: CGFloat, accentCGColor: CGColor) {
        super.init(frame: .zero)
        translatesAutoresizingMaskIntoConstraints = true
        wantsLayer = true
        layer?.zPosition = 0
        layer?.cornerRadius = cornerRadius
        layer?.cornerCurve = .continuous
        layer?.backgroundColor = accentCGColor
        layer?.actions = [
            "position": NSNull(),
            "bounds": NSNull(),
            "opacity": NSNull(),
            "backgroundColor": NSNull(),
        ]
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }
}

/// Candidate item with a fixed-width leading number slot and crisp high-contrast labels.
/// Selection background is rendered by a dedicated floating spring-animated pill layer behind the cells,
/// while each cell dynamically updates its label contrast and vibrancy in-place with zero view rebuilds.
private final class CandidateCellView: NSView {
    private let numberLabel: NSTextField
    private let textLabel: NSTextField
    private var isSelectedState: Bool

    override var allowsVibrancy: Bool { false }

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
        target: AnyObject?,
        action: Selector
    ) {
        self.isSelectedState = isSelected
        self.numberLabel = NSTextField(labelWithString: number.map(String.init) ?? "")
        self.textLabel = NSTextField(labelWithString: text)
        super.init(frame: .zero)
        wantsLayer = true
        layer?.zPosition = 10

        numberLabel.font = NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        numberLabel.alignment = .right
        numberLabel.lineBreakMode = .byClipping
        numberLabel.maximumNumberOfLines = 1
        numberLabel.wantsLayer = true
        numberLabel.translatesAutoresizingMaskIntoConstraints = false

        textLabel.font = NSFont.systemFont(ofSize: 15, weight: .regular)
        textLabel.alignment = .left
        textLabel.lineBreakMode = .byTruncatingTail
        textLabel.maximumNumberOfLines = 1
        textLabel.wantsLayer = true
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

        applySelectionAppearance()
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    func setSelected(_ selected: Bool, animated: Bool = false) {
        guard isSelectedState != selected else { return }
        isSelectedState = selected
        if animated {
            addSyncFade(to: numberLabel.layer, duration: 0.18)
            addSyncFade(to: textLabel.layer, duration: 0.18)
        }
        applySelectionAppearance()
    }

    func setNumber(_ number: Int?, animated: Bool = false) {
        let newText = number.map(String.init) ?? ""
        guard numberLabel.stringValue != newText else { return }
        if animated {
            addSyncFade(to: numberLabel.layer, duration: 0.18)
        }
        numberLabel.stringValue = newText
    }

    private func addSyncFade(to layer: CALayer?, duration: TimeInterval) {
        guard let layer else { return }
        let fade = CATransition()
        fade.type = .fade
        fade.duration = duration
        fade.timingFunction = CAMediaTimingFunction(name: .easeOut)
        layer.add(fade, forKey: "syncLabelFade")
    }

    private func applySelectionAppearance() {
        numberLabel.textColor = isSelectedState
            ? NSColor.white.withAlphaComponent(0.90)
            : CandidateWindowController.secondaryTextColor
        textLabel.textColor = isSelectedState ? NSColor.white : NSColor.labelColor
    }
}

/// Native macOS-style expandable floating popover candidate window with damped spring motion:
/// - Sliding spring-damped highlight pill when navigating candidates (both collapsed bar & expanded grid)
/// - Damped window unfurl/collapse animation with cascading grid reveal and rotating chevron
/// - Subtle spring pop-in on first appearance while keeping text commits / hide instantaneous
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

    // Cached layout state for zero-rebuild in-place spring pill sliding
    private var renderedCandidates: [String] = []
    private var renderedExpanded: Bool = false
    private var renderedCollapsedPage: Int = -1
    private var renderedSelectedIndex: Int = 0
    private var renderedTotalRows: Int = 1

    // Collapsed bar live references
    private var collapsedContainer: FlippedDocumentView?
    private var collapsedCells: [Int: CandidateCellView] = [:]
    private var collapsedPillView: SelectionPillView?
    private var collapsedPageLabel: NSTextField?

    // Expanded grid live references
    private var expandedTopBar: FlippedDocumentView?
    private var expandedTopCells: [Int: CandidateCellView] = [:]
    private var expandedTopPillView: SelectionPillView?
    private var expandedScrollView: NSScrollView?
    private var expandedDocView: FlippedDocumentView?
    private var expandedGridCells: [Int: CandidateCellView] = [:]
    private var expandedGridRowRects: [Int: NSRect] = [:]
    private var expandedGridPillView: SelectionPillView?
    private var expandedPageLabel: NSTextField?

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

    private var reduceMotion: Bool {
        NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
    }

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
        candidates: [String],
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
        let currentPage = safeSelected / cols

        let wasVisible = panel.isVisible
        let wasExpanded = renderedExpanded
        let sameCandidates = (candidates == renderedCandidates)

        // Fast path 1: same collapsed bar page, only selection moved -> slide highlight pill with spring damping.
        if wasVisible && sameCandidates && !effectiveExpanded && !wasExpanded && currentPage == renderedCollapsedPage {
            updateCollapsedSelectionInPlace(to: safeSelected, totalRows: totalRows)
            return
        }

        // Fast path 2: same expanded grid, only selection moved -> slide 2D highlight pill & smooth-scroll.
        if wasVisible && sameCandidates && effectiveExpanded && wasExpanded {
            updateExpandedSelectionInPlace(to: safeSelected, totalRows: totalRows)
            return
        }

        let isExpandCollapseTransition = wasVisible && (wasExpanded != effectiveExpanded)
        let previousSelectedRectInPanel = currentSelectedPillRectInEffectView()

        clearRenderedHierarchy()
        effectView.layer?.borderColor = resolvedCGColor(NSColor.separatorColor.withAlphaComponent(0.35))

        renderedCandidates = candidates
        renderedExpanded = effectiveExpanded
        renderedCollapsedPage = currentPage
        renderedSelectedIndex = safeSelected
        renderedTotalRows = totalRows

        if !effectiveExpanded {
            renderCollapsedBar(
                candidates: candidates,
                selectedIndex: safeSelected,
                totalRows: totalRows,
                near: cursorRect,
                wasVisible: wasVisible,
                animateFromCollapse: isExpandCollapseTransition,
                previousPillRect: previousSelectedRectInPanel
            )
        } else {
            renderExpandedScrollableGrid(
                candidates: candidates,
                selectedIndex: safeSelected,
                totalRows: totalRows,
                near: cursorRect,
                wasVisible: wasVisible,
                animateFromExpand: isExpandCollapseTransition,
                previousPillRect: previousSelectedRectInPanel
            )
        }
    }

    func hide() {
        onCandidateClicked = nil
        onToggleExpand = nil
        clearRenderedHierarchy()
        renderedCandidates = []
        renderedExpanded = false
        renderedCollapsedPage = -1
        renderedSelectedIndex = 0
        effectView.layer?.removeAllAnimations()
        effectView.layer?.opacity = 1
        effectView.layer?.transform = CATransform3DIdentity
        panel.orderOut(nil)
    }

    private func clearRenderedHierarchy() {
        effectView.subviews.forEach { $0.removeFromSuperview() }
        collapsedContainer = nil
        collapsedCells.removeAll()
        collapsedPillView = nil
        collapsedPageLabel = nil
        expandedTopBar = nil
        expandedTopCells.removeAll()
        expandedTopPillView = nil
        expandedScrollView = nil
        expandedDocView = nil
        expandedGridCells.removeAll()
        expandedGridRowRects.removeAll()
        expandedGridPillView = nil
        expandedPageLabel = nil
    }

    private func resolvedCGColor(_ color: NSColor) -> CGColor {
        var result = color.cgColor
        effectView.effectiveAppearance.performAsCurrentDrawingAppearance {
            result = color.cgColor
        }
        return result
    }

    private func currentSelectedPillRectInEffectView() -> NSRect? {
        if !renderedExpanded,
           let container = collapsedContainer,
           let pill = collapsedPillView?.layer {
            let liveFrame = pill.presentation()?.frame ?? pill.frame
            return effectView.convert(liveFrame, from: container)
        }
        if renderedExpanded {
            if renderedSelectedIndex < Self.pageSize,
               let topBar = expandedTopBar,
               let pill = expandedTopPillView?.layer {
                let liveFrame = pill.presentation()?.frame ?? pill.frame
                return effectView.convert(liveFrame, from: topBar)
            }
            if let docView = expandedDocView,
               let pill = expandedGridPillView?.layer {
                let liveFrame = pill.presentation()?.frame ?? pill.frame
                return effectView.convert(liveFrame, from: docView)
            }
        }
        return nil
    }

    // MARK: - In-Place Spring Selection Updates

    private func updateCollapsedSelectionInPlace(to newSelected: Int, totalRows: Int) {
        let oldSelected = renderedSelectedIndex
        guard oldSelected != newSelected else { return }

        let shouldAnimate = !reduceMotion
        renderedSelectedIndex = newSelected

        // Commit pill spring and label/number color cross-fade inside the same CATransaction so they start on the exact same VSync frame.
        CATransaction.begin()
        collapsedCells[oldSelected]?.setSelected(false, animated: shouldAnimate)
        collapsedCells[newSelected]?.setSelected(true, animated: shouldAnimate)

        if let label = collapsedPageLabel {
            let currentRow = newSelected / Self.pageSize
            let nextText = "\(currentRow + 1)/\(totalRows)"
            if label.stringValue != nextText {
                if shouldAnimate {
                    addSyncFade(to: label.layer, duration: 0.18)
                }
                label.stringValue = nextText
            }
        }

        if let container = collapsedContainer,
           let pillView = collapsedPillView,
           let targetCell = collapsedCells[newSelected] {
            container.layoutSubtreeIfNeeded()
            let targetFrame = container.convert(targetCell.bounds, from: targetCell)
            animatePill(pillView, to: targetFrame, animated: shouldAnimate)
        }
        CATransaction.commit()
    }

    private func updateExpandedSelectionInPlace(to newSelected: Int, totalRows: Int) {
        let oldSelected = renderedSelectedIndex
        guard oldSelected != newSelected else { return }

        let cols = Self.pageSize
        let oldRow = oldSelected / cols
        let newRow = newSelected / cols
        let shouldAnimate = !reduceMotion

        CATransaction.begin()

        // Update cell selection appearance in sync with the sliding pill
        if oldSelected < cols {
            expandedTopCells[oldSelected]?.setSelected(false, animated: shouldAnimate)
        } else {
            expandedGridCells[oldSelected]?.setSelected(false, animated: shouldAnimate)
        }
        if newSelected < cols {
            expandedTopCells[newSelected]?.setSelected(true, animated: shouldAnimate)
        } else {
            expandedGridCells[newSelected]?.setSelected(true, animated: shouldAnimate)
        }

        // Update displayed 1..7 leading numbers in sync when active row changes
        if oldRow != newRow {
            for row in [oldRow, newRow] {
                let start = row * cols
                let end = min(start + cols, renderedCandidates.count)
                for idx in start..<end {
                    let num = CandidateGridMetrics.displayNumber(
                        forCandidateIndex: idx,
                        selectedIndex: newSelected,
                        pageSize: cols
                    )
                    if idx < cols {
                        expandedTopCells[idx]?.setNumber(num, animated: shouldAnimate)
                    } else {
                        expandedGridCells[idx]?.setNumber(num, animated: shouldAnimate)
                    }
                }
            }
        }

        renderedSelectedIndex = newSelected
        if let label = expandedPageLabel {
            let nextText = "\(newRow + 1)/\(totalRows)"
            if label.stringValue != nextText {
                if shouldAnimate {
                    addSyncFade(to: label.layer, duration: 0.18)
                }
                label.stringValue = nextText
            }
        }

        let wasInTop = oldSelected < cols
        let nowInTop = newSelected < cols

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
            if let pillView = expandedGridPillView, let cell = expandedGridCells[newSelected] {
                if wasInTop && shouldAnimate {
                    // Entering Row 1 from Row 0: start slightly above the target cell for a continuous drop
                    var entryFrame = cell.frame
                    entryFrame.origin.y -= 12
                    setPillFrameImmediately(pillView, to: entryFrame)
                }
                pillView.isHidden = false
                animatePill(pillView, to: cell.frame, animated: shouldAnimate)
            }
            if let targetRowRect = expandedGridRowRects[newRow - 1] {
                smoothScrollGridToVisible(targetRowRect, animated: shouldAnimate)
            }
        }

        CATransaction.commit()
    }

    // MARK: - Collapsed Single-Row Bar

    private func renderCollapsedBar(
        candidates: [String],
        selectedIndex: Int,
        totalRows: Int,
        near cursorRect: NSRect,
        wasVisible: Bool,
        animateFromCollapse: Bool,
        previousPillRect: NSRect?
    ) {
        let cols = Self.pageSize
        let currentPage = selectedIndex / cols
        let pageStart = currentPage * cols
        let pageEnd = min(pageStart + cols, candidates.count)
        let accentCGColor = resolvedCGColor(.controlAccentColor)

        let container = FlippedDocumentView()
        container.wantsLayer = true
        container.translatesAutoresizingMaskIntoConstraints = false

        let pillView = SelectionPillView(cornerRadius: Self.cellPillHeight / 2, accentCGColor: accentCGColor)
        container.addSubview(pillView)

        let rowStack = NSStackView()
        rowStack.orientation = .horizontal
        rowStack.alignment = .centerY
        rowStack.spacing = 2
        rowStack.edgeInsets = NSEdgeInsets(top: 4, left: 6, bottom: 4, right: 6)
        rowStack.wantsLayer = true
        rowStack.layer?.zPosition = 10
        rowStack.translatesAutoresizingMaskIntoConstraints = false

        var cellsByIndex: [Int: CandidateCellView] = [:]
        for globalIdx in pageStart..<pageEnd {
            let localNumber = (globalIdx - pageStart) + 1
            let item = makeCollapsedCandidateItem(
                text: candidates[globalIdx],
                number: localNumber,
                globalIndex: globalIdx,
                isSelected: globalIdx == selectedIndex
            )
            cellsByIndex[globalIdx] = item
            rowStack.addArrangedSubview(item)
        }

        var pageLabel: NSTextField?
        var chevronButton: NSButton?
        if totalRows > 1 {
            let lbl = makePageIndicatorLabel(currentRow: currentPage, totalRows: totalRows)
            let btn = makeExpandToggleButton(isExpanded: false)
            pageLabel = lbl
            chevronButton = btn
            rowStack.addArrangedSubview(lbl)
            rowStack.addArrangedSubview(btn)
        }

        // Measure natural single-row width BEFORE constraining to `effectView` so a previously
        // expanded panel height never inflates the collapsed bar size.
        rowStack.layoutSubtreeIfNeeded()
        let naturalWidth = max(ceil(rowStack.fittingSize.width), 96)
        let targetSize = NSSize(width: naturalWidth, height: Self.topRowHeight)

        container.addSubview(rowStack)
        effectView.addSubview(container)
        NSLayoutConstraint.activate([
            container.leadingAnchor.constraint(equalTo: effectView.leadingAnchor),
            container.trailingAnchor.constraint(equalTo: effectView.trailingAnchor),
            container.topAnchor.constraint(equalTo: effectView.topAnchor),
            container.heightAnchor.constraint(equalToConstant: Self.topRowHeight),

            rowStack.leadingAnchor.constraint(equalTo: container.leadingAnchor),
            rowStack.trailingAnchor.constraint(equalTo: container.trailingAnchor),
            rowStack.topAnchor.constraint(equalTo: container.topAnchor),
            rowStack.bottomAnchor.constraint(equalTo: container.bottomAnchor),
        ])

        collapsedContainer = container
        collapsedCells = cellsByIndex
        collapsedPillView = pillView
        collapsedPageLabel = pageLabel

        let targetFrame = Self.clampedFrame(size: targetSize, near: cursorRect)
        let shouldAnimate = !reduceMotion

        if animateFromCollapse && shouldAnimate {
            animatePanelFrame(to: targetFrame, duration: 0.28)
            if let btn = chevronButton {
                animateChevronPop(btn)
            }
        } else {
            panel.setFrame(targetFrame, display: true)
        }

        effectView.layoutSubtreeIfNeeded()
        container.layoutSubtreeIfNeeded()

        if let selectedCell = cellsByIndex[selectedIndex] {
            let pillFrame = container.convert(selectedCell.bounds, from: selectedCell)
            if animateFromCollapse && shouldAnimate, let prev = previousPillRect {
                let startFrame = NSRect(
                    x: min(max(prev.minX, 0), max(0, targetSize.width - pillFrame.width)),
                    y: pillFrame.minY,
                    width: max(prev.width, 28),
                    height: Self.cellPillHeight
                )
                setPillFrameImmediately(pillView, to: startFrame)
                animatePill(pillView, to: pillFrame, animated: true)
            } else {
                setPillFrameImmediately(pillView, to: pillFrame)
            }
        }

        if !wasVisible {
            presentPanelWithPopIn(animated: shouldAnimate)
        } else if !panel.isVisible {
            panel.orderFront(nil)
        }
    }

    // MARK: - Expanded Uniform-Column Vertically Scrollable Grid

    private func renderExpandedScrollableGrid(
        candidates: [String],
        selectedIndex: Int,
        totalRows: Int,
        near cursorRect: NSRect,
        wasVisible: Bool,
        animateFromExpand: Bool,
        previousPillRect: NSRect?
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

        // 2. Measure per-column natural widths across ALL rows (Row 0 AND Rows 1..N).
        let measureFont = NSFont.systemFont(ofSize: 15, weight: .medium)
        let measureAttrs: [NSAttributedString.Key: Any] = [.font: measureFont]
        let cellChromeWidth = Self.cellHorizontalInset * 2
            + Self.numberSlotWidth
            + Self.numberTextGap
            + Self.interColumnGap
            + 2
        var columnNaturalWidths = Array(repeating: 0.0, count: cols)
        for (idx, candidateText) in candidates.enumerated() {
            let col = idx % cols
            let textW = (candidateText as NSString).size(withAttributes: measureAttrs).width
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
        topBar.wantsLayer = true
        topBar.translatesAutoresizingMaskIntoConstraints = false
        let topPillView = SelectionPillView(cornerRadius: Self.cellPillHeight / 2, accentCGColor: accentCGColor)
        topBar.addSubview(topPillView)

        let topCellY = floor((Self.topRowHeight - Self.cellPillHeight) / 2)
        var topCellsByIndex: [Int: CandidateCellView] = [:]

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
                text: candidates[col],
                number: cellNumber,
                globalIndex: col,
                frame: cellFrame,
                isSelected: col == selectedIndex
            )
            topCellsByIndex[col] = cellView
            topBar.addSubview(cellView)
        }

        let pageLabel = makePageIndicatorLabel(currentRow: currentRow, totalRows: totalRows)
        let chevronButton = makeExpandToggleButton(isExpanded: true)
        let accessoryStack = NSStackView()
        accessoryStack.orientation = .horizontal
        accessoryStack.alignment = .centerY
        accessoryStack.spacing = 2
        accessoryStack.translatesAutoresizingMaskIntoConstraints = false
        accessoryStack.addArrangedSubview(pageLabel)
        accessoryStack.addArrangedSubview(chevronButton)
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
        scrollView.wantsLayer = true
        scrollView.translatesAutoresizingMaskIntoConstraints = false

        let docView = FlippedDocumentView(frame: NSRect(x: 0, y: 0, width: panelWidth, height: documentHeight))
        docView.wantsLayer = true
        let gridPillView = SelectionPillView(cornerRadius: Self.cellPillHeight / 2, accentCGColor: accentCGColor)

        let gridCellYOffset = floor((rowHeight - Self.cellPillHeight) / 2)
        var selectedRowRect: NSRect?
        var gridCellsByIndex: [Int: CandidateCellView] = [:]
        var gridRowRects: [Int: NSRect] = [:]

        // Add hairlines first, then pill view above hairlines, then cells above pill view
        for gridRow in 1..<metrics.gridRowCount {
            let rowY = CGFloat(gridRow) * rowHeight
            let hairline = NSView(frame: NSRect(x: Self.horizontalPadding, y: rowY, width: panelWidth - Self.horizontalPadding * 2, height: 0.5))
            hairline.wantsLayer = true
            hairline.layer?.backgroundColor = hairlineCGColor
            docView.addSubview(hairline)
        }
        docView.addSubview(gridPillView)

        for gridRow in 0..<metrics.gridRowCount {
            let rowY = CGFloat(gridRow) * rowHeight
            let rowFrame = NSRect(x: 0, y: rowY, width: panelWidth, height: rowHeight)
            gridRowRects[gridRow] = rowFrame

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
                    text: candidates[globalIdx],
                    number: cellNumber,
                    globalIndex: globalIdx,
                    frame: cellFrame,
                    isSelected: isSelected
                )
                gridCellsByIndex[globalIdx] = cellView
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
            scrollView.bottomAnchor.constraint(equalTo: effectView.bottomAnchor, constant: -4),
        ])

        expandedTopBar = topBar
        expandedTopCells = topCellsByIndex
        expandedTopPillView = topPillView
        expandedScrollView = scrollView
        expandedDocView = docView
        expandedGridCells = gridCellsByIndex
        expandedGridRowRects = gridRowRects
        expandedGridPillView = gridPillView
        expandedPageLabel = pageLabel

        let totalHeight = Self.topRowHeight + 0.5 + viewportHeight + 4
        let targetFrame = Self.clampedFrame(size: NSSize(width: panelWidth, height: totalHeight), near: cursorRect)
        let shouldAnimate = !reduceMotion

        if animateFromExpand && shouldAnimate {
            animatePanelFrame(to: targetFrame, duration: 0.36)
            animateGridReveal(divider: topDivider, scrollView: scrollView)
            animateChevronPop(chevronButton)
        } else {
            panel.setFrame(targetFrame, display: true)
        }

        effectView.layoutSubtreeIfNeeded()

        // Position selection pill cleanly (with smooth spring drop when expanding via ↓ / →)
        if selectedIndex < cols, let cell = topCellsByIndex[selectedIndex] {
            gridPillView.isHidden = true
            topPillView.isHidden = false
            if animateFromExpand && shouldAnimate, let prev = previousPillRect {
                let startFrame = NSRect(x: prev.minX, y: cell.frame.minY, width: prev.width, height: Self.cellPillHeight)
                setPillFrameImmediately(topPillView, to: startFrame)
                animatePill(topPillView, to: cell.frame, animated: true)
            } else {
                setPillFrameImmediately(topPillView, to: cell.frame)
            }
        } else if let cell = gridCellsByIndex[selectedIndex] {
            topPillView.isHidden = true
            gridPillView.isHidden = false
            if animateFromExpand && shouldAnimate {
                var entryFrame = cell.frame
                entryFrame.origin.y -= 10
                if let prev = previousPillRect {
                    entryFrame.origin.x = prev.minX
                    entryFrame.size.width = max(prev.width, 28)
                }
                setPillFrameImmediately(gridPillView, to: entryFrame)
                animatePill(gridPillView, to: cell.frame, animated: true)
            } else {
                setPillFrameImmediately(gridPillView, to: cell.frame)
            }
        } else {
            topPillView.isHidden = true
            gridPillView.isHidden = true
        }

        if let targetRect = selectedRowRect {
            docView.scrollToVisible(targetRect)
        } else {
            docView.scroll(NSPoint(x: 0, y: 0))
        }

        if !wasVisible {
            presentPanelWithPopIn(animated: shouldAnimate)
        } else if !panel.isVisible {
            panel.orderFront(nil)
        }
    }

    // MARK: - Damped Spring Animations

    private func setPillFrameImmediately(_ pillView: SelectionPillView, to frame: NSRect) {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        pillView.layer?.removeAllAnimations()
        pillView.frame = frame
        CATransaction.commit()
    }

    /// Retargetable critically-damped spring slide for the blue selection highlight pill.
    /// Reads `presentation()` so rapid key repeats glide continuously without jumping.
    private func animatePill(_ pillView: SelectionPillView, to targetFrame: NSRect, animated: Bool) {
        guard animated, let layer = pillView.layer else {
            setPillFrameImmediately(pillView, to: targetFrame)
            return
        }

        let currentLayer = layer.presentation() ?? layer
        let fromPosition = currentLayer.position
        let fromBounds = currentLayer.bounds

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        pillView.frame = targetFrame
        CATransaction.commit()

        let targetPosition = layer.position
        let targetBounds = layer.bounds

        let posAnim = CASpringAnimation(keyPath: "position")
        posAnim.fromValue = NSValue(point: fromPosition)
        posAnim.toValue = NSValue(point: targetPosition)
        posAnim.mass = 1.0
        posAnim.stiffness = 260
        posAnim.damping = 25
        posAnim.initialVelocity = 0
        posAnim.duration = posAnim.settlingDuration
        posAnim.isRemovedOnCompletion = true

        let boundsAnim = CASpringAnimation(keyPath: "bounds")
        boundsAnim.fromValue = NSValue(rect: fromBounds)
        boundsAnim.toValue = NSValue(rect: targetBounds)
        boundsAnim.mass = 1.0
        boundsAnim.stiffness = 260
        boundsAnim.damping = 25
        boundsAnim.initialVelocity = 0
        boundsAnim.duration = boundsAnim.settlingDuration
        boundsAnim.isRemovedOnCompletion = true

        layer.add(posAnim, forKey: "pillSpringPosition")
        layer.add(boundsAnim, forKey: "pillSpringBounds")
    }

    private func addSyncFade(to layer: CALayer?, duration: TimeInterval) {
        guard let layer else { return }
        let fade = CATransition()
        fade.type = .fade
        fade.duration = duration
        fade.timingFunction = CAMediaTimingFunction(name: .easeOut)
        layer.add(fade, forKey: "syncLabelFade")
    }

    private func animatePanelFrame(to targetFrame: NSRect, duration: TimeInterval) {
        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = duration
            ctx.allowsImplicitAnimation = true
            // Smooth Apple-style spring-out damping tail
            ctx.timingFunction = CAMediaTimingFunction(controlPoints: 0.16, 1.0, 0.30, 1.0)
            panel.animator().setFrame(targetFrame, display: true)
        }
    }

    private func animateGridReveal(divider: NSView, scrollView: NSScrollView) {
        if let divLayer = divider.layer {
            let fade = CABasicAnimation(keyPath: "opacity")
            fade.fromValue = 0.0
            fade.toValue = 1.0
            fade.duration = 0.24
            divLayer.add(fade, forKey: "dividerFade")
        }

        // `scrollView` uses non-flipped AppKit coordinates (+y is up), so +10 -> 0 drops smoothly down from the divider.
        if let gridLayer = scrollView.layer {
            let fade = CABasicAnimation(keyPath: "opacity")
            fade.fromValue = 0.0
            fade.toValue = 1.0
            fade.duration = 0.24
            fade.timingFunction = CAMediaTimingFunction(name: .easeOut)
            gridLayer.add(fade, forKey: "gridFade")

            let slide = CASpringAnimation(keyPath: "transform.translation.y")
            slide.fromValue = 10.0
            slide.toValue = 0.0
            slide.mass = 1.0
            slide.stiffness = 230
            slide.damping = 23
            slide.duration = slide.settlingDuration
            gridLayer.add(slide, forKey: "gridSpringSlide")
        }
    }

    private func animateChevronPop(_ button: NSButton) {
        button.wantsLayer = true
        guard let layer = button.layer else { return }
        let fade = CABasicAnimation(keyPath: "opacity")
        fade.fromValue = 0.35
        fade.toValue = 1.0
        fade.duration = 0.20
        layer.add(fade, forKey: "chevronFade")
    }

    private func presentPanelWithPopIn(animated: Bool) {
        panel.orderFront(nil)
        guard animated, let layer = effectView.layer else { return }

        let fade = CABasicAnimation(keyPath: "opacity")
        fade.fromValue = 0.0
        fade.toValue = 1.0
        fade.duration = 0.16
        fade.timingFunction = CAMediaTimingFunction(name: .easeOut)
        layer.add(fade, forKey: "panelFadeIn")

        // `effectView` is non-flipped (+y is up), so +6 -> 0 softly settles downward from the cursor line.
        let slide = CASpringAnimation(keyPath: "transform.translation.y")
        slide.fromValue = 6.0
        slide.toValue = 0.0
        slide.mass = 1.0
        slide.stiffness = 320
        slide.damping = 27
        slide.duration = slide.settlingDuration
        layer.add(slide, forKey: "panelPopSlide")
    }

    private func smoothScrollGridToVisible(_ targetRect: NSRect, animated: Bool) {
        guard let scrollView = expandedScrollView,
              let docView = expandedDocView else {
            return
        }
        let clipView = scrollView.contentView
        let visible = clipView.bounds
        guard !visible.contains(targetRect) else { return }

        var newY = visible.origin.y
        if targetRect.minY < visible.minY {
            newY = targetRect.minY
        } else if targetRect.maxY > visible.maxY {
            newY = targetRect.maxY - visible.height
        }
        let maxY = max(0, docView.bounds.height - visible.height)
        let clampedOrigin = NSPoint(x: 0, y: min(max(0, newY), maxY))

        guard animated else {
            clipView.setBoundsOrigin(clampedOrigin)
            scrollView.reflectScrolledClipView(clipView)
            return
        }

        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.26
            ctx.timingFunction = CAMediaTimingFunction(controlPoints: 0.20, 1.0, 0.32, 1.0)
            clipView.animator().setBoundsOrigin(clampedOrigin)
        } completionHandler: {
            Task { @MainActor in
                scrollView.reflectScrolledClipView(clipView)
            }
        }
    }

    // MARK: - Item Views

    private func makeCollapsedCandidateItem(
        text: String,
        number: Int?,
        globalIndex: Int,
        isSelected: Bool
    ) -> CandidateCellView {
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
        isSelected: Bool
    ) -> CandidateCellView {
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
        label.wantsLayer = true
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

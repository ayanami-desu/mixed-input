import AppKit
import os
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

private func addSyncFade(to layer: CALayer?, duration: TimeInterval) {
    guard let layer else { return }
    let fade = CATransition()
    fade.type = .fade
    fade.duration = duration
    fade.timingFunction = CAMediaTimingFunction(name: .easeOut)
    layer.add(fade, forKey: "syncLabelFade")
}

/// Candidate item with a fixed-width leading number slot and crisp high-contrast labels.
/// Selection background is rendered by a dedicated floating spring-animated pill layer behind the cells,
/// while each cell updates its text, tag, and contrast in-place with zero AutoLayout or view rebuilds.
private final class CandidateCellView: NSView {
    private static let numberFont = NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .regular)
    private static let textFont = NSFont.systemFont(ofSize: 15, weight: .regular)

    private let numberLabel: NSTextField
    private let textLabel: NSTextField
    private let clickButton: NSButton
    private var isSelectedState: Bool

    override var isFlipped: Bool { true }
    override var allowsVibrancy: Bool { false }

    init(
        text: String,
        number: Int?,
        globalIndex: Int,
        isSelected: Bool,
        target: AnyObject?,
        action: Selector
    ) {
        self.isSelectedState = isSelected
        self.numberLabel = NSTextField(labelWithString: number.map(String.init) ?? "")
        self.textLabel = NSTextField(labelWithString: text)
        self.clickButton = NSButton(title: "", target: target, action: action)
        super.init(frame: .zero)
        translatesAutoresizingMaskIntoConstraints = true
        wantsLayer = true
        layer?.zPosition = 10

        numberLabel.font = Self.numberFont
        numberLabel.alignment = .right
        numberLabel.lineBreakMode = .byClipping
        numberLabel.maximumNumberOfLines = 1
        numberLabel.wantsLayer = true
        numberLabel.translatesAutoresizingMaskIntoConstraints = true

        textLabel.font = Self.textFont
        textLabel.alignment = .left
        textLabel.lineBreakMode = .byTruncatingTail
        textLabel.maximumNumberOfLines = 1
        textLabel.wantsLayer = true
        textLabel.translatesAutoresizingMaskIntoConstraints = true

        clickButton.tag = globalIndex
        clickButton.isBordered = false
        (clickButton.cell as? NSButtonCell)?.highlightsBy = []
        clickButton.translatesAutoresizingMaskIntoConstraints = true

        addSubview(numberLabel)
        addSubview(textLabel)
        addSubview(clickButton)

        applySelectionAppearance()
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func layout() {
        super.layout()
        let h = bounds.height
        let inset = CandidateWindowController.cellHorizontalInset
        let numW = CandidateWindowController.numberSlotWidth
        let textX = inset + numW + CandidateWindowController.numberTextGap
        let textW = max(0, bounds.width - textX - inset)
        numberLabel.frame = NSRect(x: inset, y: floor((h - 14) / 2) + 1.5, width: numW, height: 14)
        textLabel.frame = NSRect(x: textX, y: floor((h - 20) / 2), width: textW, height: 20)
        clickButton.frame = bounds
    }

    func configure(text: String, number: Int?, globalIndex: Int, isSelected: Bool) {
        if textLabel.stringValue != text {
            textLabel.stringValue = text
        }
        let numStr = number.map(String.init) ?? ""
        if numberLabel.stringValue != numStr {
            numberLabel.stringValue = numStr
        }
        clickButton.tag = globalIndex
        if isSelectedState != isSelected {
            isSelectedState = isSelected
            applySelectionAppearance()
        }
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

    func applySelectionAppearance() {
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
    nonisolated static let pageSize = 7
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
    private var renderedCandidateRevision: UInt64 = 0
    private var renderedTotalCandidateCount: Int = 0
    private var renderedWindowStartIndex: Int = 0
    private var renderedExpanded: Bool = false
    private var renderedCollapsedPage: Int = -1
    private var renderedSelectedIndex: Int = 0
    private var renderedFirstRowSize: Int = CandidateWindowController.pageSize
    nonisolated private static let firstRowSizeStorage = OSAllocatedUnfairLock(initialState: CandidateWindowController.pageSize)
    nonisolated static var currentFirstRowSize: Int {
        firstRowSizeStorage.withLock { $0 }
    }
    private(set) var currentPanelVersion: UInt64 = 0

    // Reusable persistent collapsed-bar view pool (zero view alloc/dealloc or AutoLayout on keystrokes)
    private var collapsedContainer: FlippedDocumentView?
    private var collapsedCellPool: [CandidateCellView] = []
    private var collapsedCells: [Int: CandidateCellView] = [:]
    private var collapsedPillView: SelectionPillView?
    private var collapsedPageLabel: NSTextField?
    private var collapsedChevronButton: NSButton?
    private var lastAppliedAppearanceName: NSAppearance.Name?

    // Cached text measurement attributes & widths to keep layout <0.1 ms
    private static let cellMeasureAttrs: [NSAttributedString.Key: Any] = [
        .font: NSFont.systemFont(ofSize: 15, weight: .regular),
    ]
    private static let indicatorMeasureAttrs: [NSAttributedString.Key: Any] = [
        .font: NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .regular),
    ]
    private var regularTextWidthCache: [String: CGFloat] = [:]

    // Expanded grid live references
    private var expandedTopBar: FlippedDocumentView?
    private var expandedTopDivider: NSView?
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
    fileprivate static let cellHorizontalInset: CGFloat = 5
    fileprivate static let numberSlotWidth: CGFloat = 8
    fileprivate static let numberTextGap: CGFloat = 2
    /// `NSTextFieldCell` reserves 2pt of internal line-fragment padding on both left and right edges (4pt total).
    private static let labelHorizontalPadding: CGFloat = 4
    private static let labelSafetyMargin: CGFloat = 2
    private static let interColumnGap: CGFloat = 2
    private static let minExpandedColumnWidth: CGFloat = 40
    private static let maxExpandedColumnWidth: CGFloat = 168
    private static let cellChromeWidth: CGFloat =
        cellHorizontalInset * 2 + numberSlotWidth + numberTextGap + labelHorizontalPadding + labelSafetyMargin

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

    /// Pre-build the persistent 7-slot collapsed view pool and SF Symbol chevron on launch so the
    /// very first keystroke popup never suffers a ~40 ms cold UI initialization spike.
    func prewarm() {
        ensureCollapsedHierarchy()
        _ = measuredRegularTextWidth("你好")
    }

    func show(
        candidates: [String]?,
        selectedIndex: Int,
        isExpanded: Bool = false,
        candidateRevision: UInt64 = 0,
        totalCandidateCount: Int? = nil,
        windowStartIndex: Int = 0,
        panelVersion: UInt64 = 0,
        near cursorRect: NSRect,
        onSelect: @escaping (Int) -> Void,
        onToggleExpand: @escaping () -> Void = {}
    ) {
        let effectiveTotalCount: Int
        if let totalCandidateCount {
            effectiveTotalCount = max(0, totalCandidateCount)
        } else if let candidates {
            effectiveTotalCount = candidates.count
        } else {
            effectiveTotalCount = renderedTotalCandidateCount
        }

        guard effectiveTotalCount > 0 else {
            hide()
            return
        }

        let activeCandidates: [String]
        let activeWindowStartIndex: Int
        let isDeltaReuse: Bool
        if let incoming = candidates {
            guard !incoming.isEmpty else {
                hide()
                return
            }
            activeCandidates = incoming
            activeWindowStartIndex = max(0, windowStartIndex)
            isDeltaReuse = false
        } else {
            // Defensive guard: never index into an empty or revision-mismatched cache on delta updates.
            guard !renderedCandidates.isEmpty,
                  (candidateRevision == 0 || candidateRevision == renderedCandidateRevision) else {
                hide()
                return
            }
            activeCandidates = renderedCandidates
            activeWindowStartIndex = renderedWindowStartIndex
            isDeltaReuse = true
        }

        self.currentPanelVersion = panelVersion
        self.onCandidateClicked = onSelect
        self.onToggleExpand = onToggleExpand

        let cols = Self.pageSize
        let safeSelected = min(max(0, selectedIndex), effectiveTotalCount - 1)
        let firstRowFit: CollapsedBarLayout?
        let effectiveFirstRowSize: Int
        if activeWindowStartIndex == 0 {
            let computed = computeFirstRowLayout(
                candidates: activeCandidates,
                totalCandidateCount: effectiveTotalCount,
                near: cursorRect
            )
            firstRowFit = computed
            effectiveFirstRowSize = computed.visibleCount
        } else {
            firstRowFit = nil
            effectiveFirstRowSize = (candidateRevision > 0 && candidateRevision == renderedCandidateRevision)
                ? renderedFirstRowSize
                : cols
        }
        let pagination = CandidateRowPagination(
            totalCount: effectiveTotalCount,
            firstRowSize: effectiveFirstRowSize,
            pageSize: cols
        )
        Self.firstRowSizeStorage.withLock { $0 = pagination.firstRowSize }
        let canRenderExpanded = isExpanded
            && pagination.hasMultipleRows
            && activeWindowStartIndex == 0
            && activeCandidates.count >= effectiveTotalCount
            && firstRowFit != nil
        let effectiveExpanded = canRenderExpanded
        let currentPage = pagination.rowIndex(for: safeSelected)

        let wasVisible = panel.isVisible
        let wasExpanded = renderedExpanded
        let sameRevision: Bool
        if isDeltaReuse {
            sameRevision = true
        } else if candidateRevision > 0 && candidateRevision == renderedCandidateRevision {
            sameRevision = (activeWindowStartIndex == renderedWindowStartIndex)
                && (activeCandidates.count == renderedCandidates.count)
                && (effectiveTotalCount == renderedTotalCandidateCount)
        } else {
            sameRevision = false
        }
        let sameCandidates = sameRevision && (renderedFirstRowSize == pagination.firstRowSize)

        // Fast path 1: same collapsed bar page, only selection moved -> slide highlight pill with spring damping.
        if wasVisible && sameCandidates && !effectiveExpanded && !wasExpanded && currentPage == renderedCollapsedPage {
            updateCollapsedSelectionInPlace(to: safeSelected, pagination: pagination)
            return
        }

        // Fast path 2: same expanded grid, only selection moved -> slide 2D highlight pill & smooth-scroll.
        if wasVisible && sameCandidates && effectiveExpanded && wasExpanded {
            updateExpandedSelectionInPlace(to: safeSelected, pagination: pagination)
            return
        }

        let isExpandCollapseTransition = wasVisible && (wasExpanded != effectiveExpanded)
        let previousSelectedRectInPanel = currentSelectedPillRectInEffectView()

        let currentAppearance = effectView.effectiveAppearance.name
        if lastAppliedAppearanceName != currentAppearance {
            lastAppliedAppearanceName = currentAppearance
            effectView.layer?.borderColor = resolvedCGColor(NSColor.separatorColor.withAlphaComponent(0.35))
            let accent = resolvedCGColor(.controlAccentColor)
            collapsedPillView?.layer?.backgroundColor = accent
            for cell in collapsedCellPool {
                cell.applySelectionAppearance()
            }
            collapsedPageLabel?.textColor = Self.secondaryTextColor
            collapsedChevronButton?.contentTintColor = Self.secondaryTextColor
        }

        if !isDeltaReuse {
            renderedCandidates = activeCandidates
            renderedWindowStartIndex = activeWindowStartIndex
        }
        renderedCandidateRevision = candidateRevision
        renderedTotalCandidateCount = effectiveTotalCount
        renderedExpanded = effectiveExpanded
        renderedCollapsedPage = currentPage
        renderedSelectedIndex = safeSelected
        renderedFirstRowSize = pagination.firstRowSize

        if !effectiveExpanded {
            clearExpandedHierarchy()
            renderCollapsedBar(
                candidates: activeCandidates,
                windowStartIndex: activeWindowStartIndex,
                selectedIndex: safeSelected,
                pagination: pagination,
                firstRowLayout: firstRowFit,
                near: cursorRect,
                wasVisible: wasVisible,
                animateFromCollapse: isExpandCollapseTransition,
                previousPillRect: previousSelectedRectInPanel
            )
        } else if let firstRowFit {
            collapsedContainer?.removeFromSuperview()
            clearExpandedHierarchy()
            renderExpandedScrollableGrid(
                candidates: activeCandidates,
                selectedIndex: safeSelected,
                pagination: pagination,
                firstRowLayout: firstRowFit,
                near: cursorRect,
                wasVisible: wasVisible,
                animateFromExpand: isExpandCollapseTransition,
                previousPillRect: previousSelectedRectInPanel
            )
        }
    }

    func hide() {
        currentPanelVersion = 0
        Self.firstRowSizeStorage.withLock { $0 = Self.pageSize }
        renderedFirstRowSize = Self.pageSize
        onCandidateClicked = nil
        onToggleExpand = nil
        clearExpandedHierarchy()
        renderedCandidates = []
        renderedCandidateRevision = 0
        renderedTotalCandidateCount = 0
        renderedWindowStartIndex = 0
        renderedExpanded = false
        renderedCollapsedPage = -1
        renderedSelectedIndex = 0
        effectView.layer?.removeAllAnimations()
        effectView.layer?.opacity = 1
        effectView.layer?.transform = CATransform3DIdentity
        panel.orderOut(nil)
    }

    private func clearExpandedHierarchy() {
        expandedTopBar?.removeFromSuperview()
        expandedTopDivider?.removeFromSuperview()
        expandedScrollView?.removeFromSuperview()
        expandedTopBar = nil
        expandedTopDivider = nil
        expandedTopCells.removeAll(keepingCapacity: true)
        expandedTopPillView = nil
        expandedScrollView = nil
        expandedDocView = nil
        expandedGridCells.removeAll(keepingCapacity: true)
        expandedGridRowRects.removeAll(keepingCapacity: true)
        expandedGridPillView = nil
        expandedPageLabel = nil
    }

    private func measuredRegularTextWidth(_ text: String) -> CGFloat {
        if let hit = regularTextWidthCache[text] { return hit }
        let w = ceil((text as NSString).size(withAttributes: Self.cellMeasureAttrs).width)
        if regularTextWidthCache.count >= 2048 {
            regularTextWidthCache.removeAll(keepingCapacity: true)
        }
        regularTextWidthCache[text] = w
        return w
    }

    private func ensureCollapsedHierarchy() {
        if collapsedContainer == nil {
            let accentCGColor = resolvedCGColor(.controlAccentColor)
            let container = FlippedDocumentView()
            container.wantsLayer = true
            container.translatesAutoresizingMaskIntoConstraints = true

            let pillView = SelectionPillView(cornerRadius: Self.cellPillHeight / 2, accentCGColor: accentCGColor)
            container.addSubview(pillView)

            var pool: [CandidateCellView] = []
            pool.reserveCapacity(Self.pageSize)
            for slot in 0..<Self.pageSize {
                let cell = makeUniformGridCell(text: "", number: slot + 1, globalIndex: slot, frame: .zero, isSelected: false)
                cell.isHidden = true
                container.addSubview(cell)
                pool.append(cell)
            }

            let pageLabel = makePageIndicatorLabel(currentRow: 0, totalRows: 1)
            pageLabel.translatesAutoresizingMaskIntoConstraints = true
            pageLabel.isHidden = true
            container.addSubview(pageLabel)

            let chevronButton = makeExpandToggleButton(isExpanded: false, useAutoLayout: false)
            chevronButton.isHidden = true
            container.addSubview(chevronButton)

            collapsedContainer = container
            collapsedPillView = pillView
            collapsedCellPool = pool
            collapsedPageLabel = pageLabel
            collapsedChevronButton = chevronButton
        }

        if let container = collapsedContainer, container.superview !== effectView {
            effectView.addSubview(container)
        }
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
            if renderedSelectedIndex < renderedFirstRowSize,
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

    private func updatePageLabel(_ label: NSTextField?, row: Int, totalRows: Int, animated: Bool) {
        guard let label else { return }
        let nextText = "\(row + 1)/\(totalRows)"
        guard label.stringValue != nextText else { return }
        if animated { addSyncFade(to: label.layer, duration: 0.18) }
        label.stringValue = nextText
    }

    private func expandedCell(at index: Int, firstRowSize: Int) -> CandidateCellView? {
        index < firstRowSize ? expandedTopCells[index] : expandedGridCells[index]
    }

    private func updateCollapsedSelectionInPlace(to newSelected: Int, pagination: CandidateRowPagination) {
        let oldSelected = renderedSelectedIndex
        guard oldSelected != newSelected else { return }

        let shouldAnimate = !reduceMotion
        renderedSelectedIndex = newSelected

        // Commit pill spring and label/number color cross-fade inside the same CATransaction so they start on the exact same VSync frame.
        CATransaction.begin()
        collapsedCells[oldSelected]?.setSelected(false, animated: shouldAnimate)
        collapsedCells[newSelected]?.setSelected(true, animated: shouldAnimate)
        updatePageLabel(collapsedPageLabel, row: pagination.rowIndex(for: newSelected), totalRows: pagination.totalRows, animated: shouldAnimate)

        if let pillView = collapsedPillView,
           let targetCell = collapsedCells[newSelected] {
            animatePill(pillView, to: targetCell.frame, animated: shouldAnimate)
        }
        CATransaction.commit()
    }

    private func updateExpandedSelectionInPlace(to newSelected: Int, pagination: CandidateRowPagination) {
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

    private static func visibleScreenFrame(near cursorRect: NSRect) -> NSRect {
        let anchorPoint = (cursorRect != .zero) ? cursorRect.origin : NSEvent.mouseLocation
        let screen = NSScreen.screens.first(where: { $0.frame.contains(anchorPoint) })
            ?? NSScreen.main
            ?? NSScreen.screens.first
        return screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
    }

    private static func maxBarWidth(near cursorRect: NSRect) -> CGFloat {
        let visibleWidth = visibleScreenFrame(near: cursorRect).width
        return min(max(440, floor(visibleWidth * 0.48)), 580)
    }

    private func requiredGridColumnWidth(for text: String) -> Double {
        CandidateGridMetrics.requiredColumnWidth(
            textWidth: Double(measuredRegularTextWidth(text)),
            cellHorizontalInset: Double(Self.cellHorizontalInset),
            numberSlotWidth: Double(Self.numberSlotWidth),
            numberTextGap: Double(Self.numberTextGap),
            interColumnGap: Double(Self.interColumnGap),
            labelHorizontalPadding: Double(Self.labelHorizontalPadding),
            safetyMargin: Double(Self.labelSafetyMargin)
        )
    }

    private func computeFirstRowLayout(
        candidates: [String],
        totalCandidateCount: Int,
        near cursorRect: NSRect
    ) -> CollapsedBarLayout {
        let cols = Self.pageSize
        let maxCount = min(cols, candidates.count)
        let naturalWidths = (0..<maxCount).map {
            Double(max(measuredRegularTextWidth(candidates[$0]) + Self.cellChromeWidth, 30))
        }
        let maxBar = Double(Self.maxBarWidth(near: cursorRect))
        let estRows = max(1, (totalCandidateCount + cols - 1) / cols)
        let pageText = "\(estRows)/\(estRows)"
        let estAccessoryWidth = Double(
            ceil((pageText as NSString).size(withAttributes: Self.indicatorMeasureAttrs).width)
                + Self.labelHorizontalPadding
                + Self.labelSafetyMargin
                + Self.interColumnGap + 2 + 2 + 16
        )

        let computeLayout: (Double) -> CollapsedBarLayout = { accessoryWidth in
            CollapsedBarLayout.compute(
                cellNaturalWidths: naturalWidths,
                maxBarWidth: maxBar,
                horizontalPadding: Double(Self.horizontalPadding),
                interColumnGap: Double(Self.interColumnGap),
                accessoryWidth: accessoryWidth,
                minCellWidth: 30,
                minPanelWidth: 96
            )
        }
        if totalCandidateCount <= cols {
            let singleRow = computeLayout(0)
            if singleRow.visibleCount == totalCandidateCount {
                return singleRow
            }
        }
        return computeLayout(estAccessoryWidth)
    }

    // MARK: - Collapsed Single-Row Bar (Zero-Rebuild Persistent Pool)

    private func renderCollapsedBar(
        candidates: [String],
        windowStartIndex: Int,
        selectedIndex: Int,
        pagination: CandidateRowPagination,
        firstRowLayout: CollapsedBarLayout?,
        near cursorRect: NSRect,
        wasVisible: Bool,
        animateFromCollapse: Bool,
        previousPillRect: NSRect?
    ) {
        ensureCollapsedHierarchy()
        guard let container = collapsedContainer,
              let pillView = collapsedPillView else {
            return
        }

        let cols = Self.pageSize
        let currentPage = pagination.rowIndex(for: selectedIndex)
        let totalRows = pagination.totalRows
        let pageRange = pagination.rowRange(forRow: currentPage)
        let pageStart = pageRange.lowerBound
        let visibleCount = pageRange.count
        let cellY = floor((Self.topRowHeight - Self.cellPillHeight) / 2)

        collapsedCells.removeAll(keepingCapacity: true)
        var cursorX = Self.horizontalPadding
        var selectedCellFrame: NSRect?

        CATransaction.begin()
        CATransaction.setDisableActions(true)

        for slot in 0..<cols {
            let cell = collapsedCellPool[slot]
            if slot < visibleCount {
                let globalIdx = pageStart + slot
                let localIdx = globalIdx - windowStartIndex
                guard localIdx >= 0 && localIdx < candidates.count else {
                    if !cell.isHidden { cell.isHidden = true }
                    continue
                }
                let text = candidates[localIdx]
                let isSelected = (globalIdx == selectedIndex)
                let cellWidth: CGFloat
                if currentPage == 0, let firstRowLayout, slot < firstRowLayout.cellWidths.count {
                    cellWidth = CGFloat(firstRowLayout.cellWidths[slot])
                } else {
                    cellWidth = max(measuredRegularTextWidth(text) + Self.cellChromeWidth, 30)
                }
                let cellFrame = NSRect(x: cursorX, y: cellY, width: cellWidth, height: Self.cellPillHeight)

                cell.configure(text: text, number: slot + 1, globalIndex: globalIdx, isSelected: isSelected)
                if cell.isHidden { cell.isHidden = false }
                if cell.frame != cellFrame {
                    cell.frame = cellFrame
                    cell.needsLayout = true
                }
                collapsedCells[globalIdx] = cell
                if isSelected {
                    selectedCellFrame = cellFrame
                }
                cursorX += cellWidth + Self.interColumnGap
            } else if !cell.isHidden {
                cell.isHidden = true
            }
        }

        if visibleCount > 0 {
            cursorX -= Self.interColumnGap
        }

        if totalRows > 1, let lbl = collapsedPageLabel, let btn = collapsedChevronButton {
            let pageText = "\(currentPage + 1)/\(totalRows)"
            if lbl.stringValue != pageText {
                lbl.stringValue = pageText
            }
            let lblW = ceil((pageText as NSString).size(withAttributes: Self.indicatorMeasureAttrs).width)
                + Self.labelHorizontalPadding
                + Self.labelSafetyMargin
            let lblH: CGFloat = 14
            cursorX += Self.interColumnGap + 2
            lbl.frame = NSRect(x: cursorX, y: floor((Self.topRowHeight - lblH) / 2), width: lblW, height: lblH)
            if lbl.isHidden { lbl.isHidden = false }
            cursorX += lblW + 2

            let btnW: CGFloat = 16
            let btnH: CGFloat = 18
            btn.frame = NSRect(x: cursorX, y: floor((Self.topRowHeight - btnH) / 2), width: btnW, height: btnH)
            if btn.isHidden { btn.isHidden = false }
            cursorX += btnW
        } else {
            if collapsedPageLabel?.isHidden == false { collapsedPageLabel?.isHidden = true }
            if collapsedChevronButton?.isHidden == false { collapsedChevronButton?.isHidden = true }
        }

        let naturalWidth = max(ceil(cursorX + Self.horizontalPadding), 96)
        let targetSize = NSSize(width: naturalWidth, height: Self.topRowHeight)
        container.frame = NSRect(origin: .zero, size: targetSize)

        let targetFrame = Self.clampedFrame(size: targetSize, near: cursorRect)
        let shouldAnimate = !reduceMotion

        if animateFromCollapse && shouldAnimate {
            CATransaction.commit()
            animatePanelFrame(to: targetFrame, duration: 0.28)
            if let btn = collapsedChevronButton, !btn.isHidden {
                animateChevronPop(btn)
            }
        } else {
            if panel.frame != targetFrame {
                // `display: false` avoids blocking IMK handle(_:client:) on synchronous WindowServer blur/shadow redraw.
                panel.setFrame(targetFrame, display: false)
            }
            CATransaction.commit()
        }

        if let pillFrame = selectedCellFrame {
            if pillView.isHidden { pillView.isHidden = false }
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
        } else {
            pillView.isHidden = true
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
        pagination: CandidateRowPagination,
        firstRowLayout: CollapsedBarLayout,
        near cursorRect: NSRect,
        wasVisible: Bool,
        animateFromExpand: Bool,
        previousPillRect: NSRect?
    ) {
        let cols = Self.pageSize
        let topCount = pagination.rowRange(forRow: 0).count
        let totalRows = pagination.totalRows
        let currentRow = pagination.rowIndex(for: selectedIndex)
        let accentCGColor = resolvedCGColor(.controlAccentColor)
        let hairlineCGColor = resolvedCGColor(NSColor.separatorColor.withAlphaComponent(0.35))
        let topDividerCGColor = resolvedCGColor(NSColor.separatorColor.withAlphaComponent(0.45))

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

        // 3. Build Row 0 (free-flow at full natural widths for long sentences; column-aligned for short words).
        let topBar = FlippedDocumentView()
        topBar.wantsLayer = true
        topBar.translatesAutoresizingMaskIntoConstraints = false
        let topPillView = SelectionPillView(cornerRadius: Self.cellPillHeight / 2, accentCGColor: accentCGColor)
        topBar.addSubview(topPillView)

        let topCellY = floor((Self.topRowHeight - Self.cellPillHeight) / 2)
        var topCellsByIndex: [Int: CandidateCellView] = [:]
        var freeFlowCursorX = Self.horizontalPadding

        for col in 0..<topCount {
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
                let cellNumber = pagination.displayNumber(forCandidateIndex: globalIdx, selectedIndex: selectedIndex)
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
        expandedTopDivider = topDivider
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
        } else if panel.frame != targetFrame {
            panel.setFrame(targetFrame, display: false)
        }

        // Position selection pill cleanly (with smooth spring drop when expanding via ↓ / →)
        if selectedIndex < topCount, let cell = topCellsByIndex[selectedIndex] {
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

        layer.add(makeSpring("position", from: NSValue(point: fromPosition), to: NSValue(point: targetPosition), stiffness: 260, damping: 25), forKey: "pillSpringPosition")
        layer.add(makeSpring("bounds", from: NSValue(rect: fromBounds), to: NSValue(rect: targetBounds), stiffness: 260, damping: 25), forKey: "pillSpringBounds")
    }

    private func makeSpring(
        _ keyPath: String,
        from: Any,
        to: Any,
        stiffness: CGFloat,
        damping: CGFloat
    ) -> CASpringAnimation {
        let anim = CASpringAnimation(keyPath: keyPath)
        anim.fromValue = from
        anim.toValue = to
        anim.mass = 1.0
        anim.stiffness = stiffness
        anim.damping = damping
        anim.initialVelocity = 0
        anim.duration = anim.settlingDuration
        anim.isRemovedOnCompletion = true
        return anim
    }

    private func makeOpacityFade(from: Double, duration: TimeInterval, easeOut: Bool = false) -> CABasicAnimation {
        let fade = CABasicAnimation(keyPath: "opacity")
        fade.fromValue = from
        fade.toValue = 1.0
        fade.duration = duration
        if easeOut { fade.timingFunction = CAMediaTimingFunction(name: .easeOut) }
        return fade
    }

    private func animatePanelFrame(to targetFrame: NSRect, duration: TimeInterval) {
        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = duration
            ctx.allowsImplicitAnimation = true
            // Smooth Apple-style spring-out damping tail
            ctx.timingFunction = CAMediaTimingFunction(controlPoints: 0.16, 1.0, 0.30, 1.0)
            panel.animator().setFrame(targetFrame, display: false)
        }
    }

    private func animateGridReveal(divider: NSView, scrollView: NSScrollView) {
        divider.layer?.add(makeOpacityFade(from: 0.0, duration: 0.24), forKey: "dividerFade")
        // `scrollView` uses non-flipped AppKit coordinates (+y is up), so +10 -> 0 drops smoothly down from the divider.
        if let gridLayer = scrollView.layer {
            gridLayer.add(makeOpacityFade(from: 0.0, duration: 0.24, easeOut: true), forKey: "gridFade")
            gridLayer.add(makeSpring("transform.translation.y", from: 10.0, to: 0.0, stiffness: 230, damping: 23), forKey: "gridSpringSlide")
        }
    }

    private func animateChevronPop(_ button: NSButton) {
        button.wantsLayer = true
        button.layer?.add(makeOpacityFade(from: 0.35, duration: 0.20), forKey: "chevronFade")
    }

    private func presentPanelWithPopIn(animated: Bool) {
        panel.orderFront(nil)
        guard animated, let layer = effectView.layer else { return }
        layer.add(makeOpacityFade(from: 0.0, duration: 0.16, easeOut: true), forKey: "panelFadeIn")
        // `effectView` is non-flipped (+y is up), so +6 -> 0 softly settles downward from the cursor line.
        layer.add(makeSpring("transform.translation.y", from: 6.0, to: 0.0, stiffness: 320, damping: 27), forKey: "panelPopSlide")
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
            target: self,
            action: #selector(handleCandidateButton(_:))
        )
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

    private func makeExpandToggleButton(isExpanded: Bool, useAutoLayout: Bool = true) -> NSButton {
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
        if useAutoLayout {
            button.translatesAutoresizingMaskIntoConstraints = false
            NSLayoutConstraint.activate([
                button.widthAnchor.constraint(greaterThanOrEqualToConstant: 16),
                button.heightAnchor.constraint(greaterThanOrEqualToConstant: 18),
            ])
        } else {
            button.translatesAutoresizingMaskIntoConstraints = true
        }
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
        let visible = visibleScreenFrame(near: cursorRect)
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

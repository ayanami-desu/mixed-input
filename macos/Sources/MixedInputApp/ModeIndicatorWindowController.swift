import AppKit
import MixedCore

/// Compact transient HUD pill displaying `中` or `英` near the caret when toggling input modes.
@MainActor
final class ModeIndicatorWindowController {
    static let shared = ModeIndicatorWindowController()

    private let panel: NSPanel
    private let label: NSTextField
    private var hideWorkItem: DispatchWorkItem?

    private init() {
        panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 36, height: 32),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.level = .popUpMenu
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.ignoresMouseEvents = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]

        let visualEffect = NSVisualEffectView()
        visualEffect.material = .popover
        visualEffect.blendingMode = .behindWindow
        visualEffect.state = .active
        visualEffect.wantsLayer = true
        visualEffect.layer?.cornerRadius = 8
        visualEffect.layer?.masksToBounds = true

        label = NSTextField(labelWithString: "中")
        label.font = NSFont.systemFont(ofSize: 14, weight: .semibold)
        label.alignment = .center
        label.textColor = .labelColor
        label.translatesAutoresizingMaskIntoConstraints = false

        visualEffect.addSubview(label)
        NSLayoutConstraint.activate([
            label.leadingAnchor.constraint(equalTo: visualEffect.leadingAnchor, constant: 10),
            label.trailingAnchor.constraint(equalTo: visualEffect.trailingAnchor, constant: -10),
            label.topAnchor.constraint(equalTo: visualEffect.topAnchor, constant: 6),
            label.bottomAnchor.constraint(equalTo: visualEffect.bottomAnchor, constant: -6),
        ])

        panel.contentView = visualEffect
    }

    func show(mode: InputMode, near cursorRect: NSRect) {
        hideWorkItem?.cancel()
        label.stringValue = mode.shortBadgeText
        switch mode.badgeColorRole {
        case .primaryLabel:
            label.textColor = .labelColor
        }

        panel.contentView?.layoutSubtreeIfNeeded()
        var fitting = panel.contentView?.fittingSize ?? NSSize(width: 36, height: 30)
        fitting.width = max(ceil(fitting.width), 34)
        fitting.height = max(ceil(fitting.height), 30)

        let frame = CandidateWindowController.clampedFrame(size: fitting, near: cursorRect)
        panel.setFrame(frame, display: true)
        panel.alphaValue = 1.0
        panel.orderFront(nil)

        let workItem = DispatchWorkItem { [weak self] in
            self?.hide()
        }
        hideWorkItem = workItem
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.75, execute: workItem)
    }

    func hide() {
        hideWorkItem?.cancel()
        hideWorkItem = nil
        panel.orderOut(nil)
    }
}

import AppKit
import Carbon
import Foundation
import XCTest
@testable import MixedCore

/// Property-based and invariant regression tests for macOS app bundle metadata, TIS registration, menu, and manager UI.
final class AppAndManagerPropertyTests: XCTestCase {
    // MARK: - Prop 8: macOS IMK Bundle Info.plist, Localization & Vector Template Icon Invariants
    // Guards against: missing `TISInputSourceID` inside mode dict (causing `.MixedInput.MixedInput.xiaohe` mismatch
    // that hides the IME from the menu bar & blanks the icon), missing localized names, low-res raster icon pixelation
    // in the switcher HUD, and opaque box-backed template icons that render as an ugly white block inside the macOS blue cursor pill.

    func testProp08_MacOSBundleMetadataLocalizationAndIconInvariants() throws {
        let appDir = PropertyTestHelpers.repoRootURL().appendingPathComponent("macos/Sources/MixedInputApp")
        let plistURL = appDir.appendingPathComponent("Info.plist")
        let plistData = try Data(contentsOf: plistURL)
        let plistObj = try PropertyListSerialization.propertyList(from: plistData, format: nil)
        guard let plist = plistObj as? [String: Any] else {
            return XCTFail("Info.plist must be a dictionary")
        }

        guard let topTISID = plist["TISInputSourceID"] as? String, !topTISID.isEmpty else {
            return XCTFail("Info.plist must define top-level TISInputSourceID")
        }
        XCTAssertEqual(
            plist["TISIntendedLanguage"] as? String,
            "zh-Hans",
            "Info.plist must set top-level TISIntendedLanguage = zh-Hans (matching SCIM)"
        )
        XCTAssertEqual(
            plist["TISIconIsTemplate"] as? Bool,
            true,
            "Info.plist must set TISIconIsTemplate = true so macOS tints the badge in Dark/Light mode"
        )
        XCTAssertEqual(
            plist["tsInputMethodIconFileKey"] as? String,
            "icon_zh.pdf",
            "Info.plist must set top-level tsInputMethodIconFileKey = icon_zh.pdf so parent TIS source also shows 双"
        )
        XCTAssertEqual(
            plist["TICapsLockLanguageSwitchCapable"] as? Bool,
            true,
            "Info.plist must set TICapsLockLanguageSwitchCapable = true so macOS Caps Lock ABC switching works"
        )
        let repertoire = plist["tsInputMethodCharacterRepertoireKey"] as? [String] ?? []
        XCTAssertEqual(
            repertoire,
            ["Hans"],
            "tsInputMethodCharacterRepertoireKey must exclude 'Latn' so macOS TIS does not mark the IME ASCII-capable and block Caps Lock -> ABC switching"
        )
        guard let modeDict = plist["ComponentInputModeDict"] as? [String: Any],
              let modeList = modeDict["tsInputModeListKey"] as? [String: [String: Any]],
              let orderedModes = modeDict["tsVisibleInputModeOrderedArrayKey"] as? [String],
              !orderedModes.isEmpty else {
            return XCTFail("Info.plist must define non-empty ComponentInputModeDict")
        }

        let resourcesDir = appDir.appendingPathComponent("Resources")

        let expectedModeID = "io.mixedinput.inputmethod.MixedInput.xiaohe"
        XCTAssertEqual(
            orderedModes,
            [expectedModeID],
            "ComponentInputModeDict must expose only the single xiaohe (双) mode (pure English uses macOS ABC)"
        )

        guard let cfg = modeList[expectedModeID] else {
            return XCTFail("Visible mode '\(expectedModeID)' missing from tsInputModeListKey")
        }
        XCTAssertEqual(modeList.count, 1, "ComponentInputModeDict must register exactly one input mode")
        // Explicit TISInputSourceID inside the mode dict prevents macOS from synthesizing a double-prefixed ID!
        XCTAssertEqual(
            cfg["TISInputSourceID"] as? String,
            expectedModeID,
            "Mode '\(expectedModeID)' must explicitly set TISInputSourceID == '\(expectedModeID)' to match AppleEnabledInputSources"
        )
        let iconLabels = cfg["TISIconLabels"] as? [String: String]
        XCTAssertEqual(
            iconLabels?["Primary"],
            "双",
            "Mode '\(expectedModeID)' must define TISIconLabels.Primary == '双' matching the borderless vector icon glyph"
        )
        XCTAssertEqual(cfg["TISIconIsTemplate"] as? Bool, true)
        XCTAssertEqual(cfg["tsInputModeIsVisibleKey"] as? Bool, true)
        XCTAssertEqual(cfg["tsInputModeMenuIconFileKey"] as? String, "icon_zh.pdf")
        XCTAssertEqual(cfg["tsInputModePaletteIconFileKey"] as? String, "icon_zh.pdf")
        XCTAssertEqual(cfg["tsInputModeAlternateMenuIconFileKey"] as? String, "icon_zh.pdf")

        // Every localization must provide a human-readable display name (never raw bundle ID).
        for lproj in ["zh-Hans.lproj", "en.lproj", "Base.lproj"] {
            let stringsURL = resourcesDir.appendingPathComponent("\(lproj)/InfoPlist.strings")
            let dict = NSDictionary(contentsOf: stringsURL) as? [String: String]
            let localized = dict?[expectedModeID]
            XCTAssertNotNil(localized, "\(lproj)/InfoPlist.strings must localize '\(expectedModeID)'")
            XCTAssertFalse(
                localized?.contains("io.mixedinput.") ?? true,
                "Localized name in \(lproj) must not expose raw bundle ID"
            )
        }

        // Verify icon_zh.pdf (双) is a true scalable borderless monochrome vector PDF (22x16 pt)
        // so both the menu bar and the macOS blue cursor capsule render a crisp rounded `双` with zero white box.
        let iconFile = "icon_zh.pdf"
        do {
            let iconURL = resourcesDir.appendingPathComponent(iconFile)
            guard let img = NSImage(contentsOf: iconURL) else {
                return XCTFail("Failed to load Resources/\(iconFile)")
            }
            XCTAssertEqual(img.size.width, 22, accuracy: 0.5, "\(iconFile) must be 22 pt wide")
            XCTAssertEqual(img.size.height, 16, accuracy: 0.5, "\(iconFile) must be 16 pt tall")
            XCTAssertTrue(
                img.representations.contains(where: { $0 is NSPDFImageRep }),
                "\(iconFile) must contain an NSPDFImageRep so menu bar and cursor capsule render crisply at any scale"
            )

            for scale in [2, 3] {
                let w = 22 * scale
                let h = 16 * scale
                guard let rep = NSBitmapImageRep(
                    bitmapDataPlanes: nil,
                    pixelsWide: w,
                    pixelsHigh: h,
                    bitsPerSample: 8,
                    samplesPerPixel: 4,
                    hasAlpha: true,
                    isPlanar: false,
                    colorSpaceName: .deviceRGB,
                    bytesPerRow: 0,
                    bitsPerPixel: 0
                ) else {
                    return XCTFail("Failed to allocate bitmap for \(scale)x \(iconFile) render check")
                }
                NSGraphicsContext.saveGraphicsState()
                NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
                img.draw(in: NSRect(x: 0, y: 0, width: w, height: h))
                NSGraphicsContext.restoreGraphicsState()

                // Outer perimeter must be fully transparent (borderless glyph, no filled box background).
                for x in 0..<w {
                    XCTAssertLessThan(rep.colorAt(x: x, y: 0)?.alphaComponent ?? 1, 0.05, "\(iconFile) @\(scale)x top border must be transparent")
                    XCTAssertLessThan(rep.colorAt(x: x, y: h - 1)?.alphaComponent ?? 1, 0.05, "\(iconFile) @\(scale)x bottom border must be transparent")
                }
                for y in 0..<h {
                    XCTAssertLessThan(rep.colorAt(x: 0, y: y)?.alphaComponent ?? 1, 0.05, "\(iconFile) @\(scale)x left border must be transparent")
                    XCTAssertLessThan(rep.colorAt(x: w - 1, y: y)?.alphaComponent ?? 1, 0.05, "\(iconFile) @\(scale)x right border must be transparent")
                }

                // Interior must contain crisp monochrome black template glyph pixels without solid-box overfill.
                var opaqueCount = 0
                var nonMonochromeCount = 0
                for y in 0..<h {
                    for x in 0..<w {
                        guard let c = rep.colorAt(x: x, y: y)?.usingColorSpace(.deviceRGB) else { continue }
                        if c.alphaComponent > 0.5 {
                            opaqueCount += 1
                            if c.redComponent > 0.15 || c.greenComponent > 0.15 || c.blueComponent > 0.15 {
                                nonMonochromeCount += 1
                            }
                        }
                    }
                }
                let coverage = Double(opaqueCount) / Double(w * h)
                XCTAssertGreaterThan(coverage, 0.08, "\(iconFile) @\(scale)x glyph must be clearly visible (not blank)")
                XCTAssertLessThan(coverage, 0.45, "\(iconFile) @\(scale)x must be borderless (no filled box, coverage=\(coverage))")
                XCTAssertEqual(nonMonochromeCount, 0, "\(iconFile) @\(scale)x template foreground pixels must be monochrome black")
            }
        }
    }

    // MARK: - Prop 11: TIS Duplicate Registration & Stability Invariants
    // Guards against: macOS 26/27 HIToolbox bug where having the same third-party IME in both
    // `AppleEnabledThirdPartyInputSources` and `AppleEnabledInputSources` makes every filtered
    // `TISCreateInputSourceList` call append another duplicate input mode row in System Settings.

    func testProp11_TISDuplicateRegistrationInvariants() throws {
        // 1. Registration script must include the HIToolbox/inputsources deduplication guard.
        let scriptURL = PropertyTestHelpers.repoRootURL().appendingPathComponent("scripts/register_input_method.swift")
        let script = try String(contentsOf: scriptURL, encoding: .utf8)
        XCTAssertTrue(
            script.contains("AppleEnabledThirdPartyInputSources") && script.contains("AppleEnabledInputSources"),
            "register_input_method.swift must prune duplicate HIToolbox entries when present in AppleEnabledThirdPartyInputSources"
        )

        // 2. On hosts where MixedInput is installed, repeated filtered TIS queries must never multiply mode entries.
        let modeID = "io.mixedinput.inputmethod.MixedInput.xiaohe"
        let queries = [
            "com.apple.keylayout.ABC",
            modeID,
            "com.apple.keylayout.ABC",
            modeID,
            modeID,
        ]
        var counts: [Int] = []
        for id in queries {
            let filter = [kTISPropertyInputSourceID as String: id] as CFDictionary
            let list = (TISCreateInputSourceList(filter, true)?.takeRetainedValue() as? [TISInputSource]) ?? []
            if id == modeID {
                counts.append(list.count)
            }
        }
        if let first = counts.first, first > 0 {
            XCTAssertEqual(first, 1, "Installed MixedInput mode must appear exactly once in TIS (got \(counts))")
            XCTAssertTrue(
                counts.allSatisfy { $0 == first },
                "Repeated filtered TISCreateInputSourceList calls must remain constant without growing duplicates (got \(counts))"
            )
        }
    }

    // MARK: - Prop 16: Top-10 Chart Alignment & Proportional Scaling Invariants
    // Guards against: Swift Charts categorical-Y BarMark shifting bars by one row relative to labels or collapsing bar thickness.

    func testProp16_TopWordsBarChartAlignmentAndScalingInvariants() throws {
        // 1. Empty & demoted-only records produce no Top-10 entries.
        let emptyEntries = TopWordBarLayout.buildEntries(from: [], limit: 10)
        XCTAssertTrue(emptyEntries.isEmpty)

        let demotedOnly = [
            UserWordRecord(rawCode: "aa", text: "啊", count: -1, lastUsedTs: 100),
            UserWordRecord(rawCode: "bb", text: "吧", count: 0, lastUsedTs: 200),
        ]
        XCTAssertTrue(TopWordBarLayout.buildEntries(from: demotedOnly, limit: 10).isEmpty)

        // 2. Randomized / tied / overflowing datasets: strict cap at 10, 1-to-1 label/bar pairing, monotonic ratios.
        for countN in [1, 5, 10, 25] {
            var records: [UserWordRecord] = []
            for i in 0..<countN {
                records.append(UserWordRecord(
                    rawCode: "c\(i)",
                    text: "词\(i)",
                    count: (i % 7) + 1,
                    lastUsedTs: Int64(1_700_000_000 + (i * 13) % 50)
                ))
            }
            // Also inject demoted items that must never enter Top 10.
            records.append(UserWordRecord(rawCode: "dem", text: "降权词", count: -1, lastUsedTs: 1_900_000_000))

            let entries = TopWordBarLayout.buildEntries(from: records, limit: 10)
            XCTAssertEqual(entries.count, min(10, countN))
            XCTAssertEqual(Set(entries.map(\.id)).count, entries.count, "Every Top-10 bar row must have a unique ID")

            let maxCount = entries.first?.count ?? 1
            for (idx, entry) in entries.enumerated() {
                XCTAssertEqual(entry.rank, idx + 1)
                XCTAssertEqual(entry.displayLabel, "\(entry.text) (\(entry.rawCode))")
                XCTAssertGreaterThan(entry.count, 0)
                XCTAssertEqual(entry.ratio, Double(entry.count) / Double(maxCount), accuracy: 1e-9)
                if idx == 0 {
                    XCTAssertEqual(entry.ratio, 1.0, accuracy: 1e-9)
                } else {
                    XCTAssertGreaterThanOrEqual(entries[idx - 1].count, entry.count)
                    XCTAssertGreaterThanOrEqual(entries[idx - 1].ratio, entry.ratio)
                }

                let trackWidth = 220.0
                let w = TopWordBarLayout.barWidth(ratio: entry.ratio, availableTrackWidth: trackWidth, minBarWidth: 6)
                XCTAssertGreaterThanOrEqual(w, 6.0)
                XCTAssertLessThanOrEqual(w, trackWidth + 1e-9)
                if idx > 0 {
                    let prevW = TopWordBarLayout.barWidth(ratio: entries[idx - 1].ratio, availableTrackWidth: trackWidth, minBarWidth: 6)
                    XCTAssertGreaterThanOrEqual(prevW, w)
                }
            }
        }

        // 3. Structural guard: MixedInputManager uses aligned TopWordsBarChartCard instead of categorical BarMark.
        let src = try PropertyTestHelpers.loadSwiftSources(inRelativeDir: "macos/Sources/MixedInputManager")
        XCTAssertTrue(src.contains("TopWordsBarChartCard"), "MixedInputManager must render Top-10 using aligned TopWordsBarChartCard")
        XCTAssertFalse(src.contains("BarMark("), "Misaligned Swift Charts BarMark must not be used for Top-10 rows")
    }

    // MARK: - Prop 18: Custom Hotwords Scrollability & Nested-Scroll Isolation Invariants
    // Guards against: nested horizontal ScrollViews inside vertical lists swallowing scroll-wheel events on macOS.

    func testProp18_CustomHotwordsScrollabilityAndFlowLayoutInvariants() throws {
        // 1. AliasFlowGeometry places all pills inside container width without overlaps or horizontal scroll need.
        let sampleWidths: [[Double]] = [
            [48],
            [52, 64, 78, 92],
            [120, 110, 95, 88, 140, 60, 75, 130],
            [400], // Single pill wider than container clamps safely to maxWidth
        ]
        for widths in sampleWidths {
            let sizes = widths.map { (width: $0, height: 20.0) }
            for maxWidth in [120.0, 260.0, 420.0] {
                let layout = AliasFlowGeometry.layout(
                    itemSizes: sizes,
                    maxWidth: maxWidth,
                    horizontalSpacing: 6,
                    verticalSpacing: 5
                )
                XCTAssertEqual(layout.placements.count, sizes.count)
                for p in layout.placements {
                    XCTAssertGreaterThanOrEqual(p.x, 0)
                    XCTAssertGreaterThanOrEqual(p.y, 0)
                    XCTAssertLessThanOrEqual(p.x + p.width, maxWidth + 0.001)
                    XCTAssertLessThanOrEqual(p.y + p.height, layout.totalHeight + 0.001)
                }
                for i in 0..<layout.placements.count {
                    for j in (i + 1)..<layout.placements.count {
                        let a = layout.placements[i]
                        let b = layout.placements[j]
                        let overlapX = a.x < b.x + b.width - 0.001 && b.x < a.x + a.width - 0.001
                        let overlapY = a.y < b.y + b.height - 0.001 && b.y < a.y + a.height - 0.001
                        XCTAssertFalse(overlapX && overlapY, "Flow layout pills must never overlap")
                    }
                }
            }
        }

        // 2. Structural guard: no nested ScrollView(.horizontal) inside vertical tables, and bounded window sizing.
        let managerViewSrc = try PropertyTestHelpers.loadSwiftSources(inRelativeDir: "macos/Sources/MixedInputManager")
        XCTAssertFalse(
            managerViewSrc.contains("ScrollView(.horizontal"),
            "Rows inside vertical tables must not embed ScrollView(.horizontal), which swallows vertical scrollWheel events on macOS"
        )
        XCTAssertTrue(managerViewSrc.contains("ScrollView(.vertical"))
        XCTAssertTrue(managerViewSrc.contains("AliasFlowLayout"))
        XCTAssertTrue(managerViewSrc.contains("PaginationFooterBar"))

        let managerAppURL = PropertyTestHelpers.repoRootURL().appendingPathComponent("macos/Sources/MixedInputManager/ManagerApp.swift")
        let managerAppSrc = try String(contentsOf: managerAppURL, encoding: .utf8)
        XCTAssertTrue(
            managerAppSrc.contains("sizingOptions = []") || managerAppSrc.contains("sizingOptions = [.minSize]"),
            "NSHostingController must bound window sizing so vertical ScrollView scrolls instead of expanding the window"
        )
    }

    // MARK: - Prop 19: ModelManagerStore Async On-Demand Scan & Refresh Deduplication Invariants
    // Guards against: synchronous main-thread directory scanning during ModelManagerStore initialization or --prewarm launch,
    // duplicate concurrent refreshes when switching to .models, and stale background scans overwriting newer install states.

    func testProp19_ModelManagerAsyncScanAndRefreshDeduplicationInvariants() throws {
        let managerDir = PropertyTestHelpers.repoRootURL().appendingPathComponent("macos/Sources/MixedInputManager")
        let modelViewSrc = try String(contentsOf: managerDir.appendingPathComponent("ModelManagerView.swift"), encoding: .utf8)
        let managerAppSrc = try String(contentsOf: managerDir.appendingPathComponent("ManagerApp.swift"), encoding: .utf8)
        let rootViewSrc = try String(contentsOf: managerDir.appendingPathComponent("ManagerRootView.swift"), encoding: .utf8)

        // 1. ModelManagerStore must not call NeuralModelInstaller.inspectInstalled() synchronously in stored property init.
        XCTAssertFalse(
            modelViewSrc.contains("= NeuralModelInstaller.inspectInstalled("),
            "ModelManagerStore.installedInfo must use an in-memory placeholder instead of synchronously scanning disk on @MainActor"
        )
        XCTAssertTrue(
            modelViewSrc.contains("var hasLoadedStatus: Bool = false"),
            "ModelManagerStore must track initial async status load state via hasLoadedStatus"
        )
        XCTAssertTrue(
            modelViewSrc.contains("!modelStore.hasLoadedStatus"),
            "ModelManagerView must render a loading state before the first async status scan completes"
        )

        // 2. refreshStatus must use structured concurrency with deduplication and generation guard (no raw DispatchQueue.global).
        XCTAssertFalse(
            modelViewSrc.contains("DispatchQueue.global("),
            "ModelManagerStore.refreshStatus must use structured concurrency (Task.detached) instead of raw DispatchQueue.global"
        )
        XCTAssertTrue(
            modelViewSrc.contains("func refreshStatus(force: Bool = false)"),
            "ModelManagerStore.refreshStatus must support force parameter for manual refreshes vs deduplicated automatic refreshes"
        )
        XCTAssertTrue(
            modelViewSrc.contains("refreshTask != nil"),
            "ModelManagerStore.refreshStatus must deduplicate when an in-flight refreshTask exists and force is false"
        )
        XCTAssertTrue(
            modelViewSrc.contains("Task.detached(priority: .userInitiated)"),
            "ModelManagerStore.refreshStatus must execute NeuralModelInstaller.inspectInstalled off the main actor"
        )
        XCTAssertTrue(
            modelViewSrc.contains("refreshGeneration"),
            "ModelManagerStore.refreshStatus must guard against stale out-of-order refresh writes with a monotonic generation counter"
        )
        if let completedRange = modelViewSrc.range(of: "case .completed(let info, _) = newStage") {
            let tail = String(modelViewSrc[completedRange.upperBound...].prefix(320))
            XCTAssertTrue(
                tail.contains("refreshTask?.cancel()") && tail.contains("refreshGeneration") && tail.contains("hasLoadedStatus = true"),
                "Download completion must cancel in-flight refreshTask, advance refreshGeneration, and mark hasLoadedStatus = true"
            )
        } else {
            XCTFail("ModelManagerStore.startDownload must handle .completed stage")
        }

        // 3. ManagerAppDelegate must lazily initialize modelStore after --prewarm early return.
        XCTAssertTrue(
            managerAppSrc.contains("private lazy var modelStore = ModelManagerStore()"),
            "ManagerAppDelegate must lazily initialize modelStore so --prewarm does not construct it"
        )
        XCTAssertFalse(
            managerAppSrc.contains("private let modelStore = ModelManagerStore()"),
            "ManagerAppDelegate must not eagerly construct ModelManagerStore"
        )
        if let launchRange = managerAppSrc.range(of: "func applicationDidFinishLaunching(") {
            let launchBody = managerAppSrc[launchRange.lowerBound...]
            let prewarmRange = launchBody.range(of: "if Self.isPrewarmLaunch")
            let firstModelStoreAccess = launchBody.range(of: "modelStore")
            XCTAssertNotNil(prewarmRange, "applicationDidFinishLaunching must check Self.isPrewarmLaunch")
            XCTAssertNotNil(firstModelStoreAccess, "applicationDidFinishLaunching must access modelStore on normal launch")
            if let prewarmRange, let firstModelStoreAccess {
                XCTAssertLessThan(
                    prewarmRange.lowerBound,
                    firstModelStoreAccess.lowerBound,
                    "--prewarm early return must execute before the first access to lazy modelStore"
                )
            }
        } else {
            XCTFail("ManagerAppDelegate must implement applicationDidFinishLaunching")
        }

        // 4. Manual refresh button in ManagerRootView must force a new scan.
        XCTAssertTrue(
            rootViewSrc.contains("modelStore.refreshStatus(force: true)"),
            "Toolbar refresh button (Cmd+R) must call modelStore.refreshStatus(force: true)"
        )
    }

    // MARK: - Prop 20: IMKit Menu Bar Toggle Selector Isolation Invariants
    // Guards against: IMKit cross-process menu dispatch passing an NSDictionary (not NSMenuItem)
    // and stripping non-serializable Swift KeyPaths stored in `NSMenuItem.representedObject`.

    func testProp20_IMKitMenuBarToggleSelectorsDoNotRelyOnRepresentedObject() throws {
        let controllerURL = PropertyTestHelpers.repoRootURL()
            .appendingPathComponent("macos/Sources/MixedInputApp/MixedInputController.swift")
        let src = try String(contentsOf: controllerURL, encoding: .utf8)

        XCTAssertFalse(
            src.contains("representedObject"),
            "IMKInputController.menu() items must not rely on representedObject across IMKit menu IPC"
        )
        XCTAssertFalse(
            src.contains("@objc private func toggleSetting(_ sender: NSMenuItem)"),
            "IMKInputController menu actions receive NSDictionary/Any? from IMKit, not NSMenuItem"
        )
        for selector in [
            "togglePanguSpacing(_ sender: Any?)",
            "toggleContextPunctuation(_ sender: Any?)",
            "toggleFuzzyTyping(_ sender: Any?)",
            "toggleEmojiSuggestions(_ sender: Any?)",
            "toggleFrictionLogging(_ sender: Any?)",
        ] {
            XCTAssertTrue(
                src.contains("@objc private func \(selector)"),
                "MixedInputController must expose dedicated @objc selector `\(selector)` for IMKit menu dispatch"
            )
        }
    }
}

import Foundation
import XCTest
@testable import MixedCore

final class WorkspaceOverlayGuardTests: XCTestCase {
    func testSetWorkspaceSafeOverlayEqualityGuardPreservesVersionAndSnapshot() {
        let store = LexiconStore()
        store.loadHotwords([
            UserHotword(canonical: "NewTool", aliases: ["newtool"], weight: 210),
        ])
        store.addEnglishEntry(key: "fastapi", canonical: "FastAPI", weight: 5_000, isProperNoun: true)

        let versionBefore = store.mutationVersion
        let snapBefore = store.englishOverlaySnapshot()

        // Empty-to-empty update must be a no-op
        XCTAssertFalse(store.setWorkspaceSafeOverlay([:]))
        XCTAssertEqual(store.mutationVersion, versionBefore)
        XCTAssertEqual(store.englishOverlaySnapshot().version, snapBefore.version)
        XCTAssertTrue(store.englishOverlaySnapshot() === snapBefore)

        // Initial non-empty overlay must bump versions and update snapshot
        let initialTokens = [
            "mycustomsymbol": "MyCustomSymbol",
            "newtool": "NewTool",
            "fastapi": "FastAPI",
        ]
        XCTAssertTrue(store.setWorkspaceSafeOverlay(initialTokens))
        let versionAfterInitial = store.mutationVersion
        let snapAfterInitial = store.englishOverlaySnapshot()
        XCTAssertEqual(versionAfterInitial, versionBefore + 1)
        XCTAssertEqual(snapAfterInitial.version, snapBefore.version + 1)
        XCTAssertEqual(store.lookupEnglish(key: "mycustomsymbol", limit: 1).first?.text, "MyCustomSymbol")
        XCTAssertEqual(store.lookupEnglish(key: "newtool", limit: 1).first?.text, "NewTool")
        XCTAssertEqual(store.lookupEnglish(key: "fastapi", limit: 1).first?.text, "FastAPI")

        // Identical tokens must be a complete no-op
        XCTAssertFalse(store.setWorkspaceSafeOverlay(initialTokens))
        XCTAssertEqual(store.mutationVersion, versionAfterInitial)
        XCTAssertEqual(store.englishOverlaySnapshot().version, snapAfterInitial.version)
        XCTAssertTrue(store.englishOverlaySnapshot() === snapAfterInitial)

        // Equivalent canonical forms (lowercase resolved via hotwordMemory & enMemory) must also be a no-op
        let equivalentLowercaseTokens = [
            "mycustomsymbol": "MyCustomSymbol",
            "newtool": "newtool",
            "fastapi": "fastapi",
        ]
        XCTAssertFalse(store.setWorkspaceSafeOverlay(equivalentLowercaseTokens))
        XCTAssertEqual(store.mutationVersion, versionAfterInitial)
        XCTAssertEqual(store.englishOverlaySnapshot().version, snapAfterInitial.version)
        XCTAssertTrue(store.englishOverlaySnapshot() === snapAfterInitial)

        // Adding a new token must bump versions and expose the new entry in both lookupEnglish and overlay snapshot
        var addedTokens = initialTokens
        addedTokens["secondsymbol"] = "SecondSymbol"
        XCTAssertTrue(store.setWorkspaceSafeOverlay(addedTokens))
        let versionAfterAdd = store.mutationVersion
        let snapAfterAdd = store.englishOverlaySnapshot()
        XCTAssertEqual(versionAfterAdd, versionAfterInitial + 1)
        XCTAssertEqual(snapAfterAdd.version, snapAfterInitial.version + 1)
        XCTAssertEqual(store.lookupEnglish(key: "secondsymbol", limit: 1).first?.text, "SecondSymbol")
        var keyStr = "secondsymbol"
        let exactFromSnap = keyStr.withUTF8 { buf in
            snapAfterAdd.lookupExact(lowerBytes: buf, start: 0, end: buf.count)
        }
        XCTAssertEqual(exactFromSnap.first?.text, "SecondSymbol")

        // Removing a token must bump versions and remove it from overlay
        XCTAssertTrue(store.setWorkspaceSafeOverlay(initialTokens))
        XCTAssertEqual(store.mutationVersion, versionAfterAdd + 1)
        XCTAssertEqual(store.englishOverlaySnapshot().version, snapAfterAdd.version + 1)
        XCTAssertTrue(store.lookupEnglish(key: "secondsymbol", limit: 3).isEmpty)
    }

    func testSetWorkspaceSafeOverlayConcurrentMutationDoesNotOverwriteNewerSnapshot() {
        let store = LexiconStore()
        store.loadHotwords((0..<100).map { i in
            UserHotword(canonical: "Hotword\(i)", aliases: ["hw\(i)"], weight: 180)
        })

        let group = DispatchGroup()
        let q1 = DispatchQueue(label: "test.overlay.writer1", qos: .userInitiated)
        let q2 = DispatchQueue(label: "test.overlay.writer2", qos: .userInitiated)
        let q3 = DispatchQueue(label: "test.overlay.reader", qos: .userInitiated)

        group.enter()
        q1.async {
            for round in 0..<40 {
                var tokens: [String: String] = [:]
                for i in 0..<30 {
                    tokens["sym\(round)_\(i)"] = "Sym\(round)_\(i)"
                }
                store.setWorkspaceSafeOverlay(tokens)
            }
            group.leave()
        }

        group.enter()
        q2.async {
            for round in 0..<20 {
                store.loadHotwords([
                    UserHotword(canonical: "DynamicHotword\(round)", aliases: ["dhw\(round)"], weight: 200),
                ])
            }
            group.leave()
        }

        group.enter()
        q3.async {
            var lastVersion: UInt64 = 0
            for _ in 0..<200 {
                let snap = store.englishOverlaySnapshot()
                XCTAssertGreaterThanOrEqual(snap.version, lastVersion)
                lastVersion = snap.version
            }
            group.leave()
        }

        XCTAssertEqual(group.wait(timeout: .now() + 10.0), .success)

        // Final deterministic write must be visible in the latest snapshot
        XCTAssertTrue(store.setWorkspaceSafeOverlay(["finalsymbol": "FinalSymbol"]))
        var key = "finalsymbol"
        let snap = store.englishOverlaySnapshot()
        let found = key.withUTF8 { buf in
            snap.lookupExact(lowerBytes: buf, start: 0, end: buf.count)
        }
        XCTAssertEqual(found.first?.text, "FinalSymbol")
    }

    func testWorkspaceHotwordServiceEarliestExpiryFastPathAndAccuratePruning() throws {
        let scheme = try loadXiaoheScheme()
        let service = WorkspaceHotwordService(
            scheme: scheme,
            config: .init(ttlSeconds: 60, externalSymbolsURL: nil)
        )
        let t0 = Date(timeIntervalSince1970: 1_000)

        // Empty service returns .empty immediately
        XCTAssertEqual(service.currentSnapshot(now: t0), .empty)

        // Ingest safe token at t0 (expires at t0 + 60) and colliding token at t0 + 10 (expires at t0 + 70)
        _ = service.ingestIdentifiers(["MixedInputDecoder"], now: t0)
        _ = service.ingestIdentifiers(["ui"], now: t0.addingTimeInterval(10))

        // Just before earliestExpiry (t0 + 60): both remain active
        let beforeFirstExpiry = service.currentSnapshot(now: t0.addingTimeInterval(59.999))
        XCTAssertEqual(beforeFirstExpiry.safeTokens["mixedinputdecoder"], "MixedInputDecoder")
        XCTAssertTrue(beforeFirstExpiry.collidingTokens.contains("ui"))

        // Exactly at earliestExpiry (t0 + 60): first token expires, second stays
        let atFirstExpiry = service.currentSnapshot(now: t0.addingTimeInterval(60.0))
        XCTAssertNil(atFirstExpiry.safeTokens["mixedinputdecoder"])
        XCTAssertTrue(atFirstExpiry.collidingTokens.contains("ui"))

        // Just before second expiry (t0 + 70): second still stays
        let beforeSecondExpiry = service.currentSnapshot(now: t0.addingTimeInterval(69.999))
        XCTAssertTrue(beforeSecondExpiry.collidingTokens.contains("ui"))

        // Exactly at second expiry (t0 + 70): snapshot becomes empty
        let atSecondExpiry = service.currentSnapshot(now: t0.addingTimeInterval(70.0))
        XCTAssertEqual(atSecondExpiry, .empty)
    }

    func testWorkspaceHotwordServiceIgnoredTokensSkipRebuildAndStillPruneExpired() throws {
        let scheme = try loadXiaoheScheme()
        let service = WorkspaceHotwordService(
            scheme: scheme,
            config: .init(ttlSeconds: 60, externalSymbolsURL: nil)
        )
        let t0 = Date(timeIntervalSince1970: 2_000)

        let seeded = service.ingestIdentifiers(["MixedInputDecoder"], now: t0)
        XCTAssertEqual(seeded.safeTokens["mixedinputdecoder"], "MixedInputDecoder")

        // Ingesting only ignored tokens (1-char, secrets, non-ASCII) before expiry leaves snapshot intact
        let afterIgnored = service.ingestIdentifiers(["a", "sk-1234567890abcdef", "中文"], now: t0.addingTimeInterval(10))
        XCTAssertEqual(afterIgnored, seeded)

        // Ingesting only ignored tokens at/after expiry must still prune expired tokens
        let afterExpiry = service.ingestIdentifiers(["a", "sk-1234567890abcdef"], now: t0.addingTimeInterval(60))
        XCTAssertEqual(afterExpiry, .empty)
    }

    func testWorkspaceHotwordServiceCapEvictionAndTTLRefreshUpdateEarliestExpiry() throws {
        let scheme = try loadXiaoheScheme()
        let service = WorkspaceHotwordService(
            scheme: scheme,
            config: .init(ttlSeconds: 60, maxSafeCount: 2, maxCollidingCount: 2, externalSymbolsURL: nil)
        )
        let t0 = Date(timeIntervalSince1970: 3_000)

        // Exceed maxSafeCount = 2 -> AlphaToken (oldest) is evicted; earliestExpiry becomes BetaToken's expiry (t0 + 65)
        _ = service.ingestIdentifiers(["AlphaToken"], now: t0)
        _ = service.ingestIdentifiers(["BetaToken"], now: t0.addingTimeInterval(5))
        let capped = service.ingestIdentifiers(["GammaToken"], now: t0.addingTimeInterval(10))
        XCTAssertEqual(capped.safeTokens.count, 2)
        XCTAssertNil(capped.safeTokens["alphatoken"])
        XCTAssertEqual(capped.safeTokens["betatoken"], "BetaToken")
        XCTAssertEqual(capped.safeTokens["gammatoken"], "GammaToken")

        // Refresh BetaToken at t0 + 30 -> its expiry moves to t0 + 90, so earliestExpiry becomes GammaToken's expiry (t0 + 70)
        _ = service.ingestIdentifiers(["betatoken"], now: t0.addingTimeInterval(30))
        let at66 = service.currentSnapshot(now: t0.addingTimeInterval(66))
        XCTAssertEqual(at66.safeTokens["betatoken"], "BetaToken") // canonical casing preserved & TTL refreshed
        XCTAssertEqual(at66.safeTokens["gammatoken"], "GammaToken")

        // At t0 + 70, GammaToken expires while refreshed BetaToken remains
        let at70 = service.currentSnapshot(now: t0.addingTimeInterval(70))
        XCTAssertEqual(at70.safeTokens["betatoken"], "BetaToken")
        XCTAssertNil(at70.safeTokens["gammatoken"])
    }

    func testWorkspaceSnapshotApplierSkipsUnchangedOverlayAndCacheInvalidation() throws {
        let scheme = try loadXiaoheScheme()
        let service = WorkspaceHotwordService(
            scheme: scheme,
            config: .init(ttlSeconds: 60, externalSymbolsURL: nil)
        )
        let lexicon = LexiconStore()
        var applier = WorkspaceSnapshotApplier()
        var invalidationCount = 0
        let t0 = Date(timeIntervalSince1970: 4_000)

        // Initial empty snapshot -> no overlay update, no cache invalidation
        let r0 = applier.apply(service.currentSnapshot(now: t0), to: lexicon) {
            invalidationCount += 1
        }
        XCTAssertFalse(r0.overlayUpdated)
        XCTAssertFalse(r0.cacheInvalidated)
        XCTAssertEqual(lexicon.mutationVersion, 0)
        XCTAssertEqual(invalidationCount, 0)

        // First safe identifier commit -> updates overlay and invalidates cache
        let snap1 = service.ingestText("修复 MixedInputDecoder", now: t0)
        let r1 = applier.apply(snap1, to: lexicon) {
            invalidationCount += 1
        }
        XCTAssertTrue(r1.overlayUpdated)
        XCTAssertTrue(r1.cacheInvalidated)
        XCTAssertEqual(lexicon.mutationVersion, 1)
        XCTAssertEqual(invalidationCount, 1)

        // Pure Chinese commit -> unchanged snapshot -> skips overlay update and cache invalidation
        let snap2 = service.ingestText("今天天气很好适合写代码", now: t0.addingTimeInterval(1))
        let r2 = applier.apply(snap2, to: lexicon) {
            invalidationCount += 1
        }
        XCTAssertFalse(r2.overlayUpdated)
        XCTAssertFalse(r2.cacheInvalidated)
        XCTAssertEqual(lexicon.mutationVersion, 1)
        XCTAssertEqual(invalidationCount, 1)

        // Window switch with unchanged snapshot -> skips overlay update and cache invalidation
        let snap3 = service.currentSnapshot(now: t0.addingTimeInterval(2))
        let r3 = applier.apply(snap3, to: lexicon) {
            invalidationCount += 1
        }
        XCTAssertFalse(r3.overlayUpdated)
        XCTAssertFalse(r3.cacheInvalidated)
        XCTAssertEqual(lexicon.mutationVersion, 1)
        XCTAssertEqual(invalidationCount, 1)

        // Colliding-only change -> safeTokens unchanged so skips overlay update, but invalidates cache because snap changed
        let snap4 = service.ingestText("ui", now: t0.addingTimeInterval(3))
        let r4 = applier.apply(snap4, to: lexicon) {
            invalidationCount += 1
        }
        XCTAssertFalse(r4.overlayUpdated)
        XCTAssertTrue(r4.cacheInvalidated)
        XCTAssertEqual(lexicon.mutationVersion, 1)
        XCTAssertEqual(invalidationCount, 2)

        // Expiry of MixedInputDecoder -> safeTokens changed -> updates overlay and invalidates cache
        let snap5 = service.currentSnapshot(now: t0.addingTimeInterval(61))
        let r5 = applier.apply(snap5, to: lexicon) {
            invalidationCount += 1
        }
        XCTAssertTrue(r5.overlayUpdated)
        XCTAssertTrue(r5.cacheInvalidated)
        XCTAssertEqual(lexicon.mutationVersion, 2)
        XCTAssertEqual(invalidationCount, 3)
    }

    // MARK: - Performance Benchmarks

    func testBenchmarkNoOpSetWorkspaceSafeOverlay() {
        let store = LexiconStore()
        let hotwords = (0..<200).map { i in
            UserHotword(canonical: "HotwordSymbol\(i)", aliases: ["hw\(i)", "hotword\(i)"], weight: 180)
        }
        store.loadHotwords(hotwords)

        var tokens: [String: String] = [:]
        tokens.reserveCapacity(100)
        for i in 0..<100 {
            tokens["workspacesymbol\(i)"] = "WorkspaceSymbol\(i)"
        }
        XCTAssertTrue(store.setWorkspaceSafeOverlay(tokens))
        let baselineVersion = store.mutationVersion

        measure {
            for _ in 0..<1_000 {
                store.setWorkspaceSafeOverlay(tokens)
            }
        }
        XCTAssertEqual(store.mutationVersion, baselineVersion)
    }

    func testBenchmarkUnexpiredCurrentSnapshot() throws {
        let scheme = try loadXiaoheScheme()
        let service = WorkspaceHotwordService(
            scheme: scheme,
            config: .init(ttlSeconds: 600, maxSafeCount: 512, maxCollidingCount: 256, externalSymbolsURL: nil)
        )
        let t0 = Date(timeIntervalSince1970: 10_000)

        var safeInputs: [String] = []
        safeInputs.reserveCapacity(512)
        for i in 0..<512 {
            safeInputs.append("WorkspaceToken\(i)")
        }
        var collidingInputs: [String] = []
        collidingInputs.reserveCapacity(256)
        let letters = Array("abcdefghijklmnopqrstuvwxyz")
        outer: for a in letters {
            for b in letters {
                let tok = "\(a)\(b)"
                if WorkspaceIdentifierClassifier.classify(tok, scheme: scheme) == .colliding {
                    collidingInputs.append(tok)
                    if collidingInputs.count == 256 { break outer }
                }
            }
        }
        let snap = service.ingestIdentifiers(safeInputs + collidingInputs, now: t0)
        XCTAssertEqual(snap.safeTokens.count, 512)
        XCTAssertEqual(snap.collidingTokens.count, 256)

        let readTime = t0.addingTimeInterval(30)
        measure {
            var total = 0
            for _ in 0..<10_000 {
                total &+= service.currentSnapshot(now: readTime).safeTokens.count
            }
            XCTAssertEqual(total, 512 * 10_000)
        }
    }
}

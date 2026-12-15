import Foundation
@testable import MixedCore

enum PropertyTestHelpers {
    static func repoRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // MixedCoreTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // macos
            .deletingLastPathComponent() // repo root
    }

    static func loadXiaoheScheme() throws -> ShuangpinScheme {
        try ShuangpinScheme.load(from: repoRootURL().appendingPathComponent("config/shuangpin/xiaohe.json"))
    }

    static func loadSwiftSources(inRelativeDir relativeDir: String) throws -> String {
        let dirURL = repoRootURL().appendingPathComponent(relativeDir)
        let swiftFiles = try FileManager.default
            .contentsOfDirectory(at: dirURL, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "swift" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        return try swiftFiles
            .map { try String(contentsOf: $0, encoding: .utf8) }
            .joined(separator: "\n")
    }
}

/// Process-wide shared fixture for live CoreML `NeuralEngine` / `NeuralRescorer` tests.
/// Loads the canonical production models ONCE per test run and exposes cheap `.rebinding(...)`
/// instances with isolated `LexiconStore` and `UserMemory`, eliminating repeated CoreML cold loads
/// and preventing random-UUID temporary paths from leaking gigabytes of E5 bundle caches.
final class LiveNeuralTestFixtures: @unchecked Sendable {
    static let shared = LiveNeuralTestFixtures()

    let mmapLexicon: MmapLexicon?
    let scheme: ShuangpinScheme?
    let baseEngine: NeuralEngine?
    let phoneticMap: [Character: Set<String>]

    var rescorer: NeuralRescorer? {
        baseEngine?.rescorer
    }

    private init() {
        let appSupport = SettingsStore.appSupportDirectory
        let lexURL = appSupport.appendingPathComponent("lexicon.bin")
        let modelsDir = appSupport.appendingPathComponent("models/neural", isDirectory: true)
        guard FileManager.default.fileExists(atPath: lexURL.path),
              FileManager.default.fileExists(atPath: modelsDir.appendingPathComponent("decoder.mlmodelc").path),
              let mmap = MmapLexicon(url: lexURL),
              let scheme = try? PropertyTestHelpers.loadXiaoheScheme() else {
            self.mmapLexicon = nil
            self.scheme = nil
            self.baseEngine = nil
            self.phoneticMap = [:]
            return
        }
        let pMap = mmap.buildSingleCharPhoneticMap()
        let lex = LexiconStore()
        lex.setPhoneticMap(pMap)
        let mem = UserMemory()
        let fallback = LexiconEngine(scheme: scheme, lexicon: lex, mmapLexicon: mmap, userMemory: mem)
        self.mmapLexicon = mmap
        self.scheme = scheme
        self.phoneticMap = pMap
        self.baseEngine = NeuralEngine(
            modelDirectory: modelsDir,
            fallback: fallback,
            userMemory: mem,
            enableSubEditBeam: true,
            strictAssets: true
        )
    }

    func makeEngine(
        hotwords: [UserHotword] = [],
        enableFuzzyTyping: Bool = true,
        enableSubEditBeam: Bool = true
    ) -> NeuralEngine? {
        guard let base = baseEngine, let mmap = mmapLexicon, let scheme = scheme else {
            return nil
        }
        let lex = LexiconStore()
        lex.setPhoneticMap(phoneticMap)
        if !hotwords.isEmpty {
            lex.loadHotwords(hotwords)
        }
        let mem = UserMemory()
        let fallback = LexiconEngine(
            scheme: scheme,
            lexicon: lex,
            mmapLexicon: mmap,
            userMemory: mem,
            enableFuzzyTyping: enableFuzzyTyping
        )
        return base.rebinding(
            fallback: fallback,
            userMemory: mem,
            enableSubEditBeam: enableSubEditBeam
        )
    }
}

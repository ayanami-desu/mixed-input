import Foundation

/// Snapshot entry for user-context margin memory inspection in the UI/menu or diagnostics.
public struct AdaptiveMemorySnapshotEntry: Sendable, Equatable {
    public let appScope: String
    public let prevToken: String
    public let rawCode: String
    public let text: String
    public let margin: Double
    public let count: Int
    public let lastUsedTs: Int64

    public init(
        appScope: String,
        prevToken: String,
        rawCode: String,
        text: String,
        margin: Double,
        count: Int,
        lastUsedTs: Int64
    ) {
        self.appScope = appScope
        self.prevToken = prevToken
        self.rawCode = rawCode
        self.text = text
        self.margin = margin
        self.count = count
        self.lastUsedTs = lastUsedTs
    }
}

/// Legacy compatibility shim over unified `UserMemory` (`user_context_margin` + sliding topic cache).
public final class AdaptiveUserMemory: @unchecked Sendable {
    public typealias Config = UserMemory.Config

    public static let globalScope = UserMemory.globalScope

    public let backing: UserMemory
    public var config: Config { backing.config }

    public var nowProvider: @Sendable () -> Date {
        get { backing.nowProvider }
        set { backing.nowProvider = newValue }
    }

    public init(
        sqliteURL: URL? = nil,
        config: Config = Config(),
        nowProvider: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.backing = UserMemory(sqliteURL: sqliteURL, config: config, nowProvider: nowProvider)
    }

    public static func scopeKey(for appPrior: AppLanguagePrior) -> String {
        UserMemory.scopeKey(for: appPrior)
    }

    public static func extractPrevToken(from precedingText: String) -> String {
        UserMemory.extractPrevToken(from: precedingText)
    }

    public func observeTopicText(_ text: String, now: Date? = nil) {
        backing.observeTopicText(text, now: now)
    }

    public func cacheBonus(
        forCandidateText text: String,
        segments: [DecodedSegment] = [],
        now: Date? = nil
    ) -> Double {
        backing.snapshot().cacheBonus(forCandidateText: text, segments: segments, now: now)
    }

    public func topicTokenCount(now: Date? = nil) -> Int {
        backing.topicTokenCount(now: now)
    }

    public var hasUserMargins: Bool { backing.hasUserMargins }

    public func marginRawCodesSnapshot() -> Set<String> { backing.marginRawCodesSnapshot() }

    public func recordSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String] = [],
        precedingText: String = "",
        appPrior: AppLanguagePrior = .balanced,
        now: Date? = nil
    ) {
        backing.recordMarginAndTopicFeedback(
            rawCode: rawCode,
            chosenText: chosenText,
            skippedTopTexts: skippedTopTexts,
            precedingText: precedingText,
            appPrior: appPrior,
            now: now
        )
    }

    public func revertSelectionFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String] = [],
        precedingText: String = "",
        appPrior: AppLanguagePrior = .balanced
    ) {
        backing.revertMarginAndTopicFeedback(
            rawCode: rawCode,
            chosenText: chosenText,
            skippedTopTexts: skippedTopTexts,
            precedingText: precedingText,
            appPrior: appPrior
        )
    }

    public func forget(rawCode: String, text: String, appPrior: AppLanguagePrior? = nil) {
        backing.forgetMarginsOnly(rawCode: rawCode, text: text, appPrior: appPrior)
    }

    public func clearAll() {
        backing.clearAll()
    }

    public func contextMarginBonus(
        rawCode: String,
        text: String,
        precedingText: String = "",
        appPrior: AppLanguagePrior = .balanced,
        now: Date? = nil,
        bigramOnly: Bool = false
    ) -> Double {
        backing.snapshot().contextMarginBonus(
            rawCode: rawCode,
            text: text,
            precedingText: precedingText,
            appPrior: appPrior,
            now: now,
            bigramOnly: bigramOnly
        )
    }

    public func snapshotEntries() -> [AdaptiveMemorySnapshotEntry] {
        backing.snapshotMarginEntries().map {
            AdaptiveMemorySnapshotEntry(
                appScope: $0.appScope,
                prevToken: $0.prevToken,
                rawCode: $0.rawCode,
                text: $0.text,
                margin: $0.margin,
                count: $0.count,
                lastUsedTs: $0.lastUsedTs
            )
        }
    }

    public func reloadFromDB() {
        backing.reloadFromDB()
    }
}

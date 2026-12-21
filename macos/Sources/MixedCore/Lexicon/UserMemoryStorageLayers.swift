import Foundation

public struct SelectionFeedbackItem: Sendable, Equatable {
    public let rawCode: String
    public let chosenText: String
    public let skippedTopTexts: [String]
    public let precedingText: String
    public let appPrior: AppLanguagePrior

    public init(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String] = [],
        precedingText: String = "",
        appPrior: AppLanguagePrior = .balanced
    ) {
        self.rawCode = rawCode
        self.chosenText = chosenText
        self.skippedTopTexts = skippedTopTexts
        self.precedingText = precedingText
        self.appPrior = appPrior
    }
}

// MARK: - Layered Base + Bounded Delta Storage

internal enum UserMemoryDeltaEntry<Value: Sendable>: Sendable {
    case value(Value)
    case tombstone
}

/// Immutable, reference-shared historical base tables. Never mutated after construction,
/// so sharing across `UserMemorySnapshot` instances is a single ARC retain with zero CoW copies.
internal final class UserMemoryBaseLayer: @unchecked Sendable {
    let userFreqByCode: [String: [String: UserFreqRecord]]
    let userPhrasesByCode: [String: [LexiconEntry]]
    let userPhraseCodesByPrefix: [String: [String]]
    let marginsByCode: [String: [UserMemorySnapshot.MarginKey: UserMemorySnapshot.MarginRecord]]
    let forgottenTimestamps: [UserMemorySnapshot.ForgottenKey: Int64]

    init(
        userFreqByCode: [String: [String: UserFreqRecord]] = [:],
        userPhrasesByCode: [String: [LexiconEntry]] = [:],
        userPhraseCodesByPrefix: [String: [String]]? = nil,
        marginsByCode: [String: [UserMemorySnapshot.MarginKey: UserMemorySnapshot.MarginRecord]] = [:],
        forgottenTimestamps: [UserMemorySnapshot.ForgottenKey: Int64] = [:]
    ) {
        self.userFreqByCode = userFreqByCode
        self.userPhrasesByCode = userPhrasesByCode
        self.userPhraseCodesByPrefix = userPhraseCodesByPrefix
            ?? UserMemorySnapshot.buildUserPhraseCodesByPrefix(from: userPhrasesByCode)
        self.marginsByCode = marginsByCode
        self.forgottenTimestamps = forgottenTimestamps
    }
}

/// Small bounded overlay capturing recent mutations and explicit tombstones on top of `UserMemoryBaseLayer`.
/// Compacted into a fresh `UserMemoryBaseLayer` once `dirtyKeyCount` crosses the compaction threshold.
internal struct UserMemoryDeltaLayer: Sendable {
    var freqByCode: [String: UserMemoryDeltaEntry<[String: UserFreqRecord]>] = [:]
    var phrasesByCode: [String: UserMemoryDeltaEntry<[LexiconEntry]>] = [:]
    var phraseCodesByPrefix: [String: [String]] = [:]
    var marginsByCode: [String: UserMemoryDeltaEntry<[UserMemorySnapshot.MarginKey: UserMemorySnapshot.MarginRecord]>] = [:]
    var forgotten: [UserMemorySnapshot.ForgottenKey: UserMemoryDeltaEntry<Int64>] = [:]

    var dirtyKeyCount: Int {
        freqByCode.count + phrasesByCode.count + marginsByCode.count + forgotten.count
    }

    var isEmpty: Bool {
        freqByCode.isEmpty && phrasesByCode.isEmpty && marginsByCode.isEmpty && forgotten.isEmpty
    }
}

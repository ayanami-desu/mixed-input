import Foundation

/// Input signals used to estimate whether the user's current keystroke span intends English
/// or mixed Chinese-English output: `P(EN | keys, context, app, history, lexicon)`.
public struct LanguageIntentInputs: Sendable, Equatable {
    public let rawCode: String
    public let precedingText: String
    public let appPrior: AppLanguagePrior
    public let hasExactLexiconEn: Bool
    public let hasExactLexiconCn: Bool
    public let hasUserEnMemory: Bool
    public let hasActiveEnTopic: Bool
    public let hasWorkspaceEnMatch: Bool
    /// Stage-1 neural margin `bestEnDecoder - bestCnDecoder`, or `nil` if Stage-1 had no English hypothesis.
    public let stage1EnMargin: Double?

    public init(
        rawCode: String,
        precedingText: String,
        appPrior: AppLanguagePrior,
        hasExactLexiconEn: Bool,
        hasExactLexiconCn: Bool,
        hasUserEnMemory: Bool,
        hasActiveEnTopic: Bool,
        hasWorkspaceEnMatch: Bool,
        stage1EnMargin: Double?
    ) {
        self.rawCode = rawCode
        self.precedingText = precedingText
        self.appPrior = appPrior
        self.hasExactLexiconEn = hasExactLexiconEn
        self.hasExactLexiconCn = hasExactLexiconCn
        self.hasUserEnMemory = hasUserEnMemory
        self.hasActiveEnTopic = hasActiveEnTopic
        self.hasWorkspaceEnMatch = hasWorkspaceEnMatch
        self.stage1EnMargin = stage1EnMargin
    }
}

/// Observable output of `LanguageIntentClassifier`.
public struct LanguageIntentEstimate: Sendable, Equatable {
    /// Unbounded log-odds favoring English / mixed-English intent.
    public let englishLogit: Double
    /// Calibrated probability `P(EN | keys, context, app, history, lexicon)` in `[0, 1]`.
    public let englishProbability: Double
    /// Whether `CandidateMerger` should reserve a Stage-2 rescorer slot for the strongest clean
    /// English/mixed hypothesis when the Stage-1 head is purely Chinese.
    public let shouldProtectEnRescorerSlot: Bool
    /// Whether `CandidateMerger` should reserve a Stage-2 rescorer slot for the strongest pure
    /// Chinese hypothesis when the Stage-1 head lacks it.
    public let shouldProtectCnRescorerSlot: Bool

    public init(
        englishLogit: Double,
        englishProbability: Double,
        shouldProtectEnRescorerSlot: Bool,
        shouldProtectCnRescorerSlot: Bool
    ) {
        self.englishLogit = englishLogit
        self.englishProbability = englishProbability
        self.shouldProtectEnRescorerSlot = shouldProtectEnRescorerSlot
        self.shouldProtectCnRescorerSlot = shouldProtectCnRescorerSlot
    }
}

/// Lightweight, deterministic language-intent classifier estimating
/// `P(EN | keys, context, app, history, lexicon)` for merge-budget allocation and observable
/// ranking diagnostics without introducing extra neural latency.
public enum LanguageIntentClassifier {
    public static func estimate(_ input: LanguageIntentInputs) -> LanguageIntentEstimate {
        var logit = -0.35

        // 1. Explicit uppercase Shift signal in raw keystrokes strongly indicates English / acronym intent.
        let hasExplicitShift = input.rawCode.contains(where: { $0.isASCII && $0.isUppercase })
        if hasExplicitShift {
            logit += 2.2
        }

        // 2. Preceding context language cues.
        if let lastChar = input.precedingText.last {
            if lastChar.isASCII && (lastChar.isLetter || lastChar.isNumber || lastChar == "_" || lastChar == "." || lastChar == "/" || lastChar == "-") {
                logit += 1.45
            } else if lastChar == " " {
                let trimmed = input.precedingText.trimmingCharacters(in: .whitespaces)
                if let prevNonSpace = trimmed.last, prevNonSpace.isASCII && (prevNonSpace.isLetter || prevNonSpace.isNumber) {
                    logit += 1.15
                } else {
                    logit += 0.25
                }
            } else if MixedTextFormatter.isCJK(lastChar) {
                logit -= 0.45
            }
        }

        // 3. App language prior.
        switch input.appPrior {
        case .englishHeavy:
            logit += 0.95
        case .balanced:
            break
        case .chineseHeavy:
            logit -= 1.05
        }

        // 4. Lexical competition (exact English vs exact Chinese readings).
        if input.hasExactLexiconEn {
            logit += 0.85
        }
        if input.hasExactLexiconCn {
            logit -= 0.55
        }

        // 5. Personalization & workspace signals.
        if input.hasUserEnMemory {
            logit += 1.65
        }
        if input.hasActiveEnTopic {
            logit += 0.90
        }
        if input.hasWorkspaceEnMatch {
            logit += 1.05
        }

        // 6. Stage-1 neural margin evidence (clamped to avoid saturating the prior).
        if let margin = input.stage1EnMargin, margin > -1e8 {
            let clamped = max(-6.0, min(6.0, margin))
            logit += 0.35 * clamped
        } else {
            logit -= 0.60
        }

        let prob = 1.0 / (1.0 + exp(-max(-16.0, min(16.0, logit))))
        let protectEn = prob >= 0.22
            || hasExplicitShift
            || input.hasUserEnMemory
            || input.hasActiveEnTopic
            || input.hasWorkspaceEnMatch
            || (input.hasExactLexiconEn && input.rawCode.count <= 4)
        let protectCn = prob <= 0.85 || input.hasExactLexiconCn

        return LanguageIntentEstimate(
            englishLogit: logit,
            englishProbability: prob,
            shouldProtectEnRescorerSlot: protectEn,
            shouldProtectCnRescorerSlot: protectCn
        )
    }
}

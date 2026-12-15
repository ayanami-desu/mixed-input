import Foundation

/// Ranked candidate entry ready for deterministic 5-tier sorting.
struct RankedCandidateEntry {
    let cand: Candidate
    let tier: Int
    let finalScore: Double
    let forgotten: Bool
    let incompleteTail: Bool
    let origIdx: Int
}

/// Hard safety guards, Stage-2 high-confidence early-exit gate, 5-tier candidate hierarchy,
/// and 1-edit adjacent-key arbitration isolated from ranking score arithmetic.
enum SafetyPolicy {
    static let cnHijackPenalty: Double = -100.0
    static let forgottenPenalty: Double = -50.0
    static let editAutoMargin: Double = 7.5
    static let editSuggestMargin: Double = 1.5

    /// Returns true iff `rawCode` is a non-empty all-ASCII span containing at least one uppercase letter
    /// (`A`–`Z`) and zero lowercase letters (`a`–`z`) — e.g. `J`, `JI`, `JG`, `JIUI`, `API`, `P1`, `FOO_BAR`.
    static func isExplicitAllUppercaseAscii(_ rawCode: String) -> Bool {
        var hasUpperLetter = false
        for ch in rawCode {
            guard ch.isASCII else { return false }
            if ch.isLowercase { return false }
            if ch.isUppercase { hasUpperLetter = true }
        }
        return hasUpperLetter
    }

    /// Returns true iff `rawCode` contains a contiguous run of at least 2 uppercase ASCII letters
    /// (e.g. `JG`, `JIUI`, `woysJG`, `woysJIUI`, `ysSwiftUIxpjpmm`, `dnysAXUIElementhoquqmwf`).
    static func hasExplicitMultiUpperRun(_ rawCode: String) -> Bool {
        var run = 0
        for ch in rawCode {
            if ch.isASCII && ch.isUppercase {
                run += 1
                if run >= 2 { return true }
            } else {
                run = 0
            }
        }
        return false
    }

    /// Returns true iff an ASCII alphabetic candidate token `token` was explicitly Shift-typed by the user
    /// in `rawCode` — either:
    /// 1) `token == rawCode` and `token` contains an uppercase ASCII letter (e.g. `Hunyuan`, `JIUI`, `JG`), or
    /// 2) `token` contains at least 2 uppercase ASCII letters and appears verbatim in `rawCode` at non-uppercase
    ///    boundaries (so `JG` in `woysJG` and `JIUI` in `woysJIUI` match, while partial slices like `JIU`
    ///    inside `JIUI` do not).
    static func isExplicitShiftEnglishToken(_ token: String, in rawCode: String) -> Bool {
        guard !token.isEmpty, !rawCode.isEmpty else { return false }
        var upperCount = 0
        for ch in token where ch.isASCII && ch.isUppercase {
            upperCount += 1
        }
        guard upperCount > 0 else { return false }
        if token == rawCode {
            return true
        }
        guard upperCount >= 2 else { return false }
        var searchStart = rawCode.startIndex
        while searchStart < rawCode.endIndex,
              let range = rawCode.range(of: token, range: searchStart..<rawCode.endIndex) {
            let prevIsUpper: Bool = {
                guard range.lowerBound > rawCode.startIndex else { return false }
                let prev = rawCode[rawCode.index(before: range.lowerBound)]
                return prev.isASCII && prev.isUppercase
            }()
            let nextIsUpper: Bool = {
                guard range.upperBound < rawCode.endIndex else { return false }
                let next = rawCode[range.upperBound]
                return next.isASCII && next.isUppercase
            }()
            if !prevIsUpper && !nextIsUpper {
                return true
            }
            searchStart = rawCode.index(after: range.lowerBound)
        }
        return false
    }

    /// Exact set of valid 2-key lowercase Xiaohe Shuangpin codes (matching `config/shuangpin/xiaohe.json`),
    /// used to distinguish invalid-Shuangpin 2-letter English tokens (`db`, `ml`, `pr`, `qa`, `os`) from
    /// valid Shuangpin syllables (`ui`, `ts`, `go`, `ai`, `pm`, `ci`, `ux`) without requiring runtime I/O.
    private static let xiaoheValidTwoKeyPairs: Set<String> = {
        let initials: [String: String] = [
            "b": "b", "p": "p", "m": "m", "f": "f", "d": "d", "t": "t", "n": "n", "l": "l",
            "g": "g", "k": "k", "h": "h", "j": "j", "q": "q", "x": "x", "r": "r", "z": "z",
            "c": "c", "s": "s", "y": "y", "w": "w", "v": "zh", "i": "ch", "u": "sh",
        ]
        let finals: [String: [String]] = [
            "a": ["a"], "o": ["uo", "o"], "e": ["e"], "i": ["i"], "u": ["u"], "v": ["v", "ui"],
            "q": ["iu"], "w": ["ei"], "r": ["uan"], "t": ["ue", "ve"], "y": ["un"], "p": ["ie"],
            "s": ["ong", "iong"], "d": ["ai"], "f": ["en"], "g": ["eng"], "h": ["ang"], "j": ["an"],
            "k": ["ing", "uai"], "l": ["iang", "uang"], "z": ["ou"], "x": ["ia", "ua"], "c": ["ao"],
            "b": ["in"], "n": ["iao"], "m": ["ian"],
        ]
        let zeroInitials: [String: String] = [
            "aa": "a", "oo": "o", "ee": "e", "ai": "ai", "ei": "ei", "ao": "ao",
            "ou": "ou", "an": "an", "en": "en", "er": "er", "ah": "ang", "eg": "eng",
        ]
        let validSyllables: Set<String> = [
            "a", "ai", "an", "ang", "ao",
            "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi", "bian", "biao", "bie", "bin", "bing", "bo", "bu",
            "ca", "cai", "can", "cang", "cao", "ce", "cen", "ceng", "cha", "chai", "chan", "chang", "chao", "che", "chen", "cheng", "chi", "chong", "chou", "chu", "chua", "chuai", "chuan", "chuang", "chui", "chun", "chuo", "ci", "cong", "cou", "cu", "cuan", "cui", "cun", "cuo",
            "da", "dai", "dan", "dang", "dao", "de", "dei", "den", "deng", "di", "dia", "dian", "diao", "die", "ding", "diu", "dong", "dou", "du", "duan", "dui", "dun", "duo",
            "e", "ei", "en", "eng", "er",
            "fa", "fan", "fang", "fei", "fen", "feng", "fo", "fou", "fu",
            "ga", "gai", "gan", "gang", "gao", "ge", "gei", "gen", "geng", "gong", "gou", "gu", "gua", "guai", "guan", "guang", "gui", "gun", "guo",
            "ha", "hai", "han", "hang", "hao", "he", "hei", "hen", "heng", "hong", "hou", "hu", "hua", "huai", "huan", "huang", "hui", "hun", "huo",
            "ji", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiong", "jiu", "ju", "juan", "jue", "jun",
            "ka", "kai", "kan", "kang", "kao", "ke", "kei", "ken", "keng", "kong", "kou", "ku", "kua", "kuai", "kuan", "kuang", "kui", "kun", "kuo",
            "la", "lai", "lan", "lang", "lao", "le", "lei", "leng", "li", "lia", "lian", "liang", "liao", "lie", "lin", "ling", "liu", "long", "lou", "lu", "luan", "lun", "luo", "lv", "lve",
            "ma", "mai", "man", "mang", "mao", "me", "mei", "men", "meng", "mi", "mian", "miao", "mie", "min", "ming", "miu", "mo", "mou", "mu",
            "na", "nai", "nan", "nang", "nao", "ne", "nei", "nen", "neng", "ni", "nian", "niang", "niao", "nie", "nin", "ning", "niu", "nong", "nou", "nu", "nuan", "nun", "nuo", "nv", "nve",
            "o", "ou",
            "pa", "pai", "pan", "pang", "pao", "pei", "pen", "peng", "pi", "pian", "piao", "pie", "pin", "ping", "po", "pou", "pu",
            "qi", "qia", "qian", "qiang", "qiao", "qie", "qin", "qing", "qiong", "qiu", "qu", "quan", "que", "qun",
            "ran", "rang", "rao", "re", "ren", "reng", "ri", "rong", "rou", "ru", "rua", "ruan", "rui", "run", "ruo",
            "sa", "sai", "san", "sang", "sao", "se", "sen", "seng", "sha", "shai", "shan", "shang", "shao", "she", "shei", "shen", "sheng", "shi", "shou", "shu", "shua", "shuai", "shuan", "shuang", "shui", "shun", "shuo", "si", "song", "sou", "su", "suan", "sui", "sun", "suo",
            "ta", "tai", "tan", "tang", "tao", "te", "tei", "teng", "ti", "tian", "tiao", "tie", "ting", "tong", "tou", "tu", "tuan", "tui", "tun", "tuo",
            "wa", "wai", "wan", "wang", "wei", "wen", "weng", "wo", "wu",
            "xi", "xia", "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong", "xiu", "xu", "xuan", "xue", "xun",
            "ya", "yan", "yang", "yao", "ye", "yi", "yin", "ying", "yo", "yong", "you", "yu", "yuan", "yue", "yun",
            "za", "zai", "zan", "zang", "zao", "ze", "zei", "zen", "zeng", "zha", "zhai", "zhan", "zhang", "zhao", "zhe", "zhei", "zhen", "zheng", "zhi", "zhong", "zhou", "zhu", "zhua", "zhuai", "zhuan", "zhuang", "zhui", "zhun", "zhuo", "zi", "zong", "zou", "zu", "zuan", "zui", "zun", "zuo",
        ]
        var pairs = Set<String>()
        pairs.reserveCapacity(420)
        for (code, syl) in zeroInitials where validSyllables.contains(syl) {
            pairs.insert(code)
        }
        for (ik, iv) in initials {
            for (fk, fvs) in finals {
                let code = ik + fk
                if pairs.contains(code) { continue }
                for fv in fvs where validSyllables.contains(iv + fv) {
                    pairs.insert(code)
                    break
                }
            }
        }
        return pairs
    }()

    static func isValidXiaoheTwoKeyPair(_ code: String) -> Bool {
        xiaoheValidTwoKeyPairs.contains(code.lowercased())
    }

    /// Returns true if `text` contains a 2-letter ASCII alphabetic token starting at an even Shuangpin
    /// keystroke offset (each CJK char = 2 keys, ASCII non-space = 1 key, space = 0 keys) whose 2-key
    /// span is NOT a valid Xiaohe Shuangpin syllable. Because any pure-Chinese input of valid Xiaohe
    /// syllables has valid pairs at every even offset, this never exempts pure-CN syllable boundaries.
    static func hasEvenAlignedInvalidShuangpinTwoKeyEnToken(
        _ text: String,
        isValidTwoKeyPair: (String) -> Bool = isValidXiaoheTwoKeyPair
    ) -> Bool {
        var keyOffset = 0
        var token = ""
        var tokenStartOffset = 0
        func flushToken() -> Bool {
            defer { token.removeAll(keepingCapacity: true) }
            guard token.count == 2, tokenStartOffset % 2 == 0 else { return false }
            return !isValidTwoKeyPair(token.lowercased())
        }
        for ch in text {
            if ch.isASCII && ch.isLetter {
                if token.isEmpty { tokenStartOffset = keyOffset }
                token.append(ch)
                keyOffset += 1
            } else {
                if !token.isEmpty && flushToken() { return true }
                if ch == " " {
                    continue
                } else if MixedTextFormatter.isCJK(ch) {
                    keyOffset += 2
                } else {
                    keyOffset += 1
                }
            }
        }
        if !token.isEmpty && flushToken() { return true }
        return false
    }

    /// Hard CN-Hijack Guard: blocks unexempted English readings when Stage-1's top non-forgotten
    /// hypothesis is pure Chinese and English lags beyond `cnHijackMargin`.
    static func isCnHijackBlocked(
        isRescored: Bool,
        isEarlyExitHead: Bool = false,
        top1IsPureCn: Bool,
        fc: NeuralEngine.FsaCandidate,
        decoderEnMargin: Double,
        stage1DecoderScore: Double? = nil,
        bestCnDecoder: Double? = nil,
        cnHijackMargin: Double,
        isUserHotword: Bool,
        isWorkspaceSafe: Bool,
        userMargin: Double,
        topicCache: Double,
        appPrior: AppLanguagePrior,
        isKnownCleanEn: Bool,
        precedingEndsWithCJK: Bool = false,
        hasExplicitShift: Bool = false,
        isValidTwoKeySyllable: ((String) -> Bool)? = nil
    ) -> Bool {
        let stage1Generated = (stage1DecoderScore != nil)
        let effectiveMargin: Double
        if let realScore = stage1DecoderScore, let bestCn = bestCnDecoder {
            effectiveMargin = realScore - bestCn
        } else if let bestCn = bestCnDecoder {
            effectiveMargin = min(decoderEnMargin, fc.decoderScore - bestCn)
        } else {
            effectiveMargin = decoderEnMargin
        }
        guard isRescored || isEarlyExitHead, top1IsPureCn, fc.hasEn, effectiveMargin < cnHijackMargin else {
            return false
        }
        let englishHeavyExempt = appPrior == .englishHeavy
            && isKnownCleanEn
            && !(fc.cnRatio == 0.0 && fc.nSpaces > 0)
            && (!precedingEndsWithCJK || (stage1Generated && effectiveMargin >= -2.5))
        let invalidShuangpinTwoKeyEnExempt = isKnownCleanEn
            && !(fc.cnRatio == 0.0 && fc.nSpaces > 0)
            && hasEvenAlignedInvalidShuangpinTwoKeyEnToken(
                fc.text,
                isValidTwoKeyPair: isValidTwoKeySyllable ?? isValidXiaoheTwoKeyPair
            )
        let exempt = fc.bypassHijackGuard
            || hasExplicitShift
            || isUserHotword
            || isWorkspaceSafe
            || userMargin > 0.4
            || (topicCache > 0.4 && fc.cnRatio == 0.0)
            || englishHeavyExempt
            || invalidShuangpinTwoKeyEnExempt
        return !exempt
    }

    /// Explicit 5-tier candidate quality hierarchy:
    ///   0 = explicit user memory / exact user hotword
    ///   1 = Stage-2 neural-rescored head (or verified 2-key neural head when rescorer skipped)
    ///   2 = exact single-entry verified lexicon full-span words/chars
    ///   3 = unrescored synthetic FSA / multi-segment fallback tail / CN-hijack-blocked
    ///   4 = incomplete tail / forgotten
    static func classifyTier(
        forgotten: Bool,
        isIncomplete: Bool,
        isExactUserHotword: Bool,
        userMargin: Double,
        isRescored: Bool,
        isEarlyExitHead: Bool,
        score: Double,
        isTwoKey: Bool,
        isVerifiedLex: Bool,
        isKnownCleanEn: Bool,
        isUserHotword: Bool,
        isWorkspaceSafe: Bool,
        isTypoRescue: Bool,
        topicCache: Double,
        hasUserBoost: Bool,
        rawCodeLength: Int,
        cnRatio: Double,
        top1IsPureCn: Bool = false,
        topWasForgotten: Bool = false,
        appPrior: AppLanguagePrior = .balanced,
        isRescorerRejectedHybrid: Bool = false
    ) -> Int {
        if forgotten || isIncomplete {
            return 4
        }
        if isExactUserHotword && userMargin >= 0.0 {
            return 0
        }
        let isPureKnownEn = (cnRatio == 0.0 && isKnownCleanEn)
        let isPureCnRescued = (cnRatio == 1.0 && !topWasForgotten && (top1IsPureCn || appPrior == .chineseHeavy))
        let isUnverifiedShortSplice = rawCodeLength <= 4
            && !isVerifiedLex
            && !isPureKnownEn
            && !isPureCnRescued
            && !isUserHotword
            && !isWorkspaceSafe
            && !isTypoRescue
            && userMargin <= 0.0
            && topicCache <= 0.0
            && !hasUserBoost
        if isRescored || isEarlyExitHead {
            if score < -80.0 {
                return 3
            }
            // Only demote rescorer-rejected hybrids to Tier 2 when Stage-1 top-1 was pure CN,
            // the candidate has OOV English, or it is a multi-word pure-EN splice (`cnRatio == 0.0`).
            // Do not demote clean mixed CN-EN hypotheses when Stage-1 itself predicted mixed-EN
            // (`!top1IsPureCn && isKnownCleanEn && cnRatio > 0.0`) solely due to Pangu-space LM token lag.
            if isRescorerRejectedHybrid && (top1IsPureCn || !isKnownCleanEn || cnRatio == 0.0) {
                return 2
            }
            return isUnverifiedShortSplice ? 2 : 1
        }
        if isTwoKey {
            return (isVerifiedLex || isKnownCleanEn || isUserHotword) ? 1 : 3
        }
        return isVerifiedLex ? 2 : 3
    }

    /// Arbitrate deferred `nEdits > 0` adjacent-key candidates strictly against finalized clean Tier-1 top score.
    static func arbitrateDeferredEdits(
        _ deferredEdits: [(cand: Candidate, lmGain: Double, origIdx: Int)],
        againstClean scored: [RankedCandidateEntry],
        rawCodeLength: Int,
        verifiedLexiconFullSpan: Set<String>,
        hasUnknownEn: (String) -> Bool
    ) -> [RankedCandidateEntry] {
        guard !deferredEdits.isEmpty else { return [] }
        let bestCleanEntry = scored
            .filter { !$0.forgotten && !$0.incompleteTail && $0.tier <= 1 }
            .max { $0.finalScore < $1.finalScore }
        let bestCleanScore = bestCleanEntry?.finalScore ?? 0.0
        let bestCleanIsVerifiedShort = (rawCodeLength <= 8)
            && (bestCleanEntry.map { verifiedLexiconFullSpan.contains($0.cand.text) } ?? false)
        let bestCleanHasOovEn = bestCleanEntry.map { hasUnknownEn($0.cand.text) } ?? false

        let sortedDeferred = deferredEdits.sorted { $0.lmGain > $1.lmGain }
        var out: [RankedCandidateEntry] = []
        out.reserveCapacity(sortedDeferred.count)
        for (rankIdx, item) in sortedDeferred.enumerated() {
            let effectiveMargin = bestCleanHasOovEn ? 0.5 : editAutoMargin
            let allowTop1 = (rawCodeLength >= 6 || bestCleanHasOovEn)
                && !bestCleanIsVerifiedShort
                && item.lmGain >= effectiveMargin
            let finalScore: Double = allowTop1
                ? (bestCleanScore + (item.lmGain - effectiveMargin) + 0.02)
                : (bestCleanScore - 0.05 - Double(rankIdx) * 0.04)
            let updatedCand = Candidate(
                text: item.cand.text,
                rawCode: item.cand.rawCode,
                score: finalScore,
                source: .neuralRescorer,
                segments: item.cand.segments,
                consumedCodeLength: item.cand.consumedCodeLength
            )
            out.append(RankedCandidateEntry(
                cand: updatedCand,
                tier: 1,
                finalScore: finalScore,
                forgotten: false,
                incompleteTail: false,
                origIdx: item.origIdx
            ))
        }
        return out
    }

    static func sortRankedEntries(_ entries: inout [RankedCandidateEntry]) {
        entries.sort {
            if $0.forgotten != $1.forgotten { return !$0.forgotten }
            if $0.incompleteTail != $1.incompleteTail { return !$0.incompleteTail }
            if $0.tier != $1.tier { return $0.tier < $1.tier }
            if $0.finalScore != $1.finalScore { return $0.finalScore > $1.finalScore }
            return $0.origIdx < $1.origIdx
        }
    }

    /// Append remaining full-span dictionary candidates (Tier 2/3) and explicit 1-shot user-memorized
    /// phrases (Tier 0) while preserving forgotten-candidate and negative-margin guards.
    static func appendFallbackAndUserMemoryTail(
        to scored: inout [RankedCandidateEntry],
        fallbackFullSpan: [Candidate],
        userBoosts: [String: UserFreqRecord],
        verifiedLexiconFullSpan: Set<String>,
        hasFullSpanCandidate: Bool,
        rawCode: String,
        rawLower: String,
        memSnap: UserMemorySnapshot,
        userContextMargin: (_ rawCode: String, _ text: String, _ segments: [DecodedSegment]) -> Double
    ) {
        let hasForgotten = memSnap.hasForgotten
        let hasUserMargins = memSnap.hasUserMargins
        var existingTexts = Set(scored.map { $0.cand.text })
        let tailBaseScore = (scored.map(\.finalScore).min() ?? 0.0) - 0.5

        for (fbIdx, fb) in fallbackFullSpan.enumerated() where existingTexts.insert(fb.text).inserted {
            let forgotten = hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fb.text)
            let isIncomplete = hasFullSpanCandidate && fb.consumedCodeLength < rawCode.count
            let isVerifiedLex = verifiedLexiconFullSpan.contains(fb.text)
            let isExactHW = !fb.isPartial && fb.segments.count == 1 && fb.hasUserHotword && fb.consumedCodeLength >= rawCode.count
            let fbMargin = (!forgotten && hasUserMargins) ? userContextMargin(rawLower, fb.text, fb.segments) : 0.0
            let tier: Int
            let fbScore: Double
            if forgotten || isIncomplete {
                tier = 4
                fbScore = (tailBaseScore - Double(fbIdx) * 0.15) - (forgotten ? 50.0 : 0.0)
            } else if isExactHW && fbMargin >= 0.0 {
                tier = 0
                fbScore = (scored.map(\.finalScore).max() ?? 0.0) + 1.5
            } else if isVerifiedLex {
                tier = 2
                fbScore = fb.score
            } else {
                tier = 3
                fbScore = tailBaseScore - Double(fbIdx) * 0.15
            }
            scored.append(RankedCandidateEntry(cand: fb, tier: tier, finalScore: fbScore, forgotten: forgotten, incompleteTail: isIncomplete, origIdx: 1000 + fbIdx))
        }

        for (uText, uRec) in userBoosts where uRec.count > 0 && !existingTexts.contains(uText) {
            if hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: uText) { continue }
            let uSegs = NeuralEngine.buildSegments(text: uText, rawCode: rawCode)
            let uMargin = hasUserMargins ? userContextMargin(rawLower, uText, uSegs) : 0.0
            if uMargin < 0.0 { continue }
            let topScore = scored.map(\.finalScore).max() ?? 0.0
            let uScore = topScore + 2.0 + log1p(Double(uRec.count))
            let cand = Candidate(text: uText, rawCode: rawCode, score: uScore, source: .lexicon, segments: uSegs, consumedCodeLength: rawCode.count)
            scored.append(RankedCandidateEntry(cand: cand, tier: 0, finalScore: uScore, forgotten: false, incompleteTail: false, origIdx: -1))
            existingTexts.insert(uText)
        }
    }

    /// Stage-2 high-confidence early-exit gate: skip the second ANE call only when Stage-1 already
    /// has a decisive margin with zero structural or cross-script ambiguity.
    static func shouldSkipRescorerHighConfidence(
        pool: ArraySlice<NeuralEngine.FsaCandidate>,
        rawCode: String,
        context: TypingContext,
        enableTypoRescue: Bool,
        hasForgotten: Bool,
        hasUserMargins: Bool,
        hasActiveTopics: Bool,
        memSnap: UserMemorySnapshot,
        rawLower: String,
        verifiedLexiconFullSpan: Set<String>,
        fallbackHotwordByText: [String: CandidateHotwordFlags],
        hasUnknownEn: (String) -> Bool
    ) -> Bool {
        let baseMargin = 3.5

        if pool.count < 2 { return false }
        if hasUserMargins && memSnap.marginRawCodes.contains(rawLower) { return false }
        if hasActiveTopics && rawCode.count <= 6 { return false }

        let top0 = pool[pool.startIndex]
        if hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: top0.text) { return false }
        if top0.nEdits > 0 || top0.isTypoRescue { return false }
        if top0.hasEn && hasUnknownEn(top0.text) { return false }

        let top0Lower = top0.text.lowercased()
        let top0IsVerifiedShort = (rawCode.count <= 8) && verifiedLexiconFullSpan.contains(top0.text)
        var runnerUpScore = -1e9
        var crossScriptRunnerUp = -1e9

        for fc in pool.dropFirst() {
            if fc.isTypoRescue { return false }
            if hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fc.text) { continue }

            if fc.nEdits > 0 {
                if rawCode.count >= 6 && !top0IsVerifiedShort && fc.decoderScore >= top0.decoderScore - 4.5 {
                    return false
                }
                continue
            }

            let hw = fallbackHotwordByText[fc.text]
            if fc.isUserHotword || fc.isWorkspaceSafe || (hw?.isUserHotword ?? false) || (hw?.isWorkspaceSafe ?? false) {
                return false
            }

            if fc.text.lowercased() == top0Lower {
                return false
            }

            if fc.decoderScore > runnerUpScore {
                runnerUpScore = fc.decoderScore
            }
            if fc.hasEn != top0.hasEn && fc.decoderScore > crossScriptRunnerUp {
                crossScriptRunnerUp = fc.decoderScore
            }
        }

        guard !enableTypoRescue else { return false }
        if crossScriptRunnerUp > -1e8 {
            return false
        }
        guard runnerUpScore > -1e8 else { return true }
        let margin = top0.decoderScore - runnerUpScore

        var requiredMargin = baseMargin
        if !context.precedingText.isEmpty {
            requiredMargin += 1.2
            if rawCode.count == 2 {
                requiredMargin += 1.0
            }
        }
        return margin >= requiredMargin
    }
}

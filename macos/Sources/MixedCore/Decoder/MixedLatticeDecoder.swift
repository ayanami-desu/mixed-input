import Foundation

public struct DecodedSegment: Sendable, Equatable, Codable {
    public let rawSlice: String
    public let text: String
    public let isEnglish: Bool
    public let isProperNoun: Bool

    public init(rawSlice: String, text: String, isEnglish: Bool, isProperNoun: Bool = false) {
        self.rawSlice = rawSlice
        self.text = text
        self.isEnglish = isEnglish
        self.isProperNoun = isProperNoun
    }
}

public enum CandidateSource: String, Sendable, Equatable, Codable {
    case l1Lexicon
    case disambiguator
}

public struct Candidate: Sendable, Equatable, Codable {
    public let text: String
    public let rawCode: String
    public let score: Double
    public let source: CandidateSource
    public let segments: [DecodedSegment]
    /// Number of leading characters of `rawCode` consumed by this candidate.
    /// Full-sentence candidates consume `rawCode.count`; prefix candidates consume a shorter prefix.
    public let consumedCodeLength: Int

    public var isPartial: Bool {
        consumedCodeLength < rawCode.count
    }

    public init(
        text: String,
        rawCode: String,
        score: Double,
        source: CandidateSource,
        segments: [DecodedSegment] = [],
        consumedCodeLength: Int? = nil
    ) {
        self.text = text
        self.rawCode = rawCode
        self.score = score
        self.source = source
        self.segments = segments
        self.consumedCodeLength = consumedCodeLength ?? rawCode.count
    }
}

/// L1 ultra-fast (<5ms) Mixed Lattice DAG Decoder for Xiaohe Shuangpin + English + Hotwords.
/// Uses proper negative log-probability scoring so multi-character Chinese words and whole English
/// tokens naturally outrank fragmented single-character/subword splits.
public final class MixedLatticeDecoder: Sendable {
    private let scheme: ShuangpinScheme
    private let lexicon: LexiconStore
    private let formatter: MixedTextFormatter
    private let gramLM: RimeGramLM?
    private let gramWeight: Double

    private static let highConflictShortTokens: Set<String> = [
        "ui", "ts", "go", "ai", "js", "os", "pr",
        "db", "ml", "pm", "ux", "ci", "cd", "qa",
        "kv", "vm", "io", "ip", "id",
    ]
    private static let knownTLDs: Set<String> = [
        "com", "org", "io", "dev", "net", "cn", "ai", "co",
        "md", "py", "js", "ts", "json", "yaml", "yml", "swift", "cpp", "sqlite", "txt",
    ]

    public init(
        scheme: ShuangpinScheme,
        lexicon: LexiconStore,
        formatter: MixedTextFormatter = MixedTextFormatter(),
        gramLM: RimeGramLM? = nil,
        gramWeight: Double = 0.8
    ) {
        self.scheme = scheme
        self.lexicon = lexicon
        self.formatter = formatter
        self.gramLM = gramLM
        self.gramWeight = gramWeight
    }

    public func decode(
        rawCode: String,
        context: TypingContext = TypingContext(),
        topK: Int = 5
    ) -> [Candidate] {
        guard !rawCode.isEmpty else { return [] }
        let chars = Array(rawCode)
        let n = chars.count

        let beamWidth: Int
        if topK > 15 {
            beamWidth = min(max(topK + 5, 24), 50)
        } else {
            beamWidth = (gramLM != nil) ? max(min(topK * 2, 16), 12) : max(min(topK * 2, 14), 10)
        }
        var dp: [[PathState]] = Array(repeating: [], count: n + 1)
        let initialTrailingCN = Self.trailingCJK(of: context.precedingText, maxCount: 4)
        let initialEncodedCN = (gramLM != nil && !initialTrailingCN.isEmpty)
            ? RimeGramLM.EncodedContext(text: initialTrailingCN, maxScalars: 4)
            : .empty
        dp[0] = [PathState(score: 0.0, segments: [], trailingChinese: initialEncodedCN)]

        let maxCnCodeLen = 16 // up to 8 Chinese characters per lexicon word
        let maxEnLen = 24

        // Per-segment cost discourages unnecessary over-segmentation (e.g. `stat`+`US` or `带`+`吗`)
        let segmentBasePenalty = -2.2

        for i in 0..<n {
            guard !dp[i].isEmpty else { continue }
            var addedOutgoing = false

            // 1. Chinese Xiaohe Shuangpin edges (even lengths 2, 4, ..., 16)
            var len = 2
            while len <= maxCnCodeLen && i + len <= n {
                let slice = String(chars[i..<(i + len)])
                // Strong uppercase signal: never split uppercase runs into Chinese Shuangpin
                if slice.contains(where: { $0.isUppercase }) {
                    break
                }
                if isAllValidShuangpinPairs(slice) {
                    let charCount = len / 2
                    let isFullSpan = (i == 0 && len == n)
                    let lookupLimit: Int
                    if isFullSpan {
                        lookupLimit = max(topK, 20)
                    } else {
                        lookupLimit = (charCount == 1 ? 8 : 6)
                    }
                    let entries = lexicon.lookupChinese(spCode: slice, limit: lookupLimit)
                    // Penalize isolated single-character Chinese edges slightly relative to multi-char words
                    // because single-char dict weights in rime-ice (`8105.dict`) are 100x-1000x larger than phrase weights.
                    let singleCharAdjustment: Double = (charCount == 1)
                        ? (gramLM != nil ? -3.0 : -4.5)
                        : Double(charCount - 1) * 1.4
                    let isRear = (i + len == n)
                    for entry in entries {
                        let seg = DecodedSegment(rawSlice: slice, text: entry.text, isEnglish: false)
                        let edgeScore = entry.score + segmentBasePenalty + singleCharAdjustment
                        let encodedWord = gramLM?.preencodeWord(entry.text)
                        extend(
                            from: dp[i],
                            into: &dp[i + len],
                            segment: seg,
                            edgeScore: edgeScore,
                            context: context,
                            beamWidth: beamWidth,
                            isRear: isRear,
                            encodedWord: encodedWord
                        )
                        addedOutgoing = true
                    }
                } else {
                    break
                }
                len += 2
            }

            // 1b. Trailing incomplete Xiaohe syllable prefix completion (cursor-end only, odd remaining length).
            // Eliminates jarring `什么样 z` / `你 h` flashes on every odd keystroke while keeping complete
            // odd-length English words (`key`, `bug`, `get`, `redis`, `debug`, `token`) strictly ahead.
            let remaining = n - i
            let precededByTechSep = i > 0 && (chars[i - 1] == "." || chars[i - 1] == ":" || chars[i - 1] == "_" || chars[i - 1] == "-")
            if !precededByTechSep,
               remaining % 2 == 1,
               remaining <= maxCnCodeLen - 1,
               let lastCh = chars.last,
               lastCh.isASCII && lastCh.isLowercase && scheme.isValidInitialPrefix(lastCh) {
                let tailSlice = String(chars[i..<n])
                if !tailSlice.contains(where: { $0.isUppercase }) {
                    if remaining == 1 {
                        let initLimit = (n == 1) ? min(max(topK, 10), 20) : 6
                        let entries = lexicon.lookupChineseInitial(initial: lastCh, limit: initLimit)
                        let singleCharAdjustment: Double = (gramLM != nil) ? -3.0 : -4.5
                        let incompleteInitialPenalty = -8.5
                        for entry in entries {
                            let seg = DecodedSegment(rawSlice: tailSlice, text: entry.text, isEnglish: false)
                            let edgeScore = entry.score + segmentBasePenalty + singleCharAdjustment + incompleteInitialPenalty
                            let encodedWord = gramLM?.preencodeWord(entry.text)
                            extend(
                                from: dp[i],
                                into: &dp[n],
                                segment: seg,
                                edgeScore: edgeScore,
                                context: context,
                                beamWidth: beamWidth,
                                isRear: true,
                                encodedWord: encodedWord
                            )
                            addedOutgoing = true
                        }
                    } else {
                        let prefixPairs = String(chars[i..<(n - 1)])
                        if isAllValidShuangpinPairs(prefixPairs) {
                            let entries = lexicon.lookupChinesePrefix(
                                spPrefix: tailSlice,
                                exactCodeLength: remaining + 1,
                                limit: 3
                            )
                            let charCount = (remaining + 1) / 2
                            let multiCharBonus = Double(charCount - 1) * 1.4
                            let incompletePhrasePenalty = -10.5
                            for entry in entries {
                                let seg = DecodedSegment(rawSlice: tailSlice, text: entry.text, isEnglish: false)
                                let edgeScore = entry.score + segmentBasePenalty + multiCharBonus + incompletePhrasePenalty
                                let encodedWord = gramLM?.preencodeWord(entry.text)
                                extend(
                                    from: dp[i],
                                    into: &dp[n],
                                    segment: seg,
                                    edgeScore: edgeScore,
                                    context: context,
                                    beamWidth: beamWidth,
                                    isRear: true,
                                    encodedWord: encodedWord
                                )
                                addedOutgoing = true
                            }
                        }
                    }
                }
            }

            // 2. English / Proper-Noun / Tech-Token edges
            let maxEnd = min(n, i + maxEnLen)
            for j in (i + 1)...maxEnd {
                let slice = String(chars[i..<j])
                let sliceLen = j - i
                let hasUpper = slice.contains(where: { $0.isUppercase })
                let hasTechChar = slice.contains(where: { $0.isNumber || $0 == "." || $0 == "-" || $0 == "_" })

                // Standalone maximal integer run (e.g. `5` in `只放 5 percent 流量`, `2026`)
                if slice.allSatisfy({ $0.isASCII && $0.isNumber }),
                   (i == 0 || !chars[i - 1].isNumber),
                   (j == n || !chars[j].isNumber) {
                    let seg = DecodedSegment(rawSlice: slice, text: slice, isEnglish: true, isProperNoun: false)
                    extend(from: dp[i], into: &dp[j], segment: seg, edgeScore: -8.5 + segmentBasePenalty, context: context, beamWidth: beamWidth)
                    addedOutgoing = true
                    continue
                }

                // Skip 1-letter English tokens unless the entire input is length 1
                if sliceLen == 1 && n > 1 { continue }

                // Atomic URL / domain / filename / version pattern (e.g. `github.com`, `docs.python.org`, `v2.0`, `localhost:8080`)
                if hasTechChar, let atomicScore = atomicDomainOrVersionScore(slice) {
                    let displayText = (slice.lowercased() == "readme.md") ? "README.md" : slice
                    let seg = DecodedSegment(rawSlice: slice, text: displayText, isEnglish: true, isProperNoun: false)
                    extend(from: dp[i], into: &dp[j], segment: seg, edgeScore: atomicScore + segmentBasePenalty, context: context, beamWidth: beamWidth)
                    addedOutgoing = true
                    continue
                }

                // Strong CamelCase / PascalCase signal: if user explicitly typed mixed uppercase (e.g. `MetalKit`, `NSXPCConnection`),
                // preserve the exact typed identifier as an atomic edge so it doesn't get split into `metal` + `kit`.
                if hasUpper && isExplicitCamelOrAcronymRun(chars: chars, start: i, end: j) {
                    let seg = DecodedSegment(rawSlice: slice, text: slice, isEnglish: true, isProperNoun: true)
                    let edgeScore = -8.2 + segmentBasePenalty
                    extend(from: dp[i], into: &dp[j], segment: seg, edgeScore: edgeScore, context: context, beamWidth: beamWidth)
                    addedOutgoing = true
                }

                // Dictionary / hotword lookup
                let enEntries = lexicon.lookupEnglish(key: slice, limit: 2)
                for entry in enEntries {
                    let seg = DecodedSegment(
                        rawSlice: slice,
                        text: hasUpper ? slice : entry.text,
                        isEnglish: true,
                        isProperNoun: entry.isProperNoun || hasUpper
                    )
                    var adjust = 0.0
                    if hasUpper { adjust += 4.0 }
                    if hasTechChar { adjust += 3.5 }
                    if entry.isProperNoun && sliceLen >= 3 { adjust += 1.2 }
                    if sliceLen == 2 && !hasUpper {
                        let lowerSlice = slice.lowercased()
                        if Self.highConflictShortTokens.contains(lowerSlice) {
                            adjust += shortTokenContextBias(context: context, isKnownTechAcronym: true, tokenLower: lowerSlice)
                        } else {
                            // Non-tech 2-letter lowercase words (`he`, `cs`, `to`, `in`, `is`) should not
                            // easily hijack Chinese syllables without explicit English/uppercase context.
                            adjust += shortTokenContextBias(context: context, isKnownTechAcronym: false, tokenLower: lowerSlice)
                        }
                    }
                    let edgeScore = entry.score + segmentBasePenalty + adjust
                    extend(from: dp[i], into: &dp[j], segment: seg, edgeScore: edgeScore, context: context, beamWidth: beamWidth)
                    addedOutgoing = true
                }

                // Fallback raw English token ONLY for compact OOV uppercase/digit tech tokens
                // (length-penalized so it can never swallow surrounding Chinese Shuangpin!)
                if enEntries.isEmpty && sliceLen >= 2 && sliceLen <= 12 && isCompactOOVTechToken(slice) {
                    let seg = DecodedSegment(rawSlice: slice, text: slice, isEnglish: true, isProperNoun: hasUpper)
                    let edgeScore = -11.0 - Double(sliceLen) * 2.2
                    extend(from: dp[i], into: &dp[j], segment: seg, edgeScore: edgeScore, context: context, beamWidth: beamWidth)
                    addedOutgoing = true
                }
            }

            // 3. OOV single-character escape edge so an unknown letter/symbol never collapses the whole sentence DP
            if !addedOutgoing {
                let single = String(chars[i])
                let seg = DecodedSegment(rawSlice: single, text: single, isEnglish: true)
                extend(from: dp[i], into: &dp[i + 1], segment: seg, edgeScore: -24.0, context: context, beamWidth: beamWidth)
            }
        }

        // Convert top paths into formatted Candidates.
        // Ties break on the joined text so the output never depends on insertion order.
        var seen: Set<String> = []
        var candidates: [Candidate] = []
        let ranked = dp[n].sorted {
            if $0.score != $1.score { return $0.score > $1.score }
            return joinSegments($0.segments) < joinSegments($1.segments)
        }
        for path in ranked {
            let joined = joinSegments(path.segments)
            let formatted = formatter.applyPanguSpacing(joined)
            if seen.insert(formatted).inserted {
                candidates.append(
                    Candidate(
                        text: formatted,
                        rawCode: rawCode,
                        score: path.score,
                        source: .l1Lexicon,
                        segments: path.segments
                    )
                )
                if candidates.count >= topK { break }
            }
        }

        // Always keep raw ASCII input as last-resort fallback candidate
        if seen.insert(rawCode).inserted && candidates.count < topK {
            candidates.append(
                Candidate(
                    text: rawCode,
                    rawCode: rawCode,
                    score: -999.0,
                    source: .l1Lexicon,
                    segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)]
                )
            )
        }
        return candidates
    }

    /// Interleave prefix (partial-span) candidates after the top full-span decodes so users typing long
    /// Shuangpin strings (e.g. `zduuruihcizu`) can always select word-by-word or character-by-character
    /// (`在` / `在输入` -> `输入` -> `长词组`) just like Apple Pinyin / Rime, while keeping Top-1/Top-2 full
    /// sentences immediately selectable on Page 1.
    public func interleavePrefixCandidates(
        rawCode: String,
        context: TypingContext = TypingContext(),
        fullSpanCandidates: [Candidate],
        limit: Int
    ) -> [Candidate] {
        let chars = Array(rawCode)
        let n = chars.count
        guard n >= 3, limit > 1 else {
            return Array(fullSpanCandidates.prefix(limit))
        }

        // Separate the raw ASCII fallback from real decoded full-span candidates so prefixes appear before raw ASCII.
        let realFull = fullSpanCandidates.filter { !($0.text == rawCode && $0.score <= -900.0) }
        let rawFallback = fullSpanCandidates.first { $0.text == rawCode && $0.score <= -900.0 }

        var prefixCandidates: [Candidate] = []
        var seenPrefix: Set<String> = []
        let headFullTexts = Set(realFull.prefix(n >= 5 ? 2 : 10).map(\.text))

        func appendPrefix(_ cand: Candidate) {
            guard cand.consumedCodeLength > 0, cand.consumedCodeLength < n else { return }
            let key = "\(cand.consumedCodeLength)\u{0}\(cand.text)"
            guard seenPrefix.insert(key).inserted else { return }
            // Avoid cluttering with a prefix whose surface text duplicates a top full-span candidate
            if headFullTexts.contains(cand.text) { return }
            prefixCandidates.append(cand)
        }

        // 1. If Top-1 full-span candidate begins with an English/tech token, offer it as a prefix candidate.
        if let firstSeg = realFull.first?.segments.first,
           firstSeg.isEnglish,
           firstSeg.rawSlice.count >= 2,
           firstSeg.rawSlice.count < n {
            appendPrefix(
                Candidate(
                    text: firstSeg.text,
                    rawCode: rawCode,
                    score: -10.0,
                    source: .l1Lexicon,
                    segments: [firstSeg],
                    consumedCodeLength: firstSeg.rawSlice.count
                )
            )
        }

        // 2. Multi-character Chinese prefixes in strictly decreasing code length (e.g. 8 -> 6 -> 4).
        // Keep each length concise so shorter prefixes and single chars remain easy to reach, while never
        // dropping longer full sentences back in after shorter candidates.
        if n >= 5 {
            var multiCharPrefixCount = 0
            let maxPrefixLen = min((n - 1) - ((n - 1) % 2), 8)
            var len = maxPrefixLen
            while len >= 4 && multiCharPrefixCount < 6 {
                let slice = String(chars[0..<len])
                if !slice.contains(where: \.isUppercase), isAllValidShuangpinPairs(slice) {
                    let perLenCap = (len == 4) ? 3 : 2
                    var addedAtThisLen = 0
                    // Exact lexicon/user-phrase match first
                    let exact = lexicon.lookupChinese(spCode: slice, limit: perLenCap)
                    for entry in exact where addedAtThisLen < perLenCap && multiCharPrefixCount < 6 {
                        let seg = DecodedSegment(rawSlice: slice, text: entry.text, isEnglish: false)
                        let beforeCount = prefixCandidates.count
                        appendPrefix(
                            Candidate(
                                text: entry.text,
                                rawCode: rawCode,
                                score: entry.score,
                                source: .l1Lexicon,
                                segments: [seg],
                                consumedCodeLength: len
                            )
                        )
                        if prefixCandidates.count > beforeCount {
                            addedAtThisLen += 1
                            multiCharPrefixCount += 1
                        }
                    }
                    // Also include Top-1 compositional prefix decode (e.g. `zduuru` -> `在输入`) when no exact match filled it
                    if len <= 6 && addedAtThisLen == 0 && multiCharPrefixCount < 6 {
                        if let bestPrefix = decode(rawCode: slice, context: context, topK: 1).first,
                           bestPrefix.text != slice {
                            let beforeCount = prefixCandidates.count
                            appendPrefix(
                                Candidate(
                                    text: bestPrefix.text,
                                    rawCode: rawCode,
                                    score: bestPrefix.score,
                                    source: .l1Lexicon,
                                    segments: bestPrefix.segments,
                                    consumedCodeLength: len
                                )
                            )
                            if prefixCandidates.count > beforeCount {
                                multiCharPrefixCount += 1
                            }
                        }
                    }
                }
                len -= 2
            }
        }

        // 3. First-syllable single-character candidates (`chars[0..<2]`, e.g. `mo` -> `魔`, `磨`, `摸`, ...).
        // Placed strictly after all longer phrases so candidate lengths decrease monotonically all the way to the end.
        if n >= 3 {
            let firstPair = String(chars[0..<2])
            if !firstPair.contains(where: \.isUppercase), isAllValidShuangpinPairs(firstPair) {
                let singleChars = lexicon.lookupChinese(spCode: firstPair, limit: max(limit, 30))
                for entry in singleChars {
                    let seg = DecodedSegment(rawSlice: firstPair, text: entry.text, isEnglish: false)
                    appendPrefix(
                        Candidate(
                            text: entry.text,
                            rawCode: rawCode,
                            score: entry.score,
                            source: .l1Lexicon,
                            segments: [seg],
                            consumedCodeLength: 2
                        )
                    )
                }
            }
        }

        guard !prefixCandidates.isEmpty else {
            return Array(fullSpanCandidates.prefix(limit))
        }

        // Stable sort prefixes strictly by descending `consumedCodeLength` (preserving score order within each length).
        let sortedPrefixes = prefixCandidates
            .enumerated()
            .sorted { lhs, rhs in
                if lhs.element.consumedCodeLength != rhs.element.consumedCodeLength {
                    return lhs.element.consumedCodeLength > rhs.element.consumedCodeLength
                }
                return lhs.offset < rhs.offset
            }
            .map(\.element)

        // Assemble final list strictly in non-increasing `consumedCodeLength` order:
        // - Top full-span decodes first (`n == 4`: up to 8 full 2-char words; `n >= 5`: top 2 full sentences),
        // - Followed strictly by decreasing-length prefixes down to single characters.
        // Never re-append full-span sentences after shorter prefixes/single chars!
        let leadingFullCount = (n <= 4) ? min(realFull.count, 8) : min(realFull.count, 2)
        var combined: [Candidate] = []
        combined.reserveCapacity(limit)

        for cand in realFull.prefix(leadingFullCount) {
            combined.append(cand)
            if combined.count >= limit { return combined }
        }
        for cand in sortedPrefixes {
            combined.append(cand)
            if combined.count >= limit { return combined }
        }
        // Only if the entire prefix list is empty/non-Chinese (e.g. pure English/URL) do we keep remaining full/raw fallback.
        if combined.count < limit && sortedPrefixes.isEmpty, let rawFallback {
            combined.append(rawFallback)
        }
        return combined
    }

    /// Join adjacent segments, inserting a space between two distinct English/numeric tokens
    /// (e.g. `git` + `status` -> `git status`, `5` + `percent` -> `5 percent`, `debug` + `k8s` -> `debug k8s`).
    private func joinSegments(_ segments: [DecodedSegment]) -> String {
        var out = ""
        var prev: DecodedSegment?
        for seg in segments {
            if let p = prev, p.isEnglish && seg.isEnglish {
                let pWordLike = p.text.count >= 2 || p.text.allSatisfy({ $0.isASCII && $0.isNumber })
                let sWordLike = seg.text.count >= 2 || seg.text.allSatisfy({ $0.isASCII && $0.isNumber })
                if pWordLike && sWordLike {
                    out.append(" ")
                }
            }
            out.append(seg.text)
            prev = seg
        }
        return out
    }

    private func isAllValidShuangpinPairs(_ slice: String) -> Bool {
        let chars = Array(slice.lowercased())
        guard chars.count % 2 == 0 else { return false }
        var idx = 0
        while idx < chars.count {
            let pair = String(chars[idx..<(idx + 2)])
            if scheme.decodeCode(pair) == nil {
                return false
            }
            idx += 2
        }
        return true
    }

    private func isCompactOOVTechToken(_ slice: String) -> Bool {
        guard let first = slice.first, first.isASCII else { return false }
        // Starts with uppercase letter (e.g. `CamelCase`, `ACRONYM`) or contains digit near start (e.g. `k8s`, `v2`)
        if first.isUppercase && slice.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") }) {
            return true
        }
        if slice.count <= 6, first.isLetter, slice.contains(where: \.isNumber),
           slice.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "." || $0 == "-") }) {
            // Do not swallow valid lowercase Xiaohe Chinese + trailing digit (e.g. `vifh5`, `fh5` = `放 5`)
            let letterPrefix = String(slice.prefix(while: \.isLetter))
            let rest = slice.dropFirst(letterPrefix.count)
            if letterPrefix.count >= 2 && isAllValidShuangpinPairs(letterPrefix) && rest.allSatisfy(\.isNumber) {
                return false
            }
            return true
        }
        return false
    }

    private func isExplicitCamelOrAcronymRun(chars: [Character], start: Int, end: Int) -> Bool {
        let len = end - start
        guard len >= 3, len <= 22, chars[start].isUppercase else { return false }
        // Must not start immediately after another uppercase letter of the same run
        if start > 0 && chars[start - 1].isUppercase { return false }
        let slice = chars[start..<end]
        guard slice.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber) }) else { return false }
        let upperCount = slice.filter(\.isUppercase).count
        let digitCount = slice.filter(\.isNumber).count
        // Require at least 2 uppercase letters (e.g. `MetalKit`, `NSXPCConnection`, `WebRTC`) or Upper+Digit (`OAuth2`)
        guard upperCount >= 2 || (upperCount >= 1 && digitCount >= 1) else { return false }
        // Avoid swallowing trailing lowercase Chinese Shuangpin after an acronym/CamelCase tail
        if let lastUpperIdx = slice.lastIndex(where: \.isUppercase) {
            let tailLowerCount = slice.distance(from: lastUpperIdx, to: slice.endIndex) - 1
            if tailLowerCount > 0 {
                // The final CamelCase word starts at `lastUpperIdx` (e.g. `Connection` in `NSXPCConnection`, `Element` in `AXUIElement`, `Kit` in `MetalKit`)
                let tailWord = String(slice[lastUpperIdx..<slice.endIndex])
                if lexicon.lookupEnglish(key: tailWord, limit: 1).isEmpty {
                    // Reject swallowing trailing lowercase letters (like `xp` after `SwiftUI`) unless it's a valid English tail word
                    return false
                }
            }
        }
        return true
    }

    private func atomicDomainOrVersionScore(_ slice: String) -> Double? {
        // Host:port like `localhost:8080`
        if slice.contains(":") {
            let parts = slice.split(separator: ":", omittingEmptySubsequences: false)
            if parts.count == 2,
               !parts[0].isEmpty,
               parts[1].allSatisfy({ $0.isASCII && $0.isNumber }),
               (2...5).contains(parts[1].count),
               !lexicon.lookupEnglish(key: String(parts[0]), limit: 1).isEmpty {
                return -8.5
            }
            return nil
        }

        let parts = slice.split(separator: ".", omittingEmptySubsequences: false)
        guard (2...3).contains(parts.count), parts.allSatisfy({ !$0.isEmpty }) else { return nil }

        // Version like `v2.0`, `v1.15`, or decimal `3.14`
        if parts.count == 2 && parts[1].allSatisfy({ $0.isASCII && $0.isNumber }) {
            let p0 = parts[0]
            if p0.allSatisfy({ $0.isASCII && $0.isNumber }) { return -8.5 }
            if (p0.first == "v" || p0.first == "V"), p0.dropFirst().allSatisfy({ $0.isASCII && $0.isNumber }), p0.count >= 2 {
                return -8.5
            }
        }

        // Domain or filename like `github.com`, `docs.python.org`, `README.md`, `main.py`, `xiaohe.json`
        guard let last = parts.last, Self.knownTLDs.contains(last.lowercased()) else { return nil }
        let stemParts = parts.dropLast()
        guard stemParts.allSatisfy({ part in
            part.count >= 2 && part.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") }
        }) else { return nil }

        // Only reward strongly if EVERY stem part is a known English/hotword (prevents swallowing Chinese like `jmiagithub.com`!)
        let allKnown = stemParts.allSatisfy { !lexicon.lookupEnglish(key: String($0), limit: 1).isEmpty }
        if allKnown {
            return -8.0
        }
        // Allow short OOV stems (e.g. `xiaohe.json`, `arxiv.org`, `llama.cpp`) ONLY when stem is compact (<=6 chars)
        if stemParts.count == 1, let first = stemParts.first, first.count <= 6 {
            return -9.2 - Double(max(0, 5 - first.count)) * 0.4
        }
        return nil
    }

    private func shortTokenContextBias(
        context: TypingContext,
        isKnownTechAcronym: Bool = true,
        tokenLower: String = ""
    ) -> Double {
        if !isKnownTechAcronym {
            // Suppress generic 2-letter English words (`he`, `cs`, `in`, `to`, `is`) from hijacking Chinese
            return (context.appPrior == .englishHeavy) ? -1.5 : -4.5
        }

        // App prior is the coarse signal: terminals/IDE lean English, chat apps lean Chinese.
        // Keep known 2-letter tech acronyms close enough in the beam so PostLatticeDisambiguator
        // can inspect full-sentence bidirectional context (both left and right of the short code).
        let appBias: Double
        switch context.appPrior {
        case .englishHeavy: appBias = 2.0
        case .chineseHeavy: appBias = -2.2
        case .balanced: appBias = -0.2
        }

        let workspaceBoost: Double = (!tokenLower.isEmpty && context.workspaceTier2Tokens.contains(tokenLower)) ? 1.8 : 0.0

        // The preceding sentence is a strong signal. A short code like `ui`/`go`/`ts`
        // is ambiguous on its own, but "前端"/"服务端" right before it settles the intent.
        guard !context.precedingText.isEmpty else { return appBias + workspaceBoost }
        let window = String(context.precedingText.suffix(28))
        let tech = Self.techContextHints.reduce(0) { $0 + (window.contains($1) ? 1 : 0) }
        let prose = Self.proseContextHints.reduce(0) { $0 + (window.contains($1) ? 1 : 0) }

        return appBias + workspaceBoost + Double(min(tech, 3)) * 2.0 - Double(min(prose, 3)) * 2.0
    }

    /// Words that mark a software-engineering context. Matched as substrings against the
    /// preceding text, so both `前端` and `移动端前端` count.
    private static let techContextHints: [String] = [
        "前端", "后端", "全栈", "服务端", "客户端", "接口", "组件", "框架", "编译", "部署",
        "测试", "代码", "函数", "变量", "类型", "仓库", "流水线", "设计稿", "重构", "上线",
        "版本", "内存", "进程", "线程", "缓存", "数据库", "索引", "算法", "模型", "推理",
        "训练", "参数", "权重", "脚本", "日志", "报错", "调试", "迁移", "构建", "合并",
        "分支", "提交", "需求", "评审", "产品", "运营", "视觉", "交互", "页面", "渲染",
    ]

    /// Words that mark everyday conversation. Used to suppress the English reading of a
    /// short code when the sentence is plainly not about engineering.
    private static let proseContextHints: [String] = [
        "你觉得", "我觉得", "我们对", "他说", "她说", "老师", "同学", "朋友", "家人",
        "吃饭", "睡觉", "天气", "周末", "电影", "旅游", "生病", "医院", "孩子", "放学",
        "时间", "决定", "约定", "会议", "同意", "商量", "打算", "心情", "感觉",
    ]

    private func extend(
        from prevStates: [PathState],
        into nextBucket: inout [PathState],
        segment: DecodedSegment,
        edgeScore: Double,
        context: TypingContext,
        beamWidth: Int,
        isRear: Bool = false,
        encodedWord: RimeGramLM.EncodedWord? = nil
    ) {
        let switchPenalty: Double = (context.appPrior == .englishHeavy) ? -0.3 : -0.8
        // Strictly smaller than |segmentBasePenalty| (2.2) and requires length >= 3 on both sides
        // so 2-letter tokens (`he`/`cs`) never hijack Chinese `和`/`从`, while multi-word English
        // phrases (`dark mode`, `error code`, `code review`, `make build`) stay contiguous.
        let enContinuityBonus: Double = 1.6
        // Center Rime `.gram` scaleValue around the model's typical valid collocation median:
        // - Zero mean shift preserves the calibrated CN-vs-EN equilibrium (no English hijack drift).
        // - Upper clamp (+1.8) stays strictly below |segmentBasePenalty| (2.2) so over-segmentation
        //   into single chars can never earn net positive transition score.
        let lmCenter: Double = gramLM?.config.recommendedCenter ?? 8.5
        let lmMaxBonus: Double = 1.8
        let lmMinPenalty: Double = -5.5
        for prev in prevStates {
            var transition = 0.0
            if let lastSeg = prev.segments.last {
                if lastSeg.isEnglish != segment.isEnglish {
                    transition = switchPenalty
                } else if lastSeg.isEnglish && segment.isEnglish && lastSeg.text.count >= 3 && segment.text.count >= 3 {
                    transition = enContinuityBonus
                }
            }

            var nextTrailingCN: RimeGramLM.EncodedContext = .empty
            if !segment.isEnglish {
                if let gramLM, let encodedWord, gramWeight > 0 {
                    if prev.trailingChinese.scalarCount > 0 {
                        let rawBonus = gramLM.collocationBonus(
                            context: prev.trailingChinese,
                            word: encodedWord,
                            isRear: isRear
                        )
                        let centered = rawBonus > 0 ? (rawBonus - lmCenter) : lmMinPenalty
                        let lmDelta = max(lmMinPenalty, min(lmMaxBonus, centered))
                        transition += lmDelta * gramWeight
                    } else if isRear {
                        let rear = gramLM.rearBonus(word: encodedWord)
                        if rear > 0 {
                            let rearDelta = max(-2.0, min(lmMaxBonus, (rear - 13.0) * 0.6))
                            transition += rearDelta * gramWeight
                        }
                    }
                    nextTrailingCN = prev.trailingChinese.appending(segment.text, maxScalars: 4)
                }
            }

            let nextScore = prev.score + edgeScore + transition
            nextBucket.append(
                PathState(
                    score: nextScore,
                    segments: prev.segments + [segment],
                    trailingChinese: nextTrailingCN
                )
            )
        }
        if nextBucket.count > beamWidth * 2 {
            nextBucket.sort {
                if $0.score != $1.score { return $0.score > $1.score }
                return $0.segments.map(\.text).joined() < $1.segments.map(\.text).joined()
            }
            nextBucket.removeLast(nextBucket.count - beamWidth)
        }
    }

    private static func trailingCJK(of text: String, maxCount: Int) -> String {
        guard !text.isEmpty else { return "" }
        var chars: [Character] = []
        chars.reserveCapacity(maxCount)
        for ch in text.reversed() {
            if MixedTextFormatter.isCJK(ch) {
                chars.append(ch)
                if chars.count >= maxCount { break }
            } else if !chars.isEmpty {
                break
            } else if ch.isASCII && (ch.isLetter || ch.isNumber) {
                // Preceding text ends in an English/numeric token, so Chinese n-gram context does not cross it.
                break
            }
        }
        return String(chars.reversed())
    }
}

private struct PathState {
    let score: Double
    let segments: [DecodedSegment]
    let trailingChinese: RimeGramLM.EncodedContext
}

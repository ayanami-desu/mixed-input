import Foundation

/// Deterministic dictionary, word-lattice, fuzzy-typo, and prefix fallback decoder for `NeuralEngine`.
///
/// Delegates full-span decoding to `WordLatticeDecoder` (exact Word-Level Lattice + Backward Viterbi
/// + Forward A* N-best over `MmapLexicon`, optional `MmapDecoderLexicon` char bigrams, `KeyboardGeometry`,
/// and `UserMemory`) and provides Apple-style linguistic-unit prefix interleaving (`interleavePrefixCandidates`):
/// 1. Frequency-ranked single-key Chinese initial lookup (`L == 1`)
/// 2. Full-span dictionary word/phrase & mixed-English recall + odd-length prefix lookup
/// 3. Keyboard-geometry typo rescue (Shuangpin adjacent substitution, 2/4-char transposition, English SymSpell)
/// 4. Multi-clause prefix interleaving (`interleavePrefixCandidates`) for long IMKit compositions
public final class LexiconFallbackDecoder: @unchecked Sendable {
    public let scheme: ShuangpinScheme
    public let lexicon: LexiconStore?
    public let mmapLexicon: MmapLexicon?
    public let userMemory: UserMemory
    public let formatter: MixedTextFormatter
    public let enableFuzzyTyping: Bool

    private let latticeLock = NSLock()
    private var latticeDecoder: WordLatticeDecoder

    public init(
        scheme: ShuangpinScheme,
        lexicon: LexiconStore? = nil,
        mmapLexicon: MmapLexicon? = nil,
        userMemory: UserMemory? = nil,
        decoderLexicon: MmapDecoderLexicon? = nil,
        vocabMap: WordLatticeDecoder.VocabScalarMap = .empty,
        formatter: MixedTextFormatter = MixedTextFormatter(),
        enableFuzzyTyping: Bool = true
    ) {
        let mem = userMemory ?? UserMemory(sqliteURL: nil, hanziToCodes: lexicon?.phoneticMap() ?? [:])
        self.scheme = scheme
        self.lexicon = lexicon
        self.mmapLexicon = mmapLexicon
        self.userMemory = mem
        self.formatter = formatter
        self.enableFuzzyTyping = enableFuzzyTyping
        self.latticeDecoder = WordLatticeDecoder(
            scheme: scheme,
            lexicon: lexicon,
            mmapLexicon: mmapLexicon,
            userMemory: mem,
            decoderLexicon: decoderLexicon,
            vocabMap: vocabMap,
            formatter: formatter,
            enableFuzzyTyping: enableFuzzyTyping
        )
    }

    /// Attach `NeuralEngine`'s already memory-mapped `MmapDecoderLexicon` and `VocabScalarMap` so
    /// parallel lattice recall uses centered character bigrams with zero duplicate asset loads.
    public func attachDecoderLexicon(_ decoderLexicon: MmapDecoderLexicon?, vocabMap: WordLatticeDecoder.VocabScalarMap) {
        let updated = WordLatticeDecoder(
            scheme: scheme,
            lexicon: lexicon,
            mmapLexicon: mmapLexicon,
            userMemory: userMemory,
            decoderLexicon: decoderLexicon,
            vocabMap: vocabMap,
            formatter: formatter,
            enableFuzzyTyping: enableFuzzyTyping
        )
        latticeLock.withLock {
            self.latticeDecoder = updated
        }
    }

    public func decode(rawCode: String, context: TypingContext, topK: Int = 15) -> [Candidate] {
        let activeLattice = latticeLock.withLock { latticeDecoder }
        return activeLattice.decode(rawCode: rawCode, context: context, topK: topK)
    }

    /// Minimum `rawCode` length that activates the Apple-style 3-zone spine layout (5–8 keys & >=9 keys).
    public static let spineLayoutMinCodeLength: Int = 5
    /// Minimum `rawCode` length that activates the long-sentence layout (strictly 1 full-span candidate).
    public static let longSentenceMinCodeLength: Int = 9
    /// Maximum full-span candidates retained in Zone 1 for 5–8-key words/short phrases.
    public static let maxFullSpanCandidatesMedium: Int = 3
    /// Maximum full-span candidates retained in Zone 1 for >=9-key long sentences.
    public static let maxFullSpanCandidatesLong: Int = 1
    /// Maximum number of leading atomic chunks (1 CJK char or 1 English token) surfaced in the Top-1 spine.
    public static let maxSpineChunks: Int = 4

    /// Returns the Zone 1 full-span candidate cap for 3-zone spine layouts (`>= 5` keys), or `nil` for short codes (`<= 4` keys).
    public static func maxFullSpanCandidates(forCodeLength codeLength: Int) -> Int? {
        guard codeLength >= spineLayoutMinCodeLength else { return nil }
        return codeLength >= longSentenceMinCodeLength ? maxFullSpanCandidatesLong : maxFullSpanCandidatesMedium
    }

    public struct SpinePrefixExpectation: Sendable, Equatable {
        public let text: String
        public let consumedCodeLength: Int

        public init(text: String, consumedCodeLength: Int) {
            self.text = text
            self.consumedCodeLength = consumedCodeLength
        }
    }

    private struct AlignedSpineChunk {
        let text: String
        let rawSlice: String
        let isEnglish: Bool
        let isProperNoun: Bool
    }

    /// Strictly align `top1` segments back to `rawCode` into atomic chunks (1 CJK char = 2 keys,
    /// 1 English token = exact matching rawSlice). Returns `nil` on any alignment mismatch so
    /// partial locking can never misalign `remainingRawCode`.
    private static func extractAlignedTop1Chunks(from top1: Candidate, rawCode: String) -> [AlignedSpineChunk]? {
        guard !top1.isPartial,
              top1.consumedCodeLength >= rawCode.count,
              !top1.segments.isEmpty
        else { return nil }

        let joinedRaw = top1.segments.map(\.rawSlice).joined()
        guard joinedRaw.count == rawCode.count,
              joinedRaw.lowercased() == rawCode.lowercased()
        else { return nil }

        var chunks: [AlignedSpineChunk] = []
        chunks.reserveCapacity(rawCode.count / 2 + 2)
        for seg in top1.segments {
            guard !seg.text.isEmpty, !seg.rawSlice.isEmpty else { return nil }
            if seg.isEnglish {
                // Require exact case-insensitive match to guarantee no punctuation/fuzzy length drift (e.g. `Node.js`).
                guard seg.text.lowercased() == seg.rawSlice.lowercased() else { return nil }
                chunks.append(AlignedSpineChunk(
                    text: seg.text,
                    rawSlice: seg.rawSlice,
                    isEnglish: true,
                    isProperNoun: seg.isProperNoun
                ))
            } else {
                let chars = Array(seg.text)
                let rawChars = Array(seg.rawSlice)
                guard chars.allSatisfy(MixedTextFormatter.isCJK),
                      chars.count * 2 == rawChars.count
                else { return nil }
                for i in 0..<chars.count {
                    chunks.append(AlignedSpineChunk(
                        text: String(chars[i]),
                        rawSlice: String(rawChars[(i * 2)..<(i * 2 + 2)]),
                        isEnglish: false,
                        isProperNoun: false
                    ))
                }
            }
        }
        return chunks.count >= 2 ? chunks : nil
    }

    /// Compute the expected Zone 2 Top-1 spine prefixes (text + `consumedCodeLength`) in strictly
    /// decreasing `consumedCodeLength` order. Returns an empty array when `top1` cannot be safely
    /// split into at least 2 aligned atomic chunks.
    public static func expectedTop1SpinePrefixes(
        from top1: Candidate,
        rawCode: String,
        formatter: MixedTextFormatter = MixedTextFormatter()
    ) -> [SpinePrefixExpectation] {
        buildTop1SpineCandidates(from: top1, rawCode: rawCode, formatter: formatter).map {
            SpinePrefixExpectation(text: $0.text, consumedCodeLength: $0.consumedCodeLength)
        }
    }

    /// Synthesize strictly decreasing Top-1 spine prefixes (up to `maxSpineChunks` atomic chunks)
    /// in one linear build, preserving Top-1 canonical casing, Pangu spacing, and fuzzy penalty.
    private static func buildTop1SpineCandidates(
        from top1: Candidate,
        rawCode: String,
        formatter: MixedTextFormatter
    ) -> [Candidate] {
        guard let chunks = extractAlignedTop1Chunks(from: top1, rawCode: rawCode) else {
            return []
        }
        let spineCount = min(maxSpineChunks, chunks.count - 1)
        guard spineCount >= 1 else { return [] }

        var ascending: [Candidate] = []
        ascending.reserveCapacity(spineCount)
        var rawJoinedText = ""
        var consumed = 0
        var segs: [DecodedSegment] = []

        for k in 0..<spineCount {
            let chunk = chunks[k]
            rawJoinedText += chunk.text
            consumed += chunk.rawSlice.count
            if !chunk.isEnglish, let last = segs.last, !last.isEnglish {
                segs[segs.count - 1] = DecodedSegment(
                    rawSlice: last.rawSlice + chunk.rawSlice,
                    text: last.text + chunk.text,
                    isEnglish: false
                )
            } else {
                segs.append(DecodedSegment(
                    rawSlice: chunk.rawSlice,
                    text: chunk.text,
                    isEnglish: chunk.isEnglish,
                    isProperNoun: chunk.isProperNoun
                ))
            }
            guard consumed > 0, consumed < rawCode.count else { continue }
            ascending.append(Candidate(
                text: formatter.applyPanguSpacing(rawJoinedText),
                rawCode: rawCode,
                score: top1.score - 2.0 - Double(spineCount - 1 - k) * 0.5,
                source: top1.source,
                segments: segs,
                consumedCodeLength: consumed,
                fuzzyPenalty: top1.fuzzyPenalty
            ))
        }
        return ascending.reversed()
    }

    private func buildTop1SpinePrefixes(from top1: Candidate, rawCode: String) -> [Candidate] {
        Self.buildTop1SpineCandidates(from: top1, rawCode: rawCode, formatter: formatter)
    }

    /// Interleave shorter prefix candidates into clause candidate lists for IMKit partial selection.
    ///
    /// Layout invariants (layered by linguistic unit):
    /// - 3-key odd codes: retain up to 6 full-span completions, then leading `plen == 2` single characters.
    /// - 4-key 2-char words: retain all verified dictionary words (up to 48) + at most 3 synthetic splices,
    ///   then leading `plen == 2` single characters (strictly non-increasing `consumedCodeLength`).
    /// - 5-8-key 3-4-char words/short phrases (word-level homophone ambiguity):
    ///   (a) Up to 3 full-span word alternatives at front (so e.g. `不要制服`/`乐福鞋`/`大改动` remain 1-key reachable);
    ///   (b) Top-1 spine prefix block (strictly decreasing `consumedCodeLength`);
    ///   (c) Alternative partial prefix tail ordered by score descending.
    /// - >=9-key clauses (5+ chars, Apple-style sentence-level layout):
    ///   (a) Strictly Top-1 full-span sentence at slot 1;
    ///   (b) Top-1 spine prefix block (up to 4 atomic chunks, strictly decreasing `consumedCodeLength`);
    ///   (c) Alternative partial prefix tail (dictionary multi-char, leading English, and all leading
    ///       single-char homophones) ordered by score descending with `consumedCodeLength` descending as tiebreak.
    public func interleavePrefixCandidates(
        rawCode: String,
        context: TypingContext,
        fullSpanCandidates: [Candidate],
        limit: Int
    ) -> [Candidate] {
        guard rawCode.count >= 3, limit > 0 else {
            return Array(fullSpanCandidates.prefix(limit))
        }
        let memSnap = userMemory.snapshot()
        let lower = rawCode.lowercased()
        let lowerBytes = Array(lower.utf8)
        let usesSpineLayout = rawCode.count >= Self.spineLayoutMinCodeLength
        let isLongSentence = rawCode.count >= Self.longSentenceMinCodeLength

        let activeLattice = latticeLock.withLock { latticeDecoder }
        var out: [Candidate] = []
        if rawCode.count == 4 {
            let verified4 = activeLattice.lookupVerifiedChineseTexts(
                code: lower,
                lowerBytes: lowerBytes,
                memSnap: memSnap,
                limit: max(limit, 64)
            )
            var synthCount = 0
            let maxSynth = verified4.isEmpty ? 6 : 3
            for cand in fullSpanCandidates {
                if out.count >= 48 { break }
                let isVerified = verified4.contains(cand.text)
                    || (cand.segments.count == 1 && cand.segments[0].isEnglish)
                if isVerified {
                    out.append(cand)
                } else if synthCount < maxSynth {
                    out.append(cand)
                    synthCount += 1
                }
            }
            if out.isEmpty {
                out = Array(fullSpanCandidates.prefix(min(fullSpanCandidates.count, 6)))
            }
        } else if rawCode.count == 3 {
            out = Array(fullSpanCandidates.prefix(min(fullSpanCandidates.count, 6)))
        } else if !isLongSentence {
            // 5-8 keys (3-4 char words): keep up to 3 full-span word alternatives before spine/prefix fallback.
            out = Array(fullSpanCandidates.prefix(min(fullSpanCandidates.count, Self.maxFullSpanCandidatesMedium)))
        } else {
            // >=9 keys (5+ char sentences): strictly Top-1 full sentence, pure Apple style.
            out = Array(fullSpanCandidates.prefix(min(fullSpanCandidates.count, Self.maxFullSpanCandidatesLong)))
        }
        var seen = Set(out.map(\.text))

        // Zone 2 (for >=5-key inputs): Top-1 spine prefixes in strictly decreasing length order.
        if usesSpineLayout, let top1 = fullSpanCandidates.first {
            for item in buildTop1SpinePrefixes(from: top1, rawCode: rawCode) where seen.insert(item.text).inserted {
                out.append(item)
                if out.count >= limit { return Array(out.prefix(limit)) }
            }
        }

        // Zone 3: Alternative dictionary & leading English prefixes.
        let remaining = limit - out.count
        guard remaining > 0 else { return out }

        var altPrefixes: [Candidate] = []
        @inline(__always)
        func appendAlt(text: String, score: Double, slice: String, consumed: Int, isEnglish: Bool, isProperNoun: Bool = false) {
            guard seen.insert(text).inserted else { return }
            altPrefixes.append(Candidate(
                text: text,
                rawCode: rawCode,
                score: score,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: slice, text: text, isEnglish: isEnglish, isProperNoun: isProperNoun)],
                consumedCodeLength: consumed
            ))
        }

        let maxPrefLen = min(rawCode.count - 1, usesSpineLayout ? 8 : 4)
        var plen = maxPrefLen - (maxPrefLen % 2)
        if plen >= rawCode.count { plen -= 2 }
        while plen >= 2 {
            let slice = String(lower.prefix(plen))
            if plen == 2 {
                let origLimit = max(24, limit)
                let boundary = memSnap.userFreqBoundaryInfo(forNormalizedCode: slice)
                let headroom = seen.count + boundary.positiveCount
                let perLenLimit = (remaining >= origLimit - headroom) ? origLimit : (remaining + headroom)
                let baseLimit = boundary.hasAnyRecord ? origLimit : perLenLimit
                for entry in activeLattice.lookupChineseMerged(code: slice, memSnap: memSnap, baseLimit: baseLimit, limit: perLenLimit) {
                    appendAlt(text: entry.text, score: entry.score, slice: slice, consumed: plen, isEnglish: false)
                }
            } else {
                let perLenLimit = (plen == 4) ? 6 : 3
                for entry in activeLattice.lookupChineseMerged(code: slice, memSnap: memSnap, limit: perLenLimit) {
                    appendAlt(text: entry.text, score: entry.score, slice: slice, consumed: plen, isEnglish: false)
                }
            }
            plen -= 2
        }

        // Surface leading English word prefix if long mixed code starts with an English word (e.g. `pytorchmofa` -> `PyTorch`).
        let maxEnLen = min(rawCode.count - 1, 16)
        if let mmap = mmapLexicon {
            lowerBytes.withUnsafeBufferPointer { buf in
                mmap.stepEnglishTrie(bytes: buf, startingAt: 0, maxLength: maxEnLen, minLength: 2) { elen, hit in
                    let entry = mmap.entry(from: hit)
                    appendAlt(text: entry.text, score: entry.score, slice: String(rawCode.prefix(elen)), consumed: elen, isEnglish: true, isProperNoun: entry.isProperNoun)
                }
            }
        }
        if let overlay = lexicon?.englishOverlaySnapshot(), overlay.hasEntries {
            var overlayHits: [(elen: Int, entry: LexiconEntry)] = []
            lowerBytes.withUnsafeBufferPointer { buf in
                overlay.stepTrie(bytes: buf, startingAt: 0, maxLength: maxEnLen, minLength: 2) { elen, entries in
                    if let first = entries.first {
                        overlayHits.append((elen, first))
                    }
                }
            }
            for hit in overlayHits.reversed() {
                appendAlt(
                    text: hit.entry.text,
                    score: hit.entry.score,
                    slice: String(rawCode.prefix(hit.elen)),
                    consumed: hit.elen,
                    isEnglish: hit.entry.isEnglish,
                    isProperNoun: hit.entry.isProperNoun
                )
            }
        }

        if usesSpineLayout {
            altPrefixes.sort {
                if $0.score != $1.score { return $0.score > $1.score }
                return $0.consumedCodeLength > $1.consumedCodeLength
            }
        } else {
            altPrefixes.sort {
                if $0.consumedCodeLength != $1.consumedCodeLength { return $0.consumedCodeLength > $1.consumedCodeLength }
                return $0.score > $1.score
            }
        }

        out.append(contentsOf: altPrefixes.prefix(remaining))
        return out
    }
}

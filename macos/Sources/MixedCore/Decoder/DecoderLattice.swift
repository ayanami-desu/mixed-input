import Foundation

#if canImport(CoreML)
/// Per-keystroke log-probability lattice produced by Stage-1 Neural Decoder ANE forward pass.
///
/// Enables exact O(L) forced alignment of any full-span text (including LexiconFallback and
/// UserMemory proposals) into the exact same log-probability space as `fsaBeamDecode`, eliminating
/// fabricated anchor scores and `-1e9` sentinels.
final class DecoderLattice: @unchecked Sendable {
    static let lexBgWeight: Double = 0.18
    static let lexPhWeight: Double = 0.45
    static let tailJianpinPenalty: Double = -0.45

    private enum CnDeltaBacking {
        case strided(NeuralEngine.StridedCnDeltaView)
        case denseFP16([Float16], vocabSize: Int)
        case denseFP32([Float32], vocabSize: Int)
    }

    let lowerBytes: [UInt8]
    let modeBuf: [Float32]
    let spaceBuf: [Float32]
    private let cnDeltaBacking: CnDeltaBacking
    let vocabSize: Int

    private static let asciiToCnPunctChar: [UInt8: Character] = [
        UInt8(ascii: ","): "，",
        UInt8(ascii: "."): "。",
        UInt8(ascii: "!"): "！",
        UInt8(ascii: "?"): "？",
        UInt8(ascii: ";"): "；",
        UInt8(ascii: ":"): "：",
        UInt8(ascii: "("): "（",
        UInt8(ascii: ")"): "）",
        UInt8(ascii: "\\"): "、",
    ]

    private let tokToID: [Character: Int32]
    private let idToFirstScalar: [UInt32]
    private let spToIDsByKey: [UInt16: [Int]]
    private let spToIDSetByKey: [UInt16: Set<Int>]?
    private let initToIDs: [UInt8: [Int]]
    private let initToRankByByte: [UInt8: [Int: Int]]?
    private let softNeighborsByKey: [UInt16: [NeuralEngine.SoftNeighborEntry]]
    private let decoderLexicon: MmapDecoderLexicon?
    private let defaultBgLP: Double
    let usesConditionalEnSpaceHead: Bool

    init(
        lowerBytes: [UInt8],
        modeBuf: [Float32],
        spaceBuf: [Float32],
        cnDeltaView: NeuralEngine.StridedCnDeltaView,
        vocabSize: Int,
        tokToID: [Character: Int32],
        idToFirstScalar: [UInt32],
        spToIDsByKey: [UInt16: [Int]],
        spToIDSetByKey: [UInt16: Set<Int>]? = nil,
        initToIDs: [UInt8: [Int]],
        initToRankByByte: [UInt8: [Int: Int]]? = nil,
        softNeighborsByKey: [UInt16: [NeuralEngine.SoftNeighborEntry]],
        decoderLexicon: MmapDecoderLexicon?,
        defaultBgLP: Double,
        usesConditionalEnSpaceHead: Bool = false
    ) {
        self.lowerBytes = lowerBytes
        self.modeBuf = modeBuf
        self.spaceBuf = spaceBuf
        self.cnDeltaBacking = .strided(cnDeltaView)
        self.vocabSize = vocabSize
        self.tokToID = tokToID
        self.idToFirstScalar = idToFirstScalar
        self.spToIDsByKey = spToIDsByKey
        self.spToIDSetByKey = spToIDSetByKey
        self.initToIDs = initToIDs
        self.initToRankByByte = initToRankByByte
        self.softNeighborsByKey = softNeighborsByKey
        self.decoderLexicon = decoderLexicon
        self.defaultBgLP = defaultBgLP
        self.usesConditionalEnSpaceHead = usesConditionalEnSpaceHead
    }

    init(
        lowerBytes: [UInt8],
        modeBuf: [Float32],
        spaceBuf: [Float32],
        cnIsFP16: Bool,
        cnFP16Buf: [Float16],
        cnFP32Buf: [Float32],
        vocabSize: Int,
        tokToID: [Character: Int32],
        idToFirstScalar: [UInt32],
        spToIDsByKey: [UInt16: [Int]],
        spToIDSetByKey: [UInt16: Set<Int>]? = nil,
        initToIDs: [UInt8: [Int]],
        initToRankByByte: [UInt8: [Int: Int]]? = nil,
        softNeighborsByKey: [UInt16: [NeuralEngine.SoftNeighborEntry]],
        decoderLexicon: MmapDecoderLexicon?,
        defaultBgLP: Double,
        usesConditionalEnSpaceHead: Bool = false
    ) {
        self.lowerBytes = lowerBytes
        self.modeBuf = modeBuf
        self.spaceBuf = spaceBuf
        self.cnDeltaBacking = cnIsFP16
            ? .denseFP16(cnFP16Buf, vocabSize: vocabSize)
            : .denseFP32(cnFP32Buf, vocabSize: vocabSize)
        self.vocabSize = vocabSize
        self.tokToID = tokToID
        self.idToFirstScalar = idToFirstScalar
        self.spToIDsByKey = spToIDsByKey
        self.spToIDSetByKey = spToIDSetByKey
        self.initToIDs = initToIDs
        self.initToRankByByte = initToRankByByte
        self.softNeighborsByKey = softNeighborsByKey
        self.decoderLexicon = decoderLexicon
        self.defaultBgLP = defaultBgLP
        self.usesConditionalEnSpaceHead = usesConditionalEnSpaceHead
    }

    @inline(__always)
    func cnDelta(_ t: Int, _ tid: Int) -> Double {
        switch cnDeltaBacking {
        case .strided(let view):
            return view.withUnsafeReader { reader in reader(t, tid) } ?? 0.0
        case .denseFP16(let buf, let stride):
            return Double(buf[t * stride + tid])
        case .denseFP32(let buf, let stride):
            return Double(buf[t * stride + tid])
        }
    }

    @inline(__always)
    private func bigramLift(_ prevID: Int, _ currID: Int) -> Double {
        let key = (UInt32(prevID) << 16) | UInt32(currID)
        guard let lp = decoderLexicon?.bigramLogProb(for: key) else { return 0.0 }
        return max(0.0, Double(lp) - defaultBgLP)
    }

    /// Strict forced alignment matching `fsaBeamDecode` step transitions bit-for-bit (`< 1e-6`).
    func scoreExact(_ text: String) -> (score: Double, lexScore: Double)? {
        score(text, flexiblePanguAndCasing: false)
    }

    /// Forced alignment for normalized external proposals (e.g. LexiconFallback / UserMemory)
    /// that have undergone Pangu spacing and canonical English casing resolution.
    func scoreAligned(_ text: String) -> (score: Double, lexScore: Double)? {
        score(text, flexiblePanguAndCasing: true)
    }

    private func score(_ text: String, flexiblePanguAndCasing: Bool) -> (score: Double, lexScore: Double)? {
        switch cnDeltaBacking {
        case .strided(let view):
            return view.withUnsafeReader { cnDelta in
                score(text, flexiblePanguAndCasing: flexiblePanguAndCasing, cnDelta: cnDelta)
            } ?? nil
        case .denseFP16(let buf, let stride):
            return score(text, flexiblePanguAndCasing: flexiblePanguAndCasing) { t, tid in
                Double(buf[t * stride + tid])
            }
        case .denseFP32(let buf, let stride):
            return score(text, flexiblePanguAndCasing: flexiblePanguAndCasing) { t, tid in
                Double(buf[t * stride + tid])
            }
        }
    }

    private func score(
        _ text: String,
        flexiblePanguAndCasing: Bool,
        cnDelta: (Int, Int) -> Double
    ) -> (score: Double, lexScore: Double)? {
        let L = lowerBytes.count
        guard L > 0, !text.isEmpty else { return nil }

        var t = 0
        var totalScore = 0.0
        var totalLex = 0.0
        var lastCjkID = 0
        var tailCjk = NeuralEngine.TailScalars()
        var lastScript = 0 // 0=none, 1=CN, 2=EN
        var lastEmittedByte: UInt8 = 0
        var pendingSpace = false

        @inline(__always)
        func stepSpaceLP(at pos: Int, nextScript: Int, currentByte: UInt8) -> (spFlag: Int, spLP: Double)? {
            if pos == 0 { return (0, 0.0) }
            if usesConditionalEnSpaceHead {
                let isEnToEnSpaceSite = (
                    lastScript == 2
                    && nextScript == 2
                    && !NeuralEngine.isSpaceConnector(currentByte)
                    && !NeuralEngine.isSpaceConnector(lastEmittedByte)
                )
                if !isEnToEnSpaceSite {
                    if pendingSpace && !flexiblePanguAndCasing {
                        return nil
                    }
                    return (0, 0.0)
                }
                let sBase = pos * 2
                let flag = pendingSpace ? 1 : 0
                return (flag, Double(spaceBuf[sBase + flag]))
            }
            let sBase = pos * 2
            let sp0 = Double(spaceBuf[sBase])
            let sp1 = Double(spaceBuf[sBase + 1])
            if flexiblePanguAndCasing && lastScript != 0 && lastScript != nextScript {
                // Pangu normalizes CN<->EN boundaries identically regardless of whether Stage-1 emitted space.
                if sp1 > sp0 {
                    return (1, sp1)
                }
                return (0, sp0)
            }
            let flag = pendingSpace ? 1 : 0
            return (flag, flag == 1 ? sp1 : sp0)
        }

        for ch in text {
            if ch == " " {
                // Literal ASCII space keystroke in `rawCode` vs 0-key predicted space separator.
                if t < L && lowerBytes[t] == UInt8(ascii: " ") {
                    guard let (_, spLP) = stepSpaceLP(at: t, nextScript: 2, currentByte: lowerBytes[t]) else { return nil }
                    totalScore += Double(modeBuf[t * 6 + NeuralEngine.modeEnLower]) + spLP
                    lastCjkID = 0
                    tailCjk = NeuralEngine.TailScalars()
                    lastScript = 2
                    lastEmittedByte = lowerBytes[t]
                    pendingSpace = false
                    t += 1
                } else {
                    pendingSpace = true
                }
                continue
            }

            guard t < L else { return nil }

            if MixedTextFormatter.isCJK(ch) {
                guard let rawTid = tokToID[ch], rawTid > 0, Int(rawTid) < vocabSize else { return nil }
                let tid = Int(rawTid)
                guard let (spFlag, spLP) = stepSpaceLP(at: t, nextScript: 1, currentByte: lowerBytes[t]) else { return nil }
                if spFlag == 1 && lastScript == 1 && !flexiblePanguAndCasing {
                    return nil
                }
                if spFlag == 1 {
                    lastCjkID = 0
                    tailCjk = NeuralEngine.TailScalars()
                }

                let mCnCont = Double(modeBuf[t * 6 + NeuralEngine.modeCnCont])

                if t + 1 < L {
                    let spKey = (UInt16(lowerBytes[t]) << 8) | UInt16(lowerBytes[t + 1])
                    let mCnEmit = Double(modeBuf[(t + 1) * 6 + NeuralEngine.modeCnEmit])

                    let deltaTerm: Double
                    let exactContains: Bool
                    let exactEmpty: Bool
                    if let setMap = spToIDSetByKey {
                        if let exactSet = setMap[spKey] {
                            exactContains = exactSet.contains(tid)
                            exactEmpty = exactSet.isEmpty
                        } else {
                            exactContains = false
                            exactEmpty = true
                        }
                    } else if let exactIDs = spToIDsByKey[spKey] {
                        exactContains = exactIDs.contains(tid)
                        exactEmpty = exactIDs.isEmpty
                    } else {
                        exactContains = false
                        exactEmpty = true
                    }
                    if exactContains {
                        deltaTerm = cnDelta(t + 1, tid)
                    } else if let nbs = softNeighborsByKey[spKey] {
                        var bestSoft: Double? = nil
                        for nb in nbs {
                            let nbMatches: Bool
                            if let setMap = spToIDSetByKey {
                                nbMatches = setMap[nb.nbKey]?.contains(tid) ?? false
                            } else {
                                nbMatches = spToIDsByKey[nb.nbKey]?.contains(tid) ?? false
                            }
                            guard nbMatches else { continue }
                            let dLP = cnDelta(t + 1, tid)
                            let candVal = exactEmpty
                                ? (dLP + nb.geoPenalty)
                                : (0.85 * dLP + 0.30 * nb.geoPenalty - 1.2)
                            if bestSoft == nil || candVal > bestSoft! {
                                bestSoft = candVal
                            }
                        }
                        guard let resolvedSoft = bestSoft else { return nil }
                        deltaTerm = resolvedSoft
                    } else {
                        return nil
                    }

                    let sc = idToFirstScalar[tid]
                    if sc != 0 { tailCjk.append(sc) }
                    let bgS = lastCjkID > 0 ? bigramLift(lastCjkID, tid) : 0.0
                    let phS = decoderLexicon?.longestSuffixBonus(tailCjk) ?? 0.0
                    let stepLex = Self.lexBgWeight * bgS + Self.lexPhWeight * phS

                    totalScore += mCnCont + spLP + mCnEmit + deltaTerm + stepLex
                    totalLex += stepLex
                    lastCjkID = tid
                    lastScript = 1
                    lastEmittedByte = 0
                    pendingSpace = false
                    t += 2
                } else {
                    // Trailing 1-key jianpin CJK character at final keystroke (`t == L - 1`).
                    let resolvedRank: Int?
                    if let rankByByte = initToRankByByte {
                        resolvedRank = rankByByte[lowerBytes[t]]?[tid]
                    } else {
                        resolvedRank = initToIDs[lowerBytes[t]]?.firstIndex(of: tid)
                    }
                    guard let rank = resolvedRank else {
                        return nil
                    }
                    let sc = idToFirstScalar[tid]
                    if sc != 0 { tailCjk.append(sc) }
                    let jpBase = mCnCont + spLP + Self.tailJianpinPenalty
                    if lastCjkID > 0 {
                        let bgS = bigramLift(lastCjkID, tid)
                        let phS = decoderLexicon?.longestSuffixBonus(tailCjk) ?? 0.0
                        let hasLexSupport = (phS > 0.0 || bgS >= 0.6)
                        let stepLex = Self.lexBgWeight * bgS + Self.lexPhWeight * phS
                        let freqPrior = -0.28 * log1p(Double(rank))
                        let supportPenalty = hasLexSupport ? 0.0 : -1.8
                        totalScore += jpBase + stepLex + freqPrior + supportPenalty
                        totalLex += stepLex
                    } else {
                        let freqPrior = -0.25 * log1p(Double(rank))
                        let base = (L == 1) ? (mCnCont + spLP - 0.10) : jpBase
                        totalScore += base + freqPrior
                    }
                    lastCjkID = tid
                    lastScript = 1
                    lastEmittedByte = 0
                    pendingSpace = false
                    t += 1
                }
                continue
            }

            // ASCII letter / digit / symbol (zero-alloc byte lowercase; matches unified logAddExp(EN_LOWER, EN_UPPER))
            if let ascii = ch.asciiValue {
                let lowByte: UInt8 = (ascii >= 65 && ascii <= 90) ? (ascii &+ 32) : ascii
                guard lowByte == lowerBytes[t] else { return nil }
                guard let (_, spLP) = stepSpaceLP(at: t, nextScript: 2, currentByte: lowByte) else { return nil }
                let mBase = t * 6
                let isAlpha = (lowByte >= UInt8(ascii: "a") && lowByte <= UInt8(ascii: "z"))
                let mEn: Double = isAlpha
                    ? NeuralEngine.logAddExp(
                        Double(modeBuf[mBase + NeuralEngine.modeEnLower]),
                        Double(modeBuf[mBase + NeuralEngine.modeEnUpper])
                    )
                    : Double(modeBuf[mBase + NeuralEngine.modeEnLower])
                totalScore += mEn + spLP
                lastCjkID = 0
                tailCjk = NeuralEngine.TailScalars()
                lastScript = 2
                lastEmittedByte = lowByte
                pendingSpace = false
                t += 1
                continue
            }

            // Chinese punctuation mapped from ASCII key (zero String allocation)
            if let mapped = Self.asciiToCnPunctChar[lowerBytes[t]], mapped == ch {
                guard let (_, spLP) = stepSpaceLP(at: t, nextScript: 1, currentByte: lowerBytes[t]) else { return nil }
                totalScore += Double(modeBuf[t * 6 + NeuralEngine.modeCnPunct]) + spLP
                lastCjkID = 0
                tailCjk = NeuralEngine.TailScalars()
                lastScript = 1
                lastEmittedByte = 0
                pendingSpace = false
                t += 1
                continue
            }

            return nil
        }

        // Accept exact full-span alignment (`t == L`), or `t == L - 1` for suspended trailing initial.
        if t == L {
            return (totalScore, totalLex)
        }
        if t == L - 1 && !flexiblePanguAndCasing {
            // Trailing suspended CN_CONT keystroke (consumed = L - 1).
            let bCh = lowerBytes[t]
            if bCh >= UInt8(ascii: "a") && bCh <= UInt8(ascii: "z"), initToIDs[bCh] != nil {
                guard let (_, spLP) = stepSpaceLP(at: t, nextScript: 1, currentByte: bCh) else { return nil }
                totalScore += Double(modeBuf[t * 6 + NeuralEngine.modeCnCont]) + spLP
                return (totalScore, totalLex)
            }
        }
        return nil
    }
}
#endif

import Foundation

extension MmapLexicon {
    public func stepEnglishFuzzyMatches(
        rawBytes: UnsafeBufferPointer<UInt8>,
        lowerBytes: UnsafeBufferPointer<UInt8>,
        startingAt start: Int,
        maxLength: Int = 16,
        minLength: Int = 4,
        eligibleLengthMask: UInt32 = .max,
        limit: Int = 2,
        _ body: (_ length: Int, _ hits: [(entry: LexiconEntry, penalty: Double)]) -> Void
    ) {
        let effectiveMin = max(minLength, 4)
        let avail = min(rawBytes.count, lowerBytes.count) - start
        let effectiveMax = min(avail, min(maxLength, 31))
        guard limit > 0, start >= 0, effectiveMax >= effectiveMin, eligibleLengthMask != 0 else { return }

        var allUpper = true
        var activeMask: UInt32 = 0
        var scanMax = 0
        for k in 0..<effectiveMax {
            let b = rawBytes[start + k]
            let ok = (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || (b >= 48 && b <= 57) || b == 45 || b == 95 || b == 46
            if !ok { break }
            if b < 65 || b > 90 { allUpper = false }
            let elen = k + 1
            if elen >= effectiveMin && !allUpper && (eligibleLengthMask & (UInt32(1) << UInt32(elen))) != 0 {
                activeMask |= (UInt32(1) << UInt32(elen))
                scanMax = elen
            }
        }
        guard activeMask != 0 else { return }

        withExtendedLifetime(mappedStorage) {
            let base = basePtr
            let enUnits = base.advanced(by: enDatOff)
            let symUnits = base.advanced(by: symDatOff)
            let strideLen = scanMax + 1

            withUnsafeTemporaryAllocation(of: UInt32.self, capacity: strideLen * 4) { buf in
                let enPosBase = 0
                let enUnitBase = strideLen
                let symPosBase = strideLen * 2
                let symUnitBase = strideLen * 3

                // 1. Single prefix walk on enUnits; cache states and exclude lengths with exact English hits.
                var failEnIdx = -1
                if enDatN > 0 {
                    var pos: UInt32 = 0
                    var unit = Self.u32(enUnits, 0)
                    buf[enPosBase] = pos
                    buf[enUnitBase] = unit
                    failEnIdx = scanMax
                    for k in 0..<scanMax {
                        guard let next = Self.datStep(enUnits, unitCount: enDatN, pos: pos, unit: unit, byte: lowerBytes[start + k]) else {
                            failEnIdx = k
                            break
                        }
                        pos = next.pos
                        unit = next.unit
                        buf[enPosBase + k + 1] = pos
                        buf[enUnitBase + k + 1] = unit
                        let elen = k + 1
                        if elen >= effectiveMin && (activeMask & (UInt32(1) << UInt32(elen))) != 0 {
                            if let exVal = Self.datLeafValue(enUnits, unitCount: enDatN, pos: pos, unit: unit),
                               hasExactEnglishEntry(val: exVal, base: base) {
                                activeMask &= ~(UInt32(1) << UInt32(elen))
                            }
                        }
                    }
                }
                guard activeMask != 0 else { return }
                let activeMax = 31 - activeMask.leadingZeroBitCount

                // 2. Single prefix walk on symUnits up to activeMax.
                var failSymIdx = -1
                if symDatN > 0 {
                    var pos: UInt32 = 0
                    var unit = Self.u32(symUnits, 0)
                    buf[symPosBase] = pos
                    buf[symUnitBase] = unit
                    failSymIdx = activeMax
                    for k in 0..<activeMax {
                        guard let next = Self.datStep(symUnits, unitCount: symDatN, pos: pos, unit: unit, byte: lowerBytes[start + k]) else {
                            failSymIdx = k
                            break
                        }
                        pos = next.pos
                        unit = next.unit
                        buf[symPosBase + k + 1] = pos
                        buf[symUnitBase + k + 1] = unit
                    }
                }

                var perLenCandidates = Array(repeating: Set<UInt32>(), count: activeMax + 1)

                @inline(__always) func addEnLeaf(_ val: UInt32, toLen elen: Int) {
                    let poolOff = Int(val & 0x3F_FFFF), cnt = min(Int((val >> 22) & 0x1FF), enEntryCount - poolOff)
                    for i in 0..<max(0, cnt) { perLenCandidates[elen].insert(UInt32(poolOff + i)) }
                }
                @inline(__always) func addSymLeaf(_ val: UInt32, toLen elen: Int) {
                    let bOff = Int(val & 0xFF_FFFF), cnt = min(Int((val >> 24) & 0x7F), symBktN - bOff)
                    for i in 0..<max(0, cnt) {
                        let idx = Self.u32(base, symBktOff + (bOff + i) * 4)
                        if idx != Self.emptyIndex && Int(idx) < enEntryCount {
                            perLenCandidates[elen].insert(idx)
                        }
                    }
                }

                // 3. Direct prefix-cache reuse: un-deleted symUnits[elen] and delete-last-char (delPos == elen - 1).
                for elen in effectiveMin...activeMax {
                    guard (activeMask & (UInt32(1) << UInt32(elen))) != 0 else { continue }
                    if elen <= failSymIdx,
                       let val = Self.datLeafValue(symUnits, unitCount: symDatN, pos: buf[symPosBase + elen], unit: buf[symUnitBase + elen]) {
                        addSymLeaf(val, toLen: elen)
                    }
                    let prev = elen - 1
                    if prev <= failEnIdx,
                       let val = Self.datLeafValue(enUnits, unitCount: enDatN, pos: buf[enPosBase + prev], unit: buf[enUnitBase + prev]) {
                        addEnLeaf(val, toLen: elen)
                    }
                    if prev <= failSymIdx,
                       let val = Self.datLeafValue(symUnits, unitCount: symDatN, pos: buf[symPosBase + prev], unit: buf[symUnitBase + prev]) {
                        addSymLeaf(val, toLen: elen)
                    }
                }

                // 4. Incremental delete-1 suffix stepping on enUnits for delPos < activeMax - 1.
                if failEnIdx >= 0 {
                    let maxDelEn = min(activeMax - 1, failEnIdx + 1)
                    for delPos in 0..<maxDelEn {
                        var pos = buf[enPosBase + delPos]
                        var unit = buf[enUnitBase + delPos]
                        for k in (delPos + 1)..<activeMax {
                            guard let next = Self.datStep(enUnits, unitCount: enDatN, pos: pos, unit: unit, byte: lowerBytes[start + k]) else {
                                break
                            }
                            pos = next.pos
                            unit = next.unit
                            let elen = k + 1
                            if elen >= effectiveMin && (activeMask & (UInt32(1) << UInt32(elen))) != 0,
                               let val = Self.datLeafValue(enUnits, unitCount: enDatN, pos: pos, unit: unit) {
                                addEnLeaf(val, toLen: elen)
                            }
                        }
                    }
                }

                // 5. Incremental delete-1 suffix stepping on symUnits for delPos < activeMax - 1.
                if failSymIdx >= 0 {
                    let maxDelSym = min(activeMax - 1, failSymIdx + 1)
                    for delPos in 0..<maxDelSym {
                        var pos = buf[symPosBase + delPos]
                        var unit = buf[symUnitBase + delPos]
                        for k in (delPos + 1)..<activeMax {
                            guard let next = Self.datStep(symUnits, unitCount: symDatN, pos: pos, unit: unit, byte: lowerBytes[start + k]) else {
                                break
                            }
                            pos = next.pos
                            unit = next.unit
                            let elen = k + 1
                            if elen >= effectiveMin && (activeMask & (UInt32(1) << UInt32(elen))) != 0,
                               let val = Self.datLeafValue(symUnits, unitCount: symDatN, pos: pos, unit: unit) {
                                addSymLeaf(val, toLen: elen)
                            }
                        }
                    }
                }

                // 6. Score, sort, and emit hits per eligible length.
                let blobBase = base.assumingMemoryBound(to: UInt8.self).advanced(by: blobOff)
                for elen in effectiveMin...activeMax {
                    guard (activeMask & (UInt32(1) << UInt32(elen))) != 0 else { continue }
                    let candSet = perLenCandidates[elen]
                    guard !candSet.isEmpty else { continue }
                    let querySlice = UnsafeBufferPointer(rebasing: lowerBytes[start..<(start + elen)])
                    let hits = scoreFuzzyCandidates(candSet, queryBuf: querySlice, limit: limit, base: base, blobBase: blobBase)
                    if !hits.isEmpty {
                        body(elen, hits)
                    }
                }
            }
        }
    }

    func lookupEnglishFuzzyNormalized(lowerBuf queryBuf: UnsafeBufferPointer<UInt8>, limit: Int) -> [(entry: LexiconEntry, penalty: Double)] {
        let qLen = queryBuf.count
        guard qLen >= 4 else { return [] }
        return withExtendedLifetime(mappedStorage) {
            let base = basePtr
            let enUnits = base.advanced(by: enDatOff)
            let symUnits = base.advanced(by: symDatOff)
            let strideLen = qLen + 1

            return withUnsafeTemporaryAllocation(of: UInt32.self, capacity: strideLen * 4) { buf in
                let enPosBase = 0
                let enUnitBase = strideLen
                let symPosBase = strideLen * 2
                let symUnitBase = strideLen * 3

                // 1. Prefix walk on enUnits; abort immediately if exact English match exists.
                var failEnIdx = -1
                if enDatN > 0 {
                    var pos: UInt32 = 0
                    var unit = Self.u32(enUnits, 0)
                    buf[enPosBase] = pos
                    buf[enUnitBase] = unit
                    failEnIdx = qLen
                    for k in 0..<qLen {
                        guard let next = Self.datStep(enUnits, unitCount: enDatN, pos: pos, unit: unit, byte: queryBuf[k]) else {
                            failEnIdx = k
                            break
                        }
                        pos = next.pos
                        unit = next.unit
                        buf[enPosBase + k + 1] = pos
                        buf[enUnitBase + k + 1] = unit
                    }
                    if failEnIdx == qLen,
                       let exVal = Self.datLeafValue(enUnits, unitCount: enDatN, pos: buf[enPosBase + qLen], unit: buf[enUnitBase + qLen]),
                       hasExactEnglishEntry(val: exVal, base: base) {
                        return []
                    }
                }

                // 2. Prefix walk on symUnits.
                var failSymIdx = -1
                if symDatN > 0 {
                    var pos: UInt32 = 0
                    var unit = Self.u32(symUnits, 0)
                    buf[symPosBase] = pos
                    buf[symUnitBase] = unit
                    failSymIdx = qLen
                    for k in 0..<qLen {
                        guard let next = Self.datStep(symUnits, unitCount: symDatN, pos: pos, unit: unit, byte: queryBuf[k]) else {
                            failSymIdx = k
                            break
                        }
                        pos = next.pos
                        unit = next.unit
                        buf[symPosBase + k + 1] = pos
                        buf[symUnitBase + k + 1] = unit
                    }
                }

                var candidates = Set<UInt32>()

                @inline(__always) func addEnLeaf(_ val: UInt32) {
                    let poolOff = Int(val & 0x3F_FFFF), cnt = min(Int((val >> 22) & 0x1FF), enEntryCount - poolOff)
                    for i in 0..<max(0, cnt) { candidates.insert(UInt32(poolOff + i)) }
                }
                @inline(__always) func addSymLeaf(_ val: UInt32) {
                    let bOff = Int(val & 0xFF_FFFF), cnt = min(Int((val >> 24) & 0x7F), symBktN - bOff)
                    for i in 0..<max(0, cnt) {
                        let idx = Self.u32(base, symBktOff + (bOff + i) * 4)
                        if idx != Self.emptyIndex && Int(idx) < enEntryCount {
                            candidates.insert(idx)
                        }
                    }
                }

                // Un-deleted symUnits probe.
                if failSymIdx == qLen,
                   let val = Self.datLeafValue(symUnits, unitCount: symDatN, pos: buf[symPosBase + qLen], unit: buf[symUnitBase + qLen]) {
                    addSymLeaf(val)
                }

                // Delete-1 probes on enUnits (with prefix reuse & early break).
                if failEnIdx >= 0 {
                    let maxDelEn = min(qLen, failEnIdx + 1)
                    for delPos in 0..<maxDelEn {
                        var pos = buf[enPosBase + delPos]
                        var unit = buf[enUnitBase + delPos]
                        var alive = true
                        if delPos + 1 < qLen {
                            for k in (delPos + 1)..<qLen {
                                guard let next = Self.datStep(enUnits, unitCount: enDatN, pos: pos, unit: unit, byte: queryBuf[k]) else {
                                    alive = false
                                    break
                                }
                                pos = next.pos
                                unit = next.unit
                            }
                        }
                        if alive, let val = Self.datLeafValue(enUnits, unitCount: enDatN, pos: pos, unit: unit) {
                            addEnLeaf(val)
                        }
                    }
                }

                // Delete-1 probes on symUnits (with prefix reuse & early break).
                if failSymIdx >= 0 {
                    let maxDelSym = min(qLen, failSymIdx + 1)
                    for delPos in 0..<maxDelSym {
                        var pos = buf[symPosBase + delPos]
                        var unit = buf[symUnitBase + delPos]
                        var alive = true
                        if delPos + 1 < qLen {
                            for k in (delPos + 1)..<qLen {
                                guard let next = Self.datStep(symUnits, unitCount: symDatN, pos: pos, unit: unit, byte: queryBuf[k]) else {
                                    alive = false
                                    break
                                }
                                pos = next.pos
                                unit = next.unit
                            }
                        }
                        if alive, let val = Self.datLeafValue(symUnits, unitCount: symDatN, pos: pos, unit: unit) {
                            addSymLeaf(val)
                        }
                    }
                }

                let blobBase = base.assumingMemoryBound(to: UInt8.self).advanced(by: blobOff)
                return scoreFuzzyCandidates(candidates, queryBuf: queryBuf, limit: limit, base: base, blobBase: blobBase)
            }
        }
    }

    @inline(__always)
    private func hasExactEnglishEntry(val: UInt32, base: UnsafeRawPointer) -> Bool {
        let poolOff = Int(val & 0x3F_FFFF), cnt = min(Int((val >> 22) & 0x1FF), enEntryCount - poolOff)
        for i in 0..<max(0, cnt) {
            let hit = Self.readEntry(base: base, poolOffset: enPoolOff, index: poolOff + i)
            if hit.flags.contains(.isEnglish) && !hit.flags.contains(.isMixedCnEn) { return true }
        }
        return false
    }

    private func scoreFuzzyCandidates(
        _ candidates: Set<UInt32>,
        queryBuf: UnsafeBufferPointer<UInt8>,
        limit: Int,
        base: UnsafeRawPointer,
        blobBase: UnsafePointer<UInt8>
    ) -> [(entry: LexiconEntry, penalty: Double)] {
        guard !candidates.isEmpty else { return [] }
        let qLen = queryBuf.count
        var scored: [(hit: PackedLexiconHit, penalty: Double, total: Double)] = []
        scored.reserveCapacity(min(candidates.count, 8))
        for idx in candidates {
            guard idx != Self.emptyIndex, Int(idx) < enEntryCount else { continue }
            let hit = Self.readEntry(base: base, poolOffset: enPoolOff, index: Int(idx))
            guard hit.flags.contains(.isEnglish), !hit.flags.contains(.isMixedCnEn) else { continue }
            let tOff = Int(hit.textOffset), tLen = Int(hit.textLen)
            guard tLen > 0, tOff + tLen <= blobLen, abs(qLen - tLen) <= 1,
                  let pen = Self.classifySingleEditPenalty(typed: queryBuf, intended: UnsafeBufferPointer(start: blobBase.advanced(by: tOff), count: tLen)) else { continue }
            scored.append((hit, pen, hit.score + pen))
        }
        guard !scored.isEmpty else { return [] }
        scored.sort {
            if abs($0.total - $1.total) > 1e-9 { return $0.total > $1.total }
            return decodeString(offset: $0.hit.textOffset, length: $0.hit.textLen) < decodeString(offset: $1.hit.textOffset, length: $1.hit.textLen)
        }
        return scored.prefix(limit).map { (entry(from: $0.hit), $0.penalty) }
    }


    @inline(__always)
    static func datStep(_ units: UnsafeRawPointer, unitCount: Int, pos: UInt32, unit: UInt32, byte rawB: UInt8) -> (pos: UInt32, unit: UInt32)? {
        let b = lowerASCII(rawB)
        guard b != 0 else { return nil }
        let nextPos = pos ^ daOffset(unit) ^ UInt32(b)
        guard Int(nextPos) < unitCount else { return nil }
        let nextUnit = u32(units, Int(nextPos) * 4)
        guard (nextUnit & 0x8000_00FF) == UInt32(b) else { return nil }
        return (nextPos, nextUnit)
    }

    @inline(__always)
    static func datLeafValue(_ units: UnsafeRawPointer, unitCount: Int, pos: UInt32, unit: UInt32) -> UInt32? {
        guard ((unit >> 8) & 1) == 1 else { return nil }
        let leafPos = pos ^ daOffset(unit)
        guard Int(leafPos) < unitCount else { return nil }
        let leaf = u32(units, Int(leafPos) * 4)
        return (leaf & 0x8000_0000) != 0 ? (leaf & 0x7FFF_FFFF) : nil
    }

}

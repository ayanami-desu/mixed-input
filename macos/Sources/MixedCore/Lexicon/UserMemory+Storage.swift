import Foundation

extension UserMemory {
    // MARK: - Private Storage, Compaction & Length-Mask Helpers (Must hold `mutationLock`)

    struct BaseLayerStats {
        var freqCodeCount = 0
        var phraseCodeCount = 0
        var marginCodeCount = 0
        var forgottenCount = 0
        var userCodeLengthCounts = [Int](repeating: 0, count: 32)
        var marginCodeLengthCounts = [Int](repeating: 0, count: 32)
        var userCodeLengthMask: UInt32 = 0
        var marginCodeLengthMask: UInt32 = 0
    }

    static func buildBaseLayer(
        from loaded: SQLitePersistenceEngine.LoadedData,
        validator: PhoneticValidator
    ) -> UserMemoryBaseLayer {
        var freq: [String: [String: UserFreqRecord]] = [:]
        freq.reserveCapacity(loaded.freq.count)
        for (code, map) in loaded.freq where !map.isEmpty {
            freq[code] = map
        }
        var marginsByCode: [String: [UserMemorySnapshot.MarginKey: UserMemorySnapshot.MarginRecord]] = [:]
        for (key, rec) in loaded.margins {
            marginsByCode[key.rawCode, default: [:]][key] = rec
        }
        let phrases = buildUserPhrases(from: freq, forgotten: loaded.forgotten, validator: validator)
        return UserMemoryBaseLayer(
            userFreqByCode: freq,
            userPhrasesByCode: phrases,
            marginsByCode: marginsByCode,
            forgottenTimestamps: loaded.forgotten
        )
    }

    static func computeStats(from base: UserMemoryBaseLayer) -> BaseLayerStats {
        var stats = BaseLayerStats()
        stats.freqCodeCount = base.userFreqByCode.count
        stats.phraseCodeCount = base.userPhrasesByCode.count
        stats.marginCodeCount = base.marginsByCode.count
        stats.forgottenCount = base.forgottenTimestamps.count

        for code in base.userFreqByCode.keys {
            let b = min(code.utf8.count, 31)
            if stats.userCodeLengthCounts[b] == 0 { stats.userCodeLengthMask |= (1 &<< UInt32(b)) }
            stats.userCodeLengthCounts[b] += 1
        }
        for code in base.userPhrasesByCode.keys {
            let b = min(code.utf8.count, 31)
            if stats.userCodeLengthCounts[b] == 0 { stats.userCodeLengthMask |= (1 &<< UInt32(b)) }
            stats.userCodeLengthCounts[b] += 1
        }
        for k in base.forgottenTimestamps.keys {
            let b = min(k.rawCode.utf8.count, 31)
            if stats.userCodeLengthCounts[b] == 0 { stats.userCodeLengthMask |= (1 &<< UInt32(b)) }
            stats.userCodeLengthCounts[b] += 1
        }
        for code in base.marginsByCode.keys {
            let b = min(code.utf8.count, 31)
            if stats.marginCodeLengthCounts[b] == 0 { stats.marginCodeLengthMask |= (1 &<< UInt32(b)) }
            stats.marginCodeLengthCounts[b] += 1
        }
        return stats
    }

    func rebuildCountersFromBaseLocked() {
        let stats = Self.computeStats(from: baseLayer)
        freqCodeCount = stats.freqCodeCount
        phraseCodeCount = stats.phraseCodeCount
        marginCodeCount = stats.marginCodeCount
        forgottenCount = stats.forgottenCount
        userCodeLengthCounts = stats.userCodeLengthCounts
        marginCodeLengthCounts = stats.marginCodeLengthCounts
        userCodeLengthMask = stats.userCodeLengthMask
        marginCodeLengthMask = stats.marginCodeLengthMask
    }

    @inline(__always)
    private func incrementUserCodeLengthLocked(_ code: String) {
        let b = min(code.utf8.count, 31)
        if userCodeLengthCounts[b] == 0 { userCodeLengthMask |= (1 &<< UInt32(b)) }
        userCodeLengthCounts[b] += 1
    }

    @inline(__always)
    private func decrementUserCodeLengthLocked(_ code: String) {
        let b = min(code.utf8.count, 31)
        let next = max(0, userCodeLengthCounts[b] - 1)
        userCodeLengthCounts[b] = next
        if next == 0 { userCodeLengthMask &= ~(1 &<< UInt32(b)) }
    }

    @inline(__always)
    private func incrementMarginCodeLengthLocked(_ code: String) {
        let b = min(code.utf8.count, 31)
        if marginCodeLengthCounts[b] == 0 { marginCodeLengthMask |= (1 &<< UInt32(b)) }
        marginCodeLengthCounts[b] += 1
    }

    @inline(__always)
    private func decrementMarginCodeLengthLocked(_ code: String) {
        let b = min(code.utf8.count, 31)
        let next = max(0, marginCodeLengthCounts[b] - 1)
        marginCodeLengthCounts[b] = next
        if next == 0 { marginCodeLengthMask &= ~(1 &<< UInt32(b)) }
    }

    func currentFreqBucketLocked(for rawCode: String) -> [String: UserFreqRecord] {
        switch deltaLayer.freqByCode[rawCode] {
        case .value(let map): return map
        case .tombstone: return [:]
        case nil: return baseLayer.userFreqByCode[rawCode] ?? [:]
        }
    }

    func setFreqBucketLocked(_ map: [String: UserFreqRecord], for rawCode: String) {
        let wasPresent: Bool = switch deltaLayer.freqByCode[rawCode] {
        case .value: true
        case .tombstone: false
        case nil: baseLayer.userFreqByCode[rawCode] != nil
        }
        let isPresent = !map.isEmpty
        if isPresent {
            deltaLayer.freqByCode[rawCode] = .value(map)
        } else if baseLayer.userFreqByCode[rawCode] != nil {
            deltaLayer.freqByCode[rawCode] = .tombstone
        } else {
            deltaLayer.freqByCode.removeValue(forKey: rawCode)
        }
        if !wasPresent && isPresent {
            freqCodeCount += 1
            incrementUserCodeLengthLocked(rawCode)
        } else if wasPresent && !isPresent {
            freqCodeCount = max(0, freqCodeCount - 1)
            decrementUserCodeLengthLocked(rawCode)
        }
    }

    func currentPhraseBucketLocked(for rawCode: String) -> [LexiconEntry] {
        switch deltaLayer.phrasesByCode[rawCode] {
        case .value(let list): return list
        case .tombstone: return []
        case nil: return baseLayer.userPhrasesByCode[rawCode] ?? []
        }
    }

    func setPhraseBucketLocked(_ list: [LexiconEntry], for rawCode: String) {
        let wasPresent: Bool = switch deltaLayer.phrasesByCode[rawCode] {
        case .value: true
        case .tombstone: false
        case nil: baseLayer.userPhrasesByCode[rawCode] != nil
        }
        let isPresent = !list.isEmpty
        if isPresent {
            deltaLayer.phrasesByCode[rawCode] = .value(list)
            if rawCode.count >= 2 {
                let prefix = String(rawCode.dropLast())
                var codes = deltaLayer.phraseCodesByPrefix[prefix] ?? []
                if !codes.contains(rawCode) {
                    codes.append(rawCode)
                    deltaLayer.phraseCodesByPrefix[prefix] = codes
                }
            }
        } else {
            if baseLayer.userPhrasesByCode[rawCode] != nil {
                deltaLayer.phrasesByCode[rawCode] = .tombstone
            } else {
                deltaLayer.phrasesByCode.removeValue(forKey: rawCode)
            }
            if rawCode.count >= 2 {
                let prefix = String(rawCode.dropLast())
                if var codes = deltaLayer.phraseCodesByPrefix[prefix] {
                    codes.removeAll { $0 == rawCode }
                    deltaLayer.phraseCodesByPrefix[prefix] = codes.isEmpty ? nil : codes
                }
            }
        }
        if !wasPresent && isPresent {
            phraseCodeCount += 1
            incrementUserCodeLengthLocked(rawCode)
        } else if wasPresent && !isPresent {
            phraseCodeCount = max(0, phraseCodeCount - 1)
            decrementUserCodeLengthLocked(rawCode)
        }
    }

    func currentMarginBucketLocked(for rawCode: String) -> [UserMemorySnapshot.MarginKey: UserMemorySnapshot.MarginRecord] {
        switch deltaLayer.marginsByCode[rawCode] {
        case .value(let map): return map
        case .tombstone: return [:]
        case nil: return baseLayer.marginsByCode[rawCode] ?? [:]
        }
    }

    func setMarginBucketLocked(_ map: [UserMemorySnapshot.MarginKey: UserMemorySnapshot.MarginRecord], for rawCode: String) {
        let wasPresent: Bool = switch deltaLayer.marginsByCode[rawCode] {
        case .value: true
        case .tombstone: false
        case nil: baseLayer.marginsByCode[rawCode] != nil
        }
        let isPresent = !map.isEmpty
        if isPresent {
            deltaLayer.marginsByCode[rawCode] = .value(map)
        } else if baseLayer.marginsByCode[rawCode] != nil {
            deltaLayer.marginsByCode[rawCode] = .tombstone
        } else {
            deltaLayer.marginsByCode.removeValue(forKey: rawCode)
        }
        if !wasPresent && isPresent {
            marginCodeCount += 1
            incrementMarginCodeLengthLocked(rawCode)
        } else if wasPresent && !isPresent {
            marginCodeCount = max(0, marginCodeCount - 1)
            decrementMarginCodeLengthLocked(rawCode)
        }
    }

    @discardableResult
    func setForgottenLocked(_ ts: Int64?, for key: UserMemorySnapshot.ForgottenKey) -> Bool {
        let wasPresent: Bool = switch deltaLayer.forgotten[key] {
        case .value: true
        case .tombstone: false
        case nil: baseLayer.forgottenTimestamps[key] != nil
        }
        let isPresent = (ts != nil)
        if let ts {
            deltaLayer.forgotten[key] = .value(ts)
        } else if baseLayer.forgottenTimestamps[key] != nil {
            deltaLayer.forgotten[key] = .tombstone
        } else {
            deltaLayer.forgotten.removeValue(forKey: key)
        }
        if !wasPresent && isPresent {
            forgottenCount += 1
            incrementUserCodeLengthLocked(key.rawCode)
        } else if wasPresent && !isPresent {
            forgottenCount = max(0, forgottenCount - 1)
            decrementUserCodeLengthLocked(key.rawCode)
        }
        return wasPresent
    }

    func maybeCompactDeltaLocked() {
        if deltaLayer.dirtyKeyCount >= compactionThreshold {
            compactDeltaLocked()
        }
    }

    func compactDeltaLocked() {
        guard !deltaLayer.isEmpty else { return }

        var nextFreq = baseLayer.userFreqByCode
        for (code, entry) in deltaLayer.freqByCode {
            switch entry {
            case .value(let map): nextFreq[code] = map
            case .tombstone: nextFreq.removeValue(forKey: code)
            }
        }

        var nextPhrases = baseLayer.userPhrasesByCode
        for (code, entry) in deltaLayer.phrasesByCode {
            switch entry {
            case .value(let list): nextPhrases[code] = list
            case .tombstone: nextPhrases.removeValue(forKey: code)
            }
        }

        var nextMargins = baseLayer.marginsByCode
        for (code, entry) in deltaLayer.marginsByCode {
            switch entry {
            case .value(let map): nextMargins[code] = map
            case .tombstone: nextMargins.removeValue(forKey: code)
            }
        }

        var nextForgotten = baseLayer.forgottenTimestamps
        for (key, entry) in deltaLayer.forgotten {
            switch entry {
            case .value(let ts): nextForgotten[key] = ts
            case .tombstone: nextForgotten.removeValue(forKey: key)
            }
        }

        let nextPhraseCodesByPrefix = deltaLayer.phrasesByCode.isEmpty
            ? baseLayer.userPhraseCodesByPrefix
            : UserMemorySnapshot.buildUserPhraseCodesByPrefix(from: nextPhrases)

        baseLayer = UserMemoryBaseLayer(
            userFreqByCode: nextFreq,
            userPhrasesByCode: nextPhrases,
            userPhraseCodesByPrefix: nextPhraseCodesByPrefix,
            marginsByCode: nextMargins,
            forgottenTimestamps: nextForgotten
        )
        deltaLayer = UserMemoryDeltaLayer()
    }

}

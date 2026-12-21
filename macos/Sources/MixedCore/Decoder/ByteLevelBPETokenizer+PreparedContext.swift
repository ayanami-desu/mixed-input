import Foundation

extension ByteLevelBPETokenizer {
    /// Pre-tokenize `text` into a reusable `PreparedContext`, freezing all stage-0 pieces except the
    /// last two into `stablePrefixIDs` and keeping the trailing two stage-0 pieces as `boundaryTail`.
    public func prepareContext(for text: String) -> PreparedContext {
        guard !text.isEmpty else {
            return PreparedContext(fullTokenIDs: [], stablePrefixIDs: [], boundaryTail: "")
        }

        let stage0Pieces = splitSingleStage([text], using: splitStages[0])
        if stage0Pieces.count <= 2 {
            let finalPieces = splitPieces(stage0Pieces, fromStage: 1)
            let fullIDs = encodePieces(finalPieces)
            return PreparedContext(
                fullTokenIDs: fullIDs,
                stablePrefixIDs: [],
                boundaryTail: text
            )
        }

        let splitIdx = stage0Pieces.count - 2
        let prefixStage0 = Array(stage0Pieces[..<splitIdx])
        let tailStage0 = Array(stage0Pieces[splitIdx...])
        let boundaryTail = tailStage0.joined()

        let prefixFinalPieces = splitPieces(prefixStage0, fromStage: 1)
        let tailFinalPieces = splitPieces(tailStage0, fromStage: 1)

        var combinedPieces: [String] = []
        combinedPieces.reserveCapacity(prefixFinalPieces.count + tailFinalPieces.count)
        combinedPieces.append(contentsOf: prefixFinalPieces)
        combinedPieces.append(contentsOf: tailFinalPieces)

        let (stablePrefixIDs, fullTokenIDs) = encodePiecesSplitting(
            combinedPieces,
            prefixPieceCount: prefixFinalPieces.count
        )
        return PreparedContext(
            fullTokenIDs: fullTokenIDs,
            stablePrefixIDs: stablePrefixIDs,
            boundaryTail: boundaryTail
        )
    }

    /// Incrementally encode `candidate` appended to a pre-tokenized `PreparedContext`.
    /// Produces token IDs bit-for-bit identical to `encode(contextText + candidate).dropFirst(dropLeadingCount)`
    /// while only running pre-tokenization and BPE on `context.boundaryTail + candidate` and without
    /// polluting `fullStringCache`.
    public func encode(
        candidate: String,
        appendingTo context: PreparedContext,
        dropLeadingCount: Int = 0
    ) -> [Int32] {
        let drop = max(0, dropLeadingCount)
        if candidate.isEmpty {
            if drop == 0 {
                return context.fullTokenIDs
            }
            if drop >= context.fullTokenIDs.count {
                return []
            }
            return Array(context.fullTokenIDs.dropFirst(drop))
        }

        let tailText = context.boundaryTail + candidate
        let tailPieces = splitPieces([tailText], fromStage: 0)
        let tailIDs = encodePieces(tailPieces)

        let prefixCount = context.stablePrefixIDs.count
        if drop == 0 {
            if prefixCount == 0 {
                return tailIDs
            }
            var result: [Int32] = []
            result.reserveCapacity(prefixCount + tailIDs.count)
            result.append(contentsOf: context.stablePrefixIDs)
            result.append(contentsOf: tailIDs)
            return result
        }

        if drop < prefixCount {
            let keptPrefix = context.stablePrefixIDs[drop...]
            var result: [Int32] = []
            result.reserveCapacity(keptPrefix.count + tailIDs.count)
            result.append(contentsOf: keptPrefix)
            result.append(contentsOf: tailIDs)
            return result
        }

        if drop == prefixCount {
            return tailIDs
        }

        let tailDrop = drop - prefixCount
        if tailDrop >= tailIDs.count {
            return []
        }
        return Array(tailIDs.dropFirst(tailDrop))
    }

    func splitSingleStage(_ pieces: [String], using stageRegex: NSRegularExpression) -> [String] {
        var nextPieces: [String] = []
        nextPieces.reserveCapacity(pieces.count * 2)
        for piece in pieces {
            let nsPiece = piece as NSString
            let fullLen = nsPiece.length
            guard fullLen > 0 else { continue }
            let matches = stageRegex.matches(in: piece, options: [], range: NSRange(location: 0, length: fullLen))
            if matches.isEmpty {
                nextPieces.append(piece)
                continue
            }
            var cursor = 0
            for m in matches {
                if m.range.location > cursor {
                    nextPieces.append(nsPiece.substring(with: NSRange(location: cursor, length: m.range.location - cursor)))
                }
                if m.range.length > 0 {
                    nextPieces.append(nsPiece.substring(with: m.range))
                }
                cursor = m.range.location + m.range.length
            }
            if cursor < fullLen {
                nextPieces.append(nsPiece.substring(with: NSRange(location: cursor, length: fullLen - cursor)))
            }
        }
        return nextPieces
    }

    func splitPieces(_ initialPieces: [String], fromStage startStage: Int) -> [String] {
        guard startStage < splitStages.count else { return initialPieces }
        var pieces = initialPieces
        for stageIdx in startStage..<splitStages.count {
            pieces = splitSingleStage(pieces, using: splitStages[stageIdx])
        }
        return pieces
    }

    func encodePieces(_ pieces: [String]) -> [Int32] {
        guard !pieces.isEmpty else { return [] }
        let resolved = resolvePieces(pieces)
        var totalTokens = 0
        for ids in resolved {
            totalTokens += ids.count
        }
        var result: [Int32] = []
        result.reserveCapacity(totalTokens)
        for ids in resolved {
            result.append(contentsOf: ids)
        }
        return result
    }

    private func encodePiecesSplitting(
        _ pieces: [String],
        prefixPieceCount: Int
    ) -> (prefix: [Int32], full: [Int32]) {
        guard !pieces.isEmpty else { return ([], []) }
        let resolved = resolvePieces(pieces)
        let clampedPrefix = min(max(0, prefixPieceCount), resolved.count)

        var prefixTokens = 0
        for i in 0..<clampedPrefix {
            prefixTokens += resolved[i].count
        }
        var tailTokens = 0
        for i in clampedPrefix..<resolved.count {
            tailTokens += resolved[i].count
        }

        var prefixIDs: [Int32] = []
        prefixIDs.reserveCapacity(prefixTokens)
        var fullIDs: [Int32] = []
        fullIDs.reserveCapacity(prefixTokens + tailTokens)

        for i in 0..<clampedPrefix {
            let ids = resolved[i]
            prefixIDs.append(contentsOf: ids)
            fullIDs.append(contentsOf: ids)
        }
        for i in clampedPrefix..<resolved.count {
            fullIDs.append(contentsOf: resolved[i])
        }
        return (prefixIDs, fullIDs)
    }

    private func resolvePieces(_ pieces: [String]) -> [[Int32]] {
        var resolved = Array<[Int32]?>(repeating: nil, count: pieces.count)
        var missIndices: [Int] = []

        withCacheLock {
            for i in 0..<pieces.count {
                if let hit = pieceCache[pieces[i]] {
                    resolved[i] = hit
                } else {
                    missIndices.append(i)
                }
            }
        }

        if !missIndices.isEmpty {
            var newlyEncoded: [String: [Int32]] = [:]
            newlyEncoded.reserveCapacity(missIndices.count)
            for idx in missIndices {
                let chunk = pieces[idx]
                if let existing = newlyEncoded[chunk] {
                    resolved[idx] = existing
                } else {
                    let ids = encodePreToken(chunk)
                    newlyEncoded[chunk] = ids
                    resolved[idx] = ids
                }
            }

            withCacheLock {
                if pieceCache.count + newlyEncoded.count > 4096 {
                    pieceCache.removeAll(keepingCapacity: true)
                }
                for (chunk, ids) in newlyEncoded {
                    pieceCache[chunk] = ids
                }
            }
        }

        return resolved.map { $0 ?? [] }
    }

    @inline(__always)
    private func withCacheLock<T>(_ body: () -> T) -> T {
        cacheLock.lock()
        _cacheLockAcquisitions &+= 1
        defer { cacheLock.unlock() }
        return body()
    }

    func cachedFull(for key: String) -> [Int32]? {
        withCacheLock {
            fullStringCache[key]
        }
    }

    func storeCachedFull(_ ids: [Int32], for key: String) {
        withCacheLock {
            if fullStringCache.count > 4096 {
                fullStringCache.removeAll(keepingCapacity: true)
            }
            fullStringCache[key] = ids
        }
    }

}

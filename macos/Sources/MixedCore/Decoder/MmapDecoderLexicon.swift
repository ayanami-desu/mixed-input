import CryptoKit
import Foundation

/// Zero-copy `mmap` reader and builder for `NeuralEngine`'s Stage-1 bigram table and reversed phrase trie (`MXDL01`).
///
/// Replaces the heap-allocated `[UInt32: Float]` bigram dictionary (~17 MB) and per-node `[UInt32: Int]`
/// `ReversedPhraseTrie` (~51 MB across 300K+ Swift dictionaries) with a single read-only memory-mapped binary:
/// - O(1) linear-probing open-addressing hash table for bigram log-probabilities (`8 B/slot`)
/// - Flat cache-local CSR reversed Unicode-scalar trie for length 2..7 suffix phrase bonuses (`12 B/node + 8 B/edge`)
///
/// Supports transparent SHA-256-keyed caching next to `~/Library/Caches/MixedInput/mmap_cache/` so existing
/// `G15L` `decoder_lexicon.bin` assets and `manifest.json` checksums remain untouched.
public final class MmapDecoderLexicon: @unchecked Sendable {
    private static let magic: UInt64 = 0x00_00_31_30_4C_44_58_4D // "MXDL01\0\0" little-endian
    private static let formatVersion: UInt32 = 1
    private static let headerSize = 96
    private static let bgSlotSize = 8
    private static let nodeSize = 12
    private static let edgeSize = 8
    private static let emptyBigramKey: UInt32 = 0xFFFF_FFFF

    private let mappedStorage: NSData
    private let basePtr: UnsafeRawPointer
    public let fileSize: Int
    public let defaultBgLP: Double
    public let bigramCapacity: Int
    public let nodeCount: Int
    public let edgeCount: Int
    private let bgOffset: Int
    private let nodesOffset: Int
    private let edgesOffset: Int

    /// Load a `MmapDecoderLexicon` from either a prebuilt `MXDL01` file or a source `G15L` `decoder_lexicon.bin`.
    /// When given a `G15L` file, checks for a SHA-256-verified `.mxdl` sibling or cache file first; on cache miss,
    /// builds the flat binary atomically into the cache directory and memory-maps it read-only.
    public static func load(from sourceURL: URL, cacheDirectory: URL? = nil) -> MmapDecoderLexicon? {
        guard FileManager.default.fileExists(atPath: sourceURL.path) else {
            return nil
        }

        // Fast path: source itself is already in MXDL01 format.
        if let direct = MmapDecoderLexicon(mappedURL: sourceURL, expectedSourceSHA256: nil) {
            return direct
        }

        guard let sourceData = try? NSData(contentsOf: sourceURL, options: .mappedIfSafe),
              sourceData.length >= 12 else {
            return nil
        }
        let shaBytes = sha256Bytes(of: sourceData)
        let shaHexPrefix = hexPrefix(shaBytes, byteCount: 8)

        // 1. Optional prebuilt sidecar `<stem>.mxdl` alongside `decoder_lexicon.bin`.
        let siblingURL = sourceURL.deletingPathExtension().appendingPathExtension("mxdl")
        if let sibling = MmapDecoderLexicon(mappedURL: siblingURL, expectedSourceSHA256: shaBytes) {
            return sibling
        }

        // 2. SHA-256-keyed mmap cache in ~/Library/Caches/MixedInput/mmap_cache (or caller override).
        let cacheDir = resolveCacheDirectory(override: cacheDirectory)
        let cacheFileName = "decoder_lexicon_\(shaHexPrefix).mxdl"
        let cacheURL = cacheDir.appendingPathComponent(cacheFileName)
        if let cached = MmapDecoderLexicon(mappedURL: cacheURL, expectedSourceSHA256: shaBytes) {
            return cached
        }

        // 3. Cache miss: compile G15L -> MXDL01 inside an autoreleasepool, persist atomically, and mmap.
        let builtData: Data? = autoreleasepool {
            buildMXDLData(fromG15L: sourceData, sourceSHA256: shaBytes)
        }
        guard let builtData else {
            return nil
        }

        if writeAtomically(builtData, to: cacheURL) {
            pruneStaleCacheFiles(in: cacheDir, prefix: "decoder_lexicon_", suffix: ".mxdl", keeping: cacheFileName)
            if let mapped = MmapDecoderLexicon(mappedURL: cacheURL, expectedSourceSHA256: shaBytes) {
                return mapped
            }
        }

        // Fallback if cache directory is read-only: wrap the compact flat buffer directly.
        return MmapDecoderLexicon(storage: builtData as NSData, expectedSourceSHA256: shaBytes)
    }

    private convenience init?(mappedURL: URL, expectedSourceSHA256: [UInt8]?) {
        guard let nsData = try? NSData(contentsOf: mappedURL, options: .mappedIfSafe),
              nsData.length >= Self.headerSize else {
            return nil
        }
        self.init(storage: nsData, expectedSourceSHA256: expectedSourceSHA256)
    }

    private init?(storage nsData: NSData, expectedSourceSHA256: [UInt8]?) {
        guard nsData.length >= Self.headerSize else { return nil }
        let b = nsData.bytes
        let magicVal = UInt64(littleEndian: b.loadUnaligned(fromByteOffset: 0, as: UInt64.self))
        let ver = UInt32(littleEndian: b.loadUnaligned(fromByteOffset: 8, as: UInt32.self))
        guard magicVal == Self.magic, ver == Self.formatVersion else { return nil }

        let defBgBits = UInt32(littleEndian: b.loadUnaligned(fromByteOffset: 16, as: UInt32.self))
        guard let bgCap = MmapBinaryBounds.exactInt(UInt32(littleEndian: b.loadUnaligned(fromByteOffset: 20, as: UInt32.self))),
              let nNodes = MmapBinaryBounds.exactInt(UInt32(littleEndian: b.loadUnaligned(fromByteOffset: 24, as: UInt32.self))),
              let nEdges = MmapBinaryBounds.exactInt(UInt32(littleEndian: b.loadUnaligned(fromByteOffset: 28, as: UInt32.self))),
              let bgOff = MmapBinaryBounds.exactOffset(UInt64(littleEndian: b.loadUnaligned(fromByteOffset: 32, as: UInt64.self))),
              let nodesOff = MmapBinaryBounds.exactOffset(UInt64(littleEndian: b.loadUnaligned(fromByteOffset: 40, as: UInt64.self))),
              let edgesOff = MmapBinaryBounds.exactOffset(UInt64(littleEndian: b.loadUnaligned(fromByteOffset: 48, as: UInt64.self))),
              let declaredSize = MmapBinaryBounds.exactOffset(UInt64(littleEndian: b.loadUnaligned(fromByteOffset: 56, as: UInt64.self))) else {
            return nil
        }

        guard declaredSize == nsData.length,
              bgCap == 0 || (bgCap > 0 && (bgCap & (bgCap - 1)) == 0),
              bgOff >= Self.headerSize, (bgOff & 7) == 0,
              (nodesOff & 7) == 0,
              (edgesOff & 7) == 0,
              MmapBinaryBounds.checkedSectionEnd(offset: bgOff, count: bgCap, elementSize: Self.bgSlotSize, limit: nodesOff) != nil,
              MmapBinaryBounds.checkedSectionEnd(offset: nodesOff, count: nNodes, elementSize: Self.nodeSize, limit: edgesOff) != nil,
              MmapBinaryBounds.checkedSectionEnd(offset: edgesOff, count: nEdges, elementSize: Self.edgeSize, limit: nsData.length) != nil else {
            return nil
        }

        if let expected = expectedSourceSHA256 {
            guard expected.count == 32 else { return nil }
            let hashPtr = b.advanced(by: 64).assumingMemoryBound(to: UInt8.self)
            for i in 0..<32 where hashPtr[i] != expected[i] {
                return nil
            }
        }

        self.mappedStorage = nsData
        self.basePtr = b
        self.fileSize = nsData.length
        self.defaultBgLP = Double(Float(bitPattern: defBgBits))
        self.bigramCapacity = bgCap
        self.nodeCount = nNodes
        self.edgeCount = nEdges
        self.bgOffset = bgOff
        self.nodesOffset = nodesOff
        self.edgesOffset = edgesOff
    }

    // MARK: - Zero-Copy Lookups

    @inline(__always)
    public func bigramLogProb(for key: UInt32) -> Float? {
        guard bigramCapacity > 0, key != Self.emptyBigramKey else { return nil }
        let mask = bigramCapacity - 1
        var slot = Int(Self.hash32(key)) & mask
        return withExtendedLifetime(mappedStorage) {
            let ptr = basePtr.advanced(by: bgOffset)
            var probes = 0
            while probes < bigramCapacity {
                let off = slot << 3
                let k = UInt32(littleEndian: ptr.loadUnaligned(fromByteOffset: off, as: UInt32.self))
                if k == key {
                    let vBits = UInt32(littleEndian: ptr.loadUnaligned(fromByteOffset: off + 4, as: UInt32.self))
                    return Float(bitPattern: vBits)
                }
                if k == Self.emptyBigramKey {
                    return nil
                }
                slot = (slot + 1) & mask
                probes += 1
            }
            return nil
        }
    }

    @inline(__always)
    func longestSuffixBonus(_ tail: NeuralEngine.TailScalars) -> Double {
        let n = Int(tail.count)
        guard n >= 2, nodeCount > 0 else { return 0.0 }
        return withExtendedLifetime(mappedStorage) {
            let nodesPtr = basePtr.advanced(by: nodesOffset)
            let edgesPtr = basePtr.advanced(by: edgesOffset)
            var cur = 0
            var best: Double = 0.0
            for off in 0..<n {
                let sc = tail.reversedAt(off)
                guard let nxt = findChild(node: cur, scalar: sc, nodesPtr: nodesPtr, edgesPtr: edgesPtr) else {
                    break
                }
                cur = nxt
                if off >= 1 {
                    let bBits = UInt32(littleEndian: nodesPtr.loadUnaligned(fromByteOffset: cur * Self.nodeSize + 8, as: UInt32.self))
                    let b = Float(bitPattern: bBits)
                    if !b.isNaN {
                        best = Double(b)
                    }
                }
            }
            return best
        }
    }

    /// Convenience helper for testing/inspection using a plain Swift String (checks suffix of up to last 7 scalars).
    public func longestSuffixBonus(of word: String) -> Double {
        var tail = NeuralEngine.TailScalars()
        for sc in word.unicodeScalars {
            tail.append(sc.value)
        }
        return longestSuffixBonus(tail)
    }

    @inline(__always)
    private func findChild(node: Int, scalar: UInt32, nodesPtr: UnsafeRawPointer, edgesPtr: UnsafeRawPointer) -> Int? {
        guard node >= 0, node < nodeCount else { return nil }
        let nOff = node * Self.nodeSize
        let start = Int(UInt32(littleEndian: nodesPtr.loadUnaligned(fromByteOffset: nOff, as: UInt32.self)))
        let count = Int(UInt32(littleEndian: nodesPtr.loadUnaligned(fromByteOffset: nOff + 4, as: UInt32.self)))
        guard count > 0, start >= 0, start + count <= edgeCount else { return nil }

        if count <= 8 {
            // Linear scan fits inside a single 64-byte L1 cache line.
            for idx in start..<(start + count) {
                let eOff = idx << 3
                let s = UInt32(littleEndian: edgesPtr.loadUnaligned(fromByteOffset: eOff, as: UInt32.self))
                if s == scalar {
                    let child = Int(UInt32(littleEndian: edgesPtr.loadUnaligned(fromByteOffset: eOff + 4, as: UInt32.self)))
                    return (child >= 0 && child < nodeCount) ? child : nil
                }
                if s > scalar { return nil }
            }
            return nil
        }

        var lo = start
        var hi = start + count - 1
        while lo <= hi {
            let mid = (lo + hi) >> 1
            let eOff = mid << 3
            let s = UInt32(littleEndian: edgesPtr.loadUnaligned(fromByteOffset: eOff, as: UInt32.self))
            if s == scalar {
                let child = Int(UInt32(littleEndian: edgesPtr.loadUnaligned(fromByteOffset: eOff + 4, as: UInt32.self)))
                return (child >= 0 && child < nodeCount) ? child : nil
            } else if s < scalar {
                lo = mid + 1
            } else {
                hi = mid - 1
            }
        }
        return nil
    }

    // MARK: - Deterministic Builder (G15L -> MXDL01)

    @inline(__always)
    private static func hash32(_ x: UInt32) -> UInt32 {
        var h = x
        h ^= h >> 16
        h &*= 0x85eb_ca6b
        h ^= h >> 13
        h &*= 0xc2b2_ae35
        h ^= h >> 16
        return h
    }

    private static func nextPowerOfTwo(_ n: Int) -> Int {
        var p = 1
        while p < n { p <<= 1 }
        return p
    }

    private static func align8(_ x: Int) -> Int {
        (x + 7) & ~7
    }

    private struct PhraseRecord {
        let scalarStart: Int32
        let scalarLen: UInt8
        let origIndex: Int32
        let bonusBits: UInt32
    }

    private struct RawNode {
        var childStart: UInt32 = 0
        var childCount: UInt32 = 0
        var bonusBits: UInt32 = Float.nan.bitPattern
    }

    private struct RawEdge {
        let scalar: UInt32
        let targetNode: UInt32
    }

    static func buildMXDLData(fromG15L sourceData: NSData, sourceSHA256: [UInt8]) -> Data? {
        guard sourceData.length >= 12, sourceSHA256.count == 32 else { return nil }
        let base = sourceData.bytes
        let totalLen = sourceData.length
        let bPtr = base.assumingMemoryBound(to: UInt8.self)
        guard bPtr[0] == UInt8(ascii: "G"),
              bPtr[1] == UInt8(ascii: "1"),
              bPtr[2] == UInt8(ascii: "5"),
              bPtr[3] == UInt8(ascii: "L") else {
            return nil
        }

        var off = 4
        let defBgBits = UInt32(littleEndian: base.loadUnaligned(fromByteOffset: off, as: UInt32.self))
        off += 4
        let nBg = Int(UInt32(littleEndian: base.loadUnaligned(fromByteOffset: off, as: UInt32.self)))
        off += 4

        let actualBgCount = min(nBg, max(0, (totalLen - off) / 8))
        let bgCap = actualBgCount > 0 ? nextPowerOfTwo(max(16, actualBgCount * 2)) : 0
        let bgMask = max(0, bgCap - 1)

        // Build open-addressing bigram table directly into flat arrays (last-write-wins on duplicate keys).
        var bgKeys = Array(repeating: emptyBigramKey, count: bgCap)
        var bgVals = Array(repeating: UInt32(0), count: bgCap)
        if bgCap > 0 {
            for _ in 0..<actualBgCount {
                let k = UInt32(littleEndian: base.loadUnaligned(fromByteOffset: off, as: UInt32.self))
                let vBits = UInt32(littleEndian: base.loadUnaligned(fromByteOffset: off + 4, as: UInt32.self))
                off += 8
                guard k != emptyBigramKey else { continue }
                var slot = Int(hash32(k)) & bgMask
                while true {
                    let cur = bgKeys[slot]
                    if cur == emptyBigramKey || cur == k {
                        bgKeys[slot] = k
                        bgVals[slot] = vBits
                        break
                    }
                    slot = (slot + 1) & bgMask
                }
            }
        }

        // Parse phrases into a flat reversed-scalar pool (zero per-phrase Swift String/Dictionary overhead).
        var flatScalars: [UInt32] = []
        var records: [PhraseRecord] = []
        if off + 4 <= totalLen {
            let nPh = Int(UInt32(littleEndian: base.loadUnaligned(fromByteOffset: off, as: UInt32.self)))
            off += 4
            flatScalars.reserveCapacity(nPh * 3)
            records.reserveCapacity(nPh)
            var tmpScalars: [UInt32] = []
            tmpScalars.reserveCapacity(8)
            for idx in 0..<nPh {
                guard off + 2 <= totalLen else { break }
                let blen = Int(UInt16(littleEndian: base.loadUnaligned(fromByteOffset: off, as: UInt16.self)))
                off += 2
                guard off + blen + 4 <= totalLen else { break }
                let slice = UnsafeBufferPointer(start: bPtr.advanced(by: off), count: blen)
                let word = String(decoding: slice, as: UTF8.self)
                off += blen
                let valBits = UInt32(littleEndian: base.loadUnaligned(fromByteOffset: off, as: UInt32.self))
                off += 4

                tmpScalars.removeAll(keepingCapacity: true)
                for sc in word.unicodeScalars {
                    tmpScalars.append(sc.value)
                    if tmpScalars.count > 7 { break }
                }
                guard tmpScalars.count >= 2 && tmpScalars.count <= 7 else { continue }
                let start = Int32(flatScalars.count)
                for sc in tmpScalars.reversed() {
                    flatScalars.append(sc)
                }
                records.append(PhraseRecord(
                    scalarStart: start,
                    scalarLen: UInt8(tmpScalars.count),
                    origIndex: Int32(idx),
                    bonusBits: valBits
                ))
            }
        }

        // Sort phrase records lexicographically by reversed scalars (tie-break origIndex ascending for last-write-wins).
        records.sort { a, b in
            let lenA = Int(a.scalarLen)
            let lenB = Int(b.scalarLen)
            let minLen = min(lenA, lenB)
            let offA = Int(a.scalarStart)
            let offB = Int(b.scalarStart)
            for k in 0..<minLen {
                let sa = flatScalars[offA + k]
                let sb = flatScalars[offB + k]
                if sa != sb { return sa < sb }
            }
            if lenA != lenB { return lenA < lenB }
            return a.origIndex < b.origIndex
        }

        // Build flat CSR ReversedPhraseTrie via single-pass BFS over contiguous sorted slices.
        var nodes: [RawNode] = []
        var edges: [RawEdge] = []
        if !records.isEmpty {
            nodes.reserveCapacity(records.count * 2)
            edges.reserveCapacity(records.count * 2)
            nodes.append(RawNode())

            struct QueueItem {
                let nodeIdx: Int
                let depth: Int
                let lo: Int
                let hi: Int
            }
            var queue: [QueueItem] = [QueueItem(nodeIdx: 0, depth: 0, lo: 0, hi: records.count)]
            queue.reserveCapacity(records.count * 2)
            var qHead = 0

            while qHead < queue.count {
                let item = queue[qHead]
                qHead += 1

                var cursor = item.lo
                while cursor < item.hi && Int(records[cursor].scalarLen) == item.depth {
                    nodes[item.nodeIdx].bonusBits = records[cursor].bonusBits
                    cursor += 1
                }

                let childStart = edges.count
                while cursor < item.hi {
                    let sc = flatScalars[Int(records[cursor].scalarStart) + item.depth]
                    var runEnd = cursor + 1
                    while runEnd < item.hi && flatScalars[Int(records[runEnd].scalarStart) + item.depth] == sc {
                        runEnd += 1
                    }
                    let childNode = nodes.count
                    nodes.append(RawNode())
                    edges.append(RawEdge(scalar: sc, targetNode: UInt32(childNode)))
                    queue.append(QueueItem(nodeIdx: childNode, depth: item.depth + 1, lo: cursor, hi: runEnd))
                    cursor = runEnd
                }
                nodes[item.nodeIdx].childStart = UInt32(childStart)
                nodes[item.nodeIdx].childCount = UInt32(edges.count - childStart)
            }
        }

        // Serialize aligned MXDL01 binary.
        let bgOffset = align8(headerSize)
        let nodesOffset = align8(bgOffset + bgCap * bgSlotSize)
        let edgesOffset = align8(nodesOffset + nodes.count * nodeSize)
        let totalSize = align8(edgesOffset + edges.count * edgeSize)

        var out = Data(count: totalSize)
        out.withUnsafeMutableBytes { raw in
            guard let dst = raw.baseAddress else { return }

            @inline(__always)
            func storeU32(_ val: UInt32, at offset: Int) {
                var le = val.littleEndian
                memcpy(dst.advanced(by: offset), &le, 4)
            }
            @inline(__always)
            func storeU64(_ val: UInt64, at offset: Int) {
                var le = val.littleEndian
                memcpy(dst.advanced(by: offset), &le, 8)
            }

            // Header (96 bytes)
            storeU64(magic, at: 0)
            storeU32(formatVersion, at: 8)
            storeU32(0, at: 12)
            storeU32(defBgBits, at: 16)
            storeU32(UInt32(bgCap), at: 20)
            storeU32(UInt32(nodes.count), at: 24)
            storeU32(UInt32(edges.count), at: 28)
            storeU64(UInt64(bgOffset), at: 32)
            storeU64(UInt64(nodesOffset), at: 40)
            storeU64(UInt64(edgesOffset), at: 48)
            storeU64(UInt64(totalSize), at: 56)
            sourceSHA256.withUnsafeBytes { hBuf in
                if let hBase = hBuf.baseAddress {
                    memcpy(dst.advanced(by: 64), hBase, 32)
                }
            }

            // Bigram table
            for i in 0..<bgCap {
                let sOff = bgOffset + i * bgSlotSize
                storeU32(bgKeys[i], at: sOff)
                storeU32(bgVals[i], at: sOff + 4)
            }

            // CSR nodes
            for i in 0..<nodes.count {
                let nOff = nodesOffset + i * nodeSize
                let n = nodes[i]
                storeU32(n.childStart, at: nOff)
                storeU32(n.childCount, at: nOff + 4)
                storeU32(n.bonusBits, at: nOff + 8)
            }

            // CSR edges
            for i in 0..<edges.count {
                let eOff = edgesOffset + i * edgeSize
                let e = edges[i]
                storeU32(e.scalar, at: eOff)
                storeU32(e.targetNode, at: eOff + 4)
            }
        }
        return out
    }

    // MARK: - Shared Cache Helpers

    static func sha256Bytes(of nsData: NSData) -> [UInt8] {
        let buffer = UnsafeRawBufferPointer(start: nsData.bytes, count: nsData.length)
        let digest = SHA256.hash(data: buffer)
        return Array(digest)
    }

    static func hexPrefix(_ bytes: [UInt8], byteCount: Int) -> String {
        bytes.prefix(byteCount).map { String(format: "%02x", $0) }.joined()
    }

    static func resolveCacheDirectory(override: URL?) -> URL {
        if let override {
            return override
        }
        let fm = FileManager.default
        if let cachesDir = fm.urls(for: .cachesDirectory, in: .userDomainMask).first {
            return cachesDir
                .appendingPathComponent("MixedInput", isDirectory: true)
                .appendingPathComponent("mmap_cache", isDirectory: true)
        }
        return fm.temporaryDirectory
            .appendingPathComponent("MixedInput", isDirectory: true)
            .appendingPathComponent("mmap_cache", isDirectory: true)
    }

    static func writeAtomically(_ data: Data, to destination: URL) -> Bool {
        let fm = FileManager.default
        let dir = destination.deletingLastPathComponent()
        do {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            let tmp = dir.appendingPathComponent(".\(destination.lastPathComponent).\(ProcessInfo.processInfo.processIdentifier).\(UUID().uuidString).tmp")
            try data.write(to: tmp, options: [])
            if fm.fileExists(atPath: destination.path) {
                _ = try fm.replaceItemAt(destination, withItemAt: tmp)
            } else {
                try fm.moveItem(at: tmp, to: destination)
            }
            return true
        } catch {
            return false
        }
    }

    static func pruneStaleCacheFiles(in dir: URL, prefix: String, suffix: String, keeping activeName: String) {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(atPath: dir.path) else { return }
        for name in entries where name.hasPrefix(prefix) && name.hasSuffix(suffix) && name != activeName {
            try? fm.removeItem(at: dir.appendingPathComponent(name))
        }
    }
}

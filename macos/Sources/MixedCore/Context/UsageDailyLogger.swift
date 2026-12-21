import Foundation

/// Append-only daily usage counter row written to `usage_daily.jsonl`.
/// Contains zero plaintext, raw codes, candidate text, or bundle IDs.
public struct UsageDailyRecord: Sendable, Codable, Equatable {
    public static let currentSchemaVersion = 1

    public let schemaVersion: Int
    public let date: String
    public let engineBuildHash: String
    public let modelManifestHash: String
    public let appPrior: String
    public var commits: Int
    public var committedChars: Int
    public var rank1Commits: Int
    public var rank2To7Commits: Int
    public var rankPagedCommits: Int
    public var prefixCommits: Int
    public var postCommitBackspace5s: Int
    public var pageFlips: Int
    public var forgets: Int

    public init(
        schemaVersion: Int = UsageDailyRecord.currentSchemaVersion,
        date: String,
        engineBuildHash: String,
        modelManifestHash: String,
        appPrior: String,
        commits: Int = 0,
        committedChars: Int = 0,
        rank1Commits: Int = 0,
        rank2To7Commits: Int = 0,
        rankPagedCommits: Int = 0,
        prefixCommits: Int = 0,
        postCommitBackspace5s: Int = 0,
        pageFlips: Int = 0,
        forgets: Int = 0
    ) {
        self.schemaVersion = schemaVersion
        self.date = date
        self.engineBuildHash = engineBuildHash
        self.modelManifestHash = modelManifestHash
        self.appPrior = appPrior
        self.commits = commits
        self.committedChars = committedChars
        self.rank1Commits = rank1Commits
        self.rank2To7Commits = rank2To7Commits
        self.rankPagedCommits = rankPagedCommits
        self.prefixCommits = prefixCommits
        self.postCommitBackspace5s = postCommitBackspace5s
        self.pageFlips = pageFlips
        self.forgets = forgets
    }

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case date
        case engineBuildHash = "engine_build_hash"
        case modelManifestHash = "model_manifest_hash"
        case appPrior = "app_prior"
        case commits
        case committedChars = "committed_chars"
        case rank1Commits = "rank_1_commits"
        case rank2To7Commits = "rank_2_to_7_commits"
        case rankPagedCommits = "rank_paged_commits"
        case prefixCommits = "prefix_commits"
        case postCommitBackspace5s = "post_commit_backspace_5s"
        case pageFlips = "page_flips"
        case forgets
    }
}

/// Privacy-safe daily usage counter aggregator writing append-only delta rows to `usage_daily.jsonl`.
///
/// Counts are aggregated in memory per `(date, engine_build_hash, model_manifest_hash, app_prior)`
/// and flushed as delta records so concurrent processes or restarts never overwrite each other.
/// Secure fields and sensitive bundle IDs (matching `FrictionLogger.blockedBundlePrefixes`) are skipped.
public final class UsageDailyLogger: @unchecked Sendable {
    public static let postCommitBackspaceWindowSeconds: TimeInterval = 5.0

    private struct BucketKey: Hashable, Comparable {
        let date: String
        let engineBuildHash: String
        let modelManifestHash: String
        let appPrior: String

        static func < (lhs: BucketKey, rhs: BucketKey) -> Bool {
            if lhs.date != rhs.date { return lhs.date < rhs.date }
            if lhs.engineBuildHash != rhs.engineBuildHash { return lhs.engineBuildHash < rhs.engineBuildHash }
            if lhs.modelManifestHash != rhs.modelManifestHash { return lhs.modelManifestHash < rhs.modelManifestHash }
            return lhs.appPrior < rhs.appPrior
        }
    }

    private struct BucketCounters {
        var commits: Int = 0
        var committedChars: Int = 0
        var rank1Commits: Int = 0
        var rank2To7Commits: Int = 0
        var rankPagedCommits: Int = 0
        var prefixCommits: Int = 0
        var postCommitBackspace5s: Int = 0
        var pageFlips: Int = 0
        var forgets: Int = 0
    }

    private let logURL: URL
    private let lock = NSLock()
    private let ioQueue = DispatchQueue(label: "io.mixedinput.usage-daily-logger", qos: .background)
    private let flushEventThreshold: Int
    private let clock: @Sendable () -> Date
    private let calendar: Calendar

    private var engineBuildHash: String
    private var modelManifestHash: String
    private var buckets: [BucketKey: BucketCounters] = [:]
    private var pendingEventCount: Int = 0
    private var flushTimer: DispatchSourceTimer?

    public init(
        logURL: URL = SettingsStore.usageDailyLogURL,
        engineBuildHash: String = UsageDailyLogger.defaultEngineBuildHash(),
        modelManifestHash: String = "none",
        flushEventThreshold: Int = 20,
        flushIntervalSeconds: TimeInterval = 60.0,
        clock: @escaping @Sendable () -> Date = { Date() },
        timeZone: TimeZone = .current
    ) {
        self.logURL = logURL
        let trimmedEngine = engineBuildHash.trimmingCharacters(in: .whitespacesAndNewlines)
        self.engineBuildHash = trimmedEngine.isEmpty ? "unknown" : trimmedEngine
        let trimmedManifest = modelManifestHash.trimmingCharacters(in: .whitespacesAndNewlines)
        self.modelManifestHash = trimmedManifest.isEmpty ? "none" : trimmedManifest
        self.flushEventThreshold = max(1, flushEventThreshold)
        self.clock = clock
        var cal = Calendar(identifier: .gregorian)
        cal.timeZone = timeZone
        self.calendar = cal

        if flushIntervalSeconds > 0 {
            let timer = DispatchSource.makeTimerSource(queue: ioQueue)
            let interval = max(0.1, flushIntervalSeconds)
            timer.schedule(deadline: .now() + interval, repeating: interval)
            timer.setEventHandler { [weak self] in
                self?.flush(sync: false)
            }
            timer.resume()
            self.flushTimer = timer
        }
    }

    deinit {
        flushTimer?.cancel()
        flushTimer = nil
        let records = drainBuckets()
        ioQueue.sync {
            Self.append(records: records, to: logURL)
        }
    }

    public func updateModelManifestHash(_ hash: String) {
        let trimmed = hash.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalized = trimmed.isEmpty ? "none" : trimmed
        lock.withLock {
            modelManifestHash = normalized
        }
    }

    public func updateEngineBuildHash(_ hash: String) {
        let trimmed = hash.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalized = trimmed.isEmpty ? "unknown" : trimmed
        lock.withLock {
            engineBuildHash = normalized
        }
    }

    public func recordCommit(
        context: TypingContext,
        committedChars: Int,
        selectedRank1Based: Int,
        isFallbackOnly: Bool = false
    ) {
        guard !isFallbackOnly, !FrictionLogger.isContextBlocked(context) else { return }
        let safeChars = max(0, committedChars)
        let safeRank = max(1, selectedRank1Based)
        increment(context: context) { counters in
            counters.commits += 1
            counters.committedChars += safeChars
            if safeRank == 1 {
                counters.rank1Commits += 1
            } else if safeRank <= 7 {
                counters.rank2To7Commits += 1
            } else {
                counters.rankPagedCommits += 1
            }
        }
    }

    public func recordPrefixCommit(context: TypingContext) {
        guard !FrictionLogger.isContextBlocked(context) else { return }
        increment(context: context) { counters in
            counters.prefixCommits += 1
        }
    }

    public func recordPostCommitBackspace(context: TypingContext) {
        guard !FrictionLogger.isContextBlocked(context) else { return }
        increment(context: context) { counters in
            counters.postCommitBackspace5s += 1
        }
    }

    public func recordPageFlip(context: TypingContext) {
        guard !FrictionLogger.isContextBlocked(context) else { return }
        increment(context: context) { counters in
            counters.pageFlips += 1
        }
    }

    public func recordForget(context: TypingContext) {
        guard !FrictionLogger.isContextBlocked(context) else { return }
        increment(context: context) { counters in
            counters.forgets += 1
        }
    }

    /// Flush all buffered delta records to `usage_daily.jsonl`.
    /// When `sync` is true, waits until the append completes on `ioQueue`.
    public func flush(sync: Bool = true) {
        let records = drainBuckets()
        guard !records.isEmpty else { return }
        let url = logURL
        if sync {
            ioQueue.sync {
                Self.append(records: records, to: url)
            }
        } else {
            ioQueue.async {
                Self.append(records: records, to: url)
            }
        }
    }

    /// Canonical engine build identifier derived from bundle version metadata, falling back to `"unknown"`.
    public static func defaultEngineBuildHash(bundle: Bundle = .main) -> String {
        let info = bundle.infoDictionary
        let shortVersion = (info?["CFBundleShortVersionString"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let buildVersion = (info?["CFBundleVersion"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let normalizedShort = shortVersion.flatMap { $0.isEmpty ? nil : $0 }
        let normalizedBuild = buildVersion.flatMap { $0.isEmpty ? nil : $0 }
        switch (normalizedShort, normalizedBuild) {
        case let (v?, b?):
            return "\(v)+\(b)"
        case let (v?, nil):
            return v
        case let (nil, b?):
            return b
        default:
            return "unknown"
        }
    }

    /// First 12 lowercase hex chars of SHA-256 of `<modelDirectory>/manifest.json`, or `"none"` if absent/unreadable.
    public static func modelManifestHash(in modelDirectory: URL) -> String {
        let resolvedDir = modelDirectory.resolvingSymlinksInPath().standardizedFileURL
        let manifestURL = resolvedDir.appendingPathComponent(ModelAssetManifest.fileName)
        guard FileManager.default.fileExists(atPath: manifestURL.path),
              let full = ModelAssetManifest.sha256Hex(of: manifestURL) else {
            return "none"
        }
        return String(full.prefix(12))
    }

    // MARK: - Private Helpers

    private func increment(context: TypingContext, mutate: (inout BucketCounters) -> Void) {
        let now = clock()
        let appScope = UserMemory.scopeKey(for: context.appPrior)
        var recordsToFlush: [UsageDailyRecord] = []

        lock.lock()
        let key = BucketKey(
            date: formatDateLocked(now),
            engineBuildHash: engineBuildHash,
            modelManifestHash: modelManifestHash,
            appPrior: appScope
        )
        var counters = buckets[key] ?? BucketCounters()
        mutate(&counters)
        buckets[key] = counters
        pendingEventCount += 1
        if pendingEventCount >= flushEventThreshold {
            recordsToFlush = drainBucketsLocked()
        }
        lock.unlock()

        if !recordsToFlush.isEmpty {
            let url = logURL
            let batch = recordsToFlush
            ioQueue.async {
                Self.append(records: batch, to: url)
            }
        }
    }

    private func formatDateLocked(_ date: Date) -> String {
        let comps = calendar.dateComponents([.year, .month, .day], from: date)
        return String(format: "%04d-%02d-%02d", comps.year ?? 1970, comps.month ?? 1, comps.day ?? 1)
    }

    private func drainBuckets() -> [UsageDailyRecord] {
        lock.withLock {
            drainBucketsLocked()
        }
    }

    private func drainBucketsLocked() -> [UsageDailyRecord] {
        guard !buckets.isEmpty else {
            pendingEventCount = 0
            return []
        }
        let sortedKeys = buckets.keys.sorted()
        var out: [UsageDailyRecord] = []
        out.reserveCapacity(sortedKeys.count)
        for key in sortedKeys {
            guard let c = buckets[key] else { continue }
            out.append(UsageDailyRecord(
                schemaVersion: UsageDailyRecord.currentSchemaVersion,
                date: key.date,
                engineBuildHash: key.engineBuildHash,
                modelManifestHash: key.modelManifestHash,
                appPrior: key.appPrior,
                commits: c.commits,
                committedChars: c.committedChars,
                rank1Commits: c.rank1Commits,
                rank2To7Commits: c.rank2To7Commits,
                rankPagedCommits: c.rankPagedCommits,
                prefixCommits: c.prefixCommits,
                postCommitBackspace5s: c.postCommitBackspace5s,
                pageFlips: c.pageFlips,
                forgets: c.forgets
            ))
        }
        buckets.removeAll(keepingCapacity: true)
        pendingEventCount = 0
        return out
    }

    private static func append(records: [UsageDailyRecord], to url: URL) {
        guard !records.isEmpty else { return }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.withoutEscapingSlashes, .sortedKeys]

        var payload = Data()
        for record in records {
            guard let line = try? encoder.encode(record) else { continue }
            payload.append(line)
            payload.append(0x0A)
        }
        guard !payload.isEmpty else { return }

        let dir = url.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        if FileManager.default.fileExists(atPath: url.path),
           let handle = try? FileHandle(forWritingTo: url) {
            defer { try? handle.close() }
            _ = try? handle.seekToEnd()
            try? handle.write(contentsOf: payload)
        } else {
            try? payload.write(to: url, options: .atomic)
        }
    }
}

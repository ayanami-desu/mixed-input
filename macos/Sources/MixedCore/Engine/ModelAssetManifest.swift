import CryptoKit
import Foundation
#if canImport(os)
import os
#endif

/// Unified asset contract describing the expected versions and SHA-256 checksums
/// of the model and vocabulary artifacts inside `models/neural/`.
public struct ModelAssetManifest: Codable, Sendable, Equatable {
    public static let fileName = "manifest.json"
    public static let trackedAssetFiles = [
        "decoder_vocab.json",
        "decoder_lexicon.bin",
        "rescorer_embed.bin",
        "rescorer_tokenizer.json",
    ]

    public let schemaVersion: Int
    public let decoderVersion: String
    public let rescorerVersion: String
    public let checksums: [String: String]

    public init(
        schemaVersion: Int = 1,
        decoderVersion: String,
        rescorerVersion: String,
        checksums: [String: String]
    ) {
        self.schemaVersion = schemaVersion
        self.decoderVersion = decoderVersion
        self.rescorerVersion = rescorerVersion
        self.checksums = checksums.mapValues { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion
        case decoderVersion
        case rescorerVersion
        case checksums
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.schemaVersion = try c.decodeIfPresent(Int.self, forKey: .schemaVersion) ?? 1
        self.decoderVersion = try c.decodeIfPresent(String.self, forKey: .decoderVersion) ?? "unknown"
        self.rescorerVersion = try c.decodeIfPresent(String.self, forKey: .rescorerVersion) ?? "unknown"

        var normalized: [String: String] = [:]
        if let map = try c.decodeIfPresent([String: String].self, forKey: .checksums) {
            for (k, v) in map {
                normalized[k] = v.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            }
        }
        self.checksums = normalized
    }

    /// Compute lowercase hex SHA-256 digest of a local file without loading large binaries into a mutable copy.
    public static func sha256Hex(of fileURL: URL) -> String? {
        guard let data = try? Data(contentsOf: fileURL, options: .mappedIfSafe) else {
            return nil
        }
        let digest = SHA256.hash(data: data)
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    /// Compute deterministic recursive SHA-256 digest of a model bundle directory (e.g. `.mlmodelc`).
    /// Each regular file's relative path and raw contents are hashed in sorted lexicographical order.
    public static func sha256Hex(ofDirectory dirURL: URL) -> String? {
        let fm = FileManager.default
        let resolvedDirURL = dirURL.resolvingSymlinksInPath().standardizedFileURL
        guard let enumerator = fm.enumerator(
            at: resolvedDirURL,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else {
            return nil
        }
        var relFiles: [(rel: String, url: URL)] = []
        let basePath = resolvedDirURL.path
        for case let fileURL as URL in enumerator {
            guard let vals = try? fileURL.resourceValues(forKeys: [.isRegularFileKey]),
                  vals.isRegularFile == true else { continue }
            let full = fileURL.resolvingSymlinksInPath().standardizedFileURL.path
            let rel = full.hasPrefix(basePath + "/") ? String(full.dropFirst(basePath.count + 1)) : fileURL.lastPathComponent
            relFiles.append((rel, fileURL))
        }
        guard !relFiles.isEmpty else { return nil }
        relFiles.sort { $0.rel < $1.rel }
        var hasher = SHA256()
        for entry in relFiles {
            hasher.update(data: Data(entry.rel.utf8))
            hasher.update(data: Data([0]))
            guard let data = try? Data(contentsOf: entry.url, options: .mappedIfSafe) else {
                return nil
            }
            hasher.update(data: data)
            hasher.update(data: Data([0]))
        }
        let digest = hasher.finalize()
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    /// Compute the canonical 12-hex-character bundle digest matching `scripts/hot_update_engine.sh`:
    /// SHA-256 prefix of `manifest.json` when present, otherwise recursive SHA-256 prefix of non-hidden files.
    public static func bundleDigest12(in modelDirectory: URL) -> String? {
        let resolvedDir = modelDirectory.resolvingSymlinksInPath().standardizedFileURL
        let manifestURL = resolvedDir.appendingPathComponent(fileName)
        if FileManager.default.fileExists(atPath: manifestURL.path),
           let full = sha256Hex(of: manifestURL) {
            return String(full.prefix(12))
        }
        guard let full = sha256Hex(ofDirectory: resolvedDir) else { return nil }
        return String(full.prefix(12))
    }

    /// Validate that a string is a 64-character hexadecimal SHA-256 digest.
    public static func isValidSHA256Hex(_ value: String) -> Bool {
        let normalized = value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard normalized.count == 64 else { return false }
        return normalized.allSatisfy { ($0 >= "0" && $0 <= "9") || ($0 >= "a" && $0 <= "f") }
    }

    /// Validate that a manifest asset key stays strictly inside `canonicalBase` without traversal or leading slash.
    private static func validatedAssetURL(for fileName: String, inside canonicalBase: URL) -> URL? {
        guard !fileName.isEmpty,
              !fileName.hasPrefix("/"),
              !fileName.contains("\\"),
              !fileName.contains("\0") else {
            return nil
        }
        let components = fileName.split(separator: "/", omittingEmptySubsequences: false)
        if components.isEmpty || components.contains("..") || components.contains(".") || components.contains("") {
            return nil
        }
        let basePathPrefix = canonicalBase.path.hasSuffix("/") ? canonicalBase.path : canonicalBase.path + "/"
        let candidateURL = canonicalBase.appendingPathComponent(fileName).standardizedFileURL
        guard candidateURL.path.hasPrefix(basePathPrefix) else {
            return nil
        }
        return candidateURL
    }

    /// Verify all assets declared by this manifest inside `modelDirectory`.
    /// Supports both regular files and `.mlmodelc` bundle directories.
    /// When `verifyChecksums` is `false`, validates manifest structure, path containment,
    /// digest syntax, and file presence without reading hundreds of megabytes for SHA-256 hashing.
    /// Returns a list of human-readable issues (empty means all declared assets verified cleanly).
    public func verifyAssets(in modelDirectory: URL, verifyChecksums: Bool = true) -> [String] {
        var issues: [String] = []
        if checksums.isEmpty {
            issues.append("checksums: empty")
            return issues
        }

        let fm = FileManager.default
        let canonicalBase = modelDirectory.resolvingSymlinksInPath().standardizedFileURL
        let basePathPrefix = canonicalBase.path.hasSuffix("/") ? canonicalBase.path : canonicalBase.path + "/"

        if checksums["decoder.mlmodelc"] == nil {
            issues.append("decoder.mlmodelc: missing from manifest checksums")
        }
        for tracked in Self.trackedAssetFiles {
            let trackedURL = canonicalBase.appendingPathComponent(tracked)
            if fm.fileExists(atPath: trackedURL.path), checksums[tracked] == nil {
                issues.append("\(tracked): present on disk but missing from manifest checksums")
            }
        }

        for fileName in checksums.keys.sorted() {
            guard let fileURL = Self.validatedAssetURL(for: fileName, inside: canonicalBase) else {
                issues.append("\(fileName): invalid path (escapes model directory)")
                continue
            }
            let expected = checksums[fileName]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
            guard Self.isValidSHA256Hex(expected) else {
                issues.append("\(fileName): invalid sha256 digest")
                continue
            }
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: fileURL.path, isDirectory: &isDir) else {
                issues.append("\(fileName): missing")
                continue
            }
            let resolvedURL = fileURL.resolvingSymlinksInPath().standardizedFileURL
            guard resolvedURL.path.hasPrefix(basePathPrefix) else {
                issues.append("\(fileName): invalid path (symlink escapes model directory)")
                continue
            }
            if verifyChecksums {
                let actual = isDir.boolValue ? Self.sha256Hex(ofDirectory: resolvedURL) : Self.sha256Hex(of: resolvedURL)
                guard let actual else {
                    issues.append("\(fileName): unreadable")
                    continue
                }
                if actual != expected {
                    issues.append("\(fileName): sha256 mismatch (expected \(expected.prefix(12)), got \(actual.prefix(12)))")
                }
            }
        }
        return issues
    }

    /// Load optional `manifest.json` from `modelDirectory` and verify declared assets
    /// (with full SHA-256 hashing when `verifyChecksums == true`, or fast structural/existence check when `false`).
    public static func loadAndVerify(in modelDirectory: URL, verifyChecksums: Bool = true) -> ModelAssetManifestStatus {
        let manifestURL = modelDirectory.appendingPathComponent(fileName)
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            return .missing
        }
        guard let data = try? Data(contentsOf: manifestURL) else {
            return .invalidFormat("Unable to read \(fileName)")
        }
        let manifest: ModelAssetManifest
        do {
            manifest = try JSONDecoder().decode(ModelAssetManifest.self, from: data)
        } catch {
            return .invalidFormat("Invalid \(fileName): \(error.localizedDescription)")
        }
        let issues = manifest.verifyAssets(in: modelDirectory, verifyChecksums: verifyChecksums)
        if issues.isEmpty {
            return .verified(manifest)
        }
        return .mismatch(manifest: manifest, issues: issues)
    }

    #if canImport(os)
    private static let logger = Logger(subsystem: "io.mixedinput.MixedCore", category: "ModelAssetManifest")
    #endif

    static func logIfDegraded(_ status: ModelAssetManifestStatus, directory: URL) {
        #if canImport(os)
        switch status {
        case .verified:
            break
        case .missing:
            logger.warning("Asset manifest missing in \(directory.path, privacy: .public)")
        case .mismatch(_, let issues):
            logger.warning("Asset manifest mismatch in \(directory.path, privacy: .public): \(issues.joined(separator: "; "), privacy: .public)")
        case .invalidFormat(let reason):
            logger.warning("Asset manifest invalid in \(directory.path, privacy: .public): \(reason, privacy: .public)")
        }
        #endif
    }
}

/// Verification status of `manifest.json` inside `modelDirectory`.
public enum ModelAssetManifestStatus: Sendable, Equatable {
    case missing
    case verified(ModelAssetManifest)
    case mismatch(manifest: ModelAssetManifest, issues: [String])
    case invalidFormat(String)

    public var isHealthyForStrictMode: Bool {
        switch self {
        case .verified:
            return true
        case .missing, .mismatch, .invalidFormat:
            return false
        }
    }
}

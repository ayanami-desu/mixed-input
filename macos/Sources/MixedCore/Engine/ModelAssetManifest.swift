import CryptoKit
import Foundation
#if canImport(os)
import os
#endif

/// Unified asset contract describing the expected versions and SHA-256 checksums
/// of the model and vocabulary artifacts inside `models/neural/`.
public struct ModelAssetManifest: Codable, Sendable, Equatable {
    public static let fileName = "manifest.json"
    public static let currentFeatureSchemaVersion = 2
    public static let trackedAssetFiles = [
        "decoder_vocab.json",
        "decoder_lexicon.bin",
        "calibrator.json",
        "rescorer_tokenizer.json",
    ]

    public let schemaVersion: Int
    public let decoderVersion: String
    public let rescorerVersion: String
    public let featureSchemaVersion: Int
    public let checksums: [String: String]

    public init(
        schemaVersion: Int = 1,
        decoderVersion: String,
        rescorerVersion: String,
        featureSchemaVersion: Int = ModelAssetManifest.currentFeatureSchemaVersion,
        checksums: [String: String]
    ) {
        self.schemaVersion = schemaVersion
        self.decoderVersion = decoderVersion
        self.rescorerVersion = rescorerVersion
        self.featureSchemaVersion = featureSchemaVersion
        self.checksums = checksums.mapValues { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion
        case decoderVersion
        case rescorerVersion
        case featureSchemaVersion
        case checksums
        case vocabHash
        case lexiconHash
        case calibratorHash
        case tokenizerHash
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.schemaVersion = try c.decodeIfPresent(Int.self, forKey: .schemaVersion) ?? 1
        self.decoderVersion = try c.decodeIfPresent(String.self, forKey: .decoderVersion) ?? "unknown"
        self.rescorerVersion = try c.decodeIfPresent(String.self, forKey: .rescorerVersion) ?? "unknown"
        self.featureSchemaVersion = try c.decodeIfPresent(Int.self, forKey: .featureSchemaVersion)
            ?? Self.currentFeatureSchemaVersion

        var normalized: [String: String] = [:]
        if let map = try c.decodeIfPresent([String: String].self, forKey: .checksums) {
            for (k, v) in map {
                normalized[k] = v.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            }
        }
        if let v = try c.decodeIfPresent(String.self, forKey: .vocabHash) {
            normalized["decoder_vocab.json"] = v.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        }
        if let v = try c.decodeIfPresent(String.self, forKey: .lexiconHash) {
            normalized["decoder_lexicon.bin"] = v.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        }
        if let v = try c.decodeIfPresent(String.self, forKey: .calibratorHash) {
            normalized["calibrator.json"] = v.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        }
        if let v = try c.decodeIfPresent(String.self, forKey: .tokenizerHash) {
            normalized["rescorer_tokenizer.json"] = v.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        }
        self.checksums = normalized
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(schemaVersion, forKey: .schemaVersion)
        try c.encode(decoderVersion, forKey: .decoderVersion)
        try c.encode(rescorerVersion, forKey: .rescorerVersion)
        try c.encode(featureSchemaVersion, forKey: .featureSchemaVersion)
        try c.encode(checksums, forKey: .checksums)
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
        guard let enumerator = fm.enumerator(
            at: dirURL,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else {
            return nil
        }
        var relFiles: [(rel: String, url: URL)] = []
        let basePath = dirURL.standardizedFileURL.path
        for case let fileURL as URL in enumerator {
            guard let vals = try? fileURL.resourceValues(forKeys: [.isRegularFileKey]),
                  vals.isRegularFile == true else { continue }
            let full = fileURL.standardizedFileURL.path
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

    /// Verify all checksums declared by this manifest inside `modelDirectory`.
    /// Supports both regular files and `.mlmodelc` bundle directories.
    /// Returns a list of human-readable issues (empty means all declared assets verified cleanly).
    public func verifyAssets(in modelDirectory: URL) -> [String] {
        var issues: [String] = []
        for fileName in checksums.keys.sorted() {
            let expected = checksums[fileName]?.lowercased() ?? ""
            guard !expected.isEmpty else { continue }
            let fileURL = modelDirectory.appendingPathComponent(fileName)
            var isDir: ObjCBool = false
            guard FileManager.default.fileExists(atPath: fileURL.path, isDirectory: &isDir) else {
                issues.append("\(fileName): missing")
                continue
            }
            let actual = isDir.boolValue ? Self.sha256Hex(ofDirectory: fileURL) : Self.sha256Hex(of: fileURL)
            guard let actual else {
                issues.append("\(fileName): unreadable")
                continue
            }
            if actual != expected {
                issues.append("\(fileName): sha256 mismatch (expected \(expected.prefix(12)), got \(actual.prefix(12)))")
            }
        }
        return issues
    }

    /// Load optional `manifest.json` from `modelDirectory` and verify declared SHA-256 checksums.
    public static func loadAndVerify(in modelDirectory: URL) -> ModelAssetManifestStatus {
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
        let issues = manifest.verifyAssets(in: modelDirectory)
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
        case .missing, .verified:
            break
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
        case .missing, .verified:
            return true
        case .mismatch, .invalidFormat:
            return false
        }
    }
}

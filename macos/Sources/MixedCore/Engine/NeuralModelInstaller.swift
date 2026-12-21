import Foundation
#if os(macOS)
import Darwin
#endif
#if canImport(os)
import os
#endif

/// Snapshot of the currently installed neural model bundle on disk.
public struct InstalledModelInfo: Sendable, Equatable {
    public let isInstalled: Bool
    public let hasRescorer: Bool
    public let modelsPath: String
    public let decoderVersion: String?
    public let rescorerVersion: String?
    public let bundleDigest: String?
    public let manifestVerified: Bool?
    public let totalSizeBytes: UInt64

    public init(
        isInstalled: Bool,
        hasRescorer: Bool,
        modelsPath: String,
        decoderVersion: String? = nil,
        rescorerVersion: String? = nil,
        bundleDigest: String? = nil,
        manifestVerified: Bool? = nil,
        totalSizeBytes: UInt64 = 0
    ) {
        self.isInstalled = isInstalled
        self.hasRescorer = hasRescorer
        self.modelsPath = modelsPath
        self.decoderVersion = decoderVersion
        self.rescorerVersion = rescorerVersion
        self.bundleDigest = bundleDigest
        self.manifestVerified = manifestVerified
        self.totalSizeBytes = totalSizeBytes
    }
}

/// Progress states reported during one-click download and installation.
public enum ModelInstallStage: Sendable, Equatable {
    case idle
    case connecting
    case downloading(downloadedBytes: Int64, totalBytes: Int64)
    case verifyingArchive
    case extracting
    case verifyingManifest
    case installing
    case reloadingEngine
    case completed(info: InstalledModelInfo, liveReloaded: Bool)
    case cancelled
    case failed(String)
}

public enum NeuralModelInstallerError: Error, LocalizedError, Equatable, Sendable {
    case invalidDownloadURL(String)
    case insecureDownloadURL(String)
    case insecureRedirect(String)
    case httpFailure(statusCode: Int, url: String)
    case archiveSHA256Mismatch(expected: String, actual: String)
    case unsafeArchiveEntry(String)
    case archiveExtractionFailed(String)
    case missingDecoderModel
    case missingManifest
    case manifestVerificationFailed(String)
    case filesystemFailure(String)
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .invalidDownloadURL(let raw):
            return "无效的下载地址：\(raw)"
        case .insecureDownloadURL(let raw):
            return "仅支持 HTTPS 安全下载地址，已拒绝：\(raw)"
        case .insecureRedirect(let url):
            return "检测到不安全的非 HTTPS 重定向，已中止下载：\(url)"
        case .httpFailure(let code, let url):
            if code == 404 {
                return "未在 GitHub Releases 找到模型包（HTTP 404），请确认 Release 资产已发布或检查自定义地址：\(url)"
            }
            return "下载失败（HTTP \(code)）：\(url)"
        case .archiveSHA256Mismatch(let expected, let actual):
            return "模型压缩包 SHA-256 校验失败（期望 \(expected.prefix(12))，实际 \(actual.prefix(12))）"
        case .unsafeArchiveEntry(let entry):
            return "拒绝解压不安全的归档条目：\(entry)"
        case .archiveExtractionFailed(let detail):
            return "解压模型包失败：\(detail)"
        case .missingDecoderModel:
            return "解压后的模型包缺少 decoder.mlmodelc，文件结构无效。"
        case .missingManifest:
            return "模型包缺少 manifest.json，拒绝安装未经完整性校验的模型包。"
        case .manifestVerificationFailed(let detail):
            return "模型包 manifest.json 完整性校验失败：\(detail)"
        case .filesystemFailure(let detail):
            return "安装模型文件失败：\(detail)"
        case .cancelled:
            return "已取消下载"
        }
    }
}

/// End-to-end pure-Swift neural model downloader, SHA-256 verifier, atomic versioned symlink installer,
/// and live `MixedInputEngine.xpc` hot-reloader.
public enum NeuralModelInstaller {
    public static let defaultRepo = "ayanami-desu/mixed-input"
    public static let defaultModelTag = "models-latest"
    public static let defaultAssetName = "mixedinput-neural-models.tar.gz"
    public static let defaultLatestReleaseURLString =
        "https://github.com/\(defaultRepo)/releases/download/\(defaultModelTag)/\(defaultAssetName)"
    public static let managedMarkerFileName = ".mixedinput-managed-bundle"

    public static var defaultModelsRootURL: URL {
        SettingsStore.appSupportDirectory.appendingPathComponent("models", isDirectory: true)
    }

    /// Inspect whether a neural model bundle is installed under `modelsRoot/neural`.
    public static func inspectInstalled(
        modelsRoot: URL = defaultModelsRootURL,
        verifyChecksums: Bool = false
    ) -> InstalledModelInfo {
        let fm = FileManager.default
        let neuralLinkURL = modelsRoot.appendingPathComponent("neural", isDirectory: true)
        let resolvedURL = neuralLinkURL.resolvingSymlinksInPath().standardizedFileURL
        let hasDecoder = fm.fileExists(atPath: resolvedURL.appendingPathComponent("decoder.mlmodelc").path)
        guard hasDecoder else {
            return InstalledModelInfo(
                isInstalled: false,
                hasRescorer: false,
                modelsPath: neuralLinkURL.path
            )
        }

        let hasRescorer = fm.fileExists(atPath: resolvedURL.appendingPathComponent("rescorer.mlmodelc").path)
        let manifestURL = resolvedURL.appendingPathComponent(ModelAssetManifest.fileName)
        var decoderVer: String?
        var rescorerVer: String?
        var verified: Bool?

        if verifyChecksums {
            switch ModelAssetManifest.loadAndVerify(in: resolvedURL) {
            case .verified(let m):
                decoderVer = m.decoderVersion
                rescorerVer = m.rescorerVersion
                verified = true
            case .mismatch(let m, _):
                decoderVer = m.decoderVersion
                rescorerVer = m.rescorerVersion
                verified = false
            case .missing, .invalidFormat:
                verified = false
            }
        } else if let data = try? Data(contentsOf: manifestURL),
                  let manifest = try? JSONDecoder().decode(ModelAssetManifest.self, from: data) {
            decoderVer = manifest.decoderVersion
            rescorerVer = manifest.rescorerVersion
        }

        let digest = ModelAssetManifest.bundleDigest12(in: resolvedURL)
        let totalBytes = directoryByteSize(at: resolvedURL)

        return InstalledModelInfo(
            isInstalled: true,
            hasRescorer: hasRescorer,
            modelsPath: resolvedURL.path,
            decoderVersion: decoderVer,
            rescorerVersion: rescorerVer,
            bundleDigest: digest,
            manifestVerified: verified,
            totalSizeBytes: totalBytes
        )
    }

    private static let tarMonthAbbreviations: Set<String> = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]

    /// Validate tar archive entries using both `tar -tvzf` (strict `-`/`d` entry-type allowlist)
    /// and `tar -tzf` (raw member paths without metadata columns).
    public static func validateTarListing(verboseListing: String, pathsListing: String) throws {
        let verboseLines = splitTarOutputLines(verboseListing)
        let pathLines = splitTarOutputLines(pathsListing)
        guard verboseLines.count == pathLines.count else {
            throw NeuralModelInstallerError.unsafeArchiveEntry(
                "archive listing count mismatch: verbose=\(verboseLines.count), paths=\(pathLines.count)"
            )
        }
        for (verboseLine, memberPath) in zip(verboseLines, pathLines) {
            guard isAllowedTarModeLine(verboseLine) else {
                throw NeuralModelInstallerError.unsafeArchiveEntry(verboseLine)
            }
            try validateTarMemberPath(memberPath)
        }
    }

    /// Validate a `tar -tvzf` listing with a strict `-`/`d` entry-type allowlist and timestamp-anchored
    /// path extraction so whitespace in owner/group metadata cannot shift columns.
    public static func validateTarListing(_ listingOutput: String) throws {
        let lines = splitTarOutputLines(listingOutput)
        for line in lines {
            let trimmed = line.trimmingCharacters(in: CharacterSet(charactersIn: " \t"))
            guard !trimmed.isEmpty else { continue }
            guard isAllowedTarModeLine(trimmed) else {
                throw NeuralModelInstallerError.unsafeArchiveEntry(trimmed)
            }
            guard let entryPath = extractPathFromVerboseTarLine(trimmed) else {
                throw NeuralModelInstallerError.unsafeArchiveEntry(trimmed)
            }
            try validateTarMemberPath(entryPath)
        }
    }

    private static func splitTarOutputLines(_ output: String) -> [String] {
        guard !output.isEmpty else { return [] }
        var scalars = output.unicodeScalars[...]
        if scalars.last == "\n" {
            scalars = scalars.dropLast()
        }
        return scalars
            .split(separator: "\n", omittingEmptySubsequences: false)
            .map { String(String.UnicodeScalarView($0)) }
    }

    private static func isAllowedTarModeLine(_ line: String) -> Bool {
        guard let modeToken = line.split(
            maxSplits: 1,
            omittingEmptySubsequences: false,
            whereSeparator: { $0 == " " || $0 == "\t" }
        ).first,
              modeToken.count >= 10 else {
            return false
        }
        let chars = Array(modeToken)
        guard chars[0] == "-" || chars[0] == "d" else {
            return false
        }
        let permAllowed: Set<Character> = ["r", "w", "x", "s", "S", "t", "T", "-"]
        for idx in 1..<10 where !permAllowed.contains(chars[idx]) {
            return false
        }
        if chars.count > 10 {
            guard chars.count == 11, chars[10] == "@" || chars[10] == "+" || chars[10] == "." else {
                return false
            }
        }
        return true
    }

    private static func validateTarMemberPath(_ path: String) throws {
        guard !path.isEmpty else {
            throw NeuralModelInstallerError.unsafeArchiveEntry(path)
        }
        if path.hasPrefix("/") {
            throw NeuralModelInstallerError.unsafeArchiveEntry(path)
        }
        if path.unicodeScalars.contains(where: { scalar in
            scalar.value < 0x20 || (scalar.value >= 0x7F && scalar.value <= 0x9F)
                || scalar.value == 0x2028 || scalar.value == 0x2029
        }) {
            throw NeuralModelInstallerError.unsafeArchiveEntry(path)
        }
        let components = path.split(separator: "/", omittingEmptySubsequences: false)
        if components.contains("..") {
            throw NeuralModelInstallerError.unsafeArchiveEntry(path)
        }
    }

    private static func isAllASCIIDigits(_ s: Substring) -> Bool {
        !s.isEmpty && s.unicodeScalars.allSatisfy { $0.value >= 0x30 && $0.value <= 0x39 }
    }

    private static func isBSDTimeOrYear(_ s: Substring) -> Bool {
        if s.count == 4 && isAllASCIIDigits(s) {
            return true
        }
        let parts = s.split(separator: ":", omittingEmptySubsequences: false)
        return parts.count == 2 && parts[0].count == 2 && parts[1].count == 2
            && isAllASCIIDigits(parts[0]) && isAllASCIIDigits(parts[1])
    }

    private static func isISODate(_ s: Substring) -> Bool {
        let parts = s.split(separator: "-", omittingEmptySubsequences: false)
        return parts.count == 3 && parts[0].count == 4 && parts[1].count == 2 && parts[2].count == 2
            && isAllASCIIDigits(parts[0]) && isAllASCIIDigits(parts[1]) && isAllASCIIDigits(parts[2])
    }

    private static func isISOTime(_ s: Substring) -> Bool {
        let parts = s.split(separator: ":", omittingEmptySubsequences: false)
        guard parts.count == 2 || parts.count == 3 else { return false }
        return parts.allSatisfy { $0.count == 2 && isAllASCIIDigits($0) }
    }

    private static func extractPathFromVerboseTarLine(_ line: String) -> String? {
        let tokens = line.split(omittingEmptySubsequences: true, whereSeparator: { $0 == " " || $0 == "\t" })
        guard tokens.count >= 5 else { return nil }

        for i in 2..<tokens.count {
            guard isAllASCIIDigits(tokens[i]) else { continue }

            // BSD tar: <size> <Mon> <DD> <HH:MM|YYYY> <path>
            if i + 3 < tokens.count,
               tarMonthAbbreviations.contains(String(tokens[i + 1])),
               (1...2).contains(tokens[i + 2].count),
               isAllASCIIDigits(tokens[i + 2]),
               isBSDTimeOrYear(tokens[i + 3]) {
                let afterTimestamp = tokens[i + 3].endIndex
                guard afterTimestamp < line.endIndex, line[afterTimestamp] == " " else {
                    continue
                }
                let pathStart = line.index(after: afterTimestamp)
                guard pathStart < line.endIndex else { return nil }
                return String(line[pathStart...])
            }

            // GNU tar: <size> <YYYY-MM-DD> <HH:MM[:SS]> <path>
            if i + 2 < tokens.count,
               isISODate(tokens[i + 1]),
               isISOTime(tokens[i + 2]) {
                let afterTimestamp = tokens[i + 2].endIndex
                guard afterTimestamp < line.endIndex, line[afterTimestamp] == " " else {
                    continue
                }
                let pathStart = line.index(after: afterTimestamp)
                guard pathStart < line.endIndex else { return nil }
                return String(line[pathStart...])
            }
        }
        return nil
    }

    /// Parse the first 64-hex SHA-256 digest from a `.sha256` sidecar file (e.g. `shasum -a 256` output).
    public static func parseSHA256Sidecar(_ text: String) -> String? {
        guard let firstToken = text
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .split(whereSeparator: \.isWhitespace)
            .first else {
            return nil
        }
        let hex = firstToken.lowercased()
        guard hex.count == 64, hex.allSatisfy({ ($0 >= "0" && $0 <= "9") || ($0 >= "a" && $0 <= "f") }) else {
            return nil
        }
        return hex
    }

    /// Validate a model download URL: remote URLs must use `https://`, and `file://` URLs require explicit opt-in.
    public static func validateDownloadURL(
        _ urlString: String,
        allowLocalFileURL: Bool = false
    ) throws -> URL {
        let trimmed = urlString.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: trimmed),
              let scheme = url.scheme?.lowercased() else {
            throw NeuralModelInstallerError.invalidDownloadURL(urlString)
        }
        switch scheme {
        case "https":
            guard let host = url.host, !host.isEmpty else {
                throw NeuralModelInstallerError.invalidDownloadURL(urlString)
            }
            return url
        case "http":
            throw NeuralModelInstallerError.insecureDownloadURL(urlString)
        case "file":
            guard allowLocalFileURL, !url.path.isEmpty else {
                throw NeuralModelInstallerError.insecureDownloadURL(urlString)
            }
            return url
        default:
            throw NeuralModelInstallerError.invalidDownloadURL(urlString)
        }
    }

    /// Verify, safely extract, manifest-check, and atomically install a local `.tar.gz` model archive
    /// into `modelsRoot/neural` via versioned managed directories + atomic POSIX symlink replacement.
    public static func installFromLocalArchive(
        archiveURL: URL,
        expectedSHA256: String? = nil,
        modelsRoot: URL = defaultModelsRootURL,
        onStage: @Sendable (ModelInstallStage) -> Void = { _ in }
    ) throws -> InstalledModelInfo {
        let fm = FileManager.default

        if let expected = expectedSHA256?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           !expected.isEmpty {
            onStage(.verifyingArchive)
            guard let actual = ModelAssetManifest.sha256Hex(of: archiveURL) else {
                throw NeuralModelInstallerError.filesystemFailure("无法读取已下载的压缩包进行 SHA-256 校验。")
            }
            if !ModelAssetManifest.isValidSHA256Hex(expected) || actual != expected {
                throw NeuralModelInstallerError.archiveSHA256Mismatch(expected: expected, actual: actual)
            }
        }

        onStage(.extracting)
        let workDir = fm.temporaryDirectory.appendingPathComponent(
            "mixedinput-model-extract-\(UUID().uuidString)",
            isDirectory: true
        )
        try fm.createDirectory(at: workDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: workDir) }

        #if os(macOS)
        let verboseListing = try runProcess(
            executable: "/usr/bin/tar",
            arguments: ["-tvzf", archiveURL.path]
        )
        let pathsListing = try runProcess(
            executable: "/usr/bin/tar",
            arguments: ["-tzf", archiveURL.path]
        )
        try validateTarListing(verboseListing: verboseListing, pathsListing: pathsListing)

        _ = try runProcess(
            executable: "/usr/bin/tar",
            arguments: ["--no-same-owner", "--no-same-permissions", "-xzf", archiveURL.path, "-C", workDir.path]
        )
        #else
        throw NeuralModelInstallerError.archiveExtractionFailed("仅支持 macOS 平台解压安装")
        #endif

        guard let bundleDir = locateBundleDirectory(inside: workDir) else {
            throw NeuralModelInstallerError.missingDecoderModel
        }

        onStage(.verifyingManifest)
        switch ModelAssetManifest.loadAndVerify(in: bundleDir) {
        case .verified:
            break
        case .missing:
            throw NeuralModelInstallerError.missingManifest
        case .mismatch(_, let issues):
            throw NeuralModelInstallerError.manifestVerificationFailed(issues.joined(separator: "; "))
        case .invalidFormat(let reason):
            throw NeuralModelInstallerError.manifestVerificationFailed(reason)
        }

        onStage(.installing)
        try fm.createDirectory(at: modelsRoot, withIntermediateDirectories: true)

        let digest = ModelAssetManifest.bundleDigest12(in: bundleDir) ?? String(UUID().uuidString.prefix(12)).lowercased()
        let neuralLinkURL = modelsRoot.appendingPathComponent("neural", isDirectory: true)
        let prevLinkTarget = try? fm.destinationOfSymbolicLink(atPath: neuralLinkURL.path)

        var versionedName = "neural-\(digest)"
        if prevLinkTarget == versionedName || prevLinkTarget == modelsRoot.appendingPathComponent(versionedName).path {
            versionedName = "neural-\(digest)-\(Int(Date().timeIntervalSince1970))-\(String(UUID().uuidString.prefix(6)).lowercased())"
        }

        var versionedURL = modelsRoot.appendingPathComponent(versionedName, isDirectory: true)
        if fm.fileExists(atPath: versionedURL.path) {
            let markerPath = versionedURL.appendingPathComponent(managedMarkerFileName).path
            let isSymlink = (try? fm.destinationOfSymbolicLink(atPath: versionedURL.path)) != nil
            if isSymlink || !fm.fileExists(atPath: markerPath) {
                versionedName = "neural-\(digest)-\(Int(Date().timeIntervalSince1970))-\(String(UUID().uuidString.prefix(6)).lowercased())"
                versionedURL = modelsRoot.appendingPathComponent(versionedName, isDirectory: true)
            }
        }

        let stagingURL = modelsRoot.appendingPathComponent(
            ".\(versionedName).staging.\(UUID().uuidString.prefix(8))",
            isDirectory: true
        )
        defer { try? fm.removeItem(at: stagingURL) }

        do {
            try fm.copyItem(at: bundleDir, to: stagingURL)
            let markerContent = "managed_by=MixedInputManager\nbundle_sha12=\(digest)\n"
            try Data(markerContent.utf8).write(
                to: stagingURL.appendingPathComponent(managedMarkerFileName),
                options: .atomic
            )
            if fm.fileExists(atPath: versionedURL.path),
               fm.fileExists(atPath: versionedURL.appendingPathComponent(managedMarkerFileName).path) {
                try fm.removeItem(at: versionedURL)
            }
            try fm.moveItem(at: stagingURL, to: versionedURL)

            // If `models/neural` is a legacy plain directory (not a symlink), preserve it as a backup first.
            if prevLinkTarget == nil && fm.fileExists(atPath: neuralLinkURL.path) {
                let legacyBackup = modelsRoot.appendingPathComponent(
                    "neural-legacy-\(Int(Date().timeIntervalSince1970))",
                    isDirectory: true
                )
                try fm.moveItem(at: neuralLinkURL, to: legacyBackup)
            }

            try atomicReplaceSymlink(target: versionedName, at: neuralLinkURL, in: modelsRoot)
        } catch {
            try? fm.removeItem(at: versionedURL)
            throw NeuralModelInstallerError.filesystemFailure(error.localizedDescription)
        }

        pruneManagedOldBundles(in: modelsRoot, keepA: versionedName, keepB: prevLinkTarget)
        return inspectInstalled(modelsRoot: modelsRoot, verifyChecksums: false)
    }

    /// Trigger a synchronous hot-reload on the running `MixedInputEngine.xpc` via the authenticated control socket.
    /// Returns `nil` if `MixedInputEngine.xpc` is not currently running (it will automatically pick up the new models on launch).
    public static func reloadLiveEngine(timeoutSeconds: TimeInterval = 20.0) -> EngineStatusResponse? {
        #if os(macOS)
        return EngineControlClient.reloadEngine(timeoutSeconds: timeoutSeconds)
        #else
        return nil
        #endif
    }

    // MARK: - Internal Helpers

    private static func locateBundleDirectory(inside root: URL) -> URL? {
        let fm = FileManager.default
        if fm.fileExists(atPath: root.appendingPathComponent("decoder.mlmodelc").path) {
            return root
        }
        let nested = root.appendingPathComponent("neural", isDirectory: true)
        if fm.fileExists(atPath: nested.appendingPathComponent("decoder.mlmodelc").path) {
            return nested
        }
        guard let children = try? fm.contentsOfDirectory(
            at: root,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return nil
        }
        for child in children {
            if fm.fileExists(atPath: child.appendingPathComponent("decoder.mlmodelc").path) {
                return child
            }
            let sub = child.appendingPathComponent("neural", isDirectory: true)
            if fm.fileExists(atPath: sub.appendingPathComponent("decoder.mlmodelc").path) {
                return sub
            }
        }
        return nil
    }

    private static func atomicReplaceSymlink(target: String, at linkURL: URL, in rootDir: URL) throws {
        let fm = FileManager.default
        let tmpLink = rootDir.appendingPathComponent(".neural.link.\(UUID().uuidString.prefix(8))")
        try? fm.removeItem(at: tmpLink)
        try fm.createSymbolicLink(atPath: tmpLink.path, withDestinationPath: target)
        #if os(macOS)
        if Darwin.rename(tmpLink.path, linkURL.path) != 0 {
            let errNo = errno
            try? fm.removeItem(at: tmpLink)
            throw NeuralModelInstallerError.filesystemFailure("atomic rename symlink failed (errno=\(errNo))")
        }
        #else
        try? fm.removeItem(at: linkURL)
        try fm.moveItem(at: tmpLink, to: linkURL)
        #endif
    }

    private static func pruneManagedOldBundles(in modelsRoot: URL, keepA: String, keepB: String?) {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(
            at: modelsRoot,
            includingPropertiesForKeys: [.isDirectoryKey, .isSymbolicLinkKey],
            options: [.skipsHiddenFiles]
        ) else {
            return
        }
        let keepBName = keepB.map { URL(fileURLWithPath: $0).lastPathComponent }
        for entry in entries {
            let name = entry.lastPathComponent
            guard name.hasPrefix("neural-") else { continue }
            if name == keepA || name == keepBName || entry.path == keepB {
                continue
            }
            guard let vals = try? entry.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey]),
                  vals.isDirectory == true,
                  vals.isSymbolicLink != true else {
                continue
            }
            // Only remove directories explicitly marked as managed by MixedInput.
            let markerPath = entry.appendingPathComponent(managedMarkerFileName).path
            guard fm.fileExists(atPath: markerPath) else { continue }
            try? fm.removeItem(at: entry)
        }
    }

    private static func directoryByteSize(at url: URL) -> UInt64 {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: url,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else {
            return 0
        }
        var total: UInt64 = 0
        for case let fileURL as URL in enumerator {
            guard let vals = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  vals.isRegularFile == true,
                  let sz = vals.fileSize,
                  sz > 0 else {
                continue
            }
            total &+= UInt64(sz)
        }
        return total
    }

    #if os(macOS)
    private static func runProcess(executable: String, arguments: [String]) throws -> String {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        proc.arguments = arguments
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        try proc.run()
        let outData = try outPipe.fileHandleForReading.readToEnd() ?? Data()
        let errData = try errPipe.fileHandleForReading.readToEnd() ?? Data()
        proc.waitUntilExit()
        if proc.terminationStatus != 0 {
            let errText = String(data: errData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            throw NeuralModelInstallerError.archiveExtractionFailed(
                errText.isEmpty ? "exit code \(proc.terminationStatus)" : errText
            )
        }
        return String(data: outData, encoding: .utf8) ?? ""
    }
    #endif
}

private final class HTTPSOnlyRedirectDelegate: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        guard NeuralModelDownloadController.isAllowedRedirectRequest(request) else {
            task.cancel()
            completionHandler(nil)
            return
        }
        completionHandler(request)
    }
}

/// Streaming background downloader + verifier + atomic installer driven by `URLSessionDownloadDelegate`.
public final class NeuralModelDownloadController: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var session: URLSession?
    private var activeTask: URLSessionDownloadTask?
    private var isCancelledFlag = false
    private var sourceURL: URL?
    private var expectedSHA256: String?
    private var allowLocalFileURL: Bool = false
    private var modelsRoot: URL = NeuralModelInstaller.defaultModelsRootURL
    private var shouldReloadLiveEngine: Bool = true
    private var stageHandler: (@Sendable (ModelInstallStage) -> Void)?

    public override init() {
        super.init()
    }

    public static func isAllowedRedirectRequest(_ request: URLRequest) -> Bool {
        guard let url = request.url,
              url.scheme?.lowercased() == "https",
              let host = url.host,
              !host.isEmpty else {
            return false
        }
        return true
    }

    public func start(
        urlString: String = NeuralModelInstaller.defaultLatestReleaseURLString,
        expectedSHA256: String? = nil,
        allowLocalFileURL: Bool = false,
        modelsRoot: URL = NeuralModelInstaller.defaultModelsRootURL,
        reloadLiveEngine: Bool = true,
        onStage: @escaping @Sendable (ModelInstallStage) -> Void
    ) {
        let url: URL
        do {
            url = try NeuralModelInstaller.validateDownloadURL(
                urlString,
                allowLocalFileURL: allowLocalFileURL
            )
        } catch {
            onStage(.failed(error.localizedDescription))
            return
        }

        cancel()

        let config = URLSessionConfiguration.default
        config.waitsForConnectivity = true
        config.timeoutIntervalForRequest = 60
        config.timeoutIntervalForResource = 3600
        let newSession = URLSession(configuration: config, delegate: self, delegateQueue: nil)
        let task = newSession.downloadTask(with: url)

        lock.withLock {
            self.session = newSession
            self.activeTask = task
            self.isCancelledFlag = false
            self.sourceURL = url
            self.expectedSHA256 = expectedSHA256
            self.allowLocalFileURL = allowLocalFileURL
            self.modelsRoot = modelsRoot
            self.shouldReloadLiveEngine = reloadLiveEngine
            self.stageHandler = onStage
        }

        onStage(.connecting)
        task.resume()
    }

    public func cancel() {
        let (oldTask, oldSession, handler): (URLSessionDownloadTask?, URLSession?, (@Sendable (ModelInstallStage) -> Void)?) = lock.withLock {
            let hadActive = activeTask != nil
            isCancelledFlag = true
            let t = activeTask
            let s = session
            let h = hadActive ? stageHandler : nil
            activeTask = nil
            session = nil
            stageHandler = nil
            return (t, s, h)
        }
        oldTask?.cancel()
        oldSession?.invalidateAndCancel()
        handler?(.cancelled)
    }

    // MARK: - URLSessionTaskDelegate & URLSessionDownloadDelegate

    public func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        guard Self.isAllowedRedirectRequest(request) else {
            let target = request.url?.absoluteString ?? "(unknown)"
            finishWithError(NeuralModelInstallerError.insecureRedirect(target))
            completionHandler(nil)
            return
        }
        completionHandler(request)
    }

    public func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        let handler = lock.withLock { isCancelledFlag ? nil : stageHandler }
        handler?(.downloading(downloadedBytes: totalBytesWritten, totalBytes: totalBytesExpectedToWrite))
    }

    public func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        let ctx: (
            cancelled: Bool,
            sourceURL: URL?,
            expectedSHA: String?,
            allowLocalFile: Bool,
            modelsRoot: URL,
            reloadLive: Bool,
            handler: (@Sendable (ModelInstallStage) -> Void)?
        ) = lock.withLock {
            (
                isCancelledFlag,
                sourceURL,
                expectedSHA256,
                allowLocalFileURL,
                modelsRoot,
                shouldReloadLiveEngine,
                stageHandler
            )
        }
        guard !ctx.cancelled else { return }

        if let http = downloadTask.response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            finishWithError(
                NeuralModelInstallerError.httpFailure(
                    statusCode: http.statusCode,
                    url: ctx.sourceURL?.absoluteString ?? ""
                )
            )
            return
        }

        // Move downloaded file out of URLSession's ephemeral temp location immediately before delegate returns.
        let fm = FileManager.default
        let stableArchive = fm.temporaryDirectory.appendingPathComponent(
            "mixedinput-dl-\(UUID().uuidString).tar.gz"
        )
        do {
            try? fm.removeItem(at: stableArchive)
            try fm.moveItem(at: location, to: stableArchive)
        } catch {
            finishWithError(
                NeuralModelInstallerError.filesystemFailure("保存下载临时文件失败：\(error.localizedDescription)")
            )
            return
        }

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            defer { try? FileManager.default.removeItem(at: stableArchive) }
            guard let self else { return }

            var resolvedSHA = ctx.expectedSHA?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if resolvedSHA?.isEmpty == true {
                resolvedSHA = nil
            }
            if resolvedSHA == nil,
               let srcURL = ctx.sourceURL,
               let sidecarURL = URL(string: srcURL.absoluteString + ".sha256"),
               let sidecarText = Self.fetchOptionalSHA256Sidecar(
                   from: sidecarURL,
                   allowLocalFileURL: ctx.allowLocalFile
               ) {
                resolvedSHA = NeuralModelInstaller.parseSHA256Sidecar(sidecarText)
            }

            if self.lock.withLock({ self.isCancelledFlag }) { return }

            do {
                let info = try NeuralModelInstaller.installFromLocalArchive(
                    archiveURL: stableArchive,
                    expectedSHA256: resolvedSHA,
                    modelsRoot: ctx.modelsRoot,
                    onStage: { stage in
                        ctx.handler?(stage)
                    }
                )
                if self.lock.withLock({ self.isCancelledFlag }) { return }

                var liveReloaded = false
                if ctx.reloadLive {
                    ctx.handler?(.reloadingEngine)
                    if let status = NeuralModelInstaller.reloadLiveEngine(timeoutSeconds: 20.0),
                       status.isReady,
                       status.engineKind == "neural" {
                        liveReloaded = true
                    }
                }
                self.cleanupSession()
                ctx.handler?(.completed(info: info, liveReloaded: liveReloaded))
            } catch {
                self.finishWithError(error)
            }
        }
    }

    public func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard let error else { return }
        let cancelled = lock.withLock { isCancelledFlag }
        if cancelled || (error as NSError).code == NSURLErrorCancelled {
            cleanupSession()
            return
        }
        finishWithError(error)
    }

    private func finishWithError(_ error: Error) {
        let (oldTask, oldSession, handler): (URLSessionDownloadTask?, URLSession?, (@Sendable (ModelInstallStage) -> Void)?) = lock.withLock {
            guard !isCancelledFlag else { return (nil, nil, nil) }
            isCancelledFlag = true
            let t = activeTask
            let s = session
            let h = stageHandler
            activeTask = nil
            session = nil
            stageHandler = nil
            return (t, s, h)
        }
        oldTask?.cancel()
        oldSession?.invalidateAndCancel()
        handler?(.failed(error.localizedDescription))
    }

    private func cleanupSession() {
        let oldSession: URLSession? = lock.withLock {
            let s = session
            activeTask = nil
            session = nil
            stageHandler = nil
            return s
        }
        oldSession?.finishTasksAndInvalidate()
    }

    private static func fetchOptionalSHA256Sidecar(from url: URL, allowLocalFileURL: Bool) -> String? {
        if url.isFileURL {
            guard allowLocalFileURL else { return nil }
            return try? String(contentsOf: url, encoding: .utf8)
        }
        guard url.scheme?.lowercased() == "https" else {
            return nil
        }
        let sem = DispatchSemaphore(value: 0)
        final class Box: @unchecked Sendable {
            private let lock = NSLock()
            private var value: String?
            func set(_ v: String?) { lock.withLock { value = v } }
            func get() -> String? { lock.withLock { value } }
        }
        let box = Box()
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 8
        config.timeoutIntervalForResource = 10
        let redirectDelegate = HTTPSOnlyRedirectDelegate()
        let sigSession = URLSession(configuration: config, delegate: redirectDelegate, delegateQueue: nil)
        var req = URLRequest(url: url)
        req.timeoutInterval = 8
        let task = sigSession.dataTask(with: req) { data, response, _ in
            if let http = response as? HTTPURLResponse,
               (200...299).contains(http.statusCode),
               let data,
               let text = String(data: data, encoding: .utf8) {
                box.set(text)
            }
            sem.signal()
        }
        task.resume()
        _ = sem.wait(timeout: .now() + 9.0)
        sigSession.finishTasksAndInvalidate()
        return box.get()
    }
}

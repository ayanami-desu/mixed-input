import CryptoKit
import Darwin
import Foundation

/// Watches a user hotwords file (and its parent directory) for edits, atomic-rename saves,
/// creation, or deletion, invoking `onChange` after a short debounce window.
public final class HotwordsFileWatcher: @unchecked Sendable {
    private static let maxHashedFileSize: UInt64 = 1_048_576
    private static let digestChunkSize: Int = 16_384

    private struct FileMetadata: Equatable {
        let exists: Bool
        let modificationSeconds: Int64
        let modificationNanoseconds: Int64
        let fileSize: UInt64
        let inode: UInt64

        static let missing = FileMetadata(
            exists: false,
            modificationSeconds: 0,
            modificationNanoseconds: 0,
            fileSize: 0,
            inode: 0
        )
    }

    private struct FileSignature: Equatable {
        let metadata: FileMetadata
        let contentDigest: Data?
    }

    private let fileURL: URL
    private let parentURL: URL
    private let debounceInterval: TimeInterval
    private let onChange: @Sendable () -> Void

    private let queue = DispatchQueue(label: "io.mixedinput.hotwords.watcher", qos: .utility)
    private var dirSource: DispatchSourceFileSystemObject?
    private var fileSource: DispatchSourceFileSystemObject?
    private var debounceWorkItem: DispatchWorkItem?
    private var lastSignature: FileSignature
    private var pendingFileEvent = false
    private var contentReadCountLocked = 0
    private var stopped = false

    public init(
        url: URL,
        debounceInterval: TimeInterval = 0.15,
        onChange: @escaping @Sendable () -> Void
    ) {
        self.fileURL = url.standardizedFileURL
        self.parentURL = url.standardizedFileURL.deletingLastPathComponent()
        self.debounceInterval = max(debounceInterval, 0.01)
        self.onChange = onChange

        let initialMetadata = Self.readMetadata(for: self.fileURL)
        let initialDigest: Data? = initialMetadata.exists
            ? Self.computeContentDigest(for: self.fileURL, fileSize: initialMetadata.fileSize)
            : nil
        self.lastSignature = FileSignature(
            metadata: initialMetadata,
            contentDigest: initialDigest
        )

        queue.sync {
            startLocked()
        }
    }

    deinit {
        stop()
    }

    public func stop() {
        queue.sync {
            stopped = true
            pendingFileEvent = false
            debounceWorkItem?.cancel()
            debounceWorkItem = nil
            cancelFileSourceLocked()
            cancelDirSourceLocked()
        }
    }

    /// Number of post-init content digest reads performed on the target file (exposed for tests).
    internal var contentReadCount: Int {
        queue.sync { contentReadCountLocked }
    }

    /// Byte length of the currently retained content digest, or `nil` if absent (exposed for tests).
    internal var retainedDigestByteCount: Int? {
        queue.sync { lastSignature.contentDigest?.count }
    }

    private func startLocked() {
        guard !stopped else { return }
        try? FileManager.default.createDirectory(at: parentURL, withIntermediateDirectories: true)
        armDirSourceLocked()
        armFileSourceLocked()
    }

    private func makeWatchSourceLocked(
        path: String,
        eventMask: DispatchSource.FileSystemEvent,
        marksFileEvent: Bool
    ) -> DispatchSourceFileSystemObject? {
        let fd = open(path, O_EVTONLY)
        guard fd >= 0 else { return nil }
        let source = DispatchSource.makeFileSystemObjectSource(
            fileDescriptor: fd,
            eventMask: eventMask,
            queue: queue
        )
        source.setEventHandler { [weak self] in
            guard let self else { return }
            if marksFileEvent {
                self.pendingFileEvent = true
            }
            self.scheduleCheckLocked()
        }
        source.setCancelHandler { close(fd) }
        source.resume()
        return source
    }

    private func armDirSourceLocked() {
        cancelDirSourceLocked()
        dirSource = makeWatchSourceLocked(
            path: parentURL.path,
            eventMask: [.write, .rename, .delete],
            marksFileEvent: false
        )
    }

    private func armFileSourceLocked() {
        cancelFileSourceLocked()
        guard FileManager.default.fileExists(atPath: fileURL.path) else { return }
        fileSource = makeWatchSourceLocked(
            path: fileURL.path,
            eventMask: [.write, .extend, .rename, .delete, .attrib],
            marksFileEvent: true
        )
    }

    private func cancelDirSourceLocked() {
        dirSource?.cancel()
        dirSource = nil
    }

    private func cancelFileSourceLocked() {
        fileSource?.cancel()
        fileSource = nil
    }

    private func scheduleCheckLocked() {
        guard !stopped else { return }
        debounceWorkItem?.cancel()
        let item = DispatchWorkItem { [weak self] in
            self?.checkAndNotifyLocked()
        }
        debounceWorkItem = item
        queue.asyncAfter(deadline: .now() + debounceInterval, execute: item)
    }

    private func checkAndNotifyLocked() {
        guard !stopped else { return }
        let hadFileEvent = pendingFileEvent
        pendingFileEvent = false

        let currentMetadata = Self.readMetadata(for: fileURL)
        // Re-arm file watcher whenever inode or existence changes (covers atomic rename / delete / recreate).
        if currentMetadata.inode != lastSignature.metadata.inode
            || currentMetadata.exists != lastSignature.metadata.exists
        {
            armFileSourceLocked()
        }

        // Metadata short-circuit: when only the parent directory fired and target file metadata
        // is unchanged, skip opening and reading the target file completely.
        if currentMetadata == lastSignature.metadata && !hadFileEvent {
            return
        }

        let currentDigest: Data?
        if currentMetadata.exists && currentMetadata.fileSize <= Self.maxHashedFileSize {
            contentReadCountLocked += 1
            currentDigest = Self.computeContentDigest(for: fileURL, fileSize: currentMetadata.fileSize)
        } else {
            currentDigest = nil
        }

        let current = FileSignature(metadata: currentMetadata, contentDigest: currentDigest)
        guard current != lastSignature else { return }
        lastSignature = current
        onChange()
    }

    private static func readMetadata(for url: URL) -> FileMetadata {
        var st = stat()
        guard fstatat(AT_FDCWD, url.path, &st, 0) == 0 else {
            return .missing
        }
        return FileMetadata(
            exists: true,
            modificationSeconds: Int64(st.st_mtimespec.tv_sec),
            modificationNanoseconds: Int64(st.st_mtimespec.tv_nsec),
            fileSize: UInt64(max(0, st.st_size)),
            inode: UInt64(st.st_ino)
        )
    }

    private static func computeContentDigest(for url: URL, fileSize: UInt64) -> Data? {
        guard fileSize <= maxHashedFileSize else { return nil }
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { return nil }
        defer { close(fd) }

        var hasher = SHA256()
        var buffer = [UInt8](repeating: 0, count: digestChunkSize)
        var totalRead: UInt64 = 0

        while true {
            let bytesRead = buffer.withUnsafeMutableBytes { rawBuffer -> Int in
                guard let baseAddress = rawBuffer.baseAddress else { return -1 }
                return read(fd, baseAddress, rawBuffer.count)
            }
            if bytesRead > 0 {
                totalRead &+= UInt64(bytesRead)
                if totalRead > maxHashedFileSize {
                    return nil
                }
                buffer.withUnsafeBytes { rawBuffer in
                    hasher.update(bufferPointer: UnsafeRawBufferPointer(rebasing: rawBuffer.prefix(bytesRead)))
                }
            } else if bytesRead == 0 {
                break
            } else if errno == EINTR {
                continue
            } else {
                return nil
            }
        }

        return Data(hasher.finalize())
    }
}

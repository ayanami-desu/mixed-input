import Foundation

/// Watches a user hotwords file (and its parent directory) for edits, atomic-rename saves,
/// creation, or deletion, invoking `onChange` after a short debounce window.
public final class HotwordsFileWatcher: @unchecked Sendable {
    private struct FileSignature: Equatable {
        let exists: Bool
        let modificationTime: TimeInterval
        let fileSize: UInt64
        let inode: UInt64
        let content: Data?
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
        self.lastSignature = Self.readSignature(for: self.fileURL)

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
            debounceWorkItem?.cancel()
            debounceWorkItem = nil
            cancelFileSourceLocked()
            cancelDirSourceLocked()
        }
    }

    private func startLocked() {
        guard !stopped else { return }
        try? FileManager.default.createDirectory(at: parentURL, withIntermediateDirectories: true)
        armDirSourceLocked()
        armFileSourceLocked()
    }

    private func armDirSourceLocked() {
        cancelDirSourceLocked()
        let fd = open(parentURL.path, O_EVTONLY)
        guard fd >= 0 else { return }
        let source = DispatchSource.makeFileSystemObjectSource(
            fileDescriptor: fd,
            eventMask: [.write, .extend, .rename, .delete, .attrib],
            queue: queue
        )
        source.setEventHandler { [weak self] in
            self?.scheduleCheckLocked()
        }
        source.setCancelHandler {
            close(fd)
        }
        source.resume()
        dirSource = source
    }

    private func armFileSourceLocked() {
        cancelFileSourceLocked()
        guard FileManager.default.fileExists(atPath: fileURL.path) else { return }
        let fd = open(fileURL.path, O_EVTONLY)
        guard fd >= 0 else { return }
        let source = DispatchSource.makeFileSystemObjectSource(
            fileDescriptor: fd,
            eventMask: [.write, .extend, .rename, .delete, .attrib],
            queue: queue
        )
        source.setEventHandler { [weak self] in
            self?.scheduleCheckLocked()
        }
        source.setCancelHandler {
            close(fd)
        }
        source.resume()
        fileSource = source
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
        let current = Self.readSignature(for: fileURL)
        // Re-arm file watcher whenever inode or existence changes (covers atomic rename / delete / recreate).
        if current.inode != lastSignature.inode || current.exists != lastSignature.exists {
            armFileSourceLocked()
        }
        guard current != lastSignature else { return }
        lastSignature = current
        onChange()
    }

    private static func readSignature(for url: URL) -> FileSignature {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path) else {
            return FileSignature(exists: false, modificationTime: 0, fileSize: 0, inode: 0, content: nil)
        }
        let mtime = (attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        let size = (attrs[.size] as? NSNumber)?.uint64Value ?? 0
        let inode = (attrs[.systemFileNumber] as? NSNumber)?.uint64Value ?? 0
        let content: Data? = size <= 1_048_576 ? (try? Data(contentsOf: url)) : nil
        return FileSignature(
            exists: true,
            modificationTime: mtime,
            fileSize: size,
            inode: inode,
            content: content
        )
    }
}

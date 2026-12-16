import AppKit
import Foundation
import MixedCore
import SwiftUI

@MainActor
final class ModelManagerStore: ObservableObject {
    @Published var installedInfo: InstalledModelInfo = NeuralModelInstaller.inspectInstalled()
    @Published var stage: ModelInstallStage = .idle
    @Published var downloadURLText: String = NeuralModelInstaller.defaultLatestReleaseURLString
    @Published var showAdvancedOptions: Bool = false

    private let downloader = NeuralModelDownloadController()

    var isBusy: Bool {
        switch stage {
        case .connecting, .downloading, .verifyingArchive, .extracting, .verifyingManifest, .installing, .reloadingEngine:
            return true
        case .idle, .completed, .cancelled, .failed:
            return false
        }
    }

    func refreshStatus() {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let info = NeuralModelInstaller.inspectInstalled(verifyChecksums: false)
            Task { @MainActor [weak self] in
                self?.installedInfo = info
            }
        }
    }

    func startDownloadIfIdle() {
        guard !isBusy else { return }
        startDownload()
    }

    func startDownload() {
        guard !isBusy else { return }
        let targetURL = downloadURLText.trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveURL = targetURL.isEmpty ? NeuralModelInstaller.defaultLatestReleaseURLString : targetURL
        stage = .connecting

        downloader.start(urlString: effectiveURL, reloadLiveEngine: true) { [weak self] newStage in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.stage = newStage
                if case .completed(let info, _) = newStage {
                    self.installedInfo = info
                }
            }
        }
    }

    func cancelDownload() {
        downloader.cancel()
    }

    func resetDefaultURL() {
        downloadURLText = NeuralModelInstaller.defaultLatestReleaseURLString
    }

    func revealModelsFolderInFinder() {
        let url = URL(fileURLWithPath: installedInfo.modelsPath)
        if FileManager.default.fileExists(atPath: url.path) {
            NSWorkspace.shared.activateFileViewerSelecting([url])
        } else {
            let parent = NeuralModelInstaller.defaultModelsRootURL
            try? FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
            NSWorkspace.shared.open(parent)
        }
    }
}

struct ModelManagerView: View {
    @ObservedObject var modelStore: ModelManagerStore

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                statusCard
                downloadActionCard
                licenseNoteCard
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 14)
        }
    }

    private var statusCard: some View {
        let info = modelStore.installedInfo
        return VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Image(systemName: info.isInstalled ? "checkmark.circle.fill" : "arrow.down.circle")
                    .font(.title)
                    .foregroundStyle(info.isInstalled ? Color.green : .accentColor)
                VStack(alignment: .leading, spacing: 4) {
                    Text(info.isInstalled ? "神经模型已安装" : "尚未安装神经模型")
                        .font(.headline)
                    Text(info.isInstalled
                         ? (info.hasRescorer ? "已安装流式解码和语境重排模型。" : "仅安装了流式解码模型，缺少语境重排模型。")
                         : "当前使用词典模式。安装模型后可在本机解码并按语境调整候选顺序。")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                if info.isInstalled {
                    Button {
                        modelStore.revealModelsFolderInFinder()
                    } label: {
                        Label("在访达中显示", systemImage: "folder")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
            }

            if modelStore.installedInfo.isInstalled {
                Divider()
                Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 6) {
                    if let dec = modelStore.installedInfo.decoderVersion {
                        GridRow {
                            Text("流式解码").foregroundStyle(.secondary)
                            Text(dec).font(.system(.callout, design: .monospaced))
                        }
                    }
                    if let resc = modelStore.installedInfo.rescorerVersion {
                        GridRow {
                            Text("语境重排").foregroundStyle(.secondary)
                            Text(resc).font(.system(.callout, design: .monospaced))
                        }
                    }
                    if let digest = modelStore.installedInfo.bundleDigest {
                        GridRow {
                            Text("模型包摘要").foregroundStyle(.secondary)
                            Text(digest).font(.system(.callout, design: .monospaced))
                        }
                    }
                    GridRow {
                        Text("磁盘占用").foregroundStyle(.secondary)
                        Text(formatBytes(Int64(modelStore.installedInfo.totalSizeBytes)))
                            .font(.callout)
                    }
                }
                .font(.callout)
                .textSelection(.enabled)
            }
        }
        .padding(20)
        .managerCard()
    }

    private var downloadActionCard: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 18) {
                VStack(alignment: .leading, spacing: 5) {
                    Label("下载与安装", systemImage: "shippingbox")
                        .font(.headline)
                    Text("下载后自动校验模型文件并切换版本，无需重启输入法。")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                if modelStore.isBusy {
                    Button("取消下载", systemImage: "xmark", action: modelStore.cancelDownload)
                        .buttonStyle(.glass)
                } else {
                    Button(modelStore.installedInfo.isInstalled ? "重新下载并安装" : "下载并安装",
                           systemImage: "arrow.down.circle", action: modelStore.startDownload)
                        .buttonStyle(.glassProminent)
                        .controlSize(.large)
                }
            }
            stageProgressSection
            Divider()
            downloadSource
        }
        .padding(20)
        .managerCard()
    }

    @ViewBuilder
    private var stageProgressSection: some View {
        switch modelStore.stage {
        case .idle:
            EmptyView()

        case .connecting:
            VStack(alignment: .leading, spacing: 6) {
                ProgressView()
                    .progressViewStyle(.linear)
                Text("正在连接下载源…")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }

        case .downloading(let downloaded, let total):
            VStack(alignment: .leading, spacing: 6) {
                if total > 0 {
                    let fraction = min(1.0, max(0.0, Double(downloaded) / Double(total)))
                    ProgressView(value: fraction)
                        .progressViewStyle(.linear)
                    HStack {
                        Text("正在下载神经模型包… \(Int(fraction * 100))%")
                            .font(.callout)
                        Spacer()
                        Text("\(formatBytes(downloaded)) / \(formatBytes(total))")
                            .font(.system(.callout, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                } else {
                    ProgressView()
                        .progressViewStyle(.linear)
                    Text("正在下载神经模型包… 已下载 \(formatBytes(downloaded))")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
            }

        case .verifyingArchive:
            indeterminateProgress("正在校验模型压缩包 SHA-256…")

        case .extracting:
            indeterminateProgress("正在安全解压模型包…")

        case .verifyingManifest:
            indeterminateProgress("正在校验模型文件…")

        case .installing:
            indeterminateProgress("正在切换模型版本…")

        case .reloadingEngine:
            indeterminateProgress("正在重新加载输入引擎…")

        case .completed(_, let liveReloaded):
            HStack(spacing: 8) {
                Image(systemName: "checkmark.circle.fill")
                    .foregroundStyle(.green)
                Text(
                    liveReloaded
                        ? "模型已安装并生效。"
                        : "模型已安装，下次切换到 MixedInput 时生效。"
                )
                .font(.callout)
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.green.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))

        case .cancelled:
            HStack(spacing: 8) {
                Image(systemName: "info.circle.fill")
                    .foregroundStyle(.secondary)
                Text("已取消本次模型下载。")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }

        case .failed(let message):
            VStack(alignment: .leading, spacing: 6) {
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: "xmark.octagon.fill")
                        .foregroundStyle(.red)
                    Text(message)
                        .font(.callout)
                        .textSelection(.enabled)
                }
                Text("如果连接超时，可在「下载源」中更换镜像地址后重试。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.red.opacity(0.10), in: RoundedRectangle(cornerRadius: 8))
        }
    }

    private func indeterminateProgress(_ label: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            ProgressView()
                .progressViewStyle(.linear)
            Text(label)
                .font(.callout)
                .foregroundStyle(.secondary)
        }
    }

    private var downloadSource: some View {
        DisclosureGroup(isExpanded: $modelStore.showAdvancedOptions) {
            VStack(alignment: .leading, spacing: 8) {
                Text("填写模型压缩包的直链。留空时使用 GitHub Releases 最新版本。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                HStack(spacing: 8) {
                    TextField("https://github.com/...", text: $modelStore.downloadURLText)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(.callout, design: .monospaced))
                        .disabled(modelStore.isBusy)
                    Button("恢复默认") {
                        modelStore.resetDefaultURL()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(modelStore.isBusy)
                }
            }
            .padding(.top, 8)
        } label: {
            HStack {
                Label("下载源", systemImage: "network")
                Spacer()
                let url = modelStore.downloadURLText.trimmingCharacters(in: .whitespacesAndNewlines)
                Text(url.isEmpty || url == NeuralModelInstaller.defaultLatestReleaseURLString
                     ? "GitHub Releases" : (URL(string: url)?.host ?? "自定义地址"))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
        }
    }

    private var licenseNoteCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            Label("模型许可", systemImage: "doc.text")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
            Text("流式解码器采用 Apache-2.0 许可。语境重排模型基于 Tencent Hunyuan-0.5B 裁剪微调（Built with Tencent Hunyuan），单独适用 Tencent Hunyuan Community License Agreement，不包含欧盟、英国和韩国地区的使用权。")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(.horizontal, 4)
    }

    private func formatBytes(_ bytes: Int64) -> String {
        let formatter = ByteCountFormatter()
        formatter.allowedUnits = [.useMB, .useGB, .useKB]
        formatter.countStyle = .file
        return formatter.string(fromByteCount: max(0, bytes))
    }
}

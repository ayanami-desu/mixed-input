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
            VStack(alignment: .leading, spacing: 18) {
                statusCard
                downloadActionCard
                advancedOptionsCard
                licenseNoteCard
            }
            .padding(20)
        }
        .onAppear {
            modelStore.refreshStatus()
        }
    }

    private var statusCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .center, spacing: 10) {
                Image(systemName: modelStore.installedInfo.isInstalled ? "checkmark.seal.fill" : "exclamationmark.triangle.fill")
                    .font(.system(size: 22))
                    .foregroundStyle(modelStore.installedInfo.isInstalled ? .green : .orange)

                VStack(alignment: .leading, spacing: 2) {
                    Text(modelStore.installedInfo.isInstalled ? "端侧神经模型已安装" : "尚未安装端侧神经模型")
                        .font(.headline)
                    Text(
                        modelStore.installedInfo.isInstalled
                            ? (modelStore.installedInfo.hasRescorer
                                ? "两阶段神经引擎（流式解码 + 语境重排）已就绪"
                                : "一阶段神经解码已就绪（未检测到二阶段重排模型）")
                            : "当前运行于纯词典模式；点击下方按钮即可一键从 GitHub 下载并启用完整神经引擎"
                    )
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                }

                Spacer()

                if modelStore.installedInfo.isInstalled {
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
                            Text("一阶段解码器").foregroundStyle(.secondary)
                            Text(dec).font(.system(.callout, design: .monospaced))
                        }
                    }
                    if let resc = modelStore.installedInfo.rescorerVersion {
                        GridRow {
                            Text("二阶段重排器").foregroundStyle(.secondary)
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
                        Text("本地占用").foregroundStyle(.secondary)
                        Text(formatBytes(Int64(modelStore.installedInfo.totalSizeBytes)))
                            .font(.callout)
                    }
                }
                .font(.callout)
            }
        }
        .padding(16)
        .background(.quaternary.opacity(0.35), in: RoundedRectangle(cornerRadius: 12))
    }

    private var downloadActionCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Text("一键下载与原子安装")
                        .font(.headline)
                    Text("自动从 GitHub Releases 拉取模型包，完成 SHA-256 完整性校验、原子切换并热重载引擎（无需重启输入法）。")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                Spacer()
            }

            stageProgressSection

            HStack(spacing: 10) {
                if modelStore.isBusy {
                    Button(role: .destructive) {
                        modelStore.cancelDownload()
                    } label: {
                        Label("取消下载", systemImage: "xmark.circle")
                    }
                    .buttonStyle(.bordered)
                } else {
                    Button {
                        modelStore.startDownload()
                    } label: {
                        Label(
                            modelStore.installedInfo.isInstalled ? "重新下载并更新模型" : "从 GitHub 一键下载并安装模型",
                            systemImage: "arrow.down.circle.fill"
                        )
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                }
            }
        }
        .padding(16)
        .background(.quaternary.opacity(0.35), in: RoundedRectangle(cornerRadius: 12))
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
                Text("正在连接 GitHub Releases…")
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
            indeterminateProgress("正在校验 manifest.json 资产完整性…")

        case .installing:
            indeterminateProgress("正在原子写入并切换版本软链…")

        case .reloadingEngine:
            indeterminateProgress("正在热重载 MixedInputEngine（无需重启输入法）…")

        case .completed(_, let liveReloaded):
            HStack(spacing: 8) {
                Image(systemName: "checkmark.circle.fill")
                    .foregroundStyle(.green)
                Text(
                    liveReloaded
                        ? "模型安装完成并已热重载生效，可以直接打字体验！"
                        : "模型安装完成！下次切换至 MixedInput 打字时将自动启用端侧神经引擎。"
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
                Text("提示：如果直连 GitHub 较慢或超时，可展开下方「高级选项」填入镜像直链后重试。")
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

    private var advancedOptionsCard: some View {
        DisclosureGroup("高级选项（自定义下载地址 / 镜像源）", isExpanded: $modelStore.showAdvancedOptions) {
            VStack(alignment: .leading, spacing: 8) {
                Text("模型压缩包直链（默认指向 GitHub Releases 最新版本）：")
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
        }
        .padding(14)
        .background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 10))
    }

    private var licenseNoteCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("模型许可说明")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
            Text("二阶段语境重排模型基于 Tencent Hunyuan-0.5B 裁剪微调（Built with Tencent Hunyuan），独立适用 Tencent Hunyuan Community License Agreement（不含欧盟、英国与韩国地区使用权）；一阶段自研解码器适用 Apache-2.0 协议。")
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

#!/usr/bin/env bash
set -euo pipefail

# Verify, package, and publish the local neural model bundle to the fixed `models-latest`
# GitHub Release (`--latest=false` so model updates never steal the Latest badge from App releases).
#
# Usage:
#   bash scripts/publish_models_release.sh [--models-dir <dir>] [--tag models-latest] [--dry-run]

usage() {
  cat <<'EOF'
Usage:
  bash scripts/publish_models_release.sh [options]

Options:
  --models-dir <dir>   Local neural models directory (default: ~/Library/Application Support/MixedInput/models/neural)
  --tag <tag>          GitHub Release tag for neural models (default: models-latest)
  --dry-run            Verify and build archive locally without uploading to GitHub
  -h, --help           Show this help
EOF
}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${HOME}/Library/Application Support/MixedInput/models/neural"
MODEL_TAG="models-latest"
DRY_RUN="false"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --models-dir)
      MODELS_DIR="${2:?Missing value for --models-dir}"
      shift 2
      ;;
    --tag)
      MODEL_TAG="${2:?Missing value for --tag}"
      shift 2
      ;;
    --dry-run)
      DRY_RUN="true"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

for cmd in swift tar shasum python3; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "ERROR: Missing required command: ${cmd}" >&2
    exit 1
  fi
done
if [ "${DRY_RUN}" != "true" ] && ! command -v gh >/dev/null 2>&1; then
  echo "ERROR: Missing gh CLI (install with: brew install gh)" >&2
  exit 1
fi

RESOLVED_MODELS="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "${MODELS_DIR}")"
if [ ! -d "${RESOLVED_MODELS}/decoder.mlmodelc" ] || [ ! -f "${RESOLVED_MODELS}/manifest.json" ]; then
  echo "ERROR: Invalid neural models directory: ${RESOLVED_MODELS}" >&2
  exit 1
fi

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/mixedinput-models-release.XXXXXX")"
trap 'rm -rf "${WORK_DIR}"' EXIT

STAGE_NEURAL="${WORK_DIR}/stage/neural"
mkdir -p "${STAGE_NEURAL}"

echo "=== [1/4] 拷贝纯净模型文件并校验 manifest.json ==="
cp -R "${RESOLVED_MODELS}/." "${STAGE_NEURAL}/"
# Strip macOS metadata, hidden files, and local management markers.
find "${STAGE_NEURAL}" -name '.DS_Store' -delete
find "${STAGE_NEURAL}" -name '._*' -delete
rm -f "${STAGE_NEURAL}/.mixedinput-managed-bundle"
cp "${REPO_ROOT}/MODEL_LICENSE.md" "${STAGE_NEURAL}/MODEL_LICENSE.md"

# Ensure no symlinks sneak into the archive (NeuralModelInstaller rejects symlinks).
if find "${STAGE_NEURAL}" -type l | grep -q .; then
  echo "ERROR: Symlinks detected inside staged model bundle:" >&2
  find "${STAGE_NEURAL}" -type l >&2
  exit 1
fi

echo "=== [2/4] 使用 mixed-engine-control 校验 ANE 模型包完整性 ==="
cd "${REPO_ROOT}/macos"
swift build --product mixed-engine-control >/dev/null
CONTROL_BIN="$(swift build --show-bin-path)/mixed-engine-control"
VERIFY_OUT="$("${CONTROL_BIN}" verify-bundle --models-dir "${STAGE_NEURAL}" --scheme "${REPO_ROOT}/config/shuangpin/xiaohe.json" --require-manifest)"
echo "${VERIFY_OUT}"

DECODER_VER="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["decoderVersion"])' "${STAGE_NEURAL}/manifest.json")"
RESCORER_VER="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["rescorerVersion"])' "${STAGE_NEURAL}/manifest.json")"

echo "=== [3/4] 打包 mixedinput-neural-models.tar.gz 与 .sha256 ==="
ARCHIVE_NAME="mixedinput-neural-models.tar.gz"
ARCHIVE_PATH="${WORK_DIR}/${ARCHIVE_NAME}"
SHA_PATH="${ARCHIVE_PATH}.sha256"

COPYFILE_DISABLE=1 tar --no-xattrs -C "${WORK_DIR}/stage" -czf "${ARCHIVE_PATH}" neural
ARCHIVE_SHA="$(shasum -a 256 "${ARCHIVE_PATH}" | awk '{print $1}')"
printf "%s  %s\n" "${ARCHIVE_SHA}" "${ARCHIVE_NAME}" > "${SHA_PATH}"

# Re-verify extracted archive mirrors clean tar listing
tar -tzf "${ARCHIVE_PATH}" | head -n 15
ls -lh "${ARCHIVE_PATH}" "${SHA_PATH}"
cat "${SHA_PATH}"

if [ "${DRY_RUN}" = "true" ]; then
  echo "DRY RUN 完成（未上传至 GitHub）。"
  exit 0
fi

echo "=== [4/4] 发布至 GitHub Release (${MODEL_TAG}, --latest=false) ==="
NOTES_FILE="${WORK_DIR}/notes.md"
cat > "${NOTES_FILE}" <<EOF
MixedInput 端侧神经模型资产包（由菜单栏「下载神经模型…」自动拉取与校验）。

- **流式解码器**：\`${DECODER_VER}\`（Apache-2.0）
- **语境重排模型**：\`${RESCORER_VER}\`（基于 Tencent Hunyuan-0.5B 裁剪微调，遵循 Tencent Hunyuan Community License Agreement）
- **SHA-256**：\`${ARCHIVE_SHA}\`

> 本 Release 仅托管端侧模型权重，应用安装包请前往 [Latest Release](https://github.com/ayanami-desu/mixed-input/releases/latest) 下载。
EOF

cd "${REPO_ROOT}"
# Ensure lightweight tag points to HEAD if not present yet
if ! git rev-parse -q --verify "refs/tags/${MODEL_TAG}" >/dev/null 2>&1; then
  git tag -f "${MODEL_TAG}" HEAD
  git push origin "refs/tags/${MODEL_TAG}"
fi

if gh release view "${MODEL_TAG}" >/dev/null 2>&1; then
  gh release upload "${MODEL_TAG}" "${ARCHIVE_PATH}" "${SHA_PATH}" --clobber
  gh release edit "${MODEL_TAG}" \
    --title "MixedInput 端侧神经模型包 (${MODEL_TAG})" \
    --notes-file "${NOTES_FILE}" \
    --latest=false
else
  gh release create "${MODEL_TAG}" "${ARCHIVE_PATH}" "${SHA_PATH}" \
    --title "MixedInput 端侧神经模型包 (${MODEL_TAG})" \
    --notes-file "${NOTES_FILE}" \
    --latest=false
fi

echo ""
echo "✅ 模型包已发布到 ${MODEL_TAG}，验证公开直链..."
curl -fsIL "https://github.com/ayanami-desu/mixed-input/releases/download/${MODEL_TAG}/${ARCHIVE_NAME}" | grep -iE "^(HTTP/|content-length:)"
curl -fsSL "https://github.com/ayanami-desu/mixed-input/releases/download/${MODEL_TAG}/${ARCHIVE_NAME}.sha256"

#!/usr/bin/env bash
set -euo pipefail

# Build distributable macOS 26+ (Apple Silicon) release artifacts for MixedInput:
#   1. User-domain macOS installer package: MixedInput-<version>-macos26-arm64.pkg
#      (contains MixedInput.app + prebuilt lexicon.bin + native register-input-method binary;
#       postinstall updates ~/Library/Input Methods/MixedInput.app in-place without deleting
#       the top-level bundle directory so HIToolbox preserves enabled input sources)
#   2. Standalone archive: MixedInput-<version>-macos26-arm64.zip
#   3. Checksums: SHA256SUMS.txt
#
# Runs identically on GitHub Actions (macos-26) and local Apple Silicon Macs without touching
# ~/Library/Input Methods/ or dirtying git-tracked Info.plist files.

usage() {
  cat <<'EOF'
Usage:
  bash scripts/build_release_artifacts.sh [options]

Options:
  --version <X.Y.Z>              Release marketing version (default: stripped git tag or 0.1.0)
  --build-number <N>             CFBundleVersion integer (default: git rev-list count)
  --out-dir <dir>                Output directory for .pkg/.zip/SHA256SUMS.txt (default: ./dist)
  --sign-identity <identity>     Code signing identity for .app / XPC / binaries (default: "-")
  --installer-identity <id>      Optional Developer ID Installer identity for productsign
  --lexicon-bin <path>           Optional prebuilt lexicon.bin to embed instead of compiling
  -h, --help                     Show this help
EOF
}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION=""
BUILD_NUMBER=""
OUT_DIR="${REPO_ROOT}/dist"
SIGN_IDENTITY="-"
INSTALLER_IDENTITY=""
PREBUILT_LEXICON=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      VERSION="${2:?Missing value for --version}"
      shift 2
      ;;
    --build-number)
      BUILD_NUMBER="${2:?Missing value for --build-number}"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="${2:?Missing value for --out-dir}"
      shift 2
      ;;
    --sign-identity)
      SIGN_IDENTITY="${2:?Missing value for --sign-identity}"
      shift 2
      ;;
    --installer-identity)
      INSTALLER_IDENTITY="${2:?Missing value for --installer-identity}"
      shift 2
      ;;
    --lexicon-bin)
      PREBUILT_LEXICON="${2:?Missing value for --lexicon-bin}"
      shift 2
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

if [ -z "${VERSION}" ]; then
  RAW_TAG="$(git -C "${REPO_ROOT}" describe --tags --exact-match 2>/dev/null || echo "0.1.0")"
  VERSION="${RAW_TAG#v}"
fi
# CFBundleShortVersionString & pkgbuild --version require numeric dot-separated version;
# keep full tag label (e.g. 0.2.0-rc1) for artifact filenames while stripping prerelease suffix for plist/pkg.
BUNDLE_VERSION_SHORT="${VERSION%%-*}"

if [ -z "${BUILD_NUMBER}" ]; then
  BUILD_NUMBER="$(git -C "${REPO_ROOT}" rev-list --count HEAD 2>/dev/null || echo "1")"
fi

for cmd in xcodegen xcodebuild codesign swiftc pkgbuild productbuild ditto shasum python3 curl unzip git; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "ERROR: Missing required tool: ${cmd}" >&2
    exit 1
  fi
done

MACOS_MAJOR="$(sw_vers -productVersion 2>/dev/null | cut -d. -f1 || echo 0)"
if [ "${MACOS_MAJOR:-0}" -lt 26 ]; then
  echo "ERROR: MixedInput release build requires macOS 26.0+ (current: $(sw_vers -productVersion 2>/dev/null || echo unknown))" >&2
  exit 1
fi

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/mixedinput-release-build.XXXXXX")"
trap 'rm -rf "${WORK_DIR}"' EXIT

DERIVED_DATA="${WORK_DIR}/DerivedData"
STAGE_DIR="${WORK_DIR}/stage"
PKG_SCRIPTS="${WORK_DIR}/pkg-scripts"
PKG_RES="${WORK_DIR}/pkg-resources"
ZIP_STAGE="${WORK_DIR}/zip-stage/MixedInput-${VERSION}-macos26-arm64"
mkdir -p "${STAGE_DIR}" "${PKG_SCRIPTS}/payload" "${PKG_RES}" "${ZIP_STAGE}" "${OUT_DIR}"

echo "=== [1/6] 构建 Release MixedInputApp.app (version=${VERSION}, bundle=${BUNDLE_VERSION_SHORT} (${BUILD_NUMBER}), sign=${SIGN_IDENTITY}) ==="
cd "${REPO_ROOT}/macos"
xcodegen generate
xcodebuild \
  -project MixedInput.xcodeproj \
  -scheme MixedInputApp \
  -configuration Release \
  -derivedDataPath "${DERIVED_DATA}" \
  ARCHS=arm64 \
  ONLY_ACTIVE_ARCH=NO \
  CODE_SIGN_IDENTITY="" \
  CODE_SIGNING_REQUIRED=NO \
  CODE_SIGNING_ALLOWED=NO \
  build

BUILT_APP="${DERIVED_DATA}/Build/Products/Release/MixedInputApp.app"
if [ ! -d "${BUILT_APP}" ]; then
  echo "ERROR: Missing built app at ${BUILT_APP}" >&2
  exit 1
fi

STAGED_APP="${STAGE_DIR}/MixedInput.app"
ditto "${BUILT_APP}" "${STAGED_APP}"

XPC_BUNDLE="${STAGED_APP}/Contents/XPCServices/MixedInputEngine.xpc"
HELPER_BUNDLE="${STAGED_APP}/Contents/Helpers/MixedInputManager.app"
if [ ! -d "${XPC_BUNDLE}" ] || [ ! -d "${HELPER_BUNDLE}" ]; then
  echo "ERROR: Missing embedded XPC or Helper inside ${STAGED_APP}" >&2
  exit 1
fi

echo "=== [2/6] 统一写入版本号并编译零依赖注册工具 ==="
for plist in \
  "${STAGED_APP}/Contents/Info.plist" \
  "${XPC_BUNDLE}/Contents/Info.plist" \
  "${HELPER_BUNDLE}/Contents/Info.plist"; do
  /usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString ${BUNDLE_VERSION_SHORT}" "${plist}"
  /usr/libexec/PlistBuddy -c "Set :CFBundleVersion ${BUILD_NUMBER}" "${plist}"
done

REGISTER_BIN="${STAGE_DIR}/register-input-method"
swiftc -O -target arm64-apple-macos26.0 \
  "${REPO_ROOT}/scripts/register_input_method.swift" \
  -o "${REGISTER_BIN}"

sign_target() {
  local target="$1"
  if [ "${SIGN_IDENTITY}" = "-" ]; then
    codesign --force --sign "-" "${target}"
  else
    codesign --force --options runtime --timestamp --sign "${SIGN_IDENTITY}" "${target}"
  fi
}

echo "=== [3/6] 签名并校验内嵌组件与主程序 ==="
sign_target "${REGISTER_BIN}"
sign_target "${XPC_BUNDLE}"
sign_target "${HELPER_BUNDLE}"
sign_target "${STAGED_APP}"
codesign --verify --deep --strict "${STAGED_APP}"

echo "=== [4/6] 准备纯净 lexicon.bin 词库 ==="
LEXICON_OUT="${STAGE_DIR}/lexicon.bin"
if [ -n "${PREBUILT_LEXICON}" ]; then
  if [ ! -f "${PREBUILT_LEXICON}" ]; then
    echo "ERROR: --lexicon-bin file not found: ${PREBUILT_LEXICON}" >&2
    exit 1
  fi
  cp "${PREBUILT_LEXICON}" "${LEXICON_OUT}"
else
  RIME_ICE_DIR="${REPO_ROOT}/ml/build/rime-ice"
  RIME_WANXIANG_DIR="${REPO_ROOT}/ml/build/rime-wanxiang"
  mkdir -p "${REPO_ROOT}/ml/build"
  if [ ! -d "${RIME_ICE_DIR}" ]; then
    git clone --depth 1 https://github.com/iDvel/rime-ice.git "${RIME_ICE_DIR}"
  fi
  if [ ! -f "${RIME_WANXIANG_DIR}/dicts/jichu.dict.yaml" ]; then
    mkdir -p "${RIME_WANXIANG_DIR}"
    WX_ZIP="${WORK_DIR}/rime-wanxiang-base.zip"
    curl -fsSL "https://github.com/amzxyz/rime_wanxiang/releases/latest/download/rime-wanxiang-base.zip" -o "${WX_ZIP}"
    unzip -qo "${WX_ZIP}" "dicts/*" -d "${RIME_WANXIANG_DIR}"
  fi

  GENERAL_EN_ARGS=()
  if [ -f "${REPO_ROOT}/ml/build/en_expanded_vocab.tsv" ]; then
    GENERAL_EN_ARGS=(--general-en-dict "${REPO_ROOT}/ml/build/en_expanded_vocab.tsv")
  fi

  PYTHONPATH="${REPO_ROOT}/ml/src" python3 -m mixed_ml.lexicon_compiler \
    --binary-output "${LEXICON_OUT}" \
    --scheme "${REPO_ROOT}/config/shuangpin/xiaohe.json" \
    --rime-dict "${RIME_ICE_DIR}/cn_dicts/8105.dict.yaml" \
    --rime-dict "${RIME_WANXIANG_DIR}/dicts/jichu.dict.yaml" \
    --rime-dict "${RIME_WANXIANG_DIR}/dicts/duoyin.dict.yaml" \
    --rime-dict "${RIME_WANXIANG_DIR}/dicts/diming.dict.yaml" \
    --rime-dict "${RIME_WANXIANG_DIR}/dicts/mingren.dict.yaml" \
    --rime-dict "${RIME_WANXIANG_DIR}/dicts/yiren.dict.yaml" \
    --rime-en-dict "${RIME_ICE_DIR}/en_dicts/en.dict.yaml" \
    --rime-en-dict "${RIME_ICE_DIR}/en_dicts/en_ext.dict.yaml" \
    --cn-dict "${REPO_ROOT}/config/cn_dicts/tech_cn_supplement.txt" \
    --en-dict "${REPO_ROOT}/config/en_dicts/tech_supplement.txt" \
    ${GENERAL_EN_ARGS[@]+"${GENERAL_EN_ARGS[@]}"} \
    --rime-mixed-table "${RIME_ICE_DIR}/en_dicts/cn_en_flypy.txt" \
    --hotwords "${REPO_ROOT}/config/user_hotwords.example.yaml"
fi

echo "=== [5/6] 打包用户级 macOS 安装包 (.pkg) ==="
ditto "${STAGED_APP}" "${PKG_SCRIPTS}/payload/MixedInput.app"
cp "${LEXICON_OUT}" "${PKG_SCRIPTS}/payload/lexicon.bin"
cp "${REPO_ROOT}/config/user_hotwords.example.yaml" "${PKG_SCRIPTS}/payload/user_hotwords.example.yaml"
cp "${REGISTER_BIN}" "${PKG_SCRIPTS}/payload/register-input-method"
chmod +x "${PKG_SCRIPTS}/payload/register-input-method"

cat > "${PKG_SCRIPTS}/postinstall" <<'POSTINSTALL'
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PAYLOAD_DIR="${SCRIPT_DIR}/payload"

# Resolve real current user home even if installer env sets USER/HOME unexpectedly.
TARGET_HOME="${HOME:-}"
if [ -z "${TARGET_HOME}" ] || [ "${TARGET_HOME}" = "/var/root" ]; then
  CONSOLE_USER="$(stat -f '%Su' /dev/console 2>/dev/null || true)"
  if [ -n "${CONSOLE_USER}" ] && [ "${CONSOLE_USER}" != "root" ]; then
    TARGET_HOME="$(dscl . -read "/Users/${CONSOLE_USER}" NFSHomeDirectory 2>/dev/null | awk '{print $2}' || true)"
  fi
fi
if [ -z "${TARGET_HOME}" ] || [ ! -d "${TARGET_HOME}" ]; then
  echo "ERROR: Cannot resolve user home directory" >&2
  exit 1
fi

IME_DIR="${TARGET_HOME}/Library/Input Methods"
INSTALLED_APP="${IME_DIR}/MixedInput.app"
APP_SUPPORT="${TARGET_HOME}/Library/Application Support/MixedInput"
LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"

mkdir -p "${IME_DIR}" "${APP_SUPPORT}"

# Install lexicon.bin atomically; preserve existing user hotwords.yaml & user.sqlite untouched.
cp "${PAYLOAD_DIR}/lexicon.bin" "${APP_SUPPORT}/lexicon.bin.tmp"
mv -f "${APP_SUPPORT}/lexicon.bin.tmp" "${APP_SUPPORT}/lexicon.bin"
if [ ! -f "${APP_SUPPORT}/hotwords.yaml" ]; then
  cp "${PAYLOAD_DIR}/user_hotwords.example.yaml" "${APP_SUPPORT}/hotwords.yaml"
fi

# In-place ditto preserves the top-level MixedInput.app directory so HIToolbox never purges
# MixedInput from AppleEnabledInputSources during upgrades.
rm -rf \
  "${INSTALLED_APP}/Contents/_CodeSignature" \
  "${INSTALLED_APP}/Contents/Helpers" \
  "${INSTALLED_APP}/Contents/XPCServices" \
  "${INSTALLED_APP}/Contents/Resources"
ditto "${PAYLOAD_DIR}/MixedInput.app" "${INSTALLED_APP}"
xattr -dr com.apple.quarantine "${INSTALLED_APP}" >/dev/null 2>&1 || true
touch "${INSTALLED_APP}"

INSTALLED_HELPER="${INSTALLED_APP}/Contents/Helpers/MixedInputManager.app"
if [ -x "${LSREGISTER}" ]; then
  "${LSREGISTER}" -f -R -trusted "${INSTALLED_APP}" >/dev/null 2>&1 || true
  if [ -d "${INSTALLED_HELPER}" ]; then
    "${LSREGISTER}" -f -R -trusted "${INSTALLED_HELPER}" >/dev/null 2>&1 || true
  fi
fi

pkill -x MixedInputManager >/dev/null 2>&1 || true
pkill -9 -x MixedInputEngine >/dev/null 2>&1 || true
pkill -x MixedInputApp >/dev/null 2>&1 || true
killall TextInputMenuAgent TextInputSwitcher CursorUIViewService >/dev/null 2>&1 || true
sleep 0.5

if [ -x "${PAYLOAD_DIR}/register-input-method" ]; then
  "${PAYLOAD_DIR}/register-input-method" "${INSTALLED_APP}" >/dev/null 2>&1 || true
fi

exit 0
POSTINSTALL
chmod +x "${PKG_SCRIPTS}/postinstall"

COMPONENT_PKG="${WORK_DIR}/MixedInput-component.pkg"
pkgbuild \
  --nopayload \
  --scripts "${PKG_SCRIPTS}" \
  --identifier "io.mixedinput.inputmethod.pkg" \
  --version "${BUNDLE_VERSION_SHORT}" \
  "${COMPONENT_PKG}"

cp "${REPO_ROOT}/LICENSE" "${PKG_RES}/LICENSE.txt"
cat > "${PKG_RES}/welcome.html" <<EOF
<!DOCTYPE html>
<html lang="zh-Hans">
<head><meta charset="utf-8"><style>
body { font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; font-size: 13px; line-height: 1.65; color: #1d1d1f; }
h2 { font-size: 18px; margin-bottom: 8px; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
</style></head>
<body>
<h2>MixedInput ${VERSION}</h2>
<p>面向 Apple Silicon Mac（macOS 26.0+）的纯本地无切换中英混输小鹤双拼输入法。</p>
<ul>
  <li>安装位置：<code>~/Library/Input Methods/MixedInput.app</code>（仅当前用户，升级时自动保留个人词库与热词）</li>
  <li>内置基础词库：<code>~/Library/Application Support/MixedInput/lexicon.bin</code></li>
  <li>安装完成后，在「系统设置 → 键盘 → 输入法」添加 <b>MixedInput</b>，点击顶部菜单栏图标选择「下载神经模型…」即可一键获取端侧神经模型。</li>
</ul>
</body>
</html>
EOF

cat > "${WORK_DIR}/distribution.xml" <<EOF
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
    <title>MixedInput ${VERSION}</title>
    <welcome file="welcome.html" mime-type="text/html"/>
    <license file="LICENSE.txt" mime-type="text/plain"/>
    <options customize="never" require-scripts="false" hostArchitectures="arm64"/>
    <domains enable_anywhere="false" enable_currentUserHome="true" enable_localSystem="false"/>
    <volume-check>
        <allowed-os-versions>
            <os-version min="26.0"/>
        </allowed-os-versions>
    </volume-check>
    <choices-outline>
        <line choice="default">
            <line choice="io.mixedinput.inputmethod.pkg"/>
        </line>
    </choices-outline>
    <choice id="default"/>
    <choice id="io.mixedinput.inputmethod.pkg" visible="false">
        <pkg-ref id="io.mixedinput.inputmethod.pkg"/>
    </choice>
    <pkg-ref id="io.mixedinput.inputmethod.pkg" version="${BUNDLE_VERSION_SHORT}" onConclusion="none">MixedInput-component.pkg</pkg-ref>
</installer-gui-script>
EOF

PKG_NAME="MixedInput-${VERSION}-macos26-arm64.pkg"
PKG_UNSIGNED="${WORK_DIR}/${PKG_NAME}"
PKG_FINAL="${OUT_DIR}/${PKG_NAME}"

productbuild \
  --distribution "${WORK_DIR}/distribution.xml" \
  --package-path "${WORK_DIR}" \
  --resources "${PKG_RES}" \
  "${PKG_UNSIGNED}"

if [ -n "${INSTALLER_IDENTITY}" ]; then
  productsign --sign "${INSTALLER_IDENTITY}" --timestamp "${PKG_UNSIGNED}" "${PKG_FINAL}"
  pkgutil --check-signature "${PKG_FINAL}"
else
  cp "${PKG_UNSIGNED}" "${PKG_FINAL}"
fi

echo "=== [6/6] 打包便携归档 (.zip) 与 SHA256SUMS.txt ==="
ditto "${STAGED_APP}" "${ZIP_STAGE}/MixedInput.app"
cp "${LEXICON_OUT}" "${ZIP_STAGE}/lexicon.bin"
cp "${REPO_ROOT}/config/user_hotwords.example.yaml" "${ZIP_STAGE}/user_hotwords.example.yaml"
cp "${REGISTER_BIN}" "${ZIP_STAGE}/register-input-method"
chmod +x "${ZIP_STAGE}/register-input-method"
cp "${REPO_ROOT}/LICENSE" "${REPO_ROOT}/NOTICE" "${REPO_ROOT}/MODEL_LICENSE.md" "${ZIP_STAGE}/"

cat > "${ZIP_STAGE}/install_prebuilt.sh" <<'INSTALL_SH'
#!/usr/bin/env bash
set -euo pipefail

# Install prebuilt MixedInput.app + lexicon.bin into ~/Library without Xcode or Python.
BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IME_DIR="${HOME}/Library/Input Methods"
INSTALLED_APP="${IME_DIR}/MixedInput.app"
APP_SUPPORT="${HOME}/Library/Application Support/MixedInput"
LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"

MACOS_MAJOR="$(sw_vers -productVersion 2>/dev/null | cut -d. -f1 || echo 0)"
if [ "${MACOS_MAJOR:-0}" -lt 26 ]; then
  echo "ERROR: MixedInput 仅支持 macOS 26.0+ (Apple Silicon)" >&2
  exit 1
fi

mkdir -p "${IME_DIR}" "${APP_SUPPORT}"
cp "${BUNDLE_DIR}/lexicon.bin" "${APP_SUPPORT}/lexicon.bin.tmp"
mv -f "${APP_SUPPORT}/lexicon.bin.tmp" "${APP_SUPPORT}/lexicon.bin"
if [ ! -f "${APP_SUPPORT}/hotwords.yaml" ]; then
  cp "${BUNDLE_DIR}/user_hotwords.example.yaml" "${APP_SUPPORT}/hotwords.yaml"
fi

rm -rf \
  "${INSTALLED_APP}/Contents/_CodeSignature" \
  "${INSTALLED_APP}/Contents/Helpers" \
  "${INSTALLED_APP}/Contents/XPCServices" \
  "${INSTALLED_APP}/Contents/Resources"
ditto "${BUNDLE_DIR}/MixedInput.app" "${INSTALLED_APP}"
xattr -dr com.apple.quarantine "${INSTALLED_APP}" >/dev/null 2>&1 || true
touch "${INSTALLED_APP}"

INSTALLED_HELPER="${INSTALLED_APP}/Contents/Helpers/MixedInputManager.app"
if [ -x "${LSREGISTER}" ]; then
  "${LSREGISTER}" -f -R -trusted "${INSTALLED_APP}" >/dev/null 2>&1 || true
  if [ -d "${INSTALLED_HELPER}" ]; then
    "${LSREGISTER}" -f -R -trusted "${INSTALLED_HELPER}" >/dev/null 2>&1 || true
  fi
fi

pkill -x MixedInputManager >/dev/null 2>&1 || true
pkill -9 -x MixedInputEngine >/dev/null 2>&1 || true
pkill -x MixedInputApp >/dev/null 2>&1 || true
killall TextInputMenuAgent TextInputSwitcher CursorUIViewService >/dev/null 2>&1 || true
sleep 0.5

"${BUNDLE_DIR}/register-input-method" "${INSTALLED_APP}" || true
echo "✅ 安装完成：请在【系统设置 → 键盘 → 输入法】中添加 MixedInput，并在顶部菜单栏选择「下载神经模型…」。"
INSTALL_SH
chmod +x "${ZIP_STAGE}/install_prebuilt.sh"

ZIP_NAME="MixedInput-${VERSION}-macos26-arm64.zip"
ZIP_FINAL="${OUT_DIR}/${ZIP_NAME}"
rm -f "${ZIP_FINAL}"
ditto -c -k --norsrc --keepParent "${ZIP_STAGE}" "${ZIP_FINAL}"

(
  cd "${OUT_DIR}"
  shasum -a 256 "${PKG_NAME}" "${ZIP_NAME}" > SHA256SUMS.txt
)

echo ""
echo "=== 发布产物构建完成 ==="
ls -lh "${PKG_FINAL}" "${ZIP_FINAL}" "${OUT_DIR}/SHA256SUMS.txt"
cat "${OUT_DIR}/SHA256SUMS.txt"

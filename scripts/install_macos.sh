#!/usr/bin/env bash
set -euo pipefail

# One-click macOS 26+ (Apple Silicon) setup, lexicon compilation, Xcode build, and InputMethod installation.
# Usage: bash scripts/install_macos.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_SUPPORT="${HOME}/Library/Application Support/MixedInput"
HOTWORDS_DST="${APP_SUPPORT}/hotwords.yaml"
IME_INSTALL_DIR="${HOME}/Library/Input Methods"
DERIVED_DATA="${REPO_ROOT}/macos/.build/DerivedData"

trap 'rm -rf "${DERIVED_DATA}"' EXIT

echo "=== [1/6] 检查前置依赖与系统版本 ==="
MACOS_MAJOR="$(sw_vers -productVersion 2>/dev/null | cut -d. -f1 || echo 0)"
if [ "${MACOS_MAJOR:-0}" -lt 26 ]; then
  echo "ERROR: MixedInput 仅支持 macOS 26.0+ (Apple Silicon)，当前系统版本: $(sw_vers -productVersion 2>/dev/null || echo unknown)" >&2
  exit 1
fi
for cmd in git python3 xcodebuild xcodegen curl unzip; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "缺少依赖: ${cmd}"
    if [ "${cmd}" = "xcodegen" ]; then
      echo "请先执行: brew install xcodegen"
    fi
    exit 1
  fi
done

echo "=== [2/6] 编译词库 lexicon.bin (万象 CC BY 4.0 + config 声明式词表) ==="
mkdir -p "${APP_SUPPORT}" "$(dirname "${HOTWORDS_DST}")" "${IME_INSTALL_DIR}"
if [ ! -f "${HOTWORDS_DST}" ]; then
  cp "${REPO_ROOT}/config/user_hotwords.example.yaml" "${HOTWORDS_DST}"
  echo "已初始化用户热词表: ${HOTWORDS_DST}"
fi

bash "${REPO_ROOT}/scripts/compile_lexicon.sh" \
  --output "${APP_SUPPORT}/lexicon.bin"

echo "=== [3/6] 生成 Xcode 工程 (XcodeGen) ==="
cd "${REPO_ROOT}/macos"
xcodegen generate

SIGN_IDENTITY="${MIXEDINPUT_CODESIGN_IDENTITY:-}"
if [ -z "${SIGN_IDENTITY}" ]; then
  SIGN_IDENTITY="$(security find-identity -v -p codesigning 2>/dev/null | sed -n 's/.*"\(MixedInput Dev\)".*/\1/p' | head -1 || true)"
fi
if [ -z "${SIGN_IDENTITY}" ]; then
  SIGN_IDENTITY="-"
fi

echo "=== [4/6] 编译 Release 版 MixedInputApp (外壳 + XPC 独立引擎, 签名: ${SIGN_IDENTITY}) ==="
xcodebuild \
  -project MixedInput.xcodeproj \
  -scheme MixedInputApp \
  -configuration Release \
  -derivedDataPath "${DERIVED_DATA}" \
  CODE_SIGN_IDENTITY="${SIGN_IDENTITY}" \
  CODE_SIGN_STYLE=Manual \
  DEVELOPMENT_TEAM="" \
  build

BUILT_APP="${DERIVED_DATA}/Build/Products/Release/MixedInputApp.app"
if [ ! -d "${BUILT_APP}" ]; then
  echo "未找到构建产物: ${BUILT_APP}"
  exit 1
fi
if [ -d "${BUILT_APP}/Contents/XPCServices/MixedInputEngine.xpc" ]; then
  codesign --force --sign "${SIGN_IDENTITY}" "${BUILT_APP}/Contents/XPCServices/MixedInputEngine.xpc"
fi
if [ -d "${BUILT_APP}/Contents/Helpers/MixedInputManager.app" ]; then
  codesign --force --sign "${SIGN_IDENTITY}" "${BUILT_APP}/Contents/Helpers/MixedInputManager.app"
fi
codesign --force --sign "${SIGN_IDENTITY}" "${BUILT_APP}"
codesign --verify --deep --strict "${BUILT_APP}"

echo "=== [5/6] 就地安装至 ${IME_INSTALL_DIR}/MixedInput.app ==="
# In-place ditto avoids momentarily deleting the bundle, which would cause HIToolbox
# to purge MixedInput from AppleEnabledInputSources; clear stale Contents subdirs first.
rm -rf "${IME_INSTALL_DIR}/MixedInput.app/Contents/_CodeSignature" \
       "${IME_INSTALL_DIR}/MixedInput.app/Contents/Helpers" \
       "${IME_INSTALL_DIR}/MixedInput.app/Contents/XPCServices" \
       "${IME_INSTALL_DIR}/MixedInput.app/Contents/Resources"
ditto "${BUILT_APP}" "${IME_INSTALL_DIR}/MixedInput.app"
LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
INSTALLED_HELPER="${IME_INSTALL_DIR}/MixedInput.app/Contents/Helpers/MixedInputManager.app"
if [ -x "${LSREGISTER}" ]; then
  "${LSREGISTER}" -u "${BUILT_APP}" >/dev/null 2>&1 || true
  if [ -d "${BUILT_APP}/Contents/Helpers/MixedInputManager.app" ]; then
    "${LSREGISTER}" -u "${BUILT_APP}/Contents/Helpers/MixedInputManager.app" >/dev/null 2>&1 || true
  fi
  rm -rf "${DERIVED_DATA}"
  "${LSREGISTER}" -f -R -trusted "${IME_INSTALL_DIR}/MixedInput.app" >/dev/null 2>&1 || true
  if [ -d "${INSTALLED_HELPER}" ]; then
    "${LSREGISTER}" -f -R -trusted "${INSTALLED_HELPER}" >/dev/null 2>&1 || true
  fi
fi
pkill -x MixedInputManager >/dev/null 2>&1 || true
if [ -d "${INSTALLED_HELPER}" ]; then
  open -n -g -j -W -a "${INSTALLED_HELPER}" --args --prewarm >/dev/null 2>&1 || true
fi
pkill -x MixedInputApp >/dev/null 2>&1 || true

echo "=== [6/6] 注册输入源并刷新输入法菜单（通常无需注销） ==="
if command -v swift >/dev/null 2>&1; then
  swift "${REPO_ROOT}/scripts/register_input_method.swift" "${IME_INSTALL_DIR}/MixedInput.app" || true
fi
killall TextInputMenuAgent TextInputSwitcher CursorUIViewService >/dev/null 2>&1 || true

echo ""
echo "✅ 安装完成！"
echo "1. 打开【系统设置 → 键盘 → 输入法】添加 MixedInput；如列表未刷新，重新打开系统设置即可。"
echo "2. 仍不可见时注销并重新登录 macOS（或重启）作为兜底。"
echo "3. 切换到 MixedInput 后，点击顶部菜单栏 MixedInput 图标 →「下载神经模型…」即可一键从 GitHub 下载并启用端侧神经引擎。"
echo "4. 只读二进制词库: ${APP_SUPPORT}/lexicon.bin"
echo "5. 个人记忆库: ${APP_SUPPORT}/user.sqlite"
echo "6. 用户热词路径: ${HOTWORDS_DST}"

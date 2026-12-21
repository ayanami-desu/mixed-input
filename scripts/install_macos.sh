#!/usr/bin/env bash
set -euo pipefail

# One-click macOS 26+ (Apple Silicon) setup, lexicon compilation, Xcode build, and InputMethod installation.
# Usage: bash scripts/install_macos.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/lib/macos_common.sh
source "${REPO_ROOT}/scripts/lib/macos_common.sh"

APP_SUPPORT="${HOME}/Library/Application Support/MixedInput"
HOTWORDS_DST="${APP_SUPPORT}/hotwords.yaml"
IME_INSTALL_DIR="${HOME}/Library/Input Methods"
INSTALLED_APP="${IME_INSTALL_DIR}/MixedInput.app"
DERIVED_DATA="${REPO_ROOT}/macos/.build/DerivedData"
BUILT_APP="${DERIVED_DATA}/Build/Products/Release/MixedInputApp.app"

trap 'rm -rf "${DERIVED_DATA}"' EXIT

echo "=== [1/5] 检查前置依赖与系统版本 ==="
mixedinput_require_macos_26
for cmd in git python3 xcodebuild xcodegen curl unzip; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "缺少依赖: ${cmd}"
    if [ "${cmd}" = "xcodegen" ]; then
      echo "请先执行: brew install xcodegen"
    fi
    exit 1
  fi
done

echo "=== [2/5] 编译词库 lexicon.bin (万象 CC BY 4.0 + config 声明式词表) ==="
mkdir -p "${APP_SUPPORT}" "$(dirname "${HOTWORDS_DST}")" "${IME_INSTALL_DIR}"
if [ ! -f "${HOTWORDS_DST}" ]; then
  cp "${REPO_ROOT}/config/user_hotwords.example.yaml" "${HOTWORDS_DST}"
  echo "已初始化用户热词表: ${HOTWORDS_DST}"
fi

bash "${REPO_ROOT}/scripts/compile_lexicon.sh" \
  --output "${APP_SUPPORT}/lexicon.bin"

SIGN_IDENTITY="$(mixedinput_resolve_dev_sign_identity)"
echo "=== [3/5] 生成工程并编译 Release 版 MixedInputApp (外壳 + XPC 独立引擎, 签名: ${SIGN_IDENTITY}) ==="
mixedinput_build_and_sign_local_app "${REPO_ROOT}" "${DERIVED_DATA}" "${SIGN_IDENTITY}"

echo "=== [4/5] 就地安装至 ${INSTALLED_APP} 并刷新系统注册 ==="
mixedinput_install_app_inplace "${BUILT_APP}" "${INSTALLED_APP}"
mixedinput_refresh_ime_bundle "${BUILT_APP}" "${DERIVED_DATA}" "${INSTALLED_APP}"

echo "=== [5/5] 注册输入源并刷新输入法菜单（通常无需注销） ==="
if command -v swift >/dev/null 2>&1; then
  swift "${REPO_ROOT}/scripts/register_input_method.swift" "${INSTALLED_APP}" || true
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

#!/usr/bin/env bash
set -euo pipefail

# One-click macOS (Apple Silicon) setup, lexicon compilation, Xcode build, and InputMethod installation.
# Usage: bash scripts/install_macos.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_SUPPORT="${HOME}/Library/Application Support/MixedInput"
HOTWORDS_DST="${HOME}/.config/mixed-input/hotwords.yaml"
IME_INSTALL_DIR="${HOME}/Library/Input Methods"
RIME_ICE_DIR="${REPO_ROOT}/ml/build/rime-ice"
RIME_WANXIANG_DIR="${REPO_ROOT}/ml/build/rime-wanxiang"

echo "=== [1/6] 检查前置依赖 ==="
for cmd in git python3 xcodebuild xcodegen curl unzip; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "缺少依赖: ${cmd}"
    if [ "${cmd}" = "xcodegen" ]; then
      echo "请先执行: brew install xcodegen"
    fi
    exit 1
  fi
done

echo "=== [2/6] 准备万象中文多字词库 + 雾凇单字/英文词库并编译 lexicon.bin ==="
mkdir -p "${APP_SUPPORT}" "$(dirname "${HOTWORDS_DST}")" "${IME_INSTALL_DIR}"
if [ ! -f "${HOTWORDS_DST}" ]; then
  cp "${REPO_ROOT}/config/user_hotwords.example.yaml" "${HOTWORDS_DST}"
  echo "已初始化用户热词表: ${HOTWORDS_DST}"
fi

if [ ! -d "${RIME_ICE_DIR}" ]; then
  git clone --depth 1 https://github.com/iDvel/rime-ice.git "${RIME_ICE_DIR}"
fi

if [ ! -f "${RIME_WANXIANG_DIR}/dicts/jichu.dict.yaml" ]; then
  mkdir -p "${RIME_WANXIANG_DIR}"
  WX_ZIP="$(mktemp /tmp/rime-wanxiang-base.XXXXXX.zip)"
  echo "正在下载万象拼音 Base 词库 (CC BY 4.0)..."
  curl -fsSL "https://github.com/amzxyz/rime_wanxiang/releases/latest/download/rime-wanxiang-base.zip" -o "${WX_ZIP}"
  unzip -qo "${WX_ZIP}" "dicts/*" -d "${RIME_WANXIANG_DIR}"
  rm -f "${WX_ZIP}"
fi

if [ ! -f "${APP_SUPPORT}/wanxiang-lts-zh-hans.gram" ]; then
  echo "正在下载万象语法模型 wanxiang-lts-zh-hans.gram (~366 MiB)..."
  curl -fsSL "https://github.com/amzxyz/RIME-LMDG/releases/download/LTS/wanxiang-lts-zh-hans.gram" -o "${APP_SUPPORT}/wanxiang-lts-zh-hans.gram"
fi

GRAM_ARGS=()
if [ -f "${APP_SUPPORT}/wanxiang-lts-zh-hans.gram" ]; then
  GRAM_ARGS=(--gram "${APP_SUPPORT}/wanxiang-lts-zh-hans.gram")
fi

CLASS_LM_ARGS=()
if [ -f "${REPO_ROOT}/config/class_lm.json" ]; then
  CLASS_LM_ARGS=(--class-lm "${REPO_ROOT}/config/class_lm.json")
fi

GENERAL_EN_ARGS=()
if [ -f "${REPO_ROOT}/ml/build/en_expanded_vocab.tsv" ]; then
  GENERAL_EN_ARGS=(--general-en-dict "${REPO_ROOT}/ml/build/en_expanded_vocab.tsv")
fi

if [ -f "${APP_SUPPORT}/lexicon.sqlite" ] && [ ! -f "${APP_SUPPORT}/user.sqlite" ]; then
  echo "检测到旧版 lexicon.sqlite，将保留其中的 user_freq / user_context_margin 供首次启动自动迁移至 user.sqlite。"
fi

PYTHONPATH="${REPO_ROOT}/ml/src" python3 -m mixed_ml.lexicon_compiler \
  --binary-output "${APP_SUPPORT}/lexicon.bin" \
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
  --hotwords "${HOTWORDS_DST}" \
  ${CLASS_LM_ARGS[@]+"${CLASS_LM_ARGS[@]}"} \
  ${GRAM_ARGS[@]+"${GRAM_ARGS[@]}"}

echo "=== [3/6] 生成 Xcode 工程 (XcodeGen) ==="
cd "${REPO_ROOT}/macos"
xcodegen generate

echo "=== [4/6] 编译 Release 版 MixedInputApp (纯 Swift 单进程) ==="
DERIVED_DATA="${REPO_ROOT}/macos/.build/DerivedData"
xcodebuild \
  -project MixedInput.xcodeproj \
  -scheme MixedInputApp \
  -configuration Release \
  -derivedDataPath "${DERIVED_DATA}" \
  CODE_SIGN_IDENTITY="-" \
  CODE_SIGN_STYLE=Manual \
  DEVELOPMENT_TEAM="" \
  build

BUILT_APP="${DERIVED_DATA}/Build/Products/Release/MixedInputApp.app"
if [ ! -d "${BUILT_APP}" ]; then
  echo "未找到构建产物: ${BUILT_APP}"
  exit 1
fi

echo "=== [5/6] 就地安装至 ${IME_INSTALL_DIR}/MixedInput.app ==="
# In-place ditto avoids momentarily deleting the bundle, which would cause HIToolbox
# to purge MixedInput from AppleEnabledInputSources; clear stale Contents subdirs first.
rm -rf "${IME_INSTALL_DIR}/MixedInput.app/Contents/_CodeSignature" \
       "${IME_INSTALL_DIR}/MixedInput.app/Contents/Helpers" \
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
if [ -d "${INSTALLED_HELPER}" ]; then
  open -g -j -W -a "${INSTALLED_HELPER}" --args --prewarm >/dev/null 2>&1 || true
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
echo "3. 如需深度前文上下文，请点击输入法菜单栏中的【授权辅助功能权限】。"
echo "4. 只读二进制词库: ${APP_SUPPORT}/lexicon.bin"
echo "5. 个人记忆库: ${APP_SUPPORT}/user.sqlite（首次启动自动迁移旧 lexicon.sqlite）"
echo "6. 用户热词路径: ${HOTWORDS_DST}"
echo "7. 英文统计语言模型（可选）: ${APP_SUPPORT}/en_lm.bin"

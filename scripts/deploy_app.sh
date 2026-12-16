#!/usr/bin/env bash
set -euo pipefail

# Full macOS Release rebuild + signed in-place deploy + forced IMK refresh.
# Use this ONLY when changing the outer IMK shell (`MixedInputApp`), UI, or XPC protocol.
# For engine/model/decoder updates without disconnecting open apps, use `bash scripts/hot_update_engine.sh`.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DERIVED_DATA="${REPO_ROOT}/macos/.build/DerivedData"
BUILT_APP="${DERIVED_DATA}/Build/Products/Release/MixedInputApp.app"
INSTALLED_APP="${HOME}/Library/Input Methods/MixedInput.app"
LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"

trap 'rm -rf "${DERIVED_DATA}"' EXIT

# A stable local signing identity ("MixedInput Dev") keeps TCC/Accessibility grants valid across rebuilds;
# falls back to ad-hoc ("-") if not yet created via `bash scripts/setup_dev_cert.sh`.
SIGN_IDENTITY="${MIXEDINPUT_CODESIGN_IDENTITY:-}"
if [ -z "${SIGN_IDENTITY}" ]; then
  SIGN_IDENTITY="$(security find-identity -v -p codesigning 2>/dev/null | sed -n 's/.*"\(MixedInput Dev\)".*/\1/p' | head -1 || true)"
fi
if [ -z "${SIGN_IDENTITY}" ]; then
  SIGN_IDENTITY="-"
fi

echo "=== [1/5] 生成工程并编译 Release (签名: ${SIGN_IDENTITY}) ==="
cd "${REPO_ROOT}/macos"
xcodegen generate
xcodebuild \
  -project MixedInput.xcodeproj \
  -scheme MixedInputApp \
  -configuration Release \
  -derivedDataPath "${DERIVED_DATA}" \
  CODE_SIGN_IDENTITY="${SIGN_IDENTITY}" \
  CODE_SIGN_STYLE=Manual \
  DEVELOPMENT_TEAM="" \
  build

echo "=== [2/5] 校验并重签内嵌 XPC 引擎、Helper 与主程序 ==="
XPC_IN_BUILD="${BUILT_APP}/Contents/XPCServices/MixedInputEngine.xpc"
if [ ! -d "${XPC_IN_BUILD}" ]; then
  echo "ERROR: Missing embedded XPC service at ${XPC_IN_BUILD}" >&2
  exit 1
fi
codesign --force --sign "${SIGN_IDENTITY}" "${XPC_IN_BUILD}"

HELPER_IN_BUILD="${BUILT_APP}/Contents/Helpers/MixedInputManager.app"
if [ -d "${HELPER_IN_BUILD}" ]; then
  codesign --force --sign "${SIGN_IDENTITY}" "${HELPER_IN_BUILD}"
fi
codesign --force --sign "${SIGN_IDENTITY}" "${BUILT_APP}"
codesign --verify --deep --strict "${BUILT_APP}"

echo "=== [3/5] 就地安装至 ${INSTALLED_APP} ==="
mkdir -p "${HOME}/Library/Input Methods"
# Keep the top-level .app folder intact so HIToolbox never purges MixedInput from enabled input sources.
rm -rf \
  "${INSTALLED_APP}/Contents/_CodeSignature" \
  "${INSTALLED_APP}/Contents/Helpers" \
  "${INSTALLED_APP}/Contents/XPCServices" \
  "${INSTALLED_APP}/Contents/Resources"
ditto "${BUILT_APP}" "${INSTALLED_APP}"
touch "${INSTALLED_APP}"
codesign --verify --deep --strict "${INSTALLED_APP}"

echo "=== [4/5] 清理构建缓存并刷新 LaunchServices ==="
if [ -x "${LSREGISTER}" ]; then
  "${LSREGISTER}" -u "${BUILT_APP}" >/dev/null 2>&1 || true
  if [ -d "${HELPER_IN_BUILD}" ]; then
    "${LSREGISTER}" -u "${HELPER_IN_BUILD}" >/dev/null 2>&1 || true
  fi
fi
rm -rf "${DERIVED_DATA}"
INSTALLED_HELPER="${INSTALLED_APP}/Contents/Helpers/MixedInputManager.app"
if [ -x "${LSREGISTER}" ]; then
  "${LSREGISTER}" -f -R -trusted "${INSTALLED_APP}" >/dev/null 2>&1 || true
  if [ -d "${INSTALLED_HELPER}" ]; then
    "${LSREGISTER}" -f -R -trusted "${INSTALLED_HELPER}" >/dev/null 2>&1 || true
  fi
fi

pkill -x MixedInputManager >/dev/null 2>&1 || true
if [ -d "${INSTALLED_HELPER}" ]; then
  open -n -g -j -W -a "${INSTALLED_HELPER}" --args --prewarm >/dev/null 2>&1 || true
fi

echo "=== [5/5] 重启 IMK 外壳与独立引擎进程 ==="
pkill -9 -x MixedInputEngine >/dev/null 2>&1 || true
pkill -x MixedInputApp >/dev/null 2>&1 || true
killall TextInputMenuAgent TextInputSwitcher KeyboardSettings KeyboardSettingsIntents >/dev/null 2>&1 || true
pkill -9 -x CursorUIViewService >/dev/null 2>&1 || true
sleep 0.6

swift "${REPO_ROOT}/scripts/register_input_method.swift" "${INSTALLED_APP}" || true

swift - <<'SWIFT'
import Carbon
import Foundation

func findSource(_ targetID: String) -> TISInputSource? {
    guard let list = TISCreateInputSourceList(nil, true)?.takeRetainedValue() as? [TISInputSource] else { return nil }
    for src in list {
        if let ptr = TISGetInputSourceProperty(src, kTISPropertyInputSourceID) {
            let id = Unmanaged<CFString>.fromOpaque(ptr).takeUnretainedValue() as String
            if id == targetID { return src }
        }
    }
    return nil
}

if let abc = findSource("com.apple.keylayout.ABC") {
    _ = TISSelectInputSource(abc)
    Thread.sleep(forTimeInterval: 0.35)
}
if let mixed = findSource("io.mixedinput.inputmethod.MixedInput.xiaohe") {
    _ = TISSelectInputSource(mixed)
    Thread.sleep(forTimeInterval: 0.5)
}
SWIFT

echo ""
echo "=== 部署状态检查 ==="
codesign --verify --deep --strict "${INSTALLED_APP}" && echo "codesign: OK"
pgrep -fl "MixedInput(App|Engine)" || echo "等待首次按键唤醒 MixedInputApp / MixedInputEngine"

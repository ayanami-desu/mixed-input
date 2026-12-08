#!/usr/bin/env bash
set -euo pipefail

# Fast, reliable macOS Release rebuild + signed in-place deploy + forced IMK refresh.
# Usage: bash scripts/deploy_app.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DERIVED_DATA="${REPO_ROOT}/macos/.build/DerivedData"
BUILT_APP="${DERIVED_DATA}/Build/Products/Release/MixedInputApp.app"
INSTALLED_APP="${HOME}/Library/Input Methods/MixedInput.app"
LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"

echo "=== [1/5] 生成工程并编译 Release (ad-hoc 签名) ==="
cd "${REPO_ROOT}/macos"
xcodegen generate
xcodebuild \
  -project MixedInput.xcodeproj \
  -scheme MixedInputApp \
  -configuration Release \
  -derivedDataPath "${DERIVED_DATA}" \
  CODE_SIGN_IDENTITY="-" \
  CODE_SIGN_STYLE=Manual \
  DEVELOPMENT_TEAM="" \
  build

echo "=== [2/5] 校验并重签主程序与内嵌 Helper ==="
HELPER_IN_BUILD="${BUILT_APP}/Contents/Helpers/MixedInputManager.app"
if [ -d "${HELPER_IN_BUILD}" ]; then
  codesign --force --sign - "${HELPER_IN_BUILD}"
fi
codesign --force --sign - "${BUILT_APP}"
codesign --verify --deep --strict "${BUILT_APP}"

echo "=== [3/5] 就地安装至 ${INSTALLED_APP} ==="
mkdir -p "${HOME}/Library/Input Methods"
# Remove stale _CodeSignature / Helpers / Resources before ditto while keeping the top-level .app folder intact
# so HIToolbox never purges MixedInput from enabled input sources and deleted resources never break codesign.
rm -rf "${INSTALLED_APP}/Contents/_CodeSignature" "${INSTALLED_APP}/Contents/Helpers" "${INSTALLED_APP}/Contents/Resources"
ditto "${BUILT_APP}" "${INSTALLED_APP}"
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

# Silently prewarm MixedInputManager through LaunchServices so macOS finishes cold
# code-signature/LaunchServices evaluation during deploy instead of on the user's first click.
if [ -d "${INSTALLED_HELPER}" ]; then
  open -g -j -W -a "${INSTALLED_HELPER}" --args --prewarm >/dev/null 2>&1 || true
fi

echo "=== [5/5] 强制重启 IMK 与系统输入法服务并重连 ==="
pkill -x MixedInputManager >/dev/null 2>&1 || true
pkill -x MixedInputApp >/dev/null 2>&1 || true
killall TextInputMenuAgent TextInputSwitcher CursorUIViewService >/dev/null 2>&1 || true
sleep 0.6

swift "${REPO_ROOT}/scripts/register_input_method.swift" "${INSTALLED_APP}" || true

# Programmatically bounce input source (ABC -> MixedInput) so HIToolbox immediately spawns & binds the new MixedInputApp.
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
pgrep -fl MixedInputApp || echo "等待首次按键唤醒 MixedInputApp"

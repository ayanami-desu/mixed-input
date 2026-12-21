#!/usr/bin/env bash
set -euo pipefail

# Full macOS Release rebuild + signed in-place deploy + forced IMK refresh.
# Use this ONLY when changing the outer IMK shell (`MixedInputApp`), UI, or XPC protocol.
# For engine/model/decoder updates without disconnecting open apps, use `bash scripts/hot_update_engine.sh`.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/lib/macos_common.sh
source "${REPO_ROOT}/scripts/lib/macos_common.sh"

DERIVED_DATA="${REPO_ROOT}/macos/.build/DerivedData"
BUILT_APP="${DERIVED_DATA}/Build/Products/Release/MixedInputApp.app"
INSTALLED_APP="${HOME}/Library/Input Methods/MixedInput.app"

trap 'rm -rf "${DERIVED_DATA}"' EXIT

SIGN_IDENTITY="$(mixedinput_resolve_dev_sign_identity)"

echo "=== [1/3] 生成工程、编译 Release 并重签内嵌组件 (签名: ${SIGN_IDENTITY}) ==="
mixedinput_build_and_sign_local_app "${REPO_ROOT}" "${DERIVED_DATA}" "${SIGN_IDENTITY}"

echo "=== [2/3] 就地安装至 ${INSTALLED_APP} 并刷新 LaunchServices ==="
mixedinput_install_app_inplace "${BUILT_APP}" "${INSTALLED_APP}"
mixedinput_refresh_ime_bundle "${BUILT_APP}" "${DERIVED_DATA}" "${INSTALLED_APP}"

echo "=== [3/3] 刷新系统输入法服务并切换激活 MixedInput ==="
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

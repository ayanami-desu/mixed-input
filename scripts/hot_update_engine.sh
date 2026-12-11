#!/usr/bin/env bash
set -euo pipefail

# Zero-disconnect hot-update for MixedInputEngine.xpc and/or external models.
# NEVER kills or restarts `MixedInputApp` (`IMKServer`), so open Electron/Chrome/IDE windows
# keep their active IMKClient connections intact!
#
# Usage:
#   bash scripts/hot_update_engine.sh               # Rebuild & hot-swap MixedInputEngine.xpc code
#   bash scripts/hot_update_engine.sh --models-only # Trigger in-place model/lexicon reload (no rebuild)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALLED_APP="${HOME}/Library/Input Methods/MixedInput.app"
INSTALLED_XPC_DIR="${INSTALLED_APP}/Contents/XPCServices"
INSTALLED_XPC="${INSTALLED_XPC_DIR}/MixedInputEngine.xpc"

if [ "${1:-}" = "--models-only" ]; then
  echo "=== [Hot-Reload Models] 向运行中的 MixedInputEngine.xpc 发送热重载通知 ==="
  swift - <<'SWIFT'
import Foundation
DistributedNotificationCenter.default().postNotificationName(
    Notification.Name("io.mixedinput.reloadEngine"),
    object: nil,
    userInfo: nil,
    deliverImmediately: true
)
SWIFT
  echo "OK: 已触发热重载（MixedInputApp 与 MixedInputEngine 均未重启）。"
  pgrep -fl "MixedInput(App|Engine)" || true
  exit 0
fi

if [ ! -d "${INSTALLED_XPC}" ]; then
  echo "ERROR: ${INSTALLED_XPC} 不存在。请先运行一次 bash scripts/deploy_app.sh 安装隔离架构外壳。" >&2
  exit 1
fi

SHELL_PID_BEFORE="$(pgrep -x MixedInputApp || true)"
DERIVED_DATA="${REPO_ROOT}/macos/.build/DerivedDataXPC"
BUILT_XPC="${DERIVED_DATA}/Build/Products/Release/MixedInputEngine.xpc"

echo "=== [1/3] 仅编译独立引擎 MixedInputEngine.xpc (Release) ==="
cd "${REPO_ROOT}/macos"
xcodegen generate
xcodebuild \
  -project MixedInput.xcodeproj \
  -scheme MixedInputEngine \
  -configuration Release \
  -derivedDataPath "${DERIVED_DATA}" \
  CODE_SIGN_IDENTITY="-" \
  CODE_SIGN_STYLE=Manual \
  DEVELOPMENT_TEAM="" \
  build

codesign --force --sign - "${BUILT_XPC}"
codesign --verify --deep --strict "${BUILT_XPC}"

echo "=== [2/3] 原子替换 XPC 引擎包（不触碰 MixedInputApp 主进程） ==="
STAGE_XPC="${INSTALLED_XPC_DIR}/.MixedInputEngine.xpc.new.$$"
BACKUP_XPC="${INSTALLED_XPC_DIR}/.MixedInputEngine.xpc.old.$$"
rm -rf "${STAGE_XPC}" "${BACKUP_XPC}"
ditto "${BUILT_XPC}" "${STAGE_XPC}"
codesign --verify --deep --strict "${STAGE_XPC}"

mv "${INSTALLED_XPC}" "${BACKUP_XPC}"
mv "${STAGE_XPC}" "${INSTALLED_XPC}"
rm -rf "${BACKUP_XPC}" "${DERIVED_DATA}"

echo "=== [3/3] 仅重启 MixedInputEngine（launchd 将在下次按键自动拉起新版） ==="
# XPC services managed by xpc_main defer SIGTERM while a client connection is open,
# so send SIGKILL to the worker only; EngineXPCClient's interruptionHandler reconnects cleanly.
pkill -9 -x MixedInputEngine >/dev/null 2>&1 || true
sleep 0.2

SHELL_PID_AFTER="$(pgrep -x MixedInputApp || true)"
echo ""
echo "=== 热更新校验 ==="
echo "MixedInputApp PID: before=${SHELL_PID_BEFORE:-none} -> after=${SHELL_PID_AFTER:-none}"
if [ -n "${SHELL_PID_BEFORE}" ] && [ "${SHELL_PID_BEFORE}" = "${SHELL_PID_AFTER}" ]; then
  echo "SUCCESS: 外壳 MixedInputApp 零重启，所有前台应用 IMK 连接保持不断联！"
else
  echo "NOTE: MixedInputApp 当前未运行或尚未唤醒（下次切入输入法将自动加载新版引擎）。"
fi

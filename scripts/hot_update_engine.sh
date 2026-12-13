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
  MODELS_NEURAL_DIR="${HOME}/Library/Application Support/MixedInput/models/neural"
  MANIFEST_PATH="${MODELS_NEURAL_DIR}/manifest.json"
  if [ -f "${MANIFEST_PATH}" ]; then
    echo "=== [Preflight] 校验 ${MANIFEST_PATH} 资产完整性 ==="
    python3 - "${MODELS_NEURAL_DIR}" "${MANIFEST_PATH}" <<'PY'
import hashlib, json, sys
from pathlib import Path

model_dir = Path(sys.argv[1])
manifest = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
checksums = manifest.get("checksums") or {}
issues = []
for name, expected in sorted(checksums.items()):
    expected = str(expected).strip().lower()
    if not expected:
        continue
    target = model_dir / name
    if not target.exists():
        issues.append(f"{name}: missing")
        continue
    if target.is_dir():
        h = hashlib.sha256()
        files = sorted(p for p in target.rglob("*") if p.is_file() and not p.name.startswith("."))
        for f in files:
            h.update(f.relative_to(target).as_posix().encode("utf-8") + b"\x00")
            h.update(f.read_bytes() + b"\x00")
        actual = h.hexdigest()
    else:
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
    if actual != expected:
        issues.append(f"{name}: sha256 mismatch (expected {expected[:12]}, got {actual[:12]})")
if issues:
    print("ERROR: manifest.json 校验失败，已中止热重载:", file=sys.stderr)
    for item in issues:
        print("  -", item, file=sys.stderr)
    sys.exit(1)
print(f"OK: manifest.json 校验通过（{len(checksums)} 项资产一致）。")
PY
  fi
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

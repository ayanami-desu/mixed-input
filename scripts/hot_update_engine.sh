#!/usr/bin/env bash
set -euo pipefail

# Zero-disconnect hot-update for MixedInputEngine.xpc and/or external neural models.
# NEVER kills or restarts `MixedInputApp` (`IMKServer`), so open Electron/Chrome/IDE windows
# keep their active IMKClient connections intact!
#
# Usage:
#   bash scripts/hot_update_engine.sh                                 # Rebuild & hot-swap MixedInputEngine.xpc code
#   bash scripts/hot_update_engine.sh --models-only                   # Synchronously verify & reload active models/neural
#   bash scripts/hot_update_engine.sh --models-staging <dir>          # Atomic versioned bundle swap + sync verify + auto-rollback
#   bash scripts/hot_update_engine.sh --models-only --models-staging <dir> [--timeout <sec>]

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALLED_APP="${HOME}/Library/Input Methods/MixedInput.app"
INSTALLED_XPC_DIR="${INSTALLED_APP}/Contents/XPCServices"
INSTALLED_XPC="${INSTALLED_XPC_DIR}/MixedInputEngine.xpc"
APP_SUPPORT_DIR="${MIXEDINPUT_APP_SUPPORT_DIR:-${HOME}/Library/Application Support/MixedInput}"
MODELS_ROOT="${APP_SUPPORT_DIR}/models"
MODELS_NEURAL_DIR="${MODELS_ROOT}/neural"
XIAOHE_SCHEME="${REPO_ROOT}/config/shuangpin/xiaohe.json"

MODE="binary"
STAGING_DIR=""
RELOAD_TIMEOUT="20"

usage() {
  cat >&2 <<'EOF'
Usage:
  bash scripts/hot_update_engine.sh
  bash scripts/hot_update_engine.sh --models-only [--timeout <sec>]
  bash scripts/hot_update_engine.sh [--models-only] --models-staging <dir> [--timeout <sec>]
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --models-only)
      MODE="models"
      shift
      ;;
    --models-staging)
      if [ "$#" -lt 2 ]; then
        echo "ERROR: --models-staging requires a directory path" >&2
        usage
        exit 64
      fi
      MODE="models"
      STAGING_DIR="$2"
      shift 2
      ;;
    --timeout)
      if [ "$#" -lt 2 ]; then
        echo "ERROR: --timeout requires a positive number" >&2
        usage
        exit 64
      fi
      RELOAD_TIMEOUT="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage
      exit 64
      ;;
  esac
done

verify_manifest_dir() {
  local target_dir="$1"
  local manifest_path="${target_dir}/manifest.json"
  if [ ! -d "${target_dir}" ]; then
    echo "ERROR: 模型目录不存在: ${target_dir}" >&2
    return 1
  fi
  if [ ! -f "${manifest_path}" ]; then
    return 0
  fi
  echo "=== [Preflight] 校验 ${manifest_path} 资产完整性 ==="
  python3 - "${target_dir}" "${manifest_path}" <<'PY'
import hashlib, json, sys
from pathlib import Path

model_dir = Path(sys.argv[1])
manifest_path = Path(sys.argv[2])
try:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
except Exception as exc:
    print(f"ERROR: manifest.json JSON 解析失败: {exc}", file=sys.stderr)
    sys.exit(1)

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
        if not files:
            issues.append(f"{name}: empty directory")
            continue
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
}

compute_bundle_sha12() {
  local target_dir="$1"
  python3 - "${target_dir}" <<'PY'
import hashlib, sys
from pathlib import Path

root = Path(sys.argv[1])
manifest = root / "manifest.json"
h = hashlib.sha256()
if manifest.is_file():
    h.update(manifest.read_bytes())
else:
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith("."))
    for f in files:
        h.update(f.relative_to(root).as_posix().encode("utf-8") + b"\x00")
        h.update(f.read_bytes() + b"\x00")
print(h.hexdigest()[:12])
PY
}

atomic_switch_symlink() {
  local link_target="$1"
  local link_path="$2"
  local tmp_link="${MODELS_ROOT}/.neural.link.$$.${RANDOM}"
  rm -f "${tmp_link}"
  ln -s "${link_target}" "${tmp_link}"
  # Direct POSIX rename(2) atomically replaces an existing symlink pointing to a directory
  # without dereferencing the destination symlink (unlike BSD `mv`).
  python3 - "${tmp_link}" "${link_path}" <<'PY'
import os, sys
os.replace(sys.argv[1], sys.argv[2])
PY
}

resolve_control_bin() {
  if [ -n "${MIXEDINPUT_CONTROL_BIN:-}" ]; then
    if [ ! -x "${MIXEDINPUT_CONTROL_BIN}" ]; then
      echo "ERROR: MIXEDINPUT_CONTROL_BIN is not executable: ${MIXEDINPUT_CONTROL_BIN}" >&2
      return 1
    fi
    echo "${MIXEDINPUT_CONTROL_BIN}"
    return 0
  fi

  local debug_bin="${REPO_ROOT}/macos/.build/debug/mixed-engine-control"
  local release_bin="${REPO_ROOT}/macos/.build/release/mixed-engine-control"
  local src_main="${REPO_ROOT}/macos/Sources/MixedEngineControl/main.swift"
  local src_xpc="${REPO_ROOT}/macos/Sources/MixedCore/XPC/EngineXPCProtocol.swift"
  local src_neural="${REPO_ROOT}/macos/Sources/MixedCore/Engine/NeuralEngine.swift"
  local src_beam="${REPO_ROOT}/macos/Sources/MixedCore/Engine/NeuralEngine+BeamDecoder.swift"
  local src_rescorer="${REPO_ROOT}/macos/Sources/MixedCore/Decoder/NeuralRescorer.swift"

  if [ -x "${release_bin}" ] && [ "${release_bin}" -nt "${src_main}" ] && [ "${release_bin}" -nt "${src_xpc}" ] && [ "${release_bin}" -nt "${src_neural}" ] && [ "${release_bin}" -nt "${src_beam}" ] && [ "${release_bin}" -nt "${src_rescorer}" ]; then
    echo "${release_bin}"
    return 0
  fi
  if [ -x "${debug_bin}" ] && [ "${debug_bin}" -nt "${src_main}" ] && [ "${debug_bin}" -nt "${src_xpc}" ] && [ "${debug_bin}" -nt "${src_neural}" ] && [ "${debug_bin}" -nt "${src_beam}" ] && [ "${debug_bin}" -nt "${src_rescorer}" ]; then
    echo "${debug_bin}"
    return 0
  fi

  echo "=== [Control CLI] 编译同步热重载校验工具 mixed-engine-control ===" >&2
  (cd "${REPO_ROOT}/macos" && swift build --product mixed-engine-control >&2)
  if [ ! -x "${debug_bin}" ]; then
    echo "ERROR: 编译后未找到 ${debug_bin}" >&2
    return 1
  fi
  echo "${debug_bin}"
}

is_live_engine_running() {
  case "${MIXEDINPUT_RELOAD_MODE:-auto}" in
    live)
      return 0
      ;;
    offline)
      return 1
      ;;
    auto)
      pgrep -x MixedInputEngine >/dev/null 2>&1
      return $?
      ;;
    *)
      echo "ERROR: Invalid MIXEDINPUT_RELOAD_MODE='${MIXEDINPUT_RELOAD_MODE}'" >&2
      return 1
      ;;
  esac
}

verify_and_reload_neural() {
  local control_bin="$1"
  if is_live_engine_running; then
    echo "=== [Sync Reload] 向运行中的 MixedInputEngine.xpc 发起同步重载并校验 neural 状态 ==="
    "${control_bin}" reload --timeout "${RELOAD_TIMEOUT}" --require-engine neural
  else
    echo "=== [Offline Verify] MixedInputEngine 当前未运行，执行本地 NeuralEngine 完整加载校验 ==="
    "${control_bin}" verify-bundle --models-dir "${MODELS_NEURAL_DIR}" --scheme "${XIAOHE_SCHEME}"
  fi
}

TMP_STAGE_DIR=""
STAGE_XPC=""
BACKUP_XPC=""
DERIVED_DATA=""

cleanup_temp_artifacts() {
  rm -rf "${TMP_STAGE_DIR}" "${STAGE_XPC}" "${BACKUP_XPC}" "${DERIVED_DATA}"
  rm -f "${MODELS_ROOT}"/.neural.link.$$.* 2>/dev/null || true
}
trap cleanup_temp_artifacts EXIT

prune_old_versioned_models() {
  local keep_a="$1"
  local keep_b="$2"
  [ -d "${MODELS_ROOT}" ] || return 0
  local entry name removed=0
  for entry in "${MODELS_ROOT}"/neural-*; do
    [ -d "${entry}" ] || continue
    [ -L "${entry}" ] && continue
    name="$(basename "${entry}")"
    if [ "${name}" = "${keep_a}" ] || [ "${name}" = "${keep_b}" ] || [ "${entry}" = "${keep_a}" ] || [ "${entry}" = "${keep_b}" ]; then
      continue
    fi
    rm -rf "${entry}"
    removed=$((removed + 1))
  done
  if [ "${removed}" -gt 0 ]; then
    echo "=== [Cleanup] 已清理 ${removed} 个旧版本模型目录（保留当前 + 最近 1 个回滚版本） ==="
  fi
}

cleanup_control_e5_cache() {
  local ctrl_cache="${HOME}/Library/Caches/mixed-engine-control/com.apple.e5rt.e5bundlecache"
  if [ -d "${ctrl_cache}" ]; then
    rm -rf "${ctrl_cache}"
  fi
}

if [ "${MODE}" = "models" ]; then
  CONTROL_BIN="$(resolve_control_bin)"
  PREV_LINK_TARGET=""
  DID_SWAP_SYMLINK="0"
  ACTIVE_VERSIONED_NAME=""

  if [ -n "${STAGING_DIR}" ]; then
    if [ ! -d "${STAGING_DIR}" ]; then
      echo "ERROR: --models-staging 目录不存在: ${STAGING_DIR}" >&2
      exit 1
    fi
    if [ ! -d "${STAGING_DIR}/decoder.mlmodelc" ]; then
      echo "ERROR: staging 目录缺少 decoder.mlmodelc: ${STAGING_DIR}" >&2
      exit 1
    fi

    # 1. Verify manifest checksums in staging BEFORE touching live models/neural.
    verify_manifest_dir "${STAGING_DIR}"

    mkdir -p "${MODELS_ROOT}"
    BUNDLE_SHA12="$(compute_bundle_sha12 "${STAGING_DIR}")"
    ACTIVE_VERSIONED_NAME="neural-${BUNDLE_SHA12}"
    if [ -L "${MODELS_NEURAL_DIR}" ]; then
      CURRENT_TARGET="$(readlink "${MODELS_NEURAL_DIR}")"
      if [ "${CURRENT_TARGET}" = "${ACTIVE_VERSIONED_NAME}" ] || [ "${CURRENT_TARGET}" = "${MODELS_ROOT}/${ACTIVE_VERSIONED_NAME}" ]; then
        ACTIVE_VERSIONED_NAME="neural-${BUNDLE_SHA12}-$(date +%Y%m%d%H%M%S)-$$"
      fi
    fi

    VERSIONED_DIR="${MODELS_ROOT}/${ACTIVE_VERSIONED_NAME}"
    TMP_STAGE_DIR="${MODELS_ROOT}/.${ACTIVE_VERSIONED_NAME}.staging.$$"
    rm -rf "${TMP_STAGE_DIR}"
    echo "=== [Atomic Stage] 拷贝模型包至版本目录 ${VERSIONED_DIR} ==="
    ditto "${STAGING_DIR}" "${TMP_STAGE_DIR}"
    verify_manifest_dir "${TMP_STAGE_DIR}"

    rm -rf "${VERSIONED_DIR}"
    mv "${TMP_STAGE_DIR}" "${VERSIONED_DIR}"

    # 1b. Pre-compile & warm ALL ANE buckets (f_32/f_64/f_128 + rescorer) on the staged directory
    # BEFORE touching the live symlink, so first-time E5 compilation (3-13s) never blows RELOAD_TIMEOUT!
    echo "=== [Pre-Warm] 在切换 symlink 前预编译并校验新版本全部 ANE 分桶 ==="
    if ! "${CONTROL_BIN}" verify-bundle --models-dir "${VERSIONED_DIR}" --scheme "${XIAOHE_SCHEME}"; then
      cleanup_control_e5_cache
      echo "ERROR: 新版本模型包预热校验失败，未修改线上 ${MODELS_NEURAL_DIR}。" >&2
      rm -rf "${VERSIONED_DIR}"
      exit 1
    fi
    cleanup_control_e5_cache

    # 2. Record previous bundle target (models/neural is a versioned symlink).
    if [ -L "${MODELS_NEURAL_DIR}" ]; then
      PREV_LINK_TARGET="$(readlink "${MODELS_NEURAL_DIR}")"
    elif [ -e "${MODELS_NEURAL_DIR}" ]; then
      echo "ERROR: ${MODELS_NEURAL_DIR} 不是版本符号链接，请先清理或替换为符号链接。" >&2
      rm -rf "${VERSIONED_DIR}"
      exit 1
    fi

    # 3. Atomically flip models/neural symlink to the new versioned bundle.
    echo "=== [Atomic Swap] 原子切换 ${MODELS_NEURAL_DIR} -> ${ACTIVE_VERSIONED_NAME} ==="
    atomic_switch_symlink "${ACTIVE_VERSIONED_NAME}" "${MODELS_NEURAL_DIR}"
    DID_SWAP_SYMLINK="1"
    PREWARMED_STAGING="1"
  else
    # Preserve existing --models-only behavior (no forced directory migration),
    # but strictly preflight-verify manifest + synchronously verify neural reload!
    if [ ! -e "${MODELS_NEURAL_DIR}" ]; then
      echo "ERROR: 模型目录不存在: ${MODELS_NEURAL_DIR}" >&2
      exit 1
    fi
    verify_manifest_dir "${MODELS_NEURAL_DIR}"
    PREWARMED_STAGING="0"
  fi

  # 4. Synchronous reload verification with automatic rollback on failure.
  if [ "${PREWARMED_STAGING}" = "1" ] && ! is_live_engine_running; then
    echo "=== [Offline Verify] MixedInputEngine 当前未运行，staging 阶段已完成全部 ANE 分桶预热与校验 ==="
  elif ! verify_and_reload_neural "${CONTROL_BIN}"; then
    echo "ERROR: 模型热重载校验失败（engineKind != neural 或 isReady != true）。" >&2
    if [ "${DID_SWAP_SYMLINK}" = "1" ] && [ -n "${PREV_LINK_TARGET}" ]; then
      echo "=== [Auto-Rollback] 正在原子回滚 ${MODELS_NEURAL_DIR} -> ${PREV_LINK_TARGET} ===" >&2
      atomic_switch_symlink "${PREV_LINK_TARGET}" "${MODELS_NEURAL_DIR}"
      if is_live_engine_running; then
        echo "=== [Auto-Rollback] 重新触发引擎同步重载以恢复旧版 neural 模型 ===" >&2
        if "${CONTROL_BIN}" reload --timeout "${RELOAD_TIMEOUT}" --require-engine neural >&2; then
          echo "OK: 回滚并恢复旧版 neural 引擎成功（${PREV_LINK_TARGET}）。" >&2
        else
          echo "WARNING: 回滚 symlink 已完成，但重新重载旧版引擎仍未通过校验！" >&2
        fi
      fi
    fi
    exit 1
  fi

  if [ -n "${ACTIVE_VERSIONED_NAME}" ]; then
    prune_old_versioned_models "${ACTIVE_VERSIONED_NAME}" "${PREV_LINK_TARGET}"
    echo "OK: 原子切换并同步热重载验证通过（bundle=${ACTIVE_VERSIONED_NAME}, MixedInputApp 与 MixedInputEngine 均未重启）。"
  else
    echo "OK: 同步热重载验证通过（engineKind=neural, isReady=true；MixedInputApp 与 MixedInputEngine 均未重启）。"
  fi
  cleanup_control_e5_cache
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
# A stable local signing identity ("MixedInput Dev") keeps TCC/Accessibility and code identity stable across rebuilds;
# falls back to ad-hoc ("-") if not yet created via `bash scripts/setup_dev_cert.sh`.
SIGN_IDENTITY="${MIXEDINPUT_CODESIGN_IDENTITY:-}"
if [ -z "${SIGN_IDENTITY}" ]; then
  SIGN_IDENTITY="$(security find-identity -v -p codesigning 2>/dev/null | sed -n 's/.*"\(MixedInput Dev\)".*/\1/p' | head -1 || true)"
fi
if [ -z "${SIGN_IDENTITY}" ]; then
  SIGN_IDENTITY="-"
fi
echo "Codesign identity: ${SIGN_IDENTITY}"
cd "${REPO_ROOT}/macos"
xcodegen generate
xcodebuild \
  -project MixedInput.xcodeproj \
  -scheme MixedInputEngine \
  -configuration Release \
  -derivedDataPath "${DERIVED_DATA}" \
  CODE_SIGN_IDENTITY="${SIGN_IDENTITY}" \
  CODE_SIGN_STYLE=Manual \
  DEVELOPMENT_TEAM="" \
  build

codesign --force --sign "${SIGN_IDENTITY}" "${BUILT_XPC}"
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

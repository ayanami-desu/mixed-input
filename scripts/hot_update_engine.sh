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
# shellcheck source=scripts/lib/macos_common.sh
source "${REPO_ROOT}/scripts/lib/macos_common.sh"
INSTALLED_APP="${HOME}/Library/Input Methods/MixedInput.app"
INSTALLED_XPC_DIR="${INSTALLED_APP}/Contents/XPCServices"
INSTALLED_XPC="${INSTALLED_XPC_DIR}/MixedInputEngine.xpc"
DEFAULT_APP_SUPPORT_DIR="${HOME}/Library/Application Support/MixedInput"
APP_SUPPORT_DIR="${MIXEDINPUT_APP_SUPPORT_DIR:-${DEFAULT_APP_SUPPORT_DIR}}"
MODELS_ROOT="${APP_SUPPORT_DIR}/models"
MODELS_NEURAL_DIR="${MODELS_ROOT}/neural"
XIAOHE_SCHEME="${REPO_ROOT}/config/shuangpin/xiaohe.json"
MANAGED_MARKER=".mixedinput-managed-bundle"

MODE="binary"
STAGING_DIR=""
RELOAD_TIMEOUT="90"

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
  local src_ctrl="${REPO_ROOT}/macos/Sources/MixedCore/XPC/EngineControlIPC.swift"
  local src_neural="${REPO_ROOT}/macos/Sources/MixedCore/Engine/NeuralEngine.swift"
  local src_beam="${REPO_ROOT}/macos/Sources/MixedCore/Engine/NeuralEngine+BeamDecoder.swift"
  local src_rescorer="${REPO_ROOT}/macos/Sources/MixedCore/Decoder/NeuralRescorer.swift"
  local sign_identity
  sign_identity="$(mixedinput_resolve_dev_sign_identity)"

  local selected_bin=""
  if [ -x "${release_bin}" ] && [ "${release_bin}" -nt "${src_main}" ] && [ "${release_bin}" -nt "${src_xpc}" ] && [ "${release_bin}" -nt "${src_ctrl}" ] && [ "${release_bin}" -nt "${src_neural}" ] && [ "${release_bin}" -nt "${src_beam}" ] && [ "${release_bin}" -nt "${src_rescorer}" ]; then
    selected_bin="${release_bin}"
  elif [ -x "${debug_bin}" ] && [ "${debug_bin}" -nt "${src_main}" ] && [ "${debug_bin}" -nt "${src_xpc}" ] && [ "${debug_bin}" -nt "${src_ctrl}" ] && [ "${debug_bin}" -nt "${src_neural}" ] && [ "${debug_bin}" -nt "${src_beam}" ] && [ "${debug_bin}" -nt "${src_rescorer}" ]; then
    selected_bin="${debug_bin}"
  else
    echo "=== [Control CLI] 编译同步热重载校验工具 mixed-engine-control ===" >&2
    (cd "${REPO_ROOT}/macos" && swift build --product mixed-engine-control >&2)
    if [ ! -x "${debug_bin}" ]; then
      echo "ERROR: 编译后未找到 ${debug_bin}" >&2
      return 1
    fi
    selected_bin="${debug_bin}"
  fi

  if command -v codesign >/dev/null 2>&1; then
    codesign --force --sign "${sign_identity}" --identifier "io.mixedinput.mixed-engine-control" "${selected_bin}" >&2
  fi
  echo "${selected_bin}"
}

resolve_realpath() {
  python3 - "$1" <<'PY'
import os, sys
print(os.path.realpath(sys.argv[1]))
PY
}

is_default_app_support_dir() {
  [ "$(resolve_realpath "${APP_SUPPORT_DIR}")" = "$(resolve_realpath "${DEFAULT_APP_SUPPORT_DIR}")" ]
}

is_live_engine_running() {
  local mode="${MIXEDINPUT_RELOAD_MODE:-auto}"
  if ! is_default_app_support_dir; then
    if [ "${mode}" = "live" ]; then
      echo "ERROR: MIXEDINPUT_APP_SUPPORT_DIR (${APP_SUPPORT_DIR}) 与运行中服务默认路径 (${DEFAULT_APP_SUPPORT_DIR}) 不一致，禁止 live 重载；请改用 MIXEDINPUT_RELOAD_MODE=offline。" >&2
      return 2
    fi
    return 1
  fi
  case "${mode}" in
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
      echo "ERROR: Invalid MIXEDINPUT_RELOAD_MODE='${mode}'" >&2
      return 2
      ;;
  esac
}

verify_and_reload_neural() {
  local control_bin="$1"
  local expected_digest="${2:-}"
  local live_rc=0
  is_live_engine_running || live_rc=$?
  if [ "${live_rc}" -eq 2 ]; then
    return 1
  fi
  if [ "${live_rc}" -eq 0 ]; then
    echo "=== [Sync Reload] 向运行中的 MixedInputEngine.xpc 发起同步重载并校验 neural 状态 ==="
    local reload_args=(reload --timeout "${RELOAD_TIMEOUT}" --require-engine neural)
    if [ -n "${expected_digest}" ]; then
      reload_args+=(--expect-bundle-digest "${expected_digest}")
    fi
    if [ -d "${MODELS_NEURAL_DIR}/rescorer.mlmodelc" ]; then
      reload_args+=(--require-rescorer)
    fi
    "${control_bin}" "${reload_args[@]}"
  else
    if ! is_default_app_support_dir; then
      echo "=== [Offline Verify] 检测到自定义 MIXEDINPUT_APP_SUPPORT_DIR，强制执行本地离线校验 ==="
    else
      echo "=== [Offline Verify] MixedInputEngine 当前未运行，执行本地 NeuralEngine 完整加载校验 ==="
    fi
    "${control_bin}" verify-bundle --models-dir "${MODELS_NEURAL_DIR}" --scheme "${XIAOHE_SCHEME}"
  fi
}

TMP_STAGE_DIR=""
STAGE_XPC=""
BACKUP_XPC=""
DERIVED_DATA=""

cleanup_temp_artifacts() {
  # NEVER delete BACKUP_XPC in EXIT trap: if swap or rollback fails, BACKUP_XPC is the sole recovery copy.
  rm -rf "${TMP_STAGE_DIR}" "${STAGE_XPC}" "${DERIVED_DATA}"
  rm -f "${MODELS_ROOT}"/.neural.link.$$.* 2>/dev/null || true
}
trap cleanup_temp_artifacts EXIT

prune_old_versioned_models() {
  local keep_a="$1"
  local keep_b="$2"
  local staging_real="${3:-}"
  [ -d "${MODELS_ROOT}" ] || return 0
  local entry name entry_real removed=0
  for entry in "${MODELS_ROOT}"/neural-*; do
    [ -d "${entry}" ] || continue
    [ -L "${entry}" ] && continue
    # Only reclaim directories explicitly created and marked by hot_update_engine.sh.
    [ -f "${entry}/${MANAGED_MARKER}" ] || continue
    name="$(basename "${entry}")"
    if [ "${name}" = "${keep_a}" ] || [ "${name}" = "${keep_b}" ] || [ "${entry}" = "${keep_a}" ] || [ "${entry}" = "${keep_b}" ]; then
      continue
    fi
    if [ -n "${staging_real}" ]; then
      entry_real="$(resolve_realpath "${entry}")"
      if [ "${entry_real}" = "${staging_real}" ]; then
        continue
      fi
    fi
    rm -rf "${entry}"
    removed=$((removed + 1))
  done
  if [ "${removed}" -gt 0 ]; then
    echo "=== [Cleanup] 已清理 ${removed} 个受管旧版本模型目录（保留当前 + 最近 1 个回滚版本） ==="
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
  VERSIONED_DIR=""
  EXPECTED_BUNDLE_SHA12=""
  STAGING_REAL=""

  if [ -n "${STAGING_DIR}" ]; then
    if [ ! -d "${STAGING_DIR}" ]; then
      echo "ERROR: --models-staging 目录不存在: ${STAGING_DIR}" >&2
      exit 1
    fi
    if [ ! -d "${STAGING_DIR}/decoder.mlmodelc" ]; then
      echo "ERROR: staging 目录缺少 decoder.mlmodelc: ${STAGING_DIR}" >&2
      exit 1
    fi
    STAGING_REAL="$(resolve_realpath "${STAGING_DIR}")"

    # 1. Verify manifest checksums in staging BEFORE touching live models/neural.
    verify_manifest_dir "${STAGING_DIR}"

    mkdir -p "${MODELS_ROOT}"
    BUNDLE_SHA12="$(compute_bundle_sha12 "${STAGING_DIR}")"
    EXPECTED_BUNDLE_SHA12="${BUNDLE_SHA12}"
    ACTIVE_VERSIONED_NAME="neural-${BUNDLE_SHA12}"
    if [ -L "${MODELS_NEURAL_DIR}" ]; then
      CURRENT_TARGET="$(readlink "${MODELS_NEURAL_DIR}")"
      if [ "${CURRENT_TARGET}" = "${ACTIVE_VERSIONED_NAME}" ] || [ "${CURRENT_TARGET}" = "${MODELS_ROOT}/${ACTIVE_VERSIONED_NAME}" ]; then
        ACTIVE_VERSIONED_NAME="neural-${BUNDLE_SHA12}-$(date +%Y%m%d%H%M%S)-$$"
      fi
    fi

    VERSIONED_DIR="${MODELS_ROOT}/${ACTIVE_VERSIONED_NAME}"
    # Never overwrite an existing unmanaged directory or symlink with the same name.
    if [ -e "${VERSIONED_DIR}" ] || [ -L "${VERSIONED_DIR}" ]; then
      if [ -L "${VERSIONED_DIR}" ] || [ ! -f "${VERSIONED_DIR}/${MANAGED_MARKER}" ]; then
        ACTIVE_VERSIONED_NAME="neural-${BUNDLE_SHA12}-$(date +%Y%m%d%H%M%S)-$$"
        VERSIONED_DIR="${MODELS_ROOT}/${ACTIVE_VERSIONED_NAME}"
      fi
    fi

    TMP_STAGE_DIR="${MODELS_ROOT}/.${ACTIVE_VERSIONED_NAME}.staging.$$"
    rm -rf "${TMP_STAGE_DIR}"
    echo "=== [Atomic Stage] 拷贝模型包至版本目录 ${VERSIONED_DIR} ==="
    ditto "${STAGING_DIR}" "${TMP_STAGE_DIR}"
    printf 'managed_by=hot_update_engine.sh\nbundle_sha12=%s\n' "${BUNDLE_SHA12}" > "${TMP_STAGE_DIR}/${MANAGED_MARKER}"
    verify_manifest_dir "${TMP_STAGE_DIR}"

    if [ -d "${VERSIONED_DIR}" ] && [ -f "${VERSIONED_DIR}/${MANAGED_MARKER}" ]; then
      rm -rf "${VERSIONED_DIR}"
    fi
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
    EXPECTED_BUNDLE_SHA12="$(compute_bundle_sha12 "${MODELS_NEURAL_DIR}")"
    PREWARMED_STAGING="0"
  fi

  # 4. Synchronous reload verification with automatic rollback on failure.
  LIVE_CHECK_RC=0
  is_live_engine_running || LIVE_CHECK_RC=$?
  if [ "${LIVE_CHECK_RC}" -eq 2 ]; then
    RELOAD_OK="0"
  elif [ "${PREWARMED_STAGING}" = "1" ] && [ "${LIVE_CHECK_RC}" -ne 0 ]; then
    echo "=== [Offline Verify] MixedInputEngine 当前未运行（或使用自定义目录），staging 阶段已完成全部 ANE 分桶预热与校验 ==="
    RELOAD_OK="1"
  elif verify_and_reload_neural "${CONTROL_BIN}" "${EXPECTED_BUNDLE_SHA12}"; then
    RELOAD_OK="1"
  else
    RELOAD_OK="0"
  fi

  if [ "${RELOAD_OK}" != "1" ]; then
    echo "ERROR: 模型热重载校验失败（engineKind != neural / isReady != true / 摘要或重排阶段不匹配）。" >&2
    if [ "${DID_SWAP_SYMLINK}" = "1" ]; then
      if [ -n "${PREV_LINK_TARGET}" ]; then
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
      else
        echo "=== [Auto-Rollback] 首次部署失败，正在移除新建符号链接 ${MODELS_NEURAL_DIR} 并清理失败版本目录 ===" >&2
        rm -f "${MODELS_NEURAL_DIR}"
        if [ -n "${VERSIONED_DIR}" ] && [ -f "${VERSIONED_DIR}/${MANAGED_MARKER}" ]; then
          rm -rf "${VERSIONED_DIR}"
        fi
      fi
    fi
    exit 1
  fi

  if [ -n "${ACTIVE_VERSIONED_NAME}" ]; then
    prune_old_versioned_models "${ACTIVE_VERSIONED_NAME}" "${PREV_LINK_TARGET}" "${STAGING_REAL}"
    echo "OK: 原子切换并同步热重载验证通过（bundle=${ACTIVE_VERSIONED_NAME}, digest=${EXPECTED_BUNDLE_SHA12}, MixedInputApp 与 MixedInputEngine 均未重启）。"
  else
    echo "OK: 同步热重载验证通过（engineKind=neural, isReady=true, digest=${EXPECTED_BUNDLE_SHA12}；MixedInputApp 与 MixedInputEngine 均未重启）。"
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
ENGINE_PID_BEFORE="$(pgrep -x MixedInputEngine || true)"
DERIVED_DATA="${REPO_ROOT}/macos/.build/DerivedDataXPC"
BUILT_XPC="${DERIVED_DATA}/Build/Products/Release/MixedInputEngine.xpc"

rollback_xpc_from_backup() {
  local reason="$1"
  echo "ERROR: ${reason}，正在回滚旧版 MixedInputEngine.xpc..." >&2
  if [ -d "${BACKUP_XPC}" ]; then
    rm -rf "${INSTALLED_XPC}"
    if mv "${BACKUP_XPC}" "${INSTALLED_XPC}"; then
      pkill -9 -x MixedInputEngine >/dev/null 2>&1 || true
      echo "OK: 已恢复旧版 MixedInputEngine.xpc。" >&2
    else
      echo "CRITICAL: 恢复旧版 MixedInputEngine.xpc 失败！唯一备份仍保留在: ${BACKUP_XPC}" >&2
    fi
  else
    echo "CRITICAL: 未找到备份目录 ${BACKUP_XPC}，无法自动恢复！" >&2
  fi
}

echo "=== [1/3] 仅编译独立引擎 MixedInputEngine.xpc (Release) ==="
SIGN_IDENTITY="$(mixedinput_resolve_dev_sign_identity)"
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
if ! mv "${STAGE_XPC}" "${INSTALLED_XPC}"; then
  rollback_xpc_from_backup "新版 MixedInputEngine.xpc 就位失败"
  exit 1
fi
if ! codesign --verify --deep --strict "${INSTALLED_XPC}"; then
  rollback_xpc_from_backup "就位后的 MixedInputEngine.xpc 签名校验失败"
  exit 1
fi

echo "=== [3/3] 仅重启 MixedInputEngine 并校验新引擎启动与候选探测 ==="
# XPC services managed by xpc_main defer SIGTERM while a client connection is open,
# so send SIGKILL to the worker only; EngineXPCClient's interruptionHandler reconnects cleanly.
pkill -9 -x MixedInputEngine >/dev/null 2>&1 || true

PROBE_VERIFIED="0"
if [ -n "${ENGINE_PID_BEFORE}" ] && [ "${MIXEDINPUT_RELOAD_MODE:-auto}" != "offline" ]; then
  CONTROL_BIN="$(resolve_control_bin)"
  NEW_ENGINE_PID=""
  for _ in $(seq 1 30); do
    CAND_PID="$(pgrep -x MixedInputEngine | head -1 || true)"
    if [ -n "${CAND_PID}" ] && [ "${CAND_PID}" != "${ENGINE_PID_BEFORE}" ]; then
      NEW_ENGINE_PID="${CAND_PID}"
      break
    fi
    sleep 0.15
  done
  if [ -z "${NEW_ENGINE_PID}" ]; then
    rollback_xpc_from_backup "新版 MixedInputEngine 未能在 4.5s 内重新拉起"
    exit 1
  fi
  if ! "${CONTROL_BIN}" status --timeout "${RELOAD_TIMEOUT}" --probe; then
    rollback_xpc_from_backup "新版 MixedInputEngine (pid=${NEW_ENGINE_PID}) 候选与提交探测失败"
    exit 1
  fi
  PROBE_VERIFIED="1"
else
  sleep 0.2
fi

# Only remove the backup AFTER swap + verification have completely succeeded.
rm -rf "${BACKUP_XPC}" "${DERIVED_DATA}"

SHELL_PID_AFTER="$(pgrep -x MixedInputApp || true)"
echo ""
echo "=== 热更新校验 ==="
echo "MixedInputApp PID: before=${SHELL_PID_BEFORE:-none} -> after=${SHELL_PID_AFTER:-none}"
if [ "${PROBE_VERIFIED}" = "1" ]; then
  echo "SUCCESS: 新版 MixedInputEngine 已拉起并通过候选/提交探测，外壳 MixedInputApp 零重启！"
elif [ -n "${SHELL_PID_BEFORE}" ] && [ "${SHELL_PID_BEFORE}" = "${SHELL_PID_AFTER}" ]; then
  echo "SUCCESS: 外壳 MixedInputApp 零重启（引擎将在下次按键唤醒并加载新版 XPC）。"
else
  echo "NOTE: MixedInputApp 当前未运行或尚未唤醒（下次切入输入法将自动加载新版引擎）。"
fi

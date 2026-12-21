#!/usr/bin/env bash
set -euo pipefail

# Single source of truth for compiling MixedInput's zero-copy binary lexicon (`lexicon.bin`).
# Upstream base: pinned CC BY 4.0 Wanxiang base dictionaries (`amzxyz/rime_wanxiang`),
# layered with MixedInput's declarative supplements, canonical casings, and blocklist under `config/`.
#
# Usage:
#   bash scripts/compile_lexicon.sh --output <path/to/lexicon.bin>
#
# Personal hotwords (`hotwords.yaml`) are intentionally NOT baked into `lexicon.bin`;
# `EngineRuntime` watches and hot-reloads `hotwords.yaml` dynamically in memory so
# adding, editing, and deleting hotwords all take effect immediately without rebuilding.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_WANXIANG_RELEASE_TAG="v18.4.1"
DEFAULT_WANXIANG_SHA256="505f97a4cf66fc53a309c94107e76cec276492d0539b81f5ae189421d842b6de"
WANXIANG_RELEASE_TAG="${MIXEDINPUT_WANXIANG_TAG:-${DEFAULT_WANXIANG_RELEASE_TAG}}"
WANXIANG_DIR="${REPO_ROOT}/ml/build/rime-wanxiang"
WANXIANG_VERSION_FILE="${WANXIANG_DIR}/.version"

OUTPUT_BIN=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --output)
      OUTPUT_BIN="${2:-}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: bash scripts/compile_lexicon.sh --output <lexicon.bin>"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [ -z "${OUTPUT_BIN}" ]; then
  echo "ERROR: --output <lexicon.bin> is required." >&2
  exit 1
fi

if [ -n "${MIXEDINPUT_WANXIANG_SHA256:-}" ]; then
  WANXIANG_EXPECTED_SHA256="$(printf '%s' "${MIXEDINPUT_WANXIANG_SHA256}" | tr '[:upper:]' '[:lower:]')"
elif [ "${WANXIANG_RELEASE_TAG}" = "${DEFAULT_WANXIANG_RELEASE_TAG}" ]; then
  WANXIANG_EXPECTED_SHA256="${DEFAULT_WANXIANG_SHA256}"
else
  echo "ERROR: MIXEDINPUT_WANXIANG_TAG='${WANXIANG_RELEASE_TAG}' overrides default '${DEFAULT_WANXIANG_RELEASE_TAG}', but MIXEDINPUT_WANXIANG_SHA256 is not set." >&2
  echo "ERROR: Provide MIXEDINPUT_WANXIANG_SHA256=<64-hex-sha256>, or update DEFAULT_WANXIANG_RELEASE_TAG and DEFAULT_WANXIANG_SHA256 in scripts/compile_lexicon.sh." >&2
  exit 1
fi

if ! printf '%s' "${WANXIANG_EXPECTED_SHA256}" | grep -Eq '^[0-9a-f]{64}$'; then
  echo "ERROR: Invalid expected SHA-256 digest: '${WANXIANG_EXPECTED_SHA256}' (expected 64 lowercase hex characters)." >&2
  exit 1
fi

compute_sha256() {
  local target_file="$1"
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "${target_file}" | awk '{print tolower($1)}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${target_file}" | awk '{print tolower($1)}'
  else
    echo "ERROR: Neither 'shasum' nor 'sha256sum' is available to verify SHA-256." >&2
    return 1
  fi
}

EXPECTED_CACHE_KEY="${WANXIANG_RELEASE_TAG}:${WANXIANG_EXPECTED_SHA256}"

NEED_DOWNLOAD=0
if [ ! -f "${WANXIANG_DIR}/dicts/jichu.dict.yaml" ] || [ ! -f "${WANXIANG_DIR}/dicts/zi.dict.yaml" ]; then
  NEED_DOWNLOAD=1
elif [ ! -f "${WANXIANG_VERSION_FILE}" ] || [ "$(cat "${WANXIANG_VERSION_FILE}")" != "${EXPECTED_CACHE_KEY}" ]; then
  NEED_DOWNLOAD=1
fi

if [ "${NEED_DOWNLOAD}" -eq 1 ]; then
  mkdir -p "${WANXIANG_DIR}"
  WX_ZIP="$(mktemp /tmp/rime-wanxiang-base.XXXXXX.zip)"
  STAGING_DIR=""
  VERSION_TMP=""
  cleanup_download_tmp() {
    if [ -n "${WX_ZIP}" ]; then
      rm -f "${WX_ZIP}"
    fi
    if [ -n "${STAGING_DIR}" ]; then
      rm -rf "${STAGING_DIR}"
    fi
    if [ -n "${VERSION_TMP}" ]; then
      rm -f "${VERSION_TMP}"
    fi
  }
  trap cleanup_download_tmp EXIT

  echo "正在下载万象 Base 词库 (${WANXIANG_RELEASE_TAG}, CC BY 4.0)..."
  curl -fsSL "https://github.com/amzxyz/rime_wanxiang/releases/download/${WANXIANG_RELEASE_TAG}/rime-wanxiang-base.zip" -o "${WX_ZIP}"

  ACTUAL_SHA256="$(compute_sha256 "${WX_ZIP}")"
  if [ "${ACTUAL_SHA256}" != "${WANXIANG_EXPECTED_SHA256}" ]; then
    echo "ERROR: SHA-256 verification failed for rime-wanxiang-base.zip (${WANXIANG_RELEASE_TAG})." >&2
    echo "ERROR: Expected: ${WANXIANG_EXPECTED_SHA256}" >&2
    echo "ERROR: Actual:   ${ACTUAL_SHA256}" >&2
    echo "ERROR: Refusing to extract unverified archive. If upgrading WANXIANG_RELEASE_TAG, update DEFAULT_WANXIANG_SHA256 in scripts/compile_lexicon.sh or set MIXEDINPUT_WANXIANG_SHA256." >&2
    exit 1
  fi

  STAGING_DIR="$(mktemp -d "${WANXIANG_DIR}/.staging.XXXXXX")"
  python3 - "${WX_ZIP}" "${STAGING_DIR}/dicts" <<'PY'
import os
import shutil
import stat
import sys
import zipfile
from pathlib import Path, PurePosixPath

zip_path = Path(sys.argv[1])
dest_dicts_dir = Path(sys.argv[2])
dest_dicts_dir.mkdir(parents=True, exist_ok=True)
resolved_dest = dest_dicts_dir.resolve()

with zipfile.ZipFile(zip_path, "r") as zf:
    for info in zf.infolist():
        name = info.filename
        if name.startswith("/") or name.startswith("\\") or "\\" in name:
            raise SystemExit(f"ERROR: Unsafe archive member path (absolute or backslash): {name!r}")
        posix_path = PurePosixPath(name)
        if posix_path.is_absolute() or ".." in posix_path.parts:
            raise SystemExit(f"ERROR: Unsafe archive member path (traversal): {name!r}")
        unix_mode = (info.external_attr >> 16) & 0o170000
        if unix_mode == stat.S_IFLNK:
            raise SystemExit(f"ERROR: Refusing symlink entry in archive: {name!r}")

        if info.is_dir():
            continue
        if len(posix_path.parts) != 2 or posix_path.parts[0] != "dicts":
            continue
        filename = posix_path.parts[1]
        if not filename.endswith(".dict.yaml"):
            continue
        if unix_mode not in (0, stat.S_IFREG):
            raise SystemExit(f"ERROR: Refusing non-regular file in dicts/: {name!r} (mode={oct(unix_mode)})")

        target_path = (dest_dicts_dir / filename).resolve()
        if target_path.parent != resolved_dest:
            raise SystemExit(f"ERROR: Resolved extraction path escapes staging dir: {name!r}")

        with zf.open(info, "r") as src, open(target_path, "wb") as dst:
            shutil.copyfileobj(src, dst)
PY

  if [ ! -f "${STAGING_DIR}/dicts/jichu.dict.yaml" ] || [ ! -f "${STAGING_DIR}/dicts/zi.dict.yaml" ]; then
    echo "ERROR: Extracted archive is missing required files dicts/jichu.dict.yaml or dicts/zi.dict.yaml." >&2
    exit 1
  fi

  BACKUP_DIR=""
  if [ -e "${WANXIANG_DIR}/dicts" ]; then
    BACKUP_DIR="${STAGING_DIR}/dicts.old"
    mv "${WANXIANG_DIR}/dicts" "${BACKUP_DIR}"
  fi
  if ! mv "${STAGING_DIR}/dicts" "${WANXIANG_DIR}/dicts"; then
    if [ -n "${BACKUP_DIR}" ] && [ -e "${BACKUP_DIR}" ]; then
      mv "${BACKUP_DIR}" "${WANXIANG_DIR}/dicts" || true
    fi
    echo "ERROR: Failed to replace ${WANXIANG_DIR}/dicts atomically." >&2
    exit 1
  fi

  VERSION_TMP="$(mktemp "${WANXIANG_DIR}/.version.XXXXXX")"
  printf '%s\n' "${EXPECTED_CACHE_KEY}" > "${VERSION_TMP}"
  mv "${VERSION_TMP}" "${WANXIANG_VERSION_FILE}"
  VERSION_TMP=""

  cleanup_download_tmp
  trap - EXIT
fi

mkdir -p "$(dirname "${OUTPUT_BIN}")"
PYTHONPATH="${REPO_ROOT}/ml/src" python3 -m mixed_ml.lexicon_compiler \
  --binary-output "${OUTPUT_BIN}" \
  --scheme "${REPO_ROOT}/config/shuangpin/xiaohe.json" \
  --rime-dict "${WANXIANG_DIR}/dicts/zi.dict.yaml" \
  --rime-dict "${WANXIANG_DIR}/dicts/jichu.dict.yaml" \
  --rime-dict "${WANXIANG_DIR}/dicts/duoyin.dict.yaml" \
  --rime-dict "${WANXIANG_DIR}/dicts/diming.dict.yaml" \
  --rime-dict "${WANXIANG_DIR}/dicts/mingren.dict.yaml" \
  --rime-dict "${WANXIANG_DIR}/dicts/yiren.dict.yaml" \
  --base-en-dict "${WANXIANG_DIR}/dicts/en.dict.yaml" \
  --rime-mixed-table "${WANXIANG_DIR}/dicts/mixed.dict.yaml" \
  --cn-dict "${REPO_ROOT}/config/cn_dicts/tech_cn_supplement.txt" \
  --en-dict "${REPO_ROOT}/config/en_dicts/brands_and_acronyms.txt" \
  --en-dict "${REPO_ROOT}/config/en_dicts/tech_supplement.txt" \
  --blocklist "${REPO_ROOT}/config/lexicon_blocklist.txt"

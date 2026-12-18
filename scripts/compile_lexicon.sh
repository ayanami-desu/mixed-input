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
WANXIANG_RELEASE_TAG="${MIXEDINPUT_WANXIANG_TAG:-v18.4.1}"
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

NEED_DOWNLOAD=0
if [ ! -f "${WANXIANG_DIR}/dicts/jichu.dict.yaml" ] || [ ! -f "${WANXIANG_DIR}/dicts/zi.dict.yaml" ]; then
  NEED_DOWNLOAD=1
elif [ -f "${WANXIANG_VERSION_FILE}" ] && [ "$(cat "${WANXIANG_VERSION_FILE}")" != "${WANXIANG_RELEASE_TAG}" ]; then
  NEED_DOWNLOAD=1
fi

if [ "${NEED_DOWNLOAD}" -eq 1 ]; then
  mkdir -p "${WANXIANG_DIR}"
  WX_ZIP="$(mktemp /tmp/rime-wanxiang-base.XXXXXX.zip)"
  trap 'rm -f "${WX_ZIP}"' EXIT
  echo "正在下载万象 Base 词库 (${WANXIANG_RELEASE_TAG}, CC BY 4.0)..."
  curl -fsSL "https://github.com/amzxyz/rime_wanxiang/releases/download/${WANXIANG_RELEASE_TAG}/rime-wanxiang-base.zip" -o "${WX_ZIP}"
  rm -rf "${WANXIANG_DIR}/dicts"
  unzip -qo "${WX_ZIP}" "dicts/*" -d "${WANXIANG_DIR}"
  printf '%s\n' "${WANXIANG_RELEASE_TAG}" > "${WANXIANG_VERSION_FILE}"
  rm -f "${WX_ZIP}"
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

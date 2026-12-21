#!/usr/bin/env bash
# Shared macOS build, signing, and in-place InputMethod installation helpers
# sourced by repository-internal scripts under scripts/.

mixedinput_require_macos_26() {
  local version major
  version="$(sw_vers -productVersion 2>/dev/null || echo unknown)"
  major="$(printf '%s\n' "${version}" | cut -d. -f1)"
  if ! [[ "${major}" =~ ^[0-9]+$ ]] || [ "${major}" -lt 26 ]; then
    echo "ERROR: MixedInput 仅支持 macOS 26.0+ (Apple Silicon)，当前系统版本: ${version}" >&2
    return 1
  fi
}

# A stable local signing identity ("MixedInput Dev") keeps TCC/Accessibility grants valid across rebuilds;
# falls back to ad-hoc ("-") if not yet created via `bash scripts/setup_dev_cert.sh`.
mixedinput_resolve_dev_sign_identity() {
  local identity="${MIXEDINPUT_CODESIGN_IDENTITY:-}"
  if [ -z "${identity}" ]; then
    identity="$(security find-identity -v -p codesigning 2>/dev/null | sed -n 's/.*"\(MixedInput Dev\)".*/\1/p' | head -1 || true)"
  fi
  if [ -z "${identity}" ]; then
    identity="-"
  fi
  printf '%s\n' "${identity}"
}

mixedinput_build_and_sign_local_app() {
  local repo_root="$1"
  local derived_data="$2"
  local sign_identity="$3"
  local built_app="${derived_data}/Build/Products/Release/MixedInputApp.app"
  local xpc_in_build="${built_app}/Contents/XPCServices/MixedInputEngine.xpc"
  local helper_in_build="${built_app}/Contents/Helpers/MixedInputManager.app"

  (
    cd "${repo_root}/macos"
    xcodegen generate
    xcodebuild \
      -project MixedInput.xcodeproj \
      -scheme MixedInputApp \
      -configuration Release \
      -derivedDataPath "${derived_data}" \
      CODE_SIGN_IDENTITY="${sign_identity}" \
      CODE_SIGN_STYLE=Manual \
      DEVELOPMENT_TEAM="" \
      build
  )

  if [ ! -d "${built_app}" ]; then
    echo "ERROR: 未找到构建产物: ${built_app}" >&2
    return 1
  fi
  if [ ! -d "${xpc_in_build}" ]; then
    echo "ERROR: Missing embedded XPC service at ${xpc_in_build}" >&2
    return 1
  fi

  codesign --force --sign "${sign_identity}" "${xpc_in_build}"
  if [ -d "${helper_in_build}" ]; then
    codesign --force --sign "${sign_identity}" "${helper_in_build}"
  fi
  codesign --force --sign "${sign_identity}" "${built_app}"
  codesign --verify --deep --strict "${built_app}"
}

mixedinput_install_app_inplace() {
  local built_app="$1"
  local installed_app="$2"

  mkdir -p "$(dirname "${installed_app}")"
  # In-place ditto avoids momentarily deleting the bundle, which would cause HIToolbox
  # to purge MixedInput from AppleEnabledInputSources; clear stale Contents subdirs first.
  rm -rf \
    "${installed_app}/Contents/_CodeSignature" \
    "${installed_app}/Contents/Helpers" \
    "${installed_app}/Contents/XPCServices" \
    "${installed_app}/Contents/Resources"
  ditto "${built_app}" "${installed_app}"
  touch "${installed_app}"
  codesign --verify --deep --strict "${installed_app}"
}

mixedinput_refresh_ime_bundle() {
  local built_app="$1"
  local derived_data="$2"
  local installed_app="$3"
  local lsregister="${MIXEDINPUT_LSREGISTER:-/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister}"
  local helper_in_build="${built_app}/Contents/Helpers/MixedInputManager.app"
  local installed_helper="${installed_app}/Contents/Helpers/MixedInputManager.app"

  if [ -x "${lsregister}" ]; then
    "${lsregister}" -u "${built_app}" >/dev/null 2>&1 || true
    if [ -d "${helper_in_build}" ]; then
      "${lsregister}" -u "${helper_in_build}" >/dev/null 2>&1 || true
    fi
  fi

  rm -rf "${derived_data}"

  if [ -x "${lsregister}" ]; then
    "${lsregister}" -f -R -trusted "${installed_app}" >/dev/null 2>&1 || true
    if [ -d "${installed_helper}" ]; then
      "${lsregister}" -f -R -trusted "${installed_helper}" >/dev/null 2>&1 || true
    fi
  fi

  pkill -x MixedInputManager >/dev/null 2>&1 || true
  if [ -d "${installed_helper}" ]; then
    open -n -g -j -W -a "${installed_helper}" --args --prewarm >/dev/null 2>&1 || true
  fi

  pkill -9 -x MixedInputEngine >/dev/null 2>&1 || true
  pkill -x MixedInputApp >/dev/null 2>&1 || true
}

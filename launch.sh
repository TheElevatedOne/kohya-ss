#!/usr/bin/env bash
# Start Kohya's GUI. Runs ./setup.sh first when .venv is missing or uv.lock changed
# (after a `git pull`), with the PyTorch build chosen last time.
#
#   ./launch.sh                       open the GUI on http://127.0.0.1:7860
#   ./launch.sh --window              in its own window (GTK + WebKit2GTK 4.1)
#   ./launch.sh --listen 0.0.0.0 --username me --password secret
#   ./launch.sh --help                every GUI option
#
# Setup options (--cuda, --rocm, --xpu, --dev) are passed on to ./setup.sh and
# reinstall PyTorch when they differ from the installed build.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
MARKER=.venv/.kohya-setup

setup_args=()
gui_args=()
for arg in "$@"; do
  case "$arg" in
    --cuda | --rocm | --use-rocm | --xpu | --ipex | --use-ipex | --dev | -y | --yes | --quiet) setup_args+=("$arg") ;;
    *) gui_args+=("$arg") ;;
  esac
done

marker_value() { [[ -f "$MARKER" ]] && sed -n "s/^$1=//p" "$MARKER"; }
lock_hash() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum uv.lock; else shasum -a 256 uv.lock; fi | cut -d' ' -f1
}

wanted_backend=""
for arg in "${setup_args[@]}"; do
  case "$arg" in
    --cuda) wanted_backend=cuda ;;
    --rocm | --use-rocm) wanted_backend=rocm ;;
    --xpu | --ipex | --use-ipex) wanted_backend=xpu ;;
  esac
done
installed_backend="$(marker_value backend || true)"

if [[ ! -x .venv/bin/python || ! -f "$MARKER" ]]; then
  echo "No installation yet: running ./setup.sh"
  ./setup.sh "${setup_args[@]}"
elif [[ -n "$wanted_backend" && "$wanted_backend" != "$installed_backend" ]] ||
  [[ " ${setup_args[*]} " == *" --dev "* && "$(marker_value dev)" != 1 ]]; then
  ./setup.sh "${setup_args[@]}"
elif [[ "$(marker_value lock)" != "$(lock_hash)" ]]; then
  echo "Dependencies changed since the last setup: updating"
  extra=(--yes)
  [[ "$(marker_value dev)" == 1 ]] && extra+=(--dev)
  [[ -n "$installed_backend" && "$installed_backend" != macos ]] && extra+=("--$installed_backend")
  ./setup.sh "${extra[@]}" "${setup_args[@]}"
fi
backend="$(marker_value backend)"

# WSL: the NVIDIA driver's libraries
if [[ -d /usr/lib/wsl/lib && -z "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH=/usr/lib/wsl/lib
fi

if [[ "$backend" == rocm && -z "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
  # RDNA2 cards that ROCm does not list (RX 6700/6600/6500: gfx1031-gfx1036) run as gfx1030.
  # The kernel's KFD topology names each GPU's target, so rocminfo is not needed.
  if grep -Eqs '^gfx_target_version 10030[1-6]$' /sys/class/kfd/kfd/topology/nodes/*/properties; then
    export HSA_OVERRIDE_GFX_VERSION=10.3.0
    echo "AMD RDNA2 GPU: HSA_OVERRIDE_GFX_VERSION=10.3.0 (set it yourself to override)"
  fi
fi
if [[ "$backend" == xpu ]]; then
  export NEOReadDebugKeys="${NEOReadDebugKeys:-1}"
  export ClDeviceGlobalMemSizeAvailablePercent="${ClDeviceGlobalMemSizeAvailablePercent:-100}"
  export SYCL_CACHE_PERSISTENT="${SYCL_CACHE_PERSISTENT:-1}"
  export PYTORCH_ENABLE_XPU_FALLBACK="${PYTORCH_ENABLE_XPU_FALLBACK:-1}"
fi

exec .venv/bin/python kohya_gui.py "${gui_args[@]}"

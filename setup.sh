#!/usr/bin/env bash
# Install Kohya's GUI into .venv: PyTorch for your GPU and every dependency.
#
#   ./setup.sh                 detect the GPU (NVIDIA, AMD, Intel, Apple) and install
#   ./setup.sh --rocm          or pick the PyTorch build: --cuda, --rocm, --xpu
#   ./setup.sh --dev           also the test tools (pytest, black, playwright)
#   ./setup.sh --yes           never ask (install uv without asking)
#
# Run it again after `git pull`; launch.sh does that for you when uv.lock changed.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
MARKER=.venv/.kohya-setup

backend=""
dev=0
assume_yes=0
quiet=()
for arg in "$@"; do
  case "$arg" in
    --cuda) backend=cuda ;;
    --rocm | --use-rocm) backend=rocm ;;
    --xpu | --ipex | --use-ipex) backend=xpu ;;
    --dev) dev=1 ;;
    -y | --yes) assume_yes=1 ;;
    -q | --quiet) quiet=(--quiet) ;;
    -h | --help)
      sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "setup.sh: unknown option '$arg' (see ./setup.sh --help)" >&2
      exit 2
      ;;
  esac
done

say() { printf '\033[1m==>\033[0m %s\n' "$*"; }
die() {
  printf '\033[31merror:\033[0m %s\n' "$*" >&2
  exit 1
}

detect_backend() {
  if [[ "$(uname -s)" == Darwin ]]; then
    [[ "$(uname -m)" == arm64 ]] || die "Intel Macs are not supported (no recent PyTorch for them)."
    echo macos
  elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    echo cuda
  elif [[ -e /dev/kfd ]] || command -v rocminfo >/dev/null 2>&1; then
    echo rocm
  elif command -v xpu-smi >/dev/null 2>&1 || compgen -G "/sys/class/drm/card*/device/driver/module/drivers/pci:xe" >/dev/null ||
    { command -v lspci >/dev/null 2>&1 && lspci | grep -Eiq 'VGA.*Intel.*(Arc|Battlemage|Alchemist)'; }; then
    echo xpu
  else
    echo cuda
  fi
}

if [[ -z "$backend" ]]; then
  backend="$(detect_backend)"
  say "Detected PyTorch build: $backend (override with --cuda, --rocm or --xpu)"
elif [[ "$(uname -s)" == Darwin ]]; then
  backend=macos
fi
if [[ "$backend" != cuda && "$backend" != macos && "$(uname -m)" != x86_64 ]]; then
  die "The $backend build of PyTorch exists for x86_64 only."
fi
if [[ "$backend" == cuda ]] && ! command -v nvidia-smi >/dev/null 2>&1; then
  say "No NVIDIA driver found: installing the CUDA build anyway (it also runs on the CPU, slowly)."
fi

# uv manages Python 3.11 and the packages.
if ! command -v uv >/dev/null 2>&1 && [[ -x "$HOME/.local/bin/uv" ]]; then
  export PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v uv >/dev/null 2>&1; then
  if ((assume_yes == 0)); then
    read -r -p "uv (https://astral.sh/uv) is needed and not installed. Install it now? [Y/n] " answer
    [[ -z "$answer" || "$answer" =~ ^[Yy] ]] || die "Install uv yourself (https://astral.sh/uv), then run ./setup.sh again."
  fi
  command -v curl >/dev/null 2>&1 || die "curl is needed to install uv."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv >/dev/null 2>&1 || die "uv was installed but is not on PATH; open a new terminal and run ./setup.sh again."
fi

# sd-scripts is a git submodule: the trainers live there.
if [[ -d .git ]]; then
  say "Fetching sd-scripts"
  git submodule update --init --recursive
fi
[[ -f sd-scripts/train_network.py ]] ||
  die "sd-scripts/ is empty. Clone with: git clone --recursive https://github.com/TheElevatedOne/kohya-ss"

say "Installing Python 3.11, PyTorch ($backend) and the dependencies into .venv (the first time takes a while)"
groups=(--no-default-groups --group "$backend")
((dev)) && groups+=(--group dev)
uv sync "${quiet[@]}" "${groups[@]}"

say "Checking PyTorch"
.venv/bin/python - <<'EOF' || die "PyTorch does not import; see the error above."
import torch

if torch.cuda.is_available():
    kind = "ROCm" if torch.version.hip else "CUDA"
    names = ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
    print(f"  torch {torch.__version__}, {kind}: {names}")
elif hasattr(torch, "xpu") and torch.xpu.is_available():
    print(f"  torch {torch.__version__}, Intel XPU: {torch.xpu.get_device_name(0)}")
elif torch.backends.mps.is_available():
    print(f"  torch {torch.__version__}, Apple MPS")
else:
    print(f"  torch {torch.__version__}: no GPU found, training will run on the CPU")
EOF

lock_hash() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum uv.lock; else shasum -a 256 uv.lock; fi | cut -d' ' -f1
}
printf 'backend=%s\ndev=%s\nlock=%s\n' "$backend" "$dev" "$(lock_hash)" >"$MARKER"

say "Done. Start the GUI with ./launch.sh (./launch.sh --help lists its options)."

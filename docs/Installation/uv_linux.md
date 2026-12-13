# Linux

The steps are in the [README](../../README.md#linux-and-macos): `./setup.sh`, then `./launch.sh`. This page holds the
details per GPU.

## Prerequisites

- Linux x86_64 (NVIDIA, AMD, Intel Arc) or aarch64 (NVIDIA only), Git and `curl`.
- Python is not needed: `uv` downloads Python 3.11, the version in `.python-version`. `setup.sh` installs `uv` into
  `~/.local/bin` if it is missing.
- **NVIDIA**: driver R570 or newer (CUDA 12.8), Turing or newer (RTX 20xx, GTX 16xx and later, Blackwell included).
  PyTorch brings its own CUDA libraries; the CUDA Toolkit is not needed.
- **AMD**: ROCm 7.2 on the host ([AMD's guide](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/)).
- **Intel Arc**: the Intel GPU driver and the oneAPI runtime of your distribution.

## Which PyTorch build

`setup.sh` picks the build from what it finds: `nvidia-smi` → CUDA, `/dev/kfd` or `rocminfo` → ROCm, an Intel Arc card
or `xpu-smi` → XPU, otherwise CUDA (which also runs on the CPU). Override it with a flag; the choice is saved in
`.venv/.kohya-setup` and `launch.sh` keeps it on updates.

| GPU                    | Flag     | PyTorch                |
|------------------------|----------|------------------------|
| NVIDIA                 | `--cuda` | `torch 2.11.0+cu128`   |
| AMD (ROCm 7.2)         | `--rocm` | `torch 2.14.1+rocm7.2` |
| Intel Arc (native XPU) | `--xpu`  | `torch 2.14.1+xpu`     |

The ROCm and XPU builds have no `xformers` and no `bitsandbytes` (8-bit optimizers). Each build is a `uv` dependency
group, so the equivalent by hand is `uv sync --no-default-groups --group rocm`.

On AMD, `launch.sh` sets `HSA_OVERRIDE_GFX_VERSION=10.3.0` for RDNA2 cards that ROCm does not list (gfx1031–gfx1036:
RX 6700, 6600, 6500). Set the variable yourself to use another value. On Intel, it sets the usual Level Zero variables
(`NEOReadDebugKeys`, `ClDeviceGlobalMemSizeAvailablePercent`, `SYCL_CACHE_PERSISTENT`,
`PYTORCH_ENABLE_XPU_FALLBACK`) unless they are set already.

## Linux ARM64 (NVIDIA DGX Spark / GB10)

`./setup.sh` works unchanged on aarch64 with an NVIDIA GPU, such as the DGX Spark (GB10) or a Grace server. `uv` takes the
aarch64 PyTorch (`torch 2.11.0+cu128`) with `bitsandbytes` and `onnxruntime-gpu` 1.32.0, which is built for CUDA 13 as
the device's driver provides. There is no `xformers` for aarch64, so training uses PyTorch's own attention (SDPA).

## WSL

`launch.sh` adds `/usr/lib/wsl/lib` (the Windows NVIDIA driver's libraries) to `LD_LIBRARY_PATH` when it exists and the
variable is empty.

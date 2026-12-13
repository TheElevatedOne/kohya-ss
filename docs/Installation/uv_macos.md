# macOS

The steps are in the [README](../../README.md#linux-and-macos): `./setup.sh`, then `./launch.sh`.

## Prerequisites

- An Apple Silicon Mac (M1 or newer). Intel Macs are not supported: there is no PyTorch new enough for them.
- Git (`xcode-select --install`).
- Python is not needed: `uv` downloads Python 3.11. `setup.sh` installs `uv` into `~/.local/bin` if it is missing.

## Notes

- `setup.sh` installs `torch 2.14.1` with the MPS backend. The `--cuda`, `--rocm` and `--xpu` flags are ignored on macOS.
- `bitsandbytes` (8-bit optimizers) and `xformers` do not exist for macOS. Pick a 32-bit optimizer such as `AdamW` and
  SDPA attention.
- Training on MPS is slower than on a comparable NVIDIA GPU, and some sd-scripts features still assume CUDA. Report what
  fails in the [issue tracker](https://github.com/TheElevatedOne/kohya-ss/issues).

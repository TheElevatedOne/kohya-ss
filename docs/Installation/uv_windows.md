# Windows

The steps are in the [README](../../README.md#windows): `setup.bat`, then `launch.bat`.

## Prerequisites

- [Git for Windows](https://git-scm.com/download/win).
- An NVIDIA GPU: driver R570 or newer (CUDA 12.8), Turing or newer (RTX 20xx, GTX 16xx and later, Blackwell included).
  PyTorch brings its own CUDA libraries; the CUDA Toolkit is not needed.
- Python is not needed: `uv` downloads Python 3.11. `setup.bat` installs `uv` with its PowerShell installer if it is
  missing.
- If the GUI stops with a missing DLL error, install the
  [Visual Studio redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe).

## Notes

- `setup.bat` installs the CUDA build of PyTorch with `uv sync --link-mode=copy`; AMD and Intel GPUs are not supported
  on Windows.
- Both scripts set `PYTHONUTF8=1`, so file names and captions with non-ASCII characters work.
- Double-clicking `launch.bat` keeps its window open after the GUI stops, so an error stays readable.
- `launch.bat` runs `setup.bat` again when `uv.lock` changed after a `git pull`.

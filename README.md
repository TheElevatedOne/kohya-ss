# kohya-ss

![Static Badge](https://img.shields.io/badge/CLAUDE-VIBECODED?style=for-the-badge&logo=claude&label=VIBECODED&labelColor=%23333333&color=%23de7356) [![License](https://img.shields.io/badge/license-Apache%202.0-blue?style=for-the-badge)](LICENSE.md)

A browser GUI for training Stable Diffusion, SDXL, SD3, Flux and other image models (LoRA, DreamBooth, fine-tuning,
textual inversion) with [kohya-ss/sd-scripts][sd-scripts]. You fill in fields, it writes the TOML config and runs the
trainer.

This is a fork of [bmaltais/kohya_ss][upstream] (v28.0.0). It trains the same way and reads the same configs and
presets; the changes are in setup, the trainer's console, latent caching, sample images and the GUI itself.

![The LoRA tab: architecture picker, the Essentials section and the training bar at the bottom](docs/images/gui-lora.png)

## List of Contents

- **[What this fork changes](#what-this-fork-changes)**
- **[Requirements](#requirements)**
- **[Installation](#installation)**
  - [Linux and macOS](#linux-and-macos)
  - [Windows](#windows)
  - [Updating](#updating)
- **[Usage](#usage)**
  - [Launch options](#launch-options)
  - [Sample images during training](#sample-images-during-training)
  - [Defaults in `config.toml`](#defaults-in-configtoml)
  - [Running on a server](#running-on-a-server)
- **[Trainer runtime settings](#trainer-runtime-settings)**
- **[Troubleshooting](#troubleshooting)**
- **[Documentation](#documentation)**
- **[Development](#development)**
- **[License](#license)**

## What this fork changes

- **Readable trainer console** – one line per event with a short timestamp. The list of up to a few hundred buckets
  becomes one summary line; Japanese duplicates of each message, Hugging Face HTTP requests and the dump of every
  default dataset setting are gone.
- **Faster latent caching** – sd-scripts encodes one image at a time by default. Here the VAE batch is sized from free
  VRAM for each bucket and halves itself after an out-of-memory error; images load on up to 16 threads and the `.npz`
  files are written in the background.
- **Live training status** – the bar at the bottom shows the stage (loading, caching latents, training, sampling,
  saving), step, epoch, loss, speed and time left, and the real error when a run fails. The browser tab title shows the
  progress.
- **txt2img-style sample settings** – prompt, negative prompt, sampling method, schedule type (Karras, exponential,
  beta), steps, CFG scale, width, height, seed and images per prompt, as in the Stable Diffusion web UI. The generated
  images show in a gallery on the training tab, and each PNG carries its settings in the web UI's `parameters` format.
- **Appearance settings** – light, dark or system colour scheme, 17 accent colours, four corner styles and a text size,
  under **Settings → Appearance**.
- **Field help on hover** – hold the pointer over any field, value included, to read what it does.
- **Own window** – `--window` opens the GUI in a GTK window instead of a browser tab.
- **Setup and launch scripts** – `setup.sh` picks the PyTorch build for your GPU; `launch.sh` updates the install
  when `uv.lock` changed after a `git pull`.

The trainer patches live in `trainer_runtime/` and load when a training starts; `sd-scripts/` itself is not changed.
`KOHYA_RUNTIME_HOOKS=0` switches them off (see [Trainer runtime settings](#trainer-runtime-settings)).

## Requirements

You need [Git](https://git-scm.com/downloads) and one of these GPUs. Python and PyTorch are not needed: the setup script
installs [`uv`][uv], which downloads Python 3.11 and the right PyTorch into `.venv`. Plan for about 10 GB of disk for
`.venv`.

| GPU                                   | Needs                                                                         | PyTorch          |
|---------------------------------------|-------------------------------------------------------------------------------|------------------|
| NVIDIA (Windows, Linux x86_64, ARM64) | Driver R570 or newer (CUDA 12.8), RTX 20xx / GTX 16xx or newer                | 2.11.0, cu128    |
| AMD (Linux x86_64)                    | ROCm 7.2 on the host                                                          | 2.14.1, ROCm 7.2 |
| Intel Arc (Linux x86_64)              | Intel GPU driver and the oneAPI runtime                                       | 2.14.1, XPU      |
| Apple Silicon (macOS)                 | An M-series Mac. No 8-bit optimizers and no `xformers`                        | 2.14.1, MPS      |

Pascal (GTX 10xx), Volta and Intel Macs are not supported. `--window` also needs GTK 3 and WebKit2GTK 4.1 in the
system Python (`python-gobject` and `webkit2gtk-4.1` on Arch).

## Installation

### Linux and macOS

```sh
git clone --recursive https://github.com/TheElevatedOne/kohya-ss
cd kohya-ss
./setup.sh
./launch.sh
```

`setup.sh` fetches the `sd-scripts` submodule, installs `uv` if it is missing (it asks first), detects the GPU and runs
`uv sync` with the matching PyTorch build, then checks that PyTorch sees the GPU:

```text
==> Detected PyTorch build: rocm (override with --cuda, --rocm or --xpu)
==> Fetching sd-scripts
==> Installing Python 3.11, PyTorch (rocm) and the dependencies into .venv (the first time takes a while)
==> Checking PyTorch
  torch 2.14.1+rocm7.2, ROCm: AMD Radeon Graphics
==> Done. Start the GUI with ./launch.sh (./launch.sh --help lists its options).
```

| Option                      | Effect                                                   |
|-----------------------------|----------------------------------------------------------|
| `--cuda`, `--rocm`, `--xpu` | Install that PyTorch build instead of the detected one   |
| `--dev`                     | Also install the test tools (pytest, black, Playwright)  |
| `--yes`                     | Never ask; install `uv` without asking                   |
| `--quiet`                   | Less output from `uv`                                    |

Running `./launch.sh` first is fine too: it runs `setup.sh` when there is no `.venv`. On AMD RDNA2 cards that ROCm does
not list (RX 6700, 6600, 6500), `launch.sh` sets `HSA_OVERRIDE_GFX_VERSION=10.3.0`.

### Windows

```powershell
git clone --recursive https://github.com/TheElevatedOne/kohya-ss
cd kohya-ss
setup.bat
launch.bat
```

`setup.bat` installs the CUDA build. It takes `--dev` and `--yes` like `setup.sh`. You can also double-click
`launch.bat`; its window stays open after the GUI stops, so an error stays readable.

### Updating

```sh
git pull
./launch.sh
```

`launch.sh` and `launch.bat` notice that `uv.lock` changed and run the setup again with the PyTorch build you chose
last time. To switch builds, pass it once: `./launch.sh --rocm`. The old `gui-uv.sh` and `gui-uv.bat` still work and
call the launch scripts.

## Usage

1. Pick the tab for what you train (LoRA, DreamBooth, Finetune, Textual Inversion, LeCo, Anima LLLite), then the
   **Architecture**. Only the settings that architecture uses are shown.
2. Fill in **Essentials**: base model, image folder, output folder and name. The closed sections hold working defaults.
   **Filter parameters** finds a setting by name.
3. Press **Start training**. The bar at the bottom shows how far it is; **Print training command** shows what would run.

The image folder holds one subfolder per concept, named `<repeats>_<name>`, for example `10_my_dog`. See
[docs/image_folder_structure.md](docs/image_folder_structure.md).

### Launch options

`launch.sh` and `launch.bat` pass every option except the setup ones to the GUI:

```text
--config CONFIG       Path to the toml config file for interface defaults
--classic             Open the classic GUI (v27 and older)
--listen LISTEN       IP to listen on for connections to Gradio
--username USERNAME   Username for authentication
--password PASSWORD   Password for authentication
--server_port SERVER_PORT
                      Port to run the server listener on
--inbrowser           Open in browser
--window              Open the GUI in its own window (system Python with GTK 3 + WebKit2GTK 4.1);
                      closing the window stops the server and any running job
--share               Share the gradio UI
--headless            Run without local GUI dialogs: hide file/folder picker buttons and skip easygui
                      overwrite confirmation (required for remote/SSH; existing models are overwritten
                      without a prompt)
--language LANGUAGE   Set custom language
--root_path ROOT_PATH `root_path` for Gradio to enable reverse proxy support. e.g. /kohya_ss
--debug               Debug on
```

Examples:

```sh
./launch.sh --inbrowser                   # open http://127.0.0.1:7860 in the browser
./launch.sh --window                      # in its own window
./launch.sh --server_port 7861 --classic  # the old GUI on another port
```

When the port (7860 by default) is taken, the GUI moves to the next free one, 7861, 7862 and so on, and logs which
one it took.

### Sample images during training

Open the **Samples** section of a training tab:

![The Samples section: prompt, negative prompt, sampling method, schedule type, steps, CFG, size and seed](docs/images/gui-samples.png)

- **Prompt** takes one prompt per line; each line is one image (or **Images per prompt** images).
- **Width** and **Height** at 0 use the training resolution. **Seed** -1 is random; with a fixed seed and several images
  per prompt the seeds are seed, seed+1, and so on.
- **Guidance** applies to Flux and Chroma, **Flow shift** to SD3, Flux and Lumina. Those models use their own sampler,
  so **Sampling method** and **Schedule type** do nothing for them. Euler a, DDIM and PNDM only have their own schedule.
- Images are made only when **Sample every n epochs** or **Sample every n steps** is set; the GUI warns otherwise.
- They are saved in `<output dir>/sample/` and shown under **Sample images** on the tab. Click one to see its settings.

**Extra prompt lines** takes raw sd-scripts prompt lines (or a path to a prompt file) for anything the controls don't
cover, one image per line:

```text
a red cube on a table --n blurry --w 1024 --h 1024 --s 28 --l 7 --d 42 --ss dpmsolver++:karras
```

`--n` negative prompt, `--w`/`--h` size, `--s` steps, `--l` CFG scale, `--d` seed, `--ss` sampler with an optional
`:karras`, `:exponential` or `:beta` schedule, `--g` guidance, `--fs` flow shift.

### Defaults in `config.toml`

The GUI fills its fields from `config.toml` in the repository folder at start. Copy `config example.toml` to
`config.toml` and keep only the keys you want; the example lists every section. Use `/` in paths on Windows too.

```toml
[model]
models_dir = "/data/models"
train_data_dir = "/data/datasets/my_lora/img"

[folders]
output_dir = "/data/outputs"

[server]
allowed_paths = ["/mnt/external/models"]   # folders outside the repo the GUI may read
```

**Settings → Appearance** writes its choices to the `[settings]` section itself. `--config <file>` reads another file.

### Running on a server

Start with `--headless` when the browser is on another machine: native file pickers and the overwrite prompt would
open on the server, where nobody can answer them, and block the training.

> [!WARNING]
> `--listen 0.0.0.0` or `--share` lets anyone who reaches the port run training and read or write files as your user.
> Always set `--username` and `--password` with them.

```sh
./launch.sh --listen 0.0.0.0 --server_port 7860 --headless --username me --password 'a long password'
```

Docker: `docker compose up` builds and starts the image (NVIDIA only). See
[docs/installation_docker.md](docs/installation_docker.md).

## Trainer runtime settings

Environment variables read by the trainer patches. Set them before `./launch.sh`; the training inherits them.

| Variable                 | Default                    | Effect                                                         |
|--------------------------|----------------------------|----------------------------------------------------------------|
| `KOHYA_RUNTIME_HOOKS`    | `1`                        | `0` runs sd-scripts unpatched (original console and caching)   |
| `KOHYA_LATENT_CACHE`     | –                          | `original` keeps sd-scripts' own latent caching only           |
| `KOHYA_LATENT_BATCH`     | automatic                  | Fixed VAE batch size for caching (still halves on OOM)         |
| `KOHYA_LATENT_MAX_BATCH` | `64`                       | Upper limit of the automatic batch size                        |
| `KOHYA_LATENT_WORKERS`   | CPU threads, at most 16    | Image loader threads for caching                               |

A **VAE batch size** above 1 in the GUI is used as the upper limit of the automatic size.

## Troubleshooting

- **`sd-scripts/ is empty`** – the clone was made without `--recursive`. Run `git submodule update --init --recursive`.
- **PyTorch sees no GPU** – `setup.sh` prints what it found. Check the driver (`nvidia-smi`, `rocminfo`), then run
  `./setup.sh --cuda` (or `--rocm`, `--xpu`) to force the build.
- **Out of memory while caching latents** – the batch halves itself; set `KOHYA_LATENT_MAX_BATCH=8` to start lower.
- **Training stops with no visible reason** – the status bar shows the last error line; the full output is in the
  terminal that runs `launch.sh`.
- **`No module named tkinter`** – delete `.venv` and run `./setup.sh` again.
- **Windows: page file errors** – raise the page file size in the Windows system settings.

Bugs go to the [issue tracker][issues], with the terminal output and the saved training `.toml`. Security problems go
through [SECURITY.md](SECURITY.md), not a public issue.

## Documentation

- [The GUI in detail](docs/gui_v2.md) – sections, presets, the classic GUI, opening old `.json` configs
- [LoRA training guide](docs/LoRA/top_level.md) and [LoRA options](docs/LoRA/options.md)
- [Fine-tuning](docs/Finetuning/top_level.md)
- [Image folder structure](docs/image_folder_structure.md)
- Per-platform notes: [Linux](docs/Installation/uv_linux.md), [Windows](docs/Installation/uv_windows.md),
  [macOS](docs/Installation/uv_macos.md), [Docker](docs/installation_docker.md)
- The trainers' own options: [sd-scripts docs][sd-scripts-docs]

## Development

```sh
./setup.sh --dev
uv run pytest -q tests/                              # unit tests, no GPU needed
uv run pytest -q -m "smoke and cpu" tests/smoke      # 4 real LoRA steps on the CPU
uv run pytest -q -m browser tests/browser            # GUI tests in headless Chromium
uv run black --check kohya_gui kohya_gui_v2 trainer_runtime tests
```

`AGENTS.md` and [CONTRIBUTING.md](CONTRIBUTING.md) describe the code layout and the rules for changes.

## License

Apache 2.0, see [LICENSE.md](LICENSE.md). Based on [bmaltais/kohya_ss][upstream] and [kohya-ss/sd-scripts][sd-scripts].

[sd-scripts]: https://github.com/kohya-ss/sd-scripts
[sd-scripts-docs]: https://github.com/kohya-ss/sd-scripts/tree/main/docs
[upstream]: https://github.com/bmaltais/kohya_ss
[uv]: https://docs.astral.sh/uv/
[issues]: https://github.com/TheElevatedOne/kohya-ss/issues

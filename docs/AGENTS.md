# docs/

## Purpose

Reference documentation supplementing the root `README.md`: per-feature guides, installation instructions, and localized (`-ja`/`-zh`) copies of training READMEs.

## Ownership

Content-only; no code. Owned jointly by whoever maintains the referenced feature.

## Local Contracts

- `Installation/` — per-platform/package-manager install guides (`uv_linux.md`, `uv_windows.md`, `uv_macos.md`).
- `LoRA/`, `Finetuning/` — feature-specific guides, each with a `top_level.md` overview.
- The sd-scripts training READMEs are not copied here; link to `sd-scripts/docs/` or the upstream repository instead.
- `images/` holds the README screenshots.
- `image_folder_structure.md` and `installation_docker.md` are standalone single-topic guides, not part of a series.

## Work Guidance

- New feature guides should follow the existing `<Feature>/top_level.md` pattern rather than a single flat file, if the feature is expected to grow multiple sub-topics (options, troubleshooting, etc.) — otherwise a flat root-level `.md` is fine.
- Don't duplicate installation steps already covered in the root `README.md`'s Installation Options section; link to it instead.

## Verification

- `uvx typos` checks spelling across the repo, docs included. `.github/workflows/typos.yaml` runs the same check.

## Child DOX Index

None — sub-folders here are content collections, not durable code boundaries.

#!/usr/bin/env bash
# Kept for old instructions and shortcuts: the same as ./launch.sh
# (--use-rocm / --use-ipex still pick the PyTorch build).
exec "$(dirname -- "${BASH_SOURCE[0]}")/launch.sh" "$@"

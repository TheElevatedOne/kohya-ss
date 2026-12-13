"""Runtime patches for the sd-scripts trainers that the GUI launches.

`setup_environment()` puts `trainer_runtime/` on PYTHONPATH, so its `sitecustomize.py`
runs at the start of every child Python process and calls `install()`. That adds an
import hook: when sd-scripts imports one of the modules below, the matching patch is
applied to it. Nothing in the `sd-scripts/` submodule is edited, and a process that
never imports sd-scripts' `library` package is not touched.

A patch that fails (an sd-scripts update renamed what it wraps) is skipped with one
warning; training then runs with sd-scripts' own code. KOHYA_RUNTIME_HOOKS=0 turns
every patch off.
"""

import importlib.abc
import logging
import os
import sys

_PATCHES = {
    "library.utils": ("console", "patch_utils"),
    "library.caching": ("latent_cache", "patch_caching"),
    "library.dataset": ("latent_cache", "patch_dataset"),
    "library.sampling": ("samples", "patch_sampling"),
}


def _apply(name, module):
    submodule, function = _PATCHES[name]
    try:
        patch = getattr(
            __import__(f"{__name__}.{submodule}", fromlist=[function]), function
        )
        patch(module)
    except Exception as error:  # never break training over a cosmetic or speed patch
        logging.getLogger(__name__).warning(
            f"runtime patch for {name} skipped: {error!r}"
        )


class _PatchFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in _PATCHES:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        loader = spec.loader
        if loader is None or not hasattr(loader, "exec_module"):
            return spec
        exec_module = loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            _apply(name, module)

        loader.exec_module = exec_and_patch  # loaders are per-module instances
        return spec


def install():
    if os.environ.get("KOHYA_RUNTIME_HOOKS", "1") == "0":
        return
    if any(isinstance(f, _PatchFinder) for f in sys.meta_path):
        return
    sys.meta_path.insert(0, _PatchFinder())
    for name in _PATCHES:  # already imported (unlikely at startup)
        if name in sys.modules:
            _apply(name, sys.modules[name])

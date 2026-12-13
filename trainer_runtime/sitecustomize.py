"""Loaded at interpreter start in the processes the GUI launches; see kohya_runtime."""

try:
    import kohya_runtime

    kohya_runtime.install()
except Exception as _error:  # pragma: no cover - a broken hook must not stop training
    import sys

    print(f"kohya_runtime not installed: {_error!r}", file=sys.stderr)

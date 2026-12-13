"""The bucket resolution step each trainer accepts.

Every sd-scripts trainer asserts that `bucket_reso_steps` is a multiple of the
factor its model shrinks an image by (VAE x U-Net / patch size): 64 for SD 1.x/2.x,
32 for SDXL, SD3, Flux and HunyuanImage, 16 for Lumina and Anima. It does so only
after loading the dataset, and only when bucketing is on. The factor is read from
the trainer's own `verify_bucket_reso_steps(<n>)` call, so it follows the
submodule, and the GUI can say so before anything starts.
"""

from __future__ import annotations

import functools
import os
import re

_CALL = re.compile(r"verify_bucket_reso_steps\((\d+)\)")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@functools.lru_cache(maxsize=None)
def required_multiple(script_path: str) -> int | None:
    """The multiple `script_path` asserts, or None when it checks nothing."""
    if not os.path.isabs(script_path):
        script_path = os.path.join(_ROOT, script_path)
    try:
        with open(script_path, encoding="utf-8") as f:
            match = _CALL.search(f.read())
    except OSError:
        return None
    return int(match.group(1)) if match else None


def bucket_step_problem(script_path: str, values: dict) -> str:
    """A message when the trainer would reject the bucket step; "" when fine."""
    if not values.get("enable_bucket"):
        return ""
    try:
        step = int(float(values.get("bucket_reso_steps") or 0))
    except (TypeError, ValueError):
        return ""
    need = required_multiple(script_path)
    if not step or not need or step % need == 0:
        return ""
    lower = max(need, step - step % need)
    return (
        f"Bucket resolution steps is {step}, but {os.path.basename(script_path)} "
        f"needs a multiple of {need}: the model shrinks images {need}x, so every "
        f"bucket side must divide by {need}. Use {lower} or {lower + need}."
    )

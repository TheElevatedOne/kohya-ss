"""Sample images with their settings.

sd-scripts logs each sample's settings line by line (prompt, width, height, steps,
CFG, sampler, seed) and saves a bare PNG. This hook collects those lines, and when
`sampling.notify_sample_saved(path)` reports the image it:

- stores the settings in the PNG: A1111-style "parameters" text (read by
  A1111, Forge and ComfyUI loaders) and "kohya_sample" JSON (the GUI's gallery),
- logs one line instead of the eight.

It also gives sd-scripts' samplers a schedule type: a sampler written as
`<sampler>:<karras|exponential|beta>` (the GUI's "Schedule type") gets the
scheduler's matching sigma setting.
"""

import json
import logging
import os
import re
import threading
import time

logger = logging.getLogger(__name__)

# sd-scripts' per-sample log keys (all model families) -> sidecar key
SAMPLE_KEYS = {
    "prompt": "prompt",
    "negative_prompt": "negative_prompt",
    "height": "height",
    "width": "width",
    "sample_steps": "steps",
    "scale": "cfg",
    "cfg_scale": "cfg",
    "guidance_scale": "guidance",
    "sample_sampler": "sampler",
    "seed": "seed",
    "discrete_flow_shift": "flow_shift",
    "flow_shift": "flow_shift",
}
_LINE = re.compile(r"^(%s): (.*)$" % "|".join(SAMPLE_KEYS), re.S)
_FILENAME = re.compile(
    r"_(?:e(?P<epoch>\d{6})|(?P<step>\d{6}))_(?P<index>\d{2})_\d{14}(?:_(?P<seed>\d+))?\.png$"
)

_pending = {}
_lock = threading.Lock()


class SampleSettingsCollector(logging.Handler):
    """Root handler that keeps the settings lines of the sample being made."""

    def emit(self, record):
        try:
            match = _LINE.match(record.getMessage())
        except Exception:
            return
        if match:
            with _lock:
                _pending[SAMPLE_KEYS[match.group(1)]] = match.group(2).strip()


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    return int(number) if number.is_integer() else number


def parse_filename(path):
    match = _FILENAME.search(os.path.basename(path))
    if not match:
        return {}
    info = {"index": int(match.group("index"))}
    if match.group("epoch"):
        info["epoch"] = int(match.group("epoch"))
    if match.group("step"):
        info["step"] = int(match.group("step"))
    if match.group("seed"):
        info["seed"] = int(match.group("seed"))
    return info


def a1111_parameters(info):
    """The PNG text other tools (A1111, Forge, ComfyUI loaders) read."""
    text = info.get("prompt", "")
    if info.get("negative_prompt") not in (None, "", "None"):
        text += f"\nNegative prompt: {info['negative_prompt']}"
    fields = [
        ("Steps", info.get("steps")),
        ("Sampler", info.get("sampler")),
        ("CFG scale", info.get("cfg")),
        ("Guidance", info.get("guidance")),
        ("Seed", info.get("seed")),
        ("Size", f"{info['width']}x{info['height']}" if "width" in info else None),
    ]
    text += "\n" + ", ".join(
        f"{k}: {v}" for k, v in fields if v not in (None, "", "None")
    )
    return text


def record_sample(path):
    with _lock:
        settings = dict(_pending)
        _pending.clear()
    info = {k: _number(v) for k, v in settings.items()}
    info.update(parse_filename(path))
    if info.get("seed") in (None, "", "None"):
        info["seed"] = "random"
    info["file"] = os.path.abspath(path)
    info["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        from PIL import Image, PngImagePlugin

        with Image.open(path) as image:
            image.load()
            info["width"], info["height"] = image.size  # what was really made
            meta = PngImagePlugin.PngInfo()
            meta.add_text("parameters", a1111_parameters(info))
            meta.add_text("kohya_sample", json.dumps(info))
            image.save(path, pnginfo=meta)
    except Exception as error:
        logger.debug(f"sample metadata not written into {path}: {error!r}")

    when = (
        f"epoch {info['epoch']}" if "epoch" in info else f"step {info.get('step', '?')}"
    )
    details = [f"{info.get('width')}x{info.get('height')}"]
    for key, label in (
        ("steps", "steps"),
        ("cfg", "CFG"),
        ("guidance", "guidance"),
        ("sampler", ""),
        ("seed", "seed"),
    ):
        if info.get(key) not in (None, "", "None"):
            details.append(f"{label} {info[key]}".strip())
    prompt = str(info.get("prompt", ""))
    prompt = prompt if len(prompt) <= 80 else prompt[:77] + "..."
    logger.info(
        f"Sample {info.get('index', '?')} ({when}): {', '.join(details)} | {prompt} -> {path}"
    )


SIGMA_SCHEDULES = {
    "karras": "use_karras_sigmas",
    "exponential": "use_exponential_sigmas",
    "beta": "use_beta_sigmas",
}


def with_schedule(get_my_scheduler):
    """Wrap sd-scripts' `get_my_scheduler` to read `<sampler>:<schedule>`."""
    import inspect

    def wrapper(*args, **kwargs):
        name = kwargs.get("sample_sampler", args[0] if args else None)
        schedule = None
        if isinstance(name, str) and ":" in name:
            name, schedule = (part.strip() for part in name.split(":", 1))
            if "sample_sampler" in kwargs:
                kwargs["sample_sampler"] = name
            else:
                args = (name,) + tuple(args[1:])
        scheduler = get_my_scheduler(*args, **kwargs)
        flag = SIGMA_SCHEDULES.get((schedule or "").lower())
        if schedule and flag is None:
            logger.warning(
                f"unknown schedule type {schedule!r}: using the sampler's own"
            )
        if flag:
            cls = type(scheduler)
            if flag in inspect.signature(cls.__init__).parameters:
                scheduler = cls.from_config(scheduler.config, **{flag: True})
            else:
                logger.warning(f"{name} has no {schedule} schedule: using its own")
        return scheduler

    wrapper.__wrapped__ = get_my_scheduler
    return wrapper


def patch_sampling(module):
    """Hook for `library.sampling`."""
    if hasattr(module, "get_my_scheduler"):
        module.get_my_scheduler = with_schedule(module.get_my_scheduler)
    original = module.notify_sample_saved

    def notify_sample_saved(path):
        try:
            record_sample(path)
        except Exception as error:
            logger.warning(f"sample settings not saved for {path}: {error!r}")
        original(path)

    notify_sample_saved.__wrapped__ = original
    module.notify_sample_saved = notify_sample_saved
    ensure_collector()


def ensure_collector():
    """(Re)attach the collector; sd-scripts' setup_logging(reset=True) drops it."""
    root = logging.getLogger()
    if not any(isinstance(h, SampleSettingsCollector) for h in root.handlers):
        root.addHandler(SampleSettingsCollector())

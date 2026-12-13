"""Readable console output for the sd-scripts trainers.

sd-scripts logs through a wide RichHandler (a file:line column on every line), prints
each message in English and Japanese, lists every bucket on its own line and dumps the
whole dataset config. This module swaps the console handler for a compact one and
rewrites or drops the noisy records. A console log level of DEBUG
(`--console_log_level DEBUG`) turns every rewrite off.
"""

import builtins
import logging
import os
import re
import sys
import time
import warnings

# " / <Japanese translation>" up to the value separator (":", "=") or the end of line.
_CJK = "　-ヿ㐀-鿿＀-￯"
_JA_SUFFIX = re.compile(rf"\s*/\s*[^/:=：\n]*?[{_CJK}][^:=：\n]*?(?=\s*[:=：]|\s*$)")
_BUCKET = re.compile(r"^bucket \d+: resolution \((\d+), (\d+)\), count: (\d+)$")
_AR_ERROR = re.compile(r"^mean ar error \(without repeats\): ([\d.eE+-]+)$")

# Records that only repeat what the next line says, or are normal and harmless.
_DROP = [
    re.compile(p)
    for p in (
        r"^HTTP Request: ",
        r"unauthenticated requests to the HF Hub",
        r"<All keys matched successfully>$",
        r"^epoch is incremented\.",
        r"^building (U-Net|text encoders|VAE)$",
        r"^caching latents with caching strategy\.$",
        r"^caching latents\.\.\.$",
        r"^number of images \(including repeats\)",
        r"^\[Prepare dataset \d+\]$",
        r"^\[Dataset \d+\]$",
        r"^(prepare images|loading image sizes|make buckets)\.?$",
        r"^get image size from name of cache files$",
        r"^cache_latents_to_disk is enabled, so cache_latents is also enabled",
        r"^no regularization images",
        r"^0 reg images with repeats\.$",
        r"^create LoRA for Text Encoder ?\d*:$",
        r"^enable LoRA for (text encoder|U-Net): \d+ modules$",
        # one "Sample N (...)" line replaces these (samples.py)
        r"^(prompt|negative_prompt|height|width|sample_steps|scale|cfg_scale|"
        r"guidance_scale|sample_sampler|seed|discrete_flow_shift|flow_shift): ",
    )
]

# Dataset/subset dump values that are just defaults; their keys are left out.
_DEFAULT_VALUES = {"False", "None", "0", "0.0", "{}", "0,", "1,", '""', "", "---===---"}
_ALWAYS_SHOWN = {
    "image_dir",
    "metadata_file",
    "image_count",
    "num_repeats",
    "batch_size",
    "resolution",
}

_LEVEL_STYLE = {
    logging.DEBUG: ("DEBUG ", "2"),
    logging.WARNING: ("WARN  ", "33"),
    logging.ERROR: ("ERROR ", "31"),
    logging.CRITICAL: ("FATAL ", "1;31"),
}


def strip_japanese(text: str) -> str:
    """Drop the Japanese half of sd-scripts' bilingual messages."""
    if not re.search(f"[{_CJK}]", text):
        return text
    return "\n".join(_JA_SUFFIX.sub("", line) for line in text.split("\n"))


def _use_color(stream) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("KOHYA_LOG_COLOR") == "1":
        return True
    return hasattr(stream, "isatty") and stream.isatty()


def summarize_dataset_dump(message: str) -> str:
    """Condense the multi-line "[Dataset N] / [Subset N of Dataset N]" dump."""
    blocks, current = [], None
    for raw in message.split("\n"):
        line = raw.strip()
        if not line:
            continue
        header = re.match(r"^\[(.+)\]$", line)
        if header:
            current = [header.group(1), []]
            blocks.append(current)
            continue
        key, sep, value = line.partition(": ")
        if current is None or not sep:
            continue
        value = value.strip()
        if key in _ALWAYS_SHOWN or value not in _DEFAULT_VALUES:
            current[1].append(f"{key}={value}")
    lines = []
    for title, items in blocks:
        indent = "  " if title.startswith("Subset") else ""
        lines.append(f"{indent}{title}: {', '.join(items)}")
    return "\n".join(lines) if lines else message


class _BucketSummary:
    """Collects the per-bucket lines and turns them into one summary line."""

    def __init__(self):
        self.buckets = []

    def add(self, width, height, count):
        self.buckets.append((int(width), int(height), int(count)))

    def flush(self, ar_error=None):
        if not self.buckets:
            return None
        buckets, self.buckets = self.buckets, []
        total = sum(c for _, _, c in buckets)
        top = sorted(buckets, key=lambda b: -b[2])[:5]
        areas = sorted(buckets, key=lambda b: b[0] * b[1])
        smallest, largest = areas[0], areas[-1]
        text = (
            f"{len(buckets)} buckets for {total} images "
            f"({smallest[0]}x{smallest[1]} .. {largest[0]}x{largest[1]}); "
            f"most used: {', '.join(f'{w}x{h} ({c})' for w, h, c in top)}"
        )
        if ar_error is not None:
            text += f"; mean aspect ratio error {float(ar_error):.3f}"
        return text


class CompactFilter(logging.Filter):
    """Rewrites or drops records; collapses the bucket list into one line."""

    def __init__(self):
        super().__init__()
        self.buckets = _BucketSummary()

    def filter(self, record: logging.LogRecord) -> bool:
        if logging.getLogger().getEffectiveLevel() <= logging.DEBUG:
            return True
        try:
            message = record.getMessage()
        except Exception:
            return True

        bucket = _BUCKET.match(message)
        if bucket:
            self.buckets.add(*bucket.groups())
            return False
        ar_error = _AR_ERROR.match(message)
        summary = self.buckets.flush(ar_error.group(1) if ar_error else None)
        if summary is not None:
            if ar_error:
                message = summary
            else:
                _emit_extra(record, summary)
        elif ar_error:
            return False

        if any(p.search(message) for p in _DROP):
            return False
        if message.startswith("[Dataset ") and "\n" in message:
            message = summarize_dataset_dump(message)
        message = strip_japanese(message)
        record.msg, record.args = message, None
        return True


def _emit_extra(record, text):
    extra = logging.makeLogRecord(record.__dict__)
    extra.msg, extra.args, extra.levelno, extra.levelname = (
        text,
        None,
        logging.INFO,
        "INFO",
    )
    for handler in logging.getLogger().handlers:
        if isinstance(handler, CompactHandler):
            handler.emit(extra)


class CompactHandler(logging.StreamHandler):
    """`HH:MM:SS  message`, with the level shown only when it is not INFO.

    Writes through tqdm when a progress bar is on screen, so a log line does not
    break the bar.
    """

    def __init__(self, stream=None):
        super().__init__(stream or sys.stderr)
        self.color = _use_color(self.stream)

    def format(self, record):
        message = record.getMessage()
        if record.exc_info:
            message += "\n" + logging.Formatter().formatException(record.exc_info)
        stamp = time.strftime("%H:%M:%S", time.localtime(record.created))
        label, color = _LEVEL_STYLE.get(record.levelno, ("", ""))
        if label and self.color:
            label = f"\033[{color}m{label}\033[0m"
        if self.color:
            stamp = f"\033[2m{stamp}\033[0m"
        pad = " " * (len(time.strftime("%H:%M:%S")) + 2)
        return f"{stamp}  {label}" + message.replace("\n", "\n" + pad)

    def emit(self, record):
        try:
            text = self.format(record)
            tqdm_cls = sys.modules.get("tqdm") and sys.modules["tqdm"].tqdm
            if tqdm_cls is not None and getattr(tqdm_cls, "_instances", None):
                tqdm_cls.write(text, file=self.stream)
            else:
                self.stream.write(text + "\n")
                self.flush()
        except Exception:
            self.handleError(record)


class _DropUnauthenticatedWarning(logging.Filter):
    def filter(self, record):
        return "unauthenticated requests to the HF Hub" not in str(record.msg)


def quiet_third_party_loggers():
    for name in ("httpx", "httpcore", "urllib3", "filelock", "PIL"):
        logging.getLogger(name).setLevel(logging.WARNING)
    # huggingface_hub has its own console handler, so a root handler filter is not enough.
    hub = logging.getLogger("huggingface_hub.utils._http")
    if not any(isinstance(f, _DropUnauthenticatedWarning) for f in hub.filters):
        hub.addFilter(_DropUnauthenticatedWarning())
    warnings.filterwarnings(
        "ignore", message=".*unauthenticated requests to the HF Hub.*"
    )


def install_compact_console():
    """Replace the root logger's console handler (not a log file) with CompactHandler."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler, (logging.FileHandler, CompactHandler)):
            continue
        if (
            isinstance(handler, logging.StreamHandler)
            or type(handler).__name__ == "RichHandler"
        ):
            compact = CompactHandler()
            compact.setLevel(handler.level)
            for f in handler.filters:
                compact.addFilter(f)
            compact.addFilter(CompactFilter())
            root.removeHandler(handler)
            root.addHandler(compact)
    quiet_third_party_loggers()


_original_print = builtins.print


def _print(*args, **kwargs):
    if logging.getLogger().getEffectiveLevel() > logging.DEBUG:
        args = tuple(strip_japanese(a) if isinstance(a, str) else a for a in args)
    _original_print(*args, **kwargs)


def patch_utils(module):
    """Hook for `library.utils`: wrap setup_logging, strip Japanese from print()."""
    original = module.setup_logging

    def setup_logging(*args, **kwargs):
        result = original(*args, **kwargs)
        install_compact_console()
        if "library.sampling" in sys.modules:
            from .samples import ensure_collector

            ensure_collector()
        return result

    setup_logging.__wrapped__ = original
    module.setup_logging = setup_logging
    builtins.print = _print
    quiet_third_party_loggers()

"""Live status of a training run, read from the trainer's console output.

`CommandExecutor` feeds every output frame (a line, or one tqdm redraw) to
`TrainingStatus.feed`; the GUI polls `render_html()` once a second and shows the
phase, the progress bar, step, loss, speed and time left.
"""

import html
import re
import threading
import time
from typing import Optional

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_TQDM = re.compile(
    r"^(?:(?P<desc>[^\[\]|]*?):\s*)?(?P<pct>\d+)%\|[^|]*\|\s*(?P<n>\d+)/(?P<total>\d+)\s*"
    r"\[(?P<elapsed>[\d:]+)<(?P<eta>[\d:?]+),\s*(?P<rate>[^,\]]+)(?:,\s*(?P<post>[^\]]*))?\]"
)
_EPOCH = re.compile(r"^epoch (\d+)/(\d+)\s*$")
_LOSS = re.compile(r"avr_loss=([\d.eE+-]+|nan|inf)")
_ERROR = re.compile(r"^[\w.]*(Error|Exception|Interrupt)\b:?")
# " / <Japanese translation>" at the end of a bilingual sd-scripts message
_JA_SUFFIX = re.compile(r"\s*/\s*[^/]*[\u3000-\u30ff\u3400-\u9fff\uff00-\uffef].*$")
_TIMESTAMP = re.compile(
    r"^(?:\d{4}-\d\d-\d\d )?\d\d:\d\d:\d\d(?:-\d+)?\s+(?:[A-Z]+\s+)?"
)

# Trainer messages that start a phase without a progress bar of their own.
_PHASES = [
    (
        re.compile(r"^(Loading settings|Using DreamBooth method|Using v\d tokenizer)"),
        "Preparing",
    ),
    (
        re.compile(
            r"(load(ing)? .*(checkpoint|model)|building U-Net|loading model)", re.I
        ),
        "Loading model",
    ),
    (re.compile(r"^Caching \d+ latents"), "Caching latents"),
    (
        re.compile(r"(cache|caching) text encoder outputs", re.I),
        "Caching text encoder outputs",
    ),
    (re.compile(r"^create LoRA network"), "Building network"),
    (re.compile(r"^running training"), "Training"),
    (re.compile(r"^(saving checkpoint|model saved)", re.I), "Saving"),
    (re.compile(r"^generating sample images"), "Generating samples"),
]


def _bar_phase(desc: str, current: str) -> str:
    desc = (desc or "").strip().lower()
    if desc.startswith("steps"):
        return "Training"
    if "latents" in desc:
        return "Caching latents"
    if "text encoder" in desc:
        return "Caching text encoder outputs"
    if desc:
        return desc[:1].upper() + desc[1:]
    return current


def _seconds(clock: str) -> Optional[int]:
    """tqdm's `H:MM:SS` / `MM:SS` to seconds; None for `?`."""
    if not clock or "?" in clock:
        return None
    total = 0
    for part in clock.split(":"):
        total = total * 60 + int(part)
    return total


def format_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "?"
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


class TrainingStatus:
    """Thread-safe: the tee thread writes, the GUI's timer reads."""

    def __init__(self):
        self._lock = threading.Lock()
        self.reset(running=False)
        self.state = "idle"

    def reset(self, running: bool = True):
        with self._lock:
            self.state = "running" if running else "idle"
            self.started = time.time() if running else None
            self.ended = None
            self.returncode = None
            self.phase = "Starting" if running else ""
            self.bar = (
                None  # dict(n, total, pct, eta, rate) of the current progress bar
            )
            self.epoch = None
            self.loss = None
            self.message = ""
            self.error = ""  # the last exception line (not accelerate's wrapper)

    def feed(self, frame: str, partial: bool = False):
        """One console frame: a log line or one tqdm redraw.

        A `partial` frame is still being written: only a whole progress bar counts.
        """
        text = _ANSI.sub("", frame).strip()
        if not text:
            return
        with self._lock:
            bar = _TQDM.search(text)
            if partial and not bar:
                return
            if bar:
                phase = _bar_phase(bar.group("desc"), self.phase)
                self.phase = phase
                self.bar = {
                    "n": int(bar.group("n")),
                    "total": int(bar.group("total")),
                    "eta": _seconds(bar.group("eta")),
                    "rate": bar.group("rate").strip(),
                }
                loss = _LOSS.search(bar.group("post") or "")
                if loss and phase == "Training":
                    self.loss = loss.group(1)
                return
            epoch = _EPOCH.match(text)
            if epoch:
                self.epoch = (int(epoch.group(1)), int(epoch.group(2)))
                return
            message = _TIMESTAMP.sub("", text)
            for pattern, phase in _PHASES:
                if pattern.search(message):
                    if phase == "Saving" and self.phase == "Training":
                        break  # a checkpoint between epochs: still training
                    if phase != self.phase:
                        self.bar = None
                    self.phase = phase
                    break
            if _ERROR.match(message) and "CalledProcessError" not in message:
                self.error = _JA_SUFFIX.sub("", message)[:300]
            if not message.startswith(("Traceback", "  File ")):
                self.message = message[:300]

    def finish(self, returncode: Optional[int], stopped: bool):
        with self._lock:
            if self.state != "running":
                return
            self.ended = time.time()
            self.returncode = returncode
            if stopped:
                self.state = "stopped"
            elif returncode == 0:
                self.state = "finished"
            else:
                self.state = "failed"

    def snapshot(self) -> dict:
        with self._lock:
            return dict(vars(self), bar=dict(self.bar) if self.bar else None)

    def render_html(self) -> str:
        s = self.snapshot()
        state = s["state"]
        esc = html.escape
        if state == "idle":
            return (
                '<div class="kohya-run-status idle" data-title="">'
                '<span class="kohya-run-dot"></span>'
                "<b>Idle</b> &middot; no training is running</div>"
            )
        elapsed = format_duration((s["ended"] or time.time()) - s["started"])
        if state != "running":
            label = {
                "finished": "Finished",
                "stopped": "Stopped",
                "failed": f"Failed (exit code {s['returncode']})",
            }[state]
            loss = f" &middot; last loss {esc(s['loss'])}" if s["loss"] else ""
            message = esc(s["error"] or s["message"]) if state == "failed" else ""
            return (
                f'<div class="kohya-run-status {state}" data-title="{esc(label)}">'
                f'<span class="kohya-run-dot"></span><b>{esc(label)}</b> after {elapsed}{loss}'
                f'<div class="kohya-run-msg">{message}</div></div>'
            )

        parts = [f"<b>{esc(s['phase'] or 'Running')}</b>"]
        bar = s["bar"]
        percent = None
        if s["epoch"] and s["phase"] == "Training":
            parts.append(f"epoch {s['epoch'][0]}/{s['epoch'][1]}")
        if bar and bar["total"]:
            percent = 100.0 * bar["n"] / bar["total"]
            unit = "step" if s["phase"] == "Training" else ""
            parts.append(f"{unit} {bar['n']}/{bar['total']} ({percent:.1f}%)".strip())
            if bar["rate"] and "?" not in bar["rate"]:
                parts.append(esc(bar["rate"]))
        if s["loss"] and s["phase"] == "Training":
            parts.append(f"loss {esc(s['loss'])}")
        parts.append(f"elapsed {elapsed}")
        if bar and bar["eta"] is not None and bar["n"] < bar["total"]:
            parts.append(f"left {format_duration(bar['eta'])}")
        title = f"{percent:.0f}% {s['phase']}" if percent is not None else s["phase"]
        width = f"{percent:.2f}" if percent is not None else "0"
        indeterminate = "" if percent is not None else " indeterminate"
        return (
            f'<div class="kohya-run-status running" data-title="{esc(title)}">'
            f'<span class="kohya-run-dot"></span>{" &middot; ".join(parts)}'
            f'<div class="kohya-run-bar{indeterminate}"><div style="width:{width}%"></div></div>'
            f'<div class="kohya-run-msg">{esc(s["message"])}</div></div>'
        )

"""The sample images of the running training, with their settings.

The trainer saves samples to `<output_dir>/sample/`; trainer_runtime's sampling
hook stores each one's settings in the PNG. Without them (hooks off) the
epoch, index and seed come from the file name.
"""

import html
import json
import os
import re
from typing import List, Optional

import gradio as gr

_FILENAME = re.compile(
    r"_(?:e(?P<epoch>\d{6})|(?P<step>\d{6}))_(?P<index>\d{2})_\d{14}(?:_(?P<seed>\d+))?\.png$"
)
MAX_SHOWN = 48


def sample_info(path: str) -> dict:
    """The settings stored in the PNG by trainer_runtime's sampling hook, or
    (hooks off) the epoch, index and seed from the file name."""
    info = {}
    try:
        from PIL import Image

        with Image.open(path) as image:
            info = json.loads(image.text.get("kohya_sample", "{}"))
    except (OSError, ValueError, AttributeError):
        info = {}
    if not info:
        match = _FILENAME.search(os.path.basename(path))
        if match:
            info = {k: int(v) for k, v in match.groupdict().items() if v is not None}
    info["file"] = path
    return info


def sample_files(sample_dir: Optional[str], since: float = 0.0) -> List[str]:
    """Newest first: the PNGs in `sample_dir` written at or after `since`."""
    if not sample_dir or not os.path.isdir(sample_dir):
        return []
    found = []
    with os.scandir(sample_dir) as entries:
        for entry in entries:
            if not entry.name.lower().endswith(".png") or not entry.is_file():
                continue
            mtime = entry.stat().st_mtime
            if mtime >= since:
                found.append((mtime, entry.path))
    found.sort(reverse=True)
    return [path for _, path in found[:MAX_SHOWN]]


def list_samples(sample_dir: Optional[str], since: float = 0.0) -> List[dict]:
    """`sample_files` with each image's settings."""
    return [sample_info(path) for path in sample_files(sample_dir, since)]


def caption(info: dict) -> str:
    parts = []
    if "epoch" in info:
        parts.append(f"epoch {info['epoch']}")
    elif "step" in info:
        parts.append(f"step {info['step']}")
    if "index" in info:
        parts.append(f"#{info['index']}")
    if "width" in info and "height" in info:
        parts.append(f"{info['width']}x{info['height']}")
    if info.get("seed") not in (None, ""):
        parts.append(f"seed {info['seed']}")
    return " · ".join(parts) or os.path.basename(info["file"])


def details_html(info: Optional[dict]) -> str:
    if not info:
        return '<div class="kohya-sample-details empty">Click an image to see its settings.</div>'
    rows = [
        ("Prompt", info.get("prompt")),
        ("Negative prompt", info.get("negative_prompt")),
        ("Size", f"{info['width']} x {info['height']}" if "width" in info else None),
        ("Steps", info.get("steps")),
        ("CFG scale", info.get("cfg")),
        ("Guidance", info.get("guidance")),
        ("Flow shift", info.get("flow_shift")),
        ("Sampler", info.get("sampler")),
        ("Seed", info.get("seed")),
        ("Epoch", info.get("epoch")),
        ("Step", info.get("step")),
        ("Prompt number", info.get("index")),
        ("Saved", info.get("time")),
        ("File", info.get("file")),
    ]
    body = "".join(
        f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>"
        for k, v in rows
        if v not in (None, "", "None")
    )
    return f'<table class="kohya-sample-details">{body}</table>'


def gallery_items(samples: List[dict]):
    """(image, caption) pairs and the samples they show. The images are loaded
    here because an output folder is usually outside Gradio's allowed paths."""
    from PIL import Image

    items, shown = [], []
    for info in samples:
        try:
            with Image.open(info["file"]) as image:
                items.append((image.copy(), caption(info)))
            shown.append(info)
        except OSError:
            continue  # still being written
    return items, shown


class SampleViewer:
    """Gallery of the run's samples plus the settings of the clicked one.

    Build it where it should appear and hand it to `CommandExecutor(samples=...)`.
    The page-wide poll (install_status_poll) sets `signature` when the sample
    folder changes; that change loads the gallery.
    """

    def __init__(self):
        self.state = gr.State([])  # the samples shown in this browser tab
        self.signature = gr.Textbox(visible=False)
        self._folder = (None, 0.0)  # the run's sample folder and start time
        with gr.Accordion(
            "Sample images", open=True, visible=False, elem_classes=["kohya-samples"]
        ) as self.box:
            self.gallery = gr.Gallery(
                label="Newest first",
                columns=6,
                height="auto",
                object_fit="contain",
                allow_preview=True,
                show_label=True,
            )
            self.details = gr.HTML(details_html(None))
        self.gallery.select(self.select, inputs=[self.state], outputs=[self.details])
        self.signature.change(
            self.load,
            inputs=[self.signature],
            outputs=[self.state, self.box, self.gallery],
            show_progress="hidden",
        )

    def current_signature(self, sample_dir, started) -> str:
        """Changes whenever a sample is added (or a new run starts)."""
        self._folder = (sample_dir, started or 0.0)
        if not started:
            return ""
        files = sample_files(sample_dir, started - 5)
        return f"{started}:{len(files)}:{files[0] if files else ''}"

    def load(self, _signature):
        sample_dir, started = self._folder
        samples = list_samples(sample_dir, started - 5) if started else []
        items, shown = gallery_items(samples)
        return shown, gr.Accordion(visible=bool(shown)), gr.Gallery(value=items)

    @staticmethod
    def select(shown, evt: gr.SelectData):
        index = evt.index
        if isinstance(index, (list, tuple)):
            index = index[0]
        if index is None or not shown or index >= len(shown):
            return details_html(None)
        return details_html(shown[index])

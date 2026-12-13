"""Sample images: the trainer hook's sidecar and the GUI gallery that reads it."""

import json
import logging
import os
import sys
import time

from PIL import Image, PngImagePlugin

from kohya_gui import appearance, sample_gallery

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "trainer_runtime")
)
from kohya_runtime import samples  # noqa: E402


def _png(path, size=(64, 32)):
    Image.new("RGB", size, "red").save(path)
    return str(path)


def test_trainer_hook_stores_the_settings_in_the_png(tmp_path):
    collector = samples.SampleSettingsCollector()
    for line in (
        "prompt: a red cube",
        "negative_prompt: blurry",
        "height: 64",
        "width: 64",
        "sample_steps: 6",
        "scale: 7.5",
        "sample_sampler: euler_a",
    ):
        collector.emit(logging.makeLogRecord({"msg": line}))
    path = _png(tmp_path / "out_e000003_01_20261213104503.png")
    samples.record_sample(path)

    assert not list(tmp_path.glob("*.json"))  # nothing next to the image
    info = sample_gallery.sample_info(path)
    assert info["prompt"] == "a red cube" and info["negative_prompt"] == "blurry"
    assert (info["width"], info["height"]) == (64, 32)  # the real image size
    assert info["steps"] == 6 and info["cfg"] == 7.5 and info["sampler"] == "euler_a"
    assert info["epoch"] == 3 and info["index"] == 1 and info["seed"] == "random"
    with Image.open(path) as image:
        text = image.text["parameters"]
    assert text.startswith("a red cube\nNegative prompt: blurry\nSteps: 6")
    assert "Size: 64x32" in text
    assert samples._pending == {}  # the next sample starts clean


def test_gallery_lists_newest_first_and_falls_back_to_the_file_name(tmp_path):
    old = _png(tmp_path / "x_e000001_00_20261213100000_7.png")
    os.utime(old, (time.time() - 100, time.time() - 100))
    new = str(tmp_path / "x_000200_02_20261213100100.png")
    meta = PngImagePlugin.PngInfo()
    meta.add_text(
        "kohya_sample",
        json.dumps({"prompt": "<b>cat</b>", "width": 64, "height": 32, "step": 200}),
    )
    Image.new("RGB", (64, 32)).save(new, pnginfo=meta)
    found = sample_gallery.list_samples(str(tmp_path))
    assert [os.path.basename(s["file"]) for s in found] == [
        os.path.basename(new),
        os.path.basename(old),
    ]
    assert found[1] == {"epoch": 1, "index": 0, "seed": 7, "file": old}
    assert sample_gallery.caption(found[1]) == "epoch 1 · #0 · seed 7"
    assert sample_gallery.caption(found[0]) == "step 200 · 64x32"
    page = sample_gallery.details_html(found[0])
    assert "&lt;b&gt;cat&lt;/b&gt;" in page and "64 x 32" in page
    assert (
        sample_gallery.list_samples(str(tmp_path), since=time.time() - 50) == found[:1]
    )
    items, shown = sample_gallery.gallery_items(found)
    assert len(items) == 2 and shown == found


def test_appearance_palettes_and_head():
    palettes = appearance.palettes()
    assert set(palettes) == set(appearance.ACCENTS)
    assert all(len(p) == 11 for p in palettes.values())
    assert palettes["Orange"]["500"] == "#f97316"

    class Config:
        def get(self, key, default=None):
            return {"settings.accent": "Blue"}.get(key, default)

    head = appearance.head_html(Config())
    assert '"accent": "Blue"' in head and '"corners": "Square"' in head
    assert "kohyaSetAppearance" in head


def test_schedule_type_sets_the_scheduler_sigmas():
    from diffusers import DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler

    def get_my_scheduler(sample_sampler, v_parameterization):
        cls = {"dpmsolver++": DPMSolverMultistepScheduler}.get(
            sample_sampler, EulerAncestralDiscreteScheduler
        )
        return cls()

    wrapped = samples.with_schedule(get_my_scheduler)
    karras = wrapped(sample_sampler="dpmsolver++:karras", v_parameterization=False)
    assert karras.config.use_karras_sigmas
    plain = wrapped(sample_sampler="dpmsolver++", v_parameterization=False)
    assert not plain.config.use_karras_sigmas
    # Euler a has no such setting: it still works, with its own schedule
    assert isinstance(wrapped("euler_a:karras", False), EulerAncestralDiscreteScheduler)

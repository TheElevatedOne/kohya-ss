"""trainer_runtime/: compact trainer console and the VRAM-sized latent cache."""

import logging
import os
import sys
import types

import pytest
import torch

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_repo_root, "trainer_runtime"))

from kohya_runtime import console, latent_cache  # noqa: E402


@pytest.mark.parametrize(
    "text, expected",
    [
        ("running training / 学習開始", "running training"),
        ("num epochs / epoch数: 10", "num epochs: 10"),
        (
            "gradient accumulation steps / 勾配を合計するステップ数 = 1",
            "gradient accumulation steps = 1",
        ),
        (
            "ignore directory without repeats / 繰り返し回数のないディレクトリを無視します: sample",
            "ignore directory without repeats: sample",
        ),
        ("path a / b stays", "path a / b stays"),
    ],
)
def test_strip_japanese(text, expected):
    assert console.strip_japanese(text) == expected


def _run_filter(messages):
    out = []

    class Collect(logging.Handler):
        def emit(self, record):
            out.append(record.getMessage())

    handler = console.CompactHandler()
    handler.emit = lambda record: out.append(record.getMessage())
    logger = logging.getLogger("test_trainer_runtime")
    logger.propagate = False
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    root = logging.getLogger()
    root.addHandler(handler)
    old_level = root.level
    root.setLevel(logging.INFO)
    handler.addFilter(console.CompactFilter())
    try:
        for message in messages:
            logger.info(message)
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)
    return out


def test_bucket_lines_collapse_into_one_summary():
    out = _run_filter(
        [
            "make buckets",
            "number of images (including repeats) / 各bucketの画像枚数（繰り返し回数を含む）",
            "bucket 0: resolution (64, 64), count: 10",
            "bucket 1: resolution (128, 128), count: 30",
            "mean ar error (without repeats): 0.25",
            "preparing accelerator",
        ]
    )
    assert out[0].startswith(
        "2 buckets for 40 images (64x64 .. 128x128); most used: 128x128 (30)"
    )
    assert out[0].endswith("mean aspect ratio error 0.250")
    assert out[1:] == ["preparing accelerator"]


def test_dataset_dump_keeps_only_set_values():
    dump = (
        "[Dataset 0]\n  batch_size: 8\n  resolution: (512, 512)\n  color_aug: False\n\n"
        '  [Subset 0 of Dataset 0]\n    image_dir: "/data/1_x"\n    image_count: 3\n'
        "    num_repeats: 1\n    keep_tokens: 0\n    caption_extension: .txt\n"
    )
    (out,) = _run_filter([dump])
    assert out.splitlines() == [
        "Dataset 0: batch_size=8, resolution=(512, 512)",
        '  Subset 0 of Dataset 0: image_dir="/data/1_x", image_count=3, num_repeats=1, caption_extension=.txt',
    ]


def test_noise_is_dropped():
    assert (
        _run_filter(
            [
                "HTTP Request: HEAD https://huggingface.co/x",
                "epoch is incremented. current_epoch: 0, epoch: 1",
            ]
        )
        == []
    )


class FakeMemory:
    """`free` bytes usable after the sizer's safety margin; a batch needs `per_px` bytes
    per pixel and fails above `free`. `peak_scale` < 1 makes the measured peak too low.
    """

    total = 8 * 1024**3

    def __init__(self, free=1024**3, per_px=100, peak_scale=1.0):
        self.free, self.per_px, self.peak_scale, self.used = free, per_px, peak_scale, 0
        self.ooms = 0

    def available(self):
        return self.free + max(512 * 1024**2, 0.08 * self.total), self.total

    def start(self):
        self.used = 0
        return 0

    def peak(self):
        return int(self.used * self.peak_scale)

    def run(self, images, pixels):
        need = images * pixels * self.per_px
        if need > self.free:
            self.ooms += 1
            raise torch.OutOfMemoryError("CUDA out of memory")
        self.used = need


def test_batch_sizer_probes_then_fills_free_vram():
    memory = FakeMemory()
    sizer = latent_cache.BatchSizer(memory, fixed=None, cap=64)
    pixels = 256 * 256
    assert sizer.size(pixels) == 1
    memory.run(1, pixels)
    sizer.measure(0, 1, pixels)
    size = sizer.size(pixels)
    assert 1 < size <= 64
    memory.run(size, pixels)  # fits


def test_batch_sizer_fixed_and_cap():
    assert latent_cache.BatchSizer(FakeMemory(), fixed=4, cap=64).size(10) == 4
    sizer = latent_cache.BatchSizer(FakeMemory(free=10**12), fixed=None, cap=8)
    sizer.measure(0, 1, 100)  # FakeMemory.peak() is 0: no measure
    sizer.cost, sizer.cost_px = 1.0, 100
    assert sizer.size(100) == 8


def _dataset(n_per_reso, resos, tmp_path):
    infos = {}
    for reso in resos:
        for i in range(n_per_reso):
            key = f"{reso[0]}x{reso[1]}_{i}"
            info = types.SimpleNamespace(
                image_key=key,
                absolute_path=str(tmp_path / f"{key}.png"),
                bucket_reso=reso,
                image_size=reso,
                latents_npz=None,
                image=None,
            )
            infos[key] = info
    subset = types.SimpleNamespace(flip_aug=False, alpha_mask=False, random_crop=False)
    return types.SimpleNamespace(
        image_data=infos, image_to_subset={k: subset for k in infos}
    )


class FakeStrategy:
    def __init__(self, memory, loader, cache_to_disk=True, batch_size=1):
        self.memory, self.loader = memory, loader
        self.cache_to_disk, self.batch_size = cache_to_disk, batch_size
        self.batches, self.saved = [], []

    def get_latents_npz_path(self, path, size):
        return path + ".npz"

    def is_disk_cached_latents_expected(self, reso, npz, flip, alpha):
        return npz.endswith("_0.png.npz")  # the first image of each bucket is cached

    def cache_batch_latents(self, model, infos, flip, alpha, random_crop):
        images, *_ = self.loader(infos, alpha, random_crop)
        assert images.shape[0] == len(infos)
        if self.memory is not None:
            self.memory.run(
                len(infos), infos[0].bucket_reso[0] * infos[0].bucket_reso[1]
            )
        self.batches.append(len(infos))
        for info in infos:
            self.save_latents_to_disk(info.latents_npz)

    def save_latents_to_disk(self, npz_path, *args):
        self.saved.append(npz_path)


def _patch_sd_scripts(monkeypatch, strategy, prepared_loader):
    accelerator_setup = types.SimpleNamespace(HIGH_VRAM=False)
    caching = types.SimpleNamespace(load_images_and_masks_for_caching=prepared_loader)
    library = types.ModuleType("library")
    modules = {
        "library": library,
        "library.accelerator_setup": accelerator_setup,
        "library.caching": caching,
        "library.device_utils": types.SimpleNamespace(
            clean_memory_on_device=lambda d: None
        ),
        "library.strategy_base": types.SimpleNamespace(
            LatentsCachingStrategy=types.SimpleNamespace(get_strategy=lambda: strategy)
        ),
    }
    library.accelerator_setup = accelerator_setup
    library.caching = caching
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return accelerator_setup


def _loader_calls():
    calls = []

    def load(infos, alpha, random_crop):
        calls.append(len(infos))
        n = len(infos)
        h, w = infos[0].bucket_reso[1], infos[0].bucket_reso[0]
        return torch.zeros(n, 3, h, w), [None] * n, [(w, h)] * n, [(0, 0, w, h)] * n

    return load, calls


@pytest.mark.parametrize("oom", [False, True])
def test_cache_latents_batches_by_bucket_and_skips_cached(monkeypatch, tmp_path, oom):
    resos = [(64, 64), (64, 128), (128, 64)]
    dataset = _dataset(20, resos, tmp_path)
    raw_loader, loader_calls = _loader_calls()

    def prepared(infos, alpha, random_crop):
        return latent_cache.load_prepared(raw_loader, infos, alpha, random_crop)

    prepared.__wrapped__ = raw_loader
    # OOM case: the measured peak is a third of the real use, so the planned batches fail
    memory = FakeMemory(free=12 * 64 * 128 * 100, peak_scale=1 / 3 if oom else 1.0)
    strategy = FakeStrategy(memory, prepared)
    accelerator_setup = _patch_sd_scripts(monkeypatch, strategy, prepared)
    monkeypatch.setattr(
        latent_cache.DeviceMemory, "for_device", classmethod(lambda cls, d: memory)
    )
    accelerator = types.SimpleNamespace(num_processes=1, process_index=0, device="cuda")

    latent_cache.cache_latents(dataset, model=None, accelerator=accelerator)

    expected = sorted(
        i.latents_npz
        for i in dataset.image_data.values()
        if not i.latents_npz.endswith("_0.png.npz")
    )
    assert sorted(strategy.saved) == expected  # every uncached image, once
    assert set(loader_calls) == {
        1
    }  # images were all prepared one by one on the loaders
    assert strategy.batches[0] == 1 and max(strategy.batches) > 1
    assert memory.ooms > 0 if oom else memory.ooms == 0  # an OOM retries in halves
    assert accelerator_setup.HIGH_VRAM is False  # restored
    assert "save_latents_to_disk" not in vars(strategy)  # async writer removed
    assert latent_cache._prepared == {}


def test_multi_process_split(monkeypatch, tmp_path):
    raw_loader, _ = _loader_calls()

    def prepared(infos, alpha, random_crop):
        return latent_cache.load_prepared(raw_loader, infos, alpha, random_crop)

    prepared.__wrapped__ = raw_loader
    strategy = FakeStrategy(None, prepared, batch_size=4)
    _patch_sd_scripts(monkeypatch, strategy, prepared)
    monkeypatch.setattr(
        latent_cache.DeviceMemory, "for_device", classmethod(lambda cls, d: None)
    )
    seen = []
    for index in range(2):
        strategy.saved = []
        dataset = _dataset(10, [(64, 64)], tmp_path)  # each process has its own copy
        accelerator = types.SimpleNamespace(
            num_processes=2, process_index=index, device="cpu"
        )
        latent_cache.cache_latents(dataset, model=None, accelerator=accelerator)
        seen.append(set(strategy.saved))
        assert max(strategy.batches) <= 4  # no VRAM figures: the vae_batch_size
    assert not seen[0] & seen[1]
    assert len(seen[0] | seen[1]) == 9


def test_sitecustomize_patches_sd_scripts_on_import():
    """A child started with setup_environment() gets the patches; sd-scripts is untouched."""
    import subprocess

    from kohya_gui import common_gui

    code = (
        "import library.dataset as d, library.caching as c, library.utils as u;"
        "import library.sampling as s;"
        "print(hasattr(d.BaseDataset.new_cache_latents, '__wrapped__'),"
        " hasattr(c.load_images_and_masks_for_caching, '__wrapped__'),"
        " hasattr(u.setup_logging, '__wrapped__'),"
        " hasattr(s.notify_sample_saved, '__wrapped__'))"
    )
    env = common_gui.setup_environment()
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        cwd=_repo_root,
    )
    assert out.stdout.split() == ["True"] * 4, out.stderr[-2000:]
    env["KOHYA_RUNTIME_HOOKS"] = "0"
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        cwd=_repo_root,
    )
    assert out.stdout.split() == ["False"] * 4, out.stderr[-2000:]

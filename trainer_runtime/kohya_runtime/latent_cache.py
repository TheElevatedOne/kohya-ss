"""Faster latent caching for the sd-scripts trainers.

Replaces `BaseDataset.new_cache_latents` with a pipeline that keeps the GPU busy:

- Disk-cache validity checks run on a thread pool (one npz open per image).
- Images are decoded, resized and normalized ahead of the GPU by a thread pool,
  with a bounded prefetch window.
- The VAE batch size is picked per bucket from free VRAM and the memory the
  previous batches really used, and halves itself on an out-of-memory error.
- npz files are written by background threads.

What gets cached, and where, is unchanged: each batch still goes through the
strategy's own `cache_batch_latents`.

Environment:
- KOHYA_LATENT_CACHE=original  use sd-scripts' own code.
- KOHYA_LATENT_BATCH=<n>       fixed VAE batch size (still halves on OOM).
- KOHYA_LATENT_MAX_BATCH=<n>   upper limit of the automatic batch size (64).
- KOHYA_LATENT_WORKERS=<n>     image loader threads (CPU count, at most 16).
- A `vae_batch_size` above 1 is used as the upper limit.
"""

import logging
import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch

logger = logging.getLogger(__name__)

_GIB = 1024**3
_PREFETCH_PIXELS = (
    96 * 1024 * 1024
)  # decoded images waiting for the GPU (~1.1 GiB float32)
_MAX_PENDING_WRITES = 512

# id(ImageInfo) -> output of load_images_and_masks_for_caching([info]); filled by the loaders
_prepared = {}
_prepared_lock = threading.Lock()


def _env_int(name, default):
    try:
        return int(os.environ.get(name, ""))
    except ValueError:
        return default


def _is_oom(error):
    if isinstance(error, getattr(torch, "OutOfMemoryError", ())):
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


class DeviceMemory:
    """VRAM queries for CUDA/ROCm and XPU; None from `for_device` elsewhere."""

    def __init__(self, device, api):
        self.device = device
        self.api = api

    @classmethod
    def for_device(cls, device):
        device = torch.device(device)
        api = {
            "cuda": getattr(torch, "cuda", None),
            "xpu": getattr(torch, "xpu", None),
        }.get(device.type)
        if api is None or not api.is_available() or not hasattr(api, "mem_get_info"):
            return None
        try:
            api.mem_get_info(device)
        except Exception:
            return None
        return cls(device, api)

    def available(self):
        """Free bytes, counting memory torch holds in its cache but does not use."""
        free, total = self.api.mem_get_info(self.device)
        cached = self.api.memory_reserved(self.device) - self.api.memory_allocated(
            self.device
        )
        return free + max(cached, 0), total

    def start(self):
        self.api.reset_peak_memory_stats(self.device)
        return self.api.memory_allocated(self.device)

    def peak(self):
        return self.api.max_memory_allocated(self.device)


class BatchSizer:
    """Picks how many images of a resolution fit into the free VRAM."""

    def __init__(self, memory, fixed, cap):
        self.memory = memory
        self.fixed = fixed  # a fixed batch size, or None for automatic
        self.cap = cap
        self.cost = None  # bytes per pixel of one image, last measured
        self.cost_px = None  # image size (pixels) the cost was measured at
        self.budget = None

    def size(self, pixels):
        if self.fixed is not None:
            return self.fixed
        if self.memory is None:
            return 1
        if self.cost is None:
            return 1  # probe batch: measures the cost
        cost = self.cost
        if pixels > self.cost_px:
            # VAE attention grows faster than the pixel count: stay on the safe side
            cost *= (pixels / self.cost_px) ** 0.5
        free, total = self.memory.available()
        budget = free - max(512 * 1024**2, 0.08 * total)
        self.budget = budget
        return int(max(1, min(self.cap, budget // (cost * pixels))))

    def measure(self, base, images, pixels):
        if self.memory is None or self.fixed is not None:
            return
        used = self.memory.peak() - base
        if used > 0:
            self.cost = used / (images * pixels)
            self.cost_px = pixels

    def failed(self, images, pixels):
        """An OOM at `images`: make the next estimate for this size at most half of it."""
        free, total = self.memory.available() if self.memory else (0, 0)
        budget = max(free - max(512 * 1024**2, 0.08 * total), 1)
        self.cost = max(self.cost or 0, budget / max(images // 2, 1) / pixels)
        self.cost_px = pixels


def load_prepared(original, image_infos, use_alpha_mask, random_crop):
    """`caching.load_images_and_masks_for_caching`, using what the loaders prepared."""
    with _prepared_lock:
        parts = [_prepared.get(id(info)) for info in image_infos]
    if any(p is None for p in parts):
        return original(image_infos, use_alpha_mask, random_crop)
    images = torch.cat([p[0] for p in parts], dim=0)
    return (
        images,
        [p[1][0] for p in parts],
        [p[2][0] for p in parts],
        [p[3][0] for p in parts],
    )


def patch_caching(module):
    """Hook for `library.caching`."""
    original = module.load_images_and_masks_for_caching

    def load_images_and_masks_for_caching(image_infos, use_alpha_mask, random_crop):
        return load_prepared(original, image_infos, use_alpha_mask, random_crop)

    load_images_and_masks_for_caching.__wrapped__ = original
    module.load_images_and_masks_for_caching = load_images_and_masks_for_caching


def patch_dataset(module):
    """Hook for `library.dataset`."""
    original = module.BaseDataset.new_cache_latents

    def new_cache_latents(self, model, accelerator):
        if os.environ.get("KOHYA_LATENT_CACHE", "").lower() == "original":
            return original(self, model, accelerator)
        return cache_latents(self, model, accelerator)

    new_cache_latents.__wrapped__ = original
    module.BaseDataset.new_cache_latents = new_cache_latents


def _select_work(dataset, strategy, accelerator, workers):
    """Images this process must encode, in (resolution, conditions) groups."""
    num_processes, process_index = accelerator.num_processes, accelerator.process_index
    infos = sorted(
        dataset.image_data.values(), key=lambda i: i.bucket_reso[0] * i.bucket_reso[1]
    )
    candidates = []
    for index, info in enumerate(infos):
        if info.latents_npz is not None:  # fine tuning dataset
            continue
        subset = dataset.image_to_subset[info.image_key]
        if strategy.cache_to_disk:
            info.latents_npz = strategy.get_latents_npz_path(
                info.absolute_path, info.image_size
            )
            if index % num_processes != process_index:
                continue
        candidates.append((info, subset))

    if strategy.cache_to_disk and candidates:

        def cached(candidate):
            info, subset = candidate
            return strategy.is_disk_cached_latents_expected(
                info.bucket_reso, info.latents_npz, subset.flip_aug, subset.alpha_mask
            )

        with ThreadPoolExecutor(workers) as pool:
            flags = list(pool.map(cached, candidates, chunksize=64))
        todo = [c for c, ok in zip(candidates, flags) if not ok]
    else:
        todo = candidates

    groups = {}
    for info, subset in todo:
        key = (
            tuple(info.bucket_reso),
            subset.flip_aug,
            subset.alpha_mask,
            subset.random_crop,
        )
        groups.setdefault(key, []).append(info)
    ordered = sorted(
        groups.items(), key=lambda kv: (kv[0][0][0] * kv[0][0][1], kv[0][0])
    )
    return ordered, len(candidates) - len(todo)


class _Prefetcher:
    """Decodes images on a thread pool, a bounded number of pixels ahead."""

    def __init__(self, items, loader, workers):
        self.items = items  # [(info, alpha_mask, random_crop)]
        self.loader = loader
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="latent-loader")
        self.futures = {}
        self.next = 0
        self.inflight_pixels = 0

    def _prepare(self, info, alpha_mask, random_crop):
        result = self.loader([info], alpha_mask, random_crop)
        with _prepared_lock:
            _prepared[id(info)] = result
        info.image = None

    def fill(self, needed_end):
        while self.next < len(self.items) and (
            self.next < needed_end or self.inflight_pixels < _PREFETCH_PIXELS
        ):
            info, alpha_mask, random_crop = self.items[self.next]
            self.futures[self.next] = self.pool.submit(
                self._prepare, info, alpha_mask, random_crop
            )
            self.inflight_pixels += info.bucket_reso[0] * info.bucket_reso[1]
            self.next += 1

    def wait(self, index):
        self.futures.pop(index).result()

    def release(self, info):
        with _prepared_lock:
            _prepared.pop(id(info), None)
        self.inflight_pixels -= info.bucket_reso[0] * info.bucket_reso[1]

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        with _prepared_lock:
            _prepared.clear()


class _AsyncWriter:
    """Runs the strategy's `save_latents_to_disk` on background threads."""

    def __init__(self, strategy, workers):
        self.strategy = strategy
        self.save = strategy.save_latents_to_disk
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="latent-writer")
        self.pending = deque()
        strategy.save_latents_to_disk = self.submit

    def submit(self, *args, **kwargs):
        self.pending.append(self.pool.submit(self.save, *args, **kwargs))
        while len(self.pending) > _MAX_PENDING_WRITES:
            self.pending.popleft().result()

    def close(self):
        try:
            while self.pending:
                self.pending.popleft().result()
        finally:
            self.pool.shutdown(wait=True)
            del self.strategy.save_latents_to_disk  # back to the class method


def cache_latents(dataset, model, accelerator):
    from library import accelerator_setup, caching
    from library.device_utils import clean_memory_on_device
    from library.strategy_base import LatentsCachingStrategy
    from tqdm import tqdm

    strategy = LatentsCachingStrategy.get_strategy()
    cpus = os.cpu_count() or 1
    workers = _env_int(
        "KOHYA_LATENT_WORKERS", min(16, max(1, cpus // accelerator.num_processes))
    )

    groups, already_cached = _select_work(
        dataset, strategy, accelerator, max(4, workers)
    )
    total = sum(len(infos) for _, infos in groups)
    if total == 0:
        logger.info(f"Latents: all {already_cached} images already cached")
        return

    memory = DeviceMemory.for_device(accelerator.device)
    fixed = _env_int("KOHYA_LATENT_BATCH", 0) or None
    cap = _env_int("KOHYA_LATENT_MAX_BATCH", 64)
    if fixed is None and strategy.batch_size > 1:
        cap = strategy.batch_size
    if fixed is None and memory is None:
        fixed = max(1, strategy.batch_size)  # no VRAM figures on this device
    sizer = BatchSizer(memory, fixed, cap)

    if memory is not None:
        free, total_vram = memory.available()
        vram = f", {free / _GIB:.1f} of {total_vram / _GIB:.1f} GiB VRAM free"
    else:
        vram = ""
    mode = f"batch {fixed}" if fixed is not None else f"auto batch (max {cap})"
    skipped = f", {already_cached} already cached" if already_cached else ""
    logger.info(
        f"Caching {total} latents in {len(groups)} buckets{skipped}: {mode}, {workers} loader threads{vram}"
    )

    items = [
        (info, key[2], key[3]) for key, infos in groups for info in infos
    ]  # (info, alpha_mask, random_crop)
    loader = getattr(caching.load_images_and_masks_for_caching, "__wrapped__", None)
    loader = loader or caching.load_images_and_masks_for_caching
    prefetcher = _Prefetcher(items, loader, workers)
    writer = _AsyncWriter(strategy, 4) if strategy.cache_to_disk else None

    high_vram = accelerator_setup.HIGH_VRAM
    accelerator_setup.HIGH_VRAM = (
        True  # the strategy would empty the cache after every batch
    )
    progress = tqdm(
        total=total,
        desc="caching latents",
        unit="img",
        smoothing=0.05,
        dynamic_ncols=True,
    )

    def encode(infos, key):
        reso, flip_aug, alpha_mask, random_crop = key
        pixels = reso[0] * reso[1]
        base = memory.start() if memory is not None else 0
        try:
            strategy.cache_batch_latents(
                model, infos, flip_aug, alpha_mask, random_crop
            )
        except Exception as error:
            if not _is_oom(error) or len(infos) == 1:
                raise
            clean_memory_on_device(accelerator.device)
            sizer.failed(len(infos), pixels)
            half = len(infos) // 2
            logger.debug(
                f"out of memory at {len(infos)} x {reso[0]}x{reso[1]}, retrying in halves"
            )
            encode(infos[:half], key)
            encode(infos[half:], key)
            return
        sizer.measure(base, len(infos), pixels)

    position = 0
    try:
        for key, infos in groups:
            reso = key[0]
            clean_memory_on_device(accelerator.device)
            start = 0
            while start < len(infos):
                size = sizer.size(reso[0] * reso[1])
                batch = infos[start : start + size]
                prefetcher.fill(position + len(batch))
                for index in range(position, position + len(batch)):
                    prefetcher.wait(index)
                encode(batch, key)
                for info in batch:
                    prefetcher.release(info)
                    info.image = None
                start += len(batch)
                position += len(batch)
                progress.set_postfix_str(
                    f"{reso[0]}x{reso[1]} x{len(batch)}", refresh=False
                )
                progress.update(len(batch))
    finally:
        progress.close()
        prefetcher.close()
        accelerator_setup.HIGH_VRAM = high_vram
        if writer is not None:
            writer.close()
        clean_memory_on_device(accelerator.device)

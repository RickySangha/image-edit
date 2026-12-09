"""Common engine lifecycle: load lazily, run one edit, report progress, cancel, free memory."""

from __future__ import annotations

import gc
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
from PIL import Image

from qwen_edit.profiles import Profile


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class LoraSpec:
    path: str  # local .safetensors path or "org/repo:file.safetensors"
    scale: float = 1.0


@dataclass
class EditRequest:
    prompt: str
    images: list[str]  # paths; first one sets the output aspect ratio
    seed: int = 42
    steps: int | None = None  # None -> engine default
    width: int | None = None
    height: int | None = None
    long_edge: int | None = None  # used when width/height are None
    guidance: float | None = None  # None -> engine default
    negative_prompt: str | None = None
    loras: tuple[LoraSpec, ...] = ()


@dataclass
class EditResult:
    image: Image.Image
    seed: int
    timings: dict[str, float] = field(default_factory=dict)  # load_s, encode_s, steps_s (list mean), total_s
    peak_gb: float = 0.0


ProgressFn = Callable[[int, int, str], None]  # (step, total, message)


class _ProgressCallback:
    """mflux callback: step timing, progress reporting and cooperative cancel."""

    def __init__(self, total: int, on_progress: ProgressFn | None, cancel: threading.Event):
        self.total = total
        self.on_progress = on_progress
        self.cancel = cancel
        self.loop_start: float | None = None
        self.step_times: list[float] = []
        self._last = 0.0

    def call_before_loop(self, **_kwargs) -> None:
        self.loop_start = self._last = time.perf_counter()
        if self.on_progress:
            self.on_progress(0, self.total, "Denoising")
        if self.cancel.is_set():
            raise Cancelled()

    def call_in_loop(self, t: int, **_kwargs) -> None:
        now = time.perf_counter()
        self.step_times.append(now - self._last)
        self._last = now
        if self.on_progress:
            self.on_progress(len(self.step_times), self.total, f"Step {len(self.step_times)}/{self.total}")
        if self.cancel.is_set():
            raise Cancelled()


def round16(x: float) -> int:
    return max(256, round(x / 16) * 16)


def fit_size(image_path: str, long_edge: int) -> tuple[int, int]:
    """Output size with the input's aspect ratio and the given long edge, multiples of 16."""
    w, h = Image.open(image_path).size
    scale = long_edge / max(w, h)
    return round16(w * scale), round16(h * scale)


class Engine:
    id: str = ""
    name: str = ""
    default_steps: int = 4
    default_guidance: float = 1.0
    max_images: int = 3

    def __init__(self, profile: Profile, models_dir: Path):
        self.profile = profile
        self.models_dir = Path(models_dir)
        self.model = None
        self._loaded_loras: tuple[LoraSpec, ...] | None = None
        self._cancel = threading.Event()
        self._lock = threading.Lock()

    # --- to implement -------------------------------------------------------------------------
    def checkpoint_dir(self) -> Path:
        raise NotImplementedError

    def _build_model(self, loras: tuple[LoraSpec, ...]):
        raise NotImplementedError

    def _generate(self, req: EditRequest, width: int, height: int, steps: int, guidance: float):
        raise NotImplementedError

    def lora_compatible(self, lora_keys: set[str]) -> bool:
        return True

    # --- lifecycle ----------------------------------------------------------------------------
    def is_built(self) -> bool:
        d = self.checkpoint_dir()
        return d.exists() and any(d.rglob("*.safetensors"))

    def unload(self) -> None:
        self.model = None
        self._loaded_loras = None
        gc.collect()
        mx.clear_cache()

    def cancel(self) -> None:
        self._cancel.set()

    def _ensure_loaded(self, loras: tuple[LoraSpec, ...]) -> float:
        if self.model is not None and self._loaded_loras == loras:
            return 0.0
        self.unload()
        t0 = time.perf_counter()
        self.model = self._build_model(loras)
        self._loaded_loras = loras
        return time.perf_counter() - t0

    def edit(self, req: EditRequest, on_progress: ProgressFn | None = None) -> EditResult:
        if not req.images:
            raise ValueError("Add at least one input image.")
        if len(req.images) > self.max_images:
            raise ValueError(f"{self.name} takes at most {self.max_images} images.")
        with self._lock:
            self._cancel.clear()
            mx.reset_peak_memory()
            t_start = time.perf_counter()
            if on_progress:
                on_progress(0, 1, "Loading model")
            load_s = self._ensure_loaded(req.loras)

            steps = req.steps or self.default_steps
            guidance = self.default_guidance if req.guidance is None else req.guidance
            if req.width and req.height:
                width, height = round16(req.width), round16(req.height)
            else:
                width, height = fit_size(req.images[0], req.long_edge or self.profile.fast_size)

            progress = _ProgressCallback(steps, on_progress, self._cancel)
            self.model.callbacks.register(progress)
            if self.profile.staged:
                from mflux.callbacks.instances.memory_saver import MemorySaver

                self.model.callbacks.register(
                    MemorySaver(model=self.model, keep_transformer=False, cache_limit_bytes=1000**3)
                )
            try:
                generated = self._generate(req, width, height, steps, guidance)
            finally:
                if self.profile.staged:
                    # Parts were freed mid-run; rebuild lazily next time (weights are mmapped, so cheap).
                    self.unload()
                else:
                    self.model.callbacks = type(self.model.callbacks)()
                    gc.collect()
                    mx.clear_cache()

            total = time.perf_counter() - t_start
            steps_s = progress.step_times
            encode_s = (progress.loop_start - t_start - load_s) if progress.loop_start else 0.0
            return EditResult(
                image=generated.image,
                seed=req.seed,
                timings={
                    "load_s": load_s,
                    "encode_s": encode_s,
                    "step_s": sum(steps_s) / len(steps_s) if steps_s else 0.0,
                    "denoise_s": sum(steps_s),
                    "total_s": total,
                },
                peak_gb=mx.get_peak_memory() / 1e9,
            )

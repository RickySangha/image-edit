"""The three engines: Qwen-Image-Edit-2511 + Lightning, Qwen-Image-2.1 Turbo, FLUX.2 Klein 9B-kv."""

from __future__ import annotations

from pathlib import Path

from mflux.models.common.config import ModelConfig

from qwen_edit.engines.base import EditRequest, Engine, LoraSpec

LIGHTNING_2511 = (
    "lightx2v/Qwen-Image-Edit-2511-Lightning:Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
)


RUNTIME_LIGHTNING_MARKER = "LIGHTNING_RUNTIME"


def _lora_args(loras: tuple[LoraSpec, ...]):
    if not loras:
        return None, None
    return [l.path for l in loras], [float(l.scale) for l in loras]


class Qwen2511Engine(Engine):
    id = "qwen2511"
    name = "Qwen-Image-Edit-2511 (Lightning, 4 steps)"
    family = "qwen-image"
    default_steps = 4
    default_guidance = 1.0  # Lightning: single pass

    def checkpoint_dir(self) -> Path:
        enc = f"te{self.profile.encoder_bits}" if self.profile.encoder_bits else "tebf16"
        return self.models_dir / f"qwen2511-lightning-q{self.profile.bits}-{enc}"

    def _build_model(self, loras):
        from qwen_edit.pipelines.qwen2511_fast import FastQwenImageEdit

        if self.is_built():
            paths, scales, bake = self._checkpoint_lora_args(loras)
            return FastQwenImageEdit(
                model_path=str(self.checkpoint_dir()),
                model_config=ModelConfig.qwen_image_edit_2511(),
                lora_paths=paths,
                lora_scales=scales,
                bake_lora=bake,
            )
        paths, scales = _lora_args(loras)
        # Not built yet: quantize on load from the original weights (slow, high peak). Build first.
        return FastQwenImageEdit(
            quantize=self.profile.bits,
            model_config=ModelConfig.qwen_image_edit_2511(),
            lora_paths=[LIGHTNING_2511] + (paths or []),
            lora_scales=[1.0] + (scales or []),
        )

    def _checkpoint_lora_args(self, loras):
        paths, scales = _lora_args(loras)
        if (self.checkpoint_dir() / RUNTIME_LIGHTNING_MARKER).exists():
            # Built from pre-quantized weights: Lightning applied at load, unbaked (exact, small cost).
            return [LIGHTNING_2511] + (paths or []), [1.0] + (scales or []), False
        return paths, scales, True

    def _generate(self, req: EditRequest, width, height, steps, guidance):
        return self.model.generate_image(
            seed=req.seed,
            prompt=req.prompt,
            image_paths=req.images,
            num_inference_steps=steps,
            width=width,
            height=height,
            guidance=guidance,
            negative_prompt=req.negative_prompt,
        )


class StockQwen2511Engine(Qwen2511Engine):
    """Stock mflux QwenImageEdit on the same checkpoint (two passes per step). Benchmark baseline only."""

    id = "qwen2511-stock"
    name = "Qwen-Image-Edit-2511 (stock mflux)"

    def _build_model(self, loras):
        from mflux.models.qwen.variants.edit.qwen_image_edit import QwenImageEdit

        paths, scales, bake = self._checkpoint_lora_args(loras)
        return QwenImageEdit(
            model_path=str(self.checkpoint_dir()),
            model_config=ModelConfig.qwen_image_edit_2511(),
            lora_paths=paths,
            lora_scales=scales,
            bake_lora=bake,
        )


class Qwen21TurboEngine(Engine):
    id = "qwen21"
    name = "Qwen-Image-2.1 Turbo (8 steps)"
    family = "qwen-image-2.1"
    default_steps = 8
    default_guidance = 1.0
    max_images = 3

    def checkpoint_dir(self) -> Path:
        suffix = "-small-te" if self.profile.small_text_encoder else ""
        return self.models_dir / f"qwen21-turbo-q{self.profile.bits}{suffix}"

    def _build_model(self, loras):
        from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit

        paths, scales = _lora_args(loras)
        built = self.is_built()
        return QwenImage21Edit(
            quantize=None if built else self.profile.bits,
            model_path=str(self.checkpoint_dir()) if built else None,
            model_config=ModelConfig.qwen_image_21_turbo(),
            lora_paths=paths,
            lora_scales=scales,
            small_text_encoder=self.profile.small_text_encoder,
        )

    def _generate(self, req: EditRequest, width, height, steps, guidance):
        return self.model.generate_image(
            seed=req.seed,
            prompt=req.prompt,
            image_paths=req.images,
            num_inference_steps=steps,
            width=width,
            height=height,
            guidance=guidance,
        )


class Klein9BEngine(Engine):
    id = "klein9b"
    name = "FLUX.2 Klein 9B-kv (4 steps, fastest)"
    family = "flux2-klein-9b"
    default_steps = 4
    default_guidance = 1.0
    max_images = 4

    def checkpoint_dir(self) -> Path:
        return self.models_dir / f"klein9b-kv-q{self.profile.bits}"

    def _build_model(self, loras):
        from mflux.models.flux2.variants import Flux2KleinEdit

        paths, scales = _lora_args(loras)
        built = self.is_built()
        return Flux2KleinEdit(
            quantize=None if built else self.profile.bits,
            model_path=str(self.checkpoint_dir()) if built else None,
            model_config=ModelConfig.flux2_klein_9b_kv(),
            lora_paths=paths,
            lora_scales=scales,
        )

    def _generate(self, req: EditRequest, width, height, steps, guidance):
        return self.model.generate_image(
            seed=req.seed,
            prompt=req.prompt,
            image_paths=req.images,
            num_inference_steps=steps,
            width=width,
            height=height,
            guidance=guidance,
        )


class Klein4BEngine(Klein9BEngine):
    """FLUX.2 Klein 4B: Apache-2.0, not gated on Hugging Face, smallest and fastest."""

    id = "klein4b"
    name = "FLUX.2 Klein 4B (4 steps, smallest)"
    family = "flux2-klein-4b"

    def checkpoint_dir(self) -> Path:
        return self.models_dir / f"klein4b-q{self.profile.bits}"

    def _build_model(self, loras):
        from mflux.models.flux2.variants import Flux2KleinEdit

        paths, scales = _lora_args(loras)
        built = self.is_built()
        return Flux2KleinEdit(
            quantize=None if built else self.profile.bits,
            model_path=str(self.checkpoint_dir()) if built else None,
            model_config=ModelConfig.flux2_klein_4b(),
            lora_paths=paths,
            lora_scales=scales,
        )


ENGINES: dict[str, type[Engine]] = {
    Qwen2511Engine.id: Qwen2511Engine,
    Qwen21TurboEngine.id: Qwen21TurboEngine,
    Klein9BEngine.id: Klein9BEngine,
    Klein4BEngine.id: Klein4BEngine,
}
BENCH_ONLY: dict[str, type[Engine]] = {StockQwen2511Engine.id: StockQwen2511Engine}

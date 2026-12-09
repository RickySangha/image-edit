"""Build pre-quantized checkpoints once, so every later load is a fast mmap with no quantizing.

    uv run qwen-edit-build qwen2511            # uses this Mac's tier profile
    uv run qwen-edit-build qwen2511 --bits 4 --encoder-bits 8 --models-dir /Volumes/SSD/models

Building reads the original bf16 weights (Qwen 2511 is ~58 GB to download). It is safest on the
24 GB Mac; copy the finished folder to the 16 GB Mac.
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path

from qwen_edit import hardware
from qwen_edit.config import default_models_dir
from qwen_edit.engines import ENGINES
from qwen_edit.engines.models import LIGHTNING_2511, RUNTIME_LIGHTNING_MARKER
from qwen_edit.profiles import profile_for


def _quantize_text_encoder(text_encoder, bits: int) -> None:
    """Quantize the language layers of Qwen2.5-VL; leave the vision tower and embeddings alone."""
    from mlx import nn

    def predicate(path: str, module) -> bool:
        return isinstance(module, nn.Linear) and ".visual" not in f".{path}" and "lm_head" not in path

    nn.quantize(text_encoder, group_size=64, bits=bits, class_predicate=predicate)


PREQUANTIZED_2511 = "mflux-community/qwen-image-edit-2511-mflux-q{bits}"


def build(
    engine_id: str,
    models_dir: Path,
    bits: int | None,
    encoder_bits: int | None,
    small_te: bool,
    from_prequantized: bool = False,
) -> Path:
    from mflux.models.common.config import ModelConfig

    hw = hardware.detect()
    profile = profile_for(engine_id, hw.tier)
    overrides = {}
    if bits is not None:
        overrides["bits"] = bits
    if encoder_bits is not None:
        overrides["encoder_bits"] = encoder_bits or None
    if small_te:
        overrides["small_text_encoder"] = True
    profile = dataclasses.replace(profile, **overrides)
    engine = ENGINES[engine_id](profile, models_dir)
    out = engine.checkpoint_dir()
    if engine.is_built():
        print(f"Already built: {out}")
        return out

    print(f"{hw.summary()}\nBuilding {engine.name}: {profile}\n -> {out}")
    t0 = time.perf_counter()
    if engine_id == "qwen2511":
        from mflux.models.qwen.variants.edit.qwen_image_edit import QwenImageEdit

        if from_prequantized:
            # Low-disk / low-RAM path: start from mflux-community's already-quantized transformer
            # (~29 GB download instead of ~58 GB, no bf16 quantizing on this machine). Lightning is
            # not baked (re-quantizing a 4-bit layer would drop part of the LoRA), so the engine
            # applies it at load time instead.
            model = QwenImageEdit(
                model_path=PREQUANTIZED_2511.format(bits=profile.bits),
                model_config=ModelConfig.qwen_image_edit_2511(),
            )
        else:
            model = QwenImageEdit(
                quantize=profile.bits,
                model_config=ModelConfig.qwen_image_edit_2511(),
                lora_paths=[LIGHTNING_2511],
                lora_scales=[1.0],
                bake_lora=True,
            )
        if profile.encoder_bits:
            _quantize_text_encoder(model.text_encoder, profile.encoder_bits)
    elif engine_id == "qwen21":
        from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit

        model = QwenImage21Edit(
            quantize=profile.bits,
            model_config=ModelConfig.qwen_image_21_turbo(),
            small_text_encoder=profile.small_text_encoder,
        )
    elif engine_id in ("klein9b", "klein4b"):
        from mflux.models.flux2.variants import Flux2KleinEdit

        cfg = ModelConfig.flux2_klein_9b_kv() if engine_id == "klein9b" else ModelConfig.flux2_klein_4b()
        model = Flux2KleinEdit(quantize=profile.bits, model_config=cfg)
    else:
        raise SystemExit(f"Unknown engine {engine_id}")

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".partial")
    model.save_model(str(tmp))
    if engine_id == "qwen2511" and from_prequantized:
        (tmp / RUNTIME_LIGHTNING_MARKER).write_text(LIGHTNING_2511 + "\n")
    tmp.rename(out)
    print(f"Built in {time.perf_counter() - t0:.0f} s: {out}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("engine", choices=sorted(ENGINES))
    p.add_argument("--models-dir", type=Path, default=default_models_dir())
    p.add_argument("--bits", type=int, choices=[3, 4, 5, 6, 8], help="transformer bits (default: tier profile)")
    p.add_argument(
        "--encoder-bits", type=int, choices=[0, 4, 6, 8], help="Qwen 2511 text encoder bits; 0 keeps bf16"
    )
    p.add_argument("--small-text-encoder", action="store_true", help="Qwen-Image-2.1: 0.8B encoder")
    p.add_argument(
        "--from-prequantized",
        action="store_true",
        help="qwen2511: start from mflux-community's quantized weights (half the download, low RAM)",
    )
    a = p.parse_args()
    if a.from_prequantized and a.engine != "qwen2511":
        p.error("--from-prequantized only applies to qwen2511")
    build(a.engine, a.models_dir, a.bits, a.encoder_bits, a.small_text_encoder, a.from_prequantized)


if __name__ == "__main__":
    main()

"""Per-engine, per-RAM-tier defaults. Numbers here are starting points; the benchmark tunes them."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    bits: int  # transformer quantization
    encoder_bits: int | None  # text encoder quantization baked into the checkpoint (None = bf16)
    staged: bool  # free the encoder before denoising and the transformer before decoding
    fast_size: int  # long edge in px for the Fast preset
    quality_size: int  # long edge in px for the Quality preset
    small_text_encoder: bool = False  # Qwen-Image-2.1 / Klein only


# Engine id -> tier -> profile
PROFILES: dict[str, dict[str, Profile]] = {
    "qwen2511": {
        # 20B transformer: q4 ~11.5-12.4 GB, encoder q8 ~8 GB. Staged, so peak ~ the transformer.
        "16": Profile(bits=4, encoder_bits=8, staged=True, fast_size=768, quality_size=1024),
        "24": Profile(bits=6, encoder_bits=8, staged=True, fast_size=1024, quality_size=1328),
        "32+": Profile(bits=8, encoder_bits=None, staged=False, fast_size=1024, quality_size=1328),
    },
    "qwen21": {
        # 7B transformer, 8B Qwen3-VL encoder.
        "16": Profile(bits=4, encoder_bits=4, staged=True, fast_size=1024, quality_size=1024),
        "24": Profile(bits=8, encoder_bits=8, staged=True, fast_size=1024, quality_size=1328),
        "32+": Profile(bits=8, encoder_bits=8, staged=False, fast_size=1024, quality_size=1536),
    },
    "klein9b": {
        # 9B-kv: measured 7.1 GB peak at q4 + low-ram, 1024x1024 (mflux README).
        "16": Profile(bits=4, encoder_bits=4, staged=True, fast_size=1024, quality_size=1024),
        "24": Profile(bits=8, encoder_bits=8, staged=False, fast_size=1024, quality_size=1536),
        "32+": Profile(bits=8, encoder_bits=8, staged=False, fast_size=1024, quality_size=2048),
    },
    "klein4b": {
        # 4B: q4 checkpoint ~3.6-4.6 GB loaded (mflux README).
        "16": Profile(bits=8, encoder_bits=8, staged=True, fast_size=1024, quality_size=1024),
        "24": Profile(bits=8, encoder_bits=8, staged=False, fast_size=1024, quality_size=1536),
        "32+": Profile(bits=8, encoder_bits=None, staged=False, fast_size=1024, quality_size=2048),
    },
}


def profile_for(engine_id: str, tier: str) -> Profile:
    return PROFILES[engine_id][tier]

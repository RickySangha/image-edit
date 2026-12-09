"""Where models, LoRAs and outputs live. Override with env vars or flags."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("QWEN_EDIT_HOME", Path.home() / "qwen-edit-data")).expanduser()


def default_models_dir() -> Path:
    return Path(os.environ.get("QWEN_EDIT_MODELS", ROOT / "models")).expanduser()


def default_loras_dir() -> Path:
    return Path(os.environ.get("QWEN_EDIT_LORAS", ROOT / "loras")).expanduser()


def default_outputs_dir() -> Path:
    return Path(os.environ.get("QWEN_EDIT_OUTPUTS", ROOT / "outputs")).expanduser()

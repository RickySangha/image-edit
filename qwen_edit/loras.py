"""LoRA library: list .safetensors in a folder and guess which model family each one fits.

The guess reads only the safetensors header (tensor names), so it is instant for any file size.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path

_BLOCK = re.compile(r"transformer_blocks[._](\d+)[._]")


@dataclass(frozen=True)
class LoraFile:
    path: Path
    family: str  # "qwen-image", "qwen-image-2.1", "flux2-klein", or "unknown"
    size_mb: float

    @property
    def name(self) -> str:
        return self.path.stem


def read_keys(path: Path) -> set[str]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if n > 100 * 1024 * 1024:
            raise ValueError(f"{path.name}: not a safetensors file")
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return set(header)


def guess_family(keys: set[str]) -> str:
    joined = "\n".join(keys)
    if "double_blocks" in joined or "single_blocks" in joined or "single_transformer_blocks" in joined:
        return "flux2-klein"
    blocks = [int(m.group(1)) for m in _BLOCK.finditer(joined)]
    if blocks or "transformer_blocks" in joined:
        # Qwen-Image / Edit (20B) has 60 dual-stream blocks with txt_mlp; Qwen-Image-2.1 has 32 single-stream.
        if "txt_mlp" in joined or "txt_mod" in joined or (blocks and max(blocks) >= 32):
            return "qwen-image"
        return "qwen-image-2.1"
    return "unknown"


def scan(folder: Path) -> list[LoraFile]:
    folder = Path(folder)
    if not folder.exists():
        return []
    out = []
    for p in sorted(folder.rglob("*.safetensors")):
        try:
            family = guess_family(read_keys(p))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        out.append(LoraFile(path=p, family=family, size_mb=p.stat().st_size / 1e6))
    return out


def for_family(files: list[LoraFile], family: str) -> list[LoraFile]:
    return [f for f in files if f.family in (family, "unknown")]

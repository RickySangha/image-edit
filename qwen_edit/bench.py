"""Benchmark engines on this Mac: seconds per step, total time, peak memory and swap growth.

    uv run qwen-edit-bench --image photo.jpg
    uv run qwen-edit-bench --engines qwen2511 qwen2511-stock --sizes 768 1024 --runs 2

Writes bench-results/<machine>-<time>.md and .json plus the output images. Run with as few other
apps open as possible; swap growth is the number to watch on a 16 GB Mac.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

from PIL import Image, ImageDraw

from qwen_edit import hardware
from qwen_edit.config import default_models_dir
from qwen_edit.engines import BENCH_ONLY, ENGINES, EditRequest
from qwen_edit.profiles import profile_for

PROMPT = "Change the red ball to a blue cube. Keep everything else exactly the same."


def _test_image(path: Path) -> Path:
    img = Image.new("RGB", (1024, 768), (225, 220, 205))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 520, 1024, 768], fill=(120, 150, 90))
    d.ellipse([380, 300, 620, 540], fill=(200, 40, 40))
    d.rectangle([90, 200, 260, 520], fill=(90, 90, 120))
    img.save(path)
    return path


def main() -> None:
    all_engines = {**ENGINES, **BENCH_ONLY}
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engines", nargs="+", default=["qwen2511", "qwen2511-stock", "qwen21", "klein9b", "klein4b"],
                   choices=sorted(all_engines))
    p.add_argument("--sizes", nargs="+", type=int, default=[768, 1024], help="long edge in px")
    p.add_argument("--runs", type=int, default=2, help="runs per size; the first includes the cold load")
    p.add_argument("--image", type=Path, help="input image (default: a generated test scene)")
    p.add_argument("--prompt", default=PROMPT)
    p.add_argument("--models-dir", type=Path, default=default_models_dir())
    p.add_argument("--out", type=Path, default=Path("bench-results"))
    a = p.parse_args()

    hw = hardware.detect()
    a.out.mkdir(parents=True, exist_ok=True)
    image = str(a.image or _test_image(a.out / "input.png"))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = f"{platform.node().split('.')[0]}-{hw.ram_gb:.0f}gb-{stamp}"
    print(hw.summary())
    if hw.gpu_limit_gb and hw.tier == "16":
        print(f"Tip: if runs swap, raise the GPU limit: {hw.wired_limit_command()}")

    rows = []
    for engine_id in a.engines:
        base_id = "qwen2511" if engine_id == "qwen2511-stock" else engine_id
        profile = profile_for(base_id, hw.tier)
        engine = all_engines[engine_id](profile, a.models_dir)
        if not engine.is_built():
            print(f"\nSkipping {engine.name}: not built. Run: uv run qwen-edit-build {base_id}")
            continue
        for size in a.sizes:
            for run in range(a.runs):
                swap_before = hardware.swap_used_bytes() or 0
                print(f"\n{engine.name} | {size}px | run {run + 1}")
                try:
                    res = engine.edit(EditRequest(prompt=a.prompt, images=[image], seed=42, long_edge=size),
                                      on_progress=lambda s, n, m: print(f"  {m}", flush=True))
                except Exception as e:  # noqa: BLE001 - record and keep going
                    print(f"  FAILED: {e!r}")
                    rows.append({"engine": engine_id, "size": size, "run": run + 1, "error": repr(e)})
                    engine.unload()
                    break
                swap_delta = ((hardware.swap_used_bytes() or 0) - swap_before) / 1e9
                out_img = a.out / f"{tag}-{engine_id}-{size}-r{run + 1}.png"
                res.image.save(out_img)
                row = {"engine": engine_id, "size": size, "run": run + 1, "profile": asdict(profile),
                       **{k: round(v, 2) for k, v in res.timings.items()},
                       "peak_gb": round(res.peak_gb, 2), "swap_growth_gb": round(swap_delta, 2),
                       "output": out_img.name}
                rows.append(row)
                print(f"  total {row['total_s']} s, {row['step_s']} s/step, peak {row['peak_gb']} GB, "
                      f"swap +{row['swap_growth_gb']} GB")
            engine.unload()

    (a.out / f"{tag}.json").write_text(json.dumps({"hardware": hw.summary(), "rows": rows}, indent=2))
    lines = [f"# Benchmark: {hw.summary()}", "", f"Prompt: {a.prompt}", "",
             "| Engine | Size | Run | Total s | Load s | Encode s | s/step | Peak GB | Swap +GB |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['engine']} | {r['size']} | {r['run']} | failed: {r['error'][:60]} | | | | | |")
        else:
            lines.append(f"| {r['engine']} | {r['size']} | {r['run']} | {r['total_s']} | {r['load_s']} | "
                         f"{r['encode_s']} | {r['step_s']} | {r['peak_gb']} | {r['swap_growth_gb']} |")
    md = a.out / f"{tag}.md"
    md.write_text("\n".join(lines) + "\n")
    print(f"\nResults: {md}")


if __name__ == "__main__":
    main()

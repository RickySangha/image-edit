"""Local web UI (Gradio). Run: uv run qwen-edit  -> opens http://127.0.0.1:7860"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import gradio as gr

from qwen_edit import hardware, loras
from qwen_edit.config import default_loras_dir, default_models_dir, default_outputs_dir
from qwen_edit.engines import ENGINES, Cancelled, EditRequest, Engine, LoraSpec
from qwen_edit.profiles import profile_for

LORA_COLUMNS = ["Use", "LoRA", "Fits", "Weight"]


class State:
    def __init__(self, models_dir: Path, loras_dir: Path, outputs_dir: Path):
        self.hw = hardware.detect()
        self.models_dir, self.loras_dir, self.outputs_dir = models_dir, loras_dir, outputs_dir
        self.engines: dict[str, Engine] = {}
        self.active: Engine | None = None
        self.lora_files: list[loras.LoraFile] = []

    def engine(self, engine_id: str, keep_warm: bool) -> Engine:
        if engine_id not in self.engines:
            self.engines[engine_id] = ENGINES[engine_id](profile_for(engine_id, self.hw.tier), self.models_dir)
        eng = self.engines[engine_id]
        if keep_warm != (not eng.profile.staged):
            import dataclasses

            eng.unload()
            eng.profile = dataclasses.replace(eng.profile, staged=not keep_warm)
        # Only one engine in memory at a time
        for other in self.engines.values():
            if other is not eng:
                other.unload()
        self.active = eng
        return eng


def _engine_choices(state: State) -> list[tuple[str, str]]:
    out = []
    for eid, cls in ENGINES.items():
        e = cls(profile_for(eid, state.hw.tier), state.models_dir)
        label = cls.name if e.is_built() else f"{cls.name} (not built yet: slow first load)"
        out.append((label, eid))
    return out


def _lora_rows(state: State, engine_id: str, current=None) -> list[list]:
    state.lora_files = loras.scan(state.loras_dir)
    family = ENGINES[engine_id].family
    prev = {}
    if current is not None and len(current):
        for row in current.values.tolist() if hasattr(current, "values") else current:
            prev[row[1]] = (bool(row[0]), float(row[3]))
    rows = []
    for f in loras.for_family(state.lora_files, family):
        use, weight = prev.get(f.name, (False, 1.0))
        rows.append([use, f.name, f.family, weight])
    return rows


def build_ui(state: State) -> gr.Blocks:
    hw = state.hw
    default_engine = "qwen2511"
    gpu_note = ""
    if hw.tier == "16" and not hw.wired_limit_override_mb:
        gpu_note = (f" On 16 GB, if runs are slow or swap, raise the GPU memory limit in Terminal: "
                    f"`{hw.wired_limit_command()}` (resets on reboot).")

    with gr.Blocks(title="Qwen Edit") as ui:
        gr.Markdown(f"### Qwen Edit\n{hw.summary()}.{gpu_note}")
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(label="Input image", type="filepath", height=360)
                with gr.Accordion("Extra reference images", open=False):
                    ref2 = gr.Image(label="Reference 2", type="filepath", height=200)
                    ref3 = gr.Image(label="Reference 3", type="filepath", height=200)
                prompt = gr.Textbox(label="Edit instruction", lines=3,
                                    placeholder="e.g. Replace the sky with a sunset. Keep everything else the same.")
                with gr.Row():
                    run = gr.Button("Edit", variant="primary")
                    cancel = gr.Button("Cancel")
                engine_id = gr.Dropdown(_engine_choices(state), value=default_engine, label="Engine")
                with gr.Row():
                    preset = gr.Radio(["Fast", "Quality"], value="Fast", label="Size preset")
                    steps = gr.Slider(1, 40, value=ENGINES[default_engine].default_steps, step=1, label="Steps")
                with gr.Row():
                    seed = gr.Number(value=42, precision=0, label="Seed")
                    random_seed = gr.Checkbox(value=True, label="Random seed")
                with gr.Accordion("LoRAs", open=True):
                    lora_table = gr.Dataframe(
                        headers=LORA_COLUMNS, datatype=["bool", "str", "str", "number"],
                        value=_lora_rows(state, default_engine), interactive=True, column_count=(4, "fixed"),
                    )
                    gr.Markdown(f"Put `.safetensors` files in `{state.loras_dir}`. Only LoRAs that fit the "
                                "selected engine are listed. Changing LoRAs or weights reloads the model.")
                    refresh = gr.Button("Refresh LoRAs", size="sm")
                with gr.Accordion("Advanced", open=False):
                    guidance = gr.Slider(1.0, 6.0, value=1.0, step=0.1,
                                         label="Guidance (1.0 = one pass per step, fastest)")
                    negative = gr.Textbox(label="Negative prompt (used only when guidance > 1)")
                    width = gr.Number(value=0, precision=0, label="Width (0 = from preset)")
                    height = gr.Number(value=0, precision=0, label="Height (0 = from preset)")
                    keep_warm = gr.Checkbox(value=hw.tier != "16",
                                            label="Keep model in memory between edits (faster repeats, more RAM)")
            with gr.Column(scale=1):
                output = gr.Image(label="Result", type="pil", height=520, interactive=False)
                info = gr.Markdown()
                use_as_input = gr.Button("Edit this result")
                history = gr.Gallery(label="History", columns=4, height=240)
        hist_state = gr.State([])
        last_path = gr.State(None)

        def on_engine(eid, table):
            return gr.update(value=ENGINES[eid].default_steps), _lora_rows(state, eid, table)

        engine_id.change(on_engine, [engine_id, lora_table], [steps, lora_table])
        refresh.click(lambda eid, t: _lora_rows(state, eid, t), [engine_id, lora_table], lora_table)

        def do_edit(img, r2, r3, text, eid, preset_v, steps_v, seed_v, rnd, table, guid, neg, w, h, warm,
                    hist, progress=gr.Progress()):
            if not img:
                raise gr.Error("Add an input image.")
            if not text or not text.strip():
                raise gr.Error("Write an edit instruction.")
            eng = state.engine(eid, warm)
            seed_used = random.randint(0, 2**31 - 1) if rnd else int(seed_v)
            chosen = []
            rows = table.values.tolist() if hasattr(table, "values") else (table or [])
            by_name = {f.name: f for f in state.lora_files}
            for use, name, _fam, weight in rows:
                if use and name in by_name:
                    chosen.append(LoraSpec(str(by_name[name].path), float(weight)))
            long_edge = eng.profile.fast_size if preset_v == "Fast" else eng.profile.quality_size
            req = EditRequest(
                prompt=text.strip(), images=[p for p in (img, r2, r3) if p], seed=seed_used,
                steps=int(steps_v), width=int(w) or None, height=int(h) or None, long_edge=long_edge,
                guidance=float(guid), negative_prompt=neg or None, loras=tuple(chosen),
            )
            try:
                res = eng.edit(req, on_progress=lambda s, n, m: progress(s / max(n, 1), desc=m))
            except Cancelled:
                raise gr.Error("Cancelled.") from None
            state.outputs_dir.mkdir(parents=True, exist_ok=True)
            out = state.outputs_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{eid}-{seed_used}.png"
            res.image.save(out)
            meta = {"engine": eid, "prompt": req.prompt, "seed": seed_used, "steps": req.steps,
                    "size": res.image.size, "guidance": req.guidance,
                    "loras": [[l.path, l.scale] for l in chosen], "timings": res.timings, "peak_gb": res.peak_gb}
            out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
            t = res.timings
            msg = (f"**{t['total_s']:.1f} s** total · {t['step_s']:.1f} s/step · load {t['load_s']:.1f} s · "
                   f"peak {res.peak_gb:.1f} GB · seed {seed_used} · {res.image.size[0]}x{res.image.size[1]}")
            hist = [(str(out), req.prompt[:60])] + hist
            return res.image, msg, hist, hist, str(out), seed_used

        run.click(
            do_edit,
            [image, ref2, ref3, prompt, engine_id, preset, steps, seed, random_seed, lora_table, guidance,
             negative, width, height, keep_warm, hist_state],
            [output, info, history, hist_state, last_path, seed],
            concurrency_limit=1,
        )
        cancel.click(lambda: state.active.cancel() if state.active else None, None, None, queue=False)
        use_as_input.click(lambda p: p, last_path, image)
    return ui


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models-dir", type=Path, default=default_models_dir())
    p.add_argument("--loras-dir", type=Path, default=default_loras_dir())
    p.add_argument("--outputs-dir", type=Path, default=default_outputs_dir())
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    a.loras_dir.mkdir(parents=True, exist_ok=True)
    state = State(a.models_dir, a.loras_dir, a.outputs_dir)
    build_ui(state).queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", server_port=a.port,
                                                               inbrowser=True)


if __name__ == "__main__":
    main()

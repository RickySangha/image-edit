# qwen-edit

Fast local image editing on Apple Silicon Macs (16 GB and 24 GB), built on [mflux](https://github.com/mflux-community/mflux) (MLX).

Three engines behind one simple UI:

| Engine | Steps | Why |
| --- | --- | --- |
| Qwen-Image-Edit-2511 + Lightning | 4 | Best edit consistency, Qwen edit LoRAs |
| Qwen-Image-2.1 Turbo | 8 | Newer 7B Qwen, multi-reference |
| FLUX.2 Klein 9B-kv | 4 | Fast, low memory |
| FLUX.2 Klein 4B | 4 | Smallest and fastest, Apache-2.0 |

What this adds on top of stock mflux for Qwen-Image-Edit:

- **One transformer pass per step** at guidance 1.0 (Lightning). Stock mflux always runs a second negative-prompt pass, which does nothing at guidance 1.0.
- **Staged memory**: the text encoder is freed before denoising and the transformer before decoding, so peak memory is roughly the transformer alone.
- **Pre-built checkpoints**: Lightning baked in, transformer and text encoder pre-quantized, so loading is a fast mmap.

## Setup

```sh
brew install uv            # if needed
git clone https://github.com/RickySangha/image-edit && cd image-edit
uv sync
```

Data lives in `~/qwen-edit-data/{models,loras,outputs}`. Set `QWEN_EDIT_HOME` (or `QWEN_EDIT_MODELS`) to use an external SSD.

## Build the checkpoints (once)

```sh
uv run qwen-edit-build qwen2511     # downloads ~58 GB, writes the q4 (16 GB tier) or q6 (24 GB tier) checkpoint
uv run qwen-edit-build klein9b
uv run qwen-edit-build qwen21
```

The tier is picked from this Mac's RAM. Override with `--bits` / `--encoder-bits`. Building reads the full bf16 weights, so do it on the 24 GB Mac and copy the folder to the 16 GB Mac, e.g. build the 16 GB checkpoint there with:

```sh
uv run qwen-edit-build qwen2511 --bits 4 --encoder-bits 8
```

Short on disk or RAM (e.g. a 16 GB Mac with <100 GB free)? Start from mflux-community's pre-quantized weights instead: about 29 GB to download instead of 58 GB, and no bf16 quantizing on the machine. Lightning is then applied at load time instead of baked in.

```sh
uv run qwen-edit-build qwen2511 --bits 4 --encoder-bits 8 --from-prequantized
```

FLUX.2 Klein 9B is gated on Hugging Face: accept its license on the model page and run `uvx hf auth login` first. Klein 4B (`qwen-edit-build klein4b`) is Apache-2.0 and not gated.

After building you can delete the original download from `~/.cache/huggingface/hub` to free space.

## Benchmark

```sh
uv run qwen-edit-bench --image some-photo.jpg
```

Compares the fast Qwen pipeline with stock mflux and the other engines at 768 px and 1024 px, and writes a table to `bench-results/`.

## Run the app

```sh
uv run qwen-edit           # opens http://127.0.0.1:7860
```

Put LoRA `.safetensors` files in `~/qwen-edit-data/loras`. The UI lists those that fit the selected engine, each with an on/off toggle and a weight.

## 16 GB Macs

macOS lets the GPU use only part of unified memory by default. If edits are slow or swap, raise the limit (resets on reboot):

```sh
sudo sysctl iogpu.wired_limit_mb=12800
```

Quit memory-heavy apps (browsers, Electron apps) before long sessions.

## Licenses

Code: MIT. Model weights keep their own licenses: Qwen-Image-Edit-2511, Qwen-Image-2.1 and the Lightning LoRA are Apache-2.0; FLUX.2 Klein 9B is under the FLUX non-commercial license (Klein 4B is Apache-2.0).

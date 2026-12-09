"""Qwen-Image-Edit (2509/2511) on mflux 0.24, tuned for 16-24 GB Macs.

Two changes from mflux's QwenImageEdit.generate_image:

1. Single transformer pass per step when guidance <= 1.0. Upstream always runs a second,
   negative-prompt pass and mixes it in with `guidance`; at guidance 1.0 (Lightning) the mix
   returns the positive prediction unchanged, so that pass is pure waste (~2x per step).
   The negative prompt is not encoded either.
2. Nothing else changes numerically: the loop below mirrors upstream so outputs at guidance > 1
   match stock mflux.

Staged memory (free the text encoder before the loop, the transformer before the VAE decode)
comes from mflux's MemorySaver callback, which the engine registers.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
from mflux.models.common.vae.vae_util import VAEUtil
from mflux.models.qwen.latent_creator.qwen_latent_creator import QwenLatentCreator
from mflux.models.qwen.variants.edit.qwen_edit_util import QwenEditUtil
from mflux.models.qwen.variants.edit.qwen_image_edit import QwenImageEdit
from mflux.models.qwen.variants.txt2img.qwen_image import QwenImage
from mflux.utils.exceptions import StopImageGenerationException
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.image_util import ImageUtil
from tqdm import tqdm

SUPPORTED_MFLUX = "0.24.0"


class FastQwenImageEdit(QwenImageEdit):
    def generate_image(
        self,
        seed: int,
        prompt: str,
        image_paths: list[str],
        num_inference_steps: int = 4,
        height: int | None = None,
        width: int | None = None,
        guidance: float = 1.0,
        image_path: Path | str | None = None,
        scheduler: str = "linear",
        negative_prompt: str | None = None,
    ) -> GeneratedImage:
        use_cfg = guidance > 1.0
        config, vl_width, vl_height, vae_width, vae_height = self._compute_dimensions(
            width=width,
            height=height,
            guidance=guidance,
            scheduler=scheduler,
            image_path=image_path,
            image_paths=image_paths,
            num_inference_steps=num_inference_steps,
        )
        timesteps = config.scheduler.timesteps
        time_steps = tqdm(range(len(timesteps)))

        # 1. Initial latents
        latents = QwenLatentCreator.create_noise(seed=seed, width=config.width, height=config.height)

        # 2. Prompt (+ negative only when CFG is on). Evaluate now so the encoder can be freed.
        prompt_embeds, prompt_mask, neg_embeds, neg_mask = self._encode_fast(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image_paths=image_paths,
            vl_width=vl_width,
            vl_height=vl_height,
            use_cfg=use_cfg,
        )

        # 3. Reference image latents
        static_image_latents, qwen_image_ids, cond_h, cond_w, num_images = (
            QwenEditUtil.create_image_conditioning_latents(
                vae=self.vae,
                width=vae_width,
                height=vae_height,
                image_paths=image_paths,
                tiling_config=self.tiling_config,
            )
        )
        to_eval = [latents, prompt_embeds, prompt_mask, static_image_latents]
        if use_cfg:
            to_eval += [neg_embeds, neg_mask]
        mx.eval(*to_eval)

        # 4. before_loop: MemorySaver drops the text encoder here when staged
        ctx = self.callbacks.start(seed=seed, prompt=prompt, config=config)
        ctx.before_loop(latents)

        if num_images > 1:
            cond_image_grid = [(1, cond_h, cond_w) for _ in range(num_images)]
        else:
            cond_image_grid = (1, cond_h, cond_w)

        for t in time_steps:
            try:
                hidden_states = mx.concatenate([latents, static_image_latents], axis=1)
                noise = self.transformer(
                    t=t,
                    config=config,
                    hidden_states=hidden_states,
                    encoder_hidden_states=prompt_embeds,
                    encoder_hidden_states_mask=prompt_mask,
                    qwen_image_ids=qwen_image_ids,
                    cond_image_grid=cond_image_grid,
                )[:, : latents.shape[1]]
                if use_cfg:
                    noise_negative = self.transformer(
                        t=t,
                        config=config,
                        hidden_states=hidden_states,
                        encoder_hidden_states=neg_embeds,
                        encoder_hidden_states_mask=neg_mask,
                        qwen_image_ids=qwen_image_ids,
                        cond_image_grid=cond_image_grid,
                    )[:, : latents.shape[1]]
                    noise = QwenImage.compute_guided_noise(noise, noise_negative, config.guidance)

                latents = config.scheduler.step(noise=noise, timestep=t, latents=latents)
                mx.eval(latents)
                ctx.in_loop(t, latents, time_steps=time_steps)
            except KeyboardInterrupt:
                ctx.interruption(t, latents, time_steps=time_steps)
                raise StopImageGenerationException(f"Stopping image generation at step {t + 1}/{len(timesteps)}")

        # 5. after_loop: MemorySaver drops the transformer here when staged
        ctx.after_loop(latents)

        latents = QwenLatentCreator.unpack_latents(latents=latents, height=config.height, width=config.width)
        decoded = VAEUtil.decode(vae=self.vae, latent=latents, tiling_config=self.tiling_config)
        return ImageUtil.to_image(
            decoded_latents=decoded,
            config=config,
            seed=seed,
            prompt=prompt,
            quantization=self.bits,
            lora_paths=self.lora_paths,
            lora_scales=self.lora_scales,
            image_path=config.image_path,
            image_paths=image_paths,
            generation_time=time_steps.format_dict["elapsed"],
            negative_prompt=negative_prompt if use_cfg else None,
        )

    def _encode_fast(self, prompt, negative_prompt, image_paths, vl_width, vl_height, use_cfg):
        tokenizer = self.tokenizers["qwen_vl"]

        def encode(text: str):
            ids, mask, pixels, grid = tokenizer.tokenize_with_image(
                text, image_paths, vl_width=vl_width, vl_height=vl_height
            )
            hidden, hidden_mask = self.qwen_vl_encoder(
                input_ids=ids, attention_mask=mask, pixel_values=pixels, image_grid_thw=grid
            )[:2]
            return hidden.astype(mx.float16), hidden_mask.astype(mx.float16)

        pos, pos_mask = encode(prompt)
        if not use_cfg:
            return pos, pos_mask, None, None
        neg, neg_mask = encode(negative_prompt or "")
        return pos, pos_mask, neg, neg_mask

"""Wan2.1-T2V-1.3B (default) / Wan2.2-TI2V-5B loading, prompt encoding, generation helpers."""
import os
import time
from dataclasses import dataclass, asdict

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from diffusers import AutoencoderKLWan, WanPipeline, UniPCMultistepScheduler

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
# preset -> (hub id, spatial token stride = VAE spatial factor * patch 2, temporal VAE factor)
MODELS = {"wan21_1.3b": ("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", 16, 4),
          "wan22_5b": ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", 32, 4)}   # VAE 16x spatial, z_dim 48, per-token timestep (expand_timesteps)
DEFAULT_NEGATIVE = ("Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
                    "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, "
                    "incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
                    "misshapen limbs, fused fingers, still picture, messy background, three legs, many people "
                    "in the background, walking backwards")


@dataclass
class GenConfig:
    height: int = 480
    width: int = 832
    num_frames: int = 33
    steps: int = 30
    guidance: float = 5.0
    seed: int = 0
    flow_shift: float = 3.0
    negative: str = DEFAULT_NEGATIVE
    model: str = "wan21_1.3b"
    cfg_steps: str | None = None     # 'a-b': run the uncond branch (CFG) only on these steps (guidance interval); None = every step
    ext_from: int | None = None      # temporal extension: draw the initial noise of the first `ext_from`-frame clip exactly as that
                                     # clip's own run would (same seed), then fresh noise for the added latent frames

    def cfg_step_set(self):
        if not self.cfg_steps:
            return None
        a, b = self.cfg_steps.split("-")
        return set(range(int(a), int(b) + 1))

    @property
    def num_calls(self):
        """transformer calls per generation (cond every step + uncond on CFG steps)."""
        cs = self.cfg_step_set()
        return self.steps + (len(cs) if cs is not None else self.steps)

    @property
    def grid(self):
        """token grid (F, H, W) after VAE (4x8x8) + patch (1,2,2)."""
        _, sp, tp = MODELS[self.model]
        assert self.height % sp == 0 and self.width % sp == 0, (self.height, self.width, sp)
        return ((self.num_frames - 1) // tp + 1, self.height // sp, self.width // sp)

    @property
    def num_tokens(self):
        f, h, w = self.grid
        return f * h * w

    def to_dict(self):
        d = asdict(self)
        d["grid"] = list(self.grid)
        d["num_tokens"] = self.num_tokens
        return d


def load_pipe(cfg: GenConfig, device="cuda", dtype=torch.bfloat16, vae_fp32=True):
    model_id = MODELS[cfg.model][0]
    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae",
                                           torch_dtype=torch.float32 if vae_fp32 else dtype)
    pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=dtype)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=cfg.flow_shift)
    pipe.set_progress_bar_config(disable=True)
    pipe.to(device)
    return pipe


@torch.no_grad()
def encode_prompts(pipe, prompt, negative=DEFAULT_NEGATIVE, device="cuda", offload_t5=True):
    if pipe.text_encoder.device.type != device.split(":")[0]:
        pipe.text_encoder.to(device)
    pe, ne = pipe.encode_prompt(prompt=prompt, negative_prompt=negative, do_classifier_free_guidance=True,
                                device=device, max_sequence_length=512)
    if offload_t5:
        pipe.text_encoder.to("cpu")
        torch.cuda.empty_cache()
    return pe, ne


@torch.no_grad()
def generate_latents(pipe, cfg: GenConfig, prompt_embeds, negative_prompt_embeds, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    cs = cfg.cfg_step_set()
    kw, cls, orig_prop = {}, type(pipe), None
    if cfg.ext_from is not None:
        from diffusers.utils.torch_utils import randn_tensor
        _, sp, tp = MODELS[cfg.model]
        vs = pipe.vae_scale_factor_spatial; C_lat = pipe.transformer.config.in_channels
        f0, f1 = (cfg.ext_from - 1) // tp + 1, cfg.grid[0]
        base = randn_tensor((1, C_lat, f0, cfg.height // vs, cfg.width // vs), generator=gen, device=device, dtype=torch.float32)
        gen2 = torch.Generator(device=device).manual_seed(cfg.seed + 10_000)
        extra = randn_tensor((1, C_lat, f1 - f0, cfg.height // vs, cfg.width // vs), generator=gen2, device=device, dtype=torch.float32)
        kw["latents"] = torch.cat([base, extra], 2)
    if cs is not None:
        # guidance interval: the pipeline's loop runs the uncond branch iff `self.do_classifier_free_guidance` (a class property on
        # _guidance_scale) and applies the scale from its local argument, so toggle a per-step flag through the property instead.
        orig_prop = cls.do_classifier_free_guidance
        cls.do_classifier_free_guidance = property(lambda self_: getattr(self_, "_rc_cfg_on", True))
        pipe._rc_cfg_on = 0 in cs

        def _cb(pipe_, i, t, kwargs):
            pipe_._rc_cfg_on = (i + 1) in cs
            return {}
        kw = dict(callback_on_step_end=_cb)
    torch.cuda.synchronize()
    t0 = time.time()
    try:
        latents = pipe(prompt_embeds=prompt_embeds, negative_prompt_embeds=negative_prompt_embeds,
                       height=cfg.height, width=cfg.width, num_frames=cfg.num_frames,
                       num_inference_steps=cfg.steps, guidance_scale=cfg.guidance,
                       generator=gen, output_type="latent", **kw).frames
    finally:
        if orig_prop is not None:
            cls.do_classifier_free_guidance = orig_prop
    torch.cuda.synchronize()
    return latents, time.time() - t0


@torch.no_grad()
def decode_latents(pipe, latents):
    """Replicates WanPipeline's decode: returns uint8 frames [F, H, W, 3]."""
    vae = pipe.vae
    lat = latents.to(vae.device, vae.dtype)
    mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(lat)
    std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(lat)
    lat = lat / std + mean
    video = vae.decode(lat, return_dict=False)[0]  # [B, 3, F, H, W] in [-1, 1]
    video = pipe.video_processor.postprocess_video(video, output_type="np")[0]  # [F, H, W, 3] float [0,1]
    return (video * 255).round().clip(0, 255).astype("uint8")


def vram_peak_gb():
    return torch.cuda.max_memory_allocated() / 1e9


# cond-branch magnitude ratios for Wan2.1-T2V-1.3B, 50 steps, from MagCache4Wan2.1/magcache_generate.py (diffusers interpolates to cfg.steps)
WAN21_1_3B_MAG_RATIOS = [1.0, 1.0124, 1.00166, 0.99791, 0.99682, 0.99634, 0.99567, 0.99416, 0.99578, 0.9957, 0.99511, 0.99535,
    0.99552, 0.99541, 0.9954, 0.99489, 0.99518, 0.99484, 0.99481, 0.99415, 0.99419, 0.99396, 0.99388, 0.99349, 0.99309, 0.9927,
    0.99228, 0.99171, 0.99137, 0.99068, 0.99005, 0.98944, 0.98849, 0.98758, 0.98644, 0.98504, 0.9836, 0.98202, 0.97977, 0.97717,
    0.9741, 0.97003, 0.96538, 0.9593, 0.95086, 0.94013, 0.92402, 0.90241, 0.86821, 0.81838]

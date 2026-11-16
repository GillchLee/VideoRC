"""Local step-caching baselines via diffusers' built-in cache hooks (MagCache / FirstBlockCache / TaylorSeer / SeaCache / PAB)
on the SAME prompt/seed/config as outputs/<ref_tag>/baseline.npz. Reports time, PSNR/SSIM vs the full run, flicker, CLIP."""
import os
from _common import base_parser, setup, ROOT

p = base_parser("step-caching baselines (diffusers hooks)")
p.add_argument("--method", required=True, help="magcache|fbc|taylorseer|seacache|pab")
p.add_argument("--param", default=None, help="main knob: magcache/fbc/seacache threshold, taylorseer cache_interval, pab skip_range")
p.add_argument("--K", type=int, default=4, help="magcache max_skip_steps")
p.add_argument("--ref_tag", default="cat_desk")
p.add_argument("--clip", type=int, default=0)
p.add_argument("--calibrate", type=int, default=0, help="magcache: print calibrated ratios instead of skipping")
p.add_argument("--lite", type=int, default=0, help="taylorseer: use_lite_mode")
args = p.parse_args()
cfg, out_dir = setup(args)

import torch  # noqa: E402
from vrc.model import load_pipe, encode_prompts, generate_latents, decode_latents, vram_peak_gb  # noqa: E402
from vrc.video_io import save_video, save_json, load_frames  # noqa: E402
from vrc import metrics  # noqa: E402

# cond-branch magnitude ratios for Wan2.1-T2V-1.3B, 50 steps, from MagCache4Wan2.1/magcache_generate.py
# (official list interleaves cond/uncond; |cond-uncond| <= 0.01). diffusers interpolates to cfg.steps.
WAN21_1_3B_MAG_RATIOS = [1.0, 1.0124, 1.00166, 0.99791, 0.99682, 0.99634, 0.99567, 0.99416, 0.99578, 0.9957, 0.99511, 0.99535,
    0.99552, 0.99541, 0.9954, 0.99489, 0.99518, 0.99484, 0.99481, 0.99415, 0.99419, 0.99396, 0.99388, 0.99349, 0.99309, 0.9927,
    0.99228, 0.99171, 0.99137, 0.99068, 0.99005, 0.98944, 0.98849, 0.98758, 0.98644, 0.98504, 0.9836, 0.98202, 0.97977, 0.97717,
    0.9741, 0.97003, 0.96538, 0.9593, 0.95086, 0.94013, 0.92402, 0.90241, 0.86821, 0.81838]

pipe = load_pipe(cfg)
pe, ne = encode_prompts(pipe, args.prompt, cfg.negative)
m, prm = args.method, args.param
if m == "magcache":
    from diffusers.hooks import MagCacheConfig
    conf = MagCacheConfig(threshold=float(prm or 0.12), max_skip_steps=args.K, retention_ratio=0.2, num_inference_steps=cfg.steps,
                          mag_ratios=(None if args.calibrate else WAN21_1_3B_MAG_RATIOS), calibrate=bool(args.calibrate))
elif m == "fbc":
    from diffusers.hooks import FirstBlockCacheConfig
    conf = FirstBlockCacheConfig(threshold=float(prm or 0.05))
elif m == "taylorseer":
    from diffusers.hooks import TaylorSeerCacheConfig
    conf = TaylorSeerCacheConfig(cache_interval=int(prm or 3), disable_cache_before_step=3, max_order=1, use_lite_mode=bool(args.lite))
elif m == "seacache":
    from diffusers.hooks import SeaCacheConfig
    conf = SeaCacheConfig(threshold=float(prm or 0.25))
elif m == "pab":
    from diffusers.hooks import PyramidAttentionBroadcastConfig
    conf = PyramidAttentionBroadcastConfig(spatial_attention_block_skip_range=int(prm or 2),
                                           current_timestep_callback=lambda: pipe.current_timestep)
else:
    raise SystemExit(f"unknown method {m}")
pipe.transformer.enable_cache(conf)
print("[cache]", m, conf)

n_calls = [0]
_orig = pipe.transformer.forward
torch.cuda.reset_peak_memory_stats()
lat, dt = generate_latents(pipe, cfg, pe, ne)
fr = decode_latents(pipe, lat)
pipe.transformer.disable_cache()
rep = dict(prompt=args.prompt, method=m, param=prm, K=args.K, cfg=cfg.to_dict(), gen_time_s=dt, peak_vram_gb=vram_peak_gb())
save_video(fr, os.path.join(out_dir, "cached.mp4"))
ref_path = os.path.join(ROOT, "outputs", args.ref_tag, "baseline.npz")
if os.path.exists(ref_path):
    ref = load_frames(ref_path)
    rep["vs_ref"] = dict(psnr=metrics.psnr(ref, fr), ssim=metrics.ssim(ref, fr), lpips=None)
    rep["flicker"] = dict(cached=metrics.flicker(fr), ref=metrics.flicker(ref))
    base_meta = os.path.join(ROOT, "outputs", args.ref_tag, "baseline_meta.json")
    if os.path.exists(base_meta):
        import json
        rep["ref_gen_time_s"] = json.load(open(base_meta))["results"][0]["gen_time_s"]
        rep["speedup"] = rep["ref_gen_time_s"] / dt
if args.clip:
    rep["clip"] = metrics.clip_score(fr, args.prompt)
save_json(rep, os.path.join(out_dir, "cache_report.json"))
print("[result]", {k: v for k, v in rep.items() if k not in ("cfg", "prompt")})
print("[done]", out_dir)

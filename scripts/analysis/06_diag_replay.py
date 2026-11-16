"""Diagnose replay divergence: (1) fresh recording vs cache file, (2) per-step latent drift in cond-only reuse."""
import os
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # scripts/_common.py
from _common import base_parser, setup, ROOT
p = base_parser("diag replay")
p.add_argument("--cache", default=os.path.join(ROOT, "caches/cat_desk/A_cat.pt"))
args = p.parse_args()
cfg, out_dir = setup(args)
import torch
from vrc.model import load_pipe, encode_prompts
from vrc import hooks
from vrc.cache_io import load_region_cache

pipe = load_pipe(cfg)
pe, ne = encode_prompts(pipe, args.prompt, cfg.negative)
hs, ridx, d = load_region_cache(args.cache, len(pipe.transformer.blocks))
state = hooks.RCState(); state.do_cfg = cfg.guidance > 1.0; hooks.install(pipe, state)
N = cfg.num_tokens

def run(mode, tag):
    state.mode = mode; state.reset_counters()
    steps = {}
    def cb(pipe_, i, t, kw):
        steps[i] = kw["latents"].detach().clone()
        return {}
    gen = torch.Generator(device="cuda").manual_seed(cfg.seed)
    with torch.no_grad():
        pipe(prompt_embeds=pe, negative_prompt_embeds=ne, height=cfg.height, width=cfg.width, num_frames=cfg.num_frames,
             num_inference_steps=cfg.steps, guidance_scale=cfg.guidance, generator=gen, output_type="latent",
             callback_on_step_end=cb)
    return steps

# (1) fresh record at region tokens, a few steps
state.record_indices = ridx.cuda(); state.record_steps = {0, 1, 2, 15, 29}; state.record_blocks = None
base = run("record", "record")
for s in sorted(state.record_steps):
    diffs = [float((state.sink[(s, b)].float() - hs[s, b].float()).abs().max()) for b in range(len(pipe.transformer.blocks))]
    print(f"[1] step {s}: fresh-record vs cache file max|diff| over blocks = {max(diffs):.4g} (block0 {diffs[0]:.4g})")

# (2) cond-only reuse, per-step latent drift
state.mode = "reuse"; state.sink = {}; state.record_indices = None
state.apply_to_uncond = False
state.set_reuse(hs, ridx, N, "cuda")
reuse = run("reuse", "reuse")
for i in range(cfg.steps):
    dd = (reuse[i].float() - base[i].float()).abs()
    print(f"[2] step {i:2d}: latent drift max {float(dd.max()):.4g} mean {float(dd.mean()):.4g}")
# (3) same with uncond application
state.apply_to_uncond = True
reuse2 = run("reuse", "reuse_uncond")
for i in (0, 1, 2, 5, 10, 20, 29):
    dd = (reuse2[i].float() - base[i].float()).abs()
    print(f"[3] step {i:2d}: latent drift (cond+uncond) max {float(dd.max()):.4g} mean {float(dd.mean()):.4g}")

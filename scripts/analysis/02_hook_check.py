"""T1: hook transparency + record sanity.
(a) hooks installed in mode=off  -> video must equal baseline (within determinism noise)
(b) mode=record on a few (step, block) with cross-attn capture -> shapes, row-sums, output unchanged
"""
import os
import time
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # scripts/_common.py
from _common import base_parser, setup, ROOT

p = base_parser("hook check")
p.add_argument("--baseline_tag", default=None, help="tag of a 01_baseline run with same prompt/cfg")
args = p.parse_args()
cfg, out_dir = setup(args)

import torch  # noqa: E402
import numpy as np  # noqa: E402
from vrc.model import load_pipe, encode_prompts, generate_latents, decode_latents, vram_peak_gb  # noqa: E402
from vrc.video_io import save_video, save_json, load_frames  # noqa: E402
from vrc.metrics import psnr  # noqa: E402
from vrc import hooks  # noqa: E402

pipe = load_pipe(cfg)
pe, ne = encode_prompts(pipe, args.prompt, cfg.negative)
base_dir = os.path.join(ROOT, "outputs", args.baseline_tag or args.tag)
ref = load_frames(os.path.join(base_dir, "baseline.npz"))
ref_lat = torch.load(os.path.join(base_dir, "baseline_latents.pt"))

state = hooks.RCState()
hooks.install(pipe, state)
report = {}

# (a) off
state.mode = "off"; state.reset_counters()
lat, dt = generate_latents(pipe, cfg, pe, ne)
fr = decode_latents(pipe, lat)
report["off"] = dict(gen_time_s=dt, calls=state.calls, last_step=state.step,
                     psnr_vs_baseline=psnr(ref, fr), lat_max_abs=float((lat.cpu().float() - ref_lat.float()).abs().max()))
print("[off]", report["off"])

# (b) record: all blocks at 3 steps (all tokens), cross-attn at blocks {10,15,20} x steps {T//3, T-1}
state.mode = "record"; state.reset_counters()
T = cfg.steps
state.record_steps = {0, T // 2, T - 1}
state.record_blocks = None
state.record_indices = None
state.xattn_blocks = {10, 15, 20}
state.xattn_steps = {T // 3, T - 1}
torch.cuda.reset_peak_memory_stats()
lat, dt = generate_latents(pipe, cfg, pe, ne)
fr2 = decode_latents(pipe, lat)
k0 = next(iter(state.sink))
x0 = next(iter(state.xattn_sink))
xs = state.xattn_sink[x0].float()
report["record"] = dict(
    gen_time_s=dt, peak_vram_gb=vram_peak_gb(), calls=state.calls,
    n_sink=len(state.sink), sink_example_key=list(k0), sink_shape=list(state.sink[k0].shape), sink_dtype=str(state.sink[k0].dtype),
    n_xattn=len(state.xattn_sink), xattn_shape=list(xs.shape), xattn_rowsum_mean=float(xs.sum(-1).mean()),
    xattn_rowsum_minmax=[float(xs.sum(-1).min()), float(xs.sum(-1).max())],
    psnr_vs_baseline=psnr(ref, fr2), lat_max_abs=float((lat.cpu().float() - ref_lat.float()).abs().max()))
print("[record]", report["record"])
save_video(fr2, os.path.join(out_dir, "hook_record.mp4"))
torch.save({"sink": state.sink, "xattn": state.xattn_sink, "cfg": cfg.to_dict(), "prompt": args.prompt},
           os.path.join(out_dir, "hook_record_dump.pt"))
save_json(report, os.path.join(out_dir, "hook_check.json"))
hooks.uninstall(pipe)
print("[done]")

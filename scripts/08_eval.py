"""Offline metrics from saved videos: python scripts/08_eval.py --dir outputs/<tag> [--ref outputs/<tag>/baseline.npz] [--caches a.pt,b.pt] [--clip 1] [--device cpu]"""
import argparse, os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--ref", default=None); p.add_argument("--caches", default="")
p.add_argument("--clip", type=int, default=1); p.add_argument("--device", default="cpu"); p.add_argument("--prompt", default=None); p.add_argument("--cfg_json", default=None)
a = p.parse_args()
import torch, numpy as np
from vrc import metrics, region
from vrc.video_io import load_frames, save_json, load_json
rep = load_json(os.path.join(a.dir, "reuse_report.json")) if os.path.exists(os.path.join(a.dir, "reuse_report.json")) else {}
prompt = a.prompt or rep.get("prompt")
cfg = rep.get("cfg") or (load_json(a.cfg_json)["cfg"] if a.cfg_json else None)
vids = {n: load_frames(os.path.join(a.dir, n + ".npz")) for n in ("full", "reuse") if os.path.exists(os.path.join(a.dir, n + ".npz"))}
ref = load_frames(a.ref) if a.ref else None
pm = None
if rep.get("ridx") and cfg:
    idx = torch.tensor(rep["ridx"], dtype=torch.long)
elif a.caches and cfg:
    idx = torch.cat([torch.load(c, map_location="cpu", mmap=True)["indices"] for c in a.caches.split(",")]).unique()
if (rep.get("ridx") or a.caches) and cfg:
    m3 = region.indices_to_mask3d(idx, tuple(cfg["grid"]))
    pm = region.mask3d_to_pixel(m3, cfg["num_frames"], cfg["height"], cfg["width"]).numpy()
out = {"prompt": prompt}
def cmp(x, y):
    d = dict(psnr=metrics.psnr(x, y), ssim=metrics.ssim(x, y))
    if pm is not None:
        d["psnr_in_region"] = metrics.psnr(x, y, pm); d["psnr_out_region"] = metrics.psnr(x, y, ~pm)
    return d
if ref is not None:
    for n, v in vids.items(): out[f"{n}_vs_ref"] = cmp(ref, v)
if "full" in vids and "reuse" in vids: out["reuse_vs_full"] = cmp(vids["full"], vids["reuse"])
out["flicker"] = {n: metrics.flicker(v) for n, v in vids.items()}
if ref is not None: out["flicker"]["ref"] = metrics.flicker(ref)
if a.clip and prompt:
    out["clip"] = {n: metrics.clip_score(v, prompt, device=a.device) for n, v in vids.items()}
    if ref is not None: out["clip"]["ref"] = metrics.clip_score(ref, prompt, device=a.device)
save_json(out, os.path.join(a.dir, "eval.json"))
print(json.dumps(out, indent=1, ensure_ascii=False))

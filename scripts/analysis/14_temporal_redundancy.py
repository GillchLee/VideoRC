"""How redundant are cached hidden states along the FRAME axis (video-specific structure)?  CPU, mmap.
For static regions (background + desk) and the dynamic region (cat) of the turn-1 cache, at a few (step, block):
  hold   : h_f  ~ h_{f-1}                 (copy previous latent frame)
  interp : h_f  ~ (h_{f-1} + h_{f+1}) / 2  (keyframe cache: store every other latent frame)
  step   : h_{t,f} ~ h_{t-1,f}             (reference: what the temporal-delta int6 chain exploits)
Reports the median / mean relative error (||err|| / ||h||, per token) and the fraction of tokens under 5 %."""
import sys, os, json, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vrc.cache_io import load_region_cache
root = sys.argv[1] if len(sys.argv) > 1 else "caches/cat_desk_bo"
grid = (9, 30, 52); F, H, W = grid
regions = {"static": ["__background__", "a_wooden_desk"], "dynamic": ["A_cat"]}
steps, blocks = [1, 5, 15, 29], [0, 5, 10, 15, 20, 25, 29]
out = {}
loaded = {n: load_region_cache(f"{root}/{n}.pt") for ns in regions.values() for n in ns}
for rname, names in regions.items():
    idx = torch.cat([loaded[n][1] for n in names])
    f_, h_, w_ = idx // (H * W), (idx // W) % H, idx % W
    present = torch.zeros(grid, dtype=torch.bool); present[f_, h_, w_] = True
    res = {}
    for t in steps:
        for l in blocks:
            g = torch.full((F, H, W, 1536), float("nan"))
            for n in names:
                hs, ix, _ = loaded[n]
                i = ix; g[i // (H * W), (i // W) % H, i % W] = hs[t, l].float()
            gp = torch.full((F, H, W, 1536), float("nan"))
            for n in names:
                hs, ix, _ = loaded[n]
                i = ix; gp[i // (H * W), (i // W) % H, i % W] = hs[t - 1, l].float()
            nrm = g.norm(dim=-1)
            def rel(err, valid):
                r = (err.norm(dim=-1) / nrm)[valid]
                r = r[torch.isfinite(r)]
                return dict(median=float(r.median()), mean=float(r.mean()), under5=float((r < 0.05).float().mean()), n=int(r.numel()))
            # frame-hold uses frames 1..F-1 vs previous
            hold = rel(torch.cat([torch.full_like(g[:1], float("nan")), g[1:] - g[:-1]]), present)
            interp = rel(torch.cat([torch.full_like(g[:1], float("nan")), g[1:-1] - 0.5 * (g[:-2] + g[2:]), torch.full_like(g[:1], float("nan"))]), present)
            step = rel(g - gp, present)
            res[f"t{t}_b{l}"] = dict(hold=hold, interp=interp, step=step)
            print(rname, f"t{t} b{l}", "hold med %.3f" % hold["median"], "interp med %.3f" % interp["median"], "step med %.3f" % step["median"], flush=True)
    out[rname] = res
json.dump(out, open("outputs/diag/temporal_redundancy.json", "w"), indent=1)
print("[done] outputs/diag/temporal_redundancy.json")

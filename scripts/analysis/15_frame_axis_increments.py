"""Frame-axis redundancy of per-block INCREMENTS (h_l - h_{l-1}; what FIS-DiT interpolates) vs the residual stream (script 14).
Anchor-frame reconstruction test: keep block-0 output at every frame, keep increments only at anchor frames (stride n, first/last
always anchors), rebuild other frames' h_l = h_0 + sum_k interp(delta_k); report relative error vs the true h_l per block."""
import sys, os, json, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vrc.cache_io import load_region_cache
root = sys.argv[1] if len(sys.argv) > 1 else "caches/cat_desk_bo"
F, H, W, C = 9, 30, 52, 1536
regions = {"static": ["__background__", "a_wooden_desk"], "dynamic": ["A_cat"]}
loaded = {n: load_region_cache(f"{root}/{n}.pt") for ns in regions.values() for n in ns}
def grid_at(names, t, l):
    g = torch.full((F, H, W, C), float("nan"))
    for n in names:
        hs, ix, _ = loaded[n]; g[ix // (H * W), (ix // W) % H, ix % W] = hs[t, l].float()
    return g
def interp_frames(x, n):           # x [F, ...]: anchors at 0, n, 2n, ..., F-1; others linear
    anchors = sorted(set(list(range(0, F, n)) + [F - 1])); y = x.clone()
    for a, b in zip(anchors[:-1], anchors[1:]):
        for f in range(a + 1, b):
            w = (f - a) / (b - a); y[f] = (1 - w) * x[a] + w * x[b]
    return y, anchors
out = {}
for rname, names in regions.items():
    present = torch.zeros(F, H, W, dtype=torch.bool)
    for n in names:
        ix = loaded[n][1]; present[ix // (H * W), (ix // W) % H, ix % W] = True
    for t in [5, 15, 29]:
        gs = [grid_at(names, t, l) for l in range(30)]
        res = {}
        for n in [2, 3]:
            recon = gs[0].clone(); errs = []
            for l in range(1, 30):
                d = gs[l] - gs[l - 1]
                di, anchors = interp_frames(d, n)
                recon = recon + di
                nonanchor = torch.tensor([f not in anchors for f in range(F)])
                valid = present & nonanchor[:, None, None]
                e_inc = ((di - d).norm(dim=-1) / d.norm(dim=-1))[valid]; e_inc = e_inc[torch.isfinite(e_inc)]
                e_h = ((recon - gs[l]).norm(dim=-1) / gs[l].norm(dim=-1))[valid]; e_h = e_h[torch.isfinite(e_h)]
                errs.append(dict(block=l, inc_med=float(e_inc.median()), h_med=float(e_h.median()), h_db=float(-20 * torch.log10(e_h.median()))))
            res[f"n{n}"] = errs
            print(rname, f"t{t} stride{n}", "inc_med blocks 1/10/20/29:", [round(errs[i]["inc_med"], 3) for i in (0, 9, 19, 28)],
                  "| recon h err blocks 1/10/20/29:", [round(errs[i]["h_med"], 3) for i in (0, 9, 19, 28)], flush=True)
        out[f"{rname}_t{t}"] = res
json.dump(out, open("outputs/diag/frame_axis_increments.json", "w"), indent=1)
print("[done]")

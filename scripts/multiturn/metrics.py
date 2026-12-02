"""Per-turn metrics of one multi-turn scene (needs the lossless frames and masks; run before cleanup).
For each turn t and variant (chain, anchor; anchor t1 = chain t1):
  edit_clip        CLIP(target_t) on crops of this turn's object box, before (previous video) and after
  keep_turn_psnr   PSNR vs the previous turn's video outside this turn's active region (dilated mask)
  drift_src_psnr   PSNR vs the source video outside the union of active regions 1..t
  prior[k]         for earlier turns k: PSNR vs turn k's video inside mask_k minus later active regions, CLIP(target_k) crops
  time             reuse / full generation seconds, record save seconds and size
usage: python metrics.py <scene> --out <json>"""
import argparse, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from vrc import metrics, region            # noqa: E402
from vrc.cache_merge import near_mask       # noqa: E402
import torch                                # noqa: E402

OUT = os.environ.get("VRC_OUTPUTS") or os.path.join(ROOT, "outputs")
CACHES = os.environ.get("VRC_CACHES") or os.path.join(ROOT, "caches")


def frames(tag, name):
    p = os.path.join(OUT, tag, name + ".npz")
    return np.load(p)["frames"] if os.path.exists(p) else None


def report(tag):
    p = os.path.join(OUT, tag, "reuse_report.json")
    return json.load(open(p)) if os.path.exists(p) else None


def crops(v, pm, step=4, pad=8, size=224):
    import cv2
    out = []
    for i in range(0, v.shape[0], step):
        ys, xs = np.nonzero(pm[i])
        if ys.size < 16:
            continue
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, v.shape[1]); x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, v.shape[2])
        out.append(cv2.resize(v[i, y0:y1, x0:x1], (size, size)))
    return np.stack(out) if out else None


def rclip(v, pm, text):
    c = crops(v, pm) if v is not None else None
    return None if c is None else round(metrics.clip_score(c, text)[0], 3)


def main():
    p = argparse.ArgumentParser(); p.add_argument("scene"); p.add_argument("--out", required=True)
    p.add_argument("--config", default=os.path.join(ROOT, "configs", "scenes_multiturn.json"))
    a = p.parse_args()
    cfg = json.load(open(a.config)); meta = cfg["scenes"][a.scene]; grid = tuple(int(x) for x in cfg["profile"]["grid"].split(","))
    dil = cfg["profile"]["dilate"]; sc = a.scene
    v0 = frames(f"{sc}_t0", "passA"); T, H, W = v0.shape[:3]
    pix = lambda tok: region.mask3d_to_pixel(tok.view(*grid), T, H, W).numpy()
    raw, act = {}, {}
    for t in range(1, len(meta["turns"]) + 1):
        mp = os.path.join(CACHES, "masks", f"{sc}_t{t}.pt")
        if not os.path.exists(mp):
            break
        m = torch.load(mp, map_location="cpu"); tok = torch.zeros(int(np.prod(grid)), dtype=torch.bool); tok[m["indices"]] = True
        raw[t], act[t] = pix(tok), pix(near_mask(f"{mp}:{dil}:spatial", grid))
    vids = {"chain": {0: v0}, "anchor": {0: v0}}
    for t in raw:
        vids["chain"][t] = frames(f"{sc}_t{t}", "reuse")
        vids["anchor"][t] = vids["chain"][t] if t == 1 else frames(f"{sc}_t{t}_anc", "reuse")
    res = {"scene": sc, "axis": meta["axis"], "turns": []}
    for t in raw:
        turn = meta["turns"][t - 1]; row = {"t": t, "object": turn["object"], "target": turn["target"]}
        union = np.any([act[k] for k in range(1, t + 1)], axis=0)
        rc = report(f"{sc}_t{t}"); ra = rc if t == 1 else report(f"{sc}_t{t}_anc")
        full = frames(f"{sc}_t{t}", "full")
        row["full"] = dict(clip=rc["clip"]["full"][0] if rc and rc.get("clip", {}).get("full") else None,
                           gen_s=rc["full"]["gen_time_s"] if rc and rc.get("full") else None,
                           drift_src_psnr=round(metrics.psnr(full, v0, ~union), 2) if full is not None else None)
        for var, rep in (("chain", rc), ("anchor", ra)):
            v, prev = vids[var].get(t), vids[var].get(t - 1)
            if v is None:
                continue
            d = dict(edit_clip_before=rclip(prev, raw[t], turn["target"]), edit_clip_after=rclip(v, raw[t], turn["target"]),
                     keep_turn_psnr=round(metrics.psnr(v, prev, ~act[t]), 2), drift_src_psnr=round(metrics.psnr(v, v0, ~union), 2),
                     global_clip=rep["clip"]["reuse"][0] if rep else None, frozen_pct=rep["frozen_pct"] if rep else None,
                     reuse_s=rep["reuse"]["gen_time_s"] if rep else None,
                     record=({k: rep["record_out"].get(k) for k in ("tokens", "qsize_gb", "quant_save_time_s")} if rep and rep.get("record_out") else None),
                     prior={})
            for k in range(1, t):
                later = np.any([act[j] for j in range(k + 1, t + 1)], axis=0)
                keep = raw[k] & ~later
                d["prior"][k] = dict(psnr_vs_turn_k=round(metrics.psnr(v, vids[var][k], keep), 2) if keep.any() else None,
                                     clip_target_k=rclip(v, raw[k], meta["turns"][k - 1]["target"]))
            row[var] = d
        res["turns"].append(row)
    json.dump(res, open(a.out, "w"), indent=1)
    print("[metrics]", a.out)


if __name__ == "__main__":
    main()

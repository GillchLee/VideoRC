"""Region extractor v2 (CPU): mean of the saved cross-attn maps (blocks x steps of pass A) -> Otsu threshold -> spatial closing.
Writes caches/masks/<name>.pt = {"indices", "region_name", "source", "grid"} usable with 04_reuse.py --exclude_near."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, cv2, torch
import torch.nn.functional as F
from vrc import region
from vrc.video_io import load_frames, save_json

p = argparse.ArgumentParser()
p.add_argument("--xattn", required=True, help="outputs/<tag>/passA_xattn.pt")
p.add_argument("--chunk", required=True, help="noun chunk key as in the mapping (e.g. 'A cat')")
p.add_argument("--out", required=True, help="caches/masks/<name>.pt")
p.add_argument("--close", type=int, default=1, help="spatial closing radius (patches); 0 = off")
p.add_argument("--thr", default="otsu", help="otsu | <ratio of max>")
p.add_argument("--extra_words", default="", help="'|'-separated words/phrases of the prompt (not noun chunks) whose tokens are added, e.g. 'steam'")
p.add_argument("--box", default=None, help="user box in latent grid coords f0:f1,h0:h1,w0:w1 (end exclusive, 'e'=end) instead of cross-attn; --chunk then only labels")
p.add_argument("--frames", default=None, help="optional outputs/<tag>/passA.npz for an overlay png next to --out")
a = p.parse_args()

d = torch.load(a.xattn, map_location="cpu")
xa, mapping, cfg = d["xattn"], d["mapping"], d["cfg"]; grid = tuple(cfg["grid"])
toks = sum((mapping[c] for c in a.chunk.split("|") if c in mapping), []) or None   # '|' joins several chunks
if a.extra_words:
    from transformers import AutoTokenizer
    from vrc.model import MODELS
    tok = AutoTokenizer.from_pretrained(MODELS[cfg.get("model", "wan21_1.3b")][0], subfolder="tokenizer")
    extra, _ = region.chunk_token_indices(tok, d["prompt"], a.extra_words.split("|"))
    toks = sorted(set((toks or []) + sum(extra.values(), []))); print("[mask] extra tokens", extra)
if a.box:
    m = torch.zeros(grid, dtype=torch.bool)
    sl = [slice(*[(None if v == "e" else int(v)) for v in part.split(":")]) for part in a.box.split(",")]
    m[sl[0], sl[1], sl[2]] = True; m = m.flatten(); a.thr = f"box:{a.box}"
    s = None
else:
    assert toks, (a.chunk, list(mapping))
    s = torch.stack([xa[k].float()[:, toks].sum(-1) for k in sorted(xa.keys())]).mean(0)    # [N]
if a.box:
    pass
elif a.thr == "otsu":
    v = (s / s.max() * 255).numpy().astype(np.uint8); t, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU); m = s >= t / 255 * s.max()
else:
    m = s >= float(a.thr) * s.max()
raw = m.clone()
if a.close > 0:
    r = a.close; x = m.view(1, 1, *grid).float(); k = (1, 2 * r + 1, 2 * r + 1)
    x = F.max_pool3d(x, k, 1, (0, r, r)); x = -F.max_pool3d(-x, k, 1, (0, r, r)); m = x.flatten().bool()
idx = m.nonzero(as_tuple=False).squeeze(1)
name = os.path.splitext(os.path.basename(a.out))[0]
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
torch.save({"indices": idx, "region_name": name, "source": f"{a.xattn} mean of {sorted(xa.keys())} chunk={a.chunk!r} thr={a.thr} close={a.close}", "grid": grid}, a.out)
info = dict(chunk=a.chunk, tokens=toks, cover_pct=round(100 * float(m.float().mean()), 2), raw_pct=round(100 * float(raw.float().mean()), 2),
            filled_holes_pct=round(100 * float((m & ~raw).float().mean()), 2),
            frame_cover_pct=[round(100 * float(m.view(*grid)[f].float().mean()), 1) for f in range(grid[0])])
save_json(info, a.out.replace(".pt", ".json"))
print("[mask]", a.out, info)
if a.frames:
    fr = np.asarray(load_frames(a.frames))
    pm = region.mask3d_to_pixel(m.view(*grid), cfg["num_frames"], cfg["height"], cfg["width"]).numpy()
    strip = []
    for i in (0, fr.shape[0] // 2, fr.shape[0] - 1):
        f = fr[i].copy(); f[pm[i]] = (0.55 * f[pm[i]] + 0.45 * np.array([255, 0, 0])).astype(np.uint8); strip.append(cv2.resize(f, (416, 240)))
    cv2.imwrite(a.out.replace(".pt", ".png"), cv2.cvtColor(np.concatenate(strip, 1), cv2.COLOR_RGB2BGR))

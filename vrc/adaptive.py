"""Object-size rules for a reuse turn, from the object's token mask (caches/masks/<tag>_<mask_tag>.pt).

Chosen from the staged experiments (161 frames, 11 creative edits; see MULTITURN.md / PR notes):
  dilation  d = clip(round(0.2 * sqrt(A)), 2, 6) patches for --exclude_near
  gate      early pull-back damping (key_bias) only when A >= 300; on small objects it breaks the edit
A = mean object tokens per latent frame, over the frames where the object is present.
"""
import math

import torch


def object_tokens_per_frame(mask_path):
    m = torch.load(mask_path, map_location="cpu")
    g = tuple(m["grid"])
    t = torch.zeros(g[0] * g[1] * g[2], dtype=torch.bool)
    t[m["indices"]] = True
    per = t.view(*g).flatten(1).sum(1).float()
    per = per[per > 0]
    return float(per.mean()) if per.numel() else 0.0


def dilation(area, k=0.2, lo=2, hi=6):
    return max(lo, min(hi, round(k * math.sqrt(area))))

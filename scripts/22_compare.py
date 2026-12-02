"""Side-by-side comparison of one edit: passA (source) | full (edit from scratch) | reuse (edit with the cache).

Writes per scene x variant (CPU only, reads the .npz frames written next to each mp4 by vrc/video_io.save_video):
  outputs/compare/<scene>_<variant>.mp4         the three videos next to each other, labelled
  outputs/compare/<scene>_<variant>_strip.png   rows = videos, columns = frames (like scripts/analysis/make_strips.py)
'full' comes from the variant run with --time_full 1 (gd3); 'second edits' <scene>e2 use <scene>'s source video.

usage: python scripts/22_compare.py chameleon161 moon161 --variants gd3,mag [--config configs/scenes_creative.json]
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from vrc import vbench_io as vio  # noqa: E402


def label(frames, text, h=32):     # 480 + 32 = 512: divisible by the codec macro block
    """Prepend a black bar with the text above every frame: [F, H, W, 3] -> [F, H + h, W, 3]."""
    from PIL import Image, ImageDraw, ImageFont
    bar = Image.new("RGB", (frames.shape[2], h))
    try:
        font = ImageFont.load_default(size=int(h * 0.7))      # Pillow >= 10.1
    except TypeError:
        font = ImageFont.load_default()
    ImageDraw.Draw(bar).text((8, int(h * 0.12)), text, fill=(255, 255, 255), font=font)
    bar = np.broadcast_to(np.asarray(bar)[None], (frames.shape[0], h, frames.shape[2], 3))
    return np.concatenate([bar, frames], 1)


def side_by_side(videos, names, gap=8):
    """Videos [F_i, H, W, 3] next to each other, cut to the shortest, with a white gap."""
    n = min(v.shape[0] for v in videos)
    cols = []
    for i, (v, t) in enumerate(zip(videos, names)):
        cols.append(label(v[:n], t))
        if i < len(videos) - 1:
            cols.append(np.full((n, cols[-1].shape[1], gap, 3), 255, np.uint8))
    return np.concatenate(cols, 2)


def strip(videos, names, sel=(0, 40, 80, 120, 160), scale=2):
    """Rows = videos, columns = frames sel; frames downscaled by `scale` before the (readable) label is added."""
    rows = [label(np.concatenate([v[min(i, v.shape[0] - 1)][::scale, ::scale] for i in sel], 1)[None],
                  f"{t}   frames {', '.join(map(str, sel))}")[0] for v, t in zip(videos, names)]
    return np.concatenate(rows, 0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scenes", nargs="+")
    p.add_argument("--variants", default="gd3,kb2e,mag")
    p.add_argument("--config", default=None)
    p.add_argument("--out", default=os.path.join(ROOT, "outputs", "compare"))
    p.add_argument("--fps", type=int, default=16)
    a = p.parse_args(argv)
    from PIL import Image
    from vrc.video_io import load_frames
    import imageio
    with open(a.config or os.path.join(ROOT, "configs", "scenes.json")) as f:
        cfg = json.load(f)
    os.makedirs(a.out, exist_ok=True)
    outs = os.path.join(ROOT, "outputs")
    variants = a.variants.split(",")
    for sc in a.scenes:
        entries, missing = vio.collect(outs, [sc], variants, cfg)
        e = {x["key"]: x for x in entries}
        if f"{sc}__passA" not in e or f"{sc}__full" not in e:
            print(f"[compare] {sc}: passA / full missing, skipped"); continue
        base = [load_frames(e[f"{sc}__passA"]["src"]), load_frames(e[f"{sc}__full"]["src"])]
        for v in variants:
            k = f"{sc}__{v}__reuse"
            if k not in e:
                print(f"[compare] {sc}/{v}: reuse missing, skipped"); continue
            vids = base + [load_frames(e[k]["src"])]
            names = ["passA (source)", "full (edit, from scratch)", f"reuse (edit, cache, {v})"]
            mp4 = os.path.join(a.out, f"{sc}_{v}.mp4")
            with imageio.get_writer(mp4, fps=a.fps, quality=7, macro_block_size=8) as w:
                for fr in side_by_side(vids, names):
                    w.append_data(fr)
            png = os.path.join(a.out, f"{sc}_{v}_strip.png")
            Image.fromarray(strip(vids, names)).save(png)
            print(f"[compare] {mp4}\n[compare] {png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
